"""Deterministic synthetic dry-run harness for offline paper pipeline verification.

Used ONLY when ``--dry-run-sim`` is explicitly passed to the runners or in unit
tests. Every record emitted by this harness is tagged ``"synthetic": True`` so
``export_latex_tables.py`` refuses publication output unless explicitly overridden.
Never imports torch, lerobot, or transformers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from papers.vla_pick_insert.configs.loader import load_paper_config
from papers.vla_pick_insert.runners.pick_insert_orchestrator import (
    MethodConfig,
    PickAndInsertOrchestrator,
)
from utils.container_place import ContainerPlaceConfig
from utils.smolvla_hybrid_flow import SmolVlaSafetyShield


def make_default_T_he() -> np.ndarray:
    """Realistic wrist camera transform where cam +Z looks forward-down past TCP."""
    # Optical axis in TCP frame points along (+0.85, 0, -0.526) normalized.
    z_c = np.array([0.85, 0.0, -0.5267826876], dtype=np.float64)
    z_c /= np.linalg.norm(z_c)
    y_c = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_c = np.cross(y_c, z_c)
    x_c /= np.linalg.norm(x_c)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([x_c, y_c, z_c])
    T[:3, 3] = np.array([-0.11, 0.0, 0.09], dtype=np.float64)
    return T


def make_default_K(width: int = 320, height: int = 240) -> np.ndarray:
    fx = (width / 2.0) / math.tan(math.radians(85.6) / 2.0)
    fy = (height / 2.0) / math.tan(math.radians(55.0) / 2.0)
    return np.array([[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def render_synthetic_depth_mm(
    T_tcp: np.ndarray,
    T_he: np.ndarray,
    K: np.ndarray,
    *,
    width: int = 320,
    height: int = 240,
    include_in_hand: bool = True,
    in_hand_offset_tcp: Sequence[float] = (0.036, 0.0, 0.0),
    rim_center_xy: Optional[tuple[float, float]] = (0.35, 0.0),
    rim_radius_m: float = 0.043,
    rim_z_m: float = 0.098,
    rim_arc_deg: float = 270.0,
) -> np.ndarray:
    """Render synthetic depth_mm (uint16-like float32) for in-hand tip + container rim."""
    depth = np.zeros((height, width), dtype=np.float32)
    T_cam2base = T_tcp @ T_he
    T_base2cam = np.linalg.inv(T_cam2base)
    T_tcp2cam = np.linalg.inv(T_he)

    pts_cam_all: list[np.ndarray] = []
    if include_in_hand:
        ox, oy, oz = [float(v) for v in in_hand_offset_tcp]
        xs = np.linspace(ox - 0.014, ox + 0.014, 6)
        ys = np.linspace(oy - 0.007, oy + 0.007, 5)
        zs = np.linspace(oz - 0.007, oz + 0.007, 5)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts_tcp = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        pts_cam_obj = pts_tcp @ T_tcp2cam[:3, :3].T + T_tcp2cam[:3, 3]
        pts_cam_all.append(pts_cam_obj)

    if rim_center_xy is not None:
        thetas = np.linspace(0.0, math.radians(float(rim_arc_deg)), 360, endpoint=False)
        cx, cy = float(rim_center_xy[0]), float(rim_center_xy[1])
        pts_rim_list = []
        for dr in (-0.003, 0.0, 0.003):
            rr = float(rim_radius_m) + dr
            pts_rim_list.append(np.column_stack([
                cx + rr * np.cos(thetas),
                cy + rr * np.sin(thetas),
                np.full_like(thetas, float(rim_z_m)),
            ]))
        pts_rim_base = np.vstack(pts_rim_list)
        pts_cam_rim = pts_rim_base @ T_base2cam[:3, :3].T + T_base2cam[:3, 3]
        pts_cam_all.append(pts_cam_rim)

    if not pts_cam_all:
        return depth

    pts_cam = np.vstack(pts_cam_all)
    z = pts_cam[:, 2]
    valid = np.isfinite(z) & (z > 0.04) & (z < 0.80)
    pts_cam = pts_cam[valid]
    z = pts_cam[:, 2]
    us = np.round(K[0, 0] * pts_cam[:, 0] / z + K[0, 2]).astype(np.int64)
    vs = np.round(K[1, 1] * pts_cam[:, 1] / z + K[1, 2]).astype(np.int64)
    in_img = (us >= 0) & (us < width) & (vs >= 0) & (vs < height)
    us, vs, z = us[in_img], vs[in_img], z[in_img]
    for u, v, zm in zip(us, vs, z):
        d_mm = float(zm * 1000.0)
        cur = float(depth[v, u])
        if cur <= 0.0 or d_mm < cur:
            depth[v, u] = d_mm
    return depth


class SyntheticIkModel:
    """Analytic 6-DoF kinematic surrogate for offline unit tests and dry-run sims.

    Maps q[:3] linearly around a nominal workspace center (0.35, 0.0, 0.16) and
    uses q[3:5] to tilt the TCP smoothly so FK/IK/tilted-drop tests work deterministically.
    """

    def __init__(self, *, nominal_xy: tuple[float, float] = (0.35, 0.0), base_z: float = 0.16) -> None:
        self.nominal_xy = (float(nominal_xy[0]), float(nominal_xy[1]))
        self.base_z = float(base_z)
        self.lo = np.array([-2.8] * 6, dtype=np.float64)
        self.hi = np.array([2.8] * 6, dtype=np.float64)
        self.finger_pts = None
        self.housing_pts = None
        self._planner = self

    def fk_tcp(self, q: Sequence[float]) -> np.ndarray:
        qa = np.asarray(q, dtype=np.float64).reshape(6)
        # Joint 0 rotates around nominal radius; joint 1 adjusts radial distance; joint 2 adjusts Z.
        x = self.nominal_xy[0] + 0.30 * float(qa[1])
        y = self.nominal_xy[1] + 0.35 * float(qa[0])
        z = self.base_z + 0.30 * float(qa[2])
        tilt = float(np.clip(0.35 + qa[3], 0.0, 1.2))
        az = float(qa[4])
        st, ct = math.sin(tilt), math.cos(tilt)
        ca, sa = math.cos(az), math.sin(az)
        tool_x = np.array([st * ca, st * sa, -ct], dtype=np.float64)
        tool_y = np.array([-sa, ca, 0.0], dtype=np.float64)
        tool_z = np.cross(tool_x, tool_y)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.column_stack([tool_x, tool_y, tool_z])
        T[:3, 3] = np.array([x, y, z], dtype=np.float64)
        return T

    def solve_ik_checked(self, T_goal: np.ndarray, seed: Sequence[float], margin_rad: float = 0.08) -> tuple[Optional[np.ndarray], str]:
        T = np.asarray(T_goal, dtype=np.float64)
        p = T[:3, 3]
        if not np.all(np.isfinite(p)):
            return None, "nonfinite"
        tool_x = T[:3, 0]
        tilt = math.acos(float(np.clip(-tool_x[2] / max(1e-9, np.linalg.norm(tool_x)), -1.0, 1.0)))
        horiz = math.hypot(float(tool_x[0]), float(tool_x[1]))
        az = math.atan2(float(tool_x[1]), float(tool_x[0])) if horiz > 1e-6 else 0.0
        q = np.array([
            (p[1] - self.nominal_xy[1]) / 0.35,
            (p[0] - self.nominal_xy[0]) / 0.30,
            (p[2] - self.base_z) / 0.30,
            tilt - 0.35,
            az,
            0.0,
        ], dtype=np.float64)
        if np.any(q < self.lo + margin_rad) or np.any(q > self.hi - margin_rad):
            return None, "joint_limit"
        return q, "ok"

    def margin_deg(self, q: Sequence[float]) -> float:
        qa = np.asarray(q, dtype=np.float64).reshape(6)
        return float(math.degrees(np.min(np.minimum(qa - self.lo, self.hi - qa))))

    def task_sv_min(self, q: Sequence[float]) -> float:
        return 0.12

    def check_points_batch(self, qs: np.ndarray, *_args: Any) -> np.ndarray:
        out = np.empty((len(qs), 3), dtype=np.float64)
        for i, q in enumerate(qs):
            T = self.fk_tcp(q)
            out[i] = [float(T[2, 3]) - 0.02, float(T[2, 3]) - 0.02, float(T[2, 3]) + 0.06]
        return out


class FakeSmoothStream:
    def __init__(self, q_init: Optional[Sequence[float]] = None, q_provider: Any = None) -> None:
        self.active = False
        self.loads: list[np.ndarray] = []
        self.cuts = 0
        self.q_last = np.zeros(6, dtype=np.float64) if q_init is None else np.asarray(q_init, dtype=np.float64).reshape(6).copy()
        self.q_provider = q_provider

    def eval_state_at(self, _t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        q_cur = self.q_provider() if callable(self.q_provider) else self.q_last
        return np.asarray(q_cur, dtype=np.float64).reshape(6).copy(), np.zeros(6), np.zeros(6), 1

    def cancel_pending(self) -> None:
        return None

    def schedule_swap(self, Q: np.ndarray, V: np.ndarray, A: np.ndarray, dt: float, t_swap: float, exp_gen: int, tol: float) -> int:
        self.load(Q, dt, t0=t_swap, V=V, A=A)
        return exp_gen + 1

    def load(self, Q: np.ndarray, dt: float, *, t0: float = 0.0, V: Any = None, A: Any = None) -> None:
        arr = np.asarray(Q, dtype=np.float64)
        self.loads.append(arr)
        mid = min(len(arr) - 1, max(0, len(arr) // 2))
        self.q_last = arr[mid].copy()
        self.active = True

    def cut(self, _t: float, _stop_s: float = 0.12) -> None:
        self.cuts += 1
        self.active = False


class FakeGraspDriver:
    def __init__(self) -> None:
        self._angle_open = 5.30
        self._last_gripper_pos = 5.30
        self._frozen = False
        self._holding = False
        self.empty_grasp = False
        self.slipped = False
        self.open_calls = 0
        self.open_while_holding_calls = 0

    def get_gripper_position(self) -> float:
        return float(self._last_gripper_pos)

    def freeze_teleop_gripper_target(self, flag: bool) -> float:
        self._frozen = bool(flag)
        return float(self._last_gripper_pos)

    def is_teleop_holding(self) -> bool:
        return bool(self._holding)

    def check_teleop_empty_grasp(self, empty_margin_rad: float = 0.12) -> dict[str, Any]:
        return {"empty_grasp": bool(self.empty_grasp)}

    def check_holding_slip(self) -> dict[str, Any]:
        return {"supported": True, "slipped": bool(self.slipped)}

    def set_gripper_teleop_angle_async(self, val: float) -> Optional[float]:
        if self._frozen:
            return None
        self._last_gripper_pos = float(val)
        return float(val)

    def open_gripper(self, wait: bool = False) -> None:
        if self._frozen:
            return
        if self._holding:
            self.open_while_holding_calls += 1
        self.open_calls += 1
        self._holding = False
        self.empty_grasp = False
        self._last_gripper_pos = self._angle_open


def run_dry_episode(
    *,
    method_name: str,
    task_name: str,
    split: str,
    cell_id: str,
    trial_idx: int,
    prompt: str,
    rim_xy: tuple[float, float],
    seed: int,
    clearance_mm: Optional[float] = None,
    relocation: bool = False,
) -> dict[str, Any]:
    """Run one synthetic closed-loop episode through the real PickAndInsertOrchestrator."""
    rng = np.random.default_rng(int(seed))
    cfg = load_paper_config(method_name=method_name)
    scfg = cfg["smolvla_hybrid_parsed"]
    pr = cfg["paper_runtime"]
    method = MethodConfig.from_spec(
        cfg["method_spec"],
        exec_steps=int(pr["exec_steps"]),
        stage2_trigger_cam_z_m=float(pr["stage2_trigger_cam_z_m"]),
    )
    ik = SyntheticIkModel(nominal_xy=rim_xy, base_z=0.16)
    T_he = make_default_T_he()
    K = make_default_K()
    q_init = np.array([0.0, 0.0, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
    q_state = {"phase_tick": 0}
    stream = FakeSmoothStream(q_init=q_init)
    gd = FakeGraspDriver()
    clock = {"t": 100.0}

    def _move_ready_sim(_c, _r) -> None:
        stream.q_last = q_init.copy()
        return None

    class _Rt:
        pass

    rt = _Rt()
    rt.ik = ik
    rt.T_he = T_he
    rt.grasp_driver = gd
    rt.estop = type("Estop", (), {"latched": False})()
    rt.controller = type("Ctrl", (), {"_smooth_stream": stream})()
    rt._ready_cfg = {"q_rad": [0.0, 0.0, 0.25, 0.0, 0.0, 0.0]}
    rt._read_cached_q = lambda: stream.q_last.copy()
    rt._hw = {"move_ready": _move_ready_sim}

    is_ood = split in ("ood", "relocation")
    ood_bias_xy = (0.014, -0.010) if is_ood else (0.002, -0.001)
    # Task 2 chamfered fixture has an outer top rim radius >= 25 mm for Stage-2
    # locked-radius fitting (container_place enforces [0.015, 0.120] m), while
    # inner bore tolerance scales with diametric clearance_mm.
    rim_rad = 0.025 if clearance_mm is not None else 0.043
    reloc_pending = {"active": bool(relocation)}

    class _FakeCam:
        def __init__(self) -> None:
            self.K = K

        def peek_latest(self):
            clock["t"] += 0.033
            T_tcp = ik.fk_tcp(stream.q_last)
            img = np.full((240, 320, 3), int((clock["t"] * 30) % 200) + 10, dtype=np.uint8)
            depth = render_synthetic_depth_mm(
                T_tcp, T_he, K,
                include_in_hand=bool(gd._holding),
                rim_center_xy=rim_xy,
                rim_radius_m=rim_rad,
                rim_z_m=0.098,
            )
            return img, depth, {"t_mono_exposure": clock["t"]}, int(clock["t"] * 30)

    class _FakeClient:
        def predict_chunk(self, _bgr, state7, **_kw):
            q_cur = np.asarray(state7[:6], dtype=np.float64)
            q_state["phase_tick"] += 1
            rows = []
            if not gd._holding:
                # Approach tabletop pickup, triggering grip near step 3.
                q_tgt = np.array([0.0, 0.0, -0.15, 0.0, 0.0, 0.0], dtype=np.float64)
                if q_state["phase_tick"] >= 3 and not reloc_pending["active"]:
                    gd._holding = True
                    gd._last_gripper_pos = 1.6
            else:
                # Move above rim with OOD bias baked into raw policy predictions.
                T_hover_biased = ik.fk_tcp(np.array([0.0, 0.0, 0.25, 0.0, 0.0, 0.0]))
                T_hover_biased[0, 3] = rim_xy[0] + ood_bias_xy[0]
                T_hover_biased[1, 3] = rim_xy[1] + ood_bias_xy[1]
                T_hover_biased[2, 3] = 0.24
                q_tgt, _ = ik.solve_ik_checked(T_hover_biased, q_cur, 0.05)
                if q_tgt is None:
                    q_tgt = q_cur.copy()
            step_delta = np.clip((q_tgt - q_cur) / 6.0, -0.009, 0.009)
            g_out = 1.6 if gd._holding else float(state7[6])
            for k in range(int(scfg.horizon_steps)):
                q_step = q_cur + min(6, k + 1) * step_delta
                rows.append(np.concatenate([q_step, [g_out]]))
            arr = np.asarray(rows, dtype=np.float64)
            return {"ok": True, "actions_array": arr}

    def _vis_mon(_bgr, _meta, phase: str):
        if phase == "PICK" and reloc_pending["active"]:
            reloc_pending["active"] = False
            return {"lost": True}
        return {"lost": False}

    def _move_to_q(qt: np.ndarray) -> None:
        stream.q_last = np.asarray(qt, dtype=np.float64).reshape(6).copy()
        clock["t"] += 0.15

    def _unshielded_eval(q_rel: np.ndarray, r_rim: float) -> dict[str, Any]:
        T_rel = ik.fk_tcp(q_rel)
        err_m = math.hypot(float(T_rel[0, 3]) - rim_xy[0], float(T_rel[1, 3]) - rim_xy[1])
        tol_m = 0.008 if clearance_mm is None else max(0.0005, float(clearance_mm) * 0.00045)
        ok_rel = (err_m <= tol_m) and (not relocation or method.recovery_mode != "none")
        return {
            "ok": bool(ok_rel),
            "reason": "" if ok_rel else "ood_rim_strike",
            "lateral_err_mm": float(err_m * 1000.0 + float(rng.uniform(0.0, 0.5))),
            "collision_count": 0 if ok_rel else 1,
            "rim_collision": not ok_rel,
        }

    shield = SmolVlaSafetyShield(
        scfg,
        max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5],
        joint_lo=ik.lo,
        joint_hi=ik.hi,
        fk_tcp_fn=ik.fk_tcp,
        T_hand_eye=T_he,
        cpp_planner=ik,
        table_z_m=0.0,
    )
    orch = PickAndInsertOrchestrator(
        runtime=rt,
        client=_FakeClient(),
        scfg=scfg,
        shield=shield,
        method=method,
        container_cfg=ContainerPlaceConfig(min_rim_inliers=40, max_step_m=0.030),
        rim_prior_xy_m=rim_xy,
        rim_radius_m=rim_rad,
        rim_height_m=0.098,
        camera=_FakeCam(),
        target_locator_fn=lambda _rt: {"x": rim_xy[0], "y": rim_xy[1], "z_top": 0.02},
        vision_monitor_fn=_vis_mon,
        move_to_q_fn=_move_to_q,
        dls_ik_fn=lambda T_g, q_s: ik.solve_ik_checked(T_g, q_s, 0.05)[0],
        unshielded_release_eval_fn=_unshielded_eval,
        use_stage0_handoff=False,
        max_pick_steps=8,
        max_insert_steps=8,
        clock_fn=lambda: clock["t"],
        perf_fn=lambda: clock["t"],
        sleep_fn=lambda dt: clock.__setitem__("t", clock["t"] + float(dt)),
    )
    rec = orch.run_episode(
        task_name=task_name,
        split=split,
        cell_id=cell_id,
        trial_idx=trial_idx,
        prompt=prompt,
        clearance_mm=clearance_mm,
    )
    rec["synthetic"] = True
    return rec


def write_jsonl(records: Sequence[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
