"""Touch-test math: TCP four-point solve and hover poses.

Measurement only — nothing here writes calibration, YAML, or the URDF.
Used by scripts/calib/tcp_touch_calib.py and scripts/calib/tcp_touch_marker.py.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

# Task-book numbers (not invented).
HOVER_M = 0.010
MIN_POSES = 6
RESID_WARN_MM = 2.0
LAYER_ACCEPT_MM = 3.0
MIN_ROT_SPAN_DEG = 20.0
URDF_TCP_XYZ_M = (0.0, 0.0, 0.16621)  # j_gripper_end origin in link6
# Append-session: 1° is ik_candidates.motion.max_joint_step_deg (same 1.0).
# A new q within this of any kept sample is the same attitude, not a new one.
DUP_Q_MAX_DEG = 1.0


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (float(np.trace(np.asarray(Ra).T @ np.asarray(Rb))) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def scatter_mm(points) -> dict[str, float]:
    """Same shape as handeye_verify.marker_scatter_stats (max_dev_mm, std_mm)."""
    from .handeye_verify import marker_scatter_stats
    return marker_scatter_stats(list(points))


def tcp_in_link6(T_link6: np.ndarray, T_gripper_end: np.ndarray) -> np.ndarray:
    """gripper_end origin expressed in the link6 frame."""
    R = np.asarray(T_link6[:3, :3], dtype=np.float64)
    d = np.asarray(T_gripper_end[:3, 3], dtype=np.float64) - np.asarray(T_link6[:3, 3], dtype=np.float64)
    return R.T @ d


def urdf_tcp_in_link6(model: Any) -> np.ndarray:
    """Read j_gripper_end translation from the live pinocchio model at q=0."""
    from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
    from reBotArm_control_py.kinematics.robot_model import pad_q_for_model

    q = pad_q_for_model(model, np.zeros(6), 6)
    _, _, T6 = compute_fk(model, q, frame_name="link6")
    _, _, Te = compute_fk(model, q, frame_name="gripper_end")
    return tcp_in_link6(T6, Te)


def frames_at_q(model: Any, q: np.ndarray) -> dict[str, Any]:
    from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
    from reBotArm_control_py.kinematics.robot_model import pad_q_for_model

    q6 = np.asarray(q, dtype=np.float64).reshape(-1)[:6]
    qp = pad_q_for_model(model, q6, 6)
    _, _, T6 = compute_fk(model, qp, frame_name="link6")
    _, _, Te = compute_fk(model, qp, frame_name="gripper_end")
    return {
        "q": q6.copy(),
        "T_link6": np.asarray(T6, dtype=np.float64),
        "T_gripper_end": np.asarray(Te, dtype=np.float64),
    }


def _pose_span_deg(R_list: list[np.ndarray]) -> float:
    best = 0.0
    for i in range(len(R_list)):
        for j in range(i + 1, len(R_list)):
            best = max(best, rot_err_deg(R_list[i], R_list[j]))
    return best


def solve_tcp_from_link6(
    R_link6: list[np.ndarray],
    p_link6: list[np.ndarray],
    *,
    min_poses: int = MIN_POSES,
    min_span_deg: float = MIN_ROT_SPAN_DEG,
) -> dict[str, Any]:
    """Least squares for p_link6_i + R_link6_i @ t = p_fixed.

    t is the TCP offset in the link6 frame; p_fixed is the pointed tip in base.
    """
    n = len(R_link6)
    if n != len(p_link6):
        raise ValueError("R_link6 and p_link6 length mismatch")
    if n < min_poses:
        raise ValueError(f"too few poses ({n}); need at least {min_poses}")
    span = _pose_span_deg(R_link6)
    if span < min_span_deg:
        raise ValueError(
            f"poses degenerate: max rotation between samples is {span:.1f} deg "
            f"(need > {min_span_deg:.0f} deg; all facing the same way)")
    A = np.zeros((3 * n, 6), dtype=np.float64)
    b = np.zeros(3 * n, dtype=np.float64)
    for i, (R, p) in enumerate(zip(R_link6, p_link6)):
        R = np.asarray(R, dtype=np.float64)
        p = np.asarray(p, dtype=np.float64).reshape(3)
        A[3 * i:3 * i + 3, :3] = R
        A[3 * i:3 * i + 3, 3:] = -np.eye(3)
        b[3 * i:3 * i + 3] = -p
    cond = float(np.linalg.cond(A))
    if not np.isfinite(cond) or cond > 1e6:
        raise ValueError(f"poses degenerate: design matrix cond={cond:.3e}")
    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    t = x[:3].copy()
    p_fixed = x[3:].copy()
    residuals = []
    for R, p in zip(R_link6, p_link6):
        err = (np.asarray(p).reshape(3) + np.asarray(R) @ t) - p_fixed
        residuals.append(err)
    Rmat = np.vstack(residuals)
    rms_mm = float(np.sqrt(np.mean(np.sum(Rmat ** 2, axis=1))) * 1000.0)
    max_mm = float(np.max(np.linalg.norm(Rmat, axis=1)) * 1000.0)
    return {
        "t_link6_m": t,
        "p_fixed_m": p_fixed,
        "residuals_m": Rmat,
        "rms_mm": rms_mm,
        "max_mm": max_mm,
        "n": n,
        "rot_span_deg": span,
        "cond": cond,
    }


def sample_arrays(rec: dict[str, Any]) -> dict[str, Any]:
    """Canonical in-memory sample: q (rad, 6), T_link6, T_gripper_end."""
    out = {
        "q": np.asarray(rec["q"], dtype=np.float64).reshape(-1)[:6].copy(),
        "T_link6": np.asarray(rec["T_link6"], dtype=np.float64).copy(),
        "T_gripper_end": np.asarray(rec["T_gripper_end"], dtype=np.float64).copy(),
    }
    if rec.get("source") is not None:
        out["source"] = rec["source"]
    return out


def q_max_diff_deg(qa, qb) -> float:
    return float(np.max(np.abs(
        np.degrees(np.asarray(qa, dtype=np.float64).reshape(-1)[:6]
                   - np.asarray(qb, dtype=np.float64).reshape(-1)[:6]))))


def duplicate_index(
    q, samples: list[dict[str, Any]], *, max_deg: float = DUP_Q_MAX_DEG,
) -> Optional[int]:
    """Index of the first kept sample whose joints match q within max_deg."""
    for i, s in enumerate(samples):
        if q_max_diff_deg(q, s["q"]) < float(max_deg):
            return i
    return None


def dedupe_samples(
    samples: list[dict[str, Any]], *, max_deg: float = DUP_Q_MAX_DEG,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep the first of each 1° joint cluster. Returns (kept, dropped)."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for s in samples:
        rec = sample_arrays(s)
        hit = duplicate_index(rec["q"], kept, max_deg=max_deg)
        if hit is None:
            kept.append(rec)
        else:
            rec["duplicate_of"] = hit
            rec["dup_deg"] = q_max_diff_deg(rec["q"], kept[hit]["q"])
            dropped.append(rec)
    return kept, dropped


def load_layer2_samples(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read layer2_tcp.samples from a touch result.json. Arrays, not lists."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    layer = payload.get("layer2_tcp") or {}
    raw = layer.get("samples") or []
    if not raw:
        raise ValueError(f"{path} has no layer2_tcp.samples to append")
    src = str(path.parent.name)
    out = []
    for rec in raw:
        s = sample_arrays(rec)
        s["source"] = src
        out.append(s)
    meta = {
        "path": str(path),
        "source": src,
        "p_fixed_m": layer.get("p_fixed_m"),
        "loaded_n": len(out),
    }
    return out, meta


def resolve_result_json(spec: str, project_root: Path) -> Path:
    """Accept a stamp dir, a result.json, or a path relative to cwd / project."""
    p = Path(spec).expanduser()
    cands: list[Path] = []
    if p.is_absolute():
        cands.append(p)
    else:
        cands.extend([Path.cwd() / p, Path(project_root) / p])
    for c in cands:
        if c.is_file():
            return c
        if c.is_dir() and (c / "result.json").is_file():
            return c / "result.json"
    raise FileNotFoundError(f"no result.json under {spec!r}")


def attitude_report(
    sample: dict[str, Any],
    p_fixed_xy=None,
) -> dict[str, Any]:
    """Tilt of gripper tool-x from vertical, and its heading vs base→tip.

    0° relative = fingertips pointing away from the base (along the radial);
    ±90° = left/right; 180° = fingertips pointing toward the base.
    """
    T = np.asarray(sample["T_gripper_end"], dtype=np.float64)
    tx = T[:3, 0]
    p = T[:3, 3]
    down = np.array([0.0, 0.0, -1.0])
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(tx, down))))))
    if p_fixed_xy is None:
        radial = p[:2]
    else:
        radial = np.asarray(p_fixed_xy, dtype=np.float64).reshape(-1)[:2]
    h = tx[:2]
    hn = float(np.linalg.norm(h))
    rn = float(np.linalg.norm(radial))
    rel = None
    if hn >= 1e-6 and rn >= 1e-6:
        rel = math.degrees(math.atan2(
            float(radial[0] * h[1] - radial[1] * h[0]),
            float(np.dot(radial, h))))
    return {
        "tilt_from_down_deg": float(tilt),
        "tilt_vs_radial_deg": None if rel is None else float(rel),
        "near_vertical": bool(tilt < 5.0),
    }


def format_attitude(rep: dict[str, Any]) -> str:
    tilt = rep["tilt_from_down_deg"]
    rel = rep["tilt_vs_radial_deg"]
    if rel is None or rep.get("near_vertical"):
        return f"倾斜 {tilt:.0f}°（近竖直）"
    return (
        f"倾斜 {tilt:.0f}°  相对底座→刀尖 {rel:+.0f}°"
        "（0°=背离底座，±90°=左右，180°=朝底座）"
    )


def loo_tcp_stability(
    samples: list[dict[str, Any]],
    model: Any,
) -> dict[str, Any]:
    """Leave-one-out on the same LS as solve_tcp_from_link6 (algorithm unchanged).

    z jump > RESID_WARN_MM (2 mm) → direction coverage is too tight.
    """
    full = analyze_tcp_samples(samples, model)
    t0 = np.asarray(full["t_link6_m"], dtype=np.float64)
    n = len(samples)
    folds: list[dict[str, Any]] = []
    jumps: list[np.ndarray] = []
    min_p = min(MIN_POSES, max(3, n - 1))
    for i in range(n):
        sub = [s for j, s in enumerate(samples) if j != i]
        R = [np.asarray(s["T_link6"][:3, :3], dtype=np.float64) for s in sub]
        p = [np.asarray(s["T_link6"][:3, 3], dtype=np.float64) for s in sub]
        try:
            fit = solve_tcp_from_link6(R, p, min_poses=min_p)
            dt = (fit["t_link6_m"] - t0) * 1000.0
            folds.append({"drop": i, "dt_mm": [float(v) for v in dt]})
            jumps.append(dt)
        except ValueError as exc:
            folds.append({"drop": i, "error": str(exc)})
    if not jumps:
        return {
            "n": n,
            "n_ok": 0,
            "max_jump_mm": None,
            "hint": "留一法无法求解（去掉任一姿态后样本不足或退化）",
            "folds": folds,
        }
    J = np.abs(np.vstack(jumps))
    max_jump = {
        "x": float(J[:, 0].max()),
        "y": float(J[:, 1].max()),
        "z": float(J[:, 2].max()),
    }
    hint = None
    if max_jump["z"] > RESID_WARN_MM:
        hint = "姿态方向不够分散，结果不可信"
    return {
        "n": n,
        "n_ok": len(jumps),
        "max_jump_mm": max_jump,
        "hint": hint,
        "folds": folds,
    }


def analyze_tcp_samples(samples: list[dict[str, Any]], model: Any) -> dict[str, Any]:
    """samples: each has T_link6, T_gripper_end (and optionally q)."""
    R = [np.asarray(s["T_link6"][:3, :3], dtype=np.float64) for s in samples]
    p = [np.asarray(s["T_link6"][:3, 3], dtype=np.float64) for s in samples]
    fit = solve_tcp_from_link6(R, p)
    t_urdf = urdf_tcp_in_link6(model)
    dt = fit["t_link6_m"] - t_urdf
    ge = [np.asarray(s["T_gripper_end"][:3, 3], dtype=np.float64) for s in samples]
    ge_sc = scatter_mm(ge)
    warn = fit["rms_mm"] > RESID_WARN_MM
    return {
        "t_link6_m": fit["t_link6_m"].tolist(),
        "t_urdf_link6_m": t_urdf.tolist(),
        "t_minus_urdf_mm": {
            "x": float(dt[0] * 1000.0),
            "y": float(dt[1] * 1000.0),
            "z": float(dt[2] * 1000.0),
            "norm": float(np.linalg.norm(dt) * 1000.0),
        },
        "p_fixed_m": fit["p_fixed_m"].tolist(),
        "residual_rms_mm": fit["rms_mm"],
        "residual_max_mm": fit["max_mm"],
        "residuals_mm": (fit["residuals_m"] * 1000.0).tolist(),
        "redo_alignment": warn,
        "redo_hint": (
            f"residual RMS {fit['rms_mm']:.1f} mm > {RESID_WARN_MM:.0f} mm — "
            "drag alignment is not tight enough, redo"
            if warn else None),
        "gripper_end_scatter": ge_sc,
        "rot_span_deg": fit["rot_span_deg"],
        "cond": fit["cond"],
        "n": fit["n"],
    }


def R_vertical(j6_deg: float = 0.0) -> np.ndarray:
    """Tool-x down. j6_deg rotates the open axis about tool-x (0 vs 90)."""
    x = np.array([0.0, 0.0, -1.0])
    ang = math.radians(j6_deg)
    y = np.array([math.cos(ang), math.sin(ang), 0.0])
    y = _unit(y - float(np.dot(y, x)) * x)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def R_side_radial(target_xy, tilt_from_vertical_deg: float = 45.0) -> np.ndarray:
    """Approach from the base-to-target radial, tilted from vertical."""
    xy = np.asarray(target_xy, dtype=np.float64).reshape(-1)[:2]
    radial = _unit(np.array([xy[0], xy[1], 0.0]))
    el = math.radians(tilt_from_vertical_deg)
    down = np.array([0.0, 0.0, -1.0])
    x = _unit(math.sin(el) * radial + math.cos(el) * down)
    open_xy = np.array([-radial[1], radial[0], 0.0])
    y = _unit(open_xy - float(np.dot(open_xy, x)) * x)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def hover_T(R: np.ndarray, target_xyz, hover_m: float = HOVER_M) -> np.ndarray:
    """TCP at target, then retract hover_m along -tool-x (10 mm above a
    downward approach; along the approach axis otherwise)."""
    R = np.asarray(R, dtype=np.float64)
    p = np.asarray(target_xyz, dtype=np.float64).reshape(3) - hover_m * R[:, 0]
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def marker_attitudes(target_xyz, hover_m: float = HOVER_M) -> list[dict[str, Any]]:
    p = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    out = []
    for name, R in (
        ("vertical_j6_0", R_vertical(0.0)),
        ("vertical_j6_90", R_vertical(90.0)),
        ("side_radial_45", R_side_radial(p[:2], 45.0)),
    ):
        T = hover_T(R, p, hover_m)
        out.append({"name": name, "T": T, "R": R})
    return out


def plan_hover(ik_check: Callable, q_seed: np.ndarray, T: np.ndarray) -> Optional[np.ndarray]:
    """ik_check is make_controller_ik_check's return value."""
    return ik_check(np.asarray(T, dtype=np.float64), np.asarray(q_seed, dtype=np.float64))


def errors_in_frames(err_base_m: np.ndarray, R_tcp: np.ndarray) -> dict[str, Any]:
    """err_base: (N,3) fingertip-minus-target in the base frame.
    R_tcp: (N,3,3) TCP rotation at each sample."""
    E = np.asarray(err_base_m, dtype=np.float64).reshape(-1, 3)
    tool = np.array([np.asarray(R, dtype=np.float64).T @ e for R, e in zip(R_tcp, E)])
    def _s(P):
        sc = scatter_mm(P)
        return {
            "mean_mm": (P.mean(axis=0) * 1000.0).tolist(),
            "std_mm": sc["std_mm"],
            "max_dev_mm": sc["max_dev_mm"],
            "rms_mm": float(np.sqrt(np.mean(np.sum(P ** 2, axis=1))) * 1000.0),
        }
    return {"base": _s(E), "tool": _s(tool)}


def make_teach_lock(grasp_driver: Any, controller: Any, *,
                    table_z_m: float = 0.0,
                    fingertip_beyond_tcp_m: float = 0.0,
                    jaw_half_span_m: float = 0.0,
                    timeout_s: float = 120.0):
    """Same TeachLock construction main.py --stop --teach uses (lines ~1646–1655)."""
    from reBotArm_control_py.actuator import load_gravity_compensation_config
    from .teach_lock import TeachKinematics, TeachLock

    n = int(controller._n)
    return TeachLock(
        n_joints=n,
        kin=TeachKinematics.for_arm(grasp_driver._model, n),
        hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
        hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
        params=load_gravity_compensation_config("velocity_lock"),
        teach_mask=np.ones(n, dtype=bool),
        joint_names=tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
        joint_lo=np.asarray(grasp_driver._model.lowerPositionLimit[:n], dtype=np.float64),
        joint_hi=np.asarray(grasp_driver._model.upperPositionLimit[:n], dtype=np.float64),
        fingertip_beyond_tcp_m=float(fingertip_beyond_tcp_m),
        jaw_half_span_m=float(jaw_half_span_m),
        table_z_fn=lambda x, y: float(table_z_m),
        timeout_s=float(timeout_s),
        log=print,
    )


def native(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [native(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def new_result_dir(project_root: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = Path(project_root) / "Log" / "touch" / stamp
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_result(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(native(payload), indent=2, ensure_ascii=False) + "\n")
    return path


def empty_result() -> dict[str, Any]:
    return {
        "schema": "touch_test/v1",
        "layer0_user": {
            "fingertips_meet_when_closed": None,
            "motion": None,  # "symmetric" | "one_fixed_one_moving"
            "caliper_link6_to_closed_tip_mm": None,
            "urdf_link6_to_gripper_end_mm": 166.21,
            "note": "fill after the user measures; do not guess",
        },
        "layer1_handeye": None,
        "layer2_tcp": None,
        "layer3_handeye_plus_tcp": None,
        "layer4_vision": None,
        "verdict": None,
    }
