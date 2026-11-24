#!/usr/bin/env python3
"""T1 baseline profiler for the cpp_core planner-backend task (20261124-01).

Replays the recorded Log/stop/20261123-* sessions through
``select_attitude_grasp`` (the --side selection chain) and measures:

  * candidate-count distribution per session;
  * probe-free wall-clock of ``select_attitude_grasp`` (mean/P50/P95/max);
  * cProfile share of ``solve_ik`` (incl. ``_damped_step_with_active_limits``),
    ``plan_safe_duration``, ``geodesic_q_samples`` and ``check_points``;
  * per-call ``ik_check``/solve_ik cost in microseconds;
  * per-session selection signature (winner variant_key, feasible set,
    dead_stage multiset) — the T2 bitwise gate and the T4 parity gate
    consume this.

Offline reconstruction notes (documented, not silently assumed):
  * detection fields (mask/position/rotations/jaw/length) come from each
    session's info.json + mask.png + depth_mm.png;
  * ``grasp_cfg`` is the RECORDED grasp_cfg (already has --side preset
    weights applied); every other yaml value is today's default.yaml;
  * q_seed = solve_ik(observe6d) for reobserved sessions (the arm sat at
    that pose when the refine ran — the closest recoverable seed), the
    ready-pose IK solution otherwise — identical convention to
    ``_ik_chain_for_plan(None, ...)``;
  * ``prefer_variant_keys`` replays the recorded
    ``preplan_at_ready.prefer_keys`` list (fast-refine path);
    ``--no-prefer`` forces the full-pool call for every session;
  * ``failed_keys`` is runtime state and not logged -> replayed as ().

Extra (read-only) analyses:
  * dt>6 ms stall attribution over Log/trace/*.npz, aligned with marks;
  * libmotor_abi load/version probe. Single-frame SEND time stays
    "pending T8" — no powered hardware here.

Backend plumbing: ``--planner-backend cpp`` wraps ``ik_check`` with the
_cpp_planner marker exactly like ``make_controller_ik_check`` does after
T4 lands (resolved through utils.cpp_backend so the profiler works both
before and after the .so exists).
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import math
import pstats
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SDK_ROOT = PROJECT_ROOT.parent / "reBotArm_control_py"
for p in (str(PROJECT_ROOT), str(SDK_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from reBotArm_control_py.kinematics.inverse_kinematics import (  # noqa: E402
    IKParams, pos_rot_to_se3, solve_ik)
from reBotArm_control_py.kinematics.robot_model import (  # noqa: E402
    get_end_effector_frame, load_robot_model)
from utils.attitude_candidates import (  # noqa: E402
    kinematics_for, parse_attitude_config, select_attitude_grasp)
from utils.base_frame_grasp import (  # noqa: E402
    make_controller_ik_check, plane_height_at)
from utils.camera_utils import load_config  # noqa: E402
from utils.grasp_flow import get_max_joint_vel  # noqa: E402
from utils.ordinary_grasp import GraspPose  # noqa: E402
from utils.side_gates import build_side_env  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402


# ---------------------------------------------------------------------------
# session reconstruction
# ---------------------------------------------------------------------------

def _read_png(path: Path, flag: int):
    if not path.exists():
        return None
    import cv2
    return cv2.imread(str(path), flag)


def _resolve_table_plane(info: dict) -> tuple:
    """(table_plane, table_z_fn) — the same rule _run_attitude_select uses:
    plane_correction applied -> already flat; else a recorded plane_fit
    becomes the per-xy table function."""
    import cv2  # noqa: F401  (keeps cv2 import error attribution local)
    pf = info.get("plane_fit")
    pc = info.get("plane_correction") or {}
    table_plane = pf if (pf is not None and not pc.get("applied")) else None
    table_z_m = float((info.get("grasp_cfg") or {}).get("table_z_m", 0.0))
    if table_plane is not None:
        return table_plane, lambda x, y: float(plane_height_at(table_plane, x, y))
    return None, lambda x, y: table_z_m


def load_session(sess_dir: Path, cfg: dict) -> dict:
    info = json.loads((sess_dir / "info.json").read_text())
    gcfg = info["grasp_cfg"]
    bfg = info.get("base_frame_grasp") or {}
    asel = bfg.get("attitude_select") or {}
    reobs = info.get("reobserve") or {}
    depth_mm = _read_png(sess_dir / "depth_mm.png", 2)  # IMREAD_UNCHANGED
    mask_img = _read_png(sess_dir / "mask.png", 0)      # IMREAD_GRAYSCALE
    cx, cy = (int(v) for v in info.get("center_px", (640, 360)))
    grasp = GraspPose(
        class_name=str(info.get("class_name", "block")),
        conf=float(info.get("conf", 0.0)),
        bbox_xyxy=(max(0, cx - 40), max(0, cy - 40), cx + 40, cy + 40),
        center_px=(cx, cy),
        position=np.asarray(info["position_cam_m"], dtype=np.float64),
        rotation=np.asarray(info["rotation_cam"], dtype=np.float64),
        tcp_rotation=np.asarray(info["tcp_rotation_cam"], dtype=np.float64),
        jaw_width_m=float(info["jaw_width_m"]),
        object_length_m=float(info.get("object_length_m", 0.0) or 0.0),
        angle_deg=float(info.get("angle_deg", 0.0)),
        rect_points=np.array([[cx - 20, cy - 40], [cx + 20, cy - 40],
                              [cx + 20, cy + 40], [cx - 20, cy + 40]],
                             dtype=np.float32),
        short_edge_points=np.array([[cx, cy - 40], [cx, cy + 40]], dtype=np.float32),
        valid_depth_pixels=int(info.get("valid_depth_pixels", 0)),
        mask=(None if mask_img is None else (mask_img > 0)),
    )
    table_plane, table_z_fn = _resolve_table_plane(info)
    return {
        "dir": sess_dir.name,
        "info": info,
        "grasp": grasp,
        "depth_mm": depth_mm,
        "K": np.asarray(info["K"], dtype=np.float64),
        "T_cam2base": np.asarray(info["T_cam2base"], dtype=np.float64),
        "measure_mode": str(info.get("measure_mode", "top_surface")),
        "grasp_cfg": gcfg,
        "asel": asel,
        "side_enabled": bool((asel.get("side") or {}).get("enabled")),
        "prefer_keys": list(
            ((asel.get("preplan_at_ready") or {}).get("prefer_keys")) or []),
        "observe6d": reobs.get("observe6d"),
        "table_plane": table_plane,
        "table_z_fn": table_z_fn,
        "recorded_winner": asel.get("variant_key"),
        "recorded_family": asel.get("family"),
        "recorded_n_candidates": asel.get("n_candidates"),
    }


# ---------------------------------------------------------------------------
# offline IK chain (mirrors _ik_chain_for_plan(None, ...) exactly)
# ---------------------------------------------------------------------------

def build_ns():
    """Standalone (model, data, fid, params, n) — the _NS _ik_chain_for_plan
    builds for controller=None, plus the pieces side_env needs."""
    model = load_robot_model()
    data = model.createData()
    fid = model.getFrameId(get_end_effector_frame())
    params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)

    class _NS:
        pass

    ns = _NS()
    ns._model, ns._data, ns._end_frame_id = model, data, fid
    ns._n, ns._ik_solver_params = 6, params
    ns._model_path = None
    return ns


def ready_seed(ns, ready_cfg) -> np.ndarray:
    T_ready = pos_rot_to_se3(
        np.array([ready_cfg.get("x", 0.25), ready_cfg.get("y", 0.0),
                  ready_cfg.get("z", 0.35)], dtype=np.float64),
        roll=float(ready_cfg.get("roll", 0.0)),
        pitch=float(ready_cfg.get("pitch", 0.7)),
        yaw=float(ready_cfg.get("yaw", 0.0)))
    r = solve_ik(ns._model, ns._data, ns._end_frame_id, T_ready,
                 np.zeros(6), ns._ik_solver_params, controlled_joints=6)
    return np.asarray(r.q[:6], dtype=np.float64) if r.success else np.zeros(6)


def session_seed(ns, sess: dict, q_ready: np.ndarray) -> np.ndarray:
    """Refine-call seed: the joints at the observe pose. solve_ik (no margin
    gate) reproduces the measured configuration closest to the ready seed."""
    obs = sess.get("observe6d")
    if obs is not None:
        T = pose6d_to_mat4(*[float(v) for v in obs])
        r = solve_ik(ns._model, ns._data, ns._end_frame_id,
                     pos_rot_to_se3(T[:3, 3].copy(), T[:3, :3].copy()),
                     np.asarray(q_ready, dtype=np.float64),
                     ns._ik_solver_params, controlled_joints=6)
        if r.success:
            return np.asarray(r.q[:6], dtype=np.float64)
    return np.asarray(q_ready, dtype=np.float64)


def make_ik_check(ns, att_cfg, backend: str):
    """make_controller_ik_check with the requested planner backend —
    'cpp' attaches _cpp_planner/_py_peer and routes the check itself
    through IkPlannerCore.solve_ik_checked (T4). An unavailable .so
    raises; never a silent fallback."""
    return make_controller_ik_check(
        ns, min_joint_margin_rad=math.radians(float(att_cfg.ik_margin_deg)),
        planner_backend=backend)


def build_side(ns, cfg_full: dict, sess: dict, att_cfg, lift_check):
    if not sess["side_enabled"]:
        return None
    cfg = dict(cfg_full)
    gp = dict(cfg.get("grasp_pipeline") or {})
    gp["grasp"] = sess["grasp_cfg"]
    cfg["grasp_pipeline"] = gp
    env = build_side_env(
        ns, cfg, att_cfg=att_cfg, grasp_cfg=sess["grasp_cfg"],
        ik_cfg=sess["grasp_cfg"].get("ik_candidates") or {},
        lift_ik_check=lift_check, abort_check=None,
        log=lambda *a, **k: None)
    return env


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------

def _select_kwargs(sess: dict, cfg: dict, ready_cfg: dict) -> dict:
    g = sess["grasp_cfg"]
    return dict(
        table_z_fn=sess["table_z_fn"],
        measure_mode=sess["measure_mode"],
        ready_pitch_rad=float(ready_cfg.get("pitch", 0.7)),
        fixed_pitch_rad=g.get("fixed_pitch_rad"),
        pregrasp_offset_m=float(g.get("pregrasp_offset_m", 0.08)),
        insertion_depth_m=float(g.get("insertion_depth_m", 0.026)),
        table_z_m=float(g.get("table_z_m", 0.0)),
        min_base_z_m=float(g.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(g.get("fingertip_clearance_m", 0.005)),
        top_band_m=float(g.get("top_band_m", 0.008)),
        erode_px=int(g.get("mask_erode_px", 3)),
        min_cloud_points=int(g.get("min_cloud_points", 30)),
        steepest_max_tilt_deg=float(g.get("steepest_max_tilt_deg", 40.0)),
        steepest_step_deg=float(g.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(g.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(g.get("steepest_max_open_m", 0.075)),
        fingertip_beyond_tcp_m=float(g.get("fingertip_beyond_tcp_m", 0.0)),
        table_plane=sess["table_plane"],
        max_reach_m=float(g.get("max_reach_m", 0.45)),
        max_joint_vel=get_max_joint_vel(cfg),
    )


class _IkProbe:
    """Counts ik_check calls and per-call wall time (us). Attributes
    (last_reason, _cpp_planner) pass straight through so the wrapped check
    is behaviour-identical downstream."""

    def __init__(self, check):
        self._check = check
        self.n = 0
        self.us: list[float] = []

    def __call__(self, T, q):
        t0 = time.perf_counter()
        r = self._check(T, q)
        self.us.append((time.perf_counter() - t0) * 1e6)
        self.n += 1
        return r

    def __getattr__(self, name):
        return getattr(self._check, name)

    def __setattr__(self, name, value):
        if name in ("_check", "n", "us"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._check, name, value)


def _signature(info: dict) -> dict:
    """Selection signature for T2's bitwise gate / T4 parity: winner +
    feasible set + dead_stage multiset, straight out of attitude_select."""
    a = (info.get("attitude_select") or {})
    cands = a.get("candidates") or []
    return {
        "winner": a.get("variant_key"),
        "family": a.get("family"),
        "score": a.get("score"),
        "n_candidates": a.get("n_candidates"),
        "n_feasible": a.get("n_feasible"),
        "feasible_keys": sorted(
            str(c["variant_key"]) for c in cands if c.get("feasible")),
        "dead_stage_counts": {
            s: sum(1 for c in cands if c.get("dead_stage") == s)
            for s in sorted({str(c.get("dead_stage")) for c in cands
                             if c.get("dead_stage") is not None})},
        "per_candidate": [
            {"variant_key": c.get("variant_key"),
             "feasible": bool(c.get("feasible")),
             "dead_stage": c.get("dead_stage"),
             "score": c.get("score"),
             "terms": c.get("terms") or {}}
            for c in cands],
        "heading_fallback_used": a.get("heading_fallback_used"),
        "fast_refine_used": a.get("fast_refine_used"),
    }


def replay(sess: dict, *, ns, att_cfg, side_env, cfg, ready_cfg,
           backend: str, use_prefer: bool, probe: bool,
           log_quiet: bool = True):
    g = sess["grasp_cfg"]
    q_seed = session_seed(ns, sess, ready_seed(ns, ready_cfg))
    ik_check = make_ik_check(ns, att_cfg, backend)
    if probe:
        ik_check = _IkProbe(ik_check)
    kw = _select_kwargs(sess, cfg, ready_cfg)
    prefer = sess["prefer_keys"] if use_prefer else None
    silent = (lambda *a, **k: None) if log_quiet else print
    t0 = time.perf_counter()
    g6, p6, info = select_attitude_grasp(
        sess["grasp"], sess["depth_mm"], sess["K"], sess["T_cam2base"],
        ik_check=ik_check, q_seed=q_seed,
        kin=kinematics_for(None),
        att_cfg=att_cfg,
        grasp_cfg=g,
        ik_cfg=g.get("ik_candidates") or {},
        failed_keys=(),
        side=side_env,
        prefer_variant_keys=prefer,
        log=silent,
        **kw)
    wall_ms = (time.perf_counter() - t0) * 1e3
    return {
        "g6": g6, "p6": p6, "info": info, "wall_ms": wall_ms,
        "probe": ik_check if probe else None,
        "signature": _signature(info),
    }


# ---------------------------------------------------------------------------
# trace npz stall attribution
# ---------------------------------------------------------------------------

def trace_stall_report(trace_dir: Path, dt_ms: float = 6.0,
                       context_ms: float = 30.0) -> dict:
    """dt>dt_ms stalls vs marks: for every stall tick, the most recent mark
    label (what the pipeline was doing when the loop was starved)."""
    out = {"dt_threshold_ms": dt_ms, "files": {}}
    for npz in sorted(trace_dir.glob("*.npz")):
        try:
            z = np.load(npz, allow_pickle=True)
            t = np.asarray(z["t"], dtype=np.float64)
            cols = [str(c) for c in z["cols"]]
            data = z["data"]
            marks = json.loads(str(z["marks"][0])) if "marks" in z.files else []
        except Exception as exc:
            out["files"][npz.name] = {"error": str(exc)}
            continue
        dt = np.diff(t) * 1e3
        stalls = np.nonzero(dt > dt_ms)[0]  # gap between tick i and i+1
        cb = data[:, cols.index("cb_ms")] if "cb_ms" in cols else None
        by_label: dict[str, int] = {}
        stall_rows = []
        for i in stalls:
            prev = None
            for m in marks:
                if int(m.get("tick", -1)) <= int(i):
                    prev = m
                else:
                    break
            label = str((prev or {}).get("label") or "<no-mark>")
            by_label[label] = by_label.get(label, 0) + 1
            stall_rows.append({
                "tick": int(i), "dt_ms": round(float(dt[i]), 3),
                "t_mono": round(float(t[i]), 3), "mark": label,
                "cb_ms": (None if cb is None else round(float(cb[i]), 3))})
        out["files"][npz.name] = {
            "n_ticks": int(len(t)),
            "span_s": round(float(t[-1] - t[0]), 3),
            "cb_ms_p50": (None if cb is None else round(float(np.percentile(cb, 50)), 3)),
            "cb_ms_p99": (None if cb is None else round(float(np.percentile(cb, 99)), 3)),
            "dt_gt_2p5ms": int(np.count_nonzero(dt > 2.5)),
            "dt_gt_6ms": int(len(stalls)),
            "dt_max_ms": round(float(dt.max()), 3) if dt.size else 0.0,
            "stalls_by_mark": dict(sorted(by_label.items(),
                                          key=lambda kv: -kv[1])),
            "top_stalls": sorted(stall_rows, key=lambda r: -r["dt_ms"])[:10],
        }
    return out


def abi_probe() -> dict:
    """Version/dlsym probe for libmotor_abi — send timing pending T8."""
    import ctypes
    rep = {"loaded": False, "version": None, "send_us": "pending T8 (no powered hardware)"}
    try:
        lib = ctypes.CDLL("libmotor_abi.so")
        rep["loaded"] = True
        for name in ("motor_abi_version", "mb_abi_version", "motor_abi_version_string"):
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.restype = ctypes.c_char_p
                rep["version"] = fn().decode()
                break
    except OSError as exc:
        rep["error"] = str(exc)
    return rep


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _pct(v: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(v, dtype=np.float64), p)) if v else float("nan")


def _profile_shares(prof: cProfile.Profile) -> dict:
    s = io.StringIO()
    st = pstats.Stats(prof, stream=s)
    st.sort_stats("cumulative")
    total = 0.0
    hits: dict[str, dict[str, float]] = {}
    want = {
        "solve_ik": ("inverse_kinematics.py", "solve_ik"),
        "damped_step": ("inverse_kinematics.py", "_damped_step_with_active_limits"),
        "plan_safe_duration": ("smooth_motion.py", "plan_safe_duration"),
        "geodesic_q_samples": ("side_gates.py", "geodesic_q_samples"),
        "check_points": ("arm_planner.py", "check_points"),
        "select_attitude_grasp": ("attitude_candidates.py", "select_attitude_grasp"),
    }
    for (fn, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
        total = max(total, ct)
        for key, (fpart, npart) in want.items():
            if fn.endswith(fpart) and name == npart:
                h = hits.setdefault(key, {"cum_s": 0.0, "tot_s": 0.0, "calls": 0})
                h["cum_s"] += ct
                h["tot_s"] += tt
                h["calls"] += int(cc)
    return {"total_s": total, "shares": {
        k: {"cum_s": round(v["cum_s"], 6),
            "cum_pct": round(100.0 * v["cum_s"] / max(total, 1e-12), 2),
            "self_s": round(v["tot_s"], 6), "calls": v["calls"]}
        for k, v in hits.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--planner-backend", choices=("python", "cpp", "both"),
                    default="python")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--sessions", type=str,
                    default=str(PROJECT_ROOT / "Log" / "stop" / "20261123-*"))
    ap.add_argument("--trace-dir", type=Path,
                    default=PROJECT_ROOT / "Log" / "trace")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-prefer", action="store_true",
                    help="ignore recorded prefer_keys -> always the full pool")
    ap.add_argument("--no-profile", action="store_true",
                    help="skip the cProfile share pass")
    ap.add_argument("--verbose", action="store_true",
                    help="let select_attitude_grasp print its reports")
    args = ap.parse_args()

    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    ready_cfg = cfg["robot"]["ready_pose"]

    sess_dirs = sorted(Path(p) for p in
                       sorted(__import__("glob").glob(args.sessions)))
    sess_dirs = [d for d in sess_dirs if (d / "info.json").exists()]
    if args.limit:
        sess_dirs = sess_dirs[: args.limit]
    if not sess_dirs:
        print(f"[T1] no sessions under {args.sessions}", file=sys.stderr)
        return 2

    ns = build_ns()
    sessions = [load_session(d, cfg) for d in sess_dirs]
    att_cfgs: dict[str, object] = {}
    for s in sessions:
        key = json.dumps(s["grasp_cfg"].get("attitude_select"), sort_keys=True)
        if key not in att_cfgs:
            att_cfgs[key] = parse_attitude_config(s["grasp_cfg"])
    for s in sessions:
        key = json.dumps(s["grasp_cfg"].get("attitude_select"), sort_keys=True)
        s["att_cfg"] = att_cfgs[key]

    backends = ["python", "cpp"] if args.planner_backend == "both" \
        else [args.planner_backend]
    runs: dict[str, list[dict]] = {}
    ik_us: dict[str, list[float]] = {}
    for backend in backends:
        rows = []
        us_all: list[float] = []
        lift_check = make_controller_ik_check(
            ns, min_joint_margin_rad=math.radians(5.0),
            planner_backend=backend)
        side_envs: dict[str, object] = {}
        for s in sessions:
            if s["side_enabled"] and id(s) not in side_envs:
                side_envs[id(s)] = build_side(
                    ns, cfg, s, s["att_cfg"], lift_check)
        for s in sessions:
            env = side_envs.get(id(s))
            # clean pass (probe-free wall clock)
            r = replay(s, ns=ns, att_cfg=s["att_cfg"], side_env=env,
                       cfg=cfg, ready_cfg=ready_cfg, backend=backend,
                       use_prefer=not args.no_prefer, probe=False,
                       log_quiet=not args.verbose)
            # probe pass (per-call ik cost + call count)
            rp = replay(s, ns=ns, att_cfg=s["att_cfg"], side_env=env,
                        cfg=cfg, ready_cfg=ready_cfg, backend=backend,
                        use_prefer=not args.no_prefer, probe=True,
                        log_quiet=True)
            sig = r["signature"]
            sig_p = rp["signature"]
            sig_same = (sig["winner"] == sig_p["winner"]
                        and sig["feasible_keys"] == sig_p["feasible_keys"]
                        and sig["dead_stage_counts"] == sig_p["dead_stage_counts"])
            us = rp["probe"].us if rp["probe"] is not None else []
            us_all.extend(us)
            rows.append({
                "session": s["dir"], "wall_ms": r["wall_ms"],
                "n_candidates": sig["n_candidates"],
                "n_feasible": sig["n_feasible"],
                "winner": sig["winner"], "family": sig["family"],
                "winner_matches_recorded": sig["winner"] == s["recorded_winner"],
                "ik_calls": (rp["probe"].n if rp["probe"] is not None else 0),
                "ik_us_mean": (float(np.mean(us)) if us else None),
                "probe_signature_consistent": bool(sig_same),
                "signature": sig,
            })
        runs[backend] = rows
        ik_us[backend] = us_all

    # cProfile share pass — one profile over every session (same calls).
    shares = {}
    if not args.no_profile:
        prof = cProfile.Profile()
        env_cache: dict[int, object] = {}
        lift_check = make_controller_ik_check(
            ns, min_joint_margin_rad=math.radians(5.0))
        for s in sessions:  # cProfile share pass stays python-only (attribution)
            if s["side_enabled"] and id(s) not in env_cache:
                env_cache[id(s)] = build_side(
                    ns, cfg, s, s["att_cfg"], lift_check)
            env = env_cache.get(id(s))
            prof.runcall(
                replay, s, ns=ns, att_cfg=s["att_cfg"], side_env=env,
                cfg=cfg, ready_cfg=ready_cfg, backend="python",
                use_prefer=not args.no_prefer, probe=False, log_quiet=True)
        shares = _profile_shares(prof)

    out = {
        "task": "20261124-01 T1 baseline",
        "sessions_dir": args.sessions,
        "n_sessions": len(sessions),
        "use_prefer_keys": not args.no_prefer,
        "runs": {},
        "trace_stalls": trace_stall_report(args.trace_dir),
        "abi": abi_probe(),
        "cprofile_shares_python": shares,
        "notes": {
            "q_seed": "solve_ik(observe6d) for reobserved sessions; ready IK otherwise",
            "failed_keys": "replayed as () (runtime state, not logged)",
            "grasp_cfg": "recorded per-session grasp_cfg (side preset already applied)",
        },
    }
    for backend, rows in runs.items():
        walls = [r["wall_ms"] for r in rows]
        us = ik_us[backend]
        out["runs"][backend] = {
            "wall_ms": {
                "mean": float(np.mean(walls)),
                "p50": _pct(walls, 50), "p95": _pct(walls, 95),
                "max": float(np.max(walls)), "n": len(walls)},
            "ik_call_us": {
                "mean": float(np.mean(us)) if us else None,
                "p50": _pct(us, 50), "p95": _pct(us, 95),
                "n_calls": int(sum(r["ik_calls"] for r in rows))},
            "n_candidates": {
                "min": int(min(r["n_candidates"] or 0 for r in rows)),
                "max": int(max(r["n_candidates"] or 0 for r in rows)),
                "mean": float(np.mean([r["n_candidates"] or 0 for r in rows]))},
            "winner_match_rate": float(np.mean(
                [1.0 if r["winner_matches_recorded"] else 0.0 for r in rows])),
            "sessions": rows,
        }

    if args.json is not None:
        args.json.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"[T1] wrote {args.json}")
    for backend in backends:
        r = out["runs"][backend]
        print(f"[T1] backend={backend} n={len(sessions)} "
              f"wall mean={r['wall_ms']['mean']:.1f}ms "
              f"P50={r['wall_ms']['p50']:.1f}ms "
              f"P95={r['wall_ms']['p95']:.1f}ms "
              f"max={r['wall_ms']['max']:.1f}ms "
              f"ik_calls={r['ik_call_us']['n_calls']} "
              f"ik_us P50={r['ik_call_us']['p50']:.0f}us "
              f"winner_match={r['winner_match_rate'] * 100:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
