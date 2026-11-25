#!/usr/bin/env python3
"""Offline fit of the vision-vs-teach position bias in Log/stop.

Each sample with teach.T_taught contributes the vector

    e = taught TCP xyz − planned grasp xyz

which is the same split as main._decompose_teach_delta (radial / tangential
/ vertical along the planned grasp azimuth). The block top is remeasured
with ik_candidates.measure_block_frame, the same call --IK uses, and
"taught TCP − block centre" is reported in the base frame and in the
block's short/long/up frame.

Three corrections are fit and scored by leave-one-out 3D residual (mm):

  1. base_constant     e ≈ c                         (fixed base-frame offset)
  2. range_linear      radial and tangential each a + b * horizontal range;
                       vertical stays a constant
  3. camera_constant   e ≈ R_cam2base @ c_cam        (fixed camera-frame offset)

Nothing is applied to the robot. The fit is written to Log/teach/bias_fit.json.

    python scripts/analysis/teach_bias_analysis.py
    python scripts/analysis/teach_bias_analysis.py --selftest
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.camera_utils import compose_cam_to_base_transform, load_config  # noqa: E402
from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402

CFG = load_config(PROJECT_ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from utils import ik_candidates as ikc  # noqa: E402

STOP_ROOT = PROJECT_ROOT / "Log" / "stop"
OUT_PATH = PROJECT_ROOT / "Log" / "teach" / "bias_fit.json"
# Reporting flag only. It is not a parameter of any fit.
OUTLIER_RMS_FACTOR = 2.0


def _radial_frame(xy: np.ndarray) -> tuple[float, float, float]:
    """Azimuth of a horizontal point, same convention as
    main._decompose_teach_delta (obj_xy = planned grasp xy)."""
    az = math.atan2(float(xy[1]), float(xy[0]))
    return az, math.cos(az), math.sin(az)


def _split_rtv(e_m: np.ndarray, xy: np.ndarray) -> tuple[float, float, float]:
    """(radial, tangential, vertical) metres. Matches
    main._decompose_teach_delta lines that form radial_mm / tangential_mm."""
    _, ca, sa = _radial_frame(xy)
    return (float(e_m[0] * ca + e_m[1] * sa),
            float(-e_m[0] * sa + e_m[1] * ca),
            float(e_m[2]))


def _join_rtv(radial: float, tangential: float, vertical: float, xy: np.ndarray) -> np.ndarray:
    _, ca, sa = _radial_frame(xy)
    return np.array([
        radial * ca - tangential * sa,
        radial * sa + tangential * ca,
        vertical,
    ], dtype=np.float64)


def _stats_mm(resid_m: np.ndarray) -> dict[str, float]:
    n = np.linalg.norm(resid_m, axis=1) * 1000.0
    return {
        "rms_mm": float(np.sqrt(np.mean(n ** 2))) if len(n) else float("nan"),
        "max_mm": float(np.max(n)) if len(n) else float("nan"),
        "mean_mm": float(np.mean(n)) if len(n) else float("nan"),
    }


def _loo_constant(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out residuals and the full-data offset (metres)."""
    n = len(E)
    total = E.sum(axis=0)
    full = total / n
    resid = np.empty_like(E)
    for i in range(n):
        c = (total - E[i]) / max(n - 1, 1)
        resid[i] = E[i] - c
    return resid, full


def _loo_range_linear(E: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Radial and tangential = a + b * horizontal range (m). Vertical = constant."""
    r = np.linalg.norm(xy, axis=1)
    rad = np.empty(len(E))
    tang = np.empty(len(E))
    vert = E[:, 2].copy()
    for i, e in enumerate(E):
        rad[i], tang[i], _ = _split_rtv(e, xy[i])
    resid = np.empty_like(E)

    def _fit(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        A = np.column_stack([np.ones(len(idx)), r[idx]])
        ar, *_ = np.linalg.lstsq(A, rad[idx], rcond=None)
        at, *_ = np.linalg.lstsq(A, tang[idx], rcond=None)
        zv = float(np.mean(vert[idx]))
        return ar, at, zv

    full_r, full_t, full_z = _fit(np.arange(len(E)))
    for i in range(len(E)):
        idx = np.array([j for j in range(len(E)) if j != i])
        ar, at, zv = _fit(idx)
        pred_r = float(ar[0] + ar[1] * r[i])
        pred_t = float(at[0] + at[1] * r[i])
        pred = _join_rtv(pred_r, pred_t, zv, xy[i])
        resid[i] = E[i] - pred
    params = {
        "radial_intercept_m": float(full_r[0]),
        "radial_per_m": float(full_r[1]),
        "tangential_intercept_m": float(full_t[0]),
        "tangential_per_m": float(full_t[1]),
        "vertical_m": float(full_z),
        "range_reference": "horizontal distance of the planned grasp xy from the base origin",
    }
    return resid, params


def _loo_camera(E: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """e ≈ R @ c, c a constant camera-frame translation."""
    n = len(E)

    def _fit(idx: np.ndarray) -> np.ndarray:
        A = np.concatenate([R[i] for i in idx], axis=0)
        b = np.concatenate([E[i] for i in idx], axis=0)
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
        return c

    full = _fit(np.arange(n))
    resid = np.empty_like(E)
    for i in range(n):
        c = _fit(np.array([j for j in range(n) if j != i]))
        resid[i] = E[i] - R[i] @ c
    return resid, full


def _resolve_T_cam2base(info: dict[str, Any]) -> tuple[Optional[np.ndarray], str]:
    """Prefer the stored matrix. Otherwise rebuild the same product
    compose_cam_to_base_transform(T_tcp, T_hand_eye) uses at snapshot time.
    The TCP at the stopped grasp is T_stop_actual."""
    if info.get("T_cam2base") is not None:
        return np.asarray(info["T_cam2base"], dtype=np.float64), "info.T_cam2base"
    T_tcp = info.get("T_stop_actual")
    T_he = info.get("T_hand_eye")
    if T_tcp is None or T_he is None:
        return None, "missing T_cam2base and cannot rebuild (need T_stop_actual and T_hand_eye)"
    T = compose_cam_to_base_transform(np.asarray(T_tcp, dtype=np.float64),
                                      np.asarray(T_he, dtype=np.float64), CFG)
    return T, "reconstructed: compose_cam_to_base_transform(T_stop_actual, T_hand_eye)"


def _load_sample(directory: Path) -> dict[str, Any]:
    info = json.loads((directory / "info.json").read_text())
    teach = info.get("teach") if isinstance(info.get("teach"), dict) else None
    if not teach or "T_taught" not in teach:
        return {"dir": directory.name, "usable": False, "reason": "no teach.T_taught"}
    g6 = info.get("final_grasp6d") or info.get("raw_grasp6d")
    if g6 is None:
        return {"dir": directory.name, "usable": False,
                "reason": "no final_grasp6d or raw_grasp6d; cannot form taught−planned"}
    T_taught = np.asarray(teach["T_taught"], dtype=np.float64)
    T_plan = pose6d_to_mat4(*[float(v) for v in g6])
    e = T_taught[:3, 3] - T_plan[:3, 3]
    plan_xy = T_plan[:2, 3]
    radial, tangential, vertical = _split_rtv(e, plan_xy)
    recorded = ((info.get("delta") or {}).get("delta_vs_planned") or {})
    T_c2b, cam_source = _resolve_T_cam2base(info)
    sample: dict[str, Any] = {
        "dir": directory.name,
        "usable": True,
        "class_name": info.get("class_name"),
        "planned_xyz_m": T_plan[:3, 3].tolist(),
        "taught_xyz_m": T_taught[:3, 3].tolist(),
        "error_base_m": e.tolist(),
        "error_radial_mm": radial * 1000.0,
        "error_tangential_mm": tangential * 1000.0,
        "error_vertical_mm": vertical * 1000.0,
        "range_m": float(np.linalg.norm(plan_xy)),
        "delta_vs_planned": recorded,
        "T_cam2base_source": cam_source,
        "block_frame": None,
        "block_reason": None,
    }
    if T_c2b is None:
        sample["block_reason"] = cam_source
        return sample
    sample["R_cam2base"] = T_c2b[:3, :3]
    depth_path = directory / "depth_mm.png"
    mask_path = directory / "mask.png"
    if not depth_path.is_file() or not mask_path.is_file() or info.get("K") is None:
        sample["block_reason"] = "missing depth_mm.png, mask.png, or K; block frame not recomputed"
        return sample
    if info.get("rotation_cam") is None or info.get("position_cam_m") is None:
        sample["block_reason"] = "missing rotation_cam or position_cam_m; block frame not recomputed"
        return sample
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    gcfg = (CFG.get("grasp_pipeline") or {}).get("grasp") or {}
    grasp = SimpleNamespace(
        rotation=np.asarray(info["rotation_cam"]),
        position=np.asarray(info["position_cam_m"]),
        mask=mask,
    )
    frame = ikc.measure_block_frame(
        grasp, depth, np.asarray(info["K"]), T_c2b,
        erode_px=int(gcfg.get("mask_erode_px", 3)),
        band_m=float(gcfg.get("top_band_m", 0.008)),
        min_points=int(gcfg.get("min_cloud_points", 30)),
    )
    if frame is None:
        sample["block_reason"] = "measure_block_frame returned None"
        return sample
    center = np.array([frame["center_xy"][0], frame["center_xy"][1], frame["z_top"]], dtype=np.float64)
    d = T_taught[:3, 3] - center
    e_s = np.asarray(frame["e_short"], dtype=np.float64)
    e_l = np.asarray(frame["e_long"], dtype=np.float64)
    sample["block_frame"] = {
        "center_xy": frame["center_xy"],
        "z_top": frame["z_top"],
        "short_az_deg": frame["short_az_deg"],
        "axis_source": frame.get("axis_source"),
    }
    sample["taught_minus_block_base_m"] = d.tolist()
    sample["taught_in_block_m"] = {
        "along_short": float(d @ e_s),
        "along_long": float(d @ e_l),
        "above_top": float(d[2]),
    }
    return sample


def _fit(samples: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [s for s in samples if s.get("usable")]
    E = np.array([s["error_base_m"] for s in usable], dtype=np.float64)
    xy = np.array([s["planned_xyz_m"][:2] for s in usable], dtype=np.float64)
    names = [s["dir"] for s in usable]
    raw = _stats_mm(E)
    models: dict[str, Any] = {}
    if len(usable) < 3:
        return {"n": len(usable), "raw": raw, "models": {}, "note": "fewer than 3 usable samples"}

    resid_c, c_full = _loo_constant(E)
    models["base_constant"] = {
        "description": "fixed offset in the base frame, added to the planned grasp position",
        "params_m": {"x": float(c_full[0]), "y": float(c_full[1]), "z": float(c_full[2])},
        "loo": _stats_mm(resid_c),
        "loo_residual_mm": (np.linalg.norm(resid_c, axis=1) * 1000.0).tolist(),
    }
    resid_l, p_lin = _loo_range_linear(E, xy)
    models["range_linear"] = {
        "description": "radial and tangential are each a + b * horizontal range; vertical is a constant",
        "params": p_lin,
        "loo": _stats_mm(resid_l),
        "loo_residual_mm": (np.linalg.norm(resid_l, axis=1) * 1000.0).tolist(),
    }
    cam_idx = [i for i, s in enumerate(usable) if s.get("R_cam2base") is not None]
    if len(cam_idx) >= 3:
        R = np.stack([usable[i]["R_cam2base"] for i in cam_idx])
        Ec = E[cam_idx]
        resid_cam, c_cam = _loo_camera(Ec, R)
        # Scatter LOO residuals back; samples without R are omitted from this model.
        models["camera_constant"] = {
            "description": "fixed offset in the camera frame (R_cam2base @ c), a depth or calibration translation",
            "n": len(cam_idx),
            "params_m": {"x": float(c_cam[0]), "y": float(c_cam[1]), "z": float(c_cam[2])},
            "loo": _stats_mm(resid_cam),
            "loo_residual_mm": (np.linalg.norm(resid_cam, axis=1) * 1000.0).tolist(),
            "dirs": [names[i] for i in cam_idx],
        }
    else:
        models["camera_constant"] = {"n": len(cam_idx), "note": "fewer than 3 samples with a camera pose"}

    best_name, best = min(
        ((k, m) for k, m in models.items() if "loo" in m),
        key=lambda kv: kv[1]["loo"]["rms_mm"],
    )
    resid = np.array(best["loo_residual_mm"], dtype=np.float64)
    dirs = best.get("dirs", names)
    outliers = [dirs[i] for i, v in enumerate(resid) if v > OUTLIER_RMS_FACTOR * best["loo"]["rms_mm"]]
    return {
        "n": len(usable),
        "raw": raw,
        "models": models,
        "best": best_name,
        "outliers": outliers,
        "outlier_rule": f"leave-one-out residual > {OUTLIER_RMS_FACTOR} × that model's RMS (report only)",
    }


def _print_report(skipped: list[dict[str, Any]], samples: list[dict[str, Any]], fit: dict[str, Any]) -> None:
    usable = [s for s in samples if s.get("usable")]
    print(f"teach samples {len(usable) + len(skipped)}  usable {len(usable)}  skipped {len(skipped)}")
    for s in skipped:
        print(f"  skip {s['dir']}: {s['reason']}")
    no_block = [s["dir"] for s in usable if s.get("block_frame") is None]
    if no_block:
        print("block frame not recomputed:")
        for name in no_block:
            reason = next(s["block_reason"] for s in usable if s["dir"] == name)
            print(f"  {name}: {reason}")
    rad = np.array([s["error_radial_mm"] for s in usable])
    tang = np.array([s["error_tangential_mm"] for s in usable])
    vert = np.array([s["error_vertical_mm"] for s in usable])
    print(f"taught − planned   radial {rad.mean():+.1f} mm "
          f"({rad.min():+.1f}..{rad.max():+.1f}, {(rad < 0).sum()}/{len(rad)} negative)")
    print(f"                   tangential {tang.mean():+.1f} mm "
          f"({(tang < 0).sum()}/{len(tang)} negative)")
    print(f"                   vertical {vert.mean():+.1f} mm "
          f"({(vert > 0).sum()}/{len(vert)} positive)")
    print(f"uncorrected 3D    RMS {fit['raw']['rms_mm']:.1f} mm   max {fit['raw']['max_mm']:.1f} mm")
    print(f"{'model':<18} {'n':>4} {'LOO RMS mm':>12} {'LOO max mm':>12}")
    for name, model in fit["models"].items():
        if "loo" not in model:
            print(f"{name:<18} {model.get('n', 0):4d}  {model.get('note', '')}")
            continue
        print(f"{name:<18} {model.get('n', fit['n']):4d} {model['loo']['rms_mm']:12.1f} {model['loo']['max_mm']:12.1f}")
    print(f"best: {fit.get('best')}   outliers: {fit.get('outliers') or 'none'}")


def _write(payload: dict[str, Any]) -> Path:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Drop the rotation matrices; they are large and not part of the fit.
    def clean(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k != "R_cam2base"}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    OUT_PATH.write_text(json.dumps(clean(payload), indent=2) + "\n")
    return OUT_PATH


def analyze(root: Path = STOP_ROOT) -> dict[str, Any]:
    skipped: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    if not root.is_dir():
        raise FileNotFoundError(root)
    for info_path in sorted(root.glob("*/info.json")):
        sample = _load_sample(info_path.parent)
        if not sample.get("usable"):
            skipped.append(sample)
        else:
            samples.append(sample)
    fit = _fit(samples)
    payload = {"skipped": skipped, "samples": samples, "fit": fit}
    return payload


def _selftest() -> int:
    """Known biases. Constant and camera-frame offsets must come back,
    and the matching model's leave-one-out RMS must beat the raw error."""
    rng = np.random.default_rng(0)
    n = 12
    xy = rng.uniform(0.25, 0.45, (n, 2))
    # Spread the camera orientations so a camera-frame offset is identifiable.
    angles = np.linspace(0.2, 1.4, n)
    R = np.zeros((n, 3, 3))
    for i, a in enumerate(angles):
        ca, sa = math.cos(a), math.sin(a)
        R[i] = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])

    def _check(name: str, E: np.ndarray, which: str) -> bool:
        samples = []
        for i in range(n):
            samples.append({
                "dir": f"s{i}",
                "usable": True,
                "error_base_m": E[i].tolist(),
                "planned_xyz_m": [float(xy[i, 0]), float(xy[i, 1]), 0.02],
                "R_cam2base": R[i],
            })
        fit = _fit(samples)
        raw = fit["raw"]["rms_mm"]
        got = fit["models"][which]["loo"]["rms_mm"]
        ok = fit["best"] == which and got < raw * 0.5
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} best={fit['best']} loo={got:.2f} raw={raw:.2f}")
        return ok

    e_const = np.array([-0.016, -0.010, 0.009]) + rng.normal(0, 0.001, (n, 3))
    # Camera x, so the base-frame error rotates with the wrist. A fixed
    # base offset cannot follow it.
    c_cam = np.array([0.02, 0.0, 0.0])
    e_cam = np.einsum("nij,j->ni", R, c_cam) + rng.normal(0, 0.0005, (n, 3))
    ok = _check("base constant", e_const, "base_constant")
    ok = _check("camera constant", e_cam, "camera_constant") and ok
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stop-root", type=Path, default=STOP_ROOT)
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    payload = analyze(args.stop_root)
    _print_report(payload["skipped"], payload["samples"], payload["fit"])
    path = _write(payload)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
