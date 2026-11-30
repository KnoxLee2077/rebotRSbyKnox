#!/usr/bin/env python3
"""20261128-02 VLM grasp-advisor offline evaluator (L5, zero hardware).

Feeds wrist crops to the local Ollama VLM (``vlm_advisor.base_url``) and
scores the 6-dim strategy JSON compliance + latency; ``--with-ik``
additionally runs the REAL scored attitude selection on the RS URDF
(offline, same harness as tests/test_side_flag.py) to print the
"no-VLM vs VLM-biased" winner comparison.

    python scripts/analysis/vlm_grasp_advisor_eval.py --selftest
    python scripts/analysis/vlm_grasp_advisor_eval.py --log-dir Log/stop --limit 15
    python scripts/analysis/vlm_grasp_advisor_eval.py --custom-dir /path/to/imgs --modes fast,deep --with-ik
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from utils.grasp_vlm_advisor import (  # noqa: E402
    GraspStrategyAdvice, OllamaGraspAdvisorClient, VlmAdvisorConfig,
    VlmAdvisorWorker, apply_vlm_advice_to_att_cfg,
    build_geom_summary, build_grasp_strategy_prompt,
    fallback_auto_advice, parse_vlm_advisor_config,
    prepare_vlm_crop_jpeg,
)

_IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
_SKIP_NAME_TOKENS = ("mask", "depth", "annotated", "display", "thumb")


def _iter_images(log_dir: Path, custom_dir: Optional[Path],
                 limit: int) -> list[Path]:
    cands: list[Path] = []
    if custom_dir is not None:
        cands = sorted(p for p in custom_dir.rglob("*")
                       if p.suffix.lower() in _IMG_SUFFIXES)
    elif log_dir is not None and log_dir.is_dir():
        for sub in sorted(log_dir.iterdir()):
            if not sub.is_dir():
                continue
            imgs = [p for p in sub.iterdir()
                    if p.suffix.lower() in _IMG_SUFFIXES]
            imgs.sort(key=lambda p: (
                2 if any(t in p.name.lower() for t in _SKIP_NAME_TOKENS)
                else (0 if any(t in p.name.lower() for t in ("color", "snapshot"))
                      else 1),
                p.name))
            if imgs:
                cands.append(imgs[0])
            if len(cands) >= max(limit, 1):
                break
    return cands[:limit]


def _load_info(img: Path) -> dict[str, Any]:
    info = img.parent / "info.json"
    if not info.is_file():
        # Log/stop/<stamp>_<class>/info.json sits next to the images.
        return {}
    try:
        return json.loads(info.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _geom_from_info(info: dict[str, Any], fallback_cls: str) -> dict[str, Any]:
    def _dig(*keys: str) -> Any:
        cur: Any = info
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur

    cls = str(_dig("best", "class_name") or _dig("class_name")
              or fallback_cls or "object")
    dims = _dig("best", "dims_m") or _dig("dims_m") or {}
    jw = (dims or {}).get("jaw_width_m") or _dig("jaw_width_m")
    ol = (dims or {}).get("object_length_m") or _dig("object_length_m")
    hm = (dims or {}).get("height_m")
    if hm is None:
        z_top = _dig("object_top_z_m") or _dig("base_frame_grasp", "measure", "z_top")
        z_tbl = _dig("base_frame_grasp", "z_floor_table_m")
        if z_tbl is None:
            z_tbl = _dig("grasp_cfg", "table_z_m") or 0.0
        try:
            if z_top is not None and float(z_top) - float(z_tbl) > 0.005:
                hm = float(z_top) - float(z_tbl)
        except (TypeError, ValueError):
            hm = None
    reach = _dig("best_reach_m") or _dig("reach_m")
    g = build_geom_summary(
        type("G", (), {"class_name": cls,
                       "jaw_width_m": jw,
                       "object_length_m": ol,
                       "height_m": hm})(),
        reach_m=reach, nearby_hint=None)
    return g


class _Stats:
    def __init__(self) -> None:
        self.n = 0
        self.vlm_ok = 0
        self.lat: list[float] = []

    def add(self, adv: GraspStrategyAdvice) -> None:
        self.n += 1
        if adv.source == "vlm":
            self.vlm_ok += 1
            self.lat.append(float(adv.latency_ms))

    def pct(self, q: float) -> float:
        if not self.lat:
            return float("nan")
        return float(np.percentile(np.asarray(self.lat), q))

    def report(self, mode: str) -> str:
        return (f"[{mode}] n={self.n} vlm_ok={self.vlm_ok} "
                f"json_rate={self.vlm_ok / max(self.n, 1) * 100:.0f}% "
                f"P50={self.pct(50):.0f}ms P95={self.pct(95):.0f}ms")


def _run_images(client: OllamaGraspAdvisorClient, cfg: VlmAdvisorConfig,
                images: list[Path], modes: list[str],
                geom_fn) -> dict[str, _Stats]:
    stats = {m: _Stats() for m in modes}
    for img in images:
        bgr = cv2.imread(str(img))
        if bgr is None:
            continue
        info = _load_info(img)
        geom = geom_fn(info, img.parent.name)
        for mode in modes:
            t0 = time.perf_counter()
            jpeg = prepare_vlm_crop_jpeg(bgr, None,
                                         max_side_px=cfg.max_image_side_px,
                                         expand_ratio=cfg.crop_expand_ratio,
                                         jpeg_quality=cfg.jpeg_quality)
            adv = client.infer(jpeg, geom, mode_override=mode)
            adv.latency_ms = (time.perf_counter() - t0) * 1000.0
            stats[mode].add(adv)
            flag = "OK " if adv.source == "vlm" else "FB "
            print(f"{flag}{mode:>4} {img.parent.name[:44]:<44} "
                  f"{adv.tilt_band:<15} {adv.approach_dir:<10} "
                  f"{adv.open_axis_pref:<5} up={int(adv.keep_upright)} "
                  f"conf={adv.confidence:.2f} {adv.latency_ms:.0f}ms "
                  f"{adv.thought[:30]}")
    return stats


def _with_ik_table(cfg: VlmAdvisorConfig, advice: GraspStrategyAdvice,
                   geom: dict[str, Any]) -> str:
    """Best-effort real-URDF select comparison (needs pinocchio)."""
    try:
        import math
        from utils.attitude_candidates import (
            apply_side_preset, kinematics_for, parse_attitude_config,
            select_attitude_grasp)
        from utils.base_frame_grasp import build_base_frame_grasp  # noqa: F401
        from utils.grasp_flow import _ik_chain_for_plan
        from scripts.checks.ik_steepest_offline_check import (
            _make_block_detection)
        root = PROJECT_ROOT
        from utils.camera_utils import load_config
        full = load_config(root / "config" / "default.yaml")
        gcfg = copy.deepcopy(full["grasp_pipeline"]["grasp"])
        apply_side_preset(gcfg, preset="auto")
        att = parse_attitude_config(gcfg)
        eff = apply_vlm_advice_to_att_cfg(att, advice, cfg)
        kin = kinematics_for()
        ik, q0 = _ik_chain_for_plan(
            None, {"x": 0.212132, "y": -0.212132, "z": 0.3,
                   "roll": 0.0, "pitch": 0.7, "yaw": -0.7853981634},
            min_joint_margin_rad=math.radians(10.0))
        reach = float((geom or {}).get("reach_mm") or 450.0)
        p = np.array([reach / 1000.0 * 0.7, reach / 1000.0 * 0.7, 0.035])
        grasp, depth, K, T_cb = _make_block_detection(
            p, short_dir_xy=np.array([0.7, 0.7, 0.0]),
            jaw_width_m=float((geom or {}).get("jaw_width_mm") or 35.0) / 1000.0,
            object_length_m=float((geom or {}).get("object_length_mm") or 67.0) / 1000.0)
        kw = dict(table_z_fn=lambda x, y: 0.0, ik_check=ik, q_seed=q0, kin=kin,
                  grasp_cfg=gcfg["attitude_select"] and gcfg or gcfg,
                  ik_cfg=(gcfg.get("ik_candidates") or {}),
                  max_joint_vel=0.9, log=lambda *a, **k: None,
                  measure_mode="center_pixel", pregrasp_offset_m=0.08,
                  insertion_depth_m=0.026, table_z_m=0.0, min_base_z_m=-0.01,
                  fingertip_clearance_m=0.005, top_band_m=0.008, erode_px=3,
                  min_cloud_points=30, steepest_max_tilt_deg=40.0,
                  steepest_step_deg=5.0, steepest_square_ratio=1.3,
                  steepest_max_open_m=0.075, fingertip_beyond_tcp_m=0.0,
                  max_reach_m=0.0)
        g0, _p0, i0 = select_attitude_grasp(grasp, depth, K, T_cb,
                                            att_cfg=att, **kw)
        g1, _p1, i1 = select_attitude_grasp(grasp, depth, K, T_cb,
                                            att_cfg=eff if eff is not None else att,
                                            **kw)

        def _w(i: dict[str, Any]) -> str:
            a = i.get("attitude_select") or {}
            ranking = a.get("ranking") or []
            top = ranking[0] if isinstance(ranking, list) and ranking else {}
            fam = top.get("family", a.get("family", "?"))
            tilt = top.get("tilt_deg", a.get("tilt_deg", "?"))
            axis = top.get("open_axis", a.get("open_axis", "?"))
            vkey = top.get("variant_key", a.get("variant_key", "?"))
            return f"{fam}/tilt={tilt} axis={axis} key={vkey}"

        return f"noVLM[{_w(i0) if g0 is not None else i0.get('rejected','?')}] " \
               f"-> VLM[{_w(i1) if g1 is not None else i1.get('rejected','?')}]"
    except Exception as exc:
        return f"with-ik skipped: {type(exc).__name__}: {exc}"


def _selftest() -> int:
    """Fully offline: synthetic image + MockTransport client."""
    import httpx

    cfg = parse_vlm_advisor_config({"vlm_advisor": {"mode": "fast",
                                                  "min_confidence": 0.5}})
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 80), (220, 160), (40, 40, 200), -1)
    jpeg = prepare_vlm_crop_jpeg(img, (100, 80, 220, 160), max_side_px=448,
                                 expand_ratio=1.8, jpeg_quality=85)
    assert jpeg[:2] == b"\xff\xd8", "not a JPEG"
    dec = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert dec is not None and max(dec.shape[:2]) <= 448
    tiny = prepare_vlm_crop_jpeg(np.zeros((32, 32, 3), np.uint8), None)
    assert cv2.imdecode(np.frombuffer(tiny, np.uint8), cv2.IMREAD_COLOR) is not None
    prompt = build_grasp_strategy_prompt(
        {"class_name": "water bottle", "jaw_width_mm": 60.0,
         "object_length_mm": 60.0, "reach_mm": 450.0,
         "nearby_hint": "1 other"})
    assert "water bottle" in prompt and "<=" not in prompt.replace("<=35", "")

    payload_seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": cfg.fast_model}, {"name": cfg.deep_model}]})
        payload_seen.update(json.loads(request.content.decode()))
        return httpx.Response(200, json={"message": {"role": "assistant",
            "content": json.dumps({
                "thought": "立瓶防洒，侧向夹持", "tilt_band": "lateral",
                "approach_dir": "from_left", "target_part": "body",
                "open_axis_pref": "short", "keep_upright": True,
                "force_level": "gentle", "confidence": 0.91})}})

    transport = httpx.MockTransport(handler)
    client = OllamaGraspAdvisorClient(cfg, transport=transport)
    ok, msg = client.health_check()
    assert ok, msg
    adv = client.infer(jpeg, {"class_name": "water bottle"})
    assert adv.source == "vlm" and adv.tilt_band == "lateral" \
        and adv.keep_upright and abs(adv.confidence - 0.91) < 1e-6
    assert payload_seen["model"] == cfg.fast_model
    assert payload_seen["options"]["num_ctx"] == 2048
    adv_d = client.infer(jpeg, {}, mode_override="deep")
    assert payload_seen["model"] == cfg.deep_model
    assert payload_seen["options"]["num_predict"] == cfg.deep_num_predict
    assert adv_d.mode == "deep"

    # failure paths -> fallback, never raise
    for bad in (
            lambda r: httpx.Response(500, text="boom"),
            lambda r: httpx.Response(200, json={"message": {"content": "{bad json"}}),
            lambda r: httpx.Response(200, json={"message": {"content": json.dumps({
                "thought": "x", "tilt_band": "weird", "approach_dir": "auto",
                "target_part": "center", "open_axis_pref": "auto",
                "keep_upright": False, "force_level": "normal",
                "confidence": 0.9})}}),
            lambda r: (_ for _ in ()).throw(httpx.TimeoutException("t")),
    ):
        c2 = OllamaGraspAdvisorClient(
            cfg, transport=httpx.MockTransport(lambda r: bad(r)))
        a2 = c2.infer(jpeg, {})
        assert a2.source == "fallback", a2

    # worker cache + apply bias
    worker = VlmAdvisorWorker(
        parse_vlm_advisor_config({"vlm_advisor": {"idle_stable_s": 0.01,
                                                "cache_ttl_s": 60.0}}),
        client=client)
    try:
        geom = {"class_name": "water bottle"}
        worker.submit(img, (100, 80, 220, 160), geom, (0.3, 0.1))
        deadline = time.monotonic() + 3.0
        hit = None
        while time.monotonic() < deadline:
            hit = worker.get_cached(xy_m=(0.3, 0.1), class_name="water bottle")
            if hit is not None:
                break
            time.sleep(0.02)
        assert hit is not None and hit.cache_hit and hit.source == "vlm"
        assert worker.get_cached(xy_m=(0.9, 0.9)) is None  # pos tol miss
        fb = fallback_auto_advice("x")
        assert apply_vlm_advice_to_att_cfg(None, fb, cfg) is None
    finally:
        worker.close()

    from utils.attitude_candidates import AttitudeConfig
    att = AttitudeConfig(mode="scored")
    assert apply_vlm_advice_to_att_cfg(att, fb, cfg) is att  # fallback -> same
    low = GraspStrategyAdvice(source="vlm", confidence=0.1)
    assert apply_vlm_advice_to_att_cfg(att, low, cfg) is att  # below min_conf
    good = GraspStrategyAdvice(source="vlm", confidence=0.9,
                               tilt_band="lateral", approach_dir="from_left",
                               open_axis_pref="short")
    eff = apply_vlm_advice_to_att_cfg(att, good, cfg)
    assert eff is not att and eff.target_tilt_deg == 60.0
    assert eff.preferred_heading_sign == -1 and eff.open_axis_pref_weight > 0
    print("[selftest] PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--log-dir", default="Log/stop")
    ap.add_argument("--custom-dir", default=None)
    ap.add_argument("--modes", default="fast", help="comma list e.g. fast,deep")
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--with-ik", action="store_true",
                    help="also run the real scored selection comparison")
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()
    if args.selftest:
        return _selftest()

    cfg = parse_vlm_advisor_config(
        {"vlm_advisor": ({"base_url": args.base_url}
                         if args.base_url else {})})
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    images = _iter_images(Path(args.log_dir),
                          Path(args.custom_dir) if args.custom_dir else None,
                          max(1, int(args.limit)))
    print(f"[eval] {len(images)} image(s), modes={modes}, url={cfg.base_url}")
    if not images:
        print("[eval] no images found")
        return 1
    client = OllamaGraspAdvisorClient(cfg)
    try:
        ok, msg = client.health_check()
        print(f"[eval] health: {ok} {msg}")
        stats = _run_images(client, cfg, images, modes,
                            lambda info, name: _geom_from_info(info, name))
        for m, s in stats.items():
            print(s.report(m))
        if args.with_ik:
            print("[eval] --with-ik comparison (synthetic block @ class dims):")
            for img in images[:3]:
                bgr = cv2.imread(str(img))
                if bgr is None:
                    continue
                jpeg = prepare_vlm_crop_jpeg(bgr, None,
                                             max_side_px=cfg.max_image_side_px,
                                             expand_ratio=cfg.crop_expand_ratio,
                                             jpeg_quality=cfg.jpeg_quality)
                geom = _geom_from_info(_load_info(img), img.parent.name)
                adv = client.infer(jpeg, geom, mode_override=modes[0])
                print(f"  {img.parent.name[:40]:<40} {_with_ik_table(cfg, adv, geom)}")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
