"""Offline tests for the 20261128-02 VLM grasp-strategy advisor.

Pure offline: MockTransport HTTP, synthetic images, no Ollama / no motors.
Covers config validation, JPEG crop, client fail-closed paths, worker
cache/quiesce, apply_vlm_advice_to_att_cfg soft-bias mapping, the
attitude_candidates scoring integration, CLI mutual-exclusion gates, and
the eval script --selftest.

Run: python -m pytest tests/test_vlm_advisor.py -q
"""

import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

GRASP_ROOT = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(GRASP_ROOT.parent / "reBotArm_control_py"))

from utils import grasp_vlm_advisor as gva  # noqa: E402
from utils.attitude_candidates import AttitudeConfig  # noqa: E402
from utils.ik_plan import ScorePolicy, score_total  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "grasp_main_vlm", GRASP_ROOT / "scripts" / "main.py")
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)


def _cfg(**kw):
    base = {"vlm_advisor": {"idle_stable_s": 0.02, "cache_ttl_s": 60.0,
                            "timeout_s": 0.5}}
    base["vlm_advisor"].update(kw)
    return gva.parse_vlm_advisor_config(base)


def _img():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 80), (220, 160), (40, 40, 200), -1)
    return img


def _jpeg(img=None):
    return gva.prepare_vlm_crop_jpeg(img if img is not None else _img(),
                                     (100, 80, 220, 160))


_GOOD_JSON = {
    "thought": "立瓶防洒侧夹", "tilt_band": "lateral",
    "approach_dir": "from_left", "target_part": "body",
    "open_axis_pref": "short", "keep_upright": True,
    "force_level": "gentle", "confidence": 0.91,
}


def _mock_client(cfg, payload=None, status=200, seen=None):
    import httpx

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": cfg.fast_model}, {"name": cfg.deep_model}]})
        if seen is not None:
            seen.update(json.loads(request.content.decode()))
        if callable(payload):
            return payload(request)
        return httpx.Response(status, json={
            "message": {"role": "assistant",
                        "content": json.dumps(payload or _GOOD_JSON)}})

    return gva.OllamaGraspAdvisorClient(
        cfg, transport=httpx.MockTransport(handler))


class ParseConfigTests(unittest.TestCase):
    def test_defaults_when_absent(self):
        c = gva.parse_vlm_advisor_config({})
        self.assertFalse(c.enabled)
        self.assertEqual(c.mode, "fast")
        self.assertEqual(c.active_model, "qwen3-vl:4b-instruct")

    def test_yaml_block(self):
        c = gva.parse_vlm_advisor_config(
            {"vlm_advisor": {"mode": "deep", "enabled": True,
                             "timeout_s": 1.5}})
        self.assertTrue(c.enabled)
        self.assertEqual(c.mode, "deep")
        self.assertEqual(c.active_model, "qwen3-vl:4b")
        self.assertEqual(c.active_num_predict, 1024)

    def test_bad_values_raise(self):
        for bad in ({"mode": "x"}, {"num_ctx": 100}, {"max_image_side_px": 64},
                    {"crop_expand_ratio": 0.5}, {"timeout_s": 0},
                    {"min_confidence": 1.5}, {"enabled": "yes"},
                    {"require_server_on_startup": 1}, {"jpeg_quality": 0},
                    {"fast_num_predict": 0}):
            with self.assertRaises(ValueError, msg=str(bad)):
                gva.parse_vlm_advisor_config({"vlm_advisor": bad})


class CropTests(unittest.TestCase):
    def test_bbox_crop_and_resize(self):
        jpeg = _jpeg()
        self.assertTrue(jpeg[:2] == b"\xff\xd8")
        dec = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(dec)
        self.assertLessEqual(max(dec.shape[:2]), 448)

    def test_edge_bbox_clipped(self):
        img = np.zeros((100, 100, 3), np.uint8)
        jpeg = gva.prepare_vlm_crop_jpeg(img, (-50, -50, 10, 10),
                                         max_side_px=64, expand_ratio=2.0)
        dec = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(dec)

    def test_no_bbox_and_tiny(self):
        jpeg = gva.prepare_vlm_crop_jpeg(np.zeros((32, 32, 3), np.uint8), None)
        self.assertIsNotNone(
            cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
        with self.assertRaises(ValueError):
            gva.prepare_vlm_crop_jpeg(np.zeros((10, 10), np.uint8), None)

    def test_crop_does_not_mutate_input_image(self):
        img = _img()
        before = img.copy()
        _ = gva.prepare_vlm_crop_jpeg(img, (100, 80, 220, 160))
        self.assertTrue(np.array_equal(before, img))


class ClientTests(unittest.TestCase):
    def test_trust_env_false(self):
        cfg = _cfg()
        seen_kwargs = {}
        real_client = __import__("httpx").Client

        def spy(**kw):
            seen_kwargs.update(kw)
            return real_client(**kw)

        with mock.patch("httpx.Client", side_effect=spy):
            gva.OllamaGraspAdvisorClient(cfg)
        self.assertIs(seen_kwargs.get("trust_env"), False)

    def test_proxy_env_does_not_break_mock(self):
        cfg = _cfg()
        with mock.patch.dict(os.environ, {"ALL_PROXY": "socks5://127.0.0.1:9"}):
            c = _mock_client(cfg)
            adv = c.infer(_jpeg(), {"class_name": "cup"})
            self.assertEqual(adv.source, "vlm")

    def test_payload_and_modes(self):
        cfg = _cfg()
        seen = {}
        c = _mock_client(cfg, seen=seen)
        c.infer(_jpeg(), {"class_name": "water bottle"})
        self.assertEqual(seen["model"], cfg.fast_model)
        self.assertEqual(seen["options"]["num_ctx"], 2048)
        self.assertIn("format", seen)
        self.assertIn("images", seen["messages"][0])
        c.infer(_jpeg(), {}, mode_override="deep")
        self.assertEqual(seen["model"], cfg.deep_model)
        self.assertEqual(seen["options"]["num_predict"], cfg.deep_num_predict)

    def test_fail_closed_paths(self):
        cfg = _cfg()
        import httpx
        cases = [
            lambda r: httpx.Response(500, text="boom"),
            lambda r: httpx.Response(200, json={"message": {"content": "{bad"}}),
            lambda r: httpx.Response(200, json={"message": {"content": json.dumps(
                {"thought": "x", "tilt_band": "weird", "approach_dir": "auto",
                 "target_part": "center", "open_axis_pref": "auto",
                 "keep_upright": False, "force_level": "normal",
                 "confidence": 0.9})}}),
            lambda r: (_ for _ in ()).throw(httpx.TimeoutException("t")),
            lambda r: httpx.Response(200, json={"message": {"content": json.dumps(
                {**_GOOD_JSON, "confidence": 1.7})}}),
        ]
        for fn in cases:
            c = gva.OllamaGraspAdvisorClient(
                cfg, transport=httpx.MockTransport(lambda r: fn(r)))
            adv = c.infer(_jpeg(), {})
            self.assertEqual(adv.source, "fallback", adv)
            self.assertEqual(adv.tilt_band, "auto")

    def test_health_check(self):
        cfg = _cfg()
        c = _mock_client(cfg)
        ok, _ = c.health_check()
        self.assertTrue(ok)

    def test_deep_mode_uses_deep_timeout(self):
        cfg = _cfg(timeout_s=1.2, deep_timeout_s=42.0)
        seen_timeouts = []

        class _FakeClient:
            def post(self, _url, *, json, timeout):
                seen_timeouts.append((json["model"], float(timeout)))
                return type("R", (), {
                    "status_code": 200,
                    "json": lambda _s: {"message": {"content": _json_str()}},
                })()

        def _json_str():
            return json.dumps(_GOOD_JSON)

        c = gva.OllamaGraspAdvisorClient(cfg, http_client=_FakeClient())
        c.infer(_jpeg(), {"class_name": "cup"}, mode_override="fast")
        c.infer(_jpeg(), {"class_name": "cup"}, mode_override="deep")
        self.assertEqual(seen_timeouts[0], (cfg.fast_model, 1.2))
        self.assertEqual(seen_timeouts[1], (cfg.deep_model, 42.0))


class WorkerTests(unittest.TestCase):
    def _worker(self, cfg=None):
        cfg = cfg or _cfg()
        client = _mock_client(cfg)
        w = gva.VlmAdvisorWorker(cfg, client=client)
        self.addCleanup(w.close)
        return w

    def test_cache_hit_and_pos_tol(self):
        w = self._worker()
        geom = {"class_name": "water bottle"}
        w.submit(_img(), (100, 80, 220, 160), geom, (0.30, 0.10))
        hit = None
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            hit = w.get_cached(xy_m=(0.305, 0.10), class_name="water bottle")
            if hit is not None:
                break
            time.sleep(0.02)
        self.assertIsNotNone(hit)
        self.assertTrue(hit.cache_hit)
        self.assertEqual(hit.source, "vlm")
        self.assertIsNone(w.get_cached(xy_m=(0.9, 0.9)))
        self.assertIsNone(w.get_cached(class_name="other"))

    def test_quiesce_blocks_inference(self):
        w = self._worker()
        w.quiesce()
        w.submit(_img(), None, {"class_name": "x"}, None)
        time.sleep(0.15)
        self.assertIsNone(w.get_cached())
        w.resume()
        w.submit(_img(), None, {"class_name": "x"}, (0.1, 0.1))
        deadline = time.monotonic() + 4.0
        hit = None
        while time.monotonic() < deadline:
            hit = w.get_cached(xy_m=(0.1, 0.1))
            if hit is not None:
                break
            time.sleep(0.02)
        self.assertIsNotNone(hit)

    def test_disabled_and_sync_fallback(self):
        w = self._worker()
        w.toggle_enabled()
        self.assertFalse(w.enabled)
        self.assertIsNone(w.get_cached())
        adv = w.request_sync(_img(), None, {})
        self.assertEqual(adv.source, "fallback")
        self.assertEqual(adv.reason, "disabled")
        self.assertTrue(w.toggle_enabled())

    def test_request_sync_success(self):
        w = self._worker()
        adv = w.request_sync(_img(), (100, 80, 220, 160),
                             {"class_name": "cup"}, (0.2, 0.2))
        self.assertEqual(adv.source, "vlm")
        hit = w.get_cached(xy_m=(0.2, 0.2), class_name="cup")
        self.assertIsNotNone(hit)

    def test_fallback_not_treated_as_valid_cache_hit(self):
        import httpx
        cfg = _cfg()
        bad_client = gva.OllamaGraspAdvisorClient(
            cfg, transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
        w = gva.VlmAdvisorWorker(cfg, client=bad_client)
        self.addCleanup(w.close)
        adv = w.request_sync(_img(), (100, 80, 220, 160),
                             {"class_name": "cup"}, (0.2, 0.2))
        self.assertEqual(adv.source, "fallback")
        self.assertIsNone(w.get_cached(xy_m=(0.2, 0.2), class_name="cup"))


class ApplyAdviceTests(unittest.TestCase):
    def setUp(self):
        self.att = AttitudeConfig(mode="scored")
        self.vcfg = _cfg()

    def _adv(self, **kw):
        base = dict(source="vlm", confidence=0.9, tilt_band="lateral",
                    approach_dir="from_left", target_part="body",
                    open_axis_pref="short", keep_upright=True,
                    force_level="gentle")
        base.update(kw)
        return gva.GraspStrategyAdvice(**base)

    def test_passthrough_cases(self):
        self.assertIs(gva.apply_vlm_advice_to_att_cfg(None, self._adv(), self.vcfg), None)
        self.assertIs(gva.apply_vlm_advice_to_att_cfg(self.att, None, self.vcfg), self.att)
        self.assertIs(gva.apply_vlm_advice_to_att_cfg(
            self.att, gva.fallback_auto_advice("x"), self.vcfg), self.att)
        self.assertIs(gva.apply_vlm_advice_to_att_cfg(
            self.att, self._adv(confidence=0.1), self.vcfg), self.att)

    def test_tilt_band_mapping(self):
        for band, (tgt, w) in (("vertical", (5.0, 0.70)),
                               ("steep_oblique", (30.0, 0.55)),
                               ("shallow_oblique", (48.0, 0.65)),
                               ("lateral", (60.0, 0.90))):
            eff = gva.apply_vlm_advice_to_att_cfg(
                self.att, self._adv(tilt_band=band, approach_dir="auto",
                                    open_axis_pref="auto"), self.vcfg)
            self.assertAlmostEqual(eff.target_tilt_deg, tgt)
            self.assertAlmostEqual(eff.tilt_target_weight, w * 0.9)
        eff = gva.apply_vlm_advice_to_att_cfg(
            self.att, self._adv(tilt_band="auto", approach_dir="auto",
                                open_axis_pref="auto"), self.vcfg)
        self.assertIsNone(eff.target_tilt_deg)
        self.assertEqual(eff.tilt_target_weight, 0.0)

    def test_heading_and_sweep_append(self):
        att = AttitudeConfig(mode="scored", param_sweep={
            "tilt_deg": [55.0, 65.0, 5.0], "heading_offset_deg": [0.0],
            "open_axes": ["short", "long"]})
        eff = gva.apply_vlm_advice_to_att_cfg(
            att, self._adv(tilt_band="auto", open_axis_pref="auto"), self.vcfg)
        self.assertEqual(eff.preferred_heading_sign, -1)
        self.assertAlmostEqual(eff.heading_pref_weight, 0.25 * 0.9)
        self.assertEqual(eff.param_sweep["heading_offset_deg"], [0.0, -15.0])
        self.assertEqual(att.param_sweep["heading_offset_deg"], [0.0])  # orig untouched
        eff2 = gva.apply_vlm_advice_to_att_cfg(
            att, self._adv(tilt_band="auto", approach_dir="from_right",
                           open_axis_pref="auto"), self.vcfg)
        self.assertEqual(eff2.param_sweep["heading_offset_deg"], [0.0, 15.0])
        # multi-heading sweep is NOT modified
        att2 = AttitudeConfig(mode="scored", param_sweep={
            "tilt_deg": [55.0, 65.0, 5.0], "heading_offset_deg": [0.0, -15.0, 15.0],
            "open_axes": ["short", "long"]})
        eff3 = gva.apply_vlm_advice_to_att_cfg(
            att2, self._adv(tilt_band="auto", open_axis_pref="auto"), self.vcfg)
        self.assertEqual(eff3.param_sweep["heading_offset_deg"], [0.0, -15.0, 15.0])

    def test_radial_out_amplifies(self):
        att = AttitudeConfig(mode="scored", weights={"radial_align": -0.25})
        eff = gva.apply_vlm_advice_to_att_cfg(
            att, self._adv(tilt_band="auto", approach_dir="radial_out",
                           open_axis_pref="auto"), self.vcfg)
        self.assertAlmostEqual(eff.weights["radial_align"], -0.375)
        self.assertEqual(att.weights["radial_align"], -0.25)

    def test_open_axis(self):
        eff = gva.apply_vlm_advice_to_att_cfg(
            self.att, self._adv(tilt_band="auto", approach_dir="auto"), self.vcfg)
        self.assertEqual(eff.preferred_open_axis, "short")
        self.assertAlmostEqual(eff.open_axis_pref_weight, 0.20 * 0.9)

    def test_tilt_pref_dampened_when_explicit_band(self):
        from utils.attitude_candidates import to_score_policy

        att = AttitudeConfig(mode="scored", weights={"tilt_pref": 0.60})
        eff = gva.apply_vlm_advice_to_att_cfg(
            att, self._adv(tilt_band="lateral", confidence=0.95,
                           approach_dir="auto", open_axis_pref="auto"),
            self.vcfg)
        self.assertAlmostEqual(eff.weights["tilt_pref"], 0.60 * 0.05)
        self.assertEqual(att.weights["tilt_pref"], 0.60)  # original untouched

        pol = to_score_policy(eff)
        base = {"dmax_norm": 0.0, "dsum_norm": 0.0, "path_norm": 0.0,
                "margin_pen": 0.0, "sing_pen": 0.0}
        # tilt_pref = tilt / 90.0; tilt_target_dev = |tilt - 60| / 90.0
        s60 = score_total(dict(base, tilt_pref=60.0 / 90.0,
                               tilt_target_dev=0.0), pol)
        s35 = score_total(dict(base, tilt_pref=35.0 / 90.0,
                               tilt_target_dev=abs(35.0 - 60.0) / 90.0), pol)
        s20 = score_total(dict(base, tilt_pref=20.0 / 90.0,
                               tilt_target_dev=abs(20.0 - 60.0) / 90.0), pol)
        self.assertLess(s60, s35)
        self.assertLess(s60, s20)

        # tilt_band="auto" preserves preset tilt_pref untouched
        eff_auto = gva.apply_vlm_advice_to_att_cfg(
            att, self._adv(tilt_band="auto", confidence=0.95,
                           approach_dir="auto", open_axis_pref="auto"),
            self.vcfg)
        self.assertAlmostEqual(eff_auto.weights["tilt_pref"], 0.60)

    def test_prompt_defines_gripper_approach_without_inequalities(self):
        prompt = gva.build_grasp_strategy_prompt(
            {"class_name": "red_rectangular_block",
             "jaw_width_mm": 35.0, "object_length_mm": 70.0,
             "height_mm": 22.0})
        self.assertIn("夹爪从正上方垂直向下抓", prompt)
        self.assertIn("夹爪从侧面水平伸入抓", prompt)
        self.assertIn("short=夹物体较窄的一边", prompt)
        self.assertNotIn("<=", prompt.replace("<=35", ""))
        self.assertNotIn(">=", prompt)


class ScoringIntegrationTests(unittest.TestCase):
    def test_policy_and_terms(self):
        att = AttitudeConfig(mode="scored", target_tilt_deg=60.0,
                             tilt_target_weight=0.5,
                             preferred_heading_sign=-1, heading_pref_weight=0.25,
                             preferred_open_axis="short",
                             open_axis_pref_weight=0.2)
        pol = att.to_score_policy() if hasattr(att, "to_score_policy") else None
        from utils.attitude_candidates import to_score_policy
        pol = to_score_policy(att)
        self.assertAlmostEqual(pol.w_tilt_target, 0.5)
        self.assertEqual(pol.tilt_target_deg, 60.0)
        self.assertEqual(pol.heading_pref_sign, -1)
        self.assertEqual(pol.open_axis_pref, "short")
        # score_total: matching terms lower the score vs mismatching
        base = {"dmax_norm": 0.0, "dsum_norm": 0.0, "path_norm": 0.0,
                "margin_pen": 0.0, "sing_pen": 0.0}
        terms_hit = dict(base, tilt_target_dev=0.0, heading_pref=-1.0,
                         open_axis_pref=-1.0)
        terms_miss = dict(base, tilt_target_dev=0.5, heading_pref=1.0,
                          open_axis_pref=1.0)
        s_hit = score_total(terms_hit, pol)
        s_miss = score_total(terms_miss, pol)
        self.assertLess(s_hit, s_miss)
        # inert policy -> identical scores with/without new term keys
        pol0 = ScorePolicy()
        self.assertAlmostEqual(
            score_total(dict(base), pol0),
            score_total(dict(base, tilt_target_dev=0.9, heading_pref=-1.0,
                             open_axis_pref=1.0), pol0))


class CliGateTests(unittest.TestCase):
    def test_vlm_mode_without_vlm_exit2(self):
        with self.assertRaises(SystemExit) as cm:
            main.parse_args(["--vlm-mode", "deep"])
        self.assertEqual(cm.exception.code, 2)

    def test_vlm_with_ik_exit2(self):
        with self.assertRaises(SystemExit) as cm:
            main.parse_args(["--vlm", "--IK"])
        self.assertEqual(cm.exception.code, 2)

    def test_vlm_with_teach_exit2(self):
        with self.assertRaises(SystemExit) as cm:
            main.parse_args(["--vlm", "--teach"])
        self.assertEqual(cm.exception.code, 2)

    def test_vlm_alone_ok(self):
        ns = main.parse_args(["--vlm"])
        self.assertTrue(ns.vlm)
        self.assertTrue(ns.side)  # fused profile still applies
        self.assertEqual(ns.side_preset, "auto")

    def test_no_vlm_untouched(self):
        ns = main.parse_args([])
        self.assertFalse(getattr(ns, "vlm", False))
        self.assertIsNone(getattr(ns, "vlm_mode", None))
        self.assertIsNone(getattr(ns, "prompt", None))

    def test_prompt_auto_enables_vlm_and_respects_gates(self):
        ns = main.parse_args(["--prompt", "  抓取黄色方块  "])
        self.assertTrue(ns.vlm)
        self.assertEqual(ns.prompt, "抓取黄色方块")
        with self.assertRaises(SystemExit) as cm1:
            main.parse_args(["--prompt", "   "])
        self.assertEqual(cm1.exception.code, 2)
        with self.assertRaises(SystemExit) as cm2:
            main.parse_args(["--prompt", "抓红色", "--IK"])
        self.assertEqual(cm2.exception.code, 2)
        with self.assertRaises(SystemExit) as cm3:
            main.parse_args(["--prompt", "抓蓝色", "--teach"])
        self.assertEqual(cm3.exception.code, 2)

    def test_chat_ui_cli_gates(self):
        ns = main.parse_args(["--chat-ui"])
        self.assertTrue(ns.chat_ui)
        self.assertTrue(ns.vlm)
        ns2 = main.parse_args(["--chat-ui", "--chat-port", "8766"])
        self.assertEqual(ns2.chat_port, 8766)
        self.assertTrue(ns2.vlm)
        with self.assertRaises(SystemExit) as cm1:
            main.parse_args(["--chat-port", "8766"])
        self.assertEqual(cm1.exception.code, 2)
        with self.assertRaises(SystemExit) as cm2:
            main.parse_args(["--chat-ui", "--chat-port", "80"])
        self.assertEqual(cm2.exception.code, 2)
        with self.assertRaises(SystemExit) as cm3:
            main.parse_args(["--chat-ui", "--IK"])
        self.assertEqual(cm3.exception.code, 2)


class SemanticTargetTests(unittest.TestCase):
    @staticmethod
    def _mock_grasp(cls_name: str, conf: float, bbox, pos=(0.0, 0.0, 0.4)):
        from types import SimpleNamespace
        x1, y1, x2, y2 = bbox
        return SimpleNamespace(
            class_name=cls_name, conf=conf, bbox_xyxy=bbox,
            center_px=((x1 + x2) // 2, (y1 + y2) // 2),
            position=np.asarray(pos, dtype=np.float32),
            jaw_width_m=0.035, object_length_m=0.070, is_valid=True,
        )

    def test_nms_and_som_jpeg_non_mutating(self):
        cands = [
            self._mock_grasp("blue block", 0.90, (240, 80, 300, 150)),
            self._mock_grasp("red block", 0.85, (20, 80, 80, 150)),
            self._mock_grasp("orange rectangular block", 0.60, (22, 82, 78, 148)),
            self._mock_grasp("yellow block", 0.88, (130, 80, 190, 150)),
        ]
        deduped = gva.deduplicate_grasps_nms(cands)
        self.assertEqual(len(deduped), 3)
        self.assertEqual([g.class_name for g in deduped],
                         ["red block", "yellow block", "blue block"])

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        snap = img.copy()
        jpeg, chosen = gva.prepare_vlm_som_jpeg(img, deduped, max_side_px=448)
        self.assertTrue(np.array_equal(img, snap))
        self.assertEqual(len(chosen), 3)
        dec = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(dec)
        self.assertLessEqual(max(dec.shape[:2]), 448)

    def test_select_target_match_not_found_and_fail_closed(self):
        import httpx

        cfg = _cfg()
        summaries = [
            {"pos_hint": "左起第1/3", "jaw_width_mm": 35.0},
            {"pos_hint": "左起第2/3", "jaw_width_mm": 35.0},
            {"pos_hint": "左起第3/3", "jaw_width_mm": 35.0},
        ]

        def _client(payload_obj, status=200):
            def h(_r):
                body = (json.dumps({"message": {"content": json.dumps(payload_obj)}})
                        if not isinstance(payload_obj, str) else payload_obj)
                return httpx.Response(status, content=body.encode("utf-8"))
            return gva.OllamaGraspAdvisorClient(
                cfg, transport=httpx.MockTransport(h))

        good = dict(_GOOD_JSON, target_id=2, match_confidence=0.95,
                    tilt_band="vertical", thought="中间编号2为黄色方块")
        sel = _client(good).select_target(_jpeg(), "抓取黄色方块", summaries)
        self.assertEqual(sel.source, "vlm")
        self.assertEqual(sel.target_id, 2)
        self.assertEqual(sel.matched_index, 1)
        self.assertAlmostEqual(sel.match_confidence, 0.95)
        self.assertEqual(sel.advice.tilt_band, "vertical")

        miss = dict(_GOOD_JSON, target_id=0, match_confidence=0.0,
                    thought="画面无绿色方块")
        sel0 = _client(miss).select_target(_jpeg(), "抓取绿色方块", summaries)
        self.assertEqual(sel0.source, "vlm")
        self.assertEqual(sel0.target_id, 0)
        self.assertIsNone(sel0.matched_index)

        oob = dict(good, target_id=9)
        sel_oob = _client(oob).select_target(_jpeg(), "抓黄色", summaries)
        self.assertEqual(sel_oob.source, "fallback")
        self.assertIsNone(sel_oob.matched_index)

        sel_500 = _client({}, status=500).select_target(_jpeg(), "抓黄色", summaries)
        self.assertEqual(sel_500.source, "fallback")
        self.assertIsNone(sel_500.matched_index)

        sel_bad = _client("{bad json").select_target(_jpeg(), "抓黄色", summaries)
        self.assertEqual(sel_bad.source, "fallback")
        self.assertIsNone(sel_bad.matched_index)

    def test_parse_terminal_semantic_cmd(self):
        self.assertEqual(gva.parse_terminal_semantic_cmd("   "), ("noop", ""))
        self.assertEqual(gva.parse_terminal_semantic_cmd("G"), ("grasp", ""))
        self.assertEqual(gva.parse_terminal_semantic_cmd("抓"), ("grasp", ""))
        self.assertEqual(gva.parse_terminal_semantic_cmd("松爪"), ("open_gripper", ""))
        self.assertEqual(gva.parse_terminal_semantic_cmd("CLEAR"), ("clear", ""))
        self.assertEqual(gva.parse_terminal_semantic_cmd("清除"), ("clear", ""))
        self.assertEqual(gva.parse_terminal_semantic_cmd("抓取黄色方块"),
                         ("prompt", "抓取黄色方块"))

    def test_expand_yolo_classes_and_extract_open_vocab(self):
        import httpx

        seen_sets = []

        class _FakeYolo:
            def set_classes(self, cls_list):
                seen_sets.append(list(cls_list))

        opts = {"custom_classes": ["red block", "cup"]}
        added = gva.expand_yolo_classes(
            _FakeYolo(), opts,
            ["cup", "Computer Mouse", "bad中文", "x", "scissors", "computer mouse"],
            max_total=5,
        )
        self.assertEqual(added, ["computer mouse", "scissors"])
        self.assertEqual(opts["custom_classes"],
                         ["red block", "cup", "computer mouse", "scissors"])
        self.assertEqual(len(seen_sets), 1)
        # Capacity & non-open-vocab no-ops
        self.assertEqual(gva.expand_yolo_classes(_FakeYolo(), opts, ["aa", "bb", "cc"], max_total=5), ["aa"])
        self.assertEqual(gva.expand_yolo_classes(object(), opts, ["bottle"]), [])

        # suggested_classes in select_target + extract_open_vocab
        cfg = _cfg()
        miss = dict(_GOOD_JSON, target_id=0, match_confidence=0.0,
                    suggested_classes=["computer mouse", "mouse", "非ASCII"],
                    thought="未见鼠标")
        cli_miss = gva.OllamaGraspAdvisorClient(
            cfg, transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"message": {"content": json.dumps(miss)}})))
        sel = cli_miss.select_target(_jpeg(), "抓取鼠标", [{"pos_hint": "左起第1/1"}])
        self.assertEqual(sel.target_id, 0)
        self.assertEqual(sel.suggested_classes, ("computer mouse", "mouse"))

        cli_ov = gva.OllamaGraspAdvisorClient(
            cfg, transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"message": {"content": '{"classes": ["Scissors", "shears"]}'}})))
        self.assertEqual(cli_ov.extract_open_vocab("抓剪刀"), ["scissors", "shears"])
        cli_bad = gva.OllamaGraspAdvisorClient(
            cfg, transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
        self.assertEqual(cli_bad.extract_open_vocab("抓剪刀"), [])

    def test_vlm_chat_server_http_endpoints(self):
        import httpx
        from utils.vlm_chat_ui import VlmChatServer

        srv = VlmChatServer(host="127.0.0.1", port=0)
        url = srv.start()
        self.addCleanup(srv.close)

        srv.update_frame(_img(), min_interval_s=0.0)
        srv.set_state(vocab_count=27, prompt="抓取黄色方块", locked_label="TARGET #2")

        with httpx.Client(trust_env=False, timeout=3.0) as hc:
            r_html = hc.get(f"{url}/")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("compositionstart", r_html.text)
            self.assertIn("说出后自动抓", r_html.text)

            r_jpg = hc.get(f"{url}/snapshot.jpg")
            self.assertEqual(r_jpg.status_code, 200)
            self.assertEqual(r_jpg.content[:2], b"\xff\xd8")

            r_chat = hc.post(f"{url}/api/chat",
                             json={"text": "抓取蓝色", "auto_grasp": True})
            self.assertEqual(r_chat.status_code, 200)
            cmd = srv.poll_command()
            self.assertEqual(cmd, {"type": "chat", "text": "抓取蓝色", "auto_grasp": True})

            r_act = hc.post(f"{url}/api/action", json={"action": "grasp"})
            self.assertEqual(r_act.status_code, 200)
            self.assertEqual(srv.poll_command(), {"type": "grasp"})

            # Busy gate rejects grasp & chat with 409
            srv.set_state(busy=True, busy_reason="机械臂运动中")
            self.assertEqual(
                hc.post(f"{url}/api/chat", json={"text": "抓红色"}).status_code, 409)
            self.assertEqual(
                hc.post(f"{url}/api/action", json={"action": "open_gripper"}).status_code, 409)
            self.assertEqual(
                hc.post(f"{url}/api/action", json={"action": "clear"}).status_code, 200)

            r_st = hc.get(f"{url}/api/state")
            self.assertEqual(r_st.status_code, 200)
            st = r_st.json()
            self.assertTrue(st["busy"])
            self.assertEqual(st["vocab_count"], 27)
            self.assertTrue(any(m["text"] == "抓取蓝色" for m in st["messages"]))

    def test_filter_grasps_within_reach_parity(self):
        from utils.base_frame_grasp import (
            filter_grasps_within_reach, select_grasp_within_reach)
        T = np.eye(4, dtype=np.float64)
        g_near = self._mock_grasp("red block", 0.85, (10, 10, 40, 40),
                                  pos=(0.30, 0.0, 0.05))
        g_far = self._mock_grasp("yellow block", 0.95, (50, 10, 80, 40),
                                 pos=(0.85, 0.0, 0.05))
        g_excl = self._mock_grasp("tray", 0.99, (90, 10, 120, 40),
                                  pos=(0.32, 0.0, 0.05))
        kept, dropped = filter_grasps_within_reach(
            [g_near, g_far, g_excl], T, 0.70, exclude_classes=("tray",))
        self.assertEqual(len(kept), 1)
        self.assertIs(kept[0], g_near)
        self.assertEqual(dropped, 2)
        best, _rm, d2 = select_grasp_within_reach(
            [g_near, g_far, g_excl], T, 0.70, exclude_classes=("tray",))
        self.assertIs(best, g_near)
        self.assertEqual(d2, 2)


    def test_reassociate_grasp_base_xy_and_j1_aim_no_hijack(self):
        from types import SimpleNamespace
        from utils.attitude_candidates import AttitudeConfig
        from utils.base_frame_grasp import reassociate_grasp_base_xy
        from utils.side_session import ReadyObservation, run_direct_aim_stage

        T = np.eye(4, dtype=np.float64)
        g_blue = self._mock_grasp("blue rectangular block", 0.80, (100, 50, 160, 110),
                                  pos=(0.48, -0.05, 0.03))
        g_yellow = self._mock_grasp("yellow rectangular block", 0.95, (200, 120, 260, 180),
                                    pos=(0.42, -0.16, 0.03))

        # Keeps locked blue block even when nearer + higher-conf yellow block exists
        hit, r_m, d_m = reassociate_grasp_base_xy(
            [g_yellow, g_blue], T, (0.48, -0.05), class_name="blue rectangular block")
        self.assertIs(hit, g_blue)
        self.assertAlmostEqual(d_m, 0.0, places=5)
        self.assertAlmostEqual(r_m, math.hypot(0.48, -0.05), places=5)

        # Handles YOLO label flip on the SAME physical block (1 cm jitter)
        g_flipped = self._mock_grasp("orange rectangular block", 0.85, (98, 52, 158, 112),
                                     pos=(0.488, -0.045, 0.03))
        hit_f, _, _ = reassociate_grasp_base_xy(
            [g_yellow, g_flipped], T, (0.48, -0.05), class_name="red rectangular block")
        self.assertIs(hit_f, g_flipped)

        # Fail-closed: if blue is absent, NEVER hijacks yellow (>80mm away)
        miss_h, miss_r, miss_d = reassociate_grasp_base_xy(
            [g_yellow], T, (0.48, -0.05), class_name="blue rectangular block")
        self.assertIsNone(miss_h)
        self.assertIsNone(miss_r)
        self.assertIsNone(miss_d)

        # Full run_direct_aim_stage test: moved J1 + both blocks visible -> keeps blue
        def _run_stage(aim_grasps_list):
            g_b_jit = self._mock_grasp(
                "blue rectangular block", 0.81, (105, 52, 165, 112),
                pos=(0.485, -0.048, 0.03))
            cands = aim_grasps_list(g_b_jit)
            fake_ops = SimpleNamespace(
                project_root=REPO_ROOT,
                estop_ctx=lambda *_a, **_k: None,
                j1_aim_at_ready=lambda *_a, **_k: {
                    "moved": True, "dq_deg": -10.0, "q1_goal_deg": 14.0, "q1_after_deg": 14.0},
                read_arm_joint_positions=lambda _c: np.zeros(6),
                update_ready_cfg_for_j1=lambda *_a, **_k: {},
                estimate_grasps=lambda *_a, **_k: list(cands),
                cam_to_base=lambda *_a, **_k: np.eye(4, dtype=np.float64),
                print_best_grasp=lambda *_a, **_k: None,
                render_display=lambda img, *_a, **_k: img,
                show_scaled=lambda *_a, **_k: None,
                ik_chain_for_plan=lambda *_a, **_k: (lambda *_x: np.zeros(6), np.zeros(6)),
                kinematics_for=lambda *_a, **_k: None,
                select_attitude_grasp=lambda *_a, **_k: (None, None, {"rejected": "stop_here"}),
                side_write_rejected=lambda *_a, **_k: None,
            )
            fake_cam = SimpleNamespace(
                get_frame=lambda: (np.zeros((240, 320, 3), dtype=np.uint8),
                                   np.full((240, 320), 450, dtype=np.uint16)))
            fake_model = SimpleNamespace(predict=lambda *_a, **_k: [])
            fake_ctrl = SimpleNamespace(_q_target=np.zeros(6), _n=6)
            fake_drv = SimpleNamespace(_model=object())
            fake_ro = ReadyObservation(
                np.zeros((240, 320, 3), dtype=np.uint8),
                np.full((240, 320), 450, dtype=np.uint16),
                np.eye(4, dtype=np.float64),
                g_blue,
            )
            return run_direct_aim_stage(
                ops=fake_ops, best=g_blue, best_reach_m=0.48,
                snap_color=np.zeros((240, 320, 3), dtype=np.uint8),
                snap_depth=np.full((240, 320), 450, dtype=np.uint16),
                snap_grasps=[g_yellow, g_blue],
                T_cam2base=np.eye(4, dtype=np.float64),
                last_results=[], last_grasps=[g_yellow, g_blue],
                snap_display=np.zeros((240, 320, 3), dtype=np.uint8),
                last_display=None, frozen=False,
                plane_fit=None, plane_corr=None, table_plane=None,
                ready_obs=fake_ro, side_dir=None, side_images=[],
                side_record=None, stop_record={}, servo_dir_rel=None,
                need_ready=False, ready_override_data=None,
                q_ready_orig=np.zeros(6),
                controller=fake_ctrl, grasp_driver=fake_drv, cam=fake_cam,
                model=fake_model, yolo_opts={}, K=np.eye(3), T_hand_eye=np.eye(4),
                depth_quantile=0.5, max_reach=0.70, j1_limits=(-2.8, 2.8),
                j1_margin_rad=0.17,
                att_cfg=AttitudeConfig(mode="scored"),
                grasp_cfg={"plane_correction": False}, att_failed_keys=[],
                cfg={}, approach_mode="steepest", measure_mode="top_surface",
                ready_cfg={}, pregrasp_offset_m=0.08, insertion_depth_m=0.026,
                table_z_m=0.0, steepest_max_tilt=60.0, side_env=None,
                side_reobs_cfg={"j1_aim_min_delta_deg": 8.0, "j1_aim_settle_s": 0.1,
                                "side_mode": "continuous_retarget"},
                j1lead_cfg=None, estop=None, window_name="w", display_scale=1.0,
                dry_run=True, args_log=False, remount_free_j1_fn=lambda _nr: None,
            )

        res_keep = _run_stage(lambda gb: [g_yellow, gb])
        self.assertEqual(res_keep.best.class_name, "blue rectangular block")

        res_lost = _run_stage(lambda _gb: [g_yellow])
        self.assertEqual(res_lost.outcome, "continue")
        self.assertEqual((res_lost.reobserve_record or {}).get("reason"), "resnap_lost")


class EvalSelftestTests(unittest.TestCase):
    def test_selftest_exit0(self):
        py = sys.executable
        r = subprocess.run(
            [py, str(GRASP_ROOT / "scripts" / "analysis"
                     / "vlm_grasp_advisor_eval.py"), "--selftest"],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PASS", r.stdout)

    def test_eval_helpers_real_info_and_image_order(self):
        import tempfile
        spec_e = importlib.util.spec_from_file_location(
            "vlm_eval_mod",
            GRASP_ROOT / "scripts" / "analysis" / "vlm_grasp_advisor_eval.py")
        ev = importlib.util.module_from_spec(spec_e)
        spec_e.loader.exec_module(ev)

        geom = ev._geom_from_info({
            "class_name": "orange rectangular block",
            "jaw_width_m": 0.037,
            "object_length_m": 0.072,
            "object_top_z_m": 0.073,
            "reach_m": 0.653,
            "base_frame_grasp": {"z_floor_table_m": 0.015},
        }, "fallback")
        self.assertAlmostEqual(geom["jaw_width_mm"], 37.0)
        self.assertAlmostEqual(geom["object_length_mm"], 72.0)
        self.assertAlmostEqual(geom["height_mm"], 58.0)
        self.assertAlmostEqual(geom["reach_mm"], 653.0)

        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / "20261128-000001_block"
            sub.mkdir()
            (sub / "annotated.jpg").write_bytes(b"1")
            (sub / "snapshot.png").write_bytes(b"1")
            picked = ev._iter_images(Path(td), None, 5)
            self.assertEqual([p.name for p in picked], ["snapshot.png"])


if __name__ == "__main__":
    unittest.main()
