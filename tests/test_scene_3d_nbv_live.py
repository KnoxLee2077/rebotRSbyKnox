"""Zero-hardware tests for the live next-view session: gates, motion order, return-home, HTTP guard."""

from dataclasses import replace
import http.client
import inspect
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

DEVARM = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
if str(DEVARM) not in sys.path:
    sys.path.insert(0, str(DEVARM))

import scripts.analysis.scene_3d_nbv_live as live_mod
from scripts.analysis.scene_3d_nbv import build_demo_pair
from scripts.analysis.scene_3d_offline_viewer import _wait_next_snapshot
from scripts.analysis.scene_3d_nbv_live import (
    LiveNbv, NbvHub, build_parser, joint_offset_active, optical_poses, refine_second_view, run_embedded_request,
    tcp_from_camera, validate_args,
)
from utils.camera_utils import compose_cam_to_base_transform, load_config
from utils.estop import EStopAbort
from utils.scene_3d import Scene3DWorker, parse_scene_3d_config
from utils.scene_3d_ui import Scene3DServer


@pytest.fixture(scope="module")
def base():
    config = load_config(DEVARM / "config/default.yaml")
    config.setdefault("calibration", {})["hand_eye_compensation_m"] = {"x": 0.003, "y": -0.002, "z": 0.001}
    cfg = replace(parse_scene_3d_config(config), enabled=True, temporal_window=1,
                  track_enabled=False, plane_correction_enabled=False, log_enabled=False)
    first, second = build_demo_pair(config)
    T_he = np.eye(4)
    T_he[:3, 3] = [0.0, 0.0, 0.05]
    T_tcp = tcp_from_camera(first.T_cam2base_raw, T_he, config)
    first = replace(first, q6=np.zeros(6), T_tcp=T_tcp)
    worker = Scene3DWorker(cfg)
    try:
        worker.submit(first.color_bgr, first.depth_mm, first.K, first.T_cam2base_raw, None, force=True)
        snap = _wait_next_snapshot(worker, -1, timeout=10)
        assert snap is not None
        yield config, cfg, first, second, T_he, snap.objects
    finally:
        worker.close()


class Rig:
    def __init__(self, base, *, capture=None, move_results=(), ik=True, motion=True, max_delta=70.0, abort_on=None):
        self.config, self.cfg, self.first, self.second, self.T_he, self.objects = base
        self.moves, self.results, self.abort_on = [], list(move_results), abort_on

        def move_to(T, dur):
            self.moves.append(np.array(T))
            if self.abort_on == len(self.moves):
                raise EStopAbort("move_to_traj")
            return self.results.pop(0) if self.results else True

        self.live = LiveNbv(
            view1=self.first, objects=self.objects, cfg=self.cfg, T_hand_eye=self.T_he, config=self.config,
            ik_check=(lambda T, q: np.asarray(q) + 0.1) if ik else (lambda T, q: None),
            read_q=lambda: np.zeros(6), fk_tcp=lambda q: self.first.T_tcp,
            plan_duration=lambda T0, T1, q: 2.0, move_to=move_to,
            capture=capture or (lambda label: self.second), wait_motion=lambda s: None,
            motion=motion, max_delta_deg=max_delta, log=lambda s: None,
        )
        self.tid = next(iter(self.live.payload()["targets"]))

    def run(self, mode="side"):
        ok, _ = self.live.request(self.tid, {"mode": mode})
        assert ok
        self.live.process_pending()
        return self.live.status()


def test_tcp_from_camera_inverts_build_raw_view_chain(base):
    config, _, first, _, T_he, _ = base
    T_cam = first.T_cam2base_raw
    np.testing.assert_allclose(compose_cam_to_base_transform(tcp_from_camera(T_cam, T_he, config), T_he, config), T_cam, atol=1e-9)


def test_success_moves_out_captures_returns_home_and_overlays(base):
    rig = Rig(base)
    st = rig.run()
    assert st["phase"] == "done" and st["payload_version"] == 1
    assert len(rig.moves) == 2
    np.testing.assert_allclose(rig.moves[1], rig.first.T_tcp)
    payload = rig.live.payload()
    assert payload["live"] and payload["alignment"] == "PASS"
    assert payload["targets"][rig.tid]["new_voxels"] > 0


@pytest.mark.parametrize("kw", [{"ik": False}, {"max_delta": 1.0}])
def test_rejected_candidates_send_zero_motion(base, kw):
    rig = Rig(base, **kw)
    assert rig.run()["phase"] == "failed" and rig.moves == []


def test_floor_and_tilt_gates_send_zero_motion(base, monkeypatch):
    import utils.scene_3d_nbv_flow as flow_mod
    for name, value in (("TABLE_CLEARANCE_M", 5.0), ("MAX_OPTICAL_TILT_DEG", 1.0)):
        monkeypatch.setattr(flow_mod, name, value)
        monkeypatch.setattr(live_mod, name, value)
        rig = Rig(base)
        assert rig.run()["phase"] == "failed" and rig.moves == []
        monkeypatch.undo()


def test_no_motion_mode_never_moves(base):
    rig = Rig(base, motion=False)
    st = rig.run()
    assert st["phase"] == "done" and "未运动" in st["message"] and rig.moves == []


def test_unreliable_target_zero_motion(base):
    rig = Rig(base)
    rig.live.objects = [dict(o, transparent_suspect=True) for o in rig.live.objects]
    assert rig.run()["phase"] == "failed" and rig.moves == []


def test_failed_alignment_does_not_overlay_but_still_returns_home(base):
    rig = Rig(base, capture=lambda label: base[2])
    st = rig.run()
    assert len(rig.moves) == 2 and st["phase"] == "done"
    target = rig.live.payload()["targets"][rig.tid]
    assert rig.live.payload()["alignment"] == "INSUFFICIENT_BASELINE" and target["new_voxels"] == 0


def test_capture_failure_returns_home(base):
    rig = Rig(base, capture=lambda label: None)
    assert rig.run()["phase"] == "failed" and len(rig.moves) == 2


def test_outbound_failure_attempts_return_once(base):
    rig = Rig(base, move_results=[False, True])
    st = rig.run()
    assert st["phase"] == "failed" and len(rig.moves) == 2 and "回到首帧原位" in st["message"]


def test_return_failure_holds_rigid_without_retry(base):
    rig = Rig(base, move_results=[True, False])
    st = rig.run()
    assert st["phase"] == "failed" and "刚性保持" in st["message"] and len(rig.moves) == 2


def test_estop_during_outbound_issues_no_further_motion(base):
    rig = Rig(base, abort_on=1)
    ok, _ = rig.live.request(rig.tid)
    with pytest.raises(EStopAbort):
        rig.live.process_pending()
    assert len(rig.moves) == 1 and rig.live.status()["phase"] == "failed"


def _http(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def test_server_post_requires_token_host_and_rejects_busy(base):
    rig = Rig(base)
    config, cfg = base[0], base[1]
    worker = Scene3DWorker(cfg)
    server = Scene3DServer(worker, port=0, read_only=True, nbv_controller=rig.live)
    try:
        server.start()
        port = server.port
        _, page = _http(port, "GET", "/")
        token = re.search(r"NBV_TOKEN = '([^']+)'", page.decode()).group(1)
        body = json.dumps({"target": rig.tid})
        good = {"Content-Type": "application/json", "X-NBV-Token": token}
        assert _http(port, "POST", "/api/nbv/request", good | {"X-NBV-Token": "bad"}, body)[0] == 403
        assert _http(port, "POST", "/api/nbv/request", good | {"Host": "evil.example"}, body)[0] == 403
        assert _http(port, "POST", "/api/nbv/request", good | {"Origin": "http://evil.example"}, body)[0] == 403
        assert _http(port, "POST", "/api/nbv/request", {"X-NBV-Token": token}, body)[0] == 403
        assert rig.live.status()["phase"] == "idle"
        assert _http(port, "POST", "/api/nbv/request", good, body)[0] == 200
        assert _http(port, "POST", "/api/nbv/request", good, body)[0] == 409
        assert json.loads(_http(port, "GET", "/api/nbv/status")[1])["phase"] == "planning"
        assert json.loads(_http(port, "GET", "/api/offline-nbv")[1])["live"] is True
        assert _http(port, "POST", "/api/options", good, "{}")[0] == 405
    finally:
        server.close()
        worker.close()


def test_offline_server_has_no_motion_endpoint(base):
    cfg = base[1]
    worker = Scene3DWorker(cfg)
    server = Scene3DServer(worker, port=0, read_only=True, offline_nbv={"targets": {}})
    try:
        server.start()
        assert _http(server.port, "POST", "/api/nbv/request", {"Content-Type": "application/json"}, "{}")[0] == 404
        assert _http(server.port, "GET", "/api/nbv/status")[0] == 404
    finally:
        server.close()
        worker.close()


def test_cli_validation():
    ap = build_parser()
    assert validate_args(ap.parse_args([])) is None
    for bad in (["--port", "80"], ["--port", "70000"], ["--speed-scale", "1.5"], ["--speed-scale", "0"],
                ["--max-joint-delta-deg", "0"], ["--joint-offset-deg", "0,0,0,0,0,0"]):
        assert validate_args(ap.parse_args(bad)) is not None


def test_ranked_views_aim_at_target_and_prefer_information(base):
    rig = Rig(base)
    lo, hi = (np.asarray(b) for b in rig.live.payload()["targets"][rig.tid]["bounds_xyz_m"])
    aim = (lo + hi) / 2
    assert len(optical_poses(rig.first, aim)) == 72
    ranked = rig.live.ranked_poses(lo, hi)
    for mode in ("top", "oblique", "side"):
        assert all(x[0] in {y[0] for y in ranked} for x in rig.live.ranked_poses(lo, hi, mode))
    assert ranked and all(r[3] > 0 for r in ranked)
    assert [r[3] for r in ranked] == sorted((r[3] for r in ranked), reverse=True)
    for _, T, _, _ in ranked:
        np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-9)
        to_aim = (aim - T[:3, 3]) / np.linalg.norm(aim - T[:3, 3])
        assert float(to_aim @ T[:3, 2]) > 0.999999
    # The best view must be a real displacement, not a token nudge.
    assert ranked[0][2] > 0.15


def test_failure_message_counts_reasons(base):
    rig = Rig(base, ik=False)
    st = rig.run()
    assert "个候选视角全部未过门禁" in st["message"] and "IK不可达" in st["message"]


def _perturbed(view, shift_m, rot_deg, config):
    from scripts.calib.two_view_overlap import build_raw_view
    from scripts.analysis.scene_3d_nbv_live import _axis_rot
    T = np.eye(4)
    T[:3, :3] = _axis_rot(np.array([0.3, -0.5, 0.8]), np.radians(rot_deg))
    T[:3, 3] = shift_m
    return build_raw_view(view.color_bgr, view.depth_mm, view.K, None, None, config,
                          T_cam2base_fallback=T @ view.T_cam2base_raw, label="v2")


def test_refinement_recovers_small_hand_eye_error_and_overlays(base):
    config, cfg, first, second, _, objects = base
    bad = _perturbed(second, [0.005, -0.004, 0.003], 0.6, config)
    lo, hi = (np.asarray(b) for b in Rig(base).live.payload()["targets"][objects[0]["id"]]["bounds_xyz_m"])
    v, info = refine_second_view(first, bad, (lo + hi) / 2, config, cfg)
    assert info["before"] in ("WARN", "FAIL") and info["applied"] and info["after"] == "PASS"
    rig = Rig(base, capture=lambda label: bad)
    st = rig.run()
    assert "配准修正" in st["message"] and "→PASS" in st["message"]
    assert rig.live.payload()["targets"][rig.tid]["new_voxels"] > 0


def test_refinement_refuses_large_correction(base):
    config, cfg, first, second, _, objects = base
    bad = _perturbed(second, [0.03, 0.0, 0.0], 0.0, config)
    lo, hi = (np.asarray(b) for b in Rig(base).live.payload()["targets"][objects[0]["id"]]["bounds_xyz_m"])
    v, info = refine_second_view(first, bad, (lo + hi) / 2, config, cfg)
    assert not info["applied"] and v is bad


def test_joint_offset_all_zero_is_inactive():
    assert not joint_offset_active({"calibration": {"hand_eye_joint_offset_deg": [0, 0, 0, 0, 0, 0]}})
    assert not joint_offset_active({})
    assert joint_offset_active({"calibration": {"hand_eye_joint_offset_deg": [0.5, 0, 0, 0, 0, 0]}})


def _embedded(base, *, center, motion=True, move_results=()):
    config, cfg, first, second, T_he, objects = base
    hub = NbvHub()
    moves = []
    results = list(move_results)

    def make_live(**kw):
        def move_to(T, d):
            moves.append(T)
            return results.pop(0) if results else True
        return LiveNbv(cfg=cfg, T_hand_eye=T_he, config=config, ik_check=lambda T, q: np.asarray(q) + 0.1,
                       read_q=lambda: np.zeros(6), fk_tcp=lambda q: first.T_tcp, plan_duration=lambda a, b, q: 2.0,
                       move_to=move_to, capture=lambda label: second, wait_motion=lambda s: None,
                       motion=motion, log=lambda s: None, **kw)

    assert hub.request("obj", {"center_xyz_m": center, "mode": "side"})[0]
    req = hub.take()
    live_cfg = replace(cfg, plane_correction_enabled=True)
    at_home = run_embedded_request(hub, req, live_cfg=live_cfg, config=config, T_hand_eye=T_he,
                                   capture=lambda label: first, first_objects=lambda v: objects, make_live=make_live)
    return hub, moves, at_home


def test_embedded_request_moves_returns_and_publishes_display_points(base):
    center = base[5][0]["center_xyz_m"]
    hub, moves, at_home = _embedded(base, center=list(center))
    st, res = hub.status(), hub.payload()["result"]
    assert at_home and st["phase"] == "done" and len(moves) == 2
    assert res["alignment"] == "PASS" and res["new_voxels"] > 0
    assert len(res["points_xyzrgb"]) == 6 * res["new_voxels"] and res["second_camera_xyz_m"] is not None


def test_embedded_request_far_click_and_return_failure(base):
    hub, moves, at_home = _embedded(base, center=[0.9, 0.9, 0.0])
    assert at_home and moves == [] and hub.status()["phase"] == "failed"
    center = base[5][0]["center_xyz_m"]
    hub, moves, at_home = _embedded(base, center=list(center), move_results=[True, False])
    assert not at_home and "刚性保持" in hub.status()["message"]


def test_hub_rejects_missing_center_and_busy():
    hub = NbvHub()
    assert not hub.request("a", {})[0]
    assert hub.request("a", {"center_xyz_m": [0.4, 0.0, 0.05]})[0]
    assert not hub.request("a", {"center_xyz_m": [0.4, 0.0, 0.05]})[0]


def test_embedded_8766_server_keeps_options_and_guards_nbv_post(base):
    cfg = base[1]
    hub = NbvHub()
    worker = Scene3DWorker(cfg)
    server = Scene3DServer(worker, port=0, nbv_controller=hub)
    try:
        server.start()
        port = server.port
        page = _http(port, "GET", "/")[1].decode()
        assert "实时补看 · 真机" in page and "离线补看" not in page
        token = re.search(r"NBV_TOKEN = '([^']+)'", page).group(1)
        body = json.dumps({"target": "obj_1", "center_xyz_m": [0.4, 0.0, 0.05]})
        good = {"Content-Type": "application/json", "X-NBV-Token": token}
        assert _http(port, "POST", "/api/nbv/request", {"Content-Type": "application/json"}, body)[0] == 403
        assert _http(port, "POST", "/api/nbv/request", good, body)[0] == 200
        assert hub.take()[1] == [0.4, 0.0, 0.05]
        assert json.loads(_http(port, "GET", "/api/offline-nbv")[1])["embed"] is True
        assert _http(port, "POST", "/api/options", {"Content-Type": "application/json"}, "{}")[0] == 200
    finally:
        server.close()
        worker.close()


def test_modes_filter_views_and_unknown_mode_rejected(base):
    rig = Rig(base)
    aim = np.asarray(rig.live.payload()["targets"][rig.tid]["suggestion"]["aim_xyz_m"])
    top = optical_poses(rig.first, aim, "top")
    side = optical_poses(rig.first, aim, "side")
    assert top and side and all("倾10°" in l or ("30°" in l and "倾25°" in l) for l, _, _ in top)
    assert all(l[1:3] in ("70", "90") for l, _, _ in side)
    assert not rig.live.request(rig.tid, {"mode": "bogus"})[0]
    assert not NbvHub().request("a", {"center_xyz_m": [0.4, 0, 0], "mode": "bogus"})[0]


def test_session_is_recorded_for_replay(base, tmp_path):
    rig = Rig(base)
    rig.live.log_dir = tmp_path
    st = rig.run()
    assert "录包" in st["message"]
    (d,) = list(tmp_path.iterdir())
    assert {"view1.npz", "view2.npz", "report.json", "nbv.json"} <= {p.name for p in d.iterdir()}
    meta = json.loads((d / "nbv.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "side" and meta["new_voxels"] > 0


def test_top_clearance_side_tilt_and_default_oblique(base):
    # 20261130-02 T5/T7: obj_top_z_m → 候选视点顶面净空 >= min_top_clear_m 且
    # 标签去重；不带 obj_top_z_m 保持 72 候选契约；side 无倾10°；默认 oblique。
    config, cfg, first, second, T_he, objects = base
    rig = Rig(base)
    lo, hi = (np.asarray(b) for b in rig.live.payload()["targets"][rig.tid]["bounds_xyz_m"])
    aim = (lo + hi) / 2
    top_pt = np.array([aim[0], aim[1], float(hi[2])])
    seen = set()
    for label, T, _ in optical_poses(first, aim, obj_top_z_m=float(hi[2]),
                                     min_top_clear_m=0.25):
        assert np.linalg.norm(T[:3, 3] - top_pt) >= 0.25 - 1e-9, label
        assert label not in seen
        seen.add(label)
    assert seen
    assert len(optical_poses(first, aim)) == 72
    assert all("倾10°" not in l for l, _, _ in optical_poses(first, aim, "side"))
    hub = NbvHub()
    assert hub.request("obj", {"center_xyz_m": [0.4, -0.15, 0.05]})[0]
    assert hub.take()[2] == "oblique"
    assert rig.live.request(rig.tid, {})[0]
    assert rig.live._queue.get_nowait() == (rig.tid, "oblique")
    assert inspect.signature(LiveNbv.run_request).parameters["mode"].default == "oblique"


def test_refinement_rot_deg_zero_and_vertical_shift_rejected(base):
    # 20261130-02 T6/T7: 对称 3-DOF 纯平移配准——rot_deg 恒 0.0；
    # +24mm Z 竖直错位（旧 ICP 死角的另一形态）超出 18mm 上限拒收。
    config, cfg, first, second, _, objects = base
    lo, hi = (np.asarray(b) for b in Rig(base).live.payload()["targets"][objects[0]["id"]]["bounds_xyz_m"])
    tiny = _perturbed(second, [0.004, -0.003, 0.002], 0.5, config)
    _, info0 = refine_second_view(first, tiny, (lo + hi) / 2, config, cfg)
    assert info0["rot_deg"] == 0.0
    med = _perturbed(second, [0.005, -0.004, 0.003], 0.6, config)
    _, info = refine_second_view(first, med, (lo + hi) / 2, config, cfg)
    assert info["applied"] and info["rot_deg"] == 0.0
    big = _perturbed(second, [0.0, 0.0, 0.024], 0.0, config)
    v, info2 = refine_second_view(first, big, (lo + hi) / 2, config, cfg, bounds=(lo, hi))
    assert not info2["applied"] and v is big


def test_embedded_result_exposes_refine_and_covis(base):
    # 20261130-02 T6/T7: sink 透出 refine（可空）与逐目标 covis 指标。
    center = base[5][0]["center_xyz_m"]
    hub, moves, at_home = _embedded(base, center=list(center))
    res = hub.payload()["result"]
    assert res is not None and "refine" in res
    assert res["covis"]["n_covis"] >= 60 and res["covis"]["median_3d_mm"] <= 5.0
