"""Zero-hardware regression tests for offline next-view selection and evidence."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial import cKDTree

DEVARM = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
if str(DEVARM) not in sys.path:
    sys.path.insert(0, str(DEVARM))

from scripts.analysis.scene_3d_nbv import (
    build_demo_pair, build_preview_payload, evaluate_target_alignment, load_saved_view,
)
from utils.scene_3d_nbv_flow import refine_second_view
from scripts.analysis.scene_3d_offline_viewer import _wait_next_snapshot
from scripts.calib.two_view_overlap import build_raw_view
from utils.camera_utils import load_config
from utils.scene_3d import Scene3DWorker, parse_scene_3d_config


@pytest.fixture(scope="module")
def demo():
    config = load_config(DEVARM / "config/default.yaml")
    cfg = replace(parse_scene_3d_config(config), enabled=True, temporal_window=1,
                  track_enabled=False, plane_correction_enabled=False, log_enabled=False)
    first, second = build_demo_pair(config)
    worker = Scene3DWorker(cfg)
    try:
        worker.submit(first.color_bgr, first.depth_mm, first.K, first.T_cam2base_raw, None, force=True)
        snap = _wait_next_snapshot(worker, -1, timeout=10)
        assert snap is not None
        assert len(snap.objects) == 1
        return config, cfg, first, second, snap.objects
    finally:
        worker.close()


def test_second_view_adds_only_samples_on_the_previously_hidden_box_side(demo):
    _, cfg, first, second, objects = demo
    payload = build_preview_payload(first, second, objects, cfg, "synthetic")
    assert payload["alignment"] == "PASS"
    target = payload["targets"][objects[0]["id"]]
    assert target["suggestion"]["side"] == "left"
    pts = np.asarray(target["points_xyzrgb"]).reshape((-1, 6))[:, :3]
    assert len(pts) == target["new_voxels"] and len(pts) >= 30
    # The ray-cast box's +Y wall is hidden in view 1. The overlay uses real
    # samples from view 2 down to float32 accuracy, not voxel centers or a plane fit.
    np.testing.assert_allclose(pts[:, 1], -0.111, atol=0.001)
    assert np.all(cKDTree(second.pts_fg).query(pts)[0] < 1e-6)
    assert np.count_nonzero(cKDTree(first.pts_fg).query(pts)[0] > 0.010) >= 30


def test_bad_duplicate_or_missing_view_does_not_merge(demo):
    config, cfg, first, second, objects = demo
    wrong = second.T_cam2base_raw.copy()
    wrong[2, 3] += 0.024
    shifted = build_raw_view(
        second.color_bgr, second.depth_mm, second.K, None, None, config,
        T_cam2base_fallback=wrong,
    )
    cases = ((None, "MISSING"), (first, "INSUFFICIENT_BASELINE"), (shifted, "FAIL"),
             (replace(second, dq_capture_deg=0.11), "UNQUALIFIED"))
    for alternate, expected in cases:
        payload = build_preview_payload(first, alternate, objects, cfg, "recorded")
        target = payload["targets"][objects[0]["id"]]
        assert payload["alignment"] == expected
        assert payload["second_camera_xyz_m"] is None
        assert target["new_voxels"] == 0
        assert target["points_xyzrgb"] == []


def test_replay_uses_explicit_raw_pose_and_rejects_leveled_only(tmp_path, demo):
    config, _, first, _, _ = demo
    path = tmp_path / "view1.npz"
    frame = {
        "color_bgr": first.color_bgr, "depth_mm": first.depth_mm, "K": first.K,
        "T_cam2base": np.eye(4), "dq_capture_deg": np.array([0.024]),
    }
    np.savez(path, **frame)
    with pytest.raises(KeyError, match="T_cam2base_raw"):
        load_saved_view(path, config)
    np.savez(path, **frame, T_cam2base_raw=first.T_cam2base_raw)
    loaded = load_saved_view(path, config)
    np.testing.assert_array_equal(loaded.T_cam2base_raw, first.T_cam2base_raw)
    assert loaded.dq_capture_deg == 0.024


def test_covis_free_space_gate_passes_demo_and_rejects_horizontal_shift(demo):
    # 20261130-02 T6/T7: 共视 + 双向自由空间门禁——demo 合法双视角 PASS 且
    # 输出 covis 指标；+30mm X 纯水平错位（平顶盒卡死场景）被准确检出。
    config, cfg, first, second, objects = demo
    payload0 = build_preview_payload(first, None, objects, cfg, "synthetic")
    lo, hi = (np.asarray(b) for b in payload0["targets"][objects[0]["id"]]["bounds_xyz_m"])
    aim = (lo + hi) / 2

    code_ok, metrics_ok = evaluate_target_alignment(first, second, lo, hi, aim, cfg)
    assert code_ok == "PASS"
    assert metrics_ok["covis"]["n_covis"] >= 60
    assert metrics_ok["covis"]["median_3d_mm"] <= 5.0
    assert metrics_ok["covis"]["free_space_ratio"] <= 0.30

    wrong = second.T_cam2base_raw.copy()
    wrong[0, 3] += 0.030
    shifted = build_raw_view(
        second.color_bgr, second.depth_mm, second.K, None, None, config,
        T_cam2base_fallback=wrong,
    )
    code_bad, metrics_bad = evaluate_target_alignment(first, shifted, lo, hi, aim, cfg)
    assert code_bad == "FAIL"
    assert metrics_bad["covis"]["free_space_ratio"] > 0.30

    # payload 逐目标透出 covis 指标
    payload = build_preview_payload(first, second, objects, cfg, "synthetic")
    assert payload["targets"][objects[0]["id"]]["covis"]["n_covis"] >= 60
    assert payload["refine"] is None


def test_replay_190747_symmetric_refine_recovers_and_merges(demo):
    # 20261130-02 T6/T7: 非覆写录包回放——对称 3-DOF 目标点配准把 9.5mm
    # 真实错位压回共视+双向自由空间门禁内，目标新增体素 >=60。
    # 录包目录缺失时 skip，绝不改写 Log/nbv/ 下任何文件。
    sess = DEVARM / "Log" / "nbv" / "20261130-190747"
    if not ((sess / "view1.npz").is_file() and (sess / "view2.npz").is_file()):
        pytest.skip("recorded NBV session 20261130-190747 not present")
    config, cfg, _, _, _ = demo
    v1 = load_saved_view(sess / "view1.npz", config)
    v2 = load_saved_view(sess / "view2.npz", config)
    worker = Scene3DWorker(cfg)
    try:
        worker.submit(v1.color_bgr, v1.depth_mm, v1.K, v1.T_cam2base_raw, None, force=True)
        snap = _wait_next_snapshot(worker, -1, timeout=15)
    finally:
        worker.close()
    assert snap is not None and snap.objects
    payload0 = build_preview_payload(v1, None, snap.objects, cfg, "recorded")
    tid = "O02" if "O02" in payload0["targets"] else next(iter(payload0["targets"]))
    lo, hi = (np.asarray(b) for b in payload0["targets"][tid]["bounds_xyz_m"])
    aim = (lo + hi) / 2
    v2u, ref = refine_second_view(v1, v2, aim, config, cfg, bounds=(lo, hi))
    assert ref["applied"], ref.get("reason")
    assert ref["shift_mm"] <= 18.0 and ref["rot_deg"] == 0.0
    payload = build_preview_payload(v1, v2u, snap.objects, cfg, "recorded",
                                    refined=True, refine_info=ref)
    assert payload["alignment"] == "PASS"
    assert payload["targets"][tid]["new_voxels"] >= 60
