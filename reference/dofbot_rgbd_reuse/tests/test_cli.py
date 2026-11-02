"""CLI end-to-end smoke tests (all offline: replay fixture / synthetic images)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import DEFAULT_CONFIG_PATH, FIXTURE_RECORDING

from dofbot_rgbd.cli import main


def test_detect_red_image_offline(tmp_path, capsys):
    import cv2

    img = np.zeros((120, 160, 3), np.uint8)
    img[:] = (40, 40, 40)
    img[30:90, 5:65] = (0, 0, 220)  # center u=35, 35/160=0.22 -> "left"
    p = tmp_path / "red.png"
    cv2.imwrite(str(p), img)
    rc = main(["detect-red", "--config", str(DEFAULT_CONFIG_PATH), "--image", str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "found=1" in out
    assert "region=left" in out  # 0.22 < center band lower edge 0.35


def test_probe_replay(tmp_path, capsys):
    rc = main(["probe", "--input", str(FIXTURE_RECORDING), "--config", str(DEFAULT_CONFIG_PATH)])
    out = capsys.readouterr().out
    assert rc == 0
    assert '"backend"' in out and "replay" in out
    assert "frame_count" in out


def test_probe_saves_json(tmp_path):
    out_file = tmp_path / "probe.json"
    rc = main(
        [
            "probe",
            "--input",
            str(FIXTURE_RECORDING),
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--json",
            str(out_file),
        ]
    )
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["backend"] == "replay"
    assert data["frame_count"] == 5


def test_replay_headless(tmp_path, capsys):
    rc = main(
        [
            "replay",
            "--input",
            str(FIXTURE_RECORDING),
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--headless",
            "--frames",
            "3",
        ]
    )
    assert rc == 0
    out = capsys.readouterr()
    assert "view finished" in out.err or "view finished" in out.out


def test_run_headless_with_jsonl(tmp_path):
    out_jsonl = tmp_path / "obs.jsonl"
    rc = main(
        [
            "run",
            "--input",
            str(FIXTURE_RECORDING),
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--headless",
            "--frames",
            "5",
            "--jsonl",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(lines[0])["type"] == "meta"
    statuses = [json.loads(line)["status"] for line in lines[1:]]
    # fixture: ok, ok, sync_error (200ms), ok, ok
    assert statuses == ["ok", "ok", "sync_error", "ok", "ok"]
    sync = json.loads(lines[3])
    assert sync["point_camera_m"] is None
    ok = json.loads(lines[1])
    assert ok["point_camera_m"] is not None
    assert ok["detection"]["horizontal_region"] == "left"
    assert ok["depth_m"] == pytest.approx(0.45, abs=1e-3)
    right = json.loads(lines[4])
    assert right["detection"]["horizontal_region"] == "right"
    # depth is temporally smoothed (window=5): frame 4 = median(0.45, 0.45, 0.50, 0.50)
    assert right["depth_m"] == pytest.approx(0.475, abs=1e-3)
    assert right["point_camera_m"][0] > 0
    assert ok["point_camera_m"][0] < 0


def test_config_error_exit_code(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("depth:\n  min_m: -1.0\n  max_m: 1.0\n", encoding="utf-8")
    rc = main(["probe", "--config", str(bad), "--input", str(FIXTURE_RECORDING)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "depth.min_m" in err and "must be" in err


def test_missing_recording_exit_code(capsys):
    rc = main(["probe", "--input", "no_such_dir", "--config", str(DEFAULT_CONFIG_PATH)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "recording dir not found" in err


def test_no_sdk_live_backend_hint(capsys):
    rc = main(["probe", "--backend", "orbbec", "--config", str(DEFAULT_CONFIG_PATH)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "pyorbbecsdk" in err  # actionable hint for the offline machine


def test_display_conflict_exit_code(capsys):
    rc = main(
        [
            "view",
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--input",
            str(FIXTURE_RECORDING),
            "--display",
            "--headless",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert "mutually exclusive" in err


def test_display_without_gui_reports_clean_error(capsys):
    """--display with a headless OpenCV build must fail with a clear hint,
    never with an obscure cv2 exception."""
    rc = main(
        [
            "view",
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--input",
            str(FIXTURE_RECORDING),
            "--display",
            "--frames",
            "2",
        ]
    )
    err = capsys.readouterr().err
    if rc != 0:
        assert "display error" in err and "--headless" in err
    # if the environment DOES have a GUI, rc==0 is also acceptable
