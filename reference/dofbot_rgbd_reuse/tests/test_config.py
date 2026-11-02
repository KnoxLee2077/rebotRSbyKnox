"""Configuration validation tests: errors must name field, value and range."""

from __future__ import annotations

import pytest
import yaml
from conftest import DEFAULT_CONFIG_PATH, make_config

from dofbot_rgbd.config import Config, ConfigError


def _write(tmp_path, data) -> str:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(p)


def _bad_cfg(**over):
    cfg = Config.from_yaml(str(DEFAULT_CONFIG_PATH))
    for section, values in over.items():
        getattr(cfg, section).__dict__.update(values)
    return cfg._raw  # noqa: SLF001 - reuse raw dict for rewrite


@pytest.mark.parametrize(
    "mutate,field",
    [
        (lambda d: d["depth"].update({"min_m": -1.0}), "depth.min_m"),
        (lambda d: d["depth"].update({"max_m": 0.1}), "depth.max_m"),
        (lambda d: d["depth"].update({"min_samples": 0}), "depth.min_samples"),
        (lambda d: d["depth"].update({"mad_scale": -1}), "depth.mad_scale"),
        (lambda d: d["detection"].update({"min_area_px": 0}), "detection.min_area_px"),
        (lambda d: d["detection"].update({"min_fill_ratio": 1.7}), "detection.min_fill_ratio"),
        (lambda d: d["detection"].update({"center_band": [0.8, 0.2]}), "detection.center_band"),
        (
            lambda d: d["detection"].update({"gaussian_blur_ksize": 2}),
            "detection.gaussian_blur_ksize",
        ),
        (lambda d: d["camera"].update({"alignment": "banana"}), "camera.alignment"),
        (lambda d: d["camera"].update({"frame_timeout_ms": 5}), "camera.frame_timeout_ms"),
        (lambda d: d["camera"].update({"max_sync_delta_ms": -3}), "camera.max_sync_delta_ms"),
        (lambda d: d["camera"].update({"depth_scale_unit": "cm"}), "camera.depth_scale_unit"),
        (
            lambda d: d["camera"].update(
                {"color": {"width": 0, "height": 480, "format": "MJPG", "fps": 30}}
            ),
            "camera.color",
        ),
        (lambda d: d["runtime"].update({"log_level": "LOUD"}), "runtime.log_level"),
        (lambda d: d["runtime"].update({"log_every_n_frames": 0}), "runtime.log_every_n_frames"),
        (lambda d: d["output"].update({"units": "millimeters"}), "output.units"),
    ],
)
def test_validation_names_field_value_and_range(tmp_path, mutate, field):
    cfg = Config.from_yaml(str(DEFAULT_CONFIG_PATH))
    data = cfg._raw  # noqa: SLF001
    mutate(data)
    path = _write(tmp_path, data)
    with pytest.raises(ConfigError) as exc:
        Config.from_yaml(path)
    message = str(exc.value)
    assert field in message, f"expected '{field}' in error, got: {message}"
    assert "must be" in message


def test_hsv_range_validation(tmp_path):
    cfg = Config.from_yaml(str(DEFAULT_CONFIG_PATH))
    data = cfg._raw  # noqa: SLF001
    data["detection"]["hsv_red_ranges"][0]["high"] = [200, 255, 255]  # H > 180
    path = _write(tmp_path, data)
    with pytest.raises(ConfigError, match="hsv_red_ranges"):
        Config.from_yaml(path)


def test_missing_file_error():
    with pytest.raises(ConfigError, match="not found"):
        Config.from_yaml("no_such_config.yaml")


def test_garbage_yaml_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("camera: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        Config.from_yaml(str(p))


def test_config_snapshot_and_hash():
    cfg = make_config()
    snap = cfg.snapshot_dict()
    assert snap["camera"]["max_sync_delta_ms"] == 80.0
    h1 = cfg.config_hash()
    cfg2 = make_config()
    assert cfg2.config_hash() == h1
    cfg2.detection.min_area_px = 999
    assert cfg2.config_hash() != h1
