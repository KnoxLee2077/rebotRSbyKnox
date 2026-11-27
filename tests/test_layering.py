"""AST-only layering gate for the DevArm-Grasp Python tree (20261125-04 T6).

No measured module is imported here: this test must also run in minimal offline
environments and must not mutate hardware-facing singletons.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
UTILS = DEVARM / "utils"

# layer number -> registered utils modules. rs_kinematics is one package.
LAYER_MODULES = {
    0: {"__init__", "camera_utils", "common_utils", "graspnet_utils",
        "ordinary_grasp", "transforms", "yolo_utils"},
    1: {"cpp_backend", "rs_kinematics", "payload", "ik_geometry"},
    2: {"smooth_motion", "rt_backend", "rt_state_proxy", "motion_trace",
        "safe_exit", "estop", "teach_lock", "gripper_contact"},
    3: {"arm_planner", "ik_candidates", "ik_plan", "ik_session",
        "attitude_candidates", "side_gates", "lift_path", "base_frame_grasp",
        "visual_servo", "global_cam_bridge", "handeye_verify", "continuous_obs"},
    4: {"grasp_flow", "teach_flow", "grasp_retry", "touch_test", "side_session",
        "live_ui", "global_cam_flow"},
}
MODULE_LAYER = {m: layer for layer, mods in LAYER_MODULES.items() for m in mods}
# Non-utils destinations named in the architecture table.
EXTERNAL_LAYER = {
    "grasp_driver": 2,       # drivers/robot/grasp_driver.py
    "cpp_core": 1,           # cpp_core/** Python/C++ numerical kernel
    "drivers.camera": 0,     # drivers/camera/**
}

# Current architecture violations, frozen so the list can only shrink. Each
# entry must keep a precise reason; removing the violating import without
# removing its entry is a test failure.
FROZEN_EXCEPTIONS = {
    ("estop", "lift_path"): (
        "EStop owns the folded-pose recovery helper today; moving recovery "
        "poses down to L2 is a separate behaviour-risk refactor."),
    ("ik_geometry", "base_frame_grasp"): (
        "ik_geometry reuses base_frame_grasp.mask_cloud_base for the exact "
        "erosion/flying-pixel/MAD cloud prefix (20261125-02); duplicating it "
        "in L1 would create a parity fork."),
    ("safe_exit", "base_frame_grasp"): (
        "safe_exit's guarded retreat still consults grasp-pose helpers from "
        "the planning layer; changing that control path requires real-machine "
        "validation."),
    ("safe_exit", "ik_candidates"): (
        "safe_exit reuses candidate/IK validation helpers for guarded moves; "
        "this is a control-safety dependency and cannot be moved casually."),
    ("safe_exit", "lift_path"): (
        "safe_exit and lift_path share the folded/lift return geometry by "
        "design; physical motion semantics are validated together."),
}


def _layer(name: str) -> int:
    if name in MODULE_LAYER:
        return MODULE_LAYER[name]
    return EXTERNAL_LAYER.get(name, 99)


def _norm_module(module: str | None) -> str | None:
    if not module:
        return None
    if module == "drivers.robot.grasp_driver" or module.startswith(
            "drivers.robot.grasp_driver."):
        return "grasp_driver"
    if module == "cpp_core" or module.startswith("cpp_core."):
        return "cpp_core"
    if module == "drivers.camera" or module.startswith("drivers.camera."):
        return "drivers.camera"
    parts = module.split(".")
    if parts[0] == "utils" and len(parts) > 1 and parts[1] in MODULE_LAYER:
        return parts[1]
    if len(parts) == 1 and parts[0] in MODULE_LAYER:
        return parts[0]
    return None


def _edges_from_file(path: Path, src: str) -> set[tuple[str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    edges: set[tuple[str, str]] = set()

    def add(dst: str | None) -> None:
        if dst and dst != src:
            edges.add((src, dst))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(_norm_module(alias.name))
        elif isinstance(node, ast.ImportFrom):
            # level=1 is the package-internal `from .x` / `from . import x`
            # form. ast.walk deliberately includes function-local imports.
            if node.level == 1:
                if node.module:
                    add(_norm_module("utils." + node.module))
                else:
                    for alias in node.names:
                        if alias.name in MODULE_LAYER:
                            add(alias.name)
            elif node.level == 0 and node.module:
                add(_norm_module(node.module))
                if node.module == "utils":
                    for alias in node.names:
                        if alias.name in MODULE_LAYER:
                            add(alias.name)
                # Flat fallback imports (`from base_frame_grasp import ...`)
                # are the same dependency when sys.path points at utils/.
                if len(node.module.split(".")) == 1 and node.module in MODULE_LAYER:
                    add(node.module)
    return edges


def collect_edges() -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for path in sorted(UTILS.glob("*.py")):
        edges.update(_edges_from_file(path, path.stem))
    rs_dir = UTILS / "rs_kinematics"
    if rs_dir.is_dir():
        for path in sorted(rs_dir.glob("*.py")):
            edges.update(_edges_from_file(path, "rs_kinematics"))
    return edges


class LayeringTests(unittest.TestCase):
    def test_every_utils_module_is_registered(self) -> None:
        actual = {p.stem for p in UTILS.glob("*.py")}
        if (UTILS / "rs_kinematics").is_dir():
            actual.add("rs_kinematics")
        registered = set(MODULE_LAYER)
        missing = sorted(actual - registered)
        stale = sorted(registered - actual)
        self.assertEqual([], missing,
                         "new utils module(s) must be registered in ARCHITECTURE.md/test_layering.py")
        self.assertEqual([], stale, "registered module(s) no longer exist")

    def test_import_direction_or_frozen_exception(self) -> None:
        edges = collect_edges()
        violations = sorted(
            (src, dst) for src, dst in edges
            if _layer(dst) > _layer(src) and (src, dst) not in FROZEN_EXCEPTIONS)
        self.assertEqual([], violations,
                         "layer(dst) must be <= layer(src), or add an explicitly justified frozen exception")

    def test_frozen_exceptions_do_not_go_stale(self) -> None:
        edges = collect_edges()
        stale = sorted(edge for edge in FROZEN_EXCEPTIONS if edge not in edges)
        self.assertEqual([], stale,
                         "frozen exception edge disappeared; shrink FROZEN_EXCEPTIONS in the same change")
        for edge, reason in FROZEN_EXCEPTIONS.items():
            self.assertIsInstance(reason, str)
            self.assertGreaterEqual(len(reason.strip()), 40,
                                    f"frozen exception {edge} needs an explanatory comment")

    def test_no_unregistered_high_level_dependency_sneaks_in(self) -> None:
        # Unknown destinations are layer 99; if they appear in a utils import
        # they are almost certainly a missing registration rather than a legal
        # low-level dependency. External pseudo-modules above are whitelisted.
        unknown = sorted((s, d) for s, d in collect_edges() if _layer(d) == 99)
        self.assertEqual([], unknown)


if __name__ == "__main__":
    unittest.main()
