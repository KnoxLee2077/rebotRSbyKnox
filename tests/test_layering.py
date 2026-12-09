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
    1: {"cpp_backend", "rs_kinematics", "payload", "ik_geometry", "scene_3d_ref", "live_world_map", "vision_cloud_math",
        "local_surface_3d"},
    2: {"smooth_motion", "rt_backend", "rt_state_proxy", "motion_trace",
        "safe_exit", "estop", "teach_lock", "gripper_contact", "dataset_recorder", "lift_path", "runtime_ctx",
        "teleop_native"},
    3: {"arm_planner", "ik_candidates", "ik_plan", "ik_session",
        "attitude_candidates", "side_gates", "base_frame_grasp",
        "place_plan", "place_scan", "container_place", "corridor_audit", "place_surface",
        "visual_servo", "visual_servo_cfg", "global_cam_bridge", "handeye_verify",
        "handeye_solvers", "joint_offset_calib",
        "continuous_obs", "grasp_vlm_advisor", "scene_3d", "scene_3d_calib",
        "scene_3d_nbv_core", "grasp_cfg", "urdf_mesh_assets", "hand_servo_core", "teleop_bridge", "smolvla_client"},
    4: {"grasp_flow", "grasp_traj_exec", "grasp_retry_exec",
        "place_flow", "place_container_flow", "place_teach_flow",
        "teach_flow", "grasp_retry", "touch_test",
        "side_session", "side_session_stages", "live_ui", "global_cam_flow", "vlm_chat_ui",
        "scene_3d_ui", "scene_3d_nbv_flow", "http_ui_base", "vlm_flow", "live_loop",
        "hand_servo_ui", "hand_servo_flow", "teleop_collect_flow",
        "smolvla_hybrid_flow"},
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
    ("safe_exit", "base_frame_grasp"): (
        "safe_exit's guarded retreat still consults grasp-pose helpers from "
        "the planning layer; changing that control path requires real-machine "
        "validation."),
    ("safe_exit", "ik_candidates"): (
        "safe_exit reuses candidate/IK validation helpers for guarded moves; "
        "this is a control-safety dependency and cannot be moved casually."),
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

    def test_zero_rust_core_imports_and_dir(self) -> None:
        # 20261208-03a: rust_core/ is physically removed and all 18 3D/geometry
        # kernels live under cpp_core (L1). AST-verify zero lingering imports.
        retired_pkg = "".join(("rust", "_core"))
        retired_mod = "".join(("_rebot_", "rust", "_core"))
        self.assertFalse((DEVARM / retired_pkg).exists(), f"{retired_pkg} directory must not exist")

        facade = DEVARM / "cpp_core" / "__init__.py"
        self.assertTrue(facade.is_file(), "cpp_core/__init__.py facade missing")
        edges = _edges_from_file(facade, "cpp_core")
        bad = sorted((s, d) for s, d in edges if _layer(d) > 1)
        self.assertEqual([], bad, "L1 cpp_core facade must not import L2+ modules")
        self.assertEqual("cpp_core", _norm_module("cpp_core"))
        self.assertEqual("cpp_core", _norm_module("cpp_core._rebot_cpp_core"))
        self.assertEqual(1, _layer("cpp_core"))
        self.assertLess(_layer("cpp_core"), _layer("scene_3d"))
        self.assertLess(_layer("cpp_core"), _layer("place_plan"))

        skip_parts = {"__pycache__", "build", "target"}
        roots = [DEVARM, REPO / "tools", REPO / "tests", REPO / "scripts"]
        retired_hits: list[tuple[str, str]] = []
        for root in roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("*.py")):
                if any(part in skip_parts for part in path.parts):
                    continue
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    mods: list[str] = []
                    if isinstance(node, ast.Import):
                        mods = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        mods = [node.module]
                    for mod in mods:
                        if (
                            mod == retired_pkg
                            or mod.startswith(retired_pkg + ".")
                            or mod == retired_mod
                            or mod.startswith(retired_mod + ".")
                        ):
                            retired_hits.append((str(path.relative_to(REPO)), mod))
        self.assertEqual([], sorted(retired_hits), "retired Rust module import still present")

    def test_runtime_scripts_never_import_l5(self) -> None:
        # 20261130-03 T2: root runtime scripts (L4) must never import L5
        # scripts.analysis / scripts.checks (only collect_handeye_eih's
        # existing calib helper import is whitelisted).
        calib_whitelist = {("collect_handeye_eih.py", "scripts.calib.verify_handeye")}
        bad: list[tuple[str, str]] = []
        for path in sorted((DEVARM / "scripts").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods = [node.module]
                for mod in mods:
                    if mod.startswith(("scripts.analysis", "scripts.checks", "scripts.calib")):
                        if (path.name, mod) not in calib_whitelist:
                            bad.append((path.name, mod))
        self.assertEqual([], sorted(bad), "L4 runtime script must not import L5 modules")

    def test_main_repo_never_imports_papers(self) -> None:
        # Unidirectional dependency gate: papers/<topic>/ calls main repo,
        # never the reverse. Pure AST walk over reference/, tools/, scripts/.
        skip_parts = {"__pycache__", "build", "target"}
        roots = [DEVARM, REPO / "tools", REPO / "scripts"]
        bad: list[tuple[str, str]] = []
        for root in roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("*.py")):
                if any(part in skip_parts for part in path.parts):
                    continue
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    mods: list[str] = []
                    if isinstance(node, ast.Import):
                        mods = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        mods = [node.module]
                    for mod in mods:
                        if mod == "papers" or mod.startswith("papers."):
                            bad.append((str(path.relative_to(REPO)), mod))
        self.assertEqual([], sorted(bad), "main repo (reference/tools/scripts) must never import papers")


if __name__ == "__main__":
    unittest.main()
