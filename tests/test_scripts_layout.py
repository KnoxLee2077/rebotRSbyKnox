"""Layout guard for taskbook 20261125-01 — scripts/ three-way reorg.

Pure offline: filesystem + AST only; never imports a migrated script.
"""
import ast
import io
import os
import py_compile
import re
import tokenize
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
SCRIPTS = GRASP / "scripts"

LOCKED = {
    "collect_handeye_eih.py", "grasp.py", "graspnet_camera_demo.py",
    "main.py", "object_detection.py", "ordinary_grasp_pipeline.py",
    "set.py",
}
CALIB = {
    "calibrate_global_bridge.py", "calibrate_global_intrinsics.py",
    "cam_gil_probe.py", "estop_hotkey.py", "gemini305_hw_probe.py",
    "measure_gripper_limit.py", "sdo_latency_probe.py",
    "table_span_measure.py", "tcp_touch_calib.py", "tcp_touch_marker.py",
    "verify_handeye.py",
}
ANALYSIS = {
    "continuous_obs_report.py", "friction_identify.py", "ik_center_compare.py",
    "ik_dataset_export.py", "ik_reach_sweep.py", "j1_friction_identify.py",
    "motion_trace_report.py", "offline_candidate_check.py", "payload_gravity_fit.py",
    "phase4_direct_gate_audit.py", "profile_cpp_candidates.py", "reach_tilt_sweep.py",
    "teach_bias_analysis.py", "teach_report.py", "z_track_stats.py",
}
CHECKS = {
    "attitude_feasibility_offline_check.py", "estop_offline_check.py",
    "fault_offline_check.py", "free_j1_offline_check.py",
    "friction_ff_offline_check.py", "friction_identify_offline_check.py",
    "grasp_retry_offline_check.py",
    "gripper_contact_offline_check.py", "handeye_offline_check.py",
    "ik_approach_offline_check.py", "ik_center_source_offline_check.py",
    "ik_collision_offline_check.py", "ik_dataset_offline_check.py",
    "ik_multi_offline_check.py", "ik_offline_check.py",
    "ik_orient_offline_check.py", "ik_score_offline_check.py",
    "ik_session_rank_offline_check.py", "ik_staging_offline_check.py",
    "ik_steepest_offline_check.py", "ik_sweep_offline_check.py",
    "j1_flip_offline_check.py", "j1_friction_offline_check.py",
    "j1_lead_replay_offline_check.py", "j1_stick_replay_offline_check.py",
    "motion_trace_offline_check.py", "motion_view_offline_check.py",
    "q_release_offline_check.py", "reach_safety_offline_check.py",
    "rs_kin_offline_check.py", "safe_rest_offline_check.py",
    "smooth_offline_check.py", "smooth_timing_offline_check.py",
    "smooth_traj_cpp_offline_check.py", "table_span_offline_check.py",
    "touch_exit_offline_check.py", "visual_servo_offline_check.py",
}
MOVED = {n[:-3]: c for c, s in (("calib", CALIB), ("analysis", ANALYSIS),
                               ("checks", CHECKS)) for n in s}
# modules allowed a non-2 parents index: file -> allowed k set
PARENTS_OK = {"q_release_offline_check.py": {2, 4}}
# files allowed a single bare .parent off __file__ (self-dir sys.path insert)
PARENT_ONE_OK = {"fault_offline_check.py"}


def _mentions_file(node) -> bool:
    return any(isinstance(n, ast.Name) and n.id == "__file__"
               for n in ast.walk(node))


def _expr_spine_is_file_chain(node) -> bool:
    # Follow the operator spine of an expression (Subscript/Attribute .value,
    # Call .func, BinOp operands). True when the expression itself IS a
    # __file__-derived chain (e.g. `Path(__file__).resolve().parents[2]` left
    # bare after losing its `ROOT =` target) — as opposed to a call that
    # merely mentions __file__ inside an argument (sys.path.insert, run, ...).
    while True:
        if isinstance(node, (ast.Subscript, ast.Attribute)):
            node = node.value
        elif isinstance(node, ast.Call):
            if any(isinstance(a, ast.Name) and a.id == "__file__"
                   for a in node.args):
                return True
            node = node.func
        elif isinstance(node, ast.BinOp):
            return (_expr_spine_is_file_chain(node.left)
                    or _expr_spine_is_file_chain(node.right))
        else:
            return isinstance(node, ast.Name) and node.id == "__file__"


def _outermost_attr(nodes, inner_attr):
    inner_ids = {id(n.value) for n in nodes
                 if isinstance(n.value, ast.Attribute)
                 and n.value.attr == inner_attr}
    return [n for n in nodes if id(n) not in inner_ids]


def _outermost_dirname(calls):
    inner_ids = {id(n.args[0]) for n in calls
                 if n.args and isinstance(n.args[0], ast.Call)
                 and isinstance(n.args[0].func, ast.Attribute)
                 and n.args[0].func.attr == "dirname"}
    return [n for n in calls if id(n) not in inner_ids]


def _dirname_depth(call):
    n = 0
    node = call
    while (isinstance(node, ast.Call)
           and isinstance(node.func, ast.Attribute)
           and node.func.attr == "dirname" and node.args):
        n += 1
        node = node.args[0]
    return n


def _parent_depth(attr):
    n = 0
    node = attr
    while isinstance(node, ast.Attribute) and node.attr == "parent":
        n += 1
        node = node.value
    return n


def _strip_comments(src: str) -> str:
    toks = [t for t in tokenize.generate_tokens(io.StringIO(src).readline)
            if t.type != tokenize.COMMENT]
    return tokenize.untokenize(toks)


class LayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.moved_files = (
            [SCRIPTS / "calib" / n for n in sorted(CALIB)]
            + [SCRIPTS / "analysis" / n for n in sorted(ANALYSIS)]
            + [SCRIPTS / "checks" / n for n in sorted(CHECKS)])

    def test_file_sets(self):
        self.assertEqual({p.name for p in SCRIPTS.glob("*.py")}, LOCKED)
        self.assertFalse((SCRIPTS / "__init__.py").exists(),
                         "scripts/ root must stay a namespace package")
        for d, names in (("calib", CALIB), ("analysis", ANALYSIS),
                         ("checks", CHECKS)):
            sub = SCRIPTS / d
            self.assertTrue(sub.is_dir(), d)
            self.assertTrue((sub / "__init__.py").is_file(), d)
            self.assertEqual(
                {p.name for p in sub.glob("*.py")} - {"__init__.py"},
                names, d)
            self.assertEqual(len(names),
                             {"calib": 11, "analysis": 15,
                              "checks": 37}[d])

    def test_all_moved_compile(self):
        for p in self.moved_files:
            with self.subTest(file=p.name):
                py_compile.compile(str(p), doraise=True)

    def test_root_expr_depths(self):
        for p in self.moved_files:
            tree = ast.parse(p.read_text(encoding="utf-8"))
            parents_subs = [n for n in ast.walk(tree)
                            if isinstance(n, ast.Subscript)
                            and isinstance(n.value, ast.Attribute)
                            and n.value.attr == "parents"
                            and _mentions_file(n.value)]
            allowed = PARENTS_OK.get(p.name, {2})
            for n in parents_subs:
                idx = n.slice.value if isinstance(n.slice, ast.Constant) else None
                with self.subTest(file=p.name, line=n.lineno):
                    self.assertIn(idx, allowed,
                                  f"parents[{idx}] at {p.name}:{n.lineno}")
            parent_attrs = _outermost_attr(
                [n for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute) and n.attr == "parent"],
                "parent")
            for n in parent_attrs:
                if not _mentions_file(n.value):
                    continue
                depth = _parent_depth(n)
                with self.subTest(file=p.name, line=n.lineno):
                    if p.name in PARENT_ONE_OK:
                        self.assertEqual(depth, 1)
                    else:
                        self.assertEqual(depth, 0,
                                         f".parent chain at {p.name}:{n.lineno}")
            dirname_calls = _outermost_dirname(
                [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "dirname"])
            for n in dirname_calls:
                if not _mentions_file(n):
                    continue
                with self.subTest(file=p.name, line=n.lineno):
                    self.assertEqual(_dirname_depth(n), 3,
                                     f"dirname depth at {p.name}:{n.lineno}")
            bare = [n for n in ast.walk(tree)
                    if isinstance(n, ast.Expr)
                    and _expr_spine_is_file_chain(n.value)]
            for n in bare:
                with self.subTest(file=p.name, line=n.lineno):
                    self.fail(f"bare __file__ expression at "
                              f"{p.name}:{n.lineno} (ROOT assignment lost?)")

    def test_root_expr_resolves_to_devarm(self):
        for p in self.moved_files:
            with self.subTest(file=p.name):
                root = p.resolve().parents[2]
                self.assertTrue((root / "config" / "default.yaml").is_file(),
                                f"{root} missing config/default.yaml")
        qr = SCRIPTS / "checks" / "q_release_offline_check.py"
        self.assertTrue((qr.resolve().parents[4] / "config"
                         / "rs_lift_path.json").is_file(),
                        "q_release parents[4] must reach repo config/")

    def test_no_stale_script_refs(self):
        names = "|".join(sorted(map(re.escape, MOVED), key=len, reverse=True))
        bad_dotted = re.compile(
            r"scripts\.(?!calib\.|analysis\.|checks\.)(" + names + r")\b")
        bad_join = re.compile(
            r"['\"]scripts['\"]\s*[/,]\s*['\"](" + names + r"\.py)['\"]")
        bad_path = re.compile(
            r"scripts/(?!calib/|analysis/|checks/)(" + names + r")\.py")
        scope = []
        for d in (REPO / "tests", SCRIPTS, GRASP / "utils",
                  GRASP / "drivers", REPO / "scripts"):
            scope.extend(sorted(d.rglob("*.py")))
        for p in scope:
            src = _strip_comments(p.read_text(encoding="utf-8"))
            rel = p.relative_to(REPO)
            for rx, kind in ((bad_dotted, "scripts.<moved>"),
                             (bad_join, "\"scripts\" / \"<moved>.py\""),
                             (bad_path, "scripts/<moved>.py")):
                m = rx.search(src)
                with self.subTest(file=str(rel), kind=kind):
                    self.assertIsNone(m, f"{rel}: stale {kind}: {m and m.group(0)}")


if __name__ == "__main__":
    unittest.main()
