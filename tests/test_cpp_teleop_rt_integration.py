"""Integration gates for the opt-in native teleop backend wiring."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "teleop_collect.py"


class CppTeleopIntegrationTests(unittest.TestCase):
    def test_cli_default_remains_python_and_cpp_is_explicit(self):
        tree = ast.parse(TOOL.read_text(encoding="utf-8"), filename=str(TOOL))
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--teleop-backend":
                    found = True
                    kws = {kw.arg: kw.value for kw in node.keywords}
                    self.assertEqual("python", ast.literal_eval(kws["default"]))
        self.assertTrue(found, "--teleop-backend is missing")

    def test_no_silent_fallback_wording_in_entry(self):
        txt = TOOL.read_text(encoding="utf-8")
        self.assertIn("--teleop-backend cpp unavailable", txt)
        self.assertIn("teleop_configure", txt)
        self.assertIn("except Exception as exc:\n                raise StartupGateError", txt)


if __name__ == "__main__":
    unittest.main()
