"""Offline unit tests for scripts/analysis/place_session_report.py (20261201-01 T0.3/T0.4)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
SCRIPT_PATH = GRASP_ROOT / "scripts" / "analysis" / "place_session_report.py"
sys.path.insert(0, str(GRASP_ROOT))

from scripts.analysis import place_session_report as psr  # noqa: E402


def _write_run(place_root: Path, name: str, *, ok: bool, stage: str, reason: str, outcome: str | None = None) -> Path:
    run_dir = place_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "schema": "place_run/1",
        "kind": "place",
        "class_name": "green block",
        "zone": "right_tray",
        "slot_index": 0,
        "scan_mode": "holding",
        "result": {"ok": ok, "stage": stage, "reason": reason, "elapsed_s": 3.4},
    }
    (run_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")
    if outcome is not None:
        (run_dir / "operator.json").write_text(
            json.dumps({"schema": "place_operator/1", "outcome": outcome}),
            encoding="utf-8",
        )
    return run_dir


class TestPlaceSessionReport(unittest.TestCase):
    def test_reason_filtering_and_histograms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            place_root = Path(tmp) / "Log" / "place"
            place_root.mkdir(parents=True)

            # 4 excluded context/full failures + 2 observe failures must NOT trigger 2A
            _write_run(place_root, "r01", ok=False, stage="context", reason="tray_full")
            _write_run(place_root, "r02", ok=False, stage="context", reason="missing_grasp_tilt")
            _write_run(place_root, "r03", ok=False, stage="observe_decision", reason="no_free_slot")
            _write_run(place_root, "r04", ok=False, stage="observe_decision", reason="placement_area_full")
            _write_run(place_root, "r05", ok=False, stage="observe_plan", reason="observe_pose_unreachable")
            _write_run(place_root, "r06", ok=False, stage="observe_carry", reason="observe_carry_retreat_failed")
            _write_run(place_root, "r07", ok=True, stage="done", reason="ok")
            _write_run(place_root, "r08", ok=True, stage="done", reason="ok")
            _write_run(place_root, "r09", ok=True, stage="done", reason="ok")
            _write_run(place_root, "r10", ok=True, stage="done", reason="ok")

            s_below = psr.summarize_place_sessions(psr.load_place_runs(place_root))
            self.assertEqual(s_below["total_place_runs"], 10)
            self.assertEqual(s_below["observe_fail_count"], 2)
            self.assertEqual(s_below["context_or_full_count"], 4)
            self.assertEqual(s_below["place_plan_fail_count"], 0)
            self.assertFalse(s_below["trigger_2a"])
            self.assertTrue(s_below["sample_size_sufficient"])
            self.assertEqual(s_below["reason_hist"]["tray_full"], 1)
            self.assertEqual(s_below["stage_hist"]["observe_decision"], 2)

            # Adding 3rd observe failure (out of all 5 observe reasons) hits >= 3 threshold
            _write_run(place_root, "r11", ok=False, stage="observe_plan", reason="observe_ik_failed")
            _write_run(place_root, "r12", ok=False, stage="observe_carry", reason="observe_carry_failed")
            _write_run(place_root, "r13", ok=False, stage="observe_capture", reason="observe_depth_invalid")
            s_hit = psr.summarize_place_sessions(psr.load_place_runs(place_root))
            self.assertEqual(s_hit["observe_fail_count"], 5)
            self.assertTrue(s_hit["trigger_2a"])

    def test_place_plan_referee_and_operator_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            place_root = Path(tmp) / "Log" / "place"
            place_root.mkdir(parents=True)
            for i in range(3):
                _write_run(place_root, f"p{i}", ok=False, stage="place_plan", reason="margin_deg")
            # Failed run marked tipped does NOT count toward tipped_or_shifted_ok_count
            _write_run(place_root, "f_tip", ok=False, stage="transfer", reason="place_transfer_failed", outcome="tipped")
            _write_run(place_root, "ok_tip", ok=True, stage="done", reason="ok", outcome="shifted")
            _write_run(place_root, "ok_scr", ok=True, stage="done", reason="ok", outcome="scraped")

            s = psr.summarize_place_sessions(psr.load_place_runs(place_root))
            self.assertEqual(s["place_plan_fail_count"], 3)
            self.assertTrue(s["need_referee_review"])
            self.assertEqual(s["tipped_or_shifted_ok_count"], 1)
            self.assertTrue(s["priority_2b"])
            self.assertTrue(s["need_2c"])

    def test_mark_cli_and_selftest_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            place_root = Path(tmp) / "Log" / "place"
            run_dir = _write_run(place_root, "run_001", ok=True, stage="done", reason="ok")
            outside = Path(tmp) / "other" / "run_001"
            outside.mkdir(parents=True)
            (outside / "info.json").write_text("{}", encoding="utf-8")

            cp_ok = subprocess.run(
                [
                    sys.executable, str(SCRIPT_PATH),
                    "--log-root", str(place_root),
                    "--mark", str(run_dir),
                    "--outcome", "tipped",
                    "--shift-mm", "3.5",
                    "--note", "edge tip",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cp_ok.returncode, 0, cp_ok.stderr)
            op = json.loads((run_dir / "operator.json").read_text(encoding="utf-8"))
            self.assertEqual(op["outcome"], "tipped")
            self.assertAlmostEqual(op["shift_mm"], 3.5)

            cp_bad = subprocess.run(
                [
                    sys.executable, str(SCRIPT_PATH),
                    "--log-root", str(place_root),
                    "--mark", str(outside),
                    "--outcome", "ok",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(cp_bad.returncode, 0)

        cp_self = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--selftest"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(cp_self.returncode, 0, cp_self.stdout + cp_self.stderr)


if __name__ == "__main__":
    unittest.main()
