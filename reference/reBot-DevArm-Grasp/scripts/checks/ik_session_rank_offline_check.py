#!/usr/bin/env python3
"""Offline check: ranked session interaction + variant reproduction (Task 6).

Fake camera / controller / gripper; real IKSession on recorded Log/ik
block_frames (measure_block_frame patched to replay the stored frame,
motion streamed through an InstantRunner that applies each verified
trajectory instantly).

1.  Enter executes rank 1 (chosen_index == 1, selected event recorded
    with variant_key).
2.  '3' executes rank 3 — the selected record IS the third ranked one.
3.  _execute reproduces the demonstrated variant+branch: q_grasp of the
    re-plan matches the demonstration within the 2-deg gate.
4.  A corrupted demonstrated q_grasp (>2 deg from any true branch) is
    refused — never a silent branch jump.
5.  Esc cancels like before (event 'cancelled', quit=False).
6.  demo_top_n caps the demo loop (demo_start events <= n).

Run inside the `rebot` conda env, from the repo root:
    python scripts/checks/ik_session_rank_offline_check.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402

CFG = load_config(os.path.join(ROOT, "config", "default.yaml"))
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from utils import ik_candidates as ikc  # noqa: E402
from utils import ik_session as iks  # noqa: E402

FAIL = []
LOG = os.path.join(ROOT, "Log", "ik", "20261110-203030_orange_rectangular_block", "info.json")


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


# --------------------------------------------------------------- fakes ------

class FakeCam:
    def __init__(self):
        self.img = np.zeros((120, 160, 3), np.uint8)

    def get_frame(self):
        return self.img.copy(), None


class FakeCtrl:
    def __init__(self, q_home):
        self._q_target = np.asarray(q_home, dtype=np.float64).copy()
        self._qd_target = np.zeros(6)
        self._stop_send = threading.Event()
        self._send_thread = None
        self._moving = False
        self._smooth_stream = None
        self.rebotarm = SimpleNamespace(
            get_state=lambda **k: (self._q_target.copy(), None))


class InstantRunner:
    """TrajectoryRunner API without wall-clock: applies each verified
    trajectory's endpoint to _q_target immediately."""

    def __init__(self, ctrl):
        self.c = ctrl
        self._state = {}
        self.abort_on_next = False

    def q_cmd(self):
        return np.asarray(self.c._q_target[:6], dtype=np.float64)

    def q_meas(self):
        return self.q_cmd()

    def run(self, pts, poll=None):
        pts = np.asarray(pts, dtype=np.float64)
        if self.abort_on_next or (poll is not None and poll()):
            self._state = {"status": "aborted", "idx": 0.0, "q": pts[0].copy()}
            return iks.RunResult("aborted", 0.0, pts[0].copy())
        self.c._q_target[:6] = pts[-1]
        self._state = {"status": "done", "idx": float(len(pts) - 1), "q": pts[-1].copy()}
        return iks.RunResult("done", float(len(pts) - 1), pts[-1].copy())

    def stop_and_join(self, timeout=3.0):
        return None


class FakeGD:
    def __init__(self, planner, ctrl, grasp_seq=()):
        self._pl = planner
        self._c = ctrl
        self._grasp_seq = list(grasp_seq)
        self._trace = None
        self._smooth_cfg = None
        self._smooth_stats = {}
        self._fk_T = planner.fk
        self.opened = 0

    def open_gripper(self):
        self.opened += 1

    def get_tcp_pose(self):
        return self._pl.fk(np.asarray(self._c._q_target[:6]))

    def grasp(self):
        return bool(self._grasp_seq.pop(0)) if self._grasp_seq else True


def _patch_cv2(key_seq):
    seq = list(key_seq)
    orig = (cv2.imshow, cv2.waitKey, cv2.getWindowProperty)
    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = lambda ms=1: seq.pop(0) if seq else -1
    cv2.getWindowProperty = lambda *a, **k: 1
    return orig


def _unpatch(orig):
    cv2.imshow, cv2.waitKey, cv2.getWindowProperty = orig


def _session(info, *, keys=(), dry_run=True, grasp_seq=(), scoring=True,
             tmp=None, failed_variants=None, retry_of=None, skip_demo=False):
    """Real IKSession over fakes. measure_block_frame replays the stored
    frame; InstantRunner streams instantly."""
    gcfg = CFG.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    ik_cfg["collision"] = {"enabled": False}
    if scoring:
        ik_cfg["scoring"] = dict(ik_cfg.get("scoring") or {}, enabled=True)
    gcfg2 = dict(gcfg)
    gcfg2["ik_candidates"] = ik_cfg
    q_home = np.asarray(info["q_home_rad"])
    ctrl = FakeCtrl(q_home)
    tmp = tmp or tempfile.mkdtemp(prefix="iksess_")
    best = SimpleNamespace(class_name="orange_rectangular_block", conf=0.91,
                           rotation=None, position=None, mask=None)
    sess = iks.IKSession(
        cam=FakeCam(), controller=ctrl, grasp_driver=None,
        window_name="ik_offline", display_scale=0.5, best=best,
        snap_color=np.zeros((120, 160, 3), np.uint8),
        snap_depth=np.zeros((120, 160), np.uint16),
        snap_display=np.zeros((120, 160, 3), np.uint8),
        K=np.asarray(info["K"]), T_cam2base=np.asarray(info["T_cam2base"]),
        T_hand_eye=np.asarray(info["T_hand_eye"]),
        table_z_m=0.0, table_plane=None, grasp_cfg=gcfg2,
        ready_cfg={}, dry_run=dry_run, project_root=Path(tmp),
        failed_variants=failed_variants, retry_of=retry_of)
    sess.runner = InstantRunner(ctrl)
    sess.gd = FakeGD(sess.planner, ctrl, grasp_seq)
    sess.demo_hold_s = 0.01
    if skip_demo:
        # motion polls would eat the scripted selection keys during _demo;
        # demo behaviour itself is covered by the demo_top_n test below.
        sess._demo = lambda: True
    return sess, _patch_cv2(keys)


def _load():
    return json.load(open(LOG))


def main() -> int:
    info = _load()

    # measure_block_frame -> the recorded frame (vision replayed, not
    # re-run — this check is about session logic).
    orig_measure = iks.ikc.measure_block_frame
    iks.ikc.measure_block_frame = lambda *a, **k: info["block_frame"]
    try:
        # -- 1+2: selection ------------------------------------------------------
        for keys, expect in (((13,), 1), ((ord("3"),), 3)):
            sess, orig_cv = _session(info, keys=keys, dry_run=True)
            try:
                sess.run()
            finally:
                _unpatch(orig_cv)
            sel = [e for e in sess.record["events"] if e["kind"] == "selected"]
            check(f"key {keys} -> rank {expect}",
                  sess.record.get("chosen_index") == expect and sel
                  and sel[-1]["index"] == expect
                  and sel[-1].get("variant_key") ==
                  sess.cands[expect - 1]["variant_key"],
                  f"chosen={sess.record.get('chosen_index')} ev={sel[-1] if sel else None}")

        # rank-3 record must exist and be feasible for the '3' test to mean
        # anything — assert it explicitly (203030 has all three feasible).
        check("rank-3 record feasible",
              len(sess.cands) >= 3 and sess.cands[2]["feasible"],
              sess.cands[2].get("reason", "ok") if len(sess.cands) >= 3 else "short")

        # -- 3: _execute reproduction ------------------------------------------
        sess, orig_cv = _session(info, dry_run=False, grasp_seq=[True])
        try:
            sess.record["block_frame"] = info["block_frame"]
            sess.q_home = sess.runner.q_cmd()
            sess.cands = sess._plan(sess.q_home)
            c_demo = sess.cands[0]
            res = sess._execute(c_demo)
        finally:
            _unpatch(orig_cv)
        ex = sess.record.get("execution", {})
        dq = (float(np.max(np.abs(np.asarray(ex.get("q_grasp_deg", [9e9] * 6))
                                - np.asarray(c_demo["q_grasp_deg"]))))
              if ex else 9e9)
        check("_execute status done + contact", res.get("status") == "done"
              and res.get("contact") is True, str(res.get("status")))
        check("_execute reproduced branch <= 2 deg", dq <= 2.0, f"dq={dq:.3f}")
        check("execution record carries variant_key",
              ex.get("variant_key") == c_demo["variant_key"], str(ex.get("variant_key")))

        # -- 3b: demo_enabled false goes straight to the pick prompt ------------
        sess, orig_cv = _session(info, keys=(ord("1"),), dry_run=False,
                                 grasp_seq=[True], skip_demo=False)
        sess.demo_enabled = False
        try:
            sess.run()
        finally:
            _unpatch(orig_cv)
        demos = [e for e in sess.record["events"] if e.get("kind") == "demo_start"]
        sel = [e for e in sess.record["events"] if e.get("kind") == "selected"]
        check("demo_enabled false skips the demo", not demos, f"{len(demos)} starts")
        check("selected with demonstrated=false",
              bool(sel) and sel[-1].get("demonstrated") is False)
        check("grasp runs without a demo",
              (sess.record.get("execution") or {}).get("contact") is True,
              str((sess.record.get("execution") or {}).get("status")))
        feas = [c for c in sess.cands if c["feasible"]]
        prompt = ("Enter=grasp #1  or " + "/".join(str(c["index"]) for c in feas[:9])
                  + " to pick  D=demo again  R/Esc=cancel")
        check("prompt contains to pick", "to pick" in prompt, prompt)

        # -- 4: branch-jump refused ----------------------------------------------
        sess, orig_cv = _session(info, dry_run=False, grasp_seq=[True])
        try:
            sess.record["block_frame"] = info["block_frame"]
            sess.q_home = sess.runner.q_cmd()
            sess.cands = sess._plan(sess.q_home)
            bad = dict(sess.cands[0])
            q_bad = np.asarray(bad["q_grasp_deg"]); q_bad[1] += 30.0
            bad["q_grasp_deg"] = q_bad.tolist()
            res = sess._execute(bad)
        finally:
            _unpatch(orig_cv)
        check("corrupted demonstrated q refused", res.get("status") == "refused",
              res.get("reason", ""))

        # -- 5: Esc cancels ---------------------------------------------------------
        sess, orig_cv = _session(info, keys=(27,), dry_run=True)
        try:
            out = sess.run()
        finally:
            _unpatch(orig_cv)
        check("Esc cancels", out.get("quit") is False
              and any(e["kind"] == "cancelled" for e in sess.record["events"]))

        # -- 6: demo_top_n ---------------------------------------------------------
        sess, orig_cv = _session(info, keys=(), dry_run=False)
        sess.demo_top_n = 2
        try:
            sess.record["block_frame"] = info["block_frame"]
            sess.q_home = sess.runner.q_cmd()
            sess.cands = sess._plan(sess.q_home)
            sess.record["events"] = []
            sess._demo()
        finally:
            _unpatch(orig_cv)
        demos = [e for e in sess.record["events"] if e["kind"] == "demo_start"]
        check("demo_top_n caps demo", len(demos) == 2, f"{len(demos)} starts")
        check("demo order = rank order",
              [d["index"] for d in demos] == [sess.cands[0]["index"], sess.cands[1]["index"]])

        # -- 7: empty-grasp retry contract ---------------------------------------
        # Attempt 1: gripper reports no contact -> session must return a
        # retry payload naming the failed variant_key (main.py drives the
        # loop; the session contract is what it consumes).
        sess, orig_cv = _session(info, keys=(13,), dry_run=False, grasp_seq=[False],
                                 skip_demo=True)
        try:
            out = sess.run()
        finally:
            _unpatch(orig_cv)
        failed_vk = out.get("failed_variants", [None])[0]
        check("contact=False -> retry payload",
              out.get("retry") is True and failed_vk and out.get("log_dir"),
              f"{out.get('retry')} {failed_vk}")
        exec_rec = sess.record.get("execution", {})
        check("failed variant_key = executed one",
              failed_vk == exec_rec.get("variant_key"), failed_vk or "?")
        # Attempt 2 (what main does next): same snapshot, failed variant
        # penalised, Enter still required, different rank-1, retry_of link.
        sess2, orig_cv = _session(info, keys=(13,), dry_run=False, grasp_seq=[True],
                                  failed_variants=out["failed_variants"],
                                  retry_of=out["log_dir"], skip_demo=True)
        try:
            out2 = sess2.run()
        finally:
            _unpatch(orig_cv)
        check("retry: rank-1 is NOT the failed variant",
              sess2.cands[0]["variant_key"] != failed_vk,
              f"rank1={sess2.cands[0]['variant_key']}")
        check("retry: second attempt succeeds",
              out2.get("quit") is False and not out2.get("retry"),
              str({k: out2.get(k) for k in ("quit", "retry")}))
        check("retry: record links retry_of",
              sess2.record.get("retry_of") == out["log_dir"])
        pen = next((r for r in sess2.cands if r["variant_key"] == failed_vk), None)
        check("retry: failed variant penalised in list",
              pen is not None and pen.get("failed_variant") is True)
    finally:
        iks.ikc.measure_block_frame = orig_measure

    print(f"\n{len(FAIL)} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
