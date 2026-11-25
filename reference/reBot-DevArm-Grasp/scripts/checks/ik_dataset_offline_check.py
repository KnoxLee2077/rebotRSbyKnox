#!/usr/bin/env python3
"""Offline check: attempt-record schema + dataset export (Task 8).

1.  Export all existing Log/ik sessions: row count == total stored
    candidates; every pre-schema row has schema=null (fields nulled).
2.  Drive a REAL IKSession over the fake-camera/controller harness
    (imported from ik_session_rank_offline_check) so an actual
    "ik_attempt/v1" info.json is produced, then export again:
    - the new rows carry schema='ik_attempt/v1';
    - the chosen row has candidate.variant_key + score_terms + an
      outcome with contact=True.
3.  chosen flag is set exactly on the selected index for both schemas.

Run inside the `rebot` conda env, from the repo root:
    python scripts/checks/ik_dataset_offline_check.py
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402

CFG = load_config(os.path.join(ROOT, "config", "default.yaml"))
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

_spec = importlib.util.spec_from_file_location(
    "rank_check", os.path.join(ROOT, "scripts", "checks", "ik_session_rank_offline_check.py"))
rank_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rank_check)          # fakes + _session()
iks = rank_check.iks

import ik_dataset_export as dx  # noqa: E402

FAIL = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def main() -> int:
    # -- 1: legacy export --------------------------------------------------------
    log_root = os.path.join(ROOT, "Log", "ik")
    info_paths = sorted(glob.glob(os.path.join(log_root, "*", "info.json")))
    infos = [json.load(open(p)) for p in info_paths]
    n_cand = sum(len(i.get("candidates", [])) for i in infos)
    rows = dx.export_rows(log_root)
    check("legacy rows == stored candidates", len(rows) == n_cand,
          f"{len(rows)} vs {n_cand}")
    # sessions recorded before the v1 schema must export schema=null; newer
    # logs (e.g. Log/ik/20261112-102100, schema=ik_attempt/v1) export theirs.
    legacy_dirs = {os.path.basename(os.path.dirname(p)) for p, i in zip(info_paths, infos)
                   if not i.get("schema")}
    check("legacy rows have schema=null",
          all(r["schema"] is None for r in rows if r["session"] in legacy_dirs))
    check("v1 rows carry schema='ik_attempt/v1'",
          all(r["schema"] == "ik_attempt/v1" for r in rows if r["session"] not in legacy_dirs))
    check("legacy chosen flag set exactly once per executed session",
          all(sum(1 for r in rows if r["session"] == s and r["chosen"]) == 1
              for s in {os.path.basename(os.path.dirname(p))
                        for p in glob.glob(os.path.join(log_root, "*", "info.json"))
                        if json.load(open(p)).get("chosen_index")}))
    any_outcome = sum(1 for r in rows if r["chosen"] and r["outcome"])
    check("legacy outcome reconstructed from events", any_outcome >= 4,
          f"{any_outcome} chosen rows with outcome")

    # -- 2: real session -> v1 schema ---------------------------------------------
    info = json.load(open(rank_check.LOG))
    orig = iks.ikc.measure_block_frame
    iks.ikc.measure_block_frame = lambda *a, **k: info["block_frame"]
    tmp = tempfile.mkdtemp(prefix="ik_dataset_")
    try:
        sess, orig_cv = rank_check._session(
            info, keys=(13,), dry_run=False, grasp_seq=[True],
            skip_demo=True, tmp=tmp)
        try:
            out = sess.run()
        finally:
            rank_check._unpatch(orig_cv)
    finally:
        iks.ikc.measure_block_frame = orig
    new_root = sess.out_dir.parent            # tmp/Log/ik
    new_rows = dx.export_rows(str(new_root))
    check("v1 session produced a log", bool(new_rows),
          str(sess.out_dir))
    check("v1 rows carry schema='ik_attempt/v1'",
          all(r["schema"] == "ik_attempt/v1" for r in new_rows))
    sel = [r for r in new_rows if r["chosen"]]
    check("v1: exactly one chosen row", len(sel) == 1)
    r0 = sel[0] if sel else {"candidate": {}, "outcome": None}
    check("v1: chosen row has variant_key + score_terms",
          bool(r0["candidate"].get("variant_key"))
          and r0["candidate"].get("score_terms") is not None)
    oc = r0["outcome"] or {}
    check("v1: outcome contact=True + status",
          oc.get("contact") is True and oc.get("status") == "done",
          str({k: oc.get(k) for k in ("status", "contact")}))
    check("v1: tracking_at_grasp exported",
          oc.get("tracking_err_mm") is not None, str(oc.get("tracking_err_mm")))

    print("\n" + dx.summary(rows + new_rows))
    print(f"\n{len(FAIL)} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
