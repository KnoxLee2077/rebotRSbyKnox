"""Verify source bytes against the recorded snapshot manifest; see manifest_basis per repo."""

import hashlib
import json
import os
from pathlib import Path
import sys

# Registered local adaptations: files inside an upstream snapshot that are
# deliberately patched for THIS rig. They are reported as "local-mod" instead
# of failing the byte check — everything else in that repo (and every other
# snapshot) still has to match the locked sha byte-for-byte. Add an entry ONLY
# with a comment tying the diff to real hardware behaviour.
ALLOWED_LOCAL_MODS = {
    "reBot-DevArm-Grasp": {
        # Gemini 305 cannot hardware-align at 1280x720 -> OBAlignMode.SW_MODE
        "drivers/camera/orbbec_gemini2.py",
        # repo_root, ready_pose with -90 deg J1, prompt classes, table height
        "config/default.yaml",
        # sibling reBotArm_control_py path injection for this repo layout
        "scripts/collect_handeye_eih.py",
        # tabletop Z protection fix + 0.5x preview window scaling
        "scripts/main.py",
    },
}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "provenance/upstream-lock.json").read_text(encoding="utf-8-sig"))
    failed = False
    for repo in lock["repos"]:
        repo_root = root / repo["path"]
        errors = []
        mods = ALLOWED_LOCAL_MODS.get(repo["name"], set())
        local_mods = []
        for entry in repo["files"]:
            if entry["path"] in mods:
                local_mods.append(entry["path"])
                continue
            path = repo_root / entry["path"]
            if not path.is_file() and not (entry.get("mode") == "120000" and path.is_symlink()):
                errors.append(f"missing: {entry['path']}")
                continue
            data = os.readlink(path).encode("utf-8") if entry.get("mode") == "120000" and path.is_symlink() else path.read_bytes()
            blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
            if len(data) != entry["size"] or hashlib.sha1(blob).hexdigest() != entry["sha"]:
                errors.append(f"modified: {entry['path']}")
            if entry.get("lfs") and hashlib.sha256(data).hexdigest() != entry["lfs"]["oid_sha256"]:
                errors.append(f"LFS object mismatch: {entry['path']}")
            if data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                errors.append(f"unresolved LFS pointer: {entry['path']}")
        if errors:
            failed = True
            print(f"FAIL {repo['name']}:\n  " + "\n  ".join(errors), file=sys.stderr)
        else:
            extra = (f" (+{len(local_mods)} registered local-mods: "
                     + ", ".join(local_mods) + ")") if local_mods else ""
            print(f"OK {repo['name']}: {len(repo['files'])} files, commit {repo['commit']}{extra}")
    local_lock = root / "provenance/local-reuse-20261019.json"
    if local_lock.is_file():
        local = json.loads(local_lock.read_text(encoding="utf-8"))
        errors = []
        for entry in local["files"]:
            path = root / local["path"] / entry["path"]
            if not path.is_file():
                errors.append(f"missing: {entry['path']}")
                continue
            data = path.read_bytes()
            if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                errors.append(f"modified: {entry['path']}")
        if errors:
            failed = True
            print("FAIL local RGB-D reuse: " + "; ".join(errors), file=sys.stderr)
        else:
            print(f"OK local RGB-D reuse: {len(local['files'])} files")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
