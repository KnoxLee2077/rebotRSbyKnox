"""Verify source bytes against the recorded snapshot manifest; see manifest_basis per repo."""

import hashlib
import json
import os
from pathlib import Path
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "provenance/upstream-lock.json").read_text(encoding="utf-8-sig"))
    failed = False
    for repo in lock["repos"]:
        repo_root = root / repo["path"]
        errors = []
        for entry in repo["files"]:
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
            print(f"OK {repo['name']}: {len(repo['files'])} files, commit {repo['commit']}")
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
