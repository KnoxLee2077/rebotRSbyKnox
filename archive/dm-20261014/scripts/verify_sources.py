"""Verify vendored source bytes against GitHub's pinned Git blob hashes."""

import hashlib
import json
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
            if not path.is_file():
                errors.append(f"missing: {entry['path']}")
                continue
            data = path.read_bytes()
            blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
            if len(data) != entry["size"] or hashlib.sha1(blob).hexdigest() != entry["sha"]:
                errors.append(f"modified: {entry['path']}")
            if data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                errors.append(f"unresolved LFS pointer: {entry['path']}")
        if errors:
            failed = True
            print(f"FAIL {repo['name']}:\n  " + "\n  ".join(errors), file=sys.stderr)
        else:
            print(f"OK {repo['name']}: {len(repo['files'])} files, commit {repo['commit']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
