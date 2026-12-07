#!/usr/bin/env python3
"""Initialize hot/cold clean VLA workspace and safe legacy Log archiver (20261207-02 T1).

Pure stdlib (L5 tool).
- Hot workspace (native ext4): /home/knox/vla_workspace/{episodes_hot,lerobot_v3/{train,val_in_dist,val_holdout},checkpoints,eval_logs,plans}
- Cold archive & read-only caches (ntfs3): /mnt/rebot/vla_archive/{bundles,legacy_logs}, /mnt/rebot/vla_cache/{hf,torch}
- Fails closed if hot workspace is not ext4 (unless --allow-non-ext4) or free space < min_free_gb (default 8.0 GB).
- Legacy Log archiving is strictly opt-in (--archive-legacy-devarm-log) and aborts cleanly on any OSError
  (e.g. NTFS MFT EINVAL) without deleting the source directory.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOT_ROOT = Path("/home/knox/vla_workspace")
DEFAULT_ARCHIVE_ROOT = Path("/mnt/rebot/vla_archive")
DEFAULT_CACHE_ROOT = Path("/mnt/rebot/vla_cache")
DEFAULT_LEGACY_LOG_DIR = REPO_ROOT / "reference" / "reBot-DevArm-Grasp" / "Log"
DEFAULT_MIN_FREE_GB = 8.0

HOT_SUBDIRS = (
    "episodes_hot",
    "lerobot_v3/train",
    "lerobot_v3/val_in_dist",
    "lerobot_v3/val_holdout",
    "checkpoints",
    "eval_logs",
    "plans",
)
ARCHIVE_SUBDIRS = ("bundles", "legacy_logs")
CACHE_SUBDIRS = ("hf", "torch")


def _existing_ancestor(path: Path) -> Path:
    cur = path.expanduser()
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur.resolve()


def _unescape_mount_field(text: str) -> str:
    return (
        text.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def detect_mount_fstype(path: Path | str, *, proc_mounts_path: Path = Path("/proc/mounts")) -> dict[str, str]:
    """Return longest-prefix matching mountpoint and fstype from /proc/mounts."""
    target = _existing_ancestor(Path(path))
    target_str = str(target)
    best_mp = ""
    best_fs = ""
    if not proc_mounts_path.is_file():
        return {"mountpoint": "/", "fstype": "unknown"}
    for line in proc_mounts_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mp = _unescape_mount_field(parts[1])
        fs = parts[2]
        if target_str == mp or (mp == "/" and target_str.startswith("/")) or target_str.startswith(mp.rstrip("/") + "/"):
            if len(mp) >= len(best_mp):
                best_mp = mp
                best_fs = fs
    return {"mountpoint": best_mp or "/", "fstype": best_fs or "unknown"}


def free_space_gb(path: Path | str) -> float:
    probe = _existing_ancestor(Path(path))
    return float(shutil.disk_usage(str(probe)).free) / (1024.0 ** 3)


def validate_hot_workspace(
    hot_root: Path | str,
    *,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    allow_non_ext4: bool = False,
    proc_mounts_path: Path = Path("/proc/mounts"),
) -> dict[str, Any]:
    """Fail-closed validation of hot workspace filesystem type and free space."""
    hot_p = Path(hot_root).expanduser()
    if float(min_free_gb) <= 0.0:
        raise ValueError(f"min_free_gb must be positive, got {min_free_gb!r}")
    mount_info = detect_mount_fstype(hot_p, proc_mounts_path=proc_mounts_path)
    fstype = mount_info["fstype"]
    if not allow_non_ext4 and fstype != "ext4":
        raise RuntimeError(
            f"hot workspace {hot_p} must reside on native ext4 (found {fstype!r} at {mount_info['mountpoint']}); "
            "use --allow-non-ext4 only for offline tests"
        )
    free_gb = free_space_gb(hot_p)
    if free_gb < float(min_free_gb):
        raise RuntimeError(
            f"insufficient free space at hot workspace {hot_p}: {free_gb:.2f} GB < required {float(min_free_gb):.2f} GB"
        )
    return {
        "hot_root": str(hot_p),
        "mountpoint": mount_info["mountpoint"],
        "fstype": fstype,
        "free_gb": round(free_gb, 3),
        "min_free_gb": float(min_free_gb),
    }


def inspect_legacy_log_dir(log_dir: Path | str) -> dict[str, Any]:
    """Safely measure DevArm Log/ usage without failing on NTFS MFT bad entries."""
    p = Path(log_dir).expanduser()
    if not p.exists():
        return {"exists": False, "path": str(p), "files": 0, "total_bytes": 0, "stat_errors": []}
    files = 0
    total_bytes = 0
    errors: list[str] = []

    def _on_err(exc: OSError) -> None:
        errors.append(f"{getattr(exc, 'filename', str(p))}: {exc}")

    for dirpath, _dirnames, filenames in os.walk(str(p), topdown=True, onerror=_on_err, followlinks=False):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            try:
                st = os.lstat(fp)
                files += 1
                total_bytes += int(st.st_size)
            except OSError as exc:
                errors.append(f"{fp}: {exc}")
    return {
        "exists": True,
        "path": str(p),
        "files": files,
        "total_bytes": total_bytes,
        "total_gb": round(float(total_bytes) / (1024.0 ** 3), 4),
        "stat_errors": errors,
    }


def archive_legacy_devarm_log(
    log_dir: Path | str,
    archive_logs_dir: Path | str,
    *,
    read_probe_fn: Optional[Callable[[Path], None]] = None,
) -> dict[str, Any]:
    """Archive DevArm Log/ to a single sequential .tar safely.

    Aborts immediately and deletes the temporary .tar.tmp on ANY OSError, leaving
    ``log_dir`` untouched. Only verifies and deletes ``log_dir`` after a full
    member-by-member read-back verification passes.
    """
    src = Path(log_dir).expanduser()
    dst_dir = Path(archive_logs_dir).expanduser()
    if not src.exists():
        return {"archived": False, "reason": "legacy_log_missing", "src": str(src)}

    print(
        "[init-vla] 提醒：打包归档 /mnt/rebot 上旧 DevArm Log 前，务必先在 Windows 下对该盘执行一次 chkdsk 完成坏块修复。",
        file=sys.stderr,
        flush=True,
    )
    dst_dir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d")
    final_tar = dst_dir / f"devarm_log_{stamp}.tar"
    if final_tar.exists():
        final_tar = dst_dir / f"devarm_log_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.tar"
    tmp_tar = dst_dir / (final_tar.name + ".tmp")
    if tmp_tar.exists():
        tmp_tar.unlink()

    files_written = 0
    bytes_written = 0

    def _raise_walk_err(exc: OSError) -> None:
        raise exc

    try:
        with tarfile.open(str(tmp_tar), "w") as tf:
            for dirpath, dirnames, filenames in os.walk(
                str(src), topdown=True, onerror=_raise_walk_err, followlinks=False
            ):
                cur = Path(dirpath)
                rel_dir = cur.relative_to(src)
                arc_dir = "Log" if str(rel_dir) == "." else f"Log/{rel_dir.as_posix()}"
                tf.add(str(cur), arcname=arc_dir, recursive=False)
                for dname in sorted(dirnames):
                    # Probe directory lstat early so MFT EINVAL entries abort immediately.
                    os.lstat(os.path.join(dirpath, dname))
                for fname in sorted(filenames):
                    fp = cur / fname
                    if read_probe_fn is not None:
                        read_probe_fn(fp)
                    st = os.lstat(str(fp))
                    if os.path.isfile(str(fp)) and not os.path.islink(str(fp)):
                        # Explicitly test opening & reading bytes before/during tar add.
                        with open(fp, "rb") as probe_f:
                            while probe_f.read(1024 * 1024):
                                pass
                    arc_file = f"{arc_dir}/{fname}"
                    tf.add(str(fp), arcname=arc_file, recursive=False)
                    files_written += 1
                    bytes_written += int(st.st_size)

        # Verify written tar member-by-member before committing or deleting source.
        verified_members = 0
        with tarfile.open(str(tmp_tar), "r") as tf_check:
            for member in tf_check.getmembers():
                if member.isfile():
                    ef = tf_check.extractfile(member)
                    if ef is None:
                        raise OSError(f"tar verification could not open member {member.name}")
                    with ef:
                        while ef.read(1024 * 1024):
                            pass
                verified_members += 1

        os.replace(str(tmp_tar), str(final_tar))
        shutil.rmtree(str(src))
        return {
            "archived": True,
            "src": str(src),
            "tar_path": str(final_tar),
            "files_written": files_written,
            "bytes_written": bytes_written,
            "verified_members": verified_members,
        }
    except OSError as exc:
        if tmp_tar.exists():
            try:
                tmp_tar.unlink()
            except OSError:
                pass
        raise RuntimeError(
            f"aborted legacy Log archive on OSError (source preserved intact; run Windows chkdsk on /mnt/rebot first): {exc}"
        ) from exc
    except Exception:
        if tmp_tar.exists():
            try:
                tmp_tar.unlink()
            except OSError:
                pass
        raise


def init_workspace(
    *,
    hot_root: Path | str = DEFAULT_HOT_ROOT,
    archive_root: Path | str = DEFAULT_ARCHIVE_ROOT,
    cache_root: Path | str = DEFAULT_CACHE_ROOT,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    allow_non_ext4: bool = False,
    archive_legacy_log: bool = False,
    legacy_log_dir: Path | str = DEFAULT_LEGACY_LOG_DIR,
    proc_mounts_path: Path = Path("/proc/mounts"),
    read_probe_fn: Optional[Callable[[Path], None]] = None,
) -> dict[str, Any]:
    hot_info = validate_hot_workspace(
        hot_root,
        min_free_gb=min_free_gb,
        allow_non_ext4=allow_non_ext4,
        proc_mounts_path=proc_mounts_path,
    )
    hot_p = Path(hot_root).expanduser()
    arch_p = Path(archive_root).expanduser()
    cache_p = Path(cache_root).expanduser()

    created: list[str] = []
    for base, subs in ((hot_p, HOT_SUBDIRS), (arch_p, ARCHIVE_SUBDIRS), (cache_p, CACHE_SUBDIRS)):
        for sub in subs:
            d = base / sub
            if not d.exists():
                created.append(str(d))
            d.mkdir(parents=True, exist_ok=True)

    legacy_stats = inspect_legacy_log_dir(legacy_log_dir)
    archive_result: Optional[dict[str, Any]] = None
    if archive_legacy_log:
        archive_result = archive_legacy_devarm_log(
            legacy_log_dir,
            arch_p / "legacy_logs",
            read_probe_fn=read_probe_fn,
        )

    return {
        "ok": True,
        "hot_workspace": hot_info,
        "archive_root": str(arch_p),
        "cache_root": str(cache_p),
        "created_dirs_count": len(created),
        "legacy_log_stats": legacy_stats,
        "archive_result": archive_result,
    }


def _selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="init_vla_ws_st_") as td:
        root = Path(td)
        hot = root / "hot_ws"
        arch = root / "archive"
        cache = root / "cache"
        log_ok = root / "Log_ok"
        (log_ok / "trace").mkdir(parents=True)
        (log_ok / "trace" / "sample.txt").write_text("hello-vla\n", encoding="utf-8")

        # 1. Positive init + layout verification
        rep = init_workspace(
            hot_root=hot,
            archive_root=arch,
            cache_root=cache,
            min_free_gb=0.01,
            allow_non_ext4=True,
            archive_legacy_log=False,
            legacy_log_dir=log_ok,
        )
        assert rep["ok"]
        for sub in HOT_SUBDIRS:
            assert (hot / sub).is_dir(), f"missing hot subdir {sub}"
        for sub in ARCHIVE_SUBDIRS:
            assert (arch / sub).is_dir(), f"missing archive subdir {sub}"
        for sub in CACHE_SUBDIRS:
            assert (cache / sub).is_dir(), f"missing cache subdir {sub}"

        # 2. Fail-closed on insufficient space
        try:
            validate_hot_workspace(hot, min_free_gb=1e9, allow_non_ext4=True)
            raise AssertionError("min_free_gb=1e9 must fail-closed")
        except RuntimeError:
            pass

        # 3. Fail-closed on non-ext4 using synthetic /proc/mounts
        fake_mounts = root / "mounts"
        fake_mounts.write_text(f"/dev/loop0 {root.resolve()} ntfs3 rw 0 0\n", encoding="utf-8")
        try:
            validate_hot_workspace(hot, min_free_gb=0.01, allow_non_ext4=False, proc_mounts_path=fake_mounts)
            raise AssertionError("ntfs3 hot workspace must fail-closed without allow_non_ext4")
        except RuntimeError:
            pass

        # 4. Positive archive on clean synthetic Log dir
        rep_arch = init_workspace(
            hot_root=hot,
            archive_root=arch,
            cache_root=cache,
            min_free_gb=0.01,
            allow_non_ext4=True,
            archive_legacy_log=True,
            legacy_log_dir=log_ok,
        )
        assert rep_arch["archive_result"]["archived"] is True
        assert Path(rep_arch["archive_result"]["tar_path"]).is_file()
        assert not log_ok.exists()

        # 5. Negative archive: OSError mid-read aborts, removes .tar.tmp, preserves original dir!
        log_bad = root / "Log_bad"
        (log_bad / "handeye").mkdir(parents=True)
        (log_bad / "good.txt").write_text("ok", encoding="utf-8")
        (log_bad / "handeye" / "corrupt.bin").write_bytes(b"123")

        def _inject_einval(fp: Path) -> None:
            if fp.name == "corrupt.bin":
                raise OSError(22, "Invalid argument", str(fp))

        try:
            archive_legacy_devarm_log(log_bad, arch / "legacy_logs", read_probe_fn=_inject_einval)
            raise AssertionError("OSError during archive must abort")
        except RuntimeError:
            pass
        assert (log_bad / "good.txt").is_file() and (log_bad / "handeye" / "corrupt.bin").is_file()
        assert not list((arch / "legacy_logs").glob("*.tmp"))

    print("INIT_VLA_WORKSPACE_SELFTEST_OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hot-root", default=str(DEFAULT_HOT_ROOT))
    p.add_argument("--archive-root", default=str(DEFAULT_ARCHIVE_ROOT))
    p.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    p.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    p.add_argument("--allow-non-ext4", action="store_true")
    p.add_argument("--archive-legacy-devarm-log", action="store_true")
    p.add_argument("--legacy-log-dir", default=str(DEFAULT_LEGACY_LOG_DIR))
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return _selftest()
    try:
        rep = init_workspace(
            hot_root=args.hot_root,
            archive_root=args.archive_root,
            cache_root=args.cache_root,
            min_free_gb=float(args.min_free_gb),
            allow_non_ext4=bool(args.allow_non_ext4),
            archive_legacy_log=bool(args.archive_legacy_devarm_log),
            legacy_log_dir=args.legacy_log_dir,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"FATAL: init_vla_workspace failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
