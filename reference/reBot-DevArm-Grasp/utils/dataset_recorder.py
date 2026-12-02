"""Asynchronous immutable grasp-episode recorder (20261201-04 Phase 1).

L2 data-instrumentation module: standard library + NumPy + cv2 only.  The
motion thread performs only array copies and a bounded ``put_nowait``; PNG/NPZ
encoding, quality metrics, trace/servo copying and JSON writing all happen on
one daemon writer thread.  Runtime failures disable the recorder in place and
must never propagate into the grasp/control chain.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import queue
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np


STATIC_KEYFRAME_TAGS = frozenset(("ready", "pre_close", "post_lift", "global_ready", "global_post"))
FAILURE_CODES = frozenset((
    "empty_grasp", "no_candidate", "wrap_reject", "target_lost", "slip",
    "ik_or_plan_fail", "gripper_open_failed", "unknown",
))
ABORT_REASONS = frozenset(("estop", "esc", "ctrl_c", "operator_abort"))


@dataclasses.dataclass(frozen=True)
class DatasetLogConfig:
    enabled: bool = False
    root_dir: str = "../../../datasets/grasp_episodes"
    queue_maxsize: int = 16
    flush_timeout_s: float = 3.0
    min_free_gb: float = 5.0
    require_mount_root: Optional[str] = "/mnt/rebot"
    save_global_cam: bool = True
    upgrade_on_failure: bool = True
    save_trace: bool = True


def _strict_bool(raw: dict[str, Any], key: str, default: bool) -> bool:
    val = raw.get(key, default)
    if not isinstance(val, bool):
        raise ValueError(f"dataset_log.{key} must be bool, got {val!r}")
    return val


def _finite_float(raw: dict[str, Any], key: str, default: float) -> float:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"dataset_log.{key} must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"dataset_log.{key} must be finite, got {val!r}")
    return out


def parse_dataset_log_config(
    raw: Optional[dict[str, Any]],
    *,
    cli_enabled: bool = False,
    cli_dir: Optional[str] = None,
) -> DatasetLogConfig:
    """Validate ``dataset_log`` YAML + CLI overrides fail-closed.

    Unknown keys are ignored for forward compatibility; every known scalar is
    type/range checked. ``root_dir`` stays textual here and is resolved against
    ``project_root`` by ``DatasetRecorder`` (never against the process cwd).
    """
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"dataset_log must be a mapping, got {type(raw).__name__}")
    if not isinstance(cli_enabled, bool):
        raise ValueError(f"cli_enabled must be bool, got {cli_enabled!r}")

    enabled = _strict_bool(raw, "enabled", False) or cli_enabled
    root_dir = cli_dir if cli_dir is not None else raw.get("root_dir", DatasetLogConfig.root_dir)
    if not isinstance(root_dir, str) or not root_dir.strip():
        raise ValueError(f"dataset_log.root_dir must be a non-empty string, got {root_dir!r}")
    root_dir = root_dir.strip()

    qmax = raw.get("queue_maxsize", DatasetLogConfig.queue_maxsize)
    if isinstance(qmax, bool) or not isinstance(qmax, int):
        raise ValueError(f"dataset_log.queue_maxsize must be int, got {qmax!r}")
    if not 2 <= qmax <= 128:
        raise ValueError(f"dataset_log.queue_maxsize must be in [2, 128], got {qmax!r}")

    flush_timeout_s = _finite_float(raw, "flush_timeout_s", DatasetLogConfig.flush_timeout_s)
    if not 0.0 < flush_timeout_s <= 15.0:
        raise ValueError(f"dataset_log.flush_timeout_s must be in (0, 15], got {flush_timeout_s!r}")
    min_free_gb = _finite_float(raw, "min_free_gb", DatasetLogConfig.min_free_gb)
    if min_free_gb < 0.5:
        raise ValueError(f"dataset_log.min_free_gb must be >= 0.5, got {min_free_gb!r}")

    require_mount_root = raw.get("require_mount_root", DatasetLogConfig.require_mount_root)
    if require_mount_root is not None and (
        not isinstance(require_mount_root, str) or not require_mount_root.strip()
    ):
        raise ValueError(
            f"dataset_log.require_mount_root must be null or a non-empty string, got {require_mount_root!r}"
        )
    if isinstance(require_mount_root, str):
        require_mount_root = require_mount_root.strip()

    return DatasetLogConfig(
        enabled=enabled,
        root_dir=root_dir,
        queue_maxsize=int(qmax),
        flush_timeout_s=flush_timeout_s,
        min_free_gb=min_free_gb,
        require_mount_root=require_mount_root,
        save_global_cam=_strict_bool(raw, "save_global_cam", DatasetLogConfig.save_global_cam),
        upgrade_on_failure=_strict_bool(raw, "upgrade_on_failure", DatasetLogConfig.upgrade_on_failure),
        save_trace=_strict_bool(raw, "save_trace", DatasetLogConfig.save_trace),
    )


def _json_safe(obj: Any) -> Any:
    """Convert NumPy/path/common containers to deterministic JSON-safe data."""
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if dataclasses.is_dataclass(obj):
        return _json_safe(dataclasses.asdict(obj))
    return repr(obj)


def _sha256_file(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _rel_or_abs(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:
        return str(path)


def _find_git_root(project_root: Path) -> Optional[Path]:
    try:
        cur = Path(project_root).resolve()
        for p in (cur, *cur.parents):
            if (p / ".git").exists():
                return p
    except Exception:
        pass
    return None


def _git_executable() -> Optional[str]:
    preferred = Path("/home/knox/miniforge3/bin/git")
    if preferred.is_file():
        return str(preferred)
    return shutil.which("git")


def _git_state(project_root: Path) -> tuple[Optional[str], Optional[bool]]:
    repo = _find_git_root(project_root)
    git = _git_executable()
    if repo is None or git is None:
        return None, None

    def _run(args: list[str]) -> Optional[str]:
        try:
            cp = subprocess.run(
                [git, "-C", str(repo), "-c", f"safe.directory={repo}", *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
                check=False,
            )
        except Exception:
            return None
        if cp.returncode != 0:
            return None
        return cp.stdout.strip()

    commit = _run(["rev-parse", "HEAD"])
    status = _run(["status", "--porcelain"])
    dirty = (len(status) > 0) if status is not None else None
    return commit, dirty


def compute_calib_fingerprints(
    project_root: Path,
    cfg: dict[str, Any],
    cache: Optional[dict] = None,
) -> dict[str, Any]:
    """Fingerprint wrist/global calibration and config, refreshing each episode.

    File hashes are cached by ``(path, mtime_ns, size)`` so an unchanged file is
    inexpensive, while a B-key bridge rewrite is picked up by the next episode.
    Missing files are represented as ``null`` rather than an error.
    """
    root = Path(project_root)
    cache = cache if cache is not None else {}

    def _fp(path: Path) -> Optional[dict[str, Any]]:
        try:
            st = path.stat()
        except Exception:
            return None
        key = str(path)
        ent = cache.get(key)
        if ent and ent.get("mtime_ns") == st.st_mtime_ns and ent.get("size") == st.st_size:
            sha = ent.get("sha256")
        else:
            sha = _sha256_file(path)
            cache[key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "sha256": sha}
        return {
            "path": _rel_or_abs(path, root),
            "sha256_12": (sha[:12] if sha else None),
            "mtime_ns": int(st.st_mtime_ns),
            "size": int(st.st_size),
        }

    cam_type = str(((cfg.get("camera") or {}).get("type") or "")).lower()
    hand_eye = None
    if cam_type:
        hand_eye = _fp(root / "config" / "calibration" / cam_type / "hand_eye.npz")
    gcam_cfg = cfg.get("global_camera") or {}
    calib_name = str(gcam_cfg.get("calib_name", "insta360") or "insta360")
    bridge = _fp(root / "config" / "calibration" / calib_name / "bridge_extrinsics.npz")

    calib = cfg.get("calibration") or {}
    commit, dirty = _git_state(root)
    try:
        cfg_blob = json.dumps(
            _json_safe(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )
    except Exception:
        cfg_blob = repr(cfg)
    return {
        "hand_eye": hand_eye,
        "global_bridge": bridge,
        "hand_eye_compensation_m": _json_safe(calib.get("hand_eye_compensation_m")),
        "hand_eye_joint_offset_deg": _json_safe(calib.get("hand_eye_joint_offset_deg")),
        "git_commit": commit,
        "git_dirty": dirty,
        "config_sha256_12": hashlib.sha256(cfg_blob.encode("utf-8")).hexdigest()[:12],
    }


def check_storage_ready(
    target_dir: Path,
    *,
    require_mount_root: Optional[str],
    min_free_gb: float,
) -> tuple[bool, str]:
    """Validate mount presence and free space before enabling the writer."""
    if require_mount_root:
        mount = Path(require_mount_root)
        try:
            mount_res = mount.resolve()
            target_res = Path(target_dir).expanduser().resolve()
            target_res.relative_to(mount_res)
            under_mount = True
        except ValueError:
            under_mount = False
        except Exception:
            under_mount = True
        if under_mount:
            try:
                if not mount.exists() or not os.path.ismount(str(mount)):
                    return False, f"required mount root is not mounted: {mount}"
            except Exception as exc:
                return False, f"cannot inspect mount root {mount}: {exc}"
    try:
        probe = Path(target_dir)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        usage = shutil.disk_usage(str(probe))
    except Exception as exc:
        return False, f"cannot inspect free space for {target_dir}: {exc}"
    need = int(float(min_free_gb) * (1024 ** 3))
    if int(usage.free) < need:
        return False, (
            f"free space below dataset_log.min_free_gb: "
            f"{usage.free / (1024 ** 3):.2f} GiB < {float(min_free_gb):.2f} GiB"
        )
    return True, ""


@dataclasses.dataclass
class _EpisodeState:
    episode_id: str
    partial_dir: Path
    final_dir: Path
    task_mode: str
    target_class: str
    extra_meta: Optional[dict[str, Any]]
    created_wall: str
    created_mono: float
    calib_fingerprints: Optional[dict[str, Any]] = None
    frames: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    frame_counts: dict[tuple[str, str], int] = dataclasses.field(default_factory=dict)
    dropped_frames: int = 0
    demo_traj: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    demo_frame_count: int = 0


class DatasetRecorder:
    """Bounded-frame/unbounded-control dual-queue asynchronous recorder."""

    def __init__(
        self,
        config: DatasetLogConfig,
        *,
        project_root: Path,
        runtime_config: Optional[dict[str, Any]] = None,
        cv2_mod: Any = None,
    ) -> None:
        if not isinstance(config, DatasetLogConfig):
            raise TypeError("config must be a DatasetLogConfig")
        self.config = config
        self.project_root = Path(project_root).resolve()
        raw_root = Path(config.root_dir).expanduser()
        self.root_dir = (
            raw_root if raw_root.is_absolute() else (self.project_root / raw_root)
        ).resolve()
        self.runtime_config = runtime_config if runtime_config is not None else {}
        self.cv2 = cv2_mod if cv2_mod is not None else cv2

        self._frame_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=config.queue_maxsize)
        self._demo_q: queue.Queue[dict[str, Any]] = queue.Queue(
            maxsize=max(128, int(config.queue_maxsize) * 8)
        )
        self._ctrl_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=0)
        self._lock = threading.Lock()
        self._close_done = threading.Event()
        self._close_requested = False
        self._runtime_disabled = False
        self.disabled_reason: Optional[str] = None
        self._dropped_total = 0
        self._episode_dropped: dict[str, int] = {}
        self._open_episode_ids: set[str] = set()
        self._active: dict[str, _EpisodeState] = {}
        self._pending_frames: dict[str, list[dict[str, Any]]] = {}
        self._pending_demo_frames: dict[str, list[dict[str, Any]]] = {}
        self._completed = 0
        self._calib_cache: dict[str, Any] = {}
        self._thread: Optional[threading.Thread] = None

        if config.enabled:
            ok, reason = check_storage_ready(
                self.root_dir,
                require_mount_root=config.require_mount_root,
                min_free_gb=config.min_free_gb,
            )
            if ok:
                try:
                    self.root_dir.mkdir(parents=True, exist_ok=True)
                except Exception as exc:
                    ok, reason = False, f"cannot create dataset root {self.root_dir}: {exc}"
            if not ok:
                self._disable(reason, initial=True)
            else:
                self._thread = threading.Thread(
                    target=self._writer_main,
                    name="dataset-recorder",
                    daemon=True,
                )
                self._thread.start()

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled and not self._runtime_disabled)

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return int(self._dropped_total)

    def _disable(self, reason: str, *, initial: bool = False) -> None:
        self._runtime_disabled = True
        self.disabled_reason = str(reason)
        if not initial or self.config.enabled:
            print(f"[Dataset][WARN] recorder disabled: {self.disabled_reason}")

    def begin_episode(
        self,
        *,
        task_mode: str = "grasp",
        target_class: str = "",
        extra_meta: Optional[dict] = None,
    ) -> Optional[str]:
        if not self.enabled or self._close_requested:
            return None
        stamp = time.strftime("%Y%m%d_%H%M%S")
        episode_id = ""
        for _ in range(8):
            candidate = f"ep_{stamp}_{secrets.token_hex(2)}"
            day = self.root_dir / candidate.split("_")[1]
            with self._lock:
                already_open = candidate in self._open_episode_ids
            if not already_open and not (day / candidate).exists() and not (day / f"{candidate}.partial").exists():
                episode_id = candidate
                break
        if not episode_id:
            return None
        ctrl = {
            "kind": "begin",
            "episode_id": episode_id,
            "task_mode": str(task_mode or "grasp"),
            "target_class": str(target_class or ""),
            "extra_meta": copy.deepcopy(extra_meta) if extra_meta is not None else None,
            "created_wall": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "created_mono": time.monotonic(),
        }
        with self._lock:
            self._open_episode_ids.add(episode_id)
        try:
            self._ctrl_q.put_nowait(ctrl)
        except Exception:
            with self._lock:
                self._open_episode_ids.discard(episode_id)
            return None
        return episode_id

    @staticmethod
    def _arr_copy(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        return np.array(arr, copy=True)

    def push_keyframe(
        self,
        episode_id: str,
        tag: str,
        *,
        color_bgr: Optional[np.ndarray],
        depth_mm: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        T_cam2base: Optional[np.ndarray] = None,
        q_meas: Optional[np.ndarray] = None,
        q_cmd: Optional[np.ndarray] = None,
        qd_meas: Optional[np.ndarray] = None,
        t_cam_mono: Optional[float] = None,
        t_q_mono: Optional[float] = None,
        dq_bracket_deg: Optional[float] = None,
        camera_id: str = "wrist",
        is_static: bool = True,
        extra: Optional[dict] = None,
    ) -> bool:
        """Deep-copy one static keyframe and enqueue it without blocking."""
        if tag not in STATIC_KEYFRAME_TAGS:
            return False
        if not self.enabled or self._close_requested:
            return False
        with self._lock:
            if episode_id not in self._open_episode_ids:
                return False
        frame = {
            "episode_id": str(episode_id),
            "tag": str(tag),
            "camera_id": str(camera_id or "wrist"),
            "is_static": bool(is_static),
            "color_bgr": self._arr_copy(color_bgr),
            "depth_mm": self._arr_copy(depth_mm),
            "mask": self._arr_copy(mask),
            "K": self._arr_copy(K),
            "T_cam2base": self._arr_copy(T_cam2base),
            "q_meas": self._arr_copy(q_meas),
            "q_cmd": self._arr_copy(q_cmd),
            "qd_meas": self._arr_copy(qd_meas),
            "t_cam_mono": t_cam_mono,
            "t_q_mono": t_q_mono,
            "dq_bracket_deg": dq_bracket_deg,
            "extra": copy.deepcopy(extra) if extra is not None else None,
            "enqueue_mono": time.monotonic(),
        }
        try:
            self._frame_q.put_nowait(frame)
            return True
        except queue.Full:
            with self._lock:
                self._dropped_total += 1
                self._episode_dropped[episode_id] = self._episode_dropped.get(episode_id, 0) + 1
            return False
        except Exception:
            return False

    def push_demo_frame(
        self,
        episode_id: str,
        *,
        color_bgr: Optional[np.ndarray],
        depth_mm: Optional[np.ndarray] = None,
        global_bgr: Optional[np.ndarray] = None,
        q_meas: Optional[np.ndarray] = None,
        qd_meas: Optional[np.ndarray] = None,
        tcp_mat4: Optional[np.ndarray] = None,
        T_cam2base: Optional[np.ndarray] = None,
        grip_pos: Optional[float] = None,
        gripper_open: bool = False,
        phase: str = "place_teach",
        t_mono: Optional[float] = None,
    ) -> bool:
        """Deep-copy one continuous teleop/teach demo frame without blocking."""
        if not self.enabled or self._close_requested:
            return False
        with self._lock:
            if episode_id not in self._open_episode_ids:
                return False
        frame = {
            "episode_id": str(episode_id),
            "color_bgr": self._arr_copy(color_bgr),
            "depth_mm": self._arr_copy(depth_mm),
            "global_bgr": self._arr_copy(global_bgr),
            "q_meas": self._arr_copy(q_meas),
            "qd_meas": self._arr_copy(qd_meas),
            "tcp_mat4": self._arr_copy(tcp_mat4),
            "T_cam2base": self._arr_copy(T_cam2base),
            "grip_pos": (None if grip_pos is None else float(grip_pos)),
            "gripper_open": bool(gripper_open),
            "phase": str(phase or "place_teach"),
            "t_mono": float(time.monotonic() if t_mono is None else t_mono),
        }
        try:
            self._demo_q.put_nowait(frame)
            return True
        except queue.Full:
            with self._lock:
                self._dropped_total += 1
                self._episode_dropped[episode_id] = self._episode_dropped.get(episode_id, 0) + 1
            return False
        except Exception:
            return False

    def end_episode(
        self,
        episode_id: str,
        *,
        ok: Optional[bool],
        failure_code: Optional[str] = None,
        abort_reason: Optional[str] = None,
        target_class: Optional[str] = None,
        attempts: Optional[list[dict]] = None,
        close_info: Optional[dict] = None,
        attitude_summary: Optional[dict] = None,
        attitude_full: Optional[dict] = None,
        trace_src_path: Optional[Path] = None,
        servo_src_dir: Optional[Path] = None,
        trace_dump_fn: Optional[Callable[[Path], Optional[Path]]] = None,
        place_outcome: Optional[dict] = None,
        notes: Optional[dict] = None,
    ) -> None:
        """Queue finalization; control messages are unbounded and never dropped."""
        if self._close_requested:
            return
        with self._lock:
            if episode_id not in self._open_episode_ids:
                return
            self._open_episode_ids.discard(episode_id)
        ctrl = {
            "kind": "end",
            "episode_id": str(episode_id),
            "ok": ok,
            "failure_code": failure_code,
            "abort_reason": abort_reason,
            "target_class": (str(target_class) if target_class else None),
            "attempts": copy.deepcopy(attempts) if attempts is not None else None,
            "close_info": copy.deepcopy(close_info) if close_info is not None else None,
            "attitude_summary": copy.deepcopy(attitude_summary) if attitude_summary is not None else None,
            "attitude_full": copy.deepcopy(attitude_full) if attitude_full is not None else None,
            "trace_src_path": Path(trace_src_path) if trace_src_path is not None else None,
            "servo_src_dir": Path(servo_src_dir) if servo_src_dir is not None else None,
            "trace_dump_fn": trace_dump_fn,
            "place_outcome": copy.deepcopy(place_outcome) if place_outcome is not None else None,
            "notes": copy.deepcopy(notes) if notes is not None else None,
            "end_mono": time.monotonic(),
        }
        try:
            self._ctrl_q.put(ctrl, block=False)
        except Exception:
            pass

    def close(self, timeout_s: Optional[float] = None) -> dict[str, Any]:
        """Request writer shutdown and wait at most ``timeout_s`` for a flush."""
        timeout = float(self.config.flush_timeout_s if timeout_s is None else timeout_s)
        if self._thread is None:
            return {
                "completed": True,
                "dropped_frames": self.dropped_frames,
                "disabled_reason": self.disabled_reason,
            }
        if not self._close_requested:
            self._close_requested = True
            try:
                self._ctrl_q.put_nowait({"kind": "close"})
            except Exception:
                pass
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0.0:
                break
            if self._close_done.wait(remain):
                break
        completed = self._close_done.is_set()
        if completed:
            try:
                self._thread.join(timeout=0.05)
            except Exception:
                pass
        return {
            "completed": bool(completed),
            "dropped_frames": self.dropped_frames,
            "disabled_reason": self.disabled_reason,
        }

    # -- writer thread ---------------------------------------------------------
    def _writer_main(self) -> None:
        try:
            while True:
                self._drain_frames()
                try:
                    ctrl = self._ctrl_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                kind = ctrl.get("kind")
                if kind == "begin":
                    self._safe_call(lambda: self._handle_begin(ctrl))
                elif kind == "end":
                    # Frames were enqueued before the end control message by the
                    # producer; drain them first so a full frame queue can never
                    # starve or reorder finalization.
                    self._drain_frames()
                    self._safe_call(lambda: self._handle_end(ctrl))
                elif kind == "close":
                    self._drain_frames()
                    self._pending_frames.clear()
                    self._pending_demo_frames.clear()
                    self._close_done.set()
                    return
        except Exception as exc:  # defensive outermost boundary — should never happen
            self._disable(f"writer thread fatal error: {exc}")
            self._close_done.set()

    def _safe_call(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            self._disable(str(exc))

    def _drain_frames(self) -> None:
        while True:
            try:
                frame = self._frame_q.get_nowait()
            except queue.Empty:
                break
            try:
                self._write_frame(frame)
            except Exception as exc:
                self._disable(f"frame write failed: {exc}")
                return
        while True:
            try:
                dframe = self._demo_q.get_nowait()
            except queue.Empty:
                return
            try:
                self._write_demo_frame(dframe)
            except Exception as exc:
                self._disable(f"demo frame write failed: {exc}")
                return

    def _handle_begin(self, ctrl: dict[str, Any]) -> None:
        ep_id = str(ctrl["episode_id"])
        date_dir = ep_id.split("_")[1]
        day_dir = self.root_dir / date_dir
        final_dir = day_dir / ep_id
        partial_dir = day_dir / f"{ep_id}.partial"
        partial_dir.mkdir(parents=True, exist_ok=False)
        state = _EpisodeState(
            episode_id=ep_id,
            partial_dir=partial_dir,
            final_dir=final_dir,
            task_mode=str(ctrl.get("task_mode") or "grasp"),
            target_class=str(ctrl.get("target_class") or ""),
            extra_meta=ctrl.get("extra_meta"),
            created_wall=str(ctrl.get("created_wall") or ""),
            created_mono=float(ctrl.get("created_mono") or time.monotonic()),
        )
        state.calib_fingerprints = compute_calib_fingerprints(
            self.project_root, self.runtime_config, cache=self._calib_cache,
        )
        state.dropped_frames = int(self._episode_dropped.get(ep_id, 0))
        self._active[ep_id] = state
        pending = self._pending_frames.pop(ep_id, [])
        for frame in pending:
            self._write_frame(frame)
        pending_demo = self._pending_demo_frames.pop(ep_id, [])
        for dframe in pending_demo:
            self._write_demo_frame(dframe)

    def _write_demo_frame(self, frame: dict[str, Any]) -> None:
        ep_id = str(frame.get("episode_id") or "")
        ep = self._active.get(ep_id)
        if ep is None:
            pend = self._pending_demo_frames.setdefault(ep_id, [])
            if len(pend) < max(64, int(self.config.queue_maxsize) * 4):
                pend.append(frame)
            else:
                with self._lock:
                    self._dropped_total += 1
                    self._episode_dropped[ep_id] = self._episode_dropped.get(ep_id, 0) + 1
            return

        idx = int(ep.demo_frame_count)
        ep.demo_frame_count = idx + 1
        demo_dir = ep.partial_dir / "demo_frames"
        demo_dir.mkdir(parents=True, exist_ok=True)
        jpg_params = [int(getattr(self.cv2, "IMWRITE_JPEG_QUALITY", 1)), 90]

        wrist_rel = ""
        color = frame.get("color_bgr")
        if color is not None:
            wname = f"wrist_{idx:04d}.jpg"
            if not bool(self.cv2.imwrite(str(demo_dir / wname), color, jpg_params)):
                raise OSError(f"cv2.imwrite failed for {demo_dir / wname}")
            wrist_rel = f"demo_frames/{wname}"

        depth_rel = ""
        depth = frame.get("depth_mm")
        if depth is not None:
            dname = f"wrist_{idx:04d}_depth.png"
            d_u16 = np.clip(np.nan_to_num(np.asarray(depth), nan=0.0), 0, 65535).astype(np.uint16)
            if not bool(self.cv2.imwrite(str(demo_dir / dname), d_u16)):
                raise OSError(f"cv2.imwrite failed for {demo_dir / dname}")
            depth_rel = f"demo_frames/{dname}"

        global_rel = ""
        g_bgr = frame.get("global_bgr")
        if g_bgr is not None and bool(self.config.save_global_cam):
            gname = f"global_{idx:04d}.jpg"
            if not bool(self.cv2.imwrite(str(demo_dir / gname), g_bgr, jpg_params)):
                raise OSError(f"cv2.imwrite failed for {demo_dir / gname}")
            global_rel = f"demo_frames/{gname}"

        ep.demo_traj.append({
            "t_mono": float(frame.get("t_mono") or 0.0),
            "q_meas": frame.get("q_meas"),
            "qd_meas": frame.get("qd_meas"),
            "tcp_mat4": frame.get("tcp_mat4"),
            "T_cam2base": frame.get("T_cam2base"),
            "grip_pos": frame.get("grip_pos"),
            "gripper_open": bool(frame.get("gripper_open", False)),
            "phase": str(frame.get("phase") or "place_teach"),
            "wrist_file": wrist_rel,
            "depth_file": depth_rel,
            "global_file": global_rel,
        })

    def _write_frame(self, frame: dict[str, Any]) -> None:
        ep_id = str(frame.get("episode_id") or "")
        ep = self._active.get(ep_id)
        if ep is None:
            # Buffer frames that drained from _frame_q ahead of their "begin"
            # control message, even after close() has been requested.
            pend = self._pending_frames.setdefault(ep_id, [])
            if len(pend) < max(2, int(self.config.queue_maxsize)):
                pend.append(frame)
            else:
                with self._lock:
                    self._dropped_total += 1
                    self._episode_dropped[ep_id] = self._episode_dropped.get(ep_id, 0) + 1
            return

        camera_id = str(frame.get("camera_id") or "wrist")
        tag = str(frame.get("tag") or "frame")
        key = (camera_id, tag)
        idx = ep.frame_counts.get(key, 0) + 1
        ep.frame_counts[key] = idx
        frame_id = f"{camera_id}_{tag}" if idx == 1 else f"{camera_id}_{tag}_{idx}"
        frames_dir = ep.partial_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        color = frame.get("color_bgr")
        color_rel = None
        if color is not None:
            color_name = f"{frame_id}_color.png"
            color_path = frames_dir / color_name
            if not bool(self.cv2.imwrite(str(color_path), color)):
                raise OSError(f"cv2.imwrite failed for {color_path}")
            color_rel = f"frames/{color_name}"

        arrays: dict[str, np.ndarray] = {}
        for name in ("depth_mm", "mask", "K", "T_cam2base", "q_meas", "q_cmd", "qd_meas"):
            arr = frame.get(name)
            if arr is not None:
                arrays[name] = np.asarray(arr)
        arrays["meta_json"] = np.asarray([json.dumps(_json_safe({
            "tag": tag,
            "camera_id": camera_id,
            "is_static": bool(frame.get("is_static", True)),
            "t_cam_mono": frame.get("t_cam_mono"),
            "t_q_mono": frame.get("t_q_mono"),
            "dq_bracket_deg": frame.get("dq_bracket_deg"),
            "extra": frame.get("extra"),
        }), ensure_ascii=False)])
        data_name = f"{frame_id}_data.npz"
        np.savez_compressed(str(frames_dir / data_name), **arrays)

        quality = self._quality_metrics(color, frame.get("depth_mm"), frame.get("mask"))
        dt_cam_q_ms = None
        try:
            if frame.get("t_cam_mono") is not None and frame.get("t_q_mono") is not None:
                dt_cam_q_ms = (float(frame["t_cam_mono"]) - float(frame["t_q_mono"])) * 1000.0
        except Exception:
            dt_cam_q_ms = None
        rec = {
            "frame_id": frame_id,
            "tag": tag,
            "camera_id": camera_id,
            "is_static": bool(frame.get("is_static", True)),
            "color_file": color_rel,
            "data_file": f"frames/{data_name}",
            "K": _json_safe(frame.get("K")),
            "T_cam2base": _json_safe(frame.get("T_cam2base")),
            "q_meas": _json_safe(frame.get("q_meas")),
            "q_cmd": _json_safe(frame.get("q_cmd")),
            "qd_meas": _json_safe(frame.get("qd_meas")),
            "t_cam_mono": frame.get("t_cam_mono"),
            "t_q_mono": frame.get("t_q_mono"),
            "dt_cam_q_ms": dt_cam_q_ms,
            "dq_bracket_deg": frame.get("dq_bracket_deg"),
            "valid_depth_frac": quality.get("valid_depth_frac"),
            "mask_valid_depth_frac": quality.get("mask_valid_depth_frac"),
            "blur_laplacian_var": quality.get("blur_laplacian_var"),
            "extra": _json_safe(frame.get("extra")),
        }
        ep.frames.append(rec)
        ep.dropped_frames = int(self._episode_dropped.get(ep_id, 0))

    def _quality_metrics(
        self,
        color: Optional[np.ndarray],
        depth: Optional[np.ndarray],
        mask: Optional[np.ndarray],
    ) -> dict[str, Optional[float]]:
        out: dict[str, Optional[float]] = {
            "valid_depth_frac": None,
            "mask_valid_depth_frac": None,
            "blur_laplacian_var": None,
        }
        try:
            if depth is not None:
                d = np.asarray(depth)
                finite = np.isfinite(d.astype(np.float64, copy=False)) if np.issubdtype(d.dtype, np.floating) else np.ones(d.shape, dtype=bool)
                valid = finite & (d > 0)
                out["valid_depth_frac"] = float(np.count_nonzero(valid)) / float(d.size) if d.size else 0.0
                if mask is not None:
                    m = np.asarray(mask).astype(bool)
                    if m.shape == d.shape:
                        denom = int(np.count_nonzero(m))
                        if denom:
                            out["mask_valid_depth_frac"] = float(np.count_nonzero(valid & m)) / float(denom)
        except Exception:
            pass
        try:
            if color is not None:
                arr = np.asarray(color)
                gray = self.cv2.cvtColor(arr, self.cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
                out["blur_laplacian_var"] = float(self.cv2.Laplacian(gray, self.cv2.CV_64F).var())
        except Exception:
            pass
        return out

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, path)

    @staticmethod
    def _sanitize_end(ctrl: dict[str, Any]) -> tuple[Optional[bool], Optional[str], Optional[str]]:
        ok = ctrl.get("ok") if ctrl.get("ok") in (True, False, None) else None
        failure = ctrl.get("failure_code")
        abort = ctrl.get("abort_reason")
        failure = str(failure) if failure in FAILURE_CODES else None
        abort = str(abort) if abort in ABORT_REASONS else None
        if ok is False and failure is None and abort is None:
            failure = "unknown"
        if ok is True:
            failure = None
            abort = None
        return ok, failure, abort

    def _copy_trace(self, ep: _EpisodeState, ctrl: dict[str, Any]) -> Optional[str]:
        if not self.config.save_trace:
            return None
        dst = ep.partial_dir / "trace.npz"
        src = ctrl.get("trace_src_path")
        try:
            if src is not None and Path(src).is_file():
                shutil.copy2(str(src), str(dst))
                return "trace.npz"
        except Exception as exc:
            raise OSError(f"trace copy failed: {exc}") from exc
        dump_fn = ctrl.get("trace_dump_fn")
        if callable(dump_fn):
            try:
                produced = dump_fn(dst)
                if produced is not None:
                    produced = Path(produced)
                    if produced.is_file():
                        if produced.resolve() != dst.resolve():
                            shutil.copy2(str(produced), str(dst))
                        if dst.is_file():
                            return "trace.npz"
                elif dst.is_file():
                    return "trace.npz"
            except Exception as exc:
                raise OSError(f"trace fallback dump failed: {exc}") from exc
        return None

    def _copy_servo(self, ep: _EpisodeState, src: Optional[Path]) -> Optional[str]:
        if src is None:
            return None
        try:
            src = Path(src)
            if not src.is_dir():
                return None
            dst = ep.partial_dir / "servo"
            shutil.copytree(str(src), str(dst), symlinks=False)
            return "servo"
        except Exception as exc:
            raise OSError(f"servo copy failed: {exc}") from exc

    def _append_index(self, ep: _EpisodeState, manifest: dict[str, Any]) -> None:
        try:
            idx_dir = self.root_dir.parent / "manifests"
            idx_dir.mkdir(parents=True, exist_ok=True)
            line = {
                "episode_id": ep.episode_id,
                "path": str(ep.final_dir),
                "date": ep.final_dir.parent.name,
                "ok": manifest.get("ok"),
                "failure_code": manifest.get("failure_code"),
                "abort_reason": manifest.get("abort_reason"),
                "task_mode": manifest.get("task_mode"),
                "target_class": manifest.get("target_class"),
                "created_at": manifest.get("created_at"),
            }
            with open(idx_dir / "index.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(_json_safe(line), ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _handle_end(self, ctrl: dict[str, Any]) -> None:
        ep_id = str(ctrl["episode_id"])
        ep = self._active.pop(ep_id, None)
        if ep is None:
            return
        if ctrl.get("target_class"):
            ep.target_class = str(ctrl["target_class"])
        ok, failure, abort = self._sanitize_end(ctrl)
        upgrade = bool(
            self.config.upgrade_on_failure
            and (ok is not True or abort is not None)
        )
        if upgrade and ctrl.get("attitude_full") is not None:
            self._write_json_atomic(
                ep.partial_dir / "attitude_full.json",
                {"attitude_full": ctrl.get("attitude_full")},
            )
        servo_rel = self._copy_servo(ep, ctrl.get("servo_src_dir")) if upgrade else None
        trace_rel = self._copy_trace(ep, ctrl)
        demo_rel: Optional[str] = None
        if ep.demo_traj:
            n_d = len(ep.demo_traj)
            t_arr = np.array([float(r["t_mono"]) for r in ep.demo_traj], dtype=np.float64)
            q_dim = max((len(np.asarray(r["q_meas"]).ravel()) for r in ep.demo_traj if r["q_meas"] is not None), default=6)
            q_arr = np.full((n_d, q_dim), np.nan, dtype=np.float64)
            qd_arr = np.full((n_d, q_dim), np.nan, dtype=np.float64)
            tcp_arr = np.full((n_d, 4, 4), np.nan, dtype=np.float64)
            tcb_arr = np.full((n_d, 4, 4), np.nan, dtype=np.float64)
            grip_arr = np.full(n_d, np.nan, dtype=np.float64)
            open_arr = np.array([bool(r["gripper_open"]) for r in ep.demo_traj], dtype=bool)
            for i, r in enumerate(ep.demo_traj):
                if r["q_meas"] is not None:
                    v = np.asarray(r["q_meas"], dtype=np.float64).ravel()
                    q_arr[i, : len(v)] = v[:q_dim]
                if r["qd_meas"] is not None:
                    v = np.asarray(r["qd_meas"], dtype=np.float64).ravel()
                    qd_arr[i, : len(v)] = v[:q_dim]
                if r["tcp_mat4"] is not None:
                    tcp_arr[i] = np.asarray(r["tcp_mat4"], dtype=np.float64)
                if r["T_cam2base"] is not None:
                    tcb_arr[i] = np.asarray(r["T_cam2base"], dtype=np.float64)
                if r["grip_pos"] is not None:
                    grip_arr[i] = float(r["grip_pos"])
            np.savez_compressed(
                str(ep.partial_dir / "demo_trajectory.npz"),
                t_mono=t_arr,
                q_meas=q_arr,
                qd_meas=qd_arr,
                tcp_mat4=tcp_arr,
                T_cam2base=tcb_arr,
                grip_pos=grip_arr,
                gripper_open=open_arr,
                phase=np.asarray([str(r["phase"]) for r in ep.demo_traj]),
                wrist_files=np.asarray([str(r["wrist_file"]) for r in ep.demo_traj]),
                depth_files=np.asarray([str(r["depth_file"]) for r in ep.demo_traj]),
                global_files=np.asarray([str(r["global_file"]) for r in ep.demo_traj]),
            )
            demo_rel = "demo_trajectory.npz"
        ep.dropped_frames = int(self._episode_dropped.get(ep_id, ep.dropped_frames))
        end_mono = float(ctrl.get("end_mono") or time.monotonic())
        manifest = {
            "schema_version": "1.0",
            "status": "raw",
            "episode_id": ep.episode_id,
            "task_mode": ep.task_mode,
            "target_class": ep.target_class,
            "created_at": ep.created_wall,
            "duration_s": max(0.0, end_mono - ep.created_mono),
            "ok": ok,
            "failure_code": failure,
            "abort_reason": abort,
            "attempts": ctrl.get("attempts") or [],
            "close_info": ctrl.get("close_info"),
            "attitude_summary": ctrl.get("attitude_summary"),
            "attitude_full_file": "attitude_full.json" if upgrade and ctrl.get("attitude_full") is not None else None,
            "trace_file": trace_rel,
            "servo_dir": servo_rel,
            "frames": ep.frames,
            "dropped_frames": int(ep.dropped_frames),
            "calib_fingerprints": ep.calib_fingerprints,
            "extra_meta": ep.extra_meta,
            "place_outcome": ctrl.get("place_outcome"),
            "notes": ctrl.get("notes"),
        }
        if demo_rel is not None:
            manifest["demo_trajectory_file"] = demo_rel
            manifest["demo_frame_count"] = len(ep.demo_traj)
        self._write_json_atomic(ep.partial_dir / "manifest.json", manifest)
        os.replace(ep.partial_dir, ep.final_dir)
        self._completed += 1
        self._append_index(ep, manifest)
