#!/usr/bin/env python3
"""Read-only reBot Arm 102 leader→follower joint-map calibration.

Never calls ``set_origin_point`` and never writes servo EEPROM.  All offsets
live only in config/calibration/teleop/leader_102_map.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

DEVARM = Path(__file__).resolve().parents[2]
if str(DEVARM) not in sys.path:
    sys.path.insert(0, str(DEVARM))

from utils.teleop_bridge import JointMapCalibration, LeaderArmReader  # noqa: E402

JOINT_IDS = list(range(0, 7))
FOLLOWER_ZERO_RAD = [0.0] * 6
FOLLOWER_LIMITS_RAD = [
    [-2.90, 2.90], [-1.90, 1.90], [-1.90, 1.90],
    [-2.90, 2.90], [-1.90, 1.90], [-2.90, 2.90], [0.0, 5.30],
]


def _load_follower_zero_from_config(repo_root: Path | None = None) -> tuple[list[float], list[list[float]]]:
    """Read follower baseline zeros/limits from config/rs_lift_path.json & default.yaml."""
    root = DEVARM.parents[1] if repo_root is None else Path(repo_root)
    fz = list(FOLLOWER_ZERO_RAD)
    fl = [list(v) for v in FOLLOWER_LIMITS_RAD]
    lift_path = root / "config" / "rs_lift_path.json"
    if lift_path.is_file():
        try:
            data = json.loads(lift_path.read_text(encoding="utf-8"))
            rest = data.get("rest")
            if isinstance(rest, list) and len(rest) >= 6:
                fz = [float(rest[i]) for i in range(6)]
        except Exception:
            pass
    default_yaml = DEVARM / "config" / "default.yaml"
    if default_yaml.is_file():
        try:
            import yaml
            y = yaml.safe_load(default_yaml.read_text(encoding="utf-8")) or {}
            aopen = (((y.get("robot") or {}).get("gripper") or {}).get("rs") or {}).get("angle_open")
            if aopen is not None and math.isfinite(float(aopen)) and abs(float(aopen)) > 0.1:
                fl[6] = [0.0, min(5.30, abs(float(aopen)))]
        except Exception:
            pass
    return fz, fl


def _sample_positions(reader: LeaderArmReader, seconds: float = 1.0, hz: float = 30.0) -> np.ndarray:
    rows = []
    last_err = ""
    t_end = time.monotonic() + float(seconds)
    while time.monotonic() < t_end:
        sm = reader.read()
        if sm.ok and sm.positions_deg is not None:
            rows.append(np.asarray(sm.positions_deg, dtype=np.float64))
        elif sm.error:
            last_err = str(sm.error)
        time.sleep(1.0 / float(hz))
    need = max(3, int(seconds * hz * 0.5))
    if len(rows) < need:
        detail = f" ({last_err})" if last_err else ""
        raise RuntimeError(f"insufficient valid leader samples: got {len(rows)}/{need}{detail}")
    return np.median(np.vstack(rows), axis=0)


def build_map_payload(
    zero_deg: Sequence[float],
    moved_deg: Sequence[Sequence[float]],
    trigger_closed_deg: float,
    trigger_open_deg: float,
    *,
    follower_zero_rad: Sequence[float] | None = None,
    follower_limits_rad: Sequence[Sequence[float]] | None = None,
    joint_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    z = np.asarray(zero_deg, dtype=np.float64).reshape(7)
    if not np.all(np.isfinite(z)):
        raise ValueError("zero_deg must be finite")
    fz = list(follower_zero_rad or FOLLOWER_ZERO_RAD)
    fl = [list(v) for v in (follower_limits_rad or FOLLOWER_LIMITS_RAD)]
    jids = [int(v) for v in (joint_ids or JOINT_IDS)]
    if len(fz) != 6 or len(fl) != 7 or len(jids) != 7:
        raise ValueError("follower zero/limit/joint_id arrays invalid")
    joints = []
    for j in range(6):
        mv = np.asarray(moved_deg[j], dtype=np.float64).reshape(-1)
        if len(mv) < 1 or not np.all(np.isfinite(mv)):
            raise ValueError(f"joint {j+1} moved samples invalid")
        delta = float(np.median(mv) - z[j])
        if abs(delta) < 20.0:
            raise ValueError(f"joint {j+1} calibration movement {delta:.2f} deg < 20 deg")
        direction = 1.0 if delta > 0 else -1.0
        # 1:1 radian-per-radian joint mapping (teleop_bridge applies math.radians).
        scale = 1.0
        center = float(z[j])
        joints.append({
            "name": f"J{j+1}", "leader_id": jids[j], "direction": direction,
            "scale": scale, "leader_zero_deg": center, "follower_zero_rad": float(fz[j]),
            "leader_range_deg": [center - 120.0, center + 120.0],
            "follower_limit_rad": [float(fl[j][0]), float(fl[j][1])],
            "measured_move_deg": delta,
        })
    travel = abs(float(trigger_open_deg) - float(trigger_closed_deg))
    if travel < 25.0:
        raise ValueError(f"trigger travel {travel:.2f} deg < 25 deg")
    joints.append({
        "name": "gripper", "leader_id": jids[6], "direction": 1.0, "scale": 1.0,
        "leader_zero_deg": float(trigger_closed_deg), "follower_zero_rad": 0.0,
        "leader_range_deg": [min(trigger_closed_deg, trigger_open_deg) - 10.0, max(trigger_closed_deg, trigger_open_deg) + 10.0],
        "follower_limit_rad": [float(fl[6][0]), float(fl[6][1])],
        "leader_closed_deg": float(trigger_closed_deg), "leader_open_deg": float(trigger_open_deg),
        "measured_trigger_travel_deg": travel,
    })
    payload = {
        "schema_version": 1,
        "leader_model": "reBot Arm 102",
        "protocol": "FashionStarServo sync_monitor read-only; set_origin_point forbidden",
        "created_unix": time.time(),
        "joints": joints,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    payload["calib_fingerprint"] = hashlib.sha256(blob).hexdigest()[:16]
    return payload


def save_map_atomic(payload: dict[str, Any], out: Path) -> None:
    # Validate before touching the filesystem.
    JointMapCalibration(payload, source_path=out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)


class _FakeMonitor:
    def __init__(self, angle): self.angle_deg=float(angle); self.reliable=True


class _FakeBus:
    def __init__(self): self.angles={i:0.0 for i in JOINT_IDS}; self.calls=[]
    def ping(self, sid): self.calls.append(("ping",sid)); return sid in self.angles
    def unlock(self, sid): self.calls.append(("unlock",sid))
    def reset_multi_turn(self, sid): self.calls.append(("reset_multi_turn",sid))
    def sync_monitor(self, ids): return {i:_FakeMonitor(self.angles[i]) for i in ids}
    def close(self): self.calls.append(("close",None))
    def set_origin_point(self, *a, **k): raise AssertionError("set_origin_point forbidden")


def _selftest() -> None:
    bus=_FakeBus()
    reader=LeaderArmReader("/dev/null",1000000,JOINT_IDS,bus=bus)
    reader.connect()
    z=[0,0,0,0,0,0,0]
    moved=[[30],[-30],[30],[-30],[30],[-30]]
    payload=build_map_payload(z,moved,5.0,50.0)
    cal=JointMapCalibration(payload)
    assert cal.leader_ids()==[0,1,2,3,4,5,6]
    assert all(abs(j["scale"]-1.0)<1e-12 for j in cal.joints)
    q,g=cal.map_leader([30,0,0,0,0,0,50.0])
    assert q.shape==(6,) and abs(q[0]-math.radians(30.0))<1e-9 and abs(g-5.30)<1e-9
    assert not any(c[0]=="set_origin_point" for c in bus.calls)
    print("TELEOP_MAP_CALIB_SELFTEST_OK")


def _dry_run_sim(out_arg: str | None = None) -> None:
    """Offline interactive-flow simulation using _FakeBus (never touches hardware)."""
    import tempfile
    bus = _FakeBus()
    reader = LeaderArmReader("/dev/null", 1000000, JOINT_IDS, bus=bus)
    reader.connect()
    try:
        print("[dry-run-sim] Step 1/4: sampling simulated leader neutral zero pose...", flush=True)
        zero = np.array([1.0, -2.0, 0.5, 0.0, 1.5, -0.5, 6.0], dtype=np.float64)
        for j in range(7):
            bus.angles[j] = float(zero[j])
        z_meas = _sample_positions(reader, seconds=0.12, hz=30.0)
        moved = []
        signs = [32.0, -28.0, 30.0, -35.0, 26.0, -30.0]
        print("[dry-run-sim] Step 2/4: simulating +/-30 deg single-joint deflections J1..J6...", flush=True)
        for j in range(6):
            bus.angles[j] = float(zero[j] + signs[j])
            sample_j = _sample_positions(reader, seconds=0.12, hz=30.0)
            moved.append(sample_j[j : j + 1])
            bus.angles[j] = float(zero[j])
        print("[dry-run-sim] Step 3/4: sampling trigger closed=6.0 deg, open=52.0 deg...", flush=True)
        bus.angles[6] = 6.0
        closed = float(_sample_positions(reader, seconds=0.12, hz=30.0)[6])
        bus.angles[6] = 52.0
        open_ = float(_sample_positions(reader, seconds=0.12, hz=30.0)[6])
        fz, fl = _load_follower_zero_from_config()
        payload = build_map_payload(
            z_meas, moved, closed, open_,
            follower_zero_rad=fz, follower_limits_rad=fl,
        )
        default_out = "config/calibration/teleop/leader_102_map.json"
        if out_arg and out_arg != default_out:
            out_path = Path(out_arg)
            if not out_path.is_absolute():
                out_path = DEVARM / out_path
            save_map_atomic(payload, out_path)
            loaded = JointMapCalibration.load(out_path)
        else:
            with tempfile.TemporaryDirectory(prefix="rebot_teleop_calib_sim_") as td:
                tmp_out = Path(td) / "leader_102_map.json"
                save_map_atomic(payload, tmp_out)
                loaded = JointMapCalibration.load(tmp_out)
        q_chk, g_chk = loaded.map_leader([zero[0] + signs[0], zero[1], zero[2], zero[3], zero[4], zero[5], 52.0])
        assert q_chk.shape == (6,) and np.all(np.isfinite(q_chk))
        assert math.isfinite(g_chk) and g_chk > 2.5
        assert not any(c[0] == "set_origin_point" for c in bus.calls)
        print(
            f"[dry-run-sim] Step 4/4: verified reload + map_leader (fingerprint={payload['calib_fingerprint']}, "
            f"g_open={g_chk:.2f} rad)",
            flush=True,
        )
        print("TELEOP_MAP_CALIB_DRY_RUN_SIM_OK", flush=True)
    finally:
        reader.close()


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--leader-port",default="/dev/ttyUSB0")
    p.add_argument("--baudrate",type=int,default=1000000)
    p.add_argument("--out",default="config/calibration/teleop/leader_102_map.json")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--dry-run-sim",action="store_true",help="offline full calibration rehearsal with _FakeBus")
    p.add_argument("--follower-zero-from-config",action="store_true")
    p.add_argument("--selftest",action="store_true")
    return p


def main(argv=None) -> int:
    args=build_parser().parse_args(argv)
    if args.selftest:
        _selftest(); return 0
    if args.dry_run_sim:
        _dry_run_sim(args.out); return 0
    reader=LeaderArmReader(args.leader_port,args.baudrate,JOINT_IDS)
    try:
        reader.connect()
        input("将主臂置于与从臂零点视觉对齐的基准位，松手后按 Enter...")
        zero=_sample_positions(reader)
        moved=[]
        for j in range(6):
            input(f"仅轻掰 J{j+1} 至少 20° 并保持，按 Enter 采样...")
            moved.append(_sample_positions(reader,seconds=0.5)[j:j+1])
            input("掰回零点位附近后按 Enter...")
        input("扳机全松（闭合基准）保持，按 Enter...")
        closed=float(_sample_positions(reader,seconds=0.5)[6])
        input("扳机全捏（张开基准）保持，按 Enter...")
        open_=float(_sample_positions(reader,seconds=0.5)[6])
        fz, fl = _load_follower_zero_from_config() if args.follower_zero_from_config else (FOLLOWER_ZERO_RAD, FOLLOWER_LIMITS_RAD)
        payload=build_map_payload(zero,moved,closed,open_,follower_zero_rad=fz,follower_limits_rad=fl)
        out=Path(args.out)
        if not out.is_absolute(): out=DEVARM/out
        if args.dry_run:
            print(json.dumps(payload,ensure_ascii=False,indent=2))
        else:
            save_map_atomic(payload,out)
            print(f"WROTE {out} fingerprint={payload['calib_fingerprint']}")
        return 0
    finally:
        reader.close()


if __name__ == "__main__":
    raise SystemExit(main())
