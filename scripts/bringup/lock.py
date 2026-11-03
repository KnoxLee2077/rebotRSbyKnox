"""lock — The post-incident motion lock.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

from __future__ import annotations

from typing import NoReturn

__all__ = (
    "_refuse_unverified_motion",
)


def _refuse_unverified_motion(stage: str) -> NoReturn:
    # Keep this unconditional and outside the old try/finally blocks: rejecting
    # a command must neither open CAN nor run cleanup that disables motors.
    raise SystemExit(
        f"[motion-locked] {stage}: 已报告关节碰撞和臂杆跌落，运动入口已锁定。"
        "必须先核实机械支撑、关节映射/零点/方向，以及持位和失能流程。"
        "--allow-motion 不能解除此保护；请参阅 docs/运动保护-20261025.md。"
        "本次拒绝不会打开 CAN 或使能/失能电机，也不会停止已运行的其他控制程序。"
    )
