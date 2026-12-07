# reBot Arm 102 Leader Arm Hardware Profile

Archived on `2026-12-07` from live read-only inspection on `/dev/ttyUSB0` (no `set_origin_point`, no EEPROM writes, no torque commands).

## Files

- `leader_102_snapshot_20261207.json`: Live USB descriptor, `scan(0..15)` servo list (`[0, 1, 2, 3, 4, 5, 6]`), full `sync_monitor` telemetry (angles, turns, ~12.1 V supply, `status=0x00`), `read_angle` samples, bus rate benchmark, and upstream mapping metadata.
- Active teleop mapping file: `reference/reBot-DevArm-Grasp/config/calibration/teleop/leader_102_map.json` (`calib_fingerprint=8e6251f772f3d1f6`, `sha256_12=0d0423e4c64c`):
  - `J1..J6` `direction`: `[+1.0, +1.0, -1.0, -1.0, -1.0, +1.0]` (aligned to official `SeeedB601RSFollowerConfig.joint_directions`; J5 adjusted from initial calibration `+1.0` to official `-1.0`).
  - `follower_zero_rad`: loaded from `config/rs_lift_path.json` `rest` (`J1 = +1.5062 rad / +86.30°`, matching `home` workspace azimuth; `J2..J6` within `±2.3°`).
  - `gripper (ID 6)`: `leader_closed_deg = 0.1°`, `leader_open_deg = 54.0°` (`53.9°` travel) → `[0.0, 5.3] rad`.

## Official Upstream References & URDF Notes

- **Archived Official 3D URDF & STL Model (`star_arm_102_urdf/`)**:
  - Sourced directly from upstream `https://github.com/servodevelop/Star-Arm-102` (`hardware/102-ld/urdf/stararm102-ld-hd-description/`, commit `d3183a228f5f1f7a5f6b5f7e95ce00a2d42a8094`).
  - Normalized locally under `hardware/leader_arm_102/star_arm_102_urdf/` (`urdf/stararm102_ld_hd_description.urdf` + 9 binary STLs `base_link.STL`, `link1..link6.STL`, `link7_left.STL`, `link7_right.STL` with matte white shell and ice-blue scissor trigger rings).
  - Rendered live side-by-side with the black Fin-Ray RS follower arm in `tools/teleop_sim_web.py` (`1:1` articulated Pinocchio FK).
  - **World-frame 6-axis verification against RS follower URDF** (`q=0`):
    - `joint1`: LD `[0,0,-1]` vs RS `[0,0,-1]` (`dir = +1.0`)
    - `joint2`: LD `[0,+1,0]` vs RS `[0,+1,0]` (`dir = +1.0`)
    - `joint3`: LD `[0,+1,0]` vs RS `[0,-1,0]` (`dir = -1.0`)
    - `joint4`: LD `[0,+1,0]` vs RS `[0,-1,0]` (`dir = -1.0`)
    - `joint5`: LD `[0,0,-1]` vs RS `[0,0,+1]` (`dir = -1.0`)
    - `joint6`: LD `[-1,0,0]` vs RS `[-1,0,0]` (`dir = +1.0`)
    - Verified exact match with `SeeedB601RSFollowerConfig.joint_directions = [+1, +1, -1, -1, -1, +1]`.
- **OEM Hardware Repo (`Star-Arm-102`)**: `https://github.com/servodevelop/Star-Arm-102` (`hardware/102-ld/`, `ros2-humble/`, `Python_SDK/PYTHON_SDK_GUIDE.md`). Real-machine teleoperation control maps 1:1 joint angles via `utils/teleop_bridge.py::JointMapCalibration` without requiring leader IK/URDF.
- **Official Seeed LeRobot Pairing (mirrored locally)**:
  - Leader package: `reference/lerobot-teleoperator-rebot-arm-102` (`rebot_arm_102_leader.py`, raw servo degrees, no sign inversion on leader side).
  - Follower RS package: `reference/lerobot-robot-seeed-b601/lerobot_robot_seeed_b601/config_seeed_b601_rs_follower.py` (`joint_directions = [+1, +1, -1, -1, -1, +1]`, exact inverse of DM `[-1, -1, +1, +1, +1, -1]`). Seeed Wiki explicitly directs fixing inverted joints via `joint_directions` rather than re-zeroing servos.
- **Follower URDFs (used for kinematics, collision, and gravity compensation)**:
  - `reference/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf`
  - `reference/lerobot-robot-seeed-b601/lerobot_robot_seeed_b601/assets/00-arm-rs_asm-v3.urdf`
  - Verified identical 6-axis joint axes (`[0,0,-1], [0,0,1], [0,0,-1], [0,0,-1], [0,0,-1], [0,0,-1]`) and limits.

## Near-Zero `reliable=False` Behavior (`motorbridge_smart_servo`)

- `motorbridge_smart_servo` (`FashionStarController::filter_timeout_sample`) suppresses power-cycle `A->0->B` glitches by setting `reliable=False` on `sync_monitor` samples whose angle sits near `0.0 deg` (`|angle_deg| <= ~0.2 deg`).
- When the leader rests at its neutral calibration pose (`ID 1` near `-0.1..-0.2 deg`), `sync_monitor` flags `ID 1` as `reliable=False` even though `status == 0x00`, bus voltage is normal (`~12.17 V`), and `read_raw_angle(1)` responds in `~2.4 ms` (whereas a truly disconnected ID raises `ServoBusError: timeout` in `~100 ms`).
- `utils/teleop_bridge.py::LeaderArmReader.read()` verifies near-zero `reliable=False` (`|angle_deg| <= 1.0`, `status == 0`) with a live `bus.read_raw_angle(sid)` probe and fails closed (`servo_{sid}_stale`) on any timeout, non-zero status, or non-zero stale angle.
