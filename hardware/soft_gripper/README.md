# Soft Gripper (Fin-Ray) Hardware CAD Archive

Archived on `2026-12-07` from user-installed hardware CAD files. Placed under `hardware/soft_gripper/` outside `reference/reBotArm_control_py/` so upstream SHA-locked snapshots (`scripts/verify_sources.py`) remain intact.

## Archived Files

| File | Original Source | Product / Role |
|---|---|---|
| `Soft_Gripper_Mount.step` | `/home/knox/下载/Soft_Gripper_Mount (1).step` | `332000196` — finger mount adapter (`10×15 mm` 4×M3 bolt pattern to `cnc_left.STL`) |
| `Soft_Gripper_Finger.step` | `/home/knox/下载/Soft_Gripper_Finger.step` | `332000195` — Fin-Ray flexible finger (`20×14 mm` 3-hole triangle onto mount floor) |
| `1-rail-base-2_3.stp` | `/home/knox/文档/xwechat_files/wxid_fu5zlzzg2qx722_b03e/msg/file/2026-11/1-rail-base-2_3 (1).stp` | `1-RAIL-BASE-2_3` — revised palm rail base |

## Exact Dimensions in `gripper_end` (TCP) Frame

Aligned against `reference/reBotArm_control_py/urdf/RS/meshes/visual/{cnc_left,pla7_green}.STL` (`0.00 mm` hole-pattern match):

- **Mount (`Soft_Gripper_Mount.step`)**:
  - Spans `X_tcp = [-64.81, -22.98] mm`, `Y_tcp = [-34.20, -5.20] mm` (closed `q_prism=0`), `Z_tcp = [-16.75, +16.75] mm` (half-thickness `16.75 mm`).
- **Finger (`Soft_Gripper_Finger.step`)**:
  - Total length: `87.49 mm` (`X_tcp = -58.91 mm` to **`+28.58 mm`**).
  - Tapered thickness along `tool-z`: root half-Z `14.25 mm`, mid `10.79 mm`, tip `7.16 mm`.
  - Closed-zero gap (`q_prism=0`): `3.87 mm` at tip, `8.47 mm` along inner pad.
- **Rail Base (`1-rail-base-2_3.stp`)**:
  - Outer envelope `30.0 × 184.07 × 68.07 mm` (`0.12 mm` median vertex diff vs `pla7_green.STL`), so `PALM_HOUSING_HALF_Z_M = 0.034` and `PALM_HOUSING_BACK_X_M = 0.083` remain accurate.

## 0°–75° Floor-Drop & 2026-12-07 Real-Log Cross-Check

- Across `0°–75°` tilt from vertical, the Fin-Ray tip (`X_tcp = +28.58 mm`, half-Z `7.16 mm`) is the lowest component; `fingertip_beyond_tcp_m = 0.029 m` with `finger_half_thickness_m = 0.008 m` conservatively bounds tip, mount, and palm by `0.4–1.0 mm`.
- Cross-verified against `20261207-123153..123257` depth back-projection (`+28.0..+28.6 mm`) and 6/6 table-contact `err_z = +7.1..+11.2 mm` traces.
- Wrist camera full-open Fin-Ray tips (5-frame median scaled to `1280×720`): `[[491, 425], [847, 425]]`, inner span `~91 mm` (`finger_half_span_m = 0.045 m`).
- `20261207-123318_exit.npz` confirms smooth overshoot to `5.504 rad` with no end-stop collision.

## Official Upstream Reference

- **Upstream Repo**: `https://github.com/Seeed-Projects/reBot-DevArm` (`hardware/reBot_B601_DM/3D_Printed_Parts/Soft_Gripper/`, `Rebot_Arm_description/RS/urdf/ReBot_Arm_RS.urdf`).
- **Official Specs (Seeed Studio Wiki — ReBot Soft Gripper)**:
  - Rigid-flexible coupled kit: rigid PLA mounting base (`Soft_Gripper_Mount.step`, `332000196`) + flexible TPU Fin-Ray fingers printed at 30% spiral infill (`Soft_Gripper_Finger.step`, `332000195`).
  - Passive contour-wrapping deformation up to `80 mm` object width / `600 g` payload, TPU friction coefficient `0.6–0.8`, drop-in compatible with the standard gripper motor and control logic (no extra wiring/pneumatics).
- **Consistent with local `config/default.yaml` updates** (`finger_half_span_m = 0.045 m` / `90 mm` open span, `fingertip_beyond_tcp_m = 0.029 m`, `close_torque = 1.0 Nm`).

## Global 3D Digital Twin Meshes (`hardware/soft_gripper/meshes/`)

- Built by `tools/build_soft_gripper_meshes.py` directly from the 3 CAD STEP/STP files (`0` failed faces, rigid transforms verified to `0.00 mm` hole match):
  - `meshes/rail_base_2_3.stl` (`gripper_end`, replaces `pla7_green.STL`, matte black)
  - `meshes/soft_gripper_left.stl` (`gripper_left`, replaces `pla_left.STL`, matte black mount + Fin-Ray finger)
  - `meshes/soft_gripper_right.stl` (`gripper_right`, replaces `pla_right.STL`, matte black mount + Fin-Ray finger)
- Globally wired into `reference/reBot-DevArm-Grasp/utils/urdf_mesh_assets.py::UrdfMeshAssets(use_soft_gripper=True)` so `teleop_sim_web.py`, `hand_servo_ui.py`, and all URDF WebGL viewers automatically render the installed black Fin-Ray soft gripper without modifying SHA-locked upstream files.
