# 20261201-03 跨会话交接书：2026-12-01 关节零点、夹爪与手眼标定最新基线

- **保存日期**：`2026-12-01`
- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发线：`reference/reBot-DevArm-Grasp/`）
- **基线状态**：硬件 Flash 零点 + 腕部手眼外参 + 折叠归位姿 + 控制配置已全部对齐收口，**零人工硬补偿**。

---

## 1. 机械臂关节零点与夹爪校准（已写入电机 Flash）

| 关节 | 节点 / 型号 | `2026-12-01` 物理校准操作 | 同步配置 `[config/rs_lift_path.json](file:///mnt/rebot/rebotRS/config/rs_lift_path.json)` / `[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)` |
|---|---|---|---|
| **J1 / J2 / J6** | `0x01/0x02/0x06` | 未改动；`132257` 25 帧 6 折交叉验证确认零偏均在 `±0.3°` 内 | `rest`: `[86.30°, +0.10°, ..., -0.40°]` |
| **J3** | `0x03 / rs-06` | 在折叠靠死支架基准上按 `-2.888°` 归零并调用 `store_parameters()` 存 Flash（归零后靠死位 `-0.005°`） | `rest[2] = -0.0034906585 rad`（`-0.20°`） |
| **J4** | `0x04 / rs-00` | 按 `+2.905°` 归零并存 Flash（归零后靠死位 `-2.303°`） | `rest[3] = -0.04019 rad`（`-2.30°`） |
| **J5** | `0x05 / rs-00` | 按 `+0.989° → -0.009°` 归零并存 Flash（消除 `-1.00° ± 0.17°` `6σ` 零偏及 16 把实抓 `-8.16 → -1.82 mm` 偏左） | `rest[4] = +0.01241 rad`（`+0.71°`；无机械限位，失能靠死位 `-1.729°` 属正常） |
| **夹爪 J7** | `0x07 / rs-00` | 零点经只读核验完好；实抓短边 `1.30~1.47 rad`、长边 `3.10~3.20 rad` | [`default.yaml#L177`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L177) `angle_open: 5.408`（实际全开 `0.98 × 5.408 = 5.30 rad`），已同步 [`tests/test_gripper_safety.py`](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py) |

- **退出归位实测**（`14:58~16:38` 4 份 `_exit.npz`）：`rest_settle` 末帧误差 `[0.1, 0.6, 1.4, 1.1, 0.1, 0.1]°`，窗口波动 `0.0°`（断电渐松后 J4 自然轻垂至 `-5.5°` 属正常落座）。
- **RobStride 失能校零铁律（供后续复用）**：失能状态下 `get_state().pos` 会冻结不刷新，必须直接读取 SDO `0x7019`（`mechPos`），`set_zero_position()` 后**必须立即调用 `motor.store_parameters()` 写入 Flash**，否则断电回退。

---

## 2. 腕部相机手眼外参与零软件补偿状态

- **原始采样子集**：[`Log/handeye_fallback/20261201-132257/samples.npz`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/handeye_fallback/20261201-132257/samples.npz)（`collect_handeye_eih.py --poses wide --sdk-distortion` 采 26 帧，剔除第 `0` 帧 `36.7 px` 离群点后取 `25` 帧内点 + 深度桌面平面）。
  - *注意*：桌面打印 ArUco 板实测尺寸 `99 × 101 mm`，仅用纯角点 PnP 会受光轴退化导致 `t_z` 短 `14.4 mm`；必须带深度桌面平面约束联合求解。
- **现行手眼文件**：[`config/calibration/orbbec_gemini2/hand_eye.npz`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/calibration/orbbec_gemini2/hand_eye.npz)
  - `method = ARUCO+DEPTH_PLANE_J5_ZERO`，`n_samples = 25`，`rms_px = 3.3906`，`holdout_cost = 24.22`；
  - `t = [-102.32, +4.61, +106.04] mm`，`rpy_xyz = [-121.20°, +0.68°, -90.08°]`，`det(R) = 1.000000000`（正交误差 `1.8e-15`）；
  - 保留备份：`hand_eye.npz.bak-20261201-aruco-only`、`hand_eye.npz.bak-20261201-pre-j5-zero`。
- **零软件补偿 & 配置一致性**：
  - [`config/default.yaml`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L40-L44)：`hand_eye_compensation_m = {x: 0.0, y: 0.0, z: 0.0}`、`hand_eye_joint_offset_deg = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`、`plane_correction = false`；
  - [`config/rebotarm_rs.yaml`](file:///mnt/rebot/rebotRS/config/rebotarm_rs.yaml) 与 [`reference/reBotArm_control_py/config/rebotarm_rs.yaml`](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/config/rebotarm_rs.yaml) SHA-256 逐字节一致（`309610b1f2dc`，软件关节偏置全 `0.0`）；
  - **腕部内参说明**：[`orbbec_gemini2/intrinsics.npz`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/calibration/orbbec_gemini2/intrinsics.npz) 为旧 `1280×720` 备份；实机开相机由 [`orbbec_gemini2.py#L415-L440`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L415-L440) 从 SDK 实时读取当前分辨率内参，文件内异常 `k1=42.37` 会被 [`L648`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L648) 自动拦截为零畸变，无需改动。
- **校零后实机精度复检**：
  - 双视角叠图 [`Log/handeye_overlap/20261201-144250/report.json`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/handeye_overlap/20261201-144250/report.json)：桌面原始倾角 `0.36° / 0.15°`、法向差 `0.45°`、重叠区桌面高差 `0.29 / 3.56 mm`、桌中方块 3D 错位 `3.97 mm`（`< 5 mm` 绿灯；整图 `WARN 7.18 mm` 仅受桌边外围杂物占比 `68%` 影响）；
  - 校后实抓 [`144601`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261201-144601_orange_rectangular_block/info.json)：`oneshot-2d` 横向对中误差 `tool_y = +0.4 mm`。

---

## 3. 同日代码修复与后续注意事项

1. **已修远距抓后卡死不回 `ready`（`145514`）**：
   - [`utils/safe_exit.py::_feasible_lift6d`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L275-L359) 新增向后兼容 `allow_pullback=False`（`grasp_flow.py` 传入 `True` + `pre6d`）：直上不可达时先按「径向微后撤 + 抬升（`dr=15~40 mm, dz=30~60 mm`）」与「沿 `pose6d → pre6d` 后退（`dz ≥ 30 mm`）」两级回退，并以中点+终点两段 IK 护桌；
   - [`utils/live_ui.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L555-L567) 与 [`utils/grasp_flow.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1273-L1310) 补齐冻结画面顶层 `HELD LOW: press G=ready | U=open | Q=quit` 提示与终端按键提示；[`tests/test_attitude_select.py`](file:///mnt/rebot/rebotRS/tests/test_attitude_select.py#L1029-L1173) 新增 `PostGraspPullbackLiftTests`（含真实 `RS URDF` 对 `145514` 回归验证），5 套定向 `pytest` `230 passed`，`verify_sources.py` 退出码 `0`。
2. **若后续启用 `--global-cam`**：[`config/calibration/insta360/bridge_extrinsics.npz`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/calibration/insta360/bridge_extrinsics.npz) 仍为 `2026-11-27 12:51:54` 旧基准；开启 `--global-cam` 前摆 ArUco 板按 `B` 键约 3 秒重借桥即可同步今天的新基准。
3. **已知待优化现象**：当长方体长边正对机械臂（`ang ≈ 70°~110°`）时，`steepest|short` 受「进给方向必须垂直开合轴」限制常 `no_ik` 被拒，被迫选 `axis=long` 夹 `64~70 mm` 长边，余量窄且楔形指尖易捏到前角弹飞（[`144413`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261201-144413_orange_rectangular_block/info.json) / [`144601`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261201-144601_orange_rectangular_block/info.json)）。
