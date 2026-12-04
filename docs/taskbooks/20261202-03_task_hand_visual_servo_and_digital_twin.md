# 任务书 `20261202-03`：纯 3D 视觉腕部追手伺服、连续随动夹爪与 1:1 实体 3D 数字孪生（Rev.1）

> **Rev.1（合入 Opus 交叉复核 3 项阻塞修正 + 4 项安全补强 + 7 项源码事实纠偏）**
> 本任务书构建一套**纯几何/3D 视觉驱动（零强化学习、零 VLA、零模型训练）**的实时人手追踪交互与 1:1 数字孪生演示系统：保留腕部 Gemini 305（Eye-in-Hand），以**相机光轴**对准人手心并反推 TCP 目标姿态，同时守住指尖防碰人手安全距；夹爪随手部张合无级位置跟随（持物 `HOLDING` 态硬锁死拒绝松爪）；在原有 `scene_3d` WebGL2 底座上增量叠加 **1:1 官方多色 URDF/STL 实体机械臂渲染**，并支持 `--sim-only` 不上电静止相机视角预演。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息、排期关系与本机实测基线

| 项 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 主线定位与串行关系 | 本单定位为**纯视觉实时交互演示与 3D 数字孪生支线**，**不是 VLA 采数工具**（VLA 采数主线为 `20261202-02` 抓取流与后续 `StarArm102` 主臂遥操作——建议顺延编号 `20261202-04`）。因本单与 `20261202-02` 共同触及 `grasp_driver.py`、`config/default.yaml`、`scripts/verify_sources.py`，**必须在 `20261202-02` 之上串行实施** |
| 官方 URDF 与多色 STL 资产 | [ReBot_Arm_RS.urdf](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf)：实核 **`10` links / `9` joints / `25` 个 `<visual>` 唯一 STL**（`34.92 MB`，含 `meshes/visual/*.STL` 与 `meshes/shared/*.STL`；整个 `meshes/` 含碰撞体全目录 `63.39 MB`；DM 版才是 `34` 个 `<visual>`） |
| 腕部手眼实测几何 | `config/calibration/orbbec_gemini2/hand_eye.npz`（`2026-12-01` `ARUCO+DEPTH_PLANE_J5_ZERO`）：`cam_z_in_tcp = [0.8554, 0.005, -0.518]`，与 `tool_x` 夹角 **`31.20°`**，`t = [-102.32, +4.61, +106.04] mm` |
| 主控强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（`cv2 4.10.0` + `numpy 2.5.4` + `pinocchio 4.1.0`；缺失 `google/protobuf/absl/flatbuffers/sounddevice/mediapipe`——**本单零改动 `rebot` 环境**） |
| 隔离手部推理环境（`T0` 新建） | `/home/knox/miniforge3/envs/rebot-hand/bin/python`（独立 conda 环境跑 `mediapipe==1.2.3` Tasks API + `127.0.0.1:8769` 本地回环微服） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |

### 0.2 架构与语言边界裁决

1. **零改动 C++ / 零改动 Rust / 零改动 `scripts/main.py`（现 `1015` 行）与 `orbbec_gemini2.py`**：
   - 本单**零修改 `cpp_core/`、`rust_core/`、`scripts/main.py`、`drivers/camera/orbbec_gemini2.py`**（执行前后 `sha256sum` 零增量为硬门禁），严格遵守 [ARCHITECTURE.md §3/§3b](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L55-L86)「C++/Rust 准入六条」。
   - 直接零改动复用 C++ 现成能力：
     - **实时 IK 与防撞校验**：`IkPlannerCore.solve_ik_checked`、`check_points_batch`、`fk`、`margin_deg`、`task_sv_min`（[ik_planner_core.hpp#L197-L236](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L197-L236)）；
     - **500 Hz 原子热切与柔刹**：`RtStreamFacade.eval_state_at`、`schedule_swap`、`cancel_pending`、`load`、`cut`（[rt_backend.py#L64-L152](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L64-L152)、[bindings_rt.cpp#L413-L437](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L413-L437)）；
     - **眼在手上硬件曝光时间对齐**：`RtLoopCore.lookup_q_meas(t_exp_mono)`（[bindings_rt.cpp#L459-L466](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L459-L466)）。
2. **`mediapipe` 环境完全隔离（镜像 `20261202-01` 隔离 VLA 范式）**：
   - `rebot` 环境缺少 `google.protobuf`、`absl`、`flatbuffers`、`sounddevice`、`mediapipe`，且 `pip install mediapipe==1.2.3` 会强拉 `opencv-contrib-python-5.1.0.95` 风险覆盖主控 `cv2 4.10.0`。
   - **裁决**：新建独立轻量环境 `rebot-hand`，正常 `pip install mediapipe==1.2.3`（零 `--no-deps` hack，**零动主控 `rebot` 环境任何包**），以独立进程 `tools/hand_landmark_server.py` 仅使用 Tasks API（`mp.tasks.vision.HandLandmarker`，彻底弃用 `mp.solutions`）在 `127.0.0.1:8769` 提供 21 点轻量检测（回环额外延迟仅 `~3~5 ms`）。主控 `rebot` 侧仅保留标准 HTTP 客户端与可注入测试桩。
3. **1:1 官方多色 URDF/STL 渲染复用 `scene_3d`（改，不要复制）**：
   - **不另写一套独立 WebGL2 骨架与 HTTP 解析框架**！[scene_3d/app.js](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/web_assets/scene_3d/app.js) 已经是 WebGL2，且 [scene_3d_ref.py#L1177](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L1177) `build_robot_visual_state` 已算出 FK link 链、双指和相机盒。
   - **裁决**：原地微扩 L1 `scene_3d_ref.py:1177` `build_robot_visual_state(..., gripper_open_m=0.0, include_link_poses=False)`（用 Pinocchio 8-DOF 输出 10 个 link 的世界位姿 `(xyz, quat)`）；新增 L3 `utils/urdf_mesh_assets.py` + 共享前端 `utils/web_assets/scene_3d/urdf_robot.js`；L4 `utils/hand_servo_ui.py` 与 `web_assets/hand_servo/` 直接复用 `http_ui_base.py`、`scene_3d` 轨道/投影逻辑与 `urdf_robot.js`。
4. **L0~L5 架构分层、人工 `tools/` AST 门禁与登记三件套**：
   - **L1**：微扩 `utils/scene_3d_ref.py`（`include_link_poses=False` 默认关闭）；
   - **L2**：微扩 `drivers/robot/grasp_driver.py`（`20261202-02` 已在 `L1789` 落地只读 `get_gripper_position() -> rad` 与 `L1802` `get_gripper_snapshot()`，**T2 不重复定义**，仅新增安全门控异步接口 `set_gripper_opening_async`）；
   - **L3**：新增 `utils/urdf_mesh_assets.py`、`utils/hand_servo_core.py`（仅依赖 L0~L3：`camera_utils.compose_cam_to_base_transform`、`continuous_obs` 硬件时间戳口径、`scene_3d_ref.backproject_pixels`、`base_frame_grasp` 底板下界；同步登记 `ARCHITECTURE.md` L3 与 `LAYER_MODULES[3]`）；
   - **L4**：新增 `utils/hand_servo_ui.py`、`utils/hand_servo_flow.py`、`utils/web_assets/scene_3d/urdf_robot.js`、`utils/web_assets/hand_servo/*`（同步登记 `ARCHITECTURE.md` L4 与 `LAYER_MODULES[4]`）；
   - **L5**：新增 `tools/hand_landmark_server.py`、`tools/hand_servo_live.py`、`tests/test_hand_visual_servo.py`。**由于 `test_layering.py` 与 `test_scripts_layout.py` 均不扫描根 `tools/`**，在 `tests/test_hand_visual_servo.py` 内置 **AST 静态导入门禁**，强制检查 `tools/hand_*` 只允许导入白名单分层接口、严禁 `rebot-hand` 依赖渗入 `rebot`、`FROZEN_EXCEPTIONS` 零新增。

### 0.3 严禁触碰清单、人机交互物理安全底线与默认回退边界

1. **⛔ 严禁触碰清单**：
   - 严禁修改 `cpp_core/`、`rust_core/`、10 个上游锁定快照、`scripts/main.py`、`drivers/camera/orbbec_gemini2.py`、`utils/estop.py`、`utils/safe_exit.py`、`utils/teach_lock.py`、`utils/grasp_flow.py`、`utils/live_loop.py`、`tests/test_gripper_safety.py`；
   - 严禁触碰 [grasp_driver.py#L1464-L1642](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1464-L1642) `gripper_tick`、`_STATE_CLOSING`、`_STATE_HOLDING` 与四道防失零护栏；**`HOLDING` 或 `CLOSING` 状态严格禁止任何连续开度写回与模式切换**（防半空松爪）；
   - 严禁触碰主控 `rebot` 环境已有 Python 包；严禁污染 `yolo.custom_classes` 或改动既有抓取/放置参数。
2. **⛔ 默认关闭与上电前 fail-closed**：
   - `config/default.yaml` 文末新增 `hand_servo:` 段且默认 `enabled: false`；
   - `--live` 模式必须满足：`--no-estop` 禁止、`rt_backend == "cpp"`、`planner_backend == "cpp"`、`hand_eye.npz` 有效、`HandServoConfig` 合法、`hand_landmark_server` 健康探活通过；任一不满足**上电前 `exit 2` fail-closed**。
3. **⛔ Eye-in-Hand 人机安全完整规则**：
   - **光轴居中 + 独立指尖防碰保护**：手落在相机光轴正前方 `d_cam ∈ [0.28, 0.55] m`（默认 `0.34 m`），同时独立校验指尖/TCP 距人手心 `>= min_tip_hand_dist_m`（默认 `0.20 m`，硬下界 `0.18 m`，纯粹为防指尖碰伤人手——相机在 TCP 后上方，手离相机天然 `>= 0.28 m`）；
   - **末端笛卡尔限速 + 关节限速双锁**：强制 `max_tcp_vel_m_s <= 0.25 m/s`（硬上限 `0.35 m/s`，Stage B 默认 `0.15 m/s`），五次衔接块时长取关节限速与笛卡尔距离除以 `max_tcp_vel_m_s` 的上界；
   - **抗 J1 Stribeck 粘滑**：`j1_deadzone_deg = 2.5°`（小偏差锁住 J1 避免 50 ms 微步进反复落入 4 Hz 粘滑锯齿），超死区果断越过低速粘滞区（结合 `j1_lead` 参数），并在 Stage B 强制录 `motion_trace` 核查 J1 跟踪误差；
   - **`CLAMPED` 边界冻结防侧滑**：当目标触及 `r_min` / `z_floor` / `min_tip_hand_dist` 任一边界且手继续逼近时，进入 `CLAMPED` **原地刚性保持（不沿边界横向滑行）**，直至手退回安全区滞回带（`+15 mm`）；
   - **丢手后双门槛安全重捕获**：`LOST`（`> 0.25 s`）立即 `stream.cut(now, 0.25)` 柔刹保位且冻结夹爪；恢复 `TRACKING` 需**连续 `reacquire_frames = 5` 帧稳定检出（帧间 `< 25 mm`）**且首段用低速软启动（`reacquire_vel_scale = 0.25`），杜绝画面突现旁人手掌时机械臂猛扑；
   - **未标定 `camera_bracket` / `jaw_margin_m` 保守底板**：复用 [base_frame_grasp.py#L1032-L1063](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1032-L1063) `fingertip_floor_drop_m` + `palm_housing_floor_drop_m` 与 C++ `check_points_batch`，锁定 `z_tcp >= table_z + max(tip_drop, palm_drop) + 0.04 m` 且相机光心离桌 `>= 0.08 m`。

---

## 一、现状痛点与量化依据（Rev.1 核实版）

### 1.1 复核核实的问题与缺口清单

| 编号 | 核实后的痛点 / 阻塞点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1（阻塞）** | 🔴 `rebot` 缺失 `google/protobuf/absl/flatbuffers/sounddevice`，`--no-deps` 强装会导入失败；直接安装又覆盖 `cv2 4.10.0` | `rebot` 实测缺上述全部依赖；`pip index versions mediapipe` 有 `1.2.3`，`--dry-run` 会安装 `opencv-contrib-python-5.1.0.95`；`mp.solutions` 已弃用须纯用 Tasks API | **T0** |
| **P2（阻塞）** | 🔴 原以 `tool_x` 瞄准手掌导致严重偏心易出画 + `atan2` 笔误 + 自写 `FK@T_he` | 实测 `hand_eye.npz`：`cam_z_in_tcp = [0.8554, 0.005, -0.518]` 与 `tool_x` 夹角 **`31.20°`**，`t=[-102.32, +4.61, +106.04] mm`；`tool_x` 瞄准会偏离光轴 **`13.03°~19.30°`**；正变换须复用 [camera_utils.py#L49](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/camera_utils.py#L49) | **T1** |
| **P3（阻塞）** | 🔴 `--sim-only` 断电读不到编码器，若拿 `q_sim` 反算相机位姿会形成跑飞正反馈 | 虚拟臂一动导致 `T_cam2base` 跟着变，反算出手移动进而继续追随导致发散；`--sim-only` 必须锁定静止观测相机位姿（默认 `rs_lift_path.json#L158` `home`/`ready` 位） | **T1, T4** |
| **P4（安全）** | 🔴 原仅依赖 `t_mono_arrival` + 无 J1 死区 + 缺笛卡尔限速 + `CLAMPED` 缺防侧滑 + `LOST` 无重捕获门槛 + `HOLDING` 切模式会松爪 | 硬件曝光时间戳已在 [continuous_obs.py#L458-L470](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L458-L470) 实现；50 ms 慢微动停-启正好落入 J1 Stribeck 4 Hz 锯齿区；[grasp_driver.py#L1538-L1553](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1538-L1553) `_set_position_target` 会把 `_STATE_HOLDING` 切回 `_STATE_POSITION` | **T1, T2** |
| **P5（复用）** | 🟡 原计划另起 WebGL2 骨架且重复加 `get_gripper_position`，与 `scene_3d`、`02` 存在重复与串行依赖 | [scene_3d/app.js](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/web_assets/scene_3d/app.js) 已有 WebGL2；[scene_3d_ref.py#L1177](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L1177) 已算 FK 链；`20261202-02` 已于 [grasp_driver.py#L1789](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1789) 落地 `get_gripper_position()`（`rad`） | **T2, T3, T5** |

### 1.2 修正后的 Eye-in-Hand 光轴对准几何与 `--sim-only` 隔离对比图

```text
  [修正前 ❌：用 tool_x 瞄手]              [Rev.1 修正后 ✅：用相机光轴 cam_z 定义 T_cam_goal]

     TCP ───tool_x────► 🖐️                      TCP ···(反推 T_tcp_goal = T_comp⁻¹·T_cam_goal·T_he⁻¹)
      \                                         /  ╲  校验指尖距手 >= 0.20 m (>=0.18m 硬防碰下界)
       ╲ 31.2°                                 📷 ═══cam_z══► 🖐️ 手正居画面中心 (d_cam = 0.34 m)
        📷 (手偏出画 13°~19°!)                  (手抬头移动也不会丢出视野)

  [真机模式 --live]                        [预演模式 --sim-only]
   t_exp ← hardware color_global_ts_us      q_cam_fixed ← rs_lift_path.json "home" (静止不动!)
   q_cam ← RtLoopCore.lookup_q_meas(t_exp)  T_cam2base  ← compose_cam_to_base_transform(FK(q_cam_fixed))
   T_cam2base ← compose_cam_to_base(...)    (严禁使用 q_sim 回算相机位姿 → 彻底切断正反馈跑飞!)
```

---

## 二、分项实施规范（`T0 ~ T5`）

### `T0`：独立隔离环境 `rebot-hand` 与回环手部推理微服 `tools/hand_landmark_server.py`（`~130 行`，零改动 `rebot`）

- **环境建设（不触碰主控 `rebot` 任何包）**：
  ```bash
  /home/knox/miniforge3/bin/conda create -y -n rebot-hand python=3.12
  /home/knox/miniforge3/envs/rebot-hand/bin/python -m pip install "mediapipe==1.2.3" "numpy<3"
  ```
  - 下载官方 Tasks 模型 `hand_landmarker.task`（`~7.5 MB`）至 `/mnt/rebot/vla_cache/mediapipe/hand_landmarker.task`（支持本地路径校验 fail-closed）；
  - 跑独立验收：`rebot-hand` 导入 `mediapipe.tasks.vision.HandLandmarker` 成功，且主控 `rebot` 仍保持 `cv2 4.10.0 / numpy 2.5.4 / pinocchio 4.1.0` 原封不动。
- **独立检测微服 `tools/hand_landmark_server.py`**：
  - 仅使用 MediaPipe **Tasks API**（`mp.tasks.vision.HandLandmarker` + `BaseOptions` + `HandLandmarkerOptions`，彻底删除 `mp.solutions` 兼容逻辑）；
  - 监听 `127.0.0.1:8769`（配置键 `hand_servo.landmark_url`）：
    - `GET /health`：返回模型路径、就绪状态与单帧推理均值耗时；
    - `POST /detect`：接收 JPEG/PNG 二进制或 multipart/raw BGR 帧（仅回环 `<1 ms` 传输，总额外延迟 `~3~5 ms`），返回 JSON：`{"detected": bool, "landmarks_norm": [[x,y,z]*21], "handedness": str, "score": float, "infer_ms": float}`。
  - **可选同机延迟对比**：不走外网、只绑 `127.0.0.1`，主控断连或微服未起时上电前 `GET /health` fail-closed 直接 `exit 2`。

---

### `T1`：L3 `utils/hand_servo_core.py`（光轴目标几何、硬件时间戳、J1 死区、One-Euro 与完备护栏）（`~380 行`）

- **目标文件**：新增 L3 `reference/reBot-DevArm-Grasp/utils/hand_servo_core.py`（只依赖 L0~L3：`camera_utils.compose_cam_to_base_transform`、`continuous_obs` 时间戳口径、`scene_3d_ref.backproject_pixels`、`base_frame_grasp.fingertip_floor_drop_m`/`palm_housing_floor_drop_m`）。
- **核心改动**：
  1. **`HandServoConfig` + `parse_hand_servo_config(raw)`**（`bool`/`NaN/Inf`/越界全 fail-closed）：
     - `enabled: bool = False`、`ui_port: int = 8768`、`landmark_url: str = "http://127.0.0.1:8769"`、`model_path: str = "/mnt/rebot/vla_cache/mediapipe/hand_landmarker.task"`；
     - `cam_keep_distance_m: float = 0.34`（相机光心距手，范围 `[0.28, 0.55]`）、`min_tip_hand_dist_m: float = 0.20`（指尖/TCP 距人手防碰硬约束，下界 `0.18`）；
     - `look_pitch_deg: float = 15.0`（光轴俯仰角 `[-10.0, 50.0]`）、`enable_roll_follow: bool = False`、`max_roll_deg: float = 60.0`；
     - `j1_deadzone_deg: float = 2.5`（`[0.0, 8.0]`，防 J1 Stribeck 低速粘滑锯齿）、`j1_min_active_vel_rad_s: float = 0.45`（参考 `j1_lead` 越过粘滞区）；
     - `max_tcp_vel_m_s: float = 0.25`（硬上限 `0.35 m/s`）、`vel_scale: float = 0.45`（`[0.10, 0.90]`）；
     - `workspace_r_min_m: float = 0.18`、`workspace_r_max_m: float = 0.56`、`workspace_z_max_m: float = 0.52`、`floor_extra_margin_m: float = 0.04`、`camera_min_z_m: float = 0.08`、`clamp_hysteresis_m: float = 0.015`；
     - `lost_timeout_s: float = 0.25`、`reacquire_frames: int = 5`、`reacquire_stable_m: float = 0.025`、`reacquire_vel_scale: float = 0.25`、`max_target_jump_m: float = 0.15`；
     - `deadzone_pos_m: float = 0.004`、`deadzone_grip_m: float = 0.002`、`retarget_hz: float = 20.0`、`swap_lead_s: float = 0.025`、`chunk_horizon_s: float = 0.30`、`extra_cam_latency_ms: float = 0.0`；
     - `sim_cam_pose: str | list[float] = "ready"`（`--sim-only` 静止相机位姿，默认解析 `config/rs_lift_path.json` `home`）。
  2. **复用硬件曝光时间戳口径**（对齐 [continuous_obs.py#L458-L470](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L458-L470)）：
     - 新增共享/复用函数 `estimate_cam_exposure_mono(meta, mono_minus_wall)`：优先 `color_global_ts_us * 1e-6 + off`，退而 `color_sys_ts_us * 1e-6 + off - 0.0135`；无有效硬件时间戳当帧直接拒收（绝不用 `t_mono_arrival` 替代）；
     - 所有手眼合成统一调用 [camera_utils.py#L49](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/camera_utils.py#L49) `compose_cam_to_base_transform(T_tcp2base, T_hand_eye, cfg)`（带 `hand_eye_compensation_m`）。
  3. **`LoopbackHandDetector` & `SyntheticHandDetector`**：
     - `LoopbackHandDetector` 经本地 HTTP `POST /detect` 调 `rebot-hand` 微服（持久化 `http.client.HTTPConnection` 长连接降低握手延迟），内置健康探活与超时保护；`SyntheticHandDetector` 供离线测试与 `--selftest` 使用。
  4. **`extract_hand_3d_features`**：
     - 掌心 5 点（`#0,#5,#9,#13,#17`）有效深度盘中值（MAD 除飞点）→ `backproject_pixels` → `T_cam2base @ p_hand_cam`；尺度无关捏合+握拳比映射到 `grip_open_m ∈ [0.0, 0.086]`；`OneEuroFilter` 平滑 `p_hand_base` 与 `open_ratio`。
  5. **`EyeInHandTargetMapper`（相机光轴居中目标 + 反推 TCP + 全状态机）**：
     - 状态枚举：`PAUSED / TRACKING / LOST / CLAMPED / ESTOP`；
     - **失手与 5 帧重捕获**：丢手 `> lost_timeout_s` 切 `LOST` 并清空历史稳定缓冲；重新看到手须连续满足 `reacquire_frames`（`5` 帧）帧间位移 `< reacquire_stable_m`，恢复首帧打标 `reacquiring=True` 启用低速 `reacquire_vel_scale`，彻底杜绝旁人手入画突扑；
     - **光轴居中计算 `T_cam_goal` 再反推 `T_tcp_goal`**：
       - `hx, hy = p_hand_base[0], p_hand_base[1]`，修正 **`yaw = math.atan2(hy, hx)`**（指向手掌水平方位）；
       - 相机坐标系约定（`cam_z` 为前向光轴、`cam_y` 向下、`cam_x` 向右）：构造使 **`T_cam_goal[:3, 2]`（光轴）精确指向 `p_hand_base`** 且离手 `cam_keep_distance_m` 的 `T_cam_goal`；
       - 反推 `T_tcp_goal = np.linalg.inv(T_comp) @ T_cam_goal @ np.linalg.inv(T_hand_eye)`；
       - **独立人手防碰校验**：若 `||T_tcp_goal[:3, 3] - p_hand_base|| < min_tip_hand_dist_m`，沿相机视线方向增补退距 `Δd` 重算 `T_cam_goal` 与 `T_tcp_goal` 直到满足指尖防碰距离；
     - **`CLAMPED` 边界冻结**：检验球壳 `r ∈ [r_min, r_max]`、`z <= z_max` 与底板硬下界 `z_tcp >= table_z + max(fingertip_floor_drop_m, palm_housing_floor_drop_m) + floor_extra_margin_m` 及 `T_cam_goal[2,3] >= table_z + camera_min_z_m`；越界进入 `CLAMPED`，**锁定并原样复用上次安全位姿（不沿边界侧滑）**，直到手退回滞回带内部；
     - **J1 死区防粘滑**：校验目标关联姿态或 `q_goal[0]`，若 `|q_goal[0] - q_cur[0]| < rad(j1_deadzone_deg)`，冻结 `q_goal[0] = q_cur[0]`（只调 J2~J6），避免 J1 反复 50 ms 微起停进入 Stribeck 4 Hz 震荡区。
  6. **`plan_hand_servo_quintic_chunk(..., max_tcp_vel_m_s, ...)`**：
     - 在关节限速基础上同时约束等效笛卡尔线位移速度 `<= max_tcp_vel_m_s`，超 J1 死区移动时校验 J1 峰值速度跨过 `j1_min_active_vel_rad_s`；保持 C² 连续与末态 `v=0, a=0`。

---

### `T2`：L2 `grasp_driver.py` 防半空松爪连续夹爪接口 + `default.yaml` 默认关闭配置（`~45 行`）

- **前置依赖**：串行接在 `20261202-02` 已落盘的 `get_gripper_position()`（[L1789](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1789)，单位 `rad`）与 `get_gripper_snapshot()`（[L1802](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1802)）之后，**不重复实现这两个只读函数**。
- **具体改动**：
  1. 在 [grasp_driver.py#L1700](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1700) 附近新增 `set_gripper_opening_async(self, distance_m: float, *, allow_release_holding: bool = False) -> Optional[float]`：
     - 先调 `self._ensure_running()`、`self._estop_check()`、`self._gripper_ready_check()`；
     - 在 `with self._state_lock:` 下硬保护：**若 `self._state in (self._STATE_HOLDING, self._STATE_CLOSING)` 且 `not allow_release_holding`，直接返回 `None`（绝不从 `HOLDING` 切回 `_STATE_POSITION` 导致半空松爪！）**；
     - 否则调用 `target = self.opening_to_angle(float(distance_m))` 与现有 `self._set_position_target(target)`（复用既有 `max_rate_rad_s: 7.5` 斜坡、`open_vel_ff: true` 与 `[_open_lo, _open_hi]` 硬裁剪），无 stdout 刷屏，返回 `target`。
  2. `config/default.yaml` 文末新增 `hand_servo:` 段（`enabled: false` 及 `T1` 全部默认值），不动生产段一行。

---

### `T3`：复用 `scene_3d` 底座叠加 1:1 官方多色 URDF/STL 实体机械臂渲染（`~480 行`）

- **复用策略（改，不要复制）**：
  1. **L1 [scene_3d_ref.py#L1177](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L1177) `build_robot_visual_state`**：
     - 仅新增可选关键字参数 `gripper_open_m: float = 0.0, include_link_poses: bool = False`（默认 `False`，已有调用方与输出格式 **100% 不变**）；
     - 当 `include_link_poses=True` 时，用 Pinocchio 8-DOF 模型 `q8 = [q6, +0.5*grip, +0.5*grip]` 一次算齐 URDF 全部 `10` 个 link（`base_link`, `link1..link6`, `gripper_base`, `gripper_left`, `gripper_right`）的世界位姿 `[px, py, pz, qx, qy, qz, qw]`。
  2. **L3 新增共享模块 `utils/urdf_mesh_assets.py`**：
     - 解析 [ReBot_Arm_RS.urdf](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf) 的 10 links / 25 个 `<visual>`（提取 `link_name`、`mesh_id`、`origin_mat4`、`rgba`），提供白名单防穿越路径校验读取 25 个二进制 `.STL`（`34.92 MB`）。
  3. **L4 共享前端 `utils/web_assets/scene_3d/urdf_robot.js` + `utils/hand_servo_ui.py` + `utils/web_assets/hand_servo/*`**：
     - `urdf_robot.js` 封装二进制 STL 解析、GPU VBO 缓存、双面 Phong + 半球环境光着色器（**供 `scene_3d` 与 `hand_servo` 共用**，按 `link_poses` 乘局部 `origin_mat4` 精确渲染官方荧光绿/碳黑/银色 CNC 实体模型与左右夹爪实时开合）；
     - `hand_servo_ui.py` 复用 [http_ui_base.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/http_ui_base.py#L1-L93)（仅绑 `127.0.0.1`，POST 带随机 `X-Token` + `is_local_origin`）：
       - `GET /api/urdf_manifest`、`GET /api/stl/<mesh_id>`、`GET /api/state`、`GET /api/cam.jpg`、`POST /api/control`；
       - `POST /api/control` 校验夹爪模式切换：**当 `snap["state"] == "HOLDING"`（或 `"CLOSING"`）时拒绝 `grasp_toggle -> continuous` 切换并返回 `409 Conflict`**（须先通过独立明确 `release` 确认释放）；
     - `web_assets/hand_servo/` 复用 `scene_3d` 轨道相机/投影矩阵/棋盘格与 `urdf_robot.js`，构建左侧 `75%` 大画幅 3D 实体窗口（蓝灰棋盘格 + 可达圆环 + 3D 21 点手骨架 + 光轴指示球）与右侧 `25%` 腕部相机叠图及控制面板。

---

### `T4`：L4 `utils/hand_servo_flow.py` 实时伺服编排 + L5 `tools/hand_servo_live.py` 独立入口（`~300 行`）

- **`SimArmMirror`（`--sim-only` 零正反馈预演核心）**：
  - 不初始化电机/CAN；读取 `hand_servo.sim_cam_pose`（默认 `rs_lift_path.json` `home` 静止位 `q_cam_fixed`）固定计算 `T_cam2base_fixed = compose_cam_to_base_transform(FK(q_cam_fixed), T_hand_eye, cfg)`；
  - 虚拟臂 `q_sim` 起始也设在 `q_cam_fixed`，只通过 `build_robot_visual_state(..., include_link_poses=True)` 推向左侧 3D 数字孪生，**感知计算绝对不读取 `q_sim`**，彻底切断正反馈；支持 `--sim-only --selftest` 全离线合成手部闭环验证。
- **`LiveHandServoRunner`（`--live` 真机闭环核心）**：
  - 上电前门禁：`--no-estop` 禁止、`rt_backend=="cpp"`、`planner_backend=="cpp"`、`hand_eye.npz` 有效、`hand_landmark_server /health` 200 OK；
  - 上电先走 `_move_ready` 至安全观测位并开启 `motion_trace` 录制（供 Stage B 审计 J1 锯齿与 `dt_ms`），默认处于 `PAUSED` 待人工点击「开始追踪」；
  - 20~25 Hz 跟踪主环：`cam.get_latest_frame()` → `estimate_cam_exposure_mono`（硬件时间戳，无硬件时间戳拒帧）→ `rt_core.lookup_q_meas(t_exp - extra)` → `compose_cam_to_base_transform` → `LoopbackHandDetector` + `extract_hand_3d_features` → `EyeInHandTargetMapper` → 若 `LOST/PAUSED/CLAMPED` 则 `stream.cut`（`CLAMPED` 保位不侧滑，夹爪冻结）→ C++ `solve_ik_checked` + `task_sv_min` + `check_points_batch` → 应用 J1 死区锁轴 → 五次 C² 块（同时受 `max_tcp_vel_m_s` 与关节限速限制）→ `schedule_swap` / `load` → 若夹爪 `continuous` 且非 `HOLDING/CLOSING` 调 `set_gripper_opening_async`；
  - 退场严格经 `EStopAbort` / `safe_exit` 折叠下电并关闭 UI 与相机。
- **L5 独立入口 `tools/hand_servo_live.py` & 独立微服 `tools/hand_landmark_server.py`**：
  - 支持 `--sim-only`（默认）、`--sim-cam-pose`、`--live`、`--port`、`--landmark-url`、`--vel-scale`、`--tcp-vel`、`--cam-dist`、`--roll`、`--selftest`。

---

### `T5`：全离线单测（含 `tools/` AST 分层门禁）与登记三件套（`~310 行`）

- 新增 `tests/test_hand_visual_servo.py`，新增覆盖以下 Rev.1 核心断言：
  1. **配置、CLI 与工具分层 AST 门禁**：`default.yaml` `hand_servo.enabled is False`；`--live --no-estop` 与 `--sim-only --live` 上电前 `exit 2`；**AST 静态扫描 `tools/hand_servo_live.py` 与 `tools/hand_landmark_server.py`**，断言允许层合规且主控侧零导入 `mediapipe`/`sounddevice`；
  2. **光轴目标与外参合成验证**：代入实测 `hand_eye.npz`（`31.20°` 偏移）求解 `T_tcp_goal`，正算回 `T_cam_actual = compose_cam_to_base_transform(FK_tcp, T_he, cfg)`，断言人手心准确落在相机光轴 `<= 0.5°` 中心，且指尖距手 `>= min_tip_hand_dist_m`（`0.20 m`）；
  3. **`--sim-only` 零跑飞验证**：即使虚拟机械臂 `q_sim` 连续跟踪运动 20 步，感知输出的 `p_hand_base` 对静止手保持恒定（`< 1e-6 m` 零漂移正反馈）；
  4. **硬件时间戳、J1 死区与全安全状态机**：`estimate_cam_exposure_mono` 严格复现 `continuous_obs` `color_global_ts_us` 与 `-13.5 ms` 回退规则、缺时间戳拒帧；`J1 < 2.5°` 锁定、`max_tcp_vel_m_s` 限速生效、`CLAMPED` 边界连续贴近不侧滑、`LOST` 后须满 `5` 帧稳定才切回 `TRACKING`（首帧低速）；
  5. **`HOLDING` 防半空松爪**：`GraspDriver._state = _STATE_HOLDING` 时调 `set_gripper_opening_async` 返回 `None` 且 `_state` 保持 `_STATE_HOLDING` 不变；UI `POST /api/control` 切回 `continuous` 返回 `409 Conflict`；
  6. **URDF/STL 与复用 `build_robot_visual_state` 验证**：真实解析 `ReBot_Arm_RS.urdf`（`10` links / `25` `<visual>` STL 全存在），`include_link_poses=True` 产出 10 个有限 link 位姿，`include_link_poses=False` 与旧版输出键集合逐键一致；跑通 `tools/hand_servo_live.py --selftest`。
- 同步更新：
  - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)（L1 微扩标注、L3 `urdf_mesh_assets`/`hand_servo_core`、L4 `hand_servo_ui`/`hand_servo_flow`、开关矩阵 `hand_servo.enabled`）；
  - [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py)（`LAYER_MODULES[3]`、`LAYER_MODULES[4]`；**`FROZEN_EXCEPTIONS` 零新增**）；
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) `ALLOWED_LOCAL_MODS`（`config/default.yaml`、`drivers/robot/grasp_driver.py` 补 `20261202-03 Rev.1` 注释）；
  - [docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线零真机依赖，全部必过）

```bash
set -euo pipefail
PY=/home/knox/miniforge3/envs/rebot/bin/python
PY_HAND=/home/knox/miniforge3/envs/rebot-hand/bin/python
ROOT=/mnt/rebot/rebotRS
DEV=$ROOT/reference/reBot-DevArm-Grasp

# 0. 记录严禁改动资产快照
find "$DEV/cpp_core" "$DEV/rust_core" -type f \( -name '*.hpp' -o -name '*.cpp' -o -name '*.rs' -o -name '*.py' \) \
  | sort | xargs sha256sum > /tmp/task_20261202_03_frozen_before.sha256
sha256sum "$DEV/scripts/main.py" "$DEV/drivers/camera/orbbec_gemini2.py" >> /tmp/task_20261202_03_frozen_before.sha256

# 1. 双环境依赖隔离硬断言
"$PY" -c "import cv2, numpy, pinocchio; assert cv2.__version__.startswith('4.10'); assert numpy.__version__.startswith('2.5'); print('REBOT_MAIN_INTACT_OK')"
"$PY_HAND" -c "import mediapipe as mp; from mediapipe.tasks.python import vision; print('REBOT_HAND_ISOLATED_OK', mp.__version__)"

# 2. 语法编译校验
"$PY" -m py_compile \
  "$DEV/utils/scene_3d_ref.py" \
  "$DEV/drivers/robot/grasp_driver.py" \
  "$DEV/utils/urdf_mesh_assets.py" \
  "$DEV/utils/hand_servo_core.py" \
  "$DEV/utils/hand_servo_ui.py" \
  "$DEV/utils/hand_servo_flow.py" \
  "$ROOT/tools/hand_servo_live.py"
"$PY_HAND" -m py_compile "$ROOT/tools/hand_landmark_server.py"

# 3. 架构分层、脚本布局与上游快照逐字节完整性门禁
"$PY" -m unittest -v "$ROOT/tests/test_layering.py" "$ROOT/tests/test_scripts_layout.py"
"$PY" "$ROOT/scripts/verify_sources.py"   # 10/10 OK rc=0

# 4. 独立入口离线自检（URDF 25 visual STL + 合成手部光轴跟随闭环）
"$PY" "$ROOT/tools/hand_servo_live.py" --selftest

# 5. 定向核心回归与全量回归
"$PY" -m pytest -v "$ROOT/tests/test_gripper_safety.py" "$ROOT/tests/test_hand_visual_servo.py"
"$PY" -m pytest -q "$ROOT/tests/"

# 6. 严禁改动资产零增量硬断言
sha256sum -c --quiet /tmp/task_20261202_03_frozen_before.sha256 && echo "ZERO_NATIVE_MAIN_CAM_DELTA_OK"
```

### 3.2 分阶段有支撑真机灰度验收（`Stage A → B → C`）

| 阶段 | 启动命令 / 现场动作 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（零上电纯 3D 数字孪生预演）** | 终端 1：`$PY_HAND tools/hand_landmark_server.py --port 8769`<br>终端 2：`$PY tools/hand_servo_live.py --sim-only --sim-cam-pose ready --port 8768`；左屏打开 `http://127.0.0.1:8768`，在静止腕相机前方移动与张合手掌 | **机械臂完全不上电**；相机静止位于已知 `ready` 参考位姿；操作员仅单手伸入视野 | ① 左屏流畅渲染官方 25 个多色 STL 实体机械臂与左右夹爪（`>= 30 FPS`）；② 手固定静止时虚拟臂零漂移正反馈；③ 抬高/平移手掌时目标光轴始终对准手掌、压低不穿棋盘格、移走 `0.25 s` 内平稳刹停 |
| **Stage B（有支撑低速真机首发 + 录波体检）** | `$PY tools/hand_servo_live.py --live --vel-scale 0.35 --tcp-vel 0.15 --cam-dist 0.36 --tip-dist 0.22`；先核对左屏 3D 与真臂严丝合缝，点「开始追踪」慢移手掌并录 `motion_trace`，测试退至边界 `CLAMPED`、撤手 5 帧重捕获、持物禁切模式与 `Ctrl+Space` 急停 | 独立支撑在位、手握 `Ctrl+Space` 急停；**仅操作员单手处于视野（离夹爪 `>= 22 cm`）**，其余躯体/旁人在 `0.65 m` 臂展之外、无障碍物 | ① 3D 实体与真机 1:1 重合；② 导出 `motion_trace` 审计 J1 跟踪误差与 Stribeck `4 Hz` 锯齿消失；③ 触及 `CLAMPED` 边界原地冻结不侧滑；④ 撤手 `0.25 s` 内柔刹，重现需连续 `5` 帧稳定低速重启；⑤ `HOLDING` 状态拒绝 `continuous` 切换（`409`）不掉物 |
| **Stage C（常规交互速度展示）** | `$PY tools/hand_servo_live.py --live --vel-scale 0.55 --tcp-vel 0.25 --cam-dist 0.34 --tip-dist 0.20`，网页可试开 `enable_roll_follow`；最后核验裸跑 `scripts/main.py` 逐位不变 | 同 Stage B | ① **手臂末端**正常跟手延迟 `< 120 ms`、人手始终居腕部画面中心不轻易出画；② **夹爪**无级平滑跟随人手张合（受 `max_rate_rad_s=7.5` 斜坡约束，单向全行程约 `0.7~0.8 s`，不要求 `<120 ms`）；③ `default.yaml` `hand_servo.enabled` 仍为 `false` |

### 3.3 交付复用清单要求

执行交付时须附完整复用清单表（`复用文件 | 复用函数或常量 | 原行号 | 本单改动说明`），至少涵盖：
- `utils/camera_utils.py#L49` `compose_cam_to_base_transform`（零改动复用，含手眼补偿）；
- `utils/continuous_obs.py#L458-L470`（复用硬件曝光时间推算 + `lookup_q_meas` 口径）；
- `utils/scene_3d_ref.py#L1177` `build_robot_visual_state` + `web_assets/scene_3d/app.js`（原地微扩 8-DOF 10 link 位姿输出，并抽共享 `urdf_robot.js`）；
- `reference/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf`（`10` links / `25` visual STL，只读渲染）；
- `drivers/robot/grasp_driver.py` `_set_position_target`（L1538）、`opening_to_angle`（L1679）、`get_gripper_position`（L1789，已由 `02` 落地不重复）、`get_gripper_snapshot`（L1802）；
- `config/rs_lift_path.json#L158` `home` 位、`config/default.yaml#L623` `j1_lead` 参数；
- `utils/base_frame_grasp.py#L1032,1047`、`utils/http_ui_base.py#L1-93`、`cpp_core` `IkPlannerCore` / `RtLoopCore`、`utils/estop.py` & `utils/safe_exit.py`。
