# 任务书 20261203-01（Rev.1）：VLA 数据导出修订与 reBot Arm 102 主从遥操作采集闭环

> **Rev.1 修订摘要（2026-12-03）**：对照本机源码复核并全部吸收 5 项主修订与 8 项细节更正：① 锁定默认 episode 边界为 `handoff_grasp`（C++ 飞至交接位 → 对齐不录 → `ACTIVE` 才录至稳定闭爪 → C++ 接管抬升），与既定混合分工一致；② 锁定录制/推理夹爪同构（默认统一走限矩阻抗 `_STATE_TELEOP_IMPEDANCE`），补齐阻抗持物识别、防半空松爪护栏、急停冻结规则、`rt_backend._GRIP_CODES=4` 与 Stage A 空爪摩擦实测；③ 重采样图像容差收紧至 `≤ 16.7 ms`（`0.5/fps`）并支持曝光锚定模式，强制开启 500 Hz `RtMotionTrace`；④ 跨环境 `cv2`（`4.10.0` vs `4.13.0`）断言放宽至 `max|diff| <= 1`，腕部改宽视场无拉伸 ROI/最小裁剪、全局鱼眼默认强制 `roi` 模式，并统一 `continuous_obs.py` 第三份曝光时间副本；⑤ 安全桥补齐整段轨迹 C++ `check_points_batch`、低频刚体自碰检查、`compose_cam_to_base_transform`、`default.yaml:L521` 生产值 `0.005 m`、超差退回 `ALIGNING` 防猛冲与 `hand_servo_flow` 执行通路/J1 防粘滑复用；修正 `safe_exit` 配置校验、`set_origin_point` 禁令、80 条（7×10+2×5）样本配额与纠偏样本裁切规范。

## 0. 前置信息、架构裁决与硬红线

| 字段 | 值 |
|---|---|
| 任务书编号 | `20261203-01`（Rev.1） |
| 日期 | `2026-12-03` |
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| Git 基线 commit | `68f24f7`（含本机工作区已交付的 `20261202-02`、`20261202-03` 与 `estop recovery_mode=hold_only`） |
| 主控 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（实测 `cv2 4.10.0`、`numpy 2.5.4`、`pinocchio 4.1.0`、`_rebot_cpp_core`，严禁装 `lerobot`） |
| VLA 隔离 Python 解释器 | `/home/knox/miniforge3/envs/rebot-vla/bin/python`（实测 `torch 2.11+cu130`、`lerobot 0.6.2`、`cv2 4.13.0`、`numpy 2.2.6`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与架构规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[20261202-02](file:///mnt/rebot/rebotRS/docs/taskbooks/20261202-02_task_dataset_stream_and_lerobot_v3_export.md) |

### 0.1 架构与语言边界裁决（`0` 新增 C++ / `0` 新增 Rust）

1. **现有 C++ 引擎零改动直接复用**：
   - `RtLoopCore`（[rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L202-L250)）与 `RtStreamFacade`（[rt_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L32-L157)）原生提供 500 Hz 实时环、`lookup_q_meas(t_mono)` 曝光回查、`load`/`schedule_swap`/`cut`/`eval_state_at` 与 500 Hz `RtMotionTrace`；
   - `IkPlannerCore.check_points_batch`（[hand_servo_flow.py:L263-L276](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_flow.py#L263-L276)、[side_gates.py:L376-L389](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_gates.py#L376-L389)）直接用于遥操作五次多项式整段轨迹 `Q` 的全点间隙批量检查，不再只查终点；
   - `ArmPlanner._collision_check_q`（[arm_planner.py:L528-L546](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L528-L546)）直接用于低频刚体自碰检查；
   - 遥操作桥接与导出重采样均不满足 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L55-L70) §3「C++ 准入六条」，**本单 `cpp_core/` 与 `rust_core/` 零改动**。
2. **两项核心流程裁决（Rev.1 已锁定默认，保留可选消融开关）**：
   - **裁决 A（Episode 边界）**：默认 **`--episode-scope handoff_grasp`**，严格对齐既定 `C++ + VLA` 混合分工——`C++` 自动飞至交接位（物体上方约 10~15 cm）→ `ALIGNING` 对齐阶段**不录制** → 进入 `ACTIVE` 后自动开始录制 → 遥操作完成近距对准与闭爪至稳定夹持 → 按 `Y` 结束录制 → `C++` 接管抬升与回位；保留 `--episode-scope full_pick_place` 可选开关供后续整段采集对比。
   - **裁决 B（夹爪录制/推理同构）**：默认 **`--gripper-mode impedance`**，遥操作录制与后续 VLA 推理统一走 `GraspDriver` 新增的限矩阻抗模式 `_STATE_TELEOP_IMPEDANCE`（带持物识别、防半空松爪与急停冻结护栏），确保训练与推理闭合动力学完全一致；保留 `--gripper-mode binary_grasp` 可选开关供对比消融。
3. **双环境隔离与分层防倒挂裁决**：
   - `pip install --dry-run motorbridge-smart-servo` 已实测确认为纯独立 wheel `motorbridge-smart-servo-0.0.4`（零额外依赖、不触碰 `numpy 2.5.4`/`cv2 4.10.0`），仅装入 **`rebot`** 环境；**严禁在 `rebot` 中安装或 `import lerobot`**，在 `utils/teleop_bridge.py` 中直调 `FashionStarServo` 复用官方协议而不继承 `RebotArm102Leader`。
   - `utils/camera_utils.py`（L0）属上游锁定且不在 `ALLOWED_LOCAL_MODS`；`utils/dataset_recorder.py` 为 **L2**，`utils/hand_servo_core.py` 与 `utils/continuous_obs.py` 为 **L3**（[test_layering.py:L18-L29](file:///mnt/rebot/rebotRS/tests/test_layering.py#L18-L29)）。将 `estimate_cam_exposure_mono` 与 `preprocess_vla_image` 统一落于 **L2 `utils/dataset_recorder.py`**，由 `hand_servo_core.py`、`continuous_obs.py`、`teleop_bridge.py`、`teleop_collect_flow.py` 与 `export_lerobot_dataset.py` 单向复用，零新增 `FROZEN_EXCEPTIONS`。
4. **模块分层与三件套登记清单**：

| 文件 | 变更类型 | 架构层级 | 必须同步登记项 |
|---|---|---|---|
| `utils/dataset_recorder.py` | 扩展 | L2 | 已登记；托管 `estimate_cam_exposure_mono` & `preprocess_vla_image` |
| `utils/rt_backend.py` | 最小扩展（+1 行） | L2 | 已登记；`_GRIP_CODES` 增加 `"teleop_impedance": 4` |
| `drivers/robot/grasp_driver.py` | 扩展 | L2（白名单上游） | 同步补充 `scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 注释 |
| `utils/hand_servo_core.py` | 最小重导出 | L3 | 已登记（`from .dataset_recorder import estimate_cam_exposure_mono`） |
| `utils/continuous_obs.py` | 最小统一 | L3 | 已登记（L458-L467 改调 L2 `estimate_cam_exposure_mono`） |
| `utils/teleop_bridge.py` | **新增** | L3 | 同步登记 `docs/ARCHITECTURE.md` 与 `tests/test_layering.py::LAYER_MODULES[3]` |
| `utils/teleop_collect_flow.py` | **新增** | L4 | 同步登记 `docs/ARCHITECTURE.md` 与 `tests/test_layering.py::LAYER_MODULES[4]` |
| `config/default.yaml` | 尾部追加 `teleop:` | L0（白名单上游） | 同步补充 `scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 注释；保持 `enabled: false` |
| `scripts/analysis/export_lerobot_dataset.py` | 扩展 | L5 (`ANALYSIS`) | 已登记 |
| `scripts/analysis/generate_placement_plan.py` | **新增** | L5 (`ANALYSIS`) | 同步登记 `scripts/README.md` 与 `tests/test_scripts_layout.py`（`ANALYSIS 19→20`） |
| `scripts/calib/teleop_map_calib.py` | **新增** | L5 (`CALIB`) | 同步登记 `scripts/README.md` 与 `tests/test_scripts_layout.py`（`CALIB 13→14`） |
| `tools/teleop_collect.py` | **新增** | L5 (`tools/`) | AST 门禁校验不 `import lerobot` |
| `tests/test_teleop_vla_pipeline.py` | **新增** | L5 (`tests/`) | 纯离线假主臂/假从臂/合成视频验证 |

### 0.2 严禁触碰清单与默认回退边界

- **严禁触碰**：`cpp_core/**`、`rust_core/**`、`scripts/main.py`、`drivers/camera/orbbec_gemini2.py`、`utils/camera_utils.py`、`utils/estop.py`（直接复用已交付的 `recovery_mode="hold_only"`）、`utils/safe_exit.py`、`tests/test_gripper_safety.py`、`tests/test_layering.py::FROZEN_EXCEPTIONS`、上游只读快照 `reference/lerobot-teleoperator-rebot-arm-102/` 与 `reference/lerobot-robot-seeed-b601/`，以及 `config/default.yaml` 内既有 `yolo.custom_classes` / 抓取 / 放置生产参数。
- **默认关闭与逐位不变**：
  - `config/default.yaml` 新增 `teleop.enabled: false`，未显式运行 `tools/teleop_collect.py` 时主抓取管线零变化；
  - `parse_dataset_log_config({}, cli_enabled=True, cli_stream=True)` 继续默认 `stream_fps=15.0`（保护 [test_dataset_stream_export.py:L122-L123](file:///mnt/rebot/rebotRS/tests/test_dataset_stream_export.py#L122-L123) 既有契约）；
  - `GraspDriver` 既有 `_STATE_POSITION / _STATE_CLOSING / _STATE_HOLDING` 逻辑及既有 `open_gripper()` 对 `_STATE_HOLDING` 的正常放置释放契约**零改动**；新护栏仅保护新增的 `_STATE_TELEOP_IMPEDANCE` 阻抗持物态与 `set_gripper_opening_async`。
- **非法参数 Fail-Closed 与运行时安全回退**：
  - `tools/teleop_collect.py --live` 与 `--no-estop` / `--sim-only` 互斥、或 `robot.rest_settle.allow_unfolded_poweroff` 为 `True`、或缺少 `motorbridge_smart_servo`、或缺少/越界映射标定文件、或 `RtMotionTrace` 未开启、或 `can0` 未 UP 时，**必须在上电前退出码 `2` 拒绝启动**；
  - 主臂丢帧/断线（`> 100 ms`）或从臂反馈缺失时：**严禁合成 `0.0`、严禁半空断电**，立刻柔刹并刚性保持最后安全构型 `q_safe`；急停走 `EStop(recovery_mode="hold_only")`（≤ 80 ms 四次柔刹原地保持，阻抗持物不断矩松爪）；所有带电退出经 `safe_exit(controller, grasp_driver, ready_cfg, estop, cfg)` 折叠落座，携物时先落座支撑位再释放。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| P1 | 导出器中间按小增量丢帧却声明固定 `fps=15` 导致 `Δt` 错乱；若图像容差过宽（如 60 ms）会导致单帧复用到多网格点 | [export_lerobot_dataset.py:L309-L325](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L309-L325)、[L415/L435](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L415-L435) | `T1` |
| P2 | 导出器直接 `cv2.resize` 拉伸变形；简单中心裁 480×480 会丢掉腕部图左右各 184 px（近距偏置易裁丢目标），全局鱼眼图不能用中心裁；且 `rebot`(`cv2 4.10.0`) 与 `rebot-vla`(`cv2 4.13.0`) `INTER_AREA` 可能有 1 LSB 差异 | [export_lerobot_dataset.py:L373-L382](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L373-L382)；实测 `rebot` `cv2 4.10.0` vs `rebot-vla` `cv2 4.13.0` | `T2` |
| P3 | `ThreadedWristCamTap` / `EpisodeStreamSampler` 用到达时刻 `t_mono_arrival` 回查关节环（~28 ms 延迟），且 `hand_servo_core.py` 与 `continuous_obs.py` 存在多份曝光时间计算副本 | [dataset_recorder.py:L1238-L1239,L1366-L1367](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L1238-L1239)、[hand_servo_core.py:L179-L196](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_core.py#L179-L196)、[continuous_obs.py:L458-L467](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L458-L467) | `T2` |
| P4 | `rebot` 未装 `motorbridge-smart-servo`；尚无主从安全桥（接管门禁、整段轨迹间隙、刚体自碰、超差退回对齐、J1 防粘滑与断线保位） | `pip --dry-run` 实测 `motorbridge-smart-servo-0.0.4` 独立 wheel；[rebot_arm_102_leader.py:L130-L209](file:///mnt/rebot/rebotRS/reference/lerobot-teleoperator-rebot-arm-102/lerobot_teleoperator_rebot_arm_102/rebot_arm_102_leader.py#L130-L209)、[hand_servo_flow.py:L263-L276,L905-L965](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_flow.py#L905-L965)、[arm_planner.py:L528-L546](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L528-L546) | `T0`, `T3` |
| P5 | `GraspDriver._STATE_POSITION`（`kp_move=8.0`）直追扳机易超矩；新建阻抗状态若不加入持物判定、`open_gripper`/急停护栏与 `_GRIP_CODES` 编码，存在半空松爪与 trace 丢码风险 | [grasp_driver.py:L733-L741,L1605,L1689-L1720](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1689-L1720)、[rt_backend.py:L266](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L266)、[config_seeed_b601_rs_follower.py:L91,L111-L115](file:///mnt/rebot/rebotRS/reference/lerobot-robot-seeed-b601/lerobot_robot_seeed_b601/config_seeed_b601_rs_follower.py#L91) | `T4` |
| P6 | 缺少不写舵机 EEPROM 的只读映射标定、对齐 `handoff_grasp` 分工与每格 ≥10 条（7×10+2×5=80 条）的 3×3 摆放/纠偏清单，以及 30 Hz 强制 `RtMotionTrace` 采集入口 | 12-01 新零点与 `J7=5.30 rad`（[default.yaml:L177](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L177)）；[safe_exit.py:L1209-L1232](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L1209-L1232) | `T5`, `T6`, `T7` |

```text
[C++ 规划] 飞至交接位 (物体上方 10~15 cm) ──► (未录制)
   │
   ▼
主臂 reBot Arm 102 (USB 1Mbps, 7 舵机, 仅读不写 EEPROM)
   │  FashionStarServo.sync_monitor() + 多圈解卷绕
   ▼
[L3] TeleopSafetyBridge (utils/teleop_bridge.py)
   ├─ 映射表 leader_102_map.json (逐轴方向/零点/实测扳机行程, 对齐 12-01 零点)
   ├─ 接管门禁: max|q_map - q_cur| > 8° → ALIGNING (未录制; 越界保持后超 8° 也退回 ALIGNING 防猛冲)
   ├─ 整段轨迹 C++ IkPlannerCore.check_points_batch(Q) + compose_cam_to_base_transform
   ├─ 低频刚体自碰 ArmPlanner._collision_check_q(q, scene=None, "none")
   └─ 断线 >100 ms → FAULT_HOLD (柔刹原地保持, 绝不发 0.0 / 绝不空中断电)
   │
   ├──► 6 轴 q_safe ──► 复用 hand_servo_flow 通路 (eval_state_at + 五次短片 + J1防粘滑 + schedule_swap)
   │                      └─ C++ 500 Hz RtLoopCore + 强制 RtMotionTrace + EStop(hold_only)
   ├──► J7 grip_rad ──► GraspDriver.set_gripper_teleop_angle_async (_STATE_TELEOP_IMPEDANCE, _GRIP_CODES=4)
   │                      └─ 阻抗持物判定 → 拒绝意外开爪 + 急停保持夹紧 + 退出携物先落座再松爪
   └──► ACTIVE 才录制: 60 Hz 腕部硬件曝光对时 t_exp + GlobalCam → 30 Hz push_demo_frame(q_cmd=q_safe, leader_raw)
          └─ 闭爪稳持按 Y 结束 → [C++ 接管] 抬升/放置
          └─ [L5 rebot-vla] export_lerobot_dataset.py (30fps 重采样 ≤16.7ms 容差 + 腕部宽视场/鱼眼ROI → LeRobot v3.0)
```

---

## 二、分项实施规范（`T0 ~ T7`）

### `T0`：隔离环境依赖预检与 `rebot` 安装 `motorbridge-smart-servo`（`~0` 行代码，环境门禁）

- **目标**：先运行 `--dry-run` 确认零污染（本轮已实测仅安装独立 wheel `motorbridge-smart-servo-0.0.4`，不改动 `numpy`/`cv2`/`pinocchio`），仅在 **`rebot`** 环境安装，**严禁在 `rebot` 安装 `lerobot`**。
- **验收命令**：
  ```bash
  /home/knox/miniforge3/envs/rebot/bin/python -m pip install --dry-run motorbridge-smart-servo
  /home/knox/miniforge3/envs/rebot/bin/python -m pip install --no-deps motorbridge-smart-servo
  /home/knox/miniforge3/envs/rebot/bin/python -c "
  import cv2, numpy, pinocchio, motorbridge_smart_servo, importlib.util as u
  assert cv2.__version__ == '4.10.0', cv2.__version__
  assert numpy.__version__ == '2.5.4', numpy.__version__
  assert pinocchio.__version__ == '4.1.0', pinocchio.__version__
  assert u.find_spec('lerobot') is None
  print('REBOT_TELEOP_ENV_OK')
  "
  ```
- **离线容错**：`utils/teleop_bridge.py` 延迟导入 `motorbridge_smart_servo`；离线单测与 `--sim-only` 零驱动依赖，`--live` 缺失依赖时上电前 `exit 2` fail-closed。

---

### `T1`：导出器等间隔重采样（严格 `≤ 16.7 ms` 图像容差）、曝光锚定模式与 `30 fps` 升级（`~185 行`）

- **改动文件**：[scripts/analysis/export_lerobot_dataset.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py)
- **具体修改**：
  1. 在 `align_episode_frames(...)`（[L166-L370](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L166-L370)）新增向后兼容关键字参数：
     - `target_fps: Optional[float] = None`；
     - `resample_mode: str = "uniform"`（合法值 `("uniform", "exposure_anchored", "legacy_noop")`，非法抛 `ValueError`）；
     - `trim_static_ends: bool = True`、`trim_pad_frames: int = 2`、`max_image_dt_ms: Optional[float] = None`。
  2. **`resample_mode == "uniform"`（默认）**：
     - 保留中间停顿帧不删，仅当 `trim_static_ends=True` 时裁掉首尾多余静止段（向外各留 `trim_pad_frames` 帧）；
     - 构造严格等间隔网格 `t_grid = np.arange(t_start, t_end + 1e-9, 1.0 / fps_eff)`：
       - 对每个网格点 `t_g` 直接从 500 Hz `trace.npz` 线性插值 `q_meas(t_g)`、`q_cmd(t_g)`、`grip_pos(t_g)`、`grip_target(t_g)`（无 `trace.npz` 时记录警告并回退 `demo_trajectory.npz` 线性插值；跨大断流 `> max(0.1, max_dt_s*2)` 跳过并计入 `skip_counts["grid_gap"]`）；
       - **收紧图像匹配容差**：默认 `max_image_dt_ms = 0.5 * 1000.0 / fps_eff`（30 Hz 下为 **`16.67 ms`**，配合 60 Hz 腕部相机原流 `16.67 ms` 周期，杜绝同一张图被相邻多个网格点复用）；同时统计唯一图像占比 `unique_image_ratio`（若单张图重复超 1 次计入 `duplicate_image_frames` 警告）；
       - **动作标签语义**：`action[k]` 严格取下一网格步 `t_{k+1}` 的 `q_cmd`（无则回退 `q_meas`）与 `grip_target`（无则回退 `grip_pos`），末帧自配对。
  3. **`resample_mode == "exposure_anchored"`（可选无复用备选模式）**：
     - 直接以过滤去首尾静止后的每帧相机真实曝光时刻 `t_exp`（按步长降采样至接近 `fps_eff`）为锚点，在这些时刻对 500 Hz `trace.npz` 做精确插值 `q_meas(t_exp)` / `q_cmd(t_exp + 1/fps_eff)`，并在 `export_summary.json` 单独报告相机帧间抖动 `cam_dt_p50_ms` / `cam_dt_p95_ms` / `cam_dt_max_ms`。
  4. **`export_dataset(...)` 与 CLI（[L410-L438](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L410-L438)、[L806-L853](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L806-L853)）**：
     - 默认 `--fps 30`，新增 `--resample-mode {uniform,exposure_anchored,legacy_noop}`、`--max-image-dt-ms`、`--trim-static-ends / --no-trim-static-ends`、`--split {all,train,val_holdout}`；
     - `export_summary.json` 显式写入：
       - `action_semantics: "next_grid_q_cmd_at_t_plus_1_over_fps"`（供推理执行器按 `t + 1/30 s` 目标消费）；
       - `resample_mode`、`grid_dt_ms`、`max_image_dt_ms`、`dt_grid_img_p95_ms`、`dt_grid_img_max_ms`、`duplicate_image_frames`、`split_filter`、`cv2_version`、`wrist_preprocess`、`global_preprocess`；
     - 若 `manifest.json::extra_meta.task_text` 非空，优先采用该任务文本。

---

### `T2`：硬件曝光对时下沉 L2（三处统一）+ 腕部/鱼眼分相机无拉伸裁剪 + `leader_raw`（`~145 行`）

- **改动文件**：
  - [utils/dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py)（L2）
  - [utils/hand_servo_core.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_core.py)（L3，仅重导出）
  - [utils/continuous_obs.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py)（L3，[L458-L467](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L458-L467) 统一调用 L2）
  - [scripts/analysis/export_lerobot_dataset.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py)（L5，调用共用裁剪）
- **具体修改**：
  1. **曝光时间戳三处统一至 L2 `dataset_recorder.py`**：
     - 迁入 `_valid_ts_us` 与 `estimate_cam_exposure_mono(meta, mono_minus_wall)`；`hand_servo_core.py` 重导出保持兼容；`continuous_obs.py:L458-L467` 改为调用该函数（`L3 -> L2` 合规，零重复副本）；
     - `ThreadedWristCamTap._worker_loop`（[L1171-L1255](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L1171-L1255)）新增 `deque(maxlen=31)` 滚动中值时钟偏置，计算并写入 `meta_copy["t_mono_exposure"]` 与 `meta_copy["t_ts_source"]`（`"hw_global"|"hw_sys"|"arrival_fallback"`）；
     - `EpisodeStreamSampler.on_frame`（[L1326-L1428](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L1326-L1428)）优先取 `t_exp = meta["t_mono_exposure"] - extra_cam_latency_ms * 1e-3` 回查 `RtLoopCore.lookup_q_meas(t_exp)` 并记为 `t_cam_mono`。
  2. **训练/推理共用图像裁剪 `preprocess_vla_image`（L2 `dataset_recorder.py`）**：
     - 签名：`preprocess_vla_image(img_bgr: np.ndarray, *, target_wh: Optional[tuple[int, int]] = None, crop_mode: str = "roi", roi_norm: Optional[tuple[float, float, float, float]] = None, output_rgb: bool = True) -> np.ndarray`；
     - **分相机默认策略（解决腕部丢边缘 & 全局鱼眼畸变）**：
       - **腕部图（`848×480`）**：默认保持宽视场（如 `--wrist-size 320x240` + `wrist_crop_mode="center"` 仅从 `848` 温和裁至 `640×480` 4:3，保留左右宽视野防最后 10 cm 目标出画；或显式传 `--wrist-roi x0,y0,x1,y1`），避免正方形中心裁丢掉左右各 184 px；
       - **全局鱼眼图（Insta360）**：**强制默认 `global_crop_mode="roi"`**（须配置 `--global-roi x0,y0,x1,y1`，默认合理桌面工作区初值如 `0.15,0.20,0.85,0.90` 并可按现场标定覆盖；若对鱼眼图显式选 `center` 须 CLI 明确覆写），禁止盲目中心裁剪；
       - 保留 `"stretch"` 仅作对照开关；
       - **跨环境 `cv2` 容差契约**：因 `rebot`（`cv2 4.10.0`）与 `rebot-vla`（`cv2 4.13.0`）的 `INTER_AREA` 可能有 1 LSB 差异，跨环境一致断言定为 **`max|diff| <= 1` 且 `mean|diff| < 0.05`**，同时在 `export_summary.json` 记录 `cv2_version` 与完整 `wrist_preprocess` / `global_preprocess` 参数。
  3. **`push_demo_frame` 向后兼容扩展 `leader_raw`（[L550-L605](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L550-L605)、[L1057-L1117](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L1057-L1117)）**：
     - 新增可选 `leader_raw: Optional[np.ndarray] = None`，有值时额外写入 `demo_trajectory.npz["leader_raw"]`（shape `(N, 7)`，缺帧 `NaN`），不影响既有 `.npz` 结构。

---

### `T3`：主从桥接模块与全链路物理安全护栏（`~380 行`，新增 L3 `utils/teleop_bridge.py`）

- **新增文件**：`reference/reBot-DevArm-Grasp/utils/teleop_bridge.py`（L3，同步登记 `docs/ARCHITECTURE.md` 与 `tests/test_layering.py`）
- **配置段**：在 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1161) 文末追加 `teleop:`（默认 **`enabled: false`**）：
  - `enabled: false`、`episode_scope: "handoff_grasp"`、`gripper_mode: "impedance"`、`leader_port: "/dev/ttyUSB0"`、`leader_baudrate: 1000000`、`map_path: "config/calibration/teleop/leader_102_map.json"`、`poll_hz: 50.0`、`record_fps: 30.0`、`vel_scale: 0.35`（`[0.10, 0.85]`）、`engage_tol_deg: 8.0`（`[1.0, 20.0]`）、`align_vel_rad_s: 0.35`、`disconnect_timeout_s: 0.10`、`table_z_m: 0.0`、`floor_extra_margin_m: 0.04`、`camera_min_z_m: 0.08`、`max_tilt_deg: 75.0`、`joint_margin_deg: 5.0`、`self_collision_check_hz: 10.0`、`j1_min_active_vel_rad_s: 0.25`、`gripper_move_tau_limit_nm: 1.50`、`gripper_hold_tau_limit_nm: 0.80`（Stage B 默认保守 `0.80`，受 `self._tau_max` 封顶）、`gripper_kp: 4.0`、`gripper_kd: 0.20`、`gripper_hold_err_rad: 0.15`、`gripper_open_stall_ticks: 10`。
- **核心类与 6 项升级硬安全契约**：
  1. `LeaderArmReader`：封装 `FashionStarServo`（支持注入假 `bus`），复用 `ping → unlock → reset_multi_turn → sync_monitor` + 双向 `±180°` 解卷绕；故障返回 `ok=False`，绝不编造 `0.0`。
  2. `JointMapCalibration`（`leader_102_map.json`）：每轴含 `leader_id`、`direction`、`scale`、`leader_zero_deg`、`follower_zero_rad`、`leader_range_deg`、`follower_limit_rad`；**夹爪映射对齐实测行程**——参考 [config_seeed_b601_rs_follower.py:L91](file:///mnt/rebot/rebotRS/reference/lerobot-robot-seeed-b601/lerobot_robot_seeed_b601/config_seeed_b601_rs_follower.py#L91)（`gripper direction=6.0`，对应主臂扳机物理行程约 `45°`），**不写死 `0°~270°`**，完全以 Stage A 实测 `[leader_closed_deg, leader_open_deg]`（要求实测行程 `>= 25°`）线性映射到 `[0.0, 5.30] rad`。
  3. `TeleopSafetyBridge`（状态机：`DISARMED → ALIGNING → ACTIVE → FAULT_HOLD / ESTOP_HOLD`）：
     - **接管门禁与超差退回 `ALIGNING`（防越界猛冲）**：
       - 首次武装或暂停恢复时 `max|q_mapped - q_follower| > engage_tol_deg`（`8°`）停在 `ALIGNING`（**此阶段绝不开始录制**，提示人手把主臂掰近或在必要时显式按 `A` 键走 `<= 0.35 rad/s` 缓对齐）；
       - **在 `ACTIVE` 中若触发任一安全护栏保持 `q_safe` 后，一旦 `max|q_mapped - q_safe| > engage_tol_deg`（`8°`），自动退回 `ALIGNING`**，防止主臂拉回瞬间高速猛追。
     - **单点 FK + 相机光心变换 + 生产常量对齐**：
       - `fingertip_beyond_tcp_m` 直接读取 [config/default.yaml:L521](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L521) 生产值 `0.005 m`（不再硬编码无出处的 `0.036`），保守裕度由独立的 `floor_extra_margin_m: 0.04` 显式承担（覆盖未开启碰撞包络的 `camera_bracket` 与未标定的 `jaw_margin_m`）；
       - 相机光心位姿调用 [utils/camera_utils.py:L49](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/camera_utils.py#L49) 的 `compose_cam_to_base_transform(T_tcp, T_hand_eye, cfg)`（含补偿矩阵），禁止裸算 `T_tcp @ T_hand_eye`；
       - 同步复用 `fingertip_floor_drop_m`、`palm_housing_floor_drop_m`、`z_cam_min` 与 `tilt_deg <= 75°`。
     - **整段轨迹 C++ `check_points_batch` 校验**：
       - 对每段 `plan_hand_servo_quintic_chunk` 产出的轨迹矩阵 `Q`（所有采样行）调用 `IkPlannerCore.check_points_batch(Q, finger_pts, housing_pts, ("link5", "link6"), T_he, plane)`（复用 [hand_servo_flow.py:L263-L276](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_flow.py#L263-L276) 接口），防止五次多项式中间段下探碰桌。
     - **低频刚体自碰检查**：
       - 接入 `ArmPlanner._collision_check_q(q, scene=None, block_mode="none")`（[arm_planner.py:L528-L546](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L528-L546)），以 `self_collision_check_hz`（默认 `10 Hz` 且每段终点必查）校验连杆/手腕自碰；命中任何自碰对即拒绝更新，保持 `q_safe` 并标红 `self_collision:<pair>`。
     - **断线保持**：连续读主臂失败或超时 `> 100 ms` 立刻转 `FAULT_HOLD`，柔刹并刚性保持最后有效 `q_safe`。

---

### `T4`：遥操作限矩阻抗夹爪模式、持物防松护栏与 `_GRIP_CODES`（`~135 行`，扩展 L2 `grasp_driver.py` + `rt_backend.py`）

- **改动文件**：
  - [drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py)（同步更新 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L746) 白名单注释）
  - [utils/rt_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L266)（+1 行：`_GRIP_CODES["teleop_impedance"] = 4`）
- **具体修改**：
  1. 新增状态 `_STATE_TELEOP_IMPEDANCE = "teleop_impedance"`，并在 `rt_backend.py:L266` 登记 `"teleop_impedance": 4`，使 500 Hz `RtMotionTrace` 准确记录状态码而非 `9`；**既有 `_STATE_POSITION` / `_STATE_CLOSING` / `_STATE_HOLDING` 逻辑零改动**。
  2. **阻抗持物判定（防半空松爪核心）**：
     - 新增 `_is_teleop_holding_locked(self, pos_vel_torq) -> bool` 与公开只读 `is_teleop_holding(self) -> bool`：当 `self._state == _STATE_TELEOP_IMPEDANCE` 且反馈有效且 `self._open_sign * (pos - self._target_pos) > self._teleop_hold_err_rad`（默认 `0.15 rad`，即被物体挡住闭合行程并施加闭合力矩）时，判定为**阻抗持物中**；
     - `set_gripper_opening_async`（[L1689-L1705](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1689-L1705)）：当处于 `HOLDING` / `CLOSING` **或 `_is_teleop_holding_locked(...)`** 且 `allow_release_holding=False` 时返回 `None` 拒绝覆盖；
     - `open_gripper(..., allow_release_teleop_holding: bool = False)`（[L1706-L1720](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1706-L1720)）：保持对既有 `_STATE_POSITION/_STATE_HOLDING/_STATE_CLOSING` 行为 100% 不变（不破坏放置流与既有单测）；当且仅当处于 `_STATE_TELEOP_IMPEDANCE` 且 `_is_teleop_holding_locked(...)` 为真且未显式传 `allow_release_teleop_holding=True` 时，抛 `RuntimeError("refuse to release teleop-impedance held object mid-air")` 拒绝半空松爪。
  3. **急停处理（`_estop_freeze_gripper`，[L733-L741](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L733-L741)）**：
     - 若触发急停时 `self._state == _STATE_TELEOP_IMPEDANCE`：
       - 若 `_is_teleop_holding_locked(st)` 为真（夹持物体中）：保持当前 `_target_pos` 与限幅闭合力矩继续稳夹，**绝不松爪**；
       - 若非持物（空爪运动中）：立即将 `self._target_pos = float(st[0])`，就地冻结停止运动。
  4. **双限幅阻抗控制（`set_gripper_teleop_angle_async` + `gripper_tick`）**：
     - 签名：`set_gripper_teleop_angle_async(self, angle_rad: float, *, move_tau_limit_nm: float = 1.50, hold_tau_limit_nm: float = 0.80, kp: float = 4.0, kd: float = 0.20, hold_err_rad: float = 0.15, open_stall_ticks: int = 10, allow_release_holding: bool = False) -> Optional[float]`；
     - 参数校验：`0.30 <= hold_tau_limit_nm <= move_tau_limit_nm <= min(3.50, self._tau_max)`（参考官方 `config_seeed_b601_rs_follower.py:L111-L115` `3.5 / 1.0 N·m`），非法抛 `ValueError`；`HOLDING/CLOSING` 拒写；
     - `gripper_tick` 中：反馈为 `None` 时仅发轻阻尼 `(0, 0, 0, 0.25, 0)`；空载快速移动段（`|vel| >= 0.25`）按 `move_tau_limit_nm` 限幅，近静止/接触夹持段（`|vel| < 0.25`）切 `hold_tau_limit_nm` 限幅；张开方向遇阻连续 `open_stall_ticks` 拍将张开力矩裁为 `0.0`。

---

### `T5`：只读主从映射标定工具（禁写舵机 EEPROM，`~215 行`，新增 L5 `scripts/calib/teleop_map_calib.py`）

- **新增文件**：`reference/reBot-DevArm-Grasp/scripts/calib/teleop_map_calib.py`（登记 `scripts/README.md` 与 `tests/test_scripts_layout.py::CALIB` `13→14`）
- **核心设计**：
  - **严格禁止调用官方 `calibrate()` 中的 `set_origin_point`**（绝不修改主臂舵机内部零点 EEPROM），所有零点偏移、方向、比例与扳机行程全部只记录在 `config/calibration/teleop/leader_102_map.json`；
  - 支持 `--selftest`、`--leader-port`、`--out`、`--dry-run`；主臂全部 `unlock` 被动自由掰动，从臂仅只读快照（不下发控制帧，或 `--follower-zero-from-config` 读 [rs_lift_path.json](file:///mnt/rebot/rebotRS/config/rs_lift_path.json)）；
  - 交互流程：零点基准采样 → J1~J6 逐轴轻掰 `≥ 20°` 判定方向 → 扳机全松/全捏采样 `[leader_closed_deg, leader_open_deg]`（实测物理行程校验 `>= 25°`，适配 ~45° 物理行程）→ 原子落盘 JSON + `calib_fingerprint`。

---

### `T6`：3×3 摆放清单与测试格/纠偏样本生成器（`~185 行`，新增 L5 `scripts/analysis/generate_placement_plan.py`）

- **新增文件**：`reference/reBot-DevArm-Grasp/scripts/analysis/generate_placement_plan.py`（登记 `scripts/README.md` 与 `tests/test_scripts_layout.py::ANALYSIS` `19→20`）
- **具体规范（对齐 `handoff_grasp` 分工与 ≥10 条/格配额）**：
  - 默认任务文本：`--task-text "grasp the wooden block"`（与 `handoff_grasp` 一致；支持 `--episode-scope full_pick_place` 切换自定义抓放文本）；
  - **明确训练格与留出格样本配额**：默认 `--holdout-cells G5,G9`、`--episodes-per-train-cell 10`（7 个训练格 × 10 = **70 条 `train`**）、`--episodes-per-holdout-cell 5`（2 个留出格 × 5 = **10 条 `val_holdout`**），总计 **80 条**，确保每个训练格严格满足 `≥ 10` 条且测试格零混入 `train`；
  - **纠偏样本防污染规则**：`--recovery-ratio 0.15`（仅在训练集中抽取 10%~20% 标记 `is_recovery_demo=true` + 扰动提示如“预备阶段先手动偏左 2 cm，再按 S 从偏移位开始录纠偏闭爪”），**明确写死：故意偏离那一段严禁录制，只录纠正→闭爪的后半段**；
  - 输出 JSON 清单 + 现场 Markdown 对照表。

---

### `T7`：30 Hz 遥操作采集编排与独立 CLI 入口（`~390 行`，新增 L4 `utils/teleop_collect_flow.py` + L5 `tools/teleop_collect.py`）

- **新增文件**：
  - `reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py`（L4，登记 `docs/ARCHITECTURE.md` 与 `tests/test_layering.py::LAYER_MODULES[4]`）
  - `tools/teleop_collect.py`（L5 独立入口，对齐 [tools/hand_servo_live.py](file:///mnt/rebot/rebotRS/tools/hand_servo_live.py) 安全规范）
- **核心编排与硬安全链路**：
  1. **启动门禁（上电前全检，任一失败 `exit 2`）**：
     - 禁止 `--live --no-estop`、禁止 `--live --sim-only`、禁止 `estop.enabled == false`；
     - **校验 `cfg["robot"]["rest_settle"].get("allow_unfolded_poweroff", False) is False`**（`safe_exit` 读该配置项而非传参，见 [safe_exit.py:L1231-L1232](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L1231-L1232)）；
     - **`--live` 强制开启 500 Hz `RtMotionTrace`**（断言 `grasp_driver._trace is not None`），确保每条 episode 写入 500 Hz `trace.npz` 供 `T1` 精确重采样；
     - 前置校验 `can0` `IFF_UP`、`motorbridge_smart_servo`、`leader_102_map.json`、`IkPlannerCore`、`RtLoopCore`、`848×480@60 hw align + frame_sync` 腕部相机（套 `ThreadedWristCamTap` 原始 60 Hz 采集）。
  2. **复用 `hand_servo_flow` 执行通路 + `EStop(hold_only)` + 携物安全退出**：
     - 安装 `EStop({**estop_cfg, "recovery_mode": "hold_only"})`；
     - **直接复用 [hand_servo_flow.py:L905-L965](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_flow.py#L905-L965) 已验证的流控范式**：`stream.eval_state_at(t_swap)` → `apply_j1_deadzone` + `plan_hand_servo_quintic_chunk(..., j1_min_active_vel_rad_s=...)` → `TeleopSafetyBridge` 整段 `Q` C++ `check_points_batch` + 低频自碰校验 → `stream.schedule_swap` / `load`；不另起炉灶重写执行层；
     - `finally` 安全退出：先柔刹停流 + 关闭录制器；**若 `grasp_driver.is_teleop_holding()` 为真，严禁半空开爪**，带着物体调用 `safe_exit(controller, grasp_driver, ready_cfg, estop, cfg)` 折叠落座至支撑位后再释放。
  3. **对齐分工的采集交互闭环（`handoff_grasp` 默认流）**：
     - `H` / 自动准备：C++ 规划从当前位飞至当前摆放格对应交接位（此时**不录制**）；
     - `ALIGNING` 阶段显示逐轴主从差值（不录帧）；人手对准 `≤ 8°` 进入 `ACTIVE` 后，按 `S`（或自动触发）开始录制；若为纠偏样本，操作员先在未录制态下偏到指定微偏位再按 `S` 只录纠正段；
     - 遥操作闭爪至稳定夹持 → `Y/Enter` 结束并保存成功（`ok=True`），随后 C++ 自动接管抬升回 `ready`（并释放复位准备下一条）；`F` 保存失败码；`X` 作废并删除 `.partial`（绝不写 `index.jsonl`）；`R` 解除跟随回 `ready`；`Q` 安全退出；
     - 采帧回调以 `record_fps=30.0`（或相机 60 Hz 原始流）调用 `push_demo_frame`：`q_cmd` 严格记录护栏后实际下发的 `q_safe`，`grip_target` 记录下发的 `grip_safe_rad`，主臂原始 7 维角度存 `leader_raw`；`manifest.json::extra_meta` 写入 `episode_scope`、`gripper_mode`、`placement_slot`、`split_tag`、`task_text`、`is_recovery_demo`、`recording_started_from_offset`、`map_sha256_12`。
  4. **到货前预验证路径**：离线 `--selftest` / `--sim-only` 全通；主臂到货前可用现有自动抓取 `--dataset-log --dataset-stream --dataset-stream-fps 30` 录 20~30 条真实数据，在 `rebot-vla` 跑通 `T1+T2` 导出与 100 步 SmolVLA 冒烟训练。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（零真机依赖，全部通过方可交付）

```bash
cd /mnt/rebot/rebotRS

# 1. 语法编译校验
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/utils/dataset_recorder.py \
  reference/reBot-DevArm-Grasp/utils/rt_backend.py \
  reference/reBot-DevArm-Grasp/utils/hand_servo_core.py \
  reference/reBot-DevArm-Grasp/utils/continuous_obs.py \
  reference/reBot-DevArm-Grasp/utils/teleop_bridge.py \
  reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py \
  reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py \
  reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py \
  reference/reBot-DevArm-Grasp/scripts/analysis/generate_placement_plan.py \
  reference/reBot-DevArm-Grasp/scripts/calib/teleop_map_calib.py \
  tools/teleop_collect.py \
  tests/test_teleop_vla_pipeline.py

# 2. 架构分层（零新增 FROZEN_EXCEPTIONS）与脚本目录门禁
/home/knox/miniforge3/envs/rebot/bin/python -m unittest -v tests/test_layering.py tests/test_scripts_layout.py

# 3. 上游快照逐字节校验（退出码必须为 0）
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 4. 四项离线 --selftest（含 rebot 与 rebot-vla 双环境导出回环）
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py --selftest
/home/knox/miniforge3/envs/rebot-vla/bin/python reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py --selftest
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/analysis/generate_placement_plan.py --selftest
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/calib/teleop_map_calib.py --selftest
/home/knox/miniforge3/envs/rebot/bin/python tools/teleop_collect.py --selftest

# 5. 定向单测 + 既有安全与数据流契约回归
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -v \
  tests/test_teleop_vla_pipeline.py \
  tests/test_dataset_recorder.py \
  tests/test_dataset_stream_export.py \
  tests/test_gripper_safety.py \
  tests/test_hand_visual_servo.py \
  tests/test_rt_loop_core.py

# 6. 全量离线回归 + 0 新增 C++/Rust 断言
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS diff --name-only -- \
  reference/reBot-DevArm-Grasp/cpp_core/ reference/reBot-DevArm-Grasp/rust_core/ \
  reference/reBot-DevArm-Grasp/scripts/main.py
```

**必过离线断言清单**：
1. `export_lerobot_dataset.py`：`uniform` 模式下帧间 `np.diff(timestamps_mono)` 与 `1/30 s` 偏差 `< 1e-6 s`、默认 `max_image_dt_ms <= 16.7 ms`（超限帧被拒且不重复复用旧图）、中间静止段 100% 保留、首尾静止被裁、`exposure_anchored` 输出抖动统计、`action_semantics` 写入 `export_summary.json`、`--split train` 零泄漏 `val_holdout`；
2. `preprocess_vla_image`：`rebot`（`cv2 4.10.0`）与 `rebot-vla`（`cv2 4.13.0`）跨环境比对 `max|diff| <= 1` 且 `mean|diff| < 0.05`；腕部宽视场与全局鱼眼 `roi` 裁剪无拉伸畸变；`ThreadedWristCamTap`、`EpisodeStreamSampler`、`hand_servo_core` 与 `continuous_obs` 全部统一使用 L2 `estimate_cam_exposure_mono`；
3. `TeleopSafetyBridge`：接管差 `> 8°` 停在 `ALIGNING`（且不录制）；越界保持 `q_safe` 后一旦 `max|q_mapped - q_safe| > 8°` 自动退回 `ALIGNING`；整段五次轨迹 `Q` 经 `check_points_batch` 拦截中间下探；低频 `_collision_check_q` 拦截自碰；相机高度走 `compose_cam_to_base_transform`；主臂断连 `> 100 ms` 转 `FAULT_HOLD` 绝不发 `0.0`；
4. `GraspDriver` 阻抗夹爪：`rt_backend._GRIP_CODES["teleop_impedance"] == 4`；堵转夹持时 `|tau_cmd| <= hold_tau_limit_nm`、空载运动按 `move_tau_limit_nm`；张开堵转连续 `open_stall_ticks` 断矩归 `0.0`；**阻抗持物时 `set_gripper_opening_async` 返回 `None`、`open_gripper()` 抛错拒放（除非显式 `allow_release_teleop_holding=True`）、`_estop_freeze_gripper` 保持夹紧绝不松爪**；空爪急停锁当前位置；反馈 `None` 仅发轻阻尼；既有 `tests/test_gripper_safety.py` 100% 通过；
5. `tools/teleop_collect.py`：`--live --no-estop`、`--live --sim-only`、`allow_unfolded_poweroff=True`、缺 `RtMotionTrace`、缺映射表均上电前 `exit 2`；`ALIGNING` 不写帧，仅 `ACTIVE` 录制；`q_cmd` 记护栏后 `q_safe`，作废 `X` 清理 `.partial` 不写 `index.jsonl`；
6. `teleop_map_calib.py` 断言全程零 `set_origin_point` 调用；`generate_placement_plan.py` 断言 7×10+2×5=80 条配额与 `val_holdout` 零泄漏；`test_layering.py` & `test_scripts_layout.py` 全绿且 `FROZEN_EXCEPTIONS` 无新增。

### 3.2 分阶段实机灰度验证（有独立机械支撑 + 急停顺手）

| 阶段 | 现场前提 | 启动命令 | 验收判据 |
|---|---|---|---|
| **Pre-A（到货前数据链验证）** | 现有自动抓取环境即可，无需主臂 | `python reference/reBot-DevArm-Grasp/scripts/main.py --dataset-log --dataset-stream --dataset-stream-fps 30` 录 20~30 条 → `rebot-vla` 跑 `export_lerobot_dataset.py --fps 30 --wrist-size 320x240 --global-roi 0.15,0.20,0.85,0.90` | `dt_grid_img_p95_ms < 16.7 ms`、`duplicate_image_frames == 0`，SmolVLA 100 步训练 loss 下降 |
| **Stage A（主臂到货·只读标定 + 空爪摩擦实测）** | 从臂上电仅测空爪开合（其余关节静态/断电）；主臂接 USB 串口 | `python reference/reBot-DevArm-Grasp/scripts/calib/teleop_map_calib.py --leader-port /dev/ttyUSB0` + 空爪分别测 `0.6 / 0.8 / 1.0 / 1.5 N·m` 全程开合 | ① 7 轴全 `ping` 通、零 `set_origin_point` 写入、扳机实测行程 `>= 25°`、落盘 `leader_102_map.json`；② **确认克服 J7 静摩擦的最小可靠 `move_tau_limit_nm` 与安全夹持 `hold_tau_limit_nm`** |
| **Stage B（有支撑慢速遥操作验收）** | 独立支撑在位、`can0` UP、`Ctrl+Space` 急停就绪、`vel_scale=0.35` | `/home/knox/miniforge3/envs/rebot/bin/python tools/teleop_collect.py --live --vel-scale 0.35 --leader-port /dev/ttyUSB0` | ① `> 8°` 拒绝跳变且不录帧，越界后超 `8°` 自动退回 `ALIGNING`；② 复用 `hand_servo_flow` 通路 J1 低速无粘滑抖动；③ 压向桌面或自碰姿态在安全界稳停；④ 夹木块限矩稳夹、意外开爪被拒、按 `Ctrl+Space` 80 ms 柔刹且**不松爪**；⑤ 拔 USB 立刻保持不掉臂；⑥ 携物按 `Q` 经 `safe_exit` 落座支撑位后再松爪 |
| **Stage C（正式 30 Hz `handoff_grasp` 采集与首版训练）** | 先用 `generate_placement_plan.py` 生成 80 条（7×10 训练 + 2×5 留出 + 15% 纠偏）清单 | `tools/teleop_collect.py --live --plan datasets/teleop_plans/plan_80.json --vel-scale 0.55 --global-cam` | C++ 飞交接位 → `ACTIVE` 录至稳持闭爪 → C++ 抬升；录齐 70 条 `train` + 10 条 `val_holdout`（纠偏仅录纠正段）→ `rebot-vla` 按 `--split train` 导出 LeRobot v3.0 并完成首版 SmolVLA 训练与 `val_holdout` 评估 |

### 3.3 交付复用清单要求（执行完成后必填）

执行交付时须附复用清单表，逐项列出复用的既有文件、函数/常量、行号与改动说明（至少涵盖 `dataset_recorder.py`、`rt_backend.py::_GRIP_CODES` & `RtStreamFacade`、`hand_servo_core.py::estimate_cam_exposure_mono` & `plan_hand_servo_quintic_chunk`、`continuous_obs.py`、`hand_servo_flow.py` 流控与 J1 防粘滑、`camera_utils.py::compose_cam_to_base_transform`、`base_frame_grasp.py::fingertip_floor_drop_m` & `palm_housing_floor_drop_m`、`arm_planner.py::_collision_check_q`、`IkPlannerCore.check_points_batch`、`grasp_driver.py::gripper_tick` & `_estop_freeze_gripper`、`estop.py::recovery_mode="hold_only"`、`safe_exit.py`、`config/default.yaml` `L56/L177/L521`、`reference/lerobot-teleoperator-rebot-arm-102` 通信协议）。
