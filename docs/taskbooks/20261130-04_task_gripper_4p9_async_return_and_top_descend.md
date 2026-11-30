# 任务书 `20261130-04`：夹爪真开 4.90 rad 与异步提速、回程修复、近距 `top` 下探及限位标定放开

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线 commit**：`b50dbd2`（`feat/cpp-rt-core`；工作区存在未提交的 11-27~11-30 增量改动，本单在其上做最小增量）
- **强制解释器与 Git 命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - Git：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **遵循规范与关联任务书**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)、[20261130-02 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-02_task_calib_diag_return_and_nbv_phase1.md)

### 0.2 架构与语言边界裁决
- **零新增 C++ / 零新增 Rust**：经核查 [smooth_traj_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L48-L112)，既有 C++ `IkPlannerCore::planPhaseSyncPtp` 与 `IkPlannerCore::planBlendedLiftReturn`（已原生支持 `max_lift_j2_inc_deg / max_lift_j3_inc_deg / sing_min_lift_m` 奇异缩短与全路径 `checkPointsBatch` 桌面净空校验）及 500 Hz `RtLoopCore` 全部零改动直接复用；本单不触碰 `cpp_core/` 与 `rust_core/` 一行代码（相对执行前 `sha256sum` 零增量），严格符合 `ARCHITECTURE.md` §3「C++ 准入六条」。
- **零新增模块文件 / 零新增分层豁免**：全部在既有文件原地最小扩展，不新增 `utils/*.py` 或 `scripts/*.py`，不触碰 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L42-L60) 的 `FROZEN_EXCEPTIONS`；依赖方向严格满足 `layer(dst) <= layer(src)`：
  - **L2**：[drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py)（不新增跨层依赖）
  - **L4**：[utils/grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)、[utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py)（仅调用 L2 `grasp_driver` 公开接口）
  - **L5**：[scripts/calib/measure_gripper_limit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/measure_gripper_limit.py)（已登记在 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L26)）、根 `tests/`
- **上游快照登记**：改动涉及 2 个已在 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L261) `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 白名单内的上游文件（`drivers/robot/grasp_driver.py`、`config/default.yaml`），须在 `T6` 同步补充变更注释。
- **与 `20261130-02` 的幂等协同**：本单 `T3`（`grasp_flow.py:3500` 放开抓空融合弧 + `default.yaml:589, 609` 开启双回程开关）与 [20261130-02 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-02_task_calib_diag_return_and_nbv_phase1.md) `T4` 完全同源幂等；无论两单谁先执行，另一单自动跳过已生效的 3 行改动，零冲突。

### 0.3 严禁触碰清单与默认回退边界
- **严禁触碰清单**：
  1. **问题 1 领域严禁触碰**（已由他人专项处理）：严禁修改 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 的 `table_z_m`、`min_base_z_m`、`hand_eye_compensation_m`、`hand_eye_joint_offset_deg`、`config/calibration/orbbec_gemini2/hand_eye.npz`、`config/rs_lift_path.json` 及 `top` 族 Z 轴视觉伺服/标定链；
  2. **夹爪四道防失零安全护栏严禁削弱**：严禁弱化或绕过 [grasp_driver.py:1375-1465](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1375-L1465) 的启动多圈检查 `_classify_gripper_start`、`_grip_offset` 逻辑坐标系映射、越界永久被动锁死 `_lock_gripper` 与出口硬夹 `_send_gripper_mit`（`[_open_lo, _open_hi]` / `[-tau_max, tau_max]`）；严禁在任何运行时代码内自动调用 `set_zero` / `set_zero_position()`（仅限 `measure_gripper_limit.py` 人工按 `z`）；
  3. **夹持手感与闭爪保护隔离**：`_STATE_HOLDING`（[grasp_driver.py:1552,1556](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1552-L1556)）必须保持原 `kp=5.0, kd=1.0` 与 `_hold_torque` 逐位不变，`_STATE_CLOSING` 硬止挡优先与 `kd_close=0.22 / tau_max=1.5` 不动；
  4. **既有硬红线不动**：严禁修改 `cpp_core/`、`rust_core/`、锁定上游快照（`graspnet_camera_demo.py` 等）、`side_observe_azimuth_blend: 0`、`yolo.custom_classes`、`_monitor_tick` 缓存直读逻辑，严禁豁免或削弱 [tests/test_gripper_safety.py](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py)；
  5. **未开启/未标定物理包络守恒**：`camera_bracket` 碰撞包络与 `jaw_margin_m` 仍未开启/未标定，`T4` 的 `top` 关节 PTP 下探必须严格经由 `_pregrasp_ptp` 既有 `max_line_dev_m`（`<=65 mm` 守 `3 mm`、`>65 mm` 守 `4 mm`）与实时 `table_z_m` 间隙扫描（复用 `fingertip_floor_drop_m / palm_housing_floor_drop_m`），不放宽净空阈值，也不为 `top` 开启 `C² retarget`。
- **默认回退与 fail-closed 边界**：
  - **代码向后兼容默认值**：`GraspDriver` 新增的 5 个 `gripper.<arm>.*` 可选参数省略或为 `null` 时严格回退旧常量（`max_rate_rad_s=3.0 / kp_move=5.0 / kd_move=1.0 / arrive_tol_rad=0.12 / open_vel_ff=False`），`dm` 臂与无配置调用逐位不变；`parse_side_reobserve_cfg({})["direct_return_sing_guard_enabled"]` 与 `parse_j1lead_config({})["joint_fold_when_small_j1"]` 代码默认保持 `False`；`--legacy` 与 `--stop` 下 `_top_fast=False`，`descend_joint_ptp` 保持 `False`。
  - **上电前 fail-closed**：`default.yaml` 中任一夹爪新增参数非法（`bool` / 非数字 / `NaN/Inf` / 越界）在 `GraspDriver.__init__` 阶段抛 `ValueError` 拒绝上电；`measure_gripper_limit.py --hard-cap` 非法（`< 4.8` 或 `> 6.5` 或非有限数）在连接 `RebotArm()` 前 `exit 2` 拒绝启动。
  - **运行时异常与急停安全**：异步开爪与等待门禁全程接入 `_estop_check()` / `EStopAbort`；`_pregrasp_ptp` 任一门禁不通过或抛非急停异常无缝回退笛卡尔 `move_to_traj`；`_move_ready_blended` 返回 `None` 或抛非急停异常无缝回退 `post_grasp_lift` + `_move_ready_g`；任一下探/抬升/回位失败**绝不半空松爪**，携物安全退回 `ready` 或原地刚性保持（`held_low=True`）。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 **夹爪没开全且开爪极慢（`1.95~1.97 s`）**：指令只发 `4.704 rad`，实际刚爬到 `4.58 rad` 就放行，比官方 `5.0 rad` 软限 `4.90 rad` 少开 `0.32 rad`（`~6 mm`） | 官方 RS 标称 `open: 5.0 / close: 0.0`（[rebotarm_hardware.yaml:48-51](file:///mnt/rebot/rebotRS/reference/reBotArmController_ROS2/src/rebotarm_bringup/config/rebotarm_hardware.yaml#L48-L51)、[grasp_driver.py:183](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L183)）；本地 [default.yaml:174](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L174) 卡在 `angle_open: 4.8` → `0.98×4.8=4.704 rad`；[grasp_driver.py:197-199,256,1525-1530](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1520-L1530) 斜坡限速 `3.0 rad/s` + 零速度前馈 + 软 `kp=5.0/kd=1.0`（拖滞 `0.60 rad`）+ `_arrive_tol=0.12`，实测 `20261130-183110_normal.npz` 在 `+4.587 rad` 早放行、静稳仅 `+4.685 rad`（摩擦静差 `~0.095 N·m / 5.0 = 0.019 rad`），全程耗时 `1.95 s`（而空闭爪在 `kd_close=0.22` 下已稳定运行 `6.8 rad/s`） | **T1** |
| **P2** | 🔴 **去程前机械臂白白死等开爪 `1.95 s`**：`side_session` 虽在 `L1554` 发了 `wait=False`，但紧接着被 `grasp_flow` 同步阻塞打断 | [grasp_flow.py:3108-3119](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3108-L3119) 在 `to_pregrasp_ptp`（`1.35~1.52 s` 空中行进）前同步调用 `open_gripper(..., wait=True)`；实测 `183110`（`1.49→3.44 s`）与 `183059`（`0.54→2.49 s`）机械臂 6 轴完全静止 `1.95 s`；提速后全开仅 `~0.68 s < 1.35 s`，与 `to_pregrasp_ptp` 并行可将开爪墙钟开销压至 **`0.00 s`** | **T2** |
| **P3** | 🔴 **回程慢如胶水（`3.95~4.96 s`）**：抓空跳过 C++ 融合弧，且防塌肘与小 `\|ΔJ1\|` 关节快回两开关仍关 | [grasp_flow.py:3500](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3500) 锁死 `and bool(attempt_res["ok"])`；[default.yaml:589,609](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L589-L609) 两开关仍 `false`；离线重放 4 份真实 500 Hz 录波至 C++ `plan_blended_lift_return` 100% 通过：`183059` `4.65→2.16 s`（`-54%`）、`183110` `3.95→1.86 s`（`-53%`）、`181948` `4.96→1.99 s`（`-60%`）、`175348` `4.33→2.38 s`（`-45%`），最大力矩 `<=17.2 N·m << 36 N·m` | **T3** |
| **P4** | 🟡 **近距 `top` 下探走笛卡尔 `move_to_traj`（`0.74~0.94 s`）且 PTP 耗时被全局 `dur_grasp` 托慢**：未复用已验的关节 PTP 下探链 | [side_session.py:3203-3205](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L3203-L3205) 仅对 `oblique/side` 置 `descend_joint_ptp=True`，`_top_fast` 未接入；且 [grasp_flow.py:2315](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2315) 用 `max(dur_grasp, nom_side)` 使高速 `side_descend`（`0.14 m/s, 0.45 s`）被未缩放的笛卡尔 `dur_grasp` 拖慢。离线重放 4 份真实 `top` 录波直线偏差全部过门禁：`183110` `2.65 mm`、`183059` `1.77 mm`、`181948` `2.73 mm`（`<=3.0 mm`）、`175348`（`87.4 mm > 65 mm`）`3.35 mm <= 4.0 mm` | **T4** |
| **P5** | 🟡 **限位标定工具硬顶锁死 `4.8 rad`**，无法在真机安全点动实测 `5.0+ rad` 物理全开边界 | [measure_gripper_limit.py:48,179](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/measure_gripper_limit.py#L48) 写死 `HARD_CAP_RAD = 4.8`，上次点动到 `+4.59 rad` 无遇阻即被工具拦下；且 28 份跨上电录波证实当前 7 轴 Flash 零点稳固（闭爪静驻 `+0.019~+0.026 rad`），需支持 `--hard-cap`（保留 `TORQUE_TRIP = 0.35 N·m` 与 `kp=3.0` 软点动）安全验证 `5.0+ rad` 行程 | **T5** |

```text
  [改造前实测 20261130-183110_normal.npz — 全周期 10.65 s]
  |检测 0.53s|J1 0.96s|=== 🔴 臂死等开爪 1.95s (停4.58) ===|飞预抓 1.35s|VS 0.16|笛卡尔下探 0.90|闭爪 0.85|🔴 慢抬+胶水回程 3.95s|

  [改造后预期同工况 — 全周期 ~5.7~6.0 s（提速 ~45%，实开 ~4.89~4.90 rad）]
  |检测 0.53s|J1 0.96s|飞预抓 1.35s          |VS 0.16|PTP下探 ~0.78|闭爪 0.85|🟢 C++三合一融合回程 1.86s|
                      └─🟢 异步开爪 ~0.68s(实达~4.89 rad，提前0.67s完成，等待0.00s)
```

---

## 二、分项实施规范（`T1 ~ T6`）

### `T1`：`grasp_driver.py` + `default.yaml` — 夹爪放开至真实 `4.90 rad`、提速与异步等待门禁（`~75 行`）
- **目标文件**：
  - L2 [drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L36-L56)、[L185-L202](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L185-L202)、[L255-L260](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L255-L260)、[L1485-L1562](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1485-L1562)、[L1606-L1620](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1606-L1620)
  - [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L166-L185)
- **具体改动**：
  1. **新增代码默认常量与 fail-closed 解析器**（紧邻 `_parse_gripper_kd_close` [L36-56](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L36-L56)）：
     - 常量：`DEFAULT_GRIPPER_MAX_RATE_RAD_S = 3.0`、`DEFAULT_GRIPPER_KP_MOVE = 5.0`、`DEFAULT_GRIPPER_KD_MOVE = 1.0`、`DEFAULT_GRIPPER_ARRIVE_TOL_RAD = 0.12`、`DEFAULT_GRIPPER_OPEN_VEL_FF = False`。
     - 辅助校验函数 `_parse_gripper_float(raw, name, default, lo, hi) -> float` 与 `_parse_gripper_bool(raw, name, default) -> bool`：`raw is None` 返回 `default`；遇非法类型（含把 `bool` 当数字）、`NaN/Inf` 或越界立即抛 `ValueError`（上电前 fail-closed）。
     - 在 `GraspDriver.__init__` 解析 5 项可选配置：
       - `self._grip_rate = _parse_gripper_float(gcfg.get("max_rate_rad_s"), "max_rate_rad_s", DEFAULT_GRIPPER_MAX_RATE_RAD_S, 0.5, 12.0)`
       - `self._kp_move = _parse_gripper_float(gcfg.get("kp_move"), "kp_move", DEFAULT_GRIPPER_KP_MOVE, 1.0, 15.0)`
       - `self._kd_move = _parse_gripper_float(gcfg.get("kd_move"), "kd_move", DEFAULT_GRIPPER_KD_MOVE, 0.05, 5.0)`
       - `self._arrive_tol = _parse_gripper_float(gcfg.get("arrive_tol_rad"), "arrive_tol_rad", DEFAULT_GRIPPER_ARRIVE_TOL_RAD, 0.01, 0.30)`
       - `self._open_vel_ff = _parse_gripper_bool(gcfg.get("open_vel_ff"), "open_vel_ff", DEFAULT_GRIPPER_OPEN_VEL_FF)`
     - **隔离夹持增益**：新增 `self._kp_hold = DEFAULT_GRIPPER_KP_MOVE`（`5.0`）、`self._kd_hold = DEFAULT_GRIPPER_KD_MOVE`（`1.0`），确保 `_STATE_HOLDING`（[L1552, L1556](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1552-L1556)）仍发 `(pos, 0.0, getattr(self, "_kp_hold", self._kp_move), getattr(self, "_kd_hold", self._kd_move), self._hold_torque)`，不改变夹物手感与抗抖特性。
  2. **`gripper_tick` `_STATE_POSITION` 精确到位与斜坡速度前馈**（[L1520-1531](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1520-L1531)）：
     - 保持 `tgt = float(np.clip(target, self._open_lo, self._open_hi))` 与斜坡增量 `delta = float(np.clip(tgt - cp, -step, step)) if step > 0 else (tgt - cp)`、`cp_next = cp + delta`；
     - 仅当 `bool(getattr(self, "_open_vel_ff", False)) and dt_eff > 1e-6 and abs(tgt - cp) > 1e-6` 时下发 `vel_cmd = delta / dt_eff`（幅值严格 `<= self._grip_rate`），到达 `tgt` 当拍立即切回 `vel_cmd = 0.0` 做零过冲阻尼制动；未开启或测试裸实例（`GraspDriver.__new__`）保持 `vel_cmd = 0.0` 逐位一致；
     - 到位判定 [L1529](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1529) 改为比对夹取后的 `tgt`：`abs(pos_vel_torq[0] - tgt) < self._arrive_tol`；
     - `_set_position_target`（[L1485-1494](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1485-L1494)）：若已在 `_STATE_POSITION` 且新旧目标差 `< 1e-6` 且 `self._position_reached` 为 `True`，保持 `_position_reached = True`（避免二次调用 `open_gripper(..., wait=False)` 产生无意义的 2 ms 重置抖动）。
  3. **新增 `wait_gripper_open(self, timeout: float = 3.0) -> bool`**（紧随 `open_gripper` [L1620](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1620)）：
     - 先调 `self._ensure_running()`、`self._estop_check()`；
     - 锁内若 `self._state != self._STATE_POSITION or self._position_reached`，直接返回 `True`（`0 ms` 零等待）；
     - 否则 `ok = bool(self._wait_until(self._position_done, timeout))`，随后 `self._estop_check()`，返回 `ok`。
  4. **`config/default.yaml` `robot.gripper.rs` 配置**（[L166-184](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L166-L184)，`dm` 块不动）：
     - `angle_open: 5.0`（对齐官方 `rebotarm_hardware.yaml:51`，软限 `0.98 × 5.0 = 4.900 rad`，`_grip_win_hi = 5.25 rad`；**必须先过 Stage A 点动确认 `>= 5.00 rad` 无遇阻再跑实机抓取**）；
     - 新增 `max_rate_rad_s: 7.5`、`kp_move: 8.0`、`kd_move: 0.35`、`arrive_tol_rad: 0.05`、`open_vel_ff: true`（斜坡耗时 `4.90/7.5 = 0.65 s`，闭环放行下限 `>= 4.85 rad`，稳态摩擦静差 `~0.095/8.0 = 0.012 rad` → 实达 **`~4.89–4.90 rad`**）。
- **契约保护**：`tests/test_gripper_safety.py` 全部既有测试及 `test_phase4_j1_aim_direct.py::test_open_gripper_wait_flag` 零修改通过；四道防失零护栏与 `_send_gripper_mit` 出口裁剪一行不动。

---

### `T2`：`grasp_flow.py` + `side_session.py` — 去程异步并行开爪与双同步门禁（`~55 行`）
- **目标文件**：
  - L4 [utils/grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3107-L3125)、[L3326-L3346](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3326-L3346)、[L3410-L3420](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3410-L3420)
  - L4 [utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1552-L1559)（核验协同注释，保持既有早开爪）
- **具体改动**：
  1. 在 `utils/grasp_flow.py` 新增两个向后兼容辅助函数：
     - `_start_open_gripper(grasp_driver: Any, jaw_open_m: Optional[float] = None, *, async_open: bool = True) -> bool`：
       - `async_open=True` 且 `jaw_open_m is not None`：依次尝试 `open_gripper(distance_m=float(jaw_open_m), wait=False)` →（`TypeError` 降级）`open_gripper(distance_m=float(jaw_open_m))` →（`TypeError` 降级）`open_gripper()`；
       - `async_open=True` 且 `jaw_open_m is None`：依次尝试 `open_gripper(wait=False)` →（`TypeError` 降级）`open_gripper()`；
       - 仅当 `wait=False` 成功派发时返回 `True`，降级同步调用返回 `False`（100% 兼容 `test_smooth_descend.py:846,864` 等 15+ 处假驱动桩）。
     - `_wait_gripper_open(grasp_driver: Any, *, timeout: float = 3.0) -> None`：
       - 若 `callable(getattr(grasp_driver, "wait_gripper_open", None))`：调用 `ok = grasp_driver.wait_gripper_open(timeout=timeout)`；`EStopAbort` 正常向上抛出；仅当 `ok is False` 打印 `[Gripper][WARN] 异步开爪超时未达目标容差，继续受闭爪与门禁保护`；假驱动无该方法时静默跳过。
  2. 在 `_execute_grasp`（[grasp_flow.py:3107-3119](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3107-L3119)）：
     - 替换同步 `open_gripper(...)` 为 `_async_open_pending = _start_open_gripper(grasp_driver, jaw_open_m, async_open=True)`，机械臂**零等待**直接进入 `to_pregrasp` / `to_pregrasp_ptp`（`1.35~1.52 s` 行进全程与 `~0.68 s` 开爪并行）；
     - **同步门禁点 1**（[L3334](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3334) `if pregrasp_adjust_hook is not None and not _retarget_applied:` 之前）：若 `_async_open_pending`，先调用 `_wait_gripper_open(grasp_driver)` 并置 `_async_open_pending = False`——保证 `visual_servo` 测 `finger_gap_px` 时两指已 100% 全开至 `~4.89–4.90 rad`；
     - **同步门禁点 2**（[L3415](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3415) 调用 `_attempt_close(...)` 之前）：若 `_async_open_pending` 仍为 `True`（覆盖无伺服、非 top 跳过伺服以及 `C² retarget` 热切换跳过 S6/S7 的全部分支），调用 `_wait_gripper_open(grasp_driver)` 并置 `_async_open_pending = False`——确保任何路径下探或闭爪前夹爪均已完全到位。
  3. 保留 [side_session.py:1552-1558](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1552-L1558) 与 [L1844](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1844) 的 `wait=False` 早开爪（在 IK 选型期间再抢跑 `~0.15 s`），同步更新异常提示文案为“将在 pregrasp 阶段开爪”。
- **契约保护**：不新增 `_execute_grasp` 必选参数；`open_gripper` 调用顺序仍早于 `to_pregrasp`，既有假驱动单测（`test_smooth_descend.py`、`test_oneshot_servo.py`、`test_j1_lead.py`、`test_side_flag.py`）零破坏。

---

### `T3`：`grasp_flow.py` + `default.yaml` — 回程三处修复（与 `20261130-02` `T4` 幂等对齐，`~15 行`）
- **目标文件**：
  - L4 [utils/grasp_flow.py:3500-3519](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3500-L3519)
  - [config/default.yaml:589,609](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L589-L609)
- **具体改动**（若 `20261130-02` `T4` 已先合入，本项逐行幂等跳过）：
  1. [grasp_flow.py:3500](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3500)：将
     `if post_grasp_lift and direct_return_blended_arc and bool(attempt_res["ok"]):`
     改为
     `if post_grasp_lift and direct_return_blended_arc:`
     使 `empty_grasp`（`ok=False`）同样先走 C++ `_move_ready_blended(...)`，与 L3520 的 `if post_grasp_lift:` 分支对齐；L3518 返回值保持 `return bool(attempt_res["ok"])`，L3491 `skip_return_ready` 的 `and bool(attempt_res["ok"])` 严格不动（抓空绝不进放置链），L3475 `wrap_check_fail` 仍走 `_retreat_to_ready`（当前 `retry.enabled: false`）。
  2. [config/default.yaml:589](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L589)：`direct_return_sing_guard_enabled: false` → `true`（配套参数 `2.0 / 15.0 / 0.035` 不动；`place_flow` 显式越壁 `min_lift_m` 已在 `_blended_lift_to_pose` 隔离不受影响）。
  3. [config/default.yaml:609](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L609)：`j1_lead.joint_fold_when_small_j1: false` → `true`（堵死融合弧偶发回退时 `|ΔJ1| < 3°` 跌回 `2.9~4.1 s` 慢速笛卡尔 `_move_ready` 的陷阱）。
- **契约保护**：`parse_side_reobserve_cfg({})` 与 `parse_j1lead_config({})` 代码默认仍返回 `False`，不破坏 [tests/test_side_flag.py:1572](file:///mnt/rebot/rebotRS/tests/test_side_flag.py#L1572)、[tests/test_j1_lead.py:642](file:///mnt/rebot/rebotRS/tests/test_j1_lead.py#L642)、[tests/test_c2_retarget.py:1626](file:///mnt/rebot/rebotRS/tests/test_c2_retarget.py#L1626)。

---

### `T4`：`side_session.py` + `grasp_flow.py` — 近距 `top` 下探复用关节 PTP（`~20 行`）
- **目标文件**：
  - L4 [utils/side_session.py:3203-3205](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L3203-L3205)
  - L4 [utils/grasp_flow.py:2307-2316](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2307-L2316)
- **具体改动**：
  1. [side_session.py:3203-3205](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L3203-L3205)：将
     ```python
     descend_joint_ptp=bool(
         att_scored and att_family in ("oblique", "side") and not args.stop
     ),
     ```
     改为
     ```python
     descend_joint_ptp=bool(
         att_scored and (att_family in ("oblique", "side") or _top_fast) and not args.stop
     ),
     ```
     使默认融合 `auto` 预设下 `top` 胜者（`_top_fast=True`）同步复用关节空间 PTP 下探；`--legacy`（`top_fast_exec=False`）与 `--stop`（`args.stop=True`）仍保持 `descend_joint_ptp=False`；`retarget_ctx` 仍保持 `None`（`C² retarget` 严格限定横向族）。
  2. [grasp_flow.py:2307-2316](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2307-L2316)：当显式配置了 `side_descend_lin_vel_m_s` 或 `side_descend_min_duration_s` 时，令 PTP 标称时长直接取 `ptp_dur = float(descend_nominal_s(pre6d, grasp6d, _ptp_vel, _ptp_min))`（而非被未缩放的笛卡尔 `dur_grasp` 用 `max(dur_grasp, ...)` 反向拖慢；当两项均为 `None` 时仍沿用 `float(dur_grasp)`）。`_pregrasp_ptp` 内部依然强制过全套门禁：`plan_safe_duration_joint(..., max_joint_vel=v_side, max_acc=4.0)` + `_apply_jerk_floor(..., j_side)` + `max_line_dev_m`（`<=65 mm` 守 `3 mm`、`>65 mm` 守 `4 mm`）+ `verify_traj` + 实时 `table_z_m` 间隙扫描；任一门禁不通过自动回退原笛卡尔 `move_to_traj(..., duration=dur_grasp)`。
- **受影响既有单测契约（必须显式更新）**：
  - [tests/test_fused_launch.py:364](file:///mnt/rebot/rebotRS/tests/test_fused_launch.py#L364)（`TopFastDispatchTests.test_top_fast_exec_arms_both_legs`）：`self.assertIs(kw["descend_joint_ptp"], False)` 更新为 `True`（其余 L365 `retarget_ctx is None`、L372 `top_fast=False` 为 `False`、L380 `--stop` 为 `False` 全部维持不变！）。
  - [tests/test_smooth_descend.py:720-796](file:///mnt/rebot/rebotRS/tests/test_smooth_descend.py#L720-L796) 全部既有断言（含 `1.05 s` 与 `None` 回退全局）保持零修改通过。

---

### `T5`：`measure_gripper_limit.py` — 放开点动上限 `--hard-cap` 并保留遇阻保护（`~30 行`）
- **目标文件**：
  - L5 [scripts/calib/measure_gripper_limit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/measure_gripper_limit.py#L48-L53)、[L107-L135](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/measure_gripper_limit.py#L107-L135)、[L173-L197](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/measure_gripper_limit.py#L173-L197)
- **具体改动**：
  1. 保留模块级常量 `HARD_CAP_RAD = 4.8`（兼容任何外部引用），新增 `DEFAULT_HARD_CAP_RAD = 5.2`、`MIN_HARD_CAP_RAD = 4.8`、`MAX_HARD_CAP_RAD = 6.5` 与纯校验函数 `parse_hard_cap(raw: Any) -> float`（拒绝 `bool`、非有限数及超出 `[4.8, 6.5]` 的值，抛 `ValueError`）。
  2. `main()` 新增命令行参数 `--hard-cap`（`type=float, default=DEFAULT_HARD_CAP_RAD`），在实例化 `RebotArm()` **之前**调用 `parse_hard_cap(args.hard_cap)`，非法参数打印错误并 `return 2`（fail-closed，不上电）。
  3. 运行期检查 [L179-180](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/measure_gripper_limit.py#L179-L180) 改为比较 `hard_cap`；启动横幅打印当前 `hard_cap` 与 `TORQUE_TRIP = 0.35 N·m`，并提示“仅当两指完全闭合且编码器读数明显偏离 `0.00` 时再按 `z` 归零，勿在张开态误按 `z`”。
  4. **严格保留**：`TORQUE_TRIP = 0.35 N·m`、`send()` 软增益 `kp=3.0 / kd=1.0 / tau=0.0`、纯按键步进（无自动扫频）与 `z` 键 `store_parameters()` Flash 固化。

---

### `T6`：上游登记与离线单测补齐（`~130 行`）
- **目标文件**：
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L261) & [L693](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L693)：在 `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 中为 `config/default.yaml` 与 `drivers/robot/grasp_driver.py` 追加 `20261130-04` 变更说明注释。
  - [tests/test_gripper_safety.py](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py)：新增用例覆盖：
    1. 5 项新配置解析（`None`/省略回退旧默认、合法值生效、`bool/NaN/Inf/越界` fail-closed 抛 `ValueError`）；
    2. `open_vel_ff=True` 下 `_STATE_POSITION` 斜坡段输出 `vel_cmd = ±_grip_rate`、到终点立即归 `0.0`、`dt=0` 不除零；`_STATE_HOLDING` 仍锁 `kp=5.0, kd=1.0`；
    3. `angle_open=5.0` → `_open_hi=4.900`，`arrive_tol_rad=0.05` 下 `pos=4.84` 仍 `_position_reached=False`、`pos=4.86` 才置 `True`（实证杜绝 `4.78 rad` 早放行）；
    4. `wait_gripper_open()`：已完成 `0 ms` 返回 `True`、进行中阻塞至 `_position_reached`、急停 `latched` 立即抛 `EStopAbort`；
    5. `default.yaml` `robot.gripper.rs` 契约校验（`angle_open=5.0`, `max_rate_rad_s=7.5`, `kp_move=8.0`, `kd_move=0.35`, `arrive_tol_rad=0.05`, `open_vel_ff=True`, `kd_close=0.22`, `tau_max=1.5`）；
    6. `measure_gripper_limit.parse_hard_cap` 合法边界 `[4.8, 6.5]` 与非法输入 fail-closed（注：仅测纯函数，不触发硬件连接）。
  - [tests/test_smooth_descend.py](file:///mnt/rebot/rebotRS/tests/test_smooth_descend.py)：新增用例覆盖：
    1. `_execute_grasp` 异步开爪时序：先发 `open_gripper(wait=False)` → `to_pregrasp` 立即启动不阻塞 → `visual_servo` 前触发 `wait_gripper_open()`（无伺服与 `C² retarget` 路径在 `_attempt_close` 前触发）；
    2. 假驱动无 `wait=` 或无 `wait_gripper_open` 时无缝降级不报错；
    3. 显式高速 `side_descend`（`0.14 m/s, 0.45 s`）在 `descend_joint_ptp=True` 下不再被慢速 `dur_grasp` 托慢。
  - [tests/test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py)：若 `20261130-02` 尚未补齐，新增 `empty_grasp` (`ok=False`) 走 `_move_ready_blended` 且返回 `False`、不触发 `skip_return_ready`、及 `default.yaml` 两回程开关为 `True`（同时代码默认保持 `False`）的用例。
  - [tests/test_fused_launch.py:364](file:///mnt/rebot/rebotRS/tests/test_fused_launch.py#L364)：更新 `test_top_fast_exec_arms_both_legs` 断言 `descend_joint_ptp is True`。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线零真机依赖，全部必过）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
DEVARM=/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp

# 0. 执行前记录 cpp_core / rust_core 基线摘要（工作区含 11-28 既有 3 处未提交改动，本单须零增量）
find $DEVARM/cpp_core $DEVARM/rust_core -type f \( -name '*.hpp' -o -name '*.cpp' -o -name '*.rs' -o -name '*.py' \) \
  | sort | xargs sha256sum > /tmp/task_20261130_04_native_before.sha256

# 1. 语法编译校验
$PY -m py_compile \
  $DEVARM/drivers/robot/grasp_driver.py \
  $DEVARM/utils/grasp_flow.py \
  $DEVARM/utils/side_session.py \
  $DEVARM/scripts/calib/measure_gripper_limit.py

# 2. 架构分层与脚本布局门禁（0 新增 FROZEN_EXCEPTIONS）
$PY -m unittest \
  /mnt/rebot/rebotRS/tests/test_layering.py \
  /mnt/rebot/rebotRS/tests/test_scripts_layout.py

# 3. 上游快照逐字节校验（退出码必须为 0）
$PY /mnt/rebot/rebotRS/scripts/verify_sources.py

# 4. 定向核心单测（必含安全底线 test_gripper_safety.py）
$PY -m pytest -v \
  /mnt/rebot/rebotRS/tests/test_gripper_safety.py \
  /mnt/rebot/rebotRS/tests/test_smooth_descend.py \
  /mnt/rebot/rebotRS/tests/test_fused_launch.py \
  /mnt/rebot/rebotRS/tests/test_side_flag.py \
  /mnt/rebot/rebotRS/tests/test_j1_lead.py \
  /mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py \
  /mnt/rebot/rebotRS/tests/test_oneshot_servo.py \
  /mnt/rebot/rebotRS/tests/test_c2_retarget.py

# 5. 全量离线回归测试（不新增失败）
$PY -m pytest /mnt/rebot/rebotRS/tests/

# 6. 零 C++ / 零 Rust 改动硬断言（校验必须 100% 匹配，0 字节增量）
sha256sum -c --quiet /tmp/task_20261130_04_native_before.sha256 && echo "ZERO_NATIVE_DELTA_OK"
$GIT diff --stat -- reference/reBot-DevArm-Grasp/rust_core/   # 输出必须为空
```

### 3.2 分阶段有支撑真机灰度验收（`Stage A → B → C`）

| 阶段 | 启动命令 / 现场动作 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（强制前置：30 秒夹爪物理全开边界点动实测）** | `$PY scripts/calib/measure_gripper_limit.py --hard-cap 5.2`（先目视闭合零点是否在 `0.00 ± 0.05 rad`，仅偏零时闭合按 `z` 固化 Flash；随后逐按 `++` / `+` 点动至 `>= 5.00 rad`） | 独立支撑在位、夹爪悬空无遮挡、全程目视连杆与两指 | ① 闭爪读数 `0.00 ± 0.05 rad`；② 点动至 `+5.00 rad`（或物理止挡前）全程 `\|torq\| < 0.35 N·m`、连杆无顶死异响；③ **硬门禁**：若实测遇阻停在 `< 5.00 rad`（记 `p_stop`），**必须立刻将 `default.yaml` `angle_open` 下调至 `p_stop - 0.05` 再进 Stage B**；若自由行程 `>= 5.05 rad`，可维持 `5.0`（指令 `4.900 rad`、实达 `~4.89 rad`）或按实测微调至 `5.02` |
| **Stage B（单把录波核验：真开 `4.90 rad` + 异步开爪 + `top` PTP + 抓空融合弧）** | `$PY scripts/main.py --log`（先试抓 1 把近距 `top` 方块，再故意抽走方块触发 1 次 `empty_grasp`） | 独立支撑在位、手握 `Ctrl+Space` 硬件急停、工作半径内无人 | ① 录波 `grip_pos` 达 `>= 4.85 rad`（稳态 `~4.89–4.90 rad`）、开爪耗时 `~0.68–0.75 s`；② `to_pregrasp_ptp` 在开爪发出后立即起步（零死等），到达 `visual_servo` 前两指已完全张开；③ 近距 `top` 下探平稳走 `[PTP] pregrasp→grasp`（无磕桌、无猛顿）；④ `holding` 与 `empty_grasp` 均命中 `[Blended] 回程三合一`（回程 `~1.8–2.4 s`，彻底消灭 `4~5 s` 胶水慢爬） |
| **Stage C（混合连抓稳定性 + `--legacy` 回退核验）** | ① `$PY scripts/main.py --log` 连续抓放 5~8 把（涵盖近距 `top` + 中远距 `side/oblique` + 1 次抓空）；② `$PY scripts/main.py --legacy`（单把核验回退链） | 同上，常规桌面测试块 | ① 连续多把无夹爪超程报警/锁死、无急停误触发、全周期由 `~10.7 s` 压降至 `~5.7–6.5 s`；② `--legacy` 正常回退旧纵向链且退出干净 |

### 3.3 交付复用清单要求
执行完成后，交付报告须附标准复用清单表：`复用文件 | 复用函数或常量 | 行号 | 改动说明`（至少涵盖 `grasp_driver.py::_parse_gripper_kd_close / _STATE_POSITION / open_gripper / _wait_until`、`grasp_flow.py::_pregrasp_ptp / _move_ready_blended / descend_nominal_s`、`side_session.py::_top_fast`、`cpp_core::IkPlannerCore::planPhaseSyncPtp / planBlendedLiftReturn`、`measure_gripper_limit.py::TORQUE_TRIP / store_parameters`）。