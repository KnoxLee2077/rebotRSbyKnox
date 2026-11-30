# 任务书 `20261130-05`：全局安全极限快轨治理、5 档统一运动门面、C++ 测地线极速定价与 AST 封口

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线 commit**：`b50dbd2`（`feat/cpp-rt-core`；工作区已合入 11-27~11-30 演进，经实读核实 `20261130-02` 与 `20261130-04` 核心代码已在工作区生效，本单在其上做零冲突增量）
- **强制解释器与 Git 命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁裸 `python3`）
  - Git：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **遵循规范与关联任务书**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)、[20261130-02 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-02_task_calib_diag_return_and_nbv_phase1.md)、[20261130-03 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md)、[20261130-04 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-04_task_gripper_4p9_async_return_and_top_descend.md)

### 0.2 关联任务书核实与架构/语言边界裁决（C++ vs Rust vs Python）

#### （1）关联任务书交叉核实结论
1. **与 `20261130-04`（夹爪真开 4.90 rad + 异步开爪 + 抓空融合弧 + `top` PTP）**：已实读核实 `04` 单核心改动已在位（[default.yaml:176,603,623](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L603-L623)、[grasp_driver.py:1700](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1700)、[verify_sources.py:265-274,711-720](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L711-L720)）。`04` 单聚焦抓取主链内部提速；本单 `05` 聚焦**主链之外的慢爬孤岛 + 未来所有新运动代码（避障/NBV/新流程）的全局制度与技术封口**，零重叠、零冲突。
2. **与 `20261130-03`（Python 清理 + Rust/C++ 双核下沉 + 巨石拆分）**：`03` 单按能力域划定 `rust_core` 专攻零 Pinocchio 的感知体素/网格/ICP，`cpp_core` 专攻 Pinocchio 候选池批校验与走廊碰撞；本单零改动 `cpp_core/` 与 `rust_core/`，且新建轻量 L4 门面 `utils/motion_exec.py`（独立低耦合），后续与 `03` 单的 `grasp_flow` 拆层天然正向协同。
3. **与 `20261130-02`（标定诊断 + 抓空融合弧 + NBV 几何强化）**：`02` 单强化了 NBV 视角选择与双帧校验，但 [scene_3d_nbv_flow.py:59](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L59) 的运动时长仍硬编码 `NOMINAL_MOVE_S = 3.0`；本单 `T4` 在不改 NBV 几何/门禁/配准逻辑的前提下，将其运动时长接入 `T_fast` 极速定价（受配置开关门控）。

#### （2）C++ vs Rust vs Python 语言边界裁决（基于实测基准）
经本机实读 [ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L110-L168)、[smooth_traj_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L48-L112)、[smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L176-L220)、[bindings_traj.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_traj.cpp#L18-L160) 与 [rust_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/__init__.py#L15-L25) 并实测耗时：

| 候选计算 | 实测耗时（RS URDF 本机） | 语言裁决 | 依据（`ARCHITECTURE.md` §3 / §3b） |
|---|---|---|---|
| 空中自由转移与相移 PTP | C++ `IkPlannerCore::planPhaseSyncPtp` = **`0.023 ms`** | **零改源码直接复用既有 C++** | 已原生实现速度/加速度/急动度下界、J1 相移脱粘滑、弦偏门禁与 `checkPointsBatch` 桌面净空 |
| 抓后/越壁垂直脱桌 + 融合回位 | C++ `IkPlannerCore::planBlendedLiftReturn` | **零改源码直接复用既有 C++** | 已原生支持任意 `T_goal`、`t_lift_min_s`、`min_lift_m`、奇异缩短保护与全路径净空校验 |
| 笛卡尔测地线 20 点安全时长采样 | Python `plan_safe_duration` = **`8.58 ms`** vs C++ `IkPlannerCore::geodesic(20)` = **`0.217 ms`**（**快 `39.5×`**） | **零改源码直接复用既有 C++ `geodesic`**（保留 Python `ik_check` 对拍/假控制器路径） | 既拿满 `39.5×` 原生 C++ 提速，又无需新写 C++ 绑定或与 `20261130-03` 争改 `cpp_core` |
| 6 轴标量极速公式 `T_fast`（4 项 `max`） | NumPy/Python `< 0.02 ms` | **L2 Python (`smooth_motion.py`)** | 远低于 C++ 准入门槛（`>= 10 ms` 或 500 Hz 环内），严守 §3「C++ 准入六条」 |
| 5 档策略路由、急停/trace 编排、`ops` 适配 | 状态机/策略编排 | **L4 Python (`utils/motion_exec.py`)** | `ARCHITECTURE.md` 规定 L3/L4 状态机与编排一律写 Python |
| Rust (`rust_core`) | — | **本单零触碰 Rust** | 按 `ARCHITECTURE.md` §3b 与 `20261130-03`，Rust 仅负责零 Pinocchio 依赖的大规模感知数组/体素/网格/ICP，严禁在 Rust 双叉运动学 |

- **L0~L5 分层与登记三件套**：
  - **L2**：扩展既有 [utils/smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py)（不新增跨层 import，零新增 `FROZEN_EXCEPTIONS`）；
  - **L4**：新增轻量模块 `utils/motion_exec.py`（仅 import L0~L3 及同层 `grasp_flow` 复用真入口），**必须同步登记** [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L30) 与 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L28-L30) `LAYER_MODULES[4]`；
  - **L5**：原地扩展既有 [scripts/analysis/motion_trace_report.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/motion_trace_report.py)（零新增脚本文件，不触碰 `test_scripts_layout.py` 文件集计数），更新 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L44) 描述；新增根测试 `tests/test_motion_policy.py`；
  - **白名单上游登记**：修改 `config/default.yaml` 与 `scripts/main.py` 须在 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L261) `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 补齐 `20261130-05` 注释。

### 0.3 严禁触碰清单与默认回退边界
- **严禁触碰清单**：
  1. **零改底层原生核与上游锁**：严禁修改 `cpp_core/`、`rust_core/`（以执行前 `sha256sum` 零增量为硬门禁）、锁定上游快照（`graspnet_camera_demo.py` 等）、`config/rebotarm_rs.yaml`、`config/calibration/**`、`config/rs_lift_path.json`；
  2. **零改安全底线与已证伪禁区**：严禁弱化 `utils/estop.py`、`utils/safe_exit.py`、`utils/teach_lock.py`、`drivers/robot/grasp_driver.py` 与 `tests/test_gripper_safety.py`；严禁重加 `tau_i` / `fs_assist_nm` 或改 `side_observe_azimuth_blend != 0`；不污染 `yolo.custom_classes`；
  3. **零触碰既有生产速度默认值**：不修改 `config/default.yaml` 中已验证的 `to_pregrasp_*`、`side_descend_*`、`direct_return_*`、`carry_vel_scale`、`robot.gripper.rs.*` 等生产参数；
  4. **未开启/未标定物理包络守恒**：`camera_bracket` 碰撞包络与 `jaw_margin_m` 仍未开启/未标定——`APPROACH` 近距段**严禁**用防慢爬逻辑覆盖业务层显式配置的近距参数，所有近桌/NBV 路径继续强制过 `fingertip_floor_drop_m` / `palm_housing_floor_drop_m` 底板下界与 `TableGateCtx` / `max_line_dev_m` 门禁；
  5. **禁止新增分层豁免**：严禁向 `tests/test_layering.py::FROZEN_EXCEPTIONS` 追加任何条目。
- **默认回退与 fail-closed 边界**：
  - **默认关闭、逐位不变**：`config/default.yaml` 新增 `robot.motion_policy.enabled: false`；`smooth_motion.py` 新增参数默认 `None`/`False`；当 `motion_policy.enabled` 为 `false`（或传入 `--legacy`）时，NBV / `grasp_flow` / `place_flow` / `safe_exit` 全部与既有行为逐位一致；
  - **安全上界永远压过极速下界**：`T_fast` 是 `(vel_cap, acc_cap, jerk_cap, lin_vel_cap)` 四项安全约束的 `max()`，绝不为了“快”突破 `vel_ff_max=2.7 rad/s`、`max_joint_acc=4.0 rad/s²` 或急停滑行安全净高；微小位移（`< 3°~5°`）老实守加速度与急动度上限，不在底层硬压时长；
  - **上电前 fail-closed**：`robot.motion_policy` 任一数值参数为 `bool` / 非数字 / `NaN/Inf` / 越界（如 `vel_scale <= 0` 或算得单轴限速超过 `vel_ff_max`、`max_acc > 4.0`），以及显式开启 `--motion-policy` 与 `--legacy` / `--stop` / `--teach` / `--no-estop` 互斥组合时，在连接电机/上电前立即 `exit 2` / `ValueError` 拒绝启动；
  - **运行时异常与急停安全**：每段经 `motion_exec` 执行的运动均接入 `EStopAbort` + `_estop_ctx` + `_trace_mark`；任一 C++ 规划失败或门禁拒批自动无缝回退到 `T_fast` 定价后的安全路径或报错返回，**携物/下放/回位失败绝不半空松爪**（安全退回 `ready` 或原地刚性保持）。

---

## 一、现状痛点与量化依据

### 1.1 本机 65 份最新真机录波实测（`2026-11-26 ~ 2026-11-30`）

| 关节（MIT `kp`） | 极慢 `< 0.12 rad/s`（中位最大误差 / 卡滞占比） | 中速 `0.12~0.30` | 中高速 `>= 0.30 rad/s` | 实测峰值速度 / 加速度(p99.5) / 力矩 | 工程结论 |
|---|---|---|---|---|---|
| **J1（RS-06, `kp=55`）** | **`0.53°` / 11%**（p90 14%） | `0.46°` / 6% | **`0.42°` / 2%** | `2.30 rad/s` / `3.79 rad/s²` / `2.7 N·m` | 🔴 唯一“越慢误差越大、越快越稳”轴，纹波 `0.13~0.17°` 为 J2/J3 两倍 |
| **J2（RS-06, `kp=180`）** | `0.23°` / 10% | `0.26°` / 5% | `0.33°` / 2% | `1.575 rad/s` / `3.97 rad/s²` / `19.65 N·m`（峰值 `36`） | 🟢 `kp` 够硬，严守 `1.75×` 与 `4.0 rad/s²` 上限，不无脑超限催速 |
| **J3（RS-06, `kp=180`）** | `0.22°` / 11% | `0.21°` / 6% | `0.23°`（p90 `1.53°`）/ 2% | `2.70 rad/s` / `3.89 rad/s²` / `19.26 N·m`（峰值 `36`） | 🟢 严守 `vel_ff_max=2.7` 与 `max_joint_acc=4.0` 硬红线 |
| **J4~J6（RS-00）** | — | — | — | `2.06~2.43 rad/s` / `3.49~4.50 rad/s²` / `1.2~5.06 N·m`（峰值 `14`） | 🟢 `1.75×1.5=2.625 < 2.7 rad/s` 安全贴顶 |

### 1.2 现状痛点清单

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 **缺少全局速度与防慢爬制度约束**，新功能一写出来就默认拍脑袋填 `2.0~3.0 s` 慢爬 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) 仅有安全底线、无运动速度规范；刚写的 [scene_3d_nbv_flow.py:59,420-426](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L59) 直接硬写 `NOMINAL_MOVE_S = 3.0` + 裸调 `move_to_traj` | **T1, T4, T6** |
| **P2** | 🔴 **`plan_safe_duration` 只延长不缩短，且 Python 采样慢 `39.5×`** | [smooth_motion.py:642](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L642) `max(nominal_s, min_required_s)` 放行一切过大 `nominal_s`；未计入 `max_acc` / `jerk_cap`；Python 20 点采样实测 `8.58 ms` vs C++ `IkPlannerCore.geodesic(20)` **`0.217 ms`** | **T2** |
| **P3** | 🔴 **主链外仍散落 26 处实时裸 `move_to_traj` 且 C++ 入口藏在 4117 行巨石中** | `utils/` 实时代码 26 处裸调（`place_flow` 11 处兜底/退刀、`grasp_flow` 8 处退避/重观测/回退、`teach_flow` 4 处、`safe_exit` 2 处、`nbv` 1 处、`side_session` 1 处）；63 份录波显示 `reobserve` J1 `< 5°/s` 占 **66%**（回退 `1.94 s`）、`place_descend [sdk_move]` 拖到 **`2.13 s`**（J1 纹波 **`0.186°`** 全场最高） | **T3, T4** |
| **P4** | 🟡 **缺乏自动化 AST 封口与批量录波速度/卡滞体检入口** | 仓内已有 [test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py) 治理 import 方向、已有 [motion_trace_report.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/motion_trace_report.py) 做单文件报告，但缺“裸 `move_to_traj` 只减不增门禁”与跨批次分段速度/卡滞聚合统计 | **T5, T6** |

### 1.3 全仓 5 档安全极限速度矩阵与路由架构

```text
  业务流程 (grasp_flow / place_flow / scene_3d_nbv_flow / 未来避障)
     │  禁硬编码慢 duration；只传 (target_pose, profile, 安全门禁上下文)
     ▼
  L4 统一运动轻门面: utils/motion_exec.py  (受 robot.motion_policy.enabled 门控)
     ├── TRANSIT      [1.75x | 0.30 m/s | acc 4.0 | jerk 3.5x] ──▶ 空中优先 C++ planPhaseSyncPtp (0.023ms)
     │                                                             需严格直线(如 NBV)走 C++ geodesic + T_fast 快笛卡尔
     ├── LIFT_TRANSIT [1.75x | lift>=0.48s | acc 4.0]          ──▶ C++ planBlendedLiftReturn (先垂直脱桌再融合弧)
     ├── CARRY        [1.35x | 0.22 m/s | acc 3.5 | jerk 1.35x]──▶ C++ Blended/PTP (独立负载加速度上限)
     ├── APPROACH     [1.40x | 0.14 m/s | acc 4.0 | jerk 4.5x] ──▶ 关节 PTP + 严弦偏(3~12mm) + 桌面门禁; 禁覆盖显式近距参数
     └── SAFE_SLOW    [显式 slow_reason 白名单]                ──▶ 仅 safe_exit / estop / touch_test / calib 允许
     │
     ▼  L2 极限安全时长定价器: utils/smooth_motion.py::compute_fast_safe_duration()
        T_fast = max( 1.875*|dq|/v_max, sqrt(5.774*|dq|/a_max), (60*|dq|/j_max)^(1/3), ||dp||/v_lin )
        (优先零改调用 C++ IkPlannerCore.geodesic 0.217ms，无 C++ 时无感退回 Python ik_check)
```

---

## 二、分项实施规范（`T1 ~ T6`）

### `T1`：`AGENTS.md` + `ARCHITECTURE.md` + `config/default.yaml` — 制度红线与 5 档策略配置（`~55 行`）
- **目标文件**：
  - [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)（§4 安全底线后新增「全局安全极限快轨铁律」）
  - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L30)（L4 登记 `motion_exec`；§4 开关矩阵登记 `robot.motion_policy.enabled` / `--motion-policy`）
  - [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L62)（紧邻 `robot.motion_limits` 新增 `robot.motion_policy` 段）
- **具体改动**：
  1. 在 `AGENTS.md` 固化 4 条全局运动纪律：① 禁止在业务流程代码硬编码拍脑袋慢 `duration`（如 `1.5/2.0/3.0 s`）；② 空中自由转移/回位优先复用 C++ `planPhaseSyncPtp` / `planBlendedLiftReturn`；③ 必须走笛卡尔直线时（如 NBV、近距直线）必须走 `compute_fast_safe_duration` / `motion_exec` 按语义档位算极限安全时长 `T_fast`（安全上界永远压过下界，不超 `vel_ff_max=2.7` / `max_joint_acc=4.0`）；④ 仅 `safe_exit` / `estop` / `touch_test` / `scripts/calib` 允许进入 `SAFE_SLOW` 白名单，且受 `tests/test_motion_policy.py` AST 门禁强制守护。
  2. 在 `config/default.yaml` 新增 `robot.motion_policy` 段（**默认 `enabled: false`**，不改任何既有生产键）：
     ```yaml
     motion_policy:
       enabled: false                  # 20261130-05：默认关闭，经 --motion-policy 或显式 true 灰度开启
       use_cpp_geodesic: true          # 启用时优先零改复用 C++ IkPlannerCore.geodesic (0.217 ms)
       j1_stick_warn_deg: 5.0          # |ΔJ1| >= 5° 且实算峰速 < j1_stick_warn_rad_s 打 [MotionPolicy][WARN]
       j1_stick_warn_rad_s: 0.35
       profiles:
         transit:      { vel_scale: 1.75, max_acc: 4.0, jerk_scale: 3.5,  lin_vel_m_s: 0.30, min_duration_s: 0.35, phase_sync: true }
         lift_transit: { vel_scale: 1.75, max_acc: 4.0, jerk_scale: 3.5,  lin_vel_m_s: 0.30, min_duration_s: 0.48, phase_sync: true }
         carry:        { vel_scale: 1.35, max_acc: 3.5, jerk_scale: 1.35, lin_vel_m_s: 0.22, min_duration_s: 0.45, phase_sync: true }
         approach:     { vel_scale: 1.40, max_acc: 4.0, jerk_scale: 4.5,  lin_vel_m_s: 0.14, min_duration_s: 0.45, phase_sync: false }
     ```
  3. 同步在 `scripts/main.py` CLI 补 `--motion-policy` 可选标志（默认 `False`）：与 `--legacy` / `--stop` / `--teach` / `--no-estop` 互斥时上电前 `exit 2` fail-closed；开启时在内存置 `cfg["robot"]["motion_policy"]["enabled"] = True` 并触发启动前配置校验。

---

### `T2`：`utils/smooth_motion.py`（L2）— 极限安全时长 `T_fast` 定价器与 C++ `geodesic` 零改复用（`~95 行`）
- **目标文件**：
  - L2 [utils/smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L572-L734)
- **具体改动**（全部向后兼容，既有 `plan_safe_duration` / `plan_safe_duration_joint` 默认行为逐位不变）：
  1. 新增纯数值函数 `min_quintic_duration(dq: np.ndarray, max_joint_vel: float | Sequence[float] | np.ndarray, *, max_acc: float = 4.0, max_joint_jerk: Optional[float | Sequence[float] | np.ndarray] = None, dist_m: float = 0.0, max_lin_vel_m_s: Optional[float] = None, min_duration_s: float = 0.0) -> tuple[float, dict[str, Any]]`：
     - 精确按五次多项式四项硬约束计算安全最短时长：
       - 速度项：`1.875 * |dq_i| / v_max_i`
       - 加速度项：`sqrt(5.7735 * max(|dq|) / max_acc)`
       - 急动度项（可选）：`(60.0 * |dq_i| / j_max_i)^(1/3)`
       - 线速度项（可选）：`dist_m / max_lin_vel_m_s`
     - 取四项与 `min_duration_s` 的最大值作为 `T_fast`，并标明主导瓶颈（`limiting_factor`: `"vel" | "acc" | "jerk" | "lin_vel" | "floor"`）与 `j1_peak_vel_rad_s`；非法输入（`bool` / `NaN/Inf` / `<=0`）抛 `ValueError` fail-closed。
  2. 新增 `plan_fast_cartesian_duration(ik_check, q_seed, T_start, T_goal, *, max_joint_vel, max_acc=4.0, max_joint_jerk=None, max_lin_vel_m_s=None, min_duration_s=0.35, n_samples=20, cpp_core_planner=None, max_duration_s=None) -> tuple[Optional[float], dict[str, Any]]`：
     - 若传入 `cpp_core_planner`（既有 `IkPlannerCore` 实例）且具 `geodesic` 方法：直接调 `qs, reason = cpp_core_planner.geodesic(T0, T1, q_seed, n_samples)`（**实测 `0.217 ms`，较 Python 快 `39.5×`**）；否则沿用既有 SE3 插值 + `ik_check` 采样链（供假控制器离线单测与对拍）；
     - 基于采样路径最大单步关节增量 `max_dq_step * (n_samples - 1)` 与相邻二阶差分估算加速度约束，结合 `max_lin_vel_m_s` 与 `min_duration_s` 返回最小安全时长 `T_fast`（**安全上界永远压过任何缩短意图**，`max_duration_s` 仅用于记录 `clamped` 诊断或对大于 `T_fast` 的外部 `nominal_s` 生效，绝不把结果压到低于安全下限）；
     - 同步检查 J1 低速告警：`if |ΔJ1| >= 5° and j1_peak_vel < 0.35 rad/s`，在 `info["j1_stick_warning"] = True` 供调用方记录日志。
  3. 既有 `plan_safe_duration` 与 `plan_safe_duration_joint` 保持原签名与返回值逐位不变，确保 `safe_exit` 及全仓既有单测零回归。

---

### `T3`：新增 `utils/motion_exec.py`（L4）— 5 档统一运动轻门面与配置 fail-closed 解析（`~180 行`）
- **目标文件**：
  - 新增 L4 `reference/reBot-DevArm-Grasp/utils/motion_exec.py`
  - 登记 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L30) 与 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L28-L30)
- **具体设计**（薄门面、高复用、零破坏 `ops` 契约）：
  1. **强校验配置解析** `parse_motion_policy_config(cfg: Optional[dict[str, Any]]) -> MotionPolicyConfig`：
     - 缺省或 `enabled: false` 返回默认关闭配置；
     - `enabled: true` 时校验全部 4 个业务档位参数（`vel_scale > 0`、`max_acc in (0, 4.0]`、`jerk_scale > 0`、`lin_vel_m_s > 0`、`min_duration_s >= 0.20`），且校核 `max(base_joint_vel * vel_scale) <= vel_ff_max + 1e-6`（对齐 `default.yaml:67` `2.7 rad/s` 硬顶），任一越界或 `bool`/`NaN` 在上电前抛 `ValueError` fail-closed。
  2. **5 档枚举与统一执行入口**：
     - `MotionProfile = Literal["TRANSIT", "LIFT_TRANSIT", "CARRY", "APPROACH", "SAFE_SLOW"]`；
     - `SAFE_SLOW_WHITELIST = frozenset({"rest_settle", "estop_recover", "calib_probe", "touch_test"})`：调用 `profile="SAFE_SLOW"` 必须显式传 `slow_reason` 且在白名单内，否则抛 `ValueError`。
     - `execute_pose_move(*, controller, grasp_driver, T_goal, profile, cfg, ops=None, table_z_m=None, max_line_dev_m=None, prefer_cartesian=False, explicit_duration_s=None, slow_reason=None, trace_tag=None, estop_label=None, log=print) -> MotionResult`：
       - 全程接入 `_estop_check()`（`EStopAbort` 透传）、`_estop_ctx(estop_label)` 与 `_trace_mark(grasp_driver, trace_tag)`；
       - **复用既有真入口与 `ops`**：内部优先经注入的 `ops.pregrasp_ptp` / `ops.blended_lift_to_pose` / `ops.wait_motion`（缺失时回退 `grasp_flow._pregrasp_ptp` / `_blended_lift_to_pose` / `_wait_motion`），完整保留全部既有单测 monkeypatch 契约；
       - **路由规则**：
         - `LIFT_TRANSIT`：先调 `blended_lift_to_pose`（C++ `planBlendedLiftReturn`，`vel_scale=1.75`）；失败返回 `ok=False` 由调用方按安全策略退回或刚性保持（绝不半空松爪）；
         - `TRANSIT` / `CARRY`：
           - 当 `prefer_cartesian=False`：先按该档位倍率 + `T_fast` 标称调 `pregrasp_ptp(..., phase_sync=True)`（C++ `planPhaseSyncPtp` `0.023 ms`），门禁拒批时再退回 `T_fast` 定价后的快笛卡尔 `move_to_traj`；
           - 当 `prefer_cartesian=True`（如 NBV 严格保直线/视野场景）：直接用 `plan_fast_cartesian_duration`（复用 C++ `geodesic` `0.217 ms`）算出最短安全时长 `T_fast`，再走 `controller.move_to_traj(*pose6d, duration=T_fast)` + `wait_motion`；
         - `APPROACH`：若调用方提供 `explicit_duration_s`（如已验证的 `side_descend_*` / `place_descend_*`），**严禁覆盖显式近距参数**；先走带严弦偏门禁（`max_line_dev_m`）与实时 `table_z_m` 的 `pregrasp_ptp(..., phase_sync=False)`，拒批时退回 `T_fast`（或显式时长）快笛卡尔；
         - `SAFE_SLOW`：校验 `slow_reason in SAFE_SLOW_WHITELIST` 后按 `explicit_duration_s` 执行。
     - 每次执行返回结构化 `MotionResult(ok, engine, profile, duration_s, used_cpp_geodesic, j1_stick_warning, reason)` 便于日志与离线单测断言。

---

### `T4`：首批迁移 3 大慢爬孤岛（受 `motion_policy.enabled` 门控，`~90 行`）
- **目标文件**：
  1. L4 [utils/scene_3d_nbv_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L56-L60)、[L419-L431](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L419-L431)：
     - 保留 `NOMINAL_MOVE_S = 3.0` 供 `motion_policy.enabled=False` 逐位兼容；
     - 当 `motion_policy.enabled=True` 时，`make_hardware_live_factory` 的 `plan_duration` 与 `move_to` 走 `motion_exec` `TRANSIT` 档（`prefer_cartesian=True` 严保直线与镜头轨迹不弧线扫撞，并经 C++ `geodesic` + `T_fast` 将 `3.0 s` 慢爬压缩至 `~0.6~1.1 s` 极限安全时长），继续严守既有 `TABLE_CLEARANCE_M=0.04`、`MAX_OPTICAL_TILT_DEG=45°` 与 `fingertip/palm_housing_floor_drop_m` 门禁。
  2. L4 [utils/grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2183-L2197)、[L2599-L2609](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2599-L2609)、[L3755-L3764](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3755-L3764)：
     - 当 `motion_policy.enabled=True` 时：
       - `_reobserve` 笛卡尔回退（原硬写 `duration=2.0`）改走 `motion_exec` `TRANSIT` 档（`prefer_cartesian=True`，动态 `T_fast` 定价）；
       - `_retreat_to_ready` 与 `_retry_grasp` 的 `retreat_pregrasp`（原硬写 `duration=1.5`）改走 `motion_exec` `APPROACH` 档（`prefer_cartesian=True`，动态 `T_fast` + 安全下限，不覆盖既有退避路径几何，失败仍保持当前构型绝不盲回）。
     - **不动 `20261130-04` 已改好的异步开爪、抓空融合弧与 `top` PTP 主链**。
  3. L4 [utils/place_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L151)、[L423](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L423)、[L533,560,607](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L533-L607)、[L836,862,891,897,931](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L836-L931)：
     - 当 `motion_policy.enabled=True` 时，将旧静态 `dur_carry = 1.8` 及 PTP/Blended 拒批后的笛卡尔兜底分支统一改经 `motion_exec` 对应档位（`CARRY` / `APPROACH` / `LIFT_TRANSIT` 的 `T_fast` 快笛卡尔），消灭回退瞬间跌回慢爬的断崖，同时保持“下放/移载失败绝不松爪、携物安全退回 `ready`”铁律不变。

---

### `T5`：扩展 `scripts/analysis/motion_trace_report.py`（L5）— 批量录波速度/卡滞量化审计（`~75 行`）
- **目标文件**：
  - L5 [scripts/analysis/motion_trace_report.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/motion_trace_report.py#L412-L438)
  - [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L44)（同步补充 `--speed-audit` 用法说明）
- **具体改动**（改原脚本、不新建重复文件）：
  1. 新增纯离线批量统计函数 `speed_audit_traces(paths: Sequence[Path], *, j1_slow_deg_s: float = 5.0) -> dict[str, Any]` 与 CLI 选项 `--speed-audit <glob_or_dir>`（可配合 `--json` 输出）：
     - 按 `_trace_mark`（区分逻辑段与 `[sdk_move]`）汇总样本数 `N`、中位/p90 时长、各轴中位位移 `dJ1..dJ3`、J1 `< 5°/s` 停留占比、J1/J2/J3 高频纹波与按速度分桶（`<0.12 / 0.12-0.30 / >=0.30 rad/s`）的跟踪误差与卡滞占比、以及全批次各轴峰值 `|qd_cmd| / p99.5 |qdd_cmd| / max |tau_meas|`；
     - 同步扩展 `--selftest` 覆盖合成慢爬 vs 快轨两条轨迹的 `speed_audit_traces` 断言。
  2. 该输出同时作为 **Phase 0 历史基线** 与 **Stage B/C 真机灰度验收量化判据**。

---

### `T6`：新增 `tests/test_motion_policy.py`（AST 封口 + 全套离线单测）与上游登记（`~190 行`）
- **目标文件**：
  - 新增 `tests/test_motion_policy.py`（纯离线零真机依赖）
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L261)（为 `config/default.yaml` 与 `scripts/main.py` 补齐 `20261130-05` 注释）
- **必须覆盖的离线测试集**：
  1. **AST 运动策略门禁（照搬 `test_layering.py` 只减不增机制）**：
     - 纯 AST 扫描 `reference/reBot-DevArm-Grasp/utils/*.py` 与 `scripts/main.py` 中所有 `.move_to_traj(` 调用点（按 `(module, enclosing_func)` 计数登记）；
     - 唯一豁免门面为 `motion_exec`（以及 `estop` 内的 mock shim）；
     - 历史尚未迁移的调用点冻结进 `FROZEN_RAW_MOVE_EXCEPTIONS`（附原因说明）：**严禁新增任何新模块/新函数里的裸 `move_to_traj`；每迁走一处后若未同步缩减冻结表同样红灯失败（防名单陈旧）**；
     - 同时静态拦截业务模块（非 `safe_exit / estop / touch_test / calib`）调用 `profile="SAFE_SLOW"`。
  2. **L2 `T_fast` 与 C++ `geodesic` 对拍测试**：
     - 验证速度 / 加速度 / 急动度 / 线速度四项主导瓶颈与边界公式精度（`< 1e-12`）；
     - 验证安全上界永远压过任何缩短意图（绝不产出超过 `max_joint_vel` 或 `max_acc` 的时长）；
     - 在真实 RS URDF 上对拍 `plan_fast_cartesian_duration(..., cpp_core_planner=core)` vs Python `ik_check`（误差 `< 1e-6 s`）并校验 `used_cpp_geodesic=True`；
     - 验证 `bool / NaN / Inf / <=0` fail-closed 抛 `ValueError`。
  3. **L4 `motion_exec` 5 档路由与安全契约测试**（假控制器 + 注入 `ops`）：
     - `TRANSIT` 默认走 `ops.pregrasp_ptp(phase_sync=True)`，拒批无缝回退 `T_fast` 快笛卡尔；`prefer_cartesian=True` 直接走 `T_fast` 快笛卡尔且时长远短于 `3.0 s`；
     - `LIFT_TRANSIT` 走 `ops.blended_lift_to_pose`；`CARRY` 施加独立 `1.35× / 3.5 rad/s²` 限幅；`APPROACH` 绝不覆盖显式 `explicit_duration_s`；`SAFE_SLOW` 缺白名单 `slow_reason` 抛 `ValueError`；
     - `EStopAbort` 100% 透传不吞异常；`motion_policy.enabled=False` 时 `nbv / grasp_flow / place_flow` 与既有行为逐位一致；
     - `config/default.yaml` 契约校验：`robot.motion_policy.enabled is False`，各档 `max(vel_scale * base_vel) <= vel_ff_max (2.7)` 且 `max_acc <= 4.0`；`--motion-policy` 与 `--legacy/--stop/--teach/--no-estop` 互斥上电前 `exit 2`。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线零真机依赖，全部必过）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
DEVARM=/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp

# 0. 执行前记录 cpp_core / rust_core 基线摘要（本单须 0 字节增量）
find $DEVARM/cpp_core $DEVARM/rust_core -type f \( -name '*.hpp' -o -name '*.cpp' -o -name '*.rs' -o -name '*.py' \) \
  | sort | xargs sha256sum > /tmp/task_20261130_05_native_before.sha256

# 1. 语法编译校验
$PY -m py_compile \
  $DEVARM/utils/smooth_motion.py \
  $DEVARM/utils/motion_exec.py \
  $DEVARM/utils/scene_3d_nbv_flow.py \
  $DEVARM/utils/grasp_flow.py \
  $DEVARM/utils/place_flow.py \
  $DEVARM/scripts/main.py \
  $DEVARM/scripts/analysis/motion_trace_report.py

# 2. 架构分层与脚本布局门禁（0 新增 FROZEN_EXCEPTIONS，motion_exec 已登记 L4）
$PY -m unittest \
  /mnt/rebot/rebotRS/tests/test_layering.py \
  /mnt/rebot/rebotRS/tests/test_scripts_layout.py

# 3. 上游快照逐字节校验（退出码必须为 0）
$PY /mnt/rebot/rebotRS/scripts/verify_sources.py

# 4. 录波审计脚本离线自检
$PY $DEVARM/scripts/analysis/motion_trace_report.py --selftest

# 5. 定向核心单测（含新增 AST 门禁 + 安全底线 + 受影响套件）
$PY -m pytest -v \
  /mnt/rebot/rebotRS/tests/test_motion_policy.py \
  /mnt/rebot/rebotRS/tests/test_gripper_safety.py \
  /mnt/rebot/rebotRS/tests/test_smooth_descend.py \
  /mnt/rebot/rebotRS/tests/test_scene_3d_nbv_live.py \
  /mnt/rebot/rebotRS/tests/test_pick_and_place.py \
  /mnt/rebot/rebotRS/tests/test_fused_launch.py \
  /mnt/rebot/rebotRS/tests/test_side_flag.py \
  /mnt/rebot/rebotRS/tests/test_j1_lead.py \
  /mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py

# 6. 全量离线回归测试（不新增失败）
$PY -m pytest /mnt/rebot/rebotRS/tests/

# 7. 零 C++ / 零 Rust 改动硬断言（校验必须 100% 匹配，0 字节增量）
sha256sum -c --quiet /tmp/task_20261130_05_native_before.sha256 && echo "ZERO_NATIVE_DELTA_OK"
$GIT diff --stat -- reference/reBot-DevArm-Grasp/rust_core/
```

### 3.2 分阶段有支撑真机灰度验收（`Stage A → B → C`）

| 阶段 | 启动命令 / 现场动作 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（离线基线固化 + 无运动干跑）** | ① `$PY scripts/analysis/motion_trace_report.py --speed-audit Log/trace/` 导出改造前量化基线；② `$PY scripts/analysis/scene_3d_nbv_live.py --no-motion` 核验 NBV 预测时长与门禁 | 零上电 / 无真实运动 | ① 基线报告准确输出各段中位耗时与 J1 `< 5°/s` 占比；② NBV 预测时长由硬编码 `3.0 s` 降至 `~0.6~1.2 s`，所有桌面净空/倾角门禁无放宽 |
| **Stage B（显式 `--motion-policy` 有支撑单次灰度）** | ① `$PY scripts/main.py --scene-3d --motion-policy --log` 点选 1 物体按 `N` 测 1 次 NBV 往返；② 同命令测 1 把抓取 + 1 把 `--place --motion-policy --log` 放置 | 独立支撑在位、手握 `Ctrl+Space` 硬件急停、工作半径内无人 | ① NBV 往返直线平稳无扫撞、单程 `~0.7~1.2 s`（告别 3.0 s 慢爬）；② 录波峰值 `|qd| <= 2.7 rad/s`、`p99.5 |qdd| <= 4.0 rad/s²`、`track_err < 12°` 零急停误触发；③ 放置携物/兜底段平滑无甩脱、失败不松爪 |
| **Stage C（多把稳定性回归 + 默认关闭对照）** | ① `$PY scripts/main.py --motion-policy --log` 连续 5~8 把（含重观测/退避/NBV）并跑 `--speed-audit` 对比基线；② 裸跑 `$PY scripts/main.py` 与 `--legacy` 核验默认逐位不变 | 同上，常规桌面测试块 | ① `--speed-audit` 证实目标慢段耗时下降且 J1 `< 5°/s` 占比降低、J2/J3 无跟踪误差恶化；② 是否将 `default.yaml` 中 `motion_policy.enabled` 切为 `true` 由用户审阅 Stage C 录波后另行决定，执行阶段不擅自改默认 |

### 3.3 交付复用清单要求
执行交付报告须附标准复用清单表：`复用文件 | 复用函数或常量 | 行号 | 改动说明`，至少涵盖：
- `cpp_core/include/ik_planner_core.hpp`（`IkPlannerCore::planPhaseSyncPtp / planBlendedLiftReturn / geodesic`，零改动直接复用）；
- `utils/smooth_motion.py`（`plan_safe_duration / plan_safe_duration_joint / _as_joint_vel_limits`，原文件增量扩展 `T_fast`）；
- `utils/grasp_flow.py`（`_pregrasp_ptp / _blended_lift_to_pose / _controller_cpp_planner_bundle / get_max_joint_vel / get_max_joint_jerk`）；
- `scripts/analysis/motion_trace_report.py`（`load_trace / analyze / stick_slip_events`，原文件扩展 `--speed-audit`）；
- `tests/test_layering.py`（AST 纯静态扫描 + `FROZEN_EXCEPTIONS` 只减不增门禁范式）。
