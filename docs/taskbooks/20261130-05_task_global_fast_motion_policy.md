# 任务书 `20261130-05`（Rev.1）：全局安全极限快轨治理、5 档统一运动门面、C++ 测地线极速定价与 AST 封口

> **Rev.1 修订说明（2026-11-30 23:56）**：已逐项对照 HEAD `15ce958` 源码实读核验并合入全部 8 项复核修订（4 项 🔴 阻断级：笛卡尔曲率加速度公式 + C++ 60 点采样 + `1.15×` 速度系数 + IK/奇异拒批保旧时长、`legacy_duration_s` 收入门面让冻结表真缩减、函数内模块属性导入防循环导入与保 `patch.object`、显式 `motion_policy` 参数透传禁全局；4 项 🟡 增强级：Stage B 改用 `p99 <= +0.10°` + 零 `vel_ff` 裁剪判据、修正失效函数归属/行号并要求按模式 grep 定位与 `_pregrasp_ptp` 前置预乘 `vel_scale`、NBV 限 `0.20 m/s` + 直线-物体 AABB 净距检查、`place_flow` 兜底显式 `prefer_cartesian=True`）及 §0.4 并发隔离/合入顺序与标定目录防丢要求。

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线 commit**：`15ce958`（`feat/cpp-rt-core`；含 `4faa91e` 20261127-05..20261130-04 + 03 T1–T3、`4d6ce83` 05 初稿、`ad32d08` 03 T4、`15ce958` 04 复审修复）
- **强制解释器与 Git 命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁裸 `python3`）
  - Git：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **遵循规范与关联任务书**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)、[20261130-02 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-02_task_calib_diag_return_and_nbv_phase1.md)、[20261130-03 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md)、[20261130-04 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-04_task_gripper_4p9_async_return_and_top_descend.md)

### 0.2 关联任务书核实与架构/语言边界裁决（C++ vs Rust vs Python）

#### （1）关联任务书交叉核实结论
1. **与 `20261130-04`（夹爪真开 4.90 rad + 异步开爪 + 抓空融合弧 + `top` PTP）**：已落地固化至 `4faa91e` + `15ce958`。`04` 单聚焦抓取主链内部提速；本单 `05` 聚焦**主链之外的慢爬孤岛 + 未来所有新运动代码（避障/NBV/新流程）的全局制度与技术封口**，零重叠、零冲突。
2. **与 `20261130-03`（Python 清理 + Rust/C++ 双核下沉 + 巨石拆分）**：`03` 单 `T1~T4` 已推进至 `ad32d08`（且主工作区当前存在 `03` 后续未提交改动）。本单零改动 `cpp_core/` 与 `rust_core/`，且新建轻量 L4 门面 `utils/motion_exec.py`；**本单必须在 `03` 的 `T7/T8`（拆 `grasp_flow.py`）之前合入**，让 `T8` 直接复用 `motion_exec`，避免返工。
3. **与 `20261130-02`（标定诊断 + 抓空融合弧 + NBV 几何强化）**：`02` 单强化了 NBV 视角选择与双帧校验，但 [scene_3d_nbv_flow.py:59](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L59) 仍硬编码 `NOMINAL_MOVE_S = 3.0`；本单 `T4` 在不改 NBV 视觉配准逻辑的前提下，将其运动接入 `motion_exec` 并补齐直线-物体 AABB 净距保护。

#### （2）C++ vs Rust vs Python 语言边界裁决（基于本机实测基准）
经本机实读 [ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L110-L168)、[smooth_traj_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L48-L112)、[smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L176-L220)、[bindings_traj.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_traj.cpp#L18-L160) 与 [rust_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/__init__.py#L15-L25) 并实测耗时：

| 候选计算 | 实测耗时（RS URDF 本机） | 语言裁决 | 依据（`ARCHITECTURE.md` §3 / §3b） |
|---|---|---|---|
| 空中自由转移与相移 PTP | C++ `IkPlannerCore::planPhaseSyncPtp` = **`0.023 ms`** | **零改源码直接复用既有 C++** | 已原生实现速度/加速度/急动度下界、J1 相移脱粘滑、弦偏门禁与 `checkPointsBatch` 桌面净空 |
| 抓后/越壁垂直脱桌 + 融合回位 | C++ `IkPlannerCore::planBlendedLiftReturn` | **零改源码直接复用既有 C++** | 已原生支持任意 `T_goal`、`t_lift_min_s`、`min_lift_m`、奇异缩短保护与全路径净空校验 |
| 笛卡尔测地线安全时长采样（含曲率二阶差分） | Python 20 点 = **`8.58 ms`** vs C++ `IkPlannerCore::geodesic(20)` = **`0.217 ms`**（**快 `39.5×`**）；升级到 **`n=60` 点仅 `~0.65 ms`** | **零改源码直接复用既有 C++ `geodesic(60)`**（保留 Python `ik_check` 对拍/假控制器路径） | 高密度 60 点采样保二阶曲率差分精度且仅 `~0.65 ms`，无需新写 C++ 绑定，也不与 `03` 抢改 `cpp_core` |
| 6 轴标量极速公式 `T_fast`（含曲率加速度项） | NumPy/Python `< 0.03 ms` | **L2 Python (`smooth_motion.py`)** | 远低于 C++ 准入门槛（`>= 10 ms` 或 500 Hz 环内），严守 §3「C++ 准入六条」 |
| 5 档策略路由、急停/trace 编排、`ops` 适配 | 状态机/策略编排 | **L4 Python (`utils/motion_exec.py`)** | `ARCHITECTURE.md` 规定 L3/L4 状态机与编排一律写 Python |
| Rust (`rust_core`) | — | **本单零触碰 Rust** | 按 `ARCHITECTURE.md` §3b 与 `20261130-03`，Rust 仅负责零 Pinocchio 依赖的大规模感知数组/体素/网格/ICP，严禁在 Rust 双叉运动学 |

- **L0~L5 分层与登记三件套**：
  - **L2**：扩展既有 [utils/smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py)（不新增跨层 import，零新增 `FROZEN_EXCEPTIONS`）；
  - **L4**：新增轻量模块 `utils/motion_exec.py`（**严禁模块顶层 import `grasp_flow`**，仅在函数体内延迟 `from utils import grasp_flow as _gf` 并按模块属性调用），**必须同步登记** [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L30) 与 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L28-L30) `LAYER_MODULES[4]`；
  - **L5**：原地扩展既有 [scripts/analysis/motion_trace_report.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/motion_trace_report.py)（复用 `utils/motion_trace.py` 的 `load_trace` / `stick_slip_events`，零新增脚本文件，不触碰 `test_scripts_layout.py` 文件集计数），更新 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L44) 描述；新增根测试 `tests/test_motion_policy.py`；
  - **白名单上游登记**：修改 `config/default.yaml` 与 `scripts/main.py` 须在 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L261) `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 补齐 `20261130-05` 注释。

### 0.3 严禁触碰清单与默认回退边界
- **严禁触碰清单**：
  1. **零改底层原生核与上游锁**：严禁修改 `cpp_core/`、`rust_core/`（以独立基线 `sha256sum` 零增量为硬门禁）、锁定上游快照（`graspnet_camera_demo.py` 等）、`config/rebotarm_rs.yaml`、`config/calibration/**`、`config/rs_lift_path.json`；
  2. **零改安全底线与已证伪禁区**：严禁弱化 `utils/estop.py`、`utils/safe_exit.py`、`utils/teach_lock.py`、`drivers/robot/grasp_driver.py` 与 `tests/test_gripper_safety.py`；严禁重加 `tau_i` / `fs_assist_nm` 或改 `side_observe_azimuth_blend != 0`；不污染 `yolo.custom_classes`；
  3. **零触碰既有生产速度默认值**：不修改 `config/default.yaml` 中已验证的 `to_pregrasp_*`、`side_descend_*`、`direct_return_*`、`carry_vel_scale`、`robot.gripper.rs.*` 等生产参数；
  4. **未开启/未标定物理包络守恒**：`camera_bracket` 碰撞包络与 `jaw_margin_m` 仍未开启/未标定——`APPROACH` 近距段**严禁**覆盖业务层显式配置的近距参数，所有近桌/NBV 路径继续强制过 `fingertip_floor_drop_m` / `palm_housing_floor_drop_m` 底板下界与 `TableGateCtx` / `max_line_dev_m` 门禁，且 NBV 直线段新增与目标物体 AABB 最小净距检查；
  5. **禁止新增分层豁免 & 禁止模块级全局策略状态**：严禁向 `tests/test_layering.py::FROZEN_EXCEPTIONS` 追加条目；严禁在 `motion_exec.py` 或 `grasp_flow.py` 中使用模块级全局变量传递 `motion_policy`。
- **默认回退与 fail-closed 边界**：
  - **默认关闭、逐位不变**：`config/default.yaml` 新增 `robot.motion_policy.enabled: false`；`smooth_motion.py` 新增参数默认 `None`/`False`；业务调用点通过 `execute_pose_move(..., motion_policy=..., legacy_duration_s=...)` 统一收口——当 `motion_policy is None` 或 `not motion_policy.enabled`（或传入 `--legacy`）时，门面内部按 `legacy_duration_s` 直接执行原 `move_to_traj` + `wait_motion`，结果逐位不变；
  - **安全上界永远压过极速下界**：笛卡尔路径 `T_fast` 强制计入关节空间曲率加速度项 `1.875²·max|q''(s)| + 5.7735·max|q'(s)|` 与 `1.15×` 速度安全系数，绝不突破 `vel_ff_max=2.7 rad/s`、`max_joint_acc=4.0 rad/s²` 或急停滑行安全净高；**若 PTP 是因 IK / 奇异 / 限位被拒转入笛卡尔兜底，直接沿用 `legacy_duration_s` 不压短时长**；
  - **上电前 fail-closed**：`robot.motion_policy` 任一数值参数为 `bool` / 非数字 / `NaN/Inf` / 越界（如 `vel_scale <= 0` 或算得单轴限速超过 `vel_ff_max`、`max_acc > 4.0`、`nbv_lin_vel_m_s <= 0`），以及 `--motion-policy` 与 `--legacy` / `--stop` / `--teach` / `--no-estop` 互斥组合时，在连接电机/上电前立即 `exit 2` / `ValueError` 拒绝启动；
  - **运行时异常与急停安全**：每段经 `motion_exec` 执行的运动均接入 `EStopAbort` + `_estop_ctx` + `_trace_mark`；任一规划失败或门禁拒批自动安全回退或返回 `ok=False`，**携物/下放/回位失败绝不半空松爪**（安全退回 `ready` 或原地刚性保持）。

### 0.4 执行时机、并发隔离与定位纪律（⚠️ 执行前必读）
1. **并发工作区隔离**：当前主工作区存在 `20261130-03` 未提交改动（`place_grid.rs`、`scene3d.rs`、`place_plan.py`、`test_rust_core_parity.py` 等）。**严禁与 `03` 在同一脏工作区混改**——必须等待 `03` 完成当前阶段提交，或在独立 `git worktree` 中执行本单 `05`，确保 `cpp_core/` 与 `rust_core/` 零增量 `sha256sum` 门禁真实可信。
2. **合入顺序**：本单 `05` 必须在 `20261130-03` 的 `T7/T8`（拆分 `grasp_flow.py`）**之前合入**，使 `03 T8` 直接复用 `utils/motion_exec.py`，避免重复改造。
3. **未跟踪标定资产保护**：`reference/reBot-DevArm-Grasp/config/calibration/` 目前为未跟踪目录（内含手眼标定 `hand_eye.npz` 与 Insta360 外参）。建 worktree 或执行任何 git 操作前**务必先备份**该目录，严禁执行 `git clean`。
4. **按符号/模式 grep 定位**：`grasp_flow.py`（当前 4,224 行）近期频繁演进，执行阶段修改任何函数或调用点时，**必须按函数名与代码模式 grep 定位，严禁按本文历史参考行号盲改**。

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
| **P1** | 🔴 **缺少全局速度与防慢爬制度约束**，新功能一写出来就拍脑袋填 `2.0~3.0 s` 慢爬 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) 无全局运动速度规范；[scene_3d_nbv_flow.py:59,427](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L59) 硬写 `NOMINAL_MOVE_S = 3.0` + 裸调 `move_to_traj`，且 NBV 直线路径缺目标物体包围盒净距检查 | **T1, T4, T6** |
| **P2** | 🔴 **`plan_safe_duration` 只延长不缩短，缺少弯曲测地线曲率加速度项且 Python 采样慢** | [smooth_motion.py:642](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L642) `max(nominal_s, min_required_s)` 放行一切过大 `nominal_s`；未计入 `q''(s)·ṡ²` 曲率加速度；Python 20 点采样 `8.58 ms` vs C++ `IkPlannerCore.geodesic(20)` `0.217 ms`（60 点仅 `~0.65 ms`） | **T2** |
| **P3** | 🔴 **主链外仍散落 26 处实时裸 `move_to_traj`，且 `retreat`/`retry` 无 `cfg` 入口** | `utils/` 实时代码 26 处裸调（`place_flow` 11 处兜底/退刀、`grasp_flow` 8 处退避/重观测/回退、`teach_flow` 4 处、`safe_exit` 2 处、`nbv` 1 处、`side_session` 1 处）；`_retreat_to_ready`（[grasp_flow.py:2162](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2162)）与 `_retry_grasp`（[L2513](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2513)）无 `cfg` 参数；63 份录波显示 `reobserve` J1 `< 5°/s` 占 **66%**（回退 `duration=2.0` 实测 `1.94 s`）、`place_descend [sdk_move]` 拖到 **`2.13 s`**（J1 纹波 **`0.186°`**） | **T3, T4** |
| **P4** | 🟡 **缺乏自动化 AST 封口与批量录波 p99 / `vel_ff` 裁剪体检入口** | 仓内缺“裸 `move_to_traj` 只减不增门禁”与跨批次分段 p99 跟踪误差 / `vel_ff` 裁剪 / J1 卡滞聚合统计 | **T5, T6** |

### 1.3 全仓 5 档安全极限速度矩阵与路由架构

```text
  scripts/main.py 上电前解析一次: motion_policy = parse_motion_policy_config(cfg)
     │  显式关键字透传 motion_policy (严禁模块级全局变量!)
     ▼
  业务流程 (grasp_flow / place_flow / scene_3d_nbv_flow / 未来避障)
     │  删除裸 controller.move_to_traj；统一调 execute_pose_move(..., legacy_duration_s=...)
     ▼
  L4 统一运动轻门面: utils/motion_exec.py  (函数内延迟 from utils import grasp_flow as _gf)
     ├── [motion_policy 关/None] ──▶ 门面内部按 legacy_duration_s 走原 move_to_traj（逐位不变，且业务层零残留）
     ├── TRANSIT      [1.75x | 0.30 m/s (NBV Stage B 限 0.20) | acc 4.0 | jerk 3.5x]
     │                └─ 空中优先 C++ planPhaseSyncPtp (0.023ms，前置预乘 vel_scale)
     │                └─ 需严格直线(如 NBV)走 C++ geodesic(60) + 含曲率 T_fast 快笛卡尔 + AABB 净距门禁
     ├── LIFT_TRANSIT [1.75x | lift>=0.48s | acc 4.0]          ──▶ C++ planBlendedLiftReturn
     ├── CARRY        [1.35x | 0.22 m/s | acc 3.5 | jerk 1.35x]──▶ C++ Blended/PTP (独立负载上限)
     ├── APPROACH     [1.40x | 0.14 m/s | acc 4.0 | jerk 4.5x] ──▶ 关节 PTP + 严弦偏 + 桌面门禁; 禁覆盖显式近距参数
     └── SAFE_SLOW    [显式 slow_reason 白名单]                ──▶ 仅 safe_exit / estop / touch_test / calib 允许
     │
     ▼  L2 极限安全时长定价器: utils/smooth_motion.py
        • 关节空间 PTP:  T_fast = max(1.875|dq|/v_max, sqrt(5.7735·max|dq|/a_max), (60|dq|/j_max)^(1/3), ||dp||/v_lin)
        • 笛卡尔测地线:  T_fast = max(1.15·1.875·max|q'|/v_max, sqrt((1.875²·max|q''|+5.7735·max|q'|)/a_max), ||dp||/v_lin)
          (C++ geodesic n>=60 ~0.65ms；若 PTP 因 IK/奇异/限位被拒，直接保 legacy_duration_s 不压短)
```

---

## 二、分项实施规范（`T1 ~ T6`）

### `T1`：`AGENTS.md` + `ARCHITECTURE.md` + `config/default.yaml` + `scripts/main.py` — 制度红线与 5 档策略配置（`~65 行`）
- **目标文件**：
  - [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)（§4 安全底线后新增「全局安全极限快轨铁律」）
  - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L30)（L4 登记 `motion_exec`；§4 开关矩阵登记 `robot.motion_policy.enabled` / `--motion-policy`）
  - [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L62)（紧邻 `robot.motion_limits` 新增 `robot.motion_policy` 段）
  - [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)（按 CLI 解析区 grep 定位）
- **具体改动**：
  1. 在 `AGENTS.md` 固化 4 条全局运动纪律：① 禁止在业务流程代码硬编码拍脑袋慢 `duration`（如 `1.5/2.0/3.0 s`）；② 空中自由转移/回位优先复用 C++ `planPhaseSyncPtp` / `planBlendedLiftReturn`；③ 必须走笛卡尔直线时必须经 `motion_exec` / `plan_fast_cartesian_duration` 算含曲率加速度的极限安全时长 `T_fast`（安全上界永远压过下界，IK/奇异拒批保旧时长）；④ 仅 `safe_exit` / `estop` / `touch_test` / `scripts/calib` 允许进入 `SAFE_SLOW` 白名单，且受 `tests/test_motion_policy.py` AST 门禁强制守护。
  2. 在 `config/default.yaml` 新增 `robot.motion_policy` 段（**默认 `enabled: false`**，不改任何既有生产键）：
     ```yaml
     motion_policy:
       enabled: false                  # 20261130-05：默认关闭，经 --motion-policy 或显式 true 灰度开启
       use_cpp_geodesic: true          # 启用时优先零改复用 C++ IkPlannerCore.geodesic (n=60, ~0.65 ms)
       cpp_geodesic_samples: 60        # C++ 测地线采样点数 (>=60 保证二阶曲率差分精度)
       cartesian_vel_safety: 1.15      # 笛卡尔测地线速度项安全系数
       nbv_lin_vel_m_s: 0.20           # Stage B NBV 直线线速度上限 (m/s)，待 Stage C 录波通过后另行放宽
       nbv_target_aabb_margin_m: 0.06  # NBV 直线段相对目标物体包围盒的最小 3D 净距 (m)
       j1_stick_warn_deg: 5.0          # |ΔJ1| >= 5° 且实算峰速 < j1_stick_warn_rad_s 打 [MotionPolicy][WARN]
       j1_stick_warn_rad_s: 0.35
       profiles:
         transit:      { vel_scale: 1.75, max_acc: 4.0, jerk_scale: 3.5,  lin_vel_m_s: 0.30, min_duration_s: 0.35, phase_sync: true }
         lift_transit: { vel_scale: 1.75, max_acc: 4.0, jerk_scale: 3.5,  lin_vel_m_s: 0.30, min_duration_s: 0.48, phase_sync: true }
         carry:        { vel_scale: 1.35, max_acc: 3.5, jerk_scale: 1.35, lin_vel_m_s: 0.22, min_duration_s: 0.45, phase_sync: true }
         approach:     { vel_scale: 1.40, max_acc: 4.0, jerk_scale: 4.5,  lin_vel_m_s: 0.14, min_duration_s: 0.45, phase_sync: false }
     ```
  3. 在 `scripts/main.py` 新增 `--motion-policy` CLI 标志（默认 `False`）：与 `--legacy` / `--stop` / `--teach` / `--no-estop` 互斥时上电前 `exit 2` fail-closed；上电前调用 `parse_motion_policy_config(cfg)` 解析一次得到 `motion_policy` 对象，**显式透传**至抓取、放置与 NBV 会话（绝不使用模块级全局变量）。

---

### `T2`：`utils/smooth_motion.py`（L2）— 含曲率加速度的极限安全时长 `T_fast` 定价器与 C++ `geodesic(60)` 零改复用（`~110 行`）
- **目标文件**：
  - L2 [utils/smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L572-L734)
- **具体改动**（全部向后兼容，既有 `plan_safe_duration` / `plan_safe_duration_joint` 默认行为逐位不变）：
  1. **关节空间纯数值函数** `min_quintic_duration(dq: np.ndarray, max_joint_vel: float | Sequence[float] | np.ndarray, *, max_acc: float = 4.0, max_joint_jerk: Optional[float | Sequence[float] | np.ndarray] = None, dist_m: float = 0.0, max_lin_vel_m_s: Optional[float] = None, min_duration_s: float = 0.0) -> tuple[float, dict[str, Any]]`：
     - 仅用于**零曲率关节空间直线（PTP）**，按五次多项式四项硬约束计算：
       - 速度项：`1.875 * |dq_i| / v_max_i`
       - 加速度项：`sqrt(5.7735 * max(|dq|) / max_acc)`
       - 急动度项（可选）：`(60.0 * |dq_i| / j_max_i)^(1/3)`
       - 线速度项（可选）：`dist_m / max_lin_vel_m_s`
     - 取四项与 `min_duration_s` 的最大值返回 `(T_fast, info)`，含 `limiting_factor`（`"vel"|"acc"|"jerk"|"lin_vel"|"floor"`）与 `j1_peak_vel_rad_s`；非法输入（`bool`/`NaN`/`Inf`/`<=0`）抛 `ValueError` fail-closed。
  2. **笛卡尔测地线极速安全时长** `plan_fast_cartesian_duration(ik_check, q_seed, T_start, T_goal, *, max_joint_vel, max_acc=4.0, max_joint_jerk=None, max_lin_vel_m_s=None, min_duration_s=0.35, n_samples=20, cpp_n_samples=60, vel_safety_factor=1.15, cpp_core_planner=None, max_duration_s=None) -> tuple[Optional[float], dict[str, Any]]`：
     - **高密度采样优先走既有 C++**：若传入 `cpp_core_planner` 且具 `geodesic` 方法，取 `eff_n = max(60, int(cpp_n_samples), int(n_samples))`，直接调 `qs, reason = cpp_core_planner.geodesic(T0, T1, q_seed, eff_n)`（零改 C++ 源码，60 点实测 `~0.65 ms`）；否则退回 Python SE3 插值 + `ik_check`（`eff_n = max(3, int(n_samples))`，保留供假控制器测试与对拍）；任一点 IK 无解返回 `(None, info)`。
     - **一阶切矢与二阶曲率估计**（$m = \text{eff\_n} - 1$）：
       - `q_prime = np.diff(q_arr, axis=0) * float(m)` → `max_qp = np.max(np.abs(q_prime), axis=0)`
       - `q_pprime = np.diff(q_arr, n=2, axis=0) * float(m * m)` → `max_qpp = np.max(np.abs(q_pprime), axis=0)`（若 `len(q_arr) < 3` 则全零）
     - **含曲率加速度的保守安全时长公式**（逐轴取最大）：
       - 速度项（带 `1.15×` 安全系数）：`T_vel = float(np.max(vel_safety_factor * 1.875 * max_qp / vel_lim))`
       - 加速度项（含曲率 `q''(s)·ṡ²` + 切向 `q'(s)·s̈`）：`T_acc = float(np.max(np.sqrt((1.875**2 * max_qpp + 5.7735 * max_qp) / max_acc)))`
       - 急动度项（可选，按总位移 `|q_arr[-1] - q_arr[0]|` 与峰值切矢保守估算）：`T_jerk = max((60.0 * max(|dq_end|, max_qp) / j_lim)**(1/3))`
       - 线速度项（可选）：`T_lin = dist_m / max_lin_vel_m_s`
       - **`T_fast = max(T_vel, T_acc, T_jerk, T_lin, min_duration_s)`**（安全上界永远压过任何缩短意图，`max_duration_s` 绝不把结果压低于 `T_fast`，仅作诊断字段 `exceeds_max_duration`）。
     - 同步记录 `used_cpp_geodesic`、`n_samples_used`、`max_curvature_rad`、`limiting_factor` 及 `j1_stick_warning`（`|ΔJ1| >= 5°` 且 J1 估算峰速 `< 0.35 rad/s`）。
  3. 既有 `plan_safe_duration` 与 `plan_safe_duration_joint` 保持原签名与返回值逐位不变。

---

### `T3`：新增 `utils/motion_exec.py`（L4）— 5 档统一运动轻门面、防循环导入与 `legacy_duration_s` 收口（`~210 行`）
- **目标文件**：
  - 新增 L4 `reference/reBot-DevArm-Grasp/utils/motion_exec.py`
  - 登记 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L30) 与 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L28-L30)
- **具体设计（落实全部 4 项 🔴 架构硬要求）**：
  1. **严禁顶层循环导入 & 保护 `patch.object` 单测契约**：
     - 模块顶层只允许 import 标准库、`numpy` 与 L0~L3 模块（如 `utils.estop`、`utils.smooth_motion`、`utils.transforms`、`utils.base_frame_grasp`）；**严禁顶层 `import utils.grasp_flow`**。
     - 需要调用 `grasp_flow` 既有真入口时，**只在函数体内**写 `from utils import grasp_flow as _gf`，并通过模块属性 `_gf._pregrasp_ptp(...)`、`_gf._blended_lift_to_pose(...)`、`_gf._wait_motion(...)`、`_gf._controller_cpp_planner_bundle(...)`、`_gf._read_arm_joint_positions(...)`、`_gf.get_max_joint_vel(...)`、`_gf.get_max_joint_jerk(...)` 调用；若调用方注入了 `ops`，优先调用 `getattr(ops, "pregrasp_ptp", None)` / `blended_lift_to_pose` / `wait_motion`。这样数百处 `patch.object(grasp_flow, "_pregrasp_ptp")` 与 `ops` 替身单测 100% 继续生效。
  2. **强校验配置解析** `parse_motion_policy_config(cfg: Optional[dict[str, Any]]) -> MotionPolicyConfig`（无任何模块级全局变量）：
     - 缺省或 `enabled: false` 返回 `MotionPolicyConfig(enabled=False, ...)`；
     - `enabled: true` 时校验全部 4 档参数（`vel_scale > 0`、`max_acc in (0, 4.0]`、`jerk_scale > 0`、`lin_vel_m_s > 0`、`min_duration_s >= 0.20`、`cpp_geodesic_samples >= 60`、`cartesian_vel_safety >= 1.0`、`nbv_lin_vel_m_s > 0`、`nbv_target_aabb_margin_m >= 0.0`），并校核 `max(base_joint_vel * vel_scale) <= vel_ff_max + 1e-6`（对齐 `default.yaml:67` `2.7 rad/s` 硬顶），任一越界或 `bool`/`NaN` 在上电前抛 `ValueError` fail-closed。
  3. **5 档枚举与统一执行入口** `execute_pose_move`：
     - `MotionProfile = Literal["TRANSIT", "LIFT_TRANSIT", "CARRY", "APPROACH", "SAFE_SLOW"]`
     - `SAFE_SLOW_WHITELIST = frozenset({"rest_settle", "estop_recover", "calib_probe", "touch_test"})`
     - 签名：
       ```python
       def execute_pose_move(
           *,
           controller: Any,
           grasp_driver: Any,
           T_goal: np.ndarray,
           profile: MotionProfile,
           legacy_duration_s: float,
           motion_policy: Optional[MotionPolicyConfig] = None,
           cfg: Optional[dict[str, Any]] = None,
           ops: Any = None,
           table_z_m: Optional[float] = None,
           max_line_dev_m: Optional[float] = None,
           prefer_cartesian: bool = False,
           explicit_duration_s: Optional[float] = None,
           ptp_rejected_reason: Optional[str] = None,
           slow_reason: Optional[str] = None,
           trace_tag: Optional[str] = None,
           estop_label: Optional[str] = None,
           wait: bool = True,
           log: Callable[[str], None] = print,
       ) -> MotionResult:
       ```
     - **关键执行语义**：
       - **关闭态逐位兼容（让冻结表真缩减）**：当 `motion_policy is None or not motion_policy.enabled`（且非 `SAFE_SLOW` 校验报错场景），门面内部直接执行 `controller.move_to_traj(*pose6d, duration=float(legacy_duration_s))` +（`wait=True` 时）`wait_motion(controller, float(legacy_duration_s))`，返回 `MotionResult(ok=ok, engine="legacy_cartesian", duration_s=float(legacy_duration_s), ...)`。**所有已迁移调用点不再保留任何 `else: controller.move_to_traj(...)`**！
       - **急停与 trace**：开启态全程接入 `_estop_check()`（`EStopAbort` 透传）、`_estop_ctx(estop_label)`（若提供）与 `_trace_mark(grasp_driver, trace_tag)`（若提供）。
       - **前置预乘倍率（适配 `_pregrasp_ptp` 真实签名）**：因为 `_pregrasp_ptp`（`grasp_flow.py:1394`）**没有 `vel_scale` 参数**，调用 PTP 前由 `motion_exec` 显式计算 `eff_mjv = base_mjv * p.vel_scale` 与 `eff_mjk = None if base_mjk is None else base_mjk * p.jerk_scale`，再传入 `_pregrasp_ptp(..., max_joint_vel=eff_mjv, max_joint_jerk=eff_mjk)`。
       - **IK / 奇异 / 限位拒批保护**：当 `ptp_rejected_reason` 命中 `("ik", "sing", "limit")`（不区分大小写）时，笛卡尔兜底**强制沿用 `legacy_duration_s`**（不压短），防止奇异区高曲率超限。
       - **各档路由**：
         - `LIFT_TRANSIT`（`prefer_cartesian=False`）：先调 `blended_lift_to_pose(..., vel_scale=p.vel_scale)`；若 `prefer_cartesian=True` 或融合弧拒批，则走 `T_fast` 快笛卡尔（受上述 IK/奇异保旧保护）；
         - `TRANSIT` / `CARRY`：`prefer_cartesian=False` 时先调 `_pregrasp_ptp(..., phase_sync=p.phase_sync)`，拒批时按 `ptp_rejected_reason` 规则回退笛卡尔；`prefer_cartesian=True` 直接走 `plan_fast_cartesian_duration`（优先零改复用 C++ `geodesic(60)`）+ `move_to_traj`；
         - `APPROACH`：若提供 `explicit_duration_s` 则**绝不覆盖显式近距参数**；`prefer_cartesian=False` 时先走带严弦偏与实时 `table_z_m` 的 `_pregrasp_ptp(..., phase_sync=False)`，拒批或 `prefer_cartesian=True` 时走 `T_fast`（或显式/legacy 时长）笛卡尔；
         - `SAFE_SLOW`：校验 `slow_reason in SAFE_SLOW_WHITELIST`（否则抛 `ValueError`），按 `explicit_duration_s or legacy_duration_s` 执行。

---

### `T4`：首批迁移 3 大慢爬孤岛（全量显式透传 `motion_policy`，删除原裸 `move_to_traj`，`~120 行`）
> **执行纪律**：以下所有改动点均须按函数名 grep 定位（禁止硬套行号）；迁完每一处即从 `FROZEN_RAW_MOVE_EXCEPTIONS` 删减对应计数。

1. **L4 [utils/scene_3d_nbv_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py)**（`make_hardware_live_factory` + `LiveNbv.run_request`）：
   - `make_hardware_live_factory` 新增可选参数 `motion_policy: Optional[MotionPolicyConfig] = None`；
   - 新增纯几何净距门禁 `_chord_clears_target_aabb(p0: np.ndarray, p1: np.ndarray, lo: np.ndarray, hi: np.ndarray, margin_m: float) -> tuple[bool, float]`：计算 3D 线段 `[p0, p1]` 到目标物体轴对齐包围盒 `[lo, hi]` 的精确最小欧氏距离；在 `LiveNbv.run_request` 选候选视角循环中，当 `motion_policy` 启用且 `margin_m > 0` 时，检查 `view1.T_tcp[:3,3] -> T_tcp[:3,3]` 最小净距 `>= margin_m`（默认 `0.06 m`），不足则拒收该视角并记入 `reasons["直线路径过近目标"]`；
   - `plan_duration` 与 `move_to` 统一改走 `motion_exec`（`profile="TRANSIT"`, `prefer_cartesian=True`, `legacy_duration_s=legacy_dur`）：
     - `motion_policy` 关闭/`None` 时逐位走原 `plan_safe_duration(..., nominal_s=NOMINAL_MOVE_S)` + `legacy_duration_s`；
     - `motion_policy` 开启时走 `plan_fast_cartesian_duration(..., cpp_core_planner=..., cpp_n_samples=60, max_lin_vel_m_s=motion_policy.nbv_lin_vel_m_s)`（**Stage B 线速上限锁在 `0.20 m/s`**），将硬编码 `3.0 s` 压缩至安全极限最短时间（`~0.8~1.3 s`），同时删除本文件内最后一处裸 `controller.move_to_traj(`！
2. **L4 [utils/grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)**（按函数名 grep 定位 `_retreat_to_ready`、`_retry_grasp`、`_execute_grasp`、`_reobserve`）：
   - 为 `_retreat_to_ready`、`_retry_grasp`、`_execute_grasp`、`_reobserve` 统一新增向后兼容关键字参数 `motion_policy: Optional[MotionPolicyConfig] = None`（默认 `None` = 逐位旧行为），由 `_execute_grasp` 显式透传给 `_retreat_to_ready` / `_retry_grasp`；
   - 将 `_reobserve` 笛卡尔回退（原 `duration=2.0`）改为 `execute_pose_move(..., profile="TRANSIT", prefer_cartesian=True, legacy_duration_s=2.0, motion_policy=motion_policy, cfg=cfg)`；
   - 将 `_retreat_to_ready` 与 `_retry_grasp` 的 `retreat_pregrasp` 及直上备选（原 `duration=1.5`）改为 `execute_pose_move(..., profile="APPROACH", prefer_cartesian=True, legacy_duration_s=1.5, motion_policy=motion_policy)`（关闭态逐位保 `1.5 s`；开启态走含曲率 `T_fast`，失败仍刚性保持绝不盲回）；
   - **不动 `20261130-04` 已验收的异步开爪、抓空融合弧与 `top` PTP 主链**。
3. **L4 [utils/place_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py)**（按 `move_to_traj(` grep 定位全部 11 处兜底/退刀分支）：
   - 放置入口函数新增可选参数 `motion_policy: Optional[MotionPolicyConfig] = None`（透传自 `main.py`）；
   - 将全部 PTP / Blended 拒批后的笛卡尔兜底与侧放退刀分支统一改调 `execute_pose_move(..., prefer_cartesian=True, legacy_duration_s=原计算时长, ptp_rejected_reason=..., motion_policy=motion_policy, cfg=cfg, ops=ops)`：
     - **显式 `prefer_cartesian=True`**，杜绝重复试跑刚失败的 PTP；
     - 移载/观察兜底用 `CARRY`，下放/退刀兜底用 `APPROACH`，越壁退出/携物退回兜底用 `LIFT_TRANSIT`；
     - 保持“下放/移载失败绝不松爪、携物安全退回 `ready`”铁律不变，并将 `place_flow.py` 的裸 `move_to_traj(` 计数清零（从冻结名单整文件删除）！

---

### `T5`：扩展 `scripts/analysis/motion_trace_report.py`（L5）— 批量录波 p99 / `vel_ff` 裁剪 / 卡滞量化审计（`~85 行`）
- **目标文件**：
  - L5 [scripts/analysis/motion_trace_report.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/motion_trace_report.py#L412-L438)（复用 `utils/motion_trace.py` 的 `load_trace`、`stick_slip_events` 与本文件既有 `analyze`、`compare`、`selftest`、`main`）
  - [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L44)（同步补充 `--speed-audit` 用法说明）
- **具体改动**（原地扩展、不新建脚本文件）：
  1. 新增 `speed_audit_traces(paths: Sequence[Path], *, j1_slow_deg_s: float = 5.0, vel_ff_max: float = 2.7) -> dict[str, Any]` 与 CLI 选项 `--speed-audit <glob_or_dir>`（可配合 `--json` 与 `--vel-ff-max` 输出）：
     - 按 `_trace_mark`（区分逻辑段与 `[sdk_move]`）统计样本数 `N`、中位/p90 时长、各轴位移 `dJ1..dJ3`、J1 `< 5°/s` 停留占比、**分段跟踪误差 `err_p99_deg`（J1..J6）**、高频纹波；
     - 按速度分桶（`<0.12 / 0.12-0.30 / >=0.30 rad/s`）汇总跟踪误差与卡滞占比；
     - 统计全批次各轴峰值 `|qd_cmd|`、`p99.5 |qdd_cmd|`、`max |tau_meas|` 及 **`vel_ff_clip_count`（`|qd_cmd| > vel_ff_max` 的拍数，作为 Stage B/C 零裁剪硬判据）**；
     - 同步扩展 `selftest()` 覆盖合成慢爬 vs 快轨 + 注入 `vel_ff` 越界拍的 `speed_audit_traces` 断言。

---

### `T6`：新增 `tests/test_motion_policy.py`（AST 封口 + 全套离线单测）与上游登记（`~230 行`）
- **目标文件**：
  - 新增 `tests/test_motion_policy.py`（纯离线零真机依赖）
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L261)（为 `config/default.yaml` 与 `scripts/main.py` 补齐 `20261130-05` 注释）
- **必须覆盖的离线测试集**：
  1. **AST 运动策略门禁（照搬 `test_layering.py` 只减不增机制）**：
     - 纯 AST 扫描 `reference/reBot-DevArm-Grasp/utils/*.py` 与 `scripts/main.py` 中所有 `.move_to_traj(` 调用点（按 `(module, enclosing_func)` 计数登记）；
     - 唯一豁免门面为 `motion_exec`（以及 `estop` 内的 mock shim）；
     - 验证迁移后的 `scene_3d_nbv_flow` 与 `place_flow` 计数已清零、`grasp_flow` 计数已按迁出条目缩减；剩余历史未迁移点冻结进 `FROZEN_RAW_MOVE_EXCEPTIONS`（附原因）：**严禁新增任何裸 `move_to_traj`，且若某冻结条目实际计数已缩小而未同步删减冻结表则同样红灯失败**；
     - 静态拦截业务模块（非 `safe_exit / estop / touch_test / calib`）调用 `profile="SAFE_SLOW"`；
     - 静态断言 `utils/motion_exec.py` 模块顶层无 `grasp_flow` import（防循环导入回退）。
  2. **L2 `T_fast`、曲率加速度与 C++ `geodesic(60)` 对拍测试**：
     - 关节空间 `min_quintic_duration` 四项主导瓶颈精度 `< 1e-12`；
     - 笛卡尔 `plan_fast_cartesian_duration` 合成大曲率路径测试：验证含曲率加速度项 `1.875²|q''| + 5.7735|q'|` 给出的时长严格大于忽略曲率的朴素估算且实际采样峰加 `<= max_acc`、`vel_safety_factor=1.15` 生效；
     - 在真实 RS URDF 上对拍 `plan_fast_cartesian_duration(..., cpp_core_planner=core, cpp_n_samples=60)`，验证 `used_cpp_geodesic=True`、`n_samples_used == 60` 且与 Python `ik_check` 同采样数结果误差 `< 1e-6 s`；
     - 验证非法参数（`bool / NaN / Inf / <=0`）fail-closed 抛 `ValueError`。
  3. **L4 `motion_exec` 路由、防循环导入与 `patch.object` 兼容测试**（假控制器 + 注入 `ops`）：
     - 验证任意顺序导入 `utils.motion_exec` / `utils.grasp_flow` / `utils.place_flow` 零循环导入；
     - 验证 `unittest.mock.patch.object(grasp_flow, "_pregrasp_ptp")` 在 `motion_exec.execute_pose_move` 下 100% 生效，且传入的 `max_joint_vel` 已预乘 `profile.vel_scale`；
     - 验证 `motion_policy=None` 或 `enabled=False` 时走 `legacy_duration_s` 逐位不变；
     - 验证 `ptp_rejected_reason="goal_ik:singularity"` 时笛卡尔兜底强制沿用 `legacy_duration_s` 不压短；
     - 验证 `place_flow` 兜底路径传 `prefer_cartesian=True` 不二次调用 `pregrasp_ptp`；
     - 验证 NBV `_chord_clears_target_aabb` 穿过/贴近目标包围盒时拒收，绕开时放行，且 Stage B 线速上限 `0.20 m/s` 生效；
     - 验证 `APPROACH` 绝不覆盖 `explicit_duration_s`、`SAFE_SLOW` 缺白名单抛 `ValueError`、`EStopAbort` 100% 透传；
     - 验证 `default.yaml` `robot.motion_policy.enabled is False`、各档 `max(vel_scale * base_vel) <= 2.7`、`max_acc <= 4.0`，以及 `--motion-policy` 与 `--legacy/--stop/--teach/--no-estop` 互斥上电前 `exit 2`。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线零真机依赖，全部必过；须在干净/独立 worktree 执行）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
DEVARM=/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp

# 0. 前置：确认无 03 并发脏改动干扰原生核，记录 cpp_core / rust_core 基线摘要（本单须 0 字节增量）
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
$GIT diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/ reference/reBot-DevArm-Grasp/rust_core/
```

### 3.2 分阶段有支撑真机灰度验收（`Stage A → B → C`）

| 阶段 | 启动命令 / 现场动作 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（离线基线固化 + 无运动干跑）** | ① `$PY scripts/analysis/motion_trace_report.py --speed-audit Log/trace/ --json` 导出改造前量化基线（含各段 `err_p99_deg`、`vel_ff_clip_count` 与 J1 `< 5°/s` 占比）；② `$PY scripts/analysis/scene_3d_nbv_live.py --no-motion` 核验 NBV 预测时长、AABB 净距与桌面门禁 | 零上电 / 无真实运动 | ① 基线报告准确输出各段耗时、`err_p99_deg`、`vel_ff_clip_count` 与 J1 `< 5°/s` 占比；② NBV 在 `0.20 m/s` 限速下预测时长由 `3.0 s` 降至 `~0.8~1.3 s`，切过目标包围盒的视角被 AABB 净距门禁拒收 |
| **Stage B（显式 `--motion-policy` 有支撑单次灰度）** | ① `$PY scripts/main.py --scene-3d --motion-policy --log` 点选 1 物体按 `N` 测 1 次 NBV 往返（限速 `0.20 m/s`）；② 同命令测 1 把抓取 + 1 把 `--place --motion-policy --log` 放置 | 独立支撑在位、手握 `Ctrl+Space` 硬件急停、工作半径内无人 | ① NBV 往返直线平稳无近物扫撞、单程 `~0.8~1.3 s`；② 录波跑 `--speed-audit`：**分段 `err_p99_deg` 相对 Stage A 基线劣化 `<= +0.10°`**，且 **`vel_ff_clip_count == 0`**（全程 `|qd_cmd| <= 2.7 rad/s`）、`p99.5 |qdd| <= 4.0 rad/s²`、零急停误触发；③ 放置携物/兜底段平滑无甩脱、失败不松爪 |
| **Stage C（多把稳定性回归 + 默认关闭对照）** | ① `$PY scripts/main.py --motion-policy --log` 连续 5~8 把（含重观测/退避/NBV）并跑 `--speed-audit` 对比 Stage A 基线；② 裸跑 `$PY scripts/main.py` 与 `--legacy` 核验默认逐位不变 | 同上，常规桌面测试块 | ① `--speed-audit` 证实目标慢段耗时下降、J1 `< 5°/s` 占比下降、各轴 `err_p99_deg` 劣化 `<= +0.10°` 且 `vel_ff_clip_count == 0`；② 是否放宽 `nbv_lin_vel_m_s`（`0.20 → 0.30`）及将 `motion_policy.enabled` 切为 `true`，由用户审阅 Stage C 录波后另行决定，执行阶段不擅自改默认 |

### 3.3 交付复用清单要求
执行交付报告须附标准复用清单表：`复用文件 | 复用函数或常量 | 行号 | 改动说明`，至少涵盖：
- `cpp_core/include/ik_planner_core.hpp`（`IkPlannerCore::planPhaseSyncPtp / planBlendedLiftReturn / geodesic`，零改动直接复用）；
- `utils/smooth_motion.py`（`plan_safe_duration / plan_safe_duration_joint / _as_joint_vel_limits`，原文件增量扩展含曲率 `T_fast`）；
- `utils/grasp_flow.py`（`_pregrasp_ptp / _blended_lift_to_pose / _controller_cpp_planner_bundle / get_max_joint_vel / get_max_joint_jerk`）；
- `utils/motion_trace.py`（`load_trace`、`stick_slip_events`）与 `scripts/analysis/motion_trace_report.py`（`analyze / compare / selftest / main`，原文件扩展 `--speed-audit`）；
- `tests/test_layering.py`（AST 纯静态扫描 + `FROZEN_EXCEPTIONS` 只减不增门禁范式）。
