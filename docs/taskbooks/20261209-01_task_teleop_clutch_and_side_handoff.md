# 任务书 `20261209-01`（Rev.1）：遥操作纯关节空间离合键（Clutch）与无损导出/门禁闭环

- **任务编号**：`20261209-01`（**Rev.1**：完整吸收独立复核 [20261209-01_taskbook_clutch_review.md](file:///mnt/rebot/rebotRS/audit-dumps/20261209-01_taskbook_clutch_review.md) 全部 8 项修订与真实 RS URDF 实算修正，按两步走拆单——**本单执行第 1 步「纯离合键 + 刹停稳停录 + 连续时间戳导出 + T10 门禁」**；侧抓接近轴交接位独立拆入第 2 步 `20261209-02`）
- **定稿日期**：`2026-12-09`
- **基线提交**：`904ff46`（分支 `feat/cpp-rt-core`；工作区当前含 `20261208-03a` Rust 清退与 `2026-12-09` 遥操作修复两批未提交改动，由 **`T0` 先分两笔本地 commit 固化**后再改代码）
- **仓库根目录**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **专用解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`
- **专用 Git**：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **协作与架构规范**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[运动保护-20261025.md](file:///mnt/rebot/rebotRS/docs/运动保护-20261025.md)

---

## 给人看的白话导读

### 一句话背景
用主臂（reBot Arm 102）做 1:1 绝对角度遥操作时，想让从臂伸到桌面低位抓物，主臂大臂会被压到快撞桌面、手腕还得反拧到限位。本单（**Rev.1 第 1 步**）在 C++/Python 双端落地**纯关节空间离合键（`V` 键）与免对齐相对接管**：让你把主臂全程放在半空最舒服的自然姿势，按 `V` 即可随时解耦换手或直接相对接管，同时修复初版任务书暴露的 4 个关键工程细节——**① 踩离合后继续录帧直到机械臂真正刹停稳才停录**（否则运动中按 `V` 会漏录刹停位移、导致导出拼接必败）；**② 导出拼接后显式重排连续 `k/fps` 时间戳并同步升级 T10 质量门禁**；**③ 按真实 RS URDF 实算设定分轴偏置上限（大臂 `J2/J3 ±65°`、基座与腕部 `±95°`），既防手感错乱又不误拦正常低位接管**；**④ 先把工作区两批在途改动分别提交干净**，侧抓接近轴交接位独立拆入第 2 步 `20261209-02` 做完离线全桌面扫表后再接。

### 一表速览

| 主题 | 编号 | 发现的问题（复核 / 源码 / 实算证据） | 一句话怎么改 | 改完肉眼 / 手感看到什么变化 |
| :--- | :---: | :--- | :--- | :--- |
| **工作区隔离固化** | `T0` | `HEAD=904ff46` 上混着 `rust_core` 暂存删除与 `12-09` 遥操作修复两批在途改动，均触及本单 C++/YAML 文件 | 先按文件组做两笔干净本地 commit（不推 `origin/main`），再开始本单 | 历史清晰，本单可独立 `git revert` 零污染 |
| **离合底座 + 刹停稳停录** | `T1` / `T2` | [teleop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/teleop_core.cpp#L1667-L1699) 在柔刹期立即 `recording_allowed=false`：`1.4 rad/s` 刹停位移 `~0.18 rad >> 0.03 rad` 静止阈值，会导致运动中换手拼接必败；且真实 URDF 实算低位侧抓 `ΔJ3=-61° / ΔJ4=+83°`，全轴 `±30°` 会误拦 | 拆分 `clutch_braking_`（刹停期照常录帧）与 `clutch_engaged_`（停稳瞬间停录并记 `clutch_pause_start_t_`）；加分轴偏置上限 `J2/J3 ±65°`（`>35°` 警示）、其余 `±95°`；C++/Python `<1e-12` 对拍 | 运动中随手按 `V` 也能丝滑刹停且完整录下减速段；主臂全程在半空自然姿态不撞桌不反拧；按 `H/R/Y` 偏置自动归零 |
| **交互与元数据留痕** | `T3` | 偏置改变 `leader_raw ↔ q_cmd` 对应关系；`--handoff-mode auto` 求解失败回退 `ready` 会让采集起点不同源 | `V` 键接入采集流，HUD 显示 `[CLUTCH-BRAKE]`/`[CLUTCH-HOLD]`/`[REL maxΔ]`；复用到既有 `notes` 记下每次 6 轴 `offset_rad`、`clutch_pauses` 及 `handoff_fallback_to_ready` | 屏幕一眼看清离合状态与偏置大小；数据事后可 100% 还原映射并筛掉回退样本 |
| **导出连续拼接 + T10 门禁** | `T4` / `T5` | [export_lerobot_dataset.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L1481) 默认 `--gap-policy longest_run` 会把换手样本悄悄截半，且拼接后须重排连续 `k/fps` 时间戳；[teleop_dataset_gate_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/teleop_dataset_gate_offline_check.py#L41-L107,L166-L235) 的 `fps`/`grid_gap`/`j1_freeze` 未感知 `clutch_pauses` | 导出器校验暂停前后静差 `≤0.03 rad` 后分段重采样拼接并重排 `t0 + k/fps`；T10 门禁同步按静止暂停分段体检 | 合法换手样本在 `longest_run`/`skip_episode` 与 T10 门禁下均无损通过；暂停期间异常滑动或段内真丢帧照旧严拒 |
| **全链路离线验收** | `T6` | 需覆盖运动中踩离合→刹停→停录→拼接→T10 门禁全链路与旧样本逐位不变 | 4 套单测补齐端到端与负向 fail-closed 断言 + 全量回归 | 零真机依赖跑通全部门禁后再上 `Stage A/B` 实机验证 |

### 分组细讲

1. **先把仓库理干净（`T0`）**
   - **原来是什么样**：工作区同时挂着昨天的 Rust 清退（`rust_core/` 已暂存删除）和今天刚改好的遥操作防死锁补丁，两者都动了 C++ 和 `default.yaml`。
   - **怎么解决**：不动一行业务代码，先分两笔本地提交固化（严禁触碰 `origin/main`），再在干净工作树上开始本单。
2. **手感丝滑 + 刹停不断层（`T1` + `T2` + `T3`）**
   - **原来是什么样**：主臂一压低就撞桌、手腕反拧；而且如果按初版“一按离合立刻停录”，你在 `1.4 rad/s` 移动中顺手按 `V`，从臂柔刹还要滑行 `~10°` 才能停住，这 `10°` 既从数据里凭空蒸发（状态跳变），又会让导出器以为“暂停期间机械臂乱动了”而拒收整条样本。
   - **怎么解决**：
     - 踩下 `V` 后先进入 `CLUTCH-BRAKE`（柔刹减速中，**继续录帧**，把真实的减速停稳过程完整录进数据）；
     - 等 500 Hz 核确认速度归零（`max|qd| < 1e-4`、`max|qdd| < 2e-3`）那一拍，才正式进入 `CLUTCH-HOLD` 停录并记下停稳时刻 `t_pause_start`；
     - 偏置设分轴合理上限（大臂 `J2/J3 ±65°`、大臂超 `35°` 在 HUD 提示手感旋转；基座/手腕 `J1/J4/J5/J6 ±95°` 彻底免拧腕），超限拒绝接管，HUD 实时显示最大偏置角，`notes` 记全每次 6 轴偏置向量与是否回退 `ready`。
3. **导出与质检无缝过关（`T4` + `T5`）**
   - **原来是什么样**：如果不拼接，默认 `longest_run` 会把换手样本悄悄腰斩留一半，`skip_episode` 会整条扔掉，T10 门禁的帧率、`grid_gap` 和跨暂停 `j1_freeze` 也会误报失败。
   - **怎么解决**：导出器用 `trace.npz` 复核停稳时刻到恢复时刻机械臂确实没动（`≤0.03 rad`、夹爪 `≤0.08 rad`），再按活跃段各自 30 Hz 重采样、首尾无缝衔接，并把导出时间戳重排为严格连续的 `k / fps`；T10 门禁按同一套静止校验规则分段统计。
4. **第 2 步留待 `20261209-02`（本单不混做）**
   - 侧抓交接位已核实必须做成**独立新函数**沿接近轴后退 `p_pre = p_grasp - d·approach`（`d = 7 cm`，沿用既有 `check_points_batch` 净空常量，不新编数字），且近桌 `r=0.32 m` 下 `55°` 会撞 `J3` 下限需顺位降到 `45°`。等本单离合键先落地并实机用 `ready` 位验稳手感后，再单开 `20261209-02` 先跑全工作空间离线扫表再接 `H` 键与 SmolVLA Stage 0。

> **现场非代码注意事项**：实机 Stage A 上电前先检查 24V 电源插头/线束紧固度（防范 `2026-12-09 11:51:27` 类 24V 供电瞬断），并确保独立机械支撑与硬件急停在位。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 架构与语言边界裁决

严格遵循 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3「C++ 准入六条」与 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §8：

| 改动项 | 架构层级 | 落点语言 | 裁决理由 |
| :--- | :---: | :---: | :--- |
| `T1` 离合减速/停稳停录/偏置上限/相对接管 | **L1** (`cpp_core`) | **C++**（在既有 `teleop_core` / `rt_loop_core` / `bindings_rt` 最小扩展，**0 新建 `.hpp/.cpp`**） | 处于 `500 Hz` 主环内，必须无锁/零堆分配/`gil_acquires()==0` 并在停稳瞬间精准切换 `recording_allowed` 与 `clutch_pause_start_t_` |
| `T2` Python 离合对拍桥与原生门面 | **L2** (`teleop_native.py`) / **L3** (`teleop_bridge.py`) | **Python** | `TeleopSafetyBridge` 作为 `<1e-12` 对拍基准；`NativeTeleopController` 为 L2 薄接口，缺符号 fail-closed 禁回退 Python |
| `T3` `V` 键交互、HUD 与 `notes` 留痕 | **L4** (`teleop_collect_flow.py`) / **L5** (`tools/teleop_collect.py`) | **Python** | 纯交互与会话编排，复用 `DatasetRecorder.end_episode(..., notes=...)` |
| `T4` 导出器静止核验拼接与 `k/fps` 重排 | **L5** (`scripts/analysis/export_lerobot_dataset.py`) | **Python** | 纯离线导出，无 `clutch_pauses` 样本逐位不变 |
| `T5` T10 质量门禁分段适配 | **L5** (`scripts/checks/teleop_dataset_gate_offline_check.py`) | **Python** | 纯离线质检，确保合法换手样本与导出器判据统一 |

- **登记三件套核查**：本单 **0 新增 `utils/*.py`**、**0 新增 `scripts/` 文件**、**0 新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`**、**0 触碰未登记上游锁定文件**。

### 0.2 严禁触碰清单与默认回退边界

1. **严禁触碰清单**：
   - 严禁修改 URDF（`ReBot_Arm_RS.urdf`）、[leader_102_map.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/calibration/teleop/leader_102_map.json)、[base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py)、[smolvla_client.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py)、[smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py)、[tools/smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py)、[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)、[grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py)、[dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py)、[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py)。
   - 严禁重加已证伪项（J1 积分摩擦、`side_observe_azimuth_blend != 0`、`get_positions()` 伪造 `0.0`），严禁豁免 `tests/test_gripper_safety.py`。
   - 严禁写入 `/` 系统盘存放任何数据集/导出物（遵守 `AGENTS.md §7`）。
2. **默认开关与逐位不变边界**：
   - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) `teleop.enabled: false`，仅追加 `teleop.clutch_max_offset_deg: [95.0, 65.0, 65.0, 95.0, 95.0, 95.0]`（由 `parse_teleop_config` 解析并经 `build_flat_teleop_config` 注入 C++，C++ 仍置 `NaN` 哨兵零业务默认值，缺项/非法值上电前 fail-closed）。
   - 未按 `V` 键时：`clutch_braking == false`、`clutch_engaged == false`、`clutch_offset_ == 0`，映射与控制路径逐位不变。
   - 无 `notes.clutch_pauses` 时：`export_lerobot_dataset.py` 与 `teleop_dataset_gate_offline_check.py` 走原逻辑逐位不变。
3. **Fail-Closed 边界**：
   - `ALIGNING` 相对接管或 `ACTIVE` 松离合时，若 `|q_cmd[j] - last_q_map[j]| > clutch_max_offset_deg[j]`、或主臂采样无效、或反馈缺失、或急停锁存、或自碰撞未完成首检/命中、或硬安全违例，一律拒绝切换并保持原安全态（零跳变、绝不松爪）。

---

## 一、现状痛点与量化依据（含复核修订核验）

| 编号 | 现状 / 痛点 | 源码或真实运动学实算依据 | 对应任务 |
| :--- | :--- | :--- | :---: |
| `P0` | 工作区混杂两批未提交改动，无法独立回退本单 | `HEAD=904ff46`：`rust_core/` 暂存删除（`20261208-03a`）+ `teleop_core/rt_loop_core/bindings_rt/default.yaml` 等（`12-09` 遥操作修复） | `T0` |
| `P1` | 主臂物理撞桌与手腕反拧（非软件 `J2 120°` 截断）；现有 `C` 键锚点退出清零 | [ReBot_Arm_RS.urdf](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf#L205-L209) `joint2=[0, 3.14] rad`；[teleop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/teleop_core.cpp#L1163-L1180) 退出 `CMD_PRECISION` 置 `has_prec_anchor_=false` | `T1`, `T2` |
| `P2` | **复核硬伤**：柔刹期间停录会丢失 `~0.18 rad` 刹停位移，导致静止阈值 `0.03 rad` 必然拒拼 | [teleop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/teleop_core.cpp#L1667-L1699) 在 `braking_to_hold_` 期间强制 `recording_allowed = false`；`v=1.4 rad/s, a=5.5 rad/s²` 停止距离 `v²/(2a) ≈ 0.178 rad` | `T1`, `T2`, `T3` |
| `P3` | **实算修正**：全轴 `±30°` 偏置上限会误拒全部典型低位侧抓接管 | 真实 RS URDF 实算 `ready [25°, 56°, 75.9°, -59.9°, 0, 0]` 到 `d=7 cm` 侧抓位：`near(0.32m,45°)` `ΔJ3=-60.1°, ΔJ4=+33.9°`；`mid(0.42m,55°)` `ΔJ3=-61.1°, ΔJ4=+77.3°`；`far(0.52m,55°)` `ΔJ2=+39.3°, ΔJ3=-38.2°, ΔJ4=+82.5°` | `T1`, `T2`, `T3` |
| `P4` | 导出默认 `longest_run` 会腰斩换手样本，且拼接后须重排连续 `k/fps`；T10 门禁未感知 `clutch_pauses` | [export_lerobot_dataset.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L452-L563,L1366,L1481)；[teleop_dataset_gate_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/teleop_dataset_gate_offline_check.py#L41-L107,L166-L235) | `T4`, `T5` |

### 离合三态（含刹停续录）时序图

```text
  [ALIGNING] ──(V 键: 检查分轴 |offset|<=cap & 安全门禁)──▶ [ACTIVE (1:1 跟手, rec=True)]
       ▲                                                        │                 ▲
       │ Space/H/R/Y/disarm/fault                               │ 按 V 踩离合      │ 按 V 松离合
       │ (清零 clutch_offset)                                   ▼                 │ (|offset|<=cap, 重锚, 清滤波器)
       │                                            [ACTIVE + CLUTCH_BRAKE]       │
       │                                            柔刹减速中: rec=True ◀─── 完整录下减速段!
       │                                                        │
       │                                                        │ 500 Hz 核判定 max|qd|<1e-4 & max|qdd|<2e-3
       │                                                        │ 锁定 t_pause_start = now (此时 q 真正静止)
       │                                                        ▼
       └────────────────────────────────────────────[ACTIVE + CLUTCH_HOLD]
                                                    原地保持 + 夹爪不松: rec=False
                                                    主臂自由抬回半空/手腕回正
```

---

## 二、分项实施规范（代码级详版）

### `T0`：工作区双批在途改动独立本地提交固化（~0 行代码改动）

- **操作顺序**（仅本地 commit，**严禁 `git push` 到 `origin/main`**）：
  1. 核查 `git status --short`，确认已暂存的 `rust_core/` 删除及 `20261208-03a` 相关文件（`spatial_3d_core`、`geometry_3d_core`、`thread_pool`、`env_field_view`、已切 `cpp_backend` 的 3D/放置/建图文件、对应测试与 `docs/ARCHITECTURE.md`、`docs/taskbooks/20261208-03a_*`）作为 **Commit 1**：`refactor(cpp_core): complete 20261208-03a rust-to-cpp 3d migration and purge rust_core`；
  2. 将 `2026-12-09` 遥操作防死锁/防堵转/UDP 隔离修改文件（`utils/estop.py`、`utils/teleop_bridge.py`、`utils/safe_exit.py`、`cpp_core/{include,src}/teleop_core.*`、`cpp_core/src/rt_loop_core.cpp`、`config/default.yaml`、`scripts/calib/estop_hotkey.py`、`scripts/checks/{estop,fault}_offline_check.py`、`tools/teleop_collect.py`、`tests/test_cpp_teleop_core_parity.py`、`tests/test_teleop_vla_pipeline.py`、`tests/test_teleop_floor_touch.py`、`tests/test_teleop_rgbd_preview.py` 等既有未提交文件）与 `docs/taskbooks/` 分别确认归属并落为 **Commit 2**：`fix(teleop): harden cpp/python wall escape, stall cap, udp estop isolation, and safe_exit`；
  3. 记下 Commit 2 的短 SHA 作为本单 `BASE_SHA`，确保 `git status --short` 干净后再进入 `T1`。

---

### `T1`：C++ `TeleopCore` + `RtLoopCore` + `bindings_rt` 离合键与刹停稳停录（~220 行）

- **定位文件**：
  - [teleop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/teleop_core.hpp#L42-L61,L305-L434)
  - [teleop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/teleop_core.cpp#L1017-L1245,L1530-L1705)
  - [rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L711-L756)
  - [rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L882-L895) 及 `teleop_configure` / 快照发布处
  - [bindings_rt.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L804-L860)

- **精确设计**：
  1. **单一配置真源（`TeleopCoreConfig`，遵守 `AGENTS.md §8`）**：
     - 新增 `Vec6d clutch_max_offset_rad = Vec6d::Constant(NaN);`；在 `TeleopCoreConfig::validate()` 强校验 6 轴均有限且 `∈ [0.05, kPi]`（约 `2.9°..180°`），缺项或 `NaN` 直接上电前抛 `std::invalid_argument`（fail-closed，C++ 不内置业务默认值）。
  2. **新增命令位、原子态与快照字段**：
     - `CmdBits`: `CMD_CLUTCH = 1 << 8`, `CMD_RELATIVE_ENGAGE = 1 << 9`；
     - `TeleopCore` 成员：
       ```cpp
       std::atomic<bool> clutch_req_{false};
       std::atomic<bool> clutch_braking_{false};
       std::atomic<bool> clutch_engaged_{false};
       std::atomic<bool> clutch_offset_active_{false};
       std::atomic<double> clutch_pause_start_t_{-1.0};
       Vec6d clutch_offset_ = Vec6d::Zero();
       ```
     - `RtLoopCore::TeleopSnapshotSlot` 增加 `bool clutch_braking{false}; bool clutch_engaged{false}; bool clutch_offset_active{false}; double clutch_offset_rad[6]{}; double clutch_pause_start_t{-1.0};`；
     - `bindings_rt.cpp` 暴露 `teleop_set_clutch(bool engaged)`、`teleop_engage_relative()`，并在 `teleop_snapshot` 字典同步输出上述 5 个字段（`clutch_offset_rad` 为长度 6 的 `Eigen::VectorXd`）。
  3. **复位边界（`resetClutch()`）**：
     - `resetClutch()` 清零 `clutch_braking_ / clutch_engaged_ / clutch_offset_active_ / clutch_offset_` 并置 `clutch_pause_start_t_ = -1.0`；
     - 在 `CMD_ARM`、`CMD_DISARM`、`CMD_CLEAR_ESTOP`、`CMD_FREEZE`、`CMD_ESTOP`、`enterFault()` 中一律调用 `resetClutch()`；`CMD_PRECISION` **不**清 `clutch_offset_`。
  4. **分轴偏置上限校验辅助 `offsetWithinCap(const Vec6d& off)`**：
     - 逐轴检查 `std::abs(off[j]) <= cfg_.clutch_max_offset_rad[j] + 1e-9`；任一轴超限返回 `false`（拒绝接管/拒绝松离合，留在原安全态）。
  5. **刹停续录 + 停稳瞬间停录（根治 Opus #2 硬伤）**：
     - `CMD_CLUTCH` 请求 `engage=true`（仅 `state() == TELEOP_ACTIVE && !clutch_engaged_ && !clutch_braking_`）：
       - 置 `clutch_braking_.store(true, release); braking_to_hold_ = true; q_target_ = q_cmd_; qd_target_.setZero();`；
       - **柔刹期间保持 `recording_allowed = true`**，完整录下减速曲线！
       - 在 [teleop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/teleop_core.cpp#L1667-L1699)：
         ```cpp
         const bool non_clutch_brake = braking_to_hold_ && !clutch_braking_.load(std::memory_order_acquire);
         if (non_clutch_brake) out.recording_allowed = false;
         if (braking_to_hold_) {
           // ... 计算 max_qd, max_qdd ...
           if (max_qd < 1e-4 && max_qdd < 2e-3) {
             q_safe_ = q_cmd_;
             has_q_safe_ = true;
             qdd_cmd_.setZero();
             tracker_.reset(q_cmd_, Vec6d::Zero(), Vec6d::Zero());
             braking_to_hold_ = false;
             if (clutch_braking_.exchange(false, std::memory_order_acq_rel)) {
               clutch_engaged_.store(true, std::memory_order_release);
               clutch_pause_start_t_.store(now, std::memory_order_release);
               last_recording_allowed_ = false;
               out.recording_allowed = false;
             }
             if (shutdown_pending_) { ... }
           }
         }
         out.state = state();
         out.q_cmd = q_cmd_;
         const bool held_by_clutch = clutch_engaged_.load(std::memory_order_acquire);
         if (out.state != TELEOP_ACTIVE || (braking_to_hold_ && !clutch_braking_.load(std::memory_order_acquire)) || held_by_clutch) {
           out.recording_allowed = false;
         }
         ```
       - **若在 `CLUTCH_BRAKE` 期间用户提前再按 `V` 取消离合**（`want == false && clutch_braking_`）：直接清 `clutch_braking_ = false; braking_to_hold_ = false;` 并以当前 `q_cmd_ - last_q_map_` 校验 `offsetWithinCap` 后重锚（若超限则继续刹停进 `CLUTCH_HOLD` 等待主臂回正），全程未产生暂停洞。
     - `CMD_CLUTCH` 请求 `engage=false`（`state() == TELEOP_ACTIVE && clutch_engaged_`）：
       - 要求 `meas_ok && has_last_q_map_ && last_leader_sample_ok_` 且 `cand_off = q_cmd_ - last_q_map_` 满足 `offsetWithinCap(cand_off)`；若超限则保持 `CLUTCH_HOLD` 不松（由 HUD 提示哪轴偏置超限，主臂略微回正再按 `V` 即可）；
       - 满足时更新 `clutch_offset_ = cand_off`、`clutch_offset_active_`、`clutch_pause_start_t_ = -1.0`、`clutch_engaged_ = false`；若开着 `precision_mode_` 同步更新 `prec_leader_anchor_ = q_cmd_; prec_follower_anchor_ = q_cmd_;`；重置 `one_euro_`、`has_prev_q_target_=false`、`last_qd_target_.setZero()`、`q_safe_=q_cmd_`、`q_target_=q_cmd_`。
     - `CMD_RELATIVE_ENGAGE`（仅 `state() == TELEOP_ALIGNING && !align_active_ && !freeze_hold_ && !braking_to_hold_ && meas_ok && has_last_q_map_ && last_leader_sample_ok_ && collision_guard_->checks() > 0 && !collision_guard_->hit()`）：
       - 校验 `(gate_.checkViolations(q_cmd_, planner_, false) & TV_HARD_BITS) == 0` 且 `offsetWithinCap(q_cmd_ - last_q_map_)`；
       - 通过则设置 `clutch_offset_ = q_cmd_ - last_q_map_`、`clutch_offset_active_`、`q_safe_ = q_cmd_`、`q_target_ = q_cmd_`、`qd_target_.setZero()`、`resetFilters()`、`state_.store(TELEOP_ACTIVE, release)`、`last_active_t_ = -1.0`、`last_recording_allowed_ = true`。
  6. **映射公式与离合期夹爪保护**：
     - `q_clutched = q_map + clutch_offset_`，`precision_mode_` 在 `q_clutched` 上叠加；`CMD_PRECISION` 开启锚点改为 `last_q_map_ + clutch_offset_`；
     - `clutch_braking_ || clutch_engaged_` 期间 `processLeaderSample` 仍持续更新 `last_q_map_` / 多圈解缠绕 / `last_leader_ok_t_`，夹爪目标锁死 `grip_safe_`（换手松主臂扳机绝不半空掉物）；`clutch_braking_` 期间 `out.recording_allowed = true`，`clutch_engaged_` 期间 `out.recording_allowed = false`。

---

### `T2`：Python `TeleopSafetyBridge` + `NativeTeleopController` + `default.yaml` 配置透传（~130 行）

- **定位文件**：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1209)
  - [teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L130-L220,L616-L690,L980-L1035)
  - [teleop_native.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_native.py#L36-L95,L146-L245)

- **精确改动**：
  1. `default.yaml` 在 `teleop:` 追加：`clutch_max_offset_deg: [95.0, 65.0, 65.0, 95.0, 95.0, 95.0]`；
  2. `TeleopConfig` & `parse_teleop_config`（`teleop_bridge.py`）：新增 `clutch_max_offset_deg: tuple[float, ...] = (95.0, 65.0, 65.0, 95.0, 95.0, 95.0)`，强校验长度 6、有限且每轴 `∈ [5.0, 180.0]`；
  3. `build_flat_teleop_config`（`teleop_native.py`）：新增 `"clutch_max_offset_rad": np.radians(np.asarray(tc.clutch_max_offset_deg, dtype=np.float64))` 注入 C++；
  4. `TeleopSafetyBridge`（`teleop_bridge.py`）：镜像实现 `clutch_engaged`、`clutch_offset_rad`、`clutch_offset_active`、`engage_relative() -> tuple[bool, str]`、`set_clutch(engaged) -> tuple[bool, str]`、`toggle_clutch() -> tuple[bool, str]` 与 `offsetWithinCap` 校验；`update()` 保持与 C++ `stepBridgePure` `<1e-12` 对拍；
  5. `NativeTeleopController`（`teleop_native.py`）：`__init__` 强校验 `RtLoopCore` 含 `teleop_set_clutch` / `teleop_engage_relative`（缺符号抛 `RuntimeError`，禁回退 Python）；暴露 `clutch_braking`、`clutch_engaged`、`clutch_offset_active`、`clutch_offset_rad`、`clutch_pause_start_t`、`set_clutch`、`toggle_clutch`、`engage_relative`。

---

### `T3`：`TeleopCollectSession` + `tools/teleop_collect.py` `V` 键交互、HUD 与 `notes` 留痕（~130 行）

- **定位文件**：
  - [teleop_collect_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L173-L248,L570-L618,L748-L797)
  - [teleop_collect.py](file:///mnt/rebot/rebotRS/tools/teleop_collect.py#L537-L561,L828-L1076)

- **精确改动**：
  1. **停稳时刻精确打点（与 C++ `clutch_pause_start_t` 严格对齐）**：
     - `TeleopCollectSession` 新增 `sync_clutch_state(clutch_engaged: bool, *, pause_start_t: Optional[float] = None, offset_rad: Optional[Sequence[float]] = None, now: Optional[float] = None)`，每轮控制循环调用：
       - 当 `self.recording` 且 `clutch_engaged` 由 `False -> True`（说明从臂**已完全刹停稳**、停录生效）：取 `t_start = pause_start_t`（优先 C++ 原子停稳时刻，Python 后端在切流完成且 `max|qd|<=0.03 rad/s` 后置位），记下待闭合暂停起点；
       - 当 `clutch_engaged` 由 `True -> False`：闭合 `[t_start, t_end]` 写入 `self._clutch_pauses`，清 `self._next_record_due = None` 平滑恢复 30 Hz 网格，并把新 `offset_rad` 与时间戳记入 `self._clutch_events`；
       - Python 后端踩下 `V` 时走柔刹 `_cut_stream(0.18)`，待流停稳（`not stream.active` 或 `max|qd|<=0.03 rad/s`）后再置 `bridge.set_clutch(True)` 停录，保证 Python/C++ 两侧刹停期均完整录帧！
  2. **`notes` 完整元信息（复用既有 `DatasetRecorder.end_episode(..., notes=...)`，零改 `dataset_recorder.py`）**：
     - `finish_episode` 写入：
       ```python
       notes = {
           "clutch_pauses": [list(p) for p in clutch_pauses],
           "clutch_count": len(clutch_pauses),
           "clutch_events": list(clutch_events),  # [{"t_mono": ..., "kind": "relative_engage"|"clutch_resume", "offset_rad": [...6]}]
           "relative_engaged_at_start": bool(rel_engaged),
           "handoff_fallback_to_ready": bool(handoff_fallback_to_ready),
       }
       ```
     - `_move_to_handoff_or_ready()` 在 `--handoff-mode auto` 求解失败回退 `ready` 时调用 `sess.note_handoff_fallback(True, reason=...)`（落实 Opus #8）。
  3. **`V` 键与 HUD 提示（`tools/teleop_collect.py`）**：
     - `ALIGNING` 按 `V`：调 `engage_relative()`；若因分轴偏置超限被拒，清晰打印超限关节与当前差值（如 `J2 差 74.2° > 上限 65.0°`，提醒先略移主臂再按 `V`）；成功则记入 `clutch_events`；
     - `ACTIVE` 按 `V`：调 `toggle_clutch()`，打印 `[CLUTCH-BRAKE] 正在柔刹停稳...` / `[CLUTCH-HOLD] 已停稳并暂停录帧` / `[CLUTCH] 已零跳变恢复 1:1 跟手`；
     - HUD（终端 & OpenCV 预览）实时显示 `[CLUTCH-BRAKE]` / `[CLUTCH-HOLD]` / `[REL maxΔ=XX°]`，且当大臂 `max(|ΔJ2|, |ΔJ3|) > 35°` 时追加 `(!ARM-OFF)` 提醒操作员留意末端方向旋转。

---

### `T4`：`export_lerobot_dataset.py` 静止核验分段拼接与连续 `k/fps` 时间戳重排（~110 行）

- **定位文件**：[export_lerobot_dataset.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L452-L595)

- **精确改动**：
  1. 读取 `raw_pauses = ((manifest.get("notes") or {}).get("clutch_pauses")) or []`；**无 `raw_pauses` 时走原单段路径逐位不变**；
  2. **同时兼容默认 `--gap-policy longest_run`（`L1481`）与严格 `--gap-policy skip_episode`**：
     - 对每段落入 `[image_times[0], image_times[-1]]` 内部的 `[t0, t1]`，用 `_state_action_at`（优先 500 Hz `trace.npz`）取暂停前末态 `st0` 与暂停后首态 `st1`；
     - **物理静止校验（fail-closed）**：要求 `max|st1.q_meas - st0.q_meas| <= 0.03 rad` 且 `|st1.grip_pos - st0.grip_pos| <= 0.08 rad`；任一段不通过则放弃拼接，交回原整段 `uniform` 逻辑（`longest_run` 告警截断 / `skip_episode` 整条拒收）；
     - 校验全部通过时，按暂停边界将 `trimmed_indices` 切分为 $K$ 段活跃区间，每段独立跑既有 `uniform` 30 Hz 网格重采样 + 段内 `runs` 连续性检查（段内真丢帧汇总 `dropped_frames / total_grid_frames`，按 `gap_policy` 严格拦截）；
     - 拼接相邻段时：
       - 第 $k$ 段末帧动作 `action_q / action_g` 对齐为第 $k+1$ 段首帧 `state_q / state_g`（零跨暂停时间插值）；
       - **显式重排连续时间戳（落实 Opus #3）**：`timestamps_mono = t0_first + np.arange(m_frames, dtype=np.float64) * period_s`（保证 `np.diff(timestamps_mono) == 1/fps` 误差 `<1e-9`，且 LeRobot Parquet 帧序列天然为严格连续 `k / fps_int`；原始采集时间另存 `raw_timestamps_mono` 备查）；
     - `gap_report` 追加 `"clutch_segments_stitched": K`、`"clutch_pauses_verified": len(valid_pauses)`。
  3. 可选过滤参数（默认关闭、保持兼容）：新增 `--skip-handoff-fallback` CLI 开关（默认 `False`），开启后自动跳过 `manifest.notes.handoff_fallback_to_ready == True` 的样本（落实 Opus #8）。

---

### `T5`：T10 质量门禁 `teleop_dataset_gate_offline_check.py` 分段适配（~70 行）

- **定位文件**：[teleop_dataset_gate_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/teleop_dataset_gate_offline_check.py#L41-L125,L153-L240)

- **精确改动**：
  1. 新增辅助 `_split_active_segments_for_clutch(ep, manifest, demo, t)`：读取 `manifest.get("notes", {}).get("clutch_pauses")`，用与 `T4` 相同的 `≤0.03 rad`（关节）与 `≤0.08 rad`（夹爪）静止校验核实每段暂停；**仅校验全部通过时返回分段索引列表 `segments`**，否则返回整段 `[all_idx]`（fail-closed，异常滑动样本必然在 `fps_ok` / `no_grid_gap` 失败！）；
  2. 分段后按段聚合 4 项指标（无 `clutch_pauses` 时仅 1 段，与旧逻辑逐位一致）：
     - `fps_ok`（原 `L168-174`）：`active_frames = sum(len(s) - 1 for s in segs)`、`active_dur = sum(t[s[-1]] - t[s[0]] for s in segs)`、`fps = active_frames / max(active_dur, 1e-6)`；
     - `_grid_gap_metrics`（原 `L175`）：逐段累加 `dropped` 并与 `align_episode_frames(..., gap_policy="skip_episode")`（`L187`，已含 T4 拼接）一致；
     - `_j1_freeze_count`（原 `L220`）与 `_wrist_jump_count`（原 `L232`）：逐段计算再求和，避免把跨暂停边界的主臂回正跳变误判为 `j1_freeze`！

---

### `T6`：纯离线自动化单测与全链路端到端验证（~220 行）

- **定位文件**：
  1. [test_cpp_teleop_core_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_teleop_core_parity.py)：新增 `test_clutch_brake_recording_relative_engage_and_parity_lt_1e12`：
     - **端到端刹停续录测试**：以 `1.2~1.4 rad/s` 运动中调用 `teleop_set_clutch(True)` → 验证 `clutch_braking == True` 期间 `recording_allowed == True` 且减速曲线完整连续 → 速度归零瞬间 `clutch_engaged` 翻 `True`、`recording_allowed` 翻 `False`、`clutch_pause_start_t > 0` → 期间大幅移动主臂（含过零绕圈）从臂与夹爪纹丝不动 → `teleop_set_clutch(False)` 零跳变 1:1 续跟；
     - **分轴偏置上限测试**：`J2` 差 `70° > 65°` 拒绝相对接管并保持 `ALIGNING`；`J4` 差 `80° <= 95°`、`J3` 差 `55° <= 65°` 允许相对接管并零跳变进入 `ACTIVE`；
     - C++/Python `<1e-12` 对拍、`CLUTCH + C 键 PRECISION` 正交不丢偏置、`H/R/disarm/fault` 归零、虚拟墙/自碰护栏零降级、`gil_acquires() == 0`。
  2. [test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py)：新增 `TeleopClutchCollectAndNotesTests`：
     - 模拟键序 `v(相对接管) -> s -> 运动 -> v(踩离合刹停) -> 停稳 -> v(松离合) -> y`，验证 `notes["clutch_pauses"]`、`notes["clutch_events"]`（含 6 轴 `offset_rad`）与 `notes["handoff_fallback_to_ready"]` 准确落盘；
     - 验证非法 `clutch_max_offset_deg` 配置上电前 `ValueError` fail-closed。
  3. [test_dataset_stream_export.py](file:///mnt/rebot/rebotRS/tests/test_dataset_stream_export.py)：新增 `test_export_and_t10_gate_clutch_stitch_and_continuous_timestamps`：
     - 合成含 `1.4 rad/s` 刹停段 + `1.8 s` 静止暂停 + 恢复段的样本（带 500 Hz `trace.npz`）：验证默认 `longest_run` 与严格 `skip_episode` 均无损拼接、`dropped_frames == 0`、`np.diff(timestamps_mono) == 1/30`（`<1e-9`）、`clutch_segments_stitched == 2`、且调用 T10 `check_episode` 返回 `passed == True`；
     - 负向测试：暂停期间发生 `0.15 rad > 0.03 rad` 滑动或段内真实掉 5 帧 → 导出 `skip_episode` 拒收、T10 `check_episode` 判 `passed == False`；
     - 回归测试：无 `clutch_pauses` 的旧样本逐位不变，`--skip-handoff-fallback` 精准跳过 `handoff_fallback_to_ready == True` 样本。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（零真机依赖，全部必过）

```bash
# 1. 重编 C++ 扩展（必须 0 错误）
cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j

# 2. 语法检查
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/utils/teleop_bridge.py \
  reference/reBot-DevArm-Grasp/utils/teleop_native.py \
  reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py \
  reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py \
  reference/reBot-DevArm-Grasp/scripts/checks/teleop_dataset_gate_offline_check.py \
  tools/teleop_collect.py

# 3. 架构分层 + 脚本布局 + 上游完整性门禁
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python -m unittest tests/test_layering.py tests/test_scripts_layout.py && \
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 4. 独立工具与 T10 门禁自检
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python tools/teleop_collect.py --selftest && \
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/checks/teleop_dataset_gate_offline_check.py --selftest

# 5. 定向核心回归（含新增全部测试 + 夹爪安全守门测试）
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python -m pytest \
  tests/test_cpp_teleop_core_parity.py \
  tests/test_cpp_teleop_rt_integration.py \
  tests/test_teleop_vla_pipeline.py \
  tests/test_teleop_cruise_brake_acc.py \
  tests/test_teleop_floor_touch.py \
  tests/test_dataset_stream_export.py \
  tests/test_gripper_safety.py \
  tests/test_layering.py \
  tests/test_scripts_layout.py -q

# 6. 全量测试回归
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python -m pytest tests/ -q

# 7. 严禁触碰文件相对 BASE_SHA 零改动断言
/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS diff --stat "$BASE_SHA" -- \
  reference/reBotArm_control_py/ \
  reference/reBot-DevArm-Grasp/config/calibration/teleop/leader_102_map.json \
  reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py \
  reference/reBot-DevArm-Grasp/utils/smolvla_client.py \
  reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py \
  reference/reBot-DevArm-Grasp/utils/dataset_recorder.py \
  reference/reBot-DevArm-Grasp/scripts/main.py \
  reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py \
  tools/smolvla_live.py
```

### 3.2 分阶段实机灰度（有独立支撑物在位 + 24V 供电预检）

> **上电前必做现场检查**：确认 24V 电源插头/线束无松动、`can0` UP、急停硬件按钮与独立机械支撑在位。

| 阶段 | 启动命令 | 现场条件与操作步骤 | 验收判据 |
| :---: | :--- | :--- | :--- |
| **Stage A（高位离合与刹停续录空走）** | `python tools/teleop_collect.py --live --teleop-backend cpp --handoff-mode ready --vel-scale 0.45` | 桌面清空；在 `ready` 位不对齐按 `V` 相对接管；高位移动中按 `V` 观察 `[CLUTCH-BRAKE] -> [CLUTCH-HOLD]`，抬回主臂再按 `V` 恢复，重复 3 次（含叠加 `C` 键精调与故意超 `65°` 测拒绝提示） | 接管与松离合 0 顿挫、0 跳变、0 急停；超限拒绝提示清晰；按 `R` 后偏置清零 |
| **Stage B（5 条低位抓取采集 + 导出 + T10 门禁全闭环）** | `python tools/teleop_collect.py --live --teleop-backend cpp --handoff-mode ready --vel-scale 0.75` | 桌中放木块，用 `V` 键相对接管+中途换手完成 5 条低位抓取（含至少 2 条运动中按 `V` 换手）；采集后跑 T10 门禁与 `rebot-vla` `export_lerobot_dataset.py --gap-policy skip_episode` 导出至 `/mnt/rebot/datasets/lerobot_v3/` | 主臂全程不撞桌不反拧；`5/5` 通过 T10 门禁且 `5/5` 无损导出（换手样本 `clutch_segments_stitched >= 2`、`dropped_frames == 0`、导出时间戳严格连续 `k/30`） |

### 3.3 后续第 2 步（`20261209-02` 预留边界）

本单验收后另开 `20261209-02`：新增独立接近轴交接位函数 `plan_side_oblique_handoff_pose`（`p_pre = p_grasp - d·approach`，`d=0.07 m`，沿用既有 `check_points_batch` 净空阈值）+ 先跑真实 RS URDF 全桌面（`r=0.28..0.60 m`）离线扫表定标倾角梯度与相机高度/光轴，再统一接通 `teleop H` 键与 `smolvla_live` Stage 0。

### 3.4 交付复用清单要求

执行交付时须附复用清单，列明每处复用的原文件、函数/常量名、行号及最小扩展说明（`TeleopCore::{applyCommands,processLeaderSample,tick500Hz}`、`TeleopSafetyBridge.update`、`DatasetRecorder.end_episode(..., notes=...)`、`export_lerobot_dataset.py` `uniform` 重采样核、`teleop_dataset_gate_offline_check.py::{_grid_gap_metrics,_j1_freeze_count,_wrist_jump_count,check_episode}`）。
