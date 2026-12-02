# 任务书 `20261201-01`（Rev.1）：放置主线三步走——Phase 0 失败可观测、Phase 1 真机基线、Phase 2A 空爪静止扫描与缓存

> 状态：`🟡 Rev.1 已定稿待执行`（2026-12-01，已合入代码核查 18 项修正与工作区策略 B）
> 前序基线：[20261128-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261128-01_task_place_observe_ik_alignment_and_fallback.md)（观察位尺子统一 / 顺位重试 / `arm_state` 状态机，已在 HEAD 落地）、[20261127-06](file:///mnt/rebot/rebotRS/docs/taskbooks/20261127-06_task_place_multi_yaw_cpp_referee.md)（多 yaw C++ 裁判）、[20261130-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-01_task_place_path_shadow_audit_and_tristate_voxel.md)（三态体素走廊审计，仅离线）
> 并发关联：[20261130-03](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md)（**在途未提交**：拆 `place_plan` / `vlm_flow` / `grasp_traj_exec` / `grasp_cfg`）、[20261130-05](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-05_task_global_fast_motion_policy.md)（待执行：全局运动门面，冻结裸 `move_to_traj`）、[20261130-02](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-02_task_calib_diag_return_and_nbv_phase1.md)（标定，Phase 1 前置）
> **不在本单**：支线 B（飞行建图 / Rust 持久融合图，已立 [20261201-02](file:///mnt/rebot/rebotRS/docs/taskbooks/20261201-02_task_live_3d_world_map_and_rt_ab.md)）；2B（`z_rel_max_m` 放宽与倾斜回退杆长补偿 + 末段受控下探 + 轴向退刀 + 放后空爪验证）；2C（走廊审计否决器）。

**目标**：不推翻现有闭环放置代码，按「先让失败可查（Phase 0）→ 用真机数据决定先修哪一段（Phase 1）→ 把最慢、最易失败的『抓后观察位』换成『空爪静止扫描 + 缓存』（Phase 2A）」三步推进。Phase 2A 默认关闭，一键可回退，回退后与现行行为逐位一致。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息

| 项 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 基线 | HEAD `15ce958`（`feat/cpp-rt-core`）+ 工作区 `20261130-03` 在途重构（未提交） |
| 强制 Python | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁裸 `python3`，无 `numpy`） |
| 强制 Git | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 离线基线（2026-12-01 核验） | `pytest tests/test_pick_and_place.py tests/test_gripper_safety.py` = `65 passed`；`tests/test_layering.py tests/test_scripts_layout.py` = `11 passed`；`scripts/verify_sources.py` 退出码 `0`；`pytest tests/ --collect-only` = `936 tests` |
| 规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1/§3/§4/§5/§6、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3/§3b/§4/§5、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |

### 0.2 关联任务书核实与工作区策略 B（⚠️ 执行前必读）

1. **与 `20261130-03`（在途未提交）——采用工作区策略 B**：
   主工作区里 `03` 已将部分辅助拆入未提交 / 未跟踪文件（`place_surface.py`、`corridor_audit.py`、`vlm_flow.py`、`grasp_traj_exec.py`、`grasp_cfg.py`、`scene_3d_calib.py` 等）。**严禁替 `03` 提交或暂存其未跟踪/在途重构文件**，严格按两批推进：
   - **批次一（当前即可执行，零触碰 `03` 在途文件）**：
     - **`Phase 0`（`T0.1~T0.4`）**：只改 `utils/place_flow.py`、`scripts/README.md`、`tests/test_scripts_layout.py`、`tests/test_pick_and_place.py`，并新增 `scripts/analysis/place_session_report.py`、`tests/test_place_session_report.py`。
     - **`T2A.1`（离线扫描算法核）**：仅新增 `utils/place_scan.py` 与 `tests/test_place_scan.py`（纯 `numpy` + 标准库，不改动任何 `03` 文件），可与 Phase 0 独立提交。
   - **批次二（必须等待 `20261130-03` 物主完成阶段提交后再在其提交之上执行）**：
     - **`T2A.2 ~ T2A.8`**：触及 `place_plan.py` / `place_surface.py`、`vlm_flow.py`、`live_ui.py`、`scripts/main.py`、`config/default.yaml`、`tests/test_layering.py`、`scripts/verify_sources.py`、`docs/ARCHITECTURE.md`。严禁与 `03` 在同一脏工作区混改或代交 `03` 文件。
   - 所有定位**按符号名 grep，不按行号盲改**（`place_flow.py` 等行号仅作当前核验锚点）。
2. **与 `20261130-05`（待执行）**：05 的 AST 门禁要求 `place_flow.py` 裸 `move_to_traj(` 只减不增，并冻结现有函数结构。本单新增运动一律走 `ptp_fn`（C++ `planPhaseSyncPtp`）/`blended_fn`（C++ `planBlendedLiftReturn`）/`move_ready_g_fn`，**新增 0 处裸 `move_to_traj(`**，且 **`T2A.3` 不把 `_execute_closed_loop_place_sequence` 尾段拆成新私有函数**（把 `move_to_traj(` 原地保留在 `_execute_closed_loop_place_sequence` 内部），避免与 05 的 AST 映射冲突。`move_to_traj(` 计数门禁：若 2A 先于 `05` 合入则 `<= 11`，若 `05` 先合入则 `== 0`。
3. **与 `20261128-01`（已落地）**：本单直接在其 `arm_state` 状态机与顺位重试之上扩展，沿用其 §3.2 的 Stage A/B/C 现场步骤。
4. **与 `20261130-02`（标定）**：Phase 1 前置（校零 → 手眼 → 双视角体检）即其 §3.2 Stage A/B，本单不重复标定细节，只核对结果（见 P1.0）。
5. **未跟踪标定目录保护**：`reference/reBot-DevArm-Grasp/config/calibration/` 为未跟踪目录（含今日 13:36 更新的 `hand_eye.npz`）。任何 git / worktree 操作前**先整目录备份**，严禁 `git clean`、严禁 `git add -A`；提交一律显式路径暂存。

### 0.3 C++ vs Rust vs Python 语言边界裁决

| 计算 | 依据 / 实测 | 裁决 |
|---|---|---|
| 空爪扫描位求解 + IK 预筛 | 复用 `solve_place_observe_candidates`（Python，已参数化）+ C++ `IkPlannerCore.solve_ik_checked`（80 候选 `<8 ms`，`tilt=45.0°` 时 `80/80` 可行） | **零新增原生代码**，经 `dataclasses.replace` 换扫描专用参数 |
| 去程 / 回位运动 | C++ `planPhaseSyncPtp`（`0.023 ms`）、`planBlendedLiftReturn`，经 `ptp_fn` / `blended_fn` / `move_ready_g_fn` | **零改动复用** |
| 10 帧时序中值 | 沿用 `DepthTemporalDenoiser`（`scene_3d_calib.py#L116-L132`）同款 `np.sort + np.take_along_axis`：本机实测 `10 × 480 × 848 float32` **min / median = `26.0 / 31.7 ms`**；单次、在静止期、不在 500 Hz 环内 | **Python（`place_scan.fuse_depth_frames`）**。虽 ≥10 ms，但 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3「接口稳定两周」对新接口不成立，§3b 规定 Rust 离线原型期不接生产；热点实测记入 Stage A，留待 §3b 复评 |
| 缓存 / 失效判定 / 候选解析 | 轻量逻辑与字符串/标量校验 | Python L3 |
| 放置状态机编排、扫描闸门 | L4 状态机 / 策略编排 | Python（`place_flow.py` / `vlm_flow.py`） |

**结论**：0 行 C++、0 行 Rust。以 `sha256sum` 基线断言 `cpp_core/`、`rust_core/` 零字节增量（见 §3.1）。

### 0.4 L0~L5 分层与登记三件套

| 文件 | 层 | 批次 / 改动 | 登记 / 约束 |
|---|---|---|---|
| `utils/place_flow.py` | L4 | 批次一 `T0.1 / T0.2`；批次二 `T2A.3` | 既有 4 组闭环单测（`TestWristClosedLoopPlacement`、`TestTier1PlaceFlow`、`TestTier3AutoClearLoop`、`TestClosedLoopPlace`）**零改动**全绿 |
| `scripts/analysis/place_session_report.py`（**新**） | L5 | 批次一 `T0.3`；批次二 `T2A.6` | 登记 `scripts/README.md`（同步把 `analysis/` 目录计数从现存错写的 `19` 修正并更新为 `17`）+ `tests/test_scripts_layout.py`（`"analysis": 16 → 17`）；仅标准库 |
| `utils/place_scan.py`（**新**） | L3 | 批次一 `T2A.1` | 仅 `numpy` + 标准库，**不 import `place_surface` / `place_flow` / `grasp_flow`**（防环、守 `layer(dst)<=layer(src)`）；批次二登记进 `ARCHITECTURE.md` §1 L3 与 `tests/test_layering.py::LAYER_MODULES[3]` |
| `utils/place_plan.py` + `utils/place_surface.py` | L3 | 批次二 `T2A.2` | `PlaceClosedLoopConfig.scan` 字段 + `_parse_closed_loop_config` 解析，保持 re-export 不变 |
| `utils/vlm_flow.py` | L4 | 批次二 `T2A.4` | `run_single_grasp_round` 扫描闸门与急停失效 |
| `utils/live_ui.py`、`scripts/main.py` | L4 | 批次二 `T2A.5` | `--place-scan` 与上电前 fail-closed；`scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 为 `main.py` 补注释 |
| `config/default.yaml` | — | 批次二 `T2A.2` | `pick_and_place.closed_loop.scan` 段，默认 `mode: "holding"`；`ALLOWED_LOCAL_MODS` 补注释；现有生产键**零变更** |
| `tests/test_place_scan.py`（**新**）、`tests/test_place_session_report.py`（**新**）、`tests/test_pick_and_place.py` | L5 | 批次一 `T0.4 / T2A.1`；批次二 `T2A.7` | — |
| `docs/ARCHITECTURE.md` | — | 批次二 `T2A.8` | §1 L3 行加 `place_scan`；§4 开关矩阵加 `pick_and_place.closed_loop.scan.mode` / `--place-scan` |

**严禁新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`。**

### 0.5 严禁触碰清单与默认回退边界

- **一字节不动**：`utils/{grasp_flow,grasp_traj_exec,grasp_cfg,side_session,base_frame_grasp,attitude_candidates,visual_servo,continuous_obs,estop,safe_exit,teach_lock}.py`、`drivers/robot/grasp_driver.py`、`cpp_core/`、`rust_core/`、`config/calibration/**`、`config/rebotarm_rs.yaml`、`config/rs_lift_path.json`、`tests/test_gripper_safety.py`、上游锁定快照。
- **已证伪 / 规范禁区（AGENTS §0 / §4）**：不降 J2/J3/J5 `kp`；不做无传感器力矩触底；不做末段视觉伺服；不开 `side_observe_azimuth_blend`；不重加 `tau_i` / `fs_assist_nm`；不豁免 `test_gripper_safety`。
- **默认关闭、逐位不变**：未加 `--place-scan` 时 `scan.mode == "holding"`，整条放置链（含既有单测）逐位不变；Phase 0 只增记录 / 标记 / 返回字典 `stage` 键 / 可选参数，不改任何运动、阈值与既有返回键；**T0.2 记录器与 `_trace_mark` 一致，严格以 `grasp_driver._trace.enabled` 为开关（不读原始 YAML 的 `robot.motion_trace.enabled`）**。
- **上电前 fail-closed（`exit 2` / `[Error]` + `return None`）**：`--place-scan` 缺 `--place`/`--auto-clear`；与 `--stop` / `--teach` / `--no-estop` 同用；`scan` 段任一键非法（未知键、`bool` 冒充数字、`NaN/Inf`、越界、枚举外、`tilt_deg ∉ [40, 80]`、`rescan_every_n != 1`）；`empty_cached` 与 `pick_and_place.mode: "dynamic"` 同用；`closed_loop.enabled: false`；关键词路由可达的托盘既未示教又未被 `--place-zone` 指定。
- **物理护栏（AGENTS §5.4）**：
  - **扫描仅空爪执行**：`grasp_driver._state in ("holding", "closing")` 即拒绝并零运动（沿用 `_grip_close_info` 的 `getattr` 容错读法，假驱动无该属性视为空爪）；
  - 每段新增运动均接入 `EStopAbort` + `_estop_ctx` + `_trace_mark`；
  - **规划 / IK / 转移 / 下放失败绝不半空松爪**：`empty_cached` 分支任一失败 → `_abort` → 携物 `_safe_return_holding_to_ready`（或原地刚性保持）；扫描段失败时爪空、臂回 `ready`，天然无坠物风险；
  - 扫描位不引入近桌 / 近壁动作：默认 TCP 高度沿用现行观察位范围 `observe_z_range_m`（≥ `0.20 m`），`ptp_fn(table_z_m=surface_hint)` 继续经原桌面门禁，不新增 `fingertip_floor_drop_m` / `palm_housing_floor_drop_m` 之外的下界；`camera_bracket` 碰撞包络与 `jaw_margin_m` 仍未开启 / 未标定，**扫描位 TCP 高度不得低于现行观察位下限**。

### 0.6 明确不做（已被数据或规范否决）

无传感器力矩触底；降 J2/J3/J5 `kp`；末段视觉伺服（相机被手爪遮挡且有近距盲区）；ACT / Diffusion Policy；重写放置代码；飞行建图进入放置控制闭环（支线 B 只读，见 `20261201-02`）；动态托盘缓存；本单纯 2D SAT 多物体跳扫写回（SAT 漏检 `place_surface.py:728` 的手爪/手掌 `soft_mask` 走廊检查，已锁定 `rescan_every_n = 1`，多物体跳扫留待后续高度网格印章专单）；默认值切换（`holding` 仍是默认）。

---

## 一、现状痛点与量化依据

### 1.1 真机证据与代码事实

| 编号 | 严重度 | 事实与证据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 | **闭环放置真机 0 成功**：`Log/trace` 现有 **537 份**录波，仅 3 份含 `place_*` 标记。其中闭环 2 份（`20261127-195342_exit`、`20261127-195543_exit`）均为 `place_observe_carry_blended` **`4.02 s / 3.87 s`**（J2 甩 139°）→ `place_observe_snapshot` → **`0.01~0.02 s` 后** `place_abort_return_blended`，死在拍照后的落点判定 / 规划；11-28 15:27（`Log/stop/20261128-152727_orange_rectangular_block`）观察位限位裕度不一致选中必死候选。此后多轮改动后**再无真机放置记录** | Phase 1 |
| **P2** | 🔴 | **中止原因没有落盘**：`_abort`（[place_flow.py#L233](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L233)）只 `log` 一行，不写 `_trace_mark` 元数据、不存会话 JSON；`Log/place/` 目录至今不存在 | `T0.1~T0.3` |
| **P3** | 🟢 事实 | **静态盲放（抓后直飞 `T_pre_place`）真机已跑通**：`20261127-153624_exit.npz` 连续 5 轮 `place_carry_blended` **`1.80~2.19 s`（中位 2.04 s）** → `place_descend` **`2.33~2.34 s`** → `place_release→place_exit` **`0.93~1.55 s`**，共 131 s 无中止。2A 的转移段与它走同一条 C++ `planBlendedLiftReturn` 路径 | `T2A.3` |
| **P4** | 🟡 | **观察位是最贵也最脆的一段**：每次约 `4 s`、抓着物体飞到高位、被迫用 `self_occlusion_*` 掩码硬剔除手爪 / 物体；只拍 **1 帧**即决策；`tilt_deg=0°` 与低裕度构型均会导致 `0/80` IK 可达（实测 `tilt=0°` 为 `0/80`、`15°` 为 `2/80`、`45°` 为 `80/80`） | `T2A.1~T2A.4` |
| **P5** | 🟡 | **深度噪声随距离陡增，飞行中仅时间对齐无法压到 ±3 mm**：`continuous_obs_report.py` 14 份 `Log/obs` 实录中位 max-axis std 为到达时刻 `9.1 mm` / SDK 时间戳 `8.8 mm` / 再加最优额外延迟 `7.8 mm`；`>30 cm` 每轴 `4.1~13.7 mm`，`12~20 cm` 仅 `0.1~2.6 mm`；`z_range_m >= 0.20 m, tilt=45°` 下相机到托盘中心最小几何距离约 `0.37 m`（无法靠近到 `12~20 cm`），故必须靠**静止多帧时序中值**压随机噪声 | `T2A.1` |
| **P6** | 🟡 | **最新标定进度（13:38 复核）**：`hand_eye.npz` 已于 `13:36:14` 更新；`config/rs_lift_path.json` 已于 `13:36:16` 更新（`rest[2] = -0.2°`、`rest[3] = -2.3°`，工作区未提交）；`Log/handeye_overlap/20261201-133821/report.json` 已达 **PASS**（前景中位错位 `4.3 mm` / ICP 偏移 `2.2 mm` / 桌面法向差 `0.30°`）；唯一未重采的是 **`config/place_zones.json`**（仍为 `2026-11-28 15:27:59` 旧零点下示教） | Phase 1 前置 |

### 1.2 流程对比

```text
[现行 holding：抓后观察位]（闭环真机 0 成功，2/2 死在拍照之后）
  抓取(持物,低位) ─▶ 直飞观察位 3.9~4.0 s ─▶ 停稳 + 拍 1 帧 ─▶ 决策 + C++ 裁判 ─▶ 转移 ─▶ 下放 ─▶ 松爪 ─▶ 退刀 ─▶ exit
                      ▲ 手爪/物体自遮挡、观察位 IK、单帧噪声 4~14 mm

[目标 empty_cached：空爪静止扫描 + 缓存]
  闸门（每个托盘抓前扫描，rescan_every_n=1；爪空，失败无坠物风险）
    ready(空爪) ─▶ 扫描位(tilt=45°) ─▶ 停稳 >=0.3 s + 丢 2 帧 + 取 10 帧 ─▶ 时序中值(float32) ─▶ 当场验证 ─▶ 缓存 ─▶ 回 ready
  每个物体
    抓取 ─▶ [缓存 → 多 yaw 分析 + C++ 裁判，不飞观察位] ─▶ blended 直飞 T_pre_place(≈2.0 s) ─▶ 下放 ─▶ 松爪 ─▶ 退刀 ─▶ exit
  失效（下一轮抓取前重扫）：每轮完成(rescan_every_n=1) / 示教改区 / 超龄 / 任一中止或急停（含 estop_recover 后）
```

### 1.3 数据对设计的三条约束

1. **放置目标 `±3 mm`，飞行中位姿散布中位 `8.8 mm`**：飞行建图不进控制闭环（P5）。2A 采用「静止停稳 + 10 帧 `np.sort + np.take_along_axis` 时序中值」。
2. **几何可达约束**：在安全高度 `z_range_m = [0.20, 0.26] m` 下，`tilt=0°` 全部 IK 不可达、`tilt=45°` 全部可达且实际相机到托盘中心距约 `0.37~0.45 m`。扫描位默认值设 `tilt_deg = 45.0`、`distance_range_m = [0.38, 0.45]`，不做无意义的 `12~20 cm` 扫档；记录是否回退到 `place_plan.py#L843` 扩展网格。
3. **余量只有 `3.5 mm`**：`z_surface_m` 的扫描重复性是 2A 的首要质量指标（Stage A 判据 `σ ≤ 1.0 mm`），并记录与示教 `surface_z_m` 的偏差供 `2B` 决定是否修正。

---

## 二、分项实施规范

执行顺序与工作区策略 B（严禁替 `20261130-03` 提交在途文件）：

```text
批次一（当前立即可做，零触碰 03 在途文件）:
  Phase 0 (T0.1→T0.4) ──▶ 提交① ──▶ Phase 1（P 键重示教后现场，按 P1.3 reason 判定）
  T2A.1（utils/place_scan.py + tests/test_place_scan.py）──▶ 提交②

批次二（等待 20261130-03 阶段提交后，在其提交之上执行）:
  T2A.2 → T2A.3 → T2A.4 → T2A.5 → T2A.6~T2A.8 ──▶ 提交③~⑤ ──▶ 2A Stage A→B→C
```

---

### 【批次一】Phase 0（半天~1 天，不改运动）：让每次失败都可追溯

#### T0.1：`place_flow.py` — 失败阶段标准化与录波语义标记（`~70 行`，L4）

1. **阶段词表（只增不改）**：沿用 `_abort(..., stage=...)` 现有取值，按时序 `context → observe_plan → observe_carry → observe_capture → observe_decision → place_plan → transfer → descend → release → retract → exit`。不经 `_abort` 的失败补齐 `stage`：`observe_carry_retreat_failed`→`observe_carry`；`place_exit_failed`→`exit`；静态盲放分支 `carry_retreat_failed` / `carry_failed`→`transfer`，`place_descend_failed`→`descend`，`plan.reason`（托盘不可达）→`place_plan`；`tray_full` / `missing_closed_loop_inputs`→`context`。所有失败返回字典**仅新增 `stage` 键**，既有键与取值零变更。
2. **`place_abort` 标记**：`_abort` 及上述直接返回，在**任何安全回位运动之前**调用 `_trace_mark(grasp_driver, "place_abort", reason=…, stage=…, arm_state=…, holding_at_grasp=…, zone=…, slot_index=…, elapsed_s=…)`，使标记时刻 = 决策时刻。
3. **决策 / 裁判标记**：`analyze_place_depth_multi_yaw` 返回后 `place_observe_decision`（`ok / reason / z_surface_m / plane_tilt_deg / coverage / occupied_frac / n_candidates`）；`select_best_place_plan` 返回后 `place_referee`（`checked / ik_ok / kept / reject_reasons`，成功时附 `win_yaw_deg / margin_deg / table_clear_m / referee_score`）。
4. **约束**：`_trace_mark`（`grasp_flow.py#L411-L430`）在录波关闭时对运动、硬件与磁盘零副作用（其内部 `_ui_stage_hook` 仅更新纯内存预览阶段文字，属无害界面文本）；新标签只增不改既有标签名与顺序；元数据保持标量 / 列表 / 字典，耗时 `<1 ms`。

#### T0.2：`place_flow.py` — 放置会话记录器（`~110 行`，L4）

1. **薄包装**：`execute_place_sequence` 改为薄包装——创建记录器 → 调用原函数体（改名 `_execute_place_sequence_impl`，签名仅新增可选 `run_log=None`）→ `finally` 补写 `result`（返回字典或异常类型）。**对外签名、返回契约、`ops` 透传不变**；`EStopAbort` 等异常先落盘再原样抛出。`_execute_closed_loop_place_sequence` 新增可选 `run_log=None`，在各阶段入口调用 `run_log.stage(...)`。
2. **启用条件（⚠️ P0 修正）**：**严禁读取原始配置 `cfg["robot"]["motion_trace"]["enabled"]`**（`config/default.yaml#L90-L92` 默认为 `true`，会导致单测往真实 `reference/reBot-DevArm-Grasp/Log/place/` 写垃圾数据）。启用条件必须与 `_trace_mark` 完全一致：
   `trace_enabled = bool(getattr(getattr(grasp_driver, "_trace", None), "enabled", False))`
   为 `False`（如假驱动无 `_trace`）时记录器彻底 no-op，零建目录、零写文件。根目录取 `getattr(ops, "project_root", None)`，缺省 `Path(__file__).resolve().parents[1]`。
3. **落盘位置**：`Log/place/<YYYYMMDD-HHMMSS>_<class>_<zone>_s<slot>/`，内容：

| 文件 / 键 | 内容 |
|---|---|
| `info.json`：`schema` / `kind` | `"place_run/1"` / `"place"`（2A 另有 `"scan"`，见 `T2A.3`） |
| `stamp`、`t_start_wall`、`t_end_wall` | 起止墙钟，用于与录波 `marks[].t_wall` 对齐 |
| `class_name`、`zone`、`slot_index`、`slot_count_before`、`scan_mode`、`holding_at_grasp`、`table_z_m`、`dry_run` | 路由与模式（Phase 0 时 `scan_mode` 恒 `holding`） |
| `grasp_context` | `grasp_tilt_deg / grasp_z_m / live_table_z_m / jaw_width_m / object_length_m / final_grasp6d / q_grasp` |
| `stages[]` | `{stage, t_s, arm_state, ok, note}`，按到达顺序追加 |
| `observe` | `n_candidates / n_feasible / hit_idx / hit_path(blended｜ptp｜cartesian) / backoff_m / tcp_z_m / T_cam2base / depth_valid_frac` |
| `decision` | `ok / reason / z_surface_m / plane_tilt_deg / coverage / occupied_frac / n_candidates` |
| `referee` | `checked / ik_ok / kept / reject_reasons / win{slot_xy_m, yaw_deg, tilt_deg, margin_deg, sv_min, table_clear_m, z_rel_m, surface_z_m}` |
| `result` | `ok / reason / stage / held_low / returned_ready / elapsed_s`（异常时附 `exception`） |
| `observe_color.png`、`observe_depth_mm.png`（`uint16`） | 拍帧时持引用，序列结束时落盘 |

4. **落盘时机与容错**：在序列 `finally`（臂已静止）一次性写入；全部 I/O `try/except`，异常只 `log("[Place][WARN] …")`，**绝不抛出、绝不阻塞运动**；原子写（`.tmp` → `rename`）；`numpy` / `Path` 经 `default=` 转 JSON-safe。

#### T0.3：新增 `scripts/analysis/place_session_report.py`（L5，`~140 行`）

- 只读、仅标准库、不触硬件。默认汇总 `Log/place/*/info.json`（可选 `operator.json`）：逐次一行 + 按 `stage`、`reason` 直方图 + **Phase 1 判定结论（按 P1.3 严格 `reason` 集合输出）**。
- `--mark <run_dir> --outcome {ok,tipped,shifted,scraped,other} [--shift-mm F] [--note S]`：写 `operator.json`（仅允许 `Log/place` 下路径）。
- `--selftest`：合成目录自检，退出码 `0`。
- **同步登记**：`scripts/README.md`（修正第 40 行现存错写的 `19` 为 `17` 并新增 `place_session_report.py` 说明行）；`tests/test_scripts_layout.py`（第 151 行 `"analysis": 16 → 17` + `ANALYSIS` 元组登记）。

#### T0.4：Phase 0 测试（`~180 行`）

- `tests/test_pick_and_place.py` 新增 `TestPlaceRunRecord`（复用 `_FakeArmController`、`_FakeDriver`、`TestClosedLoopPlace._cam_for/_ops/_closed_env`，传入 `tmp_path` 作为 `ops.project_root`；给假驱动挂 `_trace` 假对象记录 `mark` 且 `enabled=True`）：
  1a. `zero_depth=True`（返回全零 `uint16` 数组，`place_flow.py#L473` 进入 `analyze_place_depth_multi_yaw`）→ `result.stage == "observe_decision"`、`result.reason == "observe_depth_invalid"`、`place_abort` 标记含 `reason/stage/arm_state`、`observe_depth_mm.png` **存在**、`open_count == 0`；
  1b. `depth=None`（假相机无有效深度帧）→ `result.stage == "observe_capture"`、`observe_depth_mm.png` **不存在**、`open_count == 0`；
  2. 成功全程 → `stages[]` 覆盖 `observe_plan … exit`，`referee.win` 非空，`place_observe_decision` / `place_referee` 标记各 1 次；
  3. `observe_carry_retreat_failed` 与 `place_exit_failed` → 返回字典含 `stage`，且有 `place_abort` 标记；
  4. **录波关闭门禁**：`cfg["robot"]["motion_trace"]["enabled"] = True` 但假驱动无 `_trace`（或 `_trace.enabled = False`）→ **不建 `Log/place`、不写标记**；
  5. 记录器 I/O 故障（只读目录）→ 放置结果不变、不抛异常。
- `tests/test_place_session_report.py`：合成 `Log/place` 目录 → 直方图、**`reason` 精准过滤验证**（观察段 5 个 `reason` `>= 3/10` 命中 2A；`tray_full` / `missing_grasp_tilt` / `no_free_slot` / `placement_area_full` **不计入** 2A 触发）、`--mark` 写 `operator.json`、`--selftest` 退出码。

**Phase 0 出口门禁（E0）**：① §3.1 批次一离线门禁全绿；② 既有 4 组闭环单测**零改动**全绿；③ `place_flow.py` diff 无任何 `controller.*` / `ptp_fn` / `blended_fn` 参数改动；④ 裸 `move_to_traj(` `<= 11`。

---

### Phase 1（现场，零代码改动）：用现行闭环放置代码拿真机基线

#### P1.0 前置核对（顺序：物理校零 → 手眼 → 双视角 → 托盘示教，不可颠倒）

| # | 项 | 判据 / 动作 | 现状快照（2026-12-01 13:38 实查） |
|---|---|---|---|
| 1 | 物理校零 `J3` / `J4` + 同步 `config/rs_lift_path.json` | 见 `20261130-02` §3.2 | `rs_lift_path.json` 于 `13:36:16` 更新（`rest[2]=-0.2°`, `rest[3]=-2.3°`，未提交）；**需操作者确认物理校零早于 `13:36:14` 手眼标定** |
| 2 | 重标手眼 | `collect_handeye_eih.py --sdk-distortion` 达标 | `hand_eye.npz` 已于 **`13:36:14`** 更新 |
| 3 | 双视角体检 | `two_view_overlap.py --auto` | `Log/handeye_overlap/20261201-133821/report.json` = **PASS**（前景中位错位 **`4.3 mm`** / ICP 偏移 **`2.2 mm`** / 桌面法向差 **`0.30°`**） |
| 4 | 重新示教托盘（P 键） | `place_zones.json` 时间戳晚于 1~3；`xy` 与 `surface_z_m` 重取 | 仍是 **`2026-11-28 15:27:59`** 旧示教 → **唯一未完成项，Phase 1 前必须重示教** |
| 5 | 现场安全与记录 | 支撑在位、手握 `Ctrl+Space`；全程 `--log`；Phase 0 已合入 | — |

#### P1.1 运行矩阵（≥10 次放置，现行默认融合配置 `holding` 路径）

> 注意：`scripts/main.py` 默认融合配置已挂载 `presets.auto`，**不要加 `--side`**（加 `--side` 会切为 `prefer_side`）。`--auto-clear` 进实时画面后按 **`A` 键**启动连续清桌（`vlm_flow.py#L1852`）。

| 批 | 条件 | 次数 | 启动命令与按键 |
|---|---|---|---|
| A | 空托盘、单把 | 3 | `python scripts/main.py --place --place-zone right_tray --log`（按 `G`） |
| B | 托盘内已放 1~2 个物体、单把 | 4 | 同上（按 `G`） |
| C | 桌面 3 个木块连续清桌 | 3 | `python scripts/main.py --auto-clear --place-zone right_tray --log`（按 `A`） |

- 每次放置后 30 s 内 `place_session_report.py --mark <run_dir> --outcome …` 标注；第 1 次运行后立即核对 `Log/place/` 已产出 `info.json` 与观察帧。

#### P1.2 现场红线

- 任一次 `held_low=True` 或「按 U 手动松爪」：支撑 / 手扶下手动松爪，停机检查；
- 任一次**非 `place_release` 阶段** `open_gripper` = **P0 缺陷**，立即停止、保留录波；
- 急停（`Ctrl+Space`）后先回 `ready`；同一目标中止最多重试 1 次。

#### P1.3 判定表与归档（严格按 `reason` 统计，避免把满盘 / 缺上下文误算入 2A）

| 统计项（≥10 次放置） | 判据 | 结论与下一步 |
|---|---|---|
| **观察段失败**（`result.reason ∈ {observe_pose_unreachable, observe_ik_failed, observe_carry_failed, observe_carry_retreat_failed, observe_depth_invalid}`） | **≥3 / 10** | **2A 立即上真机灰度（优先级最高）** |
| 满盘 / 上下文缺失（`reason ∈ {tray_full, no_free_slot, placement_area_full, missing_grasp_tilt, missing_grasp_height, missing_closed_loop_inputs}`） | 独立统计，**不计入 2A** | 检查示教区/空位/前置状态 |
| 规划段失败：`stage = place_plan` 且排除 `no_free_slot / placement_area_full` | ≥3 / 10 | 另立「裁判门禁阈值复核」小单；2A 照常推进 |
| 执行段失败：`stage ∈ {transfer, descend, exit}` | ≥1 | 查 `info.json` 与录波；`descend` → 2B；其余单点修复 |
| 放下后倒或偏：operator `tipped` / `shifted`（仅统计 `result.ok`） | ≥1 次且可复现 | **2B 优先于 2A 真机灰度**（2A 代码仍可离线推进） |
| 邻物擦碰 / 带翻：operator `scraped` | ≥1 次 | 立项 2C |
| 全部成功 | — | 记录观察段中位耗时；是否推 2A 由用户拍板 |

归档：`place_session_report.py` 全文输出写入 `audit-dumps/20261201-01_place_phase1_audit.md`，回填 [台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)。

---

### 【批次一末段】T2A.1：新增 `utils/place_scan.py`（L3，`~260 行`，仅 `numpy` + 标准库，不碰 `03`）

| 符号 | 语义 |
|---|---|
| `PlaceScanConfig`（frozen dataclass）+ `parse_place_scan_config(raw)` | 字段与默认值见 `T2A.2`；严格校验：未知键、`bool` 冒充数字、`NaN/Inf`、越界、枚举外、区间反序、`tilt_deg ∉ [40.0, 80.0]`、`rescan_every_n != 1` → `ValueError("pick_and_place.closed_loop.scan.<key> …")` |
| `PlaceScanCache` | `zone_sig`、`depth_mm`（**`float32`**，`<=0` 或 `NaN` 为无效；与 `DepthTemporalDenoiser` 输出一致）、`K`、`T_cam2base`、`T_tcp`、`q`、`stamp_mono/stamp_wall`、`epoch`、`n_frames`、`valid_frac`、`depth_std_mm`、`tcp_drift_mm`、`center_distance_m`、`backoff_m`、`tcp_z_m`、`used_extended_grid`、`z_surface_m`、`coverage`、`occupied_frac`、`plane_tilt_deg`、`tray_full`、`placed_since_scan`、`record_dir` |
| `zone_signature(zone)` | `(name, xy_base_m, yaw_rad, surface_z_m, exclude_radius_m, exclude_half_xy_m, tray_wall_m, tray_bottom_m)`，浮点按 `1e-6` 量化 |
| `fuse_depth_frames(frames, *, min_depth_m, max_depth_m)` | **同款 `DepthTemporalDenoiser` 算法（`scene_3d_calib.py#L116-L132`）**：一次 `np.sort + np.take_along_axis` 逐像素时序中值，有效像素 = `isfinite & (mm > lo) & (mm < hi)`，有效帧数 `>= ceil(T/2)` 才有效（偶数保留 `.5`）；输出 `(median_mm: np.ndarray[float32], valid_frac: float, depth_std_mm: float)`；实测 `10 × 480 × 848` 为 `26.0 / 31.7 ms`（PNG 导出时再截断转 `uint16`） |
| `scan_cache_stale_reason(cache, zone, scan_cfg, *, now_mono, epoch, image_shape=None)` | 返回 `None` 或 `missing / zone_changed / expired / count / epoch / shape` |
| `resolve_scan_zones(zones, forced_zone, default_zone)` | `forced_zone` 非空 → 仅它；否则 `source == "taught"` 的托盘 ∪ `default_zone`；并给出「关键词路由可达但不在扫描集」的托盘名 |

> **移除纯 SAT 足迹写回**：因 2D 有向矩形 SAT 会漏检 `place_surface.py#L728-L729` 的 `soft_mask = (soft_finger | soft_palm).astype(np.float32)` 手爪/手掌走廊碰撞检查，本单**移除 `PlacedFootprint`、`exclude_candidates_by_footprints` 与 `footprint_margin_m`**，并将 `rescan_every_n` 锁死为 `1`（fail-closed）；保留 `count` 失效分支契约，多物体跳扫留待后续高度网格印章专单。

**`tests/test_place_scan.py`（可随批次一先跑先交）**：① `parse_place_scan_config` 默认 `mode="holding"`、`tilt_deg=45.0`、`rescan_every_n=1`；非法 `mode` / 未知键 / `bool` 冒充数字 / `NaN` / `tilt_deg ∈ {0.0, 39.9, 80.1}` / `rescan_every_n ∈ {0, 2, 5}` / 区间反序均 `ValueError`；② `fuse_depth_frames`（`float32`）与 `DepthTemporalDenoiser(window=T)`（`enable_flying=False`）逐像素对拍（`< 1e-6`，含偶数有效帧 `.5`、无效像素、整列无效）；③ 合成带噪斜面 `T=10` 帧后随机噪声 `σ ≤ 0.45×` 单帧，系统偏置不变；④ `scan_cache_stale_reason` 六个分支全覆盖；⑤ `resolve_scan_zones` 三类场景全覆盖。

---

### 【批次二】Phase 2A 接入（须等 `20261130-03` 阶段提交后在其之上执行）

#### T2A.2：配置与解析（`~45 行`，03 提交后）

- `PlaceClosedLoopConfig` 新增 `scan: PlaceScanConfig = field(default_factory=PlaceScanConfig)`；`_parse_closed_loop_config` 末尾加 `scan=parse_place_scan_config(raw.get("scan"))`。
- `config/default.yaml` 的 `pick_and_place.closed_loop` 末尾新增（**默认 `holding`，其余既有键零变更**）：

```yaml
    scan:                              # 20261201-01 T2A.2：空爪静止扫描 + 缓存（默认关闭；--place-scan 开启）
      mode: "holding"                  # "holding" 现行抓后观察位 / "empty_cached" 空爪扫描 + 缓存
      frames: 10                       # 静止采集帧数（5~30）
      drain_frames: 2                  # 停稳后先丢弃的旧帧（0~10）
      dwell_s: 0.30                    # 停稳时间下限（0.10~2.0）
      capture_timeout_s: 1.50          # 采集窗口超时（0.5~5.0）
      max_tcp_drift_mm: 1.0            # 采集窗内 TCP 位置漂移上限
      max_joint_drift_deg: 0.30        # 采集窗内关节漂移上限
      rescan_every_n: 1                # 锁定 1（多物体跳扫待高度网格印章专单；!=1 fail-closed）
      max_age_s: 1800.0
      distance_range_m: [0.38, 0.45]   # z>=0.20m + 45° 下最小几何距离 ~0.37m，匹配可行 IK 族
      backoff_range_m: [0.14, 0.18]
      z_range_m: [0.20, 0.26]          # 不得低于现行观察位下限（见 0.5 物理护栏）
      tilt_deg: 45.0                   # [40.0, 80.0]；0° 为 0/80 不可达且 <40° 会触发扩展网格
      tilt_backtrack_deg: 16.0
```

#### T2A.3：`place_flow.py` — 扫描、缓存分支与失效（`~240 行`，L4，03 提交后）

1. **抽取共享私有函数 `_resolve_place_ik(controller, grasp_cfg, ops, log)` → `(ik_check, cpp_planner)`**：原样搬出 `_execute_closed_loop_place_sequence` 开头构造 `ik_check` / `cpp_planner`（`margin_deg = max(10.0, ik_candidates.joint_limit_margin_deg)`）代码块。
2. **`PlaceSessionState`** 新增 `scan_caches: dict[str, PlaceScanCache]`、`scan_epoch: int = 0`；辅助 `invalidate_scan_caches(place_state, why, *, zone=None)`。
3. **`_wait_observe_still` 留够超时余量（⚠️ 修正）**：
   将 `place_flow.py#L179-L184` 签名改为：
   `def _wait_observe_still(ops, grasp_driver, settle_s: float, *, max_wait_s: Optional[float] = None) -> Optional[dict]:`
   缺省 `max_wait_s = max(0.60, float(settle_s) + 0.40)`，返回 `wait_arm_still` 字典（既有调用忽略返回值，向后兼容）。
4. **`_scan_zone(...)`**（空爪扫一个托盘，返回 `{ok, reason, stage, cache, need_ready}`）：
   1. 取 1 帧确定尺寸 → 读不到即 `scan_no_frame`（零运动）；
   2. 扫描位求解：`replace(pcfg, closed_loop=replace(cl, observe_distance_range_m=scan.distance_range_m, ...))` 调用 `solve_place_observe_candidates(..., grasp_tilt_deg=scan.tilt_deg, open_xy_m=None, q_grasp=当前关节, final_grasp6d=None, ik_check, cpp_planner)`；取前 80 中最多 8 个可行者，无 → `scan_pose_unreachable`（零运动）；
   3. 运动：`estop_ctx_fn` + `_trace_mark("place_scan_move")` → `ptp_fn(..., phase_sync=True, table_z_m=surface_hint, label=f"place-scan:{zone.name}")`（无笛卡尔兜底），记录命中候选的 `center_distance_m / backoff_m / tcp_z_m / used_extended_grid`；
   4. 停稳：`_wait_observe_still(ops, grasp_driver, max(scan.dwell_s, pcfg.pre_place_settle_s))`，`settled is False` → `scan_arm_not_still`；
   5. 采集：`_trace_mark("place_scan_capture")`；丢弃 `drain_frames` 帧后读 `frames` 个**不同帧**（`depth_ts_us` 去重，无元数据按 `>= 1/fps` 轮询）；超 `capture_timeout_s` → `scan_capture_timeout`；首末漂移超限 → `scan_arm_not_still`；
   6. 融合：`fuse_depth_frames(...)` 返回 `float32` `median_mm`；`T_cam2base = compose_cam_to_base_transform(...)`；
   7. 当场验证：`analyze_place_depth_multi_yaw(median_mm, ...)`——`observe_depth_invalid` → `scan_depth_invalid`；`placement_area_full` → 缓存有效但 `tray_full=True`，`ensure_place_scans` 返回 `ok=False, reason="scan_tray_full"`；
   8. 回位：`_trace_mark("place_scan_return")` → `move_ready_g_fn(...)`；`EStopAbort` 透传，其它异常 → `scan_return_failed` + `need_ready=True`；
   9. 写缓存与 `Log/place/<stamp>_scan_<zone>/`（`kind: "scan"`，含 `pose{center_distance_m, backoff_m, tcp_z_m, used_extended_grid}`）；**严格以 `grasp_driver._trace.enabled` 为开关落盘**，PNG 深度导出转 `uint16`。
5. **`ensure_place_scans(...)`**：`scan.mode != "empty_cached"` → 立即 `{"ok": True, "skipped": "mode"}`；检查 `grasp_driver._state ∉ {holding, closing}` 与在 `ready`；对 `resolve_scan_zones` 中失效者逐个 `_scan_zone`。
6. **`_execute_closed_loop_place_sequence` 的 `empty_cached` 分支**（在 `solve_place_observe_candidates` 前分流；`holding` 分支零改动；**不把尾段拆成新函数以兼容 `20261130-05`**）：
   1. 跳过观察位求解 / 飞行 / 单帧拍摄；检查 `scan_cache_stale_reason(...)`，非空 → `_abort(f"scan_cache_{why}", stage="scan_cache")`（`grasp_low` 走 `_safe_return_holding_to_ready`，不松爪）；
   2. `decision = analyze_place_depth_multi_yaw(cache.depth_mm, ...)` 与 `holding` 同参同路径；
   3. `select_best_place_plan(..., q_obs=q_now)`：**显式注意 `q_obs` 在 `place_plan.py#L1282, L1345-L1346, L1450-L1452` 同时充当「路径/扭转打分参考」与「IK 求解种子」**（因此 Phase 1 抓后高位种子 vs 2A 低位抓取种子下的裁判分数/可行率不构成单变量对比）；
   4. 转移：`blended_fn(plan.T_pre_place, ..., trace_tag="place_carry_blended", ...)`；失败 → `_safe_return_holding_to_ready` → `ptp_fn(T_pre_place, phase_sync=True)`；仍失败 → `_abort("place_transfer_failed", stage="transfer")`（无 `move_to_traj` 兜底）；
   5. 其后下放 / 松爪 / 退刀 / exit / 记录继续与 `holding` 分支在 `_execute_closed_loop_place_sequence` 内**共用同一尾段代码**（`obs_sel` 为空时 `observe_backoff_m` / `observe_tcp_z_m` 置 `None`）；成功后 `cache.placed_since_scan += 1`，写入 `scan_age_s`；
7. **失效挂钩**：`_execute_closed_loop_place_sequence` `finally` 中凡未成功（含 `_abort`、`EStopAbort`、`place_exit_failed`）即 `scan_epoch += 1`；`vlm_flow` 见 `T2A.4`。
8. **`run_auto_clear_loop`（`place_flow.py#L1515`，⚠️ 检查顺序修正）**：
   **必须先于 `if not gres.get("grasp_ok"):` 判断** `if gres.get("status") == "place_scan_failed":` → `stop_reason = "place_scan_failed"`、写入 `records`、`break`（否则因 `grasp_ok=False` 被吞进抓取失败计数）。

#### T2A.4：`vlm_flow.run_single_grasp_round` — 抓取前扫描闸门与急停失效（`~35 行`，03 提交后）

- 插入位置：`stiffen_j1_and_update_ready` 与 `state.need_ready` 恢复分支**之后**、`"[G] Capture and estimate grasp"` **之前**。
- **⚠️ 急停失效缺口修补**：`vlm_flow.py#L1399-L1400` 当 `ops.estop_recover(...)` 成功时会置 `state.need_ready = False`，从而跳过后续 `need_ready` 分支！因此**任何触发 `EStopAbort`（`estop_triggered=True`）的路径——包括扫描闸门 `except EStopAbort:` 与本轮抓取/放置中的 `EStopAbort` 处理——都必须立即调用 `invalidate_scan_caches(place_state, "estop")`**，并在 `need_ready` 恢复分支同步调用作为双保险。

#### T2A.5：CLI 与上电前 fail-closed（`~60 行`，03 提交后）

- `scripts/main.py::parse_args` 新增 `--place-scan`；`_apply_launch_profile` 缺 `--place`/`--auto-clear` → `exit 2`。
- `utils/live_ui.py::prepare_live_startup`：`--place-scan` 写入 `scan.mode = "empty_cached"`；`parse_place_config` 之后，凡 `scan.mode == "empty_cached"` 执行 §0.5 全部 fail-closed 校验（含关键词路由可达但未扫描托盘），不通过则 `[Error]` + `return None`（不开相机）。

#### T2A.6：`place_session_report.py --scan-stats`（`~60 行`）

按托盘聚合 `kind == "scan"`：次数、`z_surface_m` 均值 / `σ` / 极差、`coverage` 均值、`tcp_drift_mm` 最大值、`used_extended_grid` 占比、`depth_std_mm` 中位数、与示教 `surface_z_m` 偏差、耗时，以及 Stage A 判据结论。

#### T2A.7：Phase 2A 闭环与 CLI 测试（`~220 行`，03 提交后）

- `tests/test_pick_and_place.py::TestPlaceScanCached`：
  ① `ensure_place_scans` → 缓存 → 成功：`open_count == 1`、`place_carry_blended` 命中、无 `place-observe` / `place_observe_carry*`；
  ② 缓存失效（`zone_changed` / `expired` / `epoch` / `count`）→ `_abort`、`open_count == 0`、携物回 `ready`、`scan_epoch` 递增；
  ③ 扫描失败（零深度 / `ptp` 全拒零 `move_to_traj` / 漂移 / `holding` 非空爪）全路径；
  ④ `EStopAbort` 发生且 **`estop_recover` 返回 `True`（`need_ready=False`）时仍断言 `scan_epoch` 递增**；
  ⑤ `scan.mode == "holding"` 时零调用、行为逐位一致；
  ⑥ `run_auto_clear_loop` 遇 `place_scan_failed`（且 `grasp_ok=False`）**立即 `break` 且 `stop_reason == "place_scan_failed"`**；
  ⑦ CLI 门禁覆盖 `--place-scan` 冲突组合、`rescan_every_n=2` / `tilt_deg=0`、`mode: dynamic`、未示教托盘路由等（均不调用 `make_camera`）。

#### T2A.8：登记与文档收口（`~35 行`，03 提交后）

更新 `docs/ARCHITECTURE.md`（§1 L3 + §4 开关矩阵）、`tests/test_layering.py::LAYER_MODULES[3]`、`scripts/verify_sources.py::ALLOWED_LOCAL_MODS`（`main.py`、`config/default.yaml` 补 `20261201-01` 注释）、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁

#### 批次一门禁（Phase 0 + `T2A.1`，当前工作区立即执行）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
ROOT=/mnt/rebot/rebotRS
G=$ROOT/reference/reBot-DevArm-Grasp

grep -c "move_to_traj(" $G/utils/place_flow.py    # 基线 <= 11
$PY -m py_compile $G/utils/place_flow.py $G/utils/place_scan.py $G/scripts/analysis/place_session_report.py \
  $ROOT/tests/test_place_scan.py $ROOT/tests/test_place_session_report.py $ROOT/tests/test_pick_and_place.py
$PY -m unittest $ROOT/tests/test_scripts_layout.py -v
$PY -m pytest $ROOT/tests/test_pick_and_place.py $ROOT/tests/test_gripper_safety.py \
  $ROOT/tests/test_place_scan.py $ROOT/tests/test_place_session_report.py -q
$PY $G/scripts/analysis/place_session_report.py --selftest
```

#### 批次二全量门禁（03 提交后，在其干净基线 / 独立 worktree 上执行）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
ROOT=/mnt/rebot/rebotRS
G=$ROOT/reference/reBot-DevArm-Grasp

# 0. 指纹基线（含 03 新增的 grasp_traj_exec.py / grasp_cfg.py）
( cd $ROOT && { find reference/reBot-DevArm-Grasp/cpp_core reference/reBot-DevArm-Grasp/rust_core -type f \
    -not -path '*/target/*' -not -path '*/build/*' -not -name '*.so' -not -name '*.pyc' ; \
  for f in grasp_flow grasp_traj_exec grasp_cfg side_session base_frame_grasp attitude_candidates visual_servo continuous_obs estop safe_exit teach_lock; do \
    echo reference/reBot-DevArm-Grasp/utils/$f.py; done; \
  echo reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py; echo tests/test_gripper_safety.py; } \
  | sort | xargs sha256sum ) > /tmp/20261201-01_guard.sha256

# 1. 语法 + 架构分层 + 上游逐字节完整性
$PY -m py_compile $G/utils/place_flow.py $G/utils/place_scan.py $G/utils/place_plan.py $G/utils/place_surface.py \
  $G/utils/vlm_flow.py $G/utils/live_ui.py $G/scripts/main.py $G/scripts/analysis/place_session_report.py \
  $ROOT/tests/test_place_scan.py $ROOT/tests/test_place_session_report.py $ROOT/tests/test_pick_and_place.py
$PY -m unittest $ROOT/tests/test_layering.py $ROOT/tests/test_scripts_layout.py -v
$PY $ROOT/scripts/verify_sources.py

# 2. 定向 + 全量回归
$PY -m pytest $ROOT/tests/test_pick_and_place.py $ROOT/tests/test_gripper_safety.py \
  $ROOT/tests/test_place_scan.py $ROOT/tests/test_place_session_report.py $ROOT/tests/test_place_path_shadow_audit.py -q
$PY $G/scripts/analysis/place_session_report.py --selftest
$PY -m pytest $ROOT/tests/ -q

# 3. 零越界硬断言（指纹不变；move_to_traj 若早于 05 合入则 <=11，若晚于 05 则 ==0）
( cd $ROOT && sha256sum -c --quiet /tmp/20261201-01_guard.sha256 ) && echo OK_guard_unchanged
```

### 3.2 分阶段有支撑真机灰度（离线全绿后由操作者现场执行；任一半空松爪 = P0，立即回滚为 `holding`）

| 阶段 | 启动命令（默认 `presets.auto`，不加 `--side`）与现场条件 | 通过判据 |
|---|---|---|
| **Phase 1（基线，现行 `holding`）** | 见 P1.0~P1.2（补完 `P` 键重示教、`--log`、支撑在位、手握急停） | ≥10 次放置**均**产出 `info.json` + 观察帧；`place_session_report.py` 按 P1.3 严格 `reason` 集合给出判定；归档 `audit-dumps/20261201-01_place_phase1_audit.md` |
| **2A Stage A（空桌零物体，扫描验证）** | `python scripts/main.py --auto-clear --place-scan --place-zone right_tray --log`（进画面按 **`A` 键**）；桌面无物体、托盘空、爪空；独立进程重复 5 次（不做不切实际的 `12~20 cm` 扫档，按配置 `tilt_deg=45.0, distance_range_m=[0.38, 0.45]` 实测） | 5/5 扫描 `ok`；`z_surface_m` 5 次 **`σ ≤ 1.0 mm`**；`coverage >= 0.80`；`tcp_drift_mm <= 1.0`；与示教 `surface_z_m` 偏差均值 `<= 5 mm`；扫描窗口内 500 Hz 环无 `>50 ms` 停顿，`dt p99.9` 不劣于 11-28 后基线（中位 `4.4 ms`）；`place_session_report.py --scan-stats` 全 PASS |
| **2A Stage B（单把闭环，`rescan_every_n=1`）** | `python scripts/main.py --place --place-scan --place-zone right_tray --log`，G 键 7 把（空托盘 3 + 带 1~2 物体 4） | 录波**无** `place_observe_carry*` 标记；`place_carry_blended` 耗时 `<= 2.5 s`；端到端成功 `>= 6/7` 且不低于 Phase 1；任何失败 `open_count == 0` 且携物回 `ready`；`info.json` 齐全 |
| **2A Stage C（连续清桌，`rescan_every_n=1`）** | `python scripts/main.py --auto-clear --place-scan --place-zone right_tray --log`（按 **`A` 键**）桌面连续 3 件 | 3/3 每轮抓取前先空爪重扫，放入空位且不压已放物体；满盘 / 中止时爪不松、不重复起拔 |

### 3.3 交付复用清单（执行完成交付时必须按本表填写；行号待回填）

| 复用 / 新增 | 文件 | 函数 / 常量 | 核验锚点 | 改动说明 |
|---|---|---|---|---|
| 复用 | `utils/place_flow.py` | `_execute_closed_loop_place_sequence`、`_abort`、`arm_state`、`_safe_return_holding_to_ready`、`_wait_observe_still`（`#L179-L184`）、`_read_latest_wrist_frame`、`_motion_nominal_s`、`PlaceSessionState`、`run_auto_clear_loop`（`#L1515`） | `T0.1/T0.2`、`T2A.3` | 标记、`_trace.enabled` 门控记录器、扫描、缓存分支（不拆尾段函数） |
| 复用 | `utils/place_plan.py` / `place_surface.py` | `solve_place_observe_candidates`（`#L843`）、`analyze_place_depth_multi_yaw`、`select_best_place_plan`（`#L1282, L1345-L1346, L1450-L1452`）、`compute_slot_xy`、`PlaceClosedLoopConfig`、`soft_mask`（`place_surface.py#L728`） | `T2A.2` | 仅 `T2A.2` 加 `scan` 字段与解析 |
| 复用 | `utils/grasp_flow.py` | `_wait_arm_still`（`#L108`）、`_trace_mark`（`#L411`）、`_move_ready_g` | 只读调用 | **零改动** |
| 复用 | `utils/grasp_traj_exec.py`（03） | `_pregrasp_ptp`（`#L678`）、`_blended_lift_to_pose`（`#L953`） | 只读调用 | **零改动** |
| 复用 | `utils/grasp_cfg.py`（03） | `_scale_limit`（`#L176`） | 只读调用 | **零改动** |
| 复用 | `utils/scene_3d_calib.py`（03） | `DepthTemporalDenoiser`（`#L116-L132` `np.sort + np.take_along_axis`） | 对拍基准 | 仅作离线单测对拍 |
| 复用 | `utils/vlm_flow.py`（03） | `run_single_grasp_round`（`#L1399-L1400` 急停恢复、`#L1852` `A` 键清桌） | `T2A.4` | 加扫描闸门 + 急停失效 |
| 复用 | `cpp_core/` | `IkPlannerCore`（`solve_ik_checked`、`planPhaseSyncPtp`、`planBlendedLiftReturn`） | `0` C++ | **零改动**，sha256 断言 |
| 新增 | `utils/place_scan.py` | `PlaceScanConfig`、`PlaceScanCache`、`fuse_depth_frames`（`float32`）、`scan_cache_stale_reason`、`resolve_scan_zones` | `T2A.1` | 批次一新增，无纯 SAT |
| 新增 | `scripts/analysis/place_session_report.py` | 汇总 / `--mark` / `--scan-stats` / `--selftest` | `T0.3/T2A.6` | 同步修 `scripts/README.md` 与 `test_scripts_layout.py` |
| 新增 | `tests/test_place_scan.py`、`tests/test_place_session_report.py` | — | `T0.4/T2A.1/T2A.7` | — |

---

## 四、风险与回滚

| 风险 | 影响 | 缓解 |
|---|---|---|
| **R1 标定顺序/残差**（P6） | 若 `13:36` 物理校零与手眼顺序颠倒，偏差仍在 | P1.0 先请操作者确认顺序，仅差 `P` 键重示教；`two_view_overlap` 已 `PASS 4.3 mm` |
| **R2 急停恢复后缓存陈旧** | `estop_recover` 成功后置 `need_ready=False` 跳过清缓存 | `T2A.4` 规定任何 `estop_triggered=True` 路径直接 `invalidate_scan_caches`；且默认 `rescan_every_n=1` |
| **R3 扫描位 IK / 高度受限** | `tilt=0°` 全部不可达 | 默认 `tilt_deg=45.0`（合法 `[40, 80]`），实测 `80/80` 可行，记录 `used_extended_grid` |
| **R4 并发工作区混改** | 误提交或破坏 `20261130-03` 在途拆分 | 工作区策略 B：批次一（Phase 0 + `T2A.1`）与批次二（`T2A.2~T2A.8`）物理隔离 |
| **R5 假驱动/测试污染真实日志** | `default.yaml` 的 `motion_trace.enabled=true` 触发测试落盘 | `T0.2` 严格改用 `grasp_driver._trace.enabled` 门控 + `T0.4` 专项门禁测试 |
| **R6 时序中值耗时 `~32 ms`** | 每轮在静止期内多 `~32 ms` | 实测 `np.sort + np.take_along_axis` `min/median = 26.0/31.7 ms`，远优于预期且不占 500 Hz 环 |

**回滚**：去掉 `--place-scan`（或 `scan.mode: "holding"`）即与现行逐位一致；去掉 `--log`（`grasp_driver._trace.enabled=False`）即停写 `Log/place`；`git add` 一律显式路径，严禁 `git add -A`、严禁带入 `03` 在途文件、`mobileclip2_b.ts`、`Log/`、`config/calibration/`。

**后续（不在本单）**：`2B`（`z_rel_max_m` 放宽与倾斜回退杆长补偿、末段 `15~20 mm` 限速下探、`wait_gripper_open` 轴向退刀、放后空爪验证——复用 `_scan_zone`，先只记录）；`2C`（把 `audit_trajectory_corridor` 接成否决器，默认关）；多物体跳扫（基于高度网格印章替掉纯 2D SAT）；支线 B（[20261201-02](file:///mnt/rebot/rebotRS/docs/taskbooks/20261201-02_task_live_3d_world_map_and_rt_ab.md)）；默认值转正评审。
