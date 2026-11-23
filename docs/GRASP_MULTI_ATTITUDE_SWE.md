# 普通 G 模式（steepest）多姿态 / 多解抓取 — SWE 任务书

**仓库**：`/mnt/rebot/rebotRS`　**对象**：`reference/reBot-DevArm-Grasp/`，`approach_mode: steepest`（`scripts/main.py` 的 G 流程）
**前置**：`AGENTS.md`（复用优先 / §4 安全底线）、`docs/J1可达范围.md`、`docs/IK多候选-实机流程.md`、`docs/GRASP_FAR_ACCURACY_SWE.md`

## 1. 现象

抓法几乎只有一种；偏远物体人工看“换个姿态其实能抓到”，但管线直接报“目标过远 / 无可达姿态”。

## 2. 根因（读代码得出；本机 `Log/` 已清空，没有失败日志，下面的“未证实”项必须靠 T0 离线实验确认）

`utils/base_frame_grasp.py::_solve_steepest`（824–923）是唯一的姿态搜索，自由度只有 1 维：

| # | 现状 | 位置 | 影响 |
|---|---|---|---|
| R1 | 姿态族 = **倾角 0–40°（步长 5°）× 开口轴 {short, long(≤7.5 cm)} × 倾斜方位 {outward, inward}**；开口轴被强制水平（`_tilted_rotation`，772–783，指尖等高） | `base_frame_grasp.py:772,824` | 没有开口轴航向偏移、没有 jaw 正反、没有受限横滚；块一旦朝向不利就无解 |
| R2 | IK 是**单种子**：`make_controller_ik_check` 只用 `q_seed`（当前实测关节）求解一次，再要求所有关节离限位 ≥10° | `base_frame_grasp.py:789–821` | 同一位姿的其它 IK 分支从不尝试；`ArmPlanner.ik_all`（多种子+去重）只在 `--IK` 里用 |
| R3 | 可行性只检查 **pregrasp → 中点 → grasp 三个点**，pregrasp 固定回退 8 cm（`pregrasp_offset_m`） | `_solve_steepest` | 远处常是“grasp 能到、pregrasp 到不了”被整体判死，没有像 `--IK` 那样缩短 pregrasp（`ik_plan.py::plan_candidate`） |
| R4 | **入口硬闸**：`max_reach_m: 0.60` 在 IK 之前按**检测中心点 xy 距离**直接丢掉候选；camera_ray 回退只到 0.45 | `base_frame_grasp.py:386–427`；`main.py:579–613` | 超过 0.60 的物体根本不进 IK；该值是“操作员安全上限，不是测出来的物理极限”（`default.yaml` 注释） |
| R5 | `steepest_max_tilt_deg: 40` 是配置上限；离线表：0.45→10°、0.55→20°、0.60→25–30°、0.65→35–40°、0.66→40°、0.70→≈50° | `default.yaml` 注释 | 0.66 m 以外只剩“放宽倾角”这一条路 |
| R6 | 选第一个可行解即停（最小倾角），无排序、无打分、无失败重试换姿态 | `_solve_steepest` 返回即用 | 即使有多个可行解，也不会选更稳的；失败后只能 `continue` 等人移动物体 |
| R7 | 诊断信息只有 `info["search"]=[{tilt,axis,dir,ok}]` | `_solve_steepest` | 不知道每个格子死在 pregrasp / grasp / 中点 / 限位余量的哪一步 |

**未证实、需实验定量（不要先假设有效）**：
- 本机关节限位 J2/J3∈[0,π]、J4/J5∈±89.95°（`docs/J1可达范围.md`），腕部翻转分支大概率不在限位内 → **只加 IK 种子可能收益很小**，真正有收益的多半是 R1（姿态族）与 R3（pregrasp 缩短）。T0 的目的就是量化各维度各自能解锁多少格子。
- 远处无解到底死在哪一步（R7）。

## 3. 目标 / 非目标

**目标**：在**不改变已能抓的目标的行为**的前提下，让原先“无可达姿态”的偏远/朝向不利目标，通过更丰富的姿态与解族找到**经整条路径验证的可执行**抓取。
**非目标**：不改 `--IK` 模板流程；不放宽 URDF 关节限位；不改 `max_reach_m` 默认值（只提供可选的新门槛策略，默认关）；不引入 GraspNet 新依赖。

## 4. 设计：分层回退（保证向后兼容）

在 `_solve_steepest` 之外新增 `utils/attitude_search.py`（名称可调），**Tier 0 = 现有 `_solve_steepest` 原样调用**，只有 Tier 0 失败才进入后续层，因此原来能抓的目标产出逐位一致。

| Tier | 新增自由度（逐层打开，均受配置开关控制，默认关） |
|---|---|
| T0 | 现行 steepest（不变） |
| T1 | **pregrasp 缩短**：偏移从 8 cm 逐 0.5 cm 缩到 `pregrasp_min_m`（建议 3 cm，沿用 `plan_candidate` 的递减循环），grasp 点不变 |
| T2 | **开口轴航向偏移** δ∈[−δmax, +δmax]（步长 5°，δmax 默认 20°）；只接受 `w·cosδ + L·sin|δ| ≤ steepest_max_open_m`（w=短边，L=长边）的 δ，复用 jaw 张开余量判据；**jaw 正反（tool_y ±）**各试一次（J6 差 π，用 `ArmPlanner.wrap_j6`） |
| T3 | **多 IK 分支**：对 pregrasp/grasp 用 `ArmPlanner.ik_all`（调用方种子 + mid-range/mirror-j1/bias-j23，去重 2°），分支间用 `plan_candidate` 同款 `forced_q_g` 固定 |
| T4 | **受限横滚**（最后手段，默认关）：允许 `|tool_y.z| ≤ sin(roll_max)`（建议 ≤8°），两指尖高度差 ≈ 开口×sin(roll)；`z_floor` 必须按**较低那根指尖**计算（现 `floor_z` 只按 tool_x 分量算） |
| T5 | **可选新门槛**：`reach_gate: ik`（默认 `legacy`=现行 0.60 硬闸）。`ik` 模式下只拦 FK 包络之外的目标，距离是否可抓由 T0–T4 + 路径验证决定。FK 可达包络必须**离线用 `compute_fk` 采样得到并写进代码/配置注释**，不要手填 |

每个候选通过后**必须过整条路径验证**，而不是只过三个点：
`ArmPlanner.cart_segment`（pregrasp→grasp）+ `ArmPlanner.verify`（步长/速度/加速度/限位余量 `path_margin_deg`/`body_clearance_m`/指尖离桌）+ `plan_lift`（抓后抬升或后退）。参数沿用 `MotionLimits` 现有硬限值，**不另编数字**。

排序：同一目标多个可行候选时按 `ik_plan.score_terms/score_total`（w_dmax、w_dsum、w_path、w_margin、w_singular，权重沿用 `ScorePolicy`）+ **层级优先**（Tier 低者必胜）+ 倾角小者优先。失败重试沿用 `grasp_retry` 的 `variant_key` 惩罚思路（可后做）。

## 5. 任务拆解

**T0 离线归因实验（先做，决定后面做什么）**
- 扩展 `scripts/reach_tilt_sweep.py`（已有 reach×azimuth×tilt 网格，`--seed ready|reobserve`）：对每个格子，记录当前 steepest 失败时**死在哪一步**（pregrasp / grasp / midpoint / margin），并逐 Tier 打开后统计**新增解锁格子数**与各格所需的最低 Tier。
- 网格：reach 0.45–0.75（含 0.62/0.64/0.66）× azimuth {−60,−25,0,25,60} × 块朝向 {切向, 径向, 斜 15°/30°/45°} × 倾角上限 {40,50,60}。
- 输出一张表 + 一句结论：哪个维度收益最大、IK 多分支是否真的带来新解。**若某 Tier 收益≈0，从实现范围里删掉。**

**T1–T4 实现** 按 §4 逐 Tier 实现，每 Tier 独立开关：`grasp_pipeline.grasp.multi_attitude.{enabled, tiers:[1,2,3,4], pregrasp_min_m, heading_max_deg, roll_max_deg, reach_gate}`，默认 `enabled: false`。
- 抽出/复用：`ArmPlanner`（`arm_planner.py`：`ik` 123、`ik_all` 182、`cart_segment` 484、`verify` 590）、`ik_plan.py` 的 `plan_lift` 194 / `score_terms` 104 / `ScorePolicy` 38。**改，不要复制**；如需让 `ArmPlanner` 脱离 `--IK` 上下文使用，在原类上扩展构造入口。
- `build_base_frame_grasp` 的 steepest 分支（1017–1056）在 Tier 0 失败后调用新模块，返回结构与现有 `(grasp6d, pre6d, info)` 兼容；`info` 增加 `tier`、`heading_offset_deg`、`jaw_sign`、`pregrasp_offset_m`、`branch_seed`、`score`、完整 `search` 失败原因。
- `main.py:802–870` 的消息改为打印 `tier` 与失败阶段（R7）；仅 `main.py` 被改动时需在 `scripts/verify_sources.py` 的 `ALLOWED_LOCAL_MODS` 登记。

**T5 门槛策略**（可选，T0 证明有价值再做）：`reach_gate: ik`；`select_grasp_within_reach` 保持签名，新增可选参数。

**T6 文档**：`docs/` 新增“多姿态抓取实机流程”（风格同 `IK多候选-实机流程.md`：前提 / 分阶段开启顺序 / 中止条件）。

## 6. 验收（全部离线，AGENTS §3）

1. `enabled: false` 或 Tier 0 成功时，对 `tests/test_steepest_grasp.py`、`tests/test_base_frame_grasp.py` 与 `scripts/ik_steepest_offline_check.py` **输出逐位不变**（回归）。
2. 新增 `tests/test_multi_attitude_grasp.py`：合成块 + 真实 RS URDF（沿用 `_make_block_detection`），至少覆盖：
   - 一个 Tier 0 失败、Tier 1/2/3 之一成功的格子（来自 T0 结果），且产出轨迹通过 `verify`；
   - 开口余量判据：δ 过大时被拒；
   - T4 的低指尖 `z_floor`：横滚时较低指尖不穿桌；
   - 所有候选都失败时返回 `(None, None, info)` 且 `info["search"]` 含各阶段原因；
   - 任一返回姿态的 grasp/pregrasp/路径所有关节离限位 ≥ `end_margin_deg` / `path_margin_deg`。
3. `python scripts/verify_sources.py`、`python tools/check_env.py` 退出码 0。
4. T0 报告随 PR 提交（表 + 结论）。

## 7. 安全约束（硬性）

- 碰撞模型默认关、`camera_bracket` 未测量（`default.yaml` `ik_candidates.collision`）。**新姿态（横滚、大航向、近垂直反向）会增加腕部/相机支架碰桌与碰物风险，而现在没有支架模型兜底**——因此 T4 默认关，T2 的 δmax 保守，且路径验证必须包含 `body_clearance_m` 与指尖离桌检查；不要把“没报碰撞”当成“安全”。
- 不放宽关节限位；IK 结果 J1 仍受 `J1可达范围.md` 死区约束。
- 反馈丢失/超时禁止回退 0 位姿（AGENTS §4）；本任务不应触碰发送链路、`safe_exit.py`、`smooth_motion.py`。
- 不用 `--IK` 的任何运动代码路径替换普通 G 的运动执行（只复用规划/校验）。

## 8. 实机验证顺序（操作员，SWE 交付后）

有独立机械支撑、手在急停：1) `--stop`（到抓取位不闭爪）逐个 Tier 打开，核对 `tracking` 误差；2) 近处先验 T1（只缩 pregrasp）；3) 再开 T2/T3；4) T4 最后且仅在碰撞模型/支架尺寸有数据后；5) 每开一档记录 `Log/stop/*/info.json` 的 `tier` 与跟踪误差，出现 verify 报警或 `re-plan differs` 即停。

## 9. 交付说明必须列出

复用了什么（文件/函数/常量/行号）、改了什么、Tier 开关默认值、T0 结论、未覆盖的风险（支架未建模）。

## 10. 开放问题（SWE 开工前向操作员确认）

- 你最常失败的目标大概在 reach 多少 m、块朝向如何（切向/径向/斜）？T0 会按这个加密网格。
- 能否接受抓取时两指尖有 ≤8° 横滚（T4）？不能则直接删掉 T4。
- 是否需要把失败姿态自动重试（换 variant）纳入本次范围？默认放第二期。
