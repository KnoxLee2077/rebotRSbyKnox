# 任务书 20261207-02（Rev.1）：VLA/ACT 可观测闭环、时间锚定时序修复、干净空间与六阶段首胜路径

> **核心结论先行**：本单合并升级 [20261207-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261207-01_task_vla_rt_comm_and_clean_workspace.md) 并完整吸收 Fable 两轮架构评审（含 6 项必改、8 项建议与 5 处细节修正）。**底层 `cpp_core/{include,src}`、`rust_core` 与 `config/default.yaml` 零字节改动**，策略只输出 7D 绝对关节目标，运动学只作 Stage 0 单次交接 IK、安全盾 FK 检查与离线误差换算，不进入学习回路；**“去黑盒化”优先落地后台异步逐块日志（含原字节发送 JPEG 与哈希）、ACT FP32 确定性离线重放、留出集物理误差（对比静止基线的 `step1/8/16` 末端 mm + 闭爪帧差）与 10 项整拍耗时分解**；同时落地同尺 `round` 时间锚定时序（超限拒批不静默截断）、`hold` 模式时序验证 mock、两轮轮转 4 方向恢复计划表与原生 `ext4` 热工作区，支持分批并行推进采集与代码开发。

---

## 0. 前置信息、架构裁决与硬红线

| 字段 | 值 |
|---|---|
| 任务书编号 | `20261207-02`（**Rev.1**，合并升级 `20261207-01`） |
| 日期 | `2026-12-07` |
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 远端 Git 仓库 | `https://github.com/KnoxLee2077/rebotRSbyKnox.git`（实查 `origin/main` `7fcd162` **不是**当前分支祖先，仅推送 `origin/feat/cpp-rt-core`，严禁强推改写 `origin/main`） |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| Git 基线 Commit | `9cfbf2f`（`T1` 固化提交后记录新的 `BASE_SHA` 作为本单冻结边界基线） |
| 主控强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁安装 `torch` / `lerobot`） |
| VLA 隔离 Python 解释器 | `/home/knox/miniforge3/envs/rebot-vla/bin/python`（`torch 2.11.0+cu130`、`lerobot 0.6.2`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与架构规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |

### 0.1 架构与语言边界裁决（`0` 行 C++ / `0` 行 Rust / 运动学只作检查器）

| 底层组件 | 实读核验位置与本机实测事实 | 架构裁决 |
|---|---|---|
| **C++ `RtLoopCore` 与 `RtStreamFacade`** | [rt_loop_core.cpp#L28-L33](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L28-L33)（`CLOCK_MONOTONIC`）；[rt_loop_core.cpp#L440-L560](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L440-L560)（无锁热切）；[rt_loop_core.cpp#L862-L921](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L862-L921)（`lookup_q_meas`）；[rt_backend.py#L112-L131](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L112-L131)（`stream.swap_stats()`） | 🟢 **零字节改动直接复用** |
| **C++ `IkPlannerCore` + `smooth_traj_core`** | [ik_planner_core.hpp#L1-L25](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L1-L25)、[smooth_traj_core.hpp#L1-L177](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L1-L177) | 🟢 **零字节改动直接复用**：仅作 Stage 0 单次交接 IK/PTP、Stage 2 抬升回位与安全盾检查 |
| **Rust `rust_core`** | [ARCHITECTURE.md#L101-L113](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L101-L113) 开关全关 | ⚪ **全面冻结** |
| **`lerobot 0.6.2` ACT 精度与参数解析** | [modeling_act.py](file:///home/knox/miniforge3/envs/rebot-vla/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py) `ACT.forward` L73-L79（eval 隐变量全零）；本机 `draccus.parse(ACTConfig, ...)` 实测 `--pretrained_backbone_weights=null` 精确解析为 `None`（而 `=None` 会被解成字符串）；[smolvla_server.py#L367](file:///mnt/rebot/rebotRS/tools/smolvla_server.py#L367) 当前对所有策略强套 `bfloat16` | 🟢 **ACT 走 FP32 确定性前向**（仅 `smolvla` 走 `bfloat16`）；`--act-scratch-backbone` 仅限冒烟，正式训练必须预下载 ResNet18 权重 |
| **腕部相机驱动曝光核验** | [orbbec_gemini2.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py) 零 `OBProperty/exposure/white_balance` 调用 | 🟡 **不改驱动**：采评全程固定桌面灯光，保持 `border_stale_mode: "warn_only"` |
| **既有夹爪几何归属与单测假时钟** | [ik_geometry.py#L343](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_geometry.py#L343)（L1，定义 `FingerGeom`）；[test_smolvla_foundation.py#L508,L550](file:///mnt/rebot/rebotRS/tests/test_smolvla_foundation.py#L508)（假时钟每次调 `perf_fn` 前进 `0.04 s` 且 stub 仅返回 8 步） | 🟢 `extract_required_gripper_geom` 落 L1 `ik_geometry.py`；分段计时独立用 `time.perf_counter()` 不额外消耗注入的 `perf_fn` |

- **L0~L5 分层与注册核查**：
  - 修改既有模块：`utils/ik_geometry.py`（L1）、`utils/smolvla_client.py`（L3）、`utils/smolvla_hybrid_flow.py`（L4）、`scripts/analysis/{generate_placement_plan,export_lerobot_dataset}.py`（L5）、`tools/{teleop_collect,smolvla_live,smolvla_server,train_smolvla,colab_smolvla_kit}.py`（L5）、`tools/colab_train_smolvla.ipynb`、`cpp_core/README.md`；
  - 新增文件：`tools/init_vla_workspace.py`（L5）、`tools/eval_vla_offline.py`（L5，`rebot` 零 `torch/lerobot` 依赖）、`docs/VLA_WORKSPACE.md`、`tests/test_vla_rt_comm_and_workspace.py`（L5）；
  - **`0` 新增 `utils/*.py`，`0` 新增 `scripts/{calib,analysis,checks}/*.py`（不碰 [test_scripts_layout.py#L151-L153](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L151-L153) 计数门禁），`FROZEN_EXCEPTIONS` 保持 2 项零新增，`scripts/verify_sources.py` 白名单上游文件零改动**。

### 0.2 热冷双层干净空间与 NTFS 防护策略

| 区域 | 路径与文件系统 | 容量 / 风险实测 | 职责与操作顺序 |
|---|---|---|---|
| **热工作区** | `/home/knox/vla_workspace/`（原生 **`ext4`**） | `/` 总 `118 GB` / 可用 `39 GB`（统一可用空间硬下限 **`>= 8.0 GB`**） | 存放 `episodes_hot/`、`lerobot_v3/{train,val_in_dist,val_holdout}/`、`checkpoints/`、`eval_logs/`、`plans/` |
| **冷归档与大缓存区** | `/mnt/rebot/vla_archive/{bundles,legacy_logs}/`、`/mnt/rebot/vla_cache/{hf,torch}/`（`ntfs3`） | `/mnt/rebot` 总 `401 GB` / 可用 `187 GB`；`Log/handeye` 曾报 MFT `EINVAL` | 仅放顺序写 `.tar` 与只读缓存；**`Log` 归档必须排在 Windows `chkdsk` 修复磁盘之后执行，且遇任何读错立即中止不删原目录** |
| **代码真源区** | `/mnt/rebot/rebotRS` ↔ `origin/feat/cpp-rt-core` | `DevArm/Log/` 已被 `.gitignore` 忽略，**提交推送与 `Log` 归档完全解耦** | `T1` 可直接先清理孤儿 worktree 并分主题提交推 `origin/feat/cpp-rt-core` |

### 0.3 采集前冻结的数据与行为契约（第一批采集后不得漂移）

| 契约项 | 第一批锁定值 | 源码依据与说明 |
|---|---|---|
| 交接高度 | `handoff_height_m = 0.12 m` | [default.yaml#L1213](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1213)，采集与推理共用 `plan_standard_handoff_pose` |
| 夹爪朝向 | 默认**开口切向朝向（两指跨在径向线两侧）**，木块阶段不接 YOLO `open_xy` | [base_frame_grasp.py#L1520-L1521](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1520-L1521) `open_vec = [-sin(az), cos(az), 0]`；笔任务阶段再两端同步接 `open_xy` |
| 示教与在线限速 | 第一批 `teleop.vel_scale = 0.35`，`smolvla_live --vel-scale 0.35` | [default.yaml#L1178](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1178)；安全盾 `vel_scale` 仅是上界保护 |
| 动作与观测空间 | 单腕部 `320x240 center` + 7D `abs_joint` + `16-8-4`（`30 Hz`） | [smolvla_client.py#L28](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py#L28)；`delta_joint` 在线未接线，第一批锁死 `abs_joint` |
| 两轮轮转采集计划 | 7 训练格×(9 `train` + 1 `val_in_dist`) + G5/G9×5 `val_holdout` = 80 条；10 条恢复样本左/右/前/后四方向轮换 | **第一轮（45 条）**：7 训练格各先采前 5 条（含每格 1 条 `val_in_dist` 与半数恢复）+ 采完 G5/G9 全部 10 条；**第二轮（35 条）**：7 训练格补齐剩余 5 条。半量 vs 全量格子覆盖完全一致 |

### 0.4 严禁触碰清单、明确不做项与物理护栏

- **⛔ 严禁触碰**：`cpp_core/{include,src}/**`、`rust_core/**`、`scripts/main.py`、`config/default.yaml`（零改动，阶段 0 实测的 `empty_grasp_margin_rad` 通过 `smolvla_live.py --empty-grasp-margin-rad` 内存覆写注入）、`drivers/camera/orbbec_gemini2.py`、`drivers/robot/grasp_driver.py`、`utils/estop.py`、`utils/safe_exit.py`、`tests/test_gripper_safety.py`、`tests/test_layering.py::FROZEN_EXCEPTIONS`、兄弟 worktree `/mnt/rebot/rebotRS-20261130-05`、`papers/vla_pick_insert/`。
- **⛔ 本单明确不做（待训练格 `n ≥ 20` 达 `≥ 80%` 后另立单）**：不改 Stage 0/Stage 2 提速、不做离线时间压缩/飞行交权/残差 ACT/首版混训传统自动数据、不改 `hold_streak >= 2`、不做块间分歧主动拦停（本单仅只读落盘统计分布）、不给任务书写无依据的提速秒数硬线。
- **⛔ 物理安全与 Fail-Closed 底线**：整段 `H=8` 轨迹必过 `SmolVlaSafetyShield`（含 `fingertip_floor_drop_m` + `palm_housing_floor_drop_m`、相机高度/倾角、走廊、C++ `check_points_batch` 与自碰）；缺夹爪几何键、热区空间 `< 8.0 GB`、`can0` 未 UP、缺急停或契约不匹配一律上电前 `exit 2` fail-closed；运行时故障走 `EStop(recovery_mode="hold_only")`，绝不半空松爪。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 阻塞推理后硬睡 `133.3 ms` 撞尾 + `step_idx += 4` 与真实时间脱钩导致慢放/错格；延迟超限时若静默截断会下发过期动作 | [smolvla_hybrid_flow.py#L967-L1052](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L967-L1052)；[rt_loop_core.cpp#L502-L503](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L502-L503) | `T2` |
| **P2** | 🔴 缺逐块日志、原字节发送 JPEG 存档（被盾拒拍不存帧、二次压缩图不一致）与 10 项耗时分解；缺留出集物理误差与相对静止基线的链路检查 | [smolvla_hybrid_flow.py#L1012-L1020](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L1012-L1020)；[colab_smolvla_kit.py#L137](file:///mnt/rebot/rebotRS/tools/colab_smolvla_kit.py#L137) | `T2`、`T6` |
| **P3** | 🔴 现有 mock 策略会每步 `+0.0015 rad` 漂移并合爪，无法用于阶段 4A 真机原地时序验收；ACT 推理被强套 `bfloat16` | [smolvla_server.py#L160-L172,L367](file:///mnt/rebot/rebotRS/tools/smolvla_server.py#L160-L172) | `T5` |
| **P4** | 🔴 `plan_80.json` 10 条恢复样本全写“偏左 2 cm”，按格顺序排列导致前 40 条仅覆盖 G1~G4 且无 G5/G9 与格内 `val_in_dist` | 实读 [plan_80.json](file:///mnt/rebot/datasets/teleop_plans/plan_80.json)、[generate_placement_plan.py#L52-L87](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/generate_placement_plan.py#L52-L87)、[export_lerobot_dataset.py#L84](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L84) | `T4` |
| **P5** | 🔴 两真机入口缺夹爪键静默回退 `0.005`；`empty_grasp_margin_rad` 无 CLI 内存覆写入口 | [smolvla_live.py#L437](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L437)、[teleop_collect.py#L278](file:///mnt/rebot/rebotRS/tools/teleop_collect.py#L278)、[smolvla_client.py#L182](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py#L182) | `T3` |
| **P6** | 🔴 `ntfs3` 存在 MFT `EINVAL` 损坏记录；本地待固化提交未推 `origin/feat/cpp-rt-core`；`origin/main` 与当前分支无共同祖先 | [verify_sources.py#L301](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L301)；`git merge-base` 实测 `NOT_ANCESTOR` | `T1` |
| **P7** | 🔴 `train_smolvla.py` 硬锁 `smolvla`、未设 `chunk_size=16`、黑名单放行 `--split all` 泄漏；Colab 依赖拉空分支 | [train_smolvla.py#L50,L184-L204](file:///mnt/rebot/rebotRS/tools/train_smolvla.py#L50)、[colab_smolvla_kit.py#L79-L122](file:///mnt/rebot/rebotRS/tools/colab_smolvla_kit.py#L79-L122) | `T5` |
| **P8** | 🟡 [cpp_core/README.md#L11-L18](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md#L11-L18) 开关表过时漂移，缺少工作区操作领航 | 实查 README 仍写 `python`/`false` 而 `default.yaml` 已为 `cpp`/`true` | `T7` |

```text
修复后时序（同一把 round 尺子 + 超限硬拒批 + 异步原字节 JPEG 落盘）：
  t_exp 拍帧 ──[推理 T_inf]──► t_swap = perf + lead
                             ──► grid_idx = round((t_swap - t_grid0) * 30), s_obs = round((t_exp - t_grid0) * 30)
                             ──► k_shift = max(0, grid_idx - s_obs)
                             ──► 若 avail_cap > 0 且 k_shift > min(4, avail_cap) → 整块拒批 + 计数（绝不静默截断）
                             ──► 否则 add_chunk(grid_idx, actions[k_shift:]) → 过盾 → schedule_swap
                             ──► 后台队列异步写 JSONL + 原字节发送 JPEG（含拒批拍）→ 补睡 max(0, 133.3ms - work_ms)
```

---

## 二、分项实施规范（`T1 ~ T8`）

### `T1`：Git 固化推送 + 热冷双层干净空间工具 `tools/init_vla_workspace.py`（`~100 行`）

- **Git 清理与推送规范**（与 `Log` 归档完全解耦）：
  1. 执行 `git worktree prune` 清除 `/tmp/rebot-baseline` 孤儿登记（**严禁触碰 `/mnt/rebot/rebotRS-20261130-05`**）；
  2. 大文件/敏感目录预检（确认暂存区无 `> 50 MB` 文件、无 `.pt/.safetensors/.ts`、无 `papers/*/manuscript/`、无 `Log/`），按逻辑分主题提交工作区既有改动（Fin-Ray 硬件对齐+主臂标定+数字孪生、`papers/vla_pick_insert/` P0~P2）并推送 `origin/feat/cpp-rt-core`；**记录该提交为本单冻结基线 `BASE_SHA`**；
  3. **不强推 `origin/main`**（实查 `7fcd162` 非祖先；如需切换默认分支由用户在 GitHub 网页操作）。
- **新增文件**：`tools/init_vla_workspace.py`（L5，纯 stdlib）
  - 初始化热区 `/home/knox/vla_workspace/{episodes_hot,lerobot_v3/train,lerobot_v3/val_in_dist,lerobot_v3/val_holdout,checkpoints,eval_logs,plans}` 与冷区 `/mnt/rebot/vla_archive/{bundles,legacy_logs}`、`/mnt/rebot/vla_cache/{hf,torch}`；
  - 校验热区挂载点为 `ext4`（测试可传 `--allow-non-ext4`）且可用空间 **`>= 8.0 GB`**（与 `T3` 统一），不满足则 fail-closed 退出非 `0`；
  - 仅在显式传入 `--archive-legacy-devarm-log` 时执行打包（文案明确提醒须先在 Windows 下对 `/mnt/rebot` 跑完 `chkdsk`）：打包过程中**遇任何文件读取 `OSError`（如坏块 `Log/handeye`）立即中止、删除临时 `.tar.tmp`、绝不删除原目录**；验包通过后才清理旧目录；支持 `--selftest`。

### `T2`：同尺时间锚定时序修复 + 后台异步逐块日志（含原字节发送 JPEG）与 10 项耗时分解（`~210 行`）

> **独立提交要求**：`T2` 单独一个 commit 落地，方便真机阶段 4A 出现任何时序异常时一键回退。

- **改动文件**：[smolvla_client.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py#L222-L381)（L3）、[smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L674-L1075)（L4）
- **具体修改**：
  1. **HTTP 长连接开关（默认关）+ 原字节 JPEG 透传（`smolvla_client.py`）**：
     - `SmolVlaClient.__init__(self, cfg, *, opener=None, use_keepalive: bool = False)`：**默认关闭**（待阶段 4A/B 实测 `infer_client_ms - infer_server_ms` 差值后再决定是否开）；显式 `use_keepalive=True` 且未传自定义 `opener` 时，复用带锁 `http.client.HTTPConnection`（`TCP_NODELAY=1`、`Connection: keep-alive`，服务端断连自动重连重试 `1` 次）；新增 `close()`；
     - `predict_chunk(..., return_wire_meta: bool = False)`：开启时在返回 dict 附带实际发出的预处理质量 88 JPEG 原字节 `wire_wrist_jpeg_bytes` 与 `wire_wrist_jpeg_sha256`（不二次压缩）；新增 `predict_chunk_raw_jpeg(wrist_jpeg_bytes, state, ...)` 供 `T6` 精确重放直发原字节；
  2. **同尺 `round` 延迟偏移检查 + 块间分歧只读辅助（`smolvla_client.py`）**：
     - 新增 `compute_grid_aligned_shift(t_exp_mono: float, t_swap_mono: float, t_grid0_mono: float, *, control_hz: float, chunk_len: int, horizon_steps: int, prev_grid_idx: Optional[int] = None, max_shift_steps: int = 4, strict_shift_cap: Optional[bool] = None) -> dict[str, Any]`：
       - `grid_idx = int(round((t_swap_mono - t_grid0_mono) * control_hz))`；若 `prev_grid_idx is not None and grid_idx <= prev_grid_idx` 则**唯一保底规则** `grid_idx = prev_grid_idx + 1`（消除两条矛盾回退）；
       - 同一把尺子 `s_obs = int(round((t_exp_mono - t_grid0_mono) * control_hz))`，`raw_shift = max(0, grid_idx - s_obs)`；
       - `avail_cap = max(0, int(chunk_len) - int(horizon_steps))`；
       - 当 `avail_cap > 0`（正式 `chunk_size=16, horizon_steps=8`）或 `strict_shift_cap is True` 时：`shift_cap = min(int(max_shift_steps), avail_cap)`；若 `raw_shift > shift_cap`，返回 `{"ok": False, "reason": "latency_shift_exceeded", "grid_idx": grid_idx, "s_obs": s_obs, "k_shift": raw_shift, "shift_cap": shift_cap}`（**超限即整块拒批，绝不静默截断**）；否则返回 `{"ok": True, "k_shift": raw_shift, ...}`；
       - 当 `avail_cap == 0` 且 `strict_shift_cap is not True`（仅兼容既有 8 步 stub 单测，如 [test_smolvla_foundation.py#L515](file:///mnt/rebot/rebotRS/tests/test_smolvla_foundation.py#L515)）时：返回 `{"ok": True, "k_shift": 0, "k_shift_raw": raw_shift, "shift_cap": 0, "compat_no_slack": True}`；
     - 在 `TemporalActionEnsembler` 新增只读辅助 `horizon_divergence_rad(start_step_idx: int, horizon_steps: int) -> Optional[float]`（仅记录，不拦截）；
  3. **Deadline 恒周期 + 独立分段计时 + 后台异步逐块日志（`smolvla_hybrid_flow.py`）**：
     - 在 `smolvla_hybrid_flow.py` 内部实现轻量 `_AsyncChunkLogger`（有界 `queue.Queue` + 后台 daemon 线程写 JSONL 与 `<stem>_frames/ep<E>_cyc<C>.jpg`，`close(timeout_s=3.0)` 刷盘，写盘异常吞并计错绝不拖慢或崩控制环）；
     - `SmolVlaLiveOrchestrator.__init__` 新增向后兼容参数：`enable_latency_shift: bool = True`、`chunk_log_path: Optional[str | Path] = None`、`max_shift_steps: int = 4`；
     - **保护既有测试假时钟时间线**：控制环内**仅保留原有锚点调用 `self.perf_fn()`**（循环始、计算 `t_swap`、循环末计算补睡），**10 项细分耗时 `timing_ms` 全部使用 `time.perf_counter()` 独立采样**，不额外消耗测试注入的假时钟；
     - 10 项精确 `timing_ms` 字段：`frame_ms`、`infer_client_ms`、`infer_server_ms`、`traj_ms`、`shield_ms`、`swap_ms`、`log_enqueue_ms`、`cycle_work_ms`、`sleep_ms`、`cycle_total_ms`；
     - **无论安全盾通过或拒批（含 `latency_shift_exceeded` 拒批）**，每拍均向 `_AsyncChunkLogger` 入队写入：原字节发送 JPEG 文件名 + `wrist_jpeg_sha256`、`t_exp_mono`、`t_swap_mono`、`grid_idx`、`s_obs`、`k_shift`、`q_meas`、`grip_pos`、`raw_actions`、`exec_horizon`、`ensemble_divergence_max_rad`、`shield_accepted`、`shield_reason`、`shield_details`、`swap_gen`、`timing_ms`；
     - 回合报告汇总 `cycle_dt_ms_p50`、`k_shift_p50`、`latency_shift_rejects`、`timing_p50_ms`、`divergence_rad_p95`、`chunk_log_path` 及 `stream.swap_stats()`（`swap_applied` / `swap_missed`）。

### `T3`：L1 夹爪几何 Fail-Closed、`--empty-grasp-margin-rad` 与 `--workspace-dir` 接入（`~75 行`）

- **改动文件**：[ik_geometry.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_geometry.py#L343-L360)（L1）、[teleop_collect.py](file:///mnt/rebot/rebotRS/tools/teleop_collect.py#L275-L335)、[smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L434-L580)
- **具体修改**：
  1. 在 L1 `utils/ik_geometry.py` 紧挨 `FingerGeom` 新增 `extract_required_gripper_geom(cfg: Mapping[str, Any]) -> dict[str, float]`：强制校验 `grasp_pipeline.grasp.fingertip_beyond_tcp_m`、`finger_half_span_m`、`ik_candidates.finger_len_m` 及 `attitude_select.finger_half_thickness_m`（或 `ik_candidates.finger_half_thickness_m`）；彻底删除两入口 `0.005 / 0.04 / 0.042 / 0.008` 静默回退，缺键或非法值一律上电前 `StartupGateError`（`exit 2`）；**`teleop_collect.py` 不再反向依赖 `smolvla_client.py`**；
  2. `smolvla_live.py` 新增 `--empty-grasp-margin-rad`（可选 float，范围 `[0.01, 0.8]`，内存覆写 `raw["empty_grasp_margin_rad"]`，满足阶段 0 锁定实测值而不改 `default.yaml`）、`--keepalive`（默认 `False`）与 `--chunk-log`；
  3. `teleop_collect.py` 与 `smolvla_live.py` 新增可选 `--workspace-dir`（默认 `None` 保持原路径）：校验目录存在且可用空间 **`>= 8.0 GB`**，内存覆写 `dataset_log.root_dir = <workspace-dir>/episodes_hot`、`require_mount_root = None`，`smolvla_live` 自动将默认 `--chunk-log` / `--output-json` 落盘至 `<workspace-dir>/eval_logs/`。

### `T4`：两轮轮转采集计划 + 4 方向恢复样本 + `val_in_dist` 格内留出（`~85 行`）

- **改动文件**：[generate_placement_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/generate_placement_plan.py)、[export_lerobot_dataset.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L80-L115)
- **具体修改**：
  1. `generate_placement_plan.py`：
     - 恢复样本按 `("left", "偏左 2 cm"), ("right", "偏右 2 cm"), ("front", "偏前 2 cm"), ("back", "偏后 2 cm")` 4 方向轮换，每条恢复项新增 `"recovery_offset_dir"`；
     - `generate_plan` 新增向后兼容参数 `in_dist_per_train_cell: int = 0`（CLI `--in-dist-per-train-cell`）与 `schedule_order: str = "cell_grouped"`（CLI `--schedule-order {cell_grouped,two_round}`）：
       - 默认 `in_dist_per_train_cell=0, schedule_order="cell_grouped"` 保持既有 `--selftest` L143 100% 兼容；
       - 当 `schedule_order="two_round"` 且 `in_dist_per_train_cell=1` 时：**第一轮（45 条）**每个训练格先采前 5 条（含该格 1 条 `val_in_dist` 与半数恢复）再采完 G5/G9 全部 10 条 `val_holdout`（标记 `"round": 1`）；**第二轮（35 条）**补齐 7 训练格剩余各 5 条 `train`（标记 `"round": 2`）；`episode_seq` / `plan_id` 按轮转顺序连续重编；
  2. `export_lerobot_dataset.py`：将 `discover_episodes`（L84）、`export_dataset`（L912）与 `--split`（L1364）白名单扩展为 `("all", "train", "val_in_dist", "val_holdout")`，默认保持 `"train"`。

### `T5`：服务端 `hold` Mock / ACT FP32 + 统一 `16-8-4` 训练白名单与自包含 `.tar`（`~190 行`）

- **改动文件**：[smolvla_server.py](file:///mnt/rebot/rebotRS/tools/smolvla_server.py)、[train_smolvla.py](file:///mnt/rebot/rebotRS/tools/train_smolvla.py)、[colab_smolvla_kit.py](file:///mnt/rebot/rebotRS/tools/colab_smolvla_kit.py)、[colab_train_smolvla.ipynb](file:///mnt/rebot/rebotRS/tools/colab_train_smolvla.ipynb)
- **具体修改**：
  1. `tools/smolvla_server.py`：
     - `MockSmolVlaPolicy` 与 `SmolVlaService` 与 CLI 新增 `--mock-mode {drift,hold}`（默认 `"drift"` 保旧 selftest 兼容；`"hold"` 重复当前 7D `state` `chunk_size` 行，用于阶段 4A 真机原地不动纯验时序与换段）及 `--mock-chunk-size`（默认 `8`，4A 传 `16`）；
     - L366-L371 改为仅 `self.policy_type == "smolvla" and self.device.startswith("cuda")` 启用 `torch.amp.autocast("cuda", dtype=torch.bfloat16)`；**`act` 统一走 FP32 `contextlib.nullcontext()`**；
  2. `tools/train_smolvla.py`：
     - `load_export_summary`（L50）改为**严格白名单**：`if str(summary.get("split_filter") or "") != "train": raise ValueError(...)`（同时拦截 `all`、`val_in_dist`、`val_holdout`）；
     - 扩展 `--policy-type {smolvla,act}`（默认 `"smolvla"`）、`--chunk-size`（默认 `16`）、`--torch-home`（默认 `"/mnt/rebot/vla_cache/torch"`）、`--act-scratch-backbone`（仅限冒烟，实测 `draccus` 接收 `--policy.pretrained_backbone_weights=null`），增设 `"local_act": {"batch_size": 8, "steps": 20000, "save_freq": 2000, "num_workers": 4}`；
     - `act` 支路跳过 `smolvla_base` 补丁、严禁传 `empty_cameras`/`scheduler_decay_steps`/`scheduler_warmup_steps`，透传 `TORCH_HOME`；`validate_saved_contract` 与 `finalize_train_contract` 强检 `state=[7], action=[7], chunk_size == expected_chunk_size`；
  3. `tools/colab_smolvla_kit.py`：`pack_dataset` 打入 `_rebot_tools/{train_smolvla,smolvla_server}.py` 及其 `sha256`；`verify_checkpoint` 自动识别或按 `--policy-type` 透传；
  4. 更新 `tools/colab_train_smolvla.ipynb`，优先直接调用 `/content/dataset/_rebot_tools/train_smolvla.py --chunk-size 16 --no-global`。

### `T6`：离线开环物理误差评估与原字节 JPEG 逐块重放 `tools/eval_vla_offline.py`（`~210 行`）

- **新增文件**：`tools/eval_vla_offline.py`（L5，`rebot` 环境零 `torch/lerobot` 依赖）
- **具体能力**：
  1. **开环评估 `eval-episodes`**（复用 `export_lerobot_dataset.py` 的 `discover_episodes` + `align_episode_frames`，通过 `SmolVlaClient` 走与真机一致的预处理 + HTTP 路径）：
     - 分别计算 **`step1`、`step8`、`step16`**（当 `chunk_len >= 16`）的 `joint_mae_deg` 与 FK `tcp_err_mm`（`p50 / p95 / max`）；
     - **同步计算“保持不动”基线 `hold_baseline_tcp_err_mm`**（以当前 `q_meas` 重复预测），输出 `ratio_vs_hold_step8` 与 `ratio_vs_hold_step16`；在 `--split train` 链路自检中，以相对静止基线改善比（如 `step8_tcp_p50 >= 0.5 * hold_step8_tcp_p50`）判定 `pipeline_mismatch_suspected`（取代无意义的固定 15 mm 阈值）；
     - 计算 `grip_close_frame_err`（示教首次跨越闭合阈值帧号 vs 预测跨越帧号差值的 `median / p95 / missed_close_episodes`）与 `ensemble_divergence_rad`（`p50 / p95 / max`，用于标定后续自停阈值）；
  2. **原字节 JPEG 逐块重放 `replay-chunks`**：
     - 读取 `chunk_trace.jsonl` 及逐拍落盘的原字节 `<stem>_frames/ep<E>_cyc<C>.jpg`（含被安全盾拒批的拍），先校验 `sha256` 与日志一致，再通过 `SmolVlaClient.predict_chunk_raw_jpeg` 直发服务端（零二次 JPEG 压缩失真），对比 `max_abs_diff(raw_actions_online, raw_actions_replay)` 并按 `--atol`（mock 默认 `1e-6`，真实 GPU 权重默认 `1e-3`）判通过；
  3. 支持 `--selftest`（内置 mock server + 合成 episode + 合成 FK + 拒批拍原字节重放校验）。

### `T7`：`cpp_core/README.md` 开关修正与中文领航 `docs/VLA_WORKSPACE.md`（`~95 行`）

- **改动/新增**：[cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md)、`docs/VLA_WORKSPACE.md`
  1. 修正 `cpp_core/README.md` 默认开关状态与 `default.yaml` 一致；
  2. 新增 `docs/VLA_WORKSPACE.md`：热冷分区 + Windows `chkdsk` 顺序说明、预下载 ResNet18 权重命令、两轮轮转采集计划生成命令、`16-8-4` 同尺时序与逐块日志字段字典、阶段 0~6 复制即跑命令与失败归因表。

### `T8`：纯离线守护单测 `tests/test_vla_rt_comm_and_workspace.py`（`~240 行`）

- **纯离线断言（零真机 / 零 GPU / 零外网）**：
  1. **HTTP 长连接开关**：默认 `use_keepalive=False`；显式 `use_keepalive=True` 连续 5 次 `predict_chunk` 底层 TCP `accept == 1` 且断连自动重连；外部 `opener` 兼容；
  2. **同尺 `round` 时间锚定 + 超限硬拒批 + 假时钟保护**：验证 `s_obs/grid_idx/k_shift` 同尺对齐（无半步偏置）；验证 `chunk_size=16, lag=5 步` 触发 `latency_shift_exceeded` 整块拒批（绝不静默截断）；验证单拍超时 `180 ms` 后 `sleep=0` 且 `grid_idx` 不错格；验证 `perf_fn` 调用次数不因 10 项计时膨胀；
  3. **后台异步逐块日志（含拒批拍原字节 JPEG）**：验证通过拍与拒批拍均异步落盘 JPEG + `sha256`、10 项 `timing_ms` 完备、`horizon_divergence_rad` 与 `stream.swap_stats()` 入报告；
  4. **L1 `ik_geometry.extract_required_gripper_geom` Fail-Closed + `--empty-grasp-margin-rad` + `--workspace-dir` (`8.0 GB`)**；
  5. **两轮轮转计划 + 4 方向恢复 + `val_in_dist` + 白名单拒训**：验证 `two_round` 第一轮 45 条涵盖全部 7 训练格 + 7 `val_in_dist` + 10 `val_holdout`；验证 `train_smolvla` 同时拒训 `all`、`val_in_dist`、`val_holdout`；
  6. **服务端 `hold` Mock + ACT FP32 + 自包含 `.tar`**：验证 `--mock-mode hold --mock-chunk-size 16` 逐行等于输入 `state`；验证 `act` 不走 `bfloat16` 且命令不含 `empty_cameras`；
  7. **`eval_vla_offline.py`**：验证 `rebot` 侧零 `torch/lerobot` AST 门禁、`step1/8/16` 与静止基线对比、原字节 JPEG `sha256` 校验与 `--atol` 逐块重放；
  8. **文档-YAML 防漂移**：对账 `default.yaml` 与 `ARCHITECTURE.md` §4 / `cpp_core/README.md`。

### 2.9 推荐分批执行顺序（采集不必等全部代码）

1. **`T1`（不含 `Log` 归档）**：`git worktree prune`、分主题提交并推 `origin/feat/cpp-rt-core`、锁定 `BASE_SHA`、跑 `init_vla_workspace.py` 建 `ext4` 热区；
2. **`T3` + `T4`**：夹爪 fail-closed、`--workspace-dir`、两轮轮转 4 方向计划表与 `val_in_dist` → **完成即可立即启动阶段 0 与阶段 1 采集**；
3. **`T5` + `T6`**：`hold` mock / ACT FP32 / 统一 `16-8-4` 训练 + 离线评估/重放（与现场采集并行）；
4. **`T2`（独立 commit）**：同尺时间锚定 + 异步逐块原字节 JPEG 日志（独立提交便于回退，赶在阶段 4A 前合入）；
5. **`T7` + `T8`**：文档修正与全量守护单测收尾。

---

## 三、验收门禁、六阶段实机路径与复用清单

### 3.1 离线自动化门禁（全部必过）

```bash
set -euo pipefail
PY=/home/knox/miniforge3/envs/rebot/bin/python
VLA_PY=/home/knox/miniforge3/envs/rebot-vla/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS
DEV=$ROOT/reference/reBot-DevArm-Grasp
# BASE_SHA 为 T1 固化推送既有改动后的基线提交哈希（禁止不带基线裸跑 git diff）
: "${BASE_SHA:?set BASE_SHA to the T1 consolidated baseline commit}"

# 0. C++/Rust/main.py/default.yaml 相对 BASE_SHA 零字节改动硬断言
test -z "$($GIT diff --stat "$BASE_SHA" -- \
  reference/reBot-DevArm-Grasp/cpp_core/include/ \
  reference/reBot-DevArm-Grasp/cpp_core/src/ \
  reference/reBot-DevArm-Grasp/rust_core/ \
  reference/reBot-DevArm-Grasp/scripts/main.py \
  reference/reBot-DevArm-Grasp/config/default.yaml)"

# 1. 双环境语法编译
"$PY" -m py_compile \
  "$DEV/utils/ik_geometry.py" \
  "$DEV/utils/smolvla_client.py" \
  "$DEV/utils/smolvla_hybrid_flow.py" \
  "$DEV/scripts/analysis/generate_placement_plan.py" \
  "$DEV/scripts/analysis/export_lerobot_dataset.py" \
  "$ROOT/tools/teleop_collect.py" \
  "$ROOT/tools/smolvla_live.py" \
  "$ROOT/tools/init_vla_workspace.py" \
  "$ROOT/tools/eval_vla_offline.py" \
  "$ROOT/tests/test_vla_rt_comm_and_workspace.py"
"$VLA_PY" -m py_compile \
  "$ROOT/tools/train_smolvla.py" \
  "$ROOT/tools/colab_smolvla_kit.py" \
  "$ROOT/tools/smolvla_server.py"

# 2. 分层、脚本布局与上游锁校验
(cd "$ROOT" && "$PY" -m pytest -v tests/test_layering.py tests/test_scripts_layout.py)
"$PY" "$ROOT/scripts/verify_sources.py"

# 3. 双环境 --selftest
"$PY" "$ROOT/tools/init_vla_workspace.py" --selftest
"$PY" "$ROOT/tools/eval_vla_offline.py" --selftest
"$PY" "$ROOT/tools/smolvla_live.py" --selftest
"$PY" "$ROOT/tools/teleop_collect.py" --selftest
"$PY" "$DEV/scripts/analysis/generate_placement_plan.py" --selftest
"$VLA_PY" "$ROOT/tools/train_smolvla.py" --selftest
"$VLA_PY" "$ROOT/tools/colab_smolvla_kit.py" --selftest
"$VLA_PY" "$ROOT/tools/smolvla_server.py" --selftest --mock-policy

# 4. 定向核心回归 + 全量测试
(cd "$ROOT" && "$PY" -m pytest -v \
  tests/test_vla_rt_comm_and_workspace.py \
  tests/test_smolvla_foundation.py \
  tests/test_teleop_vla_pipeline.py \
  tests/test_gripper_safety.py \
  tests/test_soft_gripper_config.py \
  tests/test_rt_loop_core.py \
  papers/vla_pick_insert/tests/test_pick_insert_paper.py)
(cd "$ROOT" && "$PY" -m pytest -q tests/)
```

### 3.2 六阶段实机过线路径（每阶段未过线不进下一步）

| 阶段 | 执行内容与核心命令 | 过线条件与现场纪律 |
|---|---|---|
| **阶段 0：底盘、硬件与交接抽查** | ① 跑 `init_vla_workspace.py` 建 `ext4` 热区；在 Windows 下对 `/mnt/rebot` 跑一次 `chkdsk`（完成后再按需跑 `--archive-legacy-devarm-log`）；② 实测 Fin-Ray 空捏与夹木块稳态 `J7`，记下实测 `empty_grasp_margin_rad`（阶段 4 经 `--empty-grasp-margin-rad` 传入）；③ 3 个不同格子测 Stage 0 `H` 键交接定位偏差并记录 3 格毫米数；④ 生成两轮轮转计划 `/home/knox/vla_workspace/plans/plan_80_two_round.json` | 桌面灯光固定（自动曝光）；**3 格交接位偏差明显小于恢复样本覆盖的 `2 cm` 偏移（建议 `< 1.0 cm`）并落盘实测值**；`empty_grasp_margin_rad` 实测值锁定 |
| **阶段 1：两轮轮转遥操作采集（2 → 10 → 第一轮 45 → 第二轮 80）** | `$PY tools/teleop_collect.py --live --workspace-dir /home/knox/vla_workspace --plan /home/knox/vla_workspace/plans/plan_80_two_round.json`；每批采完立刻跑 `export_lerobot_dataset.py --split {train,val_in_dist,val_holdout} --no-global --wrist-size 320x240 --fps 30` | **示教纪律**：直下-居中-闭爪-保持 `~0.5 s` 再按 `Y`，中途不停顿，磕碰即 `X` 丢弃，恢复样本四方向轮换；过线：`dt_grid_img_p95_ms < 16.7`、`duplicate_image_frames == 0`、抽看 5 条视频；**先采第一轮 45 条（全 7 格半量 + 7 `val_in_dist` + 10 `val_holdout`）过阶段 2~3，再采第二轮 35 条** |
| **阶段 2：预下载 ResNet18 + 本机 4060 训 ACT（多 ckpt + 半量/全量对照）** | ① 预下载 `ResNet18_Weights.IMAGENET1K_V1` 至 `TORCH_HOME=/mnt/rebot/vla_cache/torch`；② `--profile local_smoke --act-scratch-backbone` 10 步冒烟；③ 正式训练（**不用** `--act-scratch-backbone`）：`$VLA_PY tools/train_smolvla.py --policy-type act --profile local_act --chunk-size 16 --no-global ...`（每 2000 步存盘）；④ 补满 80 条后再训全量对比半量留出误差 | `train_contract.json` 校验 `[7]/[7]/chunk_size=16` 通过；**统一按阶段 3 留出集误差选 ckpt，不按训练 loss 或末 ckpt** |
| **阶段 3：上真机前四项离线把关** | ① `eval_vla_offline.py eval-episodes --split train`（相对静止基线的 `step8/16` 链路自检）；② `--split val_in_dist` + `--split val_holdout`（扫多 ckpt 算 `step1/8/16` 末端 mm、闭爪帧差与块间分歧分布）；③ `smolvla_live.py --replay-episode <示教>`（示教自身应全部过盾）；④ 汇总 `infer_ms_p50` | 训练集 `step8/16` 显著优于静止基线（否则查预处理/契约，不加数据）；格内与跨格留出误差择优锁定候选 ckpt；示教过盾 `rejected == 0` |
| **阶段 4：真机分级灰度（A → B → C → D）** | **A**：`$VLA_PY tools/smolvla_server.py --mock-policy --mock-mode hold --mock-chunk-size 16` + `$PY tools/smolvla_live.py --live --vel-scale 0.35 --empty-grasp-margin-rad <实测值> --workspace-dir /home/knox/vla_workspace --max-episodes 1`；**B~D**：换真 ACT ckpt（FP32）跑单格 5 把 → 7 格×3=21 把 → G5/G9×5=10 把 | **A（有支撑 `hold` 原地不动）**：`swap_missed == 0`、`latency_shift_rejects == 0`、10 项 `timing_ms` 与原字节 JPEG 日志齐全、无顿挫；**B**：无安全事件；**C/D**：得见过/跨格成功率并全量落盘逐块日志 |
| **阶段 5：归因闭环迭代** | 每轮只改一个变量，按失败主因分类（Stage 0 偏 / 进近偏心 / 闭早 / 闭晚 / 不闭 / 盾拒 / 滑脱）：链路错查预处理、格内差查示教一致性、离线好真机差用 `replay-chunks` 复现并补恢复样本、跨格差补格或离线对照 `delta_joint` | 单变量迭代，每轮补 10~20 条针对性样本按同款 C+D 协议复测，直至训练格 `n ≥ 20` 达 **`≥ 80%`** |
| **阶段 6：达标后演进（另立任务书）** | ① 依据阶段 4 实测整拍预算与客户端/服务端耗时差值决定是否开 Keep-Alive、Stage 0 空爪提速、目标中心圆柱包络、块间分歧自停（阈值取自阶段 3/4 分布）与轨迹虚影；② 打包 `.tar` 赴 Colab 训 SmolVLA 对照；③ Stage 2 Fin-Ray 带物滑脱摸底与提速；④ 笔任务接入 `open_xy`；⑤ 修复 `papers/vla_pick_insert/` 双交接编排器（**含同步修复 [pick_insert_orchestrator.py#L558](file:///mnt/rebot/rebotRS/papers/vla_pick_insert/runners/pick_insert_orchestrator.py#L558) 的 `step_idx += replan_steps` 问题**） | 全部基于实测数据驱动决策 |

### 3.3 交付复用清单要求

代码交付时须附复用清单表（`复用文件 | 复用函数或常量 | 原行号 | 本单改动说明`），至少涵盖：
- `cpp_core/include/rt_loop_core.hpp` & `cpp_core/src/rt_loop_core.cpp`（`mono_s` L29、`PendingDesc` L267、`lookup_q_meas` L862、`schedule_swap` L523，**零字节改动直接复用**）；
- `utils/rt_backend.py`（`RtStreamFacade.eval_state_at` L112、`schedule_swap` L117、`swap_stats` L130，**零字节改动直接复用**）；
- `utils/ik_geometry.py`（`FingerGeom` L343，就地新增 `extract_required_gripper_geom`）；
- `utils/smolvla_client.py`（`SmolVlaClient` L236、`TemporalActionEnsembler` L327，扩展默认关 Keep-Alive、原字节 JPEG 透传/直发、`compute_grid_aligned_shift` 与 `horizon_divergence_rad`）；
- `utils/smolvla_hybrid_flow.py`（`SmolVlaLiveOrchestrator.run_episode` L815，改同尺时间锚定 + 超限拒批 + 独立 10 项计时 + 后台异步逐块日志）；
- `scripts/analysis/generate_placement_plan.py`（L19）与 `scripts/analysis/export_lerobot_dataset.py`（L71/L861，扩展两轮轮转、四方向恢复与 `val_in_dist`）；
- `tools/smolvla_server.py`（L121/L366，新增 `hold` mock 与 ACT FP32）、`tools/train_smolvla.py`（L50/L160/L215/L243，白名单 `train`、`act`、`chunk_size=16`）与 `tools/colab_smolvla_kit.py`（L79/L133，自包含 `.tar`）；
- `utils/estop.py` & `utils/safe_exit.py`（零改复用）。
