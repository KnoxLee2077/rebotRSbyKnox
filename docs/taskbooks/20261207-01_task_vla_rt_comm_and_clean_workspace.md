# 任务书 20261207-01：VLA 实时通信与精准控制时序修复、热冷双层干净空间圈定及首胜训练闭环

> **核心结论先行**：实读核验全部底层代码后，**C++（`cpp_core`）与 Rust（`rust_core`）均无需重构（本单 C++/Rust 源码零字节改动）**。真正影响“VLA + 快速精准控制”的底层病灶位于 Python L3/L4 实时通信与节拍桥（阻塞推理后重复休眠导致撞尾断流、缺少推理延迟步偏移前瞻补偿、HTTP 短连接重建）；同时针对 `ntfs3` 共享盘 MFT 损坏风险与 `DevArm/Log` `3.7 GB` 膨胀，圈定**原生 `ext4` 热工作区 + `ntfs3` 顺序单 `.tar` 冷归档 + GitHub 远端固化**三区隔离架构，并打通本机 `ACT` / Colab `SmolVLA`（统一 `16-8-4` 单腕部）首胜最小闭环。

---

## 0. 前置信息、架构裁决与硬红线

| 字段 | 值 |
|---|---|
| 任务书编号 | `20261207-01` |
| 日期 | `2026-12-07` |
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 远端 Git 仓库 | `https://github.com/KnoxLee2077/rebotRSbyKnox.git`（当前 `origin/feat/cpp-rt-core` 停在 `b50dbd2`，落后本地 `14` 提交；`origin/main` 停在 `7fcd162 Initial commit`） |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| Git 基线 Commit | `9cfbf2f`（含工作区待固化提交的 Fin-Ray 柔性指、主臂 `leader_102_map.json`、数字孪生与 `papers/vla_pick_insert/` P0~P2） |
| 主控强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁安装 `torch` / `lerobot`） |
| VLA 隔离 Python 解释器 | `/home/knox/miniforge3/envs/rebot-vla/bin/python`（`torch 2.11.0+cu130`、`lerobot 0.6.2`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与架构规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |

### 0.1 底层 C++ / Rust / 通信层专项核验与架构裁决（`0` 行 C++ / `0` 行 Rust 改动）

| 底层组件 | 核验位置与关键机制 | 核验结论与本单裁决 |
|---|---|---|
| **C++ `RtLoopCore` 时钟源** | [rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L28-L33)：`mono_s()` 直接调用 `clock_gettime(CLOCK_MONOTONIC)` | 🟢 **与 Linux CPython 3.12 `time.monotonic()` / `time.perf_counter()` 完全同源**，跨语言时钟零偏移，无需改动 |
| **C++ 无锁 `500 Hz` 热切换与曝光回查** | [rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L267-L302) `PendingDesc` Seqlock + [rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L440-L560) 三次 Hermite 求值 + [rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L862-L921) `lookup_q_meas` 二分内插（`span <= 20 ms`，无外推，零 GIL） | 🟢 **工业级完备**：已支持原子换段与毫秒级曝光反查，零改动直接复用 |
| **C++ `IkPlannerCore` + `smooth_traj_core`** | [ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L1-L25)、[smooth_traj_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L1-L23) | 🟢 **完备**：`planPhaseSyncPtp`、`planBlendedLiftReturn`、`checkPointsBatch` 零改动直接复用；连 `.hpp` 注释也不改（免触发重编） |
| **Rust `rust_core`** | [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L101-L113) 开关矩阵 | ⚪ **生产全关**：全部开关默认 `false` 且不参与 VLA 实时控制环，论文首胜闭环期全面冻结 |
| **Python L3/L4 ↔ 微服通信桥** | [smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L967-L1052)、[smolvla_client.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py#L222-L381)、[smolvla_server.py](file:///mnt/rebot/rebotRS/tools/smolvla_server.py#L427-L487) | 🔴 **真正病灶所在（本单重构修复）**：① 阻塞推理后又固定 `sleep(133.3 ms)` 导致真实周期膨胀至 `~240 ms` 撞尾刹停；② `~100 ms` 推理延迟未做动作块时间轴前瞻偏移；③ 客户端短连接每拍新建 TCP 握手 |

- **L0~L5 架构分层与登记核查**：
  - 本单修改既有模块：`utils/smolvla_client.py`（L3）、`utils/smolvla_hybrid_flow.py`（L4）、`tools/{teleop_collect,smolvla_live,train_smolvla,colab_smolvla_kit}.py`（L5）；
  - 本单新增：`tools/init_vla_workspace.py`（L5 `tools/`）、`docs/VLA_WORKSPACE.md`（文档）、`tests/test_vla_rt_comm_and_workspace.py`（L5 `tests/`）；
  - **`0` 新增 `utils/*.py` 模块，`tests/test_layering.py::FROZEN_EXCEPTIONS` 保持 2 项零新增，`scripts/verify_sources.py` 白名单上游文件零改动**。

### 0.2 热冷双层干净空间与 Git 远端规划（基于本机分区实测）

| 磁盘分区 / 挂载点 | 文件系统 | 实测容量 / 可用 | 实测风险与特性 | 干净空间定位 |
|---|---|---|---|---|
| `/`（`/dev/nvme0n1p8`） | 原生 **`ext4`** | 总 `118 GB` / **可用 `39 GB`**（`miniforge3` 占 `17 GB`） | POSIX 原子 `os.replace`、低延迟随机读、`symlink` 原生生效；容量需控在 `12 GB` 警戒线内（保 `/` 剩 `> 25 GB`） | **热工作区**：`/home/knox/vla_workspace/`（当前批次碎帧、在训 LeRobot 数据集、当前 checkpoint、评测日志） |
| `/mnt/rebot`（`/dev/nvme0n1p5`） | 双系统 **`ntfs3`** | 总 `401 GB` / **可用 `187 GB`** | 与 `SteamLibrary` / `WeGame` / `` `$RECYCLE.BIN` `` 混居；[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L301) 已记载 **`2026-11-29` `Log/handeye` 发生 NTFS MFT `EINVAL` 损坏**；主仓 `DevArm/Log/` 已堆 **`3.7 GB`** | **冷归档与只读大缓存区**：`/mnt/rebot/vla_archive/{bundles,legacy_logs}/`（顺序写单个大 `.tar` 防 MFT 碎片）+ `/mnt/rebot/vla_cache/{hf,torch}/` |
| `/mnt/rebot/rebotRS` ↔ GitHub | `ntfs3` ↔ 远端 | 主仓 `5.3 GB`（`DevArm/Log` 占 `3.7 GB`，`.git` `215 MB`） | 本地领先 `origin/feat/cpp-rt-core` `14` 提交 + `25` 项未提交改动；`origin/main` 停在 `7fcd162` | **代码真源区**：清走 `3.7 GB` 历史日志后主仓瘦身至 `~1.6 GB`，全量推远端对齐分支 |

- **热工作区标准目录布局（`/home/knox/vla_workspace/`）**：
  - `episodes_hot/`：当前批次 30 Hz 遥操作帧 + 500 Hz `trace.npz`（40 条仅 `~150 MB`，完全免受 NTFS MFT 损坏）；
  - `lerobot_v3/{train,val_holdout}/`：本机 `ACT` DataLoader 高速随机读训练目录；
  - `checkpoints/`：在役 7D 权重与 `train_contract.json`（`train_smolvla.py` 符号链接底模无报错）；
  - `eval_logs/`：真机 10 把评测 JSONL 与录波结果（不再污染 Git 仓 `Log/`）。

### 0.3 严禁触碰清单、物理护栏与默认回退边界

- **⛔ 严禁触碰**：`cpp_core/**`（含 `.hpp/.cpp`，零字节改动）、`rust_core/**`、`scripts/main.py`、`drivers/camera/orbbec_gemini2.py`、`drivers/robot/grasp_driver.py`、`utils/estop.py`、`utils/safe_exit.py`、`tests/test_gripper_safety.py`、`tests/test_layering.py::FROZEN_EXCEPTIONS`、兄弟 worktree `/mnt/rebot/rebotRS-20261130-05`（保留 `c4b58ff` 待后续决策），以及 `papers/vla_pick_insert/` 双交接编排器（先拿到单木块首胜 `≥ 80%` 再改造）。
- **⛔ 默认不变与单测契约保护**：
  - `config/default.yaml` **零改动**（`smolvla_hybrid.enabled: false`、`horizon_steps: 8`、`replan_steps: 4`、`dataset_log.root_dir: "../../../datasets/grasp_episodes"` 保持不变，完整保护 [test_smolvla_foundation.py](file:///mnt/rebot/rebotRS/tests/test_smolvla_foundation.py#L87)、[test_pick_insert_paper.py](file:///mnt/rebot/rebotRS/papers/vla_pick_insert/tests/test_pick_insert_paper.py#L64) 与 [test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py#L337)）；
  - 未显式传 `--workspace-dir` 时，既有 CLI 默认落盘路径保持原样。
- **⛔ 物理安全与 Fail-Closed 底线**：
  - 整段 `H=8` 连续轨迹继续强制经过 `SmolVlaSafetyShield` 全部检查（分轴物理步幅整块拒批、`fingertip_floor_drop_m` + `palm_housing_floor_drop_m` 底板硬下界、相机高度/倾角、体素走廊、C++ `check_points_batch`、自碰）；
  - 缺失 Fin-Ray 夹爪几何配置键、热区磁盘剩余空间 `< 5 GB`、`can0` 未 UP、缺急停或训练契约不一致时，**上电前 `exit 2` fail-closed**；运行时故障或急停走 `EStop(recovery_mode="hold_only")`，绝不半空松爪。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 阻塞推理后无脑叠加 `sleep(133.3 ms)`，真实控制周期翻倍至 `~240 ms`，撞上 `266.7 ms` 轨迹末端 `V=0` 刹停 | [smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L967-L1052) 阻塞 `predict_chunk` 后仍 `sleep_fn(4 / 30.0)`；[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L502-L503) `t_query >= end` 拒接热切 | `T2` |
| **P2** | 🔴 `~100 ms` 推理耗时未做时间轴前瞻偏移，飞行中插入 `3` 步前的旧目标；客户端短连接每次重建 TCP | [smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L979-L985) 未用 `t_swap - t_exp` 切片；[smolvla_client.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py#L222-L234) 每拍新建 `urllib` 连接（而 [smolvla_server.py](file:///mnt/rebot/rebotRS/tools/smolvla_server.py#L428-L434) 已开 `HTTP/1.1 + TCP_NODELAY`） | `T2` |
| **P3** | 🔴 碎文件混在 `ntfs3`（曾报 MFT `EINVAL` 损坏，`DevArm/Log` 占 `3.7 GB`），本地领先远端 `14` 提交 + `25` 项未推、`origin/main` 为空 | `df -hT` 实测 `ext4 39G` vs `ntfs3 187G`；[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L301)；`git branch -vv -a` | `T1` |
| **P4** | 🔴 两真机入口缺夹爪键时静默回退 `0.005`（旧硬爪），比 Fin-Ray `0.029` 少算 `24 mm` 防撞余量 | [smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L437)、[teleop_collect.py](file:///mnt/rebot/rebotRS/tools/teleop_collect.py#L278) 仍为 `0.005`，[teleop_sim_web.py](file:///mnt/rebot/rebotRS/tools/teleop_sim_web.py#L192) 为 `0.029` | `T3` |
| **P5** | 🔴 训练脚本硬锁 `smolvla` 且未设 `chunk_size=16`（缓存默认 `50`、`ACT` 默认 `100`，`ACTConfig` 无 `empty_cameras` 且未缓存 `resnet18`），Colab 依赖 `git clone` 空分支 | [train_smolvla.py](file:///mnt/rebot/rebotRS/tools/train_smolvla.py#L184-L204)、[colab_smolvla_kit.py](file:///mnt/rebot/rebotRS/tools/colab_smolvla_kit.py#L79-L122)、[colab_train_smolvla.ipynb](file:///mnt/rebot/rebotRS/tools/colab_train_smolvla.ipynb#L66) | `T4` |
| **P6** | 🟡 [cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md#L11-L18) 开关表过时漂移，缺少文档-YAML 对账单测与 VLA 干净空间中文总领航 | 实查 README 仍写 `python`/`false` 而 `default.yaml` 已为 `cpp`/`true` | `T5` |

```text
修复前（周期 ~240 ms，逼近 266.7 ms 末端 V=0 刹停，且回退执行 100 ms 前旧目标）：
  t=0 拍帧 ──[0..100ms 推理]──► 塞入未偏移 actions[0..7] ──► 硬睡 133.3ms ──► t=238ms 下一拍（几乎撞尾刹停）

修复后（恒周期 133.3 ms + 前瞻偏移 k_shift ≈ 3 步 + Keep-Alive 长连接）：
  t=0 拍帧 ──[0..95ms Keep-Alive推理]──► lag=t_swap-t_exp 算出 k_shift=3 ──► 取 actions[3..10] 无缝 schedule_swap
                                                                         └── 仅补睡 38ms ──► t=133.3ms 下一拍（全程处于高速平滑段）
```

---

## 二、分项实施规范（`T1 ~ T6`）

### `T1`：Git 远端固化同步 + 热冷双层干净空间工具 `tools/init_vla_workspace.py`（`~95 行`）

- **Git 清理与推送操作规范**（严格遵守仓库安全边界）：
  1. 执行 `git worktree prune` 清除 `/tmp/rebot-baseline` 孤儿登记（**严禁触碰 `/mnt/rebot/rebotRS-20261130-05`**）；
  2. 执行大文件与敏感目录预检（确认待提交区无 `> 50 MB` 文件、无 `.ts/.pt/.safetensors`、无 `papers/*/manuscript/`、无 `Log/`），按逻辑拆组提交当前工作区（Fin-Ray 硬件对齐与主臂标定/数字孪生、`papers/vla_pick_insert/` P0~P2 框架、本单新增改动）；
  3. 推送到 `origin/feat/cpp-rt-core`，并将远端 `main` 同步快进/推进至稳定基线（解决 `origin/main` 停留在 `7fcd162` 导致外部脚本拉库踩空的问题）。
- **新增文件**：`tools/init_vla_workspace.py`（L5，纯 stdlib）
  - 默认初始化热区 `/home/knox/vla_workspace/{episodes_hot,lerobot_v3/train,lerobot_v3/val_holdout,checkpoints,eval_logs}` 与冷区 `/mnt/rebot/vla_archive/{bundles,legacy_logs}`、`/mnt/rebot/vla_cache/{hf,torch}`；
  - 校验热区挂载点文件系统为 `ext4`（若显式测试路径可传 `--allow-non-ext4` 用于 `/tmp` 单测）且剩余可用空间 `>= 8.0 GB`，不满足则 fail-closed 返回非 `0`；
  - 统计并报告 `reference/reBot-DevArm-Grasp/Log/` 占用体积；仅当显式传入 `--archive-legacy-devarm-log` 时将其原子打包为 `/mnt/rebot/vla_archive/legacy_logs/devarm_log_<YYYYMMDD>.tar` 并验包成功后再清空旧目录；支持 `--selftest`。

### `T2`：VLA ↔ C++ 实时环节拍对齐、推理延迟前瞻补偿与 HTTP 长连接（`~135 行`）

- **改动文件**：[smolvla_client.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py#L222-L381)（L3）、[smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L674-L1055)（L4）
- **具体修改**：
  1. **长连接 Keep-Alive + `TCP_NODELAY`（`smolvla_client.py`）**：
     - `SmolVlaClient.__init__(self, cfg, *, opener=None, use_keepalive: bool = True)`：若外部传入自定义 `opener` 则维持原 `_json_request(opener, ...)` 路径（100% 兼容既有单测桩）；默认未传入 `opener` 且 `use_keepalive=True` 时，使用带线程锁复用的 `http.client.HTTPConnection(host, port, timeout=cfg.timeout_s)`，建连后对 `sock` 设置 `TCP_NODELAY=1` 与 `Connection: keep-alive`；若服务端断开（`RemoteDisconnected` / `BrokenPipeError` / `CannotSendRequest`），关闭旧连接并透明重连重试 `1` 次；新增 `close()` 方法；
  2. **Deadline-paced 恒周期节拍（`smolvla_hybrid_flow.py`）**：
     - 在 `SmolVlaLiveOrchestrator.run_episode` Stage-1 循环起始记录 `t_cycle_start = float(self.perf_fn())`；
     - 将固定 `self.sleep_fn(replan_period)` 改为 `self.sleep_fn(max(0.0, replan_period - (float(self.perf_fn()) - t_cycle_start)))`；
     - 回合报告中记录 `cycle_dt_ms_p50`、`latency_shift_steps_p50` 及 `rt_core.swap_stats()`（`swap_applied` / `swap_missed`）；
  3. **推理延迟动作前瞻偏移（`compute_latency_action_shift`）**：
     - 在 `smolvla_client.py` 新增纯函数 `compute_latency_action_shift(t_exp_mono: float, t_swap_mono: float, *, control_hz: float, chunk_len: int, horizon_steps: int, max_shift_steps: int = 4) -> int`：
       - `lag_s = max(0.0, float(t_swap_mono) - float(t_exp_mono))`；
       - `raw_shift = max(0, int(math.floor(lag_s * float(control_hz) + 1e-9)))`；
       - `avail_cap = max(0, int(chunk_len) - int(horizon_steps))`（`chunk_size=16, horizon_steps=8` 时可安全偏移 `0..4` 步；既有单测桩 `chunk_len=8, horizon_steps=8` 时 `avail_cap=0`，自动无损退化为 `0`，零破坏既有单测）；
       - 返回 `min(raw_shift, int(max_shift_steps), avail_cap)`；
     - `SmolVlaLiveOrchestrator.__init__` 新增向后兼容参数 `enable_latency_shift: bool = True`，在 `run_episode` 中先确定 `t_swap = float(self.perf_fn()) + self.swap_lead_s`，计算 `k_shift` 后将 `actions[k_shift:]` 送入 `ensembler.add_chunk(step_idx, actions[k_shift:])`，再取 `horizon = ensembler.query_horizon(step_idx, self.scfg.horizon_steps)` 拼接 `eval_state_at(t_swap)` 送入 `schedule_swap`。

### `T3`：真机入口夹爪几何 Fail-Closed 与 `--workspace-dir` 热区接入（`~55 行`）

- **改动文件**：[smolvla_client.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py)（新增通用提取函数，不增 `utils/` 文件）、[teleop_collect.py](file:///mnt/rebot/rebotRS/tools/teleop_collect.py#L275-L335)、[smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L434-L495)
- **具体修改**：
  1. 在 `smolvla_client.py` 新增 `extract_required_gripper_geom(cfg: Mapping[str, Any]) -> dict[str, float]`：
     - 强制读取 `grasp_pipeline.grasp.fingertip_beyond_tcp_m`、`finger_half_span_m`、`ik_candidates.finger_len_m` 及 `attitude_select.finger_half_thickness_m`（或 `ik_candidates.finger_half_thickness_m`）；
     - **彻底移除 `0.005` / `0.04` / `0.042` / `0.008` 静默回退**：缺失、非数值、`bool` 或越界直接抛 `ValueError`，并在两个真机入口转换为 `StartupGateError`（`exit 2`）；
  2. `teleop_collect.py` 与 `smolvla_live.py` 新增可选 `--workspace-dir`（默认 `None` 保持原行为）；显式传入如 `/home/knox/vla_workspace` 时，校验目录存在且可用空间 `>= 5 GB`，并将 `dataset_log.root_dir` 内存覆写至 `<workspace-dir>/episodes_hot`、`smolvla_live` 默认 `--output-json` 落盘到 `<workspace-dir>/eval_logs/`。

### `T4`：`ACT`（本机 4060）+ `SmolVLA`（Colab）统一 `16-8-4` 单腕部训练与自包含 `.tar`（`~160 行`）

- **改动文件**：[train_smolvla.py](file:///mnt/rebot/rebotRS/tools/train_smolvla.py)、[colab_smolvla_kit.py](file:///mnt/rebot/rebotRS/tools/colab_smolvla_kit.py)、[colab_train_smolvla.ipynb](file:///mnt/rebot/rebotRS/tools/colab_train_smolvla.ipynb)
- **具体修改**：
  1. `tools/train_smolvla.py` 扩展支持 `--policy-type {smolvla,act}`（默认 `"smolvla"`）、`--chunk-size`（默认 `16`，正整数校验）、`--torch-home`（默认 `"/mnt/rebot/vla_cache/torch"`）、`--act-scratch-backbone`，并在 `PROFILES` 增设 `"local_act": {"batch_size": 8, "steps": 20000, "save_freq": 2000, "num_workers": 4}`；
     - `smolvla` 支路：`prepare_patched_pretrained` 同时写入 `chunk_size` 与 `n_action_steps`，命令追加 `--policy.chunk_size=<chunk_size> --policy.n_action_steps=<chunk_size>`；
     - `act` 支路：跳过 `smolvla_base` 补丁，生成 `--policy.type=act --policy.chunk_size=<chunk_size> --policy.n_action_steps=<chunk_size> --policy.device=cuda --policy.push_to_hub=false`（**严格不传 `empty_cameras` / `scheduler_decay_steps` / `scheduler_warmup_steps`**，匹配实测 `lerobot 0.6.2` `ACTConfig`）；
     - `validate_saved_contract` 与 `finalize_train_contract` 强检保存模型 `config.json` 中 `state=[7], action=[7], chunk_size == expected_chunk_size`，并写入 `"policy_type"`、`"chunk_size"`、`"stream_horizon_steps": 8`、`"replan_steps": 4`；
  2. `tools/colab_smolvla_kit.py` `pack_dataset` 将本机 `tools/train_smolvla.py` 与 `tools/smolvla_server.py` 一并打入 `.tar` 内 `_rebot_tools/` 并在 `colab_bundle_manifest.json` 写明 `sha256`；`verify_checkpoint` 自动或按 `--policy-type` 透传启动 `smolvla_server.py`；
  3. 更新 `tools/colab_train_smolvla.ipynb`，优先直接调用解压后的 `/content/dataset/_rebot_tools/train_smolvla.py --chunk-size 16 --no-global`。

### `T5`：`cpp_core/README.md` 开关修正、文档-配置对账单测与 `docs/VLA_WORKSPACE.md`（`~95 行`）

- **改动/新增**：[cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md)、`docs/VLA_WORKSPACE.md`
  1. 修正 `cpp_core/README.md` 顶部说明与模块表的默认开关状态，与 `default.yaml`（`planner_backend: "cpp"`、`direct_outbound_phase_sync: true`、`direct_return_blended_arc: true`）保持一致；
  2. 新增一页精简中文总领航 `docs/VLA_WORKSPACE.md`，写清：① VLA+快速控制现役文件速查表；② `16 / 8 / 4 + k_shift` 时序契约；③ `/home/knox/vla_workspace`（`ext4`）↔ `/mnt/rebot/vla_archive`（`ntfs3` `.tar`）目录边界；④ 40 条单木块首胜全流程复制即跑命令单。

### `T6`：纯离线守护单测 `tests/test_vla_rt_comm_and_workspace.py`（`~180 行`）

- **覆盖断言**（纯离线，零真机/零 GPU/零外网）：
  1. **HTTP Keep-Alive**：连续 5 次 `predict_chunk` 断言底层 TCP `accept == 1`；主动断开后自动重连恢复；自定义 `opener` 兼容不变；
  2. **恒周期节拍 + `k_shift`**：`predict_chunk` 模拟耗时 `95 ms` 时，断言 `sleep_fn` 仅休眠 `~38.3 ms`；验证 `compute_latency_action_shift(0.0, 0.105, control_hz=30, chunk_len=16, horizon_steps=8) == 3` 及 `chunk_len=8` 时安全退化为 `0`；
  3. **夹爪几何 Fail-Closed**：缺失或非法 `fingertip_beyond_tcp_m` 时，`teleop_collect` 与 `smolvla_live` 拒启并抛 `ValueError/StartupGateError`（绝不退回 `0.005`）；
  4. **`ACT` + `SmolVLA` `chunk_size=16` 与自包含 `.tar`**：验证 `act` 命令无 `empty_cameras` / `scheduler_decay_steps`；验证 `.tar` 包含 `_rebot_tools/{train_smolvla,smolvla_server}.py`；
  5. **文档-YAML 防漂移**：对比 `default.yaml` 实际值与 `ARCHITECTURE.md` §4 / `cpp_core/README.md` 默认状态。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（全部必过）

```bash
set -euo pipefail
PY=/home/knox/miniforge3/envs/rebot/bin/python
VLA_PY=/home/knox/miniforge3/envs/rebot-vla/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS
DEV=$ROOT/reference/reBot-DevArm-Grasp

# 0. C++/Rust 零字节改动硬断言
test -z "$($GIT diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/include/ reference/reBot-DevArm-Grasp/cpp_core/src/ reference/reBot-DevArm-Grasp/rust_core/)"

# 1. 双环境语法编译
"$PY" -m py_compile \
  "$DEV/utils/smolvla_client.py" \
  "$DEV/utils/smolvla_hybrid_flow.py" \
  "$ROOT/tools/teleop_collect.py" \
  "$ROOT/tools/smolvla_live.py" \
  "$ROOT/tools/init_vla_workspace.py" \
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
"$PY" "$ROOT/tools/smolvla_live.py" --selftest
"$PY" "$ROOT/tools/teleop_collect.py" --selftest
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

### 3.2 分阶段实机首胜灰度路线（`Stage A → B → C`，不碰论文双交接层）

| 阶段 | 现场前提与命令 | 核心验收判据 |
|---|---|---|
| **Stage A（空间初始化 + Fin-Ray `J7` 5 分钟标定）** | 跑 `init_vla_workspace.py`（建 `/home/knox/vla_workspace` 热区）→ 实测 Fin-Ray 空捏、夹木块、夹笔 `J7` 位置并更新 `empty_grasp_margin_rad` → 跑 2 条 `--workspace-dir /home/knox/vla_workspace` 录帧冒烟 | 热区落盘于 `ext4`；2 条回放 `dt_grid_img_p95_ms < 16.7 ms` |
| **Stage B（40 条单木块采集 + 本机 4060 直训 `ACT` + 真机 10 把首测）** | `teleop_collect.py --live --workspace-dir /home/knox/vla_workspace`（不加 `--global-cam`）采 35~40 条 → `export_lerobot_dataset.py --no-global --wrist-size 320x240 --fps 30` → 本机 `$VLA_PY tools/train_smolvla.py --policy-type act --profile local_act --chunk-size 16 --no-global` → `smolvla_server.py --policy-type act` + `smolvla_live.py --live --vel-scale 0.35` 跑 10 把 | `swap_missed == 0`、`cycle_dt_ms_p50 ≈ 133 ms`、无撞尾顿挫；本机 `ACT` 跑通并拿到首个真实抓取成功率 |
| **Stage C（`.tar` 冷备归档 + Colab 训 `SmolVLA` + 真机 10 把对照）** | `colab_smolvla_kit.py pack-dataset` 输出至 `/mnt/rebot/vla_archive/bundles/` → Colab L4 训 `SmolVLA (chunk_size=16)` → 回传热区后真机 10 把实测 | 拿到 `SmolVLA` 真实成功率；达 **`≥ 80%`** 后再另立任务书修复 `papers/vla_pick_insert/` 双交接层 |

### 3.3 交付复用清单要求

交付时须附复用清单表（`复用文件 | 复用函数或常量 | 原行号 | 本单改动说明`），至少涵盖：
- `cpp_core/include/rt_loop_core.hpp` & `cpp_core/src/rt_loop_core.cpp`（`mono_s` L29、`PendingDesc` L267、`lookup_q_meas` L862、`schedule_swap` L523，**零字节改动直接复用**）；
- `utils/smolvla_client.py`（`SmolVlaClient` L236、`TemporalActionEnsembler` L327，扩展长连接、延迟前瞻函数与夹爪几何 fail-closed 提取）；
- `utils/smolvla_hybrid_flow.py`（`SmolVlaLiveOrchestrator.run_episode` L815，改恒周期 deadline 节拍与 `k_shift` 对齐）；
- `tools/train_smolvla.py` & `tools/colab_smolvla_kit.py`（扩展 `act`、`chunk_size=16` 与 `.tar` 自包含打包）；
- `utils/estop.py` & `utils/safe_exit.py`（零改复用）。
