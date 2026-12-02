# 任务书 `20261201-02`：支线 B——新标定基线、500 Hz RT 抖动 A/B 体检与 Rust 活体 3D 世界地图（`--scene-3d` 只读验收）

> 状态：`🟡 已定稿待执行`（2026-12-01 14:05）
> 关联主线：[20261201-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261201-01_task_place_phase0_1_2a_scan_cache.md)（放置主线 Phase 0/1/2A，文件零冲突并行）、[20261130-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-01_task_place_path_shadow_audit_and_tristate_voxel.md)（三态体素走廊审计）、[20261130-03](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md)（在途：Rust 0.2.0 与 `scene_3d` 拆层）
> **不在本单**：不将活体 3D 地图接入任何带电运动控制闭环或在线碰撞否决（2C 留待本单 Stage C 验收及 `ARCHITECTURE.md` §3b 准入评审后另立）；不做 GPU CUDA 建图；不改放置逻辑 `place_flow.py`。

**目标**：分两步把「活体 3D 世界地图（支线 B）」做实、做稳：
- **Part 1（摸底体检，零改控制律）**：暴露 C++ 500 Hz 实时环 `SCHED_FIFO` 真实生效状态，提供开/关建图分段 RT 抖动 A/B 审计工具，在物理校零+重标手眼后建立新的 `continuous_obs` 动态散布与延迟基线，并接入默认关闭的 `extra_latency_ms` 标定延迟常数；
- **Part 2（活体 3D 世界地图核心，严格只读、默认关闭）**：先写纯 Python L3 对拍真源 `utils/live_world_map.py`，再在既有 `rebot_rust_core` 扩展原生 `PersistentWorldMapCore`（`Log-Odds` 投票消融 + 表面不雕刻带护薄壁 + 速度两档权重 + 视锥外记忆保持 + Dirty 惰性 3D EDT），零破坏 `S3D1/M3D1` 协议接入 `--scene-3d --scene-3d-live-map` 实时 WebGL2 肉眼验收。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 仓库与环境信息

| 项 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 基线状态 | `HEAD 15ce958` + 在途 `20261130-03` 拆层（`scene_3d_ref.py` / `scene_3d_calib.py` / `web_assets/scene_3d/` / `rebot_rust_core/0.2.0`） |
| 强制 Python | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁裸 `python3`） |
| 强制 Git | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 并发与资产保护 | 开工前先整目录备份未跟踪的 `config/calibration/`（含 `12-01 13:24` 重标 `hand_eye.npz`）；**建议先将已通过门禁的 `20261130-03` 显式路径 commit 固化**后再执行本单（或在独立 `worktree` 执行）；与 `20261201-01` 核心业务文件零重叠，共享文件（`main.py` / `live_ui.py` / `default.yaml` / `ARCHITECTURE.md` / `verify_sources.py` / `test_layering.py` / `test_scripts_layout.py`）一律按符号名定位，禁止按行号盲改 |
| 协作规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |

### 0.2 架构与语言边界裁决（严格对照 `ARCHITECTURE.md` §3 / §3b）

| 模块 / 能力 | 实测与架构依据 | 语言与分层裁决 |
|---|---|---|
| **GPU CUDA 裁决** | 本机 CPU 为 `AMD Ryzen AI 9 HX 370`（12 核 24 线程），仅开 4 个 Rust 线程处理 `37.5~48 万` 体素（`8 mm`, `<2 MB` 常驻 L3 缓存）实测 **`7.18~9.0 ms`**；GPU 为 `RTX 4060 Laptop`（`8,188 MiB` 显存，双路 YOLO + Qwen3-VL 4B 同开已占 `4,967 MiB`） | **0 CUDA / 不上 GPU 建图**。GPU 100% 留给 YOLO / VLM / 浏览器 WebGL2；Rust 占用 CPU 24 线程中的 4 线程（`py.detach()` 零 GIL）物理隔离 |
| **C++ `RtLoopCore` 诊断（`T1`）** | [rt_loop_core.cpp#L1298](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1298) 写 `(void)sched_setscheduler(0, SCHED_FIFO, &sp)` 静默吞错 | **最小只读诊断增量（`~18 行`）**：仅在启动线程处记录 `rt_sched_result_ / rt_sched_errno_` 原子变量并经 `bindings_rt.cpp` 暴露 `rt_sched_status()`；**绝不修改 500 Hz `tick()` 内任何控制律或 CAN 路径** |
| **活体 3D 世界地图（`T4 / T5`）** | 48 万体素全网 NumPy 参考实测 **`~56 ms`**（满足 `≥10 ms` 实测热点门禁），Rust 4 线程 `~7.2~9.0 ms`（`6~8×` 加速），且可 100% 复用 [tristate_voxel.rs](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/tristate_voxel.rs#L16-L445) 既有 `edt_3d` / `extract_k_t` / `pool()` / `obb_single_counts` | **双轨严格对拍**：先写纯 Python L3 真源 `utils/live_world_map.py::PyPersistentWorldMap`，再在 L1 `tristate_voxel.rs` 新增 `#[pyclass] PersistentWorldMapCore`（`rebot_rust_core/0.3.0`, `ABI=1`）；离线逐体素精确一致对拍；**本单严格只读可视化，不接任何运动控制闭环** |
| **L0~L5 分层与登记三件套** | 严禁新增 `tests/test_layering.py::FROZEN_EXCEPTIONS` | 新增 L3 `utils/live_world_map.py` 登记 `ARCHITECTURE.md` + `test_layering.py::LAYER_MODULES[3]`；新增 L5 `scripts/analysis/rt_mapping_ab_audit.py` 登记 `scripts/README.md` + `test_scripts_layout.py::ANALYSIS`；白名单上游文件 `drivers/robot/grasp_driver.py`、`scripts/main.py`、`config/default.yaml` 在 `scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 补齐 `20261201-02` 注释 |

### 0.3 严禁触碰清单与默认回退边界

- **严禁触碰（零字节改动）**：
  - 全部抓取与放置控制执行链：`utils/{grasp_flow,place_flow,place_plan,place_surface,side_session,base_frame_grasp,attitude_candidates,visual_servo,safe_exit,estop,teach_lock,gripper_contact}.py`；
  - 上游锁定真源与硬件标定文件：`reference/reBotArm_control_py/**`、`config/calibration/**`、`config/rebotarm_rs.yaml`、`config/rs_lift_path.json`、`tests/test_gripper_safety.py`；
  - 500 Hz 电机控制律：`rt_loop_core.cpp` 中 `tick()` / `tick_normal()` / `monitor_tick()` / `axis_friction()` / `inertia_extra()` 与 `smooth_traj_core.*`、`ik_planner_core.*`；
  - 已证伪禁区（[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §0/§4）：不改 `side_observe_azimuth_blend: 0`、不重加 `tau_i / fs_assist_nm`、不改 `estop.rust_guard.enabled: false`、不改 `S3D1` 与 `M3D1` 二进制头结构。
- **默认关闭与逐位不变边界**：
  - `config/default.yaml` 中 `scene_3d.persistent_map.enabled: false`、`continuous_obs.extra_latency_ms: 0.0`（或无配置时代码默认 `0.0`）；未显式开启 `--scene-3d-live-map` 时，`Scene3DWorker` 与 `OnlineTargetFuser` 行为与现行逐位一致；
  - 活体 3D 地图**仅在未拉平原始 `T_cam2base_raw` 坐标系内积分**（严禁把展示层桌面拉平 `T_corr` 混进世界地图），仅在导出 WebGL2 显示缓冲时叠加 `T_level` 对齐画面；
  - 非法参数或冲突 CLI（如 `--scene-3d-live-map` 缺 `--scene-3d`、与 `--no-estop`/`estop.enabled:false` 同用、或叠加 `--scene-3d-rust` 但 wheel 缺失 `PersistentWorldMapCore`）一律在上电前 `exit 2` / `ValueError` fail-closed；
  - 活体地图渲染或单帧积分异常一律 `try/except` 降级写 `warnings_list` 并保底返回安全空帧，**绝不抛异常崩溃主进程、绝不阻塞 500 Hz 控制线程**。

---

## 一、现状痛点与量化依据

| 编号 | 严重度 | 现状 / 痛点 | 源码定位与本机实测量化依据 | 对应任务 |
|---|---|---|---|---|
| **B1** | 🔴 致命盲区 | **500 Hz 实时环 `SCHED_FIFO` 静默吞错，无法确认开启建图是否真“0 干扰”** | [rt_loop_core.cpp#L1296-L1299](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1296-L1299) 写 `(void)sched_setscheduler(0, SCHED_FIFO, &sp)`；本机 `11-28~11-30` 共 `28` 份录波统计：`dt p99.9` 中位 **`4.4 ms`**，Top-8 最大停顿 **`122.8~827.2 ms`**（实核全在 `exit_ready / exit_lift / idle` 段，但缺自动化分段 A/B 对比工具） | **T1, T2** |
| **B2** | 🟡 定标缺失 | **飞行中 `QMeasRing` 对齐残留 `~28 ms` 延迟，且旧散布基线是旧零点下录的** | `continuous_obs_report.py` 统计 14 份 `Log/obs`：到达时刻散布 **`9.1 mm`** → SDK 时间戳 **`8.8 mm`** → 加最优额外延迟 `~28 ms` 后 **`7.8 mm`**；且 `>30 cm` 每轴 `4.1~13.7 mm` vs `12~20 cm` `0.1~2.6 mm`；`12-01 13:24` 刚重标手眼后尚无新基线，[continuous_obs.py#L266-L326](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L266-L326) 亦未支持注入校准后的 `extra_latency_ms` | **T2, T3** |
| **B3** | 🔴 架构断层 | **现有 `scene_3d` 与 Rust `tristate_voxel.rs` 均为单帧“金鱼记忆”，转头即清零** | [tristate_voxel.rs#L72-L73](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/tristate_voxel.rs#L72-L73) 每次调用 `vec![TRISTATE_UNKNOWN_UNSEEN; total]` 清零重建；[scene_3d.py#L764](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L764) 每帧重写单帧 `vox`，镜头转向托盘时正前桌面障碍瞬间消失 | **T4, T5, T6** |
| **B4** | 🔴 物理陷阱 | **跨视角硬覆盖会雕穿薄托盘壁，高速甩臂糊帧会污染清晰地图** | 12-01 `132649` 双视角体检前景错位 `5.5 mm`，而体素为 `8 mm`、托盘壁厚仅 `~5 mm`：若新视角硬覆盖前方体素，偏移 `6 mm` 即直接把薄壁雕成 `FREE`；同时奥比 `TemporalFilter` 在高速甩头时有明显拖尾，必须按关节速度分级权重 | **T4, T5** |
| **B5** | 🟢 算力实测 | **CPU 4 线程 Rust 性能余量充足，无需上 GPU 抢 YOLO 显存** | 本机 Ryzen AI 9 HX 370（24 线程）实测 `848×480` 建 37.5~48 万体素：NumPy **`~56 ms`**，Rust 4 线程仅 **`7.18~9.0 ms`**（`+edt_3d` `10.5~16.7 ms`），8 线程无收益；10 Hz 刷新仅占 4 核 `<10%` 预算 | **T5, T6** |

```text
[表面不雕刻保护带 + 速度两档权重原理]

  相机 ═══(自由空域: dz < -no_carve_band)═══▶ [保护带: -16mm..+4mm] ══▶ 命中表面 ══▶ (背面 SHADOW: 不覆盖已知格)
                扣分 -l_free (拿走自动消)         │  命中层 ±4mm: 加分 +l_occ
                                                └─ 表面前 -16..-4mm: 绝不扣分! (保住 5mm 薄托盘壁 & 木块棱角)

  速度门控:  ||qd|| <= 0.04 rad/s (静止 Ready)  ──▶ 权重 1.00 (实时呼吸消融 0.2~0.4s，精修边缘)
             0.04 < ||qd|| <= 0.80 rad/s (滑行) ──▶ 权重 0.35 (免费补盲 + 粗略障碍发现，不覆写静止高置信表面)
             ||qd|| > 0.80 rad/s (高速甩头)     ──▶ 跳过写图   (防曝光与时间滤波拖尾污染)
```

---

## 二、分项实施规范（`T1..T8`）

### Part 1：摸底体检与硬件时序定标（`T1..T3`）

#### `T1`（`~35 行`，C++ L1 + L2）：`RtLoopCore` 暴露 `SCHED_FIFO` 真实返回值与 `errno`
- **目标文件**：
  - [cpp_core/include/rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L551-L555)、[L632-L635](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L632-L635)
  - [cpp_core/src/rt_loop_core.cpp#L1293-L1300](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1293-L1300)
  - [cpp_core/src/bindings_rt.cpp#L495-L500](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L495-L500)
  - [drivers/robot/grasp_driver.py#L1314-L1323](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1314-L1323)
- **具体改动**：
  1. `RtLoopCore` 新增 4 个原子诊断成员：`rt_sched_attempted_{false}`、`rt_sched_applied_{false}`、`rt_sched_errno_{0}`、`rt_sched_policy_{0}` 与只读访问器 `rt_sched_status()`；
  2. `run_loop()` 中将 `(void)sched_setscheduler(0, SCHED_FIFO, &sp)` 改为记录真实返回值与 `errno`：当 `cfg_.rt_priority > 0` 时设 `attempted=true`，`errno=0; int rc = sched_setscheduler(0, SCHED_FIFO, &sp);`，若 `rc == 0` 置 `applied=true, errno=0`，否则置 `applied=false, errno=errno`；同时用 `sched_getscheduler(0)` 记录实际 `policy`；
  3. `bindings_rt.cpp` 为 `RtLoopCore` 绑定 `.def("rt_sched_status", ...)` 返回 `dict(requested_prio, attempted, applied, errno, policy)`；
  4. `grasp_driver.py::_start_rt_loop()` 启动 `_rt_host` 后等待最多 `50 ms`（轮询 `rt.is_running()`，不阻塞异常）并打印一次 `[RT] SCHED_FIFO requested=<p> applied=<bool> errno=<e> policy=<pol>`，并写入 `self._smooth_stats["rt_sched"]` 与一条 `rt_sched_status` trace 标记（若录波已开启）。**绝不因 `EPERM` 中断启动，保持既有回退语义**。

#### `T2`（`~130 行`，L5 分析脚本）：新增 `scripts/analysis/rt_mapping_ab_audit.py`
- **目标文件**：新增 L5 `reference/reBot-DevArm-Grasp/scripts/analysis/rt_mapping_ab_audit.py`（只读、零硬件调用），同步登记 [scripts/README.md#L40](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L40) 与 [tests/test_scripts_layout.py#L30-L37](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37) `ANALYSIS` 集合。
- **三个子命令**：
  1. `--rt-ab --off <npz...> --on <npz...> [--json out.json]`：
     - 复用 `utils.motion_trace.load_trace`，基于 `marks` 自动将每份录波切分为 **`motion`（运动控制段，排除 `idle / exit_* / before_first_mark / rest_settle`）** 与 **`idle_exit`（空闲与退出段）** 两组；
     - 分别统计 `dt_ms`（`p50 / p99 / p99.9 / max`）、`cb_ms`（`p99 / max`）、`>4 ms / >6 ms / >10 ms` 抖动拍数与占比、以及 `marks` 中记录的 `rt_sched_status`；
     - 输出 A/B 差值表与门禁判定（运动段 `Δp99 <= 0.5 ms`、`Δp99.9 <= 1.0 ms`、`motion max_dt <= 10.0 ms` 为 `PASS`，否则 `WARN / FAIL`）。
  2. `--obs-baseline <obs_json...> [--trace-dir Log/trace] [--json out.json]`：
     - 批量调用 [continuous_obs_report.py#L254](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/continuous_obs_report.py#L254) 的 `evaluate_alignment`，聚合输出全批中位 `delta_t*`（推荐 `extra_latency_ms`）、到达/SDK/补偿后 `max_std_mm`、分距离段（`>30 / 20-30 / 12-20 cm`）散布，以及自动推荐的支线 B 安全膨胀下界 `recommended_inflation_m = max(0.010, ceil_mm(1.5 * med_std_far))`。
  3. `--selftest`：纯内存合成 A/B 录波（含故意在 `exit_lift` 注入的 `500 ms` 停顿以验证分段剥离正确性）与延迟校准自检，退出码 `0`。

#### `T3`（`~40 行`，L3）：校准延迟常数 `extra_latency_ms` 透传（默认 `0.0`）
- **目标文件**：[utils/continuous_obs.py#L266-L326](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L266-L326)（及 `add_frame` 内查询 `lookup_q_fn` 处）。
- **具体改动**：
  - `OnlineTargetFuser.__init__` 新增向后兼容参数 `extra_latency_ms: float = 0.0`（校验非 `bool`、有限且 `0.0 <= v <= 100.0`，越界抛 `ValueError`）；
  - 在 `add_frame` 用 SDK 时间戳算出 `t_exp_mono` 后，按 `t_query = t_exp_mono - 1e-3 * self._extra_latency_ms` 传入 `self._lookup_q_fn(t_query)`；默认 `0.0` 时与现行逐位一致，既有 `tests/test_continuous_obs.py` 零改动全绿。

---

### Part 2：Rust 活体 3D 世界地图核心 + `--scene-3d` 实时肉眼验收（`T4..T8`）

#### `T4`（`~260 行`，L3 新模块）：`utils/live_world_map.py`（纯 Python 对拍真源 + 统一门面）
- **目标文件**：新增 L3 `reference/reBot-DevArm-Grasp/utils/live_world_map.py`（仅 import `numpy`、`scipy.ndimage`、标准库与 L1 `rust_core`，**严禁 import L2/L4**）。
- **核心数据结构与严格校验**：
  - `@dataclass(frozen=True) class LiveWorldMapConfig` + `parse_live_world_map_config(raw: Any) -> LiveWorldMapConfig`（严格拒收未知键、`bool` 冒充数值、`NaN/Inf`、越界）：
    - `enabled: bool = False`
    - `voxel_size_m: float = 0.008`（`[0.004, 0.025]`）
    - `workspace_x_m: tuple[float, float] = (0.14, 0.74)`
    - `workspace_y_m: tuple[float, float] = (-0.46, 0.34)`
    - `workspace_z_m: tuple[float, float] = (-0.02, 0.38)`
    - `min_depth_m: float = 0.14`, `max_depth_m: float = 0.95`
    - `l_occ: int = 24`, `l_free: int = 18`, `l_min: int = -100`, `l_max: int = 100`, `occ_thresh: int = 20`, `free_thresh: int = -15`
    - `no_carve_band_m: float = 0.016`（`>= 1.5 * voxel_size_m`，命中表面前方不雕刻保护带）
    - `still_qd_rad_s: float = 0.04`, `skip_qd_rad_s: float = 0.80`, `moving_weight_scale: float = 0.35`
    - `inflation_m: float = 0.014`（`[0.0, 0.040]`，按 `T2` 实测散布配置）
    - `extra_latency_ms: float = 0.0`（`[0.0, 100.0]`）
    - `memory_tint_scale: float = 0.55`（视锥外记忆保持体素展示降饱和系数，便于肉眼区分直视 vs 记忆）
    - `max_render_voxels: int = 24000`
- **纯 Python 参考真源 `PyPersistentWorldMap` 与门面 `PersistentWorldMap(cfg, *, use_rust=False)`**：
  - 内部状态（全量 `nx × ny × nz`，默认 `75 × 100 × 50 = 375,000` 体素，`<2.5 MB`）：
    - `log_odds: np.ndarray`（`int8`）、`state: np.ndarray`（`uint8`: `0=UNSEEN, 1=FREE, 2=OCC, 3=SHADOW, 4=STALE`）、`rgb: np.ndarray`（`uint8 (N, 3)`）、`last_seen_seq: np.ndarray`（`uint32`）、`occ_inflated: np.ndarray`（`bool`）、`esdf_m: np.ndarray`（`float32`）、`dirty_edt: bool`；
  - 公开方法（Python 真源与 Rust 核签名/返回完全对称）：
    1. `integrate_frame(depth_mm, color_bgr, K, T_cam2base_raw, *, self_mask=None, max_qd_rad_s=None) -> dict`：
       - 若 `max_qd_rad_s is not None and max_qd_rad_s > skip_qd_rad_s`：直接跳过写图，递增 `n_skipped_fast`，返回 `{"mode": "skipped", ...}`；
       - 权重系数 `w = 1.0 if (max_qd_rad_s is None or max_qd_rad_s <= still_qd_rad_s) else moving_weight_scale`；
       - 有效像素投影判定：
         - `|dz| <= 0.5 * vs`：`log_odds = clamp(log_odds + round(l_occ * w))`，更新 RGB 与 `last_seen_seq`；
         - `dz < -no_carve_band_m`：**仅当不在保护带内**才 `log_odds = clamp(log_odds - round(l_free * w))`，更新 `last_seen_seq`；
         - `dz > 0.5 * vs`：仅在原 `state == UNSEEN` 时置 `SHADOW`（绝不覆写已有 `OCC / FREE`）；
       - 同步前向命中补点（避免斜射漏格），按 `occ_thresh / free_thresh` 刷新 `state`，若 `OCC` 掩膜有变化置 `dirty_edt = True`；
    2. `carve_obb(R, center, size_m)` / `stamp_obb(R, center, size_m, rgb=(220,140,40))` / `mark_stale_box(lo_xyz, hi_xyz)`：供后续动作先验与全局异动标记使用，同时置 `dirty_edt = True`；
    3. `query_obb_batch(r_mats, centers, sizes, *, use_inflated=True) -> np.ndarray`（`(N, 6)` 同 [tristate_voxel.rs#L317](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/tristate_voxel.rs#L317) 列定义 `[free, occ, shadow, unseen, out, intersecting]`，惰性触发 `edt_3d`）；
    4. `export_display(esdf_slice_z_m, *, T_level=None, min_height_m=0.009) -> dict`：惰性更新 ESDF，返回与 `build_voxel_esdf` 完全同形的 `occ_xyzrgb`（视锥内当前帧体素真彩、视锥外记忆保持体素按 `memory_tint_scale` 冷色调区分）、`unk_xyz`、`esdf_slice`、`esdf_slice_z_m`；
    5. `reset()` / `stats() -> dict`。

#### `T5`（`~320 行`，L1 Rust）：`rebot_rust_core` 新增 `PersistentWorldMapCore`
- **目标文件**：
  - [rust_core/crates/rebot_rust_core/src/tristate_voxel.rs](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/tristate_voxel.rs)
  - [rust_core/crates/rebot_rust_core/src/lib.rs#L14-L31](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/lib.rs#L14-L31)
  - [rust_core/crates/rebot_rust_core/src/scene3d.rs#L13-L15](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/scene3d.rs#L13-L15)
  - [rust_core/__init__.py#L15-L104](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/__init__.py#L15-L104)
- **具体改动**：
  1. 在 `tristate_voxel.rs` 新增 `#[pyclass] pub(crate) struct PersistentWorldMapCore`，复用既有 `edt_3d`、`extract_k_t`、`pool()`、`obb_single_counts`：
     - 全部重计算方法（`integrate_frame`、`query_obb_batch`、`export_display`）均在 `py.detach(|| pool().install(...))` 中运行，**零占用 Python GIL**；
     - 严格按 `T4` 相同整数算术（`i8` 饱和加减 + 确定性 `round_ties_even` / 整数阈值）实现，确保与 `PyPersistentWorldMap` 在 `log_odds` 与 `state` 上**逐体素精确相等**；
     - 补至少 4 个 Rust `#[cfg(test)]` 单元测试（拿走物体消融、薄壁保护带存活、视锥外记忆保持、OBB 挖填与膨胀查询）。
  2. `lib.rs` 注册 `m.add_class::<tristate_voxel::PersistentWorldMapCore>()?`；`scene3d.rs` 将 `API_VERSION` 升至 `"rebot_rust_core/0.3.0"`（`ABI_VERSION = 1` 不变）；
  3. `rust_core/__init__.py`：保留既有 `_REQUIRED_EXPORTS`（兼容已装 0.2.0 烟测），新增辅助 `require_rust_live_map()` 显式校验 `hasattr(mod, "PersistentWorldMapCore")`（缺失即抛 `RuntimeError`，上电前 fail-closed）。

#### `T6`（`~130 行`，L1/L3/L4）：`scene_3d` 与 WebGL2 实时可视化对接（零改 `S3D1 / M3D1` 协议）
- **目标文件**：
  - [utils/scene_3d_ref.py#L141-L219](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L141-L219)（`Scene3DConfig` 与 `parse_scene_3d_config`）
  - [utils/scene_3d.py#L168-L265](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L168-L265)、[L453-L487](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L453-L487)、[L576-L914](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L576-L914)
  - [utils/scene_3d_ui.py#L87-L250](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L87-L250) + [utils/web_assets/scene_3d/index.html](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/web_assets/scene_3d/index.html) + [app.js](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/web_assets/scene_3d/app.js)
- **具体改动**：
  1. `Scene3DConfig` 新增 `persistent_map_enabled: bool = False` 与 `persistent_map_cfg: dict[str, Any]`（解析经 `parse_live_world_map_config`，默认关闭）；
  2. `Scene3DWorker.submit` 末尾新增向后兼容可选参数 `q_speed_rad_s: Optional[float] = None`（默认 `None`），若未传则按前后帧 `(q6, t_mono)` 有限差分估算；新增 `clear_persistent_map()`；
  3. `_process_item`：当 `cfg.persistent_map_enabled` 为 `True` 时，用**未拉平 `T_in`**（配准/清洗后 `med_mm_s`、`self_mask`）更新 `self._live_map.integrate_frame(...)`，再用 `self._live_map.export_display(cfg.esdf_slice_z_m, T_level=T_level, min_height_m=eff_min_h)` 替换展示用 `occ_xyzrgb / unk_xyz / esdf_slice` 送入既有 `pack_scene_binary`（**`S3D1/M3D1` 头格式零变更**），并在 `state_dict["persistent_map"]` 透出实时状态；当 `persistent_map_enabled` 为 `False` 时零创建、零开销、与现行逐位一致；
  4. WebGL2 查看器新增 `活体持久地图` 切换开关、`清空活地图` 按钮（`/api/action {"action": "clear_persistent_map"}`）与顶部状态指示（显示 `still / moving / skipped`、耗时 `ms`、`occ / free` 体素数与 `rust / python` 后端）。

#### `T7`（`~55 行`，L4 + 配置）：CLI `--scene-3d-live-map`、启动门禁与速度透传
- **目标文件**：
  - [config/default.yaml#L1024](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1024)（`scene_3d:` 末尾新增 `persistent_map:` 段，默认 `enabled: false`）
  - [scripts/main.py#L372-L415](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L372-L415)、[L677-L700](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L677-L700)、[L846-L945](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L846-L945)
  - [utils/live_ui.py#L791-L860](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L791-L860)
- **具体改动**：
  1. `main.py::parse_args` 新增 `--scene-3d-live-map`（`store_true`，仅配合 `--scene-3d` 生效，单用直接 `exit 2`）；
  2. `live_ui.py::prepare_live_startup`：校验 `persistent_map` 合法性；若同时启用 `--scene-3d-live-map` 与 `--no-estop`（或 `estop.enabled: false`）则上电前报错返回 `None`；若同时启用 `--scene-3d-rust` 则调用 `require_rust_live_map()` 确认 `PersistentWorldMapCore` 已编入，缺失即 fail-closed 拒绝启动；
  3. 实时送帧处向 `scene_3d_worker.submit(..., q_speed_rad_s=...)` 透传实时关节速率；当 `extra_latency_ms > 0` 且 `rt_core` 在线时，按校准延迟查 `lookup_q_meas(t_exp - extra_latency_ms * 1e-3)` 计算无漂移曝光位姿（查不到则保守按高速跳过，绝不拼脏位姿）。

#### `T8`（`~360 行`，单测与登记三件套）
- **新增 `tests/test_live_world_map.py`**（纯离线，零硬件）：
  1. `parse_live_world_map_config` 全字段及非法值（`bool` / `NaN` / 未知键 / 区间反序 / `no_carve_band_m < 1.5*vs`）均抛 `ValueError`；
  2. **Python vs Rust 逐体素对拍**：随机多视角深度帧序列，断言 `PyPersistentWorldMap` 与 `PersistentWorldMapCore` 的 `log_odds`、`state` **逐体素 100% 相等**，`query_obb_batch` 返回完全相等，`esdf_slice` 差 `<1e-6`；
  3. **拿走物体自动消融**：5 帧放块 → 6 帧空桌光线穿过 → 目标格全部消融回 `FREE`；
  4. **表面不雕刻带护薄壁对照**：`5 mm` 薄壁视角 1 建 `OCC`，视角 2 施加 `+6 mm` 错位照射 → `no_carve_band_m=0.016` 时薄壁 `OCC` 保留率 `100%`，对比 `no_carve_band_m=0.0` 时被雕穿；
  5. **视锥外记忆保持 & 速度两档权重**：视角 2 移出视角 1 视锥 → 视角 1 物体完整保留；`max_qd=1.2 > 0.80` 糊帧完全跳过（`n_skipped_fast == 1` 且体素逐位不变）；
  6. **`carve_obb / stamp_obb / mark_stale_box` 与膨胀走廊查询**：挖空即变 `FREE`、盖章+膨胀后 `query_obb_batch` 检出碰撞；
  7. **`Scene3DWorker` & CLI 门禁**：默认关闭时 `S3D1` 逐位不变；开启后 `clear_persistent_map` 生效；`--scene-3d-live-map` 缺 `--scene-3d` 或叠 `--no-estop` 上电前 `exit 2`；
  8. **Part 1 回归**：`RtLoopCore.rt_sched_status()` 字段齐全、`rt_mapping_ab_audit.py --selftest` 退出码 `0`、`OnlineTargetFuser(extra_latency_ms=28.0)` 正确按提前 `28 ms` 查询 `lookup_q_fn` 且 `0.0` 与旧行为一致。
- **登记三件套**：
  - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)：§1 L3 加 `live_world_map`；§4 开关矩阵新增 `scene_3d.persistent_map.enabled` / `--scene-3d-live-map`（同步修正 `--scene-3d-rust / --place-rust` 现行 opt-in 状态注释）；
  - [tests/test_layering.py#L23-L29](file:///mnt/rebot/rebotRS/tests/test_layering.py#L23-L29)：`LAYER_MODULES[3]` 新增 `"live_world_map"`（`FROZEN_EXCEPTIONS` 严禁新增）；
  - [scripts/README.md#L40](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L40) + [tests/test_scripts_layout.py#L30-L37](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37)：`ANALYSIS` 登记 `rt_mapping_ab_audit.py`；
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)：`ALLOWED_LOCAL_MODS` 为 `drivers/robot/grasp_driver.py`、`scripts/main.py`、`config/default.yaml` 补 `20261201-02` 变更注释。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线零真机，全部必过）

```bash
set -euo pipefail
PY=/home/knox/miniforge3/envs/rebot/bin/python
ROOT=/mnt/rebot/rebotRS
G=$ROOT/reference/reBot-DevArm-Grasp

# 0. 受保护路径零改动基线（抓取/放置/控制律一字节不动）
( cd $ROOT && for f in grasp_flow place_flow place_plan place_surface side_session base_frame_grasp attitude_candidates visual_servo safe_exit estop teach_lock gripper_contact; do
    echo reference/reBot-DevArm-Grasp/utils/$f.py; done
  echo tests/test_gripper_safety.py ) | sort | xargs sha256sum > /tmp/20261201-02_guard.sha256

# 1. C++ 与 Rust 原生构建及单元自测
cmake --build $G/cpp_core/build -j8
( cd $G/rust_core && cargo test --workspace )
( cd $G/rust_core/crates/rebot_rust_core && maturin develop --release )

# 2. Python 语法编译
$PY -m py_compile \
  $G/utils/live_world_map.py $G/utils/scene_3d.py $G/utils/scene_3d_ref.py $G/utils/scene_3d_ui.py \
  $G/utils/continuous_obs.py $G/utils/live_ui.py $G/drivers/robot/grasp_driver.py $G/scripts/main.py \
  $G/scripts/analysis/rt_mapping_ab_audit.py $ROOT/tests/test_live_world_map.py

# 3. 架构分层 + 脚本布局 + 上游完整性校验
$PY -m unittest $ROOT/tests/test_layering.py $ROOT/tests/test_scripts_layout.py -v
$PY $ROOT/scripts/verify_sources.py

# 4. 工具自检 + 定向单测 + 性能对拍门禁（Rust <= 15 ms, >= 4x vs Python）
$PY $G/scripts/analysis/rt_mapping_ab_audit.py --selftest
REBOT_RUST_REQUIRED=1 $PY -m pytest -v \
  $ROOT/tests/test_live_world_map.py \
  $ROOT/tests/test_rust_core_parity.py \
  $ROOT/tests/test_scene_3d.py \
  $ROOT/tests/test_rt_loop_core.py \
  $ROOT/tests/test_rt_integration.py \
  $ROOT/tests/test_continuous_obs.py \
  $ROOT/tests/test_gripper_safety.py

# 5. 全量离线回归 + 受保护文件零改动断言
$PY -m pytest $ROOT/tests/ -q
( cd $ROOT && sha256sum -c --quiet /tmp/20261201-02_guard.sha256 ) && echo OK_guard_unchanged
```

### 3.2 分阶段有支撑真机验证（Stage A → B → C，严禁未过门禁接入控制闭环）

| 阶段 | 启动命令与现场条件 | 验收判据 |
|---|---|---|
| **Stage A（Part 1 摸底体检：新标定基线 + RT A/B）** | ① 在新零点/新手眼下跑 5 把 `main.py --fast --observe-log`，用 `rt_mapping_ab_audit.py --obs-baseline Log/obs/<新批>*` 定标 `extra_latency_ms` 与膨胀下界；<br>② 同组动作各跑 3 把：A 组（关建图 `main.py --fast --log`）vs B 组（开活地图 `main.py --fast --log --scene-3d --scene-3d-rust --scene-3d-live-map`），跑 `rt_mapping_ab_audit.py --rt-ab` | ① 终端明确打印 `[RT] SCHED_FIFO requested=... applied=... errno=...`（若 `EPERM` 记入报告，决定是否配 `/etc/security/limits.d` `rtprio`）；<br>② 正常运动段 B 组相对 A 组 `Δdt_p99 <= 0.5 ms`、`Δdt_p99.9 <= 1.0 ms`、`motion max_dt <= 10 ms`；结果归档 `audit-dumps/20261201-02_rt_ab_and_baseline.md` |
| **Stage B（Part 2 静止与手动拿放肉眼验收）** | 机械臂停稳 `Ready`（有支撑），开 `main.py --scene-3d --scene-3d-rust --scene-3d-live-map`，浏览器打开 `http://127.0.0.1:8766`：用手在桌上放木块/拿走水瓶/放薄托盘 | ① 放入新物体 `<=0.4 s` 长出清晰体素；<br>② 拿走物体 `<=0.5 s` 平滑消融回 `FREE`（无残留鬼影）；<br>③ 单帧 Rust 积分耗时 `p50 <= 12 ms`，浏览器帧率稳定无卡顿 |
| **Stage C（多视角转头拼合 + 薄壁存活 + 速度门控）** | 在 `--scene-3d --scene-3d-rust --scene-3d-live-map` 下转动 `J1` 看右侧托盘再转回正前 `Ready`，反复 3 次 | ① 转去托盘时正前桌面物体**记忆保持不消失**（冷色调清晰可辨），形成全桌面+托盘连贯 3D 沙盘；<br>② `5 mm` 薄托盘壁转 3 轮后仍完整存活不被雕穿；<br>③ 满速甩头期间状态栏显示 `skipped` 无拖尾脏块；**仍严格只读不控臂**，验收数据齐备后再另立 `2C` 评审接入碰撞否决 |

### 3.3 交付复用清单要求（执行交付时必填）

| 复用 / 新增 | 文件 | 函数 / 类 / 常量 | 行号 | 本单改动说明 |
|---|---|---|---|---|
| 复用+小改 | `cpp_core/{include/rt_loop_core.hpp,src/rt_loop_core.cpp,src/bindings_rt.cpp}` | `RtLoopCore::run_loop`、`sched_setscheduler` | `L1293-1300` | |
| 复用+小改 | `drivers/robot/grasp_driver.py` | `_start_rt_loop` | `L1314-1323` | |
| 复用+小改 | `utils/continuous_obs.py` | `OnlineTargetFuser` | `L266-326` | |
| 复用+扩展 | `rust_core/crates/rebot_rust_core/src/{tristate_voxel,lib,scene3d}.rs` | `edt_3d`、`extract_k_t`、`pool()`、`obb_single_counts` | `L16-201,L307-445` | |
| 复用+扩展 | `utils/{scene_3d_ref,scene_3d,scene_3d_ui}.py` + `web_assets/scene_3d/` | `Scene3DConfig`、`Scene3DWorker`、`pack_scene_binary` | `L141-219 / L453-914` | |
| 复用+扩展 | `scripts/main.py`、`utils/live_ui.py`、`config/default.yaml` | `parse_args`、`prepare_live_startup`、`scene_3d:` | `L372-700 / L791-860` | |
| 新增 | `utils/live_world_map.py`、`scripts/analysis/rt_mapping_ab_audit.py`、`tests/test_live_world_map.py` | `LiveWorldMapConfig`、`PyPersistentWorldMap`、`PersistentWorldMap` | — | |
