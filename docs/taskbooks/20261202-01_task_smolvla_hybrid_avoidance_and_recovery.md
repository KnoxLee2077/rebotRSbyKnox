# 任务书 `20261202-01`：SmolVLA 隔离进程混合避障、数据飞轮与 J7 掉物二次补抓

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息与本机环境基线

| 项 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 基线 Commit | `4199123`（`feat/cpp-rt-core`，含 `20261130-03` 拆分重构、`20261201-01/04/05`） |
| 主控强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（禁止使用裸 `python3`） |
| 独立 VLA 推理/微调环境 | `/home/knox/miniforge3/envs/rebot-vla/bin/python`（`Python 3.12.16` + `torch 2.11.0+cu130` + `lerobot 0.6.2[smolvla]` + `httpx[socks]`） |
| VLA 权重与缓存目录 | `/mnt/rebot/vla_cache/hf`（`HF_HOME=/mnt/rebot/vla_cache/hf`，`HF_ENDPOINT=https://hf-mirror.com`；已预拉取 `lerobot/smolvla_base` 与 `SmolVLM2-500M-Video-Instruct`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)、[20261201-04 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261201-04_task_dataset_log_recorder.md) |

### 0.2 架构与语言边界裁决（隔离进程 + 零新增 C++/Rust）

1. **进程与环境隔离裁决**：
   - **推理/微调留在独立进程 `rebot-vla`**：[tools/smolvla_server.py](file:///mnt/rebot/rebotRS/tools/smolvla_server.py) 运行在 `/home/knox/miniforge3/envs/rebot-vla/bin/python` 中，通过 `127.0.0.1` 回环 HTTP/JSON（复用 [http_ui_base.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/http_ui_base.py#L15-L45) 同款只绑本地回环规范）向主控暴露 `/health` 与 `/predict_chunk`。
   - **严禁向 `rebot` 主控环境安装 `transformers / accelerate / lerobot`**：避免破坏 `Pinocchio / Eigen / C++ ABI / Orbbec SDK` 依赖，并彻底杜绝 PyTorch/Tokenizer 计算抢占 500 Hz 控制环 GIL。
2. **C++ / Rust 零改动复用裁决**：
   - 本单 **零修改 `cpp_core/` 与 `rust_core/`**（执行前后 `sha256sum` 与 `git diff --stat` 零增量为硬门禁），完全符合 [ARCHITECTURE.md §3/§3b](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L58-L89)「C++/Rust 准入六条」：
     - **零改动直接复用 C++ `IkPlannerCore`**：`solveIkChecked`、`planPhaseSyncPtp`、`planBlendedLiftReturn`、`auditSweptCorridorKinematics` 与 `RtLoopCore`（500 Hz 实时环 + [rt_loop_core.hpp#L596-L611](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L596-L611) `gravity()`/`rnea()`）；
     - **零改动直接复用 Rust `rust_core`**：[corridor_audit.py#L74-L100](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L74-L100) `build_planning_tristate_grid`（支持 `rust_backend`）与 `obb_grid_counts_batch`（在静态杂乱桌面起飞前构建 8 mm 三态走廊护栏，**定位为“静态杂乱 3D 走廊绕障 + 运行中异常截停与重规划”**，不冒进做未验证的毫秒级动态重规划）。
3. **L0~L5 架构分层与登记三件套**：
   - **L2**：原地扩展 [drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py)（新增只读非侵入式夹爪持物滑脱状态查询）与 [utils/dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py)（连续示教轨迹帧旁路录制，保持零业务状态机依赖）；
   - **L3**：新增 `utils/smolvla_client.py`（纯 stdlib/NumPy/cv2 HTTP 客户端与输入/增量边界校验，只依赖 L0~L2；登记入 `ARCHITECTURE.md` L3 与 `tests/test_layering.py::LAYER_MODULES[3]`）；
   - **L4**：新增 `utils/smolvla_hybrid_flow.py`（三段式混合编排 + 安全护栏 + 失败分类原地二次补抓，仅依赖 L0~L3 及同层 `grasp_traj_exec`/`grasp_retry_exec`；登记入 `ARCHITECTURE.md` L4 与 `LAYER_MODULES[4]`）；
   - **L5**：推理服务放根 `tools/smolvla_server.py`（独立于 `reference/reBot-DevArm-Grasp/scripts/`）；离线脚本新增 `scripts/analysis/export_lerobot_dataset.py` 与 `scripts/analysis/smolvla_ablation_report.py`，必须同步登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L41) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37) `ANALYSIS`；新增根单测 `tests/test_smolvla_hybrid.py`；
   - **白名单上游登记**：修改 `config/default.yaml`、`scripts/main.py`、`drivers/robot/grasp_driver.py` 须在 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L281) `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 补齐 `20261202-01` 注释；**严禁新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`**。

### 0.3 严禁触碰清单、物理安全底线与默认回退边界

1. **⛔ 严禁误删现有主循环模块**：
   - [utils/vlm_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py) 虽名为 `vlm_flow`，实际承载 `run_single_grasp_round`（[L780](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py#L780)）、`handle_nbv_request`（[L1646](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py#L1646)）与 `run_live_event_loop`（[L1982](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py#L1982)），**严禁删除或破坏 `vlm_flow.py`、`grasp_vlm_advisor.py`、`vlm_chat_ui.py`**（`vlm_advisor.enabled` 已默认 `false`，零显存零开销，且保留作论文对比基线；原 `/mnt/rebot/vlm` 8.9 GB Ollama 权重已清理完毕）。
2. **⛔ 电机安全、夹爪护栏与已证伪禁区不动**：
   - 严禁改动 `cpp_core/`、`rust_core/`、上游锁定快照（`graspnet_camera_demo.py` 等）、`utils/estop.py`、`utils/safe_exit.py`、`utils/teach_lock.py`、`tests/test_gripper_safety.py` 既有门禁；
   - 严禁弱化 [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1464-L1514) 四道防失零护栏与 `_STATE_HOLDING`（[L1630-L1635](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1630-L1635)）既有 `kp=5.0 / kd=1.0 / _hold_torque` 控制律；
   - 严禁恢复 `tau_i` / `fs_assist_nm` 或改 `side_observe_azimuth_blend != 0`；不污染 `yolo.custom_classes`；不修改 `config/default.yaml` 既有抓取/放置/夹爪生产参数。
3. **⛔ 未开启/未标定物理包络守恒与拦截铁律**：
   - `camera_bracket` 碰撞包络与 `jaw_margin_m` 仍未开启/未标定：**SmolVLA 绝不允许直接下发无校验电机指令**。每一步 SmolVLA 输出的位姿增量都必须先过四重硬护栏：① 单步/累计位移上限钳位；② [base_frame_grasp.py#L1387-L1418](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1387-L1418) `fingertip_floor_drop_m` + `palm_housing_floor_drop_m` 底板硬下界；③ [corridor_audit.py#L541](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L541) `audit_trajectory_corridor` 三态体素走廊与硬碰检查；④ `IkPlannerCore` 关节限位/奇异点/连续性校验；
   - 抵近目标上方 `10~12 cm` 移交既有 [visual_servo.py#L1668](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1668) `run_visual_servo`（S6）+ 关节 PTP 下探执行，不另起未标定视觉伺服。
4. **⛔ 默认关闭、上电前 fail-closed 与运行时防半空松爪**：
   - `config/default.yaml` 新增 `smolvla_hybrid.enabled: false`（CLI `--smolvla`），未开启时全仓运行路径逐位不变；
   - 显式 `--smolvla` 与 `--stop` / `--teach` / `--legacy` / `--no-estop` 互斥，或配置的步长/端口/超时/手眼文件非法、或 `tools/smolvla_server.py` `/health` 不可达/特征维度不匹配时，**上电前 `exit 2` / `ValueError` fail-closed，严禁静默降级或带病上电**；
   - 运行时每段运动接入 `EStopAbort` + `_estop_ctx` + `_trace_mark`；推理超时、走廊护栏拒批或补抓超限立即原地刚性保持或安全退回 `ready`，**绝不半空松爪**。

---

## 一、现状痛点、硬件实测基线与三段式混合架构

### 1.1 本机 RTX 4060 Laptop（8,188 MiB）`SmolVLA` 实测基准

在隔离环境 `/home/knox/miniforge3/envs/rebot-vla/bin/python`（`torch 2.11.0+cu130` + `lerobot 0.6.2`）下，使用真实权重 `lerobot/smolvla_base`（`450,046,176` 参数，含截断 16 层 `SmolVLM2-500M-Video-Instruct` 与 `99.88 M` 可训练 Flow-Matching 动作专家，`bfloat16` `autocast`）在本地 GPU 实测结果如下（见 `bench_smolvla.py`）：

| 实测指标 | 实测值（3 路 `256×256` 图像 + `6D` 状态 + 文本 → `(1, 50, 6)` 动作块） | 工程意义 |
|---|---|---|
| 本地冷启动加载耗时 | **`17.67 s`** | 上电前先启动 `tools/smolvla_server.py` 预热，不占用机械臂在线阶段 |
| 峰值显存占用（Allocated / Reserved） | **`925.9 MiB` / `960.0 MiB`**（仅占 `11.7%`） | RTX 4060 `8,188 MiB` 剩余 **~7.2 GiB**，与 `YOLOE-26l-seg (cuda:0)` + 双路相机零抢显存风险 |
| `num_steps=10` 整块推理耗时 / 块频 | **p50 `136.80 ms`**（p90 `139.50 ms`）/ **`7.31 Hz`** | 单次预测 50 步；若每 `n_action_steps=10` 重规划，等效步频 **`73.1 Hz`**（`n=20` 为 **`146.2 Hz`**） |
| `num_steps=5` 快速去噪耗时 / 块频 | **p50 `99.85 ms`**（p90 `103.04 ms`）/ **`10.02 Hz`** | 满足论文 `10 Hz` 异步重规划节奏；`select_action` 队列命中延迟仅 **`2.32 ms`** |

### 1.2 现状痛点清单

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 `rebot` 主控与 `lerobot[smolvla]` 依赖冲突风险大，且无本地异步推理边界 | `rebot` 含 Pinocchio/C++ 绑定；`lerobot` 强制 `transformers>=5.4/numpy>=2.0`；需独立进程通信与上电前健康门禁 | **T1** |
| **P2** | 🔴 现有 `dataset_recorder.py` 只录 5 帧静态关键帧，缺连续轨迹示教与 LeRobot 导出 | [dataset_recorder.py#L31](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L31) `STATIC_KEYFRAME_TAGS` 仅含 `ready/pre_close/post_lift/global_*`，未把双相机连续帧与 500 Hz `motion_trace.npz` 对齐成 LeRobot 训练集 | **T2** |
| **P3** | 🔴 持物阶段缺“夹爪 `J7` 编码器突缩掉物”实时判据，仅靠力矩易被轻物摩擦淹没 | [grasp_driver.py#L1630-L1635](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1630-L1635) `_STATE_HOLDING` 未暴露持物滑脱事件；RS-06 静摩擦 `0.5~0.75 N·m` 高于 `40 g` 小物体重力矩（`~0.12 N·m`），必须以 **`J7` 突缩为主判据**、RNEA 残差仅作重物辅助 | **T3** |
| **P4** | 🔴 缺少“SmolVLA 粗趋近 → 体素护栏拦截 → S6 腕部精修 → 3 类失败原地二次补抓”闭环编排 | [corridor_audit.py#L541](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L541)、[visual_servo.py#L1668](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1668)、[grasp_retry_exec.py#L340](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_retry_exec.py#L340) 各自独立存在，未串接为端到端混合策略 | **T4** |
| **P5** | 🟡 缺少统一离线消融评测报表与自动化门禁单测，难以支撑 4 组论文消融实验 | 尚无 `smolvla_ablation_report.py` 与离线 Mock 推理+体素拦截+J7 掉物回归测试 | **T5, T6** |

### 1.3 分层混合架构图（Hierarchical Hybrid VLA Framework）

```text
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Layer 1: 语义粗策略层（10~15 Hz 异步 chunk，独立进程 rebot-vla / tools/smolvla_server.py） │
  │   输入：腕部 Gemini 305 RGB + 全局 Ace Pro 2 RGB + 7D 本体状态 (q1..q6, J7) + 文本指令  │
  │   输出：受限连续末端增量 chunk Δx,Δy,Δz,Δyaw,grip（至目标上方 10~12 cm 悬停位）          │
  └───────────────────────────────────────────┬───────────────────────────────────────────┘
                                              │ HTTP/JSON (127.0.0.1, 超时 fail-closed)
                                              ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Layer 2: 几何护栏、腕部精修与监督层（30 Hz L3/L4 Python + L1 Rust/C++，rebot 环境）        │
  │   ① 安全护栏：步长钳位 → fingertip/palm 底板硬下界 → Rust 三态体素走廊 + C++ 刚性碰撞校验 │
  │   ② 抵近接力：进入目标上方 10~12 cm 立即移交 visual_servo(S6) 毫米级精调 + 关节 PTP 下探 │
  │   ③ 失败分类原地二次补抓（不回起点）：                                                    │
  │      • 死法1（抓空/拨偏）：J7 触底 hard_stop → 原地抬回 12 cm → 重拍重瞄二次下爪         │
  │      • 死法2（半路滑脱）：HOLDING 期 J7 突缩（主）+ 重物 RNEA 残差（辅）→ 中断折返重抓     │
  │      • 死法3（立瓶碰倒）：复核深度高度骤降 >35% → 重算主轴 + 多解 IK 切俯视抓取           │
  └───────────────────────────────────────────┬───────────────────────────────────────────┘
                                              │ 关节空间连续轨迹 Q/V/A
                                              ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Layer 3: 500 Hz 实时运动与本体监测层（L2/L1 RtLoopCore + GraspDriver）                     │
  │   500 Hz MIT 控制 + RNEA 重力/负载前馈 + EStopAbort 急停 + J7 持物反馈缓存实时刷新        │
  └───────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 二、分项实施规范（`T1 ~ T6`）

### `T1`：独立 `rebot-vla` 推理服务与 L3 本地客户端（`~220 行`）
- **目标文件**：
  - 新增 `tools/smolvla_server.py`（运行于 `rebot-vla` 环境的独立推理与微调入口，只绑 `127.0.0.1`）
  - 新增 L3 `reference/reBot-DevArm-Grasp/utils/smolvla_client.py`（纯 stdlib + NumPy + cv2，**零 `torch/transformers/lerobot` 依赖**）
  - 扩展 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1107)（文末新增 `smolvla_hybrid` 段，**默认 `enabled: false`**）
- **具体改动**：
  1. `tools/smolvla_server.py`：
     - 支持 `--model-path`（默认 `lerobot/smolvla_base` 或本地微调 checkpoint）、`--host 127.0.0.1`、`--port 8778`、`--num-steps 5|10`、`--n-action-steps 10`、`--hf-home /mnt/rebot/vla_cache/hf`；
     - 使用 `torch.amp.autocast("cuda", dtype=torch.bfloat16)` 推理（实测仅占 `925.9 MiB` allocated / `960.0 MiB` reserved，绝不对模型手动 `.to(torch.bfloat16)` 以免触发 `sample_actions` 的 `Float vs BFloat16` 冲突）；
     - 暴露 `GET /health`（返回 `ok, model_id, device, vram_mib, input_features, action_dim, num_steps`）与 `POST /predict_chunk`（接收 Base64 JPEG 双路图像 + `state` + `task`，返回 `actions: list[list[float]]` 与推理 `latency_ms`）。
  2. `utils/smolvla_client.py`（L3）：
     - `parse_smolvla_hybrid_config(cfg)`：严格解析并校验 `enabled`、`server_url`（仅允许 `http://127.0.0.1:*` 或 `localhost:*`，防止误走系统代理）、`timeout_s`、`max_step_xyz_m`、`max_step_yaw_deg`、`handoff_height_m`（默认 `0.12 m`）、`replan_steps`（默认 `10`）、`slip_drop_rad`、`max_retries`；遇 `bool`/`NaN/Inf`/越界抛 `ValueError` fail-closed。
     - `SmolVlaClient`：使用 `urllib.request` 直连（显式传 `ProxyHandler({})` 绕过环境变量 HTTP/SOCKS 代理，避免 `127.0.0.1` 回环走代理超时）；提供 `health_check()` 与 `predict_chunk(...)`，并对返回动作块做有限数、维度与单步增量边界硬检查。

---

### `T2`：复用 `dataset_recorder.py` 扩展连续双视角轨迹录制与 LeRobot 导出（`~240 行`）
- **目标文件**：
  - L2 [utils/dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L31-L495)
  - L4 [utils/vlm_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py#L851-L940)（可选按 `15 Hz` 节流写入连续帧，默认关闭）
  - 新增 L5 `reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py`（含 `--selftest`）
- **具体改动**：
  1. 在 [dataset_recorder.py#L31](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L31) 原地扩展（**保留 `STATIC_KEYFRAME_TAGS` 100% 不动**，新增可选连续轨迹帧接口 `push_stream_frame(...)` 及 `DatasetLogConfig.stream_fps: float = 0.0` 默认 `0.0` 关闭）：
     - 仅当 `stream_fps > 0`（如 `--smolvla-record` 或配置开启）时，在有界 `_frame_q` 内按节流频率记录 `(wrist_rgb, global_rgb, q_meas[6], grip_pos, tcp_pose6d, t_mono)`，满队列继续只丢帧不阻塞运动线程，失败回合仍按 `upgrade_on_failure` 留档、成功回合完整保留 `trace.npz`。
  2. 新增 `scripts/analysis/export_lerobot_dataset.py`（仅操作离线落盘目录，运行于 `rebot` 或 `rebot-vla` 均可导出 Parquet/PNG/JSON）：
     - 读取 `datasets/grasp_episodes/<date>/ep_*/manifest.json` 与 `trace.npz`，按单调时间戳 `t_mono` 将 `15 Hz` 双相机帧与 `500 Hz` `q_meas / q_cmd / grip_pos` 线性插值对齐；
     - 输出标准 LeRobot 数据集目录（`meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl`, `data/chunk-000/*.parquet` 或兼容中间格式，含 `observation.images.wrist`、`observation.images.global`、`observation.state`（7D：`q1..q6 + J7`）、`action`（7D 目标关节或末端增量 + 夹爪指令）、`task` 文本）；
     - 过滤静止 no-op 帧（吸纳 OpenVLA 附录 C 教训：剔除零位移首帧防止微调模型原地冻结），并在 `--selftest` 下用合成 episode 验证零依赖自检通过。

---

### `T3`：`grasp_driver.py` `_STATE_HOLDING` 增量扩展 `J7` 掉物主监测（`~180 行`）
- **目标文件**：
  - L2 [drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1622-L1638)
- **具体改动**（严格隔离控制律，只加观测状态不改 MIT 输出）：
  1. 在 `GraspDriver.__init__` 与 `_STATE_HOLDING` 入口（[L1622-1624](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1622-L1624)）记录持物锚点 `self._hold_anchor_pos = pos` 与 `self._hold_slip_count = 0`（每次 `open_gripper()` / `grasp()` 启动时清零）；
  2. 在 `gripper_tick` `_STATE_HOLDING` 分支（[L1630-1635](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1630-L1635)）仅做只读监测（**不改变 `(self._target_pos, 0.0, kp_hold, kd_hold, self._hold_torque)` 一行指令**）：
     - 当连续采样窗口（如 `>= 3` 个 fresh 帧且持续 `>= 0.04 s`）满足：`pos` 相对 `_hold_anchor_pos` 向闭合方向缩进超过阈值（`slip_drop_rad`，默认 `0.25 rad`）**或** `self._open_sign * pos < self._open_sign * self._hard_stop_angle`（已完全合死至空爪硬止挡），置位只读标志 `self._holding_slipped = True` 与时间戳；
     - 当反馈陈旧（`_gripper_state_fresh == False`）时保持原值绝不误判（遵循 [gripper_contact.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/gripper_contact.py#L14) 同款鲜度原则）；
  3. 对外暴露只读查询方法 `check_holding_slip(self, *, slip_drop_rad: float = 0.25) -> dict[str, Any]`（返回 `{slipped, anchor_pos, cur_pos, delta_rad, at_hard_stop}`）；
  4. **重物 RNEA 力矩残差仅作可选辅助通道**（不替代 `J7`）：在 L4 侧针对已通过 `payload.enabled` 标定重物（估算质量 `>= 0.20 kg`）提供可选辅助判断，明确禁止对 `< 200 g` 轻物体（如木块/小药瓶）启用残差判掉（避免 RS-06 `0.5~0.75 N·m` 静摩擦引发误触发）。

---

### `T4`：L4 `utils/smolvla_hybrid_flow.py` 三段式混合编排 + `main.py` 接线（`~260 行`）
- **目标文件**：
  - 新增 L4 `reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py`
  - 修改 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L408-L748) & [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L800-L870)（注册 `--smolvla`、`--smolvla-server-url`、`--smolvla-record` 及上电前 fail-closed 门禁）
- **具体改动**：
  1. **三段式执行状态机 `run_smolvla_hybrid_round(...)`**：
     - **Stage 0（起飞前静态 3D 走廊建图）**：用当前腕部 RGB-D 帧构建 [corridor_audit.py#L74](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L74) `PlanningTriStateGrid`（有局部 `rust_backend` 可选开启），识别桌面与前排高障碍物。
     - **Stage 1（10 Hz SmolVLA 粗趋近 + 四重硬护栏）**：
       - 循环读取双相机（Gemini 305 + Ace Pro 2）与本体 `7D` 状态，向 `SmolVlaClient` 请求 `(chunk)`，每次消费受限增量步；
       - 每步执行前必过：**增量幅值钳位** → **底板硬下界**（`fingertip_floor_drop_m + palm_housing_floor_drop_m`）→ **三态体素走廊与硬碰审计**（`audit_trajectory_corridor`）→ **IK 可解性与奇异限位门禁**；
       - 任一护栏拒绝时，先尝试向安全上方（`+Z` / 绕开体素）切既有 `IkPlannerCore` 无碰过渡段；连续拒批或推理超时立即安全保持/退回 `ready`，**绝不盲撞**。
     - **Stage 2（抵近 `12 cm` 移交精确抓取）**：当末端进入目标上方 `<= handoff_height_m (0.12 m)` 且姿态满足精修前置条件时，退出 VLA 粗走，直接移交既有 `run_visual_servo`（S6 毫米级精修）与 `grasp_traj_exec._pregrasp_ptp` / `grasp_flow._attempt_close` 完成下探与闭爪。
     - **Stage 3（毫秒级失败分类与原地二次补抓）**：
       - 抬升 `2~3 cm` 及回程期间实时轮询 `grasp_driver.check_holding_slip()` + 腕部/Ace Pro 2 视觉复核，最多触发 `max_retries`（默认 `2`）次原地补抓（不退回 `ready` 起点）：
         - **类别 A（抓空 / 目标拨偏）**：`empty_grasp` 或全局/腕部检测目标仍在桌面新位置 → 原地抬回 `0.12 m` 悬停重瞄 + S6 精修二次下爪；
         - **类别 B（半路滑脱）**：`check_holding_slip()["slipped"] == True`（+ 可选重物 RNEA 残差确认）→ 立刻中断转移回程，原地张爪抬回安全高度、重定位掉落物并下调插入深度 `+3 mm` 重抓；
         - **类别 C（竖立目标碰倒）**：复核点云高度相比首帧下降 `> 35%` → 调用 `measure_block_frame` 重算倒伏后长短轴，通过 `attitude_candidates` 切俯视姿态（同时经 `corridor_audit` 避碰）完成换向重抓。
  2. **`scripts/main.py` CLI 接线**：
     - 新增 `--smolvla`（默认 `False`）、`--smolvla-url`（覆盖 `server_url`）、`--smolvla-record`（开启连续 15 Hz 双相机录制，自动联动 `dataset_log`）；
     - 在 `_apply_launch_profile` 与 `prepare_live_startup` 中：**`--smolvla` 与 `--stop`/`--teach`/`--legacy`/`--no-estop` 互斥在上电前 `exit 2`；启用 `--smolvla` 时上电前必须先跑通过 `SmolVlaClient.health_check()`，服务未启动或特征不匹配立即 `exit 2` fail-closed**。

---

### `T5`：离线论文消融与对比评测脚本 `scripts/analysis/smolvla_ablation_report.py`（`~160 行`）
- **目标文件**：
  - 新增 L5 `reference/reBot-DevArm-Grasp/scripts/analysis/smolvla_ablation_report.py`（支持 `--selftest` 与 `--json`）
- **具体内容**：
  - 扫描指定的 4 组实验目录（`G1_pure_smolvla`、`G2_voxel_shield`、`G3_wrist_s6_refine`、`G4_full_recovery`）内 `episodes/*/manifest.json` 与 `trace.npz`；
  - 自动统计每组：总把数、一次成功率、补抓救回率、总成功率、碰撞/护栏拦截次数、单把耗时中位数/P90、失败恢复耗时（秒）、滑脱检出延迟（毫秒）以及 500 Hz `q_meas / tau_meas / grip_pos` 曲线导出（CSV/JSON，可直接画论文折线图与消融表）；
  - `--selftest` 使用合成 4 组 episode + 合成 `trace.npz` 纯离线验证统计口径。

---

### `T6`：离线全套单测 `tests/test_smolvla_hybrid.py` 与变更登记三件套（`~220 行`）
- **目标文件**：
  - 新增 `tests/test_smolvla_hybrid.py`（纯离线零真机、零 GPU、零网络依赖）
  - 同步登记三件套：[docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py)、[scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md)、[tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py)、[scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)
- **离线单测覆盖项**：
  1. **配置与启动 fail-closed 契约**：`default.yaml` 中 `smolvla_hybrid.enabled is False`；非法 `server_url`（非回环）、`bool/NaN/负步长` 抛 `ValueError`；`main.parse_args(["--smolvla", "--stop"])` 等互斥组合与服务不可达上电前 `exit 2`；未传 `--smolvla` 时原有流程逐位不变；
  2. **Mock HTTP 客户端与边界检查**：本地回环测试 HTTP Server 验证代理绕过、`chunk` 形状校验、超步长增量硬拒绝与超时异常传播；
  3. **四重安全护栏拦截验证**：构造“SmolVLA 输出撞桌增量”和“SmolVLA 输出穿入体素障碍柱增量”，断言被 `fingertip_floor_drop_m` / `corridor_audit` 硬拦截，绝不向控制器发送危险目标；
  4. **J7 掉物状态机与非侵入性校验**：基于 `GraspDriver` 假电机桩测试 `_STATE_HOLDING` 锚点锁定、`slip_drop_rad` 连续鲜帧判滑脱、陈旧帧防误判、且 `_STATE_HOLDING` 输出力矩/增益与开启前逐位一致；
  5. **三类失败补抓状态机路由**：在 Mock 环境下分别注入 `empty_grasp`、`slip`、以及“高度骤降 >35%（碰倒）”三类事件，断言各自走正确的原地 `12 cm` 补抓分支且超 `max_retries` 安全退回不松爪；
  6. **LeRobot 导出与消融脚本 `--selftest`**：验证连续帧与 500 Hz `trace.npz` 插值对齐、首帧零动作过滤、以及两个新增 L5 脚本的 `--selftest`。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线零真机依赖，全部必过）

```bash
set -euo pipefail
PY=/home/knox/miniforge3/envs/rebot/bin/python
VLA_PY=/home/knox/miniforge3/envs/rebot-vla/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS
DEV=$ROOT/reference/reBot-DevArm-Grasp

# 0. 记录 cpp_core / rust_core 执行前摘要（须 0 字节增量）
find "$DEV/cpp_core" "$DEV/rust_core" -type f \( -name '*.hpp' -o -name '*.cpp' -o -name '*.rs' -o -name '*.py' \) \
  | sort | xargs sha256sum > /tmp/task_20261202_01_native_before.sha256

# 1. 语法编译校验（主控 + VLA 服务）
"$PY" -m py_compile \
  "$DEV/drivers/robot/grasp_driver.py" \
  "$DEV/utils/dataset_recorder.py" \
  "$DEV/utils/smolvla_client.py" \
  "$DEV/utils/smolvla_hybrid_flow.py" \
  "$DEV/scripts/main.py" \
  "$DEV/scripts/analysis/export_lerobot_dataset.py" \
  "$DEV/scripts/analysis/smolvla_ablation_report.py"
"$VLA_PY" -m py_compile "$ROOT/tools/smolvla_server.py"

# 2. 架构分层、脚本布局与上游快照逐字节完整性门禁
"$PY" -m unittest -v "$ROOT/tests/test_layering.py" "$ROOT/tests/test_scripts_layout.py"
"$PY" "$ROOT/scripts/verify_sources.py"   # 必须输出 10/10 OK 且退出码 0

# 3. 新增 L5 脚本自检 + VLA 服务进程离线自检
"$PY" "$DEV/scripts/analysis/export_lerobot_dataset.py" --selftest
"$PY" "$DEV/scripts/analysis/smolvla_ablation_report.py" --selftest
HF_HOME=/mnt/rebot/vla_cache/hf HF_ENDPOINT=https://hf-mirror.com "$VLA_PY" "$ROOT/tools/smolvla_server.py" --selftest

# 4. 定向核心回归（安全底线 + 数据录制 + 走廊审计 + 新增混合策略全套）
"$PY" -m pytest -v \
  "$ROOT/tests/test_gripper_safety.py" \
  "$ROOT/tests/test_dataset_recorder.py" \
  "$ROOT/tests/test_place_path_shadow_audit.py" \
  "$ROOT/tests/test_smolvla_hybrid.py"

# 5. 全量离线 pytest 回归（0 failed）
"$PY" -m pytest -q "$ROOT/tests/"

# 6. 零 C++ / 零 Rust 改动硬断言
sha256sum -c --quiet /tmp/task_20261202_01_native_before.sha256 && echo "ZERO_NATIVE_DELTA_OK"
test -z "$($GIT diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/ reference/reBot-DevArm-Grasp/rust_core/)"
```

### 3.2 分阶段有支撑真机灰度与论文实验路线（`Stage A → B → C`）

| 阶段 | 启动命令 / 现场动作 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（数据飞轮采集 + 模型微调 + 无运动影子验证）** | ① 裸跑 `$PY scripts/main.py --global-cam --dataset-log --smolvla-record` 自动采集 60~80 条成功轨迹并导出 LeRobot 数据集；② 用 `$VLA_PY` 在单卡 4060（或云卡 LoRA）微调 `SmolVLA`；③ 启动 `tools/smolvla_server.py` + `--dry-run --smolvla` 做桌面回放影子校验 | 采集前按 `B` 键完成 Ace Pro 2 重借桥；独立支撑在位；`Ctrl+Space` 急停就绪 | ① 零手动遥操作完成 `>=60` 条双相机+7D 状态轨迹采集，无 500 Hz 环掉帧恶化；② 微调后推理服务 `/health` 显存 `< 2.5 GB`、chunk 延迟 `<= 150 ms`；③ `--dry-run` 影子回放可正确拦截人工构造的障碍碰撞样本 |
| **Stage B（有支撑单把分级实机灰度）** | ① 终端 1：`HF_HOME=/mnt/rebot/vla_cache/hf $VLA_PY tools/smolvla_server.py --checkpoint <finetuned> --num-steps 5`；② 终端 2：`$PY scripts/main.py --global-cam --smolvla --log`（依次验证：无障碍单把、前排高水瓶半遮挡、抓起前手动拨偏 4 cm、光滑罐半空轻拨掉物） | 独立支撑在位、手握 `Ctrl+Space` 急停、工作半径内无人 | ① 前排有高水瓶时三态体素护栏成功绕行/拦截，零撞瓶、零磕桌；② 抵近 `12 cm` 平滑移交 S6 精修并稳抓；③ 抓空/拨偏/滑脱时 `J7` 在 `<= 0.1 s` 内截停并触发原地二次补抓成功；④ 500 Hz 录波 `dt P50 ≈ 2.00 ms` 零异常卡顿 |
| **Stage C（论文 4 组阶梯消融实验收口）** | 在统一 3 类桌面工况下各测 `15~20` 把，分别对比：`G1 纯 SmolVLA`、`G2 +体素护栏`、`G3 +腕部 S6 精修`、`G4 +J7 秒级补抓`，随后跑 `$PY scripts/analysis/smolvla_ablation_report.py` 出表出曲线；核验裸跑 `$PY scripts/main.py` 默认逐位不变 | 同上，记录全部 `manifest.json` 与 `trace.npz` | ① 输出完整 4 组消融定量表与 `500 Hz` 滑脱截停/避障曲线；② `smolvla_hybrid.enabled` 在 `default.yaml` 保持 `false`，不擅自更改默认启动行为 |

### 3.3 交付复用清单要求

执行交付时须附完整复用清单表（`复用文件 | 复用函数或常量 | 原行号 | 本单改动说明`），至少包含：
- `utils/dataset_recorder.py`（`DatasetRecorder`、`DatasetLogConfig`、`parse_dataset_log_config`，L39-330，原文件增量扩展连续双视角轨迹帧）；
- `drivers/robot/grasp_driver.py`（`_STATE_HOLDING`、`_gripper_state_fresh`、`_read_gripper_state_cached`，L1622-1635，不改控制律仅增 `J7` 只读掉物监测）；
- `utils/corridor_audit.py`（`PlanningTriStateGrid`、`build_planning_tristate_grid`、`audit_trajectory_corridor`，L31-74, L541，零改内核直接复用）；
- `utils/base_frame_grasp.py`（`fingertip_floor_drop_m`、`palm_housing_floor_drop_m`，L1387-1418，底板硬下界直接复用）；
- `utils/visual_servo.py` & `utils/grasp_retry.py` & `utils/grasp_retry_exec.py`（`run_visual_servo` L1668、`RetryConfig`/`RetryState` L18-40、`cap_retry_offset` L166）；
- `utils/http_ui_base.py`（`LocalThreadingHTTPServer`、`send_json`，L15-45，对齐回环 HTTP 安全约定）；
- `cpp_core/include/{ik_planner_core,rt_loop_core}.hpp`（`IkPlannerCore` 与 `RtLoopCore`，零改直接复用）。
