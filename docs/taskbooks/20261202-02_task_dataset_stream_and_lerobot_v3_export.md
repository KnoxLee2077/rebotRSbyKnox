# 任务书 `20261202-02`（Rev.1）：连续双视角流式数据采集（`--dataset-stream`）与 LeRobot v3.0 离线导出

> **Rev.1（源码交叉复核修订）**：已实核 `orbbec_gemini2.py`、`live_ui.py`、`live_loop.py`、`place_teach_flow.py`、`rt_backend.py`、`test_scripts_layout.py` 及 `lerobot 0.6.2` 源码契约，原地修补 6 项 P0/P1 执行隐患（`ThreadedWristCamTap` 延迟启动+`warm_up`+全透传+断连异常传播、`LeRobotDataset` `int fps`/双图特征一致性/`video_backend="pyav"`/`parallel_encoding=False`、真实阶段词表 `c2_retarget`/`close_gripper`、慢速柔刹锚点累积位移过滤、在线 `q_cmd` 查表来源、以及 `test_scripts_layout.py` 硬编码计数 `18→19` 与 `__file__` AST 深度铁律）。
>
> 本任务书从 [20261202-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261202-01_task_smolvla_hybrid_avoidance_and_recovery.md) 的 `T2` 独立拆出先行落地，作为所有后续 VLA（含模式 A 局部近区 VLA 与 IEEE 抓插论文全流程策略）共享的数据飞轮底座。**纯离线/旁路采集，不依赖 `smolvla_server`、不依赖 `jaw_margin_m`/`camera_bracket` 标定、零改动任何运动控制律。**

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息与本机环境基线

| 项 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 基线 Commit | `68f24f7`（`feat/cpp-rt-core`；**注**：当前工作区含今日未提交的 D2/N4/N6/Batch3 改动，故本单原生零改动门禁以执行前后 `sha256sum` 快照为准，严禁混改无关脏文件） |
| 主控强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（禁止使用裸 `python3`） |
| 独立 VLA / 导出环境 | `/home/knox/miniforge3/envs/rebot-vla/bin/python`（`Python 3.12.16` + `torch 2.11.0` + `lerobot 0.6.2`，`CODEBASE_VERSION="v3.0"`，待 T1 补装 `lerobot[dataset]`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 磁盘与隔离路径 | `/mnt/rebot/rebotRS/datasets/grasp_episodes/`（`.gitignore` 第 16 行已忽略 `/datasets/`，`/mnt/rebot` 剩余 `~190 GB`） |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)、[20261201-04 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261201-04_task_dataset_log_recorder.md) |

### 0.2 架构与语言边界裁决

1. **零新增 C++ / 零新增 Rust / 零新增 `utils/` 模块**：
   - 本单**零修改 `cpp_core/`、`rust_core/`、`drivers/camera/orbbec_gemini2.py`**（执行前后 `sha256sum` 零增量为硬门禁），完全遵守 [ARCHITECTURE.md §3/§3b](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L55-L86)「C++/Rust 准入六条」。
   - 直接零改动复用 C++ `RtLoopCore` 的无锁 500 Hz 关节环查表接口 [bindings_rt.cpp#L459-L466](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L459-L466) `lookup_q_meas(t_mono)`（`CLOCK_MONOTONIC` 与 Python `time.monotonic()` / `time.perf_counter()` 同源，见 [rt_loop_core.cpp#L28-L32](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L28-L32)）。
   - 直接复用 [dataset_recorder.py#L514-L560](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L514-L560) 既有的 `push_demo_frame` + `_demo_q` + `demo_frames/` + `demo_trajectory.npz` 通道，**禁止另建平行 `push_stream_frame` 通道或第二套落盘格式**。
2. **双环境隔离与“无损母带 + 灵活切片导出”解耦**：
   - **`rebot` 主控环境只写无损原始母带**（`demo_frames/*.jpg` + `demo_trajectory.npz` + `trace.npz` + `manifest.json`），**严禁向 `rebot` 安装 `lerobot / datasets / pyarrow / av / transformers`**。
   - **`rebot-vla` 隔离环境补装 `lerobot[dataset]`**（官方依赖：`datasets<5.0.0,>=4.8.0`、`pandas`、`pyarrow`、`av`、`torchcodec`、`jsonlines`），由 L5 离线脚本 `scripts/analysis/export_lerobot_dataset.py` 调官方 `LeRobotDataset.create / add_frame / save_episode / finalize` 写出标准 **LeRobot v3.0** 数据集。
   - **母带全阶段采集、导出端按需切片与映射动作空间**：录制端完整记录整把过程并为每帧标注 `phase`（如 `ready / j1_aim / to_pregrasp_ptp / c2_retarget_armed / c2_retarget_applied / visual_servo / descend / close_gripper / post_grasp_lift / return_ready / teach / replay_fwd / exit`）；导出端通过 `--phases` 既可只切 `visual_servo,descend,c2_retarget,close_gripper` 给模式 A，也可整把导出给全流程抓插论文；并通过 `--action-mode abs_joint | delta_joint` 从同一批母带零成本切换绝对/相对动作表示。
3. **L0~L5 架构分层与登记三件套**：
   - **L2**：原地扩展 [utils/dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py)（新增 `ThreadedWristCamTap`、`EpisodeStreamSampler`，仅依赖 stdlib + NumPy + cv2，通过回调/鸭子类型解耦，**零 L3/L4 import**）；原地扩展 [drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py)（仅增只读 `get_gripper_position()` / `get_gripper_snapshot()`）。
   - **L4**：原地扩展 [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py)、[utils/live_loop.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_loop.py)、[utils/place_teach_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py) 及最小化修改 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)（当前 `1006` 行，仅增 2 个 CLI 参数并在 `main.py` 校验联用、在 `live_ui.py` 解析配置，严控增幅 `<=12` 行）。
   - **L5**：新增 `reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py` 与 `tests/test_dataset_stream_export.py`；同步登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L41)（标题计数 `18 个 -> 19 个` + 表项）、[tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37) `ANALYSIS` 集合及 [L151](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L150-L152) 计数 `"analysis": 18 -> 19`、[docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L88-L113) 开关表、[scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L284) `ALLOWED_LOCAL_MODS`（`config/default.yaml`、`scripts/main.py`、`drivers/robot/grasp_driver.py`）与 [docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)；**严禁新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`**。

### 0.3 严禁触碰清单、电机安全边界与默认回退边界

1. **⛔ 严禁触碰清单**：
   - 严禁修改 `cpp_core/`、`rust_core/`、10 个上游锁定快照（`graspnet_camera_demo.py` 等）、[drivers/camera/orbbec_gemini2.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py)、`utils/estop.py`、`utils/safe_exit.py`、`utils/teach_lock.py`、`utils/grasp_flow.py` 控制逻辑、`tests/test_gripper_safety.py` 既有断言；
   - 严禁触碰 [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1464-L1642) 的 `gripper_tick`、`_STATE_CLOSING`、`_STATE_HOLDING` 与四道防失零护栏，严禁在读状态时发起任何 CAN SDO/总线轮询或回退伪造 `0.0`；
   - 严禁污染 `yolo.custom_classes` 或修改 `config/default.yaml` 既有抓取/放置/夹爪生产参数；严禁向 `rebot` 环境安装任何 VLA 依赖包。
2. **⛔ 默认关闭与上电前 fail-closed 边界**：
   - `config/default.yaml` `dataset_log` 新增 `stream_fps: 0.0`、`stream_save_depth: false`、`stream_jpeg_quality: 85`（默认关闭）。未传 `--dataset-stream` 且 `stream_fps == 0.0` 时，**`cam` 不做任何代理包裹，`main.py` 与既有 `--dataset-log` 路径逐位不变**；
   - `--dataset-stream` 或 `--dataset-stream-fps` 未与 `--dataset-log` 联用时，**上电前 `parser.error` `exit 2` fail-closed**；`--dataset-log` 与 `--dry-run`/`--stop`/`--teach` 互斥保持不变（兼容 `--no-estop` 与既有单测 [test_dataset_recorder.py#L132-L135](file:///mnt/rebot/rebotRS/tests/test_dataset_recorder.py#L132-L135)）；
   - `stream_fps` 为 `bool`、`NaN/Inf`、`< 0` 或 `> 60.0`，`stream_jpeg_quality` 非 `int` 或超出 `[50, 100]`，`stream_save_depth` 非 `bool` 时，上电前抛 `ValueError` 拒绝启动。
3. **⛔ 运行时零阻塞与安全退场铁律**：
   - 本任务不改变任何运动轨迹、底板硬下界（`fingertip_floor_drop_m`/`palm_housing_floor_drop_m`）、`EStopAbort`、`_estop_ctx` 或 `_trace_mark` 安全链路；
   - 流式采样回调内任何异常必须局部捕获降级，**绝不可向相机/运动/急停线程抛异常，队列满只丢帧计入 `dropped_frames` 绝不阻塞**；
   - 退场严格维持 [live_ui.py#L752-L779](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L752-L779) 顺序：**先 `safe_exit` 折叠下电 → 再停止采样与限时 `dataset_recorder.close(flush_timeout_s)` → 最后 `cam.close()`**（`ThreadedWristCamTap.close()` 须先 join 抓帧线程再关底层相机）。

---

## 一、现状痛点与量化依据

### 1.1 现状痛点清单

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 `rebot-vla` 缺少 `lerobot[dataset]` 扩展，无法写出标准 LeRobot v3.0 数据集 | 本机实测 `/home/knox/miniforge3/envs/rebot-vla/bin/python -c "import lerobot.datasets"` 报 `ImportError: 'datasets' is required`；实读 `lerobot 0.6.2` `dataset_metadata.py:61` 确认 `CODEBASE_VERSION = "v3.0"`、`extra == "dataset"` 需 `datasets/pandas/pyarrow/av/torchcodec/jsonlines` | **T1, T5** |
| **P2** | 🔴 正常 `G` 键抓取仅录 3~5 张静态关键帧，无运动全程连续双视角视频流 | [live_loop.py#L421-L503](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_loop.py#L421-L503) 与 [side_session.py#L1802-L1967](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1802-L1967) 仅调 `push_keyframe` 存 `ready/pre_close/post_lift/global_*`；主线程在 `_pregrasp_ptp`/`grasp`/`planBlendedLiftReturn` 期间阻塞，中间视觉帧全部空白 | **T2, T4** |
| **P3** | 🔴 `OrbbecGemini2Camera.get_frame()` 无线程锁，朴素“后台录像线程”会与 60 Hz 持续观测 / S6 抢帧崩溃 | 实读 [orbbec_gemini2.py#L549-L622](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L549-L622)：`get_frame()`/`get_latest_frame()` 无锁直调 `self._pipeline.wait_for_frames(...)` 并直接写 `self.last_frame_meta`；[continuous_obs.py#L807-L809](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L807-L809) 运动中 60 Hz 调 `get_latest_frame()` 依赖 `last_frame_meta` 一致性 | **T2, T4** |
| **P4** | 🔴 `GraspDriver` 缺只读夹爪位置读取接口，导致 `place_teach_flow` 连续录制实为 `grip_pos=NaN` 且全局相机调用名写错为 `None` | 实核 [grasp_driver.py#L290](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L290) 与 [L1501](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1501) 仅有 `_last_gripper_state` 无 `get_gripper_position()`；[place_teach_flow.py#L750](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L750)/[L841](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L841) 静默回退 `None`，且 [L837](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L837) 误调不存在的 `global_cam_session.get_latest_frame()`（真 API 为 [global_cam_flow.py#L510](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L510) `session.cam.latest()`），且 [L716](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L716) 未传 `trace_dump_fn` | **T3** |
| **P5** | 🔴 尚无离线对齐、静止帧过滤、阶段切片与 LeRobot v3.0 导出工具及回归测试 | `dataset_recorder.py` 已有 `demo_trajectory.npz` 与 `trace.npz`，但缺将 `15 Hz` 双相机帧与 500 Hz `q_meas/q_cmd/grip_*` 对齐、剔除静止 no-op 帧、按 `--phases` 切分并导出 LeRobot v3.0 的脚本与双环境自检 | **T5, T6** |

### 1.2 单生产者无锁竞争流式录制与双环境导出架构图

```text
  [rebot 主控进程 — 零 VLA 依赖，零改 orbbec_gemini2.py]

  OrbbecGemini2Camera (SDK Pipeline)
         │  (仅此 1 条后台线程独占 wait_for_frames，零并发抢帧)
         ▼
  ThreadedWristCamTap (L2 dataset_recorder.py，仅 --dataset-stream 开启)
     ├──► get_frame() / get_latest_frame() ──► live_loop / S6 / continuous_obs (按 seq 拿最新帧 + 同帧 last_frame_meta)
     │
     └──► on_frame(15 Hz 节流) ──► EpisodeStreamSampler
             ├── t_mono = meta["t_mono_arrival"]
             ├── q_meas = grasp_driver._rt_core.lookup_q_meas(t_mono)   [500 Hz C++ 无锁环精准插值，零漂移]
             ├── grip   = grasp_driver.get_gripper_snapshot()           [只读缓存 pos/target/state，零 CAN 通信]
             ├── global = global_cam_session.cam.latest(max_age_s=0.5)  [Ace Pro 2 自带后台线程缓存]
             ├── phase  = ui_ka.stage / phase_getter()                  [与 _trace_mark 阶段边界自动同步]
             ▼
          DatasetRecorder.push_demo_frame(...)  ──► _demo_q (有界队列，满只丢帧不阻塞)
             ▼  (后台 writer 线程异步落盘 + 原子 rename)
          datasets/grasp_episodes/<YYYYMMDD>/ep_xxx/
             ├── manifest.json            (元信息 + 标定指纹 + 质检 + demo_frame_count)
             ├── frames/                  (既有 3~5 张静态关键帧 PNG+NPZ，100% 兼容保留)
             ├── trace.npz                (既有 500 Hz q_meas/q_cmd/qd_cmd/tau_meas/grip_*/marks)
             ├── demo_frames/             (wrist_0000.jpg, global_0000.jpg, 可选 wrist_0000_depth.png)
             └── demo_trajectory.npz      (t_mono, q_meas, q_cmd, grip_pos, grip_target, grip_state, phase, ...)

                                   │  (离线批处理，不连真机)
                                   ▼
  [rebot-vla 隔离进程 — scripts/analysis/export_lerobot_dataset.py]
     ├── 读取 manifest.json + demo_trajectory.npz + trace.npz（优先用 500 Hz trace 二次精准插值对齐）
     ├── 按 --only-ok / --task-modes / --phases（如 visual_servo,descend,c2_retarget,close_gripper 或全阶段）切片
     ├── 锚点累积位移过滤静止 no-op 帧（保留慢速柔刹连续位移与夹爪切换瞬间）
     ├── 构造 7D observation.state=[q1..6, grip_pos] 与 7D action（--action-mode abs_joint | delta_joint）
     └── 调用官方 LeRobotDataset.create / add_frame / save_episode / finalize ──► 标准 LeRobot v3.0 (Parquet + MP4)
```

---

## 二、分项实施规范（`T1 ~ T6`）

### `T1`：`rebot-vla` 隔离环境补装 `lerobot[dataset]` 与依赖验真（`~0 行业务代码`）

- **操作范围**：仅操作 `/home/knox/miniforge3/envs/rebot-vla`（**严禁改动 `/home/knox/miniforge3/envs/rebot`**）。
- **具体步骤**：
  1. 在 `rebot-vla` 中安装与既有 `lerobot==0.6.2` 匹配的 `dataset` 扩展（不升级 `torch` 破坏 CUDA 13.0）：
     ```bash
     /home/knox/miniforge3/envs/rebot-vla/bin/python -m pip install --no-deps --dry-run "lerobot[dataset]==0.6.2" || true
     /home/knox/miniforge3/envs/rebot-vla/bin/python -m pip install "lerobot[dataset]==0.6.2"
     ```
     （若拉取 `torchcodec` 与当前 `torch 2.11.0+cu130` 版本冲突，优先显式补齐 `datasets>=4.8.0,<5.0.0 pandas>=2.0,<3.0 pyarrow>=21.0,<30.0 av jsonlines` 并验证 `video_backend="pyav"` 下 `LeRobotDataset.create/add_frame/save_episode/finalize` 与读取回放全通。）
  2. 验真命令：
     - `rebot-vla`：`python -c "import torch, lerobot; from lerobot.datasets.lerobot_dataset import LeRobotDataset; from lerobot.datasets.dataset_metadata import CODEBASE_VERSION; print(torch.__version__, torch.cuda.is_available(), lerobot.__version__, CODEBASE_VERSION)"` 必须输出 `v3.0` 且 `cuda=True`；
     - `rebot`：`python -c "import importlib.util; assert importlib.util.find_spec('lerobot') is None"` 确认主控环境零污染。

---

### `T2`：L2 `utils/dataset_recorder.py` 原地扩展流式配置、单生产者防抢帧代理与采样器（`~160 行`）

- **目标文件**：L2 [utils/dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L38-L127)、[L514-L560](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L514-L560)、[L728-L785](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L728-L785)、[L1004-L1042](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L1004-L1042)（**0 新增 `utils/` 文件**，仅依赖 stdlib + NumPy + cv2）。
- **具体改动**：
  1. **扩展 `DatasetLogConfig` 与 `parse_dataset_log_config(...)`**（全部带向后兼容默认值，不破坏 [test_dataset_recorder.py#L66-L97](file:///mnt/rebot/rebotRS/tests/test_dataset_recorder.py#L66-L97) 既有契约）：
     - 新增字段：`stream_fps: float = 0.0`（`0.0` 表示关闭连续流，范围 `[0.0, 60.0]`）、`stream_save_depth: bool = False`（默认不写连续 16-bit PNG 深度以保 15 Hz 磁盘余量；显式 `true` 可开）、`stream_jpeg_quality: int = 85`（`int` 范围 `[50, 100]`）；
     - `parse_dataset_log_config(raw, *, cli_enabled=False, cli_dir=None, cli_stream=False, cli_stream_fps=None)`：
       - 若 `cli_stream_fps is not None`：按有限数检验须在 `(0.0, 60.0]`，并生效为 `stream_fps`；
       - 若 `cli_stream` 为 `True` 且未指定 `cli_stream_fps` 且配置 `stream_fps == 0.0`：采用默认 `15.0` Hz；
       - `bool` 冒充 `int`/`float`、`NaN/Inf`、越界一律抛 `ValueError` fail-closed。
  2. **原地向后兼容扩展 `push_demo_frame(...)` 与 `demo_trajectory.npz` 写盘**：
     - 保留现有全部参数签名与默认值不变，增量追加可选关键字参数：
       - `q_cmd: Optional[np.ndarray] = None`
       - `grip_target: Optional[float] = None`
       - `grip_state: str = ""`
       - `t_cam_mono: Optional[float] = None`
       - `t_q_mono: Optional[float] = None`
     - `_write_demo_frame`（[L745](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L745)）使用 `self.config.stream_jpeg_quality`；当 `depth` 非 `None` 时照常写 `wrist_XXXX_depth.png`（是否传入由采样器按 `stream_save_depth` 控制，保证既有 `place_teach_flow` 与 `DemoFrameStreamTests` 行为 100% 不变）；
     - `_handle_end`（[L1028-L1041](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L1028-L1041)）在 `demo_trajectory.npz` 中增量保存 `q_cmd`（`(N, q_dim)` float64，缺失填 `NaN`）、`grip_target`（`(N,)` float64）、`grip_state`（字符串数组）、`t_cam_mono`、`t_q_mono`、`dt_cam_q_ms`；原有键（`t_mono, q_meas, qd_meas, tcp_mat4, T_cam2base, grip_pos, gripper_open, phase, wrist_files, depth_files, global_files`）逐名逐型保留。
  3. **新增 L2 单生产者防抢帧代理 `ThreadedWristCamTap`**（不修改 `orbbec_gemini2.py`）：
     - 构造：`ThreadedWristCamTap(cam, *, poll_timeout_s=0.5)` **不在 `__init__` 提前拉起抓帧线程**（兼容 `live_ui.py:1125-1208` 先 `make_camera` 再 `set_align_mode`/`set_frame_sync`/`set_depth_filters`，最后在 `main.py:823` 才调 `cam.open()` 的生命周期）；
     - `open(self)`：先调 `self._cam.open()`，再启动单一守护抓帧线程 `_start_worker_if_needed()`；若离线测试直接传入已就绪假相机未调 `open()`，则在首次 `get_frame()`/`get_latest_frame()` 时当 `getattr(self._cam, "_pipeline", True) is not None` 惰性拉起抓帧线程；
     - `warm_up(self, n_frames: int = 20)`：通过自身 `self.get_frame()` 排空早期曝光帧并同步刷新 `self.last_frame_meta`，确保 `main.py:825` `inspect_opened_camera` 读到真实 `color_shape`/`depth_shape` 且零并发抢 `wait_for_frames`；
     - 抓帧线程独占调用 `cam.get_latest_frame()`（若不存在则回退 `cam.get_frame()`），抓取完成后在 `threading.Condition` 下原子更新 `(seq, color_bgr, depth_mm, meta_copy, t_mono)` 并广播唤醒；若底层抛出 `CameraFrameError`（[base.py#L18](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/base.py#L18) 连续 60 帧断连保护）等致命异常，锁存 `_fatal_exc` 并唤醒等待线程原样向上抛出，严禁吞掉硬件断连告警；
     - `get_frame()` / `get_latest_frame(max_drain=16, stale_wait_s=0.002)`：优先检查 `_fatal_exc` 并抛出，等待 `seq > last_served_seq`（超时 `poll_timeout_s` 返回 `(None, None)`），将当前帧对应的 `meta_copy` 赋给 `self.last_frame_meta`，返回 `(color_bgr, depth_mm)`——确保 `live_loop`、S6 与 60 Hz `continuous_obs` 每次拿到**不重复、不抢锁、时间戳严格匹配**的真帧；
     - `set_tap(callback: Optional[Callable[[np.ndarray, Optional[np.ndarray], dict[str, Any], float], None]])`：支持按回合动态挂接/卸载旁路回调，回调内异常一律捕获并限频打印，绝不打断抓帧线程；
     - 实现 `__getattr__(self, name)` 透明透传底层相机其余全部属性与方法（覆盖 `K, D, device_name, align_mode, active_align_mode, actual_color_profile, actual_depth_profile, depth_filters_active, set_align_mode, set_frame_sync, set_sdk_distortion, set_depth_filters, setup_aruco, detect_aruco, draw_aruco` 等）；`close()` 先置停止标志、唤醒等待线程并 `join(timeout=1.5)` 抓帧线程，再调 `cam.close()`。
  4. **新增 L2 节流采样器 `EpisodeStreamSampler`**：
     - 绑定 `(recorder, episode_id, fps, *, save_depth=False, read_robot_fn, read_global_fn, read_phase_fn)`；
     - 在 `on_frame(color_bgr, depth_mm, meta, t_mono)` 中按 `1.0 / fps` 单调节流（首帧即采），通过回调读取 `(q_meas, q_cmd, qd_meas, grip_pos, grip_target, grip_state, t_q_mono)`、全局图 `global_bgr`、当前阶段 `phase`，调用 `recorder.push_demo_frame(...)`；维护统计 `pushed_frames` / `skipped_throttle` / `errors`。

---

### `T3`：L2 `grasp_driver.py` 只读夹爪快照 + 修复 `place_teach_flow.py` 两处静默空值（`~35 行`）

- **目标文件**：
  - L2 [drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1774-L1787)
  - L4 [utils/place_teach_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L715-L756)、[L830-L857](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L830-L857)
- **具体改动**：
  1. 在 `GraspDriver` 末尾（`get_tcp_pose` 附近，**严禁触碰 `gripper_tick` / `_STATE_HOLDING` / `_STATE_CLOSING` / 四道护栏**）新增两个纯内存只读方法（零 CAN 通信、绝不抛异常、无反馈返回 `None` 绝不伪造 `0.0`）：
     - `get_gripper_position(self) -> Optional[float]`：读取 `self._last_gripper_state`，若非 `None` 返回 `float(gs[0])`，否则返回 `None`；
     - `get_gripper_snapshot(self) -> dict[str, Any]`：返回 `{"pos": Optional[float], "vel": Optional[float], "torq": Optional[float], "target_pos": Optional[float], "state": str, "fresh": bool}`。
  2. 修复 [place_teach_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py) 两处既有录制空值问题：
     - 在 `begin_episode` 前记录 `ep_start_mono = time.monotonic()`；`_finish_ep`（[L710-L725](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L710-L725)）调用 `dataset_recorder.end_episode(...)` 时追加 `trace_dump_fn`（当 `getattr(getattr(grasp_driver, "_trace", None), "enabled", False)` 为真时调用 `tr.dump(dst, since_t_mono=ep_start_mono)` 截存本回合 500 Hz `trace.npz`）；
     - 抽取局部 helper 读取兼容全局相机（优先 `global_cam_session.cam.latest(max_age_s=0.5)[0]`，保留旧 `get_latest_frame` 鸭子兼容供已有测试桩通过）与 `grasp_driver.get_gripper_snapshot()`；
     - 在 `_exec_q_path`（[L734-L755](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L734-L755)）与 `teach` 采样循环（[L830-L856](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_teach_flow.py#L830-L856)）统一传入 `global_bgr`、`grip_pos`、`grip_target`、`grip_state`。

---

### `T4`：L4 `config/default.yaml`、`main.py`、`live_ui.py`、`live_loop.py` 接线（`~130 行`）

- **目标文件**：
  - [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1106-L1115)
  - [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L429-L443)、[L531-L542](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L531-L542)（严控净增 `<= 12` 行）
  - [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L817-L858)、[L1200-L1226](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L1200-L1226)
  - [utils/live_loop.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_loop.py#L377-L595)
- **具体改动**：
  1. `config/default.yaml` `dataset_log:` 段追加 3 个默认关闭键：
     ```yaml
       stream_fps: 0.0
       stream_save_depth: false
       stream_jpeg_quality: 85
     ```
  2. `scripts/main.py`：
     - `parse_args()` 新增 `--dataset-stream`（`action="store_true"`）与 `--dataset-stream-fps`（`type=float, default=None, metavar="HZ"`）；
     - `_apply_launch_profile()` 校验：`--dataset-stream` 或 `--dataset-stream-fps` 必须搭配 `--dataset-log`（若传 `--dataset-stream-fps` 则自动置 `args.dataset_stream = True`，但仍必须搭配 `--dataset-log`），否则 `parser.error(...)` `exit 2` fail-closed。
  3. `utils/live_ui.py` `prepare_live_startup(...)`：
     - 向 `parse_dataset_log_config(...)` 透传 `cli_stream=bool(getattr(args, "dataset_stream", False))`、`cli_stream_fps=getattr(args, "dataset_stream_fps", None)`；
     - 在 `prepare_live_startup` 尾部（[L1208](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L1208) 之后，即 `cam = ops.make_camera(cfg)` 及 `set_align_mode`/`set_frame_sync`/`set_depth_filters` 全部完成之后、`return` 之前），仅当 `dataset_recorder is not None and dataset_recorder.enabled and dataset_log_cfg.stream_fps > 0.0` 时用 `ThreadedWristCamTap(cam)` 包裹 `cam` 并打印 `[Dataset] continuous stream tap active: {stream_fps:.1f} Hz (depth={save_depth})`；未开启时 `cam` 原对象不变。
  4. `utils/live_loop.py` `run_single_grasp_round(...)`（[L377-L595](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_loop.py#L377-L595)）：
     - 在 `begin_episode` 成功时记录 `ep_start_mono = time.monotonic()`；若 `dataset_recorder.config.stream_fps > 0.0` 且 `hasattr(cam, "set_tap")`：
       - 构建 `EpisodeStreamSampler`，回调 `read_robot_fn(t_cam_mono)`：
         - `q_meas`：优先查 `grasp_driver._rt_core.lookup_q_meas(t_cam_mono)`（当 `_rt_core` 存在且返回非 `None` 时 `t_q_mono = t_cam_mono`，实现 0 ms 理论偏差对齐），否则回退 `_read_q()`；
         - `q_cmd`：优先调 `controller._smooth_stream.eval_state_at(t_cam_mono)` 取首元素 `q`（[rt_backend.py#L112-L115](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L112-L115)，无锁解析求值，兼容 Python `SetpointStream` / C++ `RtStreamFacade`），为 `None` 或异常时回退 `np.asarray(controller._q_target[:6], dtype=np.float64)`；
         - 同步调用 `grasp_driver.get_gripper_snapshot()` 读取只读夹爪 `pos` / `target_pos` / `state`；
       - `read_global_fn()` 调 `global_cam_session.cam.latest(max_age_s=0.5)[0]`（仅当 `save_global_cam` 且 `global_cam_session` 存在）；
       - `read_phase_fn()` 返回 `str(ui_ka.stage or "ready")`（因 [grasp_flow.py#L374](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L374) `_trace_mark` 已实时刷新 `_safe_exit_mod._ui_stage_hook -> ui_ka.stage`，**零改动 `grasp_flow.py` 即可自动获得 `j1_aim / to_pregrasp_ptp / c2_retarget_armed / c2_retarget_applied / visual_servo / descend / close_gripper / post_grasp_lift / return_ready` 逐帧阶段标签**）；
       - 在 `try ... finally` 中挂载/卸载 `cam.set_tap(sampler.on_frame)` → `cam.set_tap(None)`，保证异常/急停/退出时零残留；若回合早退导致 `trace_src is None` 且 `grasp_driver._trace.enabled` 为真，向 `end_episode` 传递兜底 `trace_dump_fn`（`since_t_mono=ep_start_mono`），并将 `{"stream_fps": ..., "stream_pushed": sampler.pushed_frames, "stream_errors": sampler.errors}` 写入 `end_episode(..., notes=...)`。

---

### `T5`：L5 离线对齐与 LeRobot v3.0 导出脚本 `scripts/analysis/export_lerobot_dataset.py`（`~300 行`）

- **目标文件**：新增 L5 `reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py`（支持 `--selftest`）。
- **路径导入规范（受 [test_scripts_layout.py#L160-L209](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L160-L209) AST 门禁约束）**：
  - 脚本顶部路径固定写 `DEVARM = Path(__file__).resolve().parents[2]`（`REPO_ROOT = DEVARM.parents[1]`），**严禁出现含 `__file__` 的 `.parent` 链或 `parents[4]`**。
- **核心设计（双环境可执行 + 100% 离线确定性）**：
  1. **纯 Python/NumPy/cv2 核心函数（`rebot` 与 `rebot-vla` 均可直接运行）**：
     - `discover_episodes(input_dir, *, only_ok=True, task_modes=None)`：递归扫描 `manifest.json`，严格跳过 `*.partial` 目录，仅保留含 `demo_trajectory.npz` 且 `demo_frame_count >= 2` 的有效回合；
     - `align_episode_frames(ep_dir, *, phases=None, action_mode="abs_joint", noop_joint_rad=0.003, noop_grip_rad=0.02, max_trace_dt_ms=50.0, require_global=False, task_template="grasp {target_class}")`：
       - **500 Hz 二次精准对齐**：若回合存在 `trace.npz`（[motion_trace.py#L33-L40](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/motion_trace.py#L33-L40) 含 `t, q_meas_0..5, q_cmd_0..5, grip_pos, grip_target, grip_state`）且 `t_mono` 落入 `[t[0] - max_trace_dt, t[-1] + max_trace_dt]`，用线性插值（`np.interp`）提取每帧精确 500 Hz `q_meas` / `q_cmd` / `grip_pos` / `grip_target`；否则回退 `demo_trajectory.npz` 自带快照；若仍存在 `NaN`（关节或夹爪缺失）则记录跳过原因并丢弃该坏帧（fail-closed 不写 `NaN` 进训练集）；
       - **阶段切片**：`--phases` 非空时仅保留命中指定 `phase` 集合的帧（逗号分隔，前缀匹配 `phase == tok or phase.startswith(tok)`，如 `visual_servo,descend,c2_retarget,close_gripper`）；
       - **OpenVLA 锚点累积位移 no-op 过滤**（先过滤、后配对下一步目标，避免慢速柔刹 `descend` 因单步 `<0.003 rad` 被整段误删）：
         - 凡属切片首帧、切片末帧、`grip_state` 发生跳变、相对上一保留帧 `last_kept` 满足 `max(|q_meas[i] - q_meas[last_kept]|) >= noop_joint_rad` 或 `|grip_pos[i] - grip_pos[last_kept]| >= noop_grip_rad` 者予以保留；其余静止冗余帧丢弃；
       - **7D 状态与动作构造**（在过滤后序列 `k = 0 .. M-1` 上构造，**严禁跨切片读取阶段外下一帧**）：
         - `state[k]` (`float32`, shape `(7,)`) = `[q_meas[k, 0..5], grip_pos[k]]`；
         - 令 `next_q = q_cmd[k+1]`（缺失退 `q_meas[k+1]`），`next_g = grip_target[k+1]`（缺失退 `grip_pos[k+1]`）；对末帧 `k = M-1` 取自身 `[q_cmd[M-1] 或 q_meas[M-1], grip_target[M-1] 或 grip_pos[M-1]]`；
         - `action[k]` (`float32`, shape `(7,)`):
           - `abs_joint`（默认，对齐 `smolvla_base`）：`[next_q[0..5], next_g]`；
           - `delta_joint`：`[next_q[0..5] - q_meas[k, 0..5], next_g]`（夹爪维保留绝对目标角，便于执行端二值滞回触发）；
       - **图像通道与全局分辨率规范**：BGR→RGB `uint8 (H, W, 3)`；支持 `--image-size WxH` / `--image-size 256`（统一 resize 到同宽高；未传时按首个有效样本分辨率统一规范化全数据集相机分辨率）；提供 `--no-global` / `--require-global`：在 `LeRobotDataset.create` 前预扫描确定全局是否启用 `observation.images.global`（一旦启用，缺全局图的帧/回合予以跳过，确保全集每帧特征键集合严格一致）。
  2. **LeRobot v3.0 官方写出器（运行于 `rebot-vla` 环境）**：
     - 惰性导入 `lerobot.datasets.lerobot_dataset.LeRobotDataset`（若在缺少 `lerobot[dataset]` 的环境调用正式导出，打印明确指引命令 `rebot-vla` 退出码 `2` fail-closed）；
     - 严格遵守 `lerobot 0.6.2` 源码契约（[dataset_metadata.py#L789-L854](file:///home/knox/miniforge3/envs/rebot-vla/lib/python3.12/site-packages/lerobot/datasets/dataset_metadata.py#L789-L854)、[feature_utils.py#L253-L369](file:///home/knox/miniforge3/envs/rebot-vla/lib/python3.12/site-packages/lerobot/datasets/feature_utils.py#L253-L369)）：
       - `fps_int = max(1, int(round(fps)))` 传正整数 `int`；
       - `vis_dtype = "image" if args.no_video else "video"`（`--no-video` 时必须为 `"image"`，否则 `create()` 抛 `ValueError`）；
       - `features` 含 `observation.images.wrist`（`shape: (H_w, W_w, 3), names: ["height","width","channels"]`）、可选 `observation.images.global`、`observation.state`（`dtype: "float32", shape: (7,), names: ["j1","j2","j3","j4","j5","j6","gripper"]`）、`action`（`dtype: "float32", shape: (7,)`，同 names）；
       - `ds = LeRobotDataset.create(repo_id=..., root=out_dir, fps=fps_int, robot_type="rebot_arm_rs_6dof", features=features, use_videos=not args.no_video, video_backend="pyav")`
       - 逐帧 `ds.add_frame({..., "task": task_str})` → 每回合 `ds.save_episode(parallel_encoding=False)` → 全部完成后**必须调用 `ds.finalize()`**；
       - 同目录落盘 `export_summary.json`（含 `codebase_version`, `fps`, `action_mode`, `phases`, `include_global`, `episodes_exported`, `episodes_skipped`, `frames_raw`, `frames_after_noop`, `dt_align_p95_ms`, `feature_keys`）。
  3. **双环境 `--selftest`**：
     - 构造 2 条合成回合（含 `manifest.json` + `demo_frames/*.jpg` + `demo_trajectory.npz` + 500 Hz `trace.npz` + 故意插入的静止废帧、慢速柔刹连续小步进段、多 `phase` 标签含 `c2_retarget_applied` 与 `close_gripper` + 1 条 `.partial` 脏目录）；
     - 在 `rebot` 环境下验证发现/过滤 `.partial`/500 Hz 线性插值误差 `<1e-6`/阶段切片/锚点累积 no-op 过滤/`abs_joint` 与 `delta_joint` 精度；
     - 在 `rebot-vla` 环境下**额外执行真实 `LeRobotDataset.create → add_frame → save_episode(parallel_encoding=False) → finalize` → 重新 `LeRobotDataset(repo_id, root=..., video_backend="pyav")` 加载并断言 `meta.codebase_version == "v3.0"`、`len(ds) == expected_frames`、`ds[0]["observation.state"].shape == (7,)` 与 `action.shape == (7,)`**（覆盖默认 MP4 视频模式）。

---

### `T6`：离线全套单测 `tests/test_dataset_stream_export.py` 与变更登记三件套（`~220 行`）

- **目标文件**：
  - 新增 `tests/test_dataset_stream_export.py`（纯离线零真机、零相机、零 GPU、零网络依赖）
  - 同步更新登记三件套：
    - [reference/reBot-DevArm-Grasp/scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L41)（`analysis/` 标题计数 `18 个 -> 19 个` + 表追加 `export_lerobot_dataset.py`）
    - [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37)（`ANALYSIS` 集合追加 `"export_lerobot_dataset.py"` **且 [L151](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L150-L152) 计数 `"analysis": 18 -> 19`**）
    - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L88-L113)（§4 开关矩阵追加 `dataset_log.stream_fps` / CLI `--dataset-stream` 行）
    - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L284)（`ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 中 `config/default.yaml`、`scripts/main.py`、`drivers/robot/grasp_driver.py` 补齐 `20261202-02` 注释）
    - [docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)（交付时更新状态与门禁结果）
- **单测必测覆盖项**：
  1. **配置与 CLI fail-closed**：`default.yaml` 中 `dataset_log.stream_fps == 0.0`；`--dataset-stream` / `--dataset-stream-fps 15` 脱离 `--dataset-log` 时 `parse_args` `exit 2`；非法 `stream_fps`（`True`/`-1`/`NaN`/`61`）、非法 `stream_jpeg_quality`（`49`/`101`/`True`）抛 `ValueError`；裸 `--dataset-log` 不包裹 `cam`（`isinstance(cam, ThreadedWristCamTap)` 为 `False`）；
  2. **`ThreadedWristCamTap` 生命周期、并发与断连契约**：模拟 `make_camera` 后先 `set_align_mode`/`set_depth_filters` 再 `open()` → `warm_up(3)` 的完整生命周期，断言 `__init__` 不抢跑线程、底层 `get_latest_frame()` 仅由单一线程调用（并发计数 max==1）、`detect_aruco` 等属性透明透传、前台拿到的 `color_bgr` 与 `last_frame_meta["seq"]` 100% 匹配不串帧、底层抛 `CameraFrameError` 时前台不吞错、`on_frame` 按 `15 Hz` 节流触发且抛异常不中断抓帧、`close()` 先停止线程再调底层 `close()`；
  3. **`EpisodeStreamSampler` + `lookup_q_meas(t_mono)` 精准对齐与背压**：构造假 `_rt_core.lookup_q_meas`、假 `_smooth_stream.eval_state_at` 与假 `GraspDriver`（验证 `get_gripper_position()` / `get_gripper_snapshot()` 零触碰 `_STATE_HOLDING`、无反馈返回 `None` 不伪造 `0.0`），验证 `demo_trajectory.npz` 完整落盘 `q_meas, q_cmd, grip_pos, grip_target, grip_state, phase, t_cam_mono, t_q_mono` 且队列满仅增 `dropped_frames` 绝不阻塞；
  4. **`place_teach_flow` 静默空值回归**：验证 `global_cam_session.cam.latest()` 与 `get_gripper_position()` + `trace_dump_fn` 在 `T` 键示教路径下能正确落盘非空 `global_0000.jpg`、有限 `grip_pos` 与 `trace.npz`；
  5. **导出器单元测试**：覆盖 `.partial` 跳过、500 Hz `trace.npz` 插值对齐、多 `phase` 切片（含 `c2_retarget` / `close_gripper` 且末帧不越界跨阶段）、锚点累积位移 no-op 过滤（保留慢速柔刹连续小步进与夹爪切换帧）、`abs_joint` vs `delta_joint` 数值精确性、`NaN` 坏帧安全剔除，以及 `export_lerobot_dataset.py --selftest` 子进程退出码 `0`。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线零真机依赖，全部必过）

```bash
set -euo pipefail
PY=/home/knox/miniforge3/envs/rebot/bin/python
VLA_PY=/home/knox/miniforge3/envs/rebot-vla/bin/python
ROOT=/mnt/rebot/rebotRS
DEV=$ROOT/reference/reBot-DevArm-Grasp

# 0. 记录执行前严禁改动资产快照（cpp_core / rust_core / orbbec_gemini2.py 须 0 字节增量）
find "$DEV/cpp_core" "$DEV/rust_core" -type f \( -name '*.hpp' -o -name '*.cpp' -o -name '*.rs' -o -name '*.py' \) \
  | sort | xargs sha256sum > /tmp/task_20261202_02_frozen_before.sha256
sha256sum "$DEV/drivers/camera/orbbec_gemini2.py" >> /tmp/task_20261202_02_frozen_before.sha256

# 1. 语法编译校验（主控 + 导出脚本）
"$PY" -m py_compile \
  "$DEV/drivers/robot/grasp_driver.py" \
  "$DEV/utils/dataset_recorder.py" \
  "$DEV/utils/live_ui.py" \
  "$DEV/utils/live_loop.py" \
  "$DEV/utils/place_teach_flow.py" \
  "$DEV/scripts/main.py" \
  "$DEV/scripts/analysis/export_lerobot_dataset.py"
"$VLA_PY" -m py_compile "$DEV/scripts/analysis/export_lerobot_dataset.py"

# 2. 隔离环境零污染 & LeRobot v3.0 能力断言
"$PY" -c "import importlib.util; assert importlib.util.find_spec('lerobot') is None; print('REBOT_ENV_CLEAN_OK')"
"$VLA_PY" -c "import torch, lerobot; from lerobot.datasets.lerobot_dataset import LeRobotDataset; from lerobot.datasets.dataset_metadata import CODEBASE_VERSION; assert CODEBASE_VERSION == 'v3.0'; print('VLA_ENV_V3_OK', torch.__version__, torch.cuda.is_available(), lerobot.__version__)"

# 3. 架构分层、脚本布局与上游快照逐字节完整性门禁
"$PY" -m unittest -v "$ROOT/tests/test_layering.py" "$ROOT/tests/test_scripts_layout.py"
"$PY" "$ROOT/scripts/verify_sources.py"   # 必须输出 10/10 OK 且退出码 0

# 4. 导出脚本双环境 --selftest（rebot 验数值对齐；rebot-vla 验真实 LeRobotDataset v3.0 读写回环）
"$PY" "$DEV/scripts/analysis/export_lerobot_dataset.py" --selftest
"$VLA_PY" "$DEV/scripts/analysis/export_lerobot_dataset.py" --selftest

# 5. 定向核心回归（夹爪安全底线 + 既有录制契约 + 放置示教 + 新增流式与导出）
"$PY" -m pytest -v \
  "$ROOT/tests/test_gripper_safety.py" \
  "$ROOT/tests/test_dataset_recorder.py" \
  "$ROOT/tests/test_container_place.py" \
  "$ROOT/tests/test_dataset_stream_export.py"

# 6. 全量离线 pytest 回归（0 failed）
"$PY" -m pytest -q "$ROOT/tests/"

# 7. 严禁改动资产零增量硬断言
sha256sum -c --quiet /tmp/task_20261202_02_frozen_before.sha256 && echo "ZERO_NATIVE_AND_CAM_DELTA_OK"
```

### 3.2 分阶段有支撑真机灰度验收（`Stage A → B → C`）

| 阶段 | 启动命令 / 现场动作 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（默认向后兼容核验 + 零抓取冒烟）** | ① 裸跑 `$PY scripts/main.py --dataset-log` 抓 1 把；② 跑 `$PY scripts/main.py --dataset-stream`（故意不带 `--dataset-log`）核验上电前 `exit 2` | 独立支撑在位、`Ctrl+Space` 急停就绪 | ① 裸 `--dataset-log` 仅产原 `frames/` + `trace.npz`（无 `demo_frames/`），未挂载 `ThreadedWristCamTap`，行为与改造前逐位一致；② 缺失 `--dataset-log` 时在相机/电机初始化前立刻 `exit 2` |
| **Stage B（有支撑真机双视角连续流式采数）** | `$PY scripts/main.py --global-cam --dataset-log --dataset-stream`（开局按 `B` 确认全局桥外参），连续执行 `3~5` 把正常 `G` 抓取（若带 `--place-teach` 另测 `1` 把 `T` 键手拖放入） | 独立支撑在位、手握急停、工作半径内无人 | ① `500 Hz` `trace.npz` 运动段 `dt P50 ≈ 2.00 ms`、无新增抖动或丢反馈；② S6 / 60 Hz `continuous_obs` 正常触发无抢帧告警；③ `ep_*/demo_frames/` 连续双视角图清晰、`demo_trajectory.npz` 帧频 `~15 Hz`、无 `NaN` 关节/夹爪、`dt_cam_q_ms P95 < 5 ms`、包含多阶段 `phase` 标签；④ 退出时先完成 `safe_exit` 再打印 `[Dataset] close: completed=True` |
| **Stage C（LeRobot v3.0 导出 + SmolVLA 数据读取冒烟）** | ① 模式 A 切片导出：`$VLA_PY scripts/analysis/export_lerobot_dataset.py --input datasets/grasp_episodes --out datasets/lerobot_v3_modeA --repo-id local/rebot_modeA --phases visual_servo,descend,c2_retarget,close_gripper --action-mode abs_joint`；② 全阶段导出：`--out datasets/lerobot_v3_full --action-mode delta_joint`；③ 在 `rebot-vla` 用 `LeRobotDataset(..., video_backend="pyav")` 加载并喂入 `lerobot/smolvla_base` 跑 1 次前向/loss 冒烟 | 离线纯 GPU，无真机动作 | ① `export_summary.json` 报告 `codebase_version == "v3.0"`、0 坏帧泄漏、锚点静止废帧过滤生效；② `LeRobotDataset` 正常解码双路 MP4 + 7D `observation.state` + 7D `action`；③ `smolvla_base` 吃入真实导出 batch 前向无 shape/dtype 报错 |

### 3.3 交付复用清单要求

执行交付时须附完整复用清单表（`复用文件 | 复用函数或常量 | 原行号 | 本单改动说明`），至少包含：
- `utils/dataset_recorder.py`（`DatasetLogConfig`、`parse_dataset_log_config`、`DatasetRecorder`、`push_demo_frame`、`_write_demo_frame`、`_handle_end`，L38-127, L514-560, L728-785, L1004-1042，原地扩展流式配置与字段并新增 `ThreadedWristCamTap`/`EpisodeStreamSampler`）；
- `drivers/robot/grasp_driver.py`（`_last_gripper_state`、`_target_pos`、`_state`、`_gripper_state_fresh`，L290, L1501, L1774-1787，不动控制律仅增只读夹爪读取方法）；
- `cpp_core/src/bindings_rt.cpp`（`RtLoopCore.lookup_q_meas(t_mono)`，L459-466，零改动直接复用 500 Hz 精准时间对齐）；
- `utils/global_cam_bridge.py` & `utils/global_cam_flow.py`（`GlobalCamera.latest`，L139-144 / L510，零改动直接复用线程安全全局图读取）；
- `utils/grasp_flow.py` & `utils/live_loop.py`（`_trace_mark` / `_ui_stage_hook` / `ui_ka.stage`，`grasp_flow.py:366-386`、`live_loop.py:200-244, 377-595`，零改 `grasp_flow.py` 直接复现阶段标签）；
- `utils/live_ui.py` & `scripts/main.py`（`prepare_live_startup` L782-858, L1200-1226、`shutdown_live_session` L752-779、`parse_args` L531-541，最小扩展 `--dataset-stream` 参数与单生产者代理挂载）；
- `utils/rt_backend.py`（`RtStreamFacade.eval_state_at`，L112-115，零改动复用在线 `q_cmd` 无锁解析求值）；
- `utils/place_teach_flow.py`（L710-756, L830-857，修复 `global_cam_session.cam.latest()`、`grip_target/grip_state` 与 `trace_dump_fn`）；
- `lerobot.datasets.lerobot_dataset.LeRobotDataset`（`lerobot 0.6.2` `create/add_frame/save_episode/finalize`，L475-545, L742-853，隔离在 `rebot-vla` 写出标准 v3.0）。
