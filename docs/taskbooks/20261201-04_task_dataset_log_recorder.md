# 任务书 `20261201-04`（Rev.1）：`main.py --dataset-log` 异步抓取数据集录制器（Phase 1）

> **Rev.1 修订说明**：解决原 `20261201-03` 与手眼标定交接书编号冲突，统一迁移为 **`20261201-04`**；并完整合入全量源码交叉复核的 **16 项修订**（组合 `pre_close` 回调、取消 `mid_flight` 聚焦静止关键帧、物理复制已有 `trace_rel` 与 `servo_src_dir`、双队列防丢 `end/close`、后台计算质检指标、按把缓存标定指纹、解除 `--no-estop` 互斥、明确退场先 `safe_exit` 后 `close`、拆清 Stage A/B/C）。

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息
- **任务书编号**：`20261201-04`（Rev.1；Phase 1 在线采集与原子落盘；Phase 2 清洗/复核/GC 归后续独立任务书）
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线 commit**：`1ee5e1a`（`feat/cpp-rt-core`）
- **强制解释器与 Git 命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁裸 `python3`）
  - Git：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **遵循规范**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[任务书台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)
- **并发工作区提醒**：当前工作区存在 `20261130-03` / `20261201-01` 在途未提交改动（含 `utils/place_scan.py` 尚未登记 `tests/test_layering.py`，以及 `cpp_core/` 在途改动）；执行本单前请在独立干净分支/worktree 或待前序提交落定后实施，并做好 `reference/reBot-DevArm-Grasp/config/calibration/` 备份。

### 0.2 架构与语言边界裁决（C++ / Rust vs Python）
- **C++ / Rust 零改动裁决**：本单 **0 新增 C++、0 新增 Rust**。按 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L58-L70) §3「C++ 准入六条」，图像编码、质量指标计算、文件复制与 JSON 序列化全部在独立后台线程异步执行；主控制/抓取线程仅执行 `< 1 ms` 的 NumPy 深拷贝与入队，远低于 `≥10 ms` 热点门槛且不进入 500 Hz 控制环。
- **L0~L5 分层与登记裁决**：
  - 新增纯 Python 模块 `utils/dataset_recorder.py` 定位于 **L2**（与 [motion_trace.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/motion_trace.py) 同层），仅依赖标准库 + `numpy` + `cv2`（零 import L3/L4 模块），从而允许 L3（`visual_servo`）与 L4（`vlm_flow` / `side_session` / `grasp_flow` / `live_ui` / `main.py`）安全调用且严格满足 `layer(dst) <= layer(src)`，**零新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`**。
  - **登记三件套**：
    1. 同步登记 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L28) L2 成员表；
    2. 同步登记 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L21-L22) `LAYER_MODULES[2]`；
    3. 修改上游白名单文件 `config/default.yaml`、`scripts/main.py` 时，同步在 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L277) 与 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L579) 的 `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 补齐 `20261201-04` 注释说明。
- **既有资产复用边界**：
  - 500 Hz 轨迹录波物理复用 [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1929) 已产出的 `trace_rel`（由 [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L342-L363) 调 [motion_trace.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/motion_trace.py#L251-L304) `MotionTrace.dump` 生成），后台 `shutil.copy2` 物理复制到 `.partial/trace.npz`，避免二次压缩并防止 `Log/` 清理断链；
  - 闭爪前拍照点扩展复用 [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L614-L640) 与 [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1416) `_wrap_obs_pause`，经现有透传链路 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L608) / [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1146) 与 [grasp_retry_exec.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_retry_exec.py#L237-L243) 执行；
  - **零修改 [continuous_obs.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py)**：Phase 1 移除 `mid_flight` 帧，只采集静止关键帧（`ready`、`pre_close`、`post_lift` 及开启全局相机时的 `global_ready`、`global_post`）。

### 0.3 严禁触碰清单与默认回退边界
- **严禁触碰清单**：
  1. 严禁修改 `cpp_core/`、`rust_core/`、`config/rebotarm_rs.yaml`、`config/rs_lift_path.json`、`config/calibration/**`、锁定上游快照文件（`graspnet_camera_demo.py` 等）；
  2. 严禁修改 `utils/continuous_obs.py`（Phase 1 聚焦静止关键帧）；
  3. 严禁修改既有安全红线模块（`utils/estop.py`、`utils/safe_exit.py`、`utils/teach_lock.py`、`drivers/robot/grasp_driver.py`、`tests/test_gripper_safety.py`）；
  4. 严禁修改 `config/default.yaml` 中任何既有生产运动、视觉伺服、夹爪或 `yolo.custom_classes` 参数；
  5. 严禁修改 `scripts/calib/scan_object_360.py`（`datasets/object_scans_360/` 仅作目录约定预留，迁入归后续独立单）。
- **默认关闭与零侵入回退边界**：
  - `config/default.yaml` 新增 `dataset_log.enabled: false`，未传 `--dataset-log` 时整条主链零线程启动、零内存拷贝、零磁盘写入，行为逐位不变；
  - **上电前 fail-closed**：`dataset_log` 非法配置（非数值/bool/NaN/越界）或 `--dataset-log` 与 `--dry-run` / `--stop` / `--teach` 互斥组合、或未带 `--dataset-log` 却传 `--dataset-dir` 时，在连接电机/上电前直接打印清晰错误并 `exit 2`（允许 `--dataset-log` 与 `--no-estop` 联用）；
  - **同步拍帧诚实边界**：`pre_close` 与 `post_lift` 分别在机械臂**静止位**触发 1 次同步 `cam.get_frame()`（约 `16~33 ms`，与既有 `at_grasp.jpg` 耗时同量级，均不在 500 Hz 运动插补环内）；
  - **运行时异常绝对隔离**：有界帧队列满时直接丢帧并递增 `dropped_frames`（**绝不阻塞主线程**）；独立无界控制队列保障 `begin`/`end`/`close` 永不丢失；磁盘满、挂载点丢失、权限/编码异常均只关闭录制器并打印 `[Dataset][WARN]`，**严禁向控制/抓取主链抛任何异常**；
  - **退出安全耦合**：`shutdown_live_session`（[live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L648)）必须**先完成 `safe_exit(...)`**，再调用 `dataset_recorder.close(timeout_s=cfg.flush_timeout_s)` 限时 flush，绝不阻塞安全折叠与断电流程。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 现有调试日志 `Log/` 随时清理，且缺乏独立不可变的数据资产目录与 `.gitignore` 保护 | 根 [.gitignore](file:///mnt/rebot/rebotRS/.gitignore#L14-L17) 已忽略 `/Log/`、`/data/`，但**无 `/datasets/`**；`/mnt/rebot` 挂载盘当前剩 `181 GB`（已用 `55%`），需防未挂载写入空挂载点 | **T1, T2** |
| **P2** | 🔴 现有 `--log` 仅在规划帧调 [_side_write_images](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L169-L187) 存图，且 `pre_close_photo` 仅在 `side_dir` 与 `--log` 同开时创建，`top` 路径与单开录制均拿不到闭爪前帧 | [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L614-L640) 与 [vlm_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py#L1210-L1256) 分散记录报告与 trace，缺组合 `pre_close` 回调、盲区重拍后对齐的 `ready` 帧及统一 `manifest.json` | **T1, T4** |
| **P3** | 🔴 若把成败结果或物体名编进目录名，人工翻标签（`f`）或崩溃残包会导致清单路径全失效；单一队列满帧还会误丢 `end_episode`/`close` 导致 `.partial/` 卡死 | 人工复核翻转 `ok/fail` 不可改目录名；需不可变目录 `ep_YYYYMMDD_HHMMSS_<rand4>` + `.partial/` 原子 `os.replace` + **有界 `_frame_q` 与无界 `_ctrl_q` 分离** | **T1** |
| **P4** | 🟡 隐藏负样本（抬后滑脱仍标 `ok`）与显式失败/急停中断混杂，二次调用 `MotionTrace.dump` 也会重复压缩耗时 | 实测 `20261201-144916_normal.npz` 等 500 Hz 压缩录波仅 **`224~441 KB`/把**，[side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1929) 每把已生成 `trace_rel`；后台 `shutil.copy2` 物理复用即可，并拆分 `failure_code`、`abort_reason` 与 `attempts` | **T1, T4** |
| **P5** | 🟡 盘中按 `B` 键重借桥会实时刷新 `insta360/bridge_extrinsics.npz`；若仅启动时算一次指纹会导致外参版本失真 | 需按 `(path, mtime_ns, size)` 缓存标定指纹并在每次 `begin_episode()` 刷新（同时记 `git_commit`/`git_dirty`）；2026-12-01 铁丝网笔筒实扫证明局部空洞高属高价值样本，质量指标由后台异步计算只作标签不硬剔除 | **T1, T4** |

### 双队列异步落盘状态机示意图

```text
main.py --dataset-log
  ├─ [上电前门禁] parse_dataset_log_config + 互斥(--dry-run/--stop/--teach 与 裸--dataset-dir) + /mnt/rebot 挂载检查
  ▼
每把 G (run_single_grasp_round，1 次 G 按键 = 1 个 episode，重试记入 attempts[])
  ├─ begin_episode() -> 投递至无界 _ctrl_q -> 刷新标定指纹 -> 建 datasets/grasp_episodes/YYYYMMDD/ep_..._.partial/
  ├─ push_keyframe("ready" | "pre_close" | "post_lift" | "global_ready" | "global_post")
  │     └─ 主线程仅 .copy() 深拷贝 (<1ms) -> 有界 _frame_q(maxsize=16)（满则丢帧并 +1 dropped_frames，绝不阻塞）
  │     └─ 后台写盘线程：计算 valid_depth_frac / mask_valid_depth_frac / blur_laplacian_var / dt_cam_q_ms + 写 PNG/NPZ
  ├─ end_episode(...) -> 投递至无界 _ctrl_q（满帧队列下也永不丢失）
  │     ├─ 物理复制 trace_rel -> .partial/trace.npz（~0.3MB，禁用软链；未生成时可选兜底 dump）
  │     ├─ 失败/可疑升级：写 attitude_full.json + 物理复制 servo_src_dir -> .partial/servo/（否则 servo_dir=null）
  │     └─ 写 manifest.json -> os.replace(".partial" -> 正式目录) -> 最佳努力追加 manifests/index.jsonl
  ▼
shutdown_live_session (live_ui.py#L648)
  ├─ 1. 先执行 safe_exit(...) 完成机械臂安全折叠归位与断电
  └─ 2. 再调用 recorder.close(timeout_s=cfg.flush_timeout_s) 限时 flush（绝不阻塞 safe_exit）
```

---

## 二、分项实施规范（`T1..T6`）

### T1（`~300 行`）：新增 L2 异步数据集录制内核 `utils/dataset_recorder.py`
- **新增文件**：[utils/dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py)（L2，仅依赖 stdlib + `numpy` + `cv2`）
- **精确接口与数据契约**：
  1. **配置与路径锚点校验**：
     - `@dataclass(frozen=True) class DatasetLogConfig`：`enabled: bool = False`、`root_dir: str = "../../../datasets/grasp_episodes"`（相对 `project_root`，即 `reference/reBot-DevArm-Grasp` 解析，**严禁相对 `cwd` 解析**）、`queue_maxsize: int = 16`、`flush_timeout_s: float = 3.0`、`min_free_gb: float = 5.0`、`require_mount_root: Optional[str] = "/mnt/rebot"`、`save_global_cam: bool = True`、`upgrade_on_failure: bool = True`、`save_trace: bool = True`。
     - `parse_dataset_log_config(raw: Optional[dict[str, Any]], *, cli_enabled: bool = False, cli_dir: Optional[str] = None) -> DatasetLogConfig`：严格校验非 `bool`/非有限数/越界值（`queue_maxsize in [2, 128]`、`flush_timeout_s in (0, 15]`、`min_free_gb >= 0.5`），非法即抛 `ValueError`（fail-closed）。
  2. **标定指纹缓存与挂载护栏**：
     - `compute_calib_fingerprints(project_root: Path, cfg: dict[str, Any], cache: Optional[dict] = None) -> dict[str, Any]`：按 `(path, mtime_ns, size)` 缓存文件哈希，解析 `hand_eye.npz`（按 `camera.type`）与（若存在）`insta360/bridge_extrinsics.npz` 的 `sha256[:12]`，连同 `calibration.hand_eye_compensation_m`、`calibration.hand_eye_joint_offset_deg`、当前 `git_commit`、`git_dirty: bool` 与配置规范化哈希一并输出；每次 `begin_episode()` 刷新（自动捕捉 `B` 键重借桥更新）；文件缺失记 `null` 不崩溃。
     - `check_storage_ready(target_dir: Path, *, require_mount_root: Optional[str], min_free_gb: float) -> tuple[bool, str]`：检查 `os.path.ismount(require_mount_root)` 与 `shutil.disk_usage >= min_free_gb`；任一不满足返回 `(False, reason)` 并禁用录制。
  3. **双队列架构、不可变目录与原子落盘 `DatasetRecorder`**：
     - 队列拆分为**有界 `_frame_q(maxsize=cfg.queue_maxsize)`** 与**无界 `_ctrl_q(maxsize=0)`**；后台线程优先排空 `_frame_q` 再处理 `_ctrl_q`（处理 `end_episode` 前先排空属于该 `episode_id` 的挂起帧），确保 `end_episode` 与 `close` 哨兵**永远不会因帧堆积被丢弃**。
     - `begin_episode(*, task_mode: str = "grasp", target_class: str = "", extra_meta: Optional[dict] = None) -> Optional[str]`：生成不可变 ID `ep_YYYYMMDD_HHMMSS_<4hex>`，目录 `<resolved_root>/<YYYYMMDD>/<episode_id>.partial/`。
     - `push_keyframe(episode_id: str, tag: str, *, color_bgr: Optional[np.ndarray], depth_mm: Optional[np.ndarray] = None, mask: Optional[np.ndarray] = None, K: Optional[np.ndarray] = None, T_cam2base: Optional[np.ndarray] = None, q_meas: Optional[np.ndarray] = None, q_cmd: Optional[np.ndarray] = None, qd_meas: Optional[np.ndarray] = None, t_cam_mono: Optional[float] = None, t_q_mono: Optional[float] = None, dq_bracket_deg: Optional[float] = None, camera_id: str = "wrist", is_static: bool = True, extra: Optional[dict] = None) -> bool`：
       - 支持静态关键帧 `tag in ("ready", "pre_close", "post_lift", "global_ready", "global_post")`；
       - 主线程**仅做数组深拷贝（`np.array(arr, copy=True)`）与 `_frame_q.put_nowait(...)`**（`< 1 ms`；满则丢弃并累加 `dropped_frames`，绝不阻塞）；
       - 后台写盘线程负责 PNG/NPZ 落盘及计算质检指标：`valid_depth_frac`、`mask_valid_depth_frac`、`blur_laplacian_var`、`dt_cam_q_ms`（仅写入元信息，不做硬剔除）。
     - `end_episode(episode_id: str, *, ok: Optional[bool], failure_code: Optional[str] = None, abort_reason: Optional[str] = None, attempts: Optional[list[dict]] = None, close_info: Optional[dict] = None, attitude_summary: Optional[dict] = None, attitude_full: Optional[dict] = None, trace_src_path: Optional[Path] = None, servo_src_dir: Optional[Path] = None, trace_dump_fn: Optional[Callable[[Path], Optional[Path]]] = None, place_outcome: Optional[dict] = None, notes: Optional[dict] = None) -> None`：
       - **严格分离两字段**：
         - `failure_code` 枚举：`None`（成功）| `"empty_grasp"` | `"no_candidate"` | `"wrap_reject"` | `"target_lost"` | `"slip"` | `"ik_or_plan_fail"` | `"gripper_open_failed"` | `"unknown"`（`ok is False` 且未归类时兜底 `"unknown"`）；
         - `abort_reason` 枚举：`None` | `"estop"` | `"esc"` | `"ctrl_c"` | `"operator_abort"`；
       - 500 Hz 录波：优先通过 `shutil.copy2(trace_src_path, partial_dir / "trace.npz")` 物理复制已有 `trace_rel`（禁止软链）；仅当 `trace_src_path` 缺失且提供了 `trace_dump_fn` 且 `save_trace=True` 时兜底生成；关闭或均缺失时 `manifest.json` 记 `trace_file: null`；
       - 失败/中断升级（`upgrade_on_failure=True` 且 `ok is not True or abort_reason is not None`）：写 `attitude_full.json`，并在 `servo_src_dir` 存在时物理复制至 `.partial/servo/`（记 `servo_dir: "servo"`，否则 `servo_dir: null`）；
       - 写 `manifest.json`（含 `schema_version: "1.0"`、`status: "raw"`、`calib_fingerprints`、`attempts`、每帧自包含 `camera_id`/`K`/`T_cam2base`/质检指标/`dt_cam_q_ms`、`dropped_frames`、`task_mode`、`place_outcome`），随后 **`os.replace(partial_dir, final_dir)` 原子改名**，并最佳努力追加 `datasets/manifests/index.jsonl`。
     - `close(timeout_s: Optional[float] = None) -> dict[str, Any]`：向 `_ctrl_q` 投递退出哨兵，限时等待后台线程排空队列（超时直接停止等待，保留未完 `.partial/` 供 Phase 2 GC），返回 `{completed, dropped_frames, disabled_reason}`。

### T2（`~45 行`）：配置默认关与 `.gitignore` 保护
- **修改文件**：
  - [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)（末尾追加 `dataset_log:` 节，默认 `enabled: false`）；
  - [.gitignore](file:///mnt/rebot/rebotRS/.gitignore#L14-L18)（在 `/Log/`、`/data/` 旁追加 `/datasets/`）。
- **精确配置段**：
  ```yaml
  # 20261201-04 Phase 1: 抓取数据飞轮异步录制（默认关闭，仅 --dataset-log 启用）
  dataset_log:
    enabled: false
    root_dir: "../../../datasets/grasp_episodes"
    queue_maxsize: 16
    flush_timeout_s: 3.0
    min_free_gb: 5.0
    require_mount_root: "/mnt/rebot"
    save_global_cam: true
    upgrade_on_failure: true
    save_trace: true
  ```

### T3（`~65 行`）：CLI 接入、上电前互斥门禁与安全退场联动
- **修改文件**：
  - [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L346-L460)（`_apply_launch_profile`）、[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L467-L620)（`parse_args`）、[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L707-L963)（`main`）；
  - [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L648)（`shutdown_live_session`）与 [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L763)（`prepare_live_startup`）；
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L277)（`config/default.yaml`）与 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L579)（`scripts/main.py`）补齐 `20261201-04` 注释。
- **精确约束**：
  1. `parse_args()` 新增 `--dataset-log`（`action="store_true"`）与 `--dataset-dir`（`default=None`，未带 `--dataset-log` 单传 `--dataset-dir` 时 `_apply_launch_profile` 上电前 `exit 2`）。
  2. `_apply_launch_profile()` 新增上电前 fail-closed 互斥门禁：`--dataset-log` 与 `--dry-run` / `--stop` / `--teach` 任一组合时立即报错 `exit 2`（**允许与 `--no-estop` 同用**）。
  3. `prepare_live_startup()` 相对 `project_root` 解析 `root_dir` 并调用 `parse_dataset_log_config`，配置非法即 `return None`（`main()` 退出码 `2`）；仅在启用时初始化 `DatasetRecorder`（未挂 `/mnt/rebot` 或空间不足则告警降级关闭录制，不阻塞主程序）。
  4. `shutdown_live_session()` 新增向后兼容默认参数 `dataset_recorder: Any = None`，严格按顺序：**先执行 `safe_exit(...)`**，完成后再调用 `dataset_recorder.close(timeout_s=...)`，绝不抛异常。

### T4（`~130 行`）：抓取主链静止关键帧、组合 `pre_close` 与失败升级埋点
- **修改文件**：
  - [utils/vlm_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py#L45-L62)（`LiveSessionState`）、[utils/vlm_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py#L711-L1256)（`run_single_grasp_round`）；
  - [utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L614-L640)（`confirm_side_execution`）、[utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1416)（`_wrap_obs_pause`）、[utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1688-L1955)（`execute_planned_grasp_stage`）。
- **埋点规范（全部新增参数默认 `None`，既有调用方与单测 monkeypatch 100% 兼容）**：
  1. **Episode 开启与盲区重拍后 `ready` 帧**：每把 `G` 按键进入 `run_single_grasp_round`（且 `dataset_recorder` 已启用）时开启 1 个 episode（`attempts` 记录本把内部可能发生的重试次数）；务必在 [vlm_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_flow.py#L881-L905) `try_global_blindspot_resnap` **完成并刷新 `snap_color`/`snap_depth`/`T_cam2base` 之后**，投递腕部 `ready` 帧（`camera_id="wrist"`）；若全局相机开启且配置启用，再独立投递 `global_ready`（`camera_id="global"`、全局 `K`/`T_global2base`）。
  2. **无解/拒绝早退路径**：当 `select_attitude_grasp` 返回 `0` 可行候选或操作员取消时，**仍调用 `end_episode`**（`ok=False, failure_code="no_candidate"` 或 `abort_reason="operator_abort"`，附 `attitude_full` 全量候选死因）。
  3. **组合 `pre_close` 回调（覆盖无 `--log` 与 `top` 路径）**：
     - 实读确认 [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L614-L640) 原有 `pre_close_photo` 仅在 `side_dir is not None and args_log` 时生成；
     - 在 `side_session` 中构造**组合 `pre_close` 回调**：① 若原有 `pre_close_photo` 存在则先照常执行（100% 保持 `at_grasp.jpg` 兼容）；② 若 `dataset_recorder` 开启且本把 `episode_id` 有效，在静止点同步抓取 1 帧（`~16~33 ms`）并调用 `push_keyframe(..., "pre_close", ...)`；③ 整体继续沿用 [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1416) `_wrap_obs_pause` 包装链透传给 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L608) / [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1146) 与 [grasp_retry_exec.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_retry_exec.py#L237-L243)（`grasp_flow.py` 与 `grasp_retry_exec.py` 无需新增控制逻辑）。
  4. **抓后 `post_lift` 与物理复制收尾**：回位静止后同步采集 `post_lift`（及开启时 `global_post`）供 Phase 2 比对抓前/抓后标签一致性；在 [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1929) 既有 `trace_rel = ops.trace_dump_normal(...)` **之后**、`tr.mark("idle")` 之前，将 `trace_src_path = (ops.project_root / trace_rel)` 与 `servo_src_dir = (ops.project_root / servo_dir_rel if servo_dir_rel else None)` 传入 `end_episode`（未设 `trace_rel` 时不二次 dump）。

### T5（`~25 行`）：架构分层登记与目录约定
- **修改文件**：
  - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L28)：L2 成员表追加 `dataset_recorder`；
  - [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L21-L22)：`LAYER_MODULES[2]` 追加 `"dataset_recorder"`。
- **目录约定预留**（不改 `scan_object_360.py` 代码）：
  - `datasets/grasp_episodes/<YYYYMMDD>/ep_<YYYYMMDD>_<HHMMSS>_<rand4>/`
  - `datasets/grasp_episodes/_quarantine/`（Phase 2 GC 隔离区）
  - `datasets/object_scans_360/`（后续迁入 `scan_object_360` 资产）
  - `datasets/manifests/index.jsonl`（可重建缓存索引）与 `dataset_v*.jsonl`（Phase 2 版本清单）

### T6（`~240 行`）：纯离线自动化测试套件 `tests/test_dataset_recorder.py`
- **新增文件**：[tests/test_dataset_recorder.py](file:///mnt/rebot/rebotRS/tests/test_dataset_recorder.py)（纯离线 Mock/合成帧，零真机依赖）
- **必覆测试项**：
  1. `parse_dataset_log_config` 合法与全部非法值（bool/NaN/负队列/负空间）fail-closed 抛 `ValueError`，相对 `root_dir` 严格锚定 `project_root`（不随 `cwd` 漂移）；
  2. `_apply_launch_profile` 校验 `--dataset-log` 与 `--dry-run` / `--stop` / `--teach` 互斥及裸 `--dataset-dir` 均上电前 `exit 2`（验证 `--dataset-log --no-estop` 允许通过）；
  3. 不可变目录名与 `.partial/` 原子改名：正常结束改名为 `ep_*` 并写合法 `manifest.json` + 追加 `index.jsonl`；中途未调 `end_episode` 仅留 `.partial/`；
  4. 深拷贝隔离：调用 `push_keyframe` 后立刻原地篡改输入数组为全 0，落盘 PNG 仍为原始像素；
  5. **双队列背压不阻塞与控制消息必达**：慢写盘 mock 下推入 `> queue_maxsize` 帧，主线程 `< 50 ms` 返回且 `dropped_frames > 0`，**同时紧随其后的 `end_episode` 与 `close` 仍完整落盘并原子改名**（绝不丢控制消息）；
  6. 异常与挂载护栏：模拟 `ismount=False`、磁盘空间不足、写盘抛 `OSError("No space left")` 均安全降级关闭，**零异常穿透**；
  7. **组合 `pre_close`、物理复制 `trace.npz` / `servo/`、按把刷新指纹**：验证 `trace_src_path` 与失败升级 `servo_src_dir` 物理复制后删源仍保留（非软链）；标定文件 mtime 变化后下一把 `manifest.json` 指纹立即更新；组合 `pre_close` 回调在不传 `--log` 时仍能录制 `pre_close`，传 `--log` 时不破坏原回调；
  8. 退场限时与字段分离：`ok=True` / `empty_grasp` / `no_candidate` / `estop`（`abort_reason="estop", failure_code=None`）/ 未知兜底 `"unknown"`、`attempts` 列表、后台算出的 `valid_depth_frac`/`blur_laplacian_var`/`dt_cam_q_ms`，及 `close(timeout_s=0.3)` 在写盘卡死时准时返回。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（必全绿后方可交付）
在 `/mnt/rebot/rebotRS` 下使用本机强制解释器执行：

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"

# 1. 语法编译
$PY -m py_compile \
  reference/reBot-DevArm-Grasp/utils/dataset_recorder.py \
  reference/reBot-DevArm-Grasp/utils/live_ui.py \
  reference/reBot-DevArm-Grasp/utils/side_session.py \
  reference/reBot-DevArm-Grasp/utils/vlm_flow.py \
  reference/reBot-DevArm-Grasp/scripts/main.py \
  tests/test_dataset_recorder.py

# 2. 架构分层与脚本布局门禁（注意：若前序 WIP 未清理，需核对非本单引起的既有项）
$PY -m unittest tests.test_layering tests.test_scripts_layout

# 3. 上游完整性校验（必须退出码 0）
$PY scripts/verify_sources.py

# 4. 0 C++ / 0 Rust 增量断言（适用于干净分支/worktree；当前脏工作区含 20261130-03 / 20261201-01 在途改动）
$GIT diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/ reference/reBot-DevArm-Grasp/rust_core/

# 5. 定向单测 + 夹爪安全回归 + 全量测试
$PY -m pytest tests/test_dataset_recorder.py tests/test_gripper_safety.py tests/test_phase4_j1_aim_direct.py
$PY -m pytest tests/
```

**逐条必过断言**：
- `py_compile` 退出码 `0`；
- `test_layering` 确认 `dataset_recorder` 在 L2 且 `FROZEN_EXCEPTIONS` 数量不增；
- `verify_sources.py` 10/10 上游仓库 `OK`（退出码 `0`）；
- 本单在干净分支/worktree 下对 `cpp_core/` 与 `rust_core/` 零改动；
- `test_dataset_recorder.py` 与 `test_gripper_safety.py` 100% 通过；
- 默认不传 `--dataset-log` 时既有单测零回归。

### 3.2 分阶段实机灰度验证（有支撑条件下）

| 阶段 | 启动命令与现场条件 | 核心验收判据 |
|---|---|---|
| **Stage A（上电前门禁验证，零运动）** | `python scripts/main.py --dataset-log --dry-run`<br>`python scripts/main.py --dataset-log --stop`<br>`python scripts/main.py --dataset-log --teach`<br>`python scripts/main.py --dataset-dir /tmp/x` | 均在上电前打印互斥/缺省错误并立即 `exit 2`，不连接电机、零机械臂动作 |
| **Stage B（有支撑低频试录：正常/空抓/无解/急停各 1 次）** | `python scripts/main.py --dataset-log`（可选 `--global-cam`）<br>有支撑下抓 1~2 把正常块 + 故意触发 1 把空抓 + 1 把无解 + 1 次 `Ctrl+Space` 急停后 `Q` 退场 | ① 500 Hz 录波 `cb_ms` 与未开启 `--dataset-log` 无退化；<br>② `datasets/grasp_episodes/<日期>/` 下产出不可变 `ep_*`（无残留 `.partial`）；<br>③ 正常把与失败把均含物理复制 `trace.npz`、`manifest.json`（含 `K`/`T_cam2base`/最新指纹）与 `ready`/`pre_close`/`post_lift` 帧；失败把含 `attitude_full.json` 与 `servo/`；急停把记 `abort_reason="estop"`、`failure_code=null`；<br>④ `Q` 退场**先完成 `safe_exit`**，再 `3s` 内平滑 flush |
| **Stage C（日常小批量 20~50 把连抓）** | 日常 `python scripts/main.py --dataset-log`（或联用 `--auto-clear`） | 连续运行 `dropped_frames == 0`、`index.jsonl` 与正式目录数一致、单把体积 `~5~18 MB`，作为后续 Phase 2（`dataset_audit.py` / `dataset_review.py` / `dataset_gc.py`）的真实样本基线 |

### 3.3 交付复用清单要求
执行交付时必须附表列出所有复用的既有模块与改动点：

| 复用文件 | 复用函数 / 常量 | 行号锚点 | 本单复用方式 |
|---|---|---|---|
| `utils/motion_trace.py` | `MotionTrace.dump` | `#L251-L304` | 复用既有 `trace_rel` 产出的 500 Hz `trace.npz` 物理复制入库（不二次压缩） |
| `utils/side_session.py` | `_trace_dump_normal` / `confirm_side_execution` / `_wrap_obs_pause` / `execute_planned_grasp_stage` | `#L342-L363`, `#L614-L640`, `#L1416`, `#L1688-L1955` | 构造组合 `pre_close` 回调（兼容原 `at_grasp.jpg`）、沿用 `_wrap_obs_pause` 并在 `tr.mark("idle")` 前传递 `trace_rel`/`servo_dir_rel` |
| `utils/grasp_flow.py` / `utils/grasp_retry_exec.py` | `pre_close_photo` 透传链 | `grasp_flow.py#L608, #L1146`, `grasp_retry_exec.py#L237-L243` | 零新增控制分支自动透传组合 `pre_close` 回调 |
| `utils/vlm_flow.py` | `LiveSessionState` / `run_single_grasp_round` / `try_global_blindspot_resnap` | `#L45-L62`, `#L711-L1256` | 盲区重拍后采集刷新版腕部 `ready`、独立 `global_ready`/`global_post` 与无解/重试归口 |
| `utils/live_ui.py` | `shutdown_live_session` / `prepare_live_startup` | `#L648`, `#L763` | 统一上电前配置校验与**先 `safe_exit` 后限时 `close`** 退场顺序 |
| `scripts/main.py` | `_apply_launch_profile` / `parse_args` / `main` | `#L346-L460`, `#L467-L620`, `#L707-L963` | 复用上电前 CLI fail-closed 门禁模式 |
| `scripts/verify_sources.py` | `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` | `#L277`, `#L579` | 登记 `config/default.yaml` 与 `scripts/main.py` 的 `20261201-04` 改动说明 |
