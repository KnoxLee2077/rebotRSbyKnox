# SWE 任务书 `20261127-03`：全局相机双路实时画面、高分辨全局推理与按 G 盲区逐框诊断

## 0. 前置信息与安全/分层边界

- **任务书编号**：`20261127-03`
- **任务目标**：仅在开启 `--global-cam`（或 `global_camera.enabled: true`）时，升级为**左腕部 Gemini 305 + 右全局 Ace Pro 2 双路实时拼接画面**（右屏带实时 YOLO 框、🟢可抓/🟠拒因标签与🔵桌面 `0.12m / 0.70m` 可达圆环投影）；为全局超广角画面启用**独立高分辨/低阈值推理**（`infer_imgsz=1280`、`conf_threshold=0.25`）并**并入 `_LiveInferWorker` 单线程串行槽**以在机械臂运动期间统一 `quiesce()`；完善按 `G` 盲区引导时的**逐框诊断打印与 `--log` 带框快照留档**。
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器与 Git 命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（禁止裸 `python3`）
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作与安全红线**：
  - 严格遵守 `AGENTS.md` §1 复用优先、§4 电机安全底线，以及 `docs/ARCHITECTURE.md` L0~L5 分层门禁（`tests/test_layering.py`：[global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py) 属 **L3**，禁止反向导入 L4；[live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py)、[global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py) 属 **L4**）。
  - 修改 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 后，必须在 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 的 `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` `default.yaml` 注释区追加一行登记，保证 `verify_sources.py` 退出码 `0`。
- **严禁触碰**：
  - 上游锁定快照：[calibration/aruco_pose.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/calibration/aruco_pose.py)、`drivers/camera/base.py`、[utils/transforms.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/transforms.py)、`scripts/graspnet_camera_demo.py` 等；
  - `cpp_core/`（本单纯 Python，不新增 C++）；
  - 未开启 `--global-cam` 时的单屏主预览渲染、按键流及既有抓取规划/运动控制主链；
  - 严禁新建第二个并行调用同一 Ultralytics `YOLO` 实例的后台推理线程（防止 CUDA/predictor 非线程安全竞态及与 500 Hz 实时环抢 GIL）。

---

## 一、实测病根与量化依据

| 编号 | 实测病根 | 量化证据 | 对应任务 |
|---|---|---|---|
| **B1** | 单屏盲操，看不见全局框与拒抓原因 | 开启 `--global-cam` 时 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L664-L683) 主窗仅显示腕部 Gemini 305；Ace Pro 2 在后台 30 fps 采帧却无任何实时画面、YOLO 框与桌面可达区标注；操作者无法区分“YOLO 漏检”与“已识别但被门禁拒抓”（如实拍 [20261127-125154_bridge_ok.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/global_bridge/20261127-125154_bridge_ok.jpg) 底边红块投射 `r=0.783 m > 0.76 m` 被静默丢弃）。 | `T1`, `T3` |
| **B2** | 全局 137° 超广角硬套腕部 `imgsz=640 + conf=0.50` | 在已标定鱼眼内参（`HFOV=137.2°`）的实拍图 [20261127-125154_bridge_ok.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/global_bridge/20261127-125154_bridge_ok.jpg)（`1920x1080`）上实跑 `yoloe-26l-seg.pt`：`raw_1920 + imgsz=640 + conf=0.50` 仅检出 2 个目标（红块 `conf=0.673`），桌面远端小目标全漏；改 `imgsz=1280` 后红块置信度升至 `0.846~0.860`，配合 `conf=0.25` 检出目标升至 `3~5` 个。 | `T2` |
| **B3** | 按 `G` 盲区引导失败缺逐框诊断与留图 | [global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L446-L448) 无可行目标时仅打印计数 `_gstats`（`{'detections':..., 'dropped_reach':...}`），不输出每个检测框的 `(类名, conf, xy, r, J1, 留/拒因)`，`--log` 下也不保存带框全局图；且实测后方纸箱/水壶/机身绿支架斜射到桌面会假落在 `r=0.267~0.440 m`（`J1=+142°/-118°`），缺少逐框日志极难定位杂物顶替与拒抓原因。 | `T1`, `T3` |
| **B4** | 双路预览并发推理安全约束 | Ultralytics `YOLO` 模型非线程安全，且 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L602-L614) 运动期间要求 `_enter_motion_ui()` 调用 `_LiveInferWorker.quiesce()` 彻底静默后台 GPU/CPU/GIL 保障 500 Hz 实时环；双路推理必须并入既有 `_LiveInferWorker` 单线程串行槽受统一 `quiesce()/resume()` 管控。 | `T2` |

---

## 二、分项实施规范（`T1`～`T4`）

### `T1`（`~105 行`）：L3 全局逐框评估、桌面可达圆环投影与叠加渲染

**主修改文件**：[utils/global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py)（保持 L3 纯几何/视觉层边界，禁止导入 L4）

1. **新增 `GlobalDetectionEval` 数据类**（紧接 [L815-L822](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L815-L822) `GlobalTarget` 之后）：
   ```python
   @dataclass
   class GlobalDetectionEval:
       class_name: str
       conf: float
       bbox_xyxy: tuple[int, int, int, int]
       center_px: tuple[float, float]
       xy_base_m: Optional[tuple[float, float]]
       reach_m: Optional[float]
       q1_goal_rad: Optional[float]
       status: str          # "ok" | "no_ray" | "far" | "near" | "j1_limit"
       reason: str          # 如 "OK" / "FAR 0.78>0.76m" / "NEAR 0.09<0.12m" / "J1-LIM -165deg" / "NO-RAY"
       selected: bool = False
   ```
2. **新增 `evaluate_global_detections(...)` 并在原 `select_global_lookat_target(...)` 上扩展**（[L854-L932](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L854-L932)）：
   - `evaluate_global_detections` 签名与 `select_global_lookat_target` 同源，返回 `(best_target, stats, evals)`；
   - 复用既有 `detection_count`、`_detection_meta`、`_det_center_px`、`ray_plane_xy_base`、`j1_reach_margin_rad`、`j1_needed_rad` 完成每个检测框的射线求交、可达半径（`min_reach_m`、`eff_max_reach = max_reach_m + max(0.0, reach_slack_m)`）与 J1 限位判定，逐条生成 `GlobalDetectionEval`；
   - 保持既有胜出排序规则 `min(near, key=lambda t: (t.reach_m, -t.conf))`（`conf >= best_conf - conf_eps`），并将胜出者对应的 `GlobalDetectionEval.selected` 设为 `True`；
   - **向后兼容扩展原函数**：`select_global_lookat_target(..., evals_out: Optional[list[GlobalDetectionEval]] = None) -> tuple[Optional[GlobalTarget], dict[str, Any]]`，内部委托 `evaluate_global_detections`，仅当 `evals_out is not None` 时 `evals_out.extend(evals)`。所有旧调用方和 [test_global_cam_bridge.py#L287-L320](file:///mnt/rebot/rebotRS/tests/test_global_cam_bridge.py#L287-L320)、[L762-L811](file:///mnt/rebot/rebotRS/tests/test_global_cam_bridge.py#L762-L811) 保持零改动通过。
3. **新增桌面可达圆环投影 `project_table_ring_px(...)`**：
   - 签名：`project_table_ring_px(radius_m: float, z_plane_m: float, intr: GlobalIntrinsics, T_global2base: np.ndarray, *, n_samples: int = 120) -> list[np.ndarray]`；
   - 在基座系按 `theta = linspace(-pi, pi, n_samples, endpoint=False)` 生成桌面圆周 3D 点 `(r*cos, r*sin, z_plane_m)`，经 `np.linalg.inv(T_global2base)` 变换到相机系；
   - 相机前方点（`z_cam > 0.05`）按 `intr.model` 分别用 `cv2.fisheye.projectPoints(..., K, D.reshape(4, 1))` 或 `cv2.projectPoints(..., K, D)` 投影；
   - 仅保留落在画面外扩边界内的有效像素点，若出现 `z_cam <= 0.05` 断点、越界断点或相邻采样点像素跳变 `> max(w, h) * 0.35`，切分为独立 `np.ndarray`（shape `(N, 1, 2)`, `dtype=np.int32`）折线段，防止超广角边缘投影拉出横贯画面的飞线。
4. **新增 `render_global_overlay(...)`**：
   - 签名：
     ```python
     def render_global_overlay(
         bgr: Optional[np.ndarray],
         intr: GlobalIntrinsics,
         bridge: Optional[BridgeExtrinsics],
         evals: Sequence[GlobalDetectionEval],
         *,
         z_plane_m: float,
         max_reach_m: float,
         min_reach_m: float = 0.12,
         reach_slack_m: float = 0.0,
         fps_value: float = 0.0,
         err_text: Optional[str] = None,
         raw_boxes: Optional[Sequence[tuple[str, float, tuple[int, int, int, int]]]] = None,
         cv2_mod: Any = None,
     ) -> np.ndarray:
     ```
   - `bgr is None`：返回 `(480, 854, 3)` 黑底画布 + 红字 `NO GLOBAL FRAME: <err_text or 'stale'>`；
   - 有 `bridge` 时绘制桌面投影圈：内圈 `min_reach_m`（`0.12m`，青蓝 `(220, 200, 0)`）与外圈 `max_reach_m`（`0.70m`，亮蓝 `(255, 190, 0)`），当 `reach_slack_m > 0` 时用较细暗蓝线绘制外扩容差圈 `max_reach_m + reach_slack_m`，并在圆环首个可见采样点旁标注半径（如 `0.12m`、`0.70m`）；
   - 无 `bridge` 时顶部标注橙字 `[GLOBAL: UNCALIBRATED - press B]`，若提供 `raw_boxes` 则绘制黄灰框 `(180, 200, 0)` + `<cls> <conf:.2f> [NO-BRIDGE]`；
   - 逐框绘制 `evals`：`selected=True` 用粗绿框 `(0, 255, 0)` 线宽 `3` + `* <cls> <conf:.2f> r=<r:.2f>m J1=<deg:+.0f> [OK]`；其余 `status == "ok"` 用绿框 `(80, 220, 80)` 线宽 `2`；拒抓项（`far`/`near`/`j1_limit`/`no_ray`）用橙色 `(0, 140, 255)` 或红色 `(0, 0, 255)` 框 + `<cls> <conf:.2f> [<reason>]`；
   - 左上角状态栏：`GLOBAL | <fps:.1f>fps | ok=<n_ok>/<n_tot>`。

---

### `T2`（`~85 行`）：全局独立高分辨/低阈值推理与 `_LiveInferWorker` 单线程串行静默

**修改文件**：[config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L10-L24)、[scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)、[utils/global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py)、[utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L31-L112)、[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L549)

1. **配置扩展**（[config/default.yaml#L10-L24](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L10-L24) `global_camera:` 下追加，并同步登记到 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 的 `default.yaml` 注释）：
   ```yaml
   infer_imgsz: 1280               # 全局超广角推理输入边长（提升远端小物体检出；<=0 则沿用模型默认）
   conf_threshold: 0.25            # 全局检测置信度阈值（null = 回退 detection.conf_threshold）
   preview_dual_view: true         # --global-cam 启用时主窗口左右拼接全局实时画面+可达圈+框
   preview_infer_hz: 4.0           # 空闲双屏预览全局推理限频 (Hz)，避免挤占腕部高帧率
   ```
2. **新增共享推理入口 `predict_global_frame(...)`**（[utils/global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py)）：
   - 签名：`predict_global_frame(model: Any, bgr: np.ndarray, yolo_opts: dict[str, Any], gcam_cfg: dict[str, Any], *, use_fp16: bool = False) -> list[Any]`；
   - `conf` 取 `gcam_cfg["conf_threshold"]`（若非 `None`）否则回退 `yolo_opts.get("conf", 0.25)`；`imgsz` 取 `int(gcam_cfg.get("infer_imgsz") or 1280)`；
   - `use_fp16=True` 且 `device` 以 `"cuda"` 开头时尝试 `torch.amp.autocast("cuda", dtype=torch.float16)`，异常回退 FP32（与 [live_ui.py#L359-L376](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L359-L376) 一致）；
   - **桩兼容**：调用 `model.predict(..., imgsz=imgsz)` 时若测试桩仅接受旧参数而抛出 `TypeError`，捕获后自动降级去掉 `imgsz` 重调一次。
3. **在原 `_LiveInferWorker` 上扩展全局槽**（[utils/live_ui.py#L31-L112](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L31-L112)，不新增并行线程）：
   - `__init__(self, runner, *, global_runner: Optional[Callable[[np.ndarray], Any]] = None, global_min_interval_s: float = 0.25)`（新增参数均带默认值，旧调用零改动）；
   - 新增 `_pending_global`、`_latest_global`、`_last_global_t`，及方法 `submit_global(color_bgr: np.ndarray) -> None`、`poll_global() -> Optional[Any]`；
   - 在 `_run()` 循环内**优先排干 `_pending`（腕部）**；在无待处理腕部帧或紧接着之后，若 `global_runner is not None` 且 `_pending_global is not None` 且距离 `_last_global_t` 已满 `global_min_interval_s`，在同一 `_run_lock` 内串行执行 `global_runner(g_bgr)` 并写入 `_latest_global`；
   - `quiesce()` 同步清空 `_pending_global` 与 `_latest_global`（并在 `_run_lock` 上等待在途 ≤1 帧完成），确保 `_enter_motion_ui()` 后两路推理彻底停火，零竞争 500 Hz 运动循环。
4. **全局 CUDA 预热**（[scripts/main.py#L549](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L549) `warmup_yolo_cuda(...)` 之后）：
   - 仅当 `global_cam_session is not None`、`yolo_opts.get("device", "").startswith("cuda")` 且 `not args.dry_run` 时，用 `predict_global_frame` 预热 1 帧 `(gh, gw, 3)` 虚拟图（`try/except` 打印 warn 不阻断启动）。

---

### `T3`（`~90 行`）：双路实时拼接渲染 + 按 `G` 盲区逐框日志与 `--log` 留图

**修改文件**：[utils/global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L110-L144) & [L360-L568](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L360-L568)、[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L598-L685) & [L810-L845](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L810-L845)

1. **双路实时画面拼接 `compose_dual_live_preview(...)`**（[utils/global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py)）：
   - 当 `session is None` 或 `not bool(session.cfg.get("preview_dual_view", True))` 时直接返回原 `wrist_display`（单屏模式逐像素不变）；
   - 非阻塞取全局最新帧 `g_bgr, _gts, g_err = session.cam.latest()`；
   - 计算当前桌面平面 `z_plane_m`（复用 [L430-L434](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L430-L434) 口径）；若 `g_bgr is not None` 且 `session.bridge is not None`，调用 `gcb.evaluate_global_detections(...)` 生成带 `selected` 标记的 `evals`；若未借桥，提取 `last_global_results` 的 `(class_name, conf, bbox)` 为 `raw_boxes`；
   - 调用 `gcb.render_global_overlay(...)`（传入 `fps_value=float(getattr(session.cam, "fps", 0.0))`、`err_text=g_err`），将右屏等比缩放到 `wrist_display.shape[0]` 后 `np.hstack([wrist_display, right_rs])`；
   - 顺手完善 `_draw_bridge_preview_pane`（[L121-L122](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L121-L122)）：当 `g_bgr is None` 时在右半黑窗绘制红字 `NO GLOBAL FRAME` 提示。
2. **主循环接线**（[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L598-L685)，不改 `render_live_preview` 既有签名）：
   - 创建 `live_worker` 时若 `global_cam_session is not None` 且 `preview_dual_view` 开启，传入 `global_runner = lambda gb: predict_global_frame(model, gb, yolo_opts, global_cam_session.cfg, use_fp16=True)` 与 `global_min_interval_s = 1.0 / max(0.5, float(global_cam_session.cfg.get("preview_infer_hz", 4.0)))`；
   - 在 `not frozen:` 块中增加 `g_done = live_worker.poll_global()` 更新 `last_global_results`，并在 `global_cam_session.cam.latest()` 出现新帧时间戳（`g_ts != last_g_submit_ts`）时调用 `live_worker.submit_global(g_bgr)`；
   - 在 `display = render_live_preview(...)` 后、`cv2.imshow(window_name, display)` 前，对已启用 `--global-cam` 的画面调用 `compose_dual_live_preview(...)`。
3. **增强 `try_global_blindspot_resnap(...)` 逐框日志与 `--log` 留图**（[utils/global_cam_flow.py#L360-L568](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L360-L568)、[scripts/main.py#L812-L824](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L812-L824)）：
   - 新增可选参数 `args_log: bool = False`（默认 `False`），[scripts/main.py#L823](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L823) 透传 `args_log=bool(args.log)`；
   - 用 `predict_global_frame(model, _gbgr, yolo_opts, session.cfg, use_fp16=False)` 替换原先 L423–L429 的直接 `model.predict`；
   - 收集 `_evals: list[gcb.GlobalDetectionEval] = []`：调用 `gcb.select_global_lookat_target(..., evals_out=_evals)`，同时捕获因单测 `mock.patch` 替身不接受 `evals_out` 引发的 `TypeError` 并自动回退不带 `evals_out` 重调（**保证 [test_global_cam_bridge.py#L716-L750](file:///mnt/rebot/rebotRS/tests/test_global_cam_bridge.py#L716-L750) 既有 5 个子用例零改动通过**）；
   - 若 `_evals` 为空，通过 `gcb.evaluate_global_detections`（在 `_gres` 非空且未被 patch 遮蔽时）或输出 `[GlobalCam][Det] (0 detections, imgsz=..., conf>=...)`；否则逐条打印 `[GlobalCam][Det] #i <cls> conf=.. xy=.. r=.. J1=.. [<reason>]`；
   - 新增 `save_global_lookat_log(log_dir, *, status, evals, stats, overlay_bgr, target=None, intr=None, gcam_cfg=None) -> Path`：写入 `<log_dir>/<stamp>_lookat_<status>.json`（复用 `gcb._to_json_safe` 记录逐框明细、`stats`、`target`、`intrinsics`）与同名 `.jpg`（由 `gcb.render_global_overlay` 绘制）；仅在 `args_log=True` 时于 `no_target` / `found` / `turn_failed` / `resnap_no_best` 出口调用一次并打印 `[GlobalCam][Log] ...`（路径取 `getattr(ops, "project_root", ...)` 下的 `Log/global_bridge`）。

---

### `T4`（`~90 行`）：离线回归单测

**修改文件**：[tests/test_global_cam_bridge.py](file:///mnt/rebot/rebotRS/tests/test_global_cam_bridge.py)（纯离线，不打开真实相机或 CAN）

追加 5 个回归用例：
1. `test_evaluate_global_detections_reasons_and_selected_flag`：验证 `ok` / `far` / `near` / `j1_limit` / `no_ray` 状态与原因文本准确生成、仅胜出者 `selected=True`，且原 `select_global_lookat_target(..., evals_out=...)` 与不传 `evals_out` 返回一致。
2. `test_project_table_ring_px_and_render_global_overlay`：用合成鱼眼内参与外参投影 `0.12 m / 0.70 m` 圆环，验证断点分段不拉飞线；验证 `render_global_overlay` 在 `bgr=None`、无外参、有 `evals` 三种状态下正常输出非空彩色图且不抛异常。
3. `test_predict_global_frame_uses_global_imgsz_conf_and_falls_back`：验证优先使用 `global_camera.infer_imgsz=1280` 与 `conf_threshold=0.25`，以及 stub 不支持 `imgsz` 关键字时无感降级调用。
4. `test_live_infer_worker_serializes_global_and_quiesces_both`：验证腕部帧优先、`submit_global` / `poll_global` 正常工作、串行同锁不并发执行两路 `runner`，且 `quiesce()` 同时清空 `_pending_global` 与 `_latest_global`。
5. `test_try_global_blindspot_resnap_logs_per_det_and_saves_only_when_args_log`：验证逐框 `[GlobalCam][Det]` 日志打印、`args_log=False` 不写磁盘、`args_log=True` 生成 `Log/global_bridge/*_lookat_*.{json,jpg}`，且既有 `mock.patch(select_global_lookat_target)` 用例继续全绿。

---

## 三、验收门禁

在 `/mnt/rebot/rebotRS` 下依次执行以下命令，全部退出码为 `0` 且无跳过/放宽断言方可通过：

```bash
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py \
  reference/reBot-DevArm-Grasp/utils/global_cam_flow.py \
  reference/reBot-DevArm-Grasp/utils/live_ui.py \
  reference/reBot-DevArm-Grasp/scripts/main.py

/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  tests/test_global_cam_bridge.py \
  tests/test_layering.py \
  tests/test_scripts_layout.py \
  tests/test_side_flag.py \
  tests/test_oneshot_servo.py

/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
```

### 必测断言与交付清单
1. `verify_sources.py` 返回 `0`（10/10 上游快照校验通过，`default.yaml` 新增 4 字段已登记注释）；
2. `test_layering.py` 全绿（`global_cam_bridge.py` 严守 L3，零跨层违例，未修改 `FROZEN_EXCEPTIONS`）；
3. `test_global_cam_bridge.py` 全部既有与新增用例全绿（含 `L716-L750` patch 兼容性）；
4. 不带 `--global-cam` 启动路径与单屏画面保持原样，运动期 `quiesce()` 同步静默腕部与全局推理；
5. 交付回复按 `AGENTS.md` §1 列出**复用的文件、函数/常量与行号**、修改点及上述真实命令实跑结果。
