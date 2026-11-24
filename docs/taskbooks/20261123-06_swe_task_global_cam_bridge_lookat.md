# SWE 任务书：全局相机「放纸 1 秒共视借桥标定 + 腕部盲区自动转 `J1` 寻物接力」

- **任务书编号**：`20261123-06`（与 `20261123-05` 高空 `J1` 转向架构正交兼容：本单仅在腕部首帧 `best is None` 盲区时前置触发 `J1` 寻物，进入腕部视野后无缝衔接现行或 Phase 4 主链）
- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测：`tests/`）
- **强制解释器与 Git**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁用系统裸 `python3`）
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **基线前提**：当前工作区位于干净基线 commit `64972e2`（Phase 3B 已收口提交）。
- **严禁触碰的安全与架构红线**：
  1. **严禁触碰上游字节锁定快照**：[drivers/camera/base.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/base.py)、[drivers/camera/\_\_init\_\_.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/__init__.py)、[calibration/aruco_pose.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/calibration/aruco_pose.py)、[calibration/hand_eye.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/calibration/hand_eye.py) 均锁定在 `provenance/upstream-lock.json` 中（不在 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L14-L403) 的 `ALLOWED_LOCAL_MODS`），**严禁修改**；全局单目相机作为独立辅助模块建在 `utils/global_cam_bridge.py`，不继承 RGB-D `CameraDriver`。
  2. **严禁全局坐标直通任何下爪/进刀运动**：全局相机仅承担**“盲区辅助识别 + 在安全 `Ready` 高度输出目标 `J1` 转向角”**；转正后必须重新采集腕部 Orbbec RGB-D 帧，100% 走现行 `top_surface -> attitude_select -> reobserve -> S6 -> PTP` 精抓与防碰门禁，现行抓取主链（[main.py#L1333](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1333) 之后）**零改动**。
  3. **严禁手写 `+atan2(y, x)` 算 `J1` 角度**：实机验证约定为 **`J1 = -atan2(y, x)`**，必须点名复用 [base_frame_grasp.py#L489-L499](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L489-L499) 的 `j1_needed_rad` 与 `j1_reach_margin_rad`。
  4. **严禁后台双路并发抢占 GPU**：全局相机线程仅维护最新 BGR 帧槽（0 GPU 占用），仅在按 `B` 标定或按 `G` 且腕部视野无可达目标时按需单帧调用同一个 `model.predict`。

---

## 一、实测现状、复用资产与量化依据

| 编号 | 现场痛点与工程约束 | 已有资产定位与量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 现场无固定全局相机支架、桌面不便常驻贴码；但腕部 `Ready` 位水平视野约 `66°`，超出视野的目标需人工手掰 `Free-J1` 寻找 | 本机已有实测跑通的 Insta360 Ace Pro 2 UVC 采集实现（见备份标签 `backup/pre-purge-20261107:scripts/rs_three_view.py` 及本机 [rs_three_view.py#L20-L79](file:///home/knox/camera_tools/rs_three_view.py#L20-L79) 的 `GlobalCamera` + `find_insta`，`CAP_V4L2` `1920x1080@30fps MJPG`），可直接移植复用 | **T1** |
| **P2** | 传统 Eye-to-Hand 需机械臂持板摆 15 姿解 $AX=XB$，每次挪相机重标极繁琐 | 腕部 Orbbec 已具备实测 `hand_eye.npz`（`eye_in_hand`）与 [aruco100x100.pdf](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/aruco100x100.pdf)（边长 `0.10 m`，见 [default.yaml#L9-L12](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L9-L12)）。双相机在 `Ready` 位共视桌上同一张纸板 `0.3s`（8 帧均值）即可由 $T_{\text{global2base}} = T_{\text{wrist2base}} T_{\text{marker2wrist}} T_{\text{marker2global}}^{-1}$ 解出当前机位外参，拍完收走纸板即可作业 | **T1 + T3** |
| **P3** | 首次上手若强制要求拍棋盘格标内参门槛高；若用鱼眼模型直接喂 `ArUcoDetector`（针孔 `solvePnP`）边缘会算歪厘米级 | Ace Pro 2 调至机身 `Linear`（去畸变线性视角，`HFOV≈86°`）时，内置估算针孔内参在共视借桥点一阶自相消，全桌边缘残余方向误差仅 `±2.5°~4.5°`，远小于腕部相机半视场余量 `±25°`（>5 倍裕度）；同时支持后续跑可选棋盘格脚本升级实测 `pinhole/fisheye` 内参（`fisheye` 先走 `cv2.fisheye.undistortPoints` 再进 `solvePnP`） | **T1 + T3** |
| **P4** | 盲区转 `J1` 若另写运动控制易踩粘滑或漏掉间隙/急动度/急停保护 | [grasp_flow.py#L475-L589](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L475-L589) `_j1_lead` 已完整具备五次曲线、`max_joint_jerk` 下限、`verify_traj`、`_home_leg_clearance`、`_make_watchdog` 与 `EStopAbort`；无损提取目标角接口 `rotate_j1_to_rad` 并衔接 [safe_exit.py#L378-L425](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L378-L425) `_update_ready_cfg_for_j1` 即可零风险转头 | **T2 + T4** |

---

## 二、分项实施规范（`T1..T4`）

### T1（`~185 行`）：新建独立全局相机桥接与射线指路模块 `utils/global_cam_bridge.py`
- **新增文件**：`reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py`
- **精确实现规范**：
  1. **UVC 守护采集与设备发现（整段复用，注明来源）**：
     - 从 `backup/pre-purge-20261107:scripts/rs_three_view.py` 移植 `find_insta(by_id_dir="/dev/v4l/by-id") -> str`（匹配 `*Insta360*video-index0`）与 `GlobalCamera(device, width=1920, height=1080, fps=30)`：
       - 使用 `cv2.VideoCapture(device, cv2.CAP_V4L2)`，设置 `FOURCC='MJPG'`、`BUFFERSIZE=1`；
       - 提供 `start() -> None`、`latest(max_age_s: float = 1.5) -> tuple[Optional[np.ndarray], float, Optional[str]]`（超时旧帧返回 `None` 防陈旧帧误导）、`close() -> None`。
  2. **双模内参加载与开箱即用回退**：
     - `load_or_estimate_global_intrinsics(calib_dir: Path, width: int = 1920, height: int = 1080, default_hfov_deg: float = 86.0) -> GlobalIntrinsics`（含字段 `K: (3,3) float64`, `D: (1,N) float64`, `model: Literal["pinhole", "fisheye"]`, `width: int`, `height: int`, `source: str`）：
       - 若 `calib_dir / "intrinsics.npz"` 存在：读取 `K`、`D` 及可选 `distortion_model`（缺省按 `D.size == 4` 判别或默认 `"pinhole"`），`source="calibrated_npz"`；若图像实际尺寸与标定尺寸不同但长宽比一致，按比例缩放 `K` 的 `fx, fy, cx, cy`；
       - 若不存在：按 `fx = fy = (width / 2.0) / math.tan(math.radians(default_hfov_deg / 2.0))`、`cx = width / 2.0`、`cy = height / 2.0`、`D = np.zeros((1, 5))`、`model = "pinhole"` 生成 `source="estimated_linear_hfov"`，并打印一行提示建议相机设为 `Linear` 视角。
  3. **鱼眼兼容的 ArUco 位姿检测与双相机共视借桥解算**：
     - `detect_marker_global(bgr: np.ndarray, intr: GlobalIntrinsics, marker_length_m: float, dict_id: int = 0, target_marker_id: Optional[int] = 0) -> Optional[MarkerPose]`：
       - 只读复用 [aruco_pose.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/calibration/aruco_pose.py) 的 `ArUcoDetector`：当 `intr.model == "pinhole"` 时直接返回 `detector.detect(bgr, intr.K, intr.D)`；
       - 当 `intr.model == "fisheye"` 时，调 `detector._detect_markers(gray)` 拿原始角点，经 `cv2.fisheye.undistortPoints(corner.reshape(-1, 1, 2), intr.K, intr.D.reshape(4, 1), P=intr.K)` 转为理想针孔像素后，以 `D_zero = np.zeros((5, 1))` 调 `detector._estimate_pose(undist_pts, intr.K, D_zero)` 构造 `MarkerPose`。
     - `solve_bridge_extrinsics(samples: list[tuple[np.ndarray, np.ndarray]], max_spread_m: float = 0.005, max_marker_tilt_deg: float = 15.0) -> BridgeExtrinsics`：
       - 输入多帧配对样本 `(T_marker2base_i, T_marker2global_i)`（其中 `T_marker2base_i = T_wrist2base_i @ T_marker2wrist_i`）；
       - 检查 `T_marker2base_i[:3, 3]` 帧间极差：若任一轴极差 `> max_spread_m`（纸板未放稳或机械臂晃动）抛出明确 `ValueError`；
       - 检查纸板法向 `abs(T_marker2base_mean[2, 2]) >= math.cos(math.radians(max_marker_tilt_deg))`（确保纸板平放于桌面，未悬空斜拿）；
       - 对每帧算 `T_g2b_i = T_marker2base_i @ np.linalg.inv(T_marker2global_i)`，平移取均值、旋转经 SVD 正交投影（或四元数均值）归一为合法 `SO(3)` 得到 `T_global2base`，并记录纸板实测桌面高度 `marker_z_base_m = float(np.median([T_m[2, 3] for T_m, _ in samples]))`。
     - 提供 `save_bridge_extrinsics(path: Path, ext: BridgeExtrinsics)` 与 `load_bridge_extrinsics(path: Path) -> Optional[BridgeExtrinsics]`（落盘 `config/calibration/insta360/bridge_extrinsics.npz`）。
  4. **单目射线-水平面求交与盲区目标选优**：
     - `ray_plane_xy_base(u: float, v: float, intr: GlobalIntrinsics, T_global2base: np.ndarray, z_plane_m: float) -> Optional[tuple[float, float]]`：
       - 将像素 `(u, v)` 按 `pinhole`（`cv2.undistortPoints`）或 `fisheye`（`cv2.fisheye.undistortPoints`）去畸变得到相机系归一化射线 `d_cam = [x_n, y_n, 1.0]`；
       - 变换至基座系：`o_base = T_global2base[:3, 3]`，`d_base = T_global2base[:3, :3] @ d_cam`；
       - 若 `d_base[2] >= -1e-4`（射线未朝下穿过桌面）或求交参数 `t = (z_plane_m - o_base[2]) / d_base[2] <= 0.05` 或 `t > 2.5`，返回 `None`；否则返回 `(float(o_base[0] + t * d_base[0]), float(o_base[1] + t * d_base[1]))`。
     - `select_global_lookat_target(yolo_results: list[Any], intr: GlobalIntrinsics, T_global2base: np.ndarray, *, z_plane_m: float, max_reach_m: float, j1_limits: tuple[float, float], j1_margin_rad: float) -> tuple[Optional[GlobalTarget], dict[str, Any]]`：
       - 从 `yolo_results` 提取每个检测实例的掩码质心（优先掩码像素均值，无掩码取 `bbox` 中心 `(u, v)`）、`class_name`、`conf`；
       - 调 `ray_plane_xy_base` 求 `(X, Y)`，调 [base_frame_grasp.py#L489-L499](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L489-L499) **`j1_needed_rad((X, Y))`** 与 **`j1_reach_margin_rad((X, Y), j1_limits[0], j1_limits[1])`**；
       - 过滤超距（`max_reach_m > 0 and hypot(X, Y) > max_reach_m`）、过近死区（`hypot(X, Y) < 0.12`）及超 `J1` 余量（`margin < j1_margin_rad`）的候选；
       - 与腕部 `select_grasp_within_reach` 一致：在接近最高置信度的可达候选中优先选距离更近的目标，返回 `GlobalTarget(class_name, conf, center_px, xy_base_m, reach_m, q1_goal_rad)` 及淘汰统计字典。

### T2（`~35 行`）：无损提取纯 `J1` 安全转向函数 `rotate_j1_to_rad` + `default.yaml` 配置段
- **修改文件**：
  - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L475-L590)
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)
- **精确实现规范**：
  1. 在 [grasp_flow.py#L475-L590](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L475-L590) 中，将原 `_j1_lead` 第 `508~589` 行（拿到目标角 `q1_goal: float` 后的差值判断、五次曲线生成、`_apply_jerk_floor`、`verify_traj`、`_home_leg_clearance`、`_make_watchdog`、`_run_path`）无损抽为公开辅助函数：
     ```python
     def rotate_j1_to_rad(
         controller: Any,
         grasp_driver: Any,
         q1_goal: float,
         cfg_j1lead: Optional[dict[str, Any]],
         max_joint_jerk: Optional[Any] = None,
         *,
         label: str = "[j1-lead]",
     ) -> bool:
     ```
     原 `_j1_lead` 仅做 `ik_check(T_goal, q_seed)` 取出 `q1_goal = float(np.asarray(q_goal, dtype=np.float64)[0])` 后直接 `return rotate_j1_to_rad(controller, grasp_driver, q1_goal, cfg_j1lead, max_joint_jerk=max_joint_jerk, label="[j1-lead]")`——**未开启全局相机时既有运动波形逐位不变**。
  2. 在 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L7-L18) `camera:` 下方新增默认关闭的 `global_camera:` 配置块（并在 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 的 `default.yaml` 注释补一行登记）：
     ```yaml
     global_camera:
       enabled: false                  # 默认关闭（可通过 CLI --global-cam 开启）
       calib_name: "insta360"          # 标定目录 config/calibration/insta360/
       device: null                    # null = 自动查找 /dev/v4l/by-id/*Insta360*video-index0
       width: 1920
       height: 1080
       fps: 30
       default_hfov_deg: 86.0          # 无 intrinsics.npz 时 Linear 线性档估算水平视场角
       target_plane_offset_m: 0.015    # 相对桌面高度（纸板实测 Z 或 table_z_m）上抬半块高求交，减小薄块透视偏置
       bridge_frames: 8                # 放纸一键对齐连采帧数
       bridge_min_valid: 5             # 最少双机共视有效帧数
     ```

### T3（`~145 行`）：新增“放纸一键标定当前机位”独立脚本 + 可选棋盘格内参精标脚本
- **新增文件**：
  - `reference/reBot-DevArm-Grasp/scripts/calibrate_global_bridge.py`
  - `reference/reBot-DevArm-Grasp/scripts/calibrate_global_intrinsics.py`
- **精确实现规范**：
  1. **`calibrate_global_bridge.py`（日常挪机位后放纸 1 秒标定入口）**：
     - 支持默认实机上电模式（走标准 `RebotArmEndPose` 移动到 `Ready` 位读取实时 `T_wrist2base`，退出时走 `safe_exit` 安全折叠归位，严守 `AGENTS.md §4`）及 `--use-ready-pose` 免上电模式（机械臂已停在标准 `Ready` 位时按配置 `ready_pose` 算 `T_wrist2base`，零电机指令完成双相机标定验证）；
     - 实时同屏显示左窗（腕部 RGB + ArUco 检测框）与右窗（Insta360 全局 RGB + ArUco 检测框）：把打印好的 [aruco100x100.pdf](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/aruco100x100.pdf) 平放在机械臂前方桌面，两窗均变绿显示 `[READY TO BRIDGE]` 时，按 **`Enter` / `Space` / `B`** 连采 `8` 帧解算并写入 `config/calibration/insta360/bridge_extrinsics.npz`；
     - 终端清晰打印：`相机基座坐标 xyz=(..., ..., ...) m`、`纸板实测桌面 Z=... m`、`帧间抖动=... mm`、`内参来源=estimated_linear_hfov | calibrated_npz`，提示“标定已保存，请收走标定纸”。
  2. **`calibrate_global_intrinsics.py`（可选升级工具，不阻塞开箱即用）**：
     - 打开 `GlobalCamera`，支持 `--board 9x6`、`--square-mm 25.0`、`--model pinhole|fisheye`：按空格采集 `>=15` 张棋盘格图像，按 `C` 解算重投影误差并落盘 `config/calibration/insta360/intrinsics.npz`（含 `K, D, distortion_model, image_size, rms_px`）。

### T4（`~100 行`）：打通 `scripts/main.py`（`--global-cam` + `B` 键随时重标 + `G` 键盲区自动转 `J1` 接力）+ 离线单测
- **修改/新增文件**：
  - 修改：[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L630-L636)、[L830-L860](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L830-L860)、[L1217-L1332](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1217-L1332)、[L3040-L3048](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L3040-L3048)
  - 修改登记注释：[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)
  - 新增离线单测：`tests/test_global_cam_bridge.py`
- **精确实现规范**：
  1. **CLI 与按需初始化（默认完全静默）**：
     - `parse_args()` 新增 `--global-cam`（`action="store_true"`，开启全局辅助寻物）与 `--global-device`（`default=None`，覆盖设备路径）；
     - 仅当 `args.global_cam or bool((cfg.get("global_camera") or {}).get("enabled", False))` 为真时：初始化 `GlobalCamera`、加载 `GlobalIntrinsics` 与已存盘的 `bridge_extrinsics.npz`（若尚未标定外参，不报错退出，而是打印 `[GlobalCam][WARN] 尚未存在外参 bridge_extrinsics.npz —— 请将 aruco100x100.pdf 平放于前方桌面后在窗口按 B 键一键标定`）；`finally:` 中安全调用 `global_cam.close()`。
  2. **预览窗口 `B` 键一键放纸重标（支持随时挪相机后 1 秒对齐）**：
     - 在主循环 `key in (ord("b"), ord("B"))`（仅开启全局相机且 `not need_ready` 时响应）：
       - 若 `j1_soft_active`，先调 `_stiffen_j1_and_update_ready` 锁稳 `J1` 以获取精确实时 `T_cam2base`（标定结束后无论成败均调 `_mount_free_j1` 恢复柔顺）；
       - 连采 `bridge_frames`（默认 `8`）对腕部+全局画面（腕部复用 `cam.setup_aruco` / `ArUcoDetector`，参数取 `cfg["calibration"]["aruco"]`），调用 `solve_bridge_extrinsics` 热更新内存 `bridge_ext` 并保存至 `config/calibration/insta360/bridge_extrinsics.npz`。
  3. **`G` 键腕部盲区自动转 `J1` 寻物接力（[main.py#L1304](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1304) `if best is None:` 分支）**：
     - 当腕部首帧 `best is None` 且全局相机已启用、`bridge_ext is not None` 时：
       1. 从 `global_cam.latest()` 取 1 帧最新全局图（无新鲜帧则打印 `[GlobalCam] 无有效全局帧` 走原退回）；
       2. 用同一个 `model.predict` 推理该帧，确定求交平面高度 `z_plane = float(bridge_ext.marker_z_base_m if bridge_ext.marker_z_base_m is not None else grasp_cfg.get("table_z_m", 0.0)) + float(gcam_cfg.get("target_plane_offset_m", 0.015))`；
       3. 调 `select_global_lookat_target(...)`：若全局也无可达目标，打印淘汰原因并安全重挂 `_mount_free_j1` 后 `continue`；
       4. 若命中盲区目标 `g_tgt`：打印 `[GlobalCam] 盲区发现 {g_tgt.class_name} (conf={g_tgt.conf:.2f}) 粗坐标=({g_tgt.xy_base_m[0]:.3f}, {g_tgt.xy_base_m[1]:.3f})m -> 引导 J1 转向 {math.degrees(g_tgt.q1_goal_rad):+.1f}°`；
       5. 若 `args.dry_run`：仅打印上述引导结果后 `continue`（不发运动指令）；
       6. 实机模式下（此时 `L1226` 已完成 `_stiffen_j1_and_update_ready`）：在 `_estop_ctx("G: global look-at J1")` 保护下调用 `rotate_j1_to_rad(controller, grasp_driver, g_tgt.q1_goal_rad, j1lead_cfg or {"enabled": True, "min_delta_deg": 2.0, "j1_vel_rad_s": 0.65}, max_joint_jerk=max_joint_jerk, label="[global-lookat]")`；
       7. 若转向成功：调用 `_wait_arm_still(grasp_driver, 0.15, max_wait_s=0.60, still_deg=0.12)` 停稳，调用 `_update_ready_cfg_for_j1(g_tgt.q1_goal_rad, q_ready_orig, grasp_driver._model, controller._n, ready_cfg)` 同步新 `Ready` 方位，排空腕部 `cam.get_frame()` 2 帧旧缓存后重新抓拍第 3 帧 `snap_color, snap_depth`，重算 `snap_results`、`snap_grasps`、`T_cam2base` 与 `best, best_reach_m, dropped_reach = select_grasp_within_reach(...)`；
       8. **若此时 `best is not None`：直接落入原 [main.py#L1333](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1333) `_print_best_grasp(best)`，100% 原封不动执行后续现行腕部精抓全流程！** 若转过去后腕部仍 `best is None`，打印提示并在 `not need_ready` 时重挂 `_mount_free_j1` 后 `continue`。
  4. **离线单元测试 `tests/test_global_cam_bridge.py`（合成几何闭环，零硬件依赖）**：
     - **必测点 1（共视借桥外参真值还原）**：合成任意摆放的全局相机位姿 `T_global2base_gt`（含斜放侧视）、腕部 `Ready` 位 `T_wrist2base` 及桌面 `0.10m` ArUco 码 4 角点投影（分别测 `pinhole` 与 `fisheye` 畸变投影！），断言 `detect_marker_global` + `solve_bridge_extrinsics` 还原出的 `T_global2base` 平移误差 `< 1.0 mm`、旋转误差 `< 0.1°`；且纸板倾斜 `25°` 或帧间抖动 `12 mm` 时准确抛 `ValueError` 拒绝保存；
     - **必测点 2（开箱即用估算内参容差验证）**：用真实 `HFOV = 78°` 合成图像，但用默认估算 `HFOV = 86°` 做借桥标定与全桌盲区点 `(0.38, +0.28)` 射线求交，断言算出的 `q1_goal_rad` 与真实 `j1_needed_rad` 偏差 `< 5.0°`（远小于腕部 `±25°` 视野门限）；
     - **必测点 3（`J1` 符号与可达域过滤契约）**：断言基座左前方 `(X=0.40, Y=+0.20)` 输出 **`q1_goal_rad < 0`**、右前方 `(X=0.40, Y=-0.20)` 输出 **`q1_goal_rad > 0`**（严格对齐 `j1_needed_rad` 负号约定），且超出 `max_reach_m` 或 `j1_limits` 的全局噪点被准确剔除；
     - **必测点 4（`rotate_j1_to_rad` 无损重构回归）**：断言未开启全局相机时 `_j1_lead` 行为与重构前逐位兼容，既有全套单测 100% 通过。

---

## 三、验收门禁（SWE 交付前从仓库根目录必跑全绿）

```bash
# 1. 环境与上游快照字节锁校验（确认 base.py / aruco_pose.py / hand_eye.py 零误改，退出码必须为 0）
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 2. 新增全局桥接单测 + 既有核心抓取与安全单测全量回归
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests.test_global_cam_bridge \
  tests.offline_check_side_ptp \
  tests.test_oneshot_servo \
  tests.test_phase3_ptp_and_pregrasp \
  tests.test_gripper_safety \
  tests.test_attitude_select \
  tests.test_side_flag
```

### 交付说明必须附带的复用清单（遵守 `AGENTS.md §1`）
SWE 交付报告须逐条列出实际复用的文件、函数与行号（含 `backup/pre-purge-20261107:scripts/rs_three_view.py` 的 `GlobalCamera/find_insta`、`calibration/aruco_pose.py` 的 `ArUcoDetector`、`utils/base_frame_grasp.py` 的 `j1_needed_rad / j1_reach_margin_rad`、`utils/grasp_flow.py` 的 `_j1_lead / _wait_arm_still`、`utils/safe_exit.py` 的 `_update_ready_cfg_for_j1`），并附上实机两步极简操作口令（① 放好相机与 `aruco100x100.pdf` 按 `B` 键 1 秒对齐收纸；② 盲区放块按 `G` 键自动转 `J1` 接力抓取）。
