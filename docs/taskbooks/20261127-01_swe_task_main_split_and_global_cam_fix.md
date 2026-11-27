# SWE 实施任务书（20261127-01）：`scripts/main.py` 深度瘦身拆分 + 全局相机（Insta360 Ace Pro 2）硬伤修复与编排外迁

## 前置信息与工程红线

- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（禁止使用系统裸 `python3`）
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **必须遵守的架构与协作规则**：
  1. 严格遵守 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) 与 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) 的 **L0~L5 依赖方向**（只能高层 `import` 低层，`layer(dst) <= layer(src)`），所有新增 `utils/*.py` 必须同步登记在 `docs/ARCHITECTURE.md` 成员表与 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py) 的 `LAYER_MODULES` 中，且**禁止新增 `FROZEN_EXCEPTIONS`**。
  2. **本单严禁新增任何 `cpp_core/` C++ 代码**：按 [ARCHITECTURE.md §3 C++ 准入六条](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L58-L74)，全局相机 UVC/ArUco/PnP 已在 OpenCV C++ 运行、推理在 PyTorch CUDA 运行、盲区转向已复用 `smooth_traj_core` + `RtLoopCore` 500 Hz C++ 实时环，Python 胶水总耗时 `< 0.5 ms`（远低于 `≥10 ms` 准入线），强行 C++ 化违背分层与准入规范。
  3. **严禁破坏既有测试 monkeypatch 契约**：`tests/test_steepest_grasp.py`、`tests/test_c2_retarget.py`、`tests/test_continuous_obs.py`、`scripts/analysis/reach_tilt_sweep.py`、`scripts/checks/ik_steepest_offline_check.py` 均通过 `scripts.main.*` 导入或 patch 符号（如 `_wait_motion`、`_side_exec_dict`、`_ik_chain_for_plan`、`parse_args`、`_apply_fast_preset`、`_scale_servo_px_for_camera` 等）。外迁到 `utils/` 后必须在 `scripts/main.py` 保留同名 re-export，且透传显式 `ops` / hook（沿用 `utils/side_session.py` 的无全局状态模式）。
  4. **严禁触碰的文件与开关**：
     - 严禁修改 `reference/reBotArm_control_py/**`、`provenance/upstream-lock.json`、上游锁定脚本 `scripts/graspnet_camera_demo.py` 及 `config/default.yaml` 中已有抓取/伺服/运动生产默认值（仅允许在 `global_camera:` 区块追加带默认值的只读配置项，且保持 `global_camera.enabled: false`）。
     - 严禁触碰 `cpp_core/**`、电机安全保护/急停/重力补偿核心语义。
  5. **开工前先核对 `git status` / `scripts/main.py` 现状**：近期已有局部重构把 `--side` 部分流程迁入 [utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py)（`main.py` 当前约 `3300` 行，但 `L2162-2432` 仍遗留未接入 `run_side_reobserve_preplan` 的四步状态机及疑似悬空符号 `_run_attitude_select` / `_run_side_prompt` / `_side_begin_record`）。开工第一步必须先检查 `scripts/main.py` 的当前行号与未定义引用，再按 T1~T5 执行。

---

## 一、实测病根与量化依据

| 编号 | 实测病根 | 量化 / 实测证据 | 对应任务 |
|---|---|---|---|
| B1 | `scripts/main.py` 仍然过度臃肿且半重构残留 | 当前 `3297~3307` 行，`main()` 单函数长达 `2366` 行（`L923-3288`）；`utils/side_session.py` 已定义 `run_side_reobserve_preplan`（331 行），但 `main.py:2162-2432` 仍内联旧四步代码并引用已被移除的 `_run_attitude_select`/`_run_side_prompt`/`_side_begin_record`；此外 UI/日志/退出/全局相机/`--IK`/`--stop` 仍占 `~1100` 行 | T1、T2 |
| B2 | 内参标定脚本默认 `--model pinhole` 按 `C` **100% 崩溃** | 本机 `/home/knox/miniforge3/envs/rebot/bin/python`（OpenCV 4.10.0）实测复现：[calibrate_global_intrinsics.py:64,103,121-122](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_intrinsics.py#L64-L122) 传 `np.float64` 给 `cv2.calibrateCamera`，直接抛 `(-210) objectPoints should contain vector of vectors of points of type Point3f` | T4 |
| B3 | 免上电借桥 `--use-ready-pose --j1-deg` 旋转**符号反转** | [calibrate_global_bridge.py:74-83](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py#L74-L83)：RS 臂 J1 正转 = 绕基座 `-Z`（`j1_ready = -atan2(y, x)`），但 L80-82 乘的是绕 `+Z` 的 `Rz(+d)`；传 `+30°` 会按 `-30°` 计算腕部位姿，误差整整 `60°` | T4 |
| B4 | `solve_bridge_extrinsics` **完全不校验全局相机侧**抖动、PnP 翻转与物理合理性 | [global_cam_bridge.py:266-305](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L266-L305) 仅校验腕部 `t_base` 极差与 `abs(R[2,2])`；未检 `ts`/`rs` 帧间极差、未去 `abs()` 拦倒扣法向、未检相机在桌面上方与光轴朝下、无回环重投影校验 | T3 |
| B5 | 借桥连采 8 帧**未按时间戳去重**，且代码在两处复制粘贴 | [main.py:1641-1652](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1641-L1652) 与 [calibrate_global_bridge.py:196-209](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py#L196-L209) 均未判 `_gts != _last_gts`；`--fast`（60 Hz）下腕部快于全局（30 Hz）2×，会重复塞入同一全局帧，UVC 短暂卡帧时甚至 8 帧全同 | T3、T4 |
| B6 | UVC 实际协商分辨率未回读，写死按 `1920×1080` 构造内参 `K` | [global_cam_bridge.py:96-104,152-201](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L96-L104)、[main.py:1211-1219](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1211-L1219)、[calibrate_global_intrinsics.py:116-128](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_intrinsics.py#L116-L128) 均用请求值 `(gw, gh)` 而非实际 `frame.shape` | T3、T4 |
| B7 | `main.py` 按 `B` 盲操无预览窗、高物体射线误杀 `dropped_reach`、转向只排 2 帧且异常漏重挂 Free-J1 | [main.py:1641-1676](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1641-L1676) 无 Ace Pro 2 预览窗且阻塞 4 s；[calibrate_global_bridge.py:180](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py#L180) 中文 `cv2.putText` 乱码；[global_cam_bridge.py:382-391](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L382-L391) 掩码质心投 `z+1.5cm` 在 35° 斜视下对 16 cm 瓶子偏远 ~9 cm；[main.py:1843-1848](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1843-L1848) 仅排 2 帧（60 Hz 下 33 ms）且取帧失败漏 `_mount_free_j1` | T2、T3、T4 |

---

## 二、分项实施规范（`T1..T5`）

### T1：`scripts/main.py` 结构瘦身与遗留收口（净删 `main.py` `~950 行`，新增/迁入约 `~180 行` 胶水）

目标：将 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 从 `~3300` 行瘦身至 **`≤ 1500 行`**（且 `main()` 主函数 `< 700 行`），全过程**零业务行为变更**。

1. **T1-a 收尾 `side_session.py` 遗留接入**：
   - 检查 [scripts/main.py:2162-2432](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2162-L2432) 的 `elif side_preplan:` 分支：将其替换为调用已导入的 `utils/side_session.py::run_side_reobserve_preplan(...)`（若当前分支已被前序任务接完，则确认无悬空符号后跳过），并核查全文件 AST 确认无任何未定义局部/全局名称（如 `_run_attitude_select`、`_run_side_prompt`、`_side_begin_record`、`_extract_prefer_keys`、`_psi_from_grasp6d` 等）。
2. **T1-b 迁出 `--side` 日志/确认/轨迹辅助到 [utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py)（既有 L4 模块，不新增文件）**：
   - 将 [scripts/main.py:371-612](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L371-L612) 的 9 个纯辅助函数（`_side_stdin_poll`、`_side_confirm_lines`、`_planning_fields`、`_side_write_images`、`_side_exec_dict`、`_side_record_from_stop`、`_side_write_rejected`、`_side_finish_record`、`_trace_dump_normal`）迁入 `utils/side_session.py`；
   - 在 `scripts/main.py` 顶部显式 `from utils.side_session import (...)` 保留同名 re-export，保证 [tests/test_c2_retarget.py:912](file:///mnt/rebot/rebotRS/tests/test_c2_retarget.py#L912) 等测试零改动通过。
3. **T1-c 新建 L4 模块 `utils/live_ui.py`（迁出 UI/推流/急停恢复/优雅退出，`~350 行`）**：
   - 迁出 [scripts/main.py:214-368](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L214-L368) 的 `_LiveInferWorker`、`_waitkey_pumps_real_events`、`_MotionUIKeepalive`、`_estop_ctx`；
   - 迁出 [scripts/main.py:615-644](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L615-L644) 的 `_estop_recover`、[L815-920](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L815-L920) 的 `_scale_servo_px_for_camera`、`_release_on_q`、`_effective_side_observe_tilt`；
   - 迁出 [scripts/main.py:3199-3286](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L3199-L3286) 的 `finally:` 收尾逻辑为 `shutdown_live_session(...)`（保持完全一致的解绑顺序：先清 `_safe_exit_mod._ui_pump_hook/_ui_stage_hook` → 停 `_active_obs_recorder` → 停 `live_worker` → 必要时硬锁 J1 → 关 monitor → 急停/4 轮重试归位循环 → 停 `estop_hotkeys` → 关 `global_cam` & `cam` & `cv2.destroyAllWindows()`）；
   - `scripts/main.py` 保留上述被测试引用符号的 re-export。
4. **T1-d 迁出 `--IK` retry 会话与 `--stop/--teach` `stop_hook` 构造到既有 L4 模块 [utils/teach_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teach_flow.py)（`~165 行`）**：
   - 抽取 [scripts/main.py:1937-2026](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1937-L2026) 为 `run_ik_retry_loop(...)`（**严禁**迁入 L3 `utils/ik_session.py`，否则会引入 `L3 -> L4` 反向依赖触犯 `test_layering.py`！）；
   - 抽取 [scripts/main.py:2607-2680](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2607-L2680) 为 `prepare_stop_inspection_hook(...)`；
   - 所有依赖的 `scripts.main.*` 可 patch 回调通过显式 `ops` 或函数参数传入。

---

### T2：新建 L4 模块 `utils/global_cam_flow.py`，把全局相机编排彻底移出 `main.py`（`~180 行`，净删 `main.py` `~190 行`）

1. 在 `reference/reBot-DevArm-Grasp/utils/global_cam_flow.py` 定义 `GlobalCamSession` dataclass（持有 `cam`、`intr`、`bridge`、`calib_dir`、`cfg`）及以下 3 个编排函数：
   - **`init_global_cam_session(cfg, args, wrist_cam, project_root, *, log=print) -> Optional[GlobalCamSession]`**：
     - 替代 [scripts/main.py:1206-1240](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1206-L1240)；
     - 任一异常自动 `close()` 并返回 `None`（回退腕部单相机模式）；保留 `wrist_cam.setup_aruco(...)`。
   - **`run_bridge_calibration_key_b(session, *, wrist_cam, T_hand_eye, grasp_driver, controller, cfg, ready_cfg, grasp_cfg, need_ready, j1_soft_active, j1_teach_session, q_ready_orig, ready_override_data, ops, log=print) -> dict`**（替代 [scripts/main.py:1612-1676](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1612-L1676)）：
     - 若 `j1_soft_active` 先硬锁 J1 并更新 `ready_override_data`；
     - 调用 T3 新增的共享函数 `gcb.capture_bridge_samples(...)`，并传入 `preview_cb` 弹出/刷新轻量双画预览窗 `"Global Bridge Preview"`（左侧腕部+ArUco 框，右侧 Ace Pro 2+ArUco 框，纯 ASCII 状态字 `[READY] n/N` / `WAIT BOTH VIEWS`，按 `Esc/Q` 可立即取消，采样结束自动销毁该临时预览窗），彻底消灭盲操与 4 s 假死；
     - 解算通过后写盘 `bridge_extrinsics.npz`，更新 `session.bridge`，打印相机基座 xyz、桌面 Z、腕部抖动、全局抖动、回环误差与内参来源；
     - `finally:` 若 `not need_ready` 必定重挂 Free-J1。
   - **`try_global_blindspot_resnap(session, *, wrist_cam, model, yolo_opts, K, depth_quantile, T_hand_eye, cfg, grasp_cfg, ready_cfg, j1lead_cfg, max_reach, j1_limits, j1_margin_rad, controller, grasp_driver, estop, window_name, display_scale, dry_run, need_ready, q_ready_orig, ready_override_data, ops, log=print) -> dict`**（替代 [scripts/main.py:1761-1868](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1761-L1868)）：
     - 每次调用先用 `gcb.adapt_intrinsics_to_frame(session.intr, _gbgr.shape[:2], log=log)` 对齐实际分辨率；
     - 调用 `gcb.select_global_lookat_target(...)` 时传入 `reach_slack_m=float(session.cfg.get("lookat_reach_slack_m", 0.06))` 与 `mask_y_quantile=float(session.cfg.get("mask_y_quantile", 0.80))`（修复高物体斜视被误杀 `dropped_reach`）；
     - 转向后排帧从 `range(2)` 提升到 **`drain_frames = int(session.cfg.get("resnap_drain_frames", 4))`**（`--fast` 60 Hz 下 `~67 ms`，与 J1-Aim 对齐）；
     - **修复 Free-J1 遗漏**：当 `_gbgr is None`（返回 `"fallback_wrist_diag"` 时若仍无目标）、转向未执行、转向后 `snap_color is None`、或转向后腕部仍 `best is None` 且 `not need_ready` 时，统一返回需重挂标志并由统一出口重挂 `_mount_free_j1`，绝不遗留 J1 硬锁。
2. [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 仅保留 ~15 行薄调用（启动 1 句、`B` 键 1 句、`G` 键盲区 1 句、`finally` 关闭 1 句）。

---

### T3：修复 [utils/global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py)（L3）3 大硬伤 + 共享去重采集（`~160 行`）

1. **`GlobalCamera` 实际分辨率回读**（[L72-130](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L72-L130)）：
   - 在 `__init__` 增加 `self.actual_width: int = 0`、`self.actual_height: int = 0`；
   - 在 `_read_session` 读到有效帧后（于锁内）同步更新 `self.actual_height, self.actual_width = int(frame.shape[0]), int(frame.shape[1])`，并在首次与请求 `(self.width, self.height)` 不一致时记录一次性提示。
2. **新增 `adapt_intrinsics_to_frame(intr, frame_shape, log=print) -> GlobalIntrinsics`**（[L152-202](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L152-L202) 之后）：
   - 若 `(int(frame_shape[1]), int(frame_shape[0])) == (intr.width, intr.height)`，直接返回原对象（零开销）；
   - 否则：若 `intr.source == "estimated_linear_hfov"` 则按新 `(w, h)` 与原 `hfov` 重算对称主点 `cx=w/2, cy=h/2` 与 `fx`；若 `intr.source == "calibrated_npz"` 则分别按 `sx = w / intr.width`、`sy = h / intr.height` 缩放 `K[0,0], K[0,2]` 与 `K[1,1], K[1,2]` 并打 `[GlobalCam][WARN]` 日志（修复原 L184-187 宽高比不一致时 `cy` 偏心的缺陷）。
   - 在 `detect_marker_global`（[L208](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L208)）与 `select_global_lookat_target`（[L394](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L394)）入口自动调用 `adapt_intrinsics_to_frame`。
   - `detect_marker_global` 新增可选 `detector: Optional[ArUcoDetector] = None` 参数，预览循环可复用实例避免每帧重复构造。
3. **强化 `solve_bridge_extrinsics` 4 道物理与一致性门禁**（[L258-305](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L258-L305)）：
   - `BridgeExtrinsics` 新增向后兼容可选字段（均有默认值）：`global_spread_m: float = 0.0`、`global_rot_spread_deg: float = 0.0`、`roundtrip_err_m: Optional[float] = None`；
   - `solve_bridge_extrinsics` 保持旧参数签名兼容，追加关键字参数：
     - `max_global_spread_m: float = 0.025`
     - `max_global_rot_deg: float = 5.0`
     - `min_cam_above_table_m: float = 0.08`
     - `min_cam_dist_m: float = 0.12`
     - `max_cam_dist_m: float = 2.8`
     - `max_roundtrip_err_m: float = 0.015`
     - `check_physics: bool = True`
   - 门禁顺序：
     1. 腕部平移极差 `spread <= max_spread_m`（保持既有逻辑）；
     2. **腕部法向去掉 `abs()`**：要求 `float(R_mean_marker[2, 2]) >= math.cos(math.radians(max_marker_tilt_deg))`（禁止正面朝下/法向翻转）；
     3. **全局相机侧帧间一致性**：计算所有样本的 `t_g2b = T_m2b @ inv(T_m2g)`，`global_spread = max(ptp(ts, axis=0))` 超过 `max_global_spread_m` 抛 `ValueError`；以平均旋转 `R_avg = _nearest_rotation_matrix(mean(rs))` 计算各帧测地角 `acos(clip((trace(R_avg.T @ R_i) - 1)/2, -1, 1))`，最大值超过 `max_global_rot_deg` 抛 `ValueError`（直接拦死 PnP 平面双解翻转）；
     4. **物理合理性 + 回环几何校验**（`check_physics=True`）：
        - 相机高于标定纸：`out[2, 3] > marker_z + min_cam_above_table_m`；
        - 光轴朝下：`(out[:3, :3] @ np.array([0.0, 0.0, 1.0]))[2] < -0.05`；
        - 相机到标定纸欧氏距离在 `[min_cam_dist_m, max_cam_dist_m]` 内；
        - **3D 回环一致校验**：用 `out @ t_g_i` 反推每帧标定纸中心在基座下的 `(x, y)`，与腕部 `t_b_i[:2, 3]` 的最大 2D 误差记为 `roundtrip_err_m`，若 `> max_roundtrip_err_m` 抛 `ValueError`。
   - 兼容核对：已有 [tests/test_global_cam_bridge.py](file:///mnt/rebot/rebotRS/tests/test_global_cam_bridge.py#L170-L248) 中所有正例（`BridgeSolveTests`: 相机距纸 `0.197 m`、高出 `0.178 m`、光轴 `z=-0.90`；`EstimatedIntrinsicsTests`: 距纸 `~0.98 m`、高出 `0.718 m`）均天然满足上述物理门禁。
4. **新增共享函数 `capture_bridge_samples(...)`**（`utils/global_cam_bridge.py`）：
   - 统一封装双机共视采样循环，内置 **`_gts != _last_gts` 时间戳去重**（`max_age_s` 保持有效帧门控，但同一 `_gts` 绝不重复入样）、超时 `timeout_s`、`detector` 复用、以及可选 `preview_cb(...)` 返回 `bool`（`False` 表示用户按 `Esc/Q` 中止）；
   - 同时被 `utils/global_cam_flow.py` 与 `scripts/calib/calibrate_global_bridge.py` 复用。
5. **高物体斜视防误杀**（[L382-458](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L382-L458)）：
   - `_det_center_px` 新增 `mask_y_quantile: float = 0.5`（默认 `0.5` 保持旧行为逐位一致；当 `mask` 存在且 `mask_y_quantile != 0.5` 时，取掩码中 `y` 靠近 `np.quantile(ys, mask_y_quantile)` 的窄带水平中位数作为接地代表点）；
   - `select_global_lookat_target` 新增可选关键字参数 `reach_slack_m: float = 0.0`、`mask_y_quantile: float = 0.5`（有效上限为 `max_reach_m + reach_slack_m`；默认 `0.0 / 0.5` 与现有单测 100% 兼容）。
   - 在 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L10-L20) 的 `global_camera:` 块新增注释清晰的默认值：`lookat_reach_slack_m: 0.06`、`mask_y_quantile: 0.80`、`resnap_drain_frames: 4`（仍保持 `enabled: false`）。

---

### T4：修复两个 L5 标定脚本硬伤与去重（`~75 行`）

1. **[scripts/calib/calibrate_global_intrinsics.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_intrinsics.py)**：
   - **修必崩（B2）**：`pinhole` 分支（`L120-123`）把 `obj_pts` / `img_pts` 转为 `np.float32`（`reshape(-1, 1, 3)` / `reshape(-1, 1, 2)`）后再传 `cv2.calibrateCamera`；`fisheye` 分支保留 `np.float64`；
   - **修分辨率写死（B6）**：抽成可单测纯函数 `solve_intrinsics_from_points(obj_pts, img_pts, image_size, model)`；主循环从首张采集帧锁定 `actual_size = (frame.shape[1], frame.shape[0])`（后续分辨率突变则拒绝混采），并按 `_ts != _last_cap_ts` 防止空格连拍重复帧；保存 `image_size=np.array([actual_w, actual_h])` 并打印实测 `HFOV`（`2 * atan(w / (2 * fx))`）。
2. **[scripts/calib/calibrate_global_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py)**：
   - **修符号反转（B3）**：`_theoretical_wrist2base`（[L74-83](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py#L74-L83)）把 `d = math.radians(float(j1_deg)) - j1_ready` 的旋转矩阵改为绕 `-Z`（即 `theta = -d`，`c, s = math.cos(theta), math.sin(theta)`）；
   - **消灭重复采样 + 复用检测器（B5）**：替换 [L194-210](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py#L194-L210) 为调用 `gcb.capture_bridge_samples(...)`；预览循环复用 `g_detector`；
   - **修中文乱码（B7）**：[L180](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py#L180) 的 `cv2.putText` 横幅改为纯 ASCII（`[READY TO BRIDGE]` / `Place aruco100x100.pdf flat in BOTH views`）；
   - 标定完成后同步打印腕部抖动、全局抖动、旋转极差与回环误差。

---

### T5：架构登记、离线单测补全与全量门禁（`~180 行`）

1. **架构三件套同步登记**：
   - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)：在 L4 成员表登记 `live_ui`、`global_cam_flow`；
   - [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py)：在 `LAYER_MODULES[4]` 加入 `"live_ui"`、`"global_cam_flow"`；
   - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)：更新 `ALLOWED_LOCAL_MODS` 中 `scripts/main.py` 注释说明本轮瘦身与全局相机外迁。
2. **扩充 [tests/test_global_cam_bridge.py](file:///mnt/rebot/rebotRS/tests/test_global_cam_bridge.py)**，新增以下必测断言：
   - `test_pinhole_intrinsics_solver_float32_no_crash`：直接调用 `calibrate_global_intrinsics.solve_intrinsics_from_points(..., model="pinhole")` 走真实 `cv2.calibrateCamera`，验证 `rms < 0.5 px` 且写入非 1080p 实际 `image_size=(1280, 720)`；
   - `test_theoretical_wrist2base_j1_sign`：调用 `calibrate_global_bridge._theoretical_wrist2base(..., j1_deg=+30.0)` 与 `-45.0`，验证旋转后 TCP 位置满足 `j1_needed_rad((x, y)) == radians(j1_deg)`（误差 `< 1e-6`）；
   - `test_bridge_rejects_flipped_normal_global_flip_underground_and_roundtrip`：分别构造 ① 腕部法向倒扣（`R[2,2]=-1`）、② 全局侧 8 帧中有 2 帧姿态翻转 90°（腕部不动）、③ 相机解到桌下（`z < marker_z`）或光轴朝上、④ 回环误差 `> 20 mm`，全部断言抛 `ValueError`；
   - `test_capture_bridge_samples_deduplicates_global_ts`：用假双相机模拟 60 Hz 腕部 + 重复 `_gts` 全局帧，断言必须等满 8 个**不同 `_gts`** 才收集齐，不会把同一帧计 2 次；
   - `test_adapt_intrinsics_to_frame_rescales_mismatch`：输入 `1920×1080` 内参与 `(720, 1280)` 帧，断言 `cx=640, cy=360` 且 `fx` 按比例缩放；
   - `test_global_cam_flow_resnap_drains_4_and_remounts_free_j1_on_failure`：用 Mock 验证盲区转向后 `cam.get_frame()` 共调 `4 + 1` 次（排 4 帧 + 拍 1 帧），且在取帧失败 / 转向未执行 / 转向后无目标时都正确重挂 Free-J1；
   - `test_tall_object_mask_y_quantile_and_reach_slack`：合成高瓶子掩码（顶部偏远、底部在桌边），验证 `mask_y_quantile=0.80` + `reach_slack_m=0.06` 不再误杀 `dropped_reach`。

---

## 三、验收门禁（全部必须通过才交付）

执行以下命令块并附完整摘要：

```bash
cd /mnt/rebot/rebotRS

# 1. 上游完整性校验（必须 rc=0）
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 2. main.py 瘦身硬指标 + 语法/未定义符号检查
wc -l reference/reBot-DevArm-Grasp/scripts/main.py
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/scripts/main.py \
  reference/reBot-DevArm-Grasp/utils/live_ui.py \
  reference/reBot-DevArm-Grasp/utils/side_session.py \
  reference/reBot-DevArm-Grasp/utils/teach_flow.py \
  reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py \
  reference/reBot-DevArm-Grasp/utils/global_cam_flow.py \
  reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_intrinsics.py \
  reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py

# 3. 分层门禁 + 布局门禁 + 全局相机/主入口回归单测
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  tests/test_layering.py \
  tests/test_scripts_layout.py \
  tests/test_global_cam_bridge.py \
  tests/test_c2_retarget.py \
  tests/test_continuous_obs.py \
  tests/test_steepest_grasp.py \
  tests/test_attitude_select.py \
  tests/test_j1_lead.py \
  tests/test_gripper_safety.py

# 4. 全量离线单测
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/
```

### 必查交付清单

1. `scripts/main.py` 行数 `≤ 1500 行`（并在交付报告给出改造前后行数对比与各新/改模块行数）；
2. `verify_sources.py` 退出码 `0`、`test_layering.py` 零新增 `FROZEN_EXCEPTIONS`、全量 `tests/` 零失败；
3. `git diff` 确认未改 `cpp_core/**`、未改 `reference/reBotArm_control_py/**`、未改 `config/default.yaml` 非 `global_camera` 区块；
4. **交付复用说明**：逐条列出复用了哪些文件/函数/常量及行号、改了什么、新增单测数量与实测输出。
