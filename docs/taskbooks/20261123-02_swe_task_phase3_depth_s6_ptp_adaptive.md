# SWE 任务书：Phase 3「S6 纯 3D 深度主导对正 + `descend` 全关节 PTP 收口 + 保守自适应退刀灰度」

- **任务书编号**：`20261123-02`
- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测：`tests/`）
- **强制解释器与 Git**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁用系统裸 `python3`）
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **动工前置基线门禁（重要）**：当前工作区包含 Phase 1 + Phase 2 未入库改动（27 处修改与新增模块）。**动工修改任何 Phase 3 代码前，必须先核对 `git status` 并提醒/配合操作员完成一次 Phase 2 基线 `git commit`（或导出完整 `git diff` 快照留档）**，确保 Phase 3 具备可独立回退的干净基线。
- **严禁触碰的安全与架构红线**：
  1. **严禁修改** [rebotarm_rs.yaml](file:///mnt/rebot/rebotRS/config/rebotarm_rs.yaml) 电机 `MIT.kp / kd`，严禁恢复已证伪的 J1 `tau_i` 积分摩擦 `tau_i` 或开环 `fs_assist_nm`；
  2. **严禁开启** `side_observe_azimuth_blend`（必须锁死 `0`）；
  3. **严禁放宽** [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1233) 推入段直线偏差守卫 `max_line_dev_m=0.003`；
  4. **严禁在本轮修改** [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L288-L290) 的 `side_descend_lin_vel_m_s: 0.050` 与 `side_descend_min_duration_s: 1.05`（Step 2 收口完成并实测前不动推入时长）；
  5. **严禁采用 `< 0.048 m` 的退刀距离**，严禁用裸 `T_hand_eye` 绝对像素投影直接覆盖实拍标定的 `u_mid = 673.5 px`；
  6. **严禁误删** `provenance/upstream-lock.json` 锁定文件（[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 退出码必为 `0`），对镜像内上游追踪文件的本机改动须确认已登记于 `ALLOWED_LOCAL_MODS`。

---

## 一、实测病根与量化依据（基于 `2026-11-23 12:35~12:46` 批次 + Musewonder 交叉验证核实）

先统一 `12:35~12:46` 实机基线准确口径：共 27 次触发（9 次人工 `N` 放弃、1 次 [123605](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261123-123605_red_rectangular_block/info.json) 在 `r=0.6499 m` 因 `no attitude candidate feasible` 拒抓），17 次确认执行实抓中 **`16/17`（`94.1%`）`holding`**（其中 `family=side` 执行 `14/14`、`oblique` 执行 `2/2`；唯一失败 [123941](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261123-123941_red_rectangular_block/info.json) 为 `r=0.641 m` 退回竖直 `top` 族触发 `wrap_check_fail`）。[20261123-124608_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261123-124608_exit.npz) 13 段 `return_ready` J1 峰值减速度已从 `216~228 °/s²` 压至 `26~56 °/s²`。在此基线上定位出以下 4 项精确病根：

| 编号 | 实测病根 | 量化证据（代码行号 + 真机日志/波形重算） | 对应任务 |
|---|---|---|---|
| **P1** | S6 横向对正仍用 RGB 2D 掩码中心 `center_px[0]` 且写死指尖截面 `u_mid=673.5px` 产生景深视差 | [visual_servo.py#L1369-L1400](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1369-L1400) 在夹爪全开时用 YOLOE RGB `center_px[0]` 覆盖了已算好的 3D 顶面几何中心 `m.xyz_base`，斜视下立面与边缘阴影混入 2D 框；同时 `u_mid=673.50px` 标定于指尖深度 `z_tip=152.1mm`，当块面位于 `z_block≈175~200mm` 时，相机偏置（距夹爪对称面 `~8.3mm`）产生 **`-5.9px`（`~1.6mm`）** 透视视差。此外实算裸 `T_hand_eye` 投影指尖中点为 `681.24px`（较实拍 `673.50px` 偏 `+7.74px`），故必须**锚定 `u_mid` 做差分视差修正** | **T1** |
| **P2** | S6 检测入口纯依赖 RGB YOLOE，遇顶面贴码/反光时触发 `target_lost` 放弃微调 | [visual_servo.py#L835](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L835) 仅调 `detect(color)`；[124502](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261123-124502_orange_rectangular_block/info.json) 立放橙块顶面贴黑白 AprilTag 致 `detections: []`、`target_lost`（虽靠 S4 规划位直接 `holding`，但漏修约 `10mm` 侧偏），而同帧 `iter_0_depth.png` 中央 ROI 有效深度率达 **`95.4%`**、块顶高出桌面 **`60.4mm`**（连通域 `15,290 px`），应将“侥幸盲抓”收口为确定性 3D 对正 | **T2** |
| **P3** | `124608_exit.npz` 13 段 `descend` 仍有 7 段回退 `sdk_move` 笛卡尔段，且单测误做 `alpha=1.2` 逆变换 | 逐段回放 `_pregrasp_ptp` 实锤：7 段回退（`124056, 124124, 124152, 124216, 124333, 124353, 124542`）直线偏差 `dev=1.30~2.69mm` **全部通过 `<3.0mm` 守卫**，100% 卡在 [grasp_flow.py#L810](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L810) `_home_leg_clearance`（`指尖离桌 -2.3~4.2mm < 5mm`），由三处 bug 叠加：① [safe_exit.py#L544](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L544) 漏写 `["grasp"]` 致 `half_thickness_m` 恒为 `0.010m`（差 `1.82mm`）；② [visual_servo.py#L1259](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1259) `tip_drop` 漏算 `FingerGeom` 的 `0.04*|R[2,1]|` 横滚项（`h=±15°` 差 `4.08~4.97mm`）；③ [visual_servo.py#L2040-L2254](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2040-L2254) 确认帧刷新更高 `live_table_z`（`+1.2~3.5mm`）却因死区/只读未抬 `cum[2]`。另 [offline_check_side_ptp.py#L283](file:///mnt/rebot/rebotRS/tests/offline_check_side_ptp.py#L283) 把 `alpha=0` 新轨迹当 `1.2` 逆变换致 `slow=0.52` 假失败 | **T3** |
| **P4** | 窄边横抓（`open_axis=long`）在固定 `62mm` 下前脸净空富余 `15~24mm`，但激进缩至 `<48mm` 存扫块风险 | 14 把 `final_pregrasp6d` 逐把几何反算：`short` 长条端推在 `62mm` 前脸净空仅 `+1.8~+5.9mm`（`124542` `-2.5mm`），必须锁死 `62mm`；而 `long` 轴按 `_poses_for_rotation` 精确锚定前脸净空 `c_front=10mm` 并夹紧至 **`[0.048, 0.062] m`**（高块 `>=0.052m`）时，缩短组实测最小净空 **`+10.00 mm`**（`>6mm` 门禁），S7 行程省 `~20%`，默认置 `null` 供分步灰度开启 | **T4** |

---

## 二、分项实施规范（`T1..T5`，按低风险三步序：先 S6 3D 中心 → 再 PTP 收口 → 灰度退刀）

### T1（Step 1A，`~45 行`）：S6 横向中心切纯 3D 顶面投影 + `u_mid` 锚定差分视差公式
- **修改文件**：
  - [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L947-L990)（`ServoContext`）与 [visual_servo.py#L1366-L1401](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1366-L1401)（`_measure_plane2d`）
  - [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2455-L2498)（`servo_ctx` 挂载 `T_hand_eye`）
- **精确实现规范**：
  1. 在 `ServoContext` 末尾新增可选字段 `T_hand_eye: Optional[np.ndarray] = None`（默认 `None` 时行为与现行代码逐位一致，确保 [test_oneshot_servo.py#L851-L885](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py#L851-L885) 等既有单测零回归）；在 [main.py#L2459](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2459) 旁传入 `T_hand_eye=T_hand_eye`。
  2. 提取纯数学辅助函数 `jaw_midline_px_at_depth(u_mid: float, z_cam: float, K: np.ndarray, T_hand_eye: Optional[np.ndarray], fingertip_beyond_tcp_m: float = 0.0) -> float`：
     - 若 `T_hand_eye is None` 或 `z_cam <= 0.0`，直接返回 `float(u_mid)`；
     - 否则计算 `T_tcp2cam = np.linalg.inv(np.asarray(T_hand_eye, dtype=np.float64))`，取指尖中点相机坐标 `p_tip = T_tcp2cam[:3, :3] @ np.array([float(fingertip_beyond_tcp_m), 0.0, 0.0]) + T_tcp2cam[:3, 3]`（`z_tip = float(p_tip[2])`）及进刀轴相机向量 `e_tx = T_tcp2cam[:3, 0]`；
     - 若 `z_tip > 0.05` 且 `abs(float(e_tx[2])) > 0.1`，返回锚定 `u_mid` 的差分透视中线：

$$u_{\text{ref}}(z_{\text{cam}}) = c_x + (u_{\text{mid}} - c_x)\frac{z_{\text{tip}}}{z_{\text{cam}}} + f_x\frac{e_{\text{tx},x}}{e_{\text{tx},z}}\left(1 - \frac{z_{\text{tip}}}{z_{\text{cam}}}\right)$$

     - 性质：`z_cam == z_tip` 时恒等于实拍标定 `u_mid = 673.50 px`，绝不引入手眼静态横偏 `+7.74 px`；`z_cam > z_tip` 时精确补偿景深视差。
  3. 在 `_measure_plane2d` 的 `if cfg.finger_gap_px is not None and bool(ctx.jaw_is_full_open):` 分支内：
     - **优先采用 3D 顶面中心投影**：当 `m.source in ("top_surface", "depth_protrusion")` 时，计算 `p_top_cam = np.linalg.inv(T_cb[:3, :3]) @ (np.asarray(m.xyz_base, dtype=np.float64) - T_cb[:3, 3])`；若 `float(p_top_cam[2]) > 0.0`，令 `z_cam = float(p_top_cam[2])`、`u_obj = float(ctx.K[0, 0]) * float(p_top_cam[0]) / z_cam + float(ctx.K[0, 2])`；
     - **兼容回退**：当 `m.source` 为其他源（如旧单测 `cam_position` 无掩码）时，保留原 `pos[2]` 与 `cpx[0]` 读取逻辑；
     - 计算 `u_ref = jaw_midline_px_at_depth(u_mid, z_cam, ctx.K, ctx.T_hand_eye, ctx.fingertip_beyond_tcp_m)`，用 `(u_obj - u_ref) * z_cam / float(ctx.K[0, 0])` 计算横向误差 `dy_raw`。

### T2（Step 1B，`~65 行`）：RGB `target_lost` 时的纯 3D 深度桌面凸起兜底
- **修改文件**：
  - [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L185-L232)（在 `measure_top_surface_base` 后扩展）
  - [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L89-L94)（`ServoConfig`）、[visual_servo.py#L351-L396](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L351-L396)（`parse_servo_config`）、[visual_servo.py#L1595-L1642](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1595-L1642) 与 [L1981-L2008](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1981-L2008)（`plane2d` `m is None` 兜底）
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L505-L515)（显式配置 `oneshot_depth_fallback: true`）
- **精确实现规范**：
  1. `ServoConfig` 新增 `oneshot_depth_fallback: bool = False`（`parse_servo_config` 缺省 `False` 保证既有 `target_lost` 假世界单测逐位不变，非布尔值抛 `ServoConfigError`；`default.yaml` 设 `oneshot_depth_fallback: true`）。
  2. 在 `base_frame_grasp.py` 新增 `measure_protrusion_top_base(depth_mm, K, T_cam2base, *, target_top_xyz, finger_gap_px=None, max_reassoc_px=250.0, min_height_m=0.012, max_height_m=0.100, band_m=0.008, min_points=80) -> Optional[dict[str, Any]]`：
     - 过滤有效深度 `(mm >= 100) & (mm <= 400) & ~flying_pixels(mm, valid)`，并屏蔽夹爪手指区域（若传入 `finger_gap_px` 则屏蔽 `v >= int(min(finger_gap_px[0][1], finger_gap_px[1][1])) - 10`，否则屏蔽底部 `28%` 行）；
     - 反投影至基座系 `pts_base`，优先调用 `measure_local_table_z(depth_mm, None, K, T_cam2base, target_top_xyz)`（不可用时取视野有效点 `25%` 低分位 Z）得局部桌面 `z_tbl`；
     - 构造凸起二值掩码 `(z_base >= z_tbl + min_height_m) & (z_base <= z_tbl + max_height_m)`，经 `5x5` 形态学开运算去噪后跑 `cv2.connectedComponentsWithStats`；
     - 在面积 `>= min_points` 的连通域中，选质心距 `pred_px = predict_pixel(target_top_xyz, T_cam2base, K)` 最近且距离 `<= max_reassoc_px` 的连通域掩码 `cc_mask`，直接调用原函数 `measure_top_surface_base(depth_mm, cc_mask, K, T_cam2base, erode_px=0, band_m=band_m, min_points=min_points)` 返回 `{x, y, z_top, center_px, n_top, n_used}`。
  3. 在 `visual_servo.py` 的 `plane2d` 首帧（`L1595`）及确认帧（`L1981`）当 `m is None and cfg.oneshot_depth_fallback` 时调用 `measure_protrusion_top_base`：命中则封装轻量占位 `pick`（带 `center_px`、`is_valid=True`、`conf=None`）与 `source="depth_protrusion"` 的 `FrameMeasure`，打印 `[Servo][WARN] oneshot-2d: RGB 未检出目标，启用 3D 深度桌面凸起兜底`，继续正常走 `_measure_plane2d` 对正；多积木同框 RGB 正常检出时完全不触发兜底。

### T3（Step 2，`~45 行`）：根除 `descend` 关节 PTP 7 段回退笛卡尔的三处口径差 + 单测 `alpha` 元数据修复
- **修改文件**：
  - [safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L543-L556)（`_exit_clearance_planner`）
  - [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1259-L1343) 与 [L1285-L1310](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1285-L1310)（`tip_drop` 全包络 + `_make_result` 终点硬下界一致性）
  - [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L321-L323)（`sdk_move` trace mark 记录 `ease_out_alpha`）
  - [offline_check_side_ptp.py](file:///mnt/rebot/rebotRS/tests/offline_check_side_ptp.py#L216-L304)（按真实 `ease_out_alpha` 元数据校验）
- **精确实现规范**：
  1. **修复 `safe_exit._exit_clearance_planner` 配置层级错读**：[safe_exit.py#L544-L556](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L544-L556) 将 `ikc` 改为 `dict(gcfg.get("ik_candidates") or ((cfg or {}).get("grasp_pipeline") or {}).get("ik_candidates") or {})`，且 `half_thickness_m` 依次取 `ikc.get("finger_half_thickness_m")` → `(gcfg.get("attitude_select") or {}).get("finger_half_thickness_m")` → `0.008`（消除 `ikc={}` 误回退 `0.010m` 吃掉的 `1.82mm`）。
  2. **对齐 S6 `tip_drop` 与 `ArmPlanner` 的 `FingerGeom` 8 顶点全包络**：[visual_servo.py#L1259-L1266](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1259-L1266) 在 `R_g is not None` 时，复用 `FingerGeom(half_span_m=float(ctx.finger_half_span_m), beyond_tcp_m=float(ctx.fingertip_beyond_tcp_m), half_thickness_m=float(ctx.finger_half_thickness_m)).points_local()` 计算：
     `tip_drop = max(0.0, float(-np.min((pts_local @ R_g[:3, :3].T)[:, 2])))`
     （当 `R_g[2, 1] == 0` 时与原 `fingertip_floor_drop_m` 数值完全一致，既有 [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py) 全部断言不变；当 `h=±15°` 横滚使 `|R_g[2, 1]| > 0` 时，自动计入 `half_span_m * |R_g[2, 1]|` 的 `4.1~5.0mm` 低侧手指下沉，与 `_home_leg_clearance` 逐点一致）。
  3. **消除确认帧刷新 `live_table_z` 后死区/日志帧未补齐 `cum[2]` 的自相矛盾**：在 `visual_servo.py` 的 `_make_result()` 内（仅当 `plane2d and converged and result_applied and result_offset is None and live_table_z is not None` 时），计算最终桌面硬下界 `final_floor_z = float(live_table_z) + max(palm_drop + float(cfg.oneshot_live_table_clear_m), tip_drop + float(ctx.fingertip_clearance_m) + 0.001)`；若 `zg + float(cum[2]) < final_floor_z - 1e-6`：
     - 若 `ctx.ik_precheck is None or ctx.ik_precheck((xg + float(cum[0]), yg + float(cum[1]), final_floor_z, rxg, ryg, rzg))`，则将终点 `cum[2] = final_floor_z - zg` 并更新 `cum_norm`（仅抬高 S7 推入终点 Z 满足硬下界，不额外触发预抓取移动）；
     - 否则不改 `cum[2]`，防止不可达位姿下发。
  4. **补齐 `sdk_move` trace `ease_out_alpha` 元数据并修复 `DescendProfileTraceTests`**：
     - [grasp_driver.py#L322](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L322)：改为 `tr.mark("sdk_move", duration_s=duration, ease_out_alpha=float(ease_out_alpha))`；
     - [offline_check_side_ptp.py#L225](file:///mnt/rebot/rebotRS/tests/offline_check_side_ptp.py#L225)：`_trace_descend_segments` 同步提取 `rec_alpha`（优先读 `nxt.get("meta", {}).get("ease_out_alpha")`，若为 `None` 则读紧随其后的 `idle` mark `marks[k + 2].get("meta", {}).get("ease_out_alpha")`）；在 `test_descend_retimed_alpha0_within_caps_less_stick` 中，当 `rec_alpha is None or float(rec_alpha) <= 0.0`（即该段录制时本就是 `alpha=0` 未扭曲轨迹）时，直接断言录制段 `pk_rec < cap_deg_s`，跳过针对 `alpha=1.2` 旧轨迹的 `_unwrap_ease_out` 逆变换比对；仅当 `rec_alpha > 0.0` 时执行 `_unwrap_ease_out(Q, alpha=float(rec_alpha))` 全套断言。

### T4（Step 3，`~50 行`）：保守前脸净空自适应退刀（`[0.048, 0.062] m`，`c_front=10mm`，默认 `null` 关闭）
- **修改文件**：
  - [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L215-L250) 与 [L635-L682](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L635-L682)
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L350-L355)
- **精确实现规范**：
  1. 在 `default.yaml` 的 `attitude_select.param_sweep` 下新增灰度配置项（**默认 `null` 关闭，确保 Step 1/2 上线时退刀距离与现行 `0.062 m` 100% 逐位一致**，待 Step 1/2 真机验证通过后改 `0.010` 一键开启灰度）：
     ```yaml
     pregrasp_front_clear_m: null       # Step 3 灰度开关：null=固定 pregrasp_offset_m(0.062)；设为 0.010 启用前脸 10mm 净空自适应
     pregrasp_offset_min_m: 0.048       # 自适应退刀硬下限 48mm（严禁低于 48mm）
     pregrasp_high_block_min_m: 0.052   # 高块（高度 > 0.050m）退刀下限 52mm
     ```
  2. 在 `attitude_candidates.py` 新增纯函数 `compute_adaptive_pregrasp_offset_m(*, default_offset_m: float, front_clear_m: Optional[float], tilt_rad: float, heading_offset_rad: float, open_axis: str, jaw_width_m: Optional[float], object_length_m: Optional[float], block_height_m: Optional[float] = None, forward_push_m: float = 0.0, fingertip_beyond_tcp_m: float = 0.0, finger_half_thickness_m: float = 0.008, offset_min_m: float = 0.048, high_block_min_m: float = 0.052) -> float`：
     - 若 `front_clear_m is None`（默认关闭）或尺寸缺失/非正或 `math.sin(tilt_rad) <= 0.2`，直接返回 `float(default_offset_m)`；
     - 令 $W = \min(\text{jaw\_width\_m}, \text{object\_length\_m})$、$L = \max(\text{jaw\_width\_m}, \text{object\_length\_m})$；当 `open_axis == "long"`（横夹长边，沿窄边进刀）时 $a_{\text{in}} = W/2, a_{\text{open}} = L/2$，当 `open_axis == "short"` 时 $a_{\text{in}} = L/2, a_{\text{open}} = W/2$；
     - 按 [base_frame_grasp.py#L1121-L1129](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1121-L1129) `_poses_for_rotation` 严格几何关系计算进刀投影半厚与退刀量：

$$a_{\text{proj}} = a_{\text{in}}|\cos\Delta\psi| + a_{\text{open}}|\sin\Delta\psi|,\quad d_{\text{raw}} = d_{\text{push}} + d_{\text{tip}} + \frac{a_{\text{proj}} + c_{\text{front}} + h_{\text{thk}}\cos\theta}{\sin\theta}$$

     - 下界取 `lo = max(float(offset_min_m), float(high_block_min_m) if (block_height_m is not None and block_height_m > 0.050) else float(offset_min_m))`，返回 `float(np.clip(d_raw, lo, float(default_offset_m)))`（永不超过 `default_offset_m = 0.062 m`，永不低于 `0.048 m`）。
  3. 在 `iter_param_candidates`（`L638-L680`）对每个候选调用该函数得到 `cand_pre_off` 传入 `_poses_for_rotation` 与 `pregrasp_offset_m`（`front_clear_m=None` 时与原代码逐位相同）。

### T5（`~95 行`）：全量离线回放单测与验收脚本
- **修改/新增测试文件**：
  - 扩展 [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py)：
    1. 测试 `jaw_midline_px_at_depth`：`z_cam == z_tip` 时恒等于 `u_mid = 673.50 px`（零手眼静态偏置），`z_cam = 188.7 mm` 时输出预期透视偏移，且 `T_hand_eye=None` 保持旧单测逐位不变；
    2. 测试 `m.source == "top_surface"` 时横向误差取自 `m.xyz_base` 的 3D 顶面反投影而非偏斜的 RGB `center_px`；
    3. 合成“顶面贴黑白棋盘码致 `detect(color)=[]`、但深度图存在 `30×30×60mm` 桌面凸起柱”场景，断言 `oneshot_depth_fallback=True` 成功恢复 `source="depth_protrusion"` 并给出 `< 1.5 mm` 精度的 `dy_raw` 与 `z_top`，且 `oneshot_depth_fallback=False` 仍报 `target_lost`；
    4. 测试确认帧（`iter_1`/`iter_2`）当 `live_table_z` 升高 `+3.5 mm` 且残余落入 `5 mm` 死区时，`_make_result()` 自动补齐 `final_grasp6d[2] >= final_floor_z`；
    5. 扫描 `Log/stop/2026112*` 存量 `62mm` servo 帧（存在时运行，CI 无 `Log/` 自动 skip）输出新旧 `dy_raw` 对比统计。
  - 新增/扩展 [test_phase3_ptp_and_pregrasp.py](file:///mnt/rebot/rebotRS/tests/test_phase3_ptp_and_pregrasp.py)：
    1. 验证 `_exit_clearance_planner` 正确读取 `grasp_pipeline.grasp.ik_candidates.finger_half_thickness_m == 0.008`；
    2. 若存在 `Log/trace/20261123-124608_exit.npz` 与 `Log/stop/20261123-12*`，回放全部 7 段曾回退的 `descend` 工况，验证经 T3 修正后目标 `grasp6d` 在 `_home_leg_clearance` 下 **7/7 全部通过（`clr_why is None`）**；
    3. 回放 14 把 `12:xx` `--side` 真机日志（无 `Log/` 时用内置 14 组实测几何表执行），验证 `compute_adaptive_pregrasp_offset_m(..., front_clear_m=0.010)` 在 `[0.048, 0.062]` 下：**无任何一把缩短候选的真实指尖前脸净空 `< 6.0 mm`（`long` 轴缩短组实测最小值 `>= +10.0 mm`），且 `short` 长条组保持 `0.062 m` 不变**。

---

## 三、验收门禁（SWE 交付前必跑全绿）

```bash
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/offline_check_side_ptp.py \
  tests/test_oneshot_servo.py \
  tests/test_phase3_ptp_and_pregrasp.py \
  tests/test_attitude_select.py \
  tests/test_poses_for_rotation.py \
  tests/test_gripper_safety.py \
  tests/test_base_frame_grasp.py
```

**逐条必测断言点与交付要求**：
1. 上述全部测试集 **0 failure, 0 error**（不得弱化或跳过既有契约断言）；
2. [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 退出码 `0`；
3. 按 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1 交付说明中必须完整列出：**复用了哪些现有文件、函数或常量、所在行号，以及本次修改了什么**；
4. 真机上线按 **Step 1（S6 纯 3D + 深度兜底）→ Step 2（65° 全 PTP 收口）→ Step 3（再改 `pregrasp_front_clear_m: 0.010` 灰度自适应退刀）** 顺序验证。
