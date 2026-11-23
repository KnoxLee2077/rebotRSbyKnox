# SWE 任务书：`--side` S6「上下+左右 2D 自适应 + 实时桌面防碰」与横竖隔离 + S7 柔刹收口

- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测：`tests/`）
- **强制 Python 解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁用系统裸 `python3`）
- **协作与安全红线**：严格遵守 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1（原函数/原常量扩展，禁复制重建，交付列复用清单）、§3（[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 退出码 `0` + 离线测试全绿）、§4（严禁反馈丢失回退 `0.0`、严禁半空失能、严禁放大 `kd`）。
- **严禁触碰边界**：
  1. **严禁修改** `utils/safe_exit.py`、`utils/smooth_motion.py`、`utils/arm_planner.py`；
  2. **严禁开启** `side_observe_azimuth_blend`（保持 `0`，昨晚真机已证实 `0.5` 引发观察位 `J5/J6` 甩腕）；
  3. **严禁恢复**已证伪的 J1 积分摩擦 `tau_i` 或 `fs_assist_nm`；严禁在非 `top` 姿态挂载竖直像素框 `wrap_check`（`finger_gap_px`）。

---

## 一、实测病根与量化依据（基于 `2026-11-22 17:05~17:08` 十把真机 RGB-D + `500Hz` 波形）

| 编号 | 实测病根 | 量化证据（真实日志与波形回放） | 对应任务 |
|---|---|---|---|
| **P1** | 全局防擦桌参数误伤普通纵向 `main.py`（抓太浅 + 斜插拒抓） | 全局 `min_base_z_m: 0.020` 把纵向竖抓 [170627](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-170627_orange_rectangular_block/info.json)（`z_top=16.0mm`）与 [170703](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-170703_red_rectangular_block/info.json)（`z_top=23.9mm`）强行架高至 `z_grp=28.3~28.7mm`；全局 `mode: oneshot` 取消竖直水平移位对准，斜插滞后 `5.8mm` 触发 `170703` `wrap_check_fail` | **T1 + T2** |
| **P2** | 写死 `table_z=0` 无法适应全臂展桌面高度漂移；`16.5cm` 贴脸改深度致空抓 | 10 把 S6 深度图实测：真实局部桌面 `z_tbl` 从近处 **`-6.1mm`**（`r=0.36m`）漂移至远处 **`+10.5mm`**（`r=0.60m`），写死保底近处抓空、远处擦桌；且 `50mm` 退刀下 `cam_z=162~167mm` 踩双目盲区边缘（`170515` 块面深度有效率仅 `17%`），[170645](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-170645_red_rectangular_block/at_grasp.jpg) 平视前立面把进刀深度往回拉 **`-18.7mm`** 致 `empty_grasp` | **T1 + T2** |
| **P3** | S7 推入过猛刹不住（末端冲至 `212mm/s`、过冲 `+7.8mm` 并猛烈回弹） | [20261122-170841_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261122-170841_exit.npz) 实测：`0.75s` 对称五次使真机冲刺速度飙至 **`145~212.4 mm/s`**，6/10 把发生 **`+4.3~+7.8mm`** 惯性过冲并以 `-58mm/s` 回弹；且 [grasp_flow.py#L976](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L976)+[L1858](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1858) 用被平移的假 `pre6d` 漏算斜跨距离，叠加 `170724` 直线偏差 `3.65mm > 3.0mm` 退回笛卡尔致 J4 减速度炸至 `7.1 rad/s²` | **T1 + T3** |
| **P4** | `_monitor_tick` 丢反馈时误调 `get_positions()` 伪造 `0.0` | [grasp_driver.py#L360-L365](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L360-L365) 在 `qm is None`（`st=None`）时回退 `ag.get_positions()`，违反 `AGENTS.md §4` 安全红线并致 `test_gripper_safety.py` 失败（`1 != 0`） | **T4** |

---

## 二、分项实施规范（`T1..T5`，坚持原函数扩展、零复制）

### T1（`~22 行`）：横竖配置彻底解耦 + S7 柔刹参数 + 锁定 `blend: 0` 注释
- **文件**：[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)
- **精确改动**：
  1. [L191](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L191) `min_base_z_m: 0.020` → **`0.015`**（恢复普通 `main.py` 与 `top` 竖抓原始基准；`--side` 改由 S6 实时局部桌面动态防碰接管，不再写死抬高全局高度）。
  2. [L229](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L229) `descend_lin_vel_m_s: 0.068` → **`0.050`**；[L239](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L239) `descend_min_duration_s: 0.75` → **`1.05`**；[L258](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L258) `descend_settle_s: 0.15` → **`0.25`**（`62mm` 侧推约 `1.24s`，指令峰值线速由 `155mm/s` 压至 `~93mm/s`，峰值减速度降 `-67%`，留足 `0.25s` 阻尼停稳）。
  3. [L310](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L310) `param_sweep.pregrasp_offset_m: 0.050` → **`0.062`**（退后 `12mm` 使 S6 相机物距由 `16.2cm` 盲区悬崖退回 `~18cm` 稳定深度区）。
  4. [L417-L421](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L417-L421) 保持 `side_observe_azimuth_blend: 0` 不变，更新注释说明：`2026-11-21 真机实测 0.5 引发观察位 J5/J6 耦合甩腕，锁定为 0（纯径向观察）`。
  5. [L442-L448](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L442-L448) `visual_servo` 段：
     - `mode: iterative`（**恢复普通 `main.py` 与 `top` 竖抓原 3 轮水平移位对准 + 正上方直落**）；
     - 保留 `oneshot_limit_m: 0.018`、`oneshot_settle_s: 0.15`、`oneshot_non_top: true`；
     - 新增非竖直 S6 截面 2D 自适应参数：
       ```yaml
       oneshot_plane_2d: true             # 非 top 启用截面 2D（左右 tool_y + 上下 Z + 实时桌面防碰，锁死前后 tool_x）
       oneshot_side_insertion_m: 0.015    # 横抓期望咬合深度：实测积木顶面往下 15mm（30mm 块正中腰）
       oneshot_z_down_limit_m: 0.012      # S6 单次最大下探幅度 12mm
       oneshot_z_up_limit_m: 0.018        # S6 单次最大上抬幅度 18mm
       oneshot_live_table_clear_m: 0.009  # 实时局部桌面之上（含指尖与绿色掌壳）最小安全余量 9mm（扣除 ~3.5mm 重力下沉后真机余量 >=5.5mm）
       ```

---

### T2（`~65 行`）：`--side` S6「上下 `Z` + 左右 `tool_y` 截面 2D 自适应 + 实时局部桌面动态防碰」
- **文件 1**：[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py)
  1. **扩展配置与上下文（原 dataclass 末尾追加默认值，零破坏旧调用）**：
     - [ServoConfig](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L39-L64) 追加：
       `oneshot_plane_2d: bool = False`、`oneshot_side_insertion_m: float = 0.015`、`oneshot_z_down_limit_m: float = 0.012`、`oneshot_z_up_limit_m: float = 0.018`、`oneshot_live_table_clear_m: float = 0.009`；并在 [parse_servo_config](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L242-L265) 复用 `_check_float` 与 bool 校验（范围均为 `(0, 0.050]`，`oneshot_live_table_clear_m` 为 `[0.003, 0.040]`）。
     - [ServoContext](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L813-L840) 追加：`finger_half_thickness_m: float = 0.008`。
     - [ServoResult](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L865) 追加：`live_table_z_m: Optional[float] = None`，并在 `ServoLogger.summary_dict`（非 `None` 时写入 `"live_table_z_m"`）落盘供复盘。
  2. **新增实时局部桌面高度测量纯函数 `measure_local_table_z`**：
     ```python
     def measure_local_table_z(
         mask: Optional[np.ndarray],
         depth_mm: np.ndarray,
         K: np.ndarray,
         T_cam2base: np.ndarray,
         *,
         fallback_z_m: Optional[float] = 0.0,
         max_dev_m: float = 0.035,
         min_points: int = 80,
     ) -> Optional[float]:
     ```
     - 若 `mask is None` 或尺寸不匹配返回 `None`；
     - 环形桌面区域：`m_u8 = (mask > 0).astype(np.uint8)`，`inner = cv2.dilate(m_u8, np.ones((21, 21), np.uint8))`，`outer = cv2.dilate(m_u8, np.ones((141, 141), np.uint8))`，`ring = (outer > 0) & (inner == 0)`；
     - **物理防干扰过滤**：① `ring[int(depth_mm.shape[0] * 0.70):, :] = False`（剔除画面底部夹爪双指遮挡）；② `valid = ring & (depth_mm >= 110) & (depth_mm <= 400)`（剔除深度盲区与桌外地面深坑，如 `170607` 的 `-686mm`）；
     - 若有效点数 `< min_points` 返回 `None`；反投影到基座系得 `z_vals = pts_base[:, 2]`，取 `[10%, 70%]` 分位区间内的中位数 `z_tbl`（抗邻近第二块积木干扰）；
     - 若 `fallback_z_m is not None` 且 `abs(z_tbl - float(fallback_z_m)) > float(max_dev_m)`，返回 `None`；否则返回 `float(z_tbl)`。
  3. **扩展 [run_visual_servo](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1162-L1285) 的 `oneshot` 分支支持 `cfg.oneshot_plane_2d`**：
     - 当 `cfg.oneshot_plane_2d` 为 `False` 时：保持现有 `raw3` / `n_axes` 逻辑逐位不变；
     - 当 `cfg.oneshot_plane_2d` 为 `True` 时（强制 3 轴输出 `out_axes = 3`，不受 `cfg.adjust_axes="xy"` 截断）：
       - 由 `pose6d_to_mat4(*grasp6d)[:3, :3]` 取 `tool_x = R[:, 0]`、`tool_y = R[:, 1]`、`tool_z = R[:, 2]`；
       - **左右居中 `d_lat`（锁死 `tool_x` 进刀深度 `= 0`）**：`u_lat = np.array([tool_y[0], tool_y[1], 0.0], dtype=np.float64)`，归一化后 `d_lat_raw = float(np.dot(m.xyz_base - target, u_lat))`，`d_lat = float(np.clip(d_lat_raw, -cfg.oneshot_limit_m, cfg.oneshot_limit_m))`；
       - **上下高度 `dz` + 实时双包络防碰桌（指尖 + 绿色掌壳 `pla7_green`）**：
         调 `live_tbl = measure_local_table_z(m.pick.mask, depth, ctx.K, T_cam2base, fallback_z_m=ctx.table_z_m)`；
         `base_tbl = float(ctx.table_z_m) if ctx.table_z_m is not None else 0.0`；
         `eff_tbl = live_tbl if live_tbl is not None else base_tbl`；
         `tip_drop = float(ctx.fingertip_beyond_tcp_m) * abs(float(tool_x[2])) + float(ctx.finger_half_thickness_m) * abs(float(tool_z[2]))`；
         `palm_drop = max(0.0, 0.034 * abs(float(tool_z[2])) - 0.085 * abs(float(tool_x[2])))`；
         `z_floor_live = max(eff_tbl + max(tip_drop, palm_drop) + float(cfg.oneshot_live_table_clear_m), base_tbl + 0.008)`；
         `z_want = float(m.xyz_base[2]) - float(cfg.oneshot_side_insertion_m)`；
         `dz_raw = max(z_want, z_floor_live) - float(zg)`；
         `dz = float(np.clip(dz_raw, -cfg.oneshot_z_down_limit_m, cfg.oneshot_z_up_limit_m))`；
       - 组装 `raw_axes = np.array([d_lat_raw * u_lat[0], d_lat_raw * u_lat[1], dz_raw], dtype=np.float64)`，`step = np.array([d_lat * u_lat[0], d_lat * u_lat[1], dz], dtype=np.float64)`，`raw_norm = float(np.linalg.norm(step))`；
       - 复用后续同一套死区判断（`< cfg.convergence_threshold_m` 返回 `(0.0, 0.0, 0.0)`）、`dry_run`、`ctx.ik_precheck`（全量 `step` → `0.5 * step` → 回退零偏移）及日志打印（打印 `lat`、`dz`、`z_tbl`、`z_top`），注意 `_make_result()` 返回 `offset=tuple(float(x) for x in cum[:3])` 及 `live_table_z_m=live_tbl`。
- **文件 2**：[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)
  1. [L2164-L2169](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2164-L2169)：改为
     ```python
     run_s6_servo = bool(vs_cfg.enabled and (not att_non_top or vs_cfg.oneshot_non_top))
     run_top_wrap_retry = bool(vs_cfg.enabled and not att_non_top)
     eff_vs_cfg = (
         dataclasses.replace(vs_cfg, mode="oneshot")
         if (att_non_top and vs_cfg.oneshot_non_top)
         else vs_cfg
     )
     ```
     （`import dataclasses` 若未导入则补入模块顶部；`servo_logger.set_config(eff_vs_cfg)`、`dry_run` 与 `pregrasp_adjust_hook` 内的 `run_visual_servo` 统一传 `eff_vs_cfg`，`wrap_check`/`retry` 仍仅在 `run_top_wrap_retry` 下用 `vs_cfg`）。
  2. [ServoContext 构造处 L2306-L2333](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2306-L2333) 补传：
     `finger_half_thickness_m=(float(att_cfg.finger_half_thickness_m) if (att_cfg is not None and att_cfg.finger_half_thickness_m is not None) else float((grasp_cfg.get("ik_candidates") or {}).get("finger_half_thickness_m", 0.008)))`。
  3. `servo_state` 记录 `servo_state["live_table_z_m"] = res.live_table_z_m`（默认 `None`），并在调用 `_execute_grasp`（[L2570-L2619](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2570-L2619)）时传入 `live_table_z_fn=lambda: servo_state.get("live_table_z_m")`。

---

### T3（`~20 行`）：修复 S7 真实起点行程计算 + 透传实时 `table_z_m` 给 PTP 门禁 + 放宽直线度上限至 `6mm`
- **文件**：[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)
  1. [_pregrasp_ptp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L462-L544)：新增关键字参数 `table_z_m: Optional[float] = None`；在 `planner = _exit_clearance_planner(controller, cfg)` 非空后，若 `table_z_m is not None and hasattr(planner, "table_z_fn")`，设置 `planner.table_z_fn = lambda _x, _y, _tz=float(table_z_m): _tz`（零修改 `safe_exit.py` / `arm_planner.py`，使推入段间隙检查对齐 S6 实测局部桌面高度）。
  2. [_attempt_close](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L951-L1025)：
     - 新增关键字参数 `live_table_z_m: Optional[float] = None`；
     - 在 [L986](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L986) 取得实机 `T_start` 后，用真实物理起点重算下限：
       ```python
       start_p6d = (float(T_start[0, 3]), float(T_start[1, 3]), float(T_start[2, 3])) + tuple(pre6d[3:])
       nominal_s = max(nominal_s, descend_nominal_s(start_p6d, grasp6d, descend_lin_vel_m_s, descend_min_duration_s))
       dur_grasp = nominal_s
       ```
       （注意：无 `_model`/`_running` 的离线假控制器不进该 `if`，保持 `test_descend_lin_vel.py` 契约逐位不变）；
     - 在 [L1016-L1019](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1016-L1019) 调用 `_pregrasp_ptp` 时，将 `max_line_dev_m=0.003` 放宽为 **`max_line_dev_m=0.006`**（修复 `170724` `3.65mm` 误回退），并传入 `table_z_m=live_table_z_m`。
  3. [_execute_grasp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1597) 新增关键字参数 `live_table_z_fn: Optional[Callable[[], Optional[float]]] = None`，在 [L1870](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1870) 调用 `_attempt_close` 时透传 `live_table_z_m=(live_table_z_fn() if live_table_z_fn is not None else None)`。

---

### T4（`~4 行`）：修复 `_monitor_tick` 丢反馈回退 `0.0` 安全红线缺陷
- **文件**：[grasp_driver.py#L360-L365](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L360-L365)
- **精确改动**：当 `ag` 具备 `_mm` 与 `_jcfgs` 缓存接口时，`qm = self._cached_arm_q(poll=True)` 返回 `None` 代表存在电机快照缺失（`st is None`），**必须立即 `return` 跳过本拍**（严守 `AGENTS.md §4`，禁止调 `ag.get_positions` 触发总线发送/SDO 或伪造 `0.0`）；仅当离线桩无 `_mm`/`_jcfgs` 属性时才回退 `ag.get_positions(request_feedback=False)`。

---

### T5（`~45 行`）：同步登记与离线单元测试
1. **[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)**：在头部 `ALLOWED_LOCAL_MODS` 注释台账中补记 `2026-11-22` S6 截面 2D + 横竖解耦 + `_monitor_tick` 修复。
2. **[test_gripper_safety.py](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py)**：验证 `TestMonitorTick::test_missing_state_never_synthesizes_zero` 恢复全绿（`14/14 OK`）。
3. **[test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py)**：
   - 更新 `test_default_yaml_carries_oneshot` 对齐横竖解耦后的 `default.yaml`（`vs.mode == "iterative"`、`vs.oneshot_non_top is True`、`vs.oneshot_plane_2d is True`、`min_base_z_m == 0.015`）；
   - 新增 `OneshotPlane2DAndLiveTableTests` 覆盖 4 条核心契约：
     ① **前后深度屏蔽 + 左右保留**：构造横抓 `R`（`tilt=65°`），注入沿 `-tool_x` 拉偏 `-18mm` + 沿 `tool_y` 偏 `+10mm`，断言 `oneshot_plane_2d=True` 输出的 `step[:2]` 在 `tool_x[:2]` 投影 `< 1e-6`、在 `tool_y[:2]` 投影 `== +10mm`；
     ② **高桌面动态抬升防擦桌**：注入局部桌面深度使 `z_tbl = +12mm`、`z_top = +42mm`，断言 `zg` 自动上抬（`dz > 0`）且指尖与掌壳最低点离 `z_tbl` 均 `>= 9mm`；
     ③ **低桌面动态下探抓腰心 + 深坑噪点过滤**：注入 `z_tbl = -5mm`、`z_top = +25mm` 并在环形区混入 `depth=800mm`（`-680mm` 地面噪点），断言噪点被 `[110, 400]mm` 窗滤除且 `dz < 0` 下探抓向腰心；
     ④ **PTP 局部桌面透传**：验证 `_pregrasp_ptp(..., table_z_m=-0.005)` 将 `planner.table_z_fn(0, 0)` 更新为 `-0.005`。

---

## 三、验收门禁（交付前必须全部退出码 `0`）

```bash
# 1. 上游快照与 ALLOWED_LOCAL_MODS 逐字节校验
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 2. 环境自检
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py

# 3. 既有视觉伺服契约全集（16 项断言零破坏）
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py

# 4. 单元测试套件（含安全红线单测 + S6 2D 新单测 + 侧抓/平滑推入全集）
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/test_gripper_safety.py \
  tests/test_oneshot_servo.py \
  tests/test_descend_lin_vel.py \
  tests/test_smooth_descend.py \
  tests/test_poses_for_rotation.py \
  tests/test_attitude_select.py \
  tests/test_side_observe_pose.py \
  tests/test_side_flag.py
```

### 交付要求
按 `AGENTS.md §1` 列出完整**复用清单**（文件、函数/常量、行号、扩展内容）及修改行号汇总。
