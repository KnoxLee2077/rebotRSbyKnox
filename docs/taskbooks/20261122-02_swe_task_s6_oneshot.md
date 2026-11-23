# SWE 任务书：S6「一帧静拍 · 直修终点」近距无抽搐微调（横竖通用）

- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测：`tests/`）
- **强制 Python 解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁用系统 `python3`）
- **前置红线**：遵守 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1（原函数扩展，禁复制，列复用清单）、§3（[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 退出码 `0` + 既有及新增离线测试全绿）、§4（电机安全底线）。
- **严禁触碰**：`utils/safe_exit.py`、`utils/smooth_motion.py`、`utils/arm_planner.py`；严禁在 `--side` 下关闭 `reobserve`、开启 `plane_correction` 或在非 `top` 姿态启用竖直像素框 `wrap_check`。

---

## 一、实测病根与交叉核实补漏（基于 `Log/servo/` 19 组真机日志 + 代码逐行核对）

| 编号 | 实测病根 / 交叉核实盲区 | 量化证据与代码定位 | 对应任务 |
|---|---|---|---|
| **P0** | `_pregrasp_ptp` 直线度检查与 `500Hz` 控制环共享 `controller._data` | [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L552) 主线程调 `framesForwardKinematics(model, controller._data)` 与 `500Hz` `_loop_cb` 无锁调 `compute_generalized_gravity(..., self._data)` 存在 C++ `pinocchio.Data` 读写竞争 | **T0** |
| **P1** | 旧 `visual_servo` 多步微移抽搐且耗时 `2.4s`，`--side` 缺失 S6 | `193633`/`193656`/`191512` 实测 3 轮耗时 **`2.38~2.41 s`**，第 1 帧已看准（`5~17mm`），但 `5~10mm` 微步落入行星电机静摩擦死区触发自激横跳（`-6.8mm → +5.8mm`）或移出 `80px` 跟丢（`190425`）；`--side` 因 `att_non_top` 全关导致大翻腕后 `6~12mm` 残差无修正 | **T1 + T2 + T3** |
| **P2** | **核实盲区 ①**：挂载 `pregrasp_adjust_hook` 时外部 `pregrasp_settle_s` 被跳过 | [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1813) 写为 `if pregrasp_adjust_hook is None: _wait_settle(...)`；若不在 `oneshot` 拍帧前内部等待停稳，将在大翻腕结束 `0 ms` 未稳瞬间抓拍 | **T2** |
| **P3** | **核实盲区 ②**：[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1939-L2115) 将 `hook` 与竖直像素框 `wrap_check` 绑死在同一分支 | 若直接对 `--side` 放开原分支，闭爪前会触发基于竖直像素框 `finger_gap_px` 的 `wrap_check` 误判失败拒抓；必须只对非 `top` 挂载 `oneshot` 测偏 `hook`，保持 `pre_close_check`/`retry` 仅 `top` 生效 | **T3** |
| **P4** | **核实盲区 ③**：斜视下退化源 `cam_position`/`rgb_centroid` 含前立面拉偏 + 修正点无 IK 预检 | `--side` 斜视掩码含积木前立面，一旦 `top_surface` 退化到 2D 质心会把目标往相机拉偏 `12~18mm` 抵消前推；且 [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L735) 漏传 `erode_px/band_m/min_points`；`hook` 返回偏移前需预检 IK 防边界 `ik_failed` | **T2 + T3** |

---

## 二、分项实施规范（T0～T4，合计约 90 行）

### T0：`_pregrasp_ptp` 局部 `pinocchio.Data` 线程隔离热修（~2 行）

修改 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L552-L554)：
- 将 `data = controller._data` 改为 `data = model.createData()`（若离线假模型无 `createData` 则回退 `controller._data`：`data = model.createData() if hasattr(model, "createData") else controller._data`），彻底隔离 `500Hz` 重力前馈线程。

---

### T1：`ServoConfig` 与 `config/default.yaml` 扩展 `oneshot` 模式（~20 行）

1. **[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L38-L57) `ServoConfig` 与 [L138-L215](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L138-L215) `parse_servo_config`**：
   - 在 `ServoConfig` 末尾新增带缺省值的字段（保持既有 `ServoConfig(...)` 单测构造与 [visual_servo_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py#L276) 相等断言 100% 兼容）：
     - `mode: str = "iterative"`（合法值 `"iterative" | "oneshot"`；缺失或 `None` 归一为 `"iterative"`，其余类型/字符串抛 `ServoConfigError("mode: ...")`）
     - `oneshot_limit_m: float = 0.018`（范围 `(0.0, 0.050]`，缺失/`None` 取 `0.018`，非法抛 `ServoConfigError("oneshot_limit_m: ...")`）
     - `oneshot_settle_s: float = 0.15`（范围 `[0.0, 2.0]`，缺失/`None` 取 `0.15`，非法抛 `ServoConfigError("oneshot_settle_s: ...")`）
     - `oneshot_non_top: bool = False`（`bool`，缺失/`None` 取 `False`，非 `bool` 抛 `ServoConfigError("oneshot_non_top: ...")`）
2. **[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L439-L459) `visual_servo`**：
   - 新增配置（死区直接复用现有 `convergence_threshold_m: 0.003` = `3 mm`）：
     ```yaml
     visual_servo:
       enabled: true
       mode: oneshot             # iterative | oneshot（一帧静拍直修终点，0 微步移动）
       oneshot_limit_m: 0.018    # 单帧最大修正幅值 18mm
       oneshot_settle_s: 0.15    # 拍帧前停稳窗口（弥补 hook 挂载跳过的 pregrasp_settle_s）
       oneshot_non_top: true     # 允许 oblique/side 横抓在 pregrasp 执行纯 3D 静拍修终点
     ```

---

### T2：`visual_servo.py` 实现一帧静拍测偏与参数透传（~38 行）

1. **修复顶面参数透传**（[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L670-L748) `measure_object_base`）：
   - 增加可选关键字参数 `erode_px: int = 3, top_band_m: float = 0.008, min_cloud_points: int = 30`，在 L735 传入 `measure_top_surface_base(depth_mm, pick.mask, K, T, erode_px=erode_px, band_m=top_band_m, min_points=min_cloud_points)`；`run_visual_servo` 调用处从 `ctx` 透传这三个字段。
2. **扩展 `ServoContext`**（[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L777-L798)）：
   - 末尾增加两个可选字段（默认不变，旧调用零破坏）：
     - `ik_precheck: Optional[Callable[[tuple[float, ...]], bool]] = None`（校验修正后 `grasp6d` 是否 IK 可达）
     - `allowed_sources: tuple[str, ...] = ("top_surface", "cam_position", "rgb_centroid")`
3. **在 `run_visual_servo` 内支持 `cfg.mode == "oneshot"` 分支**（[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L957-L1030)，原函数扩展，复用同一安全门禁与 `ServoLogger`）：
   - 通过 `estop_present()` 与 `feedback_ok()` 门禁后：
     1) 若 `not dry_run and cfg.oneshot_settle_s > 0.0`：先调 `ctx.sleep(cfg.oneshot_settle_s)` 并 `ctx.estop_check()`（确保 S5 翻腕到位停稳后再取帧）。
     2) 取 1 帧（最多重试 `cfg.max_frame_failures` 次应对瞬时空帧），调 `measure_object_base(..., sources=ctx.allowed_sources, erode_px=ctx.mask_erode_px, top_band_m=ctx.top_band_m, min_cloud_points=ctx.min_cloud_points)`。未关联到目标则记 `Termination.TARGET_LOST`、返回零偏移（下游照常按原 `grasp6d` 抓取，不抛异常）。
     3) 计算 `raw3 = filter_axes(m.xyz_base - target, cfg.adjust_axes)`（或 `pixel_ref`），`raw_norm = norm(raw3)`：
        - 若 `raw_norm < cfg.convergence_threshold_m`（`< 3 mm` 死区）：记录 `step = 0`、`converged = True`、`reason = Termination.CONVERGED`，返回零偏移（`res.offset = (0.0, 0.0)` → `hook` 视为无需偏移或原值不变）。
        - 否则按 `step = clamp_norm(raw3, cfg.oneshot_limit_m)` 限幅（`≤ 18 mm`）。
     4) **IK 预检与折半回退**（非 `dry_run` 且 `ctx.ik_precheck is not None`）：
        构造候选 `cand_g6d = (xg + step[0], yg + step[1], zg + step[2], rxg, ryg, rzg)`：
        - 若 `ctx.ik_precheck(cand_g6d)` 为 `False`，试一次折半 `half = 0.5 * step`（当 `norm(half) >= cfg.convergence_threshold_m` 且 `ctx.ik_precheck(grasp6d + half)` 为 `True` 时采用 `step = half`）；
        - 若仍不可达：打印 `[Servo][WARN] oneshot 修正点 IK 不可达，回退原 grasp6d`，记 `step = 0`、`reason = Termination.IK_FAILED`，返回零偏移（**绝不调 `ctx.move`，机械臂全程 0 移动**）。
     5) 写入单帧 `save_frame` / `save_annotated` / `record_iter` / `write_summary`，返回 `ServoResult(offset=tuple(step[:n_axes]), converged=True, iterations=1, ...)`。

---

### T3：`scripts/main.py` 解耦挂载 `--side` 一帧静拍与竖直 `wrap_check`（~25 行）

修改 [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1925-L2135)：
1. 判定开关拆分为两级：
   - `run_s6_servo = bool(vs_cfg.enabled and (not att_non_top or (vs_cfg.mode == "oneshot" and vs_cfg.oneshot_non_top)))`
   - `run_top_wrap_retry = bool(vs_cfg.enabled and not att_non_top)`（**竖直像素框 `pre_close_check` 与 `retry_runner` 仅在 `run_top_wrap_retry` 为真时挂载！**）
   - 更新 L1928 日志文案：若 `att_non_top and run_s6_servo`，打印 `[Attitude] family={att_family} 非竖直姿态：启用 oneshot 近距静拍修终点（跳过竖直 wrap/retry）`。
2. 日志目录归档（L1940-L1951）：当 `side_dir is not None` 时，`servo_dir = side_dir / "servo"`（使 `--side --log` 的单帧测偏图与 `servo_log.json` 直接归入当次 `Log/stop/<stamp>_<class>/servo/`，并自动关联 `info.json` 的 `servo_dir_rel` 与 `visual_servo` 摘要字段）。
3. 构造 `ServoContext`（L2019-L2039）时注入：
   - `allowed_sources=("top_surface",)` 当 `att_non_top` 为真，否则保持 `("top_surface", "cam_position", "rgb_centroid")`（杜绝斜视立面拉偏）；
   - `ik_precheck=_servo_ik_precheck`：用 `make_controller_ik_check(controller)`（种子优先取 `controller._q_target[:n]`，回退实测 `q_seed`）校验修正后的 `pose6d_to_mat4(*cand_g6d)` 是否有解（无真实控制器/离线假桩时返回 `True`）。
4. `pregrasp_adjust_hook`（L2086）返回前：若 `res.offset` 全零（`norm < 1e-9`），返回 `None`（避免下游打印 `+0.0mm` 空修正）。

---

### T4：离线单测与回归门禁（~25 行）

在 `tests/` 新增或扩展单测（如 `tests/test_oneshot_servo.py` 或扩展 `tests/test_side_flag.py`）：
1. **零移动铁律**：`mode="oneshot"` 下无论偏差 `0mm / 8mm / 25mm`，`ctx.move` 调用次数恒为 **`0`**，且在 `get_frame` 前触发 `sleep(oneshot_settle_s)`。
2. **死区与限幅**：`raw = 2.1 mm (< 3.0 mm)` 返回零偏移；`raw = 24.0 mm` 限幅到 `18.0 mm`。
3. **IK 预检折半与回退**：全量 `16 mm` 预检失败但 `8 mm` 通过 → 返回 `8 mm`；全量与折半均失败 → 返回零偏移（下游仍按原 `grasp6d` 正常闭爪，不中断）。
4. **`--side` 斜视源隔离与 `wrap_check` 解耦**：`att_non_top=True` 时 `allowed_sources == ("top_surface",)`（无深度点时返回零偏移不退化到 `rgb_centroid`），且 `pre_close_check is None`。
5. **局部 `Data` 隔离**：验证 `_pregrasp_ptp` 直线检查在 `model.createData` 存在时不读写 `controller._data`。

---

## 三、验收门禁（交付前必须全部通过）

```bash
# 1. 上游快照与 ALLOWED_LOCAL_MODS 逐字节校验（退出码 0）
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 2. 环境自检
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py

# 3. 原有视觉伺服全量离线契约测试（不得破坏任何既有断言）
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py

# 4. 单元测试全集
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/test_poses_for_rotation.py \
  tests/test_attitude_select.py \
  tests/test_side_observe_pose.py \
  tests/test_side_flag.py \
  tests/test_smooth_descend.py \
  tests/test_j1_lead.py \
  tests/test_radial_scoring.py
```

### 交付说明要求
按 `AGENTS.md §1` 列出完整**复用清单**（文件、函数/常量、行号、扩展内容）及修改行号汇总。
