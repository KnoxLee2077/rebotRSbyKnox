# SWE 任务书：`--side` S6 显式居中对正（复用 `finger_gap_px` + `18mm` 两步重拍确认）+ `heading` 锁 `0°` + `evdev` 急停打通

- **任务书编号**：`20261122-05`
- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测：`tests/`）
- **强制命令路径**（严禁用系统裸 `python3`）：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作与安全红线**：严格遵守 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1（原函数/原常量扩展，禁复制重建，交付列复用清单）、§3（[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 退出码 `0` + 离线测试全绿）、§4（电机安全底线：重力轴禁 `kp=0`、禁盲加 `kd`、丢反馈禁回退 `0.0`、半空禁失能）。
- **严禁触碰与“明确不改”边界（交叉验证锁定）**：
  1. **严禁修改** [safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py)、[smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py)、[arm_planner.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py)；
  2. **严禁修改夹爪合爪保持与 UI 轮询逻辑**：严禁触碰 [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L461-L469) 的 `_estop_freeze_gripper` 与 [L855-L863](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L855-L863) `_wait_until`（`_STATE_CLOSING` 合爪期不冻结、急停后维持力矩合拢至接触防掉块属有意安全设计，绝不改动）；严禁为急停改动 `_ui_pump_hook` 或新增运动期 `stdin` 急停通道（避免与 `_side_stdin_poll` 抢夺确认输入）；
  3. **严禁硬编码像素常数与盲目放宽单步上限**：严禁硬编码 `672px`（必须复用标定字段 `visual_servo.finger_gap_px`）；严禁将单帧无确认步长上限放宽至 `35mm`（单步上限严格维持 `oneshot_limit_m: 0.018` = `18mm`，超 `18mm` 必须先走一半、重拍确认帧后再补剩余量）；
  4. **严禁触碰黑名单开关**：严禁开启 `side_observe_azimuth_blend`（保持 `0`）、严禁恢复 J1 `tau_i` / `fs_assist_nm`、严禁改动 `max_line_dev_m=0.003`（[grasp_flow.py#L1075](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1075) 维持不变）、严禁误删 `scripts/graspnet_camera_demo.py` 等上游锁定文件。

---

## 一、实测病根与量化依据（全量可复现像素口径，注明开爪宽度）

> [!NOTE]
> 测量口径说明：`20261122-194453..194827` 批次因 `retry.jaw_margin_m: null`（[default.yaml#L492](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L492)），10 把执行全程统一按全开宽度 **`FULL_OPEN_M = 0.090 m`（`90 mm`）** 张爪并在闭爪前静拍 `1280×720` `at_grasp.jpg`。下表所有像素值直接量自各会话 `at_grasp.jpg`（`y=530..650` 双指内沿 `u_L, u_R` 中点 `u_gap_mid` 与 `y=400..700` 方块掩码外接 `[blk_L, blk_R]` 中点 `u_blk_mid` 之差 `Δu = u_blk_mid - u_gap_mid`）及 `info.json` 原始字段。

| 编号 | 实测病根 | 可复现量化证据（绑定真实文件与 `0.090m` 全开口径） | 对应任务 |
|---|---|---|---|
| **P1** | S6 采用基座系 3D 差分（抵消臂实际跟踪误差）+ `pregrasp` 零平移/零投屏 + 超 `18mm` 单帧截断无补齐 | 1. **偏到贴角却报 `0mm`**：[194453/at_grasp.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194453_orange_rectangular_block/at_grasp.jpg)（`long`，块长 `63.3mm`）双指内沿 `[490, 860] px`（`mid=675.0`）、块 `[569, 857] px`（`mid=713.0`，**`Δu = +38.0 px`**，左余 `79px`、**右余仅 `3px` 贴右角**）；[194827/at_grasp.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194827_small_red_block/at_grasp.jpg)（`long`，块长 `64.9mm`）双指 `[490, 853] px`、块 `[557, 837] px`（**`Δu = +25.5 px`**，右余仅 `16px`，S6 帧 `center_px=[702, 352]`），但两把 [194453/info.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194453_orange_rectangular_block/info.json) 与 [194827/info.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194827_small_red_block/info.json) 的 `iterations[0].step_m` 均为 **`[0.0, 0.0, 0.0]`**（`get_tcp_pose()` 用实测角反算基座系，抵消了机械臂真实静差）；<br>2. **触顶 `18mm` 截断残留**：[194715/info.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194715_orange_rectangular_block/info.json)（`short`，块宽 `28.7mm`）S6 帧 `center_px=[742, 373]`，`step_m=[-18.0, +0.6, -9.3] mm` 卡死在 `18.0mm` 上限且无第 2 帧补齐，[at_grasp.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194715_orange_rectangular_block/at_grasp.jpg) 仍残余 **`Δu = +23.0 px`**；<br>3. **现场无感知**：S6 不移动 `pregrasp` 且未刷新 OpenCV 预览窗，画面全程锁死在 `30cm` `OBSERVE` 帧。 | **T3 + T4** |
| **P2** | `param_sweep` 常开 `heading_offset_deg: [-15, 15, 15]`，斜向进刀几何吃掉单侧余量并抢走可行 `h+0` | 同为 `0.090m` 全开抓 `short` 窄边（块宽 `33.3~39.7mm`）：<br>• `h±15°` 候选明显偏一侧：[194533/at_grasp.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194533_small_red_block/at_grasp.jpg)（`h+15`，S6 已修 `-3.0mm`）仍偏 **`Δu = -58.5 px`**（左余 `42px` / 右余 `159px`），且其 [info.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194533_small_red_block/info.json) 显示正对候选 `param\|t65\|h+0\|short\|outward` 本就可行（`score=0.3732`），仅因 `radial_align: -0.25` 输给 `h+15`（`0.3078`）；[194619/at_grasp.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194619_small_red_block/at_grasp.jpg)（`h-15`，S6 已修 `-11.1mm`）仍偏 **`Δu = +57.5 px`**（左余 `155px` / 右余 `40px`）；[194510/at_grasp.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194510_small_red_block/at_grasp.jpg)（`h+15`）偏 **`-23.5 px`**；<br>• 反观 `h+0` + `short`：[194642/at_grasp.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194642_orange_rectangular_block/at_grasp.jpg) **`Δu = -3.5 px`**（左 `100px` / 右 `107px`）、[194806/at_grasp.jpg](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-194806_small_red_block/at_grasp.jpg) **`Δu = +5.0 px`**（左 `112px` / 右 `102px`），均正中。 | **T2** |
| **P3** | `evdev` 全局急停后端无 `/dev/input/event*` 读权限，Wayland 下无可靠急停后端 | 本机 `id` 实测 `knox` 不在 `input` 组，键盘节点 `/dev/input/event7,14,24,25` 权限均为 `crw-rw---- root:input`，[estop.py#L771](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L771) `EvdevChord` 触发 `PermissionError` 无法启动；Wayland 会话下临时 GNOME 快捷键不可靠，`Log/estop/` 下全部 6 条记录均为离线脚本 `sim idle` / `sim startup`，**真机急停成功记录为 `0` 次**。 | **T1** |
| **P4** | `main.py` 伺服挂载条件残留 `mode` 耦合 + `summary_dict` 漏落盘诊断字段 | 1. [main.py#L2169-L2184](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2169-L2184) `run_s6_servo` 写为 `vs_cfg.mode == "oneshot" and vs_cfg.oneshot_non_top` 且 `eff_vs_cfg` 未强制 `mode="oneshot"`，一旦顶层 `mode` 切回 `iterative` 会误关 `--side` S6；<br>2. [visual_servo.py#L1022-L1036](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1022-L1036) `ServoLogger.summary_dict` 漏写入 `live_table_z_m`、`applied`、`pre_moved`。 | **T3 + T4** |

---

## 二、分项实施规范（`T1..T5`，合计约 `215 行`）

### T1（`~28 行`）：打通 `evdev` 急停权限自检与 `--side` 启动硬件前门禁

> [!IMPORTANT]
> 本项严格只解决“急停后端 `evdev` 权限未通”这一条真根因；**严禁触碰** `grasp_driver._estop_freeze_gripper`、`grasp_driver._wait_until`、`_MotionUIKeepalive` 或新增任何 `stdin` 急停轮询。

1. **操作员一次性系统权限修复（真机验收前置步骤，写入交付说明）**：
   - 方案 A（推荐，`input` 用户组）：执行 `sudo usermod -aG input knox` 后**注销并重新登录桌面会话**（当前终端可先用 `sg input -c "..."` 临时验证），使 `id -nG` 包含 `input`；
   - 方案 B（udev 规则备选）：新增 `/etc/udev/rules.d/99-rebot-estop-input.rules`（内容：`SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", MODE="0660", GROUP="input"`）并执行 `sudo udevadm control --reload-rules && sudo udevadm trigger`。
2. **[tools/check_env.py](file:///mnt/rebot/rebotRS/tools/check_env.py#L136-L141) 增加只读 `estop evdev` 环境自检（`~12 行`）**：
   - 复用 `/proc/bus/input/devices` 键盘事件节点扫描逻辑（或直接导入 `reference/reBot-DevArm-Grasp/utils/estop.py` 的 `_keyboard_event_nodes`），检查是否存在键盘节点且 `all(os.access(p, os.R_OK) for p in nodes)`：
     - 全部可读：`row('hw', 'estop evdev (Ctrl+Space)', 'ok', f'{len(nodes)} kbd node(s) readable')`；
     - 存在无权限节点：`row('hw', 'estop evdev (Ctrl+Space)', 'warn', 'no read access on /dev/input/event* — run: sudo usermod -aG input $USER && re-login')`（保持离线环境退出码 `0` 不变）。
3. **[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 与 [main.py#L735-L755](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L735-L755) 增加 `--side` 上电前 `evdev` 门禁（`~16 行`）**：
   - 在 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 的 `estop:` 段新增 `require_evdev_on_side: true`（代码解析缺省为 `False`，确保未配该键的既有离线单测 `_side_yaml` 100% 兼容）；
   - 在 [main.py#L738](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L738)（`cam.open()` / `grasp_driver.start()` 触碰硬件之前）：当 `args.side and not args.dry_run and bool(((cfg.get("estop") or {}).get("require_evdev_on_side", False)))` 时，调用 `from utils.estop import _keyboard_event_nodes` 检查 `nodes = _keyboard_event_nodes()` 及 `any(os.access(p, os.R_OK) for p in nodes)`；若不满足，打印清晰错误：
     `[Error] --side: estop.require_evdev_on_side is true but /dev/input/event* is not readable — run 'sudo usermod -aG input $USER' and re-login so hardware Ctrl+Space is active` 并直接 `return 2`。

---

### T2（`~25 行`）：`param_sweep` 默认锁死 `heading_offset_deg = 0°` + `short` 无解时 `±15°` 兜底

1. **[default.yaml#L321-L326](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L321-L326) 修改 `attitude_select.param_sweep`**：
   - 注意 [attitude_candidates.py#L157-L166](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L157-L166) `_range_spec` 强制要求 3 元素 `[lo, hi, step]`，严禁写成单元素 `[0.0]`！改为：
     ```yaml
     tilt_deg: [55.0, 65.0, 5.0]                    # 55/60/65°
     heading_offset_deg: [0.0, 0.0, 15.0]           # 主池锁死 0°（正对短轴推进，消除斜插偏心）
     fallback_heading_offset_deg: [-15.0, 15.0, 15.0] # 仅当非 top 的 short 轴在 h=0 全无解时启用 ±15° 兜底
     open_axes: [short, long]
     ```
2. **[attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py) 在原函数上扩展 `fallback_heading_offset_deg`**：
   - 在 [parse_attitude_config (L230-L237)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L230-L237)：读取可选字段 `fb_raw = ps.get("fallback_heading_offset_deg", None)`；非 `None` 时复用 `_range_spec(fb_raw, "fallback_heading_offset_deg", "param_sweep")` 解析存入 `cfg.param_sweep["fallback_heading_offset_deg"]`（缺省或 `None` 存 `None`，旧配置逐位不变）。
   - 在 [iter_param_candidates (L592-L650)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L592-L650)：增加可选关键字参数 `heads_override: Optional[list[float]] = None, axes_override: Optional[list[str]] = None, start_order: int = 0`（默认均为原值，零破坏外部调用）。
   - 在 [select_attitude_grasp (L1436-L1441)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1436-L1441)：主池校验与 `_run_side_gates` 完成后，检查是否已有可行的非 `top` `short` 候选：
     `has_non_top_short = any(r.feasible and is_non_top(r.cand.family) and r.cand.open_axis == "short" for r in results)`；
     仅当 `not has_non_top_short` 且 `att_cfg.param_sweep` 配置了非空 `fallback_heading_offset_deg` 时，筛选非零偏角 `fb_heads = [h for h in fb_spec if abs(float(h)) > 1e-9]`，仅针对 `axes_override=["short"]` 生成补充候选、执行 `_validate` + `_run_side_gates` 并追加进 `results`（同步记 `att_info["heading_fallback_used"] = True`），再进入 `select_winner`（使 `194533` 等 `h+0 short` 可行的场景 100% 锁定 `h+0`，而在 `h+0 short` 确无 IK 解的角度下仍能回退 `±15° short` 避免误选紧余量 `long` 或拒抓）。

---

### T3（`~75 行`）：复用 `finger_gap_px` 标定中线 + 单步 `≤18mm` 折半重拍确认显式对正 + 预览窗投屏

1. **`finger_gap_px` 标定复核规程与配置更新（[default.yaml#L458-L485](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L458-L485)）**：
   - **禁止硬编码任何像素值（如 `672px`）**，全量复用仓库已有标定字段 `visual_servo.finger_gap_px: [[505, 525], [842, 532]]`（夹爪全开 `FULL_OPEN_M = 0.090 m` 时实测的左右指尖内侧像素，中点 `u_mid = 673.5 px`；与 `194*` 十帧 `iter_0_color.png` 实测内沿中点 `671.25 px` 吻合在 `2.25 px ≈ 0.4 mm` 内）。
   - **标准实测标定/复核方法**（供换装夹爪/相机后复测）：运行 `python scripts/main.py --side --stop --log` 停在 `pregrasp`（夹爪全开 `0.090 m`），在 `1280×720` 原图 `iter_0_color.png` 上读取左、右指尖内侧顶点像素 `[u_L, v_L], [u_R, v_R]` 填入 `visual_servo.finger_gap_px`。
   - 更新 [default.yaml#L458](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L458) 过期注释（明确 `ref_px` 为 `null` 占位，`finger_gap_px` 为 `0.090m` 全开实测值），并在 `visual_servo` 段配置：
     - 保持 `oneshot_limit_m: 0.018`（单步硬上限 `18 mm` 不放宽）；
     - `cumulative_limit_m: 0.030`（允许超 `18mm` 时分两步累计最高 `30mm`）；
     - 新增 `oneshot_align_move: true`（开启非 `top` 在 `pregrasp` 显式执行关节 PTP 对正并重拍确认）。
2. **扩展 `ServoConfig`、`ServoContext`、`ServoResult` 与 `ServoLogger`（[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py)）**：
   - [ServoConfig (L39-L75)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L39-L75) 末尾追加 `oneshot_align_move: bool = False`（默认 `False`，保证 [visual_servo_offline_check.py#L276](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py#L276) 的 `ServoConfig(...)` 相等断言与 `test_oneshot_servo.py` 既有零移动测试 100% 原样通过），并在 `parse_servo_config` 做严格 `bool` 校验（非 `bool` 抛 `ServoConfigError("oneshot_align_move: ...")`）。
   - [ServoContext (L850-L884)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L850-L884) 末尾追加：
     - `jaw_is_full_open: bool = True`（仅在全开宽度下启用 `finger_gap_px` 像素中线基准；若未来启用窄开度 `jaw_margin_m` 使 `jaw_open_m < FULL_OPEN_M`，自动回退基座系 3D 差值，防止开爪宽度变化引起像素漂移）；
     - `on_annotated_frame: Optional[Callable[[np.ndarray, str], None]] = None`（每拍一帧回调刷新 OpenCV 预览窗）。
   - [ServoResult (L909-L925)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L909-L925) 末尾追加 `pre_moved: bool = False`（记录 S6 是否已在 `pregrasp` 实际执行了物理平移）；并在 [ServoLogger.summary_dict (L1022-L1036)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1022-L1036) 补齐 `"applied": bool(result.applied)`、`"pre_moved": bool(result.pre_moved)`、`"live_table_z_m": result.live_table_z_m`。
   - [ServoLogger.save_annotated (L954-L983)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L954-L983) 扩展可选参数 `finger_gap_px: Optional[tuple[tuple[float, float], tuple[float, float]]] = None` 并返回渲染后的 `vis: np.ndarray`：当 `finger_gap_px` 非空时，画出左右指尖点与青色双指中线竖线 `u_mid = int(round(0.5 * (p1[0] + p2[0])))`（`enabled=False` 时仍构造并返回 `vis` 供预览窗显示，仅跳过磁盘 `imwrite`）。
3. **升级 `run_visual_servo` 内 `plane2d` 分支支持“`finger_gap_px` 横向直测 + 超 `18mm` 先走一半重拍确认再走剩余”（[visual_servo.py#L1167-L1556](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1167-L1556)）**：
   - **横向偏差 `dy_raw` 计算（抽为局部辅助闭包 `_measure_plane2d(m, depth_img, T_cb, zg_cur, target_cur)`）**：
     - 单位化水平开合轴：`u_lat_xy = np.array([float(tool_y[0]), float(tool_y[1]), 0.0])`，`u_lat = u_lat_xy / np.linalg.norm(u_lat_xy)`；
     - 当 `cfg.finger_gap_px is not None and ctx.jaw_is_full_open` 且存在正相机深度 `z_cam > 0`（优先 `float(m.pick.position[2])` 若有效，否则 `(np.linalg.inv(T_cb[:3, :3]) @ (m.xyz_base - T_cb[:3, 3]))[2]`）时：
       `u_mid = 0.5 * (float(cfg.finger_gap_px[0][0]) + float(cfg.finger_gap_px[1][0]))`，
       `d_cam = np.array([(float(m.pick.center_px[0]) - u_mid) * z_cam / float(ctx.K[0, 0]), 0.0, 0.0], dtype=np.float64)`，
       `dy_raw = float(np.dot(T_cb[:3, :3] @ d_cam, u_lat))`（直接度量积木相对当前双指物理中线的真实横偏，不被基座系关节跟踪静差抵消）；
     - 否则（`finger_gap_px is None` 或非全开）回退原 `dy_raw = float(np.dot(m.xyz_base - target_cur, u_lat))`；
     - `Z` 通道与实时环域桌面硬下界 `floor_z = _live_floor_z(depth_img, m.pick.mask, m.xyz_base)` 保持原逻辑不变（`dz_floor = max(0.0, floor_z - zg_cur)` 永不被截断）。
   - **当 `not cfg.oneshot_align_move or dry_run` 时**：保持现行单帧零移动逻辑不变（`dy_t = clip(dy_raw, -cfg.oneshot_limit_m, cfg.oneshot_limit_m)`，`pre_moved = False`）。
   - **当 `plane2d and cfg.oneshot_align_move and not dry_run` 时（最多 2 次移动 + 必拍确认帧）**：
     1. **第 1 帧 (`iter_0`) 测偏与分步门控**：
        - 若 `abs(dy_raw) > cfg.oneshot_limit_m`（超过 `18mm`）：**先走一半** `dy_1 = float(np.clip(0.5 * dy_raw, -cfg.oneshot_limit_m, cfg.oneshot_limit_m))`，置 `split_pending = True`；否则 `dy_1 = dy_raw`，`split_pending = False`；
        - 组装 `step_1 = np.array([dy_1 * u_lat[0], dy_1 * u_lat[1], dz_eff_1])`；若 `norm(step_1) < cfg.convergence_threshold_m`（`< 3mm`），记录收敛并刷新预览窗 `"SERVO: CENTERED"`，返回零偏移（`pre_moved = False`）；
        - 校验 `grasp6d + step_1` 通过 `ctx.ik_precheck`（未过走既有“横向折半 Z 不折半 → 纯 Z `dz_floor` → `IK_FAILED`”阶梯）；
        - 调用 `ctx.move((xp + step_1[0], yp + step_1[1], zp + step_1[2], rxp, ryp, rzp), dur)`：
          - 若返回 `False`（如 `pregrasp` 侧间隙/IK 拒走，但 `grasp6d + step_1` 可达）：安全降级为不移动 `pregrasp`（`pre_moved = False`，`cum = step_1`），直接返回偏移交由 S7 终点执行；
          - 若返回 `True`：`ctx.wait_motion(dur)` → `ctx.sleep(cfg.oneshot_settle_s)` → `ctx.estop_check()` → 校验 `ctx.feedback_ok()`（失败立即记 `Termination.FEEDBACK_LOST` 返回中止！），置 `pre_moved = True`、`cum = step_1.copy()`、`cum_norm = float(np.linalg.norm(cum))`。
     2. **第 2 帧 (`iter_1`) 确认帧与剩余量补齐（仅 `pre_moved == True` 时进入）**：
        - 拍 `iter_1` 帧、保存并刷新预览窗 `"SERVO: CONFIRM"`（让操作员在屏幕上直观看到夹爪已平移对准积木中间）；
        - 若 `iter_1` 关联丢失（`m2 is None`）：保留已执行的 `cum`（`pre_moved = True`, `converged = True`）直接进 S7 直推，绝不回吐已完成的居中位移；
        - 若 `iter_1` 测量成功，以当前 `zg_cur = zg + cum[2]`、`target_cur = target + cum` 算出残差 `(dy_rem, dz_eff_2, dz_floor_2)`：
          - 若 `not split_pending and hypot(dy_rem, dz_eff_2) < cfg.convergence_threshold_m`：已确认居中（`< 3mm`），记录 `iter_1` `step=[0,0,0]` 收敛结束；
          - 否则（刚走完前半步或残差仍 `>= 3mm`）：计算第 2 步 `dy_2 = float(np.clip(dy_rem, -cfg.oneshot_limit_m, cfg.oneshot_limit_m))`，按剩余累计上限 `remain = max(0.0, cfg.cumulative_limit_m - cum_norm)` 限幅横向与常规 `Z` 分量（`dz_floor_2` 安全抬升不封顶）得 `step_2`；若 `norm(step_2) >= cfg.convergence_threshold_m` 且 `ctx.ik_precheck(grasp6d + cum + step_2)` 通过且 `ctx.move(pre6d + cum + step_2, dur)` 成功，则执行停稳 + `estop_check` + `feedback_ok`、累加 `cum += step_2` 并拍最终确认帧 `iter_2` 刷新窗口！（注：只要 `pre_moved == True`，`cum` 严格等于 `ctx.move` 在 `pregrasp` 实际走过的总位移，绝不混入未执行的残差，确保 `pre6d + cum` 与 `grasp6d + cum` 严格保持纯轴向关系）。

---

### T4（`~35 行`）：明确 `pregrasp_adjust_hook` / `_execute_grasp` 接口分工 + 挂载关节 PTP 对正与 UI 投屏

#### 1. 接口分工契约（消除职责歧义）
| 模块 / 函数 | 明确职责与返回语义 |
|---|---|
| `run_visual_servo` | 唯一拥有 S6 拍帧与 `pregrasp` 对正移动控制权（经注入的 `ctx.move`）；返回 `ServoResult(offset=tuple(cum), pre_moved=bool, ...)`。当 `pre_moved=True` 时，`offset` 严格等于机械臂在 `pregrasp` 已实际移动的位移；当 `pre_moved=False` 时，机械臂仍停在原 `pre6d`，`offset` 仅用于修正终点 `grasp6d`。 |
| `pregrasp_adjust_hook`（[main.py#L2386](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2386)） | **返回类型保持 `Optional[tuple[float, ...]]` 不变**（返回 `res.offset` 或 `None`，零破坏所有既有测试桩），仅将完整 `ServoResult` 写入闭包 `servo_state["result"]`。 |
| `_execute_grasp`（[grasp_flow.py#L1680, L1957](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1680)） | **绝不直接调运动函数**；新增可选只读回调 `pregrasp_moved_fn: Optional[Callable[[], bool]] = None`（与旁边的 `live_table_z_m_fn` 同模式）：当 `shift_pre = (not descend_joint_ptp) or bool(pregrasp_moved_fn is not None and pregrasp_moved_fn())` 为真时，将 `d` **同时叠加到 `(xg, yg, zg)` 与 `(xp, yp, zp)`**，使 S7 推入起点对齐已平移的真实 `pregrasp`、全程保持纯 `tool_x` 直线推进（轻松满足原 `max_line_dev_m=0.003`）；为假时仅叠加 `(xg, yg, zg)`。 |

#### 2. 具体代码改动点
1. **[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)**：
   - `_pregrasp_ptp`（L121 导入导出列表补上 `_pregrasp_ptp`，供 `main.py` 直接复用）；
   - `_execute_grasp`（[L1680](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1680)）新增默认参数 `pregrasp_moved_fn: Optional[Callable[[], bool]] = None`，并将 [L1957](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1957) 与 [L1964](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1964) 的 `if not descend_joint_ptp:` 替换为 `if shift_pre:`（其中 `shift_pre = (not descend_joint_ptp) or bool(pregrasp_moved_fn is not None and pregrasp_moved_fn())`）。
2. **[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)**：
   - **修复开关耦合（[L2169-L2184](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2169-L2184)）**：
     ```python
     run_s6_servo = bool(vs_cfg.enabled and (not att_non_top or vs_cfg.oneshot_non_top))
     run_top_wrap_retry = bool(vs_cfg.enabled and not att_non_top)
     eff_vs_cfg = (
         dataclasses.replace(
             vs_cfg,
             mode="oneshot",
             oneshot_plane_2d=bool(vs_cfg.oneshot_plane_2d),
             oneshot_align_move=bool(vs_cfg.oneshot_align_move and not args.stop),
         )
         if (att_non_top and vs_cfg.oneshot_non_top)
         else dataclasses.replace(vs_cfg, oneshot_plane_2d=False, oneshot_align_move=False)
     )
     ```
   - **为非 `top` 注入关节空间 PTP 对正与实时窗口投屏（[L2264-L2368](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2264-L2368)）**：
     - 定义 `_servo_side_ptp_move(p6d: tuple[float, ...], dur: float) -> bool`：调用 `_pregrasp_ptp(controller, grasp_driver, pose6d_to_mat4(*p6d), nominal_s=max(float(dur), 0.45), max_joint_vel=get_max_joint_vel(cfg), max_line_dev_m=0.006, table_z_m=eff_table_z_m, label="servo-align")`；对应 `wait_motion` 在 `att_non_top` 下传 `lambda _d: None`（`_pregrasp_ptp` 内部 `_run_path` 已同步跑完，避免 `_wait_motion` 空等 `1.1s`）；`top` 族保持原 `_servo_safe_move` / `_servo_safe_wait` 不变；
     - 定义 `_servo_show_frame(vis_bgr: np.ndarray, tag: str) -> None`：更新 `nonlocal last_display`（`last_display = vis_bgr`）并调 `_show_scaled(vis_bgr, f"[G: {tag}]")` + 单次安全事件泵（仅在 `_waitkey_pumps_real_events(cv2.waitKey)` 为真时调 `cv2.waitKey(1)`，严守 [main.py#L220-L227](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L220-L227) 脚本按键队列测试防吞键铁律！）；
     - 计算当次计划开爪量 `_planned_jaw_open_m = float(plan_jaw_opening(...)[0])`（提取 [L2672-L2677](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2672-L2677) 到前面复用），注入 `ServoContext(..., move=(_servo_side_ptp_move if att_non_top else _servo_safe_move), wait_motion=((lambda _d: None) if att_non_top else _servo_safe_wait), jaw_is_full_open=(abs(_planned_jaw_open_m - FULL_OPEN_M) < 1e-4), on_annotated_frame=_servo_show_frame)`；
     - 在 `_execute_grasp(...)` 调用处（[L2662](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2662)）旁传入：
       `pregrasp_moved_fn=lambda: bool(servo_state["result"] is not None and getattr(servo_state["result"], "pre_moved", False))`。

#### 3. 受影响的现有测试逐项核对表（修改清单 #6）
| 现有测试文件与行号 | 既有断言内容 | 影响评估与处理方式 |
|---|---|---|
| [visual_servo_offline_check.py#L276-L294](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py#L276-L294) | `parse_servo_config(valid_dict) == ServoConfig(...)` | `oneshot_align_move: bool = False` 带默认值置于末尾 → **零改动直接通过** |
| [visual_servo_offline_check.py#L1116-L1234](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py#L1116-L1234) | 6 组 `_execute_grasp` + `pregrasp_adjust_hook` 契约 | `hook` 返回类型未变，`pregrasp_moved_fn` 默认 `None` → **零改动直接通过** |
| [grasp_retry_offline_check.py#L769-L775](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/grasp_retry_offline_check.py#L769-L775) | `total_correction_cap_m == cumulative_limit_m` | 动态读取 `default.yaml` 值比较 → **零改动直接通过** |
| [test_smooth_descend.py#L543, L655](file:///mnt/rebot/rebotRS/tests/test_smooth_descend.py#L543) | `hook` 跳过外部 `settle`；`max_line_dev_m == 0.003` | `max_line_dev_m=0.003` 未改、`hook` 签名未变 → **零改动直接通过** |
| [test_side_flag.py#L1065, L1490](file:///mnt/rebot/rebotRS/tests/test_side_flag.py#L1065) | `_run_side_main` 与 `visual_servo` trace 标记 | `_side_yaml` 未开 `require_evdev_on_side`；注意 `_waitkey_pumps_real_events` 保护不吞假按键队列 → **零改动直接通过** |
| [test_oneshot_servo.py#L212-L785](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py#L212-L785) | `OneshotZeroMoveTests`、`test_gate_math_*`、`test_default_yaml_*` | 旧用例 `oneshot_align_move=False` 原样通过；同步更新 **L385-L401** 解耦后的 `run_s6_servo` 门控表达式，并在 **L416-L425** 补 `vs.oneshot_align_move is True` 断言 |

---

### T5（`~52 行`）：同步登记 `verify_sources.py` 与新增离线单元测试

1. **[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)**：在 `config/default.yaml` 与 `scripts/main.py` 的 `ALLOWED_LOCAL_MODS` 注释台账中补记 `2026-11-22-05` 改动说明（无新增被锁上游文件改动）。
2. **[test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py)** 新增 `OneshotExplicitAlignAndFingerGapTests` 覆盖 5 条必测契约：
   - ① **`finger_gap_px` 双指中线直测消除基座静差**：注入基座系 `m.xyz_base == target`（旧差分 `= 0mm`），但像素 `center_px` 偏离 `finger_gap_px` 中点 `+35 px`（全开 `jaw_is_full_open=True`），断言算出非零 `tool_y` 修正将块拉回双指中点；当 `jaw_is_full_open=False` 时自动回退基座系差值；
   - ② **`≤18mm` 单步显式对正 + 确认帧收敛**：偏差 `11 mm <= 18 mm`、`oneshot_align_move=True` → `ctx.move` 精确调用 `1` 次（平移 `pre6d` `11 mm`），随后拍 `iter_1` 确认帧（残差 `< 3mm` 不再二次移动），返回 `res.pre_moved is True`、`res.offset` 模长 `11 mm`，且 `on_annotated_frame` 被调用 `2` 次；
   - ③ **`>18mm` 超限先走一半、重拍确认再走剩余**：注入真实横偏 `24 mm > 18 mm` → 第 1 步严格走一半 `12 mm`（`<= 18 mm`），重拍 `iter_1` 实测残余 `12 mm` 后再走第 2 步 `12 mm`，`ctx.move` 共调用 `2` 次、单步均 `<= 18 mm`、总 `offset == 24 mm`（`<= cumulative_limit_m 30 mm`）；
   - ④ **`_execute_grasp` 在 `descend_joint_ptp=True` 下的 `pre_moved` 分工契约**：当 `pregrasp_moved_fn=lambda: True` 时，`pre6d` 与 `grasp6d` 同步平移 `d`（推入向量 `grasp - pre` 保持纯 `tool_x` 不变）；当 `pregrasp_moved_fn=lambda: False` 时，仅 `grasp6d` 平移、`pre6d` 保持原位；
   - ⑤ **`summary_dict` 字段完整性**：断言 `servo_log.json` 包含 `live_table_z_m`、`applied`、`pre_moved`。
3. **[test_attitude_select.py](file:///mnt/rebot/rebotRS/tests/test_attitude_select.py) & [test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py)**：
   - 验证 `heading_offset_deg: [0.0, 0.0, 15.0]` + `fallback_heading_offset_deg: [-15.0, 15.0, 15.0]`：当 `h=0 short` 可行时绝不选 `h±15`；当 `h=0 short` 全部不可行时自动启用 `h±15 short` 兜底；
   - 验证 `--side` 在 `estop.require_evdev_on_side: true` 且 `_keyboard_event_nodes` 无可读节点时，在硬件初始化前退出码 `2`。

---

## 三、验收门禁（离线门禁 + 真机必测双门禁）

### 1. 离线门禁命令块（交付前必须 100% 退出码 `0`）

```bash
# 1) 上游快照逐字节完整性校验 + 环境与 evdev 自检
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py

# 2) 既有离线契约脚本回归（不得破坏任何历史契约）
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/grasp_retry_offline_check.py
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/estop_offline_check.py

# 3) 单元测试全集
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/test_gripper_safety.py \
  tests/test_oneshot_servo.py \
  tests/test_attitude_select.py \
  tests/test_side_flag.py \
  tests/test_smooth_descend.py \
  tests/test_side_jaw_square.py \
  tests/test_j1_lead.py \
  tests/test_preview_smooth.py
```

### 2. 真机必测门禁（两项全过才算闭环）

1. **真机急停门禁（硬指标）**：
   - 执行 `sudo usermod -aG input knox` 并重新登录会话后，运行 `tools/check_env.py` 确认 `estop evdev (Ctrl+Space)` 为 `ok`；
   - 运行 `python scripts/main.py --side --log`，在机械臂运动途中（含 S5 或 S7 推入段）实按一次 `Ctrl+Space`：**机械臂必须在 `≤ 80ms` 内冻结并平稳慢速回溯至 `ready`**，且在 `reference/reBot-DevArm-Grasp/Log/estop/<时间戳>/info.json` 产生至少 **1 条真实记录**（核验 `"trigger_source": "Ctrl+Space(evdev)"`）。
2. **真机居中像素门禁（固定 `0.090m` 全开口径，复测 `≥ 5` 把 `--side --log`）**：
   - 肉眼与预览窗核验：到达 `pregrasp` 后预览窗实时切出带双指青色中线的近距画面，存在横偏时肉眼可见机械臂在 `pregrasp` 先做一次平顺关节平移对正、刷新确认帧后再沿轴笔直推入；
   - `at_grasp.jpg` 像素核验（全开 `0.090m` 下）：`short` 窄边抓取块中心相对双指内侧中点偏差 **`|Δu| ≤ 18 px`（约 `≤ 2.5 mm`）**，且两侧指尖内沿像素余量均 **`≥ 65 px`**（彻底消除贴指角现象）。

### 3. 交付复用清单要求
SWE 交付时必须按 [AGENTS.md §1](file:///mnt/rebot/rebotRS/AGENTS.md#L50) 列出复用的文件、函数/常量名（如 `visual_servo.finger_gap_px`、`_pregrasp_ptp`、`_range_spec`、`_keyboard_event_nodes`、`_waitkey_pumps_real_events`）、精确行号及实际改动摘要。
