# SWE 任务书：`--side` 近距微调与分段运动抗抖丝滑优化（Phase 1：修双走 Bug + 实测停稳门禁 + 减速过冲锁存 + 微调急动度下限）

- **任务书编号**：`20261122-06`
- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测：`tests/`）
- **强制命令路径**（严禁用系统裸 `python3`）：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作与安全红线**：严格遵守 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1（原函数/原常量扩展，禁复制重建，交付列复用清单）、§3（[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 退出码 `0` + 离线测试全绿）、§4（电机安全底线：重力轴禁 `kp=0`、禁提 `kd`、丢反馈禁回退 `0.0`、半空禁失能）。
- **严禁触碰与 Phase 1 明确冻结边界（三方交叉验证锁定）**：
  1. **严禁修改** [smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py)、[arm_planner.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py)、[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py) 及上游 SDK `reBotArm_control_py/`（全局七次曲线与 RNEA 惯性前馈归入 Phase 2，Phase 1 保持全局相位律与多轴力矩通道不变以隔离干净基线）；
  2. **严禁使用已证伪或存在真机陷阱的写法**：
     - 严禁提 `kd` 制造阻尼、严禁恢复 J1 闭环积分 `tau_i` 或 `fs_assist_nm`、严禁对小角度静摩擦轴做双脉冲 ZV 拆分；
     - **停稳判据严禁看 `|q_meas - q_cmd|` 或原始 `|v_meas|`**（实测 `Fs=0.75 N·m` 静摩擦稳态差 `0.39°~0.70°` 永不归零，`rs-06` 静止测速噪声峰值达 `10.67°/s`，字面写会 100% 超时）；必须使用滑窗位置极差 `max(q_meas) - min(q_meas)`；
     - **J1 过冲锁存严禁从 `t=0` 起无条件判 `(q_cmd - q_meas)·qd_cmd < 0`**（实测会误杀 `25/48 = 52.1%` 反向起步的正常 J1 段），且严禁逐拍恢复（防 `500 Hz` 继电器抖振）；必须加 `u >= 0.5` 减速半程门控并按 `stream.gen` 单向锁存；
  3. **保留“先对正 → 停稳确认 → 再推入”安全节点**：Phase 1 不合并 `servo-align` 与 `descend`；严禁开启 `side_observe_azimuth_blend`（保持 `0`）；严禁误删 `scripts/graspnet_camera_demo.py` 等上游锁定文件。

---

## 一、实测病根与量化依据（绑定 `20261122-220414..220639` 真机数据）

> [!NOTE]
> 动力学底色：Pinocchio `crba` 实算从 `ready`（`r=0.29 m`）伸展至 `pregrasp/grasp`（`r=0.49~0.55 m`）时，J1 等效惯量从 `0.089` 暴增 **`5.0×`** 至 `0.445 kg·m²`；在固定 `kp=50, kd=3` 下，J1 固有频率降至 `1.69~1.93 Hz`（周期 `0.52~0.59 s`），阻尼比从临界阻尼 `ζ=0.71` 跌至 **`ζ=0.32~0.36`（强欠阻尼摆）**，叠加 `Fs=0.75 N·m`（`±0.86°`）静摩擦死区锁存势能，使高精度区的冗余启停与急促微调极易激发悬臂摆动。

| 编号 | 实测病根 | 可复现量化证据（源自 [20261122-220639_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261122-220639_exit.npz) 与 `220414..220616/info.json`） | 对应任务 |
|---|---|---|---|
| **R1** | `measure_object_base` 漏读 `"z_top"` 键导致 Z 修正恒回退旧值并在确认帧自抵消，100% 强迫多走第 2 步且双倍抬 Z | [base_frame_grasp.py#L187](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L187) 返回 `"z_top"`，但 [visual_servo.py#L827](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L827) 读 `"z"` 恒走 fallback `tgt[2]`；`iter 1` 又令 `target_cur = target + cum`，导致 `(target[2]+cum[2]-0.015)-(zg+cum[2])` 中 `cum[2]` 精确抵消：[220433/info.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-220433_small_red_block/info.json) 三帧 `dz` **17 位小数全同 `+0.0031880568408541587 m`**（`220451: -2.76mm`、`220535: +6.65mm`、`220553: +2.42mm` 同理），凡 `\|dz\| ≥ 3mm` 必不收敛并把同一个 Z 修正加两遍 | **T1** |
| **R2** | 确认帧未排空相机旧缓存帧 + 确认死区与首帧同为 `3 mm`，导致追旧画面/掩膜噪声盲补第二拳 | [220535/info.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-220535_small_red_block/info.json) 第 1 步已指令横移 `-8.95 mm`，但 `0.15s` 后首调 `get_frame()` 拿到旧帧（`center_u: 706 → 711 px` 几乎未动），误触发第 2 步 `-10.40 mm`（`iter 2` 才跳至 `682 px`）；[220509/info.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261122-220509_orange_rectangular_block/info.json) 因此累计走 `-22.7 mm`（初偏仅 `-14.0 mm`），反向过冲至 `dy=+8.59 mm`（叠加假 `dz=+9.48 mm` 报 `final_resid=12.8 mm`） | **T2 + T4** |
| **R3** | 固定 `0.15s` 睡眠盲放行：机械臂在欠阻尼回摆峰值处拍照并同相打出下一段脉冲 | `Run 7`（`220616`，`0` 次微调）停机摆动极差仅 `0.132°`（`1.3 mm`）；`Run 4`（`220509`，`ticks 30928..31077`）第 1 步停机后 `0.30s` 内 J1 从 `22.215°` 自由荡回 `20.875°`（**峰峰值 `1.340° ≈ 12.9 mm`**，`80 ms` 滑窗极差高达 `0.440°~0.571°`，而真静止段 `80 ms` 极差中位数仅 **`0.022°`、最大 `0.066°~0.110°`**） | **T3** |
| **R4** | `0.45s` 短微调急动度达无振段 `4~5` 倍 + J1 `friction_ff` 在过冲后仍按 `qd_cmd > 0` 顺推 `+0.354 N·m` | 1. 按五次曲线同口径公式 `60·\|Δq\|/T³` 统计 `220639_exit.npz` 全部 14 段无振 PTP（`to_pregrasp_ptp` + `descend`）：`P75 = [5.6, 12.1, 7.4, 7.5, 12.2, 9.2] rad/s³`（J1 最大仅 `7.03`），而 `Run 4` `0.45s` 微调 J1 达 **`28.8 rad/s³`（`5.1× P75`；含 Hermite 折点差分达 `71~101 rad/s³`）**；<br>2. `Run 4` `tick 30880`（`u=0.80`）实测 `qm=21.446°` 已超前 `qc=21.409°`，[grasp_driver.py#L519-L529](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L519-L529) 因 `qd_cmd=+4.65°/s > 0` 仍顺推 `+0.352 N·m`，将 J1 弹射至 `+0.638°` 过冲并触发反向破静摩擦回摆 | **T5 + T6** |

---

## 二、分项实施规范（`T1..T6`，合计约 `180 行`）

### T1（`~18 行`）：修复 `measure_object_base` 漏读 `"z_top"` 与确认帧 Z 自抵消 Bug

1. **[visual_servo.py#L821-L831](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L821-L831) `measure_object_base` 的 `top_surface` 分支**：
   - 将原 `z_val = float(meas["z"]) if "z" in meas else float(tgt[2])` 修改为优先读取 `"z_top"`（同时兼容旧 mock 的 `"z"`）：
     ```python
     if "z_top" in meas and meas["z_top"] is not None:
         z_val = float(meas["z_top"])
     elif "z" in meas and meas["z"] is not None:
         z_val = float(meas["z"])
     else:
         z_val = float(tgt[2])
     ```
2. **[visual_servo.py#L1768](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1768) 与 [L2018](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2018) 确认帧重关联与残差参考点**：
   - 桌面物块物理高度不会随机械臂 `pregrasp` 的 Z 抬升 `cum[2]` 而悬空升高；将 `iter_1`（`L1768`）与 `iter_2`（`L2018`）传入 `measure_object_base` 及 `_measure_plane2d` 的水平重关联基准改为仅平移 XY、保留原始物块顶面 Z 估计：
     `target_cur = np.array([float(target[0]) + float(cum[0]), float(target[1]) + float(cum[1]), float(target[2])], dtype=np.float64)`；
   - `_measure_plane2d(m2, depth2, T_cb2, zg_cur, target_cur)` 中 `zg_cur = zg + float(cum[2])` 保持不变，使其严格用**当帧实测 `m2.xyz_base[2]`（`z_top_live`）减去 `oneshot_side_insertion_m` 再对比已执行后的 `zg + cum[2]`**（第一步已修到位的 `dz` 在确认帧必归零，不再翻倍）。

---

### T2（`~28 行`）：确认帧排空相机旧缓存帧 + 落盘帧时间戳诊断

1. **[visual_servo.py#L39-L84](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L39-L84) `ServoConfig` 与 [parse_servo_config (L300-L315)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L300-L315)**：
   - 在 `ServoConfig` 末尾新增字段 `oneshot_drain_frames: int = 0`（**默认值必须设为 `0`**：确保 [visual_servo_offline_check.py#L276](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py#L276) 的 `ServoConfig(...)` 相等断言及 [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py) 既有有限帧序列测试 100% 零改动通过）；
   - 在 `parse_servo_config` 用 `_check_int(cfg, "oneshot_drain_frames", 0, 0, 5)` 校验并传入 `ServoConfig`；
   - 在 [default.yaml#L480](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L480) `visual_servo:` 段配置 `oneshot_drain_frames: 2`（真机停稳后先丢弃 2 帧驱动缓存再正式采确认帧）。
2. **[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py) 确认帧排空与日志时间戳**：
   - 在 `run_visual_servo` 内编写局部辅助函数 `_grab_fresh_frame(drain_n: int)`：循环执行 `drain_n` 次 `ctx.get_frame()` 丢弃旧帧（每次后调 `ctx.estop_check()`），随后采集正式帧并记录 `frame_mono_s = round(time.monotonic(), 6)` 及 `drained = int(drain_n)`；
   - 在 `oneshot_align_move` 的 `iter_1`（[L1748](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1748)）与 `iter_2`（[L2006](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2006)）调用 `_grab_fresh_frame(cfg.oneshot_drain_frames)`（`iter_0` 首帧在机械臂停稳后同样可记录 `frame_mono_s`）；
   - 在 [ServoLogger.record_iter (L1037-L1074)](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1037-L1074) 增加可选关键字参数 `frame_mono_s: Optional[float] = None, drained_frames: Optional[int] = None, settle_s: Optional[float] = None, settle_ptp_deg: Optional[float] = None`（非 `None` 时写入 `entry`，旧调用方不传时输出结构逐字不变）。

---

### T3（`~52 行`）：复用滑窗位置极差法的实测停稳门禁 `_wait_arm_still`

> [!IMPORTANT]
> **硬件红线提醒**：严禁用 `|q_meas - q_cmd|`（受 J1 静摩擦 `Fs=0.75 N·m` 影响稳态常驻 `0.4°~0.7°`）或原始 `|v_meas|`（`rs-06` 静止噪声峰值 `10.7°/s`）判停稳！必须复用 [safe_exit.py#L311-L320,L845](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L311-L320) 的缓存快照 `_arm_snaps`（零 CAN 发送帧）与滑窗位置峰峰值 `max(q_meas) - min(q_meas)`。

1. **[grasp_flow.py#L83-L106](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L83-L106) 新增 `_wait_arm_still` 并原位扩展 `_wait_settle`**：
   - 从 `utils.safe_exit` 导入 `_arm_snaps`；新增函数：
     ```python
     def _wait_arm_still(
         grasp_driver: Any,
         min_dwell_s: float,
         *,
         max_wait_s: float = 0.60,
         window_s: float = 0.08,
         still_deg: float = 0.12,
     ) -> dict[str, Any]:
     ```
   - 行为契约：
     - 若 `min_dwell_s <= 0.0 and max_wait_s <= 0.0`：直接返回 `{"elapsed_s": 0.0, "ptp_deg": None, "settled": True}`；
     - 若 `grasp_driver is None` 或 `_arm_snaps(grasp_driver)[0]` 不可用/含 `None`（离线假驱动兼容）：退化为原 `_wait_settle(min_dwell_s)` 并返回 `{"elapsed_s": float(min_dwell_s), "ptp_deg": None, "settled": True}`；
     - 真机/带状态缓存驱动：以 `10 ms`（`0.01 s`）步长循环（每步检查 `_estop_get().latched` 抛 `EStopAbort`，并调用 `_safe_exit_mod._ui_pump_hook()`），读取 6 轴 `q_meas` 追加至 `(t_mono, q_meas)` 滑窗队列；
     - 当已等待时间 `elapsed >= max(float(min_dwell_s), float(window_s))` 且最近 `window_s`（`80 ms`）内有效样本数 `>= 4` 时，计算 6 轴极差 `ptp_deg = float(np.degrees(np.max(np.ptp(win_q, axis=0))))`：
       - 若 `ptp_deg <= float(still_deg)`（`0.12°`）：立即返回 `{"elapsed_s": elapsed, "ptp_deg": ptp_deg, "settled": True}`；
     - 若 `elapsed >= max(float(min_dwell_s), float(max_wait_s))`（默认 `0.60 s` 上限）：打印 `[Settle] 停稳等待达上限 {elapsed:.2f}s（80ms 极差 {ptp_deg:.3f}° > {still_deg:.2f}°），继续下一步` 并返回 `{"elapsed_s": elapsed, "ptp_deg": ptp_deg, "settled": False}`。
   - 在 `_execute_grasp`（[L1930](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1930) `pregrasp_settle_s`）与 `_attempt_close`（[L1115](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1115) `_eff_settle_s`）将原 `_wait_settle(s)` 升级为 `_wait_arm_still(grasp_driver, s, max_wait_s=max(float(s), 0.60))`（当 `s == 0.0` 时保持零等待旧行为不变，确保既有单测耗时与 mock 契约零退化！）。
2. **[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py) 与 [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 接入伺服停稳门禁**：
   - `ServoConfig` 新增 `oneshot_settle_max_s: float = 0.60`（范围 `[0.0, 2.0]`）与 `oneshot_still_deg: float = 0.12`（范围 `(0.0, 2.0]`），`parse_servo_config` 同步校验并在 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L470) 显式写出；
   - `ServoContext`（[L909](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L909)）新增可选回调 `wait_still: Optional[Callable[[float], Optional[dict[str, Any]]]] = None`（默认 `None` 时回退原 `ctx.sleep(s)` + `ctx.estop_check()`，确保 `OneshotZeroMoveTests` 等 `events` 断言 100% 原样通过）；
   - 在 `run_visual_servo` 的 `oneshot` 三个停稳点（`iter_0` 拍前 [L1338](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1338)、`step_1` 走完拍 `iter_1` 前 [L1708](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1708)、`step_2` 走完拍 `iter_2` 前 [L1969](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1969)）统一调局部 `_dwell_oneshot(cfg.oneshot_settle_s)`（优先走 `ctx.wait_still`，并将返回的 `elapsed_s` / `ptp_deg` 记入 `record_iter`）；同时若 `iter_1` 确认收敛不再走第 2 步，此时已在 `iter_1` 拍前完成了实测停稳，随后直接干净进入 `descend`；
   - 在 [main.py#L2417-L2457](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2417-L2457) 构造 `servo_ctx` 时挂载：
     `wait_still=(lambda min_s: _wait_arm_still(grasp_driver, min_s, max_wait_s=eff_vs_cfg.oneshot_settle_max_s, still_deg=eff_vs_cfg.oneshot_still_deg))`。

---

### T4（`~18 行`）：确认帧独立残差死区 `oneshot_confirm_threshold_m`（防追噪声补拳）

1. **[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py) 与 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)**：
   - `ServoConfig` 新增 `oneshot_confirm_threshold_m: float = 0.005`（默认 `5 mm`；`parse_servo_config` 用 `_check_float(cfg, "oneshot_confirm_threshold_m", 0.005, 0.0, 0.050, lo_inclusive=False)` 解析；[default.yaml#L482](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L482) 显式配置 `oneshot_confirm_threshold_m: 0.005`）；
   - 在 `run_visual_servo` 的 `iter_1` 确认帧残差门控处（[L1835-L1893](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1835-L1893)）：
     - 当 `not split_pending`（第 1 步未因超 `18 mm` 折半，即第 1 步已按全量目标执行）时，收敛门槛采用 `cfg.oneshot_confirm_threshold_m`（`res2 < cfg.oneshot_confirm_threshold_m` 或 `norm(step_2) < cfg.oneshot_confirm_threshold_m` 即判已居中收敛，`step=[0,0,0]`）；
     - 当 `split_pending == True`（初偏 `> 18 mm` 第 1 步仅走了一半，本来就待补下半步）时，仍沿用 `cfg.convergence_threshold_m`（`3 mm`），确保真大偏差的第二步补齐不被吞掉（且既有单测 `test_over_limit_half_step_reconfirm_then_top_up` `24mm -> 12mm + 12mm` 100% 保持通过）。

---

### T5（`~34 行`）：J1 `friction_ff` 减速半程过冲单向锁存关断

1. **[default.yaml#L60-L67](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L60-L67) 配置**：
   - 在 `robot.friction_ff.j1` 下新增可选键：
     `overshoot_latch_deg: 0.05`（注释注明：`> 2` 倍 `rs-06` 编码器 LSB `0.022°`；`null` 或省略 = 关闭锁存，保持纯开环旧行为）。
2. **[grasp_driver.py#L480-L530](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L480-L530) `_parse_friction` 与 `_j1_friction_extra` 扩展**：
   - 在 `_parse_friction` 初始化 `self._fric_overshoot_rad: Optional[float] = None` 与 `self._fric_latched_gen: int = -1`；若 `j1.get("overshoot_latch_deg") is not None`，校验为有限正数（不能是 `bool`，`<= 0` 抛 `ValueError`）并存为 `math.radians(float(j1["overshoot_latch_deg"]))`（省略或 `None` 时为 `None`，保证 [friction_ff_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/friction_ff_offline_check.py) 既有 5 键字典测试零改动兼容！）；
   - 在 `_j1_friction_extra(self, now: Optional[float] = None)`（[L712](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L712) 调用处传入 `now`）：
     - 若 `st is None or not st.active` 或 `qd == 0.0`：`return`（`_tau_ff_extra[0]` 维持 `0.0`）；
     - 若 `self._fric_overshoot_rad is not None`：
       1. 若 `self._fric_latched_gen == st.gen`：**直接 `return`**（本段 `gen` 已锁存关断，绝不随摆动在 `0 ↔ +0.354 N·m` 间反复横跳；下一段 `st.load()` 自增 `st.gen` 后自动解锁！）；
       2. 计算当前流归一化进度（**不改 `smooth_motion.py`**，直接复用已有 `st.index(t_now)` 与 `st._Q` 长度）：
          `t_eval = time.perf_counter() if now is None else float(now)`，读取 `q_arr = getattr(st, "_Q", None)`，`n_intervals = max(len(q_arr) - 1, 1) if q_arr is not None else 1`，`prog = st.index(t_eval) / float(n_intervals)`；
       3. **仅当 `prog >= 0.5`（已进入减速半程）** 时，调用 `qm = self._cached_arm_q(poll=False)`（零 CAN 帧，若 `qm is None` 则跳过不锁存，严守丢反馈不合成 `0.0` 红线）：
          计算沿运动方向的跟踪滞后 `lag_rad = (float(self._controller._q_target[0]) - float(qm[0])) * (1.0 if qd > 0.0 else -1.0)`；
          若 `lag_rad < -self._fric_overshoot_rad`（即实测 `qm[0]` 已跑在指令 `q_target[0]` 前方超过 `0.05°` 发生过冲），置 `self._fric_latched_gen = int(st.gen)` 并立即 `return`（`_tau_ff_extra[0] = 0.0`）！

---

### T6（`~30 行`）：仅对 `servo-align` 微调步施加实测急动度时长下限（不碰 `smooth_motion.py`）

1. **配置与实测参数溯源（[default.yaml#L489](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L489) + [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py)）**：
   - 在 `ServoConfig` 新增 `oneshot_max_jerk_rad_s3: Optional[tuple[float, ...]] = None`（默认 `None` = 不施加额外急动度下限，兼容既有 `ServoConfig` 相等断言）；
   - 在 `parse_servo_config` 解析 `oneshot_max_jerk_rad_s3`：允许 `None`、正有限标量（展开为 6 元组）或长度 6 的正有限数字序列（拒绝 `bool`、`<=0`、`NaN/Inf`、错长，报错前缀 `"oneshot_max_jerk_rad_s3:"`）；
   - 在 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) `visual_servo:` 段填入从 [20261122-220639_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261122-220639_exit.npz) 全部 14 段无振关节 PTP 按完全相同公式 `60·|Δq|/T³` 实测提取的 `P75` 分位数（注释写明 npz 文件名与计算公式）：
     `oneshot_max_jerk_rad_s3: [5.6, 12.1, 7.4, 7.5, 12.2, 9.2]`。
2. **[grasp_flow.py#L491-L567](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L491-L567) `_pregrasp_ptp` 与 [main.py#L2338-L2347](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2338-L2347) `_servo_side_ptp_move`**：
   - `_pregrasp_ptp` 签名末尾增加可选关键字参数 `max_joint_jerk: Optional[Any] = None`（默认 `None`：`ready→observe`、`observe→pregrasp`、`pregrasp→grasp` 三处既有调用点完全不受影响，时长逐位不变！）；
   - 在 `_pregrasp_ptp` 内 `plan_safe_duration_joint` 算出 `dur` 之后：若 `max_joint_jerk is not None`，复用 `_as_joint_vel_limits` 解析 6 轴上限 `j_caps`（标量则 `np.full(n, float(max_joint_jerk))`），按五次多项式精确边界急动度峰值公式计算下限：
     `dq_abs = np.abs(qb - qa)`，
     `t_jerk = float(np.max((60.0 * dq_abs / np.maximum(j_caps, 1e-6)) ** (1.0 / 3.0)))`，
     令 `dur = max(float(dur), t_jerk)`（只延长不缩短；例如 `Run 4` `+2.51°` J1 微调自动从 `0.450 s` 柔化至 `0.777 s`，急动度压降 `80%` 并跨出 J1 `0.52 s` 共振周期）；
   - 在 `main.py` 的 `_servo_side_ptp_move` 中向 `_pregrasp_ptp(...)` 传入 `max_joint_jerk=eff_vs_cfg.oneshot_max_jerk_rad_s3`。
3. **同步更新 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 顶部/对应文件改动台账注释**（补充 `2026-11-22-06` 条目，确保 `verify_sources.py` 退出码为 `0`）。

---

## 三、验收门禁（可直接复制执行）

### 1. 必过离线门禁命令块

```bash
# 1) 上游快照完整性与禁止越界文件核查（smooth_motion / arm_planner / safe_exit 必须无 diff！）
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS diff --stat \
  reference/reBot-DevArm-Grasp/utils/smooth_motion.py \
  reference/reBot-DevArm-Grasp/utils/arm_planner.py \
  reference/reBot-DevArm-Grasp/utils/safe_exit.py

# 2) 新增与既有契约单测全集
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/test_oneshot_servo.py \
  tests/test_per_joint_vel_limit.py \
  tests/test_smooth_descend.py \
  tests/test_side_flag.py \
  tests/test_gripper_safety.py \
  tests/test_grasp_main_stop.py

# 3) 伺服与摩擦前馈离线回归脚本
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/friction_ff_offline_check.py
```

### 2. 必须新增并跑通的 6 条离线断言点

1. **`T1` 双帧 `top_surface` Z 递减契约（`tests/test_oneshot_servo.py`）**：构造带真实非空 `mask` 与深度图的合成顶面（使 `measure_object_base` 真正走 `measure_top_surface_base` 返回 `"z_top"`），设 `z_top = zg + 0.015 + 0.004`（首帧 `dz_1 = +4.0 mm`）且初偏超限触发两步移动；断言第 1 步执行 `+4.0 mm` 后，确认帧重测的 `dz_2` 严格递减至 `0.0 mm`（`abs(dz_2) < 1e-6`，绝不再重复返回 `+4.0 mm`），最终总 `offset[2] == +0.004 m` 而非 `+0.008 m`。
2. **`T2` 旧帧排空与时间戳落盘（`tests/test_oneshot_servo.py`）**：设 `oneshot_drain_frames=2`，模拟相机帧队列在第 1 步移动后前 2 帧仍返回移动前旧像素 `u=708`、第 3 帧起才返回居中后新像素 `u=673.5`；断言 `iter_1` 丢弃前 2 帧旧画面、采到第 3 帧直接判居中收敛（仅调用 `ctx.move` **1 次**而非 2 次），且 `servo_log.json` 的 `iterations[1]` 含 `frame_mono_s` 与 `drained_frames == 2`。
3. **`T3` 滑窗位置极差停稳门禁（`tests/test_oneshot_servo.py`）**：构造模拟抖动电机快照（前 `0.28 s` J1 以 `0.45°` 幅值摆动、同时存在 `0.5°` 恒定静摩擦偏差与 `9°/s` 随机 `v_meas` 噪声，`0.28 s` 后位置稳定在 `±0.022°` 内）；断言 `_wait_arm_still` 不会在 `0.15 s` 提前放行，而是在 `~0.36 s`（稳定满 `80 ms` 窗）精准放行（`settled == True`），且在持续摆动不止时严格在 `max_wait_s = 0.60 s` 封顶返回不死锁。
4. **`T4` 确认帧 `5 mm` 死区 vs 折半步补齐（`tests/test_oneshot_servo.py`）**：单步对正后确认帧若出现 `4.0 mm` 边缘残差（`split_pending == False`），断言 `< oneshot_confirm_threshold_m (5 mm)` 直接收敛不走第 2 步；而初偏 `24 mm > 18 mm` 折半走 `12 mm` 后（`split_pending == True`），确认帧残差仍正常触发第 2 步补齐至 `24 mm`。
5. **`T5` J1 减速半程单向锁存（`scripts/friction_ff_offline_check.py`）**：开启 `overshoot_latch_deg: 0.05`：
   - `prog = 0.10 < 0.5` 且反向静摩擦预偏置 `qm` 超前 `qc` `0.30°` 时，**不误锁存**（`_tau_ff_extra[0]` 正常输出）；
   - `prog = 0.75 >= 0.5` 且 `qm` 超前 `qc` `0.08° > 0.05°` 时，**立即锁存归零**，且同 `gen` 后续拍即使 `qm` 回落至 `qc` 仍保持 `0.0` 不抖振；新 `stream.load()` 切换 `gen` 后自动恢复前馈。
6. **`T6` 微调步急动度时长抬升且不影响常规段（`tests/test_oneshot_servo.py`）**：模拟 `_pregrasp_ptp` 对 `ΔJ1 = 2.51°`、`nominal_s = 0.45`：不传 `max_joint_jerk` 时 `dur == 0.45 s` 不变；传入 `[5.6, 12.1, 7.4, 7.5, 12.2, 9.2]` 时 `dur` 自动延长至 `~0.777 s`（满足 `60 * |Δq| / dur³ <= 5.6`）。

### 3. 真机验证观察点与交付复用清单要求

- **真机对比验收**：跑 5~8 把 `--side --log`，用 `motion_trace_report.py` 与 `servo_log.json` 核验：
  1. 常规偏差（`≤ 18 mm`）`visual_servo` 物理移动次数从 `2` 次降为 `1` 次，`iter_1` `dz` 不再重复首帧值；
  2. `visual_servo` 段 J1 停机后峰峰值回摆从 `Run 4` 的 `1.23°`（`11.8 mm`）压降至 `≤ 0.30°`（`< 3 mm`）。
- **交付说明硬性要求（AGENTS.md §1）**：SWE 交付时必须逐条列出复用了哪些既有文件、函数/常量及行号（如 `_arm_snaps`、`_as_joint_vel_limits`、`SetpointStream.index`、`finger_gap_px` 等）以及具体改动点。
