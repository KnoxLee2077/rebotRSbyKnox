# SWE 任务书 `20261124-03`：`--side-mode j1_aim_direct` 直飞抓取中段抖动根因修复与抗抖丝滑优化

## 前置信息与安全边界

- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器与 Git 命令**（禁止使用系统裸 `python3`）：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - Git：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **协作与安全红线（`AGENTS.md`）**：
  - **复用优先、改而不复制**：在原函数、原配置块、原常量上扩展；默认 `side_mode: "reobserve"` 路径**必须保持逐位不变**。
  - **严禁恢复已证伪方案**：严禁添加 J1 闭环积分摩擦 `tau_i`、开环低速静摩擦 `fs_assist_nm` 或对 `v_meas` 求导算惯性力；严禁开启 `side_observe_azimuth_blend > 0`。
  - **电机安全底线**：严禁对重力关节（J2/J3/J5）设 `kp=0`；严禁靠调大 `kd` 造阻尼感；反馈丢失/超时严禁合成 `0.0` 位姿。
  - **严禁触碰的文件 / 开关**：
    - `reference/reBotArm_control_py/**`（上游只读真源）
    - `scripts/graspnet_camera_demo.py` 等 `provenance/upstream-lock.json` 锁定快照
    - `config/default.yaml` 中 `reobserve.side_mode` 默认值仍保持 `"reobserve"`、`side_observe_azimuth_blend: 0`、`visual_servo.cumulative_limit_m: 0.030`
    - 既有 `test_gripper_safety.py` 严禁跳过或放宽
  - **本机改动登记**：改动 `config/default.yaml`、`scripts/main.py`、`drivers/robot/grasp_driver.py` 时，必须同步更新 [`scripts/verify_sources.py`](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 的 `ALLOWED_LOCAL_MODS` 注释说明并保证退出码 `0`。

---

## 一、实测病根与量化依据（34 把真机 500 Hz 录波 A/B 对标）

**证据基线**（2026-11-23 ~ 2026-11-24，统一使用 `ReBot_Arm_RS.urdf` `gripper_end` FK + 零相位 Butterworth 1.5–15 Hz 带通）：
- **对照组 `reobserve`（`n = 15` 把）**：`Log/trace/20261124-141515_exit.npz`、`141626_exit.npz`、`162528_exit.npz`、`20261123-204206_exit.npz` 及对应 `Log/stop/*/servo/servo_log.json`（含 `161802..161843`、`162553..162626`）。
- **实验组 `j1_aim_direct`（`n = 19` 把，`100% holding` 但中段抖动明显）**：`Log/trace/20261124-143738_exit.npz`（9 把 `143410..143716`）、`162055_exit.npz`（4 把 `161928..162029`）、`162344_exit.npz`（6 把 `162118..162314`）。

> 注：`sdk_move`（抓后直抬 `osc=1.43 vs 1.61 mm`）与 `return_ready`（`osc=1.46 vs 1.55 mm`）两组几乎一致，说明抖动根因**不在底层电机/PID，而在直飞规划链与前馈锁存**。

| 编号 | 实测病根 | 量化证据（`reobserve` vs `j1_aim_direct`） | 对应任务 |
|---|---|---|---|
| **R1** 🔴 | **S6 `step_2` 抹除 `adv_vec` 导致“前扑 +20 mm → 猛退 -20 mm → 再推”三连抽搐（代码 Bug）** | [`visual_servo.py#L2447-L2518`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2447-L2518)：`step_1` 移至 `xp + step_1 + adv_vec` 并置 `land_adv_done=True`（`cum` 不含 `adv_vec`）；一旦确认帧进 `step_2`，`adv_rem=0` 导致下发 `xp + cum + step_2 + 0` 物理倒退回 `pre6d_land`。4/12 次 `side` 直飞 100% 复现：`143635`（`+17.4→-14.5 mm`）、`161949`（`+21.0→-22.7 mm`, `path=45 mm`）、`162011`（`+15.8→-16.6 mm`, `dy` 震荡 `+5.0→-7.3→+10.4 mm`）、`162139`（`+22.4→-22.4 mm`, `path=47 mm`, `ring=2.92 mm`）。 | **T1** |
| **R2** 🔴 | **直飞 S6 强行叠加 `+14~22 mm` `+tool_x` 前移，破坏 `reobserve` 纯 2D 微调的稳态并触发多余启停/摆头** | 对比 S6 `visual_servo`：`reobserve` 路径中位 `14 mm`、`ring=0.68 mm`（max `1.92 mm`）、`J1_ptp=0.29°`；`j1_aim_direct` 路径飙至 `21 mm`（max `47 mm`）、`ring=0.98 mm`（max **`5.83 mm`**，`143738 [82]`）、`J1_ptp=0.73°`（**2.5×**）；`143410/161949/162118`（3/12）原本 `|step_1|<3 mm` 已居中仍被 `adv_vec` 强行拖出多走一脚；`z_cam` 被压到 `155~160 mm` 贴近深度盲区。离线验证 17 组非 `top` 直飞从 `d_land=76~80 mm` 直接 S7 关节 PTP 推进，`15/17` 直线偏差 `<=3.0 mm`（`P95=3.23 mm`, max `3.62 mm`），且上述 4 把因 R1 倒退实际已真机跑通 76 mm 直推 `4/4 holding`。 | **T2** |
| **R3** 🔴 | **高位 `Ready → pre6d_land` 一步直落把残余 `ΔJ1 (13°~41°)` 压进 3 秒慢爬，`J1` 粘滑时长暴涨 2.7~3.0×** | Step 1 `_j1_aim_at_ready` 只对准物体中心 `-atan2(y,x)`（且 `<8°` 跳过），选型后 `pre6d_land` 与当前 `J1` 在 `14/17 (82%)` 样本中仍差 **`8.3°~41.5°`**（中位 `16.3°`）。`Ready → pre6d_land` 因 `J2/J4/J6` 大转角（`sum_dq=242°`）拉长到 **`2.95 s`**（`reobserve` `observe→pregrasp` 仅 `1.70 s`），且 [`grasp_flow.py#L2222`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2222) 跳过 `_j1_lead`：导致 `J1` 峰速腰斩（`18.4→9.4°/s`），`<8°/s` 粘滑区时长 **`0.63→1.73 s`（2.7×，最差 `2.97 s`）**，`J1` 停滞 **`0.07→0.21 s`（3.0×）**，TCP 颤振 `P90` 升至 **`3.09 mm`**，落地后带 `0.41°~0.84°` 滞后在 S6 停稳窗内自漂（`[71]→[72]` 漂 `+0.51°` ≈ `4.5 mm`）。而折叠 `Ready` 态单转 `J1`（`j1_aim` / `return_ready` Leg 2）实测 `strib=0.45 s, stall=0.04~0.06 s, ring=0.39 mm`，为全机最稳段。 | **T3** |
| **R4** 🔴 | **J1 `overshoot_latch` 在 `prog >= 0.5` + `0.05°` 过早断崖关断库仑前馈，造成后半程失助滞后 `1.13°` 及 `6.8 mm` 停车回弹** | 7 份录波 86 段有效 `J1` 运动统计：**`60/63 (95.2%)`** 次锁存关断发生在 **`u < 0.78`**（多数在 `u=0.50` 峰值速度处，剩 `0.8~1.35 s` 行程）。1 拍（2 ms）内 `tff0` 从 `±0.38 N·m` 归 `0` 后，后半程失去库仑前馈，`J1` 滞后飙至 **`P90=0.92° / max=1.13°`**（`[81]` `1.10°` ≈ `10.8 mm`, `162055 [31]` `1.13°`），`[73] descend` 触发后先滞后 `+0.66°` 再反向猛弹至 `-0.64°`（`ring=6.80 mm`）。而 `u >= 0.78` 末段触发的 3 段后段滞后仅 `-0.06°`（零粘滞回弹）。 | **T4** |

---

## 二、分项实施规范（`T1` ~ `T5`）

### T1 — 修复 `visual_servo.py` `step_2` 遗漏 `adv_vec` 的倒退硬 Bug（`~15 行`）

- **目标文件**：[`reference/reBot-DevArm-Grasp/utils/visual_servo.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2444-L2550)
- **定位函数**：`run_visual_servo(...)` 内 `oneshot_plane_2d` + `oneshot_align_move` 的 `step_2` 补齐分支。
- **精确改动**：
  1. 区分“尚待补走的前移量（用于死区门控）”与“相对 `xp, yp, zp`（`pre6d_land`）的绝对目标前移量（用于 `ctx.move` 坐标计算）”：
     - 保留 `adv_rem = np.zeros(3) if land_adv_done else adv_vec` 仅用于 L2455 死区门控（`float(np.linalg.norm(adv_rem)) <= 1e-4`）以及 `land_adv_done` 标志更新；
     - 在 L2507-L2519 的 `ctx.move(...)` 绝对坐标计算中，改用 `adv_abs = adv_vec`（即 `xp + cum[0] + step_2[0] + adv_vec[0]`，三轴同），因为 `xp, yp, zp` 始终是 `pre6d_land` 而 `cum` 严格锁定 `tool_x = 0`，无论 `adv_vec` 是在 `step_1` 已走还是在 `step_2` 补走，执行完 `step_2` 后的绝对位姿都必须停在 `pre6d_land + cum + step_2 + adv_vec`（= 标准 `pre6d + cum + step_2`），**严禁把已执行的 `adv_vec` 扣回导致机械臂倒退**。
  2. 保持 `res.offset` / `cum` 的 `tool_x` 投影严格为 `0.0`（防拉空铁律不变）。
- **需同步扩展单测**：[`tests/test_phase4_j1_aim_direct.py`](file:///mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py#L407-L474) `ServoAdvanceToolXTests` 新增回归用例 `test_non_split_confirm_step2_keeps_advance_no_retreat`（模拟 `step_1` 非折半已走 `+14 mm`，确认帧仍测到 `6 mm` 横向残余触发 `step_2`，断言 `step_2` 的 `x` 坐标仍为 `pre[0] + 0.014`，绝不退回 `pre[0]`）。

---

### T2 — 直飞 S6 回归与 `reobserve` 一致的纯 2D 居中，由 S7 从 `pre6d_land` 一杆直推（`~45 行`）

- **核心思路**：对照 `reobserve`，S6 只做纯截面 `(tool_y, base_z)` 对正（`advance_tool_x_m = 0.0`），已居中则 0 移动直进 S7；`pre6d_land → grasp6d`（`<=76 mm`）交由 S7 一次单调关节 PTP 推完，消除 S6 多余启停、`z_cam` 贴盲区与推入前二次加速。
- **目标文件与精确改动**：
  1. [`reference/reBot-DevArm-Grasp/config/default.yaml`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L504-L509)：
     - 在 `grasp_pipeline.grasp.reobserve` 下新增开关：
       ```yaml
       direct_s6_advance: false       # false=直飞 S6 停留在 pre6d_land 做纯 2D 对正、由 S7 一杆直推（同 reobserve，消二次启停与过冲）；true=旧行为 S6 混入 +tool_x 前移
       ```
  2. [`reference/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L478-L525)（`parse_side_reobserve_cfg`）：
     - 解析并强校验 `direct_s6_advance`（必须为 `bool` 或缺失/None；默认 `False`，非 bool 抛 `ValueError`），返回键 `"direct_s6_advance": bool(...)`。
  3. [`reference/reBot-DevArm-Grasp/scripts/main.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L3288-L3299)（`pregrasp_adjust_hook`）：
     - 将 `advance_tool_x_m` 改为：
       ```python
       advance_tool_x_m=(
           float(_direct_land_extra_m)
           if bool(side_reobs_cfg["direct_s6_advance"])
           else 0.0
       ),
       ```
     - 同时在 `scripts/main.py` L3587 传给 `_execute_grasp` 的 `pregrasp_land_extra_m` 保持 `float(_direct_land_extra_m)` 不变（落地仍落在安全 `pre6d_land`），并新增 opt-in 参数 `s6_land_advanced_fn`（见第 4 步）：
       ```python
       pregrasp_land_advanced_fn=lambda: bool(
           servo_state["result"] is not None
           and getattr(servo_state["result"], "land_adv_done", False)),
       ```
  4. [`reference/reBot-DevArm-Grasp/utils/grasp_flow.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2030-L2045) & [`L2350-L2405`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2350-L2405)（`_execute_grasp`）与 [`L1397-L1406`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1397-L1406)（`_attempt_close`）：
     - `_execute_grasp` 新增可选参数 `pregrasp_land_advanced_fn: Optional[Callable[[], bool]] = None`（默认 `None` = 旧契约不变）。
     - 当 `_land_extra > 1e-6` 且未在 S6 完成物理前移（`pregrasp_land_advanced_fn is not None and not pregrasp_land_advanced_fn()`）时，在 L2350 前将 `(xp, yp, zp)` 同步更新为实际停泊点 `(xp_l, yp_l, zp_l)`（且 `shift_pre` 叠加 `d` 后传给 `_attempt_close`），保证：
       - `descend_nominal_s(pre6d, grasp6d, ...)` 按真实推入行程（`62~76 mm`）计算时长（`1.24~1.52 s`，不会被低估为 `48~62 mm` 导致推入偏快）；
       - `rep["final_pregrasp6d"]` 真实记录臂起推位置。
     - 在 `_attempt_close`（L1400 `_pregrasp_ptp`）中，计算 `push_dist_m = norm(grasp6d[:3] - pre6d[:3])`：当 `push_dist_m > 0.065` 时将 `max_line_dev_m` 设为 `0.004`（覆盖实测 17/17 样本 max `3.62 mm`，仍 `< 1/6` 全开爪 `26 mm` 单侧余量），`push_dist_m <= 0.065` 维持 `0.003` 不变（`reobserve` 62 mm 逐位一致）。
- **需同步检查的既有契约单测**：
  - [`tests/test_phase4_j1_aim_direct.py`](file:///mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py#L569-L595)（`ExecuteGraspLandingBackoffTests` 不传 `pregrasp_land_advanced_fn`，保持全绿）；
  - 核对 `scripts/phase4_direct_gate_audit.py`（`land_adv_done` 统计字段仍合法，当 `direct_s6_advance=false` 时统计项为 `0/N` 不影响 Report C 准入门禁，详见 `test_phase4_j1_aim_direct.py#L667`）。

---

### T3 — 直飞 Step 3 镜像 `_move_ready_staged`：折叠 `Ready` 高空先单轴对正 `pre6d_land` 的 `J1`，再无 `J1` 下落（`~35 行`）

- **核心思路**：借鉴 `reobserve` 避开长段低速 `J1` 与 `return_ready` 两段解耦的成功经验——在直飞 Step 3（操作员确认后、臂仍在折叠 `Ready` `r ≈ 0.29 m` 安全高度）先单轴快速把 `J1` 转到 `pre6d_land` 精确目标角 `q_land[0]`，随后的 `2.5~3.5 s` `to_pregrasp_ptp` 全程 **`ΔJ1 = 0°`**，彻底消灭下落段 `1.73~2.97 s` 粘滑与着陆甩尾。
- **目标文件与精确改动**：
  1. [`reference/reBot-DevArm-Grasp/config/default.yaml`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L504-L509)：
     - 在 `grasp_pipeline.grasp.reobserve` 下新增开关：
       ```yaml
       direct_pregrasp_j1_first: true  # true=直飞 Step 3 在折叠 Ready 态先单轴对正 pre6d_land 的 J1，再纯 J2..J6 下探（镜像 return_ready，消 3s 慢段 J1 粘滑）；false=旧行为 6 轴直落
       ```
  2. [`reference/reBot-DevArm-Grasp/utils/grasp_flow.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L478-L525)（`parse_side_reobserve_cfg`）：
     - 解析并校验 `direct_pregrasp_j1_first`（bool 或缺失/None，默认 `True`，非 bool 抛 `ValueError`）。
  3. [`reference/reBot-DevArm-Grasp/utils/grasp_flow.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2020-L2045) & [`L2214-L2285`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2214-L2285)（`_execute_grasp`）：
     - 新增 opt-in 参数 `pregrasp_ptp_j1lead: bool = False`（默认 `False`，`reobserve` 与所有既有调用者逐位不变！）。
     - 在 L2222 处：
       - 若 `pregrasp_joint_ptp` 为 `True` 且 `pregrasp_ptp_j1lead` 为 `True` 且 `(j1lead or {}).get("enabled", False)`：
         - 在进入 `_pregrasp_ptp` 之前，先调用 `_j1_lead(controller, grasp_driver, pose6d_to_mat4(xp_l, yp_l, zp_l, rxp, ryp, rzp), j1lead, max_joint_jerk=max_joint_jerk)`（复用原函数！注意：`_j1_lead` 内部用 `ik_check(T_goal, q_seed)` 求解精确 `q_land[0]`，然后委托 `rotate_j1_to_rad` 完成 `min_delta_deg=3.0°` 门控 + `j1_vel_rad_s=0.65` + 全局急动度下限 + `verify_traj` + `_home_leg_clearance` + `watchdog`）；
         - 建议在 `_j1_lead` 内按与 `_pregrasp_ptp` 一致的种子顺序：**优先 `qa`（commanded start），`q_seed` 兜底**，确保单轴预转的 `q1_goal` 与紧接着 `_pregrasp_ptp` 选中的 IK 分支 100% 同源！
         - 成功则记录 `_j1_lead_ran = True`，并补 `_wait_arm_still(grasp_driver, 0.08, max_wait_s=0.35)` 短停稳后再进 `_pregrasp_ptp`；
         - 若 `_pregrasp_ptp` 随后失败回退笛卡尔 `move_to_traj`（L2264），按 `and not _j1_lead_ran` 门控避免重复跑第二次 `_j1_lead`。
  4. [`reference/reBot-DevArm-Grasp/scripts/main.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L3536-L3590)：
     - 传给 `_execute_grasp` 新增：
       ```python
       pregrasp_ptp_j1lead=bool(
           _direct_non_top
           and side_reobs_cfg["direct_pregrasp_j1_first"]
           and not args.stop),
       ```
- **既有契约保护**：[`tests/test_j1_lead.py#L946-L984`](file:///mnt/rebot/rebotRS/tests/test_j1_lead.py#L946-L984)（不传 `pregrasp_ptp_j1lead`，默认 `False`）与 [`tests/offline_check_side_ptp.py#L512`](file:///mnt/rebot/rebotRS/tests/offline_check_side_ptp.py#L512) 保持 100% 原样绿灯。

---

### T4 — 收敛 J1 `overshoot_latch` 到末段尾窗并平滑淡出（Python + C++ 双端同步，`~65 行`）

- **核心思路**：把实测 95.2% 提前在 `u=0.50` 误触发的过冲锁存，收敛到真正的末段减速尾窗（`prog >= 0.78`, 阈值 `0.12°` ≈ 5.5 LSB），并在触发后 `60 ms` 内线性淡出（单向不回升），消灭后半程 `1.13°` 失助滞后与 `6.8 mm` 停车回弹，同时保证 `--rt-backend python` 与 `--rt-backend cpp` 逐拍等价。
- **目标文件与精确改动**：
  1. [`reference/reBot-DevArm-Grasp/config/default.yaml`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L88-L101)：
     - 在 `robot.friction_ff.j1` 下更新/新增：
       ```yaml
       overshoot_latch_deg: 0.12          # 0.05->0.12（~5.5x rs-06 编码器 LSB 0.022°，过滤中段滑移噪声）
       overshoot_latch_min_prog: 0.78     # 仅末段 22% 减速尾窗允许触发（0.50 在 7 份录波中 60/63 次过早触发致后段滞后 1.13°）
       overshoot_fade_s: 0.06             # 触发锁存后 60ms (30拍) 线性淡出至 0（消 ±0.38Nm 单拍断崖冲击；0.0=旧瞬断）
       ```
  2. [`reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L656-L705)（`_parse_friction`）& [`L818-L867`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L818-L867)（`_j1_friction_extra`）& [`L345-L355`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L345-L355)（C++ config dict）：
     - `_parse_friction` 新增解析与校验：
       - `overshoot_latch_min_prog`（省略/None 默认 `0.5` 保兼容；必须为有限数字且 `0.0 <= v < 1.0`，否则 `ValueError`）；
       - `overshoot_fade_s`（省略/None 默认 `0.0` 保兼容；必须为有限数字且 `v >= 0.0`，否则 `ValueError`）；
       - 状态字段新增 `self._fric_latch_t0: float = 0.0` 与 `self._fric_latch_tau0: float = 0.0`（或衰减系数 `fade = max(0.0, 1.0 - (t_eval - t0) / fade_s)` 乘在 `raw` 上，严格单调递减至 `0.0` 且同 `gen` 永不回升）。
     - `_j1_friction_extra`：
       - 将 L844 `if prog >= 0.5:` 改为 `if prog >= self._fric_latch_min_prog:`；
       - 触发时记录 `self._fric_latched_gen = int(st.gen)`、`self._fric_latch_t0 = t_eval`；
       - 处于已锁存 `gen` 时：若 `self._fric_fade_s > 0.0`，计算 `fade = max(0.0, 1.0 - (t_eval - self._fric_latch_t0) / self._fric_fade_s)`，当 `fade <= 0.0` 返回 `0.0`，否则按 `raw * fade` 输出（保证只减不增、不反向、不抖动）。
     - 在 `_start_rt_loop` 传给 C++ 的 `friction` dict 中同步透传 `"overshoot_min_prog"` 与 `"overshoot_fade_s"`。
  3. **C++ 闭环同步（同构实现 + 重新编译）**：
     - [`reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L419)：`RtLoopConfig` 新增 `double fric_latch_min_prog = 0.5;`、`double fric_fade_s = 0.0;`；`RtLoopCore` 成员新增 `double fric_latch_t0_ = 0.0;`。
     - [`reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp#L462)：`fn("overshoot_min_prog", c.fric_latch_min_prog); fn("overshoot_fade_s", c.fric_fade_s);`。
     - [`reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L606-L638)：`RtLoopCore::j1_friction(...)` 实现与 Python 逐拍一致的 `prog >= cfg_.fric_latch_min_prog` 与 `fric_fade_s` 线性淡出。

---

### T5 — 离线回归单测、C++ 构建与 `verify_sources.py` 门禁（`~90 行`）

- **新增 / 扩展离线测试**：
  1. [`tests/test_phase4_j1_aim_direct.py`](file:///mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py)：
     - **T1 回归**：`test_non_split_confirm_step2_keeps_advance_no_retreat` —— 验证 `land_adv_done=True` 进入 `step_2` 时 `ctx.move` 绝对 X 保持 `pre[0] + 0.014`，绝不倒退回 `pre[0]`，且 `res.offset[0] == 0.0`。
     - **T2 回归**：`parse_side_reobserve_cfg` 校验 `direct_s6_advance`（默认 `False`、合法 `True/False`、非法类型 `ValueError`）；验证 `_execute_grasp(..., pregrasp_land_extra_m=0.014, pregrasp_land_advanced_fn=lambda: False)` 将实际 `pre6d_land` 传给 `_attempt_close`（计算推入时长与 `final_pregrasp6d` 含 `14 mm` 垫回），且 `push_dist_m > 0.065` 时 `_pregrasp_ptp` 收到 `max_line_dev_m=0.004`、`<= 0.065` 仍为 `0.003`。
     - **T3 回归**：`parse_side_reobserve_cfg` 校验 `direct_pregrasp_j1_first`（默认 `True`、非法类型 `ValueError`）；验证 `_execute_grasp(..., pregrasp_joint_ptp=True, pregrasp_ptp_j1lead=True)` 先执行 `_j1_lead` 再执行 `_pregrasp_ptp`，且当 `_pregrasp_ptp` 回退笛卡尔时不重复执行第二次 `_j1_lead`；同时验证 `pregrasp_ptp_j1lead=False`（`reobserve` 默认）仍跳过 `_j1_lead`。
  2. [`tests/test_rt_loop_core.py`](file:///mnt/rebot/rebotRS/tests/test_rt_loop_core.py) 与 Python 单测（可扩在 `tests/test_phase4_j1_aim_direct.py` 或 `tests/test_rt_integration.py`）：
     - **T4 回归（Python + C++ 对拍）**：验证 `overshoot_latch_min_prog=0.78` 在 `prog=0.55` 超前 `0.20°` 时**不锁存**、在 `prog=0.82` 超前 `0.15°` 时**触发锁存**；验证 `overshoot_fade_s=0.06` 在触发后 `0ms / 30ms / 60ms` 线性淡出至 `100% / 50% / 0%` 且不回升；验证非法值（`min_prog=1.0/-0.1`, `fade_s=-0.01`, `bool`）启动即抛 `ValueError`；验证 C++ `RtLoopCore` 与 Python `GraspDriver._j1_friction_extra` 数值误差 `< 1e-9`。
- **更新上游登记**：在 [`scripts/verify_sources.py`](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 的 `ALLOWED_LOCAL_MODS` 注释块补齐 `config/default.yaml`、`scripts/main.py`、`drivers/robot/grasp_driver.py` 本次改动条目。

---

## 三、验收门禁与真机复测标准

### 3.1 必跑离线校验与单测命令（全部退出码 `0`）

```bash
# 1) 重新编译 cpp_core（T4 同步了 rt_loop_core / bindings）
cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j

# 2) 上游快照完整性校验（必须退出码 0）
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/scripts/verify_sources.py

# 3) 核心回归单测套件（必须 0 失败、0 跳过新增用例）
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  /mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py \
  /mnt/rebot/rebotRS/tests/test_j1_lead.py \
  /mnt/rebot/rebotRS/tests/test_oneshot_servo.py \
  /mnt/rebot/rebotRS/tests/test_side_flag.py \
  /mnt/rebot/rebotRS/tests/test_smooth_descend.py \
  /mnt/rebot/rebotRS/tests/test_phase3_ptp_and_pregrasp.py \
  /mnt/rebot/rebotRS/tests/test_rt_loop_core.py \
  /mnt/rebot/rebotRS/tests/test_rt_integration.py \
  /mnt/rebot/rebotRS/tests/test_gripper_safety.py \
  -v
```

### 3.2 必测断言清单

1. **R1 消灭**：`step_1` 非折半走完 `+adv_vec` 后，`step_2` 的 `ctx.move` X/Y/Z 保持 `+adv_vec` 偏移，不再倒退。
2. **R2 消灭**：`j1_aim_direct` 默认 `direct_s6_advance=False`，S6 `advance_tool_x_m=0.0`，死区内 0 移动；`_attempt_close` 接收实际 `pre6d_land`，`push_dist_m > 0.065` 自动放宽 `max_line_dev_m=0.004`。
3. **R3 消灭**：`j1_aim_direct` 默认 `direct_pregrasp_j1_first=True`，折叠 `Ready` 态先单轴对正 `q_land[0]` 再下探 `J2..J6`；`reobserve` 路径 `pregrasp_ptp_j1lead=False` 逐位不变。
4. **R4 消灭**：`overshoot_latch` 在 `prog < 0.78` 不误关，`prog >= 0.78` 且超前 `> 0.12°` 时 `60 ms` 线性淡出；Python 与 C++ `RtLoopCore` 对拍一致。
5. **真机复测验收目标**（有支撑环境下跑 `--side --side-mode j1_aim_direct --planner-backend cpp --log` 连续 10 把）：
   - `to_pregrasp_ptp` 下探段 `J1` 粘滑时长 `< 0.2 s`（此前中位 `1.73 s`），停滞 `< 0.05 s`；
   - `visual_servo` 零倒退抽搐（`dcam_tx` 负向回跳 `0` 次），`ring` 中位降至 `<= 0.7 mm`（对标 `reobserve` `0.68 mm`）；
   - `overshoot_latch` `u < 0.78` 提前误触发 `0` 次，后段 `J1` 滞后 `P90 < 0.5°`；
   - 保持 `holding` 成功率不降。

### 3.3 交付复用清单要求（`AGENTS.md §1`）

SWE 交付说明中必须逐项列出：
1. 复用了哪些既有文件、函数/常量及行号（`rotate_j1_to_rad`、`_j1_lead`、`_wait_arm_still`、`_pregrasp_ptp`、`parse_side_reobserve_cfg`、`_j1_friction_extra`、`RtLoopCore::j1_friction`）；
2. 每个改动文件的增删行数与核心变更摘要；
3. 上述命令的实际运行结果（退出码与通过用例数）。
