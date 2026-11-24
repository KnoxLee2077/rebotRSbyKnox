# SWE 任务书：Phase 4「`--side` 高空 J1 转向对准 + 一步关节 PTP 直飞预抓位 + S6 近距校准抓取闭环（`j1_aim_direct`）」

- **任务书编号**：`20261123-05`（**Rev.1：已全量合入 Musewonder 交叉核验修订**）
- **前置基线 Commit**：`64972e2`（Phase 3B 已合入，`verify_sources.py` 退出码 `0`；既有 10 模块基线单测 **`284 tests OK`**）
- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测目录：`tests/`）
- **强制解释器与 Git**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁用系统裸 `python3`；`unittest` 必须从仓库根目录以点分模块名运行）
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`

> [!IMPORTANT]
> **必须遵守的安全底线与严禁触碰边界**
> 1. **默认保守与零损一键回退契约**：[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) `reobserve.side_mode` **默认保持 `"reobserve"`**（严禁随合入默认启用新链路！）。既有 `reobserve` 四步状态机（[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) `if side_preplan:` 块）与 `_reobserve` 函数本体（[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py) `_reobserve`）保持逐字不坏；真机灰度通过 CLI `--side-mode j1_aim_direct` 或显式改配置触发，在 Report C 达标（`n >= 10` 且转腰后 `|dy_tool_y| P95 < 10.0 mm`）前严禁切换默认。
> 2. **严禁放开 S6 对抓取终点 `grasp6d` 的 `tool_x = 0` 防拉空锁**：Report A 新格式 24 帧实测显示 S6 掠射点云在 `tool_x` 上存在 `+10.42 mm` 中位偏置、`23.85 mm` 前棱 vs 矩形中位差且双帧一致率仅 `70.0%`（详见 E4），证明前棱/点云 `tool_x` 锚定完全不稳。S6 对 `grasp6d` 仅允许修正 `tool_y`（锚定 `u_mid = 673.50 px` 差分视差）与 `Z`（含 `FingerGeom` 8 角点下界），以及执行与点云无关的**确定性几何余量垫回** `extra_backoff_m = d_land - d_cand` 到标准 `pre6d` 推入起点。
> 3. **严禁放宽限幅与触碰既有控制红线**：**保持 `visual_servo.cumulative_limit_m: 0.030`（`30 mm`）不动**（不扩至 `36 mm`）；严禁修改 [rebotarm_rs.yaml](file:///mnt/rebot/rebotRS/config/rebotarm_rs.yaml) `MIT.kp / kd`，严禁恢复 `tau_i / fs_assist_nm`；严禁开启 [default.yaml#L472](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L472) `side_observe_azimuth_blend: 0`；严禁放宽 [grasp_flow.py#L1233](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1233) `max_line_dev_m=0.003` 或削弱 [default.yaml#L288-L290](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L288-L290) `side_descend_*`（`50 mm/s, >=1.05 s, settle 0.25 s`）；严禁将 S7 推入退刀压低至 `< 0.048 m`。
> 4. **代码定位与 Git 隔离纪律**：所有修改均以**函数名 + 代码锚点**定位（行号仅作当前 `64972e2` 参考）；[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 与 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 已登记于 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) `ALLOWED_LOCAL_MODS`，严禁删除上游快照文件或裸跑 `git add .`（隔离 `mobileclip2_b.ts`、`Log/`、`docs/*.pdf`、`docs/figures/` 及 `paper_3d_viewer` 三件套）。

---

## 一、五步目标流程、实测证据与门禁纪律（正面回应 Report A / Report B）

### 1.1 目标五步闭环时序与几何链路

```text
[Step 1: J1 转向对准]   按 G 后 J2..J6 锁死在 Ready 高空，仅单轴转 J1 = j1_needed_rad(x, y) 正对目标
                        (|ΔJ1| < 8° 直接 0s 免转；>= 8° 单轴 min-jerk + 滑窗停稳 -> 立即刷新 ready_cfg -> 排空 2 帧重拍)
         │
         ▼
[Step 2: 选定方向启动]  在 18.4° 准俯视视角采正对新帧，以实测 q_aim 作唯一种子跑全池选型，弹原地人工确认
                        （按 n 放弃或无解 = 全程 0 下探，在已刷新的 ready_cfg 原地重挂 Free-J1）
         │
         ▼  (跳过 35° 半空 observe 驿站与 J1 折返！6 轴 min-jerk 关节 PTP 一步到位 + 张开 90mm 全开爪)
[Step 3: 一步到安全位]  直落至安全预抓位 pre6d_land（保证指尖距进刀前立面水平净空 front_gap_m >= 20mm，
                        d_land ∈ [max(d_cand, 58mm), 76mm]，防远距深度残差在下落途中擦碰前棱）
         │
         ▼  (腕部相机处于斜后上方黄金视距，远离 <11cm 盲区)
[Step 4: 近距离微调S6]  原地静拍校准：左右对中(tool_y) + 桌面护指/咬合高程(Z) + 确定性垫回几何余量 extra_backoff_m
                        至 <=62mm 标准 pre6d（终点 tool_x 严锁 0；若双通道 TARGET_LOST 则平顺回 Ready）
         │
         ▼
[Step 5: 抓取与退场]    沿用已验证 S7 关节 PTP 直线柔刹推入（max_line_dev_m <= 3.0mm）
                        ──▶ 闭爪判稳 ──▶ 垂直抬升 ──▶ 两段式回 Ready ──▶ 重挂 Free-J1
```

### 1.2 实测依据与 Phase 3B 审计正面回应

| 编号 | 实测现象与核对结论 | 真实可复现数据依据（`141039` 轨迹 + `20:38` 批次 10 会话 Report A/B + `test_phase3`） | 对应任务 |
|---|---|---|---|
| **E1** | 现行 `reobserve` + `to_pregrasp_ptp` 两段启停耗时高且存在 J1 往返折返 | [20261123-141039_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261123-141039_exit.npz) 15 把实测重算：**`reobserve` 中位 `3.63 s`**、**`to_pregrasp_ptp` 中位 `1.68 s`**，两段合计占掉主要空程；且 15 把中多段出现 `reobserve` 净转角与随后 `obs→pre` PTP 净转角大面积反号折返（如 `#7` `reobserve` J1 `-45.6°`，`obs→pre` 又倒回 `+28.3°`）。*(注：人工确认等待混在段间，不以总时间占比作为硬验收指标。)* | **T2 + T3** |
| **E2** | **正面回应 Report B `HOLD`**：不转腰直飞已被实证否决；`J1-Aim` 作为新机制须先过 Report C 门禁才可转正 | 运行 [phase4_direct_gate_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py) 于 `20:38~20:41` 新批次 `n = 10`（[20261123-203801..204140](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261123-203801_orange_rectangular_block/info.json)），**Report B** 明判 **`DIRECT_GATE: HOLD — keep reobserve`**：Ready 单帧 `\|dy_tool_y\|` `P50 = 22.32 mm`、`P90 = 39.86 mm`、**`P95 = 42.69 mm`**、`max = 45.51 mm`（门禁 `< 10.0 mm`）；`\|dx_tool_x\|` `P50 = 13.13 mm`、`P95 = 27.78 mm`、`max = 29.38 mm`；`front_gap_m` 最差 **`-11.15 mm`**；`open_axis` 一致率 `9/10 (90.0%)`。该 10 把中 9 把处于 `\|ΔJ1\| = 20.0°~58.7°` 大偏角采样；仅 1 把正对样本 [203801](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261123-203801_orange_rectangular_block/info.json)（`\|ΔJ1\| = 5.0°`）实测 `dy = -0.70 mm, dx = -0.06 mm`（`n = 1`，不能替代统计，且在 `140444..141014` 上对 `reobserve` *之后* 的 S6 `iter_0` 初偏与 `\|ΔJ1\|` 相关性仅 `R=0.37, 0.20 mm/deg`）。因此：① 永久否决不转腰的纯 `ready` 直飞；② `j1_aim_direct` 默认关闭（保持 `side_mode: "reobserve"`），先由 **T0/T5** 落盘 Report C 审计与离线验证，再于真机灰度验证达 `n >= 10` 且 `\|dy_tool_y\| P95 < 10.0 mm` 后方允许转默认。**防呆符号**：RS 底座 J1 轴朝 `-Z`，必须点名复用 [base_frame_grasp.py#L489](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L489) `j1_needed_rad`（`-atan2(y, x)`） | **T0 + T1 + T2 + T5** |
| **E3** | 一步落点需兼顾长条块前脸净空与 S7 推入 `<= 3.0 mm` 直线度，回放证明须落盘可复现 | [test_phase3_ptp_and_pregrasp.py](file:///mnt/rebot/rebotRS/tests/test_phase3_ptp_and_pregrasp.py) 实测回放确认：`short` 轴端抓在 `62 mm` 退刀下真实前脸净空 `front_gap_m` 仅 `+1.80 ~ +1.82 mm`（`124333/124353`）甚至 `-2.56 mm`（`124542`），若直接一步从高空落 `62 mm` 对残差零缓冲；反之直接把 S7 推入起点拉长至 `68~76 mm` 会增加关节弧线偏离 `max_line_dev_m = 0.003` 的风险。故 Step 3 先落 `d_land`（`front_clear >= 20 mm`，上限 `76 mm`），Step 4 S6 对正步顺带垫回 `extra_backoff_m = d_land - d_cand` 至标准 `pre6d`（`<= 62 mm`）。所有 `q_aim → pre6d_land → pre6d → grasp6d` 的 Pinocchio IK、`_home_leg_clearance` 与 `<= 3.0 mm` 直线度回放校验，**由 T5 写入 [phase4_direct_gate_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py) `audit_kinematics_replay()` 落盘可复现执行** | **T3 + T4 + T5** |
| **E4** | **正面引用 Report A 新格式 24 帧实测**：S6 掠射点云 `tool_x` 漂移大且双帧不一致，严禁用于修 `grasp6d` | [phase4_direct_gate_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py) **Report A** 对 `20:38~20:41` 批次 **24 帧新格式数据**（`xyz_base_m + T_cam2base`，`10` 组双帧对）实测：`dx_tool_x`（`(xyz_base - top_ref) · tool_x_xy_hat`）`P50 = 10.42 mm`、`P90 = 15.86 mm`、`P95 = 16.77 mm`、`max = 18.68 mm`；`front-edge vs rect`（点云前棱 vs 矩形中心沿 `tool_x`）`P50 = 23.85 mm`、`P90 = 31.44 mm`、`P95 = 31.91 mm`、`max = 32.13 mm`；`S3-baseline bias` `P50 = 11.50 mm`、`P95 = 22.76 mm`、`max = 23.92 mm`；`double-frame dx`（同号且 `\|dx_0 - dx_1\| < 3 mm`）命中率仅 **`7/10 = 70.0%`**。证明 S6 点云前棱/重心在 `tool_x` 上既不稳定又与基准差超 `10~24 mm`，故 T4 必须**严锁 `grasp6d` `tool_x = 0`**，且 `advance_tool_x_m` 为纯几何标量 `d_land - d_cand`，零读取、零依赖 S6 `dx_tool_x` | **T4** |

---

## 二、分项实施规范（`T0 + T1..T5`）

### T0（前置必做，`~45 行`）：在 `phase4_direct_gate_audit.py` 建立 Report C 准入门禁与可复现运动学回放 `audit_kinematics_replay()`
- **修改文件**：[phase4_direct_gate_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py)（函数锚点 `report_b` / `main` 后）
- **精确实现规范**：
  1. 新增 **`report_c_j1_aim(log_root, sessions)`**：
     - 对存量含 `ready_observation` 的会话（如 `20:38~20:41` 批次）与未来实际运行 `side_mode="j1_aim_direct"` 的会话分别汇总：统计 `j1_aim.moved` 比例、`j1_aim_dq_deg` 分布、S6 `iter_0` 横向初偏 `|dy_raw_m|`（来自 `plane2d_diag.dy_raw_m`）`P50 / P90 / P95 / max`、`land_adv_done` 命中率与 `servo_target_lost` 回退计数；
     - 显式调用 `direct_gate_verdict(...)` 输出 **`J1_AIM_GATE: PASS`**（仅当真实 `j1_aim_direct` 执行样本 `n >= 10` 且 S6 实测 `|dy_tool_y| P95 < 10.0 mm`）或 **`J1_AIM_GATE: HOLD — keep side_mode=reobserve default`**。
  2. 新增 **`audit_kinematics_replay(sessions, *, direct_front_clear_m=0.020, direct_land_max_m=0.076)`**：
     - 从历史已记录 `final_grasp6d` + `object_top_xyz_m` 的 `--side` 会话读取真实几何，在真实 RS URDF Pinocchio 模型与 `ArmPlanner`（复用 `make_controller_ik_check`、`_exit_clearance_planner`、`_home_leg_clearance`、`j1_needed_rad`）上逐会话模拟 `q_aim`（Ready 构型单转 `J1` 对准目标）`-> pre6d_land -> pre6d -> grasp6d`；
     - 打印可复现汇总：`q_aim->pre6d_land` 单种子 IK 通过率、`_home_leg_clearance` 通过率、最低 `front_gap_m`、以及经 `advance_tool_x_m` 垫回标准 `pre6d` 后 S7 五次关节 PTP 推入段的 `max_line_dev_m` 分布与 `<= 3.0 mm` 通过率（无 URDF 或无 `Log/stop` 时返回 `"skipped"` 而不报错）。

---

### T1（`~30 行`）：配置契约 `reobserve.side_mode`（默认保持 `"reobserve"`）与 `--side-mode` 灰度开关
- **修改文件**：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)（锚点：`grasp_pipeline.grasp.reobserve` 节 `max_reassoc_px` 下方）
  - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)（锚点：`parse_j1lead_config` 旁，并在 [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 顶层 import 导出）
  - [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)（锚点：`parse_args` 与启动校验段 `get_max_joint_jerk(cfg)` 后）
- **精确实现规范**：
  1. 在 `grasp_pipeline.grasp.reobserve` 下新增字段（**必须以 `"reobserve"` 为 shipped 默认值**，保留 `side_preplan_enabled: true` 与 `side_observe_azimuth_blend: 0` 原样不动）：
     ```yaml
     # 2026-11-23 Phase-4 (20261123-05 Rev.1): --side 观测-到位模式
     #   "reobserve"     = 默认安全稳态（Ready预审 -> 确认 -> 35°斜视observe -> PTP去pregrasp）
     #   "j1_aim_direct" = 五步直飞灰度（Ready单转J1对准重拍 -> 选型确认 -> 一步PTP到安全预抓位 -> S6校准 -> S7直推）
     #   Report C 未达 n>=10 且 |dy_tool_y| P95<10.0mm 前保持 "reobserve" 默认，由 --side-mode j1_aim_direct 灰度触发
     side_mode: "reobserve"
     j1_aim_min_delta_deg: 8.0      # |q1_aim - q1_now| < 8° 免转直用当前帧（高空零冗余动作）
     j1_aim_settle_s: 0.12          # J1 转到位后滑窗停稳下限 s（复用 _wait_arm_still 80ms <=0.12deg）
     direct_front_clear_m: 0.020    # Step 3 一步落点指尖距进刀前表面最小水平净空 20mm
     direct_land_max_m: 0.076       # Step 3 安全预抓位 TCP 退刀硬上限 76mm
     ```
  2. 在 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py) 新增 `parse_side_reobserve_cfg(reobs: Optional[dict[str, Any]], cli_override: Optional[str] = None) -> dict[str, Any]`：
     - `reobs` 缺失或未设 `"side_mode"` 时默认 `"reobserve"`（保证全部存量单测逐位不变）；`cli_override` 非空时覆盖 yaml；
     - 非法 `side_mode`（非 `"reobserve" / "j1_aim_direct"`）、`bool` 或越界数值（`j1_aim_min_delta_deg < 0`、`j1_aim_settle_s < 0`、`direct_front_clear_m <= 0`、`direct_land_max_m < 0.058`）在电机上电前抛 `ValueError`。
  3. 在 `parse_args()` 新增 `--side-mode`（`choices=("reobserve", "j1_aim_direct")`, `default=None`），于上电前调用 `parse_side_reobserve_cfg` 校验。

---

### T2（`~80 行`）：Step 1 高空 `J1-Aim` 单轴转向（先刷新 `ready_cfg` 再重拍）+ Step 2 实测 `q_aim` 全池选型
- **修改文件**：
  - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)（在 `_j1_lead` 旁新增 `_j1_aim_at_ready`，并在 [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 导出）
  - [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)（锚点：`side_preplan = bool(...)` 及 `if side_preplan:` 状态机块）
- **精确实现规范**：
  1. **高空单轴对准函数 `_j1_aim_at_ready`**（置于 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py) `_j1_lead` 旁，100% 复用既有轨迹核与安全链）：
     ```python
     def _j1_aim_at_ready(
         controller: Any,
         grasp_driver: Any,
         q1_goal_rad: float,
         cfg_j1lead: Optional[dict[str, Any]],
         *,
         min_delta_deg: float = 8.0,
         settle_s: float = 0.12,
         max_joint_jerk: Optional[Any] = None,
     ) -> dict[str, Any]:
     ```
     - 读当前指令起点 `qa`；算 `dq = float(q1_goal_rad) - float(qa[0])`；
     - `abs(dq) < math.radians(min_delta_deg)`：零运动直接返回 `{"moved": False, "dq_deg": math.degrees(dq), "q1_goal_deg": math.degrees(q1_goal_rad), "reason": "within_deadband"}`；
     - `abs(dq) >= math.radians(min_delta_deg)`：构造 **`qb = qa.copy(); qb[0] = float(q1_goal_rad)`（锁死 `J2..J6 = qa[1:]` 不动）**，复用 `v_peak = float((cfg_j1lead or {}).get("j1_vel_rad_s") or 0.65)`、`_minjerk_traj`、`_apply_jerk_floor(..., max_joint_jerk, "j1-aim")`、`verify_traj`、`_home_leg_clearance(planner, qa, qb)`、`_make_watchdog`；打标 `_trace_mark(grasp_driver, "j1_aim")` 后执行 `_run_path(..., "[j1-aim]")`，完成后调用 `_wait_arm_still(grasp_driver, settle_s, max_wait_s=0.60)` 并立即更新急停静止基准 `es.mark_rest(controller._q_target)`。返回 `{"moved": True, "dq_deg": ..., "duration_s": T, "q1_after_deg": ...}`。`EStopAbort` 原样上抛。
  2. **在 [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 接入 Step 1 + Step 2 严格安全顺序**（仅当 `side_preplan and side_reobs_cfg["side_mode"] == "j1_aim_direct"` 进入，`"reobserve"` 保持原四步代码逐字不动）：
     - **Step 1-a（计算转向角并单轴转动）**：基于首帧粗中心 `obj_est0` 调用 **`j1_needed_rad((float(obj_est0[0]), float(obj_est0[1])))`**（[base_frame_grasp.py#L489](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L489) `-atan2(y, x)`），钳位至 `[j1_lo + j1_margin_rad, j1_hi - j1_margin_rad]` 后调用 `_j1_aim_at_ready(...)`；
     - **Step 1-b（硬性顺序锁：先刷新 `ready_cfg` 并打印新 `J1`，再重拍）**：只要 `aim_rec["moved"]` 为 `True`（哪怕随后的相机重拍或选型失败，臂也已经站在新 `J1` 上！）：
       1. **必须第一时间调用** `_update_ready_cfg_for_j1(float(controller._q_target[0]), q_ready_orig if q_ready_orig is not None else controller._q_target, grasp_driver._model, controller._n, ready_cfg, log=print)`（[safe_exit.py#L378](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L378)）更新 `ready_override_data`，打印 `[Side][J1-Aim] 已在 J1={new_j1_deg:+.1f}° 刷新 ready 基准`；
       2. 排空 2 帧相机驱动缓存（`for _ in range(2): cam.get_frame()`），再采正视新帧 `c_aim, d_aim = cam.get_frame()`，重跑 `model.predict` + `estimate_grasps` + `_cam_to_base` + `select_grasp_within_reach`；
       3. 若取帧或重检测失败：打印 **`[Side][WARN] J1-Aim 重拍未检出目标，在已刷新的新 ready 位 (J1={new_j1_deg:+.1f}°) 原地重挂 Free-J1`**，立即调用 `_remount_free_j1()` + `continue`（严禁在旧 J1 构型上挂锁，也绝不盲飞旧歪帧！）；
       4. 若重检测成功：置 `ready_overwritten = True`（复用 Phase 3B T3 `_attach_ready_observation` 自动保留转腰前原帧），刷新 `best, snap_color, snap_depth, snap_grasps, T_cam2base, best_reach_m` 与 `plane_correction`（若开启），渲染 `"J1-AIM"` 画面；
     - **Step 2（基于当前实测 `q_aim` 全池选型 + 原地确认）**：
       - 调用 `ik_check, q_seed = _ik_chain_for_plan(controller, ready_cfg, min_joint_margin_rad=_ik_margin)`（此时 `q_seed == q_aim`，与 Step 3 真实起点 100% 同源），调用 `_run_attitude_select(...)`；
       - 无解或人工确认返回 `"abort"`：写 `rejected/abort` 记录后直接原地调用 `_remount_free_j1()` + `continue`（因当前 `ready_cfg` 已在 Step 1-b 刷新到新 `J1`，`0` 下探、`0` 回摆直接原地重挂 Free-J1）；人工确认放行则置 `_side_skip_confirm = True`。

---

### T3（`~55 行`）：Step 3 安全预抓落点 `d_land` 计算 + `90 mm` 全开爪一步关节 PTP 到位
- **修改文件**：
  - [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py)（锚点：`compute_adaptive_pregrasp_offset_m` 下方新增 `compute_direct_landing_backoff_m`）
  - [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)（锚点：`_planned_jaw_open_m` 计算处与 `_execute_grasp(...)` 调用处）
  - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)（锚点：`_execute_grasp` 签名与 `Move to pregrasp` 段）
- **精确实现规范**：
  1. **`compute_direct_landing_backoff_m`**（[attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py)）：
     - 复用既有 `compute_adaptive_pregrasp_offset_m`（传入 `default_offset_m = direct_land_max_m (0.076)`、`front_clear_m = direct_front_clear_m (0.020)`、`offset_min_m = max(d_cand, 0.058)`、`high_block_min_m = max(d_cand, 0.062)`，尺寸优先取 `top_rect_m`）算得理想安全退刀 `d_want`；
     - 用当前 `ik_check`（及可用的 `_home_leg_clearance(planner, q_seed, q_land)`）依序探测 `[d_want, 0.5 * (d_want + d_cand), d_cand]`，返回首个可达的 `(d_land, extra_backoff_m = max(0.0, d_land - d_cand))`（绝不因加净空而误杀边缘可达块）。
  2. **`90 mm` 全开爪**：`j1_aim_direct` 非 top 姿态下强制 `_planned_jaw_open_m = float(FULL_OPEN_M)`（`0.090 m`），最大化夹爪单侧容差并激活 `u_mid = 673.50 px` 中线锚点。
  3. **`_execute_grasp` 一步落至 `pre6d_land`**：新增可选参数 `pregrasp_land_extra_m: float = 0.0`（缺省 `0.0` 逐位不变）。当 `> 1e-6` 时沿 `-R_g[:, 0]` 后退 `pregrasp_land_extra_m` 构造 `pre6d_land`，`Move to pregrasp` 直接单段 6 轴关节空间 `_pregrasp_ptp(..., label="ready→pregrasp")` 一步落到位。

---

### T4（`~65 行`）：Step 4 近距 S6 确定性几何垫回与双通道 `TARGET_LOST` 安全回位（严锁 `tool_x = 0` 与 `cumulative_limit_m: 0.030`）
- **修改文件**：
  - [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py)（锚点：`ServoConfig`、`parse_servo_config`、`ServoResult`、`run_visual_servo`）
  - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)（锚点：`_execute_grasp` 中 `pregrasp_adjust_hook` 调用及 `except ServoAbort` 块）
  - [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)（锚点：`eff_vs_cfg` 构造与 `pregrasp_adjust_hook` 闭环）
- **精确实现规范**：
  1. **确定性几何余量垫入 `advance_tool_x_m`**（纯几何标量 `d_land - d_cand`，与 S6 点云 `dx_tool_x` 彻底绝缘；**`cumulative_limit_m: 0.030` 保持不变**）：
     - `run_visual_servo` 新增可选参数 `advance_tool_x_m: float = 0.0`，`ServoResult` 新增 `land_adv_done: bool = False`（同步记入 `summary_dict`）；
     - 在 `plane2d and cfg.oneshot_align_move and not dry_run` 内记 `adv_vec = float(advance_tool_x_m) * R_g[:3, 0]`：
       - **未折半（`|dy_raw| <= oneshot_limit_m`）**：`step_1` 的 `ctx.move` 直接合入 `+adv_vec` 一步到位至对齐后的标准 `pre6d + step_1`（若横向/高度已在死区但 `advance_tool_x_m > 1e-4`，执行一次纯 `adv_vec` 垫进后置 `land_adv_done = True` 收敛返回）；
       - **折半对正（`|dy_raw| > oneshot_limit_m`）**：**先居中、后垫近**——`iter_0` 仅走纯横向半步 + `Z`（保持 `d_land` 远净空防偏身蹭棱），`iter_1` 确认帧对准中心后在 `step_2` 的 `ctx.move` 合入 `+adv_vec` 并置 `land_adv_done = True`（或残余进死区时补走纯 `adv_vec`）；
       - **铁律**：上述过程中，`cum` 仅累加横向 `tool_y` 与垂直 `Z` 修正，**`res.offset` 在 `tool_x` 上的投影严格恒等于 `0.0`**（`grasp6d` 绝不被点云前棱拖偏）；当 `land_adv_done == True` 时，`grasp_flow.py` 传入 `_attempt_close` 的 `pre6d` 还原为对齐后的标准 `pre6d + cum`（行程 `<= 62 mm` 走通 S7 关节 PTP）。
  2. **双通道 `TARGET_LOST` 平顺回 `Ready` + 修复 `ServoAbort` 低位漏锁**：
     - `ServoConfig` 新增 `oneshot_retreat_on_target_lost: bool = False`（`parse_servo_config` 严格校验 `bool`，缺省 `False`）；`main.py` 仅在 `j1_aim_direct` 非 top 时置 `oneshot_retreat_on_target_lost=True`（注意：`cumulative_limit_m` 保持 `0.030` 不放宽）；
     - 当 `oneshot_retreat_on_target_lost` 为 `True` 且双通道（RGB + 3D 凸起兜底）均未检出目标返回 `Termination.TARGET_LOST` 时，`_execute_grasp` 跳过 `_attempt_close`（**绝不盲推、绝不闭爪**），调用 `_trace_mark(grasp_driver, "return_ready")` + `_move_ready_g(controller, grasp_driver, ready_cfg, j1lead, max_joint_jerk=max_joint_jerk)` + `grasp_driver.rest_gripper()`，写 `rep["status"] = "servo_target_lost"` 后返回 `False`；
     - 在 `_execute_grasp` `except ServoAbort as exc:` 块内补写 `if held_out is not None: held_out.append(True)`，修补硬件失活原地保持后误挂 `Free-J1` 隐患。

---

### T5（`~110 行`）：新增 `test_phase4_j1_aim_direct.py` 与扩展 `test_side_flag.py`
- 扩展 [test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py)：既有 `_run_preplan_main`（缺省 `"reobserve"`）全部用例 `0` 修改通过，新增 `J1AimDirectStateMachineTests`；
- 新增 [test_phase4_j1_aim_direct.py](file:///mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py)：覆盖下列全量物理、安全性与回放契约。

---

## 三、验收门禁（SWE 交付前从仓库根目录必跑全绿）

### 3.1 必跑校验、单测与可复现审计命令块

```bash
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests.test_phase4_j1_aim_direct \
  tests.test_side_flag \
  tests.offline_check_side_ptp \
  tests.test_oneshot_servo \
  tests.test_phase3_ptp_and_pregrasp \
  tests.test_attitude_select \
  tests.test_poses_for_rotation \
  tests.test_grasp_main_stop \
  tests.test_j1_lead \
  tests.test_gripper_safety \
  tests.test_base_frame_grasp
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py
```

### 3.2 逐条必测断言点

1. **基线与零破契约**：shipped [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 的 `reobserve.side_mode == "reobserve"`、`visual_servo.cumulative_limit_m == 0.030`；上述 11 模块 `unittest` 全部 **0 failure, 0 error**，总用例数严格 **`> 284`**（高于 `64972e2` 的 10 模块基线 `284 tests`）。
2. **`J1` 负 Z 轴转向、死区与“先刷新 `ready_cfg` 再重拍”防异位锁**：
   - `(x=+0.40, y=-0.25)` 时 `q1_aim == +32.01°`（严禁 `-32.01°`）；`|ΔJ1| = 5.5° < 8.0°` 时零运动不重拍；
   - `|ΔJ1| = 35.0° >= 8.0°` 时 `J2..J6` 恒定；Mock `cam.get_frame` 在重拍帧抛出空帧或空检测时，验证 `_update_ready_cfg_for_j1` 已在重拍**之前**被调用（`ready_cfg["j1_rad"]` 已为新角度），且 `_mount_free_j1` 挂载于新 `ready_cfg` 上（`0` 下探运动）。
3. **五步顺序与 `q_seed=q_aim` 同源性**：`--side-mode j1_aim_direct` 下，调用顺序严格为 `j1_aim -> resnap -> select(q_seed=q_aim) -> confirm -> execute_grasp`（`_reobserve` 调用次数 `0`）；无解或人工 `n` 放弃时 `0` 下探运动并原地重挂 `Free-J1`。
4. **S6 垫入时序与终点 `tool_x = 0` 铁律**：
   - `|dy_raw| = 10 mm <= 18 mm` + `advance_tool_x_m = 14 mm`：`step_1` 一步同时移 `10 mm` 横向 + `14 mm` 前向，`res.land_adv_done == True`，`res.offset` 在 `tool_x` 上严格为 **`0.0 mm`**；
   - `|dy_raw| = 24 mm > 18 mm`：`step_1` 仅移 `12 mm` 横向（`tool_x` 位移为 `0`），`step_2` 再合入剩余横向 + `14 mm` 前向垫入。
5. **双通道 `TARGET_LOST` 平顺回 `Ready` & `ServoAbort` 低位锁**：
   - `oneshot_retreat_on_target_lost=True` 且双通道丢目标时，`_attempt_close` 调用 `0` 次、`_move_ready_g` 调用 `1` 次、`exec_report["status"] == "servo_target_lost"`、`held_out == []`；
   - `FEEDBACK_LOST` 触发 `ServoAbort` 时，`_move_ready_g` 不调用且 `held_out == [True]`。
6. **可复现运动学回放与 Report C 输出验证**：`test_phase4_j1_aim_direct.py` 调通 `phase4_direct_gate_audit.audit_kinematics_replay()` 与 `report_c_j1_aim()`，交付说明须贴出 `phase4_direct_gate_audit.py` 在真实 `Log/stop/` 上的 Report A / B / C 与 `audit_kinematics_replay()` 完整实跑摘要。

> [!WARNING]
> **SWE 交付清单要求（按 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1）**
> 交付说明必须逐项列出复用的文件、函数/常量与代码锚点（`j1_needed_rad`、`_update_ready_cfg_for_j1`、`compute_adaptive_pregrasp_offset_m`、`_pregrasp_ptp`、`_wait_arm_still`、`jaw_midline_px_at_depth`、`_move_ready_g`），贴出 `verify_sources.py`、`11` 个单测模块及 `phase4_direct_gate_audit.py` 完整实跑输出，并确认 `git status` 未误入任何隔离文件。
