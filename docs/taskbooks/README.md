# SWE 任务书与跨对话交接综合管理台账

## 一、归档约定（供所有后续会话自动遵守）

- 凡定稿发给 SWE 的**任务书**或**跨对话交接书**，除在聊天右侧 Artifact 展示外，统一按 `YYYYMMDD-NN_<topic>.md` 存入 `docs/taskbooks/`，并在下方台账表追加一行记录（注明状态、被演进关系及真机批次战报）。

---

## 二、任务书与交接档案全量台账

| 编号 | 日期 | 档案路径 | 核心目标与改动摘要 | 状态与演进说明 | 对应真机验证结果 |
|---|---|---|---|---|---|
| `HIST-01` | `2026-11-10` | [GRASP_FAR_ACCURACY_SWE.md](file:///mnt/rebot/rebotRS/docs/GRASP_FAR_ACCURACY_SWE.md) | 远距抓取基座系重构（`top_surface` 顶面点云 + `steepest` 最小倾角 + `reobserve` 二次观测 + 早期伺服） | `🟢 基线在役` | 远距竖抓基线建立 |
| `HIST-02` | `2026-11-18` | [GRASP_MULTI_ATTITUDE_SWE.md](file:///mnt/rebot/rebotRS/docs/GRASP_MULTI_ATTITUDE_SWE.md) | 多姿态候选池打分架构（`attitude_select`、`side_gates`、`--side` 安全确认与抓后直抬） | `🟢 基线在役` | 多姿态与 `--side` 框架建立 |
| `AUDIT-01` | `2026-11-22` | [OPUS对话记录核对与代码状态台账-20261122.md](file:///mnt/rebot/rebotRS/docs/OPUS对话记录核对与代码状态台账-20261122.md) | 核对 11-20/21 八份历史提案，拦截误删 `graspnet_camera_demo.py` 及《伺服三板斧》3 处伪代码陷阱 | `🟢 防呆基线` | `verify_sources.py` 退出码 `0` |
| `20261122-01` | `2026-11-22 10:02` | [20261122-01_swe_task_side_v2.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261122-01_swe_task_side_v2.md) | `--side` 底壳防擦桌抬角 `55~65°`、指腹前推 `+12mm`、距离自适应 `observe` 倾角、跳过 PTP 前冗余 `j1_lead`、推入段关节 PTP + Free-J1 急停基准同步 | `🔵 主干在役（部分参数被 03 单演进）`：`min_base_z_m`、`pregrasp_offset_m`、`descend` 速度已在 `03` 单升级 | 消灭 `75°` 掌壳擦桌、近距观察拧麻花与 PTP 前顿挫 |
| `20261122-02` | `2026-11-22 10:58` | [20261122-02_swe_task_s6_oneshot.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261122-02_swe_task_s6_oneshot.md) | `_pregrasp_ptp` 局部 `model.createData()` 隔离 500Hz 竞争；S6 `oneshot` 一帧静拍直修终点（补 `0.15s` 内部停稳、解耦竖直 `wrap_check`、锁 `top_surface` 源、IK 折半回退） | `🔵 主干在役（非 top 升级为 03 单截面 2D）` | `17:05~17:08` 实测 `8/10 holding`，暴露 `16.5cm` 立面拉空 `170645` 与 `0.75s` 过冲 `+7.8mm` |
| `20261122-03` | `2026-11-22 18:26` | [20261122-03_swe_task_side_v3_2d_s6.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261122-03_swe_task_side_v3_2d_s6.md) | `--side` S6 截面 2D 自适应（锁死 `tool_x=0` 防拉空，动态修左右 `tool_y` + 上下 `Z` + `measure_local_table_z` 实时桌面护指/护掌壳）；恢复 `min_base_z_m=0.015`；`pregrasp_offset_m=0.062`；PTP 专属柔刹 `50mm/s, >=1.05s, settle 0.25s`；修复 `_monitor_tick` 丢反馈伪造 `0.0` | `🟢 最新现行态` | **`19:44~19:48` 真机实测：执行 10 把 `10/10 = 100% holding`（`0` 空抓），`r=0.360~0.631m` 全通，PTP 闭爪误差收至 `±1.4mm`** |
| `20261122-04` | `2026-11-22 19:52` | [20261122-04_handover_20261122.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261122-04_handover_20261122.md) | 2026-11-22 晚间跨会话交接书：汇总代码现况、安全红线（禁开 `side_observe_azimuth_blend`）、`19:44~19:48` 战报及下一轮 4 项精细核查清单 | `🔵 历史交接基线（已被 20261123-04 演进）` | 供历史回溯参考 |
| `20261122-05` | `2026-11-22 21:05` | [20261122-05_swe_task_side_s6_align_estop.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261122-05_swe_task_side_s6_align_estop.md) | `--side` S6 显式关节 PTP 居中对正（复用标定字段 `finger_gap_px` 消基座静差 + 单步 `<=18mm` 折半重拍确认 + 预览窗投屏）+ `param_sweep` 主池锁 `heading=0°`（`short` 无解时 `±15°` 兜底）+ `evdev` 急停权限自检/门禁（严守不动 `_STATE_CLOSING` 与 `_ui_pump_hook`） | `🟢 已落地并真机验证`（`input` 组权限已打通） | **`22:04~22:06` 真机 7 把 `7/7 = 100% holding`**；暴露 S6 `z_top` 漏键双走与 `0.45s` 微调摆头（转入 `06` 单修复） |
| `20261122-06` | `2026-11-22 22:45` | [20261122-06_swe_task_phase1_smooth_servo.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261122-06_swe_task_phase1_smooth_servo.md) | `--side` 近距微调与分段运动抗抖丝滑优化（Phase 1）：修 `measure_object_base` 漏读 `"z_top"` 死循环双走 Bug + 确认帧排空 2 帧旧缓存 + `80ms` 滑窗位置极差停稳门禁 + `5mm` 确认帧死区 + J1 `u≥0.5` 减速过冲单向锁存 + 微调步实测 `P75` 急动度时长下限（不动 `smooth_motion.py`） | `🟢 已落地并真机验证` | **`2026-11-23 11:07~11:10` 真机 7 把 `6/7 holding`**：S6 减速降 `~65%`、TCP 颤振 `1.65→0.25~0.88mm`；暴露常规段 `~220°/s²` 惯性刹停与 `55°` 指尖桌面下界漏项（转入 `20261123-01`） |
| `20261123-01` | `2026-11-23 11:58` | [20261123-01_swe_task_phase2_inertial_brake_smooth.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261123-01_swe_task_phase2_inertial_brake_smooth.md) | `--side` 全链路急动度柔刹、RNEA 惯性制动前馈与 S6 指尖桌面下界修复（Phase 2）：补齐 `_live_floor_z` `55°~65°` 指尖离桌下界 + 全局 `P75` 急动度下限覆盖 PTP/`j1_lead`/两段式回位 + `SetpointStream` $C^0$ 加速度流与 `500Hz` RNEA 惯性前馈 + 急停 `FREEZE` 四次柔刹曲线复用 + `evdev` 会话诊断细化 | `🟢 已落地并真机验证`（已固化进基线 commit `ebf72f7`） | **`2026-11-23 12:35~12:46` 真机 17 把实抓 `16/17`（`94.1%`）`holding`**（确认执行 `side` `14/14`、`oblique` `2/2`，唯一失败 `123941` 为 `top` 族 `wrap_check_fail`）；`return_ready` J1 减速压至 `26~56 °/s²`（降 `>75%`）；暴露 S6 半 RGB 视差与 7 段 `descend` 间隙回退（转入 `20261123-02`） |
| `20261123-02` | `2026-11-23 13:30` | [20261123-02_swe_task_phase3_depth_s6_ptp_adaptive.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261123-02_swe_task_phase3_depth_s6_ptp_adaptive.md) | Phase 3 三步序演进（经 Musewonder 交叉验证与 `124608_exit.npz` 逐段回放定标）：**Step 1** S6 横向切纯 3D 顶面中心投影 + `u_mid` 锚定差分视差修正 + RGB `target_lost` 3D 桌面凸起兜底；**Step 2** 修 `safe_exit` 层级漏键 / `FingerGeom` `h=±15°` 横滚项 / 确认帧终点下界一致性 + 补 `ease_out_alpha` 元数据；**Step 3** 预埋 `[48, 62]mm`（`c_front=10mm`）自适应退刀灰度开关（默认 `null` 关） | `🟢 已落地并真机验证`（已固化进基线 commit `ebf72f7`） | **`2026-11-23 14:04~14:10` 真机 15 会话 `14 holding / 1 empty_grasp`**（失败 `140609` 为 `oblique` `steepest\|t40.0` 空抓；`side` `12/12` 全中）；`141039_exit.npz` 15 段 `descend` `14 PTP / 1 回退`（`side` 12 段 `0` 回退）；8 模块离线 `unittest` `159 tests OK` |
| `20261123-03` | `2026-11-23 20:06` | [20261123-03_swe_task_phase3b_t4_greyscale_diag_audit.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261123-03_swe_task_phase3b_t4_greyscale_diag_audit.md) | Phase 3B（Rev.1 已合入 Musewonder 四项核对修订）：**T0** 显式目录暂存固化 Phase 1~3 基线（含未跟踪核心模块，严禁误入 `mobileclip2_b.ts`/`Log/`/`paper_3d_viewer`）；**T1** 开启 `pregrasp_front_clear_m: 0.010` 灰度并优先取 `top_rect_m`（保持 `L758` 2D 门禁）；**T2/T3** 补齐 `servo_log` 每帧 `xyz_base_m / T_cam2base / plane2d_diag` 与覆盖前 `ready` 原帧及 `_read_arm_joint_positions` 快照；**T4** 固化 `tool_y P95<10mm` 门禁审计脚本并修复 `offline_check_side_ptp` `>=3` 段 trace 过滤 | `🟡 T0 基线 ebf72f7 已落库，T1~T4 工作区已写入待单测收口提交` | 待 `unittest` 全绿提交后灰度验证 `48mm` 自适应退刀 |
| `20261123-04` | `2026-11-23 20:28` | [20261123-04_handover_20261123.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261123-04_handover_20261123.md) | 2026-11-23 晚间跨会话交接书：汇总 Phase 1/2/3/3B 四轮演进、Git 基线 `ebf72f7`、三批真机战报（`14:04~14:10` `14/15 holding` 且 `side` `12/12` 零笛卡尔回退）、核心代码行号索引、防呆红线及下一会话 `48~62mm` 灰度与 Phase 4 门禁清单 | `🟢 当前最新交接基线` | 供下一会话直接读取继承 |

---

## 三、已证伪 / 严禁回滚防呆备忘

1. **严禁开启 `side_observe_azimuth_blend: 0.5`**（必须锁死 `0`）：`11-21` 真机实测 `0.5` 会使 6 轴球腕脱离径向平面并触发 `J5/J6` 大幅耦合甩腕拧麻花；保持 `0` 后 `reobserve` 段 `J5/J6` 峰速降至 `0.03~0.08 rad/s`。
2. **严禁恢复 J1 积分摩擦 `tau_i` 或开环 `fs_assist_nm`**：已在实机与回放双重证伪（Stribeck 负阻尼区自激抖动），J1 粘滑统一在规划层解决。
3. **严禁删除 `scripts/graspnet_camera_demo.py` 等上游锁定快照，严禁在 `_monitor_tick` 回退 `get_positions()` 伪造 `0.0` 或豁免 `tests/test_gripper_safety.py`**。
