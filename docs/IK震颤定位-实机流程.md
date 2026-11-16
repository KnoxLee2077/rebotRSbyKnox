# `main.py --IK` 震颤定位 — 实机流程（先测量后修复）

现象：`main.py`（普通 G 抓取）不抖，`main.py --IK` 抖。根因未定，四嫌疑：

| # | 嫌疑 | 判别信号 |
|---|------|----------|
| ① | 相机 `get_frame`/`imshow` 链持 GIL，饿死 500 Hz 控制线程 | >2.5 ms tick 卡顿与震颤能量重合；`motion_view: static` 后消失 |
| ② | IK 姿态下重力补偿/增益不匹配 | **静止**保持段（demo_hold）也颤；`stall_overlap` 低 |
| ③ | 慢速段 stick-slip（approach 0.03 / lift 0.04 m/s） | 只在那两段颤；`clik_smooth_sigma_s: 0` 无差别 |
| ④ | CAN 反馈请求负载（`get_positions` 忽略 `request_feedback=False`，运动时每拍 12 TX 帧） | 两模式 `cb_ms` 都高或实测 <500 Hz；模式无关 |

已落地（均带离线测试，默认不改变任何电机指令）：
- `deadline_control_loop` tick 间隔分档统计（`gap_lt_2p5ms`/`gap_2p5_6ms`/`gap_gt_6ms`/`cb_ms*`），补上原来 >6 ms 才计的盲区 → `gd._smooth_stats`
- `utils/motion_trace.py`：每拍环形缓冲记录 t/gen/cb_ms/q_cmd/qd_cmd/q_meas/v_meas/τ_meas/夹爪，反馈缺失记 NaN（§4），`enabled=false` 时零路径差异（离线逐字节验证过）
- IK 段标记（`_run_sequence`/retreat/demo_hold/settle）+ 普通模式 `sdk_move`/`idle` 标记 + `_show` 耗时按段统计 → `info.json` 的 `cam_timing`/`tick_gaps`
- `ik_candidates.motion_view: live|throttled|static` 候选修复开关（默认 `live` = 现状）

## 步骤

1. **只接相机（机械臂可不上电）**：`python scripts/cam_gil_probe.py --seconds 20`
   `get_frame`/`ui` 负载下 `2.5-6`/`gt6` 档显著增多 → 嫌疑①机制成立；`--cb-ms 0.6` 更接近真回调余量。
2. **支撑到位后开 trace**（`config/default.yaml` → `robot.motion_trace.enabled: true`），同一块积木：
   `main.py`（普通 G，落 `Log/trace/<stamp>_normal.npz`）→ `main.py --IK`（落 `out_dir/motion_trace.npz`）。
3. 再两次 `--IK`：`ik_candidates.motion_view: static` 一次；`clik_smooth_sigma_s: 0` 一次。
4. `python scripts/motion_trace_report.py <normal.npz> --compare <ik.npz>` 出按段判决表。

## 判决 → 后续

| 报告结果 | 根因 | 方向 |
|---|---|---|
| joint 段 err-band 震颤且 `stall_overlap` 高，`static` 后消失 | ① | `motion_view` 默认 `static`/`throttled`，或相机独立进程 |
| demo_hold（静止）也颤 | ② | 另立项：按姿态查重力补偿残差、J4–J6 kp=50 增益 |
| 只在慢速 CLIK 段颤，σ=0 无差别 | ③ | 另立项：摩擦前馈或慢速段速度下限 |
| 两模式 `cb_ms` 高 / 不足 500 Hz | ④ | 另立项：`_monitor_tick` 改读缓存（上游 SDK 侧受 verify 锁，单独讨论） |

注意：离线 MIT 回放显示 <~10 ms 的卡顿经绝对时戳重采样后几乎不变成可见运动，≥15–20 ms 才有 err-band 震颤 —— 实机若①成立，卡顿时长应在这个量级；cam_gil_probe 会直接量出每帧持有时长。

## 联动震颤（joint_staging）A/B/C 实机对照

11-12 `Log/ik/20261112-102100` 日志已排除嫌疑①（各段 `gap_2p5_6ms`≤1、`gap_gt_6ms` 仅 lift 1 次）与 CLIK 噪声（演示段是关节空间 min-jerk，偏差 0.02–0.07 mm）。抖动的机械解释：`joint_segment` 让 6 关节共用一个时间尺度，2/3 号候选把最软的 J1（kp=50、竖直轴、无重力预紧、低阻尼）拖进 36–45° 慢转，J5/J6 同时转 70–85°。`joint_staging: j1_first` 把去程拆成 "J1 单独" + "J2–J6" 两段（回程反向），阶段交界速度为零。J1 阶段沿用整段联动的时长，所以 J1 的速度/加速度曲线与不分阶段完全相同 —— 唯一差异是其他关节不再同时动，A/B 才分得清"联动"这个变量（代价是演示更长：去程≈整段 T + 臂段 T）。

跑前先检查腕部相机线：J1 转 45° + 腕部转 70–85° 时 USB 线不能拉紧/蹭结构。

支撑到位、`robot.motion_trace.enabled: true`，同一块积木三次 `--IK`：

| 组 | 配置 | 目的 |
|---|---|---|
| a | `joint_staging: none` | 现状基线 |
| b | `joint_staging: j1_first` | 分阶段修复+检验联动判断 |
| c | `joint_staging: none` 且 `demo_joint_vel/acc` := `exec_joint_vel/acc`（0.6/1.5） | 慢速本身是否加剧 |

每次落 `out_dir/motion_trace.npz`；`motion_trace_report.py a.npz --compare b.npz`（及 c）输出按段、按关节的 TCP 抖动归因（`tcp_mm` 列 + J1–J6 分摊列）。

| 结果 | 结论 | 下一步 |
|---|---|---|
| b 比 a 明显小，主要差在 2/3 号 | J1+腕部同时大幅转动是根因 | `joint_staging` 默认改 `j1_first` |
| b 的 j1 单独阶段 J1 归因仍大 | J1 本身太软 | 另立项：J1 增益（backup tag `route_latch.POSE_GAINS` 实测值，逐关节、有支撑） |
| 归因集中在 J4–J6 | 腕部 | 另立项：腕部线缆/增益 |
| c 比 a 小 | 慢速加剧 | 演示速度对齐执行速度 |
| 到位后静止仍抖 | 保持/重力补偿 | 另立项：查该姿态重力补偿残差 |

## J1 摩擦前馈

`Log/ik/20261112-123635` 上 `j1_first` 的 `*/j1` 段：J1 跟踪误差约 1°，2–20 Hz 分量 2.7–3.3 mrad，末端晃动约 0.8–1.0 mm，约 91% 来自 J1。J2–J6 段末端只有 0.2–0.5 mm。静止保持的末端晃动是 0.03–0.05 mm。相机卡顿、CLIK 噪声和多关节联动都对不上这个现象。

机理是粘滑。J1 的 MIT 增益是 kp=50、kd=3。位置误差积到约 1°（大约 0.9 N·m）才克服静摩擦，然后滑出、冲过头，整条臂以 2–3 Hz 晃一下，再被卡住。

补偿只加在 J1 的 MIT 力矩上，默认关闭。关闭时每一拍仍是 `RebotArmEndPose._loop_cb` 的帧。数值来自 `scripts/j1_friction_identify.py`，写在该次 `motion_trace.npz` 旁边的 `j1_friction.json`。不要手编。`enabled: true` 但 `j1` 里还有 null，启动直接报错。

实机（支撑在位，手放在急停上）：

1. 把辨识结果填进 `friction_ff.j1`，注释里写明来源 npz。
2. 保持 `motion_trace.enabled: true` 和 `joint_staging: "j1_first"`，这样 J1 单独转，方便看。
3. 第一次：`friction_ff.enabled: true`，`scale: 0.5`，同一块积木、同一位置，`python scripts/main.py --IK`。
4. 第二次：`scale: 1.0`，其他不变。
5. 每次跑完 `python scripts/motion_trace_report.py <motion_trace.npz>`，看 `*/j1` 段的误差最大值、带符号平均误差和卡顿次数。

| 结果 | 结论 | 下一步 |
|---|---|---|
| J1 误差最大值从约 1° 降到 0.3° 以下，末端晃动 < 0.3 mm，卡顿次数接近 0 | 修复有效 | 保留开关打开，`joint_staging` 改回 `"none"` 再跑一次确认 |
| 有改善但仍在卡 | 补偿不足，或 kp 太软 | 在 `fs_max` 以内调 `scale`；仍不够就另立项：J1 kp（backup tag 的 `POSE_GAINS` 实测值，有支撑逐步加） |
| J1 误差变成超前（带号误差反向），或出现新的持续振荡 | 补偿过量 | 立即调回 `scale: 0.5`，或直接关闭开关 |
| 静止时 J1 漂移或抖动 | 补偿不应在静止时生效，属于 bug | 关闭开关，回报 |

## 侧向接近路径（approach_method）

2、3 号的接近段是姿态不变的直线。推的方向和「底座指向积木」在水平面上夹了几十度，直线越长，J1 和手腕要转的角度越大。`side_long` / `side_short` 的 `pregrasp_offset_m: 0.045` 已经把这段缩短了。

`ik_candidates.motion.approach_method`：

- `cartesian`（默认）：仍走 CLIK 直线，轨迹与加这个开关之前一致。
- `joint_if_straight`：approach 先试关节空间 min-jerk。末端偏离直线不超过已有的 `line_tol_m`（3 mm）和 `line_tol_deg`（3°），并且通过 `verify`，才采用，`method` 记为 `joint_straight`。否则退回同一条 CLIK。descend 和 lift 不走这条捷径。

每个可行候选的 approach 段会记下各关节转角 `joint_travel_deg`，以及接近方向和径向的夹角 `approach_vs_radial_deg`。演示时打印 J1/J4/J6 和这个夹角。不改变评分和排序。

实机要不要打开 `joint_if_straight`，先看 `scripts/ik_approach_offline_check.py` 里哪些候选真的用上了 `joint_straight`。用不上的，效果仍然来自 4.5 cm 的缩短。这个开关不改变 J1 的增益。
