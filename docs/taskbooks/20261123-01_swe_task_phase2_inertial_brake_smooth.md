# SWE 任务书（Phase 2）：`--side` 全链路急动度柔刹、RNEA 惯性制动前馈与 S6 指尖桌面下界修复

- **任务书编号**：`20261123-01`
- **前置基线**：`20261122-06`（Phase 1 已落地并经 `2026-11-23 11:07~11:10` 7 把真机验证）
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制 Python 解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁使用系统裸 `python3`）
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`

> [!IMPORTANT]
> **协作与硬件安全红线（违反任一条直接打回）**
> 1. **严禁触碰电机底层刚度/阻尼**：[rebotarm_rs.yaml](file:///mnt/rebot/rebotRS/config/rebotarm_rs.yaml#L44-L115) 各轴 `MIT.kp / kd`（`kp=[50, 150, 150, 50, 50, 20]`、`kd=[3, 10, 10, 5, 5, 2]`）严禁上调（`rs-06` 固件速度量化噪声放大高 `kd` 会引起高频抖振）。
> 2. **严禁引入实测速度微分或已证伪摩擦项**：惯性前馈的速度/加速度输入**只能来自解析轨迹流 `SetpointStream`（`qd_cmd` / `qdd_cmd`）**，严禁对电机反馈 `pos/vel` 做差分；严禁恢复已证伪的 J1 闭环积分 `tau_i` 或 `fs_assist_nm`。
> 3. **严禁违背断反馈与防坠落护栏**：反馈缺失时严禁回退合成 `0.0` 构型（沿用 `_cached_arm_q` 失败回退 `_q_target` 的既有护栏）；半空严禁 `disable_all()`；重力关节（J2/J3/J5）严禁 `kp=0` 保持。
> 4. **严禁触碰以下已锁死参数与契约**：
>    - 严禁修改 `side_observe_azimuth_blend: 0`；
>    - **严禁放宽推入段直线度守卫 `max_line_dev_m=0.003`**（[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1202) 与契约单测 [test_smooth_descend.py](file:///mnt/rebot/rebotRS/tests/test_smooth_descend.py#L655) 必须保持 `0.003` 原值——回放已证实 `110758/110819` 并非超 `3 mm` 线偏，见下文 `R1`）；
>    - 严禁破坏 `_pregrasp_ptp(..., max_joint_jerk=None)` 的显式缺省语义（契约单测 [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py#L1358-L1360) 断言 `None` 时 `0.45 s` 逐位不变）；
>    - 严禁删除 `scripts/graspnet_camera_demo.py` 等上游快照文件，`scripts/verify_sources.py` 退出码必须为 `0`。

---

## 零、Muse 交叉验证核实对齐与回放纠偏记录

定稿前已对照 Muse 交叉验证意见，逐项重查 `20261123-110758..110951` 共 7 份 `info.json`、两份 `500 Hz` 波形（[20261122-220639_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261122-220639_exit.npz)、[20261123-111022_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261123-111022_exit.npz)）及 Pinocchio 动力学模型，核实结论如下：

| 交叉验证质疑点 | 代码 + 波形复算核实结果 | 本任务书采纳动作 |
|---|---|---|
| 1. S6 “4/6 把 1 步到位”与 `iterations_done` 不符；`3.75 mm` 出处不明 | 🟢 **采纳纠偏**：6 把成功局 `iterations_done` 实为 `1`（`110839`：**0 次微调移动**）、`2`×3 把（`110758/110819/110951`：**1 次移动 + 1 帧确认**）、`3`×2 把（`110856/110916`：**2 次移动 + 1 帧确认**）。`3.75 mm` 出自 `110951/info.json` 的 `execution.tracking.err_norm_mm = 3.748`。 | 统一写明 `iterations_done` 与实际微调移动步数，精确标注 JSON 键路径。 |
| 2. `rest_path` J3 `-1.61°` 无法从停稳后尾段复现 | 🟢 **采纳纠偏**：复算 `20261123-111022_exit.npz` `mark[78..79]`，`rest_path_done` 尾段 `0.5 s` 位置峰峰值仅 `0.022°`（1 LSB），`end_err = +1.628°` 实为折叠位 `kp=150` 下的静态重力稳态偏置而非动态过冲。 | 剔除 `rest_path` 伪过冲结论，不改 `safe_exit` 折叠轨迹。 |
| 3. 运动中 OpenCV `E` 键是否轮询；本机重启后 `evdev` 现状 | 🟢 **采纳纠偏**：[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L696-L710) `_stream_path` 每 `20 ms` 调 `_pump_ui()`（仅焦点不在相机窗时 `E` 键无效）。本机 `11:26` 重启后当前进程组已含 `995(input)`，`/dev/input/event7,8,12,19` 均 `R_OK=True`。 | `T5` 收敛为门禁/横幅的精确诊断文案优化（区分“未入 `/etc/group`”与“已入组但当前会话未生效”），不写未落地的 udev 现状。 |
| 4. `descend` 退回 `0.91 s` 笛卡尔 `sdk_move` 是否因 `max_line_dev_m=3 mm` 过严？ | 🔴 **回放揪出真凶（推翻原猜想）**：用 `Pinocchio FK` 重放 `110758`（`mark[6]`）与 `110819`（`mark[19]`），关节五次曲线线偏仅 **`1.65 mm` 与 `1.55 mm`（远小于 `3.0 mm`）**！真正拦截 PTP 的是 `_home_leg_clearance`：**`110758` 指尖离实时桌面 `4.5 mm < 5 mm`、`110819` 仅 `1.4 mm < 5 mm`**！原因是 `tilt=55°` 时掌壳后角抬起（`palm_drop=0.0 mm`），而指尖下探 `9.42 mm`；[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1314) `_live_floor_z` 只算了 `tbl + palm_drop + 9 mm = tbl + 9 mm`，漏算指尖包络 `tbl + 9.42 + 5.0 = tbl + 14.42 mm`，导致 S6 把目标 Z 压低后被 PTP 间隙门禁拒掉，反而掉进**无桌面间隙检查**的 `0.91 s` 笛卡尔快推！ | **严禁放宽 `max_line_dev_m=0.003`**；在 `T1` 直接补齐 `_live_floor_z` 指尖下界包络，一举消除低空擦桌风险与 `0.91 s` 笛卡尔急刹回退。 |
| 5. `110940` 败因是否在 `_j1_lead` 之后；`return_ready` 峰值减速是否来自 `[ready-j1]`？ | 🟢 **波形逐帧证实**：① `111022_exit.npz` `mark[64] to_pregrasp`（`tick=52214..52712`）实测仅 `J1` 从 `+133.41°` 单轴转至 `+149.19°`（`+15.8°`，`J2..J6` 全 `0`），证实 `_j1_lead` 已执行、失败发生在铅引后的重规划 `L1993`（保留 fail-closed 安全中止）；② 按 `|qd_cmd|` 拆解 `return_ready` 两子段，`mark[50]` 的 **`228.3 °/s²`（`3.98 rad/s²`）** 确由 `[ready-j1]`（`Δq1=+10.5°, T=0.50 s`）产生，而 `mark[13/26]` 的 `[ready-fold]` 在 `J2` 亦达 **`133.2 / 127.5 °/s²`**。 | `T2` 同时对 `_pregrasp_ptp`、`_j1_lead` 及 `_j1_lead_return_ready` 的 `[ready-fold]` + `[ready-j1]` 两子段统一施加 `P75` 急动度下限。 |

---

## 一、实测病根与量化依据

| 编号 | 实测病根 | 量化证据（真机日志 + `500 Hz` 波形 + URDF 动力学复算） | 对应任务 |
|---|---|---|---|
| **R1** | `tilt=55°~65°` 下 S6 `_live_floor_z` 仅防掌壳漏防指尖，触发 PTP 间隙拒止并退回 `0.91 s` 无检笛卡尔快推 | `tilt=55°` 时 `palm_housing_floor_drop_m = 0.0 mm`，而 `fingertip_floor_drop_m(0.005, 0.008) = 9.42 mm`；`_live_floor_z` 仅抬 `tbl + 9.0 mm`（比 `ArmPlanner` `5 mm` 指尖门禁所需的 `tbl + 14.42 mm` 低 `5.4 mm`）。实测 `110758`（指尖余量 `4.5 mm`）、`110819`（`1.4 mm`）被 `_pregrasp_ptp` 拒止后退回 `0.91 s` `sdk_move`，减速飙至 `85.9 °/s²`，TCP 颤振跳升至 **`1.80 / 1.34 mm`**（走 PTP 的 4 把仅 `0.26~0.67 mm`） | **T1** |
| **R2** | 常规快速段（`to_pregrasp_ptp`、`[ready-fold]`、`[ready-j1]`、`_j1_lead`）未挂急动度下限，中短行程急冲急刹 | Phase 1 挂载 `oneshot_max_jerk_rad_s3` 后，`visual_servo` 减速已降 `~65%`（`(71.9, 53.3, 104.1) → (24.2, 23.9, 33.6) °/s²`，TCP 颤振 `1.65 → 0.25~0.88 mm`）；但未挂载的 `[ready-j1]`（`mark[50]`, `Δq1=+10.5°, 0.50 s`）减速仍达 **`228.3 °/s²`**、`[ready-fold]` `J2` 达 **`133.2 °/s²`**、`to_pregrasp_ptp`（`mark[43]`, `0.98 s`）达 **`(87, 155, 127) °/s²`** 且触发 **`2.24 mm`（`2.03 Hz`）** TCP 点头震颤 | **T2** |
| **R3** | `500 Hz` MIT 环仅发静态重力 `g(q)`，缺失 `M(q)·qdd_cmd` 惯性制动反扭矩，动能全砸位置弹簧 | 实测 `ReBot_Arm_RS.urdf` `pin.crba` 对角惯量在远端抓取位 `M_diag = [0.400, 0.417, 0.246, 0.035, 0.009, 0.0004] kg·m²`，配 [rebotarm_rs.yaml](file:///mnt/rebot/rebotRS/config/rebotarm_rs.yaml#L44-L115) `kp=[50,150,150,50,50,20], kd=[3,10,10,5,5,2]` 时 `J1/J2` 固有频率 `1.78 / 3.02 Hz`、等效阻尼比 `0.34 / 0.63`；快速段 `|M·qdd|` 达 `0.3~0.94 N·m`，无前馈制动时必须先过冲压缩 `kp` 弹簧再回弹。本机实测 `gravity + rnea` 总耗时仅 **`1.69 µs/tick`**（占 `2 ms` 周期 `0.08%`） | **T3** |
| **R4** | 急停 `FREEZE` 采用恒减速斜坡（首尾加速度阶跃跳变）且 `20 rad/s² / 80 ms` 过硬、无惯性制动透传 | [estop.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L547-L548) 现用线性减速 `qd = v0*(1 - tau/T_ramp)`，在 `tau=0` 与 `tau=T_ramp` 两端产生 `±20 rad/s²`（`1146 °/s²`）加速度阶跃冲击，且 `_send_arm_estop` 未透传惯性反扭矩 | **T4** |
| **R5** | `--side` 启动 `evdev` 门禁文案未区分“未入 `input` 组”与“已入 `/etc/group` 但会话未刷新” | [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L750-L755) 在 `/etc/group` 已含当前用户但进程 `os.getgroups()` 未继承时，仍一律提示重跑 `sudo usermod`，误导现场排查 | **T5** |

---

## 二、分项实施规范（`T1..T5`）

### `T1`（`~28 行`）：补齐 S6 `_live_floor_z` 的指尖离桌包络（根除 `55°~65°` 低空擦桌与推入段误退笛卡尔）

- **修改文件与行号**：
  1. [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/reference/reBot-DevArm-Grasp) → 实际路径 [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L947-L953) 与 [#L1242-L1315](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1242-L1315)：
     - 在 `ServoContext`（`#L950` `fingertip_clearance_m: float = 0.005` 紧下方）新增可选字段：
       ```python
       finger_half_thickness_m: float = 0.008
       ```
     - 在 `run_visual_servo`（`#L1245` `palm_drop = ...` 紧下方）复用 [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1040-L1052) 已有的 `fingertip_floor_drop_m`（顶部与 `palm_housing_floor_drop_m` 同处导入）：
       ```python
       tip_drop = (
           fingertip_floor_drop_m(
               R_g[:3, :3],
               float(ctx.fingertip_beyond_tcp_m),
               float(ctx.finger_half_thickness_m),
           )
           if R_g is not None else 0.0
       )
       ```
     - 在 `_live_floor_z`（`#L1314`）将单一掌壳下界升级为**掌壳与指尖双包络取高**（含 `1 mm` IK FK 求解容差裕量，对齐 [arm_planner.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L145) `1e-3 m` 门槛）：
       ```python
       palm_need = palm_drop + float(cfg.oneshot_live_table_clear_m)
       tip_need = tip_drop + float(ctx.fingertip_clearance_m) + 0.001
       return float(tbl) + max(palm_need, tip_need)
       ```
  2. [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2442-L2446)：构造 `ServoContext` 时透传 `finger_half_thickness_m`：
     ```python
     finger_half_thickness_m=float(
         (grasp_cfg.get("attitude_select") or {}).get("finger_half_thickness_m")
         or (grasp_cfg.get("ik_candidates") or {}).get("finger_half_thickness_m")
         or 0.008
     ),
     ```
- **兼容性与契约核对**：
  - 既有单测 [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py#L541-L675) 中 `SIDE_GRASP6D` 为 `R = I`（水平 `90°`），此时 `palm_need = 0.034 + 0.009 = 0.043 > tip_need = 0.008 + 0.005 + 0.001 = 0.014`，`max(palm_need, tip_need) == palm_need` 逐位恒等，全部既有单测零改动通过。
  - 在 `110758 / 110819`（`tilt = 55°`）工况下，`tip_need = 0.00942 + 0.005 + 0.001 = 0.01542 m > palm_need = 0.009 m` 自动接管，`final_grasp6d.z` 保底 `tbl + 15.42 mm`，`ArmPlanner` 指尖间隙 `>= 5.0 mm` 100% 放行关节 PTP（`max_line_dev_m=0.003` 原封不动）。

---

### `T2`（`~65 行`）：全局 `P75` 急动度下限晋升至 `robot.motion_limits` 并全覆盖 PTP 与 J1-lead / 两段式回位

- **参数复用依据（`AGENTS.md §1`）**：直接沿用 `20261122-220639_exit.npz` 实测提取并已在 `visual_servo` 验证的 6 轴 `P75` 急动度常数 `[5.6, 12.1, 7.4, 7.5, 12.2, 9.2]`（单位 `rad/s³`），不另编任何新数字。
- **修改文件与行号**：
  1. [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L29-L31)：在 `robot.motion_limits.max_joint_vel_rad_s` 下新增：
     ```yaml
     # null = 不施加全局急动度时长下限（旧行为逐位一致）；支持正标量或 6 轴数组 [J1..J6] (rad/s³)。
     # 数值复用 20261122-220639_exit.npz 无振段按 60*|dq|/T³ 提取的 P75 分位数（只延长过短段，不缩短长段）。
     max_joint_jerk_rad_s3: [5.6, 12.1, 7.4, 7.5, 12.2, 9.2]
     ```
  2. [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)：
     - **解析器（`#L2577` `get_max_joint_vel` 下方）**：新增同构函数 `get_max_joint_jerk(cfg: dict[str, Any]) -> Optional[float | np.ndarray]`：
       - `robot.motion_limits.max_joint_jerk_rad_s3` 为 `None` / 省略时返回 `None`；
       - 正有限标量（排除 `bool`）返回 `float(val)`；长度 6 正有限序列复用 `_as_joint_vel_limits(val, 6)`（报错信息前缀改为 `robot.motion_limits.max_joint_jerk_rad_s3`）；任何 `<=0`、`bool`、`NaN/Inf`、长度错直接抛 `ValueError`。
     - **共享时长下限纯函数（`#L588` 前）**：从 `_pregrasp_ptp`（`#L674-L694`）提取 `_apply_jerk_floor(dur: float, qa: np.ndarray, qb: np.ndarray, max_joint_jerk: Optional[Any], label: str = "") -> float`：
       - `max_joint_jerk is None` 时原样返回 `float(dur)`（确保 [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py#L1358-L1360) `self._run_ptp(None) == 0.45` 逐位不变！）；
       - 否则计算 `t_jerk = float(np.max((60.0 * np.abs(qb - qa) / np.maximum(j_caps, 1e-6)) ** (1.0 / 3.0)))`，若 `t_jerk > float(dur)` 则打印 `f"[Motion] {label} 急动度下限抬升时长 {float(dur):.3f}→{t_jerk:.3f} s"` 并返回 `t_jerk`（`_pregrasp_ptp` 原有 `[PTP] {label} 急动度下限抬升时长 ...` 日志前缀保持兼容）。
     - **透传与挂载（全部默认 `max_joint_jerk: Optional[Any] = None`，旧调用方零影响）**：
       - `_j1_lead`（`#L475, #L526-L535`）：新增关键字参数 `max_joint_jerk: Optional[Any] = None`，在 `T` 计算后调用 `T = _apply_jerk_floor(T, qa, qb, max_joint_jerk, "j1-lead")` 再生成 `Q`；
       - `_j1_lead_return_ready` / `_move_ready_g`（`#L825, #L958-L980`）：新增关键字参数 `max_joint_jerk: Optional[Any] = None`，对 Leg 1 `[ready-fold]` 的 `T1` 调用 `T1 = _apply_jerk_floor(T1, qa, qb_fold, max_joint_jerk, "ready-fold")`，对 Leg 2 `[ready-j1]` 的 `T2` 调用 `T2 = _apply_jerk_floor(T2, qb_fold, qb_home, max_joint_jerk, "ready-j1")`；
       - `_attempt_close`（`#L1116, #L1199`）、`_execute_grasp`（`#L1784, #L1991, #L2017, #L2035, #L2235`）、`_reobserve`（`#L2241, #L2330, #L2344, #L2358`）：新增关键字参数 `max_joint_jerk: Optional[Any] = None` 并向内透传至 `_pregrasp_ptp`、`_j1_lead`、`_move_ready_g`。
  3. [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)：
     - 导入 `get_max_joint_jerk`（`#L127`）；
     - 启动门禁（`#L879` `get_max_joint_vel(cfg)` 下一行）调用 `get_max_joint_jerk(cfg)`；
     - 在 `_reobserve`（`#L1759`）与 `_execute_grasp`（`#L2721`）紧随 `max_joint_vel=get_max_joint_vel(cfg)` 传入 `max_joint_jerk=get_max_joint_jerk(cfg)`。

---

### `T3`（`~105 行`）：`SetpointStream` $C^0$ 连续解析加速度流 + `500 Hz` Pinocchio RNEA 惯性制动前馈（`robot.inertia_ff`）

- **动力学复用依据（`AGENTS.md §1 & §2`）**：直接复用官方 SDK [inverse_dynamics.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/dynamics/inverse_dynamics.py#L24-L99) 的 `compute_inverse_dynamics` 与 `compute_generalized_gravity`（二者符号系完全一致：$\tau_{\text{iner}} = \text{RNEA}(q, \dot{q}_{\text{cmd}}, \ddot{q}_{\text{cmd}}) - g(q) = M(q)\ddot{q}_{\text{cmd}} + C(q, \dot{q}_{\text{cmd}})\dot{q}_{\text{cmd}}$），独立 `model.createData()` 缓冲区运行，严禁共用 `controller._data`。
- **修改文件与行号**：
  1. [smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L203-L331)（`SetpointStream`）：
     - `__init__` 新增 `self._A: Optional[np.ndarray] = None` 与 `self.last_qdd: np.ndarray = np.zeros(self.n, dtype=np.float64)`。
     - `load(...)`（`#L220-L236`）：在算出 `V` 后计算采样网格二阶导 `A = np.gradient(V, dt, axis=0)`；当 `rest_ends=True` 时置 `A[0] = 0.0; A[-1] = 0.0`，当 `rest_ends=False`（`cut()` 平滑停刹）时置 `A[-1] = 0.0`；锁内存入 `self._A = np.array(A, dtype=np.float64)[:, :self.n]`。
     - `clear()`（`#L238-L244`）：同步置 `self._A = None` 且 `self.last_qdd[:] = 0.0`。
     - **保持 `eval(now)` 四元组返回签名 `(q, qd, finished, u)` 逐位不变**；新增方法 `eval_acc(self, now: float) -> np.ndarray`：
       - 若 `self._Q is None` 或 `self._A is None` 或 `u <= 0.0` 或 `u >= N - 1`，返回 `np.zeros(self.n, dtype=np.float64)`；
       - 否则令 `i = int(u), s = u - i`，返回分片线性插值 `(1.0 - s) * A[i] + s * A[i + 1]`（跨 `10 ms` 节点严格 $C^0$ 连续，无三次 Hermite 二阶导阶梯跳变，首尾严格归零）。
     - `tick(...)`（`#L304-L331`）：外源改写丢流/`r is None`/`done` 分支一律将 `self.last_qdd[:] = 0.0`；正常流式输出时置 `self.last_qdd[:n] = self.eval_acc(now)`（不乘 `vel_ff_gain`，由 `GraspDriver` 的 `inertia_ff.scale` 独立缩放）。
  2. [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L70-L72)（在 `robot.friction_ff` 块紧下方新增）：
     ```yaml
     # 500 Hz 闭环 RNEA 惯性+科氏力矩前馈（仅吃 SetpointStream 解析 qd_cmd/qdd_cmd，严禁吃实测速度差分）。
     # enabled: false 或省略 = 纯重力前馈旧行为逐位一致；enabled: true 时任一参数为 null 启动即报错。
     inertia_ff:
       enabled: true
       scale: 0.80                      # (0, 1.0] 保守前馈比例，留 20% 裕度防未建模夹持物过补
       acc_clip_rad_s2: 4.0             # 沿用 ik_candidates.motion.max_joint_acc (4.0 rad/s²)
       tau_clip_nm: [1.5, 2.0, 1.5, 0.5, 0.5, 0.3]  # 6 轴单轴惯性前馈硬限幅 (N·m)
     ```
  3. [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py)：
     - `__init__`（`#L126-L152`）：新增可选参数 `inertia_ff: Optional[dict] = None`（默认 `None` = 关闭，保持所有旧调用与测试兼容），在 `self._parse_friction(friction_ff)` 紧后调用 `self._parse_inertia(inertia_ff)`。
     - `_parse_inertia(self, cfg: Optional[dict]) -> None`（放在 `#L530` 前）：
       - 默认 `self._iner_on = bool((cfg or {}).get("enabled", False))`；关闭时直接返回；
       - 开启时强制校验 `scale`、`acc_clip_rad_s2`、`tau_clip_nm` 均非 `None`（缺失抛 `ValueError`，拒绝把 `null` 当 `0`）：`0.0 < scale <= 1.0`、`acc_clip_rad_s2 > 0.0`、`tau_clip_nm` 为正标量或长度 `self._n` 的正有限序列（均排除 `bool`）；
       - 预分配独立动力学数据对象 `self._iner_data = self._model.createData()`（若离线假模型无 `createData` 则置 `None` 安全跳过）。
     - `_compute_inertia_extra(self, qd_cmd: Optional[np.ndarray], qdd_cmd: Optional[np.ndarray]) -> np.ndarray`：
       - 若 `not getattr(self, "_iner_on", False)` 或 `getattr(self, "_iner_data", None) is None` 或 `qdd_cmd is None`：返回零向量；
       - 若 `float(np.max(np.abs(qdd_cmd[:self._n]))) < 1e-6`：返回零向量（静止保持/匀速段**零额外开销、零稳态力矩偏移**）；
       - 构型 `q_ref` 读取 `self._cached_arm_q(poll=False)`，缺失时回退 `self._controller._q_target[:self._n]`（仍非法则返回零向量，**绝不合成 `0.0` 构型**）；
       - 对 `a` 按 `±self._iner_acc_clip` 限幅、对 `v` 按 `±1.5 rad/s` 限幅（`qd_cmd is None` 用零向量），调用 `compute_inverse_dynamics(c._model, q_pad, v_pad, a_pad, data=self._iner_data)[:n] - compute_generalized_gravity(c._model, q_pad, self._iner_data)[:n]`，乘 `self._iner_scale` 后按 `±self._iner_tau_clip` 逐轴限幅返回。
     - `_loop_cb_impl`（`#L760-L766`）：统一用 `getattr(self, "_fric_on", False) or getattr(self, "_iner_on", False)` 判断（兼容所有 `GraspDriver.__new__(GraspDriver)` 裸测试桩！）：
       - 先清零 `self._tau_ff_extra[:] = 0.0`；
       - 若 `getattr(self, "_fric_on", False)`：执行 `self._j1_friction_extra(now)`；
       - 若 `getattr(self, "_iner_on", False)` 且 `st is not None`：`self._tau_ff_extra += self._compute_inertia_extra(c._qd_target, getattr(st, "last_qdd", None))`；
       - 调用 `self._send_arm_frame(c._q_target, c._qd_target, self._tau_ff_extra)`。
  4. [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L967-L977)：`GraspDriver(...)` 构造新增透传 `inertia_ff=robot_cfg.get("inertia_ff")`。

---

### `T4`（`~30 行`）：急停 `FREEZE` 升级为零首尾冲击四次柔刹曲线并透传惯性制动反扭矩

- **公式复用依据（`AGENTS.md §1`）**：直接复用 [smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L189-L196) `stop_profile` 的四次平滑停刹多项式 $q(s) = q_0 + v_0 T_{\text{ramp}}(s - s^3 + \tfrac{1}{2}s^4)$（刹停终点仍严格等于 $q_0 + \tfrac{1}{2}v_0 T_{\text{ramp}}$，但 $\ddot{q}(0) = \ddot{q}(T_{\text{ramp}}) = 0$，彻底消除首尾加速度阶跃冲击）；最大刹停斜坡时长复用 `motion_smoothing.stop_decel_s = 0.15 s`（[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L41)）。
- **修改文件与行号**：
  1. [estop.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L376) 与 [#L540-L585](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L540-L585)：
     - `__init__` 新增 `self.qdd_out: Optional[np.ndarray] = None`（**保持 `DEFAULTS` 字典原值不改**，确保不传 `cfg` 的离线单测行为不变）。
     - `control_tick` 中 `st == FREEZE` 且 `tau < self._T_ramp`（`self._T_ramp > 0`）分支改为：
       ```python
       s = tau / self._T_ramp
       s2, s3 = s * s, s * s * s
       q = self._q0 + self._v0 * self._T_ramp * (s - s3 + 0.5 * s2 * s2)
       qd = self._v0 * (1.0 - 3.0 * s2 + 2.0 * s3)
       qdd = (self._v0 / self._T_ramp) * (-6.0 * s + 6.0 * s2)
       ```
       其余分支 `qdd = None`；末尾设置 `self.qdd_out = np.zeros(self.n) if qdd is None else np.asarray(qdd, dtype=np.float64)`。
  2. [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L620-L624) 与 [#L752-L753](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L752-L753)：
     - `_send_arm_estop(self, q: np.ndarray, qd: Optional[np.ndarray] = None, qdd: Optional[np.ndarray] = None)`：仍严禁叠加摩擦前馈，但当 `getattr(self, "_iner_on", False)` 为真且 `qdd is not None` 时，传入 `tau_extra = self._compute_inertia_extra(qd, qdd)`，为急停刹停提供主动惯性反扭矩；
     - `#L753` 调用更新为 `self._send_arm_estop(q_es, getattr(es, "qd_out", None), getattr(es, "qdd_out", None))`。
  3. [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L693-L694)：
     - `freeze_decel_rad_s2: 20.0` → `6.0`（`0.9 rad/s` 满速触发时斜坡 `0.15 s`，平均减速度降 `70%`）；
     - `freeze_max_ramp_s: 0.08` → `0.15`（对齐复用 `motion_smoothing.stop_decel_s: 0.15`）。

---

### `T5`（`~30 行` + 单测）：`evdev` 启动门禁精确会话诊断文案与全套离线单测补充

- **修改文件与行号**：
  1. [estop.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L752)（`_keyboard_event_nodes` 下方）：新增纯辅助函数 `diagnose_evdev_access(nodes: Optional[list[str]] = None) -> tuple[bool, str]`：
     - 若任一节点 `os.access(p, os.R_OK)` 为真，返回 `(True, "ok")`；
     - 若 `nodes` 为空，返回 `(False, "no_device")`；
     - 用 `grp.getgrnam("input")` + `pwd.getpwuid(os.getuid()).pw_name` 检查当前用户是否已在 `/etc/group` 的 `input` 组（`pw_gid == gr_gid` 或用户名在 `gr_mem` 中）且 `gr_gid not in os.getgroups()`：若是，返回 `(False, "relogin_needed")`；否则返回 `(False, "not_in_group")`（`KeyError/OSError` 安全兜底返回 `"not_in_group"`）。
  2. [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L748-L755)：调用 `diagnose_evdev_access(_ev_nodes)`，**严格保留前缀 `"[Error] --side: estop.require_evdev_on_side is true "`**（兼容既有单测 [test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py#L275-L309)）：
     - `"relogin_needed"`：打印 `"[Error] --side: estop.require_evdev_on_side is true but current session has not refreshed group 'input' (already in /etc/group) — log out/re-login once or run via: sg input -c '...'"`；
     - 其余不可读分支保持原提示文案。
  3. **新增离线单测（在既有测试文件上扩展，不另起炉灶）**：
     - [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py)：测试 `tilt=55°`（`palm_drop=0.0`, `fingertip_beyond_tcp_m=0.005`, `finger_half_thickness_m=0.008`, `fingertip_clearance_m=0.005`）时 `_live_floor_z` 返回 `tbl + tip_drop + 0.006`（`> tbl + 0.009`），且以 `110819` 实测数据（`tbl=0.0034`, `zg=0.0244`）验证修后 Z 通过 `ArmPlanner` `5 mm` 指尖间隙检查；
     - [test_per_joint_vel_limit.py](file:///mnt/rebot/rebotRS/tests/test_per_joint_vel_limit.py) 与 [test_j1_lead.py](file:///mnt/rebot/rebotRS/tests/test_j1_lead.py)：测试 `get_max_joint_jerk` 参数校验（`null`/标量/6轴数组/非法类型抛 `ValueError`），以及 `_j1_lead` 与 `_j1_lead_return_ready` 在传入 `max_joint_jerk=[5.6, 12.1, 7.4, 7.5, 12.2, 9.2]` 时，`+10.5°` J1 回转时长从 `~0.50 s` 拉长至 `~1.25 s`、峰值减速度从 `>200 °/s²` 降至 `<45 °/s²`；
     - [test_preview_smooth.py](file:///mnt/rebot/rebotRS/tests/test_preview_smooth.py)：测试 `SetpointStream.eval_acc` 跨 `10 ms` 节点 $C^0$ 连续性、首尾严格归零，以及 `GraspDriver` `inertia_ff` 开启时减速半程输出反向制动扭矩（与 `qdd_cmd` 同号抵抗惯性滞后/减速刹车）、静止保持时输出严格 `0.0`、断反馈时绝不合成 `0.0` 构型、`null` 参数启动即抛 `ValueError`；
     - [test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py)：测试 `diagnose_evdev_access` 在 `"relogin_needed"` 与 `"not_in_group"` 两种模拟状态下的精确分支输出，以及 `EStop` `FREEZE` 四次多项式在 `tau=0` 与 `tau=T_ramp` 处 `qdd_out` 均为 `0.0` 且终点严格落在 `q_hold`。

---

## 三、验收门禁

### 1. 必跑离线校验与全量回归单测命令块（全部退出码必须为 `0`）

```bash
cd /mnt/rebot/rebotRS

# 1) 环境与上游 10 个快照字节完整性门禁
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 2) 本单核心改动契约单测套件
/home/knox/miniforge3/envs/rebot/bin/python -m unittest -v \
  tests/test_oneshot_servo.py \
  tests/test_smooth_descend.py \
  tests/test_per_joint_vel_limit.py \
  tests/test_j1_lead.py \
  tests/test_preview_smooth.py \
  tests/test_side_flag.py \
  tests/offline_check_side_ptp.py \
  tests/test_gripper_safety.py \
  tests/test_teach_lock.py \
  tests/test_grasp_main_stop.py

# 3) 官方离线动力学/平顺性/急停/摩擦回放脚本门禁
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/smooth_offline_check.py
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/friction_ff_offline_check.py
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/estop_offline_check.py
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/visual_servo_offline_check.py
```

### 2. 逐条必测断言点与真机复测判据

1. **S6 指尖桌面护栏断言**：重放 `110758` / `110819` 的 `tilt=55°` 输入，`final_grasp6d.z` 满足 `ArmPlanner` 指尖离实时桌面 `>= 5.0 mm`，推入段 `100%` 走 `pregrasp→grasp` 关节 PTP（不再退回 `0.91 s` `sdk_move`），且 `max_line_dev_m == 0.003` 原值未变。
2. **全链路急动度柔刹断言**：`+10.5°` `[ready-j1]` 峰值减速度从 `228.3 °/s²` 降至 `< 45 °/s²`；`to_pregrasp_ptp` 短程（`25°` 量级）峰值减速度从 `158 °/s²` 降至 `< 80 °/s²`，长程（`60°~80°` 量级）时长零冗余拉长。
3. **RNEA 惯性前馈安全断言**：`500 Hz` 单 tick 动力学计算总耗时 `< 20 µs`；静止段与匀速段 `tau_iner == 0`；TeachLock 示教态完全隔离；反馈缺失不触发 `0.0` 构型计算。
4. **急停零冲击柔刹断言**：`estop_offline_check.py` 全部场景通过，`FREEZE` 首帧无位置跳变、首尾 `qdd_out == 0.0`、终点精确停在 `q_hold`。

### 3. SWE 交付说明强制要求（`AGENTS.md §1`）

交付报告必须附一张**复用清单表**，逐项列出复用的既有文件、函数/常量名、行号及扩展点（至少包含：`base_frame_grasp.fingertip_floor_drop_m`、`grasp_flow.get_max_joint_vel / _as_joint_vel_limits`、`reBotArm_control_py.dynamics.compute_inverse_dynamics / compute_generalized_gravity`、`smooth_motion.stop_profile`、`default.yaml` 中 `oneshot_max_jerk_rad_s3` 与 `stop_decel_s`）。

---

## 四、Re-plan if（执行模型停手回交条件）

若执行过程中出现以下任一情况，立即停手回交规划，严禁自行变通：
1. 发现 `scripts/verify_sources.py` 失败或试图修改任何未在 `ALLOWED_LOCAL_MODS` 登记的上游锁定文件。
2. 任何既有单测对 `default.yaml` 的 `freeze_decel_rad_s2` / `inertia_ff` / `max_joint_jerk_rad_s3` 存在未预见的硬编码旧值断言且无法在不放宽安全边界的前提下对齐。