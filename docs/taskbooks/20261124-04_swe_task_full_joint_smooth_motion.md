# SWE 任务书 `20261124-04 (Rev.2：C++ 原生重构 + 合入 Muse 交叉核验修订)`：基于 `cpp_core` 原生重构灵足 `rs-06 / rs-00` 全关节协同丝滑运动

## 前置信息与安全边界

- **任务书编号**：`20261124-04`（**Rev.2**：在 `cpp_core` 原生 C++ 重构基础上合入 Neon 四项护栏与 Muse 交叉核验六项修订；演进合并并替代未执行的 `20261124-03`，SWE **只需执行本单**）
- **核心架构原则**：将轨迹综合（去程相移同动、回程先垂直脱桌再三合一融合弧线）、闭式五次解析导数 `(Q, V, A)`、全路径 Pinocchio FK / 直线度 / 垂直脱桌漂移 / `densify + checkPointsBatch` 桌面净空门禁，以及 6 轴摩擦前馈闭环 **全部下沉原生 `cpp_core`（C++20 + Eigen + Pinocchio）**（C++ 核心占总代码量 `~67% / 375 行`）；Python 侧退化为**默认关闭的独立灰度开关 + 1 次 C++ 调用直灌 `RtStream`**（彻底省掉 Python `for` 循环 FK 与 `np.gradient` 数值差分）。
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`（离线单测：`/mnt/rebot/rebotRS/tests`）
- **强制解释器与构建命令**（严禁使用系统裸 `python3` / `cmake`）：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - CMake 编译：`/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j`（本机裸 `cmake` 不在 `PATH`，`cpp_core/build/CMakeCache.txt` 绑定 `rebot-ros` 的 `cmake 4.4.4 + ninja`，严禁新建 build 目录更换生成器）
  - Git：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`

> [!IMPORTANT]
> **Muse 交叉核验六项修订合入清单（SWE 严格按此口径落地与验收）**
> 1. **CMake 与 `unittest` 命令纠偏**：构建固定用 `/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build ...`；`python -m unittest` 必须从 `/mnt/rebot/rebotRS` 根目录以点分模块名（`tests.test_...`）运行，禁用 `.py` 路径参数。
> 2. **三项运动开关合入期全部默认 `false`（严格灰度零变基线）**：`direct_s6_advance: false`、`direct_outbound_phase_sync: false`、`direct_return_blended_arc: false`（yaml 与 `parse_side_reobserve_cfg` 缺省均 `false`）；`reobserve` 默认主链 **100% 逐位不变**，真机按 3.2 节顺序逐开关开启对比验收。
> 3. **S7 `max_line_dev_m` 合入期严守 `0.003` 不默放 `0.004`**：默认保持 `0.003` 原守卫；仅增设独立可选字段 `direct_descend_line_dev_m: null`（`null` = 严格 `0.003`），待落盘回放与有支撑真机灰度核实 `>65 mm` 直推净空余量后才允许单独打开。
> 4. **6 轴摩擦接口扩展与 `J1` 锁存行为改动彻底解耦**：合入期 [`default.yaml`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L88-L102) 中 `j1` 保持现行行为逐位不变（`overshoot_latch_deg: 0.05`、`latch_min_prog: 0.50`、`latch_fade_s: 0.0`），`j2..j6` 全部锁死 `enabled: false` 与 `0.0`；新尾窗/线性淡出机制（`latch_min_prog` / `latch_fade_s`）在 C++ 与 Python 双端实现并经单测验收，第二阶段真机灰度再单独切换 `j1` 参数对比。
> 5. **未落盘统计不作硬验收基线 + 新增可复现回放脚本**：仅引用已逐项复核的可复现基线数据，并在 `T6` 新增 [`scripts/smooth_traj_cpp_offline_check.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/smooth_traj_cpp_offline_check.py) 落盘复算 [`20261124-162344_exit.npz`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261124-162344_exit.npz) 的 C++ 去程相移与回程融合净空对比。
> 6. **源码行号与触发条件精确对齐**：`R1` 明确仅在**非折半（`split_pending=False`）`step_1` 已垫入（[`visual_servo.py#L2176-L2223`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2176-L2223)）后再进 `step_2`（[`#L2447-L2519`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2447-L2519)）**时触发；[`grasp_driver.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py) 按核定精确行号定位。

> [!CAUTION]
> **四项工程与电机安全红线（违反任一条直接打回）**
> 1. **6 轴摩擦前馈“只做接口，J2~J6 默认 `0.0` 且 `enabled: false`”（Neon 护栏 #1）**：严禁 SWE 手编 `J2~J6` 实测前数值；待流畅轨迹真机跑稳后再另跑恒速正反转辨识逐轴填入开启。
> 2. **三项运动重构独立开关 + C++ 全路径 `checkPointsBatch` 门禁 + 先垂直脱桌再拐弯（Neon 护栏 #2/#3）**：去程相移与回程三合一整条轨迹 `Q(t)` **必须在 C++ 内部完整调用 [`IkPlannerCore::densify`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/ik_planner_core.cpp#L278-L296) + [`IkPlannerCore::checkPointsBatch`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/ik_planner_core.cpp#L298-L345)**（严禁只查起终点）；回程前 `50~80 mm` 必须先纯垂直脱桌（锁定 `J1=qa[0]`、C++ FK 全样本水平漂移 `<= 6.0 mm`）后再带速弧线收臂转 `J1`。
> 3. **极短微调加速度/最小时长保护（Neon 护栏 #4）**：C++ `planPhaseSyncPtp` 仅对最大位移 `>= 5.0°` 的中长去程启用相移；`< 5.0°`（如 S6 `1°~3°` 极短微调）**严禁压缩窗口**，保留最小时长 `>= 0.45 s`、微调加速度 `<= 2.2 rad/s²` 与 `jerk_cap` 保护，防止微调猛抽。
> 4. **电机与上游铁律（[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)）**：严禁调高 [rebotarm_rs.yaml](file:///mnt/rebot/rebotRS/config/rebotarm_rs.yaml#L38-L120) `MIT.kd`；严禁对 `v_meas` 求导或恢复已证伪 `tau_i` / `fs_assist_nm`；重力轴（`J2/J3/J5`）禁 `kp=0`；断反馈禁合成 `0.0`；严禁修改 `reference/reBotArm_control_py/**`、删除 `scripts/graspnet_camera_demo.py` 或跳过 `tests/test_gripper_safety.py`。改动 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)、[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)、[grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py) 须同步登记 [`scripts/verify_sources.py`](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 且退出码 `0`。

---

## 一、实测病根与量化依据（严格可复现口径）

**证据基线**：
- 刚跑的 C++ 双核真机 500 Hz 录波 [`20261124-162344_exit.npz`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261124-162344_exit.npz)（`149.2 s`、`rt_backend=cpp`、`cb_ms P50=0.88 ms / P99=1.49 ms`；已逐项复核：含 `6` 段 `visual_servo`、`5` 段 `to_pregrasp_ptp`、`6` 段 `return_ready`）；
- 本机 `cpp_core.IkPlannerCore` 实测基准：245 点轨迹执行 `densify + check_points_batch` 全路径桌面/壳体/相机净空校验耗时 **`0.083 ms/次`**（微秒级，可直接在 C++ 内部无感扫全路径）。
- **统计口径说明（Muse 修订 #5）**：存量 `Log/stop/20261124-14*/16*` 的 `info.json` 须按 `reobserve.mode` 字段统计；任何未落盘复算的历史对比数字均不作为验收基线，T6 落盘 `smooth_traj_cpp_offline_check.py` 以实测重构为准。

| 编号 | 实测病根 | 可逐行证实 / 可复现证据（源码 + `162344_exit.npz` 复核） | 对应 C++ 重构任务 |
|---|---|---|---|
| **R1** 🔴 | **非折半 `step_1` 垫入后、`step_2` 抹除 `adv_vec` 致倒退抽搐（源码已证实）** | [`visual_servo.py#L2176-L2223`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2176-L2223)：当 `split_pending=False` 时 `adv_1=adv_vec`，`step_1` 移至 `xp+step_1+adv_vec` 并置 `land_adv_done=True`；但确认帧进 `step_2` 后 [`#L2447-L2519`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2447-L2519) 取 `adv_rem = 0 if land_adv_done else adv_vec`，`ctx.move` 发出 `xp + cum + step_2 + 0` 物理倒退回 `pre6d_land`（折半路径 `adv_1=0` 由 `step_2` 垫入故不倒退）。 | **T4** |
| **R2** 🔴 | **直飞 S6 混入 `+tool_x` 前移，把垫入与居中耦合为多余启停** | 非折半路径下即使横偏较小也会把 `adv_vec` 强制合并进 S6 执行；若改在 S6 保持纯 2D 居中（`direct_s6_advance: false`）则 S7 从 `pre6d_land` 一杆直推，`max_line_dev_m` 仍严守 `0.003` 并通过 `T6` 落盘回放再决定是否单开放宽。 | **T5** |
| **R3** 🔴 | **去程等时缩放 + `max_joint_jerk` 拉长，把 `J1` 压进 `<8°/s` 粘滑带** | 已逐项复核 [`20261124-162344_exit.npz`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261124-162344_exit.npz) 内 `5` 段 `to_pregrasp_ptp`：时长 **`2.36~3.56 s`**、`J1` 峰速被压至 **`9.2~14.4 °/s`**、`<8°/s` 粘滑带停留 **`1.50~2.49 s`**（且 6 轴总协调规划与 FK/净空校验仍散落在 Python 循环，缺原生 C++ 解析规划核）。 | **T1（引擎 A）+ T3 + T5** |
| **R4** 🔴 | **闭爪回程“直抬→刹死→收臂→刹死→转 J1”三段硬停 + 直抬取用 `q_meas` 含静差起点** | 已复核 `162344` 该波形：`sdk_move` 直抬中位 **`1.50 s`**、`return_ready`（内含 `ready-fold`/`ready-j1`）`6` 段中位 **`3.90 s`**，每段交界速度强制归零；且 [`grasp_flow.py#L2460-L2488`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2460-L2488) 直抬起点 `cur6d` 取自 `grasp_driver.get_tcp_pose()`（含静摩擦滞后实测 FK）易牵动底座 `J1`。 | **T1（引擎 B）+ T3 + T5** |
| **R5** 🔴 | **C++ [`RtLoopCore`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L606-L638) 仅支持 `J1` 单轴摩擦，缺 6 轴结构与尾窗渐弱接口** | 源码核实：`RtLoopConfig`（[`rt_loop_core.hpp#L416-L420`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L416-L420)）与 `tau_extra[0] = j1_friction(...)`（`#L824`）仅支持 `J1`，[`default.yaml#L100`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L100) `overshoot_latch_deg: 0.05` 为全局 `prog >= 0.5` 单拍硬关断。本次升级为 6 轴通用结构但保持 `J1` 现行行为逐位不变、`J2~J6` 默认 `0.0`。 | **T2** |

```text
架构对比（Python 零散循环 → C++ 原生一站式双核）：
  原来：Python 循环 ik_check → _joint_T → _minjerk_traj → Pinocchio FK 循环 → np.gradient(V/A) → SetpointStream
  现在：Python 仅传 (qa, 目标/参数)
         ├─► C++ IkPlannerCore (T1: <0.15ms): 原生 IK + 相移/三合一闭式解析(Q,V,A) + FK垂直/线偏 + densify + checkPointsBatch + 自动回退
         └─► C++ RtLoopCore (T2/T3: 500Hz 无GIL): 直灌解析(Q,V,A)(零 np.gradient!) + 6轴摩擦前馈结构(J2~J6=0.0) + 尾窗线性淡出机制
```

---

## 二、分项实施规范（`T1..T6`，合计约 `560 行`，C++ 核心占 `~375 行`）

### `T1`（`~235 行 C++`）：新增 `cpp_core` 原生规划与全路径校验双引擎（挂载至 [`IkPlannerCore`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L69-L160)）

- **文件改动**：
  - 新增 [`cpp_core/include/smooth_traj_core.hpp`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include) 与 `cpp_core/src/smooth_traj_core.cpp`；
  - [`cpp_core/include/ik_planner_core.hpp#L69-L160`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L69-L160) 在 `IkPlannerCore` 新增两个公有方法（直接复用 `model_`、`data_`、`fid_`、`n_ctrl_`、`solveIkChecked`、`wrapJ6`、`fk`、`densify`、`checkPointsBatch`）；
  - [`cpp_core/CMakeLists.txt#L42-L46`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L42-L46) 将 `src/smooth_traj_core.cpp` 加入 `_rebot_cpp_core`。

#### 引擎 A：`IkPlannerCore::planPhaseSyncPtp`（去程 6 轴相移同动 + 极短微调保护 + 全路径 `checkPointsBatch`）

1. **输入配置 `PtpPlanConfig` 与输出 `PtpPlanResult`**：
   - `PtpPlanConfig`：`nominal_s`, `dt=0.01`, `max_vel`（6 维，`[0.9,0.9,0.9,1.5,1.5,1.5]`）, `max_acc=4.0`, `max_step_rad=radians(1.0)`, `has_jerk_cap=false` + `jerk_cap`（6 维）, `phase_sync=false`, `v_escape`（6 维，`[0.42,0,0,0,0,0]`）, `min_phase_deg=5.0`, `min_phase_dur_s=0.55`, `phase_acc_cap=2.2`, `short_min_dur_s=0.45`, `max_line_dev_m=-1.0`, `check_clearance=true`, `table_is_affine=true`, `tz_a/b/c`, `finger_pts`, `housing_pts`, `body_frames`, `T_he`, `finger_clearance_m=0.005`, `body_clearance_m=0.02`。
   - `PtpPlanResult`：`bool ok`, `bool used_phase_sync`, `std::string reason`, `double duration_s`, `Eigen::VectorXd T_axes`, `Eigen::MatrixXd Q, V, A`。
2. **C++ 核心逻辑**：
   - **Step 1 IK**：优先 `solveIkChecked(T_goal, qa)`（失败再用 `q_seed_fallback`），`qb = wrapJ6(*sol, qa)`。
   - **Step 2 极短微调分流（Neon 护栏 #4）**：
     - 依据 `nominal_s`、分轴 `max_vel[i]`、`max_acc` 算出基线同步时长 `T_sync`；
     - `max_dq_deg = (qb - qa).cwiseAbs().maxCoeff() * 180.0 / M_PI`；
     - **当 `!cfg.phase_sync` 或 `max_dq_deg < cfg.min_phase_deg`（`< 5.0°` 极短微调）**：严禁相移压缩！若 `cfg.phase_sync && max_dq_deg < cfg.min_phase_deg`，强制 `T_sync = max(T_sync, cfg.short_min_dur_s, sqrt(5.7735 * max_dq / cfg.phase_acc_cap))`；若 `has_jerk_cap`，套用 `T_sync = max(T_sync, max_i cbrt(60 * |dq_i| / jerk_cap[i]))`；令 `T_axes.setConstant(T_sync)`；
     - **当 `cfg.phase_sync && max_dq_deg >= cfg.min_phase_deg`（中长行程）**：跳过 `jerk_cap` 拉长，确保 `T_sync >= cfg.min_phase_dur_s`；仅对 `|dq_i| >= radians(min_phase_deg)` 且 `v_escape[i] > 0` 且同步峰速 `1.875*|dq_i|/T_sync < v_escape[i]` 的轴压缩子时长：
       `T_axes[i] = min(T_sync, max({1.875*|dq_i|/v_escape[i], cfg.min_phase_dur_s, 1.875*|dq_i|/max_vel[i], sqrt(5.7735*|dq_i|/cfg.phase_acc_cap)}))`，其余 `< 5°` 轴严格锁死 `T_axes[i] = T_sync`。
   - **Step 3 闭式五次解析 `(Q, V, A)`**：
     - 在 `dt` 网格上以闭式五次多项式及解析一/二阶导数 $s_5(u), \dot{s}_5(u)/T_i, \ddot{s}_5(u)/T_i^2$ 直接生成 `Q, V, A`（首尾速度、加速度严格归零）。
   - **Step 4 C++ 全路径四合一门禁 + 自动回退（Neon 护栏 #2）**：
     - 内置校验函数依次检查：① `[lo, hi]` 限位、步长 `<= max_step_rad`、分轴 `|V| <= max_vel + 1e-6`、`|A| <= max_acc + 0.05`；② 若 `max_line_dev_m > 0`，全样本 Pinocchio FK 检查弦段垂直偏离 `<= max_line_dev_m`；③ 若 `check_clearance && table_is_affine`，调 **`this->densify(Q, radians(2.0))` + `this->checkPointsBatch(...)`** 校验整条路径所有点 `finger >= finger_clearance_m`、`body >= body_clearance_m`、`camera >= body_clearance_m`；
     - 若相移轨迹任一门禁失败，**C++ 当场自动按等时同步 `T_axes = T_sync`（带 `jerk_cap`）重生成并过同一门禁**，返回 `{used_phase_sync=false, reason=...}`。

#### 引擎 B：`IkPlannerCore::planBlendedLiftReturn`（回程先垂直脱桌 `50~80 mm` + 三合一连续弧线 + 全路径门禁）

1. **C++ 核心逻辑**：
   - **Step 1 指令起点锚定与直拔解**：严格用指令起推姿态 `qa` 调 `T_cur = this->fk(qa)`（**杜绝 `q_meas` 静差横拽 `J1`**）；从 `max(cfg.pregrasp_offset_m, 0.065)` 以 `-0.01 m` 试探至硬下限 **`min_lift_m = 0.050`（`50 mm`）** 调 `solveIkChecked` 求纯竖直目标解 `q_lift`（锁死 `q_lift[0] = qa[0]`）及 `q_ready = wrapJ6(solveIkChecked(T_ready, qa or q_seed), qa)`；不可行返回 `ok=false`；
   - **Step 2 解析 $C^2$ 三段叠加 `(Q, V, A)`**：
     - Phase 1 `[0, T_lift]`：纯垂直脱桌 `dq_lift = q_lift - qa`（`T_lift >= 0.95 s, ΔJ1 = 0`）；
     - Phase 2 `[t_arm0, t_arm0 + T_fold]`：`t_arm0 = 0.685 * T_lift`（`s5(0.685) = 0.800`，即完成 `80%` 起拔高度且持续上行、0 停顿）叠加 `dq_fold = [0, q_ready[1:] - q_lift[1:]]`；
     - Phase 3 `[t_j10, t_j10 + T_j1]`：`t_j10 = T_lift`（100% 垂直脱桌且臂在内收）叠加 `dq_j1 = [q_ready[0] - qa[0], 0..0]`（`>= 5°` 用 `v_escape=0.50` 与 `>= 0.60 s`；`< 5°` 保极短微调 `max(0.50, sqrt(5.7735*|dq1|/2.2))`）；
     - 最多 4 次微拉 `T_fold` 保证重叠区解析峰速 `<= max_vel` 且峰加速度 `<= 4.0 rad/s²`。
   - **Step 3 C++ 三道硬门禁（Neon 护栏 #2）**：
     1. **脱桌垂直度硬门禁**：C++ 对 `Q` 每行执行 Pinocchio FK，在上升初期 `p(t).z - p(0).z < min(0.050, 0.78 * dz_lift)` 区间内强制校验 `hypot(p(t).x - p(0).x, p(t).y - p(0).y) <= 0.006`（`<= 6.0 mm`）且 `p(t).z >= p(0).z - 0.0005`（严禁擦桌/横扫）；
     2. **限位/步长/速度/加速度门禁**；
     3. **全路径 `densify(2°)` + `checkPointsBatch` 桌面净空门禁**；任一不通过返回 `{ok=false, reason}` 交上层回退原 `post_grasp_lift + _move_ready_g`。

---

### `T2`（`~140 行 C++` + Python 镜像对齐）：[`RtLoopCore`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L407-L560) 原生 6 轴摩擦接口（`J2~J6` 默认 `0.0`）+ 尾窗线性淡出机制 + [`bindings.cpp`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp)

1. **YAML 配置契约（[`config/default.yaml#L88-L102`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L88-L102)，严守 Neon 护栏 #1 + Muse 修订 #4）**：
   - 合入期 `j1` **保持现行行为逐位不变**（`overshoot_latch_deg: 0.05, latch_min_prog: 0.50, latch_fade_s: 0.0`），注释标注灰度阶段建议值（`0.12 / 0.78 / 0.060`）供第二阶段真机单独切换对比；
   - **`j2..j6` 全部显式设为 `{ enabled: false, fc_pos_nm: 0.0, fc_neg_nm: 0.0, fs_max_nm: 0.0, v_s_rad_s: 0.05, scale: 0.0, overshoot_latch_deg: null, latch_min_prog: 0.50, latch_fade_s: 0.0 }`**（仅作结构占位，`enabled: false` 时严禁参与计算；严禁填非零臆测值）。
2. **C++ `RtLoopCore` 升级（[`rt_loop_core.hpp#L416-L420,#L513-L555`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L416-L420) & [`rt_loop_core.cpp#L606-L638,#L819-L832`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L606-L638)）**：
   - `RtLoopConfig` 新增 `struct RtAxisFriction { bool enabled=false; double fc_pos=0, fc_neg=0, fs=0, vs=1, scale=1, overshoot_rad=-1, latch_min_prog=0.5, latch_fade_s=0.0; };` 与 `std::array<RtAxisFriction, 6> fric_axes{};`；
   - `RtLoopCore` 成员 `fric_latched_gen_` 扩为 `std::array<int64_t, 6>`（初值 `-1`），新增 `std::array<double, 6> fric_latch_t0_{}`；`j1_friction` 升级为 `axis_friction(int j, double now, ...)`：
     - 当 `prog >= ax.latch_min_prog` 且沿 `qd_cmd` 方向 `qm[j]` 超前 `q_cmd[j]` 超过 `ax.overshoot_rad` 时锁存当前 `sd.gen` 与 `fric_latch_t0_[j] = now`；
     - 已锁存时权重 `w = (ax.latch_fade_s <= 0.0) ? 0.0 : clamp(1.0 - (now - fric_latch_t0_[j]) / ax.latch_fade_s, 0.0, 1.0)`（`latch_fade_s == 0.0` 与旧单拍硬关断逐位等价）；断反馈 `meas_ok == false` 时严禁锁存或合成 `0.0`；
   - `tick_normal` 遍历 `0..n-1` 计算启用轴 `tau_extra[j]`，保留 `tau_extra0_ = tau_extra[0]` 兼容 36 列 `RtMotionTrace`。
3. **Pybind11 导出（[`cpp_core/src/bindings.cpp#L131-L162,#L451-L463`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp#L451-L463)）**：
   - 在 `IkPlannerCore` 绑定新增 `.def("plan_phase_sync_ptp", ...)` 与 `.def("plan_blended_lift_return", ...)`；
   - 在 `RtLoopCore` 构造中同时兼容 ① `friction["axes"]` 6 轴字典列表与 ② 既有单轴扁平字典（映射到 `fric_axes[0]`，确保 [`test_rt_loop_core.py#L90-L97`](file:///mnt/rebot/rebotRS/tests/test_rt_loop_core.py#L90-L97) 零改动全绿！）。
4. **Python 镜像校验与等价兜底（[`grasp_driver.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py) `rt_cfg["friction"]` [`#L342-L350`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L342-L350)、`_parse_friction` [`#L656-L705`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L656-L705)、`_j1_friction_extra` [`#L818-L867`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L818-L867)）**：
   - `_parse_friction` 解析 6 轴表：`j1` 省略 `enabled` 默认 `True`（确保 [`friction_ff_offline_check.py#L90-L120`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/friction_ff_offline_check.py#L90-L120) 既有 5 键测试零改动通过）；`j2..j6` 省略或 `enabled: false` 恒输出 `0.0`；任意轴 `enabled: true` 却含 `null` 启动即抛 `ValueError`；`latch_min_prog` 缺省 `0.50`（范围 `(0.0, 1.0]`）、`latch_fade_s` 缺省 `0.0`（范围 `[0.0, 0.5]`），均拒绝 `bool`/`NaN/Inf`；
   - `_j1_friction_extra` 保留原方法名并遍历 6 轴，保证 `--rt-backend python/cpp` 逐拍误差 `< 1e-12`。

---

### `T3`（`~25 行`）：解析 `(Q, V, A)` 零差分直灌 `RtStream`

- **[`smooth_motion.py#L225-L252`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L225-L252) `SetpointStream.load` 与 [`rt_backend.py#L66-L89`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L66-L89) `RtStreamFacade.load`**：
  - 新增可选关键字 `A: Optional[np.ndarray] = None`：当 C++ 解析 `V` 与 `A` 均传入时，**直接下发 `RtLoopCore::stream_load(Q, V, A)` 跳过 `np.gradient` 数值差分**（`A=None` 时保持原逻辑逐位不变）。
- **[`safe_exit.py#L697-L731,#L783-L795`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L697-L731) `_stream_path` 与 `_run_path`**：
  - 新增可选关键字 `V: Optional[np.ndarray] = None, A: Optional[np.ndarray] = None` 透传至 `stream.load`（缺省 `None` 兼容全部 `safe_rest_offline_check`）。

---

### `T4`（`~15 行`）：修复 [`visual_servo.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2444-L2550) 非折半 `step_2` 遗漏 `adv_vec` 倒退 Bug

- 在 [`visual_servo.py#L2447-L2519`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2447-L2519) 保留 `adv_rem` 仅做 `L2455` 死区门控与 `L2546` `land_adv_done` 更新；
- 将 `L2507-L2519` `ctx.move(...)` 的坐标修复为始终累加完整 `adv_vec`（`xp + cum[0] + step_2[0] + adv_vec[0]`，三轴同），保持 `res.offset` 的 `tool_x` 严格为 `0.0`（非折半已走 `+adv_vec` 后再进 `step_2` 绝不倒退，`reobserve` 下 `adv_vec=0` 逐位不变）。

---

### `T5`（`~85 行 Python/YAML`）：Python 薄分发 + 三枚默认关闭的独立 YAML 灰度开关

1. **三开关 + 可选线偏开关（[`config/default.yaml#L504-L509`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L504-L509) & [`grasp_flow.py#L478-L525`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L478-L525) `parse_side_reobserve_cfg`）**：
   - 合入期**全部默认 `false / null`（严守 Muse 修订 #2/#3）**：
     ```yaml
     direct_s6_advance: false           # false=直飞 S6 纯 2D 居中、S7 一杆直推（灰度开）；true=S6 混入 +tool_x 前移
     direct_outbound_phase_sync: false  # false=现行等时同步 PTP（合入默认不变）；true=启用 C++ 去程 6 轴相移同动
     direct_return_blended_arc: false   # false=现行直抬+分段回位（合入默认不变）；true=启用 C++ 先脱桌 50~80mm 三合一融合回位
     direct_descend_line_dev_m: null    # null=严格保持 0.003m 守卫；仅落盘回放+真机灰度确认后可设为 (0.002, 0.005] 供 >65mm 直推使用
     ```
   - `parse_side_reobserve_cfg` 新增 `_bool` 校验（非 `bool` 抛 `ValueError`）与 `direct_descend_line_dev_m` 数值校验；四项仅在 `side_mode == "j1_aim_direct"` 时生效，`reobserve` 默认主链 **100% 逐位不变**。
2. **惰性缓存与 C++ 一键调起（[`grasp_flow.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L794-L1013) & [`main.py#L3288-L3299,#L3536-L3590`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L3536-L3590)）**：
   - 新增 `_controller_cpp_planner_bundle(controller, cfg, table_z_m=None)` 惰性在 `controller` 上缓存单个 `cpp_core.IkPlannerCore` + 桌面/夹爪几何实例；
   - **`_pregrasp_ptp(..., phase_sync: bool = False)`**：当 C++ 核可用且未遇到非线性/特殊桌面函数时，**单次调 `cpp.plan_phase_sync_ptp(...)`** 将闭式 `(Q, V, A)` 直灌 `_run_path(..., V=V, A=A)`（`max_line_dev_m` 在 `direct_descend_line_dev_m` 为 `None` 时恒为 `0.003`，仅显式配置且 `push_dist_m > 0.065` 时使用配置值；无 C++ `.so` 时无缝走既有 Python 路径）；
   - **`_move_ready_blended(...) -> bool`**：抓后当 `post_grasp_lift=True` 且 `return_blended_arc=True` 且 `attempt_res["ok"]` 时，**单次调 `cpp.plan_blended_lift_return(...)`** 将 C++ 校验通过的 `(Q, V, A)` 打标 `return_blended_arc` 送 `_run_path` 并更新 `es.mark_rest`；若 C++ 返回 `ok=False` 或缺失 `.so`，无缝回退原 `post_grasp_lift + _move_ready_g`；
   - `main.py` 绑定 `direct_s6_advance` / `direct_outbound_phase_sync` / `direct_return_blended_arc` / `direct_descend_line_dev_m` 与 `pregrasp_land_advanced_fn` 传入 `_execute_grasp`。

---

### `T6`（`~110 行`）：C++ / Python 门禁单测 + 可复现离线回放脚本 + `verify_sources.py` 登记

1. **在既有单测文件扩展必测断言**（点分模块名运行，不另起新测试框架）：
   - [`tests/test_cpp_ik_planner_parity.py`](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py) 新增 `IkPlannerCoreSmoothTrajTests`：
     1. **`T1` 去程相移 + `<5°` 防猛抽 + `checkPointsBatch` 拦阻回退**：`|dJ1| = 16.8° >= 5°` 时 `J1` 早收、其余轴平稳走满 `T_sync` 且 `t=0` 同起；`max|dq| = 2.0° < 5°` 时严禁压缩并保留 `>= 0.45 s / jerk_cap`；中段出现桌面干涉点时 **C++ `checkPointsBatch` 必拦阻相移并自动回退等时同步（`used_phase_sync == False`）**；闭式 `V / A` 与高精度有限差分误差 `< 1e-4`。
     2. **`T1` 回程三合一脱桌垂直度 + 0 停顿 + 全路径净空**：前 `50 mm` 上升期 C++ FK 漂移 `<= 6.0 mm`、过渡区合速 `> 0`；抬升 `< 50 mm` 或桌面干涉时必返回 `ok == False`。
   - [`tests/test_rt_loop_core.py`](file:///mnt/rebot/rebotRS/tests/test_rt_loop_core.py) & [`scripts/friction_ff_offline_check.py`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/friction_ff_offline_check.py)：
     3. **`T2` 6 轴摩擦结构 + 现行不变 + 尾窗淡出**：`j2..j6` 默认 `enabled: false / 0.0` 输出恒 `0.0`；`J1` 默认（`0.05/0.50/0.0`）与旧单轴逐位一致；构造全 6 轴开启样本时 C++ `RtLoopCore` 与 Python `_j1_friction_extra` 误差 `< 1e-12`；`latch_min_prog=0.78 / latch_fade_s=0.060` 线性淡出验证；开启轴含 `null` 启动抛 `ValueError`。
   - [`tests/test_phase4_j1_aim_direct.py`](file:///mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py)：
     4. **`T4 / T5` 开关默认全关与 S6/S7 契约**：`step_2` 保留完整 `+adv_vec` 不倒退；`parse_side_reobserve_cfg` 三开关默认全 `False` 且 `direct_descend_line_dev_m` 默认 `None`（S7 `max_line_dev_m` 严格保持 `0.003`）；`reobserve` 默认路径调用序列逐位不变。
2. **新增可复现离线回放脚本（Muse 修订 #5）**：
   - 新增 `reference/reBot-DevArm-Grasp/scripts/smooth_traj_cpp_offline_check.py`：读取 `Log/trace/20261124-162344_exit.npz`，调用 C++ `IkPlannerCore.plan_phase_sync_ptp` 与 `plan_blended_lift_return` 对实际去程/回程样本跑完整门禁复算并打印逐段时长、J1 `<8°/s` 时长、前 50 mm 垂直漂移与最小指尖/壳体净空报告。
3. **登记 [`scripts/verify_sources.py`](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)**：`ALLOWED_LOCAL_MODS` 补齐 `config/default.yaml`、`scripts/main.py`、`drivers/robot/grasp_driver.py` 本次条目。

---

## 三、验收门禁与分阶段真机灰度顺序

### 3.1 必跑编译、校验、回放与单测命令（全部退出码 `0`）

```bash
# 1) 从现有 ninja build 目录全量编译 cpp_core（必须使用 rebot-ros 绝对路径 cmake）
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j

# 2) 上游快照完整性逐字节校验（退出码必须为 0）
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/scripts/verify_sources.py

# 3) 从仓库根以点分模块名运行核心 C++ 与全链路单测（0 失败、0 跳过新增断言）
cd /mnt/rebot/rebotRS && /home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests.test_cpp_ik_planner_parity \
  tests.test_rt_loop_core \
  tests.test_rt_integration \
  tests.test_phase4_j1_aim_direct \
  tests.test_oneshot_servo \
  tests.test_smooth_descend \
  tests.test_j1_lead \
  tests.test_per_joint_vel_limit \
  tests.test_phase3_ptp_and_pregrasp \
  tests.test_side_flag \
  tests.test_gripper_safety \
  -v

# 4) 离线摩擦、侧抓及新增 C++ 轨迹可复现回放脚本
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/friction_ff_offline_check.py
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/tests/offline_check_side_ptp.py
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/smooth_traj_cpp_offline_check.py
```

### 3.2 分阶段有支撑真机灰度验收顺序（严禁一次全开！）

> 测试命令：`/home/knox/miniforge3/envs/rebot/bin/python scripts/main.py --side --side-mode j1_aim_direct --planner-backend cpp --rt-backend cpp --log`（支撑到位）。

1. **阶段 0（基线逐位对齐 + 修 Bug）**：三开关全 `false`、`j1` 锁存保持 `0.05/0.50/0.0`、`J2~J6` 为 `0.0`，先验证 `step_2` 无倒退且性能不低于现行基线；
2. **阶段 1（单开 `direct_outbound_phase_sync: true`）**：观察去程 `Ready→pre6d_land` 6 轴同时起动，确认 `<8°/s` 粘滑时长 `< 0.5 s` 且 `J1` 峰速 `>= 20°/s`；
3. **阶段 2（单开 `direct_return_blended_arc: true`）**：观察抓后先纯垂直起拔 `>= 50 mm`（底座 `J1` 不横拽），然后 0 停顿融合弧线回 `Ready`；
4. **阶段 3（对比评估 `j1` 尾窗锁存 `0.12 / 0.78 / 0.060` 及独立 `direct_s6_advance` / 线偏）**：仅在对比录波确认收益且指尖净空充足时逐项固定；
5. **阶段 4（后续独立任务）**：流畅轨迹稳定后，再跑恒速正反转辨识把实测 `J2~J6` 摩擦填入开启。

### 3.3 SWE 交付复用清单硬性要求（`AGENTS.md §1`）

交付说明必须逐条列出复用的现有 C++/Python 资产位置、行号与改动点：[`IkPlannerCore::solveIkChecked / wrapJ6 / fk / densify / checkPointsBatch`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L95-L135)、[`RtLoopCore::j1_friction`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L606-L638)、[`RtStreamFacade.load`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L66-L89)、[`_stream_path / _run_path`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L697-L795)、[`_feasible_lift6d`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L274-L294) 与 [`_apply_jerk_floor`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L762-L791)。
