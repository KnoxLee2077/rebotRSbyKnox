# 任务书 `20261128-03`：抓后回程 C++ 融合弧叠加加速度修复与远距陡倾角防塌肘奇异保护

## 0. 前置信息、架构裁决与硬红线

### 0.1 仓库与环境基线
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线 commit**：`b50dbd2`（工作区含未提交在役改动；本单严禁覆盖或回滚既有改动）
- **强制解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁使用系统裸 `python3`）
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **C++ 构建命令**（来自 [CMakeLists.txt](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L2-L6)）：
  ```bash
  cmake -S cpp_core -B cpp_core/build -G Ninja \
    -DCMAKE_CXX_COMPILER=$HOME/miniforge3/envs/rebot-ros/bin/g++ \
    -DPython3_EXECUTABLE=$HOME/miniforge3/envs/rebot/bin/python
  cmake --build cpp_core/build -j
  ```
- **协作规范与台账**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)

### 0.2 架构与语言边界裁决
- **不新增 C++ 模块，仅对既有 L1 `cpp_core` 做最小 Bug 修复与向后兼容扩展**：
  - `IkPlannerCore::planBlendedLiftReturn` 已驻留于 L1 [smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L496-L679) 且默认开启（`direct_return_blended_arc: true`），无独立 Python 替代内核。
  - **C++ 侧（L1）** 仅修两处：① 修复 `Step 3a` 叠加区加速度拉伸遗漏 `T_lift` 的硬 Bug；② 在 `LiftReturnConfig` 增加 3 个默认关闭（`0.0`）的起拔奇异缩短字段（`max_lift_j2_inc_deg`、`max_lift_j3_inc_deg`、`sing_min_lift_m`）及 `overlap_stretch_iters`。
  - **Python 侧（L4）** 保留全部配置解析/校验、回程开关透传、`place_flow` 越壁隔离及回退链 `post_grasp_lift` 奇异择短逻辑（全部在 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py) 就地扩展，零新增 `utils/*.py`）。
  - **零触碰范围**：不改 `RtLoopCore`（500 Hz 实时环）、不改 `vision_cloud_core`、不改 `planPhaseSyncPtp` / `planC2Retarget`、不改 `utils/place_flow.py`、不改 `utils/safe_exit.py`。
- **分层登记与依赖方向**：
  - `cpp_core/{include/smooth_traj_core.hpp,src/smooth_traj_core.cpp,src/bindings_traj.cpp}` → **L1**；
  - `utils/grasp_flow.py` → **L4**；
  - `tests/test_cpp_ik_planner_parity.py`、`tests/test_side_flag.py` → **L5**；
  - 全程 `layer(dst) <= layer(src)`，**严禁新增** `tests/test_layering.py::FROZEN_EXCEPTIONS`。

### 0.3 严禁触碰清单、已证伪方案与默认回退边界
1. **严禁触碰清单**：
   - 严禁触碰 `reference/reBotArm_control_py/**`、`cpp_core/src/rt_loop_core.cpp`、`utils/rt_backend.py`、`drivers/robot/grasp_driver.py`、`utils/estop.py`、`utils/safe_exit.py`、`utils/place_flow.py` 与 `provenance/upstream-lock.json` 中除 `config/default.yaml` 外的任何上游锁定文件。
   - 严禁放宽 `planBlendedLiftReturn` 三道硬门禁：Gate 1（`drift_xy_m <= 6.0 mm`、`dip_z_m <= 0.5 mm`）、Gate 2（`gate_limits` 关节限位/单步/分轴限速/`max_acc <= 4.0 rad/s²`）、Gate 3（`gate_clearance` 全路径 `densify(2°)` + `checkPointsBatch` 桌面净空）。
   - 严禁改动既有 `config/default.yaml` 生产数值（`max_joint_vel_rad_s`、`direct_return_vel_scale: 1.75`、`direct_return_lift_min_s: 0.48`、`robot.payload`、`yolo.custom_classes` 等）。
   - 严禁触碰既有测试契约（`tests/test_gripper_safety.py`、`test_blended_lift_return_gates`、`test_visual_servo_and_lift_marks`、`ExecuteGraspLiftTests`）。
2. **本轮仿真已证伪方案（禁止在实现中重加）**：
   - **禁止在融合弧叠加区内做 J3 超前 / J2 滞后分相（`j3_lead_frac`）**：离线仿真实测 `j3_lead_frac=0.08` 与 `0.15` 在 `175348` 工况均破坏 Gate 1 早期水平漂移硬门禁（`drift = 9.2 mm / 6.4 mm > 6.0 mm`），因提前收肘会把尚在桌面附近的 TCP 横向拉偏。
3. **默认回退与 fail-closed 边界**：
   - **默认关闭逐位不变**：`config/default.yaml` 新增开关 `direct_return_sing_guard_enabled: false`；C++ `LiftReturnConfig` 新增奇异阈值默认 `0.0`（关闭）。关闭时：Step 1 探测逻辑、既有已通过轨迹、`place_flow.py` 越壁起拔及回退链 `post_grasp_lift` 与现状 **100% 逐位一致**；仅对原先必挂 `acc > 4.0` 的轨迹触发 `Step 3a` 耦合拉伸修复。
   - **`place_flow.py` 越壁硬下界隔离**：凡调用方显式传入 `min_lift_m`（如托盘围墙高度），奇异缩短保护**严禁激活或低于该 `min_lift_m`**。
   - **非法参数 fail-closed**：`parse_side_mode_config` 与 C++ `bindings_traj.cpp` 对 `NaN/inf`/负值/布尔/`sing_min_lift_m < 0.020 m` 直接抛 `ValueError` / `py::value_error` 拒绝启动或规划。
   - **安全不松爪底线**：若融合弧与回退直抬均失败，保持现有 `held_low=True` 刚性原位保持行为，**绝不半空松爪**；全运动段沿用现有 `EStopAbort` + `_estop_ctx` + `_trace_mark`。

---

## 一、现状痛点与量化依据

### 1.1 实测复盘与痛点总表

| 编号 | 状态 | 现状 / 痛点 | 源码与实测量化依据 | 对应任务 |
|---|---|---|---|---|
| **P1** | 🔴 | **C++ `planBlendedLiftReturn` 在远距陡倾角带因叠加区只拉 `T_fold` 漏拉 `T_lift` 必挂 `acc > 4.0`** | 实测日志 `[Blended] 回程三合一 C++ 规划失败（acc 4.145655 rad/s^2 > limit）——回退原链`（[20261128-175348_normal.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261128-175348_normal.npz) 复现 `4.1616 rad/s²`）。根因：[smooth_traj_core.cpp:558-629](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L558-L629) 在 `fold_start_frac=0.685` 将 `dq_lift`（J3 `+27.7°` 减速负加）与 `dq_fold`（J3 `-77.8°` 起步负加）同号叠加，而 `Step 3a` 循环仅拉 `T_fold`（4 次拉到 `3.47 s` 仍 `4.16 > 4.0`，拉 10 次仍挂）。全工作空间 37 个可解点（`r=0.45..0.64m × tilt=20..60°`）实测 **11 处失败**（5 处 `ACC 4.12~4.16` + 6 处 `lift_ik`，通过率仅 `26/37`）。 | **T1, T5** |
| **P2** | 🔴 | **远距陡倾角硬顶 `60~65 mm` 锁姿直抬把臂推入伸直奇异，直接制造“肘下塌 + 龟速爬行”体感** | `175348`（`r=0.603m`, `tilt=35°`, `J2=145.2°`, `J3=125.8°`）对比同天 `174042`（`1.94 s`, 肘 `0 mm`）与 `175100`（`2.12 s`, 肘 `0 mm`）：回退 [grasp_flow.py:3412-3452](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3412-L3452) 执行 `post_grasp_lift`（`60 mm`）时，为保水平位置与 `pitch=55°` 不变，指令强迫 **J2 往前压 `+4.4°`（`145.2°→149.6°`）、J3 伸直 `+22.4°`（`125.8°→148.2°`）**，肘关节高度从 `280 mm` **实降到 `265 mm`（`-15.3 mm`）**；且末端奇异步进暴涨 `3.4×`（`dq3: 0.64°→2.18°/步`）导致 `plan_safe_duration` 将时长翻倍 `0.80→1.57 s`（实跑 J3 峰速仅 `0.48 rad/s`、TCP 均速 `38 mm/s`），随后在 `-14.4 N·m` 满悬臂处彻底刹停，再经 `ready-fold`（`2.04 s`, `tau_meas[J2]=-17.20 N·m`, `err2=-0.77°`）+ `ready-j1`（`0.70 s`），总回程 **`4.33 s`**（2.2× 慢）。 | **T1, T2, T3, T4** |
| **P3** | 🟡 | **起拔高度在 `45→65 mm` 存在陡峭非线性奇异悬崖，最后 `20 mm` 制造了 `74%` 的塌肘** | 对 `175348` 逐 5 mm 扫描起拔灵敏度：`dz=45 mm` 时 `dJ2=+1.7°, dJ3=+13.9°, 肘降 -5.9 mm`；但硬加最后 `20 mm` 到 `65 mm` 时 `dJ2` 飙至 `+6.4°`、`dJ3` 飙至 `+27.7°`、肘降扩大到 **`-22.4 mm`**。离线仿真证实：仅修耦合拉伸（保留 `65 mm`）虽能过门禁（`2.86 s`），但仍留 `-20.8 mm` 塌肘；加上奇异保护（`dJ2<=2.0°, dJ3<=15.0°, sing_min_lift_m=35 mm`）后，`175348` 选 `dz=45 mm`：**回程 `4.33 s → 2.57 s`（-41%）、塌肘 `-15.3/-22.4 mm → -5.4 mm`、早漂 `1.4 mm <= 6.0 mm`、J2 RNEA 峰矩 `-14.50 N·m`**，全工作空间通过率由 **`26/37 → 35/37`**。 | **T1, T2, T3, T5** |
| **P4** | 🟢 | **电机本体健康度确认（排除硬件欠载假设）** | RS-06 峰值力矩 `36.0 N·m`（`motorbridge` `tmax=36.0`），`175348` 全程 J2 实测峰值 `-17.20 N·m`、跟踪误差最大 `-0.77°`（J3 `+0.29°`），无饱和、无失步、无温升告警。 | 仅作诊断依据 |

### 1.2 回程时序对比示意图

```text
[现状 175348: 4.33s, 塌肘 -15.3mm, 两次刹停]
grasp (r=0.603m, J2=145.2°, J3=125.8°, z_elbow=280mm)
  │  blended FAIL (acc 4.15 > 4.0)
  ▼
  ├── post_grasp_lift (+60mm, 1.59s 龟速 38mm/s) ──→ STOP @ (J2=149.6°, J3=148.2°, z_elbow=265mm)
  │                                                         └─ 肘降 -15.3mm，最远悬臂刹停
  ├── ready-fold (2.04s, J2 零速硬拉 tau=-17.20N·m, err=-0.77°) ──→ STOP
  └── ready-j1   (0.70s) ──→ ready

[修复后 175348 (耦合拉伸 + 奇异保护开): 2.57s (-41%), 塌肘 -5.4mm, 零刹停]
grasp (r=0.603m, J2=145.2°, J3=125.8°, z_elbow=280mm)
  │  Step 1: dz=65/55mm dJ2>2°/dJ3>15° → 自动选 dz=45mm (dJ2=+1.7°, dJ3=+13.9°)
  │  Step 3a: 叠加区耦合拉伸 (T_lift=0.66s, T_fold=2.11s, max|A|=3.69<=4.0, dxy=1.4mm<=6.0)
  ▼
  └── 单段连续融合弧 (2.57s, 零刹停, tau2_rnea=-14.50N·m) ──→ ready
```

---

## 二、分项实施规范（`T1..T5`）

### T1：C++ `planBlendedLiftReturn` 耦合拉伸修复 + 默认关闭的奇异缩短保护（`~45 行`）

- **涉及文件**：
  - [smooth_traj_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L76-L97)
  - [smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L496-L679)
  - [bindings_traj.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_traj.cpp#L81-L140)
- **具体改动**：
  1. **`LiftReturnConfig` 扩展**（[smooth_traj_core.hpp:76-97](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L76-L97)）：保持全部既有字段与默认值不变，在结构体末尾追加 4 个字段：
     ```cpp
     int overlap_stretch_iters = 8;     // Step 3a 叠加区耦合拉伸额外预算（仅 T_fold 单拉仍超限时启用）
     double max_lift_j2_inc_deg = 0.0;  // <=0 关闭；>0 时起拔段限制 dJ2 <= 该值以防大臂前趴塌肘
     double max_lift_j3_inc_deg = 0.0;  // <=0 关闭；>0 时起拔段限制 dJ3 <= 该值以防肘部逼近奇异
     double sing_min_lift_m = 0.035;    // 奇异缩短探测下界（硬下限 >= 0.020 m；仅上述任一阈值 >0 时生效）
     ```
  2. **Step 1 奇异缩短探测**（[smooth_traj_core.cpp:506-537](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L506-L537)）：
     - 定义 `const bool sing_guard = (cfg.max_lift_j2_inc_deg > 0.0 || cfg.max_lift_j3_inc_deg > 0.0);`
     - 若 `!sing_guard`：完全走原有循环（`dz` 从 `probe` 降到 `cfg.min_lift_m`，命中首个全链 IK 合法解即 `break`），**逐位不变**。
     - 若 `sing_guard`：
       - `const double eff_floor = std::min(cfg.min_lift_m, std::max(0.020, cfg.sing_min_lift_m));`
       - 遍历 `dz = probe` 到 `eff_floor`（步长 `cfg.lift_probe_step_m`）：每找到一个全链 IK 合法的 `q_cand`（已令 `q_cand[0] = qa[0]`）：
         - 若 `fallback_q.size() != n` 且 `dz >= cfg.min_lift_m - 1e-9`，记录为 `fallback_q / fallback_dz`；若全程无 `>= cfg.min_lift_m` 解则记录首个合法解作兜底；
         - 计算 `dJ2 = (q_cand[1] - qa[1]) * kRad2Deg`、`dJ3 = (q_cand[2] - qa[2]) * kRad2Deg`；
         - 判定 `sing_ok = (cfg.max_lift_j2_inc_deg <= 0.0 || dJ2 <= cfg.max_lift_j2_inc_deg) && (cfg.max_lift_j3_inc_deg <= 0.0 || dJ3 <= cfg.max_lift_j3_inc_deg)`；
         - 首个满足 `sing_ok` 的 `dz` 即采用并 `break`；若循环结束均未满足，则退用 `fallback_q / fallback_dz`（不把原本可解的轨迹变成失败）。
  3. **Step 3a 叠加区耦合拉伸修复**（[smooth_traj_core.cpp:589-637](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L589-L637)）：
     - 将 `t_arm0`、`calc_t_j10` 与 `gen` 参数化为同时接收 `(double T_l, double T_f)`（内部 `const double t_arm0 = cfg.fold_start_frac * T_l;`）。
     - 先运行原有 `T_fold` 拉伸循环（`0..cfg.fold_stretch_iters`），确保**所有既有已通过用例 `T_lift / T_fold / Q / V / A` 逐位一致**。
     - 若上述循环结束后仍不满足 `capped`（`A.cwiseAbs().maxCoeff() > cfg.max_acc` 或某轴 `V.col(j).cwiseAbs().maxCoeff() > cfg.max_vel[j]`），进入耦合拉伸循环（`0..cfg.overlap_stretch_iters - 1`）：
       - 找出 `A.cwiseAbs()` 最大值所在行 `r_a`（及 `V` 超限轴峰值行 `r_v`）；
       - 若超限峰值行时间 `r * cfg.dt <= T_lift + 1e-6`（位于起拔/叠加窗内），同步令 `T_lift *= cfg.fold_stretch_factor;`；
       - 同时令 `T_fold *= cfg.fold_stretch_factor;`，重新调用 `gen(T_lift, T_fold, Q, V, A)` 并复验 `capped`，满足即 `break`。
     - 结束后用最终的 `T_lift` 重算 `t_arm0 = cfg.fold_start_frac * T_lift`、`t_j10 = calc_t_j10(T_lift, T_fold)` 填入 `res`，随后原样进入 Gate 1/2/3。
  4. **Pybind11 绑定与参数 fail-closed**（[bindings_traj.cpp:81-140](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_traj.cpp#L81-L140)）：
     - 读取可选键 `"overlap_stretch_iters"`（int）、`"max_lift_j2_inc_deg"`、`"max_lift_j3_inc_deg"`、`"sing_min_lift_m"`；
     - 校验：`overlap_stretch_iters < 0`、`!std::isfinite(...)`、`max_lift_j2_inc_deg < 0.0`、`max_lift_j3_inc_deg < 0.0`、或 `(sing_guard && sing_min_lift_m < 0.020)` 时抛出 `py::value_error`。

### T2：Python `grasp_flow.py` 配置校验、C++ 透传与 `place_flow` 越壁隔离（`~35 行`）

- **涉及文件**：
  - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L645-L688)（`parse_side_mode_config`）
  - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1651-L1793)（`_blended_lift_to_pose` / `_move_ready_blended`）
- **具体改动**：
  1. 在 `parse_side_mode_config`（L664-671）就地扩展 4 个键（复用既有 `_bool` 与 `_num` 校验器，非法值/bool/NaN/越界上电前 `ValueError` fail-closed）：
     - `"direct_return_sing_guard_enabled": _bool("direct_return_sing_guard_enabled")`（默认 `False`）
     - `"direct_return_max_lift_j2_inc_deg": _num("direct_return_max_lift_j2_inc_deg", 2.0, 0.0, lo_incl=False, hi=20.0)`
     - `"direct_return_max_lift_j3_inc_deg": _num("direct_return_max_lift_j3_inc_deg", 15.0, 0.0, lo_incl=False, hi=45.0)`
     - `"direct_return_sing_min_lift_m": _num("direct_return_sing_min_lift_m", 0.035, 0.030, hi=0.065)`
  2. 在 `_blended_lift_to_pose`（L1718-1730，**不改函数签名、向后兼容所有既有与 `place_flow.py` 调用方**）：
     - 仅当 `min_lift_m is None`（即普通桌面回 `ready`，**严格排除 `place_flow.py` 显式传入托盘越壁高度 `min_lift_m` 的调用**）且 `bool(reobs.get("direct_return_sing_guard_enabled", False))` 为 `True` 时，向 `lcfg` 注入：
       ```python
       lcfg["max_lift_j2_inc_deg"] = float(reobs.get("direct_return_max_lift_j2_inc_deg", 2.0))
       lcfg["max_lift_j3_inc_deg"] = float(reobs.get("direct_return_max_lift_j3_inc_deg", 15.0))
       lcfg["sing_min_lift_m"] = float(reobs.get("direct_return_sing_min_lift_m", 0.035))
       ```
     - 若配置关闭或 `min_lift_m is not None`，`lcfg` 不写上述 3 键，C++ 走默认行为（逐位不变）。

### T3：回退链 `post_grasp_lift` 奇异择短兜底（`~30 行`）

- **涉及文件**：
  - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3412-L3452)
- **具体改动**：
  - 在 `grasp_flow.py` 抽一个 20 行私有辅助函数 `_select_non_singular_lift6d(ik_check, q_now, cur6d, max_lift_m, *, min_lift_m, max_j2_inc_deg, max_j3_inc_deg, step_m=0.01)`（复用 `_feasible_lift6d` 同一探测语义，不改 `safe_exit._feasible_lift6d` 签名）：
    - 仅当 `direct_return_sing_guard_enabled` 为 `True` 且存在真实 `q_now`（非全零离线假桩）时，对 `_feasible_lift6d` 返回的 `lift6d` 检查 `q_lift = ik_check(pose6d_to_mat4(*lift6d), q_now)` 的 `dJ2 / dJ3`；
    - 若超阈值则从 `max_lift_m - step_m` 向下探至 `min_lift_m`（`direct_return_sing_min_lift_m`），取首个满足 `dJ2 <= max_j2_inc_deg` 且 `dJ3 <= max_j3_inc_deg` 的 `lift6d`；若全部超阈值仍保底返回原 `lift6d`（绝不误报 `held_low=True`）；
    - 当 `direct_return_sing_guard_enabled` 为 `False`（默认）时，完全跳过该辅助调用，直接走原有 `_feasible_lift6d`（保证 `test_side_flag.py:1545` 与 `test_attitude_select.py:536` 零受影响）。

### T4：`config/default.yaml` 配置预埋（默认关）+ `verify_sources.py` 登记（`~20 行`）

- **涉及文件**：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L580-L584)
  - [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L14-L120)
- **具体改动**：
  1. 在 `config/default.yaml` 的 `grasp_pipeline.grasp.reobserve` 段（紧接 `direct_return_lift_min_s: 0.48` 之后）新增 4 项（默认关，零改既有参数）：
     ```yaml
     direct_return_sing_guard_enabled: false   # 20261128-03 灰度开关：远距陡倾角回程防奇异塌肘起拔择短（false=逐位旧行为）
     direct_return_max_lift_j2_inc_deg: 2.0    # 起拔段允许的 J2 向前下压上限 (deg)
     direct_return_max_lift_j3_inc_deg: 15.0   # 起拔段允许的 J3 伸直增量上限 (deg)
     direct_return_sing_min_lift_m: 0.035      # 奇异缩短起拔下界 (m, 硬下限>=0.030m；不覆盖 place_flow 显式 min_lift_m)
     ```
  2. 在 `scripts/verify_sources.py` 的 `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 中 `config/default.yaml` 注释块追加 `20261128-03` 变更原因与回退边界说明。

### T5：离线回归单测补齐（`~110 行`）

- **涉及文件**：
  - [test_cpp_ik_planner_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py#L586-L643)
  - [test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py#L1522-L1547)
- **必加用例（纯离线，零真机依赖）**：
  1. `test_blended_lift_return_175348_coupled_stretch_and_sing_guard`（[test_cpp_ik_planner_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py)）：
     - 精确固化 `175348` 实测起抓关节角 `qa = deg([37.1, 145.2, 125.8, -39.3, 16.5, 25.0])` 与 `ready_pose`；
     - 断言默认配置（`max_lift_j2_inc_deg=0, max_lift_j3_inc_deg=0`）：`ok=True`（原必挂 `acc 4.16 > 4.0`）、`dz_lift_m >= 0.065 - 1e-9`、`max|A| <= 4.05`、早漂 `<= 6.0 mm`、无中段停顿；
     - 断言开启奇异保护（`max_lift_j2_inc_deg=2.0, max_lift_j3_inc_deg=15.0, sing_min_lift_m=0.035`）：`ok=True`、`0.035 <= dz_lift_m <= 0.050`、`dJ2 <= 2.0°`、`dJ3 <= 15.0°`、肘关节最大下沉 `< 8.0 mm`（原 `-22.4 mm`）、`max|A| <= 4.05`、早漂 `<= 6.0 mm`。
  2. `test_blended_lift_return_far_steep_diagonal_recovery`（[test_cpp_ik_planner_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py)）：
     - 覆盖原全败的 5 个远距陡倾角点（`r=0.50@t20`, `0.58@t30`, `0.60@t35`, `0.62@t35`, `0.64@t40`），断言开启耦合拉伸后 **5/5 `ok=True`** 且 `max|A| <= 4.05`、早漂 `<= 6.0 mm`。
  3. `test_blended_lift_return_sing_guard_validation_fail_closed`（[test_cpp_ik_planner_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py)）：
     - 负阈值、`NaN`、`sing_min_lift_m=0.01`（`< 0.02`）与 `overlap_stretch_iters=-1` 均抛 `ValueError`。
  4. `test_blended_lift_to_pose_respects_explicit_min_lift_over_sing_guard`（[test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py)）：
     - 验证配置开启 `direct_return_sing_guard_enabled=True` 时：① `_move_ready_blended`（`min_lift_m=None`）透传 3 个奇异保护键；② `place_flow` 风格显式传入 `min_lift_m=0.060` 时 **不透传** 奇异缩短键，保护托盘越壁高度。
  5. `test_parse_side_mode_return_sing_guard_and_fallback_lift`（[test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py)）：
     - 验证 `parse_side_mode_config` 对 4 个新键的默认值、合法值与非法值（`bool`/负数/越界 `sing_min_lift_m < 0.030`）fail-closed；
     - 验证 `post_grasp_lift` 回退在开关关闭时保持原 `lift6d` 逐位不变，开启时能从奇异 `60 mm` 自动退选不塌肘的 `40 mm`（且全部超限时保底返回原 `lift6d` 绝不误报 `held_low`）。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（全部必过，零真机依赖）

在 `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` 下依次执行：

```bash
# 1. C++ 编译
cmake -S cpp_core -B cpp_core/build -G Ninja \
  -DCMAKE_CXX_COMPILER=$HOME/miniforge3/envs/rebot-ros/bin/g++ \
  -DPython3_EXECUTABLE=$HOME/miniforge3/envs/rebot/bin/python && \
cmake --build cpp_core/build -j

# 2. 语法校验
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  utils/grasp_flow.py \
  ../../tests/test_cpp_ik_planner_parity.py \
  ../../tests/test_side_flag.py

# 3. 架构分层 + 脚本布局 + 上游完整性门禁（退出码必须为 0）
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python -m unittest tests/test_layering.py tests/test_scripts_layout.py && \
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 4. 定向 pytest + 离线轨迹回放脚本
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  tests/test_cpp_ik_planner_parity.py \
  tests/test_side_flag.py \
  tests/test_attitude_select.py \
  tests/test_pick_and_place.py \
  tests/test_fused_launch.py \
  tests/test_gripper_safety.py && \
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/checks/smooth_traj_cpp_offline_check.py

# 5. 全量离线回归 + 严禁触碰清单审计
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/ && \
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS diff --stat -- \
  reference/reBotArm_control_py/ \
  reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp \
  reference/reBot-DevArm-Grasp/utils/place_flow.py \
  reference/reBot-DevArm-Grasp/utils/safe_exit.py
```

**逐条必过断言**：
- `cmake --build` 零错误零新增告警；
- `test_layering.py`、`test_scripts_layout.py` 全绿且 `FROZEN_EXCEPTIONS` 无新增；
- `verify_sources.py` 退出码 `0`（10/10 上游快照校验通过）；
- `test_cpp_ik_planner_parity.py` 含 `175348` 与 5 点斜带新增用例全绿、`smooth_traj_cpp_offline_check.py` 输出 `SMOOTH TRAJ CPP CHECK PASS`；
- `test_gripper_safety.py` 与全量 `pytest tests/` 零失败；
- 严禁触碰文件 `git diff --stat` 为空（不含本单之外的既有时序改动）。

### 3.2 分阶段有支撑真机灰度验证（仅离线门禁全绿后由操作员在硬件支撑在位条件下执行）

| 阶段 | 启动命令与配置 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（默认态：仅启用 C++ 耦合拉伸修复，`sing_guard=false`）** | `/home/knox/miniforge3/envs/rebot/bin/python scripts/main.py --log` | 独立支撑在位、硬件急停 `Ctrl+Space` 就绪；将黄色长方块放于 `r≈0.58~0.61 m`（复现 `175348` 同方位）连抓 3 把 | ① 终端不再打印 `[Blended] 回程三合一 C++ 规划失败（acc ... > limit）`，稳定输出 `[Blended] 回程三合一 垂直起拔 65 mm + 融合轨迹 ... 完成`；② 回程无停顿、耗时由 `4.33 s` 降至 `~2.8 s`；③ 录波 `max|err_deg[J2]| < 1.2°`、`tau_meas[J2]` 无异常尖峰 |
| **Stage B（开启奇异保护灰度：`sing_guard=true`）** | 临时将 `config/default.yaml` 中 `direct_return_sing_guard_enabled` 置 `true` 后跑 `scripts/main.py --log` | 同上，覆盖近距（`r≈0.45 m`）、中距（`0.52 m`）、远距陡倾角（`0.60 m`）各 3 把 | ① 近/中距仍起拔 `65 mm` 零变化；② 远距 `0.60 m` 自动起拔 `45 mm` 后流畅收肘，肉眼无明显塌肘与龟速爬行，总回程压至 `~2.5~2.6 s`；③ 录波 `post_grasp` 阶段无碰桌、无擦邻块、J2 峰值力矩低于基线 |
| **Stage C（交叉放物回归）** | `scripts/main.py --place --log` | 托盘围墙 `35 mm` 在位，于远距区抓放 2 把 | ① 携物飞向托盘起拔高度严格遵守 `place_flow` 越壁 `min_lift_m`（绝不擦托盘围墙）；② 放物后回 `ready` 零异常；审阅录波后由用户决定是否将 `direct_return_sing_guard_enabled` 默认切为 `true` |

### 3.3 交付复用清单要求
执行交付时必须在总结中附下表，明确每项复用的文件、函数/常量、行号与改动说明：

| 复用资产 | 文件路径与行号 | 复用方式与改动说明 |
|---|---|---|
| `LiftReturnConfig` / `planBlendedLiftReturn` | `cpp_core/include/smooth_traj_core.hpp:76-97`、`cpp_core/src/smooth_traj_core.cpp:496-679` | 原结构追加 4 个向后兼容字段；原 `Step 3a` 补齐 `T_lift+T_fold` 耦合拉伸、原 `Step 1` 补可选奇异择短 |
| `plan_blended_lift_return` 绑定 | `cpp_core/src/bindings_traj.cpp:81-140` | 原 pybind11 lambda 扩展 4 个可选键与 `py::value_error` 校验 |
| `parse_side_mode_config` | `utils/grasp_flow.py:645-688` | 原解析器复用 `_bool`/`_num` 扩展 4 个配置键与 fail-closed 校验 |
| `_blended_lift_to_pose` / `post_grasp_lift` | `utils/grasp_flow.py:1651-1793, 3412-3452` | 原入口零改签名，按 `min_lift_m is None` 隔离 `place_flow` 并加回退兜底 |
| `ALLOWED_LOCAL_MODS` / 现有单测夹具 | `scripts/verify_sources.py`、`tests/test_cpp_ik_planner_parity.py`、`tests/test_side_flag.py` | 原表/原测试类扩展，零删改既有门禁 |
