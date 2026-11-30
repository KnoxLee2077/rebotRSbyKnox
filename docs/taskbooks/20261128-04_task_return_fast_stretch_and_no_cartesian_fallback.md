# 任务书 `20261128-04`（简版）：抓后回程定向拉伸提速与堵死小 `ΔJ1` 慢笛卡尔回退

## 0. 前置信息、架构裁决与硬红线

- **仓库根 / 主开发目录**：`/mnt/rebot/rebotRS` / `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`（基线 `b50dbd2` + 已落地 `20261128-03`）
- **强制解释器 / Git**：`/home/knox/miniforge3/envs/rebot/bin/python`；`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **C++ 构建命令**：
  ```bash
  cmake -S cpp_core -B cpp_core/build -G Ninja \
    -DCMAKE_CXX_COMPILER=$HOME/miniforge3/envs/rebot-ros/bin/g++ \
    -DPython3_EXECUTABLE=$HOME/miniforge3/envs/rebot/bin/python && \
  cmake --build cpp_core/build -j
  ```
- **架构与语言边界裁决**：零新增 C++ 模块与 `utils/` 文件。L1 仅优化 [smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L654-L688) 内部 `Step 3a` 拉伸求解（不改 `.hpp` / `bindings_traj.cpp` 接口）；L4 仅在 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L534-L561) 与 [L1901-L2062](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1901-L2062) 增加默认关闭的小 `ΔJ1` 单段关节快回。严禁新增 `FROZEN_EXCEPTIONS`。
- **严禁触碰与默认回退边界**：
  - 严禁触碰 `reference/reBotArm_control_py/**`、`cpp_core/src/rt_loop_core.cpp`、`cpp_core/src/bindings_traj.cpp`、`utils/place_flow.py`、`utils/safe_exit.py`、`utils/estop.py`；
  - 严禁放宽 Gate 1/2/3（`drift_xy<=6mm`、`dip_z<=0.5mm`、`max_acc<=4.0`、`gate_clearance`）；
  - `config/default.yaml` 新增 `j1_lead.joint_fold_when_small_j1: false`（默认关闭，保护 [test_j1_lead.py:599-606](file:///mnt/rebot/rebotRS/tests/test_j1_lead.py#L599-L606) `test_staged_below_min_delta_falls_back` 既有契约）；非法非 bool 值启动 `ValueError` fail-closed；规划/间隙失败仍安全回退或原位刚性保持，绝不半空松爪。

---

## 一、核查痛点与量化依据

| 编号 | 状态 | 现状痛点 | 源码与实测仿真依据 | 对应任务 |
|---|---|---|---|---|
| **P1** | 🔴 | **C++ `Step 3a` 先死磕 4 次 `T_fold` 单拉且耦合拉伸无条件拉长 `T_fold`，造成明显倒退变慢** | 实跑 `20261128-03` 新编 `.so`：[smooth_traj_core.cpp:660-687](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L660-L687) 在 `r=0.60m, t35`（`guard=ON`, `dz=55mm`）因 `T_fold` 单拉 4 次（`1.75×`）勉强过线，耗时从 `2.46 s` **倒退到 `3.36 s`（+0.90 s）**；在 `175348`（`guard=ON`）因无条件同拉 `T_fold` 耗时 `2.64 s`。改为“定向窗口拉伸 + 择最短总时长”后离线实测：**`r=0.60@t35` `3.36→2.13 s`（-1.23 s）、`r=0.55@t30` `2.70→1.96 s`（-0.74 s）、`r=0.62@t40` `2.66→2.15 s`（-0.51 s）、`175348` `2.64→2.38 s`（`amax=3.52`, 早漂 `1.4 mm <= 6.0 mm`）**。 | **T1, T4** |
| **P2** | 🔴 | **回退 `_move_ready_staged` 在 `\|ΔJ1\| < 3°` 时直接退回慢速笛卡尔 `_move_ready`** | [grasp_flow.py:1936-1938](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1936-L1938) `if abs(dq1) < math.radians(min_delta_deg): return False` → [L1898](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1898) 跌进旧笛卡尔 `_move_ready()`。当最外沿（如 `r=0.62@t30`）触发回退且物体在 `ready` 正前方时，会放弃 `1.5×` 关节空间快收而退入易被奇异拖成 `5~10 s` 的笛卡尔直线回位。 | **T2, T3, T4** |

---

## 二、分项实施规范（`T1..T4`）

### T1：C++ `planBlendedLiftReturn` `Step 3a` 定向窗口拉伸择短（`~35 行`）
- **文件**：[smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L654-L697)
- **改动**：
  1. 先评估初始 `(T_l0, T_f0)`：若已满足 `caps_ok(V, A)` 直接采用（对所有无超限常规轨迹 **100% 逐位不变**）。
  2. 若初始超限，同时评估两条候选并取 **总时长 `T_total` 更短** 的合法解：
     - **候选 A（原 `T_fold` 单拉）**：沿用 `0..cfg.fold_stretch_iters`（系数 `cfg.fold_stretch_factor`）；
     - **候选 B（定向窗口拉伸）**：从 `(T_l0, T_f0)` 出发，至多 `std::max(cfg.overlap_stretch_iters, 12)` 轮，细步系数 `1.10`：若峰值 `|A| > max_acc` 位于 `t <= T_l + 1e-6` 或某轴超速峰位于 `t <= T_l + 1e-6`，**仅拉伸 `T_l *= 1.10`**（不白拉 `T_f`）；否则**仅拉伸 `T_f *= 1.10`**，命中 `caps_ok` 即停。
  3. 取两者中 `T_total` 更小者作为主轨迹进入 Gate 1/2/3；若最优解意外被 Gate 1/2/3 拒批且另一候选合法，自动回落另一候选再过一次 Gate 1/2/3（零新增失败风险）。

### T2：Python `_move_ready_staged` 增加小 `ΔJ1` 单段关节快回（`~35 行`）
- **文件**：[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L534-L561)（`parse_j1lead_config`）、[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1901-L2062)（`_move_ready_staged`）
- **改动**：
  1. `parse_j1lead_config` 接受可选布尔键 `joint_fold_when_small_j1`（缺省 `False`，非 bool 抛 `ValueError` fail-closed）。
  2. `_move_ready_staged`（L1936-1938）：当 `abs(dq1) < math.radians(min_delta_deg)` 时：
     - 若 `not bool(jl.get("joint_fold_when_small_j1", False))`：保持原 `return False`（兼容 `test_staged_below_min_delta_falls_back`）；
     - 若为 `True`：检查 `adq_all = max(|q_ready - qa|)`，若 `adq_all <= 1e-6` 返回 `False`；否则直接复用 `_checked_leg(qa, q_ready, T1, "[ready-direct-joint]", ...)`（沿用 `fold_vel_scale` 1.5×、`max_acc`、急动度下限、`verify_traj` + `_home_leg_clearance` + `wd` 看门狗 + `es.mark_rest`），一步关节空间快回 `ready`，失败仍安全回退 `_move_ready`，`EStopAbort` 照常上抛。

### T3：`config/default.yaml` 预埋（默认关）+ `verify_sources.py` 登记（`~8 行`）
- **文件**：[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L596-L603)、[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L230-L242)
- **改动**：`j1_lead` 下追加 `joint_fold_when_small_j1: false`（不改其他参数）；`verify_sources.py::ALLOWED_LOCAL_MODS` 补 `20261128-04` 注释。

### T4：离线回归单测（`~55 行`）
- **文件**：[test_cpp_ik_planner_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py)、[test_j1_lead.py](file:///mnt/rebot/rebotRS/tests/test_j1_lead.py)
- **必加用例**：
  1. `test_blended_lift_return_targeted_stretch_faster`：断言 `r=0.60, t35`（`guard=ON`）`ok=True` 且 `duration_s <= 2.30 s`（消灭 `3.36 s` 倒退）、`175348`（`guard=ON`）`duration_s <= 2.45 s`、`max|A| <= 4.05`、早漂 `<= 6.0 mm`。
  2. `test_staged_small_j1_direct_joint_fold_and_legacy_compat`：验证 `joint_fold_when_small_j1=False`（默认）仍走原 `_move_ready`；设为 `True` 且 `|ΔJ1|<3°`、`ΔJ2=40°` 时走单段 `"[ready-direct-joint]"` 不调 `_move_ready` 且完成 `verify_traj` + clearance + `mark_rest`；非法非 bool 配置抛 `ValueError`。

---

## 三、验收门禁与真机灰度

### 3.1 离线自动化门禁
```bash
cd /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp && \
cmake -S cpp_core -B cpp_core/build -G Ninja \
  -DCMAKE_CXX_COMPILER=$HOME/miniforge3/envs/rebot-ros/bin/g++ \
  -DPython3_EXECUTABLE=$HOME/miniforge3/envs/rebot/bin/python && \
cmake --build cpp_core/build -j && \
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile utils/grasp_flow.py ../../tests/test_cpp_ik_planner_parity.py ../../tests/test_j1_lead.py && \
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python -m unittest tests/test_layering.py tests/test_scripts_layout.py && \
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py && \
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/test_cpp_ik_planner_parity.py tests/test_j1_lead.py tests/test_side_flag.py tests/test_pick_and_place.py tests/test_gripper_safety.py && \
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/checks/smooth_traj_cpp_offline_check.py && \
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/
```
必过断言：构建 0 错误、`verify_sources.py` 退出码 `0`、`smooth_traj_cpp_offline_check.py` `PASS`、全量 `pytest` 全绿、严禁触碰文件 `git diff --stat` 为空。

### 3.2 分阶段有支撑真机灰度

| 阶段 | 配置与启动 | 验收判据 |
|---|---|---|
| **Stage A（默认态）** | `python scripts/main.py --log`（独立支撑 + `Ctrl+Space` 就绪） | 远距 `r≈0.58~0.61 m` 连抓 3 把，融合弧无回退且耗时压至 `~2.4~2.7 s` |
| **Stage B（双开关开启）** | 临时开 `direct_return_sing_guard_enabled: true` + `j1_lead.joint_fold_when_small_j1: true` | 近/中/远（含 `ready` 正前方 `|ΔJ1|<3°`）各 3 把：远距自动择短不塌肘、`~2.1~2.4 s` 一把快回；确认录波正常后再由用户决定默认开启 |

### 3.3 交付复用清单要求
交付时附复用表，覆盖 `smooth_traj_core.cpp:654-697`、`grasp_flow.py:534-561, 1901-2062`、`default.yaml:596-603`、`verify_sources.py` 及既有测试类。
