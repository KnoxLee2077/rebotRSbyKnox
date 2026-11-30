# 任务书 20261128-01：闭环放置观察位限位尺子统一、多候选顺位重试与中止状态机修复

> 状态：`🟡 已定稿待执行`（2026-11-28）
> 前序基线：[20261127-06_task_place_multi_yaw_cpp_referee.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261127-06_task_place_multi_yaw_cpp_referee.md)

---

## 0. 前置信息、架构与语言边界裁决及硬红线

### 0.1 仓库与工具环境
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线 commit**：`b50dbd2`（叠加工作区 `20261127-05/06` 放置闭环与离线单测改动）
- **强制 Python 解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作规范链接**：
  - [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)
  - [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)
  - [20261127-06_task_place_multi_yaw_cpp_referee.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261127-06_task_place_multi_yaw_cpp_referee.md)

### 0.2 架构与语言边界裁决
- **0 新增/改动 C++ 代码**：经实读 [smooth_traj_core.cpp#L515-L575](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L515-L575) 与 [grasp_flow.py#L964-L1010](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L964-L1010)、[grasp_flow.py#L1376-L1520](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1376-L1520)、[grasp_flow.py#L1651-L1772](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1651-L1772)，现有 `IkPlannerCore`（`solve_ik_checked`、`plan_blended_lift_return`、`plan_phase_sync_ptp`、`margin_deg`、`task_sv_min`、`check_points_batch`）与 `RtLoopCore` 全部**零改动直接复用**。本次暴露出的问题是典型的 L3 候选评价与 L4 策略编排缺陷（尺子不一致、单点焊死不顺位、状态机未跟踪已回位状态），严格符合 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3「C++ 准入六条」。
- **L0~L5 架构分层与登记**：仅在既有 L3 模块 [place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py)、L4 模块 [place_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py) 与离线测试 [test_pick_and_place.py](file:///mnt/rebot/rebotRS/tests/test_pick_and_place.py) 内修改：
  - 不新增任何 `utils/*.py` 或 `scripts/*.py` 模块；
  - 不新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`；
  - 不修改 `scripts/verify_sources.py` 白名单或任何上游锁定文件；
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 生产默认值**零变更**（`pick_and_place.enabled` 仍保持 `false`）。

### 0.3 严禁触碰清单与默认回退边界
- **抓取端一字节不动**：严禁改动 `grasp_flow.py`、`side_session.py`、`base_frame_grasp.py`、`attitude_candidates.py`、`visual_servo.py`、`continuous_obs.py`、`ordinary_grasp_pipeline.py`、`scripts/main.py`、`cpp_core/`、[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 抓取参数、[test_gripper_safety.py](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py) 及上游锁定快照。
- **电机与机械物理安全底线**：
  - 任意观察、规划、飞渡或下放失败**绝不半空松爪**，必须保持夹持并将未受损停稳状态安全交还 `ready` 或原地刚性保持；
  - 每段运动继续接入 `EStopAbort` + `_estop_ctx` + `_trace_mark`；
  - 严禁放宽任何关节限位裕度低于 `10.0°`（执行段 `plan_blended_lift_return` / `make_controller_ik_check` 硬性要求 `10.0°`），亦严禁改动底板硬下界护栏（`fingertip_floor_drop_m` / `palm_housing_floor_drop_m`）；
  - 严禁在 `select_best_place_plan` 中盲目将 `yaw` 翻转 `180°`（必须保留侧放定向后退走廊遮挡保护）。
- **默认关闭逐位不变**：未启用 `--place` / `--auto-clear` 时完全不进入放置逻辑；非法参数仍在上电前 fail-closed。

---

## 一、现状痛点与量化依据

基于真实失败日志 `Log/stop/20261128-152727_orange_rectangular_block/info.json`（`final_grasp6d=[+0.649, -0.218, +0.034]`, `tilt=65.0°`, `right_tray=(+0.265, -0.303), surface_z=-0.008 m`）及真实 RS URDF C++ `IkPlannerCore` 离线逐位复现，拆出 5 项设计缺陷：

| 编号 | 严重度 | 现状与痛点 | 源码位置与实测量化依据 | 对应任务 |
|---|---|---|---|---|
| **P1** | 🔴 致命 | 观察选位用 **`8°`** 限位裕度，执行直飞与 PTP 硬编码 **`10°`**，两把尺子冲突导致选中必死候选 | [place_flow.py#L257-L260](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L257-L260) 取 `8.0°`，选出 `#0`（`J2=9.70°`）与 `#1`（`J2=9.02°`）；而 [grasp_flow.py#L1007](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1007) 与 [base_frame_grasp.py#L1137](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1137) 硬编码 `10.0°`，触发 `ready_ik:limit J2` + `[PTP] IK 无解`。离线对齐 `10.0°` 复现：82 候选中 17 个合法，前 **`6/6` 个候选**（`#0 J2=14.9°`）`plan_blended_lift_return` 一次性 `ok=True, dz=65 mm` | **T1** |
| **P2** | 🔴 严重 | 观察位仅拿 `#0` 焊死，不顺位重试其余候选；且 IK 评估仅截死前 `28` 个 | [place_flow.py#L327-L335](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L327-L335) 取首解即 `break` 丢弃其余 `81` 个，直飞规划拒绝时臂未动却先退回 `ready`，再用同一必死 `T_observe` 调 PTP；[place_plan.py#L959-L980](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L959-L980) 截断 `n_eval=28`（托盘 `r=0.32 m` 时前 `28` 仅 `2` 个过 IK，其余被 `-6000` 误杀；C++ 跑 `80` 个 `< 8 ms`） | **T1, T2** |
| **P3** | 🟡 漏接 | `observe_carry` 的 PTP 失败后缺少 `move_to_traj` 回退，日志虚报 | `_pregrasp_ptp`（[grasp_flow.py#L1445](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1445)）打印“跳过，走原 move_to_traj”，但 [place_flow.py#L373-L380](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L373-L380) 未像 `transfer`（`L475-L481`）与 `descend`（`L502-L507`）那样调用 `controller.move_to_traj`，直接 `_abort` | **T2** |
| **P4** | 🟡 错乱 | `_abort` 未追踪 `ready` / 高位状态，导致在 `ready` 原地重复起拔回 `ready` | `L360` 已调用 `_safe_return_holding_to_ready` 完成安全回位（实测 `2.25 s`），`L380` 调 `_abort` 时 `holding_at_grasp` 仍为 `True`，触发第二次从 `ready` 强行垂直起拔 80 mm 回 `ready`，报 `acc 4.745535 rad/s^2 > limit` | **T3** |
| **P5** | 🟡 隐患 | 侧放多 `yaw` 候选池截断未优先保留外向分支 | [place_plan.py#L1519-L1579](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1519-L1579) 在 `tilted_retract=True` 时生成 `12` 个分支（含 `6` 个内向倒扣），`pooled[:24]` 仅按视觉分截断，实测 `yaw=120°/150°` 倒扣底座必死 `no_ik`（`44/46` 拒绝），易挤占外向 `-60°/-30°`（一把过 IK）名额 | **T3** |

### 状态机变更对比示意

```text
[现行坏链]
  obs_cands[0] (8° 选出 J2=9.7°)
       │
       ├──▶ blended(10°): ready_ik:limit J2 (机械臂未动，直接放弃其余 81 个候选)
       ▼
  _safe_return_holding_to_ready() ──▶ 机械臂已安全回到 ready ("grasp_low" 未更新!)
       │
       └──▶ ptp(同一必死 obs_cands[0], 10°) ──▶ IK 无解 (无 move_to_traj 兜底)
                 │
                 ▼
            _abort() ──▶ 因 holding_at_grasp==True，再次从 ready 原地起拔 80 mm (acc 4.75 > limit)

[目标新链]
  obs_cands[:80] (统一 >=10° 尺子筛选) ──▶ feasible_obs[:8]
       │
       ├──▶ 阶段 A: 顺位试 blended(cand #0..#7) ──(首个规划成功)──▶ 直飞到位 [arm_state="observe_high"]
       │         ▲ 规划拒绝时臂未动，毫秒级切换下一个候选
       ▼ (全规划失败)
  _safe_return_holding_to_ready() ──▶ [arm_state="ready"]
       │
       └──▶ 阶段 B: 顺位试 PTP(cand #0..#7) ──(全失败)──▶ 顺位试 move_to_traj(cand[:3])
                 │                                            │
                 ├──(任一成功)──▶ [arm_state="observe_high"]  └──(全败)──▶ _abort(): 查 arm_state=="ready"，免重复起拔直接保持持物
```

---

## 二、分项实施规范（`T1..T4`）

### T1：统一 `10°` 限位裕度尺子并扩大观察位 IK 评估深度（`~20 行`）
1. **[place_flow.py#L248-L263](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L248-L263)**：
   - 构建 `cpp_planner` 时，将裕度由 `8.0` 提升并锁定下限至与下游执行链一致的 `10.0°`：
     ```python
     margin_deg = max(
         10.0,
         float(((grasp_cfg or {}).get("ik_candidates") or {}).get("joint_limit_margin_deg") or 10.0),
     )
     ```
   - 保持 `select_best_place_plan` 继续复用该 `cpp_planner` 实例，确保观察位筛选、放置姿态裁决、抓后直飞和 PTP 四段共享同一套 `>= 10.0°` 限位尺度。
2. **[place_plan.py#L957-L982](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L957-L982)**（`solve_place_observe_candidates`）：
   - 将 `n_eval = min(len(out), 28)` 放宽至 `n_eval = min(len(out), 80)`；
   - 保持函数签名、既有参数默认值与排序惩罚项（`-5000.0` / `-6000.0`）语义完全不变，不破坏未传 `q_grasp` 的既有测试行为。

### T2：观察位多候选顺位直飞 + 安全退回 `ready` 后多候选 PTP/`move_to_traj` 回退（`~55 行`）
- 修改范围：[place_flow.py#L324-L381](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L324-L381)
1. **建立多候选列表 `feasible_obs`**：
   - 从 `obs_candidates[:80]` 中收集最多 `8` 个可行观察位 `(cand, q_sol)`：
     - 若 `cand.q_ik is not None`，直接使用；
     - 否则当 `ik_check is not None and q_now is not None` 时调用 `ik_check(cand.T_tcp, q_now)`；
     - 若无 `ik_check`（如轻量单测），沿用 `np.zeros(6, dtype=np.float64)` 占位；
   - 若 `feasible_obs` 为空，保持原契约返回 `_abort("observe_ik_failed", stage="observe_plan")`。
2. **阶段 A（抓后直飞顺位试飞）**：
   - 当 `holding_at_grasp and pcfg.direct_carry_from_grasp` 为真时，顺序遍历 `feasible_obs` 调用 `blended_fn(..., T_cand, ..., q_seed_fallback=q_cand, ...)`；
   - `blended_fn` 规划阶段失败（返回 `None`）时机械臂未移动任何位置，**直接尝试下一候选**；首个返回非 `None` 时立即锁定 `(obs_sel, T_observe, q_observe)`，置 `arm_state = "observe_high"` 并记录命中序号日志 `[Place] 抓后直飞观察位命中候选 #{idx}/{len}`。
3. **阶段 B（退回 `ready` 后多候选 PTP + `move_to_traj` 回退）**：
   - 若阶段 A 未能到达观察位：
     - 先在 `holding_at_grasp` 仍对应低位（`arm_state == "grasp_low"`）时执行 `_safe_return_holding_to_ready`；若退回失败，原样返回 `observe_carry_retreat_failed`（`held_low=True, returned_ready=False`，**严禁调 `ptp_fn` 或松爪**）；
     - 退回 `ready` 成功后立即置 **`arm_state = "ready"`**；
     - 顺位遍历 `feasible_obs` 调用 `ptp_fn(..., cand.T_tcp, ..., phase_sync=True, label=f"place-observe:{zone.name}")`，首个返回 `True` 即锁定 `(obs_sel, T_observe, q_observe)` 并置 `arm_state = "observe_high"`；
     - 若所有候选 PTP 均返回 `False`，再顺位对 `feasible_obs[:3]` 尝试 Cartesian 回退：计算 `dist = norm(cand.T_tcp[:3, 3] - curT[:3, 3])`、`dur = max(nom_obs, dist / float(cl.cartesian_min_lin_vel_m_s))`，调用 `controller.move_to_traj(*mat4_to_pose6d(cand.T_tcp), duration=dur)` 并 `wait_motion_fn(controller, dur)`；任一成功即锁定并置 `arm_state = "observe_high"`；
     - 全部失败才执行 `_abort("observe_carry_failed", stage="observe_carry")`。
   - **既有单测契约校验**：完整保留 `test_observe_carry_fallback_retreats_to_ready_before_ptp_when_holding_low` 全部断言（Case 1 先 `move_ready_g` 再 `ptp(place-observe)`；Case 2 低位退回失败时零 `ptp`、零松爪、`held_low=True`）。

### T3：显式位置状态机消除 `_abort` 重复回位 + 多 `yaw` 外向分支保额（`~35 行`）
1. **L4 显式臂态跟踪（[place_flow.py#L231-L242](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L231-L242) 及各运动节点）**：
   - 引入局部状态变量 `arm_state = "grasp_low" if holding_at_grasp else "ready"`，随运动真实转换：
     - `L356` / `L380` 到达观察位 → `"observe_high"`；
     - `L360` 退回 `ready` 成功 → `"ready"`；
     - `L481` 飞到 `T_pre_place` → `"observe_high"`；
     - `L507` 下放失败、调用 `move_to_traj(*pre6d)` 退回 `pre_place` 失败 → `"place_low"`，成功 → `"observe_high"`；
   - `_abort(reason, stage)` 按 `arm_state` 执行对应安全收口（**全程不松爪**）：
     - `arm_state == "ready"`：记录日志 `已在 ready 安全位，保持当前构型不松爪`，**跳过回位**，返回 `held_low=False, returned_ready=True`；
     - `arm_state == "observe_high"`：直接调用 `move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)` 平滑回 `ready`（不强加 80 mm 垂直起拔，仅当异常时再降级 `_safe_return_holding_to_ready`）；
     - `arm_state in ("grasp_low", "place_low")`：调用 `_safe_return_holding_to_ready`，按返回值填充 `held_low=not ret_ok, returned_ready=ret_ok`。
2. **多 `yaw` 外向分支保额（[place_plan.py#L1519-L1579](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1519-L1579)）**：
   - 在 `analyze_place_depth_multi_yaw` 汇总所有角度 `picked` 候选列表 `pooled` 时，同步追踪每个候选对应的 `outward_dot = _dot_radial(deg)`；
   - 当 `tilted_retract` 为真时，对 `pooled` 按 `(0 if outward_dot >= -0.25 else 1, -(visual_score + 0.08 * w_align * aligned_primary))` 排序后再截断 `[:max_candidates]`（仍返回纯 `list[PlaceSurfaceCandidate]`，不改变 `PlaceSurfaceCandidate` / `PlaceSurfaceDecision` 字段结构）；
   - **保护边界**：仅保护外向分支不被必然 `no_ik` 的内向倒扣分支（`yaw=120°/150°`）挤出 `[:24]` 截断窗口，**绝不在 `select_best_place_plan` 中盲目将 `yaw` 翻转 `180°`**，完整维护 `test_retract_corridor_is_directional_not_symmetric_overblock` 与实测安全准则。

### T4：定向与真实 `152727` 回归单测（`~110 行`）
- 修改范围：[test_pick_and_place.py](file:///mnt/rebot/rebotRS/tests/test_pick_and_place.py)
- 新增 4 组纯离线验证（Mock + 真实 RS URDF，零真机/网络依赖）：
  1. `test_152727_margin_alignment_and_blended_observe_carry`：注入 `152727` 真实 `final_grasp6d`（`tilt=65°`）与 `right_tray=(0.265, -0.303)`、真实 RS URDF `IkPlannerCore`，验证统一 `10°` 尺子下观察位首选 `J2 >= 10°`，且 `plan_blended_lift_return` 一次直飞 `ok=True`、`dz > 0`；
  2. `test_observe_carry_tries_next_candidate_and_move_to_traj_fallback`：验证直飞 `#0` 返回 `None` 时自动顺位命中 `#1`（不调用 `move_ready_g`）；当直飞全失败时先回 `ready` 再顺位试 PTP 命中非零号候选；当 PTP 全失败时降级至 `controller.move_to_traj` 完成飞渡并成功放置；
  3. `test_abort_state_machine_no_duplicate_return_from_ready_and_smooth_from_observe`：分别模拟在 `ready` 态、`observe_high` 态、`grasp_low` 态触发 `_abort`，验证：`ready` 态不重复调用 `_safe_return_holding_to_ready` 且 `returned_ready=True`；`observe_high` 态走平滑 `move_ready_g` 而非 80 mm 起拔；`grasp_low` 态走起拔回位；所有失败分支 `open_count == 0`；
  4. `test_multi_yaw_outward_branch_priority_without_blind_flip`：构造 `tilted_retract=True` 倾斜面点云场景，验证 `analyze_place_depth_multi_yaw` 在 `max_candidates=24` 截断前优先保留 `dot_radial >= -0.25` 的外向分支，同时确认 `select_best_place_plan` 仍严格保持侧放定向后退走廊遮挡保护（不会盲目翻 `180°`）。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（执行完成必跑且全过）
```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS

# 1. 语法编译校验
$PY -m py_compile \
  $ROOT/reference/reBot-DevArm-Grasp/utils/place_plan.py \
  $ROOT/reference/reBot-DevArm-Grasp/utils/place_flow.py \
  $ROOT/tests/test_pick_and_place.py

# 2. 架构分层与脚本布局门禁
$PY -m unittest $ROOT/tests/test_layering.py $ROOT/tests/test_scripts_layout.py -v

# 3. 上游逐字节完整性校验（退出码必须为 0）
$PY $ROOT/scripts/verify_sources.py

# 4. 定向放置 + 夹爪安全单测（含新增 4 组用例，0 skip / 0 fail）
$PY -m pytest $ROOT/tests/test_pick_and_place.py $ROOT/tests/test_gripper_safety.py -q

# 5. 全量回归测试
$PY -m pytest $ROOT/tests/ -q

# 6. 零越界保护断言（输出必须完全为空）
$GIT -C $ROOT diff --stat -- \
  reference/reBot-DevArm-Grasp/cpp_core/ \
  reference/reBot-DevArm-Grasp/utils/grasp_flow.py \
  reference/reBot-DevArm-Grasp/utils/side_session.py \
  reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py \
  reference/reBot-DevArm-Grasp/utils/attitude_candidates.py \
  reference/reBot-DevArm-Grasp/utils/visual_servo.py \
  reference/reBot-DevArm-Grasp/utils/continuous_obs.py \
  reference/reBot-DevArm-Grasp/config/default.yaml
```

### 3.2 分阶段有支撑真机灰度（离线全绿后由操作者现场执行）

| 阶段 | 启动命令与现场条件 | 预期行为与通过判据 |
|---|---|---|
| **Stage A（空托盘单次）** | 有支撑条件下运行 `python scripts/main.py --side --fast --place`（空 `right_tray`，抓桌面木块） | 日志命中 `[Place] 抓后直飞观察位命中候选`（无 `ready_ik:limit J2`、无重复退 `ready` 报 `acc > limit`）；`[Place][Obs]` 与 `[Place][Ref]` 正常输出并平稳轻放退刀回 `ready` |
| **Stage B（带障碍多次）** | 在 `right_tray` 放置 `1~2` 个已占物体，执行单次或多次 `--side --fast --place` | 自动避开既有障碍并在外向多 `yaw` 角度中选通 `IkPlannerCore` 无碰安全放置位，不发生倒扣 `no_ik` 中止 |
| **Stage C（连续清桌）** | 桌面摆 `3` 个木块，运行 `python scripts/main.py --side --fast --auto-clear` | 连续 `3/3` 把安全放入空位；满盘或极端中止时机械臂安全保持不松爪且不重复起拔 |

### 3.3 交付复用清单（执行完成交付时必须按本表填写）

| 复用文件 | 函数 / 常量 | 行号 | 改动说明 |
|---|---|---|---|
| `utils/place_flow.py` | `_execute_closed_loop_place_sequence`、`cpp_planner` 构造、`_abort` | 待执行后回填 | 待执行后回填 |
| `utils/place_plan.py` | `solve_place_observe_candidates`、`analyze_place_depth_multi_yaw` | 待执行后回填 | 待执行后回填 |
| `tests/test_pick_and_place.py` | `TestClosedLoopPlace` | 待执行后回填 | 待执行后回填 |
