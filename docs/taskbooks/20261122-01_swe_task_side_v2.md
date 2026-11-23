# SWE 任务书：`--side` 抬角防蹭桌 + 进刀前推防空抓 + S7 关节直推消抖 + 路径收口

- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测：`tests/`）
- **强制 Python 解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（系统 `python3` 无 `numpy`/Pinocchio，严禁混用）
- **前置红线**：遵守 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1（原函数扩展，禁复制，交付列复用清单）、§3（[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 退出码 `0` + 离线单测全绿）、§4（电机安全底线）。
- **严禁触碰**：`utils/safe_exit.py`、`utils/smooth_motion.py`、`utils/arm_planner.py`；严禁在 `--side` 下关闭 `reobserve` 或开启 `plane_correction`。

---

## 一、实测病根与量化依据（`193209..194111` 12 把真机日志 + `194137_exit.npz` 500Hz 波形）

| 编号 | 实测病根 | 真机量化证据 | 对应任务 |
|---|---|---|---|
| **P1** | 底部 3D 打印掌壳蹭桌面 | `prefer_side.tilt_pref=-1.0` 锁死 `tilt=75°`（仰角仅 `15°`），叠加重力下沉 `z_tcp=24.2mm` 与 `pla7_green.STL` `-34mm` 下凸，掌壳底面距桌仅 `~0~3.9mm`；抬角至 `55°~65°`（仰 `25°~35°`）+ `min_base_z_m=0.020` 后掌壳净抬高 **`+19~+27 mm`**，且 RS URDF 在 `0.42~0.64m` 全通 | **T1** |
| **P2** | 横放/远端块擦前棱空抓（`194028`/`194048`） | `pla_left.STL` 原点 `x=0` 在指尖顶点而非平行腹面中心（`-18mm`），`open_axis=long` 沿 `33mm` 薄边 `0mm` 前推导致合爪滑空；且 `opening_pen=0.3` 过弱使 `194048` 放着可行窄边 `short` 去抓宽边 `long` | **T1 + T2** |
| **P3** | S7（`pregrasp→grasp`）推进段明显发抖 | `194137_exit.npz`：① `param` 用 `80mm/55mm·s⁻¹=1.455s` 慢爬使 J1 陷粘滑区（`+0.74°→-0.28°`，`0.636m` 臂端横向摆头 **`11.2 mm`**）；② `move_to_traj` 取 `q_meas` 当起点触发 `blend_start` 前 `0.24s` J1 倒退 `-1.9°/s`、摩擦前馈正负跳变 **`0.51 N·m`**；③ 主线程 `147` 步 CLIK 卡环 **`20.2 ms`** | **T1 + T3** |
| **P4** | 中距 `0.49m` 到 `observe` 后误杀拒抓（`193209`/`193220`） | `observe` 位 `J3=7.7°`（`<10°` 余量），`validate_candidate` 用笛卡尔 20 点检 `path_pre` 首点即死，而 `--side` 实际走关节空间 `_pregrasp_ptp`（离线回放 `2.00s` 全通） | **T4** |
| **P5** | 近距 `r<0.42m` 斜视 `observe` 拧麻花 + PTP 前多余单轴急刹 + `Free-J1` 急停回溯旧起点 | `193633`/`193656` 近距 `35°` `observe_ik_failed`；S3/S5 关节 PTP 前各跑一次单轴 `_j1_lead` 急刹；手推 J1 后未同步 `es.mark_rest` | **T5 + T6** |

---

## 二、分项实施规范（T1～T6，合计约 85 行）

### T1：`config/default.yaml` 参数收口（~15 行）

修改 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 以下键值（保留注释说明实测来源）：
1. `grasp_pipeline.grasp.min_base_z_m`（L184）：`0.017` → **`0.020`**
2. `grasp_pipeline.grasp.descend_lin_vel_m_s`（L219）：`0.055` → **`0.068`**
3. `grasp_pipeline.grasp.descend_min_duration_s`（L226）：`0.95` → **`0.75`**（同步更新契约单测 [test_smooth_descend.py](file:///mnt/rebot/rebotRS/tests/test_smooth_descend.py#L618-L624) 对应断言值 `0.95 -> 0.75`）
4. `attitude_select.side_min_tilt_deg`（L261）：`60.0` → **`55.0`**
5. `attitude_select.param_sweep`（L285-289）：
   ```yaml
   param_sweep:
     tilt_deg: [55.0, 65.0, 5.0]          # 55/60/65°（仰角 25~35°，消除 t75 掌壳擦桌）
     heading_offset_deg: [-15.0, 15.0, 15.0]
     open_axes: [short, long]
     try_inward: false
     pregrasp_offset_m: 0.050             # 对齐示教模板 45mm 量级，缩短侧推行程至 ~0.75s
     forward_push_m: 0.012                # 复用示教 side_long offset_long_m=+12.3mm，指肚对中心
   ```
6. `attitude_select.presets.prefer_side`（L323-335）：
   - `tilt_pref`: `-1.0` → **`-0.35`**
   - `opening_pen`: `0.3` → **`0.90`**（其余权重不变）

---

### T2：进刀水平前推 + `param_sweep` 短预抓取透传（~25 行）

1. **[base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L993-L1038) `_poses_for_rotation`**：
   - 在关键字参数末尾新增 `forward_push_m: float = 0.0`（缺省 `0.0` 保证所有既有调用与竖直路径逐位不变）。
   - 当 `forward_push_m != 0.0` 时，令 `p_g[:2] += tool_x[:2] * float(forward_push_m)`（沿水平进刀方向精确前移 `forward_push_m * sin(tilt)`；`tilt=0` 时 `tool_x[:2]=0` 自动严格为 `0`）。`T_p` 与 `T_m` 照常由平移后的 `p_g` 生成。
2. **[attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L204-L218) `parse_attitude_config` 与 [L572-L620](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L572-L620) `iter_param_candidates`**：
   - `parse_attitude_config` 解析 `param_sweep` 可选字段 `pregrasp_offset_m`（`None` 或 `> 0` 有限浮点数，`bool`/非正/非有限抛 `ValueError`）与 `forward_push_m`（缺省 `0.0`，`>= 0` 有限浮点数，`bool`/负数/非有限抛 `ValueError`）。
   - `iter_param_candidates` 读取 `pre_off = float(spec["pregrasp_offset_m"]) if spec.get("pregrasp_offset_m") is not None else ctx.pregrasp_offset_m` 与 `fwd_push = float(spec.get("forward_push_m") or 0.0)`，传入 `_poses_for_rotation(..., pregrasp_offset_m=pre_off, forward_push_m=fwd_push)` 及 `_candidate_from_pose(..., pregrasp_offset_m=pre_off, pre_min_m=pre_off)`。

---

### T3：S7 推进段复用 `_pregrasp_ptp` 关节直推消抖（~22 行）

1. **[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L460-L570) `_pregrasp_ptp`**：
   - 新增可选参数 `max_line_dev_m: Optional[float] = None`。
   - IK 求解 `qb` 时优先以 `qa` 作种子 `ik_check(T_goal, qa)`，为 `None` 再用 `q_seed`（保证 `pregrasp→grasp` 小步同支连续）。
   - 当 `max_line_dev_m is not None` 时，使用 `controller._model`/`_data`/`_end_frame_id` 对 `pts` 均匀抽样（`>= 15` 点）计算末端位置到线段 `FK(qa)→FK(qb)` 的最大垂直距离 `dev_m`：若 `dev_m > float(max_line_dev_m)`，打印 `[PTP] {label} 直线偏差 {dev_m*1000:.1f}mm 超限——走原 move_to_traj` 并返回 `False`。
2. **[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L882-L957) `_attempt_close` 与 `_execute_grasp`**：
   - 两函数末尾各增关键字参数 `descend_joint_ptp: bool = False`（默认 `False` = 旧行为逐位不变），`_execute_grasp` 透传给首次 `_attempt_close`。
   - `_attempt_close` 在 `_trace_mark(grasp_driver, "descend")` 后：若 `descend_joint_ptp and descend_ease_out_alpha == 0.0`，先调 `_pregrasp_ptp(controller, grasp_driver, pose6d_to_mat4(*grasp6d), nominal_s=dur_grasp, max_joint_vel=max_joint_vel, max_line_dev_m=0.003, label="pregrasp→grasp")`；返回 `True` 则直接进入 `_wait_settle(descend_settle_s)`（跳过 `move_to_traj` + `_wait_motion`），返回 `False` 无缝回退原 `move_to_traj`。
3. **[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2260-L2276) `_execute_grasp` 调用处**：
   - 传入 `descend_joint_ptp=bool(att_scored and att_family in ("oblique", "side") and not args.stop)`。

---

### T4：`0.49 m` 观察位 `path_pre` 校验与关节 PTP 对齐（~8 行）

修改 [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L959-L976) `validate_candidate`：
- 引入 `plan_safe_duration_joint`（同自 `utils.smooth_motion`）。
- 当 `side is not None and cand.family != "top"` 时（即实际执行走 `_pregrasp_ptp` 关节段），`path_pre` 改调 `dur, _info = plan_safe_duration_joint(q_seed, q_pre, nominal_s=nominal_pre_s, max_joint_vel=ctx.max_joint_vel)`；其余情况（`top` 族或非 `--side`）保持原 `plan_safe_duration` 笛卡尔 20 点检查不变；`path_grasp` 保持不变。

---

### T5：距离自适应 `observe` 倾角 + 关节 PTP 前跳过冗余 `J1-lead`（~15 行）

1. **近距自适应 `observe` 倾角**（[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1368-L1473)）：
   - 提取纯辅助函数 `_effective_side_observe_tilt(cfg_tilt_deg: Optional[float], reach_m: float, winner_family: Optional[str] = None) -> Optional[float]`：
     - `cfg_tilt_deg is None` 或 `<= 0` → 原样返回；
     - `winner_family == "top"` 或 `reach_m <= 0.42` → 返回 `0.0`（正上方俯视）；
     - `0.42 < reach_m < 0.52` → 线性插值 `cfg_tilt_deg * (reach_m - 0.42) / 0.10`；
     - `reach_m >= 0.52` → 返回 `float(cfg_tilt_deg)`。
   - `ready` 预规划估算 `obs6d_est` 时传 `reach_m=best_reach_m, winner_family=None`；预规划胜出后，传 `winner_family=_pre_asel.get("family")` 计算实际下发给 `_reobserve` 的 `side_observe_tilt_deg`。
2. **关节 PTP 前跳过单轴 `_j1_lead`**：
   - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1957)：`if (j1lead or {}).get("enabled", False) and not observe_joint_ptp:`（PTP 模式下 6 轴同步完成 J1 转动；若 `_pregrasp_ptp` 返回 `False` 回退 `move_to_traj`，可在回退分支补调 `_j1_lead` 或直接走原笛卡尔）。
   - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1661)：`if (j1lead or {}).get("enabled", False) and pregrasp_j1lead and not pregrasp_joint_ptp:`（同理，仅非 PTP 走单轴预转）。

---

### T6：`Free-J1` 锁紧后同步急停 `rest` 锚点（~5 行）

修改 [teach_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teach_flow.py#L180-L190) `_stiffen_j1_and_update_ready`：
- 在 `_update_ready_cfg_for_j1(...)` 之后、`return override_data, True` 之前，复用 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L760-L762) 同一守卫（懒导入 `get_active as _estop_get` 自 `utils.estop`）：
  ```python
  es = _estop_get()
  th = getattr(controller, "_send_thread", None)
  if es is not None and not (th is not None and th.is_alive()):
      es.mark_rest(controller._q_target)
  ```

---

## 三、验收门禁（交付前必须全部通过）

```bash
# 1. 上游快照与 ALLOWED_LOCAL_MODS 逐字节校验（退出码必须为 0）
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 2. 环境自检
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py

# 3. 既有 + 新增离线单测全绿
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/test_base_frame_grasp.py \
  tests/test_attitude_select.py \
  tests/test_side_observe_pose.py \
  tests/test_side_flag.py \
  tests/test_smooth_descend.py \
  tests/test_j1_lead.py \
  tests/test_radial_scoring.py
```

### 新增离线单测必测项
1. `forward_push_m`：`tilt=0°` 时 `T_g[:3, 3]` 逐位不变；`tilt=60°` 时沿水平进刀方向精确前移 `12 * sin(60°) mm`，`z` 不变。
2. `param_sweep`：`pregrasp_offset_m=0.050` 生成的 `||T_g[:3,3] - T_p[:3,3]|| == 0.050`；非法负值/`bool` 抛 `ValueError`。
3. `descend_joint_ptp`：`descend_joint_ptp=True` 时 `_attempt_close` 走 `_pregrasp_ptp(label="pregrasp→grasp", max_line_dev_m=0.003)` 且不调 `move_to_traj`；直线超差或 IK 失败时自动回退 `move_to_traj`。
4. `0.49m` 回放：`q_seed` 带 `J3=7.7°`（`<10°`）时，`side` 非 `top` 候选不再死于 `path_pre`。
5. `_effective_side_observe_tilt`：`r=0.38->0°`、`r=0.47->17.5°`、`r=0.58->35°`、`winner_family="top"->0°`；`observe_joint_ptp=True` / `pregrasp_joint_ptp=True` 时不触发 `_j1_lead`。
6. `_stiffen_j1_and_update_ready`：锁紧后触发 `es.mark_rest`。

### 交付说明要求
按 `AGENTS.md §1` 列出完整**复用清单**（文件、函数/常量、行号、扩展内容）及修改行号汇总。
