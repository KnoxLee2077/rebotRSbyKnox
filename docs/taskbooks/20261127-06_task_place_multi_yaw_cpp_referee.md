# 任务书 20261127-06：纯放置端抗噪平面多 yaw 空位感知与 C++ 运动学联合裁判

---

## 0. 前置信息、架构与语言边界裁决及硬红线

### 基本信息表

| 项目 | 规范值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 专用 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（禁止使用系统裸 `python3`） |
| 专用 Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 基线 Commit | `b50dbd2`（`feat/cpp-rt-core`，含当前工作区 `20261127-05` Pick-and-Place 与初版闭环改动） |
| 协作与架构规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |

### 架构与语言边界裁决

经实读 [cpp_core/include/ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L102-L160)、[cpp_core/src/bindings_planner.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_planner.cpp#L58-L174) 与 [cpp_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/__init__.py#L109-L129)，现成 C++ 核心已原生提供本单所需的全部运动学与轨迹能力：
- `cpp_core.build_planner(controller, margin_rad)` 构建 `IkPlannerCore`（`0` C++ 修改即可复用）：
  - `solve_ik_checked(T, q_seed, margin_rad)`、`solve_ik_all(...)`、`margin_deg(q)`、`task_sv_min(q)`、`wrap_j6(q, ref)`、`fk(q)`；
  - `check_points_batch(qs, finger_pts, housing_pts, body_frames, T_he, ("plane", n, d))`：原生支持倾斜桌面 `n·p + d = 0`（见 [bindings_planner.cpp:102-108](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_planner.cpp#L102-L108)），配合 [ik_geometry.py:343-358](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_geometry.py#L343-L358) 的 `FingerGeom.points_local()` 与 [arm_planner.py:82-89](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L82-L89) 的 `housing_local` / `("link5", "link6")` 即可批量校验指尖/机身/相机离桌间隙；
  - `plan_blended_lift_return`、`plan_phase_sync_ptp`（由 `grasp_flow._blended_lift_to_pose` 与 `_pregrasp_ptp` 调用）。
- 视觉 `vision_cloud_core` 与 `base_frame_grasp.flying_pixels` / `_points_m` 现成可用。

**裁决**：本任务书 **0 新增 C++ 代码**，全部新逻辑严格落在：
- **L3 规划与感知层**：[place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py)（只导入 L0/L1/L3 及 `stdlib/numpy/cv2`，严禁导入 L2/L4）；
- **L4 流程编排层**：[place_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py)（状态机调度、C++ 规划器实例化、`ops` 透传兼容）；
- 严格满足 `layer(dst) <= layer(src)`，不新增 [test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L41-L59) 中的 `FROZEN_EXCEPTIONS`。

### 严禁触碰清单与默认回退边界

1. **抓取端一字节不动**：严禁修改 `grasp_flow.py`、`side_session.py`、`base_frame_grasp.py`、`attitude_candidates.py`、`visual_servo.py`、`continuous_obs.py`、`ordinary_grasp.py`，以及 `config/default.yaml` 中除 `pick_and_place.closed_loop` 以外的任何抓取参数和 `yolo.custom_classes`。
2. **C++ 与上游安全红线**：
   - `reference/reBot-DevArm-Grasp/cpp_core/` 保持零改动；
   - 严禁触碰 `tests/test_gripper_safety.py` 与 `provenance/upstream-lock.json` 锁定的 10 个上游快照；
   - 严禁恢复已证伪的 `J1` 积分摩擦 `tau_i` / `fs_assist_nm` 或开启 `side_observe_azimuth_blend != 0`；
   - 严禁在 `_monitor_tick` 回退 `get_positions()` 伪造 `0.0`。
3. **默认关闭、Fail-Closed 与防粘滑红线**：
   - `config/default.yaml` 中 `pick_and_place.enabled` 保持 `false`（未显式开启 `--place` / `--auto-clear` 时逐位零影响）；
   - 任何非法配置在启动阶段即抛出 `ValueError`；
   - 深度帧无效、无可行空位、C++ 运动学裁判全拒、或任何转移/下放失败时 **严禁半空松爪**，必须携物安全退回 `ready` 或原地刚性保持；
   - 除 `place_observe` 稳拍帧与松爪前极短停稳外，全程禁止 2 秒级低速慢爬，移动线速度下限保持 `>= 0.10~0.12 m/s`。

---

## 一、现状痛点与量化依据

| 编号 | 现状与痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | **真实空桌被误判 `no_free_slot`**（`19:52~19:55` 两把实测抓取成功后均无法放下） | 用 `Log/stop/20261127-195242_orange_rectangular_block/depth_mm.png`（`848×480`）真实空桌区域离线回放 `analyze_place_depth`：`tilt=65°` 与 `tilt=0°` 均返回 `False no_free_slot (cov=0.66, occ=0.16, cands=0)`。真实空桌点云 `p05=-9.9 mm, p50=+7.0 mm, p95=+33.0 mm`（存在毛刺飞点与 `~2.7°` 桌面倾角），而 [place_plan.py:976](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L976) 用单点 `np.maximum.at` 取每格最大 Z 且 [place_plan.py:1089-1097](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1089-L1097) 死卡 `local_range <= 6 mm` | **T1** |
| **P2** | **侧放核过度膨胀撑爆 ROI** | 实抓积木 `jaw_width_m=0.0394 m`、`object_length_m=0.0725 m`、`tilt=65°`，叠加 `PALM_HOUSING_BACK_X_M=0.083, HALF_Y=0.0125, HALF_Z=0.034`，[place_plan.py:1037-1059](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1037-L1059) 构造出 `199.8 mm × 105.4 mm`（`u=[-150.6, +49.2] mm`）刚性包络核塞进直径 `220 mm`（`roi_radius_m=0.11`）圆内，边缘略缺测即判 `0` 候选 | **T1** |
| **P3** | **单一固定方向，无法按空位几何调角度也未过运动学联合择优** | 现行 `analyze_place_depth` 只按单个 `open_xy_m` 方向查矩形核；当该方向旁边有已放积木挡住张爪侧时无法自动切换 `90°` 或 `30°/60°` 插空，也没有结合物体坐标系 $R_{\text{obj}}^{\text{tcp}}$ 与 C++ `IkPlannerCore` 对手腕扭转、关节余量、奇异度与倾斜桌面净空联合择优 | **T1, T2** |
| **P4** | **直飞观察位大回缩耗时 `3.93 s`，且正上方 `P` 键教示测不到 `surface_z_m`** | `Log/trace/20261127-195342_exit.npz` 实测 `place_observe_carry_blended` 从 `(+0.631,-0.236,+0.035)` 收回 `(+0.156,-0.112,+0.246)`，`J2` 从 `149.3°` 甩回 `10.3°`（`ΔJ2=139°`，耗时 `3.93 s`）；`19:55:30` 保存的 `config/place_zones.json` 中 `surface_z_m=null`（腕部相机光轴相对 TCP `+X` 前倾约 `31°`，正上方悬停时中心落在视野外） | **T2, T3** |

### 目标架构与五步执行流程

```text
[抓取链闭爪完成 → 透传 final_grasp6d / live_table_z_m / 物体尺寸]  ◀── 抓取链零改动
        │
        ▼
Step 1. 物体相对夹爪姿态重建 + 行程感知观察位选型（L3, < 5 ms）
        • extract_object_in_tcp_rotation(final_grasp6d) -> R_obj_in_tcp（不改抓取）
        • solve_place_observe_candidates(..., q_grasp=...) -> 兼顾避遮挡与 |q_obs - q_grasp| 行程
        │
        ▼
Step 2. 抓后 C++ 融合直飞 place_observe 稳拍 1 帧深度图（L4, 唯一停顿稳拍点）
        • _blended_lift_to_pose -> _wait_arm_still -> _read_latest_wrist_frame
        │
        ▼
Step 3. 抗噪局部平面拟合 + 两层包络 + 多 yaw 深度空位搜索（L3, ~15 ms）
        • 格内中位/P75 高度 + 低分位拟合倾斜平面 n·p + d = 0（吃掉 ~2.7° 桌面倾角）
        • 硬占地核（物体+指厚+margin）与软净空核（张爪两侧+退刀走廊）解耦
        • 扫描 yaw：优先 [0°, 90°]，扩展 [30°, 60°, 120°, 150°] → Top 12~24 视觉候选
        │
        ▼
Step 4. 现成 C++ IkPlannerCore 批量运动学裁判 + 联合打分（L3/L4, ~15~25 ms）
        • 对每个 (x, y, yaw) 及其 +180° 等价角：R_tcp = R_obj_place(yaw, n) · R_obj_in_tcp^T
        • 调 IkPlannerCore：solve_ik_checked / margin_deg / task_sv_min / wrap_j6
        • 调 check_points_batch(..., ("plane", n, d)) 批检倾斜桌面指尖/机身/相机净空
        • 视觉净空对齐分 + 手腕扭转/关节余量/奇异/行程联合打分 → 赢家或 Fail-Closed 退回 ready
        │
        ▼
Step 5. 无粘滑 PTP 下放（55~60 mm）→ 短停轻放 → 侧放退刀 → C++ 弧线回 ready（L4）
```

---

## 二、分项实施规范（`T1..T5`）

### T1：抗噪局部倾斜平面高度图、两层净空核与多 `yaw` 空位几何搜索（`~130 行`）

- **目标文件**：[place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py)（扩展 `PlaceSurfaceCandidate`、`PlaceSurfaceDecision`、`analyze_place_depth`，新增 `analyze_place_depth_multi_yaw`）
- **具体规范**：
  1. **抗噪栅格高度聚合**：将 [place_plan.py:973-977](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L973-L977) 的单点 `np.maximum.at` 改为按栅格单元聚合分位数（取格内点 `cell_height_quantile=0.75` 或中位数），消除单个深度毛刺抬高整格的误杀。
  2. **局部倾斜桌面平面拟合**：在 ROI 已知栅格中取低分位带（`<= zlo + 0.012 m`）的 3D 点，通过 SVD/最小二乘拟合局部支撑平面 $\hat{n}\cdot p + d = 0$（强制 $n_z > 0$ 且倾角超过物理合理阈值如 `12°` 时回退水平面 $n=(0,0,1)$）；在 `PlaceSurfaceDecision` 新增向后兼容字段 `plane_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)`、`plane_d: float = 0.0`、`plane_tilt_deg: float = 0.0` 及 `plane_z_at(x, y)` 辅助方法。
  3. **残差判定障碍与平整度**：用栅格相对拟合平面的残差 $\Delta H = H(x,y) - z_{\text{plane}}(x,y)$ 判定障碍（`> obstacle_height_m`）与局部平整度（改用窗口内稳健极差/去单点离群极差，默认 `flatness_max_range_m=0.012`），消除 `~2.7°` 桌面倾角导致的虚假高度差。
  4. **拆解两层包络核**：
     - **硬占地核**：仅包含 `obj_len + 2*object_margin_m` 与 `jaw_w + 2*fht + 2*object_margin_m`，必须全部落在 `inside & known & ~obstacle & flat` 内；
     - **软净空核**：张爪两侧 `open_side_clearance_m` 与侧放退刀走廊 `retract_distance_m + retreat_clearance_m`（含掌壳投影），仅检查“已知高出桌面障碍 `obstacle`”，不再把放置区外围未标定边界或掌壳后方低矮未知边沿一刀切当障碍；且当 `len_cells >= nu` 时按实际硬占地核判断是否真放不下，避免 `200 mm` 巨核直接判 `placement_area_full`。
  5. **多 `yaw` 搜索接口**：新增 `analyze_place_depth_multi_yaw(...)`（保留原 `analyze_place_depth` 签名与行为向后兼容），支持按 `primary_yaw_offsets_deg`（默认 `(0.0, 90.0)`）与 `extra_yaw_offsets_deg`（默认 `(30.0, 60.0, 120.0, 150.0)`）多角度扫描；对 `PlaceSurfaceCandidate` 新增带默认值字段 `yaw_rad: float = 0.0`、`aligned_primary: bool = True`、`visual_score: float = 0.0`、`z_surface_local_m: Optional[float] = None`，输出 Top 12~24 个按 `visual_score` 排序的视觉候选池（对齐档位享有合理优先加分）。

### T2：物体坐标系 $R_{\text{obj}}^{\text{tcp}}$ 反算、现成 C++ `IkPlannerCore` 运动学裁判与观察位行程优化（`~160 行`）

- **目标文件**：[place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py)（新增 `extract_object_in_tcp_rotation`、`select_best_place_plan`，扩展 `build_place_poses` 与 `solve_place_observe_candidates`）
- **具体规范**：
  1. **物体相对夹爪姿态重建（不改抓取链）**：
     - 新增 `extract_object_in_tcp_rotation(final_grasp6d) -> Optional[np.ndarray]`：由 `pose6d_to_mat4(*final_grasp6d)` 得 `R_tcp_grasp`，取夹爪开合轴在桌面的水平投影 $y_{\text{obj}}$、竖直桌面法向 $z_{\text{obj}} = (0,0,1)^T$、右手正交补全长轴 $x_{\text{obj}} = y_{\text{obj}} \times z_{\text{obj}}$ 构成 $R_{\text{obj,grasp}}$，直接算出 $R_{\text{obj}}^{\text{tcp}} = R_{\text{tcp,grasp}}^T R_{\text{obj,grasp}}$。
  2. **多候选姿态反算**：
     - 对 T1 输出的每个候选 `(x, y, z_surf_local, yaw_rad)`，构造贴合局部倾斜面法向 $\hat{n}_{\text{surf}}$ 且长轴朝向为 `zone.yaw_rad + yaw_rad` 的 $R_{\text{obj,place}}$；
     - 同时尝试 `yaw` 与 `yaw + π`（平行夹爪对称等价）及受 `place_tilt_backtrack_deg` 约束的小幅倾角微调，反算 $R_{\text{tcp,place}} = R_{\text{obj,place}} (R_{\text{obj}}^{\text{tcp}})^T$，确保物体底面始终平贴实测平面；
     - 保持 `z_place = max(z_surf_local + z_rel + release_extra_clearance_m, z_floor_guard)`，其中 `z_floor_guard` 仍由 `fingertip_floor_drop_m` 与 `palm_housing_floor_drop_m` 计算并保护未建模 `camera_bracket`。
  3. **现成 C++ `IkPlannerCore` 批量裁判**：
     - 新增 `select_best_place_plan(...)`（默认接收可选 `cpp_planner` 与 fallback `ik_check`，两者均无或单测注入 `ik_check` 时平滑兼容）：
       - 若 `cpp_planner` 可用：逐候选调用 `cpp_planner.solve_ik_checked` 串联校验 `T_pre_place -> T_place -> T_retract -> T_exit`（`wrap_j6` 选最近 `J6` 分支），读取 `cpp_planner.margin_deg(q)`（拒绝 `< min_margin_deg`）与 `cpp_planner.task_sv_min(q)`（拒绝近奇异 `< min_sv`），并调用 `cpp_planner.check_points_batch(qs, finger_pts, housing_pts, ("link5", "link6"), T_hand_eye, ("plane", n, d))` 校验指尖/机身/相机离倾斜桌面净空（`>= min_table_clear`）；
       - 计算相对 `q_obs` 的手腕扭转量（`J4..J6`）与关节总行程（`J1..J6`）；
       - 按配置权重做联合打分，返回最优 `PlacePosePlan` 及结构化统计字典 `referee_stats`（`checked / ik_ok / kept / reject_reasons`）。
  4. **观察位行程优化**：
     - 扩展 `solve_place_observe_candidates(...)` 支持可选 `q_grasp: Optional[np.ndarray] = None` 与快速关节距离估算/惩罚，在同样满足无遮挡视野（`v ∈ [300, 400]`、距手持物像素分离 `>= 150 px`、`dist ∈ [0.38, 0.45]`）的观察位中，优先挑离 `q_grasp` 更顺路、不甩大臂的构型，降低 `3.93 s` 级别大回缩。

### T3：L4 闭环编排接线、结构化诊断日志与 `P` 键教示优化（`~85 行`）

- **目标文件**：[place_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py)
- **具体规范**：
  1. 在 `_execute_closed_loop_place_sequence`（[place_flow.py:189-547](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L189-L547)）中：
     - 读取 `q_grasp` 传入 `solve_place_observe_candidates`；
     - 通过 `cpp_backend.build_planner(controller, margin_rad)`（仅在 `controller` 为真 URDF 模型且扩展可用时创建，否则安全回退到 `ik_check`）构建 `IkPlannerCore`；
     - 调用 `analyze_place_depth_multi_yaw` 与 `select_best_place_plan` 完成“视觉多 `yaw` + C++ 运动学联合裁判”；
     - 在 `[Place][Obs]` 与 `[Place][Ref]` 日志打印结构化指标（`z_surf`、`plane_tilt_deg`、`cov`、`occ`、`yaw_cands`、`ik_kept`、`reject_hist`、`win_yaw_deg`、`win_score`），且记录进 `place_state.history`；
     - 保持 `observe -> pre_place -> place` 全部运动段防低速粘滑下限（`>= 0.10~0.12 m/s`）、`descend_max_line_dev_m=0.012`、`EStopAbort` / `_estop_ctx` / `_trace_mark` 及任意失败零松爪安全退回 `ready`。
  2. 在 `teach_drop_zone_key_p`（[place_flow.py:853-1096](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L853-L1096)）中：
     - 保持 `W` 键无围墙切换；当在示教位按 `Enter` 测 `surface_z_m` 时，若以 `(px, py)` 为中心的 ROI 覆盖率不足（因相机前倾 `~31°`），尝试直接对当前可见近景桌面平面拟合取代表性支撑高度并打印明确覆盖率提示（若仍无有效点则保留原值并提示向后退约 `15 cm` 教示，绝不写死 `0`）。

### T4：配置段扩展与白名单登记同步（`~35 行`）

- **目标文件**：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L887-L921)（只改 `pick_and_place.closed_loop` 段，保持 `pick_and_place.enabled: false` 且不改任何抓取配置）
  - [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)（更新 `config/default.yaml` 与自写文件登记说明）
- **具体规范**：
  - 在 `pick_and_place.closed_loop` 与 `PlaceClosedLoopConfig` / `_parse_closed_loop_config`（[place_plan.py:405-476](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L405-L476)）新增并严格校验（非法值启动即抛 `ValueError`）：
    - `cell_height_quantile: 0.75`（范围 `[0.2, 0.95]`）
    - `fit_local_plane: true`（`bool`）
    - `max_plane_tilt_deg: 12.0`（范围 `[0.0, 25.0]`）
    - `flatness_max_range_m: 0.012`（范围 `[0.002, 0.030]`）
    - `primary_yaw_offsets_deg: [0.0, 90.0]`、`extra_yaw_offsets_deg: [30.0, 60.0, 120.0, 150.0]`
    - `referee_min_margin_deg: 8.0`、`referee_min_sv: 0.03`、`referee_min_table_clear_m: 0.003`
    - 联合打分权重：`w_visual: 1.0`、`w_align: 0.15`、`w_twist: 0.60`、`w_margin: 0.40`、`w_sing: 0.30`、`w_path: 0.35`

### T5：离线回归单测与 `19:52:42` 真实空桌深度回放测试（`~220 行`）

- **目标文件**：[test_pick_and_place.py](file:///mnt/rebot/rebotRS/tests/test_pick_and_place.py)
- **具体规范**（纯离线 Mock / 合成场景 + 本地历史深度图条件回放，零真机依赖）：
  1. **真实与合成倾斜噪点空桌测试**：
     - 构造带 `~3°` 桌面倾角 + 随机 `±12 mm` 深度噪点 + 大尺寸积木（`0.0725 × 0.0394 m`、`65°`）的合成场景，验证 `analyze_place_depth_multi_yaw` 稳定检出高分空位；
     - 若工作区存在 `reference/reBot-DevArm-Grasp/Log/stop/20261127-195242_orange_rectangular_block/depth_mm.png`，直接加载其真实深度图与 `info.json` 跑回放断言（修复前 `cands=0`，修复后 `ok=True` 且 `len(candidates) > 0`）。
  2. **多 `yaw` 摆齐与避障切换测试**：空桌时优选 `0°/90°` 对齐档；在 `0°` 张爪方向或纵轴放邻近障碍时，自动切换至 `90°` 或 `30°/60°` 安全角。
  3. **物体坐标系 $R_{\text{obj}}^{\text{tcp}}$ 与 C++ `IkPlannerCore` 真实 URDF 联合裁判测试**：使用真实 RS URDF 构建 `IkPlannerCore`，验证 `65°` 侧抓旋转多 `yaw` 时放置底面贴合倾斜平面法向、超限位或 `check_points_batch("plane", n, d)` 净空不足候选被拒绝、手腕扭转更小的候选胜出。
  4. **Fail-Closed 与配置校验测试**：全区被占或 C++ 裁判全拒时返回失败且 `open_count == 0`、携物退回 `ready`；新增非法配置参数触发 `ValueError`。

---

## 三、验收门禁、分阶段真机灰度与交付复用清单

### 1. 离线自动化门禁（执行完毕必须一次性全绿）

```bash
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/utils/place_plan.py \
  reference/reBot-DevArm-Grasp/utils/place_flow.py \
  tests/test_pick_and_place.py && \
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/test_layering.py tests/test_scripts_layout.py && \
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py && \
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS diff --stat -- \
  reference/reBot-DevArm-Grasp/cpp_core/ \
  reference/reBot-DevArm-Grasp/utils/grasp_flow.py \
  reference/reBot-DevArm-Grasp/utils/side_session.py \
  reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py \
  reference/reBot-DevArm-Grasp/utils/attitude_candidates.py \
  reference/reBot-DevArm-Grasp/utils/visual_servo.py \
  reference/reBot-DevArm-Grasp/utils/continuous_obs.py \
  reference/reBot-DevArm-Grasp/utils/ordinary_grasp.py && \
/home/knox/miniforge3/envs/rebot/bin/python -m pytest \
  tests/test_pick_and_place.py tests/test_gripper_safety.py -v && \
/home/knox/miniforge3/envs/rebot/bin/python -m pytest tests/ -q
```

**必过断言**：
- `py_compile`、`test_layering.py`、`test_scripts_layout.py`、`verify_sources.py` 全部退出码 `0`；
- `git diff --stat` 上述 `cpp_core/` 与全部 7 个抓取核心文件输出**完全为空**（零字节改动）；
- `test_pick_and_place.py` 与 `test_gripper_safety.py` 100% 通过（0 skip/0 relax）；
- 全量 `pytest tests/` 零失败。

### 2. 分阶段有支撑真机灰度表

| 阶段 | 启动命令与现场条件 | 验收判据 |
|---|---|---|
| **Stage A（空爪教示 + 空桌观察诊断）** | 有支撑、`Ctrl+Space` 急停在位：`python scripts/main.py --side --fast --place --place-zone right_tray --dry-run`（或先 `P -> W -> Enter` 教示鼠标垫） | `place_zones.json` 正确记录 `tray_wall_m: 0.0` 与有效 `surface_z_m`；干跑日志打印观察位候选且无异常 |
| **Stage B（单块 `G` 键多 `yaw` + C++ 裁判轻放）** | `python scripts/main.py --side --fast --place --place-zone right_tray --log`，鼠标垫空置，放 1 块积木 | ① `place_observe_carry` 耗时显著低于原 `3.93 s`；② 终端打印 `[Place][Obs]` 与 `[Place][Ref]` 且 `ik_kept >= 1`；③ 积木底面平贴垫面轻放，无硬压/下弹/翻滚，500 Hz 录波无 2 s 慢爬 |
| **Stage C（多块避障自动转角 + 满区拒放）** | 连续抓放或先在默认落点旁摆障碍块（再测故意铺满区域），按 `G` 或 `--auto-clear` 按 `A` | 遇到障碍时自动转 `90°` 或 `30°/60°` 插空避开邻物；铺满无空位时终端输出 `placement_area_full` / `no_free_slot`，**不松爪携物安全退回 `ready`** |

### 3. 交付复用清单要求

执行交付时必须附带如下复用清单表：

| 复用资产文件 | 复用的函数 / 类 / 常量 | 源码行号 | 本次复用与扩展说明 |
|---|---|---|---|
| `cpp_core/__init__.py` & `IkPlannerCore` | `build_planner` / `solve_ik_checked` / `margin_deg` / `task_sv_min` / `check_points_batch` | `cpp_core/__init__.py:109-129`, `bindings_planner.cpp:58-174` | 零改动直接用于多 `yaw` 运动学联合裁判 |
| `utils/ik_geometry.py` & `utils/arm_planner.py` | `FingerGeom.points_local` / `housing_local` | `ik_geometry.py:343-358`, `arm_planner.py:82-89` | 直接供 `check_points_batch("plane", n, d)` 校验指尖与机身桌面净空 |
| `utils/base_frame_grasp.py` | `flying_pixels`, `_points_m`, `fingertip_floor_drop_m`, `palm_housing_floor_drop_m`, `PALM_HOUSING_*` | 实读登记 | 点云去飞点、反投影及底壳护栏常数复用 |
| `utils/place_plan.py` & `utils/place_flow.py` | 既有闭环观察、高度图与安全退回骨架 | 实读登记 | 原函数扩展升级，向后兼容 |
