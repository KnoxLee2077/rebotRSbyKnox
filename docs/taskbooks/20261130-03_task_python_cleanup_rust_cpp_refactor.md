# 任务书 `20261130-03`：Python 死代码清理、Rust/C++ 双核下沉与巨石模块架构重构

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 仓库与工具基线

| 项 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/` |
| 强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（禁止使用裸 `python3`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| Rust 构建环境 | `export RUSTUP_HOME=/mnt/rebot/.rust/rustup CARGO_HOME=/mnt/rebot/.rust/cargo PATH="$CARGO_HOME/bin:$PATH"`（Toolchain 1.100.1，`rust-toolchain.toml` 锁定） |
| C++ 构建命令 | `/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j` |
| 基线 Commit | `b50dbd2`（含 2026-11-28~30 当前工作区未提交演进） |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |
| 既有审计依据 | [20261130-02_scene_3d_rust_audit.md](file:///mnt/rebot/rebotRS/audit-dumps/20261130-02_scene_3d_rust_audit.md) |

### 0.2 架构与语言边界裁决（Rust vs C++ vs Python）

本任务书治理对象为 **Python 代码体系（82,320 行业务/脚本 + 30,514 行测试）**，严格按能力域划定三语言职责，不重叠绑定、不重复造轮子：

| 层级 / 语言 | 归属职责 | 既有复用底座 | 本单新增/扩展内容 |
|---|---|---|---|
| **L1 Rust (`rust_core`)** | 纯数组 / 空间体素 / 深度网格 / 高度图 / 射线投射 / KD-Tree 与 ICP（**零 Pinocchio 依赖**，`rayon` 并行、释放 GIL） | `scene3d.rs`（5 核，1,570L）、`place_grid.rs`（2 核，694L）、`rust_core/__init__.py` | 修 2 处实测边界缺陷并正式接通既有 7 核；新增三态规划体素 + 批量 OBB 查询、`place_grid` 多 yaw 批打分、统一 Trimmed ICP + NBV 可见性打分 |
| **L1 C++ (`cpp_core`)** | 强依赖 **Pinocchio / URDF / Eigen / 实时轨迹 / 碰撞** 的运动学与点云核 | `IkPlannerCore`、`smooth_traj_core`、`RtLoopCore`、`vision_cloud_core`（均已链接 Pinocchio + Eigen） | 扩展 `IkPlannerCore::evaluateCandidatesBatch`（批量候选 IK/geodesic/sv_min/clearance，消除 Python 逐候选跨界循环与 `_IkCheckMemo`）与 `auditSweptCorridorKinematics`（批量 FK/扫掠加密/刚性碰撞，输出 OBB 供 Rust 查体素） |
| **L3/L4 Python (`utils/` & `scripts/`)** | 状态机、策略路由、配置校验、硬件/UI 编排、离线标定、`<1e-9` 对拍参考实现 | 既有 L2~L4 模块、`scripts/main.py` `ops` 适配层 | 删除死代码与废弃模式、修 L4→L5 分层倒挂、抽离 2,258 行 HTML/JS 静态前端、合并两套 WebGL2 查看器、拆分 6 大巨石模块与 `main.py` |

```
重构后依赖与计算拓扑（严格单向 layer(dst) <= layer(src)）：

  L5 离线分析/标定/校验  (scripts/{analysis,calib,checks}/, tests/)
         │  只读调用，绝不被 L4 反向依赖
         ▼
  L4 流程编排与薄入口   (scripts/main.py <=1000L, live_ui, side_session,
         │               grasp_flow, place_flow, vlm_flow, http_ui_base,
         │               scene_3d_ui + web_assets/, vlm_chat_ui + web_assets/)
         ▼
  L3 规划与感知编排     (attitude_candidates, side_gates, place_plan,
         │               corridor_audit, scene_3d, scene_3d_nbv_core,
         │               visual_servo, handeye_verify, joint_offset_calib)
         ▼
  L2 实时控制与安全     (grasp_driver, estop, safe_exit, smooth_motion,
         │               rt_backend, teach_lock, gripper_contact)   [不动核心]
         ▼
  L1 数值双引擎与参考   ├── cpp_core  (Pinocchio IK/批校验/走廊FK/轨迹/500Hz RT/点云)
         │              ├── rust_core (体素/EDT/有序RGB-D网格/放置多yaw/三态OBB/ICP/NBV)
         │              └── Python *_ref.py (<1e-9 / 逐位对拍基准，与业务编排解耦)
         ▼
  L0 上游锁定与硬件适配 (reBotArm_control_py, drivers/camera, transforms 等 — 零删)
```

### 0.3 严禁触碰清单、源码核验纠正与默认回退边界

1. **⛔ 严禁删除上游锁定文件**：`scripts/` 根目录 7 个脚本（`main.py`、`collect_handeye_eih.py`、`grasp.py`、`graspnet_camera_demo.py`、`object_detection.py`、`ordinary_grasp_pipeline.py`、`set.py`）与 L0 `utils/{camera_utils,common_utils,graspnet_utils,ordinary_grasp,transforms,yolo_utils}.py`（含其中未引用的 `create_camera_from_args`、`quat_to_mat4`、`selected_target_text`）锁定于 `provenance/upstream-lock.json`；改动白名单文件须在 `scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 补齐注释，最终 `verify_sources.py` 必须退出码 `0`。
2. **⛔ 本轮实读源码拦下的 5 处高危误删雷区（执行阶段严禁误删）**：
   - **`utils/visual_servo.py::depth_wrap_check`（L2813）与 `depth_wrap_check_geom`（L729）**：实读 [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2985-L2997) 确认被在役 `wrap_check()` 直接调用（当 `ctx.get_tcp_pose is not None`），**必须保留**！本单仅删除 `_run_iterative_servo`（`mode="iterative"`）。
   - **`utils/ik_session.py::TrajectoryRunner` / `RunResult` / `build_planner` / `ready_q_offline` / `_estop_ctx` / `_jsonable`**：被 `scripts/collect_handeye_eih.py`、`scripts/calib/cam_gil_probe.py`、`scripts/calib/tcp_touch_marker.py`、`scripts/main.py`、`utils/grasp_flow.py`、`utils/place_flow.py` 在役使用；删 `--IK` 时**只删** `IKSession`、`run_ik_session`、`_seg_kind`。
   - **`utils/ik_plan.py::ScorePolicy` / `score_total` / `build_block_scene` / `TemplateSweepSource` / `GraspCandidate` / `CandidateSource`**：被 `utils/attitude_candidates.py`、`utils/grasp_vlm_advisor.py`、`utils/side_gates.py` 在役使用；删 `--IK` 时**只删** `PlanParams`、`score_terms`、`plan_lift`、`candidate_by_key`、`plan_candidate`、`plan_group`、`collapse_templates`、`plan_all`、`jsonable_candidate` 等。
   - **`utils/rs_kinematics/{model,collision}.py`**：`RobotModel`、`TCP_FRAME`、`CollisionModel`、`Scene` 被 `arm_planner`、`place_plan`、`scene_3d`、`collect_handeye_eih` 在役使用；**只删** 0 生产调用的 `solve.py` 与 `mapping.py`。
   - **`utils/scene_3d.py` 实时 3D 建图与查看器核心**：`build_rgbd_surface_mesh`、`build_voxel_esdf`、`DepthTemporalDenoiser`、`neighbor_support_filter`、`DesktopFoundationCalibrator`、`EmptyTableReference`、`extract_3d_objects`（去分水岭）、`Object3DTracker`、`Scene3DLogger`、`Scene3DWorker`、`Scene3DServer` 及实时 NBV **全部保留**；仅删除用户明确弃用的 `watershed_split` 与离线局部 ROI 实验网格（`LocalRoiSlice`/`build_local_edge_preserving_mesh`）。
3. **⛔ 电机安全、已证伪禁区与默认回退边界**：
   - 不改动 `utils/estop.py`、`utils/teach_lock.py`、`utils/gripper_contact.py`、`tests/test_gripper_safety.py` 与 `utils/safe_exit.py` 的安全退出语义（`safe_exit.py` 仅删 0 引用死函数 `_hold_last_valid`）；
   - `estop.rust_guard.enabled` 在 `main.py` 中继续**永久上电前 `exit 2` 拒绝**（仅限 L5 `estop_offline_check.py --rust-guard`）；
   - 严禁触碰或重加已证伪项（`tau_i`、`fs_assist_nm`、`side_observe_azimuth_blend!=0`），不修改 `config/default.yaml` 既有抓取/放置/控制生产参数，不污染默认 `yolo.custom_classes`；
   - 本单所有新接入的 Rust/C++ 加速开关（`scene_3d.rust_backend`、`pick_and_place.closed_loop.rust_backend`、`attitude_select.cpp_batch_eval`、`pick_and_place.closed_loop.corridor_native_backend`）**默认全部 `false`**；未传显式 CLI/配置开启时与旧路径逐位等价；显式开启但 `.so`/wheel 缺失、ABI/导出不匹配或与 `--no-estop`/`estop.enabled:false` 冲突时，**上电前 `exit 2` / `ValueError` fail-closed，严禁静默回退**；
   - 保留全部已迁 Rust/C++ 核的 Python 参考实现对拍基准（`docs/ARCHITECTURE.md` §3.3/§3b）；
   - 凡涉及近桌/放物走廊运动，继续复用 `utils/base_frame_grasp.py` 的 `fingertip_floor_drop_m` 与 `palm_housing_floor_drop_m` 护栏保护未启用碰撞包络的 `camera_bracket` 与未标定的 `jaw_margin_m`；每段运动继续接入 `EStopAbort` + `_estop_ctx` + `_trace_mark`，规划/IK/下放失败绝不半空松爪（携物退回 `ready` 或原地刚性保持）；
   - 严禁新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`（只允许保持或缩小）。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| `P1` | 死代码、废弃模式与过期脚本淤积 | `rs_kinematics/{solve,mapping}.py` 776L 零生产调用；`--IK` 残留 `IKSession` 617L + `ik_plan` 530L + `teach_flow` 97L + 14 个 `--IK` 离线脚本 ~3,100L；`visual_servo._run_iterative_servo` 208L；`scene_3d` 未用 `watershed_split` 212L + 离线 `local_roi` 584L + 测试 795L；`tests/offline_check_side_ptp.py` 538L 未被 `pytest` 收集；过时检查/备份 ~1,800L | `T1` |
| `P2` | L4 运行时反向依赖 L5 脚本，门禁漏防 | [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L883) & [L2220](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2220) `import scripts.analysis.scene_3d_nbv_live`，后者级联导入 `scene_3d_nbv.py`、`scene_3d_offline_viewer.py`、`two_view_overlap.py`（2,400L）；[test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L124-L132) 仅扫 `utils/` 未扫 `scripts/main.py` | `T2` |
| `P3` | `rust_core` 2,264 行已写完却零接线且有 2 处边界缺陷 | [live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L797-L834) 一刀切 `exit 2` 拦截所有 Rust 开关；[scene3d.rs](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/scene3d.rs#L232-L240) `reset()` 未清 `h/w`；[L1469-L1472](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/scene3d.rs#L1469-L1472) 遇 strided RGB 报 `color not contiguous`（见 `20261130-02` 实测审计） | `T3` |
| `P4` | 新增体素走廊、多 yaw 扫描与双份 ICP 仍在 Python 热循环中跑 | [place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L335-L472) ~48 万体素 `meshgrid`+EDT；[L700-L739](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L700-L739) `_obb_grid_counts` 被外层循环调数百~上千次；[L1930-L2049](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1930-L2049) 逐格 Python 循环；`two_view_overlap.py:371-447` 与 `scene_3d_nbv_live.py:124-184` 重复手写 2 份 `cKDTree` Trimmed ICP | `T4` |
| `P5` | Pinocchio 候选池校验与走廊 FK 碰撞仍逐次跨 pybind11 边界 | [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1216-L1570) `validate_pool` 逐候选调 5~10 次 C++/Pinocchio 并靠 `_IkCheckMemo.tobytes()` 去重；[place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L650-L819) 对最多 20,000 点逐点调 Pinocchio `cm._update(q)` 与刚性碰撞 | `T5` |
| `P6` | 3 套重复 HTTP 服务 + 2,258 行内嵌 HTML/JS（WebGL2 写了两份） | [scene_3d_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py) 含 1,524L HTML/JS；[two_view_overlap.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py#L826-L1506) 含 519L 重复 WebGL2 前端 + 重复 `TwoViewOverlapServer` + 重复 `wait_until_still` / `_plane_z_at`；[vlm_chat_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_chat_ui.py) 含 215L HTML/JS | `T6` |
| `P7` | `main.py` 3 天反弹 +1,200L，6 大 `utils/` 巨石合计 19,541 行 | [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L669-L2362) `main()` 单函数 1,694L；`grasp_flow`(4,047L)、`scene_3d`(3,950L)、`side_session`(3,362L)、`place_plan`(3,038L)、`visual_servo`(3,021L)、`handeye_verify`(1,705L)；另有 4 处重复像素反投影、3 处重复 `_SHARED_ROBOT_MODEL` | `T7`、`T8` |

---

## 二、分项实施规范（`T1..T9`，按 Phase 1 → 2 → 3 执行）

### Phase 1：死代码清除与分层修复（先止血瘦身）

#### T1：删除死代码、`--IK` 模式、旧伺服 `iterative` 与 `scene_3d` 未用实验分支（净删 `~6,100 行`，修改 `~280 行`）

1. **删除死运动学求解器与孤立残留**：
   - 删除 [utils/rs_kinematics/solve.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/solve.py)（723L）、[utils/rs_kinematics/mapping.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/mapping.py)（53L）与未跟踪备份 [config/rs_lift_path.json.bak-20261130](file:///mnt/rebot/rebotRS/config/rs_lift_path.json.bak-20261130)。
   - 精简 [utils/rs_kinematics/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/__init__.py#L1-L19)：仅导出 `collision.{CollisionModel,CollisionReport,Scene,check_configuration}` 与 `model.{ARM_JOINTS,BASE_FRAME,FLANGE_FRAME,TCP_FRAME,RobotModel}`；同步裁剪 [scripts/checks/rs_kin_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/rs_kin_offline_check.py) 中测 `solve.py`/`mapping.py` 的用例，保留 `RobotModel` 与 `CollisionModel` 校验。
   - 删除 3 个自写 0 引用函数：[handeye_verify.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/handeye_verify.py#L26-L30) `_rt_to_se3`、[rt_state_proxy.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_state_proxy.py#L292-L293) `proxies_installed`、[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L493-L501) `_hold_last_valid`。
2. **移除 `--IK` 交互会话模式（保留在役共享底座）**：
   - [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L337-L460)：移除 `--IK` CLI 参数定义、`_apply_launch_profile` 与 `main()` 中所有 `args.ik` 分支（L406、L460、L722、L1565、L2279、L2295）；移除后命令行传 `--IK` 由 `argparse` 自然以 `exit 2` 拒绝。
   - [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L764-L786)：删除 `args.ik` 互斥判断（保留 `--place` 与 `--stop`/`--teach` 互斥判断）。
   - [utils/teach_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teach_flow.py#L775-L899)：删除 `--IK` 交互调度函数（L803 `run_ik_session` 调用块），保留 `--stop`/`--teach` 全部逻辑。
   - [utils/ik_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_session.py#L317-L948)：删除 `_seg_kind`、`IKSession`（617L）与 `run_ik_session`；**完整保留** `_estop_ctx`、`build_planner`、`ready_q_offline`、`RunResult`、`TrajectoryRunner`、`_sleep_until`、`_jsonable`。
   - [utils/ik_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_plan.py#L26-L734)：删除 `PlanParams`、`_margin_norm`、`EXEC_SEGS`、`_route_stats`、`score_terms`、`_coarse_terms`、`_coarse_total`、`COL_BLOCK_MODE`、`plan_lift`、`candidate_by_key`、`plan_candidate`、`plan_group`、`collapse_templates`、`plan_all`、`jsonable_candidate`（-530L）；**完整保留** `ScorePolicy`、`score_total`、`_sign_variants`、`build_block_scene`、`GraspCandidate`、`_sweep_values`、`CandidateSource`、`TemplateSweepSource`。
   - [utils/ik_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_candidates.py#L31-L79)：同步移除上述已删符号的 re-export（保留 `ik_geometry`、`arm_planner` 与保留的 `ik_plan` 符号）。
   - [scripts/checks/estop_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/estop_offline_check.py#L685-L735)：删除已 SKIP 的 `--IK` 场景；[scripts/checks/motion_trace_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/motion_trace_offline_check.py#L250-L297)：将 `IKSession` 驱动段改为直接调用 `TrajectoryRunner` 验证段标记 E2E。
3. **移除 `visual_servo.py` 的 `iterative` 模式（严保 `depth_wrap_check*`）**：
   - [utils/visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L35-L65)：将合法模式收敛为 `("oneshot",)`，`parse_servo_config`（L322-324）遇到 `mode: "iterative"` 直接抛 `ServoConfigError`（fail-closed）；删除 `_run_iterative_servo`（[L2495-L2702](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L2495-L2702)，-208L）与 `run_visual_servo` L2801-2802 `else` 分支。
   - **硬约束**：`depth_wrap_check_geom`（L729）、`depth_wrap_check`（L2813）、`wrap_check`（L2921）**逐字保留**。
4. **移除 `scene_3d` 未用的 `watershed_split` 与离线局部 ROI 实验网格（保留全部实时 3D 建图与查看器）**：
   - [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py)：删除 `LocalRoiSlice`..`build_local_edge_preserving_mesh`（[L914-L1495](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L914-L1495)，-584L）、`Scene3DWorker._offline_local_roi` 分支（[L3094-L3102](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L3094-L3102)、[L3568-L3597](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L3568-L3597)）；删除 `_height_modes_mm` / `_grid_peaks` / `_watershed_split_grid`（[L2041-L2249](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L2041-L2249)，-212L）及 `extract_3d_objects` L2454-2470 分水岭调用、`Scene3DConfig.watershed_split`/`watershed_min_peak_dist_m`（兼容忽略旧 YAML 键或清理 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1065) `watershed_split`）。
   - [utils/scene_3d_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L278) & [L1019](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L1019)：移除 UI 中的 `watershed_split` 复选框。
   - [scripts/analysis/scene_3d_offline_viewer.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py)：移除 `--local-roi`、`--cut-supported-bridges`、`--eval-local-mesh` 与 `_run_eval_local_mesh`（保留 `--snapshot`、`--analyze`、`--selftest`）。
   - [tests/test_scene_3d.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d.py#L1241-L2035)：移除 `Scene3DLocalRoi*Tests` 3 个局部 ROI 测试类及 `watershed_split` 用例，保留实时 3D 建图/网格/体素/ESDF/UI 全套测试。
5. **删除过时 L5 脚本并同步契约测试**：
   - 删除 14 个 `--IK` 专属脚本：`scripts/checks/{ik_approach,ik_center_source,ik_collision,ik_dataset,ik_orient,ik_score,ik_session_rank,ik_staging,ik_sweep,motion_view}_offline_check.py`、`scripts/checks/ik_offline_check.py` 与 `scripts/analysis/{ik_center_compare,ik_dataset_export,ik_reach_sweep}.py`；**保留** `scripts/checks/{ik_multi_offline_check,ik_steepest_offline_check}.py`。
   - 删除已被取代的历史脚本：`scripts/analysis/j1_friction_identify.py`、`scripts/checks/{j1_friction_offline_check,j1_stick_replay_offline_check,free_j1_offline_check}.py`、`tests/offline_check_side_ptp.py`、`tools/grasp_baseline_offline_check.py`。
   - 更新受影响单测：[tests/test_fused_launch.py](file:///mnt/rebot/rebotRS/tests/test_fused_launch.py#L98-L104)（改为断言 `parse_args(["--IK"])` 抛 `SystemExit(2)`）、[tests/test_pick_and_place.py](file:///mnt/rebot/rebotRS/tests/test_pick_and_place.py#L1395-L1403)（移出 `["--place", "--IK"]` 改为断言 `parse_args` `exit 2`）、[tests/test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py#L262-L265)（核验捕获 stderr 中 `--IK` 与 `rc==2`）、[tests/test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py#L398-L403)（改为断言 `mode="iterative"` 抛 `ServoConfigError`）。

#### T2：根治 L4→L5 分层倒挂并加固门禁（新增/迁移 `~520 行`，净减 `~200 行`）

- 新建 L3 模块 `utils/scene_3d_nbv_core.py`（登记入 `ARCHITECTURE.md` L3 与 `tests/test_layering.py::LAYER_MODULES[3]`）：
  - 迁入 `CapturedView`、`build_raw_view`、`_plane_z_at`（改直接复用 `base_frame_grasp.plane_height_at`）、`evaluate_two_view_overlap`、`save_overlap_session`、`capture_static_view`、`compute_fk_tcp`、`_config_joint_offset_deg`、`joint_offset_active` 与 NBV 几何引擎（`optical_poses`、`with_rolls`、`refine_second_view`、`_hint_rays`、`build_preview_payload`、`display_level_transform`）；
  - 新建 L4 `utils/scene_3d_nbv_flow.py`（登记入 L4）承载 `NbvHub`、`LiveNbv`、`run_embedded_request`、`make_hardware_live_factory`、`first_frame_objects`、`nbv_scene_config`。
- [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L883) & [L2220](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2220)：改从 L4 `utils/scene_3d_nbv_flow.py` 导入，**彻底消除对 `scripts.analysis.*` 的运行时依赖**。
- [scripts/analysis/scene_3d_nbv.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv.py)、[scripts/analysis/scene_3d_nbv_live.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py)、[scripts/calib/two_view_overlap.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py)：改为薄 CLI + re-export 兼容壳（保留既有 `tests/test_scene_3d_nbv*.py` 与 `tests/test_two_view_overlap.py` 的导入路径不变）。
- 扩展 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L124-L170)：新增 `test_runtime_scripts_never_import_l5()`，对 `scripts/main.py` 等运行期入口强制断言禁止 `import scripts.{analysis,checks}`（允许 `collect_handeye_eih.py` 既有的 `scripts.calib.verify_handeye` 标定脚本互引作为显式白名单）。

---

### Phase 2：Rust 接活扩核 + C++ 批量运动学下沉

#### T3：修复 `rust_core` 2 处边界缺陷并正式接通 `scene_3d` / `place_plan` 既有 7 核（Rust `~60 行` + Python `~260 行`）

- **Rust 缺陷修复**：
  1. [rust_core/crates/rebot_rust_core/src/scene3d.rs](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/scene3d.rs#L232-L240) `TemporalMedian::reset(&mut self)`：同步执行 `self.h = 0; self.w = 0; self.buf.clear();`，修复分辨率变更后 `reset() -> push()` 必抛 `ValueError` 的缺陷，并在 `mod tests` 补单测。
  2. [scene3d.rs](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/scene3d.rs#L1461-L1498) `build_mesh_packed`：对 `depth_mm`、`color_bgr`、`self_mask`、`valid_mask` 在非 C 连续（如 strided view `bgr[::2, ::2]`）时使用 `as_standard_layout()` 安全拷贝读取，不再因合法步长切片抛出 `ValueError: color not contiguous`。
- **Python 生产分发接线（默认关闭、上电前 fail-closed）**：
  1. [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L157-L255)：`Scene3DConfig` 新增 `rust_backend: bool = False`，`parse_scene_3d_config` 严格校验布尔类型；当 `rust_backend=True` 时，在 `Scene3DWorker._process_item` 中通过 `rust_core.require_rust_core()` 分发至 `build_mesh_packed`（`L3597-L3630`，纹理门控 [L3922-L3937](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L3922-L3937) 改为按 `mesh_info.get("n_tris", 0) > 0` 判断避免解包）与 `build_voxel_esdf_core`（`L3683-L3684`，恢复 `grid_shape()` 与 `grid=0 vs 3` 展示契约）；`TemporalMedian` 与 `neighbor_support_filter` 同步支持 `rust_backend=True` 分发（保留 `range`/`off` 策略与 warmup/quiesce 语义在 Python）。
  2. [utils/place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1058-L1148) & [L1718-L1927](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1718-L1927)：`ClosedLoopPlaceConfig` 解析 `rust_backend: bool = False`；`_prepare_place_surface_cloud` 在 `cl.rust_backend=True` 时经 `rust_core.require_rust_core()` 调 `place_grid_build` + `place_grid_finish`（保留平面拟合与 `cv2.boxFilter` 补洞在 Python，保持 `f64 <1e-9` 对拍）。
  3. [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L437-L668) & [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L797-L835)：注册 CLI 参数 `--scene-3d-rust`（须配合 `--scene-3d`）与 `--place-rust`（须配合 `--place`/`--auto-clear`）；开启任一开关时在上电前校验：① 禁止与 `--no-estop`/`estop.enabled:false` 共存；② 调 `rust_core.require_rust_core()` 验 wheel/ABI/导出齐备，失败即 `exit 2` fail-closed；③ `estop.rust_guard.enabled: true` **继续永久上电前 `exit 2` 拦死**。同步更新 [tests/test_estop_guard_offline.py](file:///mnt/rebot/rebotRS/tests/test_estop_guard_offline.py#L236-L265)。

#### T4：扩展 `rust_core` 下沉三态体素走廊、多 yaw 批打分与统一 ICP/NBV 可见性核（Rust `~650 行` + Python `~380 行`）

- 新增 `rust_core/crates/rebot_rust_core/src/tristate_voxel.rs`（在 `lib.rs` 注册）：
  - `build_planning_tristate_grid_core(depth_mm, K, T_raw, bounds, voxel_size_m, inflation_m, min_depth_m, max_depth_m, self_mask)`：完整镜像 [place_plan.py:335-472](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L335-L472)，复用 `scene3d::edt_3d` 与 `rayon` 并行投影；
  - `obb_grid_counts_batch(grid_flat, shape, origin_m, voxel_size_m, R_batch, center_batch, size_batch)`：一次接收 `(M, 3, 3)` / `(M, 3)` / `(M, 3)` 全部扫掠部件 OBB，返回逐部件 `(free, occ, shadow, unseen, out, intersecting)` 计数数组，替换 [place_plan.py:700-739](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L700-L739) 的 Python 循环。
- 扩展 [rust_core/crates/rebot_rust_core/src/place_grid.rs](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/place_grid.rs)：
  - 新增 `place_evaluate_yaws_batch(...)`：接管 [place_plan.py:1930-2049](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1930-L2049) 中所有角度的 5%/95% patch 极差裁剪与逐格打分排序，消除 `for row, col in zip(free_v, free_u)` Python 循环。
- 扩展 [rust_core/crates/rebot_rust_core/src/scene3d.rs](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/scene3d.rs)：
  - 新增 `trimmed_icp_rigid(p1, p2, gates_m, max_iters, trim_pct, translation_only)`（内置 3D 空间哈希/KD 树 + Kabsch SVD）与 `nbv_visibility_gain_batch(grid, shape, origin, vs, target_mask, K, T_cands, img_hw)`：同时供 `scene_3d_nbv_core.py` 与 `two_view_overlap.py` 复用，彻底消除两处手写重复 `cKDTree` ICP。
- 更新 [rust_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/__init__.py#L15-L25)（`_EXPECTED_ABI` / `API_VERSION = "rebot_rust_core/0.2.0"` 与 `_REQUIRED_EXPORTS`）及 [tests/test_rust_core_parity.py](file:///mnt/rebot/rebotRS/tests/test_rust_core_parity.py)（逐核 `<1e-9`/整数精确对拍 + 性能门禁）。

#### T5：扩展 `cpp_core` 下沉候选池批量校验与扫掠走廊 Pinocchio FK/碰撞核（C++ `~480 行` + Python `~340 行`）

- 扩展 [cpp_core/include/ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp)、[cpp_core/src/ik_planner_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/ik_planner_core.cpp) 与 [cpp_core/src/bindings_planner.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_planner.cpp)：
  1. **`evaluateCandidatesBatch(cands, q_seed, cfg)`**：在 C++ 侧维护本地按字节去重的 `(T, q_seed)` IK 缓存，一次执行整池候选的 `pregrasp_ik`（含模板退刀步进规则与非 top `lateral_no_shrink` 门禁）→ `grasp_ik` → `mid_ik` → `path_pre`/`path_grasp`（支持非 top 关节 min-jerk 与笛卡尔 20 点 geodesic）→ `margin`/`sv_min`/`finger_low` 计算，输出结构体列表直接喂给 `attitude_candidates.py::compute_terms` / `select_winner`。
     - 开关：`grasp_pipeline.grasp.attitude_select.cpp_batch_eval: false`（CLI `--cpp-batch-eval`，要求 `planner_backend=cpp`，否则上电前 `exit 2` fail-closed）；Python `validate_pool` + `_IkCheckMemo` 保留为 `<1e-9` 对拍参考。
  2. **`auditSweptCorridorKinematics(q_traj, parts_spec, step_deg, max_swept_disp_m, table_z_m)`**：在 C++ 侧用 Pinocchio 批量完成 `densify` + 自适应扫掠顶点位移加密（`<=max_swept_disp_m`）+ `oMg` 批量计算各刚体盒世界系 `(R, center, size)`（含 `camera_bracket` 与 `held_object`）+ 桌/自碰检测，把打包好的 `(M, 3, 3)/(M, 3)/(M, 3)` 数组直传 T4 Rust `obb_grid_counts_batch`。
     - 开关：`pick_and_place.closed_loop.corridor_native_backend: false`，默认关闭，保留 Python `audit_trajectory_corridor` 作为对拍真源。
- 扩展 [tests/test_cpp_ik_planner_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py) 与 [tests/test_place_path_shadow_audit.py](file:///mnt/rebot/rebotRS/tests/test_place_path_shadow_audit.py)：补全固定种子/边界/空输入/真实会话回放对拍（胜者、可行集、`dead_stage`、`rigid_verdict`/`corridor_verdict` 逐项一致，`score` 差 `<1e-9`）。

---

### Phase 3：纯 Python 巨石拆解与全仓去重

#### T6：抽离 2,258 行内嵌 HTML/JS 静态前端并合并重复 WebGL2 查看器（净删 `~1,800 行` Python）

- 新建共享 L4 底座 `utils/http_ui_base.py`（登记入 `ARCHITECTURE.md` L4 与 `test_layering.py`）：统一 `_ThreadingHttpServer`（强制绑定 `127.0.0.1`）、`_send_bytes`/`_send_json`/`_send_static`、Host/Origin 校验与优雅关闭，替代 `scene_3d_ui.py`、`vlm_chat_ui.py`、`two_view_overlap.py` 三份重复实现。
- 抽离静态前端资源至 `reference/reBot-DevArm-Grasp/utils/web_assets/`：
  - `web_assets/scene_3d/{index.html,app.js,style.css}`（从 [utils/scene_3d_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py) 移出 1,524L，并增加可选 `two_view_overlay` 模式支持红/青双视角叠图）；
  - `web_assets/vlm_chat/{index.html,app.js,style.css}`（从 [utils/vlm_chat_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_chat_ui.py) 移出 215L）。
- 瘦身 [scripts/calib/two_view_overlap.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py)（**2,400L → ≤750L**）：删除 519L 重复 WebGL2 HTML/JS、`TwoViewOverlapServer`（复用 `scene_3d_ui` + `http_ui_base`）、`wait_until_still`（复用 `grasp_flow._wait_arm_still`）、`_plane_z_at`（复用 `base_frame_grasp.plane_height_at`）与重复 `_SHARED_ROBOT_MODEL`；保持 `--replay` / `--selftest` / `--auto` CLI 与 `tests/test_two_view_overlap.py` 全部通过。

#### T7：`scripts/main.py` 二次瘦身回 ≤1,000 行（净减 `main.py` `~1,350 行`）

- 新建 L4 `utils/vlm_flow.py`（登记入 `ARCHITECTURE.md` L4 与 `test_layering.py`）：迁出 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1000-L1189) 的 `_vlm_som_select`、`_hot_expand_yolo_vocab`、`_handle_semantic_prompt`、`_vlm_geom_for`、`_vlm_xy_base` 及 VLM 按键/聊天轮询接线。
- 将 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1227-L1950) 中 600+ 行嵌套闭包 `_run_single_grasp_round` 拆入 `utils/side_session.py` / `utils/place_flow.py` / `utils/live_ui.py`，消除局部闭包捕获，显式传递上下文对象。
- **兼容性硬约束**：`scripts/main.py` 继续通过顶层 `re-export` + `_side_session_ops` 保持全部 `tests/` 对 `scripts.main.*` 的 monkeypatch 靶点 100% 兼容。

#### T8：6 大巨石 `utils/` 模块按职责拆解 + 跨文件零碎去重（重组 `~16,000 行`，净减重复 `~900 行`）

1. **跨文件公共底座统一**：
   - 在 [utils/rs_kinematics/model.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/model.py) 新增线程安全 `get_shared_robot_model()`，替换 `scene_3d.py:2820`、`two_view_overlap.py:75`、`place_plan.py:547` 三处重复单例。
   - 统一 `scene_3d.py`、`place_plan.py`、`scene_3d_nbv_core.py` 中 4 处手写 `pts_cam = np.stack(...)` 像素反投影为共享 L1 `backproject_pixels`（支持 Rust 加速）。
2. **6 大巨石模块拆分（原模块顶部全部 re-export 既有公开与单测依赖符号，零破坏既有 import）**：
   - [utils/grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)（4,047L → ≤1,600L）：拆出 L3 `utils/grasp_cfg.py`（全部 `parse_*` 配置校验，~450L）与 L4 `utils/grasp_traj_exec.py`（`_pregrasp_ptp`、`_blended_lift_to_pose`、`_make_c2_retarget_hook`、`_move_ready_staged`、`_controller_cpp_planner_bundle`，~1,100L）。
   - [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py)（3,950L → 删 T1 后再拆至 ≤1,400L）：拆出 L1 `utils/scene_3d_ref.py`（纯数值对拍基准：`neighbor_support_filter`、`DepthTemporalDenoiser`、`backproject_pixels`、`build_rgbd_surface_mesh`、`build_voxel_esdf`）与 L3 `utils/scene_3d_calib.py`（`DesktopFoundationCalibrator`、`EmptyTableReference`、`Scene3DLogger`、`build_robot_visual_state`）。
   - [utils/place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py)（3,038L → ≤1,800L）：将前 879L 三态规划体素 + 轨迹走廊审计独立拆为 L3 `utils/corridor_audit.py`（原模块 re-export `PlanningTriStateGrid`、`build_planning_tristate_grid`、`audit_trajectory_corridor` 等）。
   - [utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py)（3,362L → ≤2,200L）：抽取 `run_direct_aim_stage`、`run_side_reobserve_preplan`、`run_legacy_select_stage` 共用的拍帧/选型日志/确认与失败回退骨架，消除三段重复。
   - [utils/visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py)（3,021L → ≤2,200L）：在删除 `iterative` 后合并 `_run_oneshot_plane2d_align`（441L）与 `_run_oneshot_servo`（311L）的共享停稳/取帧/日志/IK 折半逻辑。
   - [utils/handeye_verify.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/handeye_verify.py)（1,705L → ≤300L）：将联合关节零偏/背隙求解器（`L609-L1705`，~1,100L）独立拆为 L3 `utils/joint_offset_calib.py`（原模块 re-export 保持 `collect_handeye_eih.py` 与 `tests/test_handeye_solvers.py` 兼容）。

#### T9：变更登记三件套、文档同步与全量回归收口（`~160 行`）

- 同步更新以下全部登记项：
  1. [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)：刷新 L1/L3/L4 成员表（新增模块 + 删除说明）与 §4 后端开关矩阵（`--scene-3d-rust`、`--place-rust`、`--cpp-batch-eval`）；
  2. [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py)：更新 `LAYER_MODULES`（新增拆分模块全部归层，确认 `FROZEN_EXCEPTIONS` 无新增、无陈旧）+ L4 `main.py` 禁反向依赖 L5 断言；
  3. [reference/reBot-DevArm-Grasp/scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py)：移除 T1 已删脚本清单；
  4. [reference/reBot-DevArm-Grasp/cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md) 与 [reference/reBot-DevArm-Grasp/rust_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/README.md)：更新新增导出内核表；
  5. [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)：在 `ALLOWED_LOCAL_MODS` 的 `scripts/main.py`、`config/default.yaml` 注释块追加 `20261130-03` 变更说明；
  6. [docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)：更新 `20261130-03` 落地状态与门禁结果。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线零真机依赖，全绿方可通过）

```bash
set -euo pipefail
PY=/home/knox/miniforge3/envs/rebot/bin/python
ROOT=/mnt/rebot/rebotRS
DEV="$ROOT/reference/reBot-DevArm-Grasp"

# 1) Rust 核编译、单元测试、wheel 构建与安装 + 严格对拍/性能门禁
export RUSTUP_HOME=/mnt/rebot/.rust/rustup
export CARGO_HOME=/mnt/rebot/.rust/cargo
export PATH="$CARGO_HOME/bin:$PATH"
(cd "$DEV/rust_core" && cargo test --locked --workspace)
(cd "$DEV/rust_core" && maturin build --locked --release --interpreter "$PY" \
  --manifest-path crates/rebot_rust_core/Cargo.toml \
  --features pyo3/extension-module --out /tmp/rebot_rust_wheels)
"$PY" -m pip install --force-reinstall --no-deps /tmp/rebot_rust_wheels/_rebot_rust_core*.whl
REBOT_RUST_REQUIRED=1 "$PY" -m pytest -q tests/test_rust_core_parity.py

# 2) C++ 核编译 + 批量候选/走廊/点云/C2 对拍门禁
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build "$DEV/cpp_core/build" -j
"$PY" -m pytest -q tests/test_cpp_ik_planner_parity.py \
  tests/test_cpp_vision_cloud_parity.py tests/test_c2_retarget.py

# 3) 语法、分层、脚本目录与 10 个上游快照逐字节完整性校验
"$PY" -m compileall -q "$DEV/utils" "$DEV/scripts"
"$PY" -m unittest -v tests/test_layering.py tests/test_scripts_layout.py
"$PY" "$ROOT/scripts/verify_sources.py"   # 必须输出 10/10 OK 且退出码 0

# 4) 定向核心回归（安全 + 删减契约 + 3D + 放物 + 视觉伺服 + VLM + 标定）
"$PY" -m pytest -q \
  tests/test_gripper_safety.py \
  tests/test_fused_launch.py \
  tests/test_side_flag.py \
  tests/test_oneshot_servo.py \
  tests/test_pick_and_place.py \
  tests/test_place_path_shadow_audit.py \
  tests/test_scene_3d.py \
  tests/test_scene_3d_nbv.py \
  tests/test_scene_3d_nbv_live.py \
  tests/test_two_view_overlap.py \
  tests/test_vlm_advisor.py \
  tests/test_handeye_solvers.py \
  tests/test_estop_guard_offline.py

# 5) 关键离线脚本自检 + 全量 pytest 回归
"$PY" "$DEV/scripts/checks/rs_kin_offline_check.py"
"$PY" "$DEV/scripts/checks/motion_trace_offline_check.py"
"$PY" "$DEV/scripts/analysis/scene_3d_offline_viewer.py" --selftest
"$PY" "$DEV/scripts/analysis/place_path_shadow_audit.py" --selftest
"$PY" "$DEV/scripts/calib/two_view_overlap.py" --selftest
"$PY" -m pytest -q tests/
```

**必过量化断言**：
- `scripts/verify_sources.py` 退出码 `0`（10 个上游快照逐字节校验全绿，0 误删锁定文件）；
- `tests/test_layering.py` 全绿：`FROZEN_EXCEPTIONS` 数量 `<=5`（零新增），`scripts/main.py` 零反向依赖 `scripts.{analysis,checks}`；
- `scripts/main.py` 行数 `<= 1,000`；`scripts/calib/two_view_overlap.py` 行数 `<= 750`；原 6 大巨石模块均达目标行数且零破坏外部 import；
- `main.py --IK`、`visual_servo.mode="iterative"`、`estop.rust_guard.enabled=true`、`--scene-3d-rust --no-estop` 均在上电前 `exit 2` / `ValueError` fail-closed；
- Rust 新增核与 Python 参考 `f64 < 1e-9`、整数/掩码逐位一致，且 `Scene3DWorker` 全链路开启 `--scene-3d-rust` 后真实录包 p50 耗时下降 `>= 20%`（含边界拷贝）；
- C++ `evaluateCandidatesBatch` 与 `auditSweptCorridorKinematics` 对拍：胜者/可行域/`dead_stage`/`rigid_verdict`/`corridor_verdict` 100% 一致，`score` 差 `< 1e-9`；
- 全量 `pytest tests/` 0 failed（含 `tests/test_gripper_safety.py` 零豁免）。

### 3.2 分阶段实机灰度验证（有支撑条件下渐进放量）

| 阶段 | 启动命令与开关 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（离线回放 + 无运动只读 3D）** | `python scripts/main.py --dry-run --scene-3d --scene-3d-rust` + `python scripts/calib/two_view_overlap.py --replay <dir>` | 无需给电机上电；接入 Gemini 305 实拍 | 8766 页实时 3D 表面网格/体素/ESDF/双视角叠图显示正常；切换分辨率无 `TemporalMedian` 报错；`--scene-3d-rust` 与默认 Python 输出肉眼及 M3D1 校验一致；无 `ImportError`/线程卡顿 |
| **Stage B（有支撑单把逐开关灰度）** | ① 裸跑 `python scripts/main.py`（验证 Phase 1+3 默认路径逐位回归）<br>② `python scripts/main.py --scene-3d --scene-3d-rust --cpp-batch-eval --log`<br>③ `python scripts/main.py --place --place-rust --log` | 机械臂独立支撑在位；`evdev` 硬件 `Ctrl+Space` 急停就绪；单木块居中桌面 | 500 Hz 录波 `dt P50 ≈ 2.00 ms` 无因 Rust/C++ 导致的 `>6 ms` 抖动恶化；`select_attitude_grasp` 与闭环放物观察延迟显著下降；`Ctrl+Space` 急停与安全退出 `safe_exit` 正常触发 |
| **Stage C（综合连续验收）** | `python scripts/main.py --scene-3d --scene-3d-rust --cpp-batch-eval --place --place-rust --log` 连续 10 把 | 同上；覆盖近/中/远距与侧抓/顶抓组合 | 连续 10 把零空抓误放、零半空松爪、零 `wrap_check` 回归；录波与性能对比留档后由用户决定是否将默认开关从 `false` 切为 `true` |

### 3.3 交付复用清单要求

执行交付时必须附带下表格式的**复用清单**（按实际改动逐项填齐）：

| 复用文件 | 复用函数 / 类 / 常量 | 原行号 | 本单改动说明 |
|---|---|---|---|
| `rust_core/.../scene3d.rs` | `TemporalMedian::reset`, `build_mesh_packed`, `edt_3d` | `L232-240`, `L1461-1498` | 修 2 处边界缺陷并复用 `edt_3d` 扩展三态体素与统一 ICP |
| `rust_core/.../place_grid.rs` | `place_grid_build`, `place_grid_finish` | `L69-694` | 接通生产分发并扩展 `place_evaluate_yaws_batch` |
| `cpp_core/.../ik_planner_core.{hpp,cpp}` | `solveIkChecked`, `geodesic`, `densify`, `checkPointsBatch` | `L102-125` | 复用底层 IK/FK 原语聚合为 `evaluateCandidatesBatch` 与走廊 FK 核 |
| `utils/base_frame_grasp.py` | `plane_height_at`, `fingertip_floor_drop_m`, `palm_housing_floor_drop_m` | `L589`, `L1385`, `L1400` | 消除 `two_view_overlap._plane_z_at` 重复，维持桌面底板安全护栏 |
| `utils/grasp_flow.py` | `_wait_arm_still` | `L108-202` | 替代 `two_view_overlap.wait_until_still` 重复实现 |
| `utils/rs_kinematics/model.py` | `RobotModel`, `TCP_FRAME` | `L104-188` | 统一全仓 3 处 `_SHARED_ROBOT_MODEL` 单例 |
| `utils/ik_session.py` / `utils/ik_plan.py` | `TrajectoryRunner`, `ScorePolicy`, `TemplateSweepSource`, `build_block_scene` | 见 T1 | 删除 `--IK` 专属代码，完整保留在役共享组件 |
