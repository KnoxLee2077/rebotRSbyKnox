# rebotRS / DevArm-Grasp 架构分层与目录规范

适用范围：`reference/reBot-DevArm-Grasp/` 主开发线、根 `tests/`、`scripts/`。
本文件只做**分层登记、依赖方向门禁与索引规则**；不搬移、不重命名任何既有
`utils/*.py`、`cpp_core/{include,src}/<domain>/*` 或 `docs/*` 文件（`cpp_core` 按 `common/planning/stream/teleop/rt/perception/bindings` 七域分目录，受 `tests/test_cpp_layering.py` 有向无环图门禁约束）。
门禁实现：`tests/test_layering.py`（纯 AST，不 import 被测模块）。

## 1. 六层模型

依赖方向：只允许高层 import 低层，同层互引允许，即每条边必须满足
`layer(dst) <= layer(src)`。函数内的局部 import 也算依赖。

```mermaid
flowchart TB
  L5[L5 离线工具<br/>analysis/checks/calib/tests/tools]
  L4[L4 流程编排<br/>grasp/teach 状态机与入口脚本]
  L3[L3 规划与感知<br/>IK/姿态/门禁/伺服/相机桥]
  L2[L2 实时控制与安全<br/>500Hz 环/急停/示教锁/退出]
  L1[L1 数值内核<br/>cpp_core/纯计算/模型注入]
  L0[L0 上游与硬件适配<br/>锁定上游/相机/标定/基础工具]
  L5 --> L4 --> L3 --> L2 --> L1 --> L0
```

| 层 | 职责 | 登记成员 |
|---|---|---|
| L0 上游与硬件适配 | 只读真源或已登记本机改动；硬件/相机/标定/上游基础工具 | `reference/reBotArm_control_py/**`、`drivers/camera/**`、`calibration/**`、`utils/{__init__,camera_utils,common_utils,graspnet_utils,ordinary_grasp,transforms,yolo_utils}.py` |
| L1 数值内核 | 纯计算、无 IO、无状态机；C++/Python 数值实现与对拍基准 | `cpp_core/**`（含 `IkPlannerCore`、`smooth_traj_core`、`RtLoopCore`、`TeleopCore`、`vision_cloud_core`、`spatial_3d_core`、`geometry_3d_core`）、`utils/cpp_backend.py`、`utils/rs_kinematics/`（包整体，含线程安全共享 `get_shared_robot_model`）、`utils/payload.py`、`utils/ik_geometry.py`、`utils/scene_3d_ref.py`（统一 `backproject_pixels`、网格/ESDF/自遮挡）、`utils/live_world_map.py`（多视角 Log-Odds 活体地图基准与门面）、`utils/vision_cloud_math.py`（点云/桌面平面/旋转规整 L1 核与 C++ 视觉分发；`scene_3d_ref` 20261202-03 起含默认关闭 `include_link_poses` 8-DOF 位姿微扩）、`utils/local_surface_3d.py`（20261208-03c T1：桌面 3D 物体表征与 Antipodal 6-DoF 抓取候选 L1 基准——SplitMix64 精确随机器、XY-8 连通体素分割 + PCA OBB（与 `occ_connected_components_stats_core` 同语义对拍）、`80³@2mm` `LocalRoiSurfaceFuser` 多视角熔丝、法向 PCA、Antipodal 采样；Phase 1 纯 Python，经 `--grasp-3d` 默认关闭开启） |
| L2 实时控制与安全 | 500 Hz 环、电机帧、急停、示教锁、trace、安全退出、夹爪接触 | `drivers/robot/grasp_driver.py`、`utils/{smooth_motion,rt_backend,rt_state_proxy,motion_trace,safe_exit,estop,teach_lock,gripper_contact,dataset_recorder,lift_path,runtime_ctx,teleop_native}.py` |
| L3 规划与感知 | IK/姿态候选、桌面/截面门禁、抓取位姿、放物路由/坐标/三态走廊/腕部 RGB-D 表面与占位决策、空爪扫描缓存、圆筒容器投放、视觉伺服、相机桥、手眼核验、只读持续观测、实时 3D 桌面建模 | `utils/{arm_planner,ik_candidates,ik_plan,ik_session,attitude_candidates,side_gates,base_frame_grasp,place_plan,place_scan,container_place,corridor_audit,place_surface,visual_servo,visual_servo_cfg,global_cam_bridge,handeye_verify,handeye_solvers,joint_offset_calib,continuous_obs,grasp_vlm_advisor,scene_3d,scene_3d_calib,scene_3d_nbv_core,grasp_cfg,urdf_mesh_assets,hand_servo_core,teleop_bridge,smolvla_client}.py` |
| L4 流程编排 | 抓取/放物/示教/VLM 状态机、重试、触碰测试、本地 Web UI 底座、上游入口脚本 | `utils/{grasp_flow,grasp_traj_exec,grasp_retry_exec,place_flow,place_container_flow,place_teach_flow,teach_flow,grasp_retry,touch_test,side_session,side_session_stages,live_ui,global_cam_flow,http_ui_base,vlm_chat_ui,vlm_flow,live_loop,scene_3d_ui,scene_3d_nbv_flow,hand_servo_ui,hand_servo_flow,teleop_collect_flow,smolvla_hybrid_flow}.py`、`utils/web_assets/**`、`scripts/*.py` 根目录 7 个锁定脚本 |
| L5 离线工具 | 只读分析、标定、检查、测试、工具；禁止被运行时代码反向依赖 | `scripts/{analysis,calib,checks}/`、`tests/`、`tools/` |

### 当前冻结例外

`tests/test_layering.py::FROZEN_EXCEPTIONS` 记录现存反向边。例外只代表
**历史事实被冻结**，不代表方向正确；删除反向 import 时必须同步删除例外，
清单只能缩小不能变陈旧。当前例外：

- `safe_exit -> base_frame_grasp/ik_candidates`：安全退出仍复用
  规划层几何与 IK 检查，变更需实机分级验证。

## 2. 新代码放哪里

| 新增/修改类型 | 落点规则 | 必须同步登记/测试 |
|---|---|---|
| 新 C++ 数值/实时模块 | `cpp_core/include/<domain>/<name>_core.hpp`、`cpp_core/src/<domain>/<name>_core.cpp`、`cpp_core/src/bindings/bindings_<name>.cpp`（`<domain>` 为 `common/planning/stream/teleop/rt/perception` 之一，遵守 `tests/test_cpp_layering.py` 依赖方向）；`bindings.cpp` 只加 `register_<name>`；Python 门面在 `cpp_core/__init__.py` | `cpp_core/README.md` 模块表与对照表；`tests/test_cpp_<name>_parity.py`；默认关闭/fail-closed |
| 新纯 Python 数值模块 | 先确认能否改在既有 L1 模块内；确需新增时放 `utils/`，在本文和 `tests/test_layering.py` 登记层级 | 对拍/离线测试；不得 import L2+ |
| 新实时/安全逻辑 | 优先改 `utils/rt_backend.py`、`smooth_motion.py`、`safe_exit.py`、`estop.py` 等既有 L2 模块 | 500 Hz 环内禁阻塞 SDO；断反馈不得合成 0.0；假电机/离线集成测试 |
| 新规划/感知逻辑 | L3 既有模块优先；新增模块必须登记 | 不得直接 import L4；视觉热点优先考虑 C++ 准入六条 |
| 新流程编排 | L4 既有状态机优先；入口脚本不承载数值内核 | 不得被 L0~L3 反向 import |
| 新离线脚本 | `scripts/analysis/`（只读分析）、`scripts/checks/`（离线校验）、`scripts/calib/`（标定） | `scripts/README.md` 与 `tests/test_scripts_layout.py` 同步登记 |
| 改上游锁定文件 | 原则上禁止；确属本机适配才允许最小改动 | `scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 注释块必须说明原因、版本与护栏 |
| 新 `utils/*.py` | 禁止未登记加入 | `test_layering` 会因未登记直接失败 |

## 3. C++ 准入六条

一个热点只有同时满足以下六条，才允许进入 `cpp_core`：

1. **实测热点**：单把耗时 ≥10 ms，或位于 500 Hz 控制环内；用 profile/
   trace 数据归档，不凭感觉改写。
2. **接口稳定**：目标 Python 接口两周内无行为性改动；仍在联调的编排层
   不做 C++。
3. **保留 Python 基准**：原 Python 实现保留为逐位或 `<1e-9/1e-12` 对拍
   基准，禁止删除后只剩 C++ 真源。
4. **默认关闭、fail-closed**：新路径默认不启用；显式启用但 `.so`、ABI
   或能力不足时，在上电前抛错，禁止静默回退。
5. **有对拍测试**：固定种子、边界/空输入/非法输入/性能门禁齐备；涉及
   硬件语义时必须有 Mock/回放测试。
6. **灰度后才改默认值**：先在 CLI 显式开关下有支撑灰度；默认值是否切换
   由用户审阅录波后另行决定，SWE 不擅自改默认。

## 4. 后端与开关矩阵

| 开关 | 默认 | 备选/状态 | 责任任务书与门禁 |
|---|---|---|---|
| `robot.motion_smoothing.planner_backend` / CLI `--planner-backend` | `cpp` | C++ `IkPlannerCore` + `smooth_traj_core`（与 Python 参考保持逐位/`<1e-9` 一致，可通过 `--planner-backend python` 显式切回） | 20261124-01；20261125-04 T3 |
| `robot.motion_smoothing.rt_backend` / CLI `--rt-backend` | `python` | `cpp`（`RtLoopCore` 500 Hz 实时环 + `RtMotionTrace`）已实现并接入 payload；`main.py` 默认融合启动预设自动启用（`--legacy` 回退旧值），亦可 `--rt-backend cpp` / `--fast` 显式开启 | 20261124-01/02；20261125-04 T2/T5；20261128-01 |
| `direct_outbound_phase_sync` | `true` | C++ 原生相移 PTP 已默认开启（消除 `j1_aim_direct` 去程 J1 粘滑） | 20261124-04；20261126-01 |
| `direct_return_blended_arc` | `true` | C++ 先垂直脱桌再三合一融合回位已默认开启 | 20261124-04；20261126-01 |
| `base_frame_grasp._USE_CPP_VISION` | `false` | C++ `vision_cloud_core`（`mask_cloud_base`、`measure_local_table_z`、`fit_table_plane_base`）由 `--cpp-vision` / `--fast` 或 `main.py` 默认融合启动预设（`--legacy` 回退）开启；缺失/过旧时上电前 fail-closed | 20261125-02；20261125-04 T4；20261128-01 |
| `payload.enabled` | `true`（配置化） | Python/C++ 模型必须在上电前 `g/rnea <1e-9` 对拍，不一致即拒绝上电 | 20261125-03；20261125-04 T2 |
| `teleop.enabled` / CLI `tools/teleop_collect.py` | `false` | reBot Arm 102 主从遥操作采集：默认 L3 `teleop_bridge` Python 参考后端；显式 `--teleop-backend cpp` 才启用 L2 `teleop_native` + C++ 500 Hz 目标流核，缺扩展/缺配置/碰撞核不可用均上电前 fail-closed，绝不静默回退；L4 `teleop_collect_flow` ACTIVE-only 录制不变 | 20261203-01 Rev.1 / 20261208-02 |
| `smolvla_hybrid.enabled` / CLI `tools/smolvla_live.py` | `false` | 隔离回环 SmolVLA：L3 `smolvla_client` 7D 契约/时间集成/相机冻结门禁 + L4 `smolvla_hybrid_flow` H=8 连续轨迹整块校验、体素走廊、C++ 回退重交接；`--live` 互斥/契约/Trace 任一失败上电前 exit 2 | 20261204-01 Rev.1 |
| `smolvla_hybrid.enable_3d_shield` / CLI `--enable-3d-shield` | `false` | VLA Stage 0 腕部深度三态体素走廊护盾：目标豁免岛 `target_exempt_obb`（OCC 连通域+pad 回退）经 `spatial_3d_core` 7 列 `obb_grid_counts_batch_exempt` 分流，`corridor_unknown_policy` 三档（`block_all`/`allow_target_halo_shadow`/`occ_only`）+ `camera_box_tcp` 8 角点底板护栏；建图失败/缺深度 fail-closed 不降级盲抓，离线校准走 `scripts/analysis/vla_3d_shield_offline_replay.py` | 20261208-03b |
| `reobserve.side_mode` | `reobserve` | `j1_aim_direct` / `continuous_retarget` 为灰度（`--side-mode`、`--fast` 或 `main.py` 默认融合启动预设自动展开为 `continuous_retarget`，`--legacy` 回退）；`continuous_retarget` 要求双 C++ 后端，未收敛/门禁拒批/错峰无缝回退 S6+S7 | 20261126-01；20261128-01 |
| `scene_3d.cpp_backend` / CLI `--scene-3d-cpp` | `false` | C++ `spatial_3d_core` 建图核（体素/双EDT/M3D1/时序中值/邻域/反投影/XY 8-邻域连通）；须 `--scene-3d`，与 `--no-estop`/`estop.enabled:false` 不兼容；缺失或遇到已退役旧键上电前 fail-closed | 20261208-03a |
| `pick_and_place.closed_loop.cpp_backend` / CLI `--place-cpp` | `false` | C++ 放置表面栅格/多 yaw（`geometry_3d_core`）与三态体素/批量 6 列 OBB（`spatial_3d_core`）；须 `--place`/`--auto-clear` 闭环，另拒 `--IK`/`--stop`/`--teach` 与急停关闭组合；缺失/不兼容上电前 fail-closed | 20261208-03a |
| `grasp_pipeline.grasp.attitude_select.cpp_batch_eval` / CLI `--cpp-batch-eval` | `false` | C++ `IkPlannerCore::evaluateCandidatesBatch` 批量候选校验（镜像 `validate_pool`）；要求 `planner_backend=cpp` 且扩展含该符号，否则上电前 exit 2 fail-closed | 20261130-03 T5 |
| `grasp_pipeline.grasp.attitude_select.grasp_3d_enabled` / CLI `--grasp-3d` | `false` | Antipodal 6-DoF 局部表面抓取候选（L1 `local_surface_3d` 纯 Python Phase 1，0 C++ 改动）：`mask_cloud_base` 就地提云 → 法向 PCA + `SplitMix64` 对映采样 → `source_kind="antipodal"` 候选并入 scored 池；绑定 `mode=="scored"`，`--grasp-3d --legacy` 上电前 exit 2 | 20261208-03c |
| `pick_and_place.closed_loop.corridor_native_backend` | `false` | C++ `IkPlannerCore::auditSweptCorridorKinematics` 扫掠走廊批量 FK + 自适应加密（直喂 `cpp_core::obb_grid_counts_batch`）；要求 C++ 扩展含该符号，否则 fail-closed | 20261130-03 T5；20261208-03a |
| `pick_and_place.container.enabled` / CLI `--place-container` | `false` | 圆筒容器（笔筒）木块投放：`ready` 帧零额外动作定粗位 → 单弧直飞 `T_hover` → 同帧手内体检 + 锁半径口沿纠偏（`min_radial_clearance_m=0.001`，软视觉门禁警告放行）→ 准纵向口上双约束松爪；禁配 `--stop`/`--teach`/`--no-estop`，非 `cylinder_container` 区 fail-closed | 20261201-05 Phase 1/2 |
| CLI `--place-teach` | `false` | `G` 抓取回 `ready` 后按 `T` 全关节柔顺示教放入，按 `Enter` 自动退回 `ready` 再按示教轨迹最小加加速度快速复现放入、开爪并退回 `ready`；兼容 `--dataset-log` 连续帧入库；禁配 `--stop`/`--teach`/`--dry-run`/`--no-estop` | 20261202 |
| `ArmPlanner` `collision_cfg.cpp_collision` (N4) | `false` | C++ Pinocchio+Coal `checkCollisionTrajBatch`（含 world-AABB 粗剔除、支架包络与手持物豁免，缺失能力 fail-closed）；Python `_collision_check_q`/`check_collision_traj` 保留逐位对拍基准 | 2026-12-02 Batch 2 N4 |
| `resample_taught_joint_trajectory(..., use_cpp=True)` (N6) | `false` | C++ `IkPlannerCore::planMultiWaypointC2`（N-D RDP + odd-reflect 平滑 + 夹持端 C² 三次样条 + 五次时间律 + `gate_limits`/`gate_clearance`），`0.033 ms` / 100 航点 | 2026-12-02 Batch 2 N6 |
| `RtLoopCore` `native_owned_branch` (N3) / CLI `--native-owned-branch` | `false` | C++ 原生零 GIL 急停四次柔刹/回溯与柔顺示教引擎（`SCHED_FIFO` 状态字、`gil_acquires()==0` 门禁、`monitor_tick` 同拍自触发、`hold_only` 直停、`configure_native_estop`/`configure_native_teach` 无锁双缓冲）；`estop_config` 显式透传 YAML 斜坡参数消除 C++ 默认错配，须 `rt_backend=cpp` 且与 `--legacy`/`--no-estop` 互斥，缺 `require_cpp_native_owned` 符号上电前 exit 2；默认关保留 Python `owned_cb_` 基准 | 2026-12-02 Batch 2 N3；20261209-03 T1~T4 |
| `pick_and_place.container.cpp_backend` (N7) | `false` | C++ `geometry_3d_core`（`inspect_in_hand_object_core`、`fit_cylinder_rim_core`、`fit_rim_locked_radius_core`），`use_cpp` opt-in + fail-closed（`require_cpp_geometry_3d`），保留 Python 逐位/1e-9 对拍基准 | 2026-12-02 Batch 3 N7；20261208-03a |
| `evaluate_two_view_overlap(..., cpp_backend=True)` (N8) | `false` | C++ `geometry_3d_core`（`symmetric_nn_stats_core`、`trimmed_icp_rigid`、`nbv_visibility_gain_batch`）；默认关闭，缺失能力 fail-closed | 2026-12-02 Batch 3 N8；20261208-03a |
| `scene_3d.persistent_map.enabled` / CLI `--scene-3d-live-map` (N9) | `false` | 多视角 Log-Odds 活体持久 3D 地图（`PyPersistentWorldMap` Python 基准 + C++ `PersistentWorldMapCore` 无 GIL 并行积分/表面保护带/惰性 3D EDT + `occ_connected_components_stats_core`）；严格只读、`S3D1` 零破坏、禁配 `--no-estop` | 20261201-02；Batch 3 N9；20261208-03a |
| `OnlineTargetFuser(..., extra_latency_ms=)` | `0.0` | `continuous_obs` 曝光查表提前量校准常数（`[0, 100] ms` 校验，默认 `0.0` 逐位不变） | 20261201-02 T3 |
| `dataset_log.stream_fps` / CLI `--dataset-stream` | `0.0` / `false` | 双视角连续流式采数与 L2 单生产者防抢帧代理（`ThreadedWristCamTap` + `EpisodeStreamSampler`，须搭配 `--dataset-log`；默认 `0.0` 不包裹 `cam`，`export_lerobot_dataset.py` 在隔离 `rebot-vla` 导出 LeRobot v3.0） | 20261202-02 |
| `hand_servo.enabled` / CLI `tools/hand_servo_live.py` | `false` | 纯 3D 视觉腕部追手伺服与 1:1 URDF/STL 数字孪生：独立 `rebot-hand` 回环 MediaPipe 微服、`--sim-only` 静止相机零正反馈预演、HOLDING/CLOSING 夹爪写回硬拒绝；`--live` 要求双 C++ 后端、有效手眼与微服健康，任一缺失上电前 exit 2 | 20261202-03 Rev.1 |

## 5. 变更登记三件套

任何跨层、上游适配或目录性变更至少检查以下三处：

1. `scripts/verify_sources.py::ALLOWED_LOCAL_MODS`：上游锁定文件本机改动
   的合法性登记；注释必须写清行为与护栏。
2. `docs/taskbooks/README.md`：任务书/交接台账状态、证据、实机战报。
3. `tests/test_scripts_layout.py` / `scripts/README.md`：脚本目录归属与
   入口索引。

新增 `utils/` 模块还必须更新本文成员表和 `tests/test_layering.py` 的
`LAYER_MODULES`；新增 C++ 模块还必须更新 `cpp_core/README.md` 模块表。

## 6. 目录边界（不搬文件）

- `cpp_core/` 只放数值/实时内核、绑定和门面，不放业务流程。
- `utils/` 保持平铺；通过登记和 AST 门禁治理依赖方向，不做物理搬迁。
- `scripts/analysis|checks|calib/` 是 L5，不得被运行时 L0~L4 import。
- `docs/` 是索引与流程/报告归档，历史绝对链接有效，禁止重命名。
- `papers/<topic>/` 为独立论文实验层，只允许单向调用主仓（`papers -> main repo`），禁止复制 L0~L4 核心模块、禁止登记进 `utils/`；主仓（`reference/`、`tools/`、`scripts/`）严禁反向 `import papers`（由 `tests/test_layering.py::LayeringTests::test_main_repo_never_imports_papers` AST 门禁守护）。
- `reference/reBotArm_control_py/**` 是上游锁定真源；除已登记
  `config/rebotarm_rs.yaml` 外零字节改动。
