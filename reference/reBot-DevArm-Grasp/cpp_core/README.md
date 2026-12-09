# cpp_core 模块导航与绑定落点（20261125-04 T1）

`_rebot_cpp_core` 是 C++ 数值/实时内核扩展。Python 门面是
`cpp_core/__init__.py`；目前 `planner_backend`、`direct_outbound_phase_sync`
与 `direct_return_blended_arc` 在 `config/default.yaml` 中已默认为 `cpp`/`true`，
`rt_backend` 在 YAML 中默认为 `python`（`main.py` 融合默认启动预设/
`--fast`/`--rt-backend cpp` 启用 `cpp`），`cpp_batch_eval` 与 `_USE_CPP_VISION`
默认仍关闭；显式请求 `cpp` 且能力不满足时必须在上电前抛错，禁止静默回退。

## 模块表

| 模块 | 头文件 | 源文件 | 绑定文件 | Python 门面/接入 | 对拍测试 | 默认开关与状态 |
|---|---|---|---|---|---|---|
| IK/选解 `IkPlannerCore` | `include/ik_planner_core.hpp` | `src/ik_planner_core.cpp` | `src/bindings_planner.cpp` | `cpp_core.build_planner`、`utils/cpp_backend.py` | `tests/test_cpp_ik_planner_parity.py` | `robot.motion_smoothing.planner_backend: cpp`（可通过 `--planner-backend python` 切回） |
| SE3 插值 `se3_interp` | `include/ik_planner_core.hpp` | `src/ik_planner_core.cpp` | `src/bindings_planner.cpp` | 由需要原生几何辅助的绑定/测试使用 | `tests/test_cpp_ik_planner_parity.py` | 无独立开关；纯计算函数 |
| 平滑轨迹 `plan_phase_sync_ptp` / `plan_blended_lift_return` | `include/smooth_traj_core.hpp`（接口在 `ik_planner_core.hpp` 声明） | `src/smooth_traj_core.cpp` | `src/bindings_traj.cpp` | `utils/grasp_flow.py` 经 `utils/cpp_backend.py` 薄分发 | `tests/test_preview_smooth.py`、相关 smooth/descend 测试 | `direct_outbound_phase_sync: true`、`direct_return_blended_arc: true`（归任务书 20261124-04；YAML 2026-11-26 转正） |
| RT 共享状态 `RtSharedState` | `include/seqlock_vec.hpp` | 头文件内实现 | `src/bindings_rt.cpp` | `utils/rt_state_proxy.py` | `tests/test_rt_state_proxy.py` | 仅随 `rt_backend=cpp` 使用 |
| 电机 sink（`MotorSink`/`AbiMotorSink`/`MockMotorAbi`/`PyCallbackMotorSink`） | `include/rt_loop_core.hpp` | `src/rt_loop_core.cpp` | `src/bindings_rt.cpp` | `utils/rt_backend.py` | `tests/test_rt_loop_core.py` | `MockMotorAbi` 离线；硬件 ABI 只在上电前 ABI 探测通过后构造 |
| 500 Hz 环 `RtLoopCore` | `include/rt_loop_core.hpp`（前置声明 `TeleopCore`） | `src/rt_loop_core.cpp` | `src/bindings_rt.cpp` | `utils/rt_backend.py`、`drivers/robot/grasp_driver.py` | `tests/test_rt_loop_core.py`、`tests/test_rt_integration.py` | `robot.motion_smoothing.rt_backend: python`；`cpp` 待 20261125-04 T5 分级实机验证 |
| 遥操作/目标流核 `TeleopCore`、`SafetyGateCore`、`SelfCollisionGuard`、`OnlineC2Tracker` | `include/{teleop_core,safety_gate_core,self_collision_guard,online_c2_tracker}.hpp` | `src/{teleop_core,safety_gate_core,self_collision_guard,online_c2_tracker}.cpp` | `src/bindings_teleop.cpp` | `utils/teleop_native.py`、`cpp_core.require_cpp_teleop` | `tests/test_cpp_teleop_core_parity.py`、`tests/test_cpp_teleop_rt_integration.py` | `--teleop-backend cpp` 显式启用（默认 `python`），缺失 fail-closed；`OnlineC2Tracker` 仅依赖窄 `C2TrackerConfig` |
| 视觉点云/旋转清理 | `include/vision_cloud_core.hpp` | `src/vision_cloud_core.cpp` | `src/bindings_vision.cpp` | `utils/base_frame_grasp.py` 动态分发（含 `mask_cloud_base`、`measure_local_table_z`、`fit_table_plane_base` 等）；`cpp_core.vision_available()` 能力探测 | `tests/test_cpp_vision_cloud_parity.py` | `_USE_CPP_VISION=False` 默认关闭；`--cpp-vision`/`--fast` 显式启用，缺失即 fail-closed |
| 空间 3D 体素/网格/活体图（9 项） | `include/spatial_3d_core.hpp`, `env_field_view.hpp`, `thread_pool.hpp` | `src/spatial_3d_core.cpp` | `src/bindings_spatial3d.cpp` | `cpp_core.require_cpp_spatial_3d`（`neighbor_support_filter`、`TemporalMedian`、`backproject_pixels`、`build_voxel_esdf_core`、`build_mesh_packed`、`build_planning_tristate_grid_core`、`obb_grid_counts_batch`、`occ_connected_components_stats_core`、`PersistentWorldMapCore`） | `tests/test_cpp_spatial_3d_parity.py`, `tests/test_live_world_map.py` | `scene_3d.cpp_backend: false`（`--scene-3d-cpp`）与 `pick_and_place.closed_loop.cpp_backend: false`（`--place-cpp`），缺失 fail-closed |
| 3D 几何/放置/口沿/ICP（9 项） | `include/geometry_3d_core.hpp` | `src/geometry_3d_core.cpp` | `src/bindings_geometry3d.cpp` | `cpp_core.require_cpp_geometry_3d`（`place_grid_build/finish`、`place_evaluate_yaws_batch`、`inspect_in_hand_object_core`、`fit_cylinder_rim_core`、`fit_rim_locked_radius_core`、`trimmed_icp_rigid`、`nbv_visibility_gain_batch`、`symmetric_nn_stats_core`） | `tests/test_cpp_geometry_3d_parity.py`, `tests/test_place_scan.py` | `pick_and_place.{closed_loop,container}.cpp_backend: false`、`evaluate_two_view_overlap(cpp_backend=True)`，默认全关闭，缺失 fail-closed |

## 20261126-01 continuous_retarget 内核扩展

- `RtLoopCore::lookup_q_meas(t_mono)`：500 Hz `QMeasRing`（512 槽 seqlock）
  只记录有效反馈；缺反馈/NaN/越界/跨度 >20 ms 查询返回 `None`，绝不合成
  `0.0`。读端无 mutex、无 GIL、无 CAN TX。
- `RtStream::schedule_swap(Q,V,A,dt,t_swap,expected_gen,max_late_s)`：
  写线程在空闲轨迹槽预装 generation-2；RT 线程在 tick 边界原子晋升。
  错峰、生成号失配、`cut/clear/load/E-stop` 均丢弃 pending，原 gen1 完整
  走完；`swap_stats()` 返回 `(applied, missed)`。
- `IkPlannerCore::plan_c2_retarget(T_pre,T_grasp,q0,v0,a0,cfg)`：同支链式
  IK + 整 `dt` 网格两段解析五次多项式，起止位置/速度/加速度边界精确，
  `idx_pre` 处 C² 连续；沿用限位/限步/加速度、Segment-2 直线偏差与实时
  桌面 `checkPointsBatch` 门禁。
- 默认生产开关不变；只有 `--side-mode continuous_retarget --rt-backend cpp
  --planner-backend cpp` 显式灰度启用，任一前置不满足上电前 fail-closed。

## 20261130-03 T5 批量候选校验与扫掠走廊运动学内核

- `IkPlannerCore::evaluateCandidatesBatch`（绑定 `evaluate_candidates_batch`）：
  单次 GIL 释放内完成整池候选的 pre/grasp/mid 链式 IK、alt-seed 回退、模板预抓退让步进、20 点 SE3 路径校验、关节余量/奇异值 `taskSvMin` 与指尖离桌净空计算；由 `attitude_select.cpp_batch_eval` / `--cpp-batch-eval` 显式开启（默认 `false`，缺失能力上电前 exit 2 fail-closed）。
- `IkPlannerCore::auditSweptCorridorKinematics`（绑定 `audit_swept_corridor_kinematics`）：
  单次 GIL 释放内完成 Pinocchio 批量 FK、自适应扫掠顶点位移加密（`<=10` 轮迭代）及全部扫掠部件世界 OBB `(r_mats, centers, sizes)` 输出，可直喂 `cpp_core::obb_grid_counts_batch`；由 `pick_and_place.closed_loop.corridor_native_backend` 显式开启（默认 `false`，fail-closed）。
- 对拍门禁见 `tests/test_cpp_ik_planner_parity.py::T5BatchAndCorridorParityTests` 与 `tests/test_place_path_shadow_audit.py::test09_corridor_native_plus_cpp_parity`。

## 2026-12-02 Batch 2 内核扩展（N4 / N6 / N3，均默认关闭）

- **N4 批量碰撞检测 (`IkPlannerCore`)**：新增 `init_collision_model`、`attach_held_object_box`、`clear_held_objects`、`check_collision_q`、`check_collision_traj_batch`（Pinocchio+Coal + world-AABB 粗剔除，支持 `camera_bracket` 与窄手持物豁免，释放 GIL）；由 `ArmPlanner(..., collision_cfg={"cpp_collision": True})` 显式启用（默认 `false`，缺失 fail-closed）。对拍见 `tests/test_cpp_collision_parity.py`。
- **N6 通用多航点 C² 样条 (`smooth_traj_core`)**：在 `IkPlannerCore` 新增 `plan_multi_waypoint_c2`（N-D RDP + odd-reflect 高斯平滑 + 夹持端 C² 三次样条 + 五次时间律 + `gate_limits`/`gate_clearance`，释放 GIL）；由 `utils/place_teach_flow.py::resample_taught_joint_trajectory(..., use_cpp=True)` 显式启用（默认 `false`）。对拍见 `tests/test_cpp_multi_waypoint_c2.py`。
- **N3 零 GIL 原生急停/示教与 `SCHED_FIFO` 诊断 (`RtLoopCore`)**：新增 `native_owned_branch=False` 默认关闭原生接管分支、`gil_acquires()` 零 GIL 计数器、`rt_sched_applied`/`rt_sched_errno` 调度器反馈与 `step_once_for_test` 确定性单拍接口；重力关节（J2/J3/J5）在 `configure_native_teach` 时硬拒绝 `kp <= 0`。对拍与零 GIL 验证见 `tests/test_rt_native_owned.py`。

## 20261209-03 原生急停/示教生产接线（N3 闭环）

- `RtLoopConfig::estop` 增 `hold_only`；`hold_only=true` 时
  `ES_FREEZE→ES_HOLD` 直转 `ES_DONE`（保持冻结位等待 release），不再
  等待回溯计划——用于 `hand_servo` 等 `recovery_mode="hold_only"` 挂载点。
- `configure_native_estop(cfg)`（绑定同名）：**仅 `ES_IDLE`** 可调用
  （否则 `logic_error`）；经 seqlock 暂存 `es_cfg_pending_`，RT 线程每拍
  无锁换入 `es_cfg_active_`。`bindings_rt.cpp` 抽共享
  `parse_rt_estop_config` 供构造与热配置复用，杜绝 C++ 默认
  `20.0/0.08` 与 YAML `6.0/0.15` 的隐式错配。
- `configure_native_teach` 同样迁移为 `tl_cfg_pending_`/`tl_active_cfg_`
  双缓冲：Python 线程热调不阻塞，RT 线程在 `TEACH_OFF` 边界整表换入。
- `monitor_tick` 越限火点在 `native_owned_branch` 下同拍
  `notify_estop()`（硬限位与持续追踪超限两路），不再等 Python 桥回环。
- `~MockMotorAbi` 注销 `g_mock_reg` 全部句柄——修复 mock 先于 core
  析构时 sink 回调写悬空 `MockMotorAbi*` 的 UAF（离线 double-free）。
- Python 侧：`cpp_core.require_cpp_native_owned()` 校验 14 个 N3 符号；
  `EStop`/`TeachLock` 为 `_rt_core` 薄代理，`RtEventBridge` 原生模式下
  禁覆写状态原子并全量消费 `EV_ESTOP_FROZEN/DONE/TEACH` 事件；
  `main.py --native-owned-branch` + YAML `native_owned_branch:false`
  （与 `--legacy`/`--no-estop`/非 cpp rt_backend 互斥，上电前 exit 2）。

## 绑定拆分规则

- `src/bindings.cpp` 只保留 `PYBIND11_MODULE`、构建信息以及
  `register_planner` / `register_rt` / `register_teleop` / `register_traj` /
  `register_vision` / `register_spatial3d` / `register_geometry3d` 七处注册调用。
- `src/bindings_common.hpp` 仅保留 `pybind11` 基础头、`register_*` 声明与
  `ReopenedClass<T>`（支持 `.def` / `.def_static` / `.def_property_readonly`）；
  SE3 辅助 `to_se3` 下放 `src/bindings_se3.hpp`，其余私有转换各自内聚，不拉入 Pinocchio / `RtLoopCore` / `TeleopCore` 头文件。
- pybind11 不允许同一个 `py::class_` 定义跨翻译单元链式延续；轨迹与遥操作绑定
  分别通过 `bindings_common.hpp` 的 `ReopenedClass<IkPlannerCore>` 与 `ReopenedClass<RtLoopCore>` 按 pybind11
  3.1 的 `cpp_function(name, is_method, sibling)` / `staticmethod` / `PyProperty_Type` 语义重新打开已注册类型，
  行为与原先 `.def` / `.def_static` / `.def_property_readonly` 链一致。
- **20261125-02/20261125-04 T4** 的视觉绑定位于
  `src/bindings_vision.cpp`，由 `register_vision(py::module_&)` 在
  `bindings.cpp` 中注册；视觉内核源文件为 `src/vision_cloud_core.cpp`。
  `_ellipse_erode/_ellipse_dilate` 只是对拍诊断入口，生产路径调用融合后的
  ROI 内核。
- **20261124-04** 的轨迹绑定写入 `src/bindings_traj.cpp`，不要回写到
  `bindings_planner.cpp` 或模块根文件。

## 编译

沿用既有 build 目录与缓存，不新建 build 目录、不更换生成器：

```bash
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build \
  /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j
```

`.so` 由 `LIBRARY_OUTPUT_DIRECTORY` 输出到 `cpp_core/`。
