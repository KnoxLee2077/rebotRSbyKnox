# cpp_core 模块导航与绑定落点（20261125-04 T1）

`_rebot_cpp_core` 是 C++ 数值/实时内核扩展。Python 门面是
`cpp_core/__init__.py`；目前 `planner_backend`、`direct_outbound_phase_sync`
与 `direct_return_blended_arc` 在 `config/default.yaml` 中已默认为 `cpp`/`true`，
`rt_backend` 在 YAML 中默认为 `python`（`main.py` 融合默认启动预设/
`--fast`/`--rt-backend cpp` 启用 `cpp`），`cpp_batch_eval` 与 `_USE_CPP_VISION`
默认仍关闭；显式请求 `cpp` 且能力不满足时必须在上电前抛错，禁止静默回退。

## 模块表（按七大域目录分层，依赖方向受 `tests/test_cpp_layering.py` 锁定：`common ← planning ← stream ← teleop ← rt`、`common ← perception`、`bindings → 全部域`）

| 模块 | 头文件 | 源文件 | 绑定文件 | Python 门面/接入 | 对拍测试 | 默认开关与状态 |
|---|---|---|---|---|---|---|
| 公共无锁原语 & 线程池 | `include/common/{seqlock_vec,thread_pool}.hpp` | 头文件内实现 | `src/bindings/bindings_{rt,spatial3d,geometry3d}.cpp` | `utils/rt_state_proxy.py`、`cpp_core` 内核 | `tests/test_rt_state_proxy.py`、`tests/test_cpp_spatial_3d_parity.py` | 基础原语 |
| IK/选解 `IkPlannerCore` & SE3 插值 | `include/planning/ik_planner_core.hpp` | `src/planning/ik_planner_core.cpp` | `src/bindings/bindings_planner.cpp` | `cpp_core.build_planner`、`utils/cpp_backend.py` | `tests/test_cpp_ik_planner_parity.py`、`tests/test_cpp_collision_parity.py` | `robot.motion_smoothing.planner_backend: cpp`（可 `--planner-backend python` 切回） |
| 平滑轨迹 `plan_phase_sync_ptp` / `plan_blended_lift_return` / `plan_c2_retarget` / `plan_multi_waypoint_c2` | `include/planning/smooth_traj_core.hpp`（接口在 `planning/ik_planner_core.hpp`） | `src/planning/smooth_traj_core.cpp` | `src/bindings/bindings_traj.cpp` | `utils/grasp_flow.py`、`utils/place_teach_flow.py`、`utils/cpp_backend.py` | `tests/test_preview_smooth.py`、`tests/test_c2_retarget.py`、`tests/test_cpp_multi_waypoint_c2.py` | `direct_outbound_phase_sync: true`、`direct_return_blended_arc: true` |
| 电机 sink（`MotorSink` / `AbiMotorSink` / `MockMotorAbi` / `PyCallbackMotorSink`） | `include/rt/rt_motor_sink.hpp`（零 pybind11） | `src/rt/rt_motor_sink.cpp`、`src/bindings/rt_py_motor_sink.hpp` | `src/bindings/bindings_rt.cpp` | `utils/rt_backend.py` | `tests/test_rt_loop_core.py`、`tests/test_rt_native_owned.py` | `MockMotorAbi` 离线；硬件 `AbiMotorSink` 探测通过后构造；`PyCallbackMotorSink` 移至 `src/bindings/` |
| RT 流与录波 `RtStream` / `RtMotionTrace` / `SpscQueue` | `include/rt/rt_stream_trace.hpp`（零 pybind11） | `src/rt/rt_stream_trace.cpp` | `src/bindings/bindings_rt.cpp` | `utils/rt_backend.py`、`utils/motion_trace.py` | `tests/test_rt_loop_core.py`、`tests/test_c2_retarget.py` | 随 `rt_backend=cpp` 使用 |
| RT 配置与原生 N3 急停/示教引擎 | `include/rt/{rt_native_types,rt_loop_core}.hpp` | `src/rt/{rt_native_estop,rt_native_teach}.cpp` | `src/bindings/bindings_rt.cpp` | `utils/{estop,teach_lock,rt_backend}.py`、`drivers/robot/grasp_driver.py` | `tests/test_rt_native_owned.py` | `native_owned_branch: false`（`--native-owned-branch` 显式开启） |
| 500 Hz 主环 `RtLoopCore`（含 `QHistSlot`） | `include/rt/rt_loop_core.hpp`（前置声明 `TeleopCore`） | `src/rt/rt_loop_core.cpp` | `src/bindings/bindings_rt.cpp` | `utils/rt_backend.py`、`drivers/robot/grasp_driver.py` | `tests/test_rt_loop_core.py`、`tests/test_rt_integration.py` | `robot.motion_smoothing.rt_backend: python`；`main.py` 默认预设启用 `cpp` |
| 目标源无关 500 Hz 目标流核 `SafetyGateCore` / `SelfCollisionGuard` / `OnlineC2Tracker` | `include/stream/{safety_gate_core,self_collision_guard,online_c2_tracker}.hpp` | `src/stream/{safety_gate_core,self_collision_guard,online_c2_tracker,teleop_detail}.cpp/.hpp` | `src/bindings/bindings_teleop.cpp` | 被 `TeleopCore` 与目标流消费者复用 | `tests/test_cpp_teleop_core_parity.py`、`tests/test_cpp_teleop_rt_integration.py` | 不绑定具体目标源；`OnlineC2Tracker` 仅依赖窄 `C2TrackerConfig` |
| 主从遥操作与目标流仲裁 `TeleopCore` | `include/teleop/teleop_core.hpp` | `src/teleop/teleop_core.cpp` | `src/bindings/bindings_teleop.cpp` | `utils/teleop_native.py`、`cpp_core.require_cpp_teleop` | `tests/test_cpp_teleop_core_parity.py`、`tests/test_cpp_teleop_rt_integration.py` | `--teleop-backend cpp` 显式启用（默认 `python`），缺失 fail-closed |
| 视觉点云/旋转清理 | `include/perception/vision_cloud_core.hpp` | `src/perception/vision_cloud_core.cpp` | `src/bindings/bindings_vision.cpp` | `utils/base_frame_grasp.py`、`utils/vision_cloud_math.py` | `tests/test_cpp_vision_cloud_parity.py` | `_USE_CPP_VISION=False` 默认关闭；`--cpp-vision`/`--fast` 显式启用 |
| 空间 3D 体素/网格/活体图（9 项 + `obb_grid_counts_batch_exempt`） | `include/perception/{spatial_3d_core,env_field_view}.hpp` | `src/perception/spatial_3d_core.cpp` | `src/bindings/bindings_spatial3d.cpp` | `cpp_core.require_cpp_spatial_3d`、`PersistentWorldMapCore` | `tests/test_cpp_spatial_3d_parity.py`、`tests/test_live_world_map.py` | `scene_3d.cpp_backend: false`（`--scene-3d-cpp`）与 `pick_and_place.closed_loop.cpp_backend: false` |
| 3D 几何/放置/口沿/ICP（9 项） | `include/perception/geometry_3d_core.hpp` | `src/perception/geometry_3d_core.cpp` | `src/bindings/bindings_geometry3d.cpp` | `cpp_core.require_cpp_geometry_3d` | `tests/test_cpp_geometry_3d_parity.py`、`tests/test_place_scan.py` | `pick_and_place.{closed_loop,container}.cpp_backend: false`、`evaluate_two_view_overlap(cpp_backend=True)` |

## 新旧路径对照表（2026-12-09 目录分层与 `rt_loop_core` 拆分）

| 旧扁平路径 | 现所属目录与文件 | 说明 |
|---|---|---|
| `include/{seqlock_vec,thread_pool}.hpp` | `include/common/{seqlock_vec,thread_pool}.hpp` | 无锁原语与有界线程池 |
| `include/{ik_planner_core,smooth_traj_core}.hpp` | `include/planning/{ik_planner_core,smooth_traj_core}.hpp` | 运动学、碰撞与平滑轨迹规划 |
| `include/{safety_gate_core,self_collision_guard,online_c2_tracker}.hpp` | `include/stream/{safety_gate_core,self_collision_guard,online_c2_tracker}.hpp` | 目标源无关 500 Hz 安全门、低频碰撞守护与 C2 追踪器 |
| `include/teleop_core.hpp` | `include/teleop/teleop_core.hpp` | 主从遥操作状态机 |
| `include/rt_loop_core.hpp` | `include/rt/{rt_motor_sink,rt_stream_trace,rt_native_types,rt_loop_core}.hpp` + `src/bindings/rt_py_motor_sink.hpp` | 拆出 3 个零 pybind11 子头，并将 `PyCallbackMotorSink` 迁入绑定层 |
| `include/{vision_cloud_core,env_field_view,spatial_3d_core,geometry_3d_core}.hpp` | `include/perception/{vision_cloud_core,env_field_view,spatial_3d_core,geometry_3d_core}.hpp` | 视觉点云与 3D 空间/几何算子 |
| `src/bindings{.cpp,_common.hpp,_se3.hpp,_*.cpp}` | `src/bindings/bindings{.cpp,_common.hpp,_se3.hpp,_*.cpp}` | pybind11 绑定隔离层（`vision/spatial3d/geometry3d` 零 Pinocchio/RT 依赖） |
| `src/{ik_planner_core,smooth_traj_core}.cpp` | `src/planning/{ik_planner_core,smooth_traj_core}.cpp` | 规划核实现 |
| `src/{teleop_detail.hpp,{safety_gate_core,self_collision_guard,online_c2_tracker}.cpp}` | `src/stream/{teleop_detail.hpp,{safety_gate_core,self_collision_guard,online_c2_tracker}.cpp}` | 目标流共用内部辅助与实现 |
| `src/teleop_core.cpp` | `src/teleop/teleop_core.cpp` | 遥操作状态机实现 |
| `src/rt_loop_core.cpp` | `src/rt/{rt_detail.hpp,{rt_motor_sink,rt_stream_trace,rt_native_estop,rt_native_teach,rt_loop_core}.cpp}` | 拆分为 sink、stream/trace、原生急停、原生示教与 500 Hz 主环 |
| `src/{vision_cloud_core,spatial_3d_core,geometry_3d_core}.cpp` | `src/perception/{vision_cloud_core,spatial_3d_core,geometry_3d_core}.cpp` | 感知核实现 |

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

- `src/bindings/bindings.cpp` 只保留 `PYBIND11_MODULE`、构建信息以及
  `register_planner` / `register_rt` / `register_teleop` / `register_traj` /
  `register_vision` / `register_spatial3d` / `register_geometry3d` 七处注册调用。
- `src/bindings/bindings_common.hpp` 仅保留 `pybind11` 基础头、`register_*` 声明与
  `ReopenedClass<T>`（支持 `.def` / `.def_static` / `.def_property_readonly`）；
  SE3 辅助 `to_se3` 下放 `src/bindings/bindings_se3.hpp`，`PyCallbackMotorSink`
  收口在 `src/bindings/rt_py_motor_sink.hpp`，其余私有转换各自内聚，不拉入
  Pinocchio / `RtLoopCore` / `TeleopCore` 头文件（受 `tests/test_cpp_layering.py` 锁定）。
- pybind11 不允许同一个 `py::class_` 定义跨翻译单元链式延续；轨迹与遥操作绑定
  分别通过 `bindings_common.hpp` 的 `ReopenedClass<IkPlannerCore>` 与 `ReopenedClass<RtLoopCore>` 按 pybind11
  3.1 的 `cpp_function(name, is_method, sibling)` / `staticmethod` / `PyProperty_Type` 语义重新打开已注册类型，
  行为与原先 `.def` / `.def_static` / `.def_property_readonly` 链一致。
- **20261125-02/20261125-04 T4** 的视觉绑定位于
  `src/bindings/bindings_vision.cpp`，由 `register_vision(py::module_&)` 在
  `bindings.cpp` 中注册；视觉内核源文件为 `src/perception/vision_cloud_core.cpp`。
  `_ellipse_erode/_ellipse_dilate` 只是对拍诊断入口，生产路径调用融合后的
  ROI 内核。
- **20261124-04** 的轨迹绑定写入 `src/bindings/bindings_traj.cpp`，不要回写到
  `src/bindings/bindings_planner.cpp` 或模块根文件。

## 编译

沿用既有 build 目录与缓存，不新建 build 目录、不更换生成器：

```bash
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build \
  /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j
```

`.so` 由 `LIBRARY_OUTPUT_DIRECTORY` 输出到 `cpp_core/`。
