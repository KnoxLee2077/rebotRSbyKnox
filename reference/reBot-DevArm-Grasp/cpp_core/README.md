# cpp_core 模块导航与绑定落点（20261125-04 T1）

`_rebot_cpp_core` 是 C++ 数值/实时内核扩展。Python 门面是
`cpp_core/__init__.py`；所有后端默认仍为 `python`，显式请求 `cpp` 且能力
不满足时必须在上电前抛错，禁止静默回退。

## 模块表

| 模块 | 头文件 | 源文件 | 绑定文件 | Python 门面/接入 | 对拍测试 | 默认开关与状态 |
|---|---|---|---|---|---|---|
| IK/选解 `IkPlannerCore` | `include/ik_planner_core.hpp` | `src/ik_planner_core.cpp` | `src/bindings_planner.cpp` | `cpp_core.build_planner`、`utils/cpp_backend.py` | `tests/test_cpp_ik_planner_parity.py` | `robot.motion_smoothing.planner_backend: python`；`cpp` 待 20261125-04 T3 有支撑灰度 |
| SE3 插值 `se3_interp` | `include/ik_planner_core.hpp` | `src/ik_planner_core.cpp` | `src/bindings_planner.cpp` | 由需要原生几何辅助的绑定/测试使用 | `tests/test_cpp_ik_planner_parity.py` | 无独立开关；纯计算函数 |
| 平滑轨迹 `plan_phase_sync_ptp` / `plan_blended_lift_return` | `include/smooth_traj_core.hpp`（接口在 `ik_planner_core.hpp` 声明） | `src/smooth_traj_core.cpp` | `src/bindings_traj.cpp` | `utils/grasp_flow.py` 经 `utils/cpp_backend.py` 薄分发 | `tests/test_preview_smooth.py`、相关 smooth/descend 测试 | `direct_outbound_phase_sync` / `direct_return_blended_arc` 均 `false`；归任务书 20261124-04 管 |
| RT 共享状态 `RtSharedState` | `include/seqlock_vec.hpp` | 头文件内实现 | `src/bindings_rt.cpp` | `utils/rt_state_proxy.py` | `tests/test_rt_state_proxy.py` | 仅随 `rt_backend=cpp` 使用 |
| 电机 sink（`MotorSink`/`AbiMotorSink`/`MockMotorAbi`/`PyCallbackMotorSink`） | `include/rt_loop_core.hpp` | `src/rt_loop_core.cpp` | `src/bindings_rt.cpp` | `utils/rt_backend.py` | `tests/test_rt_loop_core.py` | `MockMotorAbi` 离线；硬件 ABI 只在上电前 ABI 探测通过后构造 |
| 500 Hz 环 `RtLoopCore` | `include/rt_loop_core.hpp` | `src/rt_loop_core.cpp` | `src/bindings_rt.cpp` | `utils/rt_backend.py`、`drivers/robot/grasp_driver.py` | `tests/test_rt_loop_core.py`、`tests/test_rt_integration.py` | `robot.motion_smoothing.rt_backend: python`；`cpp` 待 20261125-04 T5 分级实机验证 |
| 视觉点云/旋转清理 | `include/vision_cloud_core.hpp` | `src/vision_cloud_core.cpp` | `src/bindings_vision.cpp` | `utils/base_frame_grasp.py` 动态分发（含 `mask_cloud_base`、`measure_local_table_z`、`fit_table_plane_base` 等）；`cpp_core.vision_available()` 能力探测 | `tests/test_cpp_vision_cloud_parity.py` | `_USE_CPP_VISION=False` 默认关闭；`--cpp-vision`/`--fast` 显式启用，缺失即 fail-closed |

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
  单次 GIL 释放内完成 Pinocchio 批量 FK、自适应扫掠顶点位移加密（`<=10` 轮迭代）及全部扫掠部件世界 OBB `(r_mats, centers, sizes)` 输出，可直喂 `rust_core::obb_grid_counts_batch`；由 `pick_and_place.closed_loop.corridor_native_backend` 显式开启（默认 `false`，fail-closed）。
- 对拍门禁见 `tests/test_cpp_ik_planner_parity.py::T5BatchAndCorridorParityTests` 与 `tests/test_place_path_shadow_audit.py::test09_corridor_native_plus_rust_parity`。

## 绑定拆分规则

- `src/bindings.cpp` 只保留 `PYBIND11_MODULE`、构建信息以及
  `register_planner` / `register_rt` / `register_traj` / `register_vision`
  四处注册调用。
- 共享转换/辅助函数放在 `src/bindings_common.hpp`（`inline`）。
- pybind11 不允许同一个 `py::class_` 定义跨翻译单元链式延续；轨迹绑定
  通过 `bindings_common.hpp` 的 `ReopenedClass<IkPlannerCore>` 按 pybind11
  3.1 的 `cpp_function(name, is_method, sibling)` 语义重新打开已注册类型，
  行为与原先 `.def` 链一致。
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
