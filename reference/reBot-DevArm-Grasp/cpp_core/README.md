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
| 视觉点云/旋转清理 | `include/vision_cloud_core.hpp` | `src/vision_cloud_core.cpp` | `src/bindings_vision.cpp` | `utils/base_frame_grasp.py` 动态分发；`cpp_core.vision_available()` 能力探测 | `tests/test_cpp_vision_cloud_parity.py` | `_USE_CPP_VISION=False` 默认关闭；显式启用但 API 缺失即 fail-closed |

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
