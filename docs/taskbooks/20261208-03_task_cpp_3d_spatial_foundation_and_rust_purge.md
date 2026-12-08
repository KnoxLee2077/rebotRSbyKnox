# 任务书 20261208-03：纯 `cpp_core` 统一 3D 空间建模地基重构、`rust_core` 全量回收清退与 VLA/抓取 3D 防撞接通

> **文档性质**：架构重构与工程落地任务书（**本轮定稿未修改任何业务源码**）
> **基线日期**：`2026-12-08` ｜ **分支**：`feat/cpp-rt-core` ｜ **基线 Commit**：`5195314`（前置须先固化工作区 `20261208-02` 在途改动）
> **关联前序任务书**：`20261128-05`、`20261129-03`、`20261130-03`、`20261201-02`、`20261204-01`、`20261208-02`
> **预估代码规模**：新增 C++20/Python/单测 `~4,950` 行；物理清退 `rust_core/`、`rebot-estop-guard` 及双语言胶水 `~7,450` 行（**净减 `~2,500` 行**，彻底收敛为 `Python + cpp_core` 单一原生栈）

---

## 给人看的白话导读

### 一句话背景
仓库里虽然写过 `6,979` 行 `rust_core` 的 3D 体素和网格代码，但它们在配置里 **100% 默认关闭**，而且在最关键的 VLA 真机运行入口 [smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L510) 中，3D 防撞走廊 `corridor_grid` 实际上永远是 `None`；主抓取链路也只认识“一张无限平桌面”和“方块顶面 8 mm 薄切片”。这导致两个后果：一边白白背着 `Cargo + maturin` 两套原生编译链，另一边 VLA 训练/推理和多物体复杂桌面抓取根本没有真正的 3D 空间地基可用。本任务书直接把全部 3D 算子用纯 C++20 收回 `cpp_core`，补齐**桌面 3D 物体实例分割**和**目标局部 `2 mm` 表面法向 + 6-DoF Antipodal 抓点采样**两大核心地基，直接打通 VLA 真机 3D 安全护盾与主抓 3D 邻域防撞，最后把 `rust_core/` 整目录和冗余开关删干净。

### 一表速览

| 主题 | 编号 | 发现的问题（实测证据） | 一句话怎么改 | 改完肉眼/手感看到什么变化 |
|---|---|---|---|---|
| 隔离与零拷贝环境场 | `T0` | `IkPlannerCore` 只认识平桌面 `tz_a/b/c`；C++ 缺统一线程与场视图 | 先固化 `20261208-02` 基线，新增 `thread_pool.hpp` 与 `env_field_view.hpp` | 为所有 C++ 规划/视觉模块装上同一张 3D 空间“地图接口”，不抢 500 Hz RT 核 |
| 全桌 3D 空间地基 | `T1~T2` | 滤波/体素/ESDF/活体地图散落 Rust 与 Python；无桌面 3D 实例表 | 新增 `spatial_3d_core` 落地全套体素/ESDF/`M3D1`/活体地图与 3D 物体分割 | 单帧建出 3D 占据与精确 ESDF，并自动吐出每个物体的 3D 包围盒、顶高与邻物净距 |
| 局部 `2 mm` 抓点与专用拟合 | `T3~T4` | 主抓仅看 8 mm 顶面薄层；放置栅格/杯口/ICP 还在 Rust 里 | 新增 `object_geometry_core`（`2 mm` 多帧表面 + PCA 法向 + Antipodal + 放置/杯口/ICP） | 能直接贴着斜坡、圆柱杯、异形件表面找平行夹爪对偶抓点，并收编全部 Rust 算子 |
| 拆掉跨语言墙 | `T5` | `corridor_audit.py` 来回搬运上千个 OBB；`evaluateCandidatesBatch` 盲于障碍 | 拆分 `IkPlannerCore`；C++ 内存内直连 `Pinocchio + Coal + EnvFieldView` | 一次 C++ 无 GIL 调用同时验完逆解、相机支架碰撞和 3D 邻域障碍净空 |
| 接通 VLA 护盾与主抓选解 | `T6` | `smolvla_live.py:510` `corridor_grid` 恒为 `None`；主抓选解不避邻物 | Stage 0 自动建 3D 走廊喂给 VLA 护盾；`--grasp-3d` 接通主抓 3D 避障与 Antipodal | 真机跑 VLA 挥向旁边水杯/容器壁时护盾 `<1 ms` 硬拦停；抓前选解主动绕开邻物 |
| 切流、删 Rust 与 AST 封口 | `T7~T9` | 9 个业务模块仍指着 `rust_core`；`rebot-estop-guard` 永不上电 | 全仓切到 `cpp_core`，整删 `rust_core/` 与旧开关，重写对拍单测与 AST 门禁 | 仓库少掉近 7,500 行冗余 Rust 代码，仅保留单一 `CMake` 编译 `_rebot_cpp_core.so` |

### 分组细讲

1. **第一组：打牢纯 C++ 全桌 3D 空间地基（`T0~T2`）**
   - **原来是什么样**：[ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L105-L108) 和 [smooth_traj_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L35-L45) 里的 C++ 规划器只收三个平桌面系数 `tz_a, tz_b, tz_c`；`scene_3d`、`corridor_audit`、`live_world_map` 则是各自独立的 Python/Rust 实现，互不相通。
   - **要解决什么**：把整个桌面 `8 mm` 尺度（单帧射线三态网格、多视角活体地图、精确 3D ESDF 距离场、`M3D1` 表面网格）统一收进 `cpp_core/spatial_3d_core`，并新增一张**“桌面 3D 物体实例表”**。
   - **怎么解决**：在 `T0` 建立 `EnvFieldView`（零拷贝借用网格与 ESDF 内存指针），在 `T1~T2` 用纯 C++20 实现 Felzenszwalb 线性时间精确 3D EDT、活体 Log-Odds 集成（保护薄壁不被深度抖动挖穿）以及 26-邻域 3D 物体分割 + 水平 PCA 包围盒与邻物净距计算。
   - **改完看到什么变化**：以后无论是在 Web 查看器看 3D 桌面、给 VLA 建护盾还是给抓放做全局定位，用的都是同一份 C++ 3D 地图和同一份 3D 物体列表，不再东拼西凑。

2. **第二组：补齐目标局部 `2 mm` 真 3D 抓取几何与任务拟合（`T3~T4`）**
   - **原来是什么样**：[ik_geometry.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_geometry.py#L201-L278) 只拿最高 `8 mm` 点云拟合二维矩形，默认所有物体都是平顶立柱；而放置多 `yaw` 栅格、笔筒口沿拟合、双视角 ICP/NBV 又压在 `rust_core` 里默认关闭。
   - **要解决什么**：让系统真正看懂异形件的 3D 表面法向与可夹持棱面，并把剩余全部 Rust 几何核一并收回 C++。
   - **怎么解决**：在 `object_geometry_core` 里建一个只覆盖目标周边 `16 cm` 的 **`2 mm` 高分辨率局部体素表面融合器**，结合手腕移动时的多帧深度补全局部盲区；用 Eigen `3×3` 闭式特征值分解算表面法向与曲率，并采样平行夹爪 `6-DoF Antipodal` 摩擦锥对偶接触点对；同时把 `place_grid`、`container_rim`（Kåsa + Huber-IRLS）、`KdTree3` + 截断 ICP/NBV 全部迁入。
   - **改完看到什么变化**：遇到斜倒瓶身、杯沿、把手或不规则工具时，C++ 能给出贴合真实 3D 曲面的侧抓/斜抓位姿，不用再靠“顶心硬插 `26 mm`”碰运气。

3. **第三组：拆掉跨语言墙，把 3D 地基真正接进 VLA 护盾与主抓选解（`T5~T6`）**
   - **原来是什么样**：[corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L586-L678) 跑一次轨迹审计要先在 C++ 算完 OBB 拷回 Python，再丢给 Rust 算体素计数；[smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L510) 真机跑 VLA 时干脆没建 `corridor_grid`，只能防桌面 `z=0`；主抓 `evaluateCandidatesBatch` 也没连 Coal 自碰撞和相机支架包络。
   - **要解决什么**：让轨迹审计和候选选解在 C++ 内存里**一步闭环**，同时填平 VLA 真机 3D 防撞的空洞。
   - **怎么解决**：把 `IkPlannerCore` 内部冗余的走廊逻辑拆出，新增 `auditTrajectoryCorridorNative` 和带 `env_field` 的 `evaluateCandidatesBatch`；在 `SmolVlaLiveOrchestrator` Stage 0 抵达交接位前后自动拍帧建出 C++ 3D 三态地图并生成目标豁免盒（免误杀目标自己），喂给每步 `H=8` 护盾校验，并在抓完回 `ready` 后自动做前后 3D 对比评测。
   - **改完看到什么变化**：真机训/测 VLA 时，如果模型输出把爪子或相机扫向旁边水杯/容器壁，护盾会在进 500 Hz 环前直接硬拦截并柔刹保住位置；主抓选解也能自动避开旁边物体和相机支架盲区。

4. **第四组：切流收口与彻底删净 `rust_core` 历史包袱（`T7~T9`）**
   - **原来是什么样**：`utils/` 下有 9 个文件带着 `use_rust` / `rust_core` 分支，加上 `rust_core/` 全套目录（含 `623` 行永不上电的 `rebot-estop-guard` 原型）。
   - **要解决什么**：全面切流至 `cpp_core` 并彻底清除 `rust_core`，避免长期双栈维护与依赖冲突。
   - **怎么解决**：9 个模块统一切为 `use_cpp` / `cpp_backend`，整目录物理删除 `rust_core/` 并清除 `default.yaml` / `main.py` / `live_ui.py` / `estop_offline_check.py` 中全部 Rust 选项，把原有 Rust 对拍单测全部重写为纯 C++ 3D 门禁测试，并加上 AST 禁止任何代码再 `import rust_core`。
   - **改完看到什么变化**：整套项目回到极简的 **`Python + 单个 _rebot_cpp_core.so`** 架构，再也不需要配置 Rust 工具链或记两套编译命令。

> [!NOTE]
> **现场使用边界提醒（非代码可消除的硬件物理约束）**：Orbbec Gemini 305 存在 `<14 cm` 近距深度盲区，VLA 交接位构建 3D 走廊时务必确保相机光心在交接观测点距桌面物体保持 `>=14 cm` 斜视可见（如默认 `handoff_height_m: 0.12 m` 叠加上腕偏置与斜视距离）；同时请保持 `20261201-03` 校准后的 `hand_eye.npz` 与 `table_z_m` 基线一致，勿混用旧手眼矩阵。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 环境、路径与命令真源

| 项 | 唯一指定路径 / 命令 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 主控/离线测试 Python | `/home/knox/miniforge3/envs/rebot/bin/python` |
| VLA 隔离环境 Python | `/home/knox/miniforge3/envs/rebot-vla/bin/python` |
| C++20 编译命令 | `/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j` |
| Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md) |

### 0.2 架构与语言边界裁决（单列）

1. **纯 `cpp_core` 单一原生内核裁决**：
   - 正式废弃 `Cargo / maturin / PyO3` 构建链与 `_rebot_rust_core` 扩展；所有经实测 `>=10 ms` 的 3D 建图、局部表面几何、接触采样与走廊碰撞热点，统一编译进 [CMakeLists.txt](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L42-L60) 定义的单一产物 `cpp_core/_rebot_cpp_core.cpython-312-x86_64-linux-gnu.so`。
   - 仅使用现有环境已钉死的 `C++20 (g++ 15.3.0) + Eigen 5.0.1 + Pinocchio 4.1.0 + Coal + pybind11 3.1.0` 与 C++20 标准库 `std::thread`，**严禁引入 PCL / Open3D / OpenCV C++ / OpenMP 等任何新 C++ 外部库**。
   - **完全符合 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L55-L71)「C++ 准入六条」**：所有迁入算子均满足实测 `>=10 ms` 或处于批量选解热路径；全量保留 Python `<1e-9 / <1e-12` 对拍真源；所有新开关默认 `false`、缺失能力上电前 fail-closed；L3/L4 策略权重（如 `ScorePolicy`、VLM 偏置、重试路由）严格留在 Python。

2. **`rust_core` 16 + 1 全量资产处置映射表**：

| # | 原 `rust_core` 导出/资产 | 原 Rust 源码定位 | 迁入的纯 C++ 目标（`cpp_core`） | 保留的 Python 对拍基准 | 对拍精度门禁 |
|---|---|---|---|---|---|
| 1 | `neighbor_support_filter` | `scene3d.rs:148` | `spatial_3d_core::neighborSupportFilter` | [scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L465-L510) | `bit-exact` |
| 2 | `TemporalMedian` | `scene3d.rs:187` | `spatial_3d_core::TemporalMedian` | [scene_3d_calib.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L45) / [place_scan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_scan.py#L248-L320) | `bit-exact (float32)` |
| 3 | `backproject_pixels` | `scene3d.rs:365` | `spatial_3d_core::backprojectPixels` | [scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L513-L540) | `< 1e-12` |
| 4 | `build_voxel_esdf_core` | `scene3d.rs:557` | `spatial_3d_core::buildVoxelEsdfCore` | [scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L959-L1150) | `grid/occ/unk bit-exact; esdf < 1e-5` |
| 5 | `build_mesh_packed` | `scene3d.rs:1400` | `spatial_3d_core::buildMeshPacked` | [scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L547-L850) (`M3D1`) | 顶点 `< 1e-6`, 三角索引一致 |
| 6 | `build_planning_tristate_grid_core` | `tristate_voxel.rs:210` | `spatial_3d_core::buildPlanningTriStateGridCore` | [corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L74-L235) | `bit-exact` |
| 7 | `obb_grid_counts_batch` | `tristate_voxel.rs:381` | `spatial_3d_core::obbGridCountsBatch`（直调 `EnvFieldView`） | [corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L473-L513) | `bit-exact` |
| 8 | `PersistentWorldMapCore`（9 方法） | `tristate_voxel.rs:502` | `spatial_3d_core::PersistentWorldMapCore` | [live_world_map.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L177-L580) (`PyPersistentWorldMap`) | `grid/logodds bit-exact; esdf < 1e-5` |
| 9 | `occ_connected_components_stats_core` | `scene3d.rs:2555` | `spatial_3d_core::occConnectedComponentsStatsCore` | [scene_3d_calib.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L612-L620) | 连通块体素数完全一致 |
| 10 | `place_grid_build` | `place_grid.rs:70` | `object_geometry_core::placeGridBuild` | [place_surface.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L465-L580) | `< 1e-9` |
| 11 | `place_grid_finish` | `place_grid.rs:425` | `object_geometry_core::placeGridFinish` | [place_surface.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L643-L690) | `obstacle bit-exact; H_res < 1e-9` |
| 12 | `place_evaluate_yaws_batch` | `place_grid.rs:805` | `object_geometry_core::placeEvaluateYawsBatch` | [place_surface.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L798-L880) | `< 1e-9` |
| 13 | `inspect_in_hand_object_core` | `container_rim.rs:386` | `object_geometry_core::inspectInHandObjectCore` | [container_place.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L626-L770) | `< 1e-6` |
| 14 | `fit_cylinder_rim_core` | `container_rim.rs:637` | `object_geometry_core::fitCylinderRimCore` | [container_place.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L420-L489) | `< 1e-9` |
| 15 | `fit_rim_locked_radius_core` | `container_rim.rs:818` | `object_geometry_core::fitRimLockedRadiusCore` | [container_place.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L491-L601) | `< 1e-9` |
| 16 | `symmetric_nn_stats_core` / `trimmed_icp_rigid` / `nbv_visibility_gain_batch` | `scene3d.rs:2443,2137,2326` | `object_geometry_core::{symmetricNnStatsCore, trimmedIcpRigid, nbvVisibilityGainBatch}` | [scene_3d_nbv_core.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_core.py#L365-L450,L1435-L1760) | `< 1e-9` / `int bit-exact` |
| 17 | `rebot-estop-guard` 二进制 (`623` 行) | `rebot_estop_guard/src/main.rs` | **直接物理删除，不迁 C++**（`RtLoopCore::native_owned_branch` 已提供 500 Hz 零 GIL 原生急停柔刹） | — | 全仓零引用 |

3. **L0~L5 分层与登记裁决**：
   - **C++ 新增文件均属 L1**：`cpp_core/include/{thread_pool,env_field_view,spatial_3d_core,object_geometry_core}.hpp`、`cpp_core/src/{spatial_3d_core,object_geometry_core,ik_corridor_eval,bindings_spatial3d,bindings_geometry3d}.cpp`。
   - **唯一新增 Python 模块（L1）**：`reference/reBot-DevArm-Grasp/utils/local_surface_3d.py`——承载桌面 3D 物体实例分割（`extract_tabletop_objects_3d`）与目标局部 `2 mm` 表面融合 / PCA 法向 / 6-DoF Antipodal 抓点采样的纯 NumPy `<1e-9` 对拍基准与 C++ 分发门面。**只允许 import `numpy, math, dataclasses, typing, cpp_core, utils.vision_cloud_math`**，严禁依赖 L2+ 模块；同步登记 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L27) 与 [test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L20)。
   - **清理外部层级与冻结例外红线**：从 [test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L44) 移除 `"rust_core": 1`，并把 `test_rust_core_facade_stays_l1` 替换为 `test_zero_rust_core_references_remain`；`FROZEN_EXCEPTIONS` 保持现有 2 项只减不增。

### 0.3 严禁触碰清单与默认回退边界（单列）

1. **严禁触碰的在途/锁定模块**：
   - **零改动 500 Hz 实时与遥操作核**：严禁修改 `cpp_core/{include,src}/{rt_loop_core,teleop_core,seqlock_vec}.*`、`bindings_rt.cpp`、`utils/teleop_*.py`；
   - **零破坏上游锁定真源**：严禁修改或删除 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 校验的上游锁定文件（`scripts/graspnet_camera_demo.py`、`reference/reBotArm_control_py/**`）；白名单文件（`config/default.yaml`、`scripts/main.py`、`.gitignore`）改动必须更新 `ALLOWED_LOCAL_MODS` 注释；
   - **严禁触碰三大历史已证伪禁区**：`side_observe_azimuth_blend=0`；禁止恢复 J1 `tau_i`/`fs_assist_nm`；禁止在 `_monitor_tick` 伪造 `0.0` 或豁免 `tests/test_gripper_safety.py`。
2. **默认关闭与逐位不变范围**：
   - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 中所有新增/改名 3D 开关默认**全部 `false`**：
     - `scene_3d.cpp_backend: false`
     - `pick_and_place.closed_loop.cpp_backend: false`
     - `pick_and_place.container.cpp_backend: false`
     - `grasp_pipeline.grasp.attitude_select.enable_3d_env_gate: false`
     - `grasp_pipeline.grasp.attitude_select.enable_antipodal_3d: false`
     - `smolvla_hybrid.enable_3d_corridor: false`
   - 不得向 `yolo.custom_classes` 注入任何新词表；默认裸跑 `main.py`、`main.py --legacy`、`tools/teleop_collect.py`、`tools/smolvla_live.py` 行为保持逐位一致。
3. **Fail-Closed 与运行期安全回退**：
   - 任何显式开启上述 C++ 3D 开关（CLI 或 YAML）但 `_rebot_cpp_core.so` 缺失/缺符号、或检测到外部配置残留已废弃的 `rust_backend` / `estop.rust_guard` 键、或与 `--no-estop`/`--stop`/`--teach` 互斥时，必须在**电机上电前 `exit 2` / `ValueError` 拒绝启动**，严禁静默降级；
   - 运行期任何 3D 走廊拦截、IK 失败或阴影未知超限，**绝不在半空松爪**，携物时保持夹持并安全退回 `ready` 或原地刚性保持。

---

## 一、现状痛点与量化依据

| 编号 | 现状与痛点 | 源码 / 实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | **VLA 真机护盾 3D 走廊实为悬空占位符** | [tools/smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L510) & [L534](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L534) 传 `corridor_grid=hw.get("corridor_grid")`，真机 `--live` 下恒为 `None`，导致 [smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L309-L316) 的 `audit_trajectory_corridor` 全程被跳过，VLA 只防桌面 `z=0` 而不防旁边水杯/容器壁 | `T5, T6` |
| **P2** | **`cpp_core` 所有规划/选解结构体焊死无限平桌面，且未联动 Coal 碰撞与相机支架盒** | [ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L105-L108) `CandEvalConfig` 与 [smooth_traj_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L35-L45) `TableGateCtx` 只有 `tz_a, tz_b, tz_c`；`evaluateCandidatesBatch` 完全不调同类 `col_geom_`（`L334`），也不验 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1103-L1105) 的 `camera_box_tcp` `[45, 98, 42] mm` | `T0, T5, T6` |
| **P3** | **跨语言“C++ → Python → Rust → Python”夹心序列化拖慢走廊审计** | [corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L586-L713) 先调 C++ `audit_swept_corridor_kinematics` 返回数千个 `(3×3, 3, 3)` double 数组回 Python，再由 Python 持有 GIL 灌入 `obb_grid_counts_batch` 并解包为 Python `dict` | `T0, T5, T7` |
| **P4** | **主抓感知仍停留在“2D 掩码 + 8 mm 顶面薄切片”伪 3D，缺物体实例表与局部法向/Antipodal 采样** | [ik_geometry.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ik_geometry.py#L201-L278) 只取 `top_band_m=0.008` 拟合平面矩形、`insertion_depth_m=0.026`；[vision_cloud_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/vision_cloud_core.hpp#L15-L57) 仅 58 行无状态函数，无法支撑异形物或“多物紧邻”避障 | `T2, T3, T6` |
| **P5** | **`rust_core` 6,979 行零生产在役，还附带永不上电的 `rebot-estop-guard`** | [lib.rs](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/lib.rs#L15-L39) 16 项导出在 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L942,L1042) 默认全 `false`，`estop.rust_guard`（`L856`）遇 `true` 直接 `exit 2`，导致双工具链长期空转 | `T1, T2, T4, T7, T8, T9` |
| **P6** | **`IkPlannerCore` 单类实现近 3,000 行，耦合度过高** | `ik_planner_core.cpp`（`1,492` 行）+ `smooth_traj_core.cpp`（`1,456` 行）全挤在同一个 C++ 类里，扩展走廊/3D 场检查继续往单个 `.cpp` 塞代码将难以维护 | `T5` |

### 架构收敛示意图（Before vs After）

```text
[Before: 三语言割裂 + 平桌面眼罩 + VLA corridor_grid=None]
  Python (主控/VLA) ──► C++ IkPlannerCore (只看 tz_a*x+tz_b*y+tz_c，不看 Coal/3D 场)
        │                                     ▲
        ├─► C++ 算 OBB ─► 拷回 Python ─► Rust obb_grid_counts_batch ─► 拷回 Python (仅 place_plan 用)
        └─► tools/smolvla_live.py: corridor_grid = None (真机 3D 避障完全空转！)

[After: 纯 cpp_core 单栈 + 双尺度 3D 地基 + EnvFieldView 直连 VLA 与抓取]
  Python L3/L4 (SmolVLA 护盾 / 主抓选解 / Place / Scene3D，零 Rust 依赖)
        │ 零拷贝 NumPy 指针 + C++20 std::thread 池 (全程 0 GIL)
        ▼
  ┌───────────────────────────────── _rebot_cpp_core.so ──────────────────────────────────┐
  │ 1. spatial_3d_core (全桌 8mm 地基)      2. object_geometry_core (局部 2mm 接触与拟合) │
  │    - 时序中值 / 8邻域 / 反投影 / M3D1      - LocalRoiSurfaceFuser (80^3 @ 2mm 多帧)   │
  │    - 单帧三态体素 + 精确 3D EDT/ESDF       - Eigen 3x3 闭式法向/曲率 + 6DoF Antipodal │
  │    - PersistentWorldMapCore (Log-Odds)     - place_grid / container_rim / KdTree+ICP  │
  │    - extract_tabletop_objects_3d           └───────────────────┬──────────────────────┘
  └───────────────────┬────────────────────────────────────────────┘
                      ▼  零拷贝 EnvFieldView (grid + esdf + target_exempt_obb + cam_box)
  3. IkPlannerCore + ik_corridor_eval + Coal 刚体/相机支架引擎 (一步同时验 IK + 支架 + 3D 障碍)
```

---

## 二、分项实施规范（`T0..T9`，代码级详版）

### `T0`：前置隔离确认、C++20 确定性线程池与统一只读 3D 环境场 `EnvFieldView`（`~260 行`）

1. **前置基线与零碰撞隔离检查**：
   - 在改动任何代码前，检查工作区 `git status -s`：当前工作区若存在 `20261208-02`（`rt_loop_core` / `teleop_core` / `teleop_native`）未提交改动，必须先由管理员或按 `20261208-02` 门禁单独提交固化，再创建或继续在 clean 工作树上实施本任务书；本任务书 **0 行触碰 `rt_loop_core.*`、`teleop_core.*`、`seqlock_vec.hpp`、`bindings_rt.cpp`、`utils/teleop_*.py`**。
2. **新增 `cpp_core/include/thread_pool.hpp`（`~95 行`）**：
   - 替代 Rust `rayon` 的轻量、无外部依赖 C++20 工作队列，严格限定并发核数以保护 500 Hz `RtLoopCore` 实时线程不被抢占：
   ```cpp
   #pragma once
   #include <algorithm>
   #include <atomic>
   #include <condition_variable>
   #include <cstddef>
   #include <exception>
   #include <functional>
   #include <mutex>
   #include <thread>
   #include <vector>

   namespace rebot {

   class BoundedWorkerPool {
    public:
     static BoundedWorkerPool& instance();
     int numThreads() const { return static_cast<int>(workers_.size()) + 1; }

     template <typename Fn>
     void parallelFor(std::size_t n, std::size_t min_grain, Fn&& fn);

    private:
     BoundedWorkerPool();
     ~BoundedWorkerPool();
     // 线程数上限：clamp(hw_concurrency / 2, 2, 8)，留出半数物理线程与全部实时核余裕
     std::vector<std::thread> workers_;
     ...
   };

   template <typename Fn>
   inline void parallel_for(std::size_t n, std::size_t min_grain, Fn&& fn) {
     if (n == 0) return;
     if (n < std::max<std::size_t>(min_grain, 1)) {
       for (std::size_t i = 0; i < n; ++i) fn(i);
       return;
     }
     BoundedWorkerPool::instance().parallelFor(n, min_grain, std::forward<Fn>(fn));
   }

   }  // namespace rebot
   ```
   - 异常安全：任意工作线程抛异常时通过 `std::exception_ptr` + `std::atomic<bool> failed` 安全传回调用线程重抛，绝不在无锁释放 GIL 后吞异常或崩溃。
3. **新增 `cpp_core/include/env_field_view.hpp`（`~165 行`）**：
   - 统一封装平面桌高、零拷贝三态体素指针、零拷贝 ESDF 指针、目标豁免 OBB 与相机支架盒：
   ```cpp
   #pragma once
   #include <Eigen/Dense>
   #include <cmath>
   #include <cstdint>

   namespace rebot {

   inline constexpr uint8_t kVoxelUnseen = 0;
   inline constexpr uint8_t kVoxelFree   = 1;
   inline constexpr uint8_t kVoxelOcc    = 2;
   inline constexpr uint8_t kVoxelShadow = 3;
   inline constexpr uint8_t kVoxelStale  = 4;

   struct PlanarFloorSpec {
     bool enabled = false;
     double tz_a = 0.0, tz_b = 0.0, tz_c = 0.0;  // table_z(x,y) = tz_a*x + tz_b*y + tz_c
     double tableZ(double x, double y) const { return tz_a * x + tz_b * y + tz_c; }
   };

   struct Obb3d {
     Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
     Eigen::Vector3d center = Eigen::Vector3d::Zero();
     Eigen::Vector3d size_m = Eigen::Vector3d::Zero();  // 全边长 (sx, sy, sz)

     bool containsPoint(const Eigen::Vector3d& p, double pad_m = 0.0) const {
       const Eigen::Vector3d loc = R.transpose() * (p - center);
       const Eigen::Vector3d half = 0.5 * size_m + Eigen::Vector3d::Constant(pad_m);
       return (loc.array().abs() <= half.array() + 1e-12).all();
     }
   };

   struct BorrowedTriStateView {
     const uint8_t* data = nullptr;  // row-major (nx, ny, nz) C-contiguous
     Eigen::Vector3d origin_m = Eigen::Vector3d::Zero();
     int nx = 0, ny = 0, nz = 0;
     double voxel_size_m = 0.008;
     bool valid() const { return data != nullptr && nx > 0 && ny > 0 && nz > 0 && voxel_size_m > 0.0; }
   };

   struct BorrowedEsdfView {
     const float* esdf_m = nullptr;  // row-major (nx, ny, nz) C-contiguous
     Eigen::Vector3d origin_m = Eigen::Vector3d::Zero();
     int nx = 0, ny = 0, nz = 0;
     double voxel_size_m = 0.008;
     bool valid() const { return esdf_m != nullptr && nx > 0 && ny > 0 && nz > 0 && voxel_size_m > 0.0; }
     double queryTrilinear(const Eigen::Vector3d& p) const;
   };

   struct ObbVoxelCounts {
     int64_t free = 0, occ = 0, shadow = 0, unseen = 0, out = 0, intersecting = 0;
     int64_t occ_exempted = 0;
   };

   struct EnvFieldView {
     PlanarFloorSpec floor;
     BorrowedTriStateView tristate;
     BorrowedEsdfView esdf;
     bool has_target_exempt = false;
     Obb3d target_exempt_obb;
     double target_exempt_pad_m = 0.012;
     bool has_camera_box_tcp = false;
     Eigen::Vector3d cam_box_size_m = Eigen::Vector3d::Zero();
     Eigen::Vector3d cam_box_offset_from_cam_m = Eigen::Vector3d::Zero();

     // 与 corridor_audit.py:_obb_grid_counts (L475-L512) 逐位一致的 tol = 0.5*size + 0.5*vs 判据
     ObbVoxelCounts countObbVoxels(const Eigen::Matrix3d& R,
                                   const Eigen::Vector3d& center,
                                   const Eigen::Vector3d& size_m,
                                   bool apply_target_exempt) const;
   };

   }  // namespace rebot
   ```
   - **向后兼容细节**：`countObbVoxels` 在计算 `lo_f/hi_f` 与 `tol = 0.5 * size_m + 0.5 * vs` 时，必须逐位对齐 [corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L475-L512)（含 `ceil(lo_f - 1e-9)`、`floor(hi_f + 1e-9)`、`abs(local) <= tol + 1e-12`、空交集时 `out = 1`）。当 `apply_target_exempt == true` 且 `has_target_exempt == true` 时，若某个体素中心落入 `target_exempt_obb.containsPoint(voxel_center, target_exempt_pad_m)`，则将该 `OCC`（或 `SHADOW`）体素归入 `occ_exempted` 而非硬障碍，从而防止抓指接近待抓目标本体时被自身掩码体素误杀。

---

### `T1`：`spatial_3d_core`（上）—— 深度滤波、三态体素、精确 3D EDT/ESDF 与 `M3D1` 表面网格（`~960 行`）

- **新增文件**：
  - `reference/reBot-DevArm-Grasp/cpp_core/include/spatial_3d_core.hpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/spatial_3d_core.cpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/bindings_spatial3d.cpp`
- **修改文件**：
  - [CMakeLists.txt](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L42-L53)（加入 `src/spatial_3d_core.cpp`、`src/bindings_spatial3d.cpp`）
  - [bindings_common.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_common.hpp#L20-L24)（声明 `void register_spatial3d(py::module_& m);`）
  - [bindings.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp#L18-L22)（调用 `register_spatial3d(m);`）

- **核心 C++ 接口与数学对齐规范**：
  1. `neighbor_support_filter(mm, valid, tol_mm=12.0, rel_tol=0.025, min_count=3)`：
     - 8 邻域遍历，`dv, du in {-1, 0, 1}` 跳过 `(0, 0)`；判定 `valid_nb && std::isfinite(z_nb) && std::abs(z_nb - z) <= std::max(tol_mm, rel_tol * z)`；在 `float32` 精度下执行比较（与 [scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L492-L510) `bit-exact` 对齐），返回 `bool[H, W]` 移除掩码。
  2. `TemporalMedian(window, min_depth_m, max_depth_m)`（C++ 类，暴露 `.push(mm_f32)` 与 `.reset()`）：
     - 环形缓冲保存最近 `window` 帧；有效判定为开区间 `std::isfinite(v) && v > lo_mm && v < hi_mm`；像素并行收集有效样本至栈上 `std::array<float, 32>`（`window > 32` 退回局部 `vector`），用插入排序排序后在 `cnt >= ceil(buf_len / 2.0)` 时输出 `0.5f * (arr[(cnt-1)/2] + arr[cnt/2])`，否则输出 `0.0f` 与 `valid=false`。逐位匹配 [test_rust_core_parity.py](file:///mnt/rebot/rebotRS/tests/test_rust_core_parity.py#L87-L114)。
  3. `backproject_pixels(vs, us, z_m, K, T_cam2base)`：
     - 全程 `double` 精度计算并返回 `(N, 3) float64`，`< 1e-12` 对齐 [scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L513-L540)。
  4. `edt_3d_exact(const uint8_t* occ, int nx, int ny, int nz, double voxel_size_m, std::vector<float>& out_esdf)`：
     - 标准 **Felzenszwalb & Huttenlocher (2012) $O(N)$ 1D 抛物线下包络平方距离变换**，沿 `Z -> Y -> X` 三遍并行扫描（使用 `thread_pool.hpp` 并行外层维度），最后开方并乘 `voxel_size_m`。全零 `occ` 返回统一上限 `float(std::sqrt(double(nx*nx + ny*ny + nz*nz)) * voxel_size_m)`，误差相对 `scipy.ndimage.distance_transform_edt` `< 1e-5`（`float32` 精度内）。
  5. `build_voxel_esdf_core(...)` & `build_mesh_packed(...)`：
     - `build_voxel_esdf_core` 完整接收与原 [scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L993-L1022) 相同的 15 个参数，先执行 6-邻域或 26-邻域（对齐 `ndi.label(occ)` 默认 6-邻域结构元）小簇体素剔除 `object_min_voxels`，再做射线雕刻与 `edt_3d_exact`，返回完全一致的 12 键字典；
     - `build_mesh_packed` 接收与原 [scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L686-L711) 完全相同的 22 个参数，内部融合可选 `neighbor_support_filter`、比例最近邻网格采样、深度断崖撕裂判定及小端序 `M3D1` 二进制封包，返回 `(bytes_packet, info_dict)`。
  6. `build_planning_tristate_grid_core(...)` & `obb_grid_counts_batch(...)`：
     - 精确复刻 [corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L135-L235) 的像素投影 `floor(uf + 0.5)`、射线状态判定与球形结构元膨胀 `inflation_m`；
     - `obb_grid_counts_batch` 内部直接构造 `BorrowedTriStateView` 与 `EnvFieldView` 调用 `countObbVoxels`，返回 `(M, 6) int64` 数组 `[free, occ, shadow, unseen, out, intersecting]`。

---

### `T2`：`spatial_3d_core`（下）—— 活体多视角地图与桌面 3D 物体实例分割地基（`~840 行`）

1. **活体多视角地图 `PersistentWorldMapCore` + 连通域统计（`~520 行`）**：
   - 在 `spatial_3d_core.{hpp,cpp}` 与 `bindings_spatial3d.cpp` 实现 `PersistentWorldMapCore` 与 `occ_connected_components_stats_core`，构造函数 19 个参数及 9 个方法（`integrate_frame, carve_obb, stamp_obb, mark_stale_box, query_obb_batch, export_display, reset, stats, snapshot_arrays`）**签名与返回字段 100% 对齐 [live_world_map.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L591-L707) 与 [scene_3d_calib.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L603-L611)**；
   - 保留 `no_carve_band_m` 表面前方不雕刻保护带（防止薄壁容器边缘因深度抖动被误清除）、`still_qd_rad_s` / `skip_qd_rad_s` 速度门控以及 `dirty_edt_` 惰性 3D ESDF 重算；
   - 额外新增轻量化只读接口 `borrow_arrays()` 返回内部 `grid_state (uint8)` 与 `esdf (float32)` 的非拷贝 `py::memoryview` / `EnvFieldView` 元数据字典，供 `T5/T6` 直接零拷贝传入 `IkPlannerCore`。
2. **新增桌面 3D 物体实例分割地基 `extract_tabletop_objects_3d`（C++ 核 `~180 行` + Python L1 对拍模块 `utils/local_surface_3d.py` `~140 行`）**：
   - **目标**：给 VLA 自动选交接目标、设目标豁免 OBB、区分单目标 vs 多物紧邻桌面、以及抓后自动判别目标是否被成功移走/邻物是否被碰翻提供唯一权威几何表。
   - **C++ / Python 统一签名与输出 schema**：
     ```cpp
     struct TabletopObject3D {
       int object_id = 0;               // 按体素数降序、质心X/Y升序确定性编号
       int n_voxels = 0;
       Eigen::Vector3d centroid_m;
       Eigen::Vector3d aabb_lo_m;
       Eigen::Vector3d aabb_hi_m;
       Eigen::Vector3d obb_center_m;
       Eigen::Matrix3d obb_axes;        // Z = (0,0,1), X/Y = 水平占据投影 PCA 主轴 (det=+1)
       Eigen::Vector3d obb_size_m;      // 沿 obb_axes 全边长
       double z_top_m = 0.0;
       double height_above_table_m = 0.0;
       double nearest_neighbor_dist_m = std::numeric_limits<double>::infinity();
     };

     std::vector<TabletopObject3D> extractTabletopObjects3D(
         const uint8_t* grid_or_occ, bool is_tristate_grid,
         int nx, int ny, int nz,
         const Eigen::Vector3d& origin_m, double voxel_size_m,
         const PlanarFloorSpec& floor,
         double min_height_m = 0.012,
         int min_voxels = 10,
         double merge_gap_m = 0.0);
     ```
   - **核心算法与确定性细节**：
     1. 筛选满足 `z_center - floor.tableZ(x_center, y_center) >= min_height_m` 的所有 `OCC`（`is_tristate_grid ? val == kVoxelOcc : val != 0`）体素；
     2. 在三维网格上做 **26-邻域 BFS 连通域聚类**（若 `merge_gap_m >= voxel_size_m` 则允许 1 格桥接），过滤 `n_voxels < min_voxels` 的孤立噪点；
     3. 对每个簇的所有体素中心计算质心、AABB、最高 `z_top_m`，并对 `(x, y)` 平面做 `2×2` 协方差 PCA（角度规范至 `(-pi/2, pi/2]` 防符号翻转，确保与 Python 对拍 `<1e-9`）得出水平 `obb_axes` 与 `obb_size_m`；
     4. 对任意两物体 `A, B`，先以 AABB 下界剪枝，再对其外表面体素（至少一个 6-邻域非自身簇的体素）计算最小三维欧氏距离 `nearest_neighbor_dist_m`。

---

### `T3`：`object_geometry_core`（上）—— 目标局部 `2 mm` 多帧表面融合、闭式 PCA 法向与 6-DoF Antipodal 抓点核（`~780 行`）

- **新增文件**：
  - `reference/reBot-DevArm-Grasp/cpp_core/include/object_geometry_core.hpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/object_geometry_core.cpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/bindings_geometry3d.cpp`
  - `reference/reBot-DevArm-Grasp/utils/local_surface_3d.py`（L1 纯 NumPy 对拍基准 + `cpp_core` 分发门面）
- **修改文件**：[CMakeLists.txt](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt)、[bindings_common.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_common.hpp)、[bindings.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp) 注册 `register_geometry3d(m)`。

- **三大局部 `2 mm` 几何算子设计**：
  1. **`LocalRoiSurfaceFuser`（固定 $80^3 = 512,000$ 格、`2 mm` 分辨率，总内存仅 ~14 MB）**：
     - 围绕 `roi_center_m` 构建 `16×16×16 cm`（默认 `voxel_size_m = 0.002 m`，支持 `[0.0015, 0.005]`）局部网格；
     - `integrateDepthRoi(depth_mm, K, T_cam2base, mask_or_null, floor, min_depth_m=0.14, max_depth_m=0.85, min_height_above_table_m=0.004)`：只积分落在 ROI 盒内且高于桌面 `4 mm`（排除桌面背景点）的有效深度像素，在体素内累计加权位置重心 `pos_sum / obs_count` 与单位视线均值 `view_dir_sum`（方向：从点指向相机光心）；
     - `extractSurfacePoints(min_obs=1)`：输出高精度亚体素表面点云 `pts_surf (K, 3)` 与视线方向 `view_dirs (K, 3)`；支持单帧直接提点，也支持腕部预观移动途中的 `3~5` 帧融合补洞。
  2. **`estimateSurfaceNormalsPca(pts_surf, view_dirs, radius_m=0.012, min_neighbors=6)`**：
     - 使用 `6 mm` 空间哈希桶（`unordered_map<uint64_t, span>`）加速球邻域检索（实测 `<1 ms` / `3,000` 点）；
     - 对每个点球邻域构造 `3×3` 协方差矩阵，用 `Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>` 求闭式特征值 $\lambda_0 \le \lambda_1 \le \lambda_2$ 与最小特征向量 $\mathbf{n}_i$；若 $\mathbf{n}_i \cdot \mathbf{v}_i < 0$ 则翻转符号朝向观测相机外侧；计算局部表面变化率（曲率指标）$\kappa_i = \lambda_0 / \max(\lambda_0 + \lambda_1 + \lambda_2, 10^{-12})$；邻居不足 `min_neighbors` 标记无效。
  3. **`sampleAntipodalGrasps6dof(pts_surf, normals, curvatures, valid_mask, cfg)`**：
     - **确定性 RNG**：复用与 `vision_cloud_core::fit_table_plane_base` 一致的 `SplitMix64(seed)`，确保固定 seed 下 C++ 与 Python L1 基准逐个候选对齐；
     - **参数结构体 `AntipodalSampleConfig`**：
       - `min_open_m = 0.008`, `max_open_m = 0.084`（对齐 Fin-Ray 张开净距）
       - `mu_friction = 0.45`（摩擦锥半角 $\alpha = \operatorname{atan}(\mu) \approx 24.2^\circ$）
       - `max_curvature = 0.08`（跳过尖刺噪声点）
       - `approach_angles_deg = {0, -25, 25, -45, 45, -65, 65}`（沿接触点对法平面绕闭合轴扫描进刀角）
       - `max_tilt_deg = 85.0`, `fingertip_beyond_tcp_m = 0.029`, `finger_half_thickness_m = 0.008`, `finger_len_m = 0.088`, `finger_half_span_m = 0.045`, `clearance_m = 0.005`
       - `camera_box_tcp` 可选盒与 `T_hand_eye`
       - `num_samples = 400`, `max_out = 24`, `seed = 20261208`
     - **核心筛选与局部碰撞防呆**：
       1. 采样参考点 $\mathbf{p}_i$（且点云法向有效、$\kappa_i \le \text{max\_curvature}$），沿 $-\mathbf{n}_i$ 搜索圆锥半径内的对侧候选点 $\mathbf{p}_j$；
       2. 验证弦向量 $\mathbf{d} = \mathbf{p}_j - \mathbf{p}_i$、宽度 $w = \|\mathbf{d}\| \in [\text{min\_open\_m}, \text{max\_open\_m}]$、单位闭合轴 $\hat{\mathbf{d}} = \mathbf{d} / w$ 满足双侧摩擦锥：$\mathbf{n}_i \cdot \hat{\mathbf{d}} \le -\cos\alpha$ 且 $\mathbf{n}_j \cdot \hat{\mathbf{d}} \ge \cos\alpha$；
       3. 构建标准 ReBot RS 工具系（$\mathbf{x}_{\text{tcp}}$ 为进刀方向、$\mathbf{z}_{\text{tcp}}$ 为夹爪闭合轴，保证 $\det(R)=+1$ 且与 `canonicalize_parallel_gripper_tcp_rotation` 一致）；
       4. **物理安全与防自碰预筛**：硬检 $\text{tilt\_deg} \le \text{max\_tilt\_deg}$、复用与 [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py) 相同的指尖与掌壳离桌硬下界（含桌面平面方程）、检查局部点云 `pts_surf` 是否撞到张开状态左右 Fin-Ray 指片盒（`x_tcp in [-0.065, +0.032]`, `|z_tcp| in [0.5*w + 0.002, 0.5*w + 0.018]`）或掌壳背部（`x_tcp < -0.055`），并检查 `camera_box_tcp` 离桌高度；
       5. 按 `antipodal_score = min(-n_i·d_hat, n_j·d_hat) - 0.35*(kappa_i + kappa_j) - 0.10*tilt_norm` 降序去重，返回最多 `max_out` 个 `AntipodalGraspCandidate`（含 `T_grasp, T_pre, width_m, tilt_deg, score`）。

---

### `T4`：`object_geometry_core`（下）—— 收编放置栅格、圆筒口沿拟合、ICP/KD-Tree/NBV 与 `cpp_core` 能力门禁扩展（`~680 行`）

1. **在 `object_geometry_core.{hpp,cpp}` 与 `bindings_geometry3d.cpp` 完整收编剩余 9 个原 Rust 导出**：
   - **放置表面栅格（`~210 行`）**：`place_grid_build`、`place_grid_finish`、`place_evaluate_yaws_batch`（精确对齐 [place_surface.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L486-L533,L644-L655,L814-L827) 所有分位、平滑、边界掩码、严/软碰撞计数与评分公式）；
   - **圆筒容器口沿拟合（`~230 行`）**：`inspect_in_hand_object_core`、`fit_cylinder_rim_core`、`fit_rim_locked_radius_core`（精确对齐 [container_place.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L425-L437,L516-L527,L658-L684) Kåsa 三轮迭代、25 轮 Huber+高度锥权 IRLS 阻尼 `0.020 m`、`1e-7` 收敛判据）；
   - **通用 `KdTree3` + ICP / NBV（`~200 行`）**：`symmetric_nn_stats_core`、`trimmed_icp_rigid`、`nbv_visibility_gain_batch`（确定性扁平数组 `KdTree3` 按方差最大轴中位切分，在无 GIL 环境下多线程并行近邻检索，精确对齐 [scene_3d_nbv_core.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_core.py#L375-L381,L428-L435,L1450-L1463,L1718-L1725)）。
2. **更新 [cpp_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/__init__.py#L67-L90) 与 [utils/cpp_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/cpp_backend.py#L15-L27)（`~40 行`）**：
   - 新增能力分组常量 `_SPATIAL_3D_EXPORTS`（10 项）、`_GEOMETRY_3D_EXPORTS`（12 项）；
   - 新增惰性校验门面 `spatial_3d_available()`、`geometry_3d_available()`、`require_cpp_spatial_3d()`、`require_cpp_geometry_3d()`：加载失败或缺失任一导出符号时直接抛出含缺失列表的 `RuntimeError`（上电前 fail-closed，绝不静默回退 Python）。

---

### `T5`：`IkPlannerCore` 内部拆解瘦身与 C++ 原生 `EnvFieldView` / `Coal` 一步直连（`~490 行`）

1. **内部物理拆文件瘦身（Python 对外接口 100% 不变）**：
   - 新建 `reference/reBot-DevArm-Grasp/cpp_core/src/ik_corridor_eval.cpp`（加入 [CMakeLists.txt](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L42-L53)），将原 [ik_planner_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/ik_planner_core.cpp) 末尾 `evaluateCandidatesBatch` 与 `auditSweptCorridorKinematics` 迁入该独立编译单元，使单个 `.cpp` 控制在 `~1,000` 行以内。
2. **新增一步无 GIL C++ 走廊审计 `auditTrajectoryCorridorNative`（消灭“C++ → Python → C++”往返搬运）**：
   - 在 [ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L274-L280) 增加 `CorridorAuditNativeResult auditTrajectoryCorridorNative(const Eigen::MatrixXd& q_traj, const std::vector<CorridorPartSpec>& parts_spec, const EnvFieldView& env, double step_deg, double max_swept_disp_m, bool check_coal_rigid, const std::vector<CollisionSceneObj>& scene, const std::string& block_mode, int max_shadow_voxels = 0)`，并在 [bindings_planner.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_planner.cpp#L412) 绑定为 `IkPlannerCore.audit_trajectory_corridor_native`；
   - 保留原有 `audit_swept_corridor_kinematics` 不删以维护既有单测兼容性；
   - **新接口在单次 `py::gil_scoped_release` 内完成**：
     1. 复用现有扫掠顶点位移自适应加密逻辑（`<=10` 轮迭代）与 `table_z_m` 桌底检验；
     2. 若 `check_coal_rigid == true && col_initialized_`：直接复用本实例 `col_geom_ / col_gdata_` 跑 `Coal` 刚体自碰 + `camera_bracket` + 手持物碰撞检查（无需再从 Python 重新构建 `ArmPlanner` 模型！）；
     3. 若 `env.tristate.valid()`：直接对每个加密航点的每个部件世界 OBB 调用 `env.countObbVoxels(..., apply_target_exempt = is_finger_or_held_part)`，直接聚合 `rigid_verdict`、`corridor_verdict`（`PASS / BLOCKED / UNKNOWN`）、`overall_verdict`、`totals`（`free/occ/occ_exempted/shadow/unseen/out`）、`first_occ_sample`、`first_unknown_sample`、`min_esdf_m`、`max_vertex_step`、`refine_iterations`，仅把轻量汇总 `dict` 返回 Python。
3. **升级 `evaluateCandidatesBatch` 接入 `EnvFieldView` + `Coal` 自碰撞/支架门禁**：
   - 在 [ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp#L96-L127) `CandEvalConfig` 增加：
     ```cpp
     EnvFieldView env_field;               // 默认 env_field.tristate.valid()==false -> 逐位走旧平面
     bool check_coal_collision = false;    // 默认 false -> 逐位走旧逻辑
     bool check_env_tristate = false;      // 默认 false -> 逐位走旧逻辑
     int max_shadow_end_voxels = 2;        // 防单目背面自遮挡误杀：仅末尾 25% 贴近目标允许 <=2 格 SHADOW
     double shadow_end_frac = 0.25;
     ```
   - `CandEvalOutput` 新增只读观测字段：`double min_esdf_m = std::numeric_limits<double>::infinity();`、`int64_t env_occ_hits = 0;`、`int64_t env_shadow_hits = 0;`、`double cam_box_min_z_m = std::numeric_limits<double>::infinity();`。
   - **防过度保护/防卡死复核设计**：
     - 当 `check_coal_collision == false && check_env_tristate == false`（默认关闭态），`evaluateCandidatesBatch` 输出与现有基线 **100% 逐位一致**；
     - 当开启 3D 门禁时：① 对爪片与掌壳零件开启 `apply_target_exempt=true`（豁免待抓目标本体 OBB），绝不会因为目标自己有占据体素就把自己全部候选抓姿杀光；② 针对单目相机抓姿最后 `25%` 贴近目标背面区不可避免出现的阴影体素，设置 `max_shadow_end_voxels`（默认 `2` 格）放行并记录 `env_shadow_hits` 供 Python 打分器软惩罚，而非一见 `SHADOW` 就全盘死锁。

---

### `T6`：接通 VLA 真机 3D 走廊安全护盾与主抓 3D 感知选解链（`~440 行`）

1. **接通 VLA 真机 3D 安全护盾（[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1218-L1260)、[smolvla_client.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py)、[smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L309-L316,L555-L660,L1077-L1115)、[tools/smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L501-L540)）**：
   - `config/default.yaml` 的 `smolvla_hybrid` 段新增（全部默认保守/关闭）：
     ```yaml
     enable_3d_corridor: false              # 默认关闭（逐位不变）；--enable-3d-shield 显式开启
     corridor_voxel_size_m: 0.008
     corridor_inflation_m: 0.010
     target_exempt_pad_m: 0.016
     allow_unknown_shadow_in_target_halo: true
     enable_post_grasp_3d_eval: false       # 抓完回 ready 后自动复拍对比 3D 物体表判成败
     ```
   - `tools/smolvla_live.py` 新增 `--enable-3d-shield` 参数，启用时强制校验 `cpp_core.spatial_3d_available()` 与 `ArmPlanner` Coal 模型就绪，缺失即上电前 `exit 2` fail-closed；
   - `SmolVlaLiveOrchestrator.run_episode()` 在 `enable_3d_corridor=True` 时的 Stage 0 执行链：
     1. 若工作区已挂载 `PersistentWorldMap` 活体 3D 地图则直接借用最新数组，否则用 `ready` 位与抵达 `12 cm` `handoff` 位抓拍的两帧深度调用 `build_planning_tristate_grid(..., use_cpp=True)` 建出真实 `PlanningTriStateGrid`；
     2. 调用 `extract_tabletop_objects_3d` 找出距离预期目标点最近的 3D 物体实例，将其 `obb` 记为 `target_exempt_obb`；
     3. 自动写入 `self.shield.corridor_grid`（并传入 `target_exempt_obb` 与 `camera_box_tcp`），彻底消灭此前真机下 `corridor_grid=None` 的安全空洞；
     4. `SmolVlaSafetyShield.validate_chunk` 在校验每块 `H=8` 动作时，若 `cpp_planner` 具备 `audit_trajectory_corridor_native` 且 `corridor_grid` 已启用，直接一步调用 C++ 原生走廊+支架审计（耗時 `<1 ms`），遇到碰触邻近水杯/容器壁/支架越界立即拒批，连续超限则切回柔刹保持或回退 `ready`（**绝不半空松爪**）；
     5. 若 `enable_post_grasp_3d_eval=True`，抓完回 `ready` 后复拍一帧运行 `extract_tabletop_objects_3d`，与抓前物体表对比，输出 `target_cleared_3d` 与 `neighbor_disturbed_3d` 到 episode JSON 报告，形成 VLA 自动评测闭环。

2. **接通主抓 3D 邻域防撞与局部 `2 mm` 6-DoF Antipodal 选解（[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L712-L738)、[attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1472-L1580,L1746-L1850)、[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L698-L740)）**：
   - `grasp_pipeline.grasp.attitude_select` 新增默认 `false` 配置：`enable_3d_env_gate: false`、`enable_antipodal_3d: false`、`antipodal_max_candidates: 16`、`w_neighbor_clear: 0.4`（同步支持 `main.py --grasp-3d` 一键开启并强制绑定 `--cpp-batch-eval`，与 `--stop`/`--teach`/`--no-estop` 互斥 fail-closed）；
   - 开启时，`select_attitude_grasp` 利用当前已采 `depth_mm, K, T_cam2base` 构建单帧 `PlanningTriStateGrid` + `extract_tabletop_objects_3d` 提取目标豁免 OBB 注入 `_validate_pool_cpp`（要求 `cpp_batch_eval` 与 `Coal` 模型同步验证 `camera_box_tcp` 与邻域体素净空）；
   - 当 `enable_antipodal_3d=True` 时，调用 `local_surface_3d.LocalRoiSurfaceFuser + sample_antipodal_grasps_6dof` 对当前目标掩码区域生成 6-DoF Antipodal `AttitudeCandidate`（`source_kind="antipodal_3d"`），与原有 `top/oblique/side` 模板候选合并送入同一条 `validate_pool -> ScorePolicy` 竞分（若 VLM 顾问返回 `target_part in ("handle", "edge")`，优先保留对应区域接触点对），下游 `planPhaseSyncPtp` / `planC2Retarget` / `planBlendedLiftReturn` 零改动全量复用。

---

### `T7`：全仓 9 个 Python 模块统一由 `rust_core` 切流至 `cpp_core`（`~360 行`）

所有既有的 Python 基准实现（`use_cpp=False` / `cpp_backend=False`）**100% 保留作为 `<1e-9` 对拍真源**，仅将原生加速分发目标从 `rust_core` 统一切换为 `cpp_core`：

| # | 目标文件与精确行号 | 参数/开关替换 | C++ 分发调用切换 |
|---|---|---|---|
| 1 | [utils/scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L480-L535,L969-L1022) | `use_rust` → `use_cpp`；`rust_backend` → `cpp_backend` | `require_cpp_spatial_3d().{neighbor_support_filter, backproject_pixels, build_voxel_esdf_core}` |
| 2 | [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L681-L717) | `Scene3DConfig.rust_backend` → `cpp_backend`（解析器遇废弃 `rust_backend` 明确报迁移提示 `ValueError`） | `require_cpp_spatial_3d().build_mesh_packed(...)` 与 `PersistentWorldMap(..., use_cpp=cfg.cpp_backend)` |
| 3 | [utils/scene_3d_calib.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L47-L69,L598-L612) | `rust_backend` → `cpp_backend` | `require_cpp_spatial_3d().TemporalMedian` 与 `occ_connected_components_stats_core` |
| 4 | [utils/scene_3d_nbv_core.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_core.py#L371-L441,L1443-L1470,L1715-L1730) | `use_rust` / `rust_backend` → `use_cpp` / `cpp_backend` | `require_cpp_geometry_3d().{symmetric_nn_stats_core, trimmed_icp_rigid, nbv_visibility_gain_batch}` |
| 5 | [utils/live_world_map.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L584-L707) | `use_rust` → `use_cpp` | `require_cpp_spatial_3d().PersistentWorldMapCore(...)` |
| 6 | [utils/corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L87-L164,L552-L713) | `rust_backend` → `cpp_backend` | `require_cpp_spatial_3d().{build_planning_tristate_grid_core, obb_grid_counts_batch}`；同时当 `corridor_native_backend=True` 且 `cpp_backend=True` 时走一步 `audit_trajectory_corridor_native` 零拷贝快路径 |
| 7 | [utils/place_scan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_scan.py#L246-L300) | `use_rust` → `use_cpp` | `require_cpp_spatial_3d().TemporalMedian` |
| 8 | [utils/place_surface.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L481-L534,L643-L655,L798-L828) | `cl.rust_backend` → `cl.cpp_backend` | `require_cpp_geometry_3d().{place_grid_build, place_grid_finish, place_evaluate_yaws_batch}` |
| 9 | [utils/container_place.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L420-L438,L511-L528,L653-L685) & [container_rim_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/container_rim_offline_check.py#L184) | `cfg.rust_backend` / `use_rust` → `cfg.cpp_backend` / `use_cpp` | `require_cpp_geometry_3d().{fit_cylinder_rim_core, fit_rim_locked_radius_core, inspect_in_hand_object_core}` |

> **关键向后兼容检查**：所有解析器（`parse_scene_3d_config`, `parse_place_config`, `parse_container_place_config`）均显式拒绝旧字段 `rust_backend`，抛出带 `"rust_backend was retired in 20261208-03; use cpp_backend"` 的清晰 `ValueError`（fail-closed，不静默忽略配置拼写错误）。

---

### `T8`：物理删除 `rust_core/` 全目录、退役 `rebot-estop-guard` 与清理冗余胶水（`删 ~7,450 行 / 改 ~170 行`）

1. **整目录物理移除原生 Rust 仓库与构建残留**：
   - 使用 `git rm -rf` / 文件删除彻底移除 `reference/reBot-DevArm-Grasp/rust_core/`（含 `crates/rebot_rust_core/src/*.rs`、`crates/rebot_estop_guard/src/main.rs`、`Cargo.toml`、`Cargo.lock`、`rust-toolchain.toml`、`.cargo/`、`README.md`、`__init__.py`、`target/`、`bin/rebot-estop-guard`）；
   - 执行 `/home/knox/miniforge3/envs/rebot/bin/python -m pip uninstall -y rebot_rust_core`（清理环境中可能残留的旧 wheel，避免任何幽灵 `import _rebot_rust_core` 掩盖迁移漏改）。
2. **清理 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)**：
   - 删除 `estop.rust_guard`（[L854-L858](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L854-L858)）；
   - 将 `pick_and_place.closed_loop.rust_backend: false`（[L942](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L942)）改为 `cpp_backend: false`；
   - 将 `scene_3d.rust_backend: false`（[L1042](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1042)）改为 `cpp_backend: false`；
   - 保持 `pick_and_place.container` 默认新增 `cpp_backend: false`。
3. **清理 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L349-L368,L716-L729) 与 [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L862-L941,L1187-L1195)**：
   - 移除 `--scene-3d-rust`、`--place-rust` CLI 选项，替换为 `--scene-3d-cpp`、`--place-cpp`、`--grasp-3d`；
   - 更新 `live_ui.prepare_live_startup`：删除 `rust_core` 与 `estop.rust_guard` 检查，改为对 `scene_3d.cpp_backend`、`pick_and_place.closed_loop.cpp_backend`、`pick_and_place.container.cpp_backend`、`attitude_select.enable_3d_env_gate` 执行布尔类型校验、`--no-estop` 互斥校验与 `require_cpp_spatial_3d()` / `require_cpp_geometry_3d()` 上电前 fail-closed 能力校验；若外部传入旧 YAML 含 `rust_backend` 或 `estop.rust_guard`，直接打印错误信息并返回 `None`（`exit 2`）。
4. **清理 [scripts/checks/estop_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/estop_offline_check.py#L882-L1052,L1082-L1092) 与 [.gitignore](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/.gitignore#L12-L13)**：
   - 移除 `GUARD_BIN_CANDIDATES`、`sc_rust_guard`、`--rust-guard`、`--real-evdev`，完整保留其余 7 个核心急停离线验证场景（`golden/same/startup/normal/side/teach/exit`）零改动；
   - 移除 `.gitignore` 末尾两行 `rust_core/target/` 与 `rust_core/bin/`。

---

### `T9`：对拍单测体系重构、全仓零 Rust AST 门禁与登记三件套封口（`~880 行`）

1. **淘汰旧 Rust 单测、新建双 C++ 3D 门禁套件**：
   - `git rm` 删除 `tests/test_rust_core_parity.py`、`tests/test_rust_batch3_n7_n8.py`、`tests/test_estop_guard_offline.py`；
   - **新建 `tests/test_cpp_spatial_3d_parity.py`（`~480 行`）**：
     - 完整保留原 `test_rust_core_parity.py` 的全部合成测试场景（随机深度、深度悬崖、空帧、`1×1`、`5×5`、时序窗口 `1..15`、三态规划格、`M3D1` 二进制网格、OBB 扫掠计数）改测 `cpp_core`（环境变量 `REBOT_CPP_3D_REQUIRED=1` 时缺符号硬失败）；
     - 新增 `extract_tabletop_objects_3d` 多物体（2 块 + 1 杯子）聚类/OBB/最小邻距与 Python L1 对拍；
     - 新增 `IkPlannerCore.audit_trajectory_corridor_native` 与 `corridor_audit.audit_trajectory_corridor(..., cpp_backend=False)` 逐字段一致性对拍 + 性能基准；
     - 迁移原 `TestLiveUiRustFlagValidation` 为 `TestLiveUiCpp3dFlagValidation`（验证新 `--scene-3d-cpp` / `--place-cpp` / `--grasp-3d` fail-closed 门禁及对旧废弃 `rust_backend` / `estop.rust_guard` 的拒绝）。
   - **新建 `tests/test_cpp_object_geometry_3d.py`（`~400 行`）**：
     - 覆盖 `LocalRoiSurfaceFuser` 单/多帧融合与 `local_surface_3d` Python `<1e-9` 对拍；
     - 覆盖 `estimate_surface_normals_pca`（平面/圆柱/边缘曲率与视线外法向翻正）与 `sample_antipodal_grasps_6dof`（平板/圆柱杯体/L 形件合成点云对拍 + 桌面硬下界与支架碰撞过滤）；
     - 覆盖 `evaluate_candidates_batch` 启用 `env_field + check_coal_collision` 场景：目标本体豁免正常通过、邻物 `4 cm` 阻挡精确拒批、末段 `<=2` 阴影格不死锁、`camera_box_tcp` 穿桌拦截；
     - 完整继承并测试 `place_grid_*`、`container_rim`（原 N7）、`symmetric_nn_stats_core` & `trimmed_icp_rigid` & `nbv_visibility_gain_batch`（原 N8）`<1e-9` 对拍。
2. **更新存量测试文件**：
   - `tests/test_live_world_map.py`：`use_rust` / `rust_backend` 切换为 `use_cpp` / `cpp_backend`，mock 目标改测 `cpp_core.require_cpp_spatial_3d`；
   - `tests/test_place_path_shadow_audit.py`：`rust_backend` 切换为 `cpp_backend`，验证 `audit_trajectory_corridor_native`；
   - `tests/test_place_scan.py`：`use_rust` 切换为 `use_cpp`；
   - `tests/test_smolvla_foundation.py`：新增 `TestSmolVlaAuto3dCorridorShield`（模拟 Stage 0 交接帧自动构建 C++ `PlanningTriStateGrid` + `target_exempt_obb`，单目标抓块 `PASS`，而旁摆 `4 cm` 干扰水杯且 VLA 动作块偏移擦碰时 `shield.validate_chunk` 返回 `corridor_blocked` 硬拒批；抓后 `extract_tabletop_objects_3d` 正确判别 `target_cleared_3d=True`）。
3. **更新架构与登记三件套**：
   - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L27-L115)：移除 L1 `rust_core/` 与 §3b Rust 内核准入章节，在 L1 登记 `utils/local_surface_3d.py`，更新 §4 后端开关矩阵为纯 `cpp_core`；
   - [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L20-L46,L76-L77,L171-L187)：`LAYER_MODULES[1]` 添加 `"local_surface_3d"`；删除 `EXTERNAL_LAYER["rust_core"]` 与 `test_rust_core_facade_stays_l1`；新增 `test_zero_rust_core_references_remain`（AST + 文件存在性扫描，永久防止 `rust_core` / `_rebot_rust_core` 回潮）；
   - [cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md)：模块导航表补齐 `spatial_3d_core`、`object_geometry_core`、`ik_corridor_eval`、`thread_pool`、`env_field_view` 及删除对 `rust_core` 的引用；
   - [reference/reBot-DevArm-Grasp/scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L81)：更新 `estop_offline_check.py` 描述，移除 `--rust-guard`；
   - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L255-L261,L296,L1565-L1584)：更新 `ALLOWED_LOCAL_MODS` 中 `config/default.yaml`、`.gitignore`、`main.py` 等文件说明，登记 `20261208-03` 清理注释；
   - [docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)：回填验收结果并切换状态为 `🟢`。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（执行完毕必须逐条全绿）

```bash
# 1. C++20 编译单一扩展产物（退出码必须为 0）
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build \
  /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j

# 2. 导出符号与 zero-Rust 物理清退硬断言
/home/knox/miniforge3/envs/rebot/bin/python -c '
import sys; sys.path.insert(0, "/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp")
import cpp_core
assert cpp_core.is_available() and cpp_core.vision_available()
assert cpp_core.spatial_3d_available(), "missing spatial_3d exports"
assert cpp_core.geometry_3d_available(), "missing geometry_3d exports"
assert cpp_core.planner_has("audit_trajectory_corridor_native")
print("CPP_3D_SYMBOLS_OK", cpp_core.build_info())
'
test ! -e /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core
! /home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS \
  grep -n "rust_core\|_rebot_rust_core\|rebot-estop-guard" -- \
  "reference/reBot-DevArm-Grasp/" "tools/" "tests/" "scripts/"

# 3. 隔离检查：500 Hz 实时环与遥操作核心零改动
/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS \
  diff --stat -- \
  "reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/include/teleop_core.hpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/src/teleop_core.cpp"

# 4. 语法、架构分层、脚本布局与上游快照校验
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  /mnt/rebot/rebotRS/tests/test_layering.py \
  /mnt/rebot/rebotRS/tests/test_scripts_layout.py
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/scripts/verify_sources.py

# 5. 定向 C++ 3D 对拍、安全底线与自检（REBOT_CPP_3D_REQUIRED=1 禁止跳过）
REBOT_CPP_3D_REQUIRED=1 /home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  /mnt/rebot/rebotRS/tests/test_cpp_spatial_3d_parity.py \
  /mnt/rebot/rebotRS/tests/test_cpp_object_geometry_3d.py \
  /mnt/rebot/rebotRS/tests/test_live_world_map.py \
  /mnt/rebot/rebotRS/tests/test_place_path_shadow_audit.py \
  /mnt/rebot/rebotRS/tests/test_place_scan.py \
  /mnt/rebot/rebotRS/tests/test_container_place.py \
  /mnt/rebot/rebotRS/tests/test_smolvla_foundation.py \
  /mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py \
  /mnt/rebot/rebotRS/tests/test_cpp_collision_parity.py \
  /mnt/rebot/rebotRS/tests/test_gripper_safety.py
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py --selftest
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/estop_offline_check.py

# 6. 全量离线回归
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q /mnt/rebot/rebotRS/tests/
```

**必过断言**：
- 第 1~4 步全部退出码 `0`；`rust_core` grep 命中数为 `0`；`rt_loop_core.*` / `teleop_core.*` diff 为空；
- 第 5 步 `REBOT_CPP_3D_REQUIRED=1` 下零 skipped、零 failed；`verify_sources.py` 10/10 上游快照校验通过；
- 第 6 步全量 `pytest tests/` 零失败。

### 3.2 分阶段有支撑真机灰度（Stage A → B → C）

| 阶段 | 启动命令与开关 | 现场条件与人工辅助 | 必过验收判据 |
|---|---|---|---|
| **Stage A**<br>只读 C++ 3D 建图与物体表验证 | `python reference/reBot-DevArm-Grasp/scripts/main.py --scene-3d --scene-3d-cpp --scene-3d-live-map` | 桌面放置 2 块积木 + 1 个空纸杯（间距 `5~6 cm`），不开抓拍运动，在 `ready` 静看 | 1. 网页 `8766` 实时显示完整桌面网格、ESDF 切片及独立物体 `O01/O02/O03` 质心/OBB；<br>2. 单帧建图与 3D EDT 耗時 `< 10 ms`，500 Hz RT 环无抖动 |
| **Stage B**<br>VLA 真机 3D 安全护盾有支撑验证 | `python tools/smolvla_live.py --live --enable-3d-shield --vel-scale 0.45` | 先摆单目标积木验证正常抓放；再在距目标 `4~5 cm` 摆软纸杯做负向护盾验证；急停键与支撑垫在位 | 1. 单目标正常抓放无误杀，护盾单块耗时 `< 1.5 ms`；<br>2. 手动或由旧 checkpoint 挥向旁侧纸杯时，护盾返回 `corridor_blocked` 并柔刹原地保持，**零撞杯、零半空松爪** |
| **Stage C**<br>多物紧邻与异形物 6-DoF Antipodal 灰度 | `python reference/reBot-DevArm-Grasp/scripts/main.py --grasp-3d --cpp-batch-eval` | 先摆双物紧邻方块验证避障选解，再摆横放小瓶/带棱件验证 Antipodal 侧/斜抓；全程人工 `side_confirm` 确认后下探 | 1. `evaluate_candidates_batch` 正确淘汰扫碰邻物或支架穿桌的倾角方案；<br>2. 异形件能生成稳定 6-DoF 接触对偶抓姿并安全接回 `ready` |

### 3.3 交付复用清单模板（执行完成后须随交付报告实填）

| 复用资产 | 文件路径 | 复用函数 / 常量 / 结构体 | 行号 | 本次扩展 / 替换说明 |
|---|---|---|---|---|
| 现有 C++ 视觉云/桌面平面核 | `cpp_core/include/vision_cloud_core.hpp` | `mask_cloud_base`, `fit_table_plane_base`, `canonicalize_parallel_gripper_tcp_rotation` | `L15-L57` | 保持既有导出不变，与 `spatial_3d_core` 协同工作 |
| 现有 C++ IK/Coal 碰撞引擎 | `cpp_core/include/ik_planner_core.hpp` | `IkPlannerCore::col_geom_`, `checkCollisionTrajBatch`, `auditSweptCorridorKinematics` | `L274-L340` | 拆分 `ik_corridor_eval.cpp` 并直连 `EnvFieldView` |
| 现有指尖/掌壳底板公式 | `utils/base_frame_grasp.py` | `fingertip_floor_drop_m`, `palm_housing_floor_drop_m` | — | C++ Antipodal 与 3D 候选门禁沿用完全一致的几何公式 |
| 现有 3D 相机支架实测尺寸 | `config/default.yaml` | `scene_3d.camera_box_tcp` (`[0.045, 0.098, 0.042]`) | `L1103-L1105` | 接入 `EnvFieldView` 与 `SmolVlaSafetyShield` 校验 |
| 现有 Python 3D 对拍真源 | `utils/{scene_3d_ref,live_world_map,corridor_audit,place_surface,container_place}.py` | `build_voxel_esdf`, `PyPersistentWorldMap`, `_obb_grid_counts`, `fit_rim_locked_radius` 等 | 见 §0.2 表 | 全量保留作 `<1e-9` 对拍真源，仅切换原生加速至 `cpp_core` |
