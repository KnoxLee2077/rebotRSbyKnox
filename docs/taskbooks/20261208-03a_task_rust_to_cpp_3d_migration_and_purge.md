# 任务书 20261208-03a：`rust_core` 3D/几何内核纯等价迁入 `cpp_core` 与 Rust 双栈彻底清退

> **文档性质**：架构收敛与等价迁移任务书（**本轮定稿未修改任何业务源码**；由原 `20261208-03` 吸收独立复核全部意见后拆分为 `03a / 03b / 03c` 三单之第一单）
> **基线日期**：`2026-12-08` ｜ **分支**：`feat/cpp-rt-core` ｜ **基线 Commit**：`904ff46`（`20261208-02` 已于 `221aba1` 合入；工作区保留 4 个未跟踪的在途 C++ 文件待本单 `T0` 接管修复）
> **三单拆分边界**：
> - **`20261208-03a`（本单）**：**100% 纯行为等价迁移 + 全量清退 `rust_core`** —— 只迁既有全部 `18` 个 PyO3 导出（`16` 函数 + `2` 类），接管并修复工作区 4 个未跟踪 C++ 文件的 2 处高危并发 Bug，切流全部 `15` 个 Python 源码文件与 `7` 个测试文件，物理删除 `rust_core/` 与 `rebot-estop-guard`；**零新增业务特性、零改动 `IkPlannerCore`/`SmolVLA`/抓取策略、零新增 `utils/*.py` 模块**；
> - **`20261208-03b`（后续第二单）**：VLA 真机 3D 走廊安全护盾与 `IkPlannerCore` 一步走廊/碰撞直连（强制前置已有录包离线回放测误拒率与 `UNKNOWN_UNSEEN/SHADOW` 策略定标）；
> - **`20261208-03c`（后续第三单）**：桌面 3D 物体实例表 `extract_tabletop_objects_3d`、局部 `2 mm` 表面法向 + 6-DoF Antipodal 抓点采样与 `--grasp-3d`（独立研究评估单）。
> **预估代码规模**：新增/接管 C++20 与单测 `~2,550` 行，切流既有 Python `~430` 行；物理删除 `rust_core/`（`6,979` 行）及 `rebot-estop-guard`/旧单测/双栈胶水 `~7,450` 行（**净减 `~4,470` 行**）。

---

## 给人看的白话导读

### 一句话背景
仓库里一直背着 `6,979` 行 `rust_core` 代码（包括 18 个 PyO3 3D/放置/口沿/配准导出和 1 个永远不能上电的 `rebot-estop-guard` 二进制），在 `default.yaml` 里 **100% 默认关闭**，却逼着开发同时维护 `CMake/pybind11` 和 `Cargo/maturin/PyO3` 两套原生构建链。把“清退 Rust 迁进 C++”与“上新 VLA 护盾/新抓点算法”解耦后，本单先打最稳的一步：**纯等价搬家 + 清场** —— 一丝不差地把现有全部 Rust 算子搬进唯一的 `_rebot_cpp_core.so`，顺便救回工作区半成品 C++ 代码里刚查出的两个隐蔽并发坑，验完逐位/`<1e-9` 对拍后把 `rust_core/` 连根拔除。

### 一表速览

| 主题 | 编号 | 发现的问题（实测证据） | 一句话怎么改 | 改完肉眼/手感看到什么变化 |
|---|---|---|---|---|
| 接管修坑在途 C++ | `T0` | 工作区 4 个未跟踪文件里 `thread_pool.hpp:38-59` 截断块数但没放大步长，会漏算 `640×480` 后 **79%** 像素；`spatial_3d_core.cpp` 多线程并发写 `std::vector<bool>` 构成数据竞争 UB | 补齐 `chunk_size` 重算与 `uint8_t` 布尔缓冲，`env_field_view.hpp` 补全标准头；保留 `countObbVoxels` 6 列契约 | 多线程并行计算不漏算、不越界、无数据竞争；为 `T1~T3` 打好安全底座 |
| 迁移体素/网格/活体图 | `T1~T2` | 原任务书把三处 EDT 障碍与空网格默认值写反，且写成“6 或 26 邻域”；`PersistentWorldMapCore` 等 9 项仍在 `rust_core` | 明确两套 EDT（`occ\|unk` `*vs` vs `occ` `sampling=vs`，空网格全返回 `1.0f`）与 6-邻域小簇剔除；在 `spatial_3d_core` 落齐 9 项导出（含 `.count` 只读属性） | 单帧 `build_voxel_esdf_core`、`M3D1` 表面网格、`PersistentWorldMapCore` 与三态 OBB 全部纯 C++ 运行，和 Python 逐位/极高精一致 |
| 迁移放置/口沿/ICP | `T3` | 放置多 yaw 栅格、笔筒口沿拟合、ICP/NBV 仍在 Rust（9 项），原评审遗漏统计差异 | 新增 `geometry_3d_core.{hpp,cpp}` + `bindings_geometry3d.cpp` 精确搬入 9 项，扩充 `cpp_core` 能力门面 | 18 项原 Rust 符号全部收编进单一 `_rebot_cpp_core.so`，缺符号上电前 fail-closed |
| 全仓 15 模块无死角切流 | `T4` | 原清点漏了 [place_plan.py L400-L432](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L400-L432) 的 `rust_backend` 解析器和 [scene_3d_nbv_flow.py L257](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L257) | 15 个 Python 源码文件（`utils/` 11 个 + `scripts/` 3 个 + `estop_offline_check.py`）统一切换 `cpp_backend / use_cpp`，旧键一律 `ValueError` | 所有旧 CLI/配置键平稳改名 `--scene-3d-cpp` / `--place-cpp`，残余 `rust_backend` 绝不静默失效 |
| 物理删库与卸 wheel | `T5` | `rust_core/`（`6,979` 行）及残留 PyO3 wheel 若不卸载会产生“幽灵导入”假通过 | `git rm -rf rust_core/` + `pip uninstall -y rebot_rust_core` + 清理 `default.yaml` 与 `.gitignore` | 仓库少掉近 7,000 行 Rust 源码，只保留唯一 `CMake` 原生编译链路 |
| 对拍重整与 AST 封口 | `T6` | 原门禁对 `tests/` 跑字符串 grep 与新自检测试自相矛盾 | 7 个测试文件切到 C++ 对拍 + 加 `thread_pool` 大阵列与空 ESDF=`1.0f` 回归；运行态目录字符串清零 + `tests/`/`scripts/` 用 AST 禁 import | 零 Rust 残留可被双门禁永久锁死，`REBOT_CPP_3D_REQUIRED=1` 下全量跳过清零 |

### 分组细讲

1. **第一组：救回在途半成品 C++ 里的 2 个致命并发坑（`T0`）**
   - **原来是什么样**：工作区目前已经躺着 4 个未跟踪的 C++ 文件（`thread_pool.hpp`、`env_field_view.hpp`、`spatial_3d_core.hpp`、`spatial_3d_core.cpp`）。其中 [thread_pool.hpp L38-L59](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/thread_pool.hpp#L38-L59) 把分块数上限锁在 `numThreads() * 4` 却忘记把每块大小放大，导致任务总量一多（例如 `640×480 = 307,200` 像素配 `min_grain = 2048`）后面的 79% 像素直接不跑；同时 [spatial_3d_core.cpp L104-L198](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/spatial_3d_core.cpp#L104-L198) 在多线程循环里并发写位压缩的 `std::vector<bool>`，相邻线程改同一个 64 位字属于未定义行为。
   - **要解决什么**：先把线程池分块算准确、去掉多线程写 `std::vector<bool>`、补齐 `env_field_view.hpp` 缺少的 `<algorithm>/<limits>` 头文件，再以此作干净起点继续封装。
   - **怎么解决**：用 `chunk_size = (n + n_chunks - 1) / n_chunks` 重新切分索引并在循环内加 `if (lo >= n) break`；多线程内部掩码统一换成逐字节独立的 `std::vector<uint8_t>`，返回 Python 前再转 `bool`。
   - **改完看到什么变化**：大图像时序中值、邻域去噪与体素统计不会少算尾部像素，也不会因多线程撞字出现偶发位翻转。

2. **第二组：把 18 项原 Rust 符号一比一迁进 `_rebot_cpp_core.so`（`T1~T3`）**
   - **原来是什么样**：[lib.rs L15-L39](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/lib.rs#L15-L39) 实际导出了 **18 个 PyO3 符号**（16 函数 + 2 类）；而之前原任务书误把空网格 ESDF 写成“返回对角线”、小簇连通写成“6 或 26 邻域”，照做会导致与 Python 基准对拍直接报错。
   - **要解决什么**：把每一项的数学语义和 Python 参考逐位锁死：
     - [scene_3d_ref.py L1108-L1112](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L1108-L1112) 的障碍是 `occ | unk`、`edt * float32(vs)`；而 [corridor_audit.py L214-L216](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L214-L216) 和 [live_world_map.py L411-L419](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L411-L419) 只认 `occ` 且使用 `double` 精确 `edt * vs <= inflation + 1e-12`；**三者全空网格时均返回 `1.0`**；
     - `build_voxel_esdf_core` 严格使用 **6-邻域** 剔除小簇；
     - `obb_grid_counts_batch` 严格维持 **`(M, 6) int64`** 返回契约；
     - 放置表面栅格、圆筒口沿拟合、`KdTree3`/ICP/NBV 全部迁入 `geometry_3d_core`。
   - **改完看到什么变化**：原有任何走 `--scene-3d`、`--place`、容器口沿或双视角配准的加速路径，开启 C++ 开关后的数值结果与 Python 参考实现严格对拍一致。

3. **第三组：全仓 15 个源码 + 7 个测试彻底清退 Rust（`T4~T6`）**
   - **原来是什么样**：Rust 引用实际分散在 15 个运行脚本/模块和 7 个测试文件里（含 `place_plan.py` 解析器与 `scene_3d_nbv_flow.py` 转发）；还多挂着 `rebot-estop-guard` 离线守护进程。
   - **要解决什么**：一个不漏地把 15 个源码和 7 个测试切到 `cpp_backend / use_cpp`，删掉 `rust_core/` 目录并卸载 Python 环境里的 `rebot_rust_core` 旧 wheel，让残留旧配置键在上电前直接报错提示迁移。
   - **改完看到什么变化**：以后整仓只需记唯一一句 `cmake --build` 编译 `_rebot_cpp_core.so`，再不用碰 `Cargo/maturin`。

> [!NOTE]
> **环境与操作提醒**：本单执行 `T5` 删除 `rust_core/` 后，务必在 `/home/knox/miniforge3/envs/rebot/bin/python` 中执行 `pip uninstall -y rebot_rust_core`，避免环境 `site-packages` 残留旧版 `_rebot_rust_core*.so` 掩盖漏改；本单所有新增/改名 C++ 开关在 `default.yaml` 中继续保持 `false`，不会改变现有真机默认行为。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 环境、路径与命令真源

| 项 | 唯一指定路径 / 命令 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 主控/离线测试 Python | `/home/knox/miniforge3/envs/rebot/bin/python` |
| CMake 配置命令 | `/home/knox/miniforge3/envs/rebot-ros/bin/cmake -S /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core -B /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -G Ninja -DCMAKE_CXX_COMPILER=/home/knox/miniforge3/envs/rebot-ros/bin/g++ -DPython3_EXECUTABLE=/home/knox/miniforge3/envs/rebot/bin/python` |
| C++20 编译命令 | `/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j` |
| Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md) |

### 0.2 架构与语言边界裁决（单列）

1. **纯 `cpp_core` 单一原生内核与准入六条合规裁决**：
   - 本单只迁移已通过 [ARCHITECTURE.md L55-L71](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L55-L71)「C++ 准入六条」实测立项的既有 `18` 项 PyO3 导出（均已有生产/离线热点 benchmark、两周以上稳定 Python 对拍真源、全量保留 Python 参考路径、默认 `false` 且上电前 fail-closed），全部编译进 [CMakeLists.txt L42-L60](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L42-L60) 的单一扩展 `_rebot_cpp_core`。
   - 仅使用现有环境已钉死的 `C++20 (g++ 15.3) + Eigen + pybind11 3.1.0 + std::thread`，**零新增外部 C++ 库、零新增 Python 业务/架构特性**（原提案中的 VLA 3D 护盾、`extract_tabletop_objects_3d` 与 `2 mm` Antipodal 分别由后继 `20261208-03b`、`20261208-03c` 独立承载）。

2. **`rust_core` 全量资产（18 项 PyO3 导出 + 1 项二进制）一对一等价映射表**：

| # | 原 Rust PyO3 导出 / 资产 | 原 Rust 源码行号 | 迁入 `cpp_core` 目标（所属模块） | 保留 Python 对拍真源与行号 | 对拍精度门禁 |
|---|---|---|---|---|---|
| 1 | `neighbor_support_filter` | `scene3d.rs:148` | `spatial_3d_core::neighborSupportFilterCore` (`spatial`) | [scene_3d_ref.py L473-L510](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L473-L510) | `bit-exact bool` |
| 2 | `TemporalMedian` (class, 含 `.count`) | `scene3d.rs:201` | `spatial_3d_core::TemporalMedianCore` (`spatial`) | [scene_3d_calib.py L45-L120](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L45-L120) / [place_scan.py L246-L310](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_scan.py#L246-L310) | `bit-exact f32/bool` |
| 3 | `backproject_pixels` | `scene3d.rs:365` | `spatial_3d_core::backprojectPixelsCore` (`spatial`) | [scene_3d_ref.py L513-L540](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L513-L540) | `< 1e-12` |
| 4 | `build_voxel_esdf_core` | `scene3d.rs:557` | `spatial_3d_core::voxelEsdfCore` (`spatial`) | [scene_3d_ref.py L965-L1150](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L965-L1150) | `grid/occ/unk/fg_keep/ix/iy/iz bit-exact; esdf < 1e-5`（全空 `1.0f`） |
| 5 | `build_mesh_packed` | `scene3d.rs:1400` | `spatial_3d_core::meshCore` (`spatial`) | [scene_3d_ref.py L547-L850](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L547-L850) (`M3D1`) | 顶点 `< 1e-6`，三角一致 |
| 6 | `build_planning_tristate_grid_core` | `tristate_voxel.rs:210` | `spatial_3d_core::buildTriStateCore` (`spatial`) | [corridor_audit.py L85-L245](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L85-L245) | `grid/occ_raw/stats bit-exact` |
| 7 | `obb_grid_counts_batch` | `tristate_voxel.rs:381` | `EnvFieldView::countObbVoxels` 封装 (`spatial`) | [corridor_audit.py L473-L512](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L473-L512) | 严格 `(M, 6) int64 bit-exact` |
| 8 | `PersistentWorldMapCore` (class, 9 方法) | `tristate_voxel.rs:502,834` | `spatial_3d_core::PersistentWorldMapCore` (`spatial`) | [live_world_map.py L177-L707](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L177-L707) (`PyPersistentWorldMap`) | `state/log_odds/last_seen_seq/query_obb_batch bit-exact; esdf < 1e-5` |
| 9 | `occ_connected_components_stats_core` | `scene3d.rs:2555` | `spatial_3d_core::occConnectedComponentsStatsCore` (`spatial`) | [scene_3d_calib.py L598-L625](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L598-L625) | `labels/n_voxels/bounds bit-exact` |
| 10 | `place_grid_build` | `place_grid.rs:70` | `geometry_3d_core::placeGridBuild` (`geometry`) | [place_surface.py L486-L580](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L486-L580) | `< 1e-9`；计数 `bit-exact` |
| 11 | `place_grid_finish` | `place_grid.rs:425` | `geometry_3d_core::placeGridFinish` (`geometry`) | [place_surface.py L643-L690](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L643-L690) | `obstacle bit-exact; H_res < 1e-9` |
| 12 | `place_evaluate_yaws_batch` | `place_grid.rs:805` | `geometry_3d_core::placeEvaluateYawsBatch` (`geometry`) | [place_surface.py L798-L880](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L798-L880) | `< 1e-9` |
| 13 | `inspect_in_hand_object_core` | `container_rim.rs:386` | `geometry_3d_core::inspectInHandObjectCore` (`geometry`) | [container_place.py L634-L770](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L634-L770) | `< 1e-6` |
| 14 | `fit_cylinder_rim_core` | `container_rim.rs:637` | `geometry_3d_core::fitCylinderRimCore` (`geometry`) | [container_place.py L402-L489](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L402-L489) | `< 1e-9` |
| 15 | `fit_rim_locked_radius_core` | `container_rim.rs:818` | `geometry_3d_core::fitRimLockedRadiusCore` (`geometry`) | [container_place.py L498-L601](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L498-L601) | `< 1e-9` |
| 16 | `trimmed_icp_rigid` | `scene3d.rs:2137` | `geometry_3d_core::trimmedIcpRigid` (`geometry`) | [scene_3d_nbv_core.py L418-L455,L1715-L1740](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_core.py#L418-L455) | `< 1e-9` |
| 17 | `nbv_visibility_gain_batch` | `scene3d.rs:2326` | `geometry_3d_core::nbvVisibilityGainBatch` (`geometry`) | [scene_3d_nbv_core.py L1443-L1490](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_core.py#L1443-L1490) | `int64 bit-exact` |
| 18 | `symmetric_nn_stats_core` | `scene3d.rs:2443` | `geometry_3d_core::symmetricNnStatsCore` (`geometry`) | [scene_3d_nbv_core.py L364-L415](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_core.py#L364-L415) | `< 1e-9` |
| 19 | `rebot-estop-guard` 二进制 (`623` 行) | `rebot_estop_guard/src/main.rs` | **直接物理删除，不迁 C++**（`RtLoopCore::native_owned_branch` 已覆盖 500 Hz 零 GIL 急停柔刹） | — | 全仓零引用、无测试依赖 |

3. **L0~L5 分层与零新增 Python 模块裁决**：
   - 新增 C++ 文件全属 L1：`cpp_core/include/{thread_pool,env_field_view,spatial_3d_core,geometry_3d_core}.hpp`、`cpp_core/src/{spatial_3d_core,geometry_3d_core,bindings_spatial3d,bindings_geometry3d}.cpp`；
   - **0 新增 `utils/*.py` 文件**，[test_layering.py L51-L59](file:///mnt/rebot/rebotRS/tests/test_layering.py#L51-L59) `FROZEN_EXCEPTIONS` 保持现有 2 项不增；
   - 从 [test_layering.py L44,L76-L77,L171-L186](file:///mnt/rebot/rebotRS/tests/test_layering.py#L44) 删除 `"rust_core"` 层级与旧测试，升级为全仓零 Rust 导入 AST 门禁。

### 0.3 严禁触碰清单、在途文件接管与默认回退边界（单列）

1. **严禁触碰的文件范围（超出本单边界的模块 `0` 字节改动）**：
   - **实时与遥操作核心**：`cpp_core/{include,src}/{rt_loop_core,teleop_core,seqlock_vec}.*`、`bindings_rt.cpp`、`utils/teleop_*.py`；
   - **归属 `03b/03c` 的规划/VLA/抓取核心**：`ik_planner_core.*`、`bindings_planner.cpp`、`smooth_traj_core.*`、`bindings_traj.cpp`、`vision_cloud_core.*`、`bindings_vision.cpp`、`utils/attitude_candidates.py`、`utils/smolvla_*.py`、`tools/smolvla_live.py`；
   - **上游锁定真源与历史禁区**：`scripts/graspnet_camera_demo.py`、`reference/reBotArm_control_py/**`；`side_observe_azimuth_blend=0`；禁恢复 J1 `tau_i`/`fs_assist_nm`；禁在 `_monitor_tick` 伪造 `0.0` 或豁免 `tests/test_gripper_safety.py`。
2. **默认关闭与逐位不变范围**：
   - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 中所有切流后开关继续默认 **`false`**：
     - `scene_3d.cpp_backend: false`
     - `pick_and_place.closed_loop.cpp_backend: false`
     - `pick_and_place.container.cpp_backend: false`
   - 不改 `yolo.custom_classes`、不改任何既有抓取/放置/VLA 默认阈值；裸跑 `main.py`、`main.py --legacy`、`tools/teleop_collect.py` 行为 100% 不变。
3. **Fail-Closed 与运行期安全底线**：
   - 任何显式开启上述 `cpp_backend`（CLI `--scene-3d-cpp` / `--place-cpp` 或 YAML）但 `_rebot_cpp_core.so` 缺失/缺导出符号、或与 `--no-estop`/`--stop`/`--teach` 冲突时，必须在**上电前 `ValueError` / `exit 2` 拒绝启动**；
   - 任何配置文件仍含已退役键 `rust_backend`（`scene_3d` / `pick_and_place.closed_loop` / `pick_and_place.container`）或 `estop.rust_guard` 时，一律上电前**显式报错拒绝（fail-closed）**，禁止静默忽略；
   - 运行期放置或走廊审计触发任何失败时，**绝不在半空松爪**，携物保持夹持并安全退回 `ready` 或原地刚性保持。

---

## 一、现状痛点与量化依据

| 编号 | 现状与痛点 | 源码 / 实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | **`rust_core` 18 项导出与 `rebot-estop-guard` 零生产在役，双栈构建链空转** | [lib.rs L15-L39](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core/crates/rebot_rust_core/src/lib.rs#L15-L39) 共 18 项 PyO3 导出（总计 `6,979` 行 Rust 源码），[default.yaml L856,L942,L1042](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L942) 全部默认 `false` 且 `estop.rust_guard` 在 [live_ui.py L914](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L914) 遇 `true` 直接 `exit 2` | `T1~T5` |
| **P2** | **工作区在途 4 个未跟踪 C++ 文件含 2 处高危并发缺陷与头缺失** | [thread_pool.hpp L38-L59](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/thread_pool.hpp#L38-L59) 限制 `n_chunks <= numThreads()*4` 却用未放大 `grain` 切片，导致 `640×480` 时域中值漏算后 **79%** 像素、`480` 行邻域滤波漏算后 **224** 行；[spatial_3d_core.cpp L104,L133,L181,L198](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/spatial_3d_core.cpp#L104-L198) 在 `parallel_for` 中并发写 `std::vector<bool>` 构成数据竞争 UB；[env_field_view.hpp L63-L76](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/env_field_view.hpp#L63-L76) 缺 `<algorithm>` / `<limits>` | `T0, T1` |
| **P3** | **三处 EDT 语义与 OBB 返回格式必须严格按既有基准对齐，否则对拍必挂** | [scene_3d_ref.py L1108-L1112](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L1108-L1112) 用 `occ\|unk` + `float32(vs)`（空网格 `1.0f`）、`ndi.label` 默认 **6-邻域**；[corridor_audit.py L214-L216](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L214-L216) 与 [live_world_map.py L411-L419](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L411-L419) 仅认 `occ` + `sampling=vs`（空网格 `1.0`）；`obb_grid_counts_batch` 契约严格返回 `(M, 6)` | `T0~T2` |
| **P4** | **全仓实际共有 15 个 Python 源码 + 7 个测试文件持有 Rust 引用** | `git grep` 实扫：除原清点外还存在 [utils/place_plan.py L400-L432](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L400-L432)（`closed_loop.rust_backend` 解析入口）与 [utils/scene_3d_nbv_flow.py L257](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L257) | `T4, T6` |

### 架构收敛示意图（Before vs After，仅本单 `03a` 范围）

```text
[Before: 双原生栈并存（CMake cpp_core + Cargo rust_core 18 导出 + rebot-estop-guard）]
  15 个运行态 Python 文件 + 7 个测试文件
        ├──► _rebot_cpp_core.so   (IkPlannerCore / RtLoopCore / TeleopCore / smooth_traj / vision_cloud)
        └──► _rebot_rust_core.so  (scene3d / tristate_voxel / place_grid / container_rim — 全默认 false)
             + rebot-estop-guard  (永不上电离线原型)

[After (03a 完成态): 唯一 _rebot_cpp_core.so + 零 Rust 残留 + 100% 行为等价]
  15 个运行态 Python 文件（统一 cpp_backend / use_cpp，默认全 false）+ 7 个 C++ 对拍测试
        └──► cpp_core/_rebot_cpp_core.so
              ├── spatial_3d_core  (9 项：时序中值/8邻域/反投影/三态体素+双EDT/M3D1/OBB 6列/活体图/XY连通)
              ├── geometry_3d_core (9 项：place_grid*3 / container_rim*3 / KdTree3+ICP+NBV*3)
              └── 既有规划/RT/遥操作/视觉云核（0 字节改动）
```

---

## 二、分项实施规范（`T0..T6`，代码级详版）

### `T0`：接管在途半成品并修复 `thread_pool.hpp` 与 `env_field_view.hpp` 缺陷（`~330 行`）

1. **前置只读验证（在写任何代码前执行）**：
   - 运行 `git status -s` 确认仅存在那 4 个在途 C++ 文件且 `rt_loop_core.*`、`teleop_core.*`、`ik_planner_core.*`、`smooth_traj_core.*` 均 clean，**严禁在 `T0` 改写规划/实时控制核**。
2. **修复 [thread_pool.hpp L36-L91](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/thread_pool.hpp#L36-L91) 尾部静默漏算 Bug**：
   - **Before（当前未跟踪文件有缺陷实现）**：
     ```cpp
     const std::size_t grain = std::max<std::size_t>(min_grain, 1);
     const std::size_t n_chunks =
         std::min<std::size_t>((n + grain - 1) / grain,
                               static_cast<std::size_t>(numThreads()) * 4);
     ...
         const std::size_t lo = c * grain;
         const std::size_t hi = std::min(n, lo + grain);
     ```
     *缺陷证明*：当 `n = 307,200, min_grain = 2048, numThreads() = 8` 时，`n_chunks = 32`、`lo_max = 31 * 2048 = 63,488`，`[65536, 307200)` **共 241,664 像素（78.7%）完全不被任何线程执行**！
   - **After（精确覆盖 `[0, n)` 且保持异常重抛）**：
     ```cpp
     const std::size_t min_g = std::max<std::size_t>(min_grain, 1);
     const std::size_t max_chunks = static_cast<std::size_t>(numThreads()) * 4;
     const std::size_t n_chunks = std::min<std::size_t>((n + min_g - 1) / min_g, max_chunks);
     if (n_chunks <= 1) {
       for (std::size_t i = 0; i < n; ++i) fn(i);
       return;
     }
     const std::size_t chunk_size = (n + n_chunks - 1) / n_chunks;
     ...
       for (;;) {
         const std::size_t c = next.fetch_add(1, std::memory_order_relaxed);
         if (c >= n_chunks || failed.load(std::memory_order_relaxed)) break;
         const std::size_t lo = c * chunk_size;
         if (lo >= n) break;
         const std::size_t hi = std::min(n, lo + chunk_size);
         ...
     ```
3. **修复 [env_field_view.hpp L7-L13](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/env_field_view.hpp#L7-L13) 头文件缺失并锁定 6 列契约**：
   - 在 `#include <Eigen/Dense>` 后补齐 `#include <algorithm>`（供 `std::clamp/std::min`）与 `#include <limits>`（供 `std::numeric_limits`）；
   - 保持 `ObbVoxelCounts` 含 `[free, occ, shadow, unseen, out, intersecting]` 6 列主计数与可选 `occ_exempted`，本单内所有调用 `countObbVoxels(..., /*apply_target_exempt=*/false)` 严格逐位对齐 [corridor_audit.py L473-L512](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L473-L512)。

---

### `T1`：`spatial_3d_core`（上）—— 深度滤波、单帧三态体素、双约定 3D EDT、`M3D1` 与 6 列 OBB（`~960 行`）

- **纳管与新增文件**：
  - 完善工作区在途 [spatial_3d_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/spatial_3d_core.hpp)、[spatial_3d_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/spatial_3d_core.cpp)（把原本混放其中的 `KdTree3`/`trimmedIcpCore`/`hintRaysCount`/`symmetricNnStatsCore` 整洁拆到 `T3` 的 `geometry_3d_core`）；
  - 新增 `reference/reBot-DevArm-Grasp/cpp_core/src/bindings_spatial3d.cpp`；
  - 修改 [CMakeLists.txt L42-L53](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L42-L53)、[bindings_common.hpp L20-L24](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_common.hpp#L20-L24)（声明 `void register_spatial3d(py::module_& m);`）、[bindings.cpp L18-L22](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp#L18-L22)（调用 `register_spatial3d(m);`）。
- **并发写 UB 修复（必改）**：
  - 将 [spatial_3d_core.hpp L20-L31](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/spatial_3d_core.hpp#L20-L31) 与 [spatial_3d_core.cpp L104,L133,L181,L198](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/spatial_3d_core.cpp#L104-L198) 中由 `parallel_for` 并发写入的 `std::vector<bool> out` 与 `std::vector<bool> valid_med` 全部替换为 **`std::vector<uint8_t>`**（独立字节存储，零 bit-packing 竞争），在 pybind11 返回处拷贝写入 `py::array_t<bool>`。
- **逐项锁定导出契约（前 7 项导出）**：
  1. `neighbor_support_filter(mm, valid, tol_mm=12.0, rel_tol=0.025, min_count=3)`：
     - 参数非有限或 `<0` 抛 `py::value_error`；`float32` 精度比较，返回 1D `bool` 数组；与 [scene_3d_ref.py L473-L510](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L473-L510) `bit-exact`。
  2. `TemporalMedian(window, min_depth_m, max_depth_m)`：
     - 构造 `cap = clamp(window, 1, 15)`，校验 `min_depth_m < max_depth_m` 且有限；
     - 绑定 `.push(mm_f32) -> (py::array_t<float>, py::array_t<bool>)`（1D 展平，与 `place_scan.py:299-300` / `scene_3d_calib.py:110` 兼容）、`.reset()` 与只读属性 `.def_property_readonly("count", &TemporalMedianCore::count)`（匹配 `scene_3d_calib.py:113` `int(self._cpp_tm.count)`！）。
  3. `backproject_pixels(vs, us, z_m, k, t_cam2base)`：
     - 输入长度不等或 `K!=(3,3)`/`T!=(4,4)` 抛 `ValueError`；全程 `double` 计算，返回 `(3*N,) float64`（`scene_3d_ref.py:534` `.reshape(-1, 3)` 消费），误差 `< 1e-12`。
  4. `build_voxel_esdf_core(...)`（**EDT 约定 A + 6-邻域**）：
     - 与 [scene_3d_ref.py L993-L1008](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L993-L1008) 相同的 14 个参数签名；
     - 小簇剔除：**锁定 6-邻域并查集**（对齐 `ndi.label(occ)` 默认结构元，严禁 26-邻域）；
     - 射线雕刻：`std::nearbyint` 对齐 `np.rint`；
     - **EDT 约定 A**：障碍格设为 **`obs = occ || unk`**；全空时 **`esdf` 全填 `1.0f`**；非空时 `float32(edt3d(obs)) * float32(voxel_size_m)`；返回完整 12 键字典。
  5. `build_mesh_packed(...)`：
     - 22 参数与 [scene_3d.py L686-L711](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L686-L711) / `scene3d.rs:1391-1400` 完全一致；内含 `neighbor_support_filter`、比例最近邻采样、断崖撕裂判定、小端序 `M3D1` 头封装与 `(py::bytes, py::dict)` 返回值。
  6. `build_planning_tristate_grid_core(...)`（**EDT 约定 B**）：
     - 11 参数与 [corridor_audit.py L135-L144](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L135-L144) 完全一致（`self_mask=None`）；
     - 投影索引 `std::floor(uf + 0.5)`，并反投影有效命中像素置 `occ_raw=true`；
     - **EDT 约定 B**：当 `inflation_m > 0 && any(occ_raw)` 时，**仅以 `occ_raw` 为障碍**（不含 `shadow`/`unseen`）跑 `edt3d`，在 `double` 下判 `edt[i] * vs <= inflation_m + 1e-12` 并置位 `TRISTATE_OCC`；返回 `{grid, occ_raw, shape, origin_m, stats}`（其中 `stats["depth_all_zero"]` 为 `bool`）。
  7. `obb_grid_counts_batch(grid, origin_m, voxel_size_m, r_mats, centers, sizes)`：
     - 参数校验 `voxel_size_m > 0`、`origin_m` 有限、形状 `(M, 3, 3)/(M, 3)/(M, 3)`；
     - 在无 GIL 下并行调用 `EnvFieldView::countObbVoxels(..., /*apply_target_exempt=*/false)`，**严格返回 `(M, 6) int64`** `[free, occ, shadow, unseen, out, intersecting]`，逐位一致（`M==0` 返回 `(0, 6)`）。

---

### `T2`：`spatial_3d_core`（下）—— `PersistentWorldMapCore` 与 `occ_connected_components_stats_core`（`~540 行`）

1. **`PersistentWorldMapCore`（对齐 `tristate_voxel.rs:502-1325` 与 [live_world_map.py L584-L707](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L584-L707)）**：
   - 19 参数构造函数（带全套默认参数、log-odds `i8` 范围检查 `[-127, 0)` / `[1, 127]` 与边界/分辨率/深度范围 fail-closed `ValueError`）；
   - 9 个 Python 方法（无 GIL 并行集成与 EDT）：
     - `integrate_frame(depth_mm, color_bgr, k, t_cam2base_raw, self_mask=None, max_qd_rad_s=None)` → `{mode, weight, seq, n_occ_cells, n_free_cells, n_skipped_fast, integrate_ms}`；
     - `carve_obb(r_mat, center, size_m)`、`stamp_obb(r_mat, center, size_m, rgb=(220, 140, 40))`、`mark_stale_box(lo_xyz, hi_xyz)`；
     - `query_obb_batch(r_mats, centers, sizes, use_inflated=True)` → `(N, 6) int64`（并行调用 `obbSingleCounts`）；
     - `export_display(esdf_slice_z_m=0.060, t_level=None, min_height_m=0.009)` → `{occ_xyzrgb, unk_xyz, esdf_slice, esdf_slice_z_m}`；
     - `reset()`、`stats()`（13 键，`backend` 返回 `"cpp"`）、`snapshot_arrays()`（`{log_odds, state, last_seen_seq, shape}`）。
   - `ensureEdt()` **EDT 约定 B**：仅以 `state == kTriOcc` 为障碍；当无 `OCC` 体素时，`esdf_m` 全填 **`1.0f`**，`occ_inflated` 全填 `false`，并在 `double` 下判 `edt[i] * vs <= inflation_m + 1e-12`（对齐 [live_world_map.py L411-L419](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L411-L419)）。
2. **`occ_connected_components_stats_core(occ, min_voxels)`（对齐 `scene3d.rs:2555` 与 [scene_3d_calib.py L603-L611](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L603-L611)）**：
   - 将三维 `occ (nx, ny, nz)` 沿 `Z` 投影成 `fg_xy`，做 XY 8-邻域两遍并查集连通域标记，按 `col_cnt >= min_voxels` 保留并紧凑重新编号 `1..B`，返回 `{labels: int32(nx, ny), n_voxels: int64(B,), bounds_ixyz: int64(B, 6)}`（格式与 [scene_3d_calib.py L612-L620](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L612-L620) 一致）。

---

### `T3`：`geometry_3d_core` —— 放置栅格、圆筒口沿、`KdTree3`/ICP/NBV 与 `cpp_core` 能力门面（`~740 行`）

- **新增文件**：
  - `reference/reBot-DevArm-Grasp/cpp_core/include/geometry_3d_core.hpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/geometry_3d_core.cpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/bindings_geometry3d.cpp`
  - 登记入 [CMakeLists.txt L42-L53](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L42-L53)、[bindings_common.hpp L20-L24](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_common.hpp#L20-L24)（`register_geometry3d`）与 [bindings.cpp L18-L22](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp#L18-L22)。
- **9 项导出精确迁移契约（全部在无 GIL 下执行）**：
  1. **放置表面栅格 3 核**（对齐 `place_grid.rs:64-990` 与 [place_surface.py L486-L533,L644-L657,L814-L827](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L486-L533)）：
     - `place_grid_build(us, vs, z_m, k, t_cb, center_xy, zone_yaw_rad, zone_half_xy, zone_radius_m, roi_radius_m, len_0, open_0, nu, nv, res, rx, ry, cell_height_quantile, z0_quantile, self_occlusion_depth_m)` → `{roi_count, pts_base_count, inside_idx_count, denom, coverage, H, counts, inside, known_raw, XY, uu, vv}`；
     - `place_grid_finish(h, known, inside, z_plane, nu, nv, obstacle_height_m)` → `{obstacle, occupied_frac, h_res_smooth, blocked_strict, obstacle_only}`（精确对齐 `3×3` 盒滤波孤立噪点抑制、已知邻居 `3×3` 中值平滑与边界 `1.0f` 阻塞掩码）；
     - `place_evaluate_yaws_batch(inside, blocked_strict, obstacle_only, h_res_smooth, xy, strict_masks, soft_masks, flat_thr, pref_xy, center_xy, plane_n, plane_d)` → `list[dict]`（并行扫描全部 yaw 掩码，对齐 `<1e-9`）。
  2. **圆筒容器口沿与手内物 3 核**（对齐 `container_rim.rs:379-990` 与 [container_place.py L425-L437,L516-L527,L658-L684](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L425-L437)）：
     - `inspect_in_hand_object_core(depth_mm, k, t_cam2tcp, jaw_gap_m, in_hand_depth_range_m, finger_box_x_range_m, finger_pad_thickness_m, finger_z_half_m, palm_housing_back_x_m, max_in_hand_tcp_x_m, min_in_hand_pts, min_radial_clearance_m, r_inner_m=None, max_object_points=2048)`；
     - `fit_cylinder_rim_core(points_base, rough_xy_m, table_z_m, min_rim_inliers=120, min_arc_span_deg=90.0, max_residual_mad_m=0.005, cavity_warn_high_frac=0.25, cavity_warn_below_rim_m=0.030, prior_radius_m=None, prior_height_m=None)`；
     - `fit_rim_locked_radius_core(points_base, init_xy_m, fixed_radius_m, z_rim_hint_m, min_rim_inliers=120, min_arc_span_deg=90.0, max_residual_mad_m=0.005, cavity_warn_high_frac=0.25, cavity_warn_below_rim_m=0.030)`（3 轮 Kåsa + 25 轮 Huber-IRLS 高度锥权，`0.020 m` 阻尼、`1e-7` 收敛判据）。
  3. **`KdTree3` + ICP / NBV 3 核**（对齐 `scene3d.rs:2132-2550` 与 [scene_3d_nbv_core.py L375-L441,L1450-L1463,L1718-L1730](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_core.py#L375-L441)）：
     - `symmetric_nn_stats_core(pts1, pts2, max_pts=8000, max_dist_m=0.050)`；
     - `trimmed_icp_rigid(p1, p2, gates_m, max_iters=15, bidirectional=False, step_mode="median", trim_pct=80.0, trim_floor_m=1e-4, min_pairs=30, eps_m=1e-5, translation_only=True)`（必须完整支持 `"median"` 与 `"trimmed_mean_75"` 两种 `step_mode`）；
     - `nbv_visibility_gain_batch(grid, bounds_m, voxel_size_m, shadow_pts, k, t_cands, img_hw, margin_px, min_depth_m, max_depth_m, distance_m, occ_state)`。
- **更新 [cpp_core/__init__.py L67-L90](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/__init__.py#L67-L90) 与 [utils/cpp_backend.py L15-L27](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/cpp_backend.py#L15-L27)（`~45 行`）**：
  - Before 只有 `_VISION_EXPORTS` 与 `vision_available()`；
  - After 新增 `_SPATIAL_3D_EXPORTS`（上面 T1+T2 全部 9 项）与 `_GEOMETRY_3D_EXPORTS`（上面 T3 全部 9 项），新增：
    - `spatial_3d_available() -> bool`、`geometry_3d_available() -> bool`
    - `require_cpp_spatial_3d(mod=None)`、`require_cpp_geometry_3d(mod=None)`（扩展未编译或任一导出缺失，立即抛含缺失列表的 `RuntimeError`，供调用方 fail-closed 与单测 mock）
    - 在 `utils/cpp_backend.py` 完整转发上述 4 个新函数。

---

### `T4`：全仓 **15 个 Python 源码文件** 统一由 `rust_core` 切流至 `cpp_core`（`~390 行`）

所有 Python 基准路径（`use_cpp=False` / `cpp_backend=False`）**100% 保留为 `<1e-9` / 逐位对拍真源**；全部 15 个文件逐行切换表如下：

| # | 文件与精准行号 | 配置 / 参数改名与旧键 fail-closed | 原生调用切换目标 |
|---|---|---|---|
| 1 | [utils/scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L143-L238) & `#L463-L535, #L969-L1022` | `Scene3DConfig.rust_backend` → `cpp_backend`；`parse_scene_3d_config` 遇 `"rust_backend" in raw` 抛 `ValueError("scene_3d.rust_backend was retired in 20261208-03a; use scene_3d.cpp_backend")`；`use_rust` → `use_cpp` | `from cpp_core import require_cpp_spatial_3d` → `.neighbor_support_filter` / `.backproject_pixels` / `.build_voxel_esdf_core` |
| 2 | [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L206-L220) & `#L361, #L681-L717, #L756, #L778` | `rust_backend` → `cpp_backend`、`use_rust` → `use_cpp` | `require_cpp_spatial_3d().build_mesh_packed`；`PersistentWorldMap(..., use_cpp=...)` |
| 3 | [utils/scene_3d_calib.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L47-L69) & `#L109-L114, #L156, #L598-L611` | `rust_backend` → `cpp_backend`；`self._rust_tm` → `self._cpp_tm` | `require_cpp_spatial_3d().TemporalMedian` 与 `.occ_connected_components_stats_core` |
| 4 | [utils/scene_3d_nbv_core.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_core.py#L364-L381) & `#L418-L436, #L482, #L545-L550, #L1270, #L1290, #L1443-L1464, #L1715-L1726` | `use_rust` / `rust_backend` → `use_cpp` / `cpp_backend` | `require_cpp_geometry_3d().{symmetric_nn_stats_core, trimmed_icp_rigid, nbv_visibility_gain_batch}` |
| 5 | [utils/scene_3d_nbv_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_nbv_flow.py#L256-L258) | 透传参数 `rust_backend=` → `cpp_backend=bool(getattr(self.cfg, "cpp_backend", False))` | 调用 `evaluate_two_view_overlap` |
| 6 | [utils/live_world_map.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_world_map.py#L584-L707) | `use_rust` → `use_cpp`，`self.use_rust` → `self.use_cpp` | `require_cpp_spatial_3d().PersistentWorldMapCore` |
| 7 | [utils/corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L50-L164) & `#L209, #L552, #L645-L713` | `PlanningTriStateGrid.rust_backend` → `cpp_backend`；`build_planning_tristate_grid(..., cpp_backend=False)`；`audit_trajectory_corridor(..., cpp_backend=None)`；L209 传入 `use_cpp=False` | `require_cpp_spatial_3d().{build_planning_tristate_grid_core, obb_grid_counts_batch}` |
| 8 | [utils/place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L113-L168) & `#L392-L435` | 导入与重导出 `_call_rust_place_yaws` → `_call_cpp_place_yaws`；`_parse_closed_loop_config` 遇 `"rust_backend" in raw` 抛 `ValueError("pick_and_place.closed_loop.rust_backend was retired in 20261208-03a; use cpp_backend")`，改为校验 `cpp_backend = raw.get("cpp_backend", False)` | 构入 `PlaceClosedLoopConfig(cpp_backend=cpp_backend, ...)` |
| 9 | [utils/place_scan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_scan.py#L246-L275) | `fuse_depth_frames(..., use_cpp: bool = False)` | `require_cpp_spatial_3d().TemporalMedian` |
| 10 | [utils/place_surface.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L120) & `#L481-L534, #L643-L655, #L798-L828, #L893, #L1062-L1086` | `PlaceClosedLoopConfig.rust_backend` → `cpp_backend`；`_call_rust_place_yaws` → `_call_cpp_place_yaws` | `require_cpp_geometry_3d().{place_grid_build, place_grid_finish, place_evaluate_yaws_batch}` |
| 11 | [utils/container_place.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/container_place.py#L68) & `#L217, #L402-L438, #L498-L528, #L634-L685` | `ContainerPlaceConfig.rust_backend` → `cpp_backend`（`parse_container_place_config` 遇 `"rust_backend" in raw_d` 抛 `ValueError` fail-closed）；`use_rust` → `use_cpp` | `require_cpp_geometry_3d().{fit_cylinder_rim_core, fit_rim_locked_radius_core, inspect_in_hand_object_core}` |
| 12 | [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L862-L941) & `#L1187-L1195` | `scene_3d_rust` → `scene_3d_cpp`、`place_rust` → `place_cpp`；上电前检出任何旧键 `rust_backend` / `estop.rust_guard` 直接打印报错并返回 `None`；对 `scene_3d.cpp_backend`、`pick_and_place.{closed_loop,container}.cpp_backend` 做 `bool`、`--no-estop` 互斥与 `require_cpp_*` 能力校验 | `require_cpp_spatial_3d()`（scene_3d / persistent_map）；`require_cpp_spatial_3d() + require_cpp_geometry_3d()`（place / container） |
| 13 | [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L349-L368) & `#L716-L729` | `--scene-3d-rust` → `--scene-3d-cpp`、`--place-rust` → `--place-cpp`（保持分别绑定 `--scene-3d`、`--place/--auto-clear` 报错 `exit 2` 不变） | 透传 `live_ui.prepare_live_startup` |
| 14 | [scripts/analysis/container_rim_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/container_rim_offline_check.py#L184) | `backproject_pixels(vs, us, z, K, T_cam2base, use_cpp=False)` | 与 Python 基准对齐 |
| 15 | [scripts/checks/estop_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/estop_offline_check.py#L11) & `#L882-L1052, #L1082-L1092` | 移除 `GUARD_BIN_CANDIDATES`、`GUARD_UDP_MSG`、`sc_rust_guard`、`--rust-guard`、`--real-evdev` | 保留其余 7 个核心急停离线测试场景零改动 |

---

### `T5`：物理清退 `rust_core/`、卸载残留 wheel、清理 `default.yaml` 与 `.gitignore`（`删 ~7,000 行 / 改 ~35 行`）

1. **物理删除 Rust 子工程与卸载残留环境包**：
   - `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS rm -rf reference/reBot-DevArm-Grasp/rust_core`；
   - `rm -rf /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core`（清理 `.gitignore` 忽略未入库的 `target/` 与 `bin/rebot-estop-guard`）；
   - `/home/knox/miniforge3/envs/rebot/bin/python -m pip uninstall -y rebot_rust_core`（确保 `rebot` 环境下 `find_spec("_rebot_rust_core") is None`）。
2. **清理 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)**：
   - 删除 [L854-L857](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L854-L857) `estop.rust_guard` 块；
   - 将 [L942](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L942) `rust_backend: false` 改为 `cpp_backend: false`（注释更新为 C++ 放置表面栅格/三态走廊核，默认关闭）；
   - 在 [L1007](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1007) `pick_and_place.container` 下补充 `cpp_backend: false`（与 `ContainerPlaceConfig.cpp_backend` 对齐，默认关闭）；
   - 将 [L1042](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1042) `rust_backend: false` 改为 `cpp_backend: false`（注释更新为 C++ 3D 建图核，默认关闭）。
3. **清理 [.gitignore](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/.gitignore#L12-L13)**：
   - 删除 `rust_core/target/` 与 `rust_core/bin/` 两行。

---

### `T6`：7 个测试文件重构、全量 18 符号对拍套件、AST 门禁与三件套封口（`~780 行`）

1. **淘汰旧 Rust 单测并新建双 C++ 对拍套件（全面覆盖 18 项符号 + 本次 Bug 防回归）**：
   - `git rm tests/test_rust_core_parity.py tests/test_rust_batch3_n7_n8.py tests/test_estop_guard_offline.py`；
   - **新建 `tests/test_cpp_spatial_3d_parity.py`（`~440 行`）**：
     - 完整迁移原 `test_rust_core_parity.py` 全部合成对拍病例（随机深度、深度悬崖、`1×1`/`5×5`、时序窗口 `1..15`、三态规划格、`M3D1` 表面网格、OBB 扫掠计数）改调 `cpp_core`（`REBOT_CPP_3D_REQUIRED=1` 时缺符号硬失败）；
     - **新增 4 项硬回归用例**：
       1. `BoundedWorkerPool` 大阵列覆盖校验（用 `640×480` 输入跑 `neighbor_support_filter` 与 `TemporalMedian`，断言首行到最后第 `480` 行 / 最后一像素全与 Python 参考逐位一致，直接锁死 `thread_pool.hpp` 分块截断不复发）；
       2. `build_voxel_esdf_core` 与 `PersistentWorldMapCore` 全空网格（无点/全 `FREE`）ESDF 精确等于 `1.0f`；
       3. 对角连通（仅斜向接触、`6-邻域` 为 1 格孤岛）体素簇必须被 `object_min_voxels=2` 正确剔除；
       4. `obb_grid_counts_batch` 严格返回 `(M, 6)` 且无第 7 列偏移；
     - 迁移原 `TestLiveUiRustFlagValidation` 为 `TestLiveUiCpp3dFlagValidation`：测 `--scene-3d-cpp`、`--place-cpp`、`--no-estop` 互斥、`require_cpp_spatial_3d`/`require_cpp_geometry_3d` 缺失能力 fail-closed，以及旧废弃键 `scene_3d.rust_backend` / `closed_loop.rust_backend` / `container.rust_backend` / `estop.rust_guard` 上电前一律拒绝。
   - **新建 `tests/test_cpp_geometry_3d_parity.py`（`~340 行`）**：
     - 完整迁移 `place_grid_build`、`place_grid_finish`、`place_evaluate_yaws_batch`、原 `test_rust_batch3_n7_n8.py`（`container_rim` 3 核 + `symmetric_nn_stats_core` + `evaluate_two_view_overlap(cpp_backend=True)`）与 `trimmed_icp_rigid`（`"median"` 与 `"trimmed_mean_75"` 两种模式）+ `nbv_visibility_gain_batch` 对拍及故障注入 fail-closed 测试。
2. **同步更新剩余 4 个测试文件**：
   - [tests/test_live_world_map.py L89-L316](file:///mnt/rebot/rebotRS/tests/test_live_world_map.py#L89-L316)：`use_rust` → `use_cpp`、`rust_backend` → `cpp_backend`、mock `cpp_core.require_cpp_spatial_3d`；
   - [tests/test_place_path_shadow_audit.py L346-L386](file:///mnt/rebot/rebotRS/tests/test_place_path_shadow_audit.py#L346-L386)：`test09_corridor_native_plus_cpp_parity`（`rust_backend` → `cpp_backend`）；
   - [tests/test_place_scan.py L124-L152](file:///mnt/rebot/rebotRS/tests/test_place_scan.py#L124-L152)：`test_cpp_temporal_median_parity`（`use_rust` → `use_cpp`）；
   - [tests/test_layering.py L41-L46,L76-L77,L171-L187](file:///mnt/rebot/rebotRS/tests/test_layering.py#L41-L46)：删除 `EXTERNAL_LAYER["rust_core"]` 与 `"rust_core"` 模块归一化；将 `test_rust_core_facade_stays_l1` 替换为 `test_zero_rust_core_imports_and_dir`（断言 `not (DEVARM / "rust_core").exists()`，并用 `ast.parse` 全量扫描 `reference/reBot-DevArm-Grasp/`、`tools/`、`tests/`、`scripts/` 所有 `.py` 文件的 `Import`/`ImportFrom`，断言零 `"".join(("rust", "_core"))` 或 `"".join(("_rebot_", "rust", "_core"))` 导入！不直接触发运行态字符串门禁）。
3. **更新架构文档与变更登记三件套**：
   - [docs/ARCHITECTURE.md L27-L115](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L27-L115)：移除 L1 `rust_core/`、移除 §3b `Rust 内核准入`、更新 §4 矩阵 `scene_3d.cpp_backend` / `pick_and_place.{closed_loop,container}.cpp_backend` 与 `evaluate_two_view_overlap(cpp_backend=True)`；
   - [cpp_core/README.md L43-L44](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md#L43-L44)：更新模块清单与对拍测试链接（删除 `rust_core` 引用）；
   - [reference/reBot-DevArm-Grasp/scripts/README.md L81](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L81)：移除 `estop_offline_check.py` 的 `--rust-guard` 说明；
   - [scripts/verify_sources.py L255-L296,L1565-L1584](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L255-L296)：在 `config/default.yaml`、`.gitignore`、`scripts/main.py` 等 `ALLOWED_LOCAL_MODS` 注释块追加 `20261208-03a` 清理说明；
   - [docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)：回填 `20261208-03a` 验收战报并置为 `🟢`。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（执行完毕必须逐条全绿）

```bash
# 1. 重新配置并编译唯一扩展 cpp_core/_rebot_cpp_core.so（退出码必须为 0）
/home/knox/miniforge3/envs/rebot-ros/bin/cmake \
  -S /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core \
  -B /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -G Ninja \
  -DCMAKE_CXX_COMPILER=/home/knox/miniforge3/envs/rebot-ros/bin/g++ \
  -DPython3_EXECUTABLE=/home/knox/miniforge3/envs/rebot/bin/python
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build \
  /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j

# 2. 18 项 C++ 导出符号 & 环境无残留 PyO3 wheel 校验
/home/knox/miniforge3/envs/rebot/bin/python -c '
import importlib.util, sys
sys.path.insert(0, "/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp")
import cpp_core
assert cpp_core.is_available() and cpp_core.vision_available()
assert cpp_core.spatial_3d_available(), "missing spatial_3d exports"
assert cpp_core.geometry_3d_available(), "missing geometry_3d exports"
assert importlib.util.find_spec("_rebot_rust_core") is None, "stale _rebot_rust_core wheel remains!"
print("CPP_3D_SYMBOLS_18_OK", cpp_core.build_info())
'

# 3. 物理目录与运行态零 Rust 残留校验（tests/scripts 历史脚本注释豁免，由 AST 门禁管 import）
test ! -e /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/rust_core
! /home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS \
  grep -n "rust_core\|_rebot_rust_core\|rebot-estop-guard\|rust_backend\|use_rust\|rust_guard\|--scene-3d-rust\|--place-rust" -- \
  "reference/reBot-DevArm-Grasp/" "tools/"

# 4. 越界零修改隔离校验（输出必须完全为空）
/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS \
  diff --stat -- \
  "reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/include/teleop_core.hpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/src/teleop_core.cpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/src/ik_planner_core.cpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/include/vision_cloud_core.hpp" \
  "reference/reBot-DevArm-Grasp/cpp_core/src/vision_cloud_core.cpp" \
  "tools/smolvla_live.py" \
  "reference/reBot-DevArm-Grasp/utils/attitude_candidates.py" \
  "reference/reBot-DevArm-Grasp/utils/smolvla_client.py" \
  "reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py"

# 5. 架构 AST 门禁（含全仓零 rust_core import）、脚本布局与上游快照校验
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  /mnt/rebot/rebotRS/tests/test_layering.py \
  /mnt/rebot/rebotRS/tests/test_scripts_layout.py
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/scripts/verify_sources.py

# 6. 定向 C++ 3D 对拍、CLI 门禁与自检（REBOT_CPP_3D_REQUIRED=1 禁止跳过）
REBOT_CPP_3D_REQUIRED=1 /home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  /mnt/rebot/rebotRS/tests/test_cpp_spatial_3d_parity.py \
  /mnt/rebot/rebotRS/tests/test_cpp_geometry_3d_parity.py \
  /mnt/rebot/rebotRS/tests/test_live_world_map.py \
  /mnt/rebot/rebotRS/tests/test_place_path_shadow_audit.py \
  /mnt/rebot/rebotRS/tests/test_place_scan.py \
  /mnt/rebot/rebotRS/tests/test_container_place.py \
  /mnt/rebot/rebotRS/tests/test_scene_3d.py \
  /mnt/rebot/rebotRS/tests/test_gripper_safety.py
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py --selftest
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/container_rim_offline_check.py --selftest
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/estop_offline_check.py

# 7. 全量离线回归
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q /mnt/rebot/rebotRS/tests/
```

**必过断言**：
- 第 1~3 步、第 5 步退出码全部为 `0`；`rust_core/` 不存在且运行态目录 grep 命中数为 `0`；
- 第 4 步越界模块 `git diff --stat` 为空；
- 第 6 步 `REBOT_CPP_3D_REQUIRED=1` 下零 skipped、零 failed，`BoundedWorkerPool` 大阵列、空网格 ESDF=`1.0f`、6-邻域、`obb_grid_counts_batch` 6 列全部有硬断言通过；
- 第 7 步全量 `pytest tests/` 零失败。

### 3.2 分阶段有支撑真机灰度（Stage A → B → C）

| 阶段 | 启动命令与开关 | 现场条件与人工辅助 | 必过验收判据 |
|---|---|---|---|
| **Stage A**<br>只读单帧 C++ 3D 建图与网格 | `/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/main.py --scene-3d --scene-3d-cpp` | 桌面放 2~3 个常见物体，机器人在 `ready` 静止观测（不开抓取运动） | 1. Web `8766` `M3D1` 表面网格、3D 点云与 ESDF 热力切片与 `--scene-3d` 默认 Python 路径视觉一致；<br>2. 建图+EDT 单帧耗时明显低于 Python 基线、500 Hz 环无抖动 |
| **Stage B**<br>只读多视角活体地图 | `/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/main.py --scene-3d --scene-3d-cpp --scene-3d-live-map` | 借助 Ready 态 Free-J1 轻微人工水平转角观测多视角累积 | Log-Odds 多视角累积平滑、薄壁边缘不因抖动被挖穿、ESDF 切片实时更新无异常报错 |
| **Stage C**<br>有支撑闭环放置 C++ 表面栅格灰度 | `/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/main.py --place --place-cpp` | 桌面放置软支撑垫与待放方块，操作员手握急停开关、全程有支撑观察 | 1. 观察位多 `yaw` 放置栅格生成与三态体素 OBB 校验耗时稳定、无异常全拒；<br>2. 放物全过程平顺稳定、**零半空松爪** |

### 3.3 交付复用清单模板（执行完成后须随交付报告实填）

| 复用资产 | 文件路径 | 复用函数 / 常量 / 结构体 | 行号 | 本次迁移 / 扩展说明 |
|---|---|---|---|---|
| 现有 Pybind11 模块分裂机制 | `cpp_core/src/bindings_common.hpp`, `bindings.cpp` | `ReopenedClass`, `register_*` | `L20-L78` | 延续按域拆分编译单元，新增 `register_spatial3d` / `register_geometry3d` |
| 现有 `cpp_core` 能力分发门面 | `cpp_core/__init__.py`, `utils/cpp_backend.py` | `_VISION_EXPORTS`, `vision_available` | `L67-L81` | 平行扩展 `_SPATIAL_3D_EXPORTS` / `_GEOMETRY_3D_EXPORTS` 与 fail-closed 校验器 |
| 现有 Python L1/L3 数值对拍真源 | `utils/{scene_3d_ref,live_world_map,corridor_audit,place_surface,container_place,place_scan,scene_3d_nbv_core}.py` | 18 项原 Rust 对应 Python 函数 | 见 §0.2 表 | 全量保留作 `<1e-9` / 逐位对拍真源，仅切流原生分发至 `cpp_core` |
| 现有工作区在途 C++ 文件 | `cpp_core/include/{thread_pool,env_field_view,spatial_3d_core}.hpp`, `cpp_core/src/spatial_3d_core.cpp` | `BoundedWorkerPool`, `EnvFieldView`, `voxelEsdfCore` 等 | 全文件 | 接管并修复线程池截断与 `std::vector<bool>` 并发写缺陷后正式编入 CMake |
