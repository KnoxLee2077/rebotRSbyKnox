# 任务书 `20261208-03c`（Rev.1）：桌面 3D 物体表征与 Antipodal 6-DoF 抓取候选（`Phase 1 T1–T4 + 条件化 Phase 2 T5`）

> **任务书编号**：`20261208-03c`（`Rev.1`）  
> **状态**：已定稿待执行（本轮仅定稿修订版任务书，工作区业务源码未做任何改动）  
> **前置前提**：依赖 `20261208-03a`（`spatial_3d_core`、`geometry_3d_core`、`rust_core/` 清退）先完成固化；与 `20261208-03b` **Phase 1 完全并行独立（0 行共用改动）**  
> **本版修订依据**：核验了 [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1-L21,L115-L200,L465-L575,L1049-L1080,L1696-L1765)、[side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L944-L995)、[scene_3d_calib.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L598-L680)、[ordinary_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ordinary_grasp.py#L296-L315)、[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L615-L640)、[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L397-L420,L701-L712) 与 `Log/scene3d/`、`Log/obs/`、`20261209/` 盘面实况，修正 `T2`/`T3` 接线与口径并补全复用盘点。

---

## 给人看的白话导读

### 一句话背景
主抓取管线现在遇到倾斜、不规则或侧边凸起的物体时，主要靠平面矩形框推出来的俯视/侧向姿态池挑抓点，没有“物体局部 3D 表面法向 + 双指对映（Antipodal）”候选；但按 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3 规定，新算法在实测耗时没过 `10 ms` 且接口没稳定两周前，**不能直接塞进 C++**。这份 `Rev.1` 任务书先盘清楚仓里已有的工具（直接复用 `vision_cloud_math` 算点云、不重写轮子），**Phase 1 全程 0 行 C++ 改动**：只在 L1 写纯 Python 基准模块（带精确写死的 `SplitMix64` 随机器），把 `Antipodal` 抓点严丝合缝接进 `attitude_candidates` 的打分和闭合宽度接口，再拿真机现成的 `Log/scene3d/` 关键帧深度实测多视角收益与耗时；**只有拿数据跨过 4 道 Go/No-Go 门锁，Phase 2 才进 C++**。

### 一表速览

| 主题 | 编号 | 发现的问题（核验后的源码 / 盘面证据） | 一句话怎么改 | 改完肉眼 / 现场看到什么变化 |
|---|---|---|---|---|
| 🟡 先查复用再立 L1 基准 | `T1` | `scene_3d_calib` 只有 2D XY 框、`ordinary_grasp._obb_points` 是 2D 像素框；`vision_cloud_math` 已具点云/平面能力应直接复用；需经 `cpp_backend` 调 `occ_connected_components_stats_core`；采样须先锁死 `SplitMix64` 每步公式 | 新建 L1 `utils/local_surface_3d.py`（复用 `vision_cloud_math` + `cpp_backend`），固定 `SplitMix64`（含 `(u>>11)*2^-53`、拒绝采样与 5 组参考向量）并实现 4 个核心算法 | 既不重复造点云轮子，又把 1:1 确定性随机器写死，未来进 C++ 可逐候选零分歧对拍 |
| 🔴 打通主抓接线与闭合宽度口径 | `T2` | `AttitudeCandidate` 原先没有 `antipodal` 来源、全字段推导和闭合宽度例外；点云其实已在 `select_attitude_grasp(depth_mm, K, T_cam2base)`；`mode: legacy` 下 `--grasp-3d` 会成空操作；CLI 在 `main.py:615-640` 且 Phase 1 不应碰 `CandEvalConfig` C++ | 扩 `source_kind="antipodal"`（完整推导 `tilt`/`family`/`open_axis`/`T_pre`）及 `closing_axis_extent_m`；`AttitudeContext` 增 `local_points_base` 就地提云；`grasp_3d_enabled` 绑定 `mode=="scored"`（`--grasp-3d --legacy` `exit 2`）；**0 C++ 改动** | 不改上游采集流，`--grasp-3d` 真正融进打分池且和 `side_gates` 宽度检查不打架 |
| 🟡 拿实采 `Log/scene3d` 关键帧真实摸底 | `T3` | `Log/obs/*.json` 无深度图、`20261209/ep_*` 是遥操作演示不宜称“成功抓取率”；只有 `Log/scene3d/*/keyframes/kf_*/` 带真机 `depth_mm.png + K + T_cam2base` | 改以 `Log/scene3d/` 多关键帧一致性与合成解析真值为主评估多视角增益/合法抓点/IK 可行率，`20261209` 仅作单帧耗时测试 | 评估口径严谨无虚报，直接产出是否值得进 C++ 的量化报表 |
| 🟢 基准单测与开关隔离 | `T4` | 需覆盖 `SplitMix64(0)` 前 5 参考向量、`antipodal` 候选 schema、闭合宽度、默认关不变与 `exit 2` | 新增 `test_tabletop_antipodal_3d.py`，验证算法真值、候选合规性与默认路径逐位不变 | 离线一键跑通，保底老主抓链路毫无损伤 |
| 🟡 条件化 C++ 迁出（Go/No-Go 门锁） | `T5` | 只有 `T3` 实测跨过 `>= 10 ms` 热点与多视角正收益门槛才值得写 C++ | 维持 4 项 **Go/No-Go 门锁**，全达标后才在 `object_geometry_core` 落 C++ 并做 `< 1e-9` 对拍 | 绝不盲目写 C++；解锁后有 `SplitMix64` 保证按序逐项 `< 1e-9` 对齐 |

### 分组细讲

- **复用盘点与 `SplitMix64` 工程对齐（`T1`）**  
  - **为什么不直接复用既有“OBB”函数**：源码核验表明，[ordinary_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ordinary_grasp.py#L296-L315) 的 `_obb_points` 处理的是 2D 图像 YOLO 识别框；[scene_3d_calib.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L598-L680) 虽调了 `occ_connected_components_stats_core`，但它在 L3 层且只输出平行于底座 XY 轴的最小/最大矩形框，没有 3D PCA 旋转轴，也不含 `80³ @ 2 mm` 多帧表面熔丝。真正的 L1 点云底座投影已在 [vision_cloud_math.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vision_cloud_math.py#L1-L60)——所以 `T1` **直接复用** `vision_cloud_math` 做底座过滤与桌平面判定，并通过 L1 同层的 [cpp_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/cpp_backend.py#L25) 合法调用 `require_cpp_spatial_3d().occ_connected_components_stats_core`。  
  - **怎么确保随机种子未来和 C++ 一模一样**：先把 `SplitMix64` 每一步位移/乘法、`uint64 -> float64`（`(u >> 11) * 2^-53`）、无偏边界抽样（拒绝采样）和部分 Fisher-Yates 无放回抽样全写死在文档和 Python 里，并用 `seed=0` 前 5 个 64 位整数做单测硬锁。

- **为什么这次补全了 `AttitudeCandidate` 和点云通路，`T2` 才能真正跑通？（`T2`、`T3`）**  
  - **原来卡在哪里**：直接把一个 `[4x4]` Antipodal 抓姿扔进 `attitude_candidates.py` 会当场报错或打偏分——因为下游要求每个候选必须有 `source_kind`、`family`、`tilt_deg`、`heading_offset_deg`、`open_axis`、`dir_label` 和 `T_pre`，且 `closing_axis_extent_m`（L1049）会拿 2D `top_rect_m` / `ctx.open_xy` 去量开口，对任意朝向的 3D 抓姿来说口径冲突。好在源码核验发现：`select_attitude_grasp` 的参数表里本来就已经传进了 `grasp, depth_mm, K, T_cam2base`！  
  - **怎么改顺**：在 `AttitudeContext` 补 `local_points_base`（没传就由 `_build_context` 直接调 `vision_cloud_math.mask_cloud_base` 现提，不用动 `grasp_flow`/`base_frame_grasp`）；给 `source_kind` 增 `"antipodal"` 并由 `T_g` 几何反推全部必填字段、`closing_axis_extent_m` 直接返回实测点对间距 `jaw_width_m`；再把 `grasp_3d_enabled` 与 `mode == "scored"` 死锁绑定、Phase 1 **零 C++ 改动**。评估则实事求是：用 `Log/scene3d/*/keyframes/` + 解析合成真值看精度和覆盖，用 `20261209/` 单测耗时。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 仓库与环境基准
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`
- **C++20 增量构建命令**（仅 Phase 2 `T5` 条件解锁后使用）：`/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j`
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作规范与台账**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)

### 0.2 架构与语言边界裁决
- **Phase 1（`T1–T4`）严格 0 C++ 改动（与 `20261208-03b` 完全解耦）**：
  - 全部 4 个新几何/抓点算法实现于新建 **L1 纯算法模块** `reference/reBot-DevArm-Grasp/utils/local_surface_3d.py`；允许依赖同层 L1 `utils/cpp_backend.py`（`require_cpp_spatial_3d().occ_connected_components_stats_core`）与 `utils/vision_cloud_math.py`（满足 `tests/test_layering.py` 的 `layer(dst) <= layer(src)` 规则）；严禁反向依赖 L2–L5；
  - 必须同步登记 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) 与 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py::LAYER_MODULES)（`L1` 集合；**严禁新增 `FROZEN_EXCEPTIONS`**）；
  - **Phase 1 不扩展 `ik_planner_core.hpp::CandEvalConfig`**，从而完全不与 `03b` 产生文件级交叉；开启 `--grasp-3d` 时 `validate_pool` 仅复用既有 Python 接口 `planner.check_collision_traj(..., use_cpp=...)`（若 `CandEvalConfig` 3D 批量加速确有需求，留待 `03b` 合入与 Phase 2 之后再议）。
- **Phase 2（`T5`，条件化 C++ 迁出 — 严守 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3 六条）**：
  - **仅当 Phase 1 `T3` 在仓内实采数据上同时满足以下 4 项 Go/No-Go 条件后方可启动**：
    1. **实测热点**：单帧/单物体完整流水线（`extract_tabletop_objects_3d` + `LocalRoiSurfaceFuser` + `estimate_surface_normals_pca` + `sample_antipodal_grasps_6dof`）实测中位耗时 **`>= 10.0 ms`**；
    2. **真实增益**：在 `Log/scene3d/` 多关键帧及合成真值基准上，多视角熔丝 / Antipodal 6-DoF 相比单帧或常规俯/侧基线体现可量化正收益（覆盖率/抓点稳定率/IK 通过率提升）；
    3. **接口冻结**：`utils/local_surface_3d.py` 对外 API 与数据结构连续稳定 `>= 2` 周（或获得用户书面批准提前解锁）；
    4. **确定性对拍基准**：Python L1 与 C++ 共用同一精确定义（含参考向量校验）的 `SplitMix64`，支持 `< 1e-9` 按序逐候选项对拍。
- **脚本登记**：`T3` 新增 `reference/reBot-DevArm-Grasp/scripts/analysis/grasp_3d_antipodal_offline_eval.py`，同步登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py)（`ANALYSIS` 集合）。

### 0.3 严禁触碰清单与默认回退边界
- **严禁触碰清单**：
  1. Phase 1 期间整个 `reference/reBot-DevArm-Grasp/cpp_core/` 目录（`git diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/` 在 Phase 1 验收时必须为空）；
  2. `utils/teleop_*`、`tools/teleop_collect.py`、`utils/smolvla_*`、`tools/smolvla_live.py`、`utils/corridor_audit.py`；
  3. `utils/grasp_flow.py`、`utils/base_frame_grasp.py`（无需修改即可通过 `select_attitude_grasp` 现有参数拿到 `depth_mm/K/T_cam2base`）；
  4. [tests/test_gripper_safety.py](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py) 与 `tests/test_layering.py::FROZEN_EXCEPTIONS` 严禁修改或新增例外；
  5. `utils/vision_cloud_math.py:319` 与 `cpp_core/src/vision_cloud_core.cpp:808` 原采样逻辑保持不动（仅注释/文档记录其存在跨语言随机序列分叉风险，不破坏既有对拍）。
- **默认回退边界**：
  - `config/default.yaml` 中 `attitude_select.mode: legacy`（[L398](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L398)）、`attitude_select.cpp_batch_eval: false`（[L419](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L419)）与新增 `attitude_select.grasp_3d_enabled: false` 默认保持不变；
  - 不传 `--grasp-3d` 时，`select_attitude_grasp`、`generate_candidates`、`closing_axis_extent_m` 与 `validate_pool` 行为**逐位等价于现网基线**；
  - 显式传 `--grasp-3d` 与 `--legacy` 互斥、或配置为 `grasp_3d_enabled=True` 而运行态 `att_cfg.mode != "scored"`（如纯 `mode: legacy` 未经 `apply_side_preset` 切至 `scored`）、或参数超界时，上电前直接 `exit 2` / `ValueError` **fail-closed**，绝不静默变成空操作。

---

## 一、现状痛点与量化依据（含既有资产复用盘点）

### 1.1 先查复用：既有模块能力边界与复用裁决

| 既有资产 | 核验后的实际能力与局限 | `20261208-03c` 复用决策 |
|---|---|---|
| [vision_cloud_math.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vision_cloud_math.py#L1-L60)（L1） | 具备 `mask_cloud_base`、`measure_local_table_z`、`fit_table_plane_base`、`flying_pixels` | **直接复用**：`T2` 提取局部底座点云直接调用 `mask_cloud_base`；桌面过滤沿用其平面系数规范 |
| [cpp_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/cpp_backend.py#L25)（L1） | 导出 `require_cpp_spatial_3d().occ_connected_components_stats_core`（9 项 `spatial_3d` C++ 内核） | **直接复用**：`extract_tabletop_objects_3d` 在体素连通域分支可选经 L1 `cpp_backend` 调之（纯 NumPy 保底并行） |
| [scene_3d_calib.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_calib.py#L598-L680)（L3） | 调 `occ_connected_components_stats_core` 后仅输出世界轴对齐 **2D XY 最小外接矩形**，无 3D PCA `OBB` 朝向、无 `80³@2mm` ROI 熔丝，且居 L3 不可被 L1/L2 调用 | **不复用意义重叠代码**：L1 `local_surface_3d` 补齐真实 3D PCA OBB、多帧 ROI 熔丝与法向/Antipodal（L1 可向上服务全层） |
| [ordinary_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/ordinary_grasp.py#L296-L315) | `_obb_points` 仅为 **2D 图像像素角点** 解析器（`result.obb.xyxyxyxy`） | **无 3D OBB 重叠**：不适用 3D 点云任务 |
| `backup/pre-purge-20261107` `scripts/vision/` | `instance_segmenter.py` / `depth_metrics.py` 为旧 RGB 掩码投影与 2D 高度统计，无多视角局部体素融合、PCA 法向或 Antipodal 采样 | **仅参考语义，不回迁旧代码** |

### 1.2 现状痛点清单

| 编号 | 现状 / 痛点 | 核验后的源码或盘面依据 | 对应任务 |
|---|---|---|---|
| **P1** | 缺少 3D 表面法向/Antipodal 基准，且跨语言 RNG 不一致存在对拍漂移风险 | [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L7-L20,L936) 仅围绕目标顶面几何枚举俯/斜/侧姿态；[vision_cloud_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/vision_cloud_core.cpp#L808) 用 `mt19937_64` 而 `vision_cloud_math.py:319` 用 `PCG64`，若新模块仍用 NumPy 默认 RNG，将来 Phase 2 移入 C++ 时存在采样结果漂移风险 | `T1`, `T5` |
| **P2** | `AttitudeCandidate`、`closing_axis_extent_m` 与 CLI/mode 接线尚不兼容任意 3D Antipodal 抓姿 | [AttitudeCandidate](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L466-L486) `source_kind` 只有 `steepest\|param\|template`；[closing_axis_extent_m](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1049-L1080) 依赖 `top_rect_m` / `ctx.open_xy`；`attitude_select.mode` 默认 `"legacy"`（[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L398)）；CLI 开关区在 [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L615-L640) | `T2` |
| **P3** | 缺少以真机多关键帧深度（`Log/scene3d/`）和解析真值为依据的性能/增益量化门禁 | `Log/obs/*.json` 只有元数据无深度图；`/mnt/rebot/datasets/grasp_episodes/20261209/ep_*` 含 `round_trip_demo_use_segments` 等遥操作演示，不宜当作“成功抓取率”基准；只有 `Log/scene3d/*/keyframes/kf_*/` 带实采 `depth_mm.png + K + T_cam2base` | `T3` |
| **P4** | 缺失覆盖 `SplitMix64` 向量、Antipodal schema、`mode=="scored"` 强约束与默认不变的离线单测 | 需要新建 `tests/test_tabletop_antipodal_3d.py` 锁定 Phase 1 行为后再谈真机或 Phase 2 | `T4` |

---

## 二、分项实施规范（`Phase 1 T1–T4` + `Phase 2 T5`，代码级详版）

### `T1`：新建 L1 模块 `utils/local_surface_3d.py` 与精确 `SplitMix64` 规范（~380 行）
- **目标文件**：
  - 新建 `reference/reBot-DevArm-Grasp/utils/local_surface_3d.py`（L1）
  - 登记 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) 与 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py)（`LAYER_MODULES["L1"]` 新增 `"local_surface_3d"`；严禁改 `FROZEN_EXCEPTIONS`）
- **实施细则**：
  1. **精确 `SplitMix64` PRNG 规范（~30 行，消除未来 C++ 歧义）**：
     - 常量 `M = 0xFFFFFFFFFFFFFFFF`；
     - `next_u64()`:
       ```python
       self._state = (self._state + 0x9E3779B97F4A7C15) & M
       z = self._state
       z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
       z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
       return (z ^ (z >> 31)) & M
       ```
     - `next_f64()`: `(self.next_u64() >> 11) * (2.0 ** -53)`（对应 C++ `static_cast<double>(nextU64() >> 11) * 0x1.0p-53`）；
     - `next_bounded(n: int) -> int`（`n > 0`）：Lemire/标准无偏拒绝采样 `threshold = ((1 << 64) - n) % n`，循环取 `r = self.next_u64()` 直到 `r >= threshold` 返回 `r % n`；
     - `choice_indices(n: int, k: int) -> list[int]`（`0 <= k <= n`）：确定性部分 Fisher-Yates 无放回抽样（维护 `pool = list(range(n))`，对 `i in range(k)` 取 `j = i + self.next_bounded(n - i)` 并交换 `pool[i], pool[j]`，返回 `pool[:k]`）；
     - **实算标准参考向量（`SplitMix64(seed=0)` 前 5 个输出，写入 `T4` 断言）**：
       - `[0] 0xe220a8397b1dcdaf` (`f64 = 0.88331080821364261`)
       - `[1] 0x6e789e6aa1b965f4` (`f64 = 0.43152799704850997`)
       - `[2] 0x06c45d188009454f` (`f64 = 0.026433771592597743`)
       - `[3] 0xf88bb8a8724c81ec` (`f64 = 0.97088197815382848`)
       - `[4] 0x1b39896a51a8749b` (`f64 = 0.10634669156721244`)
  2. **数据结构 `TabletopObject3D` 与 `extract_tabletop_objects_3d`**：
     - `@dataclass` `TabletopObject3D`：`obj_id: int`, `voxel_count: int`, `center_base: np.ndarray (3,)`, `extents_m: np.ndarray (3,)`, `obb_axes: np.ndarray (3,3)`, `z_min_m: float`, `z_max_m: float`, `footprint_area_m2: float`, `points_base: Optional[np.ndarray]`；
     - `extract_tabletop_objects_3d(points_base, table_plane, *, voxel_size_m=0.008, min_height_m=0.008, max_height_m=0.35, min_points=30, use_cpp_cc=False)`：
       - 输入验证 fail-closed（`(N, 3)` 且过滤或拒绝非有限值，`voxel_size_m > 0`）；
       - 桌面高度过滤复用 `vision_cloud_math` 同源平面方程 `ax + by + cz + d` 保留 `[min_height_m, max_height_m]` 范围内点；
       - 体素连通聚类：`use_cpp_cc=True` 时通过同层 `utils.cpp_backend.require_cpp_spatial_3d().occ_connected_components_stats_core(occ, min_voxels)` 调用；`False` 时用纯 NumPy/BFS 26-邻域聚类作完全对拍基准；
       - 对每个连通簇求 3×3 协方差 PCA 特征向量构建右手系 `obb_axes`（`det == +1.0`）与紧致包围盒尺寸 `extents_m`。
  3. **`LocalRoiSurfaceFuser`（`80³ @ 2 mm` 多视角局部表面体素平均熔丝）**：
     - 参数校验：`grid_dim in [16, 160]`（默认 `80`）、`voxel_size_m in [0.001, 0.01]`（默认 `0.002`）、`center_base` 有限 `(3,)`；
     - `fuse_frame(points_base, *, weight=1.0, max_weight=10.0)` 与 `extract_points(*, min_weight=1.0) -> np.ndarray`。
  4. **`estimate_surface_normals_pca(points, *, radius_m=0.012, max_k=24, view_origin_base=None)`**：
     - 邻域协方差最小特征向量估计法向，按 `view_origin_base - p` 点积为正统一定向，并返回 `(normals (M, 3), curvatures (M,))`。
  5. **`sample_antipodal_grasps_6dof(points, normals, table_plane, *, finger_half_thickness_m=0.008, finger_len_m=0.088, max_jaw_width_m=0.085, min_jaw_width_m=0.008, friction_cos_min=0.88, max_candidates=48, seed=42)`**：
     - 使用 `SplitMix64(seed)`（`choice_indices` 抽样锚点 + 近邻配对）生成对向点对 `(p_a, p_b)`，校验开口 `[min_jaw_width_m, max_jaw_width_m]` 与双向摩擦锥余弦 `>= friction_cos_min`；
     - 围绕抓闭轴生成多组接近角 `T_tcp (4,4)`（满足指尖长度 `finger_len_m` 与半厚 `finger_half_thickness_m` 不触及 `table_plane`），返回包含 `T_tcp`、`jaw_width_m`、`antipodal_cos`、`score` 的有序列表。

### `T2`：主抓取 `--grasp-3d` 完整接线、`AttitudeCandidate` schema 与 `mode=="scored"` 绑定（~175 行，0 C++）
- **目标文件**：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L397-L445)（`attitude_select:` 段）
  - [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L116-L250), [L372-L575](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L372-L575), [L936-L1085](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L936-L1085), [L1553-L1850](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1553-L1850)
  - [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L615-L645) 与 [live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L855-L955)
- **实施细则**：
  1. **配置与几何常数明确化（`default.yaml` + `AttitudeConfig`）**：
     - 在 `default.yaml` `attitude_select:` 段新增：
       ```yaml
       grasp_3d_enabled: false
       grasp_3d_roi_voxel_size_m: 0.002
       grasp_3d_roi_grid_dim: 80
       grasp_3d_friction_cos_min: 0.88
       grasp_3d_max_candidates: 48
       grasp_3d_coal_filter: true
       ```
     - 在 `AttitudeConfig`（L116–148）新增以上 `grasp_3d_*` 字段；同步核对并更新 `parse_attitude_config`（L181）及任何衍生拷贝路径（如 `apply_side_preset` L372、`grasp_vlm_advisor` 等拷贝 `AttitudeConfig` 处）；**同时保留 `AttitudeConfig.finger_half_thickness_m` 默认为 `None`（未实测仅许俯抓）语义不动**，生成候选时从 `_fht_m(ctx, cfg)`（来自 `attitude_select.finger_half_thickness_m: 0.008` L403 或 `ik_candidates.finger_half_thickness_m: 0.008` L709）与 `ctx.finger.finger_len_m`（来自 `ik_candidates.finger_len_m: 0.088` L708）取实测指夹尺寸；
     - **强约束 `mode == "scored"`**：在 `parse_attitude_config`（或启动校验）中，若 `grasp_3d_enabled=True` 且最终生效 `cfg.mode != "scored"`，**直接抛 `ValueError` / 上电前 `exit 2` fail-closed**（确保 `--grasp-3d` 绝不会在 `mode: legacy` 下变成空操作）。
  2. **零侵扰点云直达通路（`AttitudeContext` + `select_attitude_grasp`）**：
     - `select_attitude_grasp`（L1746）**现有签名已经直接接收 `(grasp, depth_mm, K, T_cam2base)`**；
     - 在 `AttitudeContext`（L489–520）新增可选字段 `local_points_base: Optional[np.ndarray] = None`，并在 `_build_context`（L1696）增加对应可选参数；当 `cfg.grasp_3d_enabled` 为 `True` 且未外部传入 `local_points_base` 时，`_build_context` 直接调用既有 L1 `vision_cloud_math.mask_cloud_base(grasp, depth_mm, K, T_cam2base, ...)` 提取目标底座系点云传入 `AttitudeContext`，**完全不需要改 `grasp_flow.py` 或 `base_frame_grasp.py` 传参链**。
  3. **`AttitudeCandidate(source_kind="antipodal")` 全字段与 `closing_axis_extent_m` 推导规则**：
     - 扩展 `AttitudeCandidate.source_kind`（L470）文档与合法集为 `"steepest" | "param" | "template" | "antipodal"`；
     - 在 `generate_candidates`（L936）中，当 `cfg.grasp_3d_enabled` 且 `ctx.local_points_base` 非空时，调用 `local_surface_3d.estimate_surface_normals_pca` + `sample_antipodal_grasps_6dof` 并**严格按现有下游字段推导每个候选**（同时保留现有俯/斜/侧候选做退路）：
       - `source = "antipodal_3d"`, `source_kind = "antipodal"`, `variant_key = f"antipodal|{idx:02d}|t{tilt_deg:.1f}|w{jaw_w*1000:.0f}"`;
       - `tilt_deg = math.degrees(math.acos(np.clip(-float(T_g[2, 0]), -1.0, 1.0)))`（`tool_x = T_g[:3, 0]`）;
       - `family = family_of(tilt_deg, cfg.side_min_tilt_deg)`（复用 L430）;
       - `heading_offset_deg = _heading_rel(math.atan2(T_g[1, 0], T_g[0, 0]), _axis_outward_az(ctx.open_xy, ctx.j1_azimuth))`（复用 L526/L539）;
       - `open_axis`: 取 `tool_y_xy = T_g[:2, 1]` 归一化后与 `ctx.open_xy[:2]` 点积绝对值，`>= 0.7071` 为 `"short"`、否则 `"long"`（无水平分量时 `""`）;
       - `dir_label = "outward" if abs(heading_offset_deg) <= 90.0 else "inward"`;
       - `T_pre = _pre_from_grasp(T_g, ctx.pregrasp_offset_m)`（复用 L677），`pregrasp_offset_m = ctx.pregrasp_offset_m`，`pre_min_m = ctx.pregrasp_offset_m`;
       - `pose_info = {"antipodal_score": score, "jaw_width_m": jaw_w, "antipodal_cos": cos_v}`；
     - 在 `closing_axis_extent_m(cand, ctx)`（L1049）为 `cand.source_kind == "antipodal"` 增加精确分支：直接返回 `(float(cand.pose_info["jaw_width_m"]), "")`（实测对向点间距即任意 3D 闭合轴的真实工件厚度，彻底避免与 2D `top_rect_m` / `ctx.open_xy` 假定发生几何冲突）；
     - 候选池验证（`validate_pool` L1553）：继续走既有 IK/geodesic/`_gate_check`，开启 `cfg.grasp_3d_coal_filter` 且存在 Coal 碰撞模型时，调用 Python 既有 `planner.check_collision_traj(...)` 复核无碰（**不改 `CandEvalConfig` C++ 代码**）。
  4. **CLI 开关区分与接线（`scripts/main.py` L615–640 + `live_ui.py` L855–955）**：
     - 在 `scripts/main.py`（L615–640，`--cpp-batch-eval` L616、`--legacy` L622、`--fast` L630 同区）新增 `--grasp-3d`（`action="store_true"`）；
     - 在 `prepare_live_startup` 中明确区分两套概念：`--legacy`（融合启动逃生开关，回退旧纵向基线）与 `attitude_select.mode: legacy`；若同时传 `--grasp-3d --legacy` 直接 `exit 2` fail-closed；若开启 `--grasp-3d` 则在融合配置将内存 `attitude_select.mode` 确认为 `"scored"` 并置 `grasp_3d_enabled=True`（若被强制配成 `mode="legacy"` 则 `exit 2` 拒绝）。

### `T3`：真机 `Log/scene3d/` 多关键帧一致性评估与 `SplitMix64`/解析真值脚本 `grasp_3d_antipodal_offline_eval.py`（~200 行）
- **目标文件**：
  - 新建 `reference/reBot-DevArm-Grasp/scripts/analysis/grasp_3d_antipodal_offline_eval.py`
  - 登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py)（`ANALYSIS`）
- **实施细则**：
  1. **数据源精确划分（严禁虚报口径）**：
     - **主 3D 多视角评估集**：`Log/scene3d/<session>/`（如 `20261129-151028` 等 4 组真机扫描，每组内含 `frames.jsonl` 与多个 `keyframes/kf_*/{depth_mm.png, info.json}`，后者直接提供逐关键帧内参 `K` 与 `T_cam2base`）；
     - **辅助单帧测时集（可选）**：`/mnt/rebot/datasets/grasp_episodes/20261209/ep_*`（使用 `demo_frames/wrist_*_depth.png` 与 `demo_trajectory.npz` `T_cam2base`，**报告中明文标注仅用于单帧提取/采样延迟压测，不作为抓取成功率或有效候选率统计**，因该目录为遥操作演示数据）；
     - **显式排除 `Log/obs/*.json`**：仅含标定/观测元数据，无点云或深度图。
  2. **双维度 Ground-Truth 与真实评估指标**：
     - **(A) 解析合成真值基准**（已知精确半径/长宽高/表面法向/Antipodal 轴的倾斜圆柱与斜盒体多视角合成点云）：输出 `OBB 尺寸误差 (mm)`、`法向角度误差 (deg)`、`Antipodal 真值匹配精度/召回率`；
     - **(B) `Log/scene3d/` 真实关键帧多视角评估**：
       - 单帧 vs 多关键帧 `LocalRoiSurfaceFuser`（`80³@2mm`）熔丝前后有效表面点覆盖增幅；
       - 跨关键帧同一物体的 `TabletopObject3D` `extents_m` 标准差（几何一致性）；
       - 生成抓姿通过桌面指尖/掌壳安全净空与 `IkPlannerCore` IK 可解的比例，及分阶段中位 / P95 耗时（ms）；
       - 明确打印 `GO_NO_GO_CRITERIA_CHECK` 汇总（`total_pipeline_p50_ms >= 10.0 ms` 与多视角真实收益判定）。
  3. **内建 `--selftest`**：运行合成解析基准并打印 `SELFTEST PASS grasp_3d_antipodal_offline_eval`（退出码 `0`）。

### `T4`：Phase 1 离线单元测试与 `SplitMix64` 向量锁定（~200 行）
- **目标文件**：
  - 新建 `tests/test_tabletop_antipodal_3d.py`
- **实施细则**：
  1. **`SplitMix64(0)` 前 5 参考向量与 `choice_indices` 确定性测试**：逐项断言等于 `0xe220a8397b1dcdaf`、`0x6e789e6aa1b965f4`、`0x06c45d188009454f`、`0xf88bb8a8724c81ec`、`0x1b39896a51a8749b` 及对应 `f64`，`choice_indices` 无重复且全在 `[0, n)`。
  2. **`extract_tabletop_objects_3d` 与多视角熔丝测试**：合成倾斜桌面 + 已知尺寸倾斜圆柱/立方体，断言 `use_cpp_cc=False/True` 结果等价、`det(obb_axes)==+1.0`、尺寸误差 `< 10 mm`，且 `LocalRoiSurfaceFuser` 多视角覆盖高于单帧。
  3. **`AttitudeCandidate(source_kind="antipodal")` 与 `closing_axis_extent_m` 测试**：验证生成的每个 `antipodal` 候选 `family`/`tilt_deg`/`heading_offset_deg`/`open_axis`/`dir_label`/`T_pre` 全部有限非空，且 `closing_axis_extent_m(cand, ctx)` 精确等于 `jaw_width_m`（不因任意 3D 闭合轴与 `ctx.open_xy` 冲突而报错或偏误）。
  4. **开关隔离与 fail-closed 测试**：
     - `grasp_3d_enabled=False` 或 `mode="legacy"` 时现网 `select_attitude_grasp` 逐位一致；
     - `grasp_3d_enabled=True` 且 `mode="legacy"` 时 `parse_attitude_config` 必抛 `ValueError`（非静默空操作）；
     - `scripts/main.py` `--grasp-3d --legacy` 上电前 `exit 2`；`AttitudeConfig.finger_half_thickness_m=None` 未测量护栏依然生效。

### `T5`：条件化 Phase 2 — `object_geometry_core` C++ 下沉（仅在满足 4 项 Go/No-Go 后执行）
> [!IMPORTANT]
> **准入硬门锁**：未经 `T3` 真实评估确认同时满足 §0.2 的全部 4 项 Go/No-Go 条件，**严禁在 Phase 1 同步实施 `T5`**。

- **解锁后目标文件**：`cpp_core/include/object_geometry_core.hpp`、`cpp_core/src/object_geometry_core.cpp`、`cpp_core/src/bindings_object_geometry.cpp`、`CMakeLists.txt`、`cpp_core/__init__.py`、`tests/test_cpp_object_geometry_parity.py`（若需同步扩展 `CandEvalConfig` 3D 批量加速则在 `03b` 后评估引入）。
- **要求**：C++ 使用逐比特相同的 `SplitMix64` 状态机、`nextF64()`、无偏 `nextBounded()` 与按序归并结果，确保与 `utils/local_surface_3d.py` 候选顺序逐项一致且误差 `< 1e-9`。

---

## 三、验收门禁与分阶段灰度

### 3.1 Phase 1 离线自动化门禁（纯离线合成/实采评估，零真机依赖）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS
GRASP=$ROOT/reference/reBot-DevArm-Grasp

# 1. 语法编译校验
$PY -m py_compile \
  $GRASP/utils/local_surface_3d.py \
  $GRASP/utils/attitude_candidates.py \
  $GRASP/utils/live_ui.py \
  $GRASP/scripts/main.py \
  $GRASP/scripts/analysis/grasp_3d_antipodal_offline_eval.py \
  $ROOT/tests/test_tabletop_antipodal_3d.py

# 2. 分层、脚本布局与上游锁定校验（确认 local_surface_3d 仅在 L1 合法且无新增 FROZEN_EXCEPTIONS）
$PY -m unittest $ROOT/tests/test_layering.py $ROOT/tests/test_scripts_layout.py
$PY $ROOT/scripts/verify_sources.py

# 3. 离线评估脚本自检与仓内 Log/scene3d 真机关键帧评测（输出 Go/No-Go 四项指标）
$PY $GRASP/scripts/analysis/grasp_3d_antipodal_offline_eval.py --selftest
$PY $GRASP/scripts/analysis/grasp_3d_antipodal_offline_eval.py \
  --scene3d-root $GRASP/Log/scene3d \
  --episodes-root /mnt/rebot/datasets/grasp_episodes/20261209

# 4. 定向单测与全量回归
$PY -m pytest -v \
  $ROOT/tests/test_tabletop_antipodal_3d.py \
  $ROOT/tests/test_gripper_safety.py
$PY -m pytest -q $ROOT/tests/

# 5. Phase 1 C++ 与外围零改动断言（输出必须全空）
$GIT diff --stat -- \
  $GRASP/cpp_core/ \
  $GRASP/utils/teleop_bridge.py \
  $GRASP/utils/smolvla_hybrid_flow.py \
  $ROOT/tools/smolvla_live.py
```

- **必过断言**：步骤 1–4 全绿；步骤 5 输出为空（确认 Phase 1 0 C++ 改动）；不传 `--grasp-3d` 时 `scripts/main.py` 行为逐位不变。

### 3.2 分阶段有支撑真机灰度（`Stage A → B → C`）

> [!CAUTION]
> 真机开始前确认独立硬件支撑与急停开关就位；需先通过 `T3` 在 `Log/scene3d/` 确认生成抓姿无穿桌与奇异姿态后再上真机开启 `--grasp-3d`。

| 阶段 | 启动命令与现场条件 | 验收判据（全过方可进下一阶段） |
|---|---|---|
| **Stage A（默认关闭基线复核）** | `$PY $GRASP/scripts/main.py`（不加 `--grasp-3d` 裸跑） | 现网融合抓取流程与交付前基线完全一致 |
| **Stage B（预览与候选日志核验）** | `$PY $GRASP/scripts/main.py --grasp-3d`（在预览确认阶段查看 `antipodal_3d` 候选报告、闭合宽度与 IK 分数，确认安全再放行抓放） | ① `--grasp-3d --legacy` 被 `exit 2` 拒绝；② 倾斜杯/盒产出合理 `antipodal_3d` 候选且无穿桌；③ 无 `antipodal` 解时平滑回退俯/斜/侧候选 |
| **Stage C（真机实抓 5 次对比验证）** | 同 Stage B 命令；现场摆放常规与倾斜异形物体各执行 5 次抓取 | `5/5` 零碰桌、零碰撞、零半空松爪；若达标并解锁 `T5`，Phase 2 切流 C++ 与 L1 Python 一致 |

---

## 四、交付复用清单要求

执行者在提交最终验收说明时，必须附带完整复用清单表：
- **复用文件 | 复用函数/类/常量 | 行号 | 本单改动/复用说明**（须涵盖 `vision_cloud_math.mask_cloud_base`、`cpp_backend.require_cpp_spatial_3d().occ_connected_components_stats_core`、`default.yaml::attitude_select.finger_half_thickness_m` & `ik_candidates.finger_len_m`、`attitude_candidates.AttitudeCandidate / AttitudeContext / closing_axis_extent_m / _build_context / select_attitude_grasp`）。
