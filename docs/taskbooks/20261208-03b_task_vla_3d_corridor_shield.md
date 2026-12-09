# 任务书 `20261208-03b`（Rev.1）：VLA 3D 走廊护盾与目标豁免体素审计（`T1–T5`）

> **任务书编号**：`20261208-03b`（`Rev.1`）  
> **状态**：已定稿待执行（本轮仅定稿修订版任务书，工作区业务源码未做任何改动）  
> **前置前提**：依赖 `20261208-03a`（`spatial_3d_core`、`env_field_view.hpp`、`rust_core/` 清退）落地并先独立提交/固化  
> **与 `03c` 关系**：**零依赖 `20261208-03c`**（目标豁免包络在 `Stage 0` 直接复用 `03a` 已有的 `build_planning_tristate_grid` + `occ_connected_components_stats_core` + `det` 局部投影实现，不等待 `extract_tabletop_objects_3d`）  
> **本版修订依据**：核验了 [corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L541-L785)、[bindings_spatial3d.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_spatial3d.cpp#L406-L460)、[env_field_view.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/env_field_view.hpp#L111-L176)、[arm_planner.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L29-L33)、[smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L164-L360) 与 [smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L510-L534)，撤除无收益拆文件并精准复用既有基础设施。

---

## 给人看的白话导读

### 一句话背景
现在跑真机 VLA（[smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L510-L534)）时，安全护盾 `SmolVlaSafetyShield` 虽然留了 `corridor_grid` 参数位，但启动接线实际传进去的是 `None`，导致 VLA 只能防自碰撞和桌面高度，**完全看不见桌上的水杯、瓶子或非目标杂物**；另一方面，复核源码发现 C++ 原生扫掠路径 `corridor_native_backend` 和 `obb_grid_counts_batch` 其实已经存在，C++ `EnvFieldView` 里也已经写好了目标豁免计数（`occ_exempted`），只是还没有绑定到 Python、也还没有接上 VLA `Stage 0`。本修订版任务书去掉多余的 C++ 拆文件与重复建模，用最小增量把 **目标豁免体素绑定 + 三档盲区策略 + VLA Stage 0 建图** 真正接通，并用同一条实采轨迹配对自己的首帧深度图做离线误拒率校准后再上机。

### 一表速览

| 主题 | 编号 | 发现的问题（核验后的源码证据） | 一句话怎么改 | 改完肉眼 / 现场看到什么变化 |
|---|---|---|---|---|
| 🔴 暴露豁免计数并复用原生走廊通道 | `T1` | `EnvFieldView::countObbVoxels` 已在 C++ 实现 `occ_exempted`，但 [bindings_spatial3d.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_spatial3d.cpp#L406-L452) 仅绑定 6 参 `obb_grid_counts_batch`；[corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L541) 已有 `corridor_native_backend`，只需补豁免、三档 `unknown_policy` 与可选批量碰撞，**无需拆改 `ik_planner_core.cpp`** | 新增兄弟绑定 `obb_grid_counts_batch_exempt`（返回 `(N, 7)` 含 `occ_exempted`），在 `audit_trajectory_corridor` 原参数上扩展 `target_exempt_obb` 与三档 `unknown_policy`（保持默认与 `(N, 6)` 接口不动） | 不碰底层运动学内核边界，直接按策略统计近目标豁免体素、非豁免障碍与盲区体素 |
| 🔴 建“豁免岛”、单真源防支架撞桌与接通 VLA 3D 护盾 | `T2` | `smolvla_live.py:510,534` 实传 `corridor_grid=None`；`corridor_audit` 已扫掠 link6 相机支架 `camera_bracket`，而 `SmolVlaSafetyShield` 仅查相机光心单点未查 `camera_box_tcp` 8 角点下界；未校准前盲区容限不能拍脑袋填 `12` | `Stage 0` 用 `corridor_audit.build_planning_tristate_grid` + `occ_connected_components_stats_core` 建 `target_exempt_obb`；`validate_chunk` 增补 `camera_box_tcp` 8 角点底板检查，接通 `--enable-3d-shield`（默认关，`corridor_max_unknown_voxels: 0` 保守起步） | 开启 `--enable-3d-shield` 后，手腕/支架靠桌或靠非目标杂物会提前拦截停稳，抓目标本身不被误卡 |
| 🟡 同集配对离线回放校准 | `T3` | 以前混配不同会话的场景和轨迹不可靠；而 `20261209/ep_*` 目录下同一条录制里已同时带全套 `wrist_0000_depth.png` 与 `T_cam2base`/`q_cmd` | 新增 `vla_3d_shield_offline_replay.py`，用每条样本自己的首帧深度建场并回放同条样本轨迹，实测三档策略误拒率下界（明确遥操作轨迹仅作下界参考） | 上真机前拿到同场景配对的真实耗时与三档误拒对照，凭数据微调阈值 |
| 🟢 合并既有单测套件与真并发验证 | `T4` | `test_cpp_corridor_audit.py` / `test_smolvla_hybrid_vla.py` 并无原文件；`IkPlannerCore` 也没有 `gil_acquires` 计数器 | 分别归并至既有 `test_cpp_spatial_3d_parity.py`、`test_place_path_shadow_audit.py`、`test_smolvla_foundation.py`，并用多线程真并发吞吐替代不存在的计数器断言 | 全部融入现网三套核心测试集，逐项核验 C++/NumPy 零误差、支架 8 角点、`Stage 0` 与开关不变性 |
| 🟡 登记脚本三件套与文档矩阵 | `T5` | 新增离线脚本须登记才过 `test_scripts_layout.py` 门禁 | 登记 `scripts/README.md`、`tests/test_scripts_layout.py`（`ANALYSIS`）、`docs/ARCHITECTURE.md` | 架构分层与布局门禁全绿，0 新增 `utils/*.py` |

### 分组细讲

- **为什么取消 `ik_planner_core.cpp` 拆文件和 `auditTrajectoryCorridorNative`，改在 `bindings_spatial3d.cpp` + `corridor_audit.py` 做最小扩展？（`T1`）**  
  - **原来是什么样**：核验源码确认，[corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L586-L660) 已经实现了 `corridor_native_backend=True`（调 `IkPlannerCore.audit_swept_corridor_kinematics` 生成所有连杆 OBB，再调 `obb_grid_counts_batch` 一次扫完整条轨迹的体素占用）。硬把 `env_field_view.hpp`、`PlanarFloorSpec`、`T_hand_eye` 塞进 `IkPlannerCore` 不仅会倒灌模块依赖、`ik_planner_core.cpp` 拆文件还容易误切内部静态函数。  
  - **怎么解决**：**`0` 行改动 `ik_planner_core.{hpp,cpp}` 与 `bindings_planner.cpp`**！只在 [bindings_spatial3d.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_spatial3d.cpp#L452) 保留原 `obb_grid_counts_batch` 不动，在其下方加一个兄弟函数 `obb_grid_counts_batch_exempt`，直接调 C++ 里已经写好的 [EnvFieldView::countObbVoxels](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/env_field_view.hpp#L139-L176)（`apply_target_exempt=true`）并返回 `7` 列结果（多出第 `7` 列 `occ_exempted`）；并在 `corridor_audit.py` 原参数上直接复用 `corridor_native_backend`，可选对接既有的 `check_collision_traj_batch`（[bindings_planner.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_planner.cpp#L252-L264)）消除逐样本循环。  
  - **改完看到什么变化**：`IkPlannerCore`（运动学/Coal）与 `spatial_3d_core`（体素场）各管各的、职责清晰，C++/Python 在有无豁免框时都能严格逐体素 zero-diff 对拍。

- **两个“相机盒子”到底怎么分工，不再重复建模？（`T1`/`T2`）**  
  - **核对清楚的真相**：代码里其实有两处相机物理边界定义——① 体素/Coal 碰撞模型（[corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L373-L395)）使用的是 `link6` 系的 `PROVISIONAL_CAM_BRACKET_BOX_LINK6`（`118×100×96 mm`，已作为 `camera_bracket` 部件扫掠并在 Coal 中注册）；② 桌面安全高度保护（[teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L654-L667)）使用的是 `default.yaml:1100` `scene_3d.camera_box_tcp`（`45×98×42 mm`，基于光学相机标定外参 `T_he`）。  
  - **单真源裁决**：在 `corridor_audit` 扫掠体素/Coal 里**继续单一复用既有的 `camera_bracket`**，绝不再塞入第二个重合盒；而在 [SmolVlaSafetyShield.validate_chunk](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L295-L307) 原先只检查相机光心单点 `Tcam[2, 3]` 的位置，增补与 `teleop_bridge.py` 同源的 `camera_box_tcp` 8 角点桌面净空校验（仅在 `--enable-3d-shield` 开启时启用）。两者各司其职，零重复。

- **接通 VLA `Stage 0` 与用“同集配对数据”做客观校准（`T2`、`T3`）**  
  - **怎么接**：在 `SmolVlaLiveOrchestrator.run_episode()` 的 `Stage 0`——即 `move_to_standard_handoff` 成功停稳在 12 cm 交接位拿到 `det` 目标位置之后、`Stage 1` 闭环开始之前——用既有的 `corridor_audit.build_planning_tristate_grid(..., cpp_backend=True)` 构建局部三态场，再用 `occ_connected_components_stats_core` 从 `det` 半径内提取目标连通域做成 `target_exempt_obb`（空簇则回退 `target_exempt_box_m`），通过新增的 `shield.update_corridor_grid(grid, target_exempt_obb=...)` 挂进护盾。  
  - **怎么校**：仓内 `/mnt/rebot/datasets/grasp_episodes/20261209/ep_*/` 自身同时存着同一条抓取的 `demo_frames/wrist_0000_depth.png` 和全有限的 `demo_trajectory.npz`，`T3` 直接拿**同一条 episode 的首帧深度+轨迹自配对回放**，测出 `block_all` / `allow_target_halo_shadow` / `occ_only` 的真实下界误拒率；所以配置暂保守从 `corridor_max_unknown_voxels: 0` 起步，不在校准前硬拍 `12`。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 仓库与环境基准
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`
- **C++20 增量构建命令**：`/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j`
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作规范与台账**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)

### 0.2 执行前置与代码基线约束
1. **依赖 `20261208-03a` 先完成固化**：本单要求 `spatial_3d_core`（`buildPlanningTristateGridCore`、`occConnectedComponentsStatsCore`、`obbSingleCounts`）与 `env_field_view.hpp`（`EnvFieldView::countObbVoxels`、`occ_exempted`）已按 `03a` 就绪并独立固化。
2. **与 `20261208-03c` 彻底解耦**：`Stage 0` 建图与豁免框生成直接复用 `corridor_audit.build_planning_tristate_grid` 与 `occ_connected_components_stats_core`，**不引入** `03c` 任何代码。

### 0.3 架构与语言边界裁决
1. **保持 `IkPlannerCore` 与 `spatial_3d_core` 严格正交（零跨模块耦合）**：
   - **0 行改动** `ik_planner_core.hpp`、`ik_planner_core.cpp` 与 `bindings_planner.cpp`；不向 `IkPlannerCore` 塞入 `env_field_view.hpp`、`PlanarFloorSpec` 或 `T_hand_eye`；
   - 新增的 C++ 绑定只放一处：[bindings_spatial3d.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_spatial3d.cpp#L452)（仅暴露已在 `03a` `env_field_view.hpp` 准入并实现的 `EnvFieldView::countObbVoxels` 豁免参数），属于已有 C++ 内核 API 暴露补齐，无新算法引入；
   - `_SPATIAL_3D_EXPORTS`（[cpp_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/__init__.py#L86-L90)，9 项）保持不动以保护既有测试 mock；在 `cpp_core/__init__.py` 与 [utils/cpp_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/cpp_backend.py#L15-L31) 新增辅助能力查询函数 **`spatial_3d_has(name: str) -> bool`**（与既有 `planner_has` 对称）。
2. **桌面模型单一对齐**：
   - `corridor_audit`、`SmolVlaSafetyShield` 与 `Stage 0` 统一使用既有的标量 **`table_z_m`** 作为桌面水平参考（与 [smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L199-L311) 现网一致，不引入第二套 `PlanarFloorSpec` 造成语义分叉）。
3. **`camera_bracket` vs `camera_box_tcp` 单真源裁决**：
   - `corridor_audit.py`（[L373](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L373)、[L395](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L395)）继续单一使用 `PROVISIONAL_CAM_BRACKET_BOX_LINK6`（`camera_bracket`，`link6` 系 `118×100×96 mm`）进行 Coal 碰撞与三态体素扫掠；
   - `SmolVlaSafetyShield.validate_chunk`（[L295-L307](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L295-L307)）继续基于 `T_hand_eye` + `default.yaml:1100` `scene_3d.camera_box_tcp`（`45×98×42 mm`）做 8 角点桌面地板净空保护（`camera_box_floor`），不把 `camera_box_tcp` 再塞进体素扫掠 OBB。
4. **层与脚本登记**：
   - **0 新增 `utils/*.py` 模块**：不改 `tests/test_layering.py::LAYER_MODULES` 与 `FROZEN_EXCEPTIONS`；
   - `T3` 新增 `reference/reBot-DevArm-Grasp/scripts/analysis/vla_3d_shield_offline_replay.py`，同步登记 `scripts/README.md` 与 `tests/test_scripts_layout.py::ANALYSIS`。

### 0.4 严禁触碰清单与默认回退边界
- **严禁触碰清单**：
  1. `cpp_core/include/rt_loop_core.hpp`、`cpp_core/src/rt_loop_core.cpp`、`cpp_core/include/teleop_core.hpp`、`cpp_core/src/teleop_core.cpp`、`cpp_core/src/bindings_rt.cpp`、`cpp_core/include/ik_planner_core.hpp`、`cpp_core/src/ik_planner_core.cpp`、`cpp_core/src/bindings_planner.cpp`、`cpp_core/include/geometry_3d_core.hpp`、`cpp_core/src/geometry_3d_core.cpp`；
  2. `utils/teleop_*`、`tools/teleop_collect.py`、`utils/attitude_candidates.py`；
  3. [tests/test_gripper_safety.py](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py) 与 `tests/test_layering.py::FROZEN_EXCEPTIONS` 严禁改动或豁免；
  4. `bindings_spatial3d.cpp` 既有 `obb_grid_counts_batch`（6 参数、返回 `(N, 6)`）与 `_SPATIAL_3D_EXPORTS` 9 项列表严禁改动。
- **默认回退边界**：
  - `config/default.yaml` 中 `smolvla_hybrid.enable_3d_shield` 默认为 `false`（仅 CLI 传入 `--enable-3d-shield` 时开启）；
  - 未传 `--enable-3d-shield` 且调用 `audit_trajectory_corridor` 不传新增关键字参数时，VLA 护盾与走廊审计逻辑**逐位等价于现网基线**；
  - 非法参数（未知 `unknown_policy`、`max_* < 0`、`voxel_size_m <= 0.002`、未开 `--enable-3d-shield` 却传 `--unknown-policy`、`--enable-3d-shield` 与无外置场 `--sim-only` 冲突）在 `parse_smolvla_hybrid_config` / `startup_gates` 上电前 `exit 2` / `ValueError` fail-closed；运行时若 `enable_3d_shield=True` 且 `Stage 0` 建图失败，直接返回 `stage0_3d_shield_build_failed` 安全停位，绝不盲抓或半空松爪。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 核验后的源码或实测依据 | 对应任务 |
|---|---|---|---|
| **P1** | `EnvFieldView` 已在 C++ 实现目标豁免计数（`occ_exempted`），但 Python 未暴露入口且缺少盲区分级策略 | [env_field_view.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/env_field_view.hpp#L139-L176) 已支持 `apply_target_exempt` 与 `occ_exempted`，但 [bindings_spatial3d.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_spatial3d.cpp#L407-L452) 的 `obb_grid_counts_batch` 仅接收 6 个参数返回 `(N, 6)`；[corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L750-L756) 只要 `shadow+unseen+out > 0` 就整段判 `UNKNOWN` 拒绝 | `T1` |
| **P2** | `tools/smolvla_live.py` 实传 `corridor_grid=None`，且 `SmolVlaSafetyShield` 未检查 `camera_box_tcp` 8 角点净空 | [smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L510-L534) 传入 `corridor_grid=hw.get("corridor_grid")`（未构建，实为 `None`）；[smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L198,L295-L316) 既有公开 `self.corridor_grid` 与 `audit_trajectory_corridor` 调用分支始终未触发，且相机高度仅查光心单点 `Tcam[2, 3]` | `T2` |
| **P3** | 缺少同场景实采数据回放标尺，`corridor_max_unknown_voxels` 无依据拍脑袋设限有误卡/过松风险 | 现网 `/mnt/rebot/datasets/grasp_episodes/20261209/ep_*/` 同时存有同一条样本的 `demo_frames/wrist_0000_depth.png` 与全有限 `demo_trajectory.npz`，可做零错配的同集配对回放以确定保守下界阈值（需明示遥操作轨迹与 VLA 分布差异） | `T3` |
| **P4** | 既有三套单测文件尚未覆盖新增豁免绑定、`camera_box_tcp` 净空与 VLA `Stage 0` 护盾 | 核对 `tests/` 下现有测试为 [test_cpp_spatial_3d_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_spatial_3d_parity.py)、[test_place_path_shadow_audit.py](file:///mnt/rebot/rebotRS/tests/test_place_path_shadow_audit.py) 与 [test_smolvla_foundation.py](file:///mnt/rebot/rebotRS/tests/test_smolvla_foundation.py)，应直接就地扩展并登记新脚本 | `T4`, `T5` |

### VLA Stage 0 建图与 3D 护盾执行链示意图
```text
Stage 0: move_to_standard_handoff(...) -> 返回 ok=True & target=det (L1077-1095)
   |
   +--> [若 enable_3d_shield=False]: 原路进入 Stage 1 (行为逐位不变)
   |
   +--> [若 enable_3d_shield=True]:
         1. _read_wrist_frame(camera) + fk_tcp -> corridor_audit.build_planning_tristate_grid(..., cpp_backend=True)
            (若缺帧/全零深度/异常 -> stage0_3d_shield_build_failed 安全停位, 绝不盲抓)
         2. occ_connected_components_stats_core(grid.occ_raw) 邻域匹配 det -> target_exempt_obb (+ pad_m)
            (若无有效连通域 -> 回退 det 中心 + target_exempt_box_m)
         3. self.shield.update_corridor_grid(grid, target_exempt_obb=...)
               |
               v
Stage 1: SmolVlaSafetyShield.validate_chunk(Qa, ...)
   |-- L295-307: 检查 TCP + camera_box_tcp 8 角点桌面下界 -> camera_box_floor
   +-- L309-316: audit_trajectory_corridor(Qa, ..., corridor_native_backend=True,
                 cpp_backend=grid.cpp_backend, target_exempt_obb=..., unknown_policy=...)
                 |-- corridor_native_backend=True 已有 C++ 扫掠 (+ 可选批量 Coal)
                 |-- target_exempt_obb!=None -> obb_grid_counts_batch_exempt (返回 N×7 含 occ_exempted)
                 +-- 按 unknown_policy (block_all | allow_target_halo_shadow | occ_only) 判 PASS/BLOCKED
```

---

## 二、分项实施规范（`T1–T5`，代码级详版）

### `T1`：C++ 暴露 `obb_grid_counts_batch_exempt` 与 `corridor_audit.py` 扩展（~125 行）
- **目标文件**：
  - [bindings_spatial3d.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_spatial3d.cpp#L407-L453)
  - [cpp_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/__init__.py#L86-L115) 与 [utils/cpp_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/cpp_backend.py#L15-L31)
  - [corridor_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L247-L275), [L541-L785](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L541-L785)
- **实施细则**：
  1. **保留既有 `obb_grid_counts_batch` 原样不动，新增兄弟绑定 `obb_grid_counts_batch_exempt`（`bindings_spatial3d.cpp` after L452，~55 行）**：
     - 函数签名：
       ```cpp
       m.def(
           "obb_grid_counts_batch_exempt",
           [](const ArrU8& grid, std::tuple<double, double, double> origin_m,
              double voxel_size_m, const ArrF64& r_mats, const ArrF64& centers,
              const ArrF64& sizes, const ArrF64& exempt_r,
              std::tuple<double, double, double> exempt_center,
              std::tuple<double, double, double> exempt_size,
              double exempt_pad_m) -> py::array_t<int64_t>
       ```
     - 输入校验（fail-closed `py::value_error`）：`voxel_size_m > 0` 有限、`grid.ndim()==3` 非空、`r_mats/centers/sizes` 匹配 `(N,3,3)/(N,3)/(N,3)`、`exempt_r` 为 `(3,3)` 有限正交矩阵、`exempt_size` 全有限且全 `> 0`、`exempt_pad_m` 有限且 `>= 0`；
     - 在 `py::gil_scoped_release` + `rebot::parallel_for(n, 1, ...)` 中构造 `rebot::BorrowedTriStateView`（`nx, ny, nz, origin, voxel_size_m, grid.data()`）与 `rebot::Obb3d exempt_obb`（填入 `exempt_r`、`exempt_center`、`0.5 * exempt_size` 并设置轴向向量），调用已实现的 `rebot::EnvFieldView(view).countObbVoxels(part_obb, true, &exempt_obb, exempt_pad_m)`；
     - 输出 **`(N, 7)` `int64` 数组**，列顺序：`[free, occ, shadow, unseen, out, intersecting, occ_exempted]`。
  2. **能力查询补充（`cpp_core/__init__.py` + `utils/cpp_backend.py`，~10 行）**：
     - 保持 `_SPATIAL_3D_EXPORTS`（9 项）不变；新增 `spatial_3d_has(name: str) -> bool`（检查 `spatial_3d_available()` 且 `_rebot_cpp_core` 具备 `name`），并在 `utils/cpp_backend.py` 导出。
  3. **Python 参考实现与 `audit_trajectory_corridor` 扩展（`corridor_audit.py`，~65 行）**：
     - `CorridorAuditReport`（L247–275）追加带默认值的向后兼容字段：`occ_exempted_hits: int = 0`、`counted_unknown_hits: int = 0`（并在 `as_dict()` 同步透出）；
     - `_obb_grid_counts(...)`（及内部投影判定）补充可选 `target_exempt_obb: Optional[dict[str, Any]] = None`：计算候选采样点在 `target_exempt_obb` 局部坐标内各轴 `|delta_i| <= 0.5 * exempt_size[i] + pad_m` 的掩码，将命中的 `OCC` 与 `SHADOW` 体素（与 [env_field_view.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/env_field_view.hpp#L159-L168) 完全同义）转计入 `"occ_exempted"` 而不再计入 `"occ"`/`"shadow"`；
     - `audit_trajectory_corridor`（L541，**复用既有 `corridor_native_backend: bool = False`，不新增多余开关**）新增可选关键字参数（均带向后兼容默认值）：
       - `target_exempt_obb: Optional[dict[str, Any]] = None`
       - `unknown_policy: str = "block_all"`（合法集合 `{"block_all", "allow_target_halo_shadow", "occ_only"}`；非法值 `ValueError`）
       - `max_occ_voxels: int = 0`（`< 0` `ValueError`）
       - `max_unknown_voxels: int = 0`（`< 0` `ValueError`）
       - `target_halo_radius_m: float = 0.06`（`< 0` `ValueError`）
     - **刚体碰撞可选批量加速（L620–628）**：当 `corridor_native_backend=True`、`held_box_m is None`、`bracket_cfg is None` 且 `cpp_core_inst.collision_ready` 为 `True` 时，直接调用既有 `cpp_core_inst.check_collision_traj_batch(dense, [], "none", step, False)`（注：与现有 L619 `Scene.tabletop(table_z_m)` 桌面检查协同——桌面高度已由 `audit_swept_corridor_kinematics` 及 Coal 场景同步核查，若 `held_box_m`/`bracket_cfg` 定制或未就绪仍走原 `_collision_hits_with_cm`）；
     - **体素计数分流（L649–713）**：当 `use_cpp_obb` 为 `True` 且 `target_exempt_obb is not None` 时调用 `require_cpp_spatial_3d().obb_grid_counts_batch_exempt(...)`（解析第 7 列 `occ_exempted`）；当 `target_exempt_obb is None` 时继续调用原 `obb_grid_counts_batch`；
     - **三档盲区判定（L750–756）**：
       - 累计每个部件 `OBB` 时，若 `unknown_policy == "block_all"`：`counted_unknown += shadow + unseen + out`；
       - 若 `unknown_policy == "allow_target_halo_shadow"`：当部件中心到 `target_exempt_obb["center"]` 距离 `<= 0.5 * max(target_exempt_obb["size_m"]) + target_halo_radius_m` 时仅记近邻 `unseen/out` 豁免 `shadow`（或按配置豁免该邻域 `shadow`）；远端部件仍全额计入 `shadow + unseen + out`；
       - 若 `unknown_policy == "occ_only"`：`counted_unknown = 0`（仅用非豁免 `occ` 与刚体碰撞拦截）；
       - 判定公式：`totals["occ"] > max_occ_voxels -> "BLOCKED"`；`elif counted_unknown > max_unknown_voxels or totals["free"] == 0 -> "UNKNOWN"`；`else -> "PASS"`（注意默认 `unknown_policy="block_all", max_occ_voxels=0, max_unknown_voxels=0` 时与现网 L750–756 **逐比特等价**）。

### `T2`：`Stage 0` 本地三态场/豁免框构建与 `SmolVlaSafetyShield` 3D 护盾接线（~175 行）
- **目标文件**：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1220-L1263)（`smolvla_hybrid:` 段）
  - [smolvla_client.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_client.py#L71-L200)
  - [smolvla_hybrid_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L164-L320), [L977-L1105](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py#L977-L1105)
  - [smolvla_live.py](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L55-L120), [L505-L545](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L505-L545), [L592-L625](file:///mnt/rebot/rebotRS/tools/smolvla_live.py#L592-L625)
- **实施细则**：
  1. **配置默认保守（`default.yaml` + `smolvla_client.py`）**：
     - 在 `default.yaml` `smolvla_hybrid:` 段新增（全部向后兼容且默认关闭）：
       ```yaml
       enable_3d_shield: false
       corridor_unknown_policy: "allow_target_halo_shadow"  # block_all | allow_target_halo_shadow | occ_only
       corridor_voxel_size_m: 0.015
       corridor_max_occ_voxels: 0
       corridor_max_unknown_voxels: 0   # 保守零基准起步，待 T3 同集回放与 Stage B 核准后再决定是否放宽
       corridor_target_halo_radius_m: 0.06
       target_exempt_pad_m: 0.015
       target_exempt_box_m: [0.09, 0.09, 0.12]
       ```
     - 在 `SmolVlaHybridConfig`（L71–L115）与 `parse_smolvla_hybrid_config`（L127）加入对应字段与严格范围校验（`unknown_policy` 枚举、`voxel_size_m > 0.002`、`max_* >= 0`、`target_exempt_box_m` 正有限 3 元组；非法抛 `ValueError`）。
  2. **`SmolVlaSafetyShield` 扩展（`smolvla_hybrid_flow.py` L164–316）**：
     - `__init__` 保留 `self.corridor_grid`（L198），新增 `self.target_exempt_obb: Optional[dict[str, Any]] = None` 及 `self._cam_box_offset` / `self._cam_box_local_corners`（读取 `camera_cfg` 或 `scene_3d.camera_box_tcp` 默认 `(0.045, 0.098, 0.042)` / `(-0.008, 0.0, 0.004)`）；
     - 新增 `update_corridor_grid(self, grid: Any, *, target_exempt_obb: Optional[dict[str, Any]] = None) -> None` 更新运行期三态场与豁免框；
     - 在 `validate_chunk` L295–307（仅当 `self.cfg.enable_3d_shield` 为 `True`）：对每步 `Tcam` 计算 `camera_box_tcp` 8 个世界角点 `z` 分量，若 `min(corners_z) < self.table_z_m + float(self.cfg.floor_extra_margin_m)`，拒绝并返回 `self._reject("camera_box_floor", min_z=...)`；
     - 在 `validate_chunk` L309–316：当 `check_corridor and self.corridor_grid is not None and self.arm_planner is not None` 时，若 `self.cfg.enable_3d_shield` 为 `True`，调用 `audit_trajectory_corridor(Qa, self.arm_planner, self.corridor_grid, table_z_m=self.table_z_m, corridor_native_backend=True, cpp_backend=bool(getattr(self.corridor_grid, "cpp_backend", False)), target_exempt_obb=self.target_exempt_obb, unknown_policy=self.cfg.corridor_unknown_policy, max_occ_voxels=self.cfg.corridor_max_occ_voxels, max_unknown_voxels=self.cfg.corridor_max_unknown_voxels, target_halo_radius_m=self.cfg.corridor_target_halo_radius_m)`；否则保持 L311 原无参调用逐位不变。
  3. **`Stage 0` 精确插入点建图与豁免框提取（`smolvla_hybrid_flow.py` L1090–1099 之间）**：
     - 在 `move_to_standard_handoff` 返回 `hres["ok"] == True` 之后、`while True:` Stage 1 循环之前：当 `self.scfg.enable_3d_shield` 为 `True` 且 `self.shield.corridor_grid is None`（或允许每集刷新）时：
       1. 读取当前腕部深度与 `K`（`_read_wrist_frame(getattr(self.runtime, "camera", None))`），基于 `fk_tcp(q_cur)` 与 `T_he` 计算 `T_cam2base`；
       2. 调用 **`corridor_audit.build_planning_tristate_grid(depth_mm, K, T_cam2base, voxel_size_m=self.scfg.corridor_voxel_size_m, cpp_backend=True)`** 生成 `PlanningTriStateGrid`；
       3. 调用 `require_cpp_spatial_3d().occ_connected_components_stats_core(grid.occ_raw, min_voxels=6)` 提取连通簇，选出质心距 `hres["target"]`（`[det["x"], det["y"], det["z_top"]]`）`<= 0.10 m` 的目标连通域构建紧致 `target_exempt_obb`（附 `pad_m = self.scfg.target_exempt_pad_m`）；若连通域为空则回退为以 `det` 为中心、尺寸取 `self.scfg.target_exempt_box_m` 的轴对齐 `target_exempt_obb`；
       4. 调用 `self.shield.update_corridor_grid(grid, target_exempt_obb=target_exempt_obb)`；
       5. 若深度缺失、`stats["depth_all_zero"]` 或构建抛出异常：**直接 `_finalize(False, "stage0_3d_shield_build_failed", ...)` 并 return**，绝不降级放行盲抓。
  4. **CLI 与启动门禁（`tools/smolvla_live.py` L55–120, L510–545, L592）**：
     - 新增 `--enable-3d-shield` 与 `--unknown-policy`（未传 `--enable-3d-shield` 时单传 `--unknown-policy` 报 `exit 2`；`--enable-3d-shield` 与 `--sim-only` 冲突需明确拒批，除非测试 mock 注入 `corridor_grid`）；
     - `startup_gates` 确认 `spatial_3d_available()`、`spatial_3d_has("obb_grid_counts_batch_exempt")` 与 `planner_has("audit_swept_corridor_kinematics")` 全 `True`，缺任一项上电前 `exit 2` fail-closed。

### `T3`：同集配对离线回放校准脚本 `vla_3d_shield_offline_replay.py`（~150 行）
- **目标文件**：
  - 新建 `reference/reBot-DevArm-Grasp/scripts/analysis/vla_3d_shield_offline_replay.py`
  - 登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py)（`ANALYSIS`）
- **实施细则**：
  1. **同集零错配数据读取（主评测模式 `--episodes-dir /mnt/rebot/datasets/grasp_episodes/20261209`）**：
     - 对每条 `ep_*/`，读取该样本**自身**的 `demo_frames/wrist_0000_depth.png`（uint16 深度图）与 `demo_trajectory.npz` 内第一帧（或交接帧）的 `T_cam2base` 建出 `PlanningTriStateGrid`（同时从同目录 `manifest.json` / 桌面邻域生成目标 `target_exempt_obb`），再按 `replan_steps` 切块回放**该同条样本**的真实执行轨迹 `q_cmd` / `q_meas`！
     - （可选：`--scene3d-dir` 指定 `Log/scene3d/20261129-151028` 等记录中的 `frames.jsonl` + `keyframes/` 仅做网格构建与查询延迟压测，不混配给其他集做误拒率统计。）
  2. **三档策略量化对照与校准 caveats**：
     - 输出 `block_all`、`allow_target_halo_shadow`、`occ_only` 三档策略的 chunk 误拒率（False Reject Rate）、`occ_exempted_hits`、拦截原因分布与单次 `audit_trajectory_corridor` 平均/P99 耗时（ms）；
     - **输出报告显式标注 caveat**：“`20261209` 轨迹来自遥操作/示教成功动作，其几何平滑性高于 VLA 在线预测 chunk，因此本回放测得的误拒率仅为**下界参考**；最终 `corridor_max_unknown_voxels` 须在 Stage B 真机干燥/障碍测试中复核后再固化”。
  3. **内建 `--selftest`**：构造纯合成三态体素网格 + 无碰/碰撞两段轨迹，验证 `allow_target_halo_shadow` 放行目标光环且 100% 拦截近邻杂物碰撞轨迹，打印 `SELFTEST PASS vla_3d_shield_offline_replay`。

### `T4`：并入既有三套单测并补充真实多线程 GIL 释放断言（~170 行）
- **目标文件（全部合并进核验存在的测试文件，不凭空新造）**：
  - [tests/test_cpp_spatial_3d_parity.py](file:///mnt/rebot/rebotRS/tests/test_cpp_spatial_3d_parity.py)
  - [tests/test_place_path_shadow_audit.py](file:///mnt/rebot/rebotRS/tests/test_place_path_shadow_audit.py)
  - [tests/test_smolvla_foundation.py](file:///mnt/rebot/rebotRS/tests/test_smolvla_foundation.py)
- **实施细则**：
  1. **并入 `test_cpp_spatial_3d_parity.py`**：
     - `obb_grid_counts_batch_exempt` 与 Python `_obb_grid_counts(..., target_exempt_obb=...)` 逐体素 `max_diff == 0` 整数对拍（含 `occ_exempted`）；
     - 验证原有 `obb_grid_counts_batch` 依然只接受 6 参且返回 `(N, 6)`；非法 `exempt_size <= 0` / 维度不匹配抛 `ValueError`；
     - **真实无 GIL 并发测试**：用 `threading.Thread` 起 4 个工作线程并发调用 `obb_grid_counts_batch_exempt` 压测总吞吐，断言并发总墙钟明显小于串行累加（证明 `py::gil_scoped_release` 生效，替代不存在的 `IkPlannerCore.gil_acquires`）。
  2. **并入 `test_place_path_shadow_audit.py`**：
     - 测试 `audit_trajectory_corridor(..., corridor_native_backend=True, cpp_backend=..., target_exempt_obb=..., unknown_policy=...)`：
       - 目标盒内含 `OCC` 体素时 `occ_exempted_hits > 0` 且不拦伸爪；
       - 三档策略 `block_all` / `allow_target_halo_shadow` / `occ_only` 对近目标 `SHADOW` 与远端 `OCC` 的不同判决；
       - 默认参数下结果与现网 `CorridorAuditReport` 完全一致。
  3. **并入 `test_smolvla_foundation.py`**：
     - `SmolVlaSafetyShield.update_corridor_grid` 与 `camera_box_tcp` 8 角点下界拦截（`camera_box_floor`：光心 `> min_z` 但角点低于桌面）；
     - `Stage 0` 在 mock 深度图下的成功建图 + `occ_connected_components_stats_core` 目标框 / 空簇 fallback `target_exempt_box_m`；
     - `Stage 0` 深度全零或缺失且 `enable_3d_shield=True` 时必返 `stage0_3d_shield_build_failed`（不放行盲抓）；
     - 默认 `enable_3d_shield=False` 逐位不变；`smolvla_live` `--unknown-policy` 单独传参或冲突组合 `exit 2`。

### `T5`：架构登记与脚本三件套同步
- **目标文件**：
  - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)（补充 `obb_grid_counts_batch_exempt` 与 `smolvla_hybrid.enable_3d_shield` 矩阵说明）
  - [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md)（登记 `scripts/analysis/vla_3d_shield_offline_replay.py`）
  - [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py)（将 `vla_3d_shield_offline_replay.py` 加入 `ANALYSIS` 集合）
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)（核对 `ALLOWED_LOCAL_MODS` 中 `config/default.yaml` 的修改说明仍有效）

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线合成/同集配对回放，零真机依赖）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
CMAKE=/home/knox/miniforge3/envs/rebot-ros/bin/cmake
GIT="/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS
GRASP=$ROOT/reference/reBot-DevArm-Grasp

# 1. C++20 增量编译（仅 bindings_spatial3d.cpp 增量绑定）
$CMAKE --build $GRASP/cpp_core/build -j

# 2. 语法编译校验
$PY -m py_compile \
  $GRASP/cpp_core/__init__.py \
  $GRASP/utils/cpp_backend.py \
  $GRASP/utils/corridor_audit.py \
  $GRASP/utils/smolvla_client.py \
  $GRASP/utils/smolvla_hybrid_flow.py \
  $GRASP/scripts/analysis/vla_3d_shield_offline_replay.py \
  $ROOT/tools/smolvla_live.py

# 3. 分层、脚本布局与上游锁定校验
$PY -m unittest $ROOT/tests/test_layering.py $ROOT/tests/test_scripts_layout.py
$PY $ROOT/scripts/verify_sources.py

# 4. 离线回放自检与 20261209 同集配对回放校准
$PY $GRASP/scripts/analysis/vla_3d_shield_offline_replay.py --selftest
$PY $GRASP/scripts/analysis/vla_3d_shield_offline_replay.py \
  --episodes-dir /mnt/rebot/datasets/grasp_episodes/20261209

# 5. 定向既有套件与全量回归
$PY -m pytest -v \
  $ROOT/tests/test_cpp_spatial_3d_parity.py \
  $ROOT/tests/test_place_path_shadow_audit.py \
  $ROOT/tests/test_smolvla_foundation.py \
  $ROOT/tests/test_gripper_safety.py
$PY -m pytest -q $ROOT/tests/

# 6. 红线零改动校验（输出必须全空）
$GIT diff --stat -- \
  $GRASP/cpp_core/include/ik_planner_core.hpp \
  $GRASP/cpp_core/src/ik_planner_core.cpp \
  $GRASP/cpp_core/src/bindings_planner.cpp \
  $GRASP/cpp_core/include/rt_loop_core.hpp \
  $GRASP/cpp_core/src/rt_loop_core.cpp \
  $GRASP/cpp_core/include/teleop_core.hpp \
  $GRASP/cpp_core/src/teleop_core.cpp \
  $GRASP/cpp_core/include/geometry_3d_core.hpp \
  $GRASP/cpp_core/src/geometry_3d_core.cpp
```

- **必过断言**：
  - 步骤 1–5 全部退出码 `0`、`test_layering.py` 与 `test_scripts_layout.py` 零例外通过、`verify_sources.py` 全部 PASS；
  - 步骤 4 同集配对回放输出三档策略的误拒率下界与耗时分析报告；
  - 步骤 6 输出为空（确认 `ik_planner_core`、`rt_loop_core`、`teleop_core`、`geometry_3d_core` 零改动）；不加 `--enable-3d-shield` 时行为逐位不变。

### 3.2 分阶段有支撑真机灰度（`Stage A → B → C`）

> [!CAUTION]
> 真机开始前确认独立支撑杆、急停开关就位；因 `T3` 同集回放基于遥操作轨迹仅为误拒率**下界**，真机必须经过 Stage B 空桌与放障碍试探确认实时 chunk 误拒情况后再进 Stage C，切勿跳过 Stage B 直接加物体大干。

| 阶段 | 启动命令与现场条件 | 验收判据（全过方可进下一阶段） |
|---|---|---|
| **Stage A（默认关闭基线回归）** | `$PY /mnt/rebot/rebotRS/tools/smolvla_live.py`（不加 `--enable-3d-shield`，按现网默认参数跑 1 条空桌试跑） | 行为与交付前基线完全一致；零报错、零性能退化 |
| **Stage B（开 3D 护盾 + 障碍插手试探 & 阈值复核）** | `$PY /mnt/rebot/rebotRS/tools/smolvla_live.py --enable-3d-shield --unknown-policy allow_target_halo_shadow`<br>条件：在桌面放置非目标高大障碍物盒，观察 `Stage 0` 建图、自由近目标及靠近障碍时的真实 VLA chunk 拦截率 | ① `Stage 0` 建图稳定且正确框出 `target_exempt_obb`；② 连杆/`camera_bracket` 或 `camera_box_tcp` 靠近非目标障碍或过低擦桌时提前拦截停稳（不半空松爪）；③ 在无障碍正常近目标过程验证 `corridor_max_unknown_voxels`（如 `0` 是否足够，或按实测日志小幅上调） |
| **Stage C（近目标全流程抓放 5 条）** | 同 Stage B 命令（配合 Stage B 校准后的配置）；现场摆放目标物执行 5 次完整抓取 | ① 接近目标及目标邻域光环时不触发误拒；② 抓取与回撤全程零碰障、零误停；③ `5/5` 零半空松爪 |

---

## 四、交付复用清单要求

执行者在提交最终验收说明时，必须附带完整复用清单表：
- **复用文件 | 复用函数/类/常量 | 行号 | 本单改动/复用说明**（须涵盖 `env_field_view.hpp::EnvFieldView::countObbVoxels`、`bindings_spatial3d.cpp::obb_grid_counts_batch`（保持不动，新增 `obb_grid_counts_batch_exempt`）、`corridor_audit.build_planning_tristate_grid`、`corridor_audit.audit_trajectory_corridor`、`arm_planner.PROVISIONAL_CAM_BRACKET_BOX_LINK6`、`default.yaml::scene_3d.camera_box_tcp`、`smolvla_hybrid_flow.SmolVlaSafetyShield.validate_chunk`、`smolvla_hybrid_flow.SmolVlaLiveOrchestrator.run_episode`）。
