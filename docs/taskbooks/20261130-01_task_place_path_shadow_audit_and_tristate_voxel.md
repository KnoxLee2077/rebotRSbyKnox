# 任务书 20261130-01（Rev.1）：放物路径离线影子验收与规划用三态体素校验（方案 C）

- **任务书编号**：`20261130-01`（Rev.1 定稿时间：`2026-11-30 11:55`）
- **适用范围与当前裁决**：**仅放行离线合成验收与未拉平快照诊断原型；本单不签真实 `right_tray` 路径通过，不接 `place_flow`，不上电。**
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线 commit**：`b50dbd2`（保留工作区既有改动，严禁清理或覆盖并行工作）
- **强制 Python / Git**：`/home/knox/miniforge3/envs/rebot/bin/python` ｜ `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作规范**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 架构与语言边界裁决

| 裁决项 | 结论 | 依据 |
|---|---|---|
| **C++ / Rust 裁决** | **`0` 新增 C++、`0` 新增 Rust**（纯 Python/NumPy） | 离线三态体素扫掠审计与轨迹细分均不进 500 Hz 实时控制环，不满足 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L58-L90) §3/§3b 准入；复用既有 `hppfcl`（[arm_planner.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py)）与 `right_tray` 区域配置（[place_zones.json](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/place_zones.json#L1-L26)）。 |
| **L0~L5 分层与登记** | **`0` 新增 `utils/` 模块**；仅扩展 L3 既有模块 + 1 个 L5 分析脚本 + 1 个单测 | 允许改动文件白名单严格锁定为 6 个文件：① `utils/arm_planner.py`（L3）；② `utils/place_plan.py`（L3）；③ `scripts/analysis/place_path_shadow_audit.py`（L5，同步登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L40) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37) `ANALYSIS` 集合，`17→18`）；④ `scripts/README.md`；⑤ `tests/test_scripts_layout.py`；⑥ `tests/test_place_path_shadow_audit.py`。严禁新增 `FROZEN_EXCEPTIONS`。 |

### 0.2 严禁触碰清单、覆盖契约与默认回退边界

- **严禁触碰（除上述 6 个白名单文件外全部锁定）**：`config/default.yaml`、`scripts/main.py`、`utils/{grasp_flow,place_flow,side_session,scene_3d,scene_3d_ui}.py`、`ReBot_Arm_RS.urdf`、`cpp_core/**`、`rust_core/**`、`drivers/**` 及所有上游锁定文件。
- **覆盖契约与盲区诚实原则（P0-2 红线）**：在 `link6` 坐标系下，拟议相机支架联合盒覆盖范围包含腕部相机光心 `[104.4, -9.4, 75.6] mm` 且部分盒体延伸至镜头后方，因此**单台腕部相机在起始姿态下对自身支架起点天然存在几何盲区**。审计器**严禁**靠排除连杆或静默豁免起点盲区把未观测走廊标成 `PASS`；必须将结果拆为独立双通道 `rigid_verdict` 与 `corridor_verdict`，环境通道缺覆盖时一律诚实报告 `UNKNOWN`。若真实净空组要求 `corridor_verdict == "PASS"`，必须提供独立固定外视角深度帧（或后续独立评审并通过实测验证的静态起始空间净空模型，本单默认关闭不自带）。
- **零运动与 Fail-Closed**：本单纯离线只读，不发任何 CAN/电机指令；全零深度、模型缺失、未提供细分或误传桌面拉平 `T_corr` 时，一律报 `UNKNOWN`/`UNCHECKED` 或显式 `ValueError`/`exit 2`，绝不 fail-open 报 `PASS` 或 `1.0 m` 净空。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码定位与实测依据 | 对应任务 |
|---|---|---|---|
| `P1` | **展示层 ESDF 不能作为规划净空，且显示录包存的是拉平位姿与高通过滤结果** | [scene_3d.py:1965-1986](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L1965-L1986) 中 `obs_3d = occ \| unk` 漏掉 `grid == 0`，全零深度返回 **`1.0 m`** 假净空；[scene_3d.py:3902-3917](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L3902-L3917) 中 `161705` 等录包保存的是拉平位姿 `T_corr` 而非原始 `T_cam2base`，且展示前景会滤除 `< eff_min_h` 矮物（漏掉矮托盘边） | `T2, T3` |
| `P2` | **`_attach_bracket` 含 4 处 Bug（实测盒子缩半 1/8 体积），且 STEP 与整套相机包络需分清边界** | [default.yaml:689-699](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L689-L699) `camera_bracket: null`；[arm_planner.py:304-341](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L304-L341) 存在 4 处 Bug：① **L320 `hppfcl.Box(*(size / 2.0))` 误传半边长**（本机 Python 实测 `hppfcl.Box(0.1,0.2,0.3).halfSide == [0.05,0.1,0.15]`，且对照 [collision.py:32-49](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/collision.py#L32-L49) 传全边长），导致每边缩半；② `getJointId("link6")` 返回越界 `9`（关节名为 `"joint6"`）；③ 未重建 `cm.gdata`；④ 漏排支架在 `link6` 同关节 `ja == jb`。另外 [D405_305_Mount.step](file:///home/knox/下载/D405_305_Mount.step) 仅含支架单实体（`114.4×48.0×62.9 mm`），不含 Gemini 305 机身与 USB 插头装配 | `T1` |
| `P3` | **`check_collision_traj(step_deg=2.0)` 只抽稀不补点，会漏判采样点之间的碰撞** | [arm_planner.py:383-410](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L383-L410) 在 L399-403 仅当关节增量 `>= step` 时抽样，**不对稀疏轨迹插值补点**（实测“首尾两点无碰、中间碰撞支架”返回 `True` 通过）；且开关关闭或模型缺失时 fail-open 返回 `True`；[place_plan.py:1293-1300](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L1293-L1300) 只检落点区 | `T1, T2, T4` |
| `P4` | **腕部自盲与手持物窄豁免缺失** | 腕部单帧看不见自身支架起点，按全路径查体素必然出现起点 `UNKNOWN_UNSEEN`；手持物若按传统全排同关节（`joint6` 下还挂有 `gripper_end_0`、`link6_0`、`camera_bracket`），将漏检手持物撞向掌壳或支架 | `T1, T2` |
| `P5` | **既有录包无 `place_transfer_pre` 实录路径，且基线缺 `Log/ik` 导致旧碰撞脚本崩溃** | [place_flow.py:516-528](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_flow.py#L516-L528) 定义 `place_transfer_pre`，但既有本地带标记录包均未到达该段；[ik_collision_offline_check.py:120-128,159-171](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/ik_collision_offline_check.py#L120-L128) 在 `9` 项合成通过后因缺 `Log/ik` 在空数组处崩溃 | `T3, §3.1, §3.2` |

---

## 二、分项实施规范（`T1..T4`）

### `T1`（`~70` 行）：修复 `_attach_bracket` 全部 4 处 Bug、分清 STEP/暂估包络、轨迹插值与窄豁免手持物挂载

- **目标文件**：[utils/arm_planner.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L304-L410)
- **改动**：
  1. **明确 provenance 分离导出两个常量**：
     - `STEP_BRACKET_ONLY_LINK6 = {"size_m": (0.1144, 0.0480, 0.0629), "xyz_m": (0.0816, 0.0, 0.0364), "rpy": (0.0, 0.0, 0.0)}`（直接取自 [D405_305_Mount.step](file:///home/knox/下载/D405_305_Mount.step) 支架单实体 AABB：`X∈[24.3,138.8], Y∈[-24,24], Z∈[5,67.9] mm`）；
     - `PROVISIONAL_CAM_BRACKET_BOX_LINK6 = {"size_m": (0.118, 0.100, 0.096), "xyz_m": (0.082, 0.0, 0.052), "rpy": (0.0, 0.0, 0.0)}`（**显式标为暂估联合盒**，在 `STEP` 支架基础上叠加相机+USB 插头估计包络，进入生产前须按真实装配量测确认）。
  2. **修复 `_attach_bracket` 全部 4 处 Bug**（L304-341）：
     - ① `hppfcl.Box(*size)` 传入**全边长**（禁止 `size / 2.0`，与 [collision.py:35,48](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/collision.py#L35-L48) 保持一致）；
     - ② `jid = robot.model.frames[robot.fid["link6"]].parentJoint`（定位 `"joint6"`，禁止 `getJointId("link6")`）；
     - ③ 挂载并增补碰撞对后重建 `cm.gdata = pin.GeometryData(cm.geom)`；
     - ④ 支架作为固联在 `link6` 上的刚体，豁免 `ja == jb` 与 `abs(ja - jb) <= 1`。
  3. **新增 `attach_held_object_box(cm, robot, size_m, T_obj_in_gripper=None, *, tcp_offset_m=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0), exempt_geom_names=("gripper_left_0", "gripper_right_0")) -> int`**：
     - 以 `robot.fid["gripper_end"]` 相对 `parentJoint`（`"joint6"`）的固定 `placement` 叠加实测夹持变换 `T_obj_in_gripper`（4×4 或 `tcp_offset_m + rpy`）创建 `hppfcl.Box(*size_m)`（全边长）；
     - **窄豁免红线**：仅豁免 `exempt_geom_names` 指定的明确夹持接触面（默认仅左右夹指 `gripper_left_0`、`gripper_right_0`），**禁止 blanket 豁免同关节 `ja == jb` 或相邻关节 `abs(ja - jb) <= 1`**，保证手持物偏高或错位撞击 `gripper_end_0` 掌壳、`camera_bracket` 或 `link5` 时必被检出；最后重建 `cm.gdata`。
  4. **轨迹插值补点与 fail-closed 扩展**：
     - 新增 `densify_joint_traj(q_traj, *, step_deg=2.0, max_eef_step_m=None, robot=None, max_subdiv=64) -> np.ndarray`：对每段相邻点 `(q_i, q_{i+1})` 按最大关节步长 `<= step_deg` 线性细分；若传入 `robot` 与 `max_eef_step_m`（及可选受查盒极限半对角线估计），进一步加密至末段位移亦满足步长预算；
     - 扩展 `check_collision_traj(..., fail_on_unchecked: bool = False, interpolate: bool = False)`：默认皆为 `False` 严格兼容既有调用；当 `interpolate=True` 时先经 `densify_joint_traj` 补点，当 `fail_on_unchecked=True` 时未启用碰撞模型或缺件显式返回 `(False, info)`。

### `T2`（`~165` 行）：规划用三态体素图、全相交体素扫掠与双通道走廊审计

- **目标文件**：[utils/place_plan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py)（不修改既有 `blocked_strict`、`soft_pad` 与 `_evaluate_surface_yaw` 行为）
- **改动**：
  1. **新增 `PlanningTriStateGrid` 与 `build_planning_tristate_grid(depth_mm, K, T_cam2base_raw, *, workspace_x_m=(0.10, 0.78), workspace_y_m=(-0.50, 0.40), workspace_z_m=(-0.02, 0.38), voxel_size_m=0.008, inflation_m=0.0, min_depth_m=0.14, max_depth_m=0.95, self_mask=None)`**：
     - **严禁使用桌面拉平 `T_corr` 与前景高通过滤 `eff_min_h`**：直接使用未拉平 `T_cam2base_raw` 与未剔除矮物的有效深度建图（捕获低矮托盘边）；
     - 四种体素状态：`0=UNKNOWN_UNSEEN`（视锥外、网格外或深度空洞）、`1=FREE`、`2=OCC`（按 `inflation_m` 做 3D 膨胀并保留未膨胀 `occ_raw` 以便定量诊断）、`3=UNKNOWN_SHADOW`（沿着色光线在命中面之后形成的背面遮挡区）；
     - 全零或无有效深度时整网为 `0=UNKNOWN_UNSEEN`，不返回任何假距离。
  2. **新增 `CorridorAuditReport` 与 `audit_trajectory_corridor(q_traj, planner, grid, *, held_box_m=None, T_obj_in_gripper=None, bracket_cfg=None, step_deg=2.0, max_swept_disp_m=None, table_z_m=0.0)`**：
     - **细分上界与扫掠步长（解决 P0-1）**：默认取 `max_swept_disp_m = 0.5 * grid.voxel_size_m`（如 `8 mm` 体素对应 `<= 4 mm` 步长），对 `q_traj` 先按 `step_deg` 及受查连杆/末端（`held_object`、`gripper_end`、`camera_bracket`、`link5`）最远顶点线性位移上界加密插值，消除采样间隙漏判；
     - **OBB 全相交体素查询（禁止仅查角点）**：在每个加密姿态下，获取每个受查盒体的世界中心与旋转矩阵 `(R, t, size_m)`，计算其世界轴对齐包围盒覆盖的全部网格索引 `(ix0..ix1, iy0..iy1, iz0..iz1)`，将候选体素中心转回盒局部系判定 `|p_local| <= size_m / 2 + 0.5 * grid.voxel_size_m`；超出 `grid` 边界的相交体素计入 `unk_unseen_hits / out_of_bounds_hits`；
     - **双通道分离报告（解决 P0-2）**：
       - `rigid_verdict`（`"PASS" | "BLOCKED" | "UNCHECKED"`）：整臂（含 `bracket_cfg`，默认 `PROVISIONAL_CAM_BRACKET_BOX_LINK6`，加 `held_box_m` 窄豁免）在加密轨迹上的全自碰 + 桌面硬平面 `table_z_m` 碰撞结果；
       - `corridor_verdict`（`"PASS" | "BLOCKED" | "UNKNOWN"`）：上述扫掠 OBB 全相交体素在 `grid` 中的观测状态结果，同时输出分解指标 `occ_hits`、`unk_shadow_hits`、`unk_unseen_hits`、`out_of_bounds_hits`、`free_hits`、`origin_blind_hits`（起点帧盲区命中计数，仅诊断不静默豁免）与 `per_part_stats`；
       - `overall_verdict`：任一通道 `"BLOCKED"` → `"BLOCKED"`；否则任一通道 `"UNKNOWN"` / `"UNCHECKED"` → `"UNKNOWN"`；仅 `rigid_verdict == "PASS"` 且 `corridor_verdict == "PASS"` 时输出 `"PASS"`。单腕部相机自盲场景必然诚实输出 `corridor_verdict == "UNKNOWN"`。

### `T3`（`~120` 行）：L5 离线影子审计工具与 SDK 滤波边缘诊断

- **目标文件**：新增 L5 `reference/reBot-DevArm-Grasp/scripts/analysis/place_path_shadow_audit.py`，同步登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L40) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37)（`ANALYSIS` 集合，`17→18`）
- **三种离线子命令**：
  1. `--selftest`：纯合成对抗对照（独立固定视角全覆盖净空 `PASS`；**首尾两点无碰、中点撞支架/障碍 `BLOCKED`**；障碍撞手持物 `BLOCKED`；单腕部起点自盲帧 `corridor_verdict="UNKNOWN"`；全零深度 / 背面阴影 `UNKNOWN`）；
  2. `--snapshot <dir> [--pose-mode raw|leveled-diag] [--traj <npz|json>] [--held-size-mm ...] [--inflation-mm 0,5,10]`：强制校验 `pose_source` 与 `traj_source`；若快照仅含 `scene_3d` 拉平的 `T_corr` 而不含未拉平 `T_cam2base_raw`，默认拒绝签名退出（非 0），仅在显式传入 `--pose-mode leveled-diag` 时以 `DIAGNOSTIC_ONLY` 标记输出地图诊断统计，且**严禁将离线生成轨迹标为实录 `place_transfer_pre` 轨迹**；
  3. `--sdk-edge-diff <raw_depth.png> <filtered_depth.png> [--roi x0,y0,x1,y1]`：固定相机与物体下对比开/关 SDK 三联滤波前后深度跳变沿位移（mm / px），量化滤波是否推偏托盘边缘。

### `T4`（`~140` 行）：离线单测套件

- **目标文件**：新增 `tests/test_place_path_shadow_audit.py`
- **必含 8 组纯离线单测**：
  1. **`_attach_bracket` 4 处 Bug 逐一回归**：断言碰撞几何 `halfSide == size_m / 2`（而非 `size_m / 4`）、`parentJoint` 指向 `"joint6"`、`gdata` 已重建同步、真实工作空间多姿态 `0` 自碰误报，且贴近大臂/桌面必报碰撞；
  2. **手持物窄豁免测试**：正常夹持不误碰 `gripper_left_0`/`gripper_right_0`，将手持盒加高或后移触及 `gripper_end_0` 掌壳或 `camera_bracket` 时必报碰撞；
  3. **P0-1 核心回归（稀疏轨迹漏判封堵）**：构造“首尾两点完全无碰、中点发生支架/障碍碰撞”的 2 点稀疏轨迹，验证 `check_collision_traj(..., interpolate=True)` 与 `audit_trajectory_corridor` 均必报 `BLOCKED`；
  4. **OBB 全相交体素测试**：将单个 `OCC` 体素放入受查大盒体内部或面中心（8 个角点全部位于 `FREE`），验证 `audit_trajectory_corridor` 仍必检出 `BLOCKED`；
  5. **P0-2 核心回归（盲区诚实判定）**：同一安全走廊下，独立固定外视角全覆盖快照输出 `rigid_verdict="PASS", corridor_verdict="PASS"`；换成腕部视角自盲帧（相机光心在支架盒内），输出 `rigid_verdict="PASS", corridor_verdict="UNKNOWN"`（绝不伪造 `PASS`）；
  6. **全零深度与物体背面阴影**：全零深度全网为 `0=UNKNOWN_UNSEEN`，走廊审计必报 `UNKNOWN`；路径穿过物体背面阴影区必报 `UNKNOWN`（统计 `unk_shadow_hits > 0`）；
  7. **`10 mm` 矮托盘边与 `inflation_m` 膨胀**：低于展示层 `13 mm` 阈值的矮托盘边仍落入 `OCC`，膨胀半径增大按预期生效并检出 `BLOCKED`；
  8. **CLI 与向后兼容契约**：`--selftest` 退出码 `0`、`--snapshot` 遇到拉平 `T_corr` 无 `--pose-mode leveled-diag` 时 fail-closed 拒签、`--sdk-edge-diff` 退出码与输出校验，及既有 `blocked_strict`、`check_collision_traj` 默认参数（`fail_on_unchecked=False, interpolate=False`）行为不变。

---

## 三、验收门禁与分阶段验证

### 3.1 离线自动化门禁（纯离线零真机，遇错即停）

> [!IMPORTANT]
> 本基线已知现状：① 缺 `Log/ik`，导致既有 [ik_collision_offline_check.py:120-128,159-171](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/checks/ik_collision_offline_check.py#L120-L128) 在 `9` 项合成检查通过后于历史回放空数组处崩溃（**不得记为整项通过**，本单碰撞修复回归由 `tests/test_place_path_shadow_audit.py` 独立覆盖）；② 工作区存在并行任务未提交改动，因此受保护路径禁改断言须对比**本单执行前后快照差异**，而非裸跑 `git diff --stat`。

```bash
set -euo pipefail
cd /mnt/rebot/rebotRS
GIT="/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS"
PY="/home/knox/miniforge3/envs/rebot/bin/python"

capture_scope() {
  {
    $GIT diff --name-status
    $GIT diff --cached --name-status
    $GIT ls-files --others --exclude-standard | sed 's/^/??\t/'
  } | grep -vE '^(..|\?\?)\t(reference/reBot-DevArm-Grasp/utils/arm_planner\.py|reference/reBot-DevArm-Grasp/utils/place_plan\.py|reference/reBot-DevArm-Grasp/scripts/analysis/place_path_shadow_audit\.py|reference/reBot-DevArm-Grasp/scripts/README\.md|tests/test_scripts_layout\.py|tests/test_place_path_shadow_audit\.py)$' || true
}

BEFORE_SCOPE=$(mktemp)
AFTER_SCOPE=$(mktemp)
trap 'rm -f "$BEFORE_SCOPE" "$AFTER_SCOPE"' EXIT
capture_scope > "$BEFORE_SCOPE"

# 1. 语法编译校验
"$PY" -m py_compile \
  reference/reBot-DevArm-Grasp/utils/arm_planner.py \
  reference/reBot-DevArm-Grasp/utils/place_plan.py \
  reference/reBot-DevArm-Grasp/scripts/analysis/place_path_shadow_audit.py \
  tests/test_place_path_shadow_audit.py

# 2. L0~L5 架构分层与脚本布局门禁 + 上游锁定校验
"$PY" -m unittest tests/test_layering.py tests/test_scripts_layout.py
"$PY" scripts/verify_sources.py

# 3. 合成对照自检与定向/全量单测
(cd reference/reBot-DevArm-Grasp && "$PY" scripts/analysis/place_path_shadow_audit.py --selftest)
"$PY" -m pytest tests/test_place_path_shadow_audit.py tests/test_pick_and_place.py tests/test_gripper_safety.py -v
"$PY" -m pytest tests/ -q

# 4. 受保护路径零新增变更断言（含暂存/未暂存/未跟踪）
capture_scope > "$AFTER_SCOPE"
cmp -s "$BEFORE_SCOPE" "$AFTER_SCOPE"
```

### 3.2 分阶段验证（Stage A → B → C）

| 阶段 | 执行方式与现场条件 | 验收判据 |
|---|---|---|
| **Stage A（本单：离线合成与诊断原型）** | 执行 §3.1 全部离线门禁（合成对抗全绿）+ 若读取已有未拉平旧帧仅作 `--pose-mode leveled-diag` 地图诊断 | 稀疏轨迹漏判 `= 0`、OBB 全相交体素无漏判、全零/自盲/阴影必报 `UNKNOWN`；**不把离线合成或 `161705` 拉平录包签为“真实 `right_tray` 路径通过”** |
| **Stage B（独立实测采包：零运动、有机械支撑）** | 另行采集专用的真实验证包（记录独立量具实测的夹具/相机+插头装配/物体尺寸、机械臂基座系真值、**未拉平 `T_cam2base_raw`**、配套真实 `place_transfer_pre` 轨迹，及开/关 SDK 三联滤波帧）；如需真实净空组跑出 `corridor_verdict == PASS`，加采独立固定外视角深度帧（或经评审的静态起始净空模型）；**在机械支撑、零运动条件下用独立量具测量走廊附近多个参考点位误差 `e_map_mm`**（严禁驱臂触碰托盘角点） | `--sdk-edge-diff` 给出明确滤波边缘推移量；独立外视角/真实包三组对照与物理事实一致（`PASS / BLOCKED / UNKNOWN`）；定量确认地图静差与所需 `inflation_m`；复核并转正 `PROVISIONAL_CAM_BRACKET_BOX_LINK6` |
| **Stage C（后续独立评审任务）** | Stage B 定量数据过关后另开任务评审，再决定是否接入 `place_flow` 否决信号与更新 `config/default.yaml` | 本单**不执行** Stage C，**不修改 `place_flow` / `default.yaml`**，不上电 |

### 3.3 交付复用清单要求（执行交付时必填）

| 复用资产 / 改动文件 | 复用函数或常量 | 原有行号 | 本单改动说明 |
|---|---|---|---|
| `utils/arm_planner.py` | `_attach_bracket`、`check_collision_traj`、`CollisionModel` | `L304-410` | |
| `utils/rs_kinematics/collision.py` | `hppfcl.Box(*size_xyz)` 全边长对照基准（只读参考） | `L32-49` | |
| `utils/place_plan.py` | `build_planning_tristate_grid`、`audit_trajectory_corridor` | `L1-65, L1293-1300` | |
| `config/place_zones.json` + STEP | `right_tray` 参数 + `/home/knox/下载/D405_305_Mount.step` | `L1-26` | |
| `scripts/README.md` + `tests/test_scripts_layout.py` | `ANALYSIS` 索引登记 | `L40` / `L30-37` | |
