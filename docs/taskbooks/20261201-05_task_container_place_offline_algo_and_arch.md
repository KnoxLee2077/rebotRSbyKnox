# 任务书 `20261201-05`（Rev.1）：圆筒容器（笔筒）木块投放——Phase 1 纯离线算法核、单帧干扰压测与全流程架构

> 状态：`🟢 Phase 1 已验收通过（5c88ba4..070d684，已填入商家标称尺寸；待补登记与 Phase 2 接线）`
> 前序与相关基线：
> - [20261201-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261201-01_task_place_phase0_1_2a_scan_cache.md)（批次一已落地 `f4408ff` + `1ee5e1a`，复用 [place_scan.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_scan.py#L241) `fuse_depth_frames`）
> - [20261201-03](file:///mnt/rebot/rebotRS/docs/taskbooks/20261201-03_handover_20261201_joints_handeye_calib.md)（现行硬件零点与手眼校准基线）
> - 并发隔离：[20261130-03](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md)（工作区未提交的 Python 清理/重构，严禁触碰或代交其在途文件）
> **不在本单**：Phase 2 真机接线（`place_flow.py` / `vlm_flow.py` / `place_plan.py` / `place_surface.py` / `default.yaml` / `main.py`）；长笔竖插转姿；可控半开爪（依赖未标定的 `jaw_margin_m`）；满溢硬拒投否决器。

**目标**：在不修改现行平盘投放、不触碰 [20261130-03](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md) 在途文件的前提下，先完成圆筒容器（铁丝网笔筒）木块投放 **方案 B** 的全部 L3 纯离线几何/状态机算法核、单帧加干扰离线压测工具与合成离线单测，冻结 Phase 2 接入与 `place_zones.json` 兼容契约；明日补齐笔筒卡尺实物尺寸及 2~3 张真实「持木块悬停杯口」图像验真后，再立 Phase 2 接线与真机灰度专单。

---

## 0. 前置信息、架构与语言边界裁决及硬红线

### 0.1 仓库与工具环境

| 项 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 基线 commit | `1ee5e1a`（`feat/cpp-rt-core`）+ 工作区 [20261130-03](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md) 在途重构（未提交） |
| 强制 Python | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁裸 `python3`，无 `numpy`） |
| 强制 Git | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 协作规范链接 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1/§3/§4/§5/§6、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3/§3b/§4/§5、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |

### 0.2 C++ vs Rust vs Python 语言边界裁决

| 计算 | 依据与裁决 |
|---|---|
| 杯口环带 3-DOF 圆拟合（Stage 0）与锁半径 2-DOF Huber-IRLS 残弧拟合（Stage 4） | 静止抓拍 / 悬停单帧点云（`~1.5 万` 点 ROI），纯 NumPy / `lstsq` + `2×2` IRLS 耗时 `< 10 ms`，不在 500 Hz 实时环内 |
| 手内木块 3D 提取（扣 `jaw_gap_m` 手指盒）、同相机系纠偏状态机、双约束投放位姿构建 | 轻量几何与 L3 状态机裁决；新接口远未满 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3「接口稳定两周」与 §3b 准入条款 |
| 运动规划 / IK（Phase 2 接线时） | 零改动复用现有 C++ `IkPlannerCore`（`solve_ik_checked`、`planPhaseSyncPtp`、`planBlendedLiftReturn`） |

**结论**：**`0` 行新增/改动 C++、`0` 行新增/改动 Rust**，全部算法写为 Python L3（[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3）。

### 0.3 L0~L5 架构分层与并发隔离（针对 `20261130-03`）

| 文件 | 层 | 依赖与登记规则 |
|---|---|---|
| `utils/container_place.py`（**新**） | L3 | 仅依赖标准库、`numpy`、`utils.base_frame_grasp`（L3，只读复用 `fingertip_floor_drop_m`、`palm_housing_floor_drop_m`、`PALM_HOUSING_*`，在 HEAD 中已存在）；**严禁 import `place_flow` / `place_plan` / `place_surface` / `grasp_flow` / `vlm_flow`**，严禁新增 `tests/test_layering.py::FROZEN_EXCEPTIONS` |
| `scripts/analysis/container_rim_offline_check.py`（**新**） | L5 | 离线回放 `Log/scan_360/20261201-163730_pen_holder/`（含原生 `1280×720` 与等比降采样 `848×480` 原始单帧压测 + `--ik-sweep` URDF IK 存证），输出 `audit-dumps/20261201-05_container_rim_offline_audit.md`（AGENTS §6）；带 `--selftest` |
| `tests/test_container_place.py`（**新**） | L5 | 纯离线合成点云与单帧深度单测，零真机/零外部扫描文件强依赖 |

**工作区并发隔离规则**：当前工作区中，`tests/test_layering.py`、`docs/ARCHITECTURE.md`、`utils/place_plan.py` 存在 [20261130-03](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md) 的未提交改动；**`utils/place_surface.py` 为整个未跟踪新文件（`??`，尚未入库）**；`tests/test_scripts_layout.py` / `scripts/README.md` 存在 `scan_object_360.py` 的未提交改动：
- 若执行本单时上述登记文件已干净提交，则同步登记 `LAYER_MODULES[3]`（`container_place`）、`ARCHITECTURE.md`（§1 L3 行）、`tests/test_scripts_layout.py::ANALYSIS`（`17 → 18`）与 `scripts/README.md`；
- 若仍处于他人未提交脏态，**严禁替他人提交或混改脏文件**，先仅以显式路径提交 `container_place.py`、`container_rim_offline_check.py`、`test_container_place.py`，并在交付说明中注明待补登记项（同 `20261201-01` 批次一隔离规范）。

### 0.4 严禁触碰清单与物理安全硬红线（AGENTS §5.4）

- **本单不新增任何改动（以开工前 `sha256` 快照为基准）**：`cpp_core/`、`rust_core/`、`utils/{place_flow,place_plan,place_surface,place_scan,grasp_flow,base_frame_grasp,vlm_flow,live_ui}.py`（说明：`base_frame_grasp.py`、`place_plan.py`、`cpp_core/`、`rust_core/`、`config/default.yaml` 在当前脏工作区已有他人在途改动，`place_surface.py` 为 `??`，故本单以开工前逐文件 `sha256` 快照作零变更基线）、`config/default.yaml`、`config/place_zones.json`、`config/calibration/**`、`tests/test_gripper_safety.py`、`tests/test_pick_and_place.py`、上游锁定快照。
- **深度裁剪严格隔离**：容器链路使用独立近距深度窗口 `in_hand_depth_range_m = (0.08, 0.24)` 与 `rim_depth_range_m = (0.14, 0.45)`，**严禁复用**平盘闭环的 `closed_loop.min_depth_m: 0.22`（[default.yaml#L938](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L938)）与 `self_occlusion_depth_m: 0.32`（[default.yaml#L940](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L940)）。
- **松爪高度双约束与硬体边界保护**：
  - 夹爪全开 `5.408 rad` 时两指内距 `0.086~0.090 m`（`finger_half_span_m = 0.043` [default.yaml#L304](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L304)）叠加 `finger_half_thickness_m = 0.008 m`（[default.yaml#L709](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L709)）后外廓约 `~106 mm`，大于笔筒内径（`~81 mm`），且 `jaw_margin_m: null`（[default.yaml#L689](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L689)）尚未标定——**物理上绝不允许指尖伸入笔筒内开爪**。
  - 倾角定义：`tilt` 为 **`tool_x` 与基座 `-Z`（`[0, 0, -1]`）的夹角**，绕 **`tool_y`（即水平旋转、两指始终保持水平张开、无 roll 倾侧）** 旋转。`build_container_drop_poses` 必须调用 [base_frame_grasp.py#L1387-L1418](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1387-L1418) 的 `fingertip_floor_drop_m` 与 `palm_housing_floor_drop_m` 计算夹爪侧下界（近竖直 `15°~25°` 时 `palm_housing_floor_drop_m ≈ 0`，下界主要由指尖决定），同时用**计划姿态 `R` 直接把所有手内物体点变换至基座系计算精确最低点**：
    `z_tcp_release = max(z_from_block_bottom_R, z_rim + max(tip_drop, palm_drop) + min_tip_clear_m)`
    （**严禁使用 `protrusion * cos(tilt)`**，否则在宽木块叠加倾斜角时低估 `half_width * sin(tilt)` 导致木块下角挂在杯口沿上！）。
  - `camera_bracket: null`（[default.yaml#L720](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L720)）尚未开启碰撞包络，显式约束准纵向倾角在 `place_tilt_range_deg = (15.0, 25.0)` 与杯口上方净空，保护支架与手爪外壳。
- **拟合/纠偏失败绝不松爪（硬规则，非开关）**：杯口内点不足、可见弧度 `< 90°`、残差 MAD `> 5 mm`、手内未检出物体、横向偏差 `> 30 mm`、大偏 `> 10 mm` 经一次纠偏复核后仍 `> 10 mm`，或达到 `max_refine_iters` 仍不收敛 → 强制输出 `abort_no_release`（绝不做成可关选项）；Phase 2 接线遇到该返回必须携物退回 `ready` 或原地刚性保持。

---

## 一、现状痛点、实测依据与全流程架构（方案 B：木块进笔筒）

### 1.1 现状痛点与核验数据

| 编号 | 痛点 / 物理约束 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | **平盘闭环算子与深剪带完全不兼容圆筒容器** | 平盘 `max_plane_tilt_deg = 12.0`、`z_rel_max_m = 0.060`（[place_surface.py#L141,#L160](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L141)），且 [default.yaml#L938-L940](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L938-L940) 的 `min_depth_m: 0.22` 与 `self_occlusion_depth_m: 0.32` 会直接切掉手内物体（`0.11~0.21 m`）与近口杯口（`0.16~0.23 m`） | `T1` |
| **P2** | **手爪尺寸与 `jaw_margin_m: null` 决定只能口上松爪** | [default.yaml#L304,#L708,#L709](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L304) + [base_frame_grasp.py#L1382-L1418](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1382-L1418)：指长 `42 mm`、半跨距 `43 mm`、指半厚 `8 mm`，全开外宽 `~106 mm` 远大于筒内径 `~81 mm` | `T1` |
| **P3** | **真实 URDF 下 `tilt=0°` 无解、远端 `15°` 无解（离线初算，由 `T2 --ik-sweep` 正式存证）** | 离线初算（`ReBot_Arm_RS.urdf` + `IkPlannerCore`，10° 裕度）：`z_tcp=130~260 mm` 区域 `tilt=0°` 全桌无解；`r=499 mm` 时 `tilt≤15°` 无解；`r=300~400 mm` 时 `tilt=15°~25°` 贯通 `z_tcp=130~190 mm`。由 `T2` 脚本 `--ik-sweep` 正式落盘写入 `audit-dumps/` 存证 | `T2`、`Stage B` |
| **P4** | **Gemini 305 天生覆盖「手内体检 + 近口同帧纠偏」** | 实查 `hand_eye.npz`（`t=[-102.3, +4.6, +106.0] mm`，光轴与 `tool_x` 夹角 `31.2°`）：`dz=20~100 mm` 悬停时相机距杯口 `160~228 mm` 且 `36/36` 杯口点入镜；`view_00_ready` 原始深度在手指区 `100.0%` 有效（`94~135 mm`），指间背景 `≥ 396 mm` | `T1`、`T2` |
| **P5** | **单帧近距压测证明锁半径抗遮挡；需补充运行时 `848×480` 口径复测** | 对 [20261201-163730_pen_holder](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/scan_360/20261201-163730_pen_holder/session_meta.json) 的 `raw_stack.npz`（`(7,720,1280)` `depths_f32_mm`）施加 55% 后弧遮挡 + 1,500 合成干扰点 + 400 飞点：相对 16 视角融合参考的自洽误差（非卡尺真值）为 `view_01` `1.05/1.10/1.25 mm`、`view_09` `1.69/2.15/2.59 mm`（不锁半径 65% 遮挡炸至 `9.04 mm`）；但 `main.py` 默认运行 **`848×480@60`**，须在 `T2` 补跑 `848×480` 降采样单帧压测并固定随机种子；同时 `view_04/05/06/07` 侧网穿透导致腔内 `h_p90` 虚高至 `97~115 mm`，故满溢仅 WARN | `T1`、`T2` |

#### 商家标称尺寸 & 卡尺实测对照表（已写入 `audit-dumps/20261201-05_container_rim_offline_audit.md`）

> 明确边界：目前 `16` 视角融合值（`R = 42.337 mm`, `z_rim = 101.774 mm`, `H = 107.904 mm`）仅用于离线算法**自洽参考（self-consistency reference）**；笔筒中心半径定义为口沿铁丝中心线半径 `R_rim = (D_out + D_in) / 4`。

| 实测项 | 16 视角融合自洽参考 | 商家标称 / 实测真值 | 偏差分析与用途 |
|---|---|---|---|
| 口外径 `D_out`（mm） | `84.67`（`2×42.337`） | **`90.0`**（商家标称） | 拟合直径比标称外径小 `-5.33 mm`（口沿卷边壁厚约 `2~3 mm`），与锁口沿铁丝中心线相符；待实尺复测确认 |
| 口内径 `D_in`（mm） | —（推估 `~84~85`） | `未标明（推估 ~84~85，待实尺确认）` | 决定有效投放净空与 `R_rim = (D_out + D_in) / 4` |
| 笔筒高度 `H`（mm） | `107.904`（相对扫描 `table_z=-6.13`） | **`98.0`**（商家标称） | 表面偏高 **`+9.904 mm`**：因本次 `scan_object_360` 的 `table_z_m=-6.13 mm`，而手眼体检 `144250` 实测桌面 `d ≈ +4.3 mm`，`101.77 - 4.3 = 97.5 mm` 与 `98 mm` 高度吻合，暴露扫描 `table_z_m` 偏低 `~10 mm` |
| 笔筒重量（g） | — | **`70 g`**（商家标称） | 极轻结构，Phase 2 必须严守零碰壁与高空越壁红线 |
| 筒底外/内径 `D_bot`（mm） | `~75`（下段 `r_p50=37.5`） | `[待实测 mm]` | 校核锥度与木块落底防卡阻 |
| 待投木块长×宽×高（mm） | — | `[待实测 mm]` | 计算水平对角线 `√(L²+W²)` 与径向余量 |

### 1.2 方案 B 六阶段端到端流程（Phase 1 实现 L3 核心 + 离线验证；Phase 2 接线）

```text
[Stage 0 空爪单视角预扫（每局一次，缓存）]
  P键粗中心 (place_zones.json, kind="cylinder_container")
    ─▶ 空爪近俯视单视角 (8°~30°, ~32 cm) ─▶ 7~10帧中值 (复用 place_scan.fuse_depth_frames)
    ─▶ fit_cylinder_rim：3-DOF 求 (cx0, cy0, R_rim, z_rim) + 腔内高点占比 WARN ─▶ 回 ready

[Stage 1 & 2 抓取 + 手内 3D 体检]
  默认融合抓取木块 ─▶ 抬离桌面(背景 >350 mm)拍 1~3 帧 ─▶ inspect_in_hand_object(depth, K, T_cam2tcp, jaw_gap_m)
    · depth ∈ [0.08, 0.24] m；按实时 jaw_gap_m 扣除左右手指 3D 盒
    · 输出：木块是否在手、points_tcp_m 点云、相对 TCP 偏移 center_tcp_m、水平包络半径 horiz_radius_m

[Stage 3 准纵向高空越壁]
  build_container_drop_poses 按统一高度公式确定：
    z_tcp_release = max(z_from_block_bottom_R, z_rim + max(tip_drop, palm_drop) + min_tip_clear_m)
    z_hover = z_tcp_release + cfg.hover_above_rim_m   （全程唯一悬停高度公式）
  blended 飞至 T_hover：把「木块中心」对准 (cx0, cy0)，tilt ∈ [15°, 25°] 绕 tool_y 俯仰（笔筒摆 r ∈ [0.30, 0.40] m）

[Stage 4 近口同帧纠偏闭环（iter_idx = 已执行纠偏移动次数，max_refine_iters = 2）]
  停稳拍单帧 ─▶ inspect_in_hand_object + fit_rim_locked_radius(锁定 Stage 0 R_rim)
  compute_same_frame_alignment 算出基座水平偏差 step = ‖Δxy‖：
    ├── 任一拟合/检测失败 或 step > 30 mm             ──▶ abort_no_release（硬拒投）
    ├── step <= 3.0 mm                                ──▶ converged（进入 Stage 5）
    ├── 3.0 < step <= 10.0 mm & iter_idx < 2          ──▶ refine_once（纠偏后进 Stage 5）
    ├── 10.0 < step <= 30.0 mm & iter_idx == 0        ──▶ refine_and_reverify（小步纠偏后必再拍复核，iter_idx->1）
    └── 10.0 < step <= 30.0 mm & iter_idx >= 1        ──▶ abort_no_release（一次纠偏后仍大偏，硬拒投！）
    └── iter_idx >= 2（仍 > 3.0 mm）                   ──▶ abort_no_release（超上限不收敛，硬拒投！）

[Stage 5 & 6 双约束口上松爪 + 竖直撤出 + 满溢报警]
  准纵向低速下探 T_release ─▶ 停稳开爪落入 ─▶ 纯竖直上拔 T_exit(+50 mm) ─▶ blended 回 ready
  （cavity_fill_warn 仅记 WARN 日志与 JSON，第一版不做硬拒投）
```

---

## 二、分项实施规范（`T1~T4`）

### `T1`：新增 L3 `utils/container_place.py`（`~390 行`）

仅允许导入标准库、`numpy` 及 `utils.base_frame_grasp`（`fingertip_floor_drop_m`、`palm_housing_floor_drop_m`、`PALM_HOUSING_HALF_Z_M`、`PALM_HOUSING_BACK_X_M`）：

1. **配置与严格校验**：
   - `@dataclass(frozen=True) class ContainerPlaceConfig` 与 `parse_container_place_config(raw: Any) -> ContainerPlaceConfig`：
     - 未知键、`bool` 冒充数字、`NaN/Inf`、枚举外或越界一律 `ValueError("pick_and_place.container.<key> …")`（fail-closed）。
     - 核心默认字段：
       - `in_hand_depth_range_m: tuple[float, float] = (0.08, 0.24)`
       - `rim_depth_range_m: tuple[float, float] = (0.14, 0.45)`
       - `place_tilt_range_deg: tuple[float, float] = (15.0, 25.0)`
       - `hover_above_rim_m: float = 0.060`、`min_tip_clear_m: float = 0.015`、`block_bottom_above_rim_m: float = 0.005`、`exit_clear_m: float = 0.050`
       - `converge_tol_m: float = 0.003`、`reverify_threshold_m: float = 0.010`、`max_step_m: float = 0.030`、`max_refine_iters: int = 2`
       - `min_rim_inliers: int = 120`、`min_arc_span_deg: float = 90.0`、`max_residual_mad_m: float = 0.005`
       - `finger_box_x_range_m: tuple[float, float] = (-0.055, 0.012)`、`finger_pad_thickness_m: float = 0.018`、`finger_width_y_pad_m: float = 0.005`、`finger_z_half_m: float = 0.014`
       - `min_in_hand_pts: int = 40`、`min_radial_clearance_m: float = 0.004`、`block_low_percentile: float = 1.0`
       - `cavity_warn_high_frac: float = 0.25`、`cavity_warn_below_rim_m: float = 0.030`
2. **Stage 0 杯口 3-DOF 拟合**：
   - `@dataclass(frozen=True) class CylinderRimEstimate`：`ok`, `reason`, `center_xy_m`, `radius_m`, `z_rim_m`, `inlier_count`, `arc_span_deg`, `residual_mad_m`, `cavity_high_frac`, `cavity_fill_warn`。
   - `fit_cylinder_rim(points_base: np.ndarray, rough_xy_m: tuple[float, float], table_z_m: float, cfg: ContainerPlaceConfig, *, prior_radius_m: Optional[float] = None, prior_height_m: Optional[float] = None) -> CylinderRimEstimate`：
     - 先在 `rough_xy_m` 径向窗（默认 `prior_radius + 0.04 m` 或 `0.085 m`）和有效高度带截出杯口顶部 `22 mm` 环带点云（彻底隔离外围背景物与底层桌面）；
     - 3 次迭代径向修剪 Kåsa 圆拟合得到 `(cx, cy, R)` 与 `z_rim_m`；校验半径合法性、内点数 `>= min_rim_inliers`、可见角度跨度 `>= min_arc_span_deg`、径向 MAD `<= max_residual_mad_m`；
     - 在 `r < 0.60 * R` 统计 `z > z_rim_m - cavity_warn_below_rim_m` 占比填 `cavity_high_frac` 与 `cavity_fill_warn`（**仅作报警字段，不影响 `ok`**）。
3. **Stage 4 锁半径 2-DOF Huber-IRLS 残弧拟合**：
   - `fit_rim_locked_radius(points_base: np.ndarray, init_xy_m: tuple[float, float], fixed_radius_m: float, z_rim_hint_m: float, cfg: ContainerPlaceConfig) -> CylinderRimEstimate`：
     - 锁死 `fixed_radius_m`，围绕 `z_rim_hint_m ± 0.025 m` 与 `init_xy_m` ROI 截环带后做 Huber-IRLS 高斯-牛顿迭代求解 `(cx, cy)`；
     - 校验收敛后可见弧跨度 `>= min_arc_span_deg`、内点数 `>= min_rim_inliers`、径向 MAD `<= max_residual_mad_m`，任一不满足返回 `ok=False, reason=...`（触发硬拒投）。
4. **Stage 2 / Stage 4 手内木块 3D 提取（保留 `points_tcp_m`）**：
   - `@dataclass(frozen=True) class InHandObjectEstimate`：`present`, `reason`, `n_pts`, `points_tcp_m`（`(M, 3)` `float32` TCP 坐标系去指后物体点云）, `center_tcp_m`, `protrusion_below_tcp_m`, `horiz_radius_m`, `clearance_m`。
   - `inspect_in_hand_object(depth_mm: np.ndarray, K: np.ndarray, T_cam2tcp: np.ndarray, jaw_gap_m: float, cfg: ContainerPlaceConfig, *, R_inner_m: Optional[float] = None) -> InHandObjectEstimate`：
     - 仅保留 `cfg.in_hand_depth_range_m`（`0.08~0.24 m`）内有效像素投影至 TCP 系；
     - 按 `half_gap = max(0.0, 0.5 * float(jaw_gap_m))` 构造左右手指 3D 剔除盒：`x_tcp ∈ finger_box_x_range_m`，`|y_tcp| ∈ [max(0.0, half_gap - 0.002), half_gap + finger_pad_thickness_m]`，`|z_tcp| <= finger_z_half_m`，同时剔除掌壳后方 `x_tcp < -PALM_HOUSING_BACK_X_M`；
     - 剩余点数 `< min_in_hand_pts` 判 `present=False, reason="object_missing_or_slipped"`；保留去离群后的 `points_tcp_m`（若 `> 2048` 点均匀步长下采样到 `<= 2048` 点），统计 `center_tcp_m`、`protrusion_below_tcp_m = max(0.0, p95(x_tcp))`、`horiz_radius_m`；若提供 `R_inner_m` 且 `R_inner_m - horiz_radius_m < min_radial_clearance_m` 记 `reason="object_too_wide"`。
5. **Stage 4 同相机/基座系纠偏状态机（补全全部状态转移）**：
   - `iter_idx` 明确定义为**已执行的纠偏移动次数**（`0` 为首次悬停观测，`1` 为纠偏一次后的复核观测）；`cfg.max_refine_iters`（默认 `2`）为最多允许的纠偏移动轮数。
   - `@dataclass(frozen=True) class AlignmentStepDecision`：`action`（`"converged" | "refine_once" | "refine_and_reverify" | "abort_no_release"`）、`delta_xy_base_m`、`step_norm_m`、`next_iter_idx`、`reason`。
   - `compute_same_frame_alignment(obj_est: InHandObjectEstimate, rim_est: CylinderRimEstimate, T_cam2base: np.ndarray, cfg: ContainerPlaceConfig, *, iter_idx: int = 0) -> AlignmentStepDecision`：
     1. 任一无效前提（`iter_idx < 0`、`not obj_est.present`、`obj_est.reason == "object_too_wide"`、`not rim_est.ok`、`step > cfg.max_step_m`、`iter_idx >= cfg.max_refine_iters`）→ **`"abort_no_release"`**；
     2. `step <= cfg.converge_tol_m`（`3 mm`）→ **`"converged"`**；
     3. `cfg.converge_tol_m < step <= cfg.reverify_threshold_m`（`3~10 mm`）→ **`"refine_once"`**（`next_iter_idx = iter_idx + 1`）；
     4. `cfg.reverify_threshold_m < step <= cfg.max_step_m`（`10~30 mm`）：
        - `iter_idx == 0` → **`"refine_and_reverify"`**（`next_iter_idx = 1`）；
        - **`iter_idx >= 1` → `"abort_no_release"`**（`reason="reverify_large_offset_abort"`：经一次纠偏复核后仍 `> 10 mm`，判定模型/容器失配，严禁继续盲调或松爪！）。
6. **Stage 3 & 5 倾角与实时点云最低点双约束投放位姿生成**：
   - `@dataclass(frozen=True) class ContainerDropPlan`：`ok`, `reason`, `T_hover`, `T_release`, `T_exit`, `tilt_deg`, `tip_floor_drop_m`, `palm_floor_drop_m`, `block_drop_below_tcp_m`, `z_tcp_release_m`, `q_hover`, `q_release`, `q_exit`。
   - `build_container_drop_poses(rim_est: CylinderRimEstimate, obj_est: InHandObjectEstimate, table_z_m: float, cfg: ContainerPlaceConfig, *, target_tilt_deg: float = 20.0, ik_check: Any = None, q_seed: Optional[np.ndarray] = None) -> ContainerDropPlan`：
     - 校验 `target_tilt_deg ∈ cfg.place_tilt_range_deg`（`[15.0, 25.0]`），越界 fail-closed；
     - 构造绕 `tool_y` 旋转的准纵向姿态 `R`（`tilt = angle(tool_x, -Z_base)`，两指沿水平保持无滚转，支持多 yaw 搜索若传入 `ik_check`），并用 `R @ obj_est.center_tcp_m` 的基座 XY 偏移把**木块中心**对齐 `rim_est.center_xy_m`；
     - **木块精确最低点投影（P0 安全修正）**：
       - 用计划姿态 `R` 变换 `obj_est.points_tcp_m`：`z_rel_base = (obj_est.points_tcp_m @ R.T)[:, 2]`；
       - 取 `block_drop_below_tcp_m = max(0.0, -float(np.percentile(z_rel_base, cfg.block_low_percentile)))`（当 `points_tcp_m` 为空时直接 fail-closed）；
       - `z_from_block = rim_est.z_rim_m + block_drop_below_tcp_m + cfg.block_bottom_above_rim_m`；
     - **夹爪防入筒双约束**：
       - 调用 `tip_drop = fingertip_floor_drop_m(R, fingertip_beyond_tcp_m=0.005, finger_half_thickness_m=0.008)` 与 `palm_drop = palm_housing_floor_drop_m(R)`；
       - `z_from_gripper = rim_est.z_rim_m + max(tip_drop, palm_drop) + cfg.min_tip_clear_m`；
       - `z_tcp_release = max(z_from_block, z_from_gripper)`；
     - **统一悬停/退出位姿**：
       - `T_release` 位于 `z_tcp_release`；`T_hover` 固定在 **`z_tcp_release + cfg.hover_above_rim_m`**；`T_exit` 为纯竖直 **`z_tcp_release + cfg.exit_clear_m`**；若传入 `ik_check` 则逐段校验 `T_hover / T_release / T_exit`。

### `T2`：新增 L5 `scripts/analysis/container_rim_offline_check.py`（`~240 行`）

- 仅对 [20261201-163730_pen_holder](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/scan_360/20261201-163730_pen_holder/session_meta.json) 只读回放，不触硬件，默认固定随机种子 **`--seed 20261201`**（`np.random.default_rng(seed)`）确保压测 100% 可复现。
- 同时运行**两组分辨率对比**：
  1. 原生 `1280×720`；
  2. **运行时口径 `848×480`**：对深度图做最近邻降采样至 `848×480` 并等比缩放相机内参 `K`（`fx *= 848/1280`, `cx *= 848/1280`, `fy *= 480/720`, `cy *= 480/720`），与 `scripts/main.py` 默认运行分辨率保持一致，**§3.1 验收阈值以 `848×480` 原始单帧压测组为准**。
- 包含 **Stage 0 非侧视全视角单帧+中值评估**（明确按真实视角名 `view_00_ready`、`view_01~05 top`、`view_06~11 high` 输出）、**Stage 4 `view_01 / view_09` 原始单帧 + 45%/55%/65% 后弧遮挡 + 1,500 木块夹指点 + 400 飞点压测**（`locked-R` vs `free-3DOF`），以及 **`--ik-sweep` 存证模块**：调用真实 `cpp_core._rebot_cpp_core.IkPlannerCore` + `ReBot_Arm_RS.urdf`（10° 裕度，注：仓内既有 `reach_tilt_sweep.py` 扫桌面 `z=35 mm` 抓取，不覆盖 `z=130~260 mm` 容器上空），扫描 `r ∈ {0.30, 0.36, 0.40, 0.499} m`、`z_tcp ∈ {130, 160, 190, 220, 260} mm`、`tilt ∈ {0, 10, 15, 20, 25, 30}°` 并直接将结果表写入 `audit-dumps/20261201-05_container_rim_offline_audit.md`。
- 保留可选 CLI `--caliper-d-out-mm`、`--caliper-d-in-mm`、`--caliper-height-mm`、`--block-dims-mm` 用于明日实测回填，以及纯合成 `--selftest`（退出码 `0`）。

### `T3`：新增 L5 `tests/test_container_place.py`（`~310 行`）

纯离线单测（固定随机种子 `np.random.default_rng(20261201)`，全部合成点云与深度帧，不依赖真机与外部扫描目录）：
1. `TestContainerConfig`：默认校验；未知键、`bool` 冒充数字、`NaN/Inf`、`tilt` 越界、区间反序、`converge_tol_m >= reverify_threshold_m` 均 `ValueError`；AST 校验 `utils/container_place.py` 零越层导入。
2. `TestCylinderRimFit`：带背景与噪声的 3-DOF 拟合；固定种子单帧 + 55%/65% 后弧遮挡 + 合成木块夹指干扰点 + 飞点下 `fit_rim_locked_radius` 严格优于 `free-3DOF`；可见弧 `< 90°`、内点不足、MAD 超限硬返回 `ok=False`；`cavity_high_frac > 0.25` 仅置 `cavity_fill_warn=True` 且 `ok=True`。
3. `TestInHandAndAlignment`：不同 `jaw_gap_m` 手指 3D 盒精确剔除与 `points_tcp_m` 非空断言；空爪判 `present=False`；超宽判 `object_too_wide`；**`compute_same_frame_alignment` 全部转移分支覆盖**：`2 mm → converged`、`7 mm iter=0 → refine_once`、`7 mm iter=2 → abort_no_release`、`18 mm iter=0 → refine_and_reverify`、**`15 mm iter=1 → abort_no_release`**、`35 mm → abort_no_release`、`rim.ok=False → abort_no_release`。
4. `TestContainerDropPoses`：验证双约束 `max(z_from_block, z_from_gripper)` 切换，**新增「宽木块（60 mm 宽）+ `25°` 倾角」强制单测**——验证 `block_drop_below_tcp_m` 精确捕获横向半宽的 `half_width * sin(25°) ≈ 12.7 mm` 贡献，使最下角点高度严格高于 `z_rim + block_bottom_above_rim_m`；验证 `z_hover == z_tcp_release + cfg.hover_above_rim_m`；`tilt_deg` 越界 `[15, 25]` 报错；假 `ik_check` 失败时 `ok=False`；`container_rim_offline_check.py --selftest` 退出码 `0`。

### `T4`：Phase 2 接入与 Schema 兼容契约（本单仅冻结契约、零改业务源码）

- **前置硬条件（⚠️ 不可跳过）**：`utils/place_surface.py` 当前为工作区未跟踪新文件（`??`），Phase 2 专单（另立 `20261201-05B`）开工前，**`utils/place_surface.py`（定义 `DropZone` 于 `#L50`）必须已由前序单（[20261130-03](file:///mnt/rebot/rebotRS/docs/taskbooks/20261130-03_task_python_cleanup_rust_cpp_refactor.md) / [20261201-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261201-01_task_place_phase0_1_2a_scan_cache.md)）完成提交入库**，且已完成明日卡尺真值与持木块悬停实拍验证。
- **`place_zones.json` 兼容契约**：[place_plan.py#L287-L340](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L287-L340)、[place_surface.py#L50](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L50) 保持 `schema: "rebotrs-place-zones-1"`；zone 新增可选 `kind: "tray" | "cylinder_container"`（旧文件缺失默认 `"tray"`，未知值严格 `ValueError` fail-closed）。
- **`jaw_gap_m` 实时映射契约**：Phase 2 从 `grasp_driver` 读实时夹爪角 `q_grip` 后，线性映射 `q_grip ∈ [0.0, robot.gripper.rs.angle_open (5.408 rad)]` 到 `jaw_gap_m ∈ [0.0, 0.090 m]` 并夹紧到 `[0.0, 0.090]`（待后续 `jaw_margin_m` 标定后升级为精确两段映射）。
- **Phase 2 上电前 CLI 门禁**：新增 `--place-container`（默认关闭），与 `--stop` / `--teach` / `--no-estop` 互斥并在开相机与上电前 `exit 2` fail-closed。

---

## 三、验收门禁、明日现场前置与交付复用清单

### 3.1 Phase 1 离线自动化门禁（适配脏工作区的确定性门禁，全部必过）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS
G=$ROOT/reference/reBot-DevArm-Grasp

# 0. 开工前快照禁止触碰清单的 sha256（含已有在途修改的文件与未跟踪 place_surface.py，以开工前为准）
( cd $ROOT && { \
  find reference/reBot-DevArm-Grasp/cpp_core reference/reBot-DevArm-Grasp/rust_core -type f \
    -not -path '*/target/*' -not -path '*/build/*' -not -name '*.so' -not -name '*.pyc' ; \
  for f in place_flow place_plan place_surface place_scan grasp_flow base_frame_grasp vlm_flow live_ui; do \
    echo reference/reBot-DevArm-Grasp/utils/$f.py; done; \
  echo reference/reBot-DevArm-Grasp/config/default.yaml; \
  echo reference/reBot-DevArm-Grasp/config/place_zones.json; \
  echo tests/test_gripper_safety.py; echo tests/test_pick_and_place.py; } \
  | sort | xargs sha256sum ) > /tmp/20261201-05_guard.sha256

# 1. 语法编译
$PY -m py_compile $G/utils/container_place.py $G/scripts/analysis/container_rim_offline_check.py $ROOT/tests/test_container_place.py

# 2. 定向单测 + 夹爪安全门禁（0 fail / 0 skip）
$PY -m pytest $ROOT/tests/test_container_place.py $ROOT/tests/test_gripper_safety.py -q

# 3. 离线工具纯合成自检（退出码 0）
$PY $G/scripts/analysis/container_rim_offline_check.py --selftest

# 4. 真实 360 扫描（1280x720 + 运行时 848x480 降采样）单帧压测 + URDF --ik-sweep 存证
$PY $G/scripts/analysis/container_rim_offline_check.py \
  --scan-dir $G/Log/scan_360/20261201-163730_pen_holder \
  --ik-sweep --seed 20261201 \
  --out-audit $ROOT/audit-dumps/20261201-05_container_rim_offline_audit.md
# 验收断言（均以运行时 848x480 口径 + 相对 16 视角融合自洽参考）：
#   - Stage 0 az=0° (view_01 / view_09) 848x480 单帧拟合自洽中位误差 <= 4.0 mm
#   - Stage 4 55% 遮挡 + 1500 木块夹指点 + 400 飞点：locked-R 848x480 单帧自洽中位 <= 5.0 mm，且 65% 遮挡下误差严格小于 free-3DOF
#   - --ik-sweep 输出表正式落盘进 audit-dumps/20261201-05_container_rim_offline_audit.md

# 5. 上游完整性 & 零越界硬断言（以 sha256 快照 + 显式 commit 文件列表为准，不在脏工作区依赖 diff --stat）
$PY $ROOT/scripts/verify_sources.py
( cd $ROOT && sha256sum -c --quiet /tmp/20261201-05_guard.sha256 ) && echo OK_guard_unchanged
$GIT show --stat HEAD   # 提交后断言：本次 commit 仅含本单 3 个新增文件（或 + 已干净提交前提下的登记文件）
```

### 3.2 明日现场前置采集与 Phase 2 灰度路径（另立专单后执行）

1. **明日回机旁 5 分钟前置采集（Phase 2 开工前提）**：
   - ① 卡尺量笔筒 `D_out / D_in / H / D_bot` 与木块长宽高，重跑 `container_rim_offline_check.py --caliper-d-out-mm ... --caliper-d-in-mm ... --caliper-height-mm ...` 标定绝对偏差；
   - ② 在摆近区（`r = 0.30~0.40 m`）用臂抓起真实木块悬停在笔筒口上方 `dz = 80 mm`（`tilt = 15°~25°`），拍 2~3 张真实近口原始深度+彩图，用 `utils/container_place.py` 离线实跑「扣手指 + 抠木块 + 锁半径前弧拟合」通过肉眼验收。
2. **Phase 2 渐进灰度预告（`Stage A → B → C`）**：
   - `Stage A`（悬停不松爪）：空爪预扫 + 抓木块走 `Stage 2→3→4` 到悬停微调后直接退回 `ready`；
   - `Stage B`（单块投放）：`r = 0.30~0.40 m`、`tilt = 15°~25°` 完整投 1 块木块入筒并竖直撤出；
   - `Stage C`（连续多块）：连投 2~3 块并核验 `cavity_fill_warn` 实机响应与重扫描。

### 3.3 交付复用清单

| 复用 / 新增 | 文件 | 函数 / 常量 | 源码锚点 | 说明 |
|---|---|---|---|---|
| 复用 | `utils/base_frame_grasp.py` | `fingertip_floor_drop_m`、`palm_housing_floor_drop_m`、`PALM_HOUSING_*` | [base_frame_grasp.py#L1382-L1418](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1382-L1418) | L3 只读调用（HEAD 已包含 L1380-L1400），本单不新增改动 |
| 复用 | `utils/place_scan.py` | `fuse_depth_frames`、`scan_cache_stale_reason` | [place_scan.py#L241-L340](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_scan.py#L241-L340) | Stage 0 多帧中值基准复用（Phase 2） |
| 契约锚点 | `utils/place_plan.py`、`place_surface.py` | `DropZone`、`load_taught_zones`、`save_taught_zone` | [place_surface.py#L50](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_surface.py#L50)、[place_plan.py#L287-L340](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/place_plan.py#L287-L340) | `T4` 冻结兼容契约；`place_surface.py` 须先入库再启 Phase 2 |
| 新增 | `utils/container_place.py` | `ContainerPlaceConfig`、`fit_cylinder_rim`、`fit_rim_locked_radius`、`inspect_in_hand_object`、`compute_same_frame_alignment`、`build_container_drop_poses` | 待回填 | `T1` |
| 新增 | `scripts/analysis/container_rim_offline_check.py` | `1280×720`/`848×480` 回放、`--ik-sweep`、`--seed`、`--selftest` | 待回填 | `T2` |
| 新增 | `tests/test_container_place.py` | 纯离线合成全套单测（含宽木块倾角最低点、`iter_idx=1` 大偏拒投） | 待回填 | `T3` |

---

## 四、风险与回滚

| 风险 | 影响 | 缓解 |
|---|---|---|
| **R1 缺少卡尺物理真值** | 16 视角自洽误差无法排除铁丝网系统缩放或高程偏置 | 明日量 `D_out / D_in / H` 后第一时间经 CLI 传入 `container_rim_offline_check.py` 核定绝对偏差 |
| **R2 真实木块/手指噪点高于合成注入** | 近口悬停单帧反光或飞点拉偏质心 | Stage 4 强制「`10~30 mm` 纠后必复核 + `iter_idx>=1` 大偏硬拒投 + `≤2` 轮 + MAD/弧跨度硬门禁」 |
| **R3 `camera_bracket` 碰撞盒未建包** | 准纵向 `15°~25°` 贴杯口可能靠近括号侧面 | 锁死 `place_tilt_range_deg=(15, 25)` + 绕 `tool_y` 无 roll + 精确 `R @ p_tcp` 双约束下界，Phase 2 先跑不松爪悬停 Stage A |
| **R4 `20261130-03` 并发脏工作区** | 误提交他人重构或触发脏工作区 diff 误判 | 开工前逐文件 `sha256` 快照比对 + 显式路径提交 + `git show --stat HEAD` 封口 |

**回滚**：Phase 1 为全独立新增文件（默认无任何运行时接入），移除新增 3 文件即可一键回退，零影响现行抓取与托盘放置。
