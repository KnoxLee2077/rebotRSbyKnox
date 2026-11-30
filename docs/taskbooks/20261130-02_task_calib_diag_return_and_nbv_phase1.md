# 任务书 `20261130-02`（Rev.1）：阶段一软件改造——标定体检防呆、回程极速融合与 NBV 多视角修复

> **Rev.1 修订说明（2026-11-30）**：逐条对照源码与 `131845 / 131329 / 190747` 离线复算，吸收 **C1~C9** 共 9 项修订并补齐 `T6` 双向自由空间门禁与对称截断均值 3-DOF 细节（见各节标注）。

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **基线状态（C1 修订）**：基于 commit `b50dbd2`（`feat/cpp-rt-core`）及工作区既有未提交增量——**包含** `cpp_core/` 下 3 个已改文件（`include/smooth_traj_core.hpp`、`src/bindings_traj.cpp`、`src/smooth_traj_core.cpp`，`+215/-56`，其中已含 `planBlendedLiftReturn` 防奇异参数）与未跟踪的 `rust_core/` 目录。本单在该工作区基线上做最小 Python/配置增量，开工前须先对 `cpp_core/` 与 `rust_core/` 拍 `sha256sum` 快照作为“零原生代码改动”门禁基准。
- **强制解释器与 Git 命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS -C /mnt/rebot/rebotRS`
- **遵循规范**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)

### 0.2 架构与语言边界裁决
- **零新增/零修改 C++ 与 Rust**：复用工作区既有 `IkPlannerCore::planBlendedLiftReturn` 防奇异参数（`max_lift_j2_inc_deg / max_lift_j3_inc_deg / sing_min_lift_m`），本单不改 `cpp_core/`、`rust_core/` 任何字节（由 §3.1 `sha256sum -c` 硬校验）；全部改动写 Python（L0/L3/L4/L5），满足 `ARCHITECTURE.md` §3「C++ 准入六条」。
- **零新增模块文件 / 零新增分层豁免**：全部在既有文件原地扩展，不新增 `utils/*.py` 或 `scripts/*.py`，不触碰 `tests/test_layering.py::FROZEN_EXCEPTIONS`；依赖方向严格满足 `layer(dst) <= layer(src)`：
  - L0：[drivers/camera/orbbec_gemini2.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py)（不反向引用 L1+）
  - L3：[utils/handeye_verify.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/handeye_verify.py)（仅用 L0/L1 `rs_kinematics` 与 `numpy/scipy/cv2`）
  - L4：[utils/grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)、[utils/scene_3d_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py)
  - L5：[scripts/calib/two_view_overlap.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py)、[scripts/collect_handeye_eih.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py)、[scripts/analysis/scene_3d_nbv.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv.py)、[scripts/analysis/scene_3d_nbv_live.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py)
- **上游快照登记**：涉及 3 个已在 `scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 白名单内的上游文件（`drivers/camera/orbbec_gemini2.py`、`config/default.yaml`、`scripts/collect_handeye_eih.py`），须在 `T7` 同步补充 `20261130-02` 变更注释。
- **生产配置默认值变更显式裁决（C6 / C7 修订）**：
  - **T3 SDK 畸变严格默认关闭**：现役 `hand_eye.npz` 在 `D=0` 下标定，而 `drivers/camera/base.py:100` 的 ArUco PnP 使用 `self.D`（点云反投影仅用针孔 `K`）。若默认启用 SDK 畸变会立即导致 ArUco 检测与现役手眼外参失配且违背 `AGENTS.md §5.3`；因此 `OrbbecGemini2` 默认 `sdk_distortion=False`，仅在 `collect_handeye_eih.py --sdk-distortion`（阶段二 Stage A 重标手眼）显式开启。
  - **T4 双回程开关转正（显式批准的生产默认变更）**：`config/default.yaml` 的 `direct_return_sing_guard_enabled`（L589）与 `j1_lead.joint_fold_when_small_j1`（L609）原为 `20261128-03/04` 遗留灰度开关，已在多组真实抓点重放验证安全提速 `53%~60%`，本单显式批准在 `default.yaml` 中由 `false` 改为 `true`（代码函数 `parse_side_reobserve_cfg({})` / `parse_j1lead_config({})` 默认值仍保持 `False`）；回退只需将这两行改回 `false`。

### 0.3 严禁触碰清单与默认回退边界
- **严禁触碰清单**：
  1. 严禁修改 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L35-L44) 的 `hand_eye_compensation_m`（保持 `0.0`）、`hand_eye_joint_offset_deg`（保持全 `0.0`）、`table_z_m`（保持 `0.00`）、`min_base_z_m`（保持 `0.015`）及近距 `top` 视觉伺服 Z 轴逻辑——须留待阶段二物理拉正 `J3/J4` 零点后验证，禁止加软件垫片污染标定基线；
  2. 严禁修改 `cpp_core/`、`rust_core/`、`config/rs_lift_path.json`、`config/calibration/orbbec_gemini2/hand_eye.npz`、上游锁定快照（`graspnet_camera_demo.py` 等）、`side_observe_azimuth_blend: 0` 及 `tests/test_gripper_safety.py`；
  3. 严禁在任何标定/诊断代码内调用 `set_zero` / `set_zero_position()` 写电机零点；
  4. 严禁破坏 `parse_side_reobserve_cfg({})` 与 `parse_j1lead_config({})` 的代码默认值 `False`（既有单测 `test_side_flag.py:1572`、`test_j1_lead.py:642` 硬契约）；
  5. 严禁放宽 `scene_3d_nbv_live.py` 的 `MAX_OPTICAL_TILT_DEG = 45.0`、底板下界护栏（`fingertip_floor_drop_m` / `palm_housing_floor_drop_m` + `TABLE_CLEARANCE_M = 0.04`）与 `EStopAbort` 链路，以保护未开启碰撞包络的 `camera_bracket` 与未标定的 `jaw_margin_m`。
- **回退与 fail-closed 边界**：
  - `two_view_overlap.py`：`--no-ws-crop` 一键回退旧全场景前景统计；`evaluate_two_view_overlap(..., workspace_xy=None)` 逐位保留旧桌面采样逻辑；
  - `orbbec_gemini2.py`：`sdk_distortion=False` 默认逐位走既有 `intrinsics.npz` 路径与零畸变；显式启用 `sdk_distortion=True` 时，若 SDK 无 `rgb_distortion`、非真实数值（防 `MagicMock` 混入）或越界，安全回退既有 `_load_distortion()` 并逐位保留 `test_continuous_obs.py:284` 告警契约；
  - `grasp_flow.py`：融合弧回位若返回 `None` 或抛非急停异常，继续无缝回退既有 `post_grasp_lift` + `_move_ready_g` 链（受 `EStopAbort` 保护，绝不半空松爪）；`default.yaml` L589/L609 改回 `false` 即逐位回退旧回程策略；
  - `scene_3d_nbv_live.py`：任何选视角/门禁/配准超限/复检失败一律 fail-closed（零叠加、已运动则安全回首帧原位，回原位失败则刚性保持不松爪不断使能）。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | `two_view_overlap` 体检把 **80%~97%** 桌外背景墙/显示器算进 `pts_fg`，把 `131845` 真实工作区前景 `5.00 mm`（`WARN`，目标方块框内 `4.46 mm`）拉爆成 `9.70 mm FAIL`（C2 修订） | [two_view_overlap.py:279-296](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py#L279-L296) 仅裁 `r_xy <= 1.25 m`；实测 `Log/handeye_overlap/20261130-131845`：`pts_fg` 由 `15,495/4,060` 裁至工作区 `752/498` 后，`med3D` `9.70→5.00 mm`（`FAIL→WARN`），`dZ_max` 全局 `9.9 mm`（工作区内 `6.87 mm`）；`Log/nbv/20261130-190747` 裁后 `9.38→7.94 mm` 仍为 `FAIL`（反映真实大倾角零点误差） | **T1** |
| **P2** | 常规 26 姿态手眼标定无深度桌面记录与零偏预警，被 **`J3 / J4` 反向伪抵消**蒙蔽（C5 修订） | [collect_handeye_eih.py:1552-1592](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py#L1552-L1592) 仅做 `dq=0` 求解且 `samples.npz` 无 `plane_*` 字段；实测 `20261130-131329` 仅用角点：`dq0` 下 `board_z=-9.55 mm, rms_px=3.01 px`，`j3_j4` 检出 `J3 +3.95° / J4 -2.97°`（`rms_px=2.47 px`），`dq2_5` 检出 `[-1.11, +3.18, -2.87, -0.58]°`（`rms_px=2.26 px`；联合深度平面时为 `+2.73° / -2.24°`） | **T2** |
| **P3** | `intrinsics.npz` 存有截断的 5 参坏值 `k1=42.37` 被清零为 `D=0`，而直接默认开启 SDK 畸变又会与现役 `D=0` 外参失配（C6 修订） | [orbbec_gemini2.py:368-385,584-598](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L368-L385) 未支持读取 `OBCameraParam.rgb_distortion`（8 参 rational `k1..k6, p1, p2`）；[drivers/camera/base.py:100](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/base.py#L100) ArUco PnP 用 `self.D`，须提供默认关闭的 `sdk_distortion=False` + `--sdk-distortion` 供 Stage A 重标同步切换 | **T3** |
| **P4** | 抓空（`ok=False`）在 `retry` 关闭时绕过 C++ 融合弧回位，且防塌肘与小 `\|ΔJ1\|` 快回开关未转正，回程慢如胶水（`3.95~4.96 s`）（C7 修订） | [grasp_flow.py:3500](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3500) 锁死 `and bool(attempt_res["ok"])`（前提：`retry.enabled=false`，见 `default.yaml:670`；`retry.enabled=true` 时在 L3455 进重试，`wrap_check_fail` 在 L3475-3489 提前返回）；[default.yaml:589,609](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L589-L609) 两开关仍 `false`；离线重放 `183059/183110/181948` `4.65/3.95/4.96 s → 2.16/1.86/1.99 s`（`-53%~60%`） | **T4** |
| **P5** | NBV 选距按物体中心 `aim` 算未扣高度，且默认 `"top"` 俯视 10° 看不到侧面 | [scene_3d_nbv_live.py:55-69,90-113](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L55-L113) + [scene_3d_ui.py:1464](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L1464)：对 `22.5 cm` 高瓶子，`26 cm` 从中点算离瓶盖仅剩 `14.4~15.2 cm`（紧贴 `14 cm` 盲区），按顶面 `>= 25 cm` 推算倾 `25°/40°` 最小距约 `34.7/32.6 cm`；`190747` 斜视 40° 实拍 `3,467` 侧面点 | **T5** |
| **P6** | NBV 校验拿非共视新侧面硬算全前景最近邻，`refine_second_view` 被平桌面主导、在底座原点算平移且单向中位数会被平顶盒卡住（C8 修订） | [scene_3d_nbv_live.py:59-62,144-184](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L59-L184)：L145 `pts_all` 含 66%~86% 平桌面；L169 `norm(T[:3,3])` 杠杆臂虚报 `17~35 mm`；单向共视漏检平顶盒 `30 mm` 纯水平错位（但双向自由空间穿透率高达 `48.5%`）。离线原型实测目标前景**对称截断均值 3-DOF 平移 + 双向自由空间门禁**：`demo L248` 精准收口 `[-5.95,+0.91,-4.74] mm → PASS`，`demo L260` `30 mm X` 准确检出 `fs_a=48.5%` 并测得 `29.44 mm > 18 mm` 拒收，`190728/190747/190758` 均 `PASS`（`190747` `6.19→2.99 mm`、`fs_bp 58.8%→17.6%`、`>100` 新体素） | **T6** |

```text
  [13:00 零点伪抵消根源]                              [refine_second_view 杠杆臂假平移 Bug]
  J3 轴(-Y): +3.2° ──┐                                底座原点 (0,0,0)  <── 450mm ──>  目标瓶子 aim
                     ├─ 俯仰相消 (+0.3°): 标定看似变好      ↑                              ↑
  J4 轴(-Y): -2.9° ──┘  大转腕 (ΔJ3=-44°,ΔJ4=+58°) 炸 13mm  └─ L169 算 norm(T[:3,3]):      物体实际仅偏 9~12mm
                                                              转 4.76° 虚报 37.4mm 超限!   (aim 中心对称 3-DOF 收口)
```

---

## 二、分项实施规范（`T1 ~ T7`）

### 包 1A：体检尺子、标定防呆与可选出厂畸变接入

#### `T1`：`two_view_overlap.py` 前景工作区裁剪与有效桌域评估（`~55 行`，C2/C3 修订）
- **目标文件**：[scripts/calib/two_view_overlap.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py#L192-L297)、[L458-L520](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py#L458-L520)、[L1539-L1590](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py#L1539-L1590)、[L1747-L1795](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py#L1747-L1795)、[L2206-L2340](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/two_view_overlap.py#L2206-L2340)
- **具体改动**：
  1. `build_raw_view(...)` 新增向后兼容关键字参数 `crop_fg_to_workspace: bool = True`：
     - `pts_all` 保留原宽裁剪（`r_xy <= 1.25, z in [-0.25, 0.65]`），保证桌面平面拟合与 WebGL2 全局上下文不丢失；
     - `crop_fg_to_workspace=True` 时，`fg_mask` 在 `(h_all >= fg_min_height_m) & (h_all <= 0.35)` 基础上叠加 `s3d_cfg.workspace_x_m` 与 `s3d_cfg.workspace_y_m`（默认 `[0.18, 0.74] × [-0.46, 0.28]`）裁剪，剔除桌外墙面/显示器杂点；
     - **下游影响显式说明（C3）**：`crop_fg_to_workspace=True` 默认同样作用于 NBV 对 `build_raw_view` 的调用方（`scene_3d_nbv.py:65,88`、`scene_3d_nbv_live.py:175`）；已核验 `scene_3d` 所有合法桌面目标及 `_build_synthetic_pair` / `build_demo_pair` 方块均 100% 位于默认工作区内，裁剪反而避免桌外杂点干扰 NBV 配准。
  2. **完整透传链路（C3）**：将 `crop_fg_to_workspace: bool = True` 依次透传至 `_load_view_input`（L1539 → L1559、L1585）、`capture_static_view`（L1747 → L1782）、`_run_live`（L2207）与 `_run_replay`（L2316、L2317、L2326、L2330）；CLI 新增 `--no-ws-crop`（默认 `False`，传入 `crop_fg_to_workspace=not args.no_ws_crop`）。
  3. `evaluate_two_view_overlap(view1, view2, *, workspace_xy: Optional[tuple[tuple[float, float], tuple[float, float]]] = None)`（C3）：
     - **`workspace_xy=None` 时逐位保持旧行为**（直接用 `pts_all` XY 交集采样 `5×5` 网格），确保所有未显式传参的外部/单测调用零行为漂移；
     - 当显式传入 `workspace_xy=((x0, x1), (y0, y1))` 时，将 `lo_xy / hi_xy` 与 `workspace_xy` 取交集（若交集过窄 `<= 0.05 m` 则回退原 `pts_all` 交集），避免 1.2 m 远处桌面外推放大 `table_z_max_diff_mm`（`131845` 从 `9.9 mm` 降至 `6.87 mm`）；`_run_live` 与 `_run_replay` 在未启用 `--no-ws-crop` 时将 `(s3d_cfg.workspace_x_m, s3d_cfg.workspace_y_m)` 传入。
- **契约保护**：不改 `CapturedView` 既有字段类型与 `TVO1` 协议；[tests/test_two_view_overlap.py](file:///mnt/rebot/rebotRS/tests/test_two_view_overlap.py) 现有用例零修改全过。

#### `T2`：`handeye_verify.py` + `collect_handeye_eih.py` 深度桌面采集与只读零偏防呆预警（`~100 行`，C4/C5 修订）
- **目标文件**：
  - L3 [utils/handeye_verify.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/handeye_verify.py#L1282-L1525)
  - L5 [scripts/collect_handeye_eih.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py#L121-L272) 及 [L1550-L1695](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py#L1550-L1695)
- **具体改动**：
  1. 在 `utils/handeye_verify.py` 新增纯只读诊断函数（C4 修正签名与分次调用）：
     `diagnose_handeye_zero_offset(samples, robot_model, *, T_hand_eye0=None, max_abs_dq_warn_deg=1.0, max_board_z_warn_mm=5.0) -> dict[str, Any]`
     - 去掉冗余的 `T_board2base` 参数（直接从 `dq0` 求解结果 `res_dq0["T_board2base"][2][3] * 1000.0` 提取 `board_z_mm`）；
     - **分三次独立调用**既有 `solve_joint_offset_and_hand_eye(..., structures=[(name, free)], holdout=False)`（因该函数仅返回推荐单一结构的 `q_offset_deg`），依次求解 `("dq0", ())`、`("j3_j4", (2, 3))`、`("dq2_5", (1, 2, 3, 4))`；实测每次 `0.32~0.42 s`，总耗时 `~1.1 s`（门禁 `< 3.0 s`）；
     - 精确读取返回键 `rms_px`（已核验 [handeye_verify.py:1509](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/handeye_verify.py#L1509)）与 `q_offset_deg`、`T_board2base`；
     - 产出字段：`ok: bool`、`board_z_mm`、`dq_j3_j4_deg`、`dq2_5_deg`、`rms_dq0_px`、`rms_j3_j4_px`、`rms_dq2_5_px`、`pseudo_cancel_j3_j4: bool`（当 `dq3 * dq4 < 0` 且 `min(|dq3|, |dq4|) >= max_abs_dq_warn_deg` 且 `|dq3 + dq4| <= 0.6 * max(|dq3|, |dq4|)` 时为 `True`）、`warnings: list[str]`（含精确正负号中文提示：“同一物理姿态下 Jx 读数应提高/降低 Y°”）；
     - 异常安全：捕获一切异常返回 `{"ok": False, "error": ...}`，绝不阻断主标定流程、不改 `T_result`、不触碰电机。
  2. 在 `scripts/collect_handeye_eih.py`：
     - 常规自动/手动采集调用 `capture_sample(...)`（[L1656](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py#L1656)、[L1690](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py#L1690)）改为 `fit_depth_plane=True`（复用 `fit_depth_plane_cam`）；
     - `compute_and_save` 保存 `samples.npz`（[L1552-L1564](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py#L1552-L1564)）时，若存在深度平面字段则同步写入 `plane_n_cam`、`plane_d_cam`、`plane_res_mm`、`plane_n_inliers`（缺失填 `NaN`，与 `save_joint_offset_npz` 键名一致）；
     - `_solve_and_gate_samples(...)` 新增可选参数 `q6_list=None, plane_samples=None, robot_model=None`（默认 `None` 兼容旧调用）；当提供 `q6_list` 且 `len >= 8` 时调用 `diagnose_handeye_zero_offset(...)`，将结果写入 `summary["zero_offset_diag"]` 并打印中文预警；`reprocess_handeye_samples(...)` 同步读取 `samples.npz` 的 `q6` 与可选 `plane_*` 字段并自动实例化 `RobotModel` 透传（缺失 `plane_*` 时纯角点仍可准确触发预警）。
- **契约保护**：不改 `summary.json` 既有字段与 `accepted` 门禁逻辑；[tests/test_handeye_solvers.py](file:///mnt/rebot/rebotRS/tests/test_handeye_solvers.py) 全部既有单测通过。

#### `T3`：`orbbec_gemini2.py` + `collect_handeye_eih.py` 默认关闭的 SDK 8 参出厂畸变开关（`~55 行`，C6 修订）
- **目标文件**：
  - L0 [drivers/camera/orbbec_gemini2.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L54-L105)、[L367-L386](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L367-L386)、[L584-L598](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L584-L598)
  - L5 [scripts/collect_handeye_eih.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py#L1000-L1095)
- **具体改动**：
  1. `OrbbecGemini2.__init__` 新增向后兼容参数 `sdk_distortion: bool = False`，并新增 `set_sdk_distortion(self, enabled: bool) -> None`（与既有 `set_frame_sync` / `set_depth_filters` 一致，须在 `open()` 前设置），新增只读属性/字段 `self._distortion_source: str = "zero"`（值为 `"sdk"` / `"file"` / `"zero"`）。
  2. 新增私有辅助 `_extract_sdk_distortion(cam_param) -> Optional[np.ndarray]`：
     - **严格真实数值类型校验（防 `MagicMock` 混入，C6）**：逐个读取 `dist = getattr(cam_param, "rgb_distortion", None)` 的 8 个属性 `(k1, k2, p1, p2, k3, k4, k5, k6)`，每个值必须满足 `isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)` 且 `math.isfinite(float(v))`，任一不满足直接返回 `None`；
     - 若全 `0` 返回 `None`；若 `k4/k5/k6` 任一非零（OpenCV 8 参 rational）且 `max(|k1..k6|) <= 200.0`、`max(|p1,p2|) <= 1.0` 返回 `(1, 8)` `float64`；若 `k4=k5=k6=0` 且 `|k1| <= 5.0` 返回 `(1, 5)`；其余非法值返回 `None`。
  3. `open()` 中仅当 `self._sdk_distortion is True` 时优先尝试 `_extract_sdk_distortion(cam_param)`；失败或 `self._sdk_distortion is False` 时逐位走既有 `_load_distortion()`（后者额外兼容 `intrinsics.npz` 合法 8 参 `dist_coeffs`，对 5 参截断坏值 `k1=42.37` 继续打印原样 `[<device>] Invalid k1=42.00; using zero distortion` 并返回 `np.zeros((1, 5))`，100% 保护 [tests/test_continuous_obs.py:270-285](file:///mnt/rebot/rebotRS/tests/test_continuous_obs.py#L270-L285)）。
  4. `collect_handeye_eih.py` 新增 `--sdk-distortion` 参数（默认 `False`），在 `cam = make_camera(cfg)`（L1087）之后、`cam.open()`（L1127）之前调用 `cam.set_sdk_distortion(True)` 并打印 `[Camera] Distortion source: ...`，供 Stage A 重标手眼使用。

---

### 包 1B：回程慢如胶水修复（纯软件 + 既验灰度开关转正）

#### `T4`：`grasp_flow.py` 放开抓空融合弧 + `default.yaml` 开启双回程提速开关（`~15 行`，C7 修订）
- **目标文件**：
  - [utils/grasp_flow.py:3500](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3500-L3519)
  - [config/default.yaml:589,609](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L589-L609)
- **具体改动**：
  1. [utils/grasp_flow.py:3500](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3500)：将
     `if post_grasp_lift and direct_return_blended_arc and bool(attempt_res["ok"]):`
     改为
     `if post_grasp_lift and direct_return_blended_arc:`
     - **生效前提显式注明（C7）**：该分支仅在 `retry.enabled: false`（当前 `default.yaml:670` 默认值）下对 `empty_grasp` 生效；当 `retry.enabled: true` 时，`empty_grasp` 在 L3455 进入 `retry_runner` 并在 L3473 返回，`wrap_check_fail` 在 L3475-3489 经 `_retreat_to_ready` 提前返回，均不到达 L3500。
     - 返回值仍保持 `return bool(attempt_res["ok"])`，L3491 `skip_return_ready` 的 `and bool(attempt_res["ok"])` 保持不动（抓空绝不进放置链）。
  2. [config/default.yaml:589](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L589)：`direct_return_sing_guard_enabled: false` → `true`（配套参数 `2.0 / 15.0 / 0.035` 不动）。
  3. [config/default.yaml:609](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L609)：`j1_lead.joint_fold_when_small_j1: false` → `true`。
  - **回退说明（C7）**：上述两条 YAML 开关为显式批准的生产默认转正，若需回退只需将 L589 与 L609 改回 `false`；`parse_side_reobserve_cfg({})` 与 `parse_j1lead_config({})` 代码默认值保持 `False` 不变（保护 `test_side_flag.py:1572`、`test_j1_lead.py:642`、`test_c2_retarget.py:1626`）。

---

### 包 1C：NBV 视角选距、共视校验与目标受限配准修复

#### `T5`：`scene_3d_nbv_live.py` + `scene_3d_ui.py` 顶面安全距、有效侧绕与默认斜视（`~55 行`）
- **目标文件**：
  - [scripts/analysis/scene_3d_nbv_live.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L46-L114)、[L239-L269](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L239-L269)、[L329-L345](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L329-L345)、[L437-L450](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L437-L450)
  - [utils/scene_3d_ui.py:1464](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L1464)
- **具体改动**：
  1. 新增常量 `MIN_TOP_CLEARANCE_M = 0.25`、`DEFAULT_NBV_MODE = "oblique"`；保持 `MAX_OPTICAL_TILT_DEG = 45.0` 不动（保护 `camera_bracket`）。
  2. `NBV_MODES["side"]` 改为 `lambda d, t, r: d >= 70.0 and t >= 25.0`（杜绝侧绕选到 `倾10°` 俯视，同时保持 `test_modes_filter_views_and_unknown_mode_rejected` 的 `l[1:3] in ("70", "90")` 断言）。
  3. `optical_poses(view1, aim, mode=None, *, obj_top_z_m: Optional[float] = None, min_top_clear_m: float = MIN_TOP_CLEARANCE_M)`：
     - `obj_top_z_m is None` 时保持原 72 候选行为（兼容 `test_ranked_views_aim_at_target_and_prefer_information` `len == 72` 契约）；
     - 给定 `obj_top_z_m` 时，记 `half_h = max(0.0, float(obj_top_z_m) - float(aim[2]))`，按射线几何求最小有效距 `d_min_top = half_h * math.cos(t) + math.sqrt(max(0.0, min_top_clear_m**2 - (half_h * math.sin(t))**2))`（若 `half_h * sin(t) >= min_top_clear_m` 取 `half_h + min_top_clear_m`），取 `dist_eff = max(dist, d_min_top)` 并对同 `(side, delta, tilt)` 下重复 `dist_eff` 去重（22.5 cm 瓶子倾 25°/40° 约 `34.7/32.6 cm`，26/32 cm 两档合并）；标签显示真实 `dist_eff * 100` cm，光轴仍精确对准 `aim`。
  4. `LiveNbv.ranked_poses(lo, hi, mode=None)` 调用 `optical_poses(self.view1, aim, mode, obj_top_z_m=float(hi[2]))`。
  5. `LiveNbv.request`、`LiveNbv.run_request`、`NbvHub.request` 的默认 `mode` 从 `"top"` 改为 `"oblique"`；[utils/scene_3d_ui.py:1464](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L1464) 下拉框默认选中 `<option value="oblique" selected>斜视 30~50°</option>`（保留 `top` 与 `side`）。

#### `T6`：`scene_3d_nbv.py` + `scene_3d_nbv_live.py` 共视+自由空间校验与 `aim` 中心对称 3-DOF 微配准（`~105 行`，C8 修订）
- **目标文件**：
  - [scripts/analysis/scene_3d_nbv.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv.py#L103-L271)
  - [scripts/analysis/scene_3d_nbv_live.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L58-L63)、[L134-L185](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L134-L185)、[L386-L411](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L386-L411)、[L503-L520](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_nbv_live.py#L503-L520)
- **具体改动**：
  1. **显式常量变更（C8 ①）**：`scene_3d_nbv_live.py` 中 `REFINE_MAX_SHIFT_M: 0.025 → 0.018`（L60），`REFINE_GATES_M: (0.04, 0.02, 0.01) → (0.035, 0.020, 0.012)`（L62）。
  2. 在 `scripts/analysis/scene_3d_nbv.py` 新增两个纯几何函数：
     - `covisible_target_stats(view1: CapturedView, view2: CapturedView, lo: np.ndarray, hi: np.ndarray, *, ray_tol_m: float = 0.035, free_tol_m: float = 0.015, pad_m: float = 0.035, max_nn_m: float = 0.035) -> dict[str, Any]`：
       - 取 `p1 = view1.pts_fg[_inside(view1.pts_fg, lo, hi)]`、`p2 = view2.pts_fg[_inside(view2.pts_fg, lo, hi)]`、`p2_pad = view2.pts_fg[_inside(view2.pts_fg, lo - pad_m, hi + pad_m)]`；
       - 将 `p2` 投影回 `view1` 深度图筛出真正共视点 `p2_covis`（`z1 > 0.10` 且 `|z - z1| <= ray_tol_m`），计算 `median_3d_mm`、`p90_3d_mm`、`median_ray_dz_mm`、`n_covis`；
       - **双向自由空间穿透率**：分别将 `p1` 投影回 `view2` 深度图统计 `fs_a = frac(z < z2 - free_tol_m)`、将 `p2_pad` 投影回 `view1` 深度图统计 `fs_b = frac(z < z1 - free_tol_m)`，记 `free_space_ratio = max(fs_a, fs_b)`（仅惩罚落在对方视线**前方空域**的错位鬼影，绝不惩罚被遮挡在后方的真实新背面！可彻底杜绝平顶盒 `30 mm` 水平错位逃过单向共视）。
     - `evaluate_target_alignment(view1: CapturedView, view2: CapturedView | None, lo: np.ndarray, hi: np.ndarray, aim: np.ndarray, cfg: Scene3DConfig, *, refined: bool = False) -> tuple[str, dict[str, Any]]`：
       - 先执行既有基础静态与基线门禁（`MISSING / UNQUALIFIED / INSUFFICIENT_BASELINE`）；
       - 桌面一致性门禁：`normal_angle_deg <= 1.0°` 且目标 `aim` 处桌面高差 `table_z_diff_at_aim_mm <= 6.0 mm`（无平面则 `UNQUALIFIED`）；
       - 目标共视 + 自由空间门禁：`n_covis >= 60` 且 `median_3d_mm <= 5.0 mm` 且 `median_ray_dz_mm <= (8.0 if refined else 6.0) mm` 且 `free_space_ratio <= 0.30`；全通过判 `"PASS"`，否则判 `"FAIL"`。
  3. 更新 `build_preview_payload(a, b, objects, cfg, source, *, refined: bool = False, refine_info: Optional[dict[str, Any]] = None)`：
     - 保持签名向后兼容，对各目标调用 `evaluate_target_alignment(...)`；顶层 `"alignment"` 若基础门禁失败则返回对应码，否则任意目标通过判 `"PASS"`、全失败判 `"FAIL"`；
     - 每个 target 输出补充 `covis` 指标，并在 `reason` 清晰区分“直接通过（共视残差 X mm）”与“已配准（平移 X mm，共视残差 Y mm，仅作形貌观测）”。
  4. 重构 `scripts/analysis/scene_3d_nbv_live.py` 的 `refine_second_view(view1, view2, aim, config, cfg, *, bounds: Optional[tuple[np.ndarray, np.ndarray]] = None) -> tuple[CapturedView, dict[str, Any]]`（C8 ②③）：
     - **`bounds=None` 明确兜底（C8 ③）**：若 `bounds` 为 `None`，定义局部检验盒 `lo_eff = [aim[0] - REFINE_RADIUS_M, aim[1] - REFINE_RADIUS_M, -0.02]`、`hi_eff = [aim[0] + REFINE_RADIUS_M, aim[1] + REFINE_RADIUS_M, 0.35]`，点集取 `r_xy <= REFINE_RADIUS_M` 内 `pts_fg`；若传入 `bounds=(lo, hi)`，检验用 `(lo, hi)`，点集取 `[lo - 0.035, hi + 0.035]` 内 `pts_fg`；
     - 先调用 `evaluate_target_alignment(view1, view2, lo_eff, hi_eff, aim, cfg, refined=False)` 填 `info["before"]`（若为 `PASS / MISSING / UNQUALIFIED / INSUFFICIENT_BASELINE` 则直接返回）；
     - **对称 75% 截断均值 3-DOF 目标平移微配准**（锁定法向，每步双向最近邻 `step = 0.5 * (mean_trim75(p1[idx2] - q2) + mean_trim75(p1 - (p2[idx1] + t)))`，迭代门控 `REFINE_GATES_M = (0.035, 0.020, 0.012)`），同时解决平桌面滑移、圆柱自转与平顶盒水平漂移卡死；
     - **`aim` 处计位移并保留 `rot_deg` 契约键（C8 ②）**：`shift = ||t_loc||`、`info.update(shift_mm=round(shift * 1000, 2), rot_deg=0.0)`；`shift > REFINE_MAX_SHIFT_M`（18 mm）拒收返回 `view2`；
     - 构造 `v = build_raw_view(...)` 后用同一套 `evaluate_target_alignment(view1, v, lo_eff, hi_eff, aim, cfg, refined=True)` 复检，通过则 `applied=True, after="PASS"`；
     - **`LiveNbv.run_request` 与 `run_embedded_request` 精确接线（C8 ②④⑤）**：
       - `LiveNbv.run_request`（L388-398）：调用 `refine_second_view(..., bounds=(lo, hi))`；调用 `build_preview_payload(self.view1, view2_used, self.objects, self.cfg, "live", refined=bool(ref.get("applied")), refine_info=ref)`；保持 `ref["applied"]` 时的文案含 `"配准修正"` 与 `"→PASS"`（保留 `test_scene_3d_nbv_live.py:251,254` 与 `scene_3d_nbv_live.py:398` 契约，并补充共视残差展示）；
       - `run_embedded_request`（L503-521）本身不直接调用 `refine_second_view`（由内部 `live.run_request` 执行），仅在 `sink()` 推送的 `result` 字典（L513-518）追加透出 `"refine": payload.get("refine")` 与 `"covis": t.get("covis")`。

### 登记与回归测试

#### `T7`：离线单元测试补齐 + 非覆写录包回放验证 + `verify_sources.py` 登记（`~155 行`）
- **目标文件**：
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)：在 `ALLOWED_LOCAL_MODS["reBot-DevArm-Grasp"]` 为 `drivers/camera/orbbec_gemini2.py`、`config/default.yaml`、`scripts/collect_handeye_eih.py` 追加 `20261130-02` 变更说明注释。
  - [tests/test_two_view_overlap.py](file:///mnt/rebot/rebotRS/tests/test_two_view_overlap.py)：验证工作区外杂点默认被裁除、`--no-ws-crop` 恢复旧口径、`evaluate_two_view_overlap(..., workspace_xy=None)` 逐位保持旧行为、显式传入 `workspace_xy` 正确收缩桌面采样区。
  - [tests/test_handeye_solvers.py](file:///mnt/rebot/rebotRS/tests/test_handeye_solvers.py)：合成 `J3(+3°)/J4(-3°)` 反向伪抵消与 `|board_z| > 5 mm` 用例，验证 `diagnose_handeye_zero_offset` 独立返回 `dq_j3_j4_deg` / `dq2_5_deg` / `board_z_mm` / `pseudo_cancel_j3_j4=True` 与中文预警且不改 `T_result`。
  - [tests/test_continuous_obs.py](file:///mnt/rebot/rebotRS/tests/test_continuous_obs.py)：验证 `OrbbecGemini2` 默认 `sdk_distortion=False` 不读取 SDK 畸变（兼容现役 `D=0` 外参）；开启 `set_sdk_distortion(True)` 时正确返回 `(1, 8)` rational 畸变，遇到 `MagicMock` 非实数/全零/越界值时安全回退并保留原 `Invalid k1=42.00` 契约。
  - [tests/test_side_flag.py](file:///mnt/rebot/rebotRS/tests/test_side_flag.py)：验证 `retry_runner=None` 下 `empty_grasp`（`ok=False`）走 `_move_ready_blended` 且返回 `False`、不触发 `skip_return_ready`，并验证 `default.yaml` 两回程开关为 `True` 而 `parse_side_reobserve_cfg({})` 默认仍为 `False`。
  - [tests/test_scene_3d_nbv.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d_nbv.py) & [tests/test_scene_3d_nbv_live.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d_nbv_live.py)：
    - 验证 `optical_poses(..., obj_top_z_m=0.23, min_top_clear_m=0.25)` 顶面净空 `>= 0.25 m`、默认 `"oblique"`、`side` 不含 `倾10°`；
    - 验证共视 + 双向自由空间门禁通过 demo 合法双视角、拒收 `+24 mm Z` 与 `+30 mm X` 错位；验证 `refine_second_view` 保留 `rot_deg=0.0`、`bounds=None` 兜底生效、`small_L248` 收口 `→PASS`、`large_L260` 超 `18 mm` 拒收、`run_embedded_request` `sink` 透出 `refine` 与 `covis`；
    - 录包目录存在时执行离线回放测试（缺失则 `pytest.skip`，且绝不覆写原始录包文件）。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（零真机依赖，C1/C2/C3/C5/C9 修订）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
DEVARM=/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp

# 0. 开工前基线快照（C1 原生代码指纹 + C9 全量单测基线）
find $DEVARM/cpp_core $DEVARM/rust_core -type f | sort | xargs sha256sum > /tmp/native_core_20261130-02.sha256
$PY -m pytest -q --tb=no /mnt/rebot/rebotRS/tests/ | tee /tmp/pytest_baseline_20261130-02.txt

# 1. 语法编译校验
$PY -m py_compile \
  $DEVARM/drivers/camera/orbbec_gemini2.py \
  $DEVARM/utils/handeye_verify.py \
  $DEVARM/utils/grasp_flow.py \
  $DEVARM/utils/scene_3d_ui.py \
  $DEVARM/scripts/calib/two_view_overlap.py \
  $DEVARM/scripts/collect_handeye_eih.py \
  $DEVARM/scripts/analysis/scene_3d_nbv.py \
  $DEVARM/scripts/analysis/scene_3d_nbv_live.py

# 2. 架构分层与脚本布局门禁（0 新 FROZEN_EXCEPTIONS）
$PY -m unittest /mnt/rebot/rebotRS/tests/test_layering.py /mnt/rebot/rebotRS/tests/test_scripts_layout.py

# 3. 上游完整性逐字节校验（退出码必须为 0）
$PY /mnt/rebot/rebotRS/scripts/verify_sources.py

# 4. 定向核心单测（100% 全过，含安全底线 test_gripper_safety.py）
$PY -m pytest -v \
  /mnt/rebot/rebotRS/tests/test_two_view_overlap.py \
  /mnt/rebot/rebotRS/tests/test_handeye_solvers.py \
  /mnt/rebot/rebotRS/tests/test_continuous_obs.py \
  /mnt/rebot/rebotRS/tests/test_side_flag.py \
  /mnt/rebot/rebotRS/tests/test_j1_lead.py \
  /mnt/rebot/rebotRS/tests/test_scene_3d_nbv.py \
  /mnt/rebot/rebotRS/tests/test_scene_3d_nbv_live.py \
  /mnt/rebot/rebotRS/tests/test_gripper_safety.py

# 5. 真实录包离线回放核验（不覆写原日志目录，C2/C3/C5 修订）
# 5a. 131845：用 --view1/--view2 输出到新 replay_<stamp> 目录，绝不覆写原 report.json
$PY $DEVARM/scripts/calib/two_view_overlap.py \
  --view1 $DEVARM/Log/handeye_overlap/20261130-131845/view1.npz \
  --view2 $DEVARM/Log/handeye_overlap/20261130-131845/view2.npz --no-serve
# 断言：工作区前景 med3D <= 5.5 mm（实测 ~5.00 mm），判定由 FAIL 改善为 WARN/PASS；dZ_max 单独报告（工作区内 ~6.87 mm）

# 5b. 131329：先复制到 /tmp 再 --reprocess，绝不覆写原目录 reprocessed_summary.json
rm -rf /tmp/reprocess_131329 && cp -r $DEVARM/Log/handeye_fallback/20261130-131329 /tmp/reprocess_131329
$PY $DEVARM/scripts/collect_handeye_eih.py --reprocess /tmp/reprocess_131329
# 断言：三结构分次求解耗时 < 3 s；dq0 board_z ≈ -9.55 mm (rms ~3.01 px)；
#      j3_j4 检出 J3 ≈ +3.95° / J4 ≈ -2.97°、pseudo_cancel_j3_j4=True 并打印红灯预警
#      （注：+2.73°/-2.24° 需带深度平面的样本）；dq2_5 ≈ [-1.11, +3.18, -2.87, -0.58]°

# 5c. 190747（含 190728/190758）NBV 离线回放断言（由定向单测执行）：
#      190747 经对称 3-DOF 目标配准后 shift <= 18 mm、共视+自由空间 PASS 且 new_voxels >= 60

# 6. 全量离线回归测试（C9：与开工基线比对，严禁新增任何失败用例）
$PY -m pytest -q --tb=short /mnt/rebot/rebotRS/tests/ | tee /tmp/pytest_after_20261130-02.txt

# 7. 零原生代码改动硬校验（C1：cpp_core/ 与 rust_core/ 逐文件 SHA256 逐字节未变）
sha256sum -c /tmp/native_core_20261130-02.sha256
```

### 3.2 分阶段实机灰度验收（衔接阶段二：操作者回到机械臂旁后执行）

| 阶段 | 启动命令 / 现场动作 | 现场条件 | 验收判据 |
|---|---|---|---|
| **Stage A（物理校零 + 重标手眼）** | ① 核对机械零位并拉正 `J3`（同姿态读数提高 `+2.5°~+3.0°`）与 `J4`（降低 `-2.2°~-2.5°`），同步更新 `config/rs_lift_path.json` `rest[2]`；② 尺量 ArUco 边长核准 `marker_length_m`；③ `$PY scripts/collect_handeye_eih.py --sdk-distortion`（带 C6 开关同步启用 SDK 8 参出厂畸变重标手眼） | 独立支撑在位、手握 `Ctrl+Space` 急停、ArUco 平贴桌面 | 无零偏 `rms < 2.0 px`、`board_tilt < 1.0°`、`\|board_z\| <= 3 mm`、`mean_tr < 3 mm`、新加 `zero_offset_diag` 无红灯预警；日志确认 `distortion_source=sdk`（或合法文件）且 `samples.npz` 含 `plane_*` |
| **Stage B（双视角体检 + 抓取与回程验收）** | ① `$PY scripts/calib/two_view_overlap.py --auto`（纯转 J1 + 大倾角各一次）；② `$PY scripts/main.py`（或 `--side`）试抓近距/远距方块各 3~5 把（含故意抽走触发 1 次 `empty_grasp`） | 桌面置标准测试块，无人在工作半径内 | ① 工作区裁剪后双视角压回硬件回差底线 `3~5 mm`；② 近距抓深恢复正常（不再悬空擦棱弹飞）；③ `retry` 关闭下无论 `holding` 或 `empty_grasp` 回程均走 C++ 融合弧（`~1.9~2.4 s`，无胶水慢爬） |
| **Stage C（NBV 实机斜视补看）** | `$PY scripts/main.py --scene-3d`（8766 页面默认“斜视 30~50°”，点选 `22.5 cm` 高瓶子按 `N`） | 同上，瓶子置于桌内安全区 | 相机距瓶盖顶面 `>= 25 cm`（远超 `14 cm` 盲区）、机械臂平稳移出并回首帧原位、共视+自由空间校验通过（直接 PASS 或目标平移 `<= 18 mm` → PASS）并稳定叠加瓶身侧面新体素 |

### 3.3 交付复用清单要求
执行交付报告须逐项列出复用资产表：`复用文件 | 复用函数或常量 | 行号 | 改动说明`（至少涵盖 `parse_scene_3d_config`、`fit_depth_plane_cam`、`solve_joint_offset_and_hand_eye`、`_move_ready_blended`、`fingertip_floor_drop_m / palm_housing_floor_drop_m`、`build_raw_view`、`_first_grid / _new_points`）。
