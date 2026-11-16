# reBot-DevArm-Grasp 远距抓取精度 — SWE 任务书

**仓库**：`/mnt/rebot/rebotRS`（`~/rebotRS`）  
**基线 HEAD**：`e87c2ae`（清盘后；`backup/pre-purge-20261107` 可查自写历史）  
**对象**：`reference/reBot-DevArm-Grasp/scripts/main.py`（YOLOE 分割 → 最小外接矩形短轴抓取 → 手眼 → pinocchio IK → RS 臂 MIT）  
**前置**：`AGENTS.md`（复用优先 / 安全底线）、`docs/运动保护-20261025.md`

**现象**：近处基本能抓；物体越远偏差越大，远处只能“勉强抓到”。

---

## 0. 已交付：`--stop` 诊断模式（本任务书的数据来源）

```bash
cd ~/rebotRS/reference/reBot-DevArm-Grasp
python scripts/main.py --stop
```

按 G 后：张开夹爪 → 预抓取位 → 抓取位，**不闭爪**，刚性保持（MIT kp + 官方重力前馈，不做任何使能切换）。
窗口显示腕部实时画面 + FK 跟踪误差；C/空格/回车 = 沿接近方向退回预抓取位 → ready；Q/Esc = 同样退回后退出。

每次落盘 `Log/stop/<时间>_<类别>/`：

| 文件 | 内容 |
|---|---|
| `snapshot.png` / `depth_mm.png` / `annotated.jpg` | 按 G 那一帧的 RGB、16bit 深度(mm)、检测叠加图——**可离线重放整条感知链** |
| `at_grasp.jpg` | 停在抓取位时的腕部画面 |
| `info.json` | 相机系抓取点、K、`T_hand_eye`、`T_cam2base`、原始/修正后 grasp6d、**指令位姿 vs 实测关节 FK 误差**（`tracking.err_xyz_mm`）、逐关节误差 `q_err_deg`、`reach_xy_m` |

改动位置：`scripts/main.py` 中 `_execute_grasp(..., stop_hook=)`、`_tracking_report`、`_stop_inspection`、`--stop` 参数；
离线测试 `tests/test_grasp_main_stop.py`（8 项，假控制器/假夹爪/打桩 cv2）；`scripts/verify_sources.py` 中 `main.py` 的登记注释已更新。

---

## 1. 现场采数（先做，由操作员执行，SWE 等数据）

同一物体（建议用红色方块，尺寸已知）分别放在**近 / 中 / 远**三个位置（对应 `reach_xy` ≈ 0.30 / 0.45 / 0.60 m），每个位置 `--stop` 跑 3 次。每次：

1. 俯视拍一张、沿夹爪张合方向侧视拍一张，带尺子；
2. 量“两指中心 − 物体中心”的偏差：**径向**（远离/靠近基座）、**切向**（左/右）、**高度**（指尖离桌面）；
3. 照片文件名写上对应的 `Log/stop/<目录名>`。

| run 目录 | 位置 | reach_xy(m) | FK err (mm, info.json) | 实测偏差 径向/切向/高度 (mm) |
|---|---|---|---|---|
| | | | | |

**判读规则**（决定先做哪一轨）：

- `FK err` 大（≳5 mm，且远处更大，`q_err_deg` 集中在 J2/J3）→ **执行误差**，优先做 T7；
- `FK err` 小但实测偏差大 → **感知/标定误差**，按 T1→T2→T3→T4/T5 做；
- 偏差主要是**径向、远处偏远**，且大小 ≈ 下表第 5 列 → T1 已解释大部分。

---

## 2. 误差链分析（代码已读，含离线仿真）

仿真用真实 `config/calibration/orbbec_gemini2/hand_eye.npz`、`default.yaml` ready 位、SDK 内参，相机射线打到 3 cm 高物体顶面（u=640，沿图像竖直方向扫）：

| 像素 v | reach_xy (m) | 相机距离 (m) | 射线俯角 (°) | 插入深度导致的 xy 偏移 (mm) | 抓取 pitch (°) | 手眼 1° 转角误差 → (mm) | 深度 1% → (mm) |
|---|---|---|---|---|---|---|---|
| 40 | 0.675 | 0.565 | 46.9 | **17.8** | 46.9 | 9.9 | 5.6 |
| 200 | 0.540 | 0.483 | 58.6 | **13.5** | 58.6 | 8.4 | 4.8 |
| 360 | 0.426 | 0.434 | 71.6 | 8.2 | 71.6 | 7.6 | 4.3 |
| 520 | 0.328 | 0.414 | 84.3 | 2.6 | 84.3 | 7.2 | 4.1 |
| 600 | 0.284 | 0.413 | 87.5 | 1.1 | 87.5 | 7.2 | 4.1 |

（ready 位相机在基座系 z≈0.44 m、光轴近乎竖直向下；远处物体在图像上沿 v<200。）

### E1（确定的系统误差）接近方向 = 相机视线
`utils/ordinary_grasp.py:151` `approach = _normalize(-position)`，`utils/transforms.py:168` `tcp_x = -approach`
→ 夹爪沿**相机射线**进去。远处射线俯角只有 47–58°，于是：
- `insertion_depth_m=0.026` 沿射线插入（`transforms.py:222` `_offset_along_tool_x`），**水平分量把目标往远处推 13–18 mm**，近处仅 1–3 mm——正好是“越远越偏”；
- 远处夹爪大幅倾斜，`finger_half_span_m` 的倾斜补偿（`main.py` tilt compensation）只抬 z，不修 xy；
- 末端姿态随距离变化，IK 更接近工作空间边界，执行误差（E5）同步变大。

### E2 抓取点 = 可见表面的 2D 质心反投影
`ordinary_grasp.py:149-150`：mask 深度取分位数（`depth_quantile: 0.5`），再在 **mask 的 2D 中心像素**上反投影。斜视时 mask 同时包含顶面和朝向相机的前侧面，2D 中心偏向前侧面，反投影点落在物体“近相机侧”表面，而不是物体几何中心；mask 边缘的飞点（stereo flying pixels）也参与分位数。偏差方向与 E1 相反但大小随形状变化，预计 5–15 mm（需用 `snapshot.png/depth_mm.png` 离线验证）。

### E3 手眼标定转角误差与距离成正比
`T_cam2base = comp @ T_tcp2base @ T_hand_eye`（`utils/camera_utils.py:49-51`）。每 1° 转角误差在远处 ≈ 10 mm。`hand_eye_compensation_m: {z: -0.01}` 是**基座系常量平移**，只能补平移，补不了与距离成正比的转角误差。目前标定：30 组、TSAI，无残差评估记录。

### E4 内参/畸变
`config/calibration/orbbec_gemini2/intrinsics.npz` 的 `dist_coeffs` k1=42.37（无效），驱动 `orbbec_gemini2.py:_load_distortion` 回退为**零畸变**；K 取 SDK `rgb_intrinsic`。远处物体在图像上沿（v<200），正是畸变最大的区域，而反投影没有做 `undistortPoints`。

### E5 执行误差（待 `--stop` 数据确认）
RS 臂 MIT：J2/J3 kp=150、kd=10，有官方重力前馈（`rebotarm_endpose_controller.py:331-345`）。伸得越远重力矩越大，模型误差引起的稳态下垂越大。`T_cam2base` 用的是实测关节 FK，所以下垂**不影响感知**，只影响到达精度。`info.json.tracking` 直接测这一项。

### E6 其它
- 桌面修正分支（`main.py` Tabletop correction）直接套用 ready 的 rpy（yaw −45°），**丢掉物体短轴方向**，张合方向可能与物体不匹配；
- `select_best_grasp` 只按置信度选，不考虑可达性/距离；
- 抓取只用单帧深度。

---

## 3. 任务（按优先级）

> 约束：改 `reference/reBot-DevArm-Grasp/` 下已有文件，必须在 `scripts/verify_sources.py` 的 `ALLOWED_LOCAL_MODS` 登记并写明对应的硬件原因；新逻辑可放新文件 `utils/base_frame_grasp.py`（不在 lock 内，同样在 verify_sources 旁加注释说明）。原入口 `estimate_grasps / transform_grasp_pose_to_base` 保持可用，用配置开关切换新旧路径，默认先保持旧行为，真机验证后再切默认。

### T1（P0）抓取位姿改为在基座系构造，不再沿相机射线
- 新增 `grasp_pipeline.grasp.approach_mode: camera_ray | top_down | fixed_pitch`（默认 `camera_ray` = 现行为）。
- `top_down`/`fixed_pitch`：在基座系里定 tool-x（竖直向下，或按 ready 的 pitch 固定），yaw 由物体短轴**投影到桌面平面**后的方向决定（需同时与 J1 方位一致，取 ±180° 中 |roll| 小的分支，复用 `canonicalize_parallel_gripper_tcp_rotation`）。
- 插入深度沿**基座 −Z** 或新 tool-x 施加，不再沿相机射线。
- 桌面修正分支改用 T1 的 yaw，不再直接套 ready 的 rpy。
- 验收（离线）：用真实 `T_cam2base`/K 合成渲染一个已知位姿的方块深度图（近/中/远三处），新路径输出 xy 与真值误差 ≤ 3 mm 且**与距离无关**；旧路径复现上表第 5 列的偏移（作回归基线）。

### T2（P0）物体位置改为点云在基座系的测量
- mask 先腐蚀 2–3 px，剔除飞点，反投影**全部 mask 像素**（不是只用中心像素）到相机系 → `T_cam2base` → 基座系。
- 取顶面：基座 z 在 `[z_max − band, z_max]` 的点（band ≈ 8 mm），xy = 顶面点中位数；`top_z` 用 MAD 去离群后的高分位数。
- 抓取 z = `top_z − insertion_depth`，并下限钳到 `table_z_m + 指尖余量`。
- 可直接复用 `backup/pre-purge-20261107`：`scripts/vision/depth_metrics.py` 的 `points_mm`、`mad_sigma`、`trim_outliers`、`measure_instance`（腐蚀后为空就判 insufficient、不回退整框），`scripts/vision/table_segmentation.py` 的 `flying_pixels`、`fit_table`（RANSAC 桌面，可替代常量 `table_z_m`）。先 `git show` 取出来再改，不要凭记忆重写。
- 验收：同 T1 的合成数据 + 至少 3 组 `Log/stop/*` 实采回放，记录新旧 xy 差值。

### T3（P1）两段式“先靠近再看”
- 第一次检测后，移动到物体正上方观察位（`reobserve.height_m`，建议相机离物体 0.20–0.25 m），重新检测同类别中离预测像素最近的实例，用第二次结果抓取。远处误差（E3/E4/E1 全部随距离增长）因此与初始距离无关。
- 新配置 `grasp_pipeline.grasp.reobserve: {enabled: false, height_m: 0.22, max_reassoc_px: 80}`；观察位 IK 失败就回退单次结果并打印原因。
- 验收：离线测试（假相机返回两帧、假控制器），检查调用顺序与重关联逻辑；真机上 `--stop` 远处位置对比开/关两种情况。

### T4（P1）手眼标定验证 + 必要时重标
- 写 `scripts/verify_handeye.py`：ArUco（`calibration/aruco_pose.py`，`default.yaml` `marker_length_m: 0.1`）固定在桌上不动，臂在 ≥8 个差异明显的位姿下观察，输出 marker 在基座系的位置散布（std、max）。散布 > 5 mm 即说明手眼/内参有问题。
- 重标时：样本覆盖整个工作空间，**转角跨度 > 30°**，包含远处姿态；比较 TSAI / PARK / DANIILIDIS 的残差，选最小的。
- 只有在验证脚本给出证据后才改 `hand_eye_compensation_m`；用常量平移去补转角误差是错误做法，任务书不允许。

### T5（P1）内参/畸变修正
- 优先用 SDK `get_camera_param().rgb_distortion`；或用棋盘重新标定 1280×720 的内参并替换掉坏的 `intrinsics.npz`。
- 反投影前对像素做 `cv2.undistortPoints`（只对点做，不对整图做 remap，深度图已经是 SW 对齐到彩色的）。
- 改的是 `drivers/camera/orbbec_gemini2.py`（已登记）和 `utils/ordinary_grasp.py:_backproject`（需登记）。

### T6（P2）深度鲁棒性
- 按 G 后取 5 帧，逐像素取中值（无效像素=0 不参与）再做估计；记录有效像素比例，低于阈值则拒绝抓取。

### T7（P2，视 §1 数据决定）执行误差闭环
- 若 `tracking.err_norm_mm` 远处 > 5 mm：到达预抓取位后读 FK，把误差反向叠加到抓取目标上，单次修正（限幅 10 mm）。
- **禁止**通过加大 kd 或改 kp 来“压”误差（`AGENTS.md` §4），也不改 `rebotarm_rs.yaml`。

### T8（P3）选择策略
- `select_best_grasp` 增加 reach 上限（超出即拒绝并提示），同置信度下优先离得近的。

---

## 4. 交付要求
- 每项 T 都要有离线测试（合成深度或回放 `Log/stop/*`），`python -m unittest discover tests` 通过；`python scripts/verify_sources.py` 退出码 0。
- 交付说明列出复用的文件/函数/常量及行号（`AGENTS.md` §1）。
- 真机验证：每完成一项 T，用 `--stop` 在近/中/远各跑 3 次，填 §1 的表格，附照片。抓取位不闭爪时偏差目标为 **≤ 5 mm**（所有距离）。
- 安全：新的运动行为（T3 观察位、T7 修正）先离线测试，再在有支撑的条件下实机验证；半空中不做使能切换。

---

## 5. 实施进度（2026-11-08）

**已完成：T1 + T2（离线验证通过，默认仍走旧路径，待真机 `--stop` 对比后切默认）**

- 新文件 `utils/base_frame_grasp.py`：
  - `measure_top_surface_base`（T2）：mask 腐蚀 → 剔飞点 → 全像素反投影 →
    基座系 MAD 去离群 → `top_z`=q90 → 取 `|z − top_z| ≤ band/2` 的点做
    **minAreaRect 中心** 作为 xy。注意此处与 §3-T2 的"顶面点中位数"有意不同：
    像素在图像空间均匀采样，倾斜顶面的 xy 中位数系统性偏向近相机侧
    （合成数据 0.6 m 处约 3 mm），矩形中心则无此偏差；<8 点时回退中位数。
  - `build_base_frame_grasp`（T1）：`approach_mode = top_down | fixed_pitch |
    camera_ray`。top_down tool-x=(0,0,-1)；fixed_pitch 按 `fixed_pitch_rad`
    （缺省 ready pitch 0.7）在 θs±90° 中取靠近 J1 方位的倾侧。yaw 由短轴
    （`grasp.rotation[:,1]`）投到桌面后决定，`canonicalize` 取 |roll| 小分支。
    插入深度：新路径沿**基座 −Z**（保持 xy=顶面中心）；`camera_ray` 组合保持
    上游 tool-x 语义。预抓取位沿 tool-x 后撤。
- `utils/ordinary_grasp.py`：`GraspPose.mask` 暴露实例掩膜（已登记
  ALLOWED_LOCAL_MODS）。
- `scripts/main.py`：`approach_mode`/`measure_mode` 分发；`--stop` 另存
  `mask.png` + `rotation_cam`/`approach_mode`/`measure_mode`/`base_frame_grasp`
  到 info.json（可离线回放）；桌面修正分支新增 `tabletop_rpy`（新路径用自己的
  yaw，旧路径仍用 ready rpy）。
- `config/default.yaml`：`grasp.approach_mode/measure_mode/fixed_pitch_rad/
  mask_erode_px/top_band_m/min_cloud_points/fingertip_clearance_m`（默认全旧行为）。
- 离线测试 `tests/test_base_frame_grasp.py`（13 项）：合成 ray-box 渲染 +
  `Log/stop/*` 回放（有 `mask.png` 的目录自动启用）。

合成数据验收（真实 hand_eye.npz + intrinsics.npz + ready 位，80×40×30 mm 方块）：

| reach_xy | 旧路径 xy 误差 | top_down+top_surface | fixed_pitch+top_surface |
|---|---|---|---|
| 0.30 m | 0.9 mm | 0.1 mm | 0.1 mm |
| 0.45 m | 4.8 mm | 1.3 mm | 1.3 mm |
| 0.60 m | 7.5 mm | 1.9 mm | 1.9 mm |

**待办**：§1 现场采数 → 按判读规则决定 T7 是否提前；T3–T8 未动。真机验证
方法：`default.yaml` 设 `approach_mode: top_down` + `measure_mode:
top_surface`，近/中/远各 `--stop`×3，对比 `info.json` 新旧 xy。

---

## 6. 第二阶段实施进度（2026-11-08，H1/H2/G1–G4）

依据两条真实 `--stop` 日志（`20261108-202931`、`20261108-204301`）+ 官方
pinocchio IK 扫描得出的结论：竖直抓取最远约 0.45 m（J4 限位），正确目标是
"张合轴水平、可行范围内最陡"；另发现手眼旋转误差约 2.4–2.8°（两次独立
桌面拟合一致）。**以下全部已实现并有离线测试；所有新开关默认关闭。**

### H2 每帧桌面平面修正 — `base_frame_grasp.py`
- `fit_table_plane_base`：深度帧 RANSAC 桌面（剔物体 mask 并集 + 飞点；
  移植 `backup/pre-purge-20261107:table_segmentation.py:_ransac`），
  基座系内点数 < `plane_correction_min_inliers`（默认 5000）即放弃。
- `apply_plane_correction`：绕**相机光心**旋转 `T_cam2base` 使法向 +Z，
  再把 z 平移到 `table_z_m`；倾角 > `plane_correction_max_tilt_deg`（默认
  5°）不应用并记录原因。修正量写 info.json `plane_correction`。
- 实测桌面同时作为 z 下限来源（`table_plane` 传入 build，替代常量
  `table_z_m`）——修掉 run 202931"目标低于桌面"的问题。
- 真实回放：202931 → 倾角 2.79° / 26.3 万内点；204301 → 2.40° / 27.7 万
  内点，与任务书 §0.3 一致。
- **前提**：H0 确认桌面水平；yaw 分量观测不到 → H1 仍必做。

### G1 `approach_mode: steepest` — 张合轴水平 + 可行范围内最陡
- `_tilted_rotation`：tool-x 在"竖直+物体长轴"平面内倾斜，`tool_y` 恒为
  水平张合轴（|tool_y.z| < 0.01 构造保证），两指尖等高，
  `finger_half_span_m` 补偿在此模式下自然为 0。
- `_solve_steepest`：倾角 0→`steepest_max_tilt_deg`（默认 40）步进
  `steepest_step_deg`（默认 5），先向外倾再向内倾；每级先试"能向外倾"
  的那条轴。近正方形（长/短轴比 <1.3 且长边 <9cm−1.5cm）允许长轴作
  张合轴（`steepest_max_open_m`）。全失败 → `(None,None,info)` +
  `info["rejected"]`，main 打印"物体太远或朝向不利"并 **continue，
  绝不回退到张合轴倾斜姿态**。
- `make_controller_ik_check`：与 `move_to_traj` **同一条单种子链**——
  ready/当前 q → 预抓取 IK →（成功解作种子）→ 中点 IK → 抓取 IK，
  全部收敛且离关节限位 ≥10° 才通过。`scripts/main.py:_ik_chain_for_plan`
  用当前实测 q 作种子（reobserve 后用观察位 q）；离线无臂时用
  `load_robot_model()` 独立建模、ready IK 解作种子。
- z 下限：`实测桌面/常量 + 指尖余量 + fingertip_beyond_tcp_m·|tool_x.z|`
  ——倾斜时最低指尖点抬高钳位。`fingertip_beyond_tcp_m` 默认 0（待 H0
  `--stop` 在已知高度块上确认 gripper_end 对应指尖位置后填写）。
- 离线可达性复现（RS URDF + 官方 solve_ik，测试断言）：
  reach 0.30→0°、0.40→5°、0.50→15°、0.55→20°、0.60→25°、0.65→35°
  （任务书表格 0/0/15/20/30/40——差一个扫描步长量级，因任务书表格用
  多种子扫的而本实现按执行链单种子 + 全关节 10° margin，更保守）。
  近正方形短轴径向 0.50 → 自动换长轴；非正方形短轴径向 0.50/0.65 → 拒绝。

### G2 `reobserve.enabled`（默认关）
- `observe_pose_for`：相机光轴过物体、相机在物体正上方 `cam_dist_m`
  （默认 0.27 m）——注意是 `T_tcp = T_cam_desired @ inv(T_hand_eye)`，
  考虑了光轴相对 tool-x 31.5° 倾角 + ~11 cm 偏置，不是把 TCP 放正上方。
- `predict_pixel` + `reassociate_grasp`：同类别、预测像素最近、<80 px 关
  联第二次检测；观察位 IK 失败/关联丢失 → 打印原因、回退第一次测量。
- `scripts/main.py:_reobserve`（独立函数，离线假相机/假控制器测试覆盖
  调用顺序、关联、两种失败回退）。

### G3 `pregrasp_adjust.enabled`（默认关）
- `_execute_grasp` 到达预抓取位后调用钩子一次：重新检测 + 关联 →
  `measure_top_surface_base` 取 xy（深度无效时 `centroid_to_base_xy`
  用 RGB 质心 + 已知顶高反投影）；只修正 xy、限幅 `max_adjust_m` 15 mm。
  修正量写 info.json `pregrasp_adjust`。

### G4 选择与日志
- `select_grasp_within_reach`：`max_reach_m` 超距剔除（默认 0=不限）；
  近顶置信度（5% 带）内优先近的。
- info.json 新增：`reach_m`、`plane_fit`（法向/倾角/内点/高度）、
  `plane_correction`、`reobserve`、`pregrasp_adjust`、
  `base_frame_grasp.search/tilt_deg/tilt_dir/open_axis/rejected`。

### H1 手眼重标（离线部分完成，实机步骤待做）
- `utils/handeye_verify.py`：`solve_hand_eye_multi`（TSAI/PARK/HORAUD/
  DANIILIDIS 全跑 + 标板基座一致性残差）、`refine_hand_eye`（X 与
  T_board2base 的切空间 GN 重投影精化，鲁棒 clamp 30px——X 在 ±180°
  Rodrigues 奇异附近，全局 rvec 参数化不可用）、`marker_scatter_stats`。
- `scripts/verify_handeye.py`（新）：`--scatter` 标板固定 ≥8 位姿观察
  基座位置散布（验收 max ≤3 mm）；`--table` 当前帧桌面倾角 + 各 reach
  桌面 z（验收 <0.5°、≤3 mm）。
- `collect_handeye_eih.py`：`--poses wide` 新增 33 位姿宽采集组
  （pitch 0.30–1.10 含近竖直、roll ±0.55、yaw ±0.75），legacy 组保留为
  默认。板子换 ChArUco 待操作员打印后做（需先打印标定板）。
- 内参畸变 k1=42 无效问题（T5）仍待：SDK 导出或棋盘重标。

### 待办（硬件侧）
- H0 操作员测量：底座/桌面水平仪、相机到指尖距离、红块尺寸 → 填
  `fingertip_beyond_tcp_m`。
- 真机：`plane_correction`/`approach_mode: steepest`/`measure_mode:
  top_surface` 开启后，reach 0.30/0.40/0.50/0.55 × 两朝向 × 3 次 `--stop`，
  俯视 + 张合轴侧视照片带尺；验收两指尖等高差 ≤3 mm、中心偏差 ≤5 mm。
- H1 实机：`--poses wide` 采 ≥30 样本 → `solve_hand_eye_multi` 对比 →
  `refine_hand_eye` 精化 → `verify_handeye.py` 验收后清
  `hand_eye_compensation_m`。

## 7. 第三阶段：`--teach` 停止位手推示教（2026-11-08，任务书修订版）

**目的**：机械臂按预定姿态停在物体上方（`--stop`），操作员按
**Enter** 后**全关节（默认 6 个）进入 example-10 速度锁重力补偿
手感**，手推指尖对准真实目标；**再按 Enter**（仅在 LOCKED 静止时
接受）→ 冻结并记录教点位姿；Esc 或任一护栏 → 变硬但不记录。
`--teach` 隐含 `--stop`。有 `--teach` 时 Enter 被示教占用，退回
只剩 C/Space。

### 实现结构（纯函数分层 + 现有控制环复用）

- `utils/teach_lock.py`（新，~750 行）：
  - `TeachKinematics`：pinocchio 侧数学（ee 世界系速度 `ee_speed`、
    未缩放重力 `gravity_unscaled`、`fk`），`for_arm(model, n)` 从
    `GraspDriver._model` 构造（**独立 data**，不与 500 Hz 控制线程争用）。
  - `TeachLock`：每拍 `tick(snapshots, now, dt) -> {pos,vel,kp,kd,tau,status}`
    纯数学、**无电机 IO**；UI 线程的 T/Enter/Esc 只是请求位，全部在
    控制线程内消费。
  - 状态机 `OFF → SOFTEN（增益+重力缩放平滑过渡，目标从按下 T 那一刻
    的实测 q 跟随到当前 q）→ ACTIVE（example-10 FOLLOW/LOCKED 迟滞
    + 积分）→ STIFFEN（目标冻结，回到保持增益、积分衰减、重力项回到
    未缩放 g(q)）→ OFF + handover`。过渡时长 = `velocity_lock.transition_duration` = 0.5 s（操作员
    最终确认不改）。按键：**Enter=开始/冻结（LOCKED 才接受）、
    Esc=中止**。
  - `wants_arm`：OFF 但有待消费的 begin 时也返回真 —— 否则会话永远
    无法开始（驱动只在 wants_arm 时路由进来）。
  - masked 关节（`--teach-joints` 未列出）：保持原 hold 增益 + 目标冻结
    在按下 T 时的位置，绝不跟随。
- `drivers/robot/grasp_driver.py`：`attach_teach_lock(session)` +
  `_loop_cb` 分流（session wants_arm → 发 session 指令；否则
  `controller._loop_cb`）。SDO 0x7019 逐关节轮换深度校验在 motors
  支持时自动挂上。STIFFEN 完成 → `take_handover()` 的冻结 q 写入
  `controller._q_target`（无缝交接，无跳变）。**全程零次
  enable/disable/mode_mit。**
- `scripts/main.py`：`--teach`/`--teach-joints` 解析（`--teach` 隐含
  `--stop`）；`_stop_inspection(..., teach_ctx)` 里构建 session；
  T/Enter/Esc/C/Q 按键状态机；屏幕状态行（状态、指尖 z、
  delta_vs_ref、FINGERTIP NEAR TABLE 警告）；`_decompose_teach_delta`
  （基座 xyz + 径向/切向/竖直 + 倾角/张合轴水平/yaw/关节差）、
  `_teach_retreat6d`（沿**教点 tool-x** 退 pregrasp_offset）、
  `_compute_alt_modes`（同快照离线复算 camera_ray/top_down/steepest，
  **仅记录不执行**，alt_modes 的 steepest 用私有 model+data 不与控制
  线程争用）；回到 ready 后 `input()` 收集备注写入 teach.note；
  教点后 wrist 相机补拍 `taught.jpg`。
- `scripts/teach_report.py`（新）：扫 `Log/stop/*/info.json` → CSV
  （每组一行：reach、朝向、模式、倾角、delta 分解、max jump、2s 漂移、
  attempts、aborts、note）。

### §2 护栏（全部 → STIFFEN 锁在最后有效位）

- 反馈校验（`backup/pre-purge-20261107:gravity_comp.py` 规则移植）：
  无反馈 / 角度无效(>±540°或 NaN) / 故障位 /
  全关节逐位冻结 >0.15 s / 单拍跳变 >10° / >10 ms 间隙实测速度
  >45°/s / 轮换 SDO 深度校验不一致（3°）。**任何失败都不更新目标，
  绝不出现 0.0 指令。**（**首拍即无效**时无安全冻结位 → 保持 OFF
  发 OFF 帧，驱动不发送，臂仍由正常控制器保持。）
- 温度：`t_mos ≥70°C` **只警告**（屏幕 TEMP WARN + 终端日志，含实际
  读数；该字段在本机持续 ≥70，疑为不可用字段——电机自身故障仍由
  `status_code` 护栏捕获）。begin 时打印各关节 q/t_mos/status 快照。
- 超速：**任一关节滤波速度 >120°/s 且持续 >50 ms**（示教期手推
  30–60°/s 合法，被动 30°/s 下落判据不适用——2026-11-08 实测该阈值
  导致每次按 Enter 后立刻 abort；120°/s 复用运动保护腕关节判据，
  持续窗滤除编码器毛刺）。
- **只警告不中止**（2026-11-10 真机反馈：多组 IK 测试需要推到极端
  构型，中止型护栏把每次会话打死；屏幕 `!!` 行 + 终端各记一次）：
  接近限位 <5°、指尖低于桌面 -5 mm（<10 mm 仍为接近警告）、
  示教超 120 s、t_mos ≥70°C。中止保留给数据完整性问题：反馈
  校验失败（无反馈/无效角度/故障位/逐位冻结/跳变/间隙超速/SDO
  不一致）、持续超速、控制循环异常。
- 控制循环任何异常 → 记日志 + STIFFEN（无静默 except）。
- J2/J3/J5 kp 始终 ≥8（AGENTS §4，禁用 kp=0 保持）。

### info.json 记录

`teach{q_taught_rad, T_taught, q_stiff_rad, jump_deg, q_stiff_2s_rad,
drift_2s_deg, n_attempts, teach_joints, note}`、`delta{delta_vs_actual,
delta_vs_planned}`（xyz/radial/tangential/vertical mm + tilt/jaw_off_level/
yaw/joint_diff deg）、`alt_modes{camera_ray,top_down,steepest}`、
`teach_aborts[]`、`teach_history[]`（重教覆盖时旧结果入此）、
`retreat6d`（教点 tool-x 后退位）。

### 测试（`tests/test_teach_lock.py`，19 项全过）

- **example-10 逐拍 parity <1e-9**：同一合成 q 序列（静止→推 j1→静止
  →推 j3）同时喂官方 `VelocityLockGravityCompensation._loop_cb` 与
  `TeachLock.tick`，pos/vel/kp/kd/tau 全字段对比（`time.perf_counter`
  打桩保证 dt 一致）。
- SOFTEN kp 单调降、STIFFEN 单调升、重力关节 kp 恒 ≥8。
- 按下 T 首拍目标=实测 q（零跳变）；STIFFEN 全程冻结目标；OFF 后
  `take_handover` == 冻结 q，且 OFF 分支自身也保持冻结位（不随漂移的
  实测走）。
- 每条护栏单测：无反馈（pos=最后有效位，绝非 0.0）、持续超速
  （143°/s 滤波 qd 路径）、57°/s 手推不误报、限位接近（SOFTEN 期
  触发）、指尖过低、超时、注入异常、故障位、温度只警告、首拍故障
  发 OFF 帧不出零位指令。
- masked 关节：保持增益 + 目标冻结。
- 驱动级假件：全程 enable/disable/mode_mit 调用计数为 0（被调用即
  raise）；反馈死亡时最后一帧指令非零。
- Enter 语义：FOLLOW 拒绝 / LOCKED 接受；Esc → aborts 追加、无记录；
  重教 → 旧结果入 `history`（info.json `teach_history`）。
- `_parse_teach_joints`（好/坏输入）、delta 径向分解、教点 tool-x
  退回方向。

**全量 64 tests OK；`scripts/verify_sources.py` exit 0**（
`grasp_driver.py`、`main.py` 已登记 ALLOWED_LOCAL_MODS；两个新文件已
在注释中登记）。

### 实机首次验证（操作员）

1. reach≈0.30 m、较高的抓取位，**手托夹爪**再按 T；
2. 松手感受下沉量，看 `q_taught_2s` 与锁定位差；
3. Enter 变硬，确认无跳动；
4. 通过后再去远处采数。独立支撑始终在位。
