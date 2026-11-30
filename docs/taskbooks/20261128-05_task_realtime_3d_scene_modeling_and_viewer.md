# 任务书 20261128-05（Rev.1）：实时 3D 桌面视觉建模地基与 RViz 风格浏览器查看器（`--scene-3d`）

> **Rev.1 修订说明（编码前升级）**：遵照 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1「先查 `backup/pre-purge-20261107` 再写」原则，实读核验历史视觉包 `backup/pre-purge-20261107:scripts/vision/`（`selfref.py`、`table_segmentation.py`、`depth_metrics.py`、`tracking.py`）后，将其中 4 项久经实机检验的前端算法吸收进本单 `T1~T6`：
> 1. **底边连通域精确夹爪自遮挡**（替代粗暴裁掉画面底部 24% 整条区域，保住双指间与两侧近桌视野）；
> 2. **两遍去物桌面拟合 + MAD 残差动态阈值**（防止桌面满物体或大水瓶拉歪地基平面，噪声地板随实测 `σ` 自适应）；
> 3. **5 帧中值 + `1.4826×MAD` 空桌差分基线 + 平面漂移自动失效（`ref_invalid`）**（抗脉冲、防动桌/动臂后拿旧基线误减）；
> 4. **高度图局部极大值分水岭粘连切分 + `trim_outliers` 去离群 + 跨帧多目标稳定追踪（`O01/O02`）**（紧挨物体自动拆开、3D 标注编号不闪烁）。

---

## 0. 前置信息、架构与语言边界裁决、严禁触碰清单

### 0.1 基本信息与工具链约束

| 项 | 约定 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁使用系统裸 `python3`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 基线 Commit | `b50dbd2`（工作区叠有 `20261128-01..04`、VLM 顾问与 `--chat-ui` 未提交基线；**严禁回滚或覆盖工作区已有改动**） |
| 历史算法真源 Tag | `backup/pre-purge-20261107`（只读 `git show` 核验引用：`scripts/vision/{selfref,table_segmentation,depth_metrics,tracking}.py`） |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |
| 本单定位 | **只读 3D 视觉建模地基与实时 RViz 风格浏览器查看器**——机械臂抬到 `ready` 后即可 360° 实时查看前方去噪点云、精确夹爪抠除、拉平桌面地基、3D 占据/盲区体素、ESDF 切片、稳定编号无监督物体包围盒及机械臂/Gemini 305 防撞盒；**本单严禁修改任何抓取策略、轨迹规划或运动控制逻辑** |

### 0.2 架构分层与语言（C++ vs Python）边界裁决

1. **C++ vs Python 边界裁决（本单 `0` 新增 / `0` 修改 C++）**：
   - 已核验现有 C++ 视觉内核 [vision_cloud_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/vision_cloud_core.hpp#L15-L50)：`flying_pixels`、`fit_table_plane_base`、`mask_cloud_base` 均已由 [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L130-L538) 自动调度（`--cpp-vision` 开启时零改动直接复用 C++ 实现）。
   - 对照 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L58-L73) §3「C++ 准入六条」：
     - 本单为全新 3D 建模与前端查看器首版，算法参数与数据结构处于实机联调演进期（不满足“接口稳定两周”）；
     - 建图运行在独立的**后台容量-1 线程**（`~6~10 Hz`，完全不在 500 Hz 实时环内）；
     - 本机实测（`848×480` 真实深度帧 `20261128-181936`）：下采样 `stride=2` + `8 mm` 体素网格（`~28 万` 格）下，去噪 + 两遍平面校正（缓存复用）+ 向量化投影射线雕刻 + `scipy.ndimage.distance_transform_edt` 3D ESDF + 分水岭/追踪总耗时约 `~16~25 ms`（CPU 纯计算，**零显存占用、零与 YOLO / Ollama VLM 抢占 RTX 4060**）。
   - **裁决**：本单完全在 Python + NumPy/OpenCV/SciPy + 原生 WebGL2 实现，**严禁改动 `cpp_core/**`**，验收门禁包含 `git diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/` 为空断言。

2. **3D 查看器技术路线裁决（零新依赖内置 WebGL2，不装 ROS2 / RViz / Open3D / Viser）**：
   - 本机实测 `rebot` 环境未安装 `ros2`/`rviz2`/`viser`/`open3d`/`meshcat`/`trimesh`，但已验证 [vlm_chat_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_chat_ui.py#L250-L435) 的 `ThreadingHTTPServer(127.0.0.1, port)` 本地浏览器架构零卡顿、不与 OpenCV `imshow` 抢 GUI 线程、不阻塞 500 Hz 实时控制环。
   - **裁决**：采用自包含单页 HTML5 + **原生 WebGL2**（零 CDN、零外部 JS、零新 pip 依赖、100% 离线运行）+ 紧凑二进制流 `/api/scene.bin` 推送点云/体素/ESDF 纹理，开箱即用。

3. **L0~L5 架构分层与登记三件套**：

| 模块/脚本 | 所属层级 | 允许依赖范围 | 同步登记位置 |
|---|---|---|---|
| `utils/scene_3d.py`（新增） | **L3 规划与感知** | L0/L1（`utils/rs_kinematics`）+ L3（`utils/base_frame_grasp`）+ 标准库 / `numpy` / `cv2` / `scipy`；**严禁 import L2/L4** | [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L29)、[test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L23-L26) |
| `utils/scene_3d_ui.py`（新增） | **L4 流程编排** | L3（`utils/scene_3d`）+ 标准库（`http.server` / `threading` / `json` / `struct`）+ `numpy` | [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L30)、[test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L27-L28) |
| `utils/live_ui.py`（修改） | **L4 流程编排** | 已有登记；仅在 `prepare_live_startup` 新增 `parse_scene_3d_config` 校验 | — |
| `scripts/main.py`（修改） | **L4 入口脚本** | 已有白名单；仅加 `--scene-3d` / `--scene-3d-port` 只读挂载 | [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L505) `ALLOWED_LOCAL_MODS` 注释补齐 |
| `config/default.yaml`（修改） | 配置 | 已有白名单；末尾新增默认关闭的 `scene_3d:` 配置段 | [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L239) `ALLOWED_LOCAL_MODS` 注释补齐 |
| `scripts/analysis/scene_3d_offline_viewer.py`（新增） | **L5 离线工具** | 离线回放与 `--selftest`，严禁被 L0~L4 反向 import | [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L39-L59)、[test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37)（`ANALYSIS` + 计数 `16 → 17`） |
| `tests/test_scene_3d.py`（新增） | **L5 离线测试** | 纯离线合成数据 + 真实快照回放（缺失时跳过） | — |

> [!CAUTION]
> **严禁新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`**；所有新增模块必须严格满足 `layer(dst) <= layer(src)`。

### 0.3 严禁触碰清单与默认回退边界

- **严禁触碰清单**：
  1. 严禁修改任何抓取规划、姿态选解、视觉伺服、碰撞门禁或运动执行模块：`utils/grasp_flow.py`、`utils/side_session.py`、`utils/attitude_candidates.py`、`utils/visual_servo.py`、`utils/side_gates.py`、`utils/smooth_motion.py`、`utils/rt_backend.py`、`utils/safe_exit.py`、`utils/estop.py`、`utils/place_plan.py`、`utils/place_flow.py`、`utils/grasp_vlm_advisor.py`、`utils/vlm_chat_ui.py`、`utils/base_frame_grasp.py`、`utils/rs_kinematics/**`、`cpp_core/**`、`drivers/**`。
  2. 严禁修改 `config/default.yaml` 既有生产配置项，尤其是 `yolo.custom_classes`、`grasp_pipeline.grasp.*`、`robot.*`、`vlm_advisor.*`、`pick_and_place.*`。
  3. 严禁删除任何锁定上游文件，严禁豁免 `tests/test_gripper_safety.py` 或 `scripts/verify_sources.py`。
- **默认回退边界与 fail-closed 护栏**：
  1. `config/default.yaml` 中 `scene_3d.enabled` 默认 **`false`**；未传 `--scene-3d` 时，`scripts/main.py` **不导入 `scene_3d_ui`、不启动后台建图线程、不监听任何端口**，主循环性能与行为 100% 逐位不变。
  2. **上电前 fail-closed（exit 2）**：
     - `config/default.yaml` 中 `scene_3d` 任一字段类型非法、NaN/Inf、范围越界或 `bool` 冒充数值 → `prepare_live_startup` 报错 `return None`（`exit 2`，不触碰电机）；
     - 传入 `--scene-3d-port` 但未传 `--scene-3d`，或端口不在 `1024..65535`，或同时开启 `--chat-ui` 与 `--scene-3d` 且两者端口冲突 → `parse_args()` 直接 `parser.error`（`exit 2`）；
     - `--scene-3d` 在上电前启动 `Scene3DServer` 时端口绑定失败（`OSError`）→ 直接 `return 2` 拒绝上电（与 `--chat-ui` [main.py:776-781](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L776-L781) 对齐）。
  3. **运行期 fail-safe（绝不干扰控制安全）**：
     - 3D 建图线程为低优先级守护线程，容量-1 覆盖式投递（满则丢弃旧帧，永不堆积内存）；
     - 单帧深度为空/全零、RANSAC 桌面拟合失败、空桌基线触发 `ref_invalid`、FK 读取异常或客户端断开连接，全部在 worker 内部捕获并写入 `warnings`，**绝不向主线程抛异常、绝不触碰电机指令、绝不影响 500 Hz 环与 `EStop`**；
     - 机械臂进入运动段（`_enter_motion_ui`）或关节实时变动 `max|Δq| > temporal_reset_dq_deg`（默认 `0.3°`）时，自动清空时序中值缓存防止拖影（同时继续以只读方式刷新实时机械臂连杆与相机位姿）。

---

## 一、现状痛点与实测量化依据

基于 2026-11-28 实机 `ready` 快照（`174035`/`175053`/`175338`/`181936`）、双轮水瓶抓空录波复盘与历史视觉包 `backup/pre-purge-20261107:scripts/vision/` 复查，当前缺乏可观测 3D 视觉建模地基存在 6 类硬伤：

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | **桌面“地基”在基座系中稳定倾斜 `4.0°~4.6°`**，桌面物体偏多时单遍 RANSAC 易被大物体拉歪，且单帧深度存在 `2.6 mm` 立体波纹与边缘飞点 | 4 帧实拍 `ready`（`848×480`）：`174035` `3.99°/+12.1mm/RMSE 2.67mm`；`175053` `4.32°/+5.1mm/RMSE 2.59mm`；`175338` `4.62°/+12.2mm/RMSE 2.71mm`；`181936` `4.56°/+15.5mm/RMSE 2.64mm`；[default.yaml:503](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L503) `plane_correction: false`；历史 `table_segmentation.py:101-122` 已验证两遍去物拟合 + MAD 残差质检 | `T1`、`T2` |
| **P2** | **自家黑色夹爪占底边 + 拼桌接缝（`~15 mm`）易污染建图**；若粗暴裁掉底部 24% 整条像素会误切近桌物体，若仅单帧取空桌 P90 无法感知桌/臂漂移 | `T_hand_eye` 光心到 TCP 距 `~153 mm`（夹爪落在 `20~180 mm` 且贴画面底边）；历史 `selfref.py:14-50` `bottom_edge_connected` + `self_calib_acc(max_z_mm=180)` + `dilate=5px` 可只扣爪不伤近桌；`selfref.py:71-168` 5 帧中值+`1.4826×MAD` 与 `ref_invalid` 防漂移误减 | `T1`、`T2`、`T3` |
| **P3** | **只看 YOLO 框顶面 8 mm、无全场景 3D 占据与盲区认知**，两物紧挨时普通连通域粘成一个大块，且跨帧编号跳变闪烁 | `181936` 瓶身 `z=20~120 mm` 有 3,000+ 有效点（切片宽 `57.3~61.3 mm`），现 [base_frame_grasp.py:249-268](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L249-L268) 仅取顶 8 mm；历史 `table_segmentation.py:123-206` 分水岭切分 + `depth_metrics.py:108-118` MAD 去离群 + `tracking.py:6-85` 稳定 ID 追踪可直接迁入 3D 层 | `T2`、`T3` |
| **P4** | **`ready` 远区高物体顶边出画 + 透明水瓶红外穿透无预警**，远距误判水瓶高度与距离导致撞瓶 | `181936` 视锥反算：`r=550 mm` 顶边天花板 `211.3 mm`、`r=600 mm` 仅 `167.3 mm`（210 mm 瓶顶必出画）；`181826` 透明瓶深度穿透测远 `+55 mm`、测矮 `-130 mm`；RGB 底边接地 `(534.6, -248.2, 0.0) mm` 与真实瓶心吻合 `<2 mm` | `T2` |
| **P5** | **缺少机械臂自身 + Gemini 305 实时 3D 空间可视验证**，手眼相对位置与相机碰物风险无法直观核查 | `T_hand_eye` 光心在 TCP 系 `(-106.6, +4.6, +109.1) mm`；`181936` `tilt=40°` 时相机探至 TCP 前方 `+15.1 mm` 并 `0.0 mm` 实撞水瓶；[collision.py:23](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/collision.py#L23) 仍为 `MISSING_GEOMETRY` | `T1`、`T2`、`T3` |
| **P6** | **缺少类 RViz 的实时交互 3D 视图与离线回放工具**，无法直观对比“原始 vs 去噪”、观察 ESDF 避障热力切片与标定自遮挡/空桌 | 本机无 `rviz2`/`viser`/`open3d`；实测 CPU 建图：`10 mm` 体素+投影雕刻+ESDF 合计 `7.2 ms`，`5 mm` 合计 `64.9 ms`，`RobotModel` FK `0.05 ms`，满足浏览器 WebGL2 `6~10 Hz` 实时推流 | `T3`、`T4`、`T5` |

### 系统数据流与 RViz 风格界面示意

```text
  scripts/main.py (--scene-3d, 仅只读投喂)               scripts/analysis/scene_3d_offline_viewer.py
        │ (color, depth_mm, K, T_cam2base, q6, grasps)         │ (读 Log/stop/* 快照或合成数据)
        └───────────────────────┬──────────────────────────────┘
                                ▼
                  ┌──────────────────────────────────────────┐
                  │  L3: utils/scene_3d.py (Scene3DWorker)   │  容量-1 守护线程，零阻主环
                  │  1. SelfMaskTracker      (复用 selfref)  │  0.02~0.18m 底边连通域+膨胀5px，精准扣爪保近桌
                  │  2. DepthTemporalDenoiser                │  5帧有效中值(动>0.3°清空) + flying_pixels
                  │  3. FoundationCalibrator (复用 table_seg)│  两遍去物RANSAC+MAD质检+拉平4.5°
                  │  4. EmptyTableReference  (复用 selfref)  │  5帧中值+1.4826*MAD基线 + ref_invalid漂移失效
                  │  5. VoxelEsdfModeler                     │  8/5/10mm体素 + 射线雕刻(Free/Occ/Unk) + 3D ESDF
                  │  6. Objects + Tracker    (复用 seg+track)│  分水岭粘连切分 + trim_outliers + O01稳ID + 透明/顶切护栏
                  │  7. RobotVisualState                     │  RobotModel FK连杆 + Gemini 305红盒 + 相机视锥
                  └─────────────┬────────────────────────────┘
                                │ Scene3DSnapshot (线程安全只读快照)
                                ▼
                  ┌──────────────────────────────────────────┐
                  │  L4: utils/scene_3d_ui.py                │  ThreadingHTTPServer(127.0.0.1:8766)
                  │  GET  /                                  │  自包含 WebGL2 RViz 三栏查看器（零外部依赖）
                  │  GET  /api/state                         │  JSON: 机械臂/红盒/视锥/稳ID物体表/平面&基线状态
                  │  GET  /api/scene.bin                     │  紧凑二进制: 去噪点云/原始点云/体素/盲区/ESDF切片
                  │  POST /api/options                       │  开关/滑块 + 标定夹爪掩码/5帧空桌地基/微调相机盒
                  └──────────────────────────────────────────┘
```

---

## 二、分项实施规范（`T1..T6`）

### T1：`config/default.yaml` 配置段与 `Scene3DConfig` 严格解析（`~130 行`）

- **改动文件**：
  - [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L973-L991)（末尾追加根级 `scene_3d:` 配置段，默认 `enabled: false`）；
  - 新建 `reference/reBot-DevArm-Grasp/utils/scene_3d.py`（配置数据类与 `parse_scene_3d_config`）。
- **新增根级配置契约（`config/default.yaml`）**：
  ```yaml
  # 实时 3D 桌面视觉建模与浏览器 RViz 查看器（20261128-05 Rev.1；utils/scene_3d.py + scene_3d_ui.py）。
  # 默认关闭，仅显式传入 --scene-3d 时启动只读建模与本地 WebGL2 查看器，零改动既有抓取/控制链。
  scene_3d:
    enabled: false
    host: "127.0.0.1"
    port: 8766
    target_hz: 8.0                    # 后台建图最大刷新率 (Hz)，避免抢占主预览线程
    depth_stride: 2                   # 848x480 下采样步长（2 -> 424x240，~2mm 间距、4x 提速）
    min_depth_m: 0.14                 # 低于 Gemini 305 近距盲区剔除（用于前景建图）
    max_depth_m: 0.95                 # 超过桌面有效深度剔除
    temporal_window: 5                # 静止多帧时序中值帧数（1 = 关闭时序滤波）
    temporal_reset_dq_deg: 0.30       # 关节变化超阈值自动清空时序缓冲防拖影
    flying_pixel_filter: true         # 复用 base_frame_grasp.flying_pixels 剔除边缘飞点
    # 精确夹爪自遮挡（复用 backup/pre-purge-20261107:scripts/vision/selfref.py）
    self_mask_enabled: true           # 开启底边连通域自遮挡（只扣自家夹爪，不伤两侧近桌）
    self_mask_max_z_m: 0.180          # 距镜头 <180mm 且贴底边判为自家夹爪（在 min_depth_m 截断前提取）
    self_mask_dilate_px: 5            # 夹爪掩码膨胀像素（吞掉边缘飞点光晕）
    gripper_mask_bottom_frac: 0.0     # 备用固定底边裁切比例（默认 0.0 关闭；可按需调 0.20 对比）
    # 两遍去物桌面拉平与 MAD 噪声自检（复用 table_segmentation.py + base_frame_grasp.py）
    plane_correction_enabled: true    # 自动拟合桌面并校正 T_cam2base 消 4~5° 倾斜
    plane_refit_exclude_objects: true # 第二遍排除明显高出初拟平面的物体点后再重拟桌面
    plane_max_tilt_deg: 8.0           # 覆盖实测 4.0~4.6° 桌面倾斜，留余量且防误拟合竖墙
    plane_refit_every_n: 5            # 静止位每 N 帧重拟合一次平面（动后首帧必重拟合）
    plane_inlier_tol_m: 0.005         # RANSAC 桌面内点容差 5mm
    plane_min_inliers: 1500           # stride=2 下 424x240 约 30k 桌面点，1500 留足裕度
    plane_max_sigma_mm: 8.0           # 桌面 MAD 残差上限（超则降级并告警，实测 ready 约 2.1mm）
    height_resid_mult: 3.0            # 实体动态起报高度 = max(object_min_height_m, 3*plane_sigma)
    # 5 帧中值+MAD 空桌差分基线与漂移失效（复用 selfref.py）
    ref_frames: 5                     # 空桌标定采样帧数（中值 + 1.4826*MAD）
    ref_diff_min_m: 0.009             # 空桌差分最小高差 9mm
    ref_diff_sigma_mult: 3.0          # 逐格噪声自适应倍率 max(9mm, 3*sigma)
    ref_invalid_normal_deg: 6.0       # 桌平面法向漂移 >6° 自动作废旧空桌基线
    ref_invalid_offset_m: 0.025       # 桌平面截距漂移 >25mm 自动作废旧空桌基线
    # 3D 体素、ESDF 与无监督物体切分/追踪（复用 table_segmentation.py + depth_metrics.py + tracking.py）
    workspace_x_m: [0.18, 0.74]       # 3D 建模工作区 X 范围 (base_link, m)
    workspace_y_m: [-0.46, 0.28]      # 3D 建模工作区 Y 范围 (base_link, m)
    workspace_z_m: [-0.01, 0.35]      # 3D 建模工作区 Z 范围 (m)
    voxel_size_m: 0.008               # 体素分辨率 (m)：0.008=8mm 默认实时，支持 UI 切 0.005/0.010
    object_min_height_m: 0.009        # 高于地基超过 9mm 视为桌面实体
    object_min_voxels: 6              # 过滤零星孤立噪点体素
    watershed_split: true             # 高度图局部极大值分水岭切分紧挨粘连物体
    watershed_min_peak_dist_m: 0.025  # 分水岭两峰最小中心距 25mm（防止单物体平顶过切）
    track_enabled: true               # 跨帧 IoU+质心稳定追踪（输出稳定 O01/O02 编号）
    top_clip_margin_px: 16            # 物体像素触及画面顶边 <=16px 时标 TOP_CLIPPED
    transparent_depth_gap_m: 0.025    # RGB 底边接地距比深度最近点近 >25mm 触发透明柱体护栏
    esdf_slice_z_m: 0.060             # 默认 ESDF 水平热力切片高度 (m)
    max_render_points: 24000          # 推送前端最大彩色点云数（超则均匀抽稀保 60FPS）
    camera_box_tcp:                   # Gemini 305 + 支架初始防撞包络盒（TCP 系，可在 3D UI 实时微调）
      size_m: [0.045, 0.098, 0.042]   # [沿tool_x厚, 沿tool_y宽, 沿tool_z高] 含支架与保护余量
      center_offset_from_cam_m: [-0.008, 0.0, 0.004]  # 相对 T_hand_eye 光心的盒心偏置 (m)
  ```
- **解析器契约**：
  - `parse_scene_3d_config(cfg: Optional[dict[str, Any]]) -> Scene3DConfig`：参考 [grasp_vlm_advisor.py:104-184](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_vlm_advisor.py#L104-L184) 的 `_cfg_bool`/`_cfg_num`/`_cfg_str` 严校验风格；缺省段返回合法默认 `Scene3DConfig(enabled=False)`；任何字段非法（含 `bool` 混入数值、`lo >= hi`、`voxel_size_m` 不在 `[0.003, 0.05]`、`port` 不在 `1024..65535`、`self_mask_max_z_m` 不在 `[0.05, 0.40]`、`self_mask_dilate_px` 不在 `[0, 30]`、`gripper_mask_bottom_frac` 不在 `[0.0, 0.45]`、`ref_frames < 1`、`watershed_min_peak_dist_m <= 0`、`camera_box_tcp.size_m` 非 3 正数）立刻抛 `ValueError`（上电前 fail-closed）。

---

### T2：`utils/scene_3d.py`（L3）去噪、精确自遮挡、两遍拉平、5 帧空桌基线、3D 体素/ESDF 与稳 ID 追踪内核（`~540 行`）

所有核心数值逻辑均做成**纯函数/无 IO 类**，便于离线单测、回放与后续直接复用给阶段 2 轨迹规划：

1. **精确底边连通域夹爪自遮挡（`SelfMaskTracker`，复用 `backup/pre-purge-20261107:scripts/vision/selfref.py:14-50`）**：
   - 移植 `bottom_edge_connected(mask, rows=2)`、`self_calib_acc(acc, depth_mm, valid_raw, max_z_mm)`、`finish_self_mask(union, dilate_px)`；
   - **关键防坑**：提取近距夹爪必须在 `min_depth_m`（`140 mm`）截断**之前**，对原始下采样深度 `(depth_mm > 20) & (depth_mm < self_mask_max_z_m * 1000)` 判定近距连通块（因为 Gemini 305 到夹爪根部仅 `110~175 mm`，若先裁 `<140 mm` 会漏掉主体及其 `5 px` 边缘飞点光晕！）；
   - **两种工作模式**：
     - 实时自适应模式（默认）：每帧用 `bottom_edge_connected` + 膨胀 `self_mask_dilate_px`（5 px）自动抠出贴底近距夹爪，**完整保留双指中间夹缝与左右两侧近桌视野**；
     - 一键标定累积模式（前端按钮触发，收集 `5` 帧并集并 `finish_self_mask` 固化，适合夹爪开合稳定时零抖动扣爪，可随时一键清除）；
   - 若用户手动把 `gripper_mask_bottom_frac > 0`，再叠加底边比例裁切作为对比/兜底。

2. **多帧时序中值去噪 + 边缘飞点剔除（`DepthTemporalDenoiser`）**：
   - `push(depth_mm, q6=None, *, self_mask=None, enable_temporal=True, enable_flying=True) -> tuple[np.ndarray, np.ndarray, dict]`：
     - 输入原始 `uint16/float32` 深度图（按 `depth_stride` 下采样，同时按 `1/stride` 同步缩放内参 `K_s`）；
     - 若 `q6` 与上一帧 `max|Δq| > temporal_reset_dq_deg` 或分辨率变化，自动清空历史环缓（防运动拖影）；
     - 环缓长度 `<= temporal_window`（默认 `5`）；对每个像素仅在**有效深度 `(min_depth_m*1000 < d < max_depth_m*1000)`** 上求中值（避免 0 洞拉低真实深度，有效帧 `< ceil(n/2)` 置 0）；
     - 复用 [base_frame_grasp.py:130](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L130) `flying_pixels()`（自动继承 C++ `vision_cloud_core` 加速）并应用 `~self_mask` 生成干净掩码 `valid_clean`；
     - 同时返回**未去噪原始有效深度**与**去噪后深度**及 `raw_valid_count / denoised_valid_count / flying_removed / self_mask_px / buffer_fill`。

3. **两遍去物桌面地基拉平 + MAD 残差质检（`DesktopFoundationCalibrator`，复用 `base_frame_grasp.py` + `table_segmentation.py:82-122` + `depth_metrics.py:108-112`）**：
   - 移植 `mad_sigma(x) -> (med, 1.4826 * median(|x - med|))`；
   - 第一遍：调用 [base_frame_grasp.py:458](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L458) `fit_table_plane_base()`（输入已剔除 `self_mask` 的干净基座系点云）；
   - **第二遍去物重拟（`plane_refit_exclude_objects=True`）**：参考 `table_segmentation.py:101-108`，用第一遍平面计算每点有符号高度 `h1`，丢弃明显高出初拟桌面的前景点（`h1 >= 2 * plane_inlier_tol_m`），若剩余桌面点数 `>= plane_min_inliers` 则再调 `fit_table_plane_base()` 精拟合——避免桌上一排木块或立放水瓶拉歪桌面倾角；
   - **MAD 残差质检 + 动态前景地板**：对最终桌面内点残差计算 `resid_sigma_m`（`1.4826×MAD`）与 `rmse_mm`、`p95_mm`；若 `resid_sigma_mm > plane_max_sigma_mm`（默认 `8.0 mm`）则判定 `plane_ok=False` 并保守沿用上一有效平面或原始 `T_cam2base`（写 `warnings`）；动态前景起报高度为 `eff_min_h = max(cfg.object_min_height_m, cfg.height_resid_mult * resid_sigma_m)`；
   - 复用 [base_frame_grasp.py:541](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L541) `apply_plane_correction(T_cam2base, plane, table_z_m=0.0, max_tilt_deg=cfg.plane_max_tilt_deg)` 拉正 `4.0°~4.6°` 桌面至 `z = 0`。

4. **5 帧中值 + MAD 空桌差分基线与漂移自动失效（`EmptyTableReference`，复用 `selfref.py:71-168`）**：
   - 将 `RefRecorder`、`ref_invalid`、`changed_by_ref` 迁移至**基座系工作区 2D 网格 `(nx, ny)`**（与 `voxel_size_m` 对齐）：
     - **采集（`start_capture()` → `add_frame(height_grid, plane_base)`）**：连续收满 `ref_frames`（默认 `5`）帧有效桌面高程网格后，逐格计算有效值的 `median_z[nx, ny]` 与 `sigma_z[nx, ny] = 1.4826 * MAD`，并绑定记录当时的未校正基座系桌面平面 `(ref_n, ref_d)`；状态机为 `off → collecting (k/5) → active → invalidated`；
     - **漂移自动失效（`check_valid(plane_base)`）**：每帧对比当前拟合的基座系桌面法向夹角与截距偏移，若 `angle(n, ref_n) > ref_invalid_normal_deg`（`6°`）或 `|d - ref_d| > ref_invalid_offset_m`（`25 mm`），自动转 `invalidated` 并向 UI 告警（单帧无平面时不误作废，遵循 `selfref.py:134-138` 原则）；
     - **逐格差分判定（`foreground_height_delta(z, ix, iy)`）**：复用 `changed_by_ref` 公式，阈值 `thr = max(ref_diff_min_m, ref_diff_sigma_mult * sigma_z)`，仅当 `z - median_z > thr`（或该格无空桌参考且 `z >= eff_min_h`）才判为桌面新物体——既彻底抹掉 `~15 mm` 拼桌缝/固定边缘台阶，又对不同噪声区自适应。

5. **3D 体素占据 + 向量化投影射线雕刻 + 3D ESDF（`build_voxel_esdf`）**：
   - 在工作区 `[x0, x1] × [y0, y1] × [z0, z1]` 按 `voxel_size_m` 建 3D 三态体素网格：
     - `OCCUPIED`（`code=2`）：所有满足前景判定（`eff_min_h` 或 `EmptyTableReference` 差分通过）的去噪点落入体素，经 3D 孤立点过滤（6 邻域至少 1 邻或所属簇 `>= object_min_voxels`）去毛刺，并保留每个占据体素的均值 RGB 颜色；
     - **向量化投影射线雕刻**：将工作区体素中心一次性投影到校正后相机系 `(u, v, z_c)`，与去噪深度图 `d_obs(u, v)` 对比：`z_c < d_obs - voxel_size_m` 标 **`FREE`（`code=1`）**，`z_c > d_obs + voxel_size_m` 且对应像素属前景物体标 **`UNKNOWN`（`code=3`，物体背面不可见阴影盲区）**；
     - **3D ESDF 距离场**：用 `scipy.ndimage.distance_transform_edt(~(occ | unk_as_obs)) * voxel_size_m` 计算全空间每格到最近实体/盲区的精确欧氏距离（米），并切片输出指定高度 `esdf_slice_z_m` 的 2D 距离矩阵 `esdf_slice[nx, ny]`。

6. **无监督 3D 物体切分（分水岭 + MAD 去离群）+ 跨帧稳 ID 追踪 + 顶切/透明护栏（`extract_3d_objects` + `Object3DTracker`）**：
   - **粘连切分（复用 `table_segmentation.py:123-206`）**：在 2D 工作区占据高度图 `max_z[nx, ny]` 上先经 2D 连通域提取粗簇；当 `watershed_split=True` 且某粗簇跨度明显大于 `2 * watershed_min_peak_dist_m` 时，执行高斯平滑 → 局部极大值寻峰（`_peaks`，最小峰距 `round(watershed_min_peak_dist_m / voxel_size_m)` 格）→ 高度多峰模式检测（`_height_modes`）→ `cv2.watershed` 切分紧挨物体；若切分后某块过小则回退不拆，同时记录 `multi_suspect` 标记；
   - **稳健高度/尺寸测算（复用 `depth_metrics.py:113-118`）**：对每个 3D 簇的 `z`（及 20 mm 高度切片宽）调用 `trim_outliers(z, mult=2.5, min_width=0.008)` 剔除顶角毛刺后输出 `center_xyz_m`、`min_xyz_m`、`max_xyz_m`、`size_wlh_m`、`n_voxels`、`height_profile`；
   - **跨帧稳 ID 追踪（`Object3DTracker`，复用 `tracking.py:6-85`）**：将 2D bbox `IoU + 质心距` 贪心匹配迁至基座系 XY 包围盒（`iou_thr=0.25`、`max_centroid_dist_m=0.06`、`max_missed=8`、`confirm_m=6`、`confirm_n=4`），输出稳定编号 `O01 / O02 / ...` 与 `confirmed` 标志（关闭 `track_enabled` 时退回单帧按面积排序编号）；
   - **`top_clipped` 顶边出画与透明水瓶接地护栏**：
     - 反投影物体体素至图像，若最小 `v <= top_clip_margin_px` 标 `top_clipped=True`（前端绘制橙色虚线帽）；
     - 若主循环只读传入 `last_grasps`，按 3D 质心距离附注语义类名；对带 RGB `mask` 目标计算底边（`v = p98`）射线与校正桌面 `z=0` 交点 `p_ground` 与底宽 `w_rgb`，当深度前表面比 `p_ground` 远超 `transparent_depth_gap_m`（25 mm）时标 `transparent_suspect=True` 并附加青色保守防撞圆柱 `ground_cylinder = (cx, cy, radius, est_height)`。

7. **机械臂连杆 + Gemini 305 防撞盒 + 相机视锥（`build_robot_visual_state`）**：
   - 复用 [utils/rs_kinematics/model.py:111-181](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/model.py#L111-L181) `RobotModel`（进程内懒加载单例，仅 Pinocchio FK，**绝不触碰 `controller._data`**）：
     - 输出 `base_link → link1..link6 → gripper_end` 链式关节坐标与双指尖坐标；
     - 结合 `T_hand_eye` 与 `camera_box_tcp`（支持 UI 实时微调偏置）计算 **Gemini 305 红色半透明防撞盒 8 顶点**；
     - 计算相机 4 条视锥射线及 `r=0.55m / 0.60m` 画面顶边可见天花板高度统计。

8. **后台容量-1 异步建图线程（`Scene3DWorker`）**：
   - 对齐 `VlmAdvisorWorker` / `_LiveInferWorker` 模式：
     - `submit(color_bgr, depth_mm, K, T_cam2base, q6, grasps=None, *, T_hand_eye=None)`：节流 + 覆盖式单槽，永不阻塞；
     - `get_latest() -> Optional[Scene3DSnapshot]`：O(1) 返回不可变快照；
     - `update_options(patch: dict)`：线程安全更新开关/滑块/相机盒偏置；
     - `request_self_mask_calib()` / `clear_self_mask()` / `request_empty_table_calib()` / `clear_empty_table()` / `quiesce()` / `resume()` / `close()`。

---

### T3：`utils/scene_3d_ui.py`（L4）零依赖 WebGL2 RViz 风格浏览器查看器服务（`~440 行`）

- **服务端设计（`Scene3DServer`）**：
  - 复用 [vlm_chat_ui.py:250-435](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/vlm_chat_ui.py#L250-L435) 的 `ThreadingHTTPServer` + `daemon=True` 架构，仅监听 `127.0.0.1:<port>`（默认 `8766`）；
  - **接口契约**：
    - `GET /`：返回单页自包含 RViz 风格暗色工程界面 HTML + 原生 WebGL2 渲染器（零外部资源、零 CDN）；
    - `GET /api/state`：返回轻量化 JSON（`seq`、`fps`、`latency_ms`、平面统计 `raw_tilt_deg / corrected_tilt_deg / rmse_mm / resid_sigma_mm / n_inliers / plane_ok / refit_two_pass`、空桌基线状态 `ref_state: off|collecting|active|invalidated` 与 `ref_progress`、自遮挡统计 `self_mask_px / self_calibrated`、去噪统计 `buffer_fill / flying_removed`、机械臂连杆 `robot_links`、指尖 `fingers`、Gemini 305 8 顶点盒 `camera_box`、视锥 `frustum`、稳定编号物体表 `objects`（含 `id="O01"`、`confirmed`、`multi_suspect`、`top_clipped`、`transparent_suspect`）、当前 `options`、`warnings`）；
    - `GET /api/scene.bin`：紧凑小端二进制帧（固定 40 字节头 + 按顺序打包的 `Float32` 块：`denoised_xyzrgb`、`raw_xyzrgb`、`occ_voxel_xyzrgb`、`unk_voxel_xyz`、`esdf_slice_u8` 及其工作区边界），单帧 `<250 KB`，浏览器 `Float32Array` 零拷贝上传 WebGL2 VBO；
    - `POST /api/options`：实时下发开关/滑块更改（`show_raw` / `enable_temporal` / `enable_flying` / `self_mask_enabled` / `enable_plane_correction` / `plane_refit_exclude_objects` / `watershed_split` / `track_enabled` / `voxel_size_m` / `esdf_slice_z_m` / `camera_box_tcp`）或触发 `action: "calib_self_mask" | "clear_self_mask" | "calib_empty_table" | "clear_empty_table"`，合法返回 `200`，非法返回 `400`。
- **前端 WebGL2 渲染能力（RViz 风格三栏布局）**：
  - **左侧 Displays 面板（一键勾选图层）**：
    - `☑ 坐标轴 & 10cm 校准桌面网格`、`☑ 机械臂连杆与夹爪`、`☑ Gemini 305 红盒 & 相机视锥`、`☑ 去噪彩色点云`、`☐ 原始未去噪点云（对比）`、`☑ 3D 占据体素`、`☐ 背面阴影盲区 (UNKNOWN)`、`☑ 3D 物体包围盒 + 稳 ID 标注`、`☐ ESDF 距离热力切片`；
  - **中间 3D WebGL2 视口**：
    - 左键轨道旋转、右键平移、滚轮缩放；4 个预设视角（`斜俯视 / 顶视 / 侧视 / 跟随腕部相机视角`）；
    - 线框包围盒按状态着色（普通绿色 / `top_clipped` 橙色虚线帽 / 透明接地圆柱青色 / `multi_suspect` 黄色角标）、ESDF 纹理平面（红 `<2 cm` → 黄 `2~6 cm` → 绿 `>10 cm`）、Canvas 2D 浮层投影稳定编号 `O01` 与 `W×L×H mm`；顶部状态条在 `ref_state=invalidated` 时以醒目黄色提示“桌/臂漂移，空桌基线已自动失效”；
  - **右侧 视觉处理控制 & 仪表盘**：
    - 实时开关：5 帧时序中值去噪、飞点剔除、底边连通域夹爪自遮挡、两遍去物桌面拉平、分水岭粘连切分、跨帧稳 ID 追踪、体素分辨率（`5 / 8 / 10 mm`）、ESDF 切片高度滑块（`0..250 mm`）；
    - 两组一键标定按钮：`标定夹爪掩码 / 清除` 与 `标定 5 帧空桌地基 / 清除`（显示采集进度 `3/5` 与生效/失效态）；
    - **Gemini 305 盒子微调折叠区**（`size x/y/z` + `offset x/y/z` + 一键复制 YAML 片段）；
    - 实时性能与地基体检栏（建图耗时 ms、桌面倾角修正前/后、RMSE & MAD `σ` mm、夹爪掩码像素数、飞点剔除数、稳定物体清单）。

---

### T4：`utils/live_ui.py` 与 `scripts/main.py` 只读挂载（`~95 行`）

- **改动位置 1：[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L604-L618)（CLI 参数）**：
  - 新增 `--scene-3d`（`action="store_true"`）与 `--scene-3d-port`（`type=int, default=None`，范围 `1024..65535`，默认 `8766`）；
  - 在 [`_apply_launch_profile`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L338-L355) 新增 fail-closed 校验：
    - `--scene-3d-port` 必须搭配 `--scene-3d`；
    - 端口范围必须在 `1024..65535`；
    - 若同时传 `--chat-ui` 与 `--scene-3d` 且解析后端口相同 → `parser.error`（`exit 2`）。
- **改动位置 2：[utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L929-L970)（`prepare_live_startup`）**：
  - 仿照 `vlm_cfg` 的解析模式，**始终**调用 `parse_scene_3d_config(cfg)`（非法 `scene_3d` 配置在上电前即打印错误并 `return None`），并在返回字典中附加 `"scene_3d_cfg": scene_3d_cfg`（向后兼容旧调用方使用 `.get("scene_3d_cfg")`）。
- **改动位置 3：[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L772-L795), [L1076-L1099](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1076-L1099), [L1760-L1835](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1760-L1835), [L2143-L2155](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2143-L2155)**：
  - 仅当 `args.scene_3d` 或 `scene_3d_cfg.enabled` 为真时，**在上电前**构造 `Scene3DWorker` 与 `Scene3DServer` 并启动监听（端口冲突直接 `return 2` 拒绝上电），打印 `[Scene3D] 实时 3D 建模查看器已启动: http://127.0.0.1:<port>`；
  - 主预览循环内（`if scene_3d_worker is not None and not frozen:`）：只读读取 `q_meas = _read_arm_joint_positions(controller)` 与 `T_cb = _cam_to_base(T_hand_eye, grasp_driver, cfg)`，投递给 `scene_3d_worker.submit(color_bgr, depth_mm, K, T_cb, q_meas, grasps=last_grasps, T_hand_eye=T_hand_eye)`（内部自带节流，零阻塞）；
  - `_enter_motion_ui` 暂停深度帧融合（只清时序缓存防拖影）、`_leave_motion_ui` 恢复；`finally:` 块可靠调用 `scene_3d_server.close()` 与 `scene_3d_worker.close()`。
  - **绝对零触碰 `_run_single_grasp_round`、抓取位姿计算、视觉伺服与任何电机指令路径。**

---

### T5：`scripts/analysis/scene_3d_offline_viewer.py`（L5）离线快照 3D 回放与 `--selftest`（`~135 行`）

- 严格遵守 [test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L61-L65) 的路径深度约定（`Path(__file__).resolve().parents[2]` 定位 `reference/reBot-DevArm-Grasp`）。
- 支持两种模式（均**零真机、零电机、零相机依赖**）：
  1. **真实快照 3D 交互回放**：
     ```bash
     /home/knox/miniforge3/envs/rebot/bin/python scripts/analysis/scene_3d_offline_viewer.py \
       --snapshot Log/stop/20261128-181936_light_blue_coffee_cup --port 8766
     ```
     读取 `info.json`（`K`、`T_cam2base`、`T_hand_eye`、`ready_observation.q_deg`）、`depth_mm.png`、`snapshot.png`（及可选 `mask.png`），直接喂给 `Scene3DWorker` + `Scene3DServer` 启动本地 RViz 浏览器界面，支持实时开关去噪/拉平/分水岭/夹爪掩码/ESDF 切片、查看水瓶+三方块的 3D 建模结果。
  2. **`--selftest` 离线自检门禁**：
     构造合成倾斜 `4.5°` 桌面 + 底部贴边近距夹爪（`130 mm`）+ 紧挨双木块（间距 `8 mm`）+ 独立高圆柱（`Ø64×210 mm`）+ 人工飞点，启动临时随机端口 `Scene3DServer`，断言：① `SelfMaskTracker` 精准扣掉夹爪而保留底边两侧与夹缝桌面；② 两遍去物平面拉平后倾角 `< 0.5°`、MAD `σ < 2.0 mm`；③ 分水岭切分将紧挨双块拆为 2 块（共检出 3 个 3D 物体且尺寸准确）；④ `GET /`、`GET /api/state`、`GET /api/scene.bin`、`POST /api/options` 全返回 `200` 且二进制头校验通过；⑤ 干净退出返回码 `0`。

---

### T6：全套离线单测（`tests/test_scene_3d.py`）与登记三件套（`~330 行`）

- **新增 `tests/test_scene_3d.py`（12 项纯离线测试，零硬件依赖）**：
  1. `test_config_parse_valid_and_fail_closed`：合法默认、缺省段、`bool` 陷阱、越界体素/端口/自遮挡/空桌帧数均抛 `ValueError`；
  2. `test_self_mask_bottom_connected_preserves_finger_gap`：合成底边双指尖（`130 mm`）+ 指缝内近桌桌面（`450 mm`）+ 两侧近桌物体，验证 `SelfMaskTracker` 精准遮掉双指及 `5 px` 光晕、**不误杀指缝与两侧桌面**；
  3. `test_temporal_median_denoiser_and_motion_reset`：5 帧含脉冲噪点与 0 洞深度图经中值滤波误差显著下降；关节动 `0.5° > 0.3°` 自动清空缓冲防拖影；
  4. `test_two_pass_table_leveling_resists_tall_objects`：合成 `4.5°` 倾斜桌面叠加占视野 30% 的高物体，验证两遍去物拟合拉平后倾角 `< 0.5°`、MAD `σ < 2.0 mm`，且 `plane_max_sigma_mm` 噪声超限时安全降级；
  5. `test_empty_table_5frame_mad_and_drift_invalidation`：5 帧含脉冲噪点的空桌（带 `14 mm` 拼桌缝）经 `EmptyTableReference` 计算中值+MAD 基线后，拼桌缝不再误检为物体；当模拟桌面倾角漂移 `8° > 6°` 或截距漂移 `35 mm > 25 mm` 时自动置 `ref_state="invalidated"`，单帧丢平面不误作废；
  6. `test_voxel_ray_carving_and_esdf_values`：合成高块在视野前方 → 前方体素标 `FREE`、表面标 `OCCUPIED`、背后阴影标 `UNKNOWN`，ESDF 在障碍表面为 `0`、远离障碍线性递增；
  7. `test_watershed_splits_touching_objects_and_trim_outliers`：两块相距仅 `1` 个体素的紧挨方块经 `watershed_split=True` 拆为 2 个独立物体；顶角叠加单点高毛刺经 `trim_outliers` 后高度测量误差 `< 10 mm`；
  8. `test_object_3d_tracker_stable_ids_and_missed_tolerance`：连续 8 帧轻微抖动物体（中间随机丢 1 帧）保持稳定 `O01 / O02` 编号且 `confirmed=True`，不发生编号乱跳；
  9. `test_top_clip_and_transparent_grounding_guard`：验证贴顶像素触发 `top_clipped=True`、模拟红外穿透 `+55 mm` 时底边接地护栏触发 `transparent_suspect=True` 并生成保守防撞圆柱；
  10. `test_robot_visual_state_and_camera_box`：用真实 RS URDF `RobotModel` 验证 `ready` 构型下连杆位置、Gemini 305 盒心与 `T_hand_eye` 对齐、且可响应 UI 微调偏置；
  11. `test_scene_3d_http_server_loopback_and_cli_conflicts`：启动 `Scene3DServer(port=0)` 实测 `GET /`、`GET /api/state`、`GET /api/scene.bin`、`POST /api/options`（含 `calib_self_mask` / `calib_empty_table` 动作与非法参数 `400`）及 `close()` 无残留线程；同时覆盖 `main.py::parse_args` 默认关闭、`--scene-3d-port` 单独传入与端口冲突 `SystemExit(2)`；
  12. `test_real_181936_snapshot_replay_if_present`：若本机存在 `Log/stop/20261128-181936_light_blue_coffee_cup/depth_mm.png`，跑一遍完整建模断言拉平倾角 `< 0.5°`、检出含水瓶（`H > 120 mm`）在内的多个 3D 物体且单帧建图 `< 150 ms`（日志缺失时 `skipTest`，保证 CI 零外依）。
- **必须同步更新的登记三件套**：
  1. [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L29-L30)：L3 追加 `scene_3d`、L4 追加 `scene_3d_ui`；
  2. [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L23-L28)：`LAYER_MODULES[3]` 加 `"scene_3d"`，`LAYER_MODULES[4]` 加 `"scene_3d_ui"`（严禁加 `FROZEN_EXCEPTIONS`）；
  3. [reference/reBot-DevArm-Grasp/scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L39-L59) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L30-L37)、[L154-L156](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L154-L156)：`ANALYSIS` 追加 `"scene_3d_offline_viewer.py"`，计数 `16 → 17`；
  4. [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L239) 与 [L505](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L505)：在 `ALLOWED_LOCAL_MODS` 的 `config/default.yaml` 与 `scripts/main.py` 注释块补齐 `20261128-05 Rev.1` 变更说明与护栏。

---

## 三、验收门禁、分阶段灰度与交付复用清单

### 3.1 离线自动化门禁（零真机依赖，全部退出码 `0` 才可交付）

```bash
cd /mnt/rebot/rebotRS

# 1. 语法编译检查
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/utils/scene_3d.py \
  reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py \
  reference/reBot-DevArm-Grasp/utils/live_ui.py \
  reference/reBot-DevArm-Grasp/scripts/main.py \
  reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py \
  tests/test_scene_3d.py

# 2. L0~L5 架构分层与 scripts/ 布局门禁
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests/test_layering.py tests/test_scripts_layout.py

# 3. 上游 10 仓库逐字节完整性校验
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 4. 离线 3D 建模端到端自检
(cd reference/reBot-DevArm-Grasp && \
  /home/knox/miniforge3/envs/rebot/bin/python scripts/analysis/scene_3d_offline_viewer.py --selftest)

# 5. 定向回归测试（新增单测 + CLI/融合启动/VLM/夹爪安全契约）
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  tests/test_scene_3d.py \
  tests/test_fused_launch.py \
  tests/test_vlm_advisor.py \
  tests/test_gripper_safety.py

# 6. 全量离线测试回归
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/

# 7. 0 C++ 改动硬断言（输出必须为空）
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS \
  diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/
```

必过断言：
- `test_layering.py` 与 `test_scripts_layout.py` 全绿，且 `FROZEN_EXCEPTIONS` 无新增；
- `verify_sources.py` 退出码 `0`；
- `scene_3d_offline_viewer.py --selftest` 退出码 `0`；
- 定向与全量 `pytest tests/` 0 failed；
- `cpp_core/`、既有抓取规划/控制模块零变动。

### 3.2 分阶段实机只读灰度验证（Stage A → B → C）

| 阶段 | 启动命令与现场条件 | 验收判据 |
|---|---|---|
| **Stage A（零上电离线回放）** | `cd reference/reBot-DevArm-Grasp && /home/knox/miniforge3/envs/rebot/bin/python scripts/analysis/scene_3d_offline_viewer.py --snapshot Log/stop/20261128-181936_light_blue_coffee_cup` | 浏览器打开 `http://127.0.0.1:8766` 丝滑 360° 旋转：能清晰看到拉平后的桌面（倾角 `4.56° → <0.3°`）、夹爪已被精准扣净且近桌完整、水瓶+三方块稳定编号 3D 点云与体素、背面阴影盲区、ESDF 切片及机械臂与 Gemini 305 红盒 |
| **Stage B（真机只读 `ready` 实时建模，不下发抓取）** | 有支撑正常启动：`cd reference/reBot-DevArm-Grasp && /home/knox/miniforge3/envs/rebot/bin/python scripts/main.py --scene-3d`（**不按 G**，仅停在 `ready` 与 `Free-J1` 转底座观察） | ① 机械臂抬到 `ready` 后浏览器实时刷新 `≥5 Hz`、主预览窗不掉帧；② 一键切换“原始 vs 去噪”肉眼可见噪点/飞点显著减少；③ 一键“标定夹爪掩码”与“5 帧空桌地基”后，拼桌缝不再误报且夹爪间近桌无误删；④ 紧挨放两块木块可被分水岭拆为独立稳 ID `O01/O02`（不闪烁），放 550 ml 透明水瓶触发接地柱体、远区触发 `TOP_CLIPPED`；⑤ 手动轻掰 `Free-J1` 时 3D 机械臂与视锥同步跟转、无拖影；⑥ 对照真机镜头微调并记录实测 Gemini 305 防撞盒 YAML 参数 |
| **Stage C（并发稳定性核验）** | 同 Stage B 命令，按常规木块执行 1~2 次安全抓取后按 `Q` 归位退出 | ① 500 Hz 实时环 `cb_ms` 无新增抖动；② 急停 `Ctrl+Space` 响应不变；③ 按 `Q` 后 HTTP 服务与建图线程干净退出无残留端口占用 |

### 3.3 交付复用清单要求（执行交付时必填）

交付报告必须附如下复用清单表，明确列出实际复用的既有/历史文件、函数或常量、行号与改动说明：

| 复用资产 | 来源文件与行号 | 复用方式 / 改动说明 |
|---|---|---|
| 底边连通域夹爪自遮挡 | `backup/pre-purge-20261107:scripts/vision/selfref.py` (`bottom_edge_connected` L14-L27、`self_calib_acc` L30-L37、`finish_self_mask` L40-L50) | 迁入 `utils/scene_3d.py::SelfMaskTracker`，在 `min_depth_m` 截断前对 `20~180 mm` 提取并膨胀 `5 px`，替代粗暴底部 24% 整条裁切 |
| 5 帧中值+MAD 空桌基线与漂移失效 | `backup/pre-purge-20261107:scripts/vision/selfref.py` (`RefRecorder` L71-L101、`ref_invalid` L134-L151、`changed_by_ref` L154-L168) | 迁入 `utils/scene_3d.py::EmptyTableReference`，升级至基座系工作区 2D 网格并保留 `1.4826×MAD` 逐格阈值与平面漂移自动作废 |
| 两遍去物桌面拟合与分水岭切分 | `backup/pre-purge-20261107:scripts/vision/table_segmentation.py` (`fit_table` 两遍去物+MAD 质检 L82-L122；`_peaks`/`_height_modes`/`_watershed_split` L123-L206) | 迁入 `utils/scene_3d.py`（底层平面拟合仍调用现役 `base_frame_grasp.fit_table_plane_base`） |
| MAD 噪声估计与离群点剔除 | `backup/pre-purge-20261107:scripts/vision/depth_metrics.py` (`mad_sigma` L108-L110、`trim_outliers` L113-L118) | 迁入 `utils/scene_3d.py`，用于桌面残差质检与 3D 物体稳健高度/切片测宽 |
| 跨帧多目标稳定 ID 追踪 | `backup/pre-purge-20261107:scripts/vision/tracking.py` (`Tracker` L6-L85：`iou_thr=0.25`、`max_missed=8`、`confirm_m=6`/`confirm_n=4`) | 迁入 `utils/scene_3d.py::Object3DTracker`，适配基座系 3D XY 包围盒输出稳定 `O01/O02` 编号 |
| 边缘飞点滤除与桌面拉平 | `utils/base_frame_grasp.py` (`flying_pixels` L130、`fit_table_plane_base` L458、`apply_plane_correction` L541、`plane_height_at` L589) | 直接调用，自动继承 C++ `vision_cloud_core` 加速，零复制算法 |
| RS 机械臂 URDF FK 与关节坐标 | `utils/rs_kinematics/model.py` (`RobotModel.joint_origins` L172、`placement` L163) | 独立只读单例，零竞争 500 Hz 控制环 |
| 本地浏览器守护线程服务范式 | `utils/vlm_chat_ui.py` (`VlmChatServer` L250-L435) | 沿用 `ThreadingHTTPServer(127.0.0.1, port)` + fail-closed 端口校验范式 |
| 上电前配置校验与主循环投喂挂载 | `utils/live_ui.py` (`prepare_live_startup` L929-L970)、`scripts/main.py` (`parse_args`/`_apply_launch_profile`/主循环/`finally`) | 最小只读挂载，默认关闭逐位不变 |
