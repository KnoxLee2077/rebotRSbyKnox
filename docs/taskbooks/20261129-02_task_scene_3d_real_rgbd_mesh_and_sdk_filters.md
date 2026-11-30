# 任务书 20261129-02：零捏造真实 3D RGB-D 表面网格建模、奥比 SDK 三联深度滤波与 `--scene-3d-log` 诊断分析

> **作废与路线纠偏说明**：本单全面取代已作废的 `20261129-01`（该版用拟合假方块/假圆柱替代真实表面，存在“捏造物体”失真风险）。经实机验证历史 `backup/pre-purge-20261107:scripts/rs_cam_view.py` 后确立铁律：**绝不捏造任何假物体！** 源头开启奥比中光 SDK 原生 C++ 三联深度滤波（拿回丝滑完整、透明水瓶不破洞的真实深度），前端直接将有序 RGB-D 网格构建为**真实 3D 三角表面网格（Triangle Surface Mesh）**并支持一键切换 `RGB+离桌高度叠加 / 纯真实 RGB / 纯离桌高度伪彩`；看不见的背面诚实标为 `UNKNOWN` 盲区供 ESDF 避障，绝不自欺欺人。

---

## 0. 前置信息、架构与语言边界裁决、严禁触碰清单

### 0.1 基本信息、当前工作区实态与工具链约束

| 项 | 约定 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁使用系统裸 `python3`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 基线 Commit 与当前态 | 基线 `b50dbd2`；实查当前工作区：`config/default.yaml` 与 `scripts/main.py` 已退回 `20261128-05` 态，但 `utils/scene_3d.py`（3194 行，存在 `Scene3DConfig` 与 `Scene3DLogger` 字段不匹配致 4 单测失败）与 `utils/scene_3d_ui.py`（1416 行，残留 `dSolid` 假体渲染）仍处于半回退混合态。**本单执行时必须将其一次性收敛为干净一致的真实表面网格目标态，严禁回滚工作区其他 `20261128-01..04` 基线改动。** |
| 历史真源 Tag | `backup/pre-purge-20261107:scripts/rs_cam_view.py`（L36、L74-L84、L344-L348：奥比 SDK 三联深度滤波） |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |
| 本单定位 | **100% 真实的 3D RGB-D 表面网格建模 + 奥比 SDK 三联源头滤波 + 诚实占据/盲区/ESDF + `--scene-3d-log` 诊断录包分析**；严格只读，**严禁修改任何抓取策略、轨迹规划或电机控制逻辑** |

### 0.2 架构分层与语言（C++ vs Python）边界裁决

1. **C++ vs Python 边界裁决（本单 `0` 新增 / `0` 修改 C++）**：
   - 源头去噪直接调用奥比中光 SDK 原生 C++ 滤波器（`SpatialAdvancedFilter` + `TemporalFilter` + `HoleFillingFilter`），零自写 C++ 成本；
   - 本机实测真实 `848×480` `181936` 快照的纯 NumPy 有序网格建网：
     - **`mesh_stride=3`（`283×160`，默认实时）**：`27,869` 顶点、`53,534` 真实三角面，**CPU 建网仅 `9.42 ms`**，紧凑二进制 `M3D1`（`20 B/vert` + `12 B/tri`）约 `~1.1 MB`（`127.0.0.1` 回环传输 `<0.5 ms`）；
     - **`mesh_stride=2`（`424×240`，超精模式）**：`63,212` 顶点、`123,135` 三角面，CPU 建网 `27.97 ms`；
     - 建网与日志均在后台容量-1 线程运行，完全不在 500 Hz 实时环内，不满足 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L58-L73) §3「C++ 准入六条」。
   - **裁决**：100% 在既有 Python 模块与原生 WebGL2 中完成，**严禁改动 `cpp_core/**`**，零新 pip 依赖。

2. **L0~L5 架构分层与零新增模块裁决**：

| 改动文件 | 所属层级 | 改动性质 | 登记 / 门禁要求 |
|---|---|---|---|
| [drivers/camera/orbbec_gemini2.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py) | **L0 硬件适配**（白名单） | 新增默认关闭的 `set_depth_filters(enabled, names)` 接入奥比 SDK 三联后处理 | 同步更新 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L21) 注释 |
| [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L996-L1044) | 配置（白名单） | 在既有 `scene_3d:` 段追加 `sdk_depth_filters`、`mesh_*`、`edge_filter_mode`、`log_*` | 同步更新 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L239) 注释 |
| [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py) | **L3 规划与感知** | 移除假体拟合路径，新增真实 3D 表面网格 `build_rgbd_surface_mesh` + `M3D1` 打包，收敛保边滤波/防过切/待定池稳 ID/`Scene3DLogger` | 已登记 L3，**严禁 import L2/L4**，零新增 `FROZEN_EXCEPTIONS` |
| [utils/scene_3d_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py) | **L4 流程编排** | 移除 `dSolid` 假体渲染，新增 `GET /api/mesh.bin` 与 WebGL2 `surfProg` 真实表面三模式着色、立体机械臂、SDK 滤波与录包控制卡 | 已登记 L4，零外部 JS/CDN |
| [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L957-L980) | **L4 流程编排** | 在 `prepare_live_startup` 中当 `--scene-3d` 启用且 `sdk_depth_filters=true` 时，在 `cam.open()` 前调用 `cam.set_depth_filters(True)` | 已有登记 |
| [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) | **L4 入口脚本**（白名单） | 新增 `--scene-3d-log`（fail-closed）与 SDK 滤波运行期热切换回调透传 | 同步更新 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L505) 注释 |
| [scripts/analysis/scene_3d_offline_viewer.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py) | **L5 离线工具** | 新增 `--analyze <Log/scene3d/stamp>` 热点体检单，增强 `--selftest` 断言 `/api/mesh.bin` `M3D1` | 已登记 `ANALYSIS`（计数保持 `17`） |
| [tests/test_scene_3d.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d.py) | **L5 离线测试** | 收敛修复全部 12 项既有测试 + 新增 6 项离线测试（共 18 项） | 零真机依赖 |

> [!CAUTION]
> **严禁新增 `utils/*.py`、`scripts/analysis/*.py` 或 `tests/test_layering.py::FROZEN_EXCEPTIONS`**；**严禁在 3D 视图中渲染任何捏造的 `box`/`cylinder` 假实心物体覆盖真实深度表面**。

### 0.3 严禁触碰清单与默认回退边界

- **严禁触碰清单**：
  1. 严禁修改任何抓取、放物、视觉伺服、IK 规划或实时控制模块：`utils/grasp_flow.py`、`utils/side_session.py`、`utils/attitude_candidates.py`、`utils/visual_servo.py`、`utils/side_gates.py`、`utils/smooth_motion.py`、`utils/rt_backend.py`、`utils/safe_exit.py`、`utils/estop.py`、`utils/place_plan.py`、`utils/place_flow.py`、`utils/grasp_vlm_advisor.py`、`utils/vlm_chat_ui.py`、`utils/base_frame_grasp.py`、`utils/rs_kinematics/**`、`cpp_core/**`、`drivers/robot/**`。
  2. 严禁修改既有 `--log` 与 `--observe-log` 的行为或 `config/default.yaml` 既有生产配置项（`yolo.custom_classes`、`grasp_pipeline.*`、`robot.*` 等）。
  3. 严禁豁免 `tests/test_gripper_safety.py` 或 `scripts/verify_sources.py`。
- **默认回退边界与 fail-closed 护栏**：
  1. `OrbbecGemini2` 的 `depth_filters` 默认为 **`False`**，`scene_3d.enabled` 与 `scene_3d.log_enabled` 默认均为 **`false`**——未传 `--scene-3d` 时，相机取图与主循环 **100% 逐位不变**；
  2. **上电前 fail-closed（`exit 2`）**：
     - 单独传入 `--scene-3d-log` 而未传 `--scene-3d` → `parse_args()` 直接 `parser.error`（`exit 2`）；
     - `config/default.yaml` 中任一 `scene_3d` 字段类型非法、越界、枚举非法或 `bool` 冒充数值 → `prepare_live_startup` 报错 `return None`（`exit 2`，不触碰电机）；
  3. **运行期 fail-safe**：
     - 若相机不支持 `get_recommended_filters()` 或任意 SDK 滤波器单帧抛异常，自动静默降级为原始 `DepthFrame` 并在 `last_frame_meta["depth_filters_active"]` 留痕，绝不阻断相机帧流；
     - 日志写盘与关键帧保存均在后台捕获 `OSError` 并写入 `warnings`，关键帧硬上限 `log_max_keyframes=60`，绝不阻塞主环或写爆磁盘。

---

## 一、现状痛点与实测量化依据

基于 2026-11-29 实机双对比截图（当前 `--scene-3d` 截图 vs 历史 `rs_cam_view.py` 开启 SDK 三联滤波 + RGB 叠加实拍）与 `181936`/`175053` 实测基准：

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | **相机源头未开奥比 SDK 三联深度滤波，深度裸数据满屏噪点与黑洞** | 实查 [orbbec_gemini2.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L249-L337) 零滤波调用；实机运行 `backup/pre-purge-20261107:scripts/rs_cam_view.py`（L36/L74-L84 开启 `SpatialAdvancedFilter` + `TemporalFilter` + `HoleFillingFilter`）后，**透明农夫山泉水瓶从底到盖完整实心（`Z = 301/364 mm` 零破洞）、黄/蓝木块棱角丝滑、桌面零雪花** | `T1`、`T2` |
| **P2** | **散点 `GL_POINTS` 视觉像雪花，而“拟合假方块/假圆柱”又属于捏造几何失真** | 散点丢弃像素邻域拓扑致点间全黑缝；强行用 `fit_solid_primitive` 画假体覆盖真深度在异形件/杯柄/人手上失真。改用**有序 RGB-D 真实 3D 三角表面网格**，本机 `181936` 实测：`stride=3`（`283×160`）生成 `27,869` 顶点 / `53,534` 真三角面仅耗时 **`9.42 ms`**，兼顾 100% 真实与丝滑立体观感 | `T3`、`T4` |
| **P3** | **范围飞点滤波啃烂木块棱边、分水岭过切、未确认噪点导致 ID 狂飙至 `O457`** | `175053`/`181936` 实测：8 邻域深度支持滤波比旧 `flying_pixels` 仅删 `1.9%/1.0%`（原 `12.4%/9.9%`），**物体点增 `+40.0% / +37.3%`**；11-29 截图实证分水岭劈裂水瓶（`O434+O456?`）与蓝块（`O424+O453`），待定池可彻底拦住瞬时闪烁噪点不烧 `next_id` | `T2`、`T3` |
| **P4** | **缺少 `--scene-3d-log` 结构化录包与热点体检，且当前 `scene_3d.py` 存在半回退残留** | 当前工作区 `pytest tests/test_scene_3d.py` 因 `Scene3DConfig` 与 `Scene3DLogger` 不一致存在 `4 failed`；且尚无 `--scene-3d-log` 逐帧 JSONL + 异常自动关键帧 + `--analyze` 问题热点统计闭环 | `T2`、`T5`、`T6` |

### 真实 RGB-D 3D 表面网格数据流示意

```text
  Gemini 305 (OrbbecGemini2)
    └─▶ [T1] SDK 原生 C++ 三联滤波 (默认关; --scene-3d 开启且可 UI 热切)
          SpatialAdvancedFilter ─▶ TemporalFilter ─▶ HoleFillingFilter
              │ (丝滑无洞对齐 RGB + depth_mm)
              ▼
  L3: utils/scene_3d.py (Scene3DWorker 容量-1 守护线程，零阻主环)
    ├── 1. SelfMaskTracker          (底边连通精准扣自家夹爪，保两侧近桌)
    ├── 2. DepthTemporalDenoiser    (8邻域保边去飞点 + 可选时序中值，零黑沟)
    ├── 3. DesktopFoundationCalib   (两遍去物拉平 4.5°→0.1° + 5帧MAD空桌基线)
    ├── 4. build_rgbd_surface_mesh  (★ 核心：有序网格直建真实 3D 三角面 + 法向 + 真RGB，断崖>22mm不拉丝)
    │        └──▶ GET /api/mesh.bin (M3D1 紧凑二进制, stride=3 ~1.1MB, 9.4ms)
    ├── 5. build_voxel_esdf         (诚实 3D 占据 + 背面 UNKNOWN 盲区 + 3D ESDF，绝不捏造背面)
    ├── 6. extract_3d_objects       (防过切聚类 + 待定池稳ID O01/O02，仅输出透明细线尺寸标注)
    ├── 7. build_robot_visual_state (真实 URDF 立体连杆 + 半透明红盒 Gemini 305 + 视锥)
    └── 8. Scene3DLogger            (--scene-3d-log / UI录制 ─▶ Log/scene3d/<stamp>/{frames.jsonl, keyframes/, summary.json})
              │
              ▼
  L4: utils/scene_3d_ui.py (WebGL2 surfProg — 100% 真实几何，零捏造假体)
    ├── 3 种一键实时着色: [RGB+离桌高度叠加(默认)] / [纯真实RGB表面] / [纯离桌高度伪彩]
    ├── 可选叠加层: 仅前景表面 / 诚实背面盲区(UNKNOWN) / 3D ESDF 切片 / 稀疏点云对照 / 稳ID尺寸细框
    └── 右侧控制: 一键热切 SDK 三联滤波 / 网格精度 stride 2/3/4 / 标定夹爪与空桌 / 开始录制与抓拍诊断帧
```

---

## 二、分项实施规范（`T1..T6`）

### T1：`drivers/camera/orbbec_gemini2.py` 接入奥比 SDK 三联深度滤波与 `live_ui.py` 挂载（`~85 行`）

- **改动文件**：
  - [drivers/camera/orbbec_gemini2.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L44-L100), [L249-L362](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L249-L362)；
  - [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L957-L980)。
- **驱动扩展契约（严格复用 `backup/pre-purge-20261107:scripts/rs_cam_view.py:36,74-84,344-348`）**：
  1. 常量 `DEFAULT_DEPTH_FILTER_NAMES = ("SpatialAdvancedFilter", "TemporalFilter", "HoleFillingFilter")`；
  2. `OrbbecGemini2.__init__(..., depth_filters: bool = False)`：默认 `False`（不传时零行为变更）；维护 `self._depth_filters_enabled: bool`、`self._depth_filter_names: tuple[str, ...]`、`self._depth_filters: list[Any]`、`self._depth_filters_active: list[str]`；
  3. 新增 `set_depth_filters(self, enabled: bool, names: Optional[tuple[str, ...]] = None) -> list[str]`：
     - 支持在 `open()` 前预设，也支持 `open()` 后运行期动态热切换（若 `self._pipeline` 已打开且 `enabled=True` 且 `self._depth_filters` 为空，自动按 `OBSensorType.DEPTH_SENSOR` 懒初始化 `get_recommended_filters()` 并按 `names` 顺序启用）；返回当前已挂载滤波器名列表；
  4. 在 `open()`（`self._pipeline.start(cfg)` 之后）若 `self._depth_filters_enabled` 为真，自动调用 `_init_depth_filters(OBSensorType)`；
  5. 在 `_decode_frameset(...)`（`L322` 取到 `df = frames.get_depth_frame()` 之后、转 `uint16` 之前）：
     - 若 `self._depth_filters_enabled and self._depth_filters`，依次执行 `out = flt.process(df); df = out.as_depth_frame()`（全包 `try/except`，任一步返回 `None` 或异常则保留当前 `df` 安全降级）；
     - 在 `self.last_frame_meta` 追加 `"depth_filters_enabled": bool(self._depth_filters_enabled)` 与 `"depth_filters_active": list(self._depth_filters_active)`；
  6. 在 `close()` 中清空 `self._depth_filters` 与 `self._depth_filters_active`。
- **`utils/live_ui.py::prepare_live_startup` 挂载**：
  - 在校验完 `scene_3d_cfg` 后，若 `(getattr(args, "scene_3d", False) or scene_3d_cfg.enabled) and scene_3d_cfg.sdk_depth_filters`（或 `cfg.get("camera", {}).get("depth_filters", False)` 为真）且 `hasattr(cam, "set_depth_filters")`，在 `cam.open()` 之前调用 `cam.set_depth_filters(True)`。

---

### T2：`config/default.yaml` 与 `Scene3DConfig` 收敛（`~95 行`）

- **改动文件**：
  - [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L996-L1044)；
  - [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L142-L275)。
- **收敛与新增配置项（`config/default.yaml` `scene_3d:` 段）**：
  ```yaml
  scene_3d:
    # ... 既有端口/工作区/自遮挡/两遍拉平/5帧空桌项保持不变 ...
    sdk_depth_filters: true               # 开启奥比 SDK 原生三联滤波（Spatial+Temporal+HoleFilling），仅 --scene-3d 生效
    mesh_enabled: true                    # 有序深度直建真实 3D 三角表面网格（零捏造假物体）
    mesh_stride: 3                        # 表面网格步长（3->283x160 约5万面/9.4ms；支持 UI 切 2/3/4）
    mesh_tear_mm: 22.0                    # 深度断崖绝对撕裂阈值 (mm)，防物体与背景拉丝
    mesh_tear_rel: 0.045                  # 深度断崖相对撕裂阈值 (4.5% * z)
    mesh_shade_mode: "rgb_height"         # 默认着色: "rgb_height"(RGB+离桌高度叠加) | "rgb"(纯真实RGB) | "height"(纯高度伪彩)
    edge_filter_mode: "neighbor_support"  # "neighbor_support"(保棱边) | "range"(旧flying_pixels) | "off"
    neighbor_tol_mm: 12.0                 # 8邻域支持绝对容差 (mm)
    neighbor_rel_tol: 0.025               # 8邻域支持相对容差 (2.5% * z)
    neighbor_min_count: 3                 # 至少 3/8 同面邻居保留（消除方块黑沟）
    watershed_split: false                # 默认关闭防单物过切（保留加固平顶校验，UI可按需开关）
    hide_unconfirmed_tracks: true         # 实时连续流默认隐藏未确认闪烁噪点（单帧离线自动显示）
    log_enabled: false                    # 默认关闭诊断录包；传 --scene-3d-log 或 UI 点击开启
    log_dir: "Log/scene3d"                # 相对 DevArm-Grasp 根路径
    log_keyframe_interval_s: 2.0          # 周期性关键帧最小间隔 (s)
    log_max_keyframes: 60                 # 单次会话关键帧硬上限
  ```
- **严格校验与兼容性**：
  - 修复当前工作区 `Scene3DConfig` 缺失 `log_dir` 等字段导致 `AttributeError` 的半回退状态；
  - `parse_scene_3d_config` 校验：`mesh_stride ∈ [1, 8]`（int）、`mesh_tear_mm ∈ [5.0, 200.0]`、`mesh_tear_rel ∈ [0.0, 0.30]`、`mesh_shade_mode ∈ {"rgb_height", "rgb", "height"}`、`edge_filter_mode ∈ {"neighbor_support", "range", "off"}`、`neighbor_min_count ∈ [1, 8]`（int）、`log_keyframe_interval_s ∈ [0.2, 60.0]`、`log_max_keyframes ∈ [1, 500]`（int）；`Scene3DConfig` dataclass 默认保持 `watershed_split=True` 兼容既有不读 YAML 的单测，`config/default.yaml` 中为 `false`。

---

### T3：`utils/scene_3d.py`（L3）真实 3D RGB-D 表面网格内核 + 清理假体拟合 + 收敛稳 ID/日志（`~280 行`）

1. **彻底移除捏造假物体逻辑**：
   - 删除 `20261129-01` 残留的 `fit_solid_primitive`、`_fit_kasa_circle_2d`、`_obb_corners_8` 以及 object dict 中的伪造 `primitive` 替换逻辑（只保留真实测量字段：`id`、`confirmed`、`center_xyz_m`、`min_xyz_m`、`max_xyz_m`、`size_wlh_m`、`n_voxels`、`top_clipped`、`transparent_suspect`、`ground_cylinder`、`semantic_label`、`multi_suspect`）。
2. **新增真实 3D RGB-D 连续三角表面网格构建器（`build_rgbd_surface_mesh` + `pack_mesh_binary`）**：
   - 签名：`build_rgbd_surface_mesh(color_bgr, depth_mm, K_full, T_corr, cfg, *, self_mask_full_or_s=None, edge_filter_fn=None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]`
   - 核心算法（纯向量化 NumPy，`stride=3` 实测 `<10 ms`）：
     1. 按 `mesh_stride` 对齐采样 `mm_m`、`bgr_m`、`K_m`（当 `mesh_stride == depth_stride` 时直接复用去噪后的 `med_mm_s` 与 `valid_clean`，避免重复滤波；当 `mesh_stride != depth_stride` 时，对 `med_mm_s` 与 `valid_clean` 或原图按比例最近邻/降采样保持 100% 时序一致性）；
     2. 逐像素反投影至拉平后基座系 `P_w (H_m, W_m, 3)`，过滤有效点至工作区宽松外框（`x ∈ [x0-0.08, x1+0.15]`, `y ∈ [y0-0.12, y1+0.12]`, `z ∈ [-0.05, z1+0.15]`）；
     3. 向量化中心差分算每顶点真实 3D 表面法向 `N = normalize(cross(dP_v, dP_u))`，并翻转使法向朝向相机 `-T_corr[:3, 2]`；
     4. 对每个 `2×2` 像素格检验上下两个三角形 3 边深度差 `<= max(cfg.mesh_tear_mm, cfg.mesh_tear_rel * d00)`，满足才输出三角形索引（**断崖处干脆断开、绝不拉丝**）；
     5. 仅压缩保留被至少 1 个三角形引用的有效顶点，生成紧凑结构化字节缓冲区：
        - **`M3D1` 二进制协议（`MESH_HEADER_STRUCT = struct.Struct("<4sIIIff")`, 24 字节头）**：
          - `magic = b"M3D1"`、`seq (uint32)`、`n_verts (uint32)`、`n_indices (uint32)`、`eff_min_h_m (float32)`、`height_top_m (float32, 默认 0.18)`；
          - 顶点块（`n_verts × 20 字节`，4 字节对齐）：每顶点 `float32[3]` `(x, y, z)` + `int8[4]` `(nx*127, ny*127, nz*127, 0)` + `uint8[4]` `(r, g, b, 255)`；
          - 索引块（`n_indices × 4 字节`）：`uint32` 三角形顶点索引。
   - 在 `Scene3DSnapshot` 新增 `mesh_packet: bytes = b""` 与 `counts["mesh_verts"] / counts["mesh_tris"]`；保持原 `binary_packet`（`S3D1`）100% 向后兼容！
3. **收敛去啃边、防过切、待定池稳 ID 与 `Scene3DLogger`**：
   - 保留并验证当前 `utils/scene_3d.py` 中已写好的正向改进：
     - `neighbor_support_filter`（默认保棱边模式，同时保留 `range` 模式兼容旧 `flying_pixels` 单测）；
     - `_grid_peaks` 平顶标准差门禁 + `_watershed_split_grid` `min_part_vox >= min_voxels`（零过切同时保持 `test_watershed_splits_touching_objects_and_trim_outliers` 全绿）；
     - `Object3DTracker` 待定池（不烧 `next_id`，根治 `O457`；实时连续流 `seq >= confirm_n` 隐藏未确认闪烁）；
     - `Scene3DLogger`（记录 `frames.jsonl`、`keyframes/kf_*/{snapshot.png,depth_mm.png,info.json}`、`summary.json`，并在 `frames.jsonl` 中记录 `sdk_depth_filters`、`mesh_verts`、`mesh_tris`、去掉假体 `shape_type/fill_ratio` 字段）。
   - `Scene3DWorker` 支持可选回调 `on_sdk_filter_toggle: Optional[Callable[[bool], list[str]]] = None`，前端在浏览器点「奥比 SDK 三联滤波」开关时可安全实时热切换相机滤波器！

---

### T4：`utils/scene_3d_ui.py`（L4）真实 3D RGB-D 表面网格 WebGL2 渲染器（`~340 行`）

1. **移除假体渲染，新增 `GET /api/mesh.bin` 与真实表面着色器 `surfProg`**：
   - 彻底删除 `dSolid` 勾选框与 `buildBoxMesh`/`buildCylinderMesh`/`buildExtrudedMesh` 捏造物体绘制；
   - 新增 `GET /api/mesh.bin` 返回 `snap.mesh_packet`（空帧返回 24 字节空 `M3D1` 头），前端在 `st.seq !== scene.lastSeq` 时并行/顺序拉取 `/api/mesh.bin` 上传 `vboMesh` + `iboMesh`；
   - 新增真实表面着色器 **`surfProg`**（零外部库，单 VBO 20 字节步幅：`a_pos` `gl.FLOAT*3 @0`、`a_norm` `gl.BYTE*3 normalized=true @12`、`a_col` `gl.UNSIGNED_BYTE*3 normalized=true @16`）：
     - `u_shade_mode == 0`（`纯真实 RGB`）：`rgb * (0.45 + 0.55 * ndl)`；
     - `u_shade_mode == 1`（**默认：`RGB + 离桌高度叠加`**）：对 `z <= u_min_h` 保留柔和真实桌面 RGB + 法向光影；对 `z > u_min_h` 计算归一化高度 `t = clamp((z - u_min_h) / (u_h_top - u_min_h), 0, 1)` 映射到 `青绿→黄→橙红` 伪彩色，按 `mix(rgb, heightCol, 0.42)` 与真实 RGB 融合并叠加法向光影——**直接把你实拍图里最满意的效果 3D 立体化！**
     - `u_shade_mode == 2`（`纯离桌高度伪彩`）：桌面深蓝灰、高于桌面物体按高度梯度上色 + 法向立体阴影；
     - 片元支持 `u_fg_only`（勾选「仅前景表面(隐藏桌面)」时 `if (v_z < u_min_h) discard;` 秒隐藏桌面！）。
2. **清爽合理的默认 Displays 图层**：
   - `☑ 真实 3D RGB-D 表面网格`（`dMesh`，**默认开启**）+ 下拉切换 `RGB+高度叠加(默认) / 纯真实 RGB / 纯离桌高度伪彩`；
   - `☐ 仅前景表面(隐藏桌面)`（`dMeshFg`，默认关闭，一键只看桌上真实立体物体）；
   - `☑ 10cm 校准桌面标尺网格`（`dGrid`，默认开启，透明网格线不遮挡真实表面）；
   - `☑ 立体机械臂与夹爪`（`dRobot`，默认开启——保留基于真实 URDF 的金属圆柱连杆与关节）；
   - `☑ Gemini 305 半透明红盒与视锥`（`dCamBox`，默认开启——来自真实手眼标定）；
   - `☑ 物体尺寸细框与稳 ID`（`dObj`，默认开启——仅透明细线框与尺寸标签，绝不遮盖真实表面）；
   - `☐ 叠加稀疏点云(调试)`（`dDen`，默认关闭）；`☐ 原始点云`（`dRaw`）；`☐ 3D 占据体素`（`dOcc`）；`☐ 背面阴影盲区 (UNKNOWN)`（`dUnk`）；`☐ ESDF 避障热力切片`（`dEsdf`）。
3. **右侧新增「奥比 SDK 源头滤波」与「网格精度 / 诊断录包」控制区**：
   - `☑ 奥比 SDK 三联深度滤波 (Spatial+Temporal+Hole)`（实时显示生效状态，点击调用 `POST /api/options` 热切）；
   - 网格精度下拉：`stride=2 (超精 ~12万面) / stride=3 (默认实时 ~5万面) / stride=4 (极速 ~3万面)`；
   - 视觉管线开关：`保边 8 邻域去飞点`、`5 帧软件时序中值`、`底边连通夹爪自遮挡`、`两遍去物桌面拉平`、`平顶分水岭切分(默认关)`、`隐藏未确认噪点`；
   - 诊断日志卡：显示录制态 / 目录名 / 帧数 / 关键帧数 + 「开始/停止录制」与「抓拍诊断帧」按钮。

---

### T5：`scripts/main.py` `--scene-3d-log` 挂载与 `scene_3d_offline_viewer.py --analyze`（`~170 行`）

1. **[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L353-L378), [L642-L654](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L642-L654), [L834-L860](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L834-L860)**：
   - 新增 `--scene-3d-log`（`action="store_true"`），在 `_apply_launch_profile` 强制要求与 `--scene-3d` 联用否则 `exit 2`（不改既有 `--log`）；
   - 构造 `Scene3DWorker` 时传入 `log_enabled=True`（若传 `--scene-3d-log`）以及 `on_sdk_filter_toggle` 回调（仅当 `hasattr(cam, "set_depth_filters")` 时绑定，用于 UI 实时热切）；启动日志打印 SDK 滤波实际生效列表与录包目录。
2. **[scripts/analysis/scene_3d_offline_viewer.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py)**：
   - 新增 `--analyze <Log/scene3d/stamp>`（与 `--snapshot` / `--selftest` 互斥）：离线读取 `frames.jsonl` + `keyframes/` 输出问题热点体检单（帧数、耗时 `P50/P95`、桌面拟合成功率/倾角 `P95`/MAD `σ`、边缘滤除率、网格顶点数/三角面数、**ID 抖动比 `created_ids / avg_objects`**、常驻物体尺寸波动标准差 `±std(W/L/H)`、Top 问题热点与异常关键帧一键 `--snapshot` 回放命令）；
   - 更新 `--selftest`：除校验 `GET /`、`/api/state`、`/api/scene.bin`、`POST /api/options` 外，新增断言 `GET /api/mesh.bin` 返回 `200`、包头魔数为 `M3D1`、`n_verts > 500`、`n_indices >= 1500` 且字节长度精确等于 `24 + n_verts*20 + n_indices*4`。

---

### T6：全套 18 项离线单测（[tests/test_scene_3d.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d.py)）与白名单注释同步（`~220 行`）

- **在 [tests/test_scene_3d.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d.py) 收敛恢复全部 12 项既有测试全绿，并新增 6 项离线单测（共 18 项，零真机依赖）**：
  1. `test_orbbec_sdk_depth_filters_opt_in_and_fail_safe`：用 Mock `OrbbecGemini2` 深度帧与假滤波器，验证默认 `depth_filters=False` 不调用滤波器；开启后按 `SpatialAdvancedFilter → TemporalFilter → HoleFillingFilter` 顺序处理并写入 `last_frame_meta["depth_filters_active"]`；任一滤波器抛异常时安全回退原帧不崩溃；
  2. `test_rgbd_surface_mesh_tears_at_depth_cliffs_and_packs_m3d1`：合成 40 mm 高方块桌面场景，验证 `build_rgbd_surface_mesh` 生成连续顶面与桌面三角面、在 40 mm 断崖处正确撕裂（零跨高拉丝三角形）、法向朝向相机、`M3D1` 二进制字节长度精确匹配且 `GET /api/mesh.bin` 返回 `200`；
  3. `test_neighbor_support_preserves_block_edges_over_range_filter`：断言 8 邻域支持滤波踢掉孤立飞点且方块前景留存点显著高于旧 `range` 模式（无黑沟）；
  4. `test_watershed_no_oversplit_on_sloped_cylinder_or_single_block`：单圆柱与单斜视木块在开启 `watershed_split=True` 时保持 1 个完整簇，同时既有 `test_watershed_splits_touching_objects_and_trim_outliers` 依然全绿；
  5. `test_tracker_tentative_pool_prevents_id_explosion`：50 帧注入随机 1~2 帧闪烁噪点，`next_id <= 4`（真物体稳为 `O01/O02`），`tentative_dropped_total >= 20`；
  6. `test_scene_3d_logger_analyze_and_cli_fail_closed`：用 `TemporaryDirectory` 跑通 `Scene3DLogger` 录包（含异常自动抓拍）+ `--analyze` 退出码 `0`；验证 `parse_args(["--scene-3d-log"])` 必抛 `SystemExit(2)`，并验证 `181936` 实机回放输出真实 `M3D1` 网格（`mesh_tris > 10000`、`latency_ms < 150`、零 `primitive` 假体覆盖）。
- **同步更新 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 3 处 `ALLOWED_LOCAL_MODS` 注释**：
  - `drivers/camera/orbbec_gemini2.py`（L21）、`config/default.yaml`（L239）、`scripts/main.py`（L505）补齐 `20261129-02` 说明。

---

## 三、验收门禁、分阶段灰度与交付复用清单

### 3.1 离线自动化门禁（零真机依赖，全部退出码 `0` 才可交付）

```bash
cd /mnt/rebot/rebotRS

# 1. 语法编译检查
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py \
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

# 4. 离线 3D 建模端到端自检（含 M3D1 真实网格断言）
(cd reference/reBot-DevArm-Grasp && \
  /home/knox/miniforge3/envs/rebot/bin/python scripts/analysis/scene_3d_offline_viewer.py --selftest)

# 5. 定向回归测试（18 项 scene_3d 单测 + 融合启动 + 持续观测相机契约 + VLM + 夹爪安全）
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  tests/test_scene_3d.py \
  tests/test_fused_launch.py \
  tests/test_continuous_obs.py \
  tests/test_vlm_advisor.py \
  tests/test_gripper_safety.py

# 6. 全量离线测试回归
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/

# 7. 0 C++ 新增改动核查（仅允许既有未提交基线，禁止新增 scene_3d 相关 C++ 改动）
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS \
  diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/
```

必过断言：
- `test_layering.py` 与 `test_scripts_layout.py` 全绿，零新增模块、`FROZEN_EXCEPTIONS` 无新增；
- `verify_sources.py` 退出码 `0`；
- `scene_3d_offline_viewer.py --selftest` 退出码 `0` 且输出 `M3D1` 网格顶点数/三角面数；
- `tests/test_scene_3d.py` 全部 `18` 项通过（0 skipped、0 failed），全量 `pytest tests/` 0 failed；
- `cpp_core/`、既有抓取规划/控制模块零新增变动。

### 3.2 分阶段实机只读灰度验证（Stage A → B → C）

| 阶段 | 启动命令与现场条件 | 验收判据 |
|---|---|---|
| **Stage A（零上电离线回放）** | `cd reference/reBot-DevArm-Grasp && /home/knox/miniforge3/envs/rebot/bin/python scripts/analysis/scene_3d_offline_viewer.py --snapshot Log/stop/20261128-181936_light_blue_coffee_cup --port 8766` | 浏览器打开 `http://127.0.0.1:8766`：开屏即见连续平滑的**真实 3D RGB-D 三角表面网格**（无雪花、无假方块/假圆柱），一键切换 `RGB+离桌高度叠加 / 纯真实 RGB / 纯离桌高度伪彩` 均 60 FPS 流畅旋转；物体边缘断崖干净无拉丝 |
| **Stage B（真机只读 `ready` + SDK 三联滤波 + 诊断录包，不下发抓取）** | 有支撑启动：`cd reference/reBot-DevArm-Grasp && /home/knox/miniforge3/envs/rebot/bin/python scripts/main.py --scene-3d --scene-3d-log`（停在 `ready` 摆黄/蓝木块、农夫山泉水瓶、异形物体或手伸入画面，对比右侧“奥比 SDK 三联滤波”开关，观察 30 秒并按 `Q` 退出） | ① 开启 SDK 三联滤波后，3D 视图中的透明农夫山泉从瓶底到绿瓶盖连续完整、带真实红白标签，黄/蓝木块棱角齐整、人手/异形件 100% 真实呈现；② 勾选「仅前景表面」可秒隐藏桌面；③ 连续运行 30 秒 ID 稳在 `O01~O05` 绝不飙升；④ 退出后运行 `python scripts/analysis/scene_3d_offline_viewer.py --analyze Log/scene3d/<stamp>` 输出完整热点体检报告，异常关键帧可直接 `--snapshot` 回放 |
| **Stage C（并发抓取协同与资源回收）** | 同 Stage B 命令，按标准木块执行 1 次安全抓取后按 `Q` 退出 | ① 500 Hz 实时环与急停无回归；② 运动期自动暂停刷新、回 `ready` 后无拖影；③ 不传 `--scene-3d` 时验证 `depth_filters_enabled=False` 逐位回退旧抓取基线；④ 退出时 `summary.json` 完整落盘、端口与线程零残留 |

### 3.3 交付复用清单要求（执行交付时必填）

交付报告必须附如下复用清单表，明确列出实际复用的既有/历史文件、符号、行号与改动说明：

| 复用资产 | 来源文件与行号 | 复用方式 / 改动说明 |
|---|---|---|
| 奥比 SDK 三联深度后处理管线 | `backup/pre-purge-20261107:scripts/rs_cam_view.py` (`FILTER_NAMES` L36、`_depth_filters` L74-L84、逐帧调用 L344-L348) | 迁入 [drivers/camera/orbbec_gemini2.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py#L44-L362) 做成默认关闭的 `set_depth_filters`（支持上电前启用与运行期热切） |
| 离桌高度伪彩 + RGB 叠加视觉逻辑 | `backup/pre-purge-20261107:scripts/rs_cam_view.py` (`HEIGHT_TOP_MM`/`SHADE_WEIGHT` L38-L48、`mode=height` + `blend`) | 升级至 WebGL2 [utils/scene_3d_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py) `surfProg` 3D 实时着色器三模式 |
| L3 3D 建模内核与工作线程 | [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py) (`SelfMaskTracker`、`DepthTemporalDenoiser`、`DesktopFoundationCalibrator`、`EmptyTableReference`、`build_voxel_esdf`、`Object3DTracker`、`Scene3DLogger`、`Scene3DWorker`) | 移除假体拟合，原地新增 `build_rgbd_surface_mesh` + `M3D1` 打包并收敛修复配置字段不一致 |
| 桌面拟合、MAD 噪声与离群裁剪 | [utils/base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py) (`mad_sigma` L115、`trim_outliers` L122、`flying_pixels` L130、`fit_table_plane_base` L458、`apply_plane_correction` L541) | 原文件零改动，直接调用 |
| RS 机械臂 URDF FK 与关节坐标 | [utils/rs_kinematics/model.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/model.py) (`RobotModel.joint_origins` L172、`placement` L163) | 原文件零改动，驱动真实 3D 立体连杆与半透明红盒 Gemini 305 |
| 启动门禁、CLI 与离线回放脚本 | [utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L957-L980)、[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L353-L860)、[scripts/analysis/scene_3d_offline_viewer.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py) | 最小挂载 `set_depth_filters`、`--scene-3d-log` 与 `--analyze` 热点报告 |
