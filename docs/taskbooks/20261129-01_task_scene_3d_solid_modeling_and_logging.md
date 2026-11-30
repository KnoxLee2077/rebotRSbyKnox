# 任务书 20261129-01：方案 A 实时 3D 实心几何建模重构与 `--scene-3d-log` 诊断录包分析

---

## 0. 前置信息、架构与语言边界裁决、严禁触碰清单

### 0.1 基本信息与工具链约束

| 项 | 约定 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁使用系统裸 `python3`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 基线 Commit | `b50dbd2`（工作区叠有 `20261128-01..05` 与清晰度补丁未提交基线；**严禁回滚或覆盖工作区已有改动**） |
| 协作与分层规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md) |
| 本单定位 | **3D 视觉建模从“雪花点云”升级为“CAD / RViz 级实心几何世界”+ 全链诊断录包分析**——根治真机实拍暴露的方块啃边、分水岭过切、ID 飙至 `O457` 与雪花桌面淹没前景问题；输出带真实颜色、光照与精确朝向的 3D 实心原语（旋转 OBB 长方体 / 实心圆柱 / 接地挤出多面体），直接为第 2 阶段避障绕道与选边抓取提供标准几何接口；同时提供 `--scene-3d-log` + `--analyze` 问题热点定位工具。**本单依然严格只读，严禁修改任何抓取策略、轨迹规划或电机控制逻辑。** |

### 0.2 架构分层与语言（C++ vs Python）边界裁决

1. **C++ vs Python 边界裁决（本单 `0` 新增 / `0` 修改 C++）**：
   - 核验 [cpp_core/include/vision_cloud_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/vision_cloud_core.hpp#L15-L50) 与本机实测：
     - 8 邻域深度支持滤波（`424×240` 纯 NumPy 切片偏移）耗时仅 `~1.8 ms`；
     - `cv2.minAreaRect` + `cv2.convexHull` + 圆柱/矩形残差判别单物体 `<0.3 ms`（全帧 `<2 ms`）；
     - 建图与写盘均位于独立守护线程 `Scene3DWorker`（完全不在 500 Hz 实时环内）；
     - 不满足 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L58-L73) §3「C++ 准入六条」的 `≥10 ms` 热点或 500 Hz 环内门槛。
   - **裁决**：100% 在既有 Python 模块与原生 WebGL2 中原地扩展，**严禁改动 `cpp_core/**`**，零新 pip 依赖。

2. **L0~L5 架构分层与零新增模块裁决（坚持“改，不复制”）**：

| 改动文件 | 所属层级 | 改动性质 | 登记 / 门禁要求 |
|---|---|---|---|
| [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L996-L1045) | 配置（白名单） | 在既有 `scene_3d:` 段追加保边滤波、防过切与诊断日志默认关闭开关 | 同步更新 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L239) 注释 |
| [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py) | **L3 规划与感知** | 原地升级保边去飞点、防过切分水岭、待定池稳 ID、3D 实心原语拟合与 `Scene3DLogger` | 已登记 L3，**严禁 import L2/L4**，零新增 `FROZEN_EXCEPTIONS` |
| [utils/scene_3d_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py) | **L4 流程编排** | 原地升级 WebGL2 `meshProg` 光照实心渲染（干净台面/实心物体/立体机械臂）与日志控制卡 | 已登记 L4，零外部 JS/CDN |
| [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) | **L4 入口脚本**（白名单） | 仅新增 `--scene-3d-log` CLI 与 fail-closed 校验并透传至 `Scene3DWorker` | 同步更新 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L505) 注释 |
| [scripts/analysis/scene_3d_offline_viewer.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py) | **L5 离线工具** | 原地新增 `--analyze <Log/scene3d/stamp>` 问题热点分析器并增强 `--selftest` | 已登记 `ANALYSIS`（计数保持 `17`） |
| [tests/test_scene_3d.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d.py) | **L5 离线测试** | 保留原有 12 项契约全绿，新增 6 项离线单测 | 零真机依赖 |

> [!CAUTION]
> **严禁新增 `utils/*.py`、`scripts/analysis/*.py` 或 `tests/test_layering.py::FROZEN_EXCEPTIONS`**；所有既有 `scene_3d.py` 公开符号与返回字段保持向后兼容。

### 0.3 严禁触碰清单与默认回退边界

- **严禁触碰清单**：
  1. 严禁修改任何抓取、放物、视觉伺服、IK 规划或实时控制模块：`utils/grasp_flow.py`、`utils/side_session.py`、`utils/attitude_candidates.py`、`utils/visual_servo.py`、`utils/side_gates.py`、`utils/smooth_motion.py`、`utils/rt_backend.py`、`utils/safe_exit.py`、`utils/estop.py`、`utils/place_plan.py`、`utils/place_flow.py`、`utils/grasp_vlm_advisor.py`、`utils/vlm_chat_ui.py`、`utils/base_frame_grasp.py`、`utils/rs_kinematics/**`、`cpp_core/**`、`drivers/**`。
  2. 严禁修改既有 `--log` 与 `--observe-log` 的语义或 `config/default.yaml` 既有生产配置项（`yolo.custom_classes`、`grasp_pipeline.*`、`robot.*` 等）。
  3. 严禁豁免 `tests/test_gripper_safety.py` 或 `scripts/verify_sources.py`。
- **默认回退边界与 fail-closed 护栏**：
  1. `scene_3d.enabled` 与 `scene_3d.log_enabled` 默认均为 **`false`**；未传 `--scene-3d` 时主循环 100% 逐位不变；传 `--scene-3d` 但未传 `--scene-3d-log`（且未在 UI 点击录制）时零磁盘写入。
  2. **上电前 fail-closed（`exit 2`）**：
     - 单独传入 `--scene-3d-log` 而未传 `--scene-3d` → `parse_args()` 直接 `parser.error`（`exit 2`）；
     - `config/default.yaml` 中任一新增 `scene_3d` 字段非法（含 `edge_filter_mode` 非法枚举、`bool` 冒充数值、负数/NaN/越界）→ `prepare_live_startup` 报错 `return None`（`exit 2`，不触碰电机）。
  3. **运行期 fail-safe**：
     - 日志写盘（JSONL + PNG 关键帧）全在后台捕获 `OSError`/异常并写入 `warnings`，**绝不阻塞建图或主环、绝不向主线程抛异常**；关键帧有严格硬上限 `log_max_keyframes`（默认 `60` 组）防爆磁盘；
     - 几何原语拟合若遇退化点集（`<6` 点或面积为 0），安全回退至接地 AABB `box` 原语，绝不崩溃。

---

## 一、现状痛点与实测量化依据

基于 2026-11-29 实机 `--scene-3d` 浏览器截图复盘（红/黄/蓝木块 + 立放水瓶）及 `175053`/`181936` 实拍深度图原型对比，当前版本存在 4 类导致“连方块都看不清”的根因硬伤：

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | **方块四条真实棱边被啃出“一圈黑沟”**，物体只剩中间一坨碎点 | [scene_3d.py:495](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L495) 调用 `flying_pixels(dilate-erode > 15mm)`，把 25~40 mm 木块真实垂直侧壁误杀为飞点：实测 `175053` 删 `12.4%` 有效点、`181936` 删 `9.9%`；改用 **8 邻域深度支持滤波**（`tol=12mm, rel=2.5%, min_nbrs=3`）后仅删 `1.9% / 1.0%` 真孤立飞点，**物体前景点数暴涨 `+40.0%`（`1599→2239`）与 `+37.3%`（`2745→3768`）** | `T1`、`T2` |
| **P2** | **单物体被分水岭过切 + 追踪 ID 狂飙至 `O457`** | 11-29 实机截图实证：单瓶被劈成 `O434 (68×68×210)` + `O456? (23×20×178)`、蓝块被劈成 `O424 (53×54×25)` + `O453 (34×20×29)`；根因：① [scene_3d.py:1154-1197](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L1154-L1197) 高度带寻峰未检验平顶平坦度，把斜视侧壁/圆柱弧面当独立平台，且 [L1272](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L1272) `min_part_vox = min_voxels // 2` 放行残片；② [scene_3d.py:1361-1371](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L1361-L1371) `Object3DTracker` 对每帧闪烁的未确认噪点直接 `next_id += 1`，导致 ID 几秒内冲到 400+ | `T1`、`T2` |
| **P3** | **画面 90% 是雪花状惨白桌面点云 + 歪铁丝 AABB 框，没有真正的 3D 实心建模** | [scene_3d_ui.py:608-685](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L608-L685) 仅用 `GL_POINTS` 撒 2 万亮白桌面麻点与细线 AABB（木块摆斜框不贴边、背面全空、机械臂仅白折线）；原型实测 `175053`/`181936` 可直接拟合真色 OBB 方块与圆柱（并捕获关键防误判边界：`25×32×36 mm` 蓝块仅凭 `H>1.3W` 会误判圆柱，必须结合 `H>=75mm` 或圆-矩残差比拦截） | `T3`、`T4` |
| **P4** | **缺少 `--scene-3d-log` 诊断录包与自动热点统计**，实机复盘只能靠截图猜“哪里问题最多” | `Log/` 已有 `stop/`、`obs/`、`trace/`，但 `scene_3d` 尚无逐帧结构化指标流、异常自动抓拍与离线热点统计脚本 | `T1`、`T5` |

### 方案 A 改造前后对比与数据流示意

```text
  改造前（截图现状）:
    flying_pixels(啃烂四棱) ─▶ 分水岭过切(劈碎水瓶/蓝块) ─▶ Tracker空烧ID到O457 ─▶ 2万白雪花点+细铁丝框

  改造后（方案 A 实心建模 + 诊断录包）:
    深度图 ─▶ 8邻域保边去飞点(+38%物体点) + 保边双边平滑
           ─▶ 两遍去物拉平(0.1°) + 5帧空桌基线
           ─▶ 防过切聚类 + 待定池稳ID(O01/O02绝不乱涨)
           ─▶ 3D 实心原语拟合 (color_rgb + yaw_rad + OBB长方体 / 实心圆柱 / 挤出多面体)
                 ├─▶ WebGL2 meshProg 光照实心世界 (干净磨砂台面 + 真色实心方块/圆柱 + 立体圆柱机械臂 + 实心红盒)
                 │     (彩色点云退为可选叠加层，一键对照误差)
                 └─▶ Scene3DLogger (--scene-3d-log / UI录制) ─▶ Log/scene3d/<stamp>/{frames.jsonl, keyframes/, summary.json}
                                                                     └─▶ scene_3d_offline_viewer.py --analyze (问题热点榜)
```

---

## 二、分项实施规范（`T1..T6`）

### T1：`config/default.yaml` 与 `Scene3DConfig` 扩展配置与严校验（`~65 行`）

- **改动文件**：
  - [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L996-L1045)（在既有 `scene_3d:` 段内追加/调整参数，不改 `enabled: false` 与其他生产段）；
  - [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L142-L273)（`Scene3DConfig` + `parse_scene_3d_config`）。
- **新增 / 调整的 `scene_3d:` 配置项**：
  ```yaml
  scene_3d:
    # ... 既有项保持不变 ...
    edge_filter_mode: "neighbor_support"  # "neighbor_support"(默认保棱边) | "range"(旧flying_pixels) | "off"
    neighbor_tol_mm: 12.0                 # 8邻域支持绝对容差 (mm)
    neighbor_rel_tol: 0.025               # 8邻域支持相对容差 (2.5% * z)
    neighbor_min_count: 3                 # 至少 3/8 同面邻居才保留（角点保留、孤立/拉丝飞点剔除）
    depth_bilateral_smooth: true          # 有效深度保边双边平滑（削立体波纹、不跨>15mm边缘）
    watershed_split: false                # 默认关闭防单物过切（保留升级后的平顶校验，UI可一键开启）
    hide_unconfirmed_tracks: true         # 实时连续流默认隐藏未确认闪烁噪点（单帧离线自动显示）
    log_enabled: false                    # 默认关闭诊断录包；传 --scene-3d-log 或 UI 点击开启
    log_dir: "Log/scene3d"                # 相对 DevArm-Grasp 根路径
    log_keyframe_interval_s: 2.0          # 周期性关键帧保存最小间隔 (s)
    log_max_keyframes: 60                 # 单次会话关键帧硬上限（防占满磁盘）
  ```
- **向后兼容与严校验契约**：
  - `Scene3DConfig` dataclass 默认字段保持兼容既有 `test_scene_3d.py`（如 `edge_filter_mode="neighbor_support"`、`watershed_split=True` 在 dataclass 默认值中保持不变以兼容不读 YAML 的既有 `test_watershed_splits_touching_objects_and_trim_outliers`，而 `config/default.yaml` 中设 `watershed_split: false` 供实机安全默认）；
  - `parse_scene_3d_config` 严格校验：`edge_filter_mode` 必须在 `{"neighbor_support", "range", "off"}`；`neighbor_tol_mm ∈ [1.0, 100.0]`；`neighbor_rel_tol ∈ [0.0, 0.25]`；`neighbor_min_count ∈ [1, 8]`（int）；`log_keyframe_interval_s ∈ [0.2, 60.0]`；`log_max_keyframes ∈ [1, 500]`（int）；`bool` 混入数值立刻抛 `ValueError`。

---

### T2：`utils/scene_3d.py`（L3）保边去飞点、防过切平顶分水岭与待定池稳 ID 追踪（`~220 行`）

1. **8 邻域保边去飞点（`neighbor_support_filter`）+ 深度保边双边平滑（`_bilateral_valid_depth`）**：
   - 在 [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L406-L515) 新增纯函数：
     - `neighbor_support_filter(mm: np.ndarray, valid: np.ndarray, *, tol_mm: float = 12.0, rel: float = 0.025, min_nbrs: int = 3) -> np.ndarray`：纯 NumPy 8 方向切片偏移统计与中心像素深差 `<= max(tol_mm, rel * z)` 的有效邻点数 `cnt`，仅标记 `valid & (cnt < min_nbrs)` 为飞点；方块角点天然拥有 `≥3` 同表面邻点，**100% 消除方块周围黑沟**。
     - `_bilateral_valid_depth(mm: np.ndarray, valid: np.ndarray, *, d: int = 5, sigma_color_mm: float = 10.0, sigma_space: float = 2.0) -> np.ndarray`：仅在 `valid` 像素上计算加权双边滤波（先对 `~valid` 用最近有效邻填充或做归一化双边卷积，确保 `0` 洞绝不把边缘深度拉低、且不跨越 `>15 mm` 物体边界）。
   - 扩展 `DepthTemporalDenoiser.push(...)` 新增可选参数 `edge_filter_mode: str = "range"`（默认兼容旧调用方）、`neighbor_tol_mm=12.0`、`neighbor_rel_tol=0.025`、`neighbor_min_count=3`、`enable_bilateral: bool = False`，在 `_process_item` 透传 `cfg` 配置；统计字典保留 `flying_removed` 键名不变并新增 `edge_filter_mode`。

2. **加固防过切分水岭（[scene_3d.py:1099-1285](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L1099-L1285)）**：
   - `_grid_peaks`：
     - 空间峰间谷深门槛从 `14.0 mm` 提至 `18.0 mm`，窄颈收紧为 `dt_low >= 2.0 * vs_mm and dt_min <= 0.50 * dt_low`；
     - 高度带平台寻峰（`L1157-L1197`）新增 **平顶平坦度门禁**：`h_span >= 18.0 mm`，每个候选高度带连通域必须面积 `>= 9` 格且该区域内高度标准差 `std <= 6.0 mm`（彻底拒绝把水瓶弧面或斜视木块侧面当成第二个物体！），且两峰中心距 `>= min_dist_cells`、高度差 `>= 15.0 mm`；
   - `_watershed_split_grid`（`L1272`）：
     - 子块最小体素数由 `min_voxels // 2` 提高至 `max(4, min_voxels)`，杜绝把 `O456?` / `O453` 这类小残片从完整物体上劈下来；
   - 必须保证既有 `test_watershed_splits_touching_objects_and_trim_outliers`（两块平顶 `48mm`/`68mm` 方块）与 `scene_3d_offline_viewer.py --selftest` 100% 通过。

3. **待定池稳 ID 追踪（`Object3DTracker`，[scene_3d.py:1287-1393](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L1287-L1393)）**：
   - 将轨迹拆为两池：
     - `self.tracks: dict[int, dict]`：仅存放**已确认（或已分配公开 ID）的稳定目标**（公开 ID `1, 2, ...` → `O01, O02, ...`）；
     - `self._tentative: dict[int, dict]`：新出现候选先进待定池（临时编号 `T1, T2, ...`，`tentative_max_missed=2` 快速淘汰），**绝不递增 `self.next_id`**！
     - 当某个待定目标在最近 `confirm_m` 帧内累计命中 `>= confirm_n` 帧时，才晋升迁入 `self.tracks[self.next_id]` 并递增 `self.next_id`（若 `confirm_n <= 1` 直接晋升）；
   - 记录统计属性 `confirmed_created_total`、`tentative_dropped_total` 供日志监控 ID 抖动率；
   - 在 `extract_3d_objects` / `_process_item`：当 `cfg.hide_unconfirmed_tracks` 为真、开启 `track_enabled` 且 `seq >= tracker.confirm_n` 时，过滤掉未确认的瞬时闪烁目标（并在 `counts["unconfirmed_hidden"]` 中留痕）；离线单帧（`seq < confirm_n`）照常返回全部检出物体，保证 `test_real_181936_snapshot_replay_if_present` 与 `--selftest` 零回归。

---

### T3：`utils/scene_3d.py`（L3）方案 A 3D 实心几何原语重建（`~210 行`）

在 [extract_3d_objects](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py#L1414-L1710) 中新增 `fit_solid_primitive(pts_clean, rgb_clean, mask_xy, *, cfg, T_corr=None, semantic_label="", transparent_suspect=False, ground_cylinder=None) -> dict[str, Any]`，为每个 3D 物体构建标准、接地（`z_min = 0.0`）的实心几何体，同时**100% 保留原有 `id/center_xyz_m/min_xyz_m/max_xyz_m/size_wlh_m/n_voxels/...` 字段**：

1. **真实物体颜色（`color_rgb`）**：取 `rgb_clean` 逐通道中值 `[r, g, b]`（`0..1`），点不足时回退柔和中性灰 `[0.65, 0.72, 0.78]`。
2. **精确旋转最小外接长方体（OBB）与矩形填充率**：
   - 在 MAD 去离群后的 `c_pts_clean[:, :2]` 上算 `cv2.minAreaRect` 得到中心 `(cx, cy)`、边长 `w_obb <= l_obb`、长轴朝向 `yaw_rad` 与 4 个底面角点；
   - 用 `cv2.convexHull` 算 `fill_ratio = hull_area / max(w_obb * l_obb, 1e-6)`；
   - 稳健高度 `h_m = max(vs, float(np.percentile(c_h_clean, 97)))`（接地至 `z_min = 0.0`）。
3. **三类几何形体判别（含防误判硬规则）**：
   - **`"cylinder"`（实心圆柱体）**：满足以下任一即判为圆柱：
     - `transparent_suspect` 为真（优先复用 `ground_cylinder` 中心与半径，防透明水瓶深度偏远）；
     - `semantic_label` 含 `("bottle", "cup", "mug", "can", "tumbler", "cylinder")`；
     - **高柱判据**：`h_m >= 0.075` 且 `0.55 <= (w_obb / max(l_obb, 1e-6)) <= 1.0`；
     - **中高度圆-矩残差判据**：`h_m >= 0.055` 且 `0.72 <= (w_obb / max(l_obb, 1e-6)) <= 1.0` 且 2D Kåsa 拟合圆轮廓平均径向残差 `< 0.75 ×` 到 OBB 四边平均距离（**确保 `25×32×36 mm` 立放木块绝不误判为圆柱！**）；
     - **单视角半弧补全**：若圆柱非透明且 `w_obb < 0.78 * l_obb`（相机只扫到前半弧），令 `radius = 0.5 * l_obb`，沿相机水平视线方向将圆心向后推 `0.5 * (l_obb - w_obb)`，还原完整圆截面；
     - 输出 `primitive = {"type": "cylinder", "cx": cx, "cy": cy, "radius_m": r, "z_min_m": 0.0, "z_max_m": h_m}`。
   - **`"box"`（旋转实心长方体 OBB）**：非圆柱且 `fill_ratio >= 0.68`（覆盖标准方块/长方体/纸盒）：
     - 输出 `primitive = {"type": "box", "center_xyz_m": [cx, cy, 0.5 * h_m], "size_wlh_m": [w_obb, l_obb, h_m], "yaw_rad": yaw_rad, "corners_m": corners_8}`（8 顶点顺序与前端 `boxEdges` 一致：底面 4 点 `z=0`、顶面 4 点 `z=h_m`）。
   - **`"extruded"`（接地 2.5D 挤出实心多面体）**：异形件（L 形/多边形，`fill_ratio < 0.68`）：
     - 对 `mask_xy` 做 `cv2.findContours` + `cv2.approxPolyDP`（`eps = max(1.0, 0.010 / vs)` 格）转换为基座系 2D 顶点数 `4..24` 的 CCW 轮廓 `polygon_xy_m`；退化时回退 `"box"`；
     - 输出 `primitive = {"type": "extruded", "polygon_xy_m": poly_xy, "z_min_m": 0.0, "z_max_m": h_m}`。
4. **Object Dict 增补字段**：`color_rgb`、`shape_type`、`yaw_rad`、`obb_wlh_m`、`fill_ratio`、`primitive`（全部为纯 Python `float/str/list`，可直接 JSON 序列化给前端和第 2 阶段 Coal 碰撞/选边规划使用！）。

---

### T4：`utils/scene_3d_ui.py`（L4）CAD / RViz 级 WebGL2 光照实心渲染与日志控制卡（`~360 行`）

1. **新增 WebGL2 光照实体着色器 `meshProg`**（[utils/scene_3d_ui.py:398-460](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L398-L460)）：
   - 顶点输入 `layout(location=0) in vec3 a_pos`、`layout(location=1) in vec3 a_norm`，Uniform：`u_mvp`、`u_col (vec4)`、`u_light_dir (vec3)`；
   - 片元采用双面漫反射 + 半球环境光：`float ndl = abs(dot(normalize(v_norm), normalize(u_light_dir))); float lit = 0.38 + 0.62 * ndl; o_col = vec4(u_col.rgb * lit, u_col.a);`——零外部库，立现 CAD 立体光影！
2. **默认图层彻底告别“雪花桌面”**（[scene_3d_ui.py:152-168](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py#L152-L168)）：
   - 左侧 Displays 图层升级：
     - `☑ 干净台面与 10cm 标尺网格`（`dGrid`，新增深灰磨砂实心桌面平板 `z=-0.0015` + 清晰网格与工作区边框）；
     - `☑ 3D 实心物体模型 (OBB/圆柱/挤出)`（`dSolid`，**默认开启**）；
     - `☑ 立体机械臂与夹爪`（`dRobot`，**默认开启**）；
     - `☑ Gemini 305 实心红盒与视锥`（`dCamBox`，**默认开启**）；
     - `☑ 物体标注与轮廓棱线`（`dObj`，**默认开启**）；
     - `☐ 叠加去噪彩色点云`（`dDen`，**默认关闭**——需要核对点云贴合度时一键勾选，不再雪花糊脸！）；
     - `☐ 隐藏桌面灰点(仅前景点云)`（`dFgOnly`，勾选 `dDen` 时生效）；
     - `☐ 原始未去噪点云(对比)`（`dRaw`，默认关闭）；
     - `☐ 3D 实心占据体素`（`dOcc`，默认关闭；开启时渲染真 6 面光照小立方体，不再是平面圆点！）；
     - `☐ 背面阴影盲区 (UNKNOWN)`（`dUnk`，默认关闭）；
     - `☐ ESDF 避障热力切片`（`dEsdf`，默认关闭）。
3. **实体几何体网格生成器（纯 JS 工具函数）**：
   - `buildBoxMesh(corners8)`：由 OBB 8 顶点生成 6 面 12 三角形及准确外法向，渲染真色实心木块 + 亮边轮廓线；
   - `buildCylinderMesh(cx, cy, r, z0, z1, seg=24)`：生成 24 边柱体侧面 + 上下顶盖 + 上下圆环线；透明水瓶自动采用半透明青蓝实心柱（`alpha=0.55`）；
   - `buildExtrudedMesh(polyXY, z0, z1)`：生成接地多边形侧壁 + 顶底盖（按质心扇形/耳切三角化）；
   - `buildLinkCylinderMesh(p0, p1, radius)` + `buildJointOctaMesh(p, radius)`：将机械臂 7 段连杆画成**金属灰 3D 圆柱**（直径 `28→16 mm` 逐节收细）、关节画成**青色立体节点**、指尖画成**实体夹爪指片**、Gemini 305 画成**半透明实心红盒（`alpha=0.35`）+ 实线红框**。
4. **右侧新增「视觉处理选项」与「诊断日志录制」卡片**：
   - 视觉处理新增勾选框：`保边 8 邻域去飞点`（对应 `edge_filter_mode: "neighbor_support" | "range"`）、`保边深度双边平滑`（`depth_bilateral_smooth`）、`隐藏未确认噪点`（`hide_unconfirmed_tracks`）；
   - 诊断日志卡：实时展示录制状态（`录制中 / 未开启`）、目录名、`已录帧数 / 关键帧数`，提供 **「开始录制 / 停止录制」** 与 **「抓拍诊断帧」** 按钮（调用 `POST /api/options` `action: "start_log" | "stop_log" | "capture_keyframe"`）。

---

### T5：`Scene3DLogger` 诊断录包、`scripts/main.py` `--scene-3d-log` 挂载与 `--analyze` 热点诊断（`~220 行`）

1. **`Scene3DLogger`（内置于 [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py)）**：
   - 构造与生命周期：`start(base_dir)` 创建 `Log/scene3d/<YYYYMMDD-HHMMSS>/` 与 `keyframes/` 子目录；`record_frame(snap, color_bgr, depth_mm, K, T_cb, T_he, q6, *, force_keyframe=False)`；`stop() -> Optional[Path]` 写出最终 `summary.json` 并关闭文件句柄；
   - **逐帧轻量指标流 `frames.jsonl`**：每帧 1 行（`<2 KB`），记录 `seq`、`ts_wall`、`latency_ms`、`q6_deg`、`plane`、`denoiser`、`ref`、`counts`、`tracker`（`confirmed_created_total`、`tentative_dropped_total`）、`objects`（仅轻字段：`id/confirmed/shape_type/obb_wlh_m/yaw_rad/center_xyz_m/n_voxels/fill_ratio/top_clipped/transparent_suspect`）、`warnings`、`keyframe_saved`；
   - **智能关键帧抓拍 `keyframes/kf_<seq:06d>/`**：
     - 触发条件（且未超过 `log_max_keyframes`）：① 首帧必抓；② 手动点击「抓拍诊断帧」；③ 距上次关键帧 `>= log_keyframe_interval_s`；④ **异常自动抓拍**（`plane_ok=False`、`ref_state="invalidated"`、相邻帧物体数跳变 `|Δn| >= 3`、出现新告警）；
     - 文件结构严格兼容 `--snapshot`：`snapshot.png`、`depth_mm.png`（16-bit 无损）、`info.json`（含 `K`、`T_cam2base`、`T_hand_eye`、`q_deg`、`plane_stats`、`objects`、`options`、`trigger_reason`）；
   - **`Scene3DWorker` 集成**：构造时若 `cfg.log_enabled` 为真自动 `start_logging()`；提供 `start_logging()` / `stop_logging()` / `request_keyframe_capture()` / `log_status()` 线程安全接口，`close()` 自动刷盘 `summary.json`。
2. **[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L353-L378), [L642-L660](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L642-L660), [L834-L860](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L834-L860)**：
   - 新增 CLI 参数 `--scene-3d-log`（`action="store_true"`）；
   - 在 `_apply_launch_profile` 校验：若传 `--scene-3d-log` 但未传 `--scene-3d` → `parser.error`（`exit 2`，fail-closed）；
   - 在上电前初始化 `Scene3DWorker` 时，若 `args.scene_3d_log` 为真，设置 `_eff_s3d.log_enabled = True`，打印日志落盘路径 `[Scene3D] 诊断日志已开启: <dir>`。
3. **[scripts/analysis/scene_3d_offline_viewer.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py) 新增 `--analyze <dir>` 自动问题热点报告**：
   - 新增 `--analyze <Log/scene3d/stamp>` 参数（与 `--snapshot` / `--selftest` 互斥），纯离线读取 `frames.jsonl` + `keyframes/`，打印结构化**问题热点体检单**：
     - 总帧数、耗时 `P50 / P95 / Max (ms)`；
     - 桌面拉平成功率、原始/拉平倾角 `P95`、MAD `σ P95`；
     - 边缘滤除率均值（立即发现是否误啃边）；
     - **追踪稳定性指标**：`平均同框物体数`、`总创建正式 ID 数`、**`ID 抖动比 = created_ids / avg_objects`**、`待定池拦截闪烁数`；
     - 每个常驻物体 `O01/O02...` 的形体分类稳定性（`box/cylinder/extruded` 占比）、尺寸均值与标准差 `±std(W/L/H) mm`、`top_clipped / transparent` 触发占比；
     - **Top 问题热点结论列表**（自动高亮如 `🔴 桌面拟合失败率>5%`、`🟡 ID 抖动比>2.0`、`🟡 物体尺寸抖动>10mm`）以及可直接复制执行的异常关键帧 `--snapshot` 回放命令。

---

### T6：离线单测增补（[tests/test_scene_3d.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d.py)）与白名单注释同步（`~180 行`）

- **在 [tests/test_scene_3d.py](file:///mnt/rebot/rebotRS/tests/test_scene_3d.py) 保留全部 12 项既有测试全绿，新增 6 项离线单测**：
  1. `test_neighbor_support_preserves_block_edges_over_range_filter`：合成 30 mm 高方块桌面深度图，断言 `neighbor_support_filter` 剔除孤立飞点且方块前景点留存率显著高于旧 `range` 模式（无四周黑沟）；
  2. `test_watershed_no_oversplit_on_sloped_cylinder_or_single_block`：合成单个斜视高圆柱与单个斜视木块，开启 `watershed_split=True` 断言均保持为 **1 个完整物体**（零过切）；
  3. `test_tracker_tentative_pool_prevents_id_explosion`：连续 50 帧保留 2 个真物体并在每帧随机位置注入 1~2 帧瞬时噪点，断言结束时 `tracker.next_id <= 4`（真物体稳为 `O01 / O02`），`tentative_dropped_total >= 20`；
  4. `test_solid_primitive_box_cylinder_extruded_classification`：分别测试：① 旋转 30° 木块 → `"box"` 且 OBB 短长边误差 `<8 mm`、角度误差 `<6°`；② `25×32×36 mm` 立放蓝块 → **必须判 `"box"`（防误判圆柱）**；③ `Ø64×180 mm` 立柱 → `"cylinder"` 且半径误差 `<8 mm`；④ L 形物体 → `"extruded"` 且 `len(polygon_xy_m) >= 5`；
  5. `test_scene_3d_logger_jsonl_keyframes_and_analyze_report`：用 `tempfile.TemporaryDirectory` 跑 `Scene3DWorker(log_enabled=True)` 处理多帧（含人工异常帧），断言写出 `frames.jsonl`、`keyframes/kf_*/{snapshot.png,depth_mm.png,info.json}`、`summary.json`，且 `scene_3d_offline_viewer.py --analyze <dir>` 返回码 `0` 并输出热点摘要；
  6. `test_cli_scene_3d_log_fail_closed`：`main.py::parse_args(["--scene-3d-log"])` 必抛 `SystemExit(2)`，`parse_args(["--scene-3d", "--scene-3d-log"])` 正常开启；同时更新 `test_real_181936_snapshot_replay_if_present` 验证实机水瓶输出 `shape_type == "cylinder"` 与合法 `primitive`、`color_rgb`。
- **同步白名单注释**：
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L239) 与 [L505](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L505)：在 `config/default.yaml` 与 `scripts/main.py` 注释块补齐 `20261129-01` 说明。

---

## 三、验收门禁、分阶段灰度与交付复用清单

### 3.1 离线自动化门禁（零真机依赖，全部退出码 `0` 才可交付）

```bash
cd /mnt/rebot/rebotRS

# 1. 语法编译检查
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/utils/scene_3d.py \
  reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py \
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

# 5. 定向回归测试（18 项 scene_3d 单测 + 融合启动 + VLM + 夹爪安全）
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  tests/test_scene_3d.py \
  tests/test_fused_launch.py \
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
- `scene_3d_offline_viewer.py --selftest` 退出码 `0`；
- `tests/test_scene_3d.py` 全部 `18` 项通过（0 skipped、0 failed），全量 `pytest tests/` 0 failed；
- `cpp_core/`、既有抓取规划/控制模块零新增变动。

### 3.2 分阶段实机只读灰度验证（Stage A → B → C）

| 阶段 | 启动命令与现场条件 | 验收判据 |
|---|---|---|
| **Stage A（零上电离线回放）** | `cd reference/reBot-DevArm-Grasp && /home/knox/miniforge3/envs/rebot/bin/python scripts/analysis/scene_3d_offline_viewer.py --snapshot Log/stop/20261128-181936_light_blue_coffee_cup --port 8766` | 打开 `http://127.0.0.1:8766`：开屏即为干净磨砂台面 + **真色 3D 实心木块（OBB 贴边）与实心圆柱水瓶** + 立体金属机械臂与半透明红盒 Gemini 305（无雪花桌面）；勾选“叠加彩色点云”可见方块四周黑沟消失、点云严丝合缝包裹在实心体表面 |
| **Stage B（真机只读 `ready` 建模 + 诊断录包，不下发抓取）** | 有支撑启动：`cd reference/reBot-DevArm-Grasp && /home/knox/miniforge3/envs/rebot/bin/python scripts/main.py --scene-3d --scene-3d-log`（停在 `ready` 摆黄/蓝/红木块与立放水瓶，观察 30 秒并点 1 次“抓拍诊断帧”后按 `Q` 退出） | ① 每个木块与水瓶均为完整单一实心体，不再劈成两半；② 连续运行 30 秒 ID 稳在 `O01~O05` 内绝不飙升；③ 退出后运行 `python scripts/analysis/scene_3d_offline_viewer.py --analyze Log/scene3d/<stamp>`，输出完整延迟/倾角/ID 抖动比/尺寸波动热点报告，且关键帧可直接回放 |
| **Stage C（并发抓取协同与资源回收）** | 同 Stage B 命令，按标准木块执行 1 次安全抓取后按 `Q` 退出 | ① 500 Hz 实时环与急停无回归；② 运动期自动暂停刷新、回 `ready` 后无拖影；③ 退出时 `summary.json` 完整落盘、端口与线程零残留 |

### 3.3 交付复用清单要求（执行交付时必填）

交付报告必须附如下复用清单表，明确列出实际复用的既有文件、符号、行号与改动说明：

| 复用资产 | 来源文件与行号 | 复用方式 / 改动说明 |
|---|---|---|
| L3 3D 建模管线与工作线程 | [utils/scene_3d.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d.py) (`DepthTemporalDenoiser` L406、`_grid_peaks` L1099、`_watershed_split_grid` L1204、`Object3DTracker` L1287、`extract_3d_objects` L1414、`Scene3DWorker` L1906) | 原地扩展保边 8 邻域去飞点、平顶防过切、待定池稳 ID、实心原语拟合与 `Scene3DLogger`，不另起新文件 |
| 桌面拟合、MAD 噪声与离群裁剪 | [utils/base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py) (`mad_sigma` L115、`trim_outliers` L122、`flying_pixels` L130、`fit_table_plane_base` L458、`apply_plane_correction` L541) | 原文件零改动；`range` 回退模式与平面拉平继续直接复用 |
| RS 机械臂 FK 与关节位置 | [utils/rs_kinematics/model.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rs_kinematics/model.py) (`RobotModel.joint_origins` L172、`placement` L163) | 原文件零改动；复用连杆端点坐标驱动 3D 立体圆柱连杆渲染 |
| L4 回环 WebGL2 服务器与三栏界面 | [utils/scene_3d_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ui.py) (`Scene3DServer` L889、WebGL2 渲染循环 L551-L716) | 原地新增 `meshProg` 光照着色器、实心原语/立体连杆网格构造与诊断日志控制卡，二进制协议 `S3D1` 零破坏 |
| CLI 冲突门禁与离线回放入口 | [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) (`_apply_launch_profile` L353-L378、`parse_args` L642-L660)、[scripts/analysis/scene_3d_offline_viewer.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/scene_3d_offline_viewer.py) | 沿用既有 `--scene-3d` 校验范式追加 `--scene-3d-log`，离线脚本原地追加 `--analyze` |
