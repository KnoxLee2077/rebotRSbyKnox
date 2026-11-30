# SWE 任务书 `20261127-05`：Pick-and-Place 三档抓放闭环与连续自动清桌（含 C++ / Python 分工定稿）

## 0. 前置信息、架构裁决与硬红线

| 项目 | 规范值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（严禁用系统裸 `python3`） |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与安全规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) |
| 基线提交 | `b50dbd2`（`feat/cpp-rt-core`；`verify_sources.py` 10/10 绿，`main.py` 已瘦身至 1174 行，全局双路实时预览与 `--fast` `4.43~5.58 s` 抓取已就位） |

### 0.1 核心架构裁决：为什么本单 **0 行新增 C++**，直接复用现有 C++ 内核 + Python L3/L4 编排

严格对照 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L58-L74) §3「C++ 准入六条」并逐行核实 [smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L390-L625) 与 [bindings_traj.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_traj.cpp#L50-L130) 后定稿如下：

1. **现有 L1 C++ 运动内核已经完全覆盖抓放全部重载轨迹，可直接 0 改动复用**：
   - **引擎 B `IkPlannerCore::planBlendedLiftReturn(T_goal, qa, q_seed_fallback, lcfg)`**（[smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L496-L625)，Python 绑定 [bindings_traj.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_traj.cpp#L80-L130)）：接口接受**任意 4×4 位姿 `T_goal`**（并未写死 `ready`），且 `pregrasp_offset_m`、`min_lift_m`、`t_lift_min_s`、`fold_start_frac`、`j1_v_escape`、`drift_xy_m`、`dip_z_m` 已全量绑定到 `lcfg`！
     - **复用 ①（抓后直飞托盘上方 `grasp → pre_place`）**：把 `T_pre_place` 传入 `plan_blended_lift_return`，原生一步产出“锁 J1 纯垂直起拔 ≥65 mm → 80% 高度叠加收臂 → 100% 高度叠加 J1 高空甩向托盘 → 零停顿直落 `T_pre_place`”闭式 `(Q, V, A)` 轨迹（带全量 `checkPointsBatch` 桌面净空与限速门禁），每把直接省去先回 `ready` 再出发的 ~2.2~2.8 s；
     - **复用 ②（松爪垂直越壁脱出并顺滑回位 `place → ready`）**：把 `T_ready` 传入 `plan_blended_lift_return` 并设 `pregrasp_offset_m = max(tray_wall_m + exit_clear_m, 0.085)`、`min_lift_m = max(tray_wall_m + 0.045, 0.065)`、`fold_start_frac = 0.85`（此时 `s5(0.85) = 97.3%` 起拔完成），锁死 J1 先完全越出盘口再融合回 `ready`，绝不扫翻浅口托盘。
   - **引擎 A `IkPlannerCore::planPhaseSyncPtp(T_goal, qa, q_seed, ccfg)`**（[smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L390)）：
     - **复用 ③（`pre_place → place` 控速竖直轻放）**：设 `phase_sync=False` + `max_line_dev_m=0.004` + 柔速 `place_descend_lin_vel_m_s=0.06 m/s`，经 500 Hz `RtLoopCore` 丝滑轻放防砸盘；
     - **复用 ④（保守两段中转 `ready → pre_place`）**：直飞门禁拒批或灰度关直飞时，无缝降级为 `plan_phase_sync_ptp(phase_sync=True)` 高速无粘滑转运。
   - **500 Hz `RtLoopCore` + `vision_cloud_core`**：透明承担底层实时下发与点云计算，零改动。
2. **新增逻辑属于 L3/L4 轻量编排（< 0.5 ms），禁止违例进 C++**：
   - 托盘路由、2×2 错位槽位、放置区屏蔽、视觉托盘中心解算与连续清桌循环均不满足“单把 ≥10 ms 或 500 Hz 环内（准入规则 1）”和“接口稳定两周以上（准入规则 2）”；用 Python 实现可快速联调、零重编成本、100% Mock 离线覆盖。
   - 仅当未来引入“多障碍物 3D 实时避障采样规划（≥10 ms）”或“500 Hz 阻抗贴盘柔顺放物”时，再按准入六条立项 C++。

### 0.2 严禁触碰的红线与默认回退边界

- **严禁改动**：`cpp_core/**` 全部 C++/CMake 文件（本单 0 改动、0 重编）；`reference/reBotArm_control_py/**` 全部上游真源；`provenance/upstream-lock.json` 锁定的未登记文件（如 `scripts/graspnet_camera_demo.py`、`utils/transforms.py`）；`config/default.yaml` 中所有既有抓取/控制参数（`grasp_pipeline.grasp.*`、`robot.*`、`global_camera.*`、`estop.*`）。
- **严禁破坏既有行为**：`config/default.yaml` 新增 `pick_and_place:` 节默认 `enabled: false`；未传 `--place` / `--auto-clear` 时，`G` 键仍执行原有“抓取 → 回 `ready` 保持 → 按 `U` 松爪”，680+ 项既有测试与原有 `yolo.custom_classes` 词表**逐位不变**。
- **电机与机械安全底线（[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §4）**：
  1. 任意放置腿（规划/IK/限位/直线偏差/移载/下放）失败时**严禁半空松爪**——必须保持闭合状态携物安全退回 `ready`（若已在低位无法退回则刚性保持原地并提示操作员）；
  2. 全程每段运动均受 `EStopAbort` 与 `_estop_ctx(...)` 守护，连续清桌循环必须支持 `Esc` / `Q` / `Ctrl+Space` 立刻中断，且受 `max_cycles` 与 `max_consecutive_failures` 硬上限熔断；
  3. 腕部 `camera_bracket` 碰撞包络尚未开启，放置姿态**锁定俯视或浅倾角（0°~25°）**，严禁 >35° 大斜角插盘；所有下放目标高度强制受 `fingertip_floor_drop_m` 与 `palm_housing_floor_drop_m` 护栏约束。

---

## 一、现状核查、设计痛点与量化依据

| 编号 | 现状/核心痛点 | 源码与实测量化依据 | 对应任务 |
|---|---|---|---|
| `P1` | 现有主链只有 Pick-and-Hold，抓完回 `ready` 等人工按 `U`，无放置位数据结构、分拣路由、盘内错位落点与屏蔽区概念 | [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3337-L3405) 抓后硬连 `_move_ready_blended` / `_move_ready_g`；[base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L639-L681) 与 [global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L868-L986) 仅过滤 `reach` 与 `j1_margin`，若直接循环会**反复抓取已放进盘内的物体或直接去抓托盘本身** | `T1` |
| `P2` | 若抓完先回 `ready` 再飞托盘，每把多走一趟折返浪费 ~2.2~2.8 s；而直接低空横甩 J1 会撞翻浅口托盘（边高 20~35 mm）或碰腕部 Gemini 305 支架 | 2026-11-27 战报（[20261127-02](file:///mnt/rebot/rebotRS/docs/taskbooks/20261127-02_handover_20261127_fast_grasp_and_backlog.md)）实测 `--fast` `C²` 纯抓回 `4.43 s` / `S6` 中位 `5.58 s`；核查 [smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L496-L625) 确认 `planBlendedLiftReturn` 支持任意 `T_goal` 与可配 `min_lift_m`/`fold_start_frac`，可一步直飞 `T_pre_place` 及垂直越壁回 `ready` | `T2` |
| `P3` | 浅口收纳托盘/盒子在桌面上可能被人工微挪位置，纯静态坐标容易撞盘壁；同时把 `"tray"` 直接加进默认 `yolo.custom_classes` 会污染普通抓取模式 | 全局相机已完成鱼眼内参 + 借桥标定（`global_ptp=5.3 mm`, `rt=0.2 mm`, `imgsz=1280` 检出稳定）；[global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L381-L419) `predict_global_frame` 与 [global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L925-L939) 射线求交可直接解算托盘基座 `(x, y)`，且动态词表应按模式在内存临时合并并同步加入 `exclude_classes` | `T3` |
| `P4` | 桌面多物清桌目前需要每把人工盯屏按 `G`；且 [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L810-L1140) 的 `G` 键代码内联在主事件循环中，连续循环若复制代码会违反复用红线，且循环中反复挂载/刚化 Free-J1 会白白增加 ~0.3 s/把抖动 | [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L810-L1140) 已拆层至 `side_session` + `global_cam_flow`，把单轮抓取封装为统一回调后，连续清桌循环在 `utils/place_flow.py` 内零重复编排，且整趟清桌期间保持刚性、收尾统一重挂 Free-J1 | `T4` |
| `P5` | 仓库执行严格 L0~L5 AST 分层门禁与上游白名单审计，新增 `utils/` 模块未登记会导致 CI 失败 | [test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L17-L28)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L24-L31)、[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L14-L55) 要求新模块三处同步登记并配全量离线 Mock 单测 | `T5` |

### 抓放轨迹安全剖面示意图（复用 C++ 引擎 A / B）

```text
高度 Z (base)
  ^
  |    [Step 1: C++ planBlendedLiftReturn(T_pre_place)]     [Step 4: C++ planBlendedLiftReturn(T_ready)]
  |        (锁J1垂直起拔>=65mm -> 高空收臂+甩J1)                (锁J1垂直越壁>=85mm -> 融合回ready)
  |           .-------- 高空移载走廊 ---------.                       .---------> Ready
  |          /                                 \                     /
  |   z_pre |                                   v                   ^ z_exit (>= wall + 60mm)
  |         |                              [T_pre_place]            |
  |         |                                   |                   |
  |         |                         Step 2 控速竖直轻放            | 纯垂直脱出(J1锁死)
  |         |                         (0.06 m/s, 直线偏差<=4mm)     |
  |  wall --|------------------------------+----+-------------------+----+--- 浅口托盘壁 (20~35mm)
  |  place -|   [Grasp 闭爪抓牢]            |  [T_place] -> Step 3   |    |
  |  table =|===+==========================+=== 松爪 + 停稳 0.12s ===+====+=== 桌面 table_z
  +---------+-----------------------------------------------------------------> 水平径向 / J1 方位
             抓取区 (工作面)                 放置区 (自动注入 exclude_zones，防复抓死循环)
```

---

## 二、分项实施规范（`T1..T5`）

### `T1`：L3 放置几何、路由、槽位与屏蔽区内核（`~280 行`）

1. **新建 L3 模块**：`reference/reBot-DevArm-Grasp/utils/place_plan.py`（严格 L3：只允许 import 标准库、`numpy`、`json`、`pathlib` 及 L0/L1/L3 模块如 `utils.base_frame_grasp`、`utils.global_cam_bridge`、`utils.transforms`；**严禁 import L2/L4**）：
   - **数据结构**：
     - `DropZone`：`name: str`、`xy_base_m: tuple[float, float]`、`tray_wall_m: float = 0.035`、`tray_bottom_m: float = 0.005`、`exclude_radius_m: float = 0.13`（或可选矩形 `exclude_half_xy_m: Optional[tuple[float, float]] = None`）、`grid_shape: tuple[int, int] = (2, 2)`、`slot_spacing_m: float = 0.055`、`yaw_rad: float = 0.0`、`match_keywords: tuple[str, ...] = ()`、`source: str = "static"`（`"static" | "taught" | "dynamic_global" | "dynamic_wrist"`）。
     - `PlacePosePlan`：`zone: DropZone`、`slot_index: int`、`slot_xy_m: tuple[float, float]`、`T_pre_place: np.ndarray`、`T_place: np.ndarray`、`T_exit: np.ndarray`、`tilt_deg: float`、`z_floor_guard_m: float`、`q_pre_seed: Optional[np.ndarray]`、`q_place: Optional[np.ndarray]`、`q_exit: Optional[np.ndarray]`、`ok: bool`、`reason: str`。
     - `PlaceConfig`：统一承载 `enabled`、`mode`（`"static" | "dynamic"`）、`zones_file`（默认 `"config/place_zones.json"`）、`default_zone`、`zones: dict[str, DropZone]`、`direct_carry_from_grasp: bool = True`、`place_tilt_sweep_deg: tuple[float, ...] = (0.0, 15.0, 25.0)`、`object_height_m: float = 0.035`、`release_height_m: float = 0.022`、`pre_clear_m: float = 0.090`、`exit_clear_m: float = 0.060`、`place_descend_lin_vel_m_s: float = 0.06`、`place_descend_min_duration_s: float = 0.70`、`pre_place_settle_s: float = 0.08`、`place_settle_s: float = 0.08`、`release_settle_s: float = 0.12`、`carry_vel_scale: float = 1.35`、`exit_vel_scale: float = 1.50`、`slot_overflow_policy: str = "wrap"`（`"wrap" | "stop"`）、`dynamic_vision` 子配置（`tray_classes`、`tray_routing`、`min_area_px`、`max_reach_m`、`min_reach_m`、`refresh_each_cycle`、`fallback_static`）、`auto_clear` 子配置（`max_cycles: int = 12`、`max_consecutive_failures: int = 2`、`inter_cycle_settle_s: float = 0.25`）。
   - **核心函数**：
     - `parse_place_config(cfg: dict[str, Any], *, project_root: Optional[Path] = None) -> PlaceConfig`：严格参数校验（负数高度/速度、`place_tilt_sweep_deg` 超出 `[0, 35]`、非法 `mode` / `slot_overflow_policy`、未知 `default_zone` 均抛 `ValueError`）；若 `zones_file` 存在则自动加载并覆盖/合并已教示托盘（标记 `source="taught"`）。
     - `load_taught_zones(path: Path) -> dict[str, DropZone]` 与 `save_taught_zone(path: Path, zone: DropZone) -> Path`：原子写 JSON（先写 `.tmp` 再 `replace`），格式带 `schema: "rebotrs-place-zones-1"` 与时间戳。
     - `route_drop_zone(class_name: str, zones: dict[str, DropZone], default_zone: str, *, forced_zone: Optional[str] = None) -> DropZone`：优先 `forced_zone` → 再按**不区分大小写的关键词子串**匹配 `zone.match_keywords`（天然兼容 `20261127-02` P1 的 `red rectangular block` ↔ `small red block` 跳类）→ 未命中回退 `default_zone`。
     - `compute_slot_xy(zone: DropZone, slot_index: int) -> tuple[float, float]`：围绕 `zone.xy_base_m` 按 `grid_shape = (rows, cols)`、`slot_spacing_m` 及 `zone.yaw_rad` 生成中心对称错位落点（如 2×2 在 `±0.0275 m` 四角，避免方块堆叠倾倒）。
     - `build_place_poses(zone: DropZone, slot_index: int, *, table_z_m: float, place_cfg: PlaceConfig, grasp_cfg: dict[str, Any], ik_check: Optional[Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]]] = None, q_seed_base: Optional[np.ndarray] = None) -> PlacePosePlan`：
       - **复用既有几何真源**：直接复用 [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1076-L1120) 的 `_tcp_rotation_top_down` / `_tilted_rotation` 与 [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1291-L1323) 的 `fingertip_floor_drop_m` + `palm_housing_floor_drop_m`；
       - 计算底板硬护栏：
         `tray_floor_z = table_z_m + zone.tray_bottom_m`；
         `z_floor_guard = tray_floor_z + max(fingertip_floor_drop_m(R, tip_beyond, fht) + tip_clear, palm_housing_floor_drop_m(R) + 0.009)`；
         `z_place = max(tray_floor_z + place_cfg.release_height_m, z_floor_guard)`；
         `z_pre = max(z_place + 0.06, table_z_m + zone.tray_wall_m + place_cfg.object_height_m + place_cfg.pre_clear_m)`；
         `z_exit = max(z_pre, table_z_m + zone.tray_wall_m + place_cfg.exit_clear_m)`；
       - 按 `place_cfg.place_tilt_sweep_deg`（默认 `[0.0, 15.0, 25.0]`）由竖直到浅倾依次构造 `R`（夹爪开合轴垂直于底座→托盘径向或沿 `zone.yaw_rad`），用把 `q_seed_base[0]` 替换为 `j1_needed_rad(slot_xy)` 后的引导种子逐一调用 `ik_check` 验证 `T_pre_place` → `T_place` → `T_exit` 三点同分支可达，取最小倾角可行解；若无 `ik_check`（纯离线几何测试）则直接返回 `tilt_deg=0.0` 的位姿三元组。
     - `point_in_exclude_zones(xy_base: tuple[float, float], exclude_zones: Sequence[Any]) -> Optional[str]`：支持 `DropZone` 或轻量 dict `{name, xy_base_m, exclude_radius_m, exclude_half_xy_m}`，命中返回区名，否则 `None`。
     - `is_excluded_class(class_name: str, exclude_classes: Sequence[str]) -> bool`：大小写无关精确/规范化匹配（避免抓托盘）。
     - `detect_dynamic_trays_from_global(...) -> list[DropZone]`：**Tier ② 纯 L3 解算器**（详见 `T3`）。

2. **扩展既有 L3 过滤与渲染（向后 100% 兼容，默认参数为空元组）**：
   - [global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L868-L1028)：
     - `evaluate_global_detections(...)` 与 `select_global_lookat_target(...)` 追加可选关键字参数 `exclude_zones: Sequence[Any] = ()`、`exclude_classes: Sequence[str] = ()`；
     - `stats` 新增 `"dropped_zone": 0`、`"dropped_tray": 0`；
     - 在射线求交之前先判 `is_excluded_class`（仍计算 `xy_base_m` 便于日志展示，但标记 `status="tray"`, `reason="TRAY"` 跳过抓物）；求交后判 `point_in_exclude_zones`，命中标记 `status="drop_zone"`, `reason=f"DROP-ZONE:{zone_name}"` 跳过抓物。
   - [global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L1174-L1262)：
     - `render_global_overlay(...)` 追加可选关键字参数 `drop_zones: Sequence[Any] = ()`、`zone_counts: Optional[dict[str, int]] = None`；
     - 复用 [project_table_ring_px](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L1030-L1110) 的投影变换逻辑（抽出小辅助 `_project_table_polyline_px(pts_base, intr, T_global2base)` 供圆环与托盘区共享，不复制投影代码），在右窗全局图以青色/紫色绘制每个放置区边界圆、标签 `name [n/cap] (static|dyn)`，并将 `status in ("drop_zone", "tray")` 的检测框按青灰/蓝灰区分标注。
   - [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L639-L681)：
     - `select_grasp_within_reach(...)` 追加可选关键字参数 `exclude_zones: Sequence[Any] = ()`、`exclude_classes: Sequence[str] = ()`（返回三元组 `(best, reach_m, dropped)` 契约不变）；命中 `exclude_classes` 或 `point_in_exclude_zones((p[0], p[1]), exclude_zones)` 的候选直接剔除并计入 `dropped`。

---

### `T2`：Tier ① 固定/教示放置闭环——复用既有 C++ 引擎（`~290 行`）

1. **最小无破坏扩展既有 L4 模块**：
   - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1651-L1748)：
     - 将 `_move_ready_blended` 的内核抽出为共享函数 `_blended_lift_to_pose(controller, grasp_driver, T_goal: np.ndarray, *, max_joint_vel=0.9, table_z_m=None, vel_scale: Optional[float] = None, pregrasp_offset_m: Optional[float] = None, min_lift_m: Optional[float] = None, t_lift_min_s: Optional[float] = None, fold_start_frac: Optional[float] = None, q_seed_fallback: Optional[np.ndarray] = None, trace_tag: str = "return_blended_arc", log_prefix: str = "[Blended] 回程三合一") -> Optional[float]`；
     - 原 `_move_ready_blended(...)` 保留完全相同签名，内部仅构造 `T_ready` 后直接委托 `_blended_lift_to_pose(...)`（既有调用零变更）；
     - 注意：`q_seed_fallback` 非 `None` 时传给 `bun["core"].plan_blended_lift_return(T_goal, qa, q_seed_fallback, lcfg)`（跨大角 J1 飞托盘时传入 `plan.q_pre_seed`，防止 `qa` 种子翻腕）。
   - [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2768-L2850) 与 [L3337-L3405](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3337-L3405)：
     - `_execute_grasp(...)` 仅增加 1 个默认参数 `skip_return_ready: bool = False`；
     - 在 [L3337](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3337) 之前加入：`if skip_return_ready and bool(attempt_res["ok"]) and not held: ...` → 记录 `rep["holding_at_grasp"] = True` 并直接 `return True`（仅在**确认抓牢且未低位故障保持**时跳过回 `ready`；若 `empty_grasp`、`wrap_check_fail` 或 `skip_return_ready=False`，仍 100% 走原链回 `ready`）。
   - [side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L3073-L3192)：
     - `execute_planned_grasp_stage(...)` 新增可选参数 `skip_return_ready: bool = False`、`remount_free_j1_on_done: bool = True`（均保持旧默认）；透传 `skip_return_ready` 给 `ops.execute_grasp(...)`，并在返回字典追加 `"grasp_ok": bool(_grasp_ok)`、`"holding_at_grasp": bool(exec_report.get("holding_at_grasp", False))`、`"held_low": bool(held_low)`、`"class_name": str(best.class_name)`、`"estop_triggered": bool(exec_report.get("estop_triggered", False))`（既有 4 键保持不变）。

2. **新建 L4 模块**：`reference/reBot-DevArm-Grasp/utils/place_flow.py`（严格 L4：可 import L0~L4，不得被 L0~L3 反向 import）：
   - **`PlaceSessionState`**：持有 `place_cfg`、`active_zones: dict[str, DropZone]`、`slot_counts: dict[str, int]`、`forced_zone: Optional[str]`、`history: list[dict[str, Any]]`，并提供 `active_exclude_zones()` 与 `active_exclude_classes()` 方法统一供全局/腕部筛选与双屏叠加读取。
   - **`execute_place_sequence(...) -> dict[str, Any]`（Tier ① 核心闭环）**：
     - 输入：`controller, grasp_driver, ready_cfg, cfg, grasp_cfg, place_state, class_name, *, holding_at_grasp: bool, table_z_m: float, j1lead_cfg=None, dry_run: bool = False, log=print`。
     - **Step 0（路由 + 槽位 + 满格策略 + 三点 IK 预检）**：
       - 调用 `place_plan.route_drop_zone` → 检查 `slot_counts[z.name]` vs `rows * cols`（若 `slot_overflow_policy == "stop"` 且已满则拒绝放置并走携物回 `ready`）；
       - 调用 `place_plan.build_place_poses(..., ik_check=make_controller_ik_check(controller), q_seed_base=q_ready_seed)` 验证 `T_pre_place / T_place / T_exit` 三点 IK 全可达；
       - `dry_run=True` 时仅打印规划坐标/倾角/高度并返回 `{"ok": True, "dry_run": True, ...}`，零电机指令；
       - 若 `not plan.ok`：**严禁松爪**，立即调用 `_safe_return_holding_to_ready(...)`（`_move_ready_blended` → fallback `post_grasp_lift + _move_ready_g`）携物退回 `ready`，打印 `[Place][WARN] 托盘不可达（<reason>），已携物退回 ready，按 U 手动松爪`，返回 `{"ok": False, "reason": plan.reason, "returned_ready": ...}`。
     - **Step 1（高空移载 `grasp/ready → T_pre_place`）**：
       - `_estop_ctx(f"Place: carry to {zone.name}#{slot_idx}")` + `_trace_mark(grasp_driver, "place_carry")`；
       - **快速直飞路径**（当 `holding_at_grasp` 且 `place_cfg.direct_carry_from_grasp`）：直接调 `_blended_lift_to_pose(controller, grasp_driver, plan.T_pre_place, max_joint_vel=..., table_z_m=table_z_m, vel_scale=place_cfg.carry_vel_scale, pregrasp_offset_m=max(0.065, zone.tray_wall_m + 0.035), min_lift_m=max(0.055, zone.tray_wall_m + 0.025), q_seed_fallback=plan.q_pre_seed, trace_tag="place_carry_blended", log_prefix=f"[Place] 直飞托盘 {zone.name}")`；
       - **稳妥两段回退**（直飞关闭或任一门禁拒批时自动降级）：先若 `holding_at_grasp` 则安全回 `ready`（`_move_ready_blended` / `_move_ready_g`），再调 `_pregrasp_ptp(controller, grasp_driver, plan.T_pre_place, nominal_s=..., max_joint_vel=..., max_joint_jerk=..., table_z_m=table_z_m, phase_sync=True, label=f"place-carry:{zone.name}")`；若仍失败再降级 `rotate_j1_to_rad` + 笛卡尔 `move_to_traj(pre6d)`；
       - 若移载全部失败 → **严禁松爪**，携物退回 `ready` 返回 `ok=False`。
     - **Step 2（控速竖直轻放 `T_pre_place → T_place`）**：
       - 停稳 `pre_place_settle_s`（受 `_estop_check()` 守护）；
       - `_estop_ctx(f"Place: descend {zone.name}#{slot_idx}")` + `_trace_mark(grasp_driver, "place_descend")`；
       - 按 `dist_z / place_cfg.place_descend_lin_vel_m_s`（不低于 `place_descend_min_duration_s`）优先调 `_pregrasp_ptp(..., T_goal=plan.T_place, phase_sync=False, max_line_dev_m=0.004, table_z_m=table_z_m + zone.tray_bottom_m, label=f"place-descend:{zone.name}")`（低速顺滑轻放），失败回退笛卡尔 `move_to_traj(*place6d, duration=dur)`；
       - 若下放失败 → **严禁松爪**，先垂直抬回 `T_pre_place` 再携物回 `ready`；成功则停稳 `place_settle_s`。
     - **Step 3（松爪释放）**：
       - `_estop_ctx(f"Place: release {zone.name}#{slot_idx}")` + `_trace_mark(grasp_driver, "place_release")`；
       - 调用 [grasp_driver.open_gripper()](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1606) + 等待 `release_settle_s`（e-stop 感知等待）。
     - **Step 4（锁 J1 垂直越壁脱出 + 融合回 `ready`）**：
       - `_estop_ctx(f"Place: exit {zone.name}#{slot_idx}")` + `_trace_mark(grasp_driver, "place_exit")`；
       - 优先调用 C++ `_blended_lift_to_pose(controller, grasp_driver, T_ready, max_joint_vel=..., table_z_m=table_z_m, vel_scale=place_cfg.exit_vel_scale, pregrasp_offset_m=max(zone.tray_wall_m + place_cfg.exit_clear_m, 0.085), min_lift_m=max(zone.tray_wall_m + 0.045, 0.065), fold_start_frac=0.85, trace_tag="place_exit_blended", log_prefix=f"[Place] 越壁回位 {zone.name}")`；
       - 若门禁拒批，安全回退两段：先纯垂直 `move_to_traj(*exit6d)` 越过盘壁，再 `_move_ready_g` 回 `ready`；
       - 成功后递增 `place_state.slot_counts[zone.name] += 1`，记录本轮摘要并返回 `{"ok": True, "zone": zone.name, "slot_index": slot_idx, "slot_xy_m": plan.slot_xy_m, "tilt_deg": plan.tilt_deg, "elapsed_s": ...}`。
   - **`teach_drop_zone_key_p(...)`（Tier ① 窗口按 `P` 键教示/更新托盘位）**：
     - 复用 `TeachLock`（与 `teach_flow` 同款安全柔顺）或读取当前 TCP 基座 `(x, y)`，提示操作员选择目标托盘名（默认 `default_zone` 或顺序切换）→ 按 `Enter` 时先刚性锁紧、校验 `min_reach <= r <= max_reach` 及 J1 限位余量 → 调用 `place_plan.save_taught_zone` 落盘 `config/place_zones.json` 并立即热更新 `place_state.active_zones`；按 `Esc` 取消并恢复刚性。

---

### `T3`：Tier ② 视觉动态放置位——全局/腕部双通道识别托盘（`~130 行`）

1. **L3 动态托盘解算**（在 `utils/place_plan.py` 中实现）：
   - `detect_dynamic_trays_from_global(yolo_results, intr, T_global2base, *, z_plane_m: float, place_cfg: PlaceConfig, j1_limits: tuple[float, float], j1_margin_rad: float) -> list[DropZone]`：
     - 复用 [global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L910-L967) 的 `_detection_meta` / `_det_center_px(mask_y_quantile=0.5)` / `ray_plane_xy_base` / `j1_reach_margin_rad`；
     - 仅保留类别命中 `dynamic_vision.tray_classes`、像素面积 `>= min_area_px`（防把小方块误判为托盘）、基座半径在 `[dynamic_vision.min_reach_m, dynamic_vision.max_reach_m]`（默认 `[0.20, 0.55]`）且满足 `j1_margin_rad` 的检测；
     - 根据 `dynamic_vision.tray_routing` 将检测到的托盘映射/绑定到对应 `DropZone`（例如 `"blue tray" -> "left_tray"`, `"gray tray" -> "right_tray"`；若检测到单个通用 `"box"` / `"tray"` 则绑定到 `default_zone`；若同类别检出 2 个无色差托盘，按基座 `y` 左右顺序自动分配 `left_tray` (`y > 0`) / `right_tray` (`y <= 0`)！）；
     - 同步依据托盘投影外接尺寸或配置 `exclude_radius_m` 更新新 `DropZone.xy_base_m` 并标记 `source="dynamic_global"`。
   - `detect_dynamic_trays_from_wrist(snap_grasps, T_cam2base, *, place_cfg: PlaceConfig, j1_limits: tuple[float, float], j1_margin_rad: float) -> list[DropZone]`：
     - 无全局相机时的腕部兜底通道：从腕部 `estimate_grasps` 结果中筛出命中 `tray_classes` 的目标，经 `T_cam2base` 转至基座 `(x, y)`，过相同可达/J1 门禁后绑定并标记 `source="dynamic_wrist"`。

2. **L4 动态刷新与词表隔离**（在 `utils/place_flow.py` 与 `scripts/main.py`）：
   - `refresh_dynamic_drop_zones(place_state, *, global_cam_session, model, yolo_opts, grasp_cfg, j1_limits, j1_margin_rad, wrist_grasps=None, T_cam2base=None, log=print) -> dict[str, Any]`：
     - 优先使用全局相机最新帧调用 `predict_global_frame` + `detect_dynamic_trays_from_global`；全局不可用或未检出时尝试腕部通道；
     - 检出成功则覆盖 `place_state.active_zones` 对应区（保留既有 `slot_counts` 仅在中心漂移 `> 0.06 m` 时清零该盘槽位计数，防止托盘挪走后错位！）；
     - 若未检出且 `dynamic_vision.fallback_static == True`，保留静态/教示 `zones` 并打印 `[Place][Dyn] 未检出视觉托盘，回退静态放置位`；若 `fallback_static == False`，返回 `ok=False` 拒绝盲放。
   - **词表隔离铁律（[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 模型初始化处）**：
     - 仅当 `place_cfg.enabled and place_cfg.mode == "dynamic"` 时，才在内存中将 `dynamic_vision.tray_classes` 追加去重合并到 `custom_classes` 传给 `model.set_classes(...)`，同时自动纳入 `place_state.active_exclude_classes()`；`--place` 关闭或 `static` 模式下 YOLO 词表**零变化**。

---

### `T4`：Tier ③ 连续自动清桌循环与双屏融合（`~170 行`）

1. **提取单轮抓取回调（杜绝复制 `G` 键代码）**：
   - 将 [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L832-L1150) 中的单轮抓拍 → 腕部筛选（注入 `exclude_zones` / `exclude_classes`）→ 全局盲区转向复拍（[global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L568-L868) `try_global_blindspot_resnap` 追加可选参数 `exclude_zones=()`、`exclude_classes=()` 并透传给 `select_global_lookat_target` 和复拍的 `select_grasp_within_reach`）→ `execute_planned_grasp_stage` 封装为单一无重复函数（在 `main.py` 内闭环局部调用或 `side_session` 帮助函数），供单次 `G` 键与连续清桌 `A` 键**共同调用**。
   - 当 `--place` 启用时：单次按 `G` 抓牢后直接无缝衔接到 `execute_place_sequence` 完成“一抓一放回 `ready`”，并在 `compose_dual_live_preview`（[global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py#L455-L512)）追加可选参数 `exclude_zones=()`、`exclude_classes=()`、`drop_zones=()`、`zone_counts=None` 实时在右窗渲染托盘区与计数。

2. **连续自动清桌循环 `run_auto_clear_loop(...)`（在 `utils/place_flow.py`）**：
   - **触发入口**：CLI 传 `--auto-clear`（自动隐含 `--place`，启动回 `ready` 后仍等待操作员在窗口按 `A` 键确认启动，拒绝上电无人看守盲动）；在 `--place` 模式下也可随时按 `A` 键启动连续清桌。
   - **安全循环状态机**：
     1. 进入前一次性刚化并卸载 Free-J1（整个清桌循环期间保持刚性，不反复切柔顺），刷新一次动态托盘（若 `mode == "dynamic"`）；
     2. 每轮前检查退出门禁：`estop.latched` / 窗口轮询 `Esc` 或 `Q` / `cycles_done >= auto_clear.max_cycles` / `consecutive_failures >= auto_clear.max_consecutive_failures`；
     3. 若 `mode == "dynamic"` 且 `refresh_each_cycle == True`：刷新动态托盘位置并更新 `exclude_zones`；
     4. 执行单轮抓取（带 `exclude_zones`、`exclude_classes`、`skip_return_ready=True`、`remount_free_j1_on_done=False`）：
        - 若返回 `"no_target"`（腕部与全局均已无排除放置区后的可达物体）→ 打印 `[AutoClear] 桌面已清空！共成功抓放 {placed}/{cycles} 件，总耗时 {elapsed:.1f} s`，正常结束循环；
        - 若返回 `"estop"` → 走标准急停恢复并立刻中止循环；
        - 若抓空/规划失败 → `consecutive_failures += 1`，打印警告并回到步骤 2；
     5. 抓牢后立即执行 `execute_place_sequence(...)`：
        - 成功 → `placed += 1`，`consecutive_failures = 0`；
        - 放置失败（已安全携物退回 `ready`）→ `consecutive_failures += 1` 且立即退出循环让人工按 `U` 处理（**绝不带物去抓下一个！**）；
     6. 轮间等待 `inter_cycle_settle_s`（每 20 ms 泵一次 UI 与 `cv2.waitKey(1)`，随时可按 `Esc` / `Q` 立刻优雅结束）；
     7. `finally`：当 `--log` 时写入 `Log/place/<stamp>_auto_clear.json`（汇总每轮目标类、托盘、槽位、耗时、退出原因），并仅在 `not need_ready` 时统一重新挂载 Free-J1。

---

### `T5`：配置、CLI、架构登记三件套与全量离线单测（`~360 行`）

1. **`config/default.yaml` 新增 `pick_and_place:` 段（默认 `enabled: false`）**：
   - 紧接 `global_camera:` 或文件末尾追加完整注释的 `pick_and_place:` 配置块，内置开箱即用的推荐浅口双盘默认几何（`left_tray: [0.30, +0.22]` 约 `r=0.37 m, J1=-36°` 收红/橙块；`right_tray: [0.30, -0.22]` 约 `r=0.37 m, J1=+36°` 收其它块；`tray_wall_m: 0.035`, `exclude_radius_m: 0.13`, `grid_shape: [2, 2]`, `slot_spacing_m: 0.055`），全部参数清晰注释且 `enabled: false`。
2. **`scripts/main.py` CLI 扩展（[L306-L450](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L306-L450)）**：
   - 新增 `--place`（开启抓放）、`--place-mode {static,dynamic}`、`--place-zone NAME`、`--auto-clear`（隐含 `--place`）；
   - 启动前门禁校验（上电前失败退出码 `2`）：`--place`/`--auto-clear` 禁止与 `--stop`/`--teach`/`--IK` 组合；参数经 `parse_place_config` 校验通过才上电；
   - 更新 `[Keys]` 提示行（仅在开启 `--place` 时展示 `P=teach-place  A=auto-clear`）。
3. **架构登记三件套（硬门禁，缺一不可）**：
   - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L29-L30)：L3 登记 `place_plan`，L4 登记 `place_flow`；
   - [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L23-L27)：`LAYER_MODULES[3]` 加入 `"place_plan"`，`LAYER_MODULES[4]` 加入 `"place_flow"`；
   - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L1377-L1388)：在 `ALLOWED_LOCAL_MODS` 注释块追加 `20261127-05` 变更登记说明（`config/default.yaml` 与 `scripts/main.py` 已在白名单内）。
4. **全量离线单测 `tests/test_pick_and_place.py`**（纯假电机/合成帧，不依赖真实硬件，零跳过）：
   - `TestPlaceConfigAndZones`：非法配置拒启、`zones_file` 原子读写往返、关键词子串路由（含 P1 `small red block` 跳类兼容）与 `forced_zone` 覆盖、`2×2` 槽位对称坐标与 `yaw` 旋转、`overflow` 策略（`wrap` / `stop`）；
   - `TestPlaceGeometryAndGuards`：`build_place_poses` 强制护栏（验证 `fingertip_floor_drop_m` + `palm_housing_floor_drop_m` 阻止砸盘底、倾角扫描 `0°→15°→25°` 择优、>35° 配置直接拒启）；
   - `TestDropZoneExclusion`：验证 `evaluate_global_detections`（`DROP-ZONE` / `TRAY` 状态标记与统计）、`select_grasp_within_reach`（腕部排除盘内块与托盘，默认无排除时逐位不变）、`render_global_overlay` 绘制放置区圆环不崩；
   - `TestTier1PlaceFlow`：Mock `controller` / `grasp_driver` + Mock C++ `plan_blended_lift_return` 与 `plan_phase_sync_ptp`：
     - 正常直飞链路：`grasp(skip_return_ready=True)` → `blended_lift_to_pose(T_pre_place)` → 控速竖直轻放 → `open_gripper` → `blended_lift_to_pose(T_ready, min_lift>=wall+45mm, fold_start_frac=0.85)` → `slot_counts` +1；
     - 门禁拒批自动降级链路：C++ 直飞返回 `ok=False` → 自动降级回 `ready` + `phase_sync_ptp` 完成放置；
     - **安全不掉物门禁**：IK 无解或下放失败时断言 `open_gripper` 调用次数 **严格为 `0`**，且机械臂携物安全退回 `ready`；
     - **`EStopAbort` 传播**：移载/下放/释放任一阶段触发急停均立刻中止且不误开爪；
   - `TestTier2DynamicTray`：合成全局帧（含 2 个托盘 + 3 个积木 + 1 个小干扰盒）验证面积过滤、基座映射、左右双盘绑定、动态中心漂移 >60 mm 重置槽位计数、检出为空时按 `fallback_static` 回退/拒放、以及词表隔离（关闭 dynamic 时不污染 `custom_classes`）；
   - `TestTier3AutoClearLoop`：模拟 3 块积木（2 红 1 橙）连续清桌：第 1~3 轮依次抓放并分别落入左右托盘不同槽位、第 4 轮因剩余物体都在 `exclude_zones` 内识别为清空并优雅退出；以及连续失败 2 次触发 `max_consecutive_failures` 熔断、按 `Esc` 立即中断、放置失败时绝不带物进入下一轮。

---

## 三、验收门禁与交付清单

### 3.1 离线自动化门禁（SWE 交付前必须全绿并贴真实输出）

```bash
cd /mnt/rebot/rebotRS

# 1. 语法编译校验
/home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/utils/place_plan.py \
  reference/reBot-DevArm-Grasp/utils/place_flow.py \
  reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py \
  reference/reBot-DevArm-Grasp/utils/global_cam_flow.py \
  reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py \
  reference/reBot-DevArm-Grasp/utils/grasp_flow.py \
  reference/reBot-DevArm-Grasp/utils/side_session.py \
  reference/reBot-DevArm-Grasp/scripts/main.py

# 2. 分层与脚本布局硬门禁 + 上游完整性逐字节校验
/home/knox/miniforge3/envs/rebot/bin/python -m unittest tests/test_layering.py tests/test_scripts_layout.py -v
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 3. 新增抓放单测 + 相关核心回归单测
/home/knox/miniforge3/envs/rebot/bin/pytest -q \
  tests/test_pick_and_place.py \
  tests/test_global_cam_bridge.py \
  tests/test_c2_retarget.py \
  tests/test_side_flag.py \
  tests/test_gripper_safety.py

# 4. 确认 C++ 零改动且全量单测无回退
/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/
/home/knox/miniforge3/envs/rebot/bin/pytest -q tests/
```

**必过断言**：
- `verify_sources.py` 退出码 `0`（10/10 上游快照 OK）；
- `test_layering.py` 全绿且 `FROZEN_EXCEPTIONS` 未新增任何条目；
- `git diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/` 输出为空（0 行 C++ 改动）；
- `tests/test_pick_and_place.py` 全绿，且全量 `pytest tests/` 零失败（含既有 680+ 用例）。

### 3.2 真机三阶段安全灰度路线（离线全绿后由操作员有支撑实测）

| 阶段 | 启动命令 | 现场道具 | 验收判据 |
|---|---|---|---|
| **Stage A（Tier ① 纸垫固定放）** | `python scripts/main.py --side --fast --global-cam --place --place-mode static --place-zone left_tray --log` | 桌面 A4 纸/软硅胶垫（无围墙零碰撞风险）+ 1 块红积木；先按 `P` 教示垫心 | 单次按 `G` 完成抓→高空直飞→0.06 m/s 轻放→松爪垂直起拔→回 `ready`，无砸桌、无半空掉物、`trace` 无尖峰 |
| **Stage B（Tier ② 浅口托盘视觉放）** | `python scripts/main.py --side --fast --global-cam --place --place-mode dynamic --log` | 2 个浅口托盘（边高 2~3.5 cm、哑光蓝/灰）微挪位置 + 2 块不同类方块 | 全局右窗正确框出 `[TRAY]` 与放置区圆环，红/橙块进左盘、另一类进右盘，垂直脱出零碰壁 |
| **Stage C（Tier ③ 一键自动清桌）** | `python scripts/main.py --side --fast --global-cam --auto-clear --place-mode dynamic --log` | 桌面散放 4~6 块方块（含腕部盲区）+ 左右双托盘 | 窗口按 `A` 启动后全自动完成“全局找物→高速抓取→错位放进托盘→自动下一个”，盘内块标 `[DROP-ZONE]` 不复抓，清零后自动收尾回 `ready` |

### 3.3 交付复用清单要求（[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1）

SWE 交付回复时必须附一张复用清单表，明确列出复用的既有文件、函数/常量、行号及本次改动范围（至少涵盖 `smooth_traj_core.cpp::planBlendedLiftReturn`、`planPhaseSyncPtp`、`grasp_flow.py::_move_ready_blended` / `_pregrasp_ptp`、`base_frame_grasp.py::fingertip_floor_drop_m` / `palm_housing_floor_drop_m` / `select_grasp_within_reach`、`global_cam_bridge.py::evaluate_global_detections` / `render_global_overlay`、`global_cam_flow.py::predict_global_frame` / `try_global_blindspot_resnap`、`grasp_driver.py::open_gripper`）。
