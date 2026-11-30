# 任务书 20261128-01：`main.py` 默认融合 `--side` 多选 IK 与 `--fast` 极速预设

> **性质**：入口融合、权重/门禁解耦与 `top` 族快链接入（**0 新增 C++、0 新增 `utils/` 模块、`grasp_flow.py` 零改动**）。
> **用户授权例外声明**：按用户明确要求，让直接运行 `scripts/main.py` / `scripts/main.py --log` 即具备「多选 IK（`top` / `oblique` / `side` 统一打分）+ 双 C++ 极速链路（含 `top` 胜者去程 PTP 与融合弧回位）」，且 `--log` 不再连带开启 `observe_log` 刷屏日志。此为**用户授权的默认行为切换例外**；通过新增 `--legacy` 逃生开关，确保需要时可逐位退回旧版纵向基线。

---

## 0. 前置信息、架构裁决与硬红线

### 基本信息

| 项目 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 专用 Python | `/home/knox/miniforge3/envs/rebot/bin/python` |
| 专用 Git | `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS` |
| 基线 commit | `b50dbd2`（注：当前工作区尚有 `20261127-05/06` 放置端未提交改动，执行本任务书时**严禁回滚或混改放置端文件**） |
| 协作规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) |

### 架构与语言边界裁决

- **先查复用核验**：
  - `cpp_core`（`IkPlannerCore` / `RtLoopCore` / `smooth_traj_core` / `vision_cloud_core`）已覆盖选解加速、500 Hz 实时环、相移 PTP、融合弧回位与点云处理，**无需任何 C++ 改动**。
  - L3 [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1323-L1396) 已内置 `top` / `oblique` / `side` 全族候选生成、IK/桌面间隙校验及统一打分（`tilt_pref = tilt_deg / 90` 正权偏好竖抓）。
  - L4 [grasp_flow.py:1376-1430/1651-1792](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1376-L1430) 中的 `_pregrasp_ptp`（C++ 相移 PTP）与 `_move_ready_blended`（C++ `planBlendedLiftReturn` 先垂直脱桌再融合弧回位）均为姿态无关的通用几何/关节规划函数，对 `top` 姿态无任何拒绝逻辑，且失败时自动无感回落到笛卡尔旧链；此前仅在调用点 [side_session.py:3119-3123](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L3119-L3123) 处被写死为仅对 `att_family in ("oblique", "side")` 置真。
- **裁决**：本任务书 **0 新增 C++ 代码、0 新增 `utils/` 文件、`grasp_flow.py` 零改动**，全部改动严格落在现有入口（[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py)）、L3 选姿模块（[utils/attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py)）、L4 调度模块（[utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py)）与配置（[config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)）；严禁新增 [test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py) 中的 `FROZEN_EXCEPTIONS`。

### 严禁触碰清单与默认回退边界

1. **严禁触碰清单**：
   - `reference/reBot-DevArm-Grasp/cpp_core/` 保持零改动；
   - **`utils/grasp_flow.py` 零改动**（`T7` 只在 `side_session.py` 调用点改传参，不改 `grasp_flow.py` 内部逻辑与 `C²` retarget 参数）；
   - 严禁改动 `utils/place_flow.py`、`utils/place_plan.py`（放置端保持独立不受影响）；
   - 严禁改动 `config/default.yaml` 中 `attitude_select.mode: "legacy"` 既有字面量、已有 `presets.prefer_top / balanced / prefer_side`、以及 `yolo.custom_classes`；
   - 严禁开启 `side_observe_azimuth_blend != 0`（必须锁死 `0`）、严禁恢复 `J1` 积分摩擦 `tau_i` / `fs_assist_nm`、严禁在 `_monitor_tick` 回退 `0.0`、严禁触碰 `tests/test_gripper_safety.py` 与 `provenance/upstream-lock.json` 锁定的 10 个上游快照。
   - 注：用户实测日志末尾的 `nanobind: leaked ... triton._C.libtriton` 属于 PyTorch/Triton 进程退出阶段的引用计数告警，与机器人抓取链无关，不在本单范围。
2. **回退与 Fail-Closed 边界**：
   - 传入 `--legacy` 时完全跳过融合与极速自动展开（且 `top_fast_exec=False`），行为与旧版 `scripts/main.py`（含旧版 `--legacy --fast` 与 `--legacy --no-estop`）逐位一致；
   - 非 `--legacy` 下：与 `--IK` 自动互斥跳过融合（`--IK` 保持独立示教模板流程）；未显式传 `--side` 时禁止 `--side-bias`（上电前 `parser.error` exit 2）；传入 `--no-estop`、未量 `fingertip_beyond_tcp_m`、缺失 `presets.auto` 或 `evdev` 不可读时，上电前 exit 2 fail-closed；
   - 运行时任何规划/IK/下放失败严禁半空松爪，沿用既有 `EStopAbort` / `_estop_ctx` 安全退回或原地刚性保持（本单不改运动护栏代码）。

---

## 一、现状痛点与量化依据

| 编号 | 现状痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | **裸跑 `main.py --fast` 上电前直接报错退出** | [`_apply_fast_preset`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L296-L315) 自动设置 `args.side_mode = "continuous_retarget"`，而 [`prepare_live_startup`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L773-L775) 与 [live_ui.py:869-879](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py#L869-L879) 强制要求 `--side-mode` 与 `continuous_retarget` 必须带 `--side`，导致报错 `[Error] --side-mode only applies together with --side` | **T1** |
| **P2** | **普通纵向抓取吃不到双 C++ / 60 fps / `cpp_vision` 提速** | 用户 `15:38` 实测裸跑 `main.py` 打印 `rt_backend=python`，且在 `r≈0.6 m` 处正上方 `observe` 报 `[RebotArmEndPose/Traj] IK 失败 err=0.0249`（`observe_ik_failed`），白耗一次重观测 | **T1** |
| **P3** | **打开 `--side` 就写死 `prefer_side`，导致「什么都用 side 抓」** | [`validate_side_startup_gates`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L364-L432) 固定调用 [`apply_side_preset`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L335-L377) 读取 `presets.prefer_side`（[`default.yaml:465-477`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L465-L477) 中 `tilt_pref: -0.35` 主动压低横抓分数）；且 [`select_attitude_grasp`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1833-L1858) 将 `preset` 硬编码为 `"prefer_side"` 并在无横抓时打印 WARN 或因 `side_fallback=reject` 拒抓 | **T2, T3, T4** |
| **P4** | **`--fast --log` 自动绑死 `--observe-log` 产生额外海量观测日志** | [`_apply_fast_preset`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L313-L314) 写死 `if getattr(args, "log", False): args.observe_log = True`，用户仅需普通 `--log` 时被迫写入 `Log/obs/*_obs.json` | **T1** |
| **P5** | **融合路径下 `top` 胜者经过 `run_direct_aim_stage` 尚未真机验证** | [`main.py:985-1000`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L985-L1000) 在 `continuous_retarget` 下会进入 [`run_direct_aim_stage`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L1255-L1577)（经核验无拒绝 `top` 逻辑，但 `20261127-02` 实测战报仅覆盖 `side 5/5` 与 `oblique 1/2`） | **T6, Stage A~C** |
| **P6** | **实测普通纵向抓取全程走慢速笛卡尔链（去程 `2.8 s` + 归位 `10.6 s`）** | `15:38` 实测日志：`预抓取移动延长 1.1→2.8 s（J3 峰值 4.07→1.57 rad/s）`、`抓取移动延长 0.8→1.5 s`、`归位移动延长 2.0→10.6 s（J3 峰值 4.79→0.90 rad/s）`（[`safe_exit.py:209`](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L209) 经 `grasp_flow._move_ready_g` 回落笛卡尔 `_move_ready`）。根因：[grasp_flow.py:3137/3392](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3137) 的去程 C++ 相移 PTP 与回程 C++ 融合弧被 [side_session.py:3119-3123](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L3119-L3123) 锁死在 `att_family in ("oblique", "side")` 上，**即使默认融合了，`top` 胜者依然会走 `10.6 s` 慢回位** | **T7** |

### 融合后默认执行路由

```text
python scripts/main.py [--log] [--place / --auto-clear ...]
  ├─ 带 --legacy ──▶ 原样保留旧语义（不自动开启 --side / --fast，top_fast_exec=false）
  ├─ 带 --IK     ──▶ 保持独立示教模板多 IK 流程（跳过融合展开）
  └─ 默认融合态  ──▶ 自动挂载：side_preset="auto" + top_fast_exec=True + continuous_retarget
                       │         + rt/planner=cpp + 848x480@60:hw + cam_sync + cpp_vision
                       │         （若显式带 --side，则 side_preset="prefer_side"；--log 不联动 observe_log）
                       ▼
                 按 G → run_direct_aim_stage（高空 J1 对准 → 全池 top/oblique/side 统一打分）
                       ├─ 胜者 family == "top"         ──▶ 关节 PTP 去程(C++ 相移) + 竖直 S6 伺服推入 + C++ 融合弧回位（不走 C²）
                       └─ 胜者 family in (oblique,side) ──▶ 关节 PTP + S6/C² 连续重定位 + C++ 融合弧回位
```

---

## 二、分项实施规范（`T1` ~ `T7`）

### T1：入口融合与去 `--log` 联动（[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L296-L482)，`~45 行`）

- **改动位置**：[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 顶部 docstring（`L1-30`）、`_apply_fast_preset`（`L296-315`）、`parse_args`（`L349-482`）。
- **设计规范**：
  1. 在 `parse_args()` 新增 `--legacy`（`action="store_true"`）：显式回退旧版 `main.py` 默认语义（关闭默认融合与极速展开）。
  2. 将 `_apply_fast_preset(args)` 扩展重构为 `_apply_launch_profile(args, *, parser=None)`，同时**保留 `_apply_fast_preset = _apply_launch_profile` 兼容别名**（避免破坏潜在外部调用）：
     - 若 `args.legacy` 为 `True`：仅当 `args.fast` 为 `True` 时执行原 fast 展开（保留旧版 `--legacy --fast` 未带 `--side` 报错、以及旧版 `--log` 行为）；否则直接原样返回 `args`。
     - 若 `not args.legacy` 且 `not args.ik`：
       - 先记录 `args.side_explicit = bool(args.side)`；
       - 若 `args.side_bias is not None and not args.side_explicit`：调用 `parser.error("--side-bias only applies together with explicit --side")`（若 `parser is None` 抛出 `SystemExit(2)`），防止在融合默认态下隐式放大 `auto` 权重；
       - 若 `not args.side`：设置 `args.side = True`、`args.side_preset = "auto"`；若已显式传 `--side`，设置 `args.side_preset = "prefer_side"`；
       - 接着执行极速展开（显式 CLI 优先，未指定时补齐）：`side_mode="continuous_retarget"`、`rt_backend="cpp"`、`planner_backend="cpp"`、`cam_res="848x480@60"`、`cam_align="hw"`、`cam_sync=True`、`cpp_vision=True`。
       - **删除 `if getattr(args, "log", False): args.observe_log = True`**：`--log` 仅控制常规 `motion_trace` 与拍照存图；`--observe-log` 仅在用户显式传入时开启。
     - 若 `args.ik` 为 `True`（无论是否带 `--legacy`）：不自动开启 `args.side` / `side_mode`（`--IK` 保持独立）。
  3. 更新模块 docstring 用法说明与 `--fast` 参数 help（标注在默认融合模式下已内置激活，作为向后兼容标志保留）。

### T2：`attitude_select` 预设参数化与 `auto` 合法退化语义（[utils/attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L116-L377)，`~28 行`）

- **改动位置**：`AttitudeConfig`（`L116-136`）、`parse_attitude_config`（`L169-322`）、`apply_side_preset`（`L335-377`）、`select_attitude_grasp`（`L1823-1865`）。
- **设计规范**：
  1. `AttitudeConfig` 新增两字段（均带向后兼容默认值）：
     - `active_preset: str = "prefer_side"`：由 `parse_attitude_config` 从 `raw.get("active_preset", "prefer_side")` 读取并标准化为非空字符串；
     - `top_fast_exec: bool = False`：由 `parse_attitude_config` 从 `bool(raw.get("top_fast_exec", False))` 宽松读取。
  2. 扩展 `apply_side_preset(grasp_cfg: Optional[dict[str, Any]], *, bias: float = 1.0, preset: str = "prefer_side") -> None`：
     - `preset` 默认值保持 `"prefer_side"`（兼容所有既有单测与离线脚本调用）；
     - 查找 `presets.get(preset)`，缺失时报错文本动态包含 `{preset}`（例如 `"--side: attitude_select.presets.prefer_side is missing ..."` 或 `"...presets.auto is missing ..."`）；
     - 验证通过后写入 `raw["mode"] = "scored"`、`raw["weights"] = weights`、`raw["active_preset"] = str(preset)`；
     - 当 `str(preset) == "auto"` 时，在内存中置 `raw["top_fast_exec"] = True`（需先在 `merged` 中一并校验，确保失败时零残留；显式 `--side` 走 `prefer_side` 不改 yaml 原值）。
  3. 在 `select_attitude_grasp`（`L1833-1858`）：
     - `side_info["preset"]` 改为 `att_cfg.active_preset`；
     - 当 `att_cfg.active_preset != "prefer_side"`（即 `"auto"` 多选 IK 模式）且 `not feas_non_top`：
       - **不触发 `side_fallback == "reject"` 拒抓**（`auto` 模式下 `top` 胜出是正常合法结果，不是失败兜底）；
       - 若 `winner is not None`，不打印 `[Side][WARN] 无可行横向候选，退回竖直抓取`，改为记录 `side_info["note"] = "top winner (auto preset)"` 并打印信息日志 `"[Fused] 本次选型 top 胜出 (preset=auto)"`。
     - `active_preset == "prefer_side"` 时行为与现行逐位一致。

### T3：启动门禁透传预设与 `--no-estop` 引导（[utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L364-L432)，`~15 行`）

- **改动位置**：`validate_side_startup_gates(args, cfg)`（`L364-432`）。
- **设计规范**：
  1. 读取 `preset_name = str(getattr(args, "side_preset", None) or "prefer_side")`，调用 `apply_side_preset(grasp_cfg, bias=side_bias, preset=preset_name)`。
  2. 保持既有全部安全门禁不放宽（`fingertip_beyond_tcp_m > 0`、`motion_smoothing.enabled`、`estop.monitor.enabled`、`require_evdev_on_side`）。
  3. 当 `args.no_estop` 触发拦截时，错误文案在原基础上追加提示：`"(lateral/fused mode requires e-stop; pass --legacy --no-estop for legacy no-estop)"`（保留原 `"--no-estop"` 关键字以兼容既有断言）。
  4. 门禁通过后按预设区分启动横幅：
     - `preset_name == "prefer_side"`：保留原 `f"[Side] 横向偏好已开启 preset=prefer_side bias={side_bias:g}"`；
     - `preset_name == "auto"`：打印 `"[Fused] 多选IK已开启 preset=auto (top/oblique/side 统一打分)"`。

### T4：在 `config/default.yaml` 新增 `top_fast_exec` 与 `presets.auto`（[config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L375-L478)，`~14 行`）

- **改动位置**：`grasp_pipeline.grasp.attitude_select` 下新增 `top_fast_exec: false`（默认关闭，仅 `auto` 融合态内存开启），以及在 `presets` 下新增 `auto` 块（不改既有 `mode: "legacy"`、`prefer_top`、`balanced`、`prefer_side`）。
- **配置内容**：
  ```yaml
      top_fast_exec: false          # 默认关；融合 auto 模式在内存中开启，使 top 胜者也复用关节 PTP 去程与 C++ 融合弧回位
  ```
  ```yaml
        auto:
          # 默认融合多选IK权重：日常桌面空旷/矮块优先稳健 top；
          # 当 top 限位/奇异度/间隙变差或窄边横向余量明显更优时自动选 side。
          tilt_pref: 0.6
          wrist_twist: 0.3
          branch: 0.2
          path: 0.2
          margin_pen: 0.3
          sing_pen: 0.3
          clear_pen: 0.2
          opening_pen: 0.90
          radial_align: -0.25
  ```
- **兼容性核验**：实读 [attitude_candidates.py:192-195](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L192-L195) 确认 `parse_attitude_config` 允许 `presets` 下任意名称映射，只要内含精确 9 个 `WEIGHT_KEYS` 即可。

### T5：登记与文档同步（`~10 行`）

- [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L226-L480)：在 `ALLOWED_LOCAL_MODS` 的 `"config/default.yaml"`（`L226`）与 `"scripts/main.py"`（`L480`）上方补充本任务书条目注释（说明新增 `top_fast_exec: false`、`presets.auto`、`--legacy` 与默认融合启动预设、去 `--log` 联动 `observe_log`）。
- [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L75-L86)：同步 §4 后端开关矩阵中 `rt_backend`、`base_frame_grasp._USE_CPP_VISION`、`reobserve.side_mode` 的说明（注明 `main.py` 默认融合启用、`--legacy` 回退）。
- [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md#L44-L47)：同步第 0 节现行态中关于 `--fast` 的描述为默认融合 + `--legacy` 回退说明。

### T6：新增融合启动与 `top` 快链单测 + 既有测试最小适配（`~150 行`）

- **新增** `tests/test_fused_launch.py`（纯离线 Mock，零硬件/模型依赖）：
  1. `parse_args([])` 默认融合验证：`side=True`、`side_preset="auto"`、`side_mode="continuous_retarget"`、`rt_backend="cpp"`、`planner_backend="cpp"`、`cam_res="848x480@60"`、`cam_align="hw"`、`cam_sync=True`、`cpp_vision=True`、`observe_log=False`。
  2. `parse_args(["--log"])`：`observe_log` 保持 `False`，融合字段同上；`parse_args(["--log", "--observe-log"])` 时 `observe_log=True`。
  3. `parse_args(["--legacy"])`：`side=False`、`side_mode=None`、`rt_backend=None`、`planner_backend=None`、`cpp_vision=False`。
  4. `parse_args(["--side"])`：`side=True`、`side_preset="prefer_side"` 且极速参数一并展开。
  5. `parse_args(["--IK"])`：跳过融合（`side=False`、`side_mode=None`、`cpp_vision=False`）。
  6. `parse_args(["--side-bias", "2.0"])` 未显式带 `--side` 时抛出 `SystemExit(2)`。
  7. `apply_side_preset(cfg, preset="auto")`：验证加载 `presets.auto`、`active_preset="auto"`、`top_fast_exec=True`；缺 `presets.auto` 时 `ValueError` 报错含 `"auto"`。
  8. `select_attitude_grasp` 在 `active_preset="auto"` + `side_fallback="reject"` + 仅 `top` 可行时：**不拒绝**并正常选出 `top` 胜者，且无 `[Side][WARN]`；切换 `active_preset="prefer_side"` 时仍按原规则拒绝。
  9. `main.py --no-estop --dry-run` 返回 `rc=2` 且输出包含 `--legacy`。
  10. `top` 快链调度契约（Mock `ops.execute_grasp` 捕获 kwargs）：
      - `att_family == "top"` + `top_fast_exec=True` + `args.stop=False`：`pregrasp_joint_ptp=True`、`post_grasp_lift=True`、`descend_joint_ptp=False`、`retarget_ctx=None`；
      - `top_fast_exec=False` 或 `args.stop=True`：上述 kwargs 与原逻辑逐位一致；
      - `att_family in ("oblique", "side")`：kwargs（含 `descend_joint_ptp` 与 `retarget_ctx`）与原逻辑逐位一致。
- **既有测试最小适配**（仅同步因需求变化而失效的旧 CLI 默认断言）：
  - [tests/test_c2_retarget.py:1037-1088](file:///mnt/rebot/rebotRS/tests/test_c2_retarget.py#L1037-L1088)：`a_default` 改为 `["--legacy", "--side"]`、`a_log` 的 `observe_log` 断言改为 `False`（并补充 `["--legacy", "--side", "--fast", "--log"]`）、子进程测试改为 `["--legacy", "--fast", "--dry-run"]`。
  - [tests/test_continuous_obs.py:521](file:///mnt/rebot/rebotRS/tests/test_continuous_obs.py#L521)：补加 `"--legacy"` 测试旧无参数基础行为，并补测默认融合下 `observe_log=False`。
  - [tests/test_j1_always_free.py:422](file:///mnt/rebot/rebotRS/tests/test_j1_always_free.py#L422)：`["main.py", "--legacy", "--free-j1"]` 或直接保持原样（`--free-j1` 在 argparse 阶段即拒）。
  - **严禁修改 `tests/test_gripper_safety.py`**。

### T7：`top` 族接入关节 PTP 去程与 C++ 融合弧回位快链（[utils/side_session.py:3094-3155](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L3094-L3155)，`~20 行`；`grasp_flow.py` 零改动）

- **改动位置**：`execute_planned_grasp_stage` 中 `build_retarget_ctx` 与 `ops.execute_grasp` 调用点（[side_session.py:3094-3148](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py#L3094-L3148)）。
- **设计规范**：
  1. 计算 `_top_fast = bool(att_scored and att_family == "top" and getattr(att_cfg, "top_fast_exec", False) and not args.stop)`；
  2. **隔离 `C²` retarget**：仅当 `att_family != "top"` 时才构造 `_retarget_ctx = build_retarget_ctx(...)`，当 `att_family == "top"` 时固定 `_retarget_ctx = None`（确保 `grasp_flow.py:3104` 不对 `top` 触发 `C²` 连续重定位）；
  3. 传参接入双快链：
     - `pregrasp_joint_ptp = bool(att_scored and (att_family in ("oblique", "side") or _top_fast))` → 让 `top` 胜者去程走 [grasp_flow.py:3137](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3137) `_pregrasp_ptp(... phase_sync=direct_outbound_phase_sync)`（C++ 相移 PTP，失败自动回落笛卡尔）；
     - `post_grasp_lift = bool(att_scored and (ops.lift_after_grasp(att_cfg, att_family) or _top_fast))` → 让 `top` 胜者回位走 [grasp_flow.py:3392](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L3392) `_move_ready_blended`（C++ `planBlendedLiftReturn` 先垂直脱桌再融合弧回 `ready`，取代 `10.6 s` 笛卡尔拖行，失败自动回落原链）；
     - `descend_joint_ptp` 对 `top` 保持 `False`（竖直推入保留笛卡尔直线 + S6 伺服 + `wrap_check`）。

---

## 三、验收门禁与分阶段灰度

### 离线自动化门禁（工作目录 `/mnt/rebot/rebotRS`，零真机依赖）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS"

# 1. 语法与架构/目录/上游校验
$PY -m py_compile \
  reference/reBot-DevArm-Grasp/scripts/main.py \
  reference/reBot-DevArm-Grasp/utils/attitude_candidates.py \
  reference/reBot-DevArm-Grasp/utils/side_session.py && \
$PY -m unittest tests/test_layering.py tests/test_scripts_layout.py && \
$PY scripts/verify_sources.py

# 2. 定向单测 + 安全护栏单测
$PY -m pytest -v \
  tests/test_fused_launch.py \
  tests/test_side_flag.py \
  tests/test_c2_retarget.py \
  tests/test_continuous_obs.py \
  tests/test_j1_always_free.py \
  tests/test_radial_scoring.py \
  tests/test_gripper_safety.py

# 3. 全量离线回归与零 C++ / 零 grasp_flow 改动核验
$PY -m pytest tests/ && \
test -z "$($GIT diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/ reference/reBot-DevArm-Grasp/utils/grasp_flow.py)"
```

- **必过断言**：
  1. `py_compile`、`test_layering.py`、`test_scripts_layout.py`、`scripts/verify_sources.py` 全部退出码 `0`；
  2. 定向 7 套单测全绿（`test_gripper_safety.py` 零改动全绿）；
  3. 全量 `pytest tests/` 零失败（基线 `719 passed, 2 skipped` + 新增用例全过）；
  4. `cpp_core/`、放置端 `place_*.py` 与 `grasp_flow.py` diff 均为空。

### 分阶段有支撑真机灰度（执行完离线门禁后由操作员现场把关）

| 阶段 | 启动命令与现场条件 | 验收判据 |
|---|---|---|
| **Stage A（空载静态 / `--stop` 核验）** | `python scripts/main.py --dry-run` 观察控制台；桌面分别放「矮扁居中块」与「贴边/高窄块」跑 `python scripts/main.py --stop`（有独立支撑，不闭爪） | ① 启动打印 `[Fused] 多选IK已开启 preset=auto` 与 `[cpp] planner_backend=cpp rt_backend=cpp`；② 矮扁居中块胜者为 `family=top`（无 `[Side][WARN]`）；③ 贴边/高窄块能自动切出 `family=side`；④ `--log` 不生成 `Log/obs/*` |
| **Stage B（`top` 胜出实抓对标）** | `python scripts/main.py` 实抓平放矮块 × 10（有支撑，`evdev` Ctrl+Space 急停就绪；`--log` 按需记录常规轨迹） | ① `≥ 9/10 holding`，无半空骤停或异常抖动；② `top` 胜者去程 `to_pregrasp <= 1.5 s`、回位 `<= 3.0 s`（对照 `15:38` legacy 实测 `2.8 s / 10.6 s`），日志不再出现 `归位移动延长 …→10.6 s`，trace 含 `to_pregrasp_ptp` 与 `[Blended]` 成功段 |
| **Stage C（混合场景自动切换）** | `python scripts/main.py` 混摆平放矮块 + 贴边/高窄块 × 10（按需加 `--place` 配合独立验证） | `top`/`side` 按场景自动分流，`side` 维持 `5/5` 与 `C² ~4.4s` 水准；发生任何规划失败或异常时零半空松爪 |

### 交付复用清单要求

执行完成交付时，必须附带**复用清单表**（列出复用的文件路径、原函数/常量名、行号及本次扩展内容），以及上述离线门禁实际运行摘要。
