# SWE 任务书（`20261125-01`）：`reBot-DevArm-Grasp/scripts/` 目录三类规范整理

## 0. 前置信息与安全红线

- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（禁止使用系统裸 `python3`）
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **任务性质**：**纯目录归类与导入路径迁移（Refactor-only）**，不改变任何业务算法、控制参数或校验阈值。
- **严禁触碰的 7 个上游锁定文件路径（必须留在 `scripts/` 根目录原地不动）**：
  - `scripts/main.py`
  - `scripts/collect_handeye_eih.py`
  - `scripts/grasp.py`
  - `scripts/graspnet_camera_demo.py`
  - `scripts/object_detection.py`
  - `scripts/ordinary_grasp_pipeline.py`
  - `scripts/set.py`
  > 上述 7 个路径登记在 [upstream-lock.json](file:///mnt/rebot/rebotRS/provenance/upstream-lock.json) 中；移动或删除任意一个都会导致 `scripts/verify_sources.py` 校验失败。
- **严禁触碰**：`config/` 业务参数、`cpp_core/` C++ 源码、任何上游只读文件（如 `graspnet_camera_demo.py`、`object_detection.py`、`ordinary_grasp_pipeline.py`）。

---

## 一、实测现状与量化依据

对 `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/` 全量静态审计结果如下：

| 编号 | 实测问题 | 量化证据（本机实测） | 对应任务 |
|---|---|---|---|
| `P1` | `scripts/` 根目录脚本平铺混杂，入口与测试难以区分 | 共 **65 个 `.py`** 文件平铺在同一层：7 个上游锁定/主入口 + 10 个标定/探针 + 12 个离线分析/扫参 + 36 个 `*_offline_check.py` | `T1`, `T4` |
| `P2` | 58 个自写脚本硬编码了 4 种不同写法的相对根路径，直接挪入子目录会全线报 `ModuleNotFoundError` / 找不到 `config/default.yaml` | `27` 个用 `parents[1]`（含 `phase4_direct_gate_audit.py` L48 & L631 两处）、`24` 个用 `parent.parent`（含 `verify_handeye.py` L31 & L400、`measure_gripper_limit.py` L31 & L42 各两处、`fault_offline_check.py` L26 用 `parent`）、`6` 个用 `os.path.dirname`、`1` 个 `q_release_offline_check.py` L214 用 `parents[3]` 指向仓库根 `config/rs_lift_path.json` | `T2` |
| `P3` | 跨脚本、`tests/` 及运行态日志存在硬编码旧路径引用 | 实测非注释代码引用：上游 `collect_handeye_eih.py#L330`（1 处）、`tests/` 单测（6 文件 8 处）、脚本间互引（14 文件 20+ 处）、运行态提示文案（4 处） | `T3` |
| `P4` | 缺少目录结构守护测试，后续新增脚本可能再次堆回根目录 | `scripts/` 无索引文档，也无自动化测试拦截未锁定脚本散落根目录或路径层数漂移 | `T4`, `T5` |

---

## 二、分项实施规范（`T1..T5`）

### `T1`：建立三类子目录并 `git mv` 迁移 58 个自写脚本（`~35 行`）

1. 在 `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/` 下新建 3 个子包目录及空 `__init__.py`：
   - `scripts/calib/__init__.py`
   - `scripts/analysis/__init__.py`
   - `scripts/checks/__init__.py`
   > 说明：Python 3.12 支持隐式命名空间包 `scripts.*`，不强制新增 `scripts/__init__.py`，避免在根目录增加多余文件；若任一子进程命令需要显式包属性，可同步确认 `from scripts.calib import ...` 可正常导入。
2. 使用 `git mv` 保留完整 Git 历史，将 58 个自写脚本按以下清单精确迁入（7 个锁定文件原位不动）：
   - **`scripts/calib/`（10 个 — 真机标定、硬件实测与探测）**：
     `verify_handeye.py`、`calibrate_global_bridge.py`、`calibrate_global_intrinsics.py`、`tcp_touch_calib.py`、`tcp_touch_marker.py`、`table_span_measure.py`、`measure_gripper_limit.py`、`estop_hotkey.py`、`cam_gil_probe.py`、`sdo_latency_probe.py`
   - **`scripts/analysis/`（12 个 — 离线日志分析、报表、性能剖析与工作空间扫参）**：
     `motion_trace_report.py`、`teach_report.py`、`teach_bias_analysis.py`、`z_track_stats.py`、`ik_dataset_export.py`、`ik_center_compare.py`、`profile_cpp_candidates.py`、`j1_friction_identify.py`、`phase4_direct_gate_audit.py`、`offline_candidate_check.py`、`ik_reach_sweep.py`、`reach_tilt_sweep.py`
   - **`scripts/checks/`（36 个 — 离线自动化校验 `*_offline_check.py`）**：
     `attitude_feasibility_offline_check.py`、`estop_offline_check.py`、`fault_offline_check.py`、`free_j1_offline_check.py`、`friction_ff_offline_check.py`、`grasp_retry_offline_check.py`、`gripper_contact_offline_check.py`、`handeye_offline_check.py`、`ik_approach_offline_check.py`、`ik_center_source_offline_check.py`、`ik_collision_offline_check.py`、`ik_dataset_offline_check.py`、`ik_multi_offline_check.py`、`ik_offline_check.py`、`ik_orient_offline_check.py`、`ik_score_offline_check.py`、`ik_session_rank_offline_check.py`、`ik_staging_offline_check.py`、`ik_steepest_offline_check.py`、`ik_sweep_offline_check.py`、`j1_flip_offline_check.py`、`j1_friction_offline_check.py`、`j1_lead_replay_offline_check.py`、`j1_stick_replay_offline_check.py`、`motion_trace_offline_check.py`、`motion_view_offline_check.py`、`q_release_offline_check.py`、`reach_safety_offline_check.py`、`rs_kin_offline_check.py`、`safe_rest_offline_check.py`、`smooth_offline_check.py`、`smooth_timing_offline_check.py`、`smooth_traj_cpp_offline_check.py`、`table_span_offline_check.py`、`touch_exit_offline_check.py`、`visual_servo_offline_check.py`

---

### `T2`：统一修正 58 个迁移脚本的根路径层级（`~90 行`）

因全部 58 个脚本从 `scripts/*.py` 下沉了一层到 `scripts/<cat>/*.py`，必须逐类精确修正相对根目录计算（不新建重复包装脚本，直接在原常量行修改）：

1. **`parents[1]` 组（27 个文件，28 处）**：全部改为 `parents[2]`。
   - **特别注意双处文件**：[phase4_direct_gate_audit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py#L48)（L48）与 [L631](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py#L631) 两处 `parents[1]` 均改为 `parents[2]`。
   - **特别注意二次推导文件**：[smooth_traj_cpp_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/smooth_traj_cpp_offline_check.py#L29-L30) 仅改 L29 `DEVARM = Path(__file__).resolve().parents[2]`，L30 `REPO = DEVARM.parents[1]` 保持不变。
2. **`parent.parent` 组（24 个文件，26 处）**：全部改为 `parents[2]`（等价于 `.parent.parent.parent`）。
   - **特别注意双处文件**：
     - [verify_handeye.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/verify_handeye.py#L31)（L31）与 [L400](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/verify_handeye.py#L400) 两处均改；
     - [measure_gripper_limit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/measure_gripper_limit.py#L31)（L31）与 [L42](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/measure_gripper_limit.py#L42) 两处均改；
     - [fault_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/fault_offline_check.py#L26) L26 `Path(__file__).resolve().parent` 是导入同目录 `estop_offline_check.py`（两者一起进了 `scripts/checks/`），**保持 `parent` 不变**，但确保 `GRASP_ROOT`（`parents[2]`）仍在 `sys.path` 中。
3. **`os.path.dirname` 组（6 个文件）**：
   `ik_collision_offline_check.py`、`ik_dataset_export.py`、`ik_dataset_offline_check.py`、`ik_score_offline_check.py`、`ik_session_rank_offline_check.py`、`ik_sweep_offline_check.py` —— 计算 `ROOT` / `PROJECT_ROOT` 处多套一层 `os.path.dirname(...)`（或改为 `str(Path(__file__).resolve().parents[2])`）。
4. **`parents[3]` 特殊项（1 个文件）**：
   - [q_release_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/q_release_offline_check.py#L214)：`parents[3] / "config" / "rs_lift_path.json"` $\rightarrow$ `parents[4] / "config" / "rs_lift_path.json"`（定位仓库根 `/mnt/rebot/rebotRS/config/rs_lift_path.json`），同时核查其顶部 `sys.path` 注入行。

---

### `T3`：同步全仓跨文件导入、路径加载与运行态提示文案（`~55 行`）

逐项精确修改已审计出的所有引用点（不遗漏任何单测或跨脚本调用）：

1. **上游 `ALLOWED_LOCAL_MODS` 入口（1 处）**：
   - [collect_handeye_eih.py#L330](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py#L330)：`from scripts.verify_handeye import (` $\rightarrow$ `from scripts.calib.verify_handeye import (`
2. **根目录 `tests/` 契约单测（6 文件 8 处）**：
   - [tests/test_attitude_select.py#L101](file:///mnt/rebot/rebotRS/tests/test_attitude_select.py#L101)：`from scripts.checks.ik_steepest_offline_check import _make_block_detection as fn`
   - [tests/test_per_joint_vel_limit.py#L156](file:///mnt/rebot/rebotRS/tests/test_per_joint_vel_limit.py#L156)：`from scripts.checks.ik_steepest_offline_check import _make_block_detection`
   - [tests/test_side_flag.py#L58](file:///mnt/rebot/rebotRS/tests/test_side_flag.py#L58) & [L826](file:///mnt/rebot/rebotRS/tests/test_side_flag.py#L826)：`GRASP_ROOT / "scripts" / "analysis" / "motion_trace_report.py"`；`from scripts.checks.ik_steepest_offline_check import _make_block_detection as fn`
   - [tests/test_cpp_ik_planner_parity.py#L253](file:///mnt/rebot/rebotRS/tests/test_cpp_ik_planner_parity.py#L253)：确认其 `sys.path` 指向 `scripts/analysis` 或改为 `from scripts.analysis import profile_cpp_candidates as prof`
   - [tests/test_phase3_ptp_and_pregrasp.py#L519](file:///mnt/rebot/rebotRS/tests/test_phase3_ptp_and_pregrasp.py#L519)：`GRASP_ROOT / "scripts" / "analysis" / "phase4_direct_gate_audit.py"`
   - [tests/test_phase4_j1_aim_direct.py#L44](file:///mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py#L44)：`GRASP_ROOT / "scripts" / "analysis" / "phase4_direct_gate_audit.py"`
3. **迁移脚本间互相引用（14 文件）**：
   - `scripts/checks/attitude_feasibility_offline_check.py`（原 L47）：`scripts.checks.ik_steepest_offline_check`
   - `scripts/checks/estop_offline_check.py`（原 L505, L666）：`scripts.checks.ik_steepest_offline_check`、`ROOT / "scripts/checks/ik_offline_check.py"`
   - `scripts/checks/handeye_offline_check.py`（原 L38, L87-L88, L154）：全部 `scripts.verify_handeye` $\rightarrow$ `scripts.calib.verify_handeye`（`scripts.collect_handeye_eih` 保持不变）
   - `scripts/checks/ik_dataset_offline_check.py`（原 L37, L42）：`os.path.join(ROOT, "scripts", "checks", "ik_session_rank_offline_check.py")`、`from scripts.analysis import ik_dataset_export as dx`
   - `scripts/checks/j1_friction_offline_check.py`（原 L25）：`PROJECT_ROOT / "scripts" / "analysis" / "j1_friction_identify.py"`
   - `scripts/checks/j1_stick_replay_offline_check.py`（原 L71）：`from scripts.analysis.j1_friction_identify import load_joint1_mit`
   - `scripts/checks/table_span_offline_check.py`（原 L32, L34）：`from scripts.checks import free_j1_offline_check as f1_mocks`、`from scripts.calib import table_span_measure as span_mod`
   - `scripts/checks/touch_exit_offline_check.py`（原 L366-L369）：子进程路径改为 `scripts/checks/estop_offline_check.py`、`scripts/checks/fault_offline_check.py`、`scripts/calib/tcp_touch_calib.py`、`scripts/calib/tcp_touch_marker.py`
   - `scripts/checks/fault_offline_check.py`（原 L27）、`safe_rest_offline_check.py`（原 L40）、`touch_exit_offline_check.py`（原 L39）、`ik_center_source_offline_check.py`（原 L31）：同在 `scripts/checks/` 下，建议统一改写为 `from scripts.checks import ...`（不依赖当前工作目录）
   - `scripts/analysis/ik_center_compare.py`（原 L28）：`from scripts.checks.ik_offline_check import ...`
   - `scripts/analysis/offline_candidate_check.py`（原 L39, L41）：`scripts.checks.attitude_feasibility_offline_check`、`scripts.checks.ik_steepest_offline_check`
   - `scripts/analysis/reach_tilt_sweep.py`（原 L42）：`scripts.checks.ik_steepest_offline_check`
   - `scripts/calib/tcp_touch_marker.py`（原 L41, L134）：`from scripts.calib.verify_handeye import _marker_base`
4. **运行态操作提示文案（4 处，不影响逻辑仅防误导操作员）**：
   - [drivers/robot/grasp_driver.py#L1404](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1404)：`scripts/measure_gripper_limit.py` $\rightarrow$ `scripts/calib/measure_gripper_limit.py`
   - [utils/estop.py#L1070](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L1070) & [L1082](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L1082)：`scripts/estop_hotkey.py` $\rightarrow$ `scripts/calib/estop_hotkey.py`
   - [utils/global_cam_bridge.py#L198](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py#L198)：`scripts/calibrate_global_intrinsics.py` $\rightarrow$ `scripts/calib/calibrate_global_intrinsics.py`
   - [scripts/main.py#L21](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L21)：顶部注释 `scripts/estop_hotkey.py` $\rightarrow$ `scripts/calib/estop_hotkey.py`

---

### `T4`：新增 `scripts/README.md` 索引并同步 `verify_sources.py` 注释登记（`~85 行`）

1. 新增 `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md`，按 4 个分区（根目录 7 个主入口/上游锁定、`calib/`、`analysis/`、`checks/`）列出全部 65 个脚本的一句话用途及代表性运行命令。
2. 在 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 注释台账区追加一条 `20261125-01` 变更记录，说明 58 个自写脚本归类至 `scripts/{calib,analysis,checks}/` 及 `collect_handeye_eih.py#L330` / `main.py#L21` / `grasp_driver.py#L1404` 路径同步。

---

### `T5`：新增布局守护单测并执行全量验收（`~40 行`）

1. 新增 `/mnt/rebot/rebotRS/tests/test_scripts_layout.py`（纯离线 `unittest`）：
   - 断言 7 个上游锁定 `.py` 全部留在 `scripts/` 根目录，且 `scripts/` 根目录不再存在除这 7 个外的其他 `.py` 文件；
   - 断言 `calib/`（10）、`analysis/`（12）、`checks/`（36）三目录下共 58 个自写 `.py` 全部通过 `py_compile.compile(..., doraise=True)`；
   - 静态扫描三目录内 58 个脚本，断言不存在残留的裸 `scripts/<moved_stem>` 导入字符串（除注释/docstring 外）。

---

## 三、验收门禁

按顺序执行以下命令，**全部退出码为 `0`** 才可交付：

```bash
cd /mnt/rebot/rebotRS

# 1. 上游快照逐字节完整性校验（核心红线）
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 2. 全量根目录离线单测（含新增 test_scripts_layout.py 及所有跨引用单测）
/home/knox/miniforge3/envs/rebot/bin/python -m unittest discover -s tests -p "test_*.py" -v

# 3. 抽查跨子目录依赖最重的一批离线脚本与自检（零真机依赖）
cd /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp
for s in \
  scripts/checks/handeye_offline_check.py \
  scripts/checks/estop_offline_check.py \
  scripts/checks/fault_offline_check.py \
  scripts/checks/touch_exit_offline_check.py \
  scripts/checks/q_release_offline_check.py \
  scripts/checks/table_span_offline_check.py \
  scripts/checks/ik_dataset_offline_check.py \
  scripts/checks/j1_friction_offline_check.py \
  scripts/checks/j1_stick_replay_offline_check.py \
  scripts/checks/smooth_traj_cpp_offline_check.py \
  scripts/calib/tcp_touch_calib.py \
  scripts/calib/tcp_touch_marker.py; do
  if [[ "$s" == *tcp_touch* ]]; then
    /home/knox/miniforge3/envs/rebot/bin/python "$s" --selftest || exit 1
  else
    /home/knox/miniforge3/envs/rebot/bin/python "$s" || exit 1
  fi
done
```

### 必测断言点
1. `verify_sources.py` 退出码 `0`（7 个上游锁定文件零缺失、零误删）。
2. `git status` 显示 58 个脚本为 `renamed`（`git mv` 保留历史），无残留旧位置重复副本。
3. `tests/` 全套 `unittest`（含 `test_scripts_layout.py`、`test_attitude_select.py`、`test_side_flag.py`、`test_cpp_ik_planner_parity.py`、`test_phase3_ptp_and_pregrasp.py`、`test_phase4_j1_aim_direct.py`、`test_per_joint_vel_limit.py`）全绿。
4. `touch_exit_offline_check.py`（内嵌子进程调用 4 个跨目录脚本）与 `handeye_offline_check.py`（双向导入 `collect_handeye_eih` $\leftrightarrow$ `calib.verify_handeye` 无循环导入）全部通过。

### 交付复用清单要求（遵循 `AGENTS.md §1`）
交付说明必须列出：复用了哪些既有文件/常量/测试锚点（行号），58 个文件的 `git mv` 映射核对结果，以及全量验收命令实测输出摘要。
