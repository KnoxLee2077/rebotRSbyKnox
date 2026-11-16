# --IK 多候选抓取 — 实机验证流程

> 适用范围：`reference/reBot-DevArm-Grasp` 的 `scripts/main.py --IK`
> 多抓法（模板扫描）、多解 IK、碰撞检查、规则打分排序与空抓重试。
> 前提与顺序都不能省。

## 0. 前提（全部满足才开始）

1. **震颤根因已定位并修复**（PROGRESS.md 待办第 1 项，按
   `docs/IK震颤定位-实机流程.md` 完成）。新功能引入更多段运动和
   CLIK 段，未定位的震颤风险下不接新运动行为。
2. **独立机械支撑在位**。软件保持不等于硬件急停（AGENTS.md §4）。
   桌面清场，抓取路径周围没有人和易碎物。
3. **离线检查全部通过**（见 §4 一条命令）。
4. **模型-电机映射已实机验证**。离线 IK 解是模型角，
   不是已验证的电机指令——先用 `--stop` 模式或示教流程确认
   模型角与实际姿态一致。

## 1. 分阶段开启顺序

全部行为默认关闭（`collision.enabled: false`、`scoring.enabled: false`、
模板无 `sweep`）。按顺序逐项打开，每项先离线回放再实机：

| 步 | 配置 | 先跑 | 实机观察点 |
|---|---|---|---|
| 1 | `scoring.enabled: true` | `ik_score_offline_check` | 排序表是否符合直觉；演示仍只走 top-3 |
| 2 | 模板 `sweep`（小步长先开一档） | `ik_sweep_offline_check` | 候选数、plan_time_s 是否可接受 |
| 3 | `collision.enabled: true` | `ik_collision_offline_check`（无回归后） | UI 常驻 `COLLISION UNCHECKED: wrist camera + bracket`，直到支架量过尺寸 |
| 4 | `max_retries`（先 1） | `ik_session_rank_offline_check` | 空抓后回 ready → 新快照 → 人确认 → 换候选 |

## 2. 实机顺序（每一档）

1. `--dry-run`：完整走一遍排序/演示选择流程，不动机械臂，
   核对 `info.json` 里 `schema: "ik_attempt/v1"`、`chosen`、`outcome`。
2. 演示：只演示 `demo_top_n`（默认 3）名，Esc 能平滑停。
3. 单候选执行：Enter 选第 1 名抓一次。确认
   `tracking_at_grasp` 的 err_mm/err_deg 在正常范围。
4. 重试链路：人为造成一次空抓（把积木挪开/换小物），
   确认流程是"回 ready → 新快照 → 失败变体被惩罚 →
   人确认才换下一个"，且 `max_retries` 到顶后停在 ready。

## 3. 碰撞覆盖的诚实边界

- `camera_bracket` 尺寸量出来并填入
  `ik_candidates.collision.camera_bracket:{size_m, xyz_m, rpy}`
  （link6 坐标系）之前，碰撞报告永远带
  `MISSING_GEOMETRY`，UI 常驻 `COLLISION UNCHECKED`。
  **不要把"没报碰撞"当成"安全"**——支架未建模。
- 桌面检查跳过 `base_link`（结构相交）；`approach` 段只豁免
  手指 link 对积木的配对。`lift/to_home` 不查积木（视为已夹持）。
- 离线 `collision` 字段 `unchecked: true` = 模型没跑起来，
  是一次 fail-open 事件，不是通过。

## 4. 一条命令跑全部离线检查

```bash
cd reference/reBot-DevArm-Grasp
for f in rs_kin_offline_check ik_multi_offline_check \
         ik_collision_offline_check ik_sweep_offline_check \
         ik_score_offline_check ik_session_rank_offline_check \
         ik_dataset_offline_check; do
  python scripts/$f.py || exit 1
done
python ../../scripts/verify_sources.py
python ../../tools/check_env.py
```

`fault_offline_check` 和 `estop_offline_check` 不能与其它检查并行
（争 UDP 端口），要跑请串行单独跑。

## 5. 中止条件

- 任何段里 `verify` 报警、`collision:` 拒绝、或
  `re-plan differs from the demonstrated solution` —— 停下来查日志，
  不要换候选硬试。
- `Log/ik/<stamp>/motion_trace.npz` 里出现新的 2-20 Hz 带内抖动——
  回到震颤定位流程，先查 `motion_trace_report.py`。
- 演示或执行中任何时候都可以 Ctrl+Space 急停：
  平滑停 + 慢速回撤，重试状态同时清空。
