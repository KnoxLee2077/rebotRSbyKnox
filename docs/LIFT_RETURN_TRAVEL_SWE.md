# Lift 回落改直落 — SWE 任务书

**仓库**：`/mnt/rebot/rebotRS`（`~/rebotRS`；Windows `D:\rebotRS`）  
**分支**：`codex/rebot-dm`  
**基线 HEAD**：`3f91293`（写任务书时；开工先 `git log -1` 再核）  
**核对日**：2026-11-06  
**触发日志**：`config/logs/lift-20261106-192440.jsonl`（终端 19:24 那次 `[lift]` 回落）  
**相关文档**：`docs/lift-return-handoff-20261102.md`（旧捷径的 j4 下坠根因；本文是**有意改回直落**，不是不知道那次修复）

**硬规则**：遵守 `AGENTS.md`；**只改回落路线与对应测试**；不改示教文件 `config/rs_lift_path.json`、不改零点、不改电机参数、不开 CAN、不顺手改视觉 / mount。提交白名单见文末。

---

## 1. 要什么

`lift` / `rs lift-auto` 在 Enter 或 Ctrl+C 回休息位时：**不要再走轨迹**。

不要：

- 倒放 hold 期间记下的 `hand_path`（joint1 空轴来回晃会被原样倒放）
- 反走示教走廊 `reversed(points)`（当前 home 是 j1=+140.6°，前面点在 +86°，回落会先把底座转到 140° 再收到 86°）
- 因「接不上示教 home」而 `return refused`、要求人手把 yaw 转回去

要：和现在的 `stand` / `sweep --home` 一样，用已有的 `_travel_route(当前位, rest)` **直落**到休息位，然后 fade、relax、断电。

用户原话：底座「摆来摆去没必要」；「和之前一样正常落」；「不要走轨迹」。先不要你们擅自加开关——**默认回落就改成直落**，`lift` 与 `stand` 的落下方式对齐。

---

## 2. 现状（已核，勿假设已变）

| 项 | 事实 |
|---|---|
| 回落规划 | `scripts/bringup/session.py` hold→Enter：`route, refused = _return_route(start, points, taught_rest, hand_path, measured)` |
| 路线定义 | `scripts/bringup/path.py` `_return_route`：有完整 `hand_path` 则 `[start] + reversed(hand_path 前缀) + reversed(points) + [rest]`；否则实测须落在 home 的 `LIFT_JOIN_EPS`（2°）内才反走廊，否则拒绝 |
| 直落（已存在） | 同文件 `_travel_route(start, goal)`：`start → start[:3]+腕中立(0,0,0) → goal[:3]+腕中立 → goal`（先收 wrist 4/5/6，再动身体 1/2/3，最后腕到目标） |
| 谁已在用直落 | `scripts/bringup/motion_latch.py` `sweep_at_home` 的 Ctrl+C（`stand` 也走这个函数）：`path = _travel_route(measured, rest)` |
| hold 时 joint1 | `kp=kd=0`，自由转。示教 `points[-1]`（home）j1=**+140.6°**；休息位 `rest` j1=**+95.6°**；走廊点 0–15 的 j1 都在 **~+86°** |
| 2026-11-06 现象 | 回落约 25s。0–30%：仅 j1 在 +83°～+96° 来回（倒放空轴涂鸦）；31–39% 转到 **+140.6°**（对上 home）；41–51% 收到 ~+86° 并开始收 2/3/4；之后沿走廊折叠，最后 j1 回到 ~+95°。打印的是 **measured**（`session.py` 约 1247 行） |
| 为何曾改成走走廊 | `docs/lift-return-handoff-20261102.md`：旧 `_travel_route` 回落第一步会把 j4 从约 −52° 收到 0，看起来像腕突然下晃；另外 depart 曾把目标拍到实测、弹簧力矩清零。**后一项必须保留**；**前一项用户现在明确接受/要求**（不要走廊） |

`_travel_route` 参考实现（不要重新发明一条）：

```python
def _travel_route(start, goal) -> list[list[float]]:
    tuck = [0.0, 0.0, 0.0]
    return api.G["_dedupe_poses"]([
        list(start),
        list(start[:3]) + tuck,
        list(goal[:3]) + tuck,
        list(goal),
    ])
```

---

## 3. 改哪里

### 3.1 主路径（必做）

`scripts/bringup/session.py`：phase 为 `hold`、非 teach、按 Enter / Ctrl+C 准备回落处（约 520–530 行附近，`_return_route(...)` 调用）。

改为：

```text
path = _dedupe_poses(_travel_route(start, taught_rest))
```

`start` 继续用 **measured**（hold 时 command 对 joint1 是 stale 的，现有注释已说明）。不要再把 `hand_path` / `points` 拼进回落。

`refused` 分支（「某关节离 taught pose 有 N deg gap、没有 hand path」）在这条 hold→rest 回落上应不再触发。删掉或不再走进去；**不要留下死代码误导**。

上行中止（phase == `"lift"` 还没到 home）**保持** `_way_back(...)`：那是沿已走的上行点退回，不是本次要砍的「hold 回落倒放」。冻在回落中途再 Enter，也仍是「继续当前 path」，不要重新规划（现有行为，保留）。

teach 的回落（`reversed(path)` 反走刚录的点）**不要改**：那是示教自己的点，用户抱怨的是 `lift` hold 之后。

### 3.2 `_return_route` 本身

可以留函数给旧测试以外的调用方，但 **lift hold 回落不得再调用它**。若确认只被这一处和单测使用，允许删除或改成薄封装并更新测试；不要为了「兼容」让 lift 还走它。

### 3.3 必须保留（不是路线，是安全交接）

这些与「走哪条路」无关，**禁止回退**：

- `depart`：从最后实发的 `sent_cmd` / `sent_kd` 滑到 `start`，joint1 的 `depart_from = depart_to`（不要把底座拉回 stale home 目标）
- `_freeze_target`：冻结保载，不要 `frozen = list(measured)` 清弹簧
- lead / stall：跟不上就停、保载；落地才 fade（`_landed_supported`，j2/j3 ~0°）
- 回落时夹爪收向 probed closed；诊断 `config/logs/lift-*.jsonl`

直落后 j4 会从 hold 的约 −54° **收到 0 再落到 rest 的约 −1°**。这是 `_travel_route` 的本意，不是 bug。但 depart 期间力矩不能踩空——用现有 depart 滑窗，不要为了「快」跳过 depart。

### 3.4 不要做的

- 不要改 `config/rs_lift_path.json`（home 仍是 +140.6° 没关系：回落不再去对这个点）
- 不要改 hold 时 joint1 自由转（用户没要求锁底座）
- 不要加 `--replay-corridor` / `--legacy-return` 等开关，除非任务书后续被明确要求
- 不要把 `stand` 改回走走廊

---

## 4. 测试（必做）

文件：`tests/test_bringup_motion_lock.py`

**改语义 / 重写期望**（这些测的就是「反走廊 / 倒放 hand_path / 接不上就拒绝」）：

- `test_the_return_walks_the_taught_corridor_back` — 改为：Enter 后 path 是 `_travel_route(measured, rest)`；j4 **先到腕中立 ~0**，再动 j2/j3 去 rest；**不得**再要求经过走廊的 j4≈−69°/−75° 点
- `test_the_return_is_refused_when_no_verified_join_exists`
- `test_a_pushed_pose_beyond_the_join_allowance_is_refused`
- `test_return_route_replays_the_recorded_hand_path`
- `test_return_route_prefers_the_record_over_a_direct_join`
- `test_hand_path_overflow_refuses_the_replay`

后三条若 `_return_route` 还在，可改成测该函数的纯函数行为，或删掉并在 lift 会话测试里断言：**即使 hold 时 j1 从 home 偏 40°+、或 hand_path 记了一段涂鸦，Enter 仍直落，j1 从当前角走向 rest（约 +95.6°），中途不经 +140.6°。**

**保持应绿**（交接 / 冻结 / 二次 Enter，与路线形状无关的）：

- `test_lift_enter_releases_a_sagged_joint_without_a_torque_step`
- `test_a_second_enter_during_the_return_does_not_restart_it`
- `test_a_send_failure_during_the_return_freezes_holding`
- `test_lift_return_refuses_to_relax_when_the_landing_is_not_folded`
- `test_gripper_parked_above_open_target_still_closes_on_return`
- `test_hold_enter_mid_push_returns_from_the_measured_pose`（从实测起步仍然对；落点改为 rest 直落）
- `test_stand_holds_overridden_pose_then_ctrl_c_returns` / sweep home 回落（本应已是 `_travel_route`）

新增至少 1 个会话级断言，用这次真实数字做回归：

- hold 位约 `j1=+95.0, j2=+23.6, j3=+37.2, j4=-53.9, j5=+1.5, j6=-0.5`
- home（points[-1]）约 `j1=+140.6, j2=+23.8, j3=+38.2, j4=-51.8`
- rest 约 `j1=+95.6, j2=+0.1, j3=-0.4, j4=-0.9`
- Enter 之后：`des` 的 j1 **单调走向 rest**，峰值不得靠近 +140°；其它关节走 tuck→body→rest 四段点，无 hand_path 折返

跑：`./rs test`（至少 `tests/test_bringup_motion_lock.py` 全绿）。

---

## 5. 验收（给用户看的，不是「感觉顺」）

离线：上述测试绿。

实机（用户自己跑，SWE 不要擅自 enable）：

```bash
./rs lift-auto --allow-motion
```

到位后可随便转一下底座，再 Enter / Ctrl+C：

- 终端应仍打印 `lowering to rest over about Ns`，**不应**再出现 `return refused: joint1 ...`
- j1 从当前角直接去 ~+95°，不再先荡到 +140°，也不再 80°↔96° 来回
- j2/j3 平滑放下；落地后 `back at rest; relaxing`，再断电
- `config/logs/lift-*.jsonl` 里 return 段的 `des[0]` 无 +140° 尖峰

若腕部收 0 的动作看起来过猛：记下，**本任务仍先交直落**；不要擅自改回走廊。加快/减速用现有 `LIFT_TRAVEL_SPEED_RAD_S`，不要新造一套速度。

---

## 6. 提交

只带：

- `scripts/bringup/session.py`
- `scripts/bringup/path.py`（仅当删除/收缩 `_return_route` 时）
- `tests/test_bringup_motion_lock.py`
- 若更新了本任务书的「已完成」注记：`docs/LIFT_RETURN_TRAVEL_SWE.md`

提交说明写清：lift hold 回落改为 `_travel_route` 直落，不再 replay `hand_path` / 反示教走廊；保留 depart 保载与冻结。

---

## 7. 完成定义（2026-11-06 已交付）

- [x] hold→Enter 的 path 就是 `_travel_route(measured, rest)`（`session.py` hold 分支）
- [x] 回落不再调用 `_return_route`（函数已从 `path.py` 删除），不再因 j1 偏离 home 拒绝
- [x] depart / `_freeze_target` / stall / landed fade / 夹爪收拢仍在（未动）
- [x] 走廊 / hand_path / 拒绝接入测试已改语义：
  - `test_the_return_drops_straight_to_rest`（先收腕 ~0、再动身体落 rest、不再过走廊点）
  - `test_the_return_lowers_even_with_the_base_far_off_home`（j1 +80° 偏位仍直落）
  - `test_a_pushed_pose_beyond_the_corridor_still_lowers`（实测位超出旧 join 包络仍直落）
- [x] 新增回归 `test_hold_enter_j1_goes_straight_to_rest_not_through_home_yaw`
      （rest j1=+95.6 / home j1=+140.6 / 走廊 j1~86 的真实数字；j1 目标从不经 +120° 以上）
      与 `test_a_doodled_hold_still_drops_directly`（hold 期 j1 涂鸦后仍直落）
- [x] `./rs test` 绿（rs_kinematics 90 + project 255；corpus 21/21）
- [x] 未改 `config/rs_lift_path.json`、零点、无关文件（本次提交只含 session.py / path.py / test 文件）

附带清理：hold 期 `hand_path` 记录（`LIFT_RETURN_TRACK_*` 的消费方）随 `_return_route`
一并删除；诊断 meta 里 `return_join_eps_deg` / `return_gap_deg` 两个不再适用的键移除。
`LIFT_RETURN_*` / `LIFT_JOIN_EPS_RAD` 常量保留在 constants.py（配置数值不删）。
