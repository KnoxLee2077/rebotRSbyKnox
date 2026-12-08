# 任务书 `20261208-01`：遥操作安全加固与 VLA 数据集采集/导出门禁（T0–T10）

> **任务书编号**：`20261208-01`（Rev.3：开头白话导读 + 代码级细则 + 防过度保护/防卡死校准）  
> **状态**：待审阅确认（工作区业务源码未做任何改动）  
> **依据来源**：[20261208-04_teleop_consolidated_diagnosis.md](file:///mnt/rebot/rebotRS/audit-dumps/20261208-04_teleop_consolidated_diagnosis.md)（F1–F11 交叉核验）与 [20261208-04_dataset_quality_audit.md](file:///mnt/rebot/rebotRS/audit-dumps/20261208-04_dataset_quality_audit.md)（20261208 全天 12 条归档样本实测审计）

---

## 导读：这份任务书要干什么（给人看的白话总览）

### 一句话背景：为什么要先修再录？
接下来我们要用主从遥操作（`reBot Arm 102` 控制从臂）正式录 **80 条**演示数据来训练 VLA 模型。开录前，我们对 **2026-12-08 试录的 12 条真机样本** 和 **上一轮跟手/去噪代码** 做了一次全盘体检，结果查出 **三大类硬伤**：
1. 🔴 **安全红线没守住**：停手/撞墙时 500 Hz 指令加速度冲到上限的 5 倍多（伤电机与减速器）；大倾角贴桌时相机支架没有防撞包络，会直接戳进桌面 `-22.9 mm`；
2. 🟡 **操控别扭且污染动作标签**：底座 J1 起步叠了两层死区导致一顿一顿；捏夹爪时腕部护盾外段失灵、到期又一拍猛弹 `+4°`；碰到自碰撞后手都拉回来了还白白冻住 `100 ms`；
3. 🔴 **录出来的数据几乎不能直接训模型**：60 Hz 相机本来该稳录 `30 fps` 却卡在 `21.5–23.8 fps`；导出器一遇断帧把 2600 帧静默砍成 `8` 帧还不报警；末端与相机位姿全存成 `NaN`，事后没法复盘。

如果带着这些问题直接录 80 条，不仅有**撞坏相机支架、猛冲电机**的风险，录完的 80 条也大概率要**整批返工重录**。这份任务书就是把这 **10 个问题（`T1–T10`）+ 基线整理（`T0`）** 一次性修干净，并配好自动"安检门"脚本，确保后面录的每一条数据都能直接拿去训模型，真机操控也安全跟手。

---

### 一表速览：发现了什么 → 怎么改 → 改完啥效果

| 主题 | 编号 | 发现的问题（实测证据） | 一句话怎么改 | 改完肉眼 / 手感看到什么变化 |
|---|---|---|---|---|
| **前置整理** | `T0` | 上一轮遥操作改动未提交，且混入来源不明的 `safe_exit.py` | 已确认文件单独 commit 为基线，**严格隔离 `safe_exit.py`** | 仓库历史干净，随时可精准回退 |
| 🔴 **保安全** | `T4` | 停手/反向时加速度尖峰达 **30–32 rad/s²**（上限 5.5/7.0） | Stage A 改用解析加速度上下界 + `over_a` 达标才钳位；Stage B 容差 `1.30→1.05` | 急停、反向、撞墙顺滑吃住且不增滞后，不再"咯噔"猛顿 |
| 🔴 **保安全** | `T7` | 没算相机支架盒 8 角点，近桌斜压时角点可低于桌面（高空 `>85°` 属正常） | **保留 `max_tilt_deg=135°` 不卡高空**，仅用相机盒 **8 角点实测高度** 防撞 + **向上脱困放行窗** | 高空抬平/侧抓完全不误卡，贴桌时平滑托住且一抬就出绝不卡死 |
| 🔴 **保安全** | `T8` | 贴桌 `J2+J3` 后拉时逐轴投影实测可上弹 `+11.7 mm`/反窜 | 先写 URDF 复现单测，按实测加**解耦 XY+Z 防上弹守卫**（不误伤贴桌横滑） | 贴桌往回拉顺畅横滑，既不卡僵也不莫名上跳/前顶 |
| 🟡 **提手感** | `T5` | J1 叠加 `0.28°` 软死区 + `1.2°` 硬死区，每条冻结 **3–65 次** | 遥操作开了软死区时旁路 `1.2°` 硬死区（不动自动追手链） | 左右轻摆一推就走、无起步门槛，J1 冻结归零 |
| 🟡 **提手感** | `T6` | 捏爪护盾外段 35% 行程不触发，到期单拍撤除致腕部猛弹 `+4°`（**18–60 次/条**） | 改读主臂扳机**原始角速度**（`>15 °/s` 避开静止手抖）触发 + `0.10 s` 线性斜坡退场 | 刚扣扳机手腕就稳住，合爪结束平滑接回不哆嗦，平时不误触发 |
| 🟡 **提手感** | `T9` | 自碰撞命中后缓存滞留 `100 ms`，手拉回来了仍冻结 | 缓存记下碰撞位 `q_cached`，主臂拉开 `>0.5°` 立即重算解锁 | 顶到自碰撞区往回一撤秒解锁，不再发粘卡顿 |
| 🔴 **保数据** | `T1` | 60 Hz 相机被节流门限误杀第 2 帧，实测帧率卡在 **21.5–23.8 fps** | 改为**相位网格调度**（锚定硬件曝光戳 + `0.25` 周期早到宽容窗） | 帧率稳锁 **29.9–30.1 fps**，间隔稳在 `33.3±1 ms` |
| 🔴 **保数据** | `T2` | 导出器遇断帧只取最长连续段还不报警，2673 帧静默砍成 **8 帧（丢 99.3%）** | 断帧必打 `WARN` + 写 `export_gap_report.json` + 新增 `--gap-policy skip_episode` | 绝不静默混入 8 帧残片，坏条直接暴露并整条拒收 |
| 🔴 **保数据** | `T3` | `demo_trajectory.npz` 里 `tcp_mat4`/`T_cam2base`/`qd_meas` **100% 全 NaN** | 落盘前算好末端/相机位姿与真实速度传入（拿不到真实速度留空不造假） | 每条样本都可离线复查 3D 离桌高度与支架安全距 |
| 🟢 **立门禁** | `T10` | 临时审计脚本路径写死，没法在试录和正式采集中一键复用 | 沉淀标准 CLI 脚本 `teleop_dataset_gate_offline_check.py`，硬查 8 项指标 | 试录完跑一行命令：全绿放行、红灯直接定位哪项不过 |

---

### 分组细讲：原来为什么出问题 → 改完会变成什么样

#### 一、保安全（上真机放开限速与近桌前必须堵死的 3 个硬风险）

1. **停手/撞墙时电机遭"猛踹"（`P4 → T4`）**
   - **原来是什么样**：为了消除遥操作拖尾滞后，上一轮改用了"30 ms 巡航段（Stage A）+ 刹停尾（Stage B）"的规划方式。但在快到目标点、眼看要冲过头（`over_a` 分支）时，代码直接把"从当前高速刹到 `0`"硬塞进固定的 `30 ms` 里解五次多项式，**完全没检查算出来的加速度超没超上限**；后面的刹停尾也把加速度超限容差放宽到了 `1.30×`。结果 12 条样本里后 3 条高速配置（`vel_scale=0.95`），500 Hz 指令加速度 `P99.9` 直接飙到 **`30–32 rad/s²`**（设定上限大臂仅 `5.5`、腕部仅 `7.0`），约 `6%` 的时刻都在猛超限。
   - **要解决什么**：把所有正常移动、急停、瞬间反向、撞墙减速的加速度都严守在 `<= 1.05×` 上限内，既保电机减速器寿命，也避免 VLA 学到锯齿状加速度毛刺。
   - **怎么解决**：给 Stage A 引入精确的解析加速度上下界（算进五次多项式 `1.5×` 峰值系数与初始加速度动量 `qdd0`），并且把 `over_a`/`over_b` 改为“先试算、不超限才钳位，超限时允许物理平滑刹停再由 `validate_quintic_chunk` 守虚拟墙”；同时把 Stage B 容差从 `1.30×` 收紧到 `1.05×`（已用 2000 组随机 + 4 组极端边界离线验证：`0/2000` 失败、峰值 `<= 1.02×` 且 `tA` 维持 `30 ms` 零增滞）。
   - **改完看到什么变化**：主臂快甩后突然急停或反向，从臂是**柔顺稳住、不"咯噔"发震**；500 Hz 录波里 `30+ rad/s²` 的尖峰彻底消失。

2. **近桌倾斜时相机支架会戳进桌面——既防撞又绝不误卡高空（`P7 → T7`）**
   - **原来是什么样**：实时防撞检查只算了夹爪指尖、掌壳和**相机单个光心点**的高度，**没有把相机+支架整个长方体外壳**（`45 × 98 × 42 mm`）算进去。在随机近桌姿态实测中，即便倾角只有 `81°`，光心还在 `52 mm`（过旧轨迹线 `40 mm`），但支架下角点已低于桌面 **`-3.7 mm`**（大倾角最深可达 `-22.9 mm`）。另一方面，实测 12 条真实数据发现：**`16.6%` 的正常高空动作（以及 `rest` 姿态本身 `87.4°`）倾角都会自然超过 `85°`**，但此时相机离桌高达 `260+ mm`——若一刀切把 `max_tilt_deg` 压到 `85°` 会造成严重误卡！
   - **要解决什么**：精准防止近桌时相机支架磕桌，同时**绝对不误拦高空正常抬平/侧抓动作**，且万一低位轻微下沉时必须让操作员一抬就出来、绝不锁死。
   - **怎么解决**：① **保持 `max_tilt_deg: 135.0` 不收紧**（不卡 `rest` 与高空侧抓）；② 直接读取 `camera_box_tcp` 计算支架 **8 个角点**的真实离桌高度，接入单拍滑墙与轨迹块检查（在 12 条 14,364 帧真实数据里实测 `0.00%` 误拦）；③ 在轨迹检查中内置**单调向上脱困放行窗**——若起点已微低于容差线，凡向上抬升脱困的轨迹一律放行，只拦继续往下扎的动作。
   - **改完看到什么变化**：高空任意摆腕完全自由不卡顿；低位贴桌压手腕时像碰到隐形玻璃平滑托住绝不擦桌，且往上一拉立刻脱出不锁死。

3. **贴桌后拉时的反向窜动隐患——防上弹同时保横滑流畅（`P8 → T8`）**
   - **原来是什么样**：触发桌面虚拟墙后，`_project_safe_step` 会先把整体步长二分缩到安全位置，再按 `(J1, J6, J5, J4, J3, J2)` 的顺序尝试把单轴拉满到目标值。我们在真实 RS URDF 上已抽样复现到一例“往下按 `-16.4 mm` 却向上反跳 `+11.7 mm`”的现象。
   - **要解决什么**：消除贴桌时“往下按却往上猛跳 / 水平反窜”，同时保证“大力往下按 + 横向拖动”时贴桌横滑依然顺畅不发僵。
   - **怎么解决**：先写 URDF 离线复现单测；修复时不用会误伤横滑的 3D 总点积，改用**解耦守卫**（仅拦截“下压却上弹 `>2 mm`”以及“XY 水平反向”），保证贴桌横滑一路畅通。
   - **改完看到什么变化**：贴着桌面拖拽主臂时，从臂顺着水平方向丝滑移动，不会莫名上跳或发僵卡死。

---

#### 二、提手感 + 净化动作标签（消除 3 类操控别扭与标签跳变）

4. **底座 J1 双重死区造成起步发涩、标签成片假冻结（`P5 → T5`）**
   - **原来是什么样**：遥操作桥接层已经开了 `0.28°` 的连续软死区来消除人手静止微颤，但采集循环里还沿用着给视觉追手准备的 **`1.2°` J1 硬死区**。结果每次 J1 从静止起步都要先顶破 `1.2°` 的硬门槛：前面纹丝不动，一破门槛又突然跳一下。12 条样本里每条都出现了 **3 到 65 次**「主臂 J1 已经转了 `>0.5°`，从臂指令连续 `>=5` 帧完全不动」的假冻结——VLA 拿这种标签去学，推理时就会走走停停。
   - **要解决什么**：让遥操作 J1 起步轻快跟手、消除动作标签里的假静止，同时保证自动抓取/视觉追手链不受一丝影响。
   - **怎么解决**：只在遥操作主循环加 1 条判断——只要遥操作开启了连续软死区（`leader_deadzone_deg > 0`），就跳过 `1.2°` 硬死区；`apply_j1_deadzone` 本体和 `hand_servo` 自动链零改动。
   - **改完看到什么变化**：轻轻左右带主臂，底座**一动就跟、没有"卡顿门槛"**，样本里 J1 冻结次数从几十次直接归零。

5. **捏夹爪护盾外段失灵 + 窗口到期手腕猛弹 `+4°`（`P6 → T6`）**
   - **原来是什么样**：人手扣扳机时手腕容易跟着轻微偏转，所以系统在捏/松扳机时开了一个 `0.20 s` 的"手腕 `4°` 防抖护带"。但有两个漏洞：① 触发源读的是映射后且带 `65%` 饱和截断的 `grip_map`——主臂扳机外侧约 35% 的行程里夹爪早就饱和在全开 `4.75 rad`，`grip_map` 根本不变，**所以刚开始捏扳机那一段护盾完全不生效**；② `0.20 s` 到期那一瞬间，`4°` 护带在 **1 拍（20 ms）内凭空撤掉**，手腕目标直接跳 `+4°`，既让人觉得手腕突然抽一下，还会顺带引发 P4 的加速度尖峰。实测后 3 条高速样本里，每条在合爪前后都有 **18 到 60 次** `>=3°` 的腕部单帧跳变。
   - **要解决什么**：扳机全行程只要一动就立刻护住手腕；护盾结束时平滑撤出，不再一拍猛弹。
   - **怎么解决**：① 触发源改读主臂扳机**原始角度变化率**（默认 `>15 °/s` 触发，实测静止手指噪声 `P90 = 8.0 °/s`，留近 `2×` 防误触余量），彻底消灭外段 35% 盲区；② 在 `0.20 s` 主护带之后增加 `0.10 s` 线性斜坡退场，把 `4°` 护带按每 20 ms 最多 `0.8°` 平缓松开（且护带本身是软死区，大幅移动腕部照常跟手，绝不锁腕）。
   - **改完看到什么变化**：不管夹爪之前张得多大，一扣扳机手腕就稳住不歪；合爪完成后手腕柔顺跟回，合爪前后腕部跳变归零。

6. **自碰撞缓存滞留 `100 ms`，手拉回来了臂还卡着（`P9 → T9`）**
   - **原来是什么样**：自碰撞检测按 `10 Hz`（每 `100 ms` 一次）缓存结果。一旦命中，哪怕你在 `10 ms` 内就把主臂拉回安全位，接下来最长 `90 ms` 系统仍直接拿旧缓存判碰撞，从臂原地僵住。
   - **要解决什么**：手一退回安全区，从臂马上恢复跟手。
   - **怎么解决**：缓存里一并记下命中时的关节角 `q_cached`；只要上次命中了碰撞且主臂任意关节移动超过 `0.5°`，立刻重算不干等 `100 ms`。
   - **改完看到什么变化**：碰边后往回一拉**立刻解锁**，彻底消除粘滞感。

---

#### 三、保数据质量（让录下来的 80 条真能高保真喂给 VLA 训练）

7. **60 Hz 相机录制帧率被误杀卡在 `21.5–23.8 fps`（`P1 → T1`）**
   - **原来是什么样**：原代码用"距上次录盘 `< 33.332 ms` 就丢弃"来做 30 fps 抽帧。但 60 Hz 相机每 `16.67 ms` 出一帧，第 2 帧经常在 `33.30 ms`（早到 `0.03 ms`）到达，刚好被误杀，只能等第 3 帧 `49.95 ms` 才录盘。结果 12 条样本帧间隔全在 `33.3 ms` 和 `50 ms` 之间跳，实测帧率全卡在 **`21.5–23.8 fps`**。
   - **要解决什么**：60 Hz 相机下稳定"两帧收一帧"，把录制帧率锁死在 **`30.0 fps`**。
   - **怎么解决**：改用**相位网格节流**（优先用相机硬件曝光时间戳），只要到了预期节拍前 `0.25` 周期（约 `8.3 ms`）内就正常接收，然后下一拍严格加一个周期（`33.33 ms`），既不误杀也不累积漂移。
   - **改完看到什么变化**：录下来的每条视频都是稳稳的 **`29.9–30.1 fps`**，帧间隔整齐落在 `33.3 ± 1.0 ms`。

8. **导出器遇断帧悄悄截断丢掉 `99.3%` 的帧（`P2 → T2`）**
   - **原来是什么样**：因为 P1 产生的大量 `50 ms` 断档，导出器 `export_lerobot_dataset.py` 在 `uniform` 模式下把断档拆成小段后，只保留最长的一小段且既不报错也不提醒。实测 `2673 / 2338 / 983` 帧的 3 条录包，导完静默只剩 **`8 / 7 / 8` 帧**！
   - **要解决什么**：杜绝"表面导出成功、实则混进 8 帧残片"的暗坑。
   - **怎么解决**：保留默认 `longest_run` 兼容旧测试，但只要有断帧就必打 `WARN` 并输出 `export_gap_report.json`；同时新增 `--gap-policy skip_episode` 与 `--max-gap-drop-ratio`（默认 `2%`），正式导 80 条时显式加 `--gap-policy skip_episode`，断帧超 `2%` 的坏条直接整条跳过。
   - **改完看到什么变化**：导出完一份报告清清楚楚写出每条有没有断帧；正式数据集里绝不会再混进被截断的废条。

9. **录包里末端位姿、相机位姿、关节速度全为 `NaN`（`P3 → T3`）**
   - **原来是什么样**：录制器本来就有 `tcp_mat4`、`T_cam2base`、`qd_meas` 三个字段，但采集流调用 `push_demo_frame` 时漏传了，12 条样本里这三列 **100% 是 `NaN`**，离线想查"抓取时相机离桌多近"都无从查起。
   - **要解决什么**：每帧落盘补全真实末端位姿、相机世界位姿和真实关节速度（读不到真实速度就传 `None`，绝不填假 `0`）。
   - **怎么解决**：落盘前复用现成的 `fk_tcp`、`compose_cam_to_base_transform` 和 `eval_state_at` 算好传进去（异常保护不阻塞录制）。
   - **改完看到什么变化**：之后每录完一条，离线工具都能直接画出末端和相机支架的真实 3D 离桌高度曲线。

10. **固化自动"安检门"脚本 + 清理基线（`T0 + T10`）**
    - **原来是什么样**：上一轮遥操作改动还没 commit 且混着来源不明的 `safe_exit.py`；体检脚本也是路径写死的临时文件。
    - **要解决什么**：先用 `T0` 干净提交基线（隔离 `safe_exit.py`）；再用 `T10` 沉淀出标准命令行安检门 `teleop_dataset_gate_offline_check.py`，一口气验完 **8 项硬指标**（帧率 `29.5~30.5`、无断帧、加速度不超限、J1 零冻结、腕部零跳变、每条刚好 1 次合爪、位姿非 NaN、元数据非空）。
    - **改完看到什么变化**：Stage A/B/C 试录完跑一行命令，**全绿才放行录 80 条**，彻底告别肉眼抽查。

> [!NOTE]
> **顺带提醒（不靠改代码解决的现场布景问题）**：本次体检 12 条腕部图还发现画面边缘拍到了**人手握着白色主臂**、桌面堆着**水瓶/红烟盒/打火机/鼠标/强反光物**，且单条里连续抓了 2~5 次。这些属于现场拍摄规范（详见文末 `§4.2`），正式开录 80 条前务必清桌、把主臂移出 `4:3` 裁剪区，并严格执行「1 条 = 1 次抓取 → 按 `Y`」。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 仓库与环境基准
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`（系统裸 `python3` 无依赖，禁止使用）
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **基线 commit**：`HEAD = a620ebe`（分支 `feat/cpp-rt-core`）
- **协作规范与台账**：[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[docs/taskbooks/README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)

### 0.2 前置门禁 `T0`（执行 T1–T10 前必须完成）
- 当前工作区存在上一轮未提交的遥操作改动，执行本任务书前须先将已确认文件单独提交为基线 commit：
  - 纳入基线：`config/default.yaml`、`utils/hand_servo_core.py`、`utils/teleop_bridge.py`、`utils/teleop_collect_flow.py`、`tools/teleop_collect.py`、`tools/teleop_sim_web.py`、`tests/test_soft_gripper_config.py`、`tests/test_teleop_vla_pipeline.py`、`AGENTS.md`。
  - **严格隔离**：[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py) 的当前工作区改动来源未确认，**严禁混入该基线 commit**，须先请用户确认去留后再单独处理。

### 0.3 架构与语言边界裁决
- **0 C++ 改动，全部改动位于 Python 层**：
  - 实读 [bindings_planner.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_planner.cpp#L116-L142) 确认：`IkPlannerCore.check_points_batch` 仅返回 `(m, 3)` 的 `[finger, body, camera]` 三列，其中 `camera` 列仅检查单个光心点；
  - 相机支架包络盒 `camera_box_tcp` 仅含 8 个角点，单个轨迹块抽样行（`validate_quintic_chunk` 抽样步长下 `<= ~20` 行）做批量 8 角点平面投影在 Python/NumPy 下仅需亚毫秒级计算，远低于 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) §3「C++ 准入六条」要求的 `>= 10 ms` 热点门槛。
- **0 新增 `utils/*.py` 模块**：所有运行期修复均在既有 L2/L3/L4 模块原函数上扩展，**不修改** [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py) 的 `LAYER_MODULES` 与 `FROZEN_EXCEPTIONS`（`FROZEN_EXCEPTIONS` 严禁新增）。
- **新增脚本登记**：T10 新增离线门禁脚本置于 `reference/reBot-DevArm-Grasp/scripts/checks/`，必须同步登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md) 与 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py)（`CHECKS` 集合）。若修改 `ALLOWED_LOCAL_MODS` 中的文件（如 `config/default.yaml`），须同步核对 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 注释。

### 0.4 严禁触碰清单与默认回退边界
- **严禁触碰清单**：
  1. `reference/reBot-DevArm-Grasp/cpp_core/`（验收时 `git diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/` 必须为空）；
  2. [tests/test_gripper_safety.py](file:///mnt/rebot/rebotRS/tests/test_gripper_safety.py) 不得修改、降级或豁免；
  3. 自动抓取链 `hand_servo:` 段（[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1126-L1165)）下的 `j1_deadzone_deg`、`vel_scale` 等参数不改；
  4. `RtLoopCore`（`cpp_core` 500 Hz 实时环）不改；
  5. [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) 已证伪禁区（J1 积分摩擦 `tau_i`、开环 `fs_assist_nm`、`side_observe_azimuth_blend: 0.5`、`_monitor_tick` 伪造 `0.0`）严禁重新引入。
- **默认回退边界**：
  - 本单所有新行为均满足以下两条之一：
    1. 仅在 `teleop.cruise_brake_mode: true` 或 `teleop.leader_deadzone_deg > 0` 的路径内生效，legacy 分支（`cruise_brake_mode: false` 且 `leader_deadzone_deg == 0`）保持逐位不变；
    2. 由新增/显式参数或默认值控制，旧值保持旧行为；**`teleop.max_tilt_deg` 保持 `135.0` 不收紧**（实测 12 条 14,364 帧中有 `16.61%` 及 `rest` 姿态 `87.4°` 自然 `>85°`，高空下完全安全），近桌防撞改由 `camera_box_floor` 8 角点几何实测高度（真实数据 `0.00%` 误拦）+ 单调向上脱困放行窗精准兜底，确保绝不过度保护或低位锁死。
- **Fail-Closed 与电机安全底线**：
  - 新增配置键越界时由 `_num(...)` 钳位或对非法类型/范围直接抛 `ValueError`（上电前阻断，不静默降级）。
  - 任何位置/轨迹校验失败绝不在半空松爪，保持 `q_safe` 原地刚性保持或走 `wall_slide_mode` 安全投影。

---

## 一、现状痛点与量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | `60 Hz` 相机被录制节流卡在 `21.5–23.8 fps` | [teleop_collect_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L549-L551) 判断 `tnow - _last_record_t < 1/30 - 1e-6`（`33.332 ms`）；`60 Hz` 相机第 2 帧常在 `33.30 ms` 到达被误丢，等到第 3 帧 `49.95 ms` 才落盘；12 条实测帧率全部仅 `21.5–23.8 fps` | `T1` |
| **P2** | 导出器 `uniform` 模式遇断帧静默截断，丢帧 `99.3%` | [export_lerobot_dataset.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L494-L516) 遇断帧仅取最长连续段并计入 `skip_counts["grid_gap"]`，无告警与报错跳过选项；实测 `2673 / 2338 / 983` 帧导出仅剩 `8 / 7 / 8` 帧 | `T2` |
| **P3** | `demo_trajectory.npz` 中 `tcp_mat4`、`T_cam2base`、`qd_meas` 全为 `NaN` | [teleop_collect_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L601-L616) 调用 `push_demo_frame` 时未传这 3 个字段；而 [dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L655-L691) 原生支持接收落盘；缺失导致录包无法做末端与相机安全离线审计 | `T3` |
| **P4** | 巡航块 Stage A `over_a` 分支无 `|a|<=amax` 校验，停手/撞墙出加速度尖峰 | [hand_servo_core.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_core.py#L1106-L1145) `over_a` 分支（L1110–L1114）把 `q_mid=q1a, v_mid=0` 硬塞进固定 `30 ms` 求解五次多项式且未校验 `AA`；Stage B（L1175）容差放宽至 `ar <= 1.30`。12 条中后 3 条高速配置 500 Hz `q_cmd` 加速度 `P99.9` 达 `30–32 rad/s²`（上限 `5.5 / 7.0`），约 `6%` 采样超上限 `1.3×` | `T4` |
| **P5** | `J1` 双重死区叠加造成起步发涩与标签走走停停 | [teleop_collect_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L402-L404) 在 `|qd0[0]| < 0.03` 时叠加调用 [apply_j1_deadzone](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_core.py#L905-L910)（`1.2°` 硬死区），与 bridge `0.28°` 软死区叠加；12 条样本每条出现 `3–65` 次"主臂动 `>0.5°` 而 `q_cmd[0]` 连续 `>=5` 帧不变" | `T5` |
| **P6** | 捏爪护盾外段失灵 + 窗口到期一拍 `+4°` 跳变 | [teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L957-L970) 触发源读的是经 `gripper_leader_open_ratio: 0.65`（[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1197)）饱和后的 `grip_map`，扳机外段 ~35% 行程不触发；到期后 `pinch_guard=4°` 一拍撤除，导致后 3 条合爪前后 bridge 目标出现每条 `18–60` 次单帧 `>=3°` 腕部跳变 | `T6` |
| **P7** | 相机支架盒 `camera_box_tcp` 未纳入安全与轨迹检查（且须防低位起点锁死与高空误卡） | [teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L703-L724) 仅检单光心 `camera_floor`，未检 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1103-L1105) 的 `scene_3d.camera_box_tcp`；10,000 组 URDF 采样实测即便 `tilt=81.1°` 贴桌也可压至 `-3.7 mm`（135° 内最深 `-22.9 mm`）；同时 12 条 14,364 帧实测 `16.61%` 高空动作及 `rest(87.4°)` 均 `>85°`，故 `max_tilt_deg` 保持 `135.0` 不压低 | `T7` |
| **P8** | `_project_safe_step` 逐轴贪心投影贴桌时可引发向上反跳 | [teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L806-L826) 二分 5 次后按 `(0, 5, 4, 3, 2, 1)` 逐轴直接拉满到 `q_step[j]`；真实 RS URDF 抽样实测出现下压 `-16.4 mm` 却上弹 `+11.7 mm`；修复须采用解耦 XY+Z 守卫防误卡横滑 | `T8` |
| **P9** | 自碰撞缓存滞留 `100 ms`，主臂拉回仍短暂冻结 | [teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L728-L741) 以 `self_collision_check_hz: 10.0` 缓存上次 `hits`；命中后最长 `100 ms` 内即便主臂已经拉回安全位，仍沿用旧 `hits` 拒批 | `T9` |
| **P10** | 审计脚本路径写死，缺可复用自动化门禁 | [20261208-04_dataset_quality_audit.py](file:///mnt/rebot/rebotRS/audit-dumps/20261208-04_dataset_quality_audit.py) 硬编码解包路径，无法直接用于 Stage A/C 试录和 80 条正式采集准入 | `T10` |

### P1 相机节流丢帧时序示意图
```text
相机曝光 (60Hz, 16.67ms):  |----16.67ms----|----33.30ms----|----49.95ms----|----66.63ms----|
旧门限 (<33.332ms 丢弃):   [收 0ms]       [丢]            [丢! 差0.03ms]  [收 49.95ms] -> 实际 20~23.8 fps
T1 相位网格 (due+33.33ms): [收 0ms]       [丢 <25ms]      [收 33.30ms]    [丢 <58ms]   [收 66.63ms] -> 稳锁 30.0 fps
```

---

## 二、分项实施规范（`T0..T10`，代码级细则）

### `T0`：隔离 `safe_exit.py`，独立提交上一轮遥操作基线（~0 行）
- **目的**：将上一轮已确认的遥操作工作区改动固化为独立基线 commit，使本单 `T1–T10` 的 diff 干净可审、可单 commit 回退；严禁把来源未确认的 `safe_exit.py` 混入。
- **精确执行命令**：
  ```bash
  GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
  $GIT add -- \
    AGENTS.md \
    reference/reBot-DevArm-Grasp/config/default.yaml \
    reference/reBot-DevArm-Grasp/utils/hand_servo_core.py \
    reference/reBot-DevArm-Grasp/utils/teleop_bridge.py \
    reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py \
    tools/teleop_collect.py \
    tools/teleop_sim_web.py \
    tests/test_soft_gripper_config.py \
    tests/test_teleop_vla_pipeline.py
  # 门禁确认：staged 清单中绝不允许出现 safe_exit.py
  $GIT diff --cached --name-only
  $GIT commit -m "chore(teleop): snapshot prior teleop denoise/cruise baseline before 20261208-01"
  ```
- **防呆红线**：`reference/reBot-DevArm-Grasp/utils/safe_exit.py` 与 `audit-dumps/` 均不暂存、不提交；若 `git diff --cached --name-only` 含 `safe_exit.py`，必须立即 `git reset HEAD -- reference/reBot-DevArm-Grasp/utils/safe_exit.py`。

---

### `T1`：录制节流改为相位网格锁稳 `30.0 fps`（~20 行）
- **目标文件**：[teleop_collect_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L174-L225)、[L540-L561](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L540-L561)、[L629-L664](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L629-L664)
- **修改细则**：
  1. **4 处状态初始化/复位同步新增 `self._next_record_due: Optional[float] = None`**：
     - `__init__`（L181 `_last_cam_exp_mono` 下方）
     - `start_episode`（L224 `_last_cam_exp_mono = None` 下方）
     - `finish_episode`（L639 `_last_cam_exp_mono = None` 下方）
     - `discard_episode`（L663 `_last_cam_exp_mono = None` 下方）
  2. **`handle_camera_frame`（L549–L555）精确替换**：
     ```python
     # 优先锚定相机真实硬件曝光时间戳；仅当缺失或非有限时回退系统 monotonic 时钟
     t_ref = (
         float(t_cam_mono)
         if (t_cam_mono is not None and math.isfinite(float(t_cam_mono)))
         else float(tnow)
     )
     period = 1.0 / float(self.tcfg.record_fps)
     # 相位网格判定：允许 0.25*period (~8.3 ms) 早到宽容窗，60 Hz 相机第 2 帧在 33.30 ms 稳定命中
     if self._next_record_due is not None and t_ref < self._next_record_due - 0.25 * period:
         return False
     if self._next_record_due is None:
         self._next_record_due = t_ref + period
     else:
         # 正常按固定 period 步进（零累积漂移）；若线程偶发卡顿超过 1 帧，自动重锚到 t_ref + 0.5*period 不连发补帧
         self._next_record_due = max(self._next_record_due + period, t_ref + 0.5 * period)
     self._last_record_t = tnow
     if frame_seq is not None:
         self._last_frame_seq = int(frame_seq)
     if t_cam_mono is not None and math.isfinite(float(t_cam_mono)):
         self._last_cam_exp_mono = float(t_cam_mono)
     ```
- **边界与兼容保护**：
  - 保留 `frame_seq` 去重（L540–541）与 `t_cam_mono <= _last_cam_exp_mono + 1e-6` 去重（L542–548）在节流之前执行；
  - 保留并更新 `self._last_record_t = tnow` 以维持既有测试或监控代码的属性访问兼容。
- **离线单测要求**（[tests/test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py)）：
  - `test_record_phase_grid_60hz_jitter`：模拟 `60 Hz` 曝光序列叠加固定种子 `±0.5 ms` 抖动持续 `10 s`（600 帧），断言录制平均帧率 `in [29.9, 30.1]` 且所有相邻落盘 `t_cam_mono` 间隔落在 `[32.3, 34.3] ms`；
  - `test_record_phase_grid_30hz_and_stall`：模拟 `30 Hz` 相机序列 `100%` 全收；模拟中段卡顿 `200 ms` 后恢复 `60 Hz`，断言恢复后不会连发两帧补账（相邻间隔仍 `>= 25 ms`）；
  - `frame_seq` 重复帧继续返回 `False`。

---

### `T2`：导出器 `uniform` 断帧显式告警与按比例跳条门禁（~45 行）
- **目标文件**：[export_lerobot_dataset.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L315-L335)、[L494-L561](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L494-L561)、[L564-L598](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L564-L598)、[L862-L968](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L862-L968)、[L1045-L1089](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L1045-L1089)、[L1340-L1405](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L1340-L1405)
- **修改细则**：
  1. **新增模块常量与参数校验（fail-closed）**：
     - `GAP_POLICIES = ("longest_run", "skip_episode")`
     - 在 `_build_resampled_alignment`、`align_episode_frames`、`export_dataset` 均新增带默认值的关键字参数：
       - `gap_policy: str = "longest_run"`（非法值立即 `raise ValueError(...)`）
       - `max_gap_drop_ratio: float = 0.02`（非有限或不在 `[0.0, 1.0]` 立即 `raise ValueError(...)`）
     - **关键防漏点**：`export_dataset` 内有**两处**调用 `align_episode_frames`（L920 首次对齐 + **L948 `include_global` 自动探测二次对齐**），两处必须**同时透传** `gap_policy=gap_policy, max_gap_drop_ratio=max_gap_drop_ratio`！
  2. **`_build_resampled_alignment`（L494–L561）断帧处理精确逻辑**：
     ```python
     gap_report: dict[str, Any] = {
         "episode_id": str(manifest.get("episode_id") or ep_path.name),
         "runs_count": 1 if rows else 0,
         "dropped_frames": 0,
         "total_grid_frames": len(rows),
         "drop_ratio": 0.0,
         "policy": str(gap_policy),
         "skipped": False,
     }
     skip_reason = ""
     if resample_mode == "uniform" and rows:
         runs: list[list[dict[str, Any]]] = []
         cur: list[dict[str, Any]] = []
         last_k: Optional[int] = None
         for row in rows:
             gk = int(row.get("grid_k", -1))
             if last_k is None or gk == last_k + 1:
                 cur.append(row)
             else:
                 runs.append(cur)
                 cur = [row]
             last_k = gk
         if cur:
             runs.append(cur)
         total_rows = sum(len(r) for r in runs)
         best = max(runs, key=len)
         dropped = total_rows - len(best)
         drop_ratio = float(dropped) / float(max(total_rows, 1))
         gap_report.update({
             "runs_count": len(runs),
             "dropped_frames": int(dropped),
             "total_grid_frames": int(total_rows),
             "drop_ratio": round(drop_ratio, 6),
         })
         if dropped > 0 or len(runs) > 1:
             skip_counts["grid_gap"] += int(dropped)
             print(
                 f"[WARN][export_lerobot_dataset] episode={gap_report['episode_id']} "
                 f"grid_gap runs={len(runs)} dropped={dropped}/{total_rows} "
                 f"({drop_ratio * 100.0:.2f}%) policy={gap_policy}",
                 file=sys.stderr,
             )
             if gap_policy == "skip_episode" and drop_ratio > float(max_gap_drop_ratio):
                 rows = []
                 skip_reason = "grid_gap"
                 gap_report["skipped"] = True
             else:
                 rows = list(best)
         else:
             rows = list(best)
     ```
     在返回 dict `out`（L534–561）中追加：`"gap_report": gap_report` 与 `"skip_reason": skip_reason`（空 `trimmed_indices` 早返回分支 L351 同步补默认 `"gap_report"` 与 `"skip_reason": ""`）。
  3. **`export_dataset` 汇总落盘（L1045–1089）**：
     - 收集 `gap_reports = [ep.get("gap_report") for ep in pre_aligned if ep.get("gap_report") is not None]`；
     - 写入 `out_path / "export_gap_report.json"`（JSON 含 `gap_policy`、`max_gap_drop_ratio`、`episodes_with_gaps`、`episodes_skipped_grid_gap`、`episodes` 列表）；
     - 同步在 `summary`（与 `export_summary.json`）追加 `"gap_policy": str(gap_policy)`、`"max_gap_drop_ratio": float(max_gap_drop_ratio)`、`"episodes_skipped_grid_gap": sum(1 for ep in pre_aligned if ep.get("skip_reason") == "grid_gap")`、`"gap_report_path": str(out_path / "export_gap_report.json")`；
     - 若全部 episode 均被跳过（`not kept_eps`），维持 L969 `raise ValueError(...)` 不变。
  4. **CLI 透传（L1361 & L1378）**：
     - `build_arg_parser` 新增 `--gap-policy`（`choices=GAP_POLICIES`, `default="longest_run"`）与 `--max-gap-drop-ratio`（`type=float`, `default=0.02`），在 `main()` 透传进 `export_dataset`。
     - **正式采集导出约定**：后续导出 80 条正式 VLA 数据集时，CLI 显式传 `--gap-policy skip_episode`。
- **离线单测要求**（`run_selftest()` + [tests/test_dataset_stream_export.py](file:///mnt/rebot/rebotRS/tests/test_dataset_stream_export.py)）：
  - 合成含 `1` 处断档（丢帧比例 `> 0.02`）的 episode：`gap_policy="skip_episode"` 返回 `frames_after_noop == 0`、`skip_reason == "grid_gap"`、`gap_report["skipped"] is True`；
  - 同一 episode 在 `gap_policy="longest_run"` 时向 `stderr` 输出 `WARN`、`frames_after_noop` 与旧行为逐位一致；
  - 非法 `gap_policy="bad"` 或 `max_gap_drop_ratio=1.5` 立即抛 `ValueError`。

---

### `T3`：补全 `tcp_mat4`、`T_cam2base` 与真实 `qd_meas` 录盘字段（~25 行）
- **目标文件**：[teleop_collect_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L1-L40)、[L563-L618](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L563-L618)
- **修改细则**：
  1. 在 `teleop_collect_flow.py` 顶部导入（与 `teleop_bridge.py:22` 一致）：
     `from utils.camera_utils import compose_cam_to_base_transform`
  2. 在 `handle_camera_frame` 中 `q_meas_arr` 确定之后、调用 `self.recorder.push_demo_frame(...)`（L601）之前，新增异常隔离计算块：
     ```python
     tcp_mat4: Optional[np.ndarray] = None
     t_cam2base: Optional[np.ndarray] = None
     qd_meas_arr: Optional[np.ndarray] = None
     fk_fn = getattr(self.ik, "fk_tcp", None)
     if callable(fk_fn):
         try:
             cand_tcp = np.asarray(fk_fn(q_meas_arr), dtype=np.float64).reshape(4, 4)
             if np.all(np.isfinite(cand_tcp)):
                 tcp_mat4 = cand_tcp
                 t_he = getattr(self.bridge, "T_he", None)
                 fcfg = getattr(self.bridge, "full_cfg", None)
                 if t_he is not None:
                     cand_c2b = np.asarray(
                         compose_cam_to_base_transform(tcp_mat4, t_he, fcfg),
                         dtype=np.float64,
                     ).reshape(4, 4)
                     if np.all(np.isfinite(cand_c2b)):
                         t_cam2base = cand_c2b
         except Exception:
             tcp_mat4 = None
             t_cam2base = None
     eval_fn = getattr(self.stream, "eval_state_at", None)
     if callable(eval_fn):
         try:
             # 注意时钟域：stream.eval_state_at 使用 time.perf_counter()（L394）；
             # 当 t_cam_mono 与 perf_counter 处于同域（差值 < 1.0 s）时优先用曝光时刻，否则用 perf_counter() 查询当前流态
             now_pc = time.perf_counter()
             t_eval = (
                 float(t_cam_mono)
                 if (t_cam_mono is not None and math.isfinite(float(t_cam_mono)) and abs(float(t_cam_mono) - now_pc) < 1.0)
                 else now_pc
             )
             ev_q = eval_fn(t_eval)
             if ev_q is not None and len(ev_q) >= 2 and ev_q[1] is not None:
                 cand_qd = np.asarray(ev_q[1], dtype=np.float64).reshape(-1)[:6]
                 if cand_qd.size == 6 and np.all(np.isfinite(cand_qd)):
                     qd_meas_arr = cand_qd
         except Exception:
             qd_meas_arr = None
     ```
  3. 将 `qd_meas=qd_meas_arr, tcp_mat4=tcp_mat4, T_cam2base=t_cam2base` 传入 `self.recorder.push_demo_frame(...)`（[dataset_recorder.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L655-L691) 原生支持这 3 个关键字参数）。**严禁在读不到真实 `qd` 时伪造 `np.zeros(6)`**。
- **离线单测要求**（[tests/test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py)）：
  - 使用假 `ik.fk_tcp` 与假 `stream.eval_state_at` 跑一帧 `handle_camera_frame` 并 `finish_episode`，读取落盘 `demo_trajectory.npz`，断言 `tcp_mat4`、`T_cam2base` 为有限 `4x4` 矩阵且与 `compose_cam_to_base_transform(fk(q), T_he, cfg)` 误差 `< 1e-12`，`qd_meas` 等于真实流速度；
  - 当 `stream` 无 `eval_state_at` 时，`qd_meas` 落盘为 `NaN`（不伪造 `0.0`）且 `tcp_mat4`/`T_cam2base` 仍正常落盘。

---

### `T4`：根治 `plan_teleop_cruise_brake_chunk` Stage A/B 加速度尖峰（~55 行）
- **目标文件**：[hand_servo_core.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_core.py#L1089-L1192)（`plan_teleop_cruise_brake_chunk`）
- **数学根因（已实读并离线实证）**：
  1. 原 L1106 `dv_lim = 0.90 * amax * tA` 忽略了五次多项式峰值系数 `1.5×`（即 `1.5 × 0.90 = 1.35×` 必超限）以及初始加速度 `qdd0` 的动量；
  2. 原 L1111–1114 `over_a`（及 L1150–1152 `over_b`）在物理刹停距离不足（如 `q_goal == q0` 且 `qd0 == vmax`）时硬把终点钳回 `(q1a, 0)`，迫使五次多项式产生 `a_peak ≈ 4.0 * v0 / tA`（在 `tA = 0.12 s` 下仍达 `50 rad/s²`！）。
- **经离线 2000 组随机 + 4 组极端边界实证的精确修复方案**（实测 `0/2000` 失败、`max_ar = 1.0199 <= 1.05`、`max_vr = 1.0035 <= 1.08`、`tA = 0.030 s` 零新增滞后）：
  1. 保持函数签名与默认参数不变；legacy `plan_hand_servo_quintic_chunk` 逐位不动。
  2. **Stage A 解析加速度上下界 + 条件 `over_a` 试算 + 自适应拉长**：
     - 当设定 `q_mid = q0a + 0.5 * (qda + v_mid) * tA + (1.0 / 12.0) * qdda * tA^2` 时，五次项 `a5 == 0`，加速度曲线退化为二次多项式 `a(u) = qdda*(1-u) + 6*c*u*(1-u)`（其中 `c = (v_mid - qda)/tA - 0.5*qdda`）。
     - 为使 `|a(u)| <= a_eff`（`a_eff = max(0.98 * amax, |qdda| + 1e-9)`）在整个 `u ∈ [0, 1]` 严格成立，`c` 的精确解析上下界为：
       ```python
       a_lim = 0.98 * amax
       a_eff = np.maximum(a_lim, np.abs(qdda) + 1e-9)
       c_hi = (2.0 * a_eff - qdda + 2.0 * np.sqrt(a_eff * np.maximum(a_eff - qdda, 0.0))) / 6.0
       c_lo = -(2.0 * a_eff + qdda + 2.0 * np.sqrt(a_eff * np.maximum(a_eff + qdda, 0.0))) / 6.0
       ```
     - 将 Stage A 放入最多 `8` 次的自适应拉长循环（`tA_target` 初值 `max(float(cruise_s), dt_f)`，上限 `0.16 s`）：
       ```python
       tA_target = max(float(cruise_s), dt_f)
       for _attempt_a in range(8):
           nA = max(2, int(round(tA_target / dt_f)) + 1)
           tA = float(nA - 1) * dt_f
           v_lo_a = qda + (0.5 * qdda + c_lo) * tA
           v_hi_a = qda + (0.5 * qdda + c_hi) * tA
           v_mid = np.clip(v_des, v_lo_a, v_hi_a)
           v_mid = np.clip(v_mid, -vmax, vmax)
           q_mid = q0a + 0.5 * (qda + v_mid) * tA + (1.0 / 12.0) * qdda * (tA * tA)
           # 若开启 TCP 线速限幅，按比例缩放 v_mid 后必须保持在 [v_lo_a, v_hi_a] 并重算 q_mid
           if fk_fn is not None and float(max_tcp_vel_m_s) > 0.0:
               p0 = np.asarray(fk_fn(q0a), dtype=np.float64)[:3, 3]
               pm = np.asarray(fk_fn(q_mid), dtype=np.float64)[:3, 3]
               tcp_dist = float(np.linalg.norm(pm - p0))
               tcp_vel = tcp_dist / max(tA, 1e-6)
               if tcp_vel > float(max_tcp_vel_m_s) * 1.05:
                   sc = float(max_tcp_vel_m_s) / tcp_vel
                   v_mid = np.clip(qda + sc * (v_mid - qda), v_lo_a, v_hi_a)
                   v_mid = np.clip(v_mid, -vmax, vmax)
                   q_mid = q0a + 0.5 * (qda + v_mid) * tA + (1.0 / 12.0) * qdda * (tA * tA)
           if lo_a is not None and hi_a is not None:
               q_mid = np.clip(q_mid, lo_a + 1e-4, hi_a - 1e-4)
           same_a = ((q1a - q0a) * (q_mid - q0a)) > 0.0
           over_a = same_a & (np.abs(q_mid - q0a) > np.abs(dq))
           # 逐轴求解五次多项式：对 over_a 轴先试算 (q1a[j], 0.0)，仅当 |aa|<=1.02*amax 且 |va|<=1.05*vmax 时采纳钳位；
           # 否则退回解析平滑的 (q_mid[j], v_mid[j])（不制造硬刹尖峰，后续 validate_quintic_chunk 守虚拟墙）
           ...
           vrA = float(np.max(np.abs(VA) / vmax[None, :]))
           arA = float(np.max(np.abs(AA) / amax[None, :]))
           if (arA <= 1.05 and vrA <= 1.08) or tA >= 0.16:
               break
           tA_target = min(0.16, tA * max(1.25, math.sqrt(max(arA, 1.0)) * 1.05, vrA * 1.05))
       ```
  3. **Stage B 刹停尾同步升级（L1147–1179）**：
     - 同样对 `over_b` 轴改为“先试算 `_quintic_coeffs(q_mid[j], v_mid[j], 0.0, q1a[j], tB)`，仅当 `max(|ab|) <= 1.02 * amax[j]` 且 `max(|vb|) <= 1.05 * vmax[j]` 时采纳 `q1a[j]`，否则使用自然刹停点 `qs[j] = clip(q_mid[j] + 0.5 * v_mid[j] * tB, lo_a+1e-4, hi_a-1e-4)`”；
     - Stage B 接受门限（L1175）由 `ar <= 1.30` 收紧为 **`ar <= 1.05`**（循环上限可放宽至 `10` 次，最大时长仍封顶 `1.5 s`）。
  4. **返回值与 `ok` 判定（L1188–1192）**：
     - 计算 `acc_ratio_max = float(np.max(np.abs(A) / amax[None, :]))` 与 `vel_ratio_max = float(np.max(np.abs(V) / vmax[None, :]))`；
     - `ok` 增加有限性 + 关节范围判定（保持原样）；返回 dict 新增 `"acc_ratio_max": acc_ratio_max` 与 `"vel_ratio_max": vel_ratio_max` 供审计。
- **离线单测要求**：新增 [tests/test_teleop_cruise_brake_acc.py](file:///mnt/rebot/rebotRS/tests/test_teleop_cruise_brake_acc.py)：
  - 固定种子 `np.random.default_rng(42)` 生成 `2000` 组随机 `(q0, qd0 <= vmax, qdd0 <= amax, q_goal in q0 ± 18°, qd_goal)`（`q0` 留足距关节限位的刹停余量）；
  - 覆盖 4 类极端边界：大阶跃（`+18°`）、急停（`q_goal == q0, qd0 == vmax, qdd0 == 0`）、满加急停（`q_goal == q0, qd0 == vmax, qdd0 == amax`）、高速瞬间反向（`q_goal = q0 - 18°, qd0 == vmax, qdd0 == amax`）；
  - 断言全部用例满足 `ok == True`、`acc_ratio_max <= 1.05`、`vel_ratio_max <= 1.08`、`V[-1] == 0`、`A[-1] == 0`、`Q` 全程在 `[joint_lo, joint_hi]` 内，且 `sudden_stop` 的 Stage A 时长保持 `<= 0.05 s`（不拖慢响应）。

---

### `T5`：开启软死区时旁路 `J1` 硬死区（~5 行）
- **目标文件**：[teleop_collect_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_collect_flow.py#L402-L404)
- **Before / After 精确代码**：
  ```python
  # Before (L402-404):
  j1_moving = ev is not None and abs(float(qd0[0])) >= 0.03
  if not j1_moving:
      qgoal = apply_j1_deadzone(qgoal, q0, self.hcfg)

  # After:
  j1_moving = ev is not None and abs(float(qd0[0])) >= 0.03
  has_soft_dz = float(getattr(self.tcfg, "leader_deadzone_deg", 0.0)) > 0.0
  if not j1_moving and not has_soft_dz:
      qgoal = apply_j1_deadzone(qgoal, q0, self.hcfg)
  ```
- **防呆红线**：**不改** [apply_j1_deadzone](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/hand_servo_core.py#L905-L910) 本体，确保自动视觉追手链 `hand_servo` 逐位不变；`J1` 物理粘滑仍统一由规划层 `j1_min_active_vel_rad_s` 跨区，严禁加回 `tau_i` / `fs_assist_nm`。
- **离线单测要求**（[tests/test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py)）：
  - `leader_deadzone_deg=0.28`、`qd0[0]=0` 时，`qgoal[0]` 偏离 `q0[0]` `+0.5°` 能完整透传不归零；
  - `leader_deadzone_deg=0.0`、`qd0[0]=0` 时，`+0.5°`（`< 1.2°`）仍被 `apply_j1_deadzone` 锁在 `q0[0]`，逐位兼容旧逻辑。

---

### `T6`：捏爪护盾改读原始扳机角速度 + 到期线性斜坡退场（~35 行）
- **目标文件**：[teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L127)、[L219](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L219)、[L589-L633](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L589-L633)、[L957-L970](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L957-L970)、[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1208)
- **修改细则**：
  1. **新增向后兼容配置键**：
     - `TeleopConfig`（L127 下方）：`pinch_trigger_deg_s: float = 15.0`、`pinch_release_ramp_s: float = 0.10`；
     - `parse_teleop_config`（L219 下方）：
       - `pinch_trigger_deg_s=_num(r, "pinch_trigger_deg_s", 15.0, 2.0, 60.0)`
       - `pinch_release_ramp_s=_num(r, "pinch_release_ramp_s", 0.10, 0.0, 0.50)`（设为 `0.0` 精确退回旧无斜坡行为）
     - `default.yaml` `teleop:` 段（L1208 `pinch_hold_s: 0.20` 下方）追加：
       ```yaml
       pinch_trigger_deg_s: 15.0       # 主臂扳机原始角速度触发阈值 (°/s，实测静止 P90=8°/s，留 ~2x 余量且绕开 open_ratio=0.65 盲区)
       pinch_release_ramp_s: 0.10      # 护盾主窗口结束后 4° 护带线性退场时长 (s，消除到期单拍 +4° 跳变)
       ```
  2. **状态字段初始化与复位**：
     - `__init__`（L589 下方）与 `_reset_filters`（L630 下方）均新增 `self._prev_grip_raw_deg: Optional[float] = None`（继续保留 `_prev_grip_map` 不删除以免破坏既有属性引用）。
  3. **`update()` 触发源与斜坡退场精确替换（L957–L970）**：
     ```python
     if float(self.cfg.pinch_hold_s) > 0.0:
         # 用与 map_leader (L355-357) 一致的 unwrap_deg 解卷绕主臂扳机原始角，避免 ±180° 跨越误触发
         grow = self.joint_map.joints[6]
         g_closed = float(grow.get("leader_closed_deg", grow["leader_range_deg"][0]))
         g_open = float(grow.get("leader_open_deg", grow["leader_range_deg"][1]))
         grip_raw_deg = self.joint_map.unwrap_deg(
             float(leader_positions_deg[6]), [min(g_closed, g_open), max(g_closed, g_open)]
         )
         ramp_s = float(self.cfg.pinch_release_ramp_s)
         if not just_engaged and self._prev_grip_raw_deg is not None:
             if abs(grip_raw_deg - self._prev_grip_raw_deg) / max(dt, 1e-3) > float(self.cfg.pinch_trigger_deg_s):
                 self._pinch_hold_until = max(
                     self._pinch_hold_until,
                     tnow + float(self.cfg.pinch_hold_s) + ramp_s,
                 )
         self._prev_grip_raw_deg = float(grip_raw_deg)
         self._prev_grip_map = float(grip_map)
         if tnow <= self._pinch_hold_until and self.q_safe is not None:
             if ramp_s > 0.0:
                 rem = max(0.0, self._pinch_hold_until - tnow)
                 scale = min(1.0, rem / ramp_s)
             else:
                 scale = 1.0
             pinch_guard = math.radians(4.0) * scale
             for j in (3, 4, 5):
                 diff_j = float(q_target[j] - self.q_safe[j])
                 adiff_j = abs(diff_j)
                 if adiff_j <= pinch_guard:
                     q_target[j] = self.q_safe[j]
                 else:
                     q_target[j] = self.q_safe[j] + math.copysign(adiff_j - pinch_guard, diff_j)
     ```
- **离线单测要求**（[tests/test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py)）：
  - (a) `open_ratio=0.65` 下扳机位于外段饱和区（`grip_map` 恒为 `4.75 rad`），让 `leader_positions_deg[6]` 以 `25 °/s` 变化，断言 `J4..J6` 的 `3°` 腕部扰动被护盾完整滤除；
  - (b) 触发后保持腕部恒偏 `5°` 并以 `dt=0.02 s` 推进过 `pinch_hold_s + pinch_release_ramp_s`，断言每步 `J4..J6` `q_target` 增量 `<= 4.0 * (0.02 / 0.10) + 0.15 = 0.95°`（彻底消除 `+4°` 单拍跳变）；
  - (c) `pinch_release_ramp_s=0.0` 时精确保留旧无斜坡行为；非法配置（如 `pinch_trigger_deg_s=0.5`、`pinch_release_ramp_s=-0.1`）抛 `ValueError`。

---

### `T7`：将 `camera_box_tcp` 8 角点纳入防撞并配单调脱困逃生窗（保留 `max_tilt_deg=135°` 防误卡，~55 行）
- **目标文件**：[teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L559-L574)、[L701-L783](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L701-L783)、[L1014-L1031](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L1014-L1031)、[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L290-L295)
- **防过度保护裁决（实测 12 条 14,364 帧依据）**：
  - **保持 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1187) `max_tilt_deg: 135.0` 不压低**（实测 `rest` 姿态 `tilt=87.4°`，12 条真实数据 `16.61%` 高空动作 `>85°` 且此时 `cbox_min_z >= 261 mm`）；仅在 `scripts/verify_sources.py` 的 `config/default.yaml` 注释补录 T6 新增的 `pinch_trigger_deg_s` / `pinch_release_ramp_s`。
- **修改细则**：
  1. **`TeleopSafetyBridge.__init__`（L573 后）解析与预计算 8 角点局部坐标（fail-closed）**：
     ```python
     cbox = (self.full_cfg.get("scene_3d") or {}).get("camera_box_tcp") or {}
     raw_size = cbox.get("size_m", (0.045, 0.098, 0.042))
     raw_off = cbox.get("center_offset_from_cam_m", (-0.008, 0.0, 0.004))
     size_arr = np.asarray(raw_size, dtype=np.float64).reshape(-1)
     off_arr = np.asarray(raw_off, dtype=np.float64).reshape(-1)
     if size_arr.size != 3 or not np.all(np.isfinite(size_arr)) or np.any(size_arr <= 0.0):
         raise ValueError(f"scene_3d.camera_box_tcp.size_m must be 3 positive finite numbers, got {raw_size!r}")
     if off_arr.size != 3 or not np.all(np.isfinite(off_arr)):
         raise ValueError(f"scene_3d.camera_box_tcp.center_offset_from_cam_m must be 3 finite numbers, got {raw_off!r}")
     self._cam_box_offset = off_arr.copy()
     hx, hy, hz = 0.5 * size_arr
     self._cam_box_local_corners = np.array([
         [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
         [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
     ], dtype=np.float64)
     ```
  2. **新增 `_camera_box_corners_z(self, T_tcp: np.ndarray) -> np.ndarray`**（严格对齐 [scene_3d_ref.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/scene_3d_ref.py#L1205-L1278)）：
     ```python
     def _camera_box_corners_z(self, T_tcp: np.ndarray) -> np.ndarray:
         R = T_tcp[:3, :3]
         center_tcp = self.T_he[:3, 3] + self._cam_box_offset
         c_w_z = float(R[2, :] @ center_tcp + T_tcp[2, 3])
         return self._cam_box_local_corners @ R[2, :] + c_w_z
     ```
  3. **接入单拍安全检查（`_q_safety_violations` L719–L724 后）**：
     ```python
     cam_box_min_z = float(np.min(self._camera_box_corners_z(T_tcp)))
     if cam_box_min_z < float(self.cfg.table_z_m) + float(self.cfg.floor_extra_margin_m):
         out.append("camera_box_floor")
     ```
     确认 `update()` L1016 `hard_block` **仅包含** `fk_error` 与 `self_collision*`，因此 `camera_box_floor` 自动走 `wall_slide_mode` 平滑投影而不冻结。
  4. **接入整块轨迹检查 + 单调向上脱困放行窗（`validate_quintic_chunk` L770–L782）**：
     - 独立于 `if self.arm_planner is not None:` 执行（即使无自碰模型也必查相机盒）；
     - **防低位永久锁死核心逻辑**：若起点 `z0` 因跟踪滞后/重力下垂已微低于 `lim_box`（`table_z_m + 0.5 * floor_extra_margin_m`），只要轨迹不再继续下探且终点不低于起点，**必须放行让操作员把臂抬出**！
     ```python
     lim_box = float(self.cfg.table_z_m) + 0.5 * float(self.cfg.floor_extra_margin_m)
     try:
         z_samples = [
             float(np.min(self._camera_box_corners_z(
                 np.asarray(self.fk_tcp_fn(arr[ri]), dtype=np.float64).reshape(4, 4)
             )))
             for ri in rows
         ]
     except Exception as exc:
         return False, f"traj_camera_box_error:{exc}"
     z0, z_end = z_samples[0], z_samples[-1]
     if z0 >= lim_box:
         if min(z_samples) < lim_box:
             return False, "traj_camera_box_clearance"
     else:
         # 单调向上脱困逃生窗：允许抬升远离桌面，仅拦继续向下扎或未脱困
         if min(z_samples) < z0 - 0.002 or z_end < z0 - 0.0005:
             return False, "traj_camera_box_clearance"
     ```
- **离线单测要求**（[tests/test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py)）：
  - `tilt = 81°` 贴桌（光心高于 `camera_min_z_m` 但盒角点 `< table_z_m + floor_extra_margin_m`）：单拍命中 `"camera_box_floor"`，正常下压轨迹返回 `(False, "traj_camera_box_clearance")`；
  - **低位脱困防卡死验证**：起点 `cbox_min_z = 3 mm < 5 mm` 时，继续下探到 `1 mm` 的轨迹被拒批，但向上抬升至 `15 mm` 的轨迹**必须返回 `(True, "")`**；
  - 高空 `tilt = 100°`（`tcp_z = 0.25 m`）与 `rest` 姿态（`87.4°`）：单拍与轨迹块均顺利通过（零误卡）；
  - 非法 `size_m: [0, 0.1, 0.04]` 构造 `TeleopSafetyBridge` 时立即抛 `ValueError`。

---

### `T8`：`_project_safe_step` 贴桌反向窜动先复现后条件修复（~25 行，有条件）
- **目标文件**：[teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L806-L826)
- **实施细则（先证伪/复现，严禁盲改）**：
  1. **第一步（写离线复现单测）**：在 [tests/test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py) 使用真实 RS URDF FK（`RobotModel` / `ArmPlanner`）构造至少 3 组贴桌姿态（TCP 距 `z_floor` 余量 `2–5 mm`，`J2+J3` 同时后拉使 `q_step` 触及 `z_floor`），调用 `bridge._project_safe_step(q_base, q_step, now=1.0)`，计算：
     - `dp_want = fk(q_step)[:3, 3] - fk(q_base)[:3, 3]`
     - `dp_got = fk(q_proj)[:3, 3] - fk(q_base)[:3, 3]`
     - 断言 `dp_got[2] <= max(0.0, dp_want[2]) + 0.002`（无 `>2 mm` 上弹）且水平点积 `dp_got[0]*dp_want[0] + dp_got[1]*dp_want[1] >= -1e-6`（无反向前窜）。
  2. **第二步（按实测分支处理）**：
     - **若未改源码测试即全绿（F10 未复现）**：**跳过对 `_project_safe_step` 的修改**，保留上述守护单测并在验收报告中注明“真实运动学复现未触发 F10”；
     - **若复现失败（确认存在反窜/上弹）**：在 L819–L826 逐轴试探循环加入**解耦 XY + Z 防上弹守卫**（不用 3D 总点积，避免“大力度下压 + 轻微横滑”时误拦贴桌横滑造成卡僵）：
       ```python
       p_base = np.asarray(self.fk_tcp_fn(q_base), dtype=np.float64)[:3, 3]
       p_step = np.asarray(self.fk_tcp_fn(q_step), dtype=np.float64)[:3, 3]
       dp_want = p_step - p_base
       xy_want = math.hypot(float(dp_want[0]), float(dp_want[1]))
       p_best = np.asarray(self.fk_tcp_fn(q_best), dtype=np.float64)[:3, 3]
       for j in (0, 5, 4, 3, 2, 1):
           if abs(float(q_step[j] - q_best[j])) < 1e-9:
               continue
           cand = q_best.copy()
           cand[j] = q_step[j]
           if self._q_safety_violations(cand, now=now):
               continue
           p_cand = np.asarray(self.fk_tcp_fn(cand), dtype=np.float64)[:3, 3]
           dp_j = p_cand - p_best
           # 往下按时不允许单轴跳起 > 2 mm；有明显水平意图时不允许水平反向窜动
           if float(dp_want[2]) <= 0.0 and float(dp_j[2]) > 0.002:
               continue
           if xy_want > 1e-4 and float(dp_j[0] * dp_want[0] + dp_j[1] * dp_want[1]) < -1e-6:
               continue
           q_best = cand
           p_best = p_cand
       ```
     - **防卡僵单测补充**：构造“大力下压 + 横向拖动”（`dp_want` 含大 `-z` 与 `+x/+y`）贴桌用例，断言投影后水平仍有效前进（不因贴墙僵死）。

---

### `T9`：自碰撞缓存失效按主臂位移立即重算（~12 行）
- **目标文件**：[teleop_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L602)、[L624-L636](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L624-L636)、[L728-L741](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L728-L741)
- **Before / After 精确代码**：
  1. `__init__`（L602）与 `_reset_filters`（L636 后）：
     `self._collision_cache: tuple[float, list[str], Optional[np.ndarray]] = (0.0, [], None)`
  2. `_q_safety_violations`（L728–L741）：
     ```python
     if self.arm_planner is not None:
         period_c = 1.0 / float(self.cfg.self_collision_check_hz)
         moved_out = bool(
             self._collision_cache[1]
             and self._collision_cache[2] is not None
             and float(np.max(np.abs(q - self._collision_cache[2]))) > math.radians(0.5)
         )
         if (now - self._last_collision_check_t >= period_c) or moved_out:
             try:
                 ens = getattr(self.arm_planner, "_ensure_collision_model", None)
                 if callable(ens) and getattr(self.arm_planner, "_cm", None) is None:
                     ens()
                 hits = list(self.arm_planner._collision_check_q(q, scene=None, block_mode="none"))
             except Exception:
                 hits = ["self_collision_check_error"]
             self._last_collision_check_t = now
             self._collision_cache = (now, hits, np.asarray(q, dtype=np.float64).copy())
             if hits:
                 out.append("self_collision:" + str(hits[0]))
         elif self._collision_cache[1]:
             out.append("self_collision:" + str(self._collision_cache[1][0]))
     ```
- **离线单测要求**（[tests/test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py)）：
  - 假 `arm_planner._collision_check_q` 在 `q[0] > 0.2` 时报 `["link3-link5"]`、否则返回 `[]`；
  - `t=1.000` 命中自碰撞 → `t=1.005`（仅过 `5 ms < 100 ms`）回拉 `1.0°` 到无碰位，断言同一拍立即放行且 `violations` 为空；
  - 若 `t=1.005` 仅微动 `0.1°`（`<= 0.5°`），仍复用缓存不触发多余检测调用。

---

### `T10`：沉淀可复用离线数据集质量门禁脚本 `teleop_dataset_gate_offline_check.py`（~130 行）
- **目标文件与三件套登记**：
  1. 新建 `reference/reBot-DevArm-Grasp/scripts/checks/teleop_dataset_gate_offline_check.py`；
  2. 登记 [scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md#L72-L116)（`checks/` 表新增 1 行，注明 `[selftest]`）；
  3. 登记 [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py#L39-L55) 的 `CHECKS` 集合，**且同步更新 L153 `"checks": 23` → `24`**（不改这行计数会触发 `test_file_sets` 失败！）；
  4. 在 [tests/test_teleop_vla_pipeline.py](file:///mnt/rebot/rebotRS/tests/test_teleop_vla_pipeline.py) 增加合成集门禁单测。
- **AST 布局硬约束（`test_scripts_layout.py` L160–212 强制检查）**：
  - 脚本内凡基于 `__file__` 计算路径，**必须且只能写** `DEVARM_ROOT = Path(__file__).resolve().parents[2]`（指向 `reference/reBot-DevArm-Grasp/`，默认配置即 `DEVARM_ROOT / "config" / "default.yaml"`）；**禁止**出现 `parents[3]`、`parents[4]` 或任何 `Path(__file__).parent...` 链！
- **CLI 接口与退出码语义**：
  - 参数：`--root <ep_or_root_dir>`（既支持单个 `ep_*` 目录也支持含多条 `ep_*` 的日期/总目录）、`--config <yaml>`（默认 `DEVARM_ROOT / "config" / "default.yaml"`）、`--json-out <path>`（可选写汇总报告）、`--min-fps 29.5`、`--max-fps 30.5`、`--selftest`（离线合成 1 条 PASS + 1 条 FAIL 自检）；
  - 退出码：`0` = 全部 episode 8 项全通过；`1` = 任一条任一项不通过或未发现 episode；`2` = 参数非法。
- **8 项硬门禁精确判定公式**（复用 [20261208-04_dataset_quality_audit.py](file:///mnt/rebot/rebotRS/audit-dumps/20261208-04_dataset_quality_audit.py) 核心计算并修正窗口口径）：
  1. `fps_ok`：`t = demo["t_cam_mono"]`（无效回退 `t_mono`），`fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)`（或 `len(t) / dur`）落入 `[min_fps, max_fps]`；
  2. `no_grid_gap`：调用 `export_lerobot_dataset.align_episode_frames(ep, target_fps=30.0, resample_mode="uniform", gap_policy="skip_episode")`（无真实 PNG 时可由脚本内同口径网格连续性检查兜底，保证纯 `.npz` 归档也能检出 `grid_gap`），断言 `skip_reason != "grid_gap"` 且 `gap_report["dropped_frames"] == 0`；
  3. `rt_acc_ok`：读 `trace.npz` 有效 `500 Hz` 步（`1.5 ms < dt < 2.5 ms`），计算 `q_cmd` 二阶差分 `a`，每轴 `P99.9(a[:, j]) <= 1.05 * amax[j]`（`amax` 从 `config` `teleop.max_joint_acc_arm / wrist` 读，默认 `[5.5]*3 + [7.0]*3`）；
  4. `j1_zero_freeze`：沿用审计脚本 L38–45，统计「`|q_cmd[k, 0] - q_cmd[k-1, 0]| < 1e-7` 连续 `>= 5` 帧且期间 `|∑Δleader_raw[:, 0]| > 0.5°`」次数，断言 `== 0`；
  5. `wrist_zero_jump`：找所有夹爪目标变化点 `|Δgrip_target| > 0.03` 的时间戳，在精确时间窗 **`±0.3 s`** 内（基于时间戳差而非写死 20 帧）统计 `max(|Δq_cmd[:, 3:6]|) >= radians(3.0)` 次数，断言 `== 0`；
  6. `single_grasp_close`：`closes = int(((gt[:-1] > 2.65) & (gt[1:] <= 2.65)).sum())`，断言 `closes == 1`；
  7. `poses_finite`：`demo["tcp_mat4"]` 与 `demo["T_cam2base"]` 存在且 `100%` 全量有限（无 `NaN`/`Inf`）；
  8. `meta_nonempty`：`manifest["extra_meta"]["task_text"]` 与 `manifest["extra_meta"]["episode_scope"]` 均为非空字符串。
- **JSON 输出结构**：`{"passed": bool, "episodes_total": int, "episodes_passed": int, "episodes": [{"episode_id": str, "passed": bool, "failed_checks": list[str], "metrics": {...}}]}`。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯离线合成/Mock，零真机依赖）

请在提交 `T0` 基线并完成 `T1–T10` 后，在 `/mnt/rebot/rebotRS` 下逐条运行以下全部门禁（全部须以退出码 `0` 或明确预期退出码通过）：

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
GIT="/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS
GRASP=$ROOT/reference/reBot-DevArm-Grasp

# 1. 语法编译校验
$PY -m py_compile \
  $GRASP/utils/hand_servo_core.py \
  $GRASP/utils/teleop_bridge.py \
  $GRASP/utils/teleop_collect_flow.py \
  $GRASP/scripts/analysis/export_lerobot_dataset.py \
  $GRASP/scripts/checks/teleop_dataset_gate_offline_check.py \
  $ROOT/tests/test_teleop_cruise_brake_acc.py \
  $ROOT/tests/test_teleop_vla_pipeline.py \
  $ROOT/tests/test_dataset_stream_export.py

# 2. L0~L5 架构分层与 scripts 布局双门禁
$PY -m unittest $ROOT/tests/test_layering.py $ROOT/tests/test_scripts_layout.py

# 3. 上游源码完整性校验（必须退出码 0）
$PY $ROOT/scripts/verify_sources.py

# 4. 导出器自检（含 T2 gap_policy 断言）
$PY $GRASP/scripts/analysis/export_lerobot_dataset.py --selftest

# 5. 定向回归与新增安全单测
$PY -m pytest \
  $ROOT/tests/test_teleop_cruise_brake_acc.py \
  $ROOT/tests/test_teleop_vla_pipeline.py \
  $ROOT/tests/test_soft_gripper_config.py \
  $ROOT/tests/test_dataset_stream_export.py \
  $ROOT/tests/test_gripper_safety.py

# 6. 全量回归测试
$PY -m pytest -q $ROOT/tests/

# 7. C++ 零改动断言（输出必须为空）
$GIT diff --stat -- $GRASP/cpp_core/

# 8. 门禁脚本负样本反证（对 12 条旧样本应返回退出码 1，证明门禁可拦截已知缺陷）
$PY $GRASP/scripts/checks/teleop_dataset_gate_offline_check.py \
  --root $ROOT/audit-dumps/20261208-04_extract/20261208 || echo "EXPECTED_FAIL_RC=$?"
```

- **必过断言**：
  - 步骤 1–6 全绿通过；步骤 7 输出空；步骤 8 打印 `EXPECTED_FAIL_RC=1` 且 JSON 报告准确命中旧样本的 fps / 加速度 / J1 冻结 / `tcp_mat4` NaN 问题。

### 3.2 分阶段有支撑真机灰度（`Stage A → B → C`）

> [!CAUTION]
> 真机开始前确认独立硬件支撑与急停开关在位；注意 **`--log` 参数在 `teleop_collect.py` 中不存在**（会 `exit 2`），切勿传入；采集样本默认直写 `/mnt/rebot/datasets/grasp_episodes/`（严禁传 `--workspace-dir /home/knox/...` 占系统盘）。

| 阶段 | 启动命令与现场条件 | 验收判据（全过方可进下一阶段） |
|---|---|---|
| **Stage A（低速高空摸底）** | `PY=/home/knox/miniforge3/envs/rebot/bin/python`<br>`$PY /mnt/rebot/rebotRS/tools/teleop_collect.py --live --handoff-mode ready --vel-scale 0.55`<br>条件：TCP 远离桌面 `>= 15 cm`；完成悬停 3 s、高速摆动、空捏/松扳机各录 1 条共 2 条 | 跑 `T10` 检查：`fps ∈ [29.5, 30.5]`、500 Hz `P99.9 acc <= 1.05 * amax`、`J1` 冻结 `0` 次、扳机前后腕部单帧跳变 `0` 次、`tcp_mat4/T_cam2base` 全非 `NaN` |
| **Stage B（放开限速与边界撞墙）** | `$PY /mnt/rebot/rebotRS/tools/teleop_collect.py --live --handoff-mode ready --vel-scale 0.95`<br>条件：远离桌面，执行 `60°` 快速摆动急停、主动触发 `wall_slide_mode` 关节软限位 | `T10` 加速度门禁通过（零 `30+ rad/s²` 尖峰）；`RtLoopCore` 零 `hold_only` 急停；贴软限位平稳滑行不踢出 `ALIGNING` |
| **Stage C（近桌实抓 5 条准入）** | 同 Stage B 命令；现场按采集 SOP 摆好场景，试录 **5 条**完整单目标抓取并按 `Y` 保存 | ① 高空抬平/侧抓（`85°~115°`）顺畅零误卡，近桌大倾角下探时触发 `camera_box_floor` 平滑投影不擦桌，且低位回拉可立即顺畅脱困；② 5 条样本跑 `T10` **全 8 项 5/5 通过**；③ 人工抽检腕部图确认画面无人手与桌面杂物。<br>➡️ **Stage C 通过后方可录满 80 条并用 `--gap-policy skip_episode` 导出 LeRobot v3** |

---

## 四、交付复用清单要求与现场操作规范

### 4.1 交付复用清单要求（执行完成后必填）
执行者在提交最终验收说明时，必须附带完整复用清单表，列明：
- **复用文件 | 复用函数/常量名 | 行号 | 本单改动说明**（须涵盖 `plan_teleop_cruise_brake_chunk`、`TeleopSafetyBridge._q_safety_violations`、`TeleopSafetyBridge._project_safe_step`、`compose_cam_to_base_transform`、`handle_camera_frame`、`align_episode_frames`、`20261208-04_dataset_quality_audit.py` 等）。

### 4.2 正式 80 条 VLA 数据采集现场 SOP（非代码约束）
1. **机位清理**：将白色主臂 `reBot Arm 102` 与操作员手腕移至从臂底座侧后方腕部相机裁剪区（`848×480` 中心 `4:3`）视野外；清空桌面水瓶、烟盒、打火机、鼠标垫与强反光物，仅保留目标木块与容器。
2. **单条单目标**：严格执行**「1 条 Episode = 1 次单目标完成 → 按 `Y` 保存推进槽位」**，抓空或失误立即按 `X` 丢弃，禁止在单条内连续抓取多个物体。
3. **配置一致**：80 条全程固定使用同一套配置，不中途更改 `vel_scale`、死区或任务提示词，确保与 `manifest.json` 中 `task_text` / `episode_scope` 一致。

### 4.3 待用户裁决项（不影响 T1–T10 执行，Stage C 开录前定即可）
1. **正式采集任务定义**：80 条正式训练集采用"抓起木块"（`episode_scope="handoff_grasp"`）还是"抓起木块放进笔筒"（`episode_scope="full_pick_place"`）？
2. **工作区遗留文件**：[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py) 的未提交改动是否需要一并纳入 `T0` 基线或回退还原？
3. **T2 导出默认值**：`export_lerobot_dataset.py` 保持默认 `longest_run`（向后兼容既有测试）、正式 80 条导出命令显式传 `--gap-policy skip_episode`，是否同意？
