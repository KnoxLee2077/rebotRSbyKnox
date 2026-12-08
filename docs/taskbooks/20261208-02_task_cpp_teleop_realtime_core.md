# 任务书 `20261208-02`（Rev.1）：底层主从实时控制链整迁 C++ 与 3 期分步落地

> **任务书编号**：`20261208-02`（**Rev.1** — 完整吸收 [20261208-05_taskbook_02_review.md](file:///mnt/rebot/rebotRS/audit-dumps/20261208-05_taskbook_02_review.md) 全部 8 项复核意见并拆为 3 期）  
> **状态**：已定稿待执行（**一期 `T0–T5` 可直接执行**；二期/三期作为独立后续期；本轮工作区业务源码未做任何改动）  
> **前置基线**：`HEAD = 45022e0`（分支 `feat/cpp-rt-core`，已包含 `20261208-01` `T0–T10` 与 `safe_exit.py` `d56d0ed`）  
> **目标形态**：构建**与目标源无关**的 C++ 500 Hz 目标流安全追踪核心（`TargetStreamCore` = 安全门禁 + C² 在线追踪器 + 异步 Coal 自碰）挂入 `RtLoopCore`，一期接入主从遥操作（大幅降低控制延迟、消除 50 Hz 换段机制）、并提供极简 Python 接口 `NativeTeleopController`；二期迁移主臂串口 `LeaderBus`，三期迁移 `J7` 阻抗直驱并支持 `hand_servo` / `smolvla` 复用同一追踪核。

---

## 给人看的白话导读

### 一句话背景
主从控制链整迁 C++ 一次性写完约 2,500 行，把核心控制收益与串口协议、夹爪所有权交接两块硬件风险绑在一起不划算；而且 Rev.0 里 C++ 在线追踪器缺少“每拍连带刹停点一起做防撞校验”与“计入加加速度爬坡的刹停距离”。**Rev.1 把所有 8 项复核缺口一次补齐，并拆成 3 期小步快跑**：
- **一期（本单直接执行）**：先把最核心、收益最大的一块搬进 C++ 500 Hz 环——映射、滤波、捏爪护盾、安全门禁、多轴同步 C² 追踪器、每拍双位姿硬防撞、异步自碰守护和极简 Python 接口。主臂暂时还由 Python 读串口推送最新角度（偶尔晚几毫秒只让目标旧一点，完全不干扰 500 Hz 实时环），夹爪暂沿用已验稳的 `grasp_driver` 阻抗通道。
- **二期（后续独立验收）**：把主臂串口读取也迁入 C++（优先查 MIT 上游源码，真机分时交替对拍，绝不双开抢串口）。
- **三期（后续独立验收）**：把 `J7` 夹爪阻抗直驱迁入 C++（按秒计堵转，做好状态机移交），并让 `hand_servo`（追手）与 `smolvla`（VLA）直接往同一个 C++ 目标流引擎里喂目标。

### Rev.0 → Rev.1 关键修订速览（8 项复核全部闭环）

| 序号 | 复核发现的缺口 | Rev.1 精确补强 |
|---|---|---|
| **1 🔴** | 在线追踪器只检 `q_goal`，没检每拍输出的 `q_next` 和刹停点 `q_stop`；各轴独立追踪可能产生 J2/J3 耦合下扎 | 改为**多轴同步直线缩放** + **每拍 `q_next` 与 `q_stop` 双位姿在线过 FK/指尖/掌壳/相机盒 8 角点** + 新增两条硬不变式单测（指令永不违例、永不越过最后合法目标） |
| **2 🔴** | `sqrt(2ad)` 忽略 jerk 爬坡会冲过虚拟墙；硬限位处速/加硬置零等于无穷大减速度；TCP 限速直压 `qd` 产生尖峰 | 改用**计入 `jmax` 的闭式停止距离与速度包络**；软/硬限位与目标统一纳入刹停包络；TCP 超速改为**缩放本拍 `v_des` 上限**再走 `jmax/amax` 平滑过渡 |
| **3 🔴** | J1 小动作策略未明，且“J1 冻结 0 次”与旧 `apply_j1_deadzone` 对拍看似冲突 | 明确生产态开启 0.28° 连续软死区时已旁路 `apply_j1_deadzone`，J1 克服静摩擦靠 `RtLoopCore::axis_friction` 库仑前馈 + 500 Hz 连续跟踪；`<1e-12` 对拍对象定为 `TeleopSafetyBridge.update()`，零冲突；Stage A 单列 J1 小摆动专项实测 |
| **4 🟡** | C++ 默认值抄了 dataclass 旧值而非生产 `default.yaml`，且存在两份配置解析器漂移风险 | **唯一配置真源**：L5 入口调既有 `parse_teleop_config` + `JointMapCalibration.load` 后把完整扁平 dict 传给 L2→C++；C++ 结构体必填项全置 `NaN` 哨兵、只做 `validate()` 无业务默认值，新增单一真源一致性单测 |
| **5 🟡** | “端到端延迟 `< 6 ms`”混淆了传输延迟与物理刹停滞后 | 拆分为两个清晰指标：**传输延迟（主臂采样→首帧 CAN）`< 6 ms`**；**物理跟随滞后（由 `v²/(2a)+0.5·v·a/j` 决定，1.4 rad/s 时约 12°）**单独统计并与 Python 基线对比 |
| **6 🟡** | 三期 `J7` 堵转 `ticks × 0.02 s` 缺少实测依据 | 三期规格改为**按真实单调时钟秒数 `open_stall_s` 计时**，实施前先实测现有 Python `gripper_tick` 实际调用周期再对齐 |
| **7 🟡** | 二期 Pre-A 同时开 C++ 与 wheel 读同一 `/dev/ttyUSB0` 会总线冲突 | 改为**先查 MIT 上游源码（兜底 `pty` 抓包）+ 真机分时交替读静态多姿态与独立连续摆动统计对拍** |
| **8 ⚪** | 将 10–14% 的 40 ms 换段间隔归因为“Python 抖动”未经核实 | 修正为中性实测表述，并额外将 C++ 追踪核设计为**目标源无关**架构，便于未来复用给追手与 VLA |

### 一期可执行任务一表速览（`T0–T5`）

| 主题 | 编号 | 改动项 | 代码量 | 改完看到什么变化 |
|---|---|---|---|---|
| 🟡 立规矩 | `T0` | 修订 `ARCHITECTURE.md` §3c 与 `AGENTS.md` §5 | ~45 行 | 确立 L1/L2 实时控制链 C++ 主导边界与 4 条安全红线 |
| 🔴 迁门禁 | `T1` | C++ `TeleopCore`（映射/滤波/软死区/捏爪斜坡）+ 目标源无关 `SafetyGateCore`（无业务默认值，全 `NaN` 哨兵） | ~520 行 | 配置零漂移；`max_tilt=135°` + 支架盒 8 角点 + XY/Z 解耦投影微秒级完成 |
| 🔴 强追踪 | `T2` | 目标源无关 `OnlineC2Tracker`（jerk 闭式刹停 + 限位包络 + 同步缩放 + 双位姿硬门禁）+ 独立 `SelfCollisionGuard` 线程 | ~420 行 | 彻底摆脱 50 Hz 换段机制；每拍指令与刹停点 100% 合法，无 J2/J3 耦合下扎 |
| 🔴 挂主环 | `T3` | 挂入 500 Hz `RtLoopCore::tick()` + `push_leader_sample` + 同源无锁 `TeleopStateSnapshot` + `bindings_teleop.cpp` | ~320 行 | 500 Hz 主环 `gil_acquires()==0`，录盘位姿/速度/指令同钟同源 |
| 🟢 薄接口 | `T4` | L2 极简 SDK `NativeTeleopController` + `tools/teleop_collect.py --teleop-backend {python,cpp}`（默认 `python`） | ~310 行 | 几行 Python 掌控底层 C++ 实时环；默认路径逐位不变，随时一键回退 |
| 🟢 严验收 | `T5` | 单一真源校验 + `<1e-12` 对拍 + 2 条路径不变式 + 12 条 `leader_raw` 500 Hz 回放 + `MockMotorAbi` 故障注入 | ~480 行 | 不通电验证零违例、零越界、零 GIL、断连柔刹与低位脱困 |

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 仓库、工具链与基线
- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制 Python 解释器**：`/home/knox/miniforge3/envs/rebot/bin/python`
- **强制 Git 命令**：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **强制 C++ 构建工具链**（实读 [CMakeLists.txt](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt#L1-L77) 与 [cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md)）：
  - 编译器：`/home/knox/miniforge3/envs/rebot-ros/bin/g++`（C++20 / GNU 15.3.0）
  - 增量构建命令（沿用既有 Ninja 目录）：
    ```bash
    /home/knox/miniforge3/envs/rebot-ros/bin/cmake --build \
      /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j
    ```
- **基线 commit**：`HEAD = 45022e0`（分支 `feat/cpp-rt-core`）
- **复核依据**：[20261208-05_taskbook_02_review.md](file:///mnt/rebot/rebotRS/audit-dumps/20261208-05_taskbook_02_review.md)、[20261208-05_rest_tilt_check.py](file:///mnt/rebot/rebotRS/audit-dumps/20261208-05_rest_tilt_check.py)

### 0.2 三期分步演进与目标源无关架构裁决

```
                        [外部目标源 — 可热插拔，解耦于 500 Hz 控制核]
       ┌───────────────────────────┬───────────────────────────┬──────────────────────────┐
       │ 一期: Python 异步读主臂     │ 二期: C++ FashionStarUart │ 后续: hand_servo / VLA   │
       │  (push_leader_sample)     │  (150–250 Hz 零 GIL 线程)  │  (push_joint_target)     │
       └─────────────┬─────────────┴─────────────┬─────────────┴────────────┬─────────────┘
                     └───────────────────────────┼──────────────────────────┘
                                                 ▼ (无锁 seqlock 槽)
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ Thread B: C++ 500 Hz RtLoopCore::tick() (SCHED_FIFO, gil_acquires() == 0, 预算 < 0.5 ms) │
│   [1] Native E-Stop (最高优先级)                                                          │
│   [2] Native TeachLock                                                                   │
│   [3] Native TargetStream / TeleopCore (本任务书一期核心，零堆分配)                         │
│       ├─ 若源为主臂：JointMapCore + OneEuro + 软死区 + 原始扳机捏爪护盾(线性退场)           │
│       ├─ SafetyGateCore: 目标位姿门禁 + 贴墙 XY/Z 解耦投影 + 低位向上单调脱困               │
│       ├─ OnlineC2Tracker (目标源无关):                                                    │
│       │    • 多轴同步直线缩放 (对齐最慢轴，防 J2/J3 耦合下扎)                               │
│       │    • 计入 jmax 的闭式停止距离 & 硬限位统一包络 (零过冲、零无穷大减速度)              │
│       │    • TCP 限速缩放本拍 v_des 上限再走 jmax/amax 平滑过渡                            │
│       │    • 每拍双位姿在线硬校验: check(q_next) & check(q_stop) (~50 µs, 全量 FK+支架盒)  │
│       ├─ 复用 RtLoopCore 重力/惯性/J1库仑摩擦前馈 -> AbiMotorSink::send_mit (J1..J6)       │
│       ├─ (一期) 夹爪 J7 仍经 EV_GRIPPER_TICK -> grasp_driver；(三期) 切为 C++ J7 阻抗直驱  │
│       └─ 同源写 500 Hz RtMotionTrace + 无锁 TeleopStateSnapshot                           │
│   [4] 既有 RtStream (普通抓取/回 ready/handoff 轨迹)                                      │
└──────────────────────────────┬────────────────────────────────────▲──────────────────────┘
                               │ (seqlock q_probe)                  │ (atomic hit/q_checked)
                               ▼                                    │
┌───────────────────────────────────────────────────────────────────┴──────────────────────┐
│ Thread C: C++ 独立守护线程 SelfCollisionGuard (10–25 Hz + >0.5° 条件变量秒唤醒, 零 GIL)    │
│   • 独立持有私有 IkPlannerCore + Coal 碰撞模型 (严守 ik_planner_core.hpp:23 单线程约束)     │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

| 阶段 | 范围 | 独立交付收益 | 风险隔离 |
|---|---|---|---|
| **一期（本单可执行定稿）** | `T0–T5`（规范 + `SafetyGateCore` + `OnlineC2Tracker` + `SelfCollisionGuard` + `RtLoopCore` 挂接 + L2 薄 SDK + `--teleop-backend cpp` + 全套离线对拍/不变式/故障注入） | **拿到核心收益**：Python 彻底退出 500 Hz 轨迹规划与换段路径，传输延迟 `< 6 ms`，消除 50 Hz 换段机制，每拍双位姿硬防撞 | 主臂仍用已验证的 `LeaderArmReader` 在 Python 轻量线程推送；J7 仍用已验证的 `grasp_driver` |
| **二期（后续任务书 `20261208-03`）** | C++ 主臂串口 `LeaderBus` + `FashionStarUartBus`（优先查 MIT 上游源码，兜底 `pty` 抓包；真机分时交替对拍） | 主臂读数脱离 Python GIL，实现 150–250 Hz 原生串口采集 | 串口线协议硬件风险独立验收 |
| **三期（后续任务书 `20261208-04`）** | C++ `J7` 夹爪阻抗直驱（按秒计时 `open_stall_s` + 状态机所有权移交）+ 可选接入 `hand_servo_flow` / `smolvla_hybrid_flow` 复用 `OnlineC2Tracker` | 全链路 7 轴 0 Python 参与；追手与 VLA 共享同一 500 Hz 追踪安全核 | 夹爪状态机交接与持物安全独立验收 |

### 0.3 单一配置真源与硬红线
1. **单一配置真源（零双解析器）**：
   - [config/default.yaml:1169-1217](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1169-L1217) 是唯一生产参数文件（实读核验：`align_vel_rad_s: 0.65`、`floor_extra_margin_m: 0.010`、`joint_margin_deg: 2.0`、`max_tcp_vel_m_s: 1.20`、`gripper_open_max_rad: 4.75`、`max_tilt_deg: 135.0`、`leader_deadzone_deg: 0.28`、`soft_deadzone_enabled: true`）；
   - L5 入口（`tools/teleop_collect.py` 或用户脚本）统一调用既有 L3 `parse_teleop_config(cfg["teleop"])` 与 `JointMapCalibration.load(mp)`，将已解析的扁平纯 `dict` 传给 L2 `NativeTeleopController` → 传入 L1 C++ `TeleopCoreConfig`；
   - **C++ `TeleopCoreConfig` 严禁自带业务默认值**（所有必填数值成员初始化为 `std::numeric_limits<double>::quiet_NaN()`，由 `validate()` 逐项强检，缺项/非有限/越界立即抛 `std::invalid_argument` fail-closed）；L2 `utils/teleop_native.py` **不 import 任何 L3 模块**（`0` 新增 `FROZEN_EXCEPTIONS`）。
2. **默认开关与 fail-closed**：`default.yaml` `teleop.backend` 默认 `"python"`，CLI `--teleop-backend` 默认 `"python"`；不开启时旧路径逐位不变；显式请求 `cpp` 但 `.so`/符号/ABI/碰撞模型/互斥 CLI 任一不满足，一律在上电前 `exit 2` 拒绝启动，绝不静默回退。
3. **电机与安全红线**：
   - 保持 `max_tilt_deg = 135.0°`（`rest=87.4°`，严禁压至 `<=90°`）；
   - 反馈丢失（`has_value==0` 或 NaN）**严禁合成 `0.0`**；重力关节（J2/J3/J5）严禁 `kp=0` 纯阻尼保持；
   - 半空严禁断电或松开持物夹爪；`tests/test_gripper_safety.py` 零豁免；严禁重加 `tau_i`/`fs_assist_nm`/`azimuth_blend=0.5`。

---

## 一、一期（可执行定稿）分项实施规范（`T0–T5`）

### `T0`：修订治理规范（~45 行文档）
- **目标文件**：[docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L28-L117)、[AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §5
- **修改细则**：
  1. 在 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L71) §3 后增补 **§3c「实时控制链（L1/L2）C++ 主导条款（20261208-02 起）」**：明确 200–500 Hz 实时闭环控制链（`RtLoopCore`、`TargetStreamCore` / `TeleopCore`、原生急停/示教、后续 `LeaderBus` 与 `J7` 阻抗）允许以 C++ 为生产真源、不受“两周无改动”限制；Python 保留参考实现用于离线对拍与 `--teleop-backend python` 回退；仍强制执行默认关闭 fail-closed、`gil_acquires()==0`、离线对拍/不变式/故障注入与 Stage A→B→C 真机灰度。
  2. 在 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L28) L2 登记成员追加 `teleop_native.py`，§4 开关矩阵追加 `teleop.backend` / `--teleop-backend`（默认 `python`）。
  3. 在 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §5 第 1 条同步引用 §3c，明确 L3/L4 视觉、录制、导出、VLA、UI 仍一律写 Python。

---

### `T1`：C++ `TeleopCore` 与目标源无关 `SafetyGateCore`（~520 行 C++）
- **新增文件**：
  - `reference/reBot-DevArm-Grasp/cpp_core/include/teleop_core.hpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/teleop_core.cpp`
- **设计拆分（面向复用）**：
  1. **`SafetyGateCore`（目标源无关，后续追手/VLA 直接复用）**：
     - 结构体 `SafetyGateConfig`（全部物理阈值初始化为 `NaN`，`validate()` 强检）：`joint_lo/hi`、`joint_margin_deg`、`table_z_m`、`floor_extra_margin_m`、`camera_min_z_m`、`max_tilt_deg`、`fingertip_beyond_tcp_m`、`finger_half_thickness_m`、`palm_half_z_m`（`0.034`）、`palm_back_x_m`（`0.083`）、`T_hand_eye`、`T_he_comp`、`cam_box_size_m`、`cam_box_offset_m`、`wall_slide_mode`。
     - `uint32_t checkViolations(const Vec6d& q, IkPlannerCore& planner, bool self_col_hit, double* out_min_clearance_z = nullptr) const`：
       - 严格对齐 [teleop_bridge.py:716-759](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L716-L759) 与 [base_frame_grasp.py:1054-1091](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1054-L1091)：关节软限位 + Pinocchio FK + `max(fingertip_drop, palm_drop)` + `tool_x` 倾角 + 光心 `camera_floor` + `camera_box_tcp` 8 角点 + 异步自碰标志；
       - 返回 `out_min_clearance_z = min(tcp_z - z_floor, cam_z - cam_floor, cam_box_min_z - cam_box_floor)` 供低位向上单调脱困判断（若当前构型已略低于底板，仅放行使 `min_clearance_z` 严格增加 `> 0.5 mm` 且无硬错误 `FK_ERROR / SELF_COLLISION / JOINT_LIMIT` 的脱困步）。
     - `Vec6d projectSafeStep(const Vec6d& q_base, const Vec6d& q_step, IkPlannerCore& planner, bool self_col_hit) const`：
       - 5 轮二分缩放 + 逐轴顺序 `(0, 5, 4, 3, 2, 1)` + 严格实现 `20261208-01 T8` XY/Z 解耦守卫（`dp_want.z() <= 0 && dp_j.z() > 0.002` 拒收；`xy_want > 1e-4 && (dp_j.x()*dp_want.x() + dp_j.y()*dp_want.y()) < -1e-6` 拒收）。
  2. **`TeleopMapperFilter`（主臂映射 + 去噪 + 捏爪护盾）**：
     - 结构体 `TeleopCoreConfig`（包含 `SafetyGateConfig`、7 轴 `JointMapEntry` 及全部滤波/捏爪/限速/加速度/加加速度参数；**全部必填数值初始化为 `NaN`，无业务默认值**，`validate()` 强检）；
     - 严格复刻 [teleop_bridge.py:233-384, 974-1068](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L974-L1068)：连续解卷绕、精度缩放（`C` 键）、One-Euro 滤波、软死区、原始扳机角速度触发（`pinch_trigger_deg_s`）+ 线性斜坡退场（`pinch_release_ramp_s`）、夹爪映射（`gripper_open_ratio` + `gripper_open_max_rad`）。
     - **J1 小动作策略明确声明（消除对拍与验收冲突）**：
       - 在生产配置（`leader_deadzone_deg > 0 && soft_deadzone_enabled == true`）下，C++ 与 `20261208-01 T5` 一致**不应用 `apply_j1_deadzone`（1.2° 硬死区）**；J1 微颤由 0.28° 连续软死区 + One-Euro 滤除，J1 静摩擦由既有的 `RtLoopCore::axis_friction` 库仑前馈克服（严禁加回 `tau_i` / `fs_assist_nm`）；
       - 暴露纯函数 `TeleopCore::stepBridgePure(...)` 专门与 Python `TeleopSafetyBridge.update()` 做逐帧 `< 1e-12` 对拍（二者都不含 `apply_j1_deadzone`，口径 100% 一致，零冲突）。

---

### `T2`：目标源无关 500 Hz C² 同步追踪器 `OnlineC2Tracker` + 异步自碰守护 `SelfCollisionGuard`（~420 行 C++）
- **文件位置**：`cpp_core/include/teleop_core.hpp` + `cpp_core/src/teleop_core.cpp`
- **完整补齐复核 #1、#2 的 5 条核心数学与安全规范（零堆分配，单拍 `< 0.15 ms`）**：
  1. **计入 Jerk 限幅的保守停止距离与安全速度包络（修补 #2 漏洞 1）**：
     - 设单轴允许最大减速度 `a_b = 0.85 * amax[j]`、最大加加速度 `j_m = jmax[j]`、加加速度爬坡时间 `t_j = a_b / j_m`；
     - **由当前状态 `(v, a)` 计算向运动方向（`s = sign(v)`，或 `v==0` 时 `sign(a)`）的保守停止距离 `stopDistanceWithJerk(v_dir, a_dir, a_b, j_m)`**：
       - 阶段 1（加速度从当前 `a_dir` 按 `-j_m` 线性爬坡至 `-a_b`）：
         `t_1 = std::max(0.0, (a_dir + a_b) / j_m)`
         `v_1 = v_dir + a_dir * t_1 - 0.5 * j_m * t_1 * t_1`
         `d_1 = v_dir * t_1 + 0.5 * a_dir * t_1 * t_1 - (1.0 / 6.0) * j_m * t_1 * t_1 * t_1`
         （若 `t_1` 中途 `v` 已归零，取精确零速时刻 `t_z` 计算 `d_1` 并令 `v_1 = 0`）；
       - 阶段 2–3（从 `(v_1, -a_b)` 减速并花 `t_j` 收回加速度到 `0`）：
         若 `v_1 >= a_b * t_j`：`d_23 = (v_1 * v_1) / (2.0 * a_b) + 0.5 * v_1 * t_j`；
         否则：`d_23 = v_1 * std::sqrt(v_1 / j_m)`；
       - 返回 `d_stop = std::max(0.0, d_1) + d_23`（用于推算预测刹停点 `q_stop[j] = q[j] + s * d_stop`）。
     - **反解给定剩余距离 `d_rem >= 0` 的含 jerk 安全速度上限 `safeSpeedEnvelope(d_rem, a_b, j_m)`**：
       $$v_{\text{env}}(d_{\text{rem}}) = \frac{-a_b t_j + \sqrt{(a_b t_j)^2 + 8 a_b d_{\text{rem}}}}{2}$$
       若当前 `a_dir > 0`（正朝边界加速），先扣除加速爬坡预留距离 `d_pre = std::max(0.0, v_dir * (a_dir / j_m) + 0.5 * a_dir * (a_dir / j_m)^2)` 再代入 `d_rem_eff = std::max(0.0, d_rem - d_pre)`。
  2. **软/硬限位与目标统一纳入刹停包络（修补 #2 漏洞 2，严禁撞限位瞬时速/加置零）**：
     - 设轴有效安全限位 `[lo_eff, hi_eff] = [lo + margin, hi - margin]`；
     - 分别计算距上/下限位允许速度界：
       - `v_hi_lim = std::min(vmax_eff[j], safeSpeedEnvelope(std::max(0.0, hi_eff[j] - q_[j]), a_b, j_m))`
       - `v_lo_lim = -std::min(vmax_eff[j], safeSpeedEnvelope(std::max(0.0, q_[j] - lo_eff[j]), a_b, j_m))`
     - 目标追赶速度 `v_goal` 同样受 `safeSpeedEnvelope(|dq|, a_b, j_m)` 封顶，并裁剪到 `[v_lo_lim, v_hi_lim]`；由此轴在接近软/硬限位前即按 `a_b / j_m` 平滑减速至零，**绝不出现无穷大减速度**！
  3. **多轴同步直线缩放（修补 #1 漏洞 1，防止 J2/J3 异步下扎）**：
     - 对所有 `|dq[j]| > 1e-5` 的活动轴，计算单轴预期到达时间下界 `T_j = std::max(|dq[j]| / std::max(|v_cand[j]|, 1e-4), dt)`；
     - 取主导同步时长 `T_sync = max_j(T_j)`（上限 `0.50 s` 防极小轴被过度拉长），将各活动轴期望速度沿直线方向同步重标定为 `v_des[j] = clamp(dq[j] / T_sync, v_lo_lim[j], v_hi_lim[j])`（同时保留前馈同向分量并受 `v_env(|dq|)` 封顶），使关节空间路径贴近 `q_ -> q_goal` 直线插补（复用 `planPhaseSyncPtp` 的同步思想）。
  4. **TCP 线速软缩放作用于 `v_des` 上限（修补 #2 漏洞 3，零减速尖峰）**：
     - 调 `planner.eeSpeed(q_, v_des)` 得预测期望末端线速 `v_tcp_des`；
     - 若 `max_tcp_vel_m_s > 0 && v_tcp_des > max_tcp_vel_m_s`，按 `sc = max_tcp_vel_m_s / v_tcp_des` 统一缩放 `v_des *= sc`，**再**进入每轴 `jmax / amax` 双限幅积分器更新 `(q_next, qd_next, qdd_next)`——数学保证每拍 `|qdd_next| <= amax`、`|(qdd_next - qdd_)/dt| <= jmax`，绝无减速尖峰！
  5. **每拍双位姿在线硬校验（修补 #1 漏洞 2，恢复整段预校验级安全保障）**：
     - 算出候选 `(q_next, qd_next, qdd_next)` 后，立即用步骤 1 公式算出从候选态全力柔刹的预测停止点 `q_stop`；
     - 用主环自持 `planner_` 对 **`q_next`** 与 **`q_stop`** 两次调用 `SafetyGateCore::checkViolations(...)`（2 次 6-DOF Pinocchio FK + 指尖/掌壳 + `camera_box_tcp` 8 角点实耗 `~40–60 µs`）；
     - **兜底保护**：若任一位姿违例（且不满足低位单调向上脱困条件），拒绝该候选步，立即切换为“本拍制动回退步”：目标速度置 `0`、按最大合法减速度 `-sign(qd_) * a_b`（受 `jmax` 约束）沿已验证安全方向柔刹至停并更新 `last_violations_`；保证硬不变式：**指令轨迹 `q_cmd` 与刹停点 `q_stop` 永不违反门禁、永不越过最后合法虚拟墙**！
  6. **`SelfCollisionGuard`（独立低频 C++ 守护线程，10–25 Hz + 位移 `> 0.5°` 秒唤醒）**：
     - 独立实例化一份私有 `IkPlannerCore col_planner_` 并调用 `col_planner_.initCollisionModel(package_dirs, gripper_q, camera_bracket)`；
     - 500 Hz 环通过 seqlock `q_probe` 发布最新待检位姿，一旦 `hit_ == true` 且 `max(|q_probe - q_checked|) > 0.5°`，立即 `cv_.notify_one()` 唤醒重算；异常 fail-closed 置 `hit_ = true`。

---

### `T3`：挂载 `RtLoopCore` 500 Hz 主环、同源无锁快照与 pybind11 绑定（~320 行 C++）
- **目标文件**：
  - `cpp_core/include/rt_loop_core.hpp` + `cpp_core/src/rt_loop_core.cpp`
  - `cpp_core/src/bindings_teleop.cpp`（新建）、`cpp_core/src/bindings.cpp`（仅加 `register_teleop(m);`）、`cpp_core/src/bindings_common.hpp`、`cpp_core/CMakeLists.txt`、`cpp_core/README.md`
- **关键改动细则**：
  1. **`RtLoopCore::tick()` 优先级调度（零 GIL）**：
     ```cpp
     // 1. Native E-Stop (最高优先级：notify_estop() 同拍置 teleop_estop_hold_)
     // 2. Native TeachLock
     // 3. Native TargetStream / TeleopCore (teleop_enabled_.load() && teleop_core_ != nullptr)
     //    -> 读 seqlock TargetSampleSlot (一期由 Python 异步线程 push_leader_sample 写入；二期切 C++ 串口线程)
     //    -> 超时 > disconnect_timeout_s 或 !ok -> FAULT_HOLD 柔刹原地保持
     //    -> TeleopCore::tick500Hz(now, cfg_.dt, q_meas, meas_ok, planner_, self_col_hit)
     //    -> 复用 RtLoopCore 既有 compute_gravity / axis_friction / inertia_extra -> send_mit(J1..J6)
     //    -> (一期) 夹爪 J7 仍经既有 grip_slot_ (最新目标写进 TeleopStateSnapshot，Python 桥同步传给 grasp_driver)
     //    -> 写入 500 Hz RtMotionTrace + 无锁发布 TeleopStateSnapshot
     //    -> 执行既有 monitor_tick(now, ..., q_meas, meas_ok)
     // 4. 既有 RtStream (普通抓取/回 ready/handoff/SmolVLA 轨迹)
     ```
  2. **双目标注入入口（为追手/VLA 预留统一接口）**：
     - `push_leader_sample(const std::array<double, 7>& raw_deg, double t_mono, bool ok, int err_code)`（一期遥操作）；
     - `push_joint_target(const Vec6d& q_goal, const Vec6d& qd_goal, double t_mono, bool ok)`（预留给后续 `hand_servo` / `smolvla` 复用同一 `SafetyGateCore + OnlineC2Tracker`）。
  3. **同源无锁快照 `TeleopStateSnapshot`（seqlock）**：
     - 包含 `tick`、`t_mono`、`state`、`violations`、`recording_allowed`、`precision_mode`、`auto_align_active`、`align_err_deg`、`q_meas[6]`、`meas_ok`、`q_cmd[6]`、`qd_cmd[6]`、`qdd_cmd[6]`、`tcp_mat4[16]`、`T_cam2base[16]`、`grip_target`、`leader_raw_deg[7]`、`leader_t_mono`、`transport_latency_ms`（`t_mono - leader_t_mono`，用于直接观测传输延迟！）、`rt_cb_ms`。
  4. **原子控制命令与安全移交**：
     - `teleop_configure(TeleopCoreConfig, urdf_path, package_dirs)`、`teleop_arm()`、`teleop_start_align()`、`teleop_cancel_align()`、`teleop_freeze()`、`teleop_set_precision(bool)`、`teleop_disarm()`、`teleop_clear_estop()`、`teleop_snapshot() -> dict`、`teleop_step_once_for_test(...)`；
     - `teleop_disarm()` 必须等 `OnlineC2Tracker` 柔刹至 `|qd| < 1e-3` 并将 `RtSharedState[CH_Q_TARGET]` 同步为最终 `q_cmd` 后再归还控制权给 `RtStream`，保证后续 `_joint_space_return_to_ready` / `safe_exit` 首拍零阶跃。

---

### `T4`：L2 极简 Python 控制面 SDK 与 `tools/teleop_collect.py` 接入（~310 行 Python）
- **目标文件**：
  - 修改 [cpp_core/__init__.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/__init__.py)（新增 `teleop_available()`、`resolve_teleop_backend(cfg, cli)`）
  - 新增 `reference/reBot-DevArm-Grasp/utils/teleop_native.py`（L2，同步登记 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L28) 与 [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py#L21)）
  - 修改 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1217)（`teleop:` 追加 `backend: "python"`，同步登记 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)）
  - 修改 [tools/teleop_collect.py](file:///mnt/rebot/rebotRS/tools/teleop_collect.py)（新增 `--teleop-backend {python,cpp}`，默认 `"python"`）
- **核心设计要点**：
  1. **严格单一真源 + 零越层依赖**：
     - L5 `tools/teleop_collect.py` 调既有 L3 `parse_teleop_config(cfg["teleop"])` 与 `JointMapCalibration.load(mp)`，将完整已解析的纯 `dict`（含全部 YAML 生产值与 7 轴映射表、手眼矩阵、`camera_box_tcp`、`fingertip_beyond_tcp_m` 等）传给 L2 `NativeTeleopController`；
     - `utils/teleop_native.py`（L2）**绝不 import L3**，只把纯 `dict` 传给 C++ `TeleopCoreConfig` 触发 `validate()`（缺键/非法值立即 fail-closed）。
  2. **极简 Python SDK（一期即提供稳定对外控制面）**：
     ```python
     class NativeTeleopController:
         def __init__(self, rt_core: Any, native_cfg_dict: dict, *, grasp_driver: Any = None, leader_reader: Any = None): ...
         def start(self) -> None: ...          # 启动一期 Python 轻量主臂读线程 (push_leader_sample) + 夹爪目标同步；二期无缝切 C++ 串口线程
         def arm(self) -> None: ...
         def start_align(self) -> bool: ...
         def cancel_align(self) -> None: ...
         def freeze(self) -> None: ...
         def set_precision(self, enabled: bool) -> bool: ...
         def disarm(self, *, wait_stopped_s: float = 0.5) -> None: ...
         def snapshot(self) -> dict[str, Any]: ...
         def push_joint_target(self, q_goal: np.ndarray, qd_goal: np.ndarray, t_mono: float) -> None: ...
         def close(self) -> None: ...
     ```
  3. **`tools/teleop_collect.py --teleop-backend cpp` 运行方式**：
     - 主臂读数由 `NativeTeleopController` 后台轻量线程尽可能快地（~100–200 Hz，无 20 ms 睡眠死等）读 `LeaderArmReader.read()` 并无锁调用 `rt.push_leader_sample(...)`，同时把 `snapshot()["grip_target"]` 异步推给 `grasp_driver.set_gripper_teleop_angle_async(...)`；
     - 主线程仅负责键盘事件（`Space/C/Y/X/F/H/R/Q`）与 1 Hz HUD；
     - 30 Hz 腕部相机回调沿用 `20261208-01 T1` 相位网格，直接从 `ctrl.snapshot()` + `rt.lookup_q_meas(t_exp)` 落盘同源 `q_meas / q_cmd / qd_cmd / tcp_mat4 / T_cam2base / grip / leader_raw`。

---

### `T5`：一期离线对拍、路径不变式、12 条实机回放与故障注入测试（~480 行 Python）
- **新增测试文件**：
  - `tests/test_cpp_teleop_core_parity.py`
  - `tests/test_cpp_teleop_rt_integration.py`
- **必过离线测试矩阵**：
  1. **单一配置真源测试（修补 #4）**：加载生产 [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1169-L1217)，断言 Python `TeleopSafetyBridge` 与 L5→L2→C++ `TeleopCoreConfig` 的每一个参数逐字段相等；同时测试缺失任一必填字段或传入 `NaN`/越界值时 C++ `validate()` 立即抛 `ValueError`/`std::invalid_argument`。
  2. **纯桥接层 `< 1e-12` 逐帧对拍（修补 #3 口径一致）**：C++ `TeleopCore::stepBridgePure` vs Python `TeleopSafetyBridge.update`（覆盖 `±180°` 解卷绕、J2/J3 非对称中点、One-Euro、0.28° 软死区、原始扳机 `15°/s` + `0.10 s` 线性退场、`fingertip/palm/camera_box_tcp` 8 角点、`max_tilt_deg=135.0°` 与真实 RS URDF `_project_safe_step` XY/Z 解耦）。
  3. **两条路径安全硬不变式测试（修补 #1）**：
     - **不变式 A（指令轨迹永不违例）**：在 2,000 组随机极端起止态 + 真实 RS URDF 贴桌 J2+J3 耦合斜拉用例中，追踪器每拍输出的 `q_cmd[t]` 与其预测刹停点 `q_stop[t]` 均满足 `checkViolations == 0`（低位单调向上脱困段允许 `min_clearance_z` 严格递增）；
     - **不变式 B（永不越过最后一个合法目标/限位）**：急停、高速反向、冲向虚拟墙、冲向关节硬限位时，全 6 轴严格满足 `|qdd| <= 1.00 * amax`、`|(qdd[t]-qdd[t-1])/dt| <= 1.02 * jmax`、零越界过冲、TCP 超速缩放无减速尖峰。
  4. **12 条真实 `leader_raw` 500 Hz 全程离线回放**：
     - 喂入 C++ `RtLoopCore` + `MockMotorAbi`（无外置样本目录时自动退回固定种子合成极端轨迹）；
     - 断言：加速度 `<= 1.00 * amax`、J1 冻结 `0` 次、扳机前后腕部单帧跳变 `0` 次、**`gil_acquires() == 0`**、单拍 `p99 < 0.5 ms`、`tcp_mat4/T_cam2base` 全有限、`85°–115°` 高空零误卡。
  5. **`MockMotorAbi` 全故障注入**：
     - `push_leader_sample` 断流 `> disconnect_timeout_s` → `FAULT_HOLD` 柔刹至 `qd=0`；
     - 电机反馈丢失 `has_value=0` → 绝不合成 `0.0`，维持最后有效 `q_cmd` 并柔刹；
     - 急停触发 → 同拍冻结 `TeleopCore`，交由 Native E-Stop 接管；
     - 自碰命中后拉开 `> 0.5°` → `< 5 ms` 异步唤醒解锁；
     - 非法参数 / 缺符号 / `--no-estop` / `--sim-only` 冲突 → 上电前 fail-closed。

---

## 二、后续期规划概要（独立任务书，一期验收后再启动）

### 二期（后续任务书 `20261208-03`）：C++ 主臂串口总线 `LeaderBus` + `FashionStarUartBus`
- **线协议获取顺序**：① 先核查 MIT 许可上游 `motorbridge-smart-servo 0.0.4` 源码仓库（省去盲猜协议）；② 若上游未公开协议实现，再用只读 `scripts/checks/fashionstar_wire_probe.py --pty-sniff` 在离线虚拟 `pty` 抓取全部请求帧生成 golden fixture；
- **安全红线**：`FashionStarUartBus`（POSIX `termios B1000000 8N1`）跑在独立 C++ 150–250 Hz 轮询线程，严禁包含 `set_origin_point` 或任何 EEPROM 写指令，复刻 `±1.0°` 零点单帧复读保护；
- **真机 Pre-A 对拍方法（修补 #7，绝不双开抢串口）**：同一 `/dev/ttyUSB0` **分时交替读取** 5 组静止姿态（含过零点与扳机行程），断言 7 轴最大误差 `<= 0.1°`；再分别单独录制 30 s 连续摆动对比采样率、丢包率与过零稳定性。

### 三期（后续任务书 `20261208-04`）：`J7` 夹爪 500 Hz 阻抗直驱 + `hand_servo` / `smolvla` 目标流复用
- **前置实测与按秒计时（修补 #6）**：实施前先在现行 Python 路径实测 `RtEventBridge` 触发 `grasp_driver.gripper_tick` 的真实频率与堵转耗时；C++ `TeleopGripperImpedance` 一律改为**按单调时钟秒数 `open_stall_s` 计时**，彻底脱离 tick 频率假设；
- **所有权移交与保夹门禁**：`AbiMotorSink` 扩展可选第 7 路 `grip_handle_`；C++ 接管期间关闭 `EV_GRIPPER_TICK` 防止双写 CAN，`disarm` 时把目标与持物状态原子交还 `grasp_driver`；急停时持物夹爪锁存目标绝不半空松爪；
- **复用扩展**：将 `hand_servo_flow` 与 `smolvla_hybrid_flow` 的轨迹输出陆续改为调用 `push_joint_target(...)`，共享一期已验证的 500 Hz `SafetyGateCore + OnlineC2Tracker`。

---

## 三、一期验收门禁与分阶段真机灰度

### 3.1 一期离线自动化门禁（纯离线，全部须退出码 `0`）

```bash
PY=/home/knox/miniforge3/envs/rebot/bin/python
CMAKE=/home/knox/miniforge3/envs/rebot-ros/bin/cmake
ROOT=/mnt/rebot/rebotRS
GRASP=$ROOT/reference/reBot-DevArm-Grasp

# 1. C++20 增量编译（沿用既有 Ninja build 目录）
$CMAKE --build $GRASP/cpp_core/build -j

# 2. Python 语法编译校验
$PY -m py_compile \
  $GRASP/cpp_core/__init__.py \
  $GRASP/utils/teleop_native.py \
  $ROOT/tools/teleop_collect.py \
  $ROOT/tests/test_cpp_teleop_core_parity.py \
  $ROOT/tests/test_cpp_teleop_rt_integration.py

# 3. 架构分层 + 脚本布局双门禁（0 新增 FROZEN_EXCEPTIONS）
cd $ROOT && $PY -m unittest tests.test_layering tests.test_scripts_layout

# 4. 上游源码完整性校验（10/10 OK, rc=0）
$PY $ROOT/scripts/verify_sources.py

# 5. 一期核心对拍 + 轨迹不变式 + 500 Hz 故障注入 + 零 GIL + 既有安全回归
$PY -m pytest -q \
  $ROOT/tests/test_cpp_teleop_core_parity.py \
  $ROOT/tests/test_cpp_teleop_rt_integration.py \
  $ROOT/tests/test_rt_loop_core.py \
  $ROOT/tests/test_rt_native_owned.py \
  $ROOT/tests/test_teleop_vla_pipeline.py \
  $ROOT/tests/test_teleop_cruise_brake_acc.py \
  $ROOT/tests/test_gripper_safety.py

# 6. T10 质量门禁自检 + 导出器自检
$PY $GRASP/scripts/checks/teleop_dataset_gate_offline_check.py --selftest
$PY $GRASP/scripts/analysis/export_lerobot_dataset.py --selftest

# 7. 全量回归测试
$PY -m pytest -q $ROOT/tests/
```

### 3.2 一期分阶段有支撑真机灰度（`Stage A → B → C`）

> [!CAUTION]
> 真机开始前确认独立机械支撑与硬件急停开关在位；采集样本默认直写 `/mnt/rebot/datasets/grasp_episodes/`（严禁传 `--workspace-dir /home/knox/...` 占系统盘）；**绝不擅自将默认 `--teleop-backend` 切为 `cpp`**，须在 Stage C 录波验收通过后由用户审阅拍板。

| 阶段 | 启动命令与现场条件 | 验收判据（全过方可进下一阶段） |
|---|---|---|
| **Stage A（低速高空 + J1 专项摸底）** | `PY=/home/knox/miniforge3/envs/rebot/bin/python`<br>`$PY /mnt/rebot/rebotRS/tools/teleop_collect.py --live --teleop-backend cpp --handoff-mode ready --vel-scale 0.45`<br>条件：TCP 远离桌面 `>= 15 cm`；完成自动对齐、悬停 3 s、**J1 单独小幅慢摆（`±1°~±5°`）**、各轴摆动与空捏/松扳机各录 2 条 | ① `RtLoopCore` `gil_acquires == 0`、`overruns == 0`；② **J1 小幅慢摆顺畅无粘滞跳变且冻结 `0` 次**；③ `T10` 门禁 8/8 通过（`fps ∈ [29.5, 30.5]`、`P99.9 acc <= 1.00 * amax`、腕部跳变 `0`、`tcp_mat4/T_cam2base` 全有限）；④ `Q` 退场交接零阶跃 |
| **Stage B（放开限速与边界/故障实测）** | 同上命令改 `--vel-scale 0.95`<br>条件：高空 `60°` 快摆急停、反向、主动碰关节软限位、中途按 `Space` 冻结、高空触发硬件/热键急停、模拟拔主臂 USB | 急停与反向 `acc <= 1.00 * amax`、撞软限位提前平滑减速零顿挫；拔 USB `<= 100 ms` 柔刹原地保持不漂移；急停时持轻物夹爪绝不松爪 |
| **Stage C（近桌实抓 5 条准入 + 双口径延迟对比）** | 同 Stage B 命令，按 SOP 实抓 5 条并与 `--teleop-backend python` 基线录波对比 | ① `85°–115°` 高空零误卡，近桌大倾角触 `camera_box_floor` 平滑托住且回拉秒脱困；② 5/5 条过 `T10` 全 8 项；③ 分开验收两项指标（修补 #5）：**传输延迟 `t_can - t_leader` P95 `< 6 ms`**，并记录满速下的**物理刹停跟随滞后**确认手感优于或持平 Python 基线；④ 由用户审阅录波决定是否切默认并启动二期 |

### 3.3 交付复用清单要求（执行完成时必填）
交付说明必须附带完整复用清单表（`复用文件 | 复用函数/类/常量 | 行号 | 本单改动说明`），至少涵盖：`RtLoopCore`、`AbiMotorSink`、`MockMotorAbi`、`IkPlannerCore`（`fk` / `eeSpeed` / `initCollisionModel` / `checkCollisionQ`）、`RtMotionTrace`、`SeqSlot`、`parse_teleop_config`、`JointMapCalibration`、`TeleopSafetyBridge`（参考基准）、`fingertip_floor_drop_m`/`palm_housing_floor_drop_m`、`compose_cam_to_base_transform` 与 `teleop_dataset_gate_offline_check.py`。
