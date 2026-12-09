# 任务书 20261209-03（Rev.1）：C++ 500 Hz 零 GIL 急停与示教锁安全核接通上线

> **任务书编号**：`20261209-03`（`Rev.1`，吸收全部交叉核验修订）  
> **创建日期**：`2026-12-09`  
> **当前工作区状态与前置动作**：当前分支 `feat/cpp-rt-core` `HEAD` 为 `a0daa68`，工作区存在 **32 个未提交改动（`+2901 / -196` 行）**，包含本单要改的 `rt_loop_core.*`、`bindings_rt.cpp`、`default.yaml`、`cpp_core/__init__.py`、`verify_sources.py` 及本单红线文件 `teleop_core.*`、`smolvla_hybrid_flow.py`、`tools/teleop_collect.py`。**必须在 `T0` 先把在途的 `03a`/`03b`/遥操作改动分笔固化提交，以新的干净 `BASE_SHA` 作为起点，才能进入 `T1`。**  
> **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`  
> **预估总改动**：`~680 行`（删去旧 `T2` 后由 `~940 行` 压减至 `~680 行`；`0` 新增 `utils/*.py`、`0` 新建 C++ 源/头文件，全部基于既有 `rt_loop_core` 扩展）  
> **定位**：将全仓唯一仍在 500 Hz 实时环中回退抢 Python GIL 的保命安全核——**急停（`estop.py`）+ 自动越限监控（`monitor_tick`）+ 示教锁（`teach_lock.py`）**——正式接通到已内置的 C++ 零 GIL 引擎（`native_owned_branch`），并按“无锁双缓冲 + 显式配置透传 + 复用 `_rt_core`”补齐全部生产级闭环。

---

## 给人看的白话导读

### 一句话背景

当前 `--rt-backend cpp` 正常跑轨迹时确实是 C++ 500 Hz 零 GIL，**但仓库里早已写好的零 GIL 急停/示教锁引擎（N3）至今没有任何业务代码接线（`native_owned_branch` 默认关死）**：一触发急停或示教锁，500 Hz 线程就会立刻回到 `owned_cb_` 每 `2 ms` 抢一次 Python GIL。只要当时 Python 侧正巧遇到相机拉帧、UI 刷新、GC 或推理卡顿，保命刹车与重力补偿就会受 GIL 调度影响。同时排查发现：**开启原生分支前，必须先修掉四处“不修就会在开启瞬间踩坑”的隐患**（C++ 默认减速度与 YAML 有 `20.0` vs `6.0 rad/s²` 的潜在错配、监控越限缺 C++ 同拍自触发、缺少 `hold_only` 直停路径、以及运行态 `attach_teach_lock` 被拦截）。

> **重点澄清**：在当前现网默认配置（`native_owned_branch=false`）下，急停一直走 Python `EStop.control_tick` 并正确使用 YAML 的 `6.0 rad/s² / 0.15 s`，**现网并没有用错减速度**；上面说的 `3.33×` 是“如果现在直接打开 `native_owned_branch` 就会暴露出来的潜在错配”，开启前必须通过显式透传根治。

### 一表速览

| 主题 | 编号 | 发现的问题（实测/源码证据） | 一句话怎么改 | 改完肉眼/手感看到什么变化 |
|---|---|---|---|---|
| 先清基线防误伤红线 | `T0` | 工作区现有 32 个未提交改动（含 `rt_loop_core.*` 与 `teleop_core.*` 红线文件） | 按主题分笔本地提交在途改动，锁定干净 `BASE_SHA` 并预跑 N3 单测 | `git diff` 严格隔离本单改动，任何红线检查不再误报 |
| 补齐 C++ 无锁双缓冲与缺口 | `T1` | [rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1255-L2063) 缺 `hold_only` 直停、`configure_native_estop`、监控同拍自触发、且 `running_` 拦截运行态 `configure_native_teach` | `hold_only` 结束直转 `ES_DONE`；监控同拍直调 `notify_estop()`；示教/急停配置改用**零锁原子双缓冲**并在会话起拍快照（全改 27 处 `tl_cfg_` 读点为 `tl_active_cfg_`） | 遇 Python 卡顿时刹车依然 `2 ms` 确定性执行；`TEACH_OFF` 运行态热挂示教锁不再报错，500 Hz 全环零互斥锁 |
| 显式透传配置与事件桥解耦 | `T2` | [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L175-L479) 无 `self._cfg` 且未传 `estop`；[rt_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L202-L263) 事件桥轮询仅适于非原生模式且丢弃 `EV_ESTOP_FROZEN/DONE/TEACH` | `default.yaml` 加 `native_owned_branch: false`，`main.py` 加 `--native-owned-branch`（上电前 fail-closed），`GraspDriver` 显式收 `estop_config` 并在 `attach_estop`/`attach_teach_lock` 同步 C++，原生模式下事件桥禁覆写状态且全量消费事件 | 开启前修掉 `20.0 vs 6.0` 潜在错配；非原生旧路径逐位零改动，原生模式无状态覆盖竞态 |
| `EStop`/`TeachLock` 薄代理适配 | `T3` | 已有 `self._estop._rt_core`（[grasp_driver.py#L1326](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1326)）未承载完整原生协同 | 复用 `_rt_core` 扩展 `EStop`/`TeachLock` 原生事件同步、暂停/强制结束、`abort_code 2..9` 映射与交接回写（保留 `plan_retrace`/`verify_traj` 在 Python 后台线程，不盲目改写） | `EStop.report`、`log`、热键、以及 `TeachLock.result` 接口 100% 不变，500 Hz `gil_acquires` 降为 **`0`** |
| 三件套与 GIL 压测闭环 | `T4` | 缺线上驱动+桥+`EStop`/`TeachLock` 端到端闭环与“示教中监控超限”对拍测试 | 登记三件套并扩展 [test_rt_native_owned.py](file:///mnt/rebot/rebotRS/tests/test_rt_native_owned.py) 覆盖完整接线闭环、GIL 竞争与 `exit 2` 门禁 | 任何漏透传、GIL 泄漏、状态覆盖或缺少符号都会在离线单测阶段拦截 |

### 分组细讲

1. **前置整理：干净基线先行（`T0`）**
   - **原来是什么样**：当前工作区挂着 `03a`/`03b` 和遥操作的 32 个未提交文件，`rt_loop_core.*`、`default.yaml` 和红线文件都在 diff 里。
   - **怎么解决**：执行本单前，先把在途提交分笔固化在 `feat/cpp-rt-core`（严禁推 `origin/main`），确保 `git status --short` 干净后再从新 `BASE_SHA` 开始写代码。

2. **保安全：0-GIL 急停与监控免疫 Python 卡顿（`T1 + T2 + T3`）**
   - **原来是什么样**：平时正常运动不抢 GIL，但一按急停就进 `rt_loop_core.cpp#L1551-L1562` 的 `else` 分支每 `2 ms` 抢一次 GIL；如果是 `monitor_tick` 越限，则由 `RtEventBridge`（`0.4 ms` 轮询）拉回 Python 调 `es.trigger()` 再通过 `rt.notify_estop()` 通知 C++（平时多 ~1 拍延迟，但遇到 Python GIL 卡顿就会被拖慢）；同时非原生模式下事件桥每 `0.4 ms` 推送 `es.owns_arm`/`tl.wants_arm` 给 C++。
   - **要解决什么**：把 `native_owned_branch=true` 模式彻底做成零 GIL 自闭环，同时**保持非原生模式 `native_owned_branch=false` 下原有 Python 真源与轮询逻辑逐位不动**。
   - **怎么解决**：在 C++ 侧补齐 `hold_only` 直转 `ES_DONE` + `EV_ESTOP_DONE`、只准在 `ES_IDLE` 调用的无锁双缓冲 `configure_native_estop`、以及原生模式下 `monitor_tick` 同拍直接 `notify_estop()`；在 Python 侧显式传递 `estop_config`（基准复用 `utils.estop.DEFAULTS`），事件桥仅在原生分支启用时停止反向覆写状态并完整消费 `EV_ESTOP_FROZEN/DONE`；回溯轨迹仍在后台 `_plan_worker` 算完后用 `rt.load_estop_retrace` 写入，不改动 `plan_retrace`/`verify_traj`。
   - **改完看到什么变化**：原生分支开启后，急停柔刹减速度严格对齐 `default.yaml`（`6.0 rad/s²`、`0.15 s`），即使 Python 线程正被忙等/GC 阻塞，急停刹车和监控超限自触发都在 C++ 500 Hz 环同拍无阻塞跑完，`gil_acquires == 0`。

3. **提确定性：示教锁无锁热配置与既有事件复用（`T1 + T2 + T3`）**
   - **原来是什么样**：实际业务是在 `GraspDriver.start()` 之后才调 `attach_teach_lock()`（如 `teach_flow.py:130`），而 `configure_native_teach` 在 [rt_loop_core.cpp#L2024-L2027](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L2024-L2027) 写了 `running_.load()` 拦截导致无法线上挂载；另外实读确认 C++ 已经发出了全部 4 种 `EV_TEACH_EVENT`（含 `L2423` 的 `code=1 ACTIVE`），无需在 C++ 重复造轮子，只是 `RtEventBridge` 一直没去接。
   - **怎么解决**：`configure_native_teach` 改用零锁双缓冲 `tl_cfg_buf_[2]` + `tl_cfg_idx_`（仅在 `TEACH_OFF && !tl_pend_begin_` 允许写入），并在 `tick_native_teach` 启动瞬间把激活槽拷贝到 `tl_active_cfg_`，同时把函数内全部 `27` 处 `tl_cfg_` 读点统一改读 `tl_active_cfg_`；Python 侧 `RtEventBridge` 直接把 `code=1/2/3/4` 转给 `TeachLock`。
   - **现场提醒**：软件 0-GIL 不等于硬件急停。`Stage A~C` 真机灰度时，**独立支撑与硬件 `Ctrl+Space`（`evdev`）必须在位**。

---

## 0. 前置信息、架构与语言边界裁决、严禁触碰清单与默认回退边界

### 0.1 环境与基线

| 项 | 值 |
|---|---|
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| 专用 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python` |
| CMake 构建命令 | `/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j` |
| Git 命令 | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 起始工作区说明 | `feat/cpp-rt-core` @ `a0daa68` + `32` 个在途未提交文件（由 `T0` 先分笔提交锁定干净 `BASE_SHA`） |
| 必遵规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[运动保护-20261025.md](file:///mnt/rebot/rebotRS/docs/运动保护-20261025.md) |

### 0.2 架构与语言边界裁决

1. **为什么仅接通 N3 实时急停/示教引擎、明确删除旧 `T2`（回溯规划下沉）**：
   - **满足 [ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L55-L70) §3 准入六条的部分（保留并完成接线）**：`RtLoopCore::tick()` 中的急停/示教/监控分支位于 **500 Hz 实时环内**、接口已稳定超过两周、完整保留 `utils/estop.py` / `utils/teach_lock.py` / `owned_cb_` Python 基准作 `<1e-12` 对拍、默认 `native_owned_branch: false`、`--native-owned-branch` 缺失能力上电前 `exit 2` fail-closed、先经 Stage A~C 录波灰度后再考虑切默认。
   - **不满足准入第 1 条的部分（已砍掉）**：`plan_retrace` 与 `verify_traj` 只在触发急停时在后台 `_plan_worker` 线程算**一次**（RT 线程在 `ES_HOLD` 期间继续 500 Hz 零 GIL 刚性持臂，完全不被阻塞），且无 `>= 10 ms` profile 实测依据，也不应在没有性能证据时去动 `grasp_traj_exec.py:105` / `safe_exit` / `grasp_flow` 正在公用的 `verify_traj`。
2. **严守 [AGENTS.md §8](file:///mnt/rebot/rebotRS/AGENTS.md) 500 Hz 无锁约束**：
   - `RtLoopCore` 500 Hz `tick()` 正常路径与原生急停/示教路径严禁加 `std::mutex` 锁或堆分配。`configure_native_teach` 与 `configure_native_estop` 统一采用 **双缓冲数组（`buf[2]`） + 原子发布索引（`std::atomic<int>`） + 会话起拍不可变快照（`*_active_cfg_`）**，RT 线程只在空闲态读取原子索引做零锁拷贝，活动期间只读线程独占的 `*_active_cfg_`。
3. **继续留在 Python 的安全模块与不混包边界**：
   - 保留 Python：`utils/safe_exit.py`、热键/UDP/GNOME 壳（`estop.py:700-1235`）、`utils/side_gates.py`、`utils/gripper_contact.py`。
   - 不混入本单：`SmolVlaSafetyShield` 统一护盾保留在 VLA 3D 线单独推进。
   - L0~L5 依赖方向严格满足 `layer(dst) <= layer(src)`，**`0` 新增 `utils/*.py`**、**`0` 新建 C++ 源/头文件**、**`0` 新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`**。

### 0.3 严禁触碰清单、电机红线与默认回退边界

1. **严禁触碰清单**：
   - 本单实现阶段（`T1~T4`）严禁修改：`utils/safe_exit.py`、`cpp_core/include/teleop_core.hpp`、`cpp_core/src/teleop_core.cpp`、`utils/smolvla_hybrid_flow.py`、`tools/teleop_collect.py`、`utils/lift_path.py` 及不相关的 3D 视觉模块。
   - 严禁修改重力关节（2/3/5 号）`kp > 0` 护栏、严禁断反馈伪造 `0.0`、严禁豁免 `tests/test_gripper_safety.py`、严禁在非原生模式（`native_owned_branch=false`）改变 `RtEventBridge` 原有状态同步与 `owned_cb_` 分发语义。
   - 严禁删除 `provenance/upstream-lock.json` 锁定文件；对 `ALLOWED_LOCAL_MODS` 文件（`config/default.yaml`、`drivers/robot/grasp_driver.py`、`scripts/main.py`）的改动须同步登记说明。
2. **默认回退与 fail-closed 边界**：
   - 默认 `robot.motion_smoothing.native_owned_branch: false`（未传 `--native-owned-branch` 时逐位不变）。
   - 显式传 `--native-owned-branch` 但 `--rt-backend != "cpp"`（含与 `--legacy` 冲突）或传入 `--no-estop` 或 `cpp_backend.require_cpp_native_owned()` 缺任意 N3 符号或 `estop_config` 缺必填字段：在 `main.py` 上电前立即以退出码 **`2`** fail-closed 拒绝启动。
   - 运行时若回溯拒绝或 `ES_FAILED`：维持在 `es_q_hold_` 刚性持住，绝不半空松爪或断电。

---

## 一、现状痛点与量化依据（全经本轮 live 源码实读核验）

| 编号 | 现状 / 痛点 | 源码实读依据 | 对应任务 |
|---|---|---|---|
| `G0` | **工作区现有 32 个未提交改动，含交叠文件与红线文件** | `git diff --stat` 显示 `rt_loop_core.{hpp,cpp}`、`bindings_rt.cpp`、`default.yaml`、`cpp_core/__init__.py`、`verify_sources.py` 以及 `teleop_core.*`、`smolvla_hybrid_flow.py`、`tools/teleop_collect.py` 均处于未提交状态 | `T0` |
| `G1` | **N3 零 GIL 引擎已入库却未接线，触发急停/示教每 `2 ms` 抢 GIL** | [rt_backend.py#L286](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L286) 默认 `native_owned_branch=False`；全仓仅测于 [test_rt_native_owned.py](file:///mnt/rebot/rebotRS/tests/test_rt_native_owned.py)；一旦触发急停或示教锁，C++ [rt_loop_core.cpp#L1551-L1562](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1551-L1562) 走 `else` 分支调用 `py::gil_scoped_acquire` 与 `owned_cb_`（`gil_acquires_.fetch_add` 在 `L1558`） | `T1~T3` |
| `G2` | **开启原生分支前存在 `3.33×` 急停减速度潜在错配（现网尚未错配）** | 现网关闭原生分支时 Python `EStop` 读 YAML 的 `6.0 rad/s² / 0.15 s`（[estop.py#L86-L87](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L86-L87) `DEFAULTS` 虽为 `20.0 / 0.08` 但被 YAML 覆盖），现网正常；但 C++ [rt_loop_core.hpp#L514-L520](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L514-L520) 默认 `20.0 / 0.08`，而 [grasp_driver.py#L175-L188,L420-L479](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L420-L479) 没有 `estop_config` 入参也没有透传 `estop` 字典给 C++，直接开启原生分支会用错减速度 | `T1`, `T2` |
| `G3` | **原生模式下监控越限缺同拍自触发、且事件桥轮询会冲突并丢弃原生事件** | 现网非原生模式下 Python 是状态机真源，[rt_backend.py#L202-L211](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L202-L211) 每 `0.4 ms` 轮询覆盖状态位是设计行为、正常负载下 `monitor_tick` 到 `es.trigger()` 只多 ~1 拍延迟；但切到原生模式后：1）[rt_loop_core.cpp#L1255,L1268](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1255) `monitor_tick` 未同拍调用 `notify_estop()`（若 Python 被 GIL 卡顿将延迟刹车）；2）桥的 `0.4 ms` 轮询会把 C++ 刚自触发的 `estop_active_` 覆写回 `False` 并丢弃 `EV_ESTOP_FROZEN=3` / `EV_ESTOP_DONE=4` / `EV_TEACH_EVENT=5` | `T1`, `T2` |
| `G4` | **缺 `hold_only` 直停路径、缺运行态重配 `hold_only`、运行态拒绝 `configure_native_teach`** | [rt_loop_core.cpp#L1867-L1871](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1867-L1871) `ES_FREEZE` 结束一律进 `ES_HOLD`，不支持 [estop.py#L274-L277](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L274-L277) 的 `hold_only`；[rt_loop_core.cpp#L2024-L2027](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L2024-L2027) 在 `running_.load()` 时拒绝 `configure_native_teach`，与 `start()` 后 `attach_teach_lock()`（[teach_flow.py#L130](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teach_flow.py#L130)）冲突。另已实读核实：`EV_TEACH_EVENT` 的 `code=1..4`（含 `L2423 ACTIVE`、`L2335 STIFFEN_DONE`、`L2286 FINISH`、`L2220 ABORT`）与 `events_dropped()`（[bindings_rt.cpp#L610](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L610)）均已存在，只需事件桥消费与适配 | `T1`, `T2`, `T3` |

### 1.2 原生模式数据流与仲裁示意图

```text
[非原生 default: native_owned_branch=false] (逐位不变)
  Python EStop/TeachLock 真源 ──(0.4ms 桥轮询 set_estop_active/set_teach_active)──> C++ else分支 -> owned_cb_(GIL)

[原生灰度: --native-owned-branch] (500 Hz 零 GIL / 零 mutex)
  启动时 GraspDriver(estop_config=...) ──> build_rt_loop_core(estop + native_owned_branch=True)
  attach_estop()   ──(ES_IDLE 双缓冲写 configure_native_estop)──> RtLoopCore
  attach_teach_lock() ──(TEACH_OFF 双缓冲写 configure_native_teach)──> RtLoopCore
  C++ 500 Hz tick():
     ├─ 越限 monitor_tick(L1255/1268): 原生分支同拍调 notify_estop() ──> (示教中走 L1499 estop_after_teach_，否则直入 ES_PENDING)
     ├─ ES_PENDING(L1810): 拷入 es_active_cfg_；ES_FREEZE 完成(L1867): hold_only? -> ES_DONE+EV_ESTOP_DONE : ES_HOLD
     └─ EV_ESTOP_FROZEN/DONE/TEACH_EVENT ──(SPSC无锁环)──> RtEventBridge(禁反向覆写) ──> EStop._plan_worker / TeachLock
```

---

## 二、分项实施规范（`T0..T4`，代码级详版）

### `T0`：分笔固化在途改动，锁定干净基线（`~0 行`）

1. 检查并分主题提交当前工作区 32 个未提交改动（例如：`20261208-03a`/`03b`、遥操作离合与安全修复、`tests/` 与台账），**严禁推送 `origin/main`**；
2. 提交完成后在 `/mnt/rebot/rebotRS` 核验 `git status --short` 干净（允许无业务改动残留），记录新的干净 `BASE_SHA = $(git rev-parse --short HEAD)` 作为本单唯一起点；
3. 在干净基线上先跑一次基线回归：
   ```bash
   /home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/test_rt_native_owned.py tests/test_rt_loop_core.py
   ```
   确认基线全绿后再动代码。

---

### `T1`：补齐 `rt_loop_core` C++ N3 引擎 4 处生产缺口与无锁双缓冲（`~130 行`）

**涉及文件**：
- [rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L514-L906)
- [rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1250-L2490)
- [bindings_rt.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L432-L745)

**具体修改（均已核对实读精确行号与符号）**：

1. **`RtEstopConfig::hold_only` + `configure_native_estop(cfg)`（无锁双缓冲，仅 `ES_IDLE` 可调）**
   - 在 [rt_loop_core.hpp#L514-L520](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L514-L520) `RtEstopConfig` 增加 `bool hold_only = false;`，在 [bindings_rt.cpp#L432-L446](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L432-L446) 增加解析 `ed["hold_only"]`（以及抽取共享 `parse_rt_estop_config(py::dict)` 供构造和 `configure_native_estop` 复用）。
   - 在 `RtLoopCore` 新增无锁双缓冲成员：
     - `RtLoopConfig::RtEstopConfig es_cfg_buf_[2];`
     - `std::atomic<int> es_cfg_idx_{0};`
     - `RtLoopConfig::RtEstopConfig es_active_cfg_;`
     - 构造函数把 `cfg_.estop` 写入 `es_cfg_buf_[0]` 与 `es_active_cfg_`。
   - 新增方法 `void configure_native_estop(const RtLoopConfig::RtEstopConfig& ecfg);`（并在 `bindings_rt.cpp` 暴露给 Python）：
     - 校参（`freeze_decel_rad_s2 > 0`, `freeze_max_ramp_s >= 0`, `pause_ramp_s > 0`, `resume_ramp_s > 0`, `retrace_dt > 0`，全有限）；
     - 仅允许在 `es_state_.load(std::memory_order_acquire) == ES_IDLE` 时调用（否则 `throw std::logic_error("configure_native_estop: estop not IDLE")`）；
     - 将新配置写入非活动槽 `const int next = 1 - es_cfg_idx_.load(std::memory_order_relaxed); es_cfg_buf_[next] = ecfg;` 后 `es_cfg_idx_.store(next, std::memory_order_release);`。
   - 在 [rt_loop_core.cpp#L1801-L1840](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1801-L1840) `if (st == ES_PENDING)` 顶部一次性原子读取配置快照：
     `es_active_cfg_ = es_cfg_buf_[es_cfg_idx_.load(std::memory_order_acquire)];`
     随后 `tick_native_estop`（`L1821-L1913` 及 `estop_progress()`）统一从 `es_active_cfg_` 读取参数。

2. **`ES_FREEZE` 完成分支支持 `hold_only` 直转 `ES_DONE`**（精确行号：[rt_loop_core.cpp#L1866-L1871](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1866-L1871)）
   ```cpp
   // Before (rt_loop_core.cpp L1866-1870):
     if (st == ES_FREEZE) {
       const double tau = now - es_t0_;
       if (es_T_ramp_ <= 0.0 || tau >= es_T_ramp_) {
         q = es_q_hold_;
         st = ES_HOLD;
         es_state_.store(ES_HOLD);
   // After:
     if (st == ES_FREEZE) {
       const double tau = now - es_t0_;
       if (es_T_ramp_ <= 0.0 || tau >= es_T_ramp_) {
         q = es_q_hold_;
         if (es_active_cfg_.hold_only) {
           es_q_end_ = es_q_hold_;
           st = ES_DONE;
           es_state_.store(ES_DONE);
           RtEvent ev_done{};
           ev_done.type = EV_ESTOP_DONE;
           ev_done.t = now;
           for (int i = 0; i < n; ++i) ev_done.v[i] = es_q_end_[i];
           events_.push(ev_done);
         } else {
           st = ES_HOLD;
           es_state_.store(ES_HOLD);
         }
   ```
   - **防卡死复核**：`hold_only=true` 时必须在 `ES_FREEZE` 结束瞬间发出 `EV_ESTOP_DONE`，确保 `EStop.wait_finished()` 立刻解除等待；`hold_only=false` 时与原流程逐位一致。

3. **`monitor_tick` 原生分支同拍自触发 `notify_estop()`**（精确行号：[rt_loop_core.cpp#L1255,L1268](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1255)）
   ```cpp
   // Before (L1250-1258):
     if (any_runaway) {
       mon_fired_ = true;
       mon_done_gen_ = mon_gen_;
       mon_have_done_ = true;
       mon_bad_since_ = -1.0;
       mon_fire_push(j_run, v_run * 180.0 / M_PI, qm[j_run] * 180.0 / M_PI,
                     0.0, 0, wall_s());
       mon_fired_ = false;
   // After:
     if (any_runaway) {
       mon_fired_ = true;
       mon_done_gen_ = mon_gen_;
       mon_have_done_ = true;
       mon_bad_since_ = -1.0;
       if (cfg_.native_owned_branch) notify_estop();
       mon_fire_push(j_run, v_run * 180.0 / M_PI, qm[j_run] * 180.0 / M_PI,
                     0.0, 0, wall_s());
       mon_fired_ = false;
   ```
   （`L1268` 的持续追踪超限分枝同理加入 `if (cfg_.native_owned_branch) notify_estop();`。）
   - **示教中联动复核**：若监控在 `TEACH_SOFTEN/ACTIVE` 期间触发 `notify_estop()`，[rt_loop_core.cpp#L1495-L1499](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1495-L1499) 的 `estop_latched_` 分支已自动把 `tl_pend_stiffen_ = true; estop_after_teach_ = true;` 并交接刹车。
   - **防过度保护复核**：仅在 `sd.buf >= 0` 或 `mon_active_tail_s` 尾窗内有效反馈时检测，且每 `mon_gen_` 仅触发一次，静止态或无反馈态绝不误触发。

4. **无锁双缓冲 `configure_native_teach`（允许 `TEACH_OFF` 运行态挂载并全量改读 `tl_active_cfg_`）**
   - 现状（[rt_loop_core.cpp#L2024-L2029](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L2024-L2029)）：
     ```cpp
     if (running_.load() || teach_state_.load() != TEACH_OFF) {
       throw std::logic_error("configure_native_teach: disallowed while running or active");
     }
     ```
   - 改为零锁双缓冲（`0` mutex）：
     - 在 `RtLoopCore` 声明 `RtTeachConfig tl_cfg_buf_[2];`、`std::atomic<int> tl_cfg_idx_{0};`、`RtTeachConfig tl_active_cfg_;`、`std::atomic<bool> tl_configured_{false};`；
     - `configure_native_teach(const RtTeachConfig& cfg)` 仅禁止 `teach_state_.load(std::memory_order_acquire) != TEACH_OFF || tl_pend_begin_.load(std::memory_order_acquire)`（不再因 `running_.load()` 拒绝！），校验全部原有约束（含 J2/J3/J5 重力关节 `kp > 0`），然后写入非活动槽 `const int next = 1 - tl_cfg_idx_.load(std::memory_order_relaxed); tl_cfg_buf_[next] = validated; tl_cfg_idx_.store(next, std::memory_order_release); tl_configured_.store(true, std::memory_order_release);`；
     - 在 `tick_native_teach` 的 `if (p_begin && teach_state_.load() == TEACH_OFF)`（`L2243`）起拍处，一次性快照 `tl_active_cfg_ = tl_cfg_buf_[tl_cfg_idx_.load(std::memory_order_acquire)];`；
     - 将 `tick_native_teach`、`teach_q_taught` 等读点内**全部 27 处 `tl_cfg_` 读点**逐一替换为 `tl_active_cfg_`（已核实精确行号列表：`L2187, L2188, L2189, L2208, L2210(×2), L2250, L2251, L2252, L2253, L2257, L2259(×2), L2261, L2305, L2306, L2314, L2315(×2), L2316(×2), L2320, L2357, L2363, L2370, L2373, L2382, L2383, L2394, L2396, L2397(×2), L2398, L2399, L2400(×2), L2401, L2402, L2409, L2411, L2413(×2), L2415(×2), L2418, L2434, L2439(×2), L2443(×2), L2445(×2), L2458, L2471, L2472(×2), L2473(×2), L2477, L2480, L2481, L2482, L2483`），并用编译期私有重命名 `tl_cfg_buf_` 确保零遗漏 `tl_cfg_` 引用。
   - **确认无需新增的事件**：[rt_loop_core.cpp#L2423](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L2423) 已在 `SOFTEN -> ACTIVE` 时推送 `EV_TEACH_EVENT{v[0]=1.0}`，本单直接复用即可。

---

### `T2`：显式参数透传、CLI fail-closed 门禁与 `RtEventBridge` 解耦（`~160 行`）

**涉及文件**：
- [config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L83-L88)
- [cpp_core/\_\_init\_\_.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/__init__.py)
- [scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L576-L595)
- [drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L175-L1355)
- [utils/rt_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L160-L290)

**精确实施点**：
1. **`config/default.yaml` & `cpp_core/__init__.py` & `scripts/main.py`**：
   - `default.yaml` `robot.motion_smoothing` 段新增默认关闭字段：`native_owned_branch: false`。
   - `cpp_core/__init__.py` 新增 `_NATIVE_OWNED_RT_METHODS` 与 `require_cpp_native_owned()`，严格校验 `RtLoopCore` 具备 `configure_native_estop`、`load_estop_retrace`、`set_estop_paused`、`force_finish_estop`、`release_native_estop`、`forget_native_velocity`、`native_estop_status`、`configure_native_teach`、`native_teach_begin`、`native_teach_stiffen`、`native_teach_finish`、`native_teach_abort`、`native_teach_status`、`gil_acquires`（不校验任何与 `plan_retrace_cpp` 无关符号）。
   - `main.py` 增加可选 CLI 参数 `--native-owned-branch`（默认 `None`，不传读 YAML，`--legacy` 下置 `False`）；当解析为 `True` 时，在构造 `GraspDriver` 上电前验证：
     - `resolved_rt_backend == "cpp"`（否则 `exit 2`）；
     - 急停开启（未传 `--no-estop` 且 `estop_cfg.get("enabled", True)`，否则 `exit 2`）；
     - `require_cpp_native_owned()` 通过（否则 `exit 2`）。
   - `main.py:898`（及 `hand_servo_flow.py:818` 等持急停入口）调用 `GraspDriver(..., estop_config=dict(cfg.get("estop") or {}))` 显式注入 `estop_config`（及将 `native_owned_branch` 合并进 `motion_config`）。

2. **`drivers/robot/grasp_driver.py` 显式接参 + 禁止另编常数**（解决 `G2`、`G4`）：
   - 给 `GraspDriver.__init__`（[L175-L188](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L175-L188)）新增向后兼容关键字参数 `estop_config: Optional[dict] = None`；
   - **参数唯一真源**：从 `utils.estop.DEFAULTS` 提取基准字典（不在 `grasp_driver.py` 硬编码任何 `6.0` / `20.0` / `0.15` 数值！）：
     - 若 `native_owned_branch=True` 且 `estop_config is None`（或缺少 `freeze_decel_rad_s2`/`freeze_max_ramp_s`/`pause_ramp_s`/`resume_ramp_s` 之一）：在构造 C++ 核前直接 `raise ValueError(...)` fail-closed；
     - 若 `native_owned_branch=False`，保留兼容行为，旧有 ~15 个只读/校准调用方零影响。
   - 在 `build_rt_loop_core` 的 `rt_cfg`（[L420-L481](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L420-L481)）显式传入 `native_owned_branch` 与完整 `estop` 字典（`freeze_decel_rad_s2`, `freeze_max_ramp_s`, `pause_ramp_s`, `resume_ramp_s`, `retrace_dt=0.01`, `hold_only`）。
   - 在 `attach_estop(estop)`（[L689-L714](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L689-L714)）复用既有的 `estop._rt_core = rt`（[L707,L1326](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L707)），并在 `rt is not None and rt.native_owned_branch` 时用 `estop.cfg` + `estop.recovery_mode` 调用 **`rt.configure_native_estop(...)`**（确保 `hold_only` 等每实例配置在晚挂载时也能精准生效！）。
   - 在 `attach_teach_lock(teach_lock)`（[L1203-L1230](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1203-L1230)）当 `rt is not None and rt.native_owned_branch` 且 `teach_lock is not None` 时，从 `teach_lock` 及 `self._deep_check_cfg` 组装配置调用 `rt.configure_native_teach(...)`，并写 `teach_lock._rt_core = rt`；`attach_teach_lock(None)` 时清 `tl._rt_core = None`。

3. **`utils/rt_backend.py` 严格隔离非原生/原生通道并消费全部事件**（解决 `G3`）：
   - `RtEventBridge.run()`（[L190-L264](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L190-L264)）：
     - 先读 `native_owned = bool(getattr(rt, "native_owned_branch", False))`；
     - **`if not native_owned`**：**逐行保留原有 `rt.set_estop_active(owns)`、`rt.set_estop_latched(...)`、`rt.set_teach_active(wants)` 推送**，非原生路径行为零改变；
     - **`if native_owned`**：**禁止**轮询推送覆写 `set_estop_active`/`set_estop_latched`/`set_teach_active`（仍推 `set_estop_attached(es is not None)` 与 `set_external_running(...)`），改为完整消费 5 种事件：
       - `et == 0`（`EV_MONITOR_FIRE`）：记 `drv.monitor_log` 并调 `es.on_native_monitor_trigger(reason)`；
       - `et == 1`（`EV_ES_RECORD`）：调 `es.record(...)` 采集历史点；
       - `et == 3`（`EV_ESTOP_FROZEN`）：调 `es.on_native_frozen(np.asarray(e["v"][:6]), float(e["v"][6]), float(e["v"][7]))`；
       - `et == 4`（`EV_ESTOP_DONE`）：调 `es.on_native_done(np.asarray(e["v"][:6]))`；
       - `et == 5`（`EV_TEACH_EVENT`）：当 `tl is not None` 时调 `tl.on_native_event(int(e["v"][0]), float(e["t"]), e["v"])`（处理 `1=ACTIVE, 2=STIFFEN_DONE, 3=FINISH, 4=ABORT`）；
       - 同步检查若 `es is not None and es.native_owned` 且 C++ `rt.native_estop_status()["state"] == 6`（`ES_FAILED`），及时将 `es.on_native_failed()` 推进 `FAILED` 唤醒 `wait_finished()`。

---

### `T3`：`utils/estop.py` 与 `utils/teach_lock.py` 复用 `_rt_core` 零 GIL 薄代理适配（`~150 行`）

1. **`utils/estop.py` 复用既有 `_rt_core`（[L320](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L320)）扩展**：
   - 新增 `@property def native_owned(self) -> bool`: 仅当 `self._rt_core is not None and bool(getattr(self._rt_core, "native_owned_branch", False))` 时返回 `True`；否则所有原有逻辑 100% 不动。
   - 原生模式下协同点：
     - `trigger(source)`（[L381-L420](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L381-L420)）：保持 `rt.notify_estop()`；暂停/恢复键额外调 `rt.set_estop_paused(self._paused)`；首次触发在 `native_owned` 下不直接在 `trigger()` 抢跑 `_plan_worker`，而是等 `on_native_frozen()` 收到 C++ 精确抓到的 `_q_hold`/`Tr`/`vmax` 后启动 `_plan_worker`；
     - `on_native_monitor_trigger(reason)`：仅设 `self._state = PENDING`、触发 `self._hooks` 冻夹爪、记事件/日志；
     - `on_native_frozen(q_hold, Tr, vmax)`：写入 `_q_hold`/`_T_ramp`/`report`，若 `recovery_mode == "retrace"` 立即起后台 `_plan_worker`；
     - `_plan_worker()`：保留原 Python `plan_retrace` + `verify_traj` 算法不变，规划校验结束后在 `native_owned` 下调用 `self._rt_core.load_estop_retrace(Q_send, bool(ok))`；
     - `on_native_done(q_end)` / `on_native_failed()` / `progress()` / `force_finish()` / `forget_velocity()` / `release()`：全部精确对接 `rt.*` 原生方法并保留 `self.report` 与 `_write_log()` 完整输出格式。

2. **`utils/teach_lock.py` 新增 `_rt_core = None` 与 `native_owned` 协同**：
   - `request_begin()` / `request_finish()` / `request_stiffen()` / `request_abort(reason)`：在 `native_owned` 下先维护本地等待态或前置门禁（如 `request_finish()` 查 `rt.native_teach_finish()` 的返回值 `0/1/2` 映射 `"accepted"`/`"inactive"`/`"not_locked"`）并转发到 C++，保证返回值契约完全不变；
   - `state` / `lock_status` / `temp_warn` / `limit_warn` / `last_q` / `warn_text` / `take_handover()` / `result`：在 `native_owned` 下基于事件回调 `on_native_event(code, t, v)`（`code 1`: `state=ACTIVE`; `code 3`: 记 `_q_taught` 与 `_T_taught`; `code 2`: 记 `_q_stiff`、`_handover = q_freeze`、`state=OFF`; `code 4`: 映射 `abort_code 2..9` 原因入 `_aborts`）与 `rt.native_teach_status()` 同步，**100% 兼容 `wait_teach_handover()`（[safe_exit.py#L511-L546](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L511-L546)）、`teach_flow.py` 与 `place_teach_flow.py`**。

---

### `T4`：三件套登记与完整零 GIL 闭环测试（`~240 行`）

1. **变更登记三件套**：
   - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)：`ALLOWED_LOCAL_MODS` 补齐 `config/default.yaml`、`drivers/robot/grasp_driver.py`、`scripts/main.py` 的 `20261209-03` 注释；
   - [cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md)：模块表更新 `native_owned_branch` 线上接线与 `configure_native_estop`；
   - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L72-L100) §4 后端矩阵补充 `native_owned_branch`（默认 `false`，`--native-owned-branch` 灰度开启，门禁 `test_rt_native_owned.py`）。

2. **扩展 [tests/test_rt_native_owned.py](file:///mnt/rebot/rebotRS/tests/test_rt_native_owned.py)**（不新建额外 Python 模块，纯离线 Mock）：
   - ① `configure_native_estop` 状态门禁与配置透传验证（`ES_IDLE` 允许切 `hold_only=True` 与 `freeze_decel_rad_s2=6.0`，非 `IDLE` 拒绝；`hold_only` 直转 `ES_DONE` 并发出 `EV_ESTOP_DONE` 唤醒 `EStop.wait_finished()`）；
   - ② 运行态 `running() == True` 下热调用 `configure_native_teach`、`attach_teach_lock` 完整 `SOFTEN -> ACTIVE(EV_TEACH_EVENT=1) -> LOCKED -> STIFFEN(2) -> OFF` 闭环，及运行中被拒热改参数测试；
   - ③ **GIL 忙等竞争全集成闭环**：通过真实 `GraspDriver`（`MockMotorAbi`）+ `RtEventBridge` + `EStop` + `TeachLock` 在持续占用 GIL 的后台算术循环下分别测试：
     - `monitor_tick` 越限同拍自刹车（且验证 `RtEventBridge` 不会把 `estop_active_` 覆写回 `False`）；
     - 完整 `retrace` 规划（通过 `EV_ESTOP_FROZEN` -> `_plan_worker` -> `load_estop_retrace` -> `EV_ESTOP_DONE` -> `release()`）与 `Ctrl+Space` 暂停/恢复；
     - **示教途中发生 `monitor_tick` 越限或热键急停**（经 `estop_after_teach_` 先 `STIFFEN` 交接再 `FREEZE`，全周期 `rt.gil_acquires() == 0`、`rt.events_dropped() == 0`）；
   - ④ `main.py` 参数与 `GraspDriver` 显式传参门禁测试（默认 `native_owned_branch is False` 逐位不变；缺符号 / `--rt-backend python` / `--no-estop` / `--legacy` 均上电前 `exit 2`；缺少 `estop_config` 触发 `ValueError`）。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（纯 Mock/合成，零真机依赖）

```bash
# 1. C++ 编译
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j

# 2. Python 语法 + 分层/脚本布局/上游完整性校验
cd /mnt/rebot/rebotRS && /home/knox/miniforge3/envs/rebot/bin/python -m py_compile \
  reference/reBot-DevArm-Grasp/cpp_core/__init__.py \
  reference/reBot-DevArm-Grasp/utils/rt_backend.py \
  reference/reBot-DevArm-Grasp/utils/estop.py \
  reference/reBot-DevArm-Grasp/utils/teach_lock.py \
  reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py \
  reference/reBot-DevArm-Grasp/scripts/main.py \
  tests/test_rt_native_owned.py && \
/home/knox/miniforge3/envs/rebot/bin/python -m unittest tests.test_layering tests.test_scripts_layout && \
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py

# 3. 定向 RT / N3 / 安全回归套件
cd /mnt/rebot/rebotRS && /home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  tests/test_rt_native_owned.py \
  tests/test_rt_loop_core.py \
  tests/test_rt_integration.py \
  tests/test_gripper_safety.py \
  tests/test_cpp_teleop_rt_integration.py

# 4. 急停与安全退出离线全套检查
cd /mnt/rebot/rebotRS && \
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/checks/estop_offline_check.py && \
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/checks/safe_rest_offline_check.py

# 5. 全量离线测试回归
cd /mnt/rebot/rebotRS && /home/knox/miniforge3/envs/rebot/bin/python -m pytest -q tests/
```

### 3.2 分阶段有支撑真机灰度（离线全绿后按顺序推进）

> **现场前置铁律**：全阶段必须确保独立机械支撑就位、`evdev` 硬件 `Ctrl+Space` 有效、总电源急停手边可达。

| 阶段 | 启动命令与动作 | 现场条件 | 硬验收判据 |
|---|---|---|---|
| **Stage A（悬停静态 + `hold_only`/空回溯）** | `python scripts/main.py --rt-backend cpp --native-owned-branch --log` 到 `ready` 悬停按 `Ctrl+Space` 后按 `Q` 安全回位 | 支撑就位、无抓物 | 冻结减速度为 YAML `6.0 rad/s² / ≤0.15s`；trace 核验 `gil_acquires == 0`、`events_dropped == 0`；无掉位或松爪 |
| **Stage B（示教锁联动 + 运动急停回溯）** | `--teach --rt-backend cpp --native-owned-branch --log` 跑 `T` 柔顺拖动→锁紧→`Enter`，再测拖动中按 `Ctrl+Space` 与低速运动中 `Ctrl+Space` 暂停/恢复回溯 | 有托臂准备、慢速拖动 | 柔顺切换平顺无跳变、SDO 零误报；拖动中急停先变硬再 `RETRACE`/`HOLD`；回溯路径与原轨迹一致 |
| **Stage C（完整抓取灰度观测）** | `--rt-backend cpp --native-owned-branch --log` 连续跑 ≥5 次抓取（含 1 次可恢复追踪超限触发 `monitor_tick`） | 常规桌面环境 | `monitor_tick` 同拍响应且无桥覆写竞态；全套录波审阅通过后再另行决定是否切换默认 |

### 3.3 交付复用清单要求（执行完成后必填）

| 复用资产 | 文件与行号 | 复用方式 / 改动说明 |
|---|---|---|
| C++ N3 实时急停/示教引擎 | [rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L512-L906)、[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1250-L2490) | 复用并扩展 `hold_only`、双缓冲无锁 `configure_native_estop/teach`、`monitor_tick` 同拍自触发，复用既有 `EV_TEACH_EVENT(1..4)` |
| 原有常量与驱动绑定点 | [estop.py#L77-L100](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L77-L100)、[grasp_driver.py#L175-L1355](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L175-L1355) | 复用 `utils.estop.DEFAULTS`、`estop._rt_core` 与 `rt_backend.RtEventBridge` 既有骨架扩展（`plan_retrace`/`verify_traj` 原封不动留 Python） |
