# SWE 任务书：`cpp_core` 规划选型与 500 Hz 实时安全环双核 C++ 化实施方案（经本地代码交叉核对修正定稿版）

- **任务书编号**：`20261124-01`（**Rev.1：已全量合入本地代码交叉核验修正与本机实测 Profiling 数据**）
- **前置基线**：当前分支 `codex/rebot-dm`（含未提交 Phase 4 `20261123-05` 与全局相机 `20261123-06` 等 16 个有效文件；**T0** 先干净归档提交后切出 `feat/cpp-rt-core`）
- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`；C++ 内核目录：`reference/reBot-DevArm-Grasp/cpp_core/`；离线单测目录：`tests/`）
- **强制解释器、编译链与 Git**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（Pinocchio `4.1.0`、`libmotor_abi.so` `0.5.6`，严禁用系统裸 `python3`）
  - C++ 工具链：`/home/knox/miniforge3/envs/rebot-ros/bin/g++`（`GCC 15.3.0`，与 `rebot` 同为 `libstdc++.so.6.0.36` ABI 兼容）、`/home/knox/miniforge3/envs/rebot-ros/bin/cmake`（`4.4.4`）、`/home/knox/miniforge3/envs/rebot-ros/bin/ninja`
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`

> [!IMPORTANT]
> **必须遵守的安全底线、上游隔离纪律与严禁触碰边界**
> 1. **上游锁定文件零触碰红线**：`reference/reBotArm_control_py/` 全目录（含 [rebotarm.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/actuator/rebotarm.py)、[rebotarm_endpose_controller.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/controllers/rebotarm_endpose_controller.py)、[inverse_kinematics.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/kinematics/inverse_kinematics.py)、[clik_tracker.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/trajectory/clik_tracker.py)）锁定在 [upstream-lock.json](file:///mnt/rebot/rebotRS/provenance/upstream-lock.json) 且不在 `ALLOWED_LOCAL_MODS`，**严禁改动一字节**；所有 C++ 加速、属性拦截与轨迹接管一律通过新增 `cpp_core/`、自写 `utils/` 及已登记文件并行接入，[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 必须全程退出码 `0`。
> 2. **严禁裸内存视图直通业务层（防 6 轴撕裂读 + 防整块重赋值脱钩）**：严禁将 C++ 物理内存的裸 `numpy.ndarray` 视图直接暴露给 `_q_target / _qd_target / _mit_kp / _mit_kd / _pv_vlim`；必须落地 **C++ `SeqLockedVec6` 读写序号双缓冲原子槽 + Python 动态子类 `@property` 数据描述符与 `SyncedVec6Proxy` 整体提交代理**，100% 接住锁定上游的 4 处整块重赋值与自写 1 处重赋值，并消除无 GIL 下“前 3 轴新、后 3 轴旧”半写撕裂读风险（遵守 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §4）。
> 3. **急停状态机单一真源（Single Owner）与硬件生命周期铁律**：启用 `rt_backend: "cpp"` 时，**C++ `RtEstopEngine` 是急停状态机（`IDLE → PENDING → FREEZE → HOLD → RETRACE → DONE/FAILED`）及回溯环的唯一真源**（严禁把 FREEZE 放 C++、RETRACE 留 Python）；断反馈严禁回退 `0.0` 位姿或合成 `0.0` 重力；断电渐松必须走 C++ 原生 `set_tau_fade(factor)` 并同步改造 [safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L877-L957)（急停触发当拍原子恢复 `tau_fade = 1.0`）；`RebotArm.disconnect()` 释放 `MotorController* / MotorHandle*` 前必须先 `join` 退出 C++ 500 Hz 线程（遵守 [motor_abi.h](file:///mnt/rebot/rebotRS/archive/motorbridge-e2607dc-20261019/motor_abi/include/motor_abi.h#L55-L57) exclusive-free 契约）。
> 4. **默认 `"python"` 保守开关与两阶段闸门纪律**：[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 中 `planner_backend` 与 `rt_backend` 出厂默认均保持 `"python"`（零损一键回退）；严格按 **T0（归档切分支 + 钉死 `pybind11`）→ Phase 1（T1~T3：模块 A 规划核，零硬件触碰）→ Phase 2（T4~T7：模块 B 实时安全核 + `MockMotorAbi` 0-GIL 真路径压测）** 顺序推进，Phase 1 未过门禁严禁开工 Phase 2。
> 5. **严禁触碰既有控制参数与证伪禁区**：严禁改动 [rebotarm_rs.yaml](file:///mnt/rebot/rebotRS/config/rebotarm_rs.yaml) `MIT.kp / kd`、严禁恢复已证伪 `tau_i / fs_assist_nm`、严禁开启 `side_observe_azimuth_blend: 0`。

---

## 一、实测病根、交叉核对修正与双核架构设计

### 1.1 实测病根与量化依据（全量剔除无出处估算，绑定本机实测数据）

| 编号 | 实测病根与交叉核对修正 | 本机可复现量化证据（实测日期 `2026-11-24`） | 对应任务 |
|---|---|---|---|
| **E1** | **模块 A 选型热点拆解**（纠偏：全仓非 test Python 实为 `58,556` 行；无“58 候选 / 825 ms 包装”硬编码出处，已用 `cProfile` 实测拆清） | 对 `n = 61` 个真实 `20261123-*` 会话回放 `--side` [select_attitude_grasp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1482)：无探针墙钟 **`mean = 608.8 ms`、`P50 = 590.9 ms`、`P95 = 865.9 ms`、`max = 985.3 ms`**（Ready + Reobserve 两次合计最高 `~1.7~1.9 s`）；每会话 `38~70` 候选（中位 `64`，`21/61 = 34.4%` 触发 `heading_fallback`）。`cProfile`（61 会话 `50.40 s` / `4,763 万` 次调用）：① [solve_ik](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/kinematics/inverse_kinematics.py#L163) `68,875` 次（均 `13.0` 步，`770.3 μs/次`）占 **`46.00 s = 91.3%`**，其中 [_damped_step_with_active_limits](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/kinematics/inverse_kinematics.py#L110) 独占 **`35.36 s = 70.2%`**（`558,447` 次 Python 关节循环 + `644,285` 次 `np.linalg.solve` 派发）；② **双倍重复采样占 `57.6%`**：[validate_candidate](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1242) 调 [plan_safe_duration](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L569)（`1,330` 次，`12.47 s = 24.7%`）后丢弃序列，[check_side_candidate](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_gates.py#L453) 紧接着调 [geodesic_q_samples](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_gates.py#L86)（`1,725` 次，`16.58 s = 32.9%`）重算同段！另 [check_points](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L248) `54,999` 次占 `1.35 s`，[track_trajectory](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/trajectory/clik_tracker.py#L62)（151 点）单次 `27.44 ms` | **T1 + T2 + T3** |
| **E2** | **500 Hz 实时环 GIL 抢占与冗余动力学计算** | 实测两份真机录波 [20261123-204206_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261123-204206_exit.npz)（`122,120` 拍）与 [20261123-141039_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261123-141039_exit.npz)（`176,165` 拍）：在 `2.000 ms` 周期预算内 **`cb_ms P50 = 1.107~1.113 ms`（占预算 `55.6%`）、`P95 = 1.351~1.368 ms`、`P99 = 1.648~1.691 ms`、`max = 227.17~246.48 ms`**；`dt > 2.5 ms` 达 **`1,655~2,176` 拍（`1.24%~1.36%`）**、`dt > 6.0 ms` 达 **`197~308` 拍（最大 `99.23 ms`）**。而每拍 `RNEA + 2×Gravity` 纯算法仅 `7.8 μs`，`>1.0 ms` 全耗在 Python/ctypes/GIL 切换；且当前 `_compute_inertia_extra` 与 `_send_arm_frame` 重复算 `2` 次 `g(q)` | **T5 + T6** |
| **E3** | **突破 2 两大硬伤：整块重赋值脱钩 + 6 轴撕裂读** | 全仓 `grep` 定位 **5 处整块重赋值**：① [rebotarm.py#L334-L336](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/actuator/rebotarm.py#L334-L336) `mode_mit()` 重绑 `_mit_kp/_mit_kd`（`GraspDriver.start()` 必调）；② [rebotarm.py#L354](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/actuator/rebotarm.py#L354) `mode_pos_vel()` 重绑 `_pv_vlim`；③ [rebotarm_endpose_controller.py#L256](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/controllers/rebotarm_endpose_controller.py#L256) `move_to_ik()` 重绑 `_q_target`；④ [rebotarm_endpose_controller.py#L212-L227](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/controllers/rebotarm_endpose_controller.py#L212-L227) 重绑 `_vlim_override`；⑤ [teach_flow.py#L148](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teach_flow.py#L148) 重绑 `controller._q_target`。裸视图被顶掉后 C++ 静默读旧内存；且脱离 GIL 后 `arr[:] = q` 存在“前 3 轴新/后 3 轴旧”撕裂读 | **T4** |
| **E4** | **突破 1 两处过头点：`safe_exit` 渐松失效 + 真机分支漏测** | 本机 `motor_abi_version()` 实测为 `0.5.6`，与 [motor_abi.h](file:///mnt/rebot/rebotRS/archive/motorbridge-e2607dc-20261019/motor_abi/include/motor_abi.h) `MotorState` 逐字对齐；但 ① [safe_exit.py#L915-L937](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L915-L937) 临时替换 `group.send_mit` 缩放 `tau`，C++ 直调 `motor_handle_send_mit` 会绕过它导致 `kp/kd→0` 时重力 `tau` 仍满额上顶；② 假电机无 `._ptr`，若只测回调分支，0-GIL `AbiMotorSink` 与 [motor_abi.h#L55-L57](file:///mnt/rebot/rebotRS/archive/motorbridge-e2607dc-20261019/motor_abi/include/motor_abi.h#L55-L57) 先停环再 `free` 的并发边界完全未覆盖 | **T5 + T6 + T7** |
| **E5** | **工具链可用性、`pybind11` 独立钉死与 `Boost.Python` 边界** | `rebot-ros` 含 `g++ 15.3.0 / cmake 4.4.4 / ninja`（与 `rebot` 同为 `libstdc++.so.6.0.36`）；`rebot` 含 `libpinocchio_default.so.4.1.0` 与 `libpinocchio_parsers.so.4.1.0`，但未独立安装 `pybind11`（仅 `torch` 内置 `3.1.0`）；且 Python `pinocchio` 对象基于 `Boost.Python`，不可直接传给 `pybind11` C++ 签名，必须由 C++ 从 URDF 独立建 `pinocchio::Model` | **T0 + T2** |

### 1.2 双核安全边界与时序架构图

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Python 业务层（main.py / grasp_flow.py / safe_exit.py / teach_flow.py / Estop 热键）     │
│  [上电前] 保持 RebotArmEndPose / JointGroup 上游真源零字节改动                            │
└───────────┬──────────────────────────────────────────┬─────────────────────────────────┘
            │ Phase 1 (planner_backend="cpp")          │ Phase 2 (rt_backend="cpp")
            ▼                                          ▼
┌──────────────────────────────┐     ┌───────────────────────────────────────────────────┐
│ 模块 A: IkPlannerCore (C++)  │     │ 动态子类 @property + SyncedVec6Proxy (utils/rt_*) │
│ • 自读 URDF 建原生 Model/Data│     │ • 截获全部 5 处整块重赋值 + 原地切片写入             │
│   (避开 Boost.Python 混绑)   │     │ • 本地 tmp 凑齐 6 轴后原子 submit -> SeqLockedVec6│
│ • 栈上 6×6 LDLT 活动限位 IK  │     │ • arm._running=False 立即触发 rt_core.request_stop│
│ • 单次调用返回 20点+加密+时长│     └─────────────────────────┬─────────────────────────┘
│ • 批量 FK 桌面间隙 + CLIK    │                               │ 原子序号双缓冲 (<15 ns, 0 撕裂)
└──────────────────────────────┘                               ▼
                                     ┌───────────────────────────────────────────────────┐
                                     │ 模块 B: RtLoopCore (0-GIL, TIMER_ABSTIME 500 Hz)  │
                                     │ • RtSetpointStream (C1 Hermite + 分段线性 qdd_cmd) │
                                     │ • 1×RNEA + 1×Gravity (断反馈保持最后有效 _q_target)│
                                     │ • 原生 tau_fade_ 原子缩放 (急停触发当拍 snap->1.0) │
                                     │ • 单一真源 RtEstopEngine + 当拍 _monitor_tick 柔刹│
                                     │ • 独立低频线程 SDO 0x7019 深检 + 36 列 RtMotionTrace│
                                     └──────────┬───────────────────────────┬────────────┘
                                                │ _ptr 存在 (0-GIL)         │ 无 _ptr (旧假桩)
                                                ▼                           ▼
                                     ┌───────────────────────┐   ┌───────────────────────┐
                                     │ AbiMotorSink          │   │ PyCallbackMotorSink   │
                                     │ • 实机: libmotor_abi  │   │ • 兼容 11 个既有假桩   │
                                     │ • 测试: MockMotorAbi  │   └───────────────────────┘
                                     └───────────────────────┘
```

---

## 二、分项实施规范（`T0..T7`，严格按序两阶段推进）

### `T0`（前置基建，`~35 行`）：隔离 `.ts` 大权重固化存量 16 项改动、切 `feat/cpp-rt-core` 并钉死 `pybind11`
- **操作目录与文件**：[.gitignore](file:///mnt/rebot/rebotRS/.gitignore#L41-L60)、Git 仓库分支、`/home/knox/miniforge3/envs/rebot`
- **精确规范**：
  1. 在 [.gitignore](file:///mnt/rebot/rebotRS/.gitignore#L41-L60) 末尾追加**精准路径规则**（**严禁全局写 `*.ts`**，否则会误屏蔽 `tools/motorbridge-studio/` 的 TypeScript 源码）：
     ```gitignore
     # model weights & C++ extension build artifacts (2026-11-24)
     /mobileclip2_b.ts
     /reference/reBot-DevArm-Grasp/*.ts
     /reference/reBot-DevArm-Grasp/cpp_core/build/
     /reference/reBot-DevArm-Grasp/cpp_core/*.so
     ```
  2. **显式路径暂存并提交存量 16 项有效业务改动**到当前分支 `codex/rebot-dm`（严禁裸跑 `git add .`！必须隔离 `mobileclip2_b.ts`、`docs/*.pdf`、`docs/figures/`、`docs/普通抓取vs侧抓全链路对比-20261122.md` 及 `paper_3d_viewer` 三件套）：
     - 已修改 9 个：`docs/taskbooks/README.md`、`reference/reBot-DevArm-Grasp/config/default.yaml`、`reference/reBot-DevArm-Grasp/scripts/main.py`、`reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py`、`reference/reBot-DevArm-Grasp/utils/attitude_candidates.py`、`reference/reBot-DevArm-Grasp/utils/grasp_flow.py`、`reference/reBot-DevArm-Grasp/utils/visual_servo.py`、`scripts/verify_sources.py`、`tests/test_side_flag.py`；
     - 未跟踪 7 个：`docs/taskbooks/20261123-05_swe_task_phase4_j1_aim_direct.md`、`docs/taskbooks/20261123-06_swe_task_global_cam_bridge_lookat.md`、`reference/reBot-DevArm-Grasp/scripts/calibrate_global_bridge.py`、`reference/reBot-DevArm-Grasp/scripts/calibrate_global_intrinsics.py`、`reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py`、`tests/test_global_cam_bridge.py`、`tests/test_phase4_j1_aim_direct.py`；
     - 提交前运行 `verify_sources.py` 确认退出码 `0`，随后切出开发分支 `git checkout -b feat/cpp-rt-core`。
  3. **独立钉死 `pybind11`**：在 `rebot` 环境独立安装并钉死版本（优先 `conda/pip` 安装独立 `pybind11==2.13.6` 或 `==3.0.1` 并写入环境记录；若离线受限，则将 `pybind11` 头文件锁定 vendored 至 `cpp_core/third_party/pybind11` 并在 `CMakeLists.txt` 强制断言 `PYBIND11_VERSION` 一致性，同时导出 `_rebot_cpp_core.__build_info__` 记录编译器、Pybind11、Pinocchio 与 `motor_abi` 版本）。

---

### Phase 1：模块 A（规划选型层 C++ 化，零硬件触碰）

### `T1`（Phase 1 · 基准先行，`~140 行`）：新增可复现 Profiling 与对拍脚本 `profile_cpp_candidates.py`
- **新增文件**：`reference/reBot-DevArm-Grasp/scripts/profile_cpp_candidates.py`（新本地脚本，不触碰锁定列表）
- **精确实现规范**：
  - 复用 [attitude_feasibility_offline_check.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/attitude_feasibility_offline_check.py#L47-L63) 的 `_make_block_detection` 与 [base_frame_grasp.py#L1014](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1014) `make_controller_ik_check`；
  - 扫描 `Log/stop/20261123-*`（无本地日志时自动退回合成可达网格），支持 `--planner-backend {python,cpp,both}`：
    1. 打印并可选导出 JSON：候选数量分布、无探针墙钟 `mean / P50 / P95 / max (ms)`、`cProfile` 各环节占比（`solve_ik`、`plan_safe_duration`、`geodesic_q_samples`、`check_points`）、单次 `solve_ik (μs)`、151 点 `track_trajectory (ms)`；
    2. `both` 模式下逐会话校对 Python vs C++：**同一解分支**下 `max|q_py - q_cpp|`、`FK` 末端位置/旋转残差、选型胜出 `variant_key` 一致率及加速比。

### `T2`（Phase 1 · 模块 A 内核，`~520 行`）：搭建 `cpp_core` CMake 工程与 `IkPlannerCore`
- **新增文件**：
  - `reference/reBot-DevArm-Grasp/cpp_core/CMakeLists.txt`
  - `reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/ik_planner_core.cpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/__init__.py`
- **精确实现规范**：
  1. **CMake 构建配置**：显式指定 `CMAKE_CXX_COMPILER=/home/knox/miniforge3/envs/rebot-ros/bin/g++`，`-O3 -DNDEBUG -std=c++20 -fPIC`；链接 `rebot` Python 3.12 头文件与库、`/home/knox/miniforge3/envs/rebot/include`（Pinocchio 4.1.0 + Eigen3）、`pinocchio_default`、`pinocchio_parsers`，设置 `BUILD_RPATH / INSTALL_RPATH = /home/knox/miniforge3/envs/rebot/lib`，确保跨工作目录可直接 `import`。
  2. **`IkPlannerCore`（规避 `Boost.Python` 混绑）**：
     ```cpp
     class IkPlannerCore {
     public:
       IkPlannerCore(const std::string& urdf_path,
                     const std::string& ee_frame_name,
                     int n_ctrl,
                     Eigen::VectorXd lo_margin,
                     Eigen::VectorXd hi_margin,
                     const std::vector<std::string>& body_frame_names,
                     Eigen::MatrixXd finger_local,
                     Eigen::MatrixXd housing_local,
                     std::optional<Eigen::Matrix4d> T_hand_eye);
       // 精确对齐 inverse_kinematics.py:110-260（活动集约束 + 自适应阻尼 + 8次折半线搜索）
       IkCheckResult solve_ik_checked(const Eigen::Matrix4d& T_target,
                                      const Eigen::VectorXd& q_seed,
                                      int max_iter, double tol,
                                      double step_size, double damping,
                                      bool position_only, double margin_rad);
       // 一次 C++ 调用同时产出：合法性、时长 info、20点 qs、<=2deg 加密 dense 序列
       GeodesicLegResult plan_geodesic_leg(const Eigen::VectorXd& q_seed,
                                           const Eigen::Matrix4d& T0,
                                           const Eigen::Matrix4d& T1,
                                           int n_samples, double nominal_s,
                                           const Eigen::VectorXd& vel_limits,
                                           double margin_rad,
                                           double densify_step_rad);
       // 批量 framesForwardKinematics + 桌面间隙检查（常量/平面 table_z 直接在 C++ 扫完）
       ClearanceBatchResult check_points_batch(const Eigen::MatrixXd& q_dense,
                                               double table_z_const,
                                               std::optional<Eigen::Vector4d> table_plane_abcd);
       // 对齐 arm_planner.py:185-246（多 seed + extra seeds + wrap_j6 + 2deg 去重 + sv_min）
       std::vector<IkAllSol> solve_ik_all(...);
       // 对齐 clik_tracker.py:62-127 与 smooth_motion.py:73-187
       std::vector<Eigen::VectorXd> track_trajectory_se3(...);
       Eigen::MatrixXd smooth_path_cpp(const Eigen::MatrixXd& Q, double sigma_samples);
       Eigen::MatrixXd warp_ease_out_cpp(const Eigen::MatrixXd& Q, double alpha);
       Eigen::MatrixXd blend_start_cpp(const Eigen::MatrixXd& Q, const Eigen::VectorXd& q_cmd,
                                       double dt, double blend_s, double max_deg, double trans_vel);
     };
     ```
     - **求解精度与栈分配**：所有 `6×6` 阻尼线性方程组在固定大小栈矩阵 `Eigen::Matrix<double, 6, 6>` 上用 `ldlt()` 求解，禁止热路径堆分配；限位判定、`lam = damping * std::max(1.0, prev_err * 10.0)`、8 步折半线搜索及 `CLIK` `null_gain` 逻辑与 [inverse_kinematics.py#L110-L260](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/kinematics/inverse_kinematics.py#L110-L260)、[clik_tracker.py#L62-L127](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/trajectory/clik_tracker.py#L62-L127) 一致。
  3. **加载器 `cpp_core/__init__.py`**：提供 `is_available() -> bool`、`resolve_backend(cfg_val, cli_val, kind) -> Literal["python", "cpp"]`（显式选 `"cpp"` 但 `.so` 缺失时在上电前抛明确 `RuntimeError`，缺省/未设回退 `"python"`）。

### `T3`（Phase 1 · 零改上游接入规划层，`~135 行`）：并行挂载 `planner_backend` 并消除 `validate/side_gates` 双倍采样
- **修改文件**（全部为自写或 `ALLOWED_LOCAL_MODS` 文件，零改动 `reBotArm_control_py`）：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L51-L65)（`robot.motion_smoothing` 下增 `planner_backend: "python"`，默认 `"python"`）
  - [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L580-L625) & `#L980-L1085`（新增 `--planner-backend {python,cpp}` CLI 参数与上电前配置校验）
  - [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1014-L1040)（`make_controller_ik_check`）
  - [smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L569-L656)（`plan_safe_duration`）
  - [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1220-L1248)（`validate_candidate`、`CandidateResult`）
  - [side_gates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_gates.py#L86-L129) & `#L451-L476`（`geodesic_q_samples`、`densify_joint_samples`、`check_side_candidate`）
  - [arm_planner.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/arm_planner.py#L185-L266)（`ArmPlanner.ik` / `ik_all` / `check_points`）
  - [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L248-L285)（按实例覆写 `controller.move_to_traj`）
- **精确实现规范**：
  1. **消除 `57.6%` 双倍重复采样（Python 与 C++ 共用收益）**：在 `CandidateResult` 增加私有字段 `_cached_leg_qs: dict[str, list[np.ndarray]]`；[validate_candidate](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L1234-L1248) 跑 `path_pre`（非 side 笛卡尔分支）与 `path_grasp` 采样时将算出的 20 点序列缓存进 `res._cached_leg_qs`，随后 [check_side_candidate](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_gates.py#L451-L458) 对已缓存段直接复用 `qs` 跳过第二次 `geodesic_q_samples`！
  2. **透明派发至 `IkPlannerCore`**：`make_controller_ik_check` 在 `planner_backend == "cpp"` 且 `controller` 持真实 Pinocchio 模型时挂载缓存好的 `check._cpp_planner` 与 `check._margin_rad`；`plan_safe_duration`、`geodesic_q_samples`、`densify_joint_samples`、`_check_leg_clearance` 检测到 `_cpp_planner`（且 `table_z_fn` 可表示为常量或平面）时一次调用 C++ 完成；Python 测试桩无 `_cpp_planner` 时 100% 走原 Python 路径。
  3. **零改上游接管 `move_to_traj`**：`planner_backend == "cpp"` 时，`GraspDriver.__init__` 在 `controller` 实例上绑定 `move_to_traj` 包装器调用 `IkPlannerCore.track_trajectory_se3`，沿用 [rebotarm_endpose_controller.py#L313-L324](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/controllers/rebotarm_endpose_controller.py#L313-L324) 的 `_stop_send / _traj / _moving / _send_thread` 语义，**零字节修改 `rebotarm_endpose_controller.py`**。
  4. **Phase 1 闸门**：未通过 `T7` 规划对拍单测与 `P50 < 35 ms` 门禁前，严禁进入 Phase 2。

---

### Phase 2：模块 B（500 Hz 无 GIL 实时控制与安全环 C++ 化）

### `T4`（Phase 2 · 突破 2 硬伤根治，`~210 行`）：C++ `SeqLockedVec6` 原子槽 + 动态子类 `SyncedVec6Proxy`
- **新增/修改文件**：
  - 新增 `reference/reBot-DevArm-Grasp/cpp_core/include/seqlock_vec.hpp`
  - 新增 `reference/reBot-DevArm-Grasp/utils/rt_state_proxy.py`
  - 修改 [teach_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teach_flow.py#L148)（把 `controller._q_target = handover.copy()` 规范为原地切片赋值 `controller._q_target[: controller._n] = np.asarray(handover, dtype=np.float64)[: controller._n]`）
- **精确实现规范**：
  1. **C++ `SeqLockedVec6`（零撕裂读 + 零阻塞读 + 非有限值拒收）**：
     ```cpp
     struct alignas(64) SeqLockedVec6 {
       std::mutex write_mtx;
       std::atomic<uint64_t> seq{0};          // 偶数=稳态；奇数=正在提交
       std::atomic<uint64_t> ext_epoch{0};    // 外部写入代次（供 Stream 识别人工/交接抢占）
       double buf[6]{0, 0, 0, 0, 0, 0};

       // Python/外部提交：校验 finite 后持写锁原子翻 seq(odd -> memcpy -> even)
       void write(const double* src, int n, bool bump_ext_epoch);
       // RT 内部（SetpointStream/Estop/Teach）原子写入，不递增 ext_epoch
       void write_rt(const double* src, int n);
       // 500 Hz 控制线程无锁读：循环直到首尾 seq 一致且为偶数
       bool read_atomic(double out[6], uint64_t* epoch_out = nullptr) const noexcept;
     };
     ```
     - 若传入维度 `!= 6` 或存在任何 `NaN/Inf`，`write()` 在翻写 `seq` 前直接抛 `std::invalid_argument`（映射 Python `ValueError`），**绝不破坏上一拍有效构型**（AGENTS.md §4）。
  2. **Python 动态子类 `@property` + `SyncedVec6Proxy`（接住上游 4 处整块重赋值与全部切片写）**：
     - 在 `utils/rt_state_proxy.py` 实现 `install_rt_state_proxies(arm, arm_group, controller, rt_core)`，按类缓存动态子类 `_RtProxiedRebotArm(type(arm))`、`_RtProxiedJointGroup(type(arm_group))`、`_RtProxiedController(type(controller))`，将实例 `__class__` 切换为动态子类（保持 `isinstance(obj, RebotArmEndPose)` 为 `True`，**零字节修改 `reBotArm_control_py`**）；
     - 安装数据描述符（`@property` getter + setter + deleter 禁止删属性）：
       - `arm_group._mit_kp`、`arm_group._mit_kd`、`arm_group._pv_vlim`（拦截 [rebotarm.py#L334-L336](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/actuator/rebotarm.py#L334-L336)、`#L354`）；
       - `controller._q_target`、`controller._qd_target`、`controller._vlim_override`（拦截 [rebotarm_endpose_controller.py#L256](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/controllers/rebotarm_endpose_controller.py#L256)、`#L212/L227` 与外部重绑；`_vlim_override = None` 同步置空 C++ `has_vlim_override` 标志）；
       - `arm._running`（拦截 [rebotarm.py#L792](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/actuator/rebotarm.py#L792)、`#L817`：`stop_control_loop()` 置 `self._running = False` 时同步调 `rt_core.request_stop()`，保证 `_ctrl_thread.join(5.0)` 正常退出）；
     - `SyncedVec6Proxy` 持有一个只读槽标识，内部**不暴露任何可撕裂裸内存指针**：`__array__` / `__getitem__` 返回从 `SeqLockedVec6::read_atomic` 获取的一致性 6 维拷贝；`__setitem__` / `fill()` / `__iadd__` / `__imul__` 先在线程局部 `tmp = read_copy()` 上完成修改，再一次性调用 `submit_fn(tmp)` 整向量原子提交给 C++！

### `T5`（Phase 2 · 模块 B 内核与突破 1 硬伤根治，`~780 行`）：`RtLoopCore` 500 Hz 无 GIL 实时核 + 单一真源 `RtEstopEngine` + `MockMotorAbi`
- **新增文件**：
  - `reference/reBot-DevArm-Grasp/cpp_core/include/motor_abi.h`（原样复用 [archive/motorbridge-e2607dc-20261019/motor_abi/include/motor_abi.h](file:///mnt/rebot/rebotRS/archive/motorbridge-e2607dc-20261019/motor_abi/include/motor_abi.h)）
  - `reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp` & `src/rt_loop_core.cpp`
  - `reference/reBot-DevArm-Grasp/cpp_core/include/mock_motor_abi.hpp` & `src/mock_motor_abi.cpp`
- **精确实现规范（逐条闭环 11 项安全机制与交叉核验修正）**：
  1. **`AbiFnTable` / `IMotorSink` 与进程内 `MockMotorAbi`（实测 0-GIL 真机分支）**：
     - `AbiFnTable` 通过 `dlopen(RTLD_NOLOAD)` / `dlsym` 解析 `libmotor_abi.so` 符号表（启动断言 `motor_abi_version() == "0.5.6"`），`AbiMotorSink` 持 `MotorController*`、6 个臂 `MotorHandle*` 与 1 个夹爪 `MotorHandle*`；
     - 新增 `MockMotorAbi` C++ 内存仿真器（导出完整 `AbiFnTable` 函数指针表及真实句柄指针，含二阶关节响应、故障码注入、丢反馈 `has_value=0` 注入与无锁发送帧环 `SentFrame`），使离线测试无需 `vcan` 也能 **100% 跑通实机 0-GIL `AbiMotorSink` 代码路径**；
     - `PyCallbackMotorSink` 仅用于兼容未带 `._ptr` 的旧 Python 测试假对象（按拍 `py::gil_scoped_acquire`）。
  2. **500 Hz 绝对定时与线程退出安全性（`motor_abi.h:55-57`）**：
     - 通过 `arm._control_loop_impl = rt_core.run_loop` 直接运行于 `RebotArm._ctrl_thread` 内；进入主循环全程持有 `py::gil_scoped_release`，使用 `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, ...)`（可选 `SCHED_FIFO`）+ `> 3*dt` 超时重同步 + `gap_lt_2p5ms / gap_2p5_6ms / gap_gt_6ms / cb_ms` 统计；
     - `RebotArm.disconnect()`（[rebotarm.py#L741](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/actuator/rebotarm.py#L741)）先调 `stop_control_loop()` 置 `arm._running = False` 并 `join(5.0)` 彻底退出 C++ 线程后，才调 `disable_all()` 与 `ctrl.close()`，绝不触发 use-after-free。
  3. **控制律、复用 `g(q)` 与断反馈零 `0.0` 红线**：
     - `RtSetpointStream`：C1 Hermite `eval` + 分段线性 `eval_acc` + 通过 `SeqLockedVec6::ext_epoch` 识别外部接管自清流 + `std::condition_variable` `wait_gen_end`；
     - 每拍只算 **`1` 次 `computeGeneralizedGravity` + `1` 次 `rnea`（复用同构型 `g(q)` 算 `tau_iner = rnea - g(q)`）**，将 Pinocchio 调用从 3 次减至 2 次；
     - 反馈丢失（`has_value == 0` 或非有限值）：仅回退使用 `SeqLockedVec6` 里的最后有效 `_q_target`，**严禁合成 `0.0` 位姿或 `0.0` 重力**；
     - 开关全关（`!fric_on && !iner_on`）：严格复现 `RebotArmEndPose._loop_cb`（纯重力 `MIT` 或 `POS_VEL` 含 `_vlim_override`）；
     - J1 非对称库伦摩擦 `fc * tanh(qd / v_s)` + `prog >= 0.5` 减速半程过冲单向锁存（预留 J2~J6 槽位）。
  4. **原生 `set_tau_fade(double factor)`（根治 `safe_exit` 渐松失效）**：
     - 原子变量 `std::atomic<double> tau_fade_{1.0}`（强制校验 `[0.0, 1.0]`，非有限/越界抛 `ValueError`），每拍 MIT 下发前对 `tau_ff[0..5]` 乘以 `tau_fade_`；
     - **急停防御联动**：只要 `RtEstopEngine` 离开 `IDLE`（任意触发源），C++ 在同一拍内**原子复位 `tau_fade_.store(1.0)`**，杜绝半松状态触发急停后力矩被永久打折。
  5. **单一真源 `RtEstopEngine` 与当拍 `_monitor_tick` 柔刹**：
     - C++ `RtEstopEngine` 独占全部急停状态（`IDLE / PENDING / FREEZE / HOLD / RETRACE / DONE / FAILED`）、64 样本速率环、200,000 点回溯路径 `(P, T, M)`（含 `q_rest` 静止重置与超限减半）、四次多项式柔刹 `(q, qd, qdd)` feeds `tau_iner` 制动前馈、以及 `RETRACE` `pause_ramp_s / resume_ramp_s` 插值；
     - C++ `_monitor_tick` 在每拍末尾严格按 [grasp_driver.py#L347-L421](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L347-L421) 判据检查越界跑飞（`> limit_overshoot_deg` 且 `> viol0 + 2°` 且 `> vc + 2°`）与持续超差（`> track_err_deg` 持续 `track_hold_s`）；一旦触发，**当拍立即将 `RtEstopEngine` 置入 `PENDING → FREEZE`、冻结夹爪位置目标并复位 `tau_fade_ = 1.0`**，同时发无锁事件唤醒 Python 后台事件桥线程执行 `_hooks`、写 `monitor_log` 并异步运行 `plan_retrace + verify_traj` 后调用 `rt_core.estop_load_retrace_plan(Q)`。
  6. **示教（异步 SDO 深检）、夹爪 FSM 与 36 列 `RtMotionTrace`**：
     - 示教深检（`SDO 0x7019`）仅在独立低频辅线程中轮询，严禁阻塞 500 Hz 环；`cmd["status"] == "OFF"` 当拍禁发 MIT 帧；`es.latched` 自动 `forget_velocity()` + `_estop_hold_teach`；
     - 内置 `RtGripperFsm`（`IDLE / POSITION / CLOSING / HOLDING`，`2π` 编码器跳变保护、`slew rate`、越界被动 `kd=0.3` 锁定、`contact.mode=="off"` 堵转判定；`contact.mode in ("shadow", "on")` 回退 Python estimator）；
     - 预分配 `36` 列 `float32 + float64 t` `RtMotionTrace` 环形缓存（断反馈填 `NaN` 绝不写 `0.0`，支持 `mark()` 与 `.npz` 导出）。

### `T6`（Phase 2 · 驱动/急停/安全退出集成，`~165 行`）：接入 `GraspDriver`、`EStop` 桥接与 `safe_exit.py` 原生渐松
- **修改文件**：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L51-L65)（`robot.motion_smoothing` 下增 `rt_backend: "python"`，默认 `"python"`）
  - [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L580-L625) & `#L980-L1085`（新增 `--rt-backend {python,cpp}` 参数与上电前校验）
  - [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L116-L345) & `#L782-L905`（新增 `set_tau_fade(factor: float)`；`rt_backend == "cpp"` 时构造 `RtLoopCore`、在 `start()` 完成 `_prime_arm_target()` / `_prime_gripper_state()` 后安装 `install_rt_state_proxies` 并绑定 `arm._control_loop_impl = rt_core.run_loop`）
  - [estop.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L342-L707)（新增 `bind_rt_core(rt_core)` 桥接门面：绑定后 `state / latched / owns_arm / finished / paused / progress / trigger / mark_rest / forget_velocity / force_finish / release` 全部透传单一真源 `RtEstopEngine`，`rt_core=None` 时 100% 走原 Python 状态机）
  - [safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L877-L957)（`_fade_and_disable`）：每 10 ms 步同时执行 `group._mit_kp[:] = kp0 * f; group._mit_kd[:] = kd0 * f` 与 `grasp_driver.set_tau_fade(f)`（若 `grasp_driver` 具备该方法）；并在 `except BaseException:` 与 `finally:` 中无条件恢复 `grasp_driver.set_tau_fade(1.0)`（当 `rt_backend == "python"` 或无 `set_tau_fade` 的旧桩时，保留 `group.send_mit` 实例补丁分支不变）
  - [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L14-L525)：更新 `ALLOWED_LOCAL_MODS` 登记注释与新增文件说明清单。

### `T7`（全链路验收单测，`~320 行`）：规划对拍、代理抗撕裂单测与 `MockMotorAbi` 0-GIL 真路径注入单测
- **新增测试文件**（位于 `tests/`）：
  1. `tests/test_cpp_ik_planner_parity.py`（Phase 1 门禁）：
     - 覆盖 `Log/stop/20261123-*`（无本地日志时自动退回合成网格）：验证同一解分支 `max|q_py - q_cpp| < 1e-6 rad`、FK 位置差 `< 0.1 mm` / 姿态差 `< 0.05°`、`--side` 选型 `winner` 与可行域 `100%` 一致、`track_trajectory` 偏差 `< 1e-6 rad`，且 61 会话平均加速 `>= 15x`（`P50 < 35 ms`）。
  2. `tests/test_rt_state_proxy.py`（Phase 2 代理契约门禁）：
     - 显式复现全仓 5 处重赋值（`mode_mit(kp=...)`、`mode_pos_vel(vlim=...)`、`move_to_ik()`、`controller._q_target = handover.copy()`、`_vlim_override = ...`），验证拦截代理不脱钩且 `isinstance(ctrl, RebotArmEndPose)` 仍为 `True`；
     - 10,000 次多线程并发“写 `[v,v,v,v,v,v]` / 切片写 vs C++ 无锁读”，断言 **0 次撕裂读**（同一读取向量 6 个元素恒全同）、非法 `NaN/Inf` 抛出 `ValueError` 且不污染旧槽位。
  3. `tests/test_cpp_rt_abi_sink.py`（Phase 2 `MockMotorAbi` 0-GIL 真路径门禁）：
     - 用 C++ `MockMotorAbi` 构造带真实 `._ptr` 的 `RebotArm` + `RebotArmEndPose` + `GraspDriver(rt_backend="cpp")` 在 500 Hz 下实战检验：
       1. **0-GIL 免疫力测试**：主线程通过 `ctypes.PyDLL(None)` 持 Python GIL 硬睡 `20 ms`，断言 C++ `AbiMotorSink` 发送帧数 `>= 9` 帧且帧间 `max_gap < 3.0 ms`（Python 环在此条件下会停摆 `20 ms`）；
       2. **原生 `tau_fade` 与急停复位**：调 `_fade_and_disable`，校验 `MockMotorAbi` 捕获的 `SentFrame.tau` 与 `kp/kd` 按 `1.0 → 0.0` 同曲线同步归零；中途注入 `es.trigger("test")` 断言 `tau_fade` 与 `kp/kd` 当拍恢复 `1.0`；
       3. **单一真源急停全状态机**：分别以热键 `es.trigger` 与注入关节跑飞触发 C++ `_monitor_tick` 自动急停，校验当拍切入 `FREEZE` 四次柔刹 → 异步 `_plan_worker` 上载 → `RETRACE`（含 `pause/resume`）→ `DONE` → `release()`；
       4. **`disconnect()` 释放顺序门禁**：校验 `arm._ctrl_thread` 完全退出 `join` 后才调 `MockMotorAbi::free`，0 次并发访问已释放指针；
       5. **真机等价对拍**：正常流、J1 过冲锁存、RNEA 惯性前馈、示教 `OFF` 禁发帧、丢反馈 `has_value=0`（绝不合成 `0.0`）与 36 列 `.npz` 导出全量与 Python 对齐。

---

## 三、验收门禁与交付复用清单

### 3.1 必须全部通过的校验与单测命令

```bash
# 0. 上游完整性与环境门禁（每阶段改动后必跑，verify_sources 必须退出码 0）
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/tools/check_env.py
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/scripts/verify_sources.py

# 1. C++ 扩展编译门禁（GCC 15.3.0 + Ninja + rebot Python/Pinocchio）
/home/knox/miniforge3/envs/rebot-ros/bin/cmake -S /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core \
  -B /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -G Ninja \
  -DCMAKE_CXX_COMPILER=/home/knox/miniforge3/envs/rebot-ros/bin/g++ \
  -DPython3_EXECUTABLE=/home/knox/miniforge3/envs/rebot/bin/python
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j

# 2. Phase 1 规划层对拍与性能门禁
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/profile_cpp_candidates.py --planner-backend both
/home/knox/miniforge3/envs/rebot/bin/python -m unittest tests.test_cpp_ik_planner_parity

# 3. Phase 2 实时安全层 & MockMotorAbi 0-GIL 门禁
/home/knox/miniforge3/envs/rebot/bin/python -m unittest tests.test_rt_state_proxy tests.test_cpp_rt_abi_sink

# 4. 既有离线安全测试全量回归（默认 python 模式 + 重点实时脚本切 cpp 模式双跑）
for s in estop_offline_check.py fault_offline_check.py free_j1_offline_check.py \
         friction_ff_offline_check.py q_release_offline_check.py safe_rest_offline_check.py \
         motion_trace_offline_check.py smooth_offline_check.py smooth_timing_offline_check.py \
         touch_exit_offline_check.py grasp_retry_offline_check.py \
         attitude_feasibility_offline_check.py; do
  /home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/$s || exit 1
done

# 5. 仓库根 unittest 全量门禁（包含 test_gripper_safety 等所有既有契约测试）
cd /mnt/rebot/rebotRS && /home/knox/miniforge3/envs/rebot/bin/python -m unittest discover -s tests -p "test_*.py"
```

### 3.2 交付复用清单硬性要求（AGENTS.md §1）

SWE 在每阶段交付报告中必须显式列出复用的本机资产与改动对照：
- **C-ABI 头文件与动态库**：[motor_abi.h](file:///mnt/rebot/rebotRS/archive/motorbridge-e2607dc-20261019/motor_abi/include/motor_abi.h#L13-L127)、[abi.py](file:///home/knox/miniforge3/envs/rebot/lib/python3.12/site-packages/motorbridge/abi.py#L12-L86)、[core.py](file:///home/knox/miniforge3/envs/rebot/lib/python3.12/site-packages/motorbridge/core.py#L22-L189)（`0.5.6`）；
- **规划算法真源（仅参考对拍，零修改原文件）**：[inverse_kinematics.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/kinematics/inverse_kinematics.py#L70-L260)、[clik_tracker.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/trajectory/clik_tracker.py#L34-L127)、[robot_model.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/kinematics/robot_model.py#L40-L99)；
- **自写控制与安全链路（扩展接入，保持 `"python"` 默认不变）**：[smooth_motion.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/smooth_motion.py#L73-L731)、[side_gates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_gates.py#L86-L484)、[grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L347-L1106)、[estop.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L342-L707)、[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L877-L957)、[motion_trace.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/motion_trace.py#L33-L245)。
