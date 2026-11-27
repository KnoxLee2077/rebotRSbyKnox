# SWE 任务书 `20261126-01`：砍掉 S6 刹停微动——60 Hz 持续视觉融合与 C++ `RtLoopCore` $C^2$ 轨迹热切换

- **任务书编号**：`20261126-01`
- **日期**：`2026-11-26`
- **仓库根路径**：`/mnt/rebot/rebotRS`（当前分支 `feat/cpp-rt-core`，基线 `e0d5c62` + 本轮真机验收通过的 P1/P2 及验证 1/2 改动）
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`
- **强制解释器与构建工具**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁系统裸 `python3`）
  - C++ 构建：`/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j`
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS -C /mnt/rebot/rebotRS`
- **协作与安全红线**：
  - 严格遵守 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)（复用优先、改而不复制、禁止编造未实测数值、交付清单写明复用文件/函数/行号）与 `docs/ARCHITECTURE.md`（L0~L5 依赖方向、`cpp_core` 准入六条：默认关闭、显式开启 fail-closed、保留 Python 基准/回退、`MockMotorAbi` 全检）。
  - 电机安全底线（`AGENTS §4`）：缺失/无效反馈**严禁伪造 `0.0`**（`lookup_q_meas` 缺值或越界返回 `None`）；500 Hz 线程禁止阻塞 SDO、禁止 mutex/GIL；半空禁止使能切换；严禁调大 MIT `kd`；严禁重开已证伪的 J1 `tau_i` / `fs_assist_nm` 或 `side_observe_azimuth_blend: 0.5`。
- **严禁触碰清单**：
  - 不改默认生产开关：`config/default.yaml` 中 `reobserve.side_mode` 维持 `"reobserve"`、`rt_backend` 维持 `"python"`（灰度仅经 CLI `--side-mode continuous_retarget --rt-backend cpp` 或显式配置开启），确保既有 `reobserve` 与 `j1_aim_direct` 逐位一致；
  - 不重命名或删除 `drivers/camera/orbbec_gemini2.py`、`drivers/camera/__init__.py`、`scripts/graspnet_camera_demo.py` 等锁定在 `provenance/upstream-lock.json` 的文件；
  - 不修改 `utils/transforms.py` 与 `utils/smooth_motion.py` 原有 `SetpointStream` 接口契约；
  - 不暂存或提交无关工作区文件：`archive/*.tex`、`scripts/prepare_paper_3d_scene.py`、`tests/test_paper_3d_scene.py`、`tools/paper_3d_viewer/`、`Log/`。

---

## 一、实测病根与量化依据

> 数据来源：10 把真机连续抓取录波（`Log/obs/20261126-170736..171032_orange_rectangular_block_obs.json` + 对应 `Log/trace/*_normal.npz` + `Log/stop/*/info.json`，前 4 把为 `1280x720@60:hw`，后 6 把为 `848x480@60:hw`），及全量 10/10 离线融合与两段式 $C^2$ 热切换仿真结果。

| 编号 | 实测病根 / 可行性结论 | 量化证据（10 把真机录波 & 离线回放） | 对应任务 |
|---|---|---|---|
| `P1` 🟡 | **S6 刹停微动 + S7 冷启推入耗时占比近 1/3 且激发 J1 ~2 Hz 晃动** | 10 把真机中位去程飞行 `1.36 s` + **S6 刹停/停稳/拍照/微调中位 `0.70 s`（`848x480` 组 `0.68 s`）** + S7 冷启推入中位 `0.99 s`（`848x480` 组 `0.93 s`），合计 `3.04 s`；S6 停稳微调期间 J1 跟踪误差峰峰值 `0.24°~0.67°`（`171001` 达 `0.67°`） | `T1, T2, T4` |
| `P2` 🟢 | **硬件采集 + C++ 500 Hz 实时核已具备 60 Hz 持续闭环条件（验证 1+2 全过）** | Gemini 305（SN `CV2A9610012X`, FW `1.0.70`, USB3.2）原生支持 `848x480@60:hw` 硬件对齐（`skew=+0.02 ms`, `depth_roi=98.7%`）；单帧总耗时 `解码 2.2 + YOLO 11.7 + C++点云 1.8 = 15.7 ms < 16.67 ms`（60 Hz 预算内不积压，`lag_p50=5.5 ms` vs 720p `10.9 ms`）；10/10 实机 `rt_backend=cpp` 在 ~50 Hz 持续推理下 `dt_p50=2.000 ms`, `dt_max=2.017~2.112 ms`, `>3 ms = 0 拍` | `T0, T1, T3` |
| `P3` 🟢 | **飞入近距在线 `1/z²` 融合达亚毫米级精度，显著收敛高空单帧误差** | 10 把仅取 `t_stop_pre - 100 ms` 前的飞行帧（`color_global_ts_us` 以 `dt_shift=0 ms` 查 `q_meas(t)`，`z∈[0.14, 0.28] m`，`bbox` 边距 `≥15 px`，`1/z²` 加权 + MAD 剔除）：`848x480` 6/6 把对比停稳 S6 `xyz_base_m`，**横向 `\|tool_y\|` 中位 `0.17 mm`（最大 `2.69 mm`）、竖直 `\|z\|` 中位 `0.74 mm`（最大 `1.50 mm`）、`tool_x` 中位 `1.13 mm`**；相比高空 Ready 单帧误差（中位 `21.0 mm`、最大 `22.6 mm`）收敛 **>12×**，且在停入 `pregrasp` 前 `104~205 ms`（中位 `112 ms`）完成收敛；S6 像素中线与基座横向差值中位仅 `-0.5 mm (std 1.3 mm)` | `T1, T3` |
| `P4` 🔴 | **边角漏检个例证明必须具备四道硬收敛门禁与自动回退 S6** | `170801`（`1280x720`）在 `z<0.25 m` 时 YOLOE 漏检 28 帧，仅剩 `z∈[0.25, 0.28] m` 的 5 帧高速点（`v=1.42 rad/s`, `std=[2.97, 2.74, 3.71] mm`），与 S6 差 `8.62 mm`（`lat=+7.97 mm`）。加四道收敛门禁（`n≥6`、`z_min≤0.22 m`、`max(std)≤2.5 mm`、新鲜度 `≤120 ms`）后，`170801` 精确拒切自动退回现行 S6+S7，其余 9/9 正常把全部命中 | `T3, T4` |
| `P5` 🟢 | **两段式 $C^2$ 五次热切换几何、清隙与耗时期望离线 10/10 全通** | 基于真实 RS URDF 与各把实测 `live_table_z_m`，于 `t_swap = t_stop_pre - 0.15 s` 仿真两段式 $C^2$ 样条（过 `q_pre_new(v_mid=0.75·Δq₂/T₂, 0)` 直推 `q_grasp_new(0, 0)`）：**10/10 全过限位/限速/限加与 `checkPointsBatch` 桌面间隙门禁**（指尖净空 `6.5~15.8 mm ≥ 5 mm`，壳体 `51.1~83.0 mm ≥ 20 mm`）；Segment 2 推入直线偏差中位 `1.55 mm`、最大 `1.65 mm`（`< 3.0 mm`）；总时间由中位 `3.04 s → 2.13 s`（**净省 `0.87 s`，范围 `0.62~1.25 s`**） | `T2, T4, T5` |

> [!NOTE]
> 实机终端 `170818` 观察到的既有旁路日志 `[Blended] 执行异常（unsupported operand type(s) for -: 'float' and 'NoneType'）——回退原链` 与本次任务书范围无关（未触及回程 `plan_blended_lift_return`），不在本单内改动。

### 时序对比示意图

```text
[现行 j1_aim_direct]（中位总长 ~3.04 s，两次启停）
  Ready ──[PTP ~1.36 s]──▶ 急刹停稳 pre6d_land ──[S6 静拍+对正PTP ~0.70 s]──▶ 再急刹 ──[S7 冷启 ~0.99 s]──▶ 闭爪

[目标 continuous_retarget]（离线仿真中位 ~2.13 s，全程零刹停、净省 0.87 s）
  Ready ──[PTP gen1]──▶ z≤22cm 收敛 (提前 ~115 ms) ──▶ [t_swap = now+30ms 原子切入 gen2]
                                                            │
                                                            ▼ (C² 位置/速度/加速度零跳变)
                                              Seg1 滑入 pre6d_new (v_mid = 0.75·Δq2/T2, a=0)
                                                            │ (无停顿顺推 +tool_x)
                                                            ▼
                                              Seg2 直推 grasp6d_new (v=0, a=0) ──▶ 80ms 停稳 ──▶ 闭爪
  (* 若未收敛 / 超30mm限幅 / 无实时桌面Z / 门禁拒批 / 错峰丢弃 ─▶ gen1 安全停至 pre6d_land，无缝回退 S6+S7)
```

---

## 二、分项实施规范（`T0..T5`）

### T0：前置基线干净固化（`~0 行` 业务代码改动）

1. 先执行上游锁校验 `/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/scripts/verify_sources.py`，确认 `rc=0`。
2. 在分支 `feat/cpp-rt-core` 上显式 `git add` 当前已验证通过的 15 个文件并提交为一个干净基线 commit：
   - `config/rebotarm_rs.yaml`
   - `docs/ARCHITECTURE.md`
   - `reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp`
   - `reference/reBot-DevArm-Grasp/drivers/camera/orbbec_gemini2.py`
   - `reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py`
   - `reference/reBot-DevArm-Grasp/scripts/README.md`
   - `reference/reBot-DevArm-Grasp/scripts/main.py`
   - `reference/reBot-DevArm-Grasp/scripts/analysis/continuous_obs_report.py`
   - `reference/reBot-DevArm-Grasp/scripts/calib/gemini305_hw_probe.py`
   - `reference/reBot-DevArm-Grasp/utils/continuous_obs.py`
   - `scripts/verify_sources.py`
   - `tests/test_continuous_obs.py`
   - `tests/test_layering.py`
   - `tests/test_preview_smooth.py`
   - `tests/test_scripts_layout.py`
3. **严禁 `git add`**：`archive/*.tex`、`scripts/prepare_paper_3d_scene.py`、`tests/test_paper_3d_scene.py`、`tools/paper_3d_viewer/`、`Log/`。

---

### T1：`cpp_core` — 无锁 `QMeasRing` 与 `RtStream` 定时原子热切换（`~260 行`）

> 复用并原位扩展：[rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L209-L314)、[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L423-L487)、[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L779-L850)、[bindings_rt.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L343-L412)、[rt_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L33-L138)。

1. **T1-A 无锁 500 Hz `QMeasRing`（512 槽 ≈ `1.024 s`）**：
   - 在 `RtLoopCore`（[rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L569-L575)）新增 `struct QHistSlot { std::atomic<uint64_t> seq{0}; double t_mono{0.0}; double q[6]{}; bool valid{false}; };` 与 `static constexpr size_t kQHistCap = 512; QHistSlot q_hist_[kQHistCap]; std::atomic<uint64_t> q_hist_head_{0};`。
   - 在 `RtLoopCore::tick_normal(now, q_meas, meas_ok)` 入口处，仅当 `meas_ok == true` 且 `q_meas[0..n-1]` 全有限时以 seqlock（奇数 `seq` 写前 + 1、写毕 + 1 release）写入 `valid=true`；若 `meas_ok == false` 则写入 `valid=false`（**绝不填 `0.0`**）。
   - 新增读端方法 `bool lookup_q_meas(double t_mono, Eigen::VectorXd& q_out) const`：无锁扫描有效窗口，寻找包围 `t_mono` 的相邻已提交槽 `(t0, q0)` 与 `(t1, q1)`（若越界、任一端 `valid==false` 或跨度 `t1 - t0 > 0.020 s`，返回 `false`，不做外推）；线性插值输出 `q_out`。
   - 在 `bindings_rt.cpp` 暴露 `RtLoopCore.lookup_q_meas(t_mono: float) -> Optional[np.ndarray]`（单次查询 `<5 µs`、0 CAN TX、0 mutex、0 GIL）。
2. **T1-B `RtStream` 定时原子热切换 (`PendingDesc` / `schedule_swap` / `eval_state_at`)**：
   - 将 [rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L211) `kBufs` 从 `4` 扩至 `6`，`load()` / `schedule_swap()` 选缓冲槽时严格避开当前 `desc_.buf` 与已挂起的 `pending_.buf`。
   - 在 `RtStream` 新增 `PendingDesc`（seqlock 保护：`int buf{-1}; uint64_t gen{0}; uint64_t expected_gen{0}; double t_swap{0.0}; double dt{0.01}; int n_rows{0}; double max_late_s{0.015};`）、快速原子门控标志 `std::atomic<bool> pending_armed_{false}`，以及诊断计数器 `std::atomic<uint64_t> swap_applied_{0}, swap_missed_{0}`。
   - 新增接口：
     - `bool eval_state_at(double t_query, Eigen::VectorXd& q, Eigen::VectorXd& qd, Eigen::VectorXd& qdd, uint64_t& gen_out) const`：基于当前 `Desc` 用已有 `eval()` + `eval_acc()` 返回 `t_query` 处的解析边界态；若无活跃流或 `t_query >= end_time()` 返回 `false`。
     - `int64_t schedule_swap(const Eigen::MatrixXd& Q, const Eigen::MatrixXd& V, const Eigen::MatrixXd& A, double dt, double t_swap, uint64_t expected_gen, double max_late_s = 0.015)`：在 `wr_lock_` 下验证 `desc_.buf >= 0 && desc_.gen == expected_gen` 与 `(Q, V, A)` 有限性及同形状，填入空闲槽并分配单调递增新 `new_gen`，设置 `pending_armed_.store(true, release)` 返回 `int64_t(new_gen)`；任一前置不满足返回 `-1`。
     - `void cancel_pending()`：撤销未晋升的 `pending_`。
   - **RT 线程精准晋升**（[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L804-L820)，E6 检查之后、`stream_.eval(...)` 之前）：
     - 调用 `stream_.try_promote_pending(now, sd)`：若 `pending_armed_` 为 `false` 则单原子 load 直接跳过；
     - 若 `sd.buf < 0 || sd.gen != pending.expected_gen` 或 `now > pending.t_swap + pending.max_late_s`：置 `pending_armed_=false` 并 `swap_missed_++`（Fail-safe：原轨迹 `gen1` 完整平稳走到终点）；
     - 若 `now >= pending.t_swap`：在 `wr_lock_` 下原子发布 `desc_` 为 `{pending.buf, pending.gen, pending.t_swap, pending.dt, pending.n_rows}`，置 `pending_armed_=false`，`swap_applied_++`，同步更新局部 `sd` 并立即按 `now` 计算新轨迹首拍（使位置/速度/加速度在切换边界 **0-tick 连续**）。
     - **严禁在 RT 线程争抢阻塞 mutex**：校验 `wait_cv_.notify_all()` 与 `wait_gen_end()` 实现——确保 RT 线程更新 `gen` / `done_gen_` 时无阻塞锁等待。
     - **安全联动**：`RtStream::clear()`、`load()`、`cut()` 及 E-Stop/E6 丢弃路径**必须**同时清理 `pending_armed_=false`，绝不允许急停后遗留挂起流复活！
     - **与 `monitor_tick` / `axis_friction` 交互**：热切换后 `sd.gen` 变更为 `new_gen`，`fric_latched_gen_[j]` 自然对新推入段从 0 计进度（尾窗锁存 `0.85/0.78` 仅在临近 `grasp` 减速末端激活），`last_q_` 同拍刷新，E6 与看门狗绝不误报。
   - 在 [bindings_rt.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_rt.cpp#L343-L412) 暴露 `lookup_q_meas`、`stream_eval_state_at`、`stream_schedule_swap`、`stream_cancel_pending`、`stream_swap_stats`；在 [rt_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L33-L138) 的 `RtStreamFacade` 补齐对应方法（Python `SetpointStream` 原契约不变）。

---

### T2：`cpp_core` — 原生两段式 $C^2$ 热切换规划器 `IkPlannerCore::planC2Retarget`（`~220 行`）

> 复用并原位扩展：[smooth_traj_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/smooth_traj_core.hpp#L34-L110)、[smooth_traj_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/smooth_traj_core.cpp#L250-L487)、[bindings_traj.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_traj.cpp#L10-L142) 及 `ik_planner_core.hpp`。

1. 新增结构体 `C2RetargetConfig`（字段：`dt=0.01`, `max_vel`, `max_acc=3.8`, `hard_max_acc=4.0`, `max_step_rad`, `has_jerk_cap`, `jerk_cap`, `beta_pass=0.75`, `t1_min_s=0.25`, `t2_min_s=0.55`, `max_line_dev_m=0.004`, `stretch_iters=12`, `stretch_factor=1.15`, `TableGateCtx table`）与 `C2RetargetResult`（`ok`, `reason`, `duration_s`, `t1_s`, `t2_s`, `idx_pre`, `q_pre`, `q_grasp`, `Q`, `V`, `A`）。
2. **`planC2Retarget(T_pre, T_grasp, q0, v0, a0, cfg)` 核心步骤**：
   - **链式同支 IK**：以 `q0` 为种子解 `q_pre = wrapJ6(solveIkChecked(T_pre, q0), q0)`，再以 `q_pre` 为种子解 `q_grasp = wrapJ6(solveIkChecked(T_grasp, q_pre), q_pre)`（保证两段处于同一关节分支，无手腕奇异反转）。
   - **整网格时长对齐**：将候选时长向上对齐到 $dt$ 整数倍，$n_1 = \max(2, \lceil T_1 / dt \rceil), T_1^{\text{grid}} = n_1 dt$；$n_2 = \max(2, \lceil T_2 / dt \rceil), T_2^{\text{grid}} = n_2 dt$，确保所有输出行严格落在均匀网格 $k \cdot dt$ 上，交接索引 `idx_pre = n1` 与 `RtStream::eval()` 三次 Hermite 插值完全重合。
   - **两段解析 $C^2$ 五次多项式**：
     - 交接过渡态：$(q_{\text{pre}},\ v_{\text{mid}} = \beta_{\text{pass}} (q_{\text{grasp}} - q_{\text{pre}}) / T_2^{\text{grid}},\ a_{\text{mid}} = 0)$（$\beta_{\text{pass}} = 0.75$）。
     - 对通用 1D 五次边值 $(q_a, v_a, a_a) \to (q_b, v_b, a_b)$ 于 $\tau \in [0, T]$：
       $$\Delta q = q_b - q_a - v_a T - \tfrac{1}{2}a_a T^2,\quad \Delta v = v_b - v_a - a_a T,\quad \Delta a = a_b - a_a$$
       $$c_3 = \frac{10\Delta q - 4\Delta v T + \tfrac{1}{2}\Delta a T^2}{T^3},\quad c_4 = \frac{-15\Delta q + 7\Delta v T - \Delta a T^2}{T^4},\quad c_5 = \frac{6\Delta q - 3\Delta v T + \tfrac{1}{2}\Delta a T^2}{T^5}$$
     - **Segment 1 (`[0, T1]`)**：$(q_0, v_0, a_0) \to (q_{\text{pre}}, v_{\text{mid}}, 0)$，从任意飞行瞬态平滑重接至更新后的 `pre6d` 入口；
     - **Segment 2 (`[0, T2]`)**：$(q_{\text{pre}}, v_{\text{mid}}, 0) \to (q_{\text{grasp}}, 0, 0)$，全 6 轴共享同一严格单调标量时间映射，TCP 沿 `+tool_x` 直推入爪（不斜插、不刹停），末端零速零加停稳于 `q_grasp`。
   - **自适应时长拉伸 + 全路径原生门禁**：
     - 迭代最多 `stretch_iters` 次，若 $|V| > \text{max\_vel}$、$|A| > \text{max\_acc}$ 或（若开启 `has_jerk_cap`）解析急动度 $|6c_3 + 24c_4\tau + 60c_5\tau^2| > \text{jerk\_cap}$，分别放大 $T_1 / T_2$；
     - 拼接为 `(Q, V, A)`（`idx_pre = n1` 处仅保留一次，总行数 `n1 + n2 + 1`）后依次跑既有三大原生门禁：
       1. `gate_limits`（软限位、单步 `max_step_rad`、硬 `hard_max_acc`）；
       2. 对 **Segment 2 子切片** `Q.bottomRows(n2 + 1)` 跑 `gate_line_dev(*this, Q_seg2, cfg.max_line_dev_m, reason)`；
       3. 对 **全路径 `Q`** 跑 `gate_clearance(*this, Q, cfg.table, reason)`（`densify(2°)` + `checkPointsBatch` 含实时局部桌面 `tz`）。
3. 在 [bindings_traj.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings_traj.cpp#L10-L142) 注册 `IkPlannerCore.plan_c2_retarget`；严禁修改 `plan_phase_sync_ptp` 与 `plan_blended_lift_return`。

---

### T3：`utils/continuous_obs.py`（L3）— 在线 `1/z²` + MAD 融合器与实时局部桌面 Z（`~190 行`）

> 复用并原位扩展：[continuous_obs.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L228-L507) 与 C++ `_rebot_cpp_core.measure_local_table_z`（Python 兜底见 [base_frame_grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L270-L327)）。

1. 新增数据类 `FusedTargetSnapshot`（`xyz_base`, `std_xyz_m`, `live_table_z_m`, `n_used`, `n_raw`, `z_cam_min_m`, `z_cam_last_m`, `t_last_exp_mono`, `converged`, `reject_reason`）与 `OnlineTargetFuser` 类：
   - **帧级门禁**（基于 10 把真机标定）：
     1. `z_cam_m ∈ [0.14, 0.28] m`（避开 `>28 cm` 手眼转角残差与 `<14 cm` 近距截断）；
     2. `bbox_xyxy` 四边像素边距 `min(x1, y1, W-x2, H-y2) >= 15 px`；
     3. `n_pts >= 250` 且 `conf >= 0.40`；
     4. 曝光时刻精确对齐：`t_exp_mono = color_global_ts_us * 1e-6 + mono_minus_wall`（`mono_minus_wall` 取帧间 `t_mono_arrival - t_wall_arrival` 滑窗中位；缺省时回退 `color_sys_ts_us * 1e-6 + mono_minus_wall - 0.0135`），通过 `lookup_q_fn(t_exp_mono)` 查 C++ `QMeasRing`（**返回 `None` 直接丢弃该帧，绝不降级取滞后 `q_live` 或 `0.0`**）；
     5. 用 `T_cb_exp = fk_cam2base_fn(q_exp)` 投影得 `p_base`；若与 `seed_base_xyz` 或当前运行中位距 `> 0.045 m`，判定为误检离群直接拒收。
   - **鲁棒融合算法**（滑窗最近 `12` 帧）：
     - 权重 $w_i = 1 / \max(z_i, 0.12)^2$；
     - 1-pass MAD 离群剔除：$\sigma = \max(1.4826 \cdot \text{MAD}, 0.0012\text{ m})$，仅保留 $\|p_i - \text{med}\| \le \max(3\sigma, 0.004\text{ m})$ 的内点并重算加权均值与加权标准差。
   - **四道硬收敛判据**（缺一不可，精确拦截 `170801` 式高频漏检样本）：
     1. `n_used >= 6`；
     2. `z_cam_min_m <= 0.22 m`（已飞入近距黄金窗口）；
     3. `max(std_xyz_m) <= 0.0025 m`（`2.5 mm`）；
     4. `now_mono - t_last_exp_mono <= 0.120 s`（实时新鲜度 `<120 ms`）。
   - **实时局部桌面 Z（护指/护掌壳 parity）**：在 `z_cam <= 0.24 m` 的合规帧上调用 `_rebot_cpp_core.measure_local_table_z(depth_mm, mask_u8, K, T_cb_exp, p_base, 0.04, 0.22, 0.9, 200)`（不可用时退回 `base_frame_grasp.measure_local_table_z`，**严禁改动 `_USE_CPP_VISION`**），累计并取中位数写入 `live_table_z_m`（`<0.5 ms/帧`）。
2. 在 `ContinuousObsRecorder.__init__` 新增可选参数 `lookup_q_fn: Optional[Callable[[float], Optional[np.ndarray]]] = None` 与 `enable_fuser: bool = False`（默认 `False`，保持只读 `--observe-log` 逐位兼容），提供线程安全接口 `get_fused_snapshot(now_mono: Optional[float] = None) -> Optional[FusedTargetSnapshot]`。

---

### T4：`utils/grasp_flow.py` & `scripts/main.py`（L4）— 灰度模式 `continuous_retarget` 与零风险降级（`~280 行`）

> 复用并原位扩展：[grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L559-L660)、[L937-L998](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L937-L998)、[L1052-L1316](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1052-L1316)、[L2715-L2890](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L2715-L2890)；[visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1505-L1536)；[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L3670-L3890)。

1. **灰度配置解析与上电前 Fail-Closed 门禁**：
   - 在 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L559) 将 `SIDE_MODES` 扩为 `("reobserve", "j1_aim_direct", "continuous_retarget")`；`config/default.yaml` 的 `side_mode` **仍维持 `"reobserve"`**。在 `parse_side_reobserve_cfg()` 增加缺省全兼容的校验参数：
     - `retarget_lead_s`（默认 `0.030`, `(0.010, 0.100]`）；
     - `retarget_min_rem_s`（默认 `0.080`：剩余时间 `< 80 ms` 禁切）；
     - `retarget_max_corr_m`（默认 `0.030`，对齐 `visual_servo.cumulative_limit_m`）；
     - `retarget_lock_tool_x`（默认 `True`）；
     - `retarget_require_live_table_z`（默认 `True`）；
     - `retarget_beta_pass`（默认 `0.75`, `[0.3, 1.0]`）。
   - 在 `scripts/main.py` 上电前门禁：当选定 `side_mode == "continuous_retarget"` 时，**必须**校验 `rt_backend == "cpp"` 且 `planner_backend == "cpp"` 且 `att_scored` 开启，否则打印明确错误并 `exit 2`（严禁静默退回 Python 500 Hz 环路）；若当前相机非 `hw` 对齐或非 `848x480@60`，打印显著 `[WARN]` 提示。
2. **修复 `_controller_cpp_planner_bundle` 实时 `table_z_m` 缓存掩盖缺陷**：
   - 在 [grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L956-L957) 中，当前 `if bun is not None: return bun` 会直接忽略后续传入的新 `table_z_m`（导致实时实测桌面 `tz` 被开机默认 `0.0` 缓存掩盖）。
   - 修复为：缓存命中后，若参数 `table_z_m is not None and math.isfinite(float(table_z_m))`，返回 `{**bun, "tz": (0.0, 0.0, float(table_z_m))}` 浅拷贝，确保热切换间隙校验吃进**实测实时桌面**。
3. **提取共享几何修正函数 + 可热切换去程监控**：
   - 抽取共享纯函数 `compute_retarget_grasp_pose(...)`（精确复用 [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1505-L1536) 与 [L1629-L1649](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1629-L1649) 数学公式，避免复制公式）：
     - 计算横向偏移 `dy = dot(fused.xyz_base - seed_top_xyz, u_lat)`，若 `abs(dy) > retarget_max_corr_m` 返回 `(False, "corr_over_limit")`；
     - `dx_tool_x = 0.0`（当 `retarget_lock_tool_x=True`）；
     - 高度 `z_want = fused.xyz_base[2] - oneshot_side_insertion_m`，`dz_reg = clip(z_want - zg, -oneshot_z_down_limit_m, +oneshot_z_up_limit_m)`，并强制叠加工装实时硬下界 `floor_z = live_table_z_m + max(palm_drop + oneshot_live_table_clear_m, tip_drop + fingertip_clearance_m + 0.001)`（**不被 up-cap 截断**），取 `zg_new = max(zg + dz_reg, floor_z)`；
     - 输出 `grasp6d_new` 与 `pre6d_new = grasp6d_new - pregrasp_offset_m * tool_x`（标准推进距离如 `0.062 m`）。
   - 在 `scripts/main.py`：若 `side_mode == "continuous_retarget"` 且非 `args.stop`、`not args.dry_run`，自动启动 `ContinuousObsRecorder(..., lookup_q_fn=rt_core.lookup_q_meas, enable_fuser=True)`（未开 `--observe-log` 时也可不写盘仅在内存中做在线融合）。
   - 在 `_pregrasp_ptp` / 共用流控轮询循环（每 20 ms 一次，`wd()` 与 `_estop_check()` 优先执行）：
     - 当 `retarget_ctx` 启用、尚未尝试切换、距离 `stream.end_time() - now >= retarget_min_rem_s` 且 `snap.converged`（同时满足 `live_table_z_m is not None`）时，仅尝试一次热切换：
       1. `compute_retarget_grasp_pose(...)` 计算 `pre6d_new, grasp6d_new`；
       2. 取 `t_swap = time.perf_counter() + retarget_lead_s`，调 `stream.eval_state_at(t_swap)` 得 `(q0, v0, a0, gen1)`；
       3. 调 C++ `core.plan_c2_retarget(T_pre_new, T_grasp_new, q0, v0, a0, cfg_live_tz)`（`max_vel = max_joint_vel * side_descend_vel_scale`, `max_line_dev_m = direct_descend_line_dev_m or 0.004`, `tz = (0, 0, live_table_z_m)`）；
       4. 通过门禁后调用 `gen2 = stream.schedule_swap(Q, V, A, 0.01, t_swap, expected_gen=gen1)` 并记录 `c2_retarget_armed`。
     - 当 `wait_gen_end(gen1, 0.02)` 返回后检查 `gen2`：
       - **命中切换**：继续在同一 `wd()` + `_estop_check()` 循环下等待 `wait_gen_end(gen2)` 结束；结束后直接置 `retarget_reached_grasp = True`，`_execute_grasp` **跳过 S6 与 S7 下降段**，直入 `_attempt_close(..., skip_descend=True)`（执行 80 ms 停稳、`tracking_report`、`pre_close_photo`、`close_gripper` 与后续 C++ `plan_blended_lift_return` 回位）；
       - **未命中 / 拒批 / 错峰丢弃**：`gen1` 平稳走完至 `pre6d_land`，**100% 无缝降级到现行 S6 `oneshot_plane_2d`（含 `oneshot_depth_fallback` 3D 凸起兜底）+ S7 推入闭爪**，零风险不盲抓。
   - 在 `info.json` 的 `execution.c2_retarget` 记录完整诊断（`enabled`, `triggered`, `applied`, `reason`, `n_used`, `z_min_m`, `lead_ms`, `plan_ms`, `dy_mm`, `dz_mm`, `live_table_z_m`, `t1_s`, `t2_s`）。

---

### T5：架构治理、离线单测与 10 把真机回放门禁（`~320 行`）

1. **治理与文档同步**：
   - 更新 [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 的 `ALLOWED_LOCAL_MODS`（核对任何镜像内修改均已登记，退出码必须 `0`）；
   - 更新 [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md) 与 [cpp_core/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/README.md)，补充 `QMeasRing`、`RtStream::schedule_swap`、`planC2Retarget`、`continuous_retarget`；
   - 核查 `tests/test_layering.py` 确保 L0~L5 依赖方向全绿；核查 `tests/test_phase4_j1_aim_direct.py` 对 `SIDE_MODES` 的契约断言并同步扩展。
2. **新增完整离线测试套件 `tests/test_c2_retarget.py`**：
   - **`QMeasRing` 无锁插值与安全底线**：2 ms 节拍写入 + 任意时间线性插值误差 `< 1e-12`；缺失反馈 `has_value=False` / `NaN` / 越界查询全部返回 `None`（绝不返回 `0.0`）。
   - **`RtStream::schedule_swap` `MockMotorAbi` 500 Hz 实跑连续性门禁**：模拟运行 `gen1` 时于 `t_swap = now + 0.030 s` 热切入 `gen2`，校验跨越 `t_swap` 前后相邻 2 ms 帧的指令差分：位置阶跃残差 `< 1e-4 rad`（按 2 ms 一阶期望残差 `< 1e-5 rad`）、速度连续性残差 `< 2e-3 rad/s`、**加速度增量 `|Δa| < 1e-2 rad/s²`**；同时验证：错峰超时 (`now > t_swap + 0.015 s`) 自动丢弃并平滑走完 `gen1`、`expected_gen` 失配丢弃、切换前急停/`cut()`/`clear()` 同步注销 `pending_`、E6 保护不误触发。
   - **`IkPlannerCore.plan_c2_retarget` 边界与门禁测试**：基于真实 RS URDF 验证起止边界 `|Q[0]-q0|<1e-12, |V[0]-v0|<1e-12, |A[0]-a0|<1e-12, |V[-1]|<1e-12, |A[-1]|<1e-12`；交接点 `idx_pre` $C^2$ 连续与整 `dt` 网格对齐；Segment 2 超限直线偏差精确拒批；注入抬高 `live_table_z_m` 时精确触发 `gate_clearance` 拒批，并验证 `_controller_cpp_planner_bundle` 缓存不掩盖更新后的 `table_z_m`。
   - **10 把真机日志 `OnlineTargetFuser` 离线回放测试**（自动检测 `Log/obs/20261126-17*.json` 存在时执行，否则运行合成多帧序列）：验证 `848x480` 6/6 收敛且 `|lat| <= 3.0 mm`、`|z| <= 2.0 mm`，并验证 `170801` 漏检样本被四道门禁精确拦截拒切！
   - **`continuous_retarget` 状态机端到端与回退测试**：验证 fail-closed 启动门禁（`rt_backend="python"` 拒绝启动）、命中时跳过 S6/S7 直入 settle+闭爪、未收敛/超 30 mm/门禁拒批时 100% 退回现行 S6+S7，以及 `reobserve` / `j1_aim_direct` 回归零改动。

---

## 三、验收门禁

### 1. 构建、校验与离线 pytest 命令

```bash
# 1) C++ 编译与 Pybind 扩展更新
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j

# 2) 上游锁校验（退出码必须为 0）
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/scripts/verify_sources.py

# 3) 新增 C2 热切换 + 既有关联核心套件
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
  /mnt/rebot/rebotRS/tests/test_c2_retarget.py \
  /mnt/rebot/rebotRS/tests/test_continuous_obs.py \
  /mnt/rebot/rebotRS/tests/test_phase4_j1_aim_direct.py \
  /mnt/rebot/rebotRS/tests/test_oneshot_servo.py \
  /mnt/rebot/rebotRS/tests/test_layering.py \
  /mnt/rebot/rebotRS/tests/test_scripts_layout.py \
  /mnt/rebot/rebotRS/tests/test_gripper_safety.py

# 4) 全量仓库离线回归
/home/knox/miniforge3/envs/rebot/bin/python -m pytest -q /mnt/rebot/rebotRS/tests/
```

### 2. 真机三阶段灰度验收（须硬件急停 + 独立支撑就位）

```bash
# Stage A：上电 Dry-Run 门禁与融合日志核查
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py \
  --side --side-mode continuous_retarget --rt-backend cpp \
  --cam-res 848x480@60 --cam-align hw --cam-sync --observe-log --log --dry-run

# Stage B / C：实机泡沫块 3 把 -> 实块 10 把真机验收（目标 >=9/10 holding，0 擦桌，去程至闭爪中位 <2.3s，500Hz dt_max<2.5ms & >3ms=0）
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py \
  --side --side-mode continuous_retarget --rt-backend cpp \
  --cam-res 848x480@60 --cam-align hw --cam-sync --observe-log --log
```

### 3. SWE 交付复用清单要求（`AGENTS.md §1`）
SWE 完成编码提交验收时，必须在交付回复中逐条列出：复用了哪个文件、函数/常量与精确行号，以及本次扩展了什么参数/契约。
