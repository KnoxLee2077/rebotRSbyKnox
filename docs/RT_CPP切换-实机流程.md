# RT C++ 500 Hz 环切换：分级实机流程（操作者版）

适用任务书：`20261125-04` T5；前置修复：`20261124-02` RT C++ hotfix、
`20261125-04` T2 payload 同步注入。本文只定义**操作者在有独立支撑条件下**
的实机步骤；SWE 不上真机，也不把 `rt_backend` 默认值改为 `cpp`。

> **收益边界必须先说清**：切 C++ 环的主要收益是静止保持段的确定性
>（任务书 E4：Python 环 >10 ms 断档全部发生在 `qd_cmd=0` 的 idle/
> reobserve/close_gripper 段，最大 107~186 ms；运动段 dt max 已约 3 ms）。
> 它**不是**用来改善运动段平顺性的手段。不要用本流程证明“运动更丝滑”，
> 要证明的是“静止保持不再出现百毫秒级控制断档，且既有安全语义不退化”。

## 0. 前置条件（缺一不可）

1. 机械臂有**独立支撑/托举保护**，急停热键可用，操作者熟悉
   `docs/运动保护-20261025.md` 与 `docs/首次接机.md`。
2. 离线门禁全绿：
   ```bash
   cd /mnt/rebot/rebotRS
   /home/knox/miniforge3/envs/rebot/bin/python -m pytest -q \
     tests/test_cpp_ik_planner_parity.py tests/test_rt_loop_core.py \
     tests/test_rt_integration.py tests/test_rt_state_proxy.py \
     tests/test_payload_gravity.py tests/test_cpp_payload_parity.py
   /home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
   ```
   `verify_sources.py` 退出码必须为 0。
3. `cpp_core/_rebot_cpp_core*.so` 由固定工具链重编完成；禁止现场换编译器、
   换 build 目录或临时补丁。
4. 当天先保留一份 Python 基线录波。建议文件名记录日期与后端，例如：
   `python_ready_YYYYMMDD.npz`、`cpp_ready_YYYYMMDD.npz`。
5. 配置默认值不改：启动时用 CLI 显式选择后端：
   ```bash
   cd /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp
   /home/knox/miniforge3/envs/rebot/bin/python scripts/main.py --rt-backend cpp
   # 对照组：--rt-backend python（或不传，默认 python）
   ```
   如需要 planner 对照，使用 `--planner-backend python|cpp`；本流程不要求
   同时切 planner。

## S0. 离线/上电前自检

启动 `--rt-backend cpp` 后，在**电机上电前**必须看到初始化完成且无下述错误：

- `_rebot_cpp_core` 不可导入或版本过旧；
- motor ABI 探测失败；
- URDF/Pinocchio 模型不一致；
- payload 开启时的 `Pinocchio model mismatch`；
- motion smoothing / MIT / contact / deep-check 守卫报错。

任一报错：**禁止上电**，不要尝试删除守卫或静默回退。C++ 后端不可用时的
正确动作就是停止流程并回到 Python 后端。

## S1. 折叠位静止保持 60 s + 急停/恢复/退出

目的：验证 C++ 环的核心收益与保命语义。

1. 在折叠支撑位启动 `--rt-backend cpp`，不执行抓取，只保持 60 s。
2. 录波后按 Ctrl+Space 急停，观察是否立即刚性保持、无下坠。
3. 释放急停，恢复正常控制，再执行正常退出/safe_exit。
4. 用报告脚本检查：
   ```bash
   /home/knox/miniforge3/envs/rebot/bin/python \
     scripts/analysis/motion_trace_report.py cpp_hold_YYYYMMDD.npz \
     --compare python_hold_YYYYMMDD.npz
   ```

通过判据：

- 保持段 loop/tick 间隔 max **< 10 ms**（Python 基线曾见 107~186 ms）。
- monitor 零误触发；无 feedback-loss 分支误动作。
- 急停立即刚性保持，J2/J3/J5 不下坠。
- safe_exit 渐松期间 J2/J3 位置变化 **≤ 0.5°**（以录波为准）。
- 无环内阻塞 SDO；无线程退出异常、无 UAF/崩溃。

## S2. ready 往返（`sdk_move`  only）

目的：最小运动暴露面，验证命令流、stream eval、丢流/截流语义。

1. 只做 ready 往返，不靠近桌面，不带负载。
2. 每个方向至少 3 次，保留 C++ 与同日 Python 录波。
3. 判定命令：
   ```bash
   /home/knox/miniforge3/envs/rebot/bin/python \
     scripts/analysis/motion_trace_report.py cpp_ready_YYYYMMDD.npz \
     --compare python_ready_YYYYMMDD.npz
   ```

通过判据（S2~S4 通用）：

- 运动段 dt max **≤ 3 ms**。
- 各对应 segment 的 `track_err_max_deg` 不超过 Python 基线的 **1.1×**。
- 各对应 segment 的 `tremor_tcp_mm` 不超过 Python 基线的 **1.1×**。
- monitor 零误触发，无异常回退、无抓取流程外急停。

## S3. 顶抓 3 把

1. 独立支撑仍就位；使用常规顶抓，不修改 yaml 默认值。
2. `--rt-backend cpp` 连续 3 把。
3. 同日保留 Python 顶抓对照录波，用 S2 的 `--compare` 命令逐段判定。
4. 任一抓取出现 monitor 误触发、异常停顿、下落、夹爪/桌面接触异常，
   立即停止并进入回滚记录，不继续凑样本。

## S4. 侧抓 `--side` 3 把

1. 仅在 S3 全部通过后执行。
2. `--rt-backend cpp --side` 连续 3 把；同日 Python `--side` 对照。
3. 侧抓重点关注：ready 预规划往返、35° reobserve 静止段、S6 截面下降
   与 return_ready。仍按 S2~S4 通用判据逐项比较。

## 回滚触发条件（任一命中立即停机）

- 任一 monitor 误触发或真实安全事件处理异常；
- 急停不是立即刚性保持，或释放/恢复状态错误；
- 运动段 loop 间隔 **> 10 ms**；
- 上电前或运行中出现模型/payload 对拍报错；
- safe_exit 渐松期间重力轴异常下坠；
- C++ 进程崩溃、线程未退出、电机 ABI 异常。

回滚动作：

1. 立即停机，保持支撑，不再次上电试错；
2. 保存 `Log/`、motion trace `.npz`、终端输出与当天 config diff；
3. 改回 `--rt-backend python`（或不传 CLI，默认值本来就是 python）；
4. 在任务书台账登记失败阶段、触发判据、录波路径与初步归因。

`config/default.yaml` 的 `rt_backend` 默认值**不由 SWE 修改**。是否把
默认值切到 `cpp`，必须由用户在完成本流程并审阅录波后另行决定。

## 记录模板

| 日期 | 阶段 | 后端 | 样本/录波 | dt max | track_err 比值 | tremor 比值 | 结论 |
|---|---|---|---|---:|---:|---:|---|
| YYYY-MM-DD | S1 hold | cpp | path.npz | ms | — | — | pass/fail |
| YYYY-MM-DD | S2 ready | cpp vs py | path.npz | ms | x.xx | x.xx | pass/fail |
| YYYY-MM-DD | S3 top | cpp vs py | path.npz | ms | x.xx | x.xx | pass/fail |
| YYYY-MM-DD | S4 side | cpp vs py | path.npz | ms | x.xx | x.xx | pass/fail |
