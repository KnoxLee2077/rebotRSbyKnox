# AGENTS.md — rebotRS 协作规则

## 0. 仓库状态（2026-12-01 更新，基线 `b50dbd2`）

**主开发线在 `reference/reBot-DevArm-Grasp/` 官方抓取管线镜像内。**
11-07 清盘移除的顶层自写应用层（src/rebot_rs、scripts/vision、
rs_kinematics、rs_grasp、rs_object_view、相机脚本、rs 入口、tests/）
一律 `git show backup/pre-purge-20261107:<path>` 可查、可整段找回，
**不要凭记忆重建已删模块**——先查 tag 里有没有可复用的实现。

11-07 以来的新代码长在 DevArm-Grasp 镜像里：自写模块在
`reference/reBot-DevArm-Grasp/utils/`（safe_exit、estop、
grasp_flow、teach_flow、side_session、live_ui、global_cam_bridge、
global_cam_flow、ik_candidates、ik_geometry、arm_planner、ik_plan、
ik_session、motion_trace、smooth_motion、teach_lock、visual_servo、
grasp_retry、gripper_contact、handeye_verify、base_frame_grasp、
attitude_candidates、side_gates、lift_path、touch_test、
continuous_obs、cpp_backend、rt_backend、rt_state_proxy、payload、
rs_kinematics/ 等）与 C++ 扩展 `cpp_core/_rebot_cpp_core`
（`IkPlannerCore`、`RtLoopCore`、`smooth_traj_core`、`vision_cloud_core`）；
`scripts/main.py` 已拆层瘦身至 `~1174` 行（通过 `ops` 适配器保持既有单测
monkeypatch 兼容）；离线校验在 `scripts/checks/`、标定在 `scripts/calib/`、
分析在 `scripts/analysis/`（`*_offline_check.py` 系列），离线测试在根 `tests/`。
对镜像内官方文件的本机改动全部登记在 `scripts/verify_sources.py` 的
`ALLOWED_LOCAL_MODS`，新增改动必须同步登记。

2026-11-16 清理：删除 `reference/reBot-DevArm-Grasp/Log/` 运行日志
（1.1G，从未入库）、`reference/rebot_control`、`reference/RobstrideSDK`、
`reference/dofbot_rgbd_reuse` 三个无引用参考仓库及各类缓存残留；
`archive/` 保留 dm-20261014 与 motorbridge-e2607dc 快照。

2026-11-27 现行态与防呆记忆（含台账 `docs/OPUS对话记录核对与代码状态台账-20261122.md` 与里程碑 `docs/taskbooks/20261127-02_handover_20261127_fast_grasp_and_backlog.md`）：
- **严禁误删上游快照文件**：`scripts/graspnet_camera_demo.py` 等锁定在
  `provenance/upstream-lock.json` 中（不在 `ALLOWED_LOCAL_MODS`），删掉会导致 `verify_sources.py` 失败。
- **已证伪禁区勿重加**：
  1. J1 闭环积分摩擦补偿 `tau_i` 与开环低速辅助 `fs_assist_nm` 已实测+回放双重证伪（Stribeck 负阻尼区自激），J1 粘滑统一在规划层解决（`j1_lead` + 线速度规划 + 非 top 关节空间 PTP + C++ 相移同动）；
  2. `side_observe_azimuth_blend` 必须锁死 `0`（`0.5` 会使 6 轴球腕脱离径向平面，触发 `J5/J6` 大幅耦合甩腕拧麻花）；
  3. 严禁在 `_monitor_tick` 回退 `get_positions()` 伪造 `0.0` 或豁免 `tests/test_gripper_safety.py`。
- **核心现行态**：YOLO 已切 `cuda:0`（上电前 JIT 预热 + `_LiveInferWorker` 异步双路预览）；6 轴分轴限速
  `[0.9, 0.9, 0.9, 1.5, 1.5, 1.5]`；`planner_backend` 默认 `cpp`（`IkPlannerCore` / `smooth_traj_core`），
  `rt_backend` 支持 `--rt-backend cpp`（C++ `RtLoopCore` 500 Hz 实时环 + payload 注入）；
  `--side` 默认 `reobserve`（`ready` 预规划 + `35°` 斜视 + `param_sweep` `55°~65°` +
  S6 `oneshot_plane_2d` 截面 2D 自适应 + 关节空间 PTP + 柔刹 `side_descend_*`），
  2026-11-28 起 `main.py` 默认融合启动：裸跑自动挂载 `--side` `presets.auto`
  多选 IK（top/oblique/side 统一打分）+ 双 C++ 极速链（`continuous_retarget`
  + `rt/planner=cpp` + `848x480@60 hw` + `cam-sync` + `cpp-vision`，
  `top_fast_exec` 内存开启使 top 胜者也走关节 PTP 去程与融合弧回位；
  `--log` 不再联动 `--observe-log`）；`--legacy` 逃生开关逐位回退旧纵向
  基线，`--fast` 保留为兼容标志；显式 `--side` 走 `prefer_side`；
  `direct_outbound_phase_sync` 与 `direct_return_blended_arc` 默认 `true`；
  全局相机（Insta360 Ace Pro 2）已完成鱼眼内参 + 借桥外参标定（`global_ptp=5.3 mm, rt=0.2 mm`），
  `--global-cam` 支持双路实时画面、独立 `imgsz=1280 / conf=0.25` 推理与 `B` 键借桥重标。
  **2026-12-01 硬件与手眼校准基线（详见 `docs/taskbooks/20261201-03_handover_20261201_joints_handeye_calib.md`）**：
  `J3/J4/J5` 已通过 SDO `0x7019` 重设机械零点并调用 `store_parameters()` 写入 Flash，同步 `config/rs_lift_path.json` `rest`（`[-0.20°, -2.30°, +0.71°]`）；夹爪 `J7` 全开 `5.30 rad`（`robot.gripper.rs.angle_open=5.408`）；腕部手眼 `config/calibration/orbbec_gemini2/hand_eye.npz` 已基于 `132257`（`--sdk-distortion` 25 内点 + 深度桌面平面）更新为 `ARUCO+DEPTH_PLANE_J5_ZERO`（`t=[-102.32,+4.61,+106.04] mm`，`144250` 桌面倾角 `0.36°/0.15°`、桌中方块 `3.97 mm`），`default.yaml` 保持零软件补偿；全局相机 `insta360/bridge_extrinsics.npz` 仍为 `2026-11-27` 旧基准，启用 `--global-cam` 前需按 `B` 键重借桥；已修复 `145514` 远距抓后直上不可达卡死（`_feasible_lift6d` `allow_pullback=True` + 冻结 `HELD LOW` 提示）。
  **未开启/未标定项**：`camera_bracket` 碰撞包络、`jaw_margin_m` 仍未开启/未标定；遗留 `P1~P5` 见 `20261127-02`。

## 1. 复用优先（硬性要求）

- **先查再写**：先查 `reference/`（官方实现，只读真源 + 已登记的
  `ALLOWED_LOCAL_MODS`）、`scripts/`、`tools/`、`docs/`；
  再查 `git show backup/pre-purge-20261107` 里的自写历史
  （`SafeGravityCompensation` 四道护栏、`RouteController`、
  `vision/` 全套分割测量、`rs_kinematics` 离线 IK/碰撞评估都在里面）。
- **改，不要复制**：在原函数或原常量上扩展；提取共享函数时原入口继续可用。
- **参数沿用已有常量**：`config/rebotarm_rs.yaml` 的
  `gravity_compensation.profiles`、`config/rs_lift_path.json` 的折叠/观察位，
  以及 tag 里 `route_latch.POSE_GAINS`/`HOLD_KP` 的实测增益。不另编数字。
- **交付说明必须列出复用了什么**：文件、函数或常量、行号，以及改了什么。

## 2. 关键资产索引

| 资产 | 位置 |
|---|---|
| 官方柔顺重力补偿 | `reference/reBotArm_control_py/reBotArm_control_py/controllers/gravity_compensation.py` + `example/9_*/10_*` |
| 官方位姿控制 | `controllers/rebotarm_endpose_controller.py`（`RebotArmEndPose`） |
| 官方动力学/模型 | `dynamics/inverse_dynamics.py`（`compute_generalized_gravity`）、`kinematics/robot_model.py` |
| RS 硬件配置 | `reference/reBotArm_control_py/config/rebotarm.yaml` → `rebotarm_rs.yaml`（与 `config/rebotarm_rs.yaml` 同） |
| 视觉抓取管线 | `reference/reBot-DevArm-Grasp/`（YOLOE `object_detection.py`、`ordinary_grasp_pipeline.py`、`scripts/main.py`、双相机标定与抓取编排） |
| C++ 核心双引擎与视觉加速 | `reference/reBot-DevArm-Grasp/cpp_core/include/{common,planning,stream,teleop,rt,perception}/` + `cpp_core/src/bindings/bindings_*.cpp`（`planPhaseSyncPtp`、`planBlendedLiftReturn`、`planC2Retarget`、`RtLoopCore`、`TeleopCore`、`vision_cloud_core`、`spatial_3d_core`、`geometry_3d_core`；目录对照见 `cpp_core/README.md`） |
| 上游完整性校验 | `scripts/verify_sources.py` + `provenance/upstream-lock.json`（`ALLOWED_LOCAL_MODS` 登记本机适配） |
| 任务书与交接总台账 | `docs/taskbooks/README.md`（按 `YYYYMMDD-NN_task_<topic>.md` 统一归档所有任务书与交接记录） |
| 架构分层与目录规范 | `docs/ARCHITECTURE.md`（L0~L5 分层、C++ 准入六条、后端开关矩阵；`tests/test_layering.py` 门禁） |
| 数据集与计划总目录 | `/mnt/rebot/datasets/`（`grasp_episodes/`、`teleop_plans/`、`lerobot_v3/`、`checkpoints/`；勿占 Linux `/` 系统盘） |
| 总线/挂载 | `scripts/can_up_linux.sh`、`tools/rebot-automount/`、`tools/check_env.py` |
| 已知隐患 | 官方 `JointGroup.get_positions()` 无反馈回退 `0.0`、`GravityCompensation.start()` 有 `disable_all()` 断电窗口——真机护栏参考 `backup/pre-purge-20261107` 的 `src/rebot_rs/gravity_comp.py` |

## 3. 验证

本机专用解释器与 Git 路径（系统裸 `python3` 无 `numpy`/依赖，勿误用）：
- Python：`/home/knox/miniforge3/envs/rebot/bin/python`
- Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **GitHub 远端自动推送（`KnoxLee2077/rebotRSbyKnox`）**：本机已配置 `credential.helper=store`，单仓 Fine-grained PAT 已持久化保存在 `~/.git-credentials`（`600` 权限，**严禁任何 Agent 读取、打印或外泄该文件内容**）。完成提交需同步远端或用户要求推送时，由 Agent 直接执行带超时的非交互推送（**严禁触碰或强推 `origin/main`**），不要假设缺少凭证而推给用户：
  ```bash
  timeout 45 env GIT_TERMINAL_PROMPT=0 /home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS push origin feat/cpp-rt-core
  ```
  若返回 `124` 或 `502`（代理隧道连 `github.com:443` 超时，并非缺凭证），如实汇报错误即可，勿无超时挂等或绕过代理。

```bash
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py            # 环境/挂载/设备自检
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py     # 10 个上游快照逐字节校验（退出码 0）
```

新写的功能必须带离线测试（假电机或合成数据），测试通过才交付。

## 4. 安全底线（电机相关）

- 详见 `docs/运动保护-20261025.md`。
- 重力关节（2、3、5 号）禁止用 kp=0 的纯阻尼做保持。
- 不要靠加大 kd 制造阻尼感：固件速度回读比例不准，kd 大了会抖。
- 软件保持不等于硬件急停，独立支撑必须在位。
- 反馈丢失/超时时**禁止回退 0.0 位姿指令**——保持最后有效构型。
- 半空中**禁止断电使能/失能切换**——先刚性保持，回到折叠支撑位再渐松。
- 新的运动行为先离线测试，再在有支撑的条件下逐个关节实机验证。

## 5. 本仓任务书编写规范（针对本地代码）

在本仓定稿任何**任务书**（统一简称“任务书”，不用“SWE”字样；新文件命名 `docs/taskbooks/YYYYMMDD-NN_task_<topic>.md`）前，必须逐项核验以下五条本地代码硬约束：

1. **C++ vs Python 边界前置裁决**：
   - 先实读 `cpp_core/include/{common,planning,stream,teleop,rt,perception}/` 与 `cpp_core/src/bindings/bindings_*.cpp`（目录拓扑与有向无环依赖见 `cpp_core/README.md` 与 `tests/test_cpp_layering.py`），盘点能否**零改动直接复用**现有三大 C++ 能力：`IkPlannerCore`（`planPhaseSyncPtp`、`planBlendedLiftReturn` 支持任意 `T_goal`、`planC2Retarget`、批量 IK/间隙）、`RtLoopCore`（500 Hz 环 + `QMeasRing` + 摩擦/惯性/payload）、`vision_cloud_core`（点云/桌面 Z/SVD）；
   - 拟新增 C++ 必须逐条满足 `docs/ARCHITECTURE.md` §3「C++ 准入六条」（实测热点 `≥10 ms` 或 `500 Hz` 环内、接口稳定、保留 `<1e-9/1e-12` Python 对拍基准、默认关闭且上电前 fail-closed）；L3/L4 状态机、路由、策略编排与轻量几何一律写 Python。
2. **L0~L5 架构分层与登记三件套必填**：
   - 明确每个新增/修改模块的所属层级（L0~L5），确保 `layer(dst) <= layer(src)`，**严禁新增 `tests/test_layering.py::FROZEN_EXCEPTIONS`**；
   - 新增 `utils/*.py` 必须同步登记 `docs/ARCHITECTURE.md` 与 `tests/test_layering.py::LAYER_MODULES`；新增离线脚本放 `scripts/{analysis,calib,checks}/` 并登记 `scripts/README.md` 与 `tests/test_scripts_layout.py`；修改白名单上游文件须在 `scripts/verify_sources.py::ALLOWED_LOCAL_MODS` 补齐变更注释。
3. **默认开关关闭、词表隔离与测试契约保护**：
   - 新特性在 `config/default.yaml` 中默认 `enabled: false`（通过显式 CLI 参数开启），不改既有生产参数，也不污染默认 `yolo.custom_classes`（动态词表仅在对应模式开启时内存合并）；
   - 保留既有函数返回契约与 `scripts/main.py` 的 `ops` 透传模式（新增参数一律提供向后兼容默认值）；非法配置或互斥 CLI 组合（如与 `--stop`/`--teach`/`--IK`/`--no-estop` 冲突）必须在上电前 `exit 2` / `ValueError` fail-closed。
4. **物理护栏与电机安全必写项**：
   - 凡涉及近桌/容器动作的任务书，必须复用 `utils/base_frame_grasp.py` 的 `fingertip_floor_drop_m` 与 `palm_housing_floor_drop_m` 计算底板硬下界，并显式约束倾角/净空以保护未开启碰撞包络的 `camera_bracket` 与未标定的 `jaw_margin_m`；
   - 每段运动接入 `EStopAbort` + `_estop_ctx` + `_trace_mark`，明确写死“规划/IK/下放失败绝不半空松爪，携物安全退回 `ready` 或原地刚性保持”。
5. **本仓标准验收门禁组合（任务书 §三必备）**：
   - 离线必跑：`py_compile` 改动文件 → `unittest tests/test_layering.py tests/test_scripts_layout.py` → `scripts/verify_sources.py`（退出码 `0`）→ 定向 `pytest`（含新增单测 + `tests/test_gripper_safety.py` + 受影响回归套件）→ 全量 `pytest tests/`；若为 0 C++ 改动单，附 `git diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/` 为空断言；
   - 涉及运动控制的任务书须附 `Stage A → B → C` 有支撑真机渐进灰度表及交付复用清单表。

## 6. 审计/体检大输出存档约定（2026-11-30 起）

- 大段代码、完整 `git diff`、原始日志/JSON 报告、配置全文、grep 命中清单等审计素材**不再贴到对话里**，统一写入 `/mnt/rebot/rebotRS/audit-dumps/*.md`（可随时整目录清理，文件名建议 `YYYYMMDD-NN_<topic>_audit.md`），回复中只给文件路径与关键结论索引。

## 7. 数据集与大文件存储约定（2026-12-08 起，硬性要求）

- **严禁占用 Linux 系统盘 `/`（如 `/home/knox/...`）存放数据集或大包**：所有采集样本、导出的训练数据集、采集计划、评测产物与归档大包，一律存放在挂载数据盘 **`/mnt/rebot/datasets/`** 下（预训练模型缓存放 `/mnt/rebot/vla_cache/`）：
  - 原始抓取 / 遥操作样本：`/mnt/rebot/datasets/grasp_episodes/`（与 `config/default.yaml` 默认 `dataset_log.root_dir: "../../../datasets/grasp_episodes"` 对齐；运行 `tools/teleop_collect.py` 时**不要传 `--workspace-dir /home/knox/...`**）；
  - 遥操作采集计划表：`/mnt/rebot/datasets/teleop_plans/`（如 `plan_80_two_round.json`）；
  - LeRobot v3 导出集 / 训练权重 / 离线评测：`/mnt/rebot/datasets/{lerobot_v3,checkpoints,eval_logs}/`；
  - 归档提示：`/mnt/rebot` 为 `ntfs3` 分区，冷归档数万个零散帧文件时优先顺序打包为单个 `.tar` 存放在 `/mnt/rebot/datasets/` 下以防 MFT 碎片。

## 8. 原生 500 Hz 目标流/遥操作核边界（20261208-02）

- `cpp_core` 内目标流核必须目标源无关：leader→follower、关节目标、`hand_servo`、SmolVLA 共用同一 `SafetyGateCore + OnlineC2Tracker`；目标源适配只负责把异步采样写入原子槽。
- C++ 500 Hz 主环正常路径禁止堆分配、GIL、阻塞 mutex 与未限界同步；自碰撞检查在独立低频线程执行，RT 线程只读取最新原子 hit 位。初始未完成首轮碰撞检查时必须保持 fail-closed，不得当作安全。
- `teleop_native` 是 L2 薄接口；配置唯一真源仍由入口层 `parse_teleop_config` 与 `JointMapCalibration.load` 解析后扁平化注入。C++ 不内置第二套业务默认值，缺项/NaN 必须上电前 fail-closed。
- `--teleop-backend` 默认保持 `python`；`cpp` 只能显式选择，初始化或扩展能力缺失时不得静默回退 Python。
