# 任务书 20261204-01（Rev.1）：SmolVLA 软件地基建设（统一契约推理微服、连续多点混合编排、失败恢复、训练封装与消融评测）

> **Rev.1 修订摘要（2026-12-04，吸收交叉复核全部 17 项修订）**：
> - **4 项验收/真机防跑偏核心修复**：① 核实 `/mnt/rebot/datasets/grasp_episodes/20261202/` 仅含 4 条无连续帧 `grasp` 与 4 条 `place_teach`（52~91 帧），将 `Stage 0` `--replay-episode` 验收口径锁定为“链路联通与延迟/护栏逻辑冒烟”，并补 Pre-A 采数路径；② 推理执行由“单点五次一走一停”升级为 **H=8 连续 30 Hz 多点轨迹**（`eval_state_at(t_swap)` 衔接 + 内部节点差分非零速 + 仅段末减速归零 + 整段校验 + `schedule_swap`），与 `next_grid_q_cmd_at_t_plus_1_over_fps` 严丝合缝且避开 J1 粘滑区；③ 单步限幅改为由 `max_joint_vel × vel_scale / control_hz` 推导（约 `0.0155~0.0259 rad`），且**超限整块拒绝并计数**（禁止静默钳位掩盖模型异常）；④ 封堵 `lerobot 0.6.2` `factory.py` 加载 `smolvla_base` 时 `if not cfg.input_features:` 不覆盖 6D `observation.state` 的坑，强制断言保存的 `config.json` state 维度为 `7` 并在 `train_contract.json` 记录实际生效特征。
> - **8 项工程细节补齐**：① `J7` 滑脱改动态相对阈值 `min(0.25, 0.6 × (anchor − target))`，旧 `HOLDING`（最大合拢 ~0.06 rad）显式返回 `supported=False`；② 进入 Stage 2 C++ 抬升后立即停止写夹爪并冻结 `target`；③ 补阻抗模式 post-close 空抓判据（近硬止挡且 `pos − target < hold_err_rad`）；④ 局部回退由 C++ 规划（IK + 走廊审计）退至可达观测位，重检后再由 C++ 飞至**标准交接位**重交给 VLA（杜绝 OOD 重试与越界）；⑤ 热保护优先读取 `motorbridge.MotorState.t_mos / t_rotor` 硬件实测温度，计时仅作无温度字段兜底；⑥ 明确 VLA 段与 YOLOE 分时互斥的显存/延迟预算（并发监控仅可选 `<=2 Hz`、超时 `>200 ms` 判 fault）；⑦ `border_fingerprint` 默认 `warn_only`，并列明相机曝光/白平衡锁定与本机阈值标定前置步骤；⑧ `T5` 正式训练默认开启光度增强并关闭 `affine`（`tfs.affine.weight=0.0`）。
> - **5 项精确更正**：① 训练拆 `local_smoke (bs=2)` 与 `colab_train (bs=8)` 两档，强制同步 `scheduler_decay_steps=steps`；② 重定义合规 `G1~G4` 消融组（全组保留限位/限速/底板硬底线）；③ McNemar 报告补足 `discordant_pairs < 6` 时的 `underpowered_descriptive_only` 标注与 30~40 对推荐样本量；④ §0.4 内联摘录所引用全部安全/评测条款（不依赖外部目录即可复核）；⑤ `smolvla_server.py --checkpoint` 原生解析 `checkpoints/<step>/pretrained_model` 目录结构。

> **定位与承接关系**：本任务书承接并修订尚未落代码的 [20261202-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261202-01_task_smolvla_hybrid_avoidance_and_recovery.md)（历史文件原位保留不重命名），**严格对齐已落地并离线全绿的 [20261202-02](file:///mnt/rebot/rebotRS/docs/taskbooks/20261202-02_task_dataset_stream_and_lerobot_v3_export.md) 与 [20261203-01](file:///mnt/rebot/rebotRS/docs/taskbooks/20261203-01_task_teleop_vla_data_pipeline.md)**。主臂到货前 100% 离线可构建、可单测、可在本机 RTX 4060 跑通全软件闭环。

---

## 0. 前置信息、架构裁决与硬红线

### 0.1 基本信息与本机环境基线

| 项 | 值 |
|---|---|
| 任务书编号 | `20261204-01`（Rev.1） |
| 仓库根路径 | `/mnt/rebot/rebotRS` |
| 主开发目录 | `/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp` |
| Git 基线 Commit | `68f24f7`（含工作区已验改全绿的 `20261202-02`、`20261202-03` 与 `20261203-01`） |
| 主控强制 Python 解释器 | `/home/knox/miniforge3/envs/rebot/bin/python`（实测 `cv2 4.10.0`、`numpy 2.5.4`、`pinocchio 4.1.0`、`motorbridge`、`motorbridge_smart_servo`、`_rebot_cpp_core`，**严禁装 `lerobot`/`torch`**） |
| 隔离 VLA Python 解释器 | `/home/knox/miniforge3/envs/rebot-vla/bin/python`（实测 `torch 2.11.0+cu130`、`lerobot 0.6.2`、`transformers`、`cv2 4.13.0`、`numpy 2.2.6`；提供 `/home/knox/miniforge3/envs/rebot-vla/bin/lerobot-train`） |
| VLA 模型缓存与本机样本 | `HF_HOME=/mnt/rebot/vla_cache/hf`（已缓存 `lerobot/smolvla_base` 与 `SmolVLM2-500M-Video-Instruct`）；`/mnt/rebot/datasets/grasp_episodes/20261202/` 含 4 条 `place_teach`（52~91 帧连续流）与 4 条无连续帧 `grasp` |
| 强制 Git 命令 | `/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS` |
| 协作与架构规范 | [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md)、[ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)、[台账 README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)、[20261203-01 任务书](file:///mnt/rebot/rebotRS/docs/taskbooks/20261203-01_task_teleop_vla_data_pipeline.md) |

### 0.2 架构与语言边界裁决（零新增 C++/Rust + 零修改 `scripts/main.py` + 连续轨迹契约统一）

1. **进程与环境隔离裁决**：
   - 推理微服 `tools/smolvla_server.py` 与微调封装 `tools/train_smolvla.py` 均运行于 `rebot-vla`，仅绑定 `127.0.0.1` 回环（对齐 [http_ui_base.py#L15-L45](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/http_ui_base.py#L15-L45)），彻底隔离 PyTorch/Tokenizer 对 500 Hz 控制环的 GIL 争抢；
   - 主控 `rebot` 环境与 `tools/smolvla_live.py`、`utils/smolvla_client.py`、`utils/smolvla_hybrid_flow.py` 走 AST 门禁禁止 `import lerobot / torch / transformers`。
2. **核心流程、时间语义与夹爪同构裁决**：
   - **默认分工锁定 `handoff_grasp`**（与 `20261203-01` 采集契约一致）：`C++` 飞至交接位（物体上方 `10~15 cm`）→ **`SmolVLA` 接管近距 7D 关节 + 限矩阻抗闭爪** → `C++` 接管抬升与放置（进入 Stage 2 立即冻结夹爪目标）；保留 `--episode-scope full_episode` 供对照。
   - **连续多点轨迹时间语义锁定**：严格匹配 [export_lerobot_dataset.py#L556,L1061](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L556) `action_semantics="next_grid_q_cmd_at_t_plus_1_over_fps"`（`30 Hz`）——推理端每次取集成后的未来 `H_exec=8` 个等间隔点，从 [rt_backend.py#L112](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L112) `eval_state_at(t_swap)` 连续衔接，内部节点以差分保持非零速、仅段末减速归零，经整段安全校验后由 [rt_backend.py#L117](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L117) `schedule_swap` 原子换段，避免单点一走一停与 J1 粘滑。
   - **独立入口零触碰 `scripts/main.py`**：沿用 `tools/hand_servo_live.py` 与 `tools/teleop_collect.py` 范式，新增独立 L5 入口 `tools/smolvla_live.py`，不触碰 `scripts/main.py`。
3. **零改动 C++ / Rust 内核裁决**：
   - 本单**零修改 `cpp_core/` 与 `rust_core/`**（执行前后 `sha256sum` 与 `git diff --stat` 为空作为硬门禁），完全符合 [ARCHITECTURE.md §3/§3b](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md#L55-L86)：直接零改复用 `IkPlannerCore`（`check_points_batch`、`solveIkChecked`、`planPhaseSyncPtp`、`planBlendedLiftReturn`）、`RtLoopCore`（500 Hz 环 + `RtMotionTrace` + `eval_state_at` + `schedule_swap`）与 Rust 支撑的 [corridor_audit.py#L74,L541](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L74)。
4. **L0~L5 架构分层与登记三件套**：

| 文件 | 变更类型 | 架构层级 | 必须同步登记项 |
|---|---|---|---|
| `config/default.yaml` | 尾部追加 `smolvla_hybrid:` | L0（白名单上游） | 补齐 [verify_sources.py#L287](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L287) 注释；保持 `enabled: false` |
| `drivers/robot/grasp_driver.py` | 最小只读扩展 | L2（白名单上游） | 补齐 [verify_sources.py#L748](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L748) 注释；不改 MIT 控制律 |
| `utils/smolvla_client.py` | **新增** | L3 | 登记 `docs/ARCHITECTURE.md` L3 + `tests/test_layering.py::LAYER_MODULES[3]` |
| `utils/smolvla_hybrid_flow.py` | **新增** | L4 | 登记 `docs/ARCHITECTURE.md` L4 + `tests/test_layering.py::LAYER_MODULES[4]` |
| `scripts/analysis/smolvla_ablation_report.py` | **新增** | L5 (`ANALYSIS`) | 登记 `scripts/README.md` + `tests/test_scripts_layout.py::ANALYSIS`（`20→21`） |
| `tools/smolvla_server.py` | **新增** | L5 (`tools/`, `rebot-vla`) | 独立微服务，仅绑 `127.0.0.1` |
| `tools/train_smolvla.py` | **新增** | L5 (`tools/`, `rebot-vla`) | 两档微调封装，防 `val_holdout` 泄漏 |
| `tools/smolvla_live.py` | **新增** | L5 (`tools/`, `rebot`) | AST 门禁禁止 `import lerobot` |
| `tests/test_smolvla_foundation.py` | **新增** | L5 (`tests/`) | 纯离线零真机/零 GPU 必过单测 |

### 0.3 严禁触碰清单、物理安全底线与默认回退边界

- **⛔ 严禁触碰**：`cpp_core/**`、`rust_core/**`、`scripts/main.py`、`drivers/camera/orbbec_gemini2.py`、`utils/camera_utils.py`、`utils/estop.py`（直接复用已交付 `recovery_mode="hold_only"`）、`utils/safe_exit.py`、`utils/teach_lock.py`、`utils/vlm_flow.py`、`tests/test_gripper_safety.py`、`tests/test_layering.py::FROZEN_EXCEPTIONS`（严禁新增例外）、所有上游锁定快照，以及 `config/default.yaml` 既有 `yolo.custom_classes` / 抓取 / 放置 / 遥操作生产参数。
- **⛔ 电机安全、未标定包络与拒批铁律**：
  - `camera_bracket` 碰撞包络与 `jaw_margin_m` 仍未开启/未标定：**SmolVLA 绝不允许直接下发未经校验的指令**；整段 `H` 点连续轨迹必须全部通过：逐轴速率/步幅硬检（**超限整块拒绝，绝不静默钳位**）→ 底板硬下界（[base_frame_grasp.py#L1032-L1047](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/base_frame_grasp.py#L1032-L1047) `fingertip_floor_drop_m` + `palm_housing_floor_drop_m` + `floor_extra_margin_m=0.04`）→ 相机高度（[camera_utils.py#L49](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/camera_utils.py#L49) `compose_cam_to_base_transform`）与倾角 `<= 75°` → 三态体素走廊（`audit_trajectory_corridor`）→ C++ `IkPlannerCore.check_points_batch(Q)` 整段间隙 → 低频 `ArmPlanner._collision_check_q` 自碰；
  - 严禁恢复 `tau_i` / `fs_assist_nm` 或改 `side_observe_azimuth_blend != 0`；反馈缺失绝不合成 `0.0`；半空严禁断电或释放持物；
  - 热保护优先基于电机实时反馈 `t_mos`（`warn_c=60°C`, `critical_c=72°C`）与 `t_rotor`，触发严重热告警时绝不半空断矩松爪，而是中止任务并携物经 [safe_exit.py#L1209](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L1209) 折叠落座后再释放。
- **⛔ 默认关闭与上电前 fail-closed**：
  - `config/default.yaml` 新增 `smolvla_hybrid.enabled: false`，未运行 `tools/smolvla_live.py` 时全仓运行路径逐位不变；
  - `tools/smolvla_live.py --live` 与 `--no-estop` / `--replay-episode` / `--selftest` 互斥；或 `estop.enabled == false`、`robot.rest_settle.allow_unfolded_poweroff == True`、`can0` 未 UP、`RtMotionTrace` 未开启、微服 `/health` 不可达、`action_dim != 7`、`state_dim != 7`、或预处理契约（尺寸/裁剪/ROI）不一致时，**上电前 `exit 2` fail-closed**；
  - 运行时每段运动接入 `EStop(recovery_mode="hold_only")` + `EStopAbort` + `_trace_mark`。

### 0.4 所引用安全与评测条款内联摘录（自包含复核基准）

为保证不依赖本机 Antigravity 私有目录（`/home/knox/.gemini/config/plugins/robotics/`）也能独立审阅复核，将本任务书吸收的 5 条核心条款摘录如下：
1. **心跳隔离与落座退场（源自 `physical_robot_safety` §2–§3）**：禁止在电机控制主进程执行多秒阻塞推理或视频编码；退出脚本或异常中止时，携物须先清除障碍并沿安全路径落座支撑位后再松爪断电。
2. **热保护原则（源自 `physical_robot_safety` §4）**：避免夹爪或关节长时间顶住刚性止挡持续输出保持力矩导致单电机过热拉垮整条总线；本仓优先采集 RS 电机实时 `MotorState.t_mos` / `t_rotor` 告警并引导安全落座释放。
3. **双阶段抓取核验（源自 `pick-and-place` §3）**：抓取必须经过 **post-close（闭爪后）** 与 **post-lift（抬升后）** 两次独立确认，任一失败立即中止转入重试，绝不携空爪或已滑脱状态继续转移。
4. **触边丢目标不外推（源自 `visual-servoing` §4）**：当目标丢失或轮廓触碰画面边缘时，禁止沿用/外推上一帧坐标，应由安全规划回退扩大视野并重新检测定位。
5. **T4 故障门禁与安全一票否决（源自 `sim2real-gauntlet` & `sim2real-iteration`）**：对相机帧冻结/时间戳重打标停滞（`camera_freeze`）与夹爪无响应（`dead_gripper`）输出结构化 `{"status": "abort", "fault": "<fault>"}` 且无故障时 `spurious_abort == 0`；消融对比采用成对对照，存在碰撞、超力矩、碰倒旁观物或释放未静置时直接一票否决该把成功。

---

## 一、现状痛点与实测量化依据

| 编号 | 现状 / 痛点 | 源码或实测量化依据 | 对应任务 |
|---|---|---|---|
| **P1** | 🔴 `20261202-01`（粗趋近+末端增量+单点五次）与已落地的 `20261203-01`（`handoff_grasp`+30 Hz `next_grid_q_cmd`+`_STATE_TELEOP_IMPEDANCE`）时间语义与分工脱节 | [export_lerobot_dataset.py#L556,L974-L999](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/export_lerobot_dataset.py#L974-L999) 锁定 30 Hz `7D` 连续网格标签；[rt_backend.py#L112-L125](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L112-L125) 原生支持 `eval_state_at` + `schedule_swap` 多点连续流 | **T1, T2, T4** |
| **P2** | 🔴 `lerobot 0.6.2` 加载 `smolvla_base` 存在双陷阱：`camera1..3` 键映射 + `factory.py` `if not cfg.input_features:` 不自动覆盖已声明的 6D `observation.state` | 实读 `lerobot/policies/factory.py` `make_policy`（`output_features` 必覆盖，`input_features` 仅为空时覆盖）与本地 `smolvla_base/config.json`（含 `state: [6]`, `camera1..3`, `push_to_hub: true`）；`ImageTransformsConfig` 含 6 变换键（含 `affine`） | **T1, T2, T5** |
| **P3** | 🔴 单步步幅限值若硬编码 `0.12 rad`（30 Hz = `3.6 rad/s`）远超分轴限速 `[0.9,0.9,0.9,1.5,1.5,1.5]`，且静默钳位会掩盖模型输出异常 | 30 Hz 下 `vel_scale=0.45` 物理极限步长仅 `0.0135~0.0225 rad`；超限必须整块拒绝计数而非悄悄改写动作 | **T2, T4** |
| **P4** | 🔴 `grasp_driver.py` 缺阻抗模式动态滑脱判据、空抓判据与 `t_mos` 硬件温监 | [grasp_driver.py#L1509](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1509) 每拍已取 `st = _gripper_motor.get_state()`，`motorbridge.MotorState` 原生含 `t_mos`/`t_rotor`；阻抗持物 `err = pos - target > 0.15`，固定 `0.25 rad` 会漏检；旧 `HOLDING`（`kp=5, 0.3 N·m`）掉落仅合拢 `~0.06 rad` | **T3, T4** |
| **P5** | 🟡 本地 `20261202/` 8 条数据不含 `handoff_grasp` 连续段，且论文消融缺合规 `G1~G4` 定义与检验力提示 | 实查 `/mnt/rebot/datasets/grasp_episodes/20261202/`：4 条 `grasp` `demo_traj_n=0`，4 条 `place_teach` `demo_traj_n=52..91`（仅放置示教）；`15~20` 对样本 McNemar 易因不一致对 `<6` 检验力不足 | **T4, T5, T6** |

```text
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ 隔离进程 rebot-vla (torch 2.11 + lerobot 0.6.2, GPU ~960 MiB bfloat16 autocast)         │
  │  • tools/train_smolvla.py  : local_smoke(bs=2) / colab_train(bs=8), 拒 val_holdout,     │
  │                              修补 7D input_features + rename_map + empty_cameras +      │
  │                              光度增强关 affine + scheduler_decay_steps=steps            │
  │                              → 落盘 train_contract.json (含实际生效 input/output 维度)   │
  │  • tools/smolvla_server.py : 127.0.0.1 HTTP (/health, /predict_chunk), 自动解析         │
  │                              checkpoints/<step>/pretrained_model, 强检 7D contract      │
  └───────────────────────────────────────────┬────────────────────────────────────────────┘
                                              │ HTTP/JSON (绕代理直连, 超时 fail-closed)
                                              ▼
  ┌────────────────────────────────────────────────────────────────────────────────────────┐
  │ 主控进程 rebot (tools/smolvla_live.py --selftest | --replay-episode | --live)           │
  │  [L3 utils/smolvla_client.py]                                                          │
  │    • 复用 L2 preprocess_vla_image + 契约强核对 + border_fingerprint(默认 warn_only)      │
  │    • TemporalActionEnsembler(输出未来 H=8 步连续点) + CameraFreezeMonitor(T4)            │
  │  [L4 utils/smolvla_hybrid_flow.py] (默认 handoff_grasp)                                │
  │    Stage 0: C++ 飞交接位(10~15 cm) + corridor_audit 三态体素建图                        │
  │    Stage 1: 30 Hz SmolVLA H=8 连续多点轨迹(eval_state_at 衔接, 内部非零速, 仅段末归零)    │
  │             → 逐轴物理步幅整块拒批 + 底板/相机/倾角 + 体素走廊 + C++ check_points_batch  │
  │             + 低频自碰 → RtStreamFacade.schedule_swap(500 Hz) + _STATE_TELEOP_IMPEDANCE │
  │    Stage 2: 立即冻结夹爪 target → 双阶段核验(阻抗 post-close 空抓 + post-lift J7 相对滑脱)│
  │             → 异常由 C++ 规划安全观测回退 → 分时单次 YOLOE+深度重检 → C++ 飞回标准交接位  │
  │               重交给 VLA (<=2 次) → 稳持由 C++ 接管抬升与放置                            │
  │  [L2 drivers/robot/grasp_driver.py]                                                    │
  │    • 缓存 MotorState.t_mos/t_rotor + 动态相对滑脱监测(旧 HOLDING 显式 supported=False)   │
  └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 二、分项实施规范（`T1 ~ T6`）

### `T1`：`rebot-vla` 隔离推理微服 `tools/smolvla_server.py`（`~280 行`）

- **新增文件**：`tools/smolvla_server.py`（L5，运行于 `/home/knox/miniforge3/envs/rebot-vla/bin/python`，仅绑 `127.0.0.1`）
- **具体实现**：
  1. **Checkpoint 目录自适应解析（`resolve_checkpoint_dir`）**：
     - 支持 3 种 `--checkpoint` 形态：① 直接指向 `.../checkpoints/<step>/pretrained_model`；② 指向训练输出根目录或 `checkpoints/<step>`（按 `checkpoints/last/pretrained_model` → 最大数字步数 `checkpoints/<max_step>/pretrained_model` → 当前目录含 `config.json` 顺序解析，并沿父目录自动定位 `train_contract.json`）；③ HF repo ID（如 `lerobot/smolvla_base`，仅显式传 `--allow-base-smoke` 允许，默认拒启）。
  2. **特征映射与精度护栏**：
     - 实读生效 `config.json` 与 `train_contract.json`，验证 `input_features["observation.state"]["shape"]` 与 `output_features["action"]["shape"]`（非 `--allow-base-smoke` 时必须严格均为 `[7]`，否则启动即抛 `ValueError` fail-closed）；
     - 自动将请求里的 `wrist` / `global` 图像映射到模型实际视觉键（`observation.images.wrist/global` 或 `observation.images.camera1/camera2`），按 `empty_cameras` 补齐缺失槽位，并经 `lerobot.policies.factory.make_pre_post_processors` 构建同源归一化/反归一化管线；
     - 推理全程使用 `torch.amp.autocast("cuda", dtype=torch.bfloat16)`，**严禁对模型调用 `.to(torch.bfloat16)`**。
  3. **HTTP 接口**：
     - `GET /health`：返回 `{ok, model_id, resolved_checkpoint, device, vram_allocated_mib, vram_reserved_mib, input_features, output_features, state_dim, action_dim, chunk_size, num_steps, action_semantics, contract, allow_base_smoke}`；
     - `POST /predict_chunk`：接收 `{wrist_jpeg_b64, global_jpeg_b64?, state: list[float], task: str, reset_queue?: bool}`，校验有限数与维度后返回 `{ok, actions: list[list[float]], action_dim, latency_ms, server_ts_mono}`；异常返回非 200 JSON。
  4. **`--selftest`**：覆盖 `--mock-policy` 协议/越界/目录解析单测；本机 4060 存在本地 `smolvla_base` 时可在 `--allow-base-smoke` 下验真权重单次前向与显存 `< 1500 MiB`。

---

### `T2`：L3 客户端、多步时间集成、物理步幅推导与 T4/防歪门禁（`~300 行`）

- **新增文件**：`reference/reBot-DevArm-Grasp/utils/smolvla_client.py`（L3，纯 stdlib + NumPy + cv2，**零 `torch/transformers/lerobot` 依赖**；同步登记 `docs/ARCHITECTURE.md` L3 与 `tests/test_layering.py::LAYER_MODULES[3]`）
- **扩展配置**：[config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L1190) 尾部追加 `smolvla_hybrid:` 段（同步补齐 [verify_sources.py#L287](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L287) 注释）：
  - 默认 `enabled: false`、`episode_scope: "handoff_grasp"`、`gripper_mode: "impedance"`、`action_mode: "abs_joint"`、`server_url: "http://127.0.0.1:8778"`、`timeout_s: 0.60`、`control_hz: 30.0`、`horizon_steps: 8`、`replan_steps: 4`、`ensemble_decay_m: 0.35`、`vel_scale: 0.45`、`step_vel_tol_factor: 1.15`、`max_step_grip_rad: 0.35`、`max_consecutive_rejects: 3`、`handoff_height_m: 0.12`、`retreat_obs_dist_m: 0.30`、`max_retries: 2`、`slip_drop_rad_cap: 0.25`、`slip_rel_ratio: 0.60`、`slip_min_rad: 0.06`、`empty_grasp_margin_rad: 0.12`、`thermal_mos_warn_c: 60.0`、`thermal_mos_critical_c: 72.0`、`thermal_fallback_warn_s: 20.0`、`thermal_fallback_critical_s: 45.0`、`freeze_max_repeat_frames: 6`、`freeze_max_ts_stall_s: 0.35`、`border_stale_mode: "warn_only"`（合法值 `"off" | "warn_only" | "enforce"`）、`border_stale_threshold: 18.0`、`vision_monitor_hz: 0.0`（默认 `0.0` 与 SmolVLA 分时互斥；可选 `<= 2.0`）、`vision_timeout_s: 0.20`、`wrist_size: [320, 240]`、`wrist_crop_mode: "center"`、`wrist_roi: null`、`global_size: [320, 240]`、`global_crop_mode: "roi"`、`global_roi: [0.15, 0.20, 0.85, 0.90]`、`table_z_m: 0.0`、`floor_extra_margin_m: 0.04`、`camera_min_z_m: 0.08`、`max_tilt_deg: 75.0`、`joint_margin_deg: 5.0`、`self_collision_check_hz: 10.0`。
- **核心组件**：
  1. `SmolVlaHybridConfig` + `parse_smolvla_hybrid_config(raw)` + `compute_max_step_joint_rad(max_joint_vel, vel_scale, control_hz, tol_factor)`：
     - 严格校验 `bool` / `NaN/Inf` / 越界 / 非回环 URL / 非法枚举（均抛 `ValueError` fail-closed）；
     - **逐轴单步位移硬上限物理推导**：`step_cap_i = min(max_joint_vel[i] * vel_scale / control_hz * tol_factor, max_joint_vel[i] / control_hz)`（例如 `[0.9,0.9,0.9,1.5,1.5,1.5]` 在 `vel_scale=0.45, 30 Hz, tol=1.15` 下为 `[0.0155, 0.0155, 0.0155, 0.0259, 0.0259, 0.0259] rad`），不再使用拍脑袋的 `0.12 rad`。
  2. `SmolVlaClient`：使用 `urllib.request.build_opener(urllib.request.ProxyHandler({}))` 绕代理直连；`verify_contract(cfg, *, allow_base_smoke=False)` 强核对 `state_dim == 7`、`action_dim == 7`、`action_semantics` 及 `wrist/global` 与 L2 [dataset_recorder.py#L66](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L66) `preprocess_vla_image` 参数一致；`predict_chunk` 内部直接调用 `preprocess_vla_image` 编码并校验有限数与维度。
  3. `TemporalActionEnsembler`（**多步连续输出**）：
     - 保留重叠动作块并按 $\exp(-m(t-k))$ 做指数时间集成；
     - 新增 `query_horizon(start_step_idx, horizon_steps) -> np.ndarray` 返回 `(H, 7)` 连续未来目标序列（供 `T4` 构造非零速连续轨迹），同时保留 `query_step(step_idx)` 与 `reset()`；
     - **绝不在内部静默钳位**：超幅值检查交由 `T4` `SmolVlaSafetyShield` 执行整块拒绝与告警计数。
  4. `CameraFreezeMonitor`（`T4`）：结合降采样灰度内容哈希与 [dataset_recorder.py#L47](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/dataset_recorder.py#L47) `estimate_cam_exposure_mono` 时间戳，同时检出“时间戳停滞”和“重打标帧冻结”，正常流保证 `spurious_abort == 0`。
  5. `compute_border_fingerprint(img_bgr, border_frac=0.08)` & `is_border_stale(fp_ref, fp_cur, threshold)`：默认在 `border_stale_mode="warn_only"` 下仅告警，待 Stage A 锁定相机曝光/白平衡并实测本机静置波动标定阈值后，方显式切至 `"enforce"`。

---

### `T3`：L2 `drivers/robot/grasp_driver.py` 只读 `J7` 动态滑脱、冻结目标、空抓与 `t_mos` 温监（`~185 行`）

- **改动文件**：[drivers/robot/grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1505-L1788)（同步补齐 [verify_sources.py#L748](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L748) 注释）
- **核心约束**：**不改动既有 `_STATE_POSITION / _STATE_CLOSING / _STATE_HOLDING / _STATE_TELEOP_IMPEDANCE` 的任何一行 MIT 力矩/增益输出与四道防失零护栏**，仅做最小只读扩展与目标冻结锁：
  1. **零额外 CAN I/O 缓存电机温度**：在 `_read_gripper_state_cached`（[L1509](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1509)）顺手通过 `getattr(st, "t_mos", None)` / `getattr(st, "t_rotor", None)` 缓存 `self._last_gripper_temp_c = (t_mos, t_rotor)`（对假电机无该字段时自动存 `None`）。
  2. **动态相对滑脱判据（修补固定 `0.25 rad` 漏检与旧 `HOLDING` 误用）**：
     - 在 `_STATE_TELEOP_IMPEDANCE` 首次进入 `_is_teleop_holding_locked(pos_vel_torq) == True` 时锁存 `_hold_anchor_pos = pos`、`_hold_anchor_target = target`、`_hold_started_mono = now_mono`；
     - 动态有效阈值：`eff_drop = max(slip_min_rad, min(slip_drop_rad_cap, slip_rel_ratio * max(0.0, self._open_sign * (anchor - anchor_target))))`（默认 `slip_rel_ratio=0.60, slip_drop_rad_cap=0.25, slip_min_rad=0.06`），确保无论持物 `err` 为 `0.18 rad` 还是 `0.50 rad` 都能可靠检出掉落；
     - 仅在 `_gripper_state_fresh == True` 时累加滑脱计数，连续 `>= 3` 鲜帧且持续 `>= 0.04 s` 满足缩进 `>= eff_drop` 或触及空爪硬止挡 `at_hard_stop` 置位 `_holding_slipped = True`（陈旧帧绝不更新）；
     - **旧 `_STATE_HOLDING` 显式声明不可用**：因旧 `HOLDING`（`kp=5.0, hold_torque=0.3 N·m`）掉落最多仅合拢 `~0.06 rad`，`check_holding_slip()` 在 `_STATE_HOLDING` 下显式返回 `supported=False, reason="legacy_holding_low_travel_unsupported"`（绝不误报 `slipped=False`；仅在真正触及 `at_hard_stop` 时仍报告 `at_hard_stop=True`）。
  3. **阻抗模式空抓只读判定 & Stage 2 目标冻结锁**：
     - 新增只读 `check_teleop_empty_grasp(self, *, empty_margin_rad: float = 0.12) -> dict[str, Any]`：当 `_state == _STATE_TELEOP_IMPEDANCE`、反馈鲜且 `self._open_sign * (pos - self._hard_stop_angle) <= empty_margin_rad` 且 `self._open_sign * (pos - target) < self._teleop_hold_err_rad`（连续 `>= 3` 鲜帧），返回 `empty_grasp=True`；
     - 新增 `freeze_teleop_gripper_target(self, frozen: bool = True) -> Optional[float]`：Stage 2 交回 C++ 抬升前锁死 `_teleop_target_frozen = True`，锁定后 `set_gripper_teleop_angle_async` 直接返回 `None` 拒绝任何残余 VLA 写回（直至显式解冻或 `open_gripper` 落座释放）。
  4. **硬件温度优先热保护状态查询**：
     - `get_holding_thermal_status(self, *, warn_c: float = 60.0, critical_c: float = 72.0, fallback_warn_s: float = 20.0, fallback_critical_s: float = 45.0) -> dict[str, Any]`：优先用缓存的 `t_mos`（与 `t_rotor`）判定 `level: "ok" | "warn" | "critical"`（`source="t_mos"`）；仅当硬件温度不可用时才降级使用持物时长兜底（`source="duration_fallback"`），返回 `{holding, level, source, t_mos_c, t_rotor_c, hold_duration_s}`。

---

### `T4`：L4 连续多点混合执行、C++ 观测回退重交接与 L5 独立入口（`~420 行`）

- **新增文件**：
  - L4 `reference/reBot-DevArm-Grasp/utils/smolvla_hybrid_flow.py`（登记 `docs/ARCHITECTURE.md` L4 与 `tests/test_layering.py::LAYER_MODULES[4]`）
  - L5 `tools/smolvla_live.py`（独立运行入口，AST 门禁禁止 `import lerobot`，**零改动 `scripts/main.py`**）
- **具体设计**：
  1. **连续 `H` 步轨迹构建器 `build_vla_horizon_trajectory(...)`（修复时间语义跑偏）**：
     - 每次取 `TemporalActionEnsembler.query_horizon(step_idx, H_exec)` 产出的连续 `H` 个 `30 Hz` 关节目标 `[q_{k+1}, ..., q_{k+H}]`；
     - 从 [rt_backend.py#L112](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L112) `stream.eval_state_at(t_swap)` 获取衔接起点 `(q0, qd0, qdd0)`（流空闲时取 `(q_cur, 0, 0)`）；
     - 构造时间戳 `t_knots = [0, 1/30, ..., H/30]`，内部节点速度用中心差分（保持连续非零速，不每步停顿），**仅在 `t_H` 末端节点将速度与加速度平滑收敛至 `0`**（正常情况由下一次 `replan_steps=4` 提前 `schedule_swap` 接续，绝不落入 J1 粘滑；若推理超时则沿段末平稳刹停）；
     - 按 `dt_stream=0.01 s` 采样输出连续 `(Q, V, A)`（保持 $C^1/C^2$ 连续）。
  2. **五重安全护栏与整块拒批 `SmolVlaSafetyShield`**：
     - 对整段 `(Q, V, A)` 与逐帧夹爪序列依次执行：
       1. **逐轴步幅/速率硬门禁（超限整块拒绝）**：校验每相邻步 `|Δq_i| <= step_cap_i` 且 `max(|V_i|) <= max_joint_vel[i] * vel_scale * tol_factor` 及关节限位裕度 `joint_margin_deg`；**任一点超限立即整块拒批（`accepted=False, reason="step_vel_exceeded"`）并累加 `consecutive_rejects`，绝不静默钳位继续走**；
       2. 底板硬下界（`fingertip_floor_drop_m` + `palm_housing_floor_drop_m` + `floor_extra_margin_m`）、相机高度（`compose_cam_to_base_transform`）与倾角 `<= 75°`；
       3. 三态体素走廊防碰（[corridor_audit.py#L541](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/corridor_audit.py#L541) `audit_trajectory_corridor`）；
       4. 整段 C++ `IkPlannerCore.check_points_batch(Q)` 间隙 + 低频 `ArmPlanner._collision_check_q(q, scene=None, block_mode="none")` 自碰（复用 [teleop_bridge.py#L412-L450](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/teleop_bridge.py#L412-L450) 范式）；
       5. `T4` 硬件故障门禁：`CameraFreezeMonitor`（`camera_freeze`）+ 夹爪命令/反馈失联或卡死（`dead_gripper`）+ 可选并发视觉超时（`vision_timeout`），输出 `{"status": "abort", "fault": "<fault>"}`。
  3. **三段式状态机 `run_smolvla_hybrid_round(...)`（含 C++ 规划观测回退 → 标准交接位重试）**：
     - **Stage 0（交接位与走廊建图）**：C++ 规划飞至目标上方 `handoff_height_m=0.12 m` 标准交接位，构建静态 `PlanningTriStateGrid`；
     - **Stage 1（30 Hz SmolVLA 连续闭环精抓）**：每 `replan_steps` 请求 chunk → `build_vla_horizon_trajectory` → `SmolVlaSafetyShield` 整段校验 → [rt_backend.py#L117](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L117) `schedule_swap` 原子换段；夹爪调用 `set_gripper_teleop_angle_async`（`_STATE_TELEOP_IMPEDANCE`）；连续拒批达到 `max_consecutive_rejects (3)` 立即柔刹刚性保持并中止；
     - **Stage 2（冻结夹爪 → 双阶段核验 → C++ 观测回退至标准交接位重试 → C++ 抬升）**：
       - 一旦稳定持物判定建立，**第一时间调用 `grasp_driver.freeze_teleop_gripper_target(True)` 锁死夹爪目标**，此后绝不再向夹爪下发任何 VLA 指令；
       - 双阶段核验：**post-close** 调 `check_teleop_empty_grasp()` 查空抓；**post-lift**（C++ 抬升 `2~3 cm` 后）调 `check_holding_slip()` 查动态相对滑脱；
       - **分时视觉重检与分布内重试**：触发空抓、滑脱、触边丢目标或碰倒时，**由 C++ `IkPlannerCore`（IK + 三态体素走廊审计）规划安全回退至可达观测位（约 `d_obs=0.30 m`）** → 机械臂停稳后**分时单次**触发 YOLOE + 腕部深度重定位（与 SmolVLA 分时互斥，峰值显存 `SmolVLA ~0.96 GB + YOLOE ~1.5 GB <= 3.0 GB`；若显式开启 `vision_monitor_hz <= 2.0` 则单帧 `> 200 ms` 判 `vision_timeout` 中止）→ **由 C++ 规划飞至按新检测结果算出的标准交接位** → 重置 `TemporalActionEnsembler` 并解冻夹爪再交还 SmolVLA（最多 `max_retries=2`）；
       - 全程轮询 `get_holding_thermal_status()`：`warn` 告警、`critical` 中止并携物经 `safe_exit` 折叠落座再释放；每段接入 `EStop(recovery_mode="hold_only")` + `EStopAbort` + `_trace_mark`。
  4. **`tools/smolvla_live.py` 三模式入口**：
     - `--selftest`：纯离线假臂/假相机/Mock 微服全链路自检；
     - `--replay-episode <ep_dir>`：加载本地连续 episode（如 `20261202/` 的 4 条 `place_teach` 或 Pre-A 采数）做**链路联通与延迟/护栏拦截逻辑影子回放**（在输出 JSON 中显式标注 `replay_scope` 与是否含 `handoff_grasp` 阶段，防止误把放置段数据当作真实 VLA 指标）；
     - `--live`：上电前全检门禁（互斥检查、`estop`、`allow_unfolded_poweroff==False`、`can0`、`RtMotionTrace`、微服 `/health` 与 7D 契约核对、`border_fingerprint` 按 `border_stale_mode` 检查），任一硬门禁不通过 `exit 2` fail-closed；`finally` 携物先落座再松爪。

---

### `T5`：两档标准化微调封装 `tools/train_smolvla.py` + 论文消融统计引擎（`~320 行`）

- **新增文件**：
  - `tools/train_smolvla.py`（L5，运行于 `rebot-vla`）
  - `reference/reBot-DevArm-Grasp/scripts/analysis/smolvla_ablation_report.py`（L5，同步登记 `scripts/README.md` 与 `tests/test_scripts_layout.py::ANALYSIS` `20→21`）
- **具体实现**：
  1. `tools/train_smolvla.py`：
     - **两档显存预设**：
       - `--profile local_smoke`（本机 8 GB RTX 4060 冒烟）：`batch_size=2`、`steps=10`、`save_freq=10`、`num_workers=2`；
       - `--profile colab_train`（云卡正式训练）：`batch_size=8`、`steps=20000`、`save_freq=2000`、`num_workers=4`；
       - **强制同步调度步数**：任何 `--steps N` 均自动传入 `--policy.scheduler_decay_steps=N` 与 `--policy.scheduler_warmup_steps=min(1000, max(1, N // 10))`。
     - **抗干扰光度增强（默认开启并关闭 `affine`）**：`colab_train` 默认注入 `--dataset.image_transforms.enable=true` 与 `--dataset.image_transforms.tfs.affine.weight=0.0`（保留 `brightness/contrast/saturation/hue/sharpness` 抗光照干扰，关闭 `RandomAffine` 保空间几何；支持 `--no-image-transforms` 消融关闭）。
     - **防测试集泄漏 + 封堵 `factory.py` 6D `input_features` 覆盖坑**：
       - 读取 `<dataset-dir>/export_summary.json`，若 `split_filter == "val_holdout"` 直接抛错拒绝训练；
       - 根据 `include_global` 自动构造 `--rename_map`（`wrist→camera1`，含全局图时 `global→camera2` + `--policy.empty_cameras=1`，否则 `--policy.empty_cameras=2`）及 `--policy.push_to_hub=false`、`HF_HOME=/mnt/rebot/vla_cache/hf`；
       - **显式解决 `factory.py` `if not cfg.input_features:` 不覆盖 6D `observation.state` 的问题**：在启动 `lerobot-train` 前，先以本机 `lerobot` API 生成/派生临时 patched pretrained 配置目录（将 `observation.state` 设为 `[7]`、视觉特征对齐映射后槽位并保留原权重符号链接），或通过等效 CLI 覆写确保加载后 `cfg.input_features["observation.state"].shape == (7,)`；
       - 训练结束后**强制校验保存的 `checkpoints/<step>/pretrained_model/config.json`** 中 `input_features["observation.state"]["shape"] == [7]` 与 `output_features["action"]["shape"] == [7]`，并将**实际生效的 `input_features`/`output_features`、预处理参数、图像增强开关与 `dataset_summary_sha256`** 原子写入 `train_contract.json`。
     - `--selftest`：纯离线校验 `val_holdout` 拒训、两档参数拼装、`scheduler_decay_steps` 同步、光度增强关闭 `affine`、以及 patched 7D `input_features` 配置生成与断言逻辑。
  2. `scripts/analysis/smolvla_ablation_report.py`（合规 `G1~G4` + Paired CRN + 检验力提示）：
     - **合规 `G1~G4` 定义（全部四组均保留关节限位、分轴限速、底板硬下界与急停）**：
       - `G1_base_handoff`：基础 `handoff_grasp` SmolVLA（单步执行，无时间集成、无体素走廊、无回退重试）；
       - `G2_temporal_cont`：`G1 +` 指数时间集成与 H=8 连续多点轨迹（`schedule_swap`）；
       - `G3_corridor_shield`：`G2 +` 静态三态体素走廊 + 整段 C++ `check_points_batch` + 低频自碰；
       - `G4_full_recovery`：`G3 +` 双阶段抓持核验 + `J7` 动态相对滑脱 + C++ 观测位回退标准交接重试。
     - **安全一票否决（Safety Veto）**：存在 `collision_count > 0`、`torque_violation`、`bystander_moved`、`mid_air_drop` 或释放静置失败（`settled_ok == False`）时，`safe_pass = False`。
     - **Paired CRN + 精确 McNemar + 检验力诚实标注**：按 `(cell_id, trial_idx)` 配对，计算精确 McNemar $p$ 值与 Wilson 95% CI；推荐正式实验配对数 `30~40`；当实际 `discordant_pairs < 6` 时，显式输出 `verdict="INDISTINGUISHABLE"` + `statistical_power="underpowered_descriptive_only"`（明确提醒仅作描述性统计），存在安全退化直接 `WORSE` 否决；同步导出 `500 Hz` `q_meas / tau_meas / grip_pos` CSV 曲线；提供纯离线 `--selftest`。

---

### `T6`：纯离线全套单测 `tests/test_smolvla_foundation.py` 与变更登记三件套（`~280 行`）

- **新增文件**：`tests/test_smolvla_foundation.py`（纯离线，零真机、零 GPU、零外网依赖）
- **变更登记三件套同步**：
  - [docs/ARCHITECTURE.md](file:///mnt/rebot/rebotRS/docs/ARCHITECTURE.md)：L3 增 `smolvla_client`、L4 增 `smolvla_hybrid_flow`、§4 开关矩阵增 `smolvla_hybrid.enabled`；
  - [tests/test_layering.py](file:///mnt/rebot/rebotRS/tests/test_layering.py)：`LAYER_MODULES[3]` 增 `"smolvla_client"`、`LAYER_MODULES[4]` 增 `"smolvla_hybrid_flow"`，**`FROZEN_EXCEPTIONS` 零新增**；
  - [reference/reBot-DevArm-Grasp/scripts/README.md](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/README.md) & [tests/test_scripts_layout.py](file:///mnt/rebot/rebotRS/tests/test_scripts_layout.py)：`ANALYSIS` 增 `"smolvla_ablation_report.py"`（`20→21`）；
  - [scripts/verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py)：更新 `config/default.yaml` 与 `drivers/robot/grasp_driver.py` 注释说明 `20261204-01 Rev.1`。
- **单测必测矩阵**：
  1. 配置与启动 fail-closed：`default.yaml` `smolvla_hybrid.enabled is False`；非回环 URL / `bool` / `NaN` 抛 `ValueError`；`compute_max_step_joint_rad` 按分轴限速准确推导（`<= 0.026 rad`）；`tools/smolvla_live.py --live --no-estop`、`--live --replay-episode`、服务不可达、契约不匹配均 `exit 2`；AST 校验 `rebot` 侧零 `import lerobot/torch`；
  2. Mock 微服与目录解析：验证 `checkpoints/<step>/pretrained_model` 自动解析、绕代理直连、`/health` 6D/7D 强检、`TemporalActionEnsembler.query_horizon` 输出 `(H, 7)` 且不做静默钳位；
  3. 连续轨迹与整块拒批：验证 `build_vla_horizon_trajectory` 起点衔接 `eval_state_at`、内部节点速度非零、仅段末归零；单步超物理阈值触发**整块拒批并计数**（不修改模型动作继续走），连续 3 次拒批安全中止；
  4. `GraspDriver` 只读扩展与非侵入性：假电机桩验证 `t_mos`/`t_rotor` 缓存与温度优先告警（无温度时退计时兜底）、阻抗动态相对滑脱阈值 `min(0.25, 0.6*(anchor-target))`、旧 `HOLDING` 返回 `supported=False`、阻抗 `check_teleop_empty_grasp`、`freeze_teleop_gripper_target` 锁死后拒写，且 MIT 输出与改动前逐位一致、`tests/test_gripper_safety.py` 100% 通过；
  5. 状态机恢复与 T4/防歪门禁：注入撞桌/体素障碍/自碰均拦截；注入空抓/滑脱/碰倒验证 C++ 规划观测回退 → 分时重检 → C++ 飞回标准交接位再重试，超限绝不半空松爪；验证 `camera_freeze`/`dead_gripper`/`vision_timeout` 结构化中止且正常流 `spurious_abort == 0`；验证 `border_stale_mode="warn_only"` 不误阻断、`"enforce"` 正常拦截；
  6. `tools/train_smolvla.py`（`val_holdout` 拒训、`local_smoke`/`colab_train` 档位、`scheduler_decay_steps` 同步、光度增强关 `affine`、7D `input_features` 断言与 `train_contract.json`）与 `smolvla_ablation_report.py`（合规 `G1~G4`、Paired CRN、安全一票否决、`discordant_pairs < 6` 输出 `underpowered_descriptive_only`）。

---

## 三、验收门禁与分阶段灰度

### 3.1 离线自动化门禁（主臂到货前 100% 可执行，全部必过）

```bash
set -euo pipefail
PY=/home/knox/miniforge3/envs/rebot/bin/python
VLA_PY=/home/knox/miniforge3/envs/rebot-vla/bin/python
GIT="/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS"
ROOT=/mnt/rebot/rebotRS
DEV=$ROOT/reference/reBot-DevArm-Grasp

# 0. 记录 cpp_core / rust_core / scripts/main.py 执行前摘要（须 0 字节增量）
find "$DEV/cpp_core" "$DEV/rust_core" -type f \( -name '*.hpp' -o -name '*.cpp' -o -name '*.rs' -o -name '*.py' \) \
  | sort | xargs sha256sum > /tmp/task_20261204_01_frozen_before.sha256
sha256sum "$DEV/scripts/main.py" >> /tmp/task_20261204_01_frozen_before.sha256

# 1. 双环境语法编译校验
"$PY" -m py_compile \
  "$DEV/drivers/robot/grasp_driver.py" \
  "$DEV/utils/smolvla_client.py" \
  "$DEV/utils/smolvla_hybrid_flow.py" \
  "$DEV/scripts/analysis/smolvla_ablation_report.py" \
  "$ROOT/tools/smolvla_live.py" \
  "$ROOT/tests/test_smolvla_foundation.py"
"$VLA_PY" -m py_compile \
  "$ROOT/tools/smolvla_server.py" \
  "$ROOT/tools/train_smolvla.py"

# 2. 架构分层（零新增 FROZEN_EXCEPTIONS）、脚本布局与上游逐字节校验
"$PY" -m unittest -v "$ROOT/tests/test_layering.py" "$ROOT/tests/test_scripts_layout.py"
"$PY" "$ROOT/scripts/verify_sources.py"   # 必须 10/10 OK 且退出码 0

# 3. 双环境全套 --selftest
"$PY" "$DEV/scripts/analysis/smolvla_ablation_report.py" --selftest
"$PY" "$ROOT/tools/smolvla_live.py" --selftest
HF_HOME=/mnt/rebot/vla_cache/hf "$VLA_PY" "$ROOT/tools/smolvla_server.py" --selftest --mock-policy
HF_HOME=/mnt/rebot/vla_cache/hf "$VLA_PY" "$ROOT/tools/train_smolvla.py" --selftest

# 4. 定向核心回归 + 全量 pytest
"$PY" -m pytest -v \
  "$ROOT/tests/test_smolvla_foundation.py" \
  "$ROOT/tests/test_gripper_safety.py" \
  "$ROOT/tests/test_teleop_vla_pipeline.py" \
  "$ROOT/tests/test_dataset_stream_export.py" \
  "$ROOT/tests/test_place_path_shadow_audit.py" \
  "$ROOT/tests/test_rt_loop_core.py"
"$PY" -m pytest -q "$ROOT/tests/"

# 5. 零 C++ / 零 Rust / 零 main.py 改动硬断言
sha256sum -c --quiet /tmp/task_20261204_01_frozen_before.sha256 && echo "ZERO_FROZEN_DELTA_OK"
test -z "$($GIT diff --stat -- reference/reBot-DevArm-Grasp/cpp_core/ reference/reBot-DevArm-Grasp/rust_core/ reference/reBot-DevArm-Grasp/scripts/main.py)"
```

### 3.2 分阶段灰度路线（无主臂软件冒烟 → 相机锁定与采集 → 云端训练 → 真机灰度）

| 阶段 | 现场前提 | 启动命令 | 验收判据 |
|---|---|---|---|
| **Stage 0（主臂到货前·本机 4060 软件链路冒烟）** | 零硬件依赖；本机 8 GB RTX 4060（`local_smoke` `batch_size=2`）；可选先用 `main.py --dataset-log --dataset-stream --dataset-stream-fps 30` 录 10~20 条自动抓取补近距连续段 | ① `$VLA_PY scripts/analysis/export_lerobot_dataset.py --selftest`（或导出已有 `place_teach`/Pre-A 连续样本）；② `$VLA_PY tools/train_smolvla.py --profile local_smoke --dataset-dir <tmp_ds> --output-dir <tmp_ckpt>`；③ 终端 1 起 `$VLA_PY tools/smolvla_server.py --checkpoint <tmp_ckpt> --num-steps 5`；④ 终端 2 跑 `$PY tools/smolvla_live.py --replay-episode <ep_dir>` | ① 10 步冒烟训练不 OOM，保存的 `checkpoints/000010/pretrained_model/config.json` **强制断言 `observation.state` 与 `action` 均为 `[7]`**，落盘 `train_contract.json`；② 微服自动解析 `pretrained_model`、`/health` `vram_reserved_mib < 1500`；③ `--replay-episode` 明确标示为**链路联通冒烟**（不作为 VLA 性能指标），输出延迟与护栏明细零崩溃 |
| **Stage A（主臂到货·相机参数锁定 + 采集 + 云端训练）** | 锁定 Gemini 305 与 Insta360 Ace Pro 2 **手动曝光与白平衡**；实测静置昼夜波动标定 `border_stale_threshold`；按 `20261203-01` 完成只读标定与 80 条 `handoff_grasp` 采集 | `$VLA_PY scripts/analysis/export_lerobot_dataset.py --split train --fps 30 ...` → 云卡（Colab）跑 `$VLA_PY tools/train_smolvla.py --profile colab_train --dataset-dir <train_ds> --output-dir <ckpt_v1>`（开启光度增强、关闭 `affine`、`scheduler_decay_steps=20000`） | ① `dt_grid_img_p95_ms < 16.7 ms`、`duplicate_image_frames == 0`、`val_holdout` 零泄漏；② 产出含 `train_contract.json` 的 7D checkpoint 且实测 `input_features["observation.state"] == [7]` |
| **Stage B（有支撑慢速真机灰度）** | 独立机械支撑在位、手握 `Ctrl+Space` 急停、曝光/白平衡已锁、按 `B` 键完成 Ace Pro 2 重借桥、`vel_scale=0.35` | 终端 1：`$VLA_PY tools/smolvla_server.py --checkpoint <ckpt_v1> --num-steps 5`；终端 2：`$PY tools/smolvla_live.py --live --vel-scale 0.35 --global-cam` | ① 上电前 7D 契约/Trace 门禁全通；② H=8 连续多点轨迹经 `schedule_swap` 丝滑无顿挫、无 J1 粘滑、五重护栏零磕桌零碰障；③ 闭爪后 Stage 2 夹爪目标冻结、人工拨偏/轻拨掉物触发动态 `J7` 判据并由 C++ 退至观测位重检后飞回**标准交接位**重抓；④ `t_mos` 读数正常、急停与热告警绝不半空松爪 |
| **Stage C（论文合规 G1~G4 配对消融收口）** | 全组保留限位/限速/底板/急停底线；统一摆放网格与扰动序列，推荐每组 `30~40` 对（若 `15~20` 对则按描述性统计+检验力不足标注） | `$PY scripts/analysis/smolvla_ablation_report.py --baseline G1_base_handoff --candidate G4_full_recovery --out-dir <report_dir>` | 输出 Paired CRN 精确 McNemar 与 Wilson 95% CI 判定表（含安全一票否决与 `underpowered_descriptive_only` 透明标注）、T4 故障中止精度与 500 Hz 曲线 CSV；`default.yaml` 保持 `smolvla_hybrid.enabled: false` |

### 3.3 交付复用清单要求

执行交付时须附完整复用清单表（`复用文件 | 复用函数或常量 | 原行号 | 本单改动说明`），至少涵盖：
- `utils/dataset_recorder.py`（`estimate_cam_exposure_mono` L47、`preprocess_vla_image` L66-L139，零改直接复用）；
- `scripts/analysis/export_lerobot_dataset.py`（`export_summary.json` 契约与 `action_semantics` L556/L974-L1085，只读消费）；
- `utils/rt_backend.py`（`eval_state_at` L112、`schedule_swap` L117，零改直接复用）；
- `utils/teleop_bridge.py`（`_q_safety_violations` L362-L410、`validate_quintic_chunk` L412-L450 护栏范式与常量）；
- `utils/corridor_audit.py`（`PlanningTriStateGrid` L31、`build_planning_tristate_grid` L74、`audit_trajectory_corridor` L541，零改直接复用）；
- `utils/base_frame_grasp.py`（`fingertip_floor_drop_m` L1032、`palm_housing_floor_drop_m` L1047，零改直接复用）；
- `utils/camera_utils.py`（`compose_cam_to_base_transform` L49，零改直接复用）；
- `utils/estop.py` & `utils/safe_exit.py`（`EStop(recovery_mode="hold_only")` L266、`EStopAbort` L67、`safe_exit` L1209，零改直接复用）；
- `drivers/robot/grasp_driver.py`（`_read_gripper_state_cached` L1509、`_is_teleop_holding_locked` L1611、`set_gripper_teleop_angle_async` L1632、`_STATE_HOLDING` L1749、`_STATE_TELEOP_IMPEDANCE` L1756，仅增只读温度/滑脱/空抓监测与目标冻结锁）；
- `cpp_core/` & `rust_core/`（零字节改动直接复用）。
