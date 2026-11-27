# 跨对话交接与里程碑留档：ReBot-Arm RS 快速抓取实测战报与遗留小问题（2026-11-27）

- **归档时间**：`2026-11-27 13:15 (+08:00)`
- **源会话 ID**：`6da70015-1ab6-4bfb-937a-7f89405721f3`（`/home/knox/.gemini/antigravity/brain/6da70015-1ab6-4bfb-937a-7f89405721f3/`）
- **总台账入口**：[README.md](file:///mnt/rebot/rebotRS/docs/taskbooks/README.md)
- **本轮相关交付索引**：
  - `20261127-01`（`main.py` 瘦身拆层 + Insta360 全局相机 4 项修复）：[20261127-01_swe_task_main_split_and_global_cam_fix.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261127-01_swe_task_main_split_and_global_cam_fix.md)
  - 既有交接基线（`20261123-04`）：[20261123-04_handover_20261123.md](file:///mnt/rebot/rebotRS/docs/taskbooks/20261123-04_handover_20261123.md)

---

## 0. 环境、Git 基线与离线门禁快照

1. **仓库与主开发目录**：`/mnt/rebot/rebotRS`（主开发目录 `reference/reBot-DevArm-Grasp/`，离线单测目录 `tests/`）。
2. **专用解释器与 Git 路径**：
   - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
   - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
3. **Git 与工作区实时状态（本轮留档未改动任何业务源码）**：
   - 当前 HEAD：`a9ffbe1 (HEAD -> feat/cpp-rt-core) feat(continuous-obs): baseline validated 60Hz observation pipeline`
   - 未提交主线改动包含两批内容：
     1. **`20261127-01` 落地**：[scripts/main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py) 瘦身至 `1110` 行，拆出 [utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py)（`3232` 行）、[utils/live_ui.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/live_ui.py)（`889` 行）、[utils/global_cam_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_flow.py)（`568` 行），及 [calibrate_global_intrinsics.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_intrinsics.py) / [calibrate_global_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py) / [global_cam_bridge.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/global_cam_bridge.py) 全局相机修复；
     2. **`12:52` 指尖深度稳控 + 全链路提速补丁**：改动 [utils/visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py)、[utils/side_session.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/side_session.py)、[utils/grasp_flow.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py)、[config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) 及 `tests/test_phase4_j1_aim_direct.py`、`tests/test_smooth_descend.py`、`tests/test_oneshot_servo.py`、`tests/test_c2_retarget.py`；零修改 `cpp_core/**` 与 `reference/reBotArm_control_py/**`。
   - **离线门禁验证结果**（`12:52` 补丁末次编辑后）：
     - `scripts/verify_sources.py`：`rc=0`（10 个上游仓库校验通过）；
     - 6 套专项 `pytest`：`174 passed, 3 subtests passed`；
     - 全量 `pytest -q tests/`：**`680 passed, 2 skipped, 686 subtests passed`**（0 失败）。

---

## 一、本轮已验证的明显改善（`12:55~13:01` 7 把实测 vs 既往基线）

补丁后紧接着执行 `20261127-125535` ~ `20261127-130113` 共 7 把真机测试（开启 `--fast` + `--observe-log`，含完整 `stop/info.json`、`500 Hz` trace 及 `60 Hz` obs 日志）。

### 1.1 7 把实测逐把战报明细

| 编号 | 目标 / 距离与倾角 | 走通路径 | 结果 | `d_fwd`（原→修后） | `dz / tip_z-LTZ` | `trk_err / \|q1_err\|` | 运动总节拍（`mark0..end`） |
|---|---|---|---|---|---|---|---|
| `125535` | `red` / `r=0.605m, 65°` | `S6`（`c2=too_late`） | 🟢 `holding` | `+14.1 → +14.1 mm`（残差 `0`） | `+1.4 mm / 15.4 mm` | `4.41 mm / 0.44°` | `5.44 s`（`return_blended_arc 1.83 s`） |
| `125619` | `red` / `r=0.301m, 30°` | `oblique/sdk_move` | 🟢 `holding` | `-` | `g6_z 23.3 mm` | `2.16 mm / 0.30°` | `6.16 s`（含 `j1_aim 0.87 s`） |
| `125631` | `red` / `r=0.262m, 35°` | `oblique/sdk_move` | 🔴 `wrap_check_fail (no_target)` | `-` | `g6_z 23.7 mm` | `2.54 mm / 0.41°` | `10.29 s`（`retreat 1.50 s + return_ready 5.27 s`） |
| `125707` | `red` / `r=0.533m, 55°` | `S6`（`c2=too_late`） | 🟢 `holding` | `+2.3 → +2.3 mm`（残差 `0`） | `-5.0 mm / 20.3 mm` | `1.87 mm / 0.26°` | **`5.03 s`**（`return_blended_arc 1.69 s`） |
| `130043` | `orange` / `r=0.688m, 65°` | `S6`（`c2=too_late`） | 🟢 `holding` | `-10.2 → -10.2 mm`（残差 `0`） | `+12.3 mm / 13.3 mm` | `4.81 mm / 0.38°` | `5.88 s`（`return_blended_arc 2.13 s`） |
| `130055` | `orange` 高块 / `r=0.653m, 65°` | `S6`（`c2=too_late`） | 🟢 `holding` | `-12.4 → -12.4 mm`（残差 `0`） | `+16.6 mm / 40.0 mm` | `2.81 mm / 0.27°` | `5.73 s`（`return_blended_arc 1.92 s`） |
| `130113` | `red` / `r=0.548m, 60°` | **`C² applied`**（`n=8, z_min=0.184m`） | 🟢 `holding` | `-9.5 → -9.5 mm`（残差 `0`） | `+4.3 mm / 15.9 mm` | `4.95 mm / 0.46°` | `5.52 s`（含 `j1_aim 1.09 s`；**纯抓回 `4.43 s`**） |

### 1.2 核心量化进步点（对照 `11-26 19:25` 与 `11-27 11:59~12:05` 基线）

1. **🟢 指尖进深（前后 + 上下）彻底稳住**：
   - 水平前伸 `u_fwd` 上线后，5 把 `side`（`S6` 4 把 + `C²` 1 把）原本高达 `-12.4 ~ +14.1 mm` 的前伸/过深偏差被**零 Z 串扰**全额吃掉（有效修正率 `100%`，残余 `0.0 mm`），彻底告别此前 `11:59~12:05` 批次 `-35.5 ~ +19.2 mm`（8/16 > 10 mm）的深浅盲飘。
   - `oneshot_z_down_limit_m: 0.012 → 0.022 m`（[default.yaml#L601](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L601)）放开后，桌面低平块（`125535`、`125707`、`130043`、`130113`）的 `tip_z - live_table_z_m` 稳定落在 **`13.3 ~ 20.3 mm`**（不再被 12 mm 截断而抓浅）；高块 `130055`（顶高 `78.7 mm`）正向上修 `+16.6 mm`，稳抓不蹭低处。
2. **🟢 整把节拍显著提速，动作丝滑且高命中**：
   - `side` 抓取 **`5/5 = 100% holding`**；`direct_return_vel_scale: 1.75`（[default.yaml#L564](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L564)）将 `return_blended_arc` 中位数从 `2.333 s` 压至 **`1.830 s`（`-21.5%`）**。
   - `side` 走 `S6` 兜底总节拍从 `6.85 s` 基线降至 **`5.03 ~ 5.88 s`（中位 `5.58 s`）**；唯一命中 `C²` 的 `130113`（含 `1.09 s` 大幅 `23.8°` `j1_aim` 转角）总耗时 `5.52 s`，去掉 `j1_aim` **纯抓回仅 `4.43 s`**（`c2_retarget_armed 0.74 s + c2_retarget_applied 0.07 s + close_gripper 0.65 s + return_blended_arc 1.77 s`）。
3. **🟢 底层 C++ 500 Hz 实时环与 60 Hz 连续视觉稳如磐石**：
   - 7 条 trace `dt_ms P50 = 2.00 ms`（6/7 全程零 `>5 ms` 抖动），`cb_ms P50 = 0.87~0.88 ms`。
   - 7 条 `obs_log` 均速 **`48.0 ~ 57.2 Hz`**，`infer_ms med = 11.9 ~ 13.4 ms`，`cloud_ms med = 0.46 ~ 1.45 ms`，**`n_dropped = 0`、`errors = 0`**。

---

## 二、遗留小问题台账（`P1 ~ P5`，暂不改码）

| 优先级 | 编号 | 问题现象 | 实测根因与精确证据位置 | 后续建议方向（暂不动码） |
|---|---|---|---|---|
| 🔴 高 | **`P1`** | **C² 命中率仅 `1/5 (20%)`，4 把退回 S6（多花 `~0.8~1.0 s/把`）** | **不是相机或 `Z_MAX_M=0.22m` 的锅**：距块 `<0.22~0.34 m` 时，YOLOE 把 `red/orange rectangular block` 跳变识别为 `small red block`（`125535 / 125707 / 130043 / 130055` 全部 4 张 `servo/iter_0_annotated.png` 均标出 `small red block 0.83~0.95`，在 `config/default.yaml#L236` 存在 7 个红/橙块同义词），但 `ContinuousObsRecorder._extract_target_detection`（[continuous_obs.py#L125-L129](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L125-L129)）严格按初始类名过滤，导致进入 `<0.22 m` 黄金窗后连续观测 `det=False` 被 100% 丢弃、`last_snap_reason="no_snap"`（反观 `130113` 未切类即连续 10 帧命中 C²）。 | ① 精简 `custom_classes` 重叠红/橙块词条；② `continuous_obs` 对齐 `visual_servo.py#L987`（[visual_servo.py#L987](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L987)），在有 `pred_uv` 紧投影锚点且同类无检测时允许近邻 `any_class` 兜底。 |
| 🔴 高 | **`P2`** | **近距斜抓偶发 `wrap_check_fail (no_target)` 误弃且退回慢（`10.29 s`）** | `125631`（`r=0.262m, tilt=35°`, `oblique`）走 `sdk_move` 后，`at_grasp.jpg` 肉眼可见两指已正跨物体处于可抓态，但因视角太近、物体下半截滑出相机底边，YOLOE 检测丢失致 `wrap_check` 报 `no_target` 触发保守弃抓，接着 `retreat_pregrasp (1.50 s) + return_ready (5.27 s)` 拖出 `10.29 s`。 | 为近距下沿裁切态 `wrap_check` 补 3D 点云/位姿几何包络兜底；评估 `oblique` 弃抓回位路径增速（避免 `5.27 s` 慢退）。 |
| 🟡 中 | **`P3`** | **远距横向 `4~5 mm` 贴边微偏（挤占 `12 mm` 单侧余量）** | `125535`（`r=0.605m`, `err_xyz=[-1.0, -4.25, +0.65] mm`, `q1_err=+0.44°`）、`130043`（`r=0.688m`, `err_xyz=[+1.88, +4.16, -1.51] mm`, `q1_err=-0.38°`）、`130113`（`r=0.548m`, `err_xyz=[-0.65, +4.86, -0.71] mm`, `q1_err=-0.46°`）下，`J1` 仅 `0.4°` 静态位置残差被长臂杠杆放大为 `~4.2~4.9 mm` 横向误差，`at_grasp.jpg` 可见单侧指尖贴近方块边缘。 | 维持 `tau_i` / `fs_assist_nm` 禁区不变，在控制或规划侧做极微稳态补偿或静差诊断；同时推进 `P1` 拉满 C² 近距闭环精度。 |
| 🟡 中 | **`P4`** | **桌面 / 手眼系统仍有约 `2.7°` 倾斜** | 实测 `live_table_z_m` 跨工作区漂移 `~14.3 mm`（`7.28 mm @ y=+0.03` vs `21.60 mm @ y=-0.34`），`ready` 初测 `top_z` 误差在部分位置可达 `~16~17.6 mm`（如 `130043` `32.8→50.4 mm`），目前全靠近距 `live_table_z_m` 与 `dz=22mm` 兜底。 | 下次方便拆装或桌面不动时重做桌面平面标定 / 复校手眼外参俯仰横滚角，从源头压平初测 Z 误差。 |
| 🟡 低 | **`P5`** | **5 项工程/细节杂项** | ① `jaw_margin_m` 仍 `null`（窄边 `125619/130055/130113` `close_gripper 0.65~0.68 s` vs 长边 `0.37 s`）；② 竖立高块 `130055` 按固定 `insertion=15 mm` 抓在顶沿附近（`tip_z-ltz=40.0 mm`），后续若需要稳握可评估按块高自适应抓深；③ `125542_normal.npz` `mark0` 前 `3.907 s` 含 `0.494 s` `gen=2` 静态旧指令残留（`19.91°`），离线审计必须从 `marks[0]` 起算；④ 程序退出 PyTorch/Triton `nanobind: leaked ... triton._C.libtriton` 为上游 teardown 无害输出；⑤ `feat/cpp-rt-core` 当前积累大量未提交改动，待适当时机分主题 commit 固化。 | ⑤ 优先做 `git` 分批固化基线；其余 ①~④ 视优先级排期。 |

---

## 三、现行有效配置快照与防呆红线（供后续直接沿用）

1. **核心速度与限幅开关（[config/default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml)）**：
   - `side_descend_lin_vel_m_s: 0.14`（[#L348](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L348)）、`side_descend_min_duration_s: 0.45`、`side_descend_vel_scale: 1.40`、`side_descend_jerk_scale: 4.5`
   - `j1_aim_min_delta_deg: 7.5`（[#L555](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L555)）、`direct_return_vel_scale: 1.75`（[#L564](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L564)）、`retarget_fwd_limit_m: 0.020`（[#L569](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L569)）
   - `oneshot_z_down_limit_m: 0.022`（[#L601](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L601)）、`oneshot_fwd_limit_m: 0.020`（[#L604](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L604)）
2. **严禁触碰 / 勿回滚**：
   - **严禁放宽 `OnlineTargetFuser.Z_MAX_M = 0.22 m`**（[#L276](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/continuous_obs.py#L276)，离线回放已证放宽至 `0.26 m` 会使中位 xy 误差从 `1.71 mm` 恶化至 `6.41 mm`）；
   - **严禁重加 `tau_i` / `fs_assist_nm`** 或开启 **`side_observe_azimuth_blend`**；
   - `20261127-125535..130113` 真机录波与日志位于 `reference/reBot-DevArm-Grasp/Log/{stop,trace,obs}/`，严禁误入 git 提交。
