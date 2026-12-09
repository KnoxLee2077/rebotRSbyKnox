# scripts/ 目录索引（20261125-01）

上游锁定文件原位保留在根目录；自写脚本按用途分三类：
`calib/`（标定与真机测量）、`analysis/`（离线分析/导出）、
`checks/`（纯离线校验，全部 `*_offline_check.py`）。
`scripts/` 根目录无 `__init__.py`（命名空间包，供
`from scripts.main import …` 使用）；三个子目录有空的 `__init__.py`。

标记：**[真机]** 会连接机械臂/相机/总线；**[selftest]** 支持 `--selftest` 离线自检。

## 根目录（7 个上游锁定文件）

| 脚本 | 用途 |
|---|---|
| `main.py` | **[真机]** 普通视觉抓取主程序（YOLO + GraspNet 管线，`--side`/`--IK`/`--stop` 等）。 |
| `collect_handeye_eih.py` | **[真机]** 眼在手上（EIH）手眼标定数据采集与求解（本机 Gemini 305 + reBotArm；`orbbec_gemini2` 是兼容配置键）。 |
| `grasp.py` | **[真机]** 视觉抓取 demo（GraspNet-baseline + YOLO，`--dry-run`/`--target-class`）。 |
| `graspnet_camera_demo.py` | **[真机]** 相机实时 GraspNet 预览。 |
| `object_detection.py` | **[真机]** 3D 目标检测预览。 |
| `ordinary_grasp_pipeline.py` | **[真机]** 普通抓取流程测试。 |
| `set.py` | **[真机]** 「把香蕉放进盒子」demo（YOLO）。 |

## `calib/`（14 个，标定与真机测量）

| 脚本 | 用途 |
|---|---|
| `verify_handeye.py` | **[真机]** 手眼标定验证（scatter/table 两套位姿复核；H1 硬件验收项）。 |
| `scan_object_360.py` | **[真机][selftest]** 从 `ready_pose` 张开夹爪（~5.3 rad）后环绕多视角（俯视/高斜/低斜/近景）扫描物体（如笔筒），复用 `_pregrasp_ptp` 与 `place_scan.fuse_depth_frames` 落盘 RGB、原/中值深度、`T_cam2base`/`q` 位姿及融合彩色 PLY 点云。 |
| `two_view_overlap.py` | **[真机][selftest]** 静止两视角原始 `FK(q) × T_hand_eye` 红青叠图体检（`--free-j1` / `--auto` / `--replay`，WebGL2 3D 查看器 + PNG + 错位定量报告）。 |
| `calibrate_global_bridge.py` | **[真机]** 全局相机「放纸桥」外参标定（20261123-06 T3）。 |
| `calibrate_global_intrinsics.py` | **[真机]** 全局相机内参标定（可选，20261123-06 T3）。 |
| `tcp_touch_calib.py` | **[真机][selftest]** Layer-2 TCP 四点触碰标定（解算不用相机）。 |
| `tcp_touch_marker.py` | **[真机][selftest]** Layer-3 ArUco 悬停标定 / Layer-4 ordinary-G 视觉中心。 |
| `table_span_measure.py` | **[真机][selftest]** `--free-j1` TeachLock 下实测桌面 J1 左右跨度。 |
| `measure_gripper_limit.py` | **[真机]** 交互式夹爪点动，实测真实开张限位。 |
| `estop_hotkey.py` | E-STOP 热键安装/触发助手（不接臂不接相机；`--send` 可向运行中的真机进程发急停）。 |
| `cam_gil_probe.py` | **[真机]** 相机 GIL 占用探针（排查 `main.py --IK` 抖动；`--fake-cam` 可无相机自检）。 |
| `sdo_latency_probe.py` | **[真机]** 测量 SDO 0x7019 往返时延与缓存一致性。 |
| `gemini305_hw_probe.py` | **[真机][selftest]** Gemini 305 HW_MODE/SW_MODE D2C、帧延迟与缓存积压探针。 |
| `teleop_map_calib.py` | **[真机][selftest]** 20261203-01 reBot Arm 102 主臂只读映射标定：`sync_monitor` 采样、全程禁 `set_origin_point`/EEPROM 写入，原子落盘 `leader_102_map.json`。 |

## `analysis/`（23 个，离线分析/导出，不触硬件）

| 脚本 | 用途 |
|---|---|
| `motion_trace_report.py` | **[selftest]** motion_trace.npz → 逐段判定表（时长/粘滑/越限）。 |
| `teach_report.py` | 扫描 `Log/stop/*/info.json` 输出逐次示教 CSV 汇总。 |
| `teach_bias_analysis.py` | **[selftest]** 离线拟合 `Log/stop` 中「视觉 vs 示教」位置偏差。 |
| `z_track_stats.py` | 普通（非示教）抓取日志的 Z 轴跟踪误差统计。 |
| `ik_dataset_export.py` | `Log/ik` 会话 → 逐候选 jsonl 数据集导出（Task 8）。 |
| `ik_center_compare.py` | `--IK` 上表面中心 vs ordinary-G 中心离线对比。 |
| `profile_cpp_candidates.py` | cpp_core planner-backend 的 T1 基准 profiler（20261124-01）。 |
| `j1_friction_identify.py` | 从 motion_trace.npz 辨识 J1 摩擦（Fc/Fs/v_s）。 |
| `friction_identify.py` | payload 感知的 J1~J6 多轴摩擦辨识，基于 tau_meas − RNEA，不写 default.yaml。 |
| `payload_gravity_fit.py` | 腕部负载重力偏置评估与质量拟合（只读 trace，20261125-03）。 |
| `phase4_direct_gate_audit.py` | Phase-3B T4 直飞门禁离线审计（只读）。 |
| `offline_candidate_check.py` | 单格 / `--random N` 姿态候选聚焦校验（`--side` 任务书）。 |
| `ik_reach_sweep.py` | `--IK` 候选的离线可达域扫描（无臂无相机）。 |
| `reach_tilt_sweep.py` | `approach_mode='steepest'` 的可达×倾角离线扫描（G1）。 |
| `continuous_obs_report.py` | **[selftest]** `--observe-log` + 500 Hz trace 离线延迟标定与 ±1.5 mm 门禁验收。 |
| `vlm_grasp_advisor_eval.py` | **[selftest]** 20261128-02 VLM 6 维策略顾问离线试考：`--log-dir/--custom-dir` 批量推理、`--modes fast,deep` 延迟/JSON 合规率、`--with-ik` 真实选解对比。 |
| `scene_3d_nbv.py` | 只读几何补看：`--demo` 合成、`--view1` 与可选 `--view2` 录包（要求未拉平的相机外参）。网页点物体后按 N，仅建议视角和显示第二帧在目标附近的新测点，不执行动作。 |
| `scene_3d_nbv_live.py` | **[真机]** 实时补看核心（NbvHub / LiveNbv / run_embedded_request），**主入口是 `main.py --scene-3d` 的 8766 页**：点物体按 N → 首帧静止抓拍 → 72 个光学视角（左右 30~90°、近俯视~40° 斜视、26~38 cm）按“能看到的未观测体素数”排序（页面可选 俯视近看/斜视/侧绕，默认俯视），逐个试 5 档滚转过门禁（光轴倾角/底板下界/IK/关节位移/直线路径速度）→ 移动 → 第二帧 → 有界刚性 ICP 配准修正（≤15 mm/2°，修正后须复检 PASS）→ 叠加 → 回首帧原位；不碰夹爪。也可单独运行（默认 8775，`--no-motion` 只演算）。 |
| `scene_3d_offline_viewer.py` | **[selftest]** 20261128-05 实时 3D 桌面建模离线快照回放（`--snapshot`）与 RViz WebGL2 查看器自检（`--selftest`）。 |
| `place_path_shadow_audit.py` | **[selftest]** 20261130-01 放物路径离线影子审计：规划用三态体素、稀疏轨迹细分、双通道刚性/走廊判定、拉平录包拒签与 SDK 滤波边缘位移诊断（纯离线，不签真实 `right_tray` 通过）。 |
| `place_session_report.py` | **[selftest]** 20261201-01 放置会话 `Log/place/*/info.json` 汇总、按 P1.3 严格 `reason` 集合输出 Phase 1 判定，以及 `--mark` 写入 `operator.json`。 |
| `container_rim_offline_check.py` | **[selftest]** 20261201-05 圆筒容器（笔筒）杯口 3-DOF / 锁半径 Huber-IRLS 残弧压测、`848×480` 降采样回放、卡尺偏差对比与 `--ik-sweep` 存证。 |
| `export_lerobot_dataset.py` | **[selftest]** 20261202-02/20261203-01 离线对齐 `demo_trajectory.npz` + 500 Hz `trace.npz`、30 Hz 等间隔/曝光锚定重采样、分相机无拉伸裁剪，并在 `rebot-vla` 中导出标准 LeRobot v3.0 Parquet+MP4 数据集。 |
| `smolvla_ablation_report.py` | **[selftest]** SmolVLA G1~G4 成对 CRN 消融：精确 McNemar、Wilson CI、安全一票否决与 underpowered 标注（20261204-01 Rev.1）。 |
| `generate_placement_plan.py` | **[selftest]** 20261203-01 生成 3×3 摆放格 7×10 train + 2×5 val_holdout 共 80 条采集清单与纠偏样本规则；纯离线。 |
| `vla_3d_shield_offline_replay.py` | **[selftest]** 20261208-03b VLA 3D 走廊护盾配对回放：`--episodes-dir` 对每条 ep_* 用自身录制深度帧（前 N 帧挑工作区覆盖最优者，`T_cam2base` 同行零错配）+ `demo_trajectory.npz` 重建三态体素走廊，按 `block_all/allow_target_halo_shadow/occ_only` 三档 unknown_policy 分别报告走廊腿/总判定 false-reject-rate 下界与 audit p50/p99 时延；`--selftest` 合成场验证豁免岛/halo/远障碍三分支。 |
| `grasp_3d_antipodal_offline_eval.py` | **[selftest]** 20261208-03c T3 桌面 3D/Antipodal 离线评测：`--selftest` 合成解析真值（OBB 尺寸误差/法向角度误差/Antipodal 轴真值 + C++ 连通域对拍 + ROI 熔丝覆盖增益），`--scene3d-root Log/scene3d` 真机多关键帧一致性 + 分阶段 p50/p95 耗时，`--episodes-root` 仅作单帧测时（遥操作演示，不计成功率）；末尾打印 Go/No-Go 四项门锁。 |

## `checks/`（24 个，纯离线校验）

全部 `*_offline_check.py`，假臂/假相机或纯数据回放，不触硬件。
常规运行：`python scripts/checks/<name>.py`（cwd 建议为
`reference/reBot-DevArm-Grasp/`）。

| 脚本 | 用途 |
|---|---|
| `attitude_feasibility_offline_check.py` | attitude_select 可行性 + 得分分布研究（S0）。 |
| `estop_offline_check.py` | Ctrl+Space 急停全场景离线验证（假臂/假爪/假相机）。 |
| `fault_offline_check.py` | 20261110 22:00 真机故障回归（仅 fakes）。 |
| `free_j1_offline_check.py` | Ready 位仅放 J1（`--free-j1`）的 mock-motor 验证。 |
| `friction_ff_offline_check.py` | J1 摩擦前馈离线检查。 |
| `friction_identify_offline_check.py` | `friction_identify` 多轴辨识合成数据离线检查。 |
| `grasp_retry_offline_check.py` | 抓取重试逻辑 property-based + 集成检查。 |
| `gripper_contact_offline_check.py` | 夹爪接触估计器 + Layer-0 测量校验。 |
| `handeye_offline_check.py` | 手眼标定采集/验证脚本的离线检查（含双向导入序）。 |
| `ik_approach_offline_check.py` | `motion.approach_method` 离线检查。 |
| `ik_center_source_offline_check.py` | `measure_block_frame(center_source=...)` 离线检查。 |
| `ik_collision_offline_check.py` | 生成轨迹的 mesh 碰撞门禁（Task 3）。 |
| `ik_dataset_offline_check.py` | 抓取记录 schema + 数据集导出检查（Task 8）。 |
| `ik_multi_offline_check.py` | `ArmPlanner.ik_all` 多种子去重 IK 检查。 |
| `ik_offline_check.py` | `main.py --IK` 离线回放（`--derive` 模板测量）。 |
| `ik_orient_offline_check.py` | 三物块模板朝向扫描回放。 |
| `ik_score_offline_check.py` | `plan_all` 打分/剪枝/排序（Task 5）。 |
| `ik_session_rank_offline_check.py` | 排序会话交互 + 变体复现（Task 6）。 |
| `ik_staging_offline_check.py` | `joint_staging`（j1_first 等）检查。 |
| `ik_steepest_offline_check.py` | G1 steepest 短/长轴与 camera_ray 回退检查。 |
| `ik_sweep_offline_check.py` | CandidateSource 接口 + 模板扫描（Task 4）。 |
| `j1_flip_offline_check.py` | J1 ±160.4° 限位与「反手」不可达的 Pinocchio 验证。 |
| `j1_friction_offline_check.py` | `j1_friction_identify` 辨识链检查。 |
| `j1_lead_replay_offline_check.py` | J1-lead vs 录波 ordinary-G 段回放对比。 |
| `j1_stick_replay_offline_check.py` | 慢速 mark 段 J1 粘滑回放（`--fit` 可拟合）。 |
| `motion_trace_offline_check.py` | `utils/motion_trace.py` 接入 `GraspDriver._loop_cb` 检查。 |
| `motion_view_offline_check.py` | `ik_candidates.motion_view`（live/throttled/static）检查。 |
| `q_release_offline_check.py` | `scripts/main.py` U=release / 单 Q=quit 键行为检查。 |
| `reach_safety_offline_check.py` | 可达安全：J1 可达性、最大臂展、安全时长。 |
| `rs_kin_offline_check.py` | `utils/rs_kinematics` 恢复包检查。 |
| `safe_rest_offline_check.py` | 重写后 safe_exit 下探（实测路径→折叠位）检查。 |
| `smooth_offline_check.py` | 平滑改造前后对比（无臂无相机）。 |
| `smooth_timing_offline_check.py` | `deadline_control_loop` tick 间隔直方图检查。 |
| `smooth_traj_cpp_offline_check.py` | 20261124-04 T6：C++ 相移/融合轨迹落盘回放复算。 |
| `table_span_offline_check.py` | 桌面跨度测量 + 工作区/IK 检查（Task 1&2）。 |
| `teleop_dataset_gate_offline_check.py` | **[selftest]** 20261208-01 T10 遥操作 VLA 数据集 8 项质量门禁（fps/断帧/500Hz 加速度/J1 冻结/腕部跳变/单次合爪/位姿非 NaN/元数据）。 |
| `touch_exit_offline_check.py` | **[selftest]** 触碰脚本 Q 退出须抬升→ready→结束；含子进程回归。 |
| `visual_servo_offline_check.py` | 腕部视觉伺服 property-based + 示例检查。 |
