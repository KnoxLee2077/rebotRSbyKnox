# AGENTS.md — rebotRS 协作规则

## 1. 复用优先（硬性要求）

动手写代码之前，先在本仓库找有没有做过同样或相近的事。能复用的必须复用，不能另起一套。

- **先查再写**：用 grep / 代码搜索查 `scripts/`、`scripts/vision/`、`scripts/rs_kinematics/`、`tests/`、`docs/`。
  下面的“已有实现索引”是起点，不是全部。
- **改，不要复制**：在原函数或原常量上扩展；需要共用的就提取成共享函数，原入口继续可用。
  不要复制一份改名后的平行实现。
- **参数沿用已有常量**：新功能的默认值从已有常量取，例如 `POSE_GAINS`、`HOLD_KP/HOLD_KD`、
  `TEACH_REST_ZERO_RAD`、`SPEED_LIMIT_RAD_S`、`LIFT_SLOW_DEG_S`，以及官方
  `reference/reBotArm_control_py` 的 `gravity_compensation.profiles`。
  不要另编一组数字。
- **确实需要新写**：在交付说明里写明查过哪些现有代码、为什么不能用（缺什么、哪里冲突）。
- **交付说明必须列出复用了什么**：文件、函数或常量、行号，以及改了什么。
- 用户说“之前做过”，就先找出那段代码给用户确认，再改。

## 2. 已有实现索引（2026-11-07 重构后）

### 电机 / 柔顺重补 / 轨迹锁存（`src/rebot_rs/`，rebot env + CAN）
控制律直接复用官方 `reference/reBotArm_control_py`（`GravityCompensation`、
`compute_generalized_gravity`、`load_robot_model`、`pad_q_for_model`），
本包只做路径桥接 + 真机护栏，**不要复制官方动力学代码**。
| 功能 | 位置 |
|---|---|
| 柔顺重力补偿（拖动示教/主从镜像） | `gravity_comp.py::SafeGravityCompensation`（官方 `GravityCompensation` 子类，`--mode lock` 例 10 末端速度锁止 / `--mode float` 例 9 纯悬浮） |
| 启动不断电过渡 | `gravity_comp.py::start()`（mode_mit→零增益首帧→使能→MIT/SDO 一致性→0.5s Smoothstep；**永不 disable_all**） |
| 反馈诚实性护栏 | `gravity_comp.py::_validated_positions()`（超时/序号冻结/单拍跳变/故障码/温度 → FAULT_LATCH 保最后有效位；**禁止回退 0.0**） |
| 末端速度锁止 | `gravity_comp.py::_update_lock_target/_end_effector_speed`（位置差分+低通，不用固件 mechVel） |
| 安全退出（非支撑位不卸力） | `safe_exit()`（先刚性保持→折叠位判定→fade→disable，半空保持 held） |
| 回折叠位 | `home_to_rest()`（safe_home 的 minimum-jerk 推广到 rest 位） |
| 受控轨迹 + 锁存暂停 | `route_latch.py::RouteController`（原 `Preparation` 去手推版：ramp→travel→settle→hold→paused，fault 锁存在实测位） |
| 增益表 | `route_latch.POSE_GAINS`（comply_kd, hold_kp, hold_kd）、`lift_gains()`（2、3 号行走 kp=400）、`gravity_comp.HOLD_KP/HOLD_KD` |
| 示教路径 | `route_latch.load_lift_path/save_lift_path`（`rebotrs-lift-path-1` 格式，`config/rs_lift_path.json`） |
| 折叠位判定 | `route_latch.rest_is_folded`/`landed_supported`（2、3 号 ~0° 才算有支撑） |
| CAN 开闭 / 只读诊断 | `bus.py`（`open_arm`、`read_joints`、`read_raw_positions` 0x7019、`scan`、`zero_joints` 双确认、`shutdown_many`） |
| 安全原语 | `safety.py`（`valid_pose`、`precheck_feedback`、`read_feedback`、`fade`、`smooth`、`deg_line`） |
| 命令行 | `cli.py`（`scan/read/zero/float/stand/home`，`./rs` 入口分发） |

> 历史包袱（旧手推/伪重补/走廊回放）已删除，可在
> `git show backup/pre-refactor-20261107` 查阅：`scripts/bringup/`、
> `rs_bringup.py`、`rs_prepare.py`、对应旧测试。

### 相机 / 视觉（rebot env）
| 功能 | 位置 |
|---|---|
| Orbbec 采集、对齐、滤波、内参 | `rs_cam_view.py`：`_start`、`_depth_filters`、`_color_bgr`、`_intrinsics`、`_fit_plane`、`_render` |
| 三视图布局、Insta360 线程 | `rs_three_view.py`：`GlobalCamera`、`tile`、`find_insta` |
| 腕部采集线程（测量 / 显示分支分离） | `vision/capture.py`：`WristCapture` |
| 深度单位、有效性、掩膜恢复、测量 | `vision/depth_metrics.py` |
| 桌面拟合、候选、自身掩膜 | `vision/table_segmentation.py`、`vision/selfref.py` |
| ROI、选择锁定、跨相机关联 | `vision/roi.py`、`vision/selection.py`、`vision/association.py` |
| 编号跟踪 | `vision/tracking.py`：`Tracker` |
| 全局 2D 候选 | `vision/global_objects.py` |
| SAM 接口 | `vision/instance_segmenter.py`、`vision/sam_worker.py` |
| 相机心跳校验 | `vision/health.py`：`camera_status`/`CameraHealth`（纯 JSON，无电机依赖） |
| 运动学 / IK / 碰撞 | `scripts/rs_kinematics/` |
| IK 多候选 / 抓取候选排序 / 路径评估（离线） | `rs_kinematics/solve.py`：`solve_ik_candidates`、`task_jacobian`（缩放任务雅可比，`TASK_POS_SCALE_M`）；`rs_kinematics/grasp.py`：`evaluate_grasp`（pre×view 组合、统一 deadline、合并秩门）、`ApproachSpec`、`GraspPolicy`、`check_route`；CLI `grasp` 子命令 |

## 3. 验证

```bash
./rs test        # rs_kinematics（rebot-ros）+ rebot_rs/grasp/vision 离线套件（rebot）
```
新功能必须带离线测试（假电机或合成数据），已有测试必须全部通过。

## 4. 安全底线（电机相关）

- 详见 `docs/运动保护-20261025.md`。
- 重力关节（2、3、5 号）禁止用 kp=0 的纯阻尼做保持。
- 不要靠加大 kd 来制造阻尼感：固件速度回读比例不准，kd 大了会抖。
- 软件保持不等于硬件急停，独立支撑必须在位。
- 新的运动行为要先离线测试，再在有支撑的条件下逐个关节做实机验证。
