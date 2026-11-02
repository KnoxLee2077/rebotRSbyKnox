# AGENTS.md — rebotRS 协作规则

## 1. 复用优先（硬性要求）

动手写代码之前，先在本仓库找有没有做过同样或相近的事。能复用的必须复用，不能另起一套。

- **先查再写**：用 grep / 代码搜索查 `scripts/`、`scripts/vision/`、`scripts/rs_kinematics/`、`tests/`、`docs/`。
  下面的“已有实现索引”是起点，不是全部。
- **改，不要复制**：在原函数或原常量上扩展；需要共用的就提取成共享函数，原入口继续可用。
  不要复制一份改名后的平行实现。
- **参数沿用已有常量**：新功能的默认值从已有常量取，例如 `TEACH_PUSH_NM`、`TEACH_HOLD_KD`、`TEACH_FF_*`、`POSE_GAINS`。
  不要另编一组数字。
- **确实需要新写**：在交付说明里写明查过哪些现有代码、为什么不能用（缺什么、哪里冲突）。
- **交付说明必须列出复用了什么**：文件、函数或常量、行号，以及改了什么。
- 用户说“之前做过”，就先找出那段代码给用户确认，再改。

## 2. 已有实现索引（2026-11-01）

### 电机 / 手推 / 保持（`scripts/rs_bringup.py`，系统 python3 + CAN）
| 功能 | 位置 |
|---|---|
| 增益表 | `POSE_GAINS`（comply_kd, hold_kp, hold_kd）、`_lift_gains()`（2、3 号 kp=400） |
| 推力超阈值后目标跟手（跳变式） | `_adjust_target()`、`ADJUST_PUSH_NM`、`ADJUST_RANGE_RAD`，即 lift `--adjust` |
| 轻手推保持 + 重力前馈学习 | teach-hold 分支（`teach_hold`），`TEACH_PUSH_NM`、`TEACH_HOLD_KD`、`TEACH_FF_*` |
| 纯阻尼（kp=0，只有 kd） | `TEACH_KD`、`teach_with_damping()`、`damp_joint()`。**重力关节不能用来保持** |
| 1 号自由转 | lift hold 中 `kp_cmd = kd_cmd = 0`（`name == "joint1"`） |
| 下坠检测 | `TEACH_CATCH_RAD_S`、速度窗口 `TEACH_SPEED_WINDOW_S` |
| 离开保持 / 返回 / 渐松 / 失能 | depart（`LIFT_DEPART_S`，以 `sent_cmd`/`sent_kd` 为交接基线）、`_return_route()`（示教走廊反走 + `hand_path` 实测轨迹回放校验 + 退化接入）、上行 `_travel_route()`（捷径，非碰撞验证）、`_way_back()`（上行中止原路退回，锚定实测位在已到达走廊段的投影）、fade（`LIFT_FADE_S`）、`_freeze_target()`（逐关节有界保载）、`_shutdown_many()`、诊断环形缓冲 `_dump_lift_diag()` |
| 夹爪开合与堵转 | `GRIPPER_*` 常量，lift hold 进入时的夹爪段 |
| 运动锁 | `_refuse_unverified_motion()`。**不得绕过** |

### 门禁式准备（`scripts/rs_prepare.py`）
| 功能 | 位置 |
|---|---|
| 起推 + 限速跟随（武装按“误差自冻结点增长”判定，跳闸阈值 3×band+3°） | `Preparation` 手推段，`HAND_*` 常量 |
| 锁存停止语义、相机心跳 | `Preparation.pause()`、`camera_status()` |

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
| 运动学 / IK / 碰撞 | `scripts/rs_kinematics/` |
| IK 多候选 / 抓取候选排序 / 路径评估（离线） | `rs_kinematics/solve.py`：`solve_ik_candidates`、`task_jacobian`（缩放任务雅可比，`TASK_POS_SCALE_M`）；`rs_kinematics/grasp.py`：`evaluate_grasp`（pre×view 组合、统一 deadline、合并秩门）、`ApproachSpec`、`GraspPolicy`、`check_route`；CLI `grasp` 子命令 |

## 3. 验证

```bash
./rs test        # rs_kinematics（rebot-ros）+ bringup/prepare/vision 离线套件（rebot）
```
新功能必须带离线测试（假电机或合成数据），已有测试必须全部通过。

## 4. 安全底线（电机相关）

- 详见 `docs/运动保护-20261025.md`、`docs/rs_prepare.md`。
- 重力关节（2、3、5 号）禁止用 kp=0 的纯阻尼做保持。
- 不要靠加大 kd 来制造阻尼感：固件速度回读比例不准，kd 大了会抖。
- 软件保持不等于硬件急停，独立支撑必须在位。
- 新的运动行为要先离线测试，再在有支撑的条件下逐个关节做实机验证。
