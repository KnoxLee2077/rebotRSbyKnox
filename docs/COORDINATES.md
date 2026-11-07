# 坐标系与角度关系（RS）

## 帧链（URDF，实测 pinocchio）

```
base_link ──joint1──> link1 ──joint2──> link2 ──joint3──> link3
        ──joint4──> link4 ──joint5──> link5 ──joint6──> link6
        ──j_gripper_end(固定)──> gripper_end(TCP)
        ──gripper_joint1/2(移动副)──> gripper_left/right
```

- **base_link**：底座中心（桌面高度需实测，约 -0.075m 处是安装面——
  `Scene.tabletop(z)` 传实测值，不要猜）。
- **link6**：腕法兰。腕部相机支架固定在这里——**相机几何不在 URDF**。
- **gripper_end**：TCP。法兰→TCP 固定变换 0.16621m + rpy(π,−π/2,0)
  （URDF `j_gripper_end`）。与真实夹爪尖**未尺量**。
- 模型向量 `q_model` 8 维：`[joint1..6, gripper_joint1, gripper_joint2]`；
  臂 API 只用前 6；夹爪 pad 值固定、在限位内校验过。

## 角度关系（最后维护的转换点：`rs_kinematics/mapping.py`，已随应用层移除，
见 `git show backup/pre-purge-20261107:scripts/rs_kinematics/mapping.py`）

```
q_model[i] = SIGN[i] * q_motor[i] + OFFSET[i]     i=1..6
q_motor[i] = (q_model[i] - OFFSET[i]) / SIGN[i]
```

当前 `SIGN=+1, OFFSET=0`（恒等）——**模型侧假设，硬件未验证**。
结构证据：电机零点标在折叠静止位=URDF q=0；示教回放数据方向与 URDF
轴一致。**但没有逐关节实测**——在把它当电机指令用之前，必须：

```bash
rs read            # 只读：记录各关节当前角度
# 手动轻掰单关节，对照 read 读数方向与 URDF 模型旋转方向
```

任何方向/偏置修正只改 mapping.py 一张表，不散落在求解器/视觉/控制里。

## 相机↔机械臂（手眼）

```
T_base_camera(q) = T_base_flange(q) × T_flange_camera
```

- `T_flange_camera` 来自 `hand_eye.npz`（眼在手上）——**当前不存在**。
- npz 严格校验 SE(3)+元数据（source/target frame、camera_frame
  =rgb_optical|depth_optical|camera_body）；旧文件无元数据必须显式
  `assumed_semantics='flange_camera'` 导入，且 `verified=False`。
- 相机点转 base：`camera_point_to_base(q_at_capture, he, p_cam, ...)`
  返回 `CameraConversion{point, sync_status, verified}`——
  **缺标定返回 None，不支持把深度点直接当 TCP 目标**。
- 关节状态必须取**图像同一时刻**的读数（sync_status 校验 dt）。

## 抓取目标构造（待标定后）

腕部深度给的是**相机系表面点**，不是 TCP 目标。正确链条：
相机点 → T_base_camera → base 系点 → 加工具方向+接近距离+夹爪偏置 →
`PoseTarget` → `solve_ik`（seed=当前真实关节角）→
`check_path` 验证到达路径 → 人工确认后才轮到执行器（本轮不接入）。

## 关节限位（URDF）

| joint | 限位 | 备注 |
|---|---|---|
| j1 | ±160° | 底座，lift 保持期可手转（脱离锁定的约定） |
| j2,j3 | 0–180° | 肩/肘，官方 0–220° 范围取更保守 URDF 值 |
| j4,j5 | ±90° | 腕俯仰/偏转 |
| j6 | ±180° | 腕滚转 |
| gripper_j1/j2 | 0–50mm / 0–71.5mm | 移动副，非定位自由度 |

IK 解只落在 URDF 限位内；种子（当前真实位姿）超界直接拒绝。
