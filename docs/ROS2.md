# ROS2 工作区关系

**2026-11-01 状态：卷已恢复挂载，src/ 三个软链接已复活可用。**
下面记录的是布局与关系；卷再断时软链会再次断开（`rs check` 会标明）。

## 现状

- 工作区：`/home/knox/rebot_ros2_ws`（build/install/log/src/third_party）
- ROS 版本：**Jazzy**，conda `rebot-ros` 环境（robostack），`ROS_DISTRO=jazzy`
- `src/` 下只有 **3 个软链接**，指向卷上源码（卷断时会变断链，不是"空目录"）：

```
rebotarm_bringup     -> /media/knox/新加卷/rebotRS/reference/reBotArmController_ROS2/src/rebotarm_bringup
rebotarmcontroller   -> /media/knox/新加卷/rebotRS/reference/reBotArmController_ROS2/src/rebotarmcontroller
rebotarm_msgs        -> /media/knox/新加卷/rebotRS/reference/reBotArmController_ROS2/src/rebotarm_msgs
```

- **不是"src 是空的"**——是链接目标不可达。CMakeCache 证实
  `rebotarm_msgs` 从 `ws/src/rebotarm_msgs`（当时还是活的软链）ament_cmake 构建。
- `install/` 产物大多自包含可读：URDF/STL（symlink_install 的分享文件是
  真拷贝或指向 build 产物）、msgs idl（指向 build）、Python 包 .py 是真文件。
- `hardware_manager.py` 运行时依赖 `third_party/reBotArm_control_py`（卷上）
  ——**卷断时 ROS 节点本来就起不来**，不是新问题。

## 服务/消息（install 实测）

- `rebotarm_msgs/srv/MoveToPoseIK.srv`：`Pose → {success, message, q_solution[]}`
- srv: SetZero / SetGripper / GripperCommand；action: MoveToPose；msg: JointPosVelCmd/JointMitCmd/ArmStatus/JointMotorState
- `rebotarmcontroller` 节点：reBotArmController、MoveToPose、MoveTo、
  GravityCompensation、GripperControl、**FakeRsDriver**（离线可用的假驱动）
- `move_to_pose_ik()` → `_endpos_ctrl.move_to_ik()`：实例化会初始化 RebotArm
  → **禁止在离线/无硬件时调用**

## 环境加载与离线检查（不允许动机械臂）

```bash
# 环境
source /home/knox/miniforge3/etc/profile.d/conda.sh
conda activate rebot-ros          # 自带 ROS2 Jazzy
source /home/knox/rebot_ros2_ws/install/local_setup.bash

# 离线检查（不起任何硬件节点）
ros2 interface show rebotarm_msgs/srv/MoveToPoseIK
ros2 pkg list | grep rebotarm
ros2 pkg prefix rebotarm_bringup
ros2 pkg executables rebotarmcontroller    # 只列入口，不启动

# FakeRsDriver 是设计好的离线假驱动——跑前确认其不打开 can0
ros2 run rebotarmcontroller FakeRsDriver   # 需确认其不打开 can0 后再跑
```

## 重建（install/build 是可重建产物）

```bash
cd /home/knox/rebot_ros2_ws
conda activate rebot-ros
colcon build --symlink-install        # 或 ament_cmake 流程（msgs 是 cmake 包）
# 不要删 install/ 再构建；构建失败时旧产物仍能读
```

注意：`rebotarm_msgs` 是 **ament_cmake** 包，其余 Python 包走
ament_python——混构建时按包分别确认；当前 install 是 symlink_install，
源码在卷上，**卷断时不要重新 build**（会把 install 变成断链）。

## 决策建议

## 决策建议（卷恢复后执行）

1. 包源码继续留在 `reference/reBotArmController_ROS2/src/`（上游目录），
   还是迁到 `rebotRS/ros2/`（自管目录）？——看这些包是否已被本地魔改：
   对比上游 git 历史/版本号后定。**迁移前不删 reference 里的源**。
2. `~/rebot_ros2_ws/src/` 保持软链即可（无论源码在哪，工作区只链接）。
3. URDF/网格真源迁 `rebotRS/models/` 后，bringup 的 `urdf_path` 从
   `package://` 改为统一引用，或在模型目录和包之间放一层拷贝脚本。
