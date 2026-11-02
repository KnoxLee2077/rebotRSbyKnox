# ROS2 工作区关系

**2026-11-02 状态：软链已按新挂载点重建并验证；上游源码经 `verify_sources.py`
证实与锁定 commit 逐字节一致（12/12 快照），reference/ 保持只读上游镜像。**

## 唯一源码位置（已决策）

`~/rebot_ros2_ws/src/` 的三个包**唯一源码**是

```
<项目>/reference/reBotArmController_ROS2/src/{rebotarm_bringup,rebotarmcontroller,rebotarm_msgs}
```

——它们是**上游镜像**（`provenance/upstream-lock.json` 逐字节锁定），不是
本地维护源码。若哪天需要本地改动 ROS2 包，先复制到自管目录再改，
**不得**在 reference/ 里就地改并仍声称是上游快照。

`third_party/reBotArm_control_py -> <项目>/reference/reBotArm_control_py`
同理：上游镜像。`hardware_manager.py` 运行时读它，**卷断时 ROS 节点本来
就起不来**，不是新问题。

## 软链接入（可重生成）

```bash
./rs ros2-link        # = bash tools/link_ros2_ws.sh
```

脚本做的事：

1. 哨兵检查——项目文件缺一个就拒绝（卷没挂载/路径错时明确失败，
   绝不在空目录重建项目）；
2. 只替换**软链接**，指向真实目录/文件会拒绝（不会覆盖本地修改）；
3. 生成后逐个 `[ -e ]` 验证。

工作区路径可用 `REBOT_ROS2_WS` 覆盖（默认 `~/rebot_ros2_ws`）。

## 现状（2026-11-02 实测）

- 工作区：`/home/knox/rebot_ros2_ws`（build/install/log/src/third_party）
- ROS 版本：**Jazzy**，conda `rebot-ros` 环境（robostack），`ROS_DISTRO=jazzy`
- `src/` 三个软链接 → 卷上 `reference/reBotArmController_ROS2/src/*`（当前经
  `新加卷1` 挂载点；卷名会变，链接按生成时的解析路径）
- `install/` 产物自包含可读；`rebotarm_msgs` 是 ament_cmake 包，其余 Python 包
  走 ament_python，symlink-install 构建

## 服务/消息（install 实测）

- `rebotarm_msgs/srv/MoveToPoseIK.srv`：`Pose → {success, message, q_solution[]}`
- srv: SetZero / SetGripper / GripperCommand；action: MoveToPose；
  msg: JointPosVelCmd/JointMitCmd/ArmStatus/JointMotorState
- `rebotarmcontroller` 节点：reBotArmController、MoveToPose、MoveTo、
  GravityCompensation、GripperControl、**FakeRsDriver**（离线可用的假驱动）
- `move_to_pose_ik()` → `_endpos_ctrl.move_to_ik()`：实例化会初始化 RebotArm
  → **禁止在离线/无硬件时调用**

## 环境加载与离线检查（不允许动机械臂）

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate rebot-ros          # 自带 ROS2 Jazzy
source ~/rebot_ros2_ws/install/local_setup.bash

ros2 interface show rebotarm_msgs/srv/MoveToPoseIK
ros2 pkg list | grep rebotarm
ros2 pkg prefix rebotarm_bringup
ros2 pkg executables rebotarmcontroller    # 只列入口，不启动
```

## 重建（install/build 是可重建产物）

```bash
cd ~/rebot_ros2_ws          # 或任何 REBOT_ROS2_WS 指向的工作区
conda activate rebot-ros
colcon build                # 普通拷贝安装
```

**`--symlink-install` 当前不可用**：setuptools ≥80 移除了
`setup.py develop --editable`（rebot-ros 装的是 84.2.1）。2026-11-02 在
独立工作区 `~/rebot_ros2_ws_verify` 实测：普通 `colcon build` 3/3 包过，
pkg/executables/srv/导入全部验证。**卷断时不要 build**——软链目标
不可达；`./rs check` 的 `src/*` 行会显示 broken。
构建顺序：`rebotarm_msgs`（ament_cmake）→ 两个 ament_python 包。
