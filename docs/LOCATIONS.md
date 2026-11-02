# 文件位置总表

**2026-11-01 更新**：卷已恢复，`rs_kinematics` 已从 staging 迁入
`scripts/rs_kinematics/`；与上游 `kinematics` 数值对照完成（FK 逐位一致、
IK Δq≤0.25°）。staging 目录保留为开发副本，维护源在项目内。
原始盘点记录保留在下表。

| 功能 | 当前实际路径 | 类型 | 指向/来源 | 依赖环境 | 验证状态 | 计划归属 |
|---|---|---|---|---|---|---|
| 电机通信/示教/启动保持 | `rebotRS/scripts/rs_bringup.py` | 维护源码 | 项目（⚠️卷下） | 系统 python3 + CAN | **实机已验证**（lift 成功 1 次） | `scripts/` |
| 受控准备/门禁 | `rebotRS/scripts/rs_prepare.py` | 维护源码 | 项目 ⚠️ | rebot env | 离线测试过，实机只到门禁 | `scripts/` |
| 三视图（腕RGB+深度+全局） | `rebotRS/scripts/rs_three_view.py` | 维护源码 | 项目 ⚠️ | rebot env | 实机运行成功 | `scripts/` |
| 腕部深度视图 | `rebotRS/scripts/rs_cam_view.py` | 维护源码 | 项目 ⚠️ | rebot env | 实机运行过 | `scripts/` |
| 物体分割/深度测量 | `rebotRS/scripts/rs_object_view.py` + `scripts/vision/` | 维护源码 | 项目 ⚠️ | rebot env | 离线测试 112 项过；SAM 路径未跑通（无 sam2 包） | `scripts/` |
| 全局相机预览 | `rebotRS/scripts/insta360_view.py` | 维护源码 | 项目 ⚠️ | rebot env | 用过 | `scripts/` |
| 三视图 gstreamer 版 | `/home/knox/cam3view.sh` | 独立工具 | 本机 | gstreamer 系统包 | 用过（IR 占位非真深度） | `scripts/` 或 tools/ |
| 相机脚本备份 | `/home/knox/camera_tools/{rs_three_view,rs_cam_view}.py` | 历史副本 | 卷断时从编辑历史恢复 | rebot env | 副本，内容可能与卷上版本漂移 | `archive/`（注明来源） |
| 示教路径 | `rebotRS/config/rs_lift_path.json` | 用户数据 | 项目 ⚠️ | — | lift 实机用过 | `config/` |
| 硬件配置 | `rebotRS/config/rebotarm_rs.yaml` | 配置 | 项目 ⚠️ | — | 生效中 | `config/` |
| FK/IK/碰撞/手眼/路径 | `scripts/rs_kinematics/` | **维护源码（已迁入）** | 本地新建 | rebot-ros env | 50 测试过；与上游 FK 逐位一致、IK Δq≤0.25° | `scripts/rs_kinematics/` |
| IK 测试 | `tests/test_rs_kinematics.py` | 维护源码 | 本地 | rebot-ros | 50 过 | `tests/` |
| IK 基准 | `scripts/bench_ik.py` | 维护源码 | 本地 | rebot-ros | 可复跑 | `scripts/` |
| 环境检查 | `tools/check_env.py` | 维护源码 | 本地 | rebot-ros | 已跑 | `tools/` |
| 统一入口 | `rs`（项目根） | 维护源码 | 本地 | bash | check/fk/path/test 已验证 | 项目根 + ~/bin 软链（可选） |
| ROS2 包源码 | `rebotRS/reference/reBotArmController_ROS2/src/{rebotarm_bringup,rebotarmcontroller,rebotarm_msgs}` | 上游/维护（未知） | 项目 ⚠️，被 `~/rebot_ros2_ws/src/` 三个软链接引用 | rebot-ros (ROS2 Jazzy) | 构建产物证明曾可用 | `ros2/`（明确维护关系） |
| ROS2 构建产物 | `/home/knox/rebot_ros2_ws/{build,install,log}` | 生成产物 | colcon，源=卷上 src 软链 | rebot-ros | install 可读（idl/urdf/meshes 在本地） | 不入 Git，可重建 |
| 上游电机 SDK | `rebotRS/reference/reBotArm_control_py` | 上游源码 | 项目 ⚠️ | python3.11+pin+motorbridge | 只读参考，未实例化 | `reference/`（不动） |
| 上游抓取参考 | `rebotRS/reference/reBot-DevArm-Grasp` | 上游源码 | 项目 ⚠️ | 官方环境 | ArUco PDF 已验证内容 | `reference/`（不动） |
| lerobot 参考 | `rebotRS/reference/lerobot-robot-seeed-b601` | 上游源码 | 项目 ⚠️ | lerobot env | 有 RS URDF 副本 | `reference/` |
| SAM2 权重 | `/home/knox/models/sam2/sam2.1_hiera_tiny.pt` (156MB) | 模型权重 | 本机 | — | ⚠️ 权重在但 sam2 包未装 | `models/`（不入 Git，记录哈希） |
| 相机快照输出 | `~/Pictures/rebot-cameras` | 运行数据 | 本机 | — | 自动生成 | 不入 Git |
| 单点轨迹导出 | `~/下载/arm_traj_sequence_20261026_120633.json` | 历史数据 | 本机 | — | 单点全零，非 bring-up 路径 | `archive/` 或删（确认后） |

## 环境分工（实测核实）

| 环境 | python | 关键依赖（实测） | 用途 |
|---|---|---|---|
| `rebot` | 3.12 | pyorbbecsdk、motorbridge 0.5.6、cv2 | 相机（Orbbec/深度）、电机 SDK、视觉预览 |
| `rebot-ros` | 3.12 | ROS2 Jazzy (robostack)、pinocchio 4.1.0、hppfcl、matplotlib | ROS2、FK/IK、碰撞、离线运动学 |
| `rebot-sam` | 3.12 | **空**（torch 未装） | 预留分割环境——当前不可用 |
| 系统 python3 | 3.12 | minimal | rs_bringup.py（只需 socketcan+stdlib） |

## 模型资源定位规则（重要）

- RS URDF + 碰撞 STL 的**源**在卷上 `rebotRS/models/`（待建）或
  `reference/lerobot-robot-seeed-b601/.../00-arm-rs_asm-v3.urdf`；
- **当前可读副本**在 `~/rebot_ros2_ws/install/rebotarm_bringup/share/...`——
  这是安装产物，不是维护源码；
- `rs_kinematics/model.py` 的 `DEFAULT_URDF` 现在指向 install 副本，
  `model.info` 记录路径；卷恢复后应切换为项目 `models/` 真源，
  ROS2 bringup 改为引用同一文件（单一维护点）。

## Git 状态

`rebotRS` 是 git 仓库（分支 `codex/rebot-dm`，**0 提交**——init 后从未
提交；2463+ 上游文件全部 untracked）。注意 NTFS 挂载会触发
"dubious ownership"，用 `git -c safe.directory=/media/knox/新加卷/rebotRS`
单次绕过，不改全局配置。staging/camera_tools/ros2_ws 仍非仓库。
