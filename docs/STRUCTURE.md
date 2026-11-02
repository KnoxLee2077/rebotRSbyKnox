# 目标项目结构与迁移方案

原则：保留合理现有结构，每模块一个维护点，旧入口用薄包装兼容，
不搬动仍可用的文件，不把安装产物当源码。

## 目标结构（卷恢复后在 rebotRS 内逐步落地）

```
rebotRS/
  README.md              项目总览+快速开始（简明）
  PROJECT_STATUS.md      功能状态表（见 docs）
  rs                     统一入口（同 staging/entry/rs）
  docs/
    architecture.md      模块关系、坐标系
    environments.md      三个 conda env 的分工与依赖清单
    mount_recovery.md    卷解锁/挂载/验证步骤
    hardware.md          电机 ID、CAN、相机型号与接线
    calibration.md       手眼/ArUco/标定文件格式
    operations.md        实机操作安全流程
    troubleshooting.md   CAN/相机/环境故障排查
  scripts/               命令行入口（保持现有薄入口）
    rs_bringup.py        实机：scan/read/teach/lift/stand/damp/pose
    rs_prepare.py        实机：门禁式准备（可选）
    rs_three_view.py     相机三视图
    rs_cam_view.py       腕部深度
    rs_object_view.py    物体分割/测量
    insta360_view.py     全局相机
    bench_ik.py          IK 基准（自 staging 迁入）
    rs_kinematics/       共享运动学包（自 staging 迁入）
      model.py mapping.py solve.py collision.py
      handeye.py path.py preview.py cli.py
    vision/              视觉共享模块（现有）
  src/                   （后续）需要共享的非脚本模块——现阶段少搬
  config/
    rs_lift_path.json    示教路径（用户数据，入 Git）
    rebotarm_rs.yaml     硬件/增益配置
    default.yaml         视觉/标定配置（如存在）
  models/
    RS/                  URDF + 碰撞 STL 的唯一维护源
      ReBot_Arm_RS.urdf  （从上游/lerobot 拷贝并注明版本）
      meshes/shared/*.STL
    README.md            模型来源、版本、校验哈希
  calibration/
    README.md            标定文件格式说明
    examples/            示例 npz 结构（假数据）
    （真实标定文件 .npz 默认不入 Git——见 GIT_PLAN）
  ros2/
    README.md            与 ~/rebot_ros2_ws 的接入方式
    或 src/ 软链接到此维护（见 ROS2.md 决策）
  reference/             上游源码（不动，注明来源+许可证）
    reBotArm_control_py/
    reBotArmController_ROS2/
    reBot-DevArm-Grasp/
    lerobot-robot-seeed-b601/
  third_party/           必须随源码走的第三方小件（如需）
  tests/
    test_*.py            现有 + 迁入的 rs_kinematics 测试
  tools/
    check_env.py         环境/挂载/设备检查（自 staging）
  environments/
    rebot.yml            conda env export（精简手维清单）
    rebot-ros.yml
    README.md            重建步骤、版本锁定说明
  archive/
    camera_tools/        ~/camera_tools 历史副本迁入并注明
    arm_traj_*.json      旧导出（确认无用后）
  data/ logs/ outputs/   运行数据——gitignore，不入库
  .gitignore
```

## 迁移表（旧 → 新，含回滚）

| 原位置 | 新位置 | 动作 | 兼容入口 | 回滚 |
|---|---|---|---|---|
| `staging/rs_kinematics/` | `rebotRS/scripts/rs_kinematics/` | rsync 拷入 | `python -m rs_kinematics.cli`（在 scripts 下加 sys.path 或直接包引用） | 删目录即可 |
| `staging/tests/test_rs_kinematics.py` | `rebotRS/tests/` | 拷贝 | `python -m unittest tests.test_rs_kinematics`（PYTHONPATH=scripts） | 删文件 |
| `staging/scripts/bench_ik.py` | `rebotRS/scripts/` | 拷贝 | `python3 scripts/bench_ik.py` | 删文件 |
| `staging/tools/check_env.py` | `rebotRS/tools/` | 拷贝 | `rs check` / 直接运行 | 删文件 |
| `staging/entry/rs` | `rebotRS/rs` + `~/bin/rs` 软链 | 拷+软链 | `rs` 命令全局可用 | 删软链 |
| `~/camera_tools/*.py` | `rebotRS/archive/camera_tools/` | **拷入归档，原件保留** | `rs cam` 优先项目脚本，备份只在卷断时用 | — |
| `~/cam3view.sh` | `rebotRS/scripts/cam3view.sh` | 拷入；`~/cam3view.sh` 改一行 exec 指向项目版（或保留原样） | 用户原有习惯命令仍可用 | 恢复原件 |
| ROS2 install URDF/meshes | `rebotRS/models/RS/` | **真源迁入**；`rs_kinematics.DEFAULT_URDF` 改指；ROS2 bringup 保持 ament 引用 | 模型查找顺序：项目 models/ → env var → install 副本 | 改回路径常量 |
| `~/下载/arm_traj_*.json` | `archive/` 或用户确认后删 | 人工确认 | — | — |

## 每个模块的唯一维护位置（防止多处改漂）

| 功能 | 唯一维护源 | 其他副本性质 |
|---|---|---|
| 电机/示教/启动 | `rebotRS/scripts/rs_bringup.py` | 无副本 |
| 三视图 | `rebotRS/scripts/rs_three_view.py` | `camera_tools` 版=归档历史 |
| 深度视图 | `rebotRS/scripts/rs_cam_view.py` | 同上 |
| FK/IK | `rebotRS/scripts/rs_kinematics/` | staging 版=开发期副本（迁移后删） |
| ROS2 包 | `rebotRS/reference/reBotArmController_ROS2/src/`（当前事实）或迁 `rebotRS/ros2/` | `~/rebot_ros2_ws/src/` 只放软链接 |
| RS URDF | `rebotRS/models/RS/` | ROS2 install 副本=构建产物 |
| 手眼标定 | `rebotRS/calibration/`（真文件另存） | — |

## 暂不做的事（本轮范围外）

- 不把 `rs_object_view.py`/`vision/` 拆包重构（功能仍在演化）。
- 不把 reference/ 上游源码挪出 reference（保持来源清晰）。
- 不迁 SAM 权重到 Git（见 GIT_PLAN 的外部资源方案）。
- 不动 ROS2 ws 的 install/build/log（可重建产物）。
