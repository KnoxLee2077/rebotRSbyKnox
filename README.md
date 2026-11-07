# ReBotRS

reBot Arm B601-RS（散件组装）项目仓库。**当前是只保留官方代码与真机配置的干净基线**——应用层自写代码已于 2026-11-07 全部移除（`backup/pre-purge-20261107` 可回查），后续开发直接基于 `reference/` 官方体系继续写。

## 布局

| 目录 | 内容 |
| --- | --- |
| `reference/` | 官方上游快照：`reBotArm_control_py`（整臂 SDK + GravityCompensation + URDF/RS）、`reBotArmController_ROS2`、`reBot-DevArm-Grasp`（YOLOE 视觉抓取）、`lerobot-*`、`rebot_control`、`RobstrideSDK` |
| `third_party/motorbridge` | Rust + C ABI + Python 电机底层驱动完整源码 |
| `config/` | 真机配置：`rebotarm_rs.yaml`（电机/组/重力补偿 profile）、`rs_lift_path.json`（标零后折叠位/观察位）、`ros2_rs_hardware.yaml`、`rebotarm_hardware_rs.yaml` |
| `scripts/` | 仅基础设施：`can_up_linux.sh`、`99-pcan-rs.rules`、`scan_rs_motors.py`（只读扫描）、`verify_sources.py`（上游完整性校验）、`ros2_driver.sh`、`build_linux.sh`、`check_cpp_linux.sh` |
| `tools/` | `check_env.py`（环境自检）、`link_ros2_ws.sh`（ROS2 工作空间软链）、`rebot-automount/`（`/mnt/rebot` 固定挂载）、`motorbridge-studio/`（官方上位机） |
| `src/sdk_info.cpp` + `CMakeLists.txt` | MotorBridge C++ ABI 检查/构建壳 |
| `provenance/` + `archive/` | 上游快照锁定清单与历史归档（verify_sources 校验对象） |
| `environments/` | conda 环境与依赖记录 |
| `docs/` | 挂载恢复、ROS2、运动保护、接机/验证记录等留存文档 |

## 环境

- 运行：`/home/knox/miniforge3/envs/rebot/bin/python`（motorbridge、pinocchio、pyorbbecsdk、torch、ultralytics、cv2、scipy、yaml）
- ROS2/对照：`/home/knox/miniforge3/envs/rebot-ros/bin/python`（rclpy）
- 系统 `git` 已移除：用 `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`

## 常用命令

```bash
python tools/check_env.py                 # 环境/挂载自检
python scripts/verify_sources.py          # 12 个上游快照完整性
bash scripts/can_up_linux.sh              # can0 拉起
python scripts/scan_rs_motors.py          # 无力矩扫电机 ID
```

回滚查询：`git show backup/pre-purge-20261107`（清空前全量）、`git show backup/pre-refactor-20261107`（重构前基线）。
