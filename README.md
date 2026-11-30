# ReBotRS

reBot Arm B601-RS（散件组装）项目仓库。**主开发线在 `reference/reBot-DevArm-Grasp/`**
（YOLOE 视觉抓取 + 安全退出），控制 SDK 在 `reference/reBotArm_control_py/`。
上游快照按 `provenance/upstream-lock.json` 逐字节校验；本机适配全部登记在
`scripts/verify_sources.py` 的 `ALLOWED_LOCAL_MODS` 与其头部新文件目录里。

本机腕部相机是 **Orbbec Gemini 305**。`orbbec_gemini2` 是沿用的驱动、配置键和
标定目录名，不是硬件型号。运行时以 SDK 报告的设备名为准。该驱动的 `K` 来自当前
彩色流的 SDK `rgb_intrinsic`，`intrinsics.npz` 仅用于读取畸变系数 `D`，手眼外参仍
从主项目的 `config/calibration/orbbec_gemini2/hand_eye.npz` 读取。

## 布局

| 目录 | 内容 |
| --- | --- |
| `reference/reBot-DevArm-Grasp/` | **主项目**（上游快照 + 登记的本机改动）。`scripts/`：`main.py` 抓取主入口、`grasp.py`/`set.py`/`verify_handeye.py`/`tcp_touch_*`/`table_span_measure.py` 等真机脚本 + 36 个 `*_offline_check.py` 离线验证 + 探针工具；`utils/`：safe_exit、teach_lock、ik_session、ik_candidates、smooth_motion、motion_trace、estop、lift_path、base_frame_grasp、rs_kinematics 等 20 个自写模块；`drivers/`（orbbec_gemini2/realsense 相机、grasp_driver 机器人）、`calibration/`、`models/`（YOLOE/yolo11n 权重 + 根目录 `mobileclip2_b.ts`）、`config/default.yaml`（本机全部调参入口） |
| `reference/reBotArm_control_py/` | 整臂 SDK：actuator / kinematics（FK/IK/robot_model）/ dynamics（compute_generalized_gravity）/ controllers（RebotArmEndPose、GravityCompensation）+ `urdf/RS/` |
| `reference/` 其余 | `reBotArmController_ROS2`、`lerobot-seeed`、`lerobot-robot-seeed-b601`、`lerobot-teleoperator-rebot-arm-102`——锁定参考快照，主线不引用 |
| `third_party/motorbridge/` + `build/rust/` | MotorBridge 电机驱动源码（Rust + C ABI + Python 绑定）与本机编译产物 `libmotor_abi.so` |
| `config/` | 真机配置：`rebotarm_rs.yaml`（电机/组/重力补偿 profile）、`rs_lift_path.json`（标零后折叠位/观察位）、`ros2_rs_hardware.yaml`、`rebotarm_hardware_rs.yaml` |
| `scripts/` | 仅基础设施：`can_up_linux.sh`、`99-pcan-rs.rules`、`scan_rs_motors.py`（只读扫描）、`verify_sources.py`（上游完整性校验）、`ros2_driver.sh`、`build_linux.sh`、`check_cpp_linux.sh` |
| `tools/` | `check_env.py`（环境自检）、`link_ros2_ws.sh`、`rebot-automount/`（`/mnt/rebot` 固定挂载）、`motorbridge-studio/`（官方上位机，抓取流程不用） |
| `src/sdk_info.cpp` + `CMakeLists.txt` | MotorBridge C++ ABI 检查/构建壳 |
| `tests/` | 正式测试 7 个（grasp_main_stop、gripper_safety、handeye_solvers、j1_always_free、steepest_grasp、teach_lock、base_frame_grasp） |
| `provenance/` | `upstream-lock.json`：10 个上游快照逐文件 sha 锁定（verify_sources 校验对象） |
| `archive/` | `dm-20261014/`（旧达妙电机项目）、`motorbridge-e2607dc-20261019/`（motorbridge 旧快照） |
| `environments/` | conda 环境与依赖记录 |
| `docs/` | 运动保护、IK 多候选/震颤定位实机流程、J1 可达范围、接机/验证记录等 |

## 上游治理（改 reference/ 必读）

- `python scripts/verify_sources.py` → 对 10 个快照逐文件核对 git blob sha，退出码 0 才算通过
- **改上游快照内的文件**：把路径加进 `ALLOWED_LOCAL_MODS` 并写明硬件原因；**新增文件**：在 `verify_sources.py` 头部注释目录登记一行说明
- 运行日志 `reference/reBot-DevArm-Grasp/Log/` 不入库（该目录内 `.gitignore` 覆盖）；注意部分 `*_offline_check.py` 的回放用例依赖 `Log/ik/<stamp>` 历史数据
- 2026-11-07 之前的自写应用代码在 `backup/pre-purge-20261107` tag，可整段找回，不要凭记忆重写

## 环境

- 运行：`/home/knox/miniforge3/envs/rebot/bin/python`（motorbridge、pinocchio、pyorbbecsdk、torch、ultralytics、cv2、scipy、yaml）
- ROS2/对照：`/home/knox/miniforge3/envs/rebot-ros/bin/python`（rclpy）
- git 不在 PATH：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`（仓库带 LFS hook 但本机无 git-lfs，普通文件提交不受影响）

## 常用命令

```bash
python tools/check_env.py                 # 环境/挂载自检
python scripts/verify_sources.py          # 10 个上游快照完整性
bash scripts/can_up_linux.sh              # can0 拉起
python scripts/scan_rs_motors.py          # 无力矩扫电机 ID
python reference/reBot-DevArm-Grasp/scripts/main.py   # 抓取主入口（见 --help）
```

回滚查询：`git show backup/pre-purge-20261107`（11-07 清空前全量）、`git show backup/pre-refactor-20261107`（重构前基线）。
