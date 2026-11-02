# 最小依赖清单与已验证版本（2026-11-02 实测）

手工依赖声明——不是 `pip freeze` 全量导出，不含账户令牌、不记无效本机
prefix。重建时按"用途"选环境装，不要全塞进一个。

## 三套运行边界

| 环境 | 用途 | 手工声明的最小依赖 | 已验证版本（2026-11-02） |
|---|---|---|---|
| **rebot** (`~/miniforge3/envs/rebot`, py 3.12.15) | 相机/视觉/**电机入口** | `motorbridge` `pyorbbecsdk2` `opencv-python` `numpy` `PyYAML` `scipy`(vision 用) | motorbridge 0.5.6, pyorbbecsdk2 2.0.18, opencv-python 4.10.0.84, numpy 2.5.4, PyYAML 6.0.3, scipy 1.18.1 |
| **rebot-ros** (`~/miniforge3/envs/rebot-ros`, py 3.12.15) | ROS2 Jazzy + 运动学 | robostack `ros-jazzy-*`（见 `ros-jazzy-observed.tsv`）+ `motorbridge` `numpy` `scipy` `matplotlib` `catkin_pkg` `empy` `lark-parser` | rclpy 7.1.12, motorbridge 0.5.6, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2, catkin_pkg 1.1.1, empy 4.2.1, lark-parser 0.12.0 |
| **rebot-sam** | 预留分割 | —（**当前空**，无 torch） | 不可用 |
| 系统 python3 (3.12.3) | 无 | — | **无 motorbridge**：纯离线脚本够用，电机入口已改走 rebot env |

## 构建工具链（MotorBridge Rust/C++）

| 工具 | 用途 | 验证 |
|---|---|---|
| `python3` + `verify_sources.py` | 上游字节校验 | ✅ |
| `cargo` | Rust ABI (`libmotor_abi.so`) | 脚本 `build_linux.sh` |
| `cmake` ≥3.16 + `c++` (C++17) | `build/rs-cpp` + `check_cpp_linux.sh` | 脚本内 `FATAL_ERROR` 门 |
| `colcon` (rebot-ros env) | ROS2 工作区构建 | `~/rebot_ros2_ws` |

## 完整导出与历史记录（非手工声明）

| 文件 | 内容 | 性质 |
|---|---|---|
| `wsl-vision-packages.json` | 旧 `~/armgrasp_yolo` 的 96 项包名/版本 | 历史快照，仅参考 |
| `constraints-vision-{core,display}-wsl.txt` | Linux x86_64/py3.12 视觉约束（无窗口/带窗口二选一） | 同类平台重建参考，非 Jetson 锁 |
| `ros-jazzy-observed.tsv` | rebot-ros 实装 ROS2 包全量 | 完整导出（机器快照），非安装清单 |

## 模型权重（不入 Git）

| 文件 | 来源 | 版本 | SHA-256 | 存放规则 |
|---|---|---|---|---|
| `~/models/sam2/sam2.1_hiera_tiny.pt` (156MB) | facebookresearch/sam2 官方 release | sam2.1 hiera-tiny | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` | 本机 `~/models/`；不进 Git；`config/vision_objects.yaml` `sam.*` 引用；**sam2 包未装，权重当前不可用** |
