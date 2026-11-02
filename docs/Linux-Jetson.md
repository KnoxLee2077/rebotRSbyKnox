# Linux / Jetson 构建部署

主项目不依赖 ROS2，使用 MotorBridge 的 C++17 接口、C ABI 和 Rust 底层。RS 走 Linux SocketCAN，不能照搬旧 DM 的串口桥入口。硬件与软件版本选择应在购买前让卖家提供已验证组合。

## 环境

Linux PC 可使用原生 Ubuntu；Jetson 使用该型号支持的 JetPack / Jetson Linux。PC 的 x86_64 二进制不能直接复制到 aarch64 Jetson，必须在对应平台重新构建。WSL 本次仅用于离线编译，未验证 USB-CAN、时序或接机。

开发依赖：C++17 编译器、CMake >= 3.16、Python3、pkg-config，以及 Rust 稳定工具链 / Cargo。可在目标 Ubuntu 上按需安装：

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config python3 curl ca-certificates git
```

Rust 按 [官方安装文档](https://www.rust-lang.org/tools/install) 安装。项目使用上游 `Cargo.lock` 和 `--locked`。首次 Cargo 构建需要联网获取锁定的依赖；源码包不含全部依赖缓存。

## 构建

将完整目录复制到 Linux，例如 `~/ReBotRS`：

```bash
cd ~/ReBotRS
bash scripts/check_cpp_linux.sh
bash scripts/build_linux.sh
./build/rs-cpp/bin/rebotrs_sdk_info
```

第一条脚本无需 Cargo，只编译 C++ 目标文件。第二条会构建 Rust ABI、链接 SDK 元数据程序并运行无硬件 CTest。两个脚本均不设置 CAN、不运行电机示例。小内存机器可设置 `REBOTRS_BUILD_JOBS=1`。

完整构建通过后可安装到用户目录：

```bash
cmake --install build/rs-cpp --prefix "$HOME/.local/rebotrs"
"$HOME/.local/rebotrs/bin/rebotrs_sdk_info"
```

安装包含 C++ 头文件、C ABI 头文件和本机 `.so`；程序使用相邻 `../lib`。自己的 C++ 应用仍需链接 motor_abi。

## USB-CAN 与 Jetson

要求适配器的具体型号/固件在目标系统下支持 SocketCAN、29 位扩展帧和 1 Mbps。不是所有“USB 转 CAN”都能直接出现 `can0`，也不能用“能出串口”证明兼容。

官方教程的 PCAN 路径涉及 `peak_usb`。Jetson 是否自带驱动取决于内核；外部 PEAK 驱动要匹配该 JetPack 内核，并选 netdev / SocketCAN 接口。不要盲目卸载已有驱动或照搬其他型号内核模块。使用 USB-CAN 不需要配置 Jetson 原生 CAN 引脚。

## ROS2 可选层

按 [RS ROS2 教程](https://wiki.seeedstudio.com/cn/rebot_arm_b601_rs_ros2_integration/) 准备对应 ROS2 版本，并依据仓库 README 安置 `reBotArm_control_py`。截至 2026-10-20，Seeed ROS2 教程主推 Ubuntu 24.04 / Jazzy / Python 3.12，但本项目固定的 [SDK 元数据](https://github.com/Seeed-Projects/reBotArm_control_py/blob/main/pyproject.toml) 仍要求 `>=3.10,<3.12`；Python 3.12 下常规 pip 安装会因版本声明拒绝。教程同时列出 Ubuntu 22.04 / Humble / Python 3.10 作为参考组合，和当前 SDK 声明相符。若采用 Jazzy，请先取得 Seeed 对应的 SDK 版本或书面兼容说明，不要只删改 `requires-python` 后就假定运行兼容。

原仓库默认 `default_model: dm`。本项目有 RS 配置副本，但它不会自动生效。完成首次接机检查后，实际启动需显式指定，例如：

```bash
# 此命令连接硬件并可能使能保持；不是离线验证命令。
ros2 launch rebotarm_bringup driver.launch.py model:=rs channel:=can0   hardware_config:="$HOME/ReBotRS/config/ros2_rs_hardware.yaml"
```

按实际目录改路径。Python SDK 的 `urdf_path` 按 SDK 的路径规则解析，不能因把配置复制到根目录就假定资源自动可见。采用模型自带 RS URDF，核对安装方向和零点。

## 主控与模型计算分工

机械臂通信、控制循环和超时处理留在本地 Linux 主控；电脑可负责开发、数据管理与模型训练/推理，通过网络交换状态和目标。Jetson 型号未知，不能承诺所有模型都能在其上运行。普通 Linux/Jetson 加上 USB-CAN 也不自动提供硬实时保证。

买电脑要分别验证：USB-CAN/相机驱动、ROS2 与系统版本、具体模型的 GPU 后端，以及实际推理延迟。ARM 架构本身不排斥 Linux/ROS2；Windows ARM 的包和驱动兼容性需要逐项核对。
