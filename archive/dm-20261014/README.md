# ReBotDM

面向 reBot B601-DM 的独立开发项目。目标部署环境：Linux PC（x86_64）或 Jetson Linux（aarch64）。本目录可以整体复制到目标机器，不依赖原来的 DofbotPro 项目。

## 代码完整吗？

**是完整的上游源码快照，不是只摘取几个 C++ 文件。** 四个仓库的文件清单已与 GitHub 对应 commit 核对，并提供逐文件 Git blob SHA-1 校验：

| 目录 | 文件数 | 用途 |
| --- | ---: | --- |
| `third_party/motorbridge/` | 382 | 主控制库完整仓库：C++17 接口、C ABI、Rust 内核、协议、示例和测试 |
| `reference/DM_Motor_Control/` | 5 | 完整的社区纯 C++ 达妙驱动，用于参考串口与协议实现 |
| `reference/reBotArm_control_py/` | 160 | 官方整臂 Python SDK、DM 配置和 URDF |
| `reference/reBotArmController_ROS2/` | 206 | 官方 ROS2 启动层、接口、模型和示例 |

完整源码不等于已经完成实机适配。当前项目提供固定版本的依赖源码、编译入口和不连接硬件的 SDK 检查程序；真正的七电机通信、零点、限位和运动验证，需要购买后在实际设备上完成。

MotorBridge 的 C++ 接口底层是 Rust，编译主项目需要 Cargo。社区 `DM_Motor_Control` 是纯 C++，但其电机枚举、示例参数和整臂功能尚未适配为本项目主驱动。

纯 C++ 源码原版在 GCC 13 下缺少标准头文件，已增加 [兼容构建入口](legacy/CMakeLists.txt)，在编译时补齐头文件而不修改上游快照。独立构建命令见部署说明。

## 快速开始

先在目标 Linux / Jetson 机器上完成 [环境与部署说明](docs/Linux-Jetson.md)，然后在项目根目录执行：

```bash
python3 scripts/verify_sources.py
bash scripts/build_linux.sh
./build/cpp/bin/rebotdm_sdk_info
```

默认构建与测试只读取 SDK 的版本和能力描述，不打开串口、不构造电机控制器。首次 Cargo 构建需要联网下载 `Cargo.lock` 中锁定的依赖；第三方工具链、Cargo 依赖缓存和外部厂商二进制库不等同于本包内的仓库源码。

## 代码入口

- [C++ 控制接口](third_party/motorbridge/bindings/cpp/include/motorbridge/motorbridge.hpp)：`Controller`、`Motor`、`send_mit()`、`send_pos_vel()` 等。
- [C ABI](third_party/motorbridge/motor_abi/include/motor_abi.h)：连接 C++ 与 Rust。
- [达妙 USB-CAN 串口桥](third_party/motorbridge/motor_core/src/dm_serial.rs)：串口收发。
- [达妙协议](third_party/motorbridge/motor_vendors/damiao/src/protocol.rs)：控制和反馈帧。
- [纯 C++ 达妙实现](reference/DM_Motor_Control/damiao.h)：`Motor_Control` 与 MIT 编码。
- [B601-DM 配置参考](config/rebotarm_dm.yaml)：原样复制官方 SDK 配置，供后续应用使用；当前 `sdk_info` 不读取该文件。
- [当前项目入口](src/sdk_info.cpp)：无硬件 SDK 检查，后续自己的应用代码放在 `src/`。

标配达妙串口桥的入口是 `Controller::from_dm_serial(port, 921600)`，与 `Controller("can0")` 的 SocketCAN 路线不同。购买后需要核对实际附带的转接板类型。

## 实机启动前

详见 [首次接机与代码注意点](docs/首次接机.md)。原始示例包含使能、模式切换、参数保存或位置命令，默认构建不包含这些硬件示例。官方 ROS2 驱动也会在启动时使能并进入保持控制，退出流程可能包含回零运动。

## 版本与来源

- 本次源码下载日期：2026-10-14；完整 commit 和逐文件清单见 [upstream-lock.json](provenance/upstream-lock.json)。
- [MotorBridge](https://github.com/motorbridge/motorbridge)，本次源码版本 0.5.6，遵循其 [MIT 许可证](third_party/motorbridge/LICENSE)。
- [DM_Motor_Control](https://github.com/cmjang/DM_Motor_Control)、[整臂 SDK](https://github.com/Seeed-Projects/reBotArm_control_py)、[ROS2](https://github.com/Seeed-Projects/reBotArmController_ROS2) 保留原始文件；许可信息以各自上游为准，不能套用 MotorBridge 的许可证。
- 上游源码通过 GitHub API 按 commit 下载，不包含 Git 提交历史。本项目新增的构建文件位于根目录、`scripts/`、`src/`，上游内容未修改。
- 已完成和未完成的验证见 [验证记录](docs/验证记录.md)。
