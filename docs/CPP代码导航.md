# reBot RS C++ 代码导航

本目录已有完整底层源码。主路线是 MotorBridge 的 C++17 接口 → C ABI → Rust 控制和 RobStride 协议 → SocketCAN。C++ 应用可以直接调用这些接口，但完整构建需要 Rust/Cargo。

## 先看这些文件

| 文件（相对项目根目录） | 用途 |
| --- | --- |
| `third_party/motorbridge/bindings/cpp/include/motorbridge/motorbridge.hpp` | C++ Controller、Motor、使能/失能、MIT 指令、位置/速度指令、状态与参数读写 |
| `third_party/motorbridge/bindings/cpp/examples/robstride_wrapper_demo.cpp` | RS 电机 C++ 调用示例 |
| `third_party/motorbridge/bindings/cpp/README.zh-CN.md` | C++ 接口说明；新状态快照 API 另见同目录英文 README |
| `third_party/motorbridge/motor_abi/include/motor_abi.h` | C ABI 声明，必须与 C++ 头文件和动态库匹配 |
| `third_party/motorbridge/motor_vendors/robstride/src/motor.rs` | RS 控制与反馈处理 |
| `third_party/motorbridge/motor_vendors/robstride/src/protocol.rs` | RobStride 私有协议 CAN 帧编码/解码 |
| `third_party/motorbridge/motor_vendors/robstride/src/registers.rs` | CAN 可访问的参数表 |
| `third_party/motorbridge/motor_core/src` | 控制器、总线、后台接收与状态缓存 |
| `config/rebotarm_rs.yaml` | 官方整臂参数副本，当前根目录 C++ 程序不会自动读取它 |
| `reference/reBotArm_control_py` | 已有整臂运动学、动力学、轨迹与 RS URDF 参考 |
| `reference/reBotArmController_ROS2` | 已有 ROS2 工作空间参考，使用时必须显式选 RS |
| `tools/motorbridge-studio` | 新补的上位机前端，后端网关在 `third_party/motorbridge/integrations/ws_gateway` |

## 本次更新的接口变化

当前固定提交为 `d5700bcd5b7f9355dd2012488d463c3bac982259`。上游仍标记 0.5.6，所以只看版本号不足以区分新旧接口。

- 新状态读取使用 `Motor::get_state_snapshot()`，同时获得反馈状态、反馈时间和序列信息。
- 旧 `robstride_feedback_sequence()` 及对应 C ABI 已移除，不能混用旧动态库。
- 删除了 CAN 不支持的 0x30xx 主机工具专用寄存器读取；参数流改用受支持的 0x70xx 参数。
- 本项目现有 `src/sdk_info.cpp` 未调用移除的接口，它只查询库元数据，不连接硬件。

## 如何验证

```bash
python3 scripts/verify_sources.py
bash scripts/check_cpp_linux.sh
```

这两步验证源码和 C++ 目标文件。具备 Cargo 后，执行 `bash scripts/build_linux.sh` 才会构建 Rust ABI、链接 C++ 程序并运行无硬件检查。

当前尚无项目自写的七电机 C++ 控制应用；已有 SDK 和上游示例不能等同于整臂应用已经完成。源码下载齐全也不等于工具链、第三方依赖缓存、模型、固件都已安装。

## 接机时注意的实际行为

- 根目录 `sdk_info` 不接硬件；上游 `robstride_wrapper_demo` 会打开 CAN，且退出时调用失能，不是被动查询程序。
- 默认示例 ID 不是本臂映射，不能原样运行来验证七个关节。
- `reference/RobstrideSDK` 的纯 C++ 编码差异仍未解决，继续只作参考，见 `社区CPP检查.md`。
- Studio 是额外的操作界面，原始说明含 DM 示例，RS 需选择 RobStride / SocketCAN 和正确的 RS 整臂配置。没有在本次检查中启动网关或进行参数写入。
