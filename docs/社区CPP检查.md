# 社区纯 C++ 参考检查

`reference/RobstrideSDK` 是 [kmj060703/RobstrideSDK](https://github.com/kmj060703/RobstrideSDK) 的完整 9 文件快照，commit `c679f0a664804c2c658238de9fe4b41de989d3ff`，Apache-2.0。它不是 Seeed 官方整臂 C++ SDK。本项目未修改原始源码，也不将它纳入默认构建。

检查发现：`robstride_motor.hpp` 的 `EncodeSimple` / `EncodeParamHeader` 在传入 `BuildExtendedId` 前，已经将 master_id 左移 8 位；`BuildExtendedId` 内又将该字段左移 8 位。以电机 ID 1、主机 ID 0xFD 为例，去除 SocketCAN 标志后，使能帧得到 `0x03FD0001`。主项目 MotorBridge 对应路径将 host ID 直接放入 extra_data，得到 `0x0300FD01`。这是明确的编码差异；未经过固件协议和实机核对，不应替换主驱动。

此外，上游 CMake 仍依赖 ament_cmake，虽然运行层是 Linux SocketCAN C++。不要把 README 的“无 ROS 运行依赖”理解为其原始构建入口无需 ROS 工具。

因此这里保留其完整源码供阅读，实机开发沿用官方教程采用的 MotorBridge C++ 接口。源码能编译并不能验证 CAN 编码、故障反馈、停机行为和控制可靠性。
