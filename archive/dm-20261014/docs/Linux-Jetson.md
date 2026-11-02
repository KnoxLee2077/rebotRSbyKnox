# Linux / Jetson 环境与部署

本项目的 C++ 控制库不依赖 ROS2。先编译底层库，之后按需要接入 ROS2、Pinocchio 或视觉抓取应用。

## 1. 目标机器

- Linux PC：原生 Ubuntu 等 Linux，`uname -m` 通常为 `x86_64`。
- Jetson：使用适合该设备型号的 JetPack / Jetson Linux，`uname -m` 通常为 `aarch64`。具体版本由购买的 Jetson 型号确定。
- Windows：当前目录用于保存和编辑代码；可在 WSL Ubuntu 中验证无硬件构建。最终串口调试优先在实际 Linux / Jetson 上进行。

PC 和 Jetson 需要各自从源码编译。不要把 PC 上生成的 x86_64 `.so` 或可执行文件直接复制到 Jetson 运行。

## 2. 安装开发依赖

以下命令在目标 Ubuntu / Jetson 的终端中执行：

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config python3 curl ca-certificates git
```

安装 Rust 稳定工具链和 Cargo，使用 [Rust 官方安装说明](https://www.rust-lang.org/tools/install)。已有 Rust 时先检查 `cargo --version` 和 `rustc --version`，若因上游依赖的最低 Rust 版本构建失败，再更新工具链。

要求 CMake ≥ 3.16 和 C++17 编译器。当前依赖版本由 `third_party/motorbridge/Cargo.lock` 锁定；构建脚本用 `--locked`，不会自动重写依赖锁。

## 3. 复制与构建

将完整 `ReBotDM` 目录复制到目标机器，例如 `~/ReBotDM`，然后：

```bash
cd ~/ReBotDM
python3 scripts/verify_sources.py
bash scripts/build_linux.sh
./build/cpp/bin/rebotdm_sdk_info
```

脚本依次校验上游源码、编译 `motor_abi`、构建 C++ 检查程序并运行一个无硬件 CTest。没有 apt、sudo、udev 或串口操作。

默认并行 2 个编译任务。Jetson 内存不足时可改成：

```bash
REBOTDM_BUILD_JOBS=1 bash scripts/build_linux.sh
```

默认产物：

```text
build/rust/release/libmotor_abi.so
build/cpp/bin/rebotdm_sdk_info
```

如果希望安装到用户目录：

```bash
cmake --install build/cpp --prefix "$HOME/.local/rebotdm"
"$HOME/.local/rebotdm/bin/rebotdm_sdk_info"
```

检查程序安装后的 RPATH 指向相邻 `../lib`；正常情况下不需要手动设置 `LD_LIBRARY_PATH`。安装目录还包含上游 C++ 头文件；自己的应用仍需链接 `motor_abi`。

## 4. 原始示例与纯 C++ 参考库

主库示例在 `third_party/motorbridge/bindings/cpp/examples/`。如需仅编译原始示例，在成功构建主项目后执行：

```bash
cmake -S . -B build/cpp -DMOTORBRIDGE_CPP_BUILD_EXAMPLES=ON
cmake --build build/cpp --parallel 2
```

上述步骤只编译。示例的型号、ID、传输方式和控制目标需要逐个核对后才能用于实机。

社区纯 C++ 驱动可单独编译，不依赖 Cargo：

```bash
cmake -S legacy -B build/legacy-cpp
cmake --build build/legacy-cpp --parallel 2
```

产物为 `build/legacy-cpp/DM_Linux_Drive`。兼容入口补齐上游遗漏的 `<array>` / `<cstdint>` 头文件，保留原始文件字节。不要直接运行该示例：它仍使用上游的电机型号和 ID，尚未适配实际 B601-DM。本项目默认构建不依赖它。

## 5. ROS2 是后续可选层

`reference/reBotArmController_ROS2` 和 `reference/reBotArm_control_py` 是完整源码，未接入当前 CMake 构建。使用 ROS2 时，按 [官方 DM ROS2 文档](https://wiki.seeedstudio.com/cn/rebot_arm_b601_dm_ros2_integration/) 安装对应系统版本的 ROS2，并在 ROS2 工作空间的 `third_party/reBotArm_control_py` 放置 SDK。

已知版本差异：Wiki 推荐路径包含 Python 3.12，但本次 SDK 的 `pyproject.toml` 限定 `>=3.10,<3.12`。不要在 Python 3.12 下直接把 `uv sync` 当成已验证安装方法。最终选择取决于目标系统和后续上游修正。

底层 USB-CAN 串口桥通常不需要 Jetson 原生 CAN 引脚配置。只有选用原生 CAN / SocketCAN 时才按对应硬件资料设置 `can0`；两条路线不要混用。
