# ReBotRS

面向 **reBot Arm B601-RS 散件自行组装版**的独立源码项目。目标是 Linux PC 或 Jetson Linux；当前目录可整体复制到目标机器。原 DM 专用入口已归档，默认项目、部署说明和配置已切换至 RS。

**2026-10-25 运动暂停：** 已报告关节碰撞和机械臂下落。`scripts/rs_bringup.py` 的 `damp`、`pose`、`ready` 已在打开 CAN 前锁定，`--allow-motion` 不能解除；只读入口保留。旧进程和其他控制程序不受此保护影响。原因、验证范围及恢复运动的前提见 [运动保护记录](docs/运动保护-20261025.md)。抬起并锁住改用 `teach`（不使能，手动示教路线）+ `lift --allow-motion`（沿示教路线抬起锁住，Ctrl+C 慢慢放回静止位置后才失能）。

## 完整性和项目边界

包含完整上游仓库快照，不只是摘录几个 C++ 文件。主路线为官方教程采用的 **MotorBridge：C++17 接口 → C ABI → Rust 控制与 SocketCAN 底层**。因此它不是全栈纯 C++，完整构建还需要 Rust/Cargo。源码齐全不代表已经接机调通，也不包含离线安装所需的全部第三方包缓存。

| 目录 | 上游文件数 | 用途 |
| --- | ---: | --- |
| `third_party/motorbridge` | 383 | 主控制库完整源码，包含 RobStride 协议、C++ 接口、C ABI、Rust、示例和测试 |
| `reference/reBotArm_control_py` | 160 | Seeed 整臂 SDK，包含 RS 配置与 URDF |
| `reference/reBotArmController_ROS2` | 206 | Seeed ROS2 工作空间源码，支持 RS；原仓库默认 DM，启动必须显式选 RS |
| `reference/rebot_control` | 16 | Seeed RS MIT 教程链接的 Python 项目，作为整臂流程参考 |
| `reference/RobstrideSDK` | 9 | 社区纯 C++ 参考，发现编码差异，未作为默认驱动 |
| `reference/reBot-DevArm-Grasp` | 37 | 官方视觉抓取应用及环境定义，尚未接机验证 |
| `reference/lerobot-seeed` | 1073 | 官方教程采用的 Seeed LeRobot 主仓库，含已解析的 LFS 测试资源 |
| `reference/lerobot-robot-seeed-b601` | 13 | B601 主动臂 / follower 的 LeRobot 适配 |
| `reference/lerobot-teleoperator-rebot-arm-102` | 12 | reBot 102 示教臂适配，仅在采用此示教臂时需要 |
| `tools/motorbridge-studio` | 167 | 官方配套上位机前端完整源码，供后续参数配置、校准与调试 |
| `archive/motorbridge-e2607dc-20261019` | 382 | 更新前的完整 MotorBridge 快照，供回溯 |
| `archive/dm-20261014/reference/DM_Motor_Control` | 5 | 已归档的旧 DM 驱动，不参与 RS 构建 |

共校验 2463 个上游文件：当前 RS 源码与配套工具 2076 个、旧 MotorBridge 归档 382 个、DM 归档 5 个。版本及每个文件的校验值见 [来源清单](provenance/upstream-lock.json)。仓库快照不包含 Git 提交历史。上游原始字节与许可证均保留。

另有本地复用包 `reference/dofbot_rgbd_reuse`（43 个原始文件，单独校验）和 `environments/` 环境记录。LeRobot 的 27 个文档符号链接在 Windows 快照中保留为链接目标文本；Python 源码和 50 个 LFS 测试资源均已下载。详见 [复用与环境迁移](docs/复用与环境迁移.md)。

## 快速开始（不接硬件）

```bash
python3 scripts/verify_sources.py
bash scripts/check_cpp_linux.sh
```

第二条只把项目 C++ 检查入口和上游 RS 示例编译成目标文件，不链接 Rust 库、不运行示例。安装 Cargo 等依赖后，完整构建入口为：

```bash
bash scripts/build_linux.sh
./build/rs-cpp/bin/rebotrs_sdk_info
```

`sdk_info` 只读库版本/能力信息，不创建 Controller。当前已经验证的范围见 [验证记录](docs/验证记录.md)。

## 离线运动学模块（2026-11-01 迁入）

`scripts/rs_kinematics/` 是纯计算 FK/IK/碰撞/路径模块：不连 CAN、不使能电机、
不发指令。统一入口 `./rs`（详见 `rs` 不带参数的分类表；`rs check` 做
挂载/环境/设备只读检查）。

```bash
./rs check                                        # 环境状态总览（只读）
./rs test                                         # 全部离线测试（两套环境）
./rs fk --q 85.7,27,42.9,-65.3,1.4,-0.4           # FK
./rs ik --xyz 0.02,-0.198,0.165 --seed 0,0,0,0,0,0 --mode pos_axis \
        --axis-z 0.05,-0.76,0.65 --json            # IK（pos_axis 模式）
./rs path --from 0,0,0,0,0,0 --to 0,90,0,0,0,0    # 路径自适应采样碰撞
./rs bench                                        # IK 基准（可复跑）
```

与上游 `reference/reBotArm_control_py/kinematics` 的数值对照（2026-11-01）：
FK 逐位一致；同一目标 IK 均收敛、解差 ≤0.25°、TCP 差 ≤0.4mm。
角度映射仍是**模型侧假设，硬件未验证**；碰撞覆盖上限 partial
（腕部相机支架不在模型内）。详见 [PROJECT_STATUS](docs/PROJECT_STATUS.md)。

工程文档：[文件位置总表](docs/LOCATIONS.md) ·
[目标结构与迁移](docs/STRUCTURE.md) · [ROS2 工作区](docs/ROS2.md) ·
[卷解锁恢复](docs/MOUNT_RECOVERY.md) · [Git 管理方案](docs/GIT_PLAN.md) ·
[坐标系与角度](docs/COORDINATES.md) ·
[最小依赖与权重](environments/dependencies.md)

## 版本与回滚（2026-11-02）

- Git 基线：`7ab4271`（分支 `codex/rebot-dm`）——"当前代码基线"，
  **不是**实机安全版本；其前无历史。
- 独立备份：`~/backups/rebotRS-baseline-20261102/`（全量+sha256）、
  `~/backups/rebotRS-calib-20261102/`（配置/标定+元数据）。
- 挂载点名可变（`新加卷`/`新加卷1`）：工具按 `__file__` 自定位；
  ROS2 软链用 `./rs ros2-link` 重生成；`./rs check` 验真挂载。
- 硬件入口统一走 `rebot` conda env（`motorbridge` 绑定只装在那里，
  系统 python3 无此包）。

## 从哪里看 RS 底层代码

已有底层控制源码，入口和各层用途见 [C++ 代码导航与本次补充](docs/CPP代码导航.md)。根目录的 `src/sdk_info.cpp` 仅检查库信息，不是七电机控制程序。

- [C++ API](third_party/motorbridge/bindings/cpp/include/motorbridge/motorbridge.hpp)：Controller、Motor、add_robstride_motor、send_mit 等。
- [原始 RS C++ 示例](third_party/motorbridge/bindings/cpp/examples/robstride_wrapper_demo.cpp)：接口调用参考；默认 ID 不是本臂 ID，且退出会失能电机，不要当被动查询工具直接运行。
- [C ABI 头文件](third_party/motorbridge/motor_abi/include/motor_abi.h)。
- [RS 电机控制实现](third_party/motorbridge/motor_vendors/robstride/src/motor.rs) 与 [协议编码](third_party/motorbridge/motor_vendors/robstride/src/protocol.rs)。
- [RS 配置模板](config/rebotarm_rs.yaml)：来自官方 Python SDK；当前 C++ 检查程序不读取 YAML，实际应用需显式加载或实现对应映射。
- [ROS2 RS 默认配置副本](config/ros2_rs_hardware.yaml)：使用时需要通过 `hardware_config` 传给 ROS2，放在这里不会自动覆盖上游。

RS 使用 SocketCAN（一般 `can0`），电机 ID 1–3 对应 RS06，4–7 对应 RS00（7 是夹爪），主机 ID 参考 `0xFD`，总线 1 Mbps。最终必须与卖家实际交付固件和校准对应。

## 后续文档

- [rs_prepare：三路相机 + 示教路线到抓取位 + 底座手动转动](docs/rs_prepare.md)
- [2026-10-19 源码更新记录](docs/源码更新-20261019.md)
- [当前 WSL 环境检查](docs/WSL环境检查-20261019.md)
- [购买前清单：散件自行组装](docs/购买前清单.md)
- [Linux / Jetson 构建部署](docs/Linux-Jetson.md)
- [首次接机、零点与示例行为](docs/首次接机.md)
- [社区纯 C++ 参考检查结果](docs/社区CPP检查.md)

来源： [RS 快速入门](https://wiki.seeedstudio.com/cn/rebot_b601_rs_getting_started/) · [RS 电机 SDK](https://wiki.seeedstudio.com/cn/rebot_arm_b601_rs_mit_control/) · [RS ROS2](https://wiki.seeedstudio.com/cn/rebot_arm_b601_rs_ros2_integration/)。2026-10-19 已核对主 MotorBridge、Studio、Seeed 整臂 SDK 和 ROS2 仓库默认分支：MotorBridge 更新至 `d5700bc`，Studio 新增 `23b6e62`；两个 Seeed SDK 的提交未变化。社区参考和旧归档未更新。所有运行时头文件和库必须来自同一快照。
