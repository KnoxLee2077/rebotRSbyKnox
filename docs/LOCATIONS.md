# 文件位置总表

**2026-11-02 更新**：基线提交 `7ab4271` 已建；ROS2 软链由
`tools/link_ros2_ws.sh` 重生成（`./rs ros2-link`）；全部 12 个上游
`reference/` 快照经 `verify_sources.py` 逐字节验证与锁定 commit 一致。

**路径约定**：表格写 `<项目>/` 前缀时指 rebotRS 项目根，挂载点名
（`新加卷`/`新加卷1`/…）会变，不写死。项目内工具按 `__file__` 自定位。

| 功能 | 当前实际路径 | 类型 | 指向/来源 | 依赖环境 | 验证状态 | 计划归属 |
|---|---|---|---|---|---|---|
| 电机通信/示教/启动保持 | `<项目>/scripts/rs_bringup.py` | 维护源码 | 项目（⚠️卷下） | **rebot env**（motorbridge 绑定只装在 conda env；系统 python3 无此包） | lift 实机成功 1 次（2026-10 下旬）；后续回程/冻结修复仅假电机+静态审查，**未实机验证** | `scripts/` |
| 受控准备/门禁 | `<项目>/scripts/rs_prepare.py` | 维护源码 | 项目 ⚠️ | rebot env | 离线测试过，实机只到门禁 | `scripts/` |
| 三视图（腕RGB+深度+全局） | `<项目>/scripts/rs_three_view.py` | 维护源码 | 项目 ⚠️ | rebot env | 实机运行成功 | `scripts/` |
| 腕部深度视图 | `<项目>/scripts/rs_cam_view.py` | 维护源码 | 项目 ⚠️ | rebot env | 实机运行过 | `scripts/` |
| 物体分割/深度测量 | `<项目>/scripts/rs_object_view.py` + `scripts/vision/` | 维护源码 | 项目 ⚠️ | rebot env | 离线测试过；SAM 分支不可用（无 sam2 包） | `scripts/` |
| 全局相机预览 | `<项目>/scripts/insta360_view.py` | 维护源码 | 项目 ⚠️ | rebot env | 用过 | `scripts/` |
| 三视图 gstreamer 版 | `~/cam3view.sh` | 独立工具 | 本机 | gstreamer 系统包 | 用过（IR 占位非真深度） | `scripts/` 或 tools/ |
| 相机脚本备份 | `~/camera_tools/{rs_three_view,rs_cam_view}.py` | 历史副本 | 卷断时恢复用 | rebot env | 副本，可能与卷上版本漂移 | `archive/`（注明来源） |
| 示教路径 | `<项目>/config/rs_lift_path.json` | 用户数据 | 项目 ⚠️ | — | lift 实机用过；仅对当前编码器零点纪元有效 | `config/`（备份见下） |
| 硬件配置 | `<项目>/config/rebotarm_rs.yaml` 等 | 配置 | 项目 ⚠️ | — | 生效中 | `config/` |
| 相机 ROI | `<项目>/config/roi/{global,wrist}.json` | 标定数据 | 项目 ⚠️ | — | 用过；wrist_self.npz 未生成 | `config/roi/` |
| FK/IK/碰撞/路径/抓取 | `<项目>/scripts/rs_kinematics/` | **维护源码** | 本地 | rebot-ros env | 90 测试过（2026-11-02, 基线提交）；FK 与上游逐位一致 | `scripts/rs_kinematics/` |
| IK 测试 | `<项目>/tests/` | 维护源码 | 本地 | rebot-ros + rebot | 90+199 过（2026-11-02） | `tests/` |
| IK 基准 | `<项目>/scripts/bench_ik.py` | 维护源码 | 本地 | rebot-ros | 可复跑 | `scripts/` |
| 环境检查 | `<项目>/tools/check_env.py` | 维护源码 | 本地 | rebot-ros | 已跑（卷名自适应） | `tools/` |
| ROS2 软链生成 | `<项目>/tools/link_ros2_ws.sh` | 维护源码 | 本地 | bash | 2026-11-02 重生成并验证 | `tools/`（`./rs ros2-link`） |
| 统一入口 | `<项目>/rs` | 维护源码 | 本地 | bash | check/fk/path/test 已验证 | 项目根 |
| ROS2 包源码 | `<项目>/reference/reBotArmController_ROS2/src/*` | **上游镜像（只读）** | `upstream-lock` 锁定 | rebot-ros (Jazzy) | verify_sources 逐字节一致 | `reference/`（不就地改） |
| ROS2 构建产物 | `~/rebot_ros2_ws/{build,install,log}` | 生成产物 | colcon，源=软链 | rebot-ros | install 可读 | 不入 Git，可重建 |
| 上游电机 SDK | `<项目>/reference/reBotArm_control_py` | 上游镜像（只读） | `upstream-lock` 锁定 | — | verify_sources 一致 | `reference/`（不动） |
| 其余上游参考 | `<项目>/reference/*` | 上游镜像（只读） | `upstream-lock` 锁定 | — | verify_sources 一致 | `reference/`（不动） |
| 旧开发副本 | `~/rebot_kinematics_staging` | 历史副本 | 维护源已迁入项目 | — | 只读参考，可能漂移 | 不再维护 |
| SAM2 权重 | `~/models/sam2/sam2.1_hiera_tiny.pt` (156MB) | 模型权重 | 本机 | — | ⚠️ 权重在但 sam2 包未装 | 不入 Git，哈希见 environments/ |
| 相机快照输出 | `~/Pictures/rebot-cameras` | 运行数据 | 本机 | — | 自动生成 | 不入 Git |
| 全量基线备份 | `~/backups/rebotRS-baseline-20261102/` | 独立备份 | rsync+sha256 清单 | — | 3141 文件哈希全过 | 回滚用 |
| 配置/标定备份 | `~/backups/rebotRS-calib-20261102/` | 独立备份 | 13 文件+元数据 | — | 哈希全过 | 回滚用 |

## 环境分工（实测 2026-11-02）

| 环境 | python | 关键依赖（实测） | 用途 |
|---|---|---|---|
| `rebot` | 3.12.15 | pyorbbecsdk2 2.0.18、motorbridge（已装）、opencv-python 4.10.0.84、numpy 2.5.4、yaml | 相机/视觉/**电机入口**（`rs` 的 bringup/prepare 都走它） |
| `rebot-ros` | 3.12.15 | rclpy 7.1.12、scipy 1.18.1、numpy 2.5.4、motorbridge（已装） | ROS2 Jazzy、FK/IK/碰撞、离线运动学 |
| `rebot-sam` | 3.12 | **空**（torch 未装） | 预留——当前不可用 |
| 系统 python3 | 3.12.3 | stdlib only，**无 motorbridge** | 只够跑纯离线脚本；电机入口已改走 rebot env |

## 模型/资源定位

- RS URDF 读序（`rs_kinematics/model.py`）：`reference/` 上游 URDF 优先
  （自定位项目根），`~/rebot_ros2_ws/install/...` 只作可读回退
  （`REBOT_ROS2_WS` 可换工作区）。
- ROS2 bringup 的 URDF 是 install 产物（构建时从 src 拷的副本），
  单一维护源仍在 `reference/reBotArmController_ROS2/src/rebotarm_bringup/`。

## Git 状态

- 分支 `codex/rebot-dm`；**基线提交 `7ab4271`**（2026-11-02，"current
  project state"）——其之前无历史，回滚靠独立备份。
- `.gitignore`：`reference/lerobot-seeed/tests/artifacts/`（50 个 LFS
  对象未下载——本机无 git-lfs）、`outputs/`、`Log/`、`__pycache__`。
- NTFS 挂载的 dubious ownership 用 `git -c safe.directory=<项目>` 单次
  绕过，不改全局配置。
