# PROJECT_STATUS — 功能状态表（2026-11-01）

验证等级：**实机验证** > 离线测试 > 代码存在。"代码存在"≠可用。

| 功能 | 维护位置 | 入口 | 验证方式 | 当前状态 | 已知问题 |
|---|---|---|---|---|---|
| CAN 通信/参数读 | `scripts/rs_bringup.py`（卷下） | `rs read/scan` | 实机 | **实机可用但间歇抖动** | 参数读偶发超时；曾整段静默后自恢复，原因未定位（线/电源嫌疑） |
| 示教路径回放+保持+回落 | 同上 | `rs lift-auto`（隔离后显式命令；`rs lift` 拒绝） | 实机 | **实机验证**（1 次完整成功：起→锁→底座手转→Enter 回落→断电） | 自动回落流程已从日常入口隔离；锁存式替代 `rs hold/creep/stand/teach` |
| 受控门禁准备 | `scripts/rs_prepare.py` | `rs prepare` | 离线+门禁拒绝路径 | 离线测试过；实机只跑到门禁拒绝 | `--allow-any-start` 实机未试 |
| 三视图（腕RGB+对齐深度+全局） | `scripts/rs_three_view.py` | `rs cam` | 实机 | **实机验证**（三路出图，曾两次启动失败后修复重试） | 快速连跑时 Gemini 句柄释放延迟→已加重试；无硬件同步 |
| 腕部深度视图 | `scripts/rs_cam_view.py` | `rs view` | 实机 | 用过 | — |
| 物体分割/深度测量/目标锁定 | `scripts/rs_object_view.py`+`vision/`（+roi/selection/association） | `rs view` | 离线测试+部分实机 | 离线 47 用例全过（含多边形 ROI/六态锁定/双相机关联）；实机 bundle 重放一致 | **SAM 路径未跑通**：权重在但 sam2 包未装；跨相机关联仅用户确认级；Insta360 当前未插 |
| FK/IK/碰撞/路径 | `scripts/rs_kinematics/` | `rs fk/ik/path/check-pose` | 离线 50 测试 + 上游数值对照 | **离线验证**：FK 与上游 compute_fk 逐位一致；IK 同目标同收敛（Δq≤0.25°） | 映射=恒等假设未实测；TCP 未尺量；碰撞上限 partial（无相机支架几何） |
| 手眼标定 | `rs_kinematics/handeye.py`+官方 collect 脚本（卷下） | — | 文件已验证（ArUco PDF）；加载器严格校验（单位/帧/布尔/方向） | **未做**：标定没跑过；npz 不存在 | 相机支架刚性、--manual 流程、rebotarm 环境待建 |
| 视觉到位预览 | `scripts/rs_reach_preview.py` | `rs reach` | 真实 bundle+合成外参跑通 | **离线验证**：IK+路径+图+报告全链路通；人工 base 点路径也通 | 合成外参非实测；q_capture 需调用方提供；物体球近似 |
| ROS2 msgs/srv | `reference/reBotArmController_ROS2`（卷下源码） | `ros2 interface show` | 构建产物可读 | srv/idl 定义确认；节点未启动（实例化即拉硬件） | src 软链已恢复（卷再断会再断）；未在本机重新构建 |
| 电机 SDK 上游 | `reference/reBotArm_control_py` | — | 源码只读 | 未实例化（会拉硬件） | kinematics/IK 源码在卷上未比对 |
| 抓取流程（视觉→预抓位） | `rs_object_view`+`rs_prepare` | — | 部分离线 | 骨架存在，完整链路未跑通 | 无手眼标定→相机点不能转 base 系 |
| 逆解→电机指令 | — | — | 无 | **未实现**（有意） | 需映射实测+速度限幅+反馈校验 |
| 环境检查 | `tools/check_env.py` | `rs check` | 已跑 | **可用** | — |
| 统一入口 | `rs`（项目根） | `rs` | check/fk/path/test 已跑 | **可用** | 硬件分支入口在卷恢复后已可路由（未实机） |
| Git | `rebotRS` 仓库 | — | — | **已存在但 0 提交**（codex/rebot-dm 分支，全部 untracked） | NTFS 挂载需 `-c safe.directory`；按 GIT_PLAN 分组首提交 |

## 立即风险点

1. ~~卷断~~（2026-11-01 已恢复挂载；仍可能在重启后再断，`rs check` 有明确提示）
2. **CAN 间歇**：lift 成功前同一会话出现过整段静默，未定位根因。
3. **SAM 链路**：`sam2` 包在任何 env 都没有 → 物体分割的 SAM 分支**实际不可跑**，别被"权重已下载"误导。
4. **角度映射**：IK 的 q_model↔q_motor 恒等是**假设**——真按它发指令前必须逐关节实测方向。
5. **rebot-sam env 是空的**（torch 都没装）——要么补齐要么删掉，别当可用环境。
