# PROJECT_STATUS — 功能状态表（2026-11-02，基线提交 7ab4271）

验证等级（从强到弱）：**有支撑实机验证** > 离线测试 > 静态审查 > 代码存在。
"代码存在"≠可用。测试数量必须带日期——代码会变，数字只代表当时。

| 功能 | 维护位置 | 入口 | 验证方式 | 当前状态 | 已知问题 |
|---|---|---|---|---|---|
| CAN 通信/参数读 | `scripts/rs_bringup.py` | `rs read/scan` | 实机（历史） | **实机可用但间歇抖动**（2026-10） | 参数读偶发超时；曾整段静默后自恢复，原因未定位（线/电源嫌疑） |
| 示教路径回放+保持+回落 | 同上 | `rs lift-auto`（隔离后显式命令；`rs lift` 拒绝） | 实机（历史） | **曾实机验证 1 次完整成功**（2026-10 下旬） | 2026-11-02 起的回程/冻结修复**仅假电机+静态审查，未实机验证**；joint4 回程不得宣布修好 |
| 锁存式运动（hold/creep/stand/teach） | 同上 | `rs hold/creep/stand/teach` | 假电机+离线 | **离线验证**（2026-11-02） | 未实机；承载/回程语义见 `运动保护-20261025.md` |
| 受控门禁准备 | `scripts/rs_prepare.py` | `rs prepare` | 离线+门禁拒绝路径 | 离线测试过；实机只跑到门禁拒绝 | `--allow-any-start` 实机未试 |
| 三视图（腕RGB+对齐深度+全局） | `scripts/rs_three_view.py` | `rs cam` | 实机（历史） | **实机验证**（曾三路出图） | 快速连跑时 Gemini 句柄释放延迟→已加重试；无硬件同步 |
| 腕部深度视图 | `scripts/rs_cam_view.py` | `rs view` | 实机（历史） | 用过 | — |
| 物体分割/深度测量/目标锁定 | `scripts/rs_object_view.py`+`vision/` | `rs view` | 离线+部分实机 | 离线用例全过（2026-11-03, 252 项目套件）；`tests/vision_corpus` 回归语料 21 例（12 合成+9 实机，Phase A–C1）；SAM 子进程协议 mock 绿；`speckle_margin_mm` 死旋钮修复（VISION_STEP2_SWE §12） | **SAM 真推理不可用**（无 sam2 包，C2 BLOCKED——C1 mock 协议已验证）；跨相机关联仅用户确认级；9 个实机 bundle 纯回放 0 实例（语料缺口，见 vision_corpus README）；Insta360 当前未插 |
| FK/IK/碰撞/路径 | `scripts/rs_kinematics/` | `rs fk/ik/path/check-pose` | 离线测试+上游数值对照 | **离线验证**（90 测试 2026-11-02；FK 与上游逐位一致、IK Δq≤0.25°） | 映射=恒等假设未实测；TCP 未尺量；碰撞上限 partial |
| 离线抓取候选评估 | `rs_kinematics/grasp.py` | `rs grasp` | 离线 | **离线验证**（2026-11-02）：预抓×观察组合、统一 deadline、任务秩检查 | `executable` 恒 False（缺腕部相机/支架几何）；visibility 恒 unknown；不接自动抓取 |
| 手眼标定 | `rs_kinematics/handeye.py`+官方 collect | — | 文件验证 | **未做**：标定没跑过；npz 不存在 | 相机支架刚性、--manual 流程、rebotarm 环境待建 |
| 视觉到位预览 | `scripts/rs_reach_preview.py` | `rs reach` | 离线（真实 bundle+合成外参） | **离线验证**：全链路通 | 合成外参非实测；q_capture 需调用方提供 |
| ROS2 msgs/srv | `reference/reBotArmController_ROS2`（上游镜像） | `ros2 interface show` | 构建产物可读 | srv/idl 确认；节点未启动 | src 软链 2026-11-02 已按新挂载点重建；卷断会再断 |
| 电机 SDK 上游 | `reference/reBotArm_control_py`（上游镜像） | — | verify_sources 逐字节 | **只读镜像，与锁定 commit 一致**（12/12 快照 2026-11-02） | 未实例化（会拉硬件） |
| 抓取流程（视觉→预抓位） | `rs_object_view`+`rs_prepare`+`grasp` | — | 部分离线 | 骨架存在，完整链路未跑通 | 无手眼标定→相机点不能转 base 系 |
| 逆解→电机指令 | — | — | 无 | **未实现**（有意） | 需映射实测+速度限幅+反馈校验 |
| 环境检查 | `tools/check_env.py` | `rs check` | 已跑 | **可用**（2026-11-02 卷名自适应） | — |
| ROS2 软链生成 | `tools/link_ros2_ws.sh` | `rs ros2-link` | 已跑 | **可用**（2026-11-02 重建+验证） | 卷断时链接目标失，脚本按当前路径重建 |
| 统一入口 | `rs`（项目根） | `rs` | check/fk/path/test 已跑 | **可用**；电机入口 2026-11-02 改走 rebot env | 卷断时硬件命令明确拒绝 |
| Git | `rebotRS` 仓库 `codex/rebot-dm` | — | — | **基线 `7ab4271` 已提交**（2026-11-02） | 之前无历史；NTFS 挂载需 `-c safe.directory` |

## 立即风险点

1. ~~卷断~~（已恢复；重启后可能再断，`rs check` 有明确提示；`rs ros2-link` 重生成软链）
2. **CAN 间歇**：lift 成功前同会话出现整段静默，未定位根因。
3. **SAM 链路**：`sam2` 包任何 env 都没有 → SAM 分支**实际不可跑**。
4. **角度映射**：IK 的 q_model↔q_motor 恒等是**假设**——发指令前必须逐关节实测方向。
5. **rebot-sam env 是空的**——要么补齐要么删掉，别当可用环境。
6. **joint4 回程**：2026-11-02 修复只有假电机/合成数据证据，**未实机验证**；
   不得据此接自动抓取。

## 备份

| 内容 | 位置 | 清单 | 验证 |
|---|---|---|---|
| 全量项目（基线） | `~/backups/rebotRS-baseline-20261102/` | MANIFEST.sha256 | 3141 文件全过（2026-11-02） |
| 配置/标定/运行数据 | `~/backups/rebotRS-calib-20261102/` | MANIFEST.sha256 + METADATA.yaml | 13 文件全过（2026-11-02） |
