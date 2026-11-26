# docs 索引

本目录只做文档索引与归档，不搬移、不重命名既有文件。命名规范：

- 实机分级流程：`<主题>-实机流程.md`
- 日期化专题/报告：`<主题>-YYYYMMDD.md`
- SWE 任务书：`taskbooks/YYYYMMDD-NN_<topic>.md`
- 长期有效参考文档可使用稳定主题名（如 `ARCHITECTURE.md`、`ROS2.md`）。

## 任务书与交接台账

- [taskbooks/README.md](taskbooks/README.md) — 全部 SWE 任务书、交接记录、
  验收状态与实机战报总台账。
- `taskbooks/YYYYMMDD-NN_*.md` — 单任务书原文、修订和阶段报告。

## 架构与坐标/链路

- [ARCHITECTURE.md](ARCHITECTURE.md) — L0~L5 分层、依赖方向、C++ 准入六条、
  后端开关矩阵、新代码落点；门禁为 `tests/test_layering.py`。
- [CPP代码导航.md](CPP代码导航.md) — C++ 与电机/控制相关代码导航。
- [COORDINATES.md](COORDINATES.md) — 坐标系、手眼与 TCP 约定。
- [普通抓取vs侧抓全链路对比-20261122.md](普通抓取vs侧抓全链路对比-20261122.md) —
  顶抓/侧抓链路差异。
- [GRASP_FAR_ACCURACY_SWE.md](GRASP_FAR_ACCURACY_SWE.md) — 远距基座系抓取精度专题。
- [GRASP_MULTI_ATTITUDE_SWE.md](GRASP_MULTI_ATTITUDE_SWE.md) — 多姿态候选专题。
- [OPUS对话记录核对与代码状态台账-20261122.md](OPUS对话记录核对与代码状态台账-20261122.md) —
  代码状态核对与防误删/防重加记录。

## 实机流程与安全

- [首次接机.md](首次接机.md) — 首次接机/基础上机流程。
- [运动保护-20261025.md](运动保护-20261025.md) — 电机与运动安全底线。
- [IK多候选-实机流程.md](IK多候选-实机流程.md) — IK 多候选实机分级流程。
- [IK震颤定位-实机流程.md](IK震颤定位-实机流程.md) — 震颤定位与判读流程。
- [RT_CPP切换-实机流程.md](RT_CPP切换-实机流程.md) — `rt_backend=cpp`
  分级验证、判据与回滚。
- [MOUNT_RECOVERY.md](MOUNT_RECOVERY.md) — 挂载/恢复流程。
- [J1可达范围.md](J1可达范围.md) — J1 可达范围与布线/机械约束记录。

## 环境与迁移

- [Linux-Jetson.md](Linux-Jetson.md) — Jetson/Linux 环境。
- [WSL环境检查-20261019.md](WSL环境检查-20261019.md) — WSL 环境检查记录。
- [ROS2.md](ROS2.md) — ROS2 环境/使用说明。
- [复用与环境迁移.md](复用与环境迁移.md) — 资产复用与环境迁移说明。
- [购买前清单.md](购买前清单.md) — 硬件采购清单。

## 数据报告与图

- [cpp_phase1_nonik_top10.json](cpp_phase1_nonik_top10.json) — C++ Phase 1
  后非 IK CPU 热点 top10。
- [profile_cpp_candidates_T1_20261124.json](profile_cpp_candidates_T1_20261124.json) —
  C++ 选解 T1 profiling 基准。
- [figures/](figures/) — 报告图表与可视化输出。

## 历史归档

- [11.20粘连修复.pdf](11.20粘连修复.pdf)、[11.21--side修复.pdf](11.21--side修复.pdf) —
  历史修复报告 PDF。
- [源码更新-20261019.md](源码更新-20261019.md) — 上游源码更新记录。
- [验证记录.md](验证记录.md) — 早期验证记录。
- [社区CPP检查.md](社区CPP检查.md) — 社区 C++ 检查材料。
