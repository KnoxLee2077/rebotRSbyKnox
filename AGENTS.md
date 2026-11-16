# AGENTS.md — rebotRS 协作规则

## 0. 仓库状态（2026-11-16）

**主开发线在 `reference/reBot-DevArm-Grasp/` 官方抓取管线镜像内。**
11-07 清盘移除的顶层自写应用层（src/rebot_rs、scripts/vision、
rs_kinematics、rs_grasp、rs_object_view、相机脚本、rs 入口、tests/）
一律 `git show backup/pre-purge-20261107:<path>` 可查、可整段找回，
**不要凭记忆重建已删模块**——先查 tag 里有没有可复用的实现。

11-07 以来的新代码长在 DevArm-Grasp 镜像里：自写模块在
`reference/reBot-DevArm-Grasp/utils/`（safe_exit、estop、
ik_candidates、ik_session、motion_trace、smooth_motion、teach_lock、
visual_servo、grasp_retry、handeye_verify、base_frame_grasp、
lift_path、touch_test、rs_kinematics/ 等），离线校验/标定/示教脚本
在 `scripts/`（`*_offline_check.py` 系列），离线测试在根 `tests/`。
对镜像内官方文件的本机改动全部登记在 `scripts/verify_sources.py`
的 `ALLOWED_LOCAL_MODS`，新增改动必须同步登记。

2026-11-16 清理：删除 `reference/reBot-DevArm-Grasp/Log/` 运行日志
（1.1G，从未入库）、`reference/rebot_control`、`reference/RobstrideSDK`、
`reference/dofbot_rgbd_reuse` 三个无引用参考仓库及各类缓存残留；
`archive/` 保留 dm-20261014 与 motorbridge-e2607dc 快照。

## 1. 复用优先（硬性要求）

- **先查再写**：先查 `reference/`（官方实现，只读真源 + 已登记的
  `ALLOWED_LOCAL_MODS`）、`scripts/`、`tools/`、`docs/`；
  再查 `git show backup/pre-purge-20261107` 里的自写历史
  （`SafeGravityCompensation` 四道护栏、`RouteController`、
  `vision/` 全套分割测量、`rs_kinematics` 离线 IK/碰撞评估都在里面）。
- **改，不要复制**：在原函数或原常量上扩展；提取共享函数时原入口继续可用。
- **参数沿用已有常量**：`config/rebotarm_rs.yaml` 的
  `gravity_compensation.profiles`、`config/rs_lift_path.json` 的折叠/观察位，
  以及 tag 里 `route_latch.POSE_GAINS`/`HOLD_KP` 的实测增益。不另编数字。
- **交付说明必须列出复用了什么**：文件、函数或常量、行号，以及改了什么。

## 2. 关键资产索引

| 资产 | 位置 |
|---|---|
| 官方柔顺重力补偿 | `reference/reBotArm_control_py/reBotArm_control_py/controllers/gravity_compensation.py` + `example/9_*/10_*` |
| 官方位姿控制 | `controllers/rebotarm_endpose_controller.py`（`RebotArmEndPose`） |
| 官方动力学/模型 | `dynamics/inverse_dynamics.py`（`compute_generalized_gravity`）、`kinematics/robot_model.py` |
| RS 硬件配置 | `reference/reBotArm_control_py/config/rebotarm.yaml` → `rebotarm_rs.yaml`（与 `config/rebotarm_rs.yaml` 同） |
| 视觉抓取管线 | `reference/reBot-DevArm-Grasp/`（YOLOE `object_detection.py`、`ordinary_grasp_pipeline.py`、手眼标定） |
| 上游完整性校验 | `scripts/verify_sources.py` + `provenance/upstream-lock.json`（`ALLOWED_LOCAL_MODS` 登记本机适配） |
| 总线/挂载 | `scripts/can_up_linux.sh`、`tools/rebot-automount/`、`tools/check_env.py` |
| 已知隐患 | 官方 `JointGroup.get_positions()` 无反馈回退 `0.0`、`GravityCompensation.start()` 有 `disable_all()` 断电窗口——真机护栏参考 `backup/pre-purge-20261107` 的 `src/rebot_rs/gravity_comp.py` |

## 3. 验证

```bash
python tools/check_env.py            # 环境/挂载/设备自检
python scripts/verify_sources.py     # 10 个上游快照逐字节校验（退出码 0）
```

新写的功能必须带离线测试（假电机或合成数据），测试通过才交付。

## 4. 安全底线（电机相关）

- 详见 `docs/运动保护-20261025.md`。
- 重力关节（2、3、5 号）禁止用 kp=0 的纯阻尼做保持。
- 不要靠加大 kd 制造阻尼感：固件速度回读比例不准，kd 大了会抖。
- 软件保持不等于硬件急停，独立支撑必须在位。
- 反馈丢失/超时时**禁止回退 0.0 位姿指令**——保持最后有效构型。
- 半空中**禁止断电使能/失能切换**——先刚性保持，回到折叠支撑位再渐松。
- 新的运动行为先离线测试，再在有支撑的条件下逐个关节实机验证。
