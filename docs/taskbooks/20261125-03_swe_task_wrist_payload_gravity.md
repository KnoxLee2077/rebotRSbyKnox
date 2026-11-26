# SWE 任务书（20261125-03）：腕部负载（Gemini 305 + 支架）重力补偿运行时注入与离线评估

## 前置信息与协作红线

- **仓库根路径**：`/mnt/rebot/rebotRS`
- **主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`（下文简写为 `G/`）
- **强制解释器与 Git 命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **协作与安全红线**：
  - 所有对镜像内既有锁定文件的改动，**必须**同步登记在 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 的 `ALLOWED_LOCAL_MODS`（以及新文件登记到注释区），确保退出码 `0`。
  - `robot.payload` 关闭或缺省时，与现行行为**逐位一致**（零额外力矩、零惯量改变）。
  - 真机验证必须有支撑、逐关节、`scale` 先 `0.5` 后 `1.0`；禁止在未支撑情况下上电，禁止改动 J1 摩擦逻辑或重加已证伪的 `tau_i` / `fs_assist_nm`。
  - 禁止改动 `cpp_core/` C++ 源码；`rt_backend: "cpp"` 与 `payload.enabled: true` 同时开启时 fail-closed 报错拒绝启动。
- **严禁触碰**：
  - [ReBot_Arm_RS.urdf](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf) 及 `reference/reBotArm_control_py/` 目录下任何文件（锁在 `provenance/upstream-lock.json`）。
  - [grasp.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/grasp.py)、[set.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/set.py)、[collect_handeye_eih.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/collect_handeye_eih.py) 的 `GraspDriver(...)` 调用（保持 `payload=None`）。

---

## 一、实测病根与量化依据

| 编号 | 实测病根 | 量化证据 | 对应任务 |
|---|---|---|---|
| `R1` | 官方 URDF 的 `link6` 仅含 `0.75 kg` 及左右指各 `75.2 g`，未包含腕部相机与支架 | `pin.buildModelFromUrdf` 读取 [ReBot_Arm_RS.urdf](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf) 惯量参数 | `T1`–`T4` |
| `R2` | J2/J3/J4 重力前馈存在系统性符号偏置 | 11-24 三份 exit trace（`Log/trace/20261124-162055/162344/162528_exit.npz`）4,762 个匀速滑动样本，PD 残余偏置：J2 `-0.437`、J3 `+0.371`、J4 `+0.245`、J5 `+0.023` N·m；整体 rms `0.451` N·m | `T1`–`T5` |
| `R3` | 负载质量稳健可辨识，质心位置不可独立辨识 | 质心固定 `(109,-5,60)` / `(80,-3,45)` / `(55,-2,30)` / 自由拟合 `(68,-2,-51)` mm 时，质量分别为 `112` / `120` / `128` / `149` g，rms `0.277` / `0.275` / `0.273` / `0.270` N·m；取 `(80,-3,45)` mm 时，偏置降至 J2 `+0.011`、J3 `-0.068`、J4 `+0.078` N·m | `T4` 默认值 |
| `R4` | 相机位置先验可从现有手眼标定直接换算 | [hand_eye.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/calibration/orbbec_gemini2/hand_eye.npz) 的 `T_result`（cam→`gripper_end`）换算到 `link6` 系，相机光心位于 `(0.1091, -0.0046, 0.0596)` m；Gemini 305 USB 标称 `68 ± 10 g` | `T4` |
| `R5` | 静止下垂与抓取段 TCP 静态偏差 | 静止段 J4 `-0.52° × kp50 = 0.45 N·m`（与多出实测力矩 `0.43 N·m` 一致）；`close_gripper` 段 TCP 偏 `3–10 mm`；J2/J3 停稳 `0.3 s` 后误差 p90 为 `0.48°` / `0.55°` | 验收门禁 |
| `R6` | 质量估计小幅偏差对闭环几乎无敏感度 | `±30 g` 误差仅造成 J2/J3 约 `±0.1 N·m`（`kp=150` 下约 `±0.04°`），工程上无需实体称重即可先灰度验证 | 不要求称重 |

---

## 二、分项实施规范（`T1`–`T6`）

### `T1` 新建运行时负载注入工具 `G/utils/payload.py`（`~100 行`）

- 目标路径：[payload.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/payload.py)
- 常量与数据结构：
  - `PAYLOAD_KEYS = ("enabled", "mass_kg", "com_link6_m", "scale", "parent_joint", "box_m")`
  - `@dataclass(frozen=True) class PayloadSpec`：字段 `mass_kg: float`、`com: np.ndarray`（shape `(3,)`）、`scale: float`、`parent_joint: str`、`box_m: tuple[float, float, float]`。
- 函数签名与校验规则：
  - `parse_payload(cfg: Optional[dict]) -> Optional[PayloadSpec]`：
    - `cfg` 为 `None` 或 `enabled` 为 `False`/缺省 → 返回 `None`。
    - `enabled: true` 时，`mass_kg`、`com_link6_m`、`scale` 任一为 `None` 或缺失 → `ValueError`（与 `_parse_inertia` 纪律一致）。
    - 类型与范围校验（所有数值字段拒收 `bool`、`str`、非有限数）：`mass_kg ∈ (0.0, 1.0]`；`com_link6_m` 长度为 3 且每项 `|x| <= 0.3`；`scale ∈ (0.0, 1.0]`；`parent_joint` 默认 `"joint6"`（非空字符串）；`box_m` 默认 `(0.06, 0.05, 0.05)`（长度 3，每项 `> 0` 且有限）。
  - `apply_payload(model: Any, spec: Optional[PayloadSpec]) -> dict[str, Any]`：
    - `spec is None` → 原地不改动 `model`，返回 `{"applied": False}`。
    - 模块级 `_APPLIED_IDS: set[int]` 记录 `id(model)`，同一对象二次调用抛 `RuntimeError` 防重复叠加。
    - Lazy `import pinocchio as pin`：`jid = model.getJointId(spec.parent_joint)`，若 `jid >= model.njoints` 或 `jid <= 0` 抛 `ValueError`；等效质量 `m = spec.mass_kg * spec.scale`；盒体惯量 `a, b, c = spec.box_m`，`I = diag(m/12*(b²+c²), m/12*(a²+c²), m/12*(a²+b²))`；`model.inertias[jid] = model.inertias[jid] + pin.Inertia(m, spec.com, I)`。
    - 返回 `{"applied": True, "mass_kg": float(m), "com_link6_m": [float(v) for v in spec.com], "scale": float(spec.scale), "parent_joint": spec.parent_joint}`。
  - `payload_gravity_delta_regressor(model: Any, data: Any, q_pad: np.ndarray, joint_id: int) -> np.ndarray`：
    - 返回 `(model.nv, 4)` 矩阵 `A`，列对应 `[m, m*px, m*py, m*pz]`：`A[:, 0] = 9.81 * J[2]`，`A[:, 1+k] = 9.81 * (J[3] * R[1, k] - J[4] * R[0, k])`（`J = pin.getJointJacobian(model, data, joint_id, pin.LOCAL_WORLD_ALIGNED)`，`R = data.oMi[joint_id].rotation`）。

### `T2` 接入 `G/drivers/robot/grasp_driver.py`（`~30 行`）

- 修改文件：[grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py)
  - `__init__`（[L110-124](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L110-L124)）：签名末尾新增 `payload: Optional[dict] = None`。
  - 模型加载后调用（[L149-155](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L149-L155)）：在 `self._model = load_robot_model()` 和 `self._n = self._arm_group.num_joints` 之后、`self._parse_friction(friction_ff)` **之前**，调用 `self._apply_payload(payload, controller)`。
  - 新增方法 `_apply_payload(self, payload_cfg: Optional[dict], controller: Any) -> None`：
    - `spec = parse_payload(payload_cfg)`，`self._payload_spec = spec`。
    - `spec is None` 时设 `self._payload_info = {"applied": False}` 直接返回（零 Pinocchio 改动）。
    - 非 `None` 时：对 `self._model`（供 `inertia_ff`、`teach_flow`、`touch_test`）及 `controller._model`（若非 `None`、非同一对象且具 `inertias` 属性，供 [L1043](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1043) 500 Hz `compute_generalized_gravity` 使用）各调用一次 `apply_payload(..., spec)`；记录 `self._payload_info = info` 并打印 `[payload] {parent_joint} +{mass_g:.0f} g @ ({x:.0f},{y:.0f},{z:.0f}) mm scale {scale:.2f}`。
  - `rt_backend` 守卫（[L301-317](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L301-L317)）：在 `_rt_want == "cpp"` 前置门禁块内增加 `if self._payload_spec is not None: raise RuntimeError(...)`（fail-closed 拒绝混用）。
  - 核查备注：[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L399) 仅消费外部传入的 `controller._model` 或 `grasp_driver._model`，无自建 `load_robot_model()` 运行时重力路径。

### `T3` 接线 `G/scripts/main.py`（`~1 行`）

- 修改文件：[main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1110-L1121)
  - 在 `GraspDriver(...)` 构造调用的 `inertia_ff=robot_cfg.get("inertia_ff"),` 后增加 `payload=robot_cfg.get("payload"),`。

### `T4` 配置预埋 `G/config/default.yaml` 与源校验登记（`~14 行` + 登记）

- 修改文件：[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L119-L124)
  - 在 `robot.inertia_ff` 块之后、`gripper:` 之前新增 `robot.payload` 段，默认 `enabled: false`、`mass_kg: 0.120`、`com_link6_m: [0.080, -0.003, 0.045]`、`scale: 0.5`、`parent_joint: joint6`、`box_m: [0.06, 0.05, 0.05]`。
- 同步登记：[verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 的 `ALLOWED_LOCAL_MODS` 中 `config/default.yaml`（[L205](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L205)）、`scripts/main.py`（[L437](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L437)）、`drivers/robot/grasp_driver.py`（[L566](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L566)）各追加 `# + 20261125-03: ...`；新文件登记到文件末尾新文件清单注释。

### `T5` 新建离线负载拟合与验收脚本 `G/scripts/analysis/payload_gravity_fit.py`（`~170 行`）

- 目标路径：[payload_gravity_fit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/payload_gravity_fit.py)（只读离线，不动臂）。
- 复用：[j1_friction_identify.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/j1_friction_identify.py#L71-L85) 风格新增 `load_joint_mit_all()` 从 `rebotarm_rs.yaml` 动态读取 6 轴 `kp/kd`（禁止硬编码）；复用 `utils.motion_trace.load_trace/smoothed_velocity` 与 `utils.payload.payload_gravity_delta_regressor`。
- CLI：`payload_gravity_fit.py NPZ [NPZ...] [--mass 0.12 --com 0.08 -0.003 0.045] [--fit-mass] [--fit-free] [--json out.json]`。
- 样本筛选：有限 `q_meas/q_cmd` 且 `max|q_cmd - q_meas| < 0.05` rad；连续有效段 `>= 300` 拍；每 10 拍抽样 1 点；`max|np.gradient(qd_cmd, dt)| < 0.5` rad/s²；关节 `j` 仅在 `|qd_cmd_j| > 0.08` rad/s 时纳入。残余 `y_j = kp_j(q_cmd - q_meas) + kd_j(qd_cmd - v_fd)`。
- 输出四视图：(a) 基线（仅拟合 J2–J5 Coulomb 符号项后的偏置与 rms）；(b) 给定 `--mass/--com` 扣除 `Δg` 预测后的残余偏置（真机开 payload 后直接看 `(a)`）；(c) `--fit-mass` 固定 `--com` 拟合质量；(d) `--fit-free` 四参自由拟合并打印质心不可辨识警告。

### `T6` 新建离线单元测试 `tests/test_payload_gravity.py`（`~130 行`）

- 目标路径：[test_payload_gravity.py](file:///mnt/rebot/rebotRS/tests/test_payload_gravity.py)（参照 [test_preview_smooth.py](file:///mnt/rebot/rebotRS/tests/test_preview_smooth.py#L19-L42) 导入与 `GraspDriver.__new__` 模式）。
- 7 项必测断言：
  1. `parse_payload`：`None` / `enabled: false` 返回 `None`；`enabled: true` 缺/null 字段、越界、`bool`/`str`、非法 `com`/`scale` 均抛 `ValueError`。
  2. `apply_payload(model, None)` 保持所有 `model.inertias[i]` 逐位一致。
  3. 真实 URDF 模型叠加 `0.12 kg @ (0.08, -0.003, 0.045)`、`scale=1.0`：5 组随机 `q` 上 `g_after - g_before` 与 `payload_gravity_delta_regressor @ [m, m*com]` 误差 `< 1e-9`；`oMf[gripper_end]` 前后逐位相等。
  4. `scale=0.5` 时 `Δg` 精确等于 `scale=1.0` 的一半（`< 1e-12`）。
  5. 同一 `model` 二次调用抛 `RuntimeError`；不存在的 `parent_joint` 抛 `ValueError`。
  6. `GraspDriver._apply_payload`：`gd._model` 与 `controller._model` 各自或共享对象行为正确，`rt_backend='cpp'` 混用抛 `RuntimeError`。
  7. 读取真实 [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml) `robot.payload`（`enabled: false`）→ `parse_payload` 返回 `None`。

---

## 三、验收门禁

### 1. 离线命令与必测断言

```bash
cd /mnt/rebot/rebotRS
PY=/home/knox/miniforge3/envs/rebot/bin/python
$PY -m pytest -q tests/test_payload_gravity.py
$PY -m pytest -q tests/test_preview_smooth.py tests/test_rt_integration.py tests/test_rt_loop_core.py tests/test_teach_lock.py
$PY scripts/verify_sources.py ; echo "verify exit=$?"
cd reference/reBot-DevArm-Grasp
$PY scripts/checks/friction_ff_offline_check.py ; echo "fric exit=$?"
$PY scripts/analysis/payload_gravity_fit.py Log/trace/20261124-162055_exit.npz Log/trace/20261124-162344_exit.npz Log/trace/20261124-162528_exit.npz --mass 0.12 --com 0.08 -0.003 0.045 --fit-mass
```

必测预期：
- 新单测 `tests/test_payload_gravity.py` 全绿；既有 4 个测试文件与 `friction_ff_offline_check.py` 无回归；`verify_sources.py` 退出码 `0`。
- `payload_gravity_fit.py` 在三份 11-24 npz 上复现：基线偏置 J2 `≈ -0.44`、J3 `≈ +0.37`、J4 `≈ +0.25` N·m；`--fit-mass --com 0.08 -0.003 0.045` 拟合质量 `≈ 120 g`；扣除 `0.12 kg` 后 J2/J3 `|偏置| <= 0.10` N·m（允许 `±0.02 N·m / ±5 g` 容差）。

### 2. 有支撑真机灰度步骤（人工操作，严禁脚本自动上电）

1. 机械臂支撑到位，确认 `config/default.yaml` 中 `rt_backend: "python"`、`robot.motion_trace.enabled: true`。
2. 设 `robot.payload.enabled: true`、`scale: 0.5`，跑 `main.py --side` 2–3 把，核对启动输出 `[payload] joint6 +120 g @ (80,-3,45) mm scale 0.50` 与保持段有无异常。
3. 用新录制的 trace 跑 `$PY scripts/analysis/payload_gravity_fit.py <新npz>`，确认基线栏 J2/J3 偏置减半（约 `-0.22 / +0.19 N·m`）。
4. 改 `scale: 1.0` 再跑 2–3 把，验收 J2/J3 `|偏置| <= 0.10 N·m`、停稳误差 p90 明显低于 `0.48° / 0.55°`、`motion_trace_report.py` 中 `close_gripper` 段 TCP 静态偏差下降。
5. 任一步骤发现异常，立即把 `robot.payload.enabled` 改回 `false`。

---

## 四、落地记录（2026-11-25 离线部分已落地）

### 1. 复用清单与改动摘要

| 资产 / 模块 | 复用点（文件、函数 / 常量、行号） | 本次改动 |
|---|---|---|
| 运行时注入模块 `G/utils/payload.py` | 沿用 `GraspDriver._parse_inertia` 的 fail-closed 校验规范与 `pin.Inertia` 叠加方式 | 新增 [payload.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/payload.py#L1-L193)（`PAYLOAD_KEYS`、`PayloadSpec`、`parse_payload`、`apply_payload`、`payload_gravity_delta_regressor`，含 `weakref.finalize` 防重复叠加保护） |
| 驱动接入 `G/drivers/robot/grasp_driver.py` | 复用 [L149](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L149) `self._model` 与 [L1068](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L1068) `c._model` 重力前馈链；沿用 [L305-L321](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L305-L321) `rt_backend=='cpp'` 守卫模式 | `__init__` 新增 `payload=None`（[L129](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L129)）；加载模型后调用 `_apply_payload`（[L154](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L154), [L860-L879](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L860-L879)）；增加 `rt_backend='cpp'` 混用报错（[L306-L309](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L306-L309)） |
| 主程序接线 `G/scripts/main.py` | 复用 [L1110-L1122](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1110-L1122) `GraspDriver(...)` 构造传参 | 透传 `payload=robot_cfg.get("payload"),`（[L1120](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1120)） |
| 配置预埋 `G/config/default.yaml` | 紧接 `robot.inertia_ff` 后置入 `robot.payload`（[L124-L135](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L124-L135)） | 默认 `enabled: false`、`mass_kg: 0.120`、`com_link6_m: [0.080, -0.003, 0.045]`、`scale: 0.5` |
| 离线拟合脚本 `G/scripts/analysis/payload_gravity_fit.py` | 复用 `utils.motion_trace`（`load_trace`/`smoothed_velocity`）、`utils.camera_utils.load_config`、`utils.payload.payload_gravity_delta_regressor`，仿 [j1_friction_identify.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/j1_friction_identify.py#L71-L85) 从 `rebotarm_rs.yaml` 读 6 轴 MIT 增益 | 新增 [payload_gravity_fit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/analysis/payload_gravity_fit.py#L1-L277)（只读离线脚本） |
| 离线单测 `tests/test_payload_gravity.py` | 参照 [test_preview_smooth.py](file:///mnt/rebot/rebotRS/tests/test_preview_smooth.py#L19-L42) 导入与 `GraspDriver.__new__` 模式 | 新增 [test_payload_gravity.py](file:///mnt/rebot/rebotRS/tests/test_payload_gravity.py#L1-L257)（7 项测试） |
| 上游源校验登记 | [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) `ALLOWED_LOCAL_MODS` 与新文件清单 | 登记 `config/default.yaml`、`scripts/main.py`、`drivers/robot/grasp_driver.py` 及 3 个新文件 |

- **遗留核查确认**：[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L399) 使用调用方传入的 `controller._model` / `grasp_driver._model`，无自建 `load_robot_model()` 运行时重力路径。

### 2. 门禁运行结果摘要

- `pytest -q tests/test_payload_gravity.py`：**`7 passed in 0.22s`**。
- `pytest -q tests/test_preview_smooth.py tests/test_rt_integration.py tests/test_rt_loop_core.py tests/test_teach_lock.py`：**`78 passed, 1 failed`**（唯一失败 `TestUIKeepaliveHooks.test_stream_path_pumps` 已通过 `git stash` 在未改动代码基线 `299fe42` 上复核确认：系 `20261124-04 T3` 在 `safe_exit.py:711` 为 `stream.load` 新增 `V=`/`A=` 关键字参数而既有测试 stub lambda 未同步所致，与本改动无关）。
- `python scripts/verify_sources.py`：10 个仓库全部 `OK`，**`verify exit=0`**。
- `python scripts/checks/friction_ff_offline_check.py`：**`FRICTION FF CHECK PASS`**，**`fric exit=0`**（1 个既有 `Log/ik` 夹具缺失 `[SKIP]`）。
- `payload_gravity_fit.py` 在 11-24 三份 exit trace（9,871 候选帧、4,762 条联合观测）复现结果：
  - `[a: baseline]`: `overall_rms=0.451 N·m`，`bias`: `J2 -0.437 / J3 +0.371 / J4 +0.245 / J5 +0.023` N·m
  - `[b: +delta_g(120g @ [80.0, -3.0, 45.0]mm)]`: `overall_rms=0.275 N·m`，`bias`: `J2 +0.013 / J3 -0.069 / J4 +0.077 / J5 +0.014` N·m
  - `[c: fit_mass (COM fixed)]`: `fitted mass: 119.5 g`，`overall_rms=0.275 N·m`，`bias`: `J2 +0.011 / J3 -0.068 / J4 +0.078 / J5 +0.014` N·m
  - `[d: fit_free (4-param)]`: `fitted mass: 149.3 g, COM(link6): [68.5, -2.2, -51.0] mm`，`overall_rms=0.270 N·m`

### 3. 复核补丁与最终离线门禁（2026-11-25）

- `tests/test_preview_smooth.py` 的 `stream.load` stub 同步 `V=None/A=None` 关键字（对齐 20261124-04 T3 接口；非 payload 生产代码改动），四项指定回归由 `78 passed, 1 failed` 修为 **`79 passed`**。
- `tests/test_scripts_layout.py` 与 `scripts/README.md` 登记 `analysis/payload_gravity_fit.py`（analysis 目录 12→13 个脚本）；`pytest -q tests/test_scripts_layout.py`：**`5 passed, 628 subtests passed`**。
- 全量离线测试 `pytest -q tests`：**`591 passed, 2 skipped, 631 subtests passed`**；`verify_sources.py` 复核仍为 **`exit=0`**。

---

## 五、真机灰度验收记录（2026-11-25）

### 1. 测试批次

- `scale = 0.5`：`Log/trace/20261125-152928_exit.npz`（3 把抓取，`97 s`，`n_obs = 1306`）
- `scale = 1.0`：`Log/trace/20261125-153340_exit.npz`（5 把抓取，`n_obs = 1516`）
- 基线对照：11-24 三份未补偿 trace（`162055 / 162344 / 162528_exit.npz`，`n_obs = 4762`）

### 2. 重力偏置验收（`payload_gravity_fit.py` 基线栏，N·m）

| 指标 | 未补偿 11-24 | `scale 0.5` | `scale 1.0` | 门禁 |
|---|---|---|---|---|
| J2 | `−0.437` | `−0.269` | **`+0.060`** | ✅ `≤0.10` |
| J3 | `+0.371` | `+0.135` | **`−0.057`** | ✅ `≤0.10` |
| J4 | `+0.245` | `+0.147` | **`+0.097`** | 🟡 边缘内 |
| J5 | `+0.023` | `+0.038` | `+0.018` | ✅ |
| overall rms | `0.451` | `0.356` | **`0.310`** | `−31%` |

- `scale 0.5` 批同会话还原未补偿偏置为 `−0.490 / +0.339 / +0.221` N·m（问题可复现）；该批残余拟合需再补 `71.5 g` → 总量约 `131 g`（与 `120 g` 一致）；当时预测 `scale 1.0` 为 `−0.049 / −0.068 / +0.072`，实测 `+0.060 / −0.057 / +0.097`，基本吻合。

### 3. 静态 TCP 误差对比（`FK(q_meas) − FK(q_cmd)` rms，段内去掉前 50 拍）

| 段 | 未补偿（12 段） | `0.5`（3 段） | `1.0`（5 段） |
|---|---|---|---|
| `visual_servo` | `4.48 mm [3.02–7.80]` | `4.45 mm` | **`2.97 mm [2.17–3.75]`（`−34%`）** |
| `descend` | `4.94 mm [3.17–7.34]` | `4.27 mm` | **`3.86 mm`（`−22%`）** |
| `close_gripper` | `4.97 mm [2.93–10.38]` | `3.36 mm` | **`2.82 mm [1.15–6.25]`（`−43%`）** |
| `close_gripper` J3/J4 平均误差 | `0.14° / 0.35°` | `0.08° / 0.23°` | **`0.06° / 0.18°`** |

### 4. 排除项说明

- `153340` 中一段 `idle` 出现 J1 误差 `61°`、TCP `17 mm`：操作者确认那段时间手动把 J1 往右转过，属于记录假象（指令未同步刷新；`payload` 对 J1 的力矩增量为 `0`）。下一段 `reobserve` 时 J1 误差即回到 `0.25°`。转动期间 J2–J6 误差都在 `0.4°` 以内，没有下沉或漂移。
- `motion_trace_report --compare` 按段名顺序配对，3 把对 5 把会错位，比值不能作为对比依据。
- `rest_settle` 末帧 J3 `1.7°` / J4 `1.0°`，与未补偿时一致（`0.99×`），是折叠位支撑加增益渐松状态下的正常现象。

### 5. 结论与下一步转接

- **结论**：真机验收通过，将 `robot.payload` 默认配置固化为 `enabled: true, scale: 1.0`；`rt_backend` 仍须保持 `"python"`。
- **剩余误差去向（转入下一任务）**：`scale 1.0` 下静态 TCP 误差带符号占比，J1 分别为 `visual_servo` `66%` / `descend` `70%` / `close_gripper` `73%`，J2+J3 只占 `20–35%`。J1 小角度修正被静摩擦吃掉：指令 `+0.27 / +0.46 / +0.53 / −0.95°` 时实际只转了 `+0.20 / +0.20 / +0.13 / −0.51°`（`25–74%`），`>= 2.6°` 的转动基本到位。下一步先做 J1 规划层小修正（先退后进、伺服用实测基准、死区统计），之后再做 J2/J3 摩擦辨识。
