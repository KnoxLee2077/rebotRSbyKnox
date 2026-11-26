# SWE 任务书 `20261125-04`：C++ 安全上线路线（Part A）+ 项目分级目录与治理（Part B）

## 前置信息与安全边界

- **仓库根路径**：`/mnt/rebot/rebotRS`；**主开发目录**：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`；**离线单测**：`/mnt/rebot/rebotRS/tests`
- **强制环境命令**（严禁系统裸 `python3` / `cmake`）：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - C++ 编译：`/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j`（`build/CMakeCache.txt` 已绑定 rebot-ros 的 cmake + ninja，**严禁新建 build 目录或更换生成器**；`.so` 由 `LIBRARY_OUTPUT_DIRECTORY` 输出到 `cpp_core/`）
  - Git：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **执行顺序（强制）**：`T1 → T2 → T3 → T4 → T5`（Part A 严格串行，前一项门禁全绿才可开始下一项）；Part B 的 `T6/T7` 只涉及文档和测试、零运行风险，可与 T1/T2 并行，但**不得与 T1 同时改 `cpp_core/`**。
- **协作与安全红线（违反任一条直接打回）**：
  1. `reference/reBotArm_control_py/**` 零字节改动；`scripts/verify_sources.py` 必须退出码 `0`。
  2. `config/default.yaml` 中 `planner_backend` / `rt_backend` **默认值保持 `"python"`**；`direct_outbound_phase_sync` / `direct_return_blended_arc` 保持 `false`；**严禁改动** `friction_ff`、`inertia_ff`、`payload`、`motion_limits` 的任何数值（本单只允许改第 130 行附近一行注释，见 T2）。
  3. 所有 C++ 新路径**默认关闭**；能力不满足时必须在**上电前**抛错（fail-closed），严禁静默回退。
  4. AGENTS §4 电机铁律：反馈丢失时禁止回退 `0.0` 位姿或用 `0.0` 算重力；500 Hz 环内禁止阻塞 SDO；半空禁止失能；重力轴（J2/J3/J5）禁止 `kp=0`；严禁调高 `MIT.kd`。
  5. **SWE 不上真机**。T3/T5 的实机步骤由操作者在有独立支撑的条件下执行，SWE 只交付离线门禁、流程文档和判定脚本命令。
  6. 改动上游锁定文件 `drivers/robot/grasp_driver.py` 时，必须在 `scripts/verify_sources.py` 的 `ALLOWED_LOCAL_MODS` 中，于 grasp_driver 登记注释块末尾（`"drivers/robot/grasp_driver.py",` 之前，约 [L560-L573](file:///mnt/rebot/rebotRS/scripts/verify_sources.py#L560-L573)）追加说明。
  7. **严禁移动或重命名**现有的 `utils/*.py`、`cpp_core/src/*.cpp`、`cpp_core/include/*.hpp`、`docs/*` 文件（历史任务书大量使用绝对路径链接，搬迁会全部失效）；目录治理只做"分层登记 + 门禁测试 + 索引"，不做物理搬迁。
- **严禁触碰**：`reference/reBotArm_control_py/**`、`config/rebotarm_rs.yaml`、`provenance/upstream-lock.json`、`utils/grasp_flow.py` / `utils/visual_servo.py` 的业务逻辑、`scripts/` 根目录下 7 个上游锁定脚本。

---

## 一、实测病根与量化依据

| 编号 | 实测病根 | 量化证据（本机实测 / 文档可查） | 对应任务 |
|---|---|---|---|
| E1 | C++ 资产已编好但三个开关全关 | `cpp_core/_rebot_cpp_core.cpython-312-x86_64-linux-gnu.so` 963 KB（11-24 20:01 编译），4 个模块共 2887 行；[default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L69-L74) 中 `planner_backend: "python"`、`rt_backend: "python"` | T2/T3/T5 |
| E2 | `rt_backend=cpp` 与今天上线的 payload 互斥 | [grasp_driver.py L305-L309](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L305-L309) 硬拒：`rt_backend='cpp' 尚不支持 robot.payload（RtLoopCore 独立加载 URDF）`；C++ 侧 [IkPlannerCore 构造 L29-L33](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/ik_planner_core.cpp#L29-L33) 只用 `urdf::buildModel`，无负载注入接口 | T2 |
| E3 | 已有上电前对拍护栏，可以直接复用 | [grasp_driver.py L384-L419](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L384-L419)：C++ `gravity/rnea` 与 Python `self._model`（已注入 payload）对拍，误差 `<1e-9`，否则在上电前 `RuntimeError` | T2 |
| E4 | Python 500 Hz 环的断档**不在运动段** | `192156/193010_exit.npz`：>10 ms 断档 91/50 次，**全部发生在 `qd_cmd=0` 的静止段**（idle/reobserve/close_gripper），最大 185.7/162.7 ms；**运动段** dt 最大 3.1/2.7 ms，>5 ms 为 0 次 | T5（切 C++ 环的收益在静止保持段，不在运动平顺性） |
| E5 | C++ 选解已逐位一致、收益确定 | [Phase 1 报告](file:///mnt/rebot/rebotRS/docs/taskbooks/20261124-01_phase1_report_T0_T4.md)：61/61 会话逐位一致；IK 链提速 30.7×/36.9×；选解墙钟 P50 183→41 ms（安静机）；选解路径不调用重力/动力学（`ik_candidates`/`attitude_candidates`/`arm_planner`/`ik_plan` 中无 `compute_generalized_gravity`），因此**不受 payload 影响** | T3 |
| E6 | `rt_backend=cpp` 从未通过真机 | [20261124-02](file:///mnt/rebot/rebotRS/docs/taskbooks/20261124-02_rt_cpp_hotfix.md) 首次上机暴露 5 个硬伤（上电后 dlopen 崩溃、急停标志被覆盖、环内阻塞 SDO、渐松软趴、线程 UAF），已离线修复，台账状态为"**待 T8 有支撑真机验证**" | T5 |
| E7 | 离线门禁基线全绿 | 本机实测 `pytest tests/test_cpp_ik_planner_parity.py tests/test_rt_loop_core.py tests/test_rt_integration.py tests/test_rt_state_proxy.py tests/test_payload_gravity.py`：**48 passed / 51.8 s** | 全部 |
| E8 | 剩余 CPU 热点在视觉点云 | [cpp_phase1_nonik_top10.json](file:///mnt/rebot/rebotRS/docs/cpp_phase1_nonik_top10.json)：`flying_pixels` 120.5 ms，`np.linalg.svd` 3054 次共 45.5 ms；已有定稿任务书 [20261125-02](file:///mnt/rebot/rebotRS/docs/taskbooks/20261125-02_swe_task_cpp_vision_cloud_core.md) | T4 |
| E9 | 目录缺少分层约束 | `utils/` 平铺 35 个模块，上游 7 个与自写 28 个混在一起；`utils/*.py` 内部跨模块 import 共 45 处，没有任何方向约束；`bindings.cpp` 808 行，同时被 20261124-04 与 20261125-02 两单修改，冲突风险高 | T1/T6/T7 |

**明确不做**：`grasp_flow.py` / `visual_servo.py` 等编排层改写 C++（零性能收益）；YOLO 改写（应走 TensorRT/ONNX 另立项）；切换 `smooth_traj` 两个开关（归 20261124-04 管）。

---

## 二、分项实施规范

### Part A：C++ 安全上线

#### `T1`：`bindings.cpp` 按模块拆分 + `cpp_core/README.md`（零行为变更，`~60 行净增`，搬移约 800 行）
- **目的**：给 T2、20261124-04、20261125-02 三处 C++ 改动分开落点，减少冲突。
- **改动**：
  1. 新建 `cpp_core/src/bindings_common.hpp`：声明 `void register_planner(pybind11::module_&); void register_rt(pybind11::module_&); void register_traj(pybind11::module_&);`
  2. 按现有内容原样搬移（只移动，不改逻辑）：
     - `bindings_planner.cpp`：[`IkPlannerCore` 绑定 L66-L347](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp#L66) 和 `se3_interp`；
     - `bindings_rt.cpp`：`RtSharedState`、`MotorSink` / `AbiMotorSink` / `MockMotorAbi` / `PyCallbackMotorSink`、`RtLoopCore`，以及 L478 处模块级函数；
     - `bindings_traj.cpp`：smooth_traj 相关绑定。
     原 `bindings.cpp` 只保留 `PYBIND11_MODULE` 和三处 `register_*` 调用。共享的辅助函数/类型转换放进 `bindings_common.hpp`（`inline`）。
  3. `CMakeLists.txt` 的 `pybind11_add_module(_rebot_cpp_core ...)` 加入新增源文件。
  4. 新建 `cpp_core/README.md`：模块表（模块 | 头文件 | 源文件 | 绑定文件 | Python 门面 | 对拍测试 | 默认开关与状态），并注明"执行 20261125-02 时视觉绑定写入新建的 `bindings_vision.cpp` + `register_vision`；20261124-04 的轨迹绑定写入 `bindings_traj.cpp`"。
- **API 表面逐项一致门禁**：改动前后各跑一次下面的脚本，两份 JSON 必须完全相同。
  ```bash
  cd /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp && /home/knox/miniforge3/envs/rebot/bin/python -c "
  import json,sys; sys.path.insert(0,'.'); from cpp_core import _rebot_cpp_core as C
  print(json.dumps({n: sorted(dir(getattr(C,n))) for n in sorted(dir(C)) if not n.startswith('__')}, indent=1))" > /tmp/api_before.json
  ```

#### `T2`：C++ payload 注入，解除 `rt_backend=cpp` 与 payload 的互斥（`~210 行，其中测试 ~120 行`）
- **C++（`~45 行`）**：
  - [ik_planner_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/ik_planner_core.hpp) / [.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/ik_planner_core.cpp)：新增 `void addPayload(const std::string& parent_joint, double mass_kg, const Eigen::Vector3d& com, const Eigen::Vector3d& box_m);` 与 `bool payloadApplied() const;`。语义**逐项对齐** [utils/payload.py apply_payload L134-L174](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/payload.py#L134-L174)：
    - `jid = model_.getJointId(parent_joint)`，`jid<=0 || jid>=njoints` 时抛 `std::invalid_argument`；
    - `mass_kg∉(0,1]` 或 `box` 任一分量 `<=0` 时抛 `std::invalid_argument`；
    - 已注入过再调用时抛 `std::runtime_error`（拒绝重复注入）；
    - 惯量 `I = diag(m/12·(b²+c²), m/12·(a²+c²), m/12·(a²+b²))`，然后 `model_.inertias[jid] += pinocchio::Inertia(m, com, I)`；
    - **注入后重建由 `model_` 派生的所有 `pinocchio::Data` 实例**（坑点：若类内存在多份 Data，比如批处理/线程用的，必须全部重建）。
  - [rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp)：`RtLoopCore::add_payload(...)` 转发给 `planner_.addPayload`（`compute_gravity` L600 与 `inertia_extra` L660-L682 都走 `planner_`）；控制环已启动时调用要抛 `std::logic_error`（用类内已有的运行状态标志判断）。
  - 绑定（T1 拆分后写进 `bindings_planner.cpp` / `bindings_rt.cpp`）：两个类都加 `.def("add_payload", ..., py::arg("parent_joint"), py::arg("mass_kg"), py::arg("com"), py::arg("box"))` 和 `.def_property_readonly("payload_applied", ...)`。
- **Python（`~20 行`）**：
  - [utils/rt_backend.py build_rt_loop_core L249-L266](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L249-L266)：构造 core 后执行：
    ```python
    spec = getattr(driver, "_payload_spec", None)
    if spec is not None:
        if not hasattr(core, "add_payload"):
            raise RuntimeError("rt_backend='cpp': _rebot_cpp_core 过旧，不支持 add_payload；请重编 cpp_core")
        core.add_payload(str(spec.parent_joint), float(spec.mass_kg * spec.scale),
                         np.asarray(spec.com, dtype=np.float64), np.asarray(spec.box_m, dtype=np.float64))
    ```
    质量传 `mass_kg*scale`，与 `apply_payload` 一致。
  - [grasp_driver.py L305-L309](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L305-L309)：**只删除** payload 互斥的 `raise`，其余守卫（motion_smoothing / mit / contact / deep_check）全部保留。真正的兜底是**既有的** L384-L419 上电前 `g/rnea <1e-9` 对拍：Python 模型带 payload、C++ 没注入或注入不一致时，会在上电前拒绝。该段**不得修改**。
  - `verify_sources.py` 的 grasp_driver 登记块追加：`# + 20261125-04 T2: 删除 rt_backend=='cpp' 与 payload 互斥 raise；payload 改由 utils/rt_backend.build_rt_loop_core 调 RtLoopCore.add_payload 注入，并由既有上电前 g/rnea <1e-9 对拍兜底（fail-closed）。`
  - [default.yaml L130](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L130) 注释中的"rt_backend=cpp 时禁开。"改为"rt_backend=cpp 自 20261125-04 T2 起由 RtLoopCore.add_payload 同步注入，并经上电前 g/rnea<1e-9 对拍（失败即拒绝上电）。"**只改注释，不改任何值**。
  - **`planner_backend` 的选解 planner（`cpp_core.build_planner`）不注入 payload**：选解不用动力学，保持 61/61 会话逐位一致。
- **新测试 `tests/test_cpp_payload_parity.py`（`~120 行`，风格参照 `tests/test_payload_gravity.py` / `tests/test_rt_loop_core.py`）**：
  1. `IkPlannerCore` 调 `add_payload` 后，与 Python `load_robot_model()+apply_payload` 对比：200 组固定种子的随机 `(q, qd, qdd)`（q 在关节限位内），`max|Δg|<1e-9`，`max|Δrnea|<1e-9`；
  2. 非空断言：不注入时至少一个姿态下 J2 或 J3 的 `|Δg| > 1e-3`；
  3. 重复注入抛错；错误关节名、`mass=0`、`mass=1.5`、`box` 含 0 都抛错；
  4. `RtLoopCore`（沿用 `test_rt_loop_core.py` 的 `MockMotorAbi` 构造方式）注入后 `gravity/rnea` 对拍 `<1e-9`；控制环运行中调用 `add_payload` 抛错；
  5. 集成用例（复用 `test_rt_integration.py` 的夹具）：payload 开 + `rt_backend=cpp` 时能正常构造，并通过上电前对拍；把 C++ 侧故意只注入 `0.5×mass`（monkeypatch 包装 `add_payload`）时，必须抛 `RuntimeError` 且信息含 `Pinocchio model mismatch`。

#### `T3`：`planner_backend=cpp` 有支撑灰度（SWE `0 行`业务代码；只做离线复核和记录）
- **SWE**：复核 E5 结论。`grep -n "compute_generalized_gravity\|compute_inverse_dynamics\|\.gravity(\|\.rnea(" utils/ik_candidates.py utils/attitude_candidates.py utils/arm_planner.py utils/ik_plan.py utils/ik_session.py` 必须零命中，把输出贴进交付说明；`tests/test_cpp_ik_planner_parity.py` 全过。
- **操作者（有支撑）**：CLI 已有开关 [main.py L667](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L667)：`--planner-backend cpp`，不改 yaml。同一天先跑 Python 基线，再跑 cpp：顶抓 5 把 + `--side` 5 把。
- **通过判据**：cpp 组 holding 率不低于 Python 基线；无异常或回退报错；启动打印 `[cpp] planner_backend=cpp`。默认值改成 `"cpp"` **由用户另行决定，SWE 不改**。

#### `T4`：按门禁执行 [20261125-02 vision_cloud_core](file:///mnt/rebot/rebotRS/docs/taskbooks/20261125-02_swe_task_cpp_vision_cloud_core.md)（工作量见该单）
- **前置条件**：T1~T3 全部通过。
- **对 20261125-02 的唯一调整**：其 T2"改 `bindings.cpp`"改为新建 `bindings_vision.cpp` + `register_vision`，并在 `bindings.cpp` 中注册。
- **追加红线**：视觉核默认关闭；对 Python 参考实现逐帧对拍（点集逐位一致，或 `<1e-9`）；能力不满足时上电前抛错。

#### `T5`：`rt_backend=cpp` T8 分级实机流程文档（SWE 写文档 `~130 行`，0 行代码；操作者最后执行）
- **新建** `docs/RT_CPP切换-实机流程.md`（命名对齐现有的 `IK多候选-实机流程.md`）。内容如下：
  - **前置条件**：T2 合入；48 项基线测试 + `test_cpp_payload_parity` 全过；独立支撑就位；急停热键可用。
  - **S0 离线**：`--rt-backend cpp` 上电前自检全过（模型、ABI、payload 对拍）。
  - **S1 折叠位保持 60 s**，然后 Ctrl+Space 急停→恢复→正常退出。判据：保持段 loop 间隔 max `<10 ms`（Python 基线 107~186 ms）；monitor 零触发；急停立即刚性保持、无下坠；safe_exit 渐松期间 J2/J3 位置变化 `≤0.5°`（录波）。
  - **S2**：只做 ready 往返（`sdk_move`）。
  - **S3**：顶抓 3 把。
  - **S4**：`--side` 3 把。
  - **S2~S4 判据**：用 `scripts/analysis/motion_trace_report.py <cpp.npz> --compare <同日python.npz>` 判定，运动段 dt max `≤3 ms`；各段 `track_err_max_deg` 与 `tremor_tcp_mm` 不超过 Python 基线的 1.1 倍。
  - **回滚触发**：任一 monitor 误触发、急停异常、运动段间隔 `>10 ms`、对拍报错 → 立即停机，改回 `--rt-backend python` 并记录录波。`default.yaml` 默认值不改，由用户决定。
  - 文档中明确写出：**切 C++ 环的收益在静止保持段的确定性（E4），不在运动段的平顺性。**

### Part B：项目分级目录与治理（不搬文件）

#### `T6`：分层总图 `docs/ARCHITECTURE.md` + import 方向门禁测试 `tests/test_layering.py`（`~150 行文档 + ~130 行测试`）
- **六层定义**（只允许高层 import 低层，同层互引允许）：

| 层 | 职责 | 成员 |
|---|---|---|
| L0 上游与硬件适配 | 只读真源或登记改动 | `reference/reBotArm_control_py/**`、`drivers/camera/**`、`calibration/**`、`utils/{__init__,camera_utils,common_utils,graspnet_utils,ordinary_grasp,transforms,yolo_utils}.py` |
| L1 数值内核 | 纯计算，无 IO、无状态机 | `cpp_core/**`、`utils/cpp_backend.py`、`utils/rs_kinematics/`、`utils/payload.py`、`utils/ik_geometry.py` |
| L2 实时控制与安全 | 500 Hz 环、急停、示教锁、退出 | `drivers/robot/grasp_driver.py`、`utils/{smooth_motion,rt_backend,rt_state_proxy,motion_trace,safe_exit,estop,teach_lock,gripper_contact}.py` |
| L3 规划与感知 | IK/姿态/门禁/伺服/相机桥 | `utils/{arm_planner,ik_candidates,ik_plan,ik_session,attitude_candidates,side_gates,lift_path,base_frame_grasp,visual_servo,global_cam_bridge,handeye_verify}.py` |
| L4 流程编排 | 抓取/示教状态机与入口 | `utils/{grasp_flow,teach_flow,grasp_retry,touch_test}.py`、`scripts/*.py`（根目录 7 个锁定脚本） |
| L5 离线工具 | 分析/标定/校验/单测 | `scripts/{analysis,calib,checks}/`、`tests/`、`tools/` |

- **`ARCHITECTURE.md` 必含内容**：
  - 上表 + mermaid 分层图；
  - "新代码放哪里"规则表（新 C++ 模块 → `cpp_core/{include,src}/<name>_core.*` + `bindings_<name>.cpp` + `cpp_core/__init__.py` 门面 + `tests/test_cpp_<name>_parity.py`；新离线脚本 → `scripts/{analysis,checks,calib}` 并登记 `tests/test_scripts_layout.py` 与 `scripts/README.md`；改上游锁定文件 → 登记 `ALLOWED_LOCAL_MODS`）；
  - **C++ 准入六条**：①实测热点（每把 ≥10 ms，或位于 500 Hz 环内）；②接口两周内无改动；③保留 Python 实现作为逐位/1e-9 对拍基准；④默认关闭、上电前 fail-closed；⑤有对拍测试；⑥有支撑灰度通过后才改默认值；
  - **后端开关矩阵**（`planner_backend`：python 默认，cpp 待 T3 灰度；`rt_backend`：python 默认，cpp 待 T5；`direct_outbound_phase_sync` / `direct_return_blended_arc`：false，归 20261124-04；vision_cloud_core：未实现，归 20261125-02）；
  - 变更登记三件套（`ALLOWED_LOCAL_MODS`、`docs/taskbooks/README.md` 台账、`tests/test_scripts_layout.py`）。
- **`tests/test_layering.py`**（纯 AST，不 import 被测模块）：
  - 解析上表 L0~L4 中所有 `.py`，**包括函数内的局部 import**，收集 `utils.X`、`from utils import X`、`drivers.robot.grasp_driver`、`cpp_core` 这几类边；
  - 断言：①`utils/` 下每个模块（`rs_kinematics` 包整体算一个）都已登记层级，新增未登记模块直接失败；②每条边满足 `layer(dst) <= layer(src)`，否则必须在 `FROZEN_EXCEPTIONS` 中（实现时实测当前违例，逐条冻结，每条附一行注释说明原因）；③`FROZEN_EXCEPTIONS` 中已不存在的边同样判失败（清单只能缩小，不能变陈旧）。

#### `T7`：`docs/README.md` 分类索引 + AGENTS 资产表登记（`~60 行`）
- 新建 `docs/README.md`，**只做索引不搬文件**，按类别列出现有文档：任务书台账（`taskbooks/README.md`）/ 架构（`ARCHITECTURE.md`、`CPP代码导航.md`、`COORDINATES.md`、`普通抓取vs侧抓全链路对比-20261122.md`）/ 实机流程（`首次接机.md`、`运动保护-20261025.md`、`IK多候选-实机流程.md`、`IK震颤定位-实机流程.md`、`RT_CPP切换-实机流程.md`、`MOUNT_RECOVERY.md`）/ 环境（`Linux-Jetson.md`、`WSL环境检查-20261019.md`、`ROS2.md`、`复用与环境迁移.md`）/ 数据报告（`cpp_phase1_nonik_top10.json`、`profile_cpp_candidates_T1_20261124.json`、`figures/`）/ 历史归档（PDF、`源码更新-20261019.md`、`验证记录.md` 等）。并写明新文档命名规范：`<主题>-实机流程.md`、`<主题>-YYYYMMDD.md`、任务书 `YYYYMMDD-NN_<topic>.md`。
- `/mnt/rebot/rebotRS/AGENTS.md` §2 资产索引表追加一行：`| 架构分层与目录规范 | docs/ARCHITECTURE.md（L0~L5 分层、C++ 准入六条、后端开关矩阵；tests/test_layering.py 门禁） |`。

---

## 三、验收门禁

```bash
cd /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp
P=/home/knox/miniforge3/envs/rebot/bin/python
/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build cpp_core/build -j
# T1：API 表面一致
$P -c "import json,sys; sys.path.insert(0,'.'); from cpp_core import _rebot_cpp_core as C; print(json.dumps({n: sorted(dir(getattr(C,n))) for n in sorted(dir(C)) if not n.startswith('__')}, indent=1))" > /tmp/api_after.json
diff /tmp/api_before.json /tmp/api_after.json && echo API_SAME   # T1 必须输出 API_SAME（T2 合入后只允许新增 add_payload/payload_applied）
cd /mnt/rebot/rebotRS
$P -m pytest -q tests/test_cpp_ik_planner_parity.py tests/test_rt_loop_core.py tests/test_rt_integration.py tests/test_rt_state_proxy.py tests/test_payload_gravity.py tests/test_cpp_payload_parity.py tests/test_layering.py tests/test_scripts_layout.py
$P -m pytest -q tests          # 全量回归，不得新增失败
$P scripts/verify_sources.py; echo rc=$?   # rc=0
```

**逐条必测断言**：
1. T1：`API_SAME`；48 项基线测试仍全过。
2. T2：C++ 与 Python 带 payload 的 `g/rnea` 误差 `<1e-9`（200 组）；非空断言成立；重复/非法注入抛错；运行中注入抛错；半量注入触发 `Pinocchio model mismatch`。
3. T2：payload 开 + `rt_backend=cpp` 不再被 L305 拒绝；`planner_backend` 选解对拍 61/61 仍逐位一致。
4. T2：`default.yaml` 的 diff 只有一行注释变化（`git diff -U0 reference/reBot-DevArm-Grasp/config/default.yaml` 可证）。
5. T6：`test_layering` 全过，`FROZEN_EXCEPTIONS` 每条有注释；新增一个未登记的 `utils/_tmp_probe.py` 时测试失败（自测后删除该文件）。
6. 全量 `pytest -q tests` 无新增失败；`verify_sources` 退出码 0。

**交付复用清单要求（AGENTS §1）**：逐项列出复用了什么（文件 + 函数/常量 + 行号）及改动内容，至少包括：`utils/payload.apply_payload`（惯量公式逐项对齐）、`grasp_driver` L384-L419 上电前对拍（原样复用）、`utils/rt_backend.build_rt_loop_core`、`tests/test_rt_loop_core.py` 的 Mock 构造方式、`tests/test_rt_integration.py` 夹具、`scripts/analysis/motion_trace_report.py --compare`（T5 判据）、`scripts/main.py --planner-backend/--rt-backend` 现有 CLI。并在 `docs/taskbooks/README.md` 本单行更新状态与实机战报。
