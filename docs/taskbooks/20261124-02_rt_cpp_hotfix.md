# 任务书 `20261124-02`：`--rt-backend cpp` 五项真机硬伤精简快修规范

- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`/mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp`）
- **强制环境命令**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`
  - CMake 构建：`/home/knox/miniforge3/envs/rebot-ros/bin/cmake --build /mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/build -j`
  - Git：`/home/knox/miniforge3/bin/git -C /mnt/rebot/rebotRS -c safe.directory=/mnt/rebot/rebotRS`
- **协作与安全红线**：
  1. `reference/reBotArm_control_py/**` **零字节改动**（`scripts/verify_sources.py` 必须退出码 `0`）；
  2. `config/default.yaml` 中 `rt_backend` 默认仍保持 `"python"`；
  3. 严禁在 500 Hz 实时环中发 1000 ms 阻塞 SDO 或在丢反馈时回退 `0.0` 算重力（AGENTS §4）；
  4. 严禁在 RT/桥接线程未退出前 `disconnect()` 释放底层电机/控制器句柄（防 UAF）。

---

## 一、实测病根与量化依据

| 编号 | 实测病根 | 量化 / 源码实测证据 | 对应任务 |
|---|---|---|---|
| **B1** | `AbiMotorSink` 硬编码裸名 `"libmotor_abi.so"`，加载路径在 `site-packages/motorbridge/lib/` 且无 `LD_LIBRARY_PATH`；`start()` 先 `enable()` 上电再加载，必崩在带电后 | 本机实跑 `C.AbiMotorSink([1], [1], '0.5.6')` 当场抛 `ValueError: dlopen libmotor_abi.so failed`；[grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L891-L939) 先 `enable()` 后 `AbiMotorSink()` | `T1` |
| **B2** | `RtEventBridge.run()` 构造后永久缓存 `start()` 时仍为 `None` 的 `_estop` / `_teach_lock`，每 `0.4 ms` 将标志踩回 `False` 并丢弃 `EV_MONITOR_FIRE`/`EV_ES_RECORD` | [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1084-L1146) 为先 `start()` 后 `attach_estop` / `attach_teach_lock`；[rt_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L167-L181) | `T2` |
| **B3** | `!switches_on` 分支在丢反馈（`meas_ok_[i]==false`）时于 500 Hz 环同步调 `sdo_pos_f32`（单轴阻塞上限 1000 ms，6 轴 6 s）并回退 `0.0` 算重力 | [rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L848-L863) | `T3` |
| **B4** | `safe_exit._fade_and_disable` 直接覆写 `_mit_kp/_mit_kd` 与 `set_tau_fade`，急停打断时前 ~5 拍（桥接未刷回前）机械臂软趴趴 | [safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L938-L944) | `T4` |
| **B5** | `stop_and_join()` 业务侧 0 处调用，且未 `join()` `RtEventBridge`；`stop_control_loop()` 5 s 超时仍继续 `disable_all() -> ctrl.close()` 导致双路 UAF 风险；缺失上电前配置/模型校验与 `MotionTrace` `cpp` 元数据 | [grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L950-L957)；[rebotarm.py](file:///mnt/rebot/rebotRS/reference/reBotArm_control_py/reBotArm_control_py/actuator/rebotarm.py#L738-L821) | `T5` |

---

## 二、分项实施规范（`T1..T6`）

### `T1`：上电前真实 ABI 库路径解析与版本校验（`~30 行`）
- **[rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L101-L102)**、`[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L45-L60)`：扩展 `load_abi_fn_table(out, expect_version, err, so_path="")`，优先对 `so_path` 尝试 `RTLD_NOW|RTLD_NOLOAD` → `RTLD_NOW|RTLD_LOCAL`，再回退裸名 `"libmotor_abi.so"`。
- **[bindings.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp#L35-L48)**：新增 `resolve_motorbridge_so_path()` 从 `motorbridge.abi.Abi().lib._name` 取真实路径；暴露 `probe_motor_abi(expect_version="0.5.6", so_path="")`，并为 `AbiMotorSink` 增加可选 `so_path` 参。
- **[grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L958-L966)**：`start()` 中**在 `arm.connect()` 与 `enable()` 之前**调用 `C.probe_motor_abi("0.5.6")` 缓存 `self._abi_so_path`；`_start_rt_loop()` 传入该路径构造 `AbiMotorSink`。

### `T2`：`RtEventBridge` 动态同步与 `EStop.trigger()` 零延迟通告（`~25 行`）
- **[rt_backend.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/rt_backend.py#L166-L215)**：`RtEventBridge.run()` 取消循环外对 `es` / `tl` 的按值缓存，改为每轮循环动态读取 `drv._estop` / `drv._teach_lock`，同步推送 `set_estop_attached/active/latched` 与 `set_teach_active`，并向实时 `es` 投递监控/路径事件。
- **[estop.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/estop.py#L388-L470)** & **[grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L568-L595)**：`EStop` 新增 `self._rt_core`；`GraspDriver.attach_estop()` 与 `_start_rt_loop()` 双向绑定 `estop._rt_core = rt`；`EStop.trigger()` 进入 `PENDING` 当拍调用 `rt.notify_estop()`（立即切 `fade_=1.0` + `estop_active_=True` + `estop_latched_=True`），`EStop.release()` 解锁时同步清零标志。

### `T3`：删除 500 Hz 环阻塞 SDO 与 `0.0` 假重力回退（`~15 行`）
- **[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L847-L870)**：删除 `!switches_on` 分支内对 `sdo_pos_f32` 的同步阻塞调用与 `0.0` 回退；统一所有分支在 `meas_ok == false` 时使用最后有效指令构型 `q_cmd` 算重力（`!std::isfinite` 则跳过重力项，绝不合成 `0.0`）。

### `T4`：恢复 `set_hold_fade(f)` 单点同缩 `kp/kd/tau`（`~30 行`）
- **[rt_loop_core.hpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp#L450-L460)** / **[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L575-L586)** / **[bindings.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/bindings.cpp#L510-L520)**：将 `set_tau_fade/tau_fade` 改为 `set_hold_fade/hold_fade`，在 `tick_normal()` 发送端用 `f` 同时缩放 `kp`、`kd`、`tau`；`mon_fire_push()` 与 `notify_estop()` 同拍将 `fade_` 复位 `1.0`。
- **[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L914-L970)**：`cpp` 模式下（`_rt_fade is not None`）不修改 `group._mit_kp/_mit_kd`、不 patch `group.send_mit`，仅调用 `grasp_driver.set_hold_fade(f)`；`except BaseException` 与 `finally` 复位 `1.0`；`python` 模式保持逐位不变。

### `T5`：防 UAF 严格退场 `stop_rt_strict()`、上电校验与录波元数据（`~45 行`）
- **[rt_loop_core.cpp](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/cpp_core/src/rt_loop_core.cpp#L1036-L1044)**：`stop_and_join()` 改为返回 `bool`（`!running_.load()`）。
- **[grasp_driver.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/drivers/robot/grasp_driver.py#L298-L396)**：
  1. `__init__` `cpp` 模式拒绝 `arm_control_mode != "mit"`、`contact_mode != "off"`、`deep_check` 非空，并用 Pinocchio 校验 `n()` 与 `gravity/rnea` 误差 `< 1e-9`；
  2. 新增 `stop_rt_strict()`：依次停并 `join` C++ 环、`rt_host` 与 `rt_bridge`，任一未退出则恢复 `set_hold_fade(1.0)`、保持 `arm._running=True` 并抛 `RuntimeError` 拒绝 `disconnect()`；`_start_rt_loop()` 实例级包裹 `self._arm.disconnect`；[safe_exit.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/safe_exit.py#L950) 在 `rb.disconnect()` 前显式调用 `stop_rt_strict()`。
- **[motion_trace.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/motion_trace.py#L270-L283)**：`self._rt is not None` 时 `dump()` 写入 `rt_backend="cpp"` 与 `cb_ms_note`。

### `T6`：单测补齐与全链路离线验收（`~90 行`）
- **[test_rt_loop_core.py](file:///mnt/rebot/rebotRS/tests/test_rt_loop_core.py)**：覆盖 `set_hold_fade` 同缩 `kp/kd/tau` + `notify_estop` 复位、`has_value=0` 开关全关/开均断言 `tau ≈ g(_Q0)`（禁止 `g(0)`）、`probe_motor_abi("0.5.6")` 真实库校验。
- **[test_rt_integration.py](file:///mnt/rebot/rebotRS/tests/test_rt_integration.py)**：覆盖先 `start()` 后 `attach_estop/attach_teach_lock` 顺序下动态同步 + `notify_estop` 瞬时恢复 `hold_fade=1.0`，以及 `stop_rt_strict()` 存活拒断保护。

---

## 三、验收门禁

```bash
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/tools/check_env.py
/home/knox/miniforge3/envs/rebot/bin/python /mnt/rebot/rebotRS/scripts/verify_sources.py
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests.test_rt_loop_core tests.test_rt_integration \
  tests.test_rt_state_proxy tests.test_cpp_ik_planner_parity -v
```
- 必测离线脚本：`motion_trace_offline_check.py`、`estop_offline_check.py`、`safe_rest_offline_check.py`、`free_j1_offline_check.py` 全通过。
- 上述命令全部退出码 `0` 后，方可将 `--rt-backend cpp` 推入真机有支撑验证。
