# SWE 任务书：Phase 3B「基线固化 + 开启 `48mm` 自适应退刀灰度 + 补齐 `ready/S6` 离线门禁诊断落盘」

- **任务书编号**：`20261123-03`（Rev.1：已合入 Musewonder 四项交叉核对修订）
- **仓库根路径**：`/mnt/rebot/rebotRS`（主开发目录：`reference/reBot-DevArm-Grasp/`，离线单测：`tests/`）
- **强制解释器与 Git**：
  - Python：`/home/knox/miniforge3/envs/rebot/bin/python`（严禁用系统裸 `python3`）
  - Git：`/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS`
- **严禁触碰的安全与架构红线**：
  1. **严禁触碰现行运动与伺服主链逻辑**：本轮**严禁取消或绕过 `reobserve`**，**严禁放开 S6 `tool_x=0` 锁死策略**，**严禁修改** [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L288-L290) `side_descend_lin_vel_m_s: 0.050` / `side_descend_min_duration_s: 1.05`、[grasp_flow.py#L1233](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/grasp_flow.py#L1233) `max_line_dev_m=0.003` 与 [default.yaml#L471](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L471) `side_observe_azimuth_blend: 0`；
  2. **严禁修改** [rebotarm_rs.yaml](file:///mnt/rebot/rebotRS/config/rebotarm_rs.yaml) 电机 `MIT.kp / kd`，严禁恢复已证伪的 J1 积分摩擦 `tau_i` 或开环 `fs_assist_nm`；
  3. **严禁低于 `0.048 m` 退刀硬下限**；所有前脸缓冲区描述与门禁均使用**单一口径——指尖最前缘距物块进刀前表面的水平净空 `front_gap_m`**（正值表示指尖停在前表面外侧）；
  4. **严禁裸跑 `git add .` / `git add -A`**：T0 提交基线时必须使用下文显式目录命令与排除清单，保证运行区源码零遗漏且不误入大模型权重与 `Log/`。

---

## 一、实测背景、交叉验证共识与量化依据

`2026-11-23 14:04~14:10` 已完成 Phase 3（`20261123-02`）15 个会话真机验证：**15 个会话 `14 holding / 1 empty_grasp`**（唯一失败 [140609](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261123-140609_small_red_block/info.json) 为 `oblique` 族 `steepest|t40.0|long` 空抓；`family=side` 12 个会话均 `holding`）；波形 [20261123-141039_exit.npz](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/trace/20261123-141039_exit.npz) **全部 15 段 `descend` 中 14 段走通关节空间 PTP、1 段（[140844](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/Log/stop/20261123-140844_orange_rectangular_block/info.json) `oblique` 族 `steepest|t40.0`）走笛卡尔 `sdk_move` 回退**（`side` 族 12 段 `0` 回退）。经与 Musewonder 交叉复核达成一致工程路线：**先固化 Phase 1~3 基线并开启已备好的 `48mm` 自适应退刀灰度，同时补齐未来评估 `tool_x` 与直飞门禁所需的全部离线落盘数据，不过门禁绝不轻率重构主链**：

| 编号 | 实测现状与缺口 | 量化证据与代码定位 | 对应任务 |
|---|---|---|---|
| **G0** | Git 仍停在 `11-22` 提交，`utils/attitude_candidates.py`、`grasp_flow.py`、`test_oneshot_servo.py` 等大量核心新文件仍为未跟踪 `??` 状态 | 若仅暂存已修改文件会导致新基线克隆直接 `ImportError`；同时根目录有 `mobileclip2_b.ts`、镜像内有百 MB `Log/`，必须按显式目录与排除清单入库 | **T0** |
| **G1** | Phase 3 自适应退刀灰度开关仍为 `null`；且 `iter_param_candidates` 未优先取 3D 顶面矩形尺寸 | [default.yaml#L357](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L357) `pregrasp_front_clear_m: null` 待切 `0.010`（14 把真机回放 `long` 缩短组 `front_gap >= +10.0mm`、`short` 组锁 `62mm`）。同时 [attitude_candidates.py#L777-L778](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L777-L778) 直接读取 2D 检测 `ctx.grasp.jaw_width_m / object_length_m`，未像同文件 `_closing_extent_m`（[L937-L947](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L937-L947)）那样优先取 3D 实测 `ctx.block_frame["top_rect_m"]` | **T1** |
| **G2** | `servo_log.json` 未落盘每帧原始 3D `xyz_base` 与 `T_cam2base`，无法独立解耦点云偏置与构型静差 | [visual_servo.py#L1206-L1239](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1206-L1239) 存量日志仅存基座系差值 `raw_offset_m`（在 `plane2d` 下为基座系 `[dx, dy]` 混合差值，且耦合了 `observe` 与 `pregrasp` 两构型间的 FK/手眼静差），无法在同帧相机系独立解耦点云前棱/远端丢点偏置——待 T2 落盘 `xyz_base_m` 与 `T_cam2base` 后由 Report A 实证统计/证伪 | **T2** |
| **G3** | `reobserve` 成功后两处分支均会覆盖内存中的 `snap_color / snap_depth` 与 `bf_info`，导致 `Log/stop/` 丢失 `ready` 原始帧；且老 trace 单测易受单段新 trace 漂移影响 | [main.py#L1784-L1790](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1784-L1790) 与 [L1905-L1910](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1905-L1910) 两处均覆盖 `snap_color / snap_depth / T_cam2base`，[L1810](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1810) 还会覆盖 `bf_info`，致使无法离线检验“仅靠 `ready` 单帧 `top_surface` 时 `tool_y P95 < 10mm`”；另 [offline_check_side_ptp.py#L280-L286](file:///mnt/rebot/rebotRS/tests/offline_check_side_ptp.py#L280-L286) 仅查首条含 `>=1` 段 `descend` 的 `_normal.npz` 致结果随新录 trace 波动 | **T3 + T4** |

---

## 二、分项实施规范（`T0..T4`，零主链改动、纯灰度开关与诊断增强）

### T0（动工前置必做，`0 行源码改动`）：显式目录暂存固化 Phase 1~3 Git 干净基线
1. 动工修改任何文件前，从仓库根目录运行基线门禁（**必须用点分模块名**）：
   ```bash
   /home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
   /home/knox/miniforge3/envs/rebot/bin/python -m unittest \
     tests.offline_check_side_ptp tests.test_oneshot_servo \
     tests.test_phase3_ptp_and_pregrasp tests.test_gripper_safety
   ```
2. 确认全绿且 `verify_sources.py` 退出码 `0` 后，执行以下**显式目录暂存命令**（将全部修改文件与 `reference/.../utils/`、`scripts/`、`tests/` 下全部未跟踪 `??` 核心模块完整纳入，同时成套剔除未入库的 `test_paper_3d_scene.py` 防缺失依赖）：
   ```bash
   /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS add \
     AGENTS.md \
     scripts/verify_sources.py \
     tools/check_env.py \
     docs/taskbooks/ \
     docs/GRASP_MULTI_ATTITUDE_SWE.md \
     "docs/OPUS对话记录核对与代码状态台账-20261122.md" \
     reference/reBot-DevArm-Grasp/config/ \
     reference/reBot-DevArm-Grasp/drivers/ \
     reference/reBot-DevArm-Grasp/scripts/ \
     reference/reBot-DevArm-Grasp/utils/ \
     tests/
   /home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS reset HEAD -- tests/test_paper_3d_scene.py
   ```
3. 暂存后运行 `/home/knox/miniforge3/bin/git -c safe.directory=/mnt/rebot/rebotRS status` 自检：
   - 抓取管线运行区与单测区**未跟踪源码必须为 `0`**；
   - **明确排除清单（严禁入库，须保持 `??` 或被 `.gitignore` 忽略）**：
     - `reference/reBot-DevArm-Grasp/Log/`（运行日志与百 MB 级 `.npz` / 图像，严禁 `git add -f`）；
     - `mobileclip2_b.ts`（根目录大模型权重）；
     - `docs/11.20粘连修复.pdf`、`docs/11.21--side修复.pdf`、`docs/普通抓取vs侧抓全链路对比-20261122.md`、`docs/figures/`；
     - 论文 3D 查看器独立三件套：`tools/paper_3d_viewer/`、`scripts/prepare_paper_3d_scene.py`、`tests/test_paper_3d_scene.py`。
   - 核对无误后提交基线 commit（如 `feat(side): baseline commit through phase 3 (20261123-02)`）。

### T1（`~15 行`）：开启 `48mm` 保守自适应退刀灰度 + 对齐 3D `top_rect_m` 尺寸源
- **修改文件**：
  - [default.yaml](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L352-L359)
  - [attitude_candidates.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L738-L786)
- **精确实现规范**：
  1. 在 [default.yaml#L357](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/config/default.yaml#L357) 将 `pregrasp_front_clear_m: null` 改为 **`pregrasp_front_clear_m: 0.010`**（`pregrasp_offset_min_m: 0.048`、`pregrasp_high_block_min_m: 0.052`、`pregrasp_offset_m: 0.062` 保持不变；注释注明改回 `null` 即一键回退固定 `62mm`）。
  2. 在 [attitude_candidates.py#L739-L785](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L739-L785) `iter_param_candidates` 内，对齐同文件 `_closing_extent_m`（[L937-L947](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L937-L947)）的尺寸取值优先级：
     - 先读取 `frame = getattr(ctx, "block_frame", None)`；若 `frame is not None` 且 `rect = frame.get("top_rect_m")` 两分量均有限且 `rect[0] > 0.0 and rect[1] > 0.0`，取 `jw_dim = float(min(rect[0], rect[1]))`、`ol_dim = float(max(rect[0], rect[1]))`；
     - 否则回退 `getattr(ctx.grasp, "jaw_width_m", None)` 与 `getattr(ctx.grasp, "object_length_m", None)`；
     - 将 `(jw_dim, ol_dim)` 传入 `compute_adaptive_pregrasp_offset_m`（消除斜视 2D 框透视缩短及立放高块把高度混作水平长轴的风险；`front_clear_m=None` 关闭路径行为逐位不变）；
     - **显式边界**：[attitude_candidates.py#L758](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/attitude_candidates.py#L758) 的 `long` 轴准入门禁（`0.0 < obj_len <= ctx.max_open_m`）**保持读取 2D `ctx.grasp.object_length_m` 不动**（与 `_solve_steepest` 口径一致，不改变候选池增删）。

### T2（`~30 行`）：补齐 `servo_log.json` 每帧 `xyz_base_m`、`T_cam2base` 与 2D 截面诊断落盘（零运动影响）
- **修改文件**：
  - [visual_servo.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1188-L1239)（`ServoLogger.record_iter`）及 [L1463-L1570](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1463-L1570)、[L1917-L2480](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1917-L2480)（`_measure_plane2d` 与各 `_rec` 调用点）
- **精确实现规范**：
  1. 在 `ServoLogger.record_iter`（[L1188](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1188)）末尾新增三个可选关键字参数（默认均为 `None`，为 `None` 时不写入字典，100% 兼容既有单测）：
     - `xyz_base_m: Optional[Any] = None` → 非空时写入 `"xyz_base_m": [float(v) for v in np.asarray(xyz_base_m, dtype=np.float64).reshape(-1)]`；
     - `T_cam2base: Optional[Any] = None` → 非空时写入 `"T_cam2base": np.asarray(T_cam2base, dtype=np.float64).tolist()`；
     - `plane2d_diag: Optional[dict[str, Any]] = None` → 非空时写入 `"plane2d_diag": dict(plane2d_diag)`。
  2. `_measure_plane2d`（[L1463](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1463)）保持原有 5 元组返回值 `(dy_raw, dz_reg, dz_eff, dz_floor, floor_z)` 不变，新增可选参数 `diag_out: Optional[dict[str, Any]] = None`，在函数内将 `{"u_obj_px": ..., "u_ref_px": ..., "z_cam_m": ..., "dy_raw_m": ..., "dz_reg_m": ..., "dz_floor_m": ...}` 写入 `diag_out`；在 `plane2d` 主体（[L1946](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/utils/visual_servo.py#L1946)）补充 `"dx_tool_x_m": float(dx_t)`。
  3. 在 `run_visual_servo` 各迭代成功测得 `m`（含 `iter_0`、`iter_1` 确认帧、`iter_2` 终帧）调用 `_rec(...)` 时传入 `xyz_base_m=m.xyz_base`、`T_cam2base=m.T_cam2base` 及（`plane2d` 下）`plane2d_diag=...`。**严禁改变任何控制量、阈值或运动分支**。

### T3（`~45 行`）：在二次规划/双分支覆盖前严格快照并落盘 `ready` 原始帧与观测元数据
- **修改文件**：
  - [main.py](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1580-L1606)、[L1648-L1815](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1648-L1815)、[L1888-L1925](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1888-L1925)、[L2060-L2081](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2060-L2081)
- **精确实现规范（三条硬约束，杜绝覆盖与空指针）**：
  1. **覆盖前快照与安全读取关节角**：
     - 在进入 `if side_preplan:`（[L1648](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1648)）及普通 `reobserve` 分支（[L1888](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1888)）之前，立即初始化局部变量保存 `ready` 原帧：
       `ready_snap_color = snap_color`、`ready_snap_depth = snap_depth`、`ready_T_cam2base = np.asarray(T_cam2base, dtype=np.float64).copy()`、`ready_best = best`、`ready_top_xyz_m = None`、`ready_table_z_m = None`、`ready_variant_key = None`、`ready_overwritten = False`；
     - 读取 `ready` 实测关节角必须点名复用已导入的 `_read_arm_joint_positions(controller)`（见 [main.py#L126](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L126)、[L2166](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2166)），且当 `args.dry_run`、`controller is None`、`not getattr(controller, "_running", False)` 或调用返回空/抛异常时一律安全置 `ready_q_deg = None`；
     - 在 `side_preplan` [L1686](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1686) 首次 `_run_attitude_select` 返回后**立即**（**严格在 `_reobserve` 及 [L1810](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1810) 二次 `_run_attitude_select` 覆盖 `bf_info` 之前**）快照：
       `ready_top_xyz_m = (None if not bf_info or bf_info.get("object_top_xyz_m") is None else [float(v) for v in bf_info["object_top_xyz_m"]])`、`ready_table_z_m = (None if not bf_info or bf_info.get("z_floor_table_m") is None else float(bf_info["z_floor_table_m"]))`、`ready_variant_key = (bf_info.get("attitude_select") or {}).get("variant_key") if bf_info else None`。
  2. **两处独立 `reobserve` 覆盖点同步标记**：无论是 `side_preplan` 分支（[L1784-L1790](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1784-L1790)）还是普通分支（[L1905-L1910](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1905-L1910)），只要进入 `if reobserve_record["used"]:` 覆盖了 `snap_color / snap_depth / T_cam2base`，均统一置 `ready_overwritten = True`。
  3. **两处落盘入口同步写出**：抽取轻量辅助函数 `_attach_ready_observation(out_dir, record_dict, *, write_imgs: bool)`，分别挂载到 `--side` 的 `_side_begin_record`（[L1592-L1605](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L1592-L1605)）及 `--stop` 落盘块（[L2060-L2081](file:///mnt/rebot/rebotRS/reference/reBot-DevArm-Grasp/scripts/main.py#L2060-L2081)）：当 `ready_overwritten` 为 `True` 时，向 `record_dict["ready_observation"]` 写入 `{T_cam2base, q_deg, class_name, conf, center_px, angle_deg, jaw_width_m, object_length_m, position_cam_m, object_top_xyz_m, z_floor_table_m, preplan_variant_key}`，并在 `write_imgs` 为 `True`（`--side` 下 `bool(args.log)`、`--stop` 下 `not args.dry_run`）时写入 `ready_color.png`、`ready_depth_mm.png`（及 `ready_mask` 非空时的 `ready_mask.png`）并登记进 `artifacts`。未执行 `reobserve` 时 `snapshot.png / depth_mm.png` 本身即为 `ready` 帧，不重复写入。

### T4（`~100 行`）：固化可复现离线门禁评估脚本 + 修复老 trace 选择漂移 + 回归单测
- **新增/修改文件**：
  - 新增离线评估脚本：`reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py`
  - 修改老 trace 单测：[offline_check_side_ptp.py](file:///mnt/rebot/rebotRS/tests/offline_check_side_ptp.py#L280-L286)
  - 扩展单测：[test_phase3_ptp_and_pregrasp.py](file:///mnt/rebot/rebotRS/tests/test_phase3_ptp_and_pregrasp.py) 与 [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py)
- **精确实现规范**：
  1. **修复 `DescendProfileTraceTests` trace 选择漂移**（[offline_check_side_ptp.py#L280-L286](file:///mnt/rebot/rebotRS/tests/offline_check_side_ptp.py#L280-L286)）：扫描 `sorted((GRASP_ROOT / "Log" / "trace").glob("2026112*.npz"))` 并改用 **`if len(legs) < 3: continue`**（只选含 `>= 3` 条 `descend -> sdk_move` 段的完整会话 trace，避免新录 1 段 trace 引起门禁基准随机漂移；无满足条件 trace 时走原 `self.skipTest(...)`）。
  2. **新增 `phase4_direct_gate_audit.py`**（纯离线只读脚本，支持 `--log-root`，默认 `Log/stop`）输出两部分标准化报告：
     - **Report A — S6 `tool_x` 偏置与双帧一致性审计**：优先读取新落盘的 `xyz_base_m + T_cam2base + iter_0_depth.png`（存量旧日志注明为基座系混杂参考、仅作兼容提示），统计同帧点云前上棱 vs `minAreaRect` 中心沿 `tool_x` 差值、相对 S3 基准误差，以及含 `iter_0 + iter_1` 双帧中两次独立 `dx_tool_x` **同号且 `|dx_0 - dx_1| < 0.003 m`** 的命中率（支撑后续 `±8 mm` 双帧一致门禁评估）。
     - **Report B — `reobserve.mode: direct` 准入数据门审计**：遍历含 `"ready_observation"`（及 `ready_depth_mm.png + ready_mask.png`）的会话，以 `reobserve` 后实测结果作基准，统计 `ready` 单帧 `top_surface` 相对基准在 `final_grasp6d` 坐标系下的：
       - **横向初偏 `|dy_tool_y|` 的 `P50 / P90 / P95 / max`**，显式判定硬门禁 **`P95 < 10.0 mm`**（全开 `90mm` 夹 `66mm` 块单边余量 `12.0 mm`）；
       - **进刀初偏 `|dx_tool_x|` 的 `P50 / P90 / P95 / max`**，按统一口径 **`front_gap_m`**（指尖最前缘距物块进刀前表面水平净空）核算 `c_front = 25.0 mm` 缓冲下的最差真实净空；
       - **姿态长短轴（`open_axis`）一致率**；
       - 输出明确判定：`DIRECT_GATE: PASS`（仅当 `n >= 10` 且 `|dy_tool_y| P95 < 10.0 mm`）或 `DIRECT_GATE: HOLD — keep reobserve`。
  3. **单元测试必测点**：
     - [test_phase3_ptp_and_pregrasp.py](file:///mnt/rebot/rebotRS/tests/test_phase3_ptp_and_pregrasp.py)：① 断言 `default.yaml` `param_sweep` 中 `pregrasp_front_clear_m == 0.010`、`pregrasp_offset_min_m == 0.048`、`pregrasp_high_block_min_m == 0.052`；② 验证 `iter_param_candidates` 在 `ctx.block_frame["top_rect_m"]` 可用时优先取 `top_rect_m` 算退刀、`block_frame=None` 时回退 `ctx.grasp` 且保持 `L758` `long` 轴准入门禁不变；③ 用合成会话测试 `phase4_direct_gate_audit.py` 判定函数（`P95=7.5mm, n>=10 -> PASS`；`P95=14.2mm -> HOLD`）。
     - [test_oneshot_servo.py](file:///mnt/rebot/rebotRS/tests/test_oneshot_servo.py)：断言 `plane2d` 下 `servo_log.json` 每帧 `iterations[i]` 含准确 `xyz_base_m`、`T_cam2base` 及 `plane2d_diag`，且老调用点保持兼容。

---

## 三、验收门禁（SWE 交付前从仓库根目录必跑全绿）

```bash
/home/knox/miniforge3/envs/rebot/bin/python tools/check_env.py
/home/knox/miniforge3/envs/rebot/bin/python scripts/verify_sources.py
/home/knox/miniforge3/envs/rebot/bin/python -m unittest \
  tests.offline_check_side_ptp \
  tests.test_oneshot_servo \
  tests.test_phase3_ptp_and_pregrasp \
  tests.test_attitude_select \
  tests.test_poses_for_rotation \
  tests.test_grasp_main_stop \
  tests.test_gripper_safety \
  tests.test_base_frame_grasp
/home/knox/miniforge3/envs/rebot/bin/python reference/reBot-DevArm-Grasp/scripts/phase4_direct_gate_audit.py
```

**交付要求**：
1. 交付说明首行给出 **T0 基线 `git commit` 的 commit hash**，并确认 `git status` 未误入 `mobileclip2_b.ts`、`Log/` 或 `paper_3d_viewer`；
2. 上述全部点分模块 `unittest` **0 failure, 0 error**（其中 `offline_check_side_ptp` 实际选中 `>= 3` 条 `descend` 段的 trace 而非单段运气通过），且 [verify_sources.py](file:///mnt/rebot/rebotRS/scripts/verify_sources.py) 退出码 `0`；
3. 贴出 `phase4_direct_gate_audit.py` 在现有存量 `Log/stop/` 上的运行输出摘要；
4. 按 [AGENTS.md](file:///mnt/rebot/rebotRS/AGENTS.md) §1 完整列出复用的文件、函数/常量、行号及本次改动点。
