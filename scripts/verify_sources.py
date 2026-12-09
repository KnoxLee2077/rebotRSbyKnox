"""Verify source bytes against the recorded snapshot manifest; see manifest_basis per repo."""

import hashlib
import json
import os
from pathlib import Path
import sys

# Registered local adaptations: files inside an upstream snapshot that are
# deliberately patched for THIS rig. They are reported as "local-mod" instead
# of failing the byte check — everything else in that repo (and every other
# snapshot) still has to match the locked sha byte-for-byte. Add an entry ONLY
# with a comment tying the diff to real hardware behaviour.
ALLOWED_LOCAL_MODS = {
    "reBot-DevArm-Grasp": {
        # Gemini 305 cannot hardware-align at 1280x720 -> default OBAlignMode.SW_MODE;
        # + 2026-11-26: opt-in align_mode ('sw'|'hw'|'auto'), frame_sync,
        #   FULL_FRAME_REQUIRE aggregate mode, get_latest_frame() non-blocking
        #   backlog drain, and per-frame last_frame_meta without changing
        #   the default get_frame() return contract.
        # + 20261129-02: 默认关闭的 set_depth_filters(enabled, names) 接入
        #   奥比 SDK 原生 C++ 三联深度滤波（SpatialAdvancedFilter+TemporalFilter+
        #   HoleFillingFilter，迁移自 backup/pre-purge-20261107:rs_cam_view.py），
        #   支持 open() 前预设与运行期热切，单帧异常静默降级原始深度。
        # + 2026-11-29: Report the SDK device name, not the legacy Gemini 2 class name.
        # + 20261130-02 T3: 可选 SDK 出厂 8 参 rational 畸变
        #   （sdk_distortion 构造参数 / set_sdk_distortion，默认关闭保持
        #   现役 D=0 外参兼容；MagicMock/非实数/全零/越界值安全回退
        #   file/zero 路径，仅 --sdk-distortion Stage A 重标显式启用）。
        # + 2026-12-02: 更新 sdk_distortion 注释以匹配 2026-12-01 重标基线（零行为变化）。
        "drivers/camera/orbbec_gemini2.py",
        # 2026-11-24 cpp_core task book (20261124-01): pybind11==3.1.0 pin
        # for _rebot_cpp_core (released >7 days; torch's bundled copy is
        # deliberately unused). CMake asserts this exact version.
        "environment.yml",
        # repo_root, ready_pose with -90 deg J1, prompt classes, table height
        # + grasp_pipeline.grasp.approach_mode/measure_mode switches (far-range accuracy)
        # + phase-2: steepest/plane_correction/max_reach/reobserve
        #   (G3 pregrasp_adjust removed 2026-11-20 — superseded by visual_servo)
        # + tremor diagnosis (2026-11): robot.motion_trace {enabled, capacity_s},
        #   ik_candidates.motion_view live|throttled|static + motion_view_period_s
        # + tremor fix (2026-11): ik_candidates.motion.joint_staging
        #   none|j1_first (default none = byte-identical trajectories)
        # + J1 friction feedforward (2026-11): robot.friction_ff
        #   {enabled, j1.fc_pos_nm/fc_neg_nm/fs_max_nm/v_s_rad_s/scale}.
        #   enabled false is the default; null gains are not a silent 0.
        # + approach_method cartesian|joint_if_straight (default cartesian =
        #   same CLIK trajectories). joint_if_straight keeps a joint min-jerk
        #   approach only inside the existing line_tol_m / line_tol_deg.
        # + demo_enabled (code default true; this yaml false skips the
        #   automatic demo, D still runs it) and per-template sweep
        #   (top_down jaw_sign; side heading_offset_deg + jaw_sign).
        # + visual_servo.z_track_tol_m: 0.005 (empirical sag tolerance from z_track_stats.py);
        #   min_base_z_m: 0.015; fingertip_beyond_tcp_m documentation.
        # + 2026-11-18 gripper contact: robot.gripper.{rs,dm}.contact
        #   {mode: "off"} only — the 10 estimator params stay at the
        #   identical hardcoded defaults in GraspDriver.__init__ until the
        #   Layer-0 calibration replay fills them
        #   (scripts/checks/gripper_contact_offline_check.py)
        # + 2026-11-14 reach safety: max_reach_m: 0.45; robot.motion_limits.max_joint_vel_rad_s: null
        # + 2026-11-14 J1 workspace: robot.workspace.table_span_j1_deg: null & ready_center_tol_deg: 30
        # + 2026-11-14 physical rest joints: superseded — rest_joints_deg removed;
        #   robot.lift_path (measured rs_lift_path.json) + rest_settle + deep_check
        # + 2026-11-14 far reach: max_reach_m 0.45 -> 0.60 (R2: 0.65 solves
        #   only AT the 40 deg cap = zero margin incl. with the reobserve-seed
        #   sweep; 0.60 needs 25-30 deg) + fallback_max_reach_m: 0.45 keeps
        #   the rolled camera_ray fallback inside the verified near range
        # + 2026-11-14 safe-exit round 2: rest_settle.mode continuous +
        #   fold_corner_deg/fold_acc_rad_s2/fold_smooth_w (continuous fold
        #   descent knobs; mode=legs keeps the old per-segment replay)
        # + 2026-11-18 J1-lead: grasp_pipeline.grasp.j1_lead
        #   {enabled:false, min_delta_deg:3.0, j1_vel_rad_s:0.5} — pre-position
        #   J1 alone before the slow pregrasp/return-ready Cartesian legs.
        #   enabled:false is bitwise-identical to before; enabled:true with a
        #   null param is a startup ValueError (null is not 0).
        # + 2026-11-19 J1-lead on: enabled:true (min_delta_deg/j1_vel_rad_s
        #   unchanged) — reobserve/pregrasp/return_ready decouple J1 before
        #   the slow legs; disabled behaviour byte-identical when off.
        # + 2026-11-18 --side (GRASP_SIDE_FLAG_SWE 完整安全版):
        #   attitude_select.side_{extra_clearance_m,confirm,fallback} yaml
        #   fields; --side/--side-bias CLI (in-memory scored+prefer_side,
        #   bias only amplifies tilt_pref, [0,5]); §2 startup gates exit-2
        #   before hardware (missing preset, null fht, fingertip_beyond_tcp
        #   <=0, --IK/--no-estop, smoothing off, monitor off); side_env
        #   (utils.side_gates) per-sample <=2deg clearance/collision/
        #   opening/grip-height/branch/lift gates on non-top candidates;
        #   §6 side_confirm_prompt before any lateral motion; §7
        #   side_fallback top(WARN)/reject; §9 per-G info.json +
        #   COLLISION UNCHECKED banner.
        # + 2026-11-19 --side calibration: ik_candidates.finger_half_thickness_m
        #   0.010(UNMEASURED) -> 0.008 (measured, matches attitude_select);
        #   attitude_select.side_extra_clearance_m 0.005 -> 0.002 (finger
        #   threshold 5+2=7mm — 0.005 killed 8.6-9.3mm feasible candidates,
        #   Log/stop/20261119-131625).
        # + 2026-11-19 descend speed + narrow-opening: grasp.descend_lin_vel_m_s
        #   {null = legacy fixed 1.5 s nominal | >0 plans the pregrasp->grasp
        #   leg at that TCP speed via plan_safe_duration}; attitude_select
        #   weights + all presets gain opening_pen (closing-axis block extent
        #   / steepest_max_open_m; prefer_side 0.3 -> prefer the narrow edge);
        #   ik_candidates side_long tcp_height_m 0.0173 -> 0.0240 (17.3 mm
        #   left ~6.2 mm finger clearance < the 7.0 mm --side gate; 24 mm is
        #   mid-band for the 30-36 mm blocks).
        # + 2026-11-20 to_pregrasp speed: grasp.to_pregrasp_lin_vel_m_s
        #   {null = legacy fixed 2.0 s nominal | >0 plans the current->pregrasp
        #   leg at that TCP speed via plan_safe_duration}; visual_servo
        #   move_duration_s 0.5 -> 0.35 (cut J1 low-speed dwell in servo micro-
        #   adjustments).
        # + 2026-11-20 per-joint velocity + CUDA + still_deg:
        #   robot.motion_limits.max_joint_vel_rad_s null -> [0.9,0.9,0.9,
        #   1.5,1.5,1.5] (J1-J3 rs-06 keep exec_joint_vel 0.9 rad/s, J4-J6
        #   rs-00 wrist aligned to motion_smoothing.vel_ff_max 1.5 rad/s —
        #   the ~83 deg wrist turn on lateral observe->pregrasp used to drag
        #   the leg past 3 s); yolo.device cpu -> "cuda:0" (RTX 4060);
        #   rest_settle.still_deg null -> [0.5]*6 (folded rest measured
        #   0.0 deg jitter over the 0.5 s window — the null "never still"
        #   default raised false alarms). confirm_before_poweroff:true
        #   untouched.
        # + 2026-11-21 smooth descend (45 mm side-push overshoot fix,
        #   Log/trace/20261120-194440_exit.npz): j1_lead.j1_vel_rad_s
        #   0.85 -> 0.65 (~37 deg/s, still >9x the 4 deg/s stick-slip
        #   threshold; -42% base-swing kinetic energy); grasp gains
        #   descend_min_duration_s:1.20 (floor on the speed-planned
        #   descend nominal, 45 mm 0.82 s -> 1.20 s), descend_ease_out_alpha:
        #   1.2 (front-loaded time-warp — peak moved into the open stroke,
        #   gentle final approach, spatial path unchanged),
        #   pregrasp_settle_s:0.15 / descend_settle_s:0.15 (e-stop-aware
        #   dwell windows; servo covers its own settle_time_s so the
        #   pregrasp one only fires when the servo hook is absent).
        # + 2026-11-21 --side task book: T1-A/B descend_ease_out_alpha
        #   1.2 -> 0.0 + descend_min_duration_s 1.20 -> 0.95 (symmetric
        #   quintic keeps the whole push stroke above the <5 deg/s
        #   Stribeck band; settle 0.15/0.15 unchanged). T2-B
        #   side_short.tcp_height_m 0.0288 -> 0.0240 (side_long parity;
        #   28.8mm + J2 gravity lag grazed the 30mm block top). T2-C
        #   attitude_select.param_sweep null ->
        #   {tilt_deg:[60,80,5], heading_offset_deg:[-30,30,15],
        #   open_axes:[short,long], try_inward:false} — fills the
        #   41-69 deg side-candidate gap; param candidates carry no
        #   prior_q so _branch_gate does not apply. T2-D weights +
        #   all presets gain radial_align (tool_x XY vs base->object
        #   radial dot, prefer_side -0.25 by the tilt_pref:-1.0
        #   negative-weight convention). T2-E fallback_max_reach_m
        #   0.45 -> 0.42 (side retreat under r<0.40 conflicts with
        #   shoulder/elbow; 2cm margin). T3-A max_reach_m 0.60 ->
        #   0.65 + T3-B steepest_max_tilt_deg 40 -> 55 (0.65m needs
        #   tilt>=50; >55 covered by the param sweep).
        # + 2026-11-22 S6 oneshot servo (一帧静拍·直修终点):
        #   visual_servo.mode iterative|oneshot (default.yaml oneshot —
        #   0 micro-moves, measured 2.4 s -> 1 frame), oneshot_limit_m
        #   0.018 / oneshot_settle_s 0.15 / oneshot_non_top true (oblique/
        #   side get the pure-3D still-frame measure at pregrasp).
        # + 2026-11-21 --side ready-preplan (P1-P3 fix):
        #   reobserve.side_preplan_enabled:true (plan+confirm at ready
        #   before any motion; false restores the old fly-first order)
        #   + reobserve.side_observe_azimuth_blend:0.5 (tilted observe
        #   azimuth rotates half way toward the preplanned approach
        #   azimuth, clamped ±35 deg; 0.0 keeps pure radial).
        # + 2026-11-22 async live inference: grasp_pipeline.infer_every_live
        #   3 -> 1 — YOLO moved off the UI thread into _LiveInferWorker
        #   (capacity-1 latest-frame slot), so the main loop submits every
        #   frame instead of amortising a ~19 ms FP32 stall every 3rd frame.
        # + 2026-11-22-05 --side S6 显式居中对正 task book (T1/T2/T3):
        #   estop.require_evdev_on_side:true — --side 上电前校验 evdev
        #   键盘节点可读（侧向途中唯一可靠硬件 Ctrl+Space）；
        #   attitude_select.param_sweep heading_offset_deg [-15,15,15] ->
        #   [0,0,15] 锁死 0° + fallback_heading_offset_deg [-15,15,15]
        #   （非 top short 在 h=0 全无解时才追加 ±15° 兜底，见
        #   utils/attitude_candidates heading_fallback_used）；
        #   visual_servo.oneshot_align_move:true（非 top pregrasp 显式
        #   关节 PTP 对正+确认帧，--stop 强制关）+ cumulative_limit_m
        #   0.025 -> 0.030（两步对正累计上限；oneshot_limit_m 0.018
        #   单步硬上限不变）；finger_gap_px 注释明确为 0.090m 全开实测
        #   像素中线基准（u_mid=673.5px，S6 像素直测锚点）。
        # + 2026-11-22-06 Phase 1 (--side 微调抗抖，实测 20261122-220414..
        #   220639): robot.friction_ff.j1.overshoot_latch_deg:0.05（J1 减速
        #   半程 prog>=0.5 且 qm 超前 qc>阈值时本 stream.gen 内前馈单向
        #   锁存关断，null=关）；visual_servo.oneshot_drain_frames:2
        #   （确认帧排空驱动缓存旧帧）/ oneshot_settle_max_s:0.60 /
        #   oneshot_still_deg:0.12（滑窗位置极差停稳门禁）/
        #   oneshot_confirm_threshold_m:0.005（确认帧独立死区，仅未折半）/
        #   oneshot_max_jerk_rad_s3:[5.6,12.1,7.4,7.5,12.2,9.2]（220639_exit
        #   .npz 14 段无振 PTP 的 60*|dq|/T^3 P75，只作用于 servo-align
        #   微调步）。
        # + 2026-11-23-01 Phase 2: motion_limits.max_joint_jerk_rad_s3
        #   （同 P75 常数晋升全局，作用于全部 PTP/J1-lead/两段式回位，
        #   null=旧行为逐位一致）；robot.inertia_ff（500Hz RNEA 惯性制动
        #   前馈，只吃 SetpointStream 解析 qdd_cmd）；estop
        #   freeze_decel_rad_s2 20.0->6.0 / freeze_max_ramp_s 0.08->0.15
        #   （四次柔刹，复用 motion_smoothing.stop_decel_s）。
        # + 2026-11-23-02 Phase 3: visual_servo.oneshot_depth_fallback:true
        #   （RGB target_lost 时纯 3D 深度桌面凸起兜底——124502 实测顶面
        #   贴码致 detect 空但深度 ROI 95.4% 有效）；attitude_select.
        #   param_sweep 增 pregrasp_front_clear_m:null（灰度开关，null=
        #   固定 0.062 逐位一致）/ pregrasp_offset_min_m:0.048 /
        #   pregrasp_high_block_min_m:0.052（保守自适应退刀夹取界）。
        # + 2026-11-23-06 全局相机 T2: global_camera {enabled:false,
        #   calib_name, device, width/height/fps, default_hfov_deg:86.0,
        #   target_plane_offset_m:0.015, bridge_frames:8,
        #   bridge_min_valid:5} — enabled:false 默认关闭、零行为变化；
        #   --global-cam 或 enabled:true 时驱动
        #   utils/global_cam_bridge.py 的 B 键放纸借桥标定 + G 键盲区
        #   J1 寻物接力（全局像素永不直下爪）。
        # + 2026-11-23-05 Phase 4 (j1_aim_direct): reobserve 增
        #   side_mode:"reobserve"（默认不变，Report C 达标前严禁转正）/
        #   j1_aim_min_delta_deg:8.0 / j1_aim_settle_s:0.12 /
        #   direct_front_clear_m:0.020 / direct_land_max_m:0.076 —
        #   仅 --side-mode j1_aim_direct 或显式改值灰度触发；side_preplan
        #   四步状态机与 _reobserve 保持逐字。
        # + 20261124-01 T4: robot.motion_smoothing.planner_backend
        #   ("python" 默认；"cpp" 需 _rebot_cpp_core 已构建，
        #   缺失即上电前报错——禁静默回退)。
        # + 20261124-01 T7: robot.motion_smoothing.rt_backend
        #   （同规则：cpp 走 RtLoopCore，不可用即上电前报错）。
        # + 20261124-04 T2/T5 (Muse #2/#3/#4): friction_ff.j1 新增
        #   latch_min_prog:0.50/latch_fade_s:0.0（与旧 prog>=0.5 单拍硬
        #   关断逐位等价）+ j2..j6 结构占位全部 enabled:false/0.0；
        #   reobserve 新增 direct_s6_advance/direct_outbound_phase_sync/
        #   direct_return_blended_arc:false + direct_descend_line_dev_m:null。
        # + 20261125-03 T4: 新增 robot.payload（默认 enabled:false，
        #   120g @ [0.080,-0.003,0.045]m, scale 0.5）运行时腕部负载注入开关。
        #   + 20261125-03 真机验收：payload 默认改为 enabled:true / scale:1.0。
        # + 2026-11-26 S6/S7/闭爪提速：visual_servo split_only/0.08s/drain=1/3x jerk/0.25s；
        #   descend 0.11/0.55/0.08 + side_descend_*_scale(1.25/3.5)；gripper.rs.kd_close: 0.22。
        # + 2026-11-27: robot.rest_settle.confirm_before_poweroff false（正常回 rest 通过到位校验后自动渐松断电）。
        # + 20261127-03 T2: global_camera 新增 infer_imgsz(1280)/conf_threshold(0.25)/
        #   preview_dual_view(true)/preview_infer_hz(4.0)，仅在 --global-cam 或
        #   global_camera.enabled=true 时驱动双屏全局高分辨/低阈值实时推理与预览。
        # + 20261127-05 T5: 新增 pick_and_place（默认 enabled:false，Static/Dynamic
        #   双档托盘坐标、限速/抬升/安全门槛及 AutoClear 连续清桌配置；禁用时零影响）。
        # + 20261127-05 闭环复训: pick_and_place.closed_loop 腕部 RGB-D 观察/
        #   5mm 高度图/表面高度先验容差/张爪侧向净空/65° 倾角跟随/0.012m
        #   下放弦偏与 anti-creep 速度下限；仍默认 enabled:false。
        # + 20261127-06 闭环放稳升级: pick_and_place.closed_loop 新增抗噪 0.75
        #   分位/局部倾斜平面拟合/12mm 稳健极差/多 yaw 扫描(0°/90°+30°..150°)
        #   与 C++ IkPlannerCore 裁判权重阈值（pick_and_place.enabled 仍 false）。
        # + 20261128-01: attitude_select 新增 top_fast_exec:false（默认关，
        #   仅 presets.auto 融合态内存开启，使 top 胜者复用关节 PTP 去程与
        #   C++ 融合弧回位）与 presets.auto 九权重块（tilt_pref 0.6 偏竖抓 +
        #   opening_pen 0.90 + radial_align -0.25）；mode/presets 既有项不动。
        # + 20261128-02: 新增根级 vlm_advisor 配置块（默认 enabled:false，
        #   仅 --vlm 开启；fast/deep 双模型、num_ctx=2048、超时/置信度/
        #   idle 稳定/缓存 TTL 参数；不动 yolo.custom_classes 与既有抓取
        #   /放置生产默认）。
        # + 20261128-03: reobserve 新增 direct_return_sing_guard_enabled:false
        #   及 J2/J3 起拔增量/奇异缩短下界三项（默认关=逐位旧行为；仅在普通
        #   回 ready 且未显式传入 place_flow 越壁 min_lift_m 时注入 C++）。
        # + 20261128-04: j1_lead 新增 joint_fold_when_small_j1:false（默认关
        #   保持旧 <min_delta_deg 行为；仅用于灰度堵死小 ΔJ1 回退慢笛卡尔）。
        # + 20261128-05 Rev.1: 新增根级 scene_3d 配置块（默认 enabled:false，
        #   仅显式传入 --scene-3d 时启动只读 3D 建模与 127.0.0.1:8766 WebGL2 查看器；
        #   不动既有抓取/控制默认参数）。
        # + 20261129-02: scene_3d 段追加 sdk_depth_filters/mesh_*/edge_filter_mode/
        #   neighbor_*/hide_unconfirmed_tracks/log_* 字段（默认滤波与网格开、
        #   录包关、watershed_split 改 false 防过切；全部 fail-closed 校验）。
        # + 20261208-03a: 清退 rust_core 与 estop.rust_guard；scene_3d.rust_backend /
        #   pick_and_place.closed_loop.rust_backend 改名为 cpp_backend（并新增
        #   pick_and_place.container.cpp_backend: false），移除 .gitignore 原 Rust 忽略行。
        ".gitignore",
        # + 2026-11-29: Label the legacy Orbbec config key without changing its value.
        # + 2026-11-30: calibration.hand_eye_joint_offset_deg [0,0,0,0,0,0]
        #   视觉软零偏开关（默认全0不生效；非法值上电前 fail-closed），
        #   仅供 two_view_overlap 视觉坐标链 FK(q6+offset)@T_hand_eye 使用。
        # + 20261130-04 T1: robot.gripper.rs angle_open 4.8->5.0（对齐官方
        #   软限 4.90 rad 全开，Stage A 点动 >=5.00 rad 无遇阻为硬门禁）并新增
        #   max_rate_rad_s:7.5/kp_move:8.0/kd_move:0.35/arrive_tol_rad:0.05/
        #   open_vel_ff:true（GraspDriver 全部可选，省略/null 回退旧常量）；
        #   T3: reobserve.direct_return_sing_guard_enabled 与
        #   j1_lead.joint_fold_when_small_j1 false->true（灰度转正；
        #   parse_* 代码默认仍 false）。
        # + 20261130-02 T4: 追认上述两开关生产默认 true（与 20261130-04
        #   T3 同一改动；03/04 并行落笔，台账以 04 为准）。
        # + 20261130-03 T5: 新增 attitude_select.cpp_batch_eval (false) 与
        #   pick_and_place.closed_loop.corridor_native_backend (false) 两个
        #   默认关闭的原生批量/走廊加速开关，显式启用且能力缺失时上电前 fail-closed。
        # + 20261201-04: 末尾新增 dataset_log 段（默认 enabled:false；仅
        #   --dataset-log 启用异步抓取数据集录制，不改任何既有生产运动/视觉/夹爪参数）。
        # + 20261201-05 Phase 2: 新增 pick_and_place.zones.pen_holder (kind="cylinder_container")
        #   与默认关闭的 pick_and_place.container.enabled: false（仅 --place-container 开启；
        #   hover_above_rim_m: 0.080 / min_radial_clearance_m: 0.001）。
        # + 2026-12-02: 清理 4 项已废弃 --IK 遗留键（demo_hold_s / demo_enabled / demo_top_n / motion_view_period_s）。
        # + 20261202-02: dataset_log 段追加默认关闭的 stream_fps: 0.0 / stream_save_depth: false / stream_jpeg_quality: 85。
        # + 20261202-03 Rev.1: 文末追加默认关闭 hand_servo 段（纯视觉追手伺服/数字孪生；不改任何既有生产段）。
        # + 20261203-01 Rev.1: 文末新增默认 enabled:false teleop 段（主从映射/护栏/阻抗夹爪参数）；既有 yolo/抓取/放置生产键逐位不变。
        # + 20261204-01 Rev.1: 文末追加默认 enabled:false smolvla_hybrid 段（回环微服/30 Hz H=8/护栏/温滑脱阈值）；
        #   仅 tools/smolvla_live.py 显式入口内存启用，既有生产键逐位不变。
        # + 20261208-01 T5/T6/T7: teleop 追加 soft_deadzone_enabled 与 pinch_trigger_deg_s/pinch_release_ramp_s
        #   （原始扳机角速度触发 + 护盾线性退场）；max_tilt_deg 保持 135.0，不改既有生产键。
        # + 2026-12-07: Fin-Ray 柔性夹爪硬件实装对齐（CAD + 12-07 实机日志）：close_torque 1.5->1.0、
        #   teleop.gripper_move_tau_limit_nm 1.50->1.00 / hold 0.80->0.70、
        #   finger_half_span_m 0.043->0.045、fingertip_beyond_tcp_m 0.005->0.029、finger_len_m 0.042->0.088、
        #   param_sweep (pregrasp 0.080 / forward_push 0.0 / min 0.062 / high 0.066)、direct_land_max_m 0.092、
        #   finger_gap_px [[491,425],[847,425]]、place self_occlusion_* 及 container 柔性指剔除包络。
        # + 20261209-01 T2: teleop.clutch_max_offset_deg [95,65,65,95,95,95] 追加
        #   （V 键关节空间离合分轴偏置上限）；既有生产键逐位不变。
        # + 20261208-03b T2: smolvla_hybrid 追加 enable_3d_shield:false 三态体素走廊
        #   护栏键（unknown_policy/voxel_size/max_occ/max_unknown/halo/exempt pad+box），
        #   全部默认关闭，既有生产键逐位不变。
        # + 20261208-03c T2: attitude_select 追加 grasp_3d_* 六键（enabled/roi voxel/
        #   grid_dim/friction_cos/max_candidates/coal_filter），全部默认关闭；
        #   grasp_3d_enabled=true 绑定 mode=="scored"，legacy 下解析即 ValueError。
        # + 20261209-03 T2: robot.motion_smoothing 追加 native_owned_branch:false
        #   （RtLoopCore 零 GIL 急停/示教原生分支；须 rt_backend=cpp + 显式
        #   --native-owned-branch，--legacy 强制 off；既有生产键逐位不变）。
        "config/default.yaml",
        # sibling reBotArm_control_py path injection for this repo layout
        # + --poses wide: wider pitch/roll/yaw span for rotation-sensitive
        #   hand-eye re-calibration (phase-2 H1; legacy set kept as default)
        # + 20261125-01: main() lazy import now
        #   scripts.calib.verify_handeye (scripts/ three-way reorg;
        #   verify_handeye.py moved to scripts/calib/)
        # + 20261129: Log/handeye NTFS MFT record corrupt (stat/mkdir EINVAL);
        #   out_dir falls back to Log/handeye_fallback/<stamp> until chkdsk fixes it.
        # + 20261129-b: enable_aruco_subpix, get_latest_frame() + 3-frame drain +
        #   dq<=0.10 deg capture bracket + multi-marker rejection, raw samples.npz
        #   (corners/images/q6), solve_and_refine_hand_eye (multi-solver + outlier
        #   rejection + GN pixel refinement + residual write-gate), RGB-vs-Depth
        #   normal check, and offline --reprocess [--apply].
        # + 2026-11-29: Show the SDK model separately from the calibration lookup key.
        # + 2026-11-30: --joint-offset-calib 单轴解耦+正反往返+Depth 桌面联合
        #   体检模式（J1..J4，TrajectoryRunner+min-jerk，限位/最低Z/estop 门禁，
        #   axis_tag/sweep_dir/plane_* 入 samples.npz），--merge-samples 联合
        #   既有 wide 数据，--reprocess-joint-offset 离线重算；候选结果只写
        #   会话目录（joint_offset_candidate.json / hand_eye_joint_offset.npz），
        #   绝不覆写生产 hand_eye.npz，默认关闭。
        # + 20261130-02 T2/T3: --sdk-distortion 透传 OrbbecGemini2 SDK
        #   畸变（Stage A 重标用）；plane_* 深度桌面字段持久化进
        #   samples.npz；diagnose_handeye_zero_offset 只读零偏体检写入
        #   summary["zero_offset_diag"]（board_z 超阈与 J3/J4 反向伪抵消
        #   中文预警，不改 T_result、不阻断标定）。
        "scripts/collect_handeye_eih.py",
        # tabletop Z protection fix + 0.5x preview window scaling
        # + --stop: hold open gripper at grasp pose, log FK error (far-range miss diagnosis)
        # + approach_mode/measure_mode dispatch to utils/base_frame_grasp.py and
        #   mask.png/rotation_cam in the --stop record for offline replay
        # + phase-2: H2 per-frame table-plane correction, G1 steepest attitude
        #   (same single-seed IK chain as move_to_traj), G4 reach filter +
        #   nearer-preference selection, G2 re-observation
        # + phase-3: --teach/--teach-joints hand-guiding branch at the --stop
        #   pose (utils/teach_lock.py session, T/Enter/Esc key state machine,
        #   teach/delta/alt_modes/teach_aborts recording, taught-tool-x retreat)
        # + tremor diagnosis (2026-11): trace_config wired into GraspDriver,
        #   normal-G motion_trace dump to Log/trace/<stamp>_normal.npz
        # + friction_ff passed into GraspDriver (default off)
        # + 2026-11: _wait_motion/_move_ready/_estop_exit_hold/_feasible_lift6d/
        #   _lift_ik_check extracted to utils/safe_exit.py (re-exported here so
        #   original names stay importable). Touch scripts must not call
        #   controller.end() from a low pose (safe_home swings J2 along the table).
        # + --free-j1: ready pose compliant J1 rotation via TeachLock + FK ready override
        # + stop_record / servo_log metadata (object_top_z_m, calculated_grasp_z_m, z_clamped, fingertip_beyond_tcp_m)
        # + 2026-11-14 reach safety: pre-grasp J1 reachability check, plan_safe_duration velocity bounding,
        #   live J1 angle and J1 OUT rendering, stop_record / servo_log J1 & azimuth metadata
        # + 2026-11-14 J1 workspace: shared _create_free_j1_teach_lock/_stiffen_teach_lock helpers,
        #   startup check_workspace_startup, --IK check_ik_templates_j1, get_end_margin_deg lookup
        # + 2026-11-14 safe-exit: finally 块从 controller.end() 改为 safe_exit()
        # + 2026-11-14 physical rest joints: superseded — rest_joints_deg /
        #   controller._rest_joints_rad wiring removed (exit path owns homing)
        # + 2026-11-14 j1-always-free: 移除 --free-j1/T键，ready 自动挂载 J1 TeachLock，
        #   G 键始终 stiffen，抓取完成后重新挂载，stiffen 不拒绝限位；
        #   原 J1 预旋转已由 ready→home 关节段 + 30° 起步前门槛取代（rest_settle.keep_j1 可跳过 J1 回转）
        # + 2026-11-14 far reach: max_reach_m=0 means unlimited (matches
        #   select_grasp_within_reach), fallback_max_reach_m split from the
        #   selection cap at the build_base_frame_grasp call site, and the
        #   distance/steepest rejection prints reach + both caps + whether the
        #   camera_ray fallback was denied by distance
        # + 2026-11-14 safe-exit round 2: R1 the reach caps now resolve via
        #   utils.base_frame_grasp.resolve_reach_limits (max_reach_m=0 used to
        #   collapse the fallback default to 0 = unlimited); R3
        #   _retreat_to_ready no longer takes a blind Cartesian line to ready
        #   when both retreat IK and straight-up lift are infeasible — it
        #   holds the configuration and waits for the operator
        # + 2026-11-15 safe-exit round 3: _retreat_to_ready returns bool and
        #   every caller propagates failure through held_out → need_ready
        #   (no J1-free compliance mounted at the low pose); the exit
        #   finally-block _wait_operator_poweroff calls pass es + the
        #   allow_unfolded_poweroff config so the prompt can never fade
        #   while the e-stop owns the arm
        # + --log: CLI override for robot.motion_trace.enabled (detailed
        #   recording only with the flag, yaml value ignored); gates the
        #   Log/stop snapshot images (snapshot/depth_mm/annotated/mask)
        # + 2026-11-16: helpers split to utils/grasp_flow.py +
        #   utils/teach_flow.py (verbatim move); moved names re-exported
        #   so scripts.main.* patch targets keep working
        # + 2026-11-18 J1-lead: parse_j1lead_config startup validation +
        #   j1lead=j1lead_cfg passed into _execute_grasp/_retry_grasp. The
        #   lead itself lives in utils/grasp_flow.py and only wraps the two
        #   ordinary-G return-ready sites + the pregrasp move; startup /
        #   exit / teach _move_ready callers are untouched.
        # + 2026-11-19 J1-lead: j1lead=... (None under --stop, same
        #   convention as _execute_grasp) also passed into _reobserve.
        # + 2026-11-19 J1-lead step 3: when this G already moved to the
        #   reobserve pose (reobserve_record.moved_to_observe), pass
        #   pregrasp_j1lead=False into _execute_grasp — the observe lead
        #   aligned J1 at full reach, and a second single-axis lead to
        #   the nearby pregrasp swung the TCP ~10.5 cm sideways and back
        #   (trace 20261119-154725). No reobserve / observe-IK failure ->
        #   the pregrasp lead + dur recompute stay unchanged.
        # + 2026-11 attitude_select: att_cfg parsed once at startup
        #   (ValueError on illegal scored config); approach_mode=steepest +
        #   mode:scored routes through select_attitude_grasp instead of
        #   build_base_frame_grasp; non-top family skips servo/retry and
        #   passes post_grasp_lift into _execute_grasp;
        #   failed variant_keys accumulate in att_failed_keys.
        # + 2026-11-20 cleanup: the legacy G3 pregrasp_adjust branch removed
        #   (pa_cfg read, the replaced-by-servo WARN and the single-shot xy
        #   adjust closure) — visual_servo keeps mounting through
        #   pregrasp_adjust_hook; the yaml key is gone too. Also dropped the
        #   dead imports left by the grasp_flow split (_dc_replace, functools,
        #   compose_cam_to_base_transform, draw_grasp) and the two now-unused
        #   visual_servo names (measure_object_base, object_ref_from_grasp6d).
        # + 2026-11-18 --side (GRASP_SIDE_FLAG_SWE): --side/--side-bias CLI,
        #   apply_side_preset(grasp_cfg, bias=) in-memory-only override to
        #   mode=scored + presets.prefer_side (bias amplifies tilt_pref
        #   only, range [0,5]); §2 startup gates exit-2 before hardware;
        #   side_env=build_side_env(...) wired into select_attitude_grasp;
        #   §6 side_confirm_prompt (y/Enter confirm, else zero-motion abort);
        #   §7 side_fallback; §9 _side_write_info info.json + banners.
        # + 2026-11-19 descend_lin_vel_m_s: parse_descend_lin_vel_m_s
        #   startup validation (null = legacy; <=0/non-numeric ValueError)
        #   + descend_lin_vel_m_s passed into _execute_grasp/_retry_grasp
        #   -> _attempt_close's plan_safe_duration nominal.
        # + 2026-11-20 to_pregrasp_lin_vel_m_s: parse_to_pregrasp_lin_vel_m_s
        #   startup validation (null = legacy; <=0/non-numeric ValueError)
        #   + to_pregrasp_lin_vel_m_s passed into _execute_grasp/_retry_grasp.
        # + 2026-11-20 YOLO cuda + per-joint vel gate: after load_yolo,
        #   a cuda* device with no usable CUDA warns and falls back to cpu;
        #   a confirmed cuda device runs one dummy predict (camera-shaped
        #   zeros) BEFORE "=== Init robot ==="/grasp_driver.start() so the
        #   ~2 s CUDA kernel JIT cannot stall the 500 Hz control thread on
        #   the first live inference (dry-run and _FakeYolo/None stubs skip
        #   it). utils/yolo_utils.py untouched. get_max_joint_vel(cfg) is
        #   called once in the startup validation block so an illegal
        #   motion_limits value raises ValueError before any motor power.
        # + 2026-11-21 smooth descend: parse_descend_min_duration_s /
        #   parse_descend_ease_out_alpha / parse_settle_s startup validation
        #   (null -> None/0.0 = legacy; illegal -> ValueError) and the four
        #   values passed into _execute_grasp (+descend_settle_s into
        #   _retry_grasp).
        # + 2026-11-21 --side task book T1-C/T1-D: _execute_grasp gains
        #   pregrasp_joint_ptp (side mode only) — observe->pregrasp runs
        #   the joint-space min-jerk PTP in utils/grasp_flow._pregrasp_ptp
        #   under verify_traj + clearance + watchdog, Cartesian
        #   move_to_traj stays the fallback; and --side keeps
        #   pregrasp_j1lead=True after reobserve (side pregrasp sits off
        #   the object azimuth by 8-27 deg of J1, ordinary G still skips
        #   the second lead). T2-A: the non-scored build_base_frame_grasp
        #   call passes ik_cfg finger_half_thickness_m.
        # + 2026-11-21 --side ready-preplan state machine (P1-P3 fix):
        #   reobserve.side_preplan_enabled -- G runs the full
        #   select_attitude_grasp + [Side] confirm while the arm stays at
        #   ready (reject/abort = zero motion + record + Free-J1 remount);
        #   confirm flies ready->observe via observe_joint_ptp into the
        #   azimuth-blended tilted observe (side_observe_azimuth_rad/
        #   _blend from the winning approach azimuth — _psi_from_grasp6d
        #   reads tool_x=R[:,0], the infeed axis; tool_z=R[:,2] flips 180°
        #   under jaw_sign=-1 templates and must NOT be used); the post-observe
        #   refine re-validates only the preplan Top-3 via
        #   select_attitude_grasp(prefer_variant_keys=) (no second
        #   prompt within 25 deg of the preplanned joints; short-list
        #   miss falls back to the full pool); any post-observe reject/
        #   abort with moved_to_observe retreats via _move_ready_g first
        #   — also fixes the legacy att_scored reject path that used to
        #   leave the arm parked at observe.
        # + 2026-11-22 S6 oneshot: run_s6_servo / run_top_wrap_retry gate
        #   split — non-top families mount ONLY the pregrasp_adjust_hook
        #   (single still frame + IK-prechecked bounded offset, zero servo
        #   motion); the vertical finger_gap_px wrap check and retry_runner
        #   stay top-only. ServoContext gains allowed_sources=("top_surface",)
        #   on non-top (front-face bias) + ik_precheck; servo_dir lands in
        #   side_dir/servo for --side; the hook maps all-zero offsets to
        #   None; side_record picks up stop_record["visual_servo"].
        # + 2026-11-22 smooth preview + G anti-freeze (T3/T4 task book):
        #   _LiveInferWorker (capacity-1 latest-frame slot; submit replaces,
        #   poll drains, quiesce parks the thread at 0 CPU/GPU/GIL during
        #   any arm motion, resume re-arms, close joins <=1 s); live loop
        #   keeps one synchronous first-frame inference (boxed frame on the
        #   first paint + q_release_offline_check key timing identical) then
        #   only submit/poll. _predict_live wraps model.predict in
        #   torch.amp.autocast(cuda, fp16) when device is cuda* (10.8 ms vs
        #   17.6-19.0 ms, boxes/conf identical; fallback = plain predict);
        #   the CUDA warmup block also pre-fires one autocast pass before
        #   motor power-up. G-press calls _enter_motion_ui (quiesce worker +
        #   bind safe_exit._ui_{pump,stage}_hook); every return to live
        #   preview hits _leave_motion_ui at loop top. _MotionUIKeepalive
        #   (IKSession 'static' motion_view pattern): stage dirty-flag ->
        #   one _show_scaled imshow + <=12.5 Hz waitKey(1) pumps that are
        #   skipped when cv2.waitKey is a scripted test double
        #   (_waitkey_pumps_real_events gate — remaining_keys contract kept);
        #   E-key e-stop rides the estop._patch_waitkey wrapper.
        #   SNAPSHOT/RETRY/OBSERVE frames now imshow immediately (were
        #   rendered but never shown -> 12-18 s frozen window); _side_render
        #   routes through _show_scaled so the side-confirm prompt keeps
        #   display_scale 0.5 instead of jumping the window to 1280x720.
        # + 2026-11-22-05 --side S6 显式居中对正 task book (T1/T3/T4):
        #   T1 estop.require_evdev_on_side 上电前门禁（--side + 非 dry_run
        #   时 _keyboard_event_nodes + os.access(R_OK)，无可读节点 exit 2
        #   ——在 cam.open/grasp_driver 触碰硬件之前）；P4 run_s6_servo
        #   解耦 mode（非 top 由 eff_vs_cfg 强制 oneshot，顶层 mode 切回
        #   iterative 不再误关 --side S6）；T4 非 top ctx.move 改走
        #   _pregrasp_ptp 关节空间对正（wait_motion no-op——_run_path 同步
        #   跑完），top 族保持 _servo_safe_move/_servo_safe_wait；
        #   ServoContext 增 jaw_is_full_open（复用 _planned_jaw_open_m
        #   与 FULL_OPEN_M 比对）+ on_annotated_frame=_servo_show_frame
        #   （投屏刷新，_waitkey_pumps_real_events 保护不吞假按键）；
        #   _execute_grasp 调用处增 pregrasp_moved_fn（servo 已物理移动
        #   pregrasp 时 pre6d 同步平移 d，保持纯 tool_x 推入）；jaw_open_m
        #   复用 _planned_jaw_open_m；import os 新增。
        # + 2026-11-22-06 Phase 1: _servo_side_ptp_move 向 _pregrasp_ptp
        #   传 max_joint_jerk=eff_vs_cfg.oneshot_max_jerk_rad_s3（急动度
        #   时长下限，仅 servo-align 微调步）；ServoContext 挂
        #   wait_still=lambda -> _wait_arm_still(grasp_driver, min_s,
        #   max_wait_s=oneshot_settle_max_s, still_deg=oneshot_still_deg)
        #   （滑窗位置极差实测停稳，零 CAN 帧）；import 增 _wait_arm_still。
        # + 2026-11-23-01 Phase 2: import 增 get_max_joint_jerk，启动门禁
        #   校验后向 _reobserve/_execute_grasp 透传 max_joint_jerk；ServoContext
        #   构造透传 finger_half_thickness_m（S6 tilt 指尖包络）；GraspDriver
        #   构造透传 inertia_ff=robot_cfg["inertia_ff"]；evdev 门禁改用
        #   diagnose_evdev_access 分支文案（relogin_needed vs not_in_group）。
        # + 2026-11-23-02 Phase 3 T1: ServoContext 增传 T_hand_eye=T_hand_eye
        #   ——S6 横向对正改用 3D 顶面反投影 + u_mid 锚定差分视差
        #   （jaw_midline_px_at_depth），None 时旧行为逐位一致。
        # + 2026-11-23-06 全局相机 T4: --global-cam / --global-device CLI
        #   （仅 flag 或 global_camera.enabled 时初始化
        #   utils/global_cam_bridge.GlobalCamera + intrinsics + 已存盘
        #   bridge_extrinsics.npz，失败降级 global_cam=None 腕部单相机）；
        #   B 键放纸一键共视借桥标定（先 _stiffen_j1_and_update_ready 锁
        #   J1 取精确 FK，连采 bridge_frames 对双机 ArUco 样本
        #   solve_bridge_extrinsics 热更新+落盘，成败均 _mount_free_j1
        #   恢复柔顺，全程零臂部运动指令）；G 键腕部 best is None 分支
        #   在 global_cam+外参就绪时按需单帧 model.predict 全局图，
        #   select_global_lookat_target 过滤可达/J1 余量目标后
        #   _estop_ctx 下 rotate_j1_to_rad 转向、_wait_arm_still 停稳、
        #   _update_ready_cfg_for_j1 同步 ready、排空 2 帧重拍第 3 帧
        #   重跑腕部 select_grasp_within_reach——命中则原封不动落入原
        #   _print_best_grasp 精抓链，未命中/失败则打印原因并
        #   _mount_free_j1 后 continue；finally 增 global_cam.close()。
        # + 2026-11-23-05 Phase 4 (20261123-05 Rev.1): --side-mode
        #   {reobserve,j1_aim_direct} 灰度开关 + parse_side_reobserve_cfg
        #   上电前校验；side_mode=="j1_aim_direct" 时在 side_preplan 前
        #   插入五步直飞链（j1_needed_rad 高空 J1 对准 -> 先刷新
        #   ready_cfg 再排空 2 帧重拍 -> q_seed=q_aim 全池选型确认 ->
        #   compute_direct_landing_backoff_m 安全落点一步关节 PTP ->
        #   S6 advance_tool_x_m 几何垫回 + TARGET_LOST 平顺回 Ready）；
        #   reobserve 默认路径逐字不动。
        # + 20261124-01 T4/T7: --planner-backend/--rt-backend {python,cpp}
        #   + cpp_backend.resolve_backend 上电前校验（"cpp" 无 .so 即
        #   exit 2，不静默回退）+ set_planner_backend/set_rt_backend。
        # + 20261124-04 T5: _execute_grasp 绑定 direct_outbound_phase_sync/
        #   direct_return_blended_arc/direct_descend_line_dev_m 与
        #   pregrasp_land_advanced_fn（servo_state result.land_adv_done）；
        #   pregrasp_adjust_hook 的 advance_tool_x_m 按
        #   direct_s6_advance 门控（false=纯 2D 居中，S7 一杆直推）。
        # + 20261125-01: header comment now points at
        #   scripts/calib/estop_hotkey.py (scripts/ three-way reorg;
        #   estop_hotkey.py moved to scripts/calib/)
        # + 20261125-03 T3: GraspDriver 构造透传 payload=robot_cfg.get("payload")。
        # + 2026-11-26: 透传 to_pregrasp_vel_scale / to_pregrasp_jerk_scale（observe->pregrasp 独立提速）；
        #   _servo_side_ptp_move nominal 下限 0.45->0.20 + 透传 side_descend_vel_scale / side_descend_jerk_scale。
        # + 2026-11-26 Verification 1/2: opt-in --observe-log (L3 ContinuousObsRecorder
        #   read-only 3D logging during motion, auto-enables motion_trace, zero control
        #   change), --cam-align / --cam-res / --cam-sync in-memory overrides,
        #   color/depth shape mismatch guard, and _scale_servo_px_for_camera in-memory
        #   scaling of finger_gap_px via SDK K when running non-1280x720.
        # + 2026-11-27 (20261127-01): 深度瘦身拆分 — UI/worker/estop/shutdown 迁入
        #   L4 utils/live_ui.py，--side 辅助/编排收口入 L4 utils/side_session.py，
        #   --IK retry 与 --stop/--teach 构造迁入 L4 utils/teach_flow.py，全局相机
        #   初始化/B 键借桥/G 键盲区转向迁入 L4 utils/global_cam_flow.py；scripts/main.py
        #   保留全部测试 monkeypatch 同名 re-export 并缩减至 <=1500 行。
        # + 20261127-03 T2/T3: 全局相机 CUDA 预热、_LiveInferWorker 单线程串行
        #   global_runner 接入、主窗 compose_dual_live_preview 双路实时拼接、
        #   try_global_blindspot_resnap 透传 args_log=bool(args.log)（默认单屏零改动）。
        # + 20261127-05 T4/T5: 新增 --place / --place-mode / --place-zone / --auto-clear
        #   CLI 入口，抽取 _run_single_grasp_round 共享主循环并挂载 G 抓放 / P 教示 /
        #   A 自动清桌；未启用 --place/--auto-clear 时与原行为逐位等价。
        # + 20261127-05 闭环复训: G/A 抓放透传腕部 K/T_hand_eye/帧尺寸及
        #   PlaceGraspContext(final_grasp6d/倾角/抓起相对高度/物体尺寸)，缺输入
        #   fail-closed 不盲放；ops monkeypatch 契约保留。
        # + 20261128-01: 默认融合启动预设 —— 裸跑 main.py 自动挂载
        #   --side presets.auto 多选 IK（top/oblique/side 统一打分）+
        #   双 C++ 极速链（continuous_retarget + rt/planner=cpp +
        #   848x480@60 hw + cam-sync + cpp-vision），显式 --side 走
        #   prefer_side；新增 --legacy 逃生开关逐位回退旧纵向基线，
        #   --IK 保持独立；--log 不再联动 --observe-log；未显式 --side
        #   时 --side-bias 上电前 argparse exit 2。
        # + 20261128-02: 新增 --vlm/--vlm-mode CLI（--vlm-mode 需 --vlm、
        #   --vlm 与 --IK/--teach 互斥，均 parser.error exit 2）；预览帧
        #   喂 VlmAdvisorWorker、_enter/_leave_motion_ui 挂 quiesce/resume、
        #   G 键 get_cached/request_sync 取 6 维建议注入 _stage_base、
        #   V 键开关/重想、退出 close()；未传 --vlm 时逐位不变。
        # + 20261128-05 Rev.1: 新增 --scene-3d / --scene-3d-port CLI 与
        #   与 --chat-ui 端口冲突 fail-closed 检查；上电前启动 Scene3DWorker +
        #   Scene3DServer（只读投喂预览 RGB-D/关节/T_cam2base），运动期
        #   quiesce(clear_temporal=True) 防拖影，退出 close()；未传时逐位不变。
        # + 20261129-02: 新增 --scene-3d-log（必须与 --scene-3d 联用否则
        #   parser.error exit 2）开启 Log/scene3d/<stamp>/ 诊断录包；
        #   Scene3DWorker 挂载 on_sdk_filter_toggle 回调供 3D UI 热切
        #   奥比 SDK 三联滤波；启动日志打印滤波生效列表与录包目录。
        # + 20261130 实时补看：--scene-3d 且有手眼、非 --dry-run 时 8766 页挂
        #   NbvHub（POST 带随机 token + Host/Origin 校验）；主循环空闲取请求 →
        #   刚化 J1 → 首帧静止抓拍 → 门禁（倾角/底板下界/IK/关节位移/直线路径）
        #   → move_to_traj 去程 → 第二帧 → 回首帧原位；不碰夹爪；EStopAbort 走
        #   _estop_recover，未回原位则 need_ready=True。未传 --scene-3d 时逐位不变。
        # + 20261130-03 T1/T5/T7: 移除已废弃 --IK 会话分支；新增默认关
        #   --cpp-batch-eval（须 planner_backend=cpp 否则上电前 exit 2）；
        #   将 VLM/ChatUI/Scene3D 启动与主交互事件循环迁至 L4 utils/vlm_flow.py，
        #   scripts/main.py 瘦身至 <=1,000 行并完整保留 _side_session_ops 与顶层重导出。
        # + 20261201-04: 新增 --dataset-log/--dataset-dir 与上电前互斥门禁；
        #   DatasetRecorder 仅经 live_ui 启停链路注入/关闭，默认不传时逐位不变。
        # + 20261201-05 Phase 2: 新增 --place-container（隐含 --place，默认区 pen_holder；
        #   与 --stop/--teach/--no-estop 互斥并在上电前 exit 2 fail-closed）；
        #   20261202 新增 --place-teach（G 回 ready 后按 T 柔顺示教放入并快速复现，兼容 --dataset-log，
        #   与 --stop/--teach/--dry-run/--no-estop 互斥）。
        # + 2026-12-02: 清理 52 项零引用重导出，主事件循环迁至 L4 utils/live_loop.py，_side_session_ops 冻结于 74 项。
        # + 20261202-02: 新增默认关闭 --dataset-stream / --dataset-stream-fps，缺 --dataset-log 上电前 exit 2 fail-closed（<=12 行）。
        # + 20261208-03c T2: 新增默认关闭 --grasp-3d（L1 local_surface_3d Antipodal
        #   候选并入 scored 池；与 --legacy 互斥，上电前 exit 2 fail-closed）。
        # + 20261209-03 T2: 新增默认 None 的 --native-owned-branch（不传读 YAML，
        #   --legacy 置 False；与 --legacy/--no-estop/--rt-backend!=cpp 互斥并
        #   上电前 exit 2 fail-closed）；GraspDriver 构造显式传 estop_config=
        #   dict(cfg.get("estop") or {}) 消除 C++ 默认减速度隐式错配。
        "scripts/main.py",
        # 2026-11-14 safe-exit: finally 块从 controller.end() 改为
        # safe_exit()，避免 Free-J1 后直接回零导致全关节失效
        "scripts/grasp.py",
        # + 2026-11-29: Show the SDK model separately from the calibration lookup key.
        "scripts/set.py",
        # 2026-11-14 j1-always-free: 共享 _update_ready_cfg_for_j1 与 _j1_pre_rotate
        # + 2026-11-14 safe-exit round 2: S1 any exception -> _wait_operator_poweroff;
        #   S2 lift/ready legs now run under _make_watchdog via
        #   _watched_wait_motion; S3 _move_ready returns failure reasons
        #   (move_to_traj ok=False, plan_safe_duration failure) instead of
        #   proceeding unverified; S4 ready->home leg is pre-checked against
        #   ik_candidates body_clearance_m via _home_leg_clearance;
        #   M1+M2 rest_settle.mode=continuous replays the taught fold
        #   corridor continuously (estop _resample/_corner_cuts/_time_segment)
        #   after verify_traj, falling back to per-segment legs; V1 exit
        #   segment dumped to Log/trace/<stamp>_exit.npz
        # + 2026-11-15 safe-exit round 3 (B1-B8): retries>3 waits the retrace
        #   out before the operator prompt; _wait_operator_poweroff takes es
        #   and re-checks latched/owns_arm before AND during the gain fade;
        #   non-folded Enter only offers r/h unless
        #   rest_settle.allow_unfolded_poweroff; measured-vs-commanded gate
        #   before the ready->home leg; keep_j1_range_deg gates the J1 skip;
        #   fold_max_dev_deg (null = smoothing off) caps plan deviation;
        #   home+descent legs run the jerk-limited S-curve (0.2 rad/s cap
        #   unchanged, jerk = fold_acc/start_blend_s pending trace evidence)
        # + 2026-11-23-02 Phase 3 T3: _exit_clearance_planner reads
        #   grasp_pipeline.grasp.ik_candidates (was the top level — always {}
        #   so half_thickness silently fell back to 0.010 m vs the configured
        #   0.008 m, 1.82 mm phantom clearance in _home_leg_clearance; the 7
        #   descend-PTP fallback legs of 124608_exit.npz all died there).
        # + 20261124-02 T4/T5: cpp rt_backend fade exclusively calls
        #   set_hold_fade(f) without touching _mit_kp/_mit_kd or patching
        #   send_mit, and calls stop_rt_strict() before rb.disconnect().
        "utils/safe_exit.py",
        # GraspPose.mask exposes the instance mask so utils/base_frame_grasp.py
        # can measure the top surface in the base frame (T2)
        # + 2026-11-22 mask dedup: _instance_mask() does the single
        #   masks.data[i].cpu() + uint8 threshold + INTER_NEAREST resize;
        #   _rect_points/_depth_mask take an optional mask= so estimate_grasp
        #   fetches it ONCE per detection (was: two float32 copies + two
        #   1280x720 float resizes, 3.0-8.5 ms -> ~1.5 ms). uint8-then-
        #   resize is bit-identical to float-resize-then-threshold under
        #   INTER_NEAREST; no-mask results keep the polygon fallback.
        "utils/ordinary_grasp.py",
        # phase-3: _loop_cb routes to the TeachLock session while it wants the
        # arm (active or begin pending); attach_teach_lock wires the per-joint
        # SDO 0x7019 honest-feedback cross-check; handover writes the frozen
        # pose into controller._q_target. Never enable/disable/mode_mit.
        # + tremor diagnosis (2026-11): trace_config arg; _loop_cb wrapped in
        #   try/finally recording MotionTrace tick + cb_ms; cached _mm.get_state
        #   reads only (no extra CAN frames); sdk_move/idle marks in
        #   _smooth_send_loop. enabled=false verified byte-identical commands.
        # + J1 friction feedforward (2026-11): friction_ff. enabled false
        #   still calls RebotArmEndPose._loop_cb (MIT frames byte-identical).
        #   enabled true uses _send_arm_frame (same frame; _send_arm_estop
        #   calls it with no extra torque). Teach and e-stop add none.
        #   J1 only, and only while SetpointStream is moving that joint;
        #   clipped to fs_max. Null gains refuse to start.
        # + 2026-11-20 removed: the falsified fs_assist_nm / v_low_rad_s
        #   open-loop low-speed assist (_parse_friction keys + the
        #   copysign add in _j1_friction_extra) —
        #   j1_stick_replay_offline_check.py found no passing params; law
        #   is back to scale*fc*tanh(qd/vs) clipped to fs_max.
        # + 2026-11-20 _monitor_tick reads the cached _mm snapshot
        #   (_poll_feedback + _jcfgs[:n].get_state(), same pattern as the
        #   teach branch) instead of get_positions — no per-tick 6-frame
        #   CAN request, no SDO block, no 0.0 fabrication on a missing
        #   cache (AGENTS §4). Minimal stubs without _mm keep the
        #   get_positions fallback.
        # + 2026-11-22 _cached_arm_q(poll=): shared snapshot reader —
        #   _send_arm_frame (control thread, poll=True drains RX queue,
        #   zero frames sent; was 6 request frames/tick via get_positions
        #   ignoring request_feedback=False) and get_tcp_pose (main/UI
        #   thread, poll=False — never calls poll_feedback_once, which
        #   raced the 500 Hz loop on the CAN receive queue). None on any
        #   missing snapshot -> callers fall back exactly as before
        #   (never a fabricated 0.0).
        # + 2026-11-18 gripper contact detection: _closing_contact() swaps
        #   the CLOSING elif's stall-vel test per gripper.<arm>.contact.mode
        #   (off=old rule, shadow=old decides+logs divergence, on=
        #   utils/gripper_contact estimator). torq now unpacked for the
        #   estimator; _gripper_state_fresh flags real-vs-cached reads;
        #   grasp() resets the estimator in the CLOSING critical section;
        #   estimator exceptions degrade to the old rule permanently.
        #   MIT commands / HOLDING / POSITION / moved+hard_stop priority /
        #   grasp() timeout fallback / _grip_locked are all unchanged.
        # + 2026-11-21 ease-out arming: _ease_out_lock + _next_ease_out_alpha,
        #   arm_next_ease_out(alpha) (validated [0, EASE_OUT_MAX_ALPHA],
        #   bool/NaN/inf -> ValueError, 0 = retract), _smooth_send_loop
        #   atomically consumes + clears the value at entry and forwards it
        #   as smooth_send_loop's ease_out_alpha — single-shot so it can
        #   never leak into the retreat leg.
        # + 2026-11-22-06 T5 overshoot latch: _parse_friction gains optional
        #   j1.overshoot_latch_deg (null/省略=关；bool/<=0/非有限 ->
        #   ValueError); _j1_friction_extra(now=None) 在 prog>=0.5 减速半程
        #   且 _cached_arm_q(poll=False) 实测 qm 超前 _q_target[0] 超过
        #   阈值时把 _fric_latched_gen 置为 st.gen —— 本 gen 内前馈恒 0
        #   （单向锁存防 500Hz 继电器抖动），下段 stream.load() 自增 gen
        #   自动解锁；qm 缺失不锁存不合成 0.0（AGENTS §4）。既有 5 键
        #   friction_ff 字典与 friction_ff_offline_check 零改动兼容。
        # + 2026-11-23-01 Phase 2 T3/T4: _parse_inertia/_compute_inertia_extra
        #   （inertia_ff 开关；RNEA(q,qd_cmd,qdd_cmd)-g(q) 只吃 SetpointStream
        #   解析量、独立 createData、静止/匀速段严格零输出、断反馈回退
        #   _q_target 绝不合成 0.0 构型、TeachLock 天然隔离）；
        #   _send_arm_estop 增 qdd 透传惯性制动反扭矩。
        # + 2026-11-23-02 Phase 3 T3: sdk_move trace mark records the
        #   ease_out_alpha actually consumed by this segment — trace replay
        #   can tell alpha=0 (already un-warped) descend legs from legacy
        #   ease-out-warped ones (offline_check_side_ptp false-fail fix).
        # + 20261124-01 T5/T7: install_rt_state_proxies BEFORE mode_mit
        #   when _rt_core is attached (cpp rt_backend); python backend
        #   unchanged. T7 wiring: __init__ builds RtLoopCore+facade when
        #   active_rt_backend()=='cpp' (needs motion_smoothing.enabled);
        #   start() calls _start_rt_loop (AbiMotorSink on vendor ctrl ptrs
        #   + joint handles, owned-branch cb, RtEventBridge, host thread
        #   on arm._ctrl_thread so stop_control_loop()/disconnect() join
        #   it); attach_estop/attach_teach_lock push rt atomics.
        # + 20261124-02 T1-T5: startup config/model gate, pre-enable
        #   probe_motor_abi("0.5.6"), EStop._rt_core link in attach_estop,
        #   set_hold_fade(), stop_rt_strict() + guarded arm.disconnect().
        # + 20261124-04 T2: _parse_friction 升级 6 轴表（j1 省略 enabled
        #   默认 True，j2..j6 省略/False 恒 0.0，enabled 轴含 null 抛
        #   ValueError；latch_min_prog∈(0,1]/latch_fade_s∈[0,0.5] 校验）；
        #   _j1_friction_extra 保名遍历 6 轴——J1 仍读旧标量（
        #   friction_ff_offline_check 零改动），j2..j6 走 _fric_axes；
        #   rt_cfg["friction"]["axes"] 6 轴字典下发 RtLoopCore。
        # + 20261125-01: gripper re-zero hint now names
        #   scripts/calib/measure_gripper_limit.py (scripts/ three-way
        #   reorg; measure_gripper_limit.py moved to scripts/calib/)
        # + 20261125-03 T2: GraspDriver.__init__ 新增 payload=None 参数与
        #   _apply_payload()（运行时注入 self._model 与 controller._model），
        #   以及 rt_backend=='cpp' 混用 fail-closed 守卫。
        # + 20261125-04 T2: 删除 rt_backend=='cpp' 与 payload 互斥 raise；
        #   payload 改由 utils/rt_backend.build_rt_loop_core 调
        #   RtLoopCore.add_payload 注入，并由既有上电前 g/rnea <1e-9 对拍
        #   兜底（fail-closed）。
        # + 2026-11-26: 新增可选校验参数 gripper.kd_close（默认 null=0.5 逐位不变）调节闭爪空行程阻尼。
        # + 2026-11-26 P2: _compute_inertia_extra 速度限幅改为跟随 motion_smoothing.vel_ff_max（默认回退 1.5，与 RtLoopCore::inertia_extra 双端一致）。
        # + 20261130-04 T1/T2: gripper.<arm> 五项可选提速参数
        #   max_rate_rad_s/kp_move/kd_move/arrive_tol_rad/open_vel_ff
        #   （_parse_gripper_float/_parse_gripper_bool fail-closed 校验，省略
        #   逐位回退旧常量；_kp_hold/_kd_hold 隔离 _STATE_HOLDING 5.0/1.0
        #   夹持手感）；_STATE_POSITION 斜坡段可选速度前馈（到顶当拍 vel=0
        #   零过冲制动）与夹取后 tgt 到位判定；_set_position_target 同目标
        #   已到位不重置；新增 wait_gripper_open() 异步开爪等待门禁
        #   （EStopAbort 透传，超时返回 False）。四道防失零护栏与
        #   _send_gripper_mit 出口硬夹逐位不动。
        # + 20261202-02 T3: 新增只读无 CAN I/O 的 get_gripper_position() 与 get_gripper_snapshot()（无反馈返回 None）；未触碰控制律与护栏。
        # + 20261202-03 Rev.1: 新增 HOLDING/CLOSING 硬拒绝的 set_gripper_opening_async() 连续开度门控；未触碰 gripper_tick 与四道防失零护栏。
        # + 20261203-01 Rev.1: 新增默认关闭遥操作 _STATE_TELEOP_IMPEDANCE 限矩阻抗、持物拒放/急停保夹护栏；既有 POSITION/CLOSING/HOLDING 控制律不动。
        # + 20261204-01 Rev.1: 零额外 CAN I/O 缓存 MotorState.t_mos/t_rotor；新增只读动态相对滑脱、
        #   阻抗 post-close 空抓与温度优先热状态查询，以及 Stage-2 freeze_teleop_gripper_target 写锁；
        #   MIT 输出、四道防失零护栏与既有 CLOSING/HOLDING 语义不改动。
        # + 20261209-03 T2: GraspDriver.__init__ 新增 estop_config=None；native_owned_branch
        #   缺 freeze_decel_rad_s2/freeze_max_ramp_s/pause_ramp_s/resume_ramp_s 任一
        #   即构造前 ValueError fail-closed；rt_cfg 透传 native_owned_branch+完整
        #   estop 字典；attach_estop 在原生模式下调 rt.configure_native_estop
        #   （晚挂载 hold_only 亦生效），attach_teach_lock 组装 teach 全参数调
        #   rt.configure_native_teach 并写 teach_lock._rt_core（None 时清）。
        "drivers/robot/grasp_driver.py",
    },
    "reBotArm_control_py": {
        # 2026-11-25: J1/J2/J3 MIT kp graded stiffness tuning on this RS rig
        # (J1 50->80->55 (2026-11-26 退回 55 提阻尼比 ζ1，压 2 Hz 欠阻尼回摆), J2/J3 150->180; kd kept unchanged per AGENTS §4).
        # All other files in reBotArm_control_py stay byte-locked.
        "config/rebotarm_rs.yaml",
    },
}

# New local files NOT in the upstream snapshot (nothing to byte-check against):
#   reBot-DevArm-Grasp/utils/ik_session.py — --IK session: TrajectoryRunner
#   (streamed via SetpointStream + wait_gen_end event waits + smooth_path CLIK
#   filter with FK deviation check), IKSession segment marks, _key_poll/
#   _show cam timing, motion_view live|throttled|static.
#   reBot-DevArm-Grasp/utils/smooth_motion.py — SetpointStream (C1 Hermite +
#   vel FF, Condition on existing _lock), smooth_path/blend_start/
#   smooth_send_loop/deadline_control_loop (tick-gap buckets + cb stats),
#   tune_runtime.
#   + 2026-11-21 ease-out time-warp (45 mm side-push overshoot fix):
#   EASE_OUT_MAX_ALPHA, warp_ease_out(Q, alpha) — pure time
#   reparameterization via utilde(u)=u+alpha*u*(1-u)^2 resampled with the
#   same C1 Hermite tangents as SetpointStream.eval (endpoints exact,
#   rest->rest, spatial path unchanged); ease_out_peak_ratio(alpha) =
#   max d(mj(utilde))/du / 1.875; smooth_send_loop gained
#   ease_out_alpha: float = 0.0 applied between smooth_path and
#   blend_start (info["ease_out_alpha"] recorded).
#   + 2026-11-20 per-joint velocity: plan_safe_duration max_joint_vel accepts
#   a 1-D sequence/ndarray (validated by _as_joint_vel_limits: length ==
#   q_arr.shape[1], finite positive, bool/str/NaN/inf/<=0 -> ValueError) so
#   J1-J3 and J4-J6 can carry different caps; scalar input keeps the legacy
#   uniform-limit path bit-identical.
#   reBot-DevArm-Grasp/utils/motion_trace.py — preallocated ring recorder for
#   the 500 Hz tick (NaN on missing feedback, never 0.0), mark()/npz dump,
#   load_trace, band_component + band_tremor (shared 2-20 Hz metric).
#   + tau_ff_extra_0 column (older npz still load by column name);
#   smoothed_velocity + stick_slip_events from q_meas (not firmware v_meas);
#   attach() waits until connect() fills the motor map.
#   reBot-DevArm-Grasp/utils/estop.py — Ctrl+Space e-stop latch + safe_home.
#   reBot-DevArm-Grasp/scripts/checks/smooth_offline_check.py — before/after MIT
#   replay: A (move_to_traj CLIK) vs B (IK runner) + B_join/B_cam_<ms>
#   GIL-hold scenarios, err-band tremor via utils.motion_trace.band_tremor.
#   + 2026-11-21 fixture resolution: Log dir resolves to the historical
#   20261110 capture when present, else the newest Log/stop/*/info.json
#   with T_hand_eye + final_pregrasp6d (old fixture was purged 11-16);
#   q_cmd_rad seed falls back to zeros (newer captures omit it).
#   reBot-DevArm-Grasp/scripts/checks/smooth_timing_offline_check.py — PyDLL usleep
#   GIL-hold injection into deadline_control_loop tick-gap buckets (0/3/10 ms).
#   reBot-DevArm-Grasp/scripts/checks/motion_trace_offline_check.py — real _loop_cb
#   under patched clock: trace off vs on byte-identical commands, NaN on
#   missing feedback, npz round-trip, wait_gen_end wake.
#   reBot-DevArm-Grasp/scripts/checks/motion_view_offline_check.py — live/throttled/
#   static get_frame counting + Esc->aborted smooth decel + stall-gap A/B.
#   reBot-DevArm-Grasp/scripts/calib/cam_gil_probe.py — camera-only GIL probe:
#   real deadline_control_loop + real cam.get_frame/imshow loads + --fake-cam
#   self-check + --cb-ms synthetic callback cost.
#   reBot-DevArm-Grasp/scripts/analysis/motion_trace_report.py — npz -> per-segment
#   verdict table (gap buckets, err-band tremor, TCP mm via official
#   compute_fk, stall overlap) + per-joint TCP tremor attribution via the
#   official LOCAL_WORLD_ALIGNED frame Jacobian (same call as task_sv_min)
#   + --selftest synthetic check (J1/J5 injection attribution >90%).
#   + joint segments also report signed mean tracking error (meas-cmd)
#   and stick_slip_events counts; same-tick marks are covered in --selftest.
#   reBot-DevArm-Grasp/scripts/analysis/j1_friction_identify.py — offline J1 Fc/Fs/v_s
#   from /j1 segments of a motion_trace.npz (yaml kp/kd, smoothed q_meas,
#   official compute_generalized_gravity). Writes j1_friction.json beside
#   the npz. Does not edit default.yaml.
#   reBot-DevArm-Grasp/scripts/checks/j1_friction_offline_check.py — synthetic
#   stick-slip (known Fc/Fs within 15%) and a hard error when no /j1 segment.
#   reBot-DevArm-Grasp/scripts/checks/friction_ff_offline_check.py — friction_ff off
#   matches RebotArmEndPose._loop_cb for 400 frames; on follows the tanh law
#   on J1 only, clips to fs_max; e-stop and teach add none; null gains raise.
#   reBot-DevArm-Grasp/scripts/checks/ik_staging_offline_check.py — joint_staging
#   replay on Log/ik/20261112-102100: none-mode trajectories identical to
#   joint_segment (1e-12 rad), j1_first stage invariants + junction rest +
#   verify, real _run_sequence sub-seg marks + mid-stage Esc -> retreat
#   pieces split on the junction.
#   reBot-DevArm-Grasp/utils/base_frame_grasp.py — base-frame grasp pose
#   construction + top-surface point-cloud measurement (GRASP_FAR_ACCURACY_SWE
#   T1/T2); ports mad_sigma/trim_outliers/flying_pixels + _ransac from
#   backup/pre-purge-20261107:scripts/vision/. Phase-2 additions: H2 table
#   plane fit + T_cam2base correction, G1 steepest attitude search on the
#   official solve_ik chain, G2 observe pose + association, G4 reach filter.
#   reBot-DevArm-Grasp/utils/handeye_verify.py — H1 tools: all-method AX=XB
#   solve + marker-in-base residuals + tangent-space reprojection refinement.
#   reBot-DevArm-Grasp/scripts/calib/verify_handeye.py — H1 hardware validation:
#   fixed-marker position scatter + per-frame table tilt/reach-z report.
#   Exit is wait_teach_handover + safe_exit (lift → ready → measured fold
#   path → verified fade → single disconnect, or rigid operator hold);
#   GraspDriver gets motion_trace / monitor / friction_ff
#   like tcp_touch_calib. scatter/table check bodies are unchanged.
#   reBot-DevArm-Grasp/utils/touch_test.py — TCP four-point LS solve +
#   10 mm -tool-x hover poses; make_teach_lock is the same TeachLock
#   construction as main.py --stop --teach. Measurement only.
#   reBot-DevArm-Grasp/scripts/calib/tcp_touch_calib.py — layer-2 TCP touch
#   (no camera in the solve); --selftest synthetic t + degenerate poses.
#   Q/Esc/Ctrl-C/e-stop exit goes through wait_teach_handover + safe_exit
#   (measured fold path + verified fade, or rigid hold). motion_trace wired like main.py.
#   --append DIR merges that result.json's samples, 1° joint dedupe
#   (ik_candidates.motion.max_joint_step_deg), leave-one-out z jump vs
#   RESID_WARN_MM, attitude tilt/radial print. Solve/TeachLock/safe_exit
#   unchanged.
#   reBot-DevArm-Grasp/scripts/calib/tcp_touch_marker.py — layer-3 ArUco hover
#   and layer-4 ordinary-G hover; reuses verify_handeye._marker_base,
#   make_controller_ik_check, move_to_traj. No insertion_depth_m. Same
#   safe_exit / motion_trace path as tcp_touch_calib.
#   reBot-DevArm-Grasp/utils/safe_exit.py — shared safe shutdown (lift →
#   ready → measured fold path → verified fade → disconnect, or hold);
#   official safe_home/end are not modified.
#   + 2026-11-22 UI keepalive hooks (default None = every wait
#   byte-identical): _ui_pump_hook / _ui_stage_hook + _pump_ui; hooked
#   _wait_motion slices the join/sleep into <=80 ms pieces (pump +
#   _estop_check per piece; rem -= max(step, monotonic dt) so a
#   mocked-no-op time.sleep still terminates); _watched_wait_motion /
#   _stream_path pump at loop head + per 20 ms poll tail.
#   reBot-DevArm-Grasp/scripts/checks/touch_exit_offline_check.py — fake-arm
#   coverage of the 9 exit cases (order, teach detach step, handover
#   timeout, missing feedback, lift IK fail, e-stop latch, already-ready,
#   serial estop/fault + both --selftest, last scatter pose → ready → safe_exit).
#   reBot-DevArm-Grasp/utils/teach_lock.py — phase-3 --stop teach branch:
#   per-tick pure-math port of official example 10 velocity-lock law
#   (SOFTEN/ACTIVE[FOLLOW·LOCKED]/STIFFEN) + §2 guardrails; no motor I/O.
#   missing_feedback_reason is the st is None gate of _validate, reused
#   by safe_exit.
#   reBot-DevArm-Grasp/scripts/analysis/teach_report.py — Log/stop teach CSV summary.
#   reBot-DevArm-Grasp/utils/rs_kinematics/ — restored subset of
#   backup/pre-purge-20261107:scripts/rs_kinematics (mapping/solve/collision
#   verbatim; model.py only resolve_urdf() re-pointed at the sibling
#   reBotArm_control_py URDF). Multi-seed IK + coal collision for --IK.
#   reBot-DevArm-Grasp/scripts/checks/rs_kin_offline_check.py — restored-package
#   check: same URDF/limits/FK as ArmPlanner, taught-config recovery via
#   solve_ik_candidates, collision pairs + MISSING_GEOMETRY audit.
#   reBot-DevArm-Grasp/utils/ik_candidates.py — ArmPlanner for --IK:
#   wrap_j6 single-seed ik() + ik_all() multi-seed (deterministic extra
#   seeds, clamped-seed record, 2-deg dedup, sv_min/margin per candidate),
#   lazy CollisionModel + per-segment scene rules (COL_BLOCK_MODE),
#   check_collision_traj sampling wired into verify()/cart_segment.
#   + joint_staging (j1_first): staged_joint_segment splits home<->demo/
#   raised into J1-only + J2..J6 min-jerk stages sharing an at-rest
#   junction; the J1 stage keeps the WHOLE-segment duration so J1's
#   vel/acc profile is identical to unstaged (clean tremor A/B);
#   _reverse_stage_marks; stage indices recorded in segs["_stages"].
#   + approach_method joint_if_straight: cart_segment(prefer_joint) tries
#   the existing line-hugging joint min-jerk before CLIK; default cartesian
#   leaves every trajectory byte-identical. approach records joint_travel_deg
#   and approach_vs_radial_deg (report only, no score change).
#   + TemplateSweepSource sweep is configured per template. collapse_templates
#   keeps one scored record per template name (lowest tag ScorePolicy);
#   every variant's score stays on the record. branch_tol_deg is unchanged.
#   + measure_block_frame(center_source=top_surface|ordinary): default
#   top_surface is the top-band min-area-rect (pre-switch centre/axes/
#   trajectories). ordinary uses T @ grasp.position for xy only; height,
#   sweep, scoring, approach_method, friction_ff unchanged. Both centres
#   stored on the frame. grasp.position None falls back to top_surface.
#   + 2026-11-16 split: implementation moved verbatim into
#   utils/ik_geometry.py + utils/arm_planner.py + utils/ik_plan.py;
#   this file is now a re-export facade (all ikc.* / from-import callers
#   unchanged, incl. private names and ikc.asdict).
#   reBot-DevArm-Grasp/utils/ik_geometry.py — templates, load_templates,
#   measure_block_frame, FingerGeom, compose_grasp_pose (from
#   ik_candidates.py geometry section).
#   reBot-DevArm-Grasp/utils/arm_planner.py — MotionLimits, ArmPlanner,
#   trajectory helpers (from ik_candidates.py planner section).
#   reBot-DevArm-Grasp/utils/ik_plan.py — PlanParams/ScorePolicy scoring,
#   candidate sources, plan_candidate/plan_group/plan_all (from
#   ik_candidates.py planning section).
#   reBot-DevArm-Grasp/scripts/checks/ik_orient_offline_check.py — sweep replay of
#   20261112-145218 / 144139 / 140755: feasible counts, chosen variant,
#   branch_tol-only rejects.
#   reBot-DevArm-Grasp/scripts/checks/ik_approach_offline_check.py — cartesian
#   byte-identity plus joint_if_straight line_tol/verify on
#   Log/ik/20261112-140755 and 20261112-123635.
#   reBot-DevArm-Grasp/scripts/checks/ik_multi_offline_check.py — ik_all replay on
#   all Log/ik block_frames: ik() solution always present, dedup spacing,
#   out-of-limit seed clamped+recorded, demo parity.
#   reBot-DevArm-Grasp/scripts/checks/ik_collision_offline_check.py — synthetic
#   table/block/finger-wrap cases + full Log/ik replay: executed candidates
#   stay feasible, flips only via 'collision:' reasons, per-segment stats.
#   reBot-DevArm-Grasp/utils/ik_session.py — also: ranked UI (top-9 list,
#   Enter=rank1, demo_top_n), _execute reproduces the demonstrated variant
#   via candidate_by_key + demonstrated-branch re-solve (2-deg gate kept),
#   schema ik_attempt/v1 records (chosen/outcome/retry_of), empty-grasp
#   retry payload {retry, failed_variants, log_dir}.
#   + joint_staging execution: _run_sequence expands stage marks into
#   name/j1 + name/arm sub-segments sharing the junction row (0.5 deg
#   start check passes, retreat pieces split on the junction so every
#   retimed piece is rest->rest); _execute stages to_raised + to_ready.
#   reBot-DevArm-Grasp/scripts/main.py — --IK retry loop: contact=False →
#   new snapshot/detect/plane correction via the same G-path helpers,
#   failed_variants + retry_of threaded, max_retries cap, e-stop clears.
#   reBot-DevArm-Grasp/scripts/checks/ik_sweep_offline_check.py — CandidateSource
#   baseline vs stored info.json candidates, sweep expansion counts,
#   variant_key uniqueness + reproduction.
#   reBot-DevArm-Grasp/scripts/checks/ik_score_offline_check.py — hand-verified
#   five-term score (tag GraspPolicy weights), determinism, timing,
#   failed_variants penalize/exclude.
#   reBot-DevArm-Grasp/scripts/checks/ik_session_rank_offline_check.py — fake
#   cam/ctrl/gripper + InstantRunner: Enter/digit rank selection, _execute
#   reproduction <=2deg, corrupted-branch refusal, Esc, demo_top_n,
#   empty-grasp retry contract (penalised rank-1 switch, retry_of link).
#   reBot-DevArm-Grasp/scripts/analysis/ik_dataset_export.py — Log/ik -> per-candidate
#   jsonl (legacy schema=null compatible) + per-template summary.
#   reBot-DevArm-Grasp/scripts/checks/ik_dataset_offline_check.py — export on the
#   14 legacy logs plus a real fake-session v1 record.
#   reBot-DevArm-Grasp/scripts/checks/ik_offline_check.py — load_log also reads
#   Log/ik (optional tcp_rotation_cam); --center-source; --derive prints
#   yaml-vs-measured offsets; --replay-derived applies them in memory.
#   reBot-DevArm-Grasp/scripts/analysis/ik_center_compare.py — Log/ik + taught
#   Log/stop: top-surface vs ordinary-G centres, executed TCP split into
#   centre-diff / template-offset / heading. Writes Log/ik/center_compare.json.
#   reBot-DevArm-Grasp/scripts/checks/ik_center_source_offline_check.py — default
#   plan_all identity, ordinary centre 1e-9, None-position fallback,
#   bogus config rejected.
#   reBot-DevArm-Grasp/utils/ik_session.py — build_planner reads
#   ik_candidates.center_source (default top_surface, same raise style as
#   approach_method); [IK] block centre line prints source + dxy(top-ord).
#   + --log gates the Log/ik image dumps (snapshot/depth_mm/mask.png,
#   candidates.jpg) on gd._trace.enabled; info.json + motion_trace.npz
#   gating unchanged.
#   reBot-DevArm-Grasp/scripts/analysis/z_track_stats.py — reads non-teach Log/stop
#   logs, calculates median/P90/min tracking.err_xyz_mm[2] for z_track_tol_m.
#   reBot-DevArm-Grasp/scripts/checks/free_j1_offline_check.py — mock-motor verification
#   for --free-j1: J2-J6 rigid gains, zero enable/disable, G wait, timeout,
#   FK ready parity, near-limit rejection.
#   reBot-DevArm-Grasp/scripts/checks/reach_safety_offline_check.py — offline verification
#   for reach safety: J1 needed sign, J1 limits filtering, 0.45m max reach limit,
#   plan_safe_duration velocity bounding, and legacy select_grasp_within_reach compatibility.
#   + 2026-11-14 far reach: split-cap cases (0.70 selection / 0.45 fallback),
#   0.68m fallback-denied reject at the 40deg cap vs solvable at 60deg, and
#   max_reach_m=0 unlimited; + test_reach_limit_resolution covering the
#   config-reading layer (resolve_reach_limits, R1).
#   reBot-DevArm-Grasp/scripts/analysis/reach_tilt_sweep.py — pure-offline reach x
#   azimuth x tilt-cap feasibility table for steepest (single-seed execution
#   chain, fallback='reject'); regenerates the numbers quoted in
#   config/default.yaml's max_reach_m comment. No hardware/camera/UDP.
#   + --seed reobserve uses the per-object observe_pose_for IK as the seed
#   (runtime truth: the chain seeds on measured joints at the reobserve
#   pose); adds the 0.62/0.64/0.66 margin-probe rows (R2).
#   reBot-DevArm-Grasp/scripts/calib/table_span_measure.py — tabletop J1 L/R boundary
#   measurement reusing --free-j1 TeachLock(always_follow=True) + Log/table_span/*.json output.
#   reBot-DevArm-Grasp/scripts/checks/table_span_offline_check.py — mock-motor verification
#   for tabletop span measurement, startup table_span/ready_pose warnings, and --IK template J1 check.
#   reBot-DevArm-Grasp/scripts/checks/j1_flip_offline_check.py — Pinocchio URDF verification
#   for J1 +-160.4 deg deadzone, backward ("反手") infeasibility (J4/J5 +-90 deg), and front 25/25 reachability.
#   reBot-DevArm-Grasp/utils/base_frame_grasp.py (extended) — get_ik_motion_cfg,
#   get_end_margin_deg, get_branch_tol_deg, evaluate_table_span_j1, check_workspace_startup, check_ik_templates_j1.
#   + resolve_reach_limits (R1): one resolver for the max_reach_m /
#   fallback_max_reach_m config pair so an unlimited selection can no
#   longer silently make the camera_ray fallback unlimited.
#   docs/J1可达范围.md — documentation of J1 +-160.4 deg limit, ~40 deg deadzone, backward analysis, base rotation checklist.
#
# 2026-11-14 safe-rest rewrite (Q 退出不在半空断电):
#   reBot-DevArm-Grasp/utils/safe_exit.py — rewritten: safe_exit() now
#   descends the MEASURED path (home → reversed(points) → rest from
#   robot.lift_path) through SetpointStream (exit thread never writes
#   _q_target while a stream exists, never SDO/request_feedback), verifies
#   folded+supported+still over rest_settle.window_s, then fades MIT
#   gains to 0 over FADE_S and disconnects exactly once. Any failure or
#   confirm_before_poweroff → _wait_operator_poweroff (rigid hold +
#   operator Enter; single Ctrl-C ignored, double Ctrl-C returns 'held').
#   Deleted: _ensure_controller_safe_home/wrapped_safe_home/_j1_pre_rotate/
#   _generate_j1_pre_rotate_traj and the 50 Hz direct-write loop.
#   reBot-DevArm-Grasp/utils/lift_path.py — port of
#   backup/pre-purge-20261107 src/rebot_rs/route_latch.py + safety.py
#   (rest_is_folded, landed_supported, TEACH_REST_ZERO_RAD,
#   LIFT_REST_TOL_JOINT1_RAD, segment_duration, dedupe_poses, FADE_S,
#   smooth); SystemExit → ValueError.
#   + 2026-11-14 round 2: segment_duration peak factor 1.5 → 1.875
#   (the real profile is quintic min-jerk, not smoothstep — peak speed was
#   understated 25%); + plan_fold_descent continuous corridor replay.
#   + 2026-11-15 round 3: scurve_time_scale/_scurve_params/_scurve_phases/
#   _scurve_eval — jerk-limited S-curve with cruise (7-phase, rest→rest);
#   _arc_dev_deg arc-length-param deviation metric; plan_fold_descent
#   returns (trajectory, max_dev_deg) and takes profile/jerk kwargs.
#   reBot-DevArm-Grasp/scripts/calib/sdo_latency_probe.py — read-only operator
#   probe: per-joint SDO 0x7019 round-trip p50/p99/max + SDO-vs-MIT pos
#   delta; never enables motors or sends MIT frames.
#   reBot-DevArm-Grasp/scripts/checks/safe_rest_offline_check.py — fake-arm 29
#   scenarios covering every failure mode (missing snapshot, stream
#   replaced, tracking error, teach owns arm, mid-move e-stop, single
#   Ctrl-C, still_deg null, >30 deg blind reject, status_code, deep-check
#   SDO fail, _move_ready failure, unexpected exception → operator hold,
#   legs-mode + continuous-verify fallback, ready→home clearance unit)
#   + verified fade/single-disconnect/no-SDO/stream-ownership
#   + round-3: non-folded Enter r/h policy + opt-in fade, keep_j1 range
#   gate (null/out/in), e-stop at operator prompt, e-stop mid-fade gain
#   restore, measured-vs-commanded pre-home gate, deviation metric +
#   fold_max_dev_deg legs fallback, S-curve limits/duration/bit-identical
#   default, 4× e-stop retrace-before-prompt ordering.
#   reBot-DevArm-Grasp/utils/teach_lock.py — + set_deep_check_fn/
#   set_deep_check_period so grasp_driver wires robot.deep_check
#   (timeout_ms/period_ticks, null = off) without the 1000 ms motor default.
#   reBot-DevArm-Grasp/utils/estop.py — dropped the _rest_joints_rad
#   default-target wiring (back to upstream safe_home() semantics; the
#   exit path owns homing now).
#   + 2026-11-15 round 3: _time_segment gained profile="minjerk"|"scurve"
#   + jerk kwargs — default output bit-identical (golden
#   scripts/estop_retrace_golden.npz regression); scurve non-convergence
#   falls back to min-jerk internally.
#   reBot-DevArm-Grasp/config/default.yaml — robot.rest_joints_deg removed;
#   robot.lift_path + rest_settle (max_vel/window/still_deg=null/
#   confirm_before_poweroff) + deep_check (timeout_ms/period_ticks=null).
#   reBot-DevArm-Grasp/scripts/{grasp,set,verify_handeye,tcp_touch_calib,
#   tcp_touch_marker,table_span_measure}.py — GraspDriver call sites get
#   deep_check_config; finally blocks already funnel through safe_exit().
#   reBot-DevArm-Grasp/drivers/robot/grasp_driver.py — deep_check_config
#   ctor arg → attach_teach_lock passes timeout_ms/period_ticks.
#   reBot-DevArm-Grasp/scripts/main.py — robot.rest_joints_deg wiring
#   removed; _create_free_j1_teach_lock passes deep_check period_ticks.
#   tests/test_j1_always_free.py — MockGraspDriver ctrl-bound feedback
#   echo; property 4 re-anchored on the measured rest (no rest_joints_deg).
#   reBot-DevArm-Grasp/utils/grasp_flow.py — grasp execution helpers moved
#   verbatim from scripts/main.py (retry/servo/close/retreat/render/report);
#   _wait_motion proxy keeps scripts.main._wait_motion patches working.
#   + 2026-11-21 smooth descend: parse_descend_min_duration_s /
#   parse_descend_ease_out_alpha / parse_settle_s (null -> None/0.0 legacy,
#   illegal -> ValueError); descend_nominal_s gained an optional floor;
#   _wait_settle e-stop-aware dwell (<=30 ms poll steps, <=0 no-op);
#   _attempt_close/_execute_grasp/_retry_grasp forward
#   descend_min_duration_s/descend_ease_out_alpha/descend_settle_s,
#   _execute_grasp adds the pregrasp_settle_s dwell only when no
#   pregrasp_adjust_hook is mounted; _attempt_close shrinks
#   plan_safe_duration's max_joint_vel by ease_out_peak_ratio and arms
#   grasp_driver.arm_next_ease_out one-shot before move_to_traj (retracted
#   on failure/exception so it cannot leak into the retreat leg).
#   + 2026-11-20 per-joint velocity: get_max_joint_vel returns float |
#   np.ndarray — null keeps the uniform fallback (now resolved via
#   grasp_pipeline.grasp.ik_candidates.motion first, legacy top-level
#   ik_candidates.motion still honoured, default 0.9); a length-6 positive
#   array returns a per-joint cap; anything else raises ValueError at
#   startup. _execute_grasp/_attempt_close annotations widened only.
#   + 2026-11-18: _reobserve_public() — JSON-safe view of the _reobserve
#   record for stop_record/info.json (drops GraspPose/Results/raw frames,
#   keeps a compact best summary; live record untouched). _to_jsonable
#   falls back to str() for unknown objects so info.json never crashes.
#   + 2026-11-18 J1-lead: _j1_lead / _move_ready_g / parse_j1lead_config.
#   J1-only min-jerk pre-position (safe_exit _minjerk_traj/_run_path/
#   _make_watchdog/_exit_clearance_planner/_home_leg_clearance + estop
#   verify_traj) before the ordinary-G pregrasp move_to_traj and the three
#   return-ready sites (_execute_grasp success, _retry_grasp, _retreat_to_
#   ready). Descend / startup-rest / exit / teach _move_ready callers are
#   untouched; every failure falls back to the unchanged move_to_traj.
#   + 2026-11-22 UI keepalive: _trace_mark notifies
#   _safe_exit_mod._ui_stage_hook(seg) BEFORE the trace-None check so the
#   [G: stage] overlay also updates without --log; _wait_settle pumps
#   _ui_pump_hook inside its 30 ms e-stop poll.
#   reBot-DevArm-Grasp/utils/teach_flow.py — teach/J1-free/--stop helpers
#   moved verbatim from scripts/main.py; imports 5 names from grasp_flow.
#   reBot-DevArm-Grasp/scripts/checks/j1_lead_replay_offline_check.py — npz replay
#   of gen5/gen9/gen11: original vs J1-lead J1 avg/peak speed, residual J1
#   excursion inside the following move_to_traj (real IK+CLIK), added time.
#   tests/test_j1_lead.py — fake-controller + real-RS-URDF suite: disabled
#   no-op, below-threshold skip, only-J1/speed/verify_traj/goal-endpoint,
#   IK/clearance/abort fallback, <1 deg residual, _move_ready_g delegation,
#   _execute_grasp call-sequence identity.
#   + 2026-11-19 J1-lead step 2 (planning-side decoupling):
#   _reobserve gains j1lead kwarg (None under --stop) and runs _j1_lead
#   before its move_to_traj; _execute_grasp recomputes plan_safe_duration
#   (_pre_dur closure) from the post-lead start when the lead ran;
#   _move_ready_g becomes _move_ready_staged — leg 1 folds J2..J6 with J1
#   locked at qa[0], leg 2 rotates J1 alone at j1_vel_rad_s, both under
#   verify_traj + _home_leg_clearance + the shared watchdog, falling back
#   to the Cartesian _move_ready on any validation/IK/planner/abort
#   failure and marking es.mark_rest(controller._q_target) on success.
#   + 2026-11-19 J1-lead step 3 (reobserve->pregrasp coordination):
#   _reobserve sets record["moved_to_observe"] once the observe
#   move_to_traj completes; _execute_grasp gains pregrasp_j1lead
#   (default True = every other caller unchanged) — False skips only the
#   pregrasp-leg _j1_lead so J1 rides the Cartesian leg with J5/J6;
#   return_ready's staged legs and the dur recompute are untouched.
#   + 2026-11-20 to_pregrasp speed: parse_to_pregrasp_lin_vel_m_s /
#   to_pregrasp_nominal_s / TO_PREGRASP_NOMINAL_S mirroring the
#   descend_lin_vel_m_s pattern. _execute_grasp._pre_dur() nominal_s
#   from to_pregrasp_nominal_s instead of hardcoded 2.0.
#   tests/test_j1_lead.py — + reobserve->grasp sequence (observe lead
#   fires, pregrasp lead skipped, staged return still runs) vs the
#   ready->pregrasp default (lead + recompute + staged return), plus the
#   observe-IK-failure negative (no flag -> lead stays).
#   reBot-DevArm-Grasp/scripts/checks/j1_stick_replay_offline_check.py — replay
#   J1 stick-slip on the 20261119-124910 trace: mark-indexed segments
#   (seg0=fast, seg4/6/10 slow), Stribeck + kd-lag lumped model, fs_phys/I
#   inputs + --fit, baseline reproduction gate, "ff off" vs "current fc"
#   comparison table.
#   + 2026-11-19 descend stick-slip: --dur re-times the recorded command
#   via warp_command (planning-side lever 1, descend 1.5s -> 0.9/0.8/0.7s),
#   --fs-scenarios prints the re-timed matrix per physical-stiction case,
#   --gate-seg overrides the baseline gate.
#   + 2026-11-20 cleanup: the falsified closed-loop integral tau_i
#   experiment removed (simulate() taui branch, d_ti, the --ki/--accum/
#   --ramp/--cap/--v-slip/--decay-ms/--nslip parameter grid and the "+ ti"
#   matrix rows) — reactive integral worsens/keeps stick-slip; do not
#   re-add. The friction_ff() replica lost the legacy assist params with it.
#
# 2026-11-18 gripper contact detection (post-review revision):
#   reBot-DevArm-Grasp/utils/gripper_contact.py — CLOSING contact
#   estimator, pure math no motor I/O (teach_lock contract). Freshness is
#   detected by the estimator itself (exact-repeat pos = not a sample; the
#   driver's st-is-None flag is only a hint), since the motorbridge API
#   has no feedback age. Speed = horizon displacement |Δpos|/Δt over ~100ms
#   of fresh samples — never firmware vel (rebotarm.py mechVel note) and
#   never a regression window that pretends repeated samples are
#   independent. Verdict = v_H < max(v_floor, drop_ratio*v_free) sustained
#   confirm_s of FRESH time within eps_pos of the quiet anchor; v_free is
#   the running median of free-motion samples only. Arming is velocity-
#   based (replaces the 0.30 rad moved gate -> wide objects covered) +
#   transient blanking. Three verdicts: "contact" (once per reset),
#   "unknown" (once per bit-frozen episode, AGENTS §4 dead feedback can
#   never fake a stall), None. torq is recorded-only until real data shows
#   it separates (torq_ratio diagnostic). Reuses teach_lock FROZEN_S.
#   reBot-DevArm-Grasp/scripts/checks/gripper_contact_offline_check.py — old-rule
#   replica vs estimator confusion table on 13 synthetic scenarios (code
#   correctness only), Layer-0 measurement (repeat ratio / quant step /
#   update rate / free-speed baseline), --npz motion_trace replay, --csv
#   labeled-trace replay + --sweep drop_ratio x confirm_s grid for the
#   real-data calibration pass that must precede mode:"on".
#   tests/test_gripper_contact.py — synthetic code-correctness suite.
#   tests/test_gripper_safety.py — extended _driver() (contact_mode /
#   contact_est / _gripper_state_fresh / 3-tuple _meas) + mode on/off/
#   shadow/frozen/exception/reset coverage.
#
# 2026-11 attitude_select (SWE task v3, multi-attitude scored G flow):
#   reBot-DevArm-Grasp/utils/attitude_candidates.py — NEW: attitude_select
#   config parse (mode legacy|scored, ValueError on illegal scored fields),
#   AttitudeCandidate pool from three sources (steepest enumeration via
#   base_frame_grasp._iter_steepest_poses, ik_geometry.load_templates +
#   ik_plan.TemplateSweepSource + compose_grasp_pose, yaml param_sweep
#   grid), execution-equivalent validation (pregrasp/grasp/midpoint IK on
#   the _ik_chain_for_plan seeds + plan_safe_duration 20-pt sampling both
#   legs + ik_margin_deg inside make_controller_ik_check + finger
#   half-thickness / grip-height gates), 7-term scoring mapped onto
#   ik_plan.ScorePolicy (new w_tilt_pref/w_wrist_twist/w_clear_pen default
#   0 so --IK output is bit-identical), failed_variant penalize/exclude,
#   family gates (servo_allowed / lift_after_grasp).
#   + 2026-11-20 per-joint velocity: AttitudeContext.max_joint_vel,
#   _ctx_from_legacy_info and select_attitude_grasp accept float |
#   np.ndarray — the old float() cast would TypeError a 6-vector, so the
#   value now passes through (ndarray copied) into plan_safe_duration's
#   20-pt leg sampling.
#   reBot-DevArm-Grasp/scripts/checks/attitude_feasibility_offline_check.py — NEW:
#   S0 study, reach x azimuth x block-orientation grid, per-source
#   feasibility + dead-stage histogram + preset winner-family distribution
#   (--seed ready|reobserve, --jobs, JSON report beside the script).
#   tests/test_attitude_select.py — scored==legacy regression, lateral
#   selection under negative tilt_pref, arbitrary template names, param
#   sweep on/off, fht-null gate, grip-height band, all-fail info, joint
#   margin + 20-pt path re-check, post-grasp straight lift / held_out,
#   servo gate helpers.
#   Extended local files (already documented above, not upstream-tracked):
#   utils/base_frame_grasp.py (_solve_steepest -> _iter_steepest_poses +
#   _poses_for_rotation extraction, enumeration order bit-identical),
#   utils/ik_plan.py (ScorePolicy +3 zero-default weights, score_total .get),
#   utils/ik_geometry.py (IKTemplate.tcp_height_frac), utils/grasp_flow.py
#   (_ik_chain_for_plan margin kwarg, _execute_grasp post_grasp_lift).
#   Upstream-tracked files changed (both already in ALLOWED_LOCAL_MODS):
#   scripts/main.py + config/default.yaml (see their comment entries).
#   + 2026-11-18 --side (GRASP_SIDE_FLAG_SWE): apply_side_preset(grasp_cfg,
#   bias=) — in-memory-only override to mode=scored + presets.prefer_side
#   for the --side CLI flag; --side-bias [0,5] amplifies tilt_pref only;
#   §2 startup gates exit-2 before hardware init; utils/side_gates.py
#   SideGateEnv + per-sample gates + side_confirm_prompt.
#   + 2026-11-19 --side round 2: side_gates._branch_gate exempts J1 —
#   the taught-vs-solved check now covers J2..J6 only (J1 tracks object
#   azimuth, not the elbow/wrist branch; check_ik_templates_j1 already
#   warns on azimuth mismatch). Dead reason keeps the exempt J1 delta.
#
# 2026-11-20 per-joint velocity + YOLO CUDA + still_deg:
#   tests/test_per_joint_vel_limit.py — scalar 0.9 vs [0.9]*6 bitwise
#   parity, wrist-dominated leg ~3.0 s -> ~1.8 s under [0.9,0.9,0.9,
#   1.5,1.5,1.5], big-arm-dominated leg unchanged, select_attitude_grasp
#   ndarray passthrough (no float() TypeError), illegal-input ValueError
#   sweep, default.yaml regression (yolo cuda:0 / still_deg 0.5 /
#   confirm_before_poweroff true / per-joint limits).
#
# 2026-11-21 --side lateral-grasp task book (three gated phases):
#   Phase 1 motion feel: utils/smooth_motion.py plan_safe_duration_joint
#   (joint-space twin of plan_safe_duration — duration from max joint
#   displacement via the exact min-jerk 1.875 peak-vel / 5.774 peak-acc
#   factors plus an acceleration floor);
#   utils/grasp_flow.py _pregrasp_ptp (opt-in observe->pregrasp joint
#   min-jerk leg: measured-joints IK seed -> ArmPlanner.joint_segment ->
#   per-joint vel caps -> estop.verify_traj -> _home_leg_clearance ->
#   _make_watchdog + _run_path; ANY failure returns False so the caller
#   falls back to the unchanged Cartesian move_to_traj; e-stop aborts
#   still propagate); _execute_grasp pregrasp_joint_ptp +
#   pregrasp_j1lead stays True under --side (side pregrasp J1 offset
#   8-27 deg) while ordinary G skips the second lead after reobserve.
#   tests/offline_check_side_ptp.py — 8 tests: joint-monotone PTP vs the
#   same leg's Cartesian duration (2.78 s vs 5.1 s), per-joint peak caps
#   (J6 1.50 rad/s at cap), verify/clearance/watchdog fallbacks, J1-lead
#   residual ~0 deg, 20261121 trace replay (ease_out off -> no zero-speed
#   plateau, peak <=0.9 rad/s).
#   Phase 2 candidates: utils/base_frame_grasp.py _poses_for_rotation
#   gains finger_half_thickness_m (default 0.008) — the fingertip floor
#   adds t/2*|tool_z[2]| on top of fingertip_beyond_tcp*|tool_x[2]|
#   (tilt 70 used to lose ~7.5 mm); threaded through
#   _iter_steepest_poses / _solve_steepest / build_base_frame_grasp.
#   utils/attitude_candidates.py — _fht_m resolver feeds the new arg in
#   both candidate iterators; WEIGHT_KEYS + compute_terms +
#   _print_attitude_report gain radial_align (dot of approach tool_x XY
#   and base->object radial XY, raw [-1,1]; degenerate ctx.target /
#   near-vertical approach -> 0). utils/ik_plan.py —
#   ScorePolicy.w_radial_align default 0 + score_total .get term (--IK
#   scoring bit-identical).
#   scripts/analysis/offline_candidate_check.py — NEW: single-cell / --random-N
#   candidate check on the runtime chain (yaml param_sweep, validate_pool,
#   optional --side gates); --tilt asserts each listed tilt keeps >=1
#   feasible --source candidate; exit code is the assertion.
#   scripts/checks/attitude_feasibility_offline_check.py — PRESETS dicts carry
#   radial_align (prefer_side -0.25).
#   scripts/checks/estop_offline_check.py — w_side gains radial_align -0.25.
#   tests/test_poses_for_rotation.py — T2-A numeric floor (tilt70
#   ~9.2mm vs old ~1.7mm; tilt0 unchanged) + propagation.
#   tests/test_radial_scoring.py — T2-D: dot extremes, prefer_side
#   aligned-beats-tangential by 0.25, zero-weight bit-identity, yaml
#   preset parse.
#   tests updated: test_attitude_select (weights 9-key + equal-fht
#   legacy/scored comparison), test_side_flag + test_per_joint_vel_limit
#   (9-key dicts), test_base_frame_grasp (replay skips side-capture
#   info.json without 'tracking'), test_smooth_descend (yaml regression
#   -> alpha 0.0 / min 0.95).
#
# 2026-11-22 smooth preview + G anti-freeze (T1..T4 task book):
#   tests/test_preview_smooth.py — T1 single .cpu()/cv2.resize + bit-
#   identical mask/rect/position vs the old float32 path; T2 cached-arm-q
#   zero get_positions / zero main-thread poll_feedback_once (+ None-
#   snapshot fallback, never 0.0); T3 _LiveInferWorker latest-slot drop,
#   quiesce parks in-flight-then-silent / resume re-arms / close joins;
#   T4 _trace_mark stage hook, _wait_motion/_watched/_stream_path/
#   _wait_settle pumps (no-op-sleep safe), no-hook byte-identity,
#   _MotionUIKeepalive dirty render + 12.5 Hz throttle + scripted-waitKey
#   gate.
#
# 2026-11-22-05 --side S6 显式居中对正 task book (T1..T5, 除上游登记的两件
#   外全部为本机自写文件):
#   reBot-DevArm-Grasp/utils/visual_servo.py — ServoConfig.oneshot_align_move
#   （默认 False + 严格 bool 校验，旧零移动契约逐位不变）；ServoContext
#   增 jaw_is_full_open / on_annotated_frame；ServoResult 增 pre_moved；
#   ServoLogger.summary_dict 补 applied/pre_moved/live_table_z_m；
#   save_annotated 返回渲染 vis + finger_gap_px 指尖点与青色中线
#   （enabled=False 仍构造 vis 仅跳过落盘）；plane2d 分支经
#   _measure_plane2d 直测（finger_gap_px 像素中线消基座静差，非全开/
#   未标定回退基座差值）；"超 oneshot_limit_m 先走一半、确认帧补剩余"
#   显式 pregrasp 对正（单步 ≤18mm，累计 ≤cumulative_limit_m，
#   pregrasp_move_refused 时偏移转交 S7，pre_moved 语义见 ServoResult）。
#   reBot-DevArm-Grasp/utils/grasp_flow.py — _execute_grasp 增
#   pregrasp_moved_fn（servo 物理移动 pregrasp 时 shift_pre 同步平移
#   pre6d/grasp6d，joint-PTP 推入保持纯 tool_x 直线）。
#   reBot-DevArm-Grasp/utils/attitude_candidates.py — param_sweep 增
#   fallback_heading_offset_deg（_range_spec 解析，None 缺省逐位不变）；
#   iter_param_candidates 增 heads_override/axes_override/start_order；
#   select_attitude_grasp 主池校验后无非 top short 可行解时按 ±heading
#   兜底追加 short 池（att_info["heading_fallback_used"]）。
#   tools/check_env.py — hw 组增 'estop evdev (Ctrl+Space)' 只读自检
#   （复用 _keyboard_event_nodes + os.access R_OK，warn 不改退出码）。
#   tests/test_oneshot_servo.py — OneshotExplicitAlignAndFingerGapTests
#   （中线直测消静差/≤18mm 单步对正+确认帧/>18mm 半步+残余补齐/
#   _execute_grasp pre_moved 契约/summary_dict 字段）+ gate-math
#   与 default.yaml 断言同步。
#   tests/test_attitude_select.py / test_side_flag.py — heading 0 锁 +
#   ±15° 兜底解析与选择契约、--side evdev 启动门禁 exit 2 契约。
#
# 2026-11-22-06 --side 近距微调与分段运动抗抖丝滑优化 Phase 1:
#   reBot-DevArm-Grasp/utils/visual_servo.py — T1 measure_object_base
#   top_surface 分支改读 meas["z_top"]（兼容旧 "z"），iter_1/iter_2
#   确认帧 target_cur 仅平移 XY 保留原始顶面 Z（修 cum[2] 自抵消双走 Z）；
#   T2 ServoConfig.oneshot_drain_frames（默认 0 兼容相等断言）+
#   _grab_fresh_frame 排空缓存帧 + record_iter 增
#   frame_mono_s/drained_frames/settle_s/settle_ptp_deg 可选字段；
#   T3 ServoContext.wait_still 回调 + _dwell_oneshot（缺省回退
#   sleep+estop_check 逐位不变）；T4 oneshot_confirm_threshold_m
#   （默认 5mm，仅 split_pending=False 时替代 3mm 死区）。
#   reBot-DevArm-Grasp/utils/grasp_flow.py — T3 _wait_arm_still：复用
#   safe_exit._arm_snaps 缓存快照（零 CAN 帧）+ 80ms 滑窗 6 轴位置极差
#   <=still_deg 判停稳，min_dwell 下限 + max_wait 封顶，假驱动回退
#   _wait_settle；_attempt_close/_execute_grasp 两处 settle 升级
#   （s==0 保持零等待）；T6 _pregrasp_ptp 增 max_joint_jerk 可选参
#   （五次曲线 60*|dq|/T^3 边界急动度下限，只延长不缩短，None=旧行为）。
#   reBot-DevArm-Grasp/drivers/robot/grasp_driver.py — T5 overshoot
#   latch（见上方登记注释）。
#   reBot-DevArm-Grasp/scripts/main.py — wait_still 挂载 +
#   max_joint_jerk 透传（见上方登记注释）。
#   tests/test_oneshot_servo.py — 新增 T1..T4/T6 断言；
#   reference/reBot-DevArm-Grasp/scripts/checks/friction_ff_offline_check.py —
#   新增 T5 latch 断言（既有断言零改动）。
#   2026-11-23-06 全局相机借桥标定 + 盲区 J1 寻物接力：
#   reBot-DevArm-Grasp/utils/global_cam_bridge.py — 便携 UVC 全局相机桥：
#   GlobalCamera/find_insta 移植自
#   backup/pre-purge-20261107:scripts/rs_three_view.py（CAP_V4L2 MJPG
#   1920x1080@30 BUFFERSIZE=1 最新帧槽，0 GPU）；双模内参
#   load_or_estimate_global_intrinsics（intrinsics.npz 或 Linear HFOV
#   估算）；detect_marker_global 只读复用 calibration/aruco_pose.py
#   ArUcoDetector（fisheye 先 cv2.fisheye.undistortPoints 再进同一
#   solvePnP）；solve_bridge_extrinsics 多帧共视解
#   T_marker2base @ inv(T_marker2global)（帧间极差/纸板倾角
#   ValueError 拒存）；ray_plane_xy_base 单目射线交水平面；
#   select_global_lookat_target 复用 j1_needed_rad/
#   j1_reach_margin_rad（J1=-atan2(y,x) 符号契约）做盲区选优——
#   全局像素只出 J1 转向角，永不直下爪。
#   reBot-DevArm-Grasp/utils/grasp_flow.py — T2 rotate_j1_to_rad：
#   _j1_lead 运动尾段（差值门槛→五次曲线→jerk 下限→verify_traj→
#   home-leg 间隙→watchdog→_run_path）无损抽为公开函数，_j1_lead
#   仅解 IK 取 q1_goal 后委托——关闭时轨迹逐位一致。
#   reBot-DevArm-Grasp/scripts/calib/calibrate_global_bridge.py — 放纸一键
#   标定入口：双窗实时预览（腕部+全局 ArUco 框），[READY TO BRIDGE]
#   后 Enter/Space/B 连采解算落盘 bridge_extrinsics.npz；支持实机
#   FK（含 --move-ready）/ --use-ready-pose 免上电理论位姿（可选
#   --j1-deg 绕基座 Z 旋转），上电退出走 wait_teach_handover+safe_exit。
#   reBot-DevArm-Grasp/scripts/calib/calibrate_global_intrinsics.py — 可选
#   棋盘格内参精标（SPACE 采图>=15 张，C 解算 rms 落盘
#   intrinsics.npz 含 K/D/distortion_model/image_size/rms_px），
#   pinhole|fisheye；不跑也能开箱即用（Linear HFOV 估算）。
#   tests/test_global_cam_bridge.py — 合成几何闭环零硬件：pinhole+
#   fisheye 借桥外参真值还原（<1mm/<0.1°）、倾斜 25°/抖动 12mm
#   ValueError 拒存、HFOV 78 真机 vs 86 估算盲区点 J1 误差 <5°、
#   J1 符号/可达域过滤契约、rotate_j1_to_rad 委托与轨迹回归
#   （复用 tests/test_j1_lead.py FakeController）。
#
# 2026-11-24-01 cpp_core 规划选型加速与 500Hz 运动环 C++ 化 task book
#   (T0..T7；除上游登记的 environment.yml 外全部为本机自写文件):
#   reBot-DevArm-Grasp/environment.yml — 增 pybind11==3.1.0 钉版
#   （C++ 扩展编译链依赖；不用 torch 自带 pybind11）。
#   reBot-DevArm-Grasp/scripts/analysis/profile_cpp_candidates.py — T1 基准
#   回放脚本：Log/stop/20261123-* 61 会话 info.json+mask+depth 重建
#   select_attitude_grasp 签名（胜出者/可行域/dead_stage 多重集）、
#   cProfile 归因（solve_ik/plan_safe_duration/geodesic_q_samples/
#   check_points）、Log/trace/*.npz dt>6ms 卡顿对齐 marks、
#   libmotor_abi.so 版本探测；--planner-backend python|cpp|both。
#   docs/profile_cpp_candidates_T1_20261124.json — T1 存档基准
#   （墙钟/cProfile/签名/trace 卡顿/ABI 探测，后续门禁对比锚点）。
#   reBot-DevArm-Grasp/utils/attitude_candidates.py — T2
#   select_attitude_grasp 每次调用作用域内给 ik_check 包
#   (T.tobytes(), q_seed.tobytes()) 记忆缓存，last_reason 透传、
#   _cpp_planner 属性转发，调用结束即弃（61 会话签名逐位一致已验）。
#   reBot-DevArm-Grasp/cpp_core/ — T3 C++ 核：CMakeLists.txt
#   （find_package(pinocchio CONFIG)，-O3 -std=c++20 -fPIC，RPATH
#   指向 rebot env lib，pybind11 版本断言 3.1.0）、
#   include/ik_planner_core.hpp + src/ik_planner_core.cpp
#   （solve_ik/_damped_step_with_active_limits 逐行移植
#   inverse_kinematics.py:110-265；geodesic/densify 移植
#   side_gates.py:86-128；check_points_batch 移植
#   arm_planner.py:248-266 仅常数/平面 table_z；
#   solve_ik_all 移植 arm_planner.py:185-246）、src/bindings.cpp
#   （pybind11，导出 __build_info__：编译器/pybind11/pinocchio/
#   eigen/motor_abi 目标版本）、__init__.py（is_available/
#   resolve_backend/build_planner，cpp 请求缺 .so 上电前报错）。
#   reBot-DevArm-Grasp/utils/cpp_backend.py — 薄 shim 转发
#   cpp_core.{is_available,resolve_backend,build_planner,build_info}。
#   reBot-DevArm-Grasp/utils/base_frame_grasp.py —
#   make_controller_ik_check 增 planner_backend kwarg（cpp 时 check
#   委托 IkPlannerCore.solve_ik_checked 并挂 _cpp_planner/_py_peer；
#   last_reason 语义逐位不变）。
#   reBot-DevArm-Grasp/utils/side_gates.py — geodesic_q_samples/
#   densify/_check_leg_clearance 检测 _cpp_planner 走 C++；
#   _cpp_table_form 探针仅常数/平面 table_z 用 check_points_batch。
#   reBot-DevArm-Grasp/tests/test_cpp_ik_planner_parity.py → 根
#   tests/test_cpp_ik_planner_parity.py — T3/T4 门禁（dq<1e-6、
#   g/rnea<1e-9、61 会话逐位一致、Rev.2.1 速度门禁）。
#   docs/cpp_phase1_nonik_top10.json — Rev.2.1 非 IK 剩余耗时
#   cProfile 前 10 项 + IK 路径独立计时存档。
#   reBot-DevArm-Grasp/cpp_core/include/seqlock_vec.hpp — T5 单写者
#   SeqLock 共享 6 维量：cmd 槽（仅 Python 写，带 epoch）+ state 槽
#   （仅实时线程写）；consume() 按 epoch 变化做 E6 语义。
#   reBot-DevArm-Grasp/utils/rt_state_proxy.py — T5 代理：
#   install_rt_state_proxies 以 __class__ 动态子类安装数据描述符覆盖
#   controller._q_target/_qd_target/_vlim_override 与
#   arm_group._mit_kp/_mit_kd/_pv_vlim（isinstance 不变）；
#   SyncedVec6Proxy 一致快照读/RMW 提交写（Python 侧按通道锁串行）；
#   GraspDriver.start() 在 mode_mit 之前安装。
#   tests/test_rt_state_proxy.py — T5 门禁：E3 五处整体重赋值不脱钩、
#   1 万次多线程写对读 0 撕裂、NaN/Inf 拒写保旧值、自写自读、
#   E6 外部写丢流语义一致。
#   reBot-DevArm-Grasp/cpp_core/include/rt_loop_core.hpp +
#   src/rt_loop_core.cpp — T6 500 Hz C++ 实时环：AbiFnTable 电机槽位
#   抽象（motor_abi.h 函数表）+ MockMotorAbi（同表假电机，含二阶
#   物理模型/丢帧注入）+ PyCallbackMotorSink（对照路径）；
#   RtLoopCore 逐 tick：RtSharedState.consume() → estop/teach 归属
#   （GIL owned 回调）→ 流 eval（E6 外部写丢流、done 清流、cut 柔刹）
#   → MIT/POS_VEL 帧（重力 rnea 前馈、摩擦/惯性补偿、fade 缩放）
#   → 监控（越限/跟踪误差）→ 36 列运动 trace；热路径零分配。
#   reBot-DevArm-Grasp/utils/rt_backend.py — T6/T7 + 20261124-02 hotfix：
#   RtStreamFacade（SetpointStream 兼容，load 保留相同 numpy 预处理，
#   eval 走原生环）+ RtEventBridge（每轮动态读 _estop/_teach_lock 解决
#   post-start 挂载顺序；SPSC 事件队列排空）+ owned_tick_factory。
#   tests/test_rt_loop_core.py — T6 + 20261124-02 离线门禁：MIT/POS_VEL 帧、
#   重力前馈、流 eval/done、E6 丢流、set_hold_fade 同缩 kp/kd/tau 与急停复位、
#   监控越限、丢反馈全分支不走 SDO/0.0（断言 tau!=g(0)）、probe_motor_abi
#   真库加载、GIL 占有期发送不停（20 ms 窗口 ≥9 帧/3 ms 间隔）、owned 回调。
#   reBot-DevArm-Grasp/utils/motion_trace.py — T7 bind_rt()：
#   rt_backend='cpp' 时把 36 列环形缓冲交给原生 RtMotionTrace，
#   mark()/dump() 转发并写入 rt_backend/cb_ms_note 元数据。
#   reBot-DevArm-Grasp/utils/safe_exit.py — T7 + 20261124-02 fade/exit：
#   cpp 模式下只调 set_hold_fade(f)（不动 _mit_kp/_mit_kd 与 send_mit），
#   断电前走 stop_rt_strict() 防 UAF；异常回弹与 finally 都复位 1.0。
#   reBot-DevArm-Grasp/utils/estop.py — 20261124-02：EStop.trigger()/release()
#   直接同步 rt_core.notify_estop() / 清标志，防止异步桥接漏拍。
#   tests/test_rt_integration.py — T7 端到端离线门禁：真
#   smooth_send_loop 经 facade → C++ 环 → MockMotorAbi（插值 MIT 帧）、
#   _stop_send→cut→流收尾、RtEventBridge 排空（es.record 批次、
#   gripper tick、监控 es.trigger、owns/latched 标志推送）。
#   20261124-04 Rev.2（C++ 原生轨迹重构 + Muse 交叉核验）：
#   cpp_core/include/smooth_traj_core.hpp + src/smooth_traj_core.cpp —
#   T1 双引擎 planPhaseSyncPtp（分轴五次、>=5deg 相移、<5deg 极短微调
#   保护、jerk floor、FK 线偏 + densify/checkPointsBatch + 自动回退等时）
#   与 planBlendedLiftReturn（链式播种垂直脱桌 >=50mm + t_arm0/t_j10
#   叠加三合一弧线 + 6mm 漂移/净空门禁）。ik_planner_core.hpp 挂两方法，
#   CMakeLists.txt 收编译，bindings.cpp 导出 + RtLoopConfig friction
#   兼容 axes 6 轴字典与旧扁平 J1 字典。rt_loop_core.hpp/cpp —
#   T2 RtAxisFriction x6 + fric_latched_gen_/fric_latch_t0_ 数组化，
#   axis_friction(j) 尾窗 latch_min_prog/latch_fade_s 线性淡出
#   （fade=0 与旧单拍硬关断逐位等价），断反馈不锁存不合成 0.0。
#   reBot-DevArm-Grasp/utils/smooth_motion.py — T3 SetpointStream.load
#   新增可选 A=（与 V 同给时跳过 np.gradient 直灌）。
#   reBot-DevArm-Grasp/utils/rt_backend.py — T3 RtStreamFacade.load 同上。
#   reBot-DevArm-Grasp/utils/safe_exit.py — T3 _stream_path/_run_path
#   增 V=/A= 透传 stream.load（缺省 None 兼容全部既有调用）。
#   reBot-DevArm-Grasp/utils/visual_servo.py — T4/R1：非折半 step_1 已
#   垫入 adv_vec 后 step_2 ctx.move 恢复始终 +adv_vec（旧 +adv_rem=0
#   物理倒退回 pre6d_land）；adv_rem 仅留死区门控与 land_adv_done 更新。
#   reBot-DevArm-Grasp/utils/grasp_flow.py — T5 parse_side_reobserve_cfg
#   增三开关 _bool 校验 + direct_descend_line_dev_m (0.002,0.005]/null；
#   _controller_cpp_planner_bundle 惰性缓存 IkPlannerCore + 桌面/夹爪
#   几何；_cpp_traj_cfg 组装原生配置；_pregrasp_ptp(phase_sync=) 单次
#   plan_phase_sync_ptp 直灌 (Q,V,A)；_move_ready_blended 单次
#   plan_blended_lift_return 回 dz；_execute_grasp 绑定三开关与
#   pregrasp_land_advanced_fn 的 _push_pre6d 选取；_attempt_close 增
#   direct_descend_line_dev_m 的 >65mm 门槛。
#   reBot-DevArm-Grasp/scripts/checks/smooth_traj_cpp_offline_check.py — T6
#   落盘回放 20261124-162344_exit.npz：5 段 to_pregrasp_ptp 相移规划
#   与 6 段 return_ready 融合回位的逐段时长/粘滑/漂移/净空报告。
#   tests/test_cpp_ik_planner_parity.py +IkPlannerCoreSmoothTrajTests
#   （相移早收/微调防猛抽/线偏自动回退/FD<1e-4/脱桌漂移/不可达 reason）；
#   tests/test_rt_loop_core.py +RtAxisFrictionTests（j2..j6 恒零/扁平
#   J1 字典等价/全 6 轴 C++-Python 对拍<1e-12/尾窗线性淡出/null 抛错）；
#   tests/test_phase4_j1_aim_direct.py +开关默认全关校验 +step_2 非折半
#   adv_vec 不倒退回归。
#
#   20261125-01（scripts/ 三类目录整理，refactor-only）：
#   reBot-DevArm-Grasp/scripts/ 下 58 个自写脚本 git mv 归类——
#   calib/（10：verify_handeye calibrate_global_bridge
#   calibrate_global_intrinsics tcp_touch_calib tcp_touch_marker
#   table_span_measure measure_gripper_limit estop_hotkey cam_gil_probe
#   sdo_latency_probe）、analysis/（12：motion_trace_report teach_report
#   teach_bias_analysis z_track_stats ik_dataset_export ik_center_compare
#   profile_cpp_candidates j1_friction_identify phase4_direct_gate_audit
#   offline_candidate_check ik_reach_sweep reach_tilt_sweep）、
#   checks/（36：全部 *_offline_check.py）；7 个上游锁定文件原位不动
#   （main collect_handeye_eih grasp graspnet_camera_demo
#   object_detection ordinary_grasp_pipeline set）。迁移文件内
#   __file__ 相对根全部加深一层（parents[1]/parent.parent->parents[2]、
#   dirname 三层、q_release parents[3]->[4]）；互引统一
#   scripts.<cat>.<name>。本登记涉及 ALLOWED_LOCAL_MODS 改动 3 处：
#   scripts/collect_handeye_eih.py（main() 内
#   from scripts.calib.verify_handeye import）、scripts/main.py（L21
#   注释 estop_hotkey 新路径）、drivers/robot/grasp_driver.py（L1404
#   measure_gripper_limit 提示文案新路径）。tests/ 6 文件 8 处、
#   scripts/README.md 索引与 tests/test_scripts_layout.py 守护单测
#   同步落地。
#
#   20261125-03 腕部负载运行时重力注入与评估:
#   reBot-DevArm-Grasp/utils/payload.py — parse_payload / apply_payload /
#   payload_gravity_delta_regressor (不改锁定 URDF)。
#   reBot-DevArm-Grasp/scripts/analysis/payload_gravity_fit.py — 只读
#   trace 负载质量拟合与偏置验收脚本。
#   tests/test_payload_gravity.py — 7 项离线单测。
#
#   20261125-04 T2/T4（C++ 安全上线 + vision_cloud_core）：
#   cpp_core 绑定拆分与 RtLoopCore.add_payload 见 cpp_core/README.md；
#   utils/rt_backend.build_rt_loop_core 在上电前把 payload 同步注入 C++。
#   utils/base_frame_grasp.py / utils/ik_geometry.py 只新增可选 C++ 分发
#   （默认关闭，显式启用但扩展缺失/过旧即 fail-closed）；上游锁定
#   utils/transforms.py 零字节改动，canonicalize/euler/mat4 的 Python
#   参考实现继续保留为对拍基准。
#
#   20261127-03（全局相机双路实时画面、高分辨全局推理与按 G 盲区逐框诊断）:
#   reBot-DevArm-Grasp/utils/global_cam_bridge.py — L3 新增 GlobalDetectionEval、
#   evaluate_global_detections、project_table_ring_px（防飞线断点切分）、
#   render_global_overlay，及 select_global_lookat_target(evals_out=) 向后兼容扩展。
#   reBot-DevArm-Grasp/utils/live_ui.py — _LiveInferWorker 扩展单锁串行
#   global_runner/submit_global/poll_global，quiesce() 双路同步静默。
#   reBot-DevArm-Grasp/utils/global_cam_flow.py — predict_global_frame、
#   compose_dual_live_preview、save_global_lookat_log、_draw_bridge_preview_pane
#   缺帧提示，及 try_global_blindspot_resnap 逐框 [GlobalCam][Det] 与 --log 留档。
#   tests/test_global_cam_bridge.py — 追加 5 项离线回归单测。
#
#   20261127-05（三档抓放闭环 Pick-and-Place 与连续自动清桌，0 新增 C++）:
#   reBot-DevArm-Grasp/utils/place_plan.py — L3 放置区/槽位规划、exclude_zones
#   桌面屏蔽与动态视觉托盘坐标解算；闭环复训增腕部观察位搜索、单帧 RGB-D
#   5mm 高度图/表面提取/障碍与张爪侧向净空决策、65° 倾角跟随及轻放高度；
#   20261127-06 扩展抗噪 0.75 分位、两遍局部倾斜平面拟合、去孤立毛刺稳健极差、
#   多 yaw 扫描、extract_object_in_tcp_rotation 与 C++ IkPlannerCore 联合裁判
#   (select_best_place_plan) 及 q_grasp 观察位路径优化。
#   reBot-DevArm-Grasp/utils/place_flow.py — L4 抓放执行、P 键托盘教示、
#   动态托盘刷新与 AutoClear 连续清桌状态机；闭环复训增抓后直飞 place_observe、
#   稳拍决策、关节 PTP 转移/0.012m 弦偏下放、侧放退刀与全程 fail-closed 不松爪；
#   20261127-06 接入多 yaw、C++ IkPlannerCore 裁判与 P 键前景桌面拟合回退。
#   tests/test_pick_and_place.py — 放置解析/legacy/AutoClear + 合成 RGB-D
#   自遮挡、垫高表面、占槽改选、侧向净空、满区拒放、65° 倾角、运动红线及
#   20261127-06 抗噪倾斜平面/多 yaw/真 URDF+C++ 裁判/真实实测深度回放回归。
#   reBot-DevArm-Grasp/utils/grasp_flow.py — 抽取共享 _blended_lift_to_pose 并为
#   _execute_grasp 新增 skip_return_ready（默认 False）。
#   reBot-DevArm-Grasp/utils/side_session.py — 透传 exclude_zones/exclude_classes
#   与 skip_return_ready/remount_free_j1_on_done。
#   reBot-DevArm-Grasp/utils/global_cam_bridge.py / global_cam_flow.py /
#   base_frame_grasp.py / live_ui.py — 放置区屏蔽、双屏标注与启动校验。
#
#   20261208-03a（原 Rust L1 3D/几何内核纯等价迁入 cpp_core 与 Rust 双栈清退）:
#   reBot-DevArm-Grasp/rust_core/ — 物理删除；新增 cpp_core spatial_3d_core/
#   geometry_3d_core（18 项原导出纯 C++20 收编，0 新增 utils/*.py）。
#   reBot-DevArm-Grasp/utils/live_ui.py + scripts/main.py — --scene-3d-rust /
#   --place-rust 改名 --scene-3d-cpp / --place-cpp，保留 --no-estop 互斥与
#   上电前 fail-closed 拒绝已退役键与缺失导出。
#   reBot-DevArm-Grasp/scripts/checks/estop_offline_check.py — 移除已废弃
#   --rust-guard/--real-evdev 原型场景，保留全套 7 项急停离线校验。
#   reBot-DevArm-Grasp/config/default.yaml + .gitignore — 见 ALLOWED_LOCAL_MODS
#   内 20261208-03a 注释；tests/test_layering.py / docs/ARCHITECTURE.md /
#   cpp_core/README.md / scripts/README.md 同步登记。
#
#   20261202 Batch 3（Rust 感知加速收口 N2/N7/N8/N9）：
#   reBot-DevArm-Grasp/config/default.yaml — 新增 scene_3d.persistent_map.enabled: false
#   （默认关闭，仅 --scene-3d-live-map 只读开启）。
#   reBot-DevArm-Grasp/scripts/main.py — 新增 --scene-3d-live-map 开关与缺 --scene-3d
#   的 exit 2 fail-closed 门禁（默认运行与已有开关逐位不变）。
#
#   20261209-03（RtLoopCore 零 GIL 急停/示教原生接线 T1~T4）：
#   cpp_core/include/rt_loop_core.hpp + src/rt_loop_core.cpp — RtEstopConfig
#   增 hold_only；configure_native_estop（仅 ES_IDLE，无锁双缓冲
#   es_cfg_pending_/es_cfg_active_ seqlock 热拍生效）；configure_native_teach
#   迁移到 tl_cfg_pending_/tl_active_cfg_（TEACH_OFF 边界换入）；
#   monitor_tick 火点在 native_owned_branch 下同拍 notify_estop；
#   hold_only 模式 HOLD 直转 ES_DONE；~MockMotorAbi 注销 g_mock_reg
#   句柄（修复 mock 先亡于 core 的悬挂指针 UAF）。
#   cpp_core/src/bindings_rt.cpp — 抽共享 parse_rt_estop_config（构造与
#   configure_native_estop 复用），新增 configure_native_estop 绑定。
#   cpp_core/__init__.py — 新增 _NATIVE_OWNED_RT_METHODS（14 符号）与
#   require_cpp_native_owned()。
#   utils/estop.py — native_owned 薄代理：trigger 透传 set_estop_paused
#   并推迟 _plan_worker 至 on_native_frozen；新增 on_native_* 桥回调；
#   _plan_worker 原生下走 rt.load_estop_retrace。
#   utils/teach_lock.py — _rt_core/native_owned 薄代理：request_* 转发
#   C++（finish 0/1/2 → accepted/inactive/not_locked），abort_code→reason
#   映射，on_native_event + _native_mirror 状态镜像，tick 原生守卫。
#   utils/rt_backend.py — RtEventBridge.run 原生模式禁覆写
#   set_estop_active/latched/set_teach_active（仍推 attached/external_running），
#   全量消费 5 种事件分发 es.on_native_*/tl.on_native_event。
#   utils/hand_servo_flow.py — 两处 GraspDriver 构造补 estop_config 透传。
#   utils/live_ui.py — prepare_live_startup 解析 native_owned_branch
#   （CLI>YAML，--legacy 强制 off）并回写 motion_smoothing；armed 时校验
#   resolved rt_backend=='cpp' + require_cpp_native_owned()，失败 return None。
#   tests/test_rt_native_owned.py — 追加 configure gate/hold_only→DONE、
#   YAML 减速度透传、GraspDriver 全接线、桥+run_loop GIL 竞争闭环、
#   require_cpp_native_owned 符号门禁与 --native-owned-branch exit 2 用例。
#


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "provenance/upstream-lock.json").read_text(encoding="utf-8-sig"))
    failed = False
    for repo in lock["repos"]:
        repo_root = root / repo["path"]
        errors = []
        mods = ALLOWED_LOCAL_MODS.get(repo["name"], set())
        local_mods = []
        for entry in repo["files"]:
            if entry["path"] in mods:
                local_mods.append(entry["path"])
                continue
            path = repo_root / entry["path"]
            if not path.is_file() and not (entry.get("mode") == "120000" and path.is_symlink()):
                errors.append(f"missing: {entry['path']}")
                continue
            data = os.readlink(path).encode("utf-8") if entry.get("mode") == "120000" and path.is_symlink() else path.read_bytes()
            blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
            if len(data) != entry["size"] or hashlib.sha1(blob).hexdigest() != entry["sha"]:
                errors.append(f"modified: {entry['path']}")
            if entry.get("lfs") and hashlib.sha256(data).hexdigest() != entry["lfs"]["oid_sha256"]:
                errors.append(f"LFS object mismatch: {entry['path']}")
            if data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                errors.append(f"unresolved LFS pointer: {entry['path']}")
        if errors:
            failed = True
            print(f"FAIL {repo['name']}:\n  " + "\n  ".join(errors), file=sys.stderr)
        else:
            extra = (f" (+{len(local_mods)} registered local-mods: "
                     + ", ".join(local_mods) + ")") if local_mods else ""
            print(f"OK {repo['name']}: {len(repo['files'])} files, commit {repo['commit']}{extra}")
    local_lock = root / "provenance/local-reuse-20261019.json"
    if local_lock.is_file():
        local = json.loads(local_lock.read_text(encoding="utf-8"))
        errors = []
        for entry in local["files"]:
            path = root / local["path"] / entry["path"]
            if not path.is_file():
                errors.append(f"missing: {entry['path']}")
                continue
            data = path.read_bytes()
            if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                errors.append(f"modified: {entry['path']}")
        if errors:
            failed = True
            print("FAIL local RGB-D reuse: " + "; ".join(errors), file=sys.stderr)
        else:
            print(f"OK local RGB-D reuse: {len(local['files'])} files")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
