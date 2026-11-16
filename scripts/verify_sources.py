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
        # Gemini 305 cannot hardware-align at 1280x720 -> OBAlignMode.SW_MODE
        "drivers/camera/orbbec_gemini2.py",
        # repo_root, ready_pose with -90 deg J1, prompt classes, table height
        # + grasp_pipeline.grasp.approach_mode/measure_mode switches (far-range accuracy)
        # + phase-2: steepest/plane_correction/max_reach/reobserve/pregrasp_adjust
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
        "config/default.yaml",
        # sibling reBotArm_control_py path injection for this repo layout
        # + --poses wide: wider pitch/roll/yaw span for rotation-sensitive
        #   hand-eye re-calibration (phase-2 H1; legacy set kept as default)
        "scripts/collect_handeye_eih.py",
        # tabletop Z protection fix + 0.5x preview window scaling
        # + --stop: hold open gripper at grasp pose, log FK error (far-range miss diagnosis)
        # + approach_mode/measure_mode dispatch to utils/base_frame_grasp.py and
        #   mask.png/rotation_cam in the --stop record for offline replay
        # + phase-2: H2 per-frame table-plane correction, G1 steepest attitude
        #   (same single-seed IK chain as move_to_traj), G4 reach filter +
        #   nearer-preference selection, G2 re-observation, G3 pregrasp adjust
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
        "scripts/main.py",
        # 2026-11-14 safe-exit: finally 块从 controller.end() 改为
        # safe_exit()，避免 Free-J1 后直接回零导致全关节失效
        "scripts/grasp.py",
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
        "utils/safe_exit.py",
        # GraspPose.mask exposes the instance mask so utils/base_frame_grasp.py
        # can measure the top surface in the base frame (T2)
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
        "drivers/robot/grasp_driver.py",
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
#   reBot-DevArm-Grasp/utils/motion_trace.py — preallocated ring recorder for
#   the 500 Hz tick (NaN on missing feedback, never 0.0), mark()/npz dump,
#   load_trace, band_component + band_tremor (shared 2-20 Hz metric).
#   + tau_ff_extra_0 column (older npz still load by column name);
#   smoothed_velocity + stick_slip_events from q_meas (not firmware v_meas);
#   attach() waits until connect() fills the motor map.
#   reBot-DevArm-Grasp/utils/estop.py — Ctrl+Space e-stop latch + safe_home.
#   reBot-DevArm-Grasp/scripts/smooth_offline_check.py — before/after MIT
#   replay: A (move_to_traj CLIK) vs B (IK runner) + B_join/B_cam_<ms>
#   GIL-hold scenarios, err-band tremor via utils.motion_trace.band_tremor.
#   reBot-DevArm-Grasp/scripts/smooth_timing_offline_check.py — PyDLL usleep
#   GIL-hold injection into deadline_control_loop tick-gap buckets (0/3/10 ms).
#   reBot-DevArm-Grasp/scripts/motion_trace_offline_check.py — real _loop_cb
#   under patched clock: trace off vs on byte-identical commands, NaN on
#   missing feedback, npz round-trip, wait_gen_end wake.
#   reBot-DevArm-Grasp/scripts/motion_view_offline_check.py — live/throttled/
#   static get_frame counting + Esc->aborted smooth decel + stall-gap A/B.
#   reBot-DevArm-Grasp/scripts/cam_gil_probe.py — camera-only GIL probe:
#   real deadline_control_loop + real cam.get_frame/imshow loads + --fake-cam
#   self-check + --cb-ms synthetic callback cost.
#   reBot-DevArm-Grasp/scripts/motion_trace_report.py — npz -> per-segment
#   verdict table (gap buckets, err-band tremor, TCP mm via official
#   compute_fk, stall overlap) + per-joint TCP tremor attribution via the
#   official LOCAL_WORLD_ALIGNED frame Jacobian (same call as task_sv_min)
#   + --selftest synthetic check (J1/J5 injection attribution >90%).
#   + joint segments also report signed mean tracking error (meas-cmd)
#   and stick_slip_events counts; same-tick marks are covered in --selftest.
#   reBot-DevArm-Grasp/scripts/j1_friction_identify.py — offline J1 Fc/Fs/v_s
#   from /j1 segments of a motion_trace.npz (yaml kp/kd, smoothed q_meas,
#   official compute_generalized_gravity). Writes j1_friction.json beside
#   the npz. Does not edit default.yaml.
#   reBot-DevArm-Grasp/scripts/j1_friction_offline_check.py — synthetic
#   stick-slip (known Fc/Fs within 15%) and a hard error when no /j1 segment.
#   reBot-DevArm-Grasp/scripts/friction_ff_offline_check.py — friction_ff off
#   matches RebotArmEndPose._loop_cb for 400 frames; on follows the tanh law
#   on J1 only, clips to fs_max; e-stop and teach add none; null gains raise.
#   reBot-DevArm-Grasp/scripts/ik_staging_offline_check.py — joint_staging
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
#   reBot-DevArm-Grasp/scripts/verify_handeye.py — H1 hardware validation:
#   fixed-marker position scatter + per-frame table tilt/reach-z report.
#   Exit is wait_teach_handover + safe_exit (lift → ready → measured fold
#   path → verified fade → single disconnect, or rigid operator hold);
#   GraspDriver gets motion_trace / monitor / friction_ff
#   like tcp_touch_calib. scatter/table check bodies are unchanged.
#   reBot-DevArm-Grasp/utils/touch_test.py — TCP four-point LS solve +
#   10 mm -tool-x hover poses; make_teach_lock is the same TeachLock
#   construction as main.py --stop --teach. Measurement only.
#   reBot-DevArm-Grasp/scripts/tcp_touch_calib.py — layer-2 TCP touch
#   (no camera in the solve); --selftest synthetic t + degenerate poses.
#   Q/Esc/Ctrl-C/e-stop exit goes through wait_teach_handover + safe_exit
#   (measured fold path + verified fade, or rigid hold). motion_trace wired like main.py.
#   --append DIR merges that result.json's samples, 1° joint dedupe
#   (ik_candidates.motion.max_joint_step_deg), leave-one-out z jump vs
#   RESID_WARN_MM, attitude tilt/radial print. Solve/TeachLock/safe_exit
#   unchanged.
#   reBot-DevArm-Grasp/scripts/tcp_touch_marker.py — layer-3 ArUco hover
#   and layer-4 ordinary-G hover; reuses verify_handeye._marker_base,
#   make_controller_ik_check, move_to_traj. No insertion_depth_m. Same
#   safe_exit / motion_trace path as tcp_touch_calib.
#   reBot-DevArm-Grasp/utils/safe_exit.py — shared safe shutdown (lift →
#   ready → measured fold path → verified fade → disconnect, or hold);
#   official safe_home/end are not modified.
#   reBot-DevArm-Grasp/scripts/touch_exit_offline_check.py — fake-arm
#   coverage of the 9 exit cases (order, teach detach step, handover
#   timeout, missing feedback, lift IK fail, e-stop latch, already-ready,
#   serial estop/fault + both --selftest, last scatter pose → ready → safe_exit).
#   reBot-DevArm-Grasp/utils/teach_lock.py — phase-3 --stop teach branch:
#   per-tick pure-math port of official example 10 velocity-lock law
#   (SOFTEN/ACTIVE[FOLLOW·LOCKED]/STIFFEN) + §2 guardrails; no motor I/O.
#   missing_feedback_reason is the st is None gate of _validate, reused
#   by safe_exit.
#   reBot-DevArm-Grasp/scripts/teach_report.py — Log/stop teach CSV summary.
#   reBot-DevArm-Grasp/utils/rs_kinematics/ — restored subset of
#   backup/pre-purge-20261107:scripts/rs_kinematics (mapping/solve/collision
#   verbatim; model.py only resolve_urdf() re-pointed at the sibling
#   reBotArm_control_py URDF). Multi-seed IK + coal collision for --IK.
#   reBot-DevArm-Grasp/scripts/rs_kin_offline_check.py — restored-package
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
#   reBot-DevArm-Grasp/scripts/ik_orient_offline_check.py — sweep replay of
#   20261112-145218 / 144139 / 140755: feasible counts, chosen variant,
#   branch_tol-only rejects.
#   reBot-DevArm-Grasp/scripts/ik_approach_offline_check.py — cartesian
#   byte-identity plus joint_if_straight line_tol/verify on
#   Log/ik/20261112-140755 and 20261112-123635.
#   reBot-DevArm-Grasp/scripts/ik_multi_offline_check.py — ik_all replay on
#   all Log/ik block_frames: ik() solution always present, dedup spacing,
#   out-of-limit seed clamped+recorded, demo parity.
#   reBot-DevArm-Grasp/scripts/ik_collision_offline_check.py — synthetic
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
#   reBot-DevArm-Grasp/scripts/ik_sweep_offline_check.py — CandidateSource
#   baseline vs stored info.json candidates, sweep expansion counts,
#   variant_key uniqueness + reproduction.
#   reBot-DevArm-Grasp/scripts/ik_score_offline_check.py — hand-verified
#   five-term score (tag GraspPolicy weights), determinism, timing,
#   failed_variants penalize/exclude.
#   reBot-DevArm-Grasp/scripts/ik_session_rank_offline_check.py — fake
#   cam/ctrl/gripper + InstantRunner: Enter/digit rank selection, _execute
#   reproduction <=2deg, corrupted-branch refusal, Esc, demo_top_n,
#   empty-grasp retry contract (penalised rank-1 switch, retry_of link).
#   reBot-DevArm-Grasp/scripts/ik_dataset_export.py — Log/ik -> per-candidate
#   jsonl (legacy schema=null compatible) + per-template summary.
#   reBot-DevArm-Grasp/scripts/ik_dataset_offline_check.py — export on the
#   14 legacy logs plus a real fake-session v1 record.
#   reBot-DevArm-Grasp/scripts/ik_offline_check.py — load_log also reads
#   Log/ik (optional tcp_rotation_cam); --center-source; --derive prints
#   yaml-vs-measured offsets; --replay-derived applies them in memory.
#   reBot-DevArm-Grasp/scripts/ik_center_compare.py — Log/ik + taught
#   Log/stop: top-surface vs ordinary-G centres, executed TCP split into
#   centre-diff / template-offset / heading. Writes Log/ik/center_compare.json.
#   reBot-DevArm-Grasp/scripts/ik_center_source_offline_check.py — default
#   plan_all identity, ordinary centre 1e-9, None-position fallback,
#   bogus config rejected.
#   reBot-DevArm-Grasp/utils/ik_session.py — build_planner reads
#   ik_candidates.center_source (default top_surface, same raise style as
#   approach_method); [IK] block centre line prints source + dxy(top-ord).
#   reBot-DevArm-Grasp/scripts/z_track_stats.py — reads non-teach Log/stop
#   logs, calculates median/P90/min tracking.err_xyz_mm[2] for z_track_tol_m.
#   reBot-DevArm-Grasp/scripts/free_j1_offline_check.py — mock-motor verification
#   for --free-j1: J2-J6 rigid gains, zero enable/disable, G wait, timeout,
#   FK ready parity, near-limit rejection.
#   reBot-DevArm-Grasp/scripts/reach_safety_offline_check.py — offline verification
#   for reach safety: J1 needed sign, J1 limits filtering, 0.45m max reach limit,
#   plan_safe_duration velocity bounding, and legacy select_grasp_within_reach compatibility.
#   + 2026-11-14 far reach: split-cap cases (0.70 selection / 0.45 fallback),
#   0.68m fallback-denied reject at the 40deg cap vs solvable at 60deg, and
#   max_reach_m=0 unlimited; + test_reach_limit_resolution covering the
#   config-reading layer (resolve_reach_limits, R1).
#   reBot-DevArm-Grasp/scripts/reach_tilt_sweep.py — pure-offline reach x
#   azimuth x tilt-cap feasibility table for steepest (single-seed execution
#   chain, fallback='reject'); regenerates the numbers quoted in
#   config/default.yaml's max_reach_m comment. No hardware/camera/UDP.
#   + --seed reobserve uses the per-object observe_pose_for IK as the seed
#   (runtime truth: the chain seeds on measured joints at the reobserve
#   pose); adds the 0.62/0.64/0.66 margin-probe rows (R2).
#   reBot-DevArm-Grasp/scripts/table_span_measure.py — tabletop J1 L/R boundary
#   measurement reusing --free-j1 TeachLock(always_follow=True) + Log/table_span/*.json output.
#   reBot-DevArm-Grasp/scripts/table_span_offline_check.py — mock-motor verification
#   for tabletop span measurement, startup table_span/ready_pose warnings, and --IK template J1 check.
#   reBot-DevArm-Grasp/scripts/j1_flip_offline_check.py — Pinocchio URDF verification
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
#   reBot-DevArm-Grasp/scripts/sdo_latency_probe.py — read-only operator
#   probe: per-joint SDO 0x7019 round-trip p50/p99/max + SDO-vs-MIT pos
#   delta; never enables motors or sends MIT frames.
#   reBot-DevArm-Grasp/scripts/safe_rest_offline_check.py — fake-arm 29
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
