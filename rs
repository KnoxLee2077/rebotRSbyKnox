#!/usr/bin/env bash
# reBot RS — unified entry. Routes to the right env + path per command.
# Read-only / offline by default. Hardware commands are LOUDLY marked,
# refuse to run while the project volume is unmounted, and every motion
# path runs through src/rebot_rs (official g(q) law + guardrails).
#
#   rs check         env + mount + devices + git status (read-only)
#   rs cam           wrist RGB + aligned depth + Insta360 preview (no arm)
#   rs cam3v         gstreamer 3-view (global|wrist RGB|IR) — no python env
#   rs view          object/depth scene preview (rebot env, project script)
#   rs fk/ik/path/preview/check ...   offline kinematics (rebot-ros env)
#   rs bench         IK benchmark (offline)
#   rs test          offline unit tests
#   rs reach ...     offline visual reach preview (synthetic/manual target)
#
# REAL ARM — rebot_rs (g(q) feed-forward + feedback guardrails):
#   rs float         compliant gravity-comp drag (--mode lock|float)
#   rs stand|home    folded rest <-> taught hold pose (rigid gains)
#   rs grasp-live    click object -> 'c' rides to grasp-view hold
#   rs read|scan|zero joint read / CAN scan / encoder zero
set -u

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KDIR="$PROJECT/scripts"          # rs_kinematics package lives here
STAGING="/home/knox/rebot_kinematics_staging"   # dev dir, kept for check-env
PY_REBOT="/home/knox/miniforge3/envs/rebot/bin/python"
PY_ROS="/home/knox/miniforge3/envs/rebot-ros/bin/python"
CAM_TOOLS="/home/knox/camera_tools"

die() { echo "rs: $*" >&2; exit 2; }

mounted_volume() {
  # Not just "dir exists and is non-empty": verify the mount SOURCE is real
  # (mounted fs at or above the project dir, not a plain directory on the
  # root filesystem) AND the expected project sentinel files exist.
  local probe="$PROJECT"
  if findmnt -T "$probe" >/dev/null 2>&1; then
    local src
    src="$(findmnt -T "$probe" -no SOURCE,TARGET 2>/dev/null | head -1)"
    [ -n "$src" ] || return 1
    # on the root fs, SOURCE resolves to the OS partition — that means the
    # data volume is NOT mounted even though the path exists
    case "$src" in
      *mapper*bitlk*|*mapper*bitlocker*|*nvme0n1p5*) return 0 ;;
      /dev/*) : ;;  # some real partition is mounted — could be correct
    esac
    [ "$src" = "$probe" ] && return 0    # actual mountpoint at project dir
  fi
  # fallback: sentinel files that only exist inside the real project
  [ -f "$PROJECT/src/rebot_rs/__init__.py" ] && \
  [ -f "$PROJECT/config/rs_lift_path.json" ] && \
  [ -d "$PROJECT/reference/reBotArm_control_py" ] && return 0
  return 1
}

need_project() {
  mounted_volume && return 0
  cat >&2 <<EOF
rs: project volume NOT usable — $PROJECT is not a verified mount.
    The disk is BitLocker-encrypted. Unlock it in Files (Nautilus): click
    the 400GB volume and enter the recovery password at the prompt —
    NEVER put the password on a command line (it ends up in history).
    Then re-run:  rs check
EOF
  exit 2
}

hardware_banner() {
  need_project
  cat >&2 <<EOF
============================================================
 rs $1 — REAL ARM COMMAND: will move the reBot RS.
 Support the arm, clear the path, keep Enter/Ctrl+C ready.
============================================================
EOF
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  check)
    exec "$PY_ROS" "$PROJECT/tools/check_env.py" "$@" ;;

  ros2-link)
    need_project
    exec bash "$PROJECT/tools/link_ros2_ws.sh" "$@" ;;

  cam)
    # project script preferred; fall back to the camera_tools backup
    if [ -f "$PROJECT/scripts/rs_three_view.py" ]; then
      exec "$PY_REBOT" "$PROJECT/scripts/rs_three_view.py" "$@"
    elif [ -f "$CAM_TOOLS/rs_three_view.py" ]; then
      echo "rs: project volume down — using camera_tools backup copy" >&2
      exec "$PY_REBOT" "$CAM_TOOLS/rs_three_view.py" "$@"
    else
      die "no rs_three_view.py found anywhere"
    fi ;;

  cam3v)
    exec bash /home/knox/cam3view.sh "$@" ;;

  view)
    need_project
    exec "$PY_REBOT" "$PROJECT/scripts/rs_object_view.py" "$@" ;;

  fk|ik|path|preview|frames|mapping|grasp)
    cd "$KDIR"
    exec "$PY_ROS" -m rs_kinematics.cli "$cmd" "$@" ;;

  check-pose)
    cd "$KDIR"
    exec "$PY_ROS" -m rs_kinematics.cli check "$@" ;;

  reach)
    cd "$KDIR"
    exec "$PY_ROS" "$PROJECT/scripts/rs_reach_preview.py" "$@" ;;

  bench)
    exec "$PY_ROS" "$PROJECT/scripts/bench_ik.py" "$@" ;;

  test)
    cd "$PROJECT"
    echo "== rs_kinematics (rebot-ros env) ==" >&2
    "$PY_ROS" -m unittest tests.test_rs_kinematics || exit $?
    echo "== project suite (rebot env) ==" >&2
    exec "$PY_REBOT" -m unittest tests.test_rebot_rs_gravity \
        tests.test_rs_grasp tests.test_vision_offline \
        tests.test_vision_corpus "$@" ;;

  # ---- rebot_rs motion: official g(q) law + guardrails ----
  float|stand|home|zero)
    hardware_banner "$cmd"
    cd "$PROJECT"
    PYTHONPATH="$PROJECT/src:$PROJECT/scripts:$PROJECT/reference/reBotArm_control_py" \
    exec "$PY_REBOT" -m rebot_rs.cli "$cmd" "$@" ;;

  grasp-live)
    hardware_banner grasp-live
    cd "$PROJECT"
    exec "$PY_REBOT" scripts/rs_grasp.py "$@" ;;

  read|scan)
    need_project
    cd "$PROJECT"
    PYTHONPATH="$PROJECT/src:$PROJECT/scripts:$PROJECT/reference/reBotArm_control_py" \
    exec "$PY_REBOT" -m rebot_rs.cli "$cmd" "$@" ;;

  help|-h|--help|*)
    cat <<'EOF'
reBot RS unified entry — read-only/offline unless marked.

  check        environment: mount, links, envs, cameras, CAN, git   [offline]
  ros2-link    regenerate ~/rebot_ros2_ws links into this checkout  [offline]
  cam          wrist RGB + depth + Insta360 preview                  [camera]
  cam3v        gstreamer 3-view (global|RGB|IR), no python env       [camera]
  view         object/depth scene preview                            [camera]
  reach        visual reach preview: target->TCP->IK->path->figure   [offline]
  fk           joint angles -> TCP pose                              [offline]
  ik           TCP target -> joint solution (--json for full status) [offline]
  path         q0->q1 adaptive collision sampling                    [offline]
  preview      pose stick-figure PNG                                 [offline]
  check-pose   limits + collision status of a pose                   [offline]
  grasp        offline grasp candidates: approaches->IK->route->rank [offline]
  frames|mapping   model info / motor<->model mapping status         [offline]
  bench        IK benchmark (fixed seed, reproducible)               [offline]
  test         offline unit tests                                    [offline]

REAL ARM — rebot_rs (official g(q) feed-forward + feedback guardrails):
  float        compliant gravity-comp drag; lock mode freezes at rest,
               float mode is pure free-float teaching (--record PATH
               stamps waypoints into a lift-path file)
  stand        folded rest -> taught hold pose, rigid gains
  home         taught path back to folded rest -> fade -> disable
  zero         write motor zeros (double confirmation; dangerous)
  grasp-live   click object in wrist cam -> 'c' rides to grasp-view hold

REAL ARM — read-only:
  read         joint telemetry (no enable)
  scan         passive CAN scan (no enable, no motion)
EOF
    ;;
esac
