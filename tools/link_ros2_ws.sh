#!/usr/bin/env bash
# link_ros2_ws.sh — regenerate the ROS2 workspace links into this project.
#
# The workspace (default ~/rebot_ros2_ws, override REBOT_ROS2_WS) keeps:
#   src/rebotarm_{bringup,controller,msgs} -> reference/reBotArmController_ROS2/src/*
#   third_party/reBotArm_control_py       -> reference/reBotArm_control_py
#
# The package sources are the byte-exact upstream mirror pinned by
# provenance/upstream-lock.json — the script refuses to touch real
# directories, dead-ends cleanly when the project volume is not mounted,
# and never builds anything.
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="${REBOT_ROS2_WS:-$HOME/rebot_ros2_ws}"

fail() { echo "link_ros2_ws: $*" >&2; exit 1; }

# --- mount/sentinel gate: dead mounts leave empty dirs behind -----------
for need in \
  "$PROJECT/scripts/verify_sources.py" \
  "$PROJECT/config/rs_lift_path.json" \
  "$PROJECT/reference/reBotArmController_ROS2/src/rebotarm_bringup" \
  "$PROJECT/reference/reBotArmController_ROS2/src/rebotarmcontroller" \
  "$PROJECT/reference/reBotArmController_ROS2/src/rebotarm_msgs" \
  "$PROJECT/reference/reBotArm_control_py"; do
  [ -e "$need" ] || fail "missing $need — project volume not mounted or
       project incomplete; NOTHING here recreates the volume"
done

[ -d "$WS" ] || fail "workspace $WS missing — set REBOT_ROS2_WS to an
       existing colcon workspace (this script does not build one)"
mkdir -p "$WS/src" "$WS/third_party"

link() {  # link NAME TARGET DIR — only symlinks are ever replaced
  local name="$1" target="$2" dir="$3"
  local p="$dir/$name" cur
  if [ -L "$p" ]; then
    cur="$(readlink "$p")"
    if [ "$cur" = "$target" ]; then
      echo "ok      $p"
      return 0
    fi
    rm "$p"
    ln -s "$target" "$p"
    echo "relink  $p -> $target  (was $cur)"
  elif [ -e "$p" ]; then
    fail "$p is a real directory/file, not a symlink — refusing to replace it"
  else
    ln -s "$target" "$p"
    echo "link    $p -> $target"
  fi
}

ROS2_SRC="$PROJECT/reference/reBotArmController_ROS2/src"
link rebotarm_bringup    "$ROS2_SRC/rebotarm_bringup"    "$WS/src"
link rebotarmcontroller  "$ROS2_SRC/rebotarmcontroller"  "$WS/src"
link rebotarm_msgs       "$ROS2_SRC/rebotarm_msgs"       "$WS/src"
link reBotArm_control_py "$PROJECT/reference/reBotArm_control_py" \
     "$WS/third_party"

rc=0
for p in \
  "$WS/src/rebotarm_bringup" "$WS/src/rebotarmcontroller" \
  "$WS/src/rebotarm_msgs" "$WS/third_party/reBotArm_control_py"; do
  if [ -e "$p" ]; then
    echo "verify  $p -> $(readlink "$p")"
  else
    echo "VERIFY FAIL $p" >&2; rc=1
  fi
done
exit "$rc"
