#!/usr/bin/env bash
# ROS2 driver lifecycle for the RS arm (reBotArmController).
#
#   start  : launch driver in background. NOTE: the driver auto-enables and
#            holds the CURRENT pose on connect -- start it only when the arm
#            is at the supported folded rest. Requires --allow-motion, same
#            idea as rs_bringup.py: launching this driver arms the motors.
#   stop   : call /<ns>/disable FIRST, then SIGKILL. Never Ctrl+C/SIGTERM the
#            launch: HardwareManager.shutdown() runs safe_home() which ramps
#            all joints to ZERO -- our folded rest is joint1 ~= +127 deg, so a
#            graceful shutdown sweeps the base ~127 deg unexpectedly.
#   status : can0 link, driver process, and arm_status snapshot.
#
# Env overrides: REBOT_HARDWARE_CONFIG, REBOTARM_NAMESPACE, REBOT_ROS_WS
set -euo pipefail

REBOT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WS="${REBOT_ROS_WS:-$HOME/rebot_ros2_ws}"
HW_CFG="${REBOT_HARDWARE_CONFIG:-$REBOT_ROOT/config/rebotarm_hardware_rs.yaml}"
NS="${REBOTARM_NAMESPACE:-rebotarm}"
LOG_DIR=/tmp/rebot_ros
LOG="$LOG_DIR/driver.log"
CHANNEL="${REBOT_CAN_CHANNEL:-can0}"

_env() {
  set +u
  # shellcheck disable=SC1091
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  conda activate rebot-ros
  # shellcheck disable=SC1091
  source "$WS/install/setup.bash"
  set -u
}

_running_pids() {
  pgrep -f "reBotArmController.*__node:=reBotArmController" || true
}

cmd_start() {
  if [ "${1:-}" != "--allow-motion" ]; then
    echo "refusing to start: launching arms the motors (auto-hold at the current pose)."
    echo "put the arm at folded rest, then run:"
    echo "  $0 start --allow-motion"
    exit 1
  fi
  if [ -n "$(_running_pids)" ]; then
    echo "driver already running: $(_running_pids)"
    exit 1
  fi
  if ! ip link show "$CHANNEL" 2>/dev/null | grep -q "state UP"; then
    echo "CAN $CHANNEL is not up -- run: bash $REBOT_ROOT/scripts/can_up_linux.sh" >&2
    exit 1
  fi
  mkdir -p "$LOG_DIR"
  _env
  setsid nohup ros2 launch rebotarm_bringup driver.launch.py \
    hardware_config:="$HW_CFG" channel:="$CHANNEL" arm_namespace:="$NS" \
    > "$LOG" 2>&1 &
  echo "launching (log: $LOG) ..."
  for _ in $(seq 1 30); do
    if ros2 service list 2>/dev/null | grep -q "^/$NS/disable$"; then
      echo "driver up, /$NS services registered (arm is HELD at current pose)"
      return 0
    fi
    if ! pgrep -f "driver.launch.py" >/dev/null && [ -z "$(_running_pids)" ]; then
      echo "launch died -- see $LOG" >&2
      tail -20 "$LOG" >&2
      exit 1
    fi
    sleep 1
  done
  echo "timed out waiting for services -- see $LOG" >&2
  exit 1
}

cmd_stop() {
  _env
  if [ -n "$(_running_pids)" ]; then
    echo "disabling motors via /$NS/disable ..."
    timeout 10 ros2 service call "/$NS/disable" std_srvs/srv/Trigger "{}" || \
      echo "warn: disable call failed; killing anyway (motors stop on watchdog)" >&2
  fi
  pkill -9 -f "reBotArmController.*__node:=reBotArmController" 2>/dev/null || true
  pkill -9 -f "driver.launch.py" 2>/dev/null || true
  echo "driver stopped; motors limp"
}

cmd_status() {
  echo "== can0 =="
  ip -details link show "$CHANNEL" 2>/dev/null | sed -n '3,4p' || echo "$CHANNEL missing"
  echo "== driver =="
  local pids; pids="$(_running_pids)"
  if [ -n "$pids" ]; then echo "running: $pids"; else echo "not running"; return 0; fi
  _env
  timeout 8 ros2 topic echo --once "/$NS/arm_status" 2>/dev/null | sed -n '/^mode:/,/state_machine:/p' || true
}

case "${1:-}" in
  start)  shift; cmd_start "$@" ;;
  stop)   cmd_stop ;;
  status) cmd_status ;;
  *) echo "usage: $0 {start --allow-motion|stop|status}" >&2; exit 2 ;;
esac
