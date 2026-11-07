#!/usr/bin/env bash
# Run once the data volume is mounted at /mnt/rebot.
set -euo pipefail
ROOT="/mnt/rebot/rebotRS"
LOG_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/rebot"
mkdir -p "$LOG_DIR"
exec >>"$LOG_DIR/post-mount.log" 2>&1
echo "==== $(date -Is) post-mount ===="

if [[ ! -x "$ROOT/rs" ]]; then
  echo "rebotRS not found at $ROOT — skip"
  exit 0
fi

# Convenience path that stays stable across boots.
if [[ ! -e "$HOME/rebotRS" ]]; then
  ln -s "$ROOT" "$HOME/rebotRS" && echo "linked $HOME/rebotRS -> $ROOT"
elif [[ -L "$HOME/rebotRS" ]]; then
  current="$(readlink -f "$HOME/rebotRS" || true)"
  if [[ "$current" != "$(readlink -f "$ROOT")" ]]; then
    ln -sfn "$ROOT" "$HOME/rebotRS"
    echo "retargeted $HOME/rebotRS -> $ROOT"
  fi
fi

if [[ -x "$ROOT/tools/link_ros2_ws.sh" ]]; then
  bash "$ROOT/tools/link_ros2_ws.sh" || echo "ros2-link returned $?"
else
  echo "link_ros2_ws.sh missing"
fi

if [[ -x "$ROOT/rs" ]]; then
  "$ROOT/rs" check || echo "rs check returned $?"
fi
