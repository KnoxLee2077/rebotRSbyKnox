#!/usr/bin/env bash
# Install boot-time mount of the shared NTFS volume that holds rebotRS.
# Safe for dual-boot: uses PARTUUID of the plain NTFS data partition
# (Windows D: / "新加卷"). Does NOT touch BitLocker unlock or store any key.
#
# Run once on Linux (needs sudo for systemd units):
#   bash tools/install_rebot_automount.sh
set -euo pipefail

PARTUUID="904fb25b-cda2-4b1f-bd19-afd6ee247cfc"
MOUNT_POINT="/mnt/rebot"
UNIT_DIR="/etc/systemd/system"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/rebot-automount"

die() { echo "install_rebot_automount: $*" >&2; exit 2; }

[[ "$(id -u)" -eq 0 ]] && die "run as your normal user (script will sudo as needed), not as root"
command -v systemctl >/dev/null || die "systemctl not found"
command -v sudo >/dev/null || die "sudo not found"

dev="/dev/disk/by-partuuid/$PARTUUID"
[[ -e "$dev" ]] || die "partition not found: $dev — is this the dual-boot machine?"

fstype="$(lsblk -no FSTYPE "$dev" 2>/dev/null | head -1 || true)"
echo "device:  $(readlink -f "$dev")"
echo "fstype:  ${fstype:-unknown}"
echo "target:  $MOUNT_POINT"

# Refuse to automount a BitLocker-locked volume (would need a passphrase).
case "${fstype,,}" in
  BitLocker*|crypto_LUKS)
    die "partition looks encrypted ($fstype). Refusing auto-unlock. Unlock once by hand, then re-run."
    ;;
  ntfs|ntfs3|"")
    ;;
  *)
    echo "warning: unexpected fstype '$fstype' — continuing only if this is the rebot NTFS volume" >&2
    ;;
esac

# Pick mount driver: kernel ntfs3 if available, else fuse ntfs-3g.
mount_type="ntfs3"
if ! grep -qw ntfs3 /proc/filesystems 2>/dev/null && ! modprobe ntfs3 2>/dev/null; then
  if command -v ntfs-3g >/dev/null; then
    mount_type="ntfs-3g"
  else
    die "neither ntfs3 nor ntfs-3g available; install ntfs-3g (sudo apt install ntfs-3g) and retry"
  fi
fi
echo "driver:  $mount_type"

uid_num="$(id -u)"
gid_num="$(id -g)"
opts="rw,uid=${uid_num},gid=${gid_num},umask=022,nofail,iocharset=utf8"

sudo mkdir -p "$MOUNT_POINT"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

sed -e "s|^Type=.*|Type=$mount_type|" \
    -e "s|^Options=.*|Options=$opts|" \
    "$SRC/mnt-rebot.mount" >"$tmp/mnt-rebot.mount"

sudo install -m 0644 "$tmp/mnt-rebot.mount" "$UNIT_DIR/mnt-rebot.mount"
sudo install -d /usr/local/lib/rebot-automount
sudo install -m 0755 "$SRC/post-mount.sh" /usr/local/lib/rebot-automount/post-mount.sh

# Prefer on-volume script when present; fall back to /usr/local copy.
sudo tee "$UNIT_DIR/rebot-post-mount.service" >/dev/null <<EOF
[Unit]
Description=Refresh rebotRS ROS2 links after data volume mounts
After=mnt-rebot.mount
Requires=mnt-rebot.mount

[Service]
Type=oneshot
User=$USER
Environment=HOME=$HOME
ExecStart=/bin/bash -c 'if [[ -x /mnt/rebot/rebotRS/tools/rebot-automount/post-mount.sh ]]; then exec /mnt/rebot/rebotRS/tools/rebot-automount/post-mount.sh; else exec /usr/local/lib/rebot-automount/post-mount.sh; fi'
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable mnt-rebot.mount rebot-post-mount.service
sudo systemctl start mnt-rebot.mount
sudo systemctl start rebot-post-mount.service || true

echo
echo "--- status ---"
findmnt "$MOUNT_POINT" || true
systemctl --no-pager --full status mnt-rebot.mount rebot-post-mount.service || true
echo
if [[ -x /mnt/rebot/rebotRS/rs ]]; then
  echo "OK: /mnt/rebot/rebotRS is live. Next boots will mount it here automatically."
  echo "Open the project from: /mnt/rebot/rebotRS  (or ~/rebotRS)"
else
  echo "Mount came up but rebotRS/ not found under $MOUNT_POINT — check the volume contents."
fi
