"""Read-only environment check for the reBot RS project.

Reports mount state, symlink health, conda envs, key python deps, camera
devices, CAN interface, model resources and git status. Sends nothing to
motors, opens no cameras, touches no network. Exit 0 when everything needed
for OFFLINE work is present; exit 2 when the project volume is missing.
"""
import os
import subprocess
import sys
from pathlib import Path

GREEN, YELLOW, RED, DIM = '\033[32m', '\033[33m', '\033[31m', '\033[2m'
RST = '\033[0m' if sys.stdout.isatty() else ''

# Project root derives from THIS file (tools/ inside the project) — the
# volume's mount NAME (/media/.../新加卷 vs 新加卷1) is deliberately never
# hardcoded; it changes between unlocks. `volume_mounted()` still checks a
# real mount covers the project dir, wherever it landed.
_SELF = Path(__file__).resolve()
PROJECT = Path(os.environ.get('REBOTRS_ROOT', _SELF.parents[1]
                              if _SELF.parent.name == 'tools'
                              else _SELF.parent))
# Machine-local layout — these live OUTSIDE the project and are allowed to
# be absolute home paths; env vars relocate them on a different machine.
STAGING = Path(os.environ.get('REBOT_STAGING',
                              Path.home() / 'rebot_kinematics_staging'))
ROS2_WS = Path(os.environ.get('REBOT_ROS2_WS',
                              Path.home() / 'rebot_ros2_ws'))
CAMERA_TOOLS = Path(os.environ.get('REBOT_CAMERA_TOOLS',
                                   Path.home() / 'camera_tools'))
CAM3VIEW = Path(os.environ.get('REBOT_CAM3VIEW', Path.home() / 'cam3view.sh'))
ENVS = Path(os.environ.get('REBOT_CONDA_ENVS',
                           Path.home() / 'miniforge3/envs'))
RS_URDF = (ROS2_WS / 'install/rebotarm_bringup/share/rebotarm_bringup'
           '/description/RS/urdf/ReBot_Arm_RS.urdf')

rows = []


def row(group, item, state, detail=''):
    rows.append((group, item, state, detail))


def exists(p):
    try:
        return Path(p).exists()
    except OSError:
        return False


def sh(cmd, timeout=4):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout, shell=isinstance(cmd, str))
        return out.returncode, (out.stdout + out.stderr).strip()
    except Exception as e:
        return -1, str(e)


def volume_mounted():
    """Verify an ACTUAL mount source covers the project dir, not merely a
    non-empty directory on the root fs — plus sentinel files that must exist
    inside the real project."""
    if not PROJECT.is_dir():
        return False
    rc, out = sh(['findmnt', '-T', str(PROJECT), '-no', 'SOURCE,TARGET'])
    covering_mount = rc == 0 and bool(out.strip())
    sentinels = all((PROJECT / p).exists() for p in (
        'scripts/verify_sources.py', 'config/rs_lift_path.json',
        'reference/reBotArm_control_py'))
    return covering_mount and sentinels


def _git_bin():
    import shutil
    return shutil.which('git') or '/home/knox/miniforge3/bin/git'


def main():
    # ---------- mounts ----------
    mounted = volume_mounted()
    row('mount', 'project volume', 'ok' if mounted else 'missing',
        str(PROJECT) if mounted else
        f'no real mount covers {PROJECT} or project files are '
        'missing — unlock in Files (Nautilus), NEVER put the BitLocker '
        'password on a command line. NOTHING here recreates the volume.')
    row('mount', 'staging dir', 'ok' if STAGING.is_dir() else 'missing', str(STAGING))

    # ---------- ROS2 workspace ----------
    src = ROS2_WS / 'src'
    if src.is_dir():
        links = list(src.iterdir())
        for l in links:
            if l.is_symlink():
                tgt = os.readlink(l)
                state = 'ok' if l.exists() else 'broken'
                note = tgt if l.exists() else f'{tgt} (target unreachable — volume down)'
            else:
                state, note = 'ok', 'real dir'
            row('ros2', f'src/{l.name}', state, note)
        if not links:
            row('ros2', 'src', 'warn', 'empty')
    row('ros2', 'install/', 'ok' if (ROS2_WS / 'install').is_dir() else 'missing',
        'build products (self-contained for reading)')
    row('ros2', 'RS URDF', 'ok' if exists(RS_URDF) else 'missing', str(RS_URDF))

    # ---------- conda envs + deps ----------
    deps = {
        'rebot': ('pyorbbecsdk', 'motorbridge', 'cv2'),
        'rebot-ros': ('pinocchio', 'rclpy', 'matplotlib'),
    }
    for env, mods in deps.items():
        py = ENVS / env / 'bin/python'
        if not py.exists():
            row('conda', env, 'missing', '')
            continue
        bad = []
        for m in mods:
            rc, _ = sh(f'"{py}" -c "import {m}"')
            if rc != 0:
                bad.append(m)
        row('conda', env, 'ok' if not bad else 'warn',
            'deps ok' if not bad else f'missing: {", ".join(bad)}')

    # ---------- cameras / CAN ----------
    byid = Path('/dev/v4l/by-id')
    insta = gem = None
    if byid.is_dir():
        for d in byid.iterdir():
            if 'Insta360' in d.name:
                insta = str(d)
            if 'Gemini' in d.name or 'Orbbec' in d.name:
                gem = str(d)
    row('hw', 'Insta360 (global)', 'ok' if insta else 'missing', insta or '')
    row('hw', 'Gemini 305 (wrist)', 'ok' if gem else 'missing', gem or '')
    rc, out = sh('ip -d link show can0 2>/dev/null')
    can_up = 'state UP' in out
    row('hw', 'can0', 'ok' if can_up else ('warn' if rc == 0 and out else 'missing'),
        'UP 1Mbps' if can_up else (out.splitlines()[0] if out else 'no CAN iface'))
    # ---------- estop evdev (2026-11-22 --side S6 task book T1) ----------
    # Ctrl+Space reads /dev/input/event* via utils/estop.py's
    # _keyboard_event_nodes — import it lazily so a missing mirror tree or
    # import failure degrades to a warn row instead of breaking the check.
    kbd_nodes: list = []
    try:
        if str(PROJECT / 'reference' / 'reBot-DevArm-Grasp') not in sys.path:
            sys.path.insert(0, str(PROJECT / 'reference' / 'reBot-DevArm-Grasp'))
        from utils.estop import _keyboard_event_nodes  # noqa: E402
        kbd_nodes = _keyboard_event_nodes()
    except Exception:
        kbd_nodes = []
    if kbd_nodes and all(os.access(p, os.R_OK) for p in kbd_nodes):
        row('hw', 'estop evdev (Ctrl+Space)', 'ok',
            f'{len(kbd_nodes)} kbd node(s) readable')
    else:
        row('hw', 'estop evdev (Ctrl+Space)', 'warn',
            'no read access on /dev/input/event* — run: '
            'sudo usermod -aG input $USER && re-login')

    # ---------- camera tools / launcher ----------
    row('aux', 'camera_tools/', 'ok' if CAMERA_TOOLS.is_dir() else 'missing',
        'backup copies made during volume outage')
    row('aux', 'cam3view.sh', 'ok' if CAM3VIEW.exists() else 'missing',
        'gstreamer 3-view (no python env needed)')
    row('aux', 'sam2 weights', 'ok' if exists('/home/knox/models/sam2/sam2.1_hiera_tiny.pt')
        else 'missing', 'sam2 package NOT installed in any env')

    # ---------- git ----------
    for d in (PROJECT if mounted else None, STAGING, CAMERA_TOOLS, ROS2_WS):
        if d is None:
            continue
        # -c safe.directory avoids global-config writes on NTFS mounts while
        # still letting us distinguish "no repo" from "ownership-blocked".
        rc, out = sh([_git_bin(), '-c', f'safe.directory={d}',
                      '-C', str(d), 'rev-parse', '--is-inside-work-tree'])
        if rc == 0:
            rc2, st = sh([_git_bin(), '-c', f'safe.directory={d}', '-C', str(d),
                          'status', '--porcelain=v2', '--branch'], timeout=8)
            head = next((l for l in st.splitlines()
                         if l.startswith('# branch.oid')), '')
            note = ('repo, commits pending (initial)' if 'initial' in head
                    else 'repo')
            row('git', d.name, 'ok', note)
        elif (d / '.git').is_dir():
            row('git', d.name, 'warn', '.git exists but git cannot read it')
        else:
            row('git', d.name, 'plain', 'not a repo')

    # ---------- print ----------
    print(f'{"group":8} {"item":24} {"state":8} detail')
    print('-' * 96)
    worst = 0
    for g, i, s, det in rows:
        mark = {'ok': f'{GREEN}ok{RST}', 'warn': f'{YELLOW}warn{RST}',
                'missing': f'{RED}missing{RST}', 'broken': f'{RED}BROKEN{RST}',
                'plain': f'{DIM}plain{RST}'}[s]
        print(f'{g:8} {i:24} {mark:17} {det}')
        if s in ('missing', 'broken'):
            worst = max(worst, 1)
        elif s == 'warn':
            worst = max(worst, 0)
    print('-' * 96)
    if not mounted:
        print('project volume DOWN: offline work possible (staging + ROS2 '
              'install products); hardware & project-source commands disabled.')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
