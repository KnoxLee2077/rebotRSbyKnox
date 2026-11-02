"""Stick-figure preview of a configuration — matplotlib only, no hardware."""
from __future__ import annotations

import numpy as np

from .model import TCP_FRAME, RobotModel


def render(robot: RobotModel, q6, out: str | None = None,
           title: str | None = None, show: bool = False):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    pts = robot.joint_origins(np.asarray(q6, float))
    chain = ['base_link', 'link1', 'link2', 'link3', 'link6', TCP_FRAME]
    xs = [pts[n][0] for n in chain]
    ys = [pts[n][1] for n in chain]
    zs = [pts[n][2] for n in chain]

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(xs, ys, zs, 'o-', lw=2, ms=6, color='#2266cc', label='links')
    tcp = pts[TCP_FRAME]
    ax.scatter(*tcp, s=120, marker='*', color='#dd3333', label='TCP (gripper_end)')
    T = robot.placement(np.asarray(q6, float), TCP_FRAME)
    for i, c in enumerate(('r', 'g', 'b')):
        ax.quiver(tcp[0], tcp[1], tcp[2],
                  T.rotation[0, i], T.rotation[1, i], T.rotation[2, i],
                  length=0.08, color=c)
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
    ax.set_title(title or 'RS pose preview — model space, not hardware verified')
    lim = 0.45
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(0, 0.7)
    ax.legend()
    if out:
        fig.savefig(out, dpi=120, bbox_inches='tight')
        print(f'[preview] saved {out}')
    if show:
        plt.show()
    plt.close(fig)
    return {n: [float(v) for v in pts[n]] for n in chain}


def render_route(robot: RobotModel, waypoints, a_path: str,
                 target_m=None, show: bool = False):
    """Overlay the evaluated route (seed -> pre -> view) as stick figures.

    Picture of the CHECKED route only — the same joint-linear path the
    path checker sampled. A different executor route is not this picture.
    """
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    chain = ['base_link', 'link1', 'link2', 'link3', 'link6', TCP_FRAME]
    labels = ('seed', 'pregrasp', 'view')
    colors = ('#888888', '#2266cc', '#22aa55')
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    for i, q in enumerate(waypoints):
        pts = robot.joint_origins(np.asarray(q, float))
        lab = labels[i] if i < len(labels) else f'w{i}'
        col = colors[i] if i < len(colors) else '#cc66dd'
        ax.plot([pts[n][0] for n in chain],
                [pts[n][1] for n in chain],
                [pts[n][2] for n in chain],
                'o-', lw=2, ms=5, color=col, label=lab)
        tcp = pts[TCP_FRAME]
        ax.scatter(*tcp, s=90, marker='*', color=col)
        if i:
            prev = robot.joint_origins(np.asarray(waypoints[i - 1], float))
            ax.plot([prev[TCP_FRAME][0], tcp[0]],
                    [prev[TCP_FRAME][1], tcp[1]],
                    [prev[TCP_FRAME][2], tcp[2]],
                    '--', lw=1, color=col)
    if target_m is not None:
        ax.scatter(*target_m, s=140, marker='x', color='#dd3333',
                   label='target point')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
    ax.set_title('checked route preview — offline ranking, not executable')
    lim = 0.45
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(0, 0.7)
    ax.legend()
    fig.savefig(a_path, dpi=120, bbox_inches='tight')
    print(f'[preview] saved {a_path}')
    if show:
        plt.show()
    plt.close(fig)
