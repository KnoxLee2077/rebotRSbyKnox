"""Redraw Fig. 1 to match the original schematic, with the view cone on the object."""

from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).with_name("fig1-camera-manipulator.svg")

W, H = 1120, 900


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def mul(a, s):
    return (a[0] * s, a[1] * s)


def vlen(a):
    return math.hypot(a[0], a[1])


def norm(a):
    n = vlen(a) or 1.0
    return (a[0] / n, a[1] / n)


def fmt(p):
    return f"{p[0]:.1f},{p[1]:.1f}"


def poly(points, **kw):
    attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    pts = " ".join(fmt(p) for p in points)
    return f'<polygon points="{pts}" {attrs}/>'


def line(a, b, **kw):
    attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return (
        f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" {attrs}/>'
    )


def circle(c, r, **kw):
    attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<circle cx="{c[0]:.1f}" cy="{c[1]:.1f}" r="{r:.1f}" {attrs}/>'


def path(d, **kw):
    attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<path d="{d}" {attrs}/>'


def text(s, x, y, **kw):
    attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" {attrs}>{s}</text>'


def table_pt(u, v):
    """Table top plane. u: left→right, v: front→back."""
    x = 150 + u * 390 + v * 40
    y = 552 + u * 2 - v * 32
    return (x, y)


def rotated(center, local, deg):
    ang = math.radians(deg)
    ca, sa = math.cos(ang), math.sin(ang)
    x, y = local
    return (center[0] + x * ca - y * sa, center[1] + x * sa + y * ca)


def link_poly(p, q, w0, w1):
    ang = math.atan2(q[1] - p[1], q[0] - p[0])
    sa, ca = math.sin(ang), math.cos(ang)
    n0 = (-sa * w0 / 2, ca * w0 / 2)
    n1 = (-sa * w1 / 2, ca * w1 / 2)
    return [add(p, n0), add(q, n1), sub(q, n1), sub(p, n0)]


def arrow_head(tip, direction, size=10):
    d = norm(direction)
    n = (-d[1], d[0])
    base = sub(tip, mul(d, size))
    return [tip, add(base, mul(n, size * 0.42)), sub(base, mul(n, size * 0.42))]


def axis_arrow(origin, direction, length, color):
    d = mul(norm(direction), length)
    tip = add(origin, d)
    parts = [line(origin, tip, stroke=color, stroke_width="2.6", stroke_linecap="round")]
    parts.append(poly(arrow_head(tip, d, 11), fill=color, stroke=color, stroke_width="0.6"))
    return "".join(parts), tip


def frame(origin, x_dir, y_dir, z_dir, name, name_at, length=46):
    parts = []
    # Draw z first so x/y sit on top when they meet at the origin.
    for direction, color in ((z_dir, "#2f6bff"), (x_dir, "#e23a2b"), (y_dir, "#1f9d45")):
        seg, _tip = axis_arrow(origin, direction, length, color)
        parts.append(seg)
    parts.append(
        circle(origin, 2.4, fill="#222", stroke="none")
    )
    parts.append(
        text(
            name,
            name_at[0],
            name_at[1],
            fill="#111",
            font_family="Times New Roman, Times, serif",
            font_style="italic",
            font_size="23",
            text_anchor="middle",
        )
    )
    return "".join(parts)


def side(u0, u1, v0, v1, height):
    b00, b10 = table_pt(u0, v0), table_pt(u1, v0)
    b01, b11 = table_pt(u0, v1), table_pt(u1, v1)
    up = (0, -height)
    return {
        "b00": b00,
        "b10": b10,
        "b01": b01,
        "b11": b11,
        "t00": add(b00, up),
        "t10": add(b10, up),
        "t01": add(b01, up),
        "t11": add(b11, up),
    }


def in_triangle(p, a, b, c):
    def cross(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1, d2, d3 = cross(p, a, b), cross(p, b, c), cross(p, c, a)
    has_neg = d1 < -0.5 or d2 < -0.5 or d3 < -0.5
    has_pos = d1 > 0.5 or d2 > 0.5 or d3 > 0.5
    return not (has_neg and has_pos)


def main():
    # Box is centered on the table. The cone base is the front edge of the
    # table, wider than the box, so the whole object sits inside the beam.
    box = side(0.30, 0.60, 0.14, 0.72, 56)
    # Lens is the optical center, on the front face of the camera box.
    lens = (416, 180)
    foot_l = table_pt(0.04, 0.0)
    foot_r = table_pt(0.90, 0.0)
    outside = [
        name
        for name in ("b00", "b10", "b01", "b11", "t00", "t10", "t01", "t11")
        if not in_triangle(box[name], lens, foot_l, foot_r)
    ]
    if outside:
        raise SystemExit(f"object outside view cone: {outside} lens={lens}")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
        '<line x1="0" y1="0" x2="0" y2="7" stroke="#222" stroke-width="1"/>',
        "</pattern>",
        '<marker id="leader" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#222"/>',
        "</marker>",
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
    ]

    # Ground under the robot only.
    parts.append('<rect x="748" y="676" width="304" height="16" fill="url(#hatch)"/>')
    parts.append(line((736, 692), (1064, 692), stroke="#222", stroke_width="1.6"))

    # Table slab.
    tf0, tf1 = table_pt(0, 0), table_pt(1, 0)
    tb1, tb0 = table_pt(1, 1), table_pt(0, 1)
    thick = (0, 16)
    parts.append(poly([tf0, tf1, tb1, tb0], fill="#fbfbfb", stroke="none"))
    parts.append(
        poly([tf0, tf1, add(tf1, thick), add(tf0, thick)], fill="#fff", stroke="none")
    )
    # Legs and floor line.
    for u in (0.10, 0.84):
        top = add(table_pt(u, 0), thick)
        x = top[0]
        parts.append(
            poly(
                [(x, top[1]), (x + 16, top[1]), (x + 16, 692), (x, 692)],
                fill="#fff",
                stroke="#222",
                stroke_width="1.8",
                stroke_linejoin="round",
            )
        )
    parts.append(line((140, 692), (590, 692), stroke="#222", stroke_width="1.6"))

    # View cone: apex at the lens, base wider than the object and on the table.
    parts.append(
        poly(
            [lens, foot_l, foot_r],
            fill="#c5c8cc",
            fill_opacity="0.38",
            stroke="none",
        )
    )
    parts.append(line(lens, foot_l, stroke="#9aa0a6", stroke_width="1.3"))
    parts.append(line(lens, foot_r, stroke="#9aa0a6", stroke_width="1.3"))

    # Table edges on top of the cone so the slab stays sharp.
    parts.append(
        poly(
            [tf0, tf1, tb1, tb0],
            fill="none",
            stroke="#222",
            stroke_width="2",
            stroke_linejoin="round",
        )
    )
    parts.append(
        poly(
            [tf0, tf1, add(tf1, thick), add(tf0, thick)],
            fill="none",
            stroke="#222",
            stroke_width="2",
            stroke_linejoin="round",
        )
    )
    parts.append(line(add(tf0, thick), add(tb0, thick), stroke="#222", stroke_width="2"))

    # Object: right side, front, top. Bottom sits on the table plane.
    parts.append(poly([box["t10"], box["b10"], box["b11"], box["t11"]], fill="#efefef", stroke="#222", stroke_width="2", stroke_linejoin="round"))
    parts.append(poly([box["t00"], box["t10"], box["b10"], box["b00"]], fill="#fff", stroke="#222", stroke_width="2", stroke_linejoin="round"))
    parts.append(poly([box["t00"], box["t10"], box["t11"], box["t01"]], fill="#f7f7f7", stroke="#222", stroke_width="2", stroke_linejoin="round"))

    # Robot. Shoulder joint sits above the pedestal cap, not inside it.
    j1 = (900, 448)
    j2 = (762, 318)
    j3 = (708, 206)
    stroke = dict(fill="#fff", stroke="#222", stroke_width="2", stroke_linejoin="round")

    parts.append(poly([(846, 512), (954, 512), (954, 640), (846, 640)], **stroke))
    parts.append('<ellipse cx="900" cy="512" rx="54" ry="14" fill="#fff" stroke="#222" stroke-width="2"/>')
    parts.append(poly(link_poly((900, 512), j1, 22, 22), **stroke))
    parts.append(poly([(748, 626), (1052, 626), (1052, 668), (748, 668)], **stroke))
    parts.append(line((748, 646), (1052, 646), stroke="#222", stroke_width="1.4"))
    for bx in (782, 1018):
        parts.append(circle((bx, 647), 4.2, fill="#fff", stroke="#222", stroke_width="1.5"))

    parts.append(poly(link_poly(j1, j2, 44, 36), **stroke))
    parts.append(poly(link_poly(j2, j3, 34, 28), **stroke))

    def joint(c, r):
        parts.append(circle(c, r, fill="#fff", stroke="#222", stroke_width="2"))
        parts.append(circle(c, r * 0.34, fill="none", stroke="#222", stroke_width="1.6"))

    joint(j1, 28)
    joint(j2, 24)
    joint(j3, 16)

    # Gripper to the right of the camera, camera drawn last so the housing stays whole.
    parts.append(poly([(404, 146), (548, 118), (572, 184), (428, 212)], **stroke))
    parts.append(poly(link_poly(j3, (600, 162), 18, 16), **stroke))
    parts.append(poly([(548, 150), (616, 138), (628, 176), (560, 188)], **stroke))
    parts.append(poly([(558, 180), (574, 178), (566, 246), (550, 248)], **stroke))
    parts.append(poly([(592, 174), (608, 172), (600, 248), (584, 250)], **stroke))
    parts.append(circle((468, 136), 5.4, fill="#fff", stroke="#222", stroke_width="1.6"))
    parts.append(circle((508, 128), 5.4, fill="#fff", stroke="#222", stroke_width="1.6"))
    parts.append(circle(lens, 15, fill="#fff", stroke="#222", stroke_width="2.2"))
    parts.append(circle(lens, 7.5, fill="#222", stroke="none"))
    parts.append(circle(add(lens, (-2.4, -2.6)), 2, fill="#fff", stroke="none"))

    # Transform arcs sit in the open regions, arrow at each end.
    # B: camera → object, outside the cone on the left.
    b0, b1, b2 = (392, 246), (96, 372), (148, 518)
    parts.append(
        path(
            f"M {b0[0]} {b0[1]} Q {b1[0]} {b1[1]} {b2[0]} {b2[1]}",
            fill="none",
            stroke="#222",
            stroke_width="1.7",
            stroke_dasharray="7 6",
            stroke_linecap="round",
        )
    )
    # Tangents of a quadratic at the ends point along end-control.
    parts.append(poly(arrow_head(b0, sub(b0, b1), 12), fill="#222"))
    parts.append(poly(arrow_head(b2, sub(b2, b1), 12), fill="#222"))
    parts.append(
        text(
            "B",
            132,
            392,
            fill="#111",
            font_family="Times New Roman, Times, serif",
            font_style="italic",
            font_size="26",
            text_anchor="middle",
        )
    )

    # A: base → end-effector, through the bay under the forearm.
    a0, a1, a2 = (836, 590), (720, 460), (690, 310)
    parts.append(
        path(
            f"M {a0[0]} {a0[1]} Q {a1[0]} {a1[1]} {a2[0]} {a2[1]}",
            fill="none",
            stroke="#222",
            stroke_width="1.7",
            stroke_dasharray="7 6",
            stroke_linecap="round",
        )
    )
    parts.append(poly(arrow_head(a0, sub(a0, a1), 12), fill="#222"))
    parts.append(poly(arrow_head(a2, sub(a2, a1), 12), fill="#222"))
    parts.append(
        text(
            "A",
            760,
            400,
            fill="#111",
            font_family="Times New Roman, Times, serif",
            font_style="italic",
            font_size="26",
            text_anchor="middle",
        )
    )

    # Coordinate frames. Same convention at the base and the object:
    # x red toward the viewer, y green to the right, z blue up.
    # Camera and flange frames are tilted with the tool, and kept apart.
    t_origin = box["t00"]
    front = sub(box["t10"], box["t00"])
    parts.append(
        frame(
            t_origin,
            (-0.62, 0.78),
            front,
            (0, -1),
            "{T}",
            (t_origin[0] + 36, t_origin[1] - 62),
            length=42,
        )
    )
    parts.append(
        frame(
            (804, 618),
            (-0.42, 0.9),
            (1, 0.02),
            (0, -1),
            "{B}",
            (756, 598),
            length=44,
        )
    )
    parts.append(
        frame(
            lens,
            (0.12, 1),
            (0.95, -0.28),
            (-0.55, -0.84),
            "{C}",
            (lens[0] - 38, lens[1] + 48),
            length=36,
        )
    )
    parts.append(
        frame(
            (648, 286),
            (0.45, 0.9),
            (1, -0.05),
            (0, -1),
            "{E}",
            (706, 278),
            length=32,
        )
    )

    # Labels.
    parts.append(
        text(
            "RGB-D 相机",
            292,
            112,
            fill="#111",
            font_family="Microsoft YaHei, SimHei, sans-serif",
            font_size="24",
            text_anchor="middle",
        )
    )
    parts.append(
        line((236, 116), (455, 140), stroke="#222", stroke_width="1.3", marker_end="url(#leader)")
    )
    parts.append(
        line((340, 120), (500, 128), stroke="#222", stroke_width="1.3", marker_end="url(#leader)")
    )
    parts.append(
        text(
            "目标物体",
            345,
            648,
            fill="#111",
            font_family="Microsoft YaHei, SimHei, sans-serif",
            font_size="22",
            text_anchor="middle",
        )
    )

    parts.append(
        text(
            "图 1　相机-机械臂系统空间变换关系示意图",
            W / 2,
            790,
            fill="#111",
            font_family="SimSun, Songti SC, serif",
            font_size="26",
            text_anchor="middle",
        )
    )
    parts.append(
        text(
            "Fig. 1　Spatial transformation relationship of the camera-manipulator system",
            W / 2,
            832,
            fill="#111",
            font_family="Times New Roman, Times, serif",
            font_size="22",
            text_anchor="middle",
        )
    )
    parts.append("</svg>")
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
