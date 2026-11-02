#!/usr/bin/env python3
"""Gemini 305 live view: RGB (left) + depth aligned to RGB (right).

Right panel, tuned for tabletop objects within ~50 cm:
  depth mode  - near=warm/far=cool over --near..--far, beyond --far dim grey,
                shaded by surface slope, white lines on depth edges
  height mode - fits the table plane and colours height above it, so a
                1 cm part stands out even though it is only ~2% nearer

Click anywhere on either panel to probe that pixel: the terminal and the
overlay show its depth Z and camera-frame XYZ in millimetres (from the color
intrinsics, since depth is aligned to color).
Keys: m depth/height mode, t lock the table plane at the clicked spot
      (click bare table first; t again unlocks), e edges, f depth filters,
      b blend with RGB, c re-centre probe, q/Esc quit.

    python3 scripts/rs_cam_view.py            # live window
    python3 scripts/rs_cam_view.py --once out # save out_rgb.png, out_depth.png,
                                              # out_depth_mm.npy (aligned), out_intrinsics.json

Run it next to `rs_bringup.py stand --cam --allow-motion`; the arm process
launches this for you.
"""
import argparse
import json
import sys
import time

import cv2
import numpy as np
from pyorbbecsdk import AlignFilter, Config, OBFormat, OBSensorType, OBStreamType, Pipeline

# Median over this window (ignoring holes) so one bad pixel does not decide Z.
PROBE_HALF = 3
# Edge-preserving smoothing, temporal smoothing, then hole filling.
FILTER_NAMES = ("SpatialAdvancedFilter", "TemporalFilter", "HoleFillingFilter")
# Height mode: points this close to the fitted plane are the table.
TABLE_TOL_MM = 4.0
HEIGHT_TOP_MM = 60.0
PLANE_EVERY = 5
# A depth step is an edge when the Laplacian beats this many mm, scaled with
# distance because stereo noise grows with Z.
EDGE_MM = 8.0
EDGE_REL = 0.02
# Edge specks smaller than this many pixels are stereo noise, not outlines.
EDGE_MIN_PX = 40
# Shading uses a wider blur than colour so stereo noise does not hammer the table.
SHADE_BLUR = 15
SHADE_WEIGHT = 0.35
# 't' fits the table from this window around the probe instead of the frame.
TABLE_PICK_HALF = 75


def _start(pipe: Pipeline):
    config = Config()
    for st in (OBStreamType.COLOR_STREAM, OBStreamType.DEPTH_STREAM):
        try:
            config.enable_stream(st)
        except Exception as exc:
            raise SystemExit(f"cannot enable {st}: {exc}") from None
    try:
        from pyorbbecsdk import OBFrameAggregateOutputMode
        config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    except Exception:
        pass
    try:
        # Same-instant color+depth, so alignment holds while the arm moves.
        pipe.enable_frame_sync()
    except Exception as exc:
        print(f"[cam] frame sync unavailable ({exc})", flush=True)
    pipe.start(config)


def _depth_filters(pipe: Pipeline) -> list:
    try:
        sensor = pipe.get_device().get_sensor(OBSensorType.DEPTH_SENSOR)
        chosen = [f for f in sensor.get_recommended_filters() if f.get_name() in FILTER_NAMES]
    except Exception as exc:
        print(f"[cam] depth filters unavailable ({exc})", flush=True)
        return []
    for f in chosen:
        f.enable(True)
    return chosen


def _color_bgr(frame) -> np.ndarray | None:
    data = np.asarray(frame.get_data(), dtype=np.uint8)
    fmt, w, h = frame.get_format(), frame.get_width(), frame.get_height()
    if fmt == OBFormat.MJPG:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if fmt == OBFormat.RGB:
        return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if fmt == OBFormat.BGR:
        return data.reshape(h, w, 3)
    if fmt == OBFormat.YUYV or fmt == getattr(OBFormat, "YUY2", None):
        return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
    if fmt == OBFormat.UYVY:
        return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
    if fmt == OBFormat.NV12:
        return cv2.cvtColor(data.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
    return None


def _depth_mm(frame) -> np.ndarray | None:
    raw = np.frombuffer(frame.get_data(), dtype=np.uint16)
    try:
        raw = raw.reshape(frame.get_height(), frame.get_width())
    except ValueError:
        return None
    # Raw units are not mm on this camera (0.1 mm); the scale converts them.
    return raw.astype(np.float32) * float(frame.get_depth_scale() or 1.0)


def _intrinsics(color_frame) -> dict | None:
    try:
        k = color_frame.get_stream_profile().as_video_stream_profile().get_intrinsic()
        return {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "width": k.width, "height": k.height}
    except Exception:
        return None


_RAY_CACHE: dict = {}


def _rays(shape, k: dict):
    """Per-pixel (x/z, y/z) for the color intrinsics rescaled to shape."""
    key = (shape, k["fx"], k["fy"], k["cx"], k["cy"])
    if key not in _RAY_CACHE:
        h, w = shape
        sx, sy = w / k["width"], h / k["height"]
        u = (np.arange(w, dtype=np.float32) - k["cx"] * sx) / (k["fx"] * sx)
        v = (np.arange(h, dtype=np.float32) - k["cy"] * sy) / (k["fy"] * sy)
        _RAY_CACHE.clear()
        _RAY_CACHE[key] = (np.broadcast_to(u, (h, w)), np.broadcast_to(v[:, None], (h, w)), k["fx"] * sx)
    return _RAY_CACHE[key]


def _probe(mm: np.ndarray, u: int, v: int, k: dict | None):
    h, w = mm.shape
    patch = mm[max(0, v - PROBE_HALF):min(h, v + PROBE_HALF + 1),
               max(0, u - PROBE_HALF):min(w, u + PROBE_HALF + 1)]
    good = patch[patch > 0]
    if good.size == 0:
        return None, None
    z = float(np.median(good))
    if k is None:
        return z, None
    rx, ry, _ = _rays(mm.shape, k)
    return z, (float(rx[v, u]) * z, float(ry[v, u]) * z, z)


def _smooth(mm: np.ndarray, ksize: int = 5):
    """Hole-aware blur: average only measured pixels, so holes do not drag Z to 0."""
    valid = (mm > 0).astype(np.float32)
    num = cv2.GaussianBlur(mm, (ksize, ksize), 0)
    den = cv2.GaussianBlur(valid, (ksize, ksize), 0)
    return num / np.maximum(den, 1e-3), den > 0.3


def _shade(z: np.ndarray, fx: float) -> np.ndarray:
    """Hill shading from the surface slope, lit from the upper left."""
    px = np.maximum(z, 1.0) / fx  # mm covered by one pixel at that depth
    nx = -cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * px)
    ny = -cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * px)
    lit = (-0.5 * nx - 0.5 * ny + 0.707) / np.sqrt(nx * nx + ny * ny + 1.0)
    return np.clip(lit / 0.707, 0.0, 1.0)


def _edges(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    # The Laplacian is ~0 on any plane however tilted, and spikes at steps.
    lap = np.abs(cv2.Laplacian(z, cv2.CV_32F, ksize=3))
    edge = (lap > np.maximum(EDGE_MM, EDGE_REL * z)) & cv2.erode(valid.astype(np.uint8), None).astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(edge.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= EDGE_MIN_PX
    return keep[labels]


def _fit_plane(mm: np.ndarray, k: dict, far: float, rng, roi=None) -> tuple | None:
    """RANSAC the dominant plane among points nearer than far (the table).
    roi=(u, v) restricts the fit to a window around that pixel."""
    sel = (mm > 0) & (mm < far)
    if roi is not None:
        u, v = roi
        win = np.zeros_like(sel)
        win[max(0, v - TABLE_PICK_HALF):v + TABLE_PICK_HALF + 1,
            max(0, u - TABLE_PICK_HALF):u + TABLE_PICK_HALF + 1] = True
        sel &= win
    vs, us = np.nonzero(sel)
    if us.size < 800:
        return None
    pick = rng.choice(us.size, size=min(4000, us.size), replace=False)
    rx, ry, _ = _rays(mm.shape, k)
    z = mm[vs[pick], us[pick]]
    pts = np.stack((rx[vs[pick], us[pick]] * z, ry[vs[pick], us[pick]] * z, z), axis=1)
    best, best_count = None, 0
    for _ in range(120):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        inliers = np.abs(pts @ n - n @ a) < TABLE_TOL_MM
        count = int(inliers.sum())
        if count > best_count:
            best, best_count = inliers, count
    if best is None or best_count < 0.25 * len(pts):
        return None
    inl = pts[best]
    centre = inl.mean(axis=0)
    n = np.linalg.svd(inl - centre, full_matrices=False)[2][-1]
    d = -float(n @ centre)
    # Orient so the camera side is positive: objects on the table read > 0.
    return (n, d) if d > 0 else (-n, -d)


def _colorize(t: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap((np.clip(t, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _render(mm, k, args, mode, plane, show_edges):
    z, valid = _smooth(mm)
    fx = _rays(mm.shape, k)[2] if k else 400.0
    shade = _shade(_smooth(mm, SHADE_BLUR)[0], fx)
    grey = (40 + 110 * shade).astype(np.uint8)
    far_mask = valid & (z > args.far)
    height = None
    if mode == "height" and plane is not None and k is not None:
        rx, ry, _ = _rays(mm.shape, k)
        n, d = plane
        height = z * (n[0] * rx + n[1] * ry + n[2]) + d
        col = _colorize(0.15 + 0.85 * height / HEIGHT_TOP_MM)
        # Display band a bit wider than the fit band so stereo noise stays grey.
        table = height < 1.5 * TABLE_TOL_MM
        col[table] = np.repeat(grey[table, None], 3, axis=1)
    else:
        # Near = warm, far = cool: objects nearer than the table pop out.
        col = _colorize(1.0 - (z - args.near) / (args.far - args.near))
    col = (col.astype(np.float32) * ((1.0 - SHADE_WEIGHT) + SHADE_WEIGHT * shade)[..., None]).astype(np.uint8)
    col[far_mask] = np.repeat((grey[far_mask] * 0.5).astype(np.uint8)[:, None], 3, axis=1)
    if show_edges:
        col[_edges(z, valid) & ~far_mask] = (255, 255, 255)
    col[~valid] = 0
    return col, height


def _legend(img, mode, args, plane_ok):
    h, w = img.shape[:2]
    x0, y0, bw, bh = 12, h - 34, min(260, w - 24), 12
    bar = _colorize(np.linspace(0, 1, bw)[None, :].repeat(bh, 0))
    img[y0:y0 + bh, x0:x0 + bw] = bar
    if mode == "height":
        lo, hi = "table" if plane_ok else "no table found", f"+{HEIGHT_TOP_MM:.0f}mm"
    else:
        lo, hi = f"{args.far:.0f}mm", f"{args.near:.0f}mm"
    for text, x in ((lo, x0), (hi, x0 + bw - 60)):
        cv2.putText(img, text, (x, y0 + bh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, text, (x, y0 + bh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def _mark(img, u, v, text):
    cv2.drawMarker(img, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 28, 3)
    cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 28, 1)
    org = (min(u + 12, img.shape[1] - 330), max(v - 12, 30))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--once", metavar="PREFIX", help="grab one aligned frame pair, save files, exit")
    # Gemini 305 is a wrist-mount close-range camera: 4-100cm, ideal 7-50cm.
    ap.add_argument("--near", type=float, default=100.0, help="depth colour span near end, mm")
    ap.add_argument("--far", type=float, default=500.0, help="depth colour span far end, mm; beyond is grey")
    ap.add_argument("--scale", type=float, default=0.5, help="window scale (default 0.5)")
    ap.add_argument("--stack", action="store_true", help="stack RGB above depth instead of side-by-side")
    ap.add_argument("--mode", choices=("depth", "height"), default="depth", help="right panel at start")
    ap.add_argument("--raw", action="store_true", help="start with the depth filters off")
    ap.add_argument("--preset", help="camera preset to load first, e.g. 'Close-Range' (4cm min-z) or 'Default'")
    args = ap.parse_args()
    if not args.far > args.near:
        raise SystemExit("--far must be greater than --near")

    pipe = Pipeline()
    _start(pipe)
    if args.preset:
        try:
            dev = pipe.get_device()
            presets = dev.get_available_camera_preset_list()
            names = [presets.get_name(i) for i in range(presets.get_count())]
            match = next((n for n in names if args.preset.lower() in n.lower()), None)
            if match is None:
                raise SystemExit(f"no preset like {args.preset!r}; available: {names}")
            dev.load_camera_preset(match)
            print(f"[cam] preset {match!r} loaded", flush=True)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"[cam] preset failed ({exc}); keeping current", flush=True)
    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
    filters = _depth_filters(pipe)
    use_filters = bool(filters) and not args.raw

    win = "gemini305 rgb | depth (aligned)"
    state = {"uv": None, "panel": (1, 1), "clicked": False}

    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        pw, ph = state["panel"]
        xi, yi = int(x / args.scale), int(y / args.scale)
        u, v = (xi, yi % ph) if args.stack else (xi % pw, yi)
        state["uv"] = (min(max(u, 0), pw - 1), min(max(v, 0), ph - 1))
        state["clicked"] = True

    if not args.once:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, on_mouse)
    print(
        "[cam] streaming, depth aligned to RGB. Click to probe; "
        "m depth/height, t lock table at click, e edges, f filters, b blend, c centre, q quits.",
        flush=True,
    )
    mode, show_edges, blend, sized = args.mode, True, False, False
    plane, plane_age, plane_locked = None, PLANE_EVERY, False
    rng = np.random.default_rng(0)
    # --once waits out auto-exposure and fills the temporal filter first.
    warmup = 15 if args.once else 0
    try:
        last_info = time.monotonic()
        while True:
            frames = pipe.wait_for_frames(1000)
            if frames is None:
                continue
            frames = align.process(frames)
            if frames is None:
                continue
            frames = frames.as_frame_set()
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if color is None or depth is None:
                continue
            if use_filters:
                for f in filters:
                    out = f.process(depth)
                    if out is not None:
                        depth = out.as_depth_frame()
            if warmup > 0:
                warmup -= 1
                continue
            rgb = _color_bgr(color)
            mm = _depth_mm(depth)
            if rgb is None or mm is None:
                continue
            h, w = rgb.shape[:2]
            if mm.shape != (h, w):
                mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
            k = _intrinsics(color)
            state["panel"] = (w, h)
            if state["uv"] is None:
                state["uv"] = (w // 2, h // 2)
            u, v = state["uv"]

            if mode == "height" and k is not None and not plane_locked:
                plane_age += 1
                if plane is None or plane_age >= PLANE_EVERY:
                    plane_age = 0
                    plane = _fit_plane(mm, k, args.far, rng) or plane
            vis, height = _render(mm, k, args, mode, plane, show_edges)
            if blend:
                vis = cv2.addWeighted(rgb, 0.5, vis, 0.5, 0)

            z, xyz = _probe(mm, u, v, k)
            label = "no depth here" if z is None else f"Z {z:.0f} mm"
            if z is not None and height is not None:
                label += f"  H {float(height[v, u]):+.0f}"
            now = time.monotonic()
            if state["clicked"] or now - last_info > 1.0:
                last_info = now
                in_range = np.count_nonzero((mm > 0) & (mm <= args.far))
                where = "clicked" if state["clicked"] else "probe"
                text = f"[cam] {where} ({u},{v}) "
                text += label if xyz is None else (
                    f"X {xyz[0]:+6.0f}  Y {xyz[1]:+6.0f}  Z {xyz[2]:6.0f} mm"
                    + (f"  H {float(height[v, u]):+5.0f} mm above table" if height is not None else "")
                )
                print(f"{text}  within {args.far:.0f}mm {100.0 * in_range / mm.size:3.0f}%", flush=True)
                state["clicked"] = False

            title = ("height above table" + (" (locked)" if plane_locked else "")
                     if mode == "height" else "depth->RGB") + (
                "" if use_filters else " raw"
            )
            if args.once:
                _legend(vis, mode, args, plane is not None)
                cv2.imwrite(f"{args.once}_rgb.png", rgb)
                cv2.imwrite(f"{args.once}_depth.png", vis)
                np.save(f"{args.once}_depth_mm.npy", mm)
                with open(f"{args.once}_intrinsics.json", "w") as fh:
                    json.dump({"color": k, "depth_aligned_to": "color", "unit": "mm"}, fh, indent=2)
                print(f"[cam] saved {args.once}_rgb.png _depth.png _depth_mm.npy _intrinsics.json", flush=True)
                return 0

            for img in (rgb, vis):
                _mark(img, u, v, label)
            _legend(vis, mode, args, plane is not None)
            cv2.putText(rgb, "RGB", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(vis, title, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
            cv2.putText(vis, title, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            view = np.vstack((rgb, vis)) if args.stack else np.hstack((rgb, vis))
            if args.scale != 1.0:
                view = cv2.resize(view, None, fx=args.scale, fy=args.scale)
            if not sized:
                cv2.resizeWindow(win, view.shape[1], view.shape[0])
                sized = True
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if key == ord("m"):
                mode = "height" if mode == "depth" else "depth"
                plane, plane_age, plane_locked = None, PLANE_EVERY, False
                if mode == "height" and k is None:
                    print("[cam] no intrinsics; height mode unavailable", flush=True)
                    mode = "depth"
            elif key == ord("t") and k is not None:
                # Fit the table around the probe and keep it until m or t again.
                if plane_locked:
                    plane, plane_age, plane_locked = None, PLANE_EVERY, False
                    print("[cam] table plane unlocked; auto-fitting again", flush=True)
                else:
                    picked = _fit_plane(mm, k, args.far, rng, roi=(u, v))
                    if picked is None:
                        print("[cam] no flat table around the probe; click on bare table first", flush=True)
                    else:
                        plane, plane_locked, mode = picked, True, "height"
                        print(f"[cam] table plane locked from ({u},{v})", flush=True)
            elif key == ord("e"):
                show_edges = not show_edges
            elif key == ord("f") and filters:
                use_filters = not use_filters
                print(f"[cam] depth filters {'on' if use_filters else 'off'}", flush=True)
            elif key == ord("b"):
                blend = not blend
            elif key == ord("c"):
                state["uv"] = (w // 2, h // 2)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
