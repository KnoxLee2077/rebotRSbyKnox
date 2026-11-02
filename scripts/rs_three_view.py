#!/usr/bin/env python3
"""Camera-only preview: Insta360 global + Gemini RGB + aligned metric depth."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

# Keep this image viewer's pixel size predictable on the HiDPI desktop.
os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'] = '0'
os.environ['QT_ENABLE_HIGHDPI_SCALING'] = '0'
os.environ['QT_SCALE_FACTOR'] = '1'
import cv2
import numpy as np
import rs_cam_view as depth_view
from pyorbbecsdk import AlignFilter, OBStreamType, Pipeline


class GlobalCamera:
    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.frame = None
        self.timestamp = 0.0
        self.error = None
        self.fps = 0.0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            self.read_session()
            self.stop.wait(2)

    def read_session(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open Insta360: {self.device}")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            count, start = 0, time.monotonic()
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Insta360 frame read failed")
                now = time.monotonic()
                count += 1
                with self.lock:
                    self.frame, self.timestamp = frame, now
                    self.error = None
                    if now - start >= 1:
                        self.fps = count / (now - start)
                        start, count = now, 0
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
        finally:
            cap.release()

    def latest(self):
        with self.lock:
            return self.frame, self.timestamp, self.fps, self.error

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)


def find_insta():
    paths = sorted(Path('/dev/v4l/by-id').glob('*Insta360*video-index0'))
    if not paths:
        raise RuntimeError('Insta360 not found; connect it in webcam mode or use --insta-device')
    return str(paths[0])


def tile(frame, title, width, height):
    panel = np.full((height + 36, width, 3), 24, np.uint8)
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    rw, rh = round(w * scale), round(h * scale)
    x, y = (width - rw) // 2, 36 + (height - rh) // 2
    panel[y:y + rh, x:x + rw] = cv2.resize(frame, (rw, rh))
    cv2.putText(panel, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (230, 230, 230), 1)
    return panel, (x, y, rw, rh, w, h)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--insta-device')
    ap.add_argument('--near', type=float, default=100)
    ap.add_argument('--far', type=float, default=500)
    ap.add_argument('--panel-width', type=int, default=480)
    ap.add_argument('--once', help='save a three-view image and data to this prefix, then exit')
    ap.add_argument('--health-file', type=Path, help='publish fresh-frame timestamps for the motor supervisor')
    ap.add_argument('--snapshot-dir', default=str(Path.home() / 'Pictures' / 'rebot-cameras'))
    args = ap.parse_args()
    if args.far <= args.near or args.panel_width < 200:
        ap.error('require far > near and panel-width >= 200')
    camera = GlobalCamera(args.insta_device or find_insta())
    pipe = Pipeline()
    started = False
    win = 'reBot cameras - Wrist RGB + Depth / Global'
    state = {'uv': None, 'rects': []}
    mode, edges, blend = 'depth', True, False
    plane, locked = None, False
    # Enter / Space / Ctrl+C while THIS window has keyboard focus flag the same
    # latched software stop the terminal uses; rs_prepare reads it via health.
    stop = {'key': None, 'at': 0.}
    stop_keys = {13: 'enter', 10: 'enter', 32: 'space', 3: 'ctrl-c'}
    rng = np.random.default_rng(0)

    def mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for ox, oy, rw, rh, w, h in state['rects']:
            if ox <= x < ox + rw and oy <= y < oy + rh:
                state['uv'] = (min(w - 1, int((x - ox) * w / rw)), min(h - 1, int((y - oy) * h / rh)))

    def save(prefix, view, global_frame, rgb, mm, intrinsics, depth_display):
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        for suffix, img in [('three', view), ('global', global_frame), ('rgb', rgb), ('depth', depth_display)]:
            if not cv2.imwrite(f'{prefix}_{suffix}.png', img):
                raise RuntimeError(f'Failed to save {suffix}')
        np.save(f'{prefix}_depth_mm.npy', mm)
        Path(f'{prefix}_intrinsics.json').write_text(json.dumps({'color': intrinsics, 'depth_aligned_to': 'color', 'unit': 'mm', 'hardware_synchronized_across_cameras': False}, indent=2))
        print(f'[saved] {prefix}_three.png; depth in mm, views not hardware synchronized', flush=True)

    try:
        depth_view._start(pipe)
        started = True
        align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
        filters = depth_view._depth_filters(pipe)
        filtered = bool(filters)
        camera.thread.start()
        if not args.once:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(win, args.panel_width * 2, round(args.panel_width * (530 / 848 + 18 / 16)) + 102)
            cv2.setMouseCallback(win, mouse)
        began = last_gemini = tick = time.monotonic()
        count, shown, fps = 0, 0, 0.0
        restarts = 0
        print('[camera] ' + camera.device, flush=True)
        while True:
            now = time.monotonic()
            key = -1 if args.once else cv2.waitKey(1) & 255
            if key in stop_keys and stop['key'] is None:
                stop['key'], stop['at'] = stop_keys[key], now
                print(f"[camera] '{stop['key']}' in the viewer -> arm stop requested "
                      "(the controller latches it; this preview keeps running)", flush=True)
            if key in (27, ord('q')) or (not args.once and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1):
                break
            frame, ts, global_fps, error = camera.latest()
            if now - last_gemini > 12:
                if shown == 0 and restarts < 2:
                    # Startup starvation: a previous preview is usually still
                    # holding the USB device while it dies. Retry fresh.
                    restarts += 1
                    print(f'[camera] no Gemini frames yet; restarting pipeline '
                          f'({restarts}/2) - close other previews if it persists', flush=True)
                    try:
                        pipe.stop()
                    except Exception:
                        pass
                    time.sleep(1)
                    pipe = Pipeline()
                    depth_view._start(pipe)
                    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
                    filters = depth_view._depth_filters(pipe)
                    filtered = bool(filters)
                    last_gemini = now = time.monotonic()
                    continue
                raise RuntimeError('No paired Gemini RGB/depth frames for 12 seconds')
            if args.once and now - began > 25:
                raise RuntimeError('Timed out waiting for warmed-up three-view snapshot')
            frames = pipe.wait_for_frames(200)
            if frames is None:
                continue
            aligned = align.process(frames)
            if aligned is None:
                continue
            frames = aligned.as_frame_set()
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if color is None or depth is None:
                continue
            if filtered:
                for f in filters:
                    out = f.process(depth)
                    if out is not None:
                        depth = out.as_depth_frame()
            rgb, mm = depth_view._color_bgr(color), depth_view._depth_mm(depth)
            if rgb is None or mm is None:
                continue
            if mm.shape != rgb.shape[:2]:
                raise RuntimeError('Aligned depth and RGB dimensions differ')
            last_gemini = time.monotonic()
            count += 1
            shown += 1
            if last_gemini - tick >= 1:
                fps = count / (last_gemini - tick)
                count, tick = 0, last_gemini
            if frame is None:
                frame = np.zeros((1080, 1920, 3), np.uint8)
                cv2.putText(frame, 'Waiting for Insta360...', (250, 480), cv2.FONT_HERSHEY_SIMPLEX, 2, (200, 200, 200), 3)
                cv2.putText(frame, 'Check USB / webcam mode. Reconnecting automatically.', (100, 580), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (180, 180, 180), 2)
            k = depth_view._intrinsics(color)
            h, w = mm.shape
            u, v = state['uv'] or (w // 2, h // 2)
            if key == ord('m'):
                mode = 'height' if mode == 'depth' else 'depth'
                plane, locked = None, False
            if key == ord('t') and k:
                if locked:
                    locked, plane = False, None
                else:
                    plane = depth_view._fit_plane(mm, k, args.far, rng, roi=(u, v))
                    if plane is not None:
                        mode, locked = 'height', True
            if key == ord('e'):
                edges = not edges
            if key == ord('f'):
                filtered = not filtered
            if key == ord('b'):
                blend = not blend
            if key == ord('c'):
                state['uv'] = None
            if mode == 'height' and k and not locked and (plane is None or shown % 5 == 0):
                plane = depth_view._fit_plane(mm, k, args.far, rng)
            vis, heights = depth_view._render(mm, k, args, mode, plane, edges)
            if blend:
                vis = cv2.addWeighted(rgb, .5, vis, .5, 0)
            rgb_display = rgb.copy()
            z, xyz = depth_view._probe(mm, u, v, k)
            label = f'Z {z:.0f} mm' if z else 'no depth'
            for img in (rgb_display, vis):
                depth_view._mark(img, u, v, label)
            depth_view._legend(vis, mode, args, plane is not None)
            pw, ph = args.panel_width, round(args.panel_width * h / w)
            age = time.monotonic() - ts
            if args.health_file:
                health = {'updated': time.monotonic(), 'global_frame': ts,
                          'rgb_depth_frame': last_gemini, 'pairs': shown,
                          'global_error': error,
                          'stop_key': stop['key'], 'stop_at': stop['at'] or None}
                pending = args.health_file.with_suffix('.pending')
                pending.write_text(json.dumps(health))
                pending.replace(args.health_file)
            global_title = f'Insta360 {frame.shape[0]}p | {global_fps:.1f} fps'
            if age > 1:
                global_title = f'Insta360 STALE ({age:.1f}s old) - reconnecting' if ts else 'Insta360 waiting for video - reconnecting'
            titles = [f'Wrist RGB | {fps:.1f} display fps', f'Aligned {mode} | {label}']
            panels, rects = [], []
            for i, (img, title) in enumerate(zip((rgb_display, vis), titles)):
                panel, rect = tile(img, title, pw, ph)
                panels.append(panel)
                x, y, rw, rh, iw, ih = rect
                rects.append((x + i * pw, y, rw, rh, iw, ih))
            state['rects'] = rects
            global_panel, _ = tile(frame, global_title, pw * 2, round(pw * 2 * frame.shape[0] / frame.shape[1]))
            view = np.vstack((np.hstack(panels), global_panel))
            footer = np.full((30, view.shape[1], 3), 24, np.uint8)
            if stop['key']:
                cv2.putText(footer, f"ARM STOP REQUESTED ({stop['key']}) - latched at controller; this window keeps running",
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 80, 230), 2)
            else:
                cv2.putText(footer, 'Click: distance | m/t/e/f/b view  s: save  q: quit | Enter/Space/Ctrl+C: stop arm (needs this window focused) | Not synchronized',
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .4, (210, 210, 210), 1)
            view = np.vstack((view, footer))
            if args.once and shown >= 20 and age < 1 and time.monotonic() - began > 2:
                save(args.once, view, frame, rgb, mm, k, vis)
                return
            if not args.once:
                cv2.imshow(win, view)
                if shown == 1:
                    cv2.resizeWindow(win, view.shape[1], view.shape[0])
            if key == ord('s'):
                if ts and age < 1:
                    save(str(Path(args.snapshot_dir) / time.strftime('%Y%m%d-%H%M%S')), view, frame, rgb, mm, k, vis)
                else:
                    print('[camera] Snapshot skipped: no fresh global frame', flush=True)
    finally:
        if camera.thread.ident is not None:
            camera.close()
        if started:
            pipe.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
