#!/usr/bin/env python3
"""SAM 2.1 worker process — runs in its own interpreter/environment so the
camera environment is never disturbed. Protocol: length-prefixed pickle on
stdin/stdout. Parent sends {"op":"init",...} then {"op":"infer", seq, jpg,
shape, prompts:[{box, points, labels}]}; we reply {"ok":True,"masks":[(packed,
shape), ...]}. The image embedding is computed once per seq and reused for
all prompts in that request."""
import pickle
import sys


def _read():
    n = int.from_bytes(sys.stdin.buffer.read(4), "big")
    return pickle.loads(sys.stdin.buffer.read(n))


def _write(obj):
    data = pickle.dumps(obj)
    sys.stdout.buffer.write(len(data).to_bytes(4, "big") + data)
    sys.stdout.buffer.flush()


def main():
    predictor = None
    seq_loaded = None
    while True:
        try:
            msg = _read()
        except (EOFError, ValueError, AttributeError):
            return
        try:
            if msg["op"] == "init":
                import torch
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
                device = msg.get("device", "cuda")
                if str(device).startswith("cuda") and not torch.cuda.is_available():
                    device = "cpu"
                model = build_sam2(msg["model_cfg"], msg["checkpoint"],
                                   device=device)
                predictor = SAM2ImagePredictor(model)
                seq_loaded = None
                _write({"ok": True, "device": device})
            elif msg["op"] == "infer":
                if predictor is None:
                    raise RuntimeError("worker not initialized")
                import cv2
                import numpy as np
                img = cv2.imdecode(np.frombuffer(msg["jpg"], np.uint8),
                                   cv2.IMREAD_COLOR)
                if tuple(msg["shape"][:2]) != img.shape[:2]:
                    img = cv2.resize(img, (msg["shape"][1], msg["shape"][0]))
                if msg["seq"] != seq_loaded:
                    predictor.set_image(img[..., ::-1])
                    seq_loaded = msg["seq"]
                masks = []
                for p in msg["prompts"]:
                    m, scores, _ = predictor.predict(
                        point_coords=np.array(p["points"]) if p["points"] else None,
                        point_labels=np.array(p["labels"]) if p["labels"] else None,
                        box=np.array(p["box"]),
                        multimask_output=True)
                    best = m[int(np.argmax(scores))].astype(bool)
                    masks.append((np.packbits(best).tobytes(), best.shape))
                _write({"ok": True, "masks": masks})
            else:
                raise RuntimeError(f"unknown op {msg.get('op')!r}")
        except Exception as exc:
            _write({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
