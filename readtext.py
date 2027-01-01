"""Local PP-OCRv4 inference for the Chinese game UI. Never reads the screen itself."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(2)
def _session(kind):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    path = Path(__file__).parent / "assets" / "ocr" / f"ch_PP-OCRv4_{kind}_infer.onnx"
    model = ort.InferenceSession(
        path.read_bytes(), opts, providers=["CPUExecutionProvider"]
    )
    meta = model.get_modelmeta().custom_metadata_map
    return (
        model,
        model.get_inputs()[0].name,
        [""] + meta.get("character", "").split("\n") + [" "],
    )


def line(bgr):
    """Recognize one horizontal text line. Report mean non-blank CTC confidence."""
    if bgr.size == 0:
        return "", 0.0
    net, key, alphabet = _session("rec")
    height, width = bgr.shape[:2]
    w = min(1600, max(16, round(48 * width / height)))
    pixels = cv2.resize(bgr, (w, 48)).astype(np.float32) / 127.5 - 1
    padded = np.zeros((1, 3, 48, max(160, (w + 7) // 8 * 8)), dtype=np.float32)
    padded[0, :, :, :w] = pixels.transpose(2, 0, 1)
    scores = net.run(None, {key: padded})[0][0]
    ids = scores.argmax(1)
    keep = np.flatnonzero((ids != 0) & (ids != np.r_[-1, ids[:-1]]))
    if not len(keep):
        return "", 0.0
    return "".join(alphabet[i] for i in ids[keep]).strip(), float(
        scores[keep, ids[keep]].mean()
    )


def recognize(bgr, max_side=1280, limit=90):
    """Return (text, confidence, x, y, width, height) for horizontal UI labels."""
    net, key, _ = _session("det")
    height, width = bgr.shape[:2]
    scale = min(1, max_side / max(width, height))
    w, h = [max(32, round(n * scale / 32) * 32) for n in (width, height)]
    x = cv2.resize(bgr, (w, h)).astype(np.float32) / 255
    x -= np.array([0.485, 0.456, 0.406], np.float32)
    x /= np.array([0.229, 0.224, 0.225], np.float32)
    prob = net.run(None, {key: x.transpose(2, 0, 1)[None]})[0][0, 0]
    mask = (prob > 0.3).astype(np.uint8)
    rects = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        left, top, bw, bh = cv2.boundingRect(c)
        if bh < 4 or bw < 6 or bh > bw * 1.6:
            continue
        scores = prob[top : top + bh, left : left + bw]
        if scores[scores > 0.3].mean() < 0.56:
            continue
        pad = min(bh * 0.65, 0.8 * bh * bw / (bw + bh))
        x1 = max(0, round((left - pad) * width / w))
        y1 = max(0, round((top - pad) * height / h))
        x2 = min(width, round((left + bw + pad) * width / w))
        y2 = min(height, round((top + bh + pad) * height / h))
        rects.append((y1, x1, x2, y2))
    results = []
    for y1, x1, x2, y2 in sorted(rects)[:limit]:
        text, score = line(bgr[y1:y2, x1:x2])
        if text and score >= 0.52:
            results.append((text, score, x1, y1, x2 - x1, y2 - y1))
    return results
