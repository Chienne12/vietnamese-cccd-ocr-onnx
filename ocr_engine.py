"""Steps 3, 4 & 5: Text line detection, Vietnamese text recognition, and region-aware sorting.

  - Step 3: Detect text line bounding boxes (PP-OCRv6_det_small.onnx).
  - Step 4: Crop text lines & recognize full Vietnamese diacritics (PP-OCRv6-small-rec-vi / rec_vi.onnx).
  - Step 5: Sort lines by region (separating the bottom-left expiry box on the front side).
"""

from pathlib import Path

import cv2
import numpy as np
import pyclipper
from shapely.geometry import Polygon


# =============================================================================
# STEP 3: Text line detection (PP-OCRv6_det_small.onnx)
# =============================================================================
def _order_quad(pts):
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)],
    ], dtype=np.float32)


def _unclip_box(box, ratio=1.6):
    poly = Polygon(box)
    if poly.length == 0:
        return None
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box.astype(np.int32).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = offset.Execute(poly.area * ratio / poly.length)
    return np.array(expanded[0], dtype=np.float32) if expanded else None


def _box_score(bitmap, box):
    h, w = bitmap.shape[:2]
    b = box.copy()
    x0, x1 = np.clip(int(np.floor(b[:, 0].min())), 0, w - 1), np.clip(int(np.ceil(b[:, 0].max())), 0, w - 1)
    y0, y1 = np.clip(int(np.floor(b[:, 1].min())), 0, h - 1), np.clip(int(np.ceil(b[:, 1].max())), 0, h - 1)
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    b[:, 0] -= x0
    b[:, 1] -= y0
    cv2.fillPoly(mask, [b.reshape(-1, 2).astype(np.int32)], 1)
    return float(cv2.mean(bitmap[y0:y1 + 1, x0:x1 + 1], mask)[0])


def detect_text_boxes(card_bgr, det_session, thresh=0.3, box_thresh=0.5, unclip_ratio=1.6):
    h, w = card_bgr.shape[:2]
    ph, pw = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    canvas = np.zeros((ph, pw, 3), dtype=np.uint8)
    canvas[:h, :w] = card_bgr
    inp = np.transpose(((canvas.astype(np.float32) / 255.0) - 0.5) / 0.5, (2, 0, 1))[None]
    prob = det_session.run(None, {det_session.get_inputs()[0].name: inp})[0][0, 0]

    bitmap = cv2.dilate((prob > thresh).astype(np.uint8), np.ones((2, 2), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if len(cnt) < 4:
            continue
        rect = cv2.minAreaRect(cnt)
        if min(rect[1]) < 3:
            continue
        pts = cv2.boxPoints(rect)
        score = _box_score(prob, pts)
        if score < box_thresh:
            continue
        exp = _unclip_box(pts, ratio=unclip_ratio)
        if exp is None or len(exp) < 4:
            continue
        exp_rect = cv2.minAreaRect(exp)
        if min(exp_rect[1]) < 5:
            continue
        ebox = _order_quad(cv2.boxPoints(exp_rect))
        ebox[:, 0] = np.clip(ebox[:, 0], 0, w - 1)
        ebox[:, 1] = np.clip(ebox[:, 1], 0, h - 1)
        boxes.append((ebox, score))
    return boxes


# =============================================================================
# STEP 4: Crop text lines & Vietnamese recognition (rec_vi.onnx + dict.txt)
# =============================================================================
def load_vocab(dict_path):
    chars = [line.rstrip("\r\n") for line in Path(dict_path).read_text(encoding="utf-8").splitlines()]
    return [""] + chars + [" "]


def crop_text_box(img_bgr, box):
    pts = _order_quad(box)
    w = max(4, int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]))))
    h = max(4, int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))))
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    crop = cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(pts, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    if crop.shape[0] / max(crop.shape[1], 1) >= 1.5:
        crop = np.rot90(crop)
    return crop


def recognize_line(crop_bgr, rec_session, vocab):
    h, w = crop_bgr.shape[:2]
    target_h = 48
    target_w = max(8, int(round(w * (target_h / max(h, 1)))))
    resized = cv2.resize(crop_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    inp = np.transpose(((resized.astype(np.float32) / 255.0) - 0.5) / 0.5, (2, 0, 1))[None]
    logits = rec_session.run(None, {rec_session.get_inputs()[0].name: inp})[0][0]
    ids = np.argmax(logits, axis=1)

    if 0.95 <= float(logits[0].sum()) <= 1.05 and float(logits.min()) >= 0.0:
        probs = logits
    else:
        ex = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = ex / ex.sum(axis=1, keepdims=True)

    chars, confs, prev = [], [], 0
    for t, idx in enumerate(ids):
        idx = int(idx)
        if idx != 0 and idx != prev and idx < len(vocab):
            chars.append(vocab[idx])
            confs.append(float(probs[t, idx]))
        prev = idx
    return "".join(chars), (float(np.mean(confs)) if confs else 0.0)


# =============================================================================
# STEP 5: Region-aware line sorting (separating the bottom-left expiry box)
# =============================================================================
def sort_lines_by_region(items, card_shape, side):
    h, w = card_shape[:2]
    main_lines, expiry_lines = [], []
    for item in items:
        box = np.asarray(item["box"], dtype=np.float32)
        if side == "front" and float(box[:, 0].max()) < 0.31 * w and float(box[:, 1].min()) > 0.80 * h:
            item["region"] = "expiry"
            expiry_lines.append((box, item))
        else:
            item["region"] = "main"
            main_lines.append((box, item))

    key_fn = lambda pair: (round(float(pair[0][0, 1]) / 15) * 15, float(pair[0][0, 0]))
    main_lines.sort(key=key_fn)
    expiry_lines.sort(key=key_fn)
    return [x for _, x in main_lines] + [x for _, x in expiry_lines]
