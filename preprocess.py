"""Steps 1 & 2: 4-corner detection, perspective rectification, and non-text region masking.

  - Step 1: Detect 4 card corners & rectify perspective (corners.onnx -> 1280x807).
  - Step 2: Detect, classify & white-mask non-text regions (preserving original color BGR):
      * Front side: QR code (near-square quad + dark interior) & portrait photo (CIE Lab border scan).
      * Back side: yellow chip, red seal (HSV) & 2 separate fingerprint boxes.
"""

import cv2
import numpy as np


# =============================================================================
# STEP 1: 4-corner detection and perspective rectification (corners.onnx)
# =============================================================================
def letterbox(frame_bgr, size=640):
    h, w = frame_bgr.shape[:2]
    ratio = min(size / w, size / h)
    rw, rh = round(w * ratio), round(h * ratio)
    left, top = round((size - rw) / 2 - 0.1), round((size - rh) / 2 - 0.1)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + rh, left:left + rw] = cv2.resize(frame_bgr, (rw, rh))
    tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return tensor, left, top, ratio


def detect_card_corners(frame_bgr, session, conf_thresh=0.60, iou_thresh=0.45):
    tensor, left, top, ratio = letterbox(frame_bgr)
    raw = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    rows = raw[0].T
    scores = rows[:, 4:6].max(axis=1)
    chosen = np.flatnonzero(scores >= conf_thresh)
    if not len(chosen):
        return None
    boxes = rows[chosen, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    kept = np.asarray(
        cv2.dnn.NMSBoxes(boxes.tolist(), scores[chosen].tolist(), conf_thresh, iou_thresh)
    ).reshape(-1)
    if not len(kept):
        return None
    idx = chosen[int(kept[0])]
    pts = rows[idx, 6:].reshape(4, 3).copy()
    pts[:, 0] = (pts[:, 0] - left) / ratio
    pts[:, 1] = (pts[:, 1] - top) / ratio
    side = "front" if rows[idx, 4:6].argmax() == 0 else "back"
    return {
        "side": side,
        "confidence": float(scores[idx]),
        "corners": pts[:, :2].astype(np.float32),
    }


def rectify_card(frame_bgr, corners, width=1280):
    height = round(width * 53.98 / 85.60)
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    return cv2.warpPerspective(frame_bgr, cv2.getPerspectiveTransform(corners, dst), (width, height))


# =============================================================================
# STEP 2: Non-text region detection, classification & masking (color preserved)
# =============================================================================
def _box_poly(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def _clamp_box(x0, y0, x1, y1, w, h, pad=0):
    return (
        max(0, int(round(x0 - pad))),
        max(0, int(round(y0 - pad))),
        min(w - 1, int(round(x1 + pad))),
        min(h - 1, int(round(y1 + pad))),
    )


def _is_valid_near_square_quad(pts, img_shape, min_area_ratio=0.005, max_area_ratio=0.10,
                               ar_min=0.75, ar_max=1.33, angle_tol=20.0):
    if pts is None:
        return False
    poly = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if poly.shape != (4, 2) or not np.isfinite(poly).all():
        return False
    h, w = img_shape[:2]
    if (poly < 0).any() or (poly[:, 0] >= w).any() or (poly[:, 1] >= h).any():
        return False
    if not cv2.isContourConvex(poly.astype(np.int32)):
        return False
    area_ratio = cv2.contourArea(poly) / float(w * h)
    if not (min_area_ratio <= area_ratio <= max_area_ratio):
        return False
    edges = [np.roll(poly, -i, axis=0)[1] - np.roll(poly, -i, axis=0)[0] for i in range(4)]
    lens = [float(np.linalg.norm(e)) for e in edges]
    if min(lens) < 20:
        return False
    if max(lens[0], lens[2]) / max(min(lens[0], lens[2]), 1e-6) > 1.35:
        return False
    if max(lens[1], lens[3]) / max(min(lens[1], lens[3]), 1e-6) > 1.35:
        return False
    ar = ((lens[0] + lens[2]) / 2.0) / max((lens[1] + lens[3]) / 2.0, 1e-6)
    if not (ar_min <= ar <= ar_max):
        return False
    for i in range(4):
        v1, v2 = -edges[i - 1], edges[i]
        cos_a = np.clip(
            float(np.dot(v1, v2)) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6),
            -1.0,
            1.0,
        )
        if abs(float(np.degrees(np.arccos(cos_a))) - 90.0) > angle_tol:
            return False
    return True


def classify_qr_vs_portrait(crop_bgr):
    """Classify a near-square/rectangular crop: dark monochrome bimodal interior -> 'qr', else 'portrait'."""
    if crop_bgr is None or crop_bgr.size == 0:
        return "portrait"
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    ch, cw = gray.shape[:2]
    my, mx = max(1, int(0.05 * ch)), max(1, int(0.05 * cw))
    ig = gray[my:ch - my, mx:cw - mx]
    sat = hsv[my:ch - my, mx:cw - mx, 1]
    dark_ratio = float((ig < 90).mean())
    white_ratio = float((ig > 180).mean())
    if dark_ratio >= 0.30 and float(sat.mean()) < 35.0 and (dark_ratio + white_ratio) >= 0.78:
        return "qr"
    return "portrait"


def detect_qr_region(card_bgr):
    """Detect QR code using a near-square quad check and dark-interior verification."""
    h, w = card_bgr.shape[:2]
    val, pts, _ = cv2.QRCodeDetector().detectAndDecode(card_bgr)
    if pts is not None and len(pts) > 0:
        poly = np.asarray(pts[0], dtype=np.float32)
        if _is_valid_near_square_quad(poly, card_bgr.shape):
            x0, y0 = int(poly[:, 0].min()), int(poly[:, 1].min())
            x1, y1 = int(poly[:, 0].max()), int(poly[:, 1].max())
            if val or classify_qr_vs_portrait(card_bgr[y0:y1, x0:x1]) == "qr":
                bx0, by0, bx1, by1 = _clamp_box(x0, y0, x1, y1, w, h, pad=4)
                return [{"kind": "qr", "polygon": _box_poly(bx0, by0, bx1, by1)}]

    # Geometric fallback in upper-right corner for blurred or undecodable QR codes
    rx0 = int(0.68 * w)
    roi = card_bgr[:int(0.45 * h), rx0:w]
    dark = (cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) < 80).astype(np.uint8) * 255
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for cnt in cnts:
        x, y, bw, bh = cv2.boundingRect(cnt)
        ar = bw / max(bh, 1)
        area_r = (bw * bh) / float(w * h)
        if not (0.78 <= ar <= 1.28 and 0.008 <= area_r <= 0.08):
            continue
        crop = roi[y:y + bh, x:x + bw]
        if classify_qr_vs_portrait(crop) == "qr":
            score = area_r * float((cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 90).mean())
            if best is None or score > best[0]:
                best = (score, rx0 + x, y, rx0 + x + bw, y + bh)
    if best is None:
        return []
    _, x0, y0, x1, y1 = best
    bx0, by0, bx1, by1 = _clamp_box(x0, y0, x1, y1, w, h, pad=4)
    return [{"kind": "qr", "polygon": _box_poly(bx0, by0, bx1, by1)}]


def detect_portrait_box(card_bgr):
    """Tightly locate the front portrait photo by scanning outward from the flat interior background (CIE Lab)."""
    h, w = card_bgr.shape[:2]
    lab = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    seeds = [
        lab[int(0.40 * h):int(0.54 * h), int(0.055 * w):int(0.088 * w)],
        lab[int(0.40 * h):int(0.54 * h), int(0.220 * w):int(0.252 * w)],
        lab[int(0.38 * h):int(0.48 * h), int(0.115 * w):int(0.175 * w)],
    ]
    best_patch = min(seeds, key=lambda p: float(p.std(axis=(0, 1)).sum()))
    bg_lab = np.median(best_patch.reshape(-1, 3), axis=0)
    left_lab = lab[:, :int(0.35 * w)]
    d_bg = np.linalg.norm(left_lab - bg_lab[None, None, :], axis=2)

    patch_d = np.linalg.norm(best_patch - bg_lab[None, None, :], axis=2)
    thr = min(18.0, max(10.0, float(np.percentile(patch_d, 95)) * 2.5))

    gy = np.zeros_like(d_bg)
    gy[1:-1] = np.linalg.norm(left_lab[2:] - left_lab[:-2], axis=2)
    gx = np.zeros_like(d_bg)
    gx[:, 1:-1] = np.linalg.norm(left_lab[:, 2:] - left_lab[:, :-2], axis=2)

    # Top edge
    ty, miss = int(0.30 * h), 0
    for y in range(int(0.40 * h), int(0.26 * h), -1):
        s1 = d_bg[y, int(0.055 * w):int(0.088 * w)] <= thr
        s2 = d_bg[y, int(0.220 * w):int(0.252 * w)] <= thr
        if float(np.mean(np.concatenate([s1, s2]))) >= 0.65:
            ty, miss = y, 0
        else:
            miss += 1
            if miss >= 3:
                break

    # Left and right edges
    yb0 = min(h - 1, ty + 14)
    yb1 = min(h, max(yb0 + 20, min(ty + int(0.18 * h), int(0.54 * h))))

    lx, miss = int(0.028 * w), 0
    for x in range(int(0.085 * w), int(0.012 * w), -1):
        if float((d_bg[yb0:yb1, x] <= thr).mean()) >= 0.55:
            lx, miss = x, 0
        else:
            miss += 1
            if miss >= 3:
                break

    rx, miss = int(0.285 * w), 0
    for x in range(int(0.22 * w), int(0.305 * w)):
        if float((d_bg[yb0:yb1, x] <= thr).mean()) >= 0.55:
            rx, miss = x, 0
        else:
            miss += 1
            if miss >= 3:
                break

    def refine_x(x_est, pad=6):
        lo, hi = max(1, x_est - pad), min(gx.shape[1] - 2, x_est + pad)
        return lo + int(np.argmax(np.median(gx[ty + 15:int(0.75 * h), lo:hi + 1], axis=0)))

    lx, rx = refine_x(lx), refine_x(rx)

    # Bottom edge: lowest horizontal border separating the portrait from the patterned card below
    xs0, xs1 = max(0, lx + 12), min(gx.shape[1], rx - 12)
    by_lo, by_hi = int(0.80 * h), int(0.875 * h)
    row_edge = np.median(gy[by_lo:by_hi, xs0:xs1], axis=1)
    gx_below = np.array([
        float(np.median(gx[min(h - 1, y + 2):min(h, y + 10), xs0:xs1])) for y in range(by_lo, by_hi)
    ])
    gx_above = np.array([
        float(np.median(gx[max(0, y - 10):max(1, y - 2), xs0:xs1])) for y in range(by_lo, by_hi)
    ])
    dy_jump = np.array([
        float(np.median(np.linalg.norm(
            left_lab[min(h - 1, y + 3):min(h, y + 8), xs0:xs1].mean(axis=0)
            - left_lab[max(0, y - 8):max(1, y - 3), xs0:xs1].mean(axis=0),
            axis=1,
        ))) for y in range(by_lo, by_hi)
    ])
    score = row_edge + 1.0 * np.maximum(0.0, gx_below - gx_above) + 0.5 * dy_jump
    strong = np.flatnonzero(score >= max(float(score.max()) * 0.55, 6.0))
    if len(strong):
        by = by_lo + int(strong[-1])
        r0, r1 = max(0, (by - by_lo) - 3), min(len(row_edge) - 1, (by - by_lo) + 3)
        by = by_lo + r0 + int(np.argmax(row_edge[r0:r1 + 1]))
    else:
        by = by_lo + int(np.argmax(score))

    tlo, thi = max(1, ty - 6), min(h - 2, ty + 6)
    ty = tlo + int(np.argmax(np.median(gy[tlo:thi + 1, xs0:xs1], axis=1)))
    return _clamp_box(lx, ty, rx, by, w, h, pad=0)


def detect_front_regions(card_bgr):
    regions = list(detect_qr_region(card_bgr))
    x0, y0, x1, y1 = detect_portrait_box(card_bgr)
    kind = classify_qr_vs_portrait(card_bgr[y0:y1, x0:x1])
    regions.append({"kind": kind, "polygon": _box_poly(x0, y0, x1, y1)})
    return regions


def _detect_color_blob_box(card_bgr, mask, kind, x_lim, y_lim, min_area_r, max_area_r, ar_range, pad=6):
    h, w = card_bgr.shape[:2]
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close, iterations=2)
    cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for cnt in cnts:
        x, y, bw, bh = cv2.boundingRect(cnt)
        cx, cy = x + bw / 2.0, y + bh / 2.0
        if not (x_lim[0] * w <= cx <= x_lim[1] * w and y_lim[0] * h <= cy <= y_lim[1] * h):
            continue
        area_r = (bw * bh) / float(w * h)
        ar = bw / max(bh, 1)
        if not (min_area_r <= area_r <= max_area_r and ar_range[0] <= ar <= ar_range[1]):
            continue
        score = float((mask[y:y + bh, x:x + bw] > 0).mean()) * area_r
        if best is None or score > best[0]:
            best = (score, x, y, x + bw, y + bh)
    if best is None:
        return None
    _, x0, y0, x1, y1 = best
    bx0, by0, bx1, by1 = _clamp_box(x0, y0, x1, y1, w, h, pad=pad)
    by0, by1 = max(by0, int(0.32 * h)), min(by1, int(0.64 * h))
    return {"kind": kind, "polygon": _box_poly(bx0, by0, bx1, by1)}


def detect_yellow_chip_and_red_seal(card_bgr):
    """Detect and exclude the yellow chip and red stamp/seal blocks on the back side."""
    hsv = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv, (14, 90, 75), (38, 255, 255))
    red_mask = (
        cv2.inRange(hsv, (0, 80, 50), (11, 255, 255))
        | cv2.inRange(hsv, (165, 80, 50), (180, 255, 255))
    )
    regions = []
    chip = _detect_color_blob_box(
        card_bgr, yellow_mask, "chip_yellow",
        x_lim=(0.03, 0.30), y_lim=(0.33, 0.65),
        min_area_r=0.008, max_area_r=0.06, ar_range=(0.70, 1.80),
    )
    seal = _detect_color_blob_box(
        card_bgr, red_mask, "seal_red",
        x_lim=(0.15, 0.55), y_lim=(0.33, 0.65),
        min_area_r=0.008, max_area_r=0.08, ar_range=(0.65, 1.50),
    )
    if chip:
        regions.append(chip)
    if seal:
        regions.append(seal)
    return regions


def detect_two_fingerprints(card_bgr):
    """Detect and separate the 2 back-side fingerprint boxes using low-saturation gray ridges vs. the blue card border."""
    h, w = card_bgr.shape[:2]
    hsv = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    sx0, sy0, sy1 = int(0.50 * w), int(0.03 * h), int(0.50 * h)
    ridge_mask = (gray[sy0:sy1, sx0:w] < 150) & (hsv[sy0:sy1, sx0:w, 1] < 45)
    col_ridge = ridge_mask.mean(axis=0)

    segs, in_seg, start = [], False, 0
    for j, val in enumerate(col_ridge):
        if val > 0.06 and not in_seg:
            in_seg, start = True, j
        elif val <= 0.06 and in_seg:
            in_seg = False
            if j - start >= int(0.10 * w):
                segs.append((sx0 + start, sx0 + j))
    if in_seg and len(col_ridge) - start >= int(0.10 * w):
        segs.append((sx0 + start, w))

    # Split at the lowest ridge-density valley if the gap between boxes is bridged
    if len(segs) == 1 and (segs[0][1] - segs[0][0]) >= int(0.30 * w):
        a, b = segs[0]
        lo, hi = (a - sx0) + int(0.35 * (b - a)), (a - sx0) + int(0.65 * (b - a))
        split_x = sx0 + lo + int(np.argmin(col_ridge[lo:hi]))
        segs = [(a, split_x - 3), (split_x + 3, b)]

    regions = []
    for idx, (x0, x1) in enumerate(segs[:2], 1):
        sub_r = (gray[sy0:sy1, x0:x1] < 150) & (hsv[sy0:sy1, x0:x1, 1] < 45)
        ys = np.flatnonzero(sub_r.mean(axis=1) > 0.06)
        if len(ys) < 20:
            continue
        bx0, by0, bx1, by1 = _clamp_box(x0, sy0 + int(ys[0]), x1, sy0 + int(ys[-1]), w, h, pad=5)
        regions.append({"kind": f"fingerprint_{idx}", "polygon": _box_poly(bx0, by0, bx1, by1)})
    return regions


def mask_non_text_regions(card_bgr, side):
    """White-mask non-text regions while keeping all text regions in original BGR color."""
    regions = (
        detect_front_regions(card_bgr)
        if side == "front"
        else detect_yellow_chip_and_red_seal(card_bgr) + detect_two_fingerprints(card_bgr)
    )
    masked = card_bgr.copy()
    h, w = masked.shape[:2]
    for r in regions:
        pts = np.clip(np.rint(r["polygon"]).astype(np.int32), [0, 0], [w - 1, h - 1])
        cv2.fillPoly(masked, [pts], (255, 255, 255))
    return masked, regions
