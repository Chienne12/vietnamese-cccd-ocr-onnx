#!/usr/bin/env python3
"""Benchmark and visualize the Vietnamese CCCD OCR pipeline on data/test/."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from ocr_engine import (
    crop_text_box,
    detect_text_boxes,
    load_vocab,
    recognize_line,
    sort_lines_by_region,
)
from preprocess import detect_card_corners, mask_non_text_regions, rectify_card

# Distinct RGB colors for all box labels in the 4x4 demo image
BOX_COLORS_RGB = {
    "text": (22, 163, 74),           # green
    "expiry": (13, 148, 136),        # teal
    "portrait": (37, 99, 235),       # blue
    "qr": (192, 38, 211),            # magenta
    "chip_yellow": (217, 119, 6),    # amber
    "seal_red": (220, 38, 38),       # red
    "fingerprint_1": (234, 88, 12),  # orange
    "fingerprint_2": (79, 70, 229),  # indigo
}

DEMO_FRONT = [
    ("F1", "ocr_00.jpg"),
    ("F2", "ocr_02.jpg"),
    ("F3", "qr_01.jpg"),
    ("F4", "qr_02.jpg"),
]
DEMO_BACK = [
    ("B1", "ocr_01.jpg"),
    ("B2", "val_000.jpg"),
    ("B3", "val_001.jpg"),
    ("B4", "val_002.jpg"),
]


def load_font(size, bold=True):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def best_substring_distance(needle, haystack):
    """Semi-global Levenshtein distance: min edits between needle and any substring of haystack."""
    m, n = len(needle), len(haystack)
    if m == 0:
        return 0, ""
    if n == 0:
        return m, ""
    prev = [0] * (n + 1)
    prev_start = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        curr_start = [0] * (n + 1)
        ch = needle[i - 1]
        for j in range(1, n + 1):
            sub_cost = prev[j - 1] + (0 if ch == haystack[j - 1] else 1)
            del_cost = prev[j] + 1
            ins_cost = curr[j - 1] + 1
            best = sub_cost
            st = prev_start[j - 1]
            if del_cost < best:
                best = del_cost
                st = prev_start[j]
            if ins_cost < best:
                best = ins_cost
                st = curr_start[j - 1]
            curr[j] = best
            curr_start[j] = st
        prev = curr
        prev_start = curr_start
    best_end = int(np.argmin(prev))
    return int(prev[best_end]), haystack[prev_start[best_end]:best_end]


def evaluate_fields(fields_gt, lines):
    text_raw = " ".join(ln["text"].strip() for ln in lines if ln["text"].strip())
    text_nosp = text_raw.replace(" ", "")
    results = {}
    for field_name, gt_val in fields_gt.items():
        gt_raw = gt_val.strip()
        gt_nosp = gt_raw.replace(" ", "")
        ed_raw, span_raw = best_substring_distance(gt_raw, text_raw)
        ed_nosp, _ = best_substring_distance(gt_nosp, text_nosp)
        results[field_name] = {
            "gt": gt_raw,
            "pred_span": span_raw,
            "len_raw": len(gt_raw),
            "len_nosp": len(gt_nosp),
            "ed_raw": ed_raw,
            "ed_nosp": ed_nosp,
            "exact_raw": ed_raw == 0,
            "exact_nosp": ed_nosp == 0,
        }
    return results


def draw_labeled_output(card_bgr, regions, lines):
    """Draw semi-transparent labeled non-text boxes plus crisp text/expiry boxes and labels."""
    rgb = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(base)

    f_nt = load_font(20, bold=True)
    f_tx = load_font(13, bold=True)

    # 1) Draw text and expiry boxes first
    for ln in lines:
        kind = "expiry" if ln["region"] == "expiry" else "text"
        col = BOX_COLORS_RGB[kind]
        pts = [(float(p[0]), float(p[1])) for p in ln["box"]]
        ov_draw.polygon(pts, fill=col + (24,))
        draw.polygon(pts + [pts[0]], outline=col + (255,), width=3)
        x0 = min(p[0] for p in pts)
        y0 = min(p[1] for p in pts)
        lbl = kind
        bb = draw.textbbox((0, 0), lbl, font=f_tx)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        ly = max(2, y0 - lh - 4)
        draw.rectangle([x0, ly, x0 + lw + 6, ly + lh + 2], fill=col + (235,))
        draw.text((x0 + 3, ly), lbl, fill=(255, 255, 255, 255), font=f_tx)

    # 2) Draw non-text boxes with subtle tint so underlying content remains clearly visible
    for r in regions:
        kind = r["kind"]
        col = BOX_COLORS_RGB.get(kind, (37, 99, 235))
        pts = [(float(p[0]), float(p[1])) for p in r["polygon"]]
        x0 = min(p[0] for p in pts)
        y0 = min(p[1] for p in pts)
        x1 = max(p[0] for p in pts)
        y1 = max(p[1] for p in pts)
        ov_draw.rectangle([x0, y0, x1, y1], fill=col + (48,))
        draw.rectangle([x0, y0, x1, y1], outline=col + (255,), width=6)

        bb = draw.textbbox((0, 0), kind, font=f_nt)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        ly = max(4, y0 + 6)
        lx = max(4, min(base.width - lw - 18, x0 + 6))
        draw.rounded_rectangle([lx, ly, lx + lw + 12, ly + lh + 8], radius=5, fill=col + (245,))
        draw.text((lx + 6, ly + 3), kind, fill=(255, 255, 255, 255), font=f_nt)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    return composed


def fit_pil_tile(pil_img, tw, th, bg=(232, 236, 241)):
    w, h = pil_img.size
    scale = min(tw / w, th / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (tw, th), bg)
    tile.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return tile


def draw_badge(draw, x, y, text, bg_rgb, font):
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.rounded_rectangle([x, y, x + tw + 14, y + th + 8], radius=5, fill=bg_rgb)
    draw.text((x + 7, y + 3), text, fill=(255, 255, 255), font=font)
    return tw + 14


def render_test_demo_grid(demo_cache, out_path):
    """Save 4x4 test_demo.jpg: top=front, bottom=back; left=original input, right=labeled boxes output."""
    tw, th = 600, 378
    pad_x, pad_y = 16, 16
    cap_h = 38
    mid_gap = 34
    header_h = 74
    legend_h = 46
    col_hdr_h = 40
    sec_hdr_h = 44
    outer_x, outer_y = 24, 16

    W = outer_x * 2 + 4 * tw + 2 * pad_x + mid_gap
    H = (
        outer_y * 2
        + header_h
        + legend_h
        + col_hdr_h
        + 2 * (sec_hdr_h + 2 * (th + cap_h) + pad_y)
        + 36
    )

    canvas = Image.new("RGB", (W, H), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(30, bold=True)
    f_sub = load_font(18, bold=False)
    f_leg = load_font(16, bold=True)
    f_col = load_font(20, bold=True)
    f_sec = load_font(21, bold=True)
    f_cap = load_font(14, bold=True)
    f_badge = load_font(14, bold=True)

    # Title banner
    draw.rectangle([0, 0, W, header_h], fill=(15, 23, 42))
    draw.text((outer_x, 12), "Vietnamese CCCD OCR Pipeline (ONNX) - 4x4 Test Demo", fill=(255, 255, 255), font=f_title)
    draw.text((outer_x, 46), "Top Half: FRONT SIDE (F1-F4)  |  Bottom Half: BACK SIDE (B1-B4)  |  Left: Original Input  |  Right: All Detected Boxes & Labels", fill=(203, 213, 225), font=f_sub)

    # Color legend bar
    leg_y = header_h + 8
    draw.rounded_rectangle([outer_x, leg_y, W - outer_x, leg_y + legend_h - 8], radius=6, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((outer_x + 14, leg_y + 9), "Box Legend:", fill=(30, 41, 59), font=f_leg)
    lx = outer_x + 135
    for kind, col in BOX_COLORS_RGB.items():
        draw.rounded_rectangle([lx, leg_y + 8, lx + 22, leg_y + 30], radius=4, fill=col)
        draw.text((lx + 28, leg_y + 9), kind, fill=(30, 41, 59), font=f_leg)
        bb = draw.textbbox((0, 0), kind, font=f_leg)
        lx += (bb[2] - bb[0]) + 56

    y_cur = header_h + legend_h + 8
    left_w = 2 * tw + pad_x
    right_x = outer_x + left_w + mid_gap

    # Column group headers
    draw.rounded_rectangle([outer_x, y_cur, outer_x + left_w, y_cur + col_hdr_h - 4], radius=6, fill=(51, 65, 85))
    draw.text((outer_x + left_w // 2 - 115, y_cur + 6), "INPUT (Original Image)", fill=(255, 255, 255), font=f_col)

    draw.rounded_rectangle([right_x, y_cur, right_x + left_w, y_cur + col_hdr_h - 4], radius=6, fill=(21, 128, 61))
    draw.text((right_x + left_w // 2 - 205, y_cur + 6), "OUTPUT (Text + Expiry + Non-Text Boxes & Labels)", fill=(255, 255, 255), font=f_col)

    y_cur += col_hdr_h + 6

    sections = [
        ("FRONT SIDE (F1-F4: Standard, Angled & QR Samples)", DEMO_FRONT, (29, 78, 216)),
        ("BACK SIDE (B1-B4: Chip, Red Seal & 2 Separate Fingerprints)", DEMO_BACK, (180, 83, 9)),
    ]

    short_names = {
        "portrait": "portrait",
        "qr": "qr",
        "chip_yellow": "chip",
        "seal_red": "seal",
        "fingerprint_1": "fp_1",
        "fingerprint_2": "fp_2",
    }

    for sec_title, items, sec_rgb in sections:
        draw.rounded_rectangle([outer_x, y_cur, W - outer_x, y_cur + sec_hdr_h - 6], radius=6, fill=sec_rgb)
        draw.text((outer_x + 16, y_cur + 7), sec_title, fill=(255, 255, 255), font=f_sec)
        y_cur += sec_hdr_h

        div_x = outer_x + left_w + mid_gap // 2
        sec_h = 2 * (th + cap_h) + pad_y
        draw.line([(div_x, y_cur - 2), (div_x, y_cur + sec_h)], fill=(148, 163, 184), width=3)

        for i, (tag, fname) in enumerate(items):
            r, c = divmod(i, 2)
            row_y = y_cur + r * (th + cap_h + pad_y)
            in_x = outer_x + c * (tw + pad_x)
            out_x = right_x + c * (tw + pad_x)

            entry = demo_cache[fname]
            in_pil = Image.fromarray(cv2.cvtColor(entry["orig_bgr"], cv2.COLOR_BGR2RGB))
            out_pil = draw_labeled_output(entry["card_bgr"], entry["regions"], entry["lines"])

            # INPUT tile (badge placed cleanly in caption bar)
            draw.rectangle([in_x - 1, row_y - 1, in_x + tw + 1, row_y + th + cap_h + 1], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
            canvas.paste(fit_pil_tile(in_pil, tw, th), (in_x, row_y))
            bw_in = draw_badge(draw, in_x + 8, row_y + th + 6, f"{tag} IN", (30, 41, 59), f_badge)
            draw.text((in_x + bw_in + 16, row_y + th + 10), f"{fname} ({entry['orig_bgr'].shape[1]}x{entry['orig_bgr'].shape[0]})", fill=(51, 65, 85), font=f_cap)

            # OUTPUT tile (badge placed cleanly in caption bar)
            draw.rectangle([out_x - 1, row_y - 1, out_x + tw + 1, row_y + th + cap_h + 1], fill=(255, 255, 255), outline=(22, 163, 74), width=2)
            canvas.paste(fit_pil_tile(out_pil, tw, th), (out_x, row_y))
            bw_out = draw_badge(draw, out_x + 8, row_y + th + 6, f"{tag} OUT", (22, 163, 74), f_badge)
            kinds_str = ", ".join(short_names.get(reg["kind"], reg["kind"]) for reg in entry["regions"])
            draw.text((out_x + bw_out + 16, row_y + th + 10), f"{len(entry['lines'])} text boxes | non-text: [{kinds_str}]", fill=(21, 128, 61), font=f_cap)

        y_cur += sec_h + 24

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92, optimize=True)
    print(f"Saved demo grid: {out_path} ({canvas.size[0]}x{canvas.size[1]}, {out_path.stat().st_size / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Benchmark the Vietnamese CCCD OCR pipeline on data/test/.")
    parser.add_argument("--data-dir", default=str(SCRIPT_DIR / "data" / "test"), help="Directory containing images/ and ground_truth.json")
    parser.add_argument("--corners", required=True, help="Path to corners.onnx")
    parser.add_argument("--det", required=True, help="Path to PP-OCRv6_det_small.onnx")
    parser.add_argument("--rec", required=True, help="Path to rec_vi.onnx")
    parser.add_argument("--dict", required=True, help="Path to dict.txt")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for ONNX Runtime")
    parser.add_argument("--save-json", help="Optional path to save full benchmark metrics JSON")
    parser.add_argument("--save-demo", help="Optional path to save 4x4 labeled demo JPEG")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    gt_items = json.loads((data_dir / "ground_truth.json").read_text(encoding="utf-8"))
    demo_names = {fname for _, fname in DEMO_FRONT + DEMO_BACK}

    so1 = ort.SessionOptions()
    so1.intra_op_num_threads = 1
    so1.inter_op_num_threads = 1
    corner_sess = ort.InferenceSession(args.corners, sess_options=so1, providers=["CPUExecutionProvider"])

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    det_sess = ort.InferenceSession(args.det, sess_options=so, providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(args.rec, sess_options=so, providers=["CPUExecutionProvider"])
    vocab = load_vocab(args.dict)

    records = []
    demo_cache = {}
    stats_region = {
        "front_total": 0, "portrait_ok": 0,
        "qr_gt_pos": 0, "qr_tp": 0, "qr_gt_neg": 0, "qr_fp": 0,
        "back_total": 0, "chip_ok": 0, "seal_ok": 0, "two_fp_ok": 0,
    }

    for idx, sample in enumerate(gt_items, 1):
        fname = sample["image"]
        img_path = data_dir / "images" / fname
        orig_bgr = cv2.imread(str(img_path))
        if orig_bgr is None:
            raise FileNotFoundError(f"Failed to read test image: {img_path}")

        t0 = time.perf_counter()
        card_det = detect_card_corners(orig_bgr, corner_sess)
        card_ms = (time.perf_counter() - t0) * 1000
        if card_det is None:
            print(f"[{idx:02d}/{len(gt_items)}] {fname:<12} CARD_DETECT_FAILED")
            records.append({"image": fname, "ok": False})
            continue
        card_bgr = rectify_card(orig_bgr, card_det["corners"])

        t1 = time.perf_counter()
        masked_bgr, regions = mask_non_text_regions(card_bgr, card_det["side"])
        mask_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        boxes = detect_text_boxes(masked_bgr, det_sess)
        det_ms = (time.perf_counter() - t2) * 1000

        t3 = time.perf_counter()
        raw_items = []
        for box, det_score in boxes:
            text, rec_score = recognize_line(crop_text_box(masked_bgr, box), rec_sess, vocab)
            raw_items.append({
                "text": text,
                "det_score": round(det_score, 4),
                "rec_score": round(rec_score, 4),
                "box": np.round(box, 1).tolist(),
            })
        lines = sort_lines_by_region(raw_items, masked_bgr.shape, card_det["side"])
        rec_ms = (time.perf_counter() - t3) * 1000
        total_ms = card_ms + mask_ms + det_ms + rec_ms

        kinds = [r["kind"] for r in regions]
        if card_det["side"] == "front":
            stats_region["front_total"] += 1
            if "portrait" in kinds:
                stats_region["portrait_ok"] += 1
            has_qr_gt = bool(sample.get("has_qr", False))
            has_qr_pred = "qr" in kinds
            if has_qr_gt:
                stats_region["qr_gt_pos"] += 1
                if has_qr_pred:
                    stats_region["qr_tp"] += 1
            else:
                stats_region["qr_gt_neg"] += 1
                if has_qr_pred:
                    stats_region["qr_fp"] += 1
        else:
            stats_region["back_total"] += 1
            if "chip_yellow" in kinds:
                stats_region["chip_ok"] += 1
            if "seal_red" in kinds:
                stats_region["seal_ok"] += 1
            if "fingerprint_1" in kinds and "fingerprint_2" in kinds:
                stats_region["two_fp_ok"] += 1

        ev = evaluate_fields(sample["fields"], lines)
        ed_nosp = sum(x["ed_nosp"] for x in ev.values())
        ex_nosp = sum(int(x["exact_nosp"]) for x in ev.values())
        print(
            f"[{idx:02d}/{len(gt_items)}] {fname:<12} ({card_det['side']:<5}, conf={card_det['confidence']:.3f}) "
            f"boxes={len(lines):>2} regions={kinds} | "
            f"{total_ms:6.1f}ms | exact_nosp={ex_nosp}/{len(ev)} ed_nosp={ed_nosp}",
            flush=True,
        )

        if fname in demo_names:
            demo_cache[fname] = {
                "orig_bgr": orig_bgr,
                "card_bgr": card_bgr,
                "regions": regions,
                "lines": lines,
            }

        records.append({
            "image": fname,
            "group": sample.get("group", ""),
            "ok": True,
            "side": card_det["side"],
            "card_confidence": round(card_det["confidence"], 4),
            "regions": kinds,
            "num_boxes": len(lines),
            "card_ms": round(card_ms, 2),
            "mask_ms": round(mask_ms, 2),
            "det_ms": round(det_ms, 2),
            "rec_ms": round(rec_ms, 2),
            "total_ms": round(total_ms, 2),
            "eval": ev,
        })

    ok_recs = [r for r in records if r["ok"]]
    tot_raw_ed = tot_raw_len = tot_nosp_ed = tot_nosp_len = 0
    exact_raw = exact_nosp = n_fields = 0
    by_field = {}
    for r in ok_recs:
        for fn, fval in r["eval"].items():
            n_fields += 1
            tot_raw_ed += fval["ed_raw"]
            tot_raw_len += fval["len_raw"]
            tot_nosp_ed += fval["ed_nosp"]
            tot_nosp_len += fval["len_nosp"]
            exact_raw += int(fval["exact_raw"])
            exact_nosp += int(fval["exact_nosp"])
            bf = by_field.setdefault(fn, {"n": 0, "ed_raw": 0, "len_raw": 0, "ed_nosp": 0, "len_nosp": 0, "ex_raw": 0, "ex_nosp": 0})
            bf["n"] += 1
            bf["ed_raw"] += fval["ed_raw"]
            bf["len_raw"] += fval["len_raw"]
            bf["ed_nosp"] += fval["ed_nosp"]
            bf["len_nosp"] += fval["len_nosp"]
            bf["ex_raw"] += int(fval["exact_raw"])
            bf["ex_nosp"] += int(fval["exact_nosp"])

    summary = {
        "total_images": len(gt_items),
        "card_detected": len(ok_recs),
        "n_fields": n_fields,
        "region_detection": stats_region,
        "latency_ms": {
            "card_mean": round(float(np.mean([r["card_ms"] for r in ok_recs])), 1),
            "mask_mean": round(float(np.mean([r["mask_ms"] for r in ok_recs])), 1),
            "det_mean": round(float(np.mean([r["det_ms"] for r in ok_recs])), 1),
            "rec_mean": round(float(np.mean([r["rec_ms"] for r in ok_recs])), 1),
            "total_mean": round(float(np.mean([r["total_ms"] for r in ok_recs])), 1),
            "total_p95": round(float(np.percentile([r["total_ms"] for r in ok_recs], 95)), 1),
        },
        "avg_text_boxes": round(float(np.mean([r["num_boxes"] for r in ok_recs])), 1),
        "cer_raw_pct": round(100 * tot_raw_ed / max(tot_raw_len, 1), 2),
        "cer_raw_edits": tot_raw_ed,
        "cer_raw_chars": tot_raw_len,
        "cer_nosp_pct": round(100 * tot_nosp_ed / max(tot_nosp_len, 1), 2),
        "cer_nosp_edits": tot_nosp_ed,
        "cer_nosp_chars": tot_nosp_len,
        "exact_raw": exact_raw,
        "exact_raw_pct": round(100 * exact_raw / max(n_fields, 1), 2),
        "exact_nosp": exact_nosp,
        "exact_nosp_pct": round(100 * exact_nosp / max(n_fields, 1), 2),
        "by_field": by_field,
    }

    print("\n================ BENCHMARK SUMMARY ================")
    print(f"Images detected: {summary['card_detected']}/{summary['total_images']} | Avg text boxes: {summary['avg_text_boxes']}")
    print(
        f"Front regions (n={stats_region['front_total']}): "
        f"portrait={stats_region['portrait_ok']}/{stats_region['front_total']}, "
        f"qr_TP={stats_region['qr_tp']}/{stats_region['qr_gt_pos']}, "
        f"qr_FP={stats_region['qr_fp']}/{stats_region['qr_gt_neg']}"
    )
    print(
        f"Back regions  (n={stats_region['back_total']}): "
        f"chip_yellow={stats_region['chip_ok']}/{stats_region['back_total']}, "
        f"seal_red={stats_region['seal_ok']}/{stats_region['back_total']}, "
        f"2_separate_fingerprints={stats_region['two_fp_ok']}/{stats_region['back_total']}"
    )
    lat = summary["latency_ms"]
    print(
        f"Latency (ms): card={lat['card_mean']}, mask={lat['mask_mean']}, "
        f"det={lat['det_mean']}, rec={lat['rec_mean']} | "
        f"total mean={lat['total_mean']}, p95={lat['total_p95']}"
    )
    print(
        f"CER raw: {summary['cer_raw_pct']:.2f}% ({tot_raw_ed}/{tot_raw_len}) | "
        f"Exact raw: {exact_raw}/{n_fields} ({summary['exact_raw_pct']:.1f}%)"
    )
    print(
        f"CER no-space: {summary['cer_nosp_pct']:.2f}% ({tot_nosp_ed}/{tot_nosp_len}) | "
        f"Exact no-space: {exact_nosp}/{n_fields} ({summary['exact_nosp_pct']:.1f}%)"
    )

    print(f"\n{'Field':<34} | {'n':>2} | {'CER raw':>8} | {'CER nosp':>8} | {'Exact raw':>12} | {'Exact nosp':>12}")
    print("-" * 92)
    for fn in sorted(by_field.keys()):
        b = by_field[fn]
        print(
            f"{fn:<34} | {b['n']:>2} | "
            f"{100 * b['ed_raw'] / b['len_raw']:>7.2f}% | "
            f"{100 * b['ed_nosp'] / b['len_nosp']:>7.2f}% | "
            f"{b['ex_raw']:>2}/{b['n']} ({100 * b['ex_raw'] / b['n']:>4.0f}%) | "
            f"{b['ex_nosp']:>2}/{b['n']} ({100 * b['ex_nosp'] / b['n']:>4.0f}%)"
        )

    print("\n=== ERRORS (ed_nosp > 0) ===")
    for r in ok_recs:
        for fn, fval in r["eval"].items():
            if fval["ed_nosp"] > 0:
                print(f"  {r['image']} | {fn} | ed_nosp={fval['ed_nosp']} | GT={fval['gt']!r} | PRED={fval['pred_span']!r}")

    if args.save_json:
        out_json = Path(args.save_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report: {out_json}")

    if args.save_demo:
        render_test_demo_grid(demo_cache, args.save_demo)


if __name__ == "__main__":
    main()
