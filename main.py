#!/usr/bin/env python3
"""Main CLI entry point for the Vietnamese CCCD OCR pipeline (pure ONNX + OpenCV, no PyTorch)."""

import argparse
import json

import cv2
import numpy as np
import onnxruntime as ort

from ocr_engine import (
    crop_text_box,
    detect_text_boxes,
    load_vocab,
    recognize_line,
    sort_lines_by_region,
)
from preprocess import detect_card_corners, mask_non_text_regions, rectify_card


class CCCDOCRScanner:
    def __init__(self, corners_onnx, det_onnx, rec_onnx, dict_path, num_threads=4):
        so1 = ort.SessionOptions()
        so1.intra_op_num_threads = 1
        so1.inter_op_num_threads = 1
        self.corner_session = ort.InferenceSession(str(corners_onnx), sess_options=so1, providers=["CPUExecutionProvider"])

        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        self.det_session = ort.InferenceSession(str(det_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self.rec_session = ort.InferenceSession(str(rec_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self.vocab = load_vocab(dict_path)

    def scan(self, image_bgr):
        # Step 1: Detect 4 card corners & rectify perspective
        card_det = detect_card_corners(image_bgr, self.corner_session)
        if card_det is None:
            return {"status": "no_card", "lines": []}
        card = rectify_card(image_bgr, card_det["corners"])

        # Step 2: Detect, classify & white-mask non-text regions (original color preserved)
        masked_card, regions = mask_non_text_regions(card, card_det["side"])

        # Steps 3 & 4: Detect text lines & recognize Vietnamese text
        boxes = detect_text_boxes(masked_card, self.det_session)
        raw_items = []
        for box, det_score in boxes:
            text, rec_score = recognize_line(crop_text_box(masked_card, box), self.rec_session, self.vocab)
            raw_items.append({
                "text": text,
                "det_score": round(det_score, 4),
                "rec_score": round(rec_score, 4),
                "box": np.round(box, 1).tolist(),
            })

        # Step 5: Sort lines by region
        lines = sort_lines_by_region(raw_items, masked_card.shape, card_det["side"])
        return {
            "status": "ok",
            "side": card_det["side"],
            "card_confidence": round(card_det["confidence"], 4),
            "masked_regions": [
                {
                    "kind": r["kind"],
                    "box": [
                        int(r["polygon"][:, 0].min()),
                        int(r["polygon"][:, 1].min()),
                        int(r["polygon"][:, 0].max()),
                        int(r["polygon"][:, 1].max()),
                    ],
                }
                for r in regions
            ],
            "lines": lines,
        }


def main():
    parser = argparse.ArgumentParser(description="Run the clean Vietnamese CCCD OCR pipeline (ONNX + OpenCV).")
    parser.add_argument("image", help="Path to input CCCD image")
    parser.add_argument("--corners", required=True, help="Path to corners.onnx")
    parser.add_argument("--det", required=True, help="Path to PP-OCRv6_det_small.onnx")
    parser.add_argument("--rec", required=True, help="Path to rec_vi.onnx")
    parser.add_argument("--dict", required=True, help="Path to dict.txt (18,796 characters)")
    parser.add_argument("--threads", type=int, default=4, help="Number of CPU threads for ONNX Runtime")
    args = parser.parse_args()

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {args.image}")

    scanner = CCCDOCRScanner(args.corners, args.det, args.rec, args.dict, num_threads=args.threads)
    result = scanner.scan(image_bgr)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
