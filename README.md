# Vietnamese CCCD OCR (ONNX Runtime)

Fast, lightweight, pure-CPU OCR pipeline for **Vietnamese Citizen Identity Cards (CCCD / eKYC)** powered by **YOLO11n-pose** and **PP-OCRv6** in **ONNX Runtime** — **no PyTorch required**.

![OCR CCCD Test Demo](assets/test_demo.jpg)

> **Demo layout (4×4 grid):** Top half = **Front side** (`F1–F4`, including angled and QR samples). Bottom half = **Back side** (`B1–B4`, with chip, red seal, and two separate fingerprint boxes). Left two columns = **Original Input**. Right two columns = **Output** displaying every detected box and label (`text`, `expiry`, `portrait`, `qr`, `chip_yellow`, `seal_red`, `fingerprint_1`, `fingerprint_2`).

## Key Features

- **Pure ONNX Runtime (CPU-only):** No PyTorch, PaddlePaddle, or Ultralytics runtime dependencies needed for inference.
- **Color-preserving masking:** Removes non-text distractions (portrait photo, QR code, gold chip, red seal, and two separate fingerprints) while keeping all text regions in original BGR color for stronger Vietnamese diacritic accuracy.
- **Full Vietnamese diacritics:** Uses `PP-OCRv6-small-rec-vi` (`18,796`-character dictionary covering all 134/134 Vietnamese accented letters).
- **Region-aware line ordering:** Separates the front-side bottom-left `expiry` block so expiry dates never interleave with multi-line addresses.
- **Zero false-positive QR masking:** Combines near-square quad geometry validation, dark monochrome interior classification, and OpenCV QR decoding.

## Pipeline Architecture

1. **Step 1 — 4-Corner Detection & Rectification** ([`preprocess.py`](preprocess.py)): Detects `cccd_front` / `cccd_back` and 4 clockwise corners via `corners.onnx` (`YOLO11n-pose`), then warps to `1280 × 807` (ID-1 aspect ratio).
2. **Step 2 — Non-Text Detection, Classification & White-Masking** ([`preprocess.py`](preprocess.py)):
   - *Front:* Tight CIE Lab outward scan for `portrait` + near-square dark-interior `qr` detection & classification.
   - *Back:* HSV color-blob detection for `chip_yellow` and `seal_red` + low-saturation ridge segmentation separating `fingerprint_1` and `fingerprint_2`.
3. **Step 3 — Text Line Detection** ([`ocr_engine.py`](ocr_engine.py)): DB text detector via `PP-OCRv6_det_small.onnx`.
4. **Step 4 — Vietnamese Text Recognition** ([`ocr_engine.py`](ocr_engine.py)): CTC line recognizer via `rec_vi.onnx` + `dict.txt`.
5. **Step 5 — Region-Aware Sorting** ([`ocr_engine.py`](ocr_engine.py)): Groups lines into `main` and `expiry` regions sorted top-to-bottom, left-to-right.

## Repository Structure

```text
OCR CCCD/
├── main.py              # CLI entry point & CCCDOCRScanner orchestrator
├── preprocess.py        # Steps 1-2: 4-corner detection, warp, region masking
├── ocr_engine.py        # Steps 3-5: text detection, recognition, line sorting
├── benchmark.py         # Evaluation script & 4x4 labeled demo renderer
├── requirements.txt     # Lightweight CPU dependencies (no PyTorch)
├── README.md            # Project documentation & benchmark report
├── assets/
│   └── test_demo.jpg    # 4x4 grid visual demo (front/back, input/output boxes)
└── data/
    └── test/
        ├── images/      # 15 synthetic CCCD test images (10 front w/ 2 QR, 5 back)
        └── ground_truth.json  # 80 labeled fields across all 15 test images
```

## Pretrained Models

Download the 4 required files before running inference or benchmarks:

| Component | File | Source (Hugging Face) |
|---|---|---|
| 4-Corner Detector (`~10.5 MB`) | `model.onnx` (pass as `--corners`) | [chieneg/vietnamese-cccd-4corner-detector](https://huggingface.co/chieneg/vietnamese-cccd-4corner-detector) |
| Text Detector (`~9.5 MB`) | `onnx/PP-OCRv6_det_small.onnx` | [arankays/pp-ocrv6-small-onnx](https://huggingface.co/arankays/pp-ocrv6-small-onnx) |
| Vietnamese Recognizer (`~20.3 MB`) | `rec_vi.onnx` | [antialberteinstein/PP-OCRv6-small-rec-vi](https://huggingface.co/antialberteinstein/PP-OCRv6-small-rec-vi) |
| Vietnamese Dictionary (`~74 KB`) | `dict.txt` (18,796 chars) | [antialberteinstein/PP-OCRv6-small-rec-vi](https://huggingface.co/antialberteinstein/PP-OCRv6-small-rec-vi) |

## Installation

```bash
pip install -r requirements.txt
```

## Quickstart

Run OCR on a single CCCD image:

```bash
python main.py data/test/images/ocr_00.jpg \
  --corners models/corners.onnx \
  --det models/PP-OCRv6_det_small.onnx \
  --rec models/rec_vi.onnx \
  --dict models/dict.txt
```

Run the full evaluation benchmark on `data/test/` (and optionally regenerate `assets/test_demo.jpg` and export a JSON report):

```bash
python benchmark.py \
  --data-dir data/test \
  --corners models/corners.onnx \
  --det models/PP-OCRv6_det_small.onnx \
  --rec models/rec_vi.onnx \
  --dict models/dict.txt \
  --save-demo assets/test_demo.jpg \
  --save-json results/benchmark.json
```

## Benchmark Results (`data/test/`)

Measured on **15 synthetic test images** (**10 front** including **2 QR samples**, **5 back**, **80 labeled fields**) on **4-core CPU** with ONNX Runtime (`threads=4`).

### Overall Summary

| Metric | Result |
|---|---|
| Card 4-corner detection | **15 / 15 (100%)** |
| Front portrait detection | **10 / 10 (100%)** |
| Front QR detection (TP / FP) | **2 / 2 TP**, **0 / 8 FP** |
| Back chip / red seal / 2 separate fingerprints | **5 / 5**, **5 / 5**, **5 / 5 (100%)** |
| Average text boxes per card | **19.1** |
| Latency breakdown (mean ms/image) | `card=141.3`, `mask=119.4`, `det=703.0`, `rec=471.8` |
| Total end-to-end latency | **1,435.5 ms mean** (`2,091.1 ms P95`) |
| **CER (no-space)** | **0.54%** (6 / 1,117 chars) |
| **Exact Match (no-space)** | **76 / 80 (95.0%)** |
| CER (raw, incl. spaces) | **3.35%** (43 / 1,285 chars) |
| Exact Match (raw, incl. spaces) | **60 / 80 (75.0%)** |

### Per-Field Accuracy

| Field | Samples | CER (raw) | CER (no-space) | Exact Match (raw) | Exact Match (no-space) |
|---|---:|---:|---:|---:|---:|
| `date_of_birth` | 10 | 0.00% | **0.00%** | 10/10 (100%) | **10/10 (100%)** |
| `expiry_date` | 9 | 0.00% | **0.00%** | 9/9 (100%) | **9/9 (100%)** |
| `full_name` | 10 | 4.67% | **0.00%** | 4/10 (40%) | **10/10 (100%)** |
| `issue_date` | 5 | 0.00% | **0.00%** | 5/5 (100%) | **5/5 (100%)** |
| `issuing_authority` | 1 | 5.00% | 4.26% | 0/1 (0%) | 0/1 (0%) |
| `nationality` | 10 | 0.00% | **0.00%** | 10/10 (100%) | **10/10 (100%)** |
| `number` | 10 | 0.00% | **0.00%** | 10/10 (100%) | **10/10 (100%)** |
| `personal_identification_features` | 5 | 2.44% | **0.00%** | 2/5 (40%) | **5/5 (100%)** |
| `place_of_origin` | 5 | 5.97% | 0.92% | 0/5 (0%) | 4/5 (80%) |
| `place_of_residence` | 5 | 7.49% | 1.43% | 0/5 (0%) | 3/5 (60%) |
| `sex` | 10 | 0.00% | **0.00%** | 10/10 (100%) | **10/10 (100%)** |

> Only **6 character errors** occur across 1,117 non-space characters: `ocr_01.jpg` (`issuing_authority`, 2 chars), `ocr_03.jpg` (`place_of_residence`, 1 case char `Số`→`SỐ`), and `qr_01.jpg` (`place_of_origin` + `place_of_residence`, 3 chars: `Nẵng`→`Năng` ×2, `I`→`l`).

## Known Limitations

- **Spacing on multi-word lines:** `antialberteinstein/PP-OCRv6-small-rec-vi` was fine-tuned on single-word crops, so it occasionally drops spaces on long text lines (which explains the gap between `CER raw` 3.35% and `CER no-space` 0.54%). Adding a lightweight post-processor (word segmentation or Vietnamese administrative dictionary matching) restores spaces cleanly.
- **Synthetic test set:** Metrics above are measured on clean synthetic CCCD samples (`data/test/`). Real-world mobile captures with glare, severe blur, or occluded corners should be validated separately and paired with a capture quality gate.
