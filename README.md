# Vietnamese CCCD OCR (ONNX Runtime)

Fast, lightweight, pure-CPU OCR pipeline for **Vietnamese Citizen Identity Cards (CCCD / eKYC)** powered by **YOLO11n-pose** and **PP-OCRv6** in **ONNX Runtime**.

![OCR CCCD Test Demo](assets/test_demo.jpg)

## Key Features

- **Card Localization & Rectification:** Detects the 4 corners of the CCCD (`front` / `back`) and perspective-warps it into a flat, standard-ratio card (`1280 × 807`).
- **Tight Non-Text Region Detection & Masking:** Accurately locates and masks the portrait photo border, QR code, gold chip, red seal, and two separate fingerprint boxes while preserving original color for text regions.
- **Fast Text Detection & Image-to-Text OCR:** Detects text boxes and extracts full Vietnamese text in **~1.17 s** (`det=703.0 ms + rec=471.8 ms`; **~1.44 s** end-to-end on a **4-core CPU**, using **~422–439 MB peak RAM** per single run, `~146 MB` after model load).

## Pipeline Architecture

```text
Input Image -> [1] 4-Corner Warp -> [2] Mask Non-Text -> [3] Text Detection -> [4] Vietnamese OCR -> [5] Region Sorting
```

1. **4-Corner Warp** ([`preprocess.py`](preprocess.py)): Finds the card side (`front`/`back`) and 4 corners, then flattens it to `1280 × 807`.
2. **Mask Non-Text** ([`preprocess.py`](preprocess.py)): Masks `portrait`/`qr` (front) or `chip_yellow`/`seal_red`/`fingerprint_1`/`fingerprint_2` (back) to white while keeping text in original color.
3. **Text Detection** ([`ocr_engine.py`](ocr_engine.py)): Locates text line boxes with `PP-OCRv6_det_small.onnx`.
4. **Vietnamese OCR** ([`ocr_engine.py`](ocr_engine.py)): Reads each cropped line with full Vietnamese diacritics via `rec_vi.onnx` + `dict.txt`.
5. **Region Sorting** ([`ocr_engine.py`](ocr_engine.py)): Separates `main` and `expiry` blocks, sorted top-to-bottom and left-to-right.

## Repository Structure

```text
OCR CCCD/
├── main.py              # CLI entry point & CCCDOCRScanner orchestrator
├── preprocess.py        # Steps 1-2: 4-corner detection, warp, region masking
├── ocr_engine.py        # Steps 3-5: text detection, recognition, line sorting
├── benchmark.py         # Evaluation script & 4x4 labeled demo renderer
├── requirements.txt     # Lightweight CPU dependencies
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

Measured on **15 synthetic test images** (**10 front** including **2 QR samples**, **5 back**, **80 labeled fields**) on a **4-core CPU** (`Intel Xeon @ 2.00GHz`, ONNX Runtime `threads=4`).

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
| Peak RAM (1 single run, 4-core CPU) | **~422–439 MB** (`~146 MB` loaded idle) |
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

### Errors

6 character edits across 1,117 non-space characters:

| Image | Field | Ground Truth | Prediction | Edits | Reason |
|---|---|---|---|---:|---|
| `ocr_01.jpg` | `issuing_authority` | `...TRƯỞNG...VỀ...` | `...TRƯỜNG...VÊ...` | 2 | Small uppercase diacritics on back side (`Ở`→`Ờ`, `Ề`→`Ê`) |
| `ocr_03.jpg` | `place_of_residence` | `Số 45...` | `SỐ 45...` | 1 | Uppercase/lowercase confusion on accented `ố`→`Ố` |
| `qr_01.jpg` | `place_of_origin` | `...Đà Nẵng` | `...Đà Năng` | 1 | Dropped tilde diacritic (`ẵ`→`ă`) |
| `qr_01.jpg` | `place_of_residence` | `...Hải Châu I...Đà Nẵng` | `...Hải Châul...Đà Năng` | 2 | Sans-serif `I`→`l` confusion and dropped tilde (`ẵ`→`ă`) |

## Known Limitations

- **Spacing on multi-word lines:** `antialberteinstein/PP-OCRv6-small-rec-vi` was fine-tuned on single-word crops, so it occasionally drops spaces on long text lines (which explains the gap between `CER raw` 3.35% and `CER no-space` 0.54%). Adding a lightweight post-processor (word segmentation or Vietnamese administrative dictionary matching) restores spaces cleanly.
- **Synthetic test set:** Metrics above are measured on clean synthetic CCCD samples (`data/test/`). Real-world mobile captures with glare, severe blur, or occluded corners should be validated separately and paired with a capture quality gate.
