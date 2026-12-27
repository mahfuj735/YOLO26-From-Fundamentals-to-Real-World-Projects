# YOLO26 Model Development from Scratch (PyTorch)

A complete, modular, from-scratch **PyTorch** implementation and interactive 3D simulator for the **YOLO26** object detection architecture—covering every component from `Conv` / `C3k2` / `SPPF` / `C2PSA` to **DFL-Free (`reg_max = 1`)**, **STAL**, **ProgLoss**, **MuSGD**, and native **NMS-Free** inference.

[![Live 3D Simulator](https://img.shields.io/badge/Live%203D%20Simulator-GitHub%20Pages-0284c7?style=for-the-badge)](https://mahfuj735.github.io/YOLO26-From-Fundamentals-to-Real-World-Projects/Yolo%20model%20development%20from%20scratch/simulator/)
[![Open Train Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mahfuj735/YOLO26-From-Fundamentals-to-Real-World-Projects/blob/main/Yolo%20model%20development%20from%20scratch/notebooks/02_Train_and_Infer_YOLO26_Colab.ipynb)
[![Open Architecture Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mahfuj735/YOLO26-From-Fundamentals-to-Real-World-Projects/blob/main/Yolo%20model%20development%20from%20scratch/notebooks/01_Build_YOLO26_Architecture.ipynb)

---

## Architecture & Training Pipeline

### 1. YOLO26 Model Architecture
![YOLO26 Architecture](./assets/yolo26_architecture.png)

### 2. End-to-End Training Recipe
![YOLO26 Training Pipeline](./assets/yolo26_training_pipeline.png)

---

## Verified Model Scales (`nc = 80`, `end2end = True`)

| Scale | Depth | Width | Max Ch | Neck Out Channels | Verified Params |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n** | 0.50 | 0.25 | 1024 | `(64, 128, 256)` | **2.61M** |
| **YOLO26s** | 0.50 | 0.50 | 1024 | `(128, 256, 512)` | **10.14M** |
| **YOLO26m** | 0.50 | 1.00 | 512 | `(256, 512, 512)` | **21.99M** |
| **YOLO26l** | 1.00 | 1.00 | 512 | `(256, 512, 512)` | **26.35M** |
| **YOLO26x** | 1.00 | 1.50 | 512 | `(384, 768, 768)` | **59.10M** |

---

## Quick Start (Google Colab — Recommended for Free T4 GPU)

1. Click **[Open 02_Train_and_Infer_YOLO26_Colab.ipynb in Colab](https://colab.research.google.com/github/mahfuj735/YOLO26-From-Fundamentals-to-Real-World-Projects/blob/main/Yolo%20model%20development%20from%20scratch/notebooks/02_Train_and_Infer_YOLO26_Colab.ipynb)**.
2. Go to **Runtime -> Change runtime type -> T4 GPU**.
3. Run cells 1 to 8 to verify all tests, generate a dataset, train `YOLO26n` from scratch with `MuSGD + STAL + ProgLoss + AMP + EMA`, visualize native **NMS-Free** detections, and save `best.pt` + `yolo26n.onnx` directly to Google Drive.

## Quick Start (Local CLI)

```bash
pip install -r requirements.txt

# 1. Run all 15 unit tests (blocks, 5 scales, STAL, ProgLoss, MuSGD, mAP)
pytest -v tests/

# 2. Run architecture summary + 1-batch overfit convergence check
python scripts/sanity_check.py --overfit

# 3. Generate a 250-image synthetic toy dataset
python data/generate_toy_dataset.py --output toy_dataset --num-images 250

# 4. Train YOLO26n from scratch
python scripts/train.py --data toy_dataset/data.yaml --scale n --epochs 50 --batch-size 16

# 5. Evaluate mAP@50 & mAP@50:95 (Native NMS-Free)
python scripts/eval.py --weights runs/yolo26n/best.pt --data toy_dataset/data.yaml

# 6. Run NMS-Free inference and export to ONNX
python scripts/infer.py --weights runs/yolo26n/best.pt --source toy_dataset/images/val
python scripts/export_onnx.py --weights runs/yolo26n/best.pt --out yolo26n.onnx
```

---

## Directory Structure

```text
Yolo model development from scratch/
├── README.md
├── requirements.txt
├── simulator/                  # Live interactive 3D architecture simulator
├── configs/
│   ├── yolo26.yaml             # Official 24-layer blueprint (n/s/m/l/x)
│   └── train_config.yaml       # STAL, ProgLoss, MuSGD & augmentation defaults
├── yolo26/
│   ├── blocks.py               # Conv, DWConv, Bottleneck, C2f, C3k, C3k2, SPPF, PSABlock, C2PSA
│   ├── backbone.py             # Layers 0-10 (P1-P5)
│   ├── neck.py                 # Layers 11-22 (FPN Top-Down + PAN Bottom-Up)
│   ├── head.py                 # Layer 23 (DFL-Free reg_max=1 + Dual One2Many/One2One Head)
│   ├── model.py                # Complete assembled YOLO26 + YAML scale builder
│   ├── assigner.py             # STAL (Small-Target-Aware Task-Aligned Assigner) + CIoU
│   ├── loss.py                 # CIoU + BCE + ProgLoss (Progressive O2M -> O2O)
│   ├── optimizer.py            # MuSGD (Muon Newton-Schulz + Momentum SGD) + Cosine LR + EMA
│   └── metrics.py              # Precision, Recall, mAP@50, mAP@50:95
├── data/
│   ├── generate_toy_dataset.py # Multi-scale synthetic YOLO dataset generator
│   ├── augmentations.py        # Letterbox, Mosaic, HSV, Random Horizontal Flip
│   └── dataset.py              # YOLODataset + custom collate_fn
├── scripts/
│   ├── sanity_check.py         # Scale summary, gradient check & 1-batch overfit verification
│   ├── train.py                # End-to-end training loop with AMP, EMA & resume support
│   ├── eval.py                 # Validation mAP evaluation (NMS-Free)
│   ├── infer.py                # NMS-Free image inference & visualization
│   └── export_onnx.py          # Static ONNX exporter for One-to-One head
├── notebooks/
│   ├── 01_Build_YOLO26_Architecture.ipynb
│   └── 02_Train_and_Infer_YOLO26_Colab.ipynb
├── tests/
│   ├── test_blocks.py
│   ├── test_model.py
│   └── test_loss.py
└── assets/
    ├── yolo26_architecture.png
    └── yolo26_training_pipeline.png
```

---

## Implementation Status

- [x] **Interactive 3D Architecture Simulator** (`simulator/`) — Live on GitHub Pages
- [x] **Official YAML Blueprint & Training Config** (`configs/`)
- [x] **Phase 1:** Core PyTorch Building Blocks (`yolo26/blocks.py`) + Unit Tests
- [x] **Phase 2:** 24-Layer Backbone, FPN/PAN Neck & Scale Engine (`n/s/m/l/x`)
- [x] **Phase 3:** DFL-Free Dual Detection Head (`one-to-many` + `one-to-one`)
- [x] **Phase 4:** STAL Assigner, CIoU + BCE + ProgLoss, MuSGD Optimizer & mAP Metrics
- [x] **Phase 5:** Dataset Pipeline, Sanity Check, Training, Evaluation, NMS-Free Inference & ONNX Export
- [x] **Phase 6:** Ready-to-Run Google Colab T4 GPU Notebooks (`notebooks/`)
