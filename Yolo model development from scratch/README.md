# YOLO26 Model Development from Scratch

A complete, modular workspace for understanding, visualizing, and building the **YOLO26** object detection architecture from scratch in **PyTorch**—covering every layer from input preprocessing and multi-scale feature fusion to **DFL-Free**, **NMS-Free** end-to-end detection.

### Interactive 3D Architecture Simulator
**[Launch the Live YOLO26 Simulator](https://mahfuj735.github.io/YOLO26-From-Fundamentals-to-Real-World-Projects/Yolo%20model%20development%20from%20scratch/simulator/)**

Explore the full 24-layer architecture (`Layers 0–23`), animated 3D tensor cubes (`P1–P5`), real-time feature map transformations, `C3k2`, `C2PSA Attention`, `SPPF`, `DFL-Free Head`, and scale comparisons (`n / s / m / l / x`) directly in your browser.

---

## Architecture & Training Pipeline

### 1. YOLO26 Model Architecture
![YOLO26 Architecture](./assets/yolo26_architecture.png)

### 2. End-to-End Training Recipe
![YOLO26 Training Pipeline](./assets/yolo26_training_pipeline.png)

---

## Directory Structure

```text
Yolo model development from scratch/
├── README.md                  # Module documentation and development roadmap
├── requirements.txt           # Python dependencies
├── simulator/                 # Interactive 3D web simulator (GitHub Pages live)
├── configs/                   # Architecture (yolo26.yaml) & training configs
├── yolo26/                    # Core PyTorch package (blocks, backbone, neck, head, loss, optimizer)
├── data/                      # Synthetic toy dataset generator, YOLODataset & augmentations
├── scripts/                   # CLI entry points (sanity_check, train, eval, infer, export_onnx)
├── notebooks/                 # Google Colab-ready walkthrough & training notebooks
├── tests/                     # Automated PyTest verification suite
└── assets/                    # Architecture and training pipeline diagrams
```

---

## Key YOLO26 Innovations Covered

1. **DFL-Free Box Regression (`reg_max = 1`):** Replaces 16-bin Distribution Focal Loss with direct continuous `(l, t, r, b)` regression for lower latency and simpler edge quantization.
2. **End-to-End NMS-Free Inference:** Dual-head training (**One-to-Many** auxiliary supervision + **One-to-One** main head) eliminates Non-Maximum Suppression at inference time.
3. **C3k2 + SPPF + C2PSA Backbone & FPN/PAN Neck:** Combines dual-kernel CSP blocks with Position-Sensitive Self-Attention (`C2PSA`) for rich global and multi-scale context.
4. **STAL & ProgLoss:** Small-Target-Aware Label Assignment maintains positive coverage on small objects while Progressive Loss shifts supervision smoothly toward the One-to-One head.
5. **MuSGD Optimizer:** Hybrid Momentum SGD + Muon-style orthogonalized updates for 2D/4D weight matrices.

---

## Development Roadmap

- [x] **Interactive 3D Architecture Simulator** (`simulator/`) — Live on GitHub Pages
- [x] **Official YAML Blueprint & Training Config** (`configs/`)
- [ ] **Phase 1:** Core PyTorch Building Blocks (`yolo26/blocks.py`) + Unit Tests
- [ ] **Phase 2:** 24-Layer Backbone, FPN/PAN Neck & Scale Engine (`n/s/m/l/x`)
- [ ] **Phase 3:** DFL-Free Dual Detection Head (`one-to-many` + `one-to-one`)
- [ ] **Phase 4:** STAL Assigner, CIoU + BCE + ProgLoss, and MuSGD Optimizer
- [ ] **Phase 5:** Dataset Pipeline, 1-Batch Overfit Sanity Check & Training Loop
- [ ] **Phase 6:** `mAP@50:95` Evaluation, NMS-Free Inference, ONNX Export & Colab Notebooks
