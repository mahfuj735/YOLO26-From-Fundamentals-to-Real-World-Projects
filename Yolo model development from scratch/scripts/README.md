# Runnable Scripts

This directory will host the end-to-end command-line entry points for validating, training, evaluating, and exporting YOLO26 built from scratch:

- `sanity_check.py` — Verify tensor shapes, parameter counts (`n/s/m/l/x`), gradient flow, and 1-batch overfitting.
- `train.py` — Full training loop with AMP, MuSGD, ProgLoss, EMA, checkpointing, and loss/mAP curves.
- `eval.py` — Evaluate `mAP@0.5` and `mAP@0.5:0.95` on validation datasets.
- `infer.py` — Native **NMS-Free** inference on images, videos, and webcams using the One-to-One head.
- `export_onnx.py` — Export trained weights to ONNX format and benchmark latency.
