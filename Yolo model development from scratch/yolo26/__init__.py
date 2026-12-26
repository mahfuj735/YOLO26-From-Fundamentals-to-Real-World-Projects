"""YOLO26 from-scratch PyTorch implementation package.

Planned core modules:
- blocks.py: Conv, DWConv, Bottleneck, C3k, C3k2, SPPF, PSABlock, C2PSA
- backbone.py: 11-layer feature extraction backbone (P1-P5)
- neck.py: FPN (top-down) + PAN (bottom-up) multi-scale feature fusion
- head.py: Anchor-free, DFL-free (reg_max=1) dual detection head (one-to-many & one-to-one)
- model.py: Assembled YOLO26 model with n/s/m/l/x scaling
- assigner.py: Small-Target-Aware Label Assignment (STAL) & Task-Aligned matching
- loss.py: CIoU box loss, BCE classification loss, and Progressive Loss (ProgLoss)
- optimizer.py: MuSGD hybrid optimizer (Muon + Momentum SGD) and Model EMA
- metrics.py: IoU, Precision, Recall, mAP@50, and mAP@50:95 evaluation
"""
