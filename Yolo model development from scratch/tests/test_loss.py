"""Unit tests for STAL Assigner, ProgLoss, MuSGD Optimizer, and DetectionMetrics."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo26 import YOLO26
from yolo26.assigner import STALAssigner, bbox_ciou
from yolo26.loss import YOLO26Loss
from yolo26.metrics import DetectionMetrics
from yolo26.optimizer import ModelEMA, MuSGD, build_cosine_scheduler


def test_ciou_identity_and_bounds() -> None:
    boxes = torch.tensor([[10.0, 20.0, 110.0, 120.0], [50.0, 50.0, 80.0, 90.0]])
    ciou_same = bbox_ciou(boxes, boxes)
    assert torch.allclose(ciou_same, torch.ones_like(ciou_same), atol=1e-5)

    shifted = boxes + 300.0
    ciou_far = bbox_ciou(boxes, shifted)
    assert (ciou_far < 0.0).all()


def test_stal_assigns_small_objects() -> None:
    assigner = STALAssigner(topk=10, num_classes=3, small_obj_area=32.0 * 32.0)
    # 16x16 coarse grid (stride 32 -> 512px) where a tiny 8x8 object falls between centers
    gy, gx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    anchors_px = (torch.stack((gx, gy), dim=-1).reshape(-1, 2).float() + 0.5) * 32.0
    n = anchors_px.shape[0]

    pred_scores = torch.full((1, n, 3), 0.2)
    pred_bboxes = torch.cat((anchors_px - 16.0, anchors_px + 16.0), dim=-1).unsqueeze(0)
    gt_labels = torch.tensor([[[1]]], dtype=torch.long)
    # Tiny 8x8 object placed between anchor centers (16, 16) and (48, 48)
    gt_bboxes = torch.tensor([[[28.0, 28.0, 36.0, 36.0]]])
    mask_gt = torch.ones((1, 1, 1))

    target_bboxes, target_scores, fg_mask = assigner(
        pred_scores, pred_bboxes, anchors_px, gt_labels, gt_bboxes, mask_gt
    )
    assert fg_mask.sum().item() >= 1, "STAL failed to assign any positive anchor to a tiny object!"
    assert target_bboxes.shape == (1, n, 4)
    assert target_scores.shape == (1, n, 3)


def test_progloss_schedule_and_musgd_step() -> None:
    torch.manual_seed(42)
    model = YOLO26(nc=3, scale="n", end2end=True)
    criterion = YOLO26Loss(num_classes=3)
    optimizer = MuSGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = build_cosine_scheduler(optimizer, total_epochs=20, warmup_epochs=3)
    ema = ModelEMA(model)

    # Check ProgLoss shifts emphasis toward One-to-One over epochs with constant sum
    w_o2m_start, w_o2o_start = criterion.get_progloss_weights(0, 100)
    w_o2m_end, w_o2o_end = criterion.get_progloss_weights(99, 100)
    assert w_o2o_end > w_o2o_start
    assert w_o2m_end < w_o2m_start
    assert abs((w_o2m_start + w_o2o_start) - (w_o2m_end + w_o2o_end)) < 1e-6

    x = torch.randn(2, 3, 160, 160)
    targets = torch.tensor(
        [
            [0.0, 0.0, 0.50, 0.50, 0.30, 0.30],
            [1.0, 2.0, 0.30, 0.40, 0.20, 0.25],
        ]
    )

    model.train()
    losses = []
    for _ in range(6):
        optimizer.zero_grad()
        preds = model(x)
        loss, _ = criterion(preds, targets, img_size=160, epoch=0, total_epochs=10)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        ema.update(model)
        losses.append(float(loss.item()))

    scheduler.step()
    assert losses[-1] < losses[0], f"Expected loss decrease with MuSGD, got {losses}"


def test_detection_metrics_perfect_score() -> None:
    metrics = DetectionMetrics(num_classes=3)
    dets = torch.tensor(
        [
            [
                [10.0, 10.0, 60.0, 60.0, 0.95, 0.0],
                [100.0, 100.0, 180.0, 180.0, 0.92, 2.0],
            ]
        ]
    )
    gt_boxes = [torch.tensor([[10.0, 10.0, 60.0, 60.0], [100.0, 100.0, 180.0, 180.0]])]
    gt_cls = [torch.tensor([0, 2], dtype=torch.long)]
    metrics.update(dets, gt_boxes, gt_cls)
    res = metrics.compute()
    assert res["mAP50"] == 1.0
    assert res["mAP50_95"] == 1.0
