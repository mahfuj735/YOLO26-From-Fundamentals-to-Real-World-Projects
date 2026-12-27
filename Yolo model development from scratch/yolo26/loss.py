"""YOLO26 Loss Function: DFL-Free CIoU + BCE + Progressive Loss (ProgLoss).

Computes losses for both One-to-Many (dense auxiliary head) and One-to-One
(NMS-free main head) branches and progressively shifts supervision weight
from One-to-Many toward One-to-One over the course of training.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .assigner import STALAssigner, bbox_ciou


def xywh_norm_to_xyxy_px(boxes_xywh: torch.Tensor, img_size: int | Tuple[int, int]) -> torch.Tensor:
    """Convert normalized [xc, yc, w, h] boxes to pixel [x1, y1, x2, y2]."""
    if isinstance(img_size, int):
        w_img = h_img = float(img_size)
    else:
        h_img, w_img = float(img_size[0]), float(img_size[1])

    xc, yc, w, h = boxes_xywh.unbind(-1)
    x1 = (xc - 0.5 * w) * w_img
    y1 = (yc - 0.5 * h) * h_img
    x2 = (xc + 0.5 * w) * w_img
    y2 = (yc + 0.5 * h) * h_img
    return torch.stack((x1, y1, x2, y2), dim=-1)


class YOLO26Loss(nn.Module):
    """End-to-end YOLO26 Loss with STAL assignment and ProgLoss scheduling."""

    def __init__(
        self,
        num_classes: int = 80,
        box_gain: float = 7.5,
        cls_gain: float = 0.5,
        topk_o2m: int = 10,
        topk_o2o: int = 1,
        progloss_start_o2o: float = 0.25,
        progloss_end_o2o: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.box_gain = box_gain
        self.cls_gain = cls_gain
        self.progloss_start_o2o = progloss_start_o2o
        self.progloss_end_o2o = progloss_end_o2o

        self.o2m_assigner = STALAssigner(topk=topk_o2m, num_classes=num_classes)
        self.o2o_assigner = STALAssigner(topk=topk_o2o, num_classes=num_classes)

    @staticmethod
    def _prepare_targets(
        targets: torch.Tensor,
        batch_size: int,
        img_size: int | Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert collated [K, 6] targets -> padded (gt_labels, gt_bboxes_xyxy, mask_gt)."""
        if targets.numel() == 0:
            return (
                torch.zeros((batch_size, 0, 1), device=device, dtype=torch.long),
                torch.zeros((batch_size, 0, 4), device=device, dtype=dtype),
                torch.zeros((batch_size, 0, 1), device=device, dtype=dtype),
            )

        batch_ids = targets[:, 0].long()
        counts = torch.bincount(batch_ids, minlength=batch_size)
        max_gt = int(counts.max().item())

        gt_labels = torch.zeros((batch_size, max_gt, 1), device=device, dtype=torch.long)
        gt_bboxes = torch.zeros((batch_size, max_gt, 4), device=device, dtype=dtype)
        mask_gt = torch.zeros((batch_size, max_gt, 1), device=device, dtype=dtype)

        for b in range(batch_size):
            matched = targets[batch_ids == b]
            n = matched.shape[0]
            if n > 0:
                gt_labels[b, :n, 0] = matched[:, 1].long()
                gt_bboxes[b, :n] = xywh_norm_to_xyxy_px(matched[:, 2:6].to(device=device, dtype=dtype), img_size)
                mask_gt[b, :n, 0] = 1.0

        return gt_labels, gt_bboxes, mask_gt

    def _compute_branch_loss(
        self,
        pred_boxes: torch.Tensor,
        pred_logits: torch.Tensor,
        anchor_px: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
        assigner: STALAssigner,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (total_branch_loss, box_loss, cls_loss) for one head."""
        target_bboxes, target_scores, fg_mask = assigner(
            pred_scores=pred_logits.detach().sigmoid(),
            pred_bboxes=pred_boxes.detach(),
            anchor_points_px=anchor_px,
            gt_labels=gt_labels,
            gt_bboxes=gt_bboxes,
            mask_gt=mask_gt,
        )

        target_scores_sum = target_scores.sum().clamp(min=1.0)

        # Classification loss (BCE over all anchors with IoU-calibrated targets)
        cls_loss = (
            F.binary_cross_entropy_with_logits(pred_logits, target_scores, reduction="sum")
            / target_scores_sum
        )

        # DFL-Free direct CIoU box regression loss on foreground anchors
        if fg_mask.any():
            weight = target_scores.sum(dim=-1)[fg_mask].clamp(min=1e-4)
            ciou = bbox_ciou(pred_boxes[fg_mask], target_bboxes[fg_mask])
            box_loss = ((1.0 - ciou) * weight).sum() / target_scores_sum
        else:
            box_loss = pred_boxes.sum() * 0.0

        total = self.box_gain * box_loss + self.cls_gain * cls_loss
        return total, box_loss.detach(), cls_loss.detach()

    def get_progloss_weights(self, epoch: int, total_epochs: int) -> Tuple[float, float]:
        """Progressive Loss (ProgLoss) schedule shifting weight from O2M to O2O.

        Maintains a constant total weight sum across epochs so the loss scale stays
        smooth and comparable as supervision shifts from One-to-Many (dense) to
        One-to-One (NMS-free).
        """
        progress = min(max(epoch / max(total_epochs - 1, 1), 0.0), 1.0)
        delta = self.progloss_end_o2o - self.progloss_start_o2o
        w_o2o = self.progloss_start_o2o + progress * delta
        w_o2m = 1.0 - progress * delta
        return w_o2m, w_o2o

    def forward(
        self,
        preds: Dict[str, object],
        targets: torch.Tensor,
        img_size: int | Tuple[int, int] = 640,
        epoch: int = 0,
        total_epochs: int = 100,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total YOLO26 loss and breakdown metrics."""
        o2m_boxes, o2m_logits = preds["one2many"]  # type: ignore[misc]
        anchors = preds["anchors"]                 # type: ignore[assignment]
        strides = preds["strides"]                 # type: ignore[assignment]

        bs = o2m_boxes.shape[0]
        device = o2m_boxes.device
        dtype = o2m_boxes.dtype
        anchor_px = anchors * strides

        gt_labels, gt_bboxes, mask_gt = self._prepare_targets(
            targets.to(device), bs, img_size, device, dtype
        )

        loss_o2m, o2m_box, o2m_cls = self._compute_branch_loss(
            o2m_boxes, o2m_logits, anchor_px, gt_labels, gt_bboxes, mask_gt, self.o2m_assigner
        )

        if "one2one" in preds:
            o2o_boxes, o2o_logits = preds["one2one"]  # type: ignore[misc]
            loss_o2o, o2o_box, o2o_cls = self._compute_branch_loss(
                o2o_boxes, o2o_logits, anchor_px, gt_labels, gt_bboxes, mask_gt, self.o2o_assigner
            )
            w_o2m, w_o2o = self.get_progloss_weights(epoch, total_epochs)
            total_loss = w_o2m * loss_o2m + w_o2o * loss_o2o
        else:
            w_o2m, w_o2o = 1.0, 0.0
            o2o_box = torch.tensor(0.0, device=device)
            o2o_cls = torch.tensor(0.0, device=device)
            total_loss = loss_o2m

        items = {
            "total": float(total_loss.detach().item()),
            "o2m_box": float(o2m_box.item()),
            "o2m_cls": float(o2m_cls.item()),
            "o2o_box": float(o2o_box.item()),
            "o2o_cls": float(o2o_cls.item()),
            "w_o2m": round(w_o2m, 3),
            "w_o2o": round(w_o2o, 3),
        }
        return total_loss, items
