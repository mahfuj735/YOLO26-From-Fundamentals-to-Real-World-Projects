"""Small-Target-Aware Task-Aligned Label Assignment (STAL) & Box IoU Utilities.

Provides:
- box_iou_xyxy: pairwise IoU matrix between xyxy box sets
- bbox_ciou: Complete IoU (CIoU) for matched predicted/target xyxy boxes
- STALAssigner: Task-Aligned Assigner enhanced with small-target coverage
  so tiny objects always receive positive anchor points for both One-to-Many
  (top-k) and One-to-One (top-1) YOLO26 heads.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


def box_iou_xyxy(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute pairwise IoU between box1 (..., N, 4) and box2 (..., M, 4) in xyxy format."""
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.unsqueeze(-2).unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.unsqueeze(-3).unbind(-1)

    inter_w = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp(min=0.0)
    inter_h = (torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)).clamp(min=0.0)
    inter = inter_w * inter_h

    area1 = (b1_x2 - b1_x1).clamp(min=0.0) * (b1_y2 - b1_y1).clamp(min=0.0)
    area2 = (b2_x2 - b2_x1).clamp(min=0.0) * (b2_y2 - b2_y1).clamp(min=0.0)
    union = area1 + area2 - inter + eps
    return inter / union


def bbox_ciou(
    pred_boxes: torch.Tensor, target_boxes: torch.Tensor, eps: float = 1e-7
) -> torch.Tensor:
    """Compute elementwise Complete IoU (CIoU) between matched xyxy box tensors."""
    px1, py1, px2, py2 = pred_boxes.unbind(-1)
    tx1, ty1, tx2, ty2 = target_boxes.unbind(-1)

    inter_w = (torch.minimum(px2, tx2) - torch.maximum(px1, tx1)).clamp(min=0.0)
    inter_h = (torch.minimum(py2, ty2) - torch.maximum(py1, ty1)).clamp(min=0.0)
    inter = inter_w * inter_h

    pw = (px2 - px1).clamp(min=eps)
    ph = (py2 - py1).clamp(min=eps)
    tw = (tx2 - tx1).clamp(min=eps)
    th = (ty2 - ty1).clamp(min=eps)

    union = pw * ph + tw * th - inter + eps
    iou = inter / union

    # Enclosing box diagonal squared
    cw = torch.maximum(px2, tx2) - torch.minimum(px1, tx1)
    ch = torch.maximum(py2, ty2) - torch.minimum(py1, ty1)
    c2 = cw.pow(2) + ch.pow(2) + eps

    # Center distance squared
    rho2 = (
        ((tx1 + tx2) - (px1 + px2)).pow(2) + ((ty1 + ty2) - (py1 + py2)).pow(2)
    ) * 0.25

    # Aspect ratio consistency term
    v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + 1.0 + eps)

    return (iou - (rho2 / c2 + v * alpha)).clamp(min=-1.0, max=1.0)


class STALAssigner(nn.Module):
    """Small-Target-Aware Task-Aligned Label Assigner (STAL).

    Combines Task-Aligned Learning (TAL) with small-object anchor recovery:
    whenever a ground-truth object is smaller than `small_obj_area` or falls
    between coarse anchor centers, nearest grid centers are included as valid
    candidates so small targets never lose positive supervision.
    """

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 80,
        alpha: float = 0.5,
        beta: float = 6.0,
        small_obj_area: float = 32.0 * 32.0,
        small_obj_min_anchors: int = 4,
        eps: float = 1e-9,
    ) -> None:
        super().__init__()
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.small_obj_area = small_obj_area
        self.small_obj_min_anchors = small_obj_min_anchors
        self.eps = eps

    @torch.no_grad()
    def forward(
        self,
        pred_scores: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points_px: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assign ground-truth targets to anchor points.

        Args:
            pred_scores: (B, N, nc) sigmoid class probabilities.
            pred_bboxes: (B, N, 4) decoded pixel xyxy boxes.
            anchor_points_px: (N, 2) anchor center coordinates in pixels.
            gt_labels: (B, M, 1) integer class labels.
            gt_bboxes: (B, M, 4) pixel xyxy ground-truth boxes.
            mask_gt: (B, M, 1) boolean/float mask for valid ground truths.

        Returns:
            target_bboxes: (B, N, 4) assigned xyxy ground-truth boxes.
            target_scores: (B, N, nc) soft IoU-calibrated classification targets.
            fg_mask: (B, N) boolean foreground mask.
        """
        bs, num_anchors, _ = pred_scores.shape
        device = pred_scores.device
        dtype = pred_scores.dtype
        num_max_boxes = gt_bboxes.shape[1]

        if num_max_boxes == 0:
            return (
                torch.zeros((bs, num_anchors, 4), device=device, dtype=dtype),
                torch.zeros((bs, num_anchors, self.num_classes), device=device, dtype=dtype),
                torch.zeros((bs, num_anchors), device=device, dtype=torch.bool),
            )

        mask_gt_bool = mask_gt.squeeze(-1).bool()  # (B, M)

        # 1. Anchors strictly inside GT boxes: (B, M, N)
        lt = anchor_points_px.view(1, 1, num_anchors, 2) - gt_bboxes[:, :, None, :2]
        rb = gt_bboxes[:, :, None, 2:] - anchor_points_px.view(1, 1, num_anchors, 2)
        in_gts = torch.cat((lt, rb), dim=-1).amin(dim=-1) > self.eps  # (B, M, N)

        # 2. STAL small-object recovery: guarantee nearest anchors for tiny GTs
        gt_wh = (gt_bboxes[..., 2:] - gt_bboxes[..., :2]).clamp(min=0.0)
        gt_area = gt_wh[..., 0] * gt_wh[..., 1]  # (B, M)
        needs_stal = ((gt_area < self.small_obj_area) | (in_gts.sum(dim=-1) < self.small_obj_min_anchors)) & mask_gt_bool

        if needs_stal.any():
            gt_centers = (gt_bboxes[..., :2] + gt_bboxes[..., 2:]) * 0.5  # (B, M, 2)
            dists = torch.cdist(gt_centers, anchor_points_px.unsqueeze(0).expand(bs, -1, -1))  # (B, M, N)
            stal_k = min(max(self.small_obj_min_anchors, self.topk), num_anchors)
            _, nearest_idx = torch.topk(dists, k=stal_k, dim=-1, largest=False)
            stal_mask = torch.zeros_like(in_gts)
            stal_mask.scatter_(-1, nearest_idx, True)
            candidate_mask = (in_gts | (stal_mask & needs_stal.unsqueeze(-1))) & mask_gt_bool.unsqueeze(-1)
        else:
            candidate_mask = in_gts & mask_gt_bool.unsqueeze(-1)

        # 3. Pairwise IoU & class scores for each GT
        overlaps = box_iou_xyxy(gt_bboxes, pred_bboxes).clamp(min=0.0)  # (B, M, N)
        gt_cls_idx = gt_labels.squeeze(-1).long().clamp(0, self.num_classes - 1)  # (B, M)
        batch_idx = torch.arange(bs, device=device).view(bs, 1)
        bbox_scores = pred_scores[batch_idx, :, gt_cls_idx]  # (B, M, N)

        # 4. Task-Alignment metric
        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
        align_metric = torch.where(candidate_mask, align_metric, torch.full_like(align_metric, -1.0))

        # 5. Select top-k anchors per GT
        k = min(self.topk, num_anchors)
        topk_metrics, topk_idxs = torch.topk(align_metric, k=k, dim=-1, largest=True)
        topk_valid = (topk_metrics >= 0.0) & mask_gt_bool.unsqueeze(-1)

        mask_pos = torch.zeros((bs, num_max_boxes, num_anchors), device=device, dtype=torch.bool)
        mask_pos.scatter_(-1, topk_idxs, topk_valid)
        mask_pos = mask_pos & candidate_mask

        # 6. Resolve conflicts when an anchor is claimed by >1 GT (keep highest IoU)
        fg_count = mask_pos.sum(dim=1)  # (B, N)
        if (fg_count > 1).any():
            max_iou_gt = (overlaps * mask_pos.to(dtype)).argmax(dim=1)  # (B, N)
            one_hot_gt = torch.zeros_like(mask_pos)
            one_hot_gt.scatter_(1, max_iou_gt.unsqueeze(1), True)
            mask_pos = torch.where((fg_count > 1).unsqueeze(1), one_hot_gt, mask_pos)

        fg_mask = mask_pos.any(dim=1)  # (B, N)
        target_gt_idx = mask_pos.to(dtype).argmax(dim=1)  # (B, N)

        # 7. Gather assigned boxes and normalized soft quality targets
        batch_offsets = (torch.arange(bs, device=device) * num_max_boxes).view(bs, 1)
        flat_idx = (target_gt_idx + batch_offsets).view(-1)
        target_bboxes = gt_bboxes.reshape(-1, 4)[flat_idx].view(bs, num_anchors, 4)
        target_labels = gt_cls_idx.reshape(-1)[flat_idx].view(bs, num_anchors)

        # Normalize alignment score per GT so peak positive equals max IoU
        pos_align = align_metric.clamp(min=0.0) * mask_pos.to(dtype)
        max_align = pos_align.amax(dim=-1, keepdim=True)
        max_iou = (overlaps * mask_pos.to(dtype)).amax(dim=-1, keepdim=True)
        norm_align = (pos_align * max_iou / (max_align + self.eps)).amax(dim=1)  # (B, N)
        norm_align = norm_align.clamp(0.0, 1.0) * fg_mask.to(dtype)

        target_scores = torch.zeros((bs, num_anchors, self.num_classes), device=device, dtype=dtype)
        target_scores.scatter_(-1, target_labels.unsqueeze(-1), norm_align.unsqueeze(-1))

        return target_bboxes, target_scores, fg_mask
