"""YOLO26 Dual Detection Head (Layer 23): Anchor-Free, DFL-Free & NMS-Free.

Key architectural characteristics:
1. DFL-Free (reg_max = 1): Directly regresses continuous (l, t, r, b) distances
   from each anchor grid center via smooth Softplus activation.
2. End-to-End Dual Head:
   - One-to-Many Head (training only): receives dense top-k supervision so the
     backbone and neck learn rich visual representations quickly.
   - One-to-One Head (training & inference): learns to emit exactly one clean
     bounding box per object, eliminating NMS post-processing at inference.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Conv, DWConv


def make_anchors(
    feats: Sequence[torch.Tensor],
    strides: Sequence[int] | torch.Tensor,
    grid_cell_offset: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate anchor point centers (cx, cy) and stride tensors across feature scales."""
    anchor_points: List[torch.Tensor] = []
    stride_tensors: List[torch.Tensor] = []
    dtype, device = feats[0].dtype, feats[0].device

    for feat, stride in zip(feats, strides):
        _, _, h, w = feat.shape
        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), dim=-1).view(-1, 2))
        stride_tensors.append(torch.full((h * w, 1), float(stride), dtype=dtype, device=device))

    return torch.cat(anchor_points, dim=0), torch.cat(stride_tensors, dim=0)


def dist2bbox(
    distance: torch.Tensor,
    anchor_points: torch.Tensor,
    xywh: bool = False,
    dim: int = -1,
) -> torch.Tensor:
    """Convert positive (l, t, r, b) distances from anchor points into boxes."""
    lt, rb = distance.chunk(2, dim=dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim=dim)
    return torch.cat((x1y1, x2y2), dim=dim)


class YOLO26DetectHead(nn.Module):
    """Official YOLO26 Anchor-Free, DFL-Free (reg_max=1), NMS-Free Dual Detect Head."""

    def __init__(
        self,
        nc: int = 80,
        ch: Tuple[int, int, int] = (64, 128, 256),
        strides: Tuple[int, int, int] = (8, 16, 32),
        end2end: bool = True,
        max_det: int = 300,
    ) -> None:
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 1  # DFL-free continuous regression
        self.end2end = end2end
        self.max_det = max_det
        self.export_mode = False
        self.register_buffer("strides", torch.tensor(strides, dtype=torch.float32))

        c2 = max(16, ch[0] // 4, 4 * self.reg_max)
        c3 = max(ch[0], min(self.nc, 100))

        # --- One-to-Many Branches (dense training supervision) ---
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c2, 3),
                Conv(c2, c2, 3),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            )
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )

        # --- One-to-One Branches (NMS-Free inference head) ---
        if self.end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

        self.bias_init()

    def bias_init(self) -> None:
        """Initialize box and classification biases for stable early convergence."""
        for b_head, c_head, s in zip(self.cv2, self.cv3, self.strides.tolist()):
            b_head[-1].bias.data[:] = 1.0
            c_head[-1].bias.data[: self.nc] = math.log(5.0 / self.nc / (640.0 / s) ** 2)

        if self.end2end:
            for b_head, c_head, s in zip(self.one2one_cv2, self.one2one_cv3, self.strides.tolist()):
                b_head[-1].bias.data[:] = 1.0
                c_head[-1].bias.data[: self.nc] = math.log(5.0 / self.nc / (640.0 / s) ** 2)

    def _run_branch(
        self,
        feats: Sequence[torch.Tensor],
        box_heads: nn.ModuleList,
        cls_heads: nn.ModuleList,
        anchor_points: torch.Tensor,
        stride_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one head branch across (P3, P4, P5) and decode pixel xyxy boxes."""
        batch_size = feats[0].shape[0]
        box_preds: List[torch.Tensor] = []
        cls_logits: List[torch.Tensor] = []

        for i in range(self.nl):
            box_raw = box_heads[i](feats[i])  # (B, 4, H, W)
            cls_raw = cls_heads[i](feats[i])  # (B, nc, H, W)
            box_preds.append(box_raw.flatten(2).transpose(1, 2))  # (B, H*W, 4)
            cls_logits.append(cls_raw.flatten(2).transpose(1, 2))  # (B, H*W, nc)

        raw_ltrb = torch.cat(box_preds, dim=1)       # (B, N, 4)
        scores_logits = torch.cat(cls_logits, dim=1) # (B, N, nc)

        # Smooth positive (l, t, r, b) distances in grid units -> pixel xyxy boxes
        ltrb = F.softplus(raw_ltrb)
        boxes_xyxy = dist2bbox(ltrb, anchor_points.unsqueeze(0), xywh=False, dim=-1) * stride_tensor.unsqueeze(0)
        return boxes_xyxy, scores_logits

    def postprocess_nms_free(
        self,
        boxes_xyxy: torch.Tensor,
        cls_probs: torch.Tensor,
        max_det: int | None = None,
    ) -> torch.Tensor:
        """Native NMS-Free Top-K decoding from the One-to-One head.

        Args:
            boxes_xyxy: (B, N, 4) pixel-space xyxy boxes.
            cls_probs: (B, N, nc) sigmoid class probabilities.
            max_det: maximum detections kept per image.

        Returns:
            Tensor of shape (B, K, 6) formatted as [x1, y1, x2, y2, score, class_id].
        """
        b, n, nc = cls_probs.shape
        k = min(max_det or self.max_det, n)

        # Pick top-K anchor points by highest class confidence
        max_scores, _ = cls_probs.max(dim=-1)  # (B, N)
        _, top_anchor_idx = torch.topk(max_scores, k, dim=-1)  # (B, K)

        top_boxes = boxes_xyxy.gather(1, top_anchor_idx.unsqueeze(-1).expand(-1, -1, 4))
        top_probs = cls_probs.gather(1, top_anchor_idx.unsqueeze(-1).expand(-1, -1, nc))

        # Flatten (K * nc) to pick top-K (box, class) detections without NMS
        flat_scores = top_probs.reshape(b, -1)
        final_scores, flat_idx = torch.topk(flat_scores, k, dim=-1)
        box_idx = flat_idx // nc
        class_ids = (flat_idx % nc).to(boxes_xyxy.dtype)

        final_boxes = top_boxes.gather(1, box_idx.unsqueeze(-1).expand(-1, -1, 4))
        return torch.cat((final_boxes, final_scores.unsqueeze(-1), class_ids.unsqueeze(-1)), dim=-1)

    def forward(
        self, feats: Sequence[torch.Tensor]
    ) -> Dict[str, object] | torch.Tensor:
        anchor_points, stride_tensor = make_anchors(feats, self.strides)

        if self.training:
            o2m_boxes, o2m_logits = self._run_branch(
                feats, self.cv2, self.cv3, anchor_points, stride_tensor
            )
            out: Dict[str, object] = {
                "one2many": (o2m_boxes, o2m_logits),
                "anchors": anchor_points,
                "strides": stride_tensor,
            }
            if self.end2end:
                o2o_boxes, o2o_logits = self._run_branch(
                    feats, self.one2one_cv2, self.one2one_cv3, anchor_points, stride_tensor
                )
                out["one2one"] = (o2o_boxes, o2o_logits)
            return out

        # Inference uses ONLY the One-to-One head (NMS-Free!)
        box_heads = self.one2one_cv2 if self.end2end else self.cv2
        cls_heads = self.one2one_cv3 if self.end2end else self.cv3
        boxes_xyxy, logits = self._run_branch(
            feats, box_heads, cls_heads, anchor_points, stride_tensor
        )
        probs = logits.sigmoid()

        if self.export_mode:
            # Clean static ONNX output: (B, K, 6) -> [x1, y1, x2, y2, score, class_id]
            return self.postprocess_nms_free(boxes_xyxy, probs)

        return {
            "detections": self.postprocess_nms_free(boxes_xyxy, probs),
            "boxes": boxes_xyxy,
            "scores": probs,
            "logits": logits,
        }
