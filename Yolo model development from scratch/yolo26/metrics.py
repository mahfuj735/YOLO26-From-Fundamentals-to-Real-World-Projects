"""Object Detection Evaluation Metrics: Precision, Recall, mAP@50 & mAP@50:95.

Implements COCO-style 101-point interpolated Average Precision across
IoU thresholds [0.50, 0.55, ..., 0.95] for native NMS-Free YOLO26 outputs.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from .assigner import box_iou_xyxy


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Compute exact Average Precision under the monotonic precision-recall envelope."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


class DetectionMetrics:
    """Accumulates batch predictions and ground truths to compute mAP metrics."""

    def __init__(self, num_classes: int, conf_thresh: float = 0.001) -> None:
        self.num_classes = num_classes
        self.conf_thresh = conf_thresh
        self.iou_thresholds = torch.linspace(0.50, 0.95, 10)
        self.reset()

    def reset(self) -> None:
        self.stats: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    @torch.no_grad()
    def update(
        self,
        detections: torch.Tensor,
        gt_boxes_list: List[torch.Tensor],
        gt_classes_list: List[torch.Tensor],
    ) -> None:
        """Add one batch of NMS-Free detections (B, K, 6) and ground truths.

        Args:
            detections: (B, K, 6) tensor of [x1, y1, x2, y2, score, class_id].
            gt_boxes_list: list of length B with (Mi, 4) pixel xyxy ground truths.
            gt_classes_list: list of length B with (Mi,) integer class IDs.
        """
        iouv = self.iou_thresholds.to(detections.device)
        niou = iouv.numel()

        for b in range(detections.shape[0]):
            preds = detections[b]
            preds = preds[preds[:, 4] >= self.conf_thresh]
            gt_boxes = gt_boxes_list[b].to(detections.device)
            gt_cls = gt_classes_list[b].to(detections.device).long()

            if preds.shape[0] == 0:
                if gt_cls.shape[0] > 0:
                    self.stats.append(
                        (
                            np.zeros((0, niou), dtype=bool),
                            np.zeros((0,), dtype=np.float32),
                            np.zeros((0,), dtype=np.int64),
                            gt_cls.cpu().numpy(),
                        )
                    )
                continue

            # Sort detections by descending confidence
            order = preds[:, 4].argsort(descending=True)
            preds = preds[order]
            correct = torch.zeros((preds.shape[0], niou), dtype=torch.bool, device=detections.device)

            if gt_boxes.shape[0] > 0:
                iou = box_iou_xyxy(gt_boxes, preds[:, :4])  # (M, P)
                correct_cls = gt_cls[:, None] == preds[:, 5].long()[None, :]

                for ti, thresh in enumerate(iouv):
                    matches = torch.nonzero((iou >= thresh) & correct_cls, as_tuple=False)
                    if matches.shape[0] > 0:
                        match_ious = iou[matches[:, 0], matches[:, 1]]
                        order_m = match_ious.argsort(descending=True)
                        matches = matches[order_m]
                        used_gt = set()
                        used_pred = set()
                        for g_idx, p_idx in matches.tolist():
                            if g_idx not in used_gt and p_idx not in used_pred:
                                used_gt.add(g_idx)
                                used_pred.add(p_idx)
                                correct[p_idx, ti] = True

            self.stats.append(
                (
                    correct.cpu().numpy(),
                    preds[:, 4].cpu().numpy(),
                    preds[:, 5].long().cpu().numpy(),
                    gt_cls.cpu().numpy(),
                )
            )

    def compute(self) -> Dict[str, float]:
        """Compute Precision, Recall, mAP@50, and mAP@50:95 across all classes."""
        if not self.stats:
            return {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0}

        tp = np.concatenate([s[0] for s in self.stats], axis=0)
        conf = np.concatenate([s[1] for s in self.stats], axis=0)
        pred_cls = np.concatenate([s[2] for s in self.stats], axis=0)
        target_cls = np.concatenate([s[3] for s in self.stats], axis=0)

        if target_cls.size == 0:
            return {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0}

        order = np.argsort(-conf)
        tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]

        unique_classes = np.unique(target_cls)
        ap_matrix = np.zeros((unique_classes.size, tp.shape[1]), dtype=np.float64)
        precisions: List[float] = []
        recalls: List[float] = []

        for ci, cls_id in enumerate(unique_classes):
            n_gt = int((target_cls == cls_id).sum())
            mask = pred_cls == cls_id
            n_pred = int(mask.sum())
            if n_pred == 0 or n_gt == 0:
                continue

            tpc = tp[mask].cumsum(axis=0)
            fpc = (1 - tp[mask]).cumsum(axis=0)

            recall_curve = tpc / (n_gt + 1e-16)
            precision_curve = tpc / (tpc + fpc + 1e-16)

            for ti in range(tp.shape[1]):
                ap_matrix[ci, ti] = compute_ap(recall_curve[:, ti], precision_curve[:, ti])

            # Best F1 operating point at IoU=0.50
            p50 = precision_curve[:, 0]
            r50 = recall_curve[:, 0]
            f1 = 2 * p50 * r50 / (p50 + r50 + 1e-16)
            best_i = int(np.argmax(f1))
            precisions.append(float(p50[best_i]))
            recalls.append(float(r50[best_i]))

        return {
            "precision": float(np.mean(precisions)) if precisions else 0.0,
            "recall": float(np.mean(recalls)) if recalls else 0.0,
            "mAP50": float(ap_matrix[:, 0].mean()),
            "mAP50_95": float(ap_matrix.mean()),
        }
