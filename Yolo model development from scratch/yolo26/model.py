"""Assembled YOLO26 End-to-End Object Detection Model (Layers 0 to 23).

Supports all five official model scales:
- n (Nano):   depth=0.50, width=0.25, max_channels=1024
- s (Small):  depth=0.50, width=0.50, max_channels=1024
- m (Medium): depth=0.50, width=1.00, max_channels=512
- l (Large):  depth=1.00, width=1.00, max_channels=512
- x (XLarge): depth=1.00, width=1.50, max_channels=512
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import yaml

from .backbone import YOLO26Backbone
from .head import YOLO26DetectHead
from .neck import YOLO26Neck


YOLO26_SCALES: Dict[str, Tuple[float, float, int]] = {
    "n": (0.50, 0.25, 1024),
    "s": (0.50, 0.50, 1024),
    "m": (0.50, 1.00, 512),
    "l": (1.00, 1.00, 512),
    "x": (1.00, 1.50, 512),
}


class YOLO26(nn.Module):
    """Complete 24-layer YOLO26 model (Backbone + FPN/PAN Neck + Dual Detect Head)."""

    def __init__(
        self,
        nc: int = 80,
        scale: str = "n",
        end2end: bool = True,
        max_det: int = 300,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if scale not in YOLO26_SCALES:
            raise ValueError(f"Unknown YOLO26 scale '{scale}'. Choose from {list(YOLO26_SCALES)}.")

        self.nc = nc
        self.scale = scale
        self.end2end = end2end
        depth_mult, width_mult, max_channels = YOLO26_SCALES[scale]

        self.backbone = YOLO26Backbone(
            width_mult=width_mult,
            depth_mult=depth_mult,
            max_channels=max_channels,
            in_channels=in_channels,
        )
        self.neck = YOLO26Neck(
            in_channels=self.backbone.out_channels,
            width_mult=width_mult,
            depth_mult=depth_mult,
            max_channels=max_channels,
        )
        self.head = YOLO26DetectHead(
            nc=nc,
            ch=self.neck.out_channels,
            strides=(8, 16, 32),
            end2end=end2end,
            max_det=max_det,
        )

    def forward(self, x: torch.Tensor):
        p3, p4, p5 = self.backbone(x)
        f3, f4, f5 = self.neck(p3, p4, p5)
        return self.head((f3, f4, f5))

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Return total parameter count (or trainable-only count)."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def summary(self) -> Dict[str, object]:
        """Return compact architecture metadata dictionary."""
        return {
            "model": f"YOLO26{self.scale}",
            "nc": self.nc,
            "end2end_nms_free": self.end2end,
            "reg_max": self.head.reg_max,
            "backbone_out_ch": self.backbone.out_channels,
            "neck_out_ch": self.neck.out_channels,
            "total_params": self.count_parameters(),
            "params_millions": round(self.count_parameters() / 1e6, 2),
        }


def build_yolo26(
    config_path: str | Path | None = None,
    scale: str = "n",
    nc: int | None = None,
    end2end: bool | None = None,
    max_det: int = 300,
) -> YOLO26:
    """Build a YOLO26 model from a YAML blueprint or defaults."""
    cfg = {}
    if config_path is not None and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    resolved_nc = nc if nc is not None else int(cfg.get("nc", 80))
    resolved_e2e = end2end if end2end is not None else bool(cfg.get("end2end", True))
    return YOLO26(nc=resolved_nc, scale=scale, end2end=resolved_e2e, max_det=max_det)
