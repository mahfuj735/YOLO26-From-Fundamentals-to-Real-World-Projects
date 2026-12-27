"""YOLO26 Backbone (Layers 0 to 10): Multi-scale Feature Extractor.

Extracts hierarchical spatial features P1/2 through P5/32 and returns
the multi-scale triplet (P3, P4, P5) for Neck feature fusion.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from .blocks import C2PSA, C3k2, Conv, SPPF, make_divisible


class YOLO26Backbone(nn.Module):
    """Official 11-layer YOLO26 Backbone (Layers 0-10)."""

    def __init__(
        self,
        width_mult: float = 0.25,
        depth_mult: float = 0.50,
        max_channels: int = 1024,
        in_channels: int = 3,
    ) -> None:
        super().__init__()

        def c(ch: int) -> int:
            return make_divisible(min(ch, max_channels) * width_mult, 8)

        def d(n: int) -> int:
            return max(round(n * depth_mult), 1) if n > 1 else n

        self.ch_p1 = c(64)
        self.ch_p2 = c(128)
        self.ch_c2 = c(256)
        self.ch_p3_conv = c(256)
        self.ch_p3 = c(512)
        self.ch_p4 = c(512)
        self.ch_p5 = c(1024)

        # Layer 0: P1/2 Stem
        self.layer0_conv = Conv(in_channels, self.ch_p1, k=3, s=2)
        # Layer 1-2: P2/4
        self.layer1_conv = Conv(self.ch_p1, self.ch_p2, k=3, s=2)
        self.layer2_c3k2 = C3k2(self.ch_p2, self.ch_c2, n=d(2), c3k=False, e=0.25)
        # Layer 3-4: P3/8 (enters Neck)
        self.layer3_conv = Conv(self.ch_c2, self.ch_p3_conv, k=3, s=2)
        self.layer4_c3k2 = C3k2(self.ch_p3_conv, self.ch_p3, n=d(2), c3k=False, e=0.25)
        # Layer 5-6: P4/16 (enters Neck)
        self.layer5_conv = Conv(self.ch_p3, self.ch_p4, k=3, s=2)
        self.layer6_c3k2 = C3k2(self.ch_p4, self.ch_p4, n=d(2), c3k=True)
        # Layer 7-10: P5/32 + SPPF + C2PSA (enters Neck)
        self.layer7_conv = Conv(self.ch_p4, self.ch_p5, k=3, s=2)
        self.layer8_c3k2 = C3k2(self.ch_p5, self.ch_p5, n=d(2), c3k=True)
        self.layer9_sppf = SPPF(self.ch_p5, self.ch_p5, k=5, n=3, add_shortcut=True)
        self.layer10_c2psa = C2PSA(self.ch_p5, self.ch_p5, n=d(2))

        self.out_channels = (self.ch_p3, self.ch_p4, self.ch_p5)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.layer0_conv(x)                     # L0:  P1/2  (320x320)
        x = self.layer2_c3k2(self.layer1_conv(x))   # L1-2: P2/4 (160x160)
        p3 = self.layer4_c3k2(self.layer3_conv(x))  # L3-4: P3/8 (80x80)
        p4 = self.layer6_c3k2(self.layer5_conv(p3)) # L5-6: P4/16 (40x40)
        p5 = self.layer8_c3k2(self.layer7_conv(p4)) # L7-8: P5/32 (20x20)
        p5 = self.layer9_sppf(p5)                   # L9:  SPPF
        p5 = self.layer10_c2psa(p5)                 # L10: C2PSA Attention
        return p3, p4, p5
