"""YOLO26 Neck (Layers 11 to 22): FPN Top-Down + PAN Bottom-Up Feature Fusion.

Fuses Backbone (P3, P4, P5) tensors so every detection scale carries both
high-level semantic context and crisp spatial localization.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from .blocks import C3k2, Conv, make_divisible


class YOLO26Neck(nn.Module):
    """Official 12-layer YOLO26 FPN + PAN Neck (Layers 11-22)."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        width_mult: float = 0.25,
        depth_mult: float = 0.50,
        max_channels: int = 1024,
    ) -> None:
        super().__init__()
        c_p3_in, c_p4_in, c_p5_in = in_channels

        def c(ch: int) -> int:
            return make_divisible(min(ch, max_channels) * width_mult, 8)

        def d(n: int) -> int:
            return max(round(n * depth_mult), 1) if n > 1 else n

        c_n4 = c(512)
        c_p3_out = c(256)
        c_p4_out = c(512)
        c_p5_out = c(1024)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # --- FPN (Top-Down) ---
        # L11: Upsample P5 -> L12: Concat(P5_up, P4) -> L13: C3k2
        self.layer13_c3k2 = C3k2(c_p5_in + c_p4_in, c_n4, n=d(2), c3k=True)
        # L14: Upsample N4 -> L15: Concat(N4_up, P3) -> L16: C3k2 (P3/8 output)
        self.layer16_c3k2 = C3k2(c_n4 + c_p3_in, c_p3_out, n=d(2), c3k=True)

        # --- PAN (Bottom-Up) ---
        # L17: Downsample P3_out -> L18: Concat(down, L13) -> L19: C3k2 (P4/16 output)
        self.layer17_conv = Conv(c_p3_out, c_p3_out, k=3, s=2)
        self.layer19_c3k2 = C3k2(c_p3_out + c_n4, c_p4_out, n=d(2), c3k=True)
        # L20: Downsample P4_out -> L21: Concat(down, P5) -> L22: C3k2+Attn (P5/32 output)
        self.layer20_conv = Conv(c_p4_out, c_p4_out, k=3, s=2)
        self.layer22_c3k2 = C3k2(
            c_p4_out + c_p5_in, c_p5_out, n=1, c3k=True, e=0.5, attn=True
        )

        self.out_channels = (c_p3_out, c_p4_out, c_p5_out)

    def forward(
        self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Top-Down FPN
        n4 = self.layer13_c3k2(torch.cat((self.upsample(p5), p4), dim=1))   # L11-13
        p3_out = self.layer16_c3k2(torch.cat((self.upsample(n4), p3), dim=1))  # L14-16

        # Bottom-Up PAN
        p4_out = self.layer19_c3k2(torch.cat((self.layer17_conv(p3_out), n4), dim=1))  # L17-19
        p5_out = self.layer22_c3k2(torch.cat((self.layer20_conv(p4_out), p5), dim=1))  # L20-22

        return p3_out, p4_out, p5_out
