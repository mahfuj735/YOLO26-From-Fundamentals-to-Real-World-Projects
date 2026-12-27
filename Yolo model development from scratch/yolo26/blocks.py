"""Core building blocks for the YOLO26 architecture.

Implements every foundational module from scratch in PyTorch:
- Conv & DWConv (Conv2d + BatchNorm2d + SiLU)
- Bottleneck, C2f, C3k, and C3k2 (dual-kernel CSP with optional attention)
- SPPF (Spatial Pyramid Pooling - Fast with residual shortcut)
- Attention, PSABlock (Position-Sensitive Self-Attention), and C2PSA
"""

from __future__ import annotations

import math
from typing import Tuple, Union

import torch
import torch.nn as nn


def make_divisible(x: float, divisor: int = 8) -> int:
    """Round channel count up to the nearest multiple of `divisor`."""
    return max(divisor, int(math.ceil(x / divisor) * divisor))


def autopad(
    k: Union[int, Tuple[int, int]],
    p: Union[int, Tuple[int, int], None] = None,
    d: int = 1,
) -> Union[int, list[int]]:
    """Compute same-padding for convolution kernels."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard Convolution block: Conv2d -> BatchNorm2d -> SiLU."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
        d: int = 1,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(Conv):
    """Depthwise Convolution block with groups = gcd(c1, c2)."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        d: int = 1,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class Bottleneck(nn.Module):
    """Standard residual bottleneck block."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: Tuple[int, int] = (3, 3),
        e: float = 0.5,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """Faster CSP Bottleneck with 2 convolutions and multi-branch concatenation."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ) -> None:
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, dim=1))


class C3k(nn.Module):
    """CSP Bottleneck with configurable kernel size `k`."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class Attention(nn.Module):
    """Position-Sensitive Multi-Head Self-Attention (used in PSABlock / C2PSA).

    Applies multi-head scaled dot-product attention over spatial tokens (H * W)
    and adds a depthwise 3x3 positional encoding convolution on the Value branch.
    """

    def __init__(self, dim: int, num_heads: int = 4, attn_ratio: float = 0.5) -> None:
        super().__init__()
        # Ensure head count cleanly divides channel dim for all model scales
        while num_heads > 1 and dim % num_heads != 0:
            num_heads //= 2
        self.num_heads = max(1, num_heads)
        self.head_dim = dim // self.num_heads
        self.key_dim = max(1, int(self.head_dim * attn_ratio))
        self.scale = self.key_dim ** -0.5

        nh_kd = self.key_dim * self.num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, k=1, act=False)
        self.proj = Conv(dim, dim, k=1, act=False)
        # Position-sensitive depthwise convolution on Value feature map
        self.pe = Conv(dim, dim, k=3, s=1, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(x)
        q, k, v = qkv.view(b, self.num_heads, self.key_dim * 2 + self.head_dim, n).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        # Scaled dot-product attention: (B, heads, N, N)
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)

        # Weighted aggregation + depthwise positional encoding
        out = (v @ attn.transpose(-2, -1)).view(b, c, h, w)
        out = out + self.pe(v.reshape(b, c, h, w))
        return self.proj(out)


class PSABlock(nn.Module):
    """Position-Sensitive Attention Transformer Block (Attention + FFN)."""

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
    ) -> None:
        super().__init__()
        self.attn = Attention(c, num_heads=num_heads, attn_ratio=attn_ratio)
        self.ffn = nn.Sequential(
            Conv(c, c * 2, k=1),
            Conv(c * 2, c, k=1, act=False),
        )
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C3k2(C2f):
    """YOLO26 Dual-Kernel CSP Block (C3k2).

    Extends C2f by swapping inner Bottlenecks for C3k sub-blocks when `c3k=True`,
    with optional Position-Sensitive Attention (`attn=True`) used in P5 neck fusion.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
        attn: bool = False,
    ) -> None:
        super().__init__(c1, c2, n, shortcut, g, e)
        blocks = []
        for _ in range(n):
            if c3k:
                sub: nn.Module = C3k(self.c, self.c, n=2, shortcut=shortcut, g=g)
            else:
                sub = Bottleneck(self.c, self.c, shortcut=shortcut, g=g, k=(3, 3), e=0.5)
            if attn:
                sub = nn.Sequential(
                    sub,
                    PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
                )
            blocks.append(sub)
        self.m = nn.ModuleList(blocks)


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) with optional residual shortcut."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        add_shortcut: bool = True,
    ) -> None:
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, k=1, s=1)
        self.cv2 = Conv(c_ * (n + 1), c2, k=1, s=1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = add_shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(self.n))
        out = self.cv2(torch.cat(y, dim=1))
        return x + out if self.add else out


class C2PSA(nn.Module):
    """CSP block with Position-Sensitive Self-Attention (Layer 10 in YOLO26)."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5) -> None:
        super().__init__()
        assert c1 == c2, f"C2PSA expects equal input/output channels, got {c1} vs {c2}"
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, k=1, s=1)
        self.cv2 = Conv(2 * self.c, c1, k=1, s=1)
        num_heads = max(self.c // 64, 1)
        self.m = nn.Sequential(
            *(PSABlock(self.c, attn_ratio=0.5, num_heads=num_heads) for _ in range(n))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).chunk(2, dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), dim=1))
