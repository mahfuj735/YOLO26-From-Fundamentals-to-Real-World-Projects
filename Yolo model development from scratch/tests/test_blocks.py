"""Unit tests for YOLO26 core building blocks."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo26.blocks import Bottleneck, C2PSA, C3k, C3k2, Conv, DWConv, PSABlock, SPPF


def test_conv_and_dwconv_shapes() -> None:
    x = torch.randn(2, 16, 64, 64)
    c = Conv(16, 32, k=3, s=2)
    assert c(x).shape == (2, 32, 32, 32)

    dw = DWConv(32, 32, k=3, s=1)
    assert dw(c(x)).shape == (2, 32, 32, 32)


def test_bottleneck_and_c3k() -> None:
    x = torch.randn(2, 64, 32, 32)
    bn = Bottleneck(64, 64, shortcut=True)
    assert bn(x).shape == (2, 64, 32, 32)

    c3k = C3k(64, 64, n=2, shortcut=True, k=3)
    assert c3k(x).shape == (2, 64, 32, 32)


def test_c3k2_modes_and_attention() -> None:
    x = torch.randn(2, 128, 20, 20)
    m_bn = C3k2(128, 128, n=2, c3k=False, e=0.25)
    m_c3k = C3k2(128, 128, n=2, c3k=True, e=0.5)
    m_attn = C3k2(128, 256, n=1, c3k=True, e=0.5, attn=True)

    assert m_bn(x).shape == (2, 128, 20, 20)
    assert m_c3k(x).shape == (2, 128, 20, 20)
    assert m_attn(x).shape == (2, 256, 20, 20)


def test_sppf_and_c2psa_gradient_flow() -> None:
    x = torch.randn(2, 256, 20, 20, requires_grad=True)
    sppf = SPPF(256, 256, k=5, n=3, add_shortcut=True)
    psa = PSABlock(128, num_heads=4)
    c2psa = C2PSA(256, 256, n=2)

    y_sppf = sppf(x)
    assert y_sppf.shape == (2, 256, 20, 20)
    assert psa(torch.randn(2, 128, 20, 20)).shape == (2, 128, 20, 20)

    y_psa = c2psa(y_sppf)
    assert y_psa.shape == (2, 256, 20, 20)
    y_psa.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
