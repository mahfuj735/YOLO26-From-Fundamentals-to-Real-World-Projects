"""Unit tests for the complete 24-layer YOLO26 model across scales n/s/m/l/x."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo26 import YOLO26, YOLO26_SCALES, build_yolo26


@pytest.mark.parametrize("scale", list(YOLO26_SCALES.keys()))
def test_all_scales_build_and_forward(scale: str) -> None:
    model = YOLO26(nc=10, scale=scale, end2end=True)
    x = torch.randn(1, 3, 320, 320)

    # 320x320 -> P3(40x40)=1600 + P4(20x20)=400 + P5(10x10)=100 = 2100 anchors
    model.train()
    train_out = model(x)
    assert "one2many" in train_out and "one2one" in train_out
    o2m_boxes, o2m_logits = train_out["one2many"]
    o2o_boxes, o2o_logits = train_out["one2one"]
    assert o2m_boxes.shape == (1, 2100, 4)
    assert o2m_logits.shape == (1, 2100, 10)
    assert o2o_boxes.shape == (1, 2100, 4)
    assert o2o_logits.shape == (1, 2100, 10)

    # Native NMS-Free inference
    model.eval()
    with torch.no_grad():
        eval_out = model(x)
    assert eval_out["detections"].shape == (1, 300, 6)
    assert torch.isfinite(eval_out["detections"]).all()


def test_yolo26n_640_anchors_and_yaml_builder() -> None:
    cfg_path = ROOT / "configs" / "yolo26.yaml"
    model = build_yolo26(config_path=cfg_path, scale="n")
    info = model.summary()

    # Official YOLO26n is ~2.57M params (allow realistic tolerance for dual-head custom impl)
    assert 2.0e6 <= info["total_params"] <= 3.6e6, f"Unexpected YOLO26n params: {info['total_params']}"

    x = torch.randn(2, 3, 640, 640)
    model.train()
    out = model(x)
    o2m_boxes, o2m_logits = out["one2many"]
    assert o2m_boxes.shape == (2, 8400, 4)
    assert o2m_logits.shape == (2, 8400, 80)


def test_export_mode_tensor_output() -> None:
    model = YOLO26(nc=3, scale="n", end2end=True, max_det=100)
    model.eval()
    model.head.export_mode = True
    with torch.no_grad():
        out = model(torch.randn(1, 3, 320, 320))
    assert isinstance(out, torch.Tensor)
    assert out.shape == (1, 100, 6)
