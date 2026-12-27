"""Export Trained YOLO26 (NMS-Free One-to-One Head) to ONNX Format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo26 import YOLO26


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO26 NMS-Free model to ONNX.")
    parser.add_argument("--weights", type=str, default="", help="Optional trained checkpoint path")
    parser.add_argument("--scale", type=str, default="n", choices=["n", "s", "m", "l", "x"])
    parser.add_argument("--nc", type=int, default=80)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--out", type=str, default="yolo26n.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    scale, nc, img_size = args.scale, args.nc, args.img_size
    state_dict = None

    if args.weights:
        ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
        scale = ckpt.get("scale", scale)
        nc = int(ckpt.get("nc", nc))
        img_size = int(ckpt.get("img_size", img_size))
        state_dict = ckpt.get("ema", ckpt.get("model"))

    model = YOLO26(nc=nc, scale=scale, end2end=True)
    if state_dict is not None:
        model.load_state_dict(state_dict)

    model.eval()
    model.head.export_mode = True
    dummy = torch.randn(1, 3, img_size, img_size)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = dict(
        input_names=["images"],
        output_names=["detections"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(out_path), **export_kwargs)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported NMS-Free YOLO26{scale} ONNX model to {out_path.resolve()} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
