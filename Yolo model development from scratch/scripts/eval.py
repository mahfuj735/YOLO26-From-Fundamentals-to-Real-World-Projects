"""Evaluate a Trained YOLO26 Checkpoint Using Native NMS-Free Predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import YOLODataset, load_data_yaml, yolo_collate_fn
from scripts.train import evaluate
from yolo26 import YOLO26


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO26 checkpoint on validation split.")
    parser.add_argument("--weights", type=str, required=True, help="Path to best.pt or last.pt")
    parser.add_argument("--data", type=str, required=True, help="Path to YOLO data.yaml")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--use-raw", action="store_true", help="Evaluate raw weights instead of EMA weights")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    data_info = load_data_yaml(args.data)

    scale = ckpt.get("scale", "n")
    nc = int(ckpt.get("nc", data_info["nc"]))
    img_size = int(ckpt.get("img_size", args.img_size))

    model = YOLO26(nc=nc, scale=scale, end2end=True).to(device)
    state_key = "model" if (args.use_raw or "ema" not in ckpt) else "ema"
    model.load_state_dict(ckpt[state_key])

    val_ds = YOLODataset(data_info["val_img_dir"], img_size=img_size, augment=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=yolo_collate_fn)

    results = evaluate(model, val_loader, num_classes=nc, img_size=img_size, device=device)
    print(f"YOLO26{scale} Evaluation (NMS-Free One-to-One Head) on {len(val_ds)} images:")
    print(f"  Precision : {results['precision']:.4f}")
    print(f"  Recall    : {results['recall']:.4f}")
    print(f"  mAP@0.50  : {results['mAP50']:.4f}")
    print(f"  mAP@50:95 : {results['mAP50_95']:.4f}")


if __name__ == "__main__":
    main()
