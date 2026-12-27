"""Native NMS-Free Inference Script for Trained YOLO26 Checkpoints.

Runs ONLY the One-to-One head—zero Non-Maximum Suppression required—and saves
annotated detection visualizations for a single image or a directory of images.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.augmentations import letterbox
from data.dataset import IMAGE_EXTS
from yolo26 import YOLO26

PALETTE = [
    (224, 86, 56),
    (32, 128, 218),
    (52, 178, 68),
    (217, 119, 6),
    (124, 58, 237),
    (219, 39, 119),
]


@torch.no_grad()
def predict_image(
    model: YOLO26,
    img_path: Path,
    img_size: int,
    conf_thresh: float,
    names: Dict[int, str],
    device: torch.device,
) -> tuple[np.ndarray, int, float]:
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise IOError(f"Could not read image: {img_path}")
    orig_h, orig_w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_lb, ratio, (dw, dh) = letterbox(img_rgb, img_size)

    x = torch.from_numpy(np.ascontiguousarray(img_lb)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    x = x.to(device)

    t0 = time.perf_counter()
    out = model(x)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    dets = out["detections"][0]  # (K, 6): x1, y1, x2, y2, score, cls
    dets = dets[dets[:, 4] >= conf_thresh].cpu().numpy()

    annotated = img_bgr.copy()
    for x1, y1, x2, y2, score, cls_id in dets:
        # Map letterbox pixel coordinates back to original image space
        ox1 = int(np.clip((x1 - dw) / ratio, 0, orig_w - 1))
        oy1 = int(np.clip((y1 - dh) / ratio, 0, orig_h - 1))
        ox2 = int(np.clip((x2 - dw) / ratio, 0, orig_w - 1))
        oy2 = int(np.clip((y2 - dh) / ratio, 0, orig_h - 1))
        cid = int(cls_id)
        color = PALETTE[cid % len(PALETTE)]
        label = f"{names.get(cid, str(cid))} {score:.2f}"

        cv2.rectangle(annotated, (ox1, oy1), (ox2, oy2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(oy1, th + 6)
        cv2.rectangle(annotated, (ox1, ty - th - 6), (ox1 + tw + 6, ty), color, -1)
        cv2.putText(annotated, label, (ox1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return annotated, len(dets), latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NMS-Free YOLO26 inference on images.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained best.pt checkpoint")
    parser.add_argument("--source", type=str, required=True, help="Path to an image file or directory")
    parser.add_argument("--out-dir", type=str, default="runs/infer", help="Directory for annotated outputs")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--use-raw", action="store_true", help="Use raw model weights instead of EMA")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    scale = ckpt.get("scale", "n")
    nc = int(ckpt.get("nc", 80))
    img_size = int(ckpt.get("img_size", 640))
    names_raw = ckpt.get("names", {i: f"class_{i}" for i in range(nc)})
    names = {int(k): str(v) for k, v in names_raw.items()}

    model = YOLO26(nc=nc, scale=scale, end2end=True).to(device)
    state_key = "model" if (args.use_raw or "ema" not in ckpt) else "ema"
    model.load_state_dict(ckpt[state_key])
    model.eval()

    src = Path(args.source)
    img_paths = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in img_paths:
        annotated, n_det, ms = predict_image(model, p, img_size, args.conf, names, device)
        save_path = out_dir / p.name
        cv2.imwrite(str(save_path), annotated)
        print(f"  {p.name}: {n_det} detections (NMS-Free) in {ms:.1f} ms -> {save_path}")


if __name__ == "__main__":
    main()
