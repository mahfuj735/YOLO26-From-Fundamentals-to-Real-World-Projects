"""Synthetic Toy YOLO Dataset Generator for Fast Prototyping & Colab Demos.

Generates a 3-class object detection dataset (rectangle, circle, triangle)
with varied backgrounds, lighting gradients, and multi-scale object sizes
(including small targets to exercise YOLO26's STAL label assigner).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import yaml


CLASS_NAMES: Dict[int, str] = {
    0: "rectangle",
    1: "circle",
    2: "triangle",
}

CLASS_COLORS_BGR: Dict[int, tuple[int, int, int]] = {
    0: (56, 86, 224),   # Crimson red
    1: (218, 128, 32),  # Vivid blue
    2: (68, 178, 52),   # Emerald green
}


def _make_background(img_size: int, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Create a light textured gradient background so models learn shapes, not flat white."""
    base = np.zeros((img_size, img_size, 3), dtype=np.float32)
    c_top = np.array([rng.randint(205, 245) for _ in range(3)], dtype=np.float32)
    c_bot = np.array([rng.randint(175, 225) for _ in range(3)], dtype=np.float32)
    grad = np.linspace(0.0, 1.0, img_size, dtype=np.float32)[:, None, None]
    base += c_top * (1.0 - grad) + c_bot * grad
    noise = np_rng.normal(0.0, 4.0, size=(img_size, img_size, 3)).astype(np.float32)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def generate_toy_yolo_dataset(
    output_dir: str | Path = "toy_dataset",
    num_images: int = 200,
    img_size: int = 640,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Path:
    """Generate a YOLO-format synthetic dataset and return the path to `data.yaml`."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out = Path(output_dir)

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_train = int(num_images * train_ratio)

    for idx in range(num_images):
        split = "train" if idx < n_train else "val"
        img = _make_background(img_size, rng, np_rng)
        placed_boxes = []
        label_lines = []

        n_objects = rng.randint(2, 5)
        scale = img_size / 640.0
        margin = max(4, int(round(12 * scale)))
        gap = max(2, int(round(8 * scale)))
        for _ in range(n_objects):
            cls_id = rng.randint(0, len(CLASS_NAMES) - 1)
            # Mix small, medium, and large objects scaled to img_size
            size_bucket = rng.random()
            if size_bucket < 0.25:
                lo, hi = max(10, int(round(28 * scale))), max(16, int(round(48 * scale)))
            elif size_bucket < 0.75:
                lo, hi = max(16, int(round(52 * scale))), max(28, int(round(110 * scale)))
            else:
                lo, hi = max(28, int(round(115 * scale))), max(44, int(round(175 * scale)))
            max_obj = max(lo + 1, img_size - 2 * margin - 2)
            hi = min(hi, max_obj)
            w = rng.randint(lo, hi)
            h = rng.randint(lo, hi)

            if cls_id == 1:
                w = h = min(w, h)

            # Attempt non-overlapping placement
            placed = False
            for _attempt in range(25):
                x1 = rng.randint(margin, img_size - w - margin)
                y1 = rng.randint(margin, img_size - h - margin)
                x2, y2 = x1 + w, y1 + h
                overlap = any(
                    not (x2 < bx1 - gap or x1 > bx2 + gap or y2 < by1 - gap or y1 > by2 + gap)
                    for (bx1, by1, bx2, by2) in placed_boxes
                )
                if not overlap:
                    placed = True
                    placed_boxes.append((x1, y1, x2, y2))
                    break

            if not placed:
                continue

            base_b, base_g, base_r = CLASS_COLORS_BGR[cls_id]
            color = (
                int(np.clip(base_b + rng.randint(-20, 20), 0, 255)),
                int(np.clip(base_g + rng.randint(-20, 20), 0, 255)),
                int(np.clip(base_r + rng.randint(-20, 20), 0, 255)),
            )
            outline = (35, 35, 35)

            if cls_id == 0:
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(img, (x1, y1), (x2, y2), outline, 2)
            elif cls_id == 1:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                radius = max(4, min(w, h) // 2)
                cv2.circle(img, (cx, cy), radius, color, -1)
                cv2.circle(img, (cx, cy), radius, outline, 2)
            else:
                pts = np.array(
                    [[(x1 + x2) // 2, y1], [x1, y2], [x2, y2]], dtype=np.int32
                )
                cv2.fillPoly(img, [pts], color)
                cv2.polylines(img, [pts], isClosed=True, color=outline, thickness=2)

            xc = ((x1 + x2) * 0.5) / img_size
            yc = ((y1 + y2) * 0.5) / img_size
            wn = w / img_size
            hn = h / img_size
            label_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

        img_file = out / "images" / split / f"img_{idx:04d}.jpg"
        lbl_file = out / "labels" / split / f"img_{idx:04d}.txt"
        cv2.imwrite(str(img_file), img)
        lbl_file.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

    data_yaml_path = out / "data.yaml"
    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"Generated {num_images} images ({n_train} train / {num_images - n_train} val) at: {out.resolve()}")
    return data_yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic YOLO26 toy dataset.")
    parser.add_argument("--output", type=str, default="toy_dataset", help="Output dataset directory")
    parser.add_argument("--num-images", type=int, default=200, help="Total images to generate")
    parser.add_argument("--img-size", type=int, default=640, help="Square image size in pixels")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    generate_toy_yolo_dataset(
        output_dir=args.output,
        num_images=args.num_images,
        img_size=args.img_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
