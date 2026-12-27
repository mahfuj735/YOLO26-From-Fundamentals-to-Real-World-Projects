"""Image Preprocessing & Data Augmentations for YOLO26.

Includes:
- letterbox: aspect-ratio-preserving resize with padding and box adjustment
- random_hsv: Hue/Saturation/Value color jitter
- random_hflip: horizontal flip with synchronized normalized box flip
- compose_mosaic: 4-image Mosaic augmentation with exact box clipping
"""

from __future__ import annotations

import random
from typing import List, Tuple

import cv2
import numpy as np


def letterbox(
    img: np.ndarray,
    new_shape: int | Tuple[int, int] = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize image preserving aspect ratio and pad to square/target shape."""
    shape = img.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))  # (w, h)
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (dw, dh)


def random_hsv(
    img_rgb: np.ndarray, hgain: float = 0.015, sgain: float = 0.7, vgain: float = 0.4
) -> np.ndarray:
    """Apply random Hue-Saturation-Value color augmentation to an RGB uint8 image."""
    if hgain == 0 and sgain == 0 and vgain == 0:
        return img_rgb
    r = np.random.uniform(-1, 1, 3) * np.array([hgain, sgain, vgain]) + 1.0
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    x = np.arange(0, 256, dtype=np.int16)
    lut_h = ((x * r[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
    merged = cv2.merge((cv2.LUT(h, lut_h), cv2.LUT(s, lut_s), cv2.LUT(v, lut_v)))
    return cv2.cvtColor(merged, cv2.COLOR_HSV2RGB)


def random_hflip(
    img_rgb: np.ndarray, boxes: np.ndarray, prob: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly flip image and normalized [cls, xc, yc, w, h] boxes horizontally."""
    if random.random() < prob:
        img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
        if boxes.shape[0] > 0:
            boxes = boxes.copy()
            boxes[:, 1] = 1.0 - boxes[:, 1]
    return img_rgb, boxes


def compose_mosaic(
    items: List[Tuple[np.ndarray, np.ndarray]],
    img_size: int = 640,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine 4 (img_rgb, boxes_norm) samples into a single Mosaic image.

    Args:
        items: list of 4 tuples `(img_rgb, boxes)` where boxes are [N, 5] in
               normalized `[cls, xc, yc, w, h]`.
        img_size: output square dimension.

    Returns:
        (mosaic_img_rgb, merged_boxes_norm)
    """
    s = img_size
    yc = random.randint(int(s * 0.25), int(s * 0.75))
    xc = random.randint(int(s * 0.25), int(s * 0.75))
    mosaic = np.full((s, s, 3), 114, dtype=np.uint8)
    merged_boxes: List[np.ndarray] = []

    quadrants = [
        (0, 0, xc, yc),       # top-left
        (xc, 0, s, yc),       # top-right
        (0, yc, xc, s),       # bottom-left
        (xc, yc, s, s),       # bottom-right
    ]

    for (img, boxes), (qx1, qy1, qx2, qy2) in zip(items, quadrants):
        qw, qh = qx2 - qx1, qy2 - qy1
        if qw <= 0 or qh <= 0:
            continue
        resized = cv2.resize(img, (qw, qh), interpolation=cv2.INTER_LINEAR)
        mosaic[qy1:qy2, qx1:qx2] = resized

        if boxes.shape[0] > 0:
            b = boxes.copy()
            # Map normalized coords into quadrant pixel coords, then back to mosaic [0, 1]
            b[:, 1] = (b[:, 1] * qw + qx1) / s
            b[:, 2] = (b[:, 2] * qh + qy1) / s
            b[:, 3] = (b[:, 3] * qw) / s
            b[:, 4] = (b[:, 4] * qh) / s
            # Filter tiny degenerate boxes
            valid = (b[:, 3] > 0.005) & (b[:, 4] > 0.005)
            if valid.any():
                merged_boxes.append(b[valid])

    if merged_boxes:
        out_boxes = np.concatenate(merged_boxes, axis=0).astype(np.float32)
    else:
        out_boxes = np.zeros((0, 5), dtype=np.float32)
    return mosaic, out_boxes
