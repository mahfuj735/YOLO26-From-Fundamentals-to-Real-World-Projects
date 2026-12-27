"""PyTorch YOLO Format Dataset & Custom Batch Collate Function."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import yaml

from .augmentations import compose_mosaic, letterbox, random_hflip, random_hsv

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_data_yaml(yaml_path: str | Path) -> Dict[str, object]:
    """Load standard YOLO `data.yaml` and resolve train/val image directories."""
    yp = Path(yaml_path).resolve()
    with open(yp, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base = Path(cfg.get("path", yp.parent))
    if not base.is_absolute():
        base = (yp.parent / base).resolve()

    def resolve_split(entry: str) -> Path:
        p = Path(entry)
        return p if p.is_absolute() else (base / p).resolve()

    names_raw = cfg.get("names", {})
    if isinstance(names_raw, list):
        names = {i: n for i, n in enumerate(names_raw)}
    else:
        names = {int(k): str(v) for k, v in names_raw.items()}

    nc = int(cfg.get("nc", len(names)))
    return {
        "train_img_dir": resolve_split(cfg["train"]),
        "val_img_dir": resolve_split(cfg["val"]),
        "nc": nc,
        "names": names,
    }


def _infer_label_path(img_path: Path, label_dir: Path | None = None) -> Path:
    """Resolve the matching `.txt` label path for an image path."""
    if label_dir is not None:
        return label_dir / f"{img_path.stem}.txt"
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img_path.with_suffix(".txt")


class YOLODataset(Dataset):
    """PyTorch Dataset for YOLO-format object detection datasets."""

    def __init__(
        self,
        img_dir: str | Path,
        label_dir: str | Path | None = None,
        img_size: int = 640,
        augment: bool = False,
        mosaic_prob: float = 0.5,
        hsv_prob: float = 0.5,
        hflip_prob: float = 0.5,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir) if label_dir is not None else None
        self.img_size = img_size
        self.augment = augment
        self.mosaic_prob = mosaic_prob
        self.hsv_prob = hsv_prob
        self.hflip_prob = hflip_prob

        self.img_files = sorted(
            p for p in self.img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not self.img_files:
            raise FileNotFoundError(f"No images found in directory: {self.img_dir}")

    def __len__(self) -> int:
        return len(self.img_files)

    def _load_sample(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Load RGB image (letterboxed to img_size) and adjusted normalized boxes."""
        img_path = self.img_files[index]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise IOError(f"Failed to read image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb.shape[:2]

        img_lb, ratio, (dw, dh) = letterbox(img_rgb, self.img_size)
        new_h, new_w = img_lb.shape[:2]

        lbl_path = _infer_label_path(img_path, self.label_dir)
        boxes: List[List[float]] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = float(parts[0])
                    xc, yc, w, h = map(float, parts[1:5])
                    # Adjust boxes for letterbox scaling & padding
                    xc_new = (xc * orig_w * ratio + dw) / new_w
                    yc_new = (yc * orig_h * ratio + dh) / new_h
                    w_new = (w * orig_w * ratio) / new_w
                    h_new = (h * orig_h * ratio) / new_h
                    if w_new > 1e-4 and h_new > 1e-4:
                        boxes.append([cls_id, xc_new, yc_new, w_new, h_new])

        boxes_arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 5), dtype=np.float32)
        return img_lb, boxes_arr

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.augment and self.mosaic_prob > 0 and len(self.img_files) >= 4 and random.random() < self.mosaic_prob:
            indices = [index] + random.choices(range(len(self.img_files)), k=3)
            items = [self._load_sample(i) for i in indices]
            img, boxes = compose_mosaic(items, img_size=self.img_size)
        else:
            img, boxes = self._load_sample(index)

        if self.augment:
            if random.random() < self.hsv_prob:
                img = random_hsv(img)
            img, boxes = random_hflip(img, boxes, prob=self.hflip_prob)

        # HWC uint8 -> CHW float32 [0, 1]
        img_tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        target_tensor = torch.from_numpy(boxes) if boxes.shape[0] > 0 else torch.zeros((0, 5), dtype=torch.float32)
        return img_tensor, target_tensor


def yolo_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stack images and prepend batch indices to targets -> [K, 6] (batch_idx, cls, xc, yc, w, h)."""
    images, targets = zip(*batch)
    stacked_images = torch.stack(images, dim=0)

    target_list: List[torch.Tensor] = []
    for batch_idx, tgt in enumerate(targets):
        if tgt.shape[0] > 0:
            b_col = torch.full((tgt.shape[0], 1), float(batch_idx), dtype=tgt.dtype)
            target_list.append(torch.cat((b_col, tgt), dim=1))

    if target_list:
        collated_targets = torch.cat(target_list, dim=0)
    else:
        collated_targets = torch.zeros((0, 6), dtype=torch.float32)
    return stacked_images, collated_targets
