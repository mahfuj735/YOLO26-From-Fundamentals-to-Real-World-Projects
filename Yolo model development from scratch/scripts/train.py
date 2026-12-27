"""End-to-End YOLO26 Training Script (MuSGD + STAL + ProgLoss + AMP + EMA).

Supports:
- Standard YOLO `data.yaml` datasets (synthetic toy, Roboflow, COCO, custom)
- Free Google Colab T4 GPU with Automatic Mixed Precision (AMP)
- Checkpointing (`last.pt`, `best.pt`) and seamless `--resume` after disconnects
- Automatic training curve plots (`training_curves.png`) & JSON history log
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import YOLODataset, load_data_yaml, yolo_collate_fn
from yolo26 import YOLO26
from yolo26.loss import YOLO26Loss, xywh_norm_to_xyxy_px
from yolo26.metrics import DetectionMetrics
from yolo26.optimizer import ModelEMA, MuSGD, build_cosine_scheduler


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    num_classes: int,
    img_size: int,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate native NMS-Free predictions on the validation loader."""
    model.eval()
    metrics = DetectionMetrics(num_classes=num_classes)

    for imgs, targets in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs)
        dets = out["detections"]

        gt_boxes_list: List[torch.Tensor] = []
        gt_cls_list: List[torch.Tensor] = []
        for b in range(imgs.shape[0]):
            matched = targets[targets[:, 0] == b]
            if matched.shape[0] > 0:
                gt_cls_list.append(matched[:, 1].long())
                gt_boxes_list.append(xywh_norm_to_xyxy_px(matched[:, 2:6], img_size))
            else:
                gt_cls_list.append(torch.zeros((0,), dtype=torch.long))
                gt_boxes_list.append(torch.zeros((0, 4), dtype=torch.float32))

        metrics.update(dets, gt_boxes_list, gt_cls_list)

    return metrics.compute()


def save_training_curves(history: List[Dict[str, float]], out_path: Path) -> None:
    """Plot training loss and validation mAP curves to PNG."""
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    total_loss = [h["loss"] for h in history]
    o2m_box = [h["o2m_box"] for h in history]
    o2o_box = [h["o2o_box"] for h in history]
    map50 = [h["mAP50"] for h in history]
    map50_95 = [h["mAP50_95"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    axes[0].plot(epochs, total_loss, label="Total Loss (ProgLoss)", linewidth=2.0, color="#0284c7")
    axes[0].plot(epochs, o2m_box, label="O2M Box (CIoU)", linestyle="--", color="#7c3aed")
    axes[0].plot(epochs, o2o_box, label="O2O Box (CIoU)", linestyle=":", color="#059669")
    axes[0].set_title("YOLO26 Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, map50, label="mAP@0.50 (NMS-Free)", linewidth=2.0, color="#059669")
    axes[1].plot(epochs, map50_95, label="mAP@0.50:0.95", linewidth=2.0, color="#d97706")
    axes[1].set_title("Validation mAP (One-to-One Head)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO26 from scratch in PyTorch.")
    parser.add_argument("--data", type=str, required=True, help="Path to YOLO data.yaml")
    parser.add_argument("--scale", type=str, default="n", choices=["n", "s", "m", "l", "x"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-dir", type=str, default="runs/yolo26n")
    parser.add_argument("--resume", type=str, default="", help="Path to last.pt checkpoint to resume")
    parser.add_argument("--eval-every", type=int, default=5, help="Run validation every N epochs")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Disable Mosaic in final N epochs")
    parser.add_argument("--no-mosaic", action="store_true", help="Disable Mosaic augmentation")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    data_info = load_data_yaml(args.data)
    nc = int(data_info["nc"])
    names = data_info["names"]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = YOLODataset(
        data_info["train_img_dir"],
        img_size=args.img_size,
        augment=True,
        mosaic_prob=0.0 if args.no_mosaic else 0.5,
    )
    val_ds = YOLODataset(
        data_info["val_img_dir"],
        img_size=args.img_size,
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=yolo_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=yolo_collate_fn,
    )

    model = YOLO26(nc=nc, scale=args.scale, end2end=True).to(device)
    criterion = YOLO26Loss(num_classes=nc)
    optimizer = MuSGD(model.parameters(), lr=args.lr, momentum=0.937, weight_decay=args.weight_decay)
    scheduler = build_cosine_scheduler(optimizer, total_epochs=args.epochs, warmup_epochs=min(3.0, args.epochs * 0.1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(model)

    start_epoch = 0
    best_map50 = -1.0
    history: List[Dict[str, float]] = []

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "ema" in ckpt:
            ema.ema.load_state_dict(ckpt["ema"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_map50 = float(ckpt.get("best_map50", -1.0))
        history = ckpt.get("history", [])
        print(f"Resumed training from {args.resume} at epoch {start_epoch}")

    print(
        f"Training YOLO26{args.scale} ({model.count_parameters() / 1e6:.2f}M params) | "
        f"nc={nc} | train={len(train_ds)} | val={len(val_ds)} | device={device} | AMP={use_amp}"
    )

    last_val_metrics = {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0}

    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        # Disable Mosaic in final epochs for sharp box localization
        if args.close_mosaic > 0 and epoch >= args.epochs - args.close_mosaic:
            train_ds.mosaic_prob = 0.0

        model.train()
        running = {"total": 0.0, "o2m_box": 0.0, "o2m_cls": 0.0, "o2o_box": 0.0, "o2o_cls": 0.0}
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)

        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(imgs)
                loss, items = criterion(preds, targets, img_size=args.img_size, epoch=epoch, total_epochs=args.epochs)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            for k in running:
                running[k] += items[k]
            pbar.set_postfix(loss=f"{items['total']:.3f}", o2o_box=f"{items['o2o_box']:.3f}")

        scheduler.step()
        n_batches = max(1, len(train_loader))
        avg = {k: v / n_batches for k, v in running.items()}

        should_eval = ((epoch + 1) % args.eval_every == 0) or (epoch == args.epochs - 1)
        if should_eval:
            eval_model = ema.ema if epoch >= 5 else model
            last_val_metrics = evaluate(eval_model, val_loader, nc, args.img_size, device)

        elapsed = time.perf_counter() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        record = {
            "epoch": epoch + 1,
            "lr": lr_now,
            "loss": avg["total"],
            "o2m_box": avg["o2m_box"],
            "o2o_box": avg["o2o_box"],
            "mAP50": last_val_metrics["mAP50"],
            "mAP50_95": last_val_metrics["mAP50_95"],
        }
        history.append(record)

        print(
            f"Epoch {epoch + 1:>3}/{args.epochs} ({elapsed:>4.1f}s) | lr={lr_now:.5f} | "
            f"loss={avg['total']:.4f} (o2m_box={avg['o2m_box']:.3f}, o2o_box={avg['o2o_box']:.3f}) | "
            f"mAP50={last_val_metrics['mAP50']:.4f} | mAP50:95={last_val_metrics['mAP50_95']:.4f}"
        )

        ckpt_payload = {
            "epoch": epoch,
            "scale": args.scale,
            "nc": nc,
            "names": names,
            "img_size": args.img_size,
            "model": model.state_dict(),
            "ema": ema.ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_map50": max(best_map50, last_val_metrics["mAP50"]),
            "history": history,
        }
        torch.save(ckpt_payload, save_dir / "last.pt")

        if should_eval and last_val_metrics["mAP50"] >= best_map50:
            best_map50 = last_val_metrics["mAP50"]
            ckpt_payload["best_map50"] = best_map50
            torch.save(ckpt_payload, save_dir / "best.pt")

        (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_training_curves(history, save_dir / "training_curves.png")

    print(f"\nTraining complete! Best mAP@0.50: {best_map50:.4f} | Saved to: {save_dir.resolve()}")


if __name__ == "__main__":
    main()
