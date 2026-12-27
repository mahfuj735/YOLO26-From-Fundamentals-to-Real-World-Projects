"""YOLO26 Architecture & Training Sanity Check Utility.

Runs four essential pre-training checkpoints:
1. Scale & parameter summary across YOLO26n / s / m / l / x
2. Forward + backward gradient flow verification (zero NaNs)
3. Native NMS-Free inference shape & latency check
4. Optional 1-batch overfit check (`--overfit`) to prove loss convergence
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import YOLODataset, yolo_collate_fn
from data.generate_toy_dataset import generate_toy_yolo_dataset
from yolo26 import YOLO26, YOLO26_SCALES
from yolo26.loss import YOLO26Loss
from yolo26.optimizer import MuSGD


def run_architecture_checks(device: torch.device, img_size: int = 640) -> None:
    print("=" * 72)
    print("CHECKPOINT 1: YOLO26 Scale Parameter Summary (nc=80, end2end=True)")
    print("=" * 72)
    for scale in YOLO26_SCALES:
        m = YOLO26(nc=80, scale=scale, end2end=True)
        info = m.summary()
        print(
            f"  {info['model']:<8} | Params: {info['params_millions']:>5.2f}M "
            f"({info['total_params']:>10,}) | Neck out: {info['neck_out_ch']}"
        )

    print("\n" + "=" * 72)
    print(f"CHECKPOINT 2: Forward + Backward Gradient Flow Check (device={device})")
    print("=" * 72)
    model = YOLO26(nc=3, scale="n", end2end=True).to(device)
    criterion = YOLO26Loss(num_classes=3)
    x = torch.randn(2, 3, img_size, img_size, device=device)
    targets = torch.tensor(
        [
            [0.0, 0.0, 0.35, 0.40, 0.20, 0.25],
            [0.0, 1.0, 0.72, 0.65, 0.15, 0.15],
            [1.0, 2.0, 0.50, 0.50, 0.05, 0.05],  # Small object (tests STAL!)
        ],
        device=device,
    )

    model.train()
    preds = model(x)
    loss, items = criterion(preds, targets, img_size=img_size, epoch=0, total_epochs=50)
    loss.backward()

    nan_grads = sum(
        1 for p in model.parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
    )
    active_grads = sum(1 for p in model.parameters() if p.grad is not None)
    total_params = sum(1 for _ in model.parameters())
    print(f"  Loss: {items}")
    print(f"  Parameters receiving gradients: {active_grads}/{total_params} | NaN grads: {nan_grads}")
    assert torch.isfinite(loss), "Loss is not finite!"
    assert nan_grads == 0, f"Detected {nan_grads} non-finite parameter gradients!"

    print("\n" + "=" * 72)
    print("CHECKPOINT 3: Native NMS-Free Inference Check")
    print("=" * 72)
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    det = out["detections"]
    print(f"  Output detections shape: {tuple(det.shape)} [B, max_det, 6] | Latency: {elapsed_ms:.1f} ms")
    assert det.shape == (2, 300, 6)
    print("  All architecture checks PASSED!")


def run_one_batch_overfit(
    device: torch.device,
    steps: int = 40,
    img_size: int = 320,
    batch_size: int = 4,
) -> None:
    print("\n" + "=" * 72)
    print(f"CHECKPOINT 4: 1-Batch Overfit Convergence Check ({steps} steps, {img_size}px)")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_toy_yolo_dataset(
            output_dir=tmpdir, num_images=8, img_size=img_size, train_ratio=1.0, seed=7
        )
        ds = YOLODataset(Path(tmpdir) / "images" / "train", img_size=img_size, augment=False)
        imgs, targets = yolo_collate_fn([ds[i] for i in range(min(batch_size, len(ds)))])
        imgs, targets = imgs.to(device), targets.to(device)

        model = YOLO26(nc=3, scale="n", end2end=True).to(device)
        criterion = YOLO26Loss(num_classes=3)
        optimizer = MuSGD(model.parameters(), lr=0.015, momentum=0.9, weight_decay=1e-4)

        model.train()
        first_loss = None
        last_loss = None
        for step in range(steps):
            optimizer.zero_grad()
            preds = model(imgs)
            loss, items = criterion(preds, targets, img_size=img_size, epoch=step, total_epochs=steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            if first_loss is None:
                first_loss = items["total"]
            last_loss = items["total"]
            if step == 0 or (step + 1) % max(1, steps // 5) == 0:
                print(
                    f"  Step {step + 1:>3}/{steps} | total={items['total']:.4f} "
                    f"| o2m_box={items['o2m_box']:.3f} o2m_cls={items['o2m_cls']:.3f} "
                    f"| o2o_box={items['o2o_box']:.3f} o2o_cls={items['o2o_cls']:.3f}"
                )

        assert first_loss is not None and last_loss is not None
        print(f"  Loss dropped from {first_loss:.4f} -> {last_loss:.4f}")
        assert last_loss < first_loss, "Overfit check failed: loss did not decrease!"
        print("  1-Batch Overfit Check PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO26 from-scratch sanity checks.")
    parser.add_argument("--img-size", type=int, default=640, help="Input size for architecture check")
    parser.add_argument("--overfit", action="store_true", help="Also run 1-batch overfit convergence test")
    parser.add_argument("--overfit-steps", type=int, default=40, help="Number of gradient steps for overfit test")
    parser.add_argument("--overfit-size", type=int, default=320, help="Image size for quick overfit test")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_architecture_checks(device, img_size=args.img_size)
    if args.overfit:
        run_one_batch_overfit(device, steps=args.overfit_steps, img_size=args.overfit_size)


if __name__ == "__main__":
    main()
