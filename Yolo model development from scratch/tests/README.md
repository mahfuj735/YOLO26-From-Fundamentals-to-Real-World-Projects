# Automated Tests

Unit and integration tests powered by `pytest` to guarantee architectural and numerical correctness:

- `test_blocks.py` — Input/output shapes and channel scaling for `Conv`, `C3k2`, `SPPF`, and `C2PSA`.
- `test_model.py` — Forward/backward passes and parameter count verification across `YOLO26n / s / m / l / x`.
- `test_loss.py` — STAL label assignment, CIoU + BCE + ProgLoss computation, and NaN-free stability checks.
