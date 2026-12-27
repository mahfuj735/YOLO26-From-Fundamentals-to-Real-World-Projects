# Google Colab & Jupyter Notebooks

Run the entire YOLO26 from-scratch architecture and training pipeline on a **Free Google Colab T4 GPU** in one click:

| Notebook | Description | Launch |
| :--- | :--- | :--- |
| **01_Build_YOLO26_Architecture.ipynb** | Inspect `Conv`, `C3k2`, `SPPF`, `C2PSA`, all 5 scales (`n/s/m/l/x`), Dual Head vs. NMS-Free inference, and run `pytest` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mahfuj735/YOLO26-From-Fundamentals-to-Real-World-Projects/blob/main/Yolo%20model%20development%20from%20scratch/notebooks/01_Build_YOLO26_Architecture.ipynb) |
| **02_Train_and_Infer_YOLO26_Colab.ipynb** | Full T4 GPU pipeline: Drive mount, synthetic/custom dataset, 1-batch overfit check, MuSGD + STAL + ProgLoss training, mAP evaluation, NMS-Free inference & ONNX export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mahfuj735/YOLO26-From-Fundamentals-to-Real-World-Projects/blob/main/Yolo%20model%20development%20from%20scratch/notebooks/02_Train_and_Infer_YOLO26_Colab.ipynb) |
