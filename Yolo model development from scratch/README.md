# YOLO26 Model Development from Scratch — Interactive Architecture Simulator

An interactive, client-side **3D Architecture Cinema** and **23-Layer Neural Pipeline Inspector** built to visually demonstrate how **YOLO26** processes images end-to-end—from raw input pixels to **DFL-Free & NMS-Free** object detections.

### 🚀 Launch Live Simulator
**[Open YOLO26 Interactive Simulator →](https://mahfuj735.github.io/YOLO26-From-Fundamentals-to-Real-World-Projects/Yolo%20model%20development%20from%20scratch/)**

## What You Can Explore

- **3D Architecture Cinema (2.5D/3D Stage):** Animated isometric tensor cubes (P1–P5), real-time feature map textures on cube faces, Backbone → Neck (FPN Top-Down + PAN Bottom-Up) routing, and multi-scale detection heads.
- **Live State Image Transformation Inspector:** Step through every architectural stage with 4-card visual transformations (Input RGB → Active Convolution Kernel → Feature Activation Map → Depth Channel Slices) and switchable colormaps (Turbo, Plasma, Viridis, Grayscale).
- **23-Layer Pipeline Inspector:** Interactive layer-by-layer graph (Layers 0–23) with live Input Tensor, Feature Map, and Detection canvases, tensor dimensions, strides, and mathematical formulations.
- **Micro-Architecture Deep-Dive Modals:** Interactive visualizers for **C3k2**, **C2PSA Attention**, **SPPF Pooling**, **DFL-Free Detect Head**, and a side-by-side **Model Scale Matrix** (`YOLO26n / s / m / l / x`).
- **Custom Photo Upload (100% Client-Side):** Upload any image from your device to see real Sobel/Laplacian/saliency feature maps computed locally in your browser—zero backend required.

## Run Locally

No build tools or server dependencies needed. Open `index.html` directly in any modern browser, or run:

```bash
npx serve .
```
