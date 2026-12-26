# YOLO26 Interactive Architecture Simulator

An interactive, client-side **3D Architecture Cinema** and **23-Layer Neural Pipeline Inspector** designed to visualize how **YOLO26** processes images end-to-end—from raw input tensors to **DFL-Free & NMS-Free** detections.

### Live Demo
**[Launch YOLO26 Architecture Simulator](https://mahfuj735.github.io/YOLO26-From-Fundamentals-to-Real-World-Projects/Yolo%20model%20development%20from%20scratch/simulator/)**

## Highlights

- **3D Architecture Cinema:** Animated isometric tensor cubes (`P1–P5`), real-time feature map textures, Backbone -> Neck (FPN Top-Down + PAN Bottom-Up) routing, and multi-scale detection heads.
- **Live State Image Inspector:** Step through every architectural state with 4-stage visual transformations (Input RGB -> Active Kernel -> Activation Map -> Depth Channels) and switchable colormaps (Turbo, Plasma, Viridis, Grayscale).
- **23-Layer Pipeline Inspector:** Interactive layer-by-layer graph (Layers `0–23`) with live Input, Feature Map, and Detection canvases, tensor shapes, strides, and equations.
- **Micro-Architecture Deep Dives:** Interactive visualizers for **C3k2**, **C2PSA Attention**, **SPPF**, **DFL-Free Detect Head**, and a side-by-side **Model Scale Matrix** (`YOLO26n / s / m / l / x`).
- **100% Client-Side Photo Upload:** Upload any image to compute real-time Sobel, Laplacian, and saliency feature maps locally in your browser.

## Run Locally

Open `index.html` directly in any modern browser, or serve locally:

```bash
npx serve .
```
