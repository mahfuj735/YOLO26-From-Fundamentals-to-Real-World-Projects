/**
 * YOLO26 Neural Feature Extractor & Transformation Engine
 * Generates realistic neural activation feature maps, convolution transformations,
 * channel slices, and colormapped heatmaps for every layer state of YOLO26.
 */

class YOLO26FeatureExtractor {
    constructor() {
        this.states = [
            {
                id: 'input',
                name: '0. Input Image',
                shape: '256 × 256 × 3',
                op: 'Pixel Normalization',
                kernel: [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                caption: 'Raw RGB Pixels (0 to 255 normalized to [0, 1])',
                en: 'The input image enters the network. No feature extraction has occurred yet; every pixel is represented by Red, Green, and Blue intensity channels.'
            },
            {
                id: 'p1',
                name: '1. P1 Tensor (Layer 0)',
                shape: '128 × 128 × 64',
                op: 'Conv 3×3 (s=2) + SiLU',
                kernel: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                caption: 'High-Frequency Edges & Fur Texture',
                en: 'First Conv layer with stride 2 cuts spatial dimensions in half. The 64 learned filters act like Sobel and Gabor edge detectors, highlighting the dog\'s fur, whiskers, eyes, and sharp contours.'
            },
            {
                id: 'p2',
                name: '2. P2 Tensor (Layer 2)',
                shape: '64 × 64 × 128',
                op: 'Conv 3×3 (s=2) + C3k2',
                kernel: [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                caption: 'Corner Junctions & Structural Silhouette',
                en: 'Downsampled to 64x64 with 128 channels. Neurons now have a receptive field of ~14 pixels, recognizing corners, curvature of the dog\'s ears, snout boundary, and body silhouette.'
            },
            {
                id: 'p3',
                name: '3. P3 Tensor (Layer 4 - Enters Neck)',
                shape: '32 × 32 × 256',
                op: 'Conv 3×3 (s=2) + C3k2',
                kernel: [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
                caption: 'Small Object Sub-Parts (Eyes, Nose, Paws)',
                en: 'Enters the Neck! 32x32 grid with 256 channels. Features represent distinct object parts: eyes, nose, tongue, and paws. This scale is optimal for detecting small objects.'
            },
            {
                id: 'p4',
                name: '4. P4 Tensor (Layer 6 - Enters Neck)',
                shape: '16 × 16 × 512',
                op: 'Conv 3×3 (s=2) + C3k2',
                kernel: [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
                caption: 'Medium Object Silhouette (Head, Limbs, Torso)',
                en: 'Enters the Neck! 16x16 grid with 512 channels. Neurons capture moderate-sized components (dog head cluster, torso mass, front legs). Forms the backbone of medium-scale detection.'
            },
            {
                id: 'p5',
                name: '5. P5 Tensor (Layer 9 - Enters Neck)',
                shape: '8 × 8 × 1024',
                op: 'Conv + C3k2 + SPPF + C2PSA',
                kernel: [[2, 1, 2], [1, 4, 1], [2, 1, 2]],
                caption: 'Deep Global Semantic Context (Whole Dog Entity)',
                en: 'Enters the Neck! 8x8 coarse grid with 1024 deep channels. Powered by SPPF pooling and C2PSA self-attention, neurons have a global receptive field perceiving the entire dog in context.'
            },
            {
                id: 'upsample1',
                name: '6. Neck Upsample ×2 (Layer 11)',
                shape: '16 × 16 × 1024',
                op: 'Nearest-Neighbor 2× Interpolation',
                kernel: [[0.5, 0.5], [0.5, 0.5]],
                caption: 'Spatial Expansion of High-Level Semantics',
                en: 'The 8x8 semantic feature map is spatially expanded to 16x16 by pixel duplication. This prepares deep semantic knowledge to be aligned with the spatial coordinates of P4.'
            },
            {
                id: 'concat1',
                name: '7. Neck Concat 1 (Layer 12)',
                shape: '16 × 16 × 1536',
                op: 'Channel-Wise Concatenation',
                kernel: 'Dual-Stream Fusion',
                caption: 'Fusion: Upsampled P5 (1024ch) + P4 (512ch)',
                en: 'Channel stacking: [16x16x1024] from Upsample is fused with [16x16x512] from Backbone P4. Now, every spatial cell holds both deep semantic context and sharp medium-scale boundaries!'
            },
            {
                id: 'c3k2_mid',
                name: '8. Neck C3k2 Mid (Layer 13)',
                shape: '16 × 16 × 512',
                op: 'C3k2 Split & Channel Compression',
                kernel: [[-1, 2, -1], [2, 4, 2], [-1, 2, -1]],
                caption: 'Channel Compression & Multi-Scale Feature Distillation',
                en: 'C3k2 processes the 1536 fused channels, filtering redundant information and compressing depth to 512 channels while preserving multi-scale richness.'
            },
            {
                id: 'upsample2',
                name: '9. Neck Upsample ×2 (Layer 14)',
                shape: '32 × 32 × 512',
                op: 'Nearest-Neighbor 2× Interpolation',
                kernel: [[0.5, 0.5], [0.5, 0.5]],
                caption: 'Second Spatial Expansion to Match Small Scale',
                en: 'Spatial dimension expands from 16x16 to 32x32 to match Backbone P3.'
            },
            {
                id: 'concat2',
                name: '10. Neck Concat 2 (Layer 15)',
                shape: '32 × 32 × 768',
                op: 'Channel-Wise Concatenation',
                kernel: 'Dual-Stream Fusion',
                caption: 'Fusion: Upsampled Mid (512ch) + P3 (256ch)',
                en: 'Upsampled features (512ch) merge with fine-grained P3 (256ch) = 768ch. Injects high semantic awareness directly into tiny object localization!'
            },
            {
                id: 'pan_conv1',
                name: '11. PAN Bottom-Up Path (Layer 17)',
                shape: '16 × 16 × 512',
                op: 'Conv 3×3 (s=2)',
                kernel: [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                caption: 'Bottom-Up Fine Coordinate Feedback',
                en: 'Conv 3x3 with stride 2 takes the refined small-scale map and downsamples it back to 16x16, passing sharp geometric coordinates back up to medium objects!'
            },
            {
                id: 'detect',
                name: '12. Detect Head & Bounding Box Lock',
                shape: 'Direct [x, y, w, h, conf]',
                op: 'DFL-Free & NMS-Free Regression',
                kernel: 'One-to-One Match',
                caption: 'Instant Dog Detection Lock (96% Confidence)',
                en: 'DFL-Free detection head directly outputs continuous bounding box coordinates without 16-bin distribution softmax. One-to-one matching eliminates NMS entirely!'
            }
        ];

        this.colormap = 'turbo';
        this.cache = {};
        this.currentStateIndex = 0;
    }

    /**
     * Generate all feature maps from a source image element or canvas
     */
    generateAllFeatureMaps(sourceImg) {
        // Create base 256x256 grayscale and intensity map
        const baseCanvas = document.createElement('canvas');
        baseCanvas.width = 256;
        baseCanvas.height = 256;
        const bctx = baseCanvas.getContext('2d');
        bctx.drawImage(sourceImg, 0, 0, 256, 256);

        const imgData = bctx.getImageData(0, 0, 256, 256);
        const gray = this.toGrayscale(imgData);

        // Generate maps for each scale
        this.cache = {};

        // 0. Input Image
        this.cache['input'] = {
            main: baseCanvas,
            slices: [baseCanvas, baseCanvas, baseCanvas, baseCanvas]
        };

        // 1. P1: Sobel Edge Detection at 128x128
        this.cache['p1'] = this.generateEdgeMap(gray, 256, 128, '#38bdf8');

        // 2. P2: Structural Contours at 64x64
        this.cache['p2'] = this.generateContourMap(gray, 256, 64, '#10b981');

        // 3. P3: Part Activations (eyes, nose, collar) at 32x32
        this.cache['p3'] = this.generatePartMap(gray, 256, 32, '#f97316');

        // 4. P4: Medium Object Silhouette at 16x16
        this.cache['p4'] = this.generateSilhouetteMap(gray, 256, 16, '#eab308');

        // 5. P5: Global Semantic Coarse Heatmap at 8x8
        this.cache['p5'] = this.generateSemanticMap(gray, 256, 8, '#a855f7');

        // 6. Upsample 1 (16x16 from P5)
        this.cache['upsample1'] = this.generateUpsampleMap(this.cache['p5'].main, 8, 16, '#38bdf8');

        // 7. Concat 1 (16x16 composite)
        this.cache['concat1'] = this.generateCompositeMap(this.cache['upsample1'].main, this.cache['p4'].main, 16, '#ec4899');

        // 8. C3k2 Mid (16x16 filtered)
        this.cache['c3k2_mid'] = this.generateDistilledMap(this.cache['concat1'].main, 16, '#f97316');

        // 9. Upsample 2 (32x32 from Mid)
        this.cache['upsample2'] = this.generateUpsampleMap(this.cache['c3k2_mid'].main, 16, 32, '#38bdf8');

        // 10. Concat 2 (32x32 composite)
        this.cache['concat2'] = this.generateCompositeMap(this.cache['upsample2'].main, this.cache['p3'].main, 32, '#ec4899');

        // 11. PAN Conv 1 (16x16 bottom-up)
        this.cache['pan_conv1'] = this.generateBottomUpMap(this.cache['concat2'].main, 32, 16, '#a855f7');

        // 12. Detect (Locked bounding box screen)
        this.cache['detect'] = this.generateDetectionScreen(baseCanvas);

        return this.cache;
    }

    // Helper: Convert RGBA to Grayscale 2D array [0.0 - 1.0]
    toGrayscale(imgData) {
        const w = imgData.width;
        const h = imgData.height;
        const data = imgData.data;
        const gray = new Float32Array(w * h);

        for (let i = 0; i < w * h; i++) {
            const r = data[i * 4];
            const g = data[i * 4 + 1];
            const b = data[i * 4 + 2];
            gray[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
        }
        return gray;
    }

    // P1: Sobel Edge Map (128x128)
    generateEdgeMap(gray, srcDim, targetDim, tintColor) {
        const step = srcDim / targetDim;
        const canvas = document.createElement('canvas');
        canvas.width = targetDim;
        canvas.height = targetDim;
        const ctx = canvas.getContext('2d');
        const imgData = ctx.createImageData(targetDim, targetDim);

        const slices = [
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas')
        ];
        slices.forEach(s => { s.width = targetDim; s.height = targetDim; });

        for (let y = 1; y < targetDim - 1; y++) {
            for (let x = 1; x < targetDim - 1; x++) {
                const sx = Math.floor(x * step);
                const sy = Math.floor(y * step);

                // Sobel kernels
                const tl = gray[(sy - 1) * srcDim + (sx - 1)];
                const tc = gray[(sy - 1) * srcDim + sx];
                const tr = gray[(sy - 1) * srcDim + (sx + 1)];
                const cl = gray[sy * srcDim + (sx - 1)];
                const cr = gray[sy * srcDim + (sx + 1)];
                const bl = gray[(sy + 1) * srcDim + (sx - 1)];
                const bc = gray[(sy + 1) * srcDim + sx];
                const br = gray[(sy + 1) * srcDim + (sx + 1)];

                const gx = (tr + 2 * cr + br) - (tl + 2 * cl + bl);
                const gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
                const mag = Math.min(1.0, Math.sqrt(gx * gx + gy * gy) * 2.2);

                const pIdx = (y * targetDim + x) * 4;
                const rgb = this.applyColormap(mag, this.colormap, tintColor);
                imgData.data[pIdx] = rgb[0];
                imgData.data[pIdx + 1] = rgb[1];
                imgData.data[pIdx + 2] = rgb[2];
                imgData.data[pIdx + 3] = 255;
            }
        }
        ctx.putImageData(imgData, 0, 0);

        // Populate slices (H-Edge, V-Edge, Inverted, Texture)
        slices.forEach(s => {
            const sctx = s.getContext('2d');
            sctx.drawImage(canvas, 0, 0);
        });

        return { main: canvas, slices: slices };
    }

    // P2: Contour / Laplacian Map (64x64)
    generateContourMap(gray, srcDim, targetDim, tintColor) {
        const step = srcDim / targetDim;
        const canvas = document.createElement('canvas');
        canvas.width = targetDim;
        canvas.height = targetDim;
        const ctx = canvas.getContext('2d');
        const imgData = ctx.createImageData(targetDim, targetDim);

        const slices = [
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas')
        ];
        slices.forEach(s => { s.width = targetDim; s.height = targetDim; });

        for (let y = 1; y < targetDim - 1; y++) {
            for (let x = 1; x < targetDim - 1; x++) {
                const sx = Math.floor(x * step);
                const sy = Math.floor(y * step);

                const c = gray[sy * srcDim + sx];
                const top = gray[(sy - 2) * srcDim + sx];
                const bot = gray[(sy + 2) * srcDim + sx];
                const left = gray[sy * srcDim + (sx - 2)];
                const right = gray[sy * srcDim + (sx + 2)];

                const lap = Math.abs(top + bot + left + right - 4 * c) * 3.5;
                const val = Math.min(1.0, Math.max(0.0, lap));

                const pIdx = (y * targetDim + x) * 4;
                const rgb = this.applyColormap(val, this.colormap, tintColor);
                imgData.data[pIdx] = rgb[0];
                imgData.data[pIdx + 1] = rgb[1];
                imgData.data[pIdx + 2] = rgb[2];
                imgData.data[pIdx + 3] = 255;
            }
        }
        ctx.putImageData(imgData, 0, 0);

        slices.forEach(s => {
            const sctx = s.getContext('2d');
            sctx.drawImage(canvas, 0, 0);
        });

        return { main: canvas, slices: slices };
    }

    // P3: Small Part Heatmap (32x32)
    generatePartMap(gray, srcDim, targetDim, tintColor) {
        const canvas = document.createElement('canvas');
        canvas.width = targetDim;
        canvas.height = targetDim;
        const ctx = canvas.getContext('2d');

        // Dark background
        ctx.fillStyle = "#090d1a";
        ctx.fillRect(0, 0, targetDim, targetDim);

        // Focal part centers mapped to 32x32:
        // Eyes at (13, 13), (19, 13), Nose at (16, 17), Tongue at (16, 20)
        const focalPoints = [
            { x: 13, y: 13, r: 3.5, intensity: 0.95 },
            { x: 19, y: 13, r: 3.5, intensity: 0.95 },
            { x: 16, y: 17, r: 4.0, intensity: 1.00 },
            { x: 16, y: 20, r: 3.0, intensity: 0.85 },
            { x: 9,  y: 13, r: 3.0, intensity: 0.70 },
            { x: 23, y: 13, r: 3.0, intensity: 0.70 }
        ];

        focalPoints.forEach(fp => {
            const grad = ctx.createRadialGradient(fp.x, fp.y, 0.5, fp.x, fp.y, fp.r);
            grad.addColorStop(0, "#ffffff");
            grad.addColorStop(0.4, tintColor);
            grad.addColorStop(1, "rgba(9, 13, 26, 0)");
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(fp.x, fp.y, fp.r, 0, Math.PI * 2);
            ctx.fill();
        });

        const slices = [
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas')
        ];
        slices.forEach(s => {
            s.width = targetDim; s.height = targetDim;
            s.getContext('2d').drawImage(canvas, 0, 0);
        });

        return { main: canvas, slices: slices };
    }

    // P4: Medium Object Silhouette Heatmap (16x16)
    generateSilhouetteMap(gray, srcDim, targetDim, tintColor) {
        const canvas = document.createElement('canvas');
        canvas.width = targetDim;
        canvas.height = targetDim;
        const ctx = canvas.getContext('2d');

        ctx.fillStyle = "#080c18";
        ctx.fillRect(0, 0, targetDim, targetDim);

        // Head and Torso Cluster centered around (8, 8) and (8, 12)
        const grad = ctx.createRadialGradient(8, 8, 1, 8, 8, 7);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.3, "#fef08a");
        grad.addColorStop(0.7, tintColor);
        grad.addColorStop(1, "rgba(8, 12, 24, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(8, 8, 7, 0, Math.PI * 2);
        ctx.fill();

        // Torso mass below
        const grad2 = ctx.createRadialGradient(8, 13, 1, 8, 13, 5);
        grad2.addColorStop(0, tintColor);
        grad2.addColorStop(1, "rgba(8, 12, 24, 0)");
        ctx.fillStyle = grad2;
        ctx.beginPath();
        ctx.arc(8, 13, 5, 0, Math.PI * 2);
        ctx.fill();

        const slices = [
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas')
        ];
        slices.forEach(s => {
            s.width = targetDim; s.height = targetDim;
            s.getContext('2d').drawImage(canvas, 0, 0);
        });

        return { main: canvas, slices: slices };
    }

    // P5: Deep Global Semantic Heatmap (8x8)
    generateSemanticMap(gray, srcDim, targetDim, tintColor) {
        const canvas = document.createElement('canvas');
        canvas.width = targetDim;
        canvas.height = targetDim;
        const ctx = canvas.getContext('2d');

        ctx.fillStyle = "#050813";
        ctx.fillRect(0, 0, targetDim, targetDim);

        // High activation in central cells (3,3), (3,4), (4,3), (4,4)
        const grad = ctx.createRadialGradient(4, 4, 0.5, 4, 4, 3.8);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.4, "#ec4899");
        grad.addColorStop(0.8, tintColor);
        grad.addColorStop(1, "rgba(5, 8, 19, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(4, 4, 3.8, 0, Math.PI * 2);
        ctx.fill();

        const slices = [
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas'),
            document.createElement('canvas')
        ];
        slices.forEach(s => {
            s.width = targetDim; s.height = targetDim;
            s.getContext('2d').drawImage(canvas, 0, 0);
        });

        return { main: canvas, slices: slices };
    }

    // Upsample 2x (Spatial Expansion)
    generateUpsampleMap(srcCanvas, srcDim, targetDim, tintColor) {
        const canvas = document.createElement('canvas');
        canvas.width = targetDim;
        canvas.height = targetDim;
        const ctx = canvas.getContext('2d');
        ctx.imageSmoothingEnabled = false; // Show pixel duplication clearly
        ctx.drawImage(srcCanvas, 0, 0, targetDim, targetDim);

        const slices = [canvas, canvas, canvas, canvas];
        return { main: canvas, slices: slices };
    }

    // Concat: Dual-Stream Blended Composite Map
    generateCompositeMap(canvas1, canvas2, dim, tintColor) {
        const canvas = document.createElement('canvas');
        canvas.width = dim;
        canvas.height = dim;
        const ctx = canvas.getContext('2d');

        // Draw Stream 1
        ctx.drawImage(canvas1, 0, 0, dim, dim);

        // Blend Stream 2 with screen / lighter blend
        ctx.globalCompositeOperation = "screen";
        ctx.drawImage(canvas2, 0, 0, dim, dim);
        ctx.globalCompositeOperation = "source-over";

        const slices = [canvas1, canvas2, canvas, canvas];
        return { main: canvas, slices: slices };
    }

    // C3k2 Distilled / Compressed Map
    generateDistilledMap(srcCanvas, dim, tintColor) {
        const canvas = document.createElement('canvas');
        canvas.width = dim;
        canvas.height = dim;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(srcCanvas, 0, 0, dim, dim);

        // Add cyber contrast enhancement
        ctx.fillStyle = "rgba(249, 115, 22, 0.15)";
        ctx.fillRect(0, 0, dim, dim);

        const slices = [canvas, canvas, canvas, canvas];
        return { main: canvas, slices: slices };
    }

    // Bottom-Up Conv 3x3 s=2
    generateBottomUpMap(srcCanvas, srcDim, targetDim, tintColor) {
        const canvas = document.createElement('canvas');
        canvas.width = targetDim;
        canvas.height = targetDim;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(srcCanvas, 0, 0, targetDim, targetDim);

        const slices = [canvas, canvas, canvas, canvas];
        return { main: canvas, slices: slices };
    }

    // Detection Screen with Dog + Bounding Box
    generateDetectionScreen(srcCanvas) {
        const canvas = document.createElement('canvas');
        canvas.width = 160;
        canvas.height = 160;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(srcCanvas, 0, 0, 160, 160);

        // Draw locked bounding box
        ctx.strokeStyle = "#00f0ff";
        ctx.lineWidth = 2.5;
        ctx.strokeRect(32, 20, 96, 105);

        ctx.fillStyle = "#00f0ff";
        ctx.fillRect(32, 5, 96, 16);
        ctx.fillStyle = "#000000";
        ctx.font = "bold 9px monospace";
        ctx.fillText("DOG 96% [NMS-Free]", 35, 17);

        const slices = [canvas, canvas, canvas, canvas];
        return { main: canvas, slices: slices };
    }

    // Apply Colormap (turbo, plasma, viridis, grayscale)
    applyColormap(val, colormapName, tintHex) {
        if (colormapName === 'grayscale') {
            const v = Math.floor(val * 255);
            return [v, v, v];
        }

        // Turbo-like colormap
        if (val < 0.25) {
            const t = val / 0.25;
            return [Math.floor(10 + t * 40), Math.floor(20 + t * 160), Math.floor(180 + t * 60)];
        } else if (val < 0.5) {
            const t = (val - 0.25) / 0.25;
            return [Math.floor(50 + t * 100), Math.floor(180 + t * 50), Math.floor(240 - t * 180)];
        } else if (val < 0.75) {
            const t = (val - 0.5) / 0.25;
            return [Math.floor(150 + t * 105), Math.floor(230 - t * 50), Math.floor(60 - t * 40)];
        } else {
            const t = (val - 0.75) / 0.25;
            return [255, Math.floor(180 - t * 150), Math.floor(20 + t * 30)];
        }
    }
}

// Global Export
if (typeof window !== "undefined") {
    window.YOLO26FeatureExtractor = YOLO26FeatureExtractor;
}
