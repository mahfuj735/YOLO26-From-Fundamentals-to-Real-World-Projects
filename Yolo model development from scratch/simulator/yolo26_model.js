/**
 * YOLO26 Official Model Specification & Architectural Metadata
 * Directly sourced from Ultralytics YOLO26 (ultralytics/cfg/models/26/yolo26.yaml)
 * and the YOLO26 Research Paper (arXiv:2606.03748).
 */

const YOLO26_CONFIG = {
    name: "YOLO2026 Architecture Simulation",
    version: "2026.1 Official Release",
    paper: "arXiv:2606.03748",
    keyInnovations: [
        "DFL-Free Continuous Bounding Box Regression (reg_max=1)",
        "Native End-to-End NMS-Free Inference (one-to-one head)",
        "C2PSA Position-Sensitive Self-Attention Backbone Integration",
        "ProgLoss & STAL (Small-Target-Aware Label Assignment)",
        "MuSGD Hybrid Optimizer (Muon + SGD)"
    ],
    scales: {
        'n': { 
            name: "YOLO26n",
            title: "Nano",
            depth: 0.50, 
            width: 0.25, 
            max_ch: 1024, 
            params: "2.57M", 
            flops: "6.1 GFLOPs", 
            t4_latency: "1.7ms",
            fps: "588 FPS",
            map: "39.5%",
            cube_depth: 24,
            channels: { p1: 64, p2: 128, p3: 256, p4: 512, p5: 1024 },
            bottlenecks: "1x Units (Fastest)",
            bestUse: "Raspberry Pi, Drones, Microcontrollers (ESP32), Ultra-fast Edge IoT"
        },
        's': { 
            name: "YOLO26s",
            title: "Small",
            depth: 0.50, 
            width: 0.50, 
            max_ch: 1024, 
            params: "10.01M", 
            flops: "22.8 GFLOPs", 
            t4_latency: "2.4ms",
            fps: "416 FPS",
            map: "46.2%",
            cube_depth: 36,
            channels: { p1: 128, p2: 256, p3: 512, p4: 1024, p5: 1024 },
            bottlenecks: "1x-2x Units",
            bestUse: "Mobile Apps (iOS CoreML / Android NPU), Robotics, Bodycams"
        },
        'm': { 
            name: "YOLO26m",
            title: "Medium",
            depth: 0.50, 
            width: 1.00, 
            max_ch: 512,  
            params: "21.90M", 
            flops: "75.4 GFLOPs", 
            t4_latency: "5.1ms",
            fps: "196 FPS",
            map: "51.8%",
            cube_depth: 48,
            channels: { p1: 128, p2: 256, p3: 512, p4: 512, p5: 512 },
            bottlenecks: "2x Units (Balanced)",
            bestUse: "Autonomous Driving Perception, Smart Traffic, Surveillance Servers"
        },
        'l': { 
            name: "YOLO26l",
            title: "Large",
            depth: 1.00, 
            width: 1.00, 
            max_ch: 512,  
            params: "26.30M", 
            flops: "93.8 GFLOPs", 
            t4_latency: "7.9ms",
            fps: "126 FPS",
            map: "53.9%",
            cube_depth: 60,
            channels: { p1: 128, p2: 256, p3: 512, p4: 512, p5: 512 },
            bottlenecks: "3x Units (Deep Features)",
            bestUse: "Industrial Defect Inspection, Medical Imaging, High-Precision QA"
        },
        'x': { 
            name: "YOLO26x",
            title: "X-Large",
            depth: 1.00, 
            width: 1.50, 
            max_ch: 512,  
            params: "58.99M", 
            flops: "209.5 GFLOPs", 
            t4_latency: "11.8ms",
            fps: "85 FPS",
            map: "55.4%",
            cube_depth: 74,
            channels: { p1: 192, p2: 384, p3: 768, p4: 768, p5: 768 },
            bottlenecks: "4x Units (Maximum Capacity)",
            bestUse: "Satellite & DOTA Aerial Mapping, Dense Crowd Counting, Maximum Accuracy"
        }
    },
    defaultInputSize: 640,
    classes: 80
};

// Official 23-Layer Architectural Pipeline (YOLO26n baseline)
const YOLO26_LAYERS = [
    // ==========================================
    // BACKBONE (Layers 0 - 10)
    // ==========================================
    {
        id: 0,
        stage: "Backbone",
        name: "Conv P1/2 (Stem)",
        type: "Conv",
        args: [64, 3, 2], // out_channels, kernel, stride
        from: -1,
        inShape: [3, 640, 640],
        outShape: [64, 320, 320],
        stride: 2,
        purposeEn: "Initial spatial downsampling & low-level visual feature extraction (edges, colors, gradients).",
        formula: "Y = SiLU(BatchNorm2d(Conv2d(X, W, k=3, s=2)))",
        color: "#38bdf8",
        canDeepDive: false
    },
    {
        id: 1,
        stage: "Backbone",
        name: "Conv P2/4",
        type: "Conv",
        args: [128, 3, 2],
        from: -1,
        inShape: [64, 320, 320],
        outShape: [128, 160, 160],
        stride: 4,
        purposeEn: "Further spatial downsampling with channel doubling to prepare tensor for CSP blocks.",
        formula: "Y = SiLU(BatchNorm2d(Conv2d(X, W, k=3, s=2)))",
        color: "#38bdf8",
        canDeepDive: false
    },
    {
        id: 2,
        stage: "Backbone",
        name: "C3k2 Block 1",
        type: "C3k2",
        args: [256, false, 0.25],
        from: -1,
        inShape: [128, 160, 160],
        outShape: [128, 160, 160],
        stride: 4,
        purposeEn: "Cross-Stage Partial block with dual-kernel bottlenecks. Splits channels to learn complex representations while saving compute.",
        formula: "Y = Conv_{1x1}([Bottleneck_n(Split_1(X)), Split_2(X)])",
        color: "#818cf8",
        canDeepDive: true,
        diveTarget: "c3k2"
    },
    {
        id: 3,
        stage: "Backbone",
        name: "Conv P3/8",
        type: "Conv",
        args: [256, 3, 2],
        from: -1,
        inShape: [128, 160, 160],
        outShape: [256, 80, 80],
        stride: 8,
        purposeEn: "Downsamples to 80x80 grid. This spatial scale is optimal for detecting small objects (tiny pedestrians, distant cars).",
        formula: "Y = SiLU(BN(Conv(X, k=3, s=2)))",
        color: "#38bdf8",
        canDeepDive: false
    },
    {
        id: 4,
        stage: "Backbone",
        name: "C3k2 Block 2 (Backbone P3 Source)",
        type: "C3k2",
        args: [512, false, 0.25],
        from: -1,
        inShape: [256, 80, 80],
        outShape: [256, 80, 80],
        stride: 8,
        purposeEn: "Rich representation of fine spatial details. Saved as Backbone P4 skip-connection reference for later Neck fusion.",
        formula: "Y = C3k2(X, n=2, shortcut=True)",
        color: "#818cf8",
        canDeepDive: true,
        diveTarget: "c3k2"
    },
    {
        id: 5,
        stage: "Backbone",
        name: "Conv P4/16",
        type: "Conv",
        args: [512, 3, 2],
        from: -1,
        inShape: [256, 80, 80],
        outShape: [512, 40, 40],
        stride: 16,
        purposeEn: "Downsamples to 40x40 grid. Ideal scale for medium-sized objects in the scene.",
        formula: "Y = SiLU(BN(Conv(X, k=3, s=2)))",
        color: "#38bdf8",
        canDeepDive: false
    },
    {
        id: 6,
        stage: "Backbone",
        name: "C3k2 Block 3 (Backbone P4 Source)",
        type: "C3k2",
        args: [512, true],
        from: -1,
        inShape: [512, 40, 40],
        outShape: [512, 40, 40],
        stride: 16,
        purposeEn: "Extracts balanced structural and semantic patterns. Also saved for skip-connection to Neck Layer 12.",
        formula: "Y = C3k2(X, n=2, c3k=True)",
        color: "#818cf8",
        canDeepDive: true,
        diveTarget: "c3k2"
    },
    {
        id: 7,
        stage: "Backbone",
        name: "Conv P5/32",
        type: "Conv",
        args: [1024, 3, 2],
        from: -1,
        inShape: [512, 40, 40],
        outShape: [1024, 20, 20],
        stride: 32,
        purposeEn: "Deepest spatial downsampling (20x20) with maximum channel depth (1024) for high-level scene semantics.",
        formula: "Y = SiLU(BN(Conv(X, k=3, s=2)))",
        color: "#38bdf8",
        canDeepDive: false
    },
    {
        id: 8,
        stage: "Backbone",
        name: "C3k2 Block 4",
        type: "C3k2",
        args: [1024, true],
        from: -1,
        inShape: [1024, 20, 20],
        outShape: [1024, 20, 20],
        stride: 32,
        purposeEn: "Refines deep 1024-channel semantic representations before spatial pooling and attention.",
        formula: "Y = C3k2(X, n=2, c3k=True)",
        color: "#818cf8",
        canDeepDive: true,
        diveTarget: "c3k2"
    },
    {
        id: 9,
        stage: "Backbone",
        name: "SPPF (Spatial Pyramid Pooling Fast)",
        type: "SPPF",
        args: [1024, 5, 3, true],
        from: -1,
        inShape: [1024, 20, 20],
        outShape: [1024, 20, 20],
        stride: 32,
        purposeEn: "Aggregates multi-scale receptive field context via consecutive 5x5 max-pooling operations without losing resolution.",
        formula: "Y = Conv_{1x1}([X, MaxPool(X), MaxPool^2(X), MaxPool^3(X)])",
        color: "#f59e0b",
        canDeepDive: true,
        diveTarget: "sppf"
    },
    {
        id: 10,
        stage: "Backbone",
        name: "C2PSA (Position-Sensitive Attention)",
        type: "C2PSA",
        args: [1024],
        from: -1,
        inShape: [1024, 20, 20],
        outShape: [1024, 20, 20],
        stride: 32,
        purposeEn: "Crown of the backbone. Employs Multi-Head Self-Attention over spatial positions to model long-range dependencies.",
        formula: "Attn = Softmax(Q K^T / \\sqrt{d}) V \\implies Y = X + Proj(Attn) + FFN(X)",
        color: "#ec4899",
        canDeepDive: true,
        diveTarget: "c2psa"
    },

    // ==========================================
    // NECK (Layers 11 - 22: FPN + PAN)
    // ==========================================
    {
        id: 11,
        stage: "Neck (Top-Down)",
        name: "Upsample 2x (P5 -> P4)",
        type: "Upsample",
        args: [null, 2, "nearest"],
        from: -1,
        inShape: [1024, 20, 20],
        outShape: [1024, 40, 40],
        stride: 16,
        purposeEn: "Expands deep semantic features from 20x20 to 40x40 via nearest-neighbor interpolation.",
        formula: "Y(2i, 2j) = X(i, j)",
        color: "#10b981",
        canDeepDive: false
    },
    {
        id: 12,
        stage: "Neck (Top-Down)",
        name: "Concat [P5_Up, Backbone P4]",
        type: "Concat",
        args: [1],
        from: [-1, 6],
        inShape: ["1024@40x40", "512@40x40"],
        outShape: [1536, 40, 40],
        stride: 16,
        purposeEn: "Merges abstract semantic context (from P5) with fine structural details (from Backbone P4 layer 6).",
        formula: "Y = [X_{upsampled}, X_{backbone\\_P4}]",
        color: "#06b6d4",
        canDeepDive: false
    },
    {
        id: 13,
        stage: "Neck (Top-Down)",
        name: "C3k2 Block (Neck P4)",
        type: "C3k2",
        args: [512, true],
        from: -1,
        inShape: [1536, 40, 40],
        outShape: [512, 40, 40],
        stride: 16,
        purposeEn: "Fuses the 1536 concatenated channels down to 512 refined hybrid features.",
        formula: "Y = C3k2(Concat([P5_{up}, P4_{backbone}]))",
        color: "#818cf8",
        canDeepDive: true,
        diveTarget: "c3k2"
    },
    {
        id: 14,
        stage: "Neck (Top-Down)",
        name: "Upsample 2x (P4 -> P3)",
        type: "Upsample",
        args: [null, 2, "nearest"],
        from: -1,
        inShape: [512, 40, 40],
        outShape: [512, 80, 80],
        stride: 8,
        purposeEn: "Transfers high-level context down to the fine 80x80 grid for small-object sensitivity.",
        formula: "Y(2i, 2j) = X(i, j)",
        color: "#10b981",
        canDeepDive: false
    },
    {
        id: 15,
        stage: "Neck (Top-Down)",
        name: "Concat [P4_Up, Backbone P3]",
        type: "Concat",
        args: [1],
        from: [-1, 4],
        inShape: ["512@80x80", "256@80x80"],
        outShape: [768, 80, 80],
        stride: 8,
        purposeEn: "Combines semantic guidance with sharp localized features from Backbone P3 (layer 4).",
        formula: "Y = [X_{upsampled\\_P4}, X_{backbone\\_P3}]",
        color: "#06b6d4",
        canDeepDive: false
    },
    {
        id: 16,
        stage: "Neck Output",
        name: "C3k2 Output (P3/8 Small)",
        type: "C3k2",
        args: [256, true],
        from: -1,
        inShape: [768, 80, 80],
        outShape: [256, 80, 80],
        stride: 8,
        purposeEn: "FINAL SMALL-OBJECT FEATURE MAP! Directly fed to Detect Head for detecting tiny objects.",
        formula: "P3_{out} = C3k2([P4_{up}, P3_{backbone}]) \\implies \\text{Detect Branch 1}",
        color: "#22c55e",
        canDeepDive: true,
        diveTarget: "c3k2"
    },
    {
        id: 17,
        stage: "Neck (Bottom-Up)",
        name: "Conv Downsample (P3 -> P4)",
        type: "Conv",
        args: [256, 3, 2],
        from: -1,
        inShape: [256, 80, 80],
        outShape: [256, 40, 40],
        stride: 16,
        purposeEn: "Bottom-Up PAN starts: downsamples small-feature knowledge to propagate crisp localization upwards.",
        formula: "Y = SiLU(BN(Conv(P3_{out}, k=3, s=2)))",
        color: "#38bdf8",
        canDeepDive: false
    },
    {
        id: 18,
        stage: "Neck (Bottom-Up)",
        name: "Concat [P3_Down, Neck P4]",
        type: "Concat",
        args: [1],
        from: [-1, 13],
        inShape: ["256@40x40", "512@40x40"],
        outShape: [768, 40, 40],
        stride: 16,
        purposeEn: "Merges bottom-up spatial edge information with top-down semantic information at P4 level.",
        formula: "Y = [X_{downsampled\\_P3}, X_{neck\\_P4}]",
        color: "#06b6d4",
        canDeepDive: false
    },
    {
        id: 19,
        stage: "Neck Output",
        name: "C3k2 Output (P4/16 Medium)",
        type: "C3k2",
        args: [512, true],
        from: -1,
        inShape: [768, 40, 40],
        outShape: [512, 40, 40],
        stride: 16,
        purposeEn: "FINAL MEDIUM-OBJECT FEATURE MAP! Directly fed to Detect Head for detecting mid-sized objects.",
        formula: "P4_{out} = C3k2([P3_{down}, P4_{neck}]) \\implies \\text{Detect Branch 2}",
        color: "#22c55e",
        canDeepDive: true,
        diveTarget: "c3k2"
    },
    {
        id: 20,
        stage: "Neck (Bottom-Up)",
        name: "Conv Downsample (P4 -> P5)",
        type: "Conv",
        args: [512, 3, 2],
        from: -1,
        inShape: [512, 40, 40],
        outShape: [512, 20, 20],
        stride: 32,
        purposeEn: "Downsamples medium features from 40x40 to 20x20 to enrich the largest scale.",
        formula: "Y = SiLU(BN(Conv(P4_{out}, k=3, s=2)))",
        color: "#38bdf8",
        canDeepDive: false
    },
    {
        id: 21,
        stage: "Neck (Bottom-Up)",
        name: "Concat [P4_Down, C2PSA P5]",
        type: "Concat",
        args: [1],
        from: [-1, 10],
        inShape: ["512@20x20", "1024@20x20"],
        outShape: [1536, 20, 20],
        stride: 32,
        purposeEn: "Merges the highest-level Attention-enhanced representations (Layer 10) with bottom-up details.",
        formula: "Y = [X_{downsampled\\_P4}, X_{C2PSA}]",
        color: "#06b6d4",
        canDeepDive: false
    },
    {
        id: 22,
        stage: "Neck Output",
        name: "C3k2 Output (P5/32 Large)",
        type: "C3k2",
        args: [1024, true, 0.5, true],
        from: -1,
        inShape: [1536, 20, 20],
        outShape: [1024, 20, 20],
        stride: 32,
        purposeEn: "FINAL LARGE-OBJECT FEATURE MAP! Directly fed to Detect Head for detecting large foreground objects.",
        formula: "P5_{out} = C3k2([P4_{down}, P5_{C2PSA}]) \\implies \\text{Detect Branch 3}",
        color: "#22c55e",
        canDeepDive: true,
        diveTarget: "c3k2"
    },

    // ==========================================
    // DETECT HEAD (Layer 23)
    // ==========================================
    {
        id: 23,
        stage: "Detect Head",
        name: "Detect Head (DFL-Free & NMS-Free)",
        type: "Detect",
        args: [80], // nc: 80
        from: [16, 19, 22],
        inShape: ["P3: 256@80x80", "P4: 512@40x40", "P5: 1024@20x20"],
        outShape: "Boxes: [B, N, 4], Classes: [B, N, 80]",
        stride: [8, 16, 32],
        purposeEn: "REVOLUTIONARY DFL-FREE & NMS-FREE DETECTION! Decoupled branches directly regress (x, y, w, h) without 16-bin distributions, and One-to-One Hungarian matching delivers instant detections without NMS latency.",
        formula: "\\text{Box}_{xy} = \\text{Grid}_{xy} + \\Delta xy \\times \\text{stride}, \\quad \\text{Box}_{wh} = \\exp(\\Delta wh) \\times \\text{stride}",
        color: "#ef4444",
        canDeepDive: true,
        diveTarget: "head"
    }
];

// Helper to dynamically calculate layer shapes based on model scale
function getScaledLayerShapes(layer, scaleKey) {
    const scale = YOLO26_CONFIG.scales[scaleKey] || YOLO26_CONFIG.scales['n'];
    if (layer.id === 23) {
        const ch = scale.channels;
        return {
            inShape: [`P3: ${ch.p3}@80x80`, `P4: ${ch.p4}@40x40`, `P5: ${ch.p5}@20x20`],
            outShape: "Boxes: [B, N, 4], Classes: [B, N, 80]"
        };
    }

    if (!Array.isArray(layer.outShape)) {
        return { inShape: layer.inShape, outShape: layer.outShape };
    }

    const mult = scale.width / 0.25; // Relative to Nano baseline (width: 0.25)
    let inC = Array.isArray(layer.inShape) ? layer.inShape[0] : 3;
    let outC = layer.outShape[0];

    if (inC > 3) {
        inC = Math.max(16, Math.min(scale.max_ch || 1024, Math.round((inC * mult) / 8) * 8));
    }
    outC = Math.max(16, Math.min(scale.max_ch || 1024, Math.round((outC * mult) / 8) * 8));

    const inShape = Array.isArray(layer.inShape) ? [inC, layer.inShape[1], layer.inShape[2]] : layer.inShape;
    const outShape = [outC, layer.outShape[1], layer.outShape[2]];

    return { inShape, outShape };
}

// Export to global scope
if (typeof window !== "undefined") {
    window.YOLO26_CONFIG = YOLO26_CONFIG;
    window.YOLO26_LAYERS = YOLO26_LAYERS;
    window.getScaledLayerShapes = getScaledLayerShapes;
}
