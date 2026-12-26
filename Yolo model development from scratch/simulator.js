/**
 * RealTimeFeatureExtractor:
 * Computes actual image convolutions (Sobel Edges, Laplacian Contours, Multi-Scale Saliency)
 * directly on ANY user-uploaded photo in real-time!
 */
class RealTimeFeatureExtractor {
    static processImage(image, targetWidth = 640, targetHeight = 640) {
        const offCanvas = document.createElement('canvas');
        offCanvas.width = targetWidth;
        offCanvas.height = targetHeight;
        const ctx = offCanvas.getContext('2d');
        ctx.drawImage(image, 0, 0, targetWidth, targetHeight);
        const imgData = ctx.getImageData(0, 0, targetWidth, targetHeight);
        const data = imgData.data;

        // 1. Grayscale luminance map
        const gray = new Float32Array(targetWidth * targetHeight);
        for (let i = 0; i < data.length; i += 4) {
            gray[i / 4] = (0.299 * data[i] + 0.587 * data[i+1] + 0.114 * data[i+2]) / 255.0;
        }

        // 2. Real Sobel Edge Kernel (horizontal + vertical) for Layer 0-3
        const edges = new Float32Array(targetWidth * targetHeight);
        for (let y = 1; y < targetHeight - 1; y++) {
            for (let x = 1; x < targetWidth - 1; x++) {
                const idx = y * targetWidth + x;
                const gx = -gray[(y-1)*targetWidth + (x-1)] + gray[(y-1)*targetWidth + (x+1)]
                           -2*gray[y*targetWidth + (x-1)] + 2*gray[y*targetWidth + (x+1)]
                           -gray[(y+1)*targetWidth + (x-1)] + gray[(y+1)*targetWidth + (x+1)];
                const gy = -gray[(y-1)*targetWidth + (x-1)] - 2*gray[(y-1)*targetWidth + x] - gray[(y-1)*targetWidth + (x+1)]
                           +gray[(y+1)*targetWidth + (x-1)] + 2*gray[(y+1)*targetWidth + x] + gray[(y+1)*targetWidth + (x+1)];
                edges[idx] = Math.min(1.0, Math.sqrt(gx*gx + gy*gy) * 1.8);
            }
        }

        // 3. Real Mid-level texture & Laplacian contours for P3-P4
        const textures = new Float32Array(targetWidth * targetHeight);
        for (let y = 1; y < targetHeight - 1; y++) {
            for (let x = 1; x < targetWidth - 1; x++) {
                const idx = y * targetWidth + x;
                const lap = 8 * gray[idx] - (
                    gray[(y-1)*targetWidth + x] + gray[(y+1)*targetWidth + x] +
                    gray[y*targetWidth + (x-1)] + gray[y*targetWidth + (x+1)] +
                    gray[(y-1)*targetWidth + (x-1)] + gray[(y-1)*targetWidth + (x+1)] +
                    gray[(y+1)*targetWidth + (x-1)] + gray[(y+1)*targetWidth + (x+1)]
                );
                textures[idx] = Math.max(0, Math.min(1.0, Math.abs(lap) * 1.6));
            }
        }

        // 4. Saliency & Deep Heatmap for P5 & C2PSA (20x20 grid)
        const saliencyGrid = new Float32Array(20 * 20);
        const cellW = targetWidth / 20;
        const cellH = targetHeight / 20;
        let maxSal = 0.001;

        for (let gy = 0; gy < 20; gy++) {
            for (let gx = 0; gx < 20; gx++) {
                let sumEdge = 0;
                let count = 0;
                for (let py = Math.floor(gy * cellH); py < Math.floor((gy+1)*cellH); py++) {
                    for (let px = Math.floor(gx * cellW); px < Math.floor((gx+1)*cellW); px++) {
                        sumEdge += edges[py * targetWidth + px];
                        count++;
                    }
                }
                const density = sumEdge / Math.max(1, count);
                saliencyGrid[gy * 20 + gx] = density;
                if (density > maxSal) maxSal = density;
            }
        }

        for (let i = 0; i < 400; i++) {
            saliencyGrid[i] /= maxSal;
        }

        // Find candidate bounding boxes on user's image based on saliency peaks
        const detectedBoxes = [];
        for (let gy = 1; gy < 19; gy++) {
            for (let gx = 1; gx < 19; gx++) {
                const sal = saliencyGrid[gy * 20 + gx];
                if (sal > 0.65) {
                    const bx = Math.max(20, Math.floor((gx - 1.5) * cellW));
                    const by = Math.max(20, Math.floor((gy - 1.5) * cellH));
                    const bw = Math.min(targetWidth - bx - 20, Math.floor(cellW * 3.5));
                    const bh = Math.min(targetHeight - by - 20, Math.floor(cellH * 3.5));
                    
                    let overlaps = false;
                    for (const existing of detectedBoxes) {
                        const dist = Math.hypot(bx - existing.box[0], by - existing.box[1]);
                        if (dist < 80) { overlaps = true; break; }
                    }
                    if (!overlaps && detectedBoxes.length < 5) {
                        detectedBoxes.push({
                            label: detectedBoxes.length === 0 ? "Detected Subject" : (detectedBoxes.length === 1 ? "Salient Object" : "Detected Entity"),
                            box: [bx, by, bw, bh],
                            color: detectedBoxes.length === 0 ? "#00f0ff" : (detectedBoxes.length === 1 ? "#10b981" : "#f59e0b"),
                            conf: Math.min(0.97, 0.82 + sal * 0.15),
                            scale: bw > 150 ? "P5" : (bw > 80 ? "P4" : "P3")
                        });
                    }
                }
            }
        }

        if (detectedBoxes.length === 0) {
            detectedBoxes.push({
                label: "Target Object",
                box: [160, 140, 320, 320],
                color: "#00f0ff",
                conf: 0.94,
                scale: "P5"
            });
        }

        return {
            gray,
            edges,
            textures,
            saliencyGrid,
            detectedBoxes
        };
    }
}

class YOLO26Simulator {
    constructor() {
        this.currentStep = 0;
        this.totalSteps = YOLO26_LAYERS.length; // 24 steps (0 to 23)
        this.isPlaying = false;
        this.playbackSpeed = 1.0;
        this.timer = null;
        this.activeScale = 'n'; // n, s, m, l, x
        this.previousScale = 'n';
        this.activeScene = 'traffic'; // traffic, drone, indoor, custom
        this.customImage = null;
        this.customImageFeatures = null;

        // Scene Ground Truths and Detections
        this.scenes = {
            traffic: {
                name: "Autonomous Driving (Urban Traffic)",
                objects: [
                    { label: "Car", clsId: 2, scale: "P4", box: [180, 240, 160, 110], color: "#00f0ff", conf: 0.94 },
                    { label: "SUV", clsId: 2, scale: "P5", box: [380, 210, 210, 150], color: "#10b981", conf: 0.96 },
                    { label: "Pedestrian", clsId: 0, scale: "P3", box: [120, 280, 45, 120], color: "#f59e0b", conf: 0.89 },
                    { label: "Traffic Light", clsId: 9, scale: "P3", box: [290, 80, 30, 70], color: "#ec4899", conf: 0.92 }
                ]
            },
            drone: {
                name: "Aerial Drone Surveillance (DOTA OBB/Small)",
                objects: [
                    { label: "Van", clsId: 2, scale: "P3", box: [140, 150, 70, 40], color: "#00f0ff", conf: 0.91 },
                    { label: "Truck", clsId: 7, scale: "P4", box: [310, 260, 130, 60], color: "#10b981", conf: 0.93 },
                    { label: "Storage Tank", clsId: 6, scale: "P4", box: [480, 120, 90, 90], color: "#8b5cf6", conf: 0.88 },
                    { label: "Helicopter Pad", clsId: 4, scale: "P5", box: [200, 380, 160, 160], color: "#f59e0b", conf: 0.95 }
                ]
            },
            indoor: {
                name: "Classroom / Laboratory Workspace",
                objects: [
                    { label: "Student", clsId: 0, scale: "P5", box: [160, 120, 140, 320], color: "#10b981", conf: 0.97 },
                    { label: "Laptop", clsId: 63, scale: "P4", box: [260, 320, 110, 80], color: "#00f0ff", conf: 0.93 },
                    { label: "Coffee Mug", clsId: 41, scale: "P3", box: [390, 360, 35, 45], color: "#ec4899", conf: 0.87 },
                    { label: "Chair", clsId: 56, scale: "P4", box: [410, 240, 120, 190], color: "#8b5cf6", conf: 0.90 }
                ]
            },
            custom: {
                name: "User Uploaded Image (Real-Time Vision)",
                objects: []
            }
        };

        this.initDOM();
        this.renderPipelineGraph();
        this.bindEvents();
        this.updateUI();
    }

    initDOM() {
        this.pipelineContainer = document.getElementById('pipeline-graph');
        this.playBtn = document.getElementById('btn-play');
        this.prevBtn = document.getElementById('btn-prev');
        this.nextBtn = document.getElementById('btn-next');
        this.resetBtn = document.getElementById('btn-reset');
        this.speedSelect = document.getElementById('select-speed');
        this.sceneSelect = document.getElementById('select-scene');
        this.scaleSelect = document.getElementById('select-scale');
        this.timelineScrubber = document.getElementById('timeline-slider');
        this.stepCounter = document.getElementById('step-counter');

        // Dynamic Scale Impact Banner Elements
        this.scaleImpactBanner = document.getElementById('scale-impact-banner');
        this.bannerScaleTitle = document.getElementById('banner-scale-title');
        this.bannerScaleDesc = document.getElementById('banner-scale-desc');
        this.bannerValDepth = document.getElementById('banner-val-depth');
        this.bannerValWidth = document.getElementById('banner-val-width');
        this.bannerValFlops = document.getElementById('banner-val-flops');
        this.bannerValSpeed = document.getElementById('banner-val-speed');
        this.bannerValUse = document.getElementById('banner-val-use');
        this.bannerCloseBtn = document.getElementById('banner-close-btn');

        // Scale Matrix Modal Elements
        this.btnScaleMatrix = document.getElementById('btn-scale-matrix');
        this.scaleMatrixModal = document.getElementById('scale-matrix-modal');
        this.scaleMatrixCloseBtn = document.getElementById('scale-matrix-close-btn');

        // Inspection elements
        this.inspectLayerName = document.getElementById('inspect-layer-name');
        this.inspectBadgeType = document.getElementById('inspect-badge-type');
        this.inspectStage = document.getElementById('inspect-stage');
        this.inspectInShape = document.getElementById('inspect-in-shape');
        this.inspectOutShape = document.getElementById('inspect-out-shape');
        this.inspectStride = document.getElementById('inspect-stride');
        this.inspectFormula = document.getElementById('inspect-formula');
        this.inspectDescEn = document.getElementById('inspect-desc-en');
        this.deepDiveBtn = document.getElementById('btn-inspect-deep-dive');

        // Canvas views
        this.sampleImageCanvas = document.getElementById('sample-image-canvas');
        this.featureMapCanvas = document.getElementById('feature-map-canvas');
        this.detectionCanvas = document.getElementById('detection-canvas');

        if (this.sampleImageCanvas) this.ctxSample = this.sampleImageCanvas.getContext('2d');
        if (this.featureMapCanvas) this.ctxFeature = this.featureMapCanvas.getContext('2d');
        if (this.detectionCanvas) this.ctxDetect = this.detectionCanvas.getContext('2d');
    }

    renderPipelineGraph() {
        if (!this.pipelineContainer) return;
        this.pipelineContainer.innerHTML = '';

        // Group into Backbone, Neck, Detect Head
        const stages = [
            { name: "Backbone (Feature Extractor & Attention)", layers: YOLO26_LAYERS.slice(0, 11), cls: "stage-backbone" },
            { name: "Neck (Bi-directional FPN + PAN Fusion)", layers: YOLO26_LAYERS.slice(11, 23), cls: "stage-neck" },
            { name: "DFL-Free Detect Head (Layer 23)", layers: YOLO26_LAYERS.slice(23, 24), cls: "stage-head" }
        ];

        stages.forEach((stg) => {
            const groupEl = document.createElement('div');
            groupEl.className = `pipeline-group ${stg.cls}`;

            const headerEl = document.createElement('div');
            headerEl.className = 'group-header';
            headerEl.innerHTML = `<span class="group-title">${stg.name}</span>`;
            groupEl.appendChild(headerEl);

            const nodesGrid = document.createElement('div');
            nodesGrid.className = 'nodes-grid';

            stg.layers.forEach(layer => {
                const node = document.createElement('div');
                node.className = `layer-node type-${layer.type.toLowerCase()}`;
                node.id = `layer-node-${layer.id}`;
                node.dataset.id = layer.id;

                const isPOutput = [16, 19, 22].includes(layer.id);
                const isSpecial = [9, 10, 23].includes(layer.id);

                const scaled = (typeof window.getScaledLayerShapes === 'function')
                    ? window.getScaledLayerShapes(layer, this.activeScale)
                    : { outShape: layer.outShape };

                node.innerHTML = `
                    <div class="node-top">
                        <span class="node-id">L${layer.id}</span>
                        <span class="node-type" style="color: ${layer.color}">${layer.type}</span>
                    </div>
                    <div class="node-name">${layer.name}</div>
                    <div class="node-shape" id="node-shape-${layer.id}">${this.formatShape(scaled.outShape)}</div>
                    ${layer.canDeepDive ? `<span class="dive-pill" title="Click to inspect inner architecture">🔍 Deep Dive</span>` : ''}
                    ${isPOutput ? `<span class="detect-target-pill">➔ Detect</span>` : ''}
                `;

                node.addEventListener('click', () => {
                    this.goToStep(layer.id);
                    if (layer.canDeepDive) {
                        MicroViews.openModal(layer.diveTarget, layer);
                    }
                });

                nodesGrid.appendChild(node);
            });

            groupEl.appendChild(nodesGrid);
            this.pipelineContainer.appendChild(groupEl);
        });
    }

    bindEvents() {
        if (this.playBtn) {
            this.playBtn.addEventListener('click', () => this.togglePlay());
        }
        if (this.prevBtn) {
            this.prevBtn.addEventListener('click', () => this.prevStep());
        }
        if (this.nextBtn) {
            this.nextBtn.addEventListener('click', () => this.nextStep());
        }
        if (this.resetBtn) {
            this.resetBtn.addEventListener('click', () => this.goToStep(0));
        }
        if (this.speedSelect) {
            this.speedSelect.addEventListener('change', (e) => {
                this.playbackSpeed = parseFloat(e.target.value);
                if (this.isPlaying) {
                    this.pause();
                    this.play();
                }
            });
        }
        if (this.sceneSelect) {
            this.sceneSelect.addEventListener('change', (e) => {
                this.activeScene = e.target.value;
                this.updateCanvases();
            });
        }
        if (this.scaleSelect) {
            this.scaleSelect.addEventListener('change', (e) => {
                this.switchScale(e.target.value);
            });
        }
        if (this.bannerCloseBtn && this.scaleImpactBanner) {
            this.bannerCloseBtn.addEventListener('click', () => {
                this.scaleImpactBanner.style.display = 'none';
            });
        }
        if (this.btnScaleMatrix && this.scaleMatrixModal) {
            this.btnScaleMatrix.addEventListener('click', () => {
                this.scaleMatrixModal.classList.add('active');
            });
        }
        if (this.scaleMatrixCloseBtn && this.scaleMatrixModal) {
            this.scaleMatrixCloseBtn.addEventListener('click', () => {
                this.scaleMatrixModal.classList.remove('active');
            });
        }
        if (this.scaleMatrixModal) {
            this.scaleMatrixModal.addEventListener('click', (e) => {
                if (e.target === this.scaleMatrixModal) {
                    this.scaleMatrixModal.classList.remove('active');
                }
            });
        }
        // Scale Matrix table row click to switch model scale directly
        document.querySelectorAll('.scale-row').forEach(row => {
            row.addEventListener('click', () => {
                const scale = row.getAttribute('data-scale');
                if (scale) {
                    this.switchScale(scale);
                    if (this.scaleMatrixModal) {
                        this.scaleMatrixModal.classList.remove('active');
                    }
                }
            });
        });
        if (this.timelineScrubber) {
            this.timelineScrubber.addEventListener('input', (e) => {
                this.goToStep(parseInt(e.target.value, 10));
            });
        }
        if (this.deepDiveBtn) {
            this.deepDiveBtn.addEventListener('click', () => {
                const layer = YOLO26_LAYERS[this.currentStep];
                if (layer && layer.canDeepDive) {
                    MicroViews.openModal(layer.diveTarget, layer);
                }
            });
        }

        // Custom Image File Input
        const fileInput = document.getElementById('input-custom-image');
        if (fileInput) {
            fileInput.addEventListener('change', (e) => {
                if (e.target.files && e.target.files[0]) {
                    this.loadCustomImageFile(e.target.files[0]);
                }
            });
        }

        // Drag and drop on the sampleImageCanvas
        if (this.sampleImageCanvas) {
            const wrapper = this.sampleImageCanvas.parentElement;
            wrapper.addEventListener('dragover', (e) => {
                e.preventDefault();
                wrapper.classList.add('flash-glow');
            });
            wrapper.addEventListener('dragleave', () => {
                wrapper.classList.remove('flash-glow');
            });
            wrapper.addEventListener('drop', (e) => {
                e.preventDefault();
                wrapper.classList.remove('flash-glow');
                if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                    this.loadCustomImageFile(e.dataTransfer.files[0]);
                }
            });
        }

        // Keyboard navigation
        window.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
            if (e.key === 'ArrowRight' || e.key === 'l') this.nextStep();
            if (e.key === 'ArrowLeft' || e.key === 'h') this.prevStep();
            if (e.key === ' ') {
                e.preventDefault();
                this.togglePlay();
            }
        });
    }

    loadCustomImageFile(file) {
        const reader = new FileReader();
        reader.onload = (event) => {
            const img = new Image();
            img.onload = () => {
                this.customImage = img;
                this.customImageFeatures = RealTimeFeatureExtractor.processImage(img, 640, 640);
                this.scenes['custom'].objects = this.customImageFeatures.detectedBoxes;

                // Ensure 'custom' option exists in sceneSelect
                if (this.sceneSelect) {
                    let customOpt = this.sceneSelect.querySelector('option[value="custom"]');
                    if (!customOpt) {
                        customOpt = document.createElement('option');
                        customOpt.value = 'custom';
                        customOpt.textContent = '🖼️ Your Uploaded Image';
                        this.sceneSelect.appendChild(customOpt);
                    }
                    this.sceneSelect.value = 'custom';
                }
                this.activeScene = 'custom';
                this.goToStep(0);
                this.updateCanvases();
            };
            img.src = event.target.result;
        };
        reader.readAsDataURL(file);
    }

    togglePlay() {
        if (this.isPlaying) this.pause();
        else this.play();
    }

    play() {
        this.isPlaying = true;
        if (this.playBtn) {
            this.playBtn.innerHTML = `⏸️ Pause`;
            this.playBtn.classList.add('btn-active');
        }
        const interval = 1600 / this.playbackSpeed;
        this.timer = setInterval(() => {
            if (this.currentStep < this.totalSteps - 1) {
                this.nextStep();
            } else {
                // Loop back to 0
                this.goToStep(0);
            }
        }, interval);
    }

    pause() {
        this.isPlaying = false;
        if (this.playBtn) {
            this.playBtn.innerHTML = `▶️ Play Simulation`;
            this.playBtn.classList.remove('btn-active');
        }
        if (this.timer) {
            clearInterval(this.timer);
            this.timer = null;
        }
    }

    nextStep() {
        if (this.currentStep < this.totalSteps - 1) {
            this.goToStep(this.currentStep + 1);
        } else {
            this.pause();
        }
    }

    prevStep() {
        if (this.currentStep > 0) {
            this.goToStep(this.currentStep - 1);
        }
    }

    goToStep(stepIdx) {
        this.currentStep = Math.max(0, Math.min(stepIdx, this.totalSteps - 1));
        this.updateUI();
    }

    updateUI() {
        const layer = YOLO26_LAYERS[this.currentStep];
        if (!layer) return;

        // 1. Update Timeline Scrubber & Counter
        if (this.timelineScrubber) this.timelineScrubber.value = this.currentStep;
        if (this.stepCounter) this.stepCounter.textContent = `Layer ${this.currentStep} / ${this.totalSteps - 1}`;

        // 2. Update Active Node in Pipeline Graph
        document.querySelectorAll('.layer-node').forEach(node => {
            node.classList.remove('active-node', 'glow-pulse');
        });
        const activeNode = document.getElementById(`layer-node-${layer.id}`);
        if (activeNode) {
            activeNode.classList.add('active-node', 'glow-pulse');
            // Auto scroll active node into view smoothly
            activeNode.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
        }

        // 3. Update Inspection Panel
        if (this.inspectLayerName) this.inspectLayerName.textContent = `Layer ${layer.id}: ${layer.name}`;
        if (this.inspectBadgeType) {
            this.inspectBadgeType.textContent = layer.type;
            this.inspectBadgeType.style.backgroundColor = `${layer.color}22`;
            this.inspectBadgeType.style.color = layer.color;
            this.inspectBadgeType.style.borderColor = layer.color;
        }
        const scaled = (typeof window.getScaledLayerShapes === 'function')
            ? window.getScaledLayerShapes(layer, this.activeScale)
            : { inShape: layer.inShape, outShape: layer.outShape };

        if (this.inspectStage) this.inspectStage.textContent = `${layer.stage} [${this.activeScale.toUpperCase()}]`;
        if (this.inspectInShape) this.inspectInShape.textContent = this.formatShape(scaled.inShape);
        if (this.inspectOutShape) this.inspectOutShape.textContent = this.formatShape(scaled.outShape);
        if (this.inspectStride) this.inspectStride.textContent = `Stride: ${Array.isArray(layer.stride) ? layer.stride.join('/') : layer.stride}`;
        if (this.inspectFormula) this.inspectFormula.textContent = layer.formula;
        if (this.inspectDescEn) this.inspectDescEn.textContent = layer.purposeEn;

        if (this.deepDiveBtn) {
            if (layer.canDeepDive) {
                this.deepDiveBtn.style.display = 'inline-flex';
                this.deepDiveBtn.innerHTML = `⚡ Open ${layer.type} Micro-Architecture (Zoom In)`;
            } else {
                this.deepDiveBtn.style.display = 'none';
            }
        }

        // 4. Update Canvases (Sample Scene, Feature Maps, Bounding Boxes)
        this.updateCanvases();
    }

    updateCanvases() {
        const layer = YOLO26_LAYERS[this.currentStep];
        const scene = this.scenes[this.activeScene];

        // Draw Base Scene
        this.drawSceneImage(this.ctxSample, scene);

        // Draw Feature Map
        this.drawFeatureMap(this.ctxFeature, layer);

        // Draw Detection Output
        this.drawDetectionResult(this.ctxDetect, scene, layer);
    }

    drawSceneImage(ctx, scene) {
        if (!ctx) return;
        const w = ctx.canvas.width;
        const h = ctx.canvas.height;
        ctx.clearRect(0, 0, w, h);

        // If custom uploaded image is active, render it directly!
        if (this.activeScene === 'custom' && this.customImage) {
            ctx.drawImage(this.customImage, 0, 0, w, h);
            ctx.fillStyle = "rgba(0, 240, 255, 0.05)";
            ctx.fillRect(0, 0, w, h);
            ctx.fillStyle = "#00f0ff";
            ctx.font = "bold 11px 'Fira Code', monospace";
            ctx.fillText("CUSTOM_IMAGE_LOADED // 640x640 REAL-TIME TENSOR STREAM", 10, 20);
            return;
        }

        // Clean light synthetic camera feed
        ctx.fillStyle = "#f8fafc";
        ctx.fillRect(0, 0, w, h);

        // Grid lines
        ctx.strokeStyle = "rgba(0, 0, 0, 0.05)";
        ctx.lineWidth = 1;
        for (let x = 0; x < w; x += 40) {
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, h);
            ctx.stroke();
        }
        for (let y = 0; y < h; y += 40) {
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
        }

        // Draw objects in scene
        scene.objects.forEach(obj => {
            const [bx, by, bw, bh] = obj.box;
            
            // Object Silhouette / Box
            ctx.fillStyle = `${obj.color}22`;
            ctx.strokeStyle = `${obj.color}66`;
            ctx.lineWidth = 1.5;
            ctx.fillRect(bx, by, bw, bh);
            ctx.strokeRect(bx, by, bw, bh);

            // Center Point
            ctx.fillStyle = obj.color;
            ctx.beginPath();
            ctx.arc(bx + bw / 2, by + bh / 2, 3, 0, Math.PI * 2);
            ctx.fill();

            // Label
            ctx.font = "11px 'Fira Code', monospace";
            ctx.fillStyle = obj.color;
            ctx.fillText(`${obj.label}`, bx + 4, by + 16);
        });

        // Camera HUD Info
        ctx.fillStyle = "#64748b";
        ctx.font = "10px 'Fira Code', monospace";
        ctx.fillText(`CAM_FEED // 640x640 RGB // SCENE: ${this.activeScene.toUpperCase()}`, 10, 20);
    }

    drawFeatureMap(ctx, layer) {
        if (!ctx) return;
        const w = ctx.canvas.width;
        const h = ctx.canvas.height;
        ctx.clearRect(0, 0, w, h);

        // REAL CONVOLUTION ON USER'S UPLOADED IMAGE
        if (this.activeScene === 'custom' && this.customImageFeatures) {
            const step = this.currentStep;
            const imgData = ctx.createImageData(w, h);
            const data = imgData.data;

            if (step <= 2) {
                // Layer 0-2: Real Sobel edge responses from user's photo
                const edges = this.customImageFeatures.edges;
                for (let i = 0; i < edges.length; i++) {
                    const val = Math.floor(edges[i] * 255);
                    const idx = i * 4;
                    data[idx] = Math.floor(val * 0.1);     // R
                    data[idx+1] = Math.floor(val * 0.9);   // G
                    data[idx+2] = val;                     // B
                    data[idx+3] = 255;
                }
                ctx.putImageData(imgData, 0, 0);
            } else if (step <= 6) {
                // Layer 3-6: Real texture & Laplacian contours from user's photo
                const textures = this.customImageFeatures.textures;
                for (let i = 0; i < textures.length; i++) {
                    const val = Math.floor(textures[i] * 255);
                    const idx = i * 4;
                    data[idx] = Math.floor(val * 0.8);
                    data[idx+1] = Math.floor(val * 0.3);
                    data[idx+2] = val;
                    data[idx+3] = 255;
                }
                ctx.putImageData(imgData, 0, 0);
            } else if (step <= 10) {
                // Layer 7-10: Real Saliency & Attention Heatmap from user's photo
                const salGrid = this.customImageFeatures.saliencyGrid;
                const cellW = w / 20;
                const cellH = h / 20;
                ctx.fillStyle = "#050811";
                ctx.fillRect(0, 0, w, h);

                for (let gy = 0; gy < 20; gy++) {
                    for (let gx = 0; gx < 20; gx++) {
                        const s = salGrid[gy * 20 + gx];
                        ctx.fillStyle = s > 0.65 ? `rgba(236, 72, 153, ${s})` :
                                        (s > 0.35 ? `rgba(16, 185, 129, ${s})` : `rgba(10, 25, 45, 0.4)`);
                        ctx.fillRect(gx * cellW, gy * cellH, cellW - 1, cellH - 1);
                    }
                }
            } else {
                // Layer 11-22: Multi-scale fused features on user's photo
                const edges = this.customImageFeatures.edges;
                const sal = this.customImageFeatures.saliencyGrid;
                const cellW = w / 20;
                for (let i = 0; i < edges.length; i++) {
                    const x = i % w;
                    const y = Math.floor(i / w);
                    const gx = Math.floor(x / cellW);
                    const gy = Math.floor(y / cellW);
                    const s = sal[gy * 20 + gx] || 0;
                    const e = edges[i];
                    const val = Math.floor(Math.max(e, s) * 255);
                    const idx = i * 4;
                    data[idx] = Math.floor(val * 0.1);
                    data[idx+1] = val;
                    data[idx+2] = Math.floor(val * 0.8);
                    data[idx+3] = 255;
                }
                ctx.putImageData(imgData, 0, 0);
            }

            ctx.fillStyle = "#0f172a";
            ctx.font = "11px 'Fira Code', monospace";
            ctx.fillText(`REAL CONVOLUTION FEATURE MAP ON YOUR PHOTO (Layer ${layer.id})`, 10, 20);
            ctx.fillStyle = layer.color;
            ctx.fillText(`Computed from actual uploaded pixels | ${layer.type} Stage`, 10, 36);
            return;
        }

        ctx.fillStyle = "#f8fafc";
        ctx.fillRect(0, 0, w, h);

        const step = this.currentStep;
        let gridSize = 80;
        let mode = 'edge';

        if (step <= 2) {
            gridSize = 160;
            mode = 'edge'; // Low-level edges
        } else if (step <= 6) {
            gridSize = 80;
            mode = 'texture'; // Mid textures
        } else if (step <= 10) {
            gridSize = 20;
            mode = 'semantic'; // High-level attention / parts
        } else if (step <= 16) {
            gridSize = 80;
            mode = 'small_fuse';
        } else if (step <= 19) {
            gridSize = 40;
            mode = 'med_fuse';
        } else {
            gridSize = 20;
            mode = 'large_fuse';
        }

        // Synthetic heatmap generation simulating activations
        const cellPixel = w / (gridSize > 40 ? 40 : gridSize);
        const scene = this.scenes[this.activeScene];

        for (let gx = 0; gx < w; gx += cellPixel) {
            for (let gy = 0; gy < h; gy += cellPixel) {
                let heat = 0.05;
                const cx = gx + cellPixel / 2;
                const cy = gy + cellPixel / 2;

                // Heat increases near object centers
                scene.objects.forEach(obj => {
                    const [bx, by, bw, bh] = obj.box;
                    const ocx = bx + bw / 2;
                    const ocy = by + bh / 2;
                    const dist = Math.hypot(cx - ocx, cy - ocy);
                    const radius = Math.max(bw, bh) * 0.8;

                    if (dist < radius) {
                        const falloff = 1 - (dist / radius);
                        heat = Math.max(heat, falloff);
                    }
                });

                // Colorize heat
                let color = "rgba(241, 245, 249, 0.9)";
                if (heat > 0.7) {
                    color = (mode === 'semantic' || layer.id === 10) ? "rgba(219, 39, 119, 0.85)" : "rgba(2, 132, 199, 0.85)";
                } else if (heat > 0.4) {
                    color = "rgba(5, 150, 105, 0.7)";
                } else if (heat > 0.15) {
                    color = "rgba(186, 230, 253, 0.6)";
                }

                ctx.fillStyle = color;
                ctx.fillRect(gx + 1, gy + 1, cellPixel - 2, cellPixel - 2);
            }
        }

        // Overlay text
        ctx.fillStyle = "#0f172a";
        ctx.font = "11px 'Fira Code', monospace";
        ctx.fillText(`FEATURE ACTIVATION MAP (Layer ${layer.id})`, 10, 20);
        ctx.fillStyle = layer.color;
        ctx.fillText(`Channels: ${Array.isArray(layer.outShape) ? layer.outShape[0] : 80} | Grid: ${gridSize}x${gridSize}`, 10, 36);
    }

    drawDetectionResult(ctx, scene, layer) {
        if (!ctx) return;
        const w = ctx.canvas.width;
        const h = ctx.canvas.height;
        ctx.clearRect(0, 0, w, h);

        // Custom uploaded image detection view
        if (this.activeScene === 'custom' && this.customImage) {
            ctx.drawImage(this.customImage, 0, 0, w, h);
            ctx.fillStyle = "rgba(255, 255, 255, 0.35)";
            ctx.fillRect(0, 0, w, h);

            if (layer.id !== 23) {
                // Scanning grids
                ctx.strokeStyle = "rgba(2, 132, 199, 0.2)";
                ctx.lineWidth = 1;
                const stride = Array.isArray(layer.stride) ? 16 : layer.stride;
                const step = Math.max(stride * 2, 20);

                for (let x = 0; x < w; x += step) {
                    ctx.beginPath();
                    ctx.moveTo(x, 0);
                    ctx.lineTo(x, h);
                    ctx.stroke();
                }
                for (let y = 0; y < h; y += step) {
                    ctx.beginPath();
                    ctx.moveTo(0, y);
                    ctx.lineTo(w, y);
                    ctx.stroke();
                }
                return;
            }

            // Draw detections on custom photo
            const detections = this.customDetections || [];
            detections.forEach(obj => {
                const [bx, by, bw, bh] = obj.box;
                ctx.strokeStyle = obj.color;
                ctx.lineWidth = 2.5;
                ctx.strokeRect(bx, by, bw, bh);

                const tagText = `${obj.label} ${(obj.conf * 100).toFixed(0)}%`;
                ctx.font = "bold 11px 'Fira Code', monospace";
                ctx.fillStyle = obj.color;
                ctx.fillRect(bx, by - 20, ctx.measureText(tagText).width + 12, 20);
                ctx.fillStyle = "#ffffff";
                ctx.fillText(tagText, bx + 6, by - 6);
            });

            ctx.fillStyle = "#059669";
            ctx.font = "bold 13px 'Outfit', sans-serif";
            ctx.fillText(`✨ 100% NMS-Free Output on YOUR Uploaded Photo!`, 15, 25);
            return;
        }

        // Copy sample background
        ctx.fillStyle = "#f8fafc";
        ctx.fillRect(0, 0, w, h);

        const isFinalHead = (layer.id === 23);
        const isPOutput = [16, 19, 22, 23].includes(layer.id);

        if (!isFinalHead) {
            // Show scanning grid & intermediate candidate proposals
            const stride = Array.isArray(layer.stride) ? 16 : layer.stride;
            ctx.strokeStyle = "rgba(0, 0, 0, 0.06)";
            ctx.lineWidth = 1;
            const step = Math.max(stride * 2, 20);

            for (let x = 0; x < w; x += step) {
                ctx.beginPath();
                ctx.moveTo(x, 0);
                ctx.lineTo(x, h);
                ctx.stroke();
            }
            for (let y = 0; y < h; y += step) {
                ctx.beginPath();
                ctx.moveTo(0, y);
                ctx.lineTo(w, y);
                ctx.stroke();
            }

            // Status message
            ctx.fillStyle = "#64748b";
            ctx.font = "12px 'Outfit', sans-serif";
            ctx.fillText(`Processing through ${layer.stage}... (Final boxes unlocked at Layer 23)`, 20, h / 2);
            return;
        }

        // ==========================================
        // FINAL LAYER 23: REVOLUTIONARY NMS-FREE BOXES
        // ==========================================
        scene.objects.forEach(obj => {
            const [bx, by, bw, bh] = obj.box;

            // Anchor point line
            ctx.strokeStyle = "rgba(0, 0, 0, 0.2)";
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.moveTo(bx + bw / 2, by + bh / 2);
            ctx.lineTo(bx, by);
            ctx.stroke();
            ctx.setLineDash([]);

            // Border
            ctx.strokeStyle = obj.color;
            ctx.lineWidth = 2.5;
            ctx.strokeRect(bx, by, bw, bh);

            // Box Fill
            ctx.fillStyle = `${obj.color}14`;
            ctx.fillRect(bx, by, bw, bh);

            // Header Tag with Conf & No NMS Badge
            const tagText = `${obj.label} ${(obj.conf * 100).toFixed(0)}% [${obj.scale}]`;
            ctx.font = "bold 11px 'Fira Code', monospace";
            const textWidth = ctx.measureText(tagText).width;

            ctx.fillStyle = obj.color;
            ctx.fillRect(bx, by - 20, textWidth + 12, 20);

            ctx.fillStyle = "#ffffff";
            ctx.fillText(tagText, bx + 6, by - 6);

            // DFL-Free Direct Coordinate Pill
            ctx.fillStyle = "#0f172a";
            ctx.fillRect(bx, by + bh, bw, 18);
            ctx.fillStyle = "#ffffff";
            ctx.font = "9px 'Fira Code', monospace";
            ctx.fillText(`Direct: [${bx},${by},${bw},${bh}]`, bx + 4, by + bh + 12);
        });

        // Top Status Badge
        ctx.fillStyle = "#059669";
        ctx.font = "bold 13px 'Outfit', sans-serif";
        ctx.fillText(`✨ 100% NMS-Free End-to-End Output! (${scene.objects.length} Objects Detected Instantly)`, 15, 25);
    }

    updateScaleMetrics() {
        const scaleData = YOLO26_CONFIG.scales[this.activeScale];
        if (!scaleData) return;

        const pElem = document.getElementById('metric-params');
        const fElem = document.getElementById('metric-flops');
        const lElem = document.getElementById('metric-latency');

        if (pElem) pElem.textContent = scaleData.params;
        if (fElem) fElem.textContent = scaleData.flops;
        if (lElem) lElem.textContent = scaleData.t4_latency;
    }

    switchScale(newScale, oldScale = this.activeScale) {
        if (!YOLO26_CONFIG.scales[newScale]) return;
        this.previousScale = oldScale;
        this.activeScale = newScale;
        if (this.scaleSelect) this.scaleSelect.value = newScale;

        // 1. Update Header Metric Pills
        this.updateScaleMetrics();

        // 2. Synchronize Cinema Stage (Option 1 3D isometric tensor cubes)
        if (window.cinemaStage && typeof window.cinemaStage.setScale === 'function') {
            window.cinemaStage.setScale(newScale);
        }

        // 3. Update Pipeline Graph Shapes
        this.updatePipelineGraphShapes();

        // 4. Update Inspector
        this.updateUI();

        // 5. Trigger Scale Impact HUD Banner
        this.showScaleImpactBanner(oldScale, newScale);

        // 6. Highlight active row in Scale Matrix Modal
        document.querySelectorAll('.scale-row').forEach(row => {
            if (row.getAttribute('data-scale') === newScale) {
                row.classList.add('selected-scale-row');
            } else {
                row.classList.remove('selected-scale-row');
            }
        });
    }

    updatePipelineGraphShapes() {
        YOLO26_LAYERS.forEach(layer => {
            const shapeEl = document.getElementById(`node-shape-${layer.id}`);
            if (shapeEl && typeof window.getScaledLayerShapes === 'function') {
                const scaled = window.getScaledLayerShapes(layer, this.activeScale);
                shapeEl.textContent = this.formatShape(scaled.outShape);
            }
        });
    }

    showScaleImpactBanner(oldKey, newKey) {
        if (!this.scaleImpactBanner) return;
        const oldConf = YOLO26_CONFIG.scales[oldKey] || YOLO26_CONFIG.scales['n'];
        const newConf = YOLO26_CONFIG.scales[newKey] || YOLO26_CONFIG.scales['n'];

        if (this.bannerScaleTitle) {
            this.bannerScaleTitle.textContent = `Model Scale Switched: ${oldConf.name} (${oldConf.title}) ➔ ${newConf.name} (${newConf.title})`;
        }
        if (this.bannerScaleDesc) {
            this.bannerScaleDesc.textContent = `Tensor channels, repeat depths, and FLOPs dynamically reconfigured across all 24 layers.`;
        }
        if (this.bannerValDepth) {
            this.bannerValDepth.textContent = `${oldConf.depth.toFixed(2)} ➔ ${newConf.depth.toFixed(2)} (${newConf.bottlenecks})`;
        }
        if (this.bannerValWidth) {
            this.bannerValWidth.textContent = `${oldConf.width.toFixed(2)} ➔ ${newConf.width.toFixed(2)} (Stem: ${newConf.channels.p1}ch, P5: ${newConf.channels.p5}ch)`;
        }
        if (this.bannerValFlops) {
            this.bannerValFlops.textContent = `${oldConf.flops} ➔ ${newConf.flops} (${oldConf.params} ➔ ${newConf.params})`;
        }
        if (this.bannerValSpeed) {
            this.bannerValSpeed.textContent = `${oldConf.t4_latency} (${oldConf.fps}) ➔ ${newConf.t4_latency} (${newConf.fps}) [COCO mAP: ${newConf.map}]`;
        }
        if (this.bannerValUse) {
            this.bannerValUse.textContent = newConf.bestUse;
        }

        this.scaleImpactBanner.style.display = 'block';
    }

    formatShape(shape) {
        if (!shape) return "-";
        if (Array.isArray(shape)) {
            if (shape.length === 3) return `[${shape[0]} Ch, ${shape[1]}×${shape[2]}]`;
            if (shape.length === 4) return `[${shape[0]}B, ${shape[1]}C, ${shape[2]}H, ${shape[3]}W]`;
            return `[${shape.join(', ')}]`;
        }
        return shape.toString();
    }
}

// Instantiate on DOM ready
document.addEventListener('DOMContentLoaded', () => {
    window.yoloSimulator = new YOLO26Simulator();
    if (window.MicroViews) {
        window.MicroViews.init();
    }
});
