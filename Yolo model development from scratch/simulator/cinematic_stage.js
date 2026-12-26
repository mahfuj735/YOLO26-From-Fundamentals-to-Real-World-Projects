/**
 * YOLO26 Cinematic 2.5D/3D Motion Graphic Stage (Option 1)
 * Clean White / Light Theme Edition
 * Exactly models the architecture and visuals of:
 * - internal part highlighted.png
 * - yolo enhanced architecture.png
 * 
 * Key Features:
 * 1. Crisp White Background with High-Contrast Typography and Vibrant Tensor Cubes.
 * 2. REAL Feature Map Textures rendered onto front faces of 3D Isometric Tensor Cubes (P1 to P5).
 * 3. Dedicated "State Image Transformation Inspector" showing the 4-stage visual journey.
 * 4. Animated Laser Streams showing that ONLY P3, P4, P5 enter the Neck.
 * 5. Step-by-Step Multi-Scale Neck Feature Fusion (FPN Top-Down + PAN Bottom-Up).
 * 6. Multi-Scale Detect Heads (P5, P4, P3) launching NMS-Free Bounding Boxes onto the Dog Image.
 * 7. 100% English, Clean International Presentation.
 */

class YOLO26CinematicStage {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        if (!this.canvas) return;
        this.ctx = this.canvas.getContext('2d');

        this.isPlaying = true;
        this.playbackSpeed = 1.0;
        this.progress = 0; // 0.0 to 1.0
        this.duration = 18.0; // 18 seconds for full detailed cycle
        this.lastTime = performance.now();
        this.hoveredPart = null;
        this.mousePos = { x: -100, y: -100 };

        // Feature Map Extractor & State Tracking
        this.featureExtractor = (typeof YOLO26FeatureExtractor !== "undefined") ? new YOLO26FeatureExtractor() : null;
        this.featureMaps = null;
        this.showFeatureTextures = true;
        this.activeStateId = 'p1';
        this.manualStateLock = false;
        this.activeScale = 'n';
        this.scalePulse = 0;

        // Visual Layout Dimensions (Streamlined 3-Column Architecture Stage)
        this.layout = {
            width: 1135,
            height: 840
        };

        // Custom or Default Golden Retriever Dog Image
        this.currentImage = null;
        this.loadDefaultDogImage();

        // Generate initial real feature maps
        this.updateFeatureMaps();

        // Laser Particles
        this.particles = [];
        this.initParticles();

        // Comprehensive Interactive Parts List
        this.initInteractiveParts();

        this.resize();
        window.addEventListener('resize', () => this.resize());
        this.bindControls();
        this.startLoop();
    }

    loadDefaultDogImage() {
        const off = document.createElement('canvas');
        off.width = 256; off.height = 256;
        const octx = off.getContext('2d');

        // Clean light background
        const grad = octx.createRadialGradient(128, 128, 20, 128, 128, 140);
        grad.addColorStop(0, "#e2e8f0");
        grad.addColorStop(1, "#cbd5e1");
        octx.fillStyle = grad;
        octx.fillRect(0, 0, 256, 256);

        // Body / Shoulders
        octx.fillStyle = "#d97706";
        octx.beginPath();
        octx.ellipse(128, 240, 95, 75, 0, 0, Math.PI * 2);
        octx.fill();

        // Golden retriever face
        octx.fillStyle = "#f59e0b";
        octx.beginPath();
        octx.arc(128, 124, 70, 0, Math.PI * 2);
        octx.fill();

        // Ears
        octx.fillStyle = "#d97706";
        octx.beginPath(); octx.ellipse(72, 105, 26, 48, Math.PI / 6, 0, Math.PI * 2); octx.fill();
        octx.beginPath(); octx.ellipse(184, 105, 26, 48, -Math.PI / 6, 0, Math.PI * 2); octx.fill();

        // Snout
        octx.fillStyle = "#fbbf24";
        octx.beginPath(); octx.ellipse(128, 145, 38, 28, 0, 0, Math.PI * 2); octx.fill();

        // Nose
        octx.fillStyle = "#111827";
        octx.beginPath(); octx.ellipse(128, 134, 14, 10, 0, 0, Math.PI * 2); octx.fill();

        // Tongue
        octx.fillStyle = "#ec4899";
        octx.beginPath(); octx.ellipse(128, 160, 10, 14, 0, 0, Math.PI * 2); octx.fill();

        // Eyes
        octx.fillStyle = "#1f2937";
        octx.beginPath(); octx.arc(104, 108, 8, 0, Math.PI * 2); octx.fill();
        octx.beginPath(); octx.arc(152, 108, 8, 0, Math.PI * 2); octx.fill();
        octx.fillStyle = "#ffffff";
        octx.beginPath(); octx.arc(102, 106, 2.5, 0, Math.PI * 2); octx.fill();
        octx.beginPath(); octx.arc(150, 106, 2.5, 0, Math.PI * 2); octx.fill();

        this.currentImage = off;
    }

    updateFeatureMaps() {
        if (this.featureExtractor && this.currentImage) {
            this.featureMaps = this.featureExtractor.generateAllFeatureMaps(this.currentImage);
            this.updateStateInspector(this.activeStateId);
        }
    }

    setCustomImage(img) {
        this.currentImage = img;
        this.updateFeatureMaps();
    }

    setScale(scaleKey) {
        if (!window.YOLO26_CONFIG || !window.YOLO26_CONFIG.scales[scaleKey]) return;
        this.activeScale = scaleKey;
        this.scalePulse = 1.0;
        this.initInteractiveParts();
    }

    initInteractiveParts() {
        const scale = (window.YOLO26_CONFIG && window.YOLO26_CONFIG.scales[this.activeScale]) || {
            channels: { p1: 64, p2: 128, p3: 256, p4: 512, p5: 1024 }
        };
        const ch = scale.channels;

        this.interactiveParts = [
            // Backbone Column Tensors & Modules (Left)
            { id: 'input_image', stateId: 'input', type: 'image', x: 75, y: 100, w: 68, h: 68, title: 'Input Image (640×640×3)', desc: 'Raw RGB input normalized to [0, 1]. Processed through 24 official YOLO26 layers.' },
            { id: 'P1', stateId: 'p1', type: 'tensor', x: 80, y: 195, w: 90, h: 55, title: `P1/2 Tensor (128×128×${ch.p1})`, desc: 'Backbone Stride-2 Stem Conv. High-frequency edges and gradients. Stays in Backbone.' },
            { id: 'P2', stateId: 'p2', type: 'tensor', x: 80, y: 275, w: 90, h: 55, title: `P2/4 Tensor (64×64×${ch.p2})`, desc: 'Backbone Stride-4 Conv + C3k2. Object boundaries and corners. Stays in Backbone.' },
            { id: 'P3', stateId: 'p3', type: 'tensor', x: 80, y: 355, w: 90, h: 55, title: `P3/8 Tensor (32×32×${ch.p3}) [⚡ Enters Neck]`, desc: 'Backbone Stride-8 Conv + C3k2. Fine-grained object parts. Routes into Neck Concat (P3).' },
            { id: 'P4', stateId: 'p4', type: 'tensor', x: 80, y: 440, w: 90, h: 55, title: `P4/16 Tensor (16×16×${ch.p4}) [⚡ Enters Neck]`, desc: 'Backbone Stride-16 Conv + C3k2. Medium components. Routes into Neck Concat (P4).' },
            { id: 'P5', stateId: 'p5', type: 'tensor', x: 80, y: 525, w: 90, h: 55, title: `P5/32 Tensor (8×8×${ch.p5}) [⚡ Enters Neck]`, desc: 'Backbone Stride-32 Conv + C3k2. High-level semantics. Feeds SPPF & C2PSA Attention.' },
            { id: 'sppf', stateId: 'p5', type: 'modal', modalKey: 'sppf', x: 55, y: 615, w: 180, h: 34, title: `L9: SPPF (Spatial Pyramid Pooling Fast, 8×8×${ch.p5})`, desc: 'Cascaded MaxPool (k=5) blocks expand receptive field to pool multi-scale context.' },
            { id: 'c2psa', stateId: 'p5', type: 'modal', modalKey: 'c2psa', x: 55, y: 665, w: 180, h: 36, title: `L10: C2PSA Attention (Position-Sensitive, 8×8×${ch.p5}) [⚡ Enters Neck Top]`, desc: 'Signature YOLO26 Attention! Projects Query, Key, Value tokens for cross-image global context.' },

            // Neck Column 1: FPN Top-Down Path
            { id: 'fpn_c3k2_top', stateId: 'p5', type: 'modal', modalKey: 'c3k2', x: 370, y: 105, w: 135, h: 35, title: `C3k2 Module [8×8×${ch.p5}]`, desc: 'Initial Neck C3k2 refinement of high-level semantic features from Backbone P5.' },
            { id: 'fpn_up1', stateId: 'upsample1', type: 'block', x: 370, y: 175, w: 135, h: 35, title: `Upsample [16×16×${ch.p5}]`, desc: 'Nearest-neighbor 2x upsampling expands spatial grid from 8×8 up to 16×16.' },
            { id: 'fpn_cat1', stateId: 'concat1', type: 'block', x: 370, y: 245, w: 135, h: 35, title: `Concat [16×16×${ch.p5 + ch.p4}]`, desc: `Concatenates Upsampled P5 features (${ch.p5}ch) with Backbone P4 features (${ch.p4}ch).` },
            { id: 'fpn_c3k2_mid1', stateId: 'c3k2_mid', type: 'modal', modalKey: 'c3k2', x: 370, y: 315, w: 135, h: 35, title: `C3k2 Module [16×16×${ch.p4}]`, desc: 'Refines fused multi-scale features and reduces channel dimensions to feed PAN path.' },
            { id: 'fpn_up2', stateId: 'upsample2', type: 'block', x: 370, y: 385, w: 135, h: 35, title: `Upsample [32×32×${ch.p4}]`, desc: 'Nearest-neighbor 2x upsampling expands spatial resolution from 16×16 to 32×32.' },
            { id: 'fpn_cat2', stateId: 'concat2', type: 'block', x: 370, y: 455, w: 135, h: 35, title: `Concat [32×32×${ch.p4 + ch.p3}]`, desc: `Concatenates Upsampled features (${ch.p4}ch) with Backbone P3 features (${ch.p3}ch).` },
            { id: 'fpn_c3k2_mid2', stateId: 'c3k2_low', type: 'modal', modalKey: 'c3k2', x: 370, y: 525, w: 135, h: 35, title: `C3k2 Module [32×32×${ch.p3}]`, desc: 'Fine-grained feature refinement module. Enters the bottom-up PAN fusion path.' },

            // Neck Column 2: PAN Bottom-Up Path
            { id: 'pan_conv1', stateId: 'pan_conv1', type: 'block', x: 585, y: 175, w: 135, h: 35, title: `Conv 3×3 (s=2) [16×16×${ch.p5}]`, desc: 'Downsamples top features to stride-16 grid with 3x3 convolution.' },
            { id: 'pan_concat1', stateId: 'concat1', type: 'block', x: 585, y: 245, w: 135, h: 35, title: `Concat [16×16×${ch.p5 + ch.p4}]`, desc: 'Fuses bottom-up features with lateral features from FPN C3k2.' },
            { id: 'pan_c3k2_1', stateId: 'c3k2_mid', type: 'modal', modalKey: 'c3k2', x: 585, y: 315, w: 135, h: 35, title: `C3k2 Module [16×16×${ch.p4}]`, desc: 'CSP refinement module producing P4 scale features for detection.' },
            { id: 'pan_conv2', stateId: 'pan_conv1', type: 'block', x: 585, y: 385, w: 135, h: 35, title: `Conv 3×3 (s=2) [32×32×${ch.p4}]`, desc: 'Downsamples intermediate features to stride-8 grid.' },
            { id: 'pan_concat2', stateId: 'concat2', type: 'block', x: 585, y: 455, w: 135, h: 35, title: `Concat [32×32×${ch.p4 + ch.p3}]`, desc: 'Fuses bottom-up features with fine P3 lateral features from FPN.' },
            { id: 'pan_c3k2_2', stateId: 'c3k2_low', type: 'modal', modalKey: 'c3k2', x: 585, y: 525, w: 135, h: 35, title: `C3k2 Module [32×32×${ch.p3}]`, desc: 'CSP refinement module producing P3 scale features for detection.' },
            { id: 'pan_conv3', stateId: 'p5', type: 'block', x: 585, y: 595, w: 135, h: 35, title: `Conv 3×3 (s=2) [64×64×${ch.p3}]`, desc: 'Downsamples features to stride-4 grid for small object detection.' },
            { id: 'pan_concat3', stateId: 'concat1', type: 'block', x: 585, y: 665, w: 135, h: 35, title: `Concat [64×64×${ch.p3 + ch.p2}]`, desc: 'Fuses high-resolution spatial features for P2 scale detection.' },
            { id: 'pan_c3k2_3', stateId: 'p5', type: 'modal', modalKey: 'c3k2', x: 585, y: 730, w: 135, h: 35, title: `C3k2 Module [64×64×${ch.p2}]`, desc: 'Final CSP block producing high-resolution features for P2 detection.' },

            // Head Column: Detection Heads (Right)
            { id: 'head_p5', stateId: 'detect', type: 'modal', modalKey: 'head', x: 895, y: 102, w: 155, h: 42, title: `Detect (P5) [8×8×${ch.p5}]`, desc: 'Large Object Detect Head. Stride 32. High receptive field for buses, trucks, large objects.' },
            { id: 'head_p4', stateId: 'detect', type: 'modal', modalKey: 'head', x: 895, y: 242, w: 155, h: 42, title: `Detect (P4) [16×16×${ch.p4}]`, desc: 'Medium Object Detect Head. Stride 16. Balanced receptive field for people, cars, dogs.' },
            { id: 'head_p3', stateId: 'detect', type: 'modal', modalKey: 'head', x: 895, y: 452, w: 155, h: 42, title: `Detect (P3) [32×32×${ch.p3}]`, desc: 'Small Object Detect Head. Stride 8. Fine resolution for traffic signs, phones, birds.' },
            { id: 'head_p2', stateId: 'detect', type: 'modal', modalKey: 'head', x: 895, y: 662, w: 155, h: 42, title: `Detect (P2) [64×64×${ch.p2}]`, desc: 'Extra-Small Object Detect Head. Stride 4. Ultra-high resolution for tiny distant objects.' }
        ];
    }

    resize() {
        const parent = this.canvas.parentElement;
        if (!parent) return;
        const style = window.getComputedStyle(parent);
        const padX = (parseFloat(style.paddingLeft) || 0) + (parseFloat(style.paddingRight) || 0);
        const rect = parent.getBoundingClientRect();
        const cssWidth = Math.max(300, (rect.width - padX) || 1135);
        const cssHeight = Math.round(cssWidth * (this.layout.height / this.layout.width));
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        this.canvas.width = Math.round(cssWidth * dpr);
        this.canvas.height = Math.round(cssHeight * dpr);
        this.scale = this.canvas.width / this.layout.width;
    }

    initParticles() {
        this.particles = [];
        for (let i = 0; i < 60; i++) {
            this.particles.push({
                pathId: Math.floor(Math.random() * 7),
                t: Math.random(),
                speed: 0.18 + Math.random() * 0.25
            });
        }
    }

    bindControls() {
        const btnPlay = document.getElementById('cinema-btn-play');
        const btnPrev = document.getElementById('cinema-btn-prev');
        const btnNext = document.getElementById('cinema-btn-next');
        const btnReset = document.getElementById('cinema-btn-reset');
        const slider = document.getElementById('cinema-progress-slider');
        const speedSel = document.getElementById('cinema-speed-select');
        const upload = document.getElementById('cinema-input-image');
        const colormapSel = document.getElementById('state-colormap-select');
        const toggleTextures = document.getElementById('cinema-toggle-textures');
        const btnStatePrev = document.getElementById('btn-state-prev');
        const btnStateNext = document.getElementById('btn-state-next');

        if (btnPlay) {
            btnPlay.addEventListener('click', () => {
                this.isPlaying = !this.isPlaying;
                btnPlay.innerHTML = this.isPlaying ? "⏸️ Pause Cinema" : "▶️ Play Cinema Movie";
            });
        }
        if (btnReset) {
            btnReset.addEventListener('click', () => {
                this.progress = 0;
                this.manualStateLock = false;
            });
        }
        if (btnNext) {
            btnNext.addEventListener('click', () => {
                this.progress = Math.min(1.0, this.progress + 0.08);
                this.manualStateLock = false;
            });
        }
        if (btnPrev) {
            btnPrev.addEventListener('click', () => {
                this.progress = Math.max(0.0, this.progress - 0.08);
                this.manualStateLock = false;
            });
        }
        if (slider) {
            slider.addEventListener('input', (e) => {
                this.progress = parseFloat(e.target.value);
                this.manualStateLock = false;
            });
        }
        if (speedSel) {
            speedSel.addEventListener('change', (e) => {
                this.playbackSpeed = parseFloat(e.target.value);
            });
        }
        if (colormapSel) {
            colormapSel.addEventListener('change', (e) => {
                if (this.featureExtractor) {
                    this.featureExtractor.colormap = e.target.value;
                    this.updateFeatureMaps();
                }
            });
        }
        if (toggleTextures) {
            toggleTextures.addEventListener('change', (e) => {
                this.showFeatureTextures = e.target.checked;
            });
        }
        if (btnStatePrev && this.featureExtractor) {
            btnStatePrev.addEventListener('click', () => {
                const s = this.featureExtractor.states;
                const idx = s.findIndex(st => st.id === this.activeStateId);
                const prevIdx = (idx > 0) ? idx - 1 : s.length - 1;
                this.activeStateId = s[prevIdx].id;
                this.manualStateLock = true;
                this.updateStateInspector(this.activeStateId);
            });
        }
        if (btnStateNext && this.featureExtractor) {
            btnStateNext.addEventListener('click', () => {
                const s = this.featureExtractor.states;
                const idx = s.findIndex(st => st.id === this.activeStateId);
                const nextIdx = (idx < s.length - 1) ? idx + 1 : 0;
                this.activeStateId = s[nextIdx].id;
                this.manualStateLock = true;
                this.updateStateInspector(this.activeStateId);
            });
        }
        if (upload) {
            upload.addEventListener('change', (e) => {
                const file = e.target.files[0];
                if (file) {
                    const reader = new FileReader();
                    reader.onload = (ev) => {
                        const img = new Image();
                        img.onload = () => this.setCustomImage(img);
                        img.src = ev.target.result;
                    };
                    reader.readAsDataURL(file);
                }
            });
        }

        const getLogicalCoords = (e) => {
            const rect = this.canvas.getBoundingClientRect();
            return {
                x: ((e.clientX - rect.left) / rect.width) * this.layout.width,
                y: ((e.clientY - rect.top) / rect.height) * this.layout.height
            };
        };

        const findPartAt = (x, y) => this.interactiveParts.find(p =>
            x >= p.x && x <= p.x + p.w &&
            y >= p.y && y <= p.y + p.h
        ) || null;

        // Mouse hover interaction
        this.canvas.addEventListener('mousemove', (e) => {
            const pos = getLogicalCoords(e);
            this.mousePos = pos;
            this.hoveredPart = findPartAt(pos.x, pos.y);
            this.canvas.style.cursor = this.hoveredPart ? 'pointer' : 'default';
        });

        this.canvas.addEventListener('mouseleave', () => {
            this.hoveredPart = null;
        });

        // Click / tap interaction: locks active state in the inspector
        this.canvas.addEventListener('click', (e) => {
            const pos = getLogicalCoords(e);
            const targetPart = this.hoveredPart || findPartAt(pos.x, pos.y);
            if (targetPart) {
                if (targetPart.stateId) {
                    this.activeStateId = targetPart.stateId;
                    this.manualStateLock = true;
                    this.updateStateInspector(this.activeStateId);
                }
                if (targetPart.type === 'modal') {
                    if (window.MicroViews && window.MicroViews.openModal) {
                        window.MicroViews.openModal(targetPart.modalKey);
                    }
                }
            }
        });
    }

    startLoop() {
        const loop = (time) => {
            const dt = (time - this.lastTime) / 1000.0;
            this.lastTime = time;

            if (this.isPlaying) {
                this.progress += (dt / this.duration) * this.playbackSpeed;
                if (this.progress > 1.0) this.progress = 0.0;

                const slider = document.getElementById('cinema-progress-slider');
                if (slider) slider.value = this.progress.toFixed(3);

                if (!this.manualStateLock) {
                    this.syncStateWithProgress(this.progress);
                }
            }

            this.updateParticles(dt);
            this.render();
            requestAnimationFrame(loop);
        };
        requestAnimationFrame(loop);
    }

    syncStateWithProgress(p) {
        let newState = 'input';
        if (p < 0.12) newState = 'input';
        else if (p < 0.20) newState = 'p1';
        else if (p < 0.28) newState = 'p2';
        else if (p < 0.36) newState = 'p3';
        else if (p < 0.44) newState = 'p4';
        else if (p < 0.55) newState = 'p5';
        else if (p < 0.68) newState = 'concat1';
        else if (p < 0.80) newState = 'concat2';
        else if (p < 0.90) newState = 'pan_conv1';
        else newState = 'detect';

        if (newState !== this.activeStateId) {
            this.activeStateId = newState;
            this.updateStateInspector(this.activeStateId);
        }
    }

    /**
     * Update the Live State Image Transformation Inspector DOM below canvas (100% English)
     */
    updateStateInspector(stateId) {
        if (!this.featureExtractor || !this.featureMaps) return;

        const state = this.featureExtractor.states.find(s => s.id === stateId);
        if (!state) return;

        const titleEl = document.getElementById('active-state-title');
        const descEl = document.getElementById('active-state-desc');
        const opTagEl = document.getElementById('state-op-tag');
        const opCapEl = document.getElementById('state-op-caption');
        const featCapEl = document.getElementById('state-feature-caption');
        const resTagEl = document.getElementById('state-res-tag');
        const enExplEl = document.getElementById('state-en-expl');
        const kernelGrid = document.getElementById('state-kernel-grid');

        if (titleEl) titleEl.textContent = state.name + " [" + state.shape + "]";
        if (descEl) descEl.textContent = state.caption;
        if (opTagEl) opTagEl.textContent = "Operation: " + state.op;
        if (opCapEl) opCapEl.textContent = state.op;
        if (featCapEl) featCapEl.textContent = state.caption;
        if (resTagEl) resTagEl.textContent = state.shape.split('×')[0].trim() + " × " + (state.shape.split('×')[1] ? state.shape.split('×')[1].trim() : "");
        if (enExplEl) enExplEl.innerHTML = "<strong>Technical Mechanism:</strong> " + state.en;

        // 1. Draw Original Image
        const origCanvas = document.getElementById('canvas-state-original');
        if (origCanvas && this.currentImage) {
            const octx = origCanvas.getContext('2d');
            octx.clearRect(0, 0, 160, 160);
            octx.drawImage(this.currentImage, 0, 0, 160, 160);
        }

        // 2. Draw Transformed Feature Map
        const featCanvas = document.getElementById('canvas-state-feature');
        const stateMap = this.featureMaps[stateId] || this.featureMaps['p1'];
        if (featCanvas && stateMap && stateMap.main) {
            const fctx = featCanvas.getContext('2d');
            fctx.clearRect(0, 0, 160, 160);
            fctx.imageSmoothingEnabled = false;
            fctx.drawImage(stateMap.main, 0, 0, 160, 160);
        }

        // 3. Render 3x3 Kernel Grid
        if (kernelGrid) {
            kernelGrid.innerHTML = '';
            if (Array.isArray(state.kernel)) {
                state.kernel.forEach(row => {
                    const rDiv = document.createElement('div');
                    rDiv.className = 'kernel-mini-row';
                    row.forEach(val => {
                        const cell = document.createElement('span');
                        cell.className = 'kernel-mini-cell ' + (val > 0 ? 'pos' : (val < 0 ? 'neg' : 'zero'));
                        cell.textContent = (typeof val === 'number') ? (val > 0 ? "+" + val : val) : val;
                        rDiv.appendChild(cell);
                    });
                    kernelGrid.appendChild(rDiv);
                });
            } else {
                const badge = document.createElement('div');
                badge.className = 'kernel-fusion-badge';
                badge.textContent = state.kernel;
                kernelGrid.appendChild(badge);
            }
        }

        // 4. Render Multi-Channel Slices
        const slicesContainer = document.getElementById('state-channel-slices');
        if (slicesContainer && stateMap && stateMap.slices) {
            slicesContainer.innerHTML = '';
            const sliceLabels = ['Ch. 0 (Horizontal)', 'Ch. 1 (Vertical)', 'Ch. 2 (High Freq)', 'Ch. 3 (Diagonal)'];
            stateMap.slices.forEach((sCanvas, idx) => {
                const wrap = document.createElement('div');
                wrap.className = 'slice-item';
                
                const c = document.createElement('canvas');
                c.width = 48; c.height = 48;
                const cctx = c.getContext('2d');
                cctx.imageSmoothingEnabled = false;
                cctx.drawImage(sCanvas, 0, 0, 48, 48);

                const lbl = document.createElement('span');
                lbl.className = 'slice-lbl';
                lbl.textContent = `Ch ${idx}`;

                wrap.appendChild(c);
                wrap.appendChild(lbl);
                wrap.title = sliceLabels[idx];
                slicesContainer.appendChild(wrap);
            });
        }
    }

    updateParticles(dt) {
        this.particles.forEach(p => {
            p.t += dt * p.speed * this.playbackSpeed;
            if (p.t > 1.0) p.t = 0.0;
        });
    }

    // =========================================================================
    // MAIN RENDER LOOP: Clean White Theme
    // =========================================================================
    render() {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;
        ctx.clearRect(0, 0, w, h);

        // Clean White Paper Canvas
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);

        if (this.scalePulse > 0) {
            this.scalePulse = Math.max(0, this.scalePulse - 0.025);
        }

        ctx.save();
        ctx.scale(this.scale, this.scale);

        // Stage Containers
        this.drawStageContainers(ctx);

        // Stage 1: Backbone Column & 3D Isometric Tensor Cubes
        this.drawBackboneColumn(ctx);

        // Stage 2: Neck Feature Fusion (FPN Top-Down + PAN Bottom-Up)
        this.drawNeckColumn(ctx);

        // Stage 3: Head Column & Bounding Box Lock
        this.drawHeadColumn(ctx);

        // Stage 4: Animated Laser Energy Streams (P3, P4, P5 into Neck)
        this.drawEnergyStreams(ctx);

        // Interactive Hover HUD Tooltip
        if (this.hoveredPart) {
            this.drawHoverHUD(ctx, this.hoveredPart);
        }

        ctx.restore();
    }

    drawStageContainers(ctx) {
        // 1. Backbone Container (Purple Dashed)
        ctx.save();
        ctx.fillStyle = "rgba(245, 243, 255, 0.4)";
        ctx.strokeStyle = "rgba(168, 85, 247, 0.55)";
        ctx.setLineDash([6, 6]);
        ctx.lineWidth = 1.8;
        this.roundRect(ctx, 35, 65, 265, 750, 16);
        ctx.fill();
        ctx.stroke();

        // 2. Neck Container (Golden Highlighted)
        ctx.fillStyle = "rgba(254, 243, 199, 0.3)";
        ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
        ctx.setLineDash([6, 6]);
        this.roundRect(ctx, 340, 65, 515, 750, 18);
        ctx.fill();
        ctx.stroke();

        // 3. Head Container (Sky Blue Dashed)
        ctx.fillStyle = "rgba(240, 249, 255, 0.45)";
        ctx.strokeStyle = "rgba(2, 132, 199, 0.5)";
        ctx.setLineDash([6, 6]);
        this.roundRect(ctx, 875, 65, 225, 750, 16);
        ctx.fill();
        ctx.stroke();
        ctx.restore();

        // Stage Header Badges (Exact match to reference image)
        this.drawHeaderBadge(ctx, 167, 85, "Backbone (Outputs)", "#7c3aed", "#f3e8ff");
        this.drawHeaderBadge(ctx, 597, 85, "Neck (Highlighted Part)", "#b45309", "#fef3c7");
        this.drawHeaderBadge(ctx, 987, 85, "Head (Detect)", "#0369a1", "#e0f2fe");
    }

    drawHeaderBadge(ctx, cx, cy, text, color, bgColor) {
        ctx.save();
        ctx.font = "bold 13px 'Outfit', sans-serif";
        const tw = ctx.measureText(text).width;
        ctx.fillStyle = bgColor || "#ffffff";
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.4;
        this.roundRect(ctx, cx - tw / 2 - 14, cy - 14, tw + 28, 28, 8);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(text, cx, cy);
        ctx.restore();
    }

    // =========================================================================
    // 1. BACKBONE: 3D Isometric Tensor Cubes + Official SPPF & C2PSA Attention
    // =========================================================================
    drawBackboneColumn(ctx) {
        // Input Image (Official 640x640x3)
        const imgX = 65;
        const imgY = 102;
        ctx.drawImage(this.currentImage, imgX, imgY, 66, 66);
        ctx.strokeStyle = "#0284c7";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(imgX, imgY, 66, 66);

        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 12px 'Outfit', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("Input Image", imgX + 74, imgY + 26);
        ctx.fillStyle = "#0284c7";
        ctx.font = "10.5px 'Fira Code', monospace";
        ctx.fillText("640 × 640 × 3", imgX + 74, imgY + 44);

        // Arrow down to P1
        this.drawArrow(ctx, 98, 172, 98, 195, "#0284c7");

        const scale = (window.YOLO26_CONFIG && window.YOLO26_CONFIG.scales[this.activeScale]) || {
            cube_depth: 32,
            channels: { p1: 64, p2: 128, p3: 256, p4: 512, p5: 1024 }
        };
        const ch = scale.channels;
        const baseDepth = scale.cube_depth || 32;

        const cubes = [
            { id: "P1", key: "p1", label: "P1", shape: `128 × 128 × ${ch.p1}`, x: 95, y: 198, size: 36, depth: Math.round(baseDepth * 0.7), color: "#2e86de", time: 0.10, entersNeck: false },
            { id: "P2", key: "p2", label: "P2", shape: `64 × 64 × ${ch.p2}`,   x: 95, y: 278, size: 34, depth: Math.round(baseDepth * 0.85), color: "#10ac84", time: 0.18, entersNeck: false },
            { id: "P3", key: "p3", label: "P3", shape: `32 × 32 × ${ch.p3}`,   x: 95, y: 358, size: 32, depth: Math.round(baseDepth * 1.0), color: "#ff6b6b", time: 0.26, entersNeck: true },
            { id: "P4", key: "p4", label: "P4", shape: `16 × 16 × ${ch.p4}`,   x: 95, y: 442, size: 30, depth: Math.round(baseDepth * 1.15), color: "#feca57", time: 0.34, entersNeck: true },
            { id: "P5", key: "p5", label: "P5", shape: `8 × 8 × ${ch.p5}`,     x: 95, y: 526, size: 28, depth: Math.round(baseDepth * 1.3), color: "#8854d0", time: 0.42, entersNeck: true }
        ];

        cubes.forEach((c, idx) => {
            const isActive = (this.progress >= c.time - 0.08 && this.progress <= c.time + 0.14);
            const isHovered = this.hoveredPart && this.hoveredPart.id === c.id;
            const isScalePulsing = this.scalePulse > 0.05;
            const featCanvas = (this.featureMaps && this.featureMaps[c.key]) ? this.featureMaps[c.key].main : null;

            this.draw3DIsometricCube(ctx, c.x, c.y, c.size, c.size, c.depth, c.color, isActive || isHovered || isScalePulsing, featCanvas);

            // Label text (P1, P2, P3, P4, P5)
            ctx.fillStyle = c.color;
            ctx.font = "bold 15px 'Outfit', sans-serif";
            ctx.textAlign = "right";
            ctx.fillText(c.label, c.x - 42, c.y + c.size / 2 + 4);

            // Dimension text below cube
            ctx.fillStyle = "#334155";
            ctx.font = "9.5px 'Fira Code', monospace";
            ctx.textAlign = "center";
            ctx.fillText(c.shape, c.x + 10, c.y + c.size + 17);

            // Status Badge or Route Indicator
            if (!c.entersNeck) {
                ctx.fillStyle = "#f1f5f9";
                ctx.strokeStyle = "#cbd5e1";
                ctx.lineWidth = 1;
                this.roundRect(ctx, c.x + 44, c.y - 8, 80, 16, 4);
                ctx.fill();
                ctx.stroke();

                ctx.fillStyle = "#64748b";
                ctx.font = "8px 'Fira Code', monospace";
                ctx.textAlign = "center";
                ctx.fillText("Backbone Only", c.x + 84, c.y + 3);
            }

            // Arrow down to next cube
            if (idx < cubes.length - 1) {
                this.drawArrow(ctx, c.x + 10, c.y + c.size + 22, c.x + 10, cubes[idx+1].y - 8, "#94a3b8");
            }
        });

        // Arrow from P5 to SPPF
        this.drawArrow(ctx, 105, 574, 105, 612, "#94a3b8");

        // Layer 9: SPPF (Spatial Pyramid Pooling Fast)
        const isSppfActive = (this.progress >= 0.40 && this.progress <= 0.50);
        const isSppfHovered = this.hoveredPart && this.hoveredPart.id === 'sppf';
        ctx.save();
        ctx.fillStyle = isSppfHovered ? "#fce7f3" : "#ffffff";
        ctx.strokeStyle = (isSppfActive || isSppfHovered) ? "#db2777" : "#ec4899";
        ctx.lineWidth = (isSppfActive || isSppfHovered) ? 2.2 : 1.2;
        if (isSppfActive || isSppfHovered) {
            ctx.shadowColor = "#db2777";
            ctx.shadowBlur = 12;
        }
        this.roundRect(ctx, 55, 615, 185, 34, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#db2777";
        ctx.font = "bold 11px 'Outfit', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("🔺 L9: SPPF (k=5)", 65, 632);
        ctx.fillStyle = "#64748b";
        ctx.font = "9px 'Fira Code', monospace";
        ctx.fillText(`[8×8×${ch.p5}]`, 65, 643);

        // SPPF Dive Pill
        ctx.fillStyle = "#fdf2f8";
        ctx.strokeStyle = "#f472b6";
        ctx.lineWidth = 1;
        this.roundRect(ctx, 188, 622, 44, 18, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#db2777";
        ctx.font = "bold 8px 'Outfit', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("🔍 Zoom", 210, 634);
        ctx.restore();

        // Arrow from SPPF to C2PSA
        this.drawArrow(ctx, 147, 649, 147, 664, "#94a3b8");

        // Layer 10: C2PSA Attention Block
        const isC2psaActive = (this.progress >= 0.44 && this.progress <= 0.60);
        const isC2psaHovered = this.hoveredPart && this.hoveredPart.id === 'c2psa';
        ctx.save();
        ctx.fillStyle = isC2psaHovered ? "#ede9fe" : "#ffffff";
        ctx.strokeStyle = (isC2psaActive || isC2psaHovered) ? "#7c3aed" : "#8b5cf6";
        ctx.lineWidth = (isC2psaActive || isC2psaHovered) ? 2.4 : 1.4;
        if (isC2psaActive || isC2psaHovered) {
            ctx.shadowColor = "#7c3aed";
            ctx.shadowBlur = 16;
        }
        this.roundRect(ctx, 55, 665, 185, 36, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#7c3aed";
        ctx.font = "bold 10.5px 'Outfit', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("👁️ L10: C2PSA Attn", 63, 683);
        ctx.fillStyle = "#64748b";
        ctx.font = "9px 'Fira Code', monospace";
        ctx.fillText(`[8×8×${ch.p5}] ➔ Neck`, 63, 695);

        // C2PSA Dive Pill
        ctx.fillStyle = "#f5f3ff";
        ctx.strokeStyle = "#a78bfa";
        ctx.lineWidth = 1;
        this.roundRect(ctx, 188, 674, 44, 18, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#7c3aed";
        ctx.font = "bold 8px 'Outfit', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("🔍 Zoom", 210, 686);
        ctx.restore();
    }

    draw3DIsometricCube(ctx, x, y, width, height, depth, color, isPulsing, featureCanvas) {
        ctx.save();
        const isoAngle = Math.PI / 6; // 30 degrees isometric
        const dx = Math.cos(isoAngle) * depth * 0.6;
        const dy = Math.sin(isoAngle) * depth * 0.6;

        if (isPulsing) {
            ctx.shadowColor = color;
            ctx.shadowBlur = 16;
        }

        // FRONT FACE: Real Feature Map Texture
        if (this.showFeatureTextures && featureCanvas) {
            ctx.drawImage(featureCanvas, x, y, width, height);
            ctx.strokeStyle = isPulsing ? color : "#0f172a";
            ctx.lineWidth = isPulsing ? 2.5 : 1.2;
            ctx.strokeRect(x, y, width, height);
        } else {
            ctx.fillStyle = color;
            ctx.fillRect(x, y, width, height);
            ctx.strokeStyle = "#0f172a";
            ctx.lineWidth = 1.2;
            ctx.strokeRect(x, y, width, height);
        }

        // Top Face (Illuminated)
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + dx, y - dy);
        ctx.lineTo(x + width + dx, y - dy);
        ctx.lineTo(x + width, y);
        ctx.closePath();
        ctx.fillStyle = this.lightenHex(color, 25);
        ctx.fill();
        ctx.strokeStyle = "rgba(0,0,0,0.25)";
        ctx.lineWidth = 1.2;
        ctx.stroke();

        // Right Face (Shaded)
        ctx.beginPath();
        ctx.moveTo(x + width, y);
        ctx.lineTo(x + width + dx, y - dy);
        ctx.lineTo(x + width + dx, y + height - dy);
        ctx.lineTo(x + width, y + height);
        ctx.closePath();
        ctx.fillStyle = this.darkenHex(color, 25);
        ctx.fill();
        ctx.strokeStyle = "rgba(0,0,0,0.25)";
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.restore();
    }

    drawMiniIsometricCube(ctx, x, y, size, depth, color, label) {
        ctx.save();
        const isoAngle = Math.PI / 6;
        const dx = Math.cos(isoAngle) * depth * 0.55;
        const dy = Math.sin(isoAngle) * depth * 0.55;

        // Front Face
        ctx.fillStyle = color;
        ctx.fillRect(x, y, size, size);
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y, size, size);

        // Top Face
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + dx, y - dy);
        ctx.lineTo(x + size + dx, y - dy);
        ctx.lineTo(x + size, y);
        ctx.closePath();
        ctx.fillStyle = this.lightenHex(color, 25);
        ctx.fill();
        ctx.strokeStyle = "rgba(0,0,0,0.25)";
        ctx.stroke();

        // Right Face
        ctx.beginPath();
        ctx.moveTo(x + size, y);
        ctx.lineTo(x + size + dx, y - dy);
        ctx.lineTo(x + size + dx, y + size - dy);
        ctx.lineTo(x + size, y + size);
        ctx.closePath();
        ctx.fillStyle = this.darkenHex(color, 25);
        ctx.fill();
        ctx.strokeStyle = "rgba(0,0,0,0.25)";
        ctx.stroke();

        // Label below mini cube
        if (label) {
            ctx.fillStyle = "#1e293b";
            ctx.font = "bold 8px 'Fira Code', monospace";
            ctx.textAlign = "center";
            ctx.fillText(label, x + size / 2, y + size + 11);
        }
        ctx.restore();
    }

    // =========================================================================
    // 2. NECK: Exact 1:1 Match to Reference Diagram (internal part highlighted.png)
    // =========================================================================
    drawNeckColumn(ctx) {
        const scale = (window.YOLO26_CONFIG && window.YOLO26_CONFIG.scales[this.activeScale]) || {
            channels: { p1: 64, p2: 128, p3: 256, p4: 512, p5: 1024 }
        };
        const ch = scale.channels;

        // Colors matching reference diagram:
        // C3k2: Warm Orange (#ff9f43)
        // Upsample: Sky Blue (#54a0ff)
        // Concat: Soft Coral Pink (#ff7675)
        // Conv 3x3 s=2: Lavender Purple (#a29bfe)

        // ------------------ COLUMN 1: Left Track (Top-Down FPN) ------------------
        const c1X = 365;
        const w = 140;
        const h = 34;

        // Node 1: C3k2 (Top)
        this.drawNeckPill(ctx, c1X, 105, w, h, "C3k2", `8 × 8 × ${ch.p5}`, "#ff9f43", "#d35400", 0.48, "fpn_c3k2_top", 'p5');
        this.drawArrow(ctx, c1X + w / 2, 139, c1X + w / 2, 175, "#0f172a");

        // Node 2: Upsample
        this.drawNeckPill(ctx, c1X, 175, w, h, "Upsample", `16 × 16 × ${ch.p5}`, "#54a0ff", "#2980b9", 0.54, "fpn_up1", 'upsample1');
        this.drawArrow(ctx, c1X + w / 2, 209, c1X + w / 2, 245, "#0f172a");

        // Node 3: Concat (receives P4)
        this.drawNeckPill(ctx, c1X, 245, w, h, "Concat", `16 × 16 × ${ch.p5 + ch.p4}`, "#ff7675", "#c0392b", 0.60, "fpn_cat1", 'concat1');
        this.drawArrow(ctx, c1X + w / 2, 279, c1X + w / 2, 315, "#0f172a");

        // Node 4: C3k2
        this.drawNeckPill(ctx, c1X, 315, w, h, "C3k2", `16 × 16 × ${ch.p4}`, "#ff9f43", "#d35400", 0.65, "fpn_c3k2_mid1", 'c3k2_mid');
        this.drawArrow(ctx, c1X + w / 2, 349, c1X + w / 2, 385, "#0f172a");

        // Node 5: Upsample
        this.drawNeckPill(ctx, c1X, 385, w, h, "Upsample", `32 × 32 × ${ch.p4}`, "#54a0ff", "#2980b9", 0.70, "fpn_up2", 'upsample2');
        this.drawArrow(ctx, c1X + w / 2, 419, c1X + w / 2, 455, "#0f172a");

        // Node 6: Concat (receives P3)
        this.drawNeckPill(ctx, c1X, 455, w, h, "Concat", `32 × 32 × ${ch.p4 + ch.p3}`, "#ff7675", "#c0392b", 0.74, "fpn_cat2", 'concat2');
        this.drawArrow(ctx, c1X + w / 2, 489, c1X + w / 2, 525, "#0f172a");

        // Node 7: C3k2
        this.drawNeckPill(ctx, c1X, 525, w, h, "C3k2", `32 × 32 × ${ch.p3}`, "#ff9f43", "#d35400", 0.78, "fpn_c3k2_mid2", 'c3k2_low');

        // ------------------ COLUMN 2: Right Track (Bottom-Up PAN) ------------------
        const c2X = 580;

        // Top branch from top C3k2 into Conv 3x3 s=2
        this.drawElbowArrow(ctx, c1X + w, 122, c2X + w / 2, 122, c2X + w / 2, 175, "#0f172a");

        // Right Node 1: Conv 3x3 s=2
        this.drawNeckPill(ctx, c2X, 175, w, h, "Conv 3×3 (s=2)", `16 × 16 × ${ch.p5}`, "#a29bfe", "#6c5ce7", 0.81, "pan_conv1", 'pan_conv1');
        this.drawArrow(ctx, c2X + w / 2, 209, c2X + w / 2, 245, "#0f172a");

        // Right Node 2: Concat (receives from Left C3k2 Node 4)
        this.drawElbowArrow(ctx, c1X + w, 332, 545, 332, 545, 262, "#0f172a");
        this.drawArrow(ctx, 545, 262, c2X, 262, "#0f172a");
        this.drawNeckPill(ctx, c2X, 245, w, h, "Concat", `16 × 16 × ${ch.p5 + ch.p4}`, "#ff7675", "#c0392b", 0.84, "pan_concat1", 'concat1');
        this.drawArrow(ctx, c2X + w / 2, 279, c2X + w / 2, 315, "#0f172a");

        // Right Node 3: C3k2
        this.drawNeckPill(ctx, c2X, 315, w, h, "C3k2", `16 × 16 × ${ch.p4}`, "#ff9f43", "#d35400", 0.86, "pan_c3k2_1", 'c3k2_mid');
        this.drawArrow(ctx, c2X + w / 2, 349, c2X + w / 2, 385, "#0f172a");

        // Right Node 4: Conv 3x3 s=2
        this.drawNeckPill(ctx, c2X, 385, w, h, "Conv 3×3 (s=2)", `32 × 32 × ${ch.p4}`, "#a29bfe", "#6c5ce7", 0.88, "pan_conv2", 'pan_conv1');
        this.drawArrow(ctx, c2X + w / 2, 419, c2X + w / 2, 455, "#0f172a");

        // Right Node 5: Concat (receives from Left C3k2 Node 7)
        this.drawElbowArrow(ctx, c1X + w, 542, 545, 542, 545, 472, "#0f172a");
        this.drawArrow(ctx, 545, 472, c2X, 472, "#0f172a");
        this.drawNeckPill(ctx, c2X, 455, w, h, "Concat", `32 × 32 × ${ch.p4 + ch.p3}`, "#ff7675", "#c0392b", 0.90, "pan_concat2", 'concat2');
        this.drawArrow(ctx, c2X + w / 2, 489, c2X + w / 2, 525, "#0f172a");

        // Right Node 6: C3k2
        this.drawNeckPill(ctx, c2X, 525, w, h, "C3k2", `32 × 32 × ${ch.p3}`, "#ff9f43", "#d35400", 0.92, "pan_c3k2_2", 'c3k2_low');
        this.drawArrow(ctx, c2X + w / 2, 559, c2X + w / 2, 595, "#0f172a");

        // Right Node 7: Conv 3x3 s=2
        this.drawNeckPill(ctx, c2X, 595, w, h, "Conv 3×3 (s=2)", `64 × 64 × ${ch.p3}`, "#a29bfe", "#6c5ce7", 0.94, "pan_conv3", 'p5');
        this.drawArrow(ctx, c2X + w / 2, 629, c2X + w / 2, 665, "#0f172a");

        // Right Node 8: Concat
        this.drawNeckPill(ctx, c2X, 665, w, h, "Concat", `64 × 64 × ${ch.p3 + ch.p2}`, "#ff7675", "#c0392b", 0.95, "pan_concat3", 'concat1');
        this.drawArrow(ctx, c2X + w / 2, 699, c2X + w / 2, 730, "#0f172a");

        // Right Node 9: C3k2
        this.drawNeckPill(ctx, c2X, 730, w, h, "C3k2", `64 × 64 × ${ch.p2}`, "#ff9f43", "#d35400", 0.96, "pan_c3k2_3", 'p5');
    }

    drawNeckPill(ctx, x, y, w, h, title, shape, fillColor, strokeColor, activateTime, partId, stateKey) {
        ctx.save();
        const isLit = (this.progress >= activateTime - 0.05 && this.progress <= activateTime + 0.12);
        const isHovered = this.hoveredPart && this.hoveredPart.id === partId;

        ctx.fillStyle = fillColor;
        if (isLit || isHovered) {
            ctx.shadowColor = strokeColor;
            ctx.shadowBlur = 14;
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = 2.4;
        } else {
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = 1.4;
        }

        this.roundRect(ctx, x, y, w, h, 8);
        ctx.fill();
        ctx.stroke();

        const feat = (this.featureMaps && stateKey && this.featureMaps[stateKey]) ? this.featureMaps[stateKey].main : null;
        if (feat && this.showFeatureTextures) {
            const thumbSize = h - 8;
            ctx.drawImage(feat, x + 4, y + 4, thumbSize, thumbSize);
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1;
            ctx.strokeRect(x + 4, y + 4, thumbSize, thumbSize);
        }

        // Title text inside pill (bold, high contrast)
        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 13px 'Outfit', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(title, x + w / 2, y + h / 2);

        // Shape subtitle below pill (exactly matching reference diagram)
        ctx.fillStyle = "#334155";
        ctx.font = "9px 'Fira Code', monospace";
        ctx.textAlign = "center";
        ctx.fillText(shape, x + w / 2, y + h + 12);

        ctx.restore();
    }

    // =========================================================================
    // 3. HEAD: Official Detection Heads (Mint Green Boxes matching Reference)
    // =========================================================================
    drawHeadColumn(ctx) {
        const scale = (window.YOLO26_CONFIG && window.YOLO26_CONFIG.scales[this.activeScale]) || {
            channels: { p1: 64, p2: 128, p3: 256, p4: 512, p5: 1024 }
        };
        const ch = scale.channels;

        const hX = 895;
        const hW = 155;
        const hH = 42;

        const heads = [
            { id: "head_p5", label: "Detect (P5)", shape: `8 × 8 × ${ch.p5}`, y: 101, fromX: 505, fromY: 122, time: 0.52 },
            { id: "head_p4", label: "Detect (P4)", shape: `16 × 16 × ${ch.p4}`, y: 241, fromX: 720, fromY: 262, time: 0.86 },
            { id: "head_p3", label: "Detect (P3)", shape: `32 × 32 × ${ch.p3}`, y: 451, fromX: 720, fromY: 472, time: 0.92 },
            { id: "head_p2", label: "Detect (P2)", shape: `64 × 64 × ${ch.p2}`, y: 661, fromX: 720, fromY: 682, time: 0.96 }
        ];

        heads.forEach(h => {
            const isFiring = (this.progress >= h.time - 0.04);
            const isHovered = this.hoveredPart && this.hoveredPart.id === h.id;

            // Horizontal Arrow directly from Neck output into Detect box
            this.drawArrow(ctx, h.fromX, h.fromY, hX, h.fromY, "#0f172a");

            ctx.save();
            ctx.fillStyle = isFiring ? "#a7f3d0" : "#55efc4";
            if (isFiring || isHovered) {
                ctx.shadowColor = "#059669";
                ctx.shadowBlur = 16;
                ctx.strokeStyle = "#059669";
                ctx.lineWidth = 2.4;
            } else {
                ctx.strokeStyle = "#00b894";
                ctx.lineWidth = 1.4;
            }

            this.roundRect(ctx, hX, h.y, hW, hH, 10);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = "#0f172a";
            ctx.font = "bold 13.5px 'Outfit', sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(h.label, hX + hW / 2, h.y + 20);

            // Shape below Detect Box
            ctx.fillStyle = "#065f46";
            ctx.font = "9.5px 'Fira Code', monospace";
            ctx.fillText(h.shape, hX + hW / 2, h.y + 36);
            ctx.restore();
        });

        // YOLO26 Innovation Badges at bottom of Head
        this.drawFeaturePill(ctx, hX, 730, hW, 26, "🎯 DFL-Free: reg_max=1", "#059669", "#ecfdf5");
        this.drawFeaturePill(ctx, hX, 764, hW, 26, "⚡ NMS-Free End-to-End", "#0284c7", "#f0f9ff");
    }

    drawFeaturePill(ctx, x, y, w, h, text, color, bgColor) {
        ctx.save();
        ctx.fillStyle = bgColor;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.2;
        this.roundRect(ctx, x, y, w, h, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.font = "bold 10px 'Outfit', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(text, x + w / 2, y + h / 2);
        ctx.restore();
    }

    // =========================================================================
    // 4. CRYSTAL-CLEAR PASSINGS: 90-Degree Orthogonal Bus Routing (Zero Confusion)
    // =========================================================================
    drawEnergyStreams(ctx) {
        ctx.save();
        ctx.lineWidth = 2.0;

        const scale = (window.YOLO26_CONFIG && window.YOLO26_CONFIG.scales[this.activeScale]) || {
            channels: { p1: 64, p2: 128, p3: 256, p4: 512, p5: 1024 }
        };
        const ch = scale.channels;

        // ----------------- BUS WIRE 1: P5 / C2PSA -> Top C3k2 (Purple) -----------------
        // Starts at right of C2PSA (240, 683), bus lane x = 268, up to y = 122, right into C3k2 (365, 122)
        ctx.strokeStyle = "#8854d0";
        ctx.fillStyle = "#8854d0";
        ctx.beginPath();
        ctx.moveTo(240, 683);
        ctx.lineTo(268, 683);
        ctx.lineTo(268, 122);
        ctx.lineTo(365, 122);
        ctx.stroke();
        this.drawArrowHead(ctx, 365, 122, 0, "#8854d0");

        // Bottom lateral connection from C2PSA to Concat (P2)
        ctx.beginPath();
        ctx.moveTo(268, 683);
        ctx.lineTo(580, 683);
        ctx.stroke();
        this.drawArrowHead(ctx, 580, 683, 0, "#8854d0");

        // ----------------- BUS WIRE 2: P4 -> Concat (P4) (Amber Yellow) -----------------
        // Starts at right of P4 (195, 460), bus lane x = 290, up to y = 262, right into Concat (365, 262)
        ctx.strokeStyle = "#d97706";
        ctx.fillStyle = "#d97706";
        ctx.beginPath();
        ctx.moveTo(195, 460);
        ctx.lineTo(290, 460);
        ctx.lineTo(290, 262);
        ctx.lineTo(365, 262);
        ctx.stroke();
        this.drawArrowHead(ctx, 365, 262, 0, "#d97706");

        // Miniature Yellow 3D Cube at Concat Entry (matching reference diagram)
        this.drawMiniIsometricCube(ctx, 326, 252, 18, 10, "#feca57", `16×16×${ch.p4}`);

        // ----------------- BUS WIRE 3: P3 -> Concat (P3) (Coral Pink) -----------------
        // Starts at right of P3 (195, 375), bus lane x = 312, down to y = 472, right into Concat (365, 472)
        ctx.strokeStyle = "#ea580c";
        ctx.fillStyle = "#ea580c";
        ctx.beginPath();
        ctx.moveTo(195, 375);
        ctx.lineTo(312, 375);
        ctx.lineTo(312, 472);
        ctx.lineTo(365, 472);
        ctx.stroke();
        this.drawArrowHead(ctx, 365, 472, 0, "#ea580c");

        // Miniature Coral 3D Cube at Concat Entry (matching reference diagram)
        this.drawMiniIsometricCube(ctx, 326, 462, 18, 10, "#ff6b6b", `32×32×${ch.p3}`);

        ctx.restore();

        // Animate Traveling Laser Particles along EXACT Bus Wire Tracks
        this.particles.forEach(p => {
            let px = 0, py = 0, pColor = "#7c3aed";

            if (p.pathId === 0) {
                // Bus Wire 1: P5/C2PSA -> Top C3k2
                pColor = "#8854d0";
                if (p.t < 0.1) {
                    px = 240 + (p.t / 0.1) * (268 - 240);
                    py = 683;
                } else if (p.t < 0.8) {
                    px = 268;
                    py = 683 - ((p.t - 0.1) / 0.7) * (683 - 122);
                } else {
                    px = 268 + ((p.t - 0.8) / 0.2) * (365 - 268);
                    py = 122;
                }
            } else if (p.pathId === 1) {
                // Bus Wire 2: P4 -> Concat P4
                pColor = "#d97706";
                if (p.t < 0.2) {
                    px = 195 + (p.t / 0.2) * (290 - 195);
                    py = 460;
                } else if (p.t < 0.7) {
                    px = 290;
                    py = 460 - ((p.t - 0.2) / 0.5) * (460 - 262);
                } else {
                    px = 290 + ((p.t - 0.7) / 0.3) * (365 - 290);
                    py = 262;
                }
            } else if (p.pathId === 2) {
                // Bus Wire 3: P3 -> Concat P3
                pColor = "#ea580c";
                if (p.t < 0.25) {
                    px = 195 + (p.t / 0.25) * (312 - 195);
                    py = 375;
                } else if (p.t < 0.65) {
                    px = 312;
                    py = 375 + ((p.t - 0.25) / 0.4) * (472 - 375);
                } else {
                    px = 312 + ((p.t - 0.65) / 0.35) * (365 - 312);
                    py = 472;
                }
            } else if (p.pathId === 3) {
                // FPN Top-Down Spine (Column 1)
                pColor = "#0284c7";
                px = 435;
                py = 122 + p.t * (542 - 122);
            } else if (p.pathId === 4) {
                // FPN to PAN Lateral Flow
                pColor = "#ff7675";
                if (p.t < 0.4) {
                    px = 505 + (p.t / 0.4) * (545 - 505);
                    py = 332;
                } else if (p.t < 0.8) {
                    px = 545;
                    py = 332 - ((p.t - 0.4) / 0.4) * (332 - 262);
                } else {
                    px = 545 + ((p.t - 0.8) / 0.2) * (580 - 545);
                    py = 262;
                }
            } else if (p.pathId === 5) {
                // PAN Bottom-Up Spine (Column 2)
                pColor = "#7c3aed";
                px = 650;
                py = 192 + p.t * (747 - 192);
            } else {
                // Neck to Detect Heads
                pColor = "#059669";
                px = 720 + p.t * (895 - 720);
                py = 472;
            }

            ctx.save();
            ctx.shadowColor = pColor;
            ctx.shadowBlur = 10;
            ctx.fillStyle = pColor;
            ctx.beginPath();
            ctx.arc(px, py, 3.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
        });
    }

    drawArrowHead(ctx, x, y, angle, color) {
        ctx.save();
        ctx.fillStyle = color;
        const headLen = 7;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x - headLen * Math.cos(angle - Math.PI / 6), y - headLen * Math.sin(angle - Math.PI / 6));
        ctx.lineTo(x - headLen * Math.cos(angle + Math.PI / 6), y - headLen * Math.sin(angle + Math.PI / 6));
        ctx.closePath();
        ctx.fill();
        ctx.restore();
    }

    drawElbowArrow(ctx, x1, y1, x2, y2, x3, y3, color) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.lineTo(x3, y3);
        ctx.stroke();

        const angle = Math.atan2(y3 - y2, x3 - x2);
        this.drawArrowHead(ctx, x3, y3, angle, color);
        ctx.restore();
    }

    // =========================================================================
    // 5. EXPLAINER SIDEBAR (1:1 Exact Match to internal part highlighted.png)
    // =========================================================================
    drawExplainerSidebar(ctx) {
        const x = 1115;
        const y = 65;
        const w = 265;

        const scale = (window.YOLO26_CONFIG && window.YOLO26_CONFIG.scales[this.activeScale]) || {
            channels: { p1: 64, p2: 128, p3: 256, p4: 512, p5: 1024 }
        };
        const ch = scale.channels;

        // Card 1: Which outputs enter the Neck?
        this.drawReferenceCard(ctx, x, y, w, 205, "Which outputs enter the Neck?", "#e0f2fe", "#0284c7", [
            { num: "1", text: `P3 : 32 × 32 × ${ch.p3}`, color: "#0284c7" },
            { num: "2", text: `P4 : 16 × 16 × ${ch.p4}`, color: "#f59e0b" },
            { num: "3", text: `P5 : 8 × 8 × ${ch.p5}`, color: "#8854d0" }
        ], "These three feature maps from the backbone are the inputs to the Neck (highlighted part). P1 and P2 do not go directly into the upper part.");

        // Card 2: What happens inside the Neck?
        this.drawReferenceCard(ctx, x, y + 220, w, 310, "What happens inside the Neck?", "#f3e8ff", "#7c3aed", [
            { num: "1", text: `P5 is first refined by C3k2 (8 × 8 × ${ch.p5}).`, color: "#7c3aed" },
            { num: "2", text: `Then it is upsampled to 16×16 and concatenated with P4 (16 × 16 × ${ch.p4}).`, color: "#7c3aed" },
            { num: "3", text: `After C3k2, it is upsampled to 32×32 and concatenated with P3 (32 × 32 × ${ch.p3}).`, color: "#7c3aed" },
            { num: "4", text: "This gives three multi-scale features (32×32, 16×16, 8×8).", color: "#7c3aed" },
            { num: "5", text: "A bottom-up path (Conv s=2 + Concat + C3k2) is also used to fuse features.", color: "#7c3aed" },
            { num: "6", text: "Finally, features of sizes 64×64, 32×32, 16×16, and 8×8 go to Detect head.", color: "#7c3aed" }
        ]);

        // Card 3: Key Takeaways & YOLO2026 Innovations
        this.drawReferenceCard(ctx, x, y + 545, w, 205, "✔ Key Takeaway & YOLO26", "#ecfdf5", "#059669", [
            { num: "•", text: "Only P3, P4, and P5 from the backbone enter the Neck.", color: "#059669" },
            { num: "•", text: "The Neck fuses these features using upsample, downsample, and concat (multi-scale).", color: "#059669" },
            { num: "•", text: "The Neck outputs 4 feature maps: P2, P3, P4, P5 which go to the Detect head.", color: "#059669" },
            { num: "•", text: "DFL-Free (reg_max=1) & 100% NMS-Free End-to-End Hungarian matching.", color: "#059669" }
        ]);
    }

    drawReferenceCard(ctx, x, y, w, h, title, pillBg, pillColor, items, footerText) {
        ctx.save();
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#e2e8f0";
        ctx.lineWidth = 1.2;
        this.roundRect(ctx, x, y, w, h, 12);
        ctx.fill();
        ctx.stroke();

        // Header Title Pill (matching reference image)
        ctx.font = "bold 12px 'Outfit', sans-serif";
        const tw = ctx.measureText(title).width;
        ctx.fillStyle = pillBg;
        ctx.strokeStyle = pillColor;
        ctx.lineWidth = 1.2;
        this.roundRect(ctx, x + 12, y + 10, tw + 20, 24, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = pillColor;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(title, x + 22, y + 22);

        let curY = y + 46;
        items.forEach(it => {
            if (it.num === "•") {
                ctx.fillStyle = it.color;
                ctx.beginPath();
                ctx.arc(x + 18, curY + 4, 3, 0, Math.PI * 2);
                ctx.fill();

                ctx.fillStyle = "#1e293b";
                ctx.font = "10.5px 'Outfit', sans-serif";
                ctx.textAlign = "left";
                ctx.textBaseline = "alphabetic";
                curY = this.wrapText(ctx, it.text, x + 28, curY + 7, w - 38, 14);
                curY += 4;
            } else {
                ctx.fillStyle = it.color;
                ctx.beginPath();
                ctx.arc(x + 20, curY + 6, 8, 0, Math.PI * 2);
                ctx.fill();

                ctx.fillStyle = "#ffffff";
                ctx.font = "bold 8.5px 'Fira Code', monospace";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(it.num, x + 20, curY + 6);

                ctx.fillStyle = "#1e293b";
                ctx.font = "10.5px 'Outfit', sans-serif";
                ctx.textAlign = "left";
                ctx.textBaseline = "alphabetic";
                curY = this.wrapText(ctx, it.text, x + 34, curY + 10, w - 46, 14);
                curY += 4;
            }
        });

        if (footerText) {
            ctx.fillStyle = "#475569";
            ctx.font = "10px 'Outfit', sans-serif";
            ctx.textAlign = "left";
            ctx.textBaseline = "alphabetic";
            this.wrapText(ctx, footerText, x + 14, curY + 6, w - 28, 13.5);
        }

        ctx.restore();
    }

    // =========================================================================
    // 6. NARRATOR SUBTITLE BAR: Clean English Narration (Official 24 Layers)
    // =========================================================================
    drawNarratorSubtitles(ctx) {
        const p = this.progress;
        let enText = "";

        if (p < 0.20) {
            enText = "Backbone Stem & Shallow CSP (Layers 0-2): 640x640 input image enters Stride-2 Convolutions, downsampling to P1 (320x320) and P2 (160x160) to extract edges and gradient textures.";
        } else if (p < 0.45) {
            enText = "Backbone Multi-Scale & Attention (Layers 3-10): Layers generate P3 (80x80) and P4 (40x40). Layer 9 SPPF pools multi-scale context, and Layer 10 C2PSA applies Position-Sensitive Self-Attention to P5 (20x20).";
        } else if (p < 0.70) {
            enText = "Neck FPN Top-Down Path (Layers 11-16): Deep C2PSA semantics are upsampled x2 to fuse with Backbone P4 and P3, culminating in Layer 16 C3k2 feeding the P3 Small Detect Head.";
        } else if (p < 0.88) {
            enText = "Neck PAN Bottom-Up Path (Layers 17-22): Convolutions with stride 2 downsample fine spatial coordinates back up to fuse with intermediate FPN and C2PSA features, feeding P4 and P5 Detect Heads.";
        } else {
            enText = "Detect Head (Layer 23): DFL-Free decoupled regression branches predict continuous (x,y,w,h) coordinates with reg_max=1, while Hungarian one-to-one matching delivers instant NMS-Free detection!";
        }

        const barY = 825;
        ctx.save();
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#e2e8f0";
        ctx.lineWidth = 1.2;
        this.roundRect(ctx, 40, barY, 1340, 56, 12);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 13px 'Outfit', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("🎬 DIRECTOR NARRATION // " + enText, 60, barY + 32);
        ctx.restore();
    }

    // =========================================================================
    // 7. HOVER HUD TOOLTIP: Full Inspection on Hover (Clean Light HUD)
    // =========================================================================
    drawHoverHUD(ctx, part) {
        ctx.save();
        const tipW = 340;
        const tipH = 95;
        let tipX = part.x + part.w + 15;
        let tipY = part.y - 10;

        if (tipX + tipW > this.layout.width - 20) {
            tipX = part.x - tipW - 15;
        }
        if (tipY + tipH > this.layout.height - 20) {
            tipY = (this.layout.height - 20) - tipH;
        }

        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#94a3b8";
        ctx.lineWidth = 1.5;
        ctx.shadowColor = "rgba(0, 0, 0, 0.12)";
        ctx.shadowBlur = 18;
        this.roundRect(ctx, tipX, tipY, tipW, tipH, 10);
        ctx.fill();
        ctx.stroke();

        ctx.shadowBlur = 0;
        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 13px 'Outfit', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("🔍 " + part.title, tipX + 14, tipY + 24);

        ctx.fillStyle = "#475569";
        ctx.font = "11px 'Outfit', sans-serif";
        this.wrapText(ctx, part.desc, tipX + 14, tipY + 44, tipW - 28, 15);

        if (part.type === 'modal') {
            ctx.fillStyle = "#4f46e5";
            ctx.font = "bold 10px 'Fira Code', monospace";
            ctx.fillText("💡 Click to inspect internal micro-architecture", tipX + 14, tipY + tipH - 12);
        } else {
            ctx.fillStyle = "#0284c7";
            ctx.font = "bold 10px 'Fira Code', monospace";
            ctx.fillText("💡 Click to lock state in the Live Image Inspector below", tipX + 14, tipY + tipH - 12);
        }

        ctx.restore();
    }

    drawArrow(ctx, fromX, fromY, toX, toY, color) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 1.8;

        ctx.beginPath();
        ctx.moveTo(fromX, fromY);
        ctx.lineTo(toX, toY);
        ctx.stroke();

        const angle = Math.atan2(toY - fromY, toX - fromX);
        const headLen = 6;
        ctx.beginPath();
        ctx.moveTo(toX, toY);
        ctx.lineTo(toX - headLen * Math.cos(angle - Math.PI / 6), toY - headLen * Math.sin(angle - Math.PI / 6));
        ctx.lineTo(toX - headLen * Math.cos(angle + Math.PI / 6), toY - headLen * Math.sin(angle + Math.PI / 6));
        ctx.closePath();
        ctx.fill();
        ctx.restore();
    }

    roundRect(ctx, x, y, w, h, r) {
        ctx.beginPath();
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + r);
        ctx.lineTo(x + w, y + h - r);
        ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        ctx.lineTo(x + r, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - r);
        ctx.lineTo(x, y + r);
        ctx.quadraticCurveTo(x, y, x + r, y);
        ctx.closePath();
    }

    wrapText(ctx, text, x, y, maxWidth, lineHeight) {
        if (!text) return y;
        const words = text.split(' ');
        let line = '';
        for (let n = 0; n < words.length; n++) {
            const testLine = line + words[n] + ' ';
            const metrics = ctx.measureText(testLine);
            if (metrics.width > maxWidth && n > 0) {
                ctx.fillText(line, x, y);
                line = words[n] + ' ';
                y += lineHeight;
            } else {
                line = testLine;
            }
        }
        ctx.fillText(line, x, y);
        return y + lineHeight;
    }

    lightenHex(hex, percent) {
        return hex;
    }

    darkenHex(hex, percent) {
        return "rgba(0, 0, 0, 0.15)";
    }
}

// Global Export
if (typeof window !== "undefined") {
    window.YOLO26CinematicStage = YOLO26CinematicStage;
}
