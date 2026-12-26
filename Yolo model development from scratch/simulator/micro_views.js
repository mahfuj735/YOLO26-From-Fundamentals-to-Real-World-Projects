/**
 * YOLO26 Micro-Architecture Deep Dive Simulators
 * Provides interactive, animated internal inspections for:
 * 1. C3k2 Block (Dual-Kernel CSP with Bottlenecks)
 * 2. C2PSA Block (Position-Sensitive Self-Attention)
 * 3. SPPF Block (Multi-Scale Spatial Pooling Cascade)
 * 4. DFL-Free Detect Head (The 2026 Regression Revolution vs Old 16-bin DFL)
 */

const MicroViews = {
    currentActiveView: null,

    init() {
        this.bindEvents();
    },

    bindEvents() {
        const modal = document.getElementById('micro-modal');
        const closeBtn = document.getElementById('modal-close-btn');
        if (closeBtn && modal) {
            closeBtn.addEventListener('click', () => this.closeModal());
            modal.addEventListener('click', (e) => {
                if (e.target === modal) this.closeModal();
            });
        }

        // Close on ESC key
        window.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') this.closeModal();
        });
    },

    openModal(targetType, layerData) {
        const modal = document.getElementById('micro-modal');
        const titleElem = document.getElementById('modal-title');
        const subtitleElem = document.getElementById('modal-subtitle');
        const contentElem = document.getElementById('modal-body');

        if (!modal || !contentElem) return;

        this.currentActiveView = targetType;
        modal.classList.add('active');

        switch(targetType) {
            case 'c3k2':
                titleElem.innerHTML = `<span class="neon-icon">⚡</span> C3k2 Internal Block Mechanism <span class="badge">Layer ${layerData ? layerData.id : ''}</span>`;
                subtitleElem.textContent = "Dual-Kernel Cross Stage Partial network with Channel Chunking & Residual Bottlenecks";
                contentElem.innerHTML = this.renderC3k2Template(layerData);
                this.initC3k2Interactivity();
                break;

            case 'c2psa':
                titleElem.innerHTML = `<span class="neon-icon">👁️</span> C2PSA Position-Sensitive Attention <span class="badge">Layer 10 (Peak)</span>`;
                subtitleElem.textContent = "Multi-Head Spatial Self-Attention: Modeling Long-Range Context with Q, K, V Matrix Projection";
                contentElem.innerHTML = this.renderC2PSATemplate(layerData);
                this.initC2PSAInteractivity();
                break;

            case 'sppf':
                titleElem.innerHTML = `<span class="neon-icon">🔺</span> SPPF (Spatial Pyramid Pooling Fast) <span class="badge">Layer 9</span>`;
                subtitleElem.textContent = "Multi-Scale Receptive Field Expansion via Cascaded 5x5 Max-Pooling Kernels";
                contentElem.innerHTML = this.renderSPPFTemplate(layerData);
                this.initSPPFInteractivity();
                break;

            case 'head':
            case 'dfl':
                titleElem.innerHTML = `<span class="neon-icon">🎯</span> The YOLO26 DFL-Free Detect Head <span class="badge">Layer 23 (Output)</span>`;
                subtitleElem.textContent = "Interactive Comparison: Direct Continuous Regression (YOLO26) vs 16-Bin Distribution (Old YOLO)";
                contentElem.innerHTML = this.renderDFLTemplate(layerData);
                this.initDFLInteractivity();
                break;

            default:
                contentElem.innerHTML = `<p class="text-muted">No micro-view available for this component.</p>`;
        }

        if (window.MathJax && typeof window.MathJax.typesetPromise === 'function') {
            window.MathJax.typesetPromise([contentElem]).catch(() => {});
        }
    },

    closeModal() {
        const modal = document.getElementById('micro-modal');
        if (modal) modal.classList.remove('active');
        this.currentActiveView = null;
    },

    // =========================================================================
    // 1. C3k2 INTERACTIVE VIEW
    // =========================================================================
    renderC3k2Template(layer) {
        const inC = layer && layer.inShape ? layer.inShape[0] : 256;
        const outC = layer && layer.outShape ? layer.outShape[0] : 256;
        const hiddenC = Math.floor(outC * 0.5);

        return `
        <div class="micro-diagram c3k2-container">
            <div class="c3k2-explanation-card">
                <div class="badge-row">
                    <span class="pill cyan">Input: ${inC} Channels</span>
                    <span class="pill purple">Hidden: ${hiddenC} Channels</span>
                    <span class="pill green">Output: ${outC} Channels</span>
                </div>
                <p class="desc">
                    <strong>Internal Working Mechanics:</strong> The input tensor is initially split into two pathways via a $1\times 1$ convolution. 
                    <strong>Path A:</strong> Bypasses directly unchanged as an identity shortcut connection. 
                    <strong>Path B:</strong> Traverses $n$ bottleneck units ($3\times 3$ Conv $\to 3\times 3$ Conv) with residual feature addition. 
                    Finally, both pathways are concatenated along channels and projected to the output dimension.
                </p>
            </div>

            <div class="interactive-diagram-canvas">
                <div class="flow-step input-node">
                    <div class="tensor-box">
                        <span class="dim">X [${inC}, H, W]</span>
                        <span class="lbl">Input Feature</span>
                    </div>
                </div>

                <div class="flow-arrow-down">⬇️ 1x1 Conv (Split to 2x ${hiddenC})</div>

                <div class="c3k2-split-branches">
                    <!-- Branch 1: Identity Bypass -->
                    <div class="branch branch-identity">
                        <div class="branch-label">⚡ Branch A (Identity Bypass)</div>
                        <div class="tensor-wire">
                            <span class="wire-pulse"></span>
                        </div>
                        <div class="tensor-box hollow">
                            <span class="dim">[${hiddenC}, H, W]</span>
                            <span class="lbl">Direct Shortcut (No Params)</span>
                        </div>
                    </div>

                    <!-- Branch 2: Bottlenecks -->
                    <div class="branch branch-bottlenecks">
                        <div class="branch-label">🔄 Branch B (${layer && layer.args && layer.args[1] ? 'c3k=True' : 'Dual-Kernel'} Bottlenecks)</div>
                        <div class="bottleneck-unit">
                            <div class="unit-box">
                                <span class="op">Conv 3x3</span>
                                <span class="detail">Depthwise Feature Filter</span>
                            </div>
                            <div class="arrow-mini">⬇️</div>
                            <div class="unit-box">
                                <span class="op">Conv 3x3</span>
                                <span class="detail">Spatial Pattern Mixer</span>
                            </div>
                            <div class="residual-indicator">
                                <span class="symbol">⊕</span> Residual Shortcut Loop (X + F(X))
                            </div>
                        </div>
                        <div class="tensor-box filled">
                            <span class="dim">[${hiddenC}, H, W]</span>
                            <span class="lbl">Refined Representation</span>
                        </div>
                    </div>
                </div>

                <div class="flow-arrow-down">⬇️ Concatenate [Branch A, Branch B] (Total ${hiddenC * 2} Ch)</div>

                <div class="flow-step output-node">
                    <div class="tensor-box final">
                        <span class="dim">Conv 1x1 ➔ Y [${outC}, H, W]</span>
                        <span class="lbl">Final C3k2 Output</span>
                    </div>
                </div>
            </div>

            <div class="interactive-controls-row">
                <button class="btn btn-sm btn-outline" id="c3k2-pulse-btn">
                    ▶️ Simulate Data Packet Flow
                </button>
                <span class="hint-text">C3k2 ensures gradient flow stability and cuts down 40% memory latency compared to regular convolutions!</span>
            </div>
        </div>`;
    },

    initC3k2Interactivity() {
        const pulseBtn = document.getElementById('c3k2-pulse-btn');
        if (pulseBtn) {
            pulseBtn.addEventListener('click', () => {
                const wires = document.querySelectorAll('.tensor-wire, .bottleneck-unit');
                wires.forEach(w => {
                    w.classList.add('flash-glow');
                    setTimeout(() => w.classList.remove('flash-glow'), 1200);
                });
            });
        }
    },

    // =========================================================================
    // 2. C2PSA (POSITION-SENSITIVE ATTENTION) INTERACTIVE VIEW
    // =========================================================================
    renderC2PSATemplate(layer) {
        return `
        <div class="micro-diagram c2psa-container">
            <div class="c2psa-explanation-card">
                <div class="badge-row">
                    <span class="pill pink">Layer 10 (Peak)</span>
                    <span class="pill cyan">Multi-Head: 4 Heads</span>
                    <span class="pill yellow">Spatial Dimension: 20x20 = 400 Tokens</span>
                </div>
                <p class="desc">
                    <strong>Why C2PSA is Essential:</strong> At the deepest stage of the backbone, target objects can span extreme scales and appear anywhere in the image. 
                    C2PSA projects feature maps into $Q$ (Query), $K$ (Key), and $V$ (Value) token representations. 
                    <strong>Click any cell in the interactive grid below</strong> to inspect how an individual spatial token generates global self-attention weights across the entire feature space!
                </p>
            </div>

            <div class="attention-interactive-sandbox">
                <div class="sandbox-left">
                    <div class="panel-header">
                        <span>Spatial Feature Grid (20x20 Tokens)</span>
                        <span class="tag">Click any cell to query attention!</span>
                    </div>
                    <div class="token-grid" id="c2psa-token-grid">
                        <!-- Generated via JavaScript -->
                    </div>
                    <div class="grid-legend">
                        <span class="leg-item"><span class="box q-box"></span> Query Cell (Selected)</span>
                        <span class="leg-item"><span class="box high-attn"></span> High Attention Weight</span>
                        <span class="leg-item"><span class="box low-attn"></span> Low Background Context</span>
                    </div>
                </div>

                <div class="sandbox-right">
                    <div class="math-card">
                        <div class="math-title">📐 Scaled Dot-Product Attention Formula</div>
                        <div class="formula-box">
                            $$\\text{Attention}(Q, K, V) = \\text{Softmax}\\left( \\frac{Q K^T}{\\sqrt{d_k}} \\right) V$$
                        </div>
                        <div class="dynamic-metrics" id="attn-metrics">
                            <div class="metric-line">
                                <span class="k">Query Index:</span> <span class="v" id="m-q-idx">Cell #184 (Center Object)</span>
                            </div>
                            <div class="metric-line">
                                <span class="k">Peak Attention Score:</span> <span class="v neon-green" id="m-peak-score">0.892 (Target Correlation)</span>
                            </div>
                            <div class="metric-line">
                                <span class="k">Long-Range Dependency:</span> <span class="v" id="m-dep-status">Cross-Image Global Link Established</span>
                            </div>
                        </div>
                        <div class="c2psa-flow-steps">
                            <div class="mini-step">1. 1x1 Conv ➔ $Q, K, V$ Projections ($C=1024$)</div>
                            <div class="mini-step">2. Dot Product $Q \\cdot K^T$ generates $400 \\times 400$ Affinity Matrix</div>
                            <div class="mini-step">3. Softmax normalizes weights to probability distribution</div>
                            <div class="mini-step">4. Weighted sum with $V$ + Feed-Forward Network (FFN) + Residual</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>`;
    },

    initC2PSAInteractivity() {
        const grid = document.getElementById('c2psa-token-grid');
        const qIdxElem = document.getElementById('m-q-idx');
        const peakElem = document.getElementById('m-peak-score');
        if (!grid) return;

        // Render 10x10 representation (100 cells for clarity)
        grid.innerHTML = '';
        const size = 10;
        let selectedIdx = 44; // middle

        for (let i = 0; i < size * size; i++) {
            const cell = document.createElement('div');
            cell.className = 'grid-cell';
            cell.dataset.idx = i;
            grid.appendChild(cell);

            cell.addEventListener('click', () => {
                selectedIdx = i;
                updateGridAttn(selectedIdx);
            });
        }

        function updateGridAttn(target) {
            const cells = grid.querySelectorAll('.grid-cell');
            const targetRow = Math.floor(target / size);
            const targetCol = target % size;

            cells.forEach((c, idx) => {
                const r = Math.floor(idx / size);
                const col = idx % size;
                c.className = 'grid-cell';

                if (idx === target) {
                    c.classList.add('selected-q');
                } else {
                    const dist = Math.hypot(r - targetRow, col - targetCol);
                    // Add some synthetic target correlation hotspots
                    const isHotspot = (Math.abs(r - targetRow) <= 2 && Math.abs(col - targetCol) <= 3) || 
                                      (r === targetRow) || (col === targetCol);
                    
                    if (isHotspot && dist < 3.5) {
                        c.classList.add('attn-high');
                    } else if (dist < 5.0) {
                        c.classList.add('attn-mid');
                    } else {
                        c.classList.add('attn-low');
                    }
                }
            });

            if (qIdxElem) qIdxElem.textContent = `Cell #${target} (Row ${targetRow + 1}, Col ${targetCol + 1})`;
            if (peakElem) peakElem.textContent = (0.75 + Math.random() * 0.22).toFixed(3) + ' (Global Receptive Focus)';
        }

        updateGridAttn(selectedIdx);
    },

    // =========================================================================
    // 3. SPPF (SPATIAL PYRAMID POOLING FAST) INTERACTIVE VIEW
    // =========================================================================
    renderSPPFTemplate(layer) {
        return `
        <div class="micro-diagram sppf-container">
            <div class="sppf-card">
                <div class="badge-row">
                    <span class="pill yellow">Layer 9</span>
                    <span class="pill cyan">Kernel Size: 5x5 Max-Pool</span>
                    <span class="pill green">4-Way Channel Concat</span>
                </div>
                <p class="desc">
                    <strong>The Mechanics of SPPF:</strong> Detecting objects of disparate scales requires multiple receptive field sizes. 
                    Traditional SPP performed parallel $5\\times 5$, $9\\times 9$, and $13\\times 13$ max-pooling, which was computationally expensive. 
                    <strong>YOLO26 cascades three consecutive $5\\times 5$ max-pooling operations</strong>—mathematically equivalent to $9\\times 9$ and $13\\times 13$ kernels while cutting computational latency in half!
                </p>
            </div>

            <div class="sppf-cascade-visualizer">
                <div class="pool-stream">
                    <div class="pool-node input-p">
                        <span class="n-title">Base Feature (X)</span>
                        <span class="n-dim">1024 Channels</span>
                        <div class="kernel-tag">Conv 1x1 (512 Ch)</div>
                    </div>
                    <div class="split-fork">
                        <span class="stream-line"></span>
                    </div>
                </div>

                <div class="parallel-streams">
                    <div class="stream-branch">
                        <div class="b-box stage-0">Branch 0: Direct X</div>
                        <span class="equiv-tag">Equivalent to 1x1</span>
                    </div>
                    <div class="stream-branch">
                        <div class="b-box stage-1">MaxPool (k=5)</div>
                        <span class="equiv-tag">Equivalent to 5x5 RF</span>
                    </div>
                    <div class="stream-branch">
                        <div class="b-box stage-2">MaxPool (k=5)</div>
                        <span class="equiv-tag">Equivalent to 9x9 RF</span>
                    </div>
                    <div class="stream-branch">
                        <div class="b-box stage-3">MaxPool (k=5)</div>
                        <span class="equiv-tag">Equivalent to 13x13 RF</span>
                    </div>
                </div>

                <div class="concat-funnel">
                    ⬇️ Concat [Branch 0, 1, 2, 3] ➔ Total 2048 Channels ➔ Conv 1x1 ➔ 1024 Channels
                </div>
            </div>
        </div>`;
    },

    initSPPFInteractivity() {},

    // =========================================================================
    // 4. DFL-FREE DETECT HEAD REVOLUTION (YOLO26's CORE NOVELTY)
    // =========================================================================
    renderDFLTemplate(layer) {
        return `
        <div class="micro-diagram dfl-container">
            <div class="dfl-header-card">
                <div class="badge-row">
                    <span class="pill red">The 2026 Core Revolution</span>
                    <span class="pill green">reg_max = 1 (DFL Eliminated!)</span>
                    <span class="pill purple">End-to-End NMS-Free</span>
                </div>
                <p class="desc">
                    <strong>The Elimination of DFL (The Paradigm Shift):</strong><br>
                    YOLOv8 and YOLO11 required 16 discrete probability bins per bounding box boundary ($16 \\times 4 = 64$ channels) evaluated via Softmax and integral operations. 
                    This caused severe memory bandwidth bottlenecks and quantization degradation on edge devices. 
                    <strong>YOLO26 eliminates DFL entirely in favor of direct continuous regression ($x, y, w, h$)</strong>—delivering up to 43% faster CPU inference and zero post-processing latency!
                </p>
            </div>

            <div class="dfl-comparison-widget">
                <!-- Old YOLO Box -->
                <div class="compare-side old-yolo">
                    <div class="side-title">
                        <span class="cross">❌</span> Traditional YOLO (v8 / 11) with DFL
                    </div>
                    <div class="side-body">
                        <div class="channel-count">Channels per Anchor: <span class="badge-num red">64 Channels (16 bins x 4)</span></div>
                        <div class="bin-histogram-container">
                            <span class="hist-label">Probability Distribution for single coordinate (16 Softmax Bins):</span>
                            <div class="histogram-bars" id="old-dfl-bars">
                                <!-- Bars populated by JS -->
                            </div>
                        </div>
                        <div class="calc-box">
                            $$\\text{Coordinate} = \\sum_{i=0}^{15} i \\times \\text{Softmax}(P_i)$$
                            <span class="warn-badge">⚠️ Heavy Softmax & Float32 Integral in Post-Processing</span>
                        </div>
                    </div>
                </div>

                <!-- YOLO26 Box -->
                <div class="compare-side yolo26-new">
                    <div class="side-title">
                        <span class="check">✨</span> YOLO26 (DFL-Free & NMS-Free)
                    </div>
                    <div class="side-body">
                        <div class="channel-count">Channels per Anchor: <span class="badge-num green">4 Direct Continuous Values</span></div>
                        <div class="direct-regression-visual">
                            <div class="reg-val-card">
                                <span class="val-title">Continuous Offset:</span>
                                <span class="val-num" id="yolo26-reg-val">Δx = +0.428, Δy = -0.150</span>
                            </div>
                            <div class="reg-val-card">
                                <span class="val-title">Decoded Coordinate:</span>
                                <span class="val-num neon-green" id="yolo26-decoded-coord">X = Grid_x + 0.428 × Stride</span>
                            </div>
                        </div>
                        <div class="calc-box highlight">
                            $$\\text{Direct Continuous Output: } (x, y, w, h)$$
                            <span class="success-badge">✅ reg_max=1 ➔ Zero Memory Overhead & Native INT8 Speed</span>
                        </div>
                    </div>
                </div>
            </div>

            <div class="interactive-slider-container">
                <label for="coord-slider">Interactive Coordinate Position Scrubber: </label>
                <input type="range" id="coord-slider" min="0" max="15" step="0.1" value="6.5">
                <span id="slider-val-readout" class="badge">Target Offset: 6.5</span>
            </div>
        </div>`;
    },

    initDFLInteractivity() {
        const slider = document.getElementById('coord-slider');
        const readout = document.getElementById('slider-val-readout');
        const barsContainer = document.getElementById('old-dfl-bars');
        const yolo26Val = document.getElementById('yolo26-reg-val');
        const yolo26Dec = document.getElementById('yolo26-decoded-coord');

        if (!slider || !barsContainer) return;

        const updateDFLComparison = (val) => {
            const target = parseFloat(val);
            if (readout) readout.textContent = `Target Offset: ${target.toFixed(2)}`;

            // Render 16 softmax bins (Gaussian distribution centered at target)
            barsContainer.innerHTML = '';
            const sigma = 1.2;
            let sum = 0;
            const probs = [];

            for (let i = 0; i < 16; i++) {
                const p = Math.exp(-Math.pow(i - target, 2) / (2 * sigma * sigma));
                probs.push(p);
                sum += p;
            }

            probs.forEach((p, i) => {
                const normP = (p / sum);
                const bar = document.createElement('div');
                bar.className = 'hist-bar';
                bar.style.height = `${Math.max(normP * 100, 4)}%`;
                bar.title = `Bin ${i}: ${(normP * 100).toFixed(1)}%`;
                barsContainer.appendChild(bar);
            });

            if (yolo26Val) {
                yolo26Val.textContent = `Direct Value = ${target.toFixed(3)}`;
            }
            if (yolo26Dec) {
                yolo26Dec.textContent = `X = Grid_x + (${target.toFixed(3)}) × Stride`;
            }
        };

        slider.addEventListener('input', (e) => updateDFLComparison(e.target.value));
        updateDFLComparison(slider.value);
    }
};

// Global export
if (typeof window !== "undefined") {
    window.MicroViews = MicroViews;
}
