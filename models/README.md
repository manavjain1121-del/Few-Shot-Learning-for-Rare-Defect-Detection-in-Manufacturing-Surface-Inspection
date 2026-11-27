# Few-Shot Learning for Rare Defect Detection in Manufacturing Surface Inspection

A PyTorch research implementation combining **Multi-Scale Spatial Prototypical Networks**, **Cosine Metric Learning**, and **Patch-Level Grad-CAM Localization** for detecting rare industrial surface defects from only $K \in \{1, 3, 5\}$ labeled examples.

---

## 1. Problem Statement
In real-world manufacturing lines (aerospace alloys, PCB AOI, woven carbon composites), normal ("nominal") samples are abundant, whereas critical failure modes (hairline fatigue cracks, micro-pitting, solder bridges, weave delamination) occur at rates below $0.05\%$. Standard supervised CNNs/ViTs overfit severely when trained on $1\text{--}5$ defective samples per class, while purely unsupervised anomaly detectors cannot classify *which* rare defect occurred.

This project solves **joint rare-defect classification and pixel-level localization** via episodic meta-learning over multi-scale spatial feature maps.

---

## 2. Project Architecture

```text
python_fsl_defect_inspection/
├── config.py                            # Hyperparameters, N-way K-shot & metric settings
├── requirements.txt                     # PyTorch, torchvision, timm, OpenCV, scikit-learn
├── data/
│   ├── synthetic_surface_generator.py   # Procedural industrial surface + pixel mask generator
│   └── episodic_sampler.py              # N-way K-shot Q-query PyTorch EpisodeSampler
├── models/
│   ├── backbone.py                      # Multi-scale WideResNet-50 / ConvNeXt feature extractor
│   ├── prototypical_net.py              # Spatial Patch ProtoNet (Cosine / Euclidean / Mahalanobis)
│   └── gradcam_localizer.py             # Prototype-similarity Grad-CAM & bounding-box extraction
├── train_meta.py                        # Episodic meta-training with Focal + Cosine Margin Loss
├── evaluate.py                          # Image AUROC, Pixel AUROC, AUPRO, F1-max, K-shot ablations
├── infer.py                             # Single-image & folder inference with heatmap overlays
└── tests/
    └── test_fsl_pipeline.py             # Unit tests for episode sampling, prototypes & metrics
```

---

## 3. Quickstart

### Step 1: Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Generate Benchmark Surface Dataset (or point to MVTec AD / NEU-CLS)
```bash
python data/synthetic_surface_generator.py --out_dir ./dataset --samples_per_class 40
```

### Step 3: Run Episodic Meta-Training (5-Way 5-Shot)
```bash
python train_meta.py --data_dir ./dataset --n_way 5 --k_shot 5 --q_query 5 --epochs 60
```

### Step 4: Evaluate Few-Shot Performance (1-Shot vs 3-Shot vs 5-Shot)
```bash
python evaluate.py --data_dir ./dataset --checkpoint ./checkpoints/best_protonet.pt
```

### Step 5: Run Single-Image Defect Inspection
```bash
python infer.py \
  --image ./dataset/hairline_crack/sample_0001.png \
  --support_dir ./dataset \
  --checkpoint ./checkpoints/best_protonet.pt \
  --k_shot 5 \
  --out_path ./outputs/inspection_overlay.png
```

### Step 6: Run Unit Tests
```bash
pytest -v tests/test_fsl_pipeline.py
```

---

## 4. Mathematical Formulation

1. **Multi-Scale Spatial Embedding**: Given an image $x \in \mathbb{R}^{3 \times H \times W}$, the backbone extracts intermediate feature maps $F_2 \in \mathbb{R}^{C_2 \times H/8 \times W/8}$ and $F_3 \in \mathbb{R}^{C_3 \times H/16 \times W/16}$, bilinearly aligned and concatenated into spatial patch descriptors $z_{i,j} \in \mathbb{R}^{D}$ ($D = 1536$ for WideResNet-50, projected to $d = 256$ via a $1 \times 1$ learnable adapter).
2. **Patch-Weighted Class Prototype**: For rare defect class $k$ with $K$ support images $\{x_1, \dots, x_K\}$ and optional rough masks (or Top-$p$ salient patch pooling when pixel masks are absent):
   $$\mathbf{c}_k = \text{Normalize}\left(\frac{1}{K} \sum_{s=1}^{K} \text{Pool}(f_\theta(x_s))\right)$$
3. **Temperature-Scaled Cosine Metric Classification**:
   $$P(y = k \mid x_q) = \frac{\exp(\tau \cdot \cos(z_q, \mathbf{c}_k))}{\sum_{j=1}^{N} \exp(\tau \cdot \cos(z_q, \mathbf{c}_j))}$$
4. **Pixel-Level Anomaly & Localization Map**:
   $$A(u, v) = 1 - \max_{k \in \mathcal{C}_{\text{nominal}}} \cos(z_q(u, v), \mathbf{c}_k) + \lambda \max_{c \in \mathcal{C}_{\text{defect}}} \cos(z_q(u, v), \mathbf{c}_c)$$
