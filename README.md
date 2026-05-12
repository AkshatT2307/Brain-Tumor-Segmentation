# Almost 3D: Recovering Volumetric Context for Brain Tumor Segmentation

> **Course Project — DAC-202**
>
> *Aditya Chauhan\* & Akshat Tomar\**

## Overview

Brain tumor sub-region segmentation (WT / TC / ET) from multi-modal MRI is clinically critical but difficult due to low boundary contrast and severe class imbalance. While 3D networks such as **nnU-Net** and **MedNeXt** define the state of the art, their memory requirements (24–80 GB) limit deployment in resource-constrained settings.
![alt text](figs/image.png)
This project proposes a **2D U-Net backbone adapted from MedNeXt**, using 7×7 depthwise inverted bottleneck blocks, to compare three input strategies:

| Strategy | Input Shape | Description |
|---|---|---|
| **Baseline 2D** | `(B, 4, H, W)` | Single axial slice, 4 MRI modalities |
| **Tri-planar 2.5D** | `(B, 4, H, W)` × 3 models | Independent axial, coronal, sagittal models fused at inference |
| **Z-stacked 2.5D** | `(B, 12, H, W)` | 3 consecutive axial slices × 4 modalities |
![alt text](figs/image1.png)
To improve boundary precision, we introduce **Frequency-Domain Boundary Supervision (FDBS)** — a novel loss that operates on the 2D Discrete Fourier Transform of predicted and ground-truth segmentation maps, supervising high-frequency (boundary-encoding) spectral components with a **threshold α**.

### Key Results (BraTS 2020 Validation Set)

| Configuration | DSC (Avg) | HD95 (Avg) |
|---|---|---|
| 2D Baseline | 0.7752 | 35.13 mm |
| Z-stacked 2.5D | 0.8244 | 23.56 mm |
| Tri-planar 2.5D | 0.8516 | 21.24 mm |
| **Ensemble** | **0.8584** | **20.22 mm** |
| MedNeXt 3D (reference) | 0.8648 | 20.48 mm |

---

## Directory Structure

```
code/
├── configs/                    # YAML configuration files
│   ├── strategy_2d.yaml        #   Baseline 2D config
│   ├── strategy_triplanar.yaml #   Tri-planar config
│   ├── strategy_zstack.yaml    #   Z-stack config
│   └── ensemble.yaml           #   Test-time ensemble config
│
├── data/                       # Data loading & preprocessing
│   ├── preprocessing.py        #   CLAHE + z-score normalization pipeline
│   ├── dataset.py              #   PyTorch Dataset (all 3 strategies)
│   ├── sampler.py              #   Biased slice sampler (50% tumor-positive)
│   ├── augmentations.py        #   MedNeXt-style augmentations
│   └── verify_pipeline.py      #   Pipeline verification & visualization
│
├── models/                     # Network architecture
│   ├── blocks.py               #   MedNeXt building blocks (DW conv, inverted bottleneck)
│   ├── mednext_2d.py           #   Full 2D MedNeXt U-Net (S/B/M/L variants)
│   ├── input_strategies.py     #   Strategy wrappers (baseline, triplanar, zstack)
│   └── deep_supervision.py     #   Auxiliary decoder heads & loss weighting
│
├── losses/                     # Loss functions
│   ├── dice_focal.py           #   Soft Dice + Binary Focal (Phase 1)
│   ├── boundary.py             #   Distance-transform boundary loss (Phase 2)
│   ├── fdbs.py                 #   Adaptive Frequency-Domain Boundary Supervision (Phase 3)
│   └── curriculum.py           #   3-phase loss curriculum scheduler
│
├── training/                   # Training loop & scheduling
│   ├── train.py                #   Main training entry point
│   ├── trainer.py              #   Training engine (AMP, checkpointing, plotting)
│   └── scheduler.py            #   Poly LR / Cosine annealing with warmup
│
├── inference/                  # Prediction & ensembling
│   ├── predict.py              #   Slice-by-slice inference + TTA
│   ├── ensemble.py             #   Cross-strategy test-time ensemble
│   └── postprocess.py          #   CCA + region hierarchy enforcement
│
├── evaluation/                 # Metrics & reporting
│   ├── metrics.py              #   DSC, HD95, IoU, NSD (per-region)
│   ├── evaluate.py             #   Full evaluation pipeline + Wilcoxon test
│   └── visualize.py            #   Segmentation overlay & comparison plots
│
├── utils/                      # Shared utilities
│   ├── io.py                   #   NIfTI I/O, region↔label conversion
│   ├── logger.py               #   JSON-based training logger
│   └── seed.py                 #   Reproducibility (PyTorch/NumPy/Python)
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd code

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0 (with CUDA for GPU training)
- ~16 GB GPU memory for full training (Model size B, batch 16)
- CPU-only mode is supported for debugging (use the `strategy_2d.yaml` config)

---

## Data Preparation

This project uses the **BraTS 2020 Adult Glioma** dataset (369 training + 125 validation cases).

### Expected Data Format

The data pipeline expects **pre-sliced HDF5 files** with the naming convention:

```
volume_{ID}_slice_{Z}.h5
```

Each `.h5` file contains:
- `image`: `(240, 240, 4)` — T1, T1ce, T2, FLAIR (z-score normalized)
- `mask`: `(240, 240, 3)` — binary channels for WT, TC, ET

### Preprocessing Pipeline

The built-in preprocessing (applied at load time) consists of:

1. **CLAHE** (Contrast Limited Adaptive Histogram Equalization) — per-slice, per-modality with clip limit 2.0 and 8×8 tile grid
2. **Z-score normalization** — per-modality, computed only over the brain mask (non-zero voxels)

> **Note:** When working with raw NIfTI volumes, use `data/preprocessing.py:preprocess_volume_raw()` to run the full pipeline.

---

## Training

### Quick Start (CPU Debug)

```bash
python -m training.train --config configs/strategy_2d.yaml --device cpu
```

This uses a small model (size S), reduced samples, and no AMP — suitable for verifying the pipeline.

### Full Training (GPU)

All configurations follow a **3-phase loss curriculum** over 100 epochs:

| Phase | Epochs | Loss | Purpose |
|---|---|---|---|
| Phase 1 | 1–40 | Dice + Focal | Coarse volumetric overlap & tumor localization |
| Phase 2 | 41–70 | Dice + Boundary | Boundary precision via distance-transform weighting |
| Phase 3 | 71–100 | Dice + AFDBS | Sub-voxel boundary refinement via frequency-domain supervision |

#### 1. Baseline 2D

```bash
python -m training.train --config configs/strategy_2d.yaml
```

Trains a single model on axial slices with 4 input channels.

#### 2. Z-stacked 2.5D

```bash
python -m training.train --config configs/strategy_zstack.yaml
```

Trains a single model on 3 consecutive axial slices (12 input channels).

#### 3. Tri-planar 2.5D

```bash
# Train one model per plane (axial, coronal, sagittal)
python -m training.train --config configs/strategy_triplanar.yaml
```

At inference, predictions from all three plane-specific models are averaged.

### Configuration

All training parameters are controlled via YAML config files in `configs/`. Key parameters:

```yaml
strategy: "baseline_2d"       # baseline_2d | triplanar | zstack
model:
  size: "B"                   # S (small/debug) | B (base) | M (medium) | L (large)
  kernel_size: 7              # 7×7 depthwise convolutions (paper default)
  deep_supervision: true      # Auxiliary decoder heads
loss:
  phase_epochs: [40, 70]      # Phase transition boundaries
optimizer:
  lr: 0.0003                  # AdamW learning rate
  weight_decay: 0.00001
scheduler:
  type: "cosine"              # poly | cosine
max_epochs: 100
```

### Outputs

Training produces the following in the `output_dir`:
- `best_model.pth` — checkpoint with lowest validation loss
- `latest.pth` — most recent checkpoint
- `checkpoint_phase{N}_start.pth` — saved at each phase transition
- `training_log.json` — full training history
- `plots/` — training curves, epoch timing, AFDBS alpha evolution

---

## Inference

### Single Model Prediction

```python
from inference.predict import predict_volume
from models.input_strategies import build_model_for_strategy

# Load model
model = build_model_for_strategy("baseline_2d", n_classes=3, model_id="B", kernel_size=7, ds=False)
checkpoint = torch.load("checkpoints/baseline_2d/best_model.pth")
model.load_state_dict(checkpoint["model_state_dict"])

# Predict a full volume
prob_vol, binary_vol, gt_vol = predict_volume(
    model, dataset, volume_id=0,
    device="cuda", use_tta=True, threshold=0.5,
)
```

### Post-Processing

```python
from inference.postprocess import postprocess_volume, enforce_region_hierarchy

# 1. Keep largest connected component per region
binary_vol = postprocess_volume(binary_vol)

# 2. Enforce BraTS hierarchy: ET ⊂ TC ⊂ WT
binary_vol = enforce_region_hierarchy(binary_vol)
```

### Cross-Strategy Ensemble

```python
from inference.ensemble import ensemble_predictions

# Average probability volumes from multiple strategies
ensemble_probs, ensemble_binary = ensemble_predictions(
    [prob_2d, prob_zstack, prob_triplanar],
    weights=[1.0, 1.0, 1.0],
    threshold=0.5,
)
```

Or configure via `configs/ensemble.yaml` for batch ensembling.

---

## Evaluation

### Computing Metrics

```python
from evaluation.evaluate import evaluate_dataset

per_volume, summary = evaluate_dataset(
    predictions,       # list of (3, H, W, D) binary volumes
    ground_truths,     # list of (3, H, W, D) binary volumes
    voxel_spacing=(1, 1, 1),
)
```

**Metrics computed per region (WT, TC, ET):**
- **Dice Similarity Coefficient (DSC)** — volumetric overlap
- **95th-percentile Hausdorff Distance (HD95)** — boundary accuracy in mm
- **Intersection over Union (IoU)** — Jaccard index
- **Normalized Surface Distance (NSD)** — fraction of surface within tolerance

### Statistical Comparison

```python
from evaluation.evaluate import statistical_comparison

# Paired Wilcoxon signed-rank test between two configurations
stats = statistical_comparison(results_baseline, results_zstack, metric="dice")
```

### Saving Results

```python
from evaluation.evaluate import save_results_csv

save_results_csv(per_volume, summary, "results/evaluation.csv")
# Creates: evaluation_per_volume.csv + evaluation_summary.csv
```

---

## Architecture Details

### MedNeXt 2D Backbone

The backbone is a 2D U-Net with MedNeXt-style blocks:

- **4 encoder stages + bottleneck + 4 decoder stages**
- Channel progression: `32 → 64 → 128 → 256 → 512 (bottleneck)`
- Each stage: 2× MedNeXt blocks with:
  - **7×7 depthwise convolution** (large receptive field)
  - **Inverted bottleneck** (1× → 4× → 1× channel expansion)
  - **GroupNorm + GELU** activations
  - Residual connections
- **Additive skip connections** between encoder and decoder
- **Deep supervision**: auxiliary 1×1 heads at each decoder stage (weighted at 0.5×)

### Model Variants

| Variant | Block Counts | Expansion Ratio | Params |
|---|---|---|---|
| **S** (Small) | 2 per stage | 2 | ~2M |
| **B** (Base) | 2 per stage | 2→4→4→2 | ~5M |
| **M** (Medium) | 3-4 per stage | 2→4→4→2 | ~12M |
| **L** (Large) | 3-8 per stage | 3→8→8→3 | ~45M |

### FDBS Loss

The  Frequency-Domain Boundary Supervision operates in three steps:

1. **FFT**: Apply 2D DFT to both predicted probability map and ground-truth mask
2. **High-pass filter**: Retain frequencies above a learned threshold α using a smooth sigmoid transition: `H(f) = σ(κ · (|f|_norm − α))`
3. **MSE loss**: `L_AFDBS = ||FFT(P) ⊙ H − FFT(G) ⊙ H||²`

The threshold α is parameterized in logit space for unconstrained optimization, with per-channel values allowing each sub-region (WT, TC, ET) to learn its own optimal frequency partition.

---


## Acknowledgments

- MedNeXt architecture: [Roy et al., MICCAI 2023](https://github.com/MIC-DKFZ/MedNeXt)
- BraTS 2020 dataset: [Menze et al., 2015](https://www.med.upenn.edu/cbica/brats2020/)
- Boundary loss: [Kervadec et al., MIDL 2019](https://arxiv.org/abs/1812.07032)
- Focal Frequency Loss: [Jiang et al., ICCV 2021](https://arxiv.org/abs/2012.12821)
