# EyeTransLab
### Multi-architecture eye image classification research

[![CI](https://github.com/Gautam-Badoni/EyeTransLab/actions/workflows/ci.yml/badge.svg)](https://github.com/Gautam-Badoni/EyeTransLab/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Research-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

EyeTransLab is a research framework for comparing vision transformers, convolutional architectures and attention-enhanced models on four-class eye image classification. It provides shared data splits, configurable training, validation-based checkpoint selection, final held-out evaluation, and Grad-CAM visualization.

**Research use only.** This software is not a medical device, diagnostic service or clinically validated model. Historical scores are internal experiment results, not proof of clinical performance.

## Highlights

- Eight configurable pretrained architectures using PyTorch and timm.
- ConvNeXt-Tiny with channel and spatial attention (CBAM); optional YOLO26 classification baseline.
- Deterministic image-level splits with exact-file deduplication, conflict detection and per-class checks.
- Training-only augmentation, label smoothing, AdamW, cosine learning-rate scheduling and early stopping.
- Accuracy, macro-F1, per-class metrics, confusion matrices and multiclass ROC-AUC; Grad-CAM for ConvNeXt.
- CPU, NVIDIA CUDA and experimental Windows AMD DirectML configurations.

## Experimental results

The following are **historical aggregate metrics** imported from the supplied run artifacts, not newly reproduced results. All listed runs report 633 test images. Repeated identical ConvNeXt artifacts were counted once.

| Supplied experiment | Test accuracy | Macro-F1 | Macro ROC-AUC |
|---|---:|---:|---:|
| MobileViT-S | **95.26%** | **0.9520** | 0.9881 |
| ConvNeXt-Tiny (run: convnext / convnext2) | 93.84% | 0.9371 | 0.9832 |
| ConvNeXt-Tiny + CBAM (Exp. 4) | 93.68% | 0.9359 | 0.9856 |
| ConvNeXt-Tiny (ConvNeXt-Tiny_Results) | 93.52% | 0.9343 | 0.9908 |
| ConvNeXt-Tiny (Exp. 3) | 93.36% | 0.9328 | 0.9911 |

See [historical metrics and limitations](docs/EXPERIMENTS.md) and [aggregate data](docs/historical_metrics.csv). Results may not generalize to new patients or clinical settings. The original local manifest does not contain patient identifiers; exact path or file deduplication cannot prove patient-level independence. Do not use these test scores to choose a model or tune hyperparameters.

## Research workflow

```mermaid
flowchart LR
    A[Local eye image dataset] --> B[Verify and deduplicate]
    B --> C[Locked train / val / test split]
    C --> D[Train configured architecture]
    D --> E[Validation macro-F1 checkpoint]
    E --> F[Explicit final test evaluation]
    E --> G[Grad-CAM for ConvNeXt]
    F --> H[Aggregate metrics and plots]
```

| Model key | Architecture |
|---|---|
| `vit` | ViT-Base/16 |
| `deit` | DeiT-Small |
| `swin` | Swin-Tiny |
| `maxvit` | MaxViT-Tiny |
| `mobilevit` | MobileViT-S |
| `efficientformer` | EfficientFormer-L1 |
| `caformer` | CAFormer-S18 |
| `convnext` | ConvNeXt-Tiny |
| `convnext_cbam` | ConvNeXt-Tiny + CBAM (separate experiment script) |

## Quick start

Run commands from the repository root. Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/Gautam-Badoni/EyeTransLab.git
cd EyeTransLab
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the appropriate PyTorch build using the [official PyTorch selector](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -r requirements.txt
```

The default config uses CUDA if available, otherwise CPU. See [backend instructions](docs/ENVIRONMENT.md) for Windows AMD/DirectML. Dedicated ConvNeXt experiment configs retain the originally supplied DirectML settings; set `device: cpu` or `device: auto` in a local copy if using another backend.

### 1. Dataset

Obtain [Eye Diseases Classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification) separately and review its terms. Expected layout (a wrapper directory is supported):

```text
data/raw/
├── cataract/
├── diabetic_retinopathy/
├── glaucoma/
└── normal/
```

No dataset, private manifest, sample retinal images or weights are redistributed in this repository. Keep Kaggle credentials outside the project.

### 2. Generate a fixed split

```bash
python -m scripts.make_splits --data-dir data/raw --output manifests/split.csv --seed 42
python -m scripts.audit_dataset
```

Preserve this manifest for all comparative runs. The new splitter writes a SHA-256 digest and rejects conflicting exact duplicates. Its sorted discovery makes the split deterministic for the same files and dependencies. A new manifest may not exactly match the historical one. If patient/source identifiers exist, create a patient-group-aware manifest before training; the supplied splitter does not perform patient grouping.

### 3. Train a model

```bash
python -m scripts.train_one --model mobilevit
python -m scripts.train_one --model convnext --config configs/convnext_tiny.yaml
```

Set `pretrained: false` for an offline/random-initialized smoke run. Correctness checks should precede long training. Use `python -m scripts.train_all` only after validating each model and backend. Backbones are selected in YAML; reported performance is not guaranteed.

### 4. Evaluate a frozen checkpoint

```bash
python -m src.evaluate --model mobilevit --config configs/default.yaml
python -m scripts.summarize
```

Run this only after choosing the experiment using validation metrics. Training saves `best.pth` and `last.pth` under `checkpoints/<run>/`, while aggregate metrics and predictions are local under `outputs/<run>/`. Train and evaluate with the same configuration and split. Use a unique run name for each new experiment.

### 5. CBAM and Grad-CAM

```bash
# Train the required validation-selected ConvNeXt Experiment 2 first.
python -m scripts.train_one --model convnext --config configs/convnext_exp2.yaml
python -m scripts.train_convnext_cbam --config configs/convnext_cbam_exp4.yaml
# Final held-out test only after model selection:
python -m scripts.train_convnext_cbam --config configs/convnext_cbam_exp4.yaml --evaluate-only
# Visualize the Experiment 2 checkpoint on a locally authorized image:
python -m scripts.generate_gradcam --config configs/convnext_exp2.yaml --image path/to/image.jpg
```

Grad-CAM is a model attribution visualization, not a lesion segmentation or a diagnostic explanation. Never upload private image panels or filenames.

### Optional YOLO26n baseline

The optional baseline uses separately installed Ultralytics and separately acquired trusted weights; it is not bundled. See [environment and optional dependencies](docs/ENVIRONMENT.md#optional-yolo26-baseline).

## Repository structure

```text
EyeTransLab/
├── configs/                  # model and experiment settings
├── docs/                     # environment, historical metrics and research notes
├── scripts/                  # split, train, audit, summarize, Grad-CAM and YOLO
├── src/                      # datasets, architecture, training and evaluation
├── tests/                    # synthetic data and model smoke tests
├── .github/                  # CI and contribution templates
├── CITATION.cff
├── LICENSE
└── requirements*.txt
```

## Validation and contribution

```bash
python -m pip install -r requirements-test.txt
python -m compileall -q scripts src tests
python -m unittest discover -s tests -v
```

Data tests require no actual medical images; model smoke tests require PyTorch, torchvision and timm. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Citation and license

See [CITATION.cff](CITATION.cff) or use GitHub's **Cite this repository** option. The original repository code is provided under the [MIT License](LICENSE); separate datasets, external dependencies and pretrained weights retain their own applicable terms and are not relicensed here.

## Acknowledgments

- [Eye Diseases Classification dataset](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification)
- [PyTorch](https://pytorch.org/) and [timm](https://github.com/huggingface/pytorch-image-models)
- [Vision Transformer](https://arxiv.org/abs/2010.11929), [MobileViT](https://arxiv.org/abs/2110.02178), [ConvNeXt](https://arxiv.org/abs/2201.03545)
- [CBAM](https://arxiv.org/abs/1807.06521) and [Grad-CAM](https://arxiv.org/abs/1610.02391)
- [Ultralytics](https://github.com/ultralytics/ultralytics) for the optional external baseline
