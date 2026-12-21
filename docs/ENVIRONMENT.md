# Environment and hardware

Use Python 3.10 or 3.11 in a dedicated virtual environment. Install PyTorch and torchvision for your platform using their official installation instructions, then install `requirements.txt`. This file contains minimum dependency constraints, not an exact environment lock. Record the actual package versions, device model, configuration and seed for each experiment (`python -m pip freeze > outputs/environment.txt` after creating the local outputs directory).

## Windows AMD DirectML

Use a separate Python 3.10 environment, not a CUDA wheel. Check Microsoft's [DirectML PyTorch guidance](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows) for supported versions before installing.

```powershell
py -3.10 -m venv .venv-dml
.venv-dml\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-directml.txt
python -m scripts.check_device
```

Do not install standard `requirements.txt` into this environment if doing so would upgrade PyTorch or torchvision beyond the DirectML compatibility range. In a local config, set `device: directml`, `batch_size: 4`, `num_workers: 0` and `amp: false`. Test one forward/backward pass and a small run before launching training. Operator support varies; CPU or a CUDA-capable NVIDIA GPU are alternatives. Hardware-dependent execution has not been validated as part of the repository cleanup.

## Reproducibility

- Save the exact split, configuration, random seed, package versions, GPU details and checkpoint metadata privately.
- Keep test evaluation separate from hyperparameter selection.
- Seed handling and deterministic cuDNN settings do not guarantee byte-identical results across hardware, libraries or versions.
- The supplied single-image Grad-CAM tool uses the checkpoint model's configured input resolution and ImageNet normalization.

## Optional YOLO26 baseline

Install the optional dependency in a separate environment after reviewing the external project's terms, and obtain the matching classifier weights from a trusted source independently.

```bash
python -m pip install -r requirements-yolo.txt
python -m scripts.prepare_yolo26_data
python -m scripts.train_yolo26 --weights /path/to/yolo26n-cls.pt --device cpu
```

The data preparation utility reuses the split manifest and requires a fresh output folder; archive or remove a prior local copy intentionally before regenerating it. Neither YOLO weights nor external code are redistributed. The optional YOLO package has its own license and usage terms. Its training script uses the external package's evaluation workflow; ensure model selection remains validation-only.
