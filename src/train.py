
import argparse
import time
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from src.utils import (
    load_config,
    set_seed,
    get_device,
    ensure_dir
)

from src.data import make_loaders
from src.models import build_model


# ---------------------------------------------------------
# Convert tensors recursively to CPU before checkpoint save
# ---------------------------------------------------------

def to_cpu(obj):

    if torch.is_tensor(obj):
        return obj.detach().cpu()

    elif isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}

    elif isinstance(obj, list):
        return [to_cpu(v) for v in obj]

    elif isinstance(obj, tuple):
        return tuple(to_cpu(v) for v in obj)

    return obj


# ---------------------------------------------------------
# One training or validation epoch
# ---------------------------------------------------------

def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    amp=False
):

    training = optimizer is not None
    model.train(training)

    losses = []
    ys = []
    preds = []

    for x, y, _ in tqdm(loader, leave=False):

        x = x.to(device)
        y = y.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        # CUDA AMP only. DirectML does not use CUDA autocast.
        use_amp = amp and device.type == "cuda"

        amp_context = (
            torch.autocast(
                device_type="cuda",
                enabled=True
            )
            if use_amp else nullcontext()
        )

        with torch.set_grad_enabled(training):

            with amp_context:
                logits = model(x)
                loss = criterion(logits, y)

            if training:

                if use_amp and scaler is not None:

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                else:

                    loss.backward()
                    optimizer.step()

        losses.append(loss.item())

        batch_preds = logits.argmax(dim=1)

        preds.extend(
            batch_preds.detach().cpu().tolist()
        )

        ys.extend(
            y.detach().cpu().tolist()
        )

    if not losses:
        raise RuntimeError(
            "DataLoader returned no batches. Check the dataset and split."
        )

    epoch_loss = float(np.mean(losses))

    epoch_acc = accuracy_score(
        ys,
        preds
    )

    epoch_f1 = f1_score(
        ys,
        preds,
        average="macro",
        zero_division=0
    )

    return (
        epoch_loss,
        epoch_acc,
        epoch_f1,
        ys,
        preds
    )


# ---------------------------------------------------------
# Main training function
# ---------------------------------------------------------

def train(
    model_key,
    config_path="configs/default.yaml"
):

    # Configuration and reproducibility
    cfg = load_config(config_path)

    set_seed(cfg["seed"])

    # Device selection
    device = get_device(
        cfg.get("device", "auto")
    )

    use_amp = (
        cfg.get("amp", False)
        and device.type == "cuda"
    )

    print("\n" + "=" * 60)
    print(f"MODEL: {model_key}")
    print(f"DEVICE: {device}")
    print(f"PYTORCH: {torch.__version__}")
    print(f"CUDA AVAILABLE: {torch.cuda.is_available()}")
    print(f"AMP ENABLED: {use_amp}")
    print("=" * 60)

    # Dataset loaders
    train_loader, val_loader, _, classes = make_loaders(cfg)

    print(f"\nClasses: {classes}")
    print(f"Number of classes: {len(classes)}")

    # Build model
    model, model_name = build_model(
        model_key,
        cfg,
        len(classes)
    )

    model = model.to(device)

    print(f"Architecture: {model_name}")

    # Loss function
    criterion = nn.CrossEntropyLoss(
        label_smoothing=cfg.get(
            "label_smoothing",
            0.0
        )
    )

    # Separate classifier and backbone parameters
    classifier = model.get_classifier()

    classifier_params = list(classifier.parameters())
    classifier_param_ids = {
        id(p) for p in classifier_params
    }

    backbone_params = [
        p for p in model.parameters()
        if id(p) not in classifier_param_ids
    ]

    optimizer = AdamW(
        [
            {
                "params": backbone_params,
                "lr": cfg.get(
                    "backbone_lr",
                    cfg["learning_rate"]
                )
            },
            {
                "params": classifier_params,
                "lr": cfg.get(
                    "classifier_lr",
                    cfg["learning_rate"]
                )
            }
        ],
        weight_decay=cfg["weight_decay"]
    )

    # Learning-rate scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg["epochs"]
    )

    # CUDA scaler is disabled for DirectML
    scaler = None
    if use_amp:
        # Older PyTorch versions (including DirectML environments) may
        # not expose the unified GradScaler constructor.
        if hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda")
        else:
            scaler = torch.cuda.amp.GradScaler()

    # Output directories
    run_name = cfg.get("run_name", model_key)

    ckpt_dir = Path("checkpoints") / run_name
    out_dir = Path("outputs") / run_name

    ensure_dir(ckpt_dir)
    ensure_dir(out_dir)

    # Training control
    best_f1 = -1.0
    bad_epochs = 0

    patience = cfg["patience"]
    min_delta = cfg.get("min_delta", 0.0)

    history = []

    # -----------------------------------------------------
    # Training loop
    # -----------------------------------------------------

    for epoch in range(1, cfg["epochs"] + 1):

        epoch_start = time.time()

        print(
            f"\nEpoch [{epoch}/{cfg['epochs']}]"
        )

        # Training
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            amp=use_amp
        )

        # Validation
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp=use_amp
        )

        # Update scheduler
        scheduler.step()

        epoch_time = time.time() - epoch_start

        # Extract metrics
        train_loss = train_metrics[0]
        train_acc = train_metrics[1]
        train_f1 = train_metrics[2]

        val_loss = val_metrics[0]
        val_acc = val_metrics[1]
        val_f1 = val_metrics[2]

        backbone_lr = optimizer.param_groups[0]["lr"]
        classifier_lr = optimizer.param_groups[1]["lr"]
        current_lr = backbone_lr

        # Store training history
        row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "train_macro_f1": train_f1,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_macro_f1": val_f1,
        "lr": current_lr,
        "backbone_lr": backbone_lr,
        "classifier_lr": classifier_lr,
        "seconds": epoch_time
    }

        history.append(row)

        pd.DataFrame(history).to_csv(
            out_dir / "history.csv",
            index=False
        )

        # Print epoch results
        print(
            f"\nTrain Loss: {train_loss:.4f}"
            f" | Train Acc: {train_acc:.4f}"
            f" | Train F1: {train_f1:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f}"
            f" | Val Acc: {val_acc:.4f}"
            f" | Val Macro-F1: {val_f1:.4f}"
        )

        print(
            f"Learning Rate: {current_lr:.8f}"
            f" | Time: {epoch_time:.2f}s"
        )

        # -------------------------------------------------
        # Save last checkpoint
        # -------------------------------------------------

        cpu_state = {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        }

        last_checkpoint = {
            "epoch": epoch,
            "model_state": cpu_state,
            "optimizer_state": to_cpu(
                optimizer.state_dict()
            ),
            "scheduler_state": scheduler.state_dict(),
            "classes": classes,
            "model_name": model_name,
            "config": cfg,
            "best_val_macro_f1": best_f1
        }

        torch.save(
            last_checkpoint,
            ckpt_dir / "last.pth"
        )

        # -------------------------------------------------
        # Save best checkpoint
        # -------------------------------------------------

        if val_f1 > best_f1 + min_delta:

            best_f1 = val_f1
            bad_epochs = 0

            best_checkpoint = {
                "epoch": epoch,
                "model_state": cpu_state,
                "classes": classes,
                "model_name": model_name,
                "config": cfg,
                "best_val_macro_f1": best_f1
            }

            torch.save(
                best_checkpoint,
                ckpt_dir / "best.pth"
            )

            print(
                f"\nNew best checkpoint saved!"
                f" Validation Macro-F1: {best_f1:.4f}"
            )

        else:

            bad_epochs += 1

            print(
                f"No improvement: "
                f"{bad_epochs}/{patience}"
            )

        # -------------------------------------------------
        # Early stopping
        # -------------------------------------------------

        if bad_epochs >= patience:

            print("\nEarly stopping triggered.")
            break

    # -----------------------------------------------------
    # Training completed
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print(f"Model: {model_key}")
    print(f"Best Validation Macro-F1: {best_f1:.4f}")
    print(f"Best Checkpoint: {ckpt_dir / 'best.pth'}")
    print(f"Last Checkpoint: {ckpt_dir / 'last.pth'}")
    print("=" * 60)

    # -----------------------------------------------------
    # Evaluate best checkpoint on test set
    # -----------------------------------------------------

    if not (ckpt_dir / "best.pth").exists():
        raise RuntimeError("Best checkpoint was not created.")

    if cfg.get("evaluate_test_after_training", False):

        print("\nStarting final test evaluation...")

        from src.evaluate import evaluate

        evaluate(
            model_key,
            config_path
        )



# ---------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train EyeTransLab classification models"
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Model key defined in configs/default.yaml"
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Configuration YAML file"
    )

    args = parser.parse_args()

    train(
        args.model,
        args.config
    )
