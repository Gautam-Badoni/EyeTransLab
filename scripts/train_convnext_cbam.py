import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

from src.utils import load_config, set_seed, get_device, ensure_dir
from src.data import make_loaders
from src.models_cbam import build_model, load_exp2_backbone_weights


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, y_true, y_pred = [], [], []

    for images, labels, _paths in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        losses.append(float(loss.detach().cpu()))
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(logits.argmax(1).detach().cpu().tolist())

    if not losses:
        raise RuntimeError("DataLoader returned no batches. Check manifest.csv and split names.")
    return (
        float(np.mean(losses)),
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
        y_true, y_pred
    )


def save_curves(history, output_dir):
    df = pd.DataFrame(history)
    df.to_csv(output_dir / "history.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df.epoch, df.train_loss, label="Train loss")
    ax.plot(df.epoch, df.val_loss, label="Validation loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("ConvNeXt-Tiny + CBAM Loss")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(output_dir / "loss_curve.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df.epoch, df.train_acc, label="Train accuracy")
    ax.plot(df.epoch, df.val_acc, label="Validation accuracy")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.set_title("ConvNeXt-Tiny + CBAM Accuracy")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(output_dir / "accuracy_curve.png", dpi=300); plt.close(fig)


def evaluate_test(model, loader, classes, device, output_dir):
    model.eval()
    y_true, y_pred, all_probs, paths = [], [], [], []
    with torch.no_grad():
        for images, labels, batch_paths in tqdm(loader, desc="Test evaluation"):
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.extend(probs)
            y_pred.extend(probs.argmax(axis=1).tolist())
            y_true.extend(labels.numpy().tolist())
            paths.extend(list(batch_paths))

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probs = np.asarray(all_probs)
    labels_idx = np.arange(len(classes))

    report = classification_report(
        y_true, y_pred, labels=labels_idx, target_names=classes,
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, zero_division=0
    )
    try:
        y_bin = label_binarize(y_true, classes=labels_idx)
        auc = roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")
    except ValueError:
        auc = float("nan")

    summary = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f1)),
        "weighted_precision": float(precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0)[0]),
        "weighted_recall": float(precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0)[1]),
        "weighted_f1": float(precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0)[2]),
        "macro_roc_auc_ovr": float(auc),
        "test_samples": int(len(y_true))
    }
    (output_dir / "test_metrics.json").write_text(json.dumps(summary, indent=2))

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=labels_idx, yticks=labels_idx, xticklabels=classes,
           yticklabels=classes, xlabel="Predicted label", ylabel="True label",
           title="ConvNeXt-Tiny + CBAM Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout(); fig.savefig(output_dir / "confusion_matrix.png", dpi=300); plt.close(fig)

    pd.DataFrame({
        "image_path": paths, "true_label": [classes[i] for i in y_true],
        "predicted_label": [classes[i] for i in y_pred]
    }).to_csv(output_dir / "test_predictions.csv", index=False)

    print("\nTEST METRICS")
    for key, value in summary.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/convnext_cbam_exp4.yaml")
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate the frozen best checkpoint without training.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    use_amp = bool(cfg.get("amp", False) and device.type == "cuda")

    print("=" * 65)
    print("EXPERIMENT 4: ConvNeXt-Tiny + CBAM")
    print("Device:", device, "| PyTorch:", torch.__version__, "| AMP:", use_amp)
    print("=" * 65)

    train_loader, val_loader, test_loader, classes = make_loaders(cfg)
    print("Classes:", classes)

    model, model_name = build_model("convnext_cbam", cfg, len(classes))

    if args.evaluate_only:
        run_name = cfg.get("run_name", "convnext_cbam_exp4")
        output_dir = Path("outputs") / run_name
        ensure_dir(output_dir)
        best = torch.load(Path("checkpoints") / run_name / "best.pth",
                          map_location="cpu", weights_only=True)
        if list(best["classes"]) != list(classes):
            raise ValueError("Checkpoint class order differs from the current manifest.")
        model.load_state_dict(best["model_state"], strict=True)
        evaluate_test(model.to(device), test_loader, classes, device, output_dir)
        return

    exp2_path = Path(cfg["exp2_checkpoint"])
    if not exp2_path.is_file():
        raise FileNotFoundError(
            f"Experiment 2 checkpoint not found: {exp2_path}. "
            "Confirm checkpoints/convnext_exp2/best.pth exists."
        )
    load_exp2_backbone_weights(model, exp2_path)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.05))

    backbone_params = list(model.backbone.parameters())
    attention_head_params = (
        list(model.cbam.parameters()) + list(model.classifier.parameters())
    )
    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": cfg.get("backbone_lr", 5e-6)},
            {"params": attention_head_params, "lr": cfg.get("classifier_lr", 5e-5)}
        ],
        weight_decay=cfg.get("weight_decay", 5e-4)
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    run_name = cfg.get("run_name", "convnext_cbam_exp4")
    checkpoint_dir = Path("checkpoints") / run_name
    output_dir = Path("outputs") / run_name
    ensure_dir(checkpoint_dir); ensure_dir(output_dir)

    best_f1, bad_epochs, history = -1.0, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.time()
        print(f"\nEpoch [{epoch}/{cfg['epochs']}]")

        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch, "train_loss": tr[0], "train_acc": tr[1],
            "train_macro_f1": tr[2], "val_loss": va[0], "val_acc": va[1],
            "val_macro_f1": va[2], "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"], "seconds": time.time() - start
        }
        history.append(row)
        save_curves(history, output_dir)

        print(f"Train loss {tr[0]:.4f} | acc {tr[1]:.4f} | macro-F1 {tr[2]:.4f}")
        print(f"Val   loss {va[0]:.4f} | acc {va[1]:.4f} | macro-F1 {va[2]:.4f}")

        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({
            "epoch": epoch, "model_state": cpu_state, "classes": classes,
            "model_name": model_name, "config": cfg, "best_val_macro_f1": max(best_f1, va[2])
        }, checkpoint_dir / "last.pth")

        if va[2] > best_f1 + cfg.get("min_delta", 0.0001):
            best_f1, bad_epochs = va[2], 0
            torch.save({
                "epoch": epoch, "model_state": cpu_state, "classes": classes,
                "model_name": model_name, "config": cfg, "best_val_macro_f1": best_f1
            }, checkpoint_dir / "best.pth")
            print(f"Saved new best checkpoint: validation Macro-F1={best_f1:.4f}")
        else:
            bad_epochs += 1
            print(f"No validation improvement: {bad_epochs}/{cfg['patience']}")

        if bad_epochs >= cfg["patience"]:
            print("Early stopping.")
            break

    if not (checkpoint_dir / "best.pth").is_file():
        raise RuntimeError("Training ended without producing best.pth.")

    print(f"\nBest validation Macro-F1: {best_f1:.4f}")
    print("Best checkpoint:", checkpoint_dir / "best.pth")

    if cfg.get("evaluate_test_after_training", False):
        best = torch.load(checkpoint_dir / "best.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(best["model_state"], strict=True)
        model.to(device)
        evaluate_test(model, test_loader, classes, device, output_dir)


if __name__ == "__main__":
    main()
