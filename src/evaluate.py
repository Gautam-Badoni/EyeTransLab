
from pathlib import Path
import argparse
import json
import warnings

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize

from src.utils import load_config, get_device, ensure_dir
from src.data import make_loaders
from src.models import build_model


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_best_checkpoint(run_name):

    checkpoint_path = (
        Path("checkpoints") / run_name / "best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found: {checkpoint_path}"
        )

    # Load checkpoint onto CPU first.
    # This avoids DirectML map_location restoration errors.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]

    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    else:
        raise KeyError(
            "Checkpoint does not contain model_state "
            "or model_state_dict."
        )

    return checkpoint, state_dict


# ============================================================
# PLOT TRAINING HISTORY
# ============================================================

def plot_training_history(history_path, output_dir, model_key):

    if not history_path.exists():
        print("Training history not found. Skipping history plots.")
        return

    history = pd.read_csv(history_path)

    plot_configs = [
        ("train_loss", "val_loss", "Loss", "loss_curve.png"),
        ("train_acc", "val_acc", "Accuracy", "accuracy_curve.png"),
        (
            "train_macro_f1",
            "val_macro_f1",
            "Macro F1",
            "macro_f1_curve.png"
        )
    ]

    for train_col, val_col, ylabel, filename in plot_configs:

        if train_col not in history.columns:
            continue

        if val_col not in history.columns:
            continue

        plt.figure(figsize=(9, 6))

        plt.plot(
            history["epoch"],
            history[train_col],
            label="Training",
            linewidth=2
        )

        plt.plot(
            history["epoch"],
            history[val_col],
            label="Validation",
            linewidth=2
        )

        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"{model_key.upper()} - {ylabel} Curve")

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(y_true, y_pred, classes, output_dir, model_key):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(classes))
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        linewidths=0.5
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.title(
        f"{model_key.upper()} - Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Save raw confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=classes,
        columns=classes
    )

    cm_df.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    return cm


# ============================================================
# ROC CURVES
# ============================================================

def save_roc_curves(
    y_true,
    probabilities,
    classes,
    output_dir,
    model_key
):

    number_of_classes = len(classes)

    y_binary = label_binarize(
        y_true,
        classes=np.arange(number_of_classes)
    )

    plt.figure(figsize=(9, 7))

    class_auc_scores = {}

    for i, class_name in enumerate(classes):

        # ROC requires both positive and negative samples.
        if len(np.unique(y_binary[:, i])) < 2:
            print(
                f"Skipping ROC for {class_name}: "
                "test data does not contain both binary outcomes."
            )
            continue

        fpr, tpr, _ = roc_curve(
            y_binary[:, i],
            probabilities[:, i]
        )

        class_auc = auc(fpr, tpr)

        class_auc_scores[class_name] = float(class_auc)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{class_name} (AUC = {class_auc:.4f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="black",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title(
        f"{model_key.upper()} - One-vs-Rest ROC Curves"
    )

    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Macro ROC-AUC across valid classes
    macro_auc = (
        float(np.mean(list(class_auc_scores.values())))
        if class_auc_scores else None
    )

    # Save class-wise ROC-AUC
    pd.DataFrame(
        [
            {"class": name, "roc_auc": value}
            for name, value in class_auc_scores.items()
        ]
    ).to_csv(
        output_dir / "roc_auc_per_class.csv",
        index=False
    )

    return macro_auc, class_auc_scores


# ============================================================
# MAIN EVALUATION FUNCTION
# ============================================================

@torch.no_grad()
def evaluate(
    model_key,
    config_path="configs/default.yaml"
):

    print("\n" + "=" * 60)
    print(f"FINAL TEST EVALUATION: {model_key.upper()}")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Configuration and device
    # --------------------------------------------------------

    cfg = load_config(config_path)
    run_name = cfg.get("run_name", model_key)
    device = get_device(
        cfg.get("device", "auto")
    )

    print("Device:", device)
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    # --------------------------------------------------------
    # 2. Load test dataset
    # --------------------------------------------------------

    _, _, test_loader, classes = make_loaders(cfg)

    print("\nClasses:", classes)
    print("Number of classes:", len(classes))
    print("Test samples:", len(test_loader.dataset))

    # --------------------------------------------------------
    # 3. Build model
    # --------------------------------------------------------
    eval_cfg = dict(cfg)
    eval_cfg["pretrained"] = False

    model, model_name = build_model(
    model_key,
    eval_cfg,
    len(classes)
)

    # --------------------------------------------------------
    # 4. Load checkpoint onto CPU
    # --------------------------------------------------------

    checkpoint, state_dict = load_best_checkpoint(
    run_name
    )

    # Check class ordering saved during training.
    saved_classes = checkpoint.get("classes")

    if saved_classes is not None and list(saved_classes) != list(classes):
        raise ValueError(
            "Class order mismatch between checkpoint and test dataset.\n"
            f"Checkpoint classes: {saved_classes}\n"
            f"Current classes: {classes}"
        )

    model.load_state_dict(state_dict)

    # Move model to DirectML only after loading weights.
    model = model.to(device)
    model.eval()

    print("\nModel:", model_name)
    print("Checkpoint:", Path("checkpoints") / run_name / "best.pth")
    print("Best validation Macro-F1:",
          checkpoint.get("best_val_macro_f1", "Not recorded"))

    # --------------------------------------------------------
    # 5. Generate predictions
    # --------------------------------------------------------

    all_targets = []
    all_predictions = []
    all_probabilities = []
    all_paths = []

    print("\nGenerating test predictions...")

    for batch_index, batch in enumerate(test_loader):

        images, labels, paths = batch

        images = images.to(device)

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1
        ).detach().cpu().numpy()

        predictions = probabilities.argmax(axis=1)

        all_probabilities.extend(probabilities)

        all_predictions.extend(predictions.tolist())

        all_targets.extend(
            labels.detach().cpu().numpy().tolist()
        )

        all_paths.extend(list(paths))

        if (batch_index + 1) % 10 == 0:
            print(
                f"Processed batches: "
                f"{batch_index + 1}/{len(test_loader)}"
            )

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_predictions, dtype=np.int64)
    probabilities = np.asarray(all_probabilities, dtype=np.float64)

    if len(y_true) == 0:
        raise RuntimeError("Test loader returned no samples.")

    if probabilities.shape != (len(y_true), len(classes)):
        raise RuntimeError(
            f"Unexpected probability shape: {probabilities.shape}"
        )

    # --------------------------------------------------------
    # 6. Calculate evaluation metrics
    # --------------------------------------------------------

    test_accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=np.arange(len(classes)),
            zero_division=0
        )
    )

    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(f1))

    weighted_precision = float(
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )[0]
    )

    weighted_recall = float(
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )[1]
    )

    weighted_f1 = float(
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )[2]
    )

    # --------------------------------------------------------
    # 7. Output directory
    # --------------------------------------------------------

    output_dir = Path("outputs") / run_name

    ensure_dir(output_dir)

    # --------------------------------------------------------
    # 8. Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(classes)),
        target_names=classes,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        output_dir / "classification_report.csv"
    )

    print("\nCLASSIFICATION REPORT")
    print("-" * 60)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(len(classes)),
            target_names=classes,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 9. Per-class metrics
    # --------------------------------------------------------

    per_class_metrics = {}

    for i, class_name in enumerate(classes):

        per_class_metrics[class_name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "support": int(support[i])
        }

    per_class_df = pd.DataFrame([
        {
            "class": class_name,
            "precision": precision[i],
            "recall": recall[i],
            "f1_score": f1[i],
            "support": int(support[i])
        }
        for i, class_name in enumerate(classes)
    ])

    per_class_df.to_csv(
        output_dir / "per_class_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # 10. Confusion matrix
    # --------------------------------------------------------

    cm = save_confusion_matrix(
        y_true,
        y_pred,
        classes,
        output_dir,
        model_key
    )

    # --------------------------------------------------------
    # 11. ROC-AUC
    # --------------------------------------------------------

    macro_auc, class_auc_scores = save_roc_curves(
        y_true,
        probabilities,
        classes,
        output_dir,
        model_key
    )

    # --------------------------------------------------------
    # 12. Save test predictions
    # --------------------------------------------------------

    prediction_data = {
        "image_path": all_paths,
        "true_label": [
            classes[i] for i in y_true
        ],
        "predicted_label": [
            classes[i] for i in y_pred
        ],
        "correct_prediction": (
            y_true == y_pred
        )
    }

    for i, class_name in enumerate(classes):

        prediction_data[
            f"probability_{class_name}"
        ] = probabilities[:, i]

    predictions_df = pd.DataFrame(
        prediction_data
    )

    predictions_df.to_csv(
        output_dir / "test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # 13. Training curves
    # --------------------------------------------------------

    history_path = output_dir / "history.csv"

    plot_training_history(
        history_path,
        output_dir,
        model_key
    )

    # --------------------------------------------------------
    # 14. Save all metrics as JSON
    # --------------------------------------------------------

    metrics = {
        "model": model_key,
        "architecture": model_name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_validation_macro_f1": checkpoint.get(
            "best_val_macro_f1"
        ),
        "number_of_test_samples": int(len(y_true)),
        "number_of_classes": int(len(classes)),
        "classes": list(classes),

        "test_accuracy": float(test_accuracy),

        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,

        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,

        "macro_roc_auc": macro_auc,
        "per_class_roc_auc": class_auc_scores,

        "per_class": per_class_metrics
    }

    with open(
        output_dir / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 15. Final results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(f"Model:                 {model_key}")
    print(f"Architecture:          {model_name}")
    print(f"Test Samples:          {len(y_true)}")

    print("-" * 60)

    print(f"Test Accuracy:         {test_accuracy:.4f}")
    print(f"Macro Precision:       {macro_precision:.4f}")
    print(f"Macro Recall:          {macro_recall:.4f}")
    print(f"Macro F1:              {macro_f1:.4f}")

    print(f"Weighted Precision:    {weighted_precision:.4f}")
    print(f"Weighted Recall:       {weighted_recall:.4f}")
    print(f"Weighted F1:           {weighted_f1:.4f}")

    if macro_auc is not None:
        print(f"Macro ROC-AUC:         {macro_auc:.4f}")
    else:
        print("Macro ROC-AUC:         Not available")

    print("-" * 60)

    print("Best Validation Macro-F1:",
          checkpoint.get("best_val_macro_f1", "Not recorded"))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nSaved evaluation results to:")
    print(output_dir.resolve())

    print("=" * 60)

    return metrics


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate trained eye disease classification models."
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Model name, for example mobilevit"
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Configuration YAML path"
    )

    args = parser.parse_args()

    evaluate(
        args.model,
        args.config
    )
