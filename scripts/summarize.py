"""Summarize saved aggregate metrics, including the CBAM metric schema."""
from pathlib import Path
import json
import pandas as pd


def collect_metrics(root="outputs"):
    rows = []
    for f in sorted(Path(root).glob("*/test_metrics.json")):
        with f.open(encoding="utf-8") as h:
            x = json.load(h)
        rows.append({
            "run": f.parent.name,
            "model": x.get("model", "convnext_cbam" if "cbam" in f.parent.name.lower() else f.parent.name),
            "architecture": x.get("architecture"),
            "test_accuracy": x.get("test_accuracy", x.get("accuracy")),
            "macro_precision": x.get("macro_precision"),
            "macro_recall": x.get("macro_recall"),
            "macro_f1": x.get("macro_f1"),
            "macro_roc_auc": x.get("macro_roc_auc", x.get("macro_roc_auc_ovr")),
            "test_samples": x.get("number_of_test_samples", x.get("test_samples")),
        })
    if not rows:
        raise ValueError("No test metrics found; evaluate a frozen model first.")
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False)


def main():
    df = collect_metrics()
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/model_comparison.csv", index=False)
    df.to_json("results/model_comparison.json", orient="records", indent=2)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
