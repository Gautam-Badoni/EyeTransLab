"""Optional YOLO26n classification baseline using separately obtained weights."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/yolo26_cls")
    parser.add_argument("--weights", default="yolo26n-cls.pt",
                        help="Trusted, separately obtained Ultralytics weights")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="yolo26n_regularized")
    args = parser.parse_args()
    data, weights = Path(args.data).resolve(), Path(args.weights).resolve()
    if not data.is_dir():
        parser.error("YOLO dataset missing; run python -m scripts.prepare_yolo26_data.")
    if not weights.is_file():
        parser.error("Supply trusted YOLO26n classification weights using --weights.")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    model.train(
        task="classify", data=str(data), epochs=50, imgsz=224, batch=8,
        patience=8, optimizer="AdamW", lr0=0.001, weight_decay=0.0005,
        dropout=0.15, auto_augment="randaugment", erasing=0.25, seed=42,
        deterministic=True, pretrained=True, device=args.device, workers=0,
        project="runs/classify", name=args.name, exist_ok=False, plots=True,
        save=True, val=True,
    )


if __name__ == "__main__":
    main()
