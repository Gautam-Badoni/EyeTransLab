"""Create a deterministic, stratified image-level manifest without exact duplicates.

Run from the repository root. Paths are relative to the current working
directory when the data lives beneath it; otherwise they are absolute.
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

VALID = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASSES = {"cataract", "diabetic_retinopathy", "glaucoma", "normal"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_manifest(data_dir, seed=42, train=0.70, val=0.15, test=0.15):
    if any(f <= 0 for f in (train, val, test)) or abs(train + val + test - 1) > 1e-6:
        raise ValueError("Train, validation and test fractions must be positive and sum to 1.")
    root = Path(data_dir).resolve()
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VALID)
    if not files:
        raise ValueError(f"No images found under {root}")
    seen, rows = {}, []
    cwd = Path.cwd().resolve()
    for f in files:
        # Recognize the dataset's four folders even below a wrapper directory.
        labels = [part for part in f.relative_to(root).parts[:-1] if part in CLASSES]
        if len(labels) != 1:
            continue
        label = labels[0]
        try:
            with Image.open(f) as im:
                im.verify()
            sha = digest(f)
        except (OSError, ValueError) as exc:
            print(f"Skipping unreadable image: {f.name} ({exc})")
            continue
        if sha in seen:
            if seen[sha] != label:
                raise ValueError("An exact duplicate has conflicting class labels; resolve it before splitting.")
            continue
        seen[sha] = label
        try:
            path = f.relative_to(cwd).as_posix()
        except ValueError:
            path = str(f)
        rows.append({"path": path, "label": label, "sha256": sha})
    df = pd.DataFrame(rows, columns=["path", "label", "sha256"])
    if set(df.label) != CLASSES:
        raise ValueError("Expected all four class folders: " + ", ".join(sorted(CLASSES)))
    try:
        train_df, remain = train_test_split(df, test_size=1-train, random_state=seed, stratify=df.label)
        val_df, test_df = train_test_split(remain, test_size=test/(val+test), random_state=seed, stratify=remain.label)
    except ValueError as exc:
        raise ValueError("Not enough unique images for a stratified three-way split.") from exc
    result = pd.concat([
        train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)
    for split in ("train", "val", "test"):
        if set(result.loc[result.split == split, "label"]) != CLASSES:
            raise ValueError(f"Split {split} does not contain every class; add images or adjust fractions.")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--output", default="manifests/split.csv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train", type=float, default=.70)
    p.add_argument("--val", type=float, default=.15)
    p.add_argument("--test", type=float, default=.15)
    p.add_argument("--overwrite", action="store_true", help="Replace an existing manifest intentionally.")
    a = p.parse_args()
    out = Path(a.output)
    if out.exists() and not a.overwrite:
        p.error("Manifest already exists; preserve the experimental split or use --overwrite intentionally.")
    try:
        result = build_manifest(a.data_dir, a.seed, a.train, a.val, a.test)
    except ValueError as exc:
        p.error(str(exc))
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print("Unique valid images:", len(result))
    print(pd.crosstab(result.split, result.label))
    print("Saved:", out)


if __name__ == "__main__":
    main()
