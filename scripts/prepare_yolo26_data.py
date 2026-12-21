"""Copy the locked manifest to the optional YOLO classification layout."""
import argparse
import hashlib
from pathlib import Path
import shutil
import pandas as pd


def prepare(manifest, output):
    df = pd.read_csv(manifest)
    if not {"path", "label", "split"}.issubset(df.columns):
        raise ValueError("Manifest must contain path, label, split columns.")
    if set(df.split) != {"train", "val", "test"}:
        raise ValueError("Manifest must contain train, val and test.")
    if df.path.duplicated().any():
        raise ValueError("Duplicate image paths in manifest.")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh output folder to avoid stale or cross-split images.")
    paths = [Path(p) for p in df.path]
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError("One or more manifest images are missing; verify the dataset root.")
    for row in df.itertuples(index=False):
        if row.label not in {"cataract", "diabetic_retinopathy", "glaucoma", "normal"}:
            raise ValueError("Unexpected class label.")
        source = Path(row.path)
        folder = output / row.split / row.label
        folder.mkdir(parents=True, exist_ok=True)
        suffix = hashlib.sha256(str(source).encode()).hexdigest()[:16]
        shutil.copy2(source, folder / f"{source.stem}_{suffix}{source.suffix}")
    return pd.crosstab(df.split, df.label)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="manifests/split.csv")
    p.add_argument("--output", default="data/yolo26_cls")
    args = p.parse_args()
    print(prepare(args.manifest, args.output))


if __name__ == "__main__":
    main()
