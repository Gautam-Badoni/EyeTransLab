
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "manifests" / "split.csv"

df = pd.read_csv(CSV_PATH)

print("\n========== DATASET AUDIT ==========")

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

# Identify likely columns
split_candidates = ["split", "set", "subset", "partition"]
label_candidates = ["label", "class", "target", "class_name"]
path_candidates = ["path", "image_path", "filepath", "file_path"]
patient_candidates = ["patient_id", "patient", "subject_id", "case_id"]

def find_column(candidates):
    for col in candidates:
        for actual in df.columns:
            if actual.lower() == col:
                return actual
    return None

split_col = find_column(split_candidates)
label_col = find_column(label_candidates)
path_col = find_column(path_candidates)
patient_col = find_column(patient_candidates)

print("\nDetected columns:")
print("Split:", split_col)
print("Label:", label_col)
print("Image path:", path_col)
print("Patient ID:", patient_col)

if split_col and label_col:
    print("\nClass distribution by split:")
    print(pd.crosstab(df[split_col], df[label_col]))

    print("\nClass percentages by split:")
    print(
        pd.crosstab(
            df[split_col],
            df[label_col],
            normalize="index"
        ).round(3)
    )
else:
    print("\nCould not automatically identify split/label columns.")
    print("Inspect the printed column names and update the candidates.")

if path_col:
    print("\nDuplicate image paths:")
    print(df[path_col].duplicated().sum())

    print("\nRepeated image paths across different splits:")
    if split_col:
        duplicates = df[
            df.duplicated(path_col, keep=False)
        ].sort_values(path_col)
        print(duplicates[[path_col, split_col, label_col]])
    else:
        print("Split column unavailable.")

if patient_col and split_col:
    print("\nPatient leakage check:")
    patient_splits = df.groupby(patient_col)[split_col].nunique()
    leaked = patient_splits[patient_splits > 1]

    print("Patients appearing in multiple splits:", len(leaked))
    if len(leaked):
        print(leaked)

print("\n========== AUDIT COMPLETED ==========")
