# Historical experiment record

The aggregate CSV was derived from `test_metrics.json` files supplied in the project archive. Values are historical records, not independently replicated or peer-reviewed. No per-image records, pretrained weights, checkpoints or original split CSV are published. The archive does not contain the full training dataset or the best transformer/ConvNeXt checkpoints needed to verify these values.

The original local split manifest contained 4,215 rows, without repeated paths or patient IDs:

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Cataract | 727 | 155 | 156 |
| Diabetic retinopathy | 768 | 165 | 165 |
| Glaucoma | 703 | 151 | 151 |
| Normal | 752 | 161 | 161 |
| Total | 2,950 | 632 | 633 |

Identical `convnext` and `convnext2` metric records are listed once. CBAM uses a separate historical metric schema; accuracy and macro one-vs-rest AUC fields were normalized without altering values. Configuration-to-run mapping, exact checkpoints, data provenance, multi-seed variance and patient-disjointness have not been independently verified. No YOLO test accuracy is claimed because a comparable verified summary was not supplied.

## Recommended future evaluation

Use a fixed patient- or source-group-disjoint split if metadata permits; assess duplicates beyond exact hashes; use validation macro-F1 for selection; report accuracy, macro-F1, per-class recall, one-vs-rest AUC, uncertainty across seeds and an external held-out dataset where feasible. Report the number and type of test samples with each metric. Do not interpret image-level results as clinical validity.

The revised split generator is deterministic for the same input and software, but may not recreate the original split because the historical manifest was not redistributed and discovery/deduplication behavior was improved.
