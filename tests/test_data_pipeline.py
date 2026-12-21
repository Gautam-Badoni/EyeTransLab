import json
from pathlib import Path
import shutil
import tempfile
import unittest

import pandas as pd
from PIL import Image

from scripts.make_splits import CLASSES, build_manifest
from scripts.prepare_yolo26_data import prepare
from scripts.summarize import collect_metrics


class DataPipelineTests(unittest.TestCase):
    def make_images(self, root):
        for c, label in enumerate(sorted(CLASSES)):
            folder = root / "wrapped" / label
            folder.mkdir(parents=True)
            for n in range(20):
                Image.new("RGB", (12, 12), (c * 50, n, 25)).save(folder / f"{n}.png")

    def test_reproducibility_deduplication_and_disjointness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_images(root)
            folder = root / "wrapped" / "normal"
            shutil.copyfile(folder / "1.png", folder / "duplicate.png")
            a = build_manifest(root)
            b = build_manifest(root)
            pd.testing.assert_frame_equal(a, b)
            self.assertEqual(len(a), 80)
            self.assertEqual(a.sha256.nunique(), 80)
            self.assertEqual(set(a.split), {"train", "val", "test"})
            for split in ("train", "val", "test"):
                self.assertEqual(set(a[a.split == split].label), CLASSES)

    def test_reject_conflicting_exact_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_images(root)
            shutil.copyfile(root / "wrapped" / "normal" / "1.png",
                            root / "wrapped" / "cataract" / "conflict.png")
            with self.assertRaisesRegex(ValueError, "conflicting"):
                build_manifest(root)

    def test_invalid_fractions(self):
        with self.assertRaises(ValueError):
            build_manifest(".", train=.8, val=.3, test=.1)

    def test_yolo_preparation_refuses_stale_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_images(root)
            manifest = root / "manifest.csv"
            build_manifest(root).to_csv(manifest, index=False)
            out = root / "yolo"
            counts = prepare(manifest, out)
            self.assertEqual(int(counts.to_numpy().sum()), 80)
            self.assertEqual(len(list(out.rglob("*.png"))), 80)
            with self.assertRaises(FileExistsError):
                prepare(manifest, out)

    def test_summary_normalizes_cbam_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in [
                ("mobilevit", {"model": "mobilevit", "test_accuracy": .95, "macro_f1": .94, "macro_roc_auc": .98}),
                ("convnext_cbam_exp4", {"accuracy": .93, "macro_f1": .92, "macro_roc_auc_ovr": .97})
            ]:
                d = root / name
                d.mkdir()
                (d / "test_metrics.json").write_text(json.dumps(data))
            df = collect_metrics(root)
            self.assertEqual(df.iloc[0]["run"], "mobilevit")
            self.assertAlmostEqual(df.iloc[1]["test_accuracy"], .93)
            self.assertAlmostEqual(df.iloc[1]["macro_roc_auc"], .97)
