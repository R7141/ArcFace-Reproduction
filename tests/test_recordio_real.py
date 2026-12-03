"""Real-data tests for the RecordIO adapter and the verification loaders.

These tests only run when the dataset is present on this machine::

    set ARCFACE_DATASET_ROOT=<path>/faces_webface_112x112
    python -m pytest tests/test_recordio_real.py -v

Without the environment variable every test is skipped, so the suite stays
green on machines that legitimately have no dataset.  The tests assert
*structural invariants* (alignment, label consistency, image size, pair
cardinality) rather than hard coded totals; the measured totals are written to
``docs/reports/dataset-adapter-test-report.md``.
"""

from __future__ import annotations

import io
import os
import random
import unittest
from pathlib import Path

import torch
from PIL import Image

from data_pipeline import build_dataloader
from data_pipeline.integrity import inspect_record_bundle, inspect_verification_bins
from data_pipeline.recordio import RecordIOReader
from data_pipeline.train_list import (
    annotated_entries,
    build_class_mapping,
    check_label_consistency,
    read_train_lst,
)
from data_pipeline.verification import VerificationPairDataset, load_verification_set
from data_pipeline.webface import WebFaceRecordDataset

ROOT_ENV = "ARCFACE_DATASET_ROOT"


def dataset_root() -> Path | None:
    value = os.environ.get(ROOT_ENV, "").strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_dir() else None


def requires_dataset(func):  # type: ignore[no-untyped-def]
    return unittest.skipUnless(
        dataset_root() is not None,
        f"set {ROOT_ENV} to run against the real dataset",
    )(func)


class RecordBundleRealTest(unittest.TestCase):
    @requires_dataset
    def test_listing_and_mapping(self) -> None:
        root = dataset_root()
        entries = read_train_lst(root / "train.lst")
        mapping = build_class_mapping(entries)
        image_rows = annotated_entries(entries)

        self.assertGreater(len(entries), 0)
        self.assertGreater(len(image_rows), 0)
        self.assertGreaterEqual(len(mapping), 1000)
        # the shipped listing already encodes the frozen mapping
        self.assertEqual(check_label_consistency(entries, mapping), [])

    @requires_dataset
    def test_record_and_listing_are_aligned(self) -> None:
        root = dataset_root()
        entries = annotated_entries(read_train_lst(root / "train.lst"))
        reader = RecordIOReader(root / "train.rec", root / "train.idx")

        self.assertEqual(reader.is_image(len(entries) - 1), True)
        self.assertEqual(reader.is_image(len(entries)), False)
        self.assertGreater(len(reader), len(entries))

    @requires_dataset
    def test_image_record_boundary(self) -> None:
        root = dataset_root()
        entries = annotated_entries(read_train_lst(root / "train.lst"))
        reader = RecordIOReader(root / "train.rec", root / "train.idx")
        image_records = reader.count_leading_images()

        self.assertEqual(image_records, len(entries))
        self.assertGreater(len(reader), image_records)

    @requires_dataset
    def test_sampled_images_decode_to_112(self) -> None:
        root = dataset_root()
        entries = annotated_entries(read_train_lst(root / "train.lst"))
        reader = RecordIOReader(root / "train.rec", root / "train.idx")
        rng = random.Random(42)
        picked = rng.sample(range(len(entries)), 64)

        for index in picked:
            with Image.open(io.BytesIO(reader.read_image(index))) as image:
                self.assertEqual(image.size, (112, 112), f"record {index}")

    @requires_dataset
    def test_dataset_contract(self) -> None:
        root = dataset_root()
        dataset = WebFaceRecordDataset(root)

        self.assertEqual(len(dataset), len(dataset.image_entries))
        self.assertEqual(dataset.num_classes, 10572)

        for index in (0, len(dataset) // 2, len(dataset) - 1):
            tensor, label = dataset[index]
            self.assertEqual(tensor.shape, (3, 112, 112))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(label, dataset.class_to_idx[dataset.image_entries[index].identity])
            self.assertTrue(0 <= label < dataset.num_classes)

    @requires_dataset
    def test_dataloader_batch_feeds_the_model(self) -> None:
        from models import FaceRecognitionModel

        root = dataset_root()
        dataset = WebFaceRecordDataset(root)
        loader = build_dataloader(dataset, batch_size=8, shuffle=True, num_workers=0)
        images, labels = next(iter(loader))

        self.assertEqual(images.shape, (8, 3, 112, 112))
        self.assertEqual(labels.dtype, torch.int64)
        self.assertTrue(int(labels.max()) < dataset.num_classes)

        model = FaceRecognitionModel(num_classes=dataset.num_classes)
        logits = model(images, labels)
        self.assertEqual(logits.shape, (8, dataset.num_classes))
        self.assertTrue(torch.isfinite(logits).all())

        model.eval()
        with torch.no_grad():
            embeddings = model.extract_features(images, normalize=True)
        self.assertEqual(embeddings.shape, (8, 512))
        self.assertTrue(torch.allclose(embeddings.norm(dim=1), torch.ones(8), atol=1e-4))

    @requires_dataset
    def test_integrity_report_is_clean(self) -> None:
        root = dataset_root()
        report = inspect_record_bundle(root, sample=64, scan="sample")
        self.assertTrue(report.alignment_ok)
        self.assertTrue(report.labels_match_mapping)
        self.assertEqual(report.decode_failed, 0)
        self.assertEqual(report.decode_rate_pct, 100.0)
        self.assertEqual(report.image_sizes, {"112x112": 64})


class VerificationBundleRealTest(unittest.TestCase):
    @requires_dataset
    def test_all_six_bins_load_and_pair(self) -> None:
        root = dataset_root()
        reports = {report.name: report for report in inspect_verification_bins(root, sample=64)}

        for name, report in reports.items():
            self.assertEqual(report.problems, (), f"{name}: {report.problems}")
            self.assertEqual(report.images, report.pairs * 2, name)
            self.assertGreater(report.pairs, 0, name)
            self.assertEqual(report.decode_rate_pct, 100.0, name)
            self.assertEqual(report.image_sizes, {"112x112": report.decode_sampled}, name)

    @requires_dataset
    def test_lfw_pair_dataset_is_usable(self) -> None:
        root = dataset_root()
        loaded = load_verification_set(root / "lfw.bin")
        self.assertEqual(loaded.num_images, loaded.num_pairs * 2)

        dataset = VerificationPairDataset(loaded)
        self.assertEqual(len(dataset), loaded.num_pairs)
        left, right, same = dataset[0]
        self.assertEqual(left.shape, (3, 112, 112))
        self.assertEqual(right.shape, (3, 112, 112))
        self.assertIn(same, (0, 1))


if __name__ == "__main__":
    unittest.main()
