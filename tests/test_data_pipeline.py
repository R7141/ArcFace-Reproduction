"""Unit tests for the CASIA-WebFace data pipeline (stage 3.1).

All images are synthetic and generated in a temporary directory; no real
dataset is downloaded or read.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from data_pipeline import (
    CasiaWebFaceDataset,
    DatasetScanError,
    ImageLoadError,
    ManifestError,
    Record,
    build_class_to_idx,
    build_dataloader,
    build_manifest,
    load_class_to_idx,
    read_manifest,
    split_by_image,
    validate_manifest,
    write_class_to_idx,
    write_manifest,
)

IDENTITIES = ("alice", "bob", "carol")


def _write_image(
    path: Path,
    color=(255, 0, 0),
    size: tuple[int, int] = (160, 160),
    mode: str = "RGB",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color).save(path)


class DataPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "raw"
        self.out = Path(self._tmp.name) / "manifests"

        # 3 identities x 2 images = 6 images
        for index, identity in enumerate(IDENTITIES):
            for image_index in range(2):
                _write_image(
                    self.root / identity / f"{image_index}.png",
                    color=(index * 60, image_index * 80, 30),
                )

    # --- building ---------------------------------------------------------
    def test_build_manifest_and_mapping(self) -> None:
        result = build_manifest(self.root, self.out)

        mapping = load_class_to_idx(result.class_to_idx_path)
        self.assertEqual(list(mapping), list(IDENTITIES))
        self.assertEqual(list(mapping.values()), [0, 1, 2])

        records = read_manifest(result.train_manifest_path)
        self.assertEqual(len(records), 6)
        self.assertEqual({r.identity for r in records}, set(IDENTITIES))
        for record in records:
            self.assertEqual(mapping[record.identity], record.label)
            self.assertFalse(Path(record.relative_path).is_absolute())
            self.assertTrue((self.root / record.relative_path).is_file())

        self.assertEqual(result.stats["identities"], 3)
        self.assertEqual(result.stats["images"], 6)
        self.assertEqual(result.stats["corrupt_images"], 0)
        self.assertTrue(result.inventory_path.is_file())

    def test_mapping_is_deterministic(self) -> None:
        first = build_manifest(self.root, self.out)
        second = build_manifest(self.root, Path(self._tmp.name) / "manifests2")

        self.assertEqual(
            first.class_to_idx_path.read_bytes(), second.class_to_idx_path.read_bytes()
        )
        self.assertEqual(
            first.train_manifest_path.read_bytes(),
            second.train_manifest_path.read_bytes(),
        )

    def test_class_to_idx_is_sorted_and_contiguous(self) -> None:
        mapping = build_class_to_idx(["zoe", "alice", "bob", "alice"])
        self.assertEqual(list(mapping), ["alice", "bob", "zoe"])
        self.assertEqual(list(mapping.values()), [0, 1, 2])

    def test_corrupt_image_is_audited_and_excluded(self) -> None:
        bad = self.root / "alice" / "bad.jpg"
        bad.write_bytes(b"this is not an image")

        result = build_manifest(self.root, self.out)

        records = read_manifest(result.train_manifest_path)
        self.assertNotIn("alice/bad.jpg", {r.relative_path for r in records})
        self.assertEqual(result.stats["corrupt_images"], 1)

        self.assertIsNotNone(result.corrupt_path)
        corrupt_text = result.corrupt_path.read_text(encoding="utf-8")
        self.assertIn("alice/bad.jpg", corrupt_text)
        self.assertIn("path,error", corrupt_text)

    def test_empty_dataset_raises(self) -> None:
        empty = Path(self._tmp.name) / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(DatasetScanError, "no identity"):
            build_manifest(empty, self.out)

        no_images = Path(self._tmp.name) / "no_images"
        (no_images / "alice").mkdir(parents=True)
        with self.assertRaisesRegex(DatasetScanError, "no decodable images"):
            build_manifest(no_images, self.out)

    # --- validation -------------------------------------------------------
    def test_validate_detects_missing_file(self) -> None:
        result = build_manifest(self.root, self.out)
        records = read_manifest(result.train_manifest_path)
        (self.root / records[0].relative_path).unlink()

        with self.assertRaisesRegex(ManifestError, "missing"):
            validate_manifest(
                result.train_manifest_path,
                self.root,
                load_class_to_idx(result.class_to_idx_path),
            )

    def test_validate_detects_wrong_header(self) -> None:
        bad = self.out / "bad.csv"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text("file,identity,label\na/0.png,alice,0\n", encoding="utf-8")
        with self.assertRaisesRegex(ManifestError, "expected header"):
            read_manifest(bad)

    def test_validate_detects_label_mismatch(self) -> None:
        result = build_manifest(self.root, self.out)
        mapping = load_class_to_idx(result.class_to_idx_path)
        wrong = {key: (value + 1) % len(mapping) for key, value in mapping.items()}

        with self.assertRaisesRegex(ManifestError, "expected"):
            validate_manifest(result.train_manifest_path, self.root, wrong)

    def test_manifest_rejects_absolute_path(self) -> None:
        manifest = self.out / "abs.csv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            "path,identity,label\nC:/data/alice.png,alice,0\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(ManifestError, "absolute path"):
            read_manifest(manifest)

    def test_class_to_idx_rejects_non_contiguous_labels(self) -> None:
        path = self.out / "bad_mapping.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"a": 0, "b": 2}), encoding="utf-8")
        with self.assertRaisesRegex(ManifestError, "contiguous"):
            load_class_to_idx(path)

    def test_write_class_to_idx_validates(self) -> None:
        with self.assertRaisesRegex(ManifestError, "contiguous"):
            write_class_to_idx(self.out / "x.json", {"a": 0, "b": 2})

    # --- split ------------------------------------------------------------
    def test_split_by_image_keeps_train_sample_and_no_overlap(self) -> None:
        result = build_manifest(self.root, self.out)
        records = read_manifest(result.train_manifest_path)

        train, val = split_by_image(records, val_ratio=0.5, seed=7)
        self.assertTrue(val)
        self.assertFalse(
            {r.relative_path for r in train} & {r.relative_path for r in val}
        )
        train_identities = {r.identity for r in train}
        self.assertEqual(train_identities, set(IDENTITIES))

        train2, val2 = split_by_image(records, val_ratio=0.5, seed=7)
        self.assertEqual([r.relative_path for r in train], [r.relative_path for r in train2])
        self.assertEqual([r.relative_path for r in val], [r.relative_path for r in val2])

    # --- dataset / preprocessing -----------------------------------------
    def test_dataset_preprocessing_contract(self) -> None:
        root = Path(self._tmp.name) / "single"
        _write_image(root / "white" / "w.png", color=(255, 255, 255))
        result = build_manifest(root, Path(self._tmp.name) / "single_manifests")

        dataset = CasiaWebFaceDataset(root, result.train_manifest_path)
        image, label = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 112, 112))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(label, 0)
        self.assertTrue(torch.allclose(image, torch.ones_like(image), atol=1e-5))

    def test_dataset_converts_grayscale_to_rgb(self) -> None:
        root = Path(self._tmp.name) / "gray"
        _write_image(root / "alice" / "g.png", color=128, mode="L")
        result = build_manifest(root, Path(self._tmp.name) / "gray_manifests")

        dataset = CasiaWebFaceDataset(root, result.train_manifest_path)
        image, _ = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 112, 112))
        self.assertTrue(torch.allclose(image[0], image[1], atol=0))
        self.assertTrue(torch.allclose(image[1], image[2], atol=0))
        expected = (128 / 255.0 - 0.5) / 0.5
        self.assertAlmostEqual(image[0].mean().item(), expected, places=4)

    def test_dataloader_batch(self) -> None:
        result = build_manifest(self.root, self.out)
        dataset = CasiaWebFaceDataset(self.root, result.train_manifest_path)
        loader = build_dataloader(dataset, batch_size=2, shuffle=False, num_workers=0)

        images, labels = next(iter(loader))
        self.assertEqual(tuple(images.shape), (2, 3, 112, 112))
        self.assertEqual(tuple(labels.shape), (2,))
        self.assertEqual(labels.dtype, torch.long)
        self.assertTrue(torch.isfinite(images).all().item())

    def test_dataset_reports_corrupt_file_with_path(self) -> None:
        root = Path(self._tmp.name) / "broken"
        (root / "alice").mkdir(parents=True)
        (root / "alice" / "bad.jpg").write_bytes(b"not an image")
        manifest = Path(self._tmp.name) / "broken.csv"
        write_manifest(manifest, [Record("alice/bad.jpg", "alice", 0)])

        dataset = CasiaWebFaceDataset(root, manifest)
        with self.assertRaisesRegex(ImageLoadError, "bad.jpg"):
            _ = dataset[0]

    def test_build_dataloader_rejects_bad_arguments(self) -> None:
        result = build_manifest(self.root, self.out)
        dataset = CasiaWebFaceDataset(self.root, result.train_manifest_path)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            build_dataloader(dataset, batch_size=0)
        with self.assertRaisesRegex(ValueError, "num_workers"):
            build_dataloader(dataset, num_workers=-1)


if __name__ == "__main__":
    unittest.main()
