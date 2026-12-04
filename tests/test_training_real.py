"""Real-data tests for the stage 3.2.1 factory.

RecordIO uses the shipped ``faces_webface_112x112`` bundle::

    set ARCFACE_DATASET_ROOT=A:\\桌面\\机器学习\\faces_webface_112x112
    python -m unittest tests.test_training_real -v

The directory pipeline has no real data on member A.  Those tests are
**skipped with an explicit reason** unless both env vars point at real files::

    ARCFACE_DATASET_DIRECTORY_ROOT=<raw root>
    ARCFACE_DATASET_DIRECTORY_MANIFEST=<casia_train.csv>

A skip is reported separately and is never counted as a pass.
"""

from __future__ import annotations

import os
import pickle
import unittest
from pathlib import Path

import torch

from data_pipeline import build_training_dataloader, build_training_dataset
from training.class_mapping import mapping_sha256
from training.config import DataConfig, TrainConfig

RECORDIO_ROOT_ENV = "ARCFACE_DATASET_ROOT"
DIRECTORY_ROOT_ENV = "ARCFACE_DATASET_DIRECTORY_ROOT"
DIRECTORY_MANIFEST_ENV = "ARCFACE_DATASET_DIRECTORY_MANIFEST"
PICKLE_LIMIT = 32 * 1024 * 1024


def _env_dir(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_dir() else None


def _env_file(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_file() else None


class RecordIOFactoryRealTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = _env_dir(RECORDIO_ROOT_ENV)
        if cls.root is None:
            raise unittest.SkipTest(
                f"set {RECORDIO_ROOT_ENV} to the faces_webface_112x112 directory"
            )

    def config(self, **overrides) -> TrainConfig:
        fields = dict(dataset_type="recordio", dataset_root=self.root)
        fields.update(overrides)
        return TrainConfig(data=DataConfig(**fields))

    def test_dataset_info_and_contract(self) -> None:
        dataset, info = build_training_dataset(self.config())
        self.addCleanup(dataset.close)

        self.assertEqual(info.dataset_type, "recordio")
        self.assertEqual(info.num_samples, len(dataset))
        self.assertEqual(info.num_samples, len(dataset.image_entries))
        self.assertEqual(info.num_classes, 10572)
        self.assertEqual(info.num_classes, len(info.class_to_idx))
        self.assertEqual(dict(info.class_to_idx), dataset.class_to_idx)
        self.assertEqual(info.mapping_sha256, mapping_sha256(dataset.class_to_idx))

        tensor, label = dataset[0]
        self.assertEqual(tensor.shape, (3, 112, 112))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(label, dataset.class_to_idx[dataset.image_entries[0].identity])
        self.assertTrue(0 <= label < info.num_classes)

    def test_mapping_is_deterministic_across_builds(self) -> None:
        first, first_info = build_training_dataset(self.config())
        second, second_info = build_training_dataset(self.config())
        self.addCleanup(first.close)
        self.addCleanup(second.close)
        self.assertEqual(first_info.mapping_sha256, second_info.mapping_sha256)
        self.assertEqual(dict(first_info.class_to_idx), dict(second_info.class_to_idx))
        # Labels are not re-assigned by the factory.
        self.assertEqual(first_info.num_classes, len(first.class_to_idx))

    def test_pickle_stays_under_32_mib(self) -> None:
        dataset, info = build_training_dataset(self.config())
        self.addCleanup(dataset.close)

        blob = pickle.dumps(dataset, protocol=pickle.HIGHEST_PROTOCOL)
        self.assertLessEqual(
            len(blob),
            PICKLE_LIMIT,
            f"dataset pickle is {len(blob) / 1048576:.2f} MiB; "
            f"limit is {PICKLE_LIMIT / 1048576:.0f} MiB",
        )

        clone = pickle.loads(blob)
        self.addCleanup(clone.close)
        self.assertEqual(clone._lst_sha256, dataset._lst_sha256)
        self.assertEqual(len(clone), info.num_samples)

        for index in (0, len(dataset) // 2, len(dataset) - 1):
            expected_tensor, expected_label = dataset[index]
            actual_tensor, actual_label = clone[index]
            self.assertEqual(actual_label, expected_label)
            self.assertTrue(torch.equal(actual_tensor, expected_tensor))
            self.assertEqual(clone.sample_record(index), dataset.sample_record(index))

        self.assertEqual(len(clone.entries), len(dataset.entries))
        self.assertEqual(len(clone.image_entries), len(dataset.image_entries))
        self.assertEqual(clone.entries[0], dataset.entries[0])
        self.assertEqual(clone.entries[-1], dataset.entries[-1])
        self.assertEqual(clone.image_entries[0], dataset.image_entries[0])
        self.assertEqual(clone.image_entries[-1], dataset.image_entries[-1])

    def test_dataloader_batch_feeds_the_model(self) -> None:
        from models import FaceRecognitionModel

        dataset, info = build_training_dataset(self.config(batch_size=8))
        self.addCleanup(dataset.close)
        loader = build_training_dataloader(dataset, self.config(batch_size=8), shuffle=False)
        images, labels = next(iter(loader))

        self.assertEqual(images.shape, (8, 3, 112, 112))
        self.assertEqual(labels.dtype, torch.int64)
        self.assertTrue(int(labels.min()) >= 0)
        self.assertTrue(int(labels.max()) < info.num_classes)

        model = FaceRecognitionModel(num_classes=info.num_classes)
        logits = model(images, labels)
        self.assertEqual(logits.shape, (8, info.num_classes))
        self.assertTrue(torch.isfinite(logits).all())


class DirectoryFactoryRealTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = _env_dir(DIRECTORY_ROOT_ENV)
        cls.manifest = _env_file(DIRECTORY_MANIFEST_ENV)
        if cls.root is None or cls.manifest is None:
            raise unittest.SkipTest(
                "no real directory dataset on this machine: set "
                f"{DIRECTORY_ROOT_ENV} and {DIRECTORY_MANIFEST_ENV}; "
                "the synthetic directory tests in test_data_factory.py are the "
                "completed coverage for member A"
            )

    def test_directory_factory(self) -> None:
        config = TrainConfig(
            data=DataConfig(
                dataset_type="directory",
                dataset_root=self.root,
                manifest_path=self.manifest,
            )
        )
        dataset, info = build_training_dataset(config)
        self.assertEqual(info.dataset_type, "directory")
        self.assertEqual(info.num_samples, len(dataset))
        tensor, label = dataset[0]
        self.assertEqual(tensor.shape, (3, 112, 112))
        self.assertTrue(0 <= label < info.num_classes)


if __name__ == "__main__":
    unittest.main()
