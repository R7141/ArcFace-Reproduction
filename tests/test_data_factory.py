"""Tests for data_pipeline.factory (stage 3.2.1).

Directory data is synthetic (PIL images + build_manifest); RecordIO data uses
tests.recordio_fixture.  No real dataset is touched here.
"""

from __future__ import annotations

import gc
import os
import pickle
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import torch
from PIL import Image

from data_pipeline import (
    DataPipelineError,
    DatasetInfo,
    ImageLoadError,
    build_manifest,
    build_training_dataloader,
    build_training_dataset,
    build_training_loader,
)
from data_pipeline.manifest import load_class_to_idx
from tests.recordio_fixture import write_bundle
from training.class_mapping import mapping_sha256
from training.config import (
    ConfigError,
    DataConfig,
    ImageConfig,
    ModelConfig,
    RuntimeConfig,
    TrainConfig,
)

IDENTITIES = ("alice", "bob", "carol")


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (160, 160), color).save(path)


class _WorkerProbeDataset(torch.utils.data.Dataset):
    """Wrap a dataset and expose the worker PID as a third collated field."""

    def __init__(self, base: torch.utils.data.Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        tensor, label = self.base[index]
        info = torch.utils.data.get_worker_info()
        pid = os.getpid() if info is not None else -1
        return tensor, label, pid


class FactoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)

        # Synthetic directory dataset: 3 identities x 2 images.
        self.raw = self.base / "raw"
        self.manifests = self.base / "manifests"
        for index, identity in enumerate(IDENTITIES):
            for image_index in range(2):
                _write_image(
                    self.raw / identity / f"{image_index}.png",
                    (index * 70, image_index * 90, 30),
                )
        result = build_manifest(self.raw, self.manifests, val_image_ratio=0.0)
        self.manifest = result.train_manifest_path
        self.mapping = load_class_to_idx(result.class_to_idx_path)

        # Synthetic RecordIO bundle: 3 identities x 3 images + 3 placeholders.
        self.bundle_holder = tempfile.TemporaryDirectory()
        self.addCleanup(self.bundle_holder.cleanup)
        self.bundle_root = Path(self.bundle_holder.name) / "bundle"
        self.bundle = write_bundle(self.bundle_root)

    # -- config helpers ----------------------------------------------------
    def directory_config(self, **overrides) -> TrainConfig:
        fields = dict(
            dataset_type="directory",
            dataset_root=self.raw,
            manifest_path=self.manifest,
        )
        fields.update(overrides)
        return TrainConfig(data=DataConfig(**fields))

    def recordio_config(self, **overrides) -> TrainConfig:
        fields = dict(dataset_type="recordio", dataset_root=self.bundle_root)
        fields.update(overrides)
        return TrainConfig(data=DataConfig(**fields))

    # -- directory ---------------------------------------------------------
    def test_directory_dataset_and_info(self) -> None:
        dataset, info = build_training_dataset(self.directory_config())

        self.assertEqual(len(dataset), 6)
        self.assertIsInstance(info, DatasetInfo)
        self.assertEqual(info.dataset_type, "directory")
        self.assertEqual(info.root, self.raw)
        self.assertEqual(info.manifest, self.manifest)
        self.assertEqual(info.num_samples, 6)
        self.assertEqual(info.num_classes, 3)
        self.assertEqual(dict(info.class_to_idx), self.mapping)
        self.assertEqual(info.mapping_sha256, mapping_sha256(self.mapping))
        self.assertEqual(info.image_size, 112)
        self.assertEqual(info.num_channels, 3)

        tensor, label = dataset[0]
        self.assertEqual(tensor.shape, (3, 112, 112))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertIsInstance(label, int)
        self.assertTrue(0 <= label < info.num_classes)

    # -- recordio ----------------------------------------------------------
    def test_recordio_dataset_and_info(self) -> None:
        dataset, info = build_training_dataset(self.recordio_config())

        self.assertEqual(len(dataset), 9)
        self.assertEqual(info.dataset_type, "recordio")
        self.assertEqual(info.root, self.bundle_root)
        self.assertIsNone(info.manifest)
        self.assertEqual(info.num_samples, 9)
        self.assertEqual(info.num_classes, 3)
        self.assertEqual(dict(info.class_to_idx), self.bundle.class_to_idx)
        self.assertEqual(info.mapping_sha256, mapping_sha256(self.bundle.class_to_idx))

        tensor, label = dataset[0]
        self.assertEqual(tensor.shape, (3, 112, 112))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertIsInstance(label, int)
        self.assertTrue(0 <= label < info.num_classes)
        dataset.close()

    def test_recordio_explicit_paths(self) -> None:
        # Rename the triple and point the config at the custom names.
        custom = self.bundle_root / "custom"
        custom.mkdir()
        names = {}
        for original, new_name in (
            ("train.rec", "faces.rec"),
            ("train.idx", "faces.idx"),
            ("train.lst", "faces.lst"),
        ):
            (self.bundle_root / original).replace(custom / new_name)
            names[original] = custom / new_name

        config = self.recordio_config(
            rec_path=names["train.rec"],
            idx_path=names["train.idx"],
            train_list_path=names["train.lst"],
        )
        dataset, info = build_training_dataset(config)
        self.assertEqual(len(dataset), 9)
        self.assertEqual(info.num_samples, 9)
        dataset.close()

    # -- shared contract ---------------------------------------------------
    def test_both_sources_return_the_same_item_contract(self) -> None:
        directory, _ = build_training_dataset(self.directory_config())
        recordio, _ = build_training_dataset(self.recordio_config())
        self.addCleanup(recordio.close)

        for dataset in (directory, recordio):
            tensor, label = dataset[0]
            self.assertEqual(tuple(tensor.shape), (3, 112, 112))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertIsInstance(label, int)
            self.assertGreaterEqual(float(tensor.min()), -1.0)
            self.assertLessEqual(float(tensor.max()), 1.0)

    # -- DatasetInfo -------------------------------------------------------
    def test_dataset_info_is_immutable(self) -> None:
        _, info = build_training_dataset(self.recordio_config())
        with self.assertRaises(FrozenInstanceError):
            info.num_samples = 1  # type: ignore[misc]
        with self.assertRaises(TypeError):
            info.class_to_idx["alice"] = 99  # type: ignore[index]

    def test_dataset_info_pickles_through_the_proxy(self) -> None:
        _, info = build_training_dataset(self.recordio_config())
        clone = pickle.loads(pickle.dumps(info))
        self.assertEqual(clone.dataset_type, info.dataset_type)
        self.assertEqual(clone.num_samples, info.num_samples)
        self.assertEqual(dict(clone.class_to_idx), dict(info.class_to_idx))
        self.assertEqual(clone.mapping_sha256, info.mapping_sha256)
        with self.assertRaises(TypeError):
            clone.class_to_idx["alice"] = 99  # type: ignore[index]

    # -- error reporting ---------------------------------------------------
    def test_missing_directory_root_is_reported(self) -> None:
        config = self.directory_config(dataset_root=self.base / "absent")
        with self.assertRaises(DataPipelineError):
            build_training_dataset(config)

    def test_missing_manifest_is_reported(self) -> None:
        config = self.directory_config(manifest_path=self.base / "absent.csv")
        with self.assertRaises(DataPipelineError):
            build_training_dataset(config)

    def test_missing_class_mapping_is_reported(self) -> None:
        lonely = self.base / "lonely"
        lonely.mkdir()
        manifest = lonely / "casia_train.csv"
        manifest.write_text("path,identity,label\n", encoding="utf-8")
        config = self.directory_config(manifest_path=manifest)
        with self.assertRaises(DataPipelineError):
            build_training_dataset(config)

    def test_directory_missing_image_has_clear_error(self) -> None:
        dataset, _ = build_training_dataset(self.directory_config())
        missing = self.raw / "alice" / "0.png"
        index = next(
            index
            for index, record in enumerate(dataset.records)
            if record.relative_path == "alice/0.png"
        )
        missing.unlink()
        with self.assertRaises(ImageLoadError) as caught:
            dataset[index]
        message = str(caught.exception)
        self.assertIn("alice", message)
        self.assertIn("0.png", message)

    def test_direct_image_config_rejects_non_contract_values(self) -> None:
        with self.assertRaises(ConfigError):
            TrainConfig(
                data=self.recordio_config().data,
                image=ImageConfig(mean=(0.0, 0.0, 0.0)),
            )
        with self.assertRaises(ConfigError):
            DataConfig(
                dataset_type="recordio",
                dataset_root=self.bundle_root,
                num_workers=0,
                persistent_workers=True,
            )

    def test_missing_recordio_file_is_reported(self) -> None:
        (self.bundle_root / "train.idx").unlink()
        with self.assertRaises(DataPipelineError):
            build_training_dataset(self.recordio_config())

    def test_empty_recordio_listing_is_reported(self) -> None:
        (self.bundle_root / "train.lst").write_text("", encoding="utf-8")
        with self.assertRaises(DataPipelineError):
            build_training_dataset(self.recordio_config())

    def test_model_num_classes_mismatch_is_reported(self) -> None:
        config = TrainConfig(
            data=DataConfig(
                dataset_type="recordio", dataset_root=self.bundle_root
            ),
            model=ModelConfig(num_classes=999),
        )
        with self.assertRaises(DataPipelineError):
            build_training_dataset(config)

    # -- DataLoader --------------------------------------------------------
    def _batches(self, loader) -> list[int]:
        return [int(images.shape[0]) for images, _labels in loader]

    def test_dataloader_batch_contract(self) -> None:
        dataset, info = build_training_dataset(self.recordio_config())
        self.addCleanup(dataset.close)
        config = self.recordio_config(batch_size=4, num_workers=0, drop_last=False)
        loader = build_training_dataloader(dataset, config, shuffle=False)

        images, labels = next(iter(loader))
        self.assertEqual(images.shape, (4, 3, 112, 112))
        self.assertEqual(images.dtype, torch.float32)
        self.assertEqual(labels.dtype, torch.int64)
        self.assertTrue(int(labels.min()) >= 0)
        self.assertTrue(int(labels.max()) < info.num_classes)

    def test_drop_last_and_last_incomplete_batch(self) -> None:
        dataset, _ = build_training_dataset(self.recordio_config())
        self.addCleanup(dataset.close)

        keep = self._batches(
            build_training_dataloader(
                dataset,
                self.recordio_config(batch_size=2, drop_last=False),
                shuffle=False,
            )
        )
        drop = self._batches(
            build_training_dataloader(
                dataset,
                self.recordio_config(batch_size=2, drop_last=True),
                shuffle=False,
            )
        )
        self.assertEqual(keep, [2, 2, 2, 2, 1])  # 9 samples, last batch kept
        self.assertEqual(drop, [2, 2, 2, 2])  # final single sample dropped

    def test_dataloader_pin_memory(self) -> None:
        dataset, _ = build_training_dataset(self.recordio_config())
        self.addCleanup(dataset.close)

        auto = build_training_dataloader(
            dataset, self.recordio_config(pin_memory=None), shuffle=False
        )
        self.assertEqual(auto.pin_memory, bool(torch.cuda.is_available()))

        forced = build_training_dataloader(
            dataset, self.recordio_config(pin_memory=True), shuffle=False
        )
        self.assertTrue(forced.pin_memory)

    def test_persistent_workers_only_with_workers(self) -> None:
        dataset, _ = build_training_dataset(self.recordio_config())
        self.addCleanup(dataset.close)

        no_workers = build_training_dataloader(
            dataset,
            self.recordio_config(num_workers=0, persistent_workers=False),
            shuffle=False,
        )
        self.assertFalse(no_workers.persistent_workers)

        with_workers = build_training_dataloader(
            dataset,
            self.recordio_config(num_workers=2, persistent_workers=True),
            shuffle=False,
        )
        self.assertTrue(with_workers.persistent_workers)

    def test_windows_spawn_with_two_workers(self) -> None:
        dataset, _ = build_training_dataset(self.recordio_config())
        self.addCleanup(dataset.close)
        loader = build_training_dataloader(
            dataset,
            self.recordio_config(batch_size=3, num_workers=2, drop_last=False),
            shuffle=False,
        )
        total = 0
        for images, labels in loader:
            total += images.shape[0]
            self.assertEqual(images.shape[1:], (3, 112, 112))
            self.assertEqual(labels.dtype, torch.int64)
        self.assertEqual(total, 9)

    def test_directory_windows_spawn_with_two_workers(self) -> None:
        dataset, info = build_training_dataset(self.directory_config())
        loader = build_training_dataloader(
            dataset,
            self.directory_config(
                batch_size=2, num_workers=2, drop_last=False
            ),
            shuffle=False,
        )
        total = 0
        seen_labels: list[int] = []
        for images, labels in loader:
            total += images.shape[0]
            self.assertEqual(images.shape[1:], (3, 112, 112))
            self.assertEqual(images.dtype, torch.float32)
            self.assertEqual(labels.dtype, torch.int64)
            self.assertTrue(int(labels.min()) >= 0)
            self.assertTrue(int(labels.max()) < info.num_classes)
            seen_labels.extend(int(value) for value in labels.tolist())
        self.assertEqual(total, len(dataset))
        self.assertEqual(sorted(seen_labels), sorted(record.label for record in dataset.records))

    def test_seed_controls_shuffle_order(self) -> None:
        many = self.base / "many"
        write_bundle(
            many,
            identities=tuple(f"id{index:02d}" for index in range(12)),
            images_per_identity=1,
        )
        dataset, _ = build_training_dataset(
            self.recordio_config(dataset_root=many)
        )
        self.addCleanup(dataset.close)

        def order(seed: int) -> list[int]:
            config = self.recordio_config(
                dataset_root=many, batch_size=1, num_workers=0, drop_last=False
            )
            config = replace(config, runtime=RuntimeConfig(seed=seed))
            loader = build_training_dataloader(dataset, config, shuffle=True)
            return [int(label) for _images, label in loader]

        self.assertEqual(order(42), order(42))
        self.assertNotEqual(order(42), order(43))

    def _epoch_pids(self, loader) -> set[int]:
        pids: set[int] = set()
        for _images, _labels, batch_pids in loader:
            pids.update(int(pid) for pid in batch_pids.tolist())
        return pids

    def test_persistent_workers_reuse_across_epochs(self) -> None:
        dataset, _ = build_training_dataset(self.recordio_config())
        probe = _WorkerProbeDataset(dataset)
        config = self.recordio_config(
            batch_size=1,
            num_workers=2,
            persistent_workers=True,
            drop_last=False,
        )
        loader = build_training_dataloader(probe, config, shuffle=False)
        try:
            first_epoch = self._epoch_pids(loader)
            second_epoch = self._epoch_pids(loader)
        finally:
            # Dropping the loader shuts down its persistent workers.
            del loader
            gc.collect()
            dataset.close()

        self.assertTrue(first_epoch)
        self.assertEqual(first_epoch, second_epoch)

    def test_build_training_loader_convenience(self) -> None:
        loader, info = build_training_loader(
            self.recordio_config(batch_size=4, drop_last=False)
        )
        self.assertEqual(info.num_samples, 9)
        images, labels = next(iter(loader))
        self.assertEqual(images.shape[1:], (3, 112, 112))
        self.assertEqual(labels.dtype, torch.int64)


if __name__ == "__main__":
    unittest.main()
