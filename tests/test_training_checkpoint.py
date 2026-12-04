"""Checkpoint save/load, validation and atomicity tests (stage 3.2.2)."""

from __future__ import annotations

import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from data_pipeline import DatasetInfo
from training.checkpoint import (
    CheckpointError,
    load_checkpoint,
    restore_checkpoint,
    restore_rng_state,
    save_checkpoint,
    validate_checkpoint,
)
from training.class_mapping import mapping_sha256
from training.config import DataConfig, TrainConfig, TrainingConfig

_UNSET = object()


class _TinyModel(nn.Module):
    """Small stand-in with the structural attributes a checkpoint validates."""

    def __init__(
        self,
        num_classes: int = 3,
        head_type: str = "arcface",
        embedding_dim: int = 8,
        scale: float | None = 64.0,
        margin: float | None = 0.5,
    ) -> None:
        super().__init__()
        self.head_type = head_type
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.scale = scale
        self.margin = margin
        self.linear = nn.Linear(embedding_dim, num_classes)

    def forward(self, images: torch.Tensor, labels: torch.Tensor | None = None):
        return self.linear(images)


class CheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.mapping = {"alice": 0, "bob": 1, "carol": 2}
        self.info = DatasetInfo(
            dataset_type="recordio",
            root=self.root,
            manifest=None,
            num_samples=6,
            num_classes=3,
            class_to_idx=self.mapping,
            mapping_sha256=mapping_sha256(self.mapping),
        )
        self.config = TrainConfig(
            data=DataConfig(dataset_type="recordio", dataset_root=self.root),
            training=TrainingConfig(output_dir=self.root / "run"),
        )
        self.model = _TinyModel()
        self.optimizer = SGD(self.model.parameters(), lr=0.1)
        self.scheduler = StepLR(self.optimizer, step_size=1, gamma=0.5)
        self.path = self.root / "checkpoints" / "last.pt"
        self.stats = {
            "epoch": 1,
            "global_step": 4,
            "average_loss": 1.25,
            "learning_rate": 0.1,
            "samples_seen": 12,
            "epoch_duration_seconds": 0.5,
        }

    def save(
        self,
        *,
        epoch: int = 1,
        stats: dict | None = None,
        scheduler=_UNSET,
        config: TrainConfig | None = None,
        path: Path | None = None,
    ) -> None:
        save_checkpoint(
            path or self.path,
            epoch=epoch,
            global_step=4,
            samples_seen=12,
            epoch_stats=stats or self.stats,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler if scheduler is _UNSET else scheduler,
            scaler=None,
            config=config or self.config,
            dataset_info=self.info,
        )

    def test_save_load_and_restore(self) -> None:
        self.save()
        checkpoint = load_checkpoint(self.path)
        self.assertEqual(checkpoint["format_version"], 2)
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertEqual(checkpoint["global_step"], 4)
        self.assertEqual(checkpoint["samples_seen"], 12)
        for key in (
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "model_config",
            "training_config",
            "class_to_idx",
            "mapping_sha256",
            "random_state",
            "numpy_random_state",
            "torch_rng_state",
            "cuda_rng_states",
            "grad_scaler_state",
            "epoch_stats",
        ):
            self.assertIn(key, checkpoint)
        self.assertIsNone(checkpoint["grad_scaler_state"])
        self.assertEqual(checkpoint["epoch_stats"], self.stats)
        validate_checkpoint(
            checkpoint,
            model=self.model,
            dataset_info=self.info,
            config=self.config,
            scheduler=self.scheduler,
        )

        restored_model = _TinyModel()
        restored_optimizer = SGD(restored_model.parameters(), lr=0.1)
        restored_scheduler = StepLR(restored_optimizer, step_size=1, gamma=0.5)
        restore_checkpoint(
            checkpoint,
            model=restored_model,
            optimizer=restored_optimizer,
            scheduler=restored_scheduler,
            scaler=None,
        )

        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, restored_model.state_dict()[key]))
        self.assertEqual(
            restored_optimizer.state_dict()["param_groups"],
            self.optimizer.state_dict()["param_groups"],
        )
        self.assertEqual(
            restored_scheduler.state_dict(), self.scheduler.state_dict()
        )

    def test_mapping_sha_mismatch_is_rejected(self) -> None:
        self.save()
        checkpoint = load_checkpoint(self.path)
        other_mapping = {"alice": 0, "bob": 1, "zoe": 2}
        other_info = DatasetInfo(
            dataset_type="recordio",
            root=self.root,
            manifest=None,
            num_samples=6,
            num_classes=3,
            class_to_idx=other_mapping,
            mapping_sha256=mapping_sha256(other_mapping),
        )
        with self.assertRaises(CheckpointError):
            validate_checkpoint(
                checkpoint,
                model=self.model,
                dataset_info=other_info,
                config=self.config,
                scheduler=self.scheduler,
            )

    def test_model_config_mismatch_is_rejected(self) -> None:
        self.save()
        checkpoint = load_checkpoint(self.path)
        with self.assertRaises(CheckpointError):
            validate_checkpoint(
                checkpoint,
                model=_TinyModel(num_classes=4),
                dataset_info=self.info,
                config=self.config,
                scheduler=self.scheduler,
            )
        with self.assertRaises(CheckpointError):
            validate_checkpoint(
                checkpoint,
                model=_TinyModel(head_type="softmax", scale=None, margin=None),
                dataset_info=self.info,
                config=self.config,
                scheduler=self.scheduler,
            )

    def altered_config(self, **training_changes) -> TrainConfig:
        return replace(
            self.config,
            training=replace(self.config.training, **training_changes),
        )

    def test_protected_training_config_mismatches_are_rejected(self) -> None:
        self.save()
        checkpoint = load_checkpoint(self.path)
        changes = [
            {"optimizer": "adamw"},
            {"learning_rate": 0.2},
            {"momentum": 0.8},
            {"weight_decay": 0.002},
            {"scheduler": "multistep"},
            {"step_size": 2},
            {"gamma": 0.2},
            {"milestones": (1, 2)},
            {"t_max": 5},
            {"eta_min": 0.01},
            {"use_amp": True},
            {"gradient_clip_norm": 1.0},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(CheckpointError):
                validate_checkpoint(
                    checkpoint,
                    model=self.model,
                    dataset_info=self.info,
                    config=self.altered_config(**change),
                    scheduler=self.scheduler,
                )

    def test_allowed_training_changes_pass(self) -> None:
        self.save()
        checkpoint = load_checkpoint(self.path)
        changed = self.altered_config(
            epochs=20,
            log_interval=20,
            checkpoint_interval=2,
            output_dir=self.root / "other_run",
        )
        validate_checkpoint(
            checkpoint,
            model=self.model,
            dataset_info=self.info,
            config=changed,
            scheduler=self.scheduler,
        )

    def test_epochs_unchanged_allowed(self) -> None:
        self.save()
        checkpoint = load_checkpoint(self.path)
        validate_checkpoint(
            checkpoint,
            model=self.model,
            dataset_info=self.info,
            config=self.config,
            scheduler=self.scheduler,
        )

    def test_epochs_decrease_is_rejected(self) -> None:
        self.save()
        checkpoint = load_checkpoint(self.path)
        for epochs in (5, 9):
            with self.subTest(epochs=epochs), self.assertRaises(CheckpointError):
                validate_checkpoint(
                    checkpoint,
                    model=self.model,
                    dataset_info=self.info,
                    config=self.altered_config(epochs=epochs),
                    scheduler=self.scheduler,
                )

    def test_epochs_increase_is_allowed(self) -> None:
        self.save(config=self.altered_config(epochs=1))
        checkpoint = load_checkpoint(self.path)
        validate_checkpoint(
            checkpoint,
            model=self.model,
            dataset_info=self.info,
            config=self.altered_config(epochs=2),
            scheduler=self.scheduler,
        )

    def test_epochs_below_completed_epoch_is_rejected(self) -> None:
        stats = {**self.stats, "epoch": 2}
        self.save(epoch=2, stats=stats)
        checkpoint = load_checkpoint(self.path)
        with self.assertRaises(CheckpointError):
            validate_checkpoint(
                checkpoint,
                model=self.model,
                dataset_info=self.info,
                config=self.altered_config(epochs=1),
                scheduler=self.scheduler,
            )

    def cosine_config(self, *, epochs: int, t_max: int | None) -> TrainConfig:
        return self.altered_config(
            scheduler="cosine", epochs=epochs, t_max=t_max
        )

    def test_cosine_same_config_passes(self) -> None:
        config = self.cosine_config(epochs=2, t_max=None)
        scheduler = CosineAnnealingLR(self.optimizer, T_max=2)
        self.save(config=config, scheduler=scheduler)
        checkpoint = load_checkpoint(self.path)
        validate_checkpoint(
            checkpoint,
            model=self.model,
            dataset_info=self.info,
            config=config,
            scheduler=scheduler,
        )

    def test_cosine_explicit_tmax_change_is_rejected(self) -> None:
        saved_config = self.cosine_config(epochs=2, t_max=2)
        scheduler = CosineAnnealingLR(self.optimizer, T_max=2)
        self.save(config=saved_config, scheduler=scheduler)
        checkpoint = load_checkpoint(self.path)
        changed = self.cosine_config(epochs=2, t_max=3)
        with self.assertRaises(CheckpointError):
            validate_checkpoint(
                checkpoint,
                model=self.model,
                dataset_info=self.info,
                config=changed,
                scheduler=CosineAnnealingLR(self.optimizer, T_max=3),
            )

    def test_cosine_epochs_change_with_implicit_tmax_is_rejected(self) -> None:
        saved_config = self.cosine_config(epochs=2, t_max=None)
        scheduler = CosineAnnealingLR(self.optimizer, T_max=2)
        self.save(config=saved_config, scheduler=scheduler)
        checkpoint = load_checkpoint(self.path)
        changed = self.cosine_config(epochs=4, t_max=None)
        with self.assertRaises(CheckpointError):
            validate_checkpoint(
                checkpoint,
                model=self.model,
                dataset_info=self.info,
                config=changed,
                scheduler=CosineAnnealingLR(self.optimizer, T_max=4),
            )

    def test_cosine_epochs_change_with_explicit_tmax_is_allowed(self) -> None:
        saved_config = self.cosine_config(epochs=2, t_max=2)
        scheduler = CosineAnnealingLR(self.optimizer, T_max=2)
        self.save(config=saved_config, scheduler=scheduler)
        checkpoint = load_checkpoint(self.path)
        changed = self.cosine_config(epochs=4, t_max=2)
        validate_checkpoint(
            checkpoint,
            model=self.model,
            dataset_info=self.info,
            config=changed,
            scheduler=CosineAnnealingLR(self.optimizer, T_max=2),
        )

    def test_cosine_scheduler_state_tmax_mismatch_is_rejected(self) -> None:
        config = self.cosine_config(epochs=2, t_max=2)
        scheduler = CosineAnnealingLR(self.optimizer, T_max=2)
        self.save(config=config, scheduler=scheduler)
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        payload["scheduler_state_dict"]["T_max"] = 3
        torch.save(payload, self.path)
        checkpoint = load_checkpoint(self.path)
        with self.assertRaises(CheckpointError):
            validate_checkpoint(
                checkpoint,
                model=self.model,
                dataset_info=self.info,
                config=config,
                scheduler=scheduler,
            )

    def test_scheduler_none_roundtrip(self) -> None:
        self.save(scheduler=None)
        checkpoint = load_checkpoint(self.path)
        self.assertIsNone(checkpoint["scheduler_state_dict"])
        validate_checkpoint(
            checkpoint,
            model=self.model,
            dataset_info=self.info,
            config=self.config,
            scheduler=None,
        )
        restored_model = _TinyModel()
        restored_optimizer = SGD(restored_model.parameters(), lr=0.1)
        restore_checkpoint(
            checkpoint,
            model=restored_model,
            optimizer=restored_optimizer,
            scheduler=None,
            scaler=None,
        )
        self.assertEqual(
            restored_optimizer.state_dict()["param_groups"],
            self.optimizer.state_dict()["param_groups"],
        )

    def test_scheduler_none_checkpoint_rejects_scheduler(self) -> None:
        self.save(scheduler=None)
        checkpoint = load_checkpoint(self.path)
        with self.assertRaises(CheckpointError):
            validate_checkpoint(
                checkpoint,
                model=self.model,
                dataset_info=self.info,
                config=self.config,
                scheduler=self.scheduler,
            )

    def test_corrupt_checkpoint_is_rejected(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"this is not a torch checkpoint")
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path)

    def test_bad_format_version_is_rejected(self) -> None:
        self.save()
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        payload["format_version"] = 99
        torch.save(payload, self.path)
        with self.assertRaisesRegex(CheckpointError, "unsupported format_version"):
            load_checkpoint(self.path)

    def test_version1_checkpoint_is_rejected_as_legacy(self) -> None:
        self.save()
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        payload["format_version"] = 1
        torch.save(payload, self.path)
        with self.assertRaisesRegex(CheckpointError, "legacy|format_version=1"):
            load_checkpoint(self.path)

    def test_missing_format_version_is_rejected(self) -> None:
        self.save()
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        del payload["format_version"]
        torch.save(payload, self.path)
        with self.assertRaisesRegex(CheckpointError, "format_version"):
            load_checkpoint(self.path)

    def test_missing_epoch_stats_is_rejected(self) -> None:
        self.save()
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        del payload["epoch_stats"]
        torch.save(payload, self.path)
        with self.assertRaisesRegex(CheckpointError, "epoch_stats"):
            load_checkpoint(self.path)

    def test_non_integer_format_version_is_rejected(self) -> None:
        self.save()
        for invalid_version in ("2", 2.0, True):
            with self.subTest(invalid_version=invalid_version):
                payload = torch.load(
                    self.path, map_location="cpu", weights_only=True
                )
                payload["format_version"] = invalid_version
                torch.save(payload, self.path)
                with self.assertRaisesRegex(CheckpointError, "format_version"):
                    load_checkpoint(self.path)

    def test_atomic_save_failure_keeps_old_checkpoint(self) -> None:
        self.save()
        before = self.path.read_bytes()
        with mock.patch(
            "training.checkpoint.torch.save", side_effect=OSError("disk full")
        ):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(before, self.path.read_bytes())
        leftovers = [
            path.name
            for path in self.path.parent.iterdir()
            if path.name != self.path.name
        ]
        self.assertEqual(leftovers, [])

    def test_rng_state_is_restored(self) -> None:
        self.save()
        checkpoint = load_checkpoint(self.path)
        expected_random = checkpoint["random_state"]
        expected_torch = checkpoint["torch_rng_state"]
        expected_numpy = checkpoint["numpy_random_state"]

        random.seed(999)
        np.random.seed(999)
        torch.manual_seed(999)
        restore_rng_state(checkpoint)

        self.assertEqual(random.getstate(), expected_random)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_torch))
        restored_numpy = np.random.get_state()
        self.assertEqual(list(restored_numpy[1]), expected_numpy["keys"])
        self.assertEqual(restored_numpy[2], expected_numpy["pos"])

    def test_missing_checkpoint_is_rejected(self) -> None:
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.root / "absent.pt")

    def test_missing_field_is_rejected(self) -> None:
        self.save()
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        del payload["optimizer_state_dict"]
        torch.save(payload, self.path)
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path)


if __name__ == "__main__":
    unittest.main()
