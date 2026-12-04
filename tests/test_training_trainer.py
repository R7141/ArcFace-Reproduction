"""Trainer, resume, average-loss and device tests (stage 3.2.2)."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR

from data_pipeline import build_training_dataloader, build_training_dataset
from models import FaceRecognitionModel
from tests.recordio_fixture import write_bundle
from training.checkpoint import load_checkpoint, save_checkpoint
from training.config import (
    DataConfig,
    ModelConfig,
    RuntimeConfig,
    TrainConfig,
    TrainingConfig,
)
from training.logger import EpochCSVLogger
from training.optim import build_optimizer, build_scheduler
from training.trainer import Trainer, resolve_device


class _TinyModel(nn.Module):
    """Small trainable classifier with the checkpoint structural attributes."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.head_type = "softmax"
        self.num_classes = num_classes
        self.embedding_dim = 8
        self.scale = None
        self.margin = None
        self.linear = nn.Linear(3 * 112 * 112, num_classes)

    def forward(self, images: torch.Tensor, labels: torch.Tensor | None = None):
        return self.linear(images.flatten(1))


class TrainerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.bundle = self.root / "bundle"
        write_bundle(
            self.bundle,
            identities=("alice", "bob", "carol", "dave"),
            images_per_identity=2,
        )

    def config(
        self,
        *,
        epochs: int = 1,
        head_type: str = "softmax",
        batch_size: int = 4,
        output_name: str = "run",
        **training_overrides,
    ) -> TrainConfig:
        training_values = dict(
            epochs=epochs,
            output_dir=self.root / output_name,
            log_interval=1,
            checkpoint_interval=1,
        )
        training_values.update(training_overrides)
        return TrainConfig(
            data=DataConfig(
                dataset_type="recordio",
                dataset_root=self.bundle,
                batch_size=batch_size,
                num_workers=0,
                drop_last=False,
            ),
            model=ModelConfig(head_type=head_type),
            runtime=RuntimeConfig(seed=42),
            training=TrainingConfig(**training_values),
        )

    def setup_dataset(self, config: TrainConfig):
        dataset, info = build_training_dataset(config)
        self.addCleanup(dataset.close)
        loader = build_training_dataloader(dataset, config, shuffle=False)
        return dataset, info, loader

    def test_cpu_one_epoch_updates_parameters_and_stats(self) -> None:
        config = self.config()
        dataset, info, loader = self.setup_dataset(config)
        model = FaceRecognitionModel(
            num_classes=info.num_classes, head_type="softmax"
        )
        optimizer = build_optimizer(model, config.training)
        scheduler = build_scheduler(optimizer, config.training)
        before = [parameter.detach().clone() for parameter in model.parameters()]

        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            dataset_info=info,
            device="cpu",
            checkpoint_dir=self.root / "run" / "checkpoints",
        )
        history = trainer.train()

        self.assertEqual(len(history), 1)
        stats = history[0]
        self.assertEqual(stats["epoch"], 1)
        self.assertEqual(stats["global_step"], 2)
        self.assertEqual(stats["samples_seen"], 8)
        self.assertTrue(math.isfinite(stats["average_loss"]))
        self.assertGreater(stats["average_loss"], 0.0)
        self.assertTrue(
            any(
                not torch.equal(previous, current)
                for previous, current in zip(before, model.parameters())
            )
        )
        self.assertEqual(trainer.global_step, 2)
        self.assertEqual(trainer.samples_seen, 8)
        self.assertTrue((self.root / "run" / "checkpoints" / "last.pt").is_file())

    def test_average_loss_is_weighted_by_batch_size(self) -> None:
        config = self.config(batch_size=3)
        dataset, info, loader = self.setup_dataset(config)
        model = _TinyModel(num_classes=info.num_classes)
        criterion = nn.CrossEntropyLoss()
        model.eval()
        expected_loss = 0.0
        expected_samples = 0
        with torch.no_grad():
            for images, labels in loader:
                loss = criterion(model(images, labels), labels)
                expected_loss += float(loss.item()) * images.shape[0]
                expected_samples += images.shape[0]
        expected_average = expected_loss / expected_samples

        optimizer = SGD(model.parameters(), lr=0.0)
        scheduler = StepLR(optimizer, step_size=10)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            dataset_info=info,
            device="cpu",
        )
        stats = trainer.train_epoch(1)
        self.assertEqual(expected_samples, 8)
        self.assertAlmostEqual(stats["average_loss"], expected_average, places=6)
        self.assertEqual(stats["global_step"], 3)  # 3 + 3 + 2 samples

    def test_three_heads_smoke_on_cpu(self) -> None:
        for head_type in ("softmax", "norm_softmax", "arcface"):
            with self.subTest(head_type=head_type):
                config = self.config(head_type=head_type, output_name=f"run_{head_type}")
                dataset, info, loader = self.setup_dataset(config)
                model = FaceRecognitionModel(
                    num_classes=info.num_classes, head_type=head_type
                )
                optimizer = build_optimizer(model, config.training)
                scheduler = build_scheduler(optimizer, config.training)
                trainer = Trainer(
                    model=model,
                    dataloader=loader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    dataset_info=info,
                    device="cpu",
                )
                stats = trainer.train_epoch(1)
                self.assertTrue(math.isfinite(stats["average_loss"]))
                self.assertEqual(stats["global_step"], 2)

    def test_cpu_amp_is_rejected(self) -> None:
        config = self.config(use_amp=True, device="auto")
        dataset, info, loader = self.setup_dataset(config)
        model = _TinyModel(num_classes=info.num_classes)
        optimizer = SGD(model.parameters(), lr=0.1)
        with self.assertRaises(RuntimeError):
            Trainer(
                model=model,
                dataloader=loader,
                optimizer=optimizer,
                scheduler=None,
                config=config,
                dataset_info=info,
                device="cpu",
            )

    def test_device_resolution(self) -> None:
        self.assertEqual(resolve_device("cpu").type, "cpu")
        with self.assertRaises(ValueError):
            resolve_device("tpu")
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA is not available on this machine"
    )
    def test_cuda_amp_smoke(self) -> None:
        config = self.config(use_amp=True, device="cuda")
        dataset, info, loader = self.setup_dataset(config)
        model = _TinyModel(num_classes=info.num_classes).cuda()
        optimizer = SGD(model.parameters(), lr=0.01)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=StepLR(optimizer, step_size=10),
            config=config,
            dataset_info=info,
            device="cuda",
        )
        stats = trainer.train_epoch(1)
        self.assertTrue(math.isfinite(stats["average_loss"]))
        self.assertEqual(stats["global_step"], 2)

    def test_resume_starts_at_next_epoch_and_restores_scheduler_rng(self) -> None:
        first_config = self.config(epochs=1, output_name="resume")
        dataset, info, loader = self.setup_dataset(first_config)
        model = _TinyModel(num_classes=info.num_classes)
        optimizer = SGD(model.parameters(), lr=0.1)
        scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
        logger = EpochCSVLogger(self.root / "resume" / "train.csv")
        self.addCleanup(logger.close)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=first_config,
            dataset_info=info,
            device="cpu",
            logger=logger,
            checkpoint_dir=self.root / "resume" / "checkpoints",
        )
        trainer.train()
        checkpoint_path = self.root / "resume" / "checkpoints" / "last.pt"
        checkpoint = load_checkpoint(checkpoint_path)
        saved_step = checkpoint["global_step"]
        saved_random = checkpoint["random_state"]

        second_config = self.config(epochs=2, output_name="resume")
        second_dataset, second_info, second_loader = self.setup_dataset(second_config)
        second_model = _TinyModel(num_classes=second_info.num_classes)
        second_optimizer = SGD(second_model.parameters(), lr=0.1)
        second_scheduler = StepLR(second_optimizer, step_size=1, gamma=0.5)
        second_logger = EpochCSVLogger(self.root / "resume" / "train.csv")
        self.addCleanup(second_logger.close)
        second_trainer = Trainer(
            model=second_model,
            dataloader=second_loader,
            optimizer=second_optimizer,
            scheduler=second_scheduler,
            config=second_config,
            dataset_info=second_info,
            device="cpu",
            logger=second_logger,
            checkpoint_dir=self.root / "resume" / "checkpoints",
        )
        second_trainer.resume(checkpoint)
        self.assertEqual(second_trainer.start_epoch, 2)
        self.assertEqual(second_trainer.global_step, saved_step)
        self.assertEqual(random_state(), saved_random)

        history = second_trainer.train()
        self.assertEqual([stats["epoch"] for stats in history], [2])
        self.assertGreater(second_trainer.global_step, saved_step)
        self.assertEqual(second_scheduler.state_dict()["last_epoch"], 2)
        self.assertEqual(second_trainer.samples_seen, 16)

        with (self.root / "resume" / "train.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["epoch"] for row in rows], ["1", "2"])

    def test_checkpoint_interval_saves_periodic_file(self) -> None:
        config = self.config(epochs=1, checkpoint_interval=1)
        dataset, info, loader = self.setup_dataset(config)
        model = _TinyModel(num_classes=info.num_classes)
        optimizer = SGD(model.parameters(), lr=0.0)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=StepLR(optimizer, step_size=10),
            config=config,
            dataset_info=info,
            device="cpu",
            checkpoint_dir=self.root / "run" / "checkpoints",
        )
        trainer.train()
        self.assertTrue((self.root / "run" / "checkpoints" / "last.pt").is_file())
        self.assertTrue(
            (
                self.root
                / "run"
                / "checkpoints"
                / "checkpoint_epoch_0001.pt"
            ).is_file()
        )

    def _fault_trainer(self, name: str):
        config = self.config(epochs=1, output_name=name)
        dataset, info, loader = self.setup_dataset(config)
        model = _TinyModel(num_classes=info.num_classes)
        optimizer = SGD(model.parameters(), lr=0.1)
        scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
        checkpoint_dir = self.root / name / "checkpoints"
        logger = EpochCSVLogger(self.root / name / "train.csv")
        self.addCleanup(logger.close)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            dataset_info=info,
            device="cpu",
            logger=logger,
            checkpoint_dir=checkpoint_dir,
        )
        return trainer, logger, checkpoint_dir, model, optimizer, scheduler, config, info

    def test_checkpoint_save_failure_writes_no_csv_and_keeps_old(self) -> None:
        (
            trainer,
            logger,
            checkpoint_dir,
            model,
            optimizer,
            scheduler,
            config,
            info,
        ) = self._fault_trainer("fault_save")
        old_stats = {
            "epoch": 0,
            "global_step": 0,
            "average_loss": 0.0,
            "learning_rate": 0.1,
            "samples_seen": 0,
            "epoch_duration_seconds": 0.0,
        }
        last_path = checkpoint_dir / "last.pt"
        save_checkpoint(
            last_path,
            epoch=0,
            global_step=0,
            samples_seen=0,
            epoch_stats=old_stats,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=None,
            config=config,
            dataset_info=info,
        )
        old_bytes = last_path.read_bytes()

        with mock.patch(
            "training.trainer.save_checkpoint", side_effect=OSError("disk full")
        ):
            with self.assertRaises(OSError):
                trainer.train()

        self.assertEqual(last_path.read_bytes(), old_bytes)
        self.assertEqual(logger._read_rows(), [])

    def test_csv_write_failure_is_repaired_on_resume(self) -> None:
        (
            trainer,
            logger,
            checkpoint_dir,
            _model,
            _optimizer,
            _scheduler,
            _config,
            _info,
        ) = self._fault_trainer("fault_csv")
        with mock.patch.object(
            logger, "log_epoch", side_effect=OSError("csv disk full")
        ):
            with self.assertRaises(OSError):
                trainer.train()
        logger.close()

        checkpoint = load_checkpoint(checkpoint_dir / "last.pt")
        repair_logger = EpochCSVLogger(self.root / "fault_csv" / "train.csv")
        self.addCleanup(repair_logger.close)
        repair_logger.reconcile(
            checkpoint_epoch=checkpoint["epoch"],
            epoch_stats=checkpoint["epoch_stats"],
        )
        repair_logger.reconcile(
            checkpoint_epoch=checkpoint["epoch"],
            epoch_stats=checkpoint["epoch_stats"],
        )
        rows = repair_logger._read_rows()
        self.assertEqual([row["epoch"] for row in rows], ["1"])

    def test_last_checkpoint_success_periodic_failure(self) -> None:
        (
            trainer,
            logger,
            checkpoint_dir,
            _model,
            _optimizer,
            _scheduler,
            _config,
            _info,
        ) = self._fault_trainer("fault_periodic")
        real_save = save_checkpoint

        def fake_save(path, **kwargs):
            if "checkpoint_epoch_" in Path(path).name:
                raise OSError("periodic checkpoint failed")
            return real_save(path, **kwargs)

        with mock.patch(
            "training.trainer.save_checkpoint", side_effect=fake_save
        ):
            with self.assertRaises(OSError):
                trainer.train()

        last_path = checkpoint_dir / "last.pt"
        self.assertTrue(last_path.is_file())
        checkpoint = load_checkpoint(last_path)
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertEqual(logger._read_rows(), [])

        logger.close()
        repair_logger = EpochCSVLogger(self.root / "fault_periodic" / "train.csv")
        self.addCleanup(repair_logger.close)
        repair_logger.reconcile(
            checkpoint_epoch=checkpoint["epoch"],
            epoch_stats=checkpoint["epoch_stats"],
        )
        self.assertEqual(
            [row["epoch"] for row in repair_logger._read_rows()], ["1"]
        )


def random_state():
    import random

    return random.getstate()


if __name__ == "__main__":
    unittest.main()
