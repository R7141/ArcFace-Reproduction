"""Tests for the linear warm-up implementation (stage 4)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR

from data_pipeline import build_training_dataloader, build_training_dataset
from tests.recordio_fixture import write_bundle
from training.checkpoint import CheckpointError, load_checkpoint
from training.config import (
    ConfigError,
    DataConfig,
    ModelConfig,
    RuntimeConfig,
    TrainConfig,
    TrainingConfig,
)
from training.optim import WarmupController, build_warmup
from training.trainer import Trainer


class _TinyModel(nn.Module):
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


class ConfigTest(unittest.TestCase):
    def _config(self, **overrides) -> TrainingConfig:
        return TrainingConfig(**overrides)

    def test_defaults_are_off(self) -> None:
        cfg = self._config()
        self.assertEqual(cfg.warmup, "none")
        self.assertEqual(cfg.warmup_steps, 500)
        self.assertEqual(cfg.warmup_start_factor, 0.01)
        self.assertEqual(cfg.warmup_epochs, 1.0)

    def test_invalid_values_are_rejected(self) -> None:
        for kwargs in (
            {"warmup": "linear"},
            {"warmup_steps": 0},
            {"warmup_start_factor": 0.0},
            {"warmup_start_factor": 1.5},
            {"warmup_epochs": 0.0},
        ):
            with self.assertRaises(ConfigError):
                self._config(**kwargs)


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.param = nn.Parameter(torch.zeros(2))
        self.optimizer = SGD([self.param], lr=0.1)

    def test_steps_schedule_is_linear_and_finishes(self) -> None:
        ctrl = WarmupController(
            self.optimizer, total_steps=4, start_factor=0.25, mode="steps"
        )
        seen = []
        for step in range(4):
            ctrl.apply(step)
            seen.append(self.optimizer.param_groups[0]["lr"])
            ctrl.advance()
        self.assertAlmostEqual(seen[0], 0.1 * 0.25)
        self.assertAlmostEqual(seen[-1], 0.1 * (0.25 + 0.75 * 3 / 4))
        self.assertTrue(ctrl.finished)
        self.assertEqual(seen, sorted(seen))
        # once finished, the LR must land exactly on the configured base
        self.assertAlmostEqual(self.optimizer.param_groups[0]["lr"], 0.1)

    def test_epoch_mode_uses_steps_per_epoch(self) -> None:
        cfg = TrainingConfig(warmup="epochs", warmup_epochs=1.0, epochs=2)
        ctrl = build_warmup(self.optimizer, cfg, steps_per_epoch=7)
        self.assertIsNotNone(ctrl)
        assert ctrl is not None
        self.assertEqual(ctrl.total_steps, 7)

    def test_epoch_mode_requires_length(self) -> None:
        cfg = TrainingConfig(warmup="epochs")
        with self.assertRaises(ValueError):
            build_warmup(self.optimizer, cfg, steps_per_epoch=None)

    def test_none_returns_no_controller(self) -> None:
        self.assertIsNone(build_warmup(self.optimizer, TrainingConfig(), steps_per_epoch=5))

    def test_state_roundtrip_and_mismatch(self) -> None:
        ctrl = WarmupController(
            self.optimizer, total_steps=10, start_factor=0.01, mode="steps"
        )
        ctrl.step_count = 3
        state = ctrl.state_dict()
        restored = WarmupController(
            self.optimizer, total_steps=10, start_factor=0.01, mode="steps"
        )
        restored.load_state_dict(state)
        self.assertEqual(restored.step_count, 3)

        with self.assertRaises(ValueError):
            restored.load_state_dict({**state, "total_steps": 11})
        with self.assertRaises(ValueError):
            restored.load_state_dict({**state, "mode": "epochs"})
        with self.assertRaises(ValueError):
            restored.load_state_dict({**state, "start_factor": 0.02})
        with self.assertRaises(ValueError):
            restored.load_state_dict({**state, "step_count": 11})
        with self.assertRaises(ValueError):
            restored.load_state_dict({**state, "step_count": -1})
        with self.assertRaises(ValueError):
            restored.load_state_dict({k: v for k, v in state.items() if k != "start_factor"})
        with self.assertRaises(ValueError):
            restored.load_state_dict({**state, "base_lrs": []})

    def test_actual_lr_trace_first_100_500_501(self) -> None:
        self.optimizer.param_groups[0]["lr"] = 0.05
        ctrl = WarmupController(
            self.optimizer,
            total_steps=500,
            start_factor=0.01,
            mode="steps",
        )
        seen = []
        for step in range(501):
            ctrl.apply(step)
            seen.append(float(self.optimizer.param_groups[0]["lr"]))
            ctrl.advance()

        # 0-based global step formula:
        #   lr(i) = 0.05 * (0.01 + 0.99 * min(i, 500) / 500)
        self.assertAlmostEqual(seen[0], 0.000500, places=9)       # step 1
        self.assertAlmostEqual(seen[99], 0.010301, places=9)      # step 100
        self.assertAlmostEqual(seen[499], 0.049901, places=9)     # step 500
        self.assertAlmostEqual(seen[500], 0.050000, places=9)     # step 501
        self.assertTrue(ctrl.finished)

    def test_base_lrs_reference_single_and_multi_group(self) -> None:
        single = WarmupController(
            self.optimizer, total_steps=10, start_factor=0.01, mode="steps"
        )
        state = single.state_dict()
        single.validate_state_dict(state, base_lrs_reference=[0.1])
        bad = {**state, "base_lrs": [0.2]}
        with self.assertRaises(ValueError):
            single.validate_state_dict(bad, base_lrs_reference=[0.1])

        param_a = nn.Parameter(torch.zeros(2))
        param_b = nn.Parameter(torch.zeros(2))
        multi_optimizer = SGD(
            [
                {"params": [param_a], "lr": 0.1},
                {"params": [param_b], "lr": 0.2},
            ]
        )
        multi = WarmupController(
            multi_optimizer, total_steps=10, start_factor=0.01, mode="steps"
        )
        multi_state = multi.state_dict()
        self.assertEqual(multi_state["base_lrs"], [0.1, 0.2])
        multi.validate_state_dict(
            multi_state, base_lrs_reference=[0.1, 0.2]
        )
        with self.assertRaises(ValueError):
            multi.validate_state_dict(
                {**multi_state, "base_lrs": [0.1, 0.3]},
                base_lrs_reference=[0.1, 0.2],
            )


class TrainerWarmupTest(unittest.TestCase):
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

    def config(self, **training_overrides) -> TrainConfig:
        values = dict(
            epochs=1,
            output_dir=self.root / "run",
            log_interval=100,
            checkpoint_interval=1,
            scheduler="step",
            step_size=1,
            gamma=0.1,
            device="cpu",
        )
        values.update(training_overrides)
        return TrainConfig(
            data=DataConfig(
                dataset_type="recordio",
                dataset_root=self.bundle,
                batch_size=4,
                num_workers=0,
                drop_last=False,
            ),
            model=ModelConfig(head_type="softmax"),
            runtime=RuntimeConfig(seed=42),
            training=TrainingConfig(**values),
        )

    def build(self, config: TrainConfig, *, checkpoint_dir: Path | None = None):
        dataset, info = build_training_dataset(config)
        self.addCleanup(dataset.close)
        loader = build_training_dataloader(dataset, config, shuffle=False)
        model = _TinyModel(num_classes=info.num_classes)
        optimizer = SGD(model.parameters(), lr=config.training.learning_rate)
        scheduler = StepLR(optimizer, step_size=1, gamma=config.training.gamma)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            dataset_info=info,
            device="cpu",
            checkpoint_dir=checkpoint_dir or (self.root / "ckpt"),
        )
        return trainer, optimizer, scheduler

    def _record_lrs(self, optimizer):
        seen = []
        original = optimizer.step

        def wrapped(*args, **kwargs):
            seen.append(float(optimizer.param_groups[0]["lr"]))
            return original(*args, **kwargs)

        optimizer.step = wrapped  # type: ignore[method-assign]
        return seen

    def test_steps_warmup_ramps_and_blocks_scheduler(self) -> None:
        # 8 images / batch 4 = 2 steps per epoch; warm-up lasts 3 steps
        cfg = self.config(warmup="steps", warmup_steps=3, warmup_start_factor=0.01, epochs=1)
        trainer, optimizer, scheduler = self.build(cfg)
        seen = self._record_lrs(optimizer)

        trainer.train_epoch(1)

        self.assertEqual(len(seen), 2)
        self.assertAlmostEqual(seen[0], 0.1 * 0.01)
        self.assertAlmostEqual(seen[1], 0.1 * (0.01 + 0.99 * 1 / 3))
        # warm-up not finished -> base scheduler must not advance
        self.assertEqual(scheduler.last_epoch, 0)
        self.assertFalse(trainer.warmup.finished)

    def test_epochs_warmup_finishes_at_epoch_end(self) -> None:
        cfg = self.config(warmup="epochs", warmup_epochs=1.0, warmup_start_factor=0.1, epochs=1)
        trainer, optimizer, scheduler = self.build(cfg)
        seen = self._record_lrs(optimizer)

        trainer.train_epoch(1)

        self.assertEqual(trainer.warmup.total_steps, 2)
        self.assertTrue(trainer.warmup.finished)
        self.assertAlmostEqual(seen[0], 0.1 * 0.1)
        self.assertAlmostEqual(seen[1], 0.1 * (0.1 + 0.9 * 1 / 2))
        # finished at epoch end -> scheduler advances once
        self.assertEqual(scheduler.last_epoch, 1)

    def test_none_keeps_previous_behaviour(self) -> None:
        cfg = self.config(warmup="none", epochs=1)
        trainer, optimizer, scheduler = self.build(cfg)
        seen = self._record_lrs(optimizer)

        trainer.train_epoch(1)

        self.assertEqual(seen, [0.1, 0.1])
        self.assertEqual(scheduler.last_epoch, 1)

    def test_resume_mid_warmup_keeps_lr_continuity(self) -> None:
        # warm-up 3 steps, 2 steps/epoch -> epoch 1 ends with 1 step left
        cfg1 = self.config(epochs=1, warmup="steps", warmup_steps=3, warmup_start_factor=0.01)
        trainer1, _, _ = self.build(cfg1)
        trainer1.train()  # saves last.pt at epoch end
        checkpoint = load_checkpoint(self.root / "ckpt" / "last.pt")
        self.assertEqual(checkpoint["warmup_state"]["step_count"], 2)

        cfg2 = self.config(epochs=2, warmup="steps", warmup_steps=3, warmup_start_factor=0.01)
        trainer2, optimizer2, scheduler2 = self.build(cfg2)
        trainer2.resume(checkpoint)
        self.assertEqual(trainer2.warmup.step_count, 2)

        seen = self._record_lrs(optimizer2)
        trainer2.train_epoch(2)

        expected_first = 0.1 * (0.01 + 0.99 * 2 / 3)
        self.assertAlmostEqual(seen[0], expected_first, places=6)
        self.assertTrue(trainer2.warmup.finished)
        # another step remains in epoch 2; warm-up finished -> exactly base LR
        self.assertEqual(len(seen), 2)
        self.assertAlmostEqual(seen[1], 0.1, places=6)

    def test_resume_after_warmup_completed_keeps_scheduler_lr(self) -> None:
        # 3-step warm-up, 2 steps/epoch => warm-up finishes in epoch 2.
        # StepLR advances once at the end of epoch 2; epoch 3 must use that LR.
        cfg1 = self.config(
            epochs=2, warmup="steps", warmup_steps=3, warmup_start_factor=0.01
        )
        trainer1, _, _ = self.build(cfg1)
        trainer1.train()
        checkpoint = load_checkpoint(self.root / "ckpt" / "last.pt")
        self.assertEqual(checkpoint["warmup_state"]["step_count"], 3)
        self.assertEqual(
            checkpoint["warmup_state"]["step_count"],
            checkpoint["warmup_state"]["total_steps"],
        )
        self.assertGreater(checkpoint["global_step"], checkpoint["warmup_state"]["total_steps"])
        self.assertEqual(checkpoint["scheduler_state_dict"]["last_epoch"], 1)

        cfg2 = self.config(
            epochs=3, warmup="steps", warmup_steps=3, warmup_start_factor=0.01
        )
        trainer2, optimizer2, scheduler2 = self.build(cfg2)
        trainer2.resume(checkpoint)
        self.assertTrue(trainer2.warmup.finished)
        self.assertEqual(trainer2.warmup.step_count, 3)

        seen = self._record_lrs(optimizer2)
        trainer2.train_epoch(3)
        self.assertEqual(len(seen), 2)
        self.assertAlmostEqual(seen[0], 0.01, places=6)
        self.assertAlmostEqual(seen[1], 0.01, places=6)

    def test_multi_group_warmup_resume_preserves_base_lrs(self) -> None:
        cfg1 = self.config(epochs=1, warmup="steps", warmup_steps=3)
        dataset, info = build_training_dataset(cfg1)
        self.addCleanup(dataset.close)
        loader = build_training_dataloader(dataset, cfg1, shuffle=False)
        model = _TinyModel(num_classes=info.num_classes)
        optimizer = SGD(
            [
                {"params": [model.linear.weight], "lr": 0.1},
                {"params": [model.linear.bias], "lr": 0.2},
            ]
        )
        scheduler = StepLR(optimizer, step_size=1, gamma=0.1)
        trainer1 = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=cfg1,
            dataset_info=info,
            device="cpu",
            checkpoint_dir=self.root / "ckpt_multi",
        )
        trainer1.train()
        checkpoint = load_checkpoint(self.root / "ckpt_multi" / "last.pt")
        self.assertEqual(checkpoint["warmup_state"]["base_lrs"], [0.1, 0.2])

        cfg2 = self.config(epochs=2, warmup="steps", warmup_steps=3)
        dataset2, info2 = build_training_dataset(cfg2)
        self.addCleanup(dataset2.close)
        loader2 = build_training_dataloader(dataset2, cfg2, shuffle=False)
        model2 = _TinyModel(num_classes=info2.num_classes)
        optimizer2 = SGD(
            [
                {"params": [model2.linear.weight], "lr": 0.1},
                {"params": [model2.linear.bias], "lr": 0.2},
            ]
        )
        scheduler2 = StepLR(optimizer2, step_size=1, gamma=0.1)
        trainer2 = Trainer(
            model=model2,
            dataloader=loader2,
            optimizer=optimizer2,
            scheduler=scheduler2,
            config=cfg2,
            dataset_info=info2,
            device="cpu",
            checkpoint_dir=self.root / "ckpt_multi",
        )
        trainer2.resume(checkpoint)
        self.assertEqual(trainer2.warmup.base_lrs, [0.1, 0.2])
        self.assertEqual(trainer2.warmup.step_count, 2)

    def test_resume_rejects_warmup_mismatch(self) -> None:
        cfg1 = self.config(epochs=1, warmup="steps", warmup_steps=3)
        trainer1, _, _ = self.build(cfg1)
        trainer1.train()
        checkpoint = load_checkpoint(self.root / "ckpt" / "last.pt")

        cfg2 = self.config(epochs=2, warmup="steps", warmup_steps=5)
        trainer2, _, _ = self.build(cfg2)
        with self.assertRaises(CheckpointError):
            trainer2.resume(checkpoint)

    def test_resume_rejects_start_factor_mismatch(self) -> None:
        cfg1 = self.config(epochs=1, warmup="steps", warmup_steps=3)
        trainer1, _, _ = self.build(cfg1)
        trainer1.train()
        checkpoint = load_checkpoint(self.root / "ckpt" / "last.pt")

        cfg2 = self.config(
            epochs=2,
            warmup="steps",
            warmup_steps=3,
            warmup_start_factor=0.02,
        )
        trainer2, _, _ = self.build(cfg2)
        with self.assertRaises(CheckpointError):
            trainer2.resume(checkpoint)

    def test_resume_rejects_corrupt_warmup_state_before_restore(self) -> None:
        cfg1 = self.config(epochs=1, warmup="steps", warmup_steps=3)
        trainer1, _, _ = self.build(cfg1)
        trainer1.train()
        checkpoint = load_checkpoint(self.root / "ckpt" / "last.pt")
        checkpoint["warmup_state"]["start_factor"] = 0.02

        cfg2 = self.config(epochs=2, warmup="steps", warmup_steps=3)
        trainer2, _, _ = self.build(cfg2)
        with self.assertRaises(CheckpointError):
            trainer2.resume(checkpoint)

    def test_resume_rejects_global_step_warmup_count_mismatch(self) -> None:
        cfg1 = self.config(epochs=1, warmup="steps", warmup_steps=3)
        trainer1, _, _ = self.build(cfg1)
        trainer1.train()
        checkpoint = load_checkpoint(self.root / "ckpt" / "last.pt")
        self.assertEqual(checkpoint["global_step"], 2)
        checkpoint["warmup_state"]["step_count"] = 1

        cfg2 = self.config(epochs=2, warmup="steps", warmup_steps=3)
        trainer2, _, _ = self.build(cfg2)
        with self.assertRaises(CheckpointError):
            trainer2.resume(checkpoint)

    def test_resume_rejects_base_lrs_mismatch(self) -> None:
        cfg1 = self.config(epochs=1, warmup="steps", warmup_steps=3)
        trainer1, _, _ = self.build(cfg1)
        trainer1.train()
        checkpoint = load_checkpoint(self.root / "ckpt" / "last.pt")
        checkpoint["warmup_state"]["base_lrs"] = [0.2]

        cfg2 = self.config(epochs=2, warmup="steps", warmup_steps=3)
        trainer2, _, _ = self.build(cfg2)
        with self.assertRaises(CheckpointError):
            trainer2.resume(checkpoint)

    def test_epochs_warmup_resume_count_consistency(self) -> None:
        cfg1 = self.config(
            epochs=1,
            warmup="epochs",
            warmup_epochs=1.0,
            warmup_steps=3,
            warmup_start_factor=0.01,
        )
        trainer1, _, _ = self.build(cfg1)
        trainer1.train()
        checkpoint = load_checkpoint(self.root / "ckpt" / "last.pt")
        self.assertEqual(checkpoint["warmup_state"]["mode"], "epochs")
        self.assertEqual(checkpoint["warmup_state"]["step_count"], 2)
        self.assertEqual(checkpoint["global_step"], 2)

        cfg2 = self.config(
            epochs=2,
            warmup="epochs",
            warmup_epochs=1.0,
            warmup_steps=3,
            warmup_start_factor=0.01,
        )
        trainer2, _, _ = self.build(cfg2)
        trainer2.resume(checkpoint)
        self.assertEqual(trainer2.warmup.step_count, 2)


if __name__ == "__main__":
    unittest.main()
