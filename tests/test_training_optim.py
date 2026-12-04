"""Optimizer / scheduler construction tests (stage 3.2.2)."""

from __future__ import annotations

import unittest

from torch import nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR, StepLR

from training.config import ConfigError, TrainingConfig
from training.optim import build_optimizer, build_scheduler, trainable_parameters


class OptimizerTest(unittest.TestCase):
    def make_model(self) -> nn.Module:
        return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))

    def test_sgd_parameters(self) -> None:
        model = self.make_model()
        config = TrainingConfig(
            optimizer="sgd",
            learning_rate=0.05,
            momentum=0.8,
            weight_decay=0.001,
        )
        optimizer = build_optimizer(model, config)
        self.assertIsInstance(optimizer, SGD)
        group = optimizer.param_groups[0]
        self.assertEqual(group["lr"], 0.05)
        self.assertEqual(group["momentum"], 0.8)
        self.assertEqual(group["weight_decay"], 0.001)

    def test_adamw_parameters(self) -> None:
        model = self.make_model()
        config = TrainingConfig(
            optimizer="adamw", learning_rate=0.003, weight_decay=0.01
        )
        optimizer = build_optimizer(model, config)
        self.assertIsInstance(optimizer, AdamW)
        group = optimizer.param_groups[0]
        self.assertEqual(group["lr"], 0.003)
        self.assertEqual(group["weight_decay"], 0.01)

    def test_optimizer_covers_all_trainable_parameters(self) -> None:
        model = self.make_model()
        optimizer = build_optimizer(model, TrainingConfig())
        expected = {id(parameter) for parameter in trainable_parameters(model)}
        actual = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        self.assertEqual(expected, actual)
        self.assertEqual(len(expected), 4)  # two Linear layers: weight + bias

    def test_no_trainable_parameters_is_rejected(self) -> None:
        model = nn.Linear(4, 3)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with self.assertRaises(ValueError):
            build_optimizer(model, TrainingConfig())

    def test_invalid_optimizer_and_scheduler(self) -> None:
        with self.assertRaises(ConfigError):
            TrainingConfig(optimizer="rmsprop")
        with self.assertRaises(ConfigError):
            TrainingConfig(scheduler="plateau")

    def test_milestones_must_be_strictly_increasing(self) -> None:
        with self.assertRaises(ConfigError):
            TrainingConfig(scheduler="multistep", milestones=(5, 3))
        with self.assertRaises(ConfigError):
            TrainingConfig(scheduler="multistep", milestones=(5, 5))
        with self.assertRaises(ConfigError):
            TrainingConfig(scheduler="multistep", milestones=())


class SchedulerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = nn.Linear(4, 3)
        self.optimizer = build_optimizer(self.model, TrainingConfig())

    def test_step_lr(self) -> None:
        scheduler = build_scheduler(
            self.optimizer,
            TrainingConfig(scheduler="step", step_size=2, gamma=0.5),
        )
        self.assertIsInstance(scheduler, StepLR)
        self.assertEqual(scheduler.step_size, 2)
        self.assertEqual(scheduler.gamma, 0.5)

    def test_multistep_lr(self) -> None:
        scheduler = build_scheduler(
            self.optimizer,
            TrainingConfig(scheduler="multistep", milestones=(1, 3), gamma=0.2),
        )
        self.assertIsInstance(scheduler, MultiStepLR)
        self.assertEqual(list(scheduler.milestones), [1, 3])

    def test_cosine_lr_uses_epochs_when_t_max_is_none(self) -> None:
        scheduler = build_scheduler(
            self.optimizer,
            TrainingConfig(scheduler="cosine", epochs=7, eta_min=1e-4),
        )
        self.assertIsInstance(scheduler, CosineAnnealingLR)
        self.assertEqual(scheduler.T_max, 7)
        self.assertEqual(scheduler.eta_min, 1e-4)

    def test_cosine_lr_uses_explicit_t_max(self) -> None:
        scheduler = build_scheduler(
            self.optimizer,
            TrainingConfig(scheduler="cosine", epochs=20, t_max=5),
        )
        self.assertEqual(scheduler.T_max, 5)


if __name__ == "__main__":
    unittest.main()
