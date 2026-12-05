"""Stage A2 monitoring tests: VRAM, gradient norms, AMP skips and snapshots."""

from __future__ import annotations

import copy
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR

from data_pipeline import DatasetInfo, build_training_dataloader, build_training_dataset
from models import build_classification_head
from tests.recordio_fixture import write_bundle
from training.checkpoint import CheckpointError, load_checkpoint
from training.config import (
    DataConfig,
    ModelConfig,
    RuntimeConfig,
    TrainConfig,
    TrainingConfig,
)
from training.monitor import (
    MonitorError,
    TrainingMonitor,
    amp_step_skipped,
    compute_gradient_norm,
    write_config_snapshot,
)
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


def _stats(epoch: int = 1) -> dict[str, object]:
    return {
        "epoch": epoch,
        "global_step": epoch * 2,
        "average_loss": 1.5,
        "learning_rate": 0.1,
        "samples_seen": epoch * 8,
        "epoch_duration_seconds": 0.5,
    }


class GradientNormTest(unittest.TestCase):
    def test_none_when_no_gradients(self) -> None:
        parameter = nn.Parameter(torch.ones(3))
        self.assertIsNone(compute_gradient_norm([parameter]))
        self.assertIsNone(compute_gradient_norm([]))

    def test_l2_norm_and_gradients_unchanged(self) -> None:
        first = nn.Parameter(torch.zeros(2))
        second = nn.Parameter(torch.zeros(3))
        first.grad = torch.tensor([3.0, 4.0])
        second.grad = torch.tensor([0.0, 12.0, 0.0])
        before = [first.grad.clone(), second.grad.clone()]

        norm = compute_gradient_norm([first, second])

        self.assertAlmostEqual(norm, 13.0, places=9)
        self.assertTrue(torch.equal(first.grad, before[0]))
        self.assertTrue(torch.equal(second.grad, before[1]))

    def test_nonfinite_gradient_is_reported(self) -> None:
        parameter = nn.Parameter(torch.zeros(2))
        parameter.grad = torch.tensor([float("inf"), 0.0])
        self.assertFalse(math.isfinite(compute_gradient_norm([parameter])))
        parameter.grad = torch.tensor([float("nan"), 0.0])
        self.assertTrue(math.isnan(compute_gradient_norm([parameter])))

    def test_amp_norm_is_measured_after_unscale(self) -> None:
        parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
        optimizer = SGD([parameter], lr=0.1)
        scaler = GradScaler("cpu", enabled=True, init_scale=8.0, growth_interval=100)

        optimizer.zero_grad()
        scaler.scale((parameter * parameter).sum()).backward()
        scaled_norm = compute_gradient_norm([parameter])
        scaler.unscale_(optimizer)
        unscaled_norm = compute_gradient_norm([parameter])

        self.assertAlmostEqual(scaled_norm, unscaled_norm * 8.0, places=5)
        self.assertAlmostEqual(unscaled_norm, math.sqrt(4.0 + 16.0), places=6)
        scaler.step(optimizer)
        scaler.update()

    def test_monitor_norm_does_not_leak_into_update(self) -> None:
        parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
        optimizer = SGD([parameter], lr=0.1)
        baseline = parameter.detach().clone()

        optimizer.zero_grad()
        (parameter * parameter).sum().backward()
        compute_gradient_norm([parameter])
        optimizer.step()
        expected = parameter.detach().clone()

        parameter.data.copy_(baseline)
        optimizer.zero_grad()
        (parameter * parameter).sum().backward()
        compute_gradient_norm([parameter])
        optimizer.step()
        self.assertTrue(torch.equal(parameter.detach(), expected))


class AmpSkipTest(unittest.TestCase):
    def _setup(self):
        parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
        optimizer = SGD([parameter], lr=0.1)
        scaler = GradScaler("cpu", enabled=True, init_scale=8.0, growth_interval=100)
        return parameter, optimizer, scaler

    def test_finite_step_is_not_skipped(self) -> None:
        parameter, optimizer, scaler = self._setup()
        optimizer.zero_grad()
        scaler.scale((parameter * parameter).sum()).backward()
        scaler.step(optimizer)
        self.assertFalse(amp_step_skipped(scaler, optimizer))
        scaler.update()
        self.assertEqual(scaler.get_scale(), 8.0)

    def test_overflow_step_is_skipped_without_parameter_change(self) -> None:
        parameter, optimizer, scaler = self._setup()
        before = parameter.detach().clone()
        optimizer.zero_grad()
        scaler.scale((parameter * parameter).sum()).backward()
        parameter.grad.fill_(float("inf"))

        scaler.step(optimizer)
        self.assertTrue(amp_step_skipped(scaler, optimizer))
        self.assertTrue(torch.equal(parameter.detach(), before))

        scaler.update()
        self.assertEqual(scaler.get_scale(), 4.0)

    def test_scale_growth_is_not_counted_as_a_skip(self) -> None:
        parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
        optimizer = SGD([parameter], lr=0.1)
        scaler = GradScaler("cpu", enabled=True, init_scale=8.0, growth_interval=1)

        optimizer.zero_grad()
        scaler.scale((parameter * parameter).sum()).backward()
        scaler.step(optimizer)
        self.assertFalse(amp_step_skipped(scaler, optimizer))
        scaler.update()

        # growth_interval=1 doubles the scale on a clean step; that is not a skip.
        self.assertEqual(scaler.get_scale(), 16.0)

    def test_disabled_scaler_raises(self) -> None:
        parameter = nn.Parameter(torch.tensor([1.0]))
        optimizer = SGD([parameter], lr=0.1)
        scaler = GradScaler("cpu", enabled=False)
        with self.assertRaises(MonitorError):
            amp_step_skipped(scaler, optimizer)

    def test_missing_internal_state_raises(self) -> None:
        _, optimizer, scaler = self._setup()
        # No scaler.step() yet: there is no per-optimizer inf signal.
        with self.assertRaises(MonitorError):
            amp_step_skipped(scaler, optimizer)

    def test_missing_optimizer_state_raises(self) -> None:
        parameter, optimizer, scaler = self._setup()
        optimizer.zero_grad()
        scaler.scale((parameter * parameter).sum()).backward()
        scaler.step(optimizer)

        other_optimizer = SGD([nn.Parameter(torch.zeros(2))], lr=0.1)
        with self.assertRaises(MonitorError):
            amp_step_skipped(scaler, other_optimizer)

    def test_missing_found_inf_raises(self) -> None:
        parameter, optimizer, scaler = self._setup()
        optimizer.zero_grad()
        scaler.scale((parameter * parameter).sum()).backward()
        scaler.step(optimizer)
        scaler._per_optimizer_states[id(optimizer)]["found_inf_per_device"] = {}
        with self.assertRaises(MonitorError):
            amp_step_skipped(scaler, optimizer)

    def test_malformed_found_inf_raises(self) -> None:
        for invalid in (object(), torch.tensor(float("nan")), torch.tensor(-1.0)):
            with self.subTest(invalid=invalid):
                parameter, optimizer, scaler = self._setup()
                optimizer.zero_grad()
                scaler.scale((parameter * parameter).sum()).backward()
                scaler.step(optimizer)
                scaler._per_optimizer_states[id(optimizer)][
                    "found_inf_per_device"
                ] = {"cpu": invalid}
                with self.assertRaises(MonitorError):
                    amp_step_skipped(scaler, optimizer)

    def test_missing_per_optimizer_state_mapping_raises(self) -> None:
        _, optimizer, scaler = self._setup()
        scaler._per_optimizer_states = None
        with self.assertRaises(MonitorError):
            amp_step_skipped(scaler, optimizer)


class MonitorStateTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.path = self.root / "runtime_metrics.json"

    def test_cpu_metrics_and_json(self) -> None:
        monitor = TrainingMonitor(self.path, device="cpu")
        monitor.begin_epoch()
        monitor.record_gradient(3.0)
        monitor.record_gradient(5.0, after_clip=1.0)
        monitor.record_gradient(float("inf"))
        monitor.record_optimizer_update()
        monitor.record_optimizer_update(skipped=True)

        record = monitor.end_epoch(
            _stats(), epoch_samples=8, amp_scale=None, amp_enabled=False
        )

        self.assertIsNone(record["epoch_peak_memory_allocated_mib"])
        self.assertIsNone(record["epoch_peak_memory_reserved_mib"])
        self.assertIsNone(record["peak_memory_allocated_mib"])
        self.assertAlmostEqual(record["gradient_norm_mean"], 4.0)
        self.assertAlmostEqual(record["gradient_norm_max"], 5.0)
        self.assertEqual(record["gradient_norm_nonfinite_count"], 1)
        self.assertAlmostEqual(record["gradient_norm_after_clip_mean"], 1.0)
        self.assertEqual(record["epoch_step_attempts"], 2)
        self.assertEqual(record["epoch_optimizer_updates"], 1)
        self.assertEqual(record["epoch_amp_skipped_updates"], 1)
        self.assertEqual(record["optimizer_updates"], 1)
        self.assertEqual(record["amp_skipped_updates"], 1)
        self.assertIsNone(record["amp_scale"])
        self.assertFalse(record["amp_enabled"])

        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(payload["units"]["memory"], "MiB")
        self.assertEqual(payload["epochs"][0]["epoch"], 1)

    def test_state_roundtrip_and_validation(self) -> None:
        monitor = TrainingMonitor(self.path, device="cpu")
        monitor.record_optimizer_update()
        monitor.record_optimizer_update(skipped=True)
        monitor.global_peak_memory_allocated_mib = 12.5
        state = monitor.state_dict()

        restored = TrainingMonitor(None, device="cpu")
        restored.load_state_dict(state)
        self.assertEqual(restored.optimizer_updates, 1)
        self.assertEqual(restored.amp_skipped_updates, 1)
        self.assertEqual(restored.step_attempts, 2)
        self.assertEqual(restored.global_peak_memory_allocated_mib, 12.5)

        with self.assertRaises(ValueError):
            restored.load_state_dict({"optimizer_updates": -1})
        with self.assertRaises(ValueError):
            restored.load_state_dict(
                {"amp_skipped_updates": 3, "step_attempts": 2}
            )
        with self.assertRaises(ValueError):
            restored.load_state_dict({"global_peak_memory_allocated_mib": -1.0})
        restored.load_state_dict(None)  # legacy checkpoint without monitor state
        legacy = TrainingMonitor(None, device="cpu")
        legacy.load_state_dict({"optimizer_updates": 2, "amp_skipped_updates": 1})
        self.assertEqual(legacy.step_attempts, 3)

    def test_count_consistency_requires_sum_equal_to_attempts(self) -> None:
        monitor = TrainingMonitor(None, device="cpu")
        monitor.load_state_dict(
            {
                "optimizer_updates": 2,
                "amp_skipped_updates": 1,
                "step_attempts": 3,
            }
        )
        self.assertEqual(monitor.step_attempts, 3)

        with self.assertRaises(ValueError):
            monitor.load_state_dict(
                {
                    "optimizer_updates": 1,
                    "amp_skipped_updates": 1,
                    "step_attempts": 3,
                }
            )
        with self.assertRaises(ValueError):
            monitor.load_state_dict(
                {
                    "optimizer_updates": 2,
                    "amp_skipped_updates": 2,
                    "step_attempts": 3,
                }
            )
        with self.assertRaises(ValueError):
            monitor.load_state_dict(
                {
                    "optimizer_updates": 2,
                    "amp_skipped_updates": 1,
                    "step_attempts": 4,
                }
            )

        legacy = TrainingMonitor(None, device="cpu")
        legacy.load_state_dict({"optimizer_updates": 2, "amp_skipped_updates": 1})
        self.assertEqual(legacy.step_attempts, 3)

    def test_cuda_device_request_without_cuda_is_safe(self) -> None:
        if torch.cuda.is_available():
            self.skipTest("this test checks the CPU-only fallback")
        monitor = TrainingMonitor(None, device="cuda")
        monitor.begin_epoch()
        record = monitor.end_epoch(_stats(), epoch_samples=8)
        self.assertIsNone(record["epoch_peak_memory_allocated_mib"])
        self.assertIsNone(record["peak_memory_reserved_mib"])

    def test_reconcile_drops_future_rows(self) -> None:
        self.path.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "epochs": [
                        {"epoch": 1, "global_step": 2},
                        {"epoch": 99, "global_step": 198},
                    ],
                }
            ),
            encoding="utf-8",
        )
        monitor = TrainingMonitor(self.path, device="cpu")
        monitor.reconcile(1)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual([row["epoch"] for row in payload["epochs"]], [1])

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA is not available on this machine"
    )
    def test_cuda_peak_memory_is_recorded(self) -> None:
        monitor = TrainingMonitor(None, device="cuda")
        monitor.begin_epoch()
        tensor = torch.empty(1024 * 1024, device="cuda")
        del tensor
        record = monitor.end_epoch(_stats(), epoch_samples=8)
        self.assertIsNotNone(record["epoch_peak_memory_allocated_mib"])
        self.assertGreater(record["epoch_peak_memory_allocated_mib"], 0.0)
        self.assertGreaterEqual(
            record["peak_memory_allocated_mib"],
            record["epoch_peak_memory_allocated_mib"],
        )


class TrainerMonitorTest(unittest.TestCase):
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

    def _config(self, *, epochs: int = 1, clip: float | None = None) -> TrainConfig:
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
            training=TrainingConfig(
                epochs=epochs,
                output_dir=self.root / "run",
                log_interval=1,
                checkpoint_interval=1,
                gradient_clip_norm=clip,
            ),
        )

    def _parts(self, config: TrainConfig):
        dataset, info = build_training_dataset(config)
        self.addCleanup(dataset.close)
        loader = build_training_dataloader(dataset, config, shuffle=False)
        torch.manual_seed(7)
        model = _TinyModel(num_classes=info.num_classes)
        return info, loader, model

    def test_monitoring_does_not_change_parameter_updates(self) -> None:
        for clip in (None, 0.01):
            with self.subTest(clip=clip):
                config = self._config(clip=clip)
                info, loader, model = self._parts(config)
                twin = copy.deepcopy(model)

                baseline_optimizer = SGD(model.parameters(), lr=0.1)
                baseline = Trainer(
                    model=model,
                    dataloader=loader,
                    optimizer=baseline_optimizer,
                    scheduler=StepLR(baseline_optimizer, step_size=10),
                    config=config,
                    dataset_info=info,
                    device="cpu",
                    checkpoint_dir=self.root / f"baseline_{clip}",
                )
                baseline.train_epoch(1)

                monitor = TrainingMonitor(
                    self.root / f"metrics_{clip}.json", device="cpu"
                )
                monitored_optimizer = SGD(twin.parameters(), lr=0.1)
                monitored = Trainer(
                    model=twin,
                    dataloader=loader,
                    optimizer=monitored_optimizer,
                    scheduler=StepLR(monitored_optimizer, step_size=10),
                    config=config,
                    dataset_info=info,
                    device="cpu",
                    monitor=monitor,
                    checkpoint_dir=self.root / f"monitored_{clip}",
                )
                stats = monitored.train_epoch(1)

                for key, value in model.state_dict().items():
                    self.assertTrue(
                        torch.equal(value, twin.state_dict()[key]), msg=key
                    )
                self.assertEqual(monitor.optimizer_updates, 2)
                self.assertEqual(monitor.amp_skipped_updates, 0)
                record = monitor.history[-1]
                self.assertIsNotNone(record["gradient_norm_mean"])
                self.assertGreater(record["gradient_norm_mean"], 0.0)
                if clip is None:
                    self.assertIsNone(record["gradient_norm_after_clip_mean"])
                else:
                    self.assertLessEqual(
                        record["gradient_norm_after_clip_mean"], clip + 1e-6
                    )
                    self.assertGreaterEqual(
                        record["gradient_norm_mean"],
                        record["gradient_norm_after_clip_mean"],
                    )
                self.assertTrue(math.isfinite(stats["average_loss"]))

    def test_resume_continues_counters_and_metrics(self) -> None:
        first_config = self._config(epochs=1)
        info, loader, model = self._parts(first_config)
        optimizer = SGD(model.parameters(), lr=0.1)
        monitor = TrainingMonitor(self.root / "metrics.json", device="cpu")
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=None,
            config=first_config,
            dataset_info=info,
            device="cpu",
            monitor=monitor,
            checkpoint_dir=self.root / "run" / "checkpoints",
        )
        trainer.train()
        self.assertEqual(monitor.optimizer_updates, 2)

        checkpoint = load_checkpoint(self.root / "run" / "checkpoints" / "last.pt")
        self.assertEqual(checkpoint["monitor_state"]["optimizer_updates"], 2)

        second_config = self._config(epochs=2)
        second_info, second_loader, second_model = self._parts(second_config)
        second_optimizer = SGD(second_model.parameters(), lr=0.1)
        second_monitor = TrainingMonitor(self.root / "metrics.json", device="cpu")
        second_trainer = Trainer(
            model=second_model,
            dataloader=second_loader,
            optimizer=second_optimizer,
            scheduler=None,
            config=second_config,
            dataset_info=second_info,
            device="cpu",
            monitor=second_monitor,
            checkpoint_dir=self.root / "run" / "checkpoints",
        )
        second_trainer.resume(checkpoint)
        self.assertEqual(second_monitor.optimizer_updates, 2)
        second_trainer.train()
        self.assertEqual(second_monitor.optimizer_updates, 4)
        self.assertEqual(
            [row["epoch"] for row in second_monitor.history], [1, 2]
        )

    def test_legacy_checkpoint_without_monitor_state(self) -> None:
        config = self._config(epochs=1)
        info, loader, model = self._parts(config)
        optimizer = SGD(model.parameters(), lr=0.1)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=None,
            config=config,
            dataset_info=info,
            device="cpu",
            checkpoint_dir=self.root / "run" / "checkpoints",
        )
        trainer.train()
        checkpoint = load_checkpoint(self.root / "run" / "checkpoints" / "last.pt")
        checkpoint.pop("monitor_state", None)

        second_config = self._config(epochs=2)
        second_info, second_loader, second_model = self._parts(second_config)
        second_monitor = TrainingMonitor(None, device="cpu")
        second_trainer = Trainer(
            model=second_model,
            dataloader=second_loader,
            optimizer=SGD(second_model.parameters(), lr=0.1),
            scheduler=None,
            config=second_config,
            dataset_info=second_info,
            device="cpu",
            monitor=second_monitor,
            checkpoint_dir=self.root / "run" / "checkpoints",
        )
        second_trainer.resume(checkpoint)
        self.assertEqual(second_monitor.optimizer_updates, 0)
        self.assertEqual(second_monitor.amp_skipped_updates, 0)

    def test_invalid_monitor_state_is_rejected_before_restore(self) -> None:
        config = self._config(epochs=1)
        info, loader, model = self._parts(config)
        optimizer = SGD(model.parameters(), lr=0.1)
        trainer = Trainer(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            scheduler=None,
            config=config,
            dataset_info=info,
            device="cpu",
            checkpoint_dir=self.root / "run" / "checkpoints",
        )
        trainer.train()
        checkpoint = load_checkpoint(self.root / "run" / "checkpoints" / "last.pt")
        checkpoint["monitor_state"] = {"optimizer_updates": -1}

        second_config = self._config(epochs=2)
        second_info, second_loader, second_model = self._parts(second_config)
        second_trainer = Trainer(
            model=second_model,
            dataloader=second_loader,
            optimizer=SGD(second_model.parameters(), lr=0.1),
            scheduler=None,
            config=second_config,
            dataset_info=second_info,
            device="cpu",
            monitor=TrainingMonitor(None, device="cpu"),
            checkpoint_dir=self.root / "run" / "checkpoints",
        )
        with self.assertRaises(CheckpointError):
            second_trainer.resume(checkpoint)


class ConfigSnapshotTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _config(
        self,
        *,
        epochs: int = 3,
        head_type: str = "arcface",
        scale: float | None = None,
        margin: float | None = None,
    ) -> TrainConfig:
        return TrainConfig(
            data=DataConfig(
                dataset_type="recordio",
                dataset_root=self.root / "data",
                batch_size=64,
                num_workers=0,
                drop_last=False,
            ),
            model=ModelConfig(
                head_type=head_type,
                embedding_dim=64,
                scale=scale,
                margin=margin,
            ),
            runtime=RuntimeConfig(seed=123),
            training=TrainingConfig(
                epochs=epochs,
                learning_rate=0.05,
                scheduler="cosine",
                output_dir=self.root / "run",
                device="cuda:0",
                use_amp=True,
                warmup="steps",
                warmup_steps=500,
                gradient_clip_norm=5.0,
            ),
        )

    def _info(self) -> DatasetInfo:
        return DatasetInfo(
            dataset_type="recordio",
            root=self.root / "data",
            manifest=None,
            num_samples=8,
            num_classes=4,
            class_to_idx={"alice": 0, "bob": 1, "carol": 2, "dave": 3},
            mapping_sha256="a" * 64,
        )

    def _effective(self, config: TrainConfig, model=None) -> dict:
        path = write_config_snapshot(
            self.root / "run",
            config,
            self._info(),
            root_source="yaml",
            model=model,
        )
        return json.loads(path.read_text(encoding="utf-8"))["effective"]

    def test_writes_final_effective_config(self) -> None:
        config = self._config()
        path = write_config_snapshot(
            self.root / "run",
            config,
            self._info(),
            root_source="cli",
            device="cuda:0",
        )
        self.assertEqual(path.name, "config_snapshot.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(payload["resume"])
        self.assertEqual(payload["dataset_root_source"], "cli")
        self.assertEqual(payload["config"]["training"]["epochs"], 3)
        self.assertEqual(payload["config"]["training"]["learning_rate"], 0.05)
        self.assertEqual(payload["config"]["data"]["batch_size"], 64)
        self.assertEqual(payload["config"]["model"]["head_type"], "arcface")
        self.assertEqual(payload["config"]["training"]["warmup_steps"], 500)
        self.assertTrue(payload["config"]["training"]["use_amp"])
        self.assertEqual(payload["dataset"]["num_classes"], 4)
        self.assertEqual(payload["dataset"]["num_samples"], 8)
        self.assertEqual(payload["dataset"]["mapping_sha256"], "a" * 64)
        self.assertEqual(payload["dataset"]["image_size"], 112)

        effective = payload["effective"]
        self.assertEqual(effective["device"], "cuda:0")
        self.assertEqual(effective["model_num_classes"], 4)
        self.assertEqual(effective["scheduler_t_max"], 3)
        self.assertEqual(effective["epochs"], 3)
        self.assertEqual(effective["warmup"], "steps")
        self.assertEqual(effective["pin_memory"], torch.cuda.is_available())
        self.assertEqual(effective["scale"], 64.0)
        self.assertEqual(effective["margin"], 0.5)

    def test_effective_arcface_defaults(self) -> None:
        config = self._config(head_type="arcface")
        model = build_classification_head("arcface", 4, 8)
        effective = self._effective(config, model)
        self.assertEqual(effective["head_type"], "arcface")
        self.assertEqual(effective["scale"], 64.0)
        self.assertEqual(effective["margin"], 0.5)

    def test_effective_arcface_explicit_values(self) -> None:
        config = self._config(head_type="arcface", scale=32.0, margin=0.2)
        model = build_classification_head(
            "arcface", 4, 8, scale=32.0, margin=0.2
        )
        effective = self._effective(config, model)
        self.assertEqual(effective["scale"], 32.0)
        self.assertEqual(effective["margin"], 0.2)

    def test_effective_norm_softmax(self) -> None:
        config = self._config(head_type="norm_softmax")
        model = build_classification_head("norm_softmax", 4, 8)
        effective = self._effective(config, model)
        self.assertEqual(effective["head_type"], "norm_softmax")
        self.assertEqual(effective["scale"], 64.0)
        self.assertIsNone(effective["margin"])

    def test_effective_softmax(self) -> None:
        config = self._config(head_type="softmax")
        model = build_classification_head("softmax", 4, 8)
        effective = self._effective(config, model)
        self.assertEqual(effective["head_type"], "softmax")
        self.assertIsNone(effective["scale"])
        self.assertIsNone(effective["margin"])

    def test_effective_head_parameters_fallback_without_model(self) -> None:
        cases = (
            ("arcface", 64.0, 0.5),
            ("norm_softmax", 64.0, None),
            ("softmax", None, None),
        )
        for head_type, expected_scale, expected_margin in cases:
            with self.subTest(head_type=head_type):
                effective = self._effective(self._config(head_type=head_type))
                self.assertEqual(effective["scale"], expected_scale)
                self.assertEqual(effective["margin"], expected_margin)

    def test_idempotent_when_content_matches_and_uses_unique_name_on_conflict(
        self,
    ) -> None:
        config = self._config()
        first = write_config_snapshot(
            self.root / "run", config, self._info(), root_source="yaml"
        )
        second = write_config_snapshot(
            self.root / "run", config, self._info(), root_source="yaml"
        )
        self.assertEqual(first, second)
        self.assertEqual(first.name, "config_snapshot.json")

        conflict = write_config_snapshot(
            self.root / "run",
            self._config(epochs=4),
            self._info(),
            root_source="yaml",
        )
        self.assertEqual(conflict.name, "config_snapshot_002.json")
        self.assertTrue(first.is_file())
        original = json.loads(first.read_text(encoding="utf-8"))
        self.assertEqual(original["config"]["training"]["epochs"], 3)

    def test_resume_snapshot_does_not_block_a_second_resume(self) -> None:
        first = write_config_snapshot(
            self.root / "run",
            self._config(epochs=2),
            self._info(),
            root_source="yaml",
            resume=True,
            checkpoint_epoch=1,
        )
        self.assertEqual(first.name, "config_snapshot_resume_epoch_0001.json")
        second = write_config_snapshot(
            self.root / "run",
            self._config(epochs=3),
            self._info(),
            root_source="yaml",
            resume=True,
            checkpoint_epoch=1,
        )
        self.assertEqual(
            second.name, "config_snapshot_resume_epoch_0001_002.json"
        )
        self.assertTrue(first.is_file())

    def test_resume_snapshot_has_distinct_name_and_flag(self) -> None:
        path = write_config_snapshot(
            self.root / "run",
            self._config(epochs=4),
            self._info(),
            root_source="env",
            resume=True,
            checkpoint_epoch=3,
        )
        self.assertEqual(path.name, "config_snapshot_resume_epoch_0003.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(payload["resume"])
        self.assertEqual(payload["checkpoint_epoch"], 3)
        self.assertEqual(payload["config"]["training"]["epochs"], 4)

    def test_sensitive_keys_are_redacted(self) -> None:
        path = write_config_snapshot(
            self.root / "run",
            {
                "password": "hunter2",
                "nested": {"api_token": "secret", "safe": 1},
                "items": [{"client_secret": "x"}],
            },
            self._info(),
            root_source="yaml",
        )
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("hunter2", text)
        payload = json.loads(text)
        self.assertEqual(payload["config"]["password"], "<redacted>")
        self.assertEqual(payload["config"]["nested"]["api_token"], "<redacted>")
        self.assertEqual(payload["config"]["nested"]["safe"], 1)
        self.assertEqual(
            payload["config"]["items"][0]["client_secret"], "<redacted>"
        )


if __name__ == "__main__":
    unittest.main()
