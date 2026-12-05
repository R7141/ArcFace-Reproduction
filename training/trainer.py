"""Training loop for stage 3.2.2.

The trainer intentionally owns only the training path: no validation protocol,
no LFW, no metrics and no model implementation details.  It calls the frozen
model contract ``logits = model(images, labels)`` and applies
``CrossEntropyLoss`` outside the model.
"""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from data_pipeline import DatasetInfo

from .checkpoint import (
    CheckpointError,
    restore_checkpoint,
    save_checkpoint,
    validate_checkpoint,
)
from .config import TrainConfig
from .logger import EpochCSVLogger
from .monitor import TrainingMonitor, amp_step_skipped, compute_gradient_norm
from .optim import build_warmup

__all__ = ["Trainer", "resolve_device", "seed_everything"]

_LOGGER = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + all CUDA devices when present)."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    """Resolve ``auto/cpu/cuda/cuda:N`` without silently falling back."""

    name = requested.strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available; refusing to fall back to CPU"
            )
        return torch.device("cuda", torch.cuda.current_device())
    if name.startswith("cuda:") and name[5:].isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"device {requested!r} was requested but CUDA is not available"
            )
        index = int(name[5:])
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"device {requested!r} is out of range; "
                f"{torch.cuda.device_count()} CUDA device(s) available"
            )
        return torch.device("cuda", index)
    raise ValueError(
        f"unknown device {requested!r}; expected auto, cpu, cuda or cuda:<index>"
    )


class Trainer:
    """Single-process epoch trainer with checkpoint/resume support."""

    def __init__(
        self,
        *,
        model: nn.Module,
        dataloader: DataLoader,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        config: TrainConfig,
        dataset_info: DatasetInfo,
        device: str | torch.device | None = None,
        logger: EpochCSVLogger | None = None,
        monitor: TrainingMonitor | None = None,
        scaler: GradScaler | None = None,
        start_epoch: int = 1,
        global_step: int = 0,
        samples_seen: int = 0,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.dataset_info = dataset_info
        self.device = (
            resolve_device(str(device))
            if device is not None
            else resolve_device(config.training.device)
        )
        self.logger = logger
        self.monitor = monitor
        self.start_epoch = int(start_epoch)
        self.global_step = int(global_step)
        self.samples_seen = int(samples_seen)
        self.checkpoint_dir = Path(
            checkpoint_dir
            if checkpoint_dir is not None
            else Path(config.training.output_dir) / "checkpoints"
        )

        self.use_amp = bool(config.training.use_amp)
        if self.use_amp and self.device.type != "cuda":
            raise RuntimeError(
                "use_amp=true requires a CUDA device; CPU mixed precision is not "
                "supported by this trainer"
            )
        if self.use_amp:
            self.scaler = scaler or GradScaler("cuda", enabled=True)
        else:
            self.scaler = None

        try:
            steps_per_epoch: int | None = len(dataloader)  # type: ignore[arg-type]
        except TypeError:
            steps_per_epoch = None
        self.warmup = build_warmup(
            optimizer, config.training, steps_per_epoch=steps_per_epoch
        )

        parameter_device = next(model.parameters()).device
        if parameter_device.type != self.device.type or (
            self.device.index is not None
            and parameter_device.index is not None
            and parameter_device.index != self.device.index
        ):
            raise RuntimeError(
                f"model parameters are on {parameter_device}, but trainer device is "
                f"{self.device}; move the model before building the optimizer"
            )

        self.criterion = nn.CrossEntropyLoss()
        self.history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    def train_epoch(self, epoch: int) -> dict[str, Any]:
        """Train exactly one epoch and return its weighted statistics."""

        self.model.train()
        running_loss = 0.0
        samples = 0
        started = time.perf_counter()
        log_interval = self.config.training.log_interval

        if self.monitor is not None:
            self.monitor.begin_epoch()

        for batch_index, batch in enumerate(self.dataloader, start=1):
            images, labels = batch
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            batch_size = int(images.shape[0])

            if self.warmup is not None and not self.warmup.finished:
                self.warmup.apply(self.global_step)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                logits = self.model(images, labels)
                loss = self.criterion(logits, labels)

            if self.use_amp:
                assert self.scaler is not None
                self.scaler.scale(loss).backward()
                # Monitoring needs true (unscaled) gradients.  ``GradScaler.step``
                # will not unscale twice, so this does not change the update.
                if (
                    self.monitor is not None
                    or self.config.training.gradient_clip_norm is not None
                ):
                    self.scaler.unscale_(self.optimizer)
                gradient_norm: float | None = None
                gradient_norm_after_clip: float | None = None
                if self.monitor is not None:
                    gradient_norm = compute_gradient_norm(
                        list(self.model.parameters())
                    )
                if self.config.training.gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.gradient_clip_norm,
                    )
                    if self.monitor is not None:
                        gradient_norm_after_clip = compute_gradient_norm(
                            list(self.model.parameters())
                        )
                self.scaler.step(self.optimizer)
                amp_skipped = (
                    amp_step_skipped(self.scaler, self.optimizer)
                    if self.monitor is not None
                    else False
                )
                self.scaler.update()
            else:
                loss.backward()
                gradient_norm = None
                gradient_norm_after_clip = None
                if self.monitor is not None:
                    gradient_norm = compute_gradient_norm(
                        list(self.model.parameters())
                    )
                if self.config.training.gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.gradient_clip_norm,
                    )
                    if self.monitor is not None:
                        gradient_norm_after_clip = compute_gradient_norm(
                            list(self.model.parameters())
                        )
                self.optimizer.step()
                amp_skipped = False

            if self.monitor is not None:
                self.monitor.record_gradient(
                    gradient_norm, after_clip=gradient_norm_after_clip
                )
                self.monitor.record_optimizer_update(skipped=amp_skipped)

            running_loss += float(loss.detach().item()) * batch_size
            samples += batch_size
            self.global_step += 1
            self.samples_seen += batch_size
            if self.warmup is not None and not self.warmup.finished:
                self.warmup.advance()

            if log_interval and self.global_step % log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                _LOGGER.info(
                    "epoch=%d batch=%d step=%d loss=%.6f lr=%.6g",
                    epoch,
                    batch_index,
                    self.global_step,
                    float(loss.detach().item()),
                    lr,
                )

        if samples == 0:
            raise RuntimeError("training dataloader produced no samples")

        average_loss = running_loss / samples
        learning_rate = float(self.optimizer.param_groups[0]["lr"])
        duration = time.perf_counter() - started
        stats = {
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "average_loss": float(average_loss),
            "learning_rate": learning_rate,
            "samples_seen": int(self.samples_seen),
            "epoch_duration_seconds": float(duration),
        }

        if self.monitor is not None:
            self.monitor.end_epoch(
                stats,
                epoch_samples=samples,
                amp_scale=(
                    float(self.scaler.get_scale())
                    if self.scaler is not None
                    else None
                ),
                amp_enabled=self.use_amp,
            )

        if self.scheduler is not None and (
            self.warmup is None or self.warmup.finished
        ):
            self.scheduler.step()

        _LOGGER.info(
            "epoch=%d finished loss=%.6f lr=%.6g samples=%d duration=%.3fs",
            epoch,
            average_loss,
            learning_rate,
            samples,
            duration,
        )
        return stats

    # ------------------------------------------------------------------
    def _save_epoch_checkpoint(self, epoch: int, stats: dict[str, Any]) -> None:
        last_path = self.checkpoint_dir / "last.pt"
        save_checkpoint(
            last_path,
            epoch=epoch,
            global_step=self.global_step,
            samples_seen=self.samples_seen,
            epoch_stats=stats,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            warmup=self.warmup,
            monitor=self.monitor,
            config=self.config,
            dataset_info=self.dataset_info,
        )
        interval = self.config.training.checkpoint_interval
        if interval > 0 and epoch % interval == 0:
            periodic = self.checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            save_checkpoint(
                periodic,
                epoch=epoch,
                global_step=self.global_step,
                samples_seen=self.samples_seen,
                epoch_stats=stats,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                warmup=self.warmup,
                monitor=self.monitor,
                config=self.config,
                dataset_info=self.dataset_info,
            )

    def train(self) -> list[dict[str, Any]]:
        """Run ``start_epoch .. epochs``, saving checkpoint before CSV logging."""

        for epoch in range(self.start_epoch, self.config.training.epochs + 1):
            stats = self.train_epoch(epoch)
            self.history.append(stats)
            # Checkpoint is the authority.  Only after it commits do we append
            # the corresponding CSV row; a failed save leaves no future row.
            self._save_epoch_checkpoint(epoch, stats)
            if self.logger is not None:
                self.logger.log_epoch(**stats)
        return list(self.history)

    def resume(self, checkpoint: dict[str, Any]) -> None:
        """Validate and restore a checkpoint, then continue at epoch + 1."""

        validate_checkpoint(
            checkpoint,
            model=self.model,
            dataset_info=self.dataset_info,
            config=self.config,
            scheduler=self.scheduler,
        )
        if self.warmup is not None:
            warmup_state = checkpoint.get("warmup_state")
            if warmup_state is None:
                raise CheckpointError(
                    "checkpoint has no warmup_state but the current trainer "
                    "enables warm-up"
                )
            # The scheduler state is the authoritative initial/base LR source;
            # optimizer.param_groups["lr"] is the current LR and must not be
            # compared to warm-up base_lrs.
            base_lrs_reference: list[float] | None = None
            scheduler_state = checkpoint.get("scheduler_state_dict")
            if isinstance(scheduler_state, dict):
                raw_base_lrs = scheduler_state.get("base_lrs")
                if isinstance(raw_base_lrs, (list, tuple)) and raw_base_lrs:
                    try:
                        base_lrs_reference = [float(value) for value in raw_base_lrs]
                    except (TypeError, ValueError) as exc:
                        raise CheckpointError(
                            "checkpoint scheduler base_lrs is invalid"
                        ) from exc
            if base_lrs_reference is None:
                saved_lr = checkpoint.get("training_config", {}).get("learning_rate")
                if (
                    isinstance(saved_lr, (int, float))
                    and not isinstance(saved_lr, bool)
                ):
                    base_lrs_reference = [float(saved_lr)] * len(
                        self.optimizer.param_groups
                    )
            try:
                self.warmup.validate_state_dict(
                    warmup_state, base_lrs_reference=base_lrs_reference
                )
            except (TypeError, ValueError) as exc:
                raise CheckpointError(f"incompatible warmup state: {exc}") from exc

            expected_step_count = min(
                int(checkpoint["global_step"]),
                int(warmup_state["total_steps"]),
            )
            if int(warmup_state["step_count"]) != expected_step_count:
                raise CheckpointError(
                    "checkpoint warmup step_count does not match global_step: "
                    f"step_count={warmup_state['step_count']}, "
                    f"global_step={checkpoint['global_step']}, "
                    f"expected={expected_step_count}"
                )
        if self.monitor is not None:
            try:
                self.monitor.validate_state_dict(checkpoint.get("monitor_state"))
            except (TypeError, ValueError) as exc:
                raise CheckpointError(f"incompatible monitor state: {exc}") from exc
        restore_checkpoint(
            checkpoint,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            warmup=self.warmup,
            monitor=self.monitor,
        )
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.global_step = int(checkpoint["global_step"])
        self.samples_seen = int(checkpoint["samples_seen"])
        if self.monitor is not None:
            self.monitor.reconcile(int(checkpoint["epoch"]))
        if self.logger is not None:
            self.logger.reconcile(
                checkpoint_epoch=int(checkpoint["epoch"]),
                epoch_stats=checkpoint["epoch_stats"],
            )
        _LOGGER.info(
            "resumed checkpoint at epoch=%d step=%d; next epoch=%d",
            checkpoint["epoch"],
            self.global_step,
            self.start_epoch,
        )

    def load_resume(self, path: str | Path) -> None:
        """Convenience wrapper around :func:`load_checkpoint` + :meth:`resume`."""

        from .checkpoint import load_checkpoint

        self.resume(load_checkpoint(path))
