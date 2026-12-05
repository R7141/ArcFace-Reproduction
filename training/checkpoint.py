"""Checkpoint save/load with mapping and model-structure validation (3.2.2).

Checkpoints are written atomically: the old file is replaced only after the
temporary file is completely written and fsynced.  Loading uses
``torch.load(..., weights_only=True)`` when supported, which is sufficient for
the primitive/tensor-only payload built here (random states are stored as
integers/tensors, not NumPy objects).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.amp import GradScaler

from data_pipeline import DatasetInfo

from .config import TrainConfig
from .logger import CSV_COLUMNS

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "CheckpointError",
    "capture_rng_state",
    "load_checkpoint",
    "model_config_snapshot",
    "restore_checkpoint",
    "restore_rng_state",
    "save_checkpoint",
    "validate_checkpoint",
]

CHECKPOINT_FORMAT_VERSION = 2
_LOGGER = logging.getLogger(__name__)

_REQUIRED_KEYS = frozenset(
    {
        "format_version",
        "epoch",
        "global_step",
        "samples_seen",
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
    }
)

_PROTECTED_TRAINING_FIELDS = (
    "optimizer",
    "learning_rate",
    "momentum",
    "weight_decay",
    "scheduler",
    "step_size",
    "gamma",
    "milestones",
    "t_max",
    "eta_min",
    "use_amp",
    "gradient_clip_norm",
)


class CheckpointError(RuntimeError):
    """The checkpoint is corrupt, incompatible or incomplete."""


def _primitive(value: Any) -> Any:
    """Convert dataclasses / Paths into weights_only-safe primitives."""

    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _primitive(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _primitive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_primitive(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot serialize config value of type {type(value).__name__}")


def model_config_snapshot(model: nn.Module) -> dict[str, Any]:
    """Structural model fields that a resume must not silently change."""

    return {
        "head_type": str(getattr(model, "head_type", "")),
        "num_classes": int(getattr(model, "num_classes", -1)),
        "embedding_dim": int(getattr(model, "embedding_dim", -1)),
        "scale": getattr(model, "scale", None),
        "margin": getattr(model, "margin", None),
    }


def capture_rng_state() -> dict[str, Any]:
    """Capture Python / NumPy / PyTorch / CUDA RNG state."""

    numpy_state = np.random.get_state()
    return {
        "random_state": random.getstate(),
        "numpy_random_state": {
            "name": numpy_state[0],
            "keys": [int(value) for value in np.asarray(numpy_state[1]).ravel()],
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def restore_rng_state(checkpoint: Mapping[str, Any]) -> None:
    """Restore the RNG states captured by :func:`capture_rng_state`."""

    random.setstate(tuple(checkpoint["random_state"]))
    numpy_state = checkpoint["numpy_random_state"]
    np.random.set_state(
        (
            numpy_state["name"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["pos"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(checkpoint["torch_rng_state"])
    cuda_states = checkpoint.get("cuda_rng_states") or []
    if cuda_states:
        if not torch.cuda.is_available():
            _LOGGER.warning(
                "checkpoint contains CUDA RNG states but CUDA is unavailable; "
                "CPU RNG state was restored"
            )
            return
        torch.cuda.set_rng_state_all(cuda_states)


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary_path)
        with temporary_path.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def save_checkpoint(
    path: str | Path,
    *,
    epoch: int,
    global_step: int,
    samples_seen: int,
    epoch_stats: Mapping[str, Any],
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    scaler: GradScaler | None,
    config: TrainConfig,
    dataset_info: DatasetInfo,
    warmup: Any | None = None,
    monitor: Any | None = None,
) -> None:
    """Atomically save a complete epoch-boundary checkpoint."""

    path = Path(path)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "samples_seen": int(samples_seen),
        "epoch_stats": _primitive(epoch_stats),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "model_config": model_config_snapshot(model),
        "training_config": _primitive(config.training),
        "class_to_idx": {str(k): int(v) for k, v in dataset_info.class_to_idx.items()},
        "mapping_sha256": dataset_info.mapping_sha256,
        "grad_scaler_state": (
            scaler.state_dict()
            if scaler is not None and scaler.is_enabled()
            else None
        ),
        "warmup_state": warmup.state_dict() if warmup is not None else None,
        "monitor_state": monitor.state_dict() if monitor is not None else None,
        **capture_rng_state(),
    }
    _atomic_torch_save(path, payload)
    _LOGGER.info("checkpoint saved: %s (epoch=%d step=%d)", path, epoch, global_step)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load and structurally validate a checkpoint file."""

    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            # Older PyTorch lacks the weights_only keyword.  The checkpoint is
            # still a local, project-owned file; callers are warned by the
            # version check elsewhere.
            checkpoint = torch.load(path, map_location="cpu")
    except Exception as exc:  # noqa: BLE001 - wraps many torch.load errors
        raise CheckpointError(f"failed to load checkpoint {path}: {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise CheckpointError(f"{path}: checkpoint must be a dictionary")
    if "format_version" not in checkpoint:
        raise CheckpointError(f"{path}: missing required format_version")
    version = checkpoint["format_version"]
    if type(version) is not int:
        raise CheckpointError(
            f"{path}: format_version must be an integer, got {type(version).__name__}"
        )
    if version == 1:
        raise CheckpointError(
            f"{path}: checkpoint format_version=1 is the legacy R2 format and is "
            "not supported by this version; use the matching old code to resume it "
            "or start a new training run"
        )
    if version != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            f"{path}: unsupported format_version {version!r}; "
            f"this code supports exact integer {CHECKPOINT_FORMAT_VERSION}"
        )
    missing = _REQUIRED_KEYS - set(checkpoint)
    if missing:
        raise CheckpointError(f"{path}: missing checkpoint field(s) {sorted(missing)}")
    for key in ("epoch", "global_step", "samples_seen"):
        value = checkpoint[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise CheckpointError(f"{path}: {key} must be a non-negative integer")
    return checkpoint


def validate_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    model: nn.Module,
    dataset_info: DatasetInfo,
    config: TrainConfig,
    scheduler: LRScheduler | None,
) -> None:
    """Reject incompatible mapping, model structure, training or AMP state.

    ``config`` is the config that built the current model/optimizer/scheduler.
    Protected training fields must match the checkpoint exactly; only
    ``epochs`` (increase, or decrease not below the completed epoch),
    ``log_interval``, ``checkpoint_interval`` and ``output_dir`` may change.
    """

    mapping_sha = checkpoint.get("mapping_sha256")
    if not isinstance(mapping_sha, str) or mapping_sha != dataset_info.mapping_sha256:
        raise CheckpointError(
            "checkpoint class mapping SHA-256 does not match the current dataset; "
            "refusing to resume with a different mapping"
        )
    saved_mapping = checkpoint.get("class_to_idx")
    if not isinstance(saved_mapping, dict):
        raise CheckpointError("checkpoint class_to_idx must be a dictionary")
    try:
        saved_mapping_dict = {str(k): int(v) for k, v in saved_mapping.items()}
    except (TypeError, ValueError) as exc:
        raise CheckpointError(
            "checkpoint class_to_idx contains non-integer labels"
        ) from exc
    if saved_mapping_dict != dict(dataset_info.class_to_idx):
        raise CheckpointError(
            "checkpoint class_to_idx differs from the current dataset mapping"
        )

    saved_model_config = checkpoint.get("model_config")
    if not isinstance(saved_model_config, dict):
        raise CheckpointError("checkpoint model_config must be a dictionary")
    current_model_config = model_config_snapshot(model)
    for key in ("head_type", "num_classes", "embedding_dim", "scale", "margin"):
        if saved_model_config.get(key) != current_model_config[key]:
            raise CheckpointError(
                f"checkpoint model_config[{key!r}]={saved_model_config.get(key)!r} "
                f"does not match current model {current_model_config[key]!r}"
            )

    saved_training = checkpoint.get("training_config")
    if not isinstance(saved_training, dict):
        raise CheckpointError("checkpoint training_config snapshot is missing")
    current_training = _primitive(config.training)
    for field in _PROTECTED_TRAINING_FIELDS:
        saved_value = saved_training.get(field)
        current_value = current_training.get(field)
        if saved_value != current_value:
            raise CheckpointError(
                f"checkpoint training.{field} is {saved_value!r}, "
                f"current config is {current_value!r}; refusing to resume with "
                "different optimizer/scheduler/AMP settings"
            )

    # Warm-up fields are absent from pre-warmup checkpoints; treat a missing
    # value as the documented default so old checkpoints stay resumable.
    _WARMUP_DEFAULTS = {
        "warmup": "none",
        "warmup_steps": 500,
        "warmup_start_factor": 0.01,
        "warmup_epochs": 1.0,
    }
    for field, default in _WARMUP_DEFAULTS.items():
        saved_value = saved_training.get(field, default)
        current_value = current_training.get(field, default)
        if saved_value != current_value:
            raise CheckpointError(
                f"checkpoint training.{field} is {saved_value!r}, "
                f"current config is {current_value!r}; refusing to resume with "
                "a different warm-up schedule"
            )

    completed_epoch = int(checkpoint["epoch"])
    saved_epochs = saved_training.get("epochs")
    if isinstance(saved_epochs, bool) or not isinstance(saved_epochs, int):
        raise CheckpointError(
            "checkpoint training.epochs is missing or not an integer"
        )
    if config.training.epochs < saved_epochs:
        raise CheckpointError(
            f"checkpoint training.epochs={saved_epochs}, current training.epochs="
            f"{config.training.epochs}; resume is not allowed to reduce the total "
            "number of training epochs"
        )
    if config.training.epochs < completed_epoch:
        raise CheckpointError(
            f"current training.epochs={config.training.epochs} is below the "
            f"checkpoint's completed epoch {completed_epoch}; refusing to resume"
        )
    for field in ("epochs", "log_interval", "checkpoint_interval", "output_dir"):
        saved_value = saved_training.get(field)
        current_value = current_training.get(field)
        if saved_value != current_value:
            _LOGGER.info(
                "resume allows changed training.%s: checkpoint=%r current=%r",
                field,
                saved_value,
                current_value,
            )

    # CosineAnnealingLR stores T_max in its state dict.  The effective T_max
    # is t_max when explicit, otherwise epochs; a change would silently alter
    # the schedule, so reject it instead of patching the scheduler object.
    effective_tmax = None
    if current_training.get("scheduler") == "cosine":
        saved_tmax = saved_training.get("t_max")
        if saved_tmax is None:
            saved_tmax = saved_training.get("epochs")
        current_tmax = current_training.get("t_max")
        if current_tmax is None:
            current_tmax = current_training.get("epochs")
        if saved_tmax != current_tmax:
            raise CheckpointError(
                f"checkpoint cosine effective T_max={saved_tmax!r}, "
                f"current effective T_max={current_tmax!r}; refusing to resume "
                "with a different CosineAnnealingLR period"
            )
        effective_tmax = current_tmax

    saved_scheduler_state = checkpoint.get("scheduler_state_dict")
    if scheduler is None:
        if saved_scheduler_state is not None:
            raise CheckpointError(
                "checkpoint contains scheduler state but the current trainer has "
                "scheduler=None"
            )
    elif saved_scheduler_state is None:
        raise CheckpointError(
            "checkpoint has scheduler_state_dict=None but the current trainer has "
            "a scheduler"
        )
    elif not isinstance(saved_scheduler_state, dict):
        raise CheckpointError("checkpoint scheduler_state_dict is not a dictionary")
    elif effective_tmax is not None:
        state_tmax = saved_scheduler_state.get("T_max")
        if state_tmax is None:
            raise CheckpointError(
                "checkpoint scheduler_state_dict has no T_max for CosineAnnealingLR"
            )
        if state_tmax != effective_tmax:
            raise CheckpointError(
                f"checkpoint scheduler state T_max={state_tmax!r} does not match "
                f"effective T_max={effective_tmax!r}"
            )

    if not isinstance(checkpoint.get("optimizer_state_dict"), dict):
        raise CheckpointError("checkpoint optimizer_state_dict is missing or invalid")
    if config.training.use_amp and not isinstance(
        checkpoint.get("grad_scaler_state"), dict
    ):
        raise CheckpointError(
            "checkpoint has no GradScaler state but AMP is enabled"
        )
    epoch_stats = checkpoint.get("epoch_stats")
    if not isinstance(epoch_stats, dict):
        raise CheckpointError("checkpoint epoch_stats snapshot is missing")
    missing_stats = [field for field in CSV_COLUMNS if field not in epoch_stats]
    if missing_stats:
        raise CheckpointError(
            f"checkpoint epoch_stats is missing field(s): {missing_stats}"
        )
    try:
        stats_epoch = int(epoch_stats["epoch"])
    except (TypeError, ValueError) as exc:
        raise CheckpointError("checkpoint epoch_stats epoch is invalid") from exc
    if stats_epoch != completed_epoch:
        raise CheckpointError(
            f"checkpoint epoch_stats epoch={stats_epoch} does not match "
            f"checkpoint epoch={completed_epoch}"
        )


def restore_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    scaler: GradScaler | None,
    warmup: Any | None = None,
    monitor: Any | None = None,
) -> None:
    """Restore model/optimizer/scheduler/scaler/warmup and RNG state.

    The scheduler object must already be constructed from the current optimizer;
    this function loads its state **after** construction and never re-creates it.
    """

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler_state = checkpoint.get("grad_scaler_state")
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    if warmup is not None:
        warmup_state = checkpoint.get("warmup_state")
        if warmup_state is None:
            raise CheckpointError(
                "checkpoint has no warmup_state but the current trainer enables warm-up"
            )
        try:
            warmup.load_state_dict(warmup_state)
        except ValueError as exc:
            raise CheckpointError(f"incompatible warmup state: {exc}") from exc
    if monitor is not None:
        try:
            monitor.load_state_dict(checkpoint.get("monitor_state"))
        except (TypeError, ValueError) as exc:
            raise CheckpointError(f"incompatible monitor state: {exc}") from exc
    restore_rng_state(checkpoint)
