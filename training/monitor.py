"""Training observability helpers (stage A2).

The legacy per-epoch CSV logger keeps its six-column schema so existing logs
and checkpoints stay compatible.  Richer, device-dependent metrics are written
to ``runtime_metrics.json`` next to it, and the final effective configuration is
written to ``config_snapshot.json`` (new run) or a resume-specific snapshot.

Metric units
------------
* memory values use **MiB** (``1 MiB = 1024 * 1024 bytes``);
* gradient norms are the L2 norm of unscaled gradients;
* counters are cumulative over the whole run unless prefixed with ``epoch_``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.optim import Optimizer

__all__ = [
    "MonitorError",
    "TrainingMonitor",
    "amp_step_skipped",
    "compute_gradient_norm",
    "write_config_snapshot",
]

MIB = 1024.0 * 1024.0


class MonitorError(RuntimeError):
    """Monitoring state is unavailable or malformed."""

#: Mapping keys that must never be persisted verbatim in a config snapshot.
_SENSITIVE_KEY_PARTS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "access_key",
    "credential",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _redact(value: Any) -> Any:
    """Replace values whose mapping key looks sensitive."""

    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            text = str(key)
            if any(part in text.lower() for part in _SENSITIVE_KEY_PARTS):
                redacted[text] = "<redacted>"
            else:
                redacted[text] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _cuda_active(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available()


def compute_gradient_norm(parameters: Sequence[nn.Parameter]) -> float | None:
    """Return the L2 norm of the current gradients without modifying them.

    ``None`` means no parameter had a gradient.  A non-finite gradient is
    reported as ``inf``/``nan``; the caller decides whether to count it.
    """

    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        return None
    total = 0.0
    try:
        for grad in grads:
            total += float(grad.detach().double().pow(2).sum().item())
        return math.sqrt(total)
    except (RuntimeError, TypeError, ValueError):
        return None


def amp_step_skipped(scaler: Any, optimizer: Optimizer) -> bool:
    """Whether the last :meth:`GradScaler.step` skipped this optimizer.

    ``GradScaler`` has no public skipped-step counter.  We read the per-optimizer
    ``found_inf_per_device`` flags that ``GradScaler`` itself uses to decide
    whether to call ``optimizer.step``.  A scale decrease alone is *not* treated
    as evidence of a skipped update, because the scale also grows when no
    overflow happens for ``growth_interval`` iterations.

    Must be called after ``scaler.step(optimizer)`` and before
    ``scaler.update()``: ``update()`` resets the per-optimizer state.

    Raises
    ------
    MonitorError
        If AMP is disabled, the per-optimizer state is missing (for example
        because ``scaler.step`` was not called yet), or the ``found_inf``
        structure is malformed.  A missing signal is never reported as "not
        skipped".
    """

    if scaler is None:
        raise MonitorError("AMP is not enabled: GradScaler is None")
    if not bool(getattr(scaler, "_enabled", False)):
        raise MonitorError(
            "AMP is not enabled: GradScaler is disabled; skipped-update "
            "statistics require an enabled scaler"
        )
    states = getattr(scaler, "_per_optimizer_states", None)
    if not isinstance(states, dict):
        raise MonitorError(
            "GradScaler has no usable _per_optimizer_states; cannot determine "
            "whether the optimizer step was skipped"
        )
    state = states.get(id(optimizer))
    if not isinstance(state, dict):
        raise MonitorError(
            "GradScaler has no state for this optimizer; amp_step_skipped() "
            "must be called after scaler.step(optimizer)"
        )
    found = state.get("found_inf_per_device")
    if not isinstance(found, Mapping) or not found:
        raise MonitorError(
            "GradScaler has no found_inf_per_device flags; cannot determine "
            "whether the optimizer step was skipped"
        )

    skipped = False
    for device_key, value in found.items():
        try:
            raw = value.item() if hasattr(value, "item") else value
            number = float(raw)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise MonitorError(
                "GradScaler found_inf flag for "
                f"{device_key!r} is not a scalar value"
            ) from exc
        if not math.isfinite(number) or number < 0.0:
            raise MonitorError(
                "GradScaler found_inf flag for "
                f"{device_key!r} is invalid: {number!r}"
            )
        if number > 0.0:
            skipped = True
    return skipped


class TrainingMonitor:
    """Collect per-epoch runtime metrics and persist them as JSON.

    The monitor is optional.  When it is not attached to a trainer, training is
    byte-for-byte unchanged (no extra ``unscale_``/norm computation).

    Cumulative counters live in the monitor and are checkpointed so a resume
    does not silently reset ``optimizer_updates`` / ``amp_skipped_updates``.
    Peak memory is tracked at two scopes:

    * ``epoch_*`` is the peak since the epoch started (CUDA peak stats are reset
      at :meth:`begin_epoch`);
    * ``peak_memory_*`` is the running maximum across the whole run and is
      restored from the checkpoint.  A cross-process exact peak cannot be
      recreated; the restored value is the last known maximum.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        path: str | Path | None,
        *,
        device: str | torch.device,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.device = torch.device(device) if isinstance(device, str) else device
        self.optimizer_updates = 0
        self.amp_skipped_updates = 0
        self.step_attempts = 0
        self.global_peak_memory_allocated_mib: float | None = None
        self.global_peak_memory_reserved_mib: float | None = None
        self.history: list[dict[str, Any]] = self._load_history()
        self._reset_epoch()

    # -- lifecycle --------------------------------------------------------
    def _reset_epoch(self) -> None:
        self._epoch_gradient_sum = 0.0
        self._epoch_gradient_count = 0
        self._epoch_gradient_max: float | None = None
        self._epoch_gradient_after_clip_sum = 0.0
        self._epoch_gradient_after_clip_count = 0
        self._epoch_gradient_after_clip_max: float | None = None
        self._epoch_gradient_nonfinite = 0
        self._epoch_step_attempts = 0
        self._epoch_optimizer_updates = 0
        self._epoch_amp_skipped_updates = 0

    def begin_epoch(self) -> None:
        """Reset per-epoch counters and CUDA peak statistics."""

        self._reset_epoch()
        if _cuda_active(self.device):
            try:
                torch.cuda.reset_peak_memory_stats(self.device)
            except RuntimeError:
                pass

    # -- recording --------------------------------------------------------
    def record_gradient(
        self,
        norm: float | None,
        *,
        after_clip: float | None = None,
    ) -> None:
        if norm is not None:
            if math.isfinite(norm):
                self._epoch_gradient_sum += float(norm)
                self._epoch_gradient_count += 1
                if self._epoch_gradient_max is None:
                    self._epoch_gradient_max = float(norm)
                else:
                    self._epoch_gradient_max = max(
                        self._epoch_gradient_max, float(norm)
                    )
            else:
                self._epoch_gradient_nonfinite += 1
        if after_clip is not None:
            if math.isfinite(after_clip):
                self._epoch_gradient_after_clip_sum += float(after_clip)
                self._epoch_gradient_after_clip_count += 1
                if self._epoch_gradient_after_clip_max is None:
                    self._epoch_gradient_after_clip_max = float(after_clip)
                else:
                    self._epoch_gradient_after_clip_max = max(
                        self._epoch_gradient_after_clip_max, float(after_clip)
                    )

    def record_optimizer_update(self, *, skipped: bool = False) -> None:
        """Record one optimizer update attempt.

        ``optimizer_updates`` counts *successful* updates only.  For AMP, an
        update skipped by ``GradScaler`` increments ``amp_skipped_updates``
        instead.  ``step_attempts`` counts every batch that reached the step.
        """

        self._epoch_step_attempts += 1
        self.step_attempts += 1
        if skipped:
            self._epoch_amp_skipped_updates += 1
            self.amp_skipped_updates += 1
        else:
            self._epoch_optimizer_updates += 1
            self.optimizer_updates += 1

    def _peak_memory(self) -> tuple[float | None, float | None]:
        if not _cuda_active(self.device):
            return None, None
        try:
            allocated = float(torch.cuda.max_memory_allocated(self.device)) / MIB
            reserved = float(torch.cuda.max_memory_reserved(self.device)) / MIB
            return allocated, reserved
        except RuntimeError:
            return None, None

    # -- persistence ------------------------------------------------------
    def _load_history(self) -> list[dict[str, Any]]:
        if self.path is None or not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{self.path}: invalid runtime metrics JSON ({exc})"
            ) from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("epochs"), list):
            raise ValueError(f"{self.path}: invalid runtime metrics structure")
        return [dict(item) for item in raw["epochs"] if isinstance(item, dict)]

    def _write(self) -> None:
        if self.path is None:
            return
        _atomic_write_json(
            self.path,
            {
                "format_version": self.FORMAT_VERSION,
                "units": {
                    "memory": "MiB",
                    "gradient_norm": "L2 (unscaled)",
                },
                "epochs": self.history,
            },
        )

    def end_epoch(
        self,
        stats: Mapping[str, Any],
        *,
        epoch_samples: int,
        amp_scale: float | None = None,
        amp_enabled: bool = False,
    ) -> dict[str, Any]:
        epoch_peak_allocated, epoch_peak_reserved = self._peak_memory()
        if epoch_peak_allocated is not None:
            self.global_peak_memory_allocated_mib = max(
                self.global_peak_memory_allocated_mib or 0.0,
                epoch_peak_allocated,
            )
        if epoch_peak_reserved is not None:
            self.global_peak_memory_reserved_mib = max(
                self.global_peak_memory_reserved_mib or 0.0,
                epoch_peak_reserved,
            )

        duration = float(stats["epoch_duration_seconds"])
        samples_per_second = (
            float(epoch_samples) / duration if duration > 0.0 else None
        )
        gradient_mean = (
            self._epoch_gradient_sum / self._epoch_gradient_count
            if self._epoch_gradient_count
            else None
        )
        gradient_after_mean = (
            self._epoch_gradient_after_clip_sum / self._epoch_gradient_after_clip_count
            if self._epoch_gradient_after_clip_count
            else None
        )
        record = {
            "epoch": int(stats["epoch"]),
            "global_step": int(stats["global_step"]),
            "average_loss": float(stats["average_loss"]),
            "learning_rate": float(stats["learning_rate"]),
            "samples_seen": int(stats["samples_seen"]),
            "epoch_duration_seconds": duration,
            "samples_per_second": samples_per_second,
            "amp_enabled": bool(amp_enabled),
            "epoch_peak_memory_allocated_mib": epoch_peak_allocated,
            "epoch_peak_memory_reserved_mib": epoch_peak_reserved,
            "peak_memory_allocated_mib": self.global_peak_memory_allocated_mib,
            "peak_memory_reserved_mib": self.global_peak_memory_reserved_mib,
            "gradient_norm_mean": gradient_mean,
            "gradient_norm_max": self._epoch_gradient_max,
            "gradient_norm_after_clip_mean": gradient_after_mean,
            "gradient_norm_after_clip_max": self._epoch_gradient_after_clip_max,
            "gradient_norm_nonfinite_count": self._epoch_gradient_nonfinite,
            "epoch_step_attempts": self._epoch_step_attempts,
            "step_attempts": self.step_attempts,
            "epoch_optimizer_updates": self._epoch_optimizer_updates,
            "optimizer_updates": self.optimizer_updates,
            "epoch_amp_skipped_updates": self._epoch_amp_skipped_updates,
            "amp_skipped_updates": self.amp_skipped_updates,
            "amp_scale": amp_scale,
        }
        self.history = [
            item
            for item in self.history
            if int(item.get("epoch", -1)) != record["epoch"]
        ]
        self.history.append(record)
        self.history.sort(key=lambda item: int(item.get("epoch", -1)))
        self._write()
        return record

    def reconcile(self, checkpoint_epoch: int) -> None:
        """Drop metric rows for epochs the checkpoint has not completed."""

        checkpoint_epoch = int(checkpoint_epoch)
        kept = [
            item
            for item in self.history
            if isinstance(item.get("epoch"), int)
            and int(item["epoch"]) <= checkpoint_epoch
        ]
        if kept != self.history:
            self.history = kept
            self._write()

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer_updates": int(self.optimizer_updates),
            "amp_skipped_updates": int(self.amp_skipped_updates),
            "step_attempts": int(self.step_attempts),
            "global_peak_memory_allocated_mib": self.global_peak_memory_allocated_mib,
            "global_peak_memory_reserved_mib": self.global_peak_memory_reserved_mib,
        }

    @staticmethod
    def validate_state_dict(state: Mapping[str, Any] | None) -> None:
        if state is None:
            return
        if not isinstance(state, Mapping):
            raise ValueError("monitor state must be a mapping")
        for field in ("optimizer_updates", "amp_skipped_updates"):
            value = state.get(field, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"monitor state {field} must be a non-negative integer"
                )
        optimizer_updates = int(state.get("optimizer_updates", 0))
        amp_skipped_updates = int(state.get("amp_skipped_updates", 0))
        step_attempts = state.get("step_attempts")
        if step_attempts is None:
            # Older monitor payloads may not have step_attempts; infer it.
            step_attempts = optimizer_updates + amp_skipped_updates
        elif (
            isinstance(step_attempts, bool)
            or not isinstance(step_attempts, int)
            or step_attempts < 0
        ):
            raise ValueError(
                "monitor state step_attempts must be a non-negative integer"
            )
        else:
            step_attempts = int(step_attempts)
            if optimizer_updates + amp_skipped_updates != step_attempts:
                raise ValueError(
                    "monitor state optimizer_updates + amp_skipped_updates "
                    f"({optimizer_updates} + {amp_skipped_updates}) must equal "
                    f"step_attempts ({step_attempts})"
                )
        if amp_skipped_updates > int(step_attempts):
            raise ValueError(
                "monitor state amp_skipped_updates cannot exceed step_attempts"
            )
        if optimizer_updates > int(step_attempts):
            raise ValueError(
                "monitor state optimizer_updates cannot exceed step_attempts"
            )
        for field in (
            "global_peak_memory_allocated_mib",
            "global_peak_memory_reserved_mib",
        ):
            value = state.get(field)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"monitor state {field} must be finite and >= 0")

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        self.validate_state_dict(state)
        if state is None:
            return
        self.optimizer_updates = int(state.get("optimizer_updates", 0))
        self.amp_skipped_updates = int(state.get("amp_skipped_updates", 0))
        step_attempts = state.get("step_attempts")
        self.step_attempts = (
            self.optimizer_updates + self.amp_skipped_updates
            if step_attempts is None
            else int(step_attempts)
        )
        allocated = state.get("global_peak_memory_allocated_mib")
        reserved = state.get("global_peak_memory_reserved_mib")
        self.global_peak_memory_allocated_mib = (
            None if allocated is None else float(allocated)
        )
        self.global_peak_memory_reserved_mib = (
            None if reserved is None else float(reserved)
        )


def _snapshot_filename(resume: bool, checkpoint_epoch: int | None) -> str:
    if not resume:
        return "config_snapshot.json"
    if checkpoint_epoch is None:
        raise ValueError("checkpoint_epoch is required for resume snapshots")
    return f"config_snapshot_resume_epoch_{int(checkpoint_epoch):04d}.json"


def _load_existing(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _select_snapshot_path(base: Path, snapshot: Mapping[str, Any]) -> Path:
    """Return ``base`` or a numbered variant without overwriting history."""

    if not base.exists():
        return base
    if _load_existing(base) == snapshot:
        return base
    index = 2
    while True:
        candidate = base.with_name(f"{base.stem}_{index:03d}{base.suffix}")
        if not candidate.exists():
            return candidate
        if _load_existing(candidate) == snapshot:
            return candidate
        index += 1


def _effective_section(
    config: Any,
    dataset_info: Any,
    device: str | torch.device | None,
    root_source: str,
    model: Any | None = None,
) -> dict[str, Any]:
    """Values that only become concrete after the run starts."""

    effective: dict[str, Any] = {
        "dataset_root_source": str(root_source),
        "device": None if device is None else str(device),
    }
    training = getattr(config, "training", None)
    data = getattr(config, "data", None)
    model_config = getattr(config, "model", None)
    if training is not None:
        effective.update(
            {
                "epochs": int(training.epochs),
                "optimizer": str(training.optimizer),
                "learning_rate": float(training.learning_rate),
                "scheduler": str(training.scheduler),
                "warmup": str(training.warmup),
                "warmup_steps": int(training.warmup_steps),
                "use_amp": bool(training.use_amp),
                "gradient_clip_norm": training.gradient_clip_norm,
            }
        )
        if str(training.scheduler) == "cosine":
            effective["scheduler_t_max"] = int(
                training.t_max if training.t_max is not None else training.epochs
            )
    if data is not None:
        effective.update(
            {
                "batch_size": int(data.batch_size),
                "drop_last": bool(data.drop_last),
                "pin_memory": (
                    bool(data.pin_memory)
                    if data.pin_memory is not None
                    else bool(torch.cuda.is_available())
                ),
            }
        )

    head_type = ""
    if model_config is not None:
        head_type = str(model_config.head_type)
        effective.update(
            {
                "head_type": head_type,
                "embedding_dim": int(model_config.embedding_dim),
                "model_num_classes": (
                    int(model_config.num_classes)
                    if model_config.num_classes is not None
                    else int(dataset_info.num_classes)
                ),
            }
        )

    # ``scale`` / ``margin`` must reflect the model that was actually built,
    # not just the YAML values (which may be null and fall back to defaults).
    if model is not None:
        head_type = str(getattr(model, "head_type", head_type))
        scale = getattr(model, "scale", None)
        margin = getattr(model, "margin", None)
    elif model_config is not None:
        cfg_scale = getattr(model_config, "scale", None)
        cfg_margin = getattr(model_config, "margin", None)
        if head_type == "arcface":
            from models.heads import DEFAULT_MARGIN, DEFAULT_SCALE

            scale = DEFAULT_SCALE if cfg_scale is None else float(cfg_scale)
            margin = DEFAULT_MARGIN if cfg_margin is None else float(cfg_margin)
        elif head_type == "norm_softmax":
            from models.heads import DEFAULT_SCALE

            scale = DEFAULT_SCALE if cfg_scale is None else float(cfg_scale)
            margin = None
        else:
            scale = None
            margin = None
    else:
        scale = None
        margin = None
    effective["head_type"] = head_type
    effective["scale"] = None if scale is None else float(scale)
    effective["margin"] = None if margin is None else float(margin)
    return effective


def write_config_snapshot(
    output_dir: str | Path,
    config: Any,
    dataset_info: Any,
    *,
    root_source: str,
    resume: bool = False,
    checkpoint_epoch: int | None = None,
    device: str | torch.device | None = None,
    model: Any | None = None,
) -> Path:
    """Write the final effective config without silently replacing a snapshot.

    New runs use ``config_snapshot.json``; resume runs use
    ``config_snapshot_resume_epoch_XXXX.json`` so the original and the resume
    configuration remain distinguishable.  Writing identical content again is
    idempotent; different content is written to a numbered sibling so a resume
    is never blocked by an existing snapshot and history is not overwritten.
    """

    output_dir = Path(output_dir)
    base_path = output_dir / _snapshot_filename(resume, checkpoint_epoch)
    snapshot = {
        "format_version": 1,
        "resume": bool(resume),
        "checkpoint_epoch": None if checkpoint_epoch is None else int(checkpoint_epoch),
        "dataset_root_source": str(root_source),
        "config": _redact(_jsonable(config)),
        "effective": _effective_section(
            config, dataset_info, device, root_source, model=model
        ),
        "dataset": {
            "root": str(dataset_info.root),
            "manifest": (
                None if dataset_info.manifest is None else str(dataset_info.manifest)
            ),
            "dataset_type": dataset_info.dataset_type,
            "num_samples": int(dataset_info.num_samples),
            "num_classes": int(dataset_info.num_classes),
            "mapping_sha256": dataset_info.mapping_sha256,
            "image_size": int(getattr(dataset_info, "image_size", 0)),
            "num_channels": int(getattr(dataset_info, "num_channels", 0)),
        },
    }
    path = _select_snapshot_path(base_path, snapshot)
    _atomic_write_json(path, snapshot)
    return path
