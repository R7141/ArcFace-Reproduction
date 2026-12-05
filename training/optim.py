"""Optimizer and learning-rate scheduler construction (stage 3.2.2).

Both builders consume the frozen :class:`training.config.TrainingConfig` so no
hyper-parameter is hard-coded in the training loop.  The optimizer is checked
against the model's trainable parameters: silently dropping a parameter group
would make the resume/checkpoint state ambiguous.
"""

from __future__ import annotations

import math

from torch import nn
from torch.optim import AdamW, Optimizer, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LRScheduler,
    MultiStepLR,
    StepLR,
)

from .config import TrainingConfig

__all__ = [
    "WarmupController",
    "build_scheduler",
    "build_optimizer",
    "build_warmup",
    "trainable_parameters",
]

def trainable_parameters(model: nn.Module) -> list:
    """Return every parameter that requires gradients, in module order."""

    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _assert_optimizer_covers_model(model: nn.Module, optimizer: Optimizer) -> None:
    expected = {id(parameter) for parameter in trainable_parameters(model)}
    actual = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise RuntimeError(
            "optimizer parameter coverage mismatch: "
            f"missing={len(missing)} extra={len(extra)}; "
            "refusing to train a partially optimised model"
        )


def build_optimizer(model: nn.Module, config: TrainingConfig) -> Optimizer:
    """Build SGD or AdamW over **all** trainable model parameters."""

    parameters = trainable_parameters(model)
    if not parameters:
        raise ValueError("model has no trainable parameters")

    name = config.optimizer.lower()
    if name == "sgd":
        optimizer: Optimizer = SGD(
            parameters,
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    elif name == "adamw":
        optimizer = AdamW(
            parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    else:  # pragma: no cover - TrainingConfig normally validates this
        raise ValueError(f"unknown optimizer {config.optimizer!r}")

    _assert_optimizer_covers_model(model, optimizer)
    return optimizer


def build_scheduler(
    optimizer: Optimizer, config: TrainingConfig
) -> LRScheduler:
    """Build the configured scheduler and bind it to ``optimizer``."""

    name = config.scheduler.lower()
    if name == "step":
        return StepLR(
            optimizer,
            step_size=config.step_size,
            gamma=config.gamma,
        )
    if name == "multistep":
        return MultiStepLR(
            optimizer,
            milestones=list(config.milestones),
            gamma=config.gamma,
        )
    if name == "cosine":
        t_max = config.t_max if config.t_max is not None else config.epochs
        return CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=config.eta_min,
        )
    raise ValueError(f"unknown scheduler {config.scheduler!r}")


class WarmupController:
    """Linear LR warm-up that overrides the base scheduler until finished.

    While active, the optimizer learning rate is recomputed before every step::

        lr(i) = base_lr * (start + (1 - start) * min(i, total) / total)

    ``i`` is the zero-based global step.  When ``i >= total`` the controller is
    finished and the base scheduler (stepped once per epoch by the trainer)
    takes over again.  The controller is a plain object, not an ``LRScheduler``,
    so the existing epoch-level scheduler semantics stay untouched when
    ``warmup="none"``.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        total_steps: int,
        start_factor: float,
        mode: str,
    ) -> None:
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        if not 0.0 < start_factor <= 1.0:
            raise ValueError(
                f"start_factor must be in (0, 1], got {start_factor}"
            )
        if mode not in ("steps", "epochs"):
            raise ValueError(f"unknown warmup mode {mode!r}")
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.start_factor = float(start_factor)
        self.mode = mode
        self.step_count = 0
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]

    # -- state -------------------------------------------------------------
    @property
    def finished(self) -> bool:
        return self.step_count >= self.total_steps

    def factor(self, step_index: int) -> float:
        progress = min(max(step_index, 0), self.total_steps) / self.total_steps
        return self.start_factor + (1.0 - self.start_factor) * progress

    def apply(self, step_index: int) -> None:
        """Set the optimizer LR for the zero-based global step ``step_index``."""

        if self.finished:
            return
        factor = self.factor(step_index)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor

    def advance(self) -> None:
        self.step_count += 1
        if self.step_count >= self.total_steps:
            # Land exactly on the target LR so the cosine scheduler starts from
            # the configured base instead of the last ramp sample.
            for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                group["lr"] = base_lr

    def load_state_dict(self, state: dict) -> None:
        parsed = self._validate_state_dict(state)
        self.step_count = parsed["step_count"]
        self.base_lrs = parsed["base_lrs"]

    def validate_state_dict(
        self,
        state: dict,
        *,
        base_lrs_reference: list[float] | None = None,
    ) -> None:
        """Validate a serialized warm-up state without mutating the controller."""

        self._validate_state_dict(state, base_lrs_reference=base_lrs_reference)

    def _validate_state_dict(
        self,
        state: dict,
        *,
        base_lrs_reference: list[float] | None = None,
    ) -> dict:
        if not isinstance(state, dict):
            raise ValueError(
                f"warmup state must be a dict, got {type(state).__name__}"
            )
        required = {
            "mode",
            "total_steps",
            "step_count",
            "start_factor",
            "base_lrs",
        }
        missing = sorted(required - set(state))
        if missing:
            raise ValueError(f"warmup state is missing field(s): {missing}")

        saved_mode = state["mode"]
        saved_total = state["total_steps"]
        if not isinstance(saved_mode, str):
            raise ValueError(f"warmup state mode must be a string, got {saved_mode!r}")
        if (
            isinstance(saved_total, bool)
            or not isinstance(saved_total, int)
            or saved_total < 1
        ):
            raise ValueError(
                f"warmup state total_steps must be a positive integer, "
                f"got {saved_total!r}"
            )
        if saved_mode != self.mode or saved_total != self.total_steps:
            raise ValueError(
                "checkpoint warmup state does not match the current schedule: "
                f"mode {saved_mode!r} vs {self.mode!r}, "
                f"total {saved_total!r} vs {self.total_steps}"
            )

        saved_start = state["start_factor"]
        if isinstance(saved_start, bool) or not isinstance(saved_start, (int, float)):
            raise ValueError(
                f"warmup state start_factor must be numeric, got {saved_start!r}"
            )
        saved_start = float(saved_start)
        if not 0.0 < saved_start <= 1.0 or abs(saved_start - self.start_factor) > 1e-12:
            raise ValueError(
                "checkpoint warmup state start_factor "
                f"{saved_start!r} does not match current {self.start_factor!r}"
            )

        saved_step = state["step_count"]
        if isinstance(saved_step, bool) or not isinstance(saved_step, int):
            raise ValueError(
                f"warmup state step_count must be an integer, got {saved_step!r}"
            )
        if not 0 <= saved_step <= self.total_steps:
            raise ValueError(
                "warmup state step_count must be in "
                f"[0, {self.total_steps}], got {saved_step}"
            )

        saved_base_lrs = state["base_lrs"]
        if not isinstance(saved_base_lrs, (list, tuple)) or len(saved_base_lrs) != len(
            self.optimizer.param_groups
        ):
            raise ValueError(
                "checkpoint warmup base_lrs size mismatch: "
                f"{len(saved_base_lrs) if isinstance(saved_base_lrs, (list, tuple)) else 'invalid'} "
                f"vs {len(self.optimizer.param_groups)}"
            )
        base_lrs: list[float] = []
        for index, value in enumerate(saved_base_lrs):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"warmup state base_lrs[{index}] must be numeric, got {value!r}"
                )
            value = float(value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"warmup state base_lrs[{index}] must be finite and positive, "
                    f"got {value!r}"
                )
            base_lrs.append(value)

        if base_lrs_reference is not None:
            if len(base_lrs_reference) != len(base_lrs):
                raise ValueError(
                    "warmup base_lrs reference size mismatch: "
                    f"{len(base_lrs_reference)} vs {len(base_lrs)}"
                )
            for index, (saved, expected) in enumerate(
                zip(base_lrs, base_lrs_reference)
            ):
                if not math.isclose(
                    saved, float(expected), rel_tol=0.0, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"warmup state base_lrs[{index}]={saved!r} does not "
                        f"match checkpoint LR state {float(expected)!r}"
                    )

        return {"step_count": saved_step, "base_lrs": base_lrs}

    def state_dict(self) -> dict:
        return {
            "mode": self.mode,
            "total_steps": self.total_steps,
            "step_count": self.step_count,
            "start_factor": self.start_factor,
            "base_lrs": list(self.base_lrs),
        }


def build_warmup(
    optimizer: Optimizer,
    config: TrainingConfig,
    *,
    steps_per_epoch: int | None = None,
) -> WarmupController | None:
    """Create the warm-up controller for ``config.warmup`` (``None`` if off)."""

    mode = config.warmup
    if mode == "none":
        return None
    if mode == "steps":
        total = int(config.warmup_steps)
    elif mode == "epochs":
        if not steps_per_epoch or steps_per_epoch < 1:
            raise ValueError(
                "warmup='epochs' requires a dataloader with a positive length"
            )
        total = max(1, int(round(config.warmup_epochs * steps_per_epoch)))
    else:  # pragma: no cover - config validation already rejects this
        raise ValueError(f"unknown warmup mode {mode!r}")

    return WarmupController(
        optimizer,
        total_steps=total,
        start_factor=config.warmup_start_factor,
        mode=mode,
    )
