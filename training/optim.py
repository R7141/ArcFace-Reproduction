"""Optimizer and learning-rate scheduler construction (stage 3.2.2).

Both builders consume the frozen :class:`training.config.TrainingConfig` so no
hyper-parameter is hard-coded in the training loop.  The optimizer is checked
against the model's trainable parameters: silently dropping a parameter group
would make the resume/checkpoint state ambiguous.
"""

from __future__ import annotations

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
    "build_optimizer",
    "build_scheduler",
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
