"""Inference-layer errors (Stage C3)."""

from __future__ import annotations

__all__ = [
    "InferenceError",
    "CheckpointLoadError",
    "ModelContractError",
    "DeviceUnavailableError",
    "EmbeddingValidationError",
]


class InferenceError(RuntimeError):
    """Base class for face-recognition inference failures."""


class CheckpointLoadError(InferenceError):
    """The checkpoint is missing, unreadable or cannot be loaded."""


class ModelContractError(InferenceError):
    """The checkpoint metadata does not satisfy the inference contract."""


class DeviceUnavailableError(InferenceError):
    """The requested torch device is unavailable or unsupported."""


class EmbeddingValidationError(InferenceError):
    """The model returned a malformed or non-unit-norm embedding."""
