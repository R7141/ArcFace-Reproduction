"""Compatibility checks shared by verification and search (Stage C4)."""

from __future__ import annotations

from typing import Any

from .exceptions import CompatibilityError
from .similarity import EMBEDDING_DIM

__all__ = ["check_meta_pair", "feature_compat_reason"]


def _meta_value(meta: Any, name: str) -> Any:
    return getattr(meta, name, None)


def check_meta_pair(meta_a: Any, meta_b: Any) -> None:
    """Require two recognition results to come from the same model/extractor."""

    for label, meta in (("image_a", meta_a), ("image_b", meta_b)):
        embedding_dim = _meta_value(meta, "embedding_dim")
        if embedding_dim != EMBEDDING_DIM:
            raise CompatibilityError(
                f"{label} embedding_dim must be {EMBEDDING_DIM}, got {embedding_dim!r}"
            )
        normalization = _meta_value(meta, "normalization")
        if normalization != "l2":
            raise CompatibilityError(
                f"{label} normalization must be 'l2', got {normalization!r}"
            )

    checks = (
        ("checkpoint_sha256", "sha256"),
        ("checkpoint_format_version", "format_version"),
        ("extractor_version", "extractor_version"),
    )
    for label, attribute in checks:
        value_a = _meta_value(meta_a, attribute)
        value_b = _meta_value(meta_b, attribute)
        if value_a != value_b:
            raise CompatibilityError(
                f"{label} mismatch: image_a={value_a!r}, image_b={value_b!r}"
            )


def feature_compat_reason(feature: Any, meta: Any) -> str | None:
    """Return a human-readable incompatibility reason, or ``None`` if compatible."""

    checks = (
        ("embedding_dim", _meta_value(feature, "embedding_dim"), EMBEDDING_DIM),
        ("normalization", _meta_value(feature, "normalization"), "l2"),
        (
            "checkpoint_sha256",
            _meta_value(feature, "checkpoint_sha256"),
            _meta_value(meta, "sha256"),
        ),
        (
            "checkpoint_format_version",
            _meta_value(feature, "checkpoint_format_version"),
            _meta_value(meta, "format_version"),
        ),
        (
            "extractor_version",
            _meta_value(feature, "extractor_version"),
            _meta_value(meta, "extractor_version"),
        ),
    )
    for name, actual, expected in checks:
        if actual != expected:
            return f"{name} mismatch: {actual!r} != {expected!r}"
    return None
