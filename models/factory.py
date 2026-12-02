"""Factory for the three classification heads (stage 2.2).

The factory only builds a head; it never instantiates a backbone, a loss, an
optimizer or a trainer. Keeping construction in one place guarantees that the
training script cannot silently mix up the three methods.

Usage::

    from models.factory import build_classification_head

    head = build_classification_head("arcface", num_classes=10_000)
    logits = head(features, labels)          # training
    logits = head(features)                  # inference, no margin
"""

from __future__ import annotations

from torch import nn

from .heads import DEFAULT_MARGIN, DEFAULT_SCALE, ArcFaceHead, NormSoftmaxHead, SoftmaxHead

__all__ = ["HEAD_TYPES", "build_classification_head"]

#: Accepted ``head_type`` values (lower-case, underscores).
HEAD_TYPES: tuple[str, ...] = ("softmax", "norm_softmax", "arcface")


def build_classification_head(
    head_type: str,
    num_classes: int,
    embedding_dim: int = 512,
    *,
    scale: float | None = None,
    margin: float | None = None,
) -> nn.Module:
    """Build one classification head by name.

    Parameters
    ----------
    head_type:
        ``"softmax"``, ``"norm_softmax"`` or ``"arcface"`` (case-insensitive).
    num_classes:
        Number of identities ``C``; must be >= 2.
    embedding_dim:
        Backbone output width, ``512`` by default.
    scale:
        Logit scale ``s`` for the cosine heads. ``None`` -> project default
        ``64``. **Not** accepted for ``"softmax"``.
    margin:
        Angular margin ``m`` in radians for ``"arcface"``. ``None`` -> project
        default ``0.5``. Accepts values such as ``0.3`` / ``0.7`` for ablation.
        **Not** accepted for ``"softmax"`` or ``"norm_softmax"``.

    Returns
    -------
    nn.Module
        ``SoftmaxHead``, ``NormSoftmaxHead`` or ``ArcFaceHead``.

    Raises
    ------
    TypeError, ValueError
        On an unknown ``head_type`` or parameters that do not belong to the
        selected head (e.g. asking for an ArcFace margin on plain softmax).
    """
    if not isinstance(head_type, str):
        raise TypeError(
            f"head_type must be a str, got {type(head_type).__name__}."
        )
    key = head_type.strip().lower()
    if key not in HEAD_TYPES:
        raise ValueError(
            f"Unknown head_type {head_type!r}; expected one of {HEAD_TYPES}."
        )

    if key == "softmax":
        if scale is not None:
            raise ValueError(
                "SoftmaxHead has no scale; drop the 'scale' argument "
                "(the baseline must stay a plain linear classifier)."
            )
        if margin is not None:
            raise ValueError(
                "SoftmaxHead has no margin; drop the 'margin' argument."
            )
        return SoftmaxHead(num_classes=num_classes, embedding_dim=embedding_dim)

    if key == "norm_softmax":
        if margin is not None:
            raise ValueError(
                "NormSoftmaxHead has no margin (m=0); drop the 'margin' argument. "
                "Use head_type='arcface' for a margin."
            )
        return NormSoftmaxHead(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            scale=DEFAULT_SCALE if scale is None else scale,
        )

    # key == "arcface"
    return ArcFaceHead(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        scale=DEFAULT_SCALE if scale is None else scale,
        margin=DEFAULT_MARGIN if margin is None else margin,
    )
