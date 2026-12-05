"""Verification evaluation package (stage 2)."""

from .metrics import (
    DEFAULT_FOLDS,
    FoldSplit,
    ThresholdResult,
    accuracy_at_threshold,
    best_threshold,
    evaluate_scores,
    make_folds,
)
from .verification import (
    VerificationEvaluation,
    evaluate_bin,
    evaluate_set,
    extract_embeddings,
    load_model_from_checkpoint,
    pair_scores,
)

__all__ = [
    "DEFAULT_FOLDS",
    "FoldSplit",
    "ThresholdResult",
    "accuracy_at_threshold",
    "best_threshold",
    "evaluate_scores",
    "make_folds",
    "VerificationEvaluation",
    "evaluate_bin",
    "evaluate_set",
    "extract_embeddings",
    "load_model_from_checkpoint",
    "pair_scores",
]
