"""Verification metrics and 10-fold protocol (stage 2).

The six InsightFace ``.bin`` sets store 2 images per pair and a ``same`` flag.
Evaluation follows the standard protocol used by the LFW benchmark:

* split the ordered pair list into 10 contiguous folds (600 pairs for LFW);
* choose the decision threshold on the **training** folds only (max accuracy);
* apply that threshold to the held-out fold;
* report per-fold accuracy plus mean / standard deviation.

No test-fold label is used when choosing the threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = [
    "FoldSplit",
    "ThresholdResult",
    "accuracy_at_threshold",
    "best_threshold",
    "evaluate_scores",
    "make_folds",
]

DEFAULT_FOLDS = 10


@dataclass(frozen=True)
class FoldSplit:
    train: tuple[int, ...]
    test: tuple[int, ...]


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    accuracy: float
    num_pairs: int


def make_folds(num_pairs: int, k: int = DEFAULT_FOLDS) -> list[FoldSplit]:
    """Split an ordered pair list into ``k`` contiguous, non-overlapping folds.

    Contiguous folds mirror the official LFW ``pairs.txt`` layout (10 x 600).
    Every pair appears in exactly one test fold and in the other ``k - 1``
    training folds.
    """

    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    if num_pairs < k:
        raise ValueError(f"num_pairs={num_pairs} is smaller than k={k}")
    if num_pairs % k != 0:
        raise ValueError(
            f"num_pairs={num_pairs} is not divisible by k={k}; "
            "the bundled verification sets are (6000 or 7000 pairs)"
        )
    size = num_pairs // k
    folds: list[FoldSplit] = []
    for fold in range(k):
        test = tuple(range(fold * size, (fold + 1) * size))
        test_set = set(test)
        train = tuple(i for i in range(num_pairs) if i not in test_set)
        folds.append(FoldSplit(train=train, test=test))
    return folds


def accuracy_at_threshold(
    scores: Sequence[float], labels: Sequence[bool], threshold: float
) -> float:
    """Fraction of pairs classified correctly with ``same = score >= threshold``."""

    if len(scores) != len(labels):
        raise ValueError(
            f"scores/labels length mismatch: {len(scores)} vs {len(labels)}"
        )
    if not scores:
        raise ValueError("cannot score an empty pair list")
    correct = 0
    for score, label in zip(scores, labels):
        predicted = score >= threshold
        correct += int(predicted == bool(label))
    return correct / len(scores)


def best_threshold(
    scores: Sequence[float], labels: Sequence[bool]
) -> ThresholdResult:
    """Pick the threshold that maximises accuracy on the given pairs.

    Candidate thresholds are midpoints between consecutive unique scores, plus
    one below the minimum and one above the maximum.  Ties are resolved towards
    the candidate closest to 0 for determinism.

    Implemented as a sorted sweep (O(n log n)); a brute-force reference is kept
    in the tests to prove equivalence.
    """

    if len(scores) != len(labels):
        raise ValueError(
            f"scores/labels length mismatch: {len(scores)} vs {len(labels)}"
        )
    if not scores:
        raise ValueError("cannot choose a threshold from an empty pair list")

    values = np.asarray(scores, dtype=np.float64)
    flags = np.asarray(labels, dtype=bool)
    order = np.argsort(values, kind="mergesort")
    ordered_values = values[order]
    ordered_flags = flags[order]

    total = len(ordered_values)
    pos_total = int(ordered_flags.sum())
    neg_total = total - pos_total

    best: ThresholdResult | None = None

    def consider(threshold: float, correct: int) -> None:
        nonlocal best
        accuracy = correct / total
        result = ThresholdResult(threshold=threshold, accuracy=accuracy, num_pairs=total)
        if best is None or accuracy > best.accuracy:
            best = result
        elif accuracy == best.accuracy and abs(threshold) < abs(best.threshold):
            best = result

    # threshold below every score: everything predicted "same"
    consider(float(ordered_values[0] - 1e-6), pos_total)

    pos_below = 0
    neg_below = 0
    i = 0
    while i < total:
        j = i
        while j + 1 < total and ordered_values[j + 1] == ordered_values[i]:
            j += 1
        for k in range(i, j + 1):
            if ordered_flags[k]:
                pos_below += 1
            else:
                neg_below += 1
        if j + 1 < total:
            threshold = float((ordered_values[j] + ordered_values[j + 1]) / 2.0)
            correct = neg_below + (pos_total - pos_below)
            consider(threshold, correct)
        i = j + 1

    # threshold above every score: everything predicted "different"
    consider(float(ordered_values[-1] + 1e-6), neg_total)

    assert best is not None
    return best


def evaluate_scores(
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    k: int = DEFAULT_FOLDS,
) -> dict:
    """Run the 10-fold protocol and return per-fold and aggregate metrics."""

    folds = make_folds(len(scores), k)
    results = []
    for fold_index, fold in enumerate(folds):
        train_scores = [scores[i] for i in fold.train]
        train_labels = [labels[i] for i in fold.train]
        choice = best_threshold(train_scores, train_labels)

        test_scores = [scores[i] for i in fold.test]
        test_labels = [labels[i] for i in fold.test]
        accuracy = accuracy_at_threshold(test_scores, test_labels, choice.threshold)
        results.append(
            {
                "fold": fold_index,
                "threshold": choice.threshold,
                "train_accuracy": choice.accuracy,
                "accuracy": accuracy,
                "test_pairs": len(fold.test),
            }
        )

    accuracies = [row["accuracy"] for row in results]
    return {
        "k": k,
        "num_pairs": len(scores),
        "folds": results,
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "accuracy_min": float(np.min(accuracies)),
        "accuracy_max": float(np.max(accuracies)),
    }
