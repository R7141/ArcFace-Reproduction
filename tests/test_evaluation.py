"""Tests for the stage-2 verification evaluation (10-fold protocol)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from data_pipeline.preprocessing import build_transform
from data_pipeline.verification import VerificationSet
from evaluation import (
    accuracy_at_threshold,
    best_threshold,
    evaluate_bin,
    evaluate_scores,
    extract_embeddings,
    make_folds,
    pair_scores,
)
from tests.recordio_fixture import jpeg_bytes


class ColorEmbedding(torch.nn.Module):
    """Deterministic stub: mean colour padded to 512-D and L2 normalised."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def extract_features(self, images: torch.Tensor, normalize: bool = False):
        v = images.mean(dim=(2, 3))
        v = F.pad(v, (0, 509))
        return F.normalize(v, dim=1) if normalize else v


def make_set(colors: list[tuple[int, int, int]], flags: list[bool]) -> VerificationSet:
    images = tuple(jpeg_bytes(c) for c in colors)
    return VerificationSet(
        name="synthetic.bin",
        path=Path("synthetic.bin"),
        images=images,
        issame=tuple(flags),
    )


class FoldTest(unittest.TestCase):
    def test_folds_cover_all_pairs_without_overlap(self) -> None:
        folds = make_folds(6000, 10)
        self.assertEqual(len(folds), 10)
        seen = []
        for fold in folds:
            self.assertEqual(len(fold.test), 600)
            self.assertEqual(len(fold.train), 5400)
            self.assertFalse(set(fold.train) & set(fold.test))
            seen.extend(fold.test)
        self.assertEqual(sorted(seen), list(range(6000)))

    def test_bad_sizes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_folds(6001, 10)
        with self.assertRaises(ValueError):
            make_folds(5, 10)


class ThresholdTest(unittest.TestCase):
    def test_known_separable_scores(self) -> None:
        scores = [0.9, 0.8, 0.7, 0.1, 0.2, 0.3]
        labels = [True, True, True, False, False, False]
        choice = best_threshold(scores, labels)
        self.assertGreater(choice.threshold, 0.3)
        self.assertLess(choice.threshold, 0.7)
        self.assertEqual(choice.accuracy, 1.0)
        self.assertEqual(
            accuracy_at_threshold(scores, labels, choice.threshold), 1.0
        )

    def test_mismatched_lengths_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            best_threshold([0.1], [True, False])

    def test_empty_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            best_threshold([], [])

    def test_sweep_matches_brute_force(self) -> None:
        import random

        rng = random.Random(0)
        for _ in range(20):
            n = rng.randint(2, 40)
            scores = [round(rng.uniform(-1, 1), 2) for _ in range(n)]
            labels = [rng.random() < 0.5 for _ in range(n)]

            fast = best_threshold(scores, labels)

            unique = sorted(set(scores))
            candidates = [unique[0] - 1e-6]
            candidates += [(unique[i] + unique[i + 1]) / 2 for i in range(len(unique) - 1)]
            candidates.append(unique[-1] + 1e-6)
            best = None
            for th in candidates:
                acc = accuracy_at_threshold(scores, labels, th)
                if best is None or acc > best[1]:
                    best = (th, acc)
                elif acc == best[1] and abs(th) < abs(best[0]):
                    best = (th, acc)

            self.assertAlmostEqual(fast.accuracy, best[1], places=12)
            if fast.accuracy < 1.0:
                self.assertAlmostEqual(
                    accuracy_at_threshold(scores, labels, fast.threshold),
                    fast.accuracy,
                    places=12,
                )


class TenFoldTest(unittest.TestCase):
    def _scores(self) -> tuple[list[float], list[bool]]:
        scores: list[float] = []
        labels: list[bool] = []
        for i in range(20):
            if i % 2 == 0:
                scores.append(0.9)
                labels.append(True)
            else:
                scores.append(0.1)
                labels.append(False)
        return scores, labels

    def test_perfect_separation(self) -> None:
        scores, labels = self._scores()
        result = evaluate_scores(scores, labels)
        self.assertEqual(result["k"], 10)
        self.assertAlmostEqual(result["accuracy_mean"], 1.0)
        self.assertAlmostEqual(result["accuracy_std"], 0.0)
        self.assertEqual(len(result["folds"]), 10)

    def test_threshold_uses_train_folds_only(self) -> None:
        scores, labels = self._scores()
        result = evaluate_scores(scores, labels)
        folds = make_folds(len(scores), 10)

        for row, fold in zip(result["folds"], folds):
            train_scores = [scores[i] for i in fold.train]
            train_labels = [labels[i] for i in fold.train]
            expected = best_threshold(train_scores, train_labels)
            self.assertAlmostEqual(row["threshold"], expected.threshold)
            self.assertNotIn(fold.test[0], fold.train)

    def test_inverting_test_labels_does_not_change_threshold(self) -> None:
        scores, labels = self._scores()
        baseline = evaluate_scores(scores, labels)

        flipped = list(labels)
        fold = make_folds(len(scores), 10)[3]
        for i in fold.test:
            flipped[i] = not flipped[i]

        changed = evaluate_scores(scores, flipped)
        self.assertAlmostEqual(
            baseline["folds"][3]["threshold"], changed["folds"][3]["threshold"]
        )
        self.assertLess(changed["folds"][3]["accuracy"], 1.0)


class EmbeddingTest(unittest.TestCase):
    def setUp(self) -> None:
        colors = []
        flags = []
        for i in range(20):
            if i % 2 == 0:
                colors.extend([(255, 0, 0), (255, 0, 0)])
                flags.append(True)
            else:
                colors.extend([(0, 255, 0), (0, 0, 255)])
                flags.append(False)
        self.vset = make_set(colors, flags)
        self.model = ColorEmbedding()

    def test_embeddings_are_normalised(self) -> None:
        embeddings = extract_embeddings(
            self.model, self.vset, batch_size=7, device="cpu"
        )
        self.assertEqual(tuple(embeddings.shape), (40, 512))
        self.assertTrue(torch.isfinite(embeddings).all())
        norms = embeddings.norm(dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

    def test_pair_scores_match_manual_dot(self) -> None:
        embeddings = extract_embeddings(self.model, self.vset, batch_size=8, device="cpu")
        scores = pair_scores(embeddings)
        manual = (embeddings[0::2] * embeddings[1::2]).sum(dim=1).numpy()
        self.assertTrue((abs(scores - manual) < 1e-6).all())
        self.assertAlmostEqual(float(scores[0]), 1.0, places=3)

    def test_unnormalised_embeddings_are_rejected(self) -> None:
        bad = torch.randn(4, 512)
        with self.assertRaises(ValueError):
            pair_scores(bad)

    def test_known_accuracy_is_one(self) -> None:
        from evaluation import evaluate_set

        evaluation = evaluate_set(self.model, self.vset, batch_size=8, device="cpu")
        self.assertEqual(evaluation.num_pairs, 20)
        self.assertAlmostEqual(evaluation.mean_accuracy, 1.0)
        self.assertAlmostEqual(evaluation.std_accuracy, 0.0)

    def test_evaluate_bin_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.bin"
            import pickle

            with path.open("wb") as handle:
                pickle.dump((list(self.vset.images), list(self.vset.issame)), handle)
            evaluation = evaluate_bin(
                self.model, path, batch_size=8, device="cpu"
            )
        self.assertEqual(evaluation.name, "synthetic.bin")
        self.assertAlmostEqual(evaluation.mean_accuracy, 1.0)


class DeviceToleranceTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cpu_cuda_embeddings_agree(self) -> None:
        from models import FaceRecognitionModel

        torch.manual_seed(0)
        model = FaceRecognitionModel(num_classes=10, head_type="arcface")
        colors = [(120, 30, 200), (10, 200, 90), (200, 200, 200), (5, 5, 5)]
        flags = [True, False]
        vset = make_set(colors, flags)

        transform = build_transform()
        cpu = model.to("cpu")
        emb_cpu = extract_embeddings(cpu, vset, batch_size=4, device="cpu", transform=transform)
        emb_cuda = extract_embeddings(
            model.to("cuda"), vset, batch_size=4, device="cuda", transform=transform
        )
        self.assertLess(float((emb_cpu - emb_cuda.cpu()).abs().max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
