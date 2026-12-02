"""Unit tests for the three classification heads (stage 2.2).

Run from the repository root with::

    python -m unittest discover -s tests -t . -v

Only ``unittest`` and PyTorch are used; no dataset or pretrained weight is
touched.
"""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F
from torch import nn

from models.heads import (
    DEFAULT_MARGIN,
    DEFAULT_SCALE,
    ArcFaceHead,
    NormSoftmaxHead,
    SoftmaxHead,
)

EMBEDDING_DIM = 512
NUM_CLASSES = 10


def _features(batch_size: int = 4, dim: int = EMBEDDING_DIM, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch_size, dim, generator=generator)


def _labels(batch_size: int = 4) -> torch.Tensor:
    return torch.arange(batch_size, dtype=torch.long) % NUM_CLASSES


def _cosine(features: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Reference cosine matrix, same eps convention as the heads."""
    return F.normalize(features, p=2, dim=1, eps=1e-12) @ F.normalize(
        weight, p=2, dim=0, eps=1e-12
    )


def _axis_center_head(**kwargs) -> ArcFaceHead:
    """ArcFace head whose class-0 centre is exactly ``e_0``."""
    head = ArcFaceHead(num_classes=NUM_CLASSES, **kwargs)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[0, 0] = 1.0
    return head


def _unit_vector(angle: float, dim: int = EMBEDDING_DIM) -> torch.Tensor:
    """``[cos(angle), sin(angle), 0, ...]`` — unit norm up to float rounding."""
    x = torch.zeros(1, dim)
    x[0, 0] = math.cos(angle)
    x[0, 1] = math.sin(angle)
    return x


class SoftmaxHeadTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.head = SoftmaxHead(num_classes=NUM_CLASSES)

    def test_output_shape(self) -> None:
        logits = self.head(_features(batch_size=4))
        self.assertEqual(tuple(logits.shape), (4, NUM_CLASSES))

    def test_is_plain_linear_with_bias(self) -> None:
        self.assertIsInstance(self.head.fc, nn.Linear)
        self.assertIsNotNone(self.head.fc.bias)
        self.assertEqual(self.head.fc.in_features, EMBEDDING_DIM)
        self.assertEqual(self.head.fc.out_features, NUM_CLASSES)

    def test_matches_manual_linear_formula(self) -> None:
        x = _features()
        expected = F.linear(x, self.head.fc.weight, self.head.fc.bias)
        self.assertTrue(torch.allclose(self.head(x), expected, atol=0, rtol=0))

    def test_no_feature_normalisation(self) -> None:
        """A plain linear layer scales linearly; a cosine head would not."""
        x = _features()
        bias = self.head.fc.bias
        lhs = self.head(10.0 * x)
        rhs = 10.0 * self.head(x) - 9.0 * bias
        self.assertTrue(torch.allclose(lhs, rhs, atol=1e-4, rtol=1e-4))

    def test_has_no_scale_or_margin(self) -> None:
        self.assertFalse(hasattr(self.head, "scale"))
        self.assertFalse(hasattr(self.head, "margin"))

    def test_ignores_labels(self) -> None:
        x = _features()
        labels = _labels()
        self.assertTrue(torch.equal(self.head(x), self.head(x, labels)))

    def test_backward(self) -> None:
        x = _features().requires_grad_(True)
        self.head(x).pow(2).mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(self.head.fc.weight.grad)
        self.assertIsNotNone(self.head.fc.bias.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())


class NormSoftmaxHeadTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.head = NormSoftmaxHead(num_classes=NUM_CLASSES)

    def test_output_shape(self) -> None:
        logits = self.head(_features(batch_size=3))
        self.assertEqual(tuple(logits.shape), (3, NUM_CLASSES))

    def test_no_bias_and_weight_layout(self) -> None:
        self.assertFalse(hasattr(self.head, "bias"))
        self.assertEqual(tuple(self.head.weight.shape), (EMBEDDING_DIM, NUM_CLASSES))

    def test_default_scale_is_64(self) -> None:
        self.assertEqual(DEFAULT_SCALE, 64.0)
        self.assertEqual(self.head.scale, 64.0)

    def test_has_no_margin(self) -> None:
        self.assertFalse(hasattr(self.head, "margin"))

    def test_feature_normalisation(self) -> None:
        """Cosine logits are invariant to positive rescaling of the input."""
        x = _features()
        self.assertTrue(
            torch.allclose(self.head(x), self.head(3.7 * x), atol=1e-5, rtol=1e-5)
        )

    def test_matches_manual_cosine_formula(self) -> None:
        x = _features()
        expected = _cosine(x, self.head.weight) * self.head.scale
        self.assertTrue(torch.allclose(self.head(x), expected, atol=1e-6, rtol=1e-6))

    def test_weight_normalisation(self) -> None:
        """Weights are normalised inside ``forward``, not stored as unit vectors."""
        x = _features()
        expected = _cosine(x, self.head.weight) * self.head.scale
        self.assertTrue(torch.allclose(self.head(x), expected, atol=1e-6, rtol=1e-6))

        raw_norms = self.head.weight.norm(p=2, dim=0)
        self.assertFalse(
            torch.allclose(raw_norms, torch.ones_like(raw_norms), atol=1e-3),
            "raw weights should stay unnormalised; normalisation happens in forward",
        )

    def test_ignores_labels(self) -> None:
        x = _features()
        self.assertTrue(torch.equal(self.head(x), self.head(x, _labels())))

    def test_scale_is_applied_once(self) -> None:
        x = _features()
        cosine = _cosine(x, self.head.weight)
        self.assertFalse(torch.allclose(self.head(x), cosine, atol=1e-3))

    def test_backward(self) -> None:
        x = _features().requires_grad_(True)
        self.head(x).pow(2).mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(self.head.weight.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertTrue(torch.isfinite(self.head.weight.grad).all().item())


class ArcFaceHeadTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.head = ArcFaceHead(num_classes=NUM_CLASSES)

    def test_output_shape_with_labels(self) -> None:
        logits = self.head(_features(batch_size=4), _labels(batch_size=4))
        self.assertEqual(tuple(logits.shape), (4, NUM_CLASSES))

    def test_default_scale_and_margin(self) -> None:
        self.assertEqual(DEFAULT_SCALE, 64.0)
        self.assertEqual(DEFAULT_MARGIN, 0.5)
        self.assertEqual(self.head.scale, 64.0)
        self.assertEqual(self.head.margin, 0.5)
        self.assertAlmostEqual(self.head.cos_m, math.cos(0.5), places=12)
        self.assertAlmostEqual(self.head.sin_m, math.sin(0.5), places=12)

    def test_target_logit_has_margin(self) -> None:
        x = _features()
        y = _labels()
        cosine = _cosine(x, self.head.weight)
        cos_y = cosine.gather(1, y.view(-1, 1)).squeeze(1)
        self.assertTrue(torch.all(cos_y >= -self.head.cos_m))  # in-range guard

        phi = cos_y * self.head.cos_m - torch.sqrt(1 - cos_y**2) * self.head.sin_m
        expected = cosine.clone()
        expected[torch.arange(x.size(0)), y] = phi
        expected = expected * self.head.scale

        logits = self.head(x, y)
        self.assertTrue(torch.allclose(logits, expected, atol=1e-6, rtol=1e-6))

        no_margin = self.head.scale * cos_y
        self.assertFalse(torch.allclose(logits.gather(1, y.view(-1, 1)).squeeze(1), no_margin))

    def test_non_target_logits_are_unchanged(self) -> None:
        x = _features()
        y = _labels()
        cosine = _cosine(x, self.head.weight) * self.head.scale
        logits = self.head(x, y)

        mask = torch.ones_like(logits, dtype=torch.bool)
        mask[torch.arange(x.size(0)), y] = False
        self.assertTrue(torch.allclose(logits[mask], cosine[mask], atol=1e-6, rtol=1e-6))

    def test_inference_without_labels(self) -> None:
        x = _features()
        expected = _cosine(x, self.head.weight) * self.head.scale
        logits = self.head(x)
        self.assertEqual(tuple(logits.shape), (x.size(0), NUM_CLASSES))
        self.assertTrue(torch.allclose(logits, expected, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_rejects_float_labels(self) -> None:
        x = _features()
        with self.assertRaisesRegex(TypeError, "torch.long"):
            self.head(x, _labels().float())

    def test_rejects_2d_labels(self) -> None:
        x = _features()
        with self.assertRaisesRegex(ValueError, "1-D"):
            self.head(x, _labels().view(-1, 1))

    def test_rejects_label_count_mismatch(self) -> None:
        x = _features(batch_size=4)
        with self.assertRaisesRegex(ValueError, "expected 4 labels"):
            self.head(x, _labels(batch_size=3))

    def test_rejects_out_of_range_labels(self) -> None:
        x = _features()
        with self.assertRaisesRegex(ValueError, r"in \[0, 10\)"):
            self.head(x, torch.tensor([0, 1, 2, NUM_CLASSES], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, r"in \[0, 10\)"):
            self.head(x, torch.tensor([0, 1, 2, -1], dtype=torch.long))

    def test_matches_analytic_value_at_moderate_angle(self) -> None:
        """theta = 0.1 rad: well-conditioned, so compare with an error bound."""
        head = _axis_center_head()
        theta = 0.1
        logits = head(_unit_vector(theta), torch.tensor([0], dtype=torch.long))

        expected = head.scale * math.cos(theta + head.margin)
        # Error bound: float32 normalisation perturbs cos by ~1e-7; arccos
        # amplifies it by 1/sin(theta) ~= 10, so |d theta| <~ 1e-5 and
        # s * |d theta| <~ 1e-3.
        self.assertAlmostEqual(logits[0, 0].item(), expected, delta=1e-3)
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_margin_applied_just_before_critical_angle(self) -> None:
        """theta + m < pi (by 0.05 rad): the margin must be applied."""
        head = _axis_center_head()
        theta = math.pi - head.margin - 0.05
        logits = head(_unit_vector(theta), torch.tensor([0], dtype=torch.long))

        expected = head.scale * math.cos(theta + head.margin)
        self.assertAlmostEqual(logits[0, 0].item(), expected, delta=1e-3)
        self.assertFalse(
            math.isclose(
                logits[0, 0].item(),
                head.scale * math.cos(theta),
                abs_tol=1e-2,
            ),
            "target logit must include the margin on this side",
        )

    def test_margin_skipped_just_after_critical_angle(self) -> None:
        """theta + m > pi (by 0.05 rad): the raw cosine must be kept."""
        head = _axis_center_head()
        theta = math.pi - head.margin + 0.05
        logits = head(_unit_vector(theta), torch.tensor([0], dtype=torch.long))

        expected = head.scale * math.cos(theta)
        self.assertAlmostEqual(logits[0, 0].item(), expected, delta=1e-3)
        with_margin = head.scale * math.cos(theta + head.margin)
        self.assertGreater(abs(logits[0, 0].item() - with_margin), 1.0)

    def test_parallel_features_stay_finite(self) -> None:
        """theta == 0: sqrt(1-c^2) is ill-conditioned; assert safety only."""
        head = _axis_center_head()
        logits = head(_unit_vector(0.0), torch.tensor([0], dtype=torch.long))
        self.assertTrue(torch.isfinite(logits).all().item())
        self.assertLessEqual(logits[0, 0].item(), head.scale + 1e-3)
        self.assertGreater(logits[0, 0].item(), 0.0)

    def test_antiparallel_returns_raw_cosine_not_clamped(self) -> None:
        """Guard branch: theta == pi must return the unclamped cosine."""
        head = _axis_center_head()
        x = _unit_vector(math.pi)
        labels = torch.tensor([0], dtype=torch.long)

        with torch.no_grad():
            raw = head(x)[0, 0].item()  # inference path == s * cos(theta)
            trained = head(x, labels)[0, 0].item()

        self.assertTrue(math.isfinite(trained))
        self.assertEqual(trained, raw)
        self.assertAlmostEqual(trained, -head.scale, places=5)
        # The clamp used by sqrt() would yield -s*(1 - 1e-7); that must not be
        # the value returned by the guard branch.
        clamped = head.scale * (-1.0 + 1e-7)
        self.assertGreater(abs(trained - clamped), 1e-6)

    def test_guard_branch_still_receives_gradient(self) -> None:
        """theta + m > pi must not be cut off by the cosine clamp."""
        head = _axis_center_head()
        # cos(pi - 1e-4) rounds to -1.0 in float32, so the clamp is active,
        # but the geometric derivative d(cos)/d(x) is still ~sin(theta) = 1e-4.
        x = _unit_vector(math.pi - 1e-4).requires_grad_(True)
        target = head(x, torch.tensor([0], dtype=torch.long))[0, 0]
        target.backward()

        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_guard_branch_returns_raw_cosine_near_pi(self) -> None:
        """Just outside the critical angle the logit is exactly s*cos(theta)."""
        head = _axis_center_head()
        theta = math.pi - 1e-4
        x = _unit_vector(theta)
        labels = torch.tensor([0], dtype=torch.long)

        with torch.no_grad():
            raw = head(x)[0, 0].item()
            trained = head(x, labels)[0, 0].item()

        self.assertEqual(trained, raw)
        self.assertLess(trained, head.scale * -math.cos(head.margin))

    def test_logits_are_bounded_by_scale_at_boundaries(self) -> None:
        head = _axis_center_head()
        thetas = (
            0.0,
            1.0,
            math.pi - head.margin - 0.05,
            math.pi - head.margin + 0.05,
            math.pi,
        )
        for theta in thetas:
            logits = head(_unit_vector(theta), torch.tensor([0], dtype=torch.long))
            self.assertLessEqual(logits.abs().max().item(), head.scale + 1e-3)

    def test_non_target_columns_unchanged_at_boundaries(self) -> None:
        head = _axis_center_head()
        for theta in (0.0, math.pi / 2, math.pi):
            x = _unit_vector(theta)
            reference = _cosine(x, head.weight) * head.scale
            logits = head(x, torch.tensor([0], dtype=torch.long))
            self.assertAlmostEqual(
                logits[0, 1].item(), reference[0, 1].item(), delta=1e-5
            )

    def test_gradients_are_finite_at_boundaries(self) -> None:
        head = _axis_center_head()
        for theta in (0.0, math.pi):
            x = _unit_vector(theta).requires_grad_(True)
            head.zero_grad(set_to_none=True)
            loss = head(x, torch.tensor([0], dtype=torch.long)).pow(2).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(x.grad).all().item())
            self.assertTrue(torch.isfinite(head.weight.grad).all().item())

    def test_zero_features_are_finite(self) -> None:
        x = torch.zeros(2, EMBEDDING_DIM)
        logits = self.head(x, torch.tensor([0, 1], dtype=torch.long))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_margin_zero_matches_norm_softmax(self) -> None:
        """m=0 must equal Norm-Softmax exactly, boundaries included."""
        arc = _axis_center_head(margin=0.0)
        norm = NormSoftmaxHead(num_classes=NUM_CLASSES, scale=DEFAULT_SCALE)
        with torch.no_grad():
            norm.weight.copy_(arc.weight)

        cases = {
            "random": _features(),
            "parallel": _unit_vector(0.0),
            "antiparallel": _unit_vector(math.pi),
            "zero": torch.zeros(2, EMBEDDING_DIM),
        }
        for name, x in cases.items():
            with self.subTest(input=name):
                labels = torch.zeros(x.size(0), dtype=torch.long)
                self.assertTrue(
                    torch.allclose(arc(x, labels), norm(x), atol=1e-6, rtol=1e-6)
                )

    def test_backward_reaches_features_and_weights(self) -> None:
        x = _features().requires_grad_(True)
        y = _labels()
        self.head(x, y).pow(2).mean().backward()

        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

        self.assertIsNotNone(self.head.weight.grad)
        self.assertTrue(torch.isfinite(self.head.weight.grad).all().item())
        self.assertGreater(self.head.weight.grad.abs().sum().item(), 0.0)

    def test_no_inplace_mutation_of_arguments(self) -> None:
        x = _features()
        y = _labels()
        x_copy = x.clone()
        y_copy = y.clone()
        self.head(x, y)
        self.assertTrue(torch.equal(x, x_copy))
        self.assertTrue(torch.equal(y, y_copy))


class HeadInputValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.head = ArcFaceHead(num_classes=NUM_CLASSES)

    def test_rejects_wrong_feature_dim(self) -> None:
        with self.assertRaisesRegex(ValueError, "512 feature dimensions"):
            self.head(torch.randn(2, 256), torch.zeros(2, dtype=torch.long))

    def test_rejects_wrong_rank(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\[B, 512\]"):
            self.head(torch.randn(2, 4, 512), torch.zeros(2, dtype=torch.long))

    def test_rejects_empty_batch(self) -> None:
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.head(torch.empty(0, EMBEDDING_DIM), torch.empty(0, dtype=torch.long))

    def test_rejects_float64_features(self) -> None:
        with self.assertRaisesRegex(TypeError, "dtype"):
            self.head(
                torch.randn(2, EMBEDDING_DIM, dtype=torch.float64),
                torch.zeros(2, dtype=torch.long),
            )

    def test_softmax_rejects_float64_features(self) -> None:
        head = SoftmaxHead(num_classes=NUM_CLASSES)
        with self.assertRaisesRegex(TypeError, "dtype"):
            head(torch.randn(2, EMBEDDING_DIM, dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
