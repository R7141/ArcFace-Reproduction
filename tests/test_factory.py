"""Unit tests for ``models.factory.build_classification_head`` (stage 2.2)."""

from __future__ import annotations

import math
import unittest

import torch
from torch import nn

from models.factory import HEAD_TYPES, build_classification_head
from models.heads import ArcFaceHead, NormSoftmaxHead, SoftmaxHead

NUM_CLASSES = 10
EMBEDDING_DIM = 512


class BuildClassificationHeadTest(unittest.TestCase):
    def test_head_types_constant(self) -> None:
        self.assertEqual(HEAD_TYPES, ("softmax", "norm_softmax", "arcface"))

    def test_creates_softmax(self) -> None:
        head = build_classification_head("softmax", NUM_CLASSES)
        self.assertIs(type(head), SoftmaxHead)
        self.assertIsInstance(head, nn.Module)
        self.assertIsNotNone(head.fc.bias)

    def test_creates_norm_softmax(self) -> None:
        head = build_classification_head("norm_softmax", NUM_CLASSES)
        self.assertIs(type(head), NormSoftmaxHead)
        self.assertEqual(head.scale, 64.0)
        self.assertFalse(hasattr(head, "bias"))

    def test_creates_arcface(self) -> None:
        head = build_classification_head("arcface", NUM_CLASSES)
        self.assertIs(type(head), ArcFaceHead)
        self.assertEqual(head.scale, 64.0)
        self.assertEqual(head.margin, 0.5)

    def test_case_insensitive(self) -> None:
        head = build_classification_head("ArcFace", NUM_CLASSES)
        self.assertIs(type(head), ArcFaceHead)

    def test_custom_embedding_dim(self) -> None:
        head = build_classification_head("norm_softmax", NUM_CLASSES, embedding_dim=256)
        self.assertEqual(tuple(head.weight.shape), (256, NUM_CLASSES))

    def test_arcface_margin_is_configurable_for_ablation(self) -> None:
        for margin in (0.3, 0.5, 0.7):
            with self.subTest(margin=margin):
                head = build_classification_head("arcface", NUM_CLASSES, margin=margin)
                self.assertIs(type(head), ArcFaceHead)
                self.assertEqual(head.margin, margin)
                self.assertAlmostEqual(head.cos_m, math.cos(margin), places=12)

    def test_custom_scale(self) -> None:
        head = build_classification_head("norm_softmax", NUM_CLASSES, scale=32.0)
        self.assertEqual(head.scale, 32.0)
        arc = build_classification_head("arcface", NUM_CLASSES, scale=32.0)
        self.assertEqual(arc.scale, 32.0)

    def test_unknown_head_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown head_type"):
            build_classification_head("sphereface", NUM_CLASSES)

    def test_non_string_head_type(self) -> None:
        with self.assertRaisesRegex(TypeError, "head_type must be a str"):
            build_classification_head(123, NUM_CLASSES)  # type: ignore[arg-type]

    def test_softmax_rejects_scale(self) -> None:
        with self.assertRaisesRegex(ValueError, "no scale"):
            build_classification_head("softmax", NUM_CLASSES, scale=64.0)

    def test_softmax_rejects_margin(self) -> None:
        with self.assertRaisesRegex(ValueError, "no margin"):
            build_classification_head("softmax", NUM_CLASSES, margin=0.5)

    def test_norm_softmax_rejects_margin(self) -> None:
        with self.assertRaisesRegex(ValueError, "no margin"):
            build_classification_head("norm_softmax", NUM_CLASSES, margin=0.5)

    def test_rejects_invalid_num_classes(self) -> None:
        for value in (1, 0, -5):
            with self.subTest(num_classes=value):
                with self.assertRaisesRegex(ValueError, "num_classes"):
                    build_classification_head("arcface", value)

    def test_heads_are_not_confused(self) -> None:
        heads = {
            name: build_classification_head(name, NUM_CLASSES)
            for name in HEAD_TYPES
        }
        self.assertIs(type(heads["softmax"]), SoftmaxHead)
        self.assertIs(type(heads["norm_softmax"]), NormSoftmaxHead)
        self.assertIs(type(heads["arcface"]), ArcFaceHead)
        self.assertEqual(len({type(h) for h in heads.values()}), 3)

    def test_built_heads_run_end_to_end(self) -> None:
        x = torch.randn(3, EMBEDDING_DIM)
        y = torch.tensor([0, 4, 9], dtype=torch.long)

        softmax = build_classification_head("softmax", NUM_CLASSES)
        norm = build_classification_head("norm_softmax", NUM_CLASSES)
        arc = build_classification_head("arcface", NUM_CLASSES)

        for head in (softmax, norm, arc):
            with self.subTest(head=type(head).__name__):
                self.assertEqual(tuple(head(x).shape), (3, NUM_CLASSES))

        # Only ArcFace consumes labels in training mode.
        self.assertEqual(tuple(arc(x, y).shape), (3, NUM_CLASSES))


if __name__ == "__main__":
    unittest.main()
