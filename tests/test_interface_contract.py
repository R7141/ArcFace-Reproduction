"""Frozen interface contract tests (stage 2.5).

These tests pin the public API documented in ``docs/model-interface-contract.md``.
They are intentionally small and explicit so that member B can run the same
file on the RTX 5070 machine and compare against member A's CPU results.

Run with the project interpreter::

    A:\\Miniconda3\\envs\\arcface-a\\python.exe -m unittest tests.test_interface_contract -v
"""

from __future__ import annotations

import unittest

import torch
from torch import nn

from models import FaceRecognitionModel, build_classification_head

NUM_CLASSES = 7
BATCH_SIZE = 2
EMBEDDING_DIM = 512
IMAGE_SIZE = 112
SCALE = 64.0
MARGIN = 0.5


def _images(batch_size: int = BATCH_SIZE, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)


def _labels(batch_size: int = BATCH_SIZE) -> torch.Tensor:
    return torch.arange(batch_size, dtype=torch.long) % NUM_CLASSES


def _arcface() -> FaceRecognitionModel:
    torch.manual_seed(0)
    return FaceRecognitionModel(num_classes=NUM_CLASSES, head_type="arcface")


class InterfaceContractTest(unittest.TestCase):
    def test_image_and_logits_contract(self) -> None:
        """images [B,3,112,112] -> logits [B,C]; no softmax inside the model."""
        model = _arcface()
        model.train()
        logits = model(_images(), _labels())
        self.assertEqual(tuple(logits.shape), (BATCH_SIZE, NUM_CLASSES))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_embedding_contract(self) -> None:
        """Raw [B,512] is not normalised; normalize=True yields unit vectors."""
        model = _arcface()
        model.eval()
        with torch.no_grad():
            raw = model.extract_features(_images())
            unit = model.extract_features(_images(), normalize=True)

        self.assertEqual(tuple(raw.shape), (BATCH_SIZE, EMBEDDING_DIM))
        self.assertEqual(tuple(unit.shape), (BATCH_SIZE, EMBEDDING_DIM))

        raw_norms = raw.norm(p=2, dim=1)
        self.assertFalse(
            torch.allclose(raw_norms, torch.ones_like(raw_norms), atol=1e-3)
        )
        unit_norms = unit.norm(p=2, dim=1)
        self.assertTrue(
            torch.allclose(unit_norms, torch.ones_like(unit_norms), atol=1e-5)
        )

    def test_head_defaults_are_frozen(self) -> None:
        softmax = build_classification_head("softmax", NUM_CLASSES)
        self.assertIsInstance(softmax.fc, nn.Linear)
        self.assertIsNotNone(softmax.fc.bias)

        norm = build_classification_head("norm_softmax", NUM_CLASSES)
        self.assertEqual(norm.scale, SCALE)
        self.assertFalse(hasattr(norm, "margin"))

        arc = build_classification_head("arcface", NUM_CLASSES)
        self.assertEqual(arc.scale, SCALE)
        self.assertEqual(arc.margin, MARGIN)

    def test_arcface_train_infer_contract(self) -> None:
        """Training needs labels; eval without labels returns s*cos(theta)."""
        model = _arcface()
        model.train()
        with self.assertRaisesRegex(ValueError, "requires labels"):
            model(_images())

        model.eval()
        x = _images()
        with torch.no_grad():
            expected = model.head(model.backbone(x))  # no margin
            scores = model(x)
        self.assertTrue(torch.allclose(scores, expected, atol=1e-6, rtol=1e-6))

    def test_error_contract(self) -> None:
        model = _arcface()
        model.eval()
        with self.assertRaisesRegex(ValueError, "batch size must be >= 1"):
            model(torch.empty(0, 3, IMAGE_SIZE, IMAGE_SIZE))
        with self.assertRaisesRegex(ValueError, "112x112"):
            model(torch.randn(2, 3, 128, 128))
        with self.assertRaisesRegex(ValueError, "input channels"):
            model(torch.randn(2, 1, IMAGE_SIZE, IMAGE_SIZE))
        with self.assertRaisesRegex(TypeError, "torch.long"):
            model(_images(), _labels().float())

    def test_model_configuration_contract(self) -> None:
        model = _arcface()
        self.assertEqual(model.head_type, "arcface")
        self.assertEqual(model.num_classes, NUM_CLASSES)
        self.assertEqual(model.embedding_dim, EMBEDDING_DIM)
        self.assertEqual(model.scale, SCALE)
        self.assertEqual(model.margin, MARGIN)


if __name__ == "__main__":
    unittest.main()
