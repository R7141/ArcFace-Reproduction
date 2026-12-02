"""Unit tests for ``models.face_recognition.FaceRecognitionModel`` (stage 2.3).

Run from the repository root with the project interpreter::

    A:\\Miniconda3\\envs\\arcface-a\\python.exe -m unittest discover -s tests -t . -v

All inputs are random tensors; no dataset or pretrained weight is used.
"""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from models import FaceRecognitionModel

NUM_CLASSES = 10
EMBEDDING_DIM = 512


def _images(batch_size: int = 2, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch_size, 3, 112, 112, generator=generator)


def _labels(batch_size: int = 2) -> torch.Tensor:
    return torch.arange(batch_size, dtype=torch.long) % NUM_CLASSES


def _build(head_type: str, **kwargs) -> FaceRecognitionModel:
    torch.manual_seed(0)
    return FaceRecognitionModel(
        num_classes=NUM_CLASSES, head_type=head_type, **kwargs
    )


class FaceRecognitionModelTest(unittest.TestCase):
    # --- classification forward ------------------------------------------
    def test_softmax_forward_shape(self) -> None:
        model = _build("softmax")
        model.train()
        logits = model(_images(), _labels())
        self.assertEqual(tuple(logits.shape), (2, NUM_CLASSES))

    def test_norm_softmax_forward_shape(self) -> None:
        model = _build("norm_softmax")
        model.train()
        logits = model(_images(), _labels())
        self.assertEqual(tuple(logits.shape), (2, NUM_CLASSES))

    def test_arcface_forward_shape(self) -> None:
        model = _build("arcface")
        model.train()
        logits = model(_images(), _labels())
        self.assertEqual(tuple(logits.shape), (2, NUM_CLASSES))

    def test_softmax_and_norm_ignore_labels(self) -> None:
        """Labels are optional for the non-arcface heads (uniform loop)."""
        for head_type in ("softmax", "norm_softmax"):
            with self.subTest(head_type=head_type):
                model = _build(head_type)
                model.eval()
                with torch.no_grad():
                    self.assertTrue(
                        torch.equal(model(_images()), model(_images(), _labels()))
                    )

    # --- arcface train / inference contract ------------------------------
    def test_arcface_training_requires_labels(self) -> None:
        model = _build("arcface")
        model.train()
        with self.assertRaisesRegex(ValueError, "requires labels"):
            model(_images())

    def test_arcface_inference_without_labels(self) -> None:
        model = _build("arcface")
        model.eval()
        x = _images()
        with torch.no_grad():
            expected = model.head(model.backbone(x))
            got = model(x)
        self.assertEqual(tuple(got.shape), (2, NUM_CLASSES))
        self.assertTrue(torch.allclose(got, expected, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.isfinite(got).all().item())

    def test_arcface_margin_applied_when_labels_given(self) -> None:
        model = _build("arcface")
        x, y = _images(), _labels()
        model.eval()
        with torch.no_grad():
            expected = model.head(model.backbone(x), y)
            with_labels = model(x, y)
            without_labels = model(x)

        self.assertTrue(
            torch.allclose(with_labels, expected, atol=1e-6, rtol=1e-6)
        )
        target = with_labels.gather(1, y.view(-1, 1)).squeeze(1)
        raw = without_labels.gather(1, y.view(-1, 1)).squeeze(1)
        self.assertFalse(torch.allclose(target, raw, atol=1e-4))

    # --- feature extraction ----------------------------------------------
    def test_extract_features_raw(self) -> None:
        model = _build("arcface")
        model.eval()
        x = _images()
        with torch.no_grad():
            features = model.extract_features(x)
            expected = model.backbone(x)
        self.assertEqual(tuple(features.shape), (2, EMBEDDING_DIM))
        self.assertTrue(torch.equal(features, expected))

        norms = features.norm(p=2, dim=1)
        self.assertFalse(torch.allclose(norms, torch.ones_like(norms), atol=1e-3))

    def test_extract_features_normalized(self) -> None:
        model = _build("arcface")
        model.eval()
        x = _images()
        with torch.no_grad():
            raw = model.extract_features(x)
            unit = model.extract_features(x, normalize=True)
            expected = F.normalize(raw, p=2, dim=1, eps=1e-12)
        self.assertEqual(tuple(unit.shape), (2, EMBEDDING_DIM))
        self.assertTrue(torch.allclose(unit, expected, atol=1e-6, rtol=1e-6))
        norms = unit.norm(p=2, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_features_and_logits_are_distinct(self) -> None:
        model = _build("arcface")
        model.eval()
        x = _images()
        with torch.no_grad():
            logits = model(x)
            features = model.extract_features(x)
        self.assertEqual(tuple(logits.shape), (2, NUM_CLASSES))
        self.assertEqual(tuple(features.shape), (2, EMBEDDING_DIM))
        self.assertNotEqual(logits.shape[-1], features.shape[-1])

    def test_extract_features_works_in_training_mode(self) -> None:
        """Feature-only calls must not require labels even in train mode."""
        model = _build("arcface")
        model.train()
        features = model.extract_features(_images())
        self.assertEqual(tuple(features.shape), (2, EMBEDDING_DIM))

    # --- gradients -------------------------------------------------------
    def test_backward_reaches_backbone_and_head(self) -> None:
        model = _build("arcface")
        model.train()
        loss = model(_images(), _labels()).pow(2).mean()
        loss.backward()

        conv_grad = model.backbone.resnet.conv1.weight.grad
        head_grad = model.head.weight.grad
        self.assertIsNotNone(conv_grad)
        self.assertIsNotNone(head_grad)
        self.assertGreater(conv_grad.abs().sum().item(), 0.0)
        self.assertGreater(head_grad.abs().sum().item(), 0.0)
        self.assertTrue(torch.isfinite(conv_grad).all().item())
        self.assertTrue(torch.isfinite(head_grad).all().item())

    # --- device ----------------------------------------------------------
    def test_cpu_execution(self) -> None:
        model = _build("softmax")
        model.eval()
        model.to("cpu")
        devices = {parameter.device.type for parameter in model.parameters()}
        self.assertEqual(devices, {"cpu"})
        with torch.no_grad():
            logits = model(_images())
        self.assertEqual(logits.device.type, "cpu")

    # --- validation ------------------------------------------------------
    def test_rejects_wrong_image_size(self) -> None:
        model = _build("softmax")
        model.eval()
        with self.assertRaisesRegex(ValueError, "112x112"):
            model(torch.randn(2, 3, 128, 128))

    def test_rejects_wrong_image_rank(self) -> None:
        model = _build("softmax")
        model.eval()
        with self.assertRaisesRegex(ValueError, r"\[B, C, H, W\]"):
            model(torch.randn(3, 112, 112))

    def test_rejects_empty_batch(self) -> None:
        model = _build("softmax")
        model.eval()
        with self.assertRaisesRegex(ValueError, "batch size must be >= 1"):
            model(torch.empty(0, 3, 112, 112))

    def test_rejects_wrong_label_dtype(self) -> None:
        model = _build("arcface")
        with self.assertRaisesRegex(TypeError, "torch.long"):
            model(_images(), _labels().float())

    def test_rejects_out_of_range_labels(self) -> None:
        model = _build("arcface")
        with self.assertRaisesRegex(ValueError, r"in \[0, 10\)"):
            model(_images(), torch.tensor([0, NUM_CLASSES], dtype=torch.long))

    def test_rejects_unknown_head_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown head_type"):
            FaceRecognitionModel(num_classes=NUM_CLASSES, head_type="sphereface")

    # --- configuration traceability --------------------------------------
    def test_configuration_is_traceable(self) -> None:
        softmax = _build("softmax")
        self.assertEqual(softmax.head_type, "softmax")
        self.assertEqual(softmax.num_classes, NUM_CLASSES)
        self.assertEqual(softmax.embedding_dim, EMBEDDING_DIM)
        self.assertIsNone(softmax.scale)
        self.assertIsNone(softmax.margin)

        norm = _build("norm_softmax")
        self.assertEqual(norm.scale, 64.0)
        self.assertIsNone(norm.margin)

        arc = _build("arcface", margin=0.3)
        self.assertEqual(arc.scale, 64.0)
        self.assertEqual(arc.margin, 0.3)

    def test_custom_embedding_dim(self) -> None:
        model = FaceRecognitionModel(
            num_classes=NUM_CLASSES, head_type="norm_softmax", embedding_dim=256
        )
        model.eval()
        with torch.no_grad():
            features = model.extract_features(_images())
            logits = model(_images())
        self.assertEqual(tuple(features.shape), (2, 256))
        self.assertEqual(tuple(logits.shape), (2, NUM_CLASSES))

    # --- end to end ------------------------------------------------------
    def test_random_batch_end_to_end_is_finite(self) -> None:
        for head_type in ("softmax", "norm_softmax", "arcface"):
            with self.subTest(head_type=head_type):
                model = _build(head_type)
                model.eval()
                with torch.no_grad():
                    logits = model(_images(seed=7))
                    features = model.extract_features(_images(seed=7), normalize=True)
                self.assertTrue(torch.isfinite(logits).all().item())
                self.assertTrue(torch.isfinite(features).all().item())


if __name__ == "__main__":
    unittest.main()
