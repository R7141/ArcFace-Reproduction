"""CPU end-to-end smoke validation (stage 2.4).

Purpose: prove that the accepted model can run one complete optimisation step
and one inference pass on **real tensor sizes** (112x112 RGB), on CPU, for all
three heads. This is not a training experiment and says nothing about accuracy.

Run from the repository root with the project interpreter::

    A:\\Miniconda3\\envs\\arcface-a\\python.exe -m unittest tests.test_model_smoke -v

All data are random tensors generated from a fixed seed. No dataset is touched.
"""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from models import FaceRecognitionModel

NUM_CLASSES = 8
BATCH_SIZE = 4
EMBEDDING_DIM = 512
SEED = 1234
HEAD_TYPES = ("softmax", "norm_softmax", "arcface")


def _images(batch_size: int = BATCH_SIZE, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch_size, 3, 112, 112, generator=generator)


def _labels(batch_size: int = BATCH_SIZE) -> torch.Tensor:
    return torch.arange(batch_size, dtype=torch.long) % NUM_CLASSES


def _build(head_type: str) -> FaceRecognitionModel:
    torch.manual_seed(SEED)
    return FaceRecognitionModel(num_classes=NUM_CLASSES, head_type=head_type)


class CpuSmokeTest(unittest.TestCase):
    def test_all_heads_complete_one_optimizer_step(self) -> None:
        """forward -> loss -> backward -> optimizer.step, with real sizes."""
        x = _images()
        y = _labels()

        for head_type in HEAD_TYPES:
            with self.subTest(head_type=head_type):
                model = _build(head_type)
                model.train()
                # lr is arbitrary for a smoke test (not a training recipe); it
                # is chosen small enough that the single step stays stable.
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

                before = {
                    name: parameter.detach().clone()
                    for name, parameter in model.named_parameters()
                }

                optimizer.zero_grad(set_to_none=True)
                logits = model(x, y)
                loss = F.cross_entropy(logits, y)
                loss.backward()

                # 1) loss / logits finite
                self.assertTrue(torch.isfinite(loss).item())
                self.assertTrue(torch.isfinite(logits).all().item())
                self.assertEqual(tuple(logits.shape), (BATCH_SIZE, NUM_CLASSES))

                # 2) every trainable parameter got a finite gradient
                missing = [
                    name
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad and parameter.grad is None
                ]
                self.assertEqual(missing, [], f"{head_type}: no grad for {missing}")
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        self.assertTrue(
                            torch.isfinite(parameter.grad).all().item(),
                            f"{head_type}: non-finite grad for {name}",
                        )

                optimizer.step()

                # 3) all trainable parameter tensors actually moved
                after = dict(model.named_parameters())
                changed = [
                    name
                    for name, old in before.items()
                    if not torch.equal(old, after[name].detach())
                ]
                trainable_count = sum(
                    1 for p in model.parameters() if p.requires_grad
                )
                self.assertEqual(
                    len(changed),
                    trainable_count,
                    f"{head_type}: only {len(changed)}/{trainable_count} updated",
                )

                for required in (
                    "backbone.resnet.conv1.weight",
                    "backbone.embedding.weight",
                    "backbone.embedding_norm.weight",
                ):
                    self.assertIn(required, changed, f"{head_type}: {required} frozen")
                head_weight = (
                    "head.fc.weight" if head_type == "softmax" else "head.weight"
                )
                self.assertIn(head_weight, changed, f"{head_type}: head frozen")

    def test_embeddings_and_gradients_are_finite(self) -> None:
        for head_type in HEAD_TYPES:
            with self.subTest(head_type=head_type):
                model = _build(head_type)
                model.train()
                features = model.extract_features(_images())
                self.assertTrue(torch.isfinite(features).all().item())

                loss = model(_images(), _labels()).pow(2).mean()
                loss.backward()
                total = torch.cat(
                    [
                        p.grad.detach().flatten()
                        for p in model.parameters()
                        if p.grad is not None
                    ]
                )
                self.assertTrue(torch.isfinite(total).all().item())
                self.assertGreater(total.abs().sum().item(), 0.0)

    def test_inference_cosine_similarity(self) -> None:
        """Verification path: unit-norm embeddings + cosine matrix."""
        model = _build("arcface")
        model.eval()
        x = _images(seed=3)

        with torch.no_grad():
            raw = model.extract_features(x)
            unit = model.extract_features(x, normalize=True)
            similarity = unit @ unit.t()

        self.assertEqual(tuple(raw.shape), (BATCH_SIZE, EMBEDDING_DIM))
        self.assertEqual(tuple(unit.shape), (BATCH_SIZE, EMBEDDING_DIM))

        raw_norms = raw.norm(p=2, dim=1)
        self.assertFalse(torch.allclose(raw_norms, torch.ones_like(raw_norms), atol=1e-3))

        norms = unit.norm(p=2, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

        diagonal = similarity.diagonal()
        self.assertTrue(torch.allclose(diagonal, torch.ones_like(diagonal), atol=1e-5))
        self.assertTrue(torch.allclose(similarity, similarity.t(), atol=1e-6))
        self.assertGreaterEqual(similarity.min().item(), -1.0 - 1e-5)
        self.assertLessEqual(similarity.max().item(), 1.0 + 1e-5)

    def test_batch_size_one_train_vs_eval(self) -> None:
        """B=1: BatchNorm1d is expected to fail in train mode, works in eval."""
        model = _build("arcface")

        model.train()
        with self.assertRaisesRegex(ValueError, "more than 1 value per channel"):
            model(_images(batch_size=1), _labels(batch_size=1))

        model.eval()
        with torch.no_grad():
            logits = model(_images(batch_size=1))
            features = model.extract_features(_images(batch_size=1), normalize=True)

        self.assertEqual(tuple(logits.shape), (1, NUM_CLASSES))
        self.assertEqual(tuple(features.shape), (1, EMBEDDING_DIM))
        self.assertTrue(torch.isfinite(logits).all().item())
        self.assertTrue(torch.isfinite(features).all().item())

    def test_smoke_is_repeatable_with_fixed_seed(self) -> None:
        def one_step_loss(head_type: str) -> float:
            torch.manual_seed(SEED)
            model = FaceRecognitionModel(
                num_classes=NUM_CLASSES, head_type=head_type
            )
            model.train()
            x = _images(seed=11)
            y = _labels()
            return F.cross_entropy(model(x, y), y).item()

        for head_type in HEAD_TYPES:
            with self.subTest(head_type=head_type):
                self.assertEqual(one_step_loss(head_type), one_step_loss(head_type))


if __name__ == "__main__":
    unittest.main()
