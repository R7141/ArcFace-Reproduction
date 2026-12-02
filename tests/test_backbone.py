"""Unit tests for ``models.backbone.ResNet18Backbone`` (stage 2.1).

Run from the repository root::

    python -m unittest discover -s tests -t . -v

``pytest`` is not installed and must not be added, so the standard library's
``unittest`` is used. All inputs are random tensors; no dataset is downloaded.
"""

from __future__ import annotations

import inspect
import unittest
from unittest import mock

import torch
from torch import nn

import models.backbone as backbone_module
from models.backbone import (
    DEFAULT_DROPOUT_P,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_INPUT_SIZE,
    ResNet18Backbone,
)


def _make_input(batch_size: int = 2, channels: int = 3) -> torch.Tensor:
    """Deterministic random input so failures are reproducible."""
    generator = torch.Generator().manual_seed(20261201)
    return torch.randn(
        batch_size, channels, *DEFAULT_INPUT_SIZE, generator=generator
    )


class ResNet18BackboneTest(unittest.TestCase):
    """Behavioural contract of the backbone."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = ResNet18Backbone()

    # --- shape ------------------------------------------------------------
    def test_output_shape_training(self) -> None:
        self.model.train()
        output = self.model(_make_input(batch_size=2))
        self.assertEqual(tuple(output.shape), (2, 512))

    def test_output_shape_eval(self) -> None:
        self.model.eval()
        output = self.model(_make_input(batch_size=3))
        self.assertEqual(tuple(output.shape), (3, 512))

    # --- dtype ------------------------------------------------------------
    def test_output_dtype(self) -> None:
        self.model.eval()
        output = self.model(_make_input(batch_size=2))
        self.assertEqual(output.dtype, torch.float32)

    def test_rejects_float64_input(self) -> None:
        """Inputs are not auto-cast; dtype must match the parameters."""
        self.model.eval()
        with self.assertRaisesRegex(TypeError, "float32"):
            self.model(torch.randn(2, 3, 112, 112, dtype=torch.float64))
        # The rejection must not leave the module in a broken state.
        with torch.no_grad():
            output = self.model(_make_input(batch_size=2))
        self.assertEqual(output.dtype, torch.float32)

    # --- finite values ----------------------------------------------------
    def test_output_is_finite(self) -> None:
        for mode in (self.model.train, self.model.eval):
            mode()
            with self.subTest(training=self.model.training):
                output = self.model(_make_input(batch_size=2))
                self.assertTrue(
                    torch.isfinite(output).all().item(),
                    "backbone produced NaN or Inf",
                )

    def test_output_is_finite_for_extreme_inputs(self) -> None:
        self.model.eval()
        for name, x in (
            ("zeros", torch.zeros(2, 3, 112, 112)),
            ("large", torch.full((2, 3, 112, 112), 1e3)),
        ):
            with self.subTest(input=name):
                with torch.no_grad():
                    output = self.model(x)
                self.assertTrue(torch.isfinite(output).all().item())

    # --- CPU --------------------------------------------------------------
    def test_runs_on_cpu(self) -> None:
        self.model.eval()
        devices = {parameter.device.type for parameter in self.model.parameters()}
        self.assertEqual(devices, {"cpu"})
        output = self.model(_make_input(batch_size=2))
        self.assertEqual(output.device.type, "cpu")

    # --- backward ---------------------------------------------------------
    def test_backward_in_training_mode(self) -> None:
        self.model.train()
        output = self.model(_make_input(batch_size=2))
        loss = output.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(loss.grad_fn)
        self.assertTrue(torch.isfinite(loss).item())

    def test_all_trainable_parameters_receive_grad(self) -> None:
        self.model.train()
        output = self.model(_make_input(batch_size=2))
        output.pow(2).mean().backward()

        missing = [
            name
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        self.assertEqual(missing, [], f"parameters without gradients: {missing}")

        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                self.assertTrue(
                    torch.isfinite(parameter.grad).all().item(),
                    f"non-finite gradient for {name}",
                )

        # Gradients must actually reach the trunk and the embedding projection.
        self.assertGreater(self.model.resnet.conv1.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(self.model.embedding.weight.grad.abs().sum().item(), 0.0)

    # --- not L2-normalised ------------------------------------------------
    def test_output_is_not_l2_normalised(self) -> None:
        self.model.eval()
        with torch.no_grad():
            output = self.model(_make_input(batch_size=4))
        norms = output.norm(p=2, dim=1)
        self.assertFalse(
            torch.allclose(norms, torch.ones_like(norms), atol=1e-3),
            "output looks L2-normalised; normalisation belongs to the heads",
        )

    # --- BatchNorm1d batch-size contract ----------------------------------
    def test_batch_size_one_in_training_raises_batchnorm_error(self) -> None:
        """B=1 in train mode is a BatchNorm1d constraint, not a model defect."""
        self.model.train()
        with self.assertRaisesRegex(ValueError, "more than 1 value per channel"):
            self.model(_make_input(batch_size=1))

    def test_batch_size_one_works_in_eval(self) -> None:
        self.model.eval()
        with torch.no_grad():
            output = self.model(_make_input(batch_size=1))
        self.assertEqual(tuple(output.shape), (1, 512))
        self.assertTrue(torch.isfinite(output).all().item())

    # --- configuration ----------------------------------------------------
    def test_default_construction_does_not_load_pretrained_weights(self) -> None:
        """The `weights` argument is gone and `resnet18` gets weights=None."""
        parameters = inspect.signature(ResNet18Backbone.__init__).parameters
        self.assertNotIn("weights", parameters)

        real_resnet18 = backbone_module.resnet18
        with mock.patch.object(
            backbone_module, "resnet18", wraps=real_resnet18
        ) as spy:
            model = backbone_module.ResNet18Backbone()

        spy.assert_called_once()
        args, kwargs = spy.call_args
        self.assertEqual(args, ())
        self.assertIn("weights", kwargs)
        self.assertIsNone(kwargs["weights"])
        self.assertIsInstance(model.resnet.fc, nn.Identity)

    def test_project_defaults(self) -> None:
        self.assertEqual(self.model.in_channels, 3)
        self.assertEqual(self.model.embedding_dim, 512)
        self.assertEqual(self.model.dropout_p, DEFAULT_DROPOUT_P)
        self.assertEqual(DEFAULT_DROPOUT_P, 0.4)
        self.assertEqual(DEFAULT_EMBEDDING_DIM, 512)
        self.assertEqual(DEFAULT_INPUT_SIZE, (112, 112))
        # The ImageNet classifier must be gone, not merely bypassed.
        self.assertIsInstance(self.model.resnet.fc, nn.Identity)
        self.assertIsInstance(self.model.feature_norm, nn.BatchNorm1d)
        self.assertIsInstance(self.model.dropout, nn.Dropout)
        self.assertIsInstance(self.model.embedding, nn.Linear)
        self.assertIsInstance(self.model.embedding_norm, nn.BatchNorm1d)

    def test_layer_order_matches_specification(self) -> None:
        children = [name for name, _ in self.model.named_children()]
        self.assertEqual(
            children,
            ["resnet", "feature_norm", "dropout", "embedding", "embedding_norm"],
        )

    def test_custom_channels_and_dropout(self) -> None:
        model = ResNet18Backbone(in_channels=1, dropout_p=0.0)
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(2, 1, 112, 112))
        self.assertEqual(tuple(output.shape), (2, 512))
        self.assertEqual(model.dropout.p, 0.0)

    def test_custom_embedding_dim(self) -> None:
        model = ResNet18Backbone(embedding_dim=256)
        model.eval()
        with torch.no_grad():
            output = model(_make_input(batch_size=2))
        self.assertEqual(tuple(output.shape), (2, 256))

    def test_invalid_constructor_arguments(self) -> None:
        with self.assertRaisesRegex(ValueError, "dropout_p"):
            ResNet18Backbone(dropout_p=1.0)
        with self.assertRaisesRegex(ValueError, "in_channels"):
            ResNet18Backbone(in_channels=0)
        with self.assertRaisesRegex(ValueError, "embedding_dim"):
            ResNet18Backbone(embedding_dim=0)

    # --- input validation -------------------------------------------------
    def test_rejects_wrong_spatial_size(self) -> None:
        self.model.eval()
        with self.assertRaisesRegex(ValueError, "112x112"):
            self.model(torch.randn(2, 3, 128, 128))

    def test_rejects_wrong_channel_count(self) -> None:
        self.model.eval()
        with self.assertRaisesRegex(ValueError, "input channels"):
            self.model(torch.randn(2, 1, 112, 112))

    def test_rejects_wrong_rank(self) -> None:
        self.model.eval()
        with self.assertRaisesRegex(ValueError, r"\[B, C, H, W\]"):
            self.model(torch.randn(3, 112, 112))

    def test_rejects_non_floating_input(self) -> None:
        self.model.eval()
        with self.assertRaisesRegex(TypeError, "floating-point"):
            self.model(torch.zeros(2, 3, 112, 112, dtype=torch.uint8))

    # --- determinism ------------------------------------------------------
    def test_eval_forward_is_deterministic(self) -> None:
        self.model.eval()
        x = _make_input(batch_size=2)
        with torch.no_grad():
            first = self.model(x)
            second = self.model(x)
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
