"""ResNet18 backbone for the ArcFace reproduction (stage 2.1).

Contract
--------
input  : ``[B, 3, 112, 112]`` float32 RGB face crops
output : ``[B, 512]`` float32 features, **not** L2-normalised

This module intentionally contains **no** classification head: Softmax /
Norm-Softmax / ArcFace heads are implemented in a later stage and consume the
raw 512-D features returned here.

Architecture
------------
::

    Input [B, 3, 112, 112]
      -> torchvision ResNet18 (weights=None)
      -> fc = nn.Identity()
      -> global average pooling + flatten      # [B, 512]
      -> BatchNorm1d(512)
      -> Dropout(p=0.4)
      -> Linear(512, 512)
      -> BatchNorm1d(512)                      # [B, 512]

Notes
-----
* ``weights=None`` is hard-coded in the constructor: pretrained parameters
  are never downloaded or loaded.
* The torchvision trunk (conv stem, four residual stages, adaptive average
  pooling) is kept untouched; only the ImageNet ``fc`` is replaced.
* **GAP is a project-level engineering choice, not a requirement of the
  ArcFace paper.** The paper only states the "BN-Dropout-FC-BN" order after
  the last convolutional layer (Sec. 3.1, p. 4694) and does not specify how
  the feature map is aggregated (see docs/phase-2.0-open-source-research.md
  Sec. 2.4).
* ``p=0.4`` is a project-defined engineering parameter; the paper does not
  report a dropout rate.
* Training with ``batch_size == 1`` raises PyTorch's native
  ``ValueError`` from ``nn.BatchNorm1d`` ("Expected more than 1 value per
  channel when training"), because a 1-D batch normalisation cannot estimate
  statistics from a single sample. This is expected BatchNorm behaviour, not
  a defect of this module: use ``model.eval()`` (or a larger batch) for
  single-sample inference.
"""

from __future__ import annotations

from torch import Tensor, nn
from torchvision.models import resnet18

__all__ = ["ResNet18Backbone"]

#: Defaults fixed by the project specification.
DEFAULT_IN_CHANNELS: int = 3
DEFAULT_EMBEDDING_DIM: int = 512
DEFAULT_DROPOUT_P: float = 0.4
DEFAULT_INPUT_SIZE: tuple[int, int] = (112, 112)

#: Output width of torchvision ResNet18's global average pooling.
_RESNET18_OUT_FEATURES: int = 512


class ResNet18Backbone(nn.Module):
    """ResNet18 feature extractor producing un-normalised 512-D embeddings.

    Parameters
    ----------
    in_channels:
        Number of input channels. ``3`` for RGB. Other values rebuild the
        torchvision ``conv1`` with the requested width. Pretrained weights are
        never loaded, so there is no stem mismatch to worry about.
    dropout_p:
        Dropout probability before the embedding projection. Defaults to the
        project value ``0.4`` (engineering parameter, not from the paper).
    embedding_dim:
        Output feature dimension, ``512`` by default.
    expected_input_size:
        Expected ``(H, W)``; defaults to ``(112, 112)``. Pass ``None`` to skip
        the spatial-size check. This is a project convenience check only:
        ResNet18 + GAP itself is fully convolutional and size-agnostic.

    Notes
    -----
    ``forward`` in training mode requires ``B > 1`` because of the
    ``BatchNorm1d`` layers (see the module docstring). In ``eval()`` mode a
    batch of one works normally.

    Inputs must be floating-point tensors whose dtype matches the module's
    parameters (``torch.float32`` after default construction). Mismatched
    dtypes raise ``TypeError`` and are **not** converted automatically; call
    ``model.double()`` / ``model.half()`` explicitly if that is intended.
    """

    def __init__(
        self,
        in_channels: int = DEFAULT_IN_CHANNELS,
        dropout_p: float = DEFAULT_DROPOUT_P,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        expected_input_size: tuple[int, int] | None = DEFAULT_INPUT_SIZE,
    ) -> None:
        super().__init__()

        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}.")
        if not 0.0 <= dropout_p < 1.0:
            raise ValueError(f"dropout_p must be in [0, 1), got {dropout_p}.")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}.")
        if expected_input_size is not None and (
            len(expected_input_size) != 2
            or expected_input_size[0] <= 0
            or expected_input_size[1] <= 0
        ):
            raise ValueError(
                "expected_input_size must be a positive (H, W) pair or None, "
                f"got {expected_input_size}."
            )

        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.dropout_p = dropout_p
        self.expected_input_size = expected_input_size

        # --- standard ResNet18 trunk (untouched except for `fc`) ----------
        # weights=None is hard-coded: pretrained parameters are never
        # downloaded or loaded.
        self.resnet = resnet18(weights=None)

        if in_channels != DEFAULT_IN_CHANNELS:
            conv1 = self.resnet.conv1
            self.resnet.conv1 = nn.Conv2d(
                in_channels,
                conv1.out_channels,
                kernel_size=conv1.kernel_size,
                stride=conv1.stride,
                padding=conv1.padding,
                bias=conv1.bias is not None,
            )

        # Remove the ImageNet classifier. The trunk's own `avgpool` (adaptive
        # 1x1) followed by `flatten` now yields the 512-D GAP feature.
        self.resnet.fc = nn.Identity()

        # --- embedding head: BN -> Dropout -> FC -> BN --------------------
        self.feature_norm = nn.BatchNorm1d(_RESNET18_OUT_FEATURES)
        self.dropout = nn.Dropout(p=dropout_p)
        self.embedding = nn.Linear(_RESNET18_OUT_FEATURES, embedding_dim)
        self.embedding_norm = nn.BatchNorm1d(embedding_dim)

    def _validate_input(self, x: Tensor) -> None:
        """Fail fast with an explicit message on malformed input tensors.

        Deliberately does **not** check the batch size: the 1-D batch-norm
        layers own that constraint and raise their own ValueError, which is
        the expected behaviour (see class docstring).
        """
        if not isinstance(x, Tensor):
            raise TypeError(
                f"Expected a torch.Tensor for input, got {type(x).__name__}."
            )
        if x.dim() != 4:
            raise ValueError(
                "Expected input of shape [B, C, H, W], "
                f"got {tuple(x.shape)} ({x.dim()}D)."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"got {x.shape[1]} (shape {tuple(x.shape)})."
            )
        if self.expected_input_size is not None:
            height, width = x.shape[2], x.shape[3]
            if (height, width) != self.expected_input_size:
                raise ValueError(
                    "Expected spatial size "
                    f"{self.expected_input_size[0]}x{self.expected_input_size[1]}, "
                    f"got {height}x{width} (shape {tuple(x.shape)})."
                )
        parameter_dtype = next(self.parameters()).dtype
        if x.dtype != parameter_dtype:
            raise TypeError(
                f"Expected input dtype {parameter_dtype} to match the model "
                f"parameters, got {x.dtype}. Inputs are not converted "
                f"automatically; a floating-point tensor of dtype "
                f"{parameter_dtype} is required."
            )

    def forward(self, x: Tensor) -> Tensor:
        """Map ``[B, 3, 112, 112]`` images to ``[B, 512]`` raw features.

        The output is intentionally **not** L2-normalised: normalisation
        belongs to the classification head / evaluation script.
        """
        self._validate_input(x)

        # ResNet18: conv stem -> four stages -> adaptive average pool ->
        # flatten -> Identity. This is exactly the GAP feature.
        features = self.resnet(x)

        features = self.feature_norm(features)
        features = self.dropout(features)
        features = self.embedding(features)
        features = self.embedding_norm(features)

        return features

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, "
            f"embedding_dim={self.embedding_dim}, "
            f"dropout_p={self.dropout_p}"
        )
