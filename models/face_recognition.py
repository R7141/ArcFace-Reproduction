"""Unified face recognition model (stage 2.3).

The model wires the stage-2.1 backbone to one of the stage-2.2 classification
heads and exposes exactly two output paths:

======================  =========================================  ==================
call                    output                                     use
======================  =========================================  ==================
``model(images, labels)``  ``[B, C]`` logits                       training (CE loss)
``model(images)``          ``[B, C]`` logits, no margin            inference
``extract_features(x)``    ``[B, 512]`` raw embedding              verification
``extract_features(x, normalize=True)``  ``[B, 512]`` unit norm  cosine similarity
======================  =========================================  ==================

Design rules
------------
* The backbone output is **never** normalised inside the backbone; the model's
  ``extract_features(..., normalize=True)`` is the only place that applies L2
  normalisation, and it does so explicitly.
* Classification logits and verification embeddings are separate APIs and must
  not be confused: logits are ``[B, C]`` and carry a margin during training,
  embeddings are ``[B, 512]`` and never carry a margin.
* No optimizer, scheduler, loss or dataset is created here. ``CrossEntropyLoss``
  is applied by the caller on the returned logits.
* No CUDA-specific calls: move the model with ``model.to(device)``.
* Validation is delegated: images go through the backbone validator, labels
  through the ArcFace head validator. The model only adds the two checks that
  belong to its own contract (non-empty batch, and "ArcFace needs labels while
  training").

Example
-------
::

    model = FaceRecognitionModel(num_classes=10_000, head_type="arcface")
    logits = model(images, labels)          # training
    loss = F.cross_entropy(logits, labels)

    model.eval()
    scores = model(images)                  # s * cos(theta), no margin
    emb = model.extract_features(images, normalize=True)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .backbone import ResNet18Backbone
from .factory import build_classification_head

__all__ = ["FaceRecognitionModel"]


class FaceRecognitionModel(nn.Module):
    """Backbone + classification head with a stable train/inference contract.

    Parameters
    ----------
    num_classes:
        Number of training identities ``C`` (>= 2).
    head_type:
        ``"softmax"``, ``"norm_softmax"`` or ``"arcface"`` (case-insensitive).
        Defaults to the project's core method, ``"arcface"``.
    embedding_dim:
        Backbone output width, ``512`` by default.
    scale:
        Logit scale for the cosine heads; ``None`` keeps the project default
        (64). Rejected for ``"softmax"``.
    margin:
        Angular margin in radians for ``"arcface"``; ``None`` keeps the project
        default (0.5). Rejected for the other heads.
    """

    def __init__(
        self,
        num_classes: int,
        head_type: str = "arcface",
        embedding_dim: int = 512,
        scale: float | None = None,
        margin: float | None = None,
    ) -> None:
        super().__init__()

        if not isinstance(head_type, str):
            raise TypeError(
                f"head_type must be a str, got {type(head_type).__name__}."
            )

        # Build the head first: it validates head_type, num_classes, scale and
        # margin, so a misconfiguration fails before the (costly) backbone.
        self.head = build_classification_head(
            head_type,
            num_classes,
            embedding_dim,
            scale=scale,
            margin=margin,
        )
        self.head_type = head_type.strip().lower()
        self.num_classes = self.head.num_classes
        self.embedding_dim = self.head.embedding_dim
        self.backbone = ResNet18Backbone(embedding_dim=self.embedding_dim)

        # Resolved hyper-parameters, kept as plain attributes for traceability.
        # Softmax has neither, so both stay ``None``.
        self.scale = getattr(self.head, "scale", None)
        self.margin = getattr(self.head, "margin", None)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _backbone_features(self, images: Tensor) -> Tensor:
        """Run the backbone, rejecting the degenerate empty batch early.

        A zero-sample batch would otherwise fail inside ``BatchNorm`` with a
        message that depends on train/eval mode; the model contract is simply
        "batch size must be >= 1".
        """
        if isinstance(images, Tensor) and images.dim() == 4 and images.shape[0] < 1:
            raise ValueError(
                f"{type(self).__name__}: images batch size must be >= 1, got 0."
            )
        return self.backbone(images)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def forward(self, images: Tensor, labels: Tensor | None = None) -> Tensor:
        """Return ``[B, C]`` classification logits (no softmax applied).

        * ArcFace + ``labels``: target logits carry the angular margin.
        * ArcFace + ``labels=None`` in ``eval()``: plain ``s * cos(theta)``.
        * ArcFace + ``labels=None`` in ``train()``: ambiguous call, raises
          ``ValueError`` (use ``extract_features`` for embeddings).
        * Softmax / Norm-Softmax: ``labels`` is accepted for a uniform training
          loop and ignored.
        """
        features = self._backbone_features(images)

        # Keep classification-head calculations in FP32 when AMP is enabled.
        # The backbone can still benefit from autocast mixed precision.
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.float()
            if self.head_type == "arcface":
                if labels is None and self.training:
                    raise ValueError(
                        "FaceRecognitionModel(head_type='arcface') requires labels "
                        "in training mode. Pass labels for margin logits, call "
                        "model.eval() for inference logits without margin, or use "
                        "extract_features(...) to obtain embeddings."
                    )
                return self.head(features, labels)

            return self.head(features)

    def extract_features(self, images: Tensor, normalize: bool = False) -> Tensor:
        """Return ``[B, embedding_dim]`` features, optionally L2-normalised.

        ``normalize=False`` (default) returns the raw backbone output, matching
        the stage-2.1 contract. ``normalize=True`` returns unit-norm vectors for
        cosine-similarity based verification; this is the only place the model
        applies L2 normalisation.
        """
        features = self._backbone_features(images)
        if normalize:
            features = F.normalize(features, p=2, dim=1, eps=1e-12)
        return features

    def extra_repr(self) -> str:
        return (
            f"head_type={self.head_type!r}, "
            f"num_classes={self.num_classes}, "
            f"embedding_dim={self.embedding_dim}, "
            f"scale={self.scale}, margin={self.margin}"
        )
