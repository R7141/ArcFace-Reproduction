"""Classification heads for the ArcFace reproduction (stage 2.2).

Three heads share one interface so the training loop can switch experiments by
changing a single string:

* ``SoftmaxHead``     -> ``W x + b`` (no normalisation, no margin, no scale)
* ``NormSoftmaxHead`` -> ``s * cos(theta)`` (no margin)
* ``ArcFaceHead``     -> ``s * cos(theta_y + m)`` for the target class

``SoftmaxHead`` / ``NormSoftmaxHead`` ignore ``labels``; ``ArcFaceHead``
requires them in training and accepts ``labels=None`` for inference.

Every head returns ``[B, num_classes]`` raw logits (no softmax, no loss);
``torch.nn.functional.cross_entropy`` is applied outside. Features must be the
un-normalised ``[B, 512]`` output of the backbone.

Implementation notes
--------------------
* Weight layout follows ``docs/algorithm/implementation-specification.md``:
  the cosine heads store ``weight`` as ``[embedding_dim, num_classes]`` and
  normalise along ``dim=0`` (one unit-norm vector per class).
* ArcFace uses the trigonometric expansion
  ``cos(theta + m) = cos(theta) cos(m) - sin(theta) sin(m)`` and never calls
  ``arccos``. Only the value fed to ``sqrt()`` is clamped to
  ``[-1+eps, 1-eps]``; the raw cosine is kept separately for the guard test and
  for the value returned by that branch.
* When ``theta_y + m > pi`` (equivalently ``cos(theta_y) < -cos(m)``) the
  margin is **not** applied for that sample; the **raw** (unclamped) cosine is
  kept, so the logit is exactly ``s*cos(theta)`` and its gradient still flows
  through the cosine path. This is a project-level engineering guard, not part
  of the paper.
* The margin path is fully differentiable: no ``torch.no_grad()``, no in-place
  rewrite of the caller's tensors.
* No CUDA-specific code; everything works on CPU.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["SoftmaxHead", "NormSoftmaxHead", "ArcFaceHead"]

#: Project defaults (paper: s=64, m=0.5 for ArcFace).
DEFAULT_SCALE: float = 64.0
DEFAULT_MARGIN: float = 0.5

#: Epsilon for L2 normalisation (avoids division by zero).
_NORM_EPS: float = 1e-12
#: Epsilon for clamping cosines before ``sqrt`` (avoids NaN / infinite grads).
_COS_EPS: float = 1e-7


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
def _check_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}.")
    return value


def _check_num_classes(num_classes: object) -> int:
    value = _check_positive_int(num_classes, "num_classes")
    if value < 2:
        raise ValueError(
            f"num_classes must be >= 2 for a classification head, got {value}."
        )
    return value


def _check_scale(scale: object) -> float:
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError(f"scale must be a finite positive number, got {scale!r}.")
    return float(scale)


def _check_margin(margin: object) -> float:
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(margin)
        or margin < 0.0
        or margin > math.pi
    ):
        raise ValueError(
            f"margin must be a finite number of radians in [0, pi], got {margin!r}."
        )
    return float(margin)


def _validate_features(
    features: Tensor,
    *,
    embedding_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    name: str,
) -> int:
    """Validate the shared ``[B, embedding_dim]`` feature contract."""
    if not isinstance(features, Tensor):
        raise TypeError(
            f"{name}: expected a torch.Tensor of features, "
            f"got {type(features).__name__}."
        )
    if features.dim() != 2:
        raise ValueError(
            f"{name}: expected features of shape [B, {embedding_dim}], "
            f"got {tuple(features.shape)} ({features.dim()}D)."
        )
    batch_size, dim = features.shape
    if batch_size < 1:
        raise ValueError(f"{name}: batch size must be >= 1, got {batch_size}.")
    if dim != embedding_dim:
        raise ValueError(
            f"{name}: expected {embedding_dim} feature dimensions, "
            f"got {dim} (shape {tuple(features.shape)})."
        )
    if features.dtype != dtype:
        raise TypeError(
            f"{name}: expected features dtype {dtype}, got {features.dtype}; "
            "inputs are not converted automatically."
        )
    if features.device != device:
        raise ValueError(
            f"{name}: features are on {features.device} but the head parameters "
            f"are on {device}."
        )
    return batch_size


def _validate_labels(
    labels: Tensor | None,
    *,
    batch_size: int,
    num_classes: int,
    device: torch.device,
) -> Tensor:
    """Validate ``[B]`` int64 labels in ``[0, num_classes)``."""
    if labels is None:
        raise ValueError("ArcFaceHead requires labels for training; got None.")
    if not isinstance(labels, Tensor):
        raise TypeError(
            f"ArcFaceHead: expected labels as a torch.Tensor, "
            f"got {type(labels).__name__}."
        )
    if labels.dtype != torch.long:
        raise TypeError(
            f"ArcFaceHead: labels must have dtype torch.long, got {labels.dtype}."
        )
    if labels.dim() != 1:
        raise ValueError(
            f"ArcFaceHead: labels must be 1-D [B], got shape {tuple(labels.shape)}."
        )
    if labels.numel() != batch_size:
        raise ValueError(
            f"ArcFaceHead: expected {batch_size} labels (one per sample), "
            f"got {labels.numel()}."
        )
    if labels.device != device:
        raise ValueError(
            f"ArcFaceHead: labels are on {labels.device} but logits are on {device}."
        )
    if torch.any(labels < 0).item() or torch.any(labels >= num_classes).item():
        raise ValueError(
            f"ArcFaceHead: labels must be in [0, {num_classes}), "
            f"got range [{labels.min().item()}, {labels.max().item()}]."
        )
    return labels


def _init_cosine_weight(num_classes: int, embedding_dim: int) -> nn.Parameter:
    """Linear-like init, stored as ``[embedding_dim, num_classes]``."""
    initial = torch.empty(num_classes, embedding_dim)
    nn.init.kaiming_uniform_(initial, a=math.sqrt(5))
    return nn.Parameter(initial.t().contiguous())


# ---------------------------------------------------------------------------
# heads
# ---------------------------------------------------------------------------
class SoftmaxHead(nn.Module):
    """Plain linear classifier: ``z = W x + b``.

    This is the control baseline: **no** feature normalisation, **no** weight
    normalisation, **no** margin and **no** scale. It intentionally does not
    share the cosine machinery used by the other two heads.
    """

    def __init__(self, num_classes: int, embedding_dim: int = 512) -> None:
        super().__init__()
        self.num_classes = _check_num_classes(num_classes)
        self.embedding_dim = _check_positive_int(embedding_dim, "embedding_dim")
        self.fc = nn.Linear(self.embedding_dim, self.num_classes, bias=True)

    def forward(self, features: Tensor, labels: Tensor | None = None) -> Tensor:
        """``features [B, 512] -> logits [B, C]``. ``labels`` is ignored."""
        _validate_features(
            features,
            embedding_dim=self.embedding_dim,
            dtype=self.fc.weight.dtype,
            device=self.fc.weight.device,
            name="SoftmaxHead",
        )
        return self.fc(features)


class NormSoftmaxHead(nn.Module):
    """Normalised softmax without margin: ``z = s * <x_hat, w_hat>``.

    Equivalent to ArcFace with ``m = 0``. No bias, no margin.
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 512,
        scale: float = DEFAULT_SCALE,
    ) -> None:
        super().__init__()
        self.num_classes = _check_num_classes(num_classes)
        self.embedding_dim = _check_positive_int(embedding_dim, "embedding_dim")
        self.scale = _check_scale(scale)
        self.weight = _init_cosine_weight(self.num_classes, self.embedding_dim)

    def forward(self, features: Tensor, labels: Tensor | None = None) -> Tensor:
        """``features [B, 512] -> logits [B, C]``. ``labels`` is ignored."""
        _validate_features(
            features,
            embedding_dim=self.embedding_dim,
            dtype=self.weight.dtype,
            device=self.weight.device,
            name="NormSoftmaxHead",
        )
        features_hat = F.normalize(features, p=2, dim=1, eps=_NORM_EPS)
        weight_hat = F.normalize(self.weight, p=2, dim=0, eps=_NORM_EPS)
        return (features_hat @ weight_hat) * self.scale


class ArcFaceHead(nn.Module):
    """Additive angular margin classifier.

    ``z_y = s * cos(theta_y + m)`` for the target class and
    ``z_j = s * cos(theta_j)`` for the others. When ``labels`` is ``None`` the
    head runs in inference mode and returns ``s * cos(theta)`` for all classes.

    With ``margin=0`` the head is numerically identical to ``NormSoftmaxHead``:
    the margin transform (including the cosine clamp) is skipped entirely, so
    the two heads agree even at ``|cos| -> 1``.
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 512,
        scale: float = DEFAULT_SCALE,
        margin: float = DEFAULT_MARGIN,
    ) -> None:
        super().__init__()
        self.num_classes = _check_num_classes(num_classes)
        self.embedding_dim = _check_positive_int(embedding_dim, "embedding_dim")
        self.scale = _check_scale(scale)
        self.margin = _check_margin(margin)
        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)
        self.weight = _init_cosine_weight(self.num_classes, self.embedding_dim)

    def forward(self, features: Tensor, labels: Tensor | None = None) -> Tensor:
        """``features [B, 512] (+ labels [B]) -> logits [B, C]``."""
        batch_size = _validate_features(
            features,
            embedding_dim=self.embedding_dim,
            dtype=self.weight.dtype,
            device=self.weight.device,
            name="ArcFaceHead",
        )

        features_hat = F.normalize(features, p=2, dim=1, eps=_NORM_EPS)
        weight_hat = F.normalize(self.weight, p=2, dim=0, eps=_NORM_EPS)
        cos_theta = features_hat @ weight_hat  # [B, C], in [-1, 1]

        # Inference: plain cosine logits, no margin.
        if labels is None:
            return cos_theta * self.scale

        labels = _validate_labels(
            labels,
            batch_size=batch_size,
            num_classes=self.num_classes,
            device=cos_theta.device,
        )

        # ArcFace with m=0 must be *exactly* Norm-Softmax, including at the
        # |cos| -> 1 boundary. Skip the clamp/margin transform entirely instead
        # of clamping the target cosine to 1 - eps (which would make the two
        # heads differ by ~s*eps on antiparallel inputs).
        if self.margin == 0.0:
            return cos_theta * self.scale

        # Two distinct values of the target cosine are kept on purpose:
        #   * ``cos_y``      -- the raw cosine. It drives the theta + m > pi
        #                       decision and is returned unchanged by the guard
        #                       branch (requirement: never return the clamped
        #                       value there, so the logit stays exactly s*cos);
        #   * ``cos_y_safe`` -- clipped into [-1+eps, 1-eps]. It is used only
        #                       inside sqrt(), where |cos| -> 1 would otherwise
        #                       produce NaN / infinite derivatives.
        # Using the clamped value in the guard branch would both alter the
        # logit and zero its gradient (clamp has no gradient outside its range).
        cos_y = cos_theta.gather(1, labels.view(-1, 1)).squeeze(1)
        cos_y_safe = cos_y.clamp(-1.0 + _COS_EPS, 1.0 - _COS_EPS)
        sin_y = torch.sqrt(1.0 - cos_y_safe.square())

        # cos(theta + m) = cos(theta) cos(m) - sin(theta) sin(m)
        phi = cos_y_safe * self.cos_m - sin_y * self.sin_m

        # Guard: theta + m > pi  <=>  cos(theta) < -cos(m), judged on the RAW
        # cosine. Those samples keep their unclamped cosine so the target logit
        # remains monotonically decreasing and gradients still reach it.
        phi = torch.where(cos_y >= -self.cos_m, phi, cos_y)

        # Replace only the ground-truth column (out-of-place scatter).
        logits = cos_theta.scatter(1, labels.view(-1, 1), phi.unsqueeze(1))
        return logits * self.scale
