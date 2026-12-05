"""Verification evaluation: embeddings, cosine similarity and 10-fold accuracy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor

from data_pipeline.preprocessing import build_transform
from data_pipeline.verification import VerificationSet, load_verification_set

from .metrics import DEFAULT_FOLDS, evaluate_scores

__all__ = [
    "VerificationEvaluation",
    "evaluate_bin",
    "evaluate_set",
    "extract_embeddings",
    "load_model_from_checkpoint",
    "pair_scores",
]


@dataclass(frozen=True)
class VerificationEvaluation:
    name: str
    num_images: int
    num_pairs: int
    protocol: str
    result: dict

    @property
    def mean_accuracy(self) -> float:
        return float(self.result["accuracy_mean"])

    @property
    def std_accuracy(self) -> float:
        return float(self.result["accuracy_std"])


def extract_embeddings(
    model: torch.nn.Module,
    vset: VerificationSet,
    *,
    batch_size: int = 256,
    device: str | torch.device = "cuda",
    transform=None,
) -> Tensor:
    """Return ``[num_images, 512]`` L2-normalised embeddings on CPU."""

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    transform = transform or build_transform()
    device = torch.device(device)

    was_training = model.training
    model.eval()
    chunks: list[Tensor] = []
    try:
        with torch.no_grad():
            for start in range(0, vset.num_images, batch_size):
                stop = min(start + batch_size, vset.num_images)
                tensors = [transform(vset.face(i)) for i in range(start, stop)]
                batch = torch.stack(tensors).to(device, non_blocking=False)
                embeddings = model.extract_features(batch, normalize=True)
                chunks.append(embeddings.detach().float().cpu())
    finally:
        if was_training:
            model.train()

    return torch.cat(chunks, dim=0)


def pair_scores(embeddings: Tensor) -> np.ndarray:
    """Cosine similarity per pair (``embeddings[2i] · embeddings[2i+1]``)."""

    if embeddings.ndim != 2:
        raise ValueError(f"expected [N, D] embeddings, got {tuple(embeddings.shape)}")
    if embeddings.shape[0] % 2 != 0:
        raise ValueError(
            f"expected an even number of embeddings, got {embeddings.shape[0]}"
        )
    norms = embeddings.norm(dim=1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-4):
        raise ValueError("embeddings are not L2-normalised")
    left = embeddings[0::2]
    right = embeddings[1::2]
    return (left * right).sum(dim=1).double().numpy()


def evaluate_set(
    model: torch.nn.Module,
    vset: VerificationSet,
    *,
    batch_size: int = 256,
    device: str | torch.device = "cuda",
    k: int = DEFAULT_FOLDS,
) -> VerificationEvaluation:
    """Evaluate one verification set with the 10-fold protocol."""

    embeddings = extract_embeddings(
        model, vset, batch_size=batch_size, device=device
    )
    scores = pair_scores(embeddings)
    result = evaluate_scores(scores, list(vset.issame), k=k)
    result["score_min"] = float(scores.min())
    result["score_max"] = float(scores.max())
    result["score_mean_same"] = float(
        np.mean([s for s, same in zip(scores, vset.issame) if same])
    )
    result["score_mean_diff"] = float(
        np.mean([s for s, same in zip(scores, vset.issame) if not same])
    )
    return VerificationEvaluation(
        name=vset.name,
        num_images=vset.num_images,
        num_pairs=vset.num_pairs,
        protocol="LFW 10-fold, contiguous 600-pair folds, threshold on train folds",
        result=result,
    )


def evaluate_bin(
    model: torch.nn.Module,
    path: str | Path,
    *,
    batch_size: int = 256,
    device: str | torch.device = "cuda",
    k: int = DEFAULT_FOLDS,
) -> VerificationEvaluation:
    vset = load_verification_set(path)
    return evaluate_set(model, vset, batch_size=batch_size, device=device, k=k)


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, dict]:
    """Build ``FaceRecognitionModel`` from a v2 checkpoint and load its weights."""

    from models import FaceRecognitionModel

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in payload or "model_config" not in payload:
        raise ValueError(
            f"{checkpoint_path}: not a v2 checkpoint (missing model_state_dict/model_config)"
        )
    mc = payload["model_config"]
    model = FaceRecognitionModel(
        num_classes=int(mc["num_classes"]),
        head_type=str(mc["head_type"]),
        embedding_dim=int(mc.get("embedding_dim", 512)),
        scale=mc.get("scale"),
        margin=mc.get("margin"),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    meta = {
        "checkpoint": str(checkpoint_path),
        "format_version": payload.get("format_version"),
        "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "samples_seen": payload.get("samples_seen"),
        "model_config": mc,
        "training_config": payload.get("training_config", {}),
    }
    return model, meta
