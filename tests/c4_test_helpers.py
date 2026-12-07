"""Shared fakes/helpers for Stage C4 tests."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
from PIL import Image

from face_pipeline.aligner import ARCFACE_112_TEMPLATE
from feature_store import Identity, StoredFeature
from inference import CheckpointMeta, RecognitionResult

SHA_A = "a" * 64
SHA_B = "b" * 64


def normalized(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=512).astype(np.float32)
    return vector / np.linalg.norm(vector)


def basis(index: int) -> np.ndarray:
    vector = np.zeros(512, dtype=np.float32)
    vector[index] = 1.0
    return vector


def make_meta(
    *,
    sha256: str = SHA_A,
    format_version: int = 2,
    extractor_version: str = "c3-v1",
    embedding_dim: int = 512,
    normalization: str = "l2",
) -> CheckpointMeta:
    return CheckpointMeta(
        path=None,
        sha256=sha256,
        format_version=format_version,
        epoch=10,
        global_step=76650,
        samples_seen=4905600,
        model_config={
            "head_type": "arcface",
            "num_classes": 10,
            "embedding_dim": embedding_dim,
        },
        embedding_dim=embedding_dim,
        normalization=normalization,
        extractor_version=extractor_version,
    )


def make_result(
    embedding: Any,
    *,
    meta: CheckpointMeta | None = None,
    det_score: float = 0.9,
) -> RecognitionResult:
    return RecognitionResult(
        embedding=np.asarray(embedding, dtype=np.float32),
        aligned_image=Image.new("RGB", (112, 112), (10, 20, 30)),
        bbox=(0.0, 0.0, 112.0, 112.0),
        landmarks=np.array(ARCFACE_112_TEMPLATE, dtype=np.float32, copy=True),
        det_score=det_score,
        checkpoint_meta=meta or make_meta(),
    )


def make_identity(identity_id: str, name: str | None = None) -> Identity:
    return Identity(
        identity_id=identity_id,
        name=name or identity_id,
        created_at="2026-12-07T00:00:00Z",
        updated_at="2026-12-07T00:00:00Z",
    )


def make_feature(
    identity_id: str,
    embedding: Any,
    *,
    feature_id: str | None = None,
    sha256: str = SHA_A,
    format_version: int = 2,
    extractor_version: str = "c3-v1",
    embedding_dim: int = 512,
    normalization: str = "l2",
) -> StoredFeature:
    return StoredFeature(
        feature_id=feature_id or f"feat-{uuid.uuid4().hex}",
        identity_id=identity_id,
        embedding=np.asarray(embedding, dtype=np.float32),
        embedding_dim=embedding_dim,
        normalization=normalization,
        checkpoint_sha256=sha256,
        checkpoint_format_version=format_version,
        extractor_version=extractor_version,
        created_at="2026-12-07T00:00:00Z",
        source_label=None,
    )


class FakeRecognizer:
    """Return configured results, exceptions or a fixed result per call."""

    def __init__(self, results: Any) -> None:
        self._results = results
        self.calls: list[tuple[Any, str]] = []

    def extract_from_image(self, image: Any, *, face_selection: str = "single"):
        self.calls.append((image, face_selection))
        if isinstance(self._results, dict):
            result = self._results[image]
        elif isinstance(self._results, list):
            result = self._results.pop(0)
        else:
            result = self._results
        if isinstance(result, BaseException):
            raise result
        return result


class FakeFeatureStore:
    def __init__(
        self,
        identities: list[Identity],
        features: dict[str, list[StoredFeature]],
    ) -> None:
        self._identities = list(identities)
        self._features = {
            identity.identity_id: list(features.get(identity.identity_id, []))
            for identity in identities
        }
        self.list_features_calls: list[str] = []

    def list_identities(self) -> list[Identity]:
        return list(self._identities)

    def list_features(self, identity_id: str) -> list[StoredFeature]:
        self.list_features_calls.append(identity_id)
        return list(self._features.get(identity_id, []))
