"""Unified ArcFace inference service (Stage C3).

The recognizer glues together three existing pieces:

``face_pipeline.FaceAlignmentPipeline`` -> ``build_transform()`` ->
``FaceRecognitionModel.extract_features(normalize=True)``.

It deliberately does **not** implement 1:1 verification thresholds, 1:N search
or a GUI; those belong to later stages.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image

from data_pipeline.preprocessing import build_transform
from evaluation.verification import load_model_from_checkpoint
from face_pipeline import FaceAlignmentPipeline

from .exceptions import (
    CheckpointLoadError,
    DeviceUnavailableError,
    EmbeddingValidationError,
    InferenceError,
    ModelContractError,
)

__all__ = [
    "EMBEDDING_DIM",
    "EXTRACTOR_VERSION",
    "NORM_TOLERANCE",
    "CheckpointMeta",
    "FaceRecognizer",
    "RecognitionResult",
]

EMBEDDING_DIM = 512
NORM_TOLERANCE = 1e-4
EXTRACTOR_VERSION = "c3-v1"

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class CheckpointMeta:
    """Traceable metadata for the checkpoint used to extract a feature."""

    path: str | None
    sha256: str
    format_version: int
    epoch: int
    global_step: int
    samples_seen: int
    model_config: Mapping[str, Any]
    embedding_dim: int = EMBEDDING_DIM
    normalization: str = "l2"
    extractor_version: str = EXTRACTOR_VERSION


@dataclass(frozen=True)
class RecognitionResult:
    """One image after detection, alignment and embedding extraction."""

    embedding: np.ndarray
    aligned_image: Image.Image
    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray
    det_score: float
    checkpoint_meta: CheckpointMeta


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, str):
        try:
            resolved = torch.device(device)
        except (RuntimeError, ValueError) as exc:
            raise DeviceUnavailableError(f"invalid torch device {device!r}") from exc
    else:
        raise DeviceUnavailableError(
            f"device must be a str or torch.device, got {type(device).__name__}"
        )

    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise DeviceUnavailableError(
                "CUDA was requested but torch.cuda.is_available() is False"
            )
        index = 0 if resolved.index is None else resolved.index
        if index < 0 or index >= torch.cuda.device_count():
            raise DeviceUnavailableError(
                f"CUDA device index {index} is unavailable; "
                f"visible devices: {torch.cuda.device_count()}"
            )
    elif resolved.type != "cpu":
        raise DeviceUnavailableError(
            f"unsupported device type {resolved.type!r}; use 'cpu' or 'cuda[:index]'"
        )
    return resolved


def _as_aligned_rgb_image(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        pil = image.convert("RGB")
    elif isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"aligned image must have shape (H, W, 3), got {array.shape}")
        if array.dtype != np.uint8:
            raise ValueError(f"aligned image must be uint8 RGB, got {array.dtype}")
        pil = Image.fromarray(array)
    else:
        raise TypeError(
            "aligned image must be a PIL.Image or numpy.ndarray, "
            f"got {type(image).__name__}"
        )
    if pil.size != (112, 112):
        raise ValueError(f"aligned image must be 112x112, got {pil.size}")
    return pil


def _to_embedding_array(raw: Any) -> np.ndarray:
    if not isinstance(raw, torch.Tensor):
        raise EmbeddingValidationError(
            "extract_features() must return a torch.Tensor, "
            f"got {type(raw).__name__}"
        )
    array = raw.detach().to(device="cpu", dtype=torch.float32).numpy()
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 2 and array.shape[0] == 1:
        array = array[0]
    if array.shape != (EMBEDDING_DIM,):
        raise EmbeddingValidationError(
            f"embedding must have shape ({EMBEDDING_DIM},), got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise EmbeddingValidationError("embedding contains NaN or Inf")
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm == 0.0:
        raise EmbeddingValidationError("embedding is a zero or non-finite vector")
    if abs(norm - 1.0) > NORM_TOLERANCE:
        raise EmbeddingValidationError(
            f"embedding is not L2-normalised: norm={norm!r}, "
            f"tolerance={NORM_TOLERANCE}"
        )
    return np.ascontiguousarray(array, dtype=np.float32)


class FaceRecognizer:
    """Load a trained ArcFace checkpoint and extract 512-D unit features.

    Parameters
    ----------
    checkpoint_path:
        Path to a project v2 checkpoint.  Required unless ``model`` is injected.
    detector_model_path:
        Path to the SCRFD KPS ONNX model used by C2.  Required unless
        ``detector`` is injected.
    device:
        ``"cpu"`` (default) or ``"cuda[:index]"``.  Requesting CUDA when it is
        unavailable raises :class:`DeviceUnavailableError`; there is no silent
        fallback to CPU.
    model, checkpoint_meta, detector:
        Injection hooks for unit tests.  Production callers should pass
        ``checkpoint_path`` and ``detector_model_path``.
    providers:
        Optional ONNX Runtime providers forwarded to C2.
    transform:
        Optional preprocessing callable; defaults to the frozen
        :func:`data_pipeline.preprocessing.build_transform`.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        detector_model_path: str | Path | None = None,
        device: str | torch.device = "cpu",
        *,
        model: Any | None = None,
        checkpoint_meta: CheckpointMeta | None = None,
        detector: Any | None = None,
        providers: Sequence[str] | None = None,
        transform: Any | None = None,
    ) -> None:
        self._closed = False
        self.device = _resolve_device(device)
        self._transform = transform or build_transform()
        injected = model is not None

        if model is None:
            if checkpoint_path is None:
                raise CheckpointLoadError(
                    "checkpoint_path is required unless a model is injected"
                )
            path = Path(checkpoint_path)
            if not path.is_file():
                raise CheckpointLoadError(f"checkpoint file not found: {path}")
            try:
                model, raw_meta = load_model_from_checkpoint(path, device=self.device)
            except Exception as exc:  # noqa: BLE001 - wrap loader failures
                raise CheckpointLoadError(
                    f"failed to load checkpoint {path}: {exc}"
                ) from exc
            checkpoint_meta = self._build_meta(path, raw_meta)
        else:
            for attribute in ("to", "eval", "extract_features"):
                if not callable(getattr(model, attribute, None)):
                    raise TypeError(
                        f"injected model must provide a callable {attribute}()"
                    )
            if checkpoint_meta is None:
                raise CheckpointLoadError(
                    "checkpoint_meta is required when a model is injected"
                )

        assert checkpoint_meta is not None  # for type checkers
        self._validate_meta(checkpoint_meta)
        self.model = model
        if injected:
            self.model.to(self.device)
        self.model.eval()
        self.checkpoint_meta = checkpoint_meta

        try:
            self._aligner = FaceAlignmentPipeline(
                detector_model_path,
                providers=providers,
                detector=detector,
            )
        except Exception:
            self.model = None
            raise

    # ------------------------------------------------------------------
    # metadata helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_meta(meta: CheckpointMeta) -> None:
        if not isinstance(meta, CheckpointMeta):
            raise TypeError(
                f"checkpoint_meta must be CheckpointMeta, got {type(meta).__name__}"
            )
        if meta.format_version != 2:
            raise ModelContractError(
                f"unsupported checkpoint format_version {meta.format_version!r}; "
                "only v2 is supported"
            )
        if meta.embedding_dim != EMBEDDING_DIM:
            raise ModelContractError(
                f"checkpoint embedding_dim must be {EMBEDDING_DIM}, "
                f"got {meta.embedding_dim!r}"
            )
        if not isinstance(meta.sha256, str) or not _SHA256_RE.match(meta.sha256):
            raise ModelContractError(
                f"checkpoint_meta.sha256 must be a 64-char hex digest, "
                f"got {meta.sha256!r}"
            )
        if meta.normalization != "l2":
            raise ModelContractError(
                f"checkpoint_meta.normalization must be 'l2', "
                f"got {meta.normalization!r}"
            )
        if not isinstance(meta.extractor_version, str) or not meta.extractor_version.strip():
            raise ModelContractError("checkpoint_meta.extractor_version must be non-empty")
        if not isinstance(meta.model_config, Mapping):
            raise ModelContractError("checkpoint_meta.model_config must be a mapping")
        head_type = meta.model_config.get("head_type")
        if not isinstance(head_type, str) or head_type.strip().lower() != "arcface":
            raise ModelContractError(
                "FaceRecognizer requires an ArcFace checkpoint; "
                f"checkpoint_meta.model_config.head_type={head_type!r}"
            )

    @staticmethod
    def _build_meta(path: Path, raw: Mapping[str, Any]) -> CheckpointMeta:
        if not isinstance(raw, Mapping):
            raise ModelContractError("checkpoint loader must return metadata mapping")
        if raw.get("format_version") != 2:
            raise ModelContractError(
                f"unsupported checkpoint format_version {raw.get('format_version')!r}; "
                "only v2 is supported"
            )
        config = raw.get("model_config")
        if not isinstance(config, Mapping):
            raise ModelContractError("checkpoint model_config is missing")
        head_type = config.get("head_type")
        if not isinstance(head_type, str) or head_type.strip().lower() != "arcface":
            raise ModelContractError(
                "FaceRecognizer requires an ArcFace checkpoint; "
                f"model_config.head_type={head_type!r}"
            )
        missing = [
            key
            for key in ("num_classes", "embedding_dim")
            if key not in config
        ]
        if missing:
            raise ModelContractError(
                f"checkpoint model_config is missing key(s): {missing}"
            )
        embedding_dim = config["embedding_dim"]
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int):
            raise ModelContractError(
                f"model_config.embedding_dim must be an int, got {embedding_dim!r}"
            )
        if embedding_dim != EMBEDDING_DIM:
            raise ModelContractError(
                f"model_config.embedding_dim must be {EMBEDDING_DIM}, "
                f"got {embedding_dim}"
            )
        num_classes = config["num_classes"]
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ModelContractError(
                f"model_config.num_classes must be an int >= 2, got {num_classes!r}"
            )

        def nonnegative_int(name: str) -> int:
            value = raw.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ModelContractError(
                    f"checkpoint metadata {name!r} must be a non-negative int, "
                    f"got {value!r}"
                )
            return value

        return CheckpointMeta(
            path=str(path),
            sha256=_sha256_file(path),
            format_version=2,
            epoch=nonnegative_int("epoch"),
            global_step=nonnegative_int("global_step"),
            samples_seen=nonnegative_int("samples_seen"),
            model_config=dict(config),
            embedding_dim=embedding_dim,
            normalization="l2",
            extractor_version=EXTRACTOR_VERSION,
        )

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Release references to the model and detector (idempotent)."""

        if not self._closed:
            self.model = None
            self._aligner = None
            self._closed = True

    def __enter__(self) -> FaceRecognizer:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    def _require_ready(self) -> None:
        if self._closed:
            raise InferenceError("recognizer is closed")

    # ------------------------------------------------------------------
    # public inference API
    # ------------------------------------------------------------------
    def extract_from_image(
        self,
        image: str | Path | Image.Image | np.ndarray,
        *,
        face_selection: str = "single",
    ) -> RecognitionResult:
        """Detect, align and embed one image.

        C2 exceptions (``NoFaceDetectedError``, ``MultipleFacesDetectedError``,
        ``InvalidLandmarksError``, ...) are propagated unchanged.
        """

        self._require_ready()
        aligned = self._aligner.process(image, face_selection=face_selection)
        embedding = self._embedding_from_aligned(aligned.aligned_image)
        return RecognitionResult(
            embedding=embedding,
            aligned_image=aligned.aligned_image,
            bbox=tuple(float(value) for value in aligned.bbox),
            landmarks=np.array(aligned.landmarks, dtype=np.float32, copy=True),
            det_score=float(aligned.score),
            checkpoint_meta=self.checkpoint_meta,
        )

    def extract_embedding_from_aligned(
        self, aligned_image: Image.Image | np.ndarray
    ) -> np.ndarray:
        """Extract an embedding from an already aligned 112x112 RGB image."""

        self._require_ready()
        return self._embedding_from_aligned(aligned_image)

    def _embedding_from_aligned(
        self, aligned_image: Image.Image | np.ndarray
    ) -> np.ndarray:
        pil = _as_aligned_rgb_image(aligned_image)
        tensor = self._transform(pil)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                "preprocessing transform must return a torch.Tensor, "
                f"got {type(tensor).__name__}"
            )
        if tuple(tensor.shape) != (3, 112, 112):
            raise ValueError(
                f"preprocessing transform must return (3,112,112), "
                f"got {tuple(tensor.shape)}"
            )
        batch = tensor.unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.inference_mode():
            raw = self.model.extract_features(batch, normalize=True)
        return _to_embedding_array(raw)
