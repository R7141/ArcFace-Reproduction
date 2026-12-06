"""End-to-end single-image face detection + five-point alignment (Stage C2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from data_pipeline.preprocessing import load_rgb_image

from ._image import as_rgb_array
from .aligner import align_face
from .detector import (
    DEFAULT_DET_THRESH,
    DEFAULT_NMS_THRESH,
    FaceDetection,
    SCRFDDetector,
)
from .exceptions import MultipleFacesDetectedError, NoFaceDetectedError

__all__ = ["FaceAlignmentPipeline", "FaceAlignmentResult"]

_SELECTIONS = ("single", "largest", "highest_score")


@dataclass(frozen=True)
class FaceAlignmentResult:
    """Result of one image processed through detection and alignment.

    ``aligned_image`` is a 112x112 RGB PIL image.  ``bbox`` and ``landmarks``
    are in the **original image** coordinate system.  The result deliberately
    stops before tensor conversion; use the frozen
    :mod:`data_pipeline.preprocessing` transform for that step.
    """

    aligned_image: Image.Image
    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray
    score: float
    all_faces: tuple[FaceDetection, ...]


def _as_rgb_array(image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, (str, Path)):
        return as_rgb_array(load_rgb_image(image))
    return as_rgb_array(image)


class FaceAlignmentPipeline:
    """Detect faces, select one, and align it to 112x112 RGB.

    Parameters
    ----------
    model_path:
        Local path to a five-keypoint SCRFD ONNX model.
    providers:
        ONNX Runtime providers; defaults to CPU.
    det_thresh / nms_thresh:
        Detector thresholds.
    input_size:
        Optional ``(width, height)`` detector input size.
    detector:
        Optional detector-like object with ``detect(image) -> list``.  Used by
        unit tests; production callers should pass ``model_path``.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        providers: Sequence[str] | None = None,
        det_thresh: float = DEFAULT_DET_THRESH,
        nms_thresh: float = DEFAULT_NMS_THRESH,
        input_size: tuple[int, int] | None = None,
        detector: Any | None = None,
    ) -> None:
        self.detector = (
            detector
            if detector is not None
            else SCRFDDetector(
                model_path,
                providers=providers,
                input_size=input_size,
                det_thresh=det_thresh,
                nms_thresh=nms_thresh,
            )
        )

    def process(
        self,
        image: str | Path | Image.Image | np.ndarray,
        *,
        face_selection: str = "single",
    ) -> FaceAlignmentResult:
        """Detect faces, apply the selection policy, and align one face.

        Parameters
        ----------
        image:
            Path, RGB PIL image, or RGB ``uint8`` ``(H, W, 3)`` ndarray.
        face_selection:
            ``"single"`` (default; rejects multiple faces), ``"largest"`` or
            ``"highest_score"``.

        Raises
        ------
        NoFaceDetectedError
            No face was detected.
        MultipleFacesDetectedError
            Several faces were detected with ``face_selection="single"``.
        InvalidLandmarksError
            The selected face's five points cannot be used for alignment.
        """

        if face_selection not in _SELECTIONS:
            raise ValueError(
                f"face_selection must be one of {_SELECTIONS}, got {face_selection!r}"
            )
        rgb = _as_rgb_array(image)
        detections = tuple(self.detector.detect(rgb))
        if not detections:
            raise NoFaceDetectedError("no face detected in the input image")
        if len(detections) > 1 and face_selection == "single":
            boxes = [tuple(round(float(v), 1) for v in item.bbox) for item in detections]
            raise MultipleFacesDetectedError(
                f"detected {len(detections)} faces but face_selection='single'; "
                f"boxes={boxes}"
            )

        if face_selection == "highest_score":
            selected = max(detections, key=lambda item: item.score)
        elif face_selection == "largest":
            def area(item: FaceDetection) -> float:
                box = item.bbox
                return max(0.0, float(box[2] - box[0])) * max(
                    0.0, float(box[3] - box[1])
                )

            selected = max(detections, key=area)
        else:
            selected = detections[0]

        aligned = align_face(rgb, selected.landmarks)
        aligned_image = Image.fromarray(aligned, mode="RGB")
        return FaceAlignmentResult(
            aligned_image=aligned_image,
            bbox=tuple(float(value) for value in selected.bbox),
            landmarks=np.array(selected.landmarks, dtype=np.float32, copy=True),
            score=float(selected.score),
            all_faces=detections,
        )
