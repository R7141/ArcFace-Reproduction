"""SCRFD five-keypoint detector adapter (Stage C2).

The detector uses ONNX Runtime on CPU by default.  Model weights are **not**
part of this repository; see ``docs/face-detection-alignment.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from ._image import as_rgb_array
from .exceptions import (
    InvalidDetectionError,
    InvalidLandmarksError,
    ModelLoadError,
)

__all__ = [
    "DEFAULT_DET_THRESH",
    "DEFAULT_INPUT_SIZE",
    "DEFAULT_NMS_THRESH",
    "FaceDetection",
    "SCRFDDetector",
]

#: Detection defaults live here only; other modules import them.
DEFAULT_DET_THRESH = 0.5
DEFAULT_NMS_THRESH = 0.4
DEFAULT_INPUT_SIZE = (640, 640)

#: SCRFD's own input normalisation (RGB, 127.5 mean, 128.0 std).
_INPUT_MEAN = 127.5
_INPUT_STD = 128.0


@dataclass(frozen=True)
class FaceDetection:
    """One detected face in the original image coordinate system.

    ``bbox`` is ``(x1, y1, x2, y2)``; ``landmarks`` is ``(5, 2)`` in the
    detector's order: left eye, right eye, nose, left mouth corner, right mouth
    corner.
    """

    bbox: np.ndarray
    score: float
    landmarks: np.ndarray

    def __post_init__(self) -> None:
        bbox = np.asarray(self.bbox, dtype=np.float32)
        if bbox.shape != (4,) or not np.isfinite(bbox).all():
            raise InvalidDetectionError(
                f"bbox must be a finite (4,) array, got {bbox!r}"
            )
        landmarks = np.asarray(self.landmarks, dtype=np.float32)
        if landmarks.shape != (5, 2) or not np.isfinite(landmarks).all():
            raise InvalidLandmarksError(
                f"landmarks must be a finite (5, 2) array, got {landmarks.shape}"
            )
        score = float(self.score)
        if not np.isfinite(score):
            raise InvalidDetectionError(f"score must be finite, got {score!r}")
        object.__setattr__(self, "bbox", bbox)
        object.__setattr__(self, "landmarks", landmarks)
        object.__setattr__(self, "score", score)


def _distance2bbox(
    points: np.ndarray, distance: np.ndarray, max_shape: tuple[int, int] | None = None
) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = np.clip(x1, 0, max_shape[1])
        y1 = np.clip(y1, 0, max_shape[0])
        x2 = np.clip(x2, 0, max_shape[1])
        y2 = np.clip(y2, 0, max_shape[0])
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(
    points: np.ndarray, distance: np.ndarray, max_shape: tuple[int, int] | None = None
) -> np.ndarray:
    preds: list[np.ndarray] = []
    for index in range(0, distance.shape[1], 2):
        px = points[:, index % 2] + distance[:, index]
        py = points[:, index % 2 + 1] + distance[:, index + 1]
        if max_shape is not None:
            px = np.clip(px, 0, max_shape[1])
            py = np.clip(py, 0, max_shape[0])
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


class SCRFDDetector:
    """SCRFD ONNX detector with a mandatory five-keypoint head.

    Parameters
    ----------
    model_path:
        Local path to a ``*_KPS`` SCRFD ``.onnx`` model.  It is never
        downloaded automatically.
    providers:
        ONNX Runtime providers.  Defaults to ``["CPUExecutionProvider"]``.
    input_size:
        Optional ``(width, height)``.  If omitted, the fixed ONNX input shape is
        used; a dynamic input defaults to ``(640, 640)``.
    det_thresh / nms_thresh:
        Detection score threshold and NMS IoU threshold.
    session:
        Optional pre-built ONNX Runtime session, used by unit tests.
    """

    def __init__(
        self,
        model_path: str | Path | None,
        *,
        providers: Sequence[str] | None = None,
        input_size: tuple[int, int] | None = None,
        det_thresh: float = DEFAULT_DET_THRESH,
        nms_thresh: float = DEFAULT_NMS_THRESH,
        session: Any | None = None,
    ) -> None:
        self.model_path = None if model_path is None else Path(model_path)
        self.det_thresh = self._check_threshold(det_thresh, "det_thresh")
        self.nms_thresh = self._check_threshold(nms_thresh, "nms_thresh")
        self.input_size_arg = None if input_size is None else self._check_input_size(input_size)

        if session is None:
            if self.model_path is None:
                raise ModelLoadError("model_path is required when session is not provided")
            if not self.model_path.is_file():
                raise ModelLoadError(f"SCRFD model file not found: {self.model_path}")
            try:
                import onnxruntime as ort
            except ImportError as exc:  # pragma: no cover - environment-specific
                raise ModelLoadError(
                    "onnxruntime is not installed; install requirements-face.txt"
                ) from exc
            available = set(ort.get_available_providers())
            requested = list(providers) if providers is not None else ["CPUExecutionProvider"]
            missing = [provider for provider in requested if provider not in available]
            if missing:
                raise ModelLoadError(
                    f"requested ONNX Runtime provider(s) {missing} are unavailable; "
                    f"available: {sorted(available)}"
                )
            try:
                session = ort.InferenceSession(
                    str(self.model_path), providers=requested
                )
            except Exception as exc:
                raise ModelLoadError(
                    f"failed to load SCRFD model {self.model_path}: {exc}"
                ) from exc
        self.session = session
        self._init_vars()

    @staticmethod
    def _check_threshold(value: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {value!r}")
        number = float(value)
        if not (0.0 <= number <= 1.0) or not np.isfinite(number):
            raise ValueError(f"{name} must be in [0, 1], got {number!r}")
        return number

    @staticmethod
    def _check_input_size(value: tuple[int, int]) -> tuple[int, int]:
        if len(value) != 2:
            raise ValueError(f"input_size must be (width, height), got {value!r}")
        width, height = int(value[0]), int(value[1])
        if width <= 0 or height <= 0:
            raise ValueError(f"input_size must be positive, got {value!r}")
        return width, height

    def _init_vars(self) -> None:
        try:
            inputs = self.session.get_inputs()
            outputs = self.session.get_outputs()
        except Exception as exc:
            raise ModelLoadError(f"failed to inspect SCRFD model: {exc}") from exc
        if not inputs:
            raise ModelLoadError("SCRFD model has no inputs")
        if not outputs:
            raise ModelLoadError("SCRFD model has no outputs")

        input_meta = inputs[0]
        shape = list(input_meta.shape)
        if len(shape) != 4:
            raise ModelLoadError(
                f"SCRFD input must be 4-D NCHW, got shape {shape}"
            )
        if self.input_size_arg is not None:
            self.input_size = self.input_size_arg
        elif (
            isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] > 0
            and shape[3] > 0
        ):
            self.input_size = (int(shape[3]), int(shape[2]))
        else:
            self.input_size = DEFAULT_INPUT_SIZE
        self.input_name = str(input_meta.name)
        self.output_names = [str(output.name) for output in outputs]
        self.batched = len(list(outputs[0].shape)) == 3

        count = len(outputs)
        self.use_kps = False
        if count == 6:
            raise ModelLoadError(
                "SCRFD model has no keypoint head (6 outputs); "
                "use a *_KPS model with 9 or 15 outputs"
            )
        if count == 9:
            self.fmc = 3
            self.strides = (8, 16, 32)
            self.num_anchors = 2
            self.use_kps = True
        elif count == 15:
            self.fmc = 5
            self.strides = (8, 16, 32, 64, 128)
            self.num_anchors = 1
            self.use_kps = True
        else:
            raise ModelLoadError(
                f"unsupported SCRFD output count {count}; expected 9 or 15 "
                "outputs for a five-keypoint model"
            )

    def _forward(
        self, image_bgr: np.ndarray, threshold: float
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        input_height, input_width = self.input_size[1], self.input_size[0]
        if image_bgr.shape[0] != input_height or image_bgr.shape[1] != input_width:
            raise InvalidDetectionError(
                "internal detector input shape mismatch: "
                f"got {image_bgr.shape[:2]}, expected {(input_height, input_width)}"
            )
        blob = cv2.dnn.blobFromImage(
            image_bgr,
            1.0 / _INPUT_STD,
            self.input_size,
            (_INPUT_MEAN, _INPUT_MEAN, _INPUT_MEAN),
            swapRB=True,
        )
        try:
            net_outs = self.session.run(self.output_names, {self.input_name: blob})
        except Exception as exc:
            raise InvalidDetectionError(f"SCRFD inference failed: {exc}") from exc
        if len(net_outs) != len(self.output_names):
            raise InvalidDetectionError(
                f"SCRFD returned {len(net_outs)} outputs, expected {len(self.output_names)}"
            )

        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kpss_list: list[np.ndarray] = []
        for index, stride in enumerate(self.strides):
            scores_raw = net_outs[index]
            bbox_raw = net_outs[index + self.fmc]
            kps_raw = net_outs[index + self.fmc * 2]
            if self.batched:
                scores_raw = scores_raw[0]
                bbox_raw = bbox_raw[0]
                kps_raw = kps_raw[0]
            scores = np.asarray(scores_raw, dtype=np.float32).reshape(-1)
            bbox_preds = np.asarray(bbox_raw, dtype=np.float32).reshape(-1, 4) * stride
            kps_preds = np.asarray(kps_raw, dtype=np.float32).reshape(-1, 10) * stride

            height = input_height // stride
            width = input_width // stride
            anchors = height * width * self.num_anchors
            if scores.size != anchors:
                raise InvalidDetectionError(
                    f"stride {stride}: score count {scores.size} != anchor count {anchors}"
                )
            if bbox_preds.shape != (anchors, 4):
                raise InvalidDetectionError(
                    f"stride {stride}: bbox shape {bbox_preds.shape} != {(anchors, 4)}"
                )
            if kps_preds.shape != (anchors, 10):
                raise InvalidDetectionError(
                    f"stride {stride}: keypoint shape {kps_preds.shape} != {(anchors, 10)}"
                )

            anchor_centers = np.stack(
                np.mgrid[:height, :width][::-1], axis=-1
            ).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape(-1, 2)
            if self.num_anchors > 1:
                anchor_centers = np.stack(
                    [anchor_centers] * self.num_anchors, axis=1
                ).reshape(-1, 2)

            positive = np.where(scores >= threshold)[0]
            if positive.size == 0:
                continue
            bboxes = _distance2bbox(anchor_centers, bbox_preds)
            kpss = _distance2kps(anchor_centers, kps_preds).reshape(-1, 5, 2)
            scores_list.append(scores[positive])
            bboxes_list.append(bboxes[positive])
            kpss_list.append(kpss[positive])
        return scores_list, bboxes_list, kpss_list

    @staticmethod
    def _nms(dets: np.ndarray, threshold: float) -> list[int]:
        if dets.size == 0:
            return []
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]
        areas = np.maximum(0.0, x2 - x1 + 1) * np.maximum(0.0, y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            union = areas[i] + areas[order[1:]] - inter
            with np.errstate(divide="ignore", invalid="ignore"):
                overlap = np.where(union > 0, inter / union, 0.0)
            inds = np.where(overlap <= threshold)[0]
            order = order[inds + 1]
        return keep

    def detect(
        self,
        image: Any,
        *,
        det_thresh: float | None = None,
        nms_thresh: float | None = None,
    ) -> list[FaceDetection]:
        """Detect all faces and return detections in the original image frame."""

        rgb = as_rgb_array(image)
        height, width = rgb.shape[:2]
        threshold = self.det_thresh if det_thresh is None else self._check_threshold(det_thresh, "det_thresh")
        nms = self.nms_thresh if nms_thresh is None else self._check_threshold(nms_thresh, "nms_thresh")

        input_width, input_height = self.input_size
        image_ratio = float(height) / float(width)
        model_ratio = float(input_height) / float(input_width)
        if image_ratio > model_ratio:
            new_height = input_height
            new_width = max(1, int(new_height / image_ratio))
        else:
            new_width = input_width
            new_height = max(1, int(new_width * image_ratio))
        det_scale = float(new_height) / float(height)
        resized = cv2.resize(rgb, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        det_bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        det_img = np.zeros((input_height, input_width, 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = det_bgr

        scores_list, bboxes_list, kpss_list = self._forward(det_img, threshold)
        if not scores_list:
            return []
        scores = np.concatenate(scores_list)
        bboxes = np.vstack(bboxes_list) / det_scale
        kpss = np.vstack(kpss_list) / det_scale
        if scores.size == 0:
            return []
        pre_det = np.hstack((bboxes, scores.reshape(-1, 1))).astype(np.float32, copy=False)
        keep = self._nms(pre_det, nms)
        if not keep:
            return []
        det = pre_det[keep, :]
        kpss = kpss[keep, :, :]

        detections: list[FaceDetection] = []
        for row, points in zip(det, kpss, strict=True):
            x1, y1, x2, y2, score = [float(value) for value in row]
            x1 = float(np.clip(x1, 0.0, width))
            y1 = float(np.clip(y1, 0.0, height))
            x2 = float(np.clip(x2, 0.0, width))
            y2 = float(np.clip(y2, 0.0, height))
            if x2 <= x1 or y2 <= y1:
                continue
            if points.shape != (5, 2) or not np.isfinite(points).all():
                raise InvalidLandmarksError(
                    f"detector returned invalid landmarks with shape {points.shape}"
                )
            detections.append(
                FaceDetection(
                    bbox=np.asarray([x1, y1, x2, y2], dtype=np.float32),
                    score=score,
                    landmarks=np.asarray(points, dtype=np.float32),
                )
            )
        detections.sort(key=lambda item: item.score, reverse=True)
        return detections
