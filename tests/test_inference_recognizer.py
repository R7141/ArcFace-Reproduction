"""Unit tests for the Stage C3 inference recognizer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from face_pipeline import (
    MultipleFacesDetectedError,
    NoFaceDetectedError,
)
from face_pipeline.aligner import ARCFACE_112_TEMPLATE
from face_pipeline.detector import FaceDetection
from inference import (
    CheckpointLoadError,
    CheckpointMeta,
    DeviceUnavailableError,
    EmbeddingValidationError,
    FaceRecognizer,
    InferenceError,
    ModelContractError,
)

_SHA = "a" * 64


def _meta(
    embedding_dim: int = 512,
    format_version: int = 2,
    head_type: object = "arcface",
    omit_head_type: bool = False,
) -> CheckpointMeta:
    model_config = {
        "num_classes": 10572,
        "embedding_dim": embedding_dim,
        "scale": 64.0,
        "margin": 0.5,
    }
    if not omit_head_type:
        model_config["head_type"] = head_type
    return CheckpointMeta(
        path=None,
        sha256=_SHA,
        format_version=format_version,
        epoch=10,
        global_step=76650,
        samples_seen=4905600,
        model_config=model_config,
        embedding_dim=embedding_dim,
    )


def _raw_meta(
    head_type: object = "arcface",
    omit_head_type: bool = False,
) -> dict:
    model_config = {
        "num_classes": 10572,
        "embedding_dim": 512,
        "scale": 64.0,
        "margin": 0.5,
    }
    if not omit_head_type:
        model_config["head_type"] = head_type
    return {
        "format_version": 2,
        "epoch": 10,
        "global_step": 76650,
        "samples_seen": 4905600,
        "model_config": model_config,
    }


def _detection(score: float = 0.9) -> FaceDetection:
    landmarks = ARCFACE_112_TEMPLATE + np.asarray([20.0, 20.0], dtype=np.float32)
    return FaceDetection(
        bbox=np.asarray([10.0, 10.0, 140.0, 140.0], dtype=np.float32),
        score=score,
        landmarks=landmarks,
    )


class _FakeModel:
    def __init__(self, output: torch.Tensor | np.ndarray | None = None) -> None:
        self.training = True
        self.eval_calls = 0
        self.to_calls: list[torch.device] = []
        self.calls: list[dict] = []
        self._output = output

    def to(self, device: torch.device) -> _FakeModel:
        self.to_calls.append(device)
        return self

    def eval(self) -> _FakeModel:
        self.eval_calls += 1
        self.training = False
        return self

    def extract_features(self, images: torch.Tensor, normalize: bool = False):
        self.calls.append(
            {
                "shape": tuple(images.shape),
                "normalize": normalize,
                "grad_enabled": torch.is_grad_enabled(),
                "device": images.device,
            }
        )
        if self._output is not None:
            return self._output
        return F.normalize(torch.ones((images.shape[0], 512)), p=2, dim=1)


class _FakeDetector:
    def __init__(self, detections: list[FaceDetection]) -> None:
        self._detections = list(detections)
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        self.calls += 1
        return list(self._detections)


class RecognizerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (160, 160), (20, 120, 200))
        self._holder = tempfile.TemporaryDirectory()
        self.temp = Path(self._holder.name)

    def tearDown(self) -> None:
        self._holder.cleanup()

    def _build(
        self,
        *,
        model: _FakeModel | None = None,
        detections: list[FaceDetection] | None = None,
        meta: CheckpointMeta | None = None,
        device: str = "cpu",
    ) -> FaceRecognizer:
        return FaceRecognizer(
            model=model if model is not None else _FakeModel(),
            checkpoint_meta=meta if meta is not None else _meta(),
            detector=_FakeDetector(
                detections if detections is not None else [_detection()]
            ),
            device=device,
        )

    # ------------------------------------------------------------------
    # init / device / checkpoint
    # ------------------------------------------------------------------
    def test_injected_model_is_moved_and_eval(self) -> None:
        model = _FakeModel()
        recognizer = self._build(model=model)
        self.assertEqual(model.to_calls, [torch.device("cpu")])
        self.assertGreaterEqual(model.eval_calls, 1)
        self.assertFalse(model.training)

    def test_cuda_unavailable_rejected(self) -> None:
        if torch.cuda.is_available():
            self.skipTest("CUDA is available on this machine")
        with self.assertRaises(DeviceUnavailableError):
            self._build(device="cuda")

    def test_unsupported_device_rejected(self) -> None:
        with self.assertRaises(DeviceUnavailableError):
            self._build(device="mps")

    def test_missing_checkpoint_rejected(self) -> None:
        with self.assertRaises(CheckpointLoadError):
            FaceRecognizer(
                checkpoint_path=self.temp / "missing.pt",
                detector=_FakeDetector([_detection()]),
            )

    def test_checkpoint_loader_failure_wrapped(self) -> None:
        path = self.temp / "dummy.pt"
        path.write_bytes(b"not a checkpoint")
        with mock.patch(
            "inference.recognizer.load_model_from_checkpoint",
            side_effect=RuntimeError("bad checkpoint"),
        ):
            with self.assertRaises(CheckpointLoadError) as context:
                FaceRecognizer(
                    checkpoint_path=path,
                    detector=_FakeDetector([_detection()]),
                )
        self.assertIsInstance(context.exception.__cause__, RuntimeError)

    def test_checkpoint_loader_success_builds_meta(self) -> None:
        path = self.temp / "dummy.pt"
        path.write_bytes(b"checkpoint-bytes")
        model = _FakeModel()
        raw_meta = {
            "format_version": 2,
            "epoch": 10,
            "global_step": 76650,
            "samples_seen": 4905600,
            "model_config": {
                "head_type": "arcface",
                "num_classes": 10572,
                "embedding_dim": 512,
                "scale": 64.0,
                "margin": 0.5,
            },
        }
        with mock.patch(
            "inference.recognizer.load_model_from_checkpoint",
            return_value=(model, raw_meta),
        ):
            recognizer = FaceRecognizer(
                checkpoint_path=path,
                detector=_FakeDetector([_detection()]),
            )
        self.assertEqual(recognizer.checkpoint_meta.format_version, 2)
        self.assertEqual(recognizer.checkpoint_meta.embedding_dim, 512)
        self.assertEqual(len(recognizer.checkpoint_meta.sha256), 64)
        self.assertEqual(recognizer.checkpoint_meta.extractor_version, "c3-v1")

    def test_accepts_arcface_head_type_variants_from_checkpoint(self) -> None:
        path = self.temp / "dummy.pt"
        path.write_bytes(b"checkpoint-bytes")
        for variant in ("arcface", "ArcFace", " arcface ", " ARCFACE "):
            with self.subTest(head_type=variant):
                with mock.patch(
                    "inference.recognizer.load_model_from_checkpoint",
                    return_value=(_FakeModel(), _raw_meta(head_type=variant)),
                ):
                    recognizer = FaceRecognizer(
                        checkpoint_path=path,
                        detector=_FakeDetector([_detection()]),
                    )
                self.assertIsNotNone(recognizer.checkpoint_meta)

    def test_rejects_non_arcface_head_type_from_checkpoint(self) -> None:
        path = self.temp / "dummy.pt"
        path.write_bytes(b"checkpoint-bytes")
        cases = [
            ("softmax", _raw_meta(head_type="softmax")),
            ("norm_softmax", _raw_meta(head_type="norm_softmax")),
            ("missing", _raw_meta(omit_head_type=True)),
            ("none", _raw_meta(head_type=None)),
            ("empty", _raw_meta(head_type="")),
            ("int", _raw_meta(head_type=123)),
        ]
        for name, raw in cases:
            with self.subTest(case=name):
                with mock.patch(
                    "inference.recognizer.load_model_from_checkpoint",
                    return_value=(_FakeModel(), raw),
                ):
                    with self.assertRaises(ModelContractError) as context:
                        FaceRecognizer(
                            checkpoint_path=path,
                            detector=_FakeDetector([_detection()]),
                        )
                self.assertIn("ArcFace", str(context.exception))

    def test_accepts_arcface_head_type_variants_in_injected_meta(self) -> None:
        for variant in ("arcface", "ArcFace", " arcface ", " ARCFACE "):
            with self.subTest(head_type=variant):
                recognizer = self._build(meta=_meta(head_type=variant))
                self.assertIsNotNone(recognizer.checkpoint_meta)

    def test_rejects_non_arcface_injected_meta(self) -> None:
        cases = [
            ("softmax", _meta(head_type="softmax")),
            ("norm_softmax", _meta(head_type="norm_softmax")),
            ("missing", _meta(omit_head_type=True)),
            ("none", _meta(head_type=None)),
            ("empty", _meta(head_type="")),
            ("int", _meta(head_type=123)),
        ]
        for name, meta in cases:
            with self.subTest(case=name):
                with self.assertRaises(ModelContractError) as context:
                    self._build(meta=meta)
                self.assertIn("ArcFace", str(context.exception))

    def test_invalid_checkpoint_contracts_rejected(self) -> None:
        path = self.temp / "dummy.pt"
        path.write_bytes(b"checkpoint-bytes")
        base = {
            "format_version": 2,
            "epoch": 1,
            "global_step": 2,
            "samples_seen": 8,
            "model_config": {
                "head_type": "arcface",
                "num_classes": 10,
                "embedding_dim": 512,
                "scale": 64.0,
                "margin": 0.5,
            },
        }
        cases = [
            ("format", {**base, "format_version": 1}),
            ("missing_dim", {**base, "model_config": {"head_type": "arcface", "num_classes": 10}}),
            (
                "wrong_dim",
                {
                    **base,
                    "model_config": {
                        "head_type": "arcface",
                        "num_classes": 10,
                        "embedding_dim": 256,
                    },
                },
            ),
            ("missing_epoch", {k: v for k, v in base.items() if k != "epoch"}),
        ]
        for name, raw in cases:
            with self.subTest(case=name):
                with mock.patch(
                    "inference.recognizer.load_model_from_checkpoint",
                    return_value=(_FakeModel(), raw),
                ):
                    with self.assertRaises(ModelContractError):
                        FaceRecognizer(
                            checkpoint_path=path,
                            detector=_FakeDetector([_detection()]),
                        )

    def test_invalid_injected_meta_rejected(self) -> None:
        with self.assertRaises(ModelContractError):
            self._build(meta=_meta(format_version=1))
        bad_sha = CheckpointMeta(
            path=None,
            sha256="short",
            format_version=2,
            epoch=1,
            global_step=1,
            samples_seen=1,
            model_config={"embedding_dim": 512},
        )
        with self.assertRaises(ModelContractError):
            self._build(meta=bad_sha)

    def test_missing_detector_rejected(self) -> None:
        from face_pipeline import ModelLoadError

        with self.assertRaises(ModelLoadError):
            FaceRecognizer(model=_FakeModel(), checkpoint_meta=_meta())

    # ------------------------------------------------------------------
    # extraction contract
    # ------------------------------------------------------------------
    def test_extract_from_image_contract(self) -> None:
        model = _FakeModel()
        recognizer = self._build(model=model)
        result = recognizer.extract_from_image(self.image)

        self.assertEqual(result.embedding.shape, (512,))
        self.assertEqual(result.embedding.dtype, np.float32)
        self.assertTrue(np.isfinite(result.embedding).all())
        self.assertAlmostEqual(float(np.linalg.norm(result.embedding)), 1.0, places=5)
        self.assertEqual(result.aligned_image.size, (112, 112))
        self.assertEqual(result.aligned_image.mode, "RGB")
        self.assertEqual(result.landmarks.shape, (5, 2))
        self.assertAlmostEqual(result.det_score, 0.9, places=5)
        self.assertEqual(result.checkpoint_meta.sha256, _SHA)

        call = model.calls[0]
        self.assertEqual(call["shape"], (1, 3, 112, 112))
        self.assertTrue(call["normalize"])
        self.assertFalse(call["grad_enabled"])

    def test_extract_embedding_from_aligned(self) -> None:
        recognizer = self._build()
        aligned = Image.new("RGB", (112, 112), (10, 20, 30))
        embedding = recognizer.extract_embedding_from_aligned(aligned)
        self.assertEqual(embedding.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, places=5)

    def test_aligned_wrong_size_rejected(self) -> None:
        recognizer = self._build()
        with self.assertRaises(ValueError):
            recognizer.extract_embedding_from_aligned(Image.new("RGB", (64, 64)))

    def test_aligned_invalid_type_rejected(self) -> None:
        recognizer = self._build()
        with self.assertRaises(TypeError):
            recognizer.extract_embedding_from_aligned("not an image")  # type: ignore[arg-type]

    def test_repeated_use(self) -> None:
        model = _FakeModel()
        recognizer = self._build(model=model)
        recognizer.extract_from_image(self.image)
        recognizer.extract_from_image(self.image)
        self.assertEqual(len(model.calls), 2)

    def test_no_face_propagates(self) -> None:
        recognizer = self._build(detections=[])
        with self.assertRaises(NoFaceDetectedError):
            recognizer.extract_from_image(self.image)

    def test_multiple_faces_propagates(self) -> None:
        recognizer = self._build(detections=[_detection(), _detection(0.8)])
        with self.assertRaises(MultipleFacesDetectedError):
            recognizer.extract_from_image(self.image)

    def test_invalid_image_type_rejected(self) -> None:
        recognizer = self._build()
        with self.assertRaises(TypeError):
            recognizer.extract_from_image(123)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # embedding validation
    # ------------------------------------------------------------------
    def test_wrong_dimension_rejected(self) -> None:
        recognizer = self._build(model=_FakeModel(output=torch.ones((1, 511))))
        with self.assertRaises(EmbeddingValidationError):
            recognizer.extract_from_image(self.image)

    def test_nan_and_inf_rejected(self) -> None:
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                output = torch.ones((1, 512))
                output[0, 0] = value
                recognizer = self._build(model=_FakeModel(output=output))
                with self.assertRaises(EmbeddingValidationError):
                    recognizer.extract_from_image(self.image)

    def test_zero_vector_rejected(self) -> None:
        recognizer = self._build(model=_FakeModel(output=torch.zeros((1, 512))))
        with self.assertRaises(EmbeddingValidationError):
            recognizer.extract_from_image(self.image)

    def test_unnormalized_vector_rejected(self) -> None:
        recognizer = self._build(model=_FakeModel(output=torch.full((1, 512), 2.0)))
        with self.assertRaises(EmbeddingValidationError):
            recognizer.extract_from_image(self.image)

    def test_non_tensor_output_rejected(self) -> None:
        recognizer = self._build(model=_FakeModel(output=np.zeros(512, dtype=np.float32)))
        with self.assertRaises(EmbeddingValidationError):
            recognizer.extract_from_image(self.image)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def test_close_rejects_further_calls(self) -> None:
        recognizer = self._build()
        recognizer.close()
        self.assertTrue(recognizer.closed)
        self.assertTrue(recognizer.closed)
        with self.assertRaises(InferenceError):
            recognizer.extract_from_image(self.image)

    def test_context_manager_closes(self) -> None:
        with self._build() as recognizer:
            recognizer.extract_from_image(self.image)
        self.assertTrue(recognizer.closed)


if __name__ == "__main__":
    unittest.main()
