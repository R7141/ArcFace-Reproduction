"""Tests for training/config.py (stage 3.2.1).

No dataset is read: every test only writes a small YAML file, and path
resolution is checked against the config file's directory.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from training.config import (
    ConfigError,
    DataConfig,
    ImageConfig,
    ModelConfig,
    RuntimeConfig,
    TrainingConfig,
    TrainConfig,
    load_train_config,
    resolve_pin_memory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO_ROOT / "configs" / "train.yaml"


class ConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config_dir = self.root / "configs"
        self.config_dir.mkdir()

    def write(self, text: str, name: str = "train.yaml") -> Path:
        path = self.config_dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def minimal(self, extra: str = "") -> Path:
        return self.write(
            "data:\n"
            "  dataset_type: recordio\n"
            "  dataset_root: ../data/raw/faces_webface_112x112\n" + extra
        )

    # -- happy path --------------------------------------------------------
    def test_loads_minimal_config_with_defaults(self) -> None:
        cfg = load_train_config(self.minimal())

        self.assertIsInstance(cfg, TrainConfig)
        self.assertEqual(cfg.data.dataset_type, "recordio")
        self.assertEqual(
            cfg.data.dataset_root,
            (self.config_dir / "../data/raw/faces_webface_112x112").resolve(),
        )
        self.assertEqual(cfg.data.batch_size, 32)
        self.assertEqual(cfg.data.num_workers, 0)
        self.assertIsNone(cfg.data.pin_memory)
        self.assertFalse(cfg.data.persistent_workers)
        self.assertTrue(cfg.data.drop_last)  # training default
        self.assertEqual(cfg.image, ImageConfig())
        self.assertEqual(cfg.model, ModelConfig())
        self.assertEqual(cfg.runtime, RuntimeConfig())

    def test_relative_paths_are_resolved_from_the_yaml_directory(self) -> None:
        cfg = load_train_config(
            self.write(
                "data:\n"
                "  dataset_type: directory\n"
                "  dataset_root: ../raw\n"
                "  manifest_path: ../manifests/casia_train.csv\n"
                "  rec_path: ../records/train.rec\n"
                "  idx_path: ../records/train.idx\n"
                "  train_list_path: ../records/train.lst\n"
            )
        )
        self.assertEqual(cfg.data.dataset_root, (self.config_dir / "../raw").resolve())
        self.assertEqual(
            cfg.data.manifest_path,
            (self.config_dir / "../manifests/casia_train.csv").resolve(),
        )
        self.assertEqual(cfg.data.rec_path, (self.config_dir / "../records/train.rec").resolve())
        self.assertEqual(cfg.data.idx_path, (self.config_dir / "../records/train.idx").resolve())
        self.assertEqual(
            cfg.data.train_list_path,
            (self.config_dir / "../records/train.lst").resolve(),
        )

    def test_absolute_paths_are_kept(self) -> None:
        absolute = (self.root / "absolute-root").as_posix()
        cfg = load_train_config(
            self.write(
                "data:\n"
                "  dataset_type: recordio\n"
                f"  dataset_root: '{absolute}'\n"
            )
        )
        self.assertEqual(cfg.data.dataset_root, Path(absolute).resolve())

    def test_example_config_loads_without_data_existing(self) -> None:
        cfg = load_train_config(EXAMPLE_CONFIG)
        self.assertEqual(cfg.data.dataset_type, "recordio")
        self.assertEqual(
            cfg.data.dataset_root,
            (EXAMPLE_CONFIG.parent / "../data/raw/faces_webface_112x112").resolve(),
        )

    def test_pin_memory_tri_state(self) -> None:
        for value, expected in (("true", True), ("false", False), ("null", None)):
            with self.subTest(value=value):
                cfg = load_train_config(self.minimal(f"  pin_memory: {value}\n"))
                self.assertIs(cfg.data.pin_memory, expected)

    def test_persistent_workers_requires_workers(self) -> None:
        cfg = load_train_config(
            self.minimal("  num_workers: 2\n  persistent_workers: true\n")
        )
        self.assertEqual(cfg.data.num_workers, 2)
        self.assertTrue(cfg.data.persistent_workers)

    def test_model_num_classes_is_optional(self) -> None:
        cfg = load_train_config(self.minimal("model:\n  num_classes: 10572\n"))
        self.assertEqual(cfg.model.num_classes, 10572)
        cfg = load_train_config(self.minimal("model:\n  num_classes: null\n"))
        self.assertIsNone(cfg.model.num_classes)

    def test_runtime_seed(self) -> None:
        cfg = load_train_config(self.minimal("runtime:\n  seed: 7\n"))
        self.assertEqual(cfg.runtime.seed, 7)

    def test_training_defaults_and_relative_output_dir(self) -> None:
        cfg = load_train_config(self.minimal())
        defaults = TrainingConfig()
        self.assertEqual(cfg.training.epochs, defaults.epochs)
        self.assertEqual(cfg.training.optimizer, defaults.optimizer)
        self.assertEqual(cfg.training.learning_rate, defaults.learning_rate)
        self.assertEqual(cfg.training.scheduler, defaults.scheduler)
        self.assertEqual(cfg.training.device, defaults.device)
        self.assertEqual(
            cfg.training.output_dir, (self.config_dir / "runs/train").resolve()
        )

    def test_training_section_is_parsed(self) -> None:
        cfg = load_train_config(
            self.minimal(
                "training:\n"
                "  epochs: 3\n"
                "  optimizer: adamw\n"
                "  learning_rate: 0.002\n"
                "  scheduler: multistep\n"
                "  milestones: [1, 2]\n"
                "  output_dir: ../outputs\n"
                "  device: cpu\n"
                "  use_amp: false\n"
                "  gradient_clip_norm: 1.5\n"
            )
        )
        self.assertEqual(cfg.training.epochs, 3)
        self.assertEqual(cfg.training.optimizer, "adamw")
        self.assertEqual(cfg.training.learning_rate, 0.002)
        self.assertEqual(cfg.training.scheduler, "multistep")
        self.assertEqual(cfg.training.milestones, (1, 2))
        self.assertEqual(
            cfg.training.output_dir, (self.config_dir / "../outputs").resolve()
        )
        self.assertEqual(cfg.training.device, "cpu")
        self.assertEqual(cfg.training.gradient_clip_norm, 1.5)

    def test_invalid_training_fields_are_rejected(self) -> None:
        cases = [
            "training:\n  optimizer: rmsprop\n",
            "training:\n  scheduler: plateau\n",
            "training:\n  milestones: [5, 3]\n",
            "training:\n  epochs: 0\n",
            "training:\n  device: tpu\n",
            "training:\n  use_amp: true\n  device: cpu\n",
            "training:\n  output_dir: null\n",
            "training:\n  unknown: 1\n",
        ]
        for extra in cases:
            with self.subTest(extra=extra), self.assertRaises(ConfigError):
                load_train_config(self.minimal(extra))

    def test_model_head_fields_are_parsed(self) -> None:
        cfg = load_train_config(
            self.minimal(
                "model:\n"
                "  head_type: norm_softmax\n"
                "  embedding_dim: 128\n"
                "  scale: 32\n"
                "  margin: null\n"
            )
        )
        self.assertEqual(cfg.model.head_type, "norm_softmax")
        self.assertEqual(cfg.model.embedding_dim, 128)
        self.assertEqual(cfg.model.scale, 32.0)
        self.assertIsNone(cfg.model.margin)

    def test_gpu_profile_matches_approved_baseline(self) -> None:
        cfg = load_train_config(REPO_ROOT / "configs" / "train.gpu.yaml")
        self.assertEqual(cfg.data.batch_size, 64)
        self.assertEqual(cfg.data.num_workers, 4)
        self.assertTrue(cfg.data.pin_memory)
        self.assertTrue(cfg.data.persistent_workers)
        self.assertEqual(cfg.training.device, "cuda")
        self.assertTrue(cfg.training.use_amp)
        self.assertEqual(cfg.training.optimizer, "sgd")
        self.assertEqual(cfg.training.learning_rate, 0.1)
        self.assertEqual(cfg.training.momentum, 0.9)
        self.assertEqual(cfg.training.weight_decay, 0.0005)
        self.assertEqual(cfg.training.scheduler, "cosine")
        self.assertEqual(cfg.training.t_max, 10)
        self.assertEqual(cfg.training.eta_min, 0.00001)
        self.assertEqual(cfg.training.epochs, 10)
        self.assertEqual(cfg.training.log_interval, 100)
        self.assertIsNone(cfg.training.gradient_clip_norm)

    # -- frozen ------------------------------------------------------------
    def test_config_objects_are_frozen(self) -> None:
        cfg = load_train_config(self.minimal())
        with self.assertRaises(FrozenInstanceError):
            cfg.data.batch_size = 1  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            cfg.runtime.seed = 1  # type: ignore[misc]

    def test_image_config_direct_construction_is_validated(self) -> None:
        with self.assertRaises(ConfigError):
            ImageConfig(image_size=224)
        with self.assertRaises(ConfigError):
            ImageConfig(mean=(0.0, 0.5, 0.5))
        with self.assertRaises(ConfigError):
            ImageConfig(std=(1.0, 0.5, 0.5))
        with self.assertRaises(ConfigError):
            ImageConfig(mean=(0.5, 0.5))  # type: ignore[arg-type]

        valid = ImageConfig(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # type: ignore[arg-type]
        self.assertEqual(valid.mean, (0.5, 0.5, 0.5))
        self.assertEqual(valid.std, (0.5, 0.5, 0.5))

    def test_data_config_direct_persistent_workers_requires_workers(self) -> None:
        with self.assertRaises(ConfigError):
            DataConfig(
                dataset_type="recordio",
                dataset_root=self.root,
                num_workers=0,
                persistent_workers=True,
            )

    # -- unknown / missing fields -----------------------------------------
    def test_unknown_top_level_field_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            load_train_config(self.minimal("optimizer:\n  lr: 0.1\n"))

    def test_unknown_data_field_is_rejected(self) -> None:
        # The classic typo: num_worker instead of num_workers.
        with self.assertRaises(ConfigError):
            load_train_config(self.minimal("  num_worker: 4\n"))

    def test_unknown_nested_field_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            load_train_config(self.minimal("image:\n  resize: 128\n"))

    def test_unknown_mixed_key_types_is_config_error(self) -> None:
        path = self.write(
            "data:\n"
            "  dataset_type: recordio\n"
            "  dataset_root: ../raw\n"
            "  1: integer-key\n"
            "  unknown: string-key\n"
        )
        with self.assertRaises(ConfigError):
            load_train_config(path)

    def test_missing_sections_and_required_fields(self) -> None:
        cases = [
            "",
            "image:\n  image_size: 112\n",
            "data:\n  dataset_type: recordio\n",
            "data:\n  dataset_root: ../raw\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(ConfigError):
                load_train_config(self.write(text))

    def test_directory_requires_manifest(self) -> None:
        with self.assertRaises(ConfigError):
            load_train_config(
                self.write(
                    "data:\n"
                    "  dataset_type: directory\n"
                    "  dataset_root: ../raw\n"
                )
            )

    def test_invalid_dataset_type(self) -> None:
        with self.assertRaises(ConfigError):
            load_train_config(
                self.write(
                    "data:\n"
                    "  dataset_type: lmdb\n"
                    "  dataset_root: ../raw\n"
                )
            )

    def test_invalid_numeric_values(self) -> None:
        cases = [
            "  batch_size: 0\n",
            "  batch_size: true\n",
            "  num_workers: -1\n",
            "  num_workers: 1.5\n",
        ]
        for extra in cases:
            with self.subTest(extra=extra), self.assertRaises(ConfigError):
                load_train_config(self.minimal(extra))

    def test_persistent_workers_without_workers_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            load_train_config(self.minimal("  persistent_workers: true\n"))

    def test_invalid_image_contract(self) -> None:
        cases = [
            "image:\n  image_size: 224\n",
            "image:\n  mean: [0.4, 0.5, 0.5]\n",
            "image:\n  std: [0.5, 0.5]\n",
        ]
        for extra in cases:
            with self.subTest(extra=extra), self.assertRaises(ConfigError):
                load_train_config(self.minimal(extra))

    def test_invalid_seed(self) -> None:
        with self.assertRaises(ConfigError):
            load_train_config(self.minimal("runtime:\n  seed: -1\n"))

    def test_missing_config_file(self) -> None:
        with self.assertRaises(ConfigError):
            load_train_config(self.root / "absent.yaml")

    # -- pin_memory resolution --------------------------------------------
    def test_resolve_pin_memory_respects_explicit_value(self) -> None:
        cfg = TrainConfig(
            data=DataConfig(
                dataset_type="recordio",
                dataset_root=self.root,
                pin_memory=True,
            )
        )
        self.assertTrue(resolve_pin_memory(cfg))
        cfg = TrainConfig(
            data=DataConfig(
                dataset_type="recordio",
                dataset_root=self.root,
                pin_memory=False,
            )
        )
        self.assertFalse(resolve_pin_memory(cfg))

    def test_resolve_pin_memory_null_uses_cuda_availability(self) -> None:
        import torch

        cfg = TrainConfig(
            data=DataConfig(dataset_type="recordio", dataset_root=self.root)
        )
        self.assertEqual(resolve_pin_memory(cfg), bool(torch.cuda.is_available()))


if __name__ == "__main__":
    unittest.main()
