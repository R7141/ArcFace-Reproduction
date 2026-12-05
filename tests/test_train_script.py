"""End-to-end test for the ``scripts/train.py`` entry point (stage 3.2.2)."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.recordio_fixture import write_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "train.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("arcface_train_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrainScriptTest(unittest.TestCase):
    def write_config(
        self,
        root: Path,
        bundle: Path,
        output: Path,
        epochs: int,
        *,
        configured_root: Path | None = None,
    ) -> Path:
        config_path = root / "train.yaml"
        config_root = bundle if configured_root is None else configured_root
        config_path.write_text(
            "data:\n"
            "  dataset_type: recordio\n"
            f"  dataset_root: '{config_root.as_posix()}'\n"
            "  batch_size: 4\n"
            "  num_workers: 0\n"
            "  drop_last: false\n"
            "model:\n"
            "  head_type: softmax\n"
            "training:\n"
            f"  epochs: {epochs}\n"
            "  output_dir: " + repr(output.as_posix()) + "\n"
            "  device: cpu\n"
            "  log_interval: 1\n"
            "  checkpoint_interval: 1\n",
            encoding="utf-8",
        )
        return config_path

    def test_main_trains_one_epoch_and_writes_log_checkpoint(self) -> None:
        module = _load_script()
        with tempfile.TemporaryDirectory() as holder:
            root = Path(holder)
            bundle = root / "bundle"
            write_bundle(
                bundle,
                identities=("alice", "bob", "carol", "dave"),
                images_per_identity=2,
            )
            output = root / "run"
            config_path = self.write_config(root, bundle, output, epochs=1)
            self.assertEqual(
                module.main(
                    [
                        "--config",
                        str(config_path),
                        "--dataset-root",
                        str(bundle),
                        "--device",
                        "cpu",
                    ]
                ),
                0,
            )
            self.assertTrue((output / "checkpoints" / "last.pt").is_file())
            log_path = output / "train_log.csv"
            self.assertTrue(log_path.is_file())
            with log_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["epoch"], "1")

            snapshot = json.loads(
                (output / "config_snapshot.json").read_text(encoding="utf-8")
            )
            self.assertFalse(snapshot["resume"])
            self.assertEqual(snapshot["dataset_root_source"], "cli")
            self.assertEqual(
                Path(snapshot["config"]["data"]["dataset_root"]).resolve(),
                bundle.resolve(),
            )
            self.assertEqual(snapshot["effective"]["device"], "cpu")
            self.assertIsNone(snapshot["effective"]["scale"])
            self.assertIsNone(snapshot["effective"]["margin"])

    def test_main_resume_continues_without_repeating_epoch(self) -> None:
        module = _load_script()
        with tempfile.TemporaryDirectory() as holder:
            root = Path(holder)
            bundle = root / "bundle"
            write_bundle(
                bundle,
                identities=("alice", "bob", "carol", "dave"),
                images_per_identity=2,
            )
            output = root / "run"
            first_config = self.write_config(root, bundle, output, epochs=1)
            self.assertEqual(
                module.main(
                    [
                        "--config",
                        str(first_config),
                        "--dataset-root",
                        str(bundle),
                    ]
                ),
                0,
            )
            checkpoint = output / "checkpoints" / "last.pt"
            self.assertTrue(checkpoint.is_file())

            second_config = self.write_config(root, bundle, output, epochs=2)
            self.assertEqual(
                module.main(
                    [
                        "--config",
                        str(second_config),
                        "--dataset-root",
                        str(bundle),
                        "--resume",
                        str(checkpoint),
                    ]
                ),
                0,
            )
            with (output / "train_log.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["epoch"] for row in rows], ["1", "2"])

            resume_snapshot = json.loads(
                (output / "config_snapshot_resume_epoch_0001.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(resume_snapshot["resume"])
            self.assertEqual(resume_snapshot["checkpoint_epoch"], 1)
            self.assertEqual(
                resume_snapshot["config"]["training"]["epochs"], 2
            )
            self.assertTrue((output / "config_snapshot.json").is_file())

    def test_environment_dataset_root_override_is_snapshotted(self) -> None:
        module = _load_script()
        with tempfile.TemporaryDirectory() as holder:
            root = Path(holder)
            bundle = root / "bundle"
            write_bundle(
                bundle,
                identities=("alice", "bob", "carol", "dave"),
                images_per_identity=2,
            )
            output = root / "run"
            config_path = self.write_config(
                root,
                bundle,
                output,
                epochs=1,
                configured_root=root / "missing-configured-root",
            )
            with mock.patch.dict(
                os.environ, {module.DATASET_ROOT_ENV: str(bundle)}, clear=False
            ):
                self.assertEqual(
                    module.main(
                        ["--config", str(config_path), "--device", "cpu"]
                    ),
                    0,
                )
            snapshot = json.loads(
                (output / "config_snapshot.json").read_text(encoding="utf-8")
            )
            self.assertEqual(snapshot["dataset_root_source"], "env")
            self.assertEqual(
                Path(snapshot["config"]["data"]["dataset_root"]).resolve(),
                bundle.resolve(),
            )
            self.assertEqual(snapshot["effective"]["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
