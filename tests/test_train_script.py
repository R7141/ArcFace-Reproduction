"""End-to-end test for the ``scripts/train.py`` entry point (stage 3.2.2)."""

from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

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
        self, root: Path, bundle: Path, output: Path, epochs: int
    ) -> Path:
        config_path = root / "train.yaml"
        config_path.write_text(
            "data:\n"
            "  dataset_type: recordio\n"
            f"  dataset_root: '{bundle.as_posix()}'\n"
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
                    ["--config", str(config_path), "--device", "cpu"]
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
            self.assertEqual(module.main(["--config", str(first_config)]), 0)
            checkpoint = output / "checkpoints" / "last.pt"
            self.assertTrue(checkpoint.is_file())

            second_config = self.write_config(root, bundle, output, epochs=2)
            self.assertEqual(
                module.main(
                    ["--config", str(second_config), "--resume", str(checkpoint)]
                ),
                0,
            )
            with (output / "train_log.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["epoch"] for row in rows], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
