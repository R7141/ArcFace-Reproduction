"""CSV epoch logger tests (stage 3.2.2)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from training.logger import CSV_COLUMNS, CSVLogError, EpochCSVLogger


def stats(epoch: int, *, loss: float = 0.5) -> dict:
    return {
        "epoch": epoch,
        "global_step": epoch * 2,
        "average_loss": loss,
        "learning_rate": 0.1,
        "samples_seen": epoch * 6,
        "epoch_duration_seconds": 0.5,
    }


class LoggerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "logs" / "train.csv"

    def read_rows(self) -> list[dict[str, str]]:
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_header_and_row(self) -> None:
        with EpochCSVLogger(self.path) as logger:
            logger.log_epoch(
                epoch=1,
                global_step=3,
                average_loss=0.5,
                learning_rate=0.1,
                samples_seen=12,
                epoch_duration_seconds=1.25,
            )
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        self.assertEqual(tuple(header), CSV_COLUMNS)
        rows = self.read_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["epoch"], "1")
        self.assertEqual(rows[0]["global_step"], "3")
        self.assertEqual(rows[0]["samples_seen"], "12")

    def test_multiple_epochs_append_without_overwrite(self) -> None:
        for epoch in (1, 2):
            with EpochCSVLogger(self.path) as logger:
                logger.log_epoch(
                    epoch=epoch,
                    global_step=epoch * 2,
                    average_loss=1.0 / epoch,
                    learning_rate=0.1 / epoch,
                    samples_seen=epoch * 6,
                    epoch_duration_seconds=0.5,
                )
        rows = self.read_rows()
        self.assertEqual([row["epoch"] for row in rows], ["1", "2"])
        self.assertEqual(len(rows), 2)

    def test_existing_header_mismatch_is_rejected(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("wrong,header\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            EpochCSVLogger(self.path)

    def test_reconcile_removes_future_and_keeps_checkpoint_epoch(self) -> None:
        with EpochCSVLogger(self.path) as logger:
            logger.log_epoch(**stats(1))
            logger.log_epoch(**stats(2))
            logger.reconcile(checkpoint_epoch=1, epoch_stats=stats(1))
        rows = self.read_rows()
        self.assertEqual([row["epoch"] for row in rows], ["1"])

    def test_reconcile_inserts_missing_checkpoint_epoch(self) -> None:
        with EpochCSVLogger(self.path) as logger:
            logger.log_epoch(**stats(2))
            logger.reconcile(checkpoint_epoch=1, epoch_stats=stats(1))
        rows = self.read_rows()
        self.assertEqual([row["epoch"] for row in rows], ["1"])

    def test_reconcile_is_idempotent(self) -> None:
        with EpochCSVLogger(self.path) as logger:
            logger.log_epoch(**stats(1))
            logger.reconcile(checkpoint_epoch=1, epoch_stats=stats(1))
            logger.reconcile(checkpoint_epoch=1, epoch_stats=stats(1))
        rows = self.read_rows()
        self.assertEqual(len(rows), 1)

    def test_reconcile_mismatched_statistics_is_rejected(self) -> None:
        with EpochCSVLogger(self.path) as logger:
            logger.log_epoch(**stats(1, loss=0.9))
            with self.assertRaises(CSVLogError):
                logger.reconcile(checkpoint_epoch=1, epoch_stats=stats(1, loss=0.5))

    def test_log_epoch_duplicate_mismatch_is_rejected(self) -> None:
        with EpochCSVLogger(self.path) as logger:
            logger.log_epoch(**stats(1))
            logger.log_epoch(**stats(1))  # identical duplicate is idempotent
            with self.assertRaises(CSVLogError):
                logger.log_epoch(**stats(1, loss=0.9))
        self.assertEqual(len(self.read_rows()), 1)

    def test_rewrite_replace_failure_keeps_original_csv(self) -> None:
        logger = EpochCSVLogger(self.path)
        self.addCleanup(logger.close)
        logger.log_epoch(**stats(1))
        logger.log_epoch(**stats(2))
        before = self.path.read_bytes()

        with mock.patch(
            "training.logger.os.replace", side_effect=OSError("replace failed")
        ):
            with self.assertRaises(CSVLogError):
                logger.reconcile(checkpoint_epoch=1, epoch_stats=stats(1))

        self.assertEqual(self.path.read_bytes(), before)
        leftovers = [
            path.name
            for path in self.path.parent.iterdir()
            if path.name != self.path.name
        ]
        self.assertEqual(leftovers, [])
        # The logger must remain usable against the original file.
        logger.reconcile(checkpoint_epoch=1, epoch_stats=stats(1))
        self.assertEqual([row["epoch"] for row in logger._read_rows()], ["1"])


if __name__ == "__main__":
    unittest.main()
