"""Append-only CSV epoch logger with checkpoint reconciliation (stage 3.2.2)."""

from __future__ import annotations

import csv
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

__all__ = ["CSV_COLUMNS", "CSVLogError", "EpochCSVLogger"]

CSV_COLUMNS = (
    "epoch",
    "global_step",
    "average_loss",
    "learning_rate",
    "samples_seen",
    "epoch_duration_seconds",
)
_INT_FIELDS = ("epoch", "global_step", "samples_seen")
_FLOAT_FIELDS = ("average_loss", "learning_rate", "epoch_duration_seconds")


class CSVLogError(ValueError):
    """The CSV log is malformed or cannot be reconciled safely."""


class EpochCSVLogger:
    """Append one row per epoch, preserving existing logs when resuming."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = None
        self._writer = None
        self._open()

    def _open(self) -> None:
        self._file = self.path.open("a", encoding="utf-8", newline="")
        need_header = self.path.stat().st_size == 0
        if not need_header:
            with self.path.open("r", encoding="utf-8", newline="") as existing:
                reader = csv.reader(existing)
                header = next(reader, None)
            if header != list(CSV_COLUMNS):
                self._file.close()
                self._file = None
                raise CSVLogError(
                    f"{self.path}: existing CSV header {header!r} does not match "
                    f"{list(CSV_COLUMNS)!r}"
                )
        self._writer = csv.DictWriter(
            self._file, fieldnames=list(CSV_COLUMNS), extrasaction="raise"
        )
        if need_header:
            self._writer.writeheader()
            self._file.flush()

    # -- row helpers -------------------------------------------------------
    def _read_rows(self) -> list[dict[str, str]]:
        if not self.path.is_file():
            return []
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(CSV_COLUMNS):
                raise CSVLogError(
                    f"{self.path}: CSV header is {reader.fieldnames!r}, expected "
                    f"{list(CSV_COLUMNS)!r}"
                )
            rows = list(reader)
        for row in rows:
            self._validate_row(row)
        return rows

    @staticmethod
    def _validate_row(row: Mapping[str, Any]) -> None:
        if set(row) != set(CSV_COLUMNS):
            raise CSVLogError(f"CSV row has unexpected fields: {row!r}")
        for field in _INT_FIELDS:
            try:
                int(row[field])
            except (TypeError, ValueError) as exc:
                raise CSVLogError(f"CSV field {field!r} is not an integer") from exc
        for field in _FLOAT_FIELDS:
            try:
                value = float(row[field])
            except (TypeError, ValueError) as exc:
                raise CSVLogError(f"CSV field {field!r} is not a number") from exc
            if not math.isfinite(value):
                raise CSVLogError(f"CSV field {field!r} is not finite")

    @staticmethod
    def _normalise_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
        missing = [field for field in CSV_COLUMNS if field not in stats]
        if missing:
            raise CSVLogError(f"epoch stats missing field(s): {missing}")
        normalised: dict[str, Any] = {}
        for field in _INT_FIELDS:
            try:
                normalised[field] = int(stats[field])
            except (TypeError, ValueError) as exc:
                raise CSVLogError(f"epoch stats field {field!r} is not an integer") from exc
        for field in _FLOAT_FIELDS:
            try:
                normalised[field] = float(stats[field])
            except (TypeError, ValueError) as exc:
                raise CSVLogError(f"epoch stats field {field!r} is not a number") from exc
            if not math.isfinite(normalised[field]):
                raise CSVLogError(f"epoch stats field {field!r} is not finite")
        return normalised

    @staticmethod
    def _row_epoch(row: Mapping[str, Any]) -> int:
        try:
            return int(row["epoch"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CSVLogError(f"CSV row has invalid epoch: {row!r}") from exc

    @classmethod
    def _row_matches_stats(
        cls, row: Mapping[str, Any], stats: Mapping[str, Any]
    ) -> tuple[bool, str | None]:
        for field in _INT_FIELDS:
            try:
                row_value = int(row[field])
                expected = int(stats[field])
            except (KeyError, TypeError, ValueError):
                return False, field
            if row_value != expected:
                return False, field
        for field in _FLOAT_FIELDS:
            try:
                row_value = float(row[field])
                expected = float(stats[field])
            except (KeyError, TypeError, ValueError):
                return False, field
            if not math.isclose(row_value, expected, rel_tol=1e-9, abs_tol=1e-12):
                return False, field
        return True, None

    @classmethod
    def _rows_equal(cls, first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
        return cls._row_matches_stats(first, second)[0]

    def _rewrite(self, rows: list[dict[str, Any]]) -> None:
        """Atomically replace the CSV with ``rows`` and reopen append mode."""

        self.close()
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=str(self.path.parent)
        )
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            with temporary_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
                writer.writeheader()
                writer.writerows(rows)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
        except OSError as exc:
            temporary_path.unlink(missing_ok=True)
            raise CSVLogError(
                f"{self.path}: failed to rewrite CSV atomically: {exc}"
            ) from exc
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
        finally:
            self._open()

    # -- public API --------------------------------------------------------
    def log_epoch(
        self,
        *,
        epoch: int,
        global_step: int,
        average_loss: float,
        learning_rate: float,
        samples_seen: int,
        epoch_duration_seconds: float,
    ) -> None:
        if self._writer is None or self._file is None:
            raise ValueError("logger is closed")
        stats = self._normalise_stats(
            {
                "epoch": epoch,
                "global_step": global_step,
                "average_loss": average_loss,
                "learning_rate": learning_rate,
                "samples_seen": samples_seen,
                "epoch_duration_seconds": epoch_duration_seconds,
            }
        )
        existing = [
            row for row in self._read_rows() if self._row_epoch(row) == stats["epoch"]
        ]
        if existing:
            for row in existing:
                matches, field = self._row_matches_stats(row, stats)
                if not matches:
                    raise CSVLogError(
                        f"{self.path}: epoch {stats['epoch']} already exists with "
                        f"different {field}"
                    )
            return
        self._writer.writerow(stats)
        self._file.flush()

    def reconcile(self, *, checkpoint_epoch: int, epoch_stats: Mapping[str, Any]) -> None:
        """Make the CSV agree with the checkpoint's completed epoch.

        Rows after ``checkpoint_epoch`` are removed; the checkpoint epoch row is
        compared with the checkpoint statistics and inserted if missing.  The
        operation is idempotent and never silently overwrites a conflicting row.
        """

        checkpoint_epoch = int(checkpoint_epoch)
        stats = self._normalise_stats(epoch_stats)
        if stats["epoch"] != checkpoint_epoch:
            raise CSVLogError(
                f"checkpoint epoch {checkpoint_epoch} does not match epoch_stats "
                f"epoch {stats['epoch']}"
            )

        rows = self._read_rows()
        for row in rows:
            self._row_epoch(row)  # validate every epoch field

        kept: list[dict[str, Any]] = []
        by_epoch: dict[int, dict[str, Any]] = {}
        for row in rows:
            epoch = self._row_epoch(row)
            if epoch > checkpoint_epoch:
                continue
            previous = by_epoch.get(epoch)
            if previous is not None:
                if not self._rows_equal(previous, row):
                    raise CSVLogError(
                        f"{self.path}: duplicate epoch {epoch} rows disagree"
                    )
                continue
            by_epoch[epoch] = row
            kept.append(row)

        checkpoint_row = by_epoch.get(checkpoint_epoch)
        if checkpoint_row is not None:
            matches, field = self._row_matches_stats(checkpoint_row, stats)
            if not matches:
                raise CSVLogError(
                    f"{self.path}: epoch {checkpoint_epoch} statistics disagree with "
                    f"checkpoint field {field!r}"
                )
        else:
            kept.append({field: stats[field] for field in CSV_COLUMNS})

        kept.sort(key=self._row_epoch)
        if kept != rows:
            self._rewrite(kept)

    def log_mapping(self, row: Mapping[str, object]) -> None:
        """Compatibility hook for callers that build a row dict explicitly."""

        self.log_epoch(**row)  # type: ignore[arg-type]

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None

    def __enter__(self) -> "EpochCSVLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
