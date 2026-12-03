"""Parsing for ``train.lst`` (InsightFace ``faces_webface_112x112`` bundle).

``train.lst`` is a tab separated text listing.  The shipped copy has 494,149
lines in one of two shapes::

    0<TAB>/raid5data/.../0000045/001.jpg<TAB>0<TAB>bbox(4)<TAB>landmark(10)
    0<TAB>/raid5data/.../0000099/181.jpg<TAB>1

Column layout (1-based) of the annotated form:

===  =======  =====================================================
1    flag     always 0 in the shipped bundle, not used by this project
2    path     absolute path of the *source* image (never exists locally)
3    label    identity label, 0-based, contiguous over the whole bundle
4-7  bbox     x0 y0 x1 y1
8-17 marks    5 landmarks as x0 y0 x1 y1 x2 y2 x3 y3 x4 y4
===  =======  =====================================================

The identity name is the parent directory of ``path``.  Labels are exactly
``build_class_to_idx`` applied to the sorted identity names, which is the same
mapping contract frozen in ``docs/model-interface-contract.md`` section 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

from .manifest import DataPipelineError, build_class_to_idx

__all__ = [
    "ANNOTATED_COLUMNS",
    "LstEntry",
    "LstError",
    "annotated_entries",
    "check_label_consistency",
    "read_train_lst",
]

ANNOTATED_COLUMNS = 17

PathLike = Union[str, Path]


class LstError(DataPipelineError):
    """``train.lst`` is missing, malformed or internally inconsistent."""


@dataclass(frozen=True)
class LstEntry:
    """One line of ``train.lst``."""

    line_no: int
    label: int
    source_path: str
    bbox: Tuple[float, float, float, float] | None
    landmarks: Tuple[float, ...] | None

    @property
    def identity(self) -> str:
        """Identity folder name, i.e. the parent directory of ``source_path``."""

        parts = self.source_path.replace("\\", "/").rstrip("/").split("/")
        if len(parts) < 2:
            raise LstError(
                f"train.lst:{self.line_no}: path has no identity folder: "
                f"{self.source_path!r}"
            )
        return parts[-2]

    @property
    def annotated(self) -> bool:
        """Whether the line carries bbox + landmark columns (17 columns)."""

        return self.bbox is not None


def read_train_lst(path: PathLike) -> List[LstEntry]:
    """Parse ``train.lst`` into a list of :class:`LstEntry` (file order kept)."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset file not found: {path}")

    entries: List[LstEntry] = []
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line_no, line in enumerate(handle, start=1):
            raw = line.rstrip("\n")
            if not raw:
                continue
            fields = raw.split("\t")
            if len(fields) < 3:
                raise LstError(
                    f"{path}:{line_no}: expected >= 3 tab separated fields, "
                    f"got {len(fields)}"
                )
            try:
                label = int(fields[2])
            except ValueError as exc:
                raise LstError(
                    f"{path}:{line_no}: label must be an integer, "
                    f"got {fields[2]!r}"
                ) from exc
            if label < 0:
                raise LstError(f"{path}:{line_no}: negative label {label}")

            bbox: Tuple[float, float, float, float] | None = None
            landmarks: Tuple[float, ...] | None = None
            if len(fields) >= ANNOTATED_COLUMNS:
                try:
                    bbox = (
                        float(fields[3]),
                        float(fields[4]),
                        float(fields[5]),
                        float(fields[6]),
                    )
                    landmarks = tuple(float(value) for value in fields[7:17])
                except ValueError as exc:
                    raise LstError(
                        f"{path}:{line_no}: bbox/landmark columns are not "
                        f"numeric: {fields[3:17]!r}"
                    ) from exc

            entries.append(
                LstEntry(
                    line_no=line_no,
                    label=label,
                    source_path=fields[1],
                    bbox=bbox,
                    landmarks=landmarks,
                )
            )

    if not entries:
        raise LstError(f"{path}: listing has no data rows")
    return entries


def annotated_entries(entries: Sequence[LstEntry]) -> List[LstEntry]:
    """Entries that carry the full bbox + landmark annotation."""

    return [entry for entry in entries if entry.annotated]


def build_class_mapping(entries: Iterable[LstEntry]) -> Dict[str, int]:
    """Identity -> label mapping sorted by Unicode code point (contract 6)."""

    identities = {entry.identity for entry in entries}
    return build_class_to_idx(identities)


def check_label_consistency(
    entries: Sequence[LstEntry], mapping: Dict[str, int]
) -> List[Tuple[int, int, int]]:
    """Return ``(line_no, label, expected)`` for every mismatching row.

    An empty result means every row's ``label`` column equals
    ``mapping[identity]``, i.e. the listing already encodes the frozen mapping.
    """

    mismatches: List[Tuple[int, int, int]] = []
    for entry in entries:
        expected = mapping.get(entry.identity)
        if expected is None or expected != entry.label:
            mismatches.append((entry.line_no, entry.label, -1 if expected is None else expected))
    return mismatches
