"""Reader for the InsightFace ``faces_webface_112x112`` RecordIO bundle.

The bundle ships as three files::

    train.idx   text index, one ``<key>\\t<byte offset>`` per line
    train.rec   concatenated records
    train.lst   text listing (label, source path, bbox, landmarks)

``train.rec`` is **not** the stock MXNet RecordIO container.  Every record is a
32-byte little-endian header followed by a JPEG payload that is zero padded to a
4-byte boundary::

    offset  size  field
    ------  ----  ------------------------------------------------
    0       4     magic, always 0xCED7230A
    4       4     payload length + 24  (payload = field - 24)
    8       8     reserved (0)
    16      4     sequence number, 1-based, matches the idx key
    20      4     reserved (0)
    24      4     reserved (0)
    28      4     reserved (0)
    32      N     JPEG payload (FF D8 ... FF D9), zero padded to 4 bytes

The shipped bundle holds 490,623 image records followed by 10,572 records that
carry an 8-byte placeholder payload instead of a JPEG (one per identity).  They
are reported as ``is_image() == False`` and are skipped by the dataset layer.

This module only uses ``struct`` and the file system, so the identical code runs
on the CPU-only member machine without CUDA, conda or a pinned PyTorch build.
"""

from __future__ import annotations

import struct
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, List, Sequence, Tuple, Union

__all__ = [
    "HEADER_SIZE",
    "JPEG_EOI",
    "JPEG_SOI",
    "PADDING_ALIGNMENT",
    "RECORD_MAGIC",
    "IndexEntry",
    "LeadingImageScan",
    "NotAnImageRecord",
    "RecordHeader",
    "RecordIOError",
    "RecordIOReader",
    "read_index",
    "read_index_entries",
]

RECORD_MAGIC = 0xCED7230A
HEADER_SIZE = 32
PADDING_ALIGNMENT = 4

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"

#: ``<magic:u32, payload+24:u32, reserved:u64, seq:u32, reserved*3:u32>``
_HEADER = struct.Struct("<IIQIIII")

PathLike = Union[str, Path]


class RecordIOError(RuntimeError):
    """The ``.idx`` / ``.rec`` pair is malformed or inconsistent."""


class NotAnImageRecord(RecordIOError):
    """The addressed record does not hold a JPEG payload."""


@dataclass(frozen=True)
class RecordHeader:
    """Decoded 32-byte record header."""

    offset: int
    payload_size: int
    sequence: int

    @property
    def payload_offset(self) -> int:
        return self.offset + HEADER_SIZE


@dataclass(frozen=True)
class IndexEntry:
    """One ``<key>\\t<offset>`` line, kept in file order.

    Keys are **not** required to be globally increasing: the shipped index
    contains a later block whose keys restart at 0.  Duplicate keys are
    therefore legal and are preserved as-is.
    """

    key: int
    offset: int
    line_no: int


@dataclass(frozen=True)
class LeadingImageScan:
    """Result of walking the leading image records."""

    count: int
    #: ``(record index, idx key, header sequence)`` for image records whose
    #: header sequence does not match the index key.
    sequence_mismatches: Tuple[Tuple[int, int, int], ...]


def read_index_entries(idx_path: PathLike) -> List[IndexEntry]:
    """Return ``(key, offset, line)`` entries from ``train.idx``.

    Only the *offsets* are constrained (non-negative, strictly increasing and
    starting at 0).  Keys may repeat or restart; the original order is kept.
    """

    path = Path(idx_path)
    entries: List[IndexEntry] = []
    with path.open("r", encoding="ascii", errors="strict") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise RecordIOError(
                    f"{path}:{line_no}: expected '<key>\\t<offset>', got {line!r}"
                )
            try:
                key = int(parts[0])
                offset = int(parts[1])
            except ValueError as exc:  # pragma: no cover - defensive
                raise RecordIOError(
                    f"{path}:{line_no}: non-integer index entry {line!r}"
                ) from exc
            if key < 0:
                raise RecordIOError(f"{path}:{line_no}: negative key {key}")
            if offset < 0:
                raise RecordIOError(f"{path}:{line_no}: negative offset {offset}")
            if entries and offset <= entries[-1].offset:
                raise RecordIOError(
                    f"{path}:{line_no}: offsets must be strictly increasing "
                    f"({offset} after {entries[-1].offset})"
                )
            entries.append(IndexEntry(key=key, offset=offset, line_no=line_no))

    if not entries:
        raise RecordIOError(f"{path}: index file is empty")
    if entries[0].offset != 0:
        raise RecordIOError(
            f"{path}: first offset must be 0, got {entries[0].offset}"
        )
    return entries


def read_index(idx_path: PathLike) -> List[int]:
    """Return record offsets from ``train.idx`` in file order.

    Backwards-compatible view over :func:`read_index_entries`; use that
    function when the ``<key>`` column is needed.
    """

    return [entry.offset for entry in read_index_entries(idx_path)]


class RecordIOReader:
    """Random access over ``train.rec`` through the offsets of ``train.idx``.

    One file handle is kept per process and dropped on pickling, so each
    :class:`torch.utils.data.DataLoader` worker opens its own handle.
    """

    def __init__(self, rec_path: PathLike, idx_path: PathLike) -> None:
        self.rec_path = Path(rec_path)
        self.idx_path = Path(idx_path)
        for path in (self.rec_path, self.idx_path):
            if not path.is_file():
                raise FileNotFoundError(f"dataset file not found: {path}")
        entries = read_index_entries(self.idx_path)
        # Compact columns instead of 501k ``IndexEntry`` objects.  ``entry()``
        # and ``entries`` rebuild the dataclass view on demand; ``__getitem__``
        # paths only need the columns below, so pickling stays small.
        self._keys = array("i", (entry.key for entry in entries))
        self._offsets = array("q", (entry.offset for entry in entries))
        self._line_nos = array("i", (entry.line_no for entry in entries))
        self._entries: List[IndexEntry] | None = None
        self._file_size = self.rec_path.stat().st_size
        if self._offsets[-1] >= self._file_size:
            raise RecordIOError(
                f"{self.idx_path}: last offset {self._offsets[-1]} is outside "
                f"{self.rec_path} ({self._file_size} bytes)"
            )
        self._handle: BinaryIO | None = None

    # -- lifecycle ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self._offsets)

    @property
    def offsets(self) -> Sequence[int]:
        return tuple(self._offsets)

    def _entry_list(self) -> List[IndexEntry]:
        """Rebuild the dataclass view lazily (debug / metadata API only)."""

        if self._entries is None:
            self._entries = [
                IndexEntry(
                    key=int(self._keys[index]),
                    offset=int(self._offsets[index]),
                    line_no=int(self._line_nos[index]),
                )
                for index in range(len(self._offsets))
            ]
        return self._entries

    @property
    def entries(self) -> Sequence[IndexEntry]:
        return tuple(self._entry_list())

    @property
    def keys(self) -> Sequence[int]:
        return tuple(self._keys)

    def entry(self, index: int) -> IndexEntry:
        """Index metadata (key / offset / line number) for ``index``."""
        return self._entry_list()[self._check_index(index)]

    def key(self, index: int) -> int:
        """The ``<key>`` column of ``train.idx`` for ``index``."""
        return int(self._keys[self._check_index(index)])

    @property
    def file_size(self) -> int:
        return self._file_size

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "RecordIOReader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_handle"] = None
        # The dataclass view is rebuilt from the compact arrays on demand.
        state["_entries"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    # -- internals ---------------------------------------------------------
    def _file(self) -> BinaryIO:
        if self._handle is None:
            self._handle = self.rec_path.open("rb")
        return self._handle

    def _record_end(self, index: int) -> int:
        if index + 1 < len(self._offsets):
            return self._offsets[index + 1]
        return self._file_size

    def _check_index(self, index: int) -> int:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"index must be int, got {type(index).__name__}")
        if index < 0:
            index += len(self._offsets)
        if not 0 <= index < len(self._offsets):
            raise IndexError(f"record index out of range: {index}")
        return index

    # -- public API --------------------------------------------------------
    def header(self, index: int) -> RecordHeader:
        """Decode the 32-byte header of ``index`` without reading the payload."""

        index = self._check_index(index)
        offset = self._offsets[index]
        end = self._record_end(index)
        if end - offset < HEADER_SIZE:
            raise RecordIOError(
                f"record {index} at offset {offset} is shorter than a header "
                f"({end - offset} bytes)"
            )
        handle = self._file()
        handle.seek(offset)
        raw = handle.read(HEADER_SIZE)
        if len(raw) != HEADER_SIZE:  # pragma: no cover - truncated file
            raise RecordIOError(f"record {index}: truncated header")
        magic, size_field, _reserved, sequence, _r1, _r2, _r3 = _HEADER.unpack(raw)
        if magic != RECORD_MAGIC:
            raise RecordIOError(
                f"record {index} at offset {offset}: bad magic 0x{magic:08X}, "
                f"expected 0x{RECORD_MAGIC:08X}"
            )
        if size_field < 24:
            raise RecordIOError(
                f"record {index} at offset {offset}: invalid size field {size_field}"
            )
        return RecordHeader(
            offset=offset, payload_size=size_field - 24, sequence=sequence
        )

    def is_image(self, index: int) -> bool:
        """Whether the record starts with a JPEG SOI marker."""

        return self._payload_is_jpeg(self.header(index))

    def _payload_is_jpeg(self, header: RecordHeader) -> bool:
        if header.payload_size < len(JPEG_SOI):
            return False
        handle = self._file()
        handle.seek(header.payload_offset)
        return handle.read(len(JPEG_SOI)) == JPEG_SOI

    def sequence_matches_key(self, index: int) -> bool:
        """Whether the header sequence equals the index key for ``index``."""
        index = self._check_index(index)
        return self.header(index).sequence == self._keys[index]

    def read_payload(self, index: int) -> bytes:
        """Return the exact payload of ``index`` with the padding stripped.

        Raises :class:`RecordIOError` if the payload overruns the record
        boundary, if more than ``PADDING_ALIGNMENT - 1`` padding bytes are found
        (index and rec file disagree) or if the padding is not zero filled.
        """

        index = self._check_index(index)
        header = self.header(index)
        end = self._record_end(index)
        padding = end - (header.payload_offset + header.payload_size)
        if padding < 0:
            raise RecordIOError(
                f"record {index}: payload of {header.payload_size} bytes "
                f"overruns the record boundary by {-padding} bytes"
            )
        if padding >= PADDING_ALIGNMENT:
            raise RecordIOError(
                f"record {index}: {padding} padding bytes (expected < "
                f"{PADDING_ALIGNMENT}); the index and the rec file disagree"
            )
        handle = self._file()
        handle.seek(header.payload_offset)
        payload = handle.read(header.payload_size)
        if len(payload) != header.payload_size:  # pragma: no cover
            raise RecordIOError(f"record {index}: truncated payload")
        if padding:
            tail = handle.read(padding)
            if tail.strip(b"\x00"):
                raise RecordIOError(
                    f"record {index}: padding is not zero filled ({tail.hex()})"
                )
        return payload

    def read_image(self, index: int) -> bytes:
        """Return the JPEG bytes of ``index``, validating SOI and EOI."""

        payload = self.read_payload(index)
        if not payload.startswith(JPEG_SOI):
            raise NotAnImageRecord(
                f"record {index} does not contain a JPEG image "
                f"(payload starts with {payload[:4].hex()})"
            )
        if not payload.endswith(JPEG_EOI):
            raise RecordIOError(f"record {index}: JPEG payload has no EOI marker")
        return payload

    def iter_images(
        self, start: int = 0, stop: int | None = None
    ) -> Iterator[Tuple[int, bytes]]:
        """Yield ``(index, jpeg_bytes)`` for every image record in the range."""

        stop = len(self) if stop is None else min(stop, len(self))
        for index in range(start, stop):
            try:
                yield index, self.read_image(index)
            except NotAnImageRecord:
                continue

    def scan_leading_images(self, limit: int | None = None) -> LeadingImageScan:
        """Walk the leading image records, checking sequence vs index key."""

        stop = len(self) if limit is None else min(limit, len(self))
        mismatches: List[Tuple[int, int, int]] = []
        count = 0
        for index in range(stop):
            header = self.header(index)
            if not self._payload_is_jpeg(header):
                break
            count += 1
            key = self._keys[index]
            if header.sequence != key:
                mismatches.append((index, key, header.sequence))
        return LeadingImageScan(count=count, sequence_mismatches=tuple(mismatches))

    def count_leading_images(self, limit: int | None = None) -> int:
        """Number of consecutive image records starting at 0.

        The bundle stores all images first and the placeholders afterwards, so
        this is the cheapest full scan of the image count.
        """

        return self.scan_leading_images(limit).count
