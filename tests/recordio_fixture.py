"""Synthetic RecordIO fixture builder shared by the dataset tests.

Nothing here touches the real dataset: every JPEG is generated with PIL and the
``.rec`` / ``.idx`` / ``.lst`` triple is written from scratch, using exactly the
byte layout documented in :mod:`data_pipeline.recordio`.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from PIL import Image

RECORD_MAGIC = 0xCED7230A
HEADER_SIZE = 32
JPEG_SOI = b"\xff\xd8"
PLACEHOLDER_PAYLOAD = b"\x00\x01\x02\x03\x04\x05\x06\x07"


@dataclass(frozen=True)
class SyntheticBundle:
    root: Path
    identities: Tuple[str, ...]
    class_to_idx: Dict[str, int]
    image_rows: int
    placeholder_records: int


def jpeg_bytes(color: Tuple[int, int, int], size: Tuple[int, int] = (112, 112)) -> bytes:
    """Return a quality-95 JPEG of a flat colour."""

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def pack_record(payload: bytes, sequence: int) -> bytes:
    """Encode one 32-byte header + payload + zero padding to 4 bytes."""

    header = struct.pack(
        "<IIQIIII", RECORD_MAGIC, len(payload) + 24, 0, sequence, 0, 0, 0
    )
    padding = (-len(payload)) % 4
    return header + payload + (b"\x00" * padding)


def write_bundle(
    root: Path,
    *,
    identities: Sequence[str] = ("alice", "bob", "carol"),
    images_per_identity: int = 3,
    size: Tuple[int, int] = (112, 112),
    annotated_rows: bool = True,
    placeholders: bool = True,
    extra_image_rows: int = 0,
    color_offset: int = 0,
) -> SyntheticBundle:
    """Write a tiny ``train.rec`` / ``train.idx`` / ``train.lst`` triple.

    ``extra_image_rows`` writes additional listing rows that have **no**
    counterpart in the rec file, which is how the alignment guard is exercised.
    """

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    sorted_identities = tuple(sorted(identities))
    class_to_idx = {
        identity: index for index, identity in enumerate(sorted_identities)
    }

    lst_lines: List[str] = []
    payloads: List[bytes] = []
    sequence = 1

    for position, identity in enumerate(sorted_identities):
        for image_no in range(images_per_identity):
            label = class_to_idx[identity]
            source_path = (
                f"/raid5data/dplearn/CASIA-WebFace/{identity}/{image_no:03d}.jpg"
            )
            if annotated_rows:
                bbox = "57.0\t59.0\t187.0\t212.0"
                marks = "\t".join(str(10.0 + i) for i in range(10))
                lst_lines.append(f"0\t{source_path}\t{label}\t{bbox}\t{marks}")
            else:
                lst_lines.append(f"0\t{source_path}\t{label}")
            color = (
                (position * 40 + image_no * 10 + color_offset) % 256,
                (position * 20 + image_no * 5) % 256,
                (image_no * 30) % 256,
            )
            payloads.append(jpeg_bytes(color, size))
            sequence += 1

    for extra in range(extra_image_rows):
        identity = sorted_identities[extra % len(sorted_identities)]
        label = class_to_idx[identity]
        bbox = "10.0\t11.0\t100.0\t101.0"
        marks = "\t".join(str(1.0 + i) for i in range(10))
        lst_lines.append(
            f"0\t/raid5data/dplearn/CASIA-WebFace/{identity}/x{extra}.jpg"
            f"\t{label}\t{bbox}\t{marks}"
        )

    (root / "train.lst").write_text("\n".join(lst_lines) + "\n", encoding="utf-8")

    rec_parts: List[bytes] = []
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for index, payload in enumerate(payloads, start=1):
        blob = pack_record(payload, index)
        offsets.append((index, cursor))
        rec_parts.append(blob)
        cursor += len(blob)

    placeholder_count = 0
    if placeholders:
        for placeholder in range(len(sorted_identities)):
            blob = pack_record(PLACEHOLDER_PAYLOAD, sequence)
            offsets.append((placeholder, cursor))
            rec_parts.append(blob)
            cursor += len(blob)
            sequence += 1
            placeholder_count += 1

    (root / "train.rec").write_bytes(b"".join(rec_parts))
    (root / "train.idx").write_text(
        "".join(f"{key}\t{offset}\n" for key, offset in offsets), encoding="ascii"
    )

    return SyntheticBundle(
        root=root,
        identities=sorted_identities,
        class_to_idx=class_to_idx,
        image_rows=len(payloads),
        placeholder_records=placeholder_count,
    )


def write_verification_bin(
    path: Path,
    *,
    images_per_pair: int = 2,
    pairs: Iterable[bool] = (True, False, True, True),
    storage: str = "bytes",
    size: Tuple[int, int] = (112, 112),
) -> None:
    """Write a synthetic ``.bin`` verification set.

    ``storage='bytes'`` mirrors ``lfw.bin`` (Python 2 style bytes) and
    ``storage='array'`` mirrors the other five sets (``numpy.ndarray`` uint8).
    """

    import pickle

    flags = list(pairs)
    images: List[object] = []
    for index in range(len(flags)):
        color = ((index * 37) % 256, (index * 11) % 256, (index * 97) % 256)
        blob = jpeg_bytes(color, size)
        if storage == "array":
            import numpy as np

            images.append(np.frombuffer(blob, dtype=np.uint8).reshape(-1, 1))
        elif storage == "bytes":
            images.append(blob)
        else:
            raise ValueError(f"unknown storage {storage!r}")
        for _ in range(images_per_pair - 1):
            images.append(images[-1])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump((images, flags), handle)
