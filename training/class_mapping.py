"""Persist a training class mapping with an integrity envelope.

The directory pipeline already writes a bare ``class_to_idx.json`` (contract:
sorted identities, contiguous labels).  Training output must never silently
overwrite that source mapping, so this module adds an envelope::

    {
      "format_version": 1,
      "class_to_idx": {"alice": 0, "bob": 1},
      "sha256": "<sha256 of the canonical class_to_idx JSON>"
    }

* The digest covers **only** ``class_to_idx`` (canonical JSON: sorted keys,
  compact separators, UTF-8), so the envelope is not self-referential.
* ``save_class_mapping`` is atomic (temp file + fsync + ``os.replace``) and
  idempotent for an identical mapping; a different existing mapping raises
  :class:`MappingConflictError` and leaves the file untouched.
* ``load_class_mapping`` verifies both the stored digest and an optional
  expected digest.

The data-source mapping itself is read-only here: use
``data_pipeline.manifest.load_class_to_idx`` for the bare source file.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from data_pipeline.manifest import ManifestError, MappingConflictError

__all__ = [
    "FORMAT_VERSION",
    "canonical_mapping_bytes",
    "load_class_mapping",
    "mapping_sha256",
    "save_class_mapping",
]

FORMAT_VERSION = 1
_ENVELOPE_FIELDS = frozenset({"format_version", "class_to_idx", "sha256"})


def _validate_mapping(mapping: Mapping[str, int], source: str) -> None:
    if not isinstance(mapping, Mapping) or not mapping:
        raise ManifestError(f"{source}: class mapping must be a non-empty mapping")
    values = list(mapping.values())
    for identity, label in mapping.items():
        if not isinstance(identity, str) or not identity:
            raise ManifestError(f"{source}: identity keys must be non-empty strings")
        if isinstance(label, bool) or not isinstance(label, int) or label < 0:
            raise ManifestError(
                f"{source}: label for {identity!r} must be a non-negative integer"
            )
    if len(set(values)) != len(values):
        raise ManifestError(f"{source}: duplicate labels are not allowed")
    if sorted(values) != list(range(len(values))):
        raise ManifestError(
            f"{source}: labels must be contiguous 0..{len(values) - 1}, "
            f"got {sorted(values)[:10]}"
        )


def canonical_mapping_bytes(mapping: Mapping[str, int]) -> bytes:
    """Canonical UTF-8 JSON used for the digest (sorted keys, no whitespace)."""

    _validate_mapping(mapping, "class mapping")
    payload = json.dumps(
        dict(mapping), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return payload.encode("utf-8")


def mapping_sha256(mapping: Mapping[str, int]) -> str:
    """SHA-256 of :func:`canonical_mapping_bytes`."""

    return hashlib.sha256(canonical_mapping_bytes(mapping)).hexdigest()


def load_class_mapping(
    path: str | Path, expected_sha256: str | None = None
) -> dict[str, int]:
    """Load and verify an envelope written by :func:`save_class_mapping`."""

    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"class mapping not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ManifestError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise ManifestError(f"{path}: expected a JSON object")
    if raw and not (set(raw) & _ENVELOPE_FIELDS):
        # Do not silently convert the old data-source mapping into an envelope.
        raise ManifestError(
            f"{path}: legacy bare class mapping is not a training envelope; "
            "use data_pipeline.manifest.load_class_to_idx() for data-source "
            "mappings, or save_class_mapping() to write a training envelope"
        )
    missing = _ENVELOPE_FIELDS - set(raw)
    unknown = set(raw) - _ENVELOPE_FIELDS
    if missing or unknown:
        raise ManifestError(
            f"{path}: invalid envelope (missing={sorted(missing)}, "
            f"unknown={sorted(unknown)})"
        )
    if type(raw["format_version"]) is not int or raw["format_version"] != FORMAT_VERSION:
        raise ManifestError(
            f"{path}: unsupported format_version {raw['format_version']!r}; "
            f"expected integer {FORMAT_VERSION}"
        )
    mapping = raw["class_to_idx"]
    if not isinstance(mapping, dict):
        raise ManifestError(f"{path}: 'class_to_idx' must be a JSON object")
    _validate_mapping(mapping, str(path))

    stored = raw["sha256"]
    if not isinstance(stored, str) or len(stored) != 64:
        raise ManifestError(f"{path}: 'sha256' must be a 64-character hex string")
    actual = mapping_sha256(mapping)
    if stored != actual:
        raise ManifestError(
            f"{path}: mapping SHA-256 mismatch (stored {stored[:12]}..., "
            f"actual {actual[:12]}...); the file was edited or corrupted"
        )
    if expected_sha256 is not None and expected_sha256 != actual:
        raise ManifestError(
            f"{path}: mapping SHA-256 {actual[:12]}... does not match the expected "
            f"{expected_sha256[:12]}..."
        )
    return dict(mapping)


def _write_envelope(path: Path, mapping: Mapping[str, int], digest: str) -> None:
    payload = {
        "format_version": FORMAT_VERSION,
        "class_to_idx": dict(mapping),
        "sha256": digest,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def save_class_mapping(mapping: Mapping[str, int], path: str | Path) -> str:
    """Atomically save ``mapping`` and return its SHA-256.

    Saving the same mapping twice is a no-op.  A different mapping already at
    ``path`` is a :class:`MappingConflictError` (never auto-overwritten).
    """

    path = Path(path)
    _validate_mapping(mapping, str(path))
    digest = mapping_sha256(mapping)

    if path.exists():
        existing = load_class_mapping(path)
        if existing != dict(mapping):
            raise MappingConflictError(
                f"class mapping already exists at {path} and differs from the "
                "current dataset; refusing to overwrite it"
            )
        return digest

    _write_envelope(path, mapping, digest)
    return digest
