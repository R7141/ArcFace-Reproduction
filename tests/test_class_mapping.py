"""Tests for training/class_mapping.py (stage 3.2.1).

The module must be deterministic, detect tampering, refuse to overwrite a
different mapping, and write atomically.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from data_pipeline.manifest import ManifestError, MappingConflictError
from training.class_mapping import (
    canonical_mapping_bytes,
    load_class_mapping,
    mapping_sha256,
    save_class_mapping,
)

MAPPING = {"alice": 0, "bob": 1, "carol": 2}


class ClassMappingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.path = self.root / "class_to_idx.json"

    # -- determinism -------------------------------------------------------
    def test_sha256_is_deterministic_and_insertion_order_independent(self) -> None:
        reordered = {"carol": 2, "alice": 0, "bob": 1}
        self.assertEqual(mapping_sha256(MAPPING), mapping_sha256(reordered))
        self.assertEqual(mapping_sha256(MAPPING), mapping_sha256(MAPPING))
        self.assertEqual(len(mapping_sha256(MAPPING)), 64)
        self.assertEqual(
            canonical_mapping_bytes(MAPPING),
            b'{"alice":0,"bob":1,"carol":2}',
        )

    def test_invalid_mappings_are_rejected(self) -> None:
        cases = [
            {},
            {"alice": 1},
            {"alice": 0, "bob": 0},
            {"alice": 0, "bob": 2},
            {"alice": -1},
            {"alice": True},
            {"": 0},
        ]
        for mapping in cases:
            with self.subTest(mapping=mapping), self.assertRaises(ManifestError):
                mapping_sha256(mapping)  # type: ignore[arg-type]

    # -- save / load -------------------------------------------------------
    def test_save_and_load_roundtrip(self) -> None:
        digest = save_class_mapping(MAPPING, self.path)
        self.assertEqual(digest, mapping_sha256(MAPPING))
        self.assertTrue(self.path.is_file())

        envelope = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(envelope["format_version"], 1)
        self.assertEqual(envelope["class_to_idx"], MAPPING)
        self.assertEqual(envelope["sha256"], digest)

        self.assertEqual(load_class_mapping(self.path), MAPPING)
        self.assertEqual(
            load_class_mapping(self.path, expected_sha256=digest), MAPPING
        )

    def test_saving_same_mapping_is_idempotent(self) -> None:
        first = save_class_mapping(MAPPING, self.path)
        before = self.path.read_bytes()
        second = save_class_mapping(dict(MAPPING), self.path)
        self.assertEqual(first, second)
        self.assertEqual(before, self.path.read_bytes())

    def test_different_existing_mapping_is_not_overwritten(self) -> None:
        save_class_mapping(MAPPING, self.path)
        before = self.path.read_bytes()
        with self.assertRaises(MappingConflictError):
            save_class_mapping({"alice": 0, "bob": 1, "dave": 2}, self.path)
        self.assertEqual(before, self.path.read_bytes())

    def test_no_temporary_files_are_left_behind(self) -> None:
        save_class_mapping(MAPPING, self.path)
        leftovers = [p.name for p in self.root.iterdir() if p.name != self.path.name]
        self.assertEqual(leftovers, [])

    def test_atomic_write_keeps_original_when_replace_fails(self) -> None:
        save_class_mapping(MAPPING, self.path)
        before = self.path.read_bytes()
        with mock.patch(
            "training.class_mapping.os.replace", side_effect=OSError("disk full")
        ):
            with self.assertRaises(OSError):
                save_class_mapping({"alice": 0, "bob": 1, "dave": 2}, self.root / "new.json")
        self.assertEqual(before, self.path.read_bytes())
        self.assertFalse((self.root / "new.json").exists())
        leftovers = [p.name for p in self.root.iterdir() if p.name != self.path.name]
        self.assertEqual(leftovers, [])
        self.assertEqual(load_class_mapping(self.path), MAPPING)

    # -- tampering ---------------------------------------------------------
    def test_mapping_tamper_is_detected(self) -> None:
        save_class_mapping(MAPPING, self.path)
        envelope = json.loads(self.path.read_text(encoding="utf-8"))
        envelope["class_to_idx"]["alice"] = 2
        envelope["class_to_idx"]["carol"] = 0
        self.path.write_text(json.dumps(envelope), encoding="utf-8")
        with self.assertRaises(ManifestError):
            load_class_mapping(self.path)

    def test_sha_tamper_is_detected(self) -> None:
        save_class_mapping(MAPPING, self.path)
        envelope = json.loads(self.path.read_text(encoding="utf-8"))
        envelope["sha256"] = "0" * 64
        self.path.write_text(json.dumps(envelope), encoding="utf-8")
        with self.assertRaises(ManifestError):
            load_class_mapping(self.path)

    def test_expected_sha_mismatch_is_detected(self) -> None:
        save_class_mapping(MAPPING, self.path)
        with self.assertRaises(ManifestError):
            load_class_mapping(self.path, expected_sha256="f" * 64)

    def test_bad_envelope_and_json_are_rejected(self) -> None:
        self.path.write_text("not json", encoding="utf-8")
        with self.assertRaises(ManifestError):
            load_class_mapping(self.path)

        self.path.write_text(json.dumps({"alice": 0}), encoding="utf-8")
        with self.assertRaises(ManifestError):
            load_class_mapping(self.path)

        self.path.unlink()
        save_class_mapping(MAPPING, self.path)
        envelope = json.loads(self.path.read_text(encoding="utf-8"))
        envelope["format_version"] = 99
        self.path.write_text(json.dumps(envelope), encoding="utf-8")
        with self.assertRaises(ManifestError):
            load_class_mapping(self.path)

    def test_missing_file(self) -> None:
        with self.assertRaises(ManifestError):
            load_class_mapping(self.root / "absent.json")

    def test_format_version_must_be_strict_int(self) -> None:
        save_class_mapping(MAPPING, self.path)
        envelope = json.loads(self.path.read_text(encoding="utf-8"))
        for bad_version in (True, 1.0):
            with self.subTest(bad_version=bad_version):
                envelope["format_version"] = bad_version
                self.path.write_text(json.dumps(envelope), encoding="utf-8")
                with self.assertRaises(ManifestError):
                    load_class_mapping(self.path)

    def test_legacy_bare_mapping_has_clear_error(self) -> None:
        self.path.write_text(json.dumps(MAPPING), encoding="utf-8")
        with self.assertRaisesRegex(ManifestError, "load_class_to_idx"):
            load_class_mapping(self.path)


if __name__ == "__main__":
    unittest.main()
