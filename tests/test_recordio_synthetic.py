"""Unit tests for the RecordIO reader, ``train.lst`` parser and the Dataset.

Every image here is synthetic: the ``.rec`` / ``.idx`` / ``.lst`` triple is
built from scratch in a temporary directory, so the suite runs offline and
never depends on the real dataset.

Windows note: a ``RecordIOReader`` keeps the ``.rec`` file open, which blocks
``TemporaryDirectory`` cleanup until the handle is released.  ``TempBundleMixin``
registers the close callback *after* the directory cleanup so that cleanups run
LIFO and the handle is closed first.
"""

from __future__ import annotations

import copy
import io
import pickle
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Callable, List
from unittest import mock

import torch
from PIL import Image

from data_pipeline import build_dataloader
from data_pipeline.integrity import inspect_record_bundle, inspect_verification_bins
from data_pipeline.recordio import (
    NotAnImageRecord,
    RecordIOError,
    RecordIOReader,
    read_index,
    read_index_entries,
)
from data_pipeline.train_list import (
    LstError,
    annotated_entries,
    build_class_mapping,
    check_label_consistency,
    read_train_lst,
)
from data_pipeline.verification import (
    VerificationError,
    VerificationPairDataset,
    decode_face,
    load_verification_set,
)
from data_pipeline.webface import (
    ImageShapeError,
    WebFaceAlignmentError,
    WebFaceRecordDataset,
)
from tests.recordio_fixture import (
    PLACEHOLDER_PAYLOAD,
    jpeg_bytes,
    pack_record,
    write_bundle,
    write_verification_bin,
)


class TempBundleMixin:
    """Creates synthetic bundles and tears everything down in the right order.

    A ``RecordIOReader`` keeps ``train.rec`` open; on Windows the handle must be
    closed before ``TemporaryDirectory.cleanup`` can delete the file.  A single
    LIFO cleanup callback closes handles first and deletes directories second,
    so test bodies can add extra bundles freely.
    """

    def make_bundle(self, **kwargs) -> tuple[tempfile.TemporaryDirectory, Path]:
        holder = tempfile.TemporaryDirectory()
        self._holders: List[tempfile.TemporaryDirectory] = [holder]
        self._closers: List[Callable[[], None]] = []
        self.addCleanup(self._teardown)
        root = Path(holder.name) / "bundle"
        write_bundle(root, **kwargs)
        return holder, root

    def extra_root(self, name: str) -> Path:
        """Create another temporary bundle root in the same teardown scope."""

        if not hasattr(self, "_holders"):
            self._holders = []
            self._closers = []
            self.addCleanup(self._teardown)
        holder = tempfile.TemporaryDirectory()
        self._holders.append(holder)
        return Path(holder.name) / name

    def _teardown(self) -> None:
        for close in getattr(self, "_closers", []):
            try:
                close()
            except Exception:  # noqa: BLE001 - cleanup must not mask failures
                pass
        for holder in getattr(self, "_holders", []):
            try:
                holder.cleanup()
            except Exception:  # noqa: BLE001 - best effort on Windows
                pass

    def open_reader(self, root: Path) -> RecordIOReader:
        reader = RecordIOReader(root / "train.rec", root / "train.idx")
        self._closers.append(reader.close)
        return reader

    def open_dataset(self, root: Path, **kwargs) -> WebFaceRecordDataset:
        dataset = WebFaceRecordDataset(root, **kwargs)
        self._closers.append(dataset.close)
        return dataset


# ---------------------------------------------------------------------------
# RecordIO reader
# ---------------------------------------------------------------------------
class RecordIOReaderTest(TempBundleMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._holder, self.root = self.make_bundle()
        self.reader = self.open_reader(self.root)

    def test_index_length_and_first_offset(self) -> None:
        # 3 identities x 3 images + 3 placeholder records
        self.assertEqual(len(self.reader), 12)
        self.assertEqual(self.reader.offsets[0], 0)
        self.assertEqual(len(read_index(self.root / "train.idx")), 12)

    def test_header_fields(self) -> None:
        header = self.reader.header(0)
        self.assertEqual(header.payload_size, len(self.reader.read_payload(0)))
        self.assertEqual(header.sequence, 1)
        self.assertEqual(header.payload_offset, header.offset + 32)
        self.assertEqual(self.reader.header(5).sequence, 6)

    def test_read_image_is_a_jpeg(self) -> None:
        payload = self.reader.read_image(0)
        self.assertTrue(payload.startswith(b"\xff\xd8"))
        self.assertTrue(payload.endswith(b"\xff\xd9"))
        with Image.open(io.BytesIO(payload)) as image:
            self.assertEqual(image.size, (112, 112))

    def test_padding_is_stripped(self) -> None:
        payload = self.reader.read_payload(0)
        record_size = self.reader.offsets[1] - self.reader.offsets[0]
        padding = record_size - 32 - len(payload)
        self.assertEqual(len(payload), self.reader.header(0).payload_size)
        self.assertGreaterEqual(padding, 0)
        self.assertLess(padding, 4)

    def test_placeholder_is_not_an_image(self) -> None:
        last_image = 8
        self.assertTrue(self.reader.is_image(last_image))
        self.assertFalse(self.reader.is_image(last_image + 1))
        with self.assertRaises(NotAnImageRecord):
            self.reader.read_image(last_image + 1)
        self.assertEqual(
            self.reader.read_payload(last_image + 1), PLACEHOLDER_PAYLOAD
        )

    def test_count_leading_images(self) -> None:
        self.assertEqual(self.reader.count_leading_images(), 9)

    def test_iter_images_skips_placeholders(self) -> None:
        collected = list(self.reader.iter_images())
        self.assertEqual(len(collected), 9)
        self.assertTrue(all(blob.startswith(b"\xff\xd8") for _, blob in collected))

    def test_index_validation(self) -> None:
        with self.assertRaises(TypeError):
            self.reader.header(True)
        with self.assertRaises(IndexError):
            self.reader.header(999)
        self.assertEqual(self.reader.header(-1).sequence, 12)

    def test_index_entries_preserve_keys_and_restart(self) -> None:
        entries = read_index_entries(self.root / "train.idx")
        self.assertEqual([entry.key for entry in entries[:9]], list(range(1, 10)))
        self.assertEqual([entry.key for entry in entries[9:]], [0, 1, 2])
        self.assertEqual(
            [entry.offset for entry in entries],
            read_index(self.root / "train.idx"),
        )
        # key 1 exists in both the image block and the restarted block
        self.assertEqual([entry.key for entry in entries].count(1), 2)

    def test_reader_accepts_keys_that_restart(self) -> None:
        self.assertEqual(self.reader.key(9), 0)
        positions = [i for i, key in enumerate(self.reader.keys) if key == 1]
        self.assertEqual(positions, [0, 10])
        self.assertTrue(self.reader.sequence_matches_key(0))

    def test_reader_is_picklable_for_dataloader_workers(self) -> None:
        clone = pickle.loads(pickle.dumps(self.reader))
        self.addCleanup(clone.close)
        self.assertIsNone(clone.__getstate__()["_handle"])
        self.assertEqual(clone.read_image(0), self.reader.read_image(0))

    def test_bad_magic_is_rejected(self) -> None:
        rec = self.root / "broken.rec"
        idx = self.root / "broken.idx"
        blob = bytearray(pack_record(jpeg_bytes((9, 9, 9)), 1))
        blob[0:4] = struct.pack("<I", 0xDEADBEEF)
        rec.write_bytes(bytes(blob))
        idx.write_text("1\t0\n", encoding="ascii")
        reader = RecordIOReader(rec, idx)
        self.addCleanup(reader.close)
        with self.assertRaises(RecordIOError):
            reader.header(0)

    def test_non_monotonic_index_is_rejected(self) -> None:
        idx = self.root / "bad.idx"
        idx.write_text("1\t0\n2\t10\n3\t5\n", encoding="ascii")
        with self.assertRaises(RecordIOError):
            read_index(idx)

    def test_index_must_start_at_zero(self) -> None:
        idx = self.root / "offset.idx"
        idx.write_text("1\t16\n", encoding="ascii")
        with self.assertRaises(RecordIOError):
            read_index(idx)

    def test_missing_files_are_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            RecordIOReader(self.root / "nope.rec", self.root / "train.idx")

    def test_deepcopy_does_not_share_the_handle(self) -> None:
        clone = copy.deepcopy(self.reader)
        self.addCleanup(clone.close)
        self.assertNotEqual(id(clone._file()), id(self.reader._file()))


# ---------------------------------------------------------------------------
# train.lst
# ---------------------------------------------------------------------------
class TrainListTest(TempBundleMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._holder, self.root = self.make_bundle()
        self.entries = read_train_lst(self.root / "train.lst")

    def test_row_counts(self) -> None:
        self.assertEqual(len(self.entries), 9)
        self.assertEqual(len(annotated_entries(self.entries)), 9)

    def test_identity_and_label(self) -> None:
        first = self.entries[0]
        self.assertEqual(first.identity, "alice")
        self.assertEqual(first.label, 0)
        self.assertNotIn("\\", first.source_path)
        self.assertTrue(first.annotated)

    def test_bbox_and_landmarks(self) -> None:
        first = self.entries[0]
        self.assertEqual(first.bbox, (57.0, 59.0, 187.0, 212.0))
        self.assertEqual(len(first.landmarks or ()), 10)

    def test_class_mapping_is_sorted(self) -> None:
        mapping = build_class_mapping(self.entries)
        self.assertEqual(mapping, {"alice": 0, "bob": 1, "carol": 2})
        self.assertEqual(list(mapping), sorted(mapping))

    def test_labels_already_match_the_mapping(self) -> None:
        mapping = build_class_mapping(self.entries)
        self.assertEqual(check_label_consistency(self.entries, mapping), [])

    def test_label_mismatch_is_detected(self) -> None:
        mapping = dict(build_class_mapping(self.entries))
        mapping["alice"] = 7
        mismatches = check_label_consistency(self.entries, mapping)
        self.assertTrue(mismatches)
        self.assertEqual(mismatches[0][1], 0)

    def test_three_column_rows_are_unannotated(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        root = Path(holder.name) / "thin"
        write_bundle(root, annotated_rows=False, identities=("alice", "bob"))
        entries = read_train_lst(root / "train.lst")
        self.assertEqual(len(entries), 6)
        self.assertEqual(annotated_entries(entries), [])
        self.assertIsNone(entries[0].bbox)

    def test_malformed_label_is_rejected(self) -> None:
        bad = self.root / "bad.lst"
        bad.write_text("0\tpath/x.jpg\tnot-a-number\n", encoding="utf-8")
        with self.assertRaises(LstError):
            read_train_lst(bad)

    def test_too_few_columns_is_rejected(self) -> None:
        bad = self.root / "short.lst"
        bad.write_text("0\tpath-only.jpg\n", encoding="utf-8")
        with self.assertRaises(LstError):
            read_train_lst(bad)

    def test_missing_listing_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            read_train_lst(self.root / "missing.lst")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class WebFaceDatasetTest(TempBundleMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._holder, self.root = self.make_bundle()
        self.dataset = self.open_dataset(self.root)

    def test_length_and_num_classes(self) -> None:
        self.assertEqual(len(self.dataset), 9)
        self.assertEqual(self.dataset.num_classes, 3)

    def test_item_contract(self) -> None:
        tensor, label = self.dataset[0]
        self.assertEqual(tensor.shape, (3, 112, 112))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(label, 0)
        self.assertGreaterEqual(float(tensor.min()), -1.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_label_follows_the_identity(self) -> None:
        labels = self.dataset.labels
        self.assertEqual(len(labels), 9)
        self.assertEqual(labels[:3], (0, 0, 0))
        self.assertEqual(labels[3:6], (1, 1, 1))

    def test_return_identity(self) -> None:
        dataset = self.open_dataset(self.root, return_identity=True)
        tensor, label, identity = dataset[4]
        self.assertEqual(identity, "bob")
        self.assertEqual(label, 1)
        self.assertEqual(tensor.shape, (3, 112, 112))

    def test_is_deterministic(self) -> None:
        first, _ = self.dataset[2]
        second, _ = self.dataset[2]
        self.assertTrue(torch.equal(first, second))

    def test_sample_record_metadata(self) -> None:
        meta = self.dataset.sample_record(0)
        self.assertEqual(meta["identity"], "alice")
        self.assertEqual(meta["label"], 0)
        self.assertEqual(meta["record_sequence"], 1)
        self.assertIn("source_path", meta)

    def test_negative_index_wraps(self) -> None:
        self.assertEqual(self.dataset[-1][1], 2)

    def test_wrong_image_size_is_rejected(self) -> None:
        root = self.extra_root("small")
        write_bundle(root, size=(64, 64), identities=("alice",))
        with self.assertRaises(ImageShapeError):
            self.open_dataset(root)[0]

    def test_allow_resize_permits_other_sizes(self) -> None:
        root = self.extra_root("small_ok")
        write_bundle(root, size=(64, 64), identities=("alice",))
        dataset = self.open_dataset(root, allow_resize=True)
        tensor, _ = dataset[0]
        self.assertEqual(tensor.shape, (3, 112, 112))

    def test_alignment_mismatch_is_rejected(self) -> None:
        root = self.extra_root("mismatch")
        write_bundle(root, identities=("alice", "bob"), extra_image_rows=4)
        with self.assertRaises(WebFaceAlignmentError):
            self.open_dataset(root)

    def test_extra_image_records_are_rejected(self) -> None:
        root = self.extra_root("extra")
        write_bundle(root, identities=("alice", "bob"), placeholders=False)
        rec = root / "train.rec"
        idx = root / "train.idx"
        blob = pack_record(jpeg_bytes((5, 6, 7)), 99)
        offset = rec.stat().st_size
        rec.write_bytes(rec.read_bytes() + blob)
        with idx.open("a", encoding="ascii") as handle:
            handle.write(f"99\t{offset}\n")
        with self.assertRaises(WebFaceAlignmentError):
            self.open_dataset(root)

    def test_missing_root_is_reported(self) -> None:
        with self.assertRaises(WebFaceAlignmentError):
            WebFaceRecordDataset(self.root / "does-not-exist")

    def test_missing_file_is_reported(self) -> None:
        root = self.extra_root("half")
        write_bundle(root)
        (root / "train.idx").unlink()
        with self.assertRaises(FileNotFoundError):
            self.open_dataset(root)


# ---------------------------------------------------------------------------
# Serialization (Windows spawn: one pickle per worker)
# ---------------------------------------------------------------------------
class WebFaceSerializationTest(TempBundleMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._holder, self.root = self.make_bundle()

    def test_dataset_pickle_drops_listing_objects(self) -> None:
        dataset = self.open_dataset(self.root)
        state = dataset.__getstate__()
        self.assertIsNone(state["_entries"])
        self.assertIsNone(state["_image_entries"])

        blob = pickle.dumps(dataset, protocol=pickle.HIGHEST_PROTOCOL)
        # The synthetic bundle is tiny; the point is that no LstEntry objects
        # are serialized (the same code path shrinks the real 123 MiB pickle).
        self.assertLess(len(blob), 512 * 1024)

        clone = pickle.loads(blob)
        self.addCleanup(clone.close)
        self.assertIsNone(clone._entries)
        self.assertIsNone(clone._image_entries)
        self.assertEqual(len(clone), len(dataset))
        self.assertEqual(clone.num_classes, dataset.num_classes)
        self.assertEqual(clone.labels, dataset.labels)
        for index in (0, 4, len(dataset) - 1):
            expected_tensor, expected_label = dataset[index]
            actual_tensor, actual_label = clone[index]
            self.assertEqual(actual_label, expected_label)
            self.assertTrue(torch.equal(actual_tensor, expected_tensor))

        # Metadata APIs rebuild lazily from train.lst on first use.
        self.assertEqual(
            [entry.identity for entry in clone.image_entries],
            [entry.identity for entry in dataset.image_entries],
        )
        self.assertEqual(clone.sample_record(0)["identity"], "alice")

    def test_return_identity_survives_pickling(self) -> None:
        dataset = self.open_dataset(self.root, return_identity=True)
        clone = pickle.loads(pickle.dumps(dataset))
        self.addCleanup(clone.close)
        for index in (0, 4, 8):
            self.assertEqual(clone[index][2], dataset[index][2])

    def test_reader_pickle_keeps_columns_not_index_objects(self) -> None:
        reader = self.open_reader(self.root)
        state = reader.__getstate__()
        self.assertIsNone(state["_entries"])
        self.assertIsNone(state["_handle"])

        clone = pickle.loads(pickle.dumps(reader))
        self.addCleanup(clone.close)
        self.assertIsNone(clone._entries)
        self.assertEqual(list(clone.keys), list(reader.keys))
        self.assertEqual(list(clone.offsets), list(reader.offsets))
        self.assertEqual(clone.entry(5), reader.entry(5))
        self.assertEqual(clone.read_image(0), reader.read_image(0))

    # -- listing fingerprint (M2) -----------------------------------------
    def _clone(self, **kwargs) -> tuple[WebFaceRecordDataset, WebFaceRecordDataset]:
        dataset = self.open_dataset(self.root, **kwargs)
        clone = pickle.loads(pickle.dumps(dataset))
        self.addCleanup(clone.close)
        return dataset, clone

    def test_lazy_listing_unchanged_rebuilds_full_metadata(self) -> None:
        dataset, clone = self._clone()
        self.assertIsNone(clone._entries)
        self.assertIsNone(clone._image_entries)
        self.assertEqual(clone._lst_sha256, dataset._lst_sha256)

        self.assertEqual(
            [
                (entry.line_no, entry.identity, entry.source_path, entry.label)
                for entry in clone.entries
            ],
            [
                (entry.line_no, entry.identity, entry.source_path, entry.label)
                for entry in dataset.entries
            ],
        )
        self.assertEqual(
            [
                (entry.line_no, entry.identity, entry.source_path, entry.label)
                for entry in clone.image_entries
            ],
            [
                (entry.line_no, entry.identity, entry.source_path, entry.label)
                for entry in dataset.image_entries
            ],
        )
        self.assertEqual(clone.sample_record(0), dataset.sample_record(0))

    def test_lazy_listing_rejects_modified_content_same_row_count(self) -> None:
        dataset, clone = self._clone()
        lst_path = self.root / "train.lst"
        text = lst_path.read_text(encoding="utf-8")
        self.assertIn("alice", text)
        # Same number of lines, different content: the SHA-256 must catch it.
        lst_path.write_text(text.replace("alice", "zoe"), encoding="utf-8")

        with self.assertRaises(WebFaceAlignmentError):
            _ = clone.image_entries
        with self.assertRaises(WebFaceAlignmentError):
            clone.sample_record(0)
        self.assertIsNone(clone._entries)
        self.assertIsNone(clone._image_entries)

    def test_lazy_listing_rejects_truncation(self) -> None:
        dataset, clone = self._clone()
        lst_path = self.root / "train.lst"
        lines = lst_path.read_text(encoding="utf-8").splitlines()
        lst_path.write_text(lines[0] + "\n", encoding="utf-8")

        with self.assertRaises(WebFaceAlignmentError):
            _ = clone.entries
        self.assertIsNone(clone._entries)
        self.assertIsNone(clone._image_entries)

    def test_getitem_does_not_touch_listing_metadata(self) -> None:
        dataset, clone = self._clone()
        self.assertIsNone(clone._entries)
        self.assertIsNone(clone._image_entries)
        expected_tensor, expected_label = dataset[0]

        with mock.patch(
            "data_pipeline.webface.file_sha256",
            side_effect=AssertionError("__getitem__ must not hash train.lst"),
        ), mock.patch(
            "data_pipeline.webface.read_train_lst",
            side_effect=AssertionError("__getitem__ must not parse train.lst"),
        ):
            tensor, label = clone[0]

        self.assertTrue(torch.equal(tensor, expected_tensor))
        self.assertEqual(label, expected_label)
        self.assertIsNone(clone._entries)
        self.assertIsNone(clone._image_entries)


# ---------------------------------------------------------------------------
# DataLoader + model integration
# ---------------------------------------------------------------------------
class DataLoaderIntegrationTest(TempBundleMixin, unittest.TestCase):
    def test_batch_feeds_the_model(self) -> None:
        from models import FaceRecognitionModel

        holder, root = self.make_bundle()
        dataset = self.open_dataset(root)

        loader = build_dataloader(dataset, batch_size=4, shuffle=False, num_workers=0)
        images, labels = next(iter(loader))

        self.assertEqual(images.shape, (4, 3, 112, 112))
        self.assertEqual(labels.dtype, torch.int64)

        model = FaceRecognitionModel(num_classes=dataset.num_classes)
        logits = model(images, labels)
        self.assertEqual(logits.shape, (4, dataset.num_classes))

        with torch.no_grad():
            embeddings = model.extract_features(images, normalize=True)
        self.assertEqual(embeddings.shape, (4, 512))
        self.assertTrue(
            torch.allclose(embeddings.norm(dim=1), torch.ones(4), atol=1e-5)
        )

    def test_dataloader_workers_can_reopen_the_record_file(self) -> None:
        holder, root = self.make_bundle()
        dataset = self.open_dataset(root)
        loader = build_dataloader(dataset, batch_size=3, shuffle=False, num_workers=2)
        total = 0
        for images, _labels in loader:
            total += images.shape[0]
            self.assertEqual(images.shape[1:], (3, 112, 112))
        self.assertEqual(total, 9)


# ---------------------------------------------------------------------------
# verification .bin
# ---------------------------------------------------------------------------
class VerificationBinTest(TempBundleMixin, unittest.TestCase):
    def setUp(self) -> None:
        self._holder = tempfile.TemporaryDirectory()
        self.addCleanup(self._holder.cleanup)
        self.root = Path(self._holder.name)

    def test_bytes_storage(self) -> None:
        path = self.root / "lfw.bin"
        write_verification_bin(path, pairs=(True, False, True))
        loaded = load_verification_set(path)
        self.assertEqual(loaded.num_pairs, 3)
        self.assertEqual(loaded.num_images, 6)
        self.assertEqual(loaded.pairs()[0], (0, 1, True))
        self.assertEqual(loaded.pairs()[1], (2, 3, False))
        self.assertEqual(loaded.face(0).size, (112, 112))

    def test_array_storage(self) -> None:
        path = self.root / "agedb_30.bin"
        write_verification_bin(path, storage="array", pairs=(True, True))
        loaded = load_verification_set(path)
        self.assertEqual(loaded.num_images, 4)
        self.assertEqual(loaded.face(3).mode, "RGB")

    def test_raw_rgb_ndarray_is_rejected(self) -> None:
        import numpy as np

        raw = np.zeros((112, 112, 3), dtype=np.uint8)
        with self.assertRaises(VerificationError):
            decode_face(raw)

    def test_pair_dataset_contract(self) -> None:
        path = self.root / "lfw.bin"
        write_verification_bin(path, pairs=(True, False))
        dataset = VerificationPairDataset(path)
        left, right, same = dataset[0]
        self.assertEqual(len(dataset), 2)
        self.assertEqual(left.shape, (3, 112, 112))
        self.assertEqual(right.shape, (3, 112, 112))
        self.assertEqual(left.dtype, torch.float32)
        self.assertEqual(same, 1)
        self.assertEqual(dataset[1][2], 0)
        self.assertEqual(dataset.labels, (1, 0))

    def test_image_count_must_be_twice_the_pairs(self) -> None:
        path = self.root / "broken.bin"
        with path.open("wb") as handle:
            pickle.dump(([b"\xff\xd8\xff\xd9"], [True]), handle)
        with self.assertRaises(VerificationError):
            load_verification_set(path)

    def test_unpicklable_payload_is_rejected(self) -> None:
        path = self.root / "garbage.bin"
        path.write_bytes(b"not a pickle at all")
        with self.assertRaises(VerificationError):
            load_verification_set(path)

    def test_missing_file_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_verification_set(self.root / "absent.bin")

    def test_other_sizes_are_resized(self) -> None:
        path = self.root / "lfw.bin"
        write_verification_bin(path, pairs=(True,), size=(64, 64))
        dataset = VerificationPairDataset(path)
        left, right, _same = dataset[0]
        self.assertEqual(left.shape, (3, 112, 112))
        self.assertEqual(right.shape, (3, 112, 112))


# ---------------------------------------------------------------------------
# integrity reports
# ---------------------------------------------------------------------------
class IntegrityReportTest(TempBundleMixin, unittest.TestCase):
    def test_record_bundle_report(self) -> None:
        holder, root = self.make_bundle()
        report = inspect_record_bundle(root, sample=8, scan="boundary")
        self.assertEqual(report.index_entries, 12)
        self.assertEqual(report.lst_rows, 9)
        self.assertEqual(report.lst_annotated_rows, 9)
        self.assertEqual(report.identities, 3)
        self.assertEqual(report.image_records, 9)
        self.assertEqual(report.placeholder_records, 3)
        self.assertTrue(report.alignment_ok)
        self.assertTrue(report.labels_match_mapping)
        self.assertEqual(report.decode_ok, 8)
        self.assertEqual(report.decode_failed, 0)
        self.assertEqual(report.decode_rate_pct, 100.0)
        self.assertEqual(report.image_sizes, {"112x112": 8})
        self.assertEqual(report.problems, ())

    def test_report_flags_a_mismatch(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        root = Path(holder.name) / "mismatch"
        write_bundle(root, identities=("alice", "bob"), extra_image_rows=5)
        report = inspect_record_bundle(root, sample=4, scan="boundary")
        self.assertFalse(report.alignment_ok)
        self.assertTrue(report.problems)

    def test_sample_scan_flags_fewer_records_than_listing(self) -> None:
        holder, root = self.make_bundle(
            identities=("alice", "bob"), extra_image_rows=4
        )
        report = inspect_record_bundle(root, sample=4, scan="sample")

        self.assertFalse(report.alignment_ok)
        self.assertTrue(
            any("RecordIO index has" in problem for problem in report.problems),
            report.problems,
        )

    def test_sample_scan_is_clean_and_checks_sequences(self) -> None:
        holder, root = self.make_bundle()
        report = inspect_record_bundle(root, sample=4, scan="sample")

        self.assertTrue(report.alignment_ok)
        self.assertEqual(report.sequence_mismatches, 0)
        self.assertGreater(report.sequence_checked, 0)
        self.assertEqual(report.problems, ())

    def test_sequence_mismatch_is_reported(self) -> None:
        holder, root = self.make_bundle()
        rec = root / "train.rec"
        blob = bytearray(rec.read_bytes())
        # sequence lives at offset 16 of the 32-byte header of record 0
        struct.pack_into("<I", blob, 16, 999)
        rec.write_bytes(bytes(blob))

        for scan in ("sample", "boundary"):
            with self.subTest(scan=scan):
                report = inspect_record_bundle(root, sample=4, scan=scan)
                self.assertGreaterEqual(report.sequence_mismatches, 1)
                self.assertTrue(
                    any("sequence" in problem for problem in report.problems),
                    report.problems,
                )

    def test_empty_annotated_listing_is_invalid(self) -> None:
        holder, root = self.make_bundle(annotated_rows=False)

        for scan in ("sample", "boundary"):
            with self.subTest(scan=scan):
                report = inspect_record_bundle(root, sample=4, scan=scan)
                self.assertFalse(report.alignment_ok)
                self.assertTrue(
                    any(
                        "no annotated image rows" in problem
                        for problem in report.problems
                    ),
                    report.problems,
                )

    def test_empty_train_lst_is_invalid(self) -> None:
        holder, root = self.make_bundle()
        (root / "train.lst").write_text("", encoding="utf-8")

        for scan in ("sample", "boundary"):
            with self.subTest(scan=scan):
                report = inspect_record_bundle(root, sample=4, scan=scan)
                self.assertFalse(report.alignment_ok)
                self.assertTrue(
                    any("listing is empty" in problem for problem in report.problems),
                    report.problems,
                )

    def test_verification_reports(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        root = Path(holder.name)
        for name in ("lfw.bin", "agedb_30.bin"):
            write_verification_bin(root / name, pairs=(True, False))
        write_verification_bin(root / "cfp_fp.bin", pairs=(True,), size=(64, 64))

        reports = inspect_verification_bins(root, sample=8)
        by_name = {report.name: report for report in reports}

        self.assertEqual(len(reports), 6)
        self.assertEqual(by_name["lfw.bin"].images, 4)
        self.assertEqual(by_name["lfw.bin"].pairs, 2)
        self.assertEqual(by_name["lfw.bin"].decode_rate_pct, 100.0)
        self.assertEqual(by_name["lfw.bin"].problems, ())
        self.assertTrue(by_name["cfp_fp.bin"].problems)
        self.assertEqual(
            by_name["cplfw.bin"].problems,
            (f"file not found: {root / 'cplfw.bin'}",),
        )


if __name__ == "__main__":
    unittest.main()
