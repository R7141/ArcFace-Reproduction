"""Unit tests for the CASIA-WebFace data pipeline (stage 3.1).

All images are synthetic and generated in a temporary directory; no real
dataset is downloaded or read.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from data_pipeline import (
    CasiaWebFaceDataset,
    DatasetScanError,
    ImageLoadError,
    ManifestError,
    MappingConflictError,
    Record,
    build_class_to_idx,
    build_dataloader,
    build_manifest,
    check_sample_images,
    file_sha256,
    format_failures,
    format_sample_summary,
    load_class_to_idx,
    read_manifest,
    safe_join,
    sample_records,
    split_by_image,
    summarize_records,
    validate_manifest,
    write_class_to_idx,
    write_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
INSPECT_SCRIPT = REPO_ROOT / "scripts" / "inspect_casia_manifest.py"


def _run_inspect_cli(*args: str) -> subprocess.CompletedProcess:
    """Run the inspection CLI in a subprocess with UTF-8 pipes."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(INSPECT_SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(REPO_ROOT),
        env=env,
        timeout=120,
    )

IDENTITIES = ("alice", "bob", "carol")


def _write_image(
    path: Path,
    color=(255, 0, 0),
    size: tuple[int, int] = (160, 160),
    mode: str = "RGB",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color).save(path)


def _make_dir_link(link: Path, target: Path) -> bool:
    """Create a directory symlink, falling back to a Windows junction."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        import subprocess

        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
        )
        return result.returncode == 0
    return False


class DataPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "raw"
        self.out = Path(self._tmp.name) / "manifests"

        # 3 identities x 2 images = 6 images
        for index, identity in enumerate(IDENTITIES):
            for image_index in range(2):
                _write_image(
                    self.root / identity / f"{image_index}.png",
                    color=(index * 60, image_index * 80, 30),
                )

    # --- building ---------------------------------------------------------
    def test_build_manifest_and_mapping(self) -> None:
        result = build_manifest(self.root, self.out)

        mapping = load_class_to_idx(result.class_to_idx_path)
        self.assertEqual(list(mapping), list(IDENTITIES))
        self.assertEqual(list(mapping.values()), [0, 1, 2])

        records = read_manifest(result.train_manifest_path)
        self.assertEqual(len(records), 6)
        self.assertEqual({r.identity for r in records}, set(IDENTITIES))
        for record in records:
            self.assertEqual(mapping[record.identity], record.label)
            self.assertFalse(Path(record.relative_path).is_absolute())
            self.assertTrue((self.root / record.relative_path).is_file())

        self.assertEqual(result.stats["identities"], 3)
        self.assertEqual(result.stats["images"], 6)
        self.assertEqual(result.stats["corrupt_images"], 0)
        self.assertTrue(result.inventory_path.is_file())

    def test_mapping_is_deterministic(self) -> None:
        first = build_manifest(self.root, self.out)
        second = build_manifest(self.root, Path(self._tmp.name) / "manifests2")

        self.assertEqual(
            first.class_to_idx_path.read_bytes(), second.class_to_idx_path.read_bytes()
        )
        self.assertEqual(
            first.train_manifest_path.read_bytes(),
            second.train_manifest_path.read_bytes(),
        )

    def test_class_to_idx_is_sorted_and_contiguous(self) -> None:
        mapping = build_class_to_idx(["zoe", "alice", "bob", "alice"])
        self.assertEqual(list(mapping), ["alice", "bob", "zoe"])
        self.assertEqual(list(mapping.values()), [0, 1, 2])

    def test_corrupt_image_is_audited_and_excluded(self) -> None:
        bad = self.root / "alice" / "bad.jpg"
        bad.write_bytes(b"this is not an image")

        result = build_manifest(self.root, self.out)

        records = read_manifest(result.train_manifest_path)
        self.assertNotIn("alice/bad.jpg", {r.relative_path for r in records})
        self.assertEqual(result.stats["corrupt_images"], 1)

        self.assertIsNotNone(result.corrupt_path)
        corrupt_text = result.corrupt_path.read_text(encoding="utf-8")
        self.assertIn("alice/bad.jpg", corrupt_text)
        self.assertIn("path,error", corrupt_text)

    def test_empty_dataset_raises(self) -> None:
        empty = Path(self._tmp.name) / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(DatasetScanError, "no identity"):
            build_manifest(empty, self.out)

        no_images = Path(self._tmp.name) / "no_images"
        (no_images / "alice").mkdir(parents=True)
        with self.assertRaisesRegex(DatasetScanError, "no decodable images"):
            build_manifest(no_images, self.out)

    # --- validation -------------------------------------------------------
    def test_validate_detects_missing_file(self) -> None:
        result = build_manifest(self.root, self.out)
        records = read_manifest(result.train_manifest_path)
        (self.root / records[0].relative_path).unlink()

        with self.assertRaisesRegex(ManifestError, "missing"):
            validate_manifest(
                result.train_manifest_path,
                self.root,
                load_class_to_idx(result.class_to_idx_path),
            )

    def test_validate_detects_wrong_header(self) -> None:
        bad = self.out / "bad.csv"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text("file,identity,label\na/0.png,alice,0\n", encoding="utf-8")
        with self.assertRaisesRegex(ManifestError, "expected header"):
            read_manifest(bad)

    def test_validate_detects_label_mismatch(self) -> None:
        result = build_manifest(self.root, self.out)
        mapping = load_class_to_idx(result.class_to_idx_path)
        wrong = {key: (value + 1) % len(mapping) for key, value in mapping.items()}

        with self.assertRaisesRegex(ManifestError, "expected"):
            validate_manifest(result.train_manifest_path, self.root, wrong)

    def test_manifest_rejects_absolute_path(self) -> None:
        manifest = self.out / "abs.csv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            "path,identity,label\nC:/data/alice.png,alice,0\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(ManifestError, "absolute path|drive|UNC"):
            read_manifest(manifest)

    def test_class_to_idx_rejects_non_contiguous_labels(self) -> None:
        path = self.out / "bad_mapping.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"a": 0, "b": 2}), encoding="utf-8")
        with self.assertRaisesRegex(ManifestError, "contiguous"):
            load_class_to_idx(path)

    def test_write_class_to_idx_validates(self) -> None:
        with self.assertRaisesRegex(ManifestError, "contiguous"):
            write_class_to_idx(self.out / "x.json", {"a": 0, "b": 2})

    # --- split ------------------------------------------------------------
    def test_split_by_image_keeps_train_sample_and_no_overlap(self) -> None:
        result = build_manifest(self.root, self.out)
        records = read_manifest(result.train_manifest_path)

        train, val = split_by_image(records, val_ratio=0.5, seed=7)
        self.assertTrue(val)
        self.assertFalse(
            {r.relative_path for r in train} & {r.relative_path for r in val}
        )
        train_identities = {r.identity for r in train}
        self.assertEqual(train_identities, set(IDENTITIES))

        train2, val2 = split_by_image(records, val_ratio=0.5, seed=7)
        self.assertEqual([r.relative_path for r in train], [r.relative_path for r in train2])
        self.assertEqual([r.relative_path for r in val], [r.relative_path for r in val2])

    # --- dataset / preprocessing -----------------------------------------
    def test_dataset_preprocessing_contract(self) -> None:
        root = Path(self._tmp.name) / "single"
        _write_image(root / "white" / "w.png", color=(255, 255, 255))
        result = build_manifest(root, Path(self._tmp.name) / "single_manifests")

        dataset = CasiaWebFaceDataset(root, result.train_manifest_path)
        image, label = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 112, 112))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(label, 0)
        self.assertTrue(torch.allclose(image, torch.ones_like(image), atol=1e-5))

    def test_dataset_converts_grayscale_to_rgb(self) -> None:
        root = Path(self._tmp.name) / "gray"
        _write_image(root / "alice" / "g.png", color=128, mode="L")
        result = build_manifest(root, Path(self._tmp.name) / "gray_manifests")

        dataset = CasiaWebFaceDataset(root, result.train_manifest_path)
        image, _ = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 112, 112))
        self.assertTrue(torch.allclose(image[0], image[1], atol=0))
        self.assertTrue(torch.allclose(image[1], image[2], atol=0))
        expected = (128 / 255.0 - 0.5) / 0.5
        self.assertAlmostEqual(image[0].mean().item(), expected, places=4)

    def test_dataloader_batch(self) -> None:
        result = build_manifest(self.root, self.out)
        dataset = CasiaWebFaceDataset(self.root, result.train_manifest_path)
        loader = build_dataloader(dataset, batch_size=2, shuffle=False, num_workers=0)

        images, labels = next(iter(loader))
        self.assertEqual(tuple(images.shape), (2, 3, 112, 112))
        self.assertEqual(tuple(labels.shape), (2,))
        self.assertEqual(labels.dtype, torch.long)
        self.assertTrue(torch.isfinite(images).all().item())

    def test_dataset_reports_corrupt_file_with_path(self) -> None:
        root = Path(self._tmp.name) / "broken"
        (root / "alice").mkdir(parents=True)
        (root / "alice" / "bad.jpg").write_bytes(b"not an image")
        manifest = Path(self._tmp.name) / "broken.csv"
        write_manifest(manifest, [Record("alice/bad.jpg", "alice", 0)])

        dataset = CasiaWebFaceDataset(root, manifest)
        with self.assertRaisesRegex(ImageLoadError, "bad.jpg"):
            _ = dataset[0]

    def test_build_dataloader_rejects_bad_arguments(self) -> None:
        result = build_manifest(self.root, self.out)
        dataset = CasiaWebFaceDataset(self.root, result.train_manifest_path)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            build_dataloader(dataset, batch_size=0)
        with self.assertRaisesRegex(ValueError, "num_workers"):
            build_dataloader(dataset, num_workers=-1)

    # --- path security ----------------------------------------------------
    def test_manifest_path_security(self) -> None:
        cases = [
            "../outside.jpg",
            "..\\outside.jpg",
            "C:/outside.jpg",
            "C:\\outside.jpg",
            "C:foo.jpg",
            "/outside.jpg",
            "//server/share/x.jpg",
            "\\\\server\\share\\x.jpg",
        ]
        for index, value in enumerate(cases):
            with self.subTest(value=value):
                manifest = self.out / f"security_{index}.csv"
                manifest.parent.mkdir(parents=True, exist_ok=True)
                manifest.write_text(
                    f"path,identity,label\n{value},alice,0\n", encoding="utf-8"
                )
                with self.assertRaisesRegex(
                    ManifestError,
                    "not allowed|backslashes|traversal|absolute",
                ):
                    read_manifest(manifest)

    def test_manifest_accepts_normal_relative_path(self) -> None:
        manifest = self.out / "normal.csv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            "path,identity,label\nalice/001.jpg,alice,0\n", encoding="utf-8"
        )
        records = read_manifest(manifest)
        self.assertEqual(records[0].relative_path, "alice/001.jpg")

    def test_safe_join_rejects_symlink_escape(self) -> None:
        outside = Path(self._tmp.name) / "outside"
        outside.mkdir()
        _write_image(outside / "x.png")

        link = self.root / "alice" / "linkdir"
        if not _make_dir_link(link, outside):
            self.skipTest("symlink/junction not supported here")

        with self.assertRaisesRegex(ManifestError, "escapes dataset root"):
            safe_join(self.root, "alice/linkdir/x.png")

    def test_safe_join_rejects_nul_byte(self) -> None:
        with self.assertRaisesRegex(ManifestError, "NUL"):
            safe_join(self.root, "alice/\x00.png")

    # --- class mapping freeze --------------------------------------------
    def test_class_mapping_is_frozen_after_creation(self) -> None:
        result = build_manifest(self.root, self.out)
        original = result.class_to_idx_path.read_bytes()
        original_sha = file_sha256(result.class_to_idx_path)

        # 1) identical rebuild is allowed and does not rewrite the file
        build_manifest(self.root, self.out)
        self.assertEqual(result.class_to_idx_path.read_bytes(), original)
        self.assertEqual(file_sha256(result.class_to_idx_path), original_sha)

        # 2) adding an identity must be refused
        _write_image(self.root / "dave" / "000.png")
        with self.assertRaisesRegex(MappingConflictError, "Refusing to overwrite"):
            build_manifest(self.root, self.out)
        self.assertEqual(result.class_to_idx_path.read_bytes(), original)
        self.assertEqual(file_sha256(result.class_to_idx_path), original_sha)

        # 3) removing identities must be refused too
        shutil.rmtree(self.root / "dave")
        shutil.rmtree(self.root / "carol")
        with self.assertRaisesRegex(MappingConflictError, "Refusing to overwrite"):
            build_manifest(self.root, self.out)
        self.assertEqual(result.class_to_idx_path.read_bytes(), original)
        self.assertEqual(file_sha256(result.class_to_idx_path), original_sha)

    def test_invalid_val_image_ratio_leaves_no_artifacts(self) -> None:
        invalid = [
            (-0.1, ValueError),
            (1.0, ValueError),
            (1.5, ValueError),
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            ("0.5", TypeError),
            (None, TypeError),
            (True, TypeError),
        ]
        for value, expected in invalid:
            with self.subTest(value=value):
                with self.assertRaises(expected):
                    build_manifest(self.root, self.out, val_image_ratio=value)
                self.assertFalse(
                    self.out.exists(),
                    "invalid val_image_ratio must not create any output",
                )

    # --- identity directory statistics -----------------------------------
    def test_identity_dir_statistics_are_disjoint(self) -> None:
        root = Path(self._tmp.name) / "stats"
        _write_image(root / "alice" / "a.png")
        (root / "alice" / "readme.txt").write_text("mixed", encoding="utf-8")
        (root / "empty").mkdir(parents=True)
        (root / "corrupt_only").mkdir(parents=True)
        (root / "corrupt_only" / "bad.jpg").write_bytes(b"not an image")
        (root / "non_image").mkdir(parents=True)
        (root / "non_image" / "notes.txt").write_text("hello", encoding="utf-8")
        (root / "nested" / "sub").mkdir(parents=True)

        result = build_manifest(root, Path(self._tmp.name) / "stats_manifests")
        inventory = json.loads(result.inventory_path.read_text(encoding="utf-8"))
        dirs = inventory["identity_dirs"]

        self.assertEqual(dirs["total"], 5)
        self.assertEqual(dirs["normal"], 1)
        self.assertEqual(dirs["empty"], 1)
        self.assertEqual(dirs["corrupt_only"], 1)
        self.assertEqual(dirs["non_image_only"], 2)
        self.assertEqual(inventory["ignored_files"], 2)

        mapping = load_class_to_idx(result.class_to_idx_path)
        self.assertEqual(list(mapping), ["alice"])

    # --- stale outputs ----------------------------------------------------
    def test_stale_val_and_corrupt_files_are_removed(self) -> None:
        bad = self.root / "alice" / "bad.jpg"
        bad.write_bytes(b"not an image")

        first = build_manifest(self.root, self.out, val_image_ratio=0.5)
        self.assertIsNotNone(first.val_manifest_path)
        self.assertIsNotNone(first.corrupt_path)
        self.assertTrue((self.out / "casia_val.csv").is_file())
        self.assertTrue((self.out / "corrupt_files.csv").is_file())

        bad.unlink()
        second = build_manifest(self.root, self.out, val_image_ratio=0.0)
        self.assertIsNone(second.val_manifest_path)
        self.assertIsNone(second.corrupt_path)
        self.assertFalse((self.out / "casia_val.csv").exists())
        self.assertFalse((self.out / "corrupt_files.csv").exists())

    # --- inspection -------------------------------------------------------
    def test_sample_records_is_reproducible(self) -> None:
        result = build_manifest(self.root, self.out)
        records = read_manifest(result.train_manifest_path)

        first = sample_records(records, limit=3, seed=42)
        second = sample_records(records, limit=3, seed=42)
        self.assertEqual(
            [r.relative_path for r in first], [r.relative_path for r in second]
        )
        self.assertEqual(len(first), 3)
        self.assertEqual([r.relative_path for r in first], sorted(
            r.relative_path for r in first
        ))
        self.assertEqual(sample_records(records, limit=0), ())

    def test_check_sample_images_passes_and_reports_failures(self) -> None:
        result = build_manifest(self.root, self.out)
        records = read_manifest(result.train_manifest_path)

        check = check_sample_images(self.root, records[:3])
        self.assertEqual(check.failures, ())
        self.assertEqual(check.checked, 3)
        self.assertGreaterEqual(check.min_value, -1.0 - 1e-5)
        self.assertLessEqual(check.max_value, 1.0 + 1e-5)

        broken = check_sample_images(
            self.root, [Record("alice/missing.png", "alice", 0)]
        )
        self.assertEqual(len(broken.failures), 1)
        self.assertIn("alice/missing.png", broken.failures[0][0])

    def test_all_sample_failures_are_reported_without_crash(self) -> None:
        root = Path(self._tmp.name) / "missing_root"
        root.mkdir()
        records = [
            Record("alice/missing1.png", "alice", 0),
            Record("alice/missing2.png", "alice", 0),
        ]
        check = check_sample_images(root, records)

        self.assertEqual(len(check.failures), 2)
        self.assertIsNone(check.min_value)
        self.assertIsNone(check.max_value)

        summary = format_sample_summary(check)
        self.assertIn("0/2 ok", summary)
        self.assertIn("N/A", summary)

        lines = format_failures(check)
        self.assertEqual(len(lines), 2)
        self.assertTrue(all("missing" in line for line in lines))

    def test_inspect_cli_reports_all_failures_without_traceback(self) -> None:
        root = Path(self._tmp.name) / "cli_root"
        root.mkdir()
        manifest = Path(self._tmp.name) / "cli_missing.csv"
        manifest.write_text(
            "path,identity,label\nalice/missing.png,alice,0\n", encoding="utf-8"
        )

        proc = _run_inspect_cli(
            "--root",
            str(root),
            "--manifest",
            str(manifest),
            "--no-check-files",
            "--limit",
            "1",
        )

        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn("failed images", proc.stderr)
        self.assertIn("alice/missing.png", proc.stderr)
        self.assertIn("N/A", proc.stdout)

    def test_inspect_cli_limit_zero_is_allowed(self) -> None:
        result = build_manifest(self.root, self.out)
        proc = _run_inspect_cli(
            "--root",
            str(self.root),
            "--manifest",
            str(result.train_manifest_path),
            "--limit",
            "0",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("sample   :", proc.stdout)

    def test_inspect_cli_rejects_negative_limit(self) -> None:
        proc = _run_inspect_cli(
            "--root", ".", "--manifest", "missing.csv", "--limit", "-1"
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn(">= 0", proc.stderr)

    def test_summary_median_uses_statistics(self) -> None:
        records = []
        for identity, count in zip(("a", "b", "c", "d"), (1, 2, 3, 100)):
            for index in range(count):
                records.append(Record(f"{identity}/{index}.png", identity, 0))
        summary = summarize_records(records)
        self.assertEqual(summary["per_class"]["median"], 2.5)

    # --- dataloader drop_last --------------------------------------------
    def test_dataloader_drop_last_is_explicit(self) -> None:
        result = build_manifest(self.root, self.out)
        dataset = CasiaWebFaceDataset(self.root, result.train_manifest_path)
        self.assertEqual(len(dataset), 6)

        keep_all = build_dataloader(dataset, batch_size=4, shuffle=False)
        drop_tail = build_dataloader(
            dataset, batch_size=4, shuffle=False, drop_last=True
        )
        self.assertFalse(keep_all.drop_last)
        self.assertTrue(drop_tail.drop_last)
        self.assertEqual(len(keep_all), 2)
        self.assertEqual(len(drop_tail), 1)

        with self.assertRaisesRegex(TypeError, "drop_last"):
            build_dataloader(dataset, drop_last=1)


if __name__ == "__main__":
    unittest.main()
