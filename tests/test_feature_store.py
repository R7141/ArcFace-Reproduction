"""Unit tests for the SQLite face feature store (Stage C3)."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from feature_store import (
    FeatureNotFoundError,
    FeatureStoreError,
    IdentityNotFoundError,
    InvalidEmbeddingError,
    SQLiteFeatureStore,
    UnsupportedSchemaVersionError,
)

SHA = "a" * 64


def _normalized(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=512).astype(np.float32)
    return vector / np.linalg.norm(vector)


class FeatureStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._holder = tempfile.TemporaryDirectory()
        self.path = Path(self._holder.name) / "features.db"
        self.store = SQLiteFeatureStore(self.path)

    def tearDown(self) -> None:
        self.store.close()
        self._holder.cleanup()

    # ------------------------------------------------------------------
    # schema / lifecycle
    # ------------------------------------------------------------------
    def test_creates_schema_and_version(self) -> None:
        self.assertEqual(self.store.schema_version, 1)
        tables = {
            row[0]
            for row in self.store._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        self.assertIn("identities", tables)
        self.assertIn("face_features", tables)

    def test_context_manager_closes(self) -> None:
        with SQLiteFeatureStore(Path(self._holder.name) / "ctx.db") as store:
            store.create_identity("ctx")
        self.assertTrue(store.closed)

    def test_closed_store_rejects_operations(self) -> None:
        self.store.close()
        with self.assertRaises(FeatureStoreError):
            self.store.list_identities()

    def test_invalid_path_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SQLiteFeatureStore(123)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SQLiteFeatureStore("   ")

    def test_unsupported_schema_version_rejected(self) -> None:
        path = Path(self._holder.name) / "future.db"
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA user_version = 999")
        connection.close()
        with self.assertRaises(UnsupportedSchemaVersionError):
            SQLiteFeatureStore(path)

    def test_unversioned_existing_database_rejected(self) -> None:
        path = Path(self._holder.name) / "legacy.db"
        connection = sqlite3.connect(path)
        connection.execute("CREATE TABLE legacy (id INTEGER)")
        connection.commit()
        connection.close()
        with self.assertRaises(UnsupportedSchemaVersionError):
            SQLiteFeatureStore(path)

    def test_two_connections_see_committed_data(self) -> None:
        second = SQLiteFeatureStore(self.path)
        try:
            identity_id = self.store.create_identity("shared")
            self.assertEqual(second.get_identity(identity_id).name, "shared")
        finally:
            second.close()

    # ------------------------------------------------------------------
    # identities
    # ------------------------------------------------------------------
    def test_identity_crud(self) -> None:
        identity_id = self.store.create_identity("  张三  ")
        identity = self.store.get_identity(identity_id)
        self.assertEqual(identity.name, "张三")
        self.assertEqual(identity.identity_id, identity_id)
        self.assertTrue(identity.created_at.endswith("Z"))
        self.assertEqual([item.identity_id for item in self.store.list_identities()], [identity_id])

    def test_empty_identity_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.create_identity("   ")
        with self.assertRaises(TypeError):
            self.store.create_identity(None)  # type: ignore[arg-type]

    def test_duplicate_identity_names_allowed(self) -> None:
        first = self.store.create_identity("同名")
        second = self.store.create_identity("同名")
        self.assertNotEqual(first, second)
        self.assertEqual(len(self.store.list_identities()), 2)

    def test_missing_identity_raises(self) -> None:
        with self.assertRaises(IdentityNotFoundError):
            self.store.get_identity("missing")

    # ------------------------------------------------------------------
    # features
    # ------------------------------------------------------------------
    def test_add_and_get_feature_roundtrip(self) -> None:
        identity_id = self.store.create_identity("alice")
        vector = _normalized()
        feature_id = self.store.add_feature(
            identity_id,
            vector,
            checkpoint_sha256=SHA.upper(),
            extractor_version="c3-v1",
            source_label="photo_01.jpg",
        )
        feature = self.store.get_feature(feature_id)
        self.assertEqual(feature.feature_id, feature_id)
        self.assertEqual(feature.identity_id, identity_id)
        self.assertEqual(feature.embedding.shape, (512,))
        self.assertEqual(feature.embedding.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(feature.embedding)), 1.0, places=5)
        np.testing.assert_allclose(feature.embedding, vector, atol=1e-6)
        self.assertEqual(feature.checkpoint_sha256, SHA)
        self.assertEqual(feature.checkpoint_format_version, 2)
        self.assertEqual(feature.extractor_version, "c3-v1")
        self.assertEqual(feature.source_label, "photo_01.jpg")
        self.assertEqual(feature.embedding_dim, 512)
        self.assertEqual(feature.normalization, "l2")

    def test_list_features(self) -> None:
        identity_id = self.store.create_identity("bob")
        ids = [
            self.store.add_feature(
                identity_id,
                _normalized(seed),
                checkpoint_sha256=SHA,
                extractor_version="c3-v1",
            )
            for seed in range(3)
        ]
        features = self.store.list_features(identity_id)
        self.assertEqual(len(features), 3)
        self.assertEqual({item.feature_id for item in features}, set(ids))

    def test_persistence_after_reopen(self) -> None:
        identity_id = self.store.create_identity("persist")
        feature_id = self.store.add_feature(
            identity_id,
            _normalized(),
            checkpoint_sha256=SHA,
            extractor_version="c3-v1",
        )
        self.store.close()

        reopened = SQLiteFeatureStore(self.path)
        try:
            self.assertEqual(reopened.get_identity(identity_id).name, "persist")
            feature = reopened.get_feature(feature_id)
            self.assertEqual(feature.embedding.shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(feature.embedding)), 1.0, places=5)
        finally:
            reopened.close()
        self.store = SQLiteFeatureStore(self.path)

    def test_readback_is_independent_copy(self) -> None:
        identity_id = self.store.create_identity("copy")
        feature_id = self.store.add_feature(
            identity_id, _normalized(), checkpoint_sha256=SHA, extractor_version="c3-v1"
        )
        feature = self.store.get_feature(feature_id)
        feature.embedding[:] = 0.0
        again = self.store.get_feature(feature_id)
        self.assertAlmostEqual(float(np.linalg.norm(again.embedding)), 1.0, places=5)

    def test_delete_feature(self) -> None:
        identity_id = self.store.create_identity("delete")
        feature_id = self.store.add_feature(
            identity_id, _normalized(), checkpoint_sha256=SHA, extractor_version="c3-v1"
        )
        self.store.delete_feature(feature_id)
        with self.assertRaises(FeatureNotFoundError):
            self.store.get_feature(feature_id)
        self.assertEqual(self.store.list_features(identity_id), [])
        with self.assertRaises(FeatureNotFoundError):
            self.store.delete_feature(feature_id)

    def test_delete_identity_cascades_features(self) -> None:
        identity_id = self.store.create_identity("cascade")
        feature_ids = [
            self.store.add_feature(
                identity_id, _normalized(seed), checkpoint_sha256=SHA, extractor_version="c3-v1"
            )
            for seed in range(2)
        ]
        self.store.delete_identity(identity_id)
        with self.assertRaises(IdentityNotFoundError):
            self.store.get_identity(identity_id)
        for feature_id in feature_ids:
            with self.assertRaises(FeatureNotFoundError):
                self.store.get_feature(feature_id)
        with self.assertRaises(IdentityNotFoundError):
            self.store.delete_identity(identity_id)

    def test_missing_identity_for_feature_rejected(self) -> None:
        with self.assertRaises(IdentityNotFoundError):
            self.store.add_feature(
                "missing", _normalized(), checkpoint_sha256=SHA, extractor_version="c3-v1"
            )

    def test_rollback_on_insert_failure(self) -> None:
        identity_id = self.store.create_identity("rollback")
        self.store._conn.execute(
            "CREATE TRIGGER boom BEFORE INSERT ON face_features "
            "BEGIN SELECT RAISE(ABORT, 'boom'); END"
        )
        self.store._conn.commit()
        with self.assertRaises(FeatureStoreError):
            self.store.add_feature(
                identity_id, _normalized(), checkpoint_sha256=SHA, extractor_version="c3-v1"
            )
        self.assertEqual(self.store.list_features(identity_id), [])
        remaining = self.store._conn.execute(
            "SELECT COUNT(*) FROM face_features"
        ).fetchone()[0]
        self.assertEqual(remaining, 0)

    # ------------------------------------------------------------------
    # embedding / metadata validation
    # ------------------------------------------------------------------
    def test_wrong_dimension_rejected(self) -> None:
        identity_id = self.store.create_identity("dim")
        with self.assertRaises(InvalidEmbeddingError):
            self.store.add_feature(
                identity_id,
                np.ones(511, dtype=np.float32),
                checkpoint_sha256=SHA,
                extractor_version="c3-v1",
            )

    def test_nan_and_inf_rejected(self) -> None:
        identity_id = self.store.create_identity("finite")
        for bad_value in (np.nan, np.inf, -np.inf):
            vector = _normalized()
            vector[0] = bad_value
            with self.assertRaises(InvalidEmbeddingError):
                self.store.add_feature(
                    identity_id, vector, checkpoint_sha256=SHA, extractor_version="c3-v1"
                )

    def test_zero_vector_rejected(self) -> None:
        identity_id = self.store.create_identity("zero")
        with self.assertRaises(InvalidEmbeddingError):
            self.store.add_feature(
                identity_id,
                np.zeros(512, dtype=np.float32),
                checkpoint_sha256=SHA,
                extractor_version="c3-v1",
            )

    def test_unnormalized_vector_rejected(self) -> None:
        identity_id = self.store.create_identity("unnorm")
        for factor in (2.0, 0.5):
            with self.assertRaises(InvalidEmbeddingError):
                self.store.add_feature(
                    identity_id,
                    _normalized() * factor,
                    checkpoint_sha256=SHA,
                    extractor_version="c3-v1",
                )

    def test_invalid_metadata_rejected(self) -> None:
        identity_id = self.store.create_identity("meta")
        vector = _normalized()
        with self.assertRaises(ValueError):
            self.store.add_feature(
                identity_id, vector, checkpoint_sha256="short", extractor_version="c3-v1"
            )
        with self.assertRaises(ValueError):
            self.store.add_feature(
                identity_id, vector, checkpoint_sha256=SHA, extractor_version="   "
            )
        with self.assertRaises(ValueError):
            self.store.add_feature(
                identity_id,
                vector,
                checkpoint_sha256=SHA,
                extractor_version="c3-v1",
                normalization="raw",
            )
        with self.assertRaises(ValueError):
            self.store.add_feature(
                identity_id,
                vector,
                checkpoint_sha256=SHA,
                extractor_version="c3-v1",
                checkpoint_format_version=1,
            )

    def test_source_label_rules(self) -> None:
        identity_id = self.store.create_identity("label")
        vector = _normalized()
        for absolute in ("C:\\photo.jpg", "C:/photo.jpg", "/home/a.jpg", "\\\\srv\\a.jpg"):
            with self.assertRaises(ValueError):
                self.store.add_feature(
                    identity_id,
                    vector,
                    checkpoint_sha256=SHA,
                    extractor_version="c3-v1",
                    source_label=absolute,
                )
        feature_id = self.store.add_feature(
            identity_id,
            vector,
            checkpoint_sha256=SHA,
            extractor_version="c3-v1",
            source_label="photos/a.jpg",
        )
        self.assertEqual(self.store.get_feature(feature_id).source_label, "photos/a.jpg")


if __name__ == "__main__":
    unittest.main()
