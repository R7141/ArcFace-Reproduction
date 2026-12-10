"""SQLite-backed local face feature store (Stage C3).

The store keeps **features**, not photos.  It uses only the Python standard
library ``sqlite3`` and never performs similarity search, thresholding or
identity decisions (those belong to Stage C4).
"""

from __future__ import annotations

import os
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "EMBEDDING_DIM",
    "NORM_TOLERANCE",
    "SCHEMA_VERSION",
    "FeatureStoreError",
    "FeatureNotFoundError",
    "Identity",
    "IdentityNotFoundError",
    "InvalidEmbeddingError",
    "SQLiteFeatureStore",
    "SchemaMismatchError",
    "StoredFeature",
    "UnsupportedSchemaVersionError",
]

SCHEMA_VERSION = 1
EMBEDDING_DIM = 512
NORM_TOLERANCE = 1e-4

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ABSOLUTE_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")


class FeatureStoreError(RuntimeError):
    """Base class for feature-store failures."""


class IdentityNotFoundError(FeatureStoreError):
    """No identity exists with the requested id."""


class FeatureNotFoundError(FeatureStoreError):
    """No feature exists with the requested id."""


class InvalidEmbeddingError(FeatureStoreError, ValueError):
    """The embedding is malformed, non-finite, zero or not L2-normalised."""


class UnsupportedSchemaVersionError(FeatureStoreError):
    """The database schema version is unknown or newer than this build."""


class SchemaMismatchError(FeatureStoreError):
    """A supported schema version is missing required tables or columns."""


@dataclass(frozen=True)
class Identity:
    identity_id: str
    name: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StoredFeature:
    feature_id: str
    identity_id: str
    embedding: np.ndarray
    embedding_dim: int
    normalization: str
    checkpoint_sha256: str
    checkpoint_format_version: int
    extractor_version: str
    created_at: str
    source_label: str | None


_CREATE_IDENTITIES = """
CREATE TABLE identities (
    identity_id TEXT PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

_CREATE_FEATURES = """
CREATE TABLE face_features (
    feature_id TEXT PRIMARY KEY,
    identity_id TEXT NOT NULL
        REFERENCES identities(identity_id) ON DELETE CASCADE,
    embedding BLOB NOT NULL CHECK (length(embedding) = 2048),
    embedding_dim INTEGER NOT NULL CHECK (embedding_dim = 512),
    normalization TEXT NOT NULL CHECK (normalization = 'l2'),
    checkpoint_sha256 TEXT NOT NULL,
    checkpoint_format_version INTEGER NOT NULL
        CHECK (checkpoint_format_version = 2),
    extractor_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source_label TEXT
)
"""

_CREATE_INDEX = """
CREATE INDEX idx_face_features_identity_id
    ON face_features(identity_id)
"""

_SCHEMA_STATEMENTS = (_CREATE_IDENTITIES, _CREATE_FEATURES, _CREATE_INDEX)

_REQUIRED_COLUMNS = {
    "identities": {"identity_id", "name", "created_at", "updated_at"},
    "face_features": {
        "feature_id",
        "identity_id",
        "embedding",
        "embedding_dim",
        "normalization",
        "checkpoint_sha256",
        "checkpoint_format_version",
        "extractor_version",
        "created_at",
        "source_label",
    },
}


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


class SQLiteFeatureStore:
    """A small, explicit SQLite feature store.

    The database path is always supplied by the caller; the store never picks
    a default location inside the repository.  Use ``":memory:"`` for tests.
    """

    def __init__(self, database_path: str | Path) -> None:
        if isinstance(database_path, Path):
            database = str(database_path)
        elif isinstance(database_path, str):
            database = database_path.strip()
            if not database:
                raise ValueError("database_path must not be empty")
        else:
            raise TypeError(
                "database_path must be a str or Path, "
                f"got {type(database_path).__name__}"
            )

        self.database_path = database
        self._closed = False
        existed = False
        if database != ":memory:":
            path = Path(database)
            if path.parent and str(path.parent) not in ("", "."):
                path.parent.mkdir(parents=True, exist_ok=True)
            existed = path.exists()

        try:
            self._conn = sqlite3.connect(database)
        except sqlite3.Error as exc:
            raise FeatureStoreError(
                f"failed to open feature database {database!r}: {exc}"
            ) from exc
        self._conn.row_factory = sqlite3.Row

        try:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._initialize_schema()
        except FeatureStoreError:
            self._conn.close()
            raise
        except sqlite3.Error as exc:
            self._conn.close()
            raise FeatureStoreError(
                f"failed to initialise feature database {database!r}: {exc}"
            ) from exc

        if database != ":memory:" and not existed:
            try:
                os.chmod(database, 0o600)
            except OSError:
                # Windows and some filesystems do not support POSIX modes.
                pass

    # ------------------------------------------------------------------
    # schema / lifecycle
    # ------------------------------------------------------------------
    def _initialize_schema(self) -> None:
        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if version == 0:
            tables = [
                row[0]
                for row in self._conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                )
            ]
            if tables:
                raise UnsupportedSchemaVersionError(
                    "existing database has no schema version; refusing to modify it"
                )
            self._create_schema()
        elif version == SCHEMA_VERSION:
            self._verify_schema()
        else:
            raise UnsupportedSchemaVersionError(
                f"unsupported schema version {version}; "
                f"this build supports version {SCHEMA_VERSION}"
            )

    def _create_schema(self) -> None:
        with self._conn:
            for statement in _SCHEMA_STATEMENTS:
                self._conn.execute(statement)
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _verify_schema(self) -> None:
        for table, required in _REQUIRED_COLUMNS.items():
            rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            actual = {row[1] for row in rows}
            if not actual:
                raise SchemaMismatchError(f"required table {table!r} is missing")
            missing = required - actual
            if missing:
                raise SchemaMismatchError(
                    f"table {table!r} is missing column(s): {sorted(missing)}"
                )

    @property
    def schema_version(self) -> int:
        self._require_open()
        return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise FeatureStoreError("feature store is closed")

    def close(self) -> None:
        """Close the connection (idempotent)."""

        if not self._closed:
            self._conn.close()
            self._closed = True

    def __enter__(self) -> SQLiteFeatureStore:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    # ------------------------------------------------------------------
    # identities
    # ------------------------------------------------------------------
    def create_identity(self, name: str) -> str:
        self._require_open()
        if not isinstance(name, str):
            raise TypeError(f"name must be a str, got {type(name).__name__}")
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("identity name must not be empty")
        identity_id = uuid.uuid4().hex
        now = _utc_now()
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO identities "
                    "(identity_id, name, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (identity_id, cleaned, now, now),
                )
        except sqlite3.Error as exc:
            raise FeatureStoreError(f"failed to create identity: {exc}") from exc
        return identity_id

    def create_identity_with_features(
        self,
        name: str,
        features: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        """Create one identity and all of its features in a single transaction.

        Every embedding is validated before the transaction starts.  If any
        insert fails the SQLite context manager rolls back the identity and all
        feature rows, so callers never observe a partially registered identity.
        """

        self._require_open()
        if not isinstance(name, str):
            raise TypeError(f"name must be a str, got {type(name).__name__}")
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("identity name must not be empty")
        if not isinstance(features, list) or not features:
            raise ValueError("features must be a non-empty list")

        prepared: list[tuple[Any, ...]] = []
        now = _utc_now()
        identity_id = uuid.uuid4().hex
        feature_ids: list[str] = []
        for feature in features:
            if not isinstance(feature, dict):
                raise ValueError("each feature must be a dict")
            embedding = self._validate_embedding(feature.get("embedding"))
            sha = self._validate_sha256(feature.get("checkpoint_sha256"))
            version = self._validate_extractor_version(
                feature.get("extractor_version")
            )
            format_version = feature.get("checkpoint_format_version")
            if (
                isinstance(format_version, bool)
                or not isinstance(format_version, int)
                or format_version != 2
            ):
                raise ValueError(
                    "checkpoint_format_version must be 2, "
                    f"got {format_version!r}"
                )
            label = self._validate_source_label(feature.get("source_label"))
            feature_id = uuid.uuid4().hex
            feature_ids.append(feature_id)
            prepared.append(
                (
                    feature_id,
                    identity_id,
                    embedding.astype("<f4", copy=False).tobytes(),
                    EMBEDDING_DIM,
                    "l2",
                    sha,
                    format_version,
                    version,
                    now,
                    label,
                )
            )

        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO identities "
                    "(identity_id, name, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (identity_id, cleaned, now, now),
                )
                self._conn.executemany(
                    "INSERT INTO face_features "
                    "(feature_id, identity_id, embedding, embedding_dim, "
                    " normalization, checkpoint_sha256, checkpoint_format_version, "
                    " extractor_version, created_at, source_label) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    prepared,
                )
        except sqlite3.Error as exc:
            raise FeatureStoreError(
                f"failed to create identity with features: {exc}"
            ) from exc
        return identity_id, feature_ids

    def get_identity(self, identity_id: str) -> Identity:
        self._require_open()
        row = self._conn.execute(
            "SELECT identity_id, name, created_at, updated_at "
            "FROM identities WHERE identity_id = ?",
            (identity_id,),
        ).fetchone()
        if row is None:
            raise IdentityNotFoundError(f"identity not found: {identity_id!r}")
        return Identity(
            identity_id=row["identity_id"],
            name=row["name"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_identities(self) -> list[Identity]:
        self._require_open()
        rows = self._conn.execute(
            "SELECT identity_id, name, created_at, updated_at "
            "FROM identities ORDER BY created_at, identity_id"
        ).fetchall()
        return [
            Identity(
                identity_id=row["identity_id"],
                name=row["name"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def delete_identity(self, identity_id: str) -> None:
        self._require_open()
        try:
            with self._conn:
                cursor = self._conn.execute(
                    "DELETE FROM identities WHERE identity_id = ?",
                    (identity_id,),
                )
                if cursor.rowcount == 0:
                    raise IdentityNotFoundError(
                        f"identity not found: {identity_id!r}"
                    )
        except sqlite3.Error as exc:
            raise FeatureStoreError(f"failed to delete identity: {exc}") from exc

    # ------------------------------------------------------------------
    # features
    # ------------------------------------------------------------------
    def add_feature(
        self,
        identity_id: str,
        embedding: Any,
        *,
        checkpoint_sha256: str,
        extractor_version: str,
        normalization: str = "l2",
        checkpoint_format_version: int = 2,
        source_label: str | None = None,
    ) -> str:
        self._require_open()
        if isinstance(identity_id, bool) or not isinstance(identity_id, str) or not identity_id:
            raise ValueError("identity_id must be a non-empty string")
        self._require_identity(identity_id)
        array = self._validate_embedding(embedding)
        sha = self._validate_sha256(checkpoint_sha256)
        version = self._validate_extractor_version(extractor_version)
        if normalization != "l2":
            raise ValueError(f"normalization must be 'l2', got {normalization!r}")
        if (
            isinstance(checkpoint_format_version, bool)
            or not isinstance(checkpoint_format_version, int)
            or checkpoint_format_version != 2
        ):
            raise ValueError(
                "checkpoint_format_version must be 2, "
                f"got {checkpoint_format_version!r}"
            )
        label = self._validate_source_label(source_label)

        feature_id = uuid.uuid4().hex
        now = _utc_now()
        blob = array.astype("<f4", copy=False).tobytes()
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO face_features "
                    "(feature_id, identity_id, embedding, embedding_dim, "
                    " normalization, checkpoint_sha256, checkpoint_format_version, "
                    " extractor_version, created_at, source_label) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        feature_id,
                        identity_id,
                        blob,
                        EMBEDDING_DIM,
                        normalization,
                        sha,
                        checkpoint_format_version,
                        version,
                        now,
                        label,
                    ),
                )
                self._conn.execute(
                    "UPDATE identities SET updated_at = ? WHERE identity_id = ?",
                    (now, identity_id),
                )
        except sqlite3.Error as exc:
            raise FeatureStoreError(f"failed to add feature: {exc}") from exc
        return feature_id

    def get_feature(self, feature_id: str) -> StoredFeature:
        self._require_open()
        row = self._conn.execute(
            "SELECT * FROM face_features WHERE feature_id = ?",
            (feature_id,),
        ).fetchone()
        if row is None:
            raise FeatureNotFoundError(f"feature not found: {feature_id!r}")
        return self._row_to_feature(row)

    def list_features(self, identity_id: str) -> list[StoredFeature]:
        self._require_open()
        self._require_identity(identity_id)
        rows = self._conn.execute(
            "SELECT * FROM face_features WHERE identity_id = ? "
            "ORDER BY created_at, feature_id",
            (identity_id,),
        ).fetchall()
        return [self._row_to_feature(row) for row in rows]

    def delete_feature(self, feature_id: str) -> None:
        self._require_open()
        row = self._conn.execute(
            "SELECT identity_id FROM face_features WHERE feature_id = ?",
            (feature_id,),
        ).fetchone()
        if row is None:
            raise FeatureNotFoundError(f"feature not found: {feature_id!r}")
        try:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM face_features WHERE feature_id = ?",
                    (feature_id,),
                )
                self._conn.execute(
                    "UPDATE identities SET updated_at = ? WHERE identity_id = ?",
                    (_utc_now(), row["identity_id"]),
                )
        except sqlite3.Error as exc:
            raise FeatureStoreError(f"failed to delete feature: {exc}") from exc

    # ------------------------------------------------------------------
    # validation helpers
    # ------------------------------------------------------------------
    def _require_identity(self, identity_id: str) -> None:
        row = self._conn.execute(
            "SELECT 1 FROM identities WHERE identity_id = ?",
            (identity_id,),
        ).fetchone()
        if row is None:
            raise IdentityNotFoundError(f"identity not found: {identity_id!r}")

    @staticmethod
    def _validate_embedding(embedding: Any) -> np.ndarray:
        try:
            array = np.asarray(embedding, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise InvalidEmbeddingError(
                "embedding must be a numeric array-like object"
            ) from exc
        if array.shape != (EMBEDDING_DIM,):
            raise InvalidEmbeddingError(
                f"embedding must have shape ({EMBEDDING_DIM},), got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise InvalidEmbeddingError("embedding contains NaN or Inf")
        norm = float(np.linalg.norm(array))
        if not np.isfinite(norm) or norm == 0.0:
            raise InvalidEmbeddingError("embedding is a zero or non-finite vector")
        if abs(norm - 1.0) > NORM_TOLERANCE:
            raise InvalidEmbeddingError(
                f"embedding is not L2-normalised: norm={norm!r}, "
                f"tolerance={NORM_TOLERANCE}"
            )
        return np.ascontiguousarray(array, dtype=np.float32)

    @staticmethod
    def _validate_sha256(value: str) -> str:
        if not isinstance(value, str) or not _SHA256_RE.match(value.strip()):
            raise ValueError(
                "checkpoint_sha256 must be a 64-character hex SHA-256 digest"
            )
        return value.strip().lower()

    @staticmethod
    def _validate_extractor_version(value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("extractor_version must be a non-empty string")
        return value.strip()

    @staticmethod
    def _validate_source_label(value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError(
                f"source_label must be a str or None, got {type(value).__name__}"
            )
        label = value.strip()
        if not label:
            return None
        if _ABSOLUTE_PATH_RE.match(label):
            raise ValueError("source_label must not be an absolute path")
        if len(label) > 255:
            raise ValueError("source_label must be at most 255 characters")
        return label

    @staticmethod
    def _row_to_feature(row: sqlite3.Row) -> StoredFeature:
        dimension = int(row["embedding_dim"])
        if dimension != EMBEDDING_DIM:
            raise FeatureStoreError(
                f"stored embedding_dim is {dimension}, expected {EMBEDDING_DIM}"
            )
        if row["normalization"] != "l2":
            raise FeatureStoreError(
                f"stored normalization is {row['normalization']!r}, expected 'l2'"
            )
        blob = row["embedding"]
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            raise FeatureStoreError("stored embedding is not a binary blob")
        if len(blob) != EMBEDDING_DIM * 4:
            raise FeatureStoreError(
                f"stored embedding has {len(blob)} bytes, "
                f"expected {EMBEDDING_DIM * 4}"
            )
        array = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
        if array.shape != (EMBEDDING_DIM,):
            raise FeatureStoreError(
                f"stored embedding has shape {array.shape}, "
                f"expected ({EMBEDDING_DIM},)"
            )
        if not np.isfinite(array).all():
            raise FeatureStoreError("stored embedding contains NaN or Inf")
        norm = float(np.linalg.norm(array))
        if abs(norm - 1.0) > NORM_TOLERANCE:
            raise FeatureStoreError(
                f"stored embedding is not L2-normalised: norm={norm!r}"
            )
        return StoredFeature(
            feature_id=row["feature_id"],
            identity_id=row["identity_id"],
            embedding=np.ascontiguousarray(array, dtype=np.float32),
            embedding_dim=dimension,
            normalization=row["normalization"],
            checkpoint_sha256=row["checkpoint_sha256"],
            checkpoint_format_version=int(row["checkpoint_format_version"]),
            extractor_version=row["extractor_version"],
            created_at=row["created_at"],
            source_label=row["source_label"],
        )
