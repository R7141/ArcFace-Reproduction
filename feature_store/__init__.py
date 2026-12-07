"""Local SQLite face feature store (Stage C3)."""

from .sqlite_store import (
    EMBEDDING_DIM,
    NORM_TOLERANCE,
    SCHEMA_VERSION,
    FeatureNotFoundError,
    FeatureStoreError,
    Identity,
    IdentityNotFoundError,
    InvalidEmbeddingError,
    SchemaMismatchError,
    SQLiteFeatureStore,
    StoredFeature,
    UnsupportedSchemaVersionError,
)

__all__ = [
    "EMBEDDING_DIM",
    "NORM_TOLERANCE",
    "SCHEMA_VERSION",
    "FeatureNotFoundError",
    "FeatureStoreError",
    "Identity",
    "IdentityNotFoundError",
    "InvalidEmbeddingError",
    "SchemaMismatchError",
    "SQLiteFeatureStore",
    "StoredFeature",
    "UnsupportedSchemaVersionError",
]
