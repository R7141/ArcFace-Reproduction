"""1:N identity search over the C3 SQLite feature store (Stage C4)."""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any

from .compatibility import feature_compat_reason
from .exceptions import CompatibilityError, SearchError
from .similarity import cosine_similarity, validate_threshold

__all__ = [
    "STATUS_MATCHED",
    "STATUS_NO_COMPATIBLE_FEATURES",
    "STATUS_UNKNOWN",
    "FaceSearcher",
    "SearchMatch",
    "SearchResult",
]

STATUS_MATCHED = "matched"
STATUS_UNKNOWN = "unknown"
STATUS_NO_COMPATIBLE_FEATURES = "no_compatible_features"


def validate_top_k(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise SearchError(f"top_k must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class SearchMatch:
    identity_id: str
    identity_name: str
    score: float
    sample_count: int


@dataclass(frozen=True)
class SearchResult:
    status: str
    matches: tuple[SearchMatch, ...]
    best_match: SearchMatch | None
    threshold: float
    top_k: int
    checkpoint_sha256: str
    checkpoint_format_version: int
    extractor_version: str
    total_features: int
    compatible_features: int
    skipped_incompatible: int
    skip_reasons: tuple[str, ...]


class FaceSearcher:
    """Search registered identities with max aggregation over their samples.

    The C3 store is treated as read-only: C4 never writes identities or
    features and never changes the database schema.
    """

    def __init__(self, recognizer: Any, feature_store: Any) -> None:
        if recognizer is None or not callable(
            getattr(recognizer, "extract_from_image", None)
        ):
            raise TypeError("recognizer must provide extract_from_image()")
        if feature_store is None or not callable(
            getattr(feature_store, "list_identities", None)
        ) or not callable(getattr(feature_store, "list_features", None)):
            raise TypeError(
                "feature_store must provide list_identities() and list_features()"
            )
        self.recognizer = recognizer
        self.feature_store = feature_store

    def search_image(
        self,
        image: Any,
        *,
        top_k: int = 5,
        threshold: float,
        skip_incompatible: bool = False,
        face_selection: str = "single",
    ) -> SearchResult:
        threshold_value = validate_threshold(threshold)
        top_k_value = validate_top_k(top_k)
        if not isinstance(skip_incompatible, bool):
            raise SearchError(
                f"skip_incompatible must be a bool, got {type(skip_incompatible).__name__}"
            )

        query = self.recognizer.extract_from_image(
            image, face_selection=face_selection
        )
        meta = query.checkpoint_meta
        query_embedding = query.embedding

        total_features = 0
        compatible_features = 0
        skipped_incompatible = 0
        skip_reasons: list[str] = []
        best_by_identity: dict[str, list] = {}
        identity_names: dict[str, str] = {}

        for identity in self.feature_store.list_identities():
            identity_id = getattr(identity, "identity_id", None)
            if not isinstance(identity_id, str) or not identity_id:
                raise SearchError("feature store returned an identity without an id")
            identity_names[identity_id] = str(
                getattr(identity, "name", identity_id)
            )
            for feature in self.feature_store.list_features(identity_id):
                total_features += 1
                reason = feature_compat_reason(feature, meta)
                if reason is not None:
                    if not skip_incompatible:
                        feature_id = getattr(feature, "feature_id", "<unknown>")
                        raise CompatibilityError(
                            f"incompatible feature {feature_id} for identity "
                            f"{identity_id}: {reason}"
                        )
                    skipped_incompatible += 1
                    feature_id = getattr(feature, "feature_id", "<unknown>")
                    skip_reasons.append(
                        f"feature {feature_id} (identity {identity_id}): {reason}"
                    )
                    continue

                compatible_features += 1
                score = cosine_similarity(query_embedding, feature.embedding)
                current = best_by_identity.get(identity_id)
                if current is None:
                    best_by_identity[identity_id] = [score, 1]
                else:
                    current[1] += 1
                    if score > current[0]:
                        current[0] = score

        candidates = [
            SearchMatch(
                identity_id=identity_id,
                identity_name=identity_names[identity_id],
                score=float(score),
                sample_count=int(sample_count),
            )
            for identity_id, (score, sample_count) in best_by_identity.items()
        ]
        candidates.sort(key=lambda match: (-match.score, match.identity_id))
        matches = tuple(candidates[:top_k_value])

        if compatible_features == 0:
            status = STATUS_NO_COMPATIBLE_FEATURES
            best_match = None
        elif matches and matches[0].score >= threshold_value:
            status = STATUS_MATCHED
            best_match = matches[0]
        else:
            status = STATUS_UNKNOWN
            best_match = None

        return SearchResult(
            status=status,
            matches=matches,
            best_match=best_match,
            threshold=threshold_value,
            top_k=top_k_value,
            checkpoint_sha256=meta.sha256,
            checkpoint_format_version=meta.format_version,
            extractor_version=meta.extractor_version,
            total_features=total_features,
            compatible_features=compatible_features,
            skipped_incompatible=skipped_incompatible,
            skip_reasons=tuple(skip_reasons),
        )
