"""Pydantic request models and response helpers (Stage C5-R2)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

__all__ = ["CreateIdentityRequest", "ok"]


class CreateIdentityRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)


def ok(data: Any) -> dict[str, Any]:
    return {"success": True, "data": data}
