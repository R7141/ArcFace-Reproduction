"""Persistent recognition settings endpoints (Stage C7)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ..dependencies import get_recognition_settings
from ..schemas import ok

router = APIRouter(prefix="/api", tags=["settings"])


class RecognitionSettingsPayload(BaseModel):
    threshold: float = Field(ge=-1, le=1)


@router.get("/settings/recognition")
def get_recognition_settings_api(store=Depends(get_recognition_settings)) -> dict:
    return ok(store.get_payload())


@router.put("/settings/recognition")
def put_recognition_settings_api(
    payload: RecognitionSettingsPayload,
    store=Depends(get_recognition_settings),
) -> dict:
    threshold = store.set_threshold(payload.threshold)
    return ok(
        {
            "one_to_one_threshold": threshold,
            "default_one_to_one_threshold": store.get_payload()[
                "default_one_to_one_threshold"
            ],
        }
    )
