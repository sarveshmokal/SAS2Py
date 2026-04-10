"""
request_models.py — Pydantic Request Models
============================================
Defines the shape of incoming API requests.
"""

from pydantic import BaseModel, Field
from typing import Optional


class TranslateRequest(BaseModel):
    """Request body for /api/translate endpoint."""
    sas_code: str = Field(
        ...,
        min_length=1,
        description="SAS code to translate to Python",
        json_schema_extra={"example": "proc sort data=mydata; by name; run;"}
    )


class FeedbackRequest(BaseModel):
    """Request body for /api/feedback endpoint."""
    translation_id: int = Field(..., description="Audit log ID of the translation")
    helpful: bool = Field(..., description="True = thumbs up, False = thumbs down")
    comment: Optional[str] = Field(None, description="Optional user comment")


class ModelSwitchRequest(BaseModel):
    """Request body for /api/switch-model endpoint."""
    model_key: str = Field(
        ...,
        description="Model registry key to switch to",
        json_schema_extra={"example": "qwen-1.5b-finetuned"}
    )
