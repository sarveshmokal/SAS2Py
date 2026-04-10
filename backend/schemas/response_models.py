"""
response_models.py — Pydantic Response Models
==============================================
Defines the shape of API responses.
"""

from pydantic import BaseModel
from typing import List, Optional, Dict


class RAGExample(BaseModel):
    """A single RAG example returned in the response."""
    id: int
    sas_code: str
    python_code: str
    similarity: float


class TranslateResponse(BaseModel):
    """Response body for /api/translate endpoint."""
    python_code: str
    success: bool
    warnings: List[str]
    rag_examples_used: int
    processing_time_ms: int
    audit_log_id: int
    error_message: Optional[str] = None


class FeedbackResponse(BaseModel):
    """Response body for /api/feedback endpoint."""
    feedback_id: int
    status: str


class HealthResponse(BaseModel):
    """Response body for /health endpoint."""
    status: str
    initialized: bool
    model_info: Optional[Dict] = None


class StatsResponse(BaseModel):
    """Response body for /api/stats endpoint."""
    rag_categories: List[Dict]
    feedback: Dict
    model_info: Optional[Dict] = None


class ModelListResponse(BaseModel):
    """Response body for /api/models endpoint."""
    models: List[Dict]
    current_model: Optional[str] = None


class ModelSwitchResponse(BaseModel):
    """Response body for /api/switch-model endpoint."""
    status: str
    model_info: Dict
    message: str
