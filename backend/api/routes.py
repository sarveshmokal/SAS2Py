"""
routes.py — API Routes (Controller Pattern)
============================================
Thin routes that delegate to the Translation Service.
No business logic here — just request/response handling.
"""

import logging

from fastapi import APIRouter, HTTPException

from backend.schemas.request_models import (
    TranslateRequest,
    FeedbackRequest,
    ModelSwitchRequest,
)
from backend.schemas.response_models import (
    TranslateResponse,
    FeedbackResponse,
    HealthResponse,
    StatsResponse,
    ModelListResponse,
    ModelSwitchResponse,
)
from backend.database.queries import QueryLayer
from backend.services.model_service import ModelService

logger = logging.getLogger(__name__)

router = APIRouter()

# Translation service reference — set by main.py on startup
translation_service = None


def set_translation_service(service):
    """Called by main.py to inject the initialized translation service."""
    global translation_service
    translation_service = service


# ─── Health Check ──────────────────────────────────────────────
@router.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    if translation_service and translation_service._initialized:
        return HealthResponse(
            status="healthy",
            initialized=True,
            model_info=translation_service.model_service.get_model_info(),
        )
    return HealthResponse(status="starting", initialized=False)


# ─── Translate ─────────────────────────────────────────────────
@router.post("/api/translate", response_model=TranslateResponse)
def translate(request: TranslateRequest):
    """
    Translate SAS code to Python.

    Pipeline:
        1. Dependency analysis → warnings
        2. RAG retrieval → similar examples
        3. LLM generation → Python code
        4. Validation → syntax check
        5. Audit logging
    """
    if not translation_service or not translation_service._initialized:
        raise HTTPException(status_code=503, detail="Service not initialized yet")

    logger.info(f"Translation request: {len(request.sas_code)} chars")
    result = translation_service.translate(request.sas_code)

    return TranslateResponse(
        python_code=result.python_code,
        success=result.success,
        warnings=result.warnings,
        rag_examples_used=result.rag_examples_used,
        processing_time_ms=result.processing_time_ms,
        audit_log_id=result.audit_log_id,
        error_message=result.error_message,
    )


# ─── Model Management ─────────────────────────────────────────
@router.get("/api/models", response_model=ModelListResponse)
def list_models():
    """List all available models for the UI dropdown."""
    models = ModelService.list_available_models()

    current_key = None
    if (
        translation_service
        and translation_service._initialized
        and translation_service.model_service.current_model_key
    ):
        current_key = translation_service.model_service.current_model_key

    return ModelListResponse(models=models, current_model=current_key)


@router.post("/api/switch-model", response_model=ModelSwitchResponse)
def switch_model(request: ModelSwitchRequest):
    """Switch to a different model. Unloads current, loads new one."""
    if not translation_service or not translation_service._initialized:
        raise HTTPException(status_code=503, detail="Service not initialized yet")

    model_key = request.model_key

    available = ModelService.list_available_models()
    valid_keys = [m["key"] for m in available]
    if model_key not in valid_keys:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model: '{model_key}'. Available: {valid_keys}",
        )

    model_info = next(m for m in available if m["key"] == model_key)
    if not model_info["available"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_key}' files not found on disk.",
        )

    logger.info(f"Switching model to: {model_key}")

    try:
        info = translation_service.model_service.switch_model(model_key)
        return ModelSwitchResponse(
            status="success",
            model_info=info,
            message=f"Switched to {info['model_name']}",
        )
    except Exception as e:
        logger.error(f"Model switch failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to switch model: {str(e)}",
        )


# ─── Feedback ──────────────────────────────────────────────────
@router.post("/api/feedback", response_model=FeedbackResponse)
def submit_feedback(request: FeedbackRequest):
    """Submit user feedback (thumbs up/down) for a translation."""
    if not translation_service or not translation_service._initialized:
        raise HTTPException(status_code=503, detail="Service not initialized yet")

    feedback_id = QueryLayer.save_feedback(
        translation_id=request.translation_id,
        helpful=request.helpful,
        comment=request.comment,
    )

    if feedback_id < 0:
        raise HTTPException(status_code=500, detail="Failed to save feedback")

    return FeedbackResponse(feedback_id=feedback_id, status="saved")


# ─── Stats ─────────────────────────────────────────────────────
@router.get("/api/stats", response_model=StatsResponse)
def get_stats():
    """Get system statistics — RAG categories, feedback, model info."""
    categories = QueryLayer.get_category_stats()
    feedback = QueryLayer.get_feedback_stats()

    model_info = None
    if translation_service and translation_service._initialized:
        model_info = translation_service.model_service.get_model_info()

    return StatsResponse(
        rag_categories=categories,
        feedback=feedback,
        model_info=model_info,
    )
