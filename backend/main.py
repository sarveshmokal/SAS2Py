"""
main.py — FastAPI Application Entry Point
==========================================
Initializes services on startup and wires routes.

Start:
    uvicorn backend.main:app --reload --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.services.translation_service import TranslationService
from backend.services.model_service import ModelService
from backend.api.routes import router, set_translation_service

# Configure logging
logging.basicConfig(
    level=settings.LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup, clean up on shutdown."""
    logger.info("=" * 50)
    logger.info("Starting SAS2Py Translator API...")
    logger.info("=" * 50)

    # Show available models
    models = ModelService.list_available_models()
    for m in models:
        status = "READY" if m["available"] else "MISSING"
        logger.info(f"  [{status}] {m['key']}: {m['display_name']}")

    # Initialize translation service with default model
    logger.info(f"Default model: {settings.DEFAULT_MODEL}")

    service = TranslationService()
    service.initialize(model_key=settings.DEFAULT_MODEL)

    # Inject into routes
    set_translation_service(service)

    logger.info("=" * 50)
    logger.info("API ready! Endpoints:")
    logger.info("  GET  /health           - Health check")
    logger.info("  POST /api/translate     - Translate SAS to Python")
    logger.info("  GET  /api/models        - List available models")
    logger.info("  POST /api/switch-model  - Switch active model")
    logger.info("  POST /api/feedback      - Submit feedback")
    logger.info("  GET  /api/stats         - System stats")
    logger.info("  GET  /docs              - Swagger UI")
    logger.info("=" * 50)

    yield

    logger.info("Shutting down...")
    service.shutdown()


app = FastAPI(
    title="SAS2Py Translator API",
    description="AI-powered SAS to Python code translator using RAG + fine-tuned LLMs",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS middleware
if settings.ENABLE_CORS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

app.include_router(router)
