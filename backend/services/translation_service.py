"""
translation_service.py — Layer 2: Business Logic → Orchestrator
================================================================
The central orchestrator that coordinates the translation workflow:

    1. Dependency Analyzer → warnings
    2. RAG Service → retrieves similar examples
    3. Prompt Builder → Full2ex (small models) or Full (big models)
    4. Model Service → generates Python code
    5. Post-Processor → cleans FIM tokens, SAS leaks (if enabled)
    6. Validator → checks syntax
    7. Log to audit_logs

RAG strategy and post-processing are determined by the MODEL_REGISTRY
config for the currently loaded model. No hardcoding.

Architecture: Layer 2 → Translation Service (Orchestrator Pattern)
"""

import logging
import time

from backend.services.dependency_analyzer import DependencyAnalyzer
from backend.services.rag_service import RAGService
from backend.services.model_service import ModelService
from backend.services.post_processor import PostProcessor
from backend.services.validator import Validator
from backend.database.queries import QueryLayer

logger = logging.getLogger(__name__)


class TranslationResult:
    """Result object returned by the translation pipeline."""

    def __init__(self):
        self.python_code = ""
        self.raw_code = ""              # Before post-processing
        self.warnings = []
        self.validation = {}
        self.rag_examples_used = 0
        self.rag_examples = []
        self.processing_time_ms = 0
        self.success = False
        self.error_message = None
        self.audit_log_id = 0
        self.post_processed = False     # True if cleaning changed output
        self.rag_strategy = ""          # "full2ex" or "full"


class TranslationService:
    """
    Orchestrator: coordinates the full SAS→Python translation pipeline.

    Workflow:
        User SAS code
            → DependencyAnalyzer (detect macros, datasets, warnings)
            → RAGService (retrieve similar examples from pgvector)
            → Prompt Builder (Full2ex for small models, Full for big)
            → ModelService (generate Python via LLM)
            → PostProcessor (clean FIM tokens, SAS leaks)
            → Validator (check Python syntax)
            → Log to audit_logs
            → Return result
    """

    def __init__(self):
        self.dependency_analyzer = DependencyAnalyzer()
        self.rag_service = None
        self.model_service = None
        self.post_processor = PostProcessor()
        self.validator = Validator()
        self._initialized = False

    def initialize(self, model_key: str = None, use_adapter: bool = None):
        """
        Initialize all services. Call once on startup.

        Args:
            model_key: Model registry key (e.g., "qwen-1.5b-finetuned").
                       If None, uses DEFAULT_MODEL from .env.
            use_adapter: Legacy param — kept for backward compat.
        """
        logger.info("Initializing Translation Service...")

        # 1. Initialize RAG service (loads Sentence Transformer)
        logger.info("Loading RAG Service...")
        self.rag_service = RAGService()

        # 2. Initialize Model service
        logger.info("Loading Model Service...")
        self.model_service = ModelService()

        if model_key is not None:
            self.model_service.initialize(model_key=model_key)
        elif use_adapter is not None:
            self.model_service.initialize(use_adapter=use_adapter)
        else:
            self.model_service.initialize()

        # Log which strategy this model uses
        config = self.model_service.get_model_config()
        logger.info(
            f"Model config: rag_strategy={config.get('rag_strategy', 'full')}, "
            f"post_processing={config.get('post_processing', False)}, "
            f"rag_top_k={config.get('rag_top_k', 3)}"
        )

        self._initialized = True
        logger.info("Translation Service fully initialized.")

    def shutdown(self):
        """Clean up resources."""
        logger.info("Translation Service shut down.")

    def translate(self, sas_code: str) -> TranslationResult:
        """
        Execute the full translation pipeline.
        RAG strategy and post-processing are determined by the
        currently loaded model's registry config.

        Args:
            sas_code: Raw SAS code to translate

        Returns:
            TranslationResult with Python code, warnings, and metadata
        """
        if not self._initialized:
            raise RuntimeError("Translation Service not initialized. Call initialize() first.")

        result = TranslationResult()
        start_time = time.time()

        # Get model-specific config
        model_config = self.model_service.get_model_config()
        rag_strategy = model_config.get("rag_strategy", "full")
        rag_top_k = model_config.get("rag_top_k", 3)
        use_post_processing = model_config.get("post_processing", False)
        result.rag_strategy = rag_strategy

        try:
            # ─── Step 1: Dependency Analysis ───────────────────────
            logger.info("Step 1/5: Analyzing dependencies...")
            dep_warnings = self.dependency_analyzer.analyze(sas_code)
            result.warnings.extend(dep_warnings)

            # ─── Step 2: RAG Retrieval ─────────────────────────────
            logger.info(
                f"Step 2/5: Retrieving {rag_top_k} examples "
                f"via RAG (strategy: {rag_strategy})..."
            )
            rag_examples = self.rag_service.search_similar_examples(
                sas_code, top_k=rag_top_k
            )
            result.rag_examples_used = len(rag_examples)
            result.rag_examples = rag_examples

            # ─── Step 3: Build Prompt (strategy-aware) ─────────────
            logger.info(f"Step 3/5: Building prompt ({rag_strategy})...")
            if rag_strategy == "full2ex":
                prompt = self.rag_service.build_full2ex_prompt(
                    sas_code, rag_examples
                )
            else:
                prompt = self.rag_service.build_prompt(
                    sas_code, rag_examples
                )

            # ─── Step 4: LLM Generation ───────────────────────────
            logger.info("Step 4/5: Generating Python code via LLM...")
            raw_code = self.model_service.generate(prompt)
            result.raw_code = raw_code

            # ─── Step 4b: Post-Processing (if enabled) ────────────
            if use_post_processing:
                logger.info("Step 4b: Post-processing output...")
                python_code = self.post_processor.clean(raw_code)
                result.post_processed = (python_code != raw_code.strip())
                if result.post_processed:
                    logger.info(
                        f"Post-processing changed output: "
                        f"{len(raw_code)} → {len(python_code)} chars"
                    )
            else:
                python_code = raw_code

            result.python_code = python_code

            # ─── Step 5: Validation ────────────────────────────────
            logger.info("Step 5/5: Validating generated Python code...")
            validation = self.validator.validate(python_code)
            result.validation = validation
            result.warnings.extend(validation.get("warnings", []))
            result.success = validation["valid"]

            if not validation["valid"]:
                result.error_message = "; ".join(validation["errors"])

        except Exception as e:
            logger.error(f"Translation pipeline error: {e}", exc_info=True)
            result.error_message = str(e)
            result.success = False

        # ─── Calculate timing ──────────────────────────────────────
        result.processing_time_ms = int((time.time() - start_time) * 1000)

        # ─── Log to audit table ────────────────────────────────────
        try:
            result.audit_log_id = QueryLayer.log_translation(
                sas_code=sas_code,
                python_code=result.python_code,
                success=result.success,
                error_message=result.error_message,
                processing_time_ms=result.processing_time_ms,
                model_used=self.model_service.model_name,
                rag_examples_used=result.rag_examples_used,
            )
        except Exception as e:
            logger.error(f"Failed to log translation: {e}")

        logger.info(
            f"Translation complete: success={result.success}, "
            f"time={result.processing_time_ms}ms, "
            f"rag_examples={result.rag_examples_used}, "
            f"strategy={rag_strategy}, "
            f"post_processed={result.post_processed}"
        )

        return result

    def get_status(self) -> dict:
        """Return service status info."""
        status = {
            "initialized": self._initialized,
            "rag_loaded": self.rag_service is not None,
            "model_loaded": self.model_service is not None and self.model_service.model is not None,
        }
        if self.model_service and self.model_service.model:
            status["model_info"] = self.model_service.get_model_info()
            config = self.model_service.get_model_config()
            status["rag_strategy"] = config.get("rag_strategy", "full")
            status["post_processing"] = config.get("post_processing", False)
        return status


# =========================================================================
# Test
# =========================================================================
