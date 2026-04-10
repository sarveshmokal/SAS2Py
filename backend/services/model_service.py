"""
model_service.py — Multi-Model Management Service
===================================================
Manages AI model inference for SAS→Python translation.

Supports multiple models with hot-swapping:
  - Qwen2.5-Coder-1.5B (v6 fine-tuned, merged) ← DEFAULT
  - DeepSeek Coder 6.7B (fine-tuned, merged)
  - Llama 3.1 8B Instruct (fine-tuned, merged)

Each model entry in MODEL_REGISTRY defines:
  - rag_strategy: "full2ex" (small models) or "full" (big models)
  - post_processing: whether to apply FIM/SAS leak cleaning
  - generation parameters: temperature, repetition_penalty, max_new_tokens
"""

import logging
import time
import os
import gc
import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from backend.config import settings

logger = logging.getLogger(__name__)


# =====================================================================
# MODEL REGISTRY — Each model defines its own RAG + post-processing
# =====================================================================
MODEL_REGISTRY = {
    # ─── Qwen2.5-Coder 1.5B (v7 fine-tuned) ← PRODUCTION ──────
    "qwen-1.5b-v6-merged": {
        "display_name": "Qwen2.5-Coder 1.5B (v6 Fine-tuned, Merged)",
        "base_path": "models/qwen_v6_merged",
        "adapter_path": None,
        "use_adapter": False,
        "description": "BEST: v6 merged (100% syntax, 62.49% CodeBLEU)",
        "vram_gb": 2.9,
        "rag_strategy": "full2ex",
        "rag_top_k": 2,
        # "max_new_tokens": 4096,
        "max_new_tokens": 1024,          # ← lowered from 4096 (SAS→Py rarely needs more)
        "post_processing": True,
        "repetition_penalty": 1.1,       # ← ADD: prevents duplicate import lines
        "temperature": 0.2, 
    },
    # ——— DeepSeek Coder 6.7B (Fine-tuned, Merged) — ACTIVE ———
    "deepseek-6.7b-merged": {
        "display_name": "DeepSeek Coder 6.7B (Fine-tuned, Merged)",
        "base_path": "models/deepseek_merged",
        "adapter_path": None,
        "use_adapter": False,
        "description": "DeepSeek Coder 6.7B base, fine-tuned & merged for SAS2Py",
        "vram_gb": 13.0,
        "rag_strategy": "full2ex",
        "rag_top_k": 2,
        "max_new_tokens": 1024,
        "post_processing": True,
        "repetition_penalty": 1.1,
        "temperature": 0.2,
        "force_pandas": True,
        # "quantization": "4bit",
    },

    # ─── Llama 3.1 8B Instruct (Fine-tuned, Merged) ─────────
    "llama-8b-merged": {
        "display_name": "Llama 3.1 8B Instruct (Fine-tuned, Merged)",
        "base_path": "models/llama_8b_merged",
        "adapter_path": None,
        "use_adapter": False,
        "description": "Llama 3.1 8B Instruct, fine-tuned & merged",
        "vram_gb": 16.0,
        "rag_strategy": "full2ex",
        "rag_top_k": 2,
        "max_new_tokens": 1024,
        "post_processing": True,
        "repetition_penalty": 1.15,
        "temperature": 0.2,
    },
}

# Default model to load on startup (from .env or fallback)
DEFAULT_MODEL = settings.DEFAULT_MODEL


class ModelService:
    """
    Manages the LLM for code generation.
    Supports multiple models with hot-swapping via model registry.
    """

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = "none"
        self.current_model_key = None
        self._lock = threading.RLock()  # Prevents concurrent switch + translation
        self._is_switching = False

    def initialize(self, model_key: str = None, use_adapter: bool = None):
        """
        Load a model from the registry. Call once on startup.

        Args:
            model_key: Key from MODEL_REGISTRY (e.g., "qwen-1.5b-finetuned")
                       If None, uses DEFAULT_MODEL from .env
            use_adapter: Legacy override — kept for backward compatibility.
        """
        if model_key is None:
            model_key = DEFAULT_MODEL

        if model_key not in MODEL_REGISTRY:
            available = ", ".join(MODEL_REGISTRY.keys())
            raise ValueError(
                f"Unknown model key: '{model_key}'. "
                f"Available: {available}"
            )

        config = MODEL_REGISTRY[model_key]

        # Allow legacy override of use_adapter
        should_use_adapter = config["use_adapter"]
        if use_adapter is not None:
            should_use_adapter = use_adapter

        logger.info(f"Loading model: {config['display_name']} on {self.device}")
        start = time.time()

        # Resolve base model path
        base_path = config["base_path"]
        if not os.path.exists(base_path):
            raise FileNotFoundError(
                f"Model not found at '{base_path}'. "
                f"Download it first (see README)."
            )

        # Load tokenizer
        logger.info(f"Loading tokenizer from: {base_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_path,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model (with optional quantization for bigger models)
        logger.info(f"Loading base model from: {base_path}")
        load_kwargs = {
            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
            "device_map": "auto" if self.device == "cuda" else None,
            "trust_remote_code": True,
        }

        # 4-bit quantization for larger models (7B+)
        if config.get("quantization") == "4bit":
            try:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
                logger.info("Using 4-bit quantization")
            except ImportError:
                logger.warning(
                    "bitsandbytes not installed. Loading without quantization."
                )

        self.model = AutoModelForCausalLM.from_pretrained(base_path, **load_kwargs)
        self.model_name = config["display_name"]

        # Optionally load LoRA adapter
        if should_use_adapter and config.get("adapter_path"):
            adapter_path = config["adapter_path"]
            if os.path.exists(adapter_path):
                try:
                    from peft import PeftModel
                    logger.info(f"Loading LoRA adapter from: {adapter_path}")
                    self.model = PeftModel.from_pretrained(
                        self.model, adapter_path
                    )
                    logger.info("LoRA adapter loaded successfully.")
                except ImportError:
                    logger.warning(
                        "peft not installed. Run: pip install peft. "
                        "Using base model only."
                    )
                except Exception as e:
                    logger.warning(
                        f"Failed to load adapter: {e}. Using base model only."
                    )
            else:
                logger.warning(
                    f"Adapter not found at: {adapter_path}. "
                    f"Using base model only."
                )

        self.model.eval()
        self.current_model_key = model_key
        elapsed = time.time() - start

        logger.info(f"Model '{self.model_name}' loaded in {elapsed:.1f}s")

        # Log GPU memory
        if self.device == "cuda":
            mem_used = torch.cuda.memory_allocated() / 1e9
            mem_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"GPU memory: {mem_used:.1f}GB / {mem_total:.1f}GB")

    def switch_model(self, model_key: str) -> dict:
        """
        Hot-swap to a different model. Unloads current model first.
        Thread-safe: blocks translations during switch and vice versa.

        Args:
            model_key: Key from MODEL_REGISTRY

        Returns:
            dict with new model info
        """
        if model_key == self.current_model_key:
            logger.info(f"Model '{model_key}' is already loaded.")
            return self.get_model_info()

        with self._lock:
            # Double-check after acquiring lock (another thread may have switched)
            if model_key == self.current_model_key:
                return self.get_model_info()

            self._is_switching = True
            previous_key = self.current_model_key
            logger.info(f"Switching model: {previous_key} -> {model_key}")

            try:
                # Unload current model to free GPU memory
                self._unload()

                # Load new model (with fallback to previous on failure)
                try:
                    self.initialize(model_key=model_key)
                except Exception as e:
                    logger.error(f"Failed to load {model_key}: {e}")

                    # Try to recover by reloading previous model
                    if previous_key:
                        logger.info(f"Attempting to recover: reloading {previous_key}")
                        try:
                            self._unload()
                            self.initialize(model_key=previous_key)
                            raise RuntimeError(
                                f"Failed to switch to '{model_key}': {e}. "
                                f"Reverted to '{previous_key}'."
                            )
                        except Exception:
                            pass

                    raise RuntimeError(
                        f"Failed to switch to '{model_key}': {e}. "
                        f"No model loaded. Restart the backend to recover."
                    )
            finally:
                self._is_switching = False

        return self.get_model_info()

    def _unload(self):
        """
        Unload current model and fully free GPU memory.

        Cross-architecture model switching (e.g. Qwen → DeepSeek) requires
        aggressive CUDA cleanup to avoid device-side asserts. The sequence:
          1. Synchronize CUDA (flush pending operations)
          2. Move model to CPU (releases GPU tensors)
          3. Delete all references
          4. Multiple GC passes (catches circular refs)
          5. Clear CUDA cache
          6. Brief pause for CUDA driver cleanup
        """
        if self.model is not None:
            logger.info(f"Unloading model: {self.model_name}")

            # Step 1: Finish any pending CUDA operations
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # Step 2: Move model to CPU before deleting (safer GPU release)
            try:
                self.model.cpu()
            except Exception:
                pass  # Model may already be partially freed

            # Step 3: Delete all references
            del self.model
            self.model = None

        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        self.model_name = "none"
        self.current_model_key = None

        # Step 4: Aggressive garbage collection (multiple passes)
        for _ in range(3):
            gc.collect()

        # Step 5: Clear CUDA memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            mem_used = torch.cuda.memory_allocated() / 1e9
            logger.info(f"GPU memory after unload: {mem_used:.2f} GB")

            # Warn if memory wasn't fully released
            if mem_used > 0.5:
                logger.warning(
                    f"GPU memory not fully released ({mem_used:.1f} GB remaining). "
                    f"This may cause issues when loading the next model."
                )

        # Step 6: Brief pause to let CUDA driver finish cleanup
        import time
        time.sleep(0.5)

    def get_model_config(self) -> dict:
        """Return the full registry config for the current model."""
        if self.current_model_key and self.current_model_key in MODEL_REGISTRY:
            return MODEL_REGISTRY[self.current_model_key]
        return {}

    def generate(self, prompt: str, max_new_tokens: int = None) -> str:
        """
        Generate Python code from the prompt.
        Thread-safe: waits if a model switch is in progress.

        Args:
            prompt: Complete prompt with RAG context and SAS code
            max_new_tokens: Maximum tokens to generate.
                           If None, uses model's registry default.
        Returns:
            Generated Python code string
        """
        # Wait for any in-progress model switch to complete
        if self._is_switching:
            logger.info("Translation waiting for model switch to complete...")

        with self._lock:
            if self.model is None:
                raise RuntimeError(
                    "Model not initialized. Call initialize() first."
                )

            # Pull full config once at the top
            config = self.get_model_config()

            # Use model-specific default if not overridden
            if max_new_tokens is None:
                max_new_tokens = config.get("max_new_tokens", 1024)

            # Per-model generation params (from registry, not hardcoded)
            temperature = config.get("temperature", 0.2)
            repetition_penalty = config.get("repetition_penalty", 1.1)

            # DeepSeek: prepend pandas-only instruction to fight PySpark bias
            if config.get("force_pandas"):
                prompt = (
                    "# IMPORTANT: Use ONLY pandas (import pandas as pd).\n"
                    "# NEVER use PySpark, SparkSession, or Spark libraries.\n\n"
                    + prompt
                )

            start = time.time()

            # Tokenize
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=4096,
            ).to(self.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=0.95,
                    repetition_penalty=repetition_penalty,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # Decode only the new tokens (skip the prompt)
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            generated_text = self.tokenizer.decode(
                new_tokens, skip_special_tokens=True
            ).strip()

            # Fix missing imports for Qwen (and any model with post_processing=True)
            if config.get("post_processing"):
                generated_text = self._ensure_imports(generated_text)

            elapsed_ms = int((time.time() - start) * 1000)
            logger.info(f"Generated {len(generated_text)} chars in {elapsed_ms}ms")

            return generated_text

    def _ensure_imports(self, code: str) -> str:
        """Ensure pandas/numpy imports are present if used in generated code."""
        header = "\n".join(code.strip().split("\n")[:10])
        inserts = []
        if "pd." in code and "import pandas" not in header:
            inserts.append("import pandas as pd")
        if "np." in code and "import numpy" not in header:
            inserts.append("import numpy as np")
        if inserts:
            return "\n".join(inserts) + "\n\n" + code
        return code

    def get_model_info(self) -> dict:
        """Return info about the loaded model."""
        info = {
            "model_name": self.model_name,
            "model_key": self.current_model_key,
            "device": self.device,
            "loaded": self.model is not None,
        }
        if self.current_model_key and self.current_model_key in MODEL_REGISTRY:
            config = MODEL_REGISTRY[self.current_model_key]
            info["rag_strategy"] = config.get("rag_strategy", "full")
            info["post_processing"] = config.get("post_processing", False)
        if self.device == "cuda" and self.model is not None:
            info["gpu_memory_used_gb"] = round(
                torch.cuda.memory_allocated() / 1e9, 2
            )
        return info

    @staticmethod
    def list_available_models() -> list:
        """
        Return list of all models for the UI dropdown.
        """
        models = []
        for key, config in MODEL_REGISTRY.items():
            base_exists = os.path.exists(config["base_path"])
            adapter_exists = (
                not config["use_adapter"]
                or (
                    config.get("adapter_path")
                    and os.path.exists(config["adapter_path"])
                )
            )

            models.append({
                "key": key,
                "display_name": config["display_name"],
                "description": config["description"],
                "vram_gb": config["vram_gb"],
                "available": base_exists and adapter_exists,
            })
        return models


# =========================================================================
# Test
# =========================================================================
