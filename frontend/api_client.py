"""
api_client.py — Backend API Client
===================================
Connects the Streamlit frontend to the FastAPI backend.
Handles all HTTP communication, error handling, and model switching.
"""

import os
import requests

API_BASE = os.getenv("SAS2PY_API", "http://localhost:8000")

# Map UI display names to model registry keys
MODEL_MAP = {
    "DeepSeek 6.7B": "deepseek-6.7b-merged",
    "Qwen 1.5B": "qwen-1.5b-v6-merged",
    "Llama 3.1 8B": "llama-8b-merged",
}

REQUEST_TIMEOUT = 300  # 5 minutes


def health_check():
    """Check if the backend API is running and initialized."""
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=10)
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


def switch_model(model_label: str) -> dict:
    """Switch the active model on the backend."""
    model_key = MODEL_MAP.get(model_label)
    if not model_key:
        return {"status": "error", "message": f"Unknown model: {model_label}"}
    try:
        resp = requests.post(
            f"{API_BASE}/api/switch-model",
            json={"model_key": model_key},
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code == 200:
            return resp.json()
        return {"status": "error", "message": resp.json().get("detail", "Switch failed")}
    except requests.exceptions.ConnectionError:
        return {"status": "error", "message": "Cannot connect to backend. Is the API running?"}
    except requests.exceptions.Timeout:
        return {"status": "error", "message": "Model switch timed out"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_current_model() -> str:
    """Get the currently active model label."""
    try:
        resp = requests.get(f"{API_BASE}/api/models", timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            current_key = data.get("current_model")
            for label, key in MODEL_MAP.items():
                if key == current_key:
                    return label
        return None
    except Exception:
        return None


def translate(sas_code: str) -> dict:
    """Send SAS code to the backend for translation."""
    try:
        resp = requests.post(
            f"{API_BASE}/api/translate",
            json={"sas_code": sas_code},
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code == 200:
            return resp.json()
        elif resp.status_code == 503:
            return {
                "python_code": "# Backend not initialized yet. Please wait...",
                "success": False, "warnings": [], "rag_examples_used": 0,
                "processing_time_ms": 0, "audit_log_id": 0,
                "error_message": "Service not initialized",
            }
        else:
            detail = resp.json().get("detail", f"HTTP {resp.status_code}")
            return {
                "python_code": f"# Error: {detail}",
                "success": False, "warnings": [], "rag_examples_used": 0,
                "processing_time_ms": 0, "audit_log_id": 0,
                "error_message": detail,
            }
    except requests.exceptions.ConnectionError:
        return {
            "python_code": (
                "# Cannot connect to backend.\n"
                "# Start the API: uvicorn backend.main:app --reload --port 8000"
            ),
            "success": False, "warnings": [], "rag_examples_used": 0,
            "processing_time_ms": 0, "audit_log_id": 0,
            "error_message": "Connection refused",
        }
    except requests.exceptions.Timeout:
        return {
            "python_code": "# Translation timed out. Try with shorter SAS code.",
            "success": False, "warnings": [], "rag_examples_used": 0,
            "processing_time_ms": 0, "audit_log_id": 0,
            "error_message": "Timeout",
        }
    except Exception as e:
        return {
            "python_code": f"# Unexpected error: {e}",
            "success": False, "warnings": [], "rag_examples_used": 0,
            "processing_time_ms": 0, "audit_log_id": 0,
            "error_message": str(e),
        }


def submit_feedback(audit_log_id: int, helpful: bool, comment: str = None) -> dict:
    """Submit user feedback for a translation."""
    try:
        resp = requests.post(
            f"{API_BASE}/api/feedback",
            json={"translation_id": audit_log_id, "helpful": helpful, "comment": comment},
            timeout=30,
        )
        if resp.status_code == 200:
            return resp.json()
        return {"status": "error", "message": resp.json().get("detail", "Failed")}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_stats() -> dict:
    """Get system statistics from the backend."""
    try:
        resp = requests.get(f"{API_BASE}/api/stats", timeout=10)
        if resp.status_code == 200:
            return resp.json()
        return {}
    except Exception:
        return {}

# API client module by Basavraj Kotrashetti
