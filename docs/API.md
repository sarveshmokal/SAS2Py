# API Documentation

Base URL: `http://localhost:8000`

Interactive docs available at: `http://localhost:8000/docs` (Swagger UI)

---

## Health Check

```
GET /health
```

Returns the current status of the API and loaded model.

**Response (200):**
```json
{
  "status": "healthy",
  "initialized": true,
  "model_info": {
    "model_name": "Qwen2.5-Coder 1.5B (v6 Fine-tuned, Merged)",
    "model_key": "qwen-1.5b-v6-merged",
    "device": "cuda",
    "loaded": true,
    "rag_strategy": "full2ex",
    "post_processing": true,
    "gpu_memory_used_gb": 2.85
  }
}
```

---

## Translate SAS to Python

```
POST /api/translate
```

Translates SAS code to Python using the currently active model.

**Request Body:**
```json
{
  "sas_code": "proc sort data=mydata; by name; run;"
}
```

**Response (200):**
```json
{
  "python_code": "import pandas as pd\n\nmydata = mydata.sort_values(by='name').reset_index(drop=True)",
  "success": true,
  "warnings": [],
  "rag_examples_used": 2,
  "processing_time_ms": 1250,
  "audit_log_id": 42,
  "error_message": null
}
```

**Response (503):** Service not initialized yet.

**Fields:**
- `success` — `true` if the generated Python code passes syntax validation
- `warnings` — List of dependency warnings and validation notices
- `rag_examples_used` — Number of similar examples retrieved from the database
- `audit_log_id` — ID for submitting feedback on this translation

---

## List Available Models

```
GET /api/models
```

Returns all registered models with their availability status.

**Response (200):**
```json
{
  "models": [
    {
      "key": "qwen-1.5b-v6-merged",
      "display_name": "Qwen2.5-Coder 1.5B (v6 Fine-tuned, Merged)",
      "description": "BEST: v6 merged (100% syntax, 62.49% CodeBLEU)",
      "vram_gb": 2.9,
      "available": true
    },
    {
      "key": "deepseek-6.7b-merged",
      "display_name": "DeepSeek Coder 6.7B (Fine-tuned, Merged)",
      "description": "DeepSeek Coder 6.7B base, fine-tuned & merged for SAS2Py",
      "vram_gb": 13.0,
      "available": true
    },
    {
      "key": "llama-8b-merged",
      "display_name": "Llama 3.1 8B Instruct (Fine-tuned, Merged)",
      "description": "Llama 3.1 8B Instruct, fine-tuned & merged",
      "vram_gb": 16.0,
      "available": true
    }
  ],
  "current_model": "qwen-1.5b-v6-merged"
}
```

---

## Switch Model

```
POST /api/switch-model
```

Hot-swap the active model. Unloads the current model from GPU memory and loads the new one. Takes 5–30 seconds depending on model size.

**Request Body:**
```json
{
  "model_key": "deepseek-6.7b-merged"
}
```

**Response (200):**
```json
{
  "status": "success",
  "model_info": {
    "model_name": "DeepSeek Coder 6.7B (Fine-tuned, Merged)",
    "model_key": "deepseek-6.7b-merged",
    "device": "cuda",
    "loaded": true
  },
  "message": "Switched to DeepSeek Coder 6.7B (Fine-tuned, Merged)"
}
```

**Response (400):** Unknown model key or model files not found on disk.

---

## Submit Feedback

```
POST /api/feedback
```

Submit user feedback for a translation. The `translation_id` comes from the `audit_log_id` field of a translate response.

**Request Body:**
```json
{
  "translation_id": 42,
  "helpful": true,
  "comment": "Correct translation, good variable naming"
}
```

**Response (200):**
```json
{
  "feedback_id": 15,
  "status": "saved"
}
```

---

## System Statistics

```
GET /api/stats
```

Returns aggregate statistics about the RAG database and user feedback.

**Response (200):**
```json
{
  "rag_categories": [
    {"category": "macro", "count": 45},
    {"category": "proc_sql", "count": 32},
    {"category": "data_step", "count": 28}
  ],
  "feedback": {
    "thumbs_up": 12,
    "thumbs_down": 3,
    "total": 15
  },
  "model_info": {
    "model_name": "Qwen2.5-Coder 1.5B (v6 Fine-tuned, Merged)",
    "device": "cuda",
    "loaded": true
  }
}
```
