# Architecture Documentation

## Overview

SAS2Py implements a **4-layer architecture** designed for clear separation of concerns, testability, and ease of deployment. Each layer has a single responsibility and communicates with adjacent layers through well-defined interfaces.

## Layer Architecture

### Layer 1: Presentation (Streamlit UI)

The frontend is a Streamlit web application (`frontend/app.py`) that provides:

- SAS code input via text area or `.sas` file upload
- Model selection dropdown (Qwen 1.5B, DeepSeek 6.7B, Llama 3.1 8B)
- Real-time translation with syntax validation feedback
- Python code output with download capability
- User feedback collection (thumbs up/down with optional comments)
- System metrics display (processing time, RAG examples used)

The frontend communicates with the backend exclusively through REST API calls via `frontend/api_client.py`. It has no direct database access or model loading.

### Layer 2: Business Logic (FastAPI)

The core translation logic resides in `backend/services/`. The API layer (`backend/api/routes.py`) acts as a thin controller, delegating all business logic to the service layer.

**Service Components:**

| Service | File | Responsibility |
|---------|------|---------------|
| Translation Service | `translation_service.py` | Orchestrates the 5-step pipeline |
| Model Service | `model_service.py` | Manages LLM loading, switching, inference |
| RAG Service | `rag_service.py` | Hybrid vector + full-text retrieval |
| Post-Processor | `post_processor.py` | 8-step output cleaning pipeline |
| Validator | `validator.py` | AST-based syntax validation |
| Dependency Analyzer | `dependency_analyzer.py` | SAS feature detection and warnings |

### Layer 3: Persistence

The persistence layer (`backend/database/`) manages all database interactions:

- `connection.py` — PostgreSQL connection pool management
- `queries.py` — All SQL queries encapsulated in `QueryLayer` class

No raw SQL exists outside this layer. Business logic services access data exclusively through `QueryLayer` static methods.

### Layer 4: Database (PostgreSQL + pgvector)

Three tables support the application:

| Table | Purpose |
|-------|---------|
| `code_translations` | RAG examples with 768-dim vector embeddings and tsvector for full-text search |
| `audit_logs` | Translation history with model used, processing time, success status |
| `feedback` | User ratings linked to audit log entries |

## Translation Pipeline

When a user submits SAS code, the Translation Service orchestrates five steps:

**Step 1 — Dependency Analysis:** The Dependency Analyzer scans for custom macros, macro variables, library references, file paths, remote execution wrappers (rsubmit), and specialized PROCs. Detected dependencies generate warnings returned to the user.

**Step 2 — RAG Retrieval:** The RAG Service performs hybrid search. First, it normalizes the input (stripping rsubmit wrappers). Then it generates a 768-dim embedding and runs both a pgvector cosine similarity search and a PostgreSQL full-text search. Results are merged, deduplicated, and the top-K examples are returned.

**Step 3 — Prompt Construction:** Based on the active model's configuration, either a "full" prompt (complete examples for 7B+ models) or a "full2ex" prompt (2 truncated examples optimized for 1.5B models at ~406 tokens) is built.

**Step 4 — LLM Generation:** The Model Service runs inference with model-specific parameters (temperature, repetition penalty, max tokens). If post-processing is enabled in the model config, the output passes through the Post-Processor.

**Step 5 — Validation:** The Validator checks the generated Python code using AST parsing, detects missing imports, and scans for residual SAS syntax.

## Model Registry

The Model Service uses a registry pattern (`MODEL_REGISTRY` dict) where each model defines its own configuration:

```python
"qwen-1.5b-v6-merged": {
    "display_name": "Qwen2.5-Coder 1.5B (v6 Fine-tuned, Merged)",
    "base_path": "models/qwen_v6_merged",
    "rag_strategy": "full2ex",      # Prompt strategy
    "rag_top_k": 2,                 # Number of RAG examples
    "max_new_tokens": 1024,
    "post_processing": True,         # Enable 8-step cleaning
    "repetition_penalty": 1.1,
    "temperature": 0.2,
}
```

This design allows adding new models by adding a registry entry — no code changes needed in the pipeline.

## Post-Processing Pipeline

The 8-step cleaning pipeline addresses common LLM output issues:

1. **Truncate at FIM tokens** — removes model artifacts like `<|fim_middle|>`, `<|endoftext|>`
2. **Remove SAS code leaks** — strips residual `proc`, `run;`, `%macro` lines
3. **Remove trailing incomplete lines** — handles truncated generation
4. **Clean blank lines** — collapses multiple blank lines
5. **Extract from prompt echoes** — handles models that echo the prompt
6. **Remove markdown code fences** — strips ` ```python ``` ` wrappers
7. **Remove preamble** — strips non-code text before actual Python code
8. **Remove trailing explanations** — strips "Note: This translation..." text

Impact measured in experiments: syntax validity improved from 70% to 95%, CodeBLEU from 0.3058 to 0.3730.

## Configuration

All configuration is centralized in `backend/config.py`, loaded from environment variables via `.env`. No hardcoded credentials or connection strings exist in service code.

## Data Flow Diagram

```
User (Browser)
    │
    ▼
Streamlit UI ──HTTP──▶ FastAPI ──▶ Translation Service
    ▲                                    │
    │                          ┌─────────┼─────────┐
    │                          ▼         ▼         ▼
    │                    Dependency   RAG Service  Model Service
    │                    Analyzer         │            │
    │                                     ▼            ▼
    │                               PostgreSQL    LLM (GPU)
    │                               + pgvector
    │                          ┌─────────┼─────────┐
    │                          ▼         ▼         ▼
    │                    Post-Processor  Validator  Audit Log
    │                          │
    └──────────────────────────┘
              Response (Python code + metadata)
```
