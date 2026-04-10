# Setup Guide

Step-by-step instructions for setting up SAS2Py on your machine.

## Prerequisites

### System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Python | 3.11+ | 3.12 |
| PostgreSQL | 15+ with pgvector | 16 with pgvector |
| CUDA Drivers | 12.1+ | 12.4+ |
| System RAM | 8 GB | 16 GB |
| Operating System | Linux, macOS, Windows | Ubuntu 22.04+ / Windows 11 |

### Per-Model Hardware Requirements

You only need to install the model(s) you plan to use. Models are loaded one at a time — you do **not** need enough VRAM for all three simultaneously.

**Qwen2.5-Coder 1.5B (v6 Fine-tuned) — Recommended for getting started**
| Resource | Requirement |
|----------|-------------|
| GPU VRAM | ~3 GB |
| Disk Space | ~2.9 GB (1 safetensors file) |
| Inference Speed | ~2–4 seconds per translation |
| CPU Feasible? | Yes, but slower (~30–60 seconds) |

**DeepSeek Coder 6.7B (Fine-tuned)**
| Resource | Requirement |
|----------|-------------|
| GPU VRAM | ~13 GB |
| Disk Space | ~13 GB (3 safetensors shards) |
| Inference Speed | ~5–10 seconds per translation |
| CPU Feasible? | Not recommended |

**Llama 3.1 8B Instruct (Fine-tuned)**
| Resource | Requirement |
|----------|-------------|
| GPU VRAM | ~16 GB |
| Disk Space | ~15 GB (4 safetensors shards) |
| Inference Speed | ~8–15 seconds per translation |
| CPU Feasible? | Not recommended |

**Total disk space if all three models are installed:** ~31 GB

### Additional Disk Space

| Component | Size |
|-----------|------|
| Python dependencies (venv) | ~4 GB |
| PostgreSQL database (164 examples + embeddings) | ~50 MB |
| Repository code | ~1 MB |
| Sentence Transformer embedding model (auto-downloaded) | ~420 MB |

## 1. Clone the Repository

```bash
git clone https://github.com/SRH-Heidelberg-University-ADSA/SAS2Py.git
cd SAS2Py
```

## 2. Python Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

**Note on PyTorch:** If you need CUDA support, install PyTorch separately first:
```bash
# For CUDA 12.4
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

## 3. Environment Configuration

```bash
cp .env.example .env
```

Edit `.env` with your settings:
```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=sas_translator
DB_USER=postgres
DB_PASSWORD=your_secure_password
DEFAULT_MODEL=qwen-1.5b-v6-merged
```

## 4. Database Setup

### Option A: Automated Setup
```bash
bash scripts/setup_database.sh
```

### Option B: Manual Setup
```bash
# Create database
createdb sas_translator

# Enable pgvector
psql sas_translator -c "CREATE EXTENSION IF NOT EXISTS vector;"

# Apply schema
psql sas_translator -f database/migrations/001_initial_schema.sql

# Add extended columns
psql sas_translator -c "ALTER TABLE code_translations ADD COLUMN IF NOT EXISTS sas_category TEXT;"
psql sas_translator -c "ALTER TABLE code_translations ADD COLUMN IF NOT EXISTS complexity TEXT;"
psql sas_translator -c "ALTER TABLE code_translations ADD COLUMN IF NOT EXISTS sas_code_tsv TSVECTOR;"
psql sas_translator -c "ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS model_used TEXT;"
psql sas_translator -c "ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS rag_examples_used INTEGER;"
psql sas_translator -c "ALTER TABLE feedback ADD COLUMN IF NOT EXISTS comment TEXT;"
```

## 5. Load Training Data

```bash
python scripts/load_data.py
```

This generates embeddings for all 164 training examples and inserts them into the `code_translations` table. Takes approximately 30 seconds.

## 6. Model Setup

Models are not included in the repository due to their size (~31 GB total). You have three options:

### Option A: Download Base Models (Quickest Start)
```bash
# Download smallest model (~3 GB)
python scripts/download_models.py --model qwen-1.5b

# Or download all base models (~31 GB)
python scripts/download_models.py --model all
```

**Note:** Base models work but fine-tuned models produce better translations.

### Option B: University Server (If You Have Access)
```bash
# From the JupyterHub server, copy the models directory:
scp -r jovyan@server:/home/jovyan/vault/SAS2Py/backend/models/* models/
```

### Option C: Contact Project Team
Reach out to the project team for access to the fine-tuned model weights. See `models/model_cards/` for model details.

### Expected Model Directory Structure
```
models/
├── qwen_v6_merged/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── deepseek_merged/
│   ├── config.json
│   ├── model-00001-of-00003.safetensors
│   ├── model-00002-of-00003.safetensors
│   ├── model-00003-of-00003.safetensors
│   └── ...
└── llama_8b_merged/
    ├── config.json
    ├── model-00001-of-00004.safetensors
    └── ...
```

## 7. Start the Application

Open two terminal windows:

**Terminal 1 — API Backend:**
```bash
uvicorn backend.main:app --reload --port 8000
```

**Terminal 2 — Web UI:**
```bash
streamlit run frontend/app.py
```

## 8. Verify Installation

```bash
# Check API health
curl http://localhost:8000/health

# Open Swagger docs
# Visit: http://localhost:8000/docs

# Open web UI
# Visit: http://localhost:8501
```

## Troubleshooting

**"Model not found" error:** Ensure model files are in the `models/` directory and match the paths in `MODEL_REGISTRY` (see `backend/services/model_service.py`).

**Database connection failed:** Verify PostgreSQL is running and `.env` credentials are correct. Test with `psql -h localhost -U postgres -d sas_translator`.

**CUDA out of memory:** Switch to a smaller model in the UI dropdown, or set `DEFAULT_MODEL=qwen-1.5b-v6-merged` in `.env`.

**pgvector not found:** Install the pgvector extension for your PostgreSQL version. See https://github.com/pgvector/pgvector for instructions.

## JupyterHub Setup (University Server)

If running on the university JupyterHub server with GPU access:

```bash
# 1. Open a terminal in JupyterLab
# 2. Navigate to the project
cd ~/vault/SAS2Py

# 3. Run the server startup script
bash scripts/setup_database.sh

# 4. Load data
python scripts/load_data.py

# 5. Start the backend
nohup uvicorn backend.main:app --reload --port 8000 &

# 6. Start the frontend
streamlit run frontend/app.py --server.port 8501
```
