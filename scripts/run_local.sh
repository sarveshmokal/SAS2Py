#!/bin/bash
# ================================================================
# run_local.sh -- Start both backend and frontend locally
# ================================================================
# Usage:
#   bash scripts/run_local.sh
#
# Prerequisites:
#   1. pip install -r requirements.txt
#   2. cp .env.example .env (edit DB_USER and DB_PASSWORD)
#   3. Database set up: bash scripts/setup_database.sh
#   4. Data loaded: python scripts/load_data.py
#   5. At least one model in models/ directory
#
# This script starts:
#   - FastAPI backend on port 8000
#   - Streamlit frontend on port 8501
#
# Press Ctrl+C to stop both.
# ================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "================================================================"
echo "  SAS2Py -- Local Development Startup"
echo "================================================================"
echo ""

# Check .env exists
if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo "ERROR: .env file not found."
    echo "Run: cp .env.example .env"
    echo "Then edit DB_USER and DB_PASSWORD in .env"
    exit 1
fi

# Check Python
if ! command -v python &> /dev/null; then
    echo "ERROR: Python not found. Install Python 3.11+."
    exit 1
fi

# Check requirements
python -c "import fastapi" 2>/dev/null || {
    echo "ERROR: Dependencies not installed."
    echo "Run: pip install -r requirements.txt"
    exit 1
}

# Check database connection
python -c "
import psycopg2, os
from dotenv import load_dotenv
load_dotenv('$PROJECT_DIR/.env')
conn = psycopg2.connect(
    dbname=os.getenv('DB_NAME', 'sas_translator'),
    user=os.getenv('DB_USER'),
    password=os.getenv('DB_PASSWORD'),
    host=os.getenv('DB_HOST', 'localhost'),
    port=os.getenv('DB_PORT', '5432')
)
conn.close()
print('Database: OK')
" 2>/dev/null || {
    echo "WARNING: Cannot connect to database."
    echo "Make sure PostgreSQL is running and .env credentials are correct."
    echo "Continuing anyway (translations will work, RAG may fail)..."
    echo ""
}

# Check for models
MODEL_DIR="$PROJECT_DIR/models"
if [ -d "$MODEL_DIR/qwen_v6_merged" ] || [ -d "$MODEL_DIR/deepseek_merged" ] || [ -d "$MODEL_DIR/llama_8b_merged" ]; then
    echo "Models: Found"
else
    echo "WARNING: No models found in models/ directory."
    echo "Download models: python scripts/download_models.py --model qwen-1.5b"
    echo "Continuing anyway (backend will start but translations will fail)..."
    echo ""
fi

echo ""
echo "Starting backend on http://localhost:8000 ..."
cd "$PROJECT_DIR"
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# Wait for backend to be ready
echo "Waiting for backend to initialize..."
for i in $(seq 1 60); do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "Backend ready!"
        break
    fi
    if [ $i -eq 60 ]; then
        echo "WARNING: Backend did not respond within 60 seconds."
        echo "Check logs above for errors."
    fi
    sleep 2
done

echo ""
echo "Starting frontend on http://localhost:8501 ..."
streamlit run frontend/app.py --server.port 8501 --server.headless true &
FRONTEND_PID=$!

echo ""
echo "================================================================"
echo "  SAS2Py is running!"
echo ""
echo "  Backend:  http://localhost:8000"
echo "  Frontend: http://localhost:8501"
echo "  Swagger:  http://localhost:8000/docs"
echo ""
echo "  Press Ctrl+C to stop both services."
echo "================================================================"

# Trap Ctrl+C to clean up both processes
cleanup() {
    echo ""
    echo "Shutting down..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    wait $BACKEND_PID 2>/dev/null
    wait $FRONTEND_PID 2>/dev/null
    echo "Stopped."
}

trap cleanup SIGINT SIGTERM

# Wait for either process to exit
wait
