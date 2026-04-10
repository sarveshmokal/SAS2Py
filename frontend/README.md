# Frontend — Streamlit Web Interface

## Overview

The SAS2Py frontend is a Streamlit-based web application that provides an interactive interface for translating SAS code to Python. It communicates with the FastAPI backend via HTTP requests through the `api_client.py` module.

## Files

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit application — SAS code input area, model selector sidebar, translation output display, file upload (.sas/.txt), feedback buttons, backend health indicator |
| `api_client.py` | HTTP client module — handles all communication with the FastAPI backend using the `SAS2PY_API` environment variable for endpoint configuration |
| `Dockerfile` | Docker container definition — packages the Streamlit app for production deployment with all dependencies |

## Features

- SAS code input via text area or file upload (.sas, .txt)
- Model selector dropdown (Qwen 1.5B, DeepSeek 6.7B, Llama 3.1 8B)
- Real-time model switching with status indicator
- Python code output with syntax highlighting
- Backend health check indicator ("Backend Online" / "Backend Offline")
- Translation feedback buttons (thumbs up / thumbs down)
- Copy-to-clipboard for translated Python code

## Running Locally (Development)

If the backend is running on the same machine:

```bash
cd SAS2Py
source venv/bin/activate
streamlit run frontend/app.py
```

Opens at `http://localhost:8501`. The frontend defaults to `http://localhost:8000` for the backend API.

## Running with Docker (Production)

Build and run the Docker container:

```bash
docker build -t sas2py-frontend frontend/

docker run -d \
  --name sas2py-frontend \
  -p 8501:8501 \
  -e SAS2PY_API=https://your-tunnel-url.trycloudflare.com \
  --restart unless-stopped \
  sas2py-frontend
```

Open `http://localhost:8501` in your browser.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SAS2PY_API` | `http://localhost:8000` | Backend API URL. Set to Cloudflare tunnel URL when running inside Docker. |

## Architecture

```
User's Browser
    ↓
Streamlit UI (app.py, port 8501)
    ↓ api_client.py
FastAPI Backend (port 8000)
    ↓
AI Model → Python Translation
```

## Dependencies

- streamlit
- requests

All dependencies are installed automatically via `requirements.txt` (local) or `Dockerfile` (Docker).

## Developed By

Initial Streamlit interface developed by **Kotrashetti Basavraj Chandrashekar** (Frontend Developer). Finalized and deployed by Sarvesh Uday Mokal.
