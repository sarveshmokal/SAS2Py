# Deployment Guide

SAS2Py can be deployed in two ways depending on your infrastructure.

---

## How Frontend ↔ Backend Communication Works

The frontend (Streamlit) and backend (FastAPI) are **two separate processes**. They communicate over HTTP:

```
User Browser → Streamlit (port 8501) → HTTP requests → FastAPI (port 8000) → GPU + Database
```

The frontend uses `frontend/api_client.py` to make REST API calls. The backend URL is configured via the `SAS2PY_API` environment variable. This is the **only** connection between frontend and backend — they share no code at runtime.

---

## Mode 1: Local Development (Everything on One Machine)

Both processes run on the same machine. Frontend connects to `localhost:8000`.

```bash
# Terminal 1 — Start backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Start frontend
streamlit run frontend/app.py --server.port 8501

# Frontend automatically connects to http://localhost:8000
```

**When to use:** Local development, testing, single-user demos.

---

## Mode 2: Docker Frontend + Remote Backend (Production)

The backend runs on a GPU server (e.g., university JupyterHub). The frontend runs as a Docker container managed by Portainer.io, accessible to users anywhere.

### Architecture

```
Users (anywhere)
    │
    ▼
Docker Container (Streamlit)        ← Portainer.io manages this
    │  SAS2PY_API = https://your-tunnel-url
    ▼
LocalTunnel / Cloudflare Tunnel     ← Exposes backend to internet
    │
    ▼
JupyterHub Server (FastAPI + GPU)   ← Has the models and database
```

### Step 1: Start the Backend on the GPU Server

SSH or open a terminal on your JupyterHub server:

```bash
cd ~/vault/SAS2Py

# Start PostgreSQL (if not running)
sudo service postgresql start

# Start the backend
nohup uvicorn backend.main:app --host 0.0.0.0 --port 8000 &
```

### Step 2: Expose the Backend via Tunnel

The backend needs a public URL so the Docker container can reach it.

**Option A — LocalTunnel:**
```bash
lt --port 8000 --subdomain sas2py-srh
# Gives you: https://sas2py-srh.loca.lt
```

**Option B — Cloudflare Tunnel:**
```bash
cloudflared tunnel --url http://localhost:8000
# Gives you: https://random-name.trycloudflare.com
```

Note the URL — you'll need it for the next step.

### Step 3: Deploy Frontend via Portainer

1. Log into your Portainer.io dashboard
2. Go to **Stacks** → **Add Stack**
3. Paste the contents of `docker-compose.yml`
4. Set the environment variable:
   ```
   SAS2PY_API=https://sas2py-srh.loca.lt
   ```
   (Replace with your actual tunnel URL from Step 2)
5. Click **Deploy the stack**

Alternatively, build and run the Docker image manually:

```bash
# Build the frontend image
cd frontend
docker build -t sas2py-frontend .

# Run it with the backend URL
docker run -d \
  --name sas2py-frontend \
  -p 8501:8501 \
  -e SAS2PY_API=https://sas2py-srh.loca.lt \
  sas2py-frontend
```

### Step 4: Access the Application

Open your browser and go to:
- **If using Portainer:** The URL Portainer exposes for port 8501
- **If running Docker directly:** `http://server-ip:8501`

---

## Important: When the Tunnel URL Changes

LocalTunnel URLs can change when the tunnel restarts. When this happens:

1. Start a new tunnel on the backend server
2. Update the `SAS2PY_API` environment variable in Portainer
3. Restart the frontend container

To avoid this, use Cloudflare Tunnel with a fixed subdomain, or use a reverse proxy with a stable domain.

---

## Environment Variables Reference

| Variable | Default | Used By | Description |
|----------|---------|---------|-------------|
| `SAS2PY_API` | `http://localhost:8000` | Frontend | Backend API URL |
| `DB_HOST` | `localhost` | Backend | PostgreSQL host |
| `DB_PORT` | `5432` | Backend | PostgreSQL port |
| `DB_NAME` | `sas_translator` | Backend | Database name |
| `DB_USER` | `postgres` | Backend | Database user |
| `DB_PASSWORD` | (none) | Backend | Database password |
| `DEFAULT_MODEL` | `qwen-1.5b-v6-merged` | Backend | Model to load on startup |
| `LOG_LEVEL` | `INFO` | Backend | Logging verbosity |

---

## Port Summary

| Service | Port | Protocol |
|---------|------|----------|
| FastAPI backend | 8000 | HTTP |
| Streamlit frontend | 8501 | HTTP |
| PostgreSQL | 5432 | TCP |
