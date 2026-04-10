# Notebooks

Jupyter notebooks documenting the server setup, testing, and deployment workflow.
Numbered sequentially to show the order of operations.

## Notebooks

| # | Notebook | Purpose |
|---|----------|---------|
| 01 | setup_server | Server environment setup and database initialization |
| 02 | code_verification | Code review, port checks, configuration verification |
| 03 | run_backend | Pre-flight checks and FastAPI backend startup |
| 04 | health_test | API health check and test translation request |
| 05 | local_tunnel | LocalTunnel setup for external access |
| 06 | api_test | Full API endpoint testing through the tunnel |
| 07 | tunnel_package | Cloudflare tunnel setup (replaced LocalTunnel) |
| 08 | run_checklist | Quick restart checklist for daily operations |

## Note

These notebooks were used during development on the SRH University
JupyterHub server (NVIDIA H200 NVL, 141 GB VRAM). They contain
server-specific paths and commands that may need adjustment for
other environments.
