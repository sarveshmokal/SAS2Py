# Architecture Diagrams

This folder contains the evolution of the SAS2Py system architecture, from initial concept to final implementation.

## Architecture Evolution

| # | Diagram | Stage | Description |
|---|---------|-------|-------------|
| 01 | `01_base_architecture.png` | Initial Concept | Two-part design: Part 1 (Knowledge Creation) covers the fine-tuning pipeline with RAG Pipeline A for data pre-processing and embedding. Part 2 (Real-Time Users) shows the inference flow with security/orchestration layers, vector search, and anonymization. This was the Deutsche Bank-facing architecture showing the full enterprise vision. |
| 02 | `02_high_level_design.png` | HLD | Production-grade design with Nginx reverse proxy, Docker internal network, Redis message broker, Celery workers for async processing, Ollama for LLM inference, and PostgreSQL with pgvector. Shows the containerized microservices approach. |
| 03 | `03_low_level_design.jpg` | LLD Blueprint | Detailed component-level design showing ClientRouter → AuthService → Redis_Broker → Celery_Task_Manager → RAG_Engine → Ollama_Inference flow, with database tables (User_Table, Job_Tracker_Table, RAG_Chunks_pgvector). |
| 04 | `04_database_schema.png` | Database Schema | Entity relationship diagram: USERS (1→N) JOBS, with RAG_CHUNKS accessed via programmatic vector search. Shows the data model for job tracking and RAG storage. |
| 05 | `05_final_layered_architecture.pptx` | **Final Architecture (Current)** | The 4-layer architecture that was actually built: Presentation (Streamlit) → Business Logic (FastAPI + Services) → Persistence (Connection Pool + Query Layer) → Database (PostgreSQL + pgvector). This is the definitive architecture diagram for the project. |
| 06 | `architecture.png` | Previous Version | Earlier exported version of the layered architecture. Superseded by `05_final_layered_architecture.pptx` which is the improved and final version. |

## Design Decisions

The architecture evolved from a complex microservices design (HLD with Redis, Celery, Nginx, Ollama) to a simpler but effective monolithic approach. Key reasons:

1. **Removed Redis + Celery:** Async job queuing adds complexity without benefit for a PoC where translations take 2–15 seconds. Synchronous request-response is simpler and sufficient.
2. **Removed Ollama:** Direct PyTorch/Transformers inference gives more control over model loading, quantization, and hot-swapping than an Ollama container.
3. **Removed Nginx:** Cloudflare tunnel handles SSL termination and routing. No need for a separate reverse proxy.
4. **Removed Auth layer:** Not needed for a university PoC. Can be added later for production deployment.
5. **Kept PostgreSQL + pgvector:** The RAG storage layer remained unchanged from the original design — it proved effective throughout development.
