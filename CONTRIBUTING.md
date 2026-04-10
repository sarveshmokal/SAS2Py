# Contributing to SAS2Py

## Project Team and Contributions

| Name | Role | Technologies Used | Contributions |
|------|------|-------------------|---------------|
| **Sarvesh Uday Mokal** | Machine Learning Engineer, MLOps & Backend Developer | FastAPI, PostgreSQL, pgvector, PyTorch, Transformers, PEFT (LoRA), Docker, Portainer.io, Cloudflare Tunnel, Streamlit, Uvicorn, Sentence Transformers | Designed and built the 4-layer backend architecture (FastAPI REST API, 6 service modules, PostgreSQL connection pool). Implemented the hybrid RAG pipeline (pgvector cosine similarity + tsvector full-text search). Evaluated baseline performance of Qwen2.5-Coder-1.5B and CodeLlama-7B (without fine-tuning). Fine-tuned Qwen2.5-Coder 1.5B through 7 LoRA iterations (v1-v7) with response-only label masking. Built the 8-step post-processing pipeline that improved syntax validity from 70% to 95%. Implemented thread-safe model hot-swapping with GPU memory management. Deployed the production system using Docker containers managed via Portainer.io with Cloudflare tunnel for external access. Set up the PostgreSQL database with pgvector extension, wrote all SQL migrations, and built the embedding generation pipeline. Wrote all documentation files and managed the codebase. Created 14 Deutsche Bank SAS benchmark programs and collected translations from all 3 models. Translated 2 complex SAS macro files to Python. |
| **Swathi Chandrashekargiri** | Machine Learning Engineer, Research Analyst | Python (pandas), Hugging Face Transformers, PEFT (LoRA), Docker, Cloudflare, JSON, Microsoft PowerPoint | Evaluated baseline performance of Llama-3.1-8B-Instruct (without fine-tuning). Wrote the Llama 3.1 8B training scripts and fine-tuned the model through 7 LoRA iterations (v1-v7). Compiled all team-contributed SAS-Python pairs into the final JSON corpus (Final_Dataset_PERFECT.json) used for model training. Conducted competitor analysis of 7 existing SAS-to-Python translation tools. Collected and organized related research papers for the project. Conducted API and integration testing of the deployed system. Maintained meeting minutes throughout the project. Performed data cleaning and validation on the translation dataset. Translated 2 SAS files to Python. |
| **Kotrashetti Basavraj Chandrashekar** | Frontend Developer, QA Engineer | Streamlit, Python Requests, Docker, JSON, Hugging Face Transformers | Evaluated baseline performance of CodeGemma (without fine-tuning). Developed the Streamlit web interface (app.py) including the code input area, model selector sidebar, translation output display, and feedback buttons. Built the API client module (api_client.py) for frontend-to-backend HTTP communication. Created the frontend Dockerfile and Docker Compose configuration for containerized deployment. Wrote end-to-end translation pipeline tests. Created model documentation cards for all 3 models (Qwen 1.5B, DeepSeek 6.7B, Llama 8B). Translated 2 SAS files to Python and formatted dataset entries into JSON. |
| **Tanuj Agarwal** | Machine Learning Engineer, Data Curator | Python (pandas), Hugging Face Transformers, PEFT (LoRA), JSON | Evaluated baseline performance of DeepSeek-Coder-6.7B and DeepSeek-Coder-1.3B (without fine-tuning). Collected and aggregated all SAS-Python translation pairs from team members into a unified dataset. Adapted the Qwen training scripts for DeepSeek Coder 6.7B and fine-tuned the model using LoRA. Conducted API and integration testing of the deployed system. Translated 1 SAS file to Python. |
| **Akshata Hate** | Data Analyst & QA | Python (pandas), PostgreSQL, pgvector, pytest, Hugging Face Transformers, Microsoft PowerPoint | Evaluated baseline performance of StarCoder2-3B (without fine-tuning). Set up the PostgreSQL database schema and migrations for the translation system. Implemented the database query layer for RAG search, audit logging, and user feedback. Wrote unit test cases for the validator, post-processor, and dependency analyzer services. Translated 3 SAS files to Python (most individual file contributions to the dataset). Performed data cleaning and validation on translated code pairs. Created the majority of meeting and sprint review presentations used throughout the project. |

**Supervisors:**
- [Prof. Dr. Swati Chandna](https://www.linkedin.com/in/prof-dr-swati-chandna-hshd/), SRH University Heidelberg, Applied Data Science and Analytics
- [Prof. Dr. Ghadeer Mobasher](https://www.linkedin.com/in/ghadeermobasher/), SRH University Heidelberg, Applied Data Science and Analytics

**Industry Partner:** Deutsche Bank AG

**Dataset note:** The original SAS code (13 files) was provided by Deutsche Bank AG. Each team member manually wrote the equivalent Python code for their assigned files. Swathi compiled all pairs into the final JSON corpus, and Tanuj collected the individual contributions from team members.

**Baseline evaluation note:** Before fine-tuning, each team member evaluated one or more base models on the SAS-to-Python translation task to establish baseline performance. This helped identify which models had the strongest starting point for fine-tuning. Results showed Qwen2.5-Coder-1.5B, Llama-3.1-8B, and DeepSeek-6.7B as the top 3 candidates (see figures/evaluation_plots/baseline_comparison.png).

---

## How to Contribute

### Important: Fork-Based Workflow (Required)

All contributors -- especially juniors and the next cohort taking over this project -- MUST work through forks and pull requests. Do NOT push directly to the main branch.

Why: The main branch is the production codebase that powers the live deployment at https://sas2py-translator.app.data-lab.site/. Direct pushes risk breaking the system for all users. Pull requests allow code review before changes are merged.

### Step-by-step guide for new contributors:

Step 1 -- Fork the repository:
  Go to https://github.com/SRH-Heidelberg-University-ADSA/SAS2Py
  Click the "Fork" button (top right) to create your own copy.

Step 2 -- Clone YOUR fork (not the original):
  git clone https://github.com/YOUR_USERNAME/SAS2Py.git
  cd SAS2Py

Step 3 -- Add the original repo as "upstream":
  git remote add upstream https://github.com/SRH-Heidelberg-University-ADSA/SAS2Py.git

Step 4 -- Create a feature branch (never work on main):
  git checkout -b feature/your-feature-name

Step 5 -- Make your changes and commit:
  git add .
  git commit -m "feat: describe what you changed"

Step 6 -- Push to YOUR fork:
  git push origin feature/your-feature-name

Step 7 -- Create a Pull Request:
  Go to your fork on GitHub.
  Click "Compare & pull request".
  Write a clear description of what you changed and why.
  Request review from a project maintainer.

Step 8 -- Keep your fork up to date:
  git checkout main
  git fetch upstream
  git merge upstream/main
  git push origin main

### What NOT to do:

- Do NOT clone the original repo and push directly
- Do NOT push to the main branch under any circumstances
- Do NOT merge your own pull requests without review
- Do NOT commit model weights, secrets, or .env files

### Setting up the development environment

1. Fork and clone (steps above)
2. Follow the setup instructions in `docs/SETUP.md`
3. Run tests to verify: `pytest tests/unit/ -v`

### Code Style

- Python code follows PEP 8 conventions
- Use `black` for formatting: `black .`
- Use `flake8` for linting: `flake8 .`
- All functions and classes must have docstrings
- Type hints are encouraged for function signatures

### Commit Messages

Use clear, descriptive commit messages:
```
feat: add batch translation endpoint
fix: resolve model switch memory leak
docs: update API documentation with feedback endpoint
test: add unit tests for post-processor
```

### Pull Requests

1. Ensure all tests pass: `pytest`
2. Update documentation if you change APIs or add features
3. Keep PRs focused -- one feature or fix per PR
4. Include a clear description of what changed and why

## Adding New Models

To add a new model to the system:

1. Add an entry to `MODEL_REGISTRY` in `backend/services/model_service.py`
2. Place model files in `models/your_model_name/`
3. Add model documentation to `docs/MODEL_CARD.md`
4. Test translation quality with the benchmark dataset
5. Update the frontend MODEL_MAP in `frontend/api_client.py`

## Reporting Issues

Use GitHub Issues to report bugs or suggest features. Include:
- Steps to reproduce (for bugs)
- Expected vs actual behavior
- System information (OS, Python version, GPU)
- Relevant log output

## Contact

For questions about the project, reach out to the project team at SRH University Heidelberg.
