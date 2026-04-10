# Frequently Asked Questions

## General

**Q: What is SAS2Py?**
SAS2Py is an AI-powered tool that translates legacy SAS analytics code into modern Python using fine-tuned Large Language Models and Retrieval-Augmented Generation (RAG).

**Q: Who is this tool for?**
Data teams migrating from SAS to Python, particularly in enterprise environments like banking and finance where large SAS codebases exist.

**Q: Can it translate any SAS code?**
It works best with common SAS constructs: PROC SQL, PROC SORT, DATA steps, macros, PROC EXPORT/IMPORT, and PROC MEANS/FREQ. Complex statistical procedures (e.g., PROC GLM, PROC MIXED) and SAS/IML are not well-supported yet.

**Q: Does it produce production-ready Python code?**
The generated code passes syntax validation but should be reviewed before production use. The tool is designed to accelerate migration, not replace code review.

---

## Models

**Q: Which model should I use?**
Start with **Qwen 1.5B** — it's the fastest, uses the least GPU memory (~3 GB), and has the highest syntax validity rate (100%). For complex translations, try DeepSeek 6.7B or Llama 8B.

**Q: Can I use this without a GPU?**
Yes, the system falls back to CPU automatically. However, translations will take minutes instead of seconds. Only the Qwen 1.5B model is practical on CPU.

**Q: Why are there three models?**
Different models have different strengths. Qwen 1.5B is fast and reliable for simple translations. DeepSeek 6.7B handles more complex code patterns. Llama 8B can generate more natural code comments and documentation. Users can switch between them at runtime.

**Q: Can one SAS code produce more than one Python translation?**
Yes — different models may produce different but equally valid translations. For example, a PROC SQL query might be translated as raw SQL via `pandas.read_sql()` by one model and as a pure pandas chain by another. Both are correct. The system currently returns one translation per request, but comparing outputs across models is a planned feature.

**Q: Why does DeepSeek sometimes generate PySpark code?**
DeepSeek Coder was pre-trained on a large corpus including PySpark. We mitigate this with a `force_pandas` instruction prepended to the prompt. If PySpark still appears, switch to Qwen or Llama.

---

## RAG (Retrieval-Augmented Generation)

**Q: What is RAG and why is it needed?**
RAG retrieves similar SAS→Python translation examples from a database and includes them in the prompt. This gives the model concrete examples of the coding style and patterns expected, significantly improving translation quality.

**Q: How many examples are in the database?**
164 curated SAS→Python translation pairs derived from real Deutsche Bank analytics workflows.

**Q: Does every translation use RAG?**
By default, yes — the system retrieves 2–3 similar examples for each translation. However, not every translation benefits from RAG. Simple constructs like `proc sort` are well-known to the models already, and RAG examples can sometimes introduce noise.

**Q: What is the hybrid RAG approach?**
The system combines two search methods: vector similarity search (pgvector cosine distance on 768-dim embeddings) and PostgreSQL full-text search (tsvector keyword matching). Results are merged and deduplicated, providing better coverage than either method alone.

---

## Deployment

**Q: Why does the tunnel URL keep changing?**
Cloudflare quick tunnels generate a random URL each time. For a permanent URL, set up a Cloudflare named tunnel with your own domain (free). See `docs/DEPLOYMENT.md`.

**Q: Can I run both frontend and backend on the same machine?**
Yes — that's the simplest setup. Set `SAS2PY_API=http://localhost:8000` in `.env` and run both processes. No tunnel needed.

**Q: How do I keep the backend running after closing the terminal?**
Use `nohup`:
```bash
nohup python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 > /tmp/sas2py.log 2>&1 &
```

**Q: What happens if two users switch models at the same time?**
The system uses thread-safe locking. The second request waits for the first to complete — no crashes, no corrupted output.

---

## Dataset

**Q: What format is the training data in?**
JSON files with `instruction`, `input` (SAS code), and `output` (Python code) fields. Compatible with standard fine-tuning frameworks.

**Q: How were the translations created?**
Team members manually wrote Python equivalents for real SAS code samples from Deutsche Bank. Each pair was validated for correctness.

**Q: Can I add my own translation examples?**
Yes — add examples to `training/datasets/training.json` in the same format, then run `python scripts/load_data.py` to regenerate embeddings and reload the database.

---

## Technical

**Q: What Python version is required?**
Python 3.11 or higher. Tested on Python 3.12.

**Q: What database is needed?**
PostgreSQL 16+ with the pgvector extension for vector similarity search.

**Q: How do I update the `.env` file?**
Only `DB_USER` and `DB_PASSWORD` are required changes. All other values have working defaults. See the README for details.

**Q: What does the post-processor do?**
It runs an 8-step cleaning pipeline on the model's raw output: removing FIM tokens, SAS code leaks, prompt echoes, markdown fences, preamble text, and trailing explanations. This improved syntax validity from ~70% to 95%.
