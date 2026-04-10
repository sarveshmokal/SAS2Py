# Troubleshooting

A log of problems encountered during development and deployment, along with their solutions.

---

## 1. Frontend Not Connecting to Backend (Tunnel Issues)

**Problem:** The Streamlit frontend (running in a Docker container via Portainer) could not reach the FastAPI backend on the JupyterHub server. Model switches and translations from the UI appeared to do nothing, or returned connection errors.

**Root Cause:** The frontend container communicates with the backend via the `SAS2PY_API` environment variable. When using Cloudflare quick tunnels, the URL changes every time the tunnel restarts. After a backend restart, the old tunnel URL becomes invalid, but the frontend container still points to it.

**Solution:**
- After every tunnel restart, copy the new URL and update `SAS2PY_API` in the Portainer container environment settings.
- Restart the frontend container after updating the variable.
- For a permanent fix, set up a Cloudflare named tunnel with a fixed domain.

**Lesson Learned:** Always diagnose infrastructure connectivity before assuming code bugs. A CUDA error during model switching was initially thought to be a code issue, but was actually caused by the frontend not being connected to the backend at all.

---

## 2. DeepSeek Generating PySpark Instead of Pandas

**Problem:** The DeepSeek Coder 6.7B model frequently generated PySpark code (`from pyspark.sql import SparkSession`) instead of the expected pandas-based Python code, even when the training data exclusively used pandas.

**Root Cause:** DeepSeek Coder was pre-trained on a large corpus that includes significant PySpark code. The model's prior training created a strong bias toward PySpark for data manipulation tasks, which the fine-tuning on 164 examples was insufficient to fully override.

**Solution:** Added a `force_pandas` flag in the model registry. When enabled, the system prepends an explicit instruction to the prompt:
```python
"# IMPORTANT: Use ONLY pandas (import pandas as pd).\n"
"# NEVER use PySpark, SparkSession, or Spark libraries.\n\n"
```

This is configured per-model in `MODEL_REGISTRY`, so it only applies to DeepSeek without affecting other models.

---

## 3. Server Not Persisting After Closing Notebook

**Problem:** The backend process stops when the JupyterLab terminal or notebook is closed. This means the deployed application goes offline whenever the developer logs out.

**Root Cause:** Processes started in a JupyterLab terminal are child processes of that terminal session. When the terminal closes, all child processes receive a SIGHUP signal and terminate.

**Solution:** Use `nohup` to detach the process from the terminal:
```bash
nohup python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 \
    > /tmp/sas2py_backend.log 2>&1 &
```
This keeps the backend running even after the terminal is closed. Logs are written to `/tmp/sas2py_backend.log` for later inspection.

**Note:** The process will still stop if the JupyterHub server itself is restarted. In that case, the backend needs to be restarted manually.

---

## 4. CUDA Device-Side Assert During Model Switching

**Problem:** Switching between models of different architectures (e.g., Qwen 1.5B to DeepSeek 6.7B) occasionally caused a CUDA device-side assert, crashing the GPU context and requiring a full backend restart.

**Root Cause:** Two contributing factors:
1. **Incomplete GPU memory cleanup:** The original `_unload` method used `del model` + `gc.collect()` + `torch.cuda.empty_cache()`, which doesn't fully release GPU tensors when switching between different model architectures with different vocabulary sizes and embedding dimensions.
2. **Concurrent access:** When two users simultaneously triggered model switches or a switch happened during an active translation, the GPU attempted to operate on memory that was being freed.

**Solution:**
1. **Improved `_unload` method:** Added `torch.cuda.synchronize()` before unloading, `model.cpu()` to safely move weights off GPU before deletion, triple garbage collection passes, and `torch.cuda.ipc_collect()` for thorough cleanup.
2. **Thread-safe locking:** Added `threading.RLock()` to both `switch_model` and `generate` methods, ensuring that translations wait for switches to complete and vice versa.

---

## 5. Late Data Delivery and Compressed Timeline

**Problem:** The real-world SAS code samples from Deutsche Bank were expected in December but arrived later, compressing the development timeline to approximately 1–2 months.

**Impact:** Limited the dataset to 164 translation pairs and reduced time for hyperparameter optimization and ablation studies.

**Mitigation:** Focused on dataset quality over quantity, merged training and validation sets to maximize training data, and prioritized the most impactful improvements (post-processing pipeline, hybrid RAG).

---

## 6. Database Connection Issues on Server Restart

**Problem:** After server restarts, PostgreSQL sometimes didn't start automatically, causing backend initialization to fail with connection errors.

**Solution:** Added PostgreSQL startup check to the setup script:
```bash
sudo service postgresql start
sleep 2
if sudo pg_isready -q; then echo "PostgreSQL running"; else echo "Failed!"; exit 1; fi
```

---

## General Debugging Tips

- **CUDA errors:** Restart the backend process. CUDA context corruption cannot be recovered without a process restart.
- **Model not found:** Check that model files exist at the paths specified in `MODEL_REGISTRY` (see `backend/services/model_service.py`).
- **Translation timeouts:** Try shorter SAS code snippets. Very long inputs may exceed the 4096 token context window.
- **Empty RAG results:** Verify the database has data: `psql -d sas_translator -c "SELECT COUNT(*) FROM code_translations;"`
