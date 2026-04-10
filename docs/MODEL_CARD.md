# Model Card — SAS2Py Fine-Tuned Models

## Overview

SAS2Py uses three fine-tuned language models for SAS-to-Python code translation. All models were fine-tuned on a curated dataset of 164 SAS→Python translation pairs derived from real-world Deutsche Bank analytics workflows. Training and validation datasets were merged to maximize training data.

---

## Model 1: Qwen2.5-Coder 1.5B (v6 Fine-tuned, Merged)

**Registry Key:** `qwen-1.5b-v6-merged`  
**Status:** Production (default model)

| Property | Value |
|----------|-------|
| Base Model | Qwen/Qwen2.5-Coder-1.5B |
| Parameters | 1.5 billion |
| VRAM Required | ~2.9 GB |
| Model Size on Disk | ~2.9 GB |
| Fine-tuning Method | LoRA, merged into base |
| RAG Strategy | Full2ex (2 truncated examples) |
| Post-Processing | Enabled |

**Performance:**
- Syntax Validity: 100%
- CodeBLEU: 0.6249

**Best For:** Fast translations, low-resource environments, quick iteration.

**Generation Parameters:**
- Temperature: 0.2
- Repetition Penalty: 1.1
- Max New Tokens: 1024

---

## Model 2: DeepSeek Coder 6.7B (Fine-tuned, Merged)

**Registry Key:** `deepseek-6.7b-merged`

| Property | Value |
|----------|-------|
| Base Model | deepseek-ai/deepseek-coder-6.7b-base |
| Parameters | 6.7 billion |
| VRAM Required | ~13 GB |
| Model Size on Disk | ~13 GB |
| Fine-tuning Method | LoRA, merged into base |
| RAG Strategy | Full2ex (2 truncated examples) |
| Post-Processing | Enabled |

**Known Behavior:** Has a tendency to generate PySpark code instead of pandas. A force_pandas instruction is prepended to the prompt to mitigate this.

**Generation Parameters:**
- Temperature: 0.2
- Repetition Penalty: 1.1
- Max New Tokens: 1024

---

## Model 3: Llama 3.1 8B Instruct (Fine-tuned, Merged)

**Registry Key:** `llama-8b-merged`

| Property | Value |
|----------|-------|
| Base Model | meta-llama/Llama-3.1-8B-Instruct |
| Parameters | 8 billion |
| VRAM Required | ~16 GB |
| Model Size on Disk | ~15 GB |
| Fine-tuning Method | LoRA, merged into base |
| RAG Strategy | Full2ex (2 truncated examples) |
| Post-Processing | Enabled |

**Known Behavior:** Occasionally appends natural language explanations after the code block. The post-processor's step 8 (trailing explanation removal) handles this.

**Generation Parameters:**
- Temperature: 0.2
- Repetition Penalty: 1.15
- Max New Tokens: 1024

---

## Training Details

**Dataset:** 164 SAS→Python translation pairs (training + validation merged)

**Fine-tuning approach:** QLoRA (Quantized Low-Rank Adaptation) with approximately 6–7 hyperparameter iterations per model before final adapter selection. Best adapters were merged into the base model weights to produce standalone models that do not require the `peft` library at inference time.

**Hardware:** NVIDIA H200 NVL (150 GB VRAM) on the SRH University JupyterHub compute server.

**Embedding Model:** all-mpnet-base-v2 (768 dimensions) for RAG retrieval. This is a general-purpose sentence embedding model. A code-specific embedding model (e.g., CodeBERT, UniXcoder) is identified as a potential improvement.

---

## Limitations

- Models are fine-tuned on Deutsche Bank-specific SAS patterns and may not generalize well to all SAS codebases.
- Snippet-level translation only — no cross-block state awareness or whole-file support.
- No runtime execution validation — syntax is checked via AST but the generated code is not executed.
- SAS-specific semantics like the PDV model, RETAIN statements, BY-group processing, and SAS date values may not be handled correctly in all cases.

---

## Obtaining the Models

The fine-tuned model weights (~31 GB total) are not stored in this repository. Options:

1. **University server:** Available at `/home/jovyan/vault/SAS2Py/backend/models/` on the SRH JupyterHub.
2. **Base models:** Download from Hugging Face using `python scripts/download_models.py`.
3. **Contact:** Reach out to the project team for access to fine-tuned weights.
