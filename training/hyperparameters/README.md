# Training Hyperparameters

## Fine-Tuning Method

All three models were fine-tuned using **LoRA (Low-Rank Adaptation)** with response-only label masking — only the Python code output tokens contribute to the loss, while the instruction and SAS code input tokens are masked with -100.

---

## Qwen2.5-Coder 1.5B (v6 — Production Model)

**Strategy:** Max Data + Min Parameters — merged train+val data (195 samples), tiny LoRA rank to force generalization instead of memorization.

| Parameter | Value |
|-----------|-------|
| Base Model | `Qwen/Qwen2.5-Coder-1.5B` |
| Fine-tuning Method | LoRA |
| LoRA Rank (r) | 8 (tiny — forces generalization) |
| LoRA Alpha | 16 (2x rank) |
| LoRA Dropout | 0.10 |
| Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainable Parameters | ~9.4M / 1.5B (0.63%) |
| Learning Rate | 2e-4 |
| LR Scheduler | Cosine |
| Warmup Ratio | 0.10 |
| Weight Decay | 0.02 |
| Max Grad Norm | 1.0 |
| Batch Size | 8 |
| Gradient Accumulation | 2 (effective batch size: 16) |
| Epochs | 3 |
| Max Sequence Length | 1024 |
| Precision | BF16 |
| Training Examples | 195 (164 train + 31 val merged) |
| Augmented Examples | ~273 (40% instruction paraphrasing) |
| Optimizer | AdamW |
| Seed | 42 |

**Results (on 20 test samples):**
| Metric | Score |
|--------|-------|
| CodeBLEU | 62.49% |
| Syntax Validity | 100% |
| Functional Correctness | 55.13% |
| AST Match | 80.35% |

**Training progression (v1 → v6):**
6 versions were trained with different hyperparameters. Key insight: reducing LoRA rank from 64 to 8 while increasing data (merging train+val) produced the best results — the model was forced to generalize rather than memorize.

---

## Llama 3.1 8B Instruct (v4 — Best Llama Version)

**Strategy:** Regularization + Data Diversity — stronger dropout, weight decay, label smoothing, and 80% instruction augmentation to break validation loss plateau observed in v3.

| Parameter | Value |
|-----------|-------|
| Base Model | `meta-llama/Llama-3.1-8B-Instruct` |
| Fine-tuning Method | LoRA |
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 (2x rank) |
| LoRA Dropout | 0.15 (up from 0.10 in v3) |
| Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Learning Rate | 5e-5 (halved from v3 — slower, more stable) |
| LR Scheduler | Cosine |
| Warmup Ratio | 0.10 (up from 0.06) |
| Weight Decay | 0.01 (L2 regularization) |
| Label Smoothing | 0.1 (prevent overconfident predictions) |
| Batch Size | 1 |
| Gradient Accumulation | 8 (effective batch size: 8) |
| Epochs | 5 |
| Max Sequence Length | 2048 |
| Precision | BF16 |
| Training Examples | 164 + augmented |
| Augmentation | 80% with 12 diverse instruction templates |
| Optimizer | AdamW |

**Training progression (v1 → v4):**

| Version | CodeBLEU | Syntax | Func Corr | AST Match | Key Change |
|---------|----------|--------|-----------|-----------|------------|
| Base | 50.22% | 100% | 41.25% | 76.25% | No fine-tuning |
| v1 | 61.53% | 95% | 54.72% | 75.75% | Initial LoRA |
| v2 | 62.32% | 95% | 56.62% | 76.11% | LR tuning |
| v3 | 65.01% | 100% | 58.59% | 79.81% | Response-only masking |
| v4 | 71.27% | 100% | 66.66% | 82.66% | Regularization + augmentation |

---

## DeepSeek Coder 6.7B

| Parameter | Value |
|-----------|-------|
| Base Model | `deepseek-ai/deepseek-coder-6.7b-base` |
| Fine-tuning Method | QLoRA (4-bit quantized LoRA with BitsAndBytes, Completion-only masking) |
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.05 |
| Quantization | 4-bit (NF4 via BitsAndBytes) |
| Double Quantization | Yes |
| Compute Dtype | BFloat16 |
| Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Learning Rate | 2e-4 |
| LR Scheduler | Cosine |
| Warmup Ratio | 0.05 |
| Weight Decay | 0.01 |
| Label Smoothing | Not specified |
| Batch Size | 4 |
| Gradient Accumulation | 4 (effective batch size: 16) |
| Epochs | 5 |
| Max Sequence Length | 4096 |
| Precision | FP16 |
| Training Examples | 159 |
| Augmentation | Not specified |
| Optimizer | AdamW |

---

## Hardware

| Resource | Specification |
|----------|--------------|
| GPU | NVIDIA H200 NVL (141 GB VRAM) |
| CPU | 32 Cores AMD EPYC |
| RAM | 256 GB DDR5 |
| Storage | 12 TB NVMe |
| Server | SRH University Madrid Node |

## Key Training Decisions

1. **Training + Validation Merged:** Due to limited data (164 + 31 = 195), merging datasets for final training maximized available examples. Evaluation was done on the held-out 20-example test set.

2. **Response-Only Label Masking:** Only Python output tokens contribute to the loss. System prompt, user instruction, and SAS code input are masked (-100). This focuses the model on learning code generation rather than memorizing prompts.

3. **Instruction Paraphrasing Augmentation:** 40-80% of training examples are duplicated with paraphrased instructions, teaching the model to respond to different phrasings of the same request.

4. **LoRA Adapter Merging:** After training, the best LoRA adapter was merged into the base model weights using `model.merge_and_unload()`. This produces a standalone model that doesn't require the `peft` library at inference time.
