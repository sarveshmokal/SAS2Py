# Reproducibility Guide

This document provides step-by-step instructions to replicate the model training, evaluation, and results reported in this project.

## Table of Contents

1. Prerequisites
2. Dataset Preparation
3. Replicating Qwen2.5-Coder 1.5B Training
4. Replicating Llama 3.1 8B Training
5. Replicating DeepSeek Coder 6.7B Training
6. Evaluation Pipeline
7. Reproducibility Notes and Limitations

------------------------------------------------------------------------

## 1. Prerequisites

### Hardware

The models were trained on the following hardware. Similar or equivalent hardware is required for replication:

    GPU:      NVIDIA H200 NVL (141 GB VRAM)
    CPU:      32 Cores AMD EPYC
    RAM:      256 GB DDR5
    Storage:  12 TB NVMe
    Server:   SRH University Heidelberg, Madrid Node

Minimum requirements per model:

    Model                    Min VRAM    Min RAM    Disk
    -----------------------  ----------  ---------  --------
    Qwen2.5-Coder 1.5B      8 GB        16 GB      10 GB
    DeepSeek Coder 6.7B      24 GB       32 GB      30 GB
    Llama 3.1 8B Instruct    24 GB       32 GB      35 GB

### Software

    Python:          3.11 or 3.12
    PyTorch:         2.6.0 with CUDA 12.4
    Transformers:    4.48+
    PEFT:            0.14+
    BitsAndBytes:    0.45+ (optional, for quantized training)
    PostgreSQL:      16+ with pgvector extension

Install all dependencies:

    pip install -r requirements.txt

### Dataset

The training data is included in the repository:

    training/datasets/training.json       164 SAS-to-Python examples
    training/datasets/validation.json     31 validation examples
    training/datasets/test.json           20 held-out test examples

No additional data downloads are needed.

------------------------------------------------------------------------

## 2. Dataset Preparation

The dataset is ready to use as-is. No preprocessing is required before training.

For the RAG pipeline (used at inference, not during training), load the data into PostgreSQL:

    # Option A: Load pre-built dump with embeddings
    psql -U your_username -d sas_translator -f database/code_translations.sql

    # Option B: Generate fresh embeddings
    python scripts/load_data.py

------------------------------------------------------------------------

## 3. Replicating Qwen2.5-Coder 1.5B Training

### Step 1: Download the base model

    python scripts/download_models.py --model qwen-1.5b

Or manually download from Hugging Face:

    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")

### Step 2: Review hyperparameters

The final (best) training configuration is in the script header. Key parameters:

    Parameter               Value           Notes
    ----------------------  --------------  --------------------------------
    LoRA Rank (r)           8               Tiny rank forces generalization
    LoRA Alpha              16              2x rank
    LoRA Dropout            0.10            Prevents adapter overfitting
    Target Modules          q_proj, k_proj, v_proj, o_proj,
                            gate_proj, up_proj, down_proj
    Learning Rate           2e-4            Proven in v1, kept through v6
    LR Scheduler            Cosine
    Warmup Ratio            0.10
    Weight Decay            0.02            L2 regularization
    Max Grad Norm           1.0             Gradient clipping
    Batch Size              8
    Gradient Accumulation   2               Effective batch size: 16
    Epochs                  3               Fixed (no early stopping)
    Max Sequence Length     1024
    Precision               BF16
    Random Seed             42              Set in TrainingArguments
    Augmentation            40%             Instruction paraphrasing
    Label Masking           Response-only   Prompt tokens masked with -100

### Step 3: Run training

    cd training/scripts
    python train_qwen_v6.py

This will:
1. Load training.json (164 examples) and validation.json (31 examples)
2. Merge them into a single training set (195 examples)
3. Apply 40% instruction paraphrasing augmentation (~273 total examples)
4. Train for 3 epochs with response-only label masking
5. Save the LoRA adapter
6. Merge the adapter into the base model
7. Evaluate on the 20-example test set
8. Output results to results/ directory

Expected training time: approximately 5-10 minutes on H200.

### Step 4: Verify results

Expected results on the 20-example test set:

    Metric                   Expected        Tolerance
    -----------------------  --------------  ----------
    CodeBLEU                 ~62.49%         +/- 2%
    Syntax Validity          ~100%           +/- 5%
    Functional Correctness   ~55.13%         +/- 3%
    AST Match                ~80.35%         +/- 3%

### Experiment history

All intermediate versions are preserved in experiments/qwen/training_scripts/:

    Version  Key Change                              CodeBLEU   Syntax
    -------  --------------------------------------  ---------  ------
    base     No fine-tuning                          29.9%      95.0%
    v1       Initial LoRA (r=64, lr=2e-4)            ~50%       ~90%
    v2       Response-only masking                   ~53%       ~95%
    v3       Reduced LoRA rank (r=32)                ~55%       ~95%
    v4       Augmentation (40%)                      ~57%       ~95%
    v5       Weight decay 0.02                       ~59%       ~100%
    v6       Tiny LoRA r=8, merged train+val         62.49%     100%
    v7       Post-v6 experiment                      ~60%       ~100%

------------------------------------------------------------------------

## 4. Replicating Llama 3.1 8B Training

### Step 1: Download the base model

    python scripts/download_models.py --model llama-8b

Note: Llama 3.1 requires accepting Meta's license on Hugging Face.

### Step 2: Review hyperparameters

    Parameter               Value           Notes
    ----------------------  --------------  --------------------------------
    LoRA Rank (r)           16
    LoRA Alpha              32              2x rank
    LoRA Dropout            0.15            Higher than Qwen (reduce overfit)
    Target Modules          q_proj, k_proj, v_proj, o_proj,
                            gate_proj, up_proj, down_proj
    Learning Rate           5e-5            Halved from v3 for stability
    LR Scheduler            Cosine
    Warmup Ratio            0.10
    Weight Decay            0.01            L2 regularization
    Label Smoothing         0.1             Prevents overconfident predictions
    Batch Size              1
    Gradient Accumulation   8               Effective batch size: 8
    Epochs                  5               More epochs with regularization
    Max Sequence Length     2048
    Precision               BF16
    Random Seed             42              Set in random.seed()
    Augmentation            80%             12 instruction templates
    Label Masking           Response-only   Uses chat template format

### Step 3: Run training

    cd training/scripts
    python train_llama_v4.py

Expected training time: approximately 15-30 minutes on H200.

### Step 4: Verify results

    Metric                   Expected        Tolerance
    -----------------------  --------------  ----------
    CodeBLEU                 ~65.01%         +/- 2%
    Syntax Validity          ~100%           +/- 5%
    Functional Correctness   ~58.59%         +/- 3%
    AST Match                ~79.81%         +/- 3%

### Experiment history

All versions in experiments/llama/training_scripts/:

    Version  Key Change                              CodeBLEU   Syntax
    -------  --------------------------------------  ---------  ------
    base     No fine-tuning                          33.9%      85.0%
    v1       Initial LoRA                            61.53%     95.0%
    v2       LR tuning                               62.32%     95.0%
    v3       Response-only masking                   65.01%     100%
    v4       Regularization + 80% augmentation       TBD        TBD
    v5-v7    Further experiments                     --         --

------------------------------------------------------------------------

## 5. Replicating DeepSeek Coder 6.7B Training

See training/hyperparameters/README.md for the DeepSeek section (to be filled by Tanuj Agarwal).

Training script: training/scripts/train_deepseek.py
Experiment history: experiments/deepseek/training_scripts/

------------------------------------------------------------------------

## 6. Evaluation Pipeline

All training scripts include built-in evaluation that runs automatically after training. The evaluation:

1. Loads the 20-example test set (training/datasets/test.json)
2. Generates Python translations for each SAS example
3. Applies the post-processing pipeline (8 steps)
4. Computes metrics:
   - CodeBLEU (code-specific BLEU with syntax and dataflow matching)
   - Syntax Validity (Python AST parsing)
   - Functional Correctness (structural comparison)
   - AST Match (abstract syntax tree similarity)
5. Saves results to results/evaluation_metrics/

### Running evaluation separately

To evaluate a saved model without retraining:

    # The eval is embedded in the training script
    # After training, it automatically runs on test.json
    # Results are saved to results/evaluation_metrics/<model>/eval_finetuned_<version>/

### Cross-model comparison

To compare all models:

    cd experiments/qwen/training_scripts
    python eval_custom_codebleu_comparison.py

This generates comparison tables in results/comparison_tables/.

------------------------------------------------------------------------

## 7. Reproducibility Notes and Limitations

### Random seeds

The following seeds are set to maximize reproducibility:

    Qwen v6:
      - random.seed(42) for Python random operations
      - TrainingArguments(seed=42) which internally sets:
        - torch.manual_seed(42)
        - numpy.random.seed(42)
        - random.seed(42)

    Llama v4:
      - random.seed(42) for data shuffling and augmentation

### Known sources of non-determinism

Even with all seeds set, GPU-based training is not fully deterministic due to:

1. **CUDA non-determinism:** cuBLAS matrix multiplications and cuDNN
   convolutions use non-deterministic algorithms by default for performance.
   Setting torch.backends.cudnn.deterministic=True and
   CUBLAS_WORKSPACE_CONFIG=:4096:8 can reduce but not eliminate this.

2. **Floating-point accumulation order:** GPU parallel operations accumulate
   floating-point values in different orders across runs, leading to small
   numerical differences that compound over training.

3. **Hardware differences:** Different GPU architectures (H200 vs A100 vs
   RTX 4090) may produce slightly different floating-point results due to
   different tensor core implementations.

### What this means in practice

- **Same hardware, same code, same data:** Results will be very close
  (within 1-2% on all metrics) but not bit-for-bit identical.

- **Different GPU:** Results will be comparable (within 2-5%) but may show
  larger variation due to hardware differences.

- **Different dataset size:** Results will vary significantly. The reported
  metrics are specific to the 164-example training set.

### How to maximize reproducibility

For the closest replication of our results:

    # Set all seeds before training
    import random
    import numpy as np
    import torch

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # Optional: Force deterministic CUDA operations (slower)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Use seed in TrainingArguments
    TrainingArguments(seed=SEED, data_seed=SEED, ...)

Note: Enabling full determinism may increase training time by 10-20%.

### Verifying your replication

Your results should fall within these ranges:

    Model                    CodeBLEU        Syntax          AST Match
    -----------------------  --------------  --------------  ----------
    Qwen 1.5B (v6)          60-65%          95-100%         78-83%
    Llama 8B (v4)           63-67%          95-100%         77-82%
    DeepSeek 6.7B           TBD             TBD             TBD

If your results fall significantly outside these ranges, check:
1. Correct base model version (exact Hugging Face model ID)
2. Dataset loaded correctly (164 training + 31 validation merged)
3. Augmentation applied (40% for Qwen, 80% for Llama)
4. BF16 precision used (FP16 may give different results)
5. LoRA target modules match exactly

------------------------------------------------------------------------

## References

- LoRA: https://arxiv.org/abs/2106.09685
- CodeBLEU: https://arxiv.org/abs/2009.10297
- Qwen2.5-Coder: https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B
- Llama 3.1: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
- DeepSeek Coder: https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-base
- PyTorch Reproducibility: https://pytorch.org/docs/stable/notes/randomness.html

------------------------------------------------------------------------
