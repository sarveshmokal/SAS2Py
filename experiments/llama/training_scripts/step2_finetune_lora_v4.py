"""
step2_finetune_lora_v4.py — Llama 3.1 8B Instruct LoRA Fine-tuning
====================================================================
Strategy: Regularization + Data Diversity to break val loss plateau
  - Response-only masking (proven in v3)
  - Dropout 0.15 (up from 0.10 — reduce overfitting)
  - Weight decay 0.01 (new — L2 regularization)
  - Label smoothing 0.1 (new — prevent overconfident predictions)
  - 80% augmentation with 12 diverse instruction templates (was 40%, 6)
  - lr=5e-5 (halved — slower, more stable convergence)
  - Warmup 0.10 (up from 0.06 — gentler start)
  - 5 epochs (lower LR needs more time; regularization prevents overfitting)
  - r=16, alpha=32 (keep — capacity isn't the bottleneck)

v3 diagnosis: Val loss plateaued at epoch 1.6 (0.371) then rose to 0.385.
Training loss kept dropping (0.03) while val stalled = overfitting.
Model memorizes training patterns instead of learning generalizable translation. Need stronger regularization.
"""

import json
import ast
import re
import os
import sys
import csv
import time
import math
import random
import logging
import torch
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from difflib import SequenceMatcher
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, TrainerCallback,
)
from peft import LoraConfig, get_peft_model, PeftModel
from torch.utils.data import Dataset

warnings.filterwarnings("ignore", category=SyntaxWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_FILE = os.path.join(SCRIPT_DIR, "data", "Final_Dataset_PERFECT.json")
VAL_FILE = os.path.join(SCRIPT_DIR, "data", "validation_dataset_FINAL_100.json")
TEST_FILE = os.path.join(SCRIPT_DIR, "data", "test_dataset_FINAL_100.json")
MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "llama_local")
ADAPTER_DIR = os.path.join(SCRIPT_DIR, "models", "llama_lora_v4")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v4")
GRAPH_DIR = os.path.join(SCRIPT_DIR, "graphs")

VERSION = "v4"
VERSION_DESC = "Regularization: drop=0.15, wd=0.01, label_smooth=0.1, 80% aug, lr=5e-5"

# ══════════════════════════════════════════════════════════════════
# HYPERPARAMETERS (proven v6 config from Qwen)
# ══════════════════════════════════════════════════════════════════

LORA_R = 16
LORA_ALPHA = 32            # 2× rank
LORA_DROPOUT = 0.15        # UP from 0.10 — reduce overfitting
LEARNING_RATE = 5e-5       # Halved — slower, more stable convergence
NUM_EPOCHS = 5             # More epochs OK with regularization
BATCH_SIZE = 1
GRAD_ACCUM = 8
WARMUP_RATIO = 0.10        # UP from 0.06 — gentler warmup
MAX_SEQ_LEN = 2048
WEIGHT_DECAY = 0.01        # NEW — L2 regularization
LABEL_SMOOTHING = 0.1      # NEW — prevent overconfident predictions

# Llama 3.1 target modules
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

SYSTEM_PROMPT = (
    "You are an expert programmer. Convert the given SAS code to equivalent Python code. "
    "Use pandas for data operations. Output only the Python code, no explanations."
)

AUGMENT_INSTRUCTIONS = [
    "Convert the following SAS code to Python. Use pandas where appropriate.",
    "Translate this SAS program into equivalent Python code.",
    "Rewrite the following SAS code in Python using pandas.",
    "Transform this SAS code into Python. Preserve all variable names and logic.",
    "Convert SAS to Python. Use pandas DataFrames for data manipulation.",
    "Translate SAS to Python code. Keep the same business logic.",
    "Please convert the SAS code below into Python. Use pandas for any data operations.",
    "Take this SAS script and rewrite it as Python code using the pandas library.",
    "Write the Python equivalent of the following SAS program. Maintain the same logic and output.",
    "Port this SAS code to Python. Use pandas for data frames and standard libraries for other operations.",
    "Generate Python code that performs the same operations as this SAS code. Use pandas.",
    "Here is SAS code. Produce equivalent Python code using pandas for data handling.",
]


# ══════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════

class SAS2PyDataset(Dataset):
    """Dataset with response-only label masking.
    
    Only the assistant's Python response tokens contribute to the loss.
    System prompt, user message, and all special tokens are masked (-100).
    This focuses learning entirely on code generation quality.
    """
    def __init__(self, data, tokenizer, max_len=MAX_SEQ_LEN):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        sas_code = item.get("input", item.get("sas_code", ""))
        python_code = item.get("output", item.get("python_code", ""))
        instruction = item.get("instruction", SYSTEM_PROMPT)

        # Build prompt-only (system + user) to find where response starts
        prompt_messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": f"Convert this SAS code to Python:\n\n{sas_code}"},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )

        # Build full text (system + user + assistant response)
        full_messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": f"Convert this SAS code to Python:\n\n{sas_code}"},
            {"role": "assistant", "content": python_code},
        ]
        full_text = self.tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        # Tokenize prompt to get its length (no padding, no truncation)
        prompt_ids = self.tokenizer(
            prompt_text, add_special_tokens=False
        )["input_ids"]
        prompt_len = len(prompt_ids)

        # Tokenize full sequence
        encodings = self.tokenizer(
            full_text, truncation=True, max_length=self.max_len,
            padding="max_length", return_tensors="pt",
        )

        input_ids = encodings["input_ids"].squeeze()
        attention_mask = encodings["attention_mask"].squeeze()

        # Labels: mask prompt tokens and padding with -100
        labels = input_ids.clone()
        labels[:prompt_len] = -100              # Mask prompt (system + user + header)
        labels[attention_mask == 0] = -100      # Mask padding

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def augment_data(samples, fraction=0.4):
    """Instruction paraphrasing augmentation."""
    augmented = []
    candidates = random.sample(samples, min(int(len(samples) * fraction), len(samples)))
    for sample in candidates:
        new = dict(sample)
        new["instruction"] = random.choice(AUGMENT_INSTRUCTIONS)
        augmented.append(new)
    return augmented


# ══════════════════════════════════════════════════════════════════
# LOSS TRACKING CALLBACK
# ══════════════════════════════════════════════════════════════════

class LossTracker(TrainerCallback):
    def __init__(self):
        self.train_losses = []
        self.eval_losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            if "loss" in logs and "eval_loss" not in logs:
                self.train_losses.append({
                    "step": state.global_step,
                    "epoch": round(state.epoch, 2) if state.epoch else 0,
                    "loss": logs["loss"],
                })
            if "eval_loss" in logs:
                self.eval_losses.append({
                    "step": state.global_step,
                    "epoch": round(state.epoch, 2) if state.epoch else 0,
                    "eval_loss": logs["eval_loss"],
                })


def plot_losses(tracker, train_time, version, graph_dir):
    """Save loss curve plot."""
    os.makedirs(graph_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))

    if tracker.train_losses:
        epochs = [d["epoch"] for d in tracker.train_losses]
        losses = [d["loss"] for d in tracker.train_losses]
        ax.plot(epochs, losses, "b-", alpha=0.4, linewidth=1, label="Train Loss")
        window = max(1, len(losses) // 10)
        if len(losses) > window:
            smooth = np.convolve(losses, np.ones(window)/window, mode="valid")
            ax.plot(epochs[window-1:], smooth, "b-", linewidth=2, label="Train (smoothed)")

    if tracker.eval_losses:
        eepochs = [d["epoch"] for d in tracker.eval_losses]
        elosses = [d["eval_loss"] for d in tracker.eval_losses]
        ax.plot(eepochs, elosses, "ro-", linewidth=2, markersize=6, label="Val Loss")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(f"Llama 3.1 8B — {version} Loss Curves", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    info = f"r={LORA_R}, α={LORA_ALPHA}, lr={LEARNING_RATE}, drop={LORA_DROPOUT}\n"
    info += f"wd={WEIGHT_DECAY}, ls={LABEL_SMOOTHING}, epochs={NUM_EPOCHS}, train_time={train_time}s"
    ax.text(0.02, 0.98, info, transform=ax.transAxes, fontsize=8,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    for fmt in ["png", "pdf"]:
        path = os.path.join(graph_dir, f"{version}_loss_curves.{fmt}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        logger.info(f"Saved: {path}")
    plt.close()

    csv_path = os.path.join(graph_dir, f"{version}_loss_data.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "step", "epoch", "loss"])
        for d in tracker.train_losses:
            w.writerow(["train", d["step"], d["epoch"], d["loss"]])
        for d in tracker.eval_losses:
            w.writerow(["eval", d["step"], d["epoch"], d["eval_loss"]])
    logger.info(f"Saved: {csv_path}")


# ══════════════════════════════════════════════════════════════════
# METRICS (identical to base eval)
# ══════════════════════════════════════════════════════════════════

def tokenize_code(code):
    code = re.sub(r'#.*$', '', code, flags=re.MULTILINE)
    return [t.lower() for t in re.findall(r'[a-zA-Z_]\w*|[^\s\w]|\d+', code) if t.strip()]

def get_ngrams(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

KEYWORDS = {
    'import','from','as','def','class','return','yield','if','elif','else',
    'for','while','break','continue','try','except','finally','raise','with',
    'assert','and','or','not','in','is','lambda','pass','True','False','None',
    'pd','np','DataFrame','read_csv','read_sas','to_csv','to_excel','groupby',
    'merge','sort_values','drop_duplicates','reset_index','rename','copy','agg',
    'apply','fillna','dropna','where','query','assign',
}

def calc_bleu(ref, hyp):
    rt, ht = tokenize_code(ref), tokenize_code(hyp)
    if not ht or not rt: return 0.0
    precs = []
    for n in range(1, 5):
        rn, hn = get_ngrams(rt, n), get_ngrams(ht, n)
        total = sum(hn.values())
        if total == 0: precs.append(0.0); continue
        m = sum(min(hn[ng], rn.get(ng, 0)) for ng in hn)
        precs.append(m/total if n == 1 else (m+1)/(total+1))
    if precs[0] == 0: return 0.0
    bp = min(1.0, math.exp(1 - len(rt)/max(len(ht), 1)))
    return bp * math.exp(sum(math.log(max(p, 1e-10)) for p in precs) / 4)

def calc_weighted_bleu(ref, hyp):
    rt, ht = tokenize_code(ref), tokenize_code(hyp)
    if not ht or not rt: return 0.0
    rc, hc = Counter(rt), Counter(ht)
    wm = sum(min(cnt, rc.get(t, 0)) * (2.0 if t in KEYWORDS else 1.0) for t, cnt in hc.items())
    wt = sum(cnt * (2.0 if t in KEYWORDS else 1.0) for t, cnt in hc.items())
    return wm/wt if wt > 0 else 0.0

def calc_syntax_match(ref, hyp):
    def subtrees(code, md=3):
        try: tree = ast.parse(code)
        except SyntaxError: return set()
        st = set()
        def w(n, d=0):
            if d > md: return type(n).__name__
            ch = [w(c, d+1) for c in ast.iter_child_nodes(n)]
            sig = f"{type(n).__name__}({','.join(sorted(ch))})"
            st.add(sig); return type(n).__name__
        w(tree); return st
    rs, hs = subtrees(ref), subtrees(hyp)
    if not rs and not hs: return 1.0
    if not rs or not hs: return 0.0
    m = rs & hs; p = len(m)/len(hs); r = len(m)/len(rs)
    return 2*p*r/(p+r) if (p+r) > 0 else 0.0

def calc_dataflow(ref, hyp):
    def chains(code):
        ch = set()
        try: tree = ast.parse(code)
        except SyntaxError: return ch
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name): ch.add((t.id, "def"))
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load): ch.add((n.id, "use"))
            elif isinstance(n, ast.Attribute): ch.add((n.attr, "use"))
            elif isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name): ch.add((n.func.id, "call"))
                elif isinstance(n.func, ast.Attribute): ch.add((n.func.attr, "call"))
        return ch
    rc, hc = chains(ref), chains(hyp)
    if not rc and not hc: return 1.0
    if not rc or not hc: return 0.0
    m = rc & hc; p = len(m)/len(hc); r = len(m)/len(rc)
    return 2*p*r/(p+r) if (p+r) > 0 else 0.0

def calc_codebleu(ref, hyp):
    b = calc_bleu(ref, hyp)
    wb = calc_weighted_bleu(ref, hyp)
    sm = calc_syntax_match(ref, hyp)
    df = calc_dataflow(ref, hyp)
    return {"codebleu": round(0.25*b + 0.25*wb + 0.25*sm + 0.25*df, 4),
            "bleu": round(b, 4), "weighted_bleu": round(wb, 4),
            "syntax_match": round(sm, 4), "dataflow_match": round(df, 4)}

def check_syntax(code):
    if not code or not code.strip(): return False
    try: ast.parse(code); return True
    except SyntaxError: return False

def calc_functional(ref, hyp):
    def ops(code):
        o = {"vars": set(), "methods": set(), "imports": set(), "strings": set()}
        try: tree = ast.parse(code)
        except SyntaxError: return o
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name): o["vars"].add(t.id)
            elif isinstance(n, ast.Call):
                if isinstance(n.func, ast.Attribute): o["methods"].add(n.func.attr)
                elif isinstance(n.func, ast.Name): o["methods"].add(n.func.id)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                if isinstance(n, ast.Import):
                    for a in n.names: o["imports"].add(a.name)
                else: o["imports"].add(n.module or "")
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                if n.value: o["strings"].add(n.value)
        return o
    def jac(a, b):
        if not a and not b: return 1.0
        if not a or not b: return 0.0
        return len(a & b) / len(a | b)
    r, h = ops(ref), ops(hyp)
    return round(0.35*jac(r["methods"],h["methods"]) + 0.30*jac(r["vars"],h["vars"]) +
                 0.15*jac(r["imports"],h["imports"]) + 0.20*jac(r["strings"],h["strings"]), 4)

def calc_ast_match(ref, hyp):
    try: rt = ast.parse(ref)
    except SyntaxError: return 0.0
    try: ht = ast.parse(hyp)
    except SyntaxError: return 0.0
    rtc = Counter(type(n).__name__ for n in ast.walk(rt))
    htc = Counter(type(n).__name__ for n in ast.walk(ht))
    ak = set(rtc) | set(htc)
    if ak:
        dot = sum(rtc.get(k,0)*htc.get(k,0) for k in ak)
        m1 = sum(v**2 for v in rtc.values())**0.5
        m2 = sum(v**2 for v in htc.values())**0.5
        ns = dot/(m1*m2) if m1>0 and m2>0 else 0.0
    else: ns = 1.0
    rs = [type(n).__name__ for n in ast.walk(rt)]
    hs = [type(n).__name__ for n in ast.walk(ht)]
    ss = SequenceMatcher(None, rs, hs).ratio()
    def td(n, d=0):
        ch = list(ast.iter_child_nodes(n))
        return max((td(c, d+1) for c in ch), default=d)
    ds = 1.0 - abs(td(rt)-td(ht)) / max(td(rt), td(ht), 1)
    return round(0.4*ns + 0.4*ss + 0.2*ds, 4)


def post_process(code: str) -> str:
    """Clean generated code."""
    if not code:
        return ""
    for tok in ["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
                "<|fim_pad|>", "<|endoftext|>", "<|end|>", "<|file_sep|>",
                "<|eot_id|>", "<|start_header_id|>"]:
        if tok in code:
            code = code.split(tok)[0]
    code = re.sub(r"```python\s*", "", code)
    code = re.sub(r"```\s*$", "", code)
    code = re.sub(r"```", "", code)
    lines = code.split("\n")
    cleaned, started = [], False
    for line in lines:
        s = line.strip()
        if not started:
            if (s.startswith("(") and s.endswith(")")) or s == "":
                continue
            if s.lower().startswith(("here", "note:", "the ", "this ", "below", "sure")):
                continue
        if s.startswith(("import ", "from ", "#")) or re.match(r'^[a-zA-Z_]', s):
            started = True
        if started:
            cleaned.append(line)
    code = "\n".join(cleaned).strip()
    code = re.sub(
        r"^\s*(proc\s+\w+.*?;|run\s*;|quit\s*;).*$", "",
        code, flags=re.MULTILINE | re.IGNORECASE
    )
    return code.strip()


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print(f"  SAS2Py — {VERSION}: {VERSION_DESC}")
    print(f"  Llama 3.1 8B Instruct LoRA Fine-tuning")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  GPU: {gpu_name}")
    print("=" * 60)

    # ── Load data ────────────────────────────────────────────────
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    logger.info(f"Original train: {len(train_data)}")

    with open(VAL_FILE, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    # Merge val into train (proven strategy)
    train_data.extend(val_data)
    logger.info(f"Merged val ({len(val_data)}) → total: {len(train_data)}")

    # Split: 90% train, 10% val (from merged set)
    random.seed(42)
    random.shuffle(train_data)
    split = int(0.9 * len(train_data))
    train_split = train_data[:split]
    val_split = train_data[split:]
    logger.info(f"Split: {len(train_split)} train / {len(val_split)} val")

    # Augment — 80% for more training diversity
    augmented = augment_data(train_split, fraction=0.8)
    train_split.extend(augmented)
    random.shuffle(train_split)
    logger.info(f"After augmentation: {len(train_split)} train samples")

    # ── Load model ───────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )

    mem = torch.cuda.memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info(f"GPU: {mem:.1f}GB / {total:.1f}GB — {gpu_name}")

    # ── Apply LoRA ───────────────────────────────────────────────
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable: {trainable:,} / {total_params:,} ({trainable/total_params*100:.2f}%)")

    # ── Datasets ─────────────────────────────────────────────────
    train_dataset = SAS2PyDataset(train_split, tokenizer)
    val_dataset = SAS2PyDataset(val_split, tokenizer)

    # ── Training ─────────────────────────────────────────────────
    steps_per_epoch = max(1, len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM))
    eval_steps = max(1, steps_per_epoch // 3)

    training_args = TrainingArguments(
        output_dir=os.path.join(SCRIPT_DIR, "checkpoints", VERSION),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        label_smoothing_factor=LABEL_SMOOTHING,
        fp16=False,
        bf16=True,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="no",
        report_to="none",
        gradient_checkpointing=True,
        optim="adamw_torch",
        dataloader_num_workers=0,
    )

    loss_tracker = LossTracker()

    logger.info("=" * 55)
    logger.info(f"  STARTING {VERSION}: {VERSION_DESC}")
    logger.info(f"  r={LORA_R}, dropout={LORA_DROPOUT}, lr={LEARNING_RATE}, {NUM_EPOCHS} epochs")
    logger.info(f"  weight_decay={WEIGHT_DECAY}, label_smoothing={LABEL_SMOOTHING}")
    logger.info(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    logger.info(f"  Trainable params: {trainable:,}")
    logger.info("=" * 55)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[loss_tracker],
    )

    t0 = time.time()
    trainer.train()
    train_time = int(time.time() - t0)
    logger.info(f"Training: {train_time}s ({train_time/60:.1f} min)")

    # ── Save loss curves ─────────────────────────────────────────
    plot_losses(loss_tracker, train_time, VERSION, GRAPH_DIR)

    # ── Save adapter ─────────────────────────────────────────────
    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    logger.info(f"LoRA {VERSION} saved: {ADAPTER_DIR}")

    # ── Evaluate ─────────────────────────────────────────────────
    logger.info(f"Loading {VERSION} for evaluation...")
    del model, trainer
    torch.cuda.empty_cache()

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model = model.merge_and_unload()
    model.eval()

    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    all_cb, all_syn, all_fc, all_ast, all_time = [], [], [], [], []
    per_sample = []
    N = len(test_data)

    print(f"\n{'#':>3} {'Syn':>5} {'CodeBLEU':>10} {'AST':>8} {'FuncCorr':>10} {'Time':>8}")
    print("-" * 50)

    for i, sample in enumerate(test_data):
        sas = sample["input"]
        ref = sample["output"]

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Convert this SAS code to Python:\n\n{sas}"},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=1024, temperature=0.1,
                do_sample=True, top_p=0.95, pad_token_id=tokenizer.eos_token_id,
            )
        ms = round((time.time() - t0) * 1000)

        gen_raw = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        gen = post_process(gen_raw)

        cb = calc_codebleu(ref, gen)
        valid = check_syntax(gen)
        fc = calc_functional(ref, gen)
        am = calc_ast_match(ref, gen)

        all_cb.append(cb["codebleu"])
        all_syn.append(1 if valid else 0)
        all_fc.append(fc)
        all_ast.append(am)
        all_time.append(ms)

        per_sample.append({
            "id": i+1, "syntax_valid": int(valid),
            "codebleu": cb["codebleu"], "bleu": cb["bleu"],
            "weighted_bleu": cb["weighted_bleu"],
            "syntax_match": cb["syntax_match"],
            "dataflow_match": cb["dataflow_match"],
            "functional_correctness": fc, "ast_match": am,
            "time_ms": ms,
        })

        sym = "Y" if valid else "N"
        print(f"{i+1:>3} {sym:>5} {cb['codebleu']:>10.4f} {am:>8.4f} {fc:>10.4f} {ms:>7}ms")

    # ── Results ──────────────────────────────────────────────────
    avg_cb = np.mean(all_cb) * 100
    avg_syn = np.mean(all_syn) * 100
    avg_fc = np.mean(all_fc) * 100
    avg_ast = np.mean(all_ast) * 100
    avg_time = int(np.mean(all_time))

    # Base scores for comparison
    base = {"cb": 50.22, "syn": 100.0, "fc": 41.25, "ast": 76.25}
    # Llama v1 for progression tracking
    llama_v1 = {"cb": 61.53, "syn": 95.0, "fc": 54.72, "ast": 75.75}
    # Llama v2
    llama_v2 = {"cb": 62.32, "syn": 95.0, "fc": 56.62, "ast": 76.11}
    # Llama v3
    llama_v3 = {"cb": 65.01, "syn": 100.0, "fc": 58.59, "ast": 79.81}
    # Qwen v6 for cross-model comparison
    qwen_v6 = {"cb": 62.49, "syn": 100.0, "fc": 55.13, "ast": 80.35}

    print(f"\n{'=' * 70}")
    print(f"  {VERSION} RESULTS (Average %)")
    print(f"{'=' * 70}")
    print(f"  CodeBLEU:                {avg_cb:>6.2f}%")
    print(f"  Syntax Validity:         {avg_syn:>6.2f}%")
    print(f"  Functional Correctness:  {avg_fc:>6.2f}%")
    print(f"  AST Match:               {avg_ast:>6.2f}%")
    print(f"  Avg Inference Time:        {avg_time} ms")
    print(f"  Training Time:           {train_time}s ({train_time/60:.1f} min)")
    print(f"{'=' * 70}")

    print(f"\n  {'Metric':<22s} {'Base':>7s} {'v1':>7s} {'v2':>7s} {'v3':>7s} {'v4':>7s} {'vs Base':>9s}")
    print(f"  {'-'*22} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*9}")
    for name, bval, v1val, v2val, v3val, vval in [
        ("CodeBLEU", base["cb"], llama_v1["cb"], llama_v2["cb"], llama_v3["cb"], avg_cb),
        ("Syntax", base["syn"], llama_v1["syn"], llama_v2["syn"], llama_v3["syn"], avg_syn),
        ("Func Corr", base["fc"], llama_v1["fc"], llama_v2["fc"], llama_v3["fc"], avg_fc),
        ("AST Match", base["ast"], llama_v1["ast"], llama_v2["ast"], llama_v3["ast"], avg_ast),
    ]:
        if bval > 0:
            pct = (vval - bval) / bval * 100
            arrow = "UP" if pct > 0 else "DN"
            print(f"  {name:<22s} {bval:>6.1f}% {v1val:>6.1f}% {v2val:>6.1f}% {v3val:>6.1f}% {vval:>6.1f}% {arrow} {abs(pct):.1f}%")

    print(f"\n  CROSS-MODEL: vs Qwen v6 (best)")
    for name, qval, lval in [
        ("CodeBLEU", qwen_v6["cb"], avg_cb),
        ("Syntax", qwen_v6["syn"], avg_syn),
        ("Func Corr", qwen_v6["fc"], avg_fc),
        ("AST Match", qwen_v6["ast"], avg_ast),
    ]:
        diff = lval - qval
        arrow = "UP" if diff > 0 else "DOWN"
        print(f"  {name:<25s}  Qwen v6: {qval:>6.2f}%  Llama v4: {lval:>6.2f}%  ({arrow} {abs(diff):.2f}%)")

    print(f"\n  50% IMPROVEMENT TARGETS:")
    targets = {"cb": min(base["cb"]*1.5, 100), "syn": 100.0,
               "fc": min(base["fc"]*1.5, 100), "ast": min(base["ast"]*1.5, 100)}
    for name, tval, aval in [
        ("CodeBLEU", targets["cb"], avg_cb),
        ("Syntax Validity", targets["syn"], avg_syn),
        ("Func Correctness", targets["fc"], avg_fc),
        ("AST Match", targets["ast"], avg_ast),
    ]:
        status = "HIT" if aval >= tval else "MISS"
        print(f"  {name:<25s} target: {tval:>6.2f}%  actual: {aval:>6.2f}%  [{status}]")

    # ── Save ─────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(os.path.join(OUTPUT_DIR, f"finetuned_{VERSION}_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "CodeBLEU_%", "Syntax_%", "FuncCorr_%", "AST_%", "Avg_ms", "Train_s"])
        w.writerow([f"Llama-3.1-8B ({VERSION})", f"{avg_cb:.2f}", f"{avg_syn:.2f}",
                     f"{avg_fc:.2f}", f"{avg_ast:.2f}", avg_time, train_time])
    logger.info(f"Saved: {OUTPUT_DIR}/finetuned_{VERSION}_results.csv")

    with open(os.path.join(OUTPUT_DIR, "per_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "syntax_valid", "codebleu", "bleu", "weighted_bleu",
            "syntax_match", "dataflow_match", "functional_correctness",
            "ast_match", "time_ms"
        ])
        w.writeheader()
        for r in per_sample:
            w.writerow({k: r[k] for k in w.fieldnames})
    logger.info(f"Saved: {OUTPUT_DIR}/per_sample.csv")

    with open(os.path.join(OUTPUT_DIR, "eval_summary.json"), "w") as f:
        json.dump({
            "model": f"Llama-3.1-8B-Instruct (LoRA {VERSION})",
            "version": VERSION,
            "config": VERSION_DESC,
            "samples": N,
            "codebleu_pct": round(avg_cb, 2),
            "syntax_validity_pct": round(avg_syn, 2),
            "functional_correctness_pct": round(avg_fc, 2),
            "ast_match_pct": round(avg_ast, 2),
            "avg_time_ms": avg_time,
            "training_time_s": train_time,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "epochs": NUM_EPOCHS,
            "train_samples": len(train_split),
        }, f, indent=2)
    logger.info(f"Saved: {OUTPUT_DIR}/eval_summary.json")

    # Cleanup
    del model, base_model
    torch.cuda.empty_cache()

    print(f"\n  Results: {OUTPUT_DIR}/")
    print(f"  Graphs:  {GRAPH_DIR}/")
    print(f"\n{'=' * 60}")
    print(f"  {VERSION} COMPLETE")
    print(f"  Adapter:  {ADAPTER_DIR}")
    print(f"  Graphs:   {GRAPH_DIR}/{VERSION}_loss_curves.png")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
