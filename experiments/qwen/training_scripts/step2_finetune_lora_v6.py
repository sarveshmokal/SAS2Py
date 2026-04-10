"""
step2_finetune_lora_v6.py — LoRA v6: Max Data + Min Parameters
================================================================
Strategy:
  - Merge validation into training: 164 + 31 = 195 samples
  - Tiny LoRA r=8 (was 64) → ~9.4M trainable params (was 73M)
  - Forces generalization: can't memorize with so few params
  - No val set → fixed 3 epochs, no early stopping
  - Mild augmentation → ~273 samples
  - LR 2e-4 (v1 proven), dropout 0.10 (stronger for small LoRA)
  - Loss curves saved to graphs/

Run: python step2_finetune_lora_v6.py
"""

import json, ast, re, os, sys, csv, time, math, random, copy
import logging, warnings, torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from difflib import SequenceMatcher
from transformers import TrainerCallback

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=SyntaxWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
TRAIN_FILE = os.path.join(DATA_DIR, "Final_Dataset_PERFECT.json")
VAL_FILE = os.path.join(DATA_DIR, "validation_dataset_FINAL_100.json")
TEST_FILE = os.path.join(DATA_DIR, "test_dataset_FINAL_100.json")
BASE_SUMMARY = os.path.join(SCRIPT_DIR, "results", "eval_base", "eval_summary.json")

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
MODEL_CACHE = os.path.join(SCRIPT_DIR, "models", "qwen_baseline")
LORA_OUTPUT = os.path.join(SCRIPT_DIR, "models", "qwen_lora_v6")
EVAL_OUTPUT = os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v6")
GRAPH_DIR = os.path.join(SCRIPT_DIR, "graphs")

# Load all previous summaries dynamically
PREV_VERSIONS = [
    ("base", os.path.join(SCRIPT_DIR, "results", "eval_base", "eval_summary.json")),
    ("v1", os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v1", "eval_summary.json")),
    ("v2", os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v2", "eval_summary.json")),
    ("v3", os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v3", "eval_summary.json")),
    ("v4", os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v4", "eval_summary.json")),
    ("v5", os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v5", "eval_summary.json")),
]

PARAPHRASES = [
    "Translate the following SAS code into Python. Maintain the exact variable names, business logic, and mapping categories.",
    "Convert this SAS code to equivalent Python code. Keep variable names and logic identical.",
    "Rewrite this SAS program in Python. Preserve all variable names, business rules, and category mappings.",
    "Transform the SAS code below into Python. Maintain exact variable names and business logic.",
    "Please translate this SAS code into Python, keeping the same variable names and mapping categories.",
    "Convert the following SAS code into Python while preserving variable names and business logic exactly.",
]

def augment_mild(data):
    random.seed(42)
    augmented = list(data)
    for item in data:
        if random.random() < 0.4:
            aug = copy.deepcopy(item)
            aug["instruction"] = random.choice(PARAPHRASES)
            augmented.append(aug)
    random.shuffle(augmented)
    return augmented


# ══════════════════════════════════════════════════════════════════════════════
# LOSS LOGGER + PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

class LossLoggerCallback(TrainerCallback):
    def __init__(self):
        self.train_losses = []
        self.eval_losses = []
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None: return
        step = state.global_step
        if "loss" in logs: self.train_losses.append((step, logs["loss"]))
        if "eval_loss" in logs: self.eval_losses.append((step, logs["eval_loss"]))


def plot_loss_curves(loss_logger, train_time, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    if loss_logger.train_losses:
        steps_t, losses_t = zip(*loss_logger.train_losses)
        ax.plot(steps_t, losses_t, color="#2563EB", linewidth=1.5,
                label="Training Loss", alpha=0.85)

    if loss_logger.eval_losses:
        steps_e, losses_e = zip(*loss_logger.eval_losses)
        ax.plot(steps_e, losses_e, color="#DC2626", linewidth=2.5,
                label="Validation Loss", marker="o", markersize=8)
        best_idx = np.argmin(losses_e)
        ax.scatter([steps_e[best_idx]], [losses_e[best_idx]],
                   color="#16A34A", s=150, zorder=5, marker="*",
                   label=f"Best Val Loss: {losses_e[best_idx]:.4f} (step {steps_e[best_idx]})")

    ax.set_xlabel("Training Step", fontsize=13)
    ax.set_ylabel("Loss", fontsize=13)
    ax.set_title("SAS2Py LoRA v6 — Training & Validation Loss\n"
                 "(Merged train+val data, LoRA r=8)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    info = (f"Model: Qwen2.5-Coder-1.5B | LoRA r=8 | lr=2e-4 | dropout=0.10\n"
            f"Train: 195 orig + aug | Time: {train_time:.0f}s | GPU: H200 NVL")
    ax.text(0.02, 0.98, info, transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        p = os.path.join(save_dir, f"v6_loss_curves.{ext}")
        fig.savefig(p, dpi=200 if ext == "png" else None, bbox_inches="tight")
        logger.info(f"Saved: {p}")
    plt.close(fig)

    # Raw CSV
    p = os.path.join(save_dir, "v6_loss_data.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "train_loss", "val_loss"])
        all_steps = sorted(set(s for s, _ in loss_logger.train_losses) |
                           set(s for s, _ in loss_logger.eval_losses))
        td = dict(loss_logger.train_losses)
        ed = dict(loss_logger.eval_losses)
        for s in all_steps:
            w.writerow([s, td.get(s, ""), ed.get(s, "")])
    logger.info(f"Saved: {p}")


# ══════════════════════════════════════════════════════════════════════════════
# FINE-TUNING
# ══════════════════════════════════════════════════════════════════════════════

def finetune():
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        TrainingArguments, Trainer, DataCollatorForSeq2Seq
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from torch.utils.data import Dataset

    os.makedirs(LORA_OUTPUT, exist_ok=True)

    # ── Merge train + val ─────────────────────────────────────────
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        train_raw = json.load(f)
    logger.info(f"Original train: {len(train_raw)}")

    if os.path.exists(VAL_FILE):
        with open(VAL_FILE, "r", encoding="utf-8") as f:
            val_raw = json.load(f)
        train_raw.extend(val_raw)
        logger.info(f"Merged val ({len(val_raw)}) → total: {len(train_raw)}")

    # Hold out 10% for val loss monitoring (from merged set)
    random.seed(42)
    random.shuffle(train_raw)
    split = max(10, int(len(train_raw) * 0.1))
    val_split = train_raw[:split]
    train_split = train_raw[split:]
    logger.info(f"Split: {len(train_split)} train / {len(val_split)} val")

    # Augment training only
    train_aug = augment_mild(train_split)
    logger.info(f"After augmentation: {len(train_aug)} train samples")

    # ── Load model ────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=MODEL_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, cache_dir=MODEL_CACHE,
        torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)

    mem = torch.cuda.memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info(f"GPU: {mem:.1f}GB / {total:.1f}GB — {torch.cuda.get_device_name(0)}")

    # ── Tiny LoRA r=8 ─────────────────────────────────────────────
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,               # tiny — forces generalization
        lora_alpha=16,     # 2x rank
        lora_dropout=0.10, # stronger dropout for small adapter
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    trainable, total_params = model.get_nb_trainable_parameters()
    logger.info(f"Trainable: {trainable:,} / {total_params:,} ({100*trainable/total_params:.2f}%)")

    # ── Dataset ───────────────────────────────────────────────────
    class SAS2PyDataset(Dataset):
        def __init__(self, data, tokenizer, max_length=1024):
            self.samples = []
            for item in data:
                prompt = f"{item['instruction']}\n\nSAS:\n{item['input']}\n\nPython:\n"
                full = prompt + item["output"] + tokenizer.eos_token
                tokenized = tokenizer(full, truncation=True, max_length=max_length,
                                      padding=False, return_tensors=None)
                prompt_tok = tokenizer(prompt, truncation=True, max_length=max_length,
                                       padding=False, return_tensors=None)
                prompt_len = len(prompt_tok["input_ids"])
                labels = [-100]*prompt_len + tokenized["input_ids"][prompt_len:]
                labels = labels[:len(tokenized["input_ids"])]
                self.samples.append({"input_ids":tokenized["input_ids"],
                    "attention_mask":tokenized["attention_mask"],"labels":labels})
        def __len__(self): return len(self.samples)
        def __getitem__(self, idx): return self.samples[idx]

    train_dataset = SAS2PyDataset(train_aug, tokenizer)
    val_dataset = SAS2PyDataset(val_split, tokenizer)
    logger.info(f"Tokenized: {len(train_dataset)} train / {len(val_dataset)} val")

    # ── Training ──────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=os.path.join(LORA_OUTPUT, "checkpoints"),
        num_train_epochs=3,                    # fixed
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,         # effective batch=16
        learning_rate=2e-4,                    # v1's proven LR
        lr_scheduler_type="cosine",
        warmup_ratio=0.10,
        weight_decay=0.02,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=1,                       # every step for smooth curves
        eval_strategy="steps",
        eval_steps=5,
        save_strategy="steps",
        save_steps=5,
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=False,
        seed=42,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, return_tensors="pt")
    loss_logger = LossLoggerCallback()

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_dataset, eval_dataset=val_dataset,
        data_collator=data_collator, callbacks=[loss_logger],
    )

    logger.info("=" * 55)
    logger.info("  STARTING v6: Max Data + Tiny LoRA r=8")
    logger.info(f"  r=8, dropout=0.10, lr=2e-4, 3 epochs")
    logger.info(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    logger.info(f"  Trainable params: {trainable:,}")
    logger.info("=" * 55)

    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0
    logger.info(f"Training: {train_time:.0f}s ({train_time/60:.1f} min)")

    plot_loss_curves(loss_logger, train_time, GRAPH_DIR)

    model.save_pretrained(LORA_OUTPUT)
    tokenizer.save_pretrained(LORA_OUTPUT)
    logger.info(f"LoRA v6 saved: {LORA_OUTPUT}")

    del model, trainer
    torch.cuda.empty_cache()
    return train_time, loss_logger


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION (identical metrics)
# ══════════════════════════════════════════════════════════════════════════════

def build_prompt(sas):
    return ("Translate the following SAS code into Python. "
            "Maintain the exact variable names, business logic, and mapping categories.\n\n"
            f"SAS:\n{sas}\n\nPython:\n")

def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=768, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def post_process(code):
    if not code: return ""
    for tok in ["<|fim_prefix|>","<|fim_middle|>","<|fim_suffix|>","<|fim_pad|>",
                "<|endoftext|>","<|end|>","<|file_sep|>","<|repo_name|>"]:
        if tok in code: code = code.split(tok)[0]
    code = re.sub(r"```python\s*", "", code); code = re.sub(r"```\s*$", "", code)
    lines = code.split("\n"); cleaned, started = [], False
    for line in lines:
        s = line.strip()
        if not started:
            if (s.startswith("(") and s.endswith(")")) or s == "": continue
            if s.lower().startswith(("here","note:","the ","this ")): continue
        if s.startswith(("import ","from ","#")) or re.match(r'^[a-zA-Z_]', s): started = True
        if started: cleaned.append(line)
    code = "\n".join(cleaned).strip()
    code = re.sub(r"^\s*(proc\s+\w+.*?;|run\s*;|quit\s*;).*$", "", code, flags=re.MULTILINE|re.IGNORECASE)
    return code.strip()

def tokenize_code(c):
    c = re.sub(r'#.*$', '', c, flags=re.MULTILINE)
    return [t.lower() for t in re.findall(r'[a-zA-Z_]\w*|[^\s\w]|\d+', c) if t.strip()]

def get_ngrams(t, n):
    return Counter(tuple(t[i:i+n]) for i in range(len(t)-n+1))

KW = {'import','from','as','def','class','return','yield','if','elif','else',
      'for','while','break','continue','try','except','finally','raise','with',
      'assert','and','or','not','in','is','lambda','pass','True','False','None',
      'pd','np','DataFrame','read_csv','read_sas','to_csv','to_excel','groupby',
      'merge','sort_values','drop_duplicates','reset_index','rename','copy','agg',
      'apply','fillna','dropna','where','query','assign'}

def calc_bleu(ref, hyp):
    rt, ht = tokenize_code(ref), tokenize_code(hyp)
    if not ht or not rt: return 0.0
    precs = []
    for n in range(1, 5):
        rn, hn = get_ngrams(rt, n), get_ngrams(ht, n)
        tot = sum(hn.values())
        if tot == 0: precs.append(0.0); continue
        m = sum(min(hn[g], rn.get(g, 0)) for g in hn)
        precs.append(m/tot if n == 1 else (m+1)/(tot+1))
    if precs[0] == 0: return 0.0
    bp = min(1.0, math.exp(1 - len(rt)/max(len(ht), 1)))
    return bp * math.exp(sum(math.log(max(p, 1e-10)) for p in precs) / 4)

def calc_weighted_bleu(ref, hyp):
    rt, ht = tokenize_code(ref), tokenize_code(hyp)
    if not ht or not rt: return 0.0
    rc, hc = Counter(rt), Counter(ht)
    wm = sum(min(c, rc.get(t,0))*(2 if t in KW else 1) for t,c in hc.items())
    wt = sum(c*(2 if t in KW else 1) for t,c in hc.items())
    return wm/wt if wt > 0 else 0.0

def calc_syntax_match(ref, hyp):
    def sub(code, md=3):
        try: tree = ast.parse(code)
        except SyntaxError: return set()
        st = set()
        def w(n, d=0):
            if d > md: return type(n).__name__
            ch = [w(c,d+1) for c in ast.iter_child_nodes(n)]
            sig = f"{type(n).__name__}({','.join(sorted(ch))})"
            st.add(sig); return type(n).__name__
        w(tree); return st
    rs, hs = sub(ref), sub(hyp)
    if not rs and not hs: return 1.0
    if not rs or not hs: return 0.0
    m = rs & hs; p = len(m)/len(hs); r = len(m)/len(rs)
    return 2*p*r/(p+r) if (p+r) > 0 else 0.0

def calc_dataflow(ref, hyp):
    def ch(code):
        c = set()
        try: tree = ast.parse(code)
        except SyntaxError: return c
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name): c.add((t.id,"def"))
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load): c.add((n.id,"use"))
            elif isinstance(n, ast.Attribute): c.add((n.attr,"use"))
            elif isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name): c.add((n.func.id,"call"))
                elif isinstance(n.func, ast.Attribute): c.add((n.func.attr,"call"))
        return c
    rc, hc = ch(ref), ch(hyp)
    if not rc and not hc: return 1.0
    if not rc or not hc: return 0.0
    m = rc & hc; p = len(m)/len(hc); r = len(m)/len(rc)
    return 2*p*r/(p+r) if (p+r) > 0 else 0.0

def calc_codebleu(ref, hyp):
    b=calc_bleu(ref,hyp); wb=calc_weighted_bleu(ref,hyp)
    sm=calc_syntax_match(ref,hyp); df=calc_dataflow(ref,hyp)
    return {"codebleu":round(.25*b+.25*wb+.25*sm+.25*df,4),
            "bleu":round(b,4),"weighted_bleu":round(wb,4),
            "syntax_match":round(sm,4),"dataflow_match":round(df,4)}

def check_syntax(code):
    if not code or not code.strip(): return False
    try: ast.parse(code); return True
    except SyntaxError: return False

def calc_functional(ref, hyp):
    def ops(code):
        o = {"vars":set(),"methods":set(),"imports":set(),"strings":set()}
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
    def jac(a,b):
        if not a and not b: return 1.0
        if not a or not b: return 0.0
        return len(a&b)/len(a|b)
    r, h = ops(ref), ops(hyp)
    return round(.35*jac(r["methods"],h["methods"])+.30*jac(r["vars"],h["vars"])+
                 .15*jac(r["imports"],h["imports"])+.20*jac(r["strings"],h["strings"]), 4)

def calc_ast_match(ref, hyp):
    try: rt = ast.parse(ref)
    except SyntaxError: return 0.0
    try: ht = ast.parse(hyp)
    except SyntaxError: return 0.0
    rtc = Counter(type(n).__name__ for n in ast.walk(rt))
    htc = Counter(type(n).__name__ for n in ast.walk(ht))
    ak = set(rtc)|set(htc)
    if ak:
        dot = sum(rtc.get(k,0)*htc.get(k,0) for k in ak)
        m1 = sum(v**2 for v in rtc.values())**0.5; m2 = sum(v**2 for v in htc.values())**0.5
        ns = dot/(m1*m2) if m1>0 and m2>0 else 0.0
    else: ns = 1.0
    rs = [type(n).__name__ for n in ast.walk(rt)]
    hs = [type(n).__name__ for n in ast.walk(ht)]
    ss = SequenceMatcher(None, rs, hs).ratio()
    def td(n, d=0):
        ch = list(ast.iter_child_nodes(n))
        return max((td(c,d+1) for c in ch), default=d)
    ds = 1.0 - abs(td(rt)-td(ht))/max(td(rt), td(ht), 1)
    return round(.4*ns+.4*ss+.2*ds, 4)

def evaluate_model(model, tokenizer, test_data):
    all_cb, all_syn, all_fc, all_ast, all_ms = [], [], [], [], []
    per_sample = []
    print(f"\n{'#':>3} {'Syn':>5} {'CodeBLEU':>10} {'AST':>8} {'FuncCorr':>10} {'Time':>8}")
    print("-" * 50)
    for i, s in enumerate(test_data):
        sas, ref = s["input"], s["output"]
        t0 = time.time()
        raw = generate(model, tokenizer, build_prompt(sas))
        ms = round((time.time()-t0)*1000)
        gen = post_process(raw)
        cb = calc_codebleu(ref, gen); valid = check_syntax(gen)
        fc = calc_functional(ref, gen); am = calc_ast_match(ref, gen)
        all_cb.append(cb["codebleu"]); all_syn.append(1 if valid else 0)
        all_fc.append(fc); all_ast.append(am); all_ms.append(ms)
        per_sample.append({"id":i+1,"syntax_valid":int(valid),
            "codebleu":cb["codebleu"],"bleu":cb["bleu"],"weighted_bleu":cb["weighted_bleu"],
            "syntax_match":cb["syntax_match"],"dataflow_match":cb["dataflow_match"],
            "functional_correctness":fc,"ast_match":am,"time_ms":ms})
        print(f"{i+1:>3} {'Y' if valid else 'N':>5} {cb['codebleu']:>10.4f} {am:>8.4f} {fc:>10.4f} {ms:>7}ms")
    return {
        "codebleu_pct":round(np.mean(all_cb)*100,2),
        "syntax_validity_pct":round(np.mean(all_syn)*100,2),
        "functional_correctness_pct":round(np.mean(all_fc)*100,2),
        "ast_match_pct":round(np.mean(all_ast)*100,2),
        "avg_time_ms":round(np.mean(all_ms)),
    }, per_sample


# ══════════════════════════════════════════════════════════════════════════════
# COMPARISON + SAVE
# ══════════════════════════════════════════════════════════════════════════════

def compare_and_save(avgs, per_sample, train_time):
    os.makedirs(EVAL_OUTPUT, exist_ok=True)
    N = len(per_sample)

    prev = {}
    for label, path in PREV_VERSIONS:
        if os.path.exists(path):
            with open(path) as f: prev[label] = json.load(f)

    metrics = [("CodeBLEU","codebleu_pct"),("Syntax Validity","syntax_validity_pct"),
               ("Func Correctness","functional_correctness_pct"),("AST Match","ast_match_pct")]

    print("\n" + "=" * 90)
    print("  v6 RESULTS (Average %)")
    print("=" * 90)
    print(f"  CodeBLEU:                {avgs['codebleu_pct']:>6.2f}%")
    print(f"  Syntax Validity:         {avgs['syntax_validity_pct']:>6.2f}%")
    print(f"  Functional Correctness:  {avgs['functional_correctness_pct']:>6.2f}%")
    print(f"  AST Match:               {avgs['ast_match_pct']:>6.2f}%")
    print(f"  Avg Inference Time:      {avgs['avg_time_ms']:>6.0f} ms")
    print(f"  Training Time:           {train_time:.0f}s ({train_time/60:.1f} min)")
    print("=" * 90)

    if "base" in prev:
        versions = [k for k in ["base","v1","v2","v3","v4","v5"] if k in prev]
        print(f"\n  {'Metric':<22}", end="")
        for k in versions: print(f" {k:>8}", end="")
        print(f" {'v6':>8} {'vs Base':>10}")
        print(f"  {'-'*22}", end="")
        for k in versions: print(f" {'-'*8}", end="")
        print(f" {'-'*8} {'-'*10}")

        for label, key in metrics:
            bv = prev["base"][key]
            line = f"  {label:<22}"
            for k in versions: line += f" {prev[k][key]:>7.2f}%"
            fv = avgs[key]
            delta = ((fv-bv)/bv*100) if bv > 0 else 0
            line += f" {fv:>7.2f}% {'UP' if fv>bv else 'DOWN'} {abs(delta):.1f}%"
            print(line)

        line = f"  {'Avg Time (ms)':<22}"
        for k in versions: line += f" {prev[k].get('avg_time_ms',0):>8.0f}"
        line += f" {avgs['avg_time_ms']:>8.0f}"
        print(line)
        print("=" * 90)

        print("\n  50% IMPROVEMENT TARGETS:")
        for label, key in metrics:
            bv = prev["base"][key]
            target = min(bv*1.5, 100)
            actual = avgs[key]
            hit = "HIT" if actual >= target else "MISS"
            print(f"  {label:<22} target: {target:>6.2f}%  actual: {actual:>6.2f}%  [{hit}]")

    # ── Save ──────────────────────────────────────────────────────
    p = os.path.join(EVAL_OUTPUT, "finetuned_v6_results.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model","CodeBLEU_%","Syntax_Validity_%","Functional_Correctness_%",
                     "AST_Match_%","Avg_Time_ms","Training_Time_s","Samples"])
        w.writerow(["Qwen2.5-Coder-1.5B (LoRA v6)",
                     f"{avgs['codebleu_pct']:.2f}",f"{avgs['syntax_validity_pct']:.2f}",
                     f"{avgs['functional_correctness_pct']:.2f}",f"{avgs['ast_match_pct']:.2f}",
                     f"{avgs['avg_time_ms']:.0f}",f"{train_time:.0f}",N])
    logger.info(f"Saved: {p}")

    p = os.path.join(EVAL_OUTPUT, "comparison_all.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        versions = [k for k in ["base","v1","v2","v3","v4","v5"] if k in prev]
        headers = ["Metric"] + [f"{k}_%" for k in versions] + ["v6_%","Delta_vs_Base_%","Improvement_%"]
        w.writerow(headers)
        for label, key in metrics:
            row = [label] + [f"{prev[k][key]:.2f}" for k in versions]
            bv = prev.get("base",{}).get(key,0); fv = avgs[key]
            row.extend([f"{fv:.2f}", f"{fv-bv:+.2f}", f"{((fv-bv)/bv*100) if bv>0 else 0:+.1f}"])
            w.writerow(row)
    logger.info(f"Saved: {p}")

    p = os.path.join(EVAL_OUTPUT, "per_sample.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id","syntax_valid","codebleu","bleu","weighted_bleu",
            "syntax_match","dataflow_match","functional_correctness","ast_match","time_ms"])
        w.writeheader()
        for r in per_sample: w.writerow({k:r[k] for k in w.fieldnames})
    logger.info(f"Saved: {p}")

    p = os.path.join(EVAL_OUTPUT, "eval_summary.json")
    with open(p, "w") as f:
        json.dump({"model":"Qwen2.5-Coder-1.5B (LoRA v6)","samples":N,
                    **avgs,"training_time_s":round(train_time)}, f, indent=2)
    logger.info(f"Saved: {p}")

    print(f"\n  Results: {EVAL_OUTPUT}/")
    print(f"  Graphs:  {GRAPH_DIR}/")


# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  SAS2Py — v6: Max Data + Tiny LoRA r=8")
    print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    for n, p in [("Train",TRAIN_FILE),("Test",TEST_FILE)]:
        if not os.path.exists(p): logger.error(f"{n} not found: {p}"); sys.exit(1)

    train_time, loss_logger = finetune()

    logger.info("Loading v6 for evaluation...")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(LORA_OUTPUT, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, cache_dir=MODEL_CACHE,
        torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base_model, LORA_OUTPUT)
    model = model.merge_and_unload(); model.eval()

    with open(TEST_FILE, "r", encoding="utf-8") as f: test_data = json.load(f)
    avgs, per_sample = evaluate_model(model, tokenizer, test_data)
    compare_and_save(avgs, per_sample, train_time)

    del model, base_model, tokenizer; torch.cuda.empty_cache()
    print("\n" + "=" * 60)
    print("  v6 COMPLETE")
    print(f"  Adapter:  models/qwen_lora_v6/")
    print(f"  Graphs:   graphs/v6_loss_curves.png")
    print("=" * 60)

if __name__ == "__main__":
    main()
