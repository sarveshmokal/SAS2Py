"""
step2_finetune_lora_v2.py — LoRA v2: Anti-Overfitting
=======================================================
Changes from v1:
  - Early stopping (patience=2)
  - Lower LoRA rank 32 (was 64)
  - Higher dropout 0.10 (was 0.05)
  - Lower LR 5e-5 (was 2e-4)
  - Label smoothing 0.1
  - Data augmentation (comment variation, whitespace, alias shuffling)
  - Max 5 epochs (was 10) + early stop
  - Gradient accumulation 4 (smoother updates)

Run: python step2_finetune_lora_v2.py
"""

import json, ast, re, os, sys, csv, time, math, random, copy
import logging, warnings, torch
import numpy as np
from typing import List, Dict
from collections import Counter
from difflib import SequenceMatcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=SyntaxWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")

TRAIN_FILE = os.path.join(DATA_DIR, "Final_Dataset_PERFECT.json")
VAL_FILE = os.path.join(DATA_DIR, "validation_dataset_FINAL_100.json")
TEST_FILE = os.path.join(DATA_DIR, "test_dataset_FINAL_100.json")
BASE_SUMMARY = os.path.join(SCRIPT_DIR, "results", "eval_base", "eval_summary.json")
V1_SUMMARY = os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v1", "eval_summary.json")

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
MODEL_CACHE = os.path.join(SCRIPT_DIR, "models", "qwen_baseline")
LORA_OUTPUT = os.path.join(SCRIPT_DIR, "models", "qwen_lora_v2")
EVAL_OUTPUT = os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v2")


# ══════════════════════════════════════════════════════════════════════════════
# DATA AUGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def augment_sample(item):
    """Create augmented variants of a training sample."""
    augmented = []

    sas_code = item["input"]
    py_code = item["output"]
    instruction = item["instruction"]

    # Original always included
    augmented.append(item)

    # Aug 1: Add/vary Python comments
    if random.random() < 0.5:
        aug = copy.deepcopy(item)
        lines = py_code.split("\n")
        new_lines = []
        for line in lines:
            new_lines.append(line)
            # Randomly add a comment after assignment lines
            s = line.strip()
            if "=" in s and not s.startswith("#") and not s.startswith("if") and random.random() < 0.15:
                var = s.split("=")[0].strip()
                new_lines.append(f"    # Process {var}")
        aug["output"] = "\n".join(new_lines)
        augmented.append(aug)

    # Aug 2: Vary whitespace in SAS input (model should be robust to this)
    if random.random() < 0.5:
        aug = copy.deepcopy(item)
        sas_varied = re.sub(r'\t', '    ', sas_code)  # tabs to spaces
        sas_varied = re.sub(r'  +', lambda m: ' ' * random.randint(1, 4), sas_varied)
        aug["input"] = sas_varied
        augmented.append(aug)

    # Aug 3: Instruction paraphrase
    if random.random() < 0.4:
        aug = copy.deepcopy(item)
        paraphrases = [
            "Convert the following SAS code to equivalent Python code. Keep variable names and logic identical.",
            "Rewrite this SAS program in Python. Preserve all variable names, business rules, and category mappings.",
            "Transform the SAS code below into Python. Maintain exact variable names and business logic.",
            "Please translate this SAS code into Python, keeping the same variable names and mapping categories.",
        ]
        aug["instruction"] = random.choice(paraphrases)
        augmented.append(aug)

    return augmented


# ══════════════════════════════════════════════════════════════════════════════
# PART 1: FINE-TUNING
# ══════════════════════════════════════════════════════════════════════════════

def finetune():
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        TrainingArguments, Trainer, DataCollatorForSeq2Seq,
        EarlyStoppingCallback
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from torch.utils.data import Dataset

    os.makedirs(LORA_OUTPUT, exist_ok=True)

    # ── Load & augment data ───────────────────────────────────────
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        train_raw = json.load(f)
    logger.info(f"Original training examples: {len(train_raw)}")

    random.seed(42)
    train_augmented = []
    for item in train_raw:
        train_augmented.extend(augment_sample(item))
    random.shuffle(train_augmented)
    logger.info(f"After augmentation: {len(train_augmented)} examples")

    val_raw = None
    if os.path.exists(VAL_FILE):
        with open(VAL_FILE, "r", encoding="utf-8") as f:
            val_raw = json.load(f)
        logger.info(f"Validation examples: {len(val_raw)}")

    # ── Load model ────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, cache_dir=MODEL_CACHE, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, cache_dir=MODEL_CACHE,
        torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )

    mem = torch.cuda.memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info(f"GPU: {mem:.1f}GB / {total:.1f}GB — {torch.cuda.get_device_name(0)}")

    # ── LoRA v2: Lower rank, higher dropout ───────────────────────
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,                # was 64 — less capacity = less overfitting
        lora_alpha=64,       # 2x rank
        lora_dropout=0.10,   # was 0.05 — stronger regularization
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
                labels = [-100] * prompt_len + tokenized["input_ids"][prompt_len:]
                labels = labels[:len(tokenized["input_ids"])]
                self.samples.append({
                    "input_ids": tokenized["input_ids"],
                    "attention_mask": tokenized["attention_mask"],
                    "labels": labels,
                })
        def __len__(self): return len(self.samples)
        def __getitem__(self, idx): return self.samples[idx]

    train_dataset = SAS2PyDataset(train_augmented, tokenizer)
    val_dataset = SAS2PyDataset(val_raw, tokenizer) if val_raw else None
    logger.info(f"Train tokenized: {len(train_dataset)} | Val tokenized: {len(val_dataset) if val_dataset else 0}")

    # ── Training args v2 ──────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=os.path.join(LORA_OUTPUT, "checkpoints"),
        num_train_epochs=5,                    # was 10 — fewer epochs
        per_device_train_batch_size=4,         # smaller batch
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,         # effective batch = 16
        learning_rate=5e-5,                    # was 2e-4 — 4x lower
        lr_scheduler_type="cosine",
        warmup_ratio=0.15,                     # was 0.1 — longer warmup
        weight_decay=0.05,                     # was 0.01 — stronger decay
        label_smoothing_factor=0.1,            # NEW — prevents overconfidence
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",                 # eval more often
        eval_steps=20,                         # every 20 steps
        save_strategy="steps",
        save_steps=20,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=False,
        seed=42,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, return_tensors="pt")

    # ── Early stopping ────────────────────────────────────────────
    callbacks = []
    if val_dataset:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=3))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    logger.info("=" * 50)
    logger.info("  STARTING FINE-TUNING v2")
    logger.info(f"  LoRA rank=32, dropout=0.10, lr=5e-5")
    logger.info(f"  Early stopping patience=3, label_smoothing=0.1")
    logger.info(f"  Train samples: {len(train_dataset)} (augmented)")
    logger.info("=" * 50)

    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0
    logger.info(f"Training complete in {train_time:.0f}s ({train_time/60:.1f} min)")

    # Save
    model.save_pretrained(LORA_OUTPUT)
    tokenizer.save_pretrained(LORA_OUTPUT)
    logger.info(f"LoRA v2 saved to: {LORA_OUTPUT}")

    del model, trainer
    torch.cuda.empty_cache()
    return train_time


# ══════════════════════════════════════════════════════════════════════════════
# PART 2: EVALUATION (identical metrics)
# ══════════════════════════════════════════════════════════════════════════════

def build_prompt(sas_code):
    return ("Translate the following SAS code into Python. "
            "Maintain the exact variable names, business logic, and mapping categories.\n\n"
            f"SAS:\n{sas_code}\n\nPython:\n")

def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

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
    wm = sum(min(cnt, rc.get(t,0))*(2.0 if t in KEYWORDS else 1.0) for t,cnt in hc.items())
    wt = sum(cnt*(2.0 if t in KEYWORDS else 1.0) for t,cnt in hc.items())
    return wm/wt if wt > 0 else 0.0

def calc_syntax_match(ref, hyp):
    def subtrees(code, md=3):
        try: tree = ast.parse(code)
        except SyntaxError: return set()
        st = set()
        def w(n, d=0):
            if d > md: return type(n).__name__
            ch = [w(c,d+1) for c in ast.iter_child_nodes(n)]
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
                    if isinstance(t, ast.Name): ch.add((t.id,"def"))
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load): ch.add((n.id,"use"))
            elif isinstance(n, ast.Attribute): ch.add((n.attr,"use"))
            elif isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name): ch.add((n.func.id,"call"))
                elif isinstance(n.func, ast.Attribute): ch.add((n.func.attr,"call"))
        return ch
    rc, hc = chains(ref), chains(hyp)
    if not rc and not hc: return 1.0
    if not rc or not hc: return 0.0
    m = rc & hc; p = len(m)/len(hc); r = len(m)/len(rc)
    return 2*p*r/(p+r) if (p+r) > 0 else 0.0

def calc_codebleu(ref, hyp):
    b = calc_bleu(ref, hyp); wb = calc_weighted_bleu(ref, hyp)
    sm = calc_syntax_match(ref, hyp); df = calc_dataflow(ref, hyp)
    return {"codebleu": round(0.25*b+0.25*wb+0.25*sm+0.25*df, 4),
            "bleu": round(b,4), "weighted_bleu": round(wb,4),
            "syntax_match": round(sm,4), "dataflow_match": round(df,4)}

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
    return round(0.35*jac(r["methods"],h["methods"])+0.30*jac(r["vars"],h["vars"])+
                 0.15*jac(r["imports"],h["imports"])+0.20*jac(r["strings"],h["strings"]), 4)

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
    ds = 1.0 - abs(td(rt)-td(ht))/max(td(rt),td(ht),1)
    return round(0.4*ns+0.4*ss+0.2*ds, 4)


def evaluate_model(model, tokenizer, test_data):
    all_cb, all_syn, all_fc, all_ast, all_ms = [], [], [], [], []
    per_sample = []

    print(f"\n{'#':>3} {'Syn':>5} {'CodeBLEU':>10} {'AST':>8} {'FuncCorr':>10} {'Time':>8}")
    print("-" * 50)

    for i, sample in enumerate(test_data):
        sas, ref = sample["input"], sample["output"]
        t0 = time.time()
        raw = generate(model, tokenizer, build_prompt(sas))
        ms = round((time.time() - t0) * 1000)
        gen = post_process(raw)

        cb = calc_codebleu(ref, gen); valid = check_syntax(gen)
        fc = calc_functional(ref, gen); am = calc_ast_match(ref, gen)

        all_cb.append(cb["codebleu"]); all_syn.append(1 if valid else 0)
        all_fc.append(fc); all_ast.append(am); all_ms.append(ms)

        per_sample.append({
            "id": i+1, "syntax_valid": int(valid),
            "codebleu": cb["codebleu"], "bleu": cb["bleu"],
            "weighted_bleu": cb["weighted_bleu"],
            "syntax_match": cb["syntax_match"], "dataflow_match": cb["dataflow_match"],
            "functional_correctness": fc, "ast_match": am, "time_ms": ms,
        })

        print(f"{i+1:>3} {'Y' if valid else 'N':>5} {cb['codebleu']:>10.4f} {am:>8.4f} {fc:>10.4f} {ms:>7}ms")

    return {
        "codebleu_pct": round(np.mean(all_cb)*100, 2),
        "syntax_validity_pct": round(np.mean(all_syn)*100, 2),
        "functional_correctness_pct": round(np.mean(all_fc)*100, 2),
        "ast_match_pct": round(np.mean(all_ast)*100, 2),
        "avg_time_ms": round(np.mean(all_ms)),
    }, per_sample


# ══════════════════════════════════════════════════════════════════════════════
# PART 3: COMPARISON (Base + v1 + v2)
# ══════════════════════════════════════════════════════════════════════════════

def compare_and_save(avgs, per_sample, train_time):
    os.makedirs(EVAL_OUTPUT, exist_ok=True)
    N = len(per_sample)

    # Load previous results
    base, v1 = None, None
    if os.path.exists(BASE_SUMMARY):
        with open(BASE_SUMMARY) as f: base = json.load(f)
    if os.path.exists(V1_SUMMARY):
        with open(V1_SUMMARY) as f: v1 = json.load(f)

    # ── Print v2 results ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINE-TUNED v2 RESULTS (Average %)")
    print("=" * 60)
    print(f"  CodeBLEU:                {avgs['codebleu_pct']:>6.2f}%")
    print(f"  Syntax Validity:         {avgs['syntax_validity_pct']:>6.2f}%")
    print(f"  Functional Correctness:  {avgs['functional_correctness_pct']:>6.2f}%")
    print(f"  AST Match:               {avgs['ast_match_pct']:>6.2f}%")
    print(f"  Avg Inference Time:      {avgs['avg_time_ms']:>6.0f} ms")
    print(f"  Training Time:           {train_time:.0f}s ({train_time/60:.1f} min)")
    print("=" * 60)

    # ── 3-way comparison ──────────────────────────────────────────
    metrics = [
        ("CodeBLEU", "codebleu_pct"),
        ("Syntax Validity", "syntax_validity_pct"),
        ("Func Correctness", "functional_correctness_pct"),
        ("AST Match", "ast_match_pct"),
    ]

    if base:
        print("\n" + "=" * 70)
        header = f"  {'Metric':<22} {'Base':>8}"
        if v1: header += f" {'LoRA v1':>8}"
        header += f" {'LoRA v2':>8} {'vs Base':>10}"
        print(header)
        print(f"  {'-'*22} {'-'*8}", end="")
        if v1: print(f" {'-'*8}", end="")
        print(f" {'-'*8} {'-'*10}")

        for label, key in metrics:
            bv = base[key]
            fv = avgs[key]
            delta_pct = ((fv - bv) / bv * 100) if bv > 0 else 0
            line = f"  {label:<22} {bv:>7.2f}%"
            if v1: line += f" {v1[key]:>7.2f}%"
            line += f" {fv:>7.2f}% {'UP' if fv > bv else 'DOWN'} {abs(delta_pct):.1f}%"
            print(line)

        # Time
        bt = base.get("avg_time_ms", 0)
        line = f"  {'Avg Time (ms)':<22} {bt:>8.0f}"
        if v1: line += f" {v1.get('avg_time_ms', 0):>8.0f}"
        line += f" {avgs['avg_time_ms']:>8.0f}"
        print(line)
        print("=" * 70)

        # Target check
        print("\n  50% IMPROVEMENT TARGETS:")
        for label, key in metrics:
            bv = base[key]
            target = min(bv * 1.5, 100)
            actual = avgs[key]
            hit = "HIT" if actual >= target else "MISS"
            print(f"  {label:<22} target: {target:>6.2f}%  actual: {actual:>6.2f}%  [{hit}]")

    # ── Save CSVs ─────────────────────────────────────────────────

    # Summary
    p = os.path.join(EVAL_OUTPUT, "finetuned_v2_results.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "CodeBLEU_%", "Syntax_Validity_%",
                     "Functional_Correctness_%", "AST_Match_%", "Avg_Time_ms",
                     "Training_Time_s", "Samples"])
        w.writerow(["Qwen2.5-Coder-1.5B (LoRA v2)",
                     f"{avgs['codebleu_pct']:.2f}", f"{avgs['syntax_validity_pct']:.2f}",
                     f"{avgs['functional_correctness_pct']:.2f}", f"{avgs['ast_match_pct']:.2f}",
                     f"{avgs['avg_time_ms']:.0f}", f"{train_time:.0f}", N])
    logger.info(f"Saved: {p}")

    # Full comparison CSV (Base + v1 + v2)
    p = os.path.join(EVAL_OUTPUT, "comparison_all.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        headers = ["Metric", "Base_%"]
        if v1: headers.append("LoRA_v1_%")
        headers.extend(["LoRA_v2_%", "Delta_vs_Base_%", "Improvement_vs_Base_%"])
        w.writerow(headers)
        for label, key in metrics:
            bv = base[key] if base else 0
            row = [label, f"{bv:.2f}"]
            if v1: row.append(f"{v1[key]:.2f}")
            fv = avgs[key]
            delta = fv - bv
            pct = (delta/bv*100) if bv > 0 else 0
            row.extend([f"{fv:.2f}", f"{delta:+.2f}", f"{pct:+.1f}"])
            w.writerow(row)
    logger.info(f"Saved: {p}")

    # Per-sample
    p = os.path.join(EVAL_OUTPUT, "per_sample.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id","syntax_valid","codebleu","bleu","weighted_bleu",
            "syntax_match","dataflow_match","functional_correctness","ast_match","time_ms"
        ])
        w.writeheader()
        for r in per_sample:
            w.writerow({k: r[k] for k in w.fieldnames})
    logger.info(f"Saved: {p}")

    # JSON
    p = os.path.join(EVAL_OUTPUT, "eval_summary.json")
    with open(p, "w") as f:
        json.dump({"model": "Qwen2.5-Coder-1.5B (LoRA v2)", "samples": N,
                    **avgs, "training_time_s": round(train_time)}, f, indent=2)
    logger.info(f"Saved: {p}")

    print(f"\n  Saved to: {EVAL_OUTPUT}/")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  SAS2Py — Step 2 v2: LoRA Fine-tuning (Anti-Overfitting)")
    print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    for name, path in [("Train", TRAIN_FILE), ("Test", TEST_FILE)]:
        if not os.path.exists(path):
            logger.error(f"{name} not found: {path}"); sys.exit(1)

    # Phase 1: Fine-tune
    train_time = finetune()

    # Phase 2: Load merged model
    logger.info("Loading fine-tuned v2 for evaluation...")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(LORA_OUTPUT, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, cache_dir=MODEL_CACHE,
        torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base_model, LORA_OUTPUT)
    model = model.merge_and_unload()
    model.eval()

    # Phase 3: Evaluate
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    logger.info(f"Evaluating {len(test_data)} test samples...")
    avgs, per_sample = evaluate_model(model, tokenizer, test_data)

    # Phase 4: Compare + Save
    compare_and_save(avgs, per_sample, train_time)

    del model, base_model, tokenizer
    torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("  v2 COMPLETE — adapter: models/qwen_lora_v2/")
    print("=" * 60)


if __name__ == "__main__":
    main()
