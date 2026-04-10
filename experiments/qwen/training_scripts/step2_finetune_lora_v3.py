"""
step2_finetune_lora_v3.py — LoRA v3: Refined v1
=================================================
Analysis:
  v1: rank=64, lr=2e-4     → 57.31% CodeBLEU (best) but overfit after epoch 2
  v2: rank=32, lr=5e-5     → 56.53% CodeBLEU (too conservative, barely learned)

v3 strategy: Keep v1's rank=64 (it learned well), fix overfitting surgically:
  - LR 1e-4 (halved from v1, but 2x v2 — sweet spot)
  - rank=64 (v1's capacity worked)
  - dropout=0.08 (slight bump from v1's 0.05)
  - NO label smoothing (hurt v2)
  - Early stopping patience=2 + eval every 10 steps (catch sweet spot)
  - Mild augmentation: instruction paraphrase only (not noisy whitespace)
  - max_grad_norm=0.5 (prevent gradient spikes)
  - weight_decay=0.03
  - max 6 epochs (v1 peaked at epoch 2, give more room with lower LR)
  - max_new_tokens=768 (help with complex samples)

Run: python step2_finetune_lora_v3.py
"""

import json, ast, re, os, sys, csv, time, math, random, copy
import logging, warnings, torch
import numpy as np
from collections import Counter
from difflib import SequenceMatcher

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
V1_SUMMARY = os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v1", "eval_summary.json")
V2_SUMMARY = os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v2", "eval_summary.json")

MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
MODEL_CACHE = os.path.join(SCRIPT_DIR, "models", "qwen_baseline")
LORA_OUTPUT = os.path.join(SCRIPT_DIR, "models", "qwen_lora_v3")
EVAL_OUTPUT = os.path.join(SCRIPT_DIR, "results", "eval_finetuned_v3")


# ══════════════════════════════════════════════════════════════════════════════
# MILD AUGMENTATION (instruction paraphrase only — no noisy whitespace)
# ══════════════════════════════════════════════════════════════════════════════

PARAPHRASES = [
    "Translate the following SAS code into Python. Maintain the exact variable names, business logic, and mapping categories.",
    "Convert this SAS code to equivalent Python code. Keep variable names and logic identical.",
    "Rewrite this SAS program in Python. Preserve all variable names, business rules, and category mappings.",
    "Transform the SAS code below into Python. Maintain exact variable names and business logic.",
    "Please translate this SAS code into Python, keeping the same variable names and mapping categories.",
    "Convert the following SAS code into Python while preserving variable names and business logic exactly.",
]

def augment_mild(data):
    """Mild augmentation: just vary the instruction phrasing for ~40% of samples."""
    random.seed(42)
    augmented = list(data)  # keep all originals
    for item in data:
        if random.random() < 0.4:
            aug = copy.deepcopy(item)
            aug["instruction"] = random.choice(PARAPHRASES)
            augmented.append(aug)
    random.shuffle(augmented)
    return augmented


# ══════════════════════════════════════════════════════════════════════════════
# FINE-TUNING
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

    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        train_raw = json.load(f)
    logger.info(f"Original training: {len(train_raw)}")

    train_aug = augment_mild(train_raw)
    logger.info(f"After mild augmentation: {len(train_aug)}")

    val_raw = None
    if os.path.exists(VAL_FILE):
        with open(VAL_FILE, "r", encoding="utf-8") as f:
            val_raw = json.load(f)
        logger.info(f"Validation: {len(val_raw)}")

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

    # ── LoRA v3: Keep v1's rank, slightly more regularized ────────
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=64,              # same as v1 (this worked)
        lora_alpha=128,    # 2x rank
        lora_dropout=0.08, # slight bump from v1's 0.05
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    trainable, total_params = model.get_nb_trainable_parameters()
    logger.info(f"Trainable: {trainable:,} / {total_params:,} ({100*trainable/total_params:.2f}%)")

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

    train_dataset = SAS2PyDataset(train_aug, tokenizer)
    val_dataset = SAS2PyDataset(val_raw, tokenizer) if val_raw else None

    # ── Training v3: sweet spot between v1 and v2 ─────────────────
    training_args = TrainingArguments(
        output_dir=os.path.join(LORA_OUTPUT, "checkpoints"),
        num_train_epochs=6,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,         # effective batch = 16
        learning_rate=1e-4,                    # v1=2e-4, v2=5e-5 → sweet spot
        lr_scheduler_type="cosine",
        warmup_ratio=0.10,
        weight_decay=0.03,                     # v1=0.01, v2=0.05 → middle
        max_grad_norm=0.5,                     # NEW: clip gradients
        bf16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=10,                         # fine-grained eval
        save_strategy="steps",
        save_steps=10,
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
    callbacks = [EarlyStoppingCallback(early_stopping_patience=2)] if val_dataset else []

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_dataset, eval_dataset=val_dataset,
        data_collator=data_collator, callbacks=callbacks,
    )

    logger.info("=" * 50)
    logger.info("  STARTING FINE-TUNING v3")
    logger.info(f"  rank=64, dropout=0.08, lr=1e-4, grad_clip=0.5")
    logger.info(f"  Early stopping patience=2, eval every 10 steps")
    logger.info(f"  Train: {len(train_dataset)} | Val: {len(val_dataset) if val_dataset else 0}")
    logger.info("=" * 50)

    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0
    logger.info(f"Training complete in {train_time:.0f}s ({train_time/60:.1f} min)")

    model.save_pretrained(LORA_OUTPUT)
    tokenizer.save_pretrained(LORA_OUTPUT)
    logger.info(f"LoRA v3 saved: {LORA_OUTPUT}")

    del model, trainer
    torch.cuda.empty_cache()
    return train_time


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION (same metrics, 768 max tokens)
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

# ── Metrics ───────────────────────────────────────────────────────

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
    for label, path in [("base", BASE_SUMMARY), ("v1", V1_SUMMARY), ("v2", V2_SUMMARY)]:
        if os.path.exists(path):
            with open(path) as f: prev[label] = json.load(f)

    metrics = [("CodeBLEU","codebleu_pct"),("Syntax Validity","syntax_validity_pct"),
               ("Func Correctness","functional_correctness_pct"),("AST Match","ast_match_pct")]

    print("\n" + "=" * 75)
    print("  v3 RESULTS (Average %)")
    print("=" * 75)
    print(f"  CodeBLEU:                {avgs['codebleu_pct']:>6.2f}%")
    print(f"  Syntax Validity:         {avgs['syntax_validity_pct']:>6.2f}%")
    print(f"  Functional Correctness:  {avgs['functional_correctness_pct']:>6.2f}%")
    print(f"  AST Match:               {avgs['ast_match_pct']:>6.2f}%")
    print(f"  Avg Inference Time:      {avgs['avg_time_ms']:>6.0f} ms")
    print(f"  Training Time:           {train_time:.0f}s ({train_time/60:.1f} min)")
    print("=" * 75)

    # Full comparison table
    if "base" in prev:
        print(f"\n  {'Metric':<22}", end="")
        for k in ["base","v1","v2"]:
            if k in prev: print(f" {k:>8}", end="")
        print(f" {'v3':>8} {'vs Base':>10}")
        print(f"  {'-'*22}", end="")
        for k in ["base","v1","v2"]:
            if k in prev: print(f" {'-'*8}", end="")
        print(f" {'-'*8} {'-'*10}")

        for label, key in metrics:
            bv = prev["base"][key]
            line = f"  {label:<22}"
            for k in ["base","v1","v2"]:
                if k in prev: line += f" {prev[k][key]:>7.2f}%"
            fv = avgs[key]
            delta = ((fv-bv)/bv*100) if bv > 0 else 0
            line += f" {fv:>7.2f}% {'UP' if fv>bv else 'DOWN'} {abs(delta):.1f}%"
            print(line)

        bt = prev["base"].get("avg_time_ms", 0)
        line = f"  {'Avg Time (ms)':<22}"
        for k in ["base","v1","v2"]:
            if k in prev: line += f" {prev[k].get('avg_time_ms',0):>8.0f}"
        line += f" {avgs['avg_time_ms']:>8.0f}"
        print(line)
        print("=" * 75)

        print("\n  50% IMPROVEMENT TARGETS:")
        for label, key in metrics:
            bv = prev["base"][key]
            target = min(bv*1.5, 100)
            actual = avgs[key]
            hit = "HIT" if actual >= target else "MISS"
            print(f"  {label:<22} target: {target:>6.2f}%  actual: {actual:>6.2f}%  [{hit}]")

    # ── Save ──────────────────────────────────────────────────────
    p = os.path.join(EVAL_OUTPUT, "finetuned_v3_results.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model","CodeBLEU_%","Syntax_Validity_%","Functional_Correctness_%",
                     "AST_Match_%","Avg_Time_ms","Training_Time_s","Samples"])
        w.writerow(["Qwen2.5-Coder-1.5B (LoRA v3)",
                     f"{avgs['codebleu_pct']:.2f}",f"{avgs['syntax_validity_pct']:.2f}",
                     f"{avgs['functional_correctness_pct']:.2f}",f"{avgs['ast_match_pct']:.2f}",
                     f"{avgs['avg_time_ms']:.0f}",f"{train_time:.0f}",N])
    logger.info(f"Saved: {p}")

    # Full comparison CSV
    p = os.path.join(EVAL_OUTPUT, "comparison_all.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        headers = ["Metric"]
        for k in ["base","v1","v2"]:
            if k in prev: headers.append(f"{k}_%")
        headers.extend(["v3_%","Delta_vs_Base_%","Improvement_%"])
        w.writerow(headers)
        for label, key in metrics:
            row = [label]
            for k in ["base","v1","v2"]:
                if k in prev: row.append(f"{prev[k][key]:.2f}")
            bv = prev.get("base",{}).get(key,0)
            fv = avgs[key]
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
        json.dump({"model":"Qwen2.5-Coder-1.5B (LoRA v3)","samples":N,
                    **avgs,"training_time_s":round(train_time)}, f, indent=2)
    logger.info(f"Saved: {p}")

    print(f"\n  Saved to: {EVAL_OUTPUT}/")


# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  SAS2Py — v3: Refined v1 (sweet spot)")
    print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    for n, p in [("Train",TRAIN_FILE),("Test",TEST_FILE)]:
        if not os.path.exists(p): logger.error(f"{n} not found: {p}"); sys.exit(1)

    train_time = finetune()

    logger.info("Loading v3 for evaluation...")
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
    logger.info(f"Evaluating {len(test_data)} samples...")
    avgs, per_sample = evaluate_model(model, tokenizer, test_data)
    compare_and_save(avgs, per_sample, train_time)

    del model, base_model, tokenizer; torch.cuda.empty_cache()
    print("\n" + "=" * 60)
    print("  v3 COMPLETE — adapter: models/qwen_lora_v3/")
    print("=" * 60)

if __name__ == "__main__":
    main()
