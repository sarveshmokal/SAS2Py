"""
step1_eval_base.py — Evaluate BASE Qwen 2.5 Coder 1.5B
========================================================
Run from vault/SAS2Py/:
    python step1_eval_base.py

Output:
    results/eval_base/base_results.csv
    results/eval_base/per_sample.csv
"""

import json
import ast
import re
import os
import sys
import csv
import time
import math
import logging
import torch
import warnings
import numpy as np
from typing import List, Dict
from collections import Counter
from difflib import SequenceMatcher
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore", category=SyntaxWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_FILE = os.path.join(SCRIPT_DIR, "data", "test_dataset_FINAL_100.json")
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
MODEL_CACHE = os.path.join(SCRIPT_DIR, "models", "qwen_baseline")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "results", "eval_base")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

def load_model():
    os.makedirs(MODEL_CACHE, exist_ok=True)
    logger.info(f"Loading: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, cache_dir=MODEL_CACHE, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=MODEL_CACHE,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    mem = torch.cuda.memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info(f"GPU: {mem:.1f}GB / {total:.1f}GB — {torch.cuda.get_device_name(0)}")
    return model, tokenizer


def build_prompt(sas_code):
    return (
        "Translate the following SAS code into Python. "
        "Maintain the exact variable names, business logic, and mapping categories.\n\n"
        f"SAS:\n{sas_code}\n\nPython:\n"
    )


def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=512, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def post_process(code):
    if not code:
        return ""
    for tok in ["<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
                "<|fim_pad|>", "<|endoftext|>", "<|end|>", "<|file_sep|>", "<|repo_name|>"]:
        if tok in code:
            code = code.split(tok)[0]
    code = re.sub(r"```python\s*", "", code)
    code = re.sub(r"```\s*$", "", code)
    lines = code.split("\n")
    cleaned, started = [], False
    for line in lines:
        s = line.strip()
        if not started:
            if (s.startswith("(") and s.endswith(")")) or s == "":
                continue
            if s.lower().startswith(("here", "note:", "the ", "this ")):
                continue
        if s.startswith(("import ", "from ", "#")) or re.match(r'^[a-zA-Z_]', s):
            started = True
        if started:
            cleaned.append(line)
    code = "\n".join(cleaned).strip()
    code = re.sub(r"^\s*(proc\s+\w+.*?;|run\s*;|quit\s*;).*$", "", code, flags=re.MULTILINE | re.IGNORECASE)
    return code.strip()


# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════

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


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 50)
    print("  SAS2Py — BASE Model Evaluation")
    print("  Qwen2.5-Coder-1.5B (No Fine-tuning)")
    print("=" * 50)

    if not os.path.exists(TEST_FILE):
        logger.error(f"Not found: {TEST_FILE}")
        sys.exit(1)

    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    logger.info(f"Test samples: {len(test_data)}")

    model, tokenizer = load_model()

    all_codebleu, all_syntax, all_func, all_ast_m, all_time = [], [], [], [], []
    per_sample = []
    N = len(test_data)

    print(f"\n{'#':>3} {'Syn':>5} {'CodeBLEU':>10} {'AST':>8} {'FuncCorr':>10} {'Time':>8}")
    print("-" * 50)

    for i, sample in enumerate(test_data):
        sas, ref = sample["input"], sample["output"]
        t0 = time.time()
        raw = generate(model, tokenizer, build_prompt(sas))
        ms = round((time.time() - t0) * 1000)
        gen = post_process(raw)

        cb = calc_codebleu(ref, gen)
        valid = check_syntax(gen)
        fc = calc_functional(ref, gen)
        am = calc_ast_match(ref, gen)

        all_codebleu.append(cb["codebleu"])
        all_syntax.append(1 if valid else 0)
        all_func.append(fc)
        all_ast_m.append(am)
        all_time.append(ms)

        per_sample.append({
            "id": i+1, "syntax_valid": int(valid),
            "codebleu": cb["codebleu"], "bleu": cb["bleu"],
            "weighted_bleu": cb["weighted_bleu"],
            "syntax_match": cb["syntax_match"],
            "dataflow_match": cb["dataflow_match"],
            "functional_correctness": fc, "ast_match": am,
            "time_ms": ms, "sas_code": sas[:200],
            "reference": ref[:200], "generated": gen[:200],
        })

        sym = "Y" if valid else "N"
        print(f"{i+1:>3} {sym:>5} {cb['codebleu']:>10.4f} {am:>8.4f} {fc:>10.4f} {ms:>7}ms")

    # ── Results ───────────────────────────────────────────────────
    avg_cb = np.mean(all_codebleu) * 100
    avg_syn = np.mean(all_syntax) * 100
    avg_fc = np.mean(all_func) * 100
    avg_ast = np.mean(all_ast_m) * 100
    avg_ms = np.mean(all_time)

    print("\n" + "=" * 50)
    print("  BASE MODEL RESULTS (Average %)")
    print("=" * 50)
    print(f"  CodeBLEU:                {avg_cb:>6.2f}%")
    print(f"  Syntax Validity:         {avg_syn:>6.2f}%")
    print(f"  Functional Correctness:  {avg_fc:>6.2f}%")
    print(f"  AST Match:               {avg_ast:>6.2f}%")
    print(f"  Avg Inference Time:      {avg_ms:>6.0f} ms")
    print("=" * 50)

    print(f"\n  50% IMPROVEMENT TARGETS:")
    print(f"  CodeBLEU:          {avg_cb:.2f}% --> {min(avg_cb*1.5,100):.2f}%")
    print(f"  Syntax:            {avg_syn:.2f}% --> {min(avg_syn*1.5,100):.2f}%")
    print(f"  Func Correctness:  {avg_fc:.2f}% --> {min(avg_fc*1.5,100):.2f}%")
    print(f"  AST Match:         {avg_ast:.2f}% --> {min(avg_ast*1.5,100):.2f}%")

    # ── Save ──────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Summary CSV (1 row)
    p = os.path.join(OUTPUT_DIR, "base_results.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "CodeBLEU_%", "Syntax_Validity_%",
                     "Functional_Correctness_%", "AST_Match_%", "Avg_Time_ms", "Samples"])
        w.writerow(["Qwen2.5-Coder-1.5B (Base)",
                     f"{avg_cb:.2f}", f"{avg_syn:.2f}", f"{avg_fc:.2f}",
                     f"{avg_ast:.2f}", f"{avg_ms:.0f}", N])
    logger.info(f"Saved: {p}")

    # Per-sample CSV
    p = os.path.join(OUTPUT_DIR, "per_sample.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "syntax_valid", "codebleu", "bleu", "weighted_bleu",
            "syntax_match", "dataflow_match", "functional_correctness",
            "ast_match", "time_ms"
        ])
        w.writeheader()
        for r in per_sample:
            w.writerow({k: r[k] for k in w.fieldnames})
    logger.info(f"Saved: {p}")

    # Summary JSON (for step3 comparison)
    p = os.path.join(OUTPUT_DIR, "eval_summary.json")
    with open(p, "w") as f:
        json.dump({
            "model": "Qwen2.5-Coder-1.5B (Base)", "samples": N,
            "codebleu_pct": round(avg_cb, 2), "syntax_validity_pct": round(avg_syn, 2),
            "functional_correctness_pct": round(avg_fc, 2), "ast_match_pct": round(avg_ast, 2),
            "avg_time_ms": round(avg_ms),
        }, f, indent=2)
    logger.info(f"Saved: {p}")

    # Human eval template
    p = os.path.join(OUTPUT_DIR, "human_eval_template.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "sas_code", "reference", "generated",
                     "correctness_1to5", "readability_1to5",
                     "completeness_1to5", "overall_1to5", "notes"])
        for r in per_sample:
            w.writerow([r["id"], r["sas_code"], r["reference"], r["generated"],
                        "", "", "", "", ""])
    logger.info(f"Saved: {p}")

    print(f"\n  Saved to: {OUTPUT_DIR}/")
    print(f"    base_results.csv         <-- summary")
    print(f"    per_sample.csv           <-- per-sample")
    print(f"    eval_summary.json        <-- for step3 comparison")
    print(f"    human_eval_template.csv  <-- thesis scoring")

    del model, tokenizer
    torch.cuda.empty_cache()
    logger.info("GPU freed")

    print("\n" + "=" * 50)
    print("  DONE — Next: python step2_finetune_lora.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
