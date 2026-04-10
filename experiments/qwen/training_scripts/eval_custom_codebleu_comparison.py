"""
eval_custom_codebleu_comparison.py — Compare Custom CodeBLEU Across Models
===========================================================================
Evaluates best models from both architectures using custom CodeBLEU only.
No external dependencies beyond transformers/peft/torch.

Models evaluated:
  - Qwen 2.5 1.5B Instruct — v6 (best Qwen, merged model)
  - Llama 3.1 8B Instruct — v4 (best Llama, base + LoRA)

Run:
    python eval_custom_codebleu_comparison.py

Output:
    ~/vault/SAS2Py/comparison/codebleu_comparison.csv
    ~/vault/SAS2Py/comparison/codebleu_per_sample.csv
    ~/vault/SAS2Py/comparison/codebleu_report.txt
"""

import json
import ast
import re
import os
import sys
import csv
import time
import math
import torch
import warnings
import numpy as np
from collections import Counter
from difflib import SequenceMatcher
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════

BASE_DIR = os.path.expanduser("~/vault/SAS2Py")
TEST_FILE = os.path.join(BASE_DIR, "Llama_3.1_8B_Instruct", "data", "test_dataset_FINAL_100.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "comparison")

MODELS = {
    "Qwen_v6": {
        "base_path": os.path.join(BASE_DIR, "Qwen_2.5_1.5B_Instruct", "models", "qwen_v6_merged_final"),
        "adapter_path": None,  # Already merged
        "system_prompt": "You are an expert programmer. Convert the given SAS code to equivalent Python code. Use pandas for data operations. Output only the Python code, no explanations.",
    },
    "Llama_v4": {
        "base_path": os.path.join(BASE_DIR, "Llama_3.1_8B_Instruct", "models", "llama_local"),
        "adapter_path": os.path.join(BASE_DIR, "Llama_3.1_8B_Instruct", "models", "llama_lora_v4"),
        "system_prompt": "You are an expert programmer. Convert the given SAS code to equivalent Python code. Use pandas for data operations. Output only the Python code, no explanations.",
    },
}


# ══════════════════════════════════════════════════════════════════════
# CUSTOM METRICS (identical to training scripts)
# ══════════════════════════════════════════════════════════════════════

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

def calc_codebleu_custom(ref, hyp):
    b = calc_bleu(ref, hyp)
    wb = calc_weighted_bleu(ref, hyp)
    sm = calc_syntax_match(ref, hyp)
    df = calc_dataflow(ref, hyp)
    return {
        "codebleu": round(0.25*b + 0.25*wb + 0.25*sm + 0.25*df, 4),
        "bleu": round(b, 4),
        "weighted_bleu": round(wb, 4),
        "syntax_match": round(sm, 4),
        "dataflow": round(df, 4),
    }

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


# ══════════════════════════════════════════════════════════════════════
# POST PROCESSING
# ══════════════════════════════════════════════════════════════════════

def post_process(code: str) -> str:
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


# ══════════════════════════════════════════════════════════════════════
# INFERENCE
# ══════════════════════════════════════════════════════════════════════

def run_inference(model, tokenizer, test_data, system_prompt):
    predictions = []
    references = []

    for i, sample in enumerate(test_data):
        sas = sample["input"]
        ref = sample["output"]
        references.append(ref)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Convert this SAS code to Python:\n\n{sas}"},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=1024, temperature=0.1,
                do_sample=True, top_p=0.95, pad_token_id=tokenizer.eos_token_id,
            )

        gen_raw = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        gen = post_process(gen_raw)
        predictions.append(gen)
        print(f"  Sample {i+1}/{len(test_data)} done", end="\r")

    print()
    return references, predictions


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  CodeBLEU Comparison — Qwen v6 vs Llama v4")
    print("  Using custom CodeBLEU implementation")
    print("=" * 70)

    # Load test data
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    print(f"   Test samples: {len(test_data)}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = {}
    all_per_sample = {}

    for model_name, config in MODELS.items():
        print(f"\n{'='*60}")
        print(f"  Evaluating: {model_name}")
        print(f"{'='*60}")

        if not os.path.exists(config["base_path"]):
            print(f"  SKIP: Model not found at {config['base_path']}")
            continue

        print(f"  Loading model...")
        tokenizer = AutoTokenizer.from_pretrained(config["base_path"], trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            config["base_path"],
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )

        # Load LoRA adapter if specified, otherwise use merged model directly
        if config["adapter_path"] and os.path.exists(config["adapter_path"]):
            print(f"  Loading LoRA adapter...")
            model = PeftModel.from_pretrained(base_model, config["adapter_path"])
            model = model.merge_and_unload()
        else:
            print(f"  Using merged model (no adapter needed)")
            model = base_model
        model.eval()

        mem = torch.cuda.memory_allocated() / 1024**3
        print(f"  GPU: {mem:.1f}GB")

        print(f"  Running inference on {len(test_data)} samples...")
        t0 = time.time()
        references, predictions = run_inference(model, tokenizer, test_data, config["system_prompt"])
        inf_time = time.time() - t0
        print(f"  Inference: {inf_time:.1f}s ({inf_time/len(test_data)*1000:.0f}ms/sample)")

        # ── Compute all custom metrics ───────────────────────────
        print(f"  Computing metrics...")
        per_sample = []
        for i, (ref, hyp) in enumerate(zip(references, predictions)):
            cb = calc_codebleu_custom(ref, hyp)
            syn = check_syntax(hyp)
            fc = calc_functional(ref, hyp)
            am = calc_ast_match(ref, hyp)
            per_sample.append({
                "id": i + 1,
                "model": model_name,
                "codebleu": cb["codebleu"],
                "bleu": cb["bleu"],
                "weighted_bleu": cb["weighted_bleu"],
                "syntax_match": cb["syntax_match"],
                "dataflow": cb["dataflow"],
                "syntax_valid": int(syn),
                "functional_correctness": fc,
                "ast_match": am,
            })

        all_per_sample[model_name] = per_sample

        # ── Summary ──────────────────────────────────────────────
        avg_cb = np.mean([r["codebleu"] for r in per_sample]) * 100
        avg_bleu = np.mean([r["bleu"] for r in per_sample]) * 100
        avg_wbleu = np.mean([r["weighted_bleu"] for r in per_sample]) * 100
        avg_syn_m = np.mean([r["syntax_match"] for r in per_sample]) * 100
        avg_df = np.mean([r["dataflow"] for r in per_sample]) * 100
        avg_syn = np.mean([r["syntax_valid"] for r in per_sample]) * 100
        avg_fc = np.mean([r["functional_correctness"] for r in per_sample]) * 100
        avg_ast = np.mean([r["ast_match"] for r in per_sample]) * 100

        all_results[model_name] = {
            "codebleu": avg_cb,
            "bleu": avg_bleu,
            "weighted_bleu": avg_wbleu,
            "syntax_match": avg_syn_m,
            "dataflow": avg_df,
            "syntax_validity": avg_syn,
            "functional_correctness": avg_fc,
            "ast_match": avg_ast,
        }

        print(f"\n  {model_name} RESULTS:")
        print(f"  {'─'*40}")
        print(f"  {'CodeBLEU':<28s} {avg_cb:>8.2f}%")
        print(f"    {'BLEU':<26s} {avg_bleu:>8.2f}%")
        print(f"    {'Weighted BLEU':<26s} {avg_wbleu:>8.2f}%")
        print(f"    {'Syntax Match':<26s} {avg_syn_m:>8.2f}%")
        print(f"    {'Dataflow Match':<26s} {avg_df:>8.2f}%")
        print(f"  {'─'*40}")
        print(f"  {'Syntax Validity':<28s} {avg_syn:>8.2f}%")
        print(f"  {'Functional Correctness':<28s} {avg_fc:>8.2f}%")
        print(f"  {'AST Match':<28s} {avg_ast:>8.2f}%")

        # Cleanup
        del model, base_model
        torch.cuda.empty_cache()

    # ══════════════════════════════════════════════════════════════
    # CROSS-MODEL COMPARISON
    # ══════════════════════════════════════════════════════════════

    if len(all_results) >= 2:
        print(f"\n{'='*70}")
        print(f"  CROSS-MODEL COMPARISON")
        print(f"{'='*70}")

        models = list(all_results.keys())
        m1, m2 = models[0], models[1]

        print(f"\n  {'Metric':<28s} {m1:>12s} {m2:>12s} {'Diff':>8s}")
        print(f"  {'─'*60}")
        for metric, label in [
            ("codebleu", "CodeBLEU"),
            ("bleu", "  BLEU"),
            ("weighted_bleu", "  Weighted BLEU"),
            ("syntax_match", "  Syntax Match"),
            ("dataflow", "  Dataflow Match"),
            ("syntax_validity", "Syntax Validity"),
            ("functional_correctness", "Functional Correctness"),
            ("ast_match", "AST Match"),
        ]:
            v1 = all_results[m1][metric]
            v2 = all_results[m2][metric]
            diff = v2 - v1
            winner = "◄" if v1 > v2 else ("►" if v2 > v1 else "=")
            print(f"  {label:<28s} {v1:>11.2f}% {v2:>11.2f}% {diff:>+7.2f}% {winner}")

    elif len(all_results) == 1:
        print(f"\n   Only 1 model evaluated (other skipped).")
        print(f"  To compare both, ensure both base models are available.")

    # ══════════════════════════════════════════════════════════════
    # SAVE RESULTS
    # ══════════════════════════════════════════════════════════════

    # Summary CSV
    summary_path = os.path.join(OUTPUT_DIR, "codebleu_comparison.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "CodeBLEU_%", "BLEU_%", "WeightedBLEU_%",
                     "SyntaxMatch_%", "Dataflow_%",
                     "SyntaxValidity_%", "FuncCorrectness_%", "ASTMatch_%"])
        for mname, r in all_results.items():
            w.writerow([mname,
                        f"{r['codebleu']:.2f}",
                        f"{r['bleu']:.2f}",
                        f"{r['weighted_bleu']:.2f}",
                        f"{r['syntax_match']:.2f}",
                        f"{r['dataflow']:.2f}",
                        f"{r['syntax_validity']:.2f}",
                        f"{r['functional_correctness']:.2f}",
                        f"{r['ast_match']:.2f}",
                        ])
    print(f"\n  Saved: {summary_path}")

    # Per-sample CSV
    per_sample_path = os.path.join(OUTPUT_DIR, "codebleu_per_sample.csv")
    with open(per_sample_path, "w", newline="") as f:
        all_rows = []
        for mname, samples in all_per_sample.items():
            all_rows.extend(samples)
        if all_rows:
            w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            w.writeheader()
            for row in all_rows:
                w.writerow(row)
    print(f"  Saved: {per_sample_path}")

    # Text report
    report_path = os.path.join(OUTPUT_DIR, "codebleu_report.txt")
    with open(report_path, "w") as f:
        f.write("CodeBLEU Comparison Report\n")
        f.write("=" * 50 + "\n\n")
        for mname, r in all_results.items():
            f.write(f"{mname}:\n")
            f.write(f"  CodeBLEU:                {r['codebleu']:.2f}%\n")
            f.write(f"    BLEU:                  {r['bleu']:.2f}%\n")
            f.write(f"    Weighted BLEU:         {r['weighted_bleu']:.2f}%\n")
            f.write(f"    Syntax Match:          {r['syntax_match']:.2f}%\n")
            f.write(f"    Dataflow Match:        {r['dataflow']:.2f}%\n")
            f.write(f"  Syntax Validity:         {r['syntax_validity']:.2f}%\n")
            f.write(f"  Functional Correctness:  {r['functional_correctness']:.2f}%\n")
            f.write(f"  AST Match:               {r['ast_match']:.2f}%\n\n")

        # Cross-model comparison in report
        if len(all_results) >= 2:
            models = list(all_results.keys())
            m1, m2 = models[0], models[1]
            f.write(f"\nCross-Model Comparison:\n")
            f.write(f"{'─'*60}\n")
            f.write(f"{'Metric':<28s} {m1:>12s} {m2:>12s} {'Diff':>8s}\n")
            f.write(f"{'─'*60}\n")
            for metric, label in [
                ("codebleu", "CodeBLEU"),
                ("bleu", "  BLEU"),
                ("weighted_bleu", "  Weighted BLEU"),
                ("syntax_match", "  Syntax Match"),
                ("dataflow", "  Dataflow Match"),
                ("syntax_validity", "Syntax Validity"),
                ("functional_correctness", "Functional Correctness"),
                ("ast_match", "AST Match"),
            ]:
                v1 = all_results[m1][metric]
                v2 = all_results[m2][metric]
                diff = v2 - v1
                f.write(f"{label:<28s} {v1:>11.2f}% {v2:>11.2f}% {diff:>+7.2f}%\n")

    print(f"  Saved: {report_path}")

    print(f"\n{'='*70}")
    print(f"  COMPARISON COMPLETE")
    print(f"  Results: {OUTPUT_DIR}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()