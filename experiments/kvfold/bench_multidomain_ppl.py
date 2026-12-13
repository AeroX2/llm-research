#!/usr/bin/env python3
"""
Multi-Domain Native llama.cpp Perplexity Evaluation (Python Code + Math CoT).

Proves RoPE-Demod + KV3_0/KV2_0 is NOT a WikiText-2 prose fluke by evaluating on two
completely distinct out-of-distribution text domains:
  1. Python Code Corpus (HumanEval prompts + canonical solutions + tests)
  2. Math CoT Corpus (GSM8K test questions + step-by-step derivations)

Evaluates 4 diverse models on the frozen build-ropedemod binary:
  - Qwen2.5-7B-Instruct (Q4_K_M)
  - Llama-3.1-8B-Instruct (Q4_K_M)
  - Mistral-7B-Instruct-v0.3 (Q4_K_M)
  - Qwen2.5-Coder-14B-Instruct (Q5_K_M)

Saves incrementally to experiments/kvfold/results_multidomain_ppl.json.
"""
import json
import os
import re
import subprocess
import time
from datasets import load_dataset

from provenance import get_provenance

BIN_PPL   = "/home/james/stochastic/build-ropedemod/bin/llama-perplexity"
OUT_PATH  = "/home/james/stochastic/experiments/kvfold/results_multidomain_ppl.json"
CODE_FILE = "/home/james/stochastic/experiments/kvfold/corpus_python_code.txt"
MATH_FILE = "/home/james/stochastic/experiments/kvfold/corpus_gsm8k_math.txt"

MODELS = [
    ("Qwen2.5-7B-Instruct",
     "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf"),
    ("Llama-3.1-8B-Instruct",
     "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf"),
    ("Mistral-7B-Instruct",
     "/home/james/models/odsa_native_controls/mistral7b_v1/mistral_7b-Q4_K_M.gguf"),
    ("Qwen2.5-Coder-14B-Instruct",
     "/home/james/models/hub/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf"),
]

CONFIGS = [
    ("f16_rd0",   "f16",   "f16",   0, 16.00),
    ("f16_rd1",   "f16",   "f16",   1, 16.00),
    ("q4_0_rd0",  "q4_0",  "q4_0",  0,  4.50),
    ("q4_0_rd1",  "q4_0",  "q4_0",  1,  4.50),
    ("kv3_0_rd0", "kv3_0", "kv3_0", 0,  3.25),
    ("kv3_0_rd1", "kv3_0", "kv3_0", 1,  3.25),
    ("kv2_0_rd0", "kv2_0", "kv2_0", 0,  2.25),
    ("kv2_0_rd1", "kv2_0", "kv2_0", 1,  2.25),
]


def ensure_corpora():
    if not os.path.exists(CODE_FILE):
        ds_he = load_dataset("openai/openai_humaneval", split="test")
        blocks = []
        for ex in ds_he:
            blocks.append(f"# Problem: {ex['task_id']}\n{ex['prompt']}{ex['canonical_solution']}\n{ex['test']}\n")
        # Repeat/supplement with MBPP if available for >35K tokens
        try:
            ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
            for ex in ds_mbpp:
                blocks.append(f"# {ex['prompt']}\n{ex['code']}\n")
        except Exception:
            pass
        text = "\n\n".join(blocks)
        with open(CODE_FILE, "w") as f:
            f.write(text)
        print(f"Built {CODE_FILE} ({len(text):,} chars)", flush=True)

    if not os.path.exists(MATH_FILE):
        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        blocks = []
        for i in range(min(400, len(ds_gsm))):
            ex = ds_gsm[i]
            blocks.append(f"Question {i+1}: {ex['question']}\nSolution:\n{ex['answer']}\n")
        text = "\n\n".join(blocks)
        with open(MATH_FILE, "w") as f:
            f.write(text)
        print(f"Built {MATH_FILE} ({len(text):,} chars)", flush=True)


def run_ppl(model_path, text_path, ctk, ctv, rd, ctx_len=2048, chunks=12):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_PPL,
        "-m", model_path,
        "-f", text_path,
        "-ngl", "99",
        "-fa", "on",
        "-c", str(ctx_len),
        "--chunks", str(chunks),
        "-ctk", ctk,
        "-ctv", ctv,
    ]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    dt = time.time() - t0
    txt = p.stderr + "\n" + p.stdout
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if not m:
        return {"error": txt[-600:], "wall_s": round(dt, 2)}
    return {"ppl": float(m.group(1)), "se": float(m.group(2)), "wall_s": round(dt, 2)}


def main():
    ensure_corpora()
    if os.path.exists(OUT_PATH):
        out = json.load(open(OUT_PATH))
    else:
        out = {
            "provenance": get_provenance(BIN_PPL),
            "binary": BIN_PPL,
            "domains": {},
        }

    domains = [
        ("python_code", CODE_FILE, 2048, 12),
        ("math_cot",    MATH_FILE, 2048, 12),
    ]

    for dname, dfile, ctx_len, chunks in domains:
        out["domains"].setdefault(dname, {})
        print(f"\n================ DOMAIN: {dname} (c={ctx_len}, chunks={chunks}) ================", flush=True)
        for mname, mpath in MODELS:
            if mname in out["domains"][dname] and len(out["domains"][dname][mname]) == len(CONFIGS):
                print(f"  SKIP completed: {dname} / {mname}", flush=True)
                continue
            print(f"\n--- {dname} | {mname} ---", flush=True)
            mres = {}
            base_ppl = None
            for cname, ctk, ctv, rd, bpw in CONFIGS:
                r = run_ppl(mpath, dfile, ctk, ctv, rd, ctx_len=ctx_len, chunks=chunks)
                r["bpw"] = bpw
                if cname == "f16_rd0" and "ppl" in r:
                    base_ppl = r["ppl"]
                if base_ppl and "ppl" in r:
                    r["delta_pct"] = round(100.0 * (r["ppl"] - base_ppl) / base_ppl, 3)
                mres[cname] = r
                if "ppl" in r:
                    print(f"  {cname:10s}: PPL={r['ppl']:10.4f} +/- {r['se']:.4f} (delta={r.get('delta_pct', 0):+9.3f}%) [{r['wall_s']}s]", flush=True)
                else:
                    print(f"  {cname:10s}: ERROR {r.get('error','')[:180]}", flush=True)
            out["domains"][dname][mname] = mres
            with open(OUT_PATH, "w") as f:
                json.dump(out, f, indent=2)

    print("\nALL MULTI-DOMAIN PPL RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
