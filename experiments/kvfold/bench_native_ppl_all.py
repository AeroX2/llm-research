#!/usr/bin/env python3
"""
Comprehensive Native llama.cpp Perplexity Evaluation across 4 Models & 3 Families:
  - Qwen2.5-1.5B (NEOX + strong k_proj.bias)
  - Qwen2.5-7B-Instruct (NEOX + strong k_proj.bias)
  - Llama-3.1-8B-Instruct (NORM + YaRN/Llama3 freq_factors, no bias)
  - Mistral-7B-Instruct-v0.3 (NORM, no bias)

Compares exact native llama.cpp (Nov 2026 mainline + PR #21038 Hadamard KV rotation):
  f16 (RD=0, RD=1 parity), q8_0 (RD=0, RD=1), q4_0 (RD=0, RD=1),
  kv3_0 (RD=0, RD=1), kv2_0 (RD=0, RD=1)
on WikiText-2 test split at c=2048 (16 chunks = 32K tokens) and c=4096 (8 chunks = 32K tokens).
"""
import json
import os
import re
import subprocess
import time

from provenance import get_provenance

BIN_PPL = "/home/james/stochastic/build-ropedemod/bin/llama-perplexity"
WIKI = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"

MODELS = [
    ("Qwen2.5-1.5B",          "/home/james/models/odsa_native_controls/qwen15b-Q4_K_M.gguf"),
    ("Qwen2.5-7B-Instruct",   "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf"),
    ("Llama-3.1-8B-Instruct", "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf"),
    ("Mistral-7B-Instruct",   "/home/james/models/odsa_native_controls/mistral7b_v1/mistral_7b-Q4_K_M.gguf"),
]

CONFIGS = [
    ("f16_rd0",   "f16",   "f16",   0, 16.00),
    ("f16_rd1",   "f16",   "f16",   1, 16.00),
    ("q8_0_rd0",  "q8_0",  "q8_0",  0,  8.50),
    ("q8_0_rd1",  "q8_0",  "q8_0",  1,  8.50),
    ("q4_0_rd0",  "q4_0",  "q4_0",  0,  4.50),
    ("q4_0_rd1",  "q4_0",  "q4_0",  1,  4.50),
    ("kv3_0_rd0", "kv3_0", "kv3_0", 0,  3.25),
    ("kv3_0_rd1", "kv3_0", "kv3_0", 1,  3.25),
    ("kv2_0_rd0", "kv2_0", "kv2_0", 0,  2.25),
    ("kv2_0_rd1", "kv2_0", "kv2_0", 1,  2.25),
]

def run_ppl(model_path, ctk, ctv, rd, ctx_len, chunks):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_PPL,
        "-m", model_path,
        "-f", WIKI,
        "-ngl", "99",
        "-fa", "on",
        "-c", str(ctx_len),
        "--chunks", str(chunks),
        "-ctk", ctk,
        "-ctv", ctv,
    ]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    dt = time.time() - t0
    txt = p.stderr + "\n" + p.stdout
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if not m:
        return {"error": txt[-600:], "wall_s": round(dt, 2)}
    ppl = float(m.group(1))
    se  = float(m.group(2))
    # Also parse per-chunk cumulative PPL progression if needed
    return {"ppl": ppl, "se": se, "wall_s": round(dt, 2)}

def main():
    out = {
        "provenance": get_provenance(BIN_PPL),
        "dataset": "Salesforce/wikitext wikitext-2-raw-v1 test",
        "binary": BIN_PPL,
        "runs": {},
    }
    for ctx_len, chunks in [(2048, 16), (4096, 8)]:
        ckey = f"c{ctx_len}_n{chunks}"
        out["runs"][ckey] = {}
        print(f"\n================ NATIVE PPL SUITE: {ckey} ({ctx_len*chunks} tokens) ================", flush=True)
        for mname, mpath in MODELS:
            out["runs"][ckey][mname] = {}
            print(f"\n--- {mname} ({ckey}) ---", flush=True)
            base_ppl = None
            for cname, ctk, ctv, rd, bpw in CONFIGS:
                r = run_ppl(mpath, ctk, ctv, rd, ctx_len, chunks)
                r["bpw"] = bpw
                if cname == "f16_rd0" and "ppl" in r:
                    base_ppl = r["ppl"]
                if base_ppl and "ppl" in r:
                    r["delta_pct"] = round(100.0 * (r["ppl"] - base_ppl) / base_ppl, 3)
                out["runs"][ckey][mname][cname] = r
                if "ppl" in r:
                    print(f"  {cname:10s} ({bpw:5.2f} bpw): PPL={r['ppl']:9.4f} +/- {r['se']:.4f}  (delta={r.get('delta_pct', 0):+8.3f}%)  [{r['wall_s']}s]", flush=True)
                else:
                    print(f"  {cname:10s}: ERROR {r.get('error','')[:180]}", flush=True)

            # Save incrementally after every model!
            out_path = "/home/james/stochastic/experiments/kvfold/results_native_ppl_all.json"
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)

    print("\nALL NATIVE PPL RUNS COMPLETE!", flush=True)

if __name__ == "__main__":
    main()
