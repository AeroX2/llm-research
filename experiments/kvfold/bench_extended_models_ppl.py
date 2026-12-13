#!/usr/bin/env python3
"""
Extended Frozen-Binary Multi-Family Native llama.cpp Perplexity Sweep (8 Additional Models).

Tests RoPE-Demod (default no_vmu) + Native KV3_0 / KV2_0 on the frozen build-ropedemod binary
across 8 diverse cached models spanning 6+ architectures (zero downloads required):
  1. DeepSeek-R1-Distill-Qwen-32B-Q2_K  (32B reasoning, Qwen2 arch w/ k_proj.bias)
  2. Qwen2.5-Coder-14B-Instruct-Q5_K_M  (14B dense coder, Qwen2 arch)
  3. Ministral-3-8B-Instruct-2512-Q8_0  (8B Mistral-3 arch)
  4. Qwen3-Coder-30B-A3B-UD-Q2_K_XL     (30B MoE w/ QK-norm)
  5. Qwen-AgentWorld-35B-A3B-UD-Q2_K_XL (35B MoE)
  6. Qwen3.5-4B-Q8_0                    (4B hybrid Gated-DeltaNet + Full-Attn D=256)
  7. Qwen3.5-9B-Q8_0                    (9B hybrid Gated-DeltaNet + Full-Attn D=256)
  8. Llama-3.2-1B-Instruct-BF16         (1B Llama-3.2 D=64)

Also records whether RoPE-Demod actually activated (`demod_mem_line` in stderr) so every
model's active vs bypass status is 100% transparent.
Saves incrementally to experiments/kvfold/results_extended_models_ppl.json.
"""
import json
import os
import re
import subprocess
import time

from provenance import get_provenance

BIN_PPL  = "/home/james/stochastic/build-ropedemod/bin/llama-perplexity"
WIKI     = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH = "/home/james/stochastic/experiments/kvfold/results_extended_models_ppl.json"

HUB = "/home/james/models/hub"
MODELS = [
    ("Llama-3.2-1B-BF16",
     f"{HUB}/models--unsloth--Llama-3.2-1B-Instruct-GGUF/snapshots/b69aef112e9f895e6f98d7ae0949f72ff09aa401/Llama-3.2-1B-Instruct-BF16.gguf",
     2048, 16),
    ("Qwen3.5-4B-Q8_0",
     f"{HUB}/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-Q8_0.gguf",
     2048, 8),
    ("Qwen3.5-9B-Q8_0",
     f"{HUB}/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/9716a636ee4bddc3fed678220b7a33dd2a4160ae/Qwen3.5-9B-Q8_0.gguf",
     2048, 8),
    ("Ministral-3-8B-Q8_0",
     f"{HUB}/models--unsloth--Ministral-3-8B-Instruct-2512-GGUF/snapshots/3731507ec3e867db16d620f73e14d689125758f4/Ministral-3-8B-Instruct-2512-Q8_0.gguf",
     2048, 12),
    ("Qwen2.5-Coder-14B-Q5_K_M",
     f"{HUB}/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf",
     2048, 12),
    ("DeepSeek-R1-Distill-Qwen-32B-Q2_K",
     f"{HUB}/models--unsloth--DeepSeek-R1-Distill-Qwen-32B-GGUF/snapshots/1938d05cc893a60f37be1dc16e7465038f4fca63/DeepSeek-R1-Distill-Qwen-32B-Q2_K.gguf",
     2048, 8),
    ("Qwen3-Coder-30B-A3B-Q2_K_XL",
     f"{HUB}/models--unsloth--Qwen3-Coder-30B-A3B-Instruct-GGUF/snapshots/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",
     2048, 8),
    ("Qwen-AgentWorld-35B-A3B-Q2_K_XL",
     f"{HUB}/models--unsloth--Qwen-AgentWorld-35B-A3B-GGUF/snapshots/3a305abf5cfd119ee999dfe929c433746edd8d63/Qwen-AgentWorld-35B-A3B-UD-Q2_K_XL.gguf",
     2048, 8),
    ("Qwen4-35B-A3B-UD-IQ2_XS",
     f"{HUB}/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
     2048, 8),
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
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return {"error": "timeout_600s", "wall_s": round(time.time() - t0, 2)}
    dt = time.time() - t0
    txt = p.stderr + "\n" + p.stdout
    demod_lines = [ln.strip() for ln in txt.splitlines() if "demod" in ln.lower()]
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if not m:
        return {"error": txt[-600:], "wall_s": round(dt, 2), "demod_log": demod_lines[:3]}
    return {
        "ppl": float(m.group(1)),
        "se": float(m.group(2)),
        "wall_s": round(dt, 2),
        "demod_alloc": any("demod" in ln.lower() for ln in demod_lines),
        "demod_log": demod_lines[:3],
    }


def main():
    if os.path.exists(OUT_PATH):
        out = json.load(open(OUT_PATH))
    else:
        out = {
            "provenance": get_provenance(BIN_PPL),
            "dataset": "Salesforce/wikitext wikitext-2-raw-v1 test",
            "binary": BIN_PPL,
            "models": {},
        }

    for mname, mpath, ctx_len, chunks in MODELS:
        if not os.path.exists(mpath):
            print(f"SKIP missing: {mname} ({mpath})", flush=True)
            continue
        if mname in out["models"] and len(out["models"][mname].get("runs", {})) == len(CONFIGS):
            print(f"SKIP completed: {mname}", flush=True)
            continue

        print(f"\n================ {mname} (c={ctx_len}, chunks={chunks}) ================", flush=True)
        entry = {"path": mpath, "ctx_len": ctx_len, "chunks": chunks, "runs": {}}
        base_ppl = None
        for cname, ctk, ctv, rd, bpw in CONFIGS:
            r = run_ppl(mpath, ctk, ctv, rd, ctx_len, chunks)
            r["bpw"] = bpw
            if cname == "f16_rd0" and "ppl" in r:
                base_ppl = r["ppl"]
            if base_ppl and "ppl" in r:
                r["delta_pct"] = round(100.0 * (r["ppl"] - base_ppl) / base_ppl, 3)
            entry["runs"][cname] = r
            if "ppl" in r:
                print(
                    f"  {cname:10s} ({bpw:5.2f} bpw): PPL={r['ppl']:10.4f} +/- {r['se']:.4f} "
                    f"(delta={r.get('delta_pct', 0):+9.3f}%) [alloc={r.get('demod_alloc')}, {r['wall_s']}s]",
                    flush=True,
                )
            else:
                print(f"  {cname:10s}: ERROR {r.get('error', '')[:200]}", flush=True)

        out["models"][mname] = entry
        with open(OUT_PATH, "w") as f:
            json.dump(out, f, indent=2)

    print("\nALL EXTENDED 8-MODEL PPL RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
