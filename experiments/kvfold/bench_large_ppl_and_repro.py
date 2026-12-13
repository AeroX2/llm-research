#!/usr/bin/env python3
"""
Large-Model & Architectural Diversity Native PPL Suite (c=2048, chunks=4) + Post-Hardening Repro Check.
Tests 5 additional distinct architectures on the frozen hardened build-ropedemod binary:
  - Qwen3.8-27B-Q3_K_M (64L hybrid Gated-DeltaNet + 16 full attn, D=256, n_dims=64 partial IM-RoPE, GQA=6)
  - Qwen3-Coder-30B-A3B-UD-Q2_K_XL (MoE + QK-norm, D=128)
  - Qwen2.5-Coder-14B-Q5_K_M (14B dense Qwen2 with k_proj.bias)
  - Ministral-3-8B-Instruct-2512-Q8_0 (Mistral v3, D=128)
  - Llama-3.2-1B-Instruct-BF16 (BF16 weights, D=64)
Plus spot-repro on Qwen2.5-7B & Llama-3.1-8B confirming zero regression from hardening fixes.
"""
import json
import os
import re
import subprocess
import time

PPL_BIN = "/home/james/stochastic/build-ropedemod/bin/llama-perplexity"
WIKI    = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT     = "/home/james/stochastic/experiments/kvfold/results_large_ppl_repro.json"

MODELS = [
    ("Llama-3.2-1B-BF16",       "/home/james/models/hub/models--unsloth--Llama-3.2-1B-Instruct-GGUF/snapshots/b69aef112e9f895e6f98d7ae0949f72ff09aa401/Llama-3.2-1B-Instruct-BF16.gguf", 8),
    ("Ministral-3-8B-Q8_0",     "/home/james/models/hub/models--unsloth--Ministral-3-8B-Instruct-2512-GGUF/snapshots/3731507ec3e867db16d620f73e14d689125758f4/Ministral-3-8B-Instruct-2512-Q8_0.gguf", 4),
    ("Qwen2.5-Coder-14B-Q5_K_M","/home/james/models/hub/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf", 4),
    ("Qwen3-Coder-30B-A3B-Q2",  "/home/james/models/hub/models--unsloth--Qwen3-Coder-30B-A3B-Instruct-GGUF/snapshots/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf", 4),
    ("Qwen3.8-27B-Q3_K_M",      "/home/james/models/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/fe1e2a23d973adb629709749dc4f6756df66ef10/Qwen3.8-27B-Q3_K_M.gguf", 4),
    ("Qwen2.5-7B-Repro",        "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf", 4),
    ("Llama-3.1-8B-Repro",      "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf", 4),
]

CFGS = [("f16", 0), ("f16", 1), ("q4_0", 0), ("q4_0", 1), ("kv3_0", 0), ("kv3_0", 1), ("kv2_0", 0), ("kv2_0", 1)]

def run_one(mpath, kv, rd, chunks):
    env = dict(os.environ, LLAMA_KV_ROPE_DEMOD=str(rd))
    t0 = time.time()
    p = subprocess.run([
        PPL_BIN, "-m", mpath, "-f", WIKI, "-ngl", "99", "-fa", "on",
        "-c", "2048", "--chunks", str(chunks), "-ctk", kv, "-ctv", kv,
    ], env=env, capture_output=True, text=True, errors="replace", timeout=600)
    dt = round(time.time() - t0, 1)
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", p.stdout + "\n" + p.stderr)
    if not m:
        return {"ok": False, "rc": p.returncode, "wall_s": dt, "err": (p.stderr or p.stdout)[-300:]}
    return {"ok": True, "ppl": float(m.group(1)), "se": float(m.group(2)), "wall_s": dt}

def main():
    out = {
        "hardware": "AMD Radeon VII (gfx906, 16 GiB HBM2)",
        "binary": PPL_BIN,
        "binary_mtime": os.path.getmtime(PPL_BIN),
        "models": {},
    }
    t0 = time.time()
    for name, path, chunks in MODELS:
        print(f"\n--- {name} (c=2048, chunks={chunks}) ---", flush=True)
        out["models"][name] = {"chunks": chunks, "results": {}}
        base = None
        for kv, rd in CFGS:
            key = f"{kv}_rd{rd}"
            r = run_one(path, kv, rd, chunks)
            if r["ok"]:
                if key == "f16_rd0":
                    base = r["ppl"]
                if base:
                    r["delta_pct"] = round(100.0 * (r["ppl"] - base) / base, 3)
                print(f"  {key:10s}: PPL={r['ppl']:10.4f} +/- {r['se']:.4f} ({r.get('delta_pct', 0):+8.2f}%) [{r['wall_s']}s]", flush=True)
            else:
                print(f"  {key:10s}: FAIL rc={r['rc']} {r.get('err','')[-100:]}", flush=True)
            out["models"][name]["results"][key] = r
            with open(OUT, "w") as f:
                json.dump(out, f, indent=2)
    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDONE in {out['wall_s']}s -> {OUT}", flush=True)

if __name__ == "__main__":
    main()
