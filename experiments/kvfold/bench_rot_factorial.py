#!/usr/bin/env python3
"""
2x2 Factorial Ablation: PR #21038 Hadamard KV Rotation (OFF vs ON) x RoPE-Demod (RD=0 vs RD=1)
across 4 models (Qwen2.5-1.5B, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct)
and 3 KV quantizers (q4_0, kv3_0, kv2_0) at c=2048, chunks=8 on WikiText-2 test.
"""
import json
import os
import re
import subprocess
import time

from provenance import get_provenance

BIN_PPL = "/home/james/stochastic/build-ropedemod/bin/llama-perplexity"
WIKI = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH = "/home/james/stochastic/experiments/kvfold/results_rot_factorial.json"

MODELS = [
    ("Qwen2.5-1.5B",          "/home/james/models/odsa_native_controls/qwen15b-Q4_K_M.gguf"),
    ("Qwen2.5-7B-Instruct",   "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf"),
    ("Llama-3.1-8B-Instruct", "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf"),
    ("Mistral-7B-Instruct",   "/home/james/models/odsa_native_controls/mistral7b_v1/mistral_7b-Q4_K_M.gguf"),
]

CELLS = [
    ("rot0_rd0", 1, 0),
    ("rot1_rd0", 0, 0),
    ("rot0_rd1", 1, 1),
    ("rot1_rd1", 0, 1),
]


def run_ppl(model_path, ctk, ctv, rot_disable, rd, ctx_len=2048, chunks=8):
    env = os.environ.copy()
    env["LLAMA_ATTN_ROT_DISABLE"] = str(rot_disable)
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_PPL, "-m", model_path, "-f", WIKI, "-ngl", "99", "-fa", "on",
        "-c", str(ctx_len), "--chunks", str(chunks), "-ctk", ctk, "-ctv", ctv,
    ]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    dt = time.time() - t0
    txt = p.stderr + "\n" + p.stdout
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if not m:
        return {"error": txt[-400:], "wall_s": round(dt, 2)}
    return {"ppl": float(m.group(1)), "se": float(m.group(2)), "wall_s": round(dt, 2)}


def main():
    out = {
        "provenance": get_provenance(BIN_PPL),
        "protocol": "2x2 factorial LLAMA_ATTN_ROT_DISABLE={1,0} x LLAMA_KV_ROPE_DEMOD={0,1}, c=2048 chunks=8",
        "models": {},
    }
    for mname, mpath in MODELS:
        print(f"\n=== {mname} ===", flush=True)
        out["models"][mname] = {}
        f16 = run_ppl(mpath, "f16", "f16", 0, 0)
        out["models"][mname]["f16"] = f16
        base = f16["ppl"]
        print(f"  f16: {base:.4f}", flush=True)
        for qt in ["q4_0", "kv3_0", "kv2_0"]:
            out["models"][mname][qt] = {}
            for cname, rot_dis, rd in CELLS:
                r = run_ppl(mpath, qt, qt, rot_dis, rd)
                if "ppl" in r:
                    r["delta_pct"] = round(100.0 * (r["ppl"] - base) / base, 3)
                out["models"][mname][qt][cname] = r
                print(f"  {qt:5s} {cname:8s}: PPL={r.get('ppl', '?'):10} ({r.get('delta_pct', 0):+8.2f}%)", flush=True)
        with open(OUT_PATH, "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
