#!/usr/bin/env python3
"""
Direct Verification of the Final Hardened Binary (llama-completion / llama-server):
  1. Exact greedy FP16 parity (RD=0 vs RD=1) on short AND 2.1K prompts across
     Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, and Mistral-7B-Instruct-v0.3.
  2. Direct autoregressive fattn-vec.cuh (enable_rope_demod=true, Q->ne[1]==1) verification:
     - Long-context (2.1K prompt -> 48 greedy decode tokens) parity of F16 RD=1 and Q8_0 RD=1 vs F16 RD=0,
       plus Qwen2.5-7B Q4_0/KV3_0/KV2_0 autoregressive decode rescue verification.
  3. Safety-guard verification: confirms KV2_0/KV3_0 cleanly rejects -fa off without crashing.
"""
import json
import math
import os
import subprocess
import time

BIN_COMP = "/home/james/stochastic/build-ropedemod/bin/llama-completion"
WIKI     = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH = "/home/james/stochastic/experiments/kvfold/results_decode_parity.json"

SHORT_PROMPT = (
    "Explain in detail how the TCP three-way handshake establishes a reliable "
    "connection between a client and a server over an unreliable IP network."
)

MODELS = [
    ("Qwen2.5-7B-Instruct",   "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf"),
    ("Llama-3.1-8B-Instruct", "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf"),
    ("Mistral-7B-Instruct",   "/home/james/models/odsa_native_controls/mistral7b_v1/mistral_7b-Q4_K_M.gguf"),
]

def run_gen(model_path, ctk, ctv, rd, prompt_file, n_predict=48, ctx_len=4096, verbose=False):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_COMP, "-m", model_path, "-ngl", "99", "-fa", "on",
        "-c", str(ctx_len), "-ctk", ctk, "-ctv", ctv,
        "--temp", "0", "-n", str(n_predict), "-no-cnv",
        "-f", prompt_file, "--no-display-prompt",
    ]
    if verbose:
        cmd.append("-v")
    p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=120)
    assert p.returncode == 0, f"Failed: {p.stderr[-400:]}"
    if verbose:
        return p.stdout.strip(), ("RoPE-Demod ACTIVE" in (p.stderr + p.stdout))
    return p.stdout.strip()

def main():
    with open("/tmp/rd_short_prompt.txt", "w") as f:
        f.write(SHORT_PROMPT)
    with open(WIKI) as f:
        txt = f.read()
    with open("/tmp/rd_long_prompt_2k.txt", "w") as f:
        f.write(txt[:9000] + "\n\nSummarize the main topics discussed in the passage above in two concise sentences:\n")

    out = {
        "binary": BIN_COMP,
        "binary_mtime": os.path.getmtime(BIN_COMP),
        "short_f16_parity": {},
        "long_2k_decode_parity": {},
        "safety_guard_fa_off_kv2": {},
    }

    print("=== 1. SHORT PROMPT EXACT F16 PARITY (RD=0 vs RD=1) ===", flush=True)
    for mname, mpath in MODELS:
        g0 = run_gen(mpath, "f16", "f16", 0, "/tmp/rd_short_prompt.txt", n_predict=48, ctx_len=2048)
        g1, active = run_gen(mpath, "f16", "f16", 1, "/tmp/rd_short_prompt.txt", n_predict=48, ctx_len=2048, verbose=True)
        exact = (g0 == g1)
        out["short_f16_parity"][mname] = {"exact_match": exact, "rd_active": active, "rd0": g0, "rd1": g1}
        print(f"  {mname:22s}: exact_match={exact} | rd_active={active}", flush=True)
        assert active, f"RoPE-Demod NOT ACTIVE on {mname}!"

    print("\n=== 2. LONG 2.1K CONTEXT AUTOREGRESSIVE DECODE PARITY (fattn-vec enable_rope_demod=true) ===", flush=True)
    for mname, mpath in MODELS:
        f0 = run_gen(mpath, "f16",   "f16",   0, "/tmp/rd_long_prompt_2k.txt", n_predict=48, ctx_len=4096)
        f1 = run_gen(mpath, "f16",   "f16",   1, "/tmp/rd_long_prompt_2k.txt", n_predict=48, ctx_len=4096)
        q8, q8_act = run_gen(mpath, "q8_0",  "q8_0",  1, "/tmp/rd_long_prompt_2k.txt", n_predict=48, ctx_len=4096, verbose=True)
        q4_0 = run_gen(mpath, "q4_0", "q4_0", 0, "/tmp/rd_long_prompt_2k.txt", n_predict=48, ctx_len=4096)
        q4_1 = run_gen(mpath, "q4_0", "q4_0", 1, "/tmp/rd_long_prompt_2k.txt", n_predict=48, ctx_len=4096)
        k3_1 = run_gen(mpath, "kv3_0", "kv3_0", 1, "/tmp/rd_long_prompt_2k.txt", n_predict=48, ctx_len=4096)
        k2_1 = run_gen(mpath, "kv2_0", "kv2_0", 1, "/tmp/rd_long_prompt_2k.txt", n_predict=48, ctx_len=4096)
        out["long_2k_decode_parity"][mname] = {
            "rd_active": q8_act,
            "f16_exact_match": (f0 == f1),
            "q8_rd1_matches_f16": (q8 == f0),
            "f16_rd0": f0, "f16_rd1": f1, "q8_0_rd1": q8,
            "q4_0_rd0": q4_0, "q4_0_rd1": q4_1, "kv3_0_rd1": k3_1, "kv2_0_rd1": k2_1,
        }
        print(f"  {mname:22s}: rd_active={q8_act} | f16_exact={f0==f1} | q8_rd1==f16={q8==f0}", flush=True)
        if mname == "Qwen2.5-7B-Instruct":
            print(f"    Qwen q4_0_rd0: {q4_0[:90]!r}", flush=True)
            print(f"    Qwen q4_0_rd1: {q4_1[:90]!r}", flush=True)
            assert "Boulter" in q4_1 or "Du Fu" in q4_1, f"Qwen q4_0_rd1 failed rescue: {q4_1}"

    print("\n=== 3. SAFETY GUARD CHECK: KV2_0 WITH -fa off REJECTS CLEANLY ===", flush=True)
    p = subprocess.run(
        [BIN_COMP, "-m", MODELS[0][1], "-ngl", "99", "-fa", "off", "-c", "512", "-ctk", "kv2_0", "-ctv", "kv2_0",
         "-n", "4", "-no-cnv", "-p", "Hello world"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
    )
    msg = (p.stderr + p.stdout)[-400:]
    clean_reject = (p.returncode != 0 and ("flash_attn" in msg.lower() or "flashattention" in msg.lower()))
    out["safety_guard_fa_off_kv2"] = {"clean_reject": clean_reject, "returncode": p.returncode, "message": msg.strip()}
    print(f"  KV2_0 -fa off clean_reject={clean_reject} (rc={p.returncode})", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH}", flush=True)

if __name__ == "__main__":
    main()
