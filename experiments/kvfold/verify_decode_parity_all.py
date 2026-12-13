#!/usr/bin/env python3
"""Comprehensive decode parity, FattN-vec verification, and safety-guard test across 11 models (including 14B-32B & Qwen3.8-27B)."""
import json
import os
import re
import subprocess
import time

from provenance import get_provenance

BIN = "/home/james/stochastic/build-ropedemod/bin/llama-completion"
OUT = "/home/james/stochastic/experiments/kvfold/results_decode_parity_all.json"

ACTIVE_MODELS = [
    ("Qwen2.5-7B-Instruct",  "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf"),
    ("Llama-3.1-8B-Instruct","/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf"),
    ("Mistral-7B-Instruct",  "/home/james/models/odsa_native_controls/mistral7b_v1/mistral_7b-Q4_K_M.gguf"),
    ("Llama-3.2-1B-BF16",    "/home/james/models/hub/models--unsloth--Llama-3.2-1B-Instruct-GGUF/snapshots/b69aef112e9f895e6f98d7ae0949f72ff09aa401/Llama-3.2-1B-Instruct-BF16.gguf"),
    ("Ministral-3-8B-Q8_0",  "/home/james/models/hub/models--unsloth--Ministral-3-8B-Instruct-2512-GGUF/snapshots/3731507ec3e867db16d620f73e14d689125758f4/Ministral-3-8B-Instruct-2512-Q8_0.gguf"),
    ("Qwen2.5-Coder-14B",    "/home/james/models/hub/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf"),
    ("Qwen3-Coder-30B-A3B",  "/home/james/models/hub/models--unsloth--Qwen3-Coder-30B-A3B-Instruct-GGUF/snapshots/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf"),
    ("Qwen3.8-27B",          "/home/james/models/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/fe1e2a23d973adb629709749dc4f6756df66ef10/Qwen3.8-27B-Q3_K_M.gguf"),
]

GUARD_MODELS = [
    ("gemma-4-12B",   "/home/james/models/hub/models--unsloth--gemma-4-12B-it-qat-GGUF/snapshots/980b060c40a8539ac159e0501a3e0f66a6365af3/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"),
    ("gpt-oss-20b",   "/home/james/models/hub/models--unsloth--gpt-oss-20b-GGUF/snapshots/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4/gpt-oss-20b-UD-Q4_K_XL.gguf"),
    ("GLM-4.7-Flash", "/home/james/models/hub/models--unsloth--GLM-4.7-Flash-GGUF/snapshots/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-UD-Q2_K_XL.gguf"),
]

SHORT_PROMPT = (
    "In computer architecture, memory bandwidth often limits large language model "
    "decoding performance at long sequence lengths because every generated token must "
    "read the entire key-value cache from high-bandwidth memory. Explain why:"
)

LONG_BLOCK = (
    "Modern transformer inference splits into a compute-bound prefill phase and a "
    "memory-bandwidth-bound autoregressive decode phase. During decode, each step "
    "reads every cached key and value tensor across all attention layers and heads. "
    "Compressing the KV cache reduces both memory capacity and memory traffic. "
)
LONG_PROMPT = (LONG_BLOCK * 42) + "\nIn one clear sentence, summarize what limits autoregressive decode:"


def run_gen(model_path, prompt, ctk, ctv, rd, n_ctx=4096, n_pred=32, extra=None):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN, "-m", model_path, "-ngl", "99", "-fa", "on", "-no-cnv",
        "-c", str(n_ctx), "-ctk", ctk, "-ctv", ctv,
        "-n", str(n_pred), "--temp", "0", "--seed", "42",
        "--no-display-prompt", "--verbose", "-p", prompt,
    ]
    if extra:
        cmd.extend(extra)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=240)
    rd_active = "RoPE-Demod state buffer size" in p.stderr
    m_state = re.findall(r"init_rope_demod:.*size\s*=\s*([0-9.]+)\s*MiB", p.stderr)
    demod_mib = float(m_state[-1]) if m_state else 0.0
    return {
        "rc": p.returncode,
        "text": p.stdout.strip(),
        "rd_active": rd_active,
        "demod_mib": demod_mib,
        "err_tail": p.stderr.strip().splitlines()[-4:] if p.returncode != 0 else [],
    }


def main():
    t0 = time.time()
    out = {
        "provenance": get_provenance(BIN),
        "binary": BIN,
        "binary_mtime": os.path.getmtime(BIN),
        "active_models": {},
        "guard_models": {},
        "startup_rejections": {},
    }

    print("=== 1. Active Models Parity & fattn-vec Verification ===", flush=True)
    for name, path in ACTIVE_MODELS:
        print(f"\n--- {name} ---", flush=True)
        s_f16_0 = run_gen(path, SHORT_PROMPT, "f16", "f16", 0, n_ctx=2048, n_pred=32)
        s_f16_1 = run_gen(path, SHORT_PROMPT, "f16", "f16", 1, n_ctx=2048, n_pred=32)
        s_q8_1  = run_gen(path, SHORT_PROMPT, "q8_0", "q8_0", 1, n_ctx=2048, n_pred=32)
        l_f16_0 = run_gen(path, LONG_PROMPT, "f16", "f16", 0, n_ctx=4096, n_pred=32)
        l_f16_1 = run_gen(path, LONG_PROMPT, "f16", "f16", 1, n_ctx=4096, n_pred=32)
        l_q8_1  = run_gen(path, LONG_PROMPT, "q8_0", "q8_0", 1, n_ctx=4096, n_pred=32)

        entry = {
            "short_f16_exact": (s_f16_0["rc"] == 0 and s_f16_1["rc"] == 0 and s_f16_0["text"] == s_f16_1["text"]),
            "short_q8_exact":  (s_q8_1["rc"] == 0 and s_q8_1["text"] == s_f16_0["text"]),
            "long_f16_exact":  (l_f16_0["rc"] == 0 and l_f16_1["rc"] == 0 and l_f16_0["text"] == l_f16_1["text"]),
            "long_q8_exact":   (l_q8_1["rc"] == 0 and l_q8_1["text"] == l_f16_0["text"]),
            "rd_active_f16":   l_f16_1["rd_active"],
            "rd_active_q8":    l_q8_1["rd_active"],
            "demod_mib":       l_q8_1["demod_mib"],
            "short_f16_rd0":   s_f16_0["text"],
            "short_f16_rd1":   s_f16_1["text"],
            "short_q8_rd1":    s_q8_1["text"],
            "long_f16_rd0":    l_f16_0["text"],
            "long_f16_rd1":    l_f16_1["text"],
            "long_q8_rd1":     l_q8_1["text"],
        }
        if name == "Qwen2.5-7B-Instruct":
            l_q4_0 = run_gen(path, LONG_PROMPT, "q4_0", "q4_0", 0, n_ctx=4096, n_pred=32)
            l_q4_1 = run_gen(path, LONG_PROMPT, "q4_0", "q4_0", 1, n_ctx=4096, n_pred=32)
            entry["long_q4_rd0"] = l_q4_0["text"]
            entry["long_q4_rd1"] = l_q4_1["text"]
            entry["long_q4_rd1_active"] = l_q4_1["rd_active"]
            print(f"  q4_0 rd0: {l_q4_0['text'][:70]!r}", flush=True)
            print(f"  q4_0 rd1: {l_q4_1['text'][:70]!r}", flush=True)

        print(
            f"  active={entry['rd_active_q8']} demod={entry['demod_mib']:.3f}MiB | "
            f"short(f16={entry['short_f16_exact']}, q8={entry['short_q8_exact']}) | "
            f"long(f16={entry['long_f16_exact']}, q8={entry['long_q8_exact']})",
            flush=True,
        )
        out["active_models"][name] = entry

    print("\n=== 2. Guarded / Auto-Bypass Models ===", flush=True)
    for name, path in GUARD_MODELS:
        g0 = run_gen(path, SHORT_PROMPT, "f16", "f16", 0, n_ctx=2048, n_pred=24)
        g1 = run_gen(path, SHORT_PROMPT, "f16", "f16", 1, n_ctx=2048, n_pred=24)
        entry = {
            "rc0": g0["rc"], "rc1": g1["rc"],
            "rd_active": g1["rd_active"],
            "demod_mib": g1["demod_mib"],
            "exact_match": (g0["rc"] == 0 and g1["rc"] == 0 and g0["text"] == g1["text"]),
            "text_rd0": g0["text"],
            "text_rd1": g1["text"],
        }
        print(f"  {name:15s}: rc={g0['rc']}/{g1['rc']} active={entry['rd_active']} demod={entry['demod_mib']:.3f}MiB exact={entry['exact_match']}", flush=True)
        out["guard_models"][name] = entry

    print("\n=== 3. Startup Guard Rejections ===", flush=True)
    m_small = "/home/james/models/odsa_native_controls/qwen15b-Q4_K_M.gguf"
    for tag, args in [
        ("kv2_0_fa_off", [BIN, "-m", m_small, "-ngl", "99", "-fa", "off", "-no-cnv", "-c", "512", "-ctk", "kv2_0", "-ctv", "kv2_0", "-n", "1", "-p", "Hello"]),
        ("kv3_0_fa_off", [BIN, "-m", m_small, "-ngl", "99", "-fa", "off", "-no-cnv", "-c", "512", "-ctk", "kv3_0", "-ctv", "kv3_0", "-n", "1", "-p", "Hello"]),
        ("kv2_0_cpu_ngl0", [BIN, "-m", m_small, "-ngl", "0", "-fa", "on", "-no-cnv", "-c", "512", "-ctk", "kv2_0", "-ctv", "kv2_0", "-n", "1", "-p", "Hello"]),
    ]:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=60)
        out["startup_rejections"][tag] = {
            "rc": p.returncode,
            "rejected_cleanly": (p.returncode != 0),
            "msg": [l for l in p.stderr.splitlines() if "KV2_0/KV3_0" in l or "error" in l.lower()][-3:],
        }
        print(f"  {tag:16s}: rc={p.returncode} rejected={p.returncode != 0}", flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
