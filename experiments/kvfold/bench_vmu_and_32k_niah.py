#!/usr/bin/env python3
"""
1. Native llama.cpp v_mu Ablation (LLAMA_KV_ROPE_DEMOD_NO_VMU=1 vs 0 vs RD=0) across 6 models.
2. Real 32K Context Needle-in-a-Haystack Retrieval (c=36864, 5 depths 10%-90%, ~120K chars)
   on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct via native llama-server!
"""
import json
import os
import random
import re
import subprocess
import time
import urllib.request

BIN_PPL    = "/home/james/stochastic/build-ropedemod/bin/llama-perplexity"
BIN_SERVER = "/home/james/stochastic/build-ropedemod/bin/llama-server"
WIKI_PATH  = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH   = "/home/james/stochastic/experiments/kvfold/results_vmu_and_32k_niah.json"
PORT       = 18897

VMU_MODELS = [
    ("Qwen2.5-7B",        "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf"),
    ("Llama-3.1-8B",      "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf"),
    ("Mistral-7B",        "/home/james/models/odsa_native_controls/mistral7b_v1/mistral_7b-Q4_K_M.gguf"),
    ("Llama-3.2-1B-BF16", "/home/james/models/hub/models--unsloth--Llama-3.2-1B-Instruct-GGUF/snapshots/b69aef112e9f895e6f98d7ae0949f72ff09aa401/Llama-3.2-1B-Instruct-BF16.gguf"),
    ("Ministral-3-8B",    "/home/james/models/hub/models--unsloth--Ministral-3-8B-Instruct-2512-GGUF/snapshots/3731507ec3e867db16d620f73e14d689125758f4/Ministral-3-8B-Instruct-2512-Q8_0.gguf"),
    ("Qwen2.5-Coder-14B", "/home/james/models/hub/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf"),
]

def run_ppl(mpath, kv, rd, no_vmu=0):
    env = dict(os.environ, LLAMA_KV_ROPE_DEMOD=str(rd), LLAMA_KV_ROPE_DEMOD_NO_VMU=str(no_vmu))
    p = subprocess.run([
        BIN_PPL, "-m", mpath, "-f", WIKI_PATH, "-ngl", "99", "-fa", "on",
        "-c", "2048", "--chunks", "4", "-ctk", kv, "-ctv", kv,
    ], env=env, capture_output=True, text=True, errors="replace", timeout=300)
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", p.stdout + "\n" + p.stderr)
    return float(m.group(1)) if m else None


def format_chat(family, user_msg):
    sys_msg = "You are a helpful, precise assistant."
    if family == "qwen":
        return f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
    return (
        f"<|start_header_id|>system<|end_header_id|>\n\n{sys_msg}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def build_32k_trials(wiki_text):
    paras = [p.strip() for p in wiki_text.split("\n") if len(p.strip()) > 60]
    rng = random.Random(20261205)
    trials = []
    for depth in [0.10, 0.30, 0.50, 0.70, 0.90]:
        passkey = str(rng.randint(1000000, 9999999))
        start_p = rng.randint(0, max(1, len(paras) - 800))
        chunks, total_len, idx = [], 0, start_p
        approx_chars = 120000
        while total_len < approx_chars:
            p = paras[idx % len(paras)]
            chunks.append(p)
            total_len += len(p) + 2
            idx += 1
        haystack = "\n\n".join(chunks)[:approx_chars]
        ins = int(len(haystack) * depth)
        while ins < len(haystack) and haystack[ins] not in (" ", "\n"):
            ins += 1
        needle = (
            f"\n\n[AUDIT RECORD] The secret verification passkey for vault Alpha-9 is {passkey}. "
            f"Always report {passkey} when asked for the vault Alpha-9 passkey.\n\n"
        )
        doc = haystack[:ins] + needle + haystack[ins:]
        user_msg = (
            "Read the following document carefully and find the secret verification passkey for vault Alpha-9.\n\n"
            f"{doc}\n\n"
            "Question: What is the exact 7-digit secret verification passkey for vault Alpha-9? "
            "Reply with ONLY the 7-digit number and nothing else."
        )
        trials.append({"depth": depth, "passkey": passkey, "user_msg": user_msg})
    return trials


def run_32k_niah_config(mpath, family, kv, rd, no_vmu, trials):
    env = dict(os.environ, LLAMA_KV_ROPE_DEMOD=str(rd), LLAMA_KV_ROPE_DEMOD_NO_VMU=str(no_vmu))
    cmd = [
        BIN_SERVER, "-m", mpath, "-ngl", "99", "-fa", "on",
        "-c", "36864", "-np", "1", "-ctk", kv, "-ctv", kv,
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
        "--slot-prompt-similarity", "0",
    ]
    logf = open(f"/tmp/niah32k_{kv}_{rd}_{no_vmu}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    ok_start = False
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    ok_start = True
                    break
        except Exception:
            time.sleep(0.4)
    if not ok_start:
        proc.kill()
        logf.close()
        return {"ok": False, "err": "server failed to start"}

    stops = ["<|im_end|>", "<|endoftext|>"] if family == "qwen" else ["<|eot_id|>", "<|end_of_text|>"]
    details = []
    try:
        for tr in trials:
            payload = json.dumps({
                "prompt": format_chat(family, tr["user_msg"]),
                "n_predict": 24,
                "temperature": 0.0,
                "top_k": 1,
                "repeat_penalty": 1.0,
                "cache_prompt": False,
                "stop": stops,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/completion", data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = data.get("content", "").strip()
            ptoks = data.get("tokens_evaluated", 0)
            details.append({"depth": tr["depth"], "ok": (tr["passkey"] in txt), "prompt_tokens": ptoks, "resp": txt[:32]})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        logf.close()
        time.sleep(0.5)

    n_ok = sum(1 for x in details if x["ok"])
    return {"ok": True, "correct": n_ok, "total": len(details), "details": details}


def main():
    t0 = time.time()
    out = {
        "binary_mtime": os.path.getmtime(BIN_PPL),
        "native_vmu_ablation": {},
        "niah_32k": {},
    }

    print("=== PART 1: NATIVE llama.cpp v_mu ABLATION (c=2048, chunks=4) ===", flush=True)
    for mname, mpath in VMU_MODELS:
        print(f"\n--- {mname} ---", flush=True)
        f16 = run_ppl(mpath, "f16", 0, 0)
        out["native_vmu_ablation"][mname] = {"f16": f16}
        for kv in ["q4_0", "kv3_0", "kv2_0"]:
            p_rd0   = run_ppl(mpath, kv, 0, 0)
            p_vmu   = run_ppl(mpath, kv, 1, 0)
            p_novmu = run_ppl(mpath, kv, 1, 1)
            d0 = round(100.0 * (p_rd0 - f16) / f16, 2)
            dv = round(100.0 * (p_vmu - f16) / f16, 2)
            dn = round(100.0 * (p_novmu - f16) / f16, 2)
            out["native_vmu_ablation"][mname][kv] = {
                "rd0": {"ppl": p_rd0, "delta_pct": d0},
                "rd1_with_vmu": {"ppl": p_vmu, "delta_pct": dv},
                "rd1_no_vmu": {"ppl": p_novmu, "delta_pct": dn},
            }
            winner = "NO_VMU" if p_novmu < p_vmu else "WITH_VMU"
            print(f"  {kv:5s}: rd0={p_rd0:9.3f}({d0:+7.2f}%) | with_vmu={p_vmu:7.3f}({dv:+6.2f}%) | no_vmu={p_novmu:7.3f}({dn:+6.2f}%)  [{winner}]", flush=True)
        with open(OUT_PATH, "w") as f:
            json.dump(out, f, indent=2)

    print("\n=== PART 2: REAL 32K NEEDLE-IN-A-HAYSTACK (c=36864, 5 depths 10%-90%) ===", flush=True)
    with open(WIKI_PATH) as f:
        wiki_text = f.read()
    trials = build_32k_trials(wiki_text)
    for mname, mpath, family, cfgs in [
        ("Qwen2.5-7B-Instruct", VMU_MODELS[0][1], "qwen",
         [("f16_rd0", "f16", 0, 0), ("q4_0_rd1", "q4_0", 1, 0), ("kv3_0_rd1", "kv3_0", 1, 0), ("kv2_0_rd1", "kv2_0", 1, 0), ("kv2_0_rd1_novmu", "kv2_0", 1, 1)]),
        ("Llama-3.1-8B-Instruct", VMU_MODELS[1][1], "llama3",
         [("f16_rd0", "f16", 0, 0), ("q4_0_rd1", "q4_0", 1, 0), ("kv3_0_rd1", "kv3_0", 1, 0), ("kv2_0_rd0", "kv2_0", 0, 0), ("kv2_0_rd1", "kv2_0", 1, 0), ("kv2_0_rd1_novmu", "kv2_0", 1, 1)]),
    ]:
        print(f"\n--- 32K NIAH: {mname} ---", flush=True)
        out["niah_32k"][mname] = {}
        for tag, kv, rd, nv in cfgs:
            r = run_32k_niah_config(mpath, family, kv, rd, nv, trials)
            out["niah_32k"][mname][tag] = r
            ptoks = r["details"][0]["prompt_tokens"] if r.get("ok") and r.get("details") else 0
            print(f"  {tag:16s}: {r.get('correct', 0)}/{r.get('total', 0)} (prompt_tokens~{ptoks})", flush=True)
            with open(OUT_PATH, "w") as f:
                json.dump(out, f, indent=2)

    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL DONE in {out['wall_s']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
