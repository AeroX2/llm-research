#!/usr/bin/env python3
"""
Real End-to-End Generative & Long-Context Retrieval Benchmarks on Native llama.cpp (ROCm gfx906):
  1. GSM8K (100 test items, greedy free CoT generation, exact numeric match + paired McNemar)
  2. ARC-Challenge (200 test items, 0-shot greedy, exact letter match + paired McNemar)
  3. 8K & 16K Needle-in-a-Haystack Passkey Retrieval (5 depths x 2 seeds = 10 trials/length)

Runs via native build-ropedemod/bin/llama-server (-np 1, cache_prompt=false) so every
config loads once on the AMD Radeon VII and executes real end-to-end GPU decoding.
"""
import json
import math
import os
import random
import re
import signal
import subprocess
import time
import urllib.request
from datasets import load_dataset

from provenance import get_provenance

BIN_SERVER = "/home/james/stochastic/build-ropedemod/bin/llama-server"
WIKI_PATH  = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH   = "/home/james/stochastic/experiments/kvfold/results_native_tasks.json"
PORT       = 18891

MODELS = [
    ("Qwen2.5-7B-Instruct",   "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf",   "qwen"),
    ("Llama-3.1-8B-Instruct", "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf", "llama3"),
]

CONFIGS = [
    ("f16_rd0",   "f16",   "f16",   0),
    ("q8_0_rd0",  "q8_0",  "q8_0",  0),
    ("q4_0_rd0",  "q4_0",  "q4_0",  0),
    ("q4_0_rd1",  "q4_0",  "q4_0",  1),
    ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
    ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
    ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
    ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
]

def wilson_ci95(k, n):
    """Wilson score 95% confidence interval (in percentage points) for k/n."""
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def holm_bonferroni(p_map):
    """Apply Holm-Bonferroni step-down family-wise correction to a dict of {key: p_val}."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def mcnemar_exact(base_ok, test_ok):
    """Two-sided exact binomial McNemar p-value on paired binary outcomes."""
    b = sum(1 for x, y in zip(base_ok, test_ok) if x and not y)  # base right, test wrong
    c = sum(1 for x, y in zip(base_ok, test_ok) if not x and y)  # base wrong, test right
    n = b + c
    if n == 0:
        return {"b_regressed": b, "c_improved": c, "p_value": 1.0}
    k = min(b, c)
    # exact two-sided binomial p = 2 * sum_{i=0..k} C(n, i) * 0.5^n
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"b_regressed": b, "c_improved": c, "p_value": round(min(1.0, p), 6)}

def format_chat(family, user_msg, system_msg="You are a helpful, precise assistant."):
    if family == "qwen":
        return (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        # Note: llama-server automatically prepends <|begin_of_text|> (BOS) for Llama-3.1;
        # omitting it here prevents double-BOS warnings and keeps pos 0 as the single BOS sink.
        return (
            f"<|start_header_id|>system<|end_header_id|>\n\n{system_msg}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

def stop_tokens(family):
    return ["<|im_end|>", "<|endoftext|>"] if family == "qwen" else ["<|eot_id|>", "<|end_of_text|>"]

def start_server(model_path, ctk, ctv, rd, ctx_len, tag="p1"):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_SERVER,
        "-m", model_path,
        "-ngl", "99",
        "-fa", "on",
        "-c", str(ctx_len),
        "-np", "1",
        "-ctk", ctk,
        "-ctv", ctv,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--no-webui",
        "--slot-prompt-similarity", "0",
    ]
    logf = open(f"/tmp/llama_srv_{ctk}_{rd}_{tag}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    # Wait for /health
    t0 = time.time()
    while time.time() - t0 < 90:
        if proc.poll() is not None:
            logf.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc, logf
        except Exception:
            time.sleep(0.4)
    proc.kill()
    logf.close()
    raise RuntimeError("llama-server health timeout")

def stop_server(proc, logf):
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    try:
        logf.close()
    except Exception:
        pass
    time.sleep(0.5)

def complete(prompt, n_predict, stops, timeout=180):
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
        "stop": stops,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("content", "")

def extract_gsm8k_num(text):
    # Take the LAST #### marker and allow optional currency/markdown symbols like #### $48 or #### **48**
    matches = re.findall(r"####\s*[^0-9\-\+\n]{0,6}([-+]?[0-9][0-9,]*\.?[0-9]*)", text)
    if matches:
        return matches[-1].replace(",", "").rstrip(".")
    # Check boxed (take last)
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        nums = re.findall(r"[-+]?[0-9][0-9,]*\.?[0-9]*", boxed[-1])
        if nums:
            return nums[-1].replace(",", "").rstrip(".")
    # Fallback: last number in response
    nums = re.findall(r"[-+]?[0-9][0-9,]*\.?[0-9]*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""

def num_equal(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return a.strip() == b.strip()

def load_gsm8k_100():
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for i in range(100):
        row = ds[i]
        gold = extract_gsm8k_num(row["answer"])
        items.append({"id": i, "question": row["question"], "gold": gold})
    return items

def load_arc_200():
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for i in range(200):
        row = ds[i]
        labels = row["choices"]["label"]
        texts  = row["choices"]["text"]
        # Normalize 1/2/3/4 -> A/B/C/D if needed
        map_num = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
        norm_labels = [map_num.get(l, l) for l in labels]
        gold = map_num.get(row["answerKey"], row["answerKey"])
        opts = "\n".join(f"{l}. {t}" for l, t in zip(norm_labels, texts))
        items.append({"id": i, "question": row["question"], "opts": opts, "labels": norm_labels, "gold": gold})
    return items

def build_niah_trials(wiki_text):
    """Build deterministic 8K and 16K Needle-in-a-Haystack trials (5 depths x 2 seeds = 10 each)."""
    # Split wiki into clean non-empty paragraphs
    paras = [p.strip() for p in wiki_text.split("\n") if len(p.strip()) > 60]
    trials = []
    rng = random.Random(20261204)
    for target_tokens, approx_chars in [(8192, 31000), (16384, 62000)]:
        for depth in [0.10, 0.30, 0.50, 0.70, 0.90]:
            for seed_idx in range(2):
                passkey = str(rng.randint(1000000, 9999999))
                # Pick a distinct contiguous slice of paragraphs for each trial
                start_p = rng.randint(0, max(1, len(paras) - 400))
                chunks = []
                total_len = 0
                idx = start_p
                while total_len < approx_chars:
                    p = paras[idx % len(paras)]
                    chunks.append(p)
                    total_len += len(p) + 2
                    idx += 1
                haystack = "\n\n".join(chunks)[:approx_chars]
                ins = int(len(haystack) * depth)
                # Snap to nearest whitespace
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
                trials.append({
                    "target_tokens": target_tokens,
                    "depth": depth,
                    "seed_idx": seed_idx,
                    "passkey": passkey,
                    "user_msg": user_msg,
                })
    return trials

def main():
    gsm_items = load_gsm8k_100()
    arc_items = load_arc_200()
    with open(WIKI_PATH) as f:
        wiki_text = f.read()
    niah_trials = build_niah_trials(wiki_text)
    print(f"Loaded GSM8K={len(gsm_items)}, ARC-Challenge={len(arc_items)}, NIAH={len(niah_trials)}", flush=True)

    prov = get_provenance(BIN_SERVER)
    fresh = ("--fresh" in os.sys.argv)
    if os.path.exists(OUT_PATH) and not fresh:
        with open(OUT_PATH) as f:
            results = json.load(f)
        if results.get("provenance", {}).get("binary_sha256") != prov["binary_sha256"]:
            print("Binary SHA256 changed; starting fresh results_native_tasks.json!", flush=True)
            results = None
        else:
            print(f"Resuming from existing {OUT_PATH} (models={list(results.get('models', {}).keys())})", flush=True)
    else:
        results = None

    if results is None:
        results = {
            "provenance": prov,
            "hardware": "AMD Radeon VII (gfx906, 16 GiB HBM2)",
            "binary": BIN_SERVER,
            "models": {},
        }

    for mname, mpath, family in MODELS:
        print(f"\n==================== MODEL: {mname} ====================", flush=True)
        results.setdefault("models", {}).setdefault(mname, {})
        stops = stop_tokens(family)

        for cname, ctk, ctv, rd in CONFIGS:
            # On Qwen2.5-7B, stock q4_0_rd0 already collapses to ~1,989 PPL gibberish;
            # skip redundant kv3_0_rd0/kv2_0_rd0 gibberish runs on Qwen (keep all 8 on Llama-3.1-8B).
            if mname == "Qwen2.5-7B-Instruct" and cname in ("kv3_0_rd0", "kv2_0_rd0"):
                continue
            if cname in results["models"][mname] and "niah" in results["models"][mname][cname]:
                print(f"  [SKIP DONE] {mname} | {cname}", flush=True)
                continue
            print(f"\n--- {mname} | {cname} (ctk={ctk}, ctv={ctv}, rd={rd}) ---", flush=True)
            mres = {}

            def complete_with_retry(proc_box, prompt, n_predict, ctx_len, timeout=180):
                for attempt in range(3):
                    try:
                        return complete(prompt, n_predict, stops, timeout=timeout)
                    except Exception as e:
                        print(f"    [WARN] request error (attempt {attempt+1}/3): {e}; restarting server...", flush=True)
                        stop_server(proc_box[0], proc_box[1])
                        time.sleep(2.0)
                        proc_box[0], proc_box[1] = start_server(mpath, ctk, ctv, rd, ctx_len=ctx_len)
                raise RuntimeError("Failed after 3 server restarts")

            # Phase A: GSM8K (100) + ARC-Challenge (200) at c=2048
            proc, logf = start_server(mpath, ctk, ctv, rd, ctx_len=2048)
            pbox = [proc, logf]
            try:
                # 1. GSM8K
                t0 = time.time()
                gsm_ok = []
                for it in gsm_items:
                    umsg = (
                        f"Solve the following math problem step by step. End your response with '#### <number>' "
                        f"where <number> is the final numeric answer.\n\nProblem: {it['question']}"
                    )
                    resp = complete_with_retry(pbox, format_chat(family, umsg), n_predict=320, ctx_len=2048)
                    pred = extract_gsm8k_num(resp)
                    gsm_ok.append(num_equal(pred, it["gold"]))
                gsm_dt = round(time.time() - t0, 1)
                gsm_acc = round(100.0 * sum(gsm_ok) / len(gsm_ok), 2)
                mres["gsm8k"] = {
                    "n": len(gsm_ok), "correct": sum(gsm_ok), "acc_pct": gsm_acc,
                    "ci95_pct": wilson_ci95(sum(gsm_ok), len(gsm_ok)),
                    "outcomes": gsm_ok, "wall_s": gsm_dt,
                }
                print(f"  GSM8K (100):         {sum(gsm_ok):3d}/100 ({gsm_acc:5.2f}%)  [{gsm_dt}s]", flush=True)

                # 2. ARC-Challenge
                t0 = time.time()
                arc_ok = []
                for it in arc_items:
                    umsg = (
                        f"Answer the following multiple-choice science question. "
                        f"Reply with ONLY the single letter ({', '.join(it['labels'])}) of the correct option.\n\n"
                        f"Question: {it['question']}\n{it['opts']}\n\nAnswer:"
                    )
                    resp = complete_with_retry(pbox, format_chat(family, umsg), n_predict=8, ctx_len=2048).strip()
                    m_let = re.search(r"\b([A-E])\b", resp.upper())
                    pred = m_let.group(1) if m_let else (resp[:1].upper() if resp else "")
                    arc_ok.append(pred == it["gold"])
                arc_dt = round(time.time() - t0, 1)
                arc_acc = round(100.0 * sum(arc_ok) / len(arc_ok), 2)
                mres["arc_challenge"] = {
                    "n": len(arc_ok), "correct": sum(arc_ok), "acc_pct": arc_acc,
                    "ci95_pct": wilson_ci95(sum(arc_ok), len(arc_ok)),
                    "outcomes": arc_ok, "wall_s": arc_dt,
                }
                print(f"  ARC-Challenge (200): {sum(arc_ok):3d}/200 ({arc_acc:5.2f}%)  [{arc_dt}s]", flush=True)
            finally:
                stop_server(pbox[0], pbox[1])

            # Phase B: 8K & 16K Needle-in-a-Haystack at c=20480
            proc, logf = start_server(mpath, ctk, ctv, rd, ctx_len=20480, tag="p2")
            pbox = [proc, logf]
            try:
                t0 = time.time()
                niah_by_len = {"8192": [], "16384": []}
                for tr in niah_trials:
                    resp = complete_with_retry(pbox, format_chat(family, tr["user_msg"]), n_predict=24, ctx_len=20480, timeout=240)
                    hit = tr["passkey"] in resp
                    niah_by_len[str(tr["target_tokens"])].append({
                        "depth": tr["depth"],
                        "seed": tr["seed_idx"],
                        "ok": hit,
                        "resp": resp.strip()[:40],
                    })
                niah_dt = round(time.time() - t0, 1)
                n8  = sum(1 for x in niah_by_len["8192"] if x["ok"])
                n16 = sum(1 for x in niah_by_len["16384"] if x["ok"])
                mres["niah"] = {
                    "8k_correct": n8, "8k_total": len(niah_by_len["8192"]), "8k_pct": round(100.0 * n8 / len(niah_by_len["8192"]), 1),
                    "16k_correct": n16, "16k_total": len(niah_by_len["16384"]), "16k_pct": round(100.0 * n16 / len(niah_by_len["16384"]), 1),
                    "details": niah_by_len,
                    "wall_s": niah_dt,
                }
                print(f"  NIAH Passkey:        8K={n8}/10 ({mres['niah']['8k_pct']}%) | 16K={n16}/10 ({mres['niah']['16k_pct']}%)  [{niah_dt}s]", flush=True)
            finally:
                stop_server(pbox[0], pbox[1])

            results["models"][mname][cname] = mres
            # Compute paired McNemar vs f16_rd0 and vs same-quant rd0
            if "f16_rd0" in results["models"][mname] and cname != "f16_rd0":
                base = results["models"][mname]["f16_rd0"]
                mres["mcnemar_vs_f16"] = {
                    "gsm8k": mcnemar_exact(base["gsm8k"]["outcomes"], mres["gsm8k"]["outcomes"]),
                    "arc_challenge": mcnemar_exact(base["arc_challenge"]["outcomes"], mres["arc_challenge"]["outcomes"]),
                }
            if rd == 1:
                peer = f"{ctk}_rd0"
                if peer in results["models"][mname]:
                    p = results["models"][mname][peer]
                    mres["mcnemar_vs_rd0"] = {
                        "gsm8k": mcnemar_exact(p["gsm8k"]["outcomes"], mres["gsm8k"]["outcomes"]),
                        "arc_challenge": mcnemar_exact(p["arc_challenge"]["outcomes"], mres["arc_challenge"]["outcomes"]),
                    }

            with open(OUT_PATH, "w") as f:
                json.dump(results, f, indent=2)

    # Compute family-wise Holm-Bonferroni corrected p-values across all paired McNemar tests
    p_vs_f16 = {}
    p_vs_rd0 = {}
    for mname, cfgs in results["models"].items():
        for cname, mres in cfgs.items():
            for tname in ("gsm8k", "arc_challenge"):
                if "mcnemar_vs_f16" in mres and tname in mres["mcnemar_vs_f16"]:
                    p_vs_f16[f"{mname}|{cname}|{tname}"] = mres["mcnemar_vs_f16"][tname]["p_value"]
                if "mcnemar_vs_rd0" in mres and tname in mres["mcnemar_vs_rd0"]:
                    p_vs_rd0[f"{mname}|{cname}|{tname}"] = mres["mcnemar_vs_rd0"][tname]["p_value"]
    adj_f16 = holm_bonferroni(p_vs_f16)
    adj_rd0 = holm_bonferroni(p_vs_rd0)
    for mname, cfgs in results["models"].items():
        for cname, mres in cfgs.items():
            for tname in ("gsm8k", "arc_challenge"):
                k = f"{mname}|{cname}|{tname}"
                if k in adj_f16:
                    mres["mcnemar_vs_f16"][tname]["p_holm"] = adj_f16[k]
                if k in adj_rd0:
                    mres["mcnemar_vs_rd0"][tname]["p_holm"] = adj_rd0[k]
    results["holm_summary"] = {
        "n_tests_vs_f16": len(p_vs_f16),
        "n_tests_vs_rd0": len(p_vs_rd0),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nALL NATIVE TASKS COMPLETE! Saved to {OUT_PATH}", flush=True)

if __name__ == "__main__":
    main()
