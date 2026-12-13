#!/usr/bin/env python3
"""
Real End-to-End Generative & Long-Context Retrieval Benchmarks on Large Local Models (Native llama-server, Radeon VII):
  - Qwen3.8-27B-Q3_K_M (12.87 GiB, arch=qwen35, D=256, rot=64): GSM8K (50), ARC-Challenge (100), 8K/16K/32K NIAH (25)
  - Qwen3-Coder-30B-A3B-UD-Q2_K_XL (10.98 GiB, arch=qwen3moe, QK-norm): GSM8K (50), ARC-Challenge (100), 8K/16K NIAH (20)
  - Qwen2.5-Coder-14B-Q5_K_M (9.79 GiB, arch=qwen2, 14B dense): GSM8K (50), ARC-Challenge (100), 8K/16K NIAH (20)
"""
import json
import math
import os
import random
import re
import subprocess
import time
import urllib.request
from datasets import load_dataset

BIN_SERVER = "/home/james/stochastic/build-ropedemod/bin/llama-server"
WIKI_PATH  = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH   = "/home/james/stochastic/experiments/kvfold/results_large_tasks.json"
PORT       = 18893

MODELS = [
    (
        "Qwen3.8-27B-Q3_K_M",
        "/home/james/models/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/fe1e2a23d973adb629709749dc4f6756df66ef10/Qwen3.8-27B-Q3_K_M.gguf",
        "qwen35_nothink",
        [("f16_rd0", "f16", "f16", 0), ("q4_0_rd1", "q4_0", "q4_0", 1),
         ("kv3_0_rd0", "kv3_0", "kv3_0", 0), ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
         ("kv2_0_rd0", "kv2_0", "kv2_0", 0), ("kv2_0_rd1", "kv2_0", "kv2_0", 1)],
        True,  # include 32K NIAH!
    ),
    (
        "Qwen3-Coder-30B-A3B-Q2",
        "/home/james/models/hub/models--unsloth--Qwen3-Coder-30B-A3B-Instruct-GGUF/snapshots/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",
        "qwen",
        [("f16_rd0", "f16", "f16", 0), ("q4_0_rd1", "q4_0", "q4_0", 1),
         ("kv3_0_rd0", "kv3_0", "kv3_0", 0), ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
         ("kv2_0_rd0", "kv2_0", "kv2_0", 0), ("kv2_0_rd1", "kv2_0", "kv2_0", 1)],
        False,
    ),
    (
        "Qwen2.5-Coder-14B-Q5_K_M",
        "/home/james/models/hub/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf",
        "qwen",
        [("f16_rd0", "f16", "f16", 0), ("q4_0_rd0", "q4_0", "q4_0", 0), ("q4_0_rd1", "q4_0", "q4_0", 1),
         ("kv3_0_rd0", "kv3_0", "kv3_0", 0), ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
         ("kv2_0_rd0", "kv2_0", "kv2_0", 0), ("kv2_0_rd1", "kv2_0", "kv2_0", 1)],
        False,
    ),
]


def mcnemar_exact(base_ok, test_ok):
    b = sum(1 for x, y in zip(base_ok, test_ok) if x and not y)
    c = sum(1 for x, y in zip(base_ok, test_ok) if not x and y)
    n = b + c
    if n == 0:
        return {"b_regressed": b, "c_improved": c, "p_value": 1.0}
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"b_regressed": b, "c_improved": c, "p_value": round(min(1.0, p), 6)}


def format_chat(family, user_msg, system_msg="You are a helpful, precise assistant."):
    base = (
        f"<|im_start|>system\n{system_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if family == "qwen35_nothink":
        return base + "<think>\n\n</think>\n\n"
    return base


def start_server(model_path, ctk, ctv, rd, ctx_len, tag):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_SERVER, "-m", model_path, "-ngl", "99", "-fa", "on",
        "-c", str(ctx_len), "-np", "1", "-ctk", ctk, "-ctv", ctv,
        "--host", "127.0.0.1", "--port", str(PORT),
        "--no-webui", "--slot-prompt-similarity", "0",
    ]
    logf = open(f"/tmp/llama_large_{tag}_{ctk}_{rd}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 150:
        if proc.poll() is not None:
            logf.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc, logf
        except Exception:
            time.sleep(0.5)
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


def complete(prompt, n_predict, stops, timeout=240):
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
    matches = re.findall(r"####\s*[^0-9\-\+\n]{0,6}([-+]?[0-9][0-9,]*\.?[0-9]*)", text)
    if matches:
        return matches[-1].replace(",", "").rstrip(".")
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        nums = re.findall(r"[-+]?[0-9][0-9,]*\.?[0-9]*", boxed[-1])
        if nums:
            return nums[-1].replace(",", "").rstrip(".")
    nums = re.findall(r"[-+]?[0-9][0-9,]*\.?[0-9]*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""


def num_equal(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return a.strip() == b.strip()


def load_gsm8k_50():
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"id": i, "question": ds[i]["question"], "gold": extract_gsm8k_num(ds[i]["answer"])} for i in range(50)]


def load_arc_100():
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    map_num = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    items = []
    for i in range(100):
        row = ds[i]
        norm_labels = [map_num.get(l, l) for l in row["choices"]["label"]]
        gold = map_num.get(row["answerKey"], row["answerKey"])
        opts = "\n".join(f"{l}. {t}" for l, t in zip(norm_labels, row["choices"]["text"]))
        items.append({"id": i, "question": row["question"], "opts": opts, "labels": norm_labels, "gold": gold})
    return items


def build_niah_trials(wiki_text, include_32k=False):
    paras = [p.strip() for p in wiki_text.split("\n") if len(p.strip()) > 60]
    trials = []
    rng = random.Random(20261204)
    specs = [(8192, 31000, 2), (16384, 62000, 2)]
    if include_32k:
        specs.append((32768, 120000, 1))
    for target_tokens, approx_chars, n_seeds in specs:
        for depth in [0.10, 0.30, 0.50, 0.70, 0.90]:
            for seed_idx in range(n_seeds):
                passkey = str(rng.randint(1000000, 9999999))
                start_p = rng.randint(0, max(1, len(paras) - 400))
                chunks, total_len, idx = [], 0, start_p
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
                trials.append({
                    "target_tokens": target_tokens,
                    "depth": depth,
                    "seed_idx": seed_idx,
                    "passkey": passkey,
                    "user_msg": user_msg,
                })
    return trials


def safe_complete(proc_ref, model_path, ctk, ctv, rd, ctx_len, tag, prompt, n_predict, stops):
    for attempt in range(3):
        try:
            return complete(prompt, n_predict, stops)
        except Exception as e:
            print(f"    [WARN] request failed ({e}), restarting server (attempt {attempt+1})...", flush=True)
            stop_server(proc_ref[0], proc_ref[1])
            proc_ref[0], proc_ref[1] = start_server(model_path, ctk, ctv, rd, ctx_len, tag)
    return ""


def main():
    gsm_items = load_gsm8k_50()
    arc_items = load_arc_100()
    with open(WIKI_PATH) as f:
        wiki_text = f.read()

    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            results = json.load(f)
    else:
        results = {
            "hardware": "AMD Radeon VII (gfx906, 16 GiB HBM2)",
            "binary": BIN_SERVER,
            "binary_mtime": os.path.getmtime(BIN_SERVER),
            "models": {},
        }

    stops = ["<|im_end|>", "<|endoftext|>"]

    for mname, mpath, family, cfgs, inc_32k in MODELS:
        print(f"\n==================== LARGE TASKS: {mname} ====================", flush=True)
        results.setdefault("models", {}).setdefault(mname, {})
        niah_trials = build_niah_trials(wiki_text, include_32k=inc_32k)

        for cname, ctk, ctv, rd in cfgs:
            if cname in results["models"][mname] and "niah" in results["models"][mname][cname]:
                print(f"  Skipping completed {mname} / {cname}", flush=True)
                continue

            print(f"\n--- {mname} | {cname} (ctk={ctk}, rd={rd}) ---", flush=True)
            entry = {}

            # Phase A: GSM8K (50) + ARC-Challenge (100) at ctx=2048
            proc, logf = start_server(mpath, ctk, ctv, rd, 2048, f"{mname[:8]}_a")
            proc_ref = [proc, logf]
            try:
                t0 = time.time()
                gsm_ok = []
                for it in gsm_items:
                    umsg = (
                        "Solve this math problem step by step. Put your final numeric answer after '#### ' on the last line.\n\n"
                        f"Question: {it['question']}"
                    )
                    resp = safe_complete(proc_ref, mpath, ctk, ctv, rd, 2048, f"{mname[:8]}_a",
                                         format_chat(family, umsg), 384, stops)
                    pred = extract_gsm8k_num(resp)
                    gsm_ok.append(num_equal(pred, it["gold"]))
                entry["gsm8k"] = {
                    "n": len(gsm_ok), "correct": sum(gsm_ok),
                    "acc_pct": round(100.0 * sum(gsm_ok) / len(gsm_ok), 2),
                    "outcomes": gsm_ok, "wall_s": round(time.time() - t0, 1),
                }
                print(f"  GSM8K ({len(gsm_ok)}): {sum(gsm_ok)}/{len(gsm_ok)} ({entry['gsm8k']['acc_pct']:.1f}%) [{entry['gsm8k']['wall_s']}s]", flush=True)

                t0 = time.time()
                arc_ok = []
                for it in arc_items:
                    umsg = (
                        "Answer the multiple-choice question with ONLY the single capital letter of the correct choice.\n\n"
                        f"Question: {it['question']}\n{it['opts']}\n\nAnswer:"
                    )
                    resp = safe_complete(proc_ref, mpath, ctk, ctv, rd, 2048, f"{mname[:8]}_a",
                                         format_chat(family, umsg), 16, stops)
                    m_let = re.search(r"\b([A-E])\b", resp.strip())
                    pred = m_let.group(1) if m_let else (resp.strip()[:1].upper() if resp.strip() else "")
                    arc_ok.append(pred == it["gold"])
                entry["arc_challenge"] = {
                    "n": len(arc_ok), "correct": sum(arc_ok),
                    "acc_pct": round(100.0 * sum(arc_ok) / len(arc_ok), 2),
                    "outcomes": arc_ok, "wall_s": round(time.time() - t0, 1),
                }
                print(f"  ARC   ({len(arc_ok)}): {sum(arc_ok)}/{len(arc_ok)} ({entry['arc_challenge']['acc_pct']:.1f}%) [{entry['arc_challenge']['wall_s']}s]", flush=True)
            finally:
                stop_server(proc_ref[0], proc_ref[1])

            # Phase B: NIAH (8K/16K, plus 32K on Qwen3.8-27B!)
            niah_ctx = 36864 if inc_32k else 20480
            proc, logf = start_server(mpath, ctk, ctv, rd, niah_ctx, f"{mname[:8]}_b")
            proc_ref = [proc, logf]
            try:
                t0 = time.time()
                by_len = {}
                for tr in niah_trials:
                    resp = safe_complete(proc_ref, mpath, ctk, ctv, rd, niah_ctx, f"{mname[:8]}_b",
                                         format_chat(family, tr["user_msg"]), 24, stops)
                    ok = tr["passkey"] in resp
                    k = str(tr["target_tokens"])
                    by_len.setdefault(k, []).append({"depth": tr["depth"], "seed": tr["seed_idx"], "ok": ok, "resp": resp.strip()[:40]})
                niah_summary = {"details": by_len, "wall_s": round(time.time() - t0, 1)}
                msg_parts = []
                for k, rows in by_len.items():
                    c_ok = sum(1 for r in rows if r["ok"])
                    niah_summary[f"{int(k)//1024}k_correct"] = c_ok
                    niah_summary[f"{int(k)//1024}k_total"] = len(rows)
                    niah_summary[f"{int(k)//1024}k_pct"] = round(100.0 * c_ok / len(rows), 1)
                    msg_parts.append(f"{int(k)//1024}K={c_ok}/{len(rows)}")
                entry["niah"] = niah_summary
                print(f"  NIAH  : {' | '.join(msg_parts)} [{niah_summary['wall_s']}s]", flush=True)
            finally:
                stop_server(proc_ref[0], proc_ref[1])

            results["models"][mname][cname] = entry
            with open(OUT_PATH, "w") as f:
                json.dump(results, f, indent=2)

        # Compute paired McNemar stats vs f16_rd0 and vs same-quant rd0
        mres = results["models"][mname]
        if "f16_rd0" in mres:
            stats = {}
            base = mres["f16_rd0"]
            for cname, entry in mres.items():
                if cname in ("f16_rd0", "mcnemar"):
                    continue
                stats[f"{cname}_vs_f16"] = {
                    "gsm8k": mcnemar_exact(base["gsm8k"]["outcomes"], entry["gsm8k"]["outcomes"]),
                    "arc":   mcnemar_exact(base["arc_challenge"]["outcomes"], entry["arc_challenge"]["outcomes"]),
                }
                if cname.endswith("_rd1"):
                    rd0 = cname[:-4] + "_rd0"
                    if rd0 in mres:
                        stats[f"{cname}_vs_{rd0}"] = {
                            "gsm8k": mcnemar_exact(mres[rd0]["gsm8k"]["outcomes"], entry["gsm8k"]["outcomes"]),
                            "arc":   mcnemar_exact(mres[rd0]["arc_challenge"]["outcomes"], entry["arc_challenge"]["outcomes"]),
                        }
            results["models"][mname]["mcnemar"] = stats
            with open(OUT_PATH, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nALL LARGE TASKS DONE! Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
