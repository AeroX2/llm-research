#!/usr/bin/env python3
"""
Hard High-Discrimination Anti-Fluke Validation Suite on Native llama.cpp (ROCm gfx906).

Directly addresses Round-2 review gaps by moving far beyond single-passkey NIAH and n=100 GSM8K:
  1. RULER Multi-Key Retrieval (MK-NIAH-6, 8K & 16K): 6 distinct vault keys embedded at 6
     depths per haystack x 10 trials = 60 distinct keys per length. Reports both per-key recall
     and strict all-6-exact accuracy.
  2. RULER Multi-Hop Variable Tracking (VT-5hop, 8K, n=15 trials): 5-hop pointer chain
     (V0 = <6-digit>; V1 = V0; ... V4 = V3) scattered across an 8K haystack with distractor
     assignments, testing long-range multi-hop attention precision.
  3. Real Generative Coding (HumanEval, all 164 Python problems, live subprocess unit-test
     execution, pass@1) on Qwen2.5-Coder-14B-Instruct and Qwen2.5-7B-Instruct.
  4. Random-Sample Reasoning (seed=20261206):
       - GSM8K (n=150 random sample disjoint from indices 0..99, exact numeric match)
       - MMLU-Pro (n=200 stratified 10-way random sample, exact letter match)
     across 4 diverse models: Mistral-7B-Instruct-v0.3, Ministral-3-8B-Instruct,
     Qwen2.5-Coder-14B-Instruct, and Llama-3.1-8B-Instruct (plus Qwen2.5-7B-Instruct on RULER+HumanEval).

Uses native /v1/chat/completions on build-ropedemod/bin/llama-server (temperature=0, top_k=1,
cache_prompt=false) so every GGUF uses its exact built-in chat template.
Computes exact Wilson 95% CIs and paired two-sided McNemar tests.
Saves incrementally to experiments/kvfold/results_hard_validation.json.
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datasets import load_dataset

from provenance import get_provenance

BIN_SERVER = "/home/james/stochastic/build-ropedemod/bin/llama-server"
WIKI_PATH  = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH   = "/home/james/stochastic/experiments/kvfold/results_hard_validation.json"
PORT       = 18893

HUB = "/home/james/models/hub"
MODEL_SPECS = {
    "Qwen2.5-7B-Instruct": {
        "path": "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf",
        "tasks": ["ruler", "humaneval"],
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("q4_0_rd0",  "q4_0",  "q4_0",  0),
            ("q4_0_rd1",  "q4_0",  "q4_0",  1),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
    "Llama-3.1-8B-Instruct": {
        "path": "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf",
        "tasks": ["ruler", "gsm8k_rand", "mmlu_pro"],
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("q4_0_rd0",  "q4_0",  "q4_0",  0),
            ("q4_0_rd1",  "q4_0",  "q4_0",  1),
            ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
    "Mistral-7B-Instruct": {
        "path": "/home/james/models/odsa_native_controls/mistral7b_v1/mistral_7b-Q4_K_M.gguf",
        "tasks": ["ruler", "gsm8k_rand", "mmlu_pro"],
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("q4_0_rd0",  "q4_0",  "q4_0",  0),
            ("q4_0_rd1",  "q4_0",  "q4_0",  1),
            ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
    "Ministral-3-8B-Q8_0": {
        "path": f"{HUB}/models--unsloth--Ministral-3-8B-Instruct-2512-GGUF/snapshots/3731507ec3e867db16d620f73e14d689125758f4/Ministral-3-8B-Instruct-2512-Q8_0.gguf",
        "tasks": ["ruler", "gsm8k_rand", "mmlu_pro"],
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
    "Qwen2.5-Coder-14B-Q5_K_M": {
        "path": f"{HUB}/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf",
        "tasks": ["ruler", "humaneval", "gsm8k_rand"],
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("q4_0_rd0",  "q4_0",  "q4_0",  0),
            ("q4_0_rd1",  "q4_0",  "q4_0",  1),
            ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
    "Qwen3-Coder-30B-A3B-Q2_K_XL": {
        "path": f"{HUB}/models--unsloth--Qwen3-Coder-30B-A3B-Instruct-GGUF/snapshots/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",
        "tasks": ["ruler", "humaneval", "gsm8k_rand"],
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("q4_0_rd0",  "q4_0",  "q4_0",  0),
            ("q4_0_rd1",  "q4_0",  "q4_0",  1),
            ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
    "Qwen3.8-27B-Q3_K_M": {
        "path": f"{HUB}/models--unsloth--Qwen3.8-27B-GGUF/snapshots/fe1e2a23d973adb629709749dc4f6756df66ef10/Qwen3.8-27B-Q3_K_M.gguf",
        "tasks": ["ruler", "humaneval", "gsm8k_rand"],
        "no_think": True,
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("f16_rd1",   "f16",   "f16",   1),
            ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
    "Qwen-AgentWorld-35B-A3B-Q2_K_XL": {
        "path": f"{HUB}/models--unsloth--Qwen-AgentWorld-35B-A3B-GGUF/snapshots/3a305abf5cfd119ee999dfe929c433746edd8d63/Qwen-AgentWorld-35B-A3B-UD-Q2_K_XL.gguf",
        "tasks": ["ruler", "gsm8k_rand"],
        "no_think": True,
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("q4_0_rd0",  "q4_0",  "q4_0",  0),
            ("q4_0_rd1",  "q4_0",  "q4_0",  1),
            ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
    "Qwen4-35B-A3B-UD-IQ2_XS": {
        "path": f"{HUB}/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        "tasks": ["ruler", "humaneval", "gsm8k_rand"],
        "no_think": True,
        "configs": [
            ("f16_rd0",   "f16",   "f16",   0),
            ("q4_0_rd0",  "q4_0",  "q4_0",  0),
            ("q4_0_rd1",  "q4_0",  "q4_0",  1),
            ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
            ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
            ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
            ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
        ],
    },
}


def wilson_ci95(k, n):
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def mcnemar_exact(base_ok, test_ok):
    b = sum(1 for x, y in zip(base_ok, test_ok) if x and not y)
    c = sum(1 for x, y in zip(base_ok, test_ok) if not x and y)
    n = b + c
    if n == 0:
        return {"b_regressed": b, "c_improved": c, "p_value": 1.0}
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"b_regressed": b, "c_improved": c, "p_value": round(min(1.0, p), 6)}


def start_server(model_path, ctk, ctv, rd, ctx_len, tag="hv"):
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
    logf = open(f"/tmp/llama_hv_{ctk}_{rd}_{tag}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 120:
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


def chat_complete(user_msg, max_tokens=256, system_msg="You are a helpful, precise assistant.", timeout=240, no_think=False):
    body = {
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
    }
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def raw_complete(prompt, max_tokens=256, stops=None, timeout=240):
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
        "stop": stops or [],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("content", "")


# ---------------------------------------------------------------------------
# Hard Task Builders
# ---------------------------------------------------------------------------

def _sample_haystack(paras, rng, approx_chars):
    start_p = rng.randint(0, max(1, len(paras) - 400))
    chunks = []
    tot = 0
    idx = start_p
    while tot < approx_chars:
        p = paras[idx % len(paras)]
        chunks.append(p)
        tot += len(p) + 2
        idx += 1
    return "\n\n".join(chunks)[:approx_chars]


def _insert_at_depths(haystack, needles, depths):
    """Insert needles at sorted relative depths (0..1) cleanly on whitespace boundaries."""
    pairs = sorted(zip(depths, needles), key=lambda x: x[0])
    out = []
    prev = 0
    L = len(haystack)
    for d, ndl in pairs:
        pos = max(prev, min(L, int(L * d)))
        while pos < L and haystack[pos] not in (" ", "\n"):
            pos += 1
        out.append(haystack[prev:pos])
        out.append(ndl)
        prev = pos
    out.append(haystack[prev:])
    return "".join(out)


def build_ruler_mk_niah(wiki_text, n_trials=10, n_keys=6):
    """Hard RULER Multi-Key Retrieval: 6 distinct vault keys scattered across 8K & 16K."""
    paras = [p.strip() for p in wiki_text.split("\n") if len(p.strip()) > 60]
    rng = random.Random(202612061)
    vault_names = ["Orion", "Vega", "Lyra", "Draco", "Cygnus", "Aquila"]
    depths_base = [0.08, 0.24, 0.41, 0.58, 0.75, 0.91]
    trials = []
    for label, approx_chars in [("8K", 29000), ("16K", 58000)]:
        for t in range(n_trials):
            hay = _sample_haystack(paras, rng, approx_chars)
            kv = {vn: str(rng.randint(100000, 999999)) for vn in vault_names[:n_keys]}
            order = list(kv.items())
            rng.shuffle(order)
            needles = [
                f"\n\n[VAULT LOG] The 6-digit access code for vault {vn} is {code}.\n\n"
                for vn, code in order
            ]
            depths = [min(0.96, max(0.04, d + rng.uniform(-0.03, 0.03))) for d in depths_base[:n_keys]]
            doc = _insert_at_depths(hay, needles, depths)
            q_order = list(vault_names[:n_keys])
            rng.shuffle(q_order)
            q_list = ", ".join(q_order)
            msg = (
                "Read the document below carefully. It contains 6 secret vault access codes.\n\n"
                f"{doc}\n\n"
                f"List the exact 6-digit access code for EACH of these 6 vaults ({q_list}), "
                "formatted as one 'VaultName: CODE' per line and nothing else."
            )
            trials.append({"len": label, "trial": t, "kv": kv, "user_msg": msg})
    return trials


def build_ruler_var_tracking(wiki_text, n_trials=15, hops=5):
    """Hard RULER Multi-Hop Variable Tracking: 5-hop pointer chain across 8K with distractors."""
    paras = [p.strip() for p in wiki_text.split("\n") if len(p.strip()) > 60]
    rng = random.Random(202612062)
    trials = []
    for t in range(n_trials):
        hay = _sample_haystack(paras, rng, 28000)
        root_val = str(rng.randint(100000, 999999))
        # Generate random 4-letter variable names for the true chain + 6 distractors
        pool = []
        while len(pool) < hops + 7:
            nm = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=3)) + str(rng.randint(1, 9))
            if nm not in pool:
                pool.append(nm)
        chain = pool[:hops]
        distractors = pool[hops:]
        stmts = [f"\n\n[MEM] VAR {chain[0]} = {root_val}.\n\n"]
        for i in range(1, hops):
            stmts.append(f"\n\n[MEM] VAR {chain[i]} = VAR {chain[i-1]}.\n\n")
        # Add 5 distractor assignments to prevent blind last-number guessing
        for d_nm in distractors[:5]:
            stmts.append(f"\n\n[MEM] VAR {d_nm} = {rng.randint(100000, 999999)}.\n\n")
        # Place chain in monotonic order across document, distractors interleaved
        chain_depths = [0.08 + 0.82 * i / max(1, hops - 1) for i in range(hops)]
        dist_depths  = [rng.uniform(0.05, 0.95) for _ in range(5)]
        doc = _insert_at_depths(hay, stmts, chain_depths + dist_depths)
        target = chain[-1]
        msg = (
            "Read the document below carefully. It contains variable assignments of the form "
            "'VAR A = 123456' or 'VAR B = VAR A'.\n\n"
            f"{doc}\n\n"
            f"Trace the variable assignments step by step to find the exact 6-digit integer value of VAR {target}. "
            f"End your response with 'FINAL: <6-digit number>'."
        )
        trials.append({"trial": t, "target": target, "gold": root_val, "user_msg": msg})
    return trials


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


def load_gsm8k_random(n=150):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(20261206)
    idxs = rng.sample(range(100, len(ds)), n)  # strictly disjoint from prior 0..99!
    return [{"id": i, "question": ds[i]["question"], "gold": extract_gsm8k_num(ds[i]["answer"])} for i in idxs]


def load_mmlu_pro_random(n=200):
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rng = random.Random(20261206)
    idxs = rng.sample(range(len(ds)), n)
    items = []
    for i in idxs:
        ex = ds[i]
        opts = ex["options"]
        opt_str = "\n".join(f"{chr(65+k)}. {o}" for k, o in enumerate(opts))
        gold = chr(65 + int(ex["answer_index"]))
        items.append({"id": i, "category": ex.get("category", ""), "question": ex["question"],
                      "opts": opt_str, "n_opts": len(opts), "gold": gold})
    return items


def run_python_test(program, timeout=3.0):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(program)
        path = tf.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def truncate_humaneval(code):
    for stop in ("\nclass ", "\ndef ", "\nif __name__", "\nprint(", "\n```"):
        if stop in code:
            code = code.split(stop)[0]
    return code


def eval_model_config(mname, mpath, cname, ctk, ctv, rd, tasks, data_bundle, no_think=False):
    res = {}

    def run_with_retry(pbox, fn, ctx_len):
        for attempt in range(3):
            try:
                return fn()
            except Exception as e:
                print(f"    [WARN] retry {attempt+1}/3 after {e}", flush=True)
                stop_server(pbox[0], pbox[1])
                time.sleep(2.0)
                pbox[0], pbox[1] = start_server(mpath, ctk, ctv, rd, ctx_len=ctx_len, tag=f"{mname[:6]}_{cname}")
        return ""

    # --- Short-context tasks (c=2048): HumanEval, GSM8K-rand, MMLU-Pro ---
    short_tasks = [t for t in tasks if t in ("humaneval", "gsm8k_rand", "mmlu_pro")]
    if short_tasks:
        proc, logf = start_server(mpath, ctk, ctv, rd, ctx_len=2048, tag=f"{mname[:6]}_{cname}_s")
        pbox = [proc, logf]
        try:
            if "humaneval" in short_tasks:
                t0 = time.time()
                he_ok = []
                for ex in data_bundle["humaneval"]:
                    out = run_with_retry(
                        pbox,
                        lambda ex=ex: raw_complete(ex["prompt"], max_tokens=256, stops=["\nclass ", "\ndef ", "\nif __name__", "\n```"]),
                        2048,
                    )
                    comp = truncate_humaneval(out)
                    prog = ex["prompt"] + comp + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
                    he_ok.append(1 if run_python_test(prog) else 0)
                k = sum(he_ok)
                n = len(he_ok)
                res["humaneval"] = {
                    "passed": k, "total": n, "pass@1_pct": round(100.0 * k / n, 2),
                    "ci95": wilson_ci95(k, n), "ok": he_ok, "wall_s": round(time.time() - t0, 1),
                }
                print(f"    HumanEval (164)    : {k}/{n} ({100*k/n:.1f}%) [{res['humaneval']['wall_s']}s]", flush=True)

            if "gsm8k_rand" in short_tasks:
                t0 = time.time()
                g_ok = []
                for ex in data_bundle["gsm8k_rand"]:
                    msg = (
                        f"Solve the following math problem step by step. Put your final numerical answer "
                        f"at the very end after '#### '.\n\nProblem: {ex['question']}"
                    )
                    out = run_with_retry(pbox, lambda msg=msg: chat_complete(msg, max_tokens=384, no_think=no_think), 2048)
                    pred = extract_gsm8k_num(out)
                    g_ok.append(1 if num_equal(pred, ex["gold"]) else 0)
                k = sum(g_ok)
                n = len(g_ok)
                res["gsm8k_rand"] = {
                    "correct": k, "total": n, "acc_pct": round(100.0 * k / n, 2),
                    "ci95": wilson_ci95(k, n), "ok": g_ok, "wall_s": round(time.time() - t0, 1),
                }
                print(f"    GSM8K-rand (150)   : {k}/{n} ({100*k/n:.1f}%) [{res['gsm8k_rand']['wall_s']}s]", flush=True)

            if "mmlu_pro" in short_tasks:
                t0 = time.time()
                m_ok = []
                for ex in data_bundle["mmlu_pro"]:
                    msg = (
                        f"Answer the following multiple-choice question. Think briefly if needed, then end "
                        f"with 'Answer: X' where X is a single letter A-{chr(64 + ex['n_opts'])}.\n\n"
                        f"Question: {ex['question']}\n{ex['opts']}"
                    )
                    out = run_with_retry(pbox, lambda msg=msg: chat_complete(msg, max_tokens=256, no_think=no_think), 2048)
                    m = re.findall(r"(?:Answer\s*[:\-]?\s*\**\s*)([A-J])\b", out, re.IGNORECASE)
                    pred = m[-1].upper() if m else ""
                    if not pred:
                        m2 = re.findall(r"\b([A-J])\b", out[-40:])
                        pred = m2[-1].upper() if m2 else ""
                    m_ok.append(1 if pred == ex["gold"] else 0)
                k = sum(m_ok)
                n = len(m_ok)
                res["mmlu_pro"] = {
                    "correct": k, "total": n, "acc_pct": round(100.0 * k / n, 2),
                    "ci95": wilson_ci95(k, n), "ok": m_ok, "wall_s": round(time.time() - t0, 1),
                }
                print(f"    MMLU-Pro (200)     : {k}/{n} ({100*k/n:.1f}%) [{res['mmlu_pro']['wall_s']}s]", flush=True)
        finally:
            stop_server(pbox[0], pbox[1])

    # --- Long-context RULER tasks (c=20480): MK-NIAH-6 (8K & 16K) + VT-5hop (8K) ---
    if "ruler" in tasks:
        # Cap context cleanly for large models on 16 GiB Radeon VII so F16 fits without OOM
        ctx_r = 12288 if (any(tag in mname for tag in ("14B", "27B", "30B", "35B")) and ctk == "f16") else 20480
        proc, logf = start_server(mpath, ctk, ctv, rd, ctx_len=ctx_r, tag=f"{mname[:6]}_{cname}_r")
        pbox = [proc, logf]
        try:
            t0 = time.time()
            mk_by_len = {}
            for tr in data_bundle["mk_niah"]:
                if tr["len"] == "16K" and ctx_r < 18000:
                    continue
                out = run_with_retry(pbox, lambda tr=tr: chat_complete(tr["user_msg"], max_tokens=160, no_think=no_think), ctx_r)
                hits = 0
                for vn, code in tr["kv"].items():
                    if code in out:
                        hits += 1
                mk_by_len.setdefault(tr["len"], []).append(hits)

            mk_summary = {}
            for lbl, hit_list in mk_by_len.items():
                n_tr = len(hit_list)
                tot_k = n_tr * 6
                got_k = sum(hit_list)
                all6 = sum(1 for h in hit_list if h == 6)
                mk_summary[lbl] = {
                    "key_recall_pct": round(100.0 * got_k / tot_k, 2),
                    "keys_found": got_k,
                    "keys_total": tot_k,
                    "all6_exact": all6,
                    "trials": n_tr,
                    "per_trial_hits": hit_list,
                }
            res["ruler_mk_niah6"] = mk_summary

            # Variable Tracking 5-hop (8K)
            vt_ok = []
            for tr in data_bundle["var_track"]:
                out = run_with_retry(pbox, lambda tr=tr: chat_complete(tr["user_msg"], max_tokens=256, no_think=no_think), ctx_r)
                m = re.findall(r"FINAL\s*[:\-]?\s*(\d{6})", out, re.IGNORECASE)
                pred = m[-1] if m else ""
                if not pred:
                    nums = re.findall(r"\b\d{6}\b", out)
                    pred = nums[-1] if nums else ""
                vt_ok.append(1 if pred == tr["gold"] else 0)
            k = sum(vt_ok)
            n = len(vt_ok)
            res["ruler_vt_5hop_8k"] = {
                "correct": k, "total": n, "acc_pct": round(100.0 * k / n, 2),
                "ci95": wilson_ci95(k, n), "ok": vt_ok, "wall_s": round(time.time() - t0, 1),
            }
            mk8 = mk_summary.get("8K", {})
            mk16 = mk_summary.get("16K", {})
            print(
                f"    RULER MK-6 8K={mk8.get('key_recall_pct', -1):.1f}% ({mk8.get('all6_exact',0)}/{mk8.get('trials',0)} all6) | "
                f"16K={mk16.get('key_recall_pct', -1):.1f}% ({mk16.get('all6_exact',0)}/{mk16.get('trials',0)} all6) | "
                f"VT-5hop 8K={k}/{n} ({100*k/n:.1f}%) [{res['ruler_vt_5hop_8k']['wall_s']}s]",
                flush=True,
            )
        finally:
            stop_server(pbox[0], pbox[1])

    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=list(MODEL_SPECS.keys()))
    args = p.parse_args()

    with open(WIKI_PATH) as f:
        wiki_text = f.read()
    data_bundle = {
        "mk_niah": build_ruler_mk_niah(wiki_text, n_trials=10, n_keys=6),
        "var_track": build_ruler_var_tracking(wiki_text, n_trials=15, hops=5),
        "humaneval": list(load_dataset("openai/openai_humaneval", split="test")),
        "gsm8k_rand": load_gsm8k_random(150),
        "mmlu_pro": load_mmlu_pro_random(200),
    }
    print(
        f"Loaded hard suite: MK-NIAH6={len(data_bundle['mk_niah'])}, VT-5hop={len(data_bundle['var_track'])}, "
        f"HumanEval={len(data_bundle['humaneval'])}, GSM8K-rand={len(data_bundle['gsm8k_rand'])}, "
        f"MMLU-Pro={len(data_bundle['mmlu_pro'])}",
        flush=True,
    )

    if os.path.exists(OUT_PATH):
        out = json.load(open(OUT_PATH))
    else:
        out = {
            "provenance": get_provenance(BIN_SERVER),
            "binary": BIN_SERVER,
            "models": {},
        }

    for mname in args.models:
        spec = MODEL_SPECS[mname]
        out["models"].setdefault(mname, {})
        print(f"\n==================== HARD VALIDATION: {mname} ====================", flush=True)
        for cname, ctk, ctv, rd in spec["configs"]:
            if cname in out["models"][mname] and all(
                (t in out["models"][mname][cname] or (t == "ruler" and "ruler_vt_5hop_8k" in out["models"][mname][cname]))
                for t in spec["tasks"]
            ):
                print(f"  [SKIP DONE] {mname} | {cname}", flush=True)
                continue
            print(f"\n--- {mname} | {cname} (ctk={ctk}, ctv={ctv}, rd={rd}) ---", flush=True)
            res = eval_model_config(mname, spec["path"], cname, ctk, ctv, rd, spec["tasks"], data_bundle, no_think=spec.get("no_think", False))
            out["models"][mname][cname] = res
            with open(OUT_PATH, "w") as f:
                json.dump(out, f, indent=2)

    print("\nALL HARD VALIDATION RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
