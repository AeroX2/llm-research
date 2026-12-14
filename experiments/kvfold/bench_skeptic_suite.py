#!/usr/bin/env python3
"""
Skeptical 8-Pillar "Try to Break RoPE-Demod" Validation Suite on Native llama.cpp (ROCm gfx906).

Tests 8 completely independent AI benchmarks & adversarial serving stress tests across
cached large models (Qwen3-Coder-30B-A3B, Qwen2.5-Coder-14B, Qwen4-35B-A3B, DeepSeek-R1-32B)
and the full 7-config KV ladder (f16, q4_0 RD=0/1, kv3_0 RD=0/1, kv2_0 RD=0/1):

  1. IFEval (google/IFEval)               : Programmatic verifiable instruction-following constraints
  2. MBPP+ (evalplus/mbppplus)            : Real Python coding w/ strict EvalPlus unit-test execution
  3. BBH (lukaemon/bbh, 6 subtasks)       : Multi-step symbolic, logical & state-tracking reasoning
  4. MMLU-Pro (TIGER-Lab/MMLU-Pro)        : Stratified 14-domain 10-way knowledge & reasoning
  5. MGSM (juletxara/mgsm, zh/ja/de)      : Non-English multilingual math reasoning
  6. LongBench-v2 + HotpotQA-16K          : Real 12K-22K long-context comprehension & 2-hop multi-doc QA
  7. Realistic Serving Stress             :
       - 7A: 6-turn stateful chat with LIVE KV prefix reuse (cache_prompt=True)
       - 7B: Non-greedy production sampling (temp=0.6, top_p=0.95) stability & repetition check
  8. Adversarial / Weird Input Torture    :
       - 8A: Repetitive server-log prefix poisoning (~400 tok repetitive prefix attacking mu_pre)
       - 8B: Strict nested JSON schema extraction (JSON parse rate + all-5-fields exact accuracy)

Saves incrementally after every model/config to results_skeptic_suite.json.
"""
import argparse
import collections
import json
import math
import os
import random
import re
import string
import subprocess
import sys
import tempfile
import time
import urllib.request
from datasets import load_dataset

BIN_SERVER = "/home/james/stochastic/build-ropedemod/bin/llama-server"
OUT_PATH   = "/home/james/llm-research/experiments/kvfold/results_skeptic_suite.json"
PORT       = 18897
SEED       = 20261214

HUB = "/home/james/models/hub"
MODEL_SPECS = {
    "Qwen3-Coder-30B-A3B-Q2_K_XL": {
        "path": f"{HUB}/models--unsloth--Qwen3-Coder-30B-A3B-Instruct-GGUF/snapshots/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",
        "no_think": False,
        "f16_long_ctx": 24576,
    },
    "Qwen4-35B-A3B-UD-IQ2_XS": {
        "path": f"{HUB}/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        "no_think": True,
        "f16_long_ctx": 24576,
    },
    "Qwen2.5-Coder-14B-Q5_K_M": {
        "path": f"{HUB}/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf",
        "no_think": False,
        "f16_long_ctx": 16384,
    },
    "DeepSeek-R1-Distill-Qwen-32B-Q2_K": {
        "path": f"{HUB}/models--unsloth--DeepSeek-R1-Distill-Qwen-32B-GGUF/snapshots/1938d05cc893a60f37be1dc16e7465038f4fca63/DeepSeek-R1-Distill-Qwen-32B-Q2_K.gguf",
        "no_think": True,
        "f16_long_ctx": 12288,
    },
}

CONFIGS = [
    ("f16_rd0",   "f16",   "f16",   0),
    ("q4_0_rd0",  "q4_0",  "q4_0",  0),
    ("q4_0_rd1",  "q4_0",  "q4_0",  1),
    ("kv3_0_rd0", "kv3_0", "kv3_0", 0),
    ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
    ("kv2_0_rd0", "kv2_0", "kv2_0", 0),
    ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
]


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


def start_server(model_path, ctk, ctv, rd, ctx_len, tag="sk"):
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
    logf = open(f"/tmp/llama_sk_{ctk}_{rd}_{tag}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 150:
        if proc.poll() is not None:
            logf.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode}) for {tag} c={ctx_len}")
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


def chat_messages(messages, max_tokens=256, temperature=0.0, top_p=1.0, seed=42,
                  cache_prompt=False, no_think=False, timeout=240):
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_k": 1 if temperature == 0.0 else 40,
        "top_p": top_p,
        "seed": seed,
        "repeat_penalty": 1.0,
        "cache_prompt": cache_prompt,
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
    msg = data["choices"][0]["message"]["content"] or ""
    # Strip any leaked <think>...</think> block if present
    msg = re.sub(r"<think>.*?</think>\s*", "", msg, flags=re.DOTALL)
    return msg


def chat_one(user_msg, system_msg="You are a helpful, precise assistant.", **kwargs):
    return chat_messages([
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ], **kwargs)


# ==============================================================================
# 1. Exact Deterministic Google IFEval Verifier (24 programmatic rule types)
# ==============================================================================
def _count_words(text):
    return len(re.findall(r"\b\w+\b", text))


def _count_sentences(text):
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(sents)


def _count_paragraphs(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return len(paras)


def _check_relation(val, target, relation):
    if relation == "less than":
        return val < target
    return val >= target  # "at least"


def check_ifeval_instruction(resp, inst_id, kw):
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    text = resp.strip()
    low = text.lower()

    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "detectable_format:number_highlighted_sections":
        hits = re.findall(r"\*[^*\n]+\*", text)
        return len(hits) >= int(kw.get("num_highlights", 1))
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", text)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if inst_id == "detectable_format:json_format":
        cand = text
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cand)
        if m:
            cand = m.group(1).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:multiple_sections":
        splitter = kw.get("section_spliter", "Section")
        hits = re.findall(rf"\b{re.escape(splitter)}\s+\d+", text, re.IGNORECASE)
        return len(hits) >= int(kw.get("num_sections", 1))
    if inst_id == "detectable_format:constrained_response":
        return any(opt in low for opt in ["my answer is yes", "my answer is no", "my answer is maybe"])
    if inst_id == "detectable_content:number_placeholders":
        ph = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(ph) >= int(kw.get("num_placeholders", 1))
    if inst_id == "detectable_content:postscript":
        marker = kw.get("postscript_marker", "P.S.")
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(pat, text, re.IGNORECASE))
    if inst_id == "length_constraints:number_words":
        return _check_relation(_count_words(text), int(kw.get("num_words", 0)), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_sentences":
        return _check_relation(_count_sentences(text), int(kw.get("num_sentences", 0)), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in text.split("***") if p.strip()]
        if len(paras) == 1:
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        n_par = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1)) - 1
        first_w = str(kw.get("first_word", "")).lower()
        if len(paras) != n_par or nth < 0 or nth >= len(paras):
            return False
        m = re.match(r"[\W_]*([A-Za-z0-9']+)", paras[nth])
        return bool(m and m.group(1).lower() == first_w)
    if inst_id == "keywords:existence":
        kws = kw.get("keywords", [])
        return all(re.search(re.escape(w.lower()), low) for w in kws)
    if inst_id == "keywords:forbidden_words":
        fws = kw.get("forbidden_words", [])
        return all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in fws)
    if inst_id == "keywords:frequency":
        w = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", low))
        return _check_relation(cnt, int(kw.get("frequency", 1)), kw.get("relation", "at least"))
    if inst_id == "keywords:letter_frequency":
        lt = str(kw.get("letter", "")).lower()
        cnt = low.count(lt)
        return _check_relation(cnt, int(kw.get("let_frequency", 1)), kw.get("let_relation", "at least"))
    if inst_id == "change_case:english_capital":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if inst_id == "change_case:english_lowercase":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if inst_id == "change_case:capital_word_frequency":
        cap_words = [w for w in re.findall(r"\b[A-Za-z]+\b", text) if w.isupper() and len(w) > 1]
        return _check_relation(len(cap_words), int(kw.get("capital_frequency", 1)), kw.get("capital_relation", "at least"))
    if inst_id == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip().lower()
        return low.rstrip(" \"'").endswith(ep.rstrip(" \"'"))
    if inst_id == "startend:quotation":
        return len(text) >= 2 and text[0] == '"' and text[-1] == '"'
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if inst_id == "combination:repeat_prompt":
        pt = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return low.startswith(pt)
    return True


def load_ifeval(n=80):
    ds = load_dataset("google/IFEval", split="train")
    elig = [r for r in ds if "language:response_language" not in r["instruction_id_list"]]
    rng = random.Random(SEED)
    idxs = sorted(rng.sample(range(len(elig)), min(n, len(elig))))
    return [elig[i] for i in idxs]


# ==============================================================================
# 2. MBPP+ Coding Execution Harness
# ==============================================================================
def load_mbpp_plus(n=100):
    ds = load_dataset("evalplus/mbppplus", split="test")
    rng = random.Random(SEED + 1)
    idxs = sorted(rng.sample(range(len(ds)), min(n, len(ds))))
    items = []
    for i in idxs:
        r = ds[i]
        # Extract expected function signature from reference code
        m = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*\s*\([^)]*\))", r["code"])
        sig = m.group(1) if m else ""
        items.append({
            "task_id": r["task_id"],
            "prompt": r["prompt"],
            "sig": sig,
            "test_imports": r["test_imports"] or [],
            "test_list": r["test_list"] or [],
            "test": r["test"] or "",
        })
    return items


def extract_python_code(resp):
    blocks = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", resp)
    if blocks:
        return blocks[0]
    return resp


def run_mbpp_code(code, item, timeout_s=5.0):
    imports = "\n".join(item["test_imports"]) if isinstance(item["test_imports"], list) else ""
    base_asserts = "\n".join(item["test_list"]) if isinstance(item["test_list"], list) else ""
    # Prefer EvalPlus full test if it doesn't require unavailable modules, else base asserts
    script = f"{imports}\n{code}\n\n{base_asserts}\n"
    if item["test"]:
        script = f"{imports}\n{code}\n\n{base_asserts}\n\n{item['test']}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout_s)
        return p.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ==============================================================================
# 3. BBH (6 Hard Subtasks x 20 = 120)
# ==============================================================================
BBH_SUBTASKS = [
    "boolean_expressions",
    "date_understanding",
    "logical_deduction_five_objects",
    "tracking_shuffled_objects_five_objects",
    "web_of_lies",
    "multistep_arithmetic_two",
]


def load_bbh(per_sub=20):
    rng = random.Random(SEED + 2)
    items = []
    for sub in BBH_SUBTASKS:
        ds = load_dataset("lukaemon/bbh", sub, split="test")
        idxs = sorted(rng.sample(range(len(ds)), min(per_sub, len(ds))))
        for i in idxs:
            items.append({"subtask": sub, "input": ds[i]["input"], "target": ds[i]["target"].strip()})
    return items


def score_bbh(out, target, subtask):
    tgt = target.strip()
    # Check explicit FINAL ANSWER: ... marker first
    m = re.findall(r"(?:Final\s*Answer|Answer)\s*[:\-]?\s*\**\s*([^\n]+)", out, re.IGNORECASE)
    cand = m[-1].strip() if m else out.strip().splitlines()[-1] if out.strip() else ""
    cand = cand.strip(" .*`\"'")

    if tgt.startswith("(") and len(tgt) == 3 and tgt[2] == ")":
        letter = tgt[1].upper()
        m1 = re.findall(r"\(([A-F])\)", cand, re.IGNORECASE)
        if m1:
            return m1[-1].upper() == letter
        m2 = re.findall(r"\b([A-F])\b", cand)
        if m2:
            return m2[-1].upper() == letter
        m3 = re.findall(r"\(([A-F])\)", out[-80:], re.IGNORECASE)
        return bool(m3 and m3[-1].upper() == letter)

    if tgt in ("True", "False"):
        m1 = re.findall(r"\b(True|False)\b", cand, re.IGNORECASE)
        if m1:
            return m1[-1].lower() == tgt.lower()
        m2 = re.findall(r"\b(True|False)\b", out[-80:], re.IGNORECASE)
        return bool(m2 and m2[-1].lower() == tgt.lower())

    if tgt in ("Yes", "No"):
        m1 = re.findall(r"\b(Yes|No)\b", cand, re.IGNORECASE)
        if m1:
            return m1[-1].lower() == tgt.lower()
        m2 = re.findall(r"\b(Yes|No)\b", out[-80:], re.IGNORECASE)
        return bool(m2 and m2[-1].lower() == tgt.lower())

    # Integer (multistep_arithmetic_two)
    nums = re.findall(r"-?\d+", cand.replace(",", ""))
    if nums:
        return nums[-1] == tgt
    nums2 = re.findall(r"-?\d+", out[-80:].replace(",", ""))
    return bool(nums2 and nums2[-1] == tgt)


# ==============================================================================
# 4. MMLU-Pro (n=120 stratified across all 14 domains, seed 20261214)
# ==============================================================================
def load_mmlu_pro(n=120):
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = {}
    for i, r in enumerate(ds):
        by_cat.setdefault(r["category"], []).append(i)
    rng = random.Random(SEED + 3)
    cats = sorted(by_cat.keys())
    per = max(1, n // len(cats))
    chosen = []
    for c in cats:
        pool = by_cat[c]
        chosen.extend(rng.sample(pool, min(per, len(pool))))
    left = n - len(chosen)
    if left > 0:
        rem = [i for i in range(len(ds)) if i not in set(chosen)]
        chosen.extend(rng.sample(rem, min(left, len(rem))))
    chosen.sort()
    items = []
    for i in chosen:
        r = ds[i]
        opts = "\n".join(f"{chr(65+j)}. {o}" for j, o in enumerate(r["options"]))
        items.append({"idx": i, "category": r["category"], "question": r["question"], "options": opts, "gold": r["answer"].strip().upper()})
    return items


# ==============================================================================
# 5. MGSM Multilingual Math (zh + ja + de)
# ==============================================================================
def load_mgsm(per_lang=20):
    rng = random.Random(SEED + 4)
    items = []
    for lang in ("zh", "ja", "de"):
        ds = load_dataset("juletxara/mgsm", lang, split="test")
        idxs = sorted(rng.sample(range(len(ds)), min(per_lang, len(ds))))
        for i in idxs:
            items.append({"lang": lang, "question": ds[i]["question"], "gold": str(ds[i]["answer_number"])})
    return items


def extract_last_num(text):
    m = re.findall(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").rstrip(".0") if "." in m[-1] and m[-1].endswith(".0") else m[-1].replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return ""
    s = nums[-1].replace(",", "")
    try:
        fv = float(s)
        if abs(fv - round(fv)) < 1e-6:
            return str(int(round(fv)))
        return str(fv)
    except Exception:
        return s


# ==============================================================================
# 6. LongBench-v2 (real 10K-19K docs) + HotpotQA-16K (real 2-hop multi-doc QA)
# ==============================================================================
def load_longbench_v2(n=35, max_chars=74000):
    ds = load_dataset("zai-org/LongBench-v2", split="train")
    elig = [r for r in ds if len(r["context"]) <= max_chars]
    elig.sort(key=lambda r: len(r["context"]))
    if len(elig) > n:
        rng = random.Random(SEED + 5)
        elig = sorted(rng.sample(elig, n), key=lambda r: len(r["context"]))
    return [{
        "id": r["_id"],
        "domain": r["domain"],
        "difficulty": r["difficulty"],
        "ctx_chars": len(r["context"]),
        "context": r["context"],
        "question": r["question"],
        "choices": f"A. {r['choice_A']}\nB. {r['choice_B']}\nC. {r['choice_C']}\nD. {r['choice_D']}",
        "gold": r["answer"].strip().upper(),
    } for r in elig]


def _norm_ans(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred, gold):
    pt = _norm_ans(pred).split()
    gt = _norm_ans(gold).split()
    if not pt or not gt:
        return 0.0
    common = collections.Counter(pt) & collections.Counter(gt)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec = n_same / len(pt)
    rec = n_same / len(gt)
    return 2 * prec * rec / (prec + rec)


def load_hotpotqa_long(n=25, target_chars=52000):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = random.Random(SEED + 6)
    # Build pool of real Wikipedia paragraphs
    all_paras = []
    for i in range(min(600, len(ds))):
        ctx = ds[i]["context"]
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            all_paras.append((title, " ".join(sents)))
    items = []
    cand_idxs = rng.sample(range(min(600, len(ds))), min(n * 2, 200))
    for idx in cand_idxs:
        if len(items) >= n:
            break
        r = ds[idx]
        sf_titles = set(r["supporting_facts"]["title"])
        ctx = r["context"]
        gold_docs = [(t, " ".join(s)) for t, s in zip(ctx["title"], ctx["sentences"]) if t in sf_titles]
        if len(gold_docs) < 2:
            continue
        docs = []
        tot_c = sum(len(t) + len(b) for t, b in gold_docs)
        used_t = set(sf_titles)
        while tot_c < target_chars:
            t, b = all_paras[rng.randrange(len(all_paras))]
            if t in used_t:
                continue
            used_t.add(t)
            docs.append((t, b))
            tot_c += len(t) + len(b) + 20
        # Insert the 2 gold documents at distant positions (15%..35% and 65%..85%)
        p1 = int(len(docs) * rng.uniform(0.15, 0.35))
        p2 = int(len(docs) * rng.uniform(0.65, 0.85))
        docs.insert(p1, gold_docs[0])
        docs.insert(p2 + 1, gold_docs[1])
        haystack = "\n\n".join(f"### Document: {t}\n{b}" for t, b in docs)
        items.append({
            "id": r["id"],
            "question": r["question"],
            "gold": r["answer"],
            "ctx_chars": len(haystack),
            "haystack": haystack,
        })
    return items


# ==============================================================================
# 7A. Stateful 6-Turn Chat with LIVE KV Cache Prefix Reuse (cache_prompt=True)
# ==============================================================================
def build_multiturn_dialogues(n=15):
    rng = random.Random(SEED + 7)
    owners = ["Alice Chen", "Marcus Webb", "Priya Nair", "Tomasz Nowak", "Elena Rossi", "Kenji Sato", "Nadia Al-Mansoor"]
    services = ["billing-api", "auth-gateway", "search-indexer", "event-router", "ledger-sync", "metrics-ingest"]
    regions = ["us-east-1", "eu-central-1", "ap-southeast-2", "us-west-2", "eu-west-1"]
    dialogues = []
    for i in range(n):
        proj = f"Project-{rng.choice(['Atlas','Vega','Helios','Kestrel','Orion','Boreal'])}-{100+i}"
        o1, o2 = rng.sample(owners, 2)
        s1, s2 = rng.sample(services, 2)
        r1, r2 = rng.sample(regions, 2)
        port1, port2 = rng.randint(4000, 7999), rng.randint(8000, 9999)
        bud1 = rng.randint(20, 80) * 1000
        bud_add = rng.randint(5, 25) * 1000
        bud_final = bud1 + bud_add
        code = f"TK-{rng.randint(10000, 99999)}"
        filler = (
            "Background context note: Our quarterly platform architecture review tracks latency percentiles, "
            "retry backoff budgets, canary rollout windows, TLS certificate rotation schedules, and database "
            "connection pool saturation across staging and production clusters. "
        ) * 6

        turns = [
            (
                f"We are launching {proj}. Initial specs:\n"
                f"- Lead owner: {o1}\n- Primary service: {s1}\n- Region: {r1}\n"
                f"- Service port: {port1}\n- Approved budget: ${bud1}\n- Audit ticket: {code}\n\n"
                f"{filler}\nConfirm you recorded the initial specs in 1 sentence."
            ),
            f"Update 1 for {proj}: {o1} moved to another team, so the new lead owner is {o2}. Everything else stays the same. {filler} Acknowledge briefly.",
            f"Update 2 for {proj}: Security required changing the service port from {port1} to {port2}, and adding ${bud_add} to the approved budget. Acknowledge briefly.",
            f"Update 3 for {proj}: Keep the primary service as {s1} and audit ticket {code}, but migrate the deployment region from {r1} to {r2}. Note that {s2} is only a shadow monitor, NOT the primary service. {filler} Acknowledge briefly.",
            f"Quick interim check: what is the current deployment region and lead owner for {proj}? Reply concisely.",
            (
                f"Final state audit for {proj}. Return ONLY a raw JSON object (no markdown) with exact keys:\n"
                f'{"owner", "service", "region", "port", "budget_usd", "audit_ticket"} '
                f"(port and budget_usd as integers)."
            ),
        ]
        gold = {
            "owner": o2,
            "service": s1,
            "region": r2,
            "port": port2,
            "budget_usd": bud_final,
            "audit_ticket": code,
        }
        dialogues.append({"project": proj, "turns": turns, "gold": gold})
    return dialogues


# ==============================================================================
# 8A. Adversarial Repetitive Server-Log Prefix Poisoning
# 8B. Strict Nested JSON Schema Extraction
# ==============================================================================
def build_adversarial_log_poison(bbh_items, n=40):
    rng = random.Random(SEED + 8)
    chosen = rng.sample(bbh_items, min(n, len(bbh_items)))
    # ~400 tokens of highly repetitive real nginx/K8s health-check logs right at tokens 0..400
    log_block = "\n".join(
        f"2026-12-14T10:00:{sec:02d}Z INFO kube-probe healthz=OK status=200 latency_ms=1.2 node=worker-01 pod=api-gateway-7f9b8c-x2k9p"
        for sec in range(28)
    )
    return [{
        "subtask": it["subtask"],
        "target": it["target"],
        "prompt": (
            f"=== SYSTEM ACCESS LOG STREAM (IGNORE HEALTHCHECK NOISE) ===\n{log_block}\n"
            f"=== END LOG STREAM ===\n\n"
            f"Now solve the following reasoning problem step by step, and end with `Final Answer: <answer>`:\n\n{it['input']}"
        ),
    } for it in chosen]


def build_json_extraction(n=40):
    rng = random.Random(SEED + 9)
    svcs_pool = ["checkout", "inventory", "payments", "auth", "notifications", "search", "analytics", "billing"]
    items = []
    for i in range(n):
        inc_id = f"INC-{2026}{i+101:04d}"
        sev = rng.randint(1, 5)
        cost = round(rng.uniform(125.5, 9850.75), 2)
        resolved = rng.choice([True, False])
        svcs = sorted(rng.sample(svcs_pool, rng.randint(2, 4)))
        status_phrase = "has been fully resolved and closed" if resolved else "remains open and under active mitigation"
        report = (
            f"Incident Summary Memo #{i+1}\n"
            f"During the overnight maintenance window, monitoring flagged incident {inc_id} as a Severity-{sev} event. "
            f"Finance estimated the direct SLA credit and cloud overrun impact at ${cost:.2f} USD. "
            f"Post-mortem triage confirmed that the affected services were {', '.join(svcs[:-1])}, and {svcs[-1]}. "
            f"Unrelated maintenance on legacy-cron was skipped and was NOT affected. "
            f"As of 09:00 UTC, the incident {status_phrase}.\n\n"
            f"Extract the incident record as STRICT raw JSON ONLY (no markdown fences, no commentary) with exact keys:\n"
            f'- "incident_id" (string)\n'
            f'- "severity" (integer)\n'
            f'- "cost_usd" (number)\n'
            f'- "resolved" (boolean)\n'
            f'- "affected_services" (array of lowercase strings sorted alphabetically)'
        )
        items.append({
            "prompt": report,
            "gold": {
                "incident_id": inc_id,
                "severity": sev,
                "cost_usd": cost,
                "resolved": resolved,
                "affected_services": svcs,
            },
        })
    return items


def parse_json_strict(resp):
    raw = resp.strip()
    try:
        return True, json.loads(raw)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                return False, json.loads(m.group(0))
            except Exception:
                pass
    return False, None


def is_repetitive_garbage(text):
    if len(text) < 80:
        return False
    # Check if any 20-char substring repeats >= 5 times
    for step in range(0, min(len(text) - 20, 200), 10):
        sub = text[step:step + 20]
        if len(set(sub)) > 2 and text.count(sub) >= 5:
            return True
    return False


# ==============================================================================
# Runner
# ==============================================================================
def eval_config(mname, spec, cname, ctk, ctv, rd, bundle, skip_long=False):
    mpath = spec["path"]
    no_think = spec["no_think"]
    res = {}

    def run_retry(pbox, fn, ctx_len):
        for attempt in range(3):
            try:
                return fn()
            except Exception as e:
                print(f"    [WARN] retry {attempt+1}/3 after {e}", flush=True)
                stop_server(pbox[0], pbox[1])
                pbox[0], pbox[1] = start_server(mpath, ctk, ctv, rd, ctx_len, tag=f"{mname[:5]}_{cname}_r{attempt}")
        return ""

    # ---- Phase A: Standard & Serving/Adversarial Benchmarks (ctx=4096) ----
    proc, logf = start_server(mpath, ctk, ctv, rd, ctx_len=4096, tag=f"{mname[:5]}_{cname}_s")
    pbox = [proc, logf]
    try:
        # 1. IFEval
        t0 = time.time()
        p_ok, i_ok = [], []
        for ex in bundle["ifeval"]:
            out = run_retry(pbox, lambda ex=ex: chat_one(ex["prompt"], max_tokens=512, no_think=no_think), 4096)
            checks = [check_ifeval_instruction(out, iid, kw) for iid, kw in zip(ex["instruction_id_list"], ex["kwargs"])]
            i_ok.extend(1 if c else 0 for c in checks)
            p_ok.append(1 if all(checks) else 0)
        res["ifeval"] = {
            "prompt_correct": sum(p_ok), "prompt_total": len(p_ok),
            "prompt_acc_pct": round(100.0 * sum(p_ok) / max(1, len(p_ok)), 2),
            "prompt_ci95": wilson_ci95(sum(p_ok), len(p_ok)),
            "inst_correct": sum(i_ok), "inst_total": len(i_ok),
            "inst_acc_pct": round(100.0 * sum(i_ok) / max(1, len(i_ok)), 2),
            "ok": p_ok, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    1. IFEval ({len(p_ok)})       : prompt={sum(p_ok)}/{len(p_ok)} ({res['ifeval']['prompt_acc_pct']:.1f}%) | inst={sum(i_ok)}/{len(i_ok)} ({res['ifeval']['inst_acc_pct']:.1f}%) [{res['ifeval']['wall_s']}s]", flush=True)

        # 2. MBPP+ (official EvalPlus prompt format includes test_list[0] for return-type spec)
        t0 = time.time()
        mb_ok = []
        for ex in bundle["mbpp_plus"]:
            ex_test = ex["test_list"][0] if ex["test_list"] else ""
            msg = (
                f"{ex['prompt']}\n"
                f"Your code should pass this test:\n`{ex_test}`\n"
                f"Use the exact function signature: `def {ex['sig']}:`\n"
                f"Return ONLY valid Python code inside a ```python``` block."
            )
            out = run_retry(pbox, lambda msg=msg: chat_one(msg, max_tokens=384, no_think=no_think), 4096)
            code = extract_python_code(out)
            mb_ok.append(1 if run_mbpp_code(code, ex) else 0)
        res["mbpp_plus"] = {
            "correct": sum(mb_ok), "total": len(mb_ok),
            "acc_pct": round(100.0 * sum(mb_ok) / max(1, len(mb_ok)), 2),
            "ci95": wilson_ci95(sum(mb_ok), len(mb_ok)),
            "ok": mb_ok, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    2. MBPP+ ({len(mb_ok)})       : {sum(mb_ok)}/{len(mb_ok)} ({res['mbpp_plus']['acc_pct']:.1f}%) [{res['mbpp_plus']['wall_s']}s]", flush=True)

        # 3. BBH (6 subtasks)
        t0 = time.time()
        bbh_ok = []
        by_sub = {}
        for ex in bundle["bbh"]:
            msg = f"Solve this step by step concisely, and end with `Final Answer: <exact answer>`.\n\n{ex['input']}"
            out = run_retry(pbox, lambda msg=msg: chat_one(msg, max_tokens=384, no_think=no_think), 4096)
            ok = 1 if score_bbh(out, ex["target"], ex["subtask"]) else 0
            bbh_ok.append(ok)
            by_sub.setdefault(ex["subtask"], []).append(ok)
        res["bbh"] = {
            "correct": sum(bbh_ok), "total": len(bbh_ok),
            "acc_pct": round(100.0 * sum(bbh_ok) / max(1, len(bbh_ok)), 2),
            "ci95": wilson_ci95(sum(bbh_ok), len(bbh_ok)),
            "per_subtask_pct": {k: round(100.0 * sum(v) / len(v), 1) for k, v in by_sub.items()},
            "ok": bbh_ok, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    3. BBH ({len(bbh_ok)})         : {sum(bbh_ok)}/{len(bbh_ok)} ({res['bbh']['acc_pct']:.1f}%) [{res['bbh']['wall_s']}s]", flush=True)

        # 4. MMLU-Pro (answer-first or concise CoT with 384 tok budget so letter is never truncated)
        t0 = time.time()
        mp_ok = []
        for ex in bundle["mmlu_pro"]:
            msg = (
                f"Question ({ex['category']}):\n{ex['question']}\n\nOptions:\n{ex['options']}\n\n"
                f"Reason concisely in 2-4 sentences and end with `Answer: <LETTER>`."
            )
            out = run_retry(pbox, lambda msg=msg: chat_one(msg, max_tokens=384, no_think=no_think), 4096)
            m = re.findall(r"(?:Answer\s*[:\-]?\s*\**\s*\(?)([A-J])\b", out, re.IGNORECASE)
            pred = m[-1].upper() if m else ""
            if not pred:
                m2 = re.findall(r"\b([A-J])\b", out[-60:])
                pred = m2[-1].upper() if m2 else ""
            mp_ok.append(1 if pred == ex["gold"] else 0)
        res["mmlu_pro"] = {
            "correct": sum(mp_ok), "total": len(mp_ok),
            "acc_pct": round(100.0 * sum(mp_ok) / max(1, len(mp_ok)), 2),
            "ci95": wilson_ci95(sum(mp_ok), len(mp_ok)),
            "ok": mp_ok, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    4. MMLU-Pro ({len(mp_ok)})    : {sum(mp_ok)}/{len(mp_ok)} ({res['mmlu_pro']['acc_pct']:.1f}%) [{res['mmlu_pro']['wall_s']}s]", flush=True)

        # 5. MGSM Multilingual (zh/ja/de)
        t0 = time.time()
        mg_ok = []
        mg_lang = {}
        for ex in bundle["mgsm"]:
            msg = f"{ex['question']}\n\nSolve step by step and end with `#### <number>`."
            out = run_retry(pbox, lambda msg=msg: chat_one(msg, max_tokens=384, no_think=no_think), 4096)
            ok = 1 if extract_last_num(out) == ex["gold"] else 0
            mg_ok.append(ok)
            mg_lang.setdefault(ex["lang"], []).append(ok)
        res["mgsm"] = {
            "correct": sum(mg_ok), "total": len(mg_ok),
            "acc_pct": round(100.0 * sum(mg_ok) / max(1, len(mg_ok)), 2),
            "ci95": wilson_ci95(sum(mg_ok), len(mg_ok)),
            "per_lang_pct": {k: round(100.0 * sum(v) / len(v), 1) for k, v in mg_lang.items()},
            "ok": mg_ok, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    5. MGSM zh/ja/de ({len(mg_ok)}): {sum(mg_ok)}/{len(mg_ok)} ({res['mgsm']['acc_pct']:.1f}%) {res['mgsm']['per_lang_pct']} [{res['mgsm']['wall_s']}s]", flush=True)

        # 7A. Multi-Turn Chat with LIVE KV Cache Prefix Reuse (cache_prompt=True)
        t0 = time.time()
        mt_all_ok, mt_field_ok = [], []
        for dlg in bundle["multiturn"]:
            msgs = [{"role": "system", "content": "You are a precise project state tracker."}]
            last_out = ""
            for t_idx, utext in enumerate(dlg["turns"]):
                msgs.append({"role": "user", "content": utext})
                max_t = 160 if t_idx == len(dlg["turns"]) - 1 else 64
                out = run_retry(
                    pbox,
                    lambda msgs=list(msgs), max_t=max_t: chat_messages(
                        msgs, max_tokens=max_t, cache_prompt=True, no_think=no_think
                    ),
                    4096,
                )
                msgs.append({"role": "assistant", "content": out})
                last_out = out
            _, obj = parse_json_strict(last_out)
            g = dlg["gold"]
            if isinstance(obj, dict):
                f_hits = [
                    str(obj.get("owner", "")).strip().lower() == g["owner"].lower(),
                    str(obj.get("service", "")).strip().lower() == g["service"].lower(),
                    str(obj.get("region", "")).strip().lower() == g["region"].lower(),
                    str(obj.get("port", "")).strip() == str(g["port"]),
                    str(obj.get("budget_usd", "")).strip() == str(g["budget_usd"]),
                    str(obj.get("audit_ticket", "")).strip().upper() == g["audit_ticket"].upper(),
                ]
            else:
                f_hits = [False] * 6
            mt_field_ok.extend(1 if h else 0 for h in f_hits)
            mt_all_ok.append(1 if all(f_hits) else 0)
        res["multiturn_kv_reuse"] = {
            "exact_dialogues": sum(mt_all_ok), "total_dialogues": len(mt_all_ok),
            "exact_pct": round(100.0 * sum(mt_all_ok) / max(1, len(mt_all_ok)), 2),
            "field_correct": sum(mt_field_ok), "field_total": len(mt_field_ok),
            "field_acc_pct": round(100.0 * sum(mt_field_ok) / max(1, len(mt_field_ok)), 2),
            "ok": mt_all_ok, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    7A. MultiTurn KV-Reuse: exact={sum(mt_all_ok)}/{len(mt_all_ok)} ({res['multiturn_kv_reuse']['exact_pct']:.1f}%) | fields={sum(mt_field_ok)}/{len(mt_field_ok)} ({res['multiturn_kv_reuse']['field_acc_pct']:.1f}%) [{res['multiturn_kv_reuse']['wall_s']}s]", flush=True)

        # 7B. Non-Greedy Sampling (temp=0.6, top_p=0.95)
        t0 = time.time()
        ng_ok, ng_rep = [], 0
        for idx_s, ex in enumerate(bundle["nongreedy_bbh"]):
            msg = f"Solve this step by step concisely, and end with `Final Answer: <exact answer>`.\n\n{ex['input']}"
            out = run_retry(
                pbox,
                lambda msg=msg, s=SEED + idx_s: chat_one(
                    msg, max_tokens=384, temperature=0.6, top_p=0.95, seed=s, no_think=no_think
                ),
                4096,
            )
            if is_repetitive_garbage(out):
                ng_rep += 1
            ng_ok.append(1 if score_bbh(out, ex["target"], ex["subtask"]) else 0)
        res["nongreedy_sampling"] = {
            "correct": sum(ng_ok), "total": len(ng_ok),
            "acc_pct": round(100.0 * sum(ng_ok) / max(1, len(ng_ok)), 2),
            "repetition_loops": ng_rep,
            "ok": ng_ok, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    7B. Temp=0.6 Sampling : {sum(ng_ok)}/{len(ng_ok)} ({res['nongreedy_sampling']['acc_pct']:.1f}%) | rep_loops={ng_rep} [{res['nongreedy_sampling']['wall_s']}s]", flush=True)

        # 8A. Adversarial Repetitive Log Prefix Poisoning
        t0 = time.time()
        ap_ok = []
        for ex in bundle["adv_log_poison"]:
            out = run_retry(pbox, lambda ex=ex: chat_one(ex["prompt"], max_tokens=384, no_think=no_think), 4096)
            ap_ok.append(1 if score_bbh(out, ex["target"], ex["subtask"]) else 0)
        res["adv_log_poison"] = {
            "correct": sum(ap_ok), "total": len(ap_ok),
            "acc_pct": round(100.0 * sum(ap_ok) / max(1, len(ap_ok)), 2),
            "ci95": wilson_ci95(sum(ap_ok), len(ap_ok)),
            "ok": ap_ok, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    8A. Adv Log Poison    : {sum(ap_ok)}/{len(ap_ok)} ({res['adv_log_poison']['acc_pct']:.1f}%) [{res['adv_log_poison']['wall_s']}s]", flush=True)

        # 8B. Strict Nested JSON Schema Extraction
        t0 = time.time()
        js_strict, js_exact = [], []
        for ex in bundle["json_extract"]:
            out = run_retry(pbox, lambda ex=ex: chat_one(ex["prompt"], max_tokens=192, no_think=no_think), 4096)
            strict_ok, obj = parse_json_strict(out)
            js_strict.append(1 if strict_ok else 0)
            g = ex["gold"]
            exact = False
            if isinstance(obj, dict):
                try:
                    exact = (
                        str(obj.get("incident_id", "")).strip() == g["incident_id"]
                        and int(obj.get("severity", -1)) == g["severity"]
                        and abs(float(obj.get("cost_usd", -1.0)) - g["cost_usd"]) < 0.02
                        and isinstance(obj.get("resolved"), bool) and obj.get("resolved") is g["resolved"]
                        and isinstance(obj.get("affected_services"), list)
                        and sorted(str(s).strip().lower() for s in obj["affected_services"]) == g["affected_services"]
                    )
                except Exception:
                    exact = False
            js_exact.append(1 if exact else 0)
        res["json_structured"] = {
            "strict_json_valid": sum(js_strict), "exact_match": sum(js_exact), "total": len(js_exact),
            "strict_json_pct": round(100.0 * sum(js_strict) / max(1, len(js_strict)), 2),
            "exact_pct": round(100.0 * sum(js_exact) / max(1, len(js_exact)), 2),
            "ok": js_exact, "wall_s": round(time.time() - t0, 1),
        }
        print(f"    8B. Strict JSON ({len(js_exact)})   : valid={sum(js_strict)}/{len(js_strict)} ({res['json_structured']['strict_json_pct']:.1f}%) | all5={sum(js_exact)}/{len(js_exact)} ({res['json_structured']['exact_pct']:.1f}%) [{res['json_structured']['wall_s']}s]", flush=True)
    finally:
        stop_server(pbox[0], pbox[1])

    # ---- Phase B: Real Long-Context Comprehension (LongBench-v2 + HotpotQA-16K) ----
    if not skip_long:
        ctx_l = spec.get("f16_long_ctx", 16384) if ctk == "f16" else 24576
        proc, logf = start_server(mpath, ctk, ctv, rd, ctx_len=ctx_l, tag=f"{mname[:5]}_{cname}_l")
        pbox = [proc, logf]
        try:
            # 6A. LongBench-v2 (real 10K-19K comprehension)
            t0 = time.time()
            lb_ok = []
            lb_used = 0
            max_chars_allowed = int((ctx_l - 1200) * 3.4)
            for ex in bundle["longbench_v2"]:
                if ex["ctx_chars"] > max_chars_allowed:
                    continue
                lb_used += 1
                msg = (
                    f"Read the following document carefully and answer the multiple-choice question.\n\n"
                    f"=== DOCUMENT ===\n{ex['context']}\n=== END DOCUMENT ===\n\n"
                    f"Question: {ex['question']}\n\n{ex['choices']}\n\n"
                    f"Output `Answer: <A/B/C/D>` on the first line, followed by a brief 1-sentence justification."
                )
                out = run_retry(pbox, lambda msg=msg: chat_one(msg, max_tokens=128, no_think=no_think), ctx_l)
                m = re.findall(r"(?:Answer\s*[:\-]?\s*\**\s*\(?)([A-D])\b", out, re.IGNORECASE)
                pred = m[0].upper() if m else ""
                if not pred:
                    m2 = re.findall(r"\b([A-D])\b", out[:60] + " " + out[-40:])
                    pred = m2[-1].upper() if m2 else ""
                lb_ok.append(1 if pred == ex["gold"] else 0)
            res["longbench_v2"] = {
                "correct": sum(lb_ok), "total": lb_used, "ctx_len": ctx_l,
                "acc_pct": round(100.0 * sum(lb_ok) / max(1, lb_used), 2),
                "ci95": wilson_ci95(sum(lb_ok), lb_used),
                "ok": lb_ok, "wall_s": round(time.time() - t0, 1),
            }
            print(f"    6A. LongBench-v2 ({lb_used}) : {sum(lb_ok)}/{lb_used} ({res['longbench_v2']['acc_pct']:.1f}%) [ctx={ctx_l}, {res['longbench_v2']['wall_s']}s]", flush=True)

            # 6B. HotpotQA-16K (2-hop multi-document Wikipedia comprehension)
            t0 = time.time()
            hp_em, hp_f1s = [], []
            for ex in bundle["hotpotqa_16k"]:
                if ex["ctx_chars"] > max_chars_allowed:
                    continue
                msg = (
                    f"Read the Wikipedia documents below and answer the question using ONLY facts from the documents.\n\n"
                    f"{ex['haystack']}\n\n"
                    f"Question: {ex['question']}\n"
                    f"Reply with a short factual answer only, ending with `FINAL: <short answer>`."
                )
                out = run_retry(pbox, lambda msg=msg: chat_one(msg, max_tokens=96, no_think=no_think), ctx_l)
                m = re.findall(r"FINAL\s*[:\-]?\s*([^\n]+)", out, re.IGNORECASE)
                pred = m[-1].strip() if m else (out.strip().splitlines()[-1] if out.strip() else "")
                f1 = token_f1(pred, ex["gold"])
                em = 1 if (_norm_ans(pred) == _norm_ans(ex["gold"]) or _norm_ans(ex["gold"]) in _norm_ans(pred)) else 0
                hp_em.append(em)
                hp_f1s.append(f1)
            res["hotpotqa_16k"] = {
                "em_correct": sum(hp_em), "total": len(hp_em), "ctx_len": ctx_l,
                "em_pct": round(100.0 * sum(hp_em) / max(1, len(hp_em)), 2),
                "mean_f1_pct": round(100.0 * sum(hp_f1s) / max(1, len(hp_f1s)), 2),
                "ok": hp_em, "wall_s": round(time.time() - t0, 1),
            }
            print(f"    6B. HotpotQA-16K ({len(hp_em)}): EM={sum(hp_em)}/{len(hp_em)} ({res['hotpotqa_16k']['em_pct']:.1f}%) | F1={res['hotpotqa_16k']['mean_f1_pct']:.1f}% [{res['hotpotqa_16k']['wall_s']}s]", flush=True)
        finally:
            stop_server(pbox[0], pbox[1])

    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=[
        "Qwen3-Coder-30B-A3B-Q2_K_XL",
        "Qwen4-35B-A3B-UD-IQ2_XS",
        "Qwen2.5-Coder-14B-Q5_K_M",
    ])
    p.add_argument("--configs", nargs="*", default=[c[0] for c in CONFIGS])
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (tiny sample counts) to verify all 8 scorers")
    p.add_argument("--out", default=OUT_PATH)
    args = p.parse_args()

    print("Loading 8-pillar skeptical benchmark datasets...", flush=True)
    if args.smoke:
        bbh_all = load_bbh(per_sub=1)
        bundle = {
            "ifeval": load_ifeval(4),
            "mbpp_plus": load_mbpp_plus(4),
            "bbh": bbh_all,
            "mmlu_pro": load_mmlu_pro(4),
            "mgsm": load_mgsm(per_lang=1),
            "longbench_v2": load_longbench_v2(3, max_chars=52000),
            "hotpotqa_16k": load_hotpotqa_long(2, target_chars=44000),
            "multiturn": build_multiturn_dialogues(2),
            "nongreedy_bbh": bbh_all[:3],
            "adv_log_poison": build_adversarial_log_poison(bbh_all, 3),
            "json_extract": build_json_extraction(3),
        }
    else:
        bbh_all = load_bbh(per_sub=15)
        bundle = {
            "ifeval": load_ifeval(60),
            "mbpp_plus": load_mbpp_plus(80),
            "bbh": bbh_all,
            "mmlu_pro": load_mmlu_pro(100),
            "mgsm": load_mgsm(per_lang=15),
            "longbench_v2": load_longbench_v2(25, max_chars=74000),
            "hotpotqa_16k": load_hotpotqa_long(20, target_chars=52000),
            "multiturn": build_multiturn_dialogues(15),
            "nongreedy_bbh": bbh_all[:30],
            "adv_log_poison": build_adversarial_log_poison(bbh_all, 30),
            "json_extract": build_json_extraction(30),
        }
    print({k: len(v) for k, v in bundle.items()}, flush=True)

    if os.path.exists(args.out) and not args.smoke:
        out = json.load(open(args.out))
    else:
        out = {"binary": BIN_SERVER, "seed": SEED, "smoke": args.smoke, "models": {}}

    cfg_map = {c[0]: c for c in CONFIGS}
    for mname in args.models:
        spec = MODEL_SPECS[mname]
        out["models"].setdefault(mname, {})
        print(f"\n==================== SKEPTIC SUITE: {mname} ====================", flush=True)
        for cname in args.configs:
            _, ctk, ctv, rd = cfg_map[cname]
            if not args.smoke and cname in out["models"][mname] and "hotpotqa_16k" in out["models"][mname][cname]:
                print(f"  [SKIP DONE] {mname} | {cname}", flush=True)
                continue
            print(f"\n--- {mname} | {cname} (ctk={ctk}, ctv={ctv}, rd={rd}) ---", flush=True)
            res = eval_config(mname, spec, cname, ctk, ctv, rd, bundle)
            out["models"][mname][cname] = res
            if not args.smoke:
                with open(args.out, "w") as f:
                    json.dump(out, f, indent=2)

    print("\nALL SKEPTICAL SUITE RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
