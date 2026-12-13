#!/usr/bin/env python3
"""Probe all local GGUF models in /home/james/models/hub for RoPE-Demod compatibility and exact F16 parity."""
import glob
import json
import os
import re
import subprocess
import time

BIN = "/home/james/stochastic/build-ropedemod/bin/llama-completion"
PROMPT = (
    "In computer architecture, memory bandwidth often limits large language model "
    "decoding performance at long sequence lengths because every generated token must "
    "read the entire key-value cache from high-bandwidth memory. Explain why:"
)

def run_once(model_path, ctk, ctv, rd, n_ctx=2048, n_predict=24, timeout=180):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN, "-m", model_path, "-ngl", "99", "-fa", "on", "-no-cnv",
        "-c", str(n_ctx), "-ctk", ctk, "-ctv", ctv,
        "-n", str(n_predict), "--temp", "0", "--seed", "42",
        "--no-display-prompt", "-p", PROMPT,
    ]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        elapsed = round(time.time() - t0, 2)
        return p.returncode, p.stdout.strip(), p.stderr, elapsed
    except subprocess.TimeoutExpired:
        return -9, "", "TIMEOUT", round(time.time() - t0, 2)

def parse_arch(stderr):
    info = {}
    for pat, key in [
        (r"general\.architecture\s*=\s*(\S+)", "arch"),
        (r"print_info:\s+arch\s*=\s*(\S+)", "arch"),
        (r"print_info:\s+n_layer\s*=\s*(\d+)", "n_layer"),
        (r"print_info:\s+n_head_kv\s*=\s*([^\n]+)", "n_head_kv"),
        (r"print_info:\s+n_embd_head_k\s*=\s*(\d+)", "head_k"),
        (r"print_info:\s+n_embd_head_v\s*=\s*(\d+)", "head_v"),
        (r"print_info:\s+n_rot\s*=\s*(\d+)", "n_rot"),
        (r"print_info:\s+rope type\s*=\s*([^\n]+)", "rope_type"),
        (r"print_info:\s+n_swa\s*=\s*(\d+)", "n_swa"),
        (r"RoPE-Demod[^,\n]*", "rd_log"),
    ]:
        m = re.search(pat, stderr)
        if m:
            info[key] = m.group(1).strip() if m.lastindex else m.group(0).strip()
    info["demod_alloc"] = ("demod" in stderr.lower() and "rope-demod" in stderr.lower()) or bool(re.search(r"demod_state|ROPE_DEMOD|demod buffer", stderr, re.I))
    # Also check llama_kv_cache demod allocation line
    m_mem = re.search(r"demod[^\n]*MiB|RoPE-Demod[^\n]*", stderr, re.I)
    if m_mem:
        info["demod_mem_line"] = m_mem.group(0).strip()
    return info

def main():
    ggufs = sorted(glob.glob("/home/james/models/hub/**/*.gguf", recursive=True))
    ggufs = [
        g for g in ggufs
        if not any(x in os.path.basename(g).lower() for x in ["mmproj", "mtp-", "flux", "wan2.2", "umt5"])
    ]
    # Deduplicate same-size gpt-oss or keep all
    results = []
    for g in ggufs:
        name = os.path.basename(g)
        sz_gib = round(os.path.getsize(g) / (1024**3), 2)
        print(f"\n=== [{sz_gib} GiB] {name} ===", flush=True)
        rc0, out0, err0, t0 = run_once(g, "f16", "f16", 0)
        arch = parse_arch(err0)
        print(f"  f16 rd0: rc={rc0} ({t0}s) arch={arch.get('arch')} L={arch.get('n_layer')} Dk={arch.get('head_k')} rot={arch.get('n_rot')} swa={arch.get('n_swa')}", flush=True)
        if rc0 != 0:
            tail = err0.strip().splitlines()[-4:] if err0 else []
            print(f"  FAILED load: {tail}", flush=True)
            results.append({"name": name, "path": g, "size_gib": sz_gib, "load_ok": False, "err_tail": tail, "arch": arch})
            continue
        rc1, out1, err1, t1 = run_once(g, "f16", "f16", 1)
        arch1 = parse_arch(err1)
        f16_match = (rc1 == 0 and out0 == out1)
        print(f"  f16 rd1: rc={rc1} ({t1}s) match={f16_match} demod_line={arch1.get('demod_mem_line')}", flush=True)
        if not f16_match:
            print(f"    DIFF! rd0={out0[:100]!r}", flush=True)
            print(f"    DIFF! rd1={out1[:100]!r}", flush=True)
            if rc1 != 0:
                print(f"    ERR: {err1.strip().splitlines()[-4:]}", flush=True)
        rcq1, outq1, errq1, tq1 = run_once(g, "q4_0", "q4_0", 1)
        archq1 = parse_arch(errq1)
        print(f"  q4_0 rd1: rc={rcq1} ({tq1}s) demod_line={archq1.get('demod_mem_line')} out={outq1[:80]!r}", flush=True)
        if rcq1 != 0:
            print(f"    ERR: {errq1.strip().splitlines()[-4:]}", flush=True)
        results.append({
            "name": name, "path": g, "size_gib": sz_gib, "load_ok": True,
            "arch": arch, "f16_rd1_rc": rc1, "f16_exact_match": f16_match,
            "f16_rd0_out": out0, "f16_rd1_out": out1,
            "q4_0_rd1_rc": rcq1, "q4_0_rd1_out": outq1,
            "demod_mem_line": arch1.get("demod_mem_line") or archq1.get("demod_mem_line"),
        })

    out_path = "/home/james/stochastic/experiments/kvfold/probe_hub_models.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved probe results to {out_path}", flush=True)

if __name__ == "__main__":
    main()
