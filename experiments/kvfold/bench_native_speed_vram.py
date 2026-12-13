#!/usr/bin/env python3
"""
Native llama.cpp ROCm (gfx906 Radeon VII 16 GiB) speed & exact VRAM benchmark
for RoPE-Demod + KV3_0 (3.25 bpw) / KV2_0 (2.25 bpw) vs F16 / Q8_0 / Q4_0 (PR #21038).
"""
import json
import os
import re
import subprocess
import time

from provenance import get_provenance

BIN_BENCH = "/home/james/stochastic/build-ropedemod/bin/llama-bench"
BIN_COMP  = "/home/james/stochastic/build-ropedemod/bin/llama-completion"

MODELS = {
    "Llama-3.1-8B-Q4_K_M": "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf",
    "Qwen2.5-7B-Q4_K_M":   "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf",
}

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

DEPTHS = [0, 4096, 16384, 32768]

def run_bench_one(model_path, ctk, ctv, rd, depths):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_BENCH,
        "-m", model_path,
        "-ngl", "99",
        "-fa", "1",
        "-ctk", ctk,
        "-ctv", ctv,
        "-p", "512",
        "-n", "64",
        "-d", ",".join(str(d) for d in depths),
        "-r", "2",
        "-o", "json",
    ]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    dt = time.time() - t0
    if p.returncode != 0:
        return {"error": p.stderr[-1000:], "returncode": p.returncode, "wall_s": dt}
    try:
        rows = json.loads(p.stdout)
    except Exception as e:
        return {"error": f"JSON parse error: {e}\nstdout={p.stdout[-500:]}", "wall_s": dt}
    parsed = {}
    for r in rows:
        d = int(r["n_depth"])
        np_ = int(r["n_prompt"])
        ng_ = int(r["n_gen"])
        key = f"pp{np_}_d{d}" if np_ > 0 else f"tg{ng_}_d{d}"
        parsed[key] = {
            "avg_ts": round(float(r["avg_ts"]), 2),
            "stddev_ts": round(float(r["stddev_ts"]), 2),
            "n_prompt": np_,
            "n_gen": ng_,
            "n_depth": d,
        }
    return {"metrics": parsed, "wall_s": round(dt, 2)}

def measure_vram_capacity(model_path, ctk, ctv, rd, ctx_len):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_COMP,
        "-v",
        "-m", model_path,
        "-ngl", "99",
        "-fa", "on",
        "-c", str(ctx_len),
        "-ctk", ctk,
        "-ctv", ctv,
        "--temp", "0",
        "-n", "4",
        "-no-cnv",
        "-p", "Explain how TCP three-way handshake works over unreliable IP networks in one sentence.",
    ]
    p = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
    txt = p.stderr + "\n" + p.stdout
    ok = (p.returncode == 0)
    kvs = [float(x) for x in re.findall(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", txt)]
    kv_mib = max(kvs) if kvs else None
    rd_mib = 0.0
    vals = [float(x) for x in re.findall(r"RoPE-Demod state buffer size\s*=\s*([0-9.]+)\s*MiB", txt)]
    if vals:
        rd_mib = max(vals)
    rot_mib = 0.0
    vals_r = [float(x) for x in re.findall(r"rotation buffer size\s*=\s*([0-9.]+)\s*MiB", txt)]
    if vals_r:
        rot_mib = max(vals_r)
    rd_active = ("RoPE-Demod state buffer size" in txt)
    return {
        "ok": ok,
        "kv_mib": kv_mib,
        "rot_mib": rot_mib,
        "demod_mib": rd_mib,
        "total_kv_subsystem_mib": round((kv_mib or 0.0) + rot_mib + rd_mib, 3) if kv_mib is not None else None,
        "rd_active": rd_active,
        "err_tail": None if ok else txt[-400:],
    }

def main():
    out = {
        "provenance": get_provenance(BIN_BENCH),
        "completion_provenance": get_provenance(BIN_COMP),
        "hardware": "AMD Radeon VII (gfx906, 16 GiB HBM2)",
        "binary": BIN_BENCH,
        "depths": DEPTHS,
        "speed": {},
        "vram_capacity": {},
    }

    for mname, mpath in MODELS.items():
        print(f"\n================ SPEED BENCH: {mname} ================", flush=True)
        out["speed"][mname] = {}
        for cname, ctk, ctv, rd in CONFIGS:
            d_list = DEPTHS
            print(f"  Running {cname} (ctk={ctk}, ctv={ctv}, rd={rd}, depths={d_list})...", flush=True)
            res = run_bench_one(mpath, ctk, ctv, rd, d_list)
            out["speed"][mname][cname] = res
            if "metrics" in res:
                m = res["metrics"]
                line = " | ".join(f"d={d}: tg={m.get(f'tg64_d{d}',{}).get('avg_ts','?')}" for d in d_list)
                pp0 = m.get("pp512_d0", {}).get("avg_ts", "?")
                pp16 = m.get("pp512_d16384", {}).get("avg_ts", "?")
                print(f"    pp512(d0)={pp0} pp512(16K)={pp16} | {line}", flush=True)
            else:
                print(f"    ERROR: {res.get('error','')[:200]}", flush=True)
            with open("/home/james/stochastic/experiments/kvfold/results_native_speed_vram.json", "w") as f:
                json.dump(out, f, indent=2)

    # Exact VRAM & max-context capacity sweep (16K, 32K, 64K, 131K) on Llama-3.1-8B & Qwen2.5-7B
    print("\n================ EXACT VRAM & MAX-CONTEXT CAPACITY ================", flush=True)
    for mname, mpath in MODELS.items():
        out["vram_capacity"][mname] = {}
        for ctx_len in [16384, 32768, 65536, 131072]:
            out["vram_capacity"][mname][str(ctx_len)] = {}
            for cname, ctk, ctv, rd in [
                ("f16_rd0",   "f16",   "f16",   0),
                ("q8_0_rd0",  "q8_0",  "q8_0",  0),
                ("q4_0_rd1",  "q4_0",  "q4_0",  1),
                ("kv3_0_rd1", "kv3_0", "kv3_0", 1),
                ("kv2_0_rd1", "kv2_0", "kv2_0", 1),
            ]:
                r = measure_vram_capacity(mpath, ctk, ctv, rd, ctx_len)
                out["vram_capacity"][mname][str(ctx_len)][cname] = r
                status = f"OK kv={r['kv_mib']} MiB (+rot={r['rot_mib']}, +rd={r['demod_mib']}, active={r['rd_active']})" if r["ok"] else "OOM/FAIL"
                print(f"  {mname} c={ctx_len:6d} {cname:10s}: {status}", flush=True)

    out_path = "/home/james/stochastic/experiments/kvfold/results_native_speed_vram.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)

if __name__ == "__main__":
    main()
