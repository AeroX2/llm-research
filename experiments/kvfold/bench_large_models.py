#!/usr/bin/env python3
"""Comprehensive native PPL, speed, and VRAM benchmark across 8 large/diverse local hub models (including Qwen3.8-27B, Qwen3-Coder-30B-A3B, DeepSeek-R1-32B, Qwen2.5-Coder-14B)."""
import json
import os
import re
import subprocess
import time

PPL_BIN   = "/home/james/stochastic/build-ropedemod/bin/llama-perplexity"
BENCH_BIN = "/home/james/stochastic/build-ropedemod/bin/llama-bench"
COMP_BIN  = "/home/james/stochastic/build-ropedemod/bin/llama-completion"
WIKI      = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT       = "/home/james/stochastic/experiments/kvfold/results_large_models.json"

PPL_MODELS = [
    ("Qwen3.8-27B-Q3_K_M",        "/home/james/models/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/fe1e2a23d973adb629709749dc4f6756df66ef10/Qwen3.8-27B-Q3_K_M.gguf", 8, True),
    ("Qwen3-Coder-30B-A3B-Q2",    "/home/james/models/hub/models--unsloth--Qwen3-Coder-30B-A3B-Instruct-GGUF/snapshots/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf", 8, True),
    ("Qwen2.5-Coder-14B-Q5_K_M",  "/home/james/models/hub/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf", 8, True),
    ("Ministral-3-8B-Q8_0",       "/home/james/models/hub/models--unsloth--Ministral-3-8B-Instruct-2512-GGUF/snapshots/3731507ec3e867db16d620f73e14d689125758f4/Ministral-3-8B-Instruct-2512-Q8_0.gguf", 8, True),
    ("Llama-3.2-1B-BF16",         "/home/james/models/hub/models--unsloth--Llama-3.2-1B-Instruct-GGUF/snapshots/b69aef112e9f895e6f98d7ae0949f72ff09aa401/Llama-3.2-1B-Instruct-BF16.gguf", 8, True),
    ("DeepSeek-R1-32B-Q2_K",      "/home/james/models/hub/models--unsloth--DeepSeek-R1-Distill-Qwen-32B-GGUF/snapshots/1938d05cc893a60f37be1dc16e7465038f4fca63/DeepSeek-R1-Distill-Qwen-32B-Q2_K.gguf", 4, True),
    ("Qwen3.5-9B-Q8_0",           "/home/james/models/hub/models--unsloth--Qwen3.5-9B-MTP-GGUF/snapshots/9716a636ee4bddc3fed678220b7a33dd2a4160ae/Qwen3.5-9B-Q8_0.gguf", 4, False),
    ("Qwen-AgentWorld-35B-A3B",   "/home/james/models/hub/models--unsloth--Qwen-AgentWorld-35B-A3B-GGUF/snapshots/3a305abf5cfd119ee999dfe929c433746edd8d63/Qwen-AgentWorld-35B-A3B-UD-Q2_K_XL.gguf", 4, False),
]

SPEED_VRAM_MODELS = [
    ("Qwen3.8-27B-Q3_K_M",       "/home/james/models/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/fe1e2a23d973adb629709749dc4f6756df66ef10/Qwen3.8-27B-Q3_K_M.gguf", [0, 4096, 16384, 32768], [8192, 16384, 32768, 65536, 131072]),
    ("Qwen3-Coder-30B-A3B-Q2",   "/home/james/models/hub/models--unsloth--Qwen3-Coder-30B-A3B-Instruct-GGUF/snapshots/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf", [0, 4096, 16384, 32768], [8192, 16384, 32768, 65536, 131072]),
    ("Qwen2.5-Coder-14B-Q5_K_M", "/home/james/models/hub/models--unsloth--Qwen2.5-Coder-14B-Instruct-GGUF/snapshots/388f3f20271ef903bb2dbe7d8236158903e7edb3/Qwen2.5-Coder-14B-Instruct-Q5_K_M.gguf", [0, 4096, 16384, 32768], [8192, 16384, 32768, 65536]),
    ("DeepSeek-R1-32B-Q2_K",     "/home/james/models/hub/models--unsloth--DeepSeek-R1-Distill-Qwen-32B-GGUF/snapshots/1938d05cc893a60f37be1dc16e7465038f4fca63/DeepSeek-R1-Distill-Qwen-32B-Q2_K.gguf", [0, 4096, 16384], [8192, 16384, 32768, 65536]),
]

BPW = {"f16": 16.0, "q8_0": 8.5, "q4_0": 4.5, "kv3_0": 3.25, "kv2_0": 2.25}


def save(data):
    with open(OUT, "w") as f:
        json.dump(data, f, indent=2)


def run_ppl_one(model_path, kv, rd, chunks):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    t0 = time.time()
    cmd = [
        PPL_BIN, "-m", model_path, "-f", WIKI, "-ngl", "99", "-fa", "on",
        "-c", "2048", "--chunks", str(chunks), "-ctk", kv, "-ctv", kv,
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=900)
    wall = round(time.time() - t0, 2)
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", p.stdout + "\n" + p.stderr)
    if not m:
        return {"ok": False, "rc": p.returncode, "wall_s": wall, "err": (p.stderr or p.stdout)[-400:]}
    return {
        "ok": True,
        "ppl": float(m.group(1)),
        "se": float(m.group(2)),
        "bpw": BPW[kv],
        "wall_s": wall,
    }


def run_bench_one(model_path, kv, rd, depths):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    metrics = {}
    t0 = time.time()
    for d in depths:
        cmd = [
            BENCH_BIN, "-m", model_path, "-ngl", "99", "-fa", "1",
            "-ctk", kv, "-ctv", kv,
            "-p", "512", "-n", "64", "-d", str(d), "-r", "2", "-o", "json",
        ]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=600)
        if p.returncode != 0:
            metrics[f"pp512_d{d}"] = {"ok": False, "err": p.stderr[-200:]}
            metrics[f"tg64_d{d}"]  = {"ok": False, "err": p.stderr[-200:]}
            continue
        rows = json.loads(p.stdout)
        for row in rows:
            if row["n_prompt"] > 0:
                metrics[f"pp512_d{d}"] = {"ok": True, "avg_ts": round(row["avg_ts"], 2), "stddev_ts": round(row["stddev_ts"], 2)}
            elif row["n_gen"] > 0:
                metrics[f"tg64_d{d}"] = {"ok": True, "avg_ts": round(row["avg_ts"], 2), "stddev_ts": round(row["stddev_ts"], 2)}
    return {"metrics": metrics, "wall_s": round(time.time() - t0, 2)}


def probe_vram_one(model_path, kv, rd, ctx):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        COMP_BIN, "-m", model_path, "-ngl", "99", "-fa", "on", "-no-cnv",
        "-c", str(ctx), "-ctk", kv, "-ctv", kv, "-n", "1", "--verbose",
        "-p", "Hello world this is a capacity test prompt with enough tokens.",
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=180)
    m_kv = re.findall(r"llama_kv_cache:\s+ROCm0 KV buffer size\s*=\s*([0-9.]+)\s*MiB", p.stderr)
    m_rot = re.findall(r"init_rotation:\s+ROCm0 rotation buffer size\s*=\s*([0-9.]+)\s*MiB", p.stderr)
    m_dm = re.findall(r"init_rope_demod:\s+ROCm0 RoPE-Demod state buffer size\s*=\s*([0-9.]+)\s*MiB", p.stderr)
    kv_mib = float(m_kv[-1]) if m_kv else 0.0
    rot_mib = float(m_rot[-1]) if m_rot else 0.0
    demod_mib = float(m_dm[-1]) if m_dm else 0.0
    return {
        "ok": (p.returncode == 0),
        "kv_mib": kv_mib,
        "rot_mib": rot_mib,
        "demod_mib": demod_mib,
        "total_kv_subsystem_mib": round(kv_mib + rot_mib + demod_mib, 3),
        "rd_active": ("RoPE-Demod ACTIVE" in p.stderr),
    }


def main():
    data = {
        "hardware": "AMD Radeon VII (gfx906, 16 GiB HBM2)",
        "binary_ppl": PPL_BIN,
        "binary_bench": BENCH_BIN,
        "binary_mtime": os.path.getmtime(PPL_BIN),
        "ppl_c2048": {},
        "speed": {},
        "vram_capacity": {},
        "qwen38_64k_speed": {},
    }

    # 1. Speed & VRAM first (user specifically asked about Qwen3.8 speed + GPU fit!)
    print("=== PHASE 1: Real-Hardware Speed & Exact VRAM Capacity ===", flush=True)
    for name, path, depths, ctxs in SPEED_VRAM_MODELS:
        print(f"\n--- Speed/VRAM: {name} ---", flush=True)
        data["speed"][name] = {}
        speed_cfgs = [("f16", 0), ("q8_0", 0), ("q4_0", 0), ("q4_0", 1), ("kv3_0", 0), ("kv3_0", 1), ("kv2_0", 0), ("kv2_0", 1)]
        for kv, rd in speed_cfgs:
            key = f"{kv}_rd{rd}"
            res = run_bench_one(path, kv, rd, depths)
            data["speed"][name][key] = res
            tg_str = " | ".join(f"d{d}:{res['metrics'].get(f'tg64_d{d}', {}).get('avg_ts', 'OOM')}" for d in depths)
            print(f"  speed {key:10s}: {tg_str} ({res['wall_s']}s)", flush=True)
            save(data)

        data["vram_capacity"][name] = {}
        for ctx in ctxs:
            data["vram_capacity"][name][str(ctx)] = {}
            parts = []
            for kv, rd in [("f16", 0), ("q8_0", 0), ("q4_0", 1), ("kv3_0", 1), ("kv2_0", 1)]:
                key = f"{kv}_rd{rd}"
                r = probe_vram_one(path, kv, rd, ctx)
                data["vram_capacity"][name][str(ctx)][key] = r
                parts.append(f"{kv}:{'OK' if r['ok'] else 'OOM'}({r['kv_mib']:.0f}M)")
            print(f"  vram ctx={ctx:6d}: " + " | ".join(parts), flush=True)
            save(data)

    # Extra: Qwen3.8-27B 64K decode speed (where f16 OOMs!)
    print("\n--- Extra: Qwen3.8-27B @ 64K Decode Speed (where F16 OOMs) ---", flush=True)
    m_q38 = SPEED_VRAM_MODELS[0][1]
    for kv, rd in [("q8_0", 0), ("q4_0", 1), ("kv3_0", 1), ("kv2_0", 1)]:
        env = os.environ.copy()
        env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
        p = subprocess.run([BENCH_BIN, "-m", m_q38, "-ngl", "99", "-fa", "1",
                            "-ctk", kv, "-ctv", kv, "-p", "0", "-n", "32", "-d", "65536", "-r", "1", "-o", "json"],
                           env=env, capture_output=True, text=True, errors="replace", timeout=600)
        if p.returncode == 0:
            row = json.loads(p.stdout)[0]
            data["qwen38_64k_speed"][f"{kv}_rd{rd}"] = {"ok": True, "avg_ts": round(row["avg_ts"], 2)}
            print(f"  Qwen3.8-27B @64K {kv}_rd{rd}: {row['avg_ts']:.2f} t/s", flush=True)
        else:
            data["qwen38_64k_speed"][f"{kv}_rd{rd}"] = {"ok": False, "err": p.stderr[-200:]}
            print(f"  Qwen3.8-27B @64K {kv}_rd{rd}: FAIL", flush=True)
        save(data)

    # 2. Full WikiText-2 PPL across all 8 large/diverse models
    print("\n=== PHASE 2: WikiText-2 Perplexity (c=2048) Across 8 Large/Diverse Models ===", flush=True)
    for name, path, chunks, include_q8 in PPL_MODELS:
        print(f"\n--- PPL: {name} (c=2048, chunks={chunks}) ---", flush=True)
        data["ppl_c2048"][name] = {"chunks": chunks, "results": {}}
        cfgs = [("f16", 0), ("f16", 1)]
        if include_q8:
            cfgs += [("q8_0", 0)]
        cfgs += [("q4_0", 0), ("q4_0", 1), ("kv3_0", 0), ("kv3_0", 1), ("kv2_0", 0), ("kv2_0", 1)]
        base_ppl = None
        for kv, rd in cfgs:
            key = f"{kv}_rd{rd}"
            r = run_ppl_one(path, kv, rd, chunks)
            if r["ok"]:
                if key == "f16_rd0":
                    base_ppl = r["ppl"]
                if base_ppl:
                    r["delta_pct"] = round(100.0 * (r["ppl"] - base_ppl) / base_ppl, 3)
                print(f"  {key:10s}: PPL={r['ppl']:9.4f} +/- {r['se']:.4f} ({r.get('delta_pct', 0):+7.2f}%) [{r['wall_s']}s]", flush=True)
            else:
                print(f"  {key:10s}: FAILED rc={r['rc']}", flush=True)
            data["ppl_c2048"][name]["results"][key] = r
            save(data)

    print(f"\nALL DONE! Saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
