#!/usr/bin/env python3
"""
Step 3:
  Part A: Native 5-way component ablation on frozen binary:
          RD=0 vs BOS-only (MODE=1) vs K-demod-only no-BOS (MODE=2)
          vs Full no_vmu (default MODE=0, VMU=0) vs Full +v_mu (MODE=0, VMU=1)
          across Qwen2.5-1.5B, Qwen2.5-7B-Instruct, and Llama-3.1-8B-Instruct
          (q4_0, kv3_0, kv2_0, c=2048, chunks=8).
  Part B: Pristine unmodified upstream a07831a control (PPL c=2048 chunks=16 on
          Qwen2.5-1.5B/7B + llama-bench speed at d=16K,32K on Qwen2.5-7B & Llama-3.1-8B)
          built from a clean detached git worktree and cleaned up afterward.
"""
import json
import os
import re
import shutil
import subprocess
import time

from provenance import REPO_DIR, get_provenance, sha256_file

BIN_PPL = "/home/james/stochastic/build-ropedemod/bin/llama-perplexity"
WIKI = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH = "/home/james/stochastic/experiments/kvfold/results_native_ablation_and_pristine.json"

MODELS_ABL = [
    ("Qwen2.5-1.5B",          "/home/james/models/odsa_native_controls/qwen15b-Q4_K_M.gguf"),
    ("Qwen2.5-7B-Instruct",   "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf"),
    ("Llama-3.1-8B-Instruct", "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf"),
]

ABL_MODES = [
    ("rd0",           {"LLAMA_KV_ROPE_DEMOD": "0"}),
    ("bos_only",      {"LLAMA_KV_ROPE_DEMOD": "1", "LLAMA_KV_ROPE_DEMOD_MODE": "1", "LLAMA_KV_ROPE_DEMOD_VMU": "0"}),
    ("k_only_no_bos", {"LLAMA_KV_ROPE_DEMOD": "1", "LLAMA_KV_ROPE_DEMOD_MODE": "2", "LLAMA_KV_ROPE_DEMOD_VMU": "0"}),
    ("full_no_vmu",   {"LLAMA_KV_ROPE_DEMOD": "1", "LLAMA_KV_ROPE_DEMOD_MODE": "0", "LLAMA_KV_ROPE_DEMOD_VMU": "0"}),
    ("full_with_vmu", {"LLAMA_KV_ROPE_DEMOD": "1", "LLAMA_KV_ROPE_DEMOD_MODE": "0", "LLAMA_KV_ROPE_DEMOD_VMU": "1"}),
]


def run_ppl(bin_ppl, model_path, ctk, ctv, env_extra, ctx_len=2048, chunks=8):
    env = os.environ.copy()
    env.pop("LLAMA_KV_ROPE_DEMOD", None)
    env.pop("LLAMA_KV_ROPE_DEMOD_MODE", None)
    env.pop("LLAMA_KV_ROPE_DEMOD_VMU", None)
    env.update(env_extra)
    cmd = [
        bin_ppl, "-m", model_path, "-f", WIKI, "-ngl", "99", "-fa", "on",
        "-c", str(ctx_len), "--chunks", str(chunks), "-ctk", ctk, "-ctv", ctv,
    ]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    dt = time.time() - t0
    txt = p.stderr + "\n" + p.stdout
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if not m:
        return {"error": txt[-400:], "wall_s": round(dt, 2)}
    return {"ppl": float(m.group(1)), "se": float(m.group(2)), "wall_s": round(dt, 2)}


def run_bench(bin_bench, model_path, ctk, ctv, depths):
    cmd = [
        bin_bench, "-m", model_path, "-ngl", "99", "-fa", "1",
        "-ctk", ctk, "-ctv", ctv, "-p", "512", "-n", "64",
        "-d", ",".join(str(d) for d in depths), "-r", "2", "-o", "json",
    ]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    dt = time.time() - t0
    if p.returncode != 0:
        return {"error": p.stderr[-400:], "wall_s": round(dt, 2)}
    rows = json.loads(p.stdout)
    parsed = {}
    for r in rows:
        d = int(r["n_depth"])
        np_ = int(r["n_prompt"])
        ng_ = int(r["n_gen"])
        key = f"pp{np_}_d{d}" if np_ > 0 else f"tg{ng_}_d{d}"
        parsed[key] = {"avg_ts": round(float(r["avg_ts"]), 2), "stddev_ts": round(float(r["stddev_ts"]), 2)}
    return {"metrics": parsed, "wall_s": round(dt, 2)}


def main():
    out = {
        "provenance": get_provenance(BIN_PPL),
        "native_ablation": {},
        "pristine_a07831a": {},
    }

    print("=== PART A: Native 5-Way Component Ablation (c=2048, chunks=8) ===", flush=True)
    for mname, mpath in MODELS_ABL:
        print(f"\n--- {mname} ---", flush=True)
        f16 = run_ppl(BIN_PPL, mpath, "f16", "f16", {"LLAMA_KV_ROPE_DEMOD": "0"}, 2048, 8)
        base = f16["ppl"]
        out["native_ablation"][mname] = {"f16_rd0": f16, "quantizers": {}}
        print(f"  f16_rd0: {base:.4f} +/- {f16['se']:.4f}", flush=True)
        for qt in ["q4_0", "kv3_0", "kv2_0"]:
            out["native_ablation"][mname]["quantizers"][qt] = {}
            for aname, aenv in ABL_MODES:
                r = run_ppl(BIN_PPL, mpath, qt, qt, aenv, 2048, 8)
                if "ppl" in r:
                    r["delta_pct"] = round(100.0 * (r["ppl"] - base) / base, 3)
                out["native_ablation"][mname]["quantizers"][qt][aname] = r
                print(f"  {qt:5s} {aname:14s}: PPL={r.get('ppl','?'):10} ({r.get('delta_pct',0):+9.2f}%)", flush=True)
        with open(OUT_PATH, "w") as f:
            json.dump(out, f, indent=2)

    print("\n=== PART B: Pristine Unmodified Upstream a07831a Verification ===", flush=True)
    wt_dir = "/tmp/llama-pristine-a07831a"
    bld_dir = "/tmp/build-pristine-a07831a"
    try:
        subprocess.run(["git", "-C", REPO_DIR, "worktree", "remove", "--force", wt_dir], capture_output=True)
        shutil.rmtree(wt_dir, ignore_errors=True)
        shutil.rmtree(bld_dir, ignore_errors=True)
        subprocess.check_call(["git", "-C", REPO_DIR, "worktree", "add", "--detach", wt_dir, "HEAD"])
        # Confirm zero diff in worktree
        wt_status = subprocess.check_output(["git", "-C", wt_dir, "status", "--porcelain"], text=True).strip()
        wt_head = subprocess.check_output(["git", "-C", wt_dir, "rev-parse", "HEAD"], text=True).strip()
        assert wt_status == "", f"Worktree dirty: {wt_status}"

        # Mirror exact CMake configuration from build-ropedemod
        cfg_cmd = [
            "cmake", "-S", wt_dir, "-B", bld_dir, "-G", "Ninja",
            "-DGGML_HIP=ON", "-DAMDGPU_TARGETS=gfx906",
            "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF",
        ]
        subprocess.check_call(cfg_cmd)
        subprocess.check_call([
            "cmake", "--build", bld_dir, "--target", "llama-perplexity", "llama-bench",
            f"-j{os.cpu_count() or 8}",
        ])
        p_ppl = os.path.join(bld_dir, "bin", "llama-perplexity")
        p_bench = os.path.join(bld_dir, "bin", "llama-bench")
        out["pristine_a07831a"] = {
            "git_head": wt_head,
            "git_status_clean": True,
            "ppl_binary_sha256": sha256_file(p_ppl),
            "bench_binary_sha256": sha256_file(p_bench),
            "ppl_c2048_n16": {},
            "speed_d16k_32k": {},
        }
        for mname, mpath in MODELS_ABL[:2]:
            out["pristine_a07831a"]["ppl_c2048_n16"][mname] = {}
            for qt in ["f16", "q8_0", "q4_0"]:
                r = run_ppl(p_ppl, mpath, qt, qt, {}, 2048, 16)
                out["pristine_a07831a"]["ppl_c2048_n16"][mname][qt] = r
                print(f"  Pristine a07831a PPL {mname:20s} {qt:4s}: {r.get('ppl')} +/- {r.get('se')}", flush=True)
        for mname, mpath in MODELS_ABL[1:]:
            out["pristine_a07831a"]["speed_d16k_32k"][mname] = {}
            for qt in ["f16", "q8_0", "q4_0"]:
                r = run_bench(p_bench, mpath, qt, qt, [16384, 32768])
                out["pristine_a07831a"]["speed_d16k_32k"][mname][qt] = r
                m = r.get("metrics", {})
                print(f"  Pristine a07831a Speed {mname:20s} {qt:4s}: tg16K={m.get('tg64_d16384',{}).get('avg_ts')} tg32K={m.get('tg64_d32768',{}).get('avg_ts')}", flush=True)
    finally:
        subprocess.run(["git", "-C", REPO_DIR, "worktree", "remove", "--force", wt_dir], capture_output=True)
        shutil.rmtree(wt_dir, ignore_errors=True)
        shutil.rmtree(bld_dir, ignore_errors=True)

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
