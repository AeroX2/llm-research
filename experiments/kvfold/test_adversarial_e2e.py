#!/usr/bin/env python3
"""
Comprehensive Adversarial, Operational, Component-Ablation, and KIVI-Baseline Verification Suite
for RoPE-Demod + KV3_0 / KV2_0.

Produces: /home/james/stochastic/experiments/kvfold/results_adversarial_audit.json

Parts:
  1. Native llama-server operational stress tests:
     - Multi-turn prefix caching (cache_prompt=True) + divergent branch (seq_rm suffix trim) + full reset
     - Multi-slot (-np 2) auto-disable safety
     - Partial GPU offload (-ngl 10) safety for q4_0 (ok) and kv2_0 (clean reject)
  2. Native llama-perplexity adversarial tests:
     - Chunked prefill (-ub 128) parity
     - YaRN RoPE scaling (--rope-scaling yarn --rope-scale 2) parity
     - Out-of-distribution prefix domain shift (Python code, JSON schema, and adversarial repeated "the " tokens
       in the first ~150 tokens, followed by WikiText-2!)
  3. PyTorch 10-way Component Ablation + KIVI Per-Channel K Baseline (strictly causal post-128 PPL, n=4, L=2048):
     - Isolates exact contribution of Token-0 BOS keep, V-mu centering, Post-RoPE K centering (RRC-KV),
       Pre-RoPE K helical carrier (with and without BOS keep / V-mu), and KIVI per-channel K + per-token V!
"""
import gc
import json
import math
import os
import re
import subprocess
import tempfile
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from probe_kvfold import MODEL_MAP, make_hadamard
from probe_sota_gap import quant_lloyd_vec
from probe_ropedemod_all import gpu_ce_loss, apply_rope_vec, inv_rope_seq
from bench_sota_scaling_fair import load_wiki_seqs, load_model_gpu, EXTRA_MODELS

BIN_DIR    = "/home/james/stochastic/build-ropedemod/bin"
BIN_SERVER = os.path.join(BIN_DIR, "llama-server")
BIN_PPL    = os.path.join(BIN_DIR, "llama-perplexity")
BIN_COMP   = os.path.join(BIN_DIR, "llama-completion")
WIKI_PATH  = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH   = "/home/james/stochastic/experiments/kvfold/results_adversarial_audit.json"

QWEN7B  = "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf"
LLAMA8B = "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf"
PORT    = 18895


def start_server(model_path, ctk, ctv, rd, ctx_len=4096, np=1):
    env = os.environ.copy()
    env["LLAMA_KV_ROPE_DEMOD"] = str(rd)
    cmd = [
        BIN_SERVER, "-m", model_path, "-ngl", "99", "-fa", "on",
        "-c", str(ctx_len), "-np", str(np), "-ctk", ctk, "-ctv", ctv,
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
    ]
    logf = open(f"/tmp/adv_srv_{ctk}_{rd}_np{np}.log", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 90:
        if proc.poll() is not None:
            logf.close()
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, logf
        except Exception:
            time.sleep(0.3)
    proc.kill()
    logf.close()
    raise RuntimeError("server health timeout")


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
    time.sleep(0.4)


def srv_complete(prompt, n_predict=32, cache_prompt=True):
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "cache_prompt": cache_prompt,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_part1_server_ops():
    print("\n================ PART 1: NATIVE LLAMA-SERVER OPERATIONAL STRESS TESTS ================", flush=True)
    res = {}

    # 1A: Multi-turn prefix caching (cache_prompt=True) + divergent branch + full reset on Qwen2.5-7B
    sys_prefix = (
        "<|im_start|>system\nYou are a precise computer architecture expert. "
        "Always answer concisely and accurately.<|im_end|>\n"
        "<|im_start|>user\nExplain why KV cache memory bandwidth bottlenecks LLM autoregressive decoding "
        "at long sequence lengths.<|im_end|>\n<|im_start|>assistant\n"
    )
    turn2_suffix = (
        "Memory bandwidth limits decoding because each token reads the entire KV cache.<|im_end|>\n"
        "<|im_start|>user\nIf FP16 KV cache uses 16 bits per value and KV3_0 uses 3.25 bits per value, "
        "what is the exact compression ratio (16 / 3.25) to two decimal places?<|im_end|>\n<|im_start|>assistant\n"
    )
    branch2_suffix = (
        "Memory bandwidth limits decoding because each token reads the entire KV cache.<|im_end|>\n"
        "<|im_start|>user\nWhat is 17 * 23? Reply with just the number.<|im_end|>\n<|im_start|>assistant\n"
    )
    unrelated = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nName the capital city of Japan in one word.<|im_end|>\n<|im_start|>assistant\n"
    )

    mt_out = {}
    for tag, ctk, rd in [("f16_rd0", "f16", 0), ("f16_rd1", "f16", 1), ("kv3_0_rd1", "kv3_0", 1), ("q4_0_rd1", "q4_0", 1)]:
        proc, logf = start_server(QWEN7B, ctk, ctk, rd, ctx_len=4096, np=1)
        try:
            r1 = srv_complete(sys_prefix, n_predict=24, cache_prompt=True)
            r2 = srv_complete(sys_prefix + turn2_suffix, n_predict=24, cache_prompt=True)
            r3 = srv_complete(sys_prefix + branch2_suffix, n_predict=16, cache_prompt=True)
            r4 = srv_complete(unrelated, n_predict=12, cache_prompt=True)
            mt_out[tag] = {
                "t1": r1["content"].strip(),
                "t2": r2["content"].strip(), "t2_cached": r2.get("tokens_cached", 0),
                "t3_branch": r3["content"].strip(), "t3_cached": r3.get("tokens_cached", 0),
                "t4_reset": r4["content"].strip(),
            }
            print(f"  multiturn {tag:10s}: t2_cached={r2.get('tokens_cached',0)} t3_cached={r3.get('tokens_cached',0)} | "
                  f"t2={r2['content'].strip()[:35]!r} | t3={r3['content'].strip()[:20]!r} | t4={r4['content'].strip()[:20]!r}", flush=True)
        finally:
            stop_server(proc, logf)
    mt_out["f16_all_turns_exact"] = (
        mt_out["f16_rd0"]["t1"] == mt_out["f16_rd1"]["t1"] and
        mt_out["f16_rd0"]["t2"] == mt_out["f16_rd1"]["t2"] and
        mt_out["f16_rd0"]["t3_branch"] == mt_out["f16_rd1"]["t3_branch"] and
        mt_out["f16_rd0"]["t4_reset"] == mt_out["f16_rd1"]["t4_reset"]
    )
    res["multiturn_prefix_cache"] = mt_out

    # 1B: Multi-slot -np 2 auto-disable safety
    proc, logf = start_server(QWEN7B, "f16", "f16", 1, ctx_len=4096, np=2)
    try:
        r_np2 = srv_complete(unrelated, n_predict=16, cache_prompt=False)
    finally:
        stop_server(proc, logf)
    with open("/tmp/adv_srv_f16_1_np2.log") as f:
        log_txt = f.read()
    res["multi_slot_np2_guard"] = {
        "rd_active": "RoPE-Demod ACTIVE" in log_txt,
        "output": r_np2["content"].strip(),
        "ok": ("RoPE-Demod ACTIVE" not in log_txt) and ("Tokyo" in r_np2["content"]),
    }
    print(f"  multi_slot -np 2 guard: ok={res['multi_slot_np2_guard']['ok']} out={r_np2['content'].strip()!r}", flush=True)

    # 1C: Partial GPU offload (-ngl 10): q4_0 RD=1 should succeed cleanly; kv2_0 should cleanly reject
    env1 = dict(os.environ, LLAMA_KV_ROPE_DEMOD="1")
    p_q4 = subprocess.run([
        BIN_COMP, "-m", QWEN7B, "-ngl", "10", "-fa", "on", "-no-cnv",
        "-c", "512", "-ctk", "q4_0", "-ctv", "q4_0", "-n", "12", "--temp", "0",
        "--no-display-prompt", "-p", "The capital of France is Paris. The capital of Japan is"
    ], env=env1, capture_output=True, text=True, errors="replace", timeout=120)
    p_kv2 = subprocess.run([
        BIN_COMP, "-m", QWEN7B, "-ngl", "10", "-fa", "on", "-no-cnv",
        "-c", "512", "-ctk", "kv2_0", "-ctv", "kv2_0", "-n", "4",
        "-p", "Hello world"
    ], env=env1, capture_output=True, text=True, errors="replace", timeout=120)
    res["partial_offload_ngl10"] = {
        "q4_0_rd1_rc": p_q4.returncode,
        "q4_0_rd1_out": p_q4.stdout.strip(),
        "kv2_0_rejected": p_kv2.returncode != 0,
        "kv2_0_err": [l for l in p_kv2.stderr.splitlines() if "KV2_0" in l or "error" in l.lower()][-2:],
    }
    print(f"  partial offload -ngl 10: q4_0 rc={p_q4.returncode} ({p_q4.stdout.strip()[:30]!r}) | kv2_0 rejected={p_kv2.returncode != 0}", flush=True)

    return res


def run_ppl(model_path, text_file, kv, rd, n_ctx=2048, chunks=8, extra=None):
    env = dict(os.environ, LLAMA_KV_ROPE_DEMOD=str(rd))
    cmd = [
        BIN_PPL, "-m", model_path, "-f", text_file, "-ngl", "99", "-fa", "on",
        "-c", str(n_ctx), "--chunks", str(chunks), "-ctk", kv, "-ctv", kv,
    ]
    if extra:
        cmd.extend(extra)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=600)
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", p.stdout + "\n" + p.stderr)
    if not m:
        return {"ok": False, "rc": p.returncode, "err": (p.stderr or p.stdout)[-300:]}
    return {"ok": True, "ppl": float(m.group(1)), "se": float(m.group(2))}


def run_part2_ppl_adversarial():
    print("\n================ PART 2: NATIVE PPL ADVERSARIAL TESTS (CHUNKED, YARN, OOD PREFIX) ================", flush=True)
    res = {}

    # 2A: Chunked prefill (-ub 128) parity on Qwen2.5-7B
    ub0 = run_ppl(QWEN7B, WIKI_PATH, "f16", 0, chunks=4, extra=["-ub", "128"])
    ub1 = run_ppl(QWEN7B, WIKI_PATH, "f16", 1, chunks=4, extra=["-ub", "128"])
    ub_kv3 = run_ppl(QWEN7B, WIKI_PATH, "kv3_0", 1, chunks=4, extra=["-ub", "128"])
    res["chunked_prefill_ub128"] = {
        "f16_rd0": ub0, "f16_rd1": ub1, "kv3_0_rd1": ub_kv3,
        "f16_delta_pct": round(100.0 * (ub1["ppl"] - ub0["ppl"]) / ub0["ppl"], 4),
    }
    print(f"  Chunked -ub 128: f16 rd0={ub0['ppl']:.4f} vs rd1={ub1['ppl']:.4f} ({res['chunked_prefill_ub128']['f16_delta_pct']:+.4f}%) | kv3_0_rd1={ub_kv3['ppl']:.4f}", flush=True)

    # 2B: YaRN RoPE scaling (--rope-scaling yarn --rope-scale 2) parity on Llama-3.1-8B & Qwen2.5-7B
    yarn_extra = ["--rope-scaling", "yarn", "--rope-scale", "2", "--yarn-orig-ctx", "4096"]
    y0 = run_ppl(QWEN7B, WIKI_PATH, "f16", 0, chunks=4, extra=yarn_extra)
    y1 = run_ppl(QWEN7B, WIKI_PATH, "f16", 1, chunks=4, extra=yarn_extra)
    y_kv3_0 = run_ppl(QWEN7B, WIKI_PATH, "kv3_0", 0, chunks=4, extra=yarn_extra)
    y_kv3_1 = run_ppl(QWEN7B, WIKI_PATH, "kv3_0", 1, chunks=4, extra=yarn_extra)
    res["yarn_rope_scaling"] = {
        "f16_rd0": y0, "f16_rd1": y1, "kv3_0_rd0": y_kv3_0, "kv3_0_rd1": y_kv3_1,
        "f16_delta_pct": round(100.0 * (y1["ppl"] - y0["ppl"]) / y0["ppl"], 4),
    }
    print(f"  YaRN scale=2: f16 rd0={y0['ppl']:.4f} vs rd1={y1['ppl']:.4f} ({res['yarn_rope_scaling']['f16_delta_pct']:+.4f}%) | kv3 rd0={y_kv3_0['ppl']:.2f} -> rd1={y_kv3_1['ppl']:.4f}", flush=True)

    # 2C: Out-of-Distribution Prefix Domain Shift!
    # Prepend ~160 tokens of Python code / JSON / adversarial repetitive tokens to EVERY 2048-token chunk?
    # Note: llama-perplexity evaluates chunks of size n_ctx=2048 and scores ONLY the second half [1024..2047] of each chunk!
    # So prepending an OOD prefix at the start of chunk 0 tests online estimation on tokens 1..127 of chunk 0
    # while scoring pure WikiText-2 tokens 1024..2047!
    # Let's construct a 4-chunk test file where EVERY 2048-token chunk starts with a ~180-token OOD prefix followed by WikiText-2!
    with open(WIKI_PATH) as f:
        wiki_text = f.read()

    prefixes = {
        "python_code": (
            "import math, sys, collections\n"
            "class SegmentTree:\n"
            "    def __init__(self, arr):\n"
            "        self.n = len(arr)\n"
            "        self.tree = [0] * (2 * self.n)\n"
            "        for i in range(self.n): self.tree[self.n + i] = arr[i]\n"
            "        for i in range(self.n - 1, 0, -1): self.tree[i] = self.tree[2*i] + self.tree[2*i+1]\n"
            "    def update(self, idx, val):\n"
            "        idx += self.n; self.tree[idx] = val\n"
            "        while idx > 1: idx //= 2; self.tree[idx] = self.tree[2*idx] + self.tree[2*idx+1]\n"
            "    def query(self, l, r):\n"
            "        res = 0; l += self.n; r += self.n\n"
            "        while l < r:\n"
            "            if l & 1: res += self.tree[l]; l += 1\n"
            "            if r & 1: r -= 1; res += self.tree[r]\n"
            "            l //= 2; r //= 2\n"
            "        return res\n\n"
        ),
        "json_schema": (
            '{"schema_version": "2.4.1", "endpoints": [{"id": "ep_001", "method": "POST", '
            '"path": "/v1/chat/completions", "rate_limit_rpm": 600, "timeout_ms": 30000, '
            '"auth": {"type": "bearer", "scopes": ["read", "write", "admin"]}, '
            '"headers": {"Content-Type": "application/json", "X-Request-ID": "uuid-v4"}}, '
            '{"id": "ep_002", "method": "GET", "path": "/v1/models", "rate_limit_rpm": 1200, '
            '"retry_policy": {"max_attempts": 3, "backoff_ms": [100, 500, 2000]}}]}\n\n'
        ),
        "repeated_the_adversarial": ("the " * 180) + "\n\n",
    }

    ood_res = {}
    for mname, mpath in [("Qwen2.5-7B", QWEN7B), ("Llama-3.1-8B", LLAMA8B)]:
        ood_res[mname] = {}
        for pkey, ptxt in prefixes.items():
            # Build 4 chunks: each chunk starts with ptxt + ~8500 chars (~2100 tokens) of distinct WikiText-2
            # Actually llama-perplexity tokenizes the whole file then slices by n_ctx=2048; put ptxt at byte 0
            # and run chunks=1 (scoring tokens 1024..2047 of chunk 0, which are 100% pure WikiText-2!).
            # Even better: run 4 separate slices (offset 0, 10000, 20000, 30000) with chunks=1 and average log-PPL?
            # Or run chunks=1 on a single clean slice + verify chunks=4 with chunk-0 poisoned.
            # Let's run 3 independent slices (chunks=1 each) and compute exact geometric mean PPL!
            cfgs = [("f16", 0), ("q4_0", 0), ("q4_0", 1), ("kv3_0", 0), ("kv3_0", 1), ("kv2_0", 0), ("kv2_0", 1)]
            ood_res[mname][pkey] = {}
            slice_files = []
            for si in range(3):
                off = si * 16000
                tf = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
                tf.write(ptxt + wiki_text[off : off + 15500])
                tf.close()
                slice_files.append(tf.name)
            try:
                base_ppl = None
                for kv, rd in cfgs:
                    ckey = f"{kv}_rd{rd}"
                    log_sum = 0.0
                    ppls = []
                    ok_all = True
                    last_err = ""
                    for sf in slice_files:
                        r = run_ppl(mpath, sf, kv, rd, n_ctx=2048, chunks=1)
                        if not r["ok"]:
                            ok_all = False
                            last_err = r.get("err", "")
                            break
                        ppls.append(r["ppl"])
                        log_sum += math.log(r["ppl"])
                    if ok_all:
                        gm = math.exp(log_sum / len(ppls))
                        if ckey == "f16_rd0":
                            base_ppl = gm
                        dp = round(100.0 * (gm - base_ppl) / base_ppl, 2) if base_ppl else 0.0
                        ood_res[mname][pkey][ckey] = {"ppl_geomean_3x1k": round(gm, 4), "delta_pct": dp, "per_slice": [round(x, 3) for x in ppls]}
                    else:
                        ood_res[mname][pkey][ckey] = {"ok": False, "err": last_err}
                        print(f"    [WARN] {mname} {pkey} {ckey} failed: {last_err[-120:]}", flush=True)
                d = ood_res[mname][pkey]
                g = lambda k: d[k].get("ppl_geomean_3x1k", float("nan"))
                print(f"  OOD [{mname:12s} | {pkey:24s}]: f16={g('f16_rd0'):.3f} | "
                      f"q4(rd0={g('q4_0_rd0'):.2f}, rd1={g('q4_0_rd1'):.3f}) | "
                      f"kv3(rd0={g('kv3_0_rd0'):.2f}, rd1={g('kv3_0_rd1'):.3f}) | "
                      f"kv2(rd0={g('kv2_0_rd0'):.2f}, rd1={g('kv2_0_rd1'):.3f})", flush=True)
            finally:
                for sf in slice_files:
                    os.unlink(sf)
    res["ood_prefix_domain_shift"] = ood_res
    return res


def quant_asym_group(x: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Asymmetric uniform quantization along the last dimension in groups of group_size (KIVI core quantizer)."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, group_size)
    xmin = xf.amin(dim=-1, keepdim=True)
    xmax = xf.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = ((xmax - xmin) / qmax).clamp(min=1e-8)
    q = torch.clamp(torch.round((xf - xmin) / scale), 0.0, qmax)
    dq = q * scale + xmin
    return dq.reshape(orig_shape).to(x.dtype)


def quant_kivi_perchannel_k(k_slice: torch.Tensor, bits: int, group_size: int = 64, residual_len: int = 0) -> torch.Tensor:
    """
    KIVI (Liu et al., ICML 2024): Per-channel asymmetric quantization of K along the token/sequence dimension
    in groups of group_size=64, optionally preserving the last `residual_len` tokens in FP16.
    k_slice: (n_kv, T, d)
    """
    n_kv, T, d = k_slice.shape
    out = k_slice.clone()
    T_q = max(0, T - residual_len)
    n_full = (T_q // group_size) * group_size
    if n_full > 0:
        # Transpose to (n_kv, d, n_full) so quantization groups along token axis!
        kt = out[:, :n_full, :].transpose(1, 2).contiguous()
        kq = quant_asym_group(kt, bits, group_size=group_size).transpose(1, 2)
        out[:, :n_full, :] = kq
    # Remaining tail (< group_size) stays FP16 (just like KIVI's streaming residual buffer!)
    return out


@torch.no_grad()
def eval_ablation_mode(model, val_seqs, mode: str, bits: int, group_size: int = 64, online_prefix: int = 128):
    d = model.config.hidden_size // model.config.num_attention_heads
    L = len(model.model.layers)
    H_list = [make_hadamard(d, seed=1000 + l, device="cuda") for l in range(L)]

    rot_cache = {}
    def get_rot(T, device, dtype):
        if T not in rot_cache:
            pos = torch.arange(T, device=device).unsqueeze(0)
            cos, sin = model.model.rotary_emb(torch.zeros(1, T, d, device=device, dtype=dtype), pos)
            rot_cache[T] = (cos[0].float(), sin[0].float())
        return rot_cache[T]

    orig_update = DynamicCache.update

    def q_rht_lloyd(x, li):
        H = H_list[li]
        xr = torch.matmul(x.float(), H.t())
        xq = quant_lloyd_vec(xr, bits, group_size=group_size)
        return torch.matmul(xq.float(), H).to(x.dtype)

    def patched_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        prev_len = self.get_seq_length(layer_idx)
        k_out, v_out = orig_update(self, key_states, value_states, layer_idx, cache_kwargs)
        if mode == "fp16":
            return k_out, v_out
        T = k_out.shape[2]
        if T <= 1:
            return k_out, v_out

        keep_bos = mode not in ("no_bos_rht_lloyd", "k_carrier_only_no_bos", "k_carrier_plus_vmu_no_bos")
        start_q = max(1 if keep_bos else 0, prev_len)
        if start_q >= T:
            return k_out, v_out

        if not hasattr(self, "_ab_means"):
            self._ab_means = {}
        if layer_idx not in self._ab_means:
            p_end = min(T, online_prefix)
            km_post = k_out[0, :, 1:p_end, :].float().mean(dim=1, keepdim=True)
            cos, sin = get_rot(p_end, k_out.device, k_out.dtype)
            k_pre_p = inv_rope_seq(k_out[0, :, :p_end, :].float(), cos, sin)
            km_pre = k_pre_p[:, 1:p_end, :].mean(dim=1)
            vm = v_out[0, :, 1:p_end, :].float().mean(dim=1, keepdim=True)
            self._ab_means[layer_idx] = (km_post, km_pre, vm)

        km_post, km_pre, vm = self._ab_means[layer_idx]
        k_sl = k_out[0, :, start_q:T, :]
        v_sl = v_out[0, :, start_q:T, :]

        if mode in ("no_bos_rht_lloyd", "bos_only_rht_lloyd"):
            kq = q_rht_lloyd(k_sl, layer_idx)
            vq = q_rht_lloyd(v_sl, layer_idx)
        elif mode == "bos_plus_vmu":
            kq = q_rht_lloyd(k_sl, layer_idx)
            vq = (q_rht_lloyd(v_sl.float() - vm, layer_idx).float() + vm).to(v_out.dtype)
        elif mode == "rrc_kv_g64":
            kq = (q_rht_lloyd(k_sl.float() - km_post, layer_idx).float() + km_post).to(k_out.dtype)
            vq = (q_rht_lloyd(v_sl.float() - vm, layer_idx).float() + vm).to(v_out.dtype)
        elif mode in ("k_carrier_only_no_bos", "k_carrier_plus_bos_no_vmu"):
            cos, sin = get_rot(T, k_out.device, k_out.dtype)
            car = apply_rope_vec(km_pre, cos[start_q:T], sin[start_q:T])
            kq = (q_rht_lloyd(k_sl.float() - car, layer_idx).float() + car).to(k_out.dtype)
            vq = q_rht_lloyd(v_sl, layer_idx)
        elif mode in ("k_carrier_plus_vmu_no_bos", "full_ropedemod"):
            cos, sin = get_rot(T, k_out.device, k_out.dtype)
            car = apply_rope_vec(km_pre, cos[start_q:T], sin[start_q:T])
            kq = (q_rht_lloyd(k_sl.float() - car, layer_idx).float() + car).to(k_out.dtype)
            vq = (q_rht_lloyd(v_sl.float() - vm, layer_idx).float() + vm).to(v_out.dtype)
        elif mode == "kivi_perchannel_g64":
            # KIVI per-channel K (group=64 along tokens) + per-token V (group=64 along channels), residual=0 (matched bpw)
            kq = quant_kivi_perchannel_k(k_sl, bits, group_size=group_size, residual_len=0)
            vq = quant_asym_group(v_sl, bits, group_size=group_size)
        elif mode == "kivi_perchannel_R128":
            # KIVI with last 128 tokens kept in FP16 (higher effective bpw!)
            kq = quant_kivi_perchannel_k(k_sl, bits, group_size=group_size, residual_len=128)
            vq = v_sl.clone()
            if v_sl.shape[1] > 128:
                vq[:, :-128, :] = quant_asym_group(v_sl[:, :-128, :], bits, group_size=group_size)
        else:
            raise ValueError(mode)

        k_out[0, :, start_q:T, :] = kq
        v_out[0, :, start_q:T, :] = vq
        return k_out, v_out

    DynamicCache.update = patched_update
    post_nll, post_tok = 0.0, 0
    full_nll, full_tok = 0.0, 0
    lm_w = model.lm_head.weight.detach().cpu()
    try:
        for seq in val_seqs:
            inp = seq[:, :-1].cuda()
            tgt = seq[0, 1:].cuda()
            cache = DynamicCache()
            out = model.model(input_ids=inp, past_key_values=cache, use_cache=True)
            hid = out.last_hidden_state[0]
            full_nll += gpu_ce_loss(hid, tgt, lm_w)
            full_tok += tgt.numel()
            post_nll += gpu_ce_loss(hid[online_prefix:], tgt[online_prefix:], lm_w)
            post_tok += tgt[online_prefix:].numel()
            del hid, out, cache, inp, tgt
            torch.cuda.empty_cache()
    finally:
        DynamicCache.update = orig_update
    return math.exp(full_nll / full_tok), math.exp(post_nll / post_tok)


def run_part3_ablation_and_kivi():
    print("\n================ PART 3: 10-WAY COMPONENT ABLATION + KIVI PER-CHANNEL BASELINE ================", flush=True)
    ablation_modes = [
        "no_bos_rht_lloyd",
        "bos_only_rht_lloyd",
        "bos_plus_vmu",
        "rrc_kv_g64",
        "k_carrier_only_no_bos",
        "k_carrier_plus_bos_no_vmu",
        "k_carrier_plus_vmu_no_bos",
        "full_ropedemod",
        "kivi_perchannel_g64",
        "kivi_perchannel_R128",
    ]
    models = [
        ("qwen25_1.5b", MODEL_MAP["qwen25_1.5b"][0], False),
        ("llama31_8b",  MODEL_MAP["llama31_8b"][0],  True),
        ("mistral_7b",  MODEL_MAP["mistral_7b"][0],  True),
        ("smollm2_1.7b", EXTRA_MODELS["smollm2-1.7b"], False),
    ]
    out = {}
    for mkey, mid, is_large in models:
        print(f"\n--- Ablation + KIVI: {mkey} (L=2048, n=4, strictly causal post-128) ---", flush=True)
        model, tok = load_model_gpu(mid, large=is_large)
        seqs, has_bos = load_wiki_seqs(tok, 2048, 4)
        fp_full, fp_post = eval_ablation_mode(model, seqs, "fp16", 16)
        out[mkey] = {"fp16_full": round(fp_full, 4), "fp16_post128": round(fp_post, 4), "has_bos": has_bos}
        print(f"  FP16: full={fp_full:.4f} | post128={fp_post:.4f}", flush=True)
        for bits in [2, 3]:
            out[mkey][f"{bits}b"] = {}
            print(f"  [{bits}-bit]", flush=True)
            for mode in ablation_modes:
                pf, pp = eval_ablation_mode(model, seqs, mode, bits, group_size=64, online_prefix=128)
                dp = 100.0 * (pp - fp_post) / fp_post
                out[mkey][f"{bits}b"][mode] = {
                    "ppl_full": round(pf, 4),
                    "ppl_post128": round(pp, 4),
                    "delta_post128_pct": round(dp, 2),
                }
                print(f"    {mode:28s}: post128={pp:10.4f} ({dp:+8.2f}%) | full={pf:10.4f}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    out = {
        "hardware": "AMD Radeon VII (gfx906, 16 GiB HBM2)",
        "binary_mtime": os.path.getmtime(BIN_PPL),
    }
    out["part1_server_ops"] = run_part1_server_ops()
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    out["part2_ppl_adversarial"] = run_part2_ppl_adversarial()
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    out["part3_ablation_and_kivi"] = run_part3_ablation_and_kivi()
    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL ADVERSARIAL & ABLATION AUDITS COMPLETE in {out['wall_s']}s! Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
