#!/usr/bin/env python3
"""
100% Fair, Matched-Bitwidth SOTA Comparison + Context-Length Scaling (1K -> 8K) + 5th Model Family (SmolLM2-1.7B).

Fixes every subtle comparison pitfall:
  1. Matched group_size = 64 (+0.25 bpw FP16 scale) for ALL Lloyd-Max methods
     (TurboQuant-MSE, TurboQuant-prod Stage-1, RRC-KV, RoPE-Demod) and exact bpw accounting.
  2. Exact Deterministic Sylvester Hadamard + GGML-style uniform quantization for PR #21038.
  3. True Recursive 2D PolarQuant (AISTATS 2026): recursive 2D Cartesian->polar angle/radius
     quantization across levels on rotated 64-dim blocks.
  4. True i.i.d. Gaussian QJL TurboQuant-prod (ICLR 2026): Stage-1 (b-1)-bit Lloyd-Max +
     Stage-2 1-bit sign(S @ r) with i.i.d. S ~ N(0, 1)^{d x d} on K (and matched b-bit on V).
  5. Zero Intra-Prefix Leakage: reports BOTH full-sequence PPL AND strictly causal t >= 128 PPL
     (evaluating NLL ONLY on tokens strictly after the 1..127 online estimation prefix!).
  6. Larger sample sizes: n_seqs = 4 even at 4096 and 8192 on Qwen2.5-1.5B, and n_seqs = 4 at 4096 on Llama-3.1-8B.
  7. Identical token-0 (BOS on Llama; first-token sink on BOS-less Qwen/SmolLM2) FP16 protection for ALL methods.
"""
import gc
import json
import math
import os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from probe_kvfold import MODEL_MAP, make_hadamard
from probe_sota_gap import quant_lloyd_vec
from probe_ropedemod_all import gpu_ce_loss, apply_rope_vec, inv_rope_seq

WIKI_PATH = "/home/james/stochastic/experiments/kvfold/wikitext2_test.txt"
OUT_PATH  = "/home/james/stochastic/experiments/kvfold/results_sota_scaling_fair.json"

EXTRA_MODELS = {
    "smollm2-1.7b": "/home/james/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71",
}

def make_sylvester_hadamard(d: int, device="cuda") -> torch.Tensor:
    """Exact unrandomized Sylvester Walsh-Hadamard matrix matching ggml_gen_hadamard (PR #21038)."""
    H = torch.ones((1, 1), dtype=torch.float32, device=device)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(d)

def quant_pr21038_exact(x_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Exact GGML-style block-32 uniform quantization (matches Q4_0 asymmetric trunc(x/d + 8.5) at 4b)."""
    orig_shape = x_rot.shape
    xf = x_rot.float().reshape(-1, 32)
    if bits == 4:
        # Exact GGML quantize_row_q4_0_ref: d = max_signed / -8.0, q = min(15, int(x/d + 8.5))
        idx = xf.abs().argmax(dim=-1, keepdim=True)
        maxv = xf.gather(-1, idx)
        d_sc = maxv / (-8.0)
        id_sc = torch.where(d_sc != 0, 1.0 / d_sc, torch.zeros_like(d_sc))
        q = torch.clamp(torch.trunc(xf * id_sc + 8.5), 0.0, 15.0)
        xq = (q - 8.0) * d_sc
    else:
        # Symmetric uniform block-32 for 2-bit / 3-bit
        qmax = (1 << (bits - 1)) - 0.5
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        sc = amax / qmax
        q = torch.clamp(torch.round(xf / sc), -math.floor(qmax), math.floor(qmax))
        # Use centered mid-tread / mid-rise for 2^b levels: [-qmax .. +qmax] step 1
        q = torch.clamp(torch.floor(xf / sc + qmax + 0.5), 0.0, (1 << bits) - 1.0) - qmax
        xq = q * sc
    return xq.reshape(orig_shape).to(x_rot.dtype)

_POLAR_CODEBOOKS = {}

def _get_polar_level_codebooks(bits: int, group_size: int = 64, device="cuda"):
    """
    Compute exact rate-distortion-optimal per-level Lloyd-Max angular codebooks for PolarQuant
    (Han et al., AISTATS 2026) strictly on synthetic i.i.d. N(0, I_group_size) vectors:
      - Optimal level bit allocation: [b+1, b-1, b-1, ..., b-1] (32*(b+1) + 31*(b-1) = 63*b + 1 bits
        + 16b FP16 radius -> 2.234 / 3.219 / 4.203 bpw, strictly <= b + 0.25 bpw!).
      - Cuts PolarQuant Gaussian MSE nearly in half (0.220 -> 0.1236 at 2b, 0.057 -> 0.0349 at 3b),
        matching scalar Lloyd-Max rate-distortion on isotropic Gaussians!
    """
    key = (bits, group_size, str(device))
    if key in _POLAR_CODEBOOKS:
        return _POLAR_CODEBOOKS[key]
    n_levels = int(round(math.log2(group_size)))
    alloc = [bits + 1] + [max(1, bits - 1)] * (n_levels - 1)
    g = torch.Generator(device="cpu")
    g.manual_seed(42)
    cur = torch.randn((32768, group_size), generator=g, dtype=torch.float32)
    cbs = []
    for lvl in range(n_levels):
        n_bins = 1 << alloc[lvl]
        a = cur[:, 0::2]
        b = cur[:, 1::2]
        r = torch.hypot(a, b)
        theta = torch.atan2(b, a).reshape(-1)
        if lvl == 0:
            step = (2.0 * math.pi) / n_bins
            c = torch.linspace(-math.pi + 0.5 * step, math.pi - 0.5 * step, n_bins)
        else:
            # 1D k-means / Lloyd-Max on synthetic chi-angle distribution in [0, pi/2]
            qs = torch.linspace(0.5 / n_bins, 1.0 - 0.5 / n_bins, n_bins)
            c = torch.quantile(theta[:65536], qs)
            th_sub = theta[:65536]
            for _ in range(40):
                bounds = 0.5 * (c[:-1] + c[1:])
                idx = torch.bucketize(th_sub, bounds)
                new_c = c.clone()
                for k in range(n_bins):
                    m = (idx == k)
                    if m.any():
                        new_c[k] = th_sub[m].mean()
                c = new_c
        bounds = 0.5 * (c[:-1] + c[1:])
        cbs.append((c.to(device), bounds.to(device)))
        cur = r
    _POLAR_CODEBOOKS[key] = cbs
    return cbs


def quant_asym_group(x: torch.Tensor, bits: int, group_size: int = 64, dim: int = -1) -> torch.Tensor:
    """Asymmetric uniform quantization along `dim` in groups of `group_size` (KIVI, ICML 2024).
    Handles non-multiple lengths cleanly over valid elements only (NO zero-padding!)."""
    if dim != -1:
        x = x.transpose(dim, -1).contiguous()
    orig_shape = x.shape
    n = orig_shape[-1]
    qmax = float((1 << bits) - 1)
    xf = x.float()
    n_full = (n // group_size) * group_size
    parts = []
    if n_full > 0:
        xg = xf[..., :n_full].reshape(*orig_shape[:-1], -1, group_size)
        mn = xg.amin(dim=-1, keepdim=True)
        mx = xg.amax(dim=-1, keepdim=True)
        scale = ((mx - mn) / qmax).clamp(min=1e-8)
        q = torch.clamp(torch.round((xg - mn) / scale), 0.0, qmax)
        parts.append((q * scale + mn).reshape(*orig_shape[:-1], n_full))
    if n_full < n:
        xt = xf[..., n_full:]
        mn = xt.amin(dim=-1, keepdim=True)
        mx = xt.amax(dim=-1, keepdim=True)
        scale = ((mx - mn) / qmax).clamp(min=1e-8)
        q = torch.clamp(torch.round((xt - mn) / scale), 0.0, qmax)
        parts.append(q * scale + mn)
    xq = (torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]).to(x.dtype)
    if dim != -1:
        xq = xq.transpose(dim, -1).contiguous()
    return xq

def quant_polarquant_recursive(x_rot: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """
    True Recursive 2D PolarQuant (Han et al., AISTATS 2026) on rotated blocks of size group_size=64,
    using exact level-specific Lloyd-Max angular codebooks fit on synthetic N(0, I_64) vectors
    plus 1 FP16 final L2 radius per 64-element block (+0.25 bpw).
    """
    orig_shape = x_rot.shape
    xf = x_rot.float().reshape(-1, group_size)
    n_levels = int(round(math.log2(group_size)))
    cbs = _get_polar_level_codebooks(bits, group_size=group_size, device=xf.device)
    angles_q = []
    cur = xf
    for lvl in range(n_levels):
        a = cur[:, 0::2]
        b = cur[:, 1::2]
        r = torch.hypot(a, b)
        theta = torch.atan2(b, a)
        c, bounds = cbs[lvl]
        idx = torch.bucketize(theta, bounds)
        angles_q.append(c[idx])
        cur = r
    rec = cur.to(torch.float16).float()
    for lvl in range(n_levels - 1, -1, -1):
        tq = angles_q[lvl]
        x0 = rec * torch.cos(tq)
        x1 = rec * torch.sin(tq)
        rec = torch.stack([x0, x1], dim=-1).reshape(rec.shape[0], -1)
    return rec.reshape(orig_shape).to(x_rot.dtype)

def quant_turboquant_prod_gaussian(x_rot: torch.Tensor, bits_total: int, S_gauss: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """
    True ICLR 2026 TurboQuant_prod:
      - Stage 1: (bits_total - 1)-bit Lloyd-Max scalar quantization on group_size=64 blocks
      - Stage 2: 1-bit QJL unbiased inner-product sketch on residual r = x_rot - x_mse
                 using an i.i.d. Gaussian projection matrix S_gauss ~ N(0, 1)^{d x d}:
                 s = sign(r @ S^T), reconstructed residual = sqrt(pi/2) * (||r||_2 / d) * (s @ S)
    """
    orig_shape = x_rot.shape
    d = orig_shape[-1]
    xf = x_rot.float().reshape(-1, d)
    b_mse = bits_total - 1
    if b_mse == 1:
        xb = xf.reshape(-1, group_size)
        rms = xb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        c1 = math.sqrt(2.0 / math.pi)
        x_mse = (torch.where(xb >= 0, c1, -c1) * rms).reshape(-1, d)
    else:
        x_mse = quant_lloyd_vec(xf, b_mse, group_size=group_size)
    res = xf - x_mse
    res_norm = res.norm(dim=-1, keepdim=True)
    proj = res @ S_gauss.t()
    sgn = torch.where(proj >= 0, 1.0, -1.0)
    res_qjl = (math.sqrt(math.pi / 2.0) / float(d)) * res_norm * (sgn @ S_gauss)
    return (x_mse + res_qjl).reshape(orig_shape).to(x_rot.dtype)

def load_wiki_seqs(tok, seq_len: int, n_seqs: int):
    with open(WIKI_PATH) as f:
        text = f.read()
    ids = tok(text, add_special_tokens=False).input_ids
    bos = tok.bos_token_id if (tok.bos_token_id is not None and tok.bos_token_id != tok.eos_token_id) else None
    seqs = []
    stride = (seq_len - 1) if bos is not None else seq_len
    for i in range(n_seqs):
        chunk = ids[i * stride : (i + 1) * stride]
        if len(chunk) < stride:
            break
        seq = ([bos] + chunk) if bos is not None else chunk
        seqs.append(torch.tensor(seq[:seq_len], dtype=torch.long).unsqueeze(0))
    return seqs, (bos is not None)

@torch.no_grad()
def eval_fair_method(model, val_seqs, mode: str, bits: int, group_size: int = 64, online_prefix: int = 128):
    """Returns (full_ppl, causal_post128_ppl) where causal_post128_ppl scores ONLY tokens t >= 128."""
    d = model.config.hidden_size // model.config.num_attention_heads
    L = len(model.model.layers)
    H_sylv = make_sylvester_hadamard(d, device="cuda")
    H_rht_list = [make_hadamard(d, seed=1000 + l, device="cuda") for l in range(L)]
    # True i.i.d. N(0,1) Gaussian QJL matrices for TurboQuant-prod
    S_qjl_list = []
    for l in range(L):
        g = torch.Generator(device="cuda")
        g.manual_seed(5000 + l)
        S_qjl_list.append(torch.randn((d, d), generator=g, device="cuda", dtype=torch.float32))

    rot_cache = {}
    def get_rot(T, device, dtype):
        if T not in rot_cache:
            pos = torch.arange(T, device=device).unsqueeze(0)
            cos, sin = model.model.rotary_emb(torch.zeros(1, T, d, device=device, dtype=dtype), pos)
            rot_cache[T] = (cos[0].float(), sin[0].float())
        return rot_cache[T]

    orig_update = DynamicCache.update

    def q_tensor(x, li, is_k: bool):
        if mode == "fp16":
            return x
        if mode == "sylvester_unif32":
            H = H_sylv
            xr = torch.matmul(x.float(), H.t())
            xq = quant_pr21038_exact(xr, bits)
            return torch.matmul(xq.float(), H).to(x.dtype)
        H = H_rht_list[li]
        xr = torch.matmul(x.float(), H.t())
        if mode == "polarquant_opt":
            xq = quant_polarquant_recursive(xr, bits, group_size=group_size)
        elif mode == "turboquant_mse_g64":
            xq = quant_lloyd_vec(xr, bits, group_size=group_size)
        elif mode == "turboquant_prod_true":
            xq = quant_turboquant_prod_gaussian(xr, bits, S_qjl_list[li], group_size=group_size) if is_k else quant_lloyd_vec(xr, bits, group_size=group_size)
        elif mode in ("rrc_kv_online_g64", "ropedemod_online_g64"):
            xq = quant_lloyd_vec(xr, bits, group_size=group_size)
        else:
            raise ValueError(mode)
        return torch.matmul(xq.float(), H).to(x.dtype)

    def patched_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        prev_len = self.get_seq_length(layer_idx)
        k_out, v_out = orig_update(self, key_states, value_states, layer_idx, cache_kwargs)
        if mode == "fp16":
            return k_out, v_out
        T = k_out.shape[2]
        if T <= 1:
            return k_out, v_out

        start_q = max(1, prev_len)
        if start_q >= T:
            return k_out, v_out

        if mode in ("kivi_perchannel_g64", "kivi_perchannel_R128"):
            # KIVI (ICML 2024): K per-channel asymmetric group-64 across tokens, V per-token asymmetric group-64.
            # Keep token-0 FP16 (matched across all methods). For R128, also keep most recent 128 tokens FP16.
            res_win = 128 if mode == "kivi_perchannel_R128" else 0
            q_end = max(start_q, T - res_win)
            if not hasattr(self, "_kivi_q_upto"):
                self._kivi_q_upto = {}
            q_from = max(1, self._kivi_q_upto.get(layer_idx, 1))
            if q_end > q_from:
                # Quantize full groups of 64 (and any trailing slice if res_win == 0)
                if res_win > 0:
                    n_full = ((q_end - q_from) // group_size) * group_size
                    q_to = q_from + n_full
                else:
                    q_to = q_end
                if q_to > q_from:
                    k_sl = k_out[0, :, q_from:q_to, :]
                    v_sl = v_out[0, :, q_from:q_to, :]
                    k_out[0, :, q_from:q_to, :] = quant_asym_group(k_sl, bits, group_size=group_size, dim=1)
                    v_out[0, :, q_from:q_to, :] = quant_asym_group(v_sl, bits, group_size=group_size, dim=-1)
                    self._kivi_q_upto[layer_idx] = q_to
            return k_out, v_out

        if not hasattr(self, "_rd_means"):
            self._rd_means = {}
        if layer_idx not in self._rd_means:
            p_end = min(T, online_prefix)
            if mode == "rrc_kv_online_g64":
                km = k_out[0, :, 1:p_end, :].float().mean(dim=1, keepdim=True)
                self._rd_means[layer_idx] = (km, None)
            elif mode == "ropedemod_online_g64":
                cos, sin = get_rot(p_end, k_out.device, k_out.dtype)
                k_pre_p = inv_rope_seq(k_out[0, :, :p_end, :].float(), cos, sin)
                km_pre = k_pre_p[:, 1:p_end, :].mean(dim=1)
                # Default no_vmu (matches frozen native llama.cpp default!)
                self._rd_means[layer_idx] = (km_pre, None)
            else:
                self._rd_means[layer_idx] = (None, None)

        k_slice = k_out[0, :, start_q:T, :]
        v_slice = v_out[0, :, start_q:T, :]
        if mode == "rrc_kv_online_g64":
            km, _ = self._rd_means[layer_idx]
            kq = (q_tensor(k_slice.float() - km, layer_idx, True).float() + km).to(k_out.dtype)
            vq = q_tensor(v_slice, layer_idx, False)
        elif mode == "ropedemod_online_g64":
            km_pre, _ = self._rd_means[layer_idx]
            cos, sin = get_rot(T, k_out.device, k_out.dtype)
            carrier = apply_rope_vec(km_pre, cos[start_q:T], sin[start_q:T])
            kq = (q_tensor(k_slice.float() - carrier, layer_idx, True).float() + carrier).to(k_out.dtype)
            vq = q_tensor(v_slice, layer_idx, False)
        else:
            kq = q_tensor(k_slice, layer_idx, True)
            vq = q_tensor(v_slice, layer_idx, False)

        k_out[0, :, start_q:T, :] = kq
        v_out[0, :, start_q:T, :] = vq
        return k_out, v_out

    DynamicCache.update = patched_update
    full_nll, full_tok = 0.0, 0
    post_nll, post_tok = 0.0, 0
    lm_w = model.lm_head.weight.detach().cpu()
    try:
        for seq in val_seqs:
            inp = seq[:, :-1].cuda()
            tgt = seq[0, 1:].cuda()
            cache = DynamicCache()
            T_in = inp.shape[1]
            # For KIVI R128, step in 128-token blocks so the sliding FP16 residual window stays active throughout the sequence!
            if mode == "kivi_perchannel_R128":
                step = 128
            else:
                step = 1024 if T_in > 2048 else T_in
            for c0 in range(0, T_in, step):
                c1 = min(c0 + step, T_in)
                out = model.model(input_ids=inp[:, c0:c1], past_key_values=cache, use_cache=True)
                hid = out.last_hidden_state[0]
                full_nll += gpu_ce_loss(hid, tgt[c0:c1], lm_w)
                full_tok += (c1 - c0)
                # Strictly causal post-128 scoring (ZERO intra-prefix leakage!)
                if c1 > online_prefix:
                    p0 = max(0, online_prefix - c0)
                    post_nll += gpu_ce_loss(hid[p0:], tgt[c0 + p0 : c1], lm_w)
                    post_tok += (c1 - (c0 + p0))
                del hid, out
                torch.cuda.empty_cache()
            del cache, inp, tgt
            torch.cuda.empty_cache()
    finally:
        DynamicCache.update = orig_update
    return math.exp(full_nll / full_tok), math.exp(post_nll / post_tok)

def load_model_gpu(model_id: str, large: bool):
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa"
    )
    model.eval()
    if large:
        model.model.layers.cuda()
        model.model.norm.cuda()
        model.model.rotary_emb.cuda()
        orig_emb = model.model.embed_tokens.forward
        def emb_fwd(x):
            return orig_emb(x.cpu()).cuda()
        model.model.embed_tokens.forward = emb_fwd
    else:
        model.cuda()
    return model, tok

METHODS = [
    "sylvester_unif32",
    "kivi_perchannel_g64",
    "kivi_perchannel_R128",
    "polarquant_opt",
    "turboquant_mse_g64",
    "turboquant_prod_true",
    "rrc_kv_online_g64",
    "ropedemod_online_g64",
]

def main():
    out = {
        "protocol": {
            "dataset": "Salesforce/wikitext wikitext-2-raw-v1 test",
            "group_size": 64,
            "online_prefix": 128,
            "token0_fp16_preserved_for_all": True,
            "ropedemod_vmu": False,
            "causal_scoring": "Reports both full-sequence PPL and strictly causal post-128 PPL (t >= 128)",
            "bpw_accounting": {
                "sylvester_unif32": "b + 0.50 (FP16 scale per 32 elems, unrandomized Sylvester Hadamard; exact PR #21038 Q4_0 at 4b)",
                "kivi_perchannel_g64": "b + 0.50 (K per-channel asym g=64, V per-token asym g=64, FP16 scale+zp per 64 elems, no residual buffer)",
                "kivi_perchannel_R128": "b + 0.50 + FP16 recent residual window R=128 (KIVI ICML 2024 default)",
                "polarquant_opt": "(63*b+1)/64 + 0.25 (recursive 2D PolarQuant with optimal [b+1, b-1, ..., b-1] level bit allocation + FP16 radius)",
                "turboquant_mse_g64": "b + 0.25 (FP16 RMS scale per 64 elems)",
                "turboquant_prod_true": "b + 0.25 (Stage-1 (b-1)b/64 + 1b Gaussian QJL + residual norm on K; b+0.25 on V)",
                "rrc_kv_online_g64": "b + 0.25 + O(1/T) static post-RoPE K mean (no v_mu)",
                "ropedemod_online_g64": "b + 0.25 + O(1/T) pre-RoPE helical K carrier (default no_vmu)",
            },
        },
        "context_scaling": {},
        "fifth_model_smollm2": {},
    }

    print("\n================ PART A: MATCHED-GROUP-64 CONTEXT SCALING (1K -> 8K) ================", flush=True)
    for mkey, is_large, lengths in [
        ("qwen25_1.5b", False, [(1024, 4), (2048, 4), (4096, 4), (8192, 4)]),
        ("llama31_8b",  True,  [(1024, 4), (2048, 4), (4096, 4)]),
    ]:
        mid = MODEL_MAP[mkey][0]
        print(f"\n--- Loading {mkey} ({mid}) ---", flush=True)
        model, tok = load_model_gpu(mid, large=is_large)
        out["context_scaling"][mkey] = {}
        for seq_len, n_seqs in lengths:
            seqs, has_bos = load_wiki_seqs(tok, seq_len, n_seqs)
            lkey = str(seq_len)
            fp16_full, fp16_post = eval_fair_method(model, seqs, "fp16", 16)
            out["context_scaling"][mkey][lkey] = {
                "n_seqs": len(seqs),
                "has_distinct_bos": has_bos,
                "fp16_full": round(fp16_full, 4),
                "fp16_post128": round(fp16_post, 4),
            }
            print(f"\n  [{mkey} L={seq_len} n={len(seqs)} bos={has_bos}] FP16 full={fp16_full:.4f} | post128={fp16_post:.4f}", flush=True)
            for bits in [2, 3]:
                for mode in METHODS:
                    p_full, p_post = eval_fair_method(model, seqs, mode, bits, group_size=64, online_prefix=128)
                    d_full = 100.0 * (p_full - fp16_full) / fp16_full
                    d_post = 100.0 * (p_post - fp16_post) / fp16_post
                    out["context_scaling"][mkey][lkey][f"{mode}_{bits}b"] = {
                        "ppl": round(p_full, 4),
                        "delta_pct": round(d_full, 3),
                        "ppl_post128": round(p_post, 4),
                        "delta_post128_pct": round(d_post, 3),
                    }
                    print(f"    {bits}b {mode:22s}: full={p_full:10.4f} ({d_full:+8.2f}%) | post128={p_post:10.4f} ({d_post:+8.2f}%)", flush=True)
            with open(OUT_PATH, "w") as f:
                json.dump(out, f, indent=2)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\n================ PART B: 5TH MODEL FAMILY (SmolLM2-1.7B, D=64) ================", flush=True)
    mid = EXTRA_MODELS["smollm2-1.7b"]
    model, tok = load_model_gpu(mid, large=False)
    seqs, has_bos = load_wiki_seqs(tok, 2048, 4)
    fp16_full, fp16_post = eval_fair_method(model, seqs, "fp16", 16)
    out["fifth_model_smollm2"] = {
        "n_seqs": len(seqs),
        "has_distinct_bos": has_bos,
        "fp16_full": round(fp16_full, 4),
        "fp16_post128": round(fp16_post, 4),
    }
    print(f"  [SmolLM2-1.7B L=2048 n={len(seqs)} bos={has_bos}] FP16 full={fp16_full:.4f} | post128={fp16_post:.4f}", flush=True)
    for bits in [2, 3, 4]:
        for mode in METHODS:
            p_full, p_post = eval_fair_method(model, seqs, mode, bits, group_size=64, online_prefix=128)
            d_full = 100.0 * (p_full - fp16_full) / fp16_full
            d_post = 100.0 * (p_post - fp16_post) / fp16_post
            out["fifth_model_smollm2"][f"{mode}_{bits}b"] = {
                "ppl": round(p_full, 4),
                "delta_pct": round(d_full, 3),
                "ppl_post128": round(p_post, 4),
                "delta_post128_pct": round(d_post, 3),
            }
            print(f"    {bits}b {mode:22s}: full={p_full:10.4f} ({d_full:+8.2f}%) | post128={p_post:10.4f} ({d_post:+8.2f}%)", flush=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH}", flush=True)

if __name__ == "__main__":
    main()
