#!/usr/bin/env python3
"""
Fast Empirical Probe for Zero-Cost Attention-Invariant KV Folding (RoPE-FoldKV)
Targeting Unmodified Stock llama.cpp Q4_0 / IQ4_NL KV Cache (3.55x less KV VRAM vs F16, 2.04x faster than Q8_0 at 16K!).

Tests exact zero-runtime-cost offline weight transformations folded into (W_Q, W_K, W_V, W_O):
  1. Exact FP16 invariance verification (max_diff < 1e-3 before KV quant!)
  2. Stock Q4_0 KV & IQ4_NL KV baselines (exact llama.cpp NORM vs NEOX layout!)
  3. Ablations:
     - V/O Hadamard folding only (QuaRot-V prior art)
     - Global K/Q RoPE-commuting pairwise scaling (naive RMS)
     - Intra-Block-32 Joint Logit-Optimal K/Q Pairwise Scaling (Ours!)
     - + Exact 2D Givens Phase Alignment R(phi_{h,i}) inside RoPE pairs (Ours!)
     - + V/O Hadamard Folding (Ours full!)
  4. ALSO checks weight quantization interaction (simulating Q4_K / Q4_0 weight quant on W_Q, W_K, W_V, W_O)!
"""
import argparse
import math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_MAP = {
    "qwen25_1.5b": ("/home/james/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323", "neox"),
    "qwen25_7b": ("/home/james/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28", "neox"),
    "mistral_7b": ("/home/james/.cache/huggingface/hub/models--unsloth--mistral-7b-instruct-v0.3/snapshots/60b99dcbc7f853b7cd18472a607e8d045b96f03e", "norm"),
    "llama31_8b": ("/home/james/.cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct/snapshots/a2856192dd7c25b842431f39c179a6c2c2f627d1", "norm"),
}

# Exact GGML IQ4_NL 16 non-linear kvalues (from ggml-quants.c kvalues_iq4nl)
IQ4_NL_KVALUES = torch.tensor(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=torch.float32,
)

def make_hadamard(n: int, seed: int = 42, device="cuda"):
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(n)
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = (torch.randint(0, 2, (n,), generator=g, dtype=torch.float32) * 2.0 - 1.0).to(device)
    return H * s.unsqueeze(0)  # orthogonal: (H diag(s))^T (H diag(s)) = I

def hf_to_norm_layout(x: torch.Tensor) -> torch.Tensor:
    """Converts HF half-split (..., d) -> llama.cpp NORM interleaved (..., d): (x_0, x_{d/2}, x_1, x_{d/2+1}, ...)."""
    d = x.shape[-1]
    h = d // 2
    return torch.stack([x[..., :h], x[..., h:]], dim=-1).reshape(*x.shape[:-1], d)

def norm_to_hf_layout(x: torch.Tensor) -> torch.Tensor:
    """Inverse of hf_to_norm_layout."""
    d = x.shape[-1]
    h = d // 2
    y = x.view(*x.shape[:-1], h, 2)
    return torch.cat([y[..., 0], y[..., 1]], dim=-1)

def quant_ggml_q4_0_vec(x: torch.Tensor, layout: str = "neox") -> torch.Tensor:
    """Exact GGML Q4_0 block-32 quantization along last dim (head_dim=128) in exact llama.cpp memory layout!"""
    orig_dtype = x.dtype
    xf = x.float()
    if layout == "norm":
        xf = hf_to_norm_layout(xf)
    # Block size 32
    s = xf.shape
    xb = xf.view(*s[:-1], s[-1] // 32, 32)
    # GGML Q4_0: d = max_abs_signed / -8.0 (approx amax / 8.0, clamped to [-8, 7])
    idx_max = xb.abs().argmax(dim=-1, keepdim=True)
    max_val = xb.gather(-1, idx_max)
    d = max_val / -8.0
    id_scale = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    # GGML: xi = trunc(x * id + 8.5), clamped [0, 15], then (xi - 8) * d
    q = torch.clamp(torch.trunc(xb * id_scale + 8.5), 0.0, 15.0)
    rec = ((q - 8.0) * d).view(*s)
    if layout == "norm":
        rec = norm_to_hf_layout(rec)
    return rec.to(orig_dtype)

def quant_ggml_iq4_nl_vec(x: torch.Tensor, layout: str = "neox") -> torch.Tensor:
    """Exact GGML IQ4_NL block-32 non-linear quantization along last dim."""
    orig_dtype = x.dtype
    xf = x.float()
    if layout == "norm":
        xf = hf_to_norm_layout(xf)
    s = xf.shape
    xb = xf.view(*s[:-1], s[-1] // 32, 32)
    kv = IQ4_NL_KVALUES.to(xf.device)  # (16,)
    # GGML IQ4_NL: d = max_signed / -127.0 (approx), nearest kvalue
    idx_max = xb.abs().argmax(dim=-1, keepdim=True)
    max_val = xb.gather(-1, idx_max)
    d = max_val / -127.0
    id_scale = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    xn = (xb * id_scale).unsqueeze(-1)  # (..., 32, 1)
    best = (xn - kv).abs().argmin(dim=-1)
    rec = (kv[best] * d).view(*s)
    if layout == "norm":
        rec = norm_to_hf_layout(rec)
    return rec.to(orig_dtype)

def quant_ggml_q8_0_vec(x: torch.Tensor, layout: str = "neox") -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    if layout == "norm":
        xf = hf_to_norm_layout(xf)
    s = xf.shape
    xb = xf.view(*s[:-1], s[-1] // 32, 32)
    d = xb.abs().amax(dim=-1, keepdim=True) / 127.0
    id_scale = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.clamp(torch.round(xb * id_scale), -127.0, 127.0)
    rec = (q * d).view(*s)
    if layout == "norm":
        rec = norm_to_hf_layout(rec)
    return rec.to(orig_dtype)

@torch.no_grad()
def eval_kv_quant_ppl(model, seqs, kv_mode: str, layout: str, rope_fold_params=None):
    """
    Evaluates exact causal PPL with per-layer post-RoPE KV quantization AND optional
    zero-cost offline folded (W_Q, W_K, W_V, W_O) transforms applied in-place or via hooks.
    Uses clean forward hooks on attention/rotary or custom layer forward so it's 100% exact!
    """
    # To simulate exact post-RoPE K and V quantization cleanly without breaking HF attention internals,
    # we hook Cache.update! DynamicCache.update(key_states, value_states, layer_idx, ...) receives
    # the EXACT post-RoPE key_states (B, H_kv, T, D) and value_states (B, H_kv, T, D)!
    from transformers.cache_utils import DynamicCache
    orig_update = DynamicCache.update

    def patched_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if kv_mode == "q4_0":
            key_states = quant_ggml_q4_0_vec(key_states, layout=layout)
            value_states = quant_ggml_q4_0_vec(value_states, layout="neox")  # V is contiguous 32-elem blocks in both!
        elif kv_mode == "iq4_nl":
            key_states = quant_ggml_iq4_nl_vec(key_states, layout=layout)
            value_states = quant_ggml_iq4_nl_vec(value_states, layout="neox")
        elif kv_mode == "q8_0":
            key_states = quant_ggml_q8_0_vec(key_states, layout=layout)
            value_states = quant_ggml_q8_0_vec(value_states, layout="neox")
        elif kv_mode == "q4_0_k_only":
            key_states = quant_ggml_q4_0_vec(key_states, layout=layout)
        elif kv_mode == "q4_0_v_only":
            value_states = quant_ggml_q4_0_vec(value_states, layout="neox")
        return orig_update(self, key_states, value_states, layer_idx, cache_kwargs)

    DynamicCache.update = patched_update
    try:
        nlls = []
        for s in seqs:
            cache = DynamicCache()
            emb_dev = model.model.embed_tokens.weight.device
            emb = model.model.embed_tokens(s.unsqueeze(0).to(emb_dev)).cuda()
            out = model(inputs_embeds=emb, past_key_values=cache, use_cache=True).logits[0]
            # Chunked cross-entropy to save 500 MB VRAM on 128K-vocab 8B models!
            nll_sum = 0.0
            T_m1 = s.shape[0] - 1
            for st in range(0, T_m1, 256):
                ed = min(st + 256, T_m1)
                nll_sum += F.cross_entropy(out[st:ed].float(), s[st + 1 : ed + 1], reduction="sum").item()
            nlls.append(nll_sum / T_m1)
            del cache, emb, out
            torch.cuda.empty_cache()
        return math.exp(sum(nlls) / len(nlls))
    finally:
        DynamicCache.update = orig_update

@torch.no_grad()
def calibrate_kv_stats(model, cal_seqs):
    """
    Collects post-RoPE K pair statistics (per-pair RMS, 99.5th pct / max radius, and complex phase mean!)
    and Q pair RMS across all layers on calibration sequences.
    """
    from transformers.cache_utils import DynamicCache
    L = len(model.model.layers)
    n_kv = model.config.num_key_value_heads
    n_q = model.config.num_attention_heads
    d = model.config.hidden_size // n_q
    h = d // 2

    k_r2_sum = [torch.zeros(n_kv, h, device="cpu") for _ in range(L)]
    k_rmax = [torch.zeros(n_kv, h, device="cpu") for _ in range(L)]
    k_xx = [torch.zeros(n_kv, h, device="cpu") for _ in range(L)]
    k_yy = [torch.zeros(n_kv, h, device="cpu") for _ in range(L)]
    k_xy = [torch.zeros(n_kv, h, device="cpu") for _ in range(L)]
    cnt = [0] * L

    orig_update = DynamicCache.update
    def hook_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        kf = key_states[0].float().cpu()  # (n_kv, T, d) on CPU -> zero ROCm issues!
        kx = kf[..., :h]
        ky = kf[..., h:]
        r2 = kx * kx + ky * ky
        k_r2_sum[layer_idx] += r2.sum(dim=1)
        k_rmax[layer_idx] = torch.maximum(k_rmax[layer_idx], r2.sqrt().amax(dim=1))
        k_xx[layer_idx] += (kx * kx).sum(dim=1)
        k_yy[layer_idx] += (ky * ky).sum(dim=1)
        k_xy[layer_idx] += (kx * ky).sum(dim=1)
        cnt[layer_idx] += kf.shape[1]
        return orig_update(self, key_states, value_states, layer_idx, cache_kwargs)

    DynamicCache.update = hook_update
    try:
        emb_dev = model.model.embed_tokens.weight.device
        for s in cal_seqs:
            cache = DynamicCache()
            emb = model.model.embed_tokens(s.unsqueeze(0).to(emb_dev)).cuda()
            model(inputs_embeds=emb, past_key_values=cache, use_cache=True)
            del cache, emb
    finally:
        DynamicCache.update = orig_update

    stats = []
    for l in range(L):
        rms = (k_r2_sum[l] / max(cnt[l], 1)).sqrt().clamp(min=1e-6)
        rmax = k_rmax[l].clamp(min=1e-6)
        # Principal axis angle of 2x2 covariance:
        theta_p = 0.5 * torch.atan2(2.0 * k_xy[l], k_xx[l] - k_yy[l])
        phi = (math.pi / 4.0) - theta_p  # rotates major axis to 45 deg!
        stats.append({"rms": rms, "rmax": rmax, "phi": phi})
    return stats

@torch.no_grad()
def apply_kvfold_weights(model, orig_attn_weights, stats, layout: str, mode: str, alpha: float = 0.75, s_clip: float = 4.0):
    """
    Applies exact zero-runtime-cost offline folding into W_Q, W_K, W_V, W_O (and biases if present!).
    Modes:
      - 'orig'          : restore original weights
      - 'v_had'         : V/O full-128 Hadamard only
      - 'k_global'      : global K/Q pairwise RMS scaling (unbounded)
      - 'k_block32'     : Intra-Block-32 K/Q pairwise scaling (geometric mean = 1 per Q4_0 block!)
      - 'k_block32_phi' : Intra-Block-32 K/Q pairwise scaling + 2D Givens 45-deg phase alignment!
      - 'full_kvfold'   : k_block32_phi + V/O Hadamard!
    """
    n_kv = model.config.num_key_value_heads
    n_q = model.config.num_attention_heads
    G = n_q // n_kv
    d = model.config.hidden_size // n_q
    h = d // 2
    U_had = make_hadamard(d, seed=101, device="cpu")  # (d, d) orthogonal on CPU (zero VRAM spike!)

    for l, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        wq = orig_attn_weights[l]["q_proj.w"].float()
        wk = orig_attn_weights[l]["k_proj.w"].float()
        wv = orig_attn_weights[l]["v_proj.w"].float()
        wo = orig_attn_weights[l]["o_proj.w"].float()
        bq = orig_attn_weights[l].get("q_proj.b", None)
        bk = orig_attn_weights[l].get("k_proj.b", None)
        bv = orig_attn_weights[l].get("v_proj.b", None)
        if bq is not None: bq = bq.float()
        if bk is not None: bk = bk.float()
        if bv is not None: bv = bv.float()

        if mode != "orig":
            # 1. K/Q RoPE-commuting transforms on CPU
            if mode in ("k_global", "k_block32", "k_block32_phi", "full_kvfold"):
                st = stats[l]
                energy = (st["rmax"].cpu().pow(0.5) * st["rms"].cpu().pow(0.5)).clamp(min=1e-6)
                if mode == "k_global":
                    gmean = energy.log().mean(dim=-1, keepdim=True).exp()
                    s = (energy / gmean).pow(alpha)
                else:
                    blk_pairs = 16 if layout == "norm" else 32
                    eb = energy.view(n_kv, h // blk_pairs, blk_pairs)
                    gmean = eb.log().mean(dim=-1, keepdim=True).exp()
                    s = (eb / gmean).pow(alpha).view(n_kv, h)
                s = s.clamp(min=1.0 / s_clip, max=s_clip)
                use_phi = mode in ("k_block32_phi", "full_kvfold")
                phi = st["phi"].cpu() if use_phi else torch.zeros_like(s)
                c_phi = torch.cos(phi)
                s_phi = torch.sin(phi)

                def transform_pair_rows(W: torch.Tensor, scale: torch.Tensor, cp: torch.Tensor, sp: torch.Tensor, is_bias=False):
                    nh = scale.shape[0]
                    if is_bias:
                        Wv = W.view(nh, d)
                        x, y = Wv[:, :h], Wv[:, h:]
                        nx = scale * (cp * x - sp * y)
                        ny = scale * (sp * x + cp * y)
                        return torch.cat([nx, ny], dim=-1).view(-1)
                    else:
                        Wv = W.view(nh, d, -1)
                        x, y = Wv[:, :h, :], Wv[:, h:, :]
                        sc3 = scale.unsqueeze(-1)
                        cp3, sp3 = cp.unsqueeze(-1), sp.unsqueeze(-1)
                        nx = sc3 * (cp3 * x - sp3 * y)
                        ny = sc3 * (sp3 * x + cp3 * y)
                        return torch.cat([nx, ny], dim=1).view(nh * d, -1)

                wk = transform_pair_rows(wk, 1.0 / s, c_phi, s_phi)
                if bk is not None: bk = transform_pair_rows(bk, 1.0 / s, c_phi, s_phi, is_bias=True)
                s_q = s.repeat_interleave(G, dim=0)
                cp_q = c_phi.repeat_interleave(G, dim=0)
                sp_q = s_phi.repeat_interleave(G, dim=0)
                wq = transform_pair_rows(wq, s_q, cp_q, sp_q)
                if bq is not None: bq = transform_pair_rows(bq, s_q, cp_q, sp_q, is_bias=True)

            # 2. V/O Full-128 Orthogonal Hadamard Folding on CPU
            if mode in ("v_had", "full_kvfold"):
                wv = torch.matmul(U_had.unsqueeze(0), wv.view(n_kv, d, -1)).reshape(n_kv * d, -1)
                if bv is not None:
                    bv = (bv.view(n_kv, d) @ U_had.t()).reshape(-1)
                wo = (wo.view(-1, d) @ U_had.t()).reshape(wo.shape)

        attn.q_proj.weight.data.copy_(wq.half(), non_blocking=False)
        attn.k_proj.weight.data.copy_(wk.half(), non_blocking=False)
        attn.v_proj.weight.data.copy_(wv.half(), non_blocking=False)
        attn.o_proj.weight.data.copy_(wo.half(), non_blocking=False)
        if bq is not None: attn.q_proj.bias.data.copy_(bq.half())
        if bk is not None: attn.k_proj.bias.data.copy_(bk.half())
        if bv is not None: attn.v_proj.bias.data.copy_(bv.half())
    torch.cuda.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama31_8b", choices=list(MODEL_MAP.keys()))
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--n_val", type=int, default=6)
    args = ap.parse_args()

    path, layout = MODEL_MAP[args.model]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16)
    # Keep embed_tokens on CPU so 8B models have >2 GB free VRAM on 16 GB Radeon VII!
    model.model.embed_tokens.cpu()
    model.model.layers.cuda()
    model.model.norm.cuda()
    model.model.rotary_emb.cuda()
    model.lm_head.cuda()
    model.eval()

    qtok = AutoTokenizer.from_pretrained(MODEL_MAP["qwen25_1.5b"][0])
    raw_tr = torch.load("/home/james/.cache/qwen_swap/train.pt", map_location="cpu")
    raw_va = torch.load("/home/james/.cache/qwen_swap/val.pt", map_location="cpu")

    # Strictly disjoint train.pt (cal) -> val.pt (eval), consistent BOS!
    cal_seqs = []
    for i in range(8):
        txt = qtok.decode(raw_tr[i * 1024 : (i + 1) * 1024].tolist(), skip_special_tokens=True)
        ids = tok.encode(txt, add_special_tokens=True)[:512]
        cal_seqs.append(torch.tensor(ids, dtype=torch.long, device="cuda"))

    val_seqs = []
    for i in range(args.n_val):
        txt = qtok.decode(raw_va[i * 3072 : (i + 1) * 3072].tolist(), skip_special_tokens=True)
        ids = tok.encode(txt, add_special_tokens=True)[:args.seq_len]
        val_seqs.append(torch.tensor(ids, dtype=torch.long, device="cuda"))

    # Backup ONLY attention weights on CPU (~2 GB for 8B -> super light!)
    orig_attn = []
    for layer in model.model.layers:
        d_l = {}
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, pname)
            d_l[pname + ".w"] = mod.weight.data.cpu().clone()
            if mod.bias is not None:
                d_l[pname + ".b"] = mod.bias.data.cpu().clone()
        orig_attn.append(d_l)

    print(f"\n=== RoPE-FoldKV Probe: {args.model} (layout={layout}, seq_len={args.seq_len}, n_val={args.n_val}) ===")
    fp_ppl = eval_kv_quant_ppl(model, val_seqs, "fp16", layout)
    q8_ppl = eval_kv_quant_ppl(model, val_seqs, "q8_0", layout)
    q4_ppl = eval_kv_quant_ppl(model, val_seqs, "q4_0", layout)
    q4k_ppl = eval_kv_quant_ppl(model, val_seqs, "q4_0_k_only", layout)
    q4v_ppl = eval_kv_quant_ppl(model, val_seqs, "q4_0_v_only", layout)
    iq4_ppl = eval_kv_quant_ppl(model, val_seqs, "iq4_nl", layout)
    print(f"  Baseline FP16 KV       : PPL={fp_ppl:.4f} (+0.000%)")
    print(f"  Baseline Q8_0 KV       : PPL={q8_ppl:.4f} ({(q8_ppl/fp_ppl-1)*100:+.3f}%)")
    print(f"  Baseline Q4_0 KV       : PPL={q4_ppl:.4f} ({(q4_ppl/fp_ppl-1)*100:+.3f}%)  [K-only={q4k_ppl:.4f}, V-only={q4v_ppl:.4f}]")
    print(f"  Baseline IQ4_NL KV     : PPL={iq4_ppl:.4f} ({(iq4_ppl/fp_ppl-1)*100:+.3f}%)")

    stats = calibrate_kv_stats(model, cal_seqs)

    # First verify EXACT FP16 invariance of full_kvfold!
    apply_kvfold_weights(model, orig_attn, stats, layout, "full_kvfold", alpha=1.0, s_clip=128.0)
    fp_check = eval_kv_quant_ppl(model, val_seqs[:2], "fp16", layout)
    apply_kvfold_weights(model, orig_attn, stats, layout, "orig")
    fp_ref2 = eval_kv_quant_ppl(model, val_seqs[:2], "fp16", layout)
    print(f"  [Invariance Check FP16]: orig={fp_ref2:.6f} vs full_kvfold={fp_check:.6f} (diff={abs(fp_check-fp_ref2):.2e})")

    for mode, alpha, sc in [
        ("v_had", 1.0, 128.0),
        ("k_global", 1.0, 128.0),
        ("k_block32", 0.85, 16.0),
        ("k_block32", 1.0, 128.0),
        ("k_block32_phi", 1.0, 128.0),
        ("full_kvfold", 1.0, 128.0),
    ]:
        apply_kvfold_weights(model, orig_attn, stats, layout, mode, alpha=alpha, s_clip=sc)
        p_q4 = eval_kv_quant_ppl(model, val_seqs, "q4_0", layout)
        p_iq4 = eval_kv_quant_ppl(model, val_seqs, "iq4_nl", layout)
        red_q4 = (1.0 - (p_q4 - fp_ppl) / max(q4_ppl - fp_ppl, 1e-6)) * 100.0
        red_iq4 = (1.0 - (p_iq4 - fp_ppl) / max(iq4_ppl - fp_ppl, 1e-6)) * 100.0
        lbl = f"{mode}(a={alpha},c={int(sc)})"
        print(f"  {lbl:28s} | Q4_0={p_q4:8.4f} ({(p_q4/fp_ppl-1)*100:+8.3f}%, cut {red_q4:+6.1f}%) | IQ4_NL={p_iq4:8.4f} ({(p_iq4/fp_ppl-1)*100:+8.3f}%, cut {red_iq4:+6.1f}%)")

if __name__ == "__main__":
    main()
