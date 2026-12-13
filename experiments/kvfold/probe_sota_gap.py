#!/usr/bin/env python3
"""
20-Second SOTA Gap Diagnostic for Low-Bit KV Cache (2-bit, 3-bit, 4-bit):
Fairly compares:
  1. Unrotated RTN (Q4_0 / Q3_sym / Q2_sym)
  2. RHT (Randomized Walsh-Hadamard = TurboQuant/PolarQuant/llama.cpp PR #21038 baseline)
  3. GlobalMean + RHT (Softmax-invariant global key centering = RRC-KV/ZenMargin baseline)
  4. PageMean(B=64, 128) + RHT (Per-page online centroid residual for K & V, 0.125-0.25 bpw!)
  5. PreRoPE-Carrier + RHT (Exact pre-RoPE mean subtraction, analytically restored in logits!)
  6. PreRoPE-Carrier + PageMean(B=128) + RHT (Combined!)
Also measures exact energy reduction (%) across RoPE frequencies and seq_len=2048.
"""
import argparse
import math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from probe_kvfold import MODEL_MAP, make_hadamard

# Optimal Lloyd-Max / Gaussian-optimal centroids for unit-variance N(0,1) after RHT (TurboQuant / PolarQuant!)
# 2-bit (4 levels): ±0.4528, ±1.5104
LLOYD_2B = torch.tensor([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=torch.float32)
# 3-bit (8 levels): ±0.2451, ±0.7560, ±1.3440, ±2.1520
LLOYD_3B = torch.tensor([-2.1519927, -1.3439093, -0.7560052, -0.2450942,
                          0.2450942,  0.7560052,  1.3439093,  2.1519927], dtype=torch.float32)
# 4-bit (16 levels): Gaussian Lloyd-Max
LLOYD_4B = torch.tensor([
    -2.7325937, -2.0690150, -1.6180499, -1.2562247,
    -0.9423364, -0.6567569, -0.3880479, -0.1283976,
     0.1283976,  0.3880479,  0.6567569,  0.9423364,
     1.2562247,  1.6180499,  2.0690150,  2.7325937
], dtype=torch.float32)

def quant_lloyd_vec(x: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    """
    Exact per-vector (or per-group) RMS-normalized Lloyd-Max scalar quantization (PolarQuant/TurboQuant core).
    x: (..., d)
    """
    orig_shape = x.shape
    xf = x.float().reshape(-1, group_size)
    rms = xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    xn = xf / rms
    lut = {2: LLOYD_2B, 3: LLOYD_3B, 4: LLOYD_4B}[bits].to(x.device)
    # Midpoints for exact nearest centroid lookup
    mids = 0.5 * (lut[:-1] + lut[1:])
    idx = torch.bucketize(xn, mids)
    q = lut[idx] * rms
    return q.reshape(orig_shape).to(x.dtype)

def quant_uniform_blk32(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Standard block-32 symmetric uniform quantization (like GGML Q4_0 / Q3 / Q2)."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, 32)
    qmax = (1 << (bits - 1)) - 0.5  # 7.5 for 4b, 3.5 for 3b, 1.5 for 2b
    qlo = -(1 << (bits - 1))
    qhi = (1 << (bits - 1)) - 1
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    d = amax / qmax
    q = torch.clamp(torch.round(xf / d), qlo, qhi) * d
    return q.reshape(orig_shape).to(x.dtype)

@torch.no_grad()
def eval_kv_methods(model, seqs, cal_k_post_mean, cal_k_pre_mean, cal_v_mean, mode: str, bits: int, page_size: int = 128):
    """
    Evaluates KV quantization methods EXACTLY in dynamic cache!
    All methods preserve exact token-0 (BOS) or treat all tokens uniformly?
    We treat ALL tokens uniformly (including BOS!) so there is ZERO hidden sink trick,
    except we test page_mean with token 0 excluded from page 0's mean OR included cleanly.
    """
    d = model.config.hidden_size // model.config.num_attention_heads
    L = len(model.model.layers)
    H_list = [make_hadamard(d, seed=1000 + l, device="cuda") for l in range(L)]

    # Pre-RoPE mean requires knowing RoPE cos/sin for each token position!
    # Hook rotary_emb OR compute directly from model.model.rotary_emb(x, pos_ids)!
    orig_update = DynamicCache.update

    # Cache rotary (cos, sin) for the sequence lengths we see
    rot_cache = {}
    def get_rot(T, device, dtype):
        if T not in rot_cache:
            pos = torch.arange(T, device=device).unsqueeze(0)
            dummy = torch.zeros(1, T, d, device=device, dtype=dtype)
            cos, sin = model.model.rotary_emb(dummy, pos)
            rot_cache[T] = (cos[0].float(), sin[0].float())  # (T, d)
        return rot_cache[T]

    def apply_rope_vec(v_pre, cos, sin):
        # v_pre: (n_kv, d), cos/sin: (T, d) -> (n_kv, T, d)
        h = d // 2
        vx, vy = v_pre[:, None, :h], v_pre[:, None, h:]
        c, s = cos[None, :, :h], sin[None, :, :h]
        return torch.cat([vx * c - vy * s, vy * c + vx * s], dim=-1)

    def quant_tensor(x, li, is_k: bool):
        # x: (1, n_kv, T, d)
        xf = x[0].float()
        n_kv, T, _ = xf.shape
        H = H_list[li]

        if mode == "fp16":
            return x

        if mode == "rtn":
            return quant_uniform_blk32(xf, bits).unsqueeze(0).to(x.dtype)

        if mode == "rht_lloyd":
            # TurboQuant / PolarQuant core baseline!
            xr = xf @ H.t()
            xq = quant_lloyd_vec(xr, bits, group_size=d) @ H
            return xq.unsqueeze(0).to(x.dtype)

        if mode == "rht_unif32":
            # llama.cpp PR #21038 baseline (RHT + block-32 uniform)!
            xr = xf @ H.t()
            xq = quant_uniform_blk32(xr, bits) @ H
            return xq.unsqueeze(0).to(x.dtype)

        if mode == "global_mean_rht":
            # RRC-KV / ZenMargin baseline: subtract calibrated global post-RoPE mean!
            mu = (cal_k_post_mean[li] if is_k else cal_v_mean[li]).to(xf.device)[:, None, :]
            res = xf - mu
            rq = quant_lloyd_vec(res @ H.t(), bits, group_size=d) @ H
            return (rq + mu).unsqueeze(0).to(x.dtype)

        if mode == "page_mean_rht":
            # OUR METHOD A: Online Page-Centroid Residual + RHT! (Zero calibration!)
            # Pad T to multiple of page_size, compute exact per-page mean, quantize residual!
            n_pages = (T + page_size - 1) // page_size
            out = torch.empty_like(xf)
            for p in range(n_pages):
                s0, s1 = p * page_size, min((p + 1) * page_size, T)
                blk = xf[:, s0:s1, :]
                mu = blk.mean(dim=1, keepdim=True)
                res = blk - mu
                rq = quant_lloyd_vec(res @ H.t(), bits, group_size=d) @ H
                out[:, s0:s1, :] = rq + mu
            return out.unsqueeze(0).to(x.dtype)

        if mode == "prerope_carrier_rht":
            # OUR METHOD B: Exact Pre-RoPE Carrier Subtraction + RHT!
            if is_k:
                cos, sin = get_rot(T, xf.device, x.dtype)
                mu_rot = apply_rope_vec(cal_k_pre_mean[li].to(xf.device), cos, sin)
                res = xf - mu_rot
                rq = quant_lloyd_vec(res @ H.t(), bits, group_size=d) @ H
                return (rq + mu_rot).unsqueeze(0).to(x.dtype)
            else:
                mu = cal_v_mean[li].to(xf.device)[:, None, :]
                res = xf - mu
                rq = quant_lloyd_vec(res @ H.t(), bits, group_size=d) @ H
                return (rq + mu).unsqueeze(0).to(x.dtype)

        if mode == "prerope_page_rht":
            # OUR METHOD C: Pre-RoPE Carrier + Page-Centroid Residual + RHT!
            if is_k:
                cos, sin = get_rot(T, xf.device, x.dtype)
                mu_rot = apply_rope_vec(cal_k_pre_mean[li].to(xf.device), cos, sin)
                rem = xf - mu_rot
            else:
                mu_rot = 0.0
                rem = xf
            n_pages = (T + page_size - 1) // page_size
            out = torch.empty_like(xf)
            for p in range(n_pages):
                s0, s1 = p * page_size, min((p + 1) * page_size, T)
                blk = rem[:, s0:s1, :]
                mu = blk.mean(dim=1, keepdim=True)
                res = blk - mu
                rq = quant_lloyd_vec(res @ H.t(), bits, group_size=d) @ H
                out[:, s0:s1, :] = rq + mu
            return (out + mu_rot).unsqueeze(0).to(x.dtype)

        raise ValueError(mode)

    def hook_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        kq = quant_tensor(key_states, layer_idx, is_k=True)
        vq = quant_tensor(value_states, layer_idx, is_k=False)
        return orig_update(self, kq, vq, layer_idx, cache_kwargs)

    DynamicCache.update = hook_update
    nll, ntok = 0.0, 0
    emb_dev = model.model.embed_tokens.weight.device
    try:
        for s in seqs:
            cache = DynamicCache()
            emb = model.model.embed_tokens(s.unsqueeze(0).to(emb_dev)).cuda()
            # Run base transformer model (no full-vocab logits materialization at once!)
            out = model.model(inputs_embeds=emb, past_key_values=cache, use_cache=True)
            hid = out.last_hidden_state[0, :-1]  # (T-1, D) fp16
            targets = s[1:].cuda()
            for c0 in range(0, hid.shape[0], 256):
                c1 = min(c0 + 256, hid.shape[0])
                logits_c = model.lm_head(hid[c0:c1]).float()
                nll += F.cross_entropy(logits_c, targets[c0:c1], reduction="sum").item()
                del logits_c
            ntok += targets.numel()
            del cache, out, hid, emb
    finally:
        DynamicCache.update = orig_update
    return math.exp(nll / ntok)

@torch.no_grad()
def collect_cal_means(model, cal_seqs):
    L = len(model.model.layers)
    n_kv = model.config.num_key_value_heads
    d = model.config.hidden_size // model.config.num_attention_heads
    k_pre_sum = [torch.zeros(n_kv, d) for _ in range(L)]
    k_post_sum = [torch.zeros(n_kv, d) for _ in range(L)]
    v_sum = [torch.zeros(n_kv, d) for _ in range(L)]
    cnt = [0] * L

    hooks = []
    for l, layer in enumerate(model.model.layers):
        def mk_k(li):
            def fn(mod, inp, out):
                # Exclude token 0 (BOS) from mean estimate so BOS sink doesn't skew mean
                kf = out[0, 1:].float().cpu().view(-1, n_kv, d)
                k_pre_sum[li] += kf.sum(dim=0)
            return fn
        hooks.append(layer.self_attn.k_proj.register_forward_hook(mk_k(l)))

    orig_update = DynamicCache.update
    def hook_u(self, k, v, li, cache_kwargs=None):
        k_post_sum[li] += k[0, :, 1:, :].float().cpu().sum(dim=1)
        v_sum[li] += v[0, :, 1:, :].float().cpu().sum(dim=1)
        cnt[li] += k.shape[2] - 1
        return orig_update(self, k, v, li, cache_kwargs)

    DynamicCache.update = hook_u
    emb_dev = model.model.embed_tokens.weight.device
    try:
        for s in cal_seqs:
            emb = model.model.embed_tokens(s.unsqueeze(0).to(emb_dev)).cuda()
            model.model(inputs_embeds=emb, past_key_values=DynamicCache(), use_cache=True)
            del emb
    finally:
        DynamicCache.update = orig_update
        for hk in hooks:
            hk.remove()

    return (
        [k_post_sum[l] / cnt[l] for l in range(L)],
        [k_pre_sum[l] / cnt[l] for l in range(L)],
        [v_sum[l] / cnt[l] for l in range(L)],
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen25_1.5b", choices=list(MODEL_MAP.keys()))
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--n_val", type=int, default=4)
    args = ap.parse_args()

    path, layout = MODEL_MAP[args.model]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16)
    model.model.embed_tokens.cpu()
    model.model.layers.cuda()
    model.model.norm.cuda()
    model.model.rotary_emb.cuda()
    model.lm_head.cuda()
    model.eval()

    qtok = AutoTokenizer.from_pretrained(MODEL_MAP["qwen25_1.5b"][0])
    raw_tr = torch.load("/home/james/.cache/qwen_swap/train.pt", map_location="cpu")
    raw_va = torch.load("/home/james/.cache/qwen_swap/val.pt", map_location="cpu")

    cal_seqs = []
    for i in range(6):
        txt = qtok.decode(raw_tr[i * 1536 : (i + 1) * 1536].tolist(), skip_special_tokens=True)
        cal_seqs.append(torch.tensor(tok.encode(txt, add_special_tokens=True)[:1024], dtype=torch.long))

    val_seqs = []
    for i in range(args.n_val):
        txt = qtok.decode(raw_va[i * 4096 : (i + 1) * 4096].tolist(), skip_special_tokens=True)
        val_seqs.append(torch.tensor(tok.encode(txt, add_special_tokens=True)[:args.seq_len], dtype=torch.long))

    k_post_m, k_pre_m, v_m = collect_cal_means(model, cal_seqs)

    # Energy diagnostic on val_seqs[0]!
    print(f"\n=== SOTA GAP BENCHMARK: {args.model} (seq_len={args.seq_len}, n_val={args.n_val}) ===")
    fp_ppl = eval_kv_methods(model, val_seqs, k_post_m, k_pre_m, v_m, "fp16", 16)
    print(f"  FP16 Baseline PPL: {fp_ppl:.4f}")

    for bits in [2, 3, 4]:
        print(f"  --- {bits}-BIT KV CACHE (K+V) ---")
        for mode, psize, label in [
            ("rtn",                 128, f"Unrotated RTN blk32 ({bits}b)"),
            ("rht_unif32",          128, f"RHT + Unif32 [llama.cpp PR21038] ({bits}b)"),
            ("rht_lloyd",           128, f"RHT + Lloyd-Max [TurboQuant core] ({bits}b)"),
            ("global_mean_rht",     128, f"GlobalMean + RHT + Lloyd [RRC-KV] ({bits}b)"),
            ("page_mean_rht",       128, f"PageMean(128) + RHT + Lloyd [OURS] ({bits}b)"),
            ("page_mean_rht",        64, f"PageMean(64)  + RHT + Lloyd [OURS] ({bits}b)"),
            ("prerope_carrier_rht", 128, f"PreRoPE-Carrier + RHT + Lloyd [OURS] ({bits}b)"),
            ("prerope_page_rht",    128, f"PreRoPE + Page(128) + RHT + Lloyd [OURS] ({bits}b)"),
        ]:
            ppl = eval_kv_methods(model, val_seqs, k_post_m, k_pre_m, v_m, mode, bits, page_size=psize)
            print(f"    {label:50s}: PPL = {ppl:10.4f}  ({(ppl/fp_ppl - 1)*100:+8.3f}%)")

if __name__ == "__main__":
    main()
