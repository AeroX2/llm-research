#!/usr/bin/env python3
"""
Comprehensive 4-Model Fair Empirical Validation of RoPE-Demod (Helical Carrier-Demodulated Rotated KV Cache)
vs 2026 SOTA Baselines:
  - RHT + Unif32 (llama.cpp PR #21038)
  - RHT + Lloyd-Max (PolarQuant / TurboQuant-MSE)
  - RHT + Lloyd-Max + QJL-1b (Full TurboQuant-prod: (b-1)-bit MSE + 1-bit QJL sketch = b bits total!)
  - GlobalPostMean + RHT + Lloyd (RRC-KV / ZenMargin)
  - RoPE-Demod (Offline Cal) + RHT + Lloyd [OURS]
  - RoPE-Demod (100% Online Zero-Cal!) + RHT + Lloyd [OURS]
  - RoPE-Demod (Online Top-r=16 / Top-r=8 sparse carrier) + RHT + Lloyd [OURS fast-kernel]
  - RoPE-Demod (Online) + RHT + Unif32 [OURS native-GGML]

ALL methods (baselines + ours) receive identical BOS (token 0) FP16 preservation (100% fair!).
"""
import argparse
import math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from probe_kvfold import MODEL_MAP, make_hadamard
from probe_sota_gap import quant_lloyd_vec, quant_uniform_blk32, collect_cal_means

def quant_turboquant_prod(x_rot: torch.Tensor, bits_total: int, H_qjl: torch.Tensor) -> torch.Tensor:
    """
    Exact TurboQuant_prod (ICLR 2026):
      - Stage 1: (bits_total - 1)-bit Lloyd-Max scalar quantization on rotated vector x_rot
      - Stage 2: 1-bit QJL unbiased inner-product sketch on residual r = x_rot - x_mse:
                 s = sign(r @ S^T), reconstructed residual = sqrt(pi/2) * (||r||_2 / d) * (s @ S)
      Note: For bits_total=2, Stage 1 is 1-bit (±sqrt(2/pi)*rms) + 1-bit QJL.
            For bits_total=3, Stage 1 is 2-bit Lloyd-Max + 1-bit QJL.
            For bits_total=4, Stage 1 is 3-bit Lloyd-Max + 1-bit QJL.
    """
    orig_shape = x_rot.shape
    d = orig_shape[-1]
    xf = x_rot.float().reshape(-1, d)
    b_mse = bits_total - 1
    if b_mse == 1:
        rms = xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        c1 = math.sqrt(2.0 / math.pi)
        x_mse = torch.where(xf >= 0, c1, -c1) * rms
    else:
        x_mse = quant_lloyd_vec(xf, b_mse, group_size=d)
    res = xf - x_mse
    res_norm = res.norm(dim=-1, keepdim=True)  # (N, 1)
    # QJL projection using normalized Gaussian/Rademacher matrix S (here orthogonal RHT H_qjl * sqrt(d))
    # For unit-variance entries S_ij ~ ±1, E[(sqrt(pi/2)/d) * ||r|| * sign(Sr)^T S q] = r^T q!
    # With orthogonal H_qjl (entries ±1/sqrt(d)), S = sqrt(d) * H_qjl has unit-variance entries,
    # so (1/d) * sign(r S^T) S = (1/sqrt(d)) * sign(r H^T) H.
    proj = res @ H_qjl.t()
    sgn = torch.where(proj >= 0, 1.0, -1.0)
    res_qjl = (math.sqrt(math.pi / 2.0) / math.sqrt(d)) * res_norm * (sgn @ H_qjl)
    return (x_mse + res_qjl).reshape(orig_shape).to(x_rot.dtype)

@torch.no_grad()
def gpu_ce_loss(hid_gpu, tgt_gpu, lm_w_cpu):
    w = lm_w_cpu.cuda()
    nll = 0.0
    for c0 in range(0, hid_gpu.shape[0], 256):
        c1 = min(c0 + 256, hid_gpu.shape[0])
        logits = F.linear(hid_gpu[c0:c1], w).float()
        nll += F.cross_entropy(logits, tgt_gpu[c0:c1], reduction="sum").item()
        del logits
    del w
    return nll

def apply_rope_vec(v_pre, cos, sin):
    # v_pre: (n_kv, d), cos/sin: (T, d) -> (n_kv, T, d)
    h = v_pre.shape[-1] // 2
    vx, vy = v_pre[:, None, :h], v_pre[:, None, h:]
    c, s = cos[None, :, :h], sin[None, :, :h]
    return torch.cat([vx * c - vy * s, vy * c + vx * s], dim=-1)

def inv_rope_seq(k_post, cos, sin):
    # Exact inverse RoPE: R(-theta * t) @ k_post
    # k_post: (n_kv, T, d), cos/sin: (T, d) -> (n_kv, T, d)
    h = k_post.shape[-1] // 2
    kx, ky = k_post[..., :h], k_post[..., h:]
    c, s = cos[None, :, :h], sin[None, :, :h]
    return torch.cat([kx * c + ky * s, ky * c - kx * s], dim=-1)

def keep_top_r_pairs(mu_pre: torch.Tensor, top_r: int) -> torch.Tensor:
    """Zeroes all but the top_r RoPE pairs (by pair L2 norm) per KV head."""
    n_kv, d = mu_pre.shape
    h = d // 2
    if top_r <= 0 or top_r >= h:
        return mu_pre
    mx, my = mu_pre[:, :h], mu_pre[:, h:]
    pnorm = mx * mx + my * my  # (n_kv, h)
    idx = torch.topk(pnorm, k=top_r, dim=-1).indices  # (n_kv, top_r)
    mask = torch.zeros_like(pnorm)
    mask.scatter_(1, idx, 1.0)
    return torch.cat([mx * mask, my * mask], dim=-1)

@torch.no_grad()
def eval_method(model, val_seqs, k_post_m, k_pre_m, v_m, mode: str, bits: int, top_r: int = 64, online_prefix: int = 0):
    """
    online_prefix: if > 0, estimates mu_pre & mu_v online from ONLY tokens [1:online_prefix]
                   (simulating real prefill -> decode with zero future leakage!!).
                   If 0, uses full prompt tokens [1:T] (standard prefill of length T).
    """
    d = model.config.hidden_size // model.config.num_attention_heads
    L = len(model.model.layers)
    H_list = [make_hadamard(d, seed=1000 + l, device="cuda") for l in range(L)]
    H_qjl_list = [make_hadamard(d, seed=5000 + l, device="cuda") for l in range(L)]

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
        xf = x[0].float()  # (n_kv, T, d)
        n_kv, T, _ = xf.shape
        H = H_list[li]
        out = xf.clone()
        sub = xf[:, 1:, :]  # Token 0 (BOS) preserved FP16 fairly across EVERY method!

        if mode == "rht_unif32":
            out[:, 1:, :] = quant_uniform_blk32(sub @ H.t(), bits) @ H
        elif mode == "rht_lloyd":
            out[:, 1:, :] = quant_lloyd_vec(sub @ H.t(), bits, d) @ H
        elif mode == "turboquant_prod":
            if is_k:
                out[:, 1:, :] = quant_turboquant_prod(sub @ H.t(), bits, H_qjl_list[li]) @ H
            else:
                # TurboQuant uses MSE-only (Lloyd) on V and prod (MSE+QJL) on K!
                out[:, 1:, :] = quant_lloyd_vec(sub @ H.t(), bits, d) @ H
        elif mode == "rrc_kv":
            mu = (k_post_m[li] if is_k else v_m[li]).to(xf.device)[:, None, :]
            out[:, 1:, :] = quant_lloyd_vec((sub - mu) @ H.t(), bits, d) @ H + mu
        elif mode in ("demod_cal", "demod_online", "demod_online_unif32"):
            use_unif = (mode == "demod_online_unif32")
            if is_k:
                cos, sin = get_rot(T, xf.device, x.dtype)
                if mode == "demod_cal":
                    mu_pre = k_pre_m[li].to(xf.device)
                else:
                    # Online zero-calibration estimate from pre-RoPE keys!
                    k_pre = inv_rope_seq(xf, cos, sin)
                    end_p = min(online_prefix, T) if online_prefix > 0 else T
                    mu_pre = k_pre[:, 1:end_p, :].mean(dim=1)
                mu_pre = keep_top_r_pairs(mu_pre, top_r)
                mu_rot = apply_rope_vec(mu_pre, cos, sin)[:, 1:, :]
                res = sub - mu_rot
                if use_unif:
                    out[:, 1:, :] = quant_uniform_blk32(res @ H.t(), bits) @ H + mu_rot
                else:
                    out[:, 1:, :] = quant_lloyd_vec(res @ H.t(), bits, d) @ H + mu_rot
            else:
                if mode == "demod_cal":
                    mu_v = v_m[li].to(xf.device)[:, None, :]
                else:
                    end_p = min(online_prefix, T) if online_prefix > 0 else T
                    mu_v = xf[:, 1:end_p, :].mean(dim=1, keepdim=True)
                res = sub - mu_v
                if use_unif:
                    out[:, 1:, :] = quant_uniform_blk32(res @ H.t(), bits) @ H + mu_v
                else:
                    out[:, 1:, :] = quant_lloyd_vec(res @ H.t(), bits, d) @ H + mu_v
        else:
            raise ValueError(mode)
        return out.unsqueeze(0).to(x.dtype)

    def hook(self, k, v, li, cache_kwargs=None):
        return orig_update(self, q_tensor(k, li, True), q_tensor(v, li, False), li, cache_kwargs)

    DynamicCache.update = hook
    nll, ntok = 0.0, 0
    emb_dev = model.model.embed_tokens.weight.device
    lm_on_cpu = (model.lm_head.weight.device.type == "cpu")
    try:
        for s in val_seqs:
            cache = DynamicCache()
            emb = model.model.embed_tokens(s.unsqueeze(0).to(emb_dev)).cuda()
            hid = model.model(inputs_embeds=emb, past_key_values=cache, use_cache=True).last_hidden_state[0, :-1]
            del cache, emb
            tgt = s[1:].cuda()
            if lm_on_cpu:
                nll += gpu_ce_loss(hid, tgt, model.lm_head.weight)
            else:
                for c0 in range(0, hid.shape[0], 256):
                    c1 = min(c0 + 256, hid.shape[0])
                    nll += F.cross_entropy(model.lm_head(hid[c0:c1]).float(), tgt[c0:c1], reduction="sum").item()
            ntok += tgt.numel()
            del hid
    finally:
        DynamicCache.update = orig_update
    return math.exp(nll / ntok)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen25_1.5b", choices=list(MODEL_MAP.keys()))
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--n_val", type=int, default=4)
    args = ap.parse_args()

    path, layout = MODEL_MAP[args.model]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16)
    tied = (model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr())
    if not tied:
        model.model.embed_tokens.cpu()
        model.lm_head.cpu()
    else:
        model.model.embed_tokens.cuda()
    model.model.layers.cuda()
    model.model.norm.cuda()
    model.model.rotary_emb.cuda()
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
    torch.cuda.empty_cache()

    # Check carrier sparsity! What fraction of ||mu_pre||^2 is in top-8, top-16, top-32 RoPE pairs?
    e_all, e8, e16, e32 = 0.0, 0.0, 0.0, 0.0
    for mp in k_pre_m:
        h = mp.shape[-1] // 2
        pn = (mp[:, :h]**2 + mp[:, h:]**2).sort(dim=-1, descending=True).values
        e_all += pn.sum().item()
        e8 += pn[:, :8].sum().item()
        e16 += pn[:, :16].sum().item()
        e32 += pn[:, :32].sum().item()

    print(f"\n================================================================================")
    print(f"MODEL: {args.model} (layout={layout}, seq_len={args.seq_len}, n_val={args.n_val}, fair BOS-keep=ALL)")
    print(f"Pre-RoPE Carrier Energy Concentration: top-8={e8/e_all*100:.1f}% | top-16={e16/e_all*100:.1f}% | top-32={e32/e_all*100:.1f}%")
    print(f"================================================================================")

    fp = eval_method(model, val_seqs, k_post_m, k_pre_m, v_m, "fp16", 16)
    print(f"  FP16 Baseline PPL: {fp:.4f}")

    for bits in [2, 3, 4]:
        print(f"  --- {bits}-BIT KV CACHE (K+V, ALL methods keep BOS=token 0) ---")
        configs = [
            ("rht_unif32",          64, 0,   f"RHT + Unif32 [llama.cpp PR21038] ({bits}b)"),
            ("rht_lloyd",           64, 0,   f"RHT + Lloyd-Max [PolarQuant/TQ-MSE] ({bits}b)"),
            ("turboquant_prod",     64, 0,   f"RHT + Lloyd + QJL-1b [TurboQuant] ({bits}b)"),
            ("rrc_kv",              64, 0,   f"GlobalPostMean + RHT + Lloyd [RRC-KV] ({bits}b)"),
            ("demod_cal",           64, 0,   f"RoPE-Demod(Cal, r=64) + RHT + Lloyd [OURS] ({bits}b)"),
            ("demod_online",        64, 128, f"RoPE-Demod(Online128, r=64) + Lloyd [OURS] ({bits}b)"),
            ("demod_online",        16, 128, f"RoPE-Demod(Online128, r=16) + Lloyd [OURS] ({bits}b)"),
            ("demod_online",         8, 128, f"RoPE-Demod(Online128, r=8)  + Lloyd [OURS] ({bits}b)"),
            ("demod_online_unif32", 16, 128, f"RoPE-Demod(Online128, r=16) + Unif32 [OURS] ({bits}b)"),
        ]
        for mode, r, pref, lbl in configs:
            p = eval_method(model, val_seqs, k_post_m, k_pre_m, v_m, mode, bits, top_r=r, online_prefix=pref)
            print(f"    {lbl:54s}: {p:9.4f}  ({(p/fp-1)*100:+8.3f}%)")

if __name__ == "__main__":
    main()
