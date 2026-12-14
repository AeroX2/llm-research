# RoPE-Demod + Native `KV3_0` / `KV2_0`: Online Helical Carrier-Demodulated Post-RoPE KV Cache Quantization

> **Prior-Art Attribution:** Independently preceded in positional carrier decomposition (removing the per-head pre-RoPE carrier and regenerating its attention-score contribution during decode) by **Luo et al., *"CarrierKV: An Edge LLM Accelerator with Positional Carrier Decomposition for Low-Bit KV Cache"*** (**arXiv:2611.26857**, November 2026). Full credit for positional carrier decomposition belongs to the CarrierKV authors; our work contributes an independent pure-software GPU implementation inside `llama.cpp` FlashAttention (`fattn-vec.cuh`) with 4-VGPR in-register recurrence, zero-calibration online estimation, `dp4a` `KV3_0`/`KV2_0` Lloyd-Max formats, and `1B → 35B` GPU evaluation.

**Hardware:** AMD Radeon VII (`gfx906`, 16 GiB HBM2, ROCm/HIP)  
**Native Engine:** Isolated `llama.cpp` fork ([`/home/james/stochastic/llama-ropedemod`](file:///home/james/stochastic/llama-ropedemod), base commit `a07831a`, Nov 2026 mainline including PR #21038 Hadamard KV rotation; `26 modified files (+1,321/-37)` + `4 new files (+525 lines)`)  
**Build Directory:** [`/home/james/stochastic/build-ropedemod`](file:///home/james/stochastic/build-ropedemod) (`llama-bench`, `llama-completion`, `llama-perplexity`, `llama-server`)  
**Frozen Binary Provenance (All Core Tables 1–3, Native Ablation, 2×2 Factorial, Decode Parity, & 95/95 Unit Suite):**
- `git_head`: `a07831a0081f00077b3cf676514c45e34167126c`
- `git_diff_sha256`: `19b46ff85dbdf48f07ca2547dc7acf9b37efb67d6cd1b1b13fb7ccb18745846d` (`26 files changed, 1321 insertions(+), 37 deletions(-)`)
- **Untracked source files SHA256:**
  - `rope-demod.cu`: `258ee31255d7f6d6803d11cc107e48e1f240d89c6c8e93197d1a5b80bb14129d`
  - `rope-demod.cuh`: `4e6aff910412e39ee69a6e952ca24590a10364ab6b3e3dede5929183ae024125`
  - `fattn-vec-instance-kv2_0-kv2_0.cu`: `856094c18471d950b3007e887b9fa8bfd424a240c2b722319bcd86320695223b`
  - `fattn-vec-instance-kv3_0-kv3_0.cu`: `0ec8d1bdc38019157a4a30519a0a79e648283c2a361741d8eb86e0e808c8eef5`
- **Shared libraries SHA256 (where all GGML/HIP/llama code resides):**
  - `libggml-hip.so`: `cc0d1e7dcfc81e6f4691fd3a63f5ff03b19decdbc7c582cf33d1756048335c04`
  - `libllama.so`: `ce8ba1c4b4909217b6b3985da49036457db9b2ef030776b814760d5d5f6a0c8d`
  - `libggml-cpu.so`: `d85967e6d8bbf58131c2fcf498f4332f1a98f9ae3c77580ed87da4ef79e09037`
  - `libggml-base.so`: `cbf6824672e05ef255f3f3a154d183bcc65a7228da0697d11a0d9af8936c9424`
  - `libggml.so`: `6943372e759c7a82b2e22874b5d18ba96ae90160e6d68c5dc01e38523ef0687c`
- **Launcher executables SHA256:** `llama-perplexity` (`5270fbf9080a1777bba589414e04989fcc8a942d7b3a4c3f0a9fdda40bbcd120`), `llama-bench` (`dcf5df2b572c24e58c200e4415c2a7d012994a3ac27d747ba8e736f469cac678`), `llama-server` (`e271d3f6957dc4ed91bb999f2a95cdfb3bb6a5cb8f2715e389b9f78ecf4c0858`), `llama-completion` (`5f3f75b8214f64ade3301f9d862a29701a10bd145a9f2e62a36cd3105d953308`).
- Verified via [`experiments/kvfold/audit_report_numbers.py`](file:///home/james/stochastic/experiments/kvfold/audit_report_numbers.py) (automated Markdown-table + provenance parity audit against all JSON outputs).

---

## 1. Executive Summary

We discover and natively implement **RoPE-Demod** (Online Helical Carrier-Demodulated Post-RoPE KV Cache) paired with two hardware-accelerated (`dp4a` / `v_dot4_i32_i8`) Gaussian Lloyd-Max GGML KV cache formats: **`KV3_0` (`3.25 bpw`, `4.92×` raw KV VRAM reduction)** and **`KV2_0` (`2.25 bpw`, `7.11×` raw KV VRAM reduction)**.

### Core Finding & Novelty
Every Transformer's pre-RoPE key projection contains a large static carrier mean $\mu_{\text{pre}} \in \mathbb{R}^d$—not only in models with explicit `k_proj.bias` (`Qwen2.5-1.5B`: $|\mu_{\text{pre}}|_{\max} = 50.9$ vs $\sigma_{\max} = 3.0$), but also in bias-free models (`Llama-3.1-8B`: $|\mu_{\text{pre}}|_{\max} = 27.7$ vs $\sigma_{\max} = 6.4$; `SmolLM2-1.7B`: $54\%$ RMS reduction). After RoPE, this static vector traces a high-energy helical trajectory $R(\omega t)\mu_{\text{pre}}$:

$$k_t = R(\omega t)\mu_{\text{pre}} + R(\omega t)\bigl(k_{\text{pre}, t} - \mu_{\text{pre}}\bigr)$$

1. **Why orthogonal-rotation SOTA fails or wastes bits (`QuaRot`, `PolarQuant` AISTATS 2026, `TurboQuant` ICLR 2026, `llama.cpp` PR #21038):** Orthogonal Walsh-Hadamard rotation $H_d$ preserves L2 norm ($\|H_d k_t\|_2^2 = \|\mu_{\text{pre}}\|_2^2 + \|\delta k_{\text{pre},t}\|_2^2$), spending 70–96% of quantizer dynamic range encoding the deterministic helical carrier. On **pristine unmodified mainline Nov 2026 `llama.cpp` (`a07831a`, 0 edits, PR #21038 Hadamard ON)**, `Qwen2.5-7B-Instruct Q4_K_M` with `-ctk q4_0 -ctv q4_0` collapses to **1,992.45 PPL** (`Qwen2.5-1.5B`: **3,361.79 PPL**); on the matching fork `RD=0` build (`1,987.57` PPL), `Qwen2.5-7B` drops to **3.0% GSM8K**, **19.0% ARC-Challenge**, and **0/20 NIAH**.
2. **Why global post-RoPE centering (`RRC-KV` / `ZenMargin`) degrades with context length:** Subtracting a static post-RoPE mean $\bar{k}$ misses mid/high-frequency RoPE pairs where $R(\omega_i t)\mu_{\text{pre},i}$ rotates around the origin, drifting out of phase as $t$ grows (on `Qwen2.5-1.5B` 2-bit strictly causal post-128 PPL, `RRC-KV` degrades from `+58.98%` at 1K to `+104.15%` at 8K across $n=4$ sequences, while `RoPE-Demod` stays nearly flat at `+25.53% -> +27.28%`).
3. **Why pre-RoPE caching (`KVQuant` / `TaDA`) is slow at decode:** Caching pre-RoPE keys requires per-token RoPE application on every dequantized key during decode and is incompatible with post-RoPE Hadamard and fast `dp4a` FlashAttention.
4. **How `RoPE-Demod` + PR #21038 Hadamard solves all three simultaneously (Default Mode: K-Carrier + Token-0 BOS Keep, `v_mu` OFF):**
   - **100% Online, Zero Offline Calibration:** Estimates $\mu_{\text{pre}}$ from prefill tokens `1..min(P, 128)-1` (total state overhead: `0.328 MiB` on `Qwen2.5-7B`, `0.750 MiB` on `Llama-3.1-8B` — constant with respect to context length). Value-mean (`v_mu`) centering is **OFF by default** (opt-in via `LLAMA_KV_ROPE_DEMOD_VMU=1`), because ablation showed `v_mu` hurts on 14/18 native cells (while still slightly helping both Qwen `kv2_0` cells in §8.1) and adds per-layer `k_rope_demod_add_vmu` latency.
   - **Token-0 Sink Preservation & Synergy:** Preserves token `0` (`k_bos_rot`, `v_bos_rot`) in FP32 inside the tiny per-layer state buffer (`24 KB/layer` for 8 KV heads). Native 5-way ablation (Section 8.1) proves that on `Qwen2.5`, K-carrier demodulation *alone* (`k_only_no_bos`) prevents collapse (`5.652` PPL on 7B `kv3_0` vs `24,642` for `bos_only` and `8,166` for `rd0`, while adding BOS keep further improves `kv2_0` from `+37.0% -> +27.0%` on 1.5B), whereas on `Llama-3.1-8B` the two exhibit strong super-additive synergy (`kv2_0`: `rd0` `+64.5%`, `bos_only` `+55.6%`, `k_only` `+49.4%` vs combined `+15.7%`).
   - **Post-RoPE Residual Storage + Essential Hadamard Synergy:** Subtracts $\mu_{\text{pre}}$ *before* RoPE, then applies standard RoPE + PR #21038 Sylvester Hadamard (`FWHT`) and stores the low-variance residual in `Q4_0`, `KV3_0`, or `KV2_0`. As our 2×2 factorial (§8.4) proves, **both** stages are essential at 2–3 bits: without Hadamard, `RoPE-Demod` alone still suffers `101.2` / `1,209.2` PPL on `Qwen2.5-1.5B kv3_0`/`kv2_0`, whereas combining Hadamard + `RoPE-Demod` yields `7.752` / `9.400`.
   - **Zero-HBM-Read Exact Analytical Logit Restoration:** Inside `flash_attn_ext_vec` ([`fattn-vec.cuh`](file:///home/james/stochastic/llama-ropedemod/ggml/src/ggml-cuda/fattn-vec.cuh)), the exact carrier inner product
     $$C_m(t) = s \cdot q_m^T R(\omega t)\mu_{\text{pre}} = \sum_{p=0}^{D/2-1} \bigl(\alpha_{m,p}\cos(\omega_p t) + \beta_{m,p}\sin(\omega_p t)\bigr)$$
     is evaluated via a **4-VGPR in-register tile recurrence** (exact `sincosf(omega_p * t_grp0)` at each tile start + unit complex stepping across the tile's `nthreads_KQ` rows, summed for free by `warp_reduce_sum<nthreads_KQ>` — **0 extra HBM2 reads per KV token**, `<0.25%` relative error verified on true `fattn-vec` up to `T=131,072` standard RoPE & YaRN, and compile-time specialized via `enable_rope_demod` so `RD=0` matches pristine `a07831a` throughput within measurement noise).

### Headline Results at a Glance (Frozen Binary, Default `no_vmu`)
- **Verified Teacher-Forced Logit Parity & Honest Greedy Decode Parity (`results_kernels_unit.json`, `results_decode_parity_all.json`):**
  - On all 4 standard Transformers tested in `libllama` (`Qwen2.5-7B`, `Llama-3.1-8B`, `Mistral-7B`, `Ministral-3-8B`), teacher-forced `F16` (`RD=1` vs `RD=0`, `T ≈ 595 + 12` steps) achieves **`0/12` top-1 flips** and `KL = 3.8e-5` to `2.0e-3` (pure FP16 mantissa rounding of the carrier). Native `llama-perplexity` FP16 parity holds within `-0.056%` to `+0.008%` across all 4 models at `c=2048` and `c=4096`.
  - On free-running 32-token greedy decoding across **all 8 active models** (`results_decode_parity_all.json`, `short/long × f16/q8` = 4 checks per model; F16 `RD=1` vs `RD=0` exact match on `10/16` prompts): `Mistral-7B` `4/4`, `Llama-3.2-1B-BF16` `4/4`, `Llama-3.1-8B` `3/4`, `Ministral-3-8B` `3/4`, `Qwen3.8-27B` `3/4`, `Qwen2.5-Coder-14B` `2/4`, `Qwen2.5-7B` `1/4` (`long f16_rd1` matches `q8_rd1` identically while differing from `f16_rd0` at a near-tie word), and `Qwen3-Coder-30B-A3B` `0/4` — all producing coherent, semantically equivalent responses (whereas `Qwen2.5-7B q4_0 rd0` outputs `"the key and and keykey key..."` gibberish and `q4_0 rd1` outputs coherent prose).
- **Complete Rescue of Mainline `llama.cpp` `Q4_0` on `Qwen2.5-7B-Instruct`:**
  - Stock `q4_0` (PR #21038): `1,987.57` PPL | **3.0% GSM8K** | **19.0% ARC** | **0/10 8K NIAH** | **0/10 16K NIAH**.
  - **`RoPE-Demod q4_0` (`4.50 bpw`, `3.55×` KV VRAM savings):** `6.5082` PPL (`+0.73%`) | **83.0% GSM8K** (vs 78.0% F16, $p=0.23, p_{\text{Holm}}=1.00$; vs 3.0% `rd0`, $p_{\text{Holm}}<10^{-20}$) | **91.0% ARC** (vs 92.5% F16, $p=0.25, p_{\text{Holm}}=1.00$) | **10/10 8K NIAH** | **10/10 16K NIAH**.
- **Near-Lossless `3.25 bpw` (`KV3_0`, `4.92×` KV VRAM savings) Across Both Families:**
  - `Qwen2.5-7B-Instruct`: `6.6180` PPL (`+2.43%`), **74.0% GSM8K** (vs 78.0% F16, $p=0.34, p_{\text{Holm}}=1.00$), **91.0% ARC** (vs 92.5% F16, $p=0.38, p_{\text{Holm}}=1.00$), **10/10 8K & 10/10 16K NIAH** (no statistically significant task degradation detected vs F16 at $n=100/200$).
  - `Llama-3.1-8B-Instruct` (no `k_proj.bias`): `6.7300` PPL (`+2.76%`), **80.0% GSM8K** (vs 84.0% F16, $p=0.22, p_{\text{Holm}}=1.00$), **79.0% ARC** (vs 79.5% F16, $p=1.00, p_{\text{Holm}}=1.00$), **10/10 8K & 10/10 16K NIAH**.
- **Ultra-Low-Bit `2.25 bpw` (`KV2_0`, `7.10×` KV VRAM savings):**
  - Fits **128K context (`131,072` tokens)** on `Llama-3.1-8B-Q4_K_M` in **`2,304 MiB`** KV VRAM (where `F16` OOMs on our 16 GiB Radeon VII), achieves **19/20 (Qwen2.5-7B) and 20/20 (Llama-3.1-8B)** on 8K/16K NIAH, and boosts `Llama-3.1-8B` `KV2_0` over `RD=0` by **+23.0 pts on GSM8K** (`46% -> 69%`, $p=6.6\times 10^{-5}, p_{\text{Holm}}=0.00033$) and **+26.5 pts on ARC-Challenge** (`44.5% -> 71.0%`, $p<10^{-10}, p_{\text{Holm}}<10^{-10}$).
- **Honest Decode Throughput Accounting (Same-Quantizer `RD=1` vs `RD=0` at 32K, Radeon VII):**
  - Dropping `v_mu` as default eliminated `k_rope_demod_add_vmu` and cut `RoPE-Demod`'s decode cost dramatically: relative to the *same* quantizer at `RD=0` at 32K depth, `RD=1` adds only **`-10.9%` to `-14.8%`** throughput overhead on `kv3_0`, **`-16.0%` to `-16.5%`** on `kv2_0`, and **`-21.7%` to `-22.5%`** on `q4_0` (while `RD=0` matches pristine `a07831a` within `~0.8%`). On `Qwen2.5-7B` (`GQA=7`), `RoPE-Demod` still runs **+30.9% to +77.2% faster than `f16`** and **+29.5% to +75.3% faster than `q8_0`** at 32K; on `Llama-3.1-8B` (`GQA=4`), it runs **+39.9% to +102.1% faster than `q8_0`** while trading raw speed vs `f16` GQA-4 tile attention (`0.40×–0.58×`).
- **Fair SOTA Comparison (`bench_sota_scaling_fair.py`, including `[b+1, b-1, ...]` PolarQuant & Fixed KIVI `g64`/`R128`):**
  - **Apples-to-apples zero-buffer (`R = 0`, 100% of tokens quantized except token 0):** At **2-bit** (`2.25 bpw`, strictly causal post-128 PPL, `n=4`), `RoPE-Demod` strictly beats **all 6 zero-buffer baselines** (`Sylvester+Unif32`, `KIVI g64` without zero-padding, `[3,1,1,1,1,1]` `PolarQuant`, `TurboQuant-MSE g64`, `TurboQuant-prod`, and `RRC-KV g64`) on **100% of models and context lengths (`1K–8K` Qwen2.5-1.5B, `1K–4K` Llama-3.1-8B, `2K` SmolLM2-1.7B)** — cutting 2-bit PPL error vs zero-buffer `KIVI g64` (`2.50 bpw`) by `3.2×–4.0×` on `Qwen2.5-1.5B`, `1.9×` on `SmolLM2-1.7B`, and `1.5×–1.6×` on `Llama-3.1-8B`.
  - At **3-bit zero-buffer**, `RoPE-Demod` (`3.25 bpw`) beats all 5 rotation/centering baselines on 100% of cells and beats or stays within `0.15–0.86 pp` of `KIVI g64` (`3.50 bpw`) while using `0.25 bpw` less memory and standard per-token contiguous KV layout.
  - **Orthogonal sliding FP16 recent-128 window (`KIVI R128`, true 128-token sliding window):** Keeping the most recent 128 tokens unquantized in FP16 yields much lower short-range WikiText-2 PPL (`+4.0%–6.8%` at 2-bit on `Qwen2.5-1.5B`, `+2.0%–2.8%` on `Llama-3.1-8B`) because local 128-token context dominates LM next-token loss; such a recent-token FP16 window is orthogonal and can also be paired with `RoPE-Demod`.

---

## 2. Native `llama.cpp` Implementation Summary

Modified/added files in [`/home/james/stochastic/llama-ropedemod`](file:///home/james/stochastic/llama-ropedemod) (`26 modified files, +1,321/-37` + `4 new files, +525 lines`):
- **New GGML Quantizers (`GGML_TYPE_KV3_0`, `GGML_TYPE_KV2_0`):**
  - Block size `QK = 64` (supports GPU FA head dims $D \in \{64, 128, 256\}$).
  - `block_kv2_0` (`18 bytes` / 64 elems = **`2.25 bpw`**): `fp16` RMS scale + 16B packed 2-bit indices for int8-scaled Gaussian Lloyd-Max centroids `{-100, -30, +30, +100} * 0.015104176`.
  - `block_kv3_0` (`26 bytes` / 64 elems = **`3.25 bpw`**): `fp16` RMS scale + 24B packed 3-bit indices (`2+1` bitplanes) for int8-scaled 8-level Lloyd-Max centroids `{-127, -79, -45, -14, +14, +45, +79, +127} * (2.1519927 / 127)`.
  - Portable `dp4a` FlashAttention vector dot-product kernels (`vec_dot_fattn_vec_KQ_kv{2,3}_0`) in [`fattn-common.cuh`](file:///home/james/stochastic/llama-ropedemod/ggml/src/ggml-cuda/fattn-common.cuh) using flattened `D/4` indexing (OOB-safe across AMD ROCm HIP and NVIDIA CUDA), CPU `from_float` wired to `quantize_row_kv{2,3}_0_ref` in [`ggml-cpu.c`](file:///home/james/stochastic/llama-ropedemod/ggml/src/ggml-cpu/ggml-cpu.c), and clean startup rejection if `KV2_0`/`KV3_0` is requested without `-fa on` or GPU KV offload ([`llama-kv-cache.cpp`](file:///home/james/stochastic/llama-ropedemod/src/llama-kv-cache.cpp)).
- **Online `RoPE-Demod` (`LLAMA_KV_ROPE_DEMOD=1`):**
  - Env flags parsed once in `llama_kv_cache` constructor (zero hot-path `getenv` calls): `LLAMA_KV_ROPE_DEMOD=1` (default `rd_flags=0x3`: K-carrier + BOS keep, `v_mu` OFF), `LLAMA_KV_ROPE_DEMOD_VMU=1` (opt-in legacy `v_mu`), and `LLAMA_KV_ROPE_DEMOD_MODE={0,1,2}` (`0=full`, `1=bos_only`, `2=k_only_no_bos` for native ablation).
  - `GGML_OP_ROPE_DEMOD` (`PREP_KV`, `PREP_Q`, `ADD_VMU`) + prefill F16 reconstruction kernel in [`rope-demod.cu`](file:///home/james/stochastic/llama-ropedemod/ggml/src/ggml-cuda/rope-demod.cu) & [`rope-demod.cuh`](file:///home/james/stochastic/llama-ropedemod/ggml/src/ggml-cuda/rope-demod.cuh).
  - Per-layer `demod_state` buffer `[D, n_kv_heads, 6]` FP32 managed in [`llama-kv-cache.cpp`](file:///home/james/stochastic/llama-ropedemod/src/llama-kv-cache.cpp), restricted to GPU FA head dims $D \in \{64, 128, 256\}$ and `rope_sections[3] == 0`, with explicit CPU FA assert in [`ggml-cpu/ops.cpp`](file:///home/james/stochastic/llama-ropedemod/ggml/src/ggml-cpu/ops.cpp).
  - **Hardened Runtime & Serialization Guards:**
    - Host-side `rope_demod_seq_active` tracking across `prepare()`/`apply_ubatch()`/`find_slot()` rejects follow-up non-identity position gaps (`cell != pos`) and multi-batch M-RoPE text-then-image transitions cleanly (`return {}` -> `llama_decode != 0`).
    - Rejects non-suffix `seq_rm` (middle-hole / partial-prefix); safely ignores `seq_add`/`seq_div` without `GGML_ABORT`; logs a warning once if a sequence starts with `< 8` tokens.
    - Versioned session serialization in `state_write_data`/`state_read_data` encodes magic `0x52440000 | (rd_flags << 8) | (active << 15)` into the `v_trans` header word — preserving 100% stock compatibility when `RD=0` while cleanly rejecting `RD=1 <-> RD=0` or flag-mismatched restores (`return false`).
    - Explicit DAG dependency `rd_carrier_ab->src[2] = prep_kv` in [`llama-graph.cpp`](file:///home/james/stochastic/llama-ropedemod/src/llama-graph.cpp) and compile-time specialized `enable_rope_demod` 4-VGPR decode path in [`fattn-vec.cuh`](file:///home/james/stochastic/llama-ropedemod/ggml/src/ggml-cuda/fattn-vec.cuh).

---

## 3. Native 4-Model Perplexity Results (`llama-perplexity`, WikiText-2 Test, Frozen Binary)

Source JSON: [`results_native_ppl_all.json`](file:///home/james/stochastic/experiments/kvfold/results_native_ppl_all.json) | Script: [`bench_native_ppl_all.py`](file:///home/james/stochastic/experiments/kvfold/bench_native_ppl_all.py)  
*(Note: `llama-perplexity` processes 32,768 total tokens per run and scores NLL on the second half of each context window: **16,368 scored tokens** at `c=2048 × 16 chunks` and **16,376 scored tokens** at `c=4096 × 8 chunks`. All `RD=1` runs use the frozen default `no_vmu` configuration.)*

### Table 1A: `c = 2048`, 16 chunks (`32,768` processed / `16,368` scored tokens)
| Model (`Q4_K_M`) | `f16` (`RD=0`) | `f16` (`RD=1` Parity) | `q8_0` (`RD=0`) | `q4_0` (`RD=0`, PR#21038) | **`q4_0` (`RD=1`)** | `kv3_0` (`RD=0`) | **`kv3_0` (`RD=1`)** | `kv2_0` (`RD=0`) | **`kv2_0` (`RD=1`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** | 8.2606 | 8.2560 (-0.06%) | 8.2659 (+0.06%) | 3,361.57 (+40,594%) | **8.3369 (+0.92%)** | 29,732.0 (+359,825%) | **8.6462 (+4.67%)** | 13,877.5 (+167,896%) | **10.4344 (+26.32%)** |
| **Qwen2.5-7B-Inst** | 6.4611 | 6.4590 (-0.03%) | 6.4673 (+0.10%) | 1,987.57 (+30,662%) | **6.5082 (+0.73%)** | 10,590.0 (+163,804%) | **6.6180 (+2.43%)** | 16,250.7 (+251,417%) | **7.4121 (+14.72%)** |
| **Llama-3.1-8B-Inst** | 6.5490 | 6.5490 (+0.00%) | 6.5491 (+0.00%) | 6.6320 (+1.27%) | **6.5859 (+0.56%)** | 7.0326 (+7.38%) | **6.7300 (+2.76%)** | 10.5495 (+61.09%) | **7.5693 (+15.58%)** |
| **Mistral-7B-Inst** | 5.4008 | 5.4001 (-0.01%) | 5.4011 (+0.01%) | 5.4189 (+0.34%) | **5.4079 (+0.13%)** | 5.5261 (+2.32%) | **5.4613 (+1.12%)** | 6.4057 (+18.61%) | **5.7933 (+7.27%)** |

### Table 1B: `c = 4096`, 8 chunks (`32,768` processed / `16,376` scored tokens)
| Model (`Q4_K_M`) | `f16` (`RD=0`) | `f16` (`RD=1` Parity) | `q8_0` (`RD=0`) | `q4_0` (`RD=0`, PR#21038) | **`q4_0` (`RD=1`)** | `kv3_0` (`RD=0`) | **`kv3_0` (`RD=1`)** | `kv2_0` (`RD=0`) | **`kv2_0` (`RD=1`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** | 8.3306 | 8.3299 (-0.01%) | 8.3387 (+0.10%) | 4,190.48 (+50,202%) | **8.4206 (+1.08%)** | 60,090.8 (+721,226%) | **8.7249 (+4.73%)** | 18,017.0 (+216,175%) | **10.4789 (+25.79%)** |
| **Qwen2.5-7B-Inst** | 6.4304 | 6.4269 (-0.05%) | 6.4318 (+0.02%) | 2,643.69 (+41,012%) | **6.4767 (+0.72%)** | 8,744.15 (+135,881%) | **6.6135 (+2.85%)** | 18,724.3 (+291,084%) | **7.4076 (+15.20%)** |
| **Llama-3.1-8B-Inst** | 6.6821 | 6.6816 (-0.01%) | 6.6859 (+0.06%) | 6.7815 (+1.49%) | **6.7204 (+0.57%)** | 7.2068 (+7.85%) | **6.8655 (+2.75%)** | 11.0735 (+65.72%) | **7.7414 (+15.85%)** |
| **Mistral-7B-Inst** | 5.2641 | 5.2645 (+0.01%) | 5.2661 (+0.04%) | 5.2955 (+0.60%) | **5.2855 (+0.41%)** | 5.3916 (+2.42%) | **5.3162 (+0.99%)** | 6.3279 (+20.21%) | **5.6155 (+6.67%)** |

On bias-free models at `c=4096`, `RoPE-Demod` cuts quantization PPL error by **61.5% / 65.0% / 75.9%** on `Llama-3.1-8B` and **31.8% / 59.1% / 67.0%** on `Mistral-7B` across `q4_0` / `kv3_0` / `kv2_0`.

---

## 4. Real Generative & Long-Context Retrieval Tasks (Native `llama-server`, Frozen Binary)

Source JSON: [`results_native_tasks.json`](file:///home/james/stochastic/experiments/kvfold/results_native_tasks.json) | Script: [`bench_native_tasks.py`](file:///home/james/stochastic/experiments/kvfold/bench_native_tasks.py)  
Greedy decoding (`temperature=0.0`, `cache_prompt=false`), exact Wilson 95% confidence intervals, exact paired two-sided binomial McNemar tests, and family-wise **Holm-Bonferroni** adjusted $p_{\text{Holm}}$ (`24` tests vs `f16_rd0`; `8` tests vs same-quant `rd0`). *(NIAH haystacks are deterministic WikiText-2 slices of `31,000` and `62,000` characters, corresponding to `~7.4K–8K` and `~14.8K–16K` tokens depending on tokenizer, across 5 insertion depths `10%–90%` × 2 seeds = 10 trials per length.)*

### Table 2A: `Qwen2.5-7B-Instruct Q4_K_M`
| Config | bpw | KV VRAM vs F16 | GSM8K (`n=100`, 95% CI) | McNemar vs F16 ($p$ / $p_{\text{Holm}}$) | ARC-Challenge (`n=200`, 95% CI) | McNemar vs F16 ($p$ / $p_{\text{Holm}}$) | 8K NIAH | 16K NIAH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `f16_rd0` (exact) | 16.00 | 1.00× | **78.0%** `[68.9, 85.0]` | — | **92.5%** `[88.0, 95.4]` | — | **10/10** | **10/10** |
| `q8_0_rd0` | 8.50 | 1.88× | 83.0% `[74.5, 89.1]` | `0.0625 / 1.00` | 92.5% `[88.0, 95.4]` | `1.0000 / 1.00` | 10/10 | 10/10 |
| `q4_0_rd0` (PR #21038) | 4.50 | 3.55× | 3.0% `[1.0, 8.5]` | `1.1e-21 / 2.4e-20` | 19.0% `[14.2, 25.0]` | `<1e-40 / <1e-40` | 0/10 | 0/10 |
| **`q4_0_rd1` (Ours)** | **4.50** | **3.55×** | **83.0%** `[74.5, 89.1]` | `0.2266 / 1.00` | **91.0%** `[86.2, 94.2]` | `0.2500 / 1.00` | **10/10** | **10/10** |
| **`kv3_0_rd1` (Ours)** | **3.25** | **4.92×** | **74.0%** `[64.6, 81.6]` | `0.3438 / 1.00` | **91.0%** `[86.2, 94.2]` | `0.3750 / 1.00` | **10/10** | **10/10** |
| **`kv2_0_rd1` (Ours)** | **2.25** | **7.09×** | **71.0%** `[61.5, 79.0]` | `0.1892 / 1.00` | **83.0%** `[77.2, 87.6]` | `2.1e-5 / 0.00042` | **9/10** | **10/10** |

*(Paired `q4_0_rd1` vs `q4_0_rd0`: GSM8K $p < 10^{-20}, p_{\text{Holm}} < 10^{-20}$; ARC $p < 10^{-40}, p_{\text{Holm}} < 10^{-40}$. Redundant `kv3_0_rd0`/`kv2_0_rd0` runs were skipped on Qwen2.5-7B since `q4_0_rd0` already collapses at 1,988 PPL / 3% GSM8K / 0% NIAH.)*

### Table 2B: `Llama-3.1-8B-Instruct Q4_K_M` (No `k_proj.bias`)
| Config | bpw | KV VRAM vs F16 | GSM8K (`n=100`, 95% CI) | McNemar vs F16 ($p$ / $p_{\text{Holm}}$) | ARC-Challenge (`n=200`, 95% CI) | McNemar vs F16 ($p$ / $p_{\text{Holm}}$) | 8K NIAH | 16K NIAH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `f16_rd0` (exact) | 16.00 | 1.00× | **84.0%** `[75.6, 89.9]` | — | **79.5%** `[73.4, 84.5]` | — | **10/10** | **10/10** |
| `q8_0_rd0` | 8.50 | 1.88× | 81.0% `[72.2, 87.5]` | `0.2500 / 1.00` | 80.0% `[73.9, 85.0]` | `1.0000 / 1.00` | 10/10 | 10/10 |
| `q4_0_rd0` (PR #21038) | 4.50 | 3.55× | 78.0% `[68.9, 85.0]` | `0.1094 / 1.00` | 80.0% `[73.9, 85.0]` | `1.0000 / 1.00` | 10/10 | 10/10 |
| **`q4_0_rd1` (Ours)** | **4.50** | **3.55×** | **82.0%** `[73.3, 88.3]` | `0.7266 / 1.00` | **81.0%** `[75.0, 85.8]` | `0.4531 / 1.00` | **10/10** | **10/10** |
| `kv3_0_rd0` | 3.25 | 4.92× | 78.0% `[68.9, 85.0]` | `0.1460 / 1.00` | 75.5% `[69.1, 80.9]` | `0.1686 / 1.00` | 10/10 | 10/10 |
| **`kv3_0_rd1` (Ours)** | **3.25** | **4.92×** | **80.0%** `[71.1, 86.7]` | `0.2188 / 1.00` | **79.0%** `[72.8, 84.1]` | `1.0000 / 1.00` | **10/10** | **10/10** |
| `kv2_0_rd0` | 2.25 | 7.10× | 46.0% `[36.6, 55.7]` | `7.3e-11 / 1.6e-9` | 44.5% `[37.8, 51.4]` | `<1e-10 / <1e-10` | 10/10 | 9/10 |
| **`kv2_0_rd1` (Ours)** | **2.25** | **7.10×** | **69.0%** `[59.4, 77.2]` | `0.0026 / 0.0494` | **71.0%** `[64.4, 76.9]` | `0.0095 / 0.1706` | **10/10** | **10/10** |

*(Paired `RD=1` vs `RD=0` on `Llama-3.1-8B`: at `2.25 bpw`, `kv2_0_rd1` delivers highly significant gains on GSM8K (`b=5, c=28, p=6.6e-5, p_Holm=0.00033`) and ARC-Challenge (`b=7, c=60, p<1e-10, p_Holm<1e-10`). At `3.25` and `4.50 bpw`, `RD=1` improves point estimates on all 4 cells (`+4 pp` / `+1 pp` on `q4_0`, `+2 pp` / `+3.5 pp` on `kv3_0`), though at $n=100/200$ these smaller deltas do not reach statistical significance ($p \ge 0.28$). Note also that non-significant $p > 0.05$ vs `f16_rd0` indicates no statistically detectable degradation at $n=100/200$, not proof of exact zero-gap equivalence.)*

---

## 5. Real-Hardware Throughput & Exact VRAM Capacity (AMD Radeon VII, Frozen Binary)

Source JSON: [`results_native_speed_vram.json`](file:///home/james/stochastic/experiments/kvfold/results_native_speed_vram.json) | Script: [`bench_native_speed_vram.py`](file:///home/james/stochastic/experiments/kvfold/bench_native_speed_vram.py)

### Table 3A: `llama-bench` Throughput (`-ngl 99 -fa 1 -p 512 -n 64 -r 2`)
*(Note: `state_write_data`/`state_read_data` serialize `demod_state` so every cached-depth rep at `d >= 4096` executes with `use_demod == true`; at `d = 0`, `n_tokens = 1 < 8` so `RoPE-Demod` is bypassed. Primary throughput comparison is **`RD=1` vs same-quant `RD=0` at 32K**; `vs q8_0` and `vs f16` are shown for system context.)*

| Model | Config | `pp512` (`d=0`) | `pp512` (`16K`) | `tg64` (`d=0`*) | `tg64` (`4K`) | `tg64` (`16K`) | `tg64` (`32K`) | **vs Same-Quant `RD=0` @32K** | vs `q8_0` @32K | vs `f16` @32K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B** | `f16_rd0` | 969.0 | 572.4 | 92.05 | 72.08 | 40.03 | 23.69 | — | -1.1% | 1.00× |
| | `q8_0_rd0` | 1012.3 | 589.4 | 88.25 | 65.87 | 38.25 | 23.95 | — | 1.00× | +1.1% |
| | `q4_0_rd0` *(collapsed)* | 1010.9 | 596.9 | 89.42 | 82.69 | 66.76 | 53.63 | 1.00× | *(unusable)* | *(unusable)* |
| | **`q4_0_rd1`** | 1001.6 | 586.0 | 88.41 | 74.88 | **56.04** | **41.98** | **-21.7%** | **+75.3%** | **+77.2%** |
| | `kv3_0_rd0` *(collapsed)* | 1006.4 | 596.2 | 82.48 | 69.42 | 48.85 | 34.81 | 1.00× | *(unusable)* | *(unusable)* |
| | **`kv3_0_rd1`** | 995.8 | 584.8 | 82.34 | 68.14 | **45.03** | **31.02** | **-10.9%** | **+29.5%** | **+30.9%** |
| | `kv2_0_rd0` *(collapsed)* | 1006.8 | 596.8 | 84.63 | 77.59 | 58.79 | 44.85 | 1.00× | *(unusable)* | *(unusable)* |
| | **`kv2_0_rd1`** | 997.1 | 584.8 | 84.65 | 70.44 | **51.45** | **37.68** | **-16.0%** | **+57.3%** | **+59.1%** |
| **Llama-3.1-8B** | `f16_rd0` | 906.8 | 512.1 | 92.89 | 85.71 | 72.69 | 61.05 | — | +246.3% | 1.00× |
| | `q8_0_rd0` | 911.1 | 496.0 | 87.50 | 57.99 | 29.55 | 17.63 | — | 1.00× | 0.29× |
| | `q4_0_rd0` | 910.3 | 505.1 | 88.55 | 78.15 | 60.54 | 45.96 | 1.00× | +160.7% | 0.75× |
| | **`q4_0_rd1`** | 900.5 | 487.3 | 86.96 | 72.29 | **50.29** | **35.63** | **-22.5%** | **+102.1%** | 0.58× |
| | `kv3_0_rd0` | 907.5 | 504.5 | 80.94 | 65.75 | 43.22 | 28.95 | 1.00× | +64.2% | 0.47× |
| | **`kv3_0_rd1`** | 897.2 | 486.5 | 80.84 | 61.02 | **37.91** | **24.66** | **-14.8%** | **+39.9%** | 0.40× |
| | `kv2_0_rd0` | 905.6 | 504.5 | 82.90 | 71.02 | 52.51 | 37.92 | 1.00× | +115.1% | 0.62× |
| | **`kv2_0_rd1`** | 897.1 | 486.3 | 82.97 | 68.08 | **45.84** | **31.66** | **-16.5%** | **+79.6%** | 0.52× |

*(Note: `LLAMA_KV_ROPE_DEMOD=1` also disables `fused_kv_rows` at context init, which accounts for the minor `0.9%–1.8%` `q4_0` difference at `d=0` where RoPE-Demod itself is bypassed. Pristine unmodified `a07831a` control in Section 8.2 confirms `RD=0` matches stock mainline within `~0.8%`: `Qwen2.5-7B q4_0` `67.35/54.11` vs `66.76/53.63`; `Llama-3.1-8B q4_0` `60.25/45.92` vs `60.54/45.96` at 16K/32K.)*

### Table 3B: Exact Native KV Subsystem VRAM & 128K Context Capacity (`131,072` Tokens)
| Model (`Q4_K_M`) | Config | KV Buffer @16K | KV Buffer @32K | KV Buffer @64K | KV Buffer @128K | Fixed Overhead (`rot + demod`) | 128K on 16 GiB Radeon VII |
|---|---|---:|---:|---:|---:|---:|---|
| **Llama-3.1-8B** | `f16_rd0` | 2,048.0 MiB | 4,096.0 MiB | 8,192.0 MiB | *(16,384 MiB)* | 0.00 MiB | **OOM / FAIL** |
| | `q8_0_rd0` | 1,088.0 MiB | 2,176.0 MiB | 4,352.0 MiB | 8,704.0 MiB | 2.50 MiB | OK |
| | **`q4_0_rd1`** | 576.0 MiB | 1,152.0 MiB | 2,304.0 MiB | **4,608.0 MiB** | 2.50 + 0.75 MiB | **OK (`3.55×` less VRAM)** |
| | **`kv3_0_rd1`** | 416.0 MiB | 832.0 MiB | 1,664.0 MiB | **3,328.0 MiB** | 2.50 + 0.75 MiB | **OK (`4.92×` less VRAM)** |
| | **`kv2_0_rd1`** | 288.0 MiB | 576.0 MiB | 1,152.0 MiB | **2,304.0 MiB** | 2.50 + 0.75 MiB | **OK (`7.10×` less VRAM)** |
| **Qwen2.5-7B** | `f16_rd0` | 896.0 MiB | 1,792.0 MiB | 3,584.0 MiB | 7,168.0 MiB | 0.00 MiB | OK |
| | `q8_0_rd0` | 476.0 MiB | 952.0 MiB | 1,904.0 MiB | 3,808.0 MiB | 2.19 MiB | OK |
| | **`q4_0_rd1`** | 252.0 MiB | 504.0 MiB | 1,008.0 MiB | **2,016.0 MiB** | 2.19 + 0.328 MiB | **OK (`3.55×` less VRAM)** |
| | **`kv3_0_rd1`** | 182.0 MiB | 364.0 MiB | 728.0 MiB | **1,456.0 MiB** | 2.19 + 0.328 MiB | **OK (`4.92×` less VRAM)** |
| | **`kv2_0_rd1`** | 126.0 MiB | 252.0 MiB | 504.0 MiB | **1,008.0 MiB** | 2.19 + 0.328 MiB | **OK (`7.09×` less VRAM)** |

---

## 6. Fair SOTA Comparison (`PolarQuant` Optimal, `KIVI`, `TurboQuant`, `RRC-KV`), Context Scaling (`1K -> 8K`), & `SmolLM2-1.7B`

Source JSON: [`results_sota_scaling_fair.json`](file:///home/james/stochastic/experiments/kvfold/results_sota_scaling_fair.json) | Script: [`bench_sota_scaling_fair.py`](file:///home/james/stochastic/experiments/kvfold/bench_sota_scaling_fair.py)  
**Matched Protocol (All 8 Methods):**
- **Identical Token-0 FP16 Protection & Zero Intra-Prefix Leakage:** Token 0 is preserved in FP16 for ALL methods, and Tables 4A/4B report **strictly causal post-128 PPL** (NLL evaluated ONLY on tokens $t \ge 128$, disjoint from the `1..127` online estimation prefix; `n=4` sequences at every tested length).
- **Exact Bitwidth Accounting:**
  - `RoPE-Demod g64` (default `no_vmu`), `RRC-KV g64`, `TurboQuant-MSE g64`, `TurboQuant-prod` (i.i.d. Gaussian QJL): **`b + 0.25 bpw`** (FP16 RMS scale per 64 elems, zero residual buffer).
  - `PolarQuant ([b+1, b-1])` (Han et al., AISTATS 2026): non-uniform level bit allocation `[b+1, b-1, b-1, b-1, b-1, b-1]` across 6 recursive 2D polar levels (`32*(b+1) + 31*(b-1) = 63b+1` bits + 16b FP16 radius = **`2.234 / 3.219 / 4.203 bpw`**, strictly `<= b + 0.25 bpw`), giving Level 0 (`[-pi, pi]`) +1 bit over the narrower $\chi$-angle levels `[0, pi/2]`.
  - `Sylvester+Unif32`: unrandomized Sylvester Hadamard + block-32 uniform (`b + 0.50 bpw`; exact GGML PR #21038 `Q4_0` at 4-bit, uniform block-32 extrapolation at 2/3-bit).
  - `KIVI g64` (`R=0`, zero-buffer) & `KIVI R128` (true 128-token sliding FP16 window, `step=128`; Liu et al., ICML 2024): K per-channel asymmetric group-64 across tokens (valid elements only, no zero-padding), V per-token asymmetric group-64 (`b + 0.50 bpw` for `g64`; `+ 128-token sliding FP16 window` for `R128`, shown in the rightmost reference column as an orthogonal recent-window technique).

### Table 4A: Context-Length Scaling (`n=4` everywhere, 2-bit K+V, Strictly Causal Post-128 PPL)
| Model | Seq Len | FP16 (post-128) | `Sylvester+Unif32` (`2.50b`) | `PolarQuant` (`2.23b`) | `TurboQuant-MSE` (`2.25b`) | `TurboQuant-prod` (`2.25b`) | `RRC-KV` (`2.25b`) | `KIVI g64` (`R=0`, `2.50b`) | **`RoPE-Demod` (`R=0`, `2.25b`, Ours)** | `KIVI R128` *(sliding FP16 window)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** | 1024 | 9.252 | 20,082 | 9,637 | 137,609 | 24,818 | 14.710 (+59.0%) | 16.698 (+80.5%) | **11.614 (+25.5%)** | 9.621 (+4.0%) |
| | 2048 | 9.525 | 28,790 | 14,609 | 64,952 | 45,079 | 16.069 (+68.7%) | 18.773 (+97.1%) | **11.866 (+24.6%)** | 9.994 (+4.9%) |
| | 4096 | 7.461 | 28,964 | 21,503 | 35,071 | 59,447 | 13.569 (+81.9%) | 15.089 (+102.2%) | **9.397 (+25.9%)** | 7.906 (+6.0%) |
| | **8192** | 7.777 | 52,593 | 35,504 | 68,294 | 81,255 | 15.876 (+104.2%) | 15.848 (+103.8%) | **9.898 (+27.3%)** | 8.305 (+6.8%) |
| **Llama-3.1-8B** | 1024 | 7.748 | 18.290 (+136.1%) | 10.634 (+37.3%) | 10.853 (+40.1%) | 181.08 (+2237%) | 10.670 (+37.7%) | 9.312 (+20.2%) | **8.771 (+13.2%)** | 7.904 (+2.0%) |
| | 2048 | 7.774 | 19.722 (+153.7%) | 10.921 (+40.5%) | 11.147 (+43.4%) | 231.53 (+2878%) | 11.001 (+41.5%) | 9.278 (+19.3%) | **8.735 (+12.4%)** | 7.962 (+2.4%) |
| | **4096** | 5.961 | 17.947 (+201.1%) | 9.037 (+51.6%) | 9.047 (+51.8%) | 222.15 (+3627%) | 8.562 (+43.6%) | 7.331 (+23.0%) | **6.814 (+14.3%)** | 6.130 (+2.8%) |

*(At 3-bit post-128 causal PPL with zero residual buffer `R=0`: `RoPE-Demod g64` (`3.25 bpw`) beats all 5 rotation/centering methods at every length (`Qwen2.5-1.5B` @8K `+4.45%` vs `RRC-KV` `+8.96%` / `PolarQuant` `+431,780%`; `Llama-3.1-8B` @4K `+2.69%` vs `RRC-KV` `+4.87%` / `TurboQuant-MSE` `+6.68%` / `PolarQuant` `+6.80%`) and beats or matches zero-buffer `KIVI g64` (`3.50 bpw`: `Qwen` 2K/4K/8K `+4.59%/+4.36%/+4.45%` vs `+5.02%/+4.79%/+4.59%`; `Llama` 1K/2K/4K `+2.70%/+1.93%/+2.69%` vs `+1.84%/+2.27%/+2.54%`, within `0.86 pp` worst-case while using `0.25 bpw` less memory). With an orthogonal sliding 128-token FP16 window, `KIVI R128` achieves `+0.28%–0.75%` at 3-bit.)*

### Table 4B: 5th Model Family (`SmolLM2-1.7B`, $D=64$, `n=4`, `L=2048`, Full-Sequence PPL — Post-128 Matches Within 0.2%)
| Precision | FP16 | `Sylvester+Unif32` (`b+0.50`) | `PolarQuant` (`<=b+0.25`) | `TurboQuant-MSE` (`b+0.25`) | `TurboQuant-prod` (`b+0.25`) | `RRC-KV` (`b+0.25`) | `KIVI g64` (`R=0`, `b+0.50`) | **`RoPE-Demod` (`R=0`, `b+0.25`, Ours)** | `KIVI R128` *(sliding FP16 window)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2-bit** | 9.263 | 143.50 (+1449%) | 42.26 (+356.2%) | 26.07 (+181.4%) | 1,639.4 (+17599%) | 22.25 (+140.2%) | 14.93 (+61.1%) | **12.26 (+32.4%)** | 9.93 (+7.2%) |
| **3-bit** | 9.263 | 10.65 (+14.9%) | 11.24 (+21.4%) | 10.72 (+15.8%) | 47.71 (+415.1%) | 10.65 (+15.0%) | **9.75 (+5.3%)** | 9.81 (+5.9%) | 9.32 (+0.6%) |
| **4-bit** | 9.263 | 9.47 (+2.2%) | 9.71 (+4.9%) | 9.58 (+3.4%) | 11.46 (+23.7%) | 9.52 (+2.8%) | **9.37 (+1.2%)** | 9.41 (+1.6%) | 9.27 (+0.1%) |

---

## 7. Honest Limitations & Boundary Conditions

1. **Same-Quantizer Decode Overhead & Model-Dependent Throughput:**
   - Relative to the untouched compile-time-specialized `RD=0` kernel of the *same* quantizer at 16K / 32K context (default `no_vmu`):
     - `kv3_0`: **`-7.8%` to `-12.3%`** at 16K, **`-10.9%` to `-14.8%`** at 32K.
     - `kv2_0`: **`-12.5%` to `-12.7%`** at 16K, **`-16.0%` to `-16.5%`** at 32K.
     - `q4_0`: **`-16.1%` to `-16.9%`** at 16K, **`-21.7%` to `-22.5%`** at 32K.
     - Prefill (`pp512`) overhead is `0.9%–1.1%` at `d=0` and `1.8%–3.6%` at `16K`.
   - Speed vs `f16` depends on `llama.cpp`'s GQA dispatch: on `Qwen2.5-7B` (`GQA=7`, non-pow2), `f16` cannot use GQA-4 tile coalescing (`23.69 tok/s` at 32K), so `RoPE-Demod` is **+30.9% to +77.2% faster than `f16`**; on `Llama-3.1-8B` (`GQA=4`), `f16` uses `flash_attn_ext_tile` (`61.05 tok/s`), so `RoPE-Demod` is **+39.9% to +102.1% faster than `q8_0`** while trading raw speed vs `f16` (`0.40×–0.58×`) in exchange for `3.55×–7.10×` less KV VRAM (enabling 128K context where `f16` OOMs).
2. **Task-Level Trade-Offs at `2.25 bpw` and Statistical Power at $n=100/200$:**
   - At `4.50` and `3.25 bpw`, no task shows a statistically significant drop vs `f16_rd0` on either model (`p >= 0.22`, `p_Holm = 1.00`), though $n=100$ GSM8K has $\sim \pm 8$ pp Wilson 95% CIs (a 3–4 pp gap cannot be ruled out without larger $n$).
   - At `2.25 bpw` (`kv2_0_rd1`), retrieval stays near-ceiling (`19/20` on `Qwen2.5-7B`, `20/20` on `Llama-3.1-8B` at 8K/16K, and `5/5` at ~27K) and `Llama-3.1-8B` jumps `+23.0 pp` GSM8K / `+26.5 pp` ARC over `kv2_0_rd0` ($p_{\text{Holm}} \le 0.00033$), but measurable reasoning drops vs `f16` remain (`Qwen2.5-7B` ARC `83.0%` vs `92.5%`, $p_{\text{Holm}}=0.00042$; `Llama-3.1-8B` GSM8K `69.0%` vs `84.0%`, $p_{\text{Holm}}=0.0494$).
3. **Model-Dependent Neutral / Boundary Regimes:**
   - Not every model collapses at stock `q4_0` or benefits equally: in our 9-model scaling sweep (Section 8.4), `Qwen2.5-Coder-14B` (`+0.13%` at `q4_0_rd0`), `Ministral-3-8B` (`+0.30%`), and 75%-Gated-DeltaNet `Qwen3.8-27B` (`+5.62%` vs `+5.65%` at `kv2_0`) are near-flat at `q4_0` (and `with_vmu` caused tiny `+0.1%–0.5%` regressions at `q4_0` on the first two, while `kv3_0`/`kv2_0` improved substantially on both dense models).
4. **Prefix Sensitivity (Degenerate / Repetitive Prefixes):**
   - Because $\mu_{\text{pre}}$ is estimated causally from tokens `1..min(P, 128)-1`, realistic domain-shift prefixes (`Python code`, `JSON schema`) remain robust (`+0.1%–0.6%` at `q4_0`, `+3.8%–4.8%` at `kv3_0`), but an adversarial degenerate single-token prefix (`"the " × 180`) degrades `Qwen2.5-7B kv2_0` from `+22%` to `+91.2%` (still rescuing `95,895 -> 12.44` PPL) and `Llama-3.1-8B kv2_0` from `+18.8%` to `+31.6%` (Section 8.3).
5. **Single-Stream Contiguous 1D Scope & Guard Behavior:**
   - Native `RoPE-Demod` targets full-GPU single-stream contiguous 1D inference (`-ngl 99`, `n_seq_max == 1`, `n_stream == 1`, `n_swa == 0`, $D \in \{64, 128, 256\}$, `rope_sections[3] == 0`), cleanly bypassing when initial batch `< 8` tokens (logging a warning once) or non-identity/2D M-RoPE, and rejecting non-suffix `seq_rm`, non-identity follow-up gaps, multi-batch M-RoPE text-then-image transitions, and cross-mode/cross-flag session restores. Note: on `gpt-oss-20b`, per-layer `sinks != nullptr` cleanly bypasses RoPE-Demod in `llama-graph.cpp` (`exact_match=True`), though `0.141 MiB` of unused `demod_state` is still allocated for non-SWA layers.
   - `KV2_0`/`KV3_0` require `-fa on` and full GPU KV offload (CPU FA / non-FA `MUL_MAT` paths are intentionally unsupported and rejected cleanly). Note also `KV3_0_A0` uses int8 `14 * (2.1519927/127) = 0.2372` (`-3.2%` from exact $\mathcal{N}(0,1)$ Lloyd-Max `0.2451`) for packed `dp4a` efficiency.
6. **Why `v_mu` Centering Was Made Opt-In (OFF by Default):**
   - Ablation (Section 8.1 & 8.5) showed centering $V$ hurts on 7/8 PyTorch configs and 14/18 native cells (e.g., `SmolLM2-1.7B` 2-bit post-128 PPL: `+88.9%` with `v_mu` vs `+32.2%` without `v_mu` in `results_adversarial_audit.json`), while still giving a modest gain on both Qwen `kv2_0` cells (`+25.13%` vs `+26.98%` on 1.5B, `+17.08%` vs `+17.61%` on 7B in §8.1). Because disabling `v_mu` improves 14/18 cells (6/6 at `kv3_0`) AND eliminates `k_rope_demod_add_vmu` (cutting decode overhead from `-28%` to `-11%–22%`), `v_mu` is OFF by default and opt-in via `LLAMA_KV_ROPE_DEMOD_VMU=1`.

---

## 8. Hostile Verification, Kernel Unit Suite (95/95), Native Ablation, Pristine `a07831a` Controls, & Extended Scaling

### 8.1 Native 5-Way Component Ablation (Frozen Binary, `c=2048, chunks=8`)
Source JSON: [`results_native_ablation_and_pristine.json`](file:///home/james/stochastic/experiments/kvfold/results_native_ablation_and_pristine.json) | Script: [`bench_native_ablation_and_pristine.py`](file:///home/james/stochastic/experiments/kvfold/bench_native_ablation_and_pristine.py)

| Model (`f16`) | Quant | `RD=0` | `BOS-Only` (`MODE=1`) | `K-Only No-BOS` (`MODE=2`) | **`Full no_vmu` (Default)** | `Full +v_mu` (`VMU=1`) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** (`7.403`) | `q4_0` | 2,958.0 (+39,858%) | 3,460.5 (+46,645%) | 7.481 (+1.06%) | **7.461 (+0.78%)** | 7.476 (+0.99%) |
| | `kv3_0` | 28,767 (+388,497%) | 39,107 (+528,167%) | 7.889 (+6.57%) | **7.752 (+4.72%)** | 7.813 (+5.54%) |
| | `kv2_0` | 13,463 (+181,760%) | 41,963 (+566,750%) | 10.142 (+37.01%) | 9.400 (+26.98%) | **9.263 (+25.13%)** |
| **Qwen2.5-7B** (`5.444`) | `q4_0` | 1,944.8 (+35,624%) | 2,176.9 (+39,889%) | 5.505 (+1.12%) | **5.484 (+0.74%)** | 5.501 (+1.05%) |
| | `kv3_0` | 8,166.5 (+149,911%) | 24,642 (+452,546%) | 5.652 (+3.82%) | **5.607 (+2.99%)** | 5.666 (+4.08%) |
| | `kv2_0` | 14,790 (+271,578%) | 23,730 (+435,806%) | 6.556 (+20.42%) | 6.403 (+17.61%) | **6.374 (+17.08%)** |
| **Llama-3.1-8B** (`5.930`) | `q4_0` | 6.009 (+1.34%) | 6.001 (+1.21%) | 6.014 (+1.42%) | **5.964 (+0.57%)** | 5.966 (+0.62%) |
| | `kv3_0` | 6.346 (+7.02%) | 6.322 (+6.62%) | 6.420 (+8.27%) | **6.090 (+2.71%)** | 6.105 (+2.96%) |
| | `kv2_0` | 9.753 (+64.48%) | 9.225 (+55.57%) | 8.858 (+49.38%) | **6.861 (+15.71%)** | 6.962 (+17.42%) |

*(Proves natively inside `llama.cpp`: on `Qwen2.5`, `BOS-only` still collapses to `24,642–41,963` PPL while `K-only (no BOS)` rescues every quantizer; on `Llama-3.1-8B`, `BOS-only` and `K-only` alone yield modest gains while combining them produces a super-additive `4.1×` error cut at `kv2_0`; and `full_no_vmu` beats `full_with_vmu` on `7/9` cells and `6/6` at `q4_0`/`kv3_0`.)*

### 8.2 Pristine Unmodified Upstream `a07831a` Verification (0 Edits, Clean Detached Worktree)
Source JSON: [`results_native_ablation_and_pristine.json`](file:///home/james/stochastic/experiments/kvfold/results_native_ablation_and_pristine.json) (`pristine_a07831a`):
- **PPL (`c=2048, chunks=16`):** Pristine `a07831a` reproduces our fork's `RD=0` results within `<= 0.25%` (identical on `f16`/`q8_0` to 4–5 significant digits), including the exact mainline `q4_0` collapse:
  - `Qwen2.5-1.5B`: `f16` `8.2606` (fork `8.2606`), `q8_0` `8.2659` (fork `8.2659`), **`q4_0` `3,361.79 +/- 102.95`** (fork `3,361.57`, `-0.007%`).
  - `Qwen2.5-7B-Instruct`: `f16` `6.4612` (fork `6.4611`), `q8_0` `6.4673` (fork `6.4673`), **`q4_0` `1,992.45 +/- 62.53`** (fork `1,987.57`, `-0.245%`).
- **Throughput (`llama-bench`, `tg64` at `16K / 32K`):** Proves `~0.0%` compile-time overhead when `RD=0`:
  - `Qwen2.5-7B`: pristine `f16` `40.16 / 23.70` vs fork `40.03 / 23.69`; `q8_0` `38.09 / 23.89` vs `38.25 / 23.95`; `q4_0` `67.35 / 54.11` vs `66.76 / 53.63`.
  - `Llama-3.1-8B`: pristine `f16` `72.61 / 61.07` vs fork `72.69 / 61.05`; `q8_0` `29.35 / 17.58` vs `29.55 / 17.63`; `q4_0` `60.25 / 45.92` vs `60.54 / 45.96`.

### 8.3 C++/HIP Kernel Unit Tests, True `fattn-vec` 128K Recurrence, & Adversarial Hardening (`95/95 PASSED`)
Source JSON: [`results_kernels_unit.json`](file:///home/james/stochastic/experiments/kvfold/results_kernels_unit.json) | Source: [`test_kernels_unit.cpp`](file:///home/james/stochastic/experiments/kvfold/test_kernels_unit.cpp):
- **CPU vs GPU Quantize/Dequantize Bit-Exactness (`KV2_0`, `KV3_0`, $D \in \{64, 128, 256\}$):** `max_cpu_gpu_dq_diff = 0.00e+00`, `set_rows_mismatches = 0`, exact zero rows, 0 NaNs.
- **`dp4a` `fattn-vec` (`KV2_0`, `KV3_0`) vs Pure CPU FP64 Reference ($D \in \{64, 128, 256\}$, `ncols ∈ {1, 2}`):** `max_err = 0.00033–0.00060`, `rmse = 0.00011–0.00014` (12/12).
- **True `fattn-vec` (`GQA=7, ne[1] % 256 == 0` forcing `BEST_FATTN_KERNEL_VEC`) 4-VGPR Recurrence Drift Up To 128K:**
  - `StdRoPE`: `T=4096` `rel=0.1145%`, `T=16384` `0.0879%`, `T=65536` `0.2035%`, **`T=131072` `rel=0.2476%` (`mean_abs=0.00143`)** vs `ZeroState` falsification `rel=94.2%` (**380× jump**).
  - `YaRN (ext=1.0, fs=0.25)`: **`T=131072` `rel=0.1881%` (`mean_abs=0.00152`)** vs `ZeroState` falsification `rel=77.1%` (**410× jump**).
- **Direct GPU VRAM Mechanism Proof & Falsification (`NEOX D=128`):** Reading quantized `block_kv{2,3}_0` bytes off Radeon VII VRAM confirms `GPU block.d` shrinks **`22.9×`** (`34.32 -> 1.50`), cutting `KV3_0` error `5.6×` (`no_vmu`) / `26.1×` (`+v_mu`) with `4.8×–102×` `ZeroState` falsification jump. All `rd_flags` (`0x1, 0x2, 0x3, 0x7`), `NORMAL`, `NEOX`, `IMROPE`, partial RoPE (`D=256, n_dims=64`), YaRN, Llama-3 `freq_factors`, and `IMROPE 2D` auto-disable (`0.00000`) pass.
- **Real-Model `libllama` Logit Parity & Adversarial Hardening (`Qwen2.5-7B`, `Llama-3.1-8B`, `Mistral-7B`, `Qwen3.8-27B`, `Ministral-3-8B`):**
  - Teacher-forced F16 parity (`T ≈ 595 + 12`): `top1_flips = 0/12` on all 4 standard Transformers (`KL = 3.8e-5` to `2.0e-3`). On 64-layer hybrid Gated-DeltaNet `Qwen3.8-27B` (IM-RoPE `D=256` partial), prefill (`KL = 2.77e-4`) and `ncols=2` decode (`KL = 7.20e-6`) match tightly, while chaotic recurrent state amplification causes larger teacher-forced decode drift (`dec KL = 0.695`, `max_abs = 8.79`, `top1_flips = 2/12`; validated on full WikiText-2 PPL below in `results_qwen38_frozen.json`, where `f16_rd1` matches `f16_rd0` at `6.4638` vs `6.4671`, `-0.051%`, and `kv2_0_rd1` improves `6.8302 -> 6.7570`).
  - **All adversarial hardening guards pass 100%:** exact `0.00e+00` bypass for `L ∈ {1, 4, 7}`, active parity for `L ∈ {8, 9, 128, 129}`, chunked prefill (`ub=64`), 4-step quantized `ncols=2` decode, bit-exact `0.00e+00` `KV3_0` state save/restore, **clean rejection of cross-mode/flag state restores (`RD1->RD0=0, RD1->VMU1=0`)**, clean rejection of non-suffix `seq_rm` (`hole_rm=0, pref_rm=0`), **safe no-abort `seq_add`**, **clean rejection of non-identity follow-up position gaps (`rc=-1`)**, and **clean rejection of `Qwen3.8-27B` M-RoPE text-then-image follow-up batches (`rc=1`)**.

### 8.4 2×2 Factorial: PR #21038 Hadamard Rotation (`OFF` vs `ON`) × `RoPE-Demod` (`RD=0` vs `RD=1`) (Frozen Binary)
Source JSON: [`results_rot_factorial.json`](file:///home/james/stochastic/experiments/kvfold/results_rot_factorial.json) | Script: [`bench_rot_factorial.py`](file:///home/james/stochastic/experiments/kvfold/bench_rot_factorial.py) (`c=2048, chunks=8`, default `no_vmu`):

| Model (`f16`) | Quant | `No-Rot, RD=0` | `No-Rot, RD=1` | `Hadamard, RD=0` | **`Hadamard, RD=1`** |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-1.5B** (`7.403`) | `q4_0` | 2,222.9 (+29,927%) | 7.513 (+1.49%) | 2,958.0 (+39,858%) | **7.461 (+0.78%)** |
| | `kv3_0` | 5,949.4 (+80,265%) | 101.19 (+1,267%) | 28,767 (+388,497%) | **7.752 (+4.72%)** |
| | `kv2_0` | 14,966 (+202,058%) | 1,209.2 (+16,234%) | 13,463 (+181,760%) | **9.400 (+26.98%)** |
| **Qwen2.5-7B** (`5.443`) | `q4_0` | 10,614 (+194,897%) | 5.519 (+1.39%) | 1,944.8 (+35,630%) | **5.484 (+0.75%)** |
| | `kv3_0` | 201.59 (+3,604%) | 8.591 (+57.84%) | 8,160.8 (+149,833%) | **5.606 (+2.99%)** |
| | `kv2_0` | 409.14 (+7,417%) | 55.035 (+911.1%) | 14,790 (+271,622%) | **6.403 (+17.63%)** |
| **Llama-3.1-8B** (`5.930`) | `q4_0` | 6.091 (+2.72%) | **5.958 (+0.47%)** | 6.010 (+1.34%) | 5.964 (+0.57%) |
| | `kv3_0` | 41.570 (+601.0%) | 6.387 (+7.70%) | 6.346 (+7.02%) | **6.090 (+2.70%)** |
| | `kv2_0` | 155.46 (+2,522%) | 8.556 (+44.29%) | 9.754 (+64.49%) | **6.861 (+15.70%)** |
| **Mistral-7B** (`5.034`) | `q4_0` | 5.056 (+0.43%) | **5.043 (+0.17%)** | 5.056 (+0.43%) | 5.049 (+0.30%) |
| | `kv3_0` | 9.663 (+91.93%) | 5.315 (+5.58%) | 5.131 (+1.92%) | **5.098 (+1.26%)** |
| | `kv2_0` | 31.865 (+533.0%) | 6.361 (+26.36%) | 5.998 (+19.14%) | **5.435 (+7.96%)** |

*(Disabling Hadamard makes `Qwen2.5-7B q4_0` collapse even worse to `10,614` PPL, and for `KV3_0`/`KV2_0` `Hadamard + RoPE-Demod` strictly dominates all other cells on 4/4 models.)*

### 8.5 Supplemental Stress Tests (Pre-Final-Freeze Build — OOD Prefix, 9-Model Architectural Scaling, ~27K NIAH)
*(Note: The three supplemental sweeps below were collected on the immediately preceding build with `v_mu` ON unless noted as `novmu`; all core results above use the frozen `no_vmu` binary.)*
- **Multi-turn `llama-server` prefix caching (`cache_prompt=true`), `-np 2` guard, `-ngl 10` partial offload, `-ub 128` (`+0.087%`), YaRN `scale=2` (`+0.058%`, rescuing `kv3_0` `13,945 -> 6.704`), & OOD Prefix Domain Shift ([`results_adversarial_audit.json`](file:///home/james/stochastic/experiments/kvfold/results_adversarial_audit.json)):**
  - `Python code` / `JSON schema` prefixes (`tokens 1..127` OOD, scored strictly on subsequent WikiText-2): `Qwen2.5-7B` `q4_0` `+0.1% / +0.5%`, `kv3_0` `+4.8% / +4.4%`, `kv2_0` `+23.4% / +22.0%` (vs `rd0` `2,220–29,711`); `Llama-3.1-8B` `q4_0` `+0.3% / +0.6%`, `kv3_0` `+3.8% / +3.9%`, `kv2_0` `+18.8% / +21.4%`.
  - Adversarial degenerate `"the " × 180` prefix: `Qwen2.5-7B` `q4_0` `+2.4%`, `kv3_0` `+11.1%`, `kv2_0` `+91.2%` (`95,895 -> 12.44`); `Llama-3.1-8B` `kv2_0` `+31.6%` (`9.02 -> 7.59`).
- **Extended 9-Model Native Scaling ([`results_large_ppl_repro.json`](file:///home/james/stochastic/experiments/kvfold/results_large_ppl_repro.json), [`results_vmu_and_32k_niah.json`](file:///home/james/stochastic/experiments/kvfold/results_vmu_and_32k_niah.json)):**
  - `Llama-3.2-1B-BF16` (`D=64`): `kv2_0` `+902.4% -> +46.51%` (`+40.12%` `novmu`), `kv3_0` `+37.40% -> +9.77%`, `q4_0` `+4.81% -> +0.88%`.
  - `Qwen3-Coder-30B-A3B-Q2` (30B MoE, QK-norm): `kv2_0` `+214.6% -> +15.54%`, `kv3_0` `+12.97% -> +3.09%`, `q4_0` `+2.12% -> +1.20%`.
  - `Qwen2.5-Coder-14B-Q5_K_M`: `kv2_0` `+19.61% -> +9.00%` (`+6.28%` `novmu`), `kv3_0` `+4.01% -> +1.98%` (`+1.25%` `novmu`), `q4_0` `+0.13% -> +0.65%` (`+0.27%` `novmu`).
  - `Ministral-3-8B-Q8_0`: `kv2_0` `+13.25% -> +7.84%` (`+7.32%` `novmu`), `kv3_0` `+1.90% -> +1.50%` (`+1.46%` `novmu`), `q4_0` `+0.30% -> +0.40%` (`+0.40%` `novmu`).
  - **`Qwen3.8-27B-Q3_K_M` (Frozen Binary, [`results_qwen38_frozen.json`](file:///home/james/stochastic/experiments/kvfold/results_qwen38_frozen.json), 64L hybrid Gated-DeltaNet, `D=256`, IM-RoPE, `c=2048 chunks=4`):** `f16` `6.4671 -> 6.4638 (-0.051%)`, `q4_0` `+0.16% -> +0.15%`, `kv3_0` `+1.00% -> +1.25%`, `kv2_0` `+5.62% -> +4.48%` (`6.8302 -> 6.7570`, `-20.2%` error cut once IM-RoPE `[p, p, p, 0]` text mode became active).
- **~27K-Token NIAH (`c=36864`, 5 depths `10%–90%`, `26.3K–29.0K` prompt tokens, [`results_vmu_and_32k_niah.json`](file:///home/james/stochastic/experiments/kvfold/results_vmu_and_32k_niah.json)):** **5/5 (100%)** on `f16_rd0`, `q4_0_rd1`, `kv3_0_rd1`, `kv2_0_rd1`, and `kv2_0_rd1_novmu` for both `Qwen2.5-7B-Instruct` and `Llama-3.1-8B-Instruct`.
