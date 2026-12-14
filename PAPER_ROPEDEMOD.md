# RoPE-Demod + Native `KV3_0` / `KV2_0`: Cracking Post-RoPE KV-Cache Quantization with Online Helical Carrier Demodulation

> **Prior-Art Attribution:** Although developed independently in December 2026 while debugging post-RoPE Hadamard collapse in `llama.cpp`, the core mathematical insight — decomposing keys into a per-head pre-RoPE positional carrier plus content residual, removing the carrier before RoPE, and regenerating its attention-score contribution during decode — was introduced earlier by **Luo et al., *"CarrierKV: An Edge LLM Accelerator with Positional Carrier Decomposition for Low-Bit KV Cache"*** (**arXiv:2611.26857**, November 2026). Full credit for positional carrier decomposition belongs to the CarrierKV authors. Our work provides an independent pure-software GPU implementation natively inside `llama.cpp` FlashAttention (`fattn-vec.cuh`) via a 4-VGPR in-register trigonometric tile recurrence, zero-calibration online carrier estimation + FP32 BOS keep, `dp4a`-accelerated 3.25-bit (`KV3_0`) and 2.25-bit (`KV2_0`) Gaussian Lloyd-Max KV formats, and large-model (`14B → 35B`) evaluation on commodity GPUs.

*A broad, intuition-first technical guide to why modern KV-cache quantizers (including mainline `llama.cpp`'s Hadamard rotation, `PolarQuant`, and `TurboQuant`) waste 70–96% of their bits encoding a deterministic spinning signal — and how stripping that signal before RoPE and analytically restoring it inside FlashAttention unlocks near-lossless 3.25-bit and 128K-capable 2.25-bit KV caches.*

---

## TL;DR — The Whole Story in 60 Seconds

When you run an LLM at long context (`16K`–`128K` tokens), the **Key-Value (KV) cache** eats gigabytes of VRAM and becomes the #1 speed bottleneck. For example, on a `16 GiB` AMD Radeon VII, `Llama-3.1-8B` in standard `FP16` KV cache **runs out of memory (OOMs)** before reaching `128K` tokens (`16.38 GiB` for the KV cache alone, before weights!).

So why not just quantize the KV cache to 4, 3, or 2 bits?
Because when you turn on **mainline `llama.cpp`'s own 4-bit KV cache (`-ctk q4_0 -ctv q4_0` with PR #21038 Hadamard rotation)** on **`Qwen2.5-7B-Instruct`**, the model **completely collapses into gibberish**:
- Perplexity explodes from **`6.46` → `1,992.45`** (and `8.26 → 3,361.79` on `Qwen2.5-1.5B`).
- GSM8K drops from **`78.0%` → `3.0%`**, ARC-Challenge drops from **`92.5%` → `19.0%`**, and 8K/16K Needle-in-a-Haystack drops from **`20/20` → `0/20`**.
- Even on **bias-free models** (`Llama-3.1-8B`, `Mistral-7B`, `SmolLM2-1.7B`), 2-bit and 3-bit rotated quantizers (`PolarQuant`, `TurboQuant`, `Q4_0`/Hadamard) still suffer severe quality collapse (`+61%` to `+356%` PPL!).

**The root cause (surprisingly geometric!):**
Before RoPE (Rotary Position Embedding) is applied, every Transformer's key projection $k_{\text{pre}, t}$ contains a **huge constant vector** $\mu_{\text{pre}} \in \mathbb{R}^d$ — not only in models with explicit `k_proj.bias` (`Qwen2.5-1.5B`: $|\mu_{\text{pre}}|_{\max} = 50.9$ vs signal $\sigma = 3.0$), but also in bias-free models (`Llama-3.1-8B`: $|\mu_{\text{pre}}|_{\max} = 27.7$ vs $\sigma = 6.4$).
When RoPE rotates this constant vector by angle $\omega t$, it traces a **giant deterministic spinning helix** $R(\omega t)\mu_{\text{pre}}$:

$$k_t = \underbrace{R(\omega t)\,\mu_{\text{pre}}}_{\text{giant deterministic helix (70–96\% of energy!)}} \;+\; \underbrace{R(\omega t)\,\bigl(k_{\text{pre}, t} - \mu_{\text{pre}}\bigr)}_{\text{small token-specific signal}}$$

Orthogonal rotations like Hadamard (`QuaRot`, `PolarQuant`, `TurboQuant`, `llama.cpp` PR #21038) **cannot shrink L2 norm** ($\|H k_t\|_2 = \|k_t\|_2$), so they waste 70–96% of their quantization bits encoding the useless spinning carrier instead of the token's actual meaning!

**Our fix — `RoPE-Demod` + Native `KV3_0` (`3.25 bpw`) & `KV2_0` (`2.25 bpw`):**
1. **Subtract $\mu_{\text{pre}}$ *before* RoPE** (estimated online from the first 128 prefill tokens — zero offline calibration, only `0.33–0.75 MiB` state total!), while keeping token 0 (the attention sink) in FP32.
2. **Apply standard RoPE + Hadamard** to the tiny zero-mean residual $\delta k_{\text{pre}, t}$ and store it in standard post-RoPE `Q4_0`, or our new `dp4a`-accelerated Gaussian Lloyd-Max formats **`KV3_0` (`3.25 bpw`, `4.92×` less VRAM)** and **`KV2_0` (`2.25 bpw`, `7.10×` less VRAM)**.
3. **Add back the exact carrier dot product *analytically* inside FlashAttention (`fattn-vec`)** using a **4-register trigonometric recurrence** — **zero extra HBM memory reads per KV token**!

**Headline verified results (natively built in [`llama-ropedemod`](experiments/kvfold/ropedemod_llamacpp_a07831a.patch), AMD Radeon VII `gfx906`, `14` models `1B → 35B` incl. `Qwen4-35B-A3B`):**
- **Large-model flagship (`Qwen3-Coder-30B-A3B`, 30B MoE with QK-norm, NO `k_proj.bias`):**
  - At **`3.25 bpw` (`KV3_0`, `4.92×` less VRAM):** `RoPE-Demod` boosts HumanEval **`66.5% → 86.0%`** (**`+19.5 pts`**, McNemar $p=6.7\times10^{-8}$, 141/164 vs 142/164 FP16), GSM8K **`70.7% → 84.0%`** (**`+13.3 pts`**, $p=3.3\times10^{-4}$), and 5-hop Variable Tracking **`73.3% → 100.0%`**, **beating stock 4.5-bit `q4_0` (`84.8%` HE / `81.3%` GSM8K) while using 28% less KV VRAM!**
  - At **`2.25 bpw` (`KV2_0`, `7.11×` less VRAM):** `RoPE-Demod` rescues complete collapse across the board: HumanEval **`14.0% → 80.5%`** (**`+66.5 pts`**, $p=3.1\times10^{-33}$), GSM8K **`5.3% → 64.0%`** (**`+58.7 pts`**, $p=6.5\times10^{-27}$), and 8K/16K 6-Key RULER **`0% / 0% → 100% / 90%`**!
  - At **`4.50 bpw` (`Q4_0`):** `RoPE-Demod` lifts stock `q4_0` to an **exact FP16 tie on HumanEval (`86.6%`, 142/164)** and **`+4.0 pts` on GSM8K (`81.3% → 85.3%`)**.
- **Consistent large-model wins (`14B → 35B`, incl. `Qwen4`):** `Qwen2.5-Coder-14B` (`kv2_0` HumanEval `75.6% → 84.8%`, $p=0.0059$, 16K 6-Key `96.7% → 100%`), `Qwen-AgentWorld-35B-A3B` (GSM8K `+8.7 pts` at `kv3_0` $p=0.041$, `+10.7 pts` at `kv2_0` $p=0.011$), and brand-new **`Qwen4-35B-A3B`** (`kv3_0 + RoPE-Demod` reaches **`79.3%` HumanEval / `82.7%` GSM8K / `100%` 16K 6-Key** at `+0.75%` PPL and `50 tok/s` on Radeon VII!).
- **Complete rescue of mainline `llama.cpp` `Q4_0` on `Qwen2.5-7B`:** Jumps from `1,988 PPL / 0% HumanEval / 0% RULER` to **`6.51 PPL (+0.73%) / 66.5% HumanEval (matching FP16 65.9%) / 100% 16K 6-Key RULER`**, and `Llama-3.1-8B` (`kv2_0`) jumps **`+30.7 pts` on GSM8K** ($p=3.2\times10^{-10}$) and **`+53.3 pts` (`9×`) on 5-hop Variable Tracking** (`6.7% → 60.0%`).
- **Beats all 6 zero-buffer SOTA baselines (`PolarQuant`, `TurboQuant`, `KIVI g64`, `RRC-KV`, `Sylvester+Unif32`)** across 100% of models and context lengths (`1K–8K`) at 2-bit (`R=0`), plus **24/24 wins (100%)** on out-of-domain Python Code and Math CoT PPL.
- **Real GPU speed & honest overhead:** Adds `-10.9%` to `-22.5%` decode overhead vs the *same* quantizer with `RD=0` at `32K`, while running **`+30.9%` to `+77.2%` faster than `f16`** on `Qwen2.5-7B`, **`+39.9%` to `+102.1%` faster than `q8_0`** on `Llama-3.1-8B`, and fitting **128K context in `2.3 GiB` VRAM** where `f16` OOMs!

---

## 1. Intuition: The Spinning Helix Inside Every Transformer's KV Cache

To understand why post-RoPE KV quantization breaks — and why three famous fixes each hit a wall — picture a single 2D RoPE dimension pair $(x, y)$ as a point on a 2D plane.

### A Concrete 2D Worked Toy Example

Suppose in one RoPE channel pair of a real Transformer:
- Every token's pre-RoPE key has a huge shared static bias (the **DC carrier**): $\mu_{\text{pre}} = (10.0,\; 0.0)$.
- Token $t = 40$'s actual meaningful content (what makes *this* word different from other words!) is a small perturbation: $\delta k_{\text{pre}, 40} = (+0.5,\; -0.3)$.
- So before RoPE, the key is $k_{\text{pre}, 40} = (10.5,\; -0.3)$.

Now RoPE spins this vector by angle $\theta = 40\omega$ (say $60^\circ$):
- The carrier spins to $R(60^\circ)(10.0, 0.0) = (5.00,\; 8.66)$ (length **`10.0`**).
- The actual signal spins to $R(60^\circ)(0.5, -0.3) = (0.51,\; 0.28)$ (length **`0.58`**).
- The final stored key is $k_{40} = (5.51,\; 8.94)$ — **94% of its magnitude is the giant spinning carrier, and only 6% is the token's actual meaning!**

Now watch what happens under **all four approaches** if you try to store $k_{40}$ in a **2-bit quantizer** (only 4 levels!):

1. **Hadamard / Orthogonal Rotation (`QuaRot`, `PolarQuant`, `TurboQuant`, `llama.cpp` PR #21038):**
   A Hadamard matrix $H$ is an orthogonal rotation — it smears the giant `10.0`-length vector evenly across coordinates, **preserving its exact length** (`10.0`). Your 2-bit quantizer has a step size of $\sim 10.0 / 2 = \mathbf{5.0}$ — **nearly 10× larger than the entire token signal (`0.58`)!** The signal gets obliterated by quantization noise.
2. **Global Post-RoPE Mean Subtraction (`RRC-KV`, `Smooth-K` / `SageAttention`):**
   What if you subtract the average *after* RoPE? At token $t=0$, the carrier points East `(10, 0)`. At $t=100$, it points West `(-10, 0)`. Its average over a long sequence is `(0, 0)`! Subtracting the global post-RoPE mean only removes the **slowest** frequencies and **completely misses** the mid/high-frequency spinning pairs — which is why `RRC-KV` steadily degrades as context length grows (`+59%` at 1K → `+104%` at 8K!).
3. **Pre-RoPE Caching (`KVQuant`, `TaDA`):**
   You *could* subtract $\mu_{\text{pre}}$ and cache keys *before* RoPE, where $\mu_{\text{pre}}$ isn't spinning yet. **The catch:** during decode, you now have to apply RoPE to every single historical key on the fly, which breaks post-RoPE Hadamard and fast `dp4a` FlashAttention kernels!
4. **`RoPE-Demod` (Ours — Best of All Worlds!):**
   - **Subtract $\mu_{\text{pre}} = (10.0, 0.0)$ *before* RoPE.** Now you only have the tiny residual $\delta k_{\text{pre}, 40} = (+0.5, -0.3)$ (length `0.58` — **`17×` smaller**!).
   - **Apply normal RoPE + Hadamard** to $\delta k_{\text{pre}, 40}$ and pack it into standard post-RoPE `Q4_0`, `KV3_0`, or `KV2_0`. Your quantizer step size shrinks **`17×`** (in real GPU VRAM on `Qwen2.5`, measured `block.d` shrinks **`22.9×`**, from `34.32 → 1.50`!), capturing the token's meaning with razor precision!
   - **During attention decode**, the true dot product splits cleanly by linearity:

$$q_m^\top k_t \;=\; \underbrace{q_m^\top R(\omega t)\,\delta k_{\text{pre}, t}}_{\text{standard quantized post-RoPE } \texttt{dp4a}\text{ dot product!}} \;+\; \underbrace{q_m^\top R(\omega t)\,\mu_{\text{pre}}}_{\text{pure math! } 0\text{ HBM reads!}}$$

Look at that second term, $C_m(t) = q_m^\top R(\omega t)\mu_{\text{pre}}$. It **does not depend on any token's stored KV data!** For any query $q_m$, each 2D RoPE pair $p$ reduces to a simple cosine + sine wave in position $t$:

$$C_m(t) = \sum_{p=0}^{D/2 - 1} \Bigl(\alpha_{m,p}\cos(\omega_p t) + \beta_{m,p}\sin(\omega_p t)\Bigr)$$

where $\alpha_{m,p} = q_{2p}\mu_{2p} + q_{2p+1}\mu_{2p+1}$ and $\beta_{m,p} = q_{2p+1}\mu_{2p} - q_{2p}\mu_{2p+1}$ are computed **once per query head** before the KV loop even starts!

---

## 2. How It Runs Natively Inside `llama.cpp` (Zero Extra HBM Reads!)

```mermaid
flowchart LR
    subgraph Prefill["1. Online Prefill / Cache Write (PREP_KV)"]
        Kpre["Pre-RoPE Key k_pre"] --> Est["Estimate μ_pre online<br/>(tokens 1..min(P,128)-1)<br/>+ Keep Token-0 BOS in FP32"]
        Kpre --> Sub["Subtract μ_pre<br/>δk = k_pre - μ_pre"]
        Est --> Sub
        Sub --> RoPE["Standard RoPE +<br/>PR #21038 Hadamard FWHT"]
        RoPE --> Pack["Pack into Post-RoPE KV<br/>Q4_0 (4.5b) / KV3_0 (3.25b) / KV2_0 (2.25b)"]
    end

    subgraph Decode["2. FlashAttention Decode (fattn-vec.cuh)"]
        Q["Query q_m"] --> AB["PREP_Q: Precompute (α_p, β_p)<br/>once per head"]
        Pack --> DP4A["Fast dp4a Residual Dot Product<br/>q_m · R(ωt) δk_t"]
        AB --> Rec["4-VGPR Tile Recurrence<br/>exact sincosf at tile start +<br/>unit complex step across tile<br/>(0 HBM reads!)"]
        DP4A --> Sum["Exact Attention Logit<br/>s_t = residual + C_m(t)"]
        Rec --> Sum
    end
```

### Three Engineering Details That Make It Fast & Rock-Solid
1. **4-VGPR In-Register Tile Recurrence (`<0.25%` error all the way to `128K` tokens):**
   Computing `sincosf(omega_p * t)` for every token $t$ inside the inner FlashAttention loop would be ALU-heavy. Instead, inside [`fattn-vec.cuh`](experiments/kvfold/ropedemod_llamacpp_a07831a.patch), each lane computes exact `sincosf(omega_p * t_tile_start)` **once per tile**, and steps across rows inside the tile via a 4-VGPR complex multiply `(c, s) *= (dc, ds)` — summed across lanes for free by the existing `warp_reduce_sum`! On true `fattn-vec` kernels up to **`T = 131,072` tokens**, relative carrier error stays at **`0.248%` (`StdRoPE`)** and **`0.188%` (`YaRN`)**, vs `94.2%` when zeroed (`380×` falsification jump!).
2. **Two New Hardware-Accelerated (`dp4a`) Gaussian Lloyd-Max KV Formats:**
   After `RoPE-Demod` + Sylvester Hadamard rotation, each 64-element block of residuals is nearly isotropic zero-mean Gaussian $\mathcal{N}(0, \sigma^2)$. Uniform rounding wastes precision on the tails, so we added two native GGML types with `QK = 64` and `v_dot4_i32_i8` (`dp4a`) FlashAttention dot products:
   - **`KV3_0` (`26 B / 64 elems = 3.25 bpw`, `4.92×` less VRAM than FP16):** `fp16` RMS scale + 24B packed 3-bit indices (`2+1` bitplanes) mapping to int8-scaled 8-level Gaussian Lloyd-Max centroids.
   - **`KV2_0` (`18 B / 64 elems = 2.25 bpw`, `7.11×` less VRAM than FP16):** `fp16` RMS scale + 16B packed 2-bit indices mapping to 4-level Gaussian Lloyd-Max centroids `{-100, -30, +30, +100} * 0.015104`.
3. **Why Token-0 BOS Keep Is Included & Why `v_mu` Is OFF by Default:**
   - Token `0` (the BOS attention sink) is a massive single-token outlier; keeping token `0` in FP32 inside the tiny `0.33–0.75 MiB` `demod_state` buffer costs essentially zero memory and interacts **super-additively** with K-carrier demodulation on bias-free models like `Llama-3.1-8B`!
   - Early prototypes also subtracted a Value mean `v_mu`. Native 5-way ablation proved `v_mu` **hurts** on `14/18` native cells (`7/9` core cells and `6/6` at `q4_0`/`kv3_0`) while adding an extra kernel launch (`k_rope_demod_add_vmu`). Turning `v_mu` OFF by default both **improved accuracy** and **slashed decode latency**!

---

## 3. Core Native `llama.cpp` Results (Frozen Binary, Default `no_vmu`)

All core tables below were generated from a single SHA-256-pinned build of [`llama-ropedemod`](experiments/kvfold/ropedemod_llamacpp_a07831a.patch) (base `llama.cpp` commit `a07831a`, Nov 2026 mainline with PR #21038 Hadamard KV rotation ON), verified by automated Markdown-vs-JSON audit ([audit_report_numbers.py](experiments/kvfold/audit_report_numbers.py): `460/460` checks pass).

### A. Core 4-Model WikiText-2 Perplexity (`c = 4096`, `32,768` processed / `16,376` scored tokens)
From [results_native_ppl_all.json](experiments/kvfold/results_native_ppl_all.json):

| Model (`Q4_K_M`) | `f16` (`RD=0`) | `f16` (`RD=1` Parity) | `q4_0` (`RD=0`, PR #21038) | **`q4_0` (`RD=1`)** | `kv3_0` (`RD=0`) | **`kv3_0` (`RD=1`)** | `kv2_0` (`RD=0`) | **`kv2_0` (`RD=1`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** | `8.331` | `8.330` (`-0.01%`) | `4,190.5` *(collapse)* | **`8.421` (`+1.08%`)** | `60,091` *(collapse)* | **`8.725` (`+4.73%`)** | `18,017` *(collapse)* | **`10.479` (`+25.79%`)** |
| **Qwen2.5-7B-Inst** | `6.430` | `6.427` (`-0.05%`) | `2,643.7` *(collapse)* | **`6.477` (`+0.72%`)** | `8,744` *(collapse)* | **`6.614` (`+2.85%`)** | `18,724` *(collapse)* | **`7.408` (`+15.20%`)** |
| **Llama-3.1-8B-Inst** *(no bias)* | `6.682` | `6.682` (`-0.01%`) | `6.782` (`+1.49%`) | **`6.720` (`+0.57%`)** | `7.207` (`+7.85%`) | **`6.866` (`+2.75%`)** | `11.074` (`+65.72%`) | **`7.741` (`+15.85%`)** |
| **Mistral-7B-Inst** *(no bias)* | `5.264` | `5.265` (`+0.01%`) | `5.296` (`+0.60%`) | **`5.286` (`+0.41%`)** | `5.392` (`+2.42%`) | **`5.316` (`+0.99%`)** | `6.328` (`+20.21%`) | **`5.616` (`+6.67%`)** |

**What jumps out immediately:**
- **Pristine upstream reproduction:** An untouched, 0-edit checkout of mainline `llama.cpp` `a07831a` reproduces the exact Qwen collapse (`Qwen2.5-1.5B q4_0 = 3,361.79` vs fork `3,361.57`; `Qwen2.5-7B q4_0 = 1,992.45` vs fork `1,987.57` at `c=2048`).
- **Bias-free models win big too!** Even with zero `k_proj.bias`, `RoPE-Demod` cuts quantization PPL error at `c=4096` by **`61.5% / 65.0% / 75.9%`** on `Llama-3.1-8B` and **`31.8% / 59.1% / 67.0%`** on `Mistral-7B` across `q4_0 / kv3_0 / kv2_0`!

### B. Why BOTH Hadamard AND `RoPE-Demod` Are Essential (Native Ablations)
Two native ablations inside `llama.cpp` ([results_native_ablation_and_pristine.json](experiments/kvfold/results_native_ablation_and_pristine.json), [results_rot_factorial.json](experiments/kvfold/results_rot_factorial.json)) prove neither trick alone is enough:

1. **K-Carrier Demod vs. BOS-Only (`c=2048`):**
   - On **`Qwen2.5-7B` (`kv3_0`)**: `RD=0` collapses (`8,166` PPL); **`BOS-only` STILL collapses (`24,642` PPL!)**; **`K-only (no BOS)` rescues it completely (`5.652` PPL)**; combined `Full no_vmu` reaches **`5.607`** (`+2.99%`).
   - On **`Llama-3.1-8B` (`kv2_0`)**: `RD=0` is `+64.5%`, `BOS-only` is `+55.6%`, `K-only` is `+49.4%`, and **combining both drops error to `+15.7%`** — a `4.1×` super-additive synergy!
2. **2×2 Factorial (`Hadamard OFF/ON` × `RoPE-Demod OFF/ON`):**
   - On `Qwen2.5-1.5B`: `No-Rot + RD=1` still hits `101.2` (`kv3_0`) and `1,209.2` (`kv2_0`) PPL! Only **`Hadamard + RoPE-Demod`** yields `7.752` (`kv3_0`) and `9.400` (`kv2_0`). **The two stages are genuinely complementary:** `RoPE-Demod` kills the spinning DC carrier, and Hadamard spreads the remaining residual outliers evenly for Gaussian Lloyd-Max!

---

## 4. Extended Multi-Architecture & Multi-Domain Anti-Fluke Stress Tests

### A. Extended 10-Model Multi-Architecture Sweep (`1B → 35B`, 14 Models Total Incl. `Qwen4`!)
To verify that `RoPE-Demod` is not a small-model or single-family fluke, we evaluated **10 additional diverse architectures** in native `llama.cpp` ([bench_extended_models_ppl.py](experiments/kvfold/bench_extended_models_ppl.py), [results_extended_models_ppl.json](experiments/kvfold/results_extended_models_ppl.json)), bringing total native coverage to **14 models across 8+ architectures** (`4` core + `8` frozen-binary extended + `Qwen3.8-27B` + brand-new **`Qwen4-35B-A3B`** with QSA sparse attention & Engram):

![14-Model KV3_0 and KV2_0 Scaling Across Architectures](figures/fig_rd1_13model_scaling.png)

| Model (Arch / Head Dim) | `f16` (`RD=0`) | `f16` (`RD=1`) | `q4_0` (`RD=0` → **`RD=1`**) | `kv3_0` (`RD=0` → **`RD=1`**) | `kv2_0` (`RD=0` → **`RD=1`**) | Error Reduction (`kv3_0` / `kv2_0`) |
|---|---:|---:|---:|---:|---:|---:|
| **Llama-3.2-1B-BF16** (`D=64`, no bias) | `12.191` | `-0.00%` | `+4.80%` → **`+1.11%`** | `+35.85%` → **`+7.88%`** | `+825.9%` → **`+36.46%`** | **`4.5×` / `22.6×`** |
| **Ministral-3-8B-Q8_0** (Mistral-3) | `5.502` | `+0.00%` | `+0.42%` → **`+0.28%`** | `+2.23%` → **`+1.64%`** | `+13.69%` → **`+8.54%`** | **`1.4×` / `1.6×`** |
| **Qwen2.5-Coder-14B** (`Q5_K_M`, 14B dense) | `6.675` | `-0.05%` | `+0.27%` → `+0.38%` | `+3.66%` → **`+1.11%`** | `+17.53%` → **`+5.50%`** | **`3.3×` / `3.2×`** |
| **DeepSeek-R1-Distill-32B** (`Q2_K`, 32B) | `5.781` | `+0.27%` | `+0.76%` → **`+0.61%`** | `+4.77%` → **`+2.53%`** | *(crash)* → **`+9.11%`** | **`1.9×` / —** |
| **Qwen3-Coder-30B-A3B** (30B MoE, QK-norm) | `7.234` | `-0.17%` | `+1.37%` → **`+0.31%`** | `+12.44%` → **`+2.42%`** | `+202.0%` → **`+12.94%`** | **`5.1×` / `15.6×`** |
| **Qwen-AgentWorld-35B-A3B** (35B MoE, hybrid) | `4.873` | `-0.03%` | `+0.27%` → **`+0.06%`** | `+1.14%` → `+1.40%` | `+5.09%` → **`+4.56%`** | `0.8×` / **`1.1×`** |
| **Qwen4-35B-A3B-UD-IQ2_XS** (35B MoE, DeltaNet+QSA+Engram) | `5.121` | `-0.20%` | `-0.05%` → **`-0.16%`** | **`+0.56%`** → `+0.75%` | **`+1.91%`** → `+2.54%` | *Hybrid QSA (`kv3/kv2` <+2%)* |
| **Qwen3.5-9B-Q8_0** (`D=256`, 75% DeltaNet) | `6.039` | `-0.06%` | `+0.36%` → **`+0.26%`** | `+1.70%` → **`+0.61%`** | `+6.38%` → **`+5.18%`** | **`2.8×` / `1.2×`** |
| **Qwen3.5-4B-Q8_0** (`D=256`, 75% DeltaNet) | `7.500` | `+0.04%` | `+0.54%` → **`+0.49%`** | `+0.90%` → `+1.11%` | `+6.07%` → `+7.86%` | *Boundary (4B QK-norm)* |
| **Qwen3.8-27B-Q3_K_M** (`D=256`, 75% DeltaNet) | `6.467` | `-0.05%` | `+0.16%` → **`+0.15%`** | `+1.00%` → `+1.25%` | `+5.62%` → **`+4.48%`** | `0.8×` / **`1.3×`** |

*(Note: For `Qwen4-35B-A3B`, we backported upstream `llama.cpp`'s 5-line `qwen4` pre-tokenizer, wired the identical `RoPE-Demod` block into `qwen4exp.cpp`'s `build_attn_qsa()`, and added `KV2_0`/`KV3_0` support to `getrows.cu` for QSA's indexer cache; all 95/95 C++/HIP unit tests continue to pass `95/95`.)*

**Cross-architecture takeaway (14 native models!):**
- **Massive, consistent wins on every pure full-attention Transformer (`1B → 32B`):** At `2.25 bpw (kv2_0)`, `RoPE-Demod` cuts PPL error by **`15.6×`** on 30B MoE `Qwen3-Coder-30B-A3B` (`+202% → +12.9%`, despite QK-norm and zero `k_proj.bias`!), **`22.6×`** on `Llama-3.2-1B` (`+826% → +36.5%`), **`3.2×`** on `Qwen2.5-Coder-14B` (`+17.5% → +5.5%`), and **`1.6×`** on `Ministral-3-8B`.
- **Clean architectural boundary on 75%-DeltaNet / 25%-partial-RoPE hybrids (`Qwen3.5-4B`, `Qwen3.8-27B`, `Qwen4-35B-A3B`):** When 75% of layers are linear Gated DeltaNet and the remaining 25% use QK-norm + 25% partial RoPE (only 6.25% of total layer-dims are rotary), our native **`KV3_0` / `KV2_0` Lloyd-Max caches alone** already compress KV memory `4.9×–7.1×` at near-zero PPL cost (`Qwen4-35B-A3B`: **`+0.56%`** at `3.25 bpw`, **`+1.91%`** at `2.25 bpw`), while `RoPE-Demod` PPL deltas are modest/flat. Yet as Section 5B shows, even on `35B-A3B` hybrids (`Qwen-AgentWorld-35B-A3B`, `Qwen4-35B-A3B`), real multi-step reasoning tasks still benefit!

### B. Multi-Domain Perplexity: Python Code & Math CoT (`24 / 24` Wins!)
To verify that `RoPE-Demod` is not a WikiText-2 prose artifact, we ran frozen-binary `llama-perplexity` (`c=2048, chunks=12`) on two completely out-of-distribution domains ([bench_multidomain_ppl.py](experiments/kvfold/bench_multidomain_ppl.py), [results_multidomain_ppl.json](experiments/kvfold/results_multidomain_ppl.json)): **Python Code** (`HumanEval + MBPP`) and **Math Chain-of-Thought** (`GSM8K` test solutions). `RoPE-Demod` beats `RD=0` on **24 out of 24 quantizer cells (100%)** across all 4 models and both domains:

![Multi-Domain Python Code & Math PPL and 2x2 Hadamard Factorial](figures/fig_rd2_multidomain_and_factorial.png)

| Domain & Model | `f16` (`RD=0` / `RD=1`) | `q4_0` (`RD=0` → **`RD=1`**) | `kv3_0` (`RD=0` → **`RD=1`**) | `kv2_0` (`RD=0` → **`RD=1`**) | `kv2_0` Error Cut |
|---|---:|---:|---:|---:|---:|
| **Python Code** — `Qwen2.5-7B` | `1.634` (`+0.02%`) | `+17,053%` → **`+0.29%`** | `+190,727%` → **`+1.10%`** | `+484,126%` → **`+7.07%`** | **`68,447×`** |
| **Python Code** — `Llama-3.1-8B` | `1.932` (`-0.04%`) | `+0.52%` → **`+0.29%`** | `+3.00%` → **`+0.83%`** | `+29.33%` → **`+6.82%`** | **`4.3×`** |
| **Python Code** — `Mistral-7B` | `1.856` (`-0.02%`) | `+0.22%` → **`+0.11%`** | `+0.79%` → **`+0.62%`** | `+11.23%` → **`+3.17%`** | **`3.5×`** |
| **Python Code** — `Qwen2.5-Coder-14B` | `1.515` (`-0.01%`) | `+0.21%` → **`+0.03%`** | `+0.56%` → **`+0.22%`** | `+6.07%` → **`+1.72%`** | **`3.5×`** |
| **Math CoT** — `Qwen2.5-7B` | `2.665` (`-0.00%`) | `+20,777%` → **`+0.59%`** | `+117,164%` → **`+0.93%`** | `+197,255%` → **`+5.64%`** | **`34,999×`** |
| **Math CoT** — `Llama-3.1-8B` | `2.782` (`-0.01%`) | `+0.87%` → **`+0.03%`** | `+3.24%` → **`+1.45%`** | `+28.14%` → **`+6.63%`** | **`4.2×`** |
| **Math CoT** — `Mistral-7B` | `2.480` (`+0.02%`) | `+0.25%` → **`+0.07%`** | `+1.40%` → **`+0.52%`** | `+9.28%` → **`+3.21%`** | **`2.9×`** |
| **Math CoT** — `Qwen2.5-Coder-14B` | `2.424` (`+0.01%`) | `+0.16%` → **`+0.07%`** | `+0.99%` → **`+0.29%`** | `+5.39%` → **`+1.53%`** | **`3.5×`** |

---

## 5. Real Generative Tasks, Hard Long-Context Retrieval & Fair SOTA Comparison

### A. Native `llama-server` Reasoning & Long-Context Retrieval (`Qwen2.5-7B` & `Llama-3.1-8B`)
From [results_native_tasks.json](experiments/kvfold/results_native_tasks.json) (exact greedy decoding, Wilson 95% CIs, paired two-sided McNemar + Holm-Bonferroni):

| Model | Config | bpw | KV VRAM vs F16 | GSM8K (`n=100`) | ARC-Challenge (`n=200`) | 8K NIAH | 16K NIAH |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B** | `f16_rd0` (exact) | `16.00` | `1.00×` | `78.0%` | `92.5%` | `10/10` | `10/10` |
| | `q4_0_rd0` *(PR #21038)* | `4.50` | `3.55×` | `3.0%` *(collapse)* | `19.0%` *(collapse)* | `0/10` | `0/10` |
| | **`q4_0_rd1` (Ours)** | **`4.50`** | **`3.55×`** | **`83.0%`** ($p_{\text{Holm}}=1.0$) | **`91.0%`** ($p_{\text{Holm}}=1.0$) | **`10/10`** | **`10/10`** |
| | **`kv3_0_rd1` (Ours)** | **`3.25`** | **`4.92×`** | **`74.0%`** ($p_{\text{Holm}}=1.0$) | **`91.0%`** ($p_{\text{Holm}}=1.0$) | **`10/10`** | **`10/10`** |
| | **`kv2_0_rd1` (Ours)** | **`2.25`** | **`7.09×`** | **`71.0%`** ($p_{\text{Holm}}=1.0$) | `83.0%` ($p_{\text{Holm}}=0.0004$) | **`9/10`** | **`10/10`** |
| **Llama-3.1-8B** | `f16_rd0` (exact) | `16.00` | `1.00×` | `84.0%` | `79.5%` | `10/10` | `10/10` |
| | `q4_0_rd0` *(PR #21038)* | `4.50` | `3.55×` | `78.0%` | `80.0%` | `10/10` | `10/10` |
| | **`q4_0_rd1` (Ours)** | **`4.50`** | **`3.55×`** | **`82.0%`** | **`81.0%`** | **`10/10`** | **`10/10`** |
| | `kv3_0_rd0` | `3.25` | `4.92×` | `78.0%` | `75.5%` | `10/10` | `10/10` |
| | **`kv3_0_rd1` (Ours)** | **`3.25`** | **`4.92×`** | **`80.0%`** | **`79.0%`** | **`10/10`** | **`10/10`** |
| | `kv2_0_rd0` | `2.25` | `7.10×` | `46.0%` | `44.5%` | `10/10` | `9/10` |
| | **`kv2_0_rd1` (Ours)** | **`2.25`** | **`7.10×`** | **`69.0%`** (**+23.0 pts**, $p_{\text{Holm}}=0.0003$) | **`71.0%`** (**+26.5 pts**, $p_{\text{Holm}}<10^{-10}$) | **`10/10`** | **`10/10`** |

### B. Large-Model (`14B → 35B`, incl. `Qwen4`) Hard High-Discrimination Suite & Direct `q4_0` Head-to-Head
To stress-test where KV compression delivers the highest real-world value — **large dense and MoE models (`14B`, `27B`, `30B-A3B`, `35B-A3B`, `Qwen4-35B-A3B`)** plus `7B/8B` controls — we ran a hard, high-discrimination native `llama-server` suite ([bench_hard_validation.py](experiments/kvfold/bench_hard_validation.py), [results_hard_validation.json](experiments/kvfold/results_hard_validation.json)):
1. **Real executable coding (`HumanEval`, all `164` Python problems, live unit-test execution, `pass@1`)**
2. **Disjoint random-sample math reasoning (`GSM8K-rand`, `n = 150`, seed `20261206`, disjoint from `0..99`)** & **10-way `MMLU-Pro` (`n = 200`)**
3. **RULER Multi-Key Retrieval (`MK-NIAH-6`):** `6` distinct vault keys scattered across `8K` and `16K` haystacks (`60` keys/length; reports per-key recall and strict all-6-exact trials)
4. **RULER Multi-Hop Variable Tracking (`VT-5hop`, `8K`, `n = 15`):** 5-hop pointer chains (`V0 → V1 → … → V4`) across an 8K haystack with distractors

![Large-Model Hard Tasks: Qwen3-30B-A3B Bitrate Ladder and 8B-35B Paired Gains](figures/fig_rd4_hard_tasks.png)

#### 1. Large Models (`14B → 35B`) — Full Bitrate Ladder Including Direct `q4_0` (`4.50 bpw`) Comparison

| Large Model | Config | `bpw` | KV Savings | HumanEval (`164`) | GSM8K-rand (`150`) | MK-6 `8K` (all-6) | MK-6 `16K` (all-6) | VT-5hop `8K` (`15`) | Paired McNemar (`RD=0 → 1`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-Coder-30B-A3B** *(30B MoE, QK-norm, no bias)* | `f16_rd0` | `16.00` | `1.00×` | `86.6%` (`142/164`) | `86.7%` (`130/150`) | `100%` (`10/10`) | *(OOM >12K)* | `100%` (`15/15`) | — |
| | `q4_0_rd0` *(stock 4b)* | `4.50` | `3.56×` | `84.8%` (`139/164`) | `81.3%` (`122/150`) | `100%` (`10/10`) | `100%` (`10/10`) | `100%` (`15/15`) | — |
| | **`q4_0_rd1` (Ours)** | `4.50` | `3.56×` | **`86.6%` (`142/164`)** | **`85.3%` (`128/150`)** | **`100%` (`10/10`)** | **`100%` (`10/10`)** | **`100%` (`15/15`)** | HE `+8/-5`; GSM `+10/-4` (`p=0.18`) |
| | `kv3_0_rd0` *(Hadamard)* | `3.25` | `4.92×` | `66.5%` (`109/164`) | `70.7%` (`106/150`) | `96.7%` (`8/10`) | `93.3%` (`7/10`) | `73.3%` (`11/15`) | — |
| | **`kv3_0_rd1` (Ours)** | **`3.25`** | **`4.92×`** | **`86.0%` (`141/164`)** | **`84.0%` (`126/150`)** | **`100%` (`10/10`)** | **`100%` (`10/10`)** | **`100%` (`15/15`)** | **HE `+35/-3` ($p=6.7\times10^{-8}$); GSM `+25/-5` ($p=3.3\times10^{-4}$)** |
| | `kv2_0_rd0` *(Hadamard)* | `2.25` | `7.11×` | `14.0%` (`23/164`) | `5.3%` (`8/150`) | `0.0%` (`0/10`) | `0.0%` (`0/10`) | `0.0%` (`0/15`) | — |
| | **`kv2_0_rd1` (Ours)** | **`2.25`** | **`7.11×`** | **`80.5%` (`132/164`)** | **`64.0%` (`96/150`)** | **`100%` (`10/10`)** | **`90.0%` (`6/10`)** | **`40.0%` (`6/15`)** | **HE `+109/-0` ($p=3.1\times10^{-33}$); GSM `+88/-0` ($p=6.5\times10^{-27}$)** |
| **Qwen2.5-Coder-14B** *(14B dense, `Q5_K_M`)* | `f16_rd0` | `16.00` | `1.00×` | `89.0%` (`146/164`) | `76.0%` (`114/150`) | `100%` (`10/10`) | *(OOM >12K)* | `93.3%` (`14/15`) | — |
| | `q4_0_rd0` / `rd1` | `4.50` | `3.56×` | `87.8%` / `87.2%` | `77.3%` / `77.3%` | `100%` / `100%` | `100%` / `100%` | `100%` / `93.3%` | `p=1.0` (both near-FP16) |
| | `kv3_0_rd0` / **`rd1`** | `3.25` | `4.92×` | `84.8%` / **`86.0%`** | `78.0%` / **`79.3%`** | `100%` / `100%` | `100%` / `100%` | `100%` / `93.3%` | HE `+7/-5`; GSM `+8/-6` (`p=0.77`) |
| | `kv2_0_rd0` / **`rd1`** | **`2.25`** | **`7.11×`** | `75.6%` / **`84.8%`** | `72.0%` / **`76.0%`** | `95.0%` / **`100%`** | `96.7%` / **`100%`** | `86.7%` / `86.7%` | **HE `+21/-6` ($p=0.0059$); GSM `+16/-10`** |
| **Qwen-AgentWorld-35B-A3B** *(35B MoE, hybrid)* | `f16_rd0` | `16.00` | `1.00×` | — | `76.0%` (`114/150`) | `100%` (`10/10`) | *(OOM >12K)* | `86.7%` (`13/15`) | — |
| | `q4_0_rd0` / `rd1` | `4.50` | `3.56×` | — | `77.3%` / `73.3%` | `100%` / `100%` | `100%` / `100%` | `80.0%` / **`100%`** | GSM `p=0.31`; VT `+3/-0` (`p=0.25`) |
| | `kv3_0_rd0` / **`rd1`** | `3.25` | `4.92×` | — | `65.3%` / **`74.0%`** | `100%` / `100%` | `100%` / `100%` | `86.7%` / `80.0%` | **GSM `+24/-11` ($p=0.041$)** |
| | `kv2_0_rd0` / **`rd1`** | **`2.25`** | **`7.11×`** | — | `62.0%` / **`72.7%`** | `100%` / `100%` | `100%` / `100%` | `80.0%` / **`86.7%`** | **GSM `+26/-10` ($p=0.011$)** |
| **Qwen4-35B-A3B** *(35B MoE, DeltaNet+QSA+Engram)* | `f16_rd0` | `16.00` | `1.00×` | `74.4%` (`122/164`) | `83.3%` (`125/150`) | `100%` (`10/10`) | *(OOM >12K)* | `60.0%` (`9/15`) | — |
| | `q4_0_rd0` / `rd1` | `4.50` | `3.56×` | `78.7%` / `75.6%` | `80.0%` / **`83.3%`** | `100%` / `100%` | `100%` / `100%` | `80.0%` / `66.7%` | HE `p=0.33`; GSM `p=0.42` |
| | `kv3_0_rd0` / **`rd1`** | **`3.25`** | **`4.92×`** | `76.8%` / **`79.3%`** | `77.3%` / **`82.7%`** | `100%` / `100%` | `100%` / `100%` | `60.0%` / **`73.3%`** | GSM `+13/-5` (`p=0.096`); HE `+10/-6` |
| | `kv2_0_rd0` / **`rd1`** | `2.25` | `7.11×` | `73.2%` / **`77.4%`** | `80.0%` / `78.7%` | `100%` / `100%` | `100%` / `100%` | `66.7%` / `53.3%` | HE `+11/-4` (`p=0.118`) |
| **Qwen3.8-27B** *(27B dense, 75% DeltaNet, `no_think`, boundary)* | `f16_rd0` / `f16_rd1` | `16.00` | `1.00×` | `72.0%` / `73.8%` | `49.3%` / `50.0%` | `100%` / `100%` | *(OOM >12K)* | `93.3%` / `93.3%` | **Exact F16 task parity!** |
| | `kv3_0_rd0` / `rd1` | `3.25` | `4.92×` | `74.4%` / `73.8%` | `48.7%` / `48.0%` | `100%` / `100%` | `100%` / `100%` | **`93.3%`** / `60.0%` | Neutral (`p=1.0` HE/GSM; `-5` VT) |
| | `kv2_0_rd0` / `rd1` | `2.25` | `7.11×` | **`76.2%`** / `72.0%` | **`50.0%`** / `45.3%` | `100%` / `100%` | `100%` / `100%` | `60.0%` / `66.7%` | Neutral (`p=0.092` HE; `p=0.27` GSM) |

#### 2. Mid-Size `7B/8B` Hard-Suite Controls (`Qwen2.5-7B` & Bias-Free `Llama-3.1-8B`)

| Model | Config | HumanEval (`164`) | GSM8K-rand (`150`) | MMLU-Pro (`200`) | MK-6 `8K` (all-6) | MK-6 `16K` (all-6) | VT-5hop `8K` (`15`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B-Inst** | `f16_rd0` | `65.9%` (`108/164`) | — | — | `100%` (`10/10`) | `100%` (`10/10`) | `73.3%` (`11/15`) |
| | `q4_0_rd0` *(PR #21038)* | `0.0%` (`0/164`) | — | — | `0.0%` (`0/10`) | `0.0%` (`0/10`) | `0.0%` (`0/15`) |
| | **`q4_0_rd1` (Ours)** | **`66.5%` (`109/164`)** | — | — | **`100%` (`10/10`)** | **`100%` (`10/10`)** | `60.0%` (`9/15`) |
| | **`kv3_0_rd1` (Ours)** | **`62.2%` (`102/164`)** | — | — | **`98.3%` (`9/10`)** | **`100%` (`10/10`)** | **`86.7%` (`13/15`)** |
| | `kv2_0_rd1` (Ours) | `50.0%` (`82/164`) | — | — | `70.0%` (`0/10`) | `66.7%` (`1/10`) | `13.3%` (`2/15`) |
| **Llama-3.1-8B-Inst** *(no bias)* | `f16_rd0` | — | `77.3%` (`116/150`) | `38.0%` (`76/200`) | `100%` (`10/10`) | `100%` (`10/10`) | `100%` (`15/15`) |
| | `q4_0_rd0` / `rd1` | — | `78.0%` / `76.7%` | `36.0%` / `34.5%` | `100%` / `100%` | `100%` / `100%` | `86.7%` / **`100%`** |
| | `kv3_0_rd0` / `rd1` | — | `75.3%` / `74.7%` | `35.0%` / `34.0%` | `100%` / `100%` | `98.3%` / **`100%`** | `80.0%` / `80.0%` |
| | `kv2_0_rd0` *(PR #21038)* | — | `32.7%` (`49/150`) | `19.0%` (`38/200`) | `66.7%` (`1/10`) | `28.3%` (`0/10`) | `6.7%` (`1/15`) |
| | **`kv2_0_rd1` (Ours)** | — | **`63.3%`** (**+30.7 pts**, $p=3.2\times10^{-10}$) | **`23.0%`** (`+4.0 pts`) | **`80.0%`** (`+13.3`) | **`73.3%`** (**+45.0 pts**) | **`60.0%`** (**+53.3 pts / `9×`**, $p=0.0078$) |

**Four crystal-clear takeaways from the large-model hard suite:**
1. **`kv3_0 + RoPE-Demod` (`3.25 bpw`) matches or beats stock 4-bit `q4_0` (`4.50 bpw`) across ALL 6 paired models while using 28% less KV VRAM:** On `Qwen3-Coder-30B-A3B` it beats stock `q4_0` on both HumanEval (`86.0%` vs `84.8%`) and GSM8K (`84.0%` vs `81.3%`); on `Qwen4-35B-A3B` it beats stock `q4_0` (`79.3%` vs `78.7%` HE, `82.7%` vs `80.0%` GSM8K); on `Qwen2.5-Coder-14B`, `AgentWorld-35B-A3B`, and `Llama-3.1-8B` it is statistically indistinguishable from `q4_0` ($p \ge 0.36$); and on `Qwen2.5-7B` it crushes collapsed `q4_0` (`62.2%` vs `0.0%`, $p=3.9\times10^{-31}$).
2. **Cross-bitrate leap on 14B–35B models:** On `Qwen3-Coder-30B-A3B`, `2.25-bit kv2_0 + RoPE-Demod` (`80.5%` HumanEval) beats `3.25-bit kv3_0` without `RoPE-Demod` (`66.5%`) by **`+14.0` pts** at **31% less KV RAM**; on `Qwen2.5-Coder-14B` (`84.8%`) it ties `kv3_0_rd0`; and on `Qwen-AgentWorld-35B-A3B` (`72.7%` GSM8K) it beats `kv3_0_rd0` (`65.3%`) by **`+7.4` pts**!
3. **16K context unlocked on a 16 GiB GPU:** All five 14B–35B models OOM in `FP16` KV cache at 16K context on our 16 GiB Radeon VII; `kv3_0 + RoPE-Demod` hits **`100.0%` (`10/10` all-6 exact)** on 16K Multi-Key RULER on **every single one of them** (`30B-A3B`, `14B`, `27B`, `35B-A3B`, `Qwen4-35B-A3B`).
4. **Honest 2-bit & hybrid limits:** At `2.25 bpw`, multi-hop 5-hop pointer tracking still degrades vs FP16 on `30B-A3B` (`100% → 40%`), `Llama-3.1-8B` (`100% → 60%`), and `Qwen2.5-7B` (`73% → 13%`), making **`KV3_0` (`3.25 bpw`) the recommended near-lossless default**. And on `Qwen3.8-27B` (75% DeltaNet + 25% partial RoPE), `kv3_0`/`kv2_0` are already lossless at `RD=0`, whereas `RD=1` is neutral/slightly lower (`p \ge 0.09`) — confirming that `RoPE-Demod` should be **enabled on full-attention models and optionally auto-gated off on low-partial-RoPE DeltaNet hybrids** where `KV3_0`/`KV2_0` alone suffice!

### C. Fair Comparison Against 2024–2026 SOTA (`PolarQuant`, `TurboQuant`, `KIVI`, `RRC-KV`)
From [results_sota_scaling_fair.json](experiments/kvfold/results_sota_scaling_fair.json) (**strictly causal post-128 PPL**, `n=4` sequences per length, identical Token-0 FP16 protection for ALL methods):

| Model & Seq Len (2-bit K+V) | FP16 | `Sylvester+Unif32` (`2.50b`) | `PolarQuant` (`2.23b`) | `TurboQuant-MSE` (`2.25b`) | `RRC-KV` (`2.25b`) | `KIVI g64` (`R=0`, `2.50b`) | **`RoPE-Demod` (`R=0`, `2.25b`, Ours)** | `KIVI R128` *(+128-tok FP16 sliding window)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** `1K` | `9.25` | `20,082` | `9,637` | `137,609` | `14.71` (`+59%`) | `16.70` (`+81%`) | **`11.61` (`+25.5%`)** | `9.62` (`+4.0%`) |
| **Qwen2.5-1.5B** `8K` | `7.78` | `52,593` | `35,504` | `68,294` | `15.88` (`+104%`) | `15.85` (`+104%`) | **`9.90` (`+27.3%`)** | `8.31` (`+6.8%`) |
| **Llama-3.1-8B** `1K` | `7.75` | `18.29` (`+136%`) | `10.63` (`+37%`) | `10.85` (`+40%`) | `10.67` (`+38%`) | `9.31` (`+20%`) | **`8.77` (`+13.2%`)** | `7.90` (`+2.0%`) |
| **Llama-3.1-8B** `4K` | `5.96` | `17.95` (`+201%`) | `9.04` (`+52%`) | `9.05` (`+52%`) | `8.56` (`+44%`) | `7.33` (`+23%`) | **`6.81` (`+14.3%`)** | `6.13` (`+2.8%`) |
| **SmolLM2-1.7B** (`D=64`, `2K`) | `9.26` | `143.5` (`+1449%`) | `42.26` (`+356%`) | `26.07` (`+181%`) | `22.25` (`+140%`) | `14.93` (`+61%`) | **`12.26` (`+32.4%`)** | `9.93` (`+7.2%`) |

**Two honest takeaways:**
1. **Apples-to-apples (`R=0`, zero recent FP16 buffer):** `RoPE-Demod` strictly beats **all 6 SOTA baselines on 100% of models and context lengths**, and crucially stays **flat with context length** (`+25.5% → +27.3%` from `1K → 8K`), whereas post-RoPE `RRC-KV` steadily drifts out of phase (`+59.0% → +104.2%`).
2. **Orthogonal sliding FP16 recent-128 window (`KIVI R128`):** Keeping the most recent 128 tokens unquantized in FP16 gives huge local next-token PPL gains (`+2.0%`–`+6.8%`) because local context dominates language-model perplexity. That recent-window trick is completely orthogonal and can be stacked on top of `RoPE-Demod` as well!

### D. Independent 8-Pillar Skeptical Torture Test (`525` Items × `7` Configs × `2` Large Models = `7,350` Generations)
To stress-test every real-world serving failure mode with **zero overlap** against GSM8K, HumanEval, or synthetic needle tests, we built an independent 11-benchmark suite ([bench_skeptic_suite.py](experiments/kvfold/bench_skeptic_suite.py), [results_skeptic_suite.json](experiments/kvfold/results_skeptic_suite.json)) spanning programmatic instruction following (**`IFEval`**), strict EvalPlus Python unit tests (**`MBPP+`**), 6-subtask symbolic reasoning (**`BBH`**), 10-way **`MMLU-Pro`**, non-English multilingual math (**`MGSM zh/ja/de`**), real 10K–19K comprehension (**`LongBench-v2`** & **`HotpotQA-16K`** 2-hop Wikipedia multi-doc QA), **6-turn stateful chat with live KV cache prefix reuse (`cache_prompt=True`)**, **non-greedy production sampling (`temp=0.6, top_p=0.95`)**, **adversarial repetitive server-log prefix poisoning** (`~400` tokens of identical K8s logs right at tokens `0..400` attacking online $\mu_{\text{pre}}$), and **strict nested JSON schema extraction**.

![Independent 8-Pillar Skeptical Suite across Qwen3-Coder-30B-A3B and Qwen2.5-Coder-14B](figures/fig_rd5_skeptic_suite.png)

#### Pooled 525-Item Ladder & Exact Two-Sided McNemar Statistics (`Qwen3-Coder-30B-A3B` & `Qwen2.5-Coder-14B`)

| Model | `f16` (`16b`) | `q4_0 RD=0` | `q4_0 + RD` | `kv3_0 RD=0` | **`kv3_0 + RD`** | `kv2_0 RD=0` | **`kv2_0 + RD`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-Coder-30B-A3B** *(all 11 tasks, `n=525`)* | `72.2%` (`379/525`) | `69.7%` (`366/525`) | **`71.4%` (`375/525`)** | `58.3%` (`306/525`) | **`70.1%` (`368/525`)** | `12.6%` (`66/525`) | **`49.7%` (`261/525`)** |
| **Qwen2.5-Coder-14B** *(9 shared tasks, `n=480`)* | `67.5%` (`324/480`) | `67.7%` (`325/480`) | `66.5%` (`319/480`) | `64.8%` (`311/480`) | **`67.7%` (`325/480`)** | `59.4%` (`285/480`) | **`62.9%` (`302/480`)** |
| **Qwen2.5-Coder-14B** *(all 11 @ `24K`, `n=525`)* | *(OOM >16K)* | `65.5%` (`344/525`) | `64.4%` (`338/525`) | `63.2%` (`332/525`) | **`65.1%` (`342/525`)** | `57.7%` (`303/525`) | **`61.5%` (`323/525`)** |

- **Per-benchmark breakdown (`Qwen3-Coder-30B-A3B`, `kv3_0 RD=0 → kv3_0 + RD`, 11/11 wins, pooled McNemar `+92/-30`, $p = 1.65\times10^{-8}$):**
  `IFEval` `65.0% → 73.3%`, `MBPP+` `65.0% → 66.2%`, `BBH` `51.1% → 72.2%` (`+21.1 pts`), `MMLU-Pro` `48.0% → 59.0%`, `MGSM zh/ja/de` `60.0% → 66.7%`, `LongBench-v2 (10K–19K)` `48.0% → 68.0%`, `HotpotQA-16K` `40.0% → 60.0%`, `6-Turn Live KV-Reuse` `73.3% → 93.3%` (`89/90` fields), `Temp=0.6` `66.7% (4 loops) → 80.0% (0 loops)`, `Adv Log Poison` `56.7% → 66.7%`, `Strict JSON` `86.7% → 100.0%`.
  - Pooled **`kv3_0 + RD` (`70.1%`) matches stock `q4_0` (`69.7%`, $p=0.91$) at 28% less KV VRAM** and is statistically indistinguishable from full **`f16` (`72.2%`, $p=0.24$)**.
  - At **`kv2_0` (`2.25 bpw`)**, `RoPE-Demod` wins **11/11 benchmarks** (`12.6% → 49.7%`, `+205/-10`, $p = 1.88\times10^{-48}$), while honestly still trailing `f16` by `-22.5 pts` (largest gaps on `BBH` `42.2%` vs `81.1%` and `Adv Log Poison` `33.3%` vs `73.3%`).
- **`Qwen2.5-Coder-14B` (`kv3_0 + RD` & `kv2_0 + RD`):**
  - On the 9 shared tasks (`n=480`), **`kv3_0 + RD` (`67.7%`) hits exact parity with both `f16` (`67.5%`, $p=1.0$) and stock `q4_0` (`67.7%`, $p=1.0$)** — recovering `IFEval` `51.7% → 60.0%` and `BBH` `64.4% → 73.3%`, with `100%` (`90/90`) on 6-turn live KV-reuse and `100%` strict JSON (though on the small-`n` `14B` 24K long-context sets `kv3_0 RD=0` slightly edged `RD=1`: `LongBench-v2` `40%` vs `32%`, `HotpotQA-16K` `55%` vs `45%`).
  - At **`kv2_0`**, `RoPE-Demod` improves `57.7% → 61.5%` (`+60/-40`, $p=0.0569$), winning 8/11 tasks including `MBPP+` (`58.8% → 65.0%`), `BBH` (`60.0% → 67.8%`), `Adv Log Poison` (`50.0% → 66.7%`), `MultiTurn KV-Reuse` (`93.3% → 100%`), `LongBench-v2` (`36.0% → 44.0%`), and `HotpotQA-16K` (`45.0% → 50.0%`).

---

## 6. Real Hardware Speed & 128K VRAM Capacity (AMD Radeon VII `gfx906`)

![Fair SOTA Context Scaling and Native Radeon VII Speed vs 128K VRAM](figures/fig_rd3_sota_and_speed.png)

From [results_native_speed_vram.json](experiments/kvfold/results_native_speed_vram.json) (`llama-bench -ngl 99 -fa 1 -p 512 -n 64 -r 2`):

| Model (`Q4_K_M`) | Config | `tg64` @ `16K` | `tg64` @ `32K` | vs Same-Quant `RD=0` @32K | vs `q8_0` @32K | vs `f16` @32K | KV VRAM @ `128K` | Fits 128K on 16 GiB GPU? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen2.5-7B** (`GQA=7`) | `f16_rd0` | `40.03` | `23.69 tok/s` | — | `-1.1%` | `1.00×` | `7,168 MiB` | OK |
| | `q8_0_rd0` | `38.25` | `23.95 tok/s` | — | `1.00×` | `+1.1%` | `3,808 MiB` | OK |
| | **`q4_0_rd1`** | **`56.04`** | **`41.98 tok/s`** | `-21.7%` | **`+75.3%`** | **`+77.2%`** | **`2,016 MiB`** | **OK (`3.55×` less)** |
| | **`kv3_0_rd1`** | **`45.03`** | **`31.02 tok/s`** | **`-10.9%`** | **`+29.5%`** | **`+30.9%`** | **`1,456 MiB`** | **OK (`4.92×` less)** |
| | **`kv2_0_rd1`** | **`51.45`** | **`37.68 tok/s`** | `-16.0%` | **`+57.3%`** | **`+59.1%`** | **`1,008 MiB`** | **OK (`7.09×` less)** |
| **Llama-3.1-8B** (`GQA=4`) | `f16_rd0` | `72.69` | `61.05 tok/s` | — | `+246%` | `1.00×` | *(16,384 MiB)* | **OOM / FAIL** |
| | `q8_0_rd0` | `29.55` | `17.63 tok/s` | — | `1.00×` | `0.29×` | `8,704 MiB` | OK |
| | **`q4_0_rd1`** | **`50.29`** | **`35.63 tok/s`** | `-22.5%` | **`+102.1%`** | `0.58×` | **`4,608 MiB`** | **OK (`3.55×` less)** |
| | **`kv3_0_rd1`** | **`37.91`** | **`24.66 tok/s`** | **`-14.8%`** | **`+39.9%`** | `0.40×` | **`3,328 MiB`** | **OK (`4.92×` less)** |
| | **`kv2_0_rd1`** | **`45.84`** | **`31.66 tok/s`** | `-16.5%` | **`+79.6%`** | `0.52×` | **`2,304 MiB`** | **OK (`7.10×` less)** |

**Honest speed breakdown:**
- Because `RD=0` is compile-time specialized out, turning `RoPE-Demod` OFF has **`~0.0%` overhead** vs pristine mainline `a07831a`.
- Turning `RoPE-Demod` ON (`no_vmu`) costs **`-10.9%` to `-14.8%`** (`kv3_0`), **`-16.0%` to `-16.5%`** (`kv2_0`), and **`-21.7%` to `-22.5%`** (`q4_0`) vs the *same* quantizer with `RD=0` at `32K` (and only `1.8%–3.6%` on prefill `pp512`).
- On `Qwen2.5-7B` (`GQA=7`), where `f16` cannot use power-of-2 GQA tile coalescing, `RoPE-Demod` is **`+31%` to `+77%` faster than `f16`**! On `Llama-3.1-8B` (`GQA=4`), `f16` hits `61 tok/s` via tile FA while `RoPE-Demod` beats `q8_0` by **`+40%` to `+102%`** and unlocks **128K context in `2.3 GiB` VRAM** where `f16` OOMs.

---

## 7. Honest Limitations & Audit Caveats

We subjected `RoPE-Demod` to two rounds of hostile review ([claude-ropedemod-review-v2.md](claude-ropedemod-review-v2.md)) and report every real boundary condition openly:

1. **Clear architectural boundary (when to turn `RoPE-Demod` ON vs. `KV3_0`/`KV2_0` alone):** On **100% full-attention RoPE models** (`7B → 32B` dense & MoE, with or without `k_proj.bias` or QK-norm, e.g., `Qwen3-Coder-30B-A3B`, `Qwen2.5-Coder-14B`, `Llama-3.1-8B`, `Qwen2.5-7B`), `RoPE-Demod` delivers massive, statistically overwhelming wins (`+9` to `+66.5` pts on hard tasks, $p$ down to $3\times10^{-33}$). On **75%-DeltaNet + 25%-partial-RoPE hybrids** (`Qwen3.5-4B`, `Qwen3.8-27B`, `Qwen4-35B-A3B`), only 6.25% of layer-dimensions are rotary, so our native **`KV3_0`/`KV2_0` Lloyd-Max caches alone** already achieve near-FP16 quality (`+0.56%–1.91%` PPL on `Qwen4-35B-A3B`) while `RoPE-Demod` ranges from modestly helpful (`AgentWorld-35B`, `Qwen4-35B`) to neutral/slightly noisy (`Qwen3.8-27B`, `Qwen3.5-4B`).
2. **Chaotic recurrent drift on 64-layer hybrid `Qwen3.8-27B`:** On standard Transformers, teacher-forced F16 `RD=1` vs `RD=0` parity has `0/12` top-1 flips (`KL ≤ 2e-3`). On 64-layer hybrid DeltaNet `Qwen3.8-27B`, tiny FP16 carrier rounding gets amplified by recurrent state dynamics (`dec KL = 0.695`, `2/12` flips), yet both full WikiText-2 PPL (`6.4638` vs `6.4671`, `-0.051%`) and full real-task accuracy (`f16_rd1` vs `f16_rd0`: HumanEval `73.8%` vs `72.0%`, GSM8K `50.0%` vs `49.3%`, MK-6 `100%` vs `100%`, VT-5hop `93.3%` vs `93.3%`) confirm **zero real-task degradation**.
3. **Adversarial repetitive prefixes:** Estimating $\mu_{\text{pre}}$ online from tokens `1..127` handles realistic domain shifts (`Python`/`JSON` prefixes stay within `+0.1%–0.6%` at `q4_0`), but a pathological single-token prefix (`"the " × 180`) degrades `Qwen2.5-7B kv2_0` from `+22%` to `+91%` (still rescuing `95,895 → 12.44` PPL).
4. **Scope:** Targets single-stream contiguous 1D full-GPU inference (`-ngl 99`, `n_seq_max=1`, `-fa on`, $D \in \{64, 128, 256\}$). Non-suffix `seq_rm`, non-identity position gaps, and 2D M-RoPE image batches are explicitly guarded and rejected/bypassed rather than silently corrupted (`95/95` C++/HIP unit tests pass).

---

### Reproducibility & Artifact Index
- Native `llama.cpp` C++/HIP patch (base commit `a07831a`): [ropedemod_llamacpp_a07831a.patch](experiments/kvfold/ropedemod_llamacpp_a07831a.patch)
- Full provenance & audited technical report: [ROPEDEMOD_RESULTS.md](ROPEDEMOD_RESULTS.md), [audit_report_numbers.py](experiments/kvfold/audit_report_numbers.py)
- Hostile reviews: [claude-ropedemod-review.md](claude-ropedemod-review.md), [claude-ropedemod-review-v2.md](claude-ropedemod-review-v2.md)
- Core & extended benchmark scripts/JSONs: [`experiments/kvfold/`](experiments/kvfold)
