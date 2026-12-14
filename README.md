# LLM Inference Research (`AeroX2/llm-research`)

Hands-on systems & quantization research for running large language models efficiently on consumer GPUs (primarily AMD Radeon VII `gfx906`, 16 GiB HBM2) and custom hardware — with native `llama.cpp` C++/HIP implementations, statistical testing, and hostile self-audits.

### Research Index
1. **[RoPE-Demod + Native `KV3_0` / `KV2_0`](PAPER_ROPEDEMOD.md)** *(Latest — Dec 2026)* — Online helical carrier-demodulated post-RoPE KV-cache quantization (`3.25 bpw` / `2.25 bpw` `dp4a` Gaussian Lloyd-Max) built natively into `llama.cpp`. Full provenance report: [ROPEDEMOD_RESULTS.md](ROPEDEMOD_RESULTS.md) · Patch: [ropedemod_llamacpp_a07831a.patch](experiments/kvfold/ropedemod_llamacpp_a07831a.patch).
2. **[BitSpike-KV](PAPER_BITSPIKE_KV.md)** — Uncertainty-aware progressive bit-plane KV-cache quantization + validation report ([BITSPIKE_VALIDATION.md](BITSPIKE_VALIDATION.md)).
3. **[ODSA-4D](PAPER_ODSA4D.md)** — 4D vector-quantized KV/weight exploration.
4. **[SF-2D-64 + Single-HIP-Graph Decode](PAPER_SF2D_VQ.md)** — Zero-data Hadamard 2D-Gaussian weight VQ & single-HIP-Graph Qwen2 decoder on Radeon VII.
5. **[FPGA vs. GPU LLM Inference (`Qwen3.8-27B`)](BLOG_FPGA_QWEN38.md)** — Yosys UltraScale+ synthesis, Icarus Verilog simulation, and JEDEC HBM2/HBM2e scheduling.
6. **Archived Studies:** [HS-Sobol-SC (with GPU control post-mortem)](experiments/sc_snn/PAPER_HS_SOBOL.md) · [Bi-Spiking SwiGLU](experiments/sc_snn/PAPER_BISPIKE.md).

---

## Featured Research: RoPE-Demod + Native `KV3_0` / `KV2_0`

> **Intuition-First Paper:** [**`PAPER_ROPEDEMOD.md`**](PAPER_ROPEDEMOD.md) — *Cracking Post-RoPE KV-Cache Quantization with Online Helical Carrier Demodulation*
> **Full Provenance & Audited Technical Report:** [**`ROPEDEMOD_RESULTS.md`**](ROPEDEMOD_RESULTS.md) · **Hostile Reviews:** [Round 1](claude-ropedemod-review.md) · [Round 2](claude-ropedemod-review-v2.md)
> **Prior-Art Attribution:** Independently preceded in positional carrier decomposition (removing the pre-RoPE per-head carrier and regenerating its attention-score contribution during decode) by **Luo et al., *CarrierKV* (`arXiv:2611.26857`, Nov 2026)**, which targeted an edge ASIC accelerator with 4-bit NVFP4. Full credit for the carrier decomposition idea belongs to CarrierKV; our contribution is the pure-software native `llama.cpp` GPU FlashAttention implementation (4-VGPR in-register recurrence, zero-calibration online estimation, `dp4a` `KV3_0`/`KV2_0` Lloyd-Max formats, and `1B → 35B` benchmarks).

### What `RoPE-Demod` Does (in 30 Seconds)
Before RoPE rotates each token's Key vector, almost every Transformer's pre-RoPE Keys share a **huge constant offset** $\mu_{\text{pre}}$ (even in bias-free models like `Llama-3.1-8B` and QK-norm MoE models like `Qwen3-Coder-30B-A3B`). When RoPE spins $\mu_{\text{pre}}$ by position $t$, it turns into a **giant deterministic spinning helix** $R(\omega t)\mu_{\text{pre}}$ carrying **70–96%** of the Key's energy. Orthogonal rotations like Hadamard (`QuaRot`, `PolarQuant`, `TurboQuant`, `llama.cpp` PR #21038) preserve L2 norm and waste most quantization bits encoding that useless spinning wave.

`RoPE-Demod` fixes this cleanly inside native `llama.cpp` (`0` offline calibration, `<1 MiB` state):
1. **Strip $\mu_{\text{pre}}$ *before* RoPE** (estimated online from the first 128 prefill tokens; token 0 BOS sink kept exact in FP32).
2. **Quantize only the tiny zero-mean residual** after standard RoPE + Hadamard into `Q4_0` (`4.50 bpw`), or our new `dp4a`-accelerated Gaussian Lloyd-Max KV formats **`KV3_0` (`3.25 bpw`, `4.92×` less VRAM)** and **`KV2_0` (`2.25 bpw`, `7.11×` less VRAM)**.
3. **Restore the exact carrier dot product analytically inside FlashAttention (`fattn-vec.cuh`)** using a 4-VGPR in-register `cos/sin` tile recurrence — **zero extra HBM reads per KV token**!

![RoPE-Demod Large-Model Hard Tasks (8B to 35B)](figures/fig_rd4_hard_tasks.png)

### Headline Large-Model Results (`14B → 35B`, incl. `Qwen4-35B-A3B` & Direct `q4_0` Head-to-Head)
All numbers below come from live native `llama-server` runs on an AMD Radeon VII (16 GiB HBM2) in [results_hard_validation.json](experiments/kvfold/results_hard_validation.json): executable Python **HumanEval (164)**, disjoint random-sample **GSM8K (150)**, **RULER 6-Key Multi-Needle (8K & 16K)**, and **5-Hop Variable Tracking (8K)**.

| Model | Config | `bpw` | KV VRAM | HumanEval (`164`) | GSM8K-rand (`150`) | MK-6 `8K / 16K` | VT-5hop `8K` | Paired McNemar (`RD=0 → 1`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3-Coder-30B-A3B`** | `f16` baseline | `16.00` | `1.00×` | `86.6%` (`142/164`) | `86.7%` (`130/150`) | `100%` / *(OOM)* | `100%` (`15/15`) | — |
| *(30B MoE, QK-norm, no bias)* | Stock `q4_0` (`RD=0`) | `4.50` | `3.56×` | `84.8%` (`139/164`) | `81.3%` (`122/150`) | `100% / 100%` | `100%` (`15/15`) | — |
| | **`q4_0 + RoPE-Demod`** | `4.50` | `3.56×` | **`86.6%` (`142/164`)** | **`85.3%` (`128/150`)** | **`100% / 100%`** | **`100%` (`15/15`)** | Exact FP16 HumanEval tie |
| | `kv3_0` (`RD=0`) → **`kv3_0 + RD`** | **`3.25`** | **`4.92×`** | `66.5%` → **`86.0%`** (**+19.5 pts**) | `70.7%` → **`84.0%`** (**+13.3 pts**) | `97/93%` → **`100/100%`** | `73%` → **`100%`** | **HE `p=6.7e-8`, GSM `p=3.3e-4`** |
| | `kv2_0` (`RD=0`) → **`kv2_0 + RD`** | **`2.25`** | **`7.11×`** | `14.0%` → **`80.5%`** (**+66.5 pts**) | `5.3%` → **`64.0%`** (**+58.7 pts**) | `0/0%` → **`100/90%`** | `0%` → **`40%`** | **HE `p=3.1e-33`, GSM `p=6.5e-27`** |
| **`Qwen2.5-Coder-14B`** | `q4_0` (`RD=0 / 1`) | `4.50` | `3.56×` | `87.8%` / `87.2%` | `77.3%` / `77.3%` | `100% / 100%` | `100%` / `93%` | Near FP16 (`89.0% / 76.0%`) |
| *(14B dense, `Q5_K_M`)* | `kv3_0` (`RD=0`) → **`kv3_0 + RD`** | `3.25` | `4.92×` | `84.8%` → **`86.0%`** | `78.0%` → **`79.3%`** | `100% / 100%` | `100%` / `93%` | Matches `q4_0` at `-28%` KV |
| | `kv2_0` (`RD=0`) → **`kv2_0 + RD`** | **`2.25`** | **`7.11×`** | `75.6%` → **`84.8%`** (**+9.2 pts**) | `72.0%` → **`76.0%`** (`=F16`) | `95/97%` → **`100/100%`** | `86.7%` | **HE `p=0.0059`** |
| **`Qwen-AgentWorld-35B-A3B`** | `kv3_0` (`RD=0`) → **`kv3_0 + RD`** | `3.25` | `4.92×` | — | `65.3%` → **`74.0%`** (**+8.7 pts**) | `100% / 100%` | `87%` / `80%` | **GSM `p=0.041`** |
| *(35B MoE, hybrid)* | `kv2_0` (`RD=0`) → **`kv2_0 + RD`** | `2.25` | `7.11×` | — | `62.0%` → **`72.7%`** (**+10.7 pts**) | `100% / 100%` | `80%` → **`86.7%`** | **GSM `p=0.011`** |
| **`Qwen4-35B-A3B`** | `f16` / `q4_0 (0/1)` | `16 / 4.5` | `1× / 3.6×` | `74.4%` / `78.7 / 75.6%` | `83.3%` / `80.0 / 83.3%` | `100% / 100%` | `60%` / `80 / 67%` | `50 tok/s` on Radeon VII |
| *(35B MoE, DeltaNet+QSA+Engram)* | `kv3_0` (`RD=0`) → **`kv3_0 + RD`** | `3.25` | `4.92×` | `76.8%` → **`79.3%`** (`>q4_0`) | `77.3%` → **`82.7%`** (`>q4_0`) | `100% / 100%` | `60%` → **`73.3%`** | Modest (`p=0.10–0.45`, hybrid) |
| **`Qwen3.8-27B`** *(boundary)* | `kv3_0` (`RD=0 / 1`) · `kv2_0` | `3.25 / 2.25` | `4.9× / 7.1×` | `74.4 / 73.8%` · `76.2 / 72.0%` | `48.7 / 48.0%` · `50.0 / 45.3%` | `100% / 100%` | `93/60%` · `60/67%` | Honest neutral boundary (`p≥0.09`) |
| **`Llama-3.1-8B`** *(no bias)* | `kv2_0` (`RD=0`) → **`kv2_0 + RD`** | `2.25` | `7.11×` | — | `32.7%` → **`63.3%`** (**+30.7 pts**) | `67/28%` → **`80/73%`** | `6.7%` → **`60.0%`** | **GSM `p=3.2e-10`, VT `p=0.0078`** |
| **`Qwen2.5-7B`** | `q4_0` (`RD=0`) → **`q4_0 + RD`** | `4.50` | `3.56×` | `0.0%` → **`66.5%`** (`=F16`) | — | `0/0%` → **`100/100%`** | `0%` → **`60.0%`** | **HE `p=3.1e-33`** (`kv3+RD`: `62.2%`) |

### Independent 8-Pillar Skeptical Torture Test (`525` Items × `7` Configs × `2` Large Models)
To verify there is zero overfitting to GSM8K, HumanEval, or synthetic needle tests, we ran **11 brand-new benchmarks** ([bench_skeptic_suite.py](experiments/kvfold/bench_skeptic_suite.py), [results_skeptic_suite.json](experiments/kvfold/results_skeptic_suite.json)): `IFEval` (`60`), `MBPP+` (`80`), `BBH` (`90`), `MMLU-Pro` (`100`), multilingual `MGSM zh/ja/de` (`45`), real 10K–19K `LongBench-v2` (`25`), `HotpotQA-16K` (`20`), **6-turn live KV-prefix-reuse chat (`cache_prompt=True`)**, **`temp=0.6` non-greedy sampling**, **adversarial repetitive server-log prefix poisoning**, and **strict nested JSON**.

![Independent 8-Pillar Skeptical Torture Test](figures/fig_rd5_skeptic_suite.png)

| Pooled Strict Accuracy (11 Brand-New Benchmarks) | `f16` (`16b`) | `q4_0 RD=0` | `q4_0 + RD` | `kv3_0 RD=0` | **`kv3_0 + RD`** | `kv2_0 RD=0` | **`kv2_0 + RD`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-Coder-30B-A3B`** (`n=525`) | `72.2%` (`379`) | `69.7%` (`366`) | **`71.4%` (`375`)** | `58.3%` (`306`) | **`70.1%` (`368`)** | `12.6%` (`66`) | **`49.7%` (`261`)** |
| **`Qwen2.5-Coder-14B`** (`n=480` shared) | `67.5%` (`324`) | `67.7%` (`325`) | `66.5%` (`319`) | `64.8%` (`311`) | **`67.7%` (`325`)** | `59.4%` (`285`) | **`62.9%` (`302`)** |
| **`Qwen2.5-Coder-14B`** (`n=525` @ `24K`) | *(OOM >16K)* | `65.5%` (`344`) | `64.4%` (`338`) | `63.2%` (`332`) | **`65.1%` (`342`)** | `57.7%` (`303`) | **`61.5%` (`323`)** |

- **`Qwen3-Coder-30B-A3B` (`525` pooled items):** `kv3_0 + RoPE-Demod` (`70.1%`) wins **11/11 benchmarks** over `kv3_0 RD=0` (`58.3%`, McNemar `+92/-30`, **`p = 1.65e-8`**), matches stock `q4_0` (`69.7%`, `p = 0.91`) at **28% less KV VRAM**, and is statistically indistinguishable from **`f16` (`72.2%`, `p = 0.24`)** — including `93.3%` (`89/90` fields) on 6-turn live KV reuse, `0` repetition loops at `temp=0.6`, `68%` `LongBench-v2`, `60%` `HotpotQA-16K`, and `100%` strict JSON. At `kv2_0`, `RoPE-Demod` wins **11/11** (`12.6% → 49.7%`, **`p = 1.88e-48`**) while honestly trailing `f16` by `-22.5 pts`.
- **`Qwen2.5-Coder-14B` (`480` shared / `525` @ `24K`):** `kv3_0 + RoPE-Demod` (`67.7%`) hits **exact parity** with both `f16` (`67.5%`, `p = 1.0`) and stock `q4_0` (`67.7%`, `p = 1.0`), unlocking 24K `LongBench-v2` + `HotpotQA-16K` where `f16` OOMs; `kv2_0 + RoPE-Demod` improves `57.7% → 61.5%` (`+60/-40`, `p = 0.057`, including `100%` live KV reuse and `+16.7 pts` on adversarial log poisoning).

### Practical Comparison vs. Common `KV8` (`q8_0`, `8.50 bpw`)
| KV Format | Quality vs `FP16` / `KV8` *(full-attn models)* | KV VRAM vs `KV8` (`vs FP16`) | Measured 32K Decode vs `KV8` *(Radeon VII)* | Recommended Role |
|---|---:|---:|---:|---|
| **`KV8` (`q8_0`, `8.50 bpw`)** | Baseline (`~FP16` parity) | `1.0×` (`1.88×`) | `1.0×` (`17.6–24.0 tok/s`) | Zero-compromise baseline when VRAM is plentiful |
| **`q4_0 + RD` (`4.50 bpw`)** | **~0 to −1 pt** *(71.4% vs 72.2% on 30B)* | **`1.9×` smaller** (`3.56×`) | **`+75% to +102%` faster** | Safest drop-in `KV8` replacement |
| **`kv3_0 + RD` (`3.25 bpw`)** | **~0 to −2 pts** *(statistically tied w/ F16)* | **`2.6×` smaller** (`4.92×`) | **`+30% to +40%` faster** | **Best overall VRAM / quality / speed sweet spot** |
| **`kv2_0 + RD` (`2.25 bpw`)** | **−5 to −22 pts** *(real loss on deep logic)* | **`3.8×` smaller** (`7.11×`) | **`+57% to +80%` faster** | Ultra-long context only (when higher bits OOM) |

### Key Takeaways, Speed & Honest Architectural Boundaries
- **`KV3_0 + RoPE-Demod` (`3.25 bpw`, `4.92×` smaller KV) is the near-lossless sweet spot:** Matches or beats stock 4-bit `q4_0` (`4.50 bpw`) across all 6 paired models while using **28% less KV VRAM**, and achieves **100% (`10/10` all-6)** on 16K RULER on every 14B–35B model where `f16` OOMs on 16 GiB VRAM.
- **Broad anti-fluke coverage:** Tested across **14 native models (`1B → 35B`)**, **24/24 (100%) wins** on out-of-domain Python Code & Math CoT PPL ([fig_rd1](figures/fig_rd1_13model_scaling.png), [fig_rd2](figures/fig_rd2_multidomain_and_factorial.png)), beats all **6 zero-buffer SOTA baselines** (`PolarQuant`, `TurboQuant`, `KIVI g64`, `RRC-KV`) from `1K–8K` ([fig_rd3](figures/fig_rd3_sota_and_speed.png)), and passes **`95/95`** C++/HIP unit tests.
- **Real Radeon VII speed & 128K capacity:** `RoPE-Demod` adds `-10.9%` to `-22.5%` decode overhead vs. the *same* quantizer with `RD=0` at `32K`, while dropping from `f16`/`q8_0` to `q4_0`/`kv3_0`/`kv2_0` + `RoPE-Demod` runs **`+31%` to `+77%` faster than `f16`** on `Qwen2.5-7B` (`31–42 tok/s` vs `23.7`), **`+40%` to `+102%` faster than `q8_0`** on `Llama-3.1-8B` (`25–36 tok/s` vs `17.6`), and fits **128K context in `2.3–3.3 GiB`** where `f16` (`16.4 GiB`) OOMs.
- **Honest architectural boundary:** `RoPE-Demod` delivers its largest gains on **100% full-attention RoPE GQA models** (`Qwen3-30B / 235B / 480B`, `Qwen2.5-14B / 32B / 72B`, `Devstral`, `Llama-3.1 / 3.3`, `Mistral`, `DeepSeek-R1-Distill`). On **75%-DeltaNet + 25%-partial-RoPE hybrids** (`Qwen3.8-27B`, `Qwen4-35B-A3B`, `Qwen3.5-4B`), only ~6.25% of layer-dims are rotary — our native **`KV3_0` / `KV2_0` formats alone** already give `4.9×–7.1×` KV compression at near-zero PPL cost (`+0.56% / +1.91%` on `Qwen4-35B-A3B`), while `RoPE-Demod` itself is neutral-to-modest.

### Quick `RoPE-Demod` Reproduction (`llama.cpp` `a07831a`)
```bash
# 1. Apply the self-contained C++/HIP patch to upstream llama.cpp (base commit a07831a)
git clone https://github.com/ggml-org/llama.cpp llama-ropedemod
cd llama-ropedemod && git checkout a07831a
git apply ../experiments/kvfold/ropedemod_llamacpp_a07831a.patch

# 2. Build (ROCm example for gfx906; replace -DGGML_HIP=ON with -DGGML_CUDA=ON for NVIDIA)
cmake -B ../build-ropedemod -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DCMAKE_BUILD_TYPE=Release
cmake --build ../build-ropedemod --target llama-perplexity llama-server llama-bench -j$(nproc)

# 3. Run near-lossless 3.25-bit KV3_0 + RoPE-Demod (4.92x KV VRAM compression)
LLAMA_KV_ROPE_DEMOD=1 ../build-ropedemod/bin/llama-server \
  -m /path/to/model.gguf -ngl 99 -fa on -c 32768 -np 1 -ctk kv3_0 -ctv kv3_0

# 4. Reproduce figures & audit every number against raw JSONs
python experiments/kvfold/make_ropedemod_figures.py
python experiments/kvfold/audit_report_numbers.py
```

---

## Previous Study: BitSpike-KV: Uncertainty-Aware Progressive Bit-Plane KV-Cache Quantization

> **Paper:** [**`PAPER_BITSPIKE_KV.md`**](PAPER_BITSPIKE_KV.md) — *BitSpike-KV: Uncertainty-Aware Progressive Bit-Plane KV-Cache Quantization with Selective Key Refinement and Sparse Value Fetching* (9 models / 5 families from `1.5B` to `72B-AWQ` + hybrid `D=256` `Qwen3.5-4B` + cold-L2 0-spill hostile audit + live `llama.cpp` HIP backend on AMD Radeon VII `gfx906`).

![BitSpike-KV Scaling, Hostile Zero-Spill Audit, and Real llama.cpp Integration](figures/fig18_bitspike_scaling_and_audit.png)

> **Evaluation status (2026-11-30):** The historical 80/80 passkey score is teacher-forced token matching, not free-running generation. Broader task evaluation is documented in [BITSPIKE_VALIDATION.md](BITSPIKE_VALIDATION.md), which distinguishes completed checks, running experiments, and publication blockers.


## BitSpike-KV Historical Results (9 Models / 5 Families + Cold-L2 Audit + Live `llama.cpp`)

| Benchmark (`1.5B → 72B-AWQ` & Hybrid `D=256`) | FP16 Dense | Hadamard-4b | TurboQuant-3b | KIVI-2b | No $+2\text{b}$ K-Ref | **BitSpike-Fast** | **BitSpike-Bal / Acc** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stored KV VRAM** | `16.0 b/el` (`1.0×`) | `4.13 b/el` (`3.88×`) | `3.13 b/el` (`5.12×`) | `2.13 b/el` | `4.19 b/el` | **`4.19 b/el` (`3.82×`)** | **`4.19 b/el` (`3.82×`)** |
| **`Qwen2.5-7B` 20×4k PPL** (`G=7`, FP16 wt) | `10.4584` | `10.4909` (`+0.31%`) | `11.1193` (`+6.32%`) | `11.0394` (`+5.55%`) | `14.0934` (`+34.8%`) | **`10.6216`** (`1.52 b/e`) | **`10.5892` / `10.5784`** |
| **`Llama-3.1-8B` 20×4k PPL** (`G=4`, bias-free) | `9.1149` | `9.2730` (`+1.73%`) | `10.2533` (`+12.49%`) | `9.5176` (`+4.42%`) | `13.0340` (`+43.0%`) | **`9.4945`** (`1.33 b/e`) | **`9.3840` / `9.2911`** |
| **`Mistral-7B-v0.3` 20×4k PPL** (`G=4`, bias-free) | `6.7542` | `6.7951` (`+0.60%`) | `6.9467` (`+2.85%`) | `7.0541` (`+4.44%`) | `7.4193` (`+9.85%`) | **`6.8562`** (`1.41 b/e`) | **`6.8072` / `6.7764`** |
| **`Qwen2.5-14B-AWQ` 20×4k PPL** (`48L, W4`) | `9.1506` | `9.2390` (`+0.97%`) | `9.6328` (`+5.27%`) | `9.4348` (`+3.11%`) | `11.1058` (`+21.4%`) | **`9.2365`** (`+0.94%`) | **`9.2371` / `9.2225`** |
| **`Qwen2.5-32B-AWQ` 10×4k PPL** (`64L, W4`) | `7.2720` | `7.3081` (`+0.50%`) | `7.5795` (`+4.23%`) | `7.4237` (`+2.09%`) | `7.9133` (`+8.82%`) | **`7.2805`** (`+0.12%`) | **`7.2492` (`-0.31%`) / `7.2755`** |
| **`Qwen2.5-72B-AWQ` 5×4k PPL** (`80L, W4`) | `7.6399` | `7.6443` (`+0.06%`) | `7.8390` (`+2.61%`) | `7.7282` (`+1.16%`) | `8.4943` (`+11.2%`) | `7.9280` (`+3.77%`*) | `7.8660` / **`7.7844` (`+1.89%`)** |
| **`Qwen3.5-4B` Hybrid 10×4k PPL** (`24Δ+8F, d=256`) | `7.5564` | `7.5756` (`+0.25%`) | `7.6559` (`+1.32%`) | `8.1709` (`+8.13%`) | `7.7300` (`+2.30%`) | **`7.5816`** (`+0.33%`) | **`7.5833` / `7.5777`** |
| **Teacher-forced 8-model 5-vault 8k passkey matching (`80` trials)** | `80/80` | `80/80` | `77/80` | `66/80` | `62/80` | **`78/80`** | **`79/80` / `80/80` (`100%`)** |
| **Real 32L `Llama-3.1-8B` (`B=8, 16k`)** | `27.549 ms` (`16.8 GB`) | `30.221 ms` | `40.770 ms` | — | — | **`11.170 ms` (`2.47×`, `4.39 GB`)** | **`11.436 ms` (`2.41×`)** |
| **Real 80L `Qwen2.5-72B-AWQ` (`B=8, 16k`, 0-spill, cold-L2)** | `114.038 ms` (`41.9 GB`) | `142.724 ms` | — | — | — | **`52.479 ms` (`2.17×`, `10.98 GB`)** | **`54.518 ms` / `59.971 ms`** |
| **Cold-L2 0-Spill Audit (`Llama3-8B B=8, 16k`)** | `885.4 µs` | `INT4_Reg: 895.2` / `SkipV: 619.4` | `TQ3_0Spl: 1187.4 µs` | — | — | **`BS+FWHT: 399.0 µs`** | **`2.22× FP16 / 1.55× SkipV / 2.98× TQ3`** |
| **Live `llama.cpp` `14B-Q5_K_M` (`d=16k, B=1, -r 5`)** | `18.88 t/s` (`8.962 PPL`) | `Q4_0: 30.53 t/s` (`9.009`) | — | — | — | **`31.54 t/s` (`31.82` ss; `+3.3%` vs Q4_0)** | **`9.009 PPL` (`2×4k` = 8,192 tok)** |

- **Key Contributions & Audited Reality:** (1) **Nested Conditional Voronoi `2b→4b` Sphere Codebook** sits within `1.40%` of optimal unconstrained 4-bit Lloyd-Max (`MSE 0.00955` vs `0.00942` at $d=128$; `0.00969` vs `0.00955` at $d=256$); (2) **Uncertainty-Aware Two-Sided Residual Gate + GQA-Union Coalescing** skips `92.8–98.8%` of Stage-2 tokens on real 16k activations in a single sorting-free $O(L)$ pass (`1.33–1.83 b/el` exact kernel traffic counting full `142 B/survivor` Stage-2 reads/writes), composing cleanly with `W4` AWQ weights up to `32B` (`-0.31%` ΔPPL) and saving `30.96 GB` KV VRAM on `72B-AWQ` (`B=8, 16k`); (3) **Cold-L2 (32 MB Flush) 0-Spill Audit & Live `llama.cpp` Backend:** Compiler-verified 0 VGPR spills across every audited kernel (openly fixing earlier 69-VGPR `tq3_v3<7>` and 7-VGPR `fp16_v3<8>` spills plus a `tq3_pyt` `/ sqrt(d)` bug on `SmolLM2`/`Qwen3.5`), including timed on-GPU `Q/O` FWHT (`3.8–6.6 µs/layer`), BitSpike-KV delivers **`1.85–3.89×` vs `FP16`, `1.81–2.49×` vs `INT4_Reg`, `1.55–2.31×` vs `INT4_SkipV`, and `2.25–5.24×` vs `TQ3_0Spl`** on cold HBM. In live `llama.cpp` on `14B-Q5_K_M` (`B=1, 16k`), it reaches **`31.54 tok/s`** (`31.82` steady-state) — `+67.0%` vs slow `gfx906` `F16` (`18.88 tok/s`), `+3.3%` (`+4.2%` steady-state) vs stock `Q4_0` (`30.53 tok/s`, `-2.1%` at `4k`), matching `Q4_0` perplexity (`9.0092`, `+0.52%` vs `F16`) across `8,192` real prose tokens. *(Honest limitations: 80-layer `72B-AWQ` needs `BitSpike-Acc` to keep drift at `+1.89%`; 3:1 hybrid DeltaNet models like `Qwen3.8-27B` spend only ~9% of `B=1, 16k` time in full attention; and $\kappa\sigma_i$ is an empirical heuristic margin, not a tight Chernoff bound.)* We adopt strictly causal Smooth-K key centering (SageAttention, ICLR 2025; NSNQuant) uniformly across rotational baselines.

```bash
# Quick BitSpike-KV Reproduction (gfx906)
hipcc --offload-arch=gfx906 -O3 -shared -fPIC experiments/novel_quant/kernels/bitspike_kv_v4.hip -o /tmp/libbitspike_kv_v4.so
hipcc --offload-arch=gfx906 -O3 -shared -fPIC experiments/novel_quant/kernels/audit_fast_baselines.hip -o /tmp/libaudit_fast_baselines.so
python experiments/novel_quant/run_hostile_audit.py
python experiments/novel_quant/generate_bitspike_fig18.py && python experiments/novel_quant/audit_bitspike_paper.py
```

---

## Previous Study: Zero-Data Hadamard 2D-Gaussian Vector Quantization (`SF-2D-64`) & Single-HIP-Graph Decode on AMD Radeon VII

> **Audit-Clean Single-Artifact Paper:** [**`PAPER_SF2D_VQ.md`**](PAPER_SF2D_VQ.md) — *Zero-Data Hadamard Sign-Factored 2D-Gaussian Vector Quantization (`SF-2D-64`) and Single-HIP-Graph Decode on AMD Radeon VII (`gfx906`)*. *(Note: independently preceded in 2D-Gaussian weight VQ by HIGGS, NAACL 2025.)*

![Single-Artifact Speed-Quality Trade-off on AMD Radeon VII](figures/fig10_sfvq_pareto.png)

## Headline Verified Single-Artifact Results (AMD Radeon VII `gfx906`, 16 GB HBM2)

Every HIP-Graph row below is produced by **one single packed model artifact** (verified by SHA-256 across speed, prefill, non-overlapping PPL, stratified 14-subject `MMLU-Pro(420)`, live `HumanEval(164)`, and `Decimal`-scored `GSM8K(150)`), with **runtime speedups** explicitly separated from **quantizer quality gains** by including same-runtime `HIP-Graph Q4_0` and an equal-kernel 16-level 1D Gaussian scalar control (`H-NF4+LS`). All external `llama.cpp` baselines were converted from the exact same HuggingFace checkpoints and benchmarked with `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 5`.

### `Qwen2.5-7B-Instruct` (7.62B, 28 Layers)

| Engine & Quantizer | Block Bits | Active Dec / Total Wt (GB) | `tg128` d0 (`tok/s`) | `ctx512` (`tok/s`) | `pp512` (`tok/s`) | **102,300 Unique-Tok PPL** (`95% CI`) | **MMLU-Pro (420, 14-subj)** | **HumanEval (164)** | **GSM8K (150, Decimal)** |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Dense FP16 (HF) | `16.000` | `14.1 / 15.2` | — | — | — | `10.1098` (`×1.0000`) | `39.29%` | — | — |
| `llama.cpp Q8_0` GGUF | `8.500` | `~7.5 / 8.099` | `79.86` | — | `1036.4` | `10.1146` (`×1.0005`, `[1.0002, 1.0007]`) | `40.48%` | — | — |
| `llama.cpp Q4_K_M` GGUF | `~4.85` | `~4.4 / 4.683` | `87.12` | — | `966.6` | `10.2343` (`×1.0123`, `[1.0097, 1.0152]`) | `40.24%` | — | — |
| `llama.cpp Q4_0` GGUF | `4.500` | `~4.1 / 4.431` | `99.23` | — | **`1148.3`** | `10.4142` (`×1.0301`, `[1.0259, 1.0348]`) | `36.67%` | — | — |
| `HIP-Graph W8A16` (Ref) | `8.125` | `7.181 / 8.271` | `75.09` | `61.40` | `628.2` | `10.1061` (`×0.9996`, `[0.9994, 0.9999]`) | `39.29%` | `64.63%` | `84.67%` |
| **`HIP-Graph Q4_0` (same rt)** | `4.500` | `4.225 / 5.315` | **`120.35`** | **`89.74`** | `555.3` | `10.4045` (`×1.0291`, `[1.0249, 1.0338]`) | `36.67%` | `56.10%` | `83.33%` |
| `HIP-Graph H-W4A16-SYM g=128` | `4.125` | `3.919 / 5.009` | `116.92` | `89.28` | `488.7` | `10.7629` (`×1.0646`, `[1.0586, 1.0714]`) | `36.19%` | — | — |
| `HIP-Graph H-W4A16-ASYM g=128` | `4.250` | `4.021 / 5.111` | `104.59` | `81.95` | `483.7` | `10.5144` (`×1.0400`, `[1.0354, 1.0452]`) | `39.76%` | `54.88%` | `84.00%` |
| `HIP-Graph H-NF4+LS g=128` (1D) | `4.125` | `3.919 / 5.009` | `115.96` | `87.24` | `486.7` | `10.4244` (`×1.0311`, `[1.0260, 1.0368]`) | `39.05%` | `60.98%` | **`87.33%`** |
| **`HIP-Graph SF-2D-64 g=128` (Ours)** | **`4.125`** | **`3.919 / 5.009`** | **`116.78`** | `87.08` | `487.4` | **`10.3906` (`×1.0278`, `[1.0239, 1.0321]`)** | **`41.19%`** | `60.37%` | `84.67%` |
| **`HIP-Graph SF-2D-64 g=32` (Ours)** | `4.500` | `4.225 / 5.315` | `113.43` | `85.69` | `487.9` | **`10.3515` (`×1.0239`, `[1.0201, 1.0281]`)** | **`41.43%`** | **`65.24%`** | `84.67%` |
| **`HIP-Graph SF-2D-64-M` (Ours)** | `4.46` | `4.190 / 5.280` | `111.62` | `84.55` | `502.7` | **`10.3204` (`×1.0208`, `[1.0172, 1.0249]`)** | **`41.67%`** | — | — |

- **Systems/Runtime Win:** Our single-HIP-Graph decoder + `1 KB half2` LUT GEMV kernel (`555–613 GB/s` on real packed Qwen2.5 weights) speeds up all symmetric 4-bit formats by **`+18–21%` on 7B** (`116.78–120.35` vs `99.23 tok/s`) and **`+23–28%` on 1.5B** (`324.97–336.26` vs `263.44 tok/s`) over native `llama.cpp Q4_0` on short-context `tg128` decode. Same-runtime `HIP-Graph Q4_0` is the fastest single format (`120.35` / `336.26 tok/s`, skipping `down_proj` FWHT), while `llama.cpp` remains ~2× faster on batched `pp512` prefill (`1,148` vs `487–555 tok/s`).
- **Pure 2D Joint VQ Win (`SF-2D-64`):**
  - Beats rotated uniform scalar (`H-W4A16-SYM`, `H-W4A16-ASYM`) overwhelmingly on non-overlapping PPL (`two-sided p = 0.00002` on 1.5B & 7B) and runs **`+11.7%` faster** than `H-W4A16-ASYM` (`116.78` vs `104.59 tok/s`).
  - Beats even **16-level optimal 1D Gaussian Lloyd–Max (`H-NF4+LS`)** inside the *exact same* `1 KB` LUT kernel on `1.5B g=128` (`-1.526%`, `p = 0.00002`), `1.5B g=32` (`-1.153%`, `p = 0.00002`), and `7B g=32` (`-1.612%`, `p = 0.00002`); on `7B g=128`, the PPL edge (`-0.325%`, `p = 0.1337`) and pooled 734-item difference (`+4`, `p = 0.7709`) are not statistically significant.
  - Beats **same-runtime `HIP-Graph Q4_0`** at matched `4.500 bpw` (`SF-2D g=32`) on non-overlapping PPL (`7B p = 0.0119`, `1.5B p = 0.00030`) and across **734 pooled downstream items** (`+37` net, exact two-sided McNemar **`p = 0.00057`**, clearing `p = 0.0135` independently on both 14-subject `MMLU-Pro` and `HumanEval`).

---

## Earlier Investigations, FPGA Architecture Study & Honest Post-Mortem

1. **Main GPU Paper:** [PAPER_SF2D_VQ.md](PAPER_SF2D_VQ.md) — `SF-2D-64` universal 2D-Gaussian VQ, real-weight `555–613 GB/s` `gfx906` HIP kernels, single-HIP-Graph Qwen2 decoder, full runtime-separated `llama.cpp` + `HIP-Graph Q4_0` + `H-NF4+LS` comparisons, and honest `HS-Sobol-SC` post-mortem.
2. **FPGA Architecture Deep-Dive:** [BLOG_FPGA_QWEN38.md](BLOG_FPGA_QWEN38.md) — *Can an FPGA Actually Beat a GPU on LLM Inference (Like Qwen3.8-27B)?* Real Yosys 0.52 UltraScale+ synthesis, bit-exact Icarus Verilog simulation, JEDEC 16-bank HBM2/HBM2e scheduling, and GPU vs FPGA scorecards.
3. **Archived Investigation 1 (Retracted GPU/Energy Claims):** [experiments/sc_snn/PAPER_HS_SOBOL.md](experiments/sc_snn/PAPER_HS_SOBOL.md) — includes an erratum banner pointing to `bench_gpu_control.py` (`results/gpu_same_code_control.json`), which proved exact integer multiply beats Sobol bit-counting on the exact same 1-byte GPU codes on both speed (`1.3–1.75×`) and 65k-token PPL (`5–6×` less degradation).
4. **Archived Investigation 2:** [experiments/sc_snn/PAPER_BISPIKE.md](experiments/sc_snn/PAPER_BISPIKE.md) — Two-Sided Magnitude Bi-Spiking SwiGLU (`0.5B → 27B`).

## Quick Reproduction

```bash
# 1. Compile gfx906 SF-2D-64 + HIP-Graph decode kernels
hipcc --offload-arch=gfx906 -O3 -shared -fPIC \
  experiments/sc_snn/kernels/sfvq_hip.hip -o experiments/sc_snn/kernels/libsfvq_hip.so

# 2. Real packed-weight single-layer N=1 microbenchmark (Qwen2.5-1.5B & 7B)
PYTHONPATH=. python experiments/sc_snn/bench_real_micro.py

# 3. Unified single-artifact speed + 102,300 unique-token PPL + 14-subject MMLU-Pro(420)
PYTHONPATH=. python experiments/sc_snn/eval_unified_ppl_mmlu_speed.py --model 1.5b
PYTHONPATH=. python experiments/sc_snn/eval_unified_ppl_mmlu_speed.py --model 7b

# 4. SHA-256-matched live HIP-Graph HumanEval(164) & Decimal-scored GSM8K(150)
PYTHONPATH=. python experiments/sc_snn/eval_unified_gen_7b.py

# 5. Recompute two-sided randomization & exact McNemar statistics + regenerate fig10..fig13
python experiments/sc_snn/compute_stats.py
python experiments/sc_snn/make_sfvq_figures.py
```
