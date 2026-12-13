Kernel, graph, KV-cache and harness audit is done; the number/McNemar/provenance cross-check against the raw JSONs is still running in the background. I'll deliver the full review as soon as it reports back.

One thing to know now: I could not build a pristine `a07831a` binary to independently test the "mainline collapses on Qwen2.5" claim, because writes and builds outside read-only inspection were denied in this session. That baseline will be marked as unverified in the review.

# Hostile Review: RoPE-Demod + `KV3_0`/`KV2_0`

## 1. Executive Verdict

**The mechanism is real; the write-up is not submission-ready and the fork is not mergeable.**

- **Real:** the algebra is sound and correctly implemented for the text-only, single-stream, contiguous case. Table numbers match the raw JSONs almost everywhere, and every McNemar value recomputes.
- **Not established:** the headline "unmodified mainline collapses on Qwen2.5" was never run on unmodified mainline. The unit tests that claim to prove the 4-VGPR vec carrier path do not execute that path. Tables 1–3 were produced by a binary older than the current source.
- **Overstated:** the speedups, "strictly beats all SOTA", "zero numerical change", "character-for-character parity", and the v_mu explanation.
- **Confidence:** high that the carrier-demod effect exists (~85%); low (~40%) that the framing survives independent reproduction; near zero that the v_mu "estimation noise" story is right.
- **Readiness:** workshop-grade evidence. Reject for ICML/NeurIPS/MLSys as written; NAK as a llama.cpp PR.

What I could not do: I tried to build pristine `a07831a` to test the Qwen collapse independently, but builds and writes were denied in this session. No GPU runs were made; everything below is from reading code and recomputing from JSONs. A stray `/tmp/rd_pristine_src.tar` is left over from that attempt.

## 2. C++/HIP Kernel & Systems Audit

**What checks out**
- Carrier algebra in `rope-demod.cu:251-252` (`alpha = qx·mx + qy·my`, `beta = qy·mx − qx·my`) is correct for the rotation at `rope.cu:122`.
- NORMAL/NEOX/MROPE pairing, `mscale`, and the YaRN ramp match `rope.cu:24-37,110,185,294`.
- Int8 LUTs (`0x641EE29C`, `0x7F4F2D0E`, `0x81B1D3F2`), sign-plane indexing, and Lloyd-Max thresholds are correct; CPU and GPU quantizers are identical.
- Flat `D/4` indexing in `vec_dot_fattn_vec_KQ_kv{2,3}_0` matches the existing q8_0 pattern.
- `__syncthreads` in `fwht_shared_blocks` is uniform per block; tile/mma only take F16, so in-place reconstruction never touches the live cache.

**Bugs and hazards**

1. **M-RoPE multimodal silent corruption.** The 4-track position check runs only on the first batch (`rope-demod.cu:89-98`). Later batches are only tested for `pos[t] > 0` on track 0 (`rope-demod.cu:191`), while the vec kernel and reconstruct kernel use the cell index as position (`fattn-vec.cuh:363,395`, `rope-demod.cu:347`). A text prefix of ≥8 tokens followed by an image batch on a Qwen-VL-style model stores `R_mrope(pos)(k−μ)` but restores `R(ω·cell)μ`. Every later token is wrong too, since cell index and position diverge. The unit test only puts 2D positions in the first batch (`test_kernels_unit.cpp:347-358`), so this is untested.

2. **The vec-kernel unit tests run the tile kernel.** Test 3's decode step uses a K view with `ne[1] = t0 + n_tok` (257, 4097, 16385) at `test_kernels_unit.cpp:462`. `fattn.cu:733` requires `K->ne[1] % 256 == 0` for the vec kernel. So "decode (fattn-vec ncols=1 & 2)", "n_kv=16384 zero recurrence drift", and the 203× falsification all exercise `k_rope_demod_reconstruct_kv_f16`, which has no recurrence. F16 real-model parity on GQA models also dispatches to tile (`fattn.cu:811-816`). The only tight vec-path checks are Mistral-7B F16 at ~600 tokens and the Q8 text match at 2.1K.

3. **No position-equals-cell check after the first batch.** Correctness rests entirely on the `seq_rm` guard (`llama-kv-cache.cpp:519-545`) and llama_decode's contiguity rule. `seq_add` is not rejected; it hits `GGML_ABORT` on the next decode (`llama-kv-cache.cpp:1004`), which kills the process instead of returning an error.

4. **Silent CPU fallback.** If `ggml_cuda_get_best_fattn_kernel` returns NONE (unsupported head size, per-head mask), FA falls to the CPU backend, which ignores `src[8]`/`src[9]`. K is stored centred and no carrier is added. `init_rope_demod` (`llama-kv-cache.cpp:447-483`) does not check head-dim support.

5. **Session-file format changed with no version tag** (`llama-kv-cache.cpp:2758-2764,3112-3118`). An RD=1 file loaded with RD=0 (or with `NO_VMU` flipped) contains centred residuals and is misread silently.

6. **Silent bypass on short first batches.** If the first ubatch has fewer than 8 tokens, `ready=0` for the whole session (`rope-demod.cu:79-84`). On Qwen2.5-7B that means the collapsed configuration with no warning.

7. **Float-phase mismatch at long context.** RoPE computes `(pos·θ^p)/ff` then mixes YaRN on theta (`rope.cu:110,117,27-31`). The demod computes `ω = θ^p/ff`, mixes on ω, then multiplies by `t` (`rope-demod.cu:141-146`, `fattn-vec.cuh:370`). The two round differently, at ~1e-7·θ. At t≈1e5 that is ~0.01 rad on high-frequency pairs times a carrier of magnitude 30–50. "Zero drift at 128K" is extrapolated; nothing above 27K was measured.

8. **Smaller items**
   - `getenv` in the op hot path and in two separate places (`rope-demod.cu:427`, `llama-graph.cpp:3646`).
   - `ggml-cpu.c:308-319` sets `from_float = NULL` for the new types, so any CPU path or `test-quantize-fns` segfaults.
   - The `!cpy_f16 &&` condition at `fattn-common.cuh:1604` looks dead (it only skips the fast memcpy if the lookup is non-null, which I did not confirm).
   - The F16 tile path copies all of K and V every call.
   - Token 0 is FP16, not FP32, on the half accumulation path (`fattn-vec.cuh:496`).
   - `static bool logged_rd` in graph build.
   - "Portable across CUDA" is untested: `nthreads_KQ=32` on NVIDIA gives `rd_sum[2][32]` live registers; only gfx906 was run.

## 3. Methodology, Fairness & Number Cross-Check

**Numbers:** 133/136 Table 1 cells, all of Tables 2–4, and all 32 McNemar b/c/p values match the JSONs. Mismatches are rounding-level, except:
- Diff size is +1195, not +1,118.
- ~27K NIAH prompts are 26,272–29,049 tokens, not "26.3K–27.0K".

**Provenance**
- Binaries were built Dec 5 18:58. Tables 1–3 JSONs date from Dec 4, before edits to `fattn-vec.cuh`, `fattn-common.cuh`, `llama-graph.cpp`, `rope-demod.cu`, and `llama-kv-cache.cpp`. Only `results_vmu_and_32k_niah.json` comes from the current binary.
- "Zero numerical change" (line 6) is false. The repro uses 4 chunks against 16, so no like-for-like comparison exists. Where the same cell exists on two builds it moves 0.05–0.53% (e.g. Qwen-7B `kv2_0_rd1` 7.7129 → 7.6747).
- RD=0 is not stable either: Qwen-7B `kv2_0_rd0` is 27,781.66 in two JSONs and 26,907.03 in `results_rot_factorial.json`.
- `results_rot_factorial.json` has no generating script.
- "78/79 assertions" and every number in §8.1 have no log or JSON behind them.
- `verify_all_results.py` and `audit_report_numbers.py` never open the markdown; they check orderings inside the JSONs.

**Unreported failures**
- `results_decode_parity_all.json` records exact-match failures that the doc omits: Qwen2.5-7B long F16 and Q8, Llama-3.1-8B short F16 and Q8, Ministral short Q8, Qwen3-Coder-30B long F16 and Q8. The doc cites only the all-pass file.

**Baseline fairness**
- **"Unmodified mainline"** is the modified fork with `LLAMA_KV_ROPE_DEMOD=0` (`bench_native_ppl_all.py:20,45`, `bench_native_tasks.py:22,76`). No stock binary was ever run.
- **The collapse is model-specific.** Qwen2.5-Coder-14B at stock `q4_0` is +0.13%, and RD makes it +0.65%. RD=1 is also worse than RD=0 on Ministral `q4_0` and Qwen3.8 `kv2_0`. "Why orthogonal-rotation SOTA fails" generalises from two checkpoints.
- **No native ablation separates token-0 protection from carrier demod.** RD=1 bundles FP32 token 0, K demod, and v_mu; only the PyTorch simulation separates them.
- **"PR #21038 exact" at 2/3 bits** is an invented absmax block-32 quantizer (`bench_sota_scaling_fair.py:57-65`); only the 4-bit path is exact. Table 4A is 2-bit only.
- **PolarQuant** is run with 6 recursion levels and uniform bits per level, so the 2π first-level angle gets the same 2 bits as the π/2 levels (`:92-98,127-135`). It lands 7× worse than plain Lloyd-Max, which reads as a strawman.
- **TurboQuant-prod** is implemented to the QJL formula but used as a reconstruction quantizer, where its MSE is worse by design.
- **RRC-KV** freezes its mean at 127 tokens (`:248-251`); part of the "drift with context" is that choice.
- **KIVI** is treated generously (0.5 bpw overhead, FP16 tail) and still beats the shipped with-v_mu method on SmolLM2 at 2-bit (14.34 vs 16.69) and 3-bit, and on Llama at 3-bit. "Strictly beats all baselines on 100%" excludes it.
- **Context scaling** uses different text per length (FP16 9.25/9.53/7.46/7.78), n=4, no variance.

**Statistics**
- GSM8K n=100 and ARC n=200 are the first rows of the test split. "p=1.00, matches F16" is a non-rejection, not equivalence; the CI is roughly ±8 points.
- 32 p-values with no correction. Under Holm, Qwen `kv3_0` ARC (0.0156) and Llama `kv2_0` vs F16 (0.0266, 0.0031) lose significance. The rescue and collapse results all survive.
- No per-item generations are stored; truncated outputs are scored by a last-number fallback.

**NIAH**
- A twice-stated passkey needle saturates: Llama `kv2_0_rd0` scores 10/10, 9/10, and 5/5. It only discriminates the collapsed Qwen config.
- The ~27K run has 5 trials per cell and no Qwen RD=0 control.

**Speed**
- "+49% faster than F16" is a gfx906 dispatch artefact: `q4_0_rd0` is 53.88 tok/s against 35.28 for RD=1.
- RD itself is a pure slowdown. §7 quotes it at 16K; at 32K, where the headline lives, it is 34.5–36.7% for `q4_0` and 28.7–29.9% for `kv2_0`.
- Two reps per cell. The Llama F16 128K figure is extrapolated; the run failed.
- Error-cut percentages are quoted at c=4096 only; Mistral `q4_0` at c=2048 is 12.2%, not 43.3%.

## 4. The v_mu Finding and Other Weak Claims

- **The observation holds in two harnesses**, but half of it is noise. No-v_mu wins 14/18 cells natively and 7/8 in PyTorch. Seven of the 14 native wins are ≤0.53%, the run-to-run spread between builds, on single 4-chunk runs.
- **"Estimation noise from 127 tokens" does not add up.** Mean-estimation variance is σ²/127 per dimension, under 1% of signal, against 11.7% quantization noise at 2 bits. It cannot produce +88.9% vs +32.2% on SmolLM2. A biased centre is more plausible: early-position values differ systematically, or a secondary sink token inside positions 1–127 contaminates a non-robust mean. Neither was tested.
- **The same risk applies to `k_mu_pre`**, which uses the identical estimator. The `"the "×180` prefix quadruples Qwen `kv2_0` error (+91.2% vs ~+22%). That is a first-128-token fragility that §7 does not list, and in chat use those tokens are the system prompt.
- **Every headline table ships the inferior variant.** The executive summary still presents "Exact Post-Attention Value Restoration" as a contribution.
- **Other overstated claims:** "every Transformer has a large carrier" (the μ statistics appear in no JSON); "0.0% overhead for RD=0" (no stock control); "100% online, zero calibration" (the mean is non-causal within the first batch).

## 5. Ranked Actionable Issues

**CRITICAL**
1. Build pristine `a07831a` and rerun Qwen2.5-1.5B/7B `q4_0` PPL and one task. Until then, change "unmodified mainline" at `ROPEDEMOD_RESULTS.md:19`.
2. Fix M-RoPE: in `k_rope_demod_sub_kv` (`rope-demod.cu:162-197`) verify all tracks equal and `pos[t] ==` the destination cell on every batch; otherwise clear `ready` or abort. Add a text-then-image test.
3. Make Test 3 hit the vec kernel: pad the K view to a multiple of 256 with a mask (`test_kernels_unit.cpp:462`) and assert the dispatched kernel. Then rerun the drift and falsification cases.
4. Regenerate Tables 1–3 on the current binary, embed a binary hash and diff hash in each JSON, and delete the "zero numerical change" sentence.
5. Report `results_decode_parity_all.json` failures or explain them; drop "character-for-character across all families".

**MAJOR**
6. Add a native ablation: token-0-only, K-demod-only, and both, on the Qwen models.
7. Make no-v_mu the default and rerun headlines, or remove the "estimation noise" explanation and test early-position bias and outlier tokens directly.
8. Reframe speed claims against same-quantizer RD=0 at 32K; drop "+49% faster than F16" from the headline.
9. Fix baselines: rename the 2/3-bit "PR #21038 exact", configure PolarQuant per the paper, put KIVI in Table 4, and narrow "strictly beats all".
10. Refuse RD in `init_rope_demod` when no CUDA FA kernel exists for the head size, and make CPU FA assert on `src[8]`.
11. Version the session format and store the RD and v_mu flags (`llama-kv-cache.cpp:2758,3112`).
12. Add CIs, Holm correction, and larger n; replace "indistinguishable" with an explicit non-inferiority margin.
13. Add the prefix-sensitivity result and the "RD worse than RD=0" cells to §7.

**MINOR**
14. Return `false` from `seq_add` under RD instead of aborting later.
15. Log a warning when RD is bypassed for a first batch under 8 tokens.
16. Compute phase exactly as RoPE does (`rope-demod.cu:141-146`), or test at 128K.
17. Hoist `getenv` into cparams; remove `logged_rd`; fix the dead branch at `fattn-common.cuh:1604`; give `ggml-cpu.c:308-319` real functions or asserts.
18. Commit the factorial script and a unit-test log; fix the diff size, token range, "9-Model", and "10-Way" labels.
19. Use a harder long-context task than a passkey, with RD=0 controls on Qwen.
