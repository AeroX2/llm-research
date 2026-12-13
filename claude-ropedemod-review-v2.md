# Round-2 Hostile Review: RoPE-Demod + `KV3_0`/`KV2_0`

Everything below comes from reading the code and recomputing from the JSONs. I was not able to run any GPU job this session (approval was denied), so two findings, marked "by code reading", are not confirmed by execution.

## 1. Executive Verdict

**The method is real and the evidence is much stronger than in Round 1. The fork is close to solid for text-only models; the write-up is still not submission-ready.**

- **Real:** pristine `a07831a` reproduces the Qwen `q4_0` collapse (3,361.79 and 1,992.45 PPL), and the native 5-way ablation separates carrier demod from token-0 keep. All core tables come from the current build.
- **Engineering:** 11 of 19 items are resolved, 7 partially, 1 open. The host guards, the `prepare()` rollback and the session header are correct.
- **Blockers:** a Qwen3.8 decode failure is waved through by a loosened test and omitted from the report; two KIVI baselines are mis-implemented; the provenance hashes do not cover the code; about 18 prose claims disagree with the JSONs.
- **Readiness:** a workshop paper after the fixes in §4. Not ICML/NeurIPS/MLSys yet. Not a llama.cpp PR (env-var config, CUDA-only, process abort on CPU fallback, and upstream's `AGENTS.md` contribution policy).

## 2. Scorecard of the 19 Round-1 Issues

| # | Issue | Status | Evidence |
|---|---|---|---|
| 1 | Pristine mainline baseline | PARTIALLY | PPL done (`pristine_a07831a`, own binary hashes `98b5321e…`). No pristine task run exists, yet `ROPEDEMOD_RESULTS.md:26` attributes 3% GSM8K / 19% ARC / 0/20 NIAH to pristine. |
| 2 | M-RoPE text-then-image corruption | RESOLVED | Host check on every follow-up batch, `llama-kv-cache.cpp:1290-1304`; unit test 92 (`rc=1`). See N8 for a residual IM-RoPE hole. |
| 3 | Vec tests ran the tile kernel | PARTIALLY | Test 3B (`test_kernels_unit.cpp:723`, `mask=nullptr`) reaches vec. The other F16 "vec" cases still go to tile (N3). No dispatch assertion. |
| 4 | Regenerate Tables 1–3 on current binary | RESOLVED | No source file is newer than `libggml-hip.so` (Dec 5 23:43:54); all core JSONs postdate it. The hash mechanism itself is defective (N2). |
| 5 | Report decode-parity failures | PARTIALLY | Reported, but selectively: `:40` names the five best counts and omits Qwen2.5-7B 1/4, Coder-14B 2/4, Qwen3-Coder-30B 0/4. F16 RD1-vs-RD0 is 10/16. |
| 6 | Native component ablation | RESOLVED | `LLAMA_KV_ROPE_DEMOD_MODE`, `llama-kv-cache.cpp:392-403`; §8.1 matches the JSON on every cell. |
| 7 | v_mu default and explanation | PARTIALLY | Default is off (`rd_flags=0x3`). The new "secondary-sink" diagnostics (`:232`) have no JSON. v_mu still wins both Qwen `kv2_0` cells in §8.1. |
| 8 | Speed reframing | RESOLVED | Same-quantizer RD=0 at 32K is the headline; all 96 cells match. |
| 9 | Baseline fairness | PARTIALLY | Rename, PolarQuant allocation and KIVI columns are done. KIVI g64 and R128 are both mis-implemented (N4, N5); RRC still freezes its mean. |
| 10 | Silent CPU fallback | RESOLVED | Head-dim gate `llama-kv-cache.cpp:484`; assert `ops.cpp:9726`. It now aborts instead of corrupting. |
| 11 | Session format versioning | RESOLVED | `llama-kv-cache.cpp:2746-2751, 3079-3099`; unit tests 54 and 78. |
| 12 | CIs, Holm, larger n | PARTIALLY | Wilson CIs and Holm added. n is still the first 100/200 rows; no non-inferiority margin. Two Holm values are wrong (N6). |
| 13 | Limitations section | RESOLVED | §7.3 and §7.4. |
| 14 | `seq_add` abort | RESOLVED | `llama-kv-cache.cpp:772-775`. It is a logged silent no-op on a void API. |
| 15 | Short-first-batch warning | RESOLVED | `llama-kv-cache.cpp:1326-1330`. |
| 16 | Phase mismatch at long context | RESOLVED | Tested on true vec to T=131,072 (0.25%). Synthetic only, and error grows 0.09% → 0.25% from 16K to 128K. |
| 17 | `getenv`, `logged_rd`, dead branch, `from_float` | RESOLVED | All gone or wired. One init-time `getenv` remains at `llama-context.cpp:730` (N9). |
| 18 | Factorial script, unit log, labels | RESOLVED | `bench_rot_factorial.py` exists; diff size verified (+1,321/−37, 4 new files, 525 lines). |
| 19 | Harder long-context task | OPEN | Still a passkey NIAH. Llama `kv2_0_rd0` scores 5/5 at 27K, so it does not discriminate. No Qwen RD=0 control at 27K. |

## 3. New Bugs and Remaining Weaknesses

**Checks you asked for that pass**
- **`prepare()` rollback:** correct. The flag is set by the first ubatch inside the dry run, so later ubatches are checked, then it is restored (`:955, :1001`).
- **Session header bits:** magic in bits 16–31, flags in 8–14, active in bit 15; the reader matches. Stock builds reject RD files when FA is on.
- **PolarQuant bit math:** 32(b+1) + 31(b−1) = 63b+1; 2.234 / 3.219 / 4.203 bpw are right.
- **Authors' audit script:** I ran it: `460 PASSED, 0 FAILED`.

**N1. Qwen3.8-27B decode failure is hidden (critical).**
- `results_kernels_unit.json` test 90: decode KL = 0.695, max logit diff 8.79, `top1_flips=2`, `passed: true`.
- It passes because `test_kernels_unit.cpp:938-940` raises the KL tolerance to 2.0 and drops the flip check for this model. The comment promises an F32 control that is not implemented.
- `ROPEDEMOD_RESULTS.md:273` quotes only the prefill KL and the ncols=2 KL.
- By the report's own account RD only became active on this model after the `[p,p,p,0]` change, and the §8.5 Qwen3.8 PPL numbers predate it. There is no frozen-binary PPL for the only IM-RoPE, D=256 model.

**N2. Provenance hashes do not cover the code.**
- The four hashed executables are 16–31 KB launchers. The code is in `libggml-hip.so` (74 MB) and `libllama.so`, which `provenance.py:34` never hashes.
- `git diff` omits the four untracked files, including `rope-demod.cu`.
- `results_kernels_unit.json` and `results_sota_scaling_fair.json` carry no provenance, though the header claims it for the unit suite.

**N3. Most "vec" unit cases still run tile (by code reading).**
- `run_rd_parity_case` passes a mask with GQA=7 and padded `n_kv`, so `gqa_opt_applies` is true (`fattn.cu:629`) and F16 single-token decode falls through to tile (`fattn.cu:811-824`). The comment at `test_kernels_unit.cpp:310` is wrong.
- The same applies to the real-model F16 teacher-forced tests.
- The vec carrier path is tightly tested only for NEOX, D=128, full dims, ncols=1 (Test 3B). NORMAL pairing, partial `n_dims`, IM-RoPE, freq factors, D=64/256 and ncols=2 are covered only through quantized runs.

**N4. KIVI g64 collapse at 4K/8K is very likely a harness artifact (by code reading).**
- At 3-bit on Qwen2.5-1.5B it goes +5.7%, +5.8%, then +551%, +470%, exactly where evaluation switches to 1024-token chunks (`bench_sota_scaling_fair.py:337`). KIVI R128 stays at +4%.
- Chunk 1 has 1,023 quantizable tokens, so the last group is 63 tokens plus a zero pad (`:124-127`). On a model with a large carrier, that zero blows the per-channel range.
- In single-pass runs only the last ~62 queries see that group; in chunked runs every later chunk attends to it. R128 quantizes full groups only, so it never pads.
- This affects the KIVI g64 cells at 4K/8K in Table 4A and the "+469.7%" quote at `:201`.

**N5. "KIVI R128" is not a sliding window.**
- The FP16 window is applied once per forward pass (`:272`). At L ≤ 2048 only the final 128 tokens of the sequence stay FP16.
- That is why R128 is close to g64 wherever g64 is not hit by N4 (e.g. Llama 9.32 vs 9.14). "Beats KIVI R128 by 2.5×–3.1×" is against a handicapped variant.

**N6. Holm-Bonferroni.**
- Family sizes (24 and 8) are right, and 0.00042, 0.0494, 0.1706, 0.00033 recompute.
- Two are overstated: Qwen `q4_0_rd0` GSM8K is 2.4e-20, not `<1e-20`; Llama `kv2_0_rd0` GSM8K is 1.6e-9, not `<1e-10`.
- The two-family split is a choice. Pooled at m=32, Llama `kv2_0_rd1` GSM8K vs F16 becomes 0.060 and loses significance. The RD-benefit results survive.

**N7. Markdown vs JSON.** Tables 1–3, 4B, 8.1 and 8.4 match on every cell. The main mismatches:

| Line | Report | JSON |
|---|---|---|
| 197–199 | Table 4A Llama rows (e.g. 9.318, 8.769) | 9.3231, 8.7709; the JSON was regenerated after the table |
| 271 | KV3_0 error cut 5.2× / 53.2×; jump up to 190× | 5.6× / 26.1×; max 102× |
| 304–305 | Coder-14B `q4_0` +0.44% and Ministral +0.31% "novmu" | 0.27 and 0.40; the quoted values are the with-v_mu runs |
| 53 | 3-bit within 0.0–0.8% of KIVI R128 | up to 1.29 pp (Llama 1K) |
| 232 | SmolLM2 +88.9% vs +32.4% | mixes post-128 with full-sequence; like-for-like is 88.9 vs 32.2 |
| 257 | pristine matches "to 4 significant digits" | 1,992.45 vs 1,987.57 (0.25%) |

- The audit script checks only the first number in each cell, never the percentages, p-values, prose, or §8.2/8.3/8.5. Its ±5e-4 tolerance is why the stale Llama rows pass.

**N8. IM-RoPE guard is incomplete.**
- `rope_sections[3] == 0` does not mean track 3 is unused. Under IM-RoPE, sectors beyond `3*sections[k]` fall to track 3 (`rope.cu:210-217`), which is 0 for text, so those pairs are unrotated while the demod rotates their carrier.
- Qwen3.8 (`[11,11,10,0]`) is unaffected. Qwen3-VL-style `[24,20,20,0]` would leave pairs 61 and 62 wrong; they are the lowest frequencies, so the error is small in practice.
- The unit test's sections `[8,8,16,0]` put 6 of 32 pairs there, and it passes only because T=256.

**N9. Smaller items**
- **RD overhead is confounded:** `LLAMA_KV_ROPE_DEMOD=1` also disables `fused_kv_rows` (`llama-context.cpp:730`), even when RD ends up inactive. That likely explains `q4_0` being 1.1–1.8% slower at d=0, where RD is said to be bypassed.
- **Session header:** it piggybacks on the `v_trans` word; with FA off a stock build would accept an RD-tagged file.
- **Parity vs jitter:** Qwen-7B F16 moves 0.02% between two RD=0 runs, the same size as the claimed F16 parity deltas.
- **Hadamard dependence:** without Hadamard, RD gives 101 and 1,209 PPL on Qwen-1.5B `kv3_0`/`kv2_0` (§8.4). The method is the combination, which the summary understates.
- **"99.99% of the rescue"** is a raw-PPL ratio; K-only is +37.0% against +27.0% for full on Qwen-1.5B `kv2_0`.
- **Unverifiable:** carrier statistics (`:22`), value-norm diagnostics (`:232`) and PolarQuant MSE figures (`:186`) have no JSON. "Rate-distortion-optimal" is one alternative allocation, not a proof.

## 4. Ranked Action List

**Critical**
1. Restore the standard tolerance for Qwen3.8 in `test_kernels_unit.cpp:939`, find the cause of the KL 0.695 decode, and rerun Qwen3.8 PPL on the frozen binary. Until then, remove the Qwen3.8 claims.
2. Fix KIVI: keep partial groups in FP16 instead of zero-padding, make R128 a true sliding window (token-by-token or small-step evaluation), and regenerate Tables 4A/4B.
3. Hash the `.so` files and the untracked sources in `provenance.py`; add provenance to the unit-suite and SOTA JSONs.

**Major**
4. Correct the line-26 pristine task attribution, or run one pristine task.
5. Fix the mismatches in N7 and the two Holm values; extend the audit script to percentages, p-values and prose numbers.
6. Give the Test 3 cases `mask=nullptr` (or GQA=1) so they reach vec, and assert the dispatched kernel.
7. Separate `fused_kv_rows` from the RD overhead measurement.
8. Raise task n, sample randomly, and replace the passkey NIAH with a task that separates configs.

**Minor**
9. Compute the IM-RoPE track per pair in `init_rope_demod`, or reject sections that send any pair to track 3.
10. Report all eight decode-parity counts.
11. Give the session header its own word instead of reusing `v_trans`.
12. Either back the v_mu diagnostics and carrier statistics with JSON or cut them.
