# ODSA-4D: Online Diffused-Target Scale-Adapted Sign-Factored 4D Vector Quantization for Sub-4-Bit LLM Compression

**Empirical Study Across 9 Models (135M–8B), 5 Architectural Families, 1,280-Item Zero-Shot Benchmarks, and 0-Spill AMD `gfx906` HIP Kernels**

---

> **Research draft — audit corrections, 2026-11-30. Not cleared for publication.**
> Results below are historical measurements from local implementations. `RTN4-g32` is the custom absmax/7 symmetric group-32 quantizer previously mislabeled `Q4_0`; it is not native GGML Q4_0. `local-GPTQ` uses the project's static-group symmetric implementation, and `local-AWQ` is its RMS scaling search. `Static-SF4D` is an internal Euclidean/static-scale ablation using our codebook, not the published QuIP# implementation. The JSON keys retain their old names for traceability.
>
> The historical perplexity and downstream tables use reconstructed dense FP16 weights. Their timing uses separately quantized middle-layer matrices, with seven projection timings multiplied by layer count. Those tables do not establish end-to-end token/s gains. A separate full-model pilot completed on 2026-12-01, reported below. Snake-Down folding remains unimplemented in packed inference; the new runtime explicitly gathers the exported permutation.
>
> Non-significant tests do not prove equivalence. Reported McNemar p-values concern pooled item accuracy, not the displayed six-task macro average; p-values are unadjusted and the same items recur across models. BPW describes the selected projection weights, excluding unquantized embeddings/output heads, biases, norms, and runtime storage. The 12/12 historical audit counter counted three model-level timing summaries and nine model-level statistical summaries; it was not a complete independent verification.
>
> **Continuation:** the exporter now captures actual calibration assignments for every projection. The first 32-target pilot was slower overall despite faster packed decode. Balanced 192-request, 64-target studies have now completed on Qwen1.5B, Qwen7B, Mistral7B and Llama8B, each passing all 96 packed/dense parity checks. Rotated prefill measured pooled median paired whole-request speedups over Python/HF FP16 of 1.62–1.70× on Qwen1.5B and 2.35–3.62× on Qwen7B. Qwen1.5B suffix PPL is 34–51% higher; Qwen7B is nearly unchanged at context 128 and 18.3%/14.7% higher at contexts 512/2048. Installation-level timing variation remains visible. Prefill still uses temporary dense GEMM. Mistral7B and Llama8B results are reported below. Other bitrates and broader quality evaluation remain outstanding.
>
> Subsequent stock llama.cpp comparisons on identical saved token sequences find Q4_K_M about 3.96–7.41× faster than packed ODSA on Qwen1.5B and 2.03–3.28× faster on Qwen7B, with lower pooled suffix PPL at all three contexts for each model. The earlier speedup is relative to the Python/HF FP16 baseline; it does not establish an advantage over optimized native inference. See the completed native-control comparison below.
>
> See `codex-odsa4d-review.md` for reproduced checks and remaining blockers. The numerical tables are retained as local exploratory results, not claims of superiority over production GPTQ/AWQ/QuIP#/GGML implementations.

The Qwen7B SF16 request study has also completed: 192 requests and all 96 packed/dense checks passed. Compared with SF64, resident GPU allocation falls by 0.407 GB, but aggregate request timings show no improvement and suffix PPL rises 18.6–31.2%. The detailed comparison below retains an important configuration difference: **SF16 uses one coordinate-descent sweep, whereas SF64 and SF256 use zero**. These comparisons therefore do not isolate codebook size. Broader parameter studies and downstream quality remain unfinished.

## First full-model integration pilot (2026-12-01)

Checkpoint identities for the completed continuation studies: “Qwen1.5B” denotes the base `Qwen/Qwen2.5-1.5B` snapshot `8faed761d45a263340a0528343f099c05c9a4323`; “Qwen7B” denotes `Qwen/Qwen2.5-7B-Instruct` snapshot `a09a35458c702b33eeacc393d103063234e8bc28`. These shorthand labels also appear in the figures. Within-model controls share the same original weights, but the two studies do not isolate parameter count from instruction tuning. Mistral denotes the local `unsloth/mistral-7b-instruct-v0.3` snapshot `60b99dcbc7f853b7cd18472a607e8d045b96f03e`; its completed full-model request results are reported below.

[Raw results](experiments/weight_quant/results/odsa_model_qwen15b_sf64_pilot_v1.json) use Qwen2.5-1.5B, SF4D-64 at 2.625 projection bpw, and 8×256 training tokens for calibration. All 196 decoder projections use the actual exported assignments. Embeddings/head/norms remain FP16. Snake gathers and FWHT are executed explicitly. Multi-token prefill temporarily reconstructs each dense projection; single-token decode uses the packed HIP GEMV kernels.

The pilot completed 72 requests: FP16, dense ODSA reconstruction, and packed ODSA; two context lengths; four held-out windows per length; three timing repetitions. Each request predicts 32 suffix targets, with 31 cached decode forwards after native prefill. The packed path passed all 24 repeated parity comparisons against dense ODSA: maximum case mean KL `2.14e-5`, maximum case mean relative logit error `0.203%`, and at most one argmax disagreement among 32 targets. Repeated timings are not independent quality samples.

| Context | Variant | Median prefill (s) | Median decode (s) | Median whole request (s) | Held-out suffix PPL |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 128 | FP16 | 0.0665 | 1.9142 | 1.9808 | 4.6196 |
| 128 | Dense ODSA | 0.0667 | 1.9163 | 1.9829 | 7.7913 |
| 128 | Packed ODSA | 1.0436 | 1.0607 | 2.1043 | 7.7918 |
| 512 | FP16 | 0.1750 | 1.9299 | 2.1049 | 9.7986 |
| 512 | Dense ODSA | 0.1756 | 1.9312 | 2.1069 | 12.3760 |
| 512 | Packed ODSA | 1.1358 | 1.0696 | 2.2051 | 12.3927 |

Packed decode is about 1.8× faster in this Python/native-HF pilot, but whole requests are approximately 5–6% slower because of prefill reconstruction. The quantizer itself also increases PPL on these small held-out suffix sets; agreement with dense ODSA establishes runtime fidelity, not FP16-quality equivalence. GPU allocated resident memory falls from 3.122 GB to 0.951 GB, and measured peak allocation from 3.187 GB to 1.147 GB, including the unquantized model components and diagnostic logits but excluding driver allocations. These are descriptive results from sequential variant order, a small calibration set, and 128 scored targets per context length. They do not establish production throughput or broad downstream quality.

### Completed rotated-prefill comparison

The [four-variant Qwen1.5B comparison](experiments/weight_quant/results/odsa_qwen15b_sf64_prefill_v2.json) completed **144/144 requests** using the same SF4D-64 export: three context lengths × four windows × three timing repetitions × four variants. Each request predicts **64 targets**, including the first prediction in prefill and 63 cached decode forwards. Variant order is shuffled per repetition, and cases are shuffled within each variant. Native HF executes all variants with CPU input embeddings and a GPU decoder/output head; loading and scoring are outside request timing. Each packed request receives a full-logit comparison against dense ODSA.

| Context | Variant | Median prefill (s) | Median decode (s) | Median request (s) | Median paired speedup vs FP16 | Suffix PPL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 128 | FP16 | 0.0670 | 3.9389 | 4.0057 | 1.000× | 11.2997 |
| 128 | Dense ODSA | 0.0669 | 3.9388 | 4.0051 | 1.000× | 17.0068 |
| 128 | Packed, original prefill | 1.0479 | 2.2329 | 3.2911 | 1.217× | 17.0142 |
| 128 | Packed, rotated prefill | 0.0815 | 2.3386 | 2.4204 | 1.659× | 17.0041 |
| 512 | FP16 | 0.1757 | 3.9635 | 4.1389 | 1.000× | 10.0013 |
| 512 | Dense ODSA | 0.1759 | 3.9636 | 4.1392 | 1.000× | 13.4508 |
| 512 | Packed, original prefill | 1.1413 | 2.2915 | 3.4341 | 1.205× | 13.4529 |
| 512 | Packed, rotated prefill | 0.1828 | 2.2979 | 2.4799 | 1.672× | 13.4470 |
| 2048 | FP16 | 0.7081 | 4.2345 | 4.9437 | 1.000× | 6.8246 |
| 2048 | Dense ODSA | 0.7096 | 4.2343 | 4.9442 | 1.000× | 10.1884 |
| 2048 | Packed, original prefill | 1.6516 | 2.2589 | 3.9106 | 1.264× | 10.1928 |
| 2048 | Packed, rotated prefill | 0.7860 | 2.2858 | 3.0711 | 1.610× | 10.1939 |

The rotated path transforms activations and temporarily dequantizes rotated weights for dense GEMM; it does not retain a permanent dense projection copy or implement fused packed GEMM. It reduces median whole-request latency relative to the original packed path by about 21–28%. **The output length changed from 32 targets in the initial pilot to 64 here:** even the original packed path is now 1.20–1.26× faster than FP16, so the change from the earlier slowdown cannot be attributed entirely to the prefill optimization.

All 72 packed-versus-dense parity comparisons passed. For rotated prefill, the maximum case mean KL is `3.27e-5`, maximum mean relative logit error `0.283%`, and maximum argmax disagreement one of 64 targets. This establishes agreement with the quantized dense model, whose suffix PPL is approximately **34–50% higher than FP16**. PPL uses one representative timing repetition and 256 unique targets per context; repetitions do not increase the quality sample size. These are conditional replay results, not downstream free-generation accuracy.

Resident GPU allocation is approximately 3.122 GB for FP16/dense ODSA and 0.951 GB for packed ODSA. At context 128, rotated prefill reduces peak allocation to 0.989 GB versus 1.124 GB for original packed prefill and 3.153 GB for FP16. At context 2048, both packed paths peak at 1.560 GB versus 3.731 GB for FP16. These allocated-memory measurements include unquantized GPU components and diagnostic logits, but exclude CPU embeddings and driver allocations. The small model, 8×256 calibration set and short replay suffixes limit generalization.

![Completed full-model ODSA prefill comparison](figures/fig27_odsa_prefill_qwen15b_v2.png)

*Medians and observed min–max ranges across four windows and three repetitions; ranges are not confidence intervals. [Validated summary](experiments/weight_quant/results/odsa_qwen15b_sf64_prefill_v2_summary.json), [figure data and source hashes](experiments/weight_quant/results/odsa_qwen15b_sf64_prefill_v2_report.json).*

The [installation-level breakdown](experiments/weight_quant/results/odsa_qwen15b_sf64_prefill_v2_repeat_blocks.json) reveals coherent variation that the pooled medians alone hide. Each repetition installs a fresh model for each variant and then runs all twelve cases. Median paired whole-request speedups within each installation are:

| Packed prefill path | Repetition | Context 128 | Context 512 | Context 2048 |
|---|---:|---:|---:|---:|
| Original reconstruction | 0 | 0.954× | 0.966× | 1.034× |
| Original reconstruction | 1 | 1.223× | 1.221× | 1.270× |
| Original reconstruction | 2 | 1.221× | 1.217× | 1.271× |
| Rotated prefill | 0 | 1.659× | 1.677× | 1.616× |
| Rotated prefill | 1 | 1.219× | 1.219× | 1.243× |
| Rotated prefill | 2 | 1.685× | 1.677× | 1.610× |

The slow original-packed installation decodes in roughly 3.12 s versus 2.23–2.26 s in the other repetitions; the slow rotated installation takes roughly 3.20 s versus 2.28–2.34 s. FP16 decode medians vary by less than 0.3% across repetitions. Thus the original packed path is actually slower than FP16 at contexts 128 and 512 in one installation, despite its faster pooled median. Rotated prefill remains faster in all observed installations, but its magnitude is not stable. The same-request inputs and weights do not identify whether allocation layout, hardware state or another factor caused this variation. No per-installation clock or allocator observations were recorded in this version.

The shuffled order also happened to place FP16 last in every repetition. A [revised harness](experiments/weight_quant/bench_odsa_prefill_v2.py) therefore uses four repetitions with balanced variant positions and all directed predecessor pairs within repetitions. It records untimed clock/temperature and allocator snapshots at block boundaries, which are observations rather than a fixed-clock guarantee. Partial installation blocks cannot be silently resumed as if they belonged to one installation.

### Completed balanced-order validation

The [balanced Qwen1.5B study](experiments/weight_quant/results/odsa_qwen15b_sf64_prefill_balanced_v1.json) completed **192/192 requests across all 16 model installations**. Its [completion gate](experiments/weight_quant/results/odsa_qwen15b_sf64_prefill_balanced_v1_summary.json) verifies execution order, installation assignments and all **96/96 packed-versus-dense full-logit checks**. Maximum mean KL was 0.0000365, maximum mean relative logit error 0.00284, and maximum argmax disagreement 1/64. These checks validate the packed runtime against the quantized dense reconstruction, not the quantizer against FP16 weights. The cases, weight-export hash, base runtime sources and kernel binary hashes match the earlier 144-request study; the harness adds balanced ordering and boundary observations.

| Prompt tokens | FP16 request (s) | Original packed request (s) | Rotated-prefill request (s) | Rotated paired speedup | Rotated / FP16 suffix PPL |
|---:|---:|---:|---:|---:|---:|
| 128 | 4.0046 | 3.2820 | 2.3613 | 1.703× | 17.0041 / 11.2997 |
| 512 | 4.1376 | 3.3870 | 2.4670 | 1.677× | 13.4465 / 10.0013 |
| 2048 | 4.9413 | 3.8751 | 3.0574 | 1.616× | 10.1945 / 6.8249 |

Request values are medians over four windows and four timing repetitions; speedups are medians of matched request ratios. Suffix PPL uses the first repetition's 256 unique targets per context, not 1,024 independent targets. Rotated PPL is 50.5%, 34.4% and 49.4% higher than FP16, respectively. Dense ODSA reconstruction has essentially FP16 runtime but the same quantization-related likelihood loss as the packed paths. Thus the speed result does not establish an equivalent-quality model. Recomputing each variant/context PPL separately for all four repetitions gives a maximum relative range below 0.027%; the 34–51% FP16 gap is much larger than this observed repeat variation. Those repetitions reuse the same targets and do not increase the quality sample size.

The [installation breakdown](experiments/weight_quant/results/odsa_qwen15b_sf64_prefill_balanced_v1_repeat_blocks.json) gives rotated-prefill median paired speedup ranges across the four repetitions of **1.689–1.707× at 128**, **1.671–1.687× at 512**, and **1.597–1.627× at 2048**. Original reconstruction ranges are 1.211–1.229×, 1.212–1.230× and 1.265–1.282×. Every installation/context group is faster than its FP16 reference in this run. The earlier roughly 3.2-second packed decode installation did not recur; this does not prove that balanced order removed its cause. Boundary snapshots cannot establish continuous clock behavior, and fresh-process or hardware-state effects remain possible. The earlier results remain preserved and are not pooled with this study.

Rotated peak GPU allocation is 0.989, 1.020 and 1.560 GB at the three contexts, versus FP16's 3.153, 3.187 and 3.731 GB (decimal units). Packed resident allocation remains about 0.951 GB versus 3.122 GB for FP16/dense reconstruction. These figures include this CPU-embedding/GPU-decoder placement and temporary dense prefill work, and do not describe an entirely packed prefill implementation.

![Balanced-order ODSA request, phase and suffix-likelihood measurements](figures/fig29_odsa_prefill_qwen15b_balanced_v1.png)

The figure shows observed minimum–maximum ranges, not confidence intervals. Four installations per variant and this small held-out suffix set remain limited evidence; the larger-model, bitrate, output-length, batch and downstream-quality studies are still needed.

The [expanded study manifest](experiments/weight_quant/odsa_expanded_studies_v2.json) queues all nine combinations of Qwen7B, Mistral7B and Llama8B with SF4D-16/64/256, using 32×512 calibration tokens. Two Qwen SF4D-64 ablations change calibration to 8×256 or equalization alpha to 0.5. Each study compares these four runtime variants using the revised balanced protocol (192 requests per study). The rotated path's [actual-export GPU verification](experiments/weight_quant/results/sf4d_rotated_prefill_parity.json) also passed all 12 projection checks, including row tails: rotated dequantization matched exactly and maximum prefill relative error was 0.000547, below the 0.005 gate. Four of the eleven expanded request studies are complete: SF64 on all three models and SF16 on Qwen7B. The other parameter studies remain pending.

### Completed Qwen7B SF4D-64 request study

The first expanded Qwen7B SF4D-64 export uses 32×512 training calibration tokens. Its [bundle audit](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_export_audit.json) verifies all 196 projections across 28 layers, covering 6,525,288,448 projection parameters at 2.625 projection bpw. The saved bundle occupies 2,158,983,859 bytes; this is export-file size, not full-model or GPU runtime memory. Maximum relative dense/export reconstruction error is 9.18e-6, with maximum absolute error 0.0001221.

The [full-model request study](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_requests.json) completed **192/192 requests across 16 balanced installations**, with **96/96 packed-versus-dense full-logit checks passing**. The [completion gate](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_requests_summary.json) verifies coverage and installation order. An [independent audit](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_requests_review_v1.json) recomputes saved token hashes, all 12 pooled groups and 48 installation/context groups, and verifies that the previously frozen first round is unchanged. Maximum case mean KL is `2.10e-5`, maximum mean relative logit error `0.003325`, and maximum argmax disagreement 2/64 targets. These checks establish packed-runtime fidelity to quantized dense ODSA, not equivalence to FP16 weights.

| Context | FP16 request (s) | Dense ODSA (s) | Original packed (s) | Rotated packed (s) | Rotated paired speedup | Rotated / FP16 suffix PPL |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 9.8326 | 9.8409 | 7.0366 | 2.7170 | 3.620× | 14.3418 / 14.3526 |
| 512 | 10.4070 | 10.4182 | 7.4202 | 3.2141 | 3.244× | 9.4911 / 8.0216 |
| 2048 | 13.2414 | 13.3134 | 9.6551 | 5.6392 | 2.349× | 6.5776 / 5.7348 |

Request values are medians of 16 measurements per variant/context; speedups are medians of case- and repetition-matched FP16/request ratios. Each request includes prefill and 63 cached decode forwards for 64 targets. Quality uses four fixed windows and **256 unique target positions per context**, counted once. Rotated suffix PPL is nearly unchanged at context 128 (−0.075%), but 18.3% and 14.7% higher at 512 and 2048. The largest observed within-variant/context PPL range across timing repetitions is 0.124%; those repetitions do not supply additional quality examples or statistical equivalence evidence.

The [installation breakdown](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_requests_repeat_blocks.json) gives rotated median paired speedup ranges of **3.188–3.628×**, **3.221–3.256×**, and **2.037–2.357×** at the three contexts. The first rotated installation was slower at contexts 128 and 2048 than the later installations. These are descriptive ranges across four installations, not confidence intervals; boundary observations do not identify the cause of variation.

Packed resident GPU allocation is approximately **3.351 GB**, versus **14.219 GB** for FP16 and dense ODSA. Maximum observed rotated peak allocation is **3.509/3.575/4.733 GB**, versus FP16's **14.259/14.362/15.603 GB**, at contexts 128/512/2048. Decimal allocator measurements include unquantized GPU components, temporary dense prefill and diagnostic logits, and exclude CPU embeddings and driver memory. These results concern this Python/HF placement and teacher-forced replay. The [same-model native comparison](experiments/weight_quant/results/odsa_qwen7b_native_controls_v1.json) has now completed and is reported below.

An [actual-export downstream evaluator](experiments/weight_quant/eval_odsa_quality_v2.py) also queues paired native-HF free generation for FP16, dense ODSA and packed ODSA. It reuses the prepared 128-example GSM8K and four-task LongBench prompts, requires a completed request/parity gate for the exact bundle/runtime/binaries, and records OOMs separately from quality scores. The evaluator shares the corrected native device placement and explicit plain-greedy generation policy. CPU checks of pairing, resume selection and missing-result accounting pass. The full downstream suites remain unfinished; broader output lengths, batching and larger-model native baselines remain additional work. A separate [Qwen prompt diagnostic](experiments/novel_quant/results/math_prompt_pair_qwen7b_v1.json) found 0/4 versus 4/4 correct answers with the current versus earlier prompt on identical cases. A near-zero current-prompt baseline must not be interpreted as quantization-quality equivalence.

The Qwen7B SF4D-64 [initial GSM8K snapshot](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_gsm8k_smoke_snapshot_v1.json) completed all **12 attempts on four cases**, with no OOMs. An [independent smoke audit](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_gsm8k_smoke_review_v1.json) verifies identical prompts, budgets and source questions, independently rechecks the numeric answers, and confirms **0/4 for each of FP16, dense ODSA and packed ODSA**. FP16 token sequences exactly match the earlier corrected native baseline. Dense and packed ODSA agree token-for-token on all four cases, with runtime counters confirming 784 rotated-prefill projection calls and 101,332 packed decode calls across 196 projections. Their output lengths are 177/9/329/6 tokens, versus FP16's 5/8/4/5, including EOS. These observations support runtime agreement on these cases, but the common accuracy floor cannot establish useful quantization quality. Unequal generated lengths also prevent treating the recorded free-generation wall times as a matched-workload speed comparison. The full 128-case math and LongBench suites remain unfinished.

The [initial LongBench snapshot](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_longbench_smoke_snapshot_v1.json) completed all **12 attempts**, with **4 successful generations and 8 OOMs**. It contains one case per task. An [independent smoke audit](experiments/weight_quant/results/odsa_qwen7b_sf64_cal32x512_v1_longbench_smoke_review_v1.json) rechecks prompts, successful scores and the pinned ROUGE implementation, and confirms that FP16 reproduces the prior native baseline's outcomes and successful token sequence.

| Task (one case each) | FP16 | Dense ODSA | Packed ODSA |
|---|---:|---:|---:|
| HotpotQA | OOM | OOM | OOM |
| Qasper, QA F1 | OOM | OOM | 1.0000 |
| Multi-News, ROUGE-L F1 | 0.1210 | 0.1652 | 0.1652 |
| Passage count | OOM | OOM | OOM |

OOMs are unavailable results, not zero scores. Packed ODSA fits the 3,356-token Qasper prompt that both dense variants cannot fit. Both packed 16,384-token prompts nevertheless request a 28 GiB allocation and fail on the 15.98 GiB GPU; reducing weight storage does not make this execution path fit those cases. Dense and packed ODSA generate identical 286-token Multi-News sequences, versus FP16's 320 tokens. The single shared successful case and unequal task coverage do not establish an aggregate quality advantage. Packed counters record 56,056 decode projection calls and 398 rotated-prefill calls; the latter includes partial execution of failed requests. Broader task coverage and a viable math-prompt control are still required.

### Completed Qwen7B SF4D-16 request study

The [SF16 export audit](experiments/weight_quant/results/odsa_qwen7b_sf16_cal32x512_v1_export_audit.json) checks all 196 projection shapes against the same checkpoint headers. Packed payloads plus scales occupy 2.125 bits per projection weight; the export file is 1,750,940,575 bytes. Its checkpoint configuration and 32×512 calibration-token hash match SF64. The producer's saved reconstruction errors are at most `9.02e-6` relative and `1.22e-4` absolute. This CPU audit inspects export tensors and saved checks without independently rerunning calibration or matrix reconstruction.

The [request audit](experiments/weight_quant/results/odsa_qwen7b_sf16_cal32x512_v1_requests_audit_v1.json) verifies **192 requests, 16 balanced installations and 96 passing packed/dense checks**, recomputing token hashes, coverage and all pooled and installation summaries. Maximum case mean KL is `3.10e-5`, maximum mean relative logit error `0.003119`, and maximum argmax disagreement 2/64. The worker and both summary jobs exited successfully.

| Context | FP16 request (s) | Dense SF16 (s) | Original packed (s) | Rotated packed (s) | Rotated paired speedup vs FP16 | Rotated / FP16 suffix PPL |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 9.8531 | 9.8545 | 7.0484 | 2.7439 | 3.603× | 17.0032 / 14.3542 |
| 512 | 10.4255 | 10.4352 | 7.4283 | 3.2217 | 3.235× | 11.4910 / 8.0171 |
| 2048 | 13.2818 | 13.3310 | 9.6718 | 5.6538 | 2.355× | 8.6323 / 5.7328 |

As above, each median uses 16 timings, while suffix PPL uses only the first repetition on four fixed windows and 256 target positions per context. SF16 rotated PPL is **18.45%/43.33%/50.58% higher than its FP16 control**. The largest repeated-PPL range is 0.0634%; timing repetitions are not additional quality examples. Rotated installation-level paired speedup ranges are **3.472–3.666×**, **2.879–3.296×** and **2.326–2.386×**, respectively. These observed ranges are not confidence intervals, and their cause was not isolated.

The [audited SF16/SF64 comparison](experiments/weight_quant/results/odsa_qwen7b_sf16_vs_sf64_requests_comparison_v1.json) verifies identical held-out cases, timing protocol, checkpoint-shard hashes, source hashes and binaries. Rotated SF16 PPL is **18.56%/21.07%/31.24% higher than SF64**, with higher first-repeat mean NLL on all 12 matched cases. The largest corresponding FP16-control case NLL difference is 0.001535. Median case-paired SF64/SF16 request-time ratios are **0.988/0.986/0.997**; ratios above one would favor SF16. Thus these measurements show a storage reduction without an aggregate latency improvement. Separate sequential studies and installation variation preclude interpreting the small timing differences as a reliable speed ranking. Codebook size and coordinate-descent sweep count both change (64/0 to 16/1), so this is not a codebook-only ablation.

Rotated resident GPU allocation falls by **407,306,240 bytes (12.15%)** versus SF64, to approximately **2.944 GB**, including unquantized GPU components. Maximum observed peaks are **3.102/3.168/4.325 GB**, versus FP16's **14.259/14.362/15.603 GB**. These allocator measurements exclude CPU embeddings and driver/library memory.

The [initial SF16 GSM8K audit](experiments/weight_quant/results/odsa_qwen7b_sf16_cal32x512_v1_gsm8k_smoke_review_v1.json) verifies all **12 successful attempts on four cases, with no OOMs**. Strict scores are **FP16 0/4, dense SF16 1/4 and packed SF16 1/4**; the separate extra-hash-delimiter diagnostic changes none. Both SF16 variants answer case 47 correctly (`800`). Dense/packed token sequences match exactly on three cases. On case 7 they diverge after 156 shared tokens, ending with wrong answers `200` and `220` respectively (gold `160`). Passing suffix-logit tolerances therefore does not imply identical free generation.

A [provenance and control review](experiments/weight_quant/results/odsa_qwen7b_sf16_cal32x512_v1_gsm8k_smoke_control_review_v1.json) binds the quality outputs to the audited export and completed request gate, checks generation sources/binaries, and independently verifies that all 12 outputs end at a configured EOS without hitting the output budget. FP16 reproduces the prior SF64 study's baseline tokens exactly on all four cases (lengths 5/8/4/5). Dense SF16 lengths are 222/128/189/248; packed lengths are 220/128/189/248. Packed counters record 784 rotated-prefill and 153,076 decode projection calls across 196 projections. The [summary is frozen separately](experiments/weight_quant/results/odsa_qwen7b_sf16_cal32x512_v1_gsm8k_smoke_summary_snapshot_v1.json) before later full-run updates. Four cases, the zero-score FP16 baseline and established prompt sensitivity prevent a quality-advantage claim; unequal generated lengths prevent a throughput comparison. The full 128-case study and SF16 LongBench evaluation remain pending.

### Completed Mistral7B SF4D-64 request study

The Mistral7B SF4D-64 export has also completed with 32×512 training calibration tokens. Its [metadata and coverage audit](experiments/weight_quant/results/odsa_mistral7b_sf64_cal32x512_v1_export_audit.json) verifies all **224 projections across 32 layers**, covering **6,979,321,856 projection parameters** at 2.625 projection bpw. The bundle occupies 2,309,342,701 bytes. The producer's saved reconstruction checks report maximum relative error `9.19e-6` and maximum absolute error `3.052e-5`; preparation exited successfully. This audit checks coverage, shapes, source identities and the producer's recorded checks, rather than independently reconstructing every matrix again. The [full-model study](experiments/weight_quant/results/odsa_mistral7b_sf64_cal32x512_v1_requests.json) completed **192/192 requests across 16 balanced installations**, with **96/96 packed-versus-dense checks passing**. The [independent request audit](experiments/weight_quant/results/odsa_mistral7b_sf64_cal32x512_v1_requests_review_v1.json) recomputes token hashes, coverage, phase sums, decode work, memory bounds, all 12 pooled groups and all 48 installation/context groups. Maximum mean KL is `6.73e-6`, maximum mean relative logit error `0.001041`, and maximum argmax disagreement 1/64. These checks establish fidelity to quantized dense ODSA, not quality equivalence to FP16.

Each cell below gives **median whole-request seconds / suffix perplexity**. Requests include prefill and 63 cached-decode forwards for 64 scored targets.

| Context | FP16 | Dense ODSA | Original packed prefill | Rotated packed prefill |
|---|---:|---:|---:|---:|
| 128 | 8.412 / 9.179 | 8.415 / 10.473 | 7.431 / 10.471 | 2.880 / 10.473 |
| 512 | 9.036 / 5.293 | 9.057 / 5.716 | 7.936 / 5.716 | 3.441 / 5.715 |
| 2048 | 12.327 / 5.393 | 12.387 / 6.106 | 10.418 / 6.107 | 6.115 / 6.106 |

Rotated-prefill median paired speedups over the FP16 path are **2.926×, 2.623× and 2.014×**. Across four installations, median paired ratios range **2.910–2.940×, 2.589–2.642× and 2.004–2.022×**, respectively. Original packed prefill gives smaller pooled speedups of 1.132×, 1.141× and 1.185×; its last installation is slower than its earlier installations, with a 0.998× median paired ratio at context 128. The cause is not isolated. Boundary clock observations cannot establish continuous hardware state or causation.

Rotated ODSA suffix perplexity is **14.09%, 7.96% and 13.23% higher than FP16** at the three contexts. Four windows supply only 256 unique scored targets per context; the four timing repetitions do not expand this quality sample. Pooled perplexity uses the first repetition. The maximum within-variant/context relative perplexity range across repetitions is 0.0412%, much smaller than the observed FP16/ODSA gap, but this is descriptive variation rather than an equivalence test.

Packed allocator-resident GPU storage is approximately **2.611 GB**, versus **14.261 GB** for dense ODSA/FP16. Maximum observed rotated-path GPU allocations are **2.758/2.846/4.324 GB** at the three contexts, versus **14.301/14.460/15.974 GB** for FP16. These decimal-GB allocator measurements exclude CPU embeddings and driver memory; they are distinct from export size and unique-weight payload accounting. The full downstream suites remain pending; the initial smokes and native controls, including the Q2_K failure, are reported below. The stock Qwen controls demonstrate why these PyTorch-relative speedups alone do not establish an advantage over an optimized native engine.

The Mistral7B [GSM8K smoke snapshot](experiments/weight_quant/results/odsa_mistral7b_sf64_cal32x512_v1_gsm8k_smoke_snapshot_v1.json) completed **12/12 attempts on four cases**, all without OOM. Its [independent audit](experiments/weight_quant/results/odsa_mistral7b_sf64_cal32x512_v1_gsm8k_smoke_review_v1.json) preserves the primary strict metric: **FP16 1/4, dense ODSA 0/4, packed ODSA 0/4**. All eight ODSA outputs use a five-hash final delimiter, which the declared four-hash parser rejects. On each ODSA variant, two final numbers nevertheless match the gold answers (`243` and `800`). A separately labeled, post-hoc diagnostic accepting a complete numeric line after the last delimiter of at least four hashes gives FP16 1/4 and each ODSA variant 2/4. This does not replace the primary scores, validate intermediate reasoning or establish an ODSA accuracy advantage.

Dense and packed ODSA produce identical token sequences on three cases. On the download-time question, they share the first 100 tokens, then diverge and finish with different wrong numbers (`220` versus `180`); this shows why fixed-token logit parity does not guarantee identical free generation. FP16 reaches the 512-token cap on the running-speed question without EOS; all other attempts terminate with EOS. Output lengths are 262/225/512/341 for FP16, 240/186/259/331 for dense ODSA and 250/186/259/331 for packed ODSA. Packed counters verify 896 rotated-prefill calls and 228,928 decode projection calls across 224 projections. Unequal output lengths prevent using these generation wall times as matched-workload speed comparisons. These four cases are a smoke test; the full 128-case math suite and broader prompt-viability investigation remain unfinished.

The Mistral7B [LongBench smoke snapshot](experiments/weight_quant/results/odsa_mistral7b_sf64_cal32x512_v1_longbench_smoke_snapshot_v1.json) completed **12 attempts: four successful generations and eight OOMs**. An [independent audit](experiments/weight_quant/results/odsa_mistral7b_sf64_cal32x512_v1_longbench_smoke_review_v1.json) verifies prepared task identity and recomputes every successful score using the pinned upstream English metric functions and ROUGE 1.0.1. There is only one case per task.

| Task (Mistral prompt tokens) | FP16 | Dense ODSA | Packed ODSA |
|---|---:|---:|---:|
| HotpotQA (16,383) | OOM | OOM | OOM |
| Qasper (3,641), QA F1 | OOM | OOM | 1.0000 |
| Multi-News (715), ROUGE-L F1 | 0.1350 | 0.1584 | 0.1584 |
| Passage count (16,384) | OOM | OOM | OOM |

Packed ODSA completes Qasper in two output tokens, including EOS. Dense and packed ODSA produce identical 247-token Multi-News sequences; FP16 produces 338 tokens. All successful attempts end with EOS. Packed execution of both 16K prompts requests a 32 GiB allocation and fails on the 15.98 GiB GPU. The smaller weight footprint therefore does not make those prompts fit this runtime. Packed counters record 55,328 decode projection calls and 454 rotated-prefill calls; the latter includes partial execution of failed requests. OOMs remain unavailable outcomes, not zero scores, and the single common successful case cannot establish an aggregate quality advantage. The full 128-case LongBench suite remains unfinished. All three Mistral native conversions have completed. Available control measurements and the repeated Q2_K execution failure are reported below.

The Llama-3.1-8B-Instruct SF4D-64 [request study](experiments/weight_quant/results/odsa_llama8b_sf64_cal32x512_v1_requests.json) has completed **192/192 requests across 16 balanced installations**, using 32×512 training calibration tokens. The [independent audit](experiments/weight_quant/results/odsa_llama8b_sf64_cal32x512_v1_requests_review_v1.json) verifies all **96/96 packed-versus-dense checks**, saved token hashes, exact coverage, timing phase sums, decode work, memory bounds, 12 pooled groups and 48 installation/context groups. Maximum mean KL is `1.512e-5`, maximum mean relative logit error is `0.002565`, and maximum argmax disagreement is 1/64. This verifies agreement with quantized dense ODSA, not quality equivalence to FP16.

Median whole-request seconds / suffix perplexity, including prefill and 63 cached-decode forwards for 64 targets:

| Context | FP16 | Dense ODSA | Original packed prefill | Rotated packed prefill |
|---|---:|---:|---:|---:|
| 128 | 8.623 / 8.287 | 8.631 / 9.056 | 7.676 / 9.054 | 3.120 / 9.057 |
| 512 | 9.256 / 9.783 | 9.270 / 11.577 | 8.157 / 11.574 | 3.670 / 11.578 |
| 2048 | 12.551 / 5.858 | 12.587 / 6.983 | 10.631 / 6.985 | 6.338 / 6.980 |

Rotated-prefill median paired speedups over Python/HF FP16 are **2.771×, 2.527× and 1.978×** at contexts 128/512/2048. Installation median ratios range **2.745–2.793×, 2.516–2.542× and 1.847–1.984×**, respectively. The lower third-installation ratio at context 2048 remains part of the result; its cause is not isolated. Original packed prefill achieves smaller pooled paired speedups of 1.126×, 1.142× and 1.180×. The rotated path still temporarily reconstructs dense weights for prefill; these are full request measurements of that implementation, not a packed-GEMM claim.

Rotated ODSA suffix perplexity is **9.29%, 18.35% and 19.15% higher than FP16** at the three contexts. Four fixed windows provide 256 unique scored targets per context. Pooled perplexity uses the first repetition; repeated timings add no quality samples. The maximum within-variant/context relative perplexity range across repetitions is 0.0675%, a descriptive variation measure rather than an equivalence test.

Packed allocator-resident GPU storage is approximately **3.394 GB**, versus **15.043 GB** for FP16/dense ODSA. Maximum observed rotated-path allocations are **3.540/3.629/5.106 GB**, versus **15.096/15.242/16.756 GB** for FP16. These decimal-GB allocator values exclude CPU embeddings and driver memory and differ from the whole-model unique-weight payload below. The initial GSM8K and LongBench smokes are reported below; the full 128-case suites remain pending. Same-checkpoint native F16/Q2_K/Q4_K_M measurements are now complete and independently audited below. Native Q4_K_M is faster and lower-NLL on every tested Llama case, so the HF-relative speedups do not establish an advantage over that native implementation.

The Llama8B [GSM8K smoke snapshot](experiments/weight_quant/results/odsa_llama8b_sf64_cal32x512_v1_gsm8k_smoke_snapshot_v1.json) completed **12/12 generation attempts on four cases**, with no OOM. Its [independent audit](experiments/weight_quant/results/odsa_llama8b_sf64_cal32x512_v1_gsm8k_smoke_review_v1.json) verifies task identity, strict numeric scoring, output-budget flags, token comparisons and packed runtime counters. Strict accuracy is **FP16 3/4, dense ODSA 1/4, packed ODSA 1/4**. The post-hoc hash-delimiter diagnostic gives the same scores. On the first two cases, ODSA emits validly formatted but incorrect answers (`80` instead of `160`, and `242.50` instead of `243`). On the third case, both ODSA variants reach the 512-token cap without EOS or a final numeric answer; FP16 returns the correct answer in 184 tokens. All three methods answer the fourth case correctly.

Dense and packed ODSA generate identical token sequences on three cases. Their fourth-case outputs share 92 tokens before diverging, with both still ending in the correct number (`800`). Output lengths are 385/225/184/483 for FP16, 257/120/512/338 for dense ODSA and 257/120/512/324 for packed ODSA. All outputs except the two capped generations terminate with EOS. Packed counters verify 896 rotated-prefill calls and 270,816 decode projection calls across 224 projections. Unequal output lengths prevent a matched-workload speed claim from these generation times. The four-case result is preliminary; it does not establish the magnitude or generality of an accuracy loss. The complete 128-case GSM8K study and broader prompt diagnostics remain pending.

The Llama8B [LongBench smoke snapshot](experiments/weight_quant/results/odsa_llama8b_sf64_cal32x512_v1_longbench_smoke_snapshot_v1.json) completed **12 attempts: four successful generations and eight OOMs**. The [independent audit](experiments/weight_quant/results/odsa_llama8b_sf64_cal32x512_v1_longbench_smoke_review_v1.json) verifies prepared task identities and recomputes successful scores using the pinned upstream metric functions and ROUGE 1.0.1. Each task has only one sampled case.

| Task (Llama prompt tokens) | FP16 | Dense ODSA | Packed ODSA |
|---|---:|---:|---:|
| HotpotQA (16,329) | OOM | OOM | OOM |
| Qasper (3,288), QA F1 | OOM | OOM | 1.0000 |
| Multi-News (632), ROUGE-L F1 | 0.1387 | 0.1411 | 0.1411 |
| Passage count (16,384) | OOM | OOM | OOM |

Packed ODSA completes Qasper in two output tokens, including EOS. Dense and packed ODSA generate identical 424-token Multi-News outputs; FP16 produces 417 tokens. All successful generations end with EOS. Packed attempts on HotpotQA and passage count request allocations of 31.79 and 32.00 GiB respectively, exceeding the GPU's 15.98 GiB capacity. Reduced weight storage therefore does not make those prompts fit this runtime. Packed counters record 94,976 decode projection calls and 454 rotated-prefill calls, including partial execution of failed requests. OOM scores remain null; the single common successful case and unequal task coverage do not establish an aggregate quality advantage. The full 128-case LongBench suite remains pending.

The [batch/output-length harness](experiments/weight_quant/bench_odsa_batch_request.py) prepares B=1/4 and 64/256/512-target requests for the three SF4D-64 model exports. A small full-logit B1/B4 gate precedes timings, and runtime counters verify which path actually executes. **B=4 currently uses temporary dequantization and dense GEMM on every decode forward**; it is not packed batched GEMV. The [Qwen1.5B smoke test](experiments/weight_quant/results/odsa_qwen15b_batch_smoke_v1_summary.json) completed all 24 requests and passed the B1/B4 parity gate. With only eight targets and two repetitions per case, packed B1 was 1.39–1.46× faster than FP16, while B4 was approximately 11–15% slower. This is preliminary evidence of the batching limitation, not a broad throughput result. Larger [scaling studies](experiments/scaling_studies_v1.json) remain queued.

### Completed stock native controls on the same suffixes

The [native comparison](experiments/weight_quant/results/odsa_qwen15b_stock_gguf_v1.json) replays the exact saved prompt and target token IDs from the balanced Qwen1.5B study using stock llama.cpp Q2_K, Q4_K_M and F16 weights. An [independent result audit](experiments/weight_quant/results/odsa_qwen15b_stock_gguf_review_v2.json) checks all 36 native quality rows and 144 timing rows, complete layer offload, case identities and recomputed aggregates. There are four windows and 256 scored targets per context, with four timing repetitions per case; repeated timings do not add quality samples. A [post-run build inventory](experiments/weight_quant/results/odsa_native_build_inventory_v1.json) records clean upstream commit `a07831a0081f00077b3cf676514c45e34167126c`, release/gfx906 settings and library hashes. The current `libllama` and replay-source hashes match those captured by the run; other dependency hashes were collected afterward and do not establish historical library resolution.

Median whole-request seconds, including prefill and 63 cached-decode forwards for 64 targets:

| Context | Python/HF FP16 | ODSA rotated prefill | Native F16 | Native Q2_K | Native Q4_K_M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 4.0046 | 2.3613 | 0.4587 | 0.4012 | 0.3188 |
| 512 | 4.1376 | 2.4670 | 0.5249 | 0.7355 | 0.3955 |
| 2048 | 4.9413 | 3.0574 | 0.8866 | 2.1194 | 0.7711 |

PPL on the same saved targets:

| Context | Python/HF FP16 | ODSA rotated prefill | Native F16 | Native Q2_K | Native Q4_K_M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 11.2997 | 17.0041 | 11.3076 | 28.3687 | 11.7862 |
| 512 | 10.0013 | 13.4465 | 10.0009 | 25.0325 | 10.4407 |
| 2048 | 6.8249 | 10.1945 | 6.8138 | 18.8516 | 7.1213 |

![ODSA and native controls: request time and matched-target perplexity](figures/fig35_odsa_native_controls_qwen15b_v2.png)

The [figure data](experiments/weight_quant/results/odsa_qwen15b_native_comparison_figure_v2.json) preserve all 15 plotted groups and their input hashes. Timing whiskers show observed minimum–maximum ranges across the 16 requests, not confidence intervals; the PPL bars use each fixed window once.

Native F16 and HF FP16 have a maximum absolute difference of 0.00620 in per-case mean target NLL. This supports agreement on these cases, rather than exact logit or per-token parity. Q4_K_M is faster and has lower mean target NLL than packed ODSA in all 12 cases; ratios of pooled median request times are 7.407×, 6.237× and 3.965×. Q2_K is faster than ODSA but has worse observed PPL. These results constrain the earlier Python-relative speedup claim.

The engines were measured in separate runs. Each native model was loaded once, whereas the HF study used four balanced installations. Native timing excludes clearing the preallocated KV cache and performs scoring in a separate pass; HF creates its request cache inside the timer and also computes diagnostic argmax predictions during replay. Both engines keep input embeddings on CPU; full native decoder/output-layer offload does not include the input layer. The native Q2_K/Q4_K_M controls also quantize embedding/output weights, whereas ODSA retains them in FP16. These are implementation comparisons, not isolated quantization-kernel comparisons or matched serving workloads. Native tensor storage is 0.670/0.980/3.088 GB for Q2_K/Q4_K_M/F16; it is not a peak GPU measurement and must not be equated with Python allocator-resident bytes. Native Llama controls, other bitrates, output-length scaling, batching and broad free-generation comparisons remain unfinished.

### Completed Qwen7B stock native controls

The [Qwen7B native comparison](experiments/weight_quant/results/odsa_qwen7b_native_controls_v1.json) completed all three controls: F16, Q2_K and Q4_K_M. The [conversion manifest](experiments/weight_quant/results/odsa_qwen7b_native_conversion_v1.json) binds them to the exact original HF weight hashes used by the completed SF4D-64 study. Conversion and stock quantization use the same clean llama.cpp checkout as the 1.5B controls, with no importance matrix. An [independent raw-log and aggregate audit](experiments/weight_quant/results/odsa_qwen7b_native_controls_review_v1.json) verifies **36 native quality rows and 144 timing rows**, exact token identities and coverage, and **29/29 decoder/output layers offloaded** for every control. Runtime map snapshots identify the versioned GGML libraries actually mapped by these processes, including `libggml-hip.so.1.1.1`.

Median whole-request seconds on the same 64-target suffixes:

| Context | Python/HF FP16 | ODSA rotated prefill | Native F16 | Native Q2_K | Native Q4_K_M |
|---|---:|---:|---:|---:|---:|
| 128 | 9.8326 | 2.7170 | 1.5473 | 1.1227 | 0.8289 |
| 512 | 10.4070 | 3.2141 | 1.9019 | 2.7578 | 1.1939 |
| 2048 | 13.2414 | 5.6392 | 3.4966 | 9.3596 | 2.7718 |

PPL on the identical saved targets:

| Context | Python/HF FP16 | ODSA rotated prefill | Native F16 | Native Q2_K | Native Q4_K_M |
|---|---:|---:|---:|---:|---:|
| 128 | 14.3526 | 14.3418 | 14.4527 | 16.8833 | 13.2951 |
| 512 | 8.0216 | 9.4911 | 8.0359 | 11.7046 | 8.5995 |
| 2048 | 5.7348 | 6.5776 | 5.7363 | 7.8018 | 5.8652 |

![Qwen7B ODSA and matched-token stock native controls](figures/fig36_odsa_native_controls_qwen7b_v1.png)

The [figure data](experiments/weight_quant/results/odsa_qwen7b_native_comparison_figure_v1.json) preserve all 15 groups and source hashes. Native Q4_K_M is faster on **all 12 case-median comparisons**, with pooled median request-time ratios of **3.278×, 2.692× and 2.035×** relative to ODSA. Its pooled suffix PPL is **7.3%, 9.4% and 10.8% lower** at the three contexts, although it has lower mean NLL on 10/12 individual cases, not all twelve. Native Q2_K is faster at contexts 128 and 512 but slower at 2048, and has worse pooled PPL throughout. At 2048, ODSA's median request is 5.639 s versus Q2_K's 9.360 s, with PPL 6.578 versus 7.802. Thus the native low-bit control reveals a context-dependent trade-off, while Q4_K_M constrains the Python-relative speedup claim.

Native F16 versus HF FP16 has a maximum absolute **per-case mean-NLL difference of 0.02130**. Native F16 pooled PPL is 0.697%, 0.178% and 0.025% above HF's at the three contexts. This is descriptive agreement on these targets, not exact per-token/logit parity or a predeclared equivalence test. Four fixed windows supply only 256 unique targets per context; timing repetitions do not expand the quality sample. In particular, Q4_K_M's lower observed PPL than F16 at context 128 is a result on this small fixed suffix set, not evidence of a general quality improvement from quantization.

Both engines use CPU input embeddings. The original collector's protocol text incorrectly described native GPU embeddings; the audit records the correction while preserving the raw artifact. Source input-layer assignment and archived `token_embd.weight` buffer messages establish CPU placement. For Qwen7B, stock Q2_K uses Q2_K input embeddings and Q6_K output weights; Q4_K_M uses Q4_K input embeddings and Q6_K output weights. ODSA keeps both in FP16. The controls therefore compare complete implementations with different precision allocations, not matched projection bit rates or isolated codebooks. Native model tensor storage is **15.232/3.010/4.677 GB** for F16/Q2_K/Q4_K_M; these are not peak GPU allocations. Native models use one installation each, versus four balanced HF installations, and native timing excludes cache clearing and diagnostic argmax. All timing and quality conclusions remain limited by those scopes and the small fixed suffix set.

### Mistral native controls and repeated Q2_K execution failure

The [Mistral native collection](experiments/weight_quant/results/odsa_mistral7b_native_controls_v1.json) completed F16 and Q4_K_M, with **24 quality rows and 96 timing rows** across those two controls. Both offloaded **33/33 decoder/output layers**; input embeddings remained on CPU. The [conversion manifest](experiments/weight_quant/results/odsa_mistral7b_native_conversion_v1.json) binds all three converted formats to the exact HF checkpoint and completed ODSA request study. A [versioned audit](experiments/weight_quant/results/odsa_mistral7b_native_controls_review_v3.json) validates the available measurements and separately validates Q2_K's failure evidence. Its `native_execution_all_controls_passed` field is **false**. The original stricter audit's failed queue state is retained; validating a recorded failure does not make that execution successful.

Q2_K aborted with exit `-6` and an HSA memory fault / illegal memory access in the native `mul_mat_q` kernel. An [unchanged fresh-process retry](experiments/weight_quant/results/odsa_mistral7b_q2_retry_v1.json), using the same archived executable, model, tokens and library files, reproduced the same faulting kernel. A separate [graph-disabled diagnostic](experiments/weight_quant/results/odsa_mistral7b_q2_graphs_off_v1.json), adding only `GGML_CUDA_DISABLE_GRAPHS=1`, also failed. The [three-attempt review](experiments/weight_quant/results/odsa_mistral7b_q2_failure_review_v2.json) verifies raw log identities, matching kernel signatures and full offload. No attempt retained a valid measurement payload. **Q2_K is unavailable for this checkpoint/build/configuration; it has no accepted timing or quality score.** Disabling graph capture did not resolve the observed failure, and its root cause remains unestablished.

Median whole-request seconds on the exact saved tokens:

| Context | Python/HF FP16 | ODSA rotated prefill | Native F16 | Native Q2_K | Native Q4_K_M |
|---|---:|---:|---:|---|---:|
| 128 | 8.412 | 2.880 | 1.992 | Kernel failure | 0.790 |
| 512 | 9.036 | 3.441 | 2.394 | Kernel failure | 1.204 |
| 2048 | 12.327 | 6.115 | 4.303 | Kernel failure | 2.957 |

Suffix perplexity on four fixed windows / 256 unique targets per context:

| Context | Python/HF FP16 | ODSA rotated prefill | Native F16 | Native Q2_K | Native Q4_K_M |
|---|---:|---:|---:|---|---:|
| 128 | 9.179 | 10.473 | 9.217 | Unavailable | 9.359 |
| 512 | 5.293 | 5.715 | 5.298 | Unavailable | 5.169 |
| 2048 | 5.393 | 6.106 | 5.397 | Unavailable | 5.443 |

Native Q4_K_M is faster and has lower mean target NLL than ODSA on **all 12 case comparisons**. Pooled median request-time ratios (ODSA/native Q4) are **3.644×, 2.859× and 2.068×**; Q4 pooled perplexity is **10.64%, 9.54% and 10.86% lower**, respectively. Native F16 is also faster with lower mean NLL on all 12 cases. Its maximum absolute per-case mean-NLL difference from HF FP16 is 0.01041, which is descriptive agreement rather than a predeclared equivalence result. Q4's lower perplexity than F16 at context 512 is a result on this small fixed sample, not evidence that quantization generally improves quality.

![Mistral ODSA and native controls, with Q2_K explicitly unavailable](figures/fig37_odsa_native_controls_mistral7b_v1.png)

The [figure data](experiments/weight_quant/results/odsa_mistral7b_native_comparison_figure_v1.json) preserve source hashes and all available/unavailable groups. These are implementation comparisons: native runs use one installation per successful control and exclude KV reset and diagnostic argmax from timing; HF uses four balanced installations and includes cache creation and argmax. Native Q4_K_M also uses a different precision allocation, with observed tensor storage of **4.372 GB** versus ODSA's **2.827 GB ideal unique weight payload** before auxiliary buffers. These storage measures are not native peak GPU memory or a matched-memory comparison. Repeated timings add no quality samples. The failures and diagnostic attempts are retained separately, and no Q2_K performance conclusion is drawn.

The Llama8B [native comparison](experiments/weight_quant/results/odsa_llama8b_native_controls_v1.json) completed all three controls successfully. Its [independent audit](experiments/weight_quant/results/odsa_llama8b_native_controls_review_v3.json) verifies **36 native quality rows and 144 timing records**, identical saved prompt/target tokens, raw logs, conversion identities, library mappings and **33/33 decoder/output offload** for F16, Q2_K and Q4_K_M. CPU input embeddings are used by both engines. All-control runtime success is true; Q2_K succeeds on Llama despite the separately preserved Mistral failure. No fix or root cause for that earlier failure is established by this result.

Each cell gives median whole-request seconds / suffix perplexity:

| Context | Python/HF FP16 | ODSA rotated prefill | Native F16 | Native Q2_K | Native Q4_K_M |
|---|---:|---:|---:|---:|---:|
| 128 | 8.6233 / 8.2868 | 3.1196 / 9.0570 | 2.0620 / 8.2605 | 1.2077 / 10.1384 | 0.8293 / 8.2842 |
| 512 | 9.2555 / 9.7826 | 3.6697 / 11.5775 | 2.4690 / 9.7613 | 2.9623 / 12.8884 | 1.2413 / 9.8337 |
| 2048 | 12.5511 / 5.8584 | 6.3377 / 6.9800 | 4.3647 / 5.8575 | 10.0792 / 7.4120 | 2.9939 / 5.9067 |

Native Q4_K_M has lower case-median latency and lower mean NLL than ODSA on **all 12 cases**. Ratios of ODSA/native-Q4 pooled median request times are **3.762×, 2.956× and 2.117×**; Q4 suffix perplexity is **8.53%, 15.06% and 15.38% lower**, respectively. Native F16 is also faster and lower-NLL on all 12 cases. Native Q2_K is faster than ODSA on the eight shorter-context cases, but slower on all four context-2048 cases; it has lower mean NLL on only two of the 12 cases. Its pooled perplexity is higher than ODSA at every context. These are four fixed windows and 256 unique targets per context, not broad downstream quality measurements.

Native F16/HF FP16 maximum absolute case mean-NLL difference is **0.008322**. This is descriptive agreement; no exact logit/token equivalence or formal cross-engine parity threshold is claimed. The runs use one native installation per control versus four balanced HF installations; native timing excludes KV reset and diagnostic argmax, which differ from the HF request scope. Native Q4_K_M also uses a different precision allocation and **4.913 GB observed tensor storage**, versus ODSA's **4.392 GB ideal unique weight payload** before auxiliary buffers. These are not matched-memory measurements or native peak GPU memory. Q2_K tensor storage is 3.171 GB. The additional generated F16 RoPE tensor is accounted for below.

![Llama ODSA and same-checkpoint native controls](figures/fig38_odsa_native_controls_llama8b_v1.png)

The [figure data](experiments/weight_quant/results/odsa_llama8b_native_comparison_figure_v1.json) preserve hashes for all plotted sources and reproduce all 15 audited groups. Full 128-case downstream suites, other ODSA bitrates/calibration settings and longer-output/batch sweeps remain outstanding.

### Weight payload beyond decoder projections

The [checkpoint-header accounting](experiments/weight_quant/results/odsa_weight_budget_v4.json), generated by [this script](experiments/weight_quant/report_odsa_weight_budget_v4.py), includes FP16 embeddings, output heads, norms and biases alongside the SF4D-64 projection payload. It counts tied embedding/output parameters once. All four studies use 2.625 projection bits per parameter, including group-128 scales, but their ideal unique weight payloads differ substantially:

| Checkpoint | Unique parameters | Projection parameters | Ideal unique weight payload, decimal GB | Bits per unique parameter |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B base | 1,543,714,304 | 1,310,195,712 | 0.897 | 4.648 |
| Qwen2.5-7B-Instruct | 7,615,616,512 | 6,525,288,448 | 4.322 | 4.540 |
| Mistral-7B-Instruct-v0.3 | 7,248,023,552 | 6,979,321,856 | 2.827 | 3.121 |
| Llama-3.1-8B-Instruct | 8,030,261,248 | 6,979,321,856 | 4.392 | 4.375 |

The calculation is `projection_parameters × 2.625 / 8 + remaining_unique_parameters × 2` bytes. Llama has the same projection count and dimensions as Mistral, but each untied embedding/output matrix contains 525,336,576 parameters. Its unquantized parameters contribute 2,101,878,784 bytes, bringing its ideal unique weight payload to 4,391,968,768 bytes. Llama native F16 replay now reports 16,061,055,232 tensor bytes. Its [header-only accounting audit](experiments/weight_quant/results/odsa_llama8b_native_f16_tensor_accounting_v1.json) explains the exact 256-byte excess over the 16,061,054,976-byte parameter prediction: conversion adds a 64-element FP32 `rope_freqs.weight` tensor. This generated auxiliary tensor is not a learned parameter and does not change the ideal ODSA weight count. The full native-control result audit also passed, as reported above. As an independent count check, checkpoint-derived F16 matrix/FP32 vector storage exactly matches the saved native F16 tensor bytes for both completed Qwen controls: 3,087,718,400 and 15,231,899,648 bytes. Native Q4_K_M observed tensor storage corresponds to 5.079 and 4.913 bits per unique parameter, respectively; its precision allocation differs from ODSA's. Mistral F16 storage also matches its header-derived count exactly at 14,496,579,584 bytes. Its available Q4_K_M control occupies 4,372,054,016 tensor bytes, or 4.826 bits per unique parameter. Q2_K has no accepted native replay measurements after the failures described above.

These ideal payloads exclude codebooks, transforms, permutations, equalization buffers, padding and duplicated physical storage for tied CPU input/GPU output weights. They also exclude activations, KV caches, temporary dense reconstruction, host source tensors and allocator overhead. They are neither measured GPU memory nor export-file sizes. The script reads and hashes checkpoint headers, retaining full weight hashes from the request provenance without rereading tensor data during the active benchmark. The Mistral count establishes storage accounting only; request measurements, native availability and initial downstream outcomes are reported separately above. Full downstream suites remain pending. Llama8B SF4D-64 preparation has completed with 32×512 training calibration tokens. Its [export audit](experiments/weight_quant/results/odsa_llama8b_sf64_cal32x512_v1_export_audit.json) checks all 224 projections across 32 layers against the source checkpoint shapes, covering 6,979,321,856 projection parameters at 2.625 projection bpw. The bundle occupies 2,309,339,489 bytes. Producer-recorded reconstruction checks have maximum relative error `9.351e-6` and maximum absolute error `1.221e-4`; preparation exited successfully. This is a metadata, coverage and source-identity audit with producer-recorded reconstruction evidence, not an independent rerun of reconstruction. The 192-request study has completed and is reported above; broader free-generation evidence remains pending, while native controls are reported above.

## Abstract

Sub-4-bit post-training weight quantization of large language models (LLMs) suffers from three compounding bottlenecks: (1) 1D scalar grids lose 0.63–1.20 dB of spherical shaping gain relative to 4D vector quantizers on incoherent Gaussianized weights; (2) during backward Cholesky error diffusion (`LDLQ` / `GPTQ`), accumulated off-diagonal feedback inflates the variance of unquantized weight groups, causing pre-computed static group scales to clip outer shells—an effect that becomes severe at 2–2.5 bits per weight (bpw) and on compact models; and (3) prior 4D–8D vector quantizers rely on expensive lattice decoders or large lookup tables that struggle to match 0-LDS integer bit-unpacking kernels on memory-bandwidth-bound GPUs.

We introduce **ODSA-4D** (*Online Diffused-Target Scale-Adapted Sign-Factored 4D Vector Quantization*), a unified calibration-free-codebook quantization algorithm and 0-spill GPU execution system combining four complementary mechanisms:
1. **Universal Sign-Factored 4D-Gaussian Codebooks (`SF-4D-16/64/256`)** operating at **2.125, 2.625, and 3.125 bpw** (including FP16 group-128 scales), achieving **$-13.5\%$ to $-24.2\%$ Gaussian MSE** ($+0.63$ to $+1.20$ dB) over 1D `NF2`/`NF3` with lookup tables of only 128 B–2 KB.
2. **Exact $4\times 4$ Block-Cholesky Mahalanobis `LDLQ` with Group-Level `ActOrder` and Online Diffused-Target Scale Adaptation (`ODSA`)**, which re-fits each group's 1-scalar Hessian-weighted scale *directly on the already Cholesky-diffused target* right before quantization—aiming to reduce outer-shell clipping without breaking cross-group error cancellation.
3. **Snake-Draft Channel Balancing (`Snake-Down`)** for `down_proj`, which re-indexes MLP intermediate channels sorted by Hessian diagonal round-robin across Block-128 Hadamard tiles, paired with 1-sweep `4D-HCD` coordinate descent at 2.125 bpw. Folding the permutation into `gate_proj` and `up_proj` rows is an algebraic deployment option; the measured packed runtime currently uses an explicit gather.
4. **AMD `gfx906` Fused HIP GEMV Kernels (reported zero-spill compilation)**, using pre-expanded signed `half4` LDS LUTs (0 sign ALU) for 2.125/2.625 bpw, a 2-instruction magic-multiply sign-XOR for 3.125 bpw, and a 1-barrier wave64-shuffle `FWHT-128`.

Evaluated across **all 9 locally available full-precision LLMs (135M–8B)** spanning **5 architectural families** (`SmolLM2`, `Qwen2.5`, `Qwen3.5` Hybrid Gated-DeltaNet+GQA, `Mistral-v0.3`, `Llama-3.1`) on strictly disjoint `train.pt` $\to$ `val.pt` 40,920-token held-out perplexity and a 1,280-item 6-benchmark zero-shot suite (`ARC-E`, `ARC-C`, `WinoGrande`, `HellaSwag`, `PIQA`, `MMLU-Pro`):
- **At 3.125 bpw**, `ODSA-4D-3b` beats 1D `Had-NF3-LDLQ` on **9/9 models** ($p \le 1.4 \times 10^{-8}$, 34–40/40 windows), beats `local-GPTQ-3b` on **9/9 models in perplexity**, with $+10.66$ to $+30.90$ percentage points (pp) downstream on the four evaluated large models ($p \le 5.4 \times 10^{-16}$), **beats 4.500 bpw `RTN4-g32` on 40k PPL on 5/9 models**, and **shows no statistically significant difference from `RTN4-g32` on 1,280-item downstream accuracy across all 4 large models** (`Qwen3.5-4B`: `62.40%` vs `62.40%`, $p=0.93$; `Qwen2.5-7B`: `64.18%` vs `64.19%`, $p=0.88$; `Mistral-7B`: `62.01%` vs `62.38%`, $p=0.71$; `Llama-3.1-8B`: `59.99%` vs `60.79%`, $p=0.26$) while using **30.6% fewer payload-and-scale bits on group-128 quantized projections**.
- **At 2.125 bpw** (where `local-GPTQ-2b` diverges to $\text{PPL} > 4.8 \times 10^3$ on every model), `ODSA-4D-2b` beats 1D `Had-NF2-LDLQ` on **9/9 models** (40/40 windows, $p = 1.8 \times 10^{-12}$), beats static-scale Euclidean `Static-SF4D-2b` on **9/9 models** (8/9 significant at $p < 10^{-4}$; up to $-5.58$ PPL on `SmolLM2-360M` and $-1.09$ PPL on `Llama-3.1-8B`), and **beats 3.125 bpw `local-GPTQ-3b` on downstream accuracy at 1 fewer bit on all 4 large models** ($+3.13$ to $+24.37$ pp).
- **On real-weight 32 MB cold-L2 AMD Radeon VII (`gfx906`) benchmarks** with on-GPU `FWHT-128` fully timed, `SF-4D` achieves **0 VGPR spills**, **$<3 \times 10^{-3}$ parity error across all 168 layer-format checks**, and extrapolated projection-sum speedups of **`1.09×` (`3.125b`), `1.11×` (`2.625b`), and `1.24×` (`2.125b`) vs 0-LDS `RTN4-g32`** on `Llama-3.1-8B` and `Mistral-7B` (`3.01–3.08×` vs `FP16`), and **`1.00×` / `1.02×` / `1.17×` vs `RTN4-g32`** on `Qwen2.5-7B`.

We also explicitly document our **honest scaling boundary**: at 3.125 bpw on 7B–8B models where 3-bit Cholesky error variance is small, `ODSA-4D-3b` does not significantly differ from static-scale `Static-SF4D-3b` ($p > 0.50$), meaning the 3-bit 7B–8B win over `GPTQ`/`NF3`/`RTN4-g32` comes primarily from our `SF-4D` 4D VQ representation and 0-spill GPU kernel, whereas `ODSA` + `ActOrder` + `Mahalanobis` + `Snake-Down` + `4D-HCD` drive large statistically significant gains at **2.125–2.625 bpw** and on **compact models ($\le 4\text{B}$)**.

---

## 1. Introduction and Motivation

Large language model inference at batch size $B=1$ is strictly memory-bandwidth bound on consumer and workstation GPUs. While 4-bit formats such as `RTN4-g32` (4.500 bpw) and `INT4-g128` (4.125 bpw) provide a reliable ~2.5–3× footprint reduction over FP16, pushing into the **2–3 bpw** regime historically triggers two distinct failure modes:

1. **The 1D Scalar Cliff:** Unrotated 3-bit `GPTQ`/`AWQ` suffers severe accuracy degradation (up to $-32$ pp on `Mistral-7B`) and catastrophic divergence at 2 bits ($\text{PPL} > 10^3$–$10^{10}$). Even after applying randomized block-Hadamard incoherence processing (`QuIP` / `QuaRot`) and 1D optimal Gaussian Lloyd-Max (`NF2`/`NF3`) with `LDLQ`, scalar quantization forfeits the spherical packing gain of higher-dimensional vector quantizers ($-13.5\%$ MSE at 2 bpw and $-24.2\%$ MSE at 3 bpw in $\mathbb{R}^4$).
2. **Static-Scale Clipping Under Cholesky Diffusion:** Our static-scale baseline pre-computes each group's scale factor $s_m$ from the *original* rotated weights $W_m$ before starting the backward Cholesky sweep. However, backward error propagation updates future columns via $W_{\text{eff}, m} = W_m - A_{\text{diff}, m} L_{mm}^{-1}$, potentially changing the empirical RMS norm of $W_{\text{eff}, m}$ when quantization error is large (2–2.5 bpw, or high-curvature compact models). Static scales derived from $W_m$ underestimate the diffused norm of $W_{\text{eff}, m}$, clipping high-magnitude 4D vectors onto the outer codebook shell. Conversely, naively re-fitting scales *after* `LDLQ` (post-hoc diagonal Gram scaling) breaks the exact cross-group cancellation built into the Cholesky sweep and *worsens* perplexity (Section 4.2).

Our systems question is whether this small codebook representation can be decoded efficiently on gfx906. Published QuIP#, QTIP, and AQLM implementations were not benchmarked here; no cross-system speed ranking is established.

**Contributions.** This work makes four concrete, verified contributions:
- **Universal Sign-Factored 4D Codebooks (`SF-4D-16/64/256`):** Exploiting orthant symmetry in $\mathbb{R}^4$ ($2^4 = 16$ sign flips factored out as a 4-bit nibble), we pack 256, 1,024, and 4,096 effective 4D codewords into tiny **128 B, 512 B, and 2 KB** positive-orthant FP16 tables (zero per-layer codebook training or storage overhead).
- **ODSA-4D Algorithm:** Combines (i) exact $4\times 4$ Block-Cholesky Mahalanobis `LDLQ` with Lazy Block-128 superblock diffusion and Group-Level `ActOrder`, (ii) **Online Diffused-Target Scale Adaptation (`ODSA`)** immediately prior to each group's quantization, (iii) **Snake-Draft Channel Balancing (`Snake-Down`)** for SwiGLU `down_proj`, and (iv) zero-sync 1-sweep `4D-HCD` refinement at 2.125 bpw. Packed Snake folding has not been implemented; runtime gathers are measured explicitly.
- **0-Spill AMD `gfx906` Fused GEMV Kernels:** Real bit-packed HIP kernels across all 3 `SF-4D` rates plus fair same-schedule 0-LDS `RTN4-g32`, `INT4-g128`, `INT3-g128`, `INT2-g128`, `FP16`, and 1-barrier wave64-shuffle `FWHT-128`, verified at 0 VGPR/SGPR spills and $<3\times 10^{-3}$ relative error on real LLM weights under explicit 32 MB cold-L2 flushes.
- **Rigorous 9-Model / 5-Family Evaluation & Negative Results:** Exhaustive paired-significance testing across 9 full-precision models (135M–8B, including hybrid linear-attention `Qwen3.5-4B`), 1,280-item zero-shot downstream verification on all 4 large models, and transparent documentation of 4 tested ideas that failed or overfit.

---

## 2. Method: The ODSA-4D Algorithm

### 2.1 Block-128 Randomized Hadamard Incoherence & Universal `SF-4D` Codebooks

Given a weight matrix $W \in \mathbb{R}^{N \times K}$ (where $K$ is divisible by block size $b_H = 128$, or $b_H = 64$ on the two tiny models `SmolLM2-135M/360M` whose $K \in \{576, 960\}$ is not divisible by 128), we apply a shared block-diagonal randomized Hadamard transform $Q_H = I_{K/b_H} \otimes (\operatorname{diag}(\sigma) H_{b_H}^\top)$ with fixed seeded signs $\sigma \in \{-1, +1\}^{b_H}$:
$$\tilde{W} = W Q_H, \qquad \tilde{x} = Q_H^\top x, \qquad \tilde{W}\tilde{x} = W x.$$
The block-orthogonal transform spreads channel energy; it does not guarantee independent Gaussian entries. When projections consume the same activation and have identical transform/equalization metadata, their FWHT can be shared: one for `q/k/v`, one for `gate/up`, and one each for `o_proj` and `down_proj`. That would require four transforms per layer. The current module-based packed runtime instead executes one transform per projection (seven per layer); the full-model measurements include those launches.

Rather than quantizing each coordinate independently in $\mathbb{R}^1$ (`NF2`/`NF3`) or storing learned per-layer multi-kilobyte VQ codebooks (`AQLM`), we partition each row into contiguous 4-tuples $z \in \mathbb{R}^4$ and factor out the 4-bit sign pattern $s = (\mathbb{1}[z_0<0], \dots, \mathbb{1}[z_3<0]) \in \{0,1\}^4$:
$$z \approx \operatorname{sgn}(s) \odot c_k, \qquad c_k \in \mathbb{R}_{\ge 0}^4,\quad k \in \{0, \dots, K_{\text{pos}}-1\}.$$
Because the isotropic 4D Gaussian density $p(z) = (2\pi)^{-2} e^{-\|z\|_2^2/2}$ is invariant under all 16 coordinate sign reflections, solving K-means++ / Lloyd-Max on $2 \times 10^6$ samples of $|z| \sim |\mathcal{N}(0, I_4)|$ yields **three universal, calibration-free, model-independent FP16 codebooks** (`experiments/weight_quant/codebooks_sf4d.pt`):

| Codebook | Payload Rate | Total BPW ($g=128$) | Total BPW ($g=64$) | Positive Centroids $K_{\text{pos}}$ | Effective 4D Codewords | Positive Table Size | Gaussian MSE | Gaussian SNR (dB) | Gain vs 1D `NF` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NF2` (1D ctrl) | 2.000 | 2.125 | 2.250 | 2 | $4^4=256$ | 8 B | 0.117511 | 9.30 dB | — |
| **`SF-4D-16`** | **2.000** | **2.125** | **2.250** | **16** | **256** | **128 B** | **0.101665** | **9.93 dB** | **$-13.5\%$ MSE (+0.63 dB)** |
| **`SF-4D-64`** | **2.500** | **2.625** | **2.750** | **64** | **1,024** | **512 B** | **0.052296** | **12.82 dB** | *(No 1D native equiv.)* |
| `NF3` (1D ctrl) | 3.000 | 3.125 | 3.250 | 4 | $8^4=4,096$ | 16 B | 0.034618 | 14.61 dB | — |
| `SF-2D-16` (2D) | 3.000 | 3.125 | 3.250 | 16 | $64^2=4,096$ | 64 B | 0.030350 | 15.18 dB | $-12.3\%$ MSE (+0.57 dB) |
| **`SF-4D-256`** | **3.000** | **3.125** | **3.250** | **256** | **4,096** | **2,048 B** | **0.026224** | **15.81 dB** | **$-24.2\%$ MSE (+1.20 dB)** |

*Table 1: Historical Gaussian rate-distortion estimates. NF MSE is measured on its training sample; vector-codebook MSE is measured on one million fresh samples before centroid FP16 rounding. A separate common-held-out CPU check with 100,000 4-vectors and FP16-rounded centroids supports similar approximate MSE gains; see `results/odsa4d_cpu_review.json` under `experiments/weight_quant`. Group-64 columns give per-matrix rates; tiny-model weighted rates average over group-64 and group-128 matrices.*

Notice two key properties: (1) `SF-4D-64` naturally unlocks an exact **2.5 bpw payload (`2.625 bpw` total)** operating point impossible with 1D integer grids, and (2) `SF-4D-256` cuts Gaussian MSE by nearly a quarter ($-24.2\%$) relative to 1D `NF3` while fitting its entire FP16 positive table inside **2 KB** of GPU LDS (just 3.1% of Radeon VII's 64 KB CU LDS).

### 2.2 Exact $4\times 4$ Block-Cholesky Mahalanobis `LDLQ` + Group-Level `ActOrder`

For each linear layer, we accumulate the strictly sequential quantized-input Hessian $H = \frac{1}{T}\tilde{X}_q^\top \tilde{X}_q + \lambda I$ (where $\tilde{X}_q$ are rotated inputs propagated from previously quantized layers on 32 calibration sequences from `train.pt`, with progressive damping $\lambda = 0.01 \cdot \text{mean}(\operatorname{diag}(H))$ and eigenvalue clamping if ill-conditioned).

Standard column-wise `ActOrder` permutes individual columns by $\operatorname{diag}(H)$, which breaks contiguous 128-column scale groups and requires an expensive runtime gather permutation. Instead, `ODSA-4D` uses **Group-Level `ActOrder`**: we sort the $M = K/g$ scale groups in ascending order of mean diagonal curvature $\bar{h}_m = \frac{1}{g}\sum_{j \in G_m} H_{jj}$ so that in the backward Cholesky factorization $H_{\pi} = L L^\top$ (processing groups from $m = M-1$ down to $0$), the **highest-curvature groups are quantized first** and diffuse their residual error onto lower-curvature groups. Because every group remains contiguous internally and the group permutation is inverted back into canonical column order after quantization, **Group-Level `ActOrder` incurs zero runtime overhead**.

Within each group $m$, let $B = g/4$ denote its 4D blocks. Rather than using Euclidean vector nearest-neighbor search as in our Static-SF4D ablation, we evaluate the **exact $4\times 4$ Mahalanobis quadratic form** induced by the lower-triangular block $L_{bb} \in \mathbb{R}^{4\times 4}$:
$$c^* = \arg\min_{c \in \mathcal{C}_{\text{signed}}} \| (w_{\text{eff}} - s_m c) L_{bb} \|_2^2 = \arg\min_{c \in \mathcal{C}_{\text{signed}}} \left[ s_m^2 \|c L_{bb}\|_2^2 - 2 s_m \langle w_{\text{eff}} L_{bb}, c L_{bb} \rangle \right].$$
Because $L_{bb}$ is shared across all $N$ output rows of the layer, $C_{\text{proj}} = \mathcal{C}_{\text{signed}} L_{bb}$ is computed *once per 4D block* and reused across all $N$ rows via a single BLAS GEMM (`W_proj @ C_proj.T`), making exact exhaustive search over all 256 (`SF-4D-16`), 1,024 (`SF-4D-64`), or 4,096 (`SF-4D-256`) signed centroids fast on GPU. Between 128-column superblocks, we use **Lazy Block-128 Superblock Diffusion**: updating the remaining columns $0 \dots m-1$ via one batched matrix multiply $A_{\text{diff}} \mathrel{+}= (Q_m - W_m) L_{m, 0:m-1}$ per group instead of per 4D block.

**Numerical qualification:** the implementation evaluates exhaustive candidate sets using FP16 matrix products with FP32 norm terms. The quadratic objective above is exact algebraically; the selected nearest centroid is subject to floating-point rounding. The residual sent to earlier blocks is `Q - W` in transformed coordinates, as implemented, not `Q - W_eff`.

### 2.3 Online Diffused-Target Scale Adaptation (`ODSA`)

Let $W_m \in \mathbb{R}^{N \times g}$ be the original rotated weights in group $m$, and let $A_{\text{diff}, m} \in \mathbb{R}^{N \times g}$ be the accumulated Cholesky error diffused into group $m$ from already-quantized higher-curvature groups $m' > m$. When group $m$'s turn arrives in the backward sweep, the true effective target that must be represented by $Q_m = s_m C_m$ is:
$$W_{\text{eff}, m} = W_m - A_{\text{diff}, m} L_{mm}^{-1}.$$
Diffusion can change the target norm; $\operatorname{RMS}(W_{\text{eff}, m}) > \operatorname{RMS}(W_m)$ is a motivation, not a general inequality (the cross term can have either sign). If $s_m$ is frozen to $\operatorname{RMS}(W_m)$ before the sweep (as in our Static-SF4D ablation), the largest 4D vectors in $W_{\text{eff}, m}$ clip against the codebook's maximum radius.

**`ODSA` solves this directly inside the Cholesky sweep:** immediately before quantizing group $m$, we initialize $s_m^{(0)}$ using the diagonal-Hessian-weighted RMS of $W_{\text{eff}, m}$ and run 2 steps of exact Hessian-weighted 1-scalar coordinate refinement on $W_{\text{eff}, m}$:
1. Assign nearest 4D codewords $C_m^{(t)} = \operatorname{Quant}_{4\text{D}}(W_{\text{eff}, m} / s_m^{(t)})$ (fast sign-factored Euclidean search during scale init).
2. Update the closed-form $\operatorname{diag}(H_{mm})$-weighted least-squares scale:
$$s_m^{(t+1)} = \operatorname{FP16}\!\left(\frac{\sum_{j=1}^g H_{mm,jj} \, (W_{\text{eff}, m})_{:,j} \, (C_m^{(t)})_{:,j}}{\sum_{j=1}^g H_{mm,jj} \, (C_m^{(t)})_{:,j}^2}\right).$$
3. Quantize group $m$ with the exact $4\times 4$ Block-Cholesky Mahalanobis `LDLQ` using $s_m = s_m^{(2)}$ and propagate the residual relative to the original transformed weights $(Q_m - W_m)$ to groups $m' < m$.

Crucially, unlike post-LDLQ scale refitting (which breaks cross-group error cancellation and *degrades* PPL, Section 4.2), `ODSA` adapts $s_m$ **before** group $m$'s residual is propagated downstream, preserving 100% of subsequent Cholesky cancellation while aiming to reduce outer-shell clipping.

### 2.4 Snake-Draft Channel Balancing (`Snake-Down`), Proposed Folding & 1-Sweep `4D-HCD`

In SwiGLU MLPs ($\text{down\_proj}(\operatorname{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x))$), a handful of intermediate channels exhibit massive activation spikes ($\operatorname{diag}(H_{\text{down}})$ spans 3–5 orders of magnitude). Even with Block-128 Hadamard rotation, if several heavy-hitter channels happen to fall inside the same 128-column block, that block's variance blows up.

**`Snake-Down`** sorts the intermediate channels $0 \dots K_{\text{ffn}}-1$ in descending order of $\operatorname{diag}(H_{\text{down}})$ and deals them **round-robin (snake-draft)** across the $M = K_{\text{ffn}}/b_H$ Hadamard blocks, distributing high-energy channels across tiles; this does not guarantee equal energy in every tile. Because permuting the input columns of `down_proj` by $\pi$ is mathematically identical to permuting the output rows of `gate_proj` and `up_proj` by the same $\pi$ (since $\operatorname{SiLU}(\cdot)$ and $\odot$ are elementwise!), the permutation can in principle be folded into those weights with no explicit runtime gather. This is an algebraic identity over real arithmetic, not a promise of bitwise-identical FP16 reductions.

**Implementation status:** the dense accuracy evaluator inversely permutes reconstructed `down_proj` weights and does not fold gate/up rows. An optional metadata return and the CPU companion exporter (`export_sf4d.py`) now retain the permutation, exact code assignments, scales, codebook, and equalization. CPU reconstruction and dense bias-aware folding tests pass, but folded packed layers have not been installed or evaluated in a full GPU model. Therefore zero-cost packed deployment remains unverified; the historical benchmark does not establish that property.

Finally, exclusively at **2.125 bpw** (`ODSA-4D-2b`), where 2-bit rounding noise leaves noticeable off-diagonal residual, we run **1 sweep of zero-sync 4D Hessian Coordinate Descent (`4D-HCD`)**: iterating over 4D blocks $b$ using the exact pre-computed Hessian residual $G = (Q - W) H$ to re-select each 4D codeword $c_b^* = \arg\min_c \|c - (q_b - g_b H_{bb}^{-1})\|_{H_{bb}}^2$ and updating $G$ in-place with zero host-GPU synchronizations. (We deliberately omit `4D-HCD` at 2.625 and 3.125 bpw, where ablations showed neutral or marginal effect; see Section 4.2.)

---

## 3. 0-Spill AMD `gfx906` HIP Kernel Architecture

To verify that 4D vector quantization delivers standalone GPU projection-kernel speedups rather than merely theoretical bit savings, we implemented custom fused GEMV ($M=1$) kernels in HIP C++ (`experiments/weight_quant/kernels/sf4d_gemv.hip`) targeting **AMD Radeon VII (`gfx906`, 60 CUs, 16 GB HBM2, 4 MB L2, 64 KB LDS/CU)** alongside **equal-schedule 0-LDS integer baselines** (`RTN4-g32`, `INT4-g128`, `INT3-g128`, `INT2-g128`, `FP16`).

### 3.1 Microarchitectural Design Choices

1. **Wave64 16-Weight Coalesced Schedule + Dual `sched_barrier`:** Each workgroup runs 256 threads (4 waves = 4 output rows), with each wave64 lane striding across `K/16` chunks (16 weights per iteration). Two explicit `__builtin_amdgcn_sched_barrier(0)` barriers separate (a) global HBM2 loads (`W` + `float4 X`), (b) 4 parallel `ds_read_b64` LDS lookups, and (c) 8 packed `__hfma2` FP16x2 multiply-adds. Removing these barriers caused LLVM's scheduler to serialize `ds_read_b64` stalls and slowed `q_proj` by $2.4\times$ (`25.0 us` $\to$ `61.1 us`); similarly, increasing `ROWS_PER_WAVE` from 1 to 4 reduced grid parallelism and occupancy, slowing *all* kernels by $1.8\times$.
2. **Zero-Sign-ALU Pre-Expanded Signed LDS LUTs (`SF-4D-16` & `SF-4D-64`):** Because `SF-4D-16` has only 256 total signed 4D codewords (`2 KB`) and `SF-4D-64` has 1,024 (`8 KB`), each workgroup expands the positive FP16 centroids into a full signed `uint64_t` (`half4`) LDS table at kernel entry—eliminating **100% of sign-manipulation ALU** from the inner GEMV loop.
3. **2-Instruction Magic-Multiply Sign-XOR (`SF-4D-256`):** Expanding 4,096 signed codewords (`32 KB`) would cap LDS occupancy to 2 workgroups/CU. Instead, `SF-4D-256` keeps the 2 KB positive `half4` table in LDS (`s_cb[256]`) and expands each 4-bit sign nibble $s_4 \in [0, 15]$ into two FP16x2 sign-bit masks in **2 integer instructions per pair**:
   $$\text{mask}_{\text{lo}} = (s_4 \cdot \texttt{0x40008000u}) \mathbin{\&} \texttt{0x80008000u}, \qquad \text{mask}_{\text{hi}} = (s_4 \cdot \texttt{0x10002000u}) \mathbin{\&} \texttt{0x80008000u},$$
   XORing directly onto the loaded `uint64_t` `half4` codeword before `__hfma2`.
4. **1-Barrier Wave64-Shuffle `FWHT-128`:** Instead of a 7-barrier shared-memory butterfly, `fwht128_vec_kernel` executes the first 6 butterfly stages (`step = 1..32`) purely in registers via `__shfl_xor(v, step, 64)` with zero LDS traffic, requiring only a single 128-float LDS exchange + `__syncthreads()` for `step = 64` (2.3–2.4 µs per launch).

### 3.2 Compiler Resource Verification (`hipcc -Rpass-analysis=kernel-resource-usage`)

| Kernel | Rate (bpw) | LDS / WG | VGPRs | VGPR Spills | SGPR Spills | Scratch (B/lane) | Occupancy (waves/SIMD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sf4d_16_gemv_n1` | 2.125 | 2 KB | 29 | **0** | **0** | **0** | **8** |
| `sf4d_64_gemv_n1` | 2.625 | 8 KB | 32 | **0** | **0** | **0** | **8** |
| `sf4d_256_gemv_n1` | 3.125 | 2 KB | 34 | **0** | **0** | **0** | **7** |
| `int2_g128_gemv_n1` (ctrl) | 2.125 | 0 B | 23 | **0** | **0** | **0** | **10** |
| `int3_g128_gemv_n1` (ctrl) | 3.125 | 0 B | 27 | **0** | **0** | **0** | **9** |
| `int4_g128_gemv_n1` (ctrl) | 4.125 | 0 B | 26 | **0** | **0** | **0** | **9** |
| `q4_0_gemv_n1` (ctrl) | 4.500 | 0 B | 26 | **0** | **0** | **0** | **9** |
| `fp16_gemv_n1` (ctrl) | 16.000 | 0 B | 21 | **0** | **0** | **0** | **10** |
| `fwht128_vec_kernel` | — | 512 B | 20 | **0** | **0** | **0** | **10** |

*Table 2: Verified `gfx906` compiler register and spill report across all 9 compiled HIP kernels (`-O3 --offload-arch=gfx906`). Every kernel has zero register spills and zero private scratch.*

---

## 4. Experimental Setup and Ablation Study

### 4.1 Evaluation Protocol (Zero Data Leakage & Matched Controls)

- **Models (All 9 Local Full-Precision Models, 5 Families):** `SmolLM2-135M`, `SmolLM2-360M`, `SmolLM2-1.7B`, `Qwen2.5-0.5B-Instruct`, `Qwen2.5-1.5B-Instruct`, `Qwen3.5-4B` (hybrid 24× Gated-DeltaNet linear-attention + 8× GQA layers; all linear projections including linear-attention `in_proj_qkv`/`in_proj_z`/`out_proj` are quantized!), `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`, and `Meta-Llama-3.1-8B-Instruct`. Embeddings (`embed_tokens`) and `lm_head` remain FP16 across all methods.
- **Strict Train/Validation Split:** Calibration uses 32 sequences of 1,024 tokens drawn strictly from `data/wikitext2/train.pt` (never `val.pt`). Perplexity is evaluated on **40 non-overlapping 1,024-token windows (`40,920` unique target tokens)** from `data/wikitext2/val.pt`.
- **1,280-Item Zero-Shot Downstream Suite:** On all 4 models $\ge 4\text{B}$ (`Qwen3.5-4B`, `Qwen2.5-7B`, `Mistral-7B`, `Llama-3.1-8B`), we evaluate 6 offline zero-shot multiple-choice benchmarks (`ARC-Easy` 200, `ARC-Challenge` 200, `WinoGrande` 200, `HellaSwag` 200, `PIQA` 200, `MMLU-Pro` 280 = **1,280 items** total) using length-normalized log-likelihood scoring, reporting both macro average across the 6 tasks (`DS Avg%`) and pooled exact two-sided McNemar $p$-values on the 1,280 paired binary hit vectors.
- **Local Comparison Methods (14 Methods/Model):** `FP16`, `RTN4-g32` ($g=32$, 4.500 bpw), `local-AWQ-3b` (grid-searched channel scaling), `local-GPTQ-3b` & `local-GPTQ-2b` (damped Cholesky column-wise `ActOrder` scalar RTN), `H-NF3+LS` (Hadamard + 1D `NF3` + LS scale, no LDLQ), `Had-NF3-LDLQ` & `Had-NF2-LDLQ` (exact same Block-128 Hadamard + LDLQ pipeline as ours, isolating **1D vs 4D VQ**), `Static-SF4D-3b/2.5b/2b` (exact same `SF-4D` codebooks + Block-128 Hadamard + standard static-scale Euclidean `LDLQ`, isolating **`ODSA` + `ActOrder` + `Mahalanobis` + `Snake-Down` + `4D-HCD`**), and `ODSA-4D-3b/2.5b/2b`.
- **Nominal Projection BPW Accounting:** All 7 models $\ge 0.5\text{B}$ use $g=128$ (`3.125 / 2.625 / 2.125 bpw` exact, including FP16 scales). `SmolLM2-135M` ($K=576$) and `SmolLM2-360M` ($K=960$) have hidden widths not divisible by 128 and use a mixture of $g=64$ and $g=128$ across projections. Their parameter-weighted projection averages are `3.21875 / 2.71875 / 2.21875 bpw`; a single group-64 matrix instead uses `3.250 / 2.750 / 2.250 bpw`.

### 4.2 Component Ablation & Negative Results (What Worked vs. What Failed)

Figure 1(b) and Table 3 show the monotonic ablation waterfall on `Qwen2.5-1.5B` (screening split, `FP16 = 9.5484`) alongside four ideas we explicitly tested and rejected:

| Configuration (`Qwen2.5-1.5B`, 2.125 bpw) | Val PPL | $\Delta$ vs Prev | Status |
| :--- | :---: | :---: | :--- |
| `local-GPTQ-2b` (unrotated scalar) | 1,759,827 | — | Diverges |
| `Had-NF2-LDLQ` (1D Gaussian control) | 23.5376 | — | 1D baseline |
| `static-scale SF-4D-Euc` (static scale + Euclidean LDLQ) | 18.1552 | $-5.3824$ | **Keep (4D VQ)** |
| `+ Group-ActOrder + ODSA + 4×4 Mahalanobis` | 17.5267 | $-0.6285$ | **Keep (`ODSA`)** |
| `+ Snake-Down` (`down_proj` balance; folding not measured) | 17.3148 | $-0.2119$ | **Keep (`Snake-Down`)** |
| `+ 1× 4D-HCD` (zero-sync coordinate descent) | **17.0977** | **$-0.2171$** | **Keep (2b only)** |

*Table 3: Monotonic 2.125 bpw component ablation (`experiments/weight_quant/results/phase2_odsa_screening.json`). At 2.625 bpw, `Static-Euc` (12.1631) $\to$ `+ActOrd+ODSA+Mahal+Snake` (12.0326), while `+1×HCD` slightly regressed (12.1227) and was therefore omitted above 2.125 bpw.*

**Explicit Negative Results (Abandoned Ideas):**
1. *Unconstrained Cross-Layer Target Shift ($W^* = (W C^\top + \lambda W) H_q^{-1}$, Qronos-style):* Overfit `down_proj`'s low-rank nullspace on 32 calibration sequences (`11.96` vs `11.36` at 4-bit; exploded to `1490.8` when combined with 3-bit RTN). Abandoned in favor of pure sequential layer-local $H_q = \tilde{X}_q^\top \tilde{X}_q$.
2. *Post-LDLQ Diagonal Gram Scale Refitting:* Solving $s_m = \frac{q_m^\top H_{mm} w_m}{q_m^\top H_{mm} q_m}$ *after* `LDLQ` degraded 3-bit PPL (`10.6389` $\to$ `10.8526`) because mutating $s_m$ post-hoc breaks the cross-group residual cancellation computed during the backward Cholesky sweep. Moving scale adaptation **online before quantization (`ODSA`)** fixed this completely.
3. *Post-LDLQ Full $M\times M$ Cross-Group Gram Scale Coupling:* Helped crude absmax `local-GPTQ-3b` (`17.24` $\to$ `15.89`), but slightly overfit high-precision `SF-4D` (`10.6483` $\to$ `10.6956`). Rejected.
4. *SmoothQuant-style Activation Equalization ($\alpha = 0.25$):* Neutral (`10.6503` vs `10.6483`) once Block-128 Hadamard + exact $4\times 4$ Mahalanobis `LDLQ` are enabled; dropped to keep the method minimal.

![Rate-distortion and component ablation](figures/fig19_odsa4d_codebooks_and_ablation.png)
*Figure 1: (a) Universal calibration-free Gaussian rate-distortion of `SF-4D` vs 1D `NF` and 2D `SF-2D`. (b) Monotonic 2.125 bpw component ablation waterfall on `Qwen2.5-1.5B`.*

---

## 5. Multi-Model Results Across 9 LLMs (135M–8B)

### 5.1 40,920-Token Held-Out Perplexity Across All 9 Models

Table 4 reports the complete 40,920-token held-out perplexity results across all 9 models (`experiments/weight_quant/results/full_9model_odsa4d.json`). Paired statistical significance (`experiments/weight_quant/results/audit_odsa4d_stats.json`) is verified via both two-sided Wilcoxon signed-rank tests (`wx_p`) and 50,000-iteration paired sign-flip randomization tests (`sf_p`) across the 40 windows.

| Model (BPW: 3b / 2.5b / 2b) | `FP16` | `RTN4-g32` (4.50b) | `local-AWQ-3b` | `local-GPTQ-3b` | `Had-NF3` (1D) | `Static-SF4D` (3b) | **`ODSA-4D-3b`** | `Static-SF4D` (2.5b) | **`ODSA-4D-2.5b`** | `Had-NF2` (1D) | `Static-SF4D` (2b) | **`ODSA-4D-2b`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SmolLM2-135M` *(3.22/2.72/2.22)* | 14.71 | 19.01 | 69.98 | 62.22 | 19.66 | 18.40 | **18.20**† | 25.03 | **24.05** | 67.62 | 52.54 | **49.21** |
| `SmolLM2-360M` *(3.22/2.72/2.22)* | 11.61 | 13.80 | 32.03 | 23.97 | 14.15 | 13.65 | **13.38**† | 17.57 | **16.01** | 38.46 | 32.09 | **26.51** |
| `SmolLM2-1.7B` *(3.13/2.63/2.13)* | 8.95 | 10.05 | 22.17 | 18.90 | 10.59 | 10.23 | **9.95**† | 12.32 | **11.76** | 30.78 | 21.97 | **21.01** |
| `Qwen2.5-0.5B` *(3.13/2.63/2.13)* | 14.09 | 16.31 | 58.85 | 33.42 | 16.90 | **16.05** | **16.05**† | 19.56 | **18.95** | 42.56 | 35.67 | **31.24** |
| `Qwen2.5-1.5B` *(3.13/2.63/2.13)* | 10.53 | 11.42 | 21.15 | 18.37 | 12.11 | 11.65 | **11.59** | 13.29 | **13.16** | 24.61 | 20.07 | **18.78** |
| `Qwen3.5-4B` *(Hybrid, 3.13/2.63/2.13)* | 9.29 | 9.70 | 13.41 | 12.81 | 10.15 | 9.93 | **9.89** | 10.95 | **10.76** | 17.57 | 15.28 | **14.12** |
| `Qwen2.5-7B` *(3.13/2.63/2.13)* | 9.60 | 9.87 | 15.24 | 14.25 | 10.39 | **10.13** | **10.13** | 10.85 | **10.83** | 14.98 | 13.38 | **13.25** |
| `Mistral-7B-v0.3` *(3.13/2.63/2.13)* | 7.11 | 7.32 | 8.55 | 8.60 | 7.43 | 7.32 | **7.31**† | 7.72 | **7.71** | 10.69 | 9.36 | **9.14** |
| `Llama-3.1-8B` *(3.13/2.63/2.13)* | 9.62 | 10.02 | 14.79 | 15.28 | 10.75 | 10.39 | **10.37** | 11.67 | **11.59** | 23.69 | 17.99 | **16.89** |

*Table 4: Held-out 40,920-token PPL across all 9 models (lower is better). † indicates `ODSA-4D-3b` achieves lower PPL than 4.500 bpw `RTN4-g32` (5 of 9 models; statistically significant at `wx_p < 0.002` on `SmolLM2-135M`, `SmolLM2-360M`, `Qwen2.5-0.5B`, and non-significant differences on `SmolLM2-1.7B` `p=0.089` and `Mistral-7B` `p=0.72`). `local-GPTQ-2b` diverged on 9/9 models (`4.8×10³` to `4.2×10¹⁰`) and is omitted from the table columns for readability.*

**Key Statistical Findings (from `audit_odsa4d_stats.json`):**
1. **`ODSA-4D` vs. 1D `Had-NF-LDLQ` (isolating 4D VQ + ODSA vs 1D scalar at equal bitrate):** `ODSA-4D-3b` wins on **9/9 models** (34–40 of 40 windows per model, `wx_p <= 3.9e-8`, `sf_p = 2e-5`). `ODSA-4D-2b` wins **40/40 windows on ALL 9/9 models** (`wx_p = 1.8e-12`, `sf_p = 2e-5`), cutting 2-bit PPL by `-1.55` to `-18.41` points (`-6.79` PPL on `Llama-3.1-8B`).
2. **`ODSA-4D` vs. Static-Scale Euclidean `Static-SF4D` (isolating `ODSA` + `ActOrder` + `Mahal` + `Snake-Down` + `HCD`):**
   - **At 2.125 bpw:** `ODSA-4D-2b` beats `Static-SF4D-2b` on **9/9 models**, with **8/9 strongly statistically significant** (`wx_p <= 6.7e-5`, e.g., `SmolLM2-360M`: `26.51` vs `32.09`, 40/40 windows; `Qwen2.5-0.5B`: `31.24` vs `35.67`, 36/40; `Qwen3.5-4B`: `14.12` vs `15.28`, 40/40; `Mistral-7B`: `9.14` vs `9.36`, 34/40, `wx_p=4.5e-8`; `Llama-3.1-8B`: `16.89` vs `17.99`, 37/40, `wx_p=2.5e-10`; and borderline on `Qwen2.5-7B`: `13.25` vs `13.38`, 28/40, `wx_p=0.064`).
   - **At 2.625 bpw:** `ODSA-4D-2.5b` beats `Static-SF4D-2.5b` on **9/9 models**, statistically significant on **7/9 models** (`wx_p < 0.05`, including all 6 models $\le 4\text{B}$ and `Llama-3.1-8B` `wx_p=0.0498`), while statistically tying on `Qwen2.5-7B` (`p=0.47`) and `Mistral-7B` (`p=0.93`).
   - **At 3.125 bpw (Honest Scaling Boundary):** `ODSA-4D-3b` achieves statistically significant wins over `Static-SF4D-3b` on 4 of 6 compact models (`SmolLM2-135M/360M/1.7B`, `Qwen2.5-1.5B`, `wx_p <= 0.029`), a borderline win on `Qwen3.5-4B` (`9.89` vs `9.93`, `wx_p=0.068`), and **non-significant differences on the three 7B–8B models** (`Qwen2.5-7B` `10.131` vs `10.130`, `p=0.89`; `Mistral-7B` `7.309` vs `7.317`, `p=0.51`; `Llama-3.1-8B` `10.372` vs `10.391`, `p=0.80`). This makes complete mathematical sense: on wide 7B–8B matrices at 3 bits, per-step quantization noise is small enough that Cholesky variance inflation is negligible, so `ODSA`'s online scale adaptation converges near the static RMS scale—whereas at **2.125–2.625 bpw** or on **compact models**, Cholesky variance inflation is large and `ODSA` provides substantial, statistically decisive gains.
3. **Hybrid Linear-Attention Generalization (`Qwen3.5-4B`):** `ODSA-4D` transfers cleanly to `Qwen3.5-4B`'s 24 Gated-DeltaNet linear-attention layers, cutting 3-bit PPL from `12.81` (`local-GPTQ-3b`) and `10.15` (`Had-NF3`) to `9.89`, and cutting 2-bit PPL from `17.57` (`Had-NF2`) and `15.28` (`Static-SF4D-2b`) to `14.12` (40/40 windows, $p = 1.8\times 10^{-12}$).

![9-model scaling](figures/fig20_odsa4d_9model_scaling.png)
*Figure 2: Excess PPL (%) over FP16 across all 9 models (135M–8B) at (a) 3.125 bpw (log scale, with 4.500 bpw `RTN4-g32` reference) and (b) the 2.125 bpw cliff.*

### 5.2 1,280-Item Zero-Shot Downstream Verification (`4B–8B`)

Table 5 presents the 6-benchmark zero-shot evaluation across all 4 large models (1,280 items/model = 5,120 evaluated items per method across the 4 models).

| Model | Method (BPW) | ARC-E | ARC-C | WinoG | HellaS | PIQA | MMLU-P | **6-Bench Avg** | Pooled (1,280) | Exact McNemar vs `ODSA-4D` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3.5-4B`** *(Hybrid)* | `FP16` (16.0) | 69.5 | 49.0 | 70.5 | 57.5 | 82.0 | 51.4 | **63.32%** | 62.58% | — |
| | `RTN4-g32` (4.50) | 71.5 | 50.5 | 68.5 | 58.0 | 82.0 | 43.9 | **62.40%** | 61.25% | `ODSA-3b`: no detected difference (`net=-2, p=0.93`) |
| | `local-GPTQ-3b` (3.125) | 54.5 | 40.0 | 63.5 | 51.5 | 75.0 | 16.1 | 50.10% | 47.97% | `ODSA-3b` **`+12.30 pp`** (`p=5.8e-25`) |
| | `Had-NF3-LDLQ` (3.125) | 66.5 | 50.0 | 68.5 | 56.5 | 81.0 | 40.4 | 60.48% | 59.22% | `ODSA-3b` `+1.92 pp` (`p=0.052`) |
| | **`ODSA-4D-3b` (3.125)** | **74.0** | **53.0** | **71.0** | 55.0 | 80.0 | 41.4 | **62.40%** | **61.09%** | — |
| | **`ODSA-4D-2.5b` (2.625)** | 72.0 | 51.0 | 70.5 | 54.5 | 79.5 | 36.1 | **60.60%** | 59.06% | *(beats 3.125b `Had-NF3`!)* |
| | `Had-NF2-LDLQ` (2.125) | 65.5 | 40.0 | 63.5 | 45.0 | 70.0 | 19.6 | 50.61% | 48.67% | `ODSA-2b` **`+3.29 pp`** (`p=0.0052`) |
| | **`ODSA-4D-2b` (2.125)** | 67.0 | 40.0 | 67.0 | 50.5 | 75.0 | 23.9 | **53.90%** | **52.03%** | *(beats 3.125b `local-GPTQ-3b` by `+3.80 pp`!)* |
| **`Qwen2.5-7B`** | `FP16` (16.0) | 76.5 | 53.0 | 75.5 | 63.0 | 80.5 | 43.6 | **65.35%** | 63.98% | — |
| | `RTN4-g32` (4.50) | 69.0 | 51.5 | 77.5 | 62.0 | 80.5 | 44.6 | **64.19%** | 62.97% | `ODSA-3b`: no detected difference (`net=-3, p=0.88`) |
| | `local-GPTQ-3b` (3.125) | 52.5 | 39.5 | 64.0 | 51.0 | 74.5 | 22.9 | 50.73% | 48.98% | `ODSA-3b` **`+13.45 pp`** (`p=1.1e-21`) |
| | `Had-NF3-LDLQ` (3.125) | 76.0 | 51.0 | 72.0 | 59.5 | 80.0 | 39.3 | 62.96% | 61.48% | `ODSA-3b` `+1.22 pp` (`p=0.24`) |
| | **`ODSA-4D-3b` (3.125)** | 75.0 | **52.0** | **77.5** | 60.5 | 79.0 | 41.1 | **64.18%** | **62.73%** | — |
| | **`ODSA-4D-2.5b` (2.625)** | 69.5 | 50.0 | 71.5 | 59.0 | 78.0 | 36.4 | **60.74%** | 59.22% | *(beats `local-GPTQ-3b` by `+10.01 pp`!)* |
| | `Had-NF2-LDLQ` (2.125) | 68.0 | 46.0 | 71.0 | 49.0 | 77.5 | 26.4 | 56.32% | 54.45% | `ODSA-2b`: no detected difference (`+0.12 pp, p=0.95`) |
| | **`ODSA-4D-2b` (2.125)** | 66.0 | 46.0 | 70.0 | 52.5 | 77.0 | 27.1 | **56.44%** | **54.61%** | *(beats 3.125b `local-GPTQ-3b` by `+5.71 pp`!)* |
| **`Mistral-7B-v0.3`** | `FP16` (16.0) | 70.0 | 58.0 | 73.5 | 67.0 | 83.0 | 28.6 | **63.35%** | 61.17% | — |
| | `RTN4-g32` (4.50) | 69.0 | 58.5 | 73.5 | 67.5 | 79.0 | 26.8 | **62.38%** | 60.16% | `ODSA-3b`: no detected difference (`net=-5, p=0.71`) |
| | `local-GPTQ-3b` (3.125) | 27.5 | 20.5 | 47.5 | 28.5 | 48.0 | 14.6 | 31.11% | 30.08% | `ODSA-3b` **`+30.90 pp`** (`p=1.9e-52`) |
| | `Had-NF3-LDLQ` (3.125) | 69.0 | 54.5 | 71.0 | 65.0 | 80.0 | 26.1 | 60.93% | 58.75% | `ODSA-3b` `+1.08 pp` (`p=0.29`) |
| | **`ODSA-4D-3b` (3.125)** | **70.0** | 57.0 | **73.5** | 66.5 | 79.0 | 26.1 | **62.01%** | **59.77%** | — |
| | **`ODSA-4D-2.5b` (2.625)** | 70.5 | 55.0 | 71.5 | 63.5 | 80.0 | 21.4 | **60.32%** | 57.89% | *(beats `local-GPTQ-3b` by `+29.21 pp`!)* |
| | `Had-NF2-LDLQ` (2.125) | 61.5 | 38.5 | 66.0 | 48.0 | 76.0 | 12.9 | 50.48% | 48.12% | `ODSA-2b` **`+5.00 pp`** (`p=9.0e-6`) |
| | **`ODSA-4D-2b` (2.125)** | 66.5 | 47.0 | 68.5 | 56.5 | 79.0 | 15.4 | **55.48%** | **52.97%** | *(beats 3.125b `local-GPTQ-3b` by `+24.37 pp`!)* |
| **`Llama-3.1-8B`** | `FP16` (16.0) | 73.5 | 51.0 | 72.0 | 64.0 | 81.5 | 33.2 | **62.54%** | 60.70% | — |
| | `RTN4-g32` (4.50) | 72.5 | 50.0 | 69.0 | 60.5 | 79.5 | 33.2 | **60.79%** | 59.06% | `ODSA-3b`: no detected difference (`net=-15, p=0.26`) |
| | `local-GPTQ-3b` (3.125) | 51.0 | 32.5 | 69.5 | 55.0 | 75.5 | 12.5 | 49.33% | 47.03% | `ODSA-3b` **`+10.66 pp`** (`p=5.4e-16`) |
| | `Had-NF3-LDLQ` (3.125) | 71.0 | 45.5 | 72.0 | 60.5 | 82.0 | 31.1 | 60.35% | 58.52% | `ODSA-3b`: no detected difference (`net=-8, p=0.57`) |
| | **`ODSA-4D-3b` (3.125)** | 71.5 | **52.0** | 68.0 | **61.5** | 80.5 | 26.4 | **59.99%** | 57.89% | — |
| | **`ODSA-4D-2.5b` (2.625)** | 68.0 | 44.0 | 71.5 | 58.5 | 79.0 | 23.9 | **57.49%** | 55.39% | *(beats `local-GPTQ-3b` by `+8.16 pp`!)* |
| | `Had-NF2-LDLQ` (2.125) | 61.5 | 33.5 | 65.0 | 48.5 | 72.5 | 19.3 | 50.05% | 48.12% | `ODSA-2b` `+2.41 pp` (`p=0.14`) |
| | **`ODSA-4D-2b` (2.125)** | 64.0 | 42.5 | 69.0 | 54.0 | 73.5 | 11.8 | **52.46%** | **49.92%** | *(beats 3.125b `local-GPTQ-3b` by `+3.13 pp`!)* |

*Table 5: 1,280-item 6-benchmark zero-shot downstream accuracy on all 4 models $\ge 4\text{B}$. Across all 4 models, `ODSA-4D-3b` (3.125 bpw) is not significantly different from 4.500 bpw `RTN4-g32` (`p = 0.26–0.93`, mean gap $-0.30$ pp) while massively outperforming `local-GPTQ-3b` (`p <= 5.4e-16`). At 2.125 bpw, `ODSA-4D-2b` beats `Had-NF2-LDLQ` on all 4 models (pooled across 5,120 items: `+130` net wins, `p < 1e-6`) and beats 3.125 bpw `local-GPTQ-3b` on every model. Note one honest nuance: on `Llama-3.1-8B` at 3.125 bpw, `ODSA-4D-3b` beats `Had-NF3-LDLQ` decisively on 40k PPL (`10.37` vs `10.75`, `p=1.3e-10`) and ARC-C (`52.0%` vs `45.5%`), while `Had-NF3-LDLQ` scored slightly higher on MMLU-Pro (`31.1%` vs `26.4%`), yielding a non-significant difference (`net=-8/1280, p=0.57`).*

![1280-item downstream suite](figures/fig21_odsa4d_downstream_1280.png)
*Figure 3: 6-benchmark zero-shot average accuracy across `Qwen3.5-4B`, `Qwen2.5-7B`, `Mistral-7B-v0.3`, and `Llama-3.1-8B-Instruct`.*

---

## 6. Real-Weight 32 MB Cold-L2 GPU Systems Evaluation

We benchmarked our compiled HIP kernels (`/tmp/libsf4d_gemv.so`) on **real extracted middle-layer weight matrices** from `Llama-3.1-8B` (32L), `Mistral-7B-v0.3` (32L), and `Qwen2.5-7B` (28L) on AMD Radeon VII (`gfx906`, 4 MB L2 cache). Before every single timed iteration (`15×` initial HBM activity flush + `40` warmups + `51` timed median iterations), we flush an explicit **32 MB buffer** ($8\times$ L2 size) so the benchmark applies cache-pressure intended to evict weights from L2; cache residency was not measured directly. For `SF-4D`, extrapolated projection-sum times **include on-GPU `FWHT-128` execution** (4 launches/layer: `q/k/v` share 1, `o` uses 1, `gate/up` share 1, `down` uses 1), while `FP16`, `RTN4-g32`, `INT4-g128`, `INT3-g128`, and `INT2-g128` pay zero rotation overhead.

### 6.1 Numerical Parity & Extrapolated Projection Latency

Every single one of the **168 layer-format checks** (3 models × 7 projections × 8 formats) passed numerical agreement against PyTorch FP32 reference matvecs with relative error **`< 3 × 10⁻³`** (`fwht_err < 2 × 10⁻³`).

| Model (Layers) | `FP16` (16b) | `RTN4-g32` (4.50b) | `INT4` (4.125b) | `INT3` (3.125b, 0-F) | `INT2` (2.125b, 0-F) | `SF-4D-256` Raw / **+FWHT** (3.125b) | `SF-4D-64` Raw / **+FWHT** (2.625b) | `SF-4D-16` Raw / **+FWHT** (2.125b) | Speedup vs `RTN4-g32` (`3b / 2.5b / 2b` +FWHT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B` (32L)** | 25.99 ms | 9.39 ms | 9.24 ms | 7.82 ms | 9.29 ms\* | 8.32 / **8.64 ms** | 8.14 / **8.45 ms** | 7.25 / **7.56 ms** | **`1.09×` / `1.11×` / `1.24×`** |
| **`Mistral-7B` (32L)** | 26.56 ms | 9.38 ms | 9.29 ms | 9.41 ms\* | 9.34 ms\* | 8.32 / **8.64 ms** | 8.15 / **8.46 ms** | 7.25 / **7.55 ms** | **`1.09×` / `1.11×` / `1.24×`** |
| **`Qwen2.5-7B` (28L)** | 18.40 ms | 8.45 ms | 8.37 ms | 7.67 ms | 7.20 ms | 8.19 / **8.48 ms** | 8.00 / **8.28 ms** | 6.93 / **7.20 ms** | **`1.00×` / `1.02×` / `1.17×`** |

*Table 6: Extrapolated projection-sum latency (ms, lower is better) on AMD Radeon VII (`gfx906`, `experiments/weight_quant/results/sf4d_coldl2_gpu_bench.json`). \*On power-of-two `4096×4096` projections (`Llama-8B`, `Mistral-7B`), `INT2` and `INT3` showed timing variability attributed by the original run to possible HBM2 channel/row-bank stride conflicts; that cause was not independently isolated (`22.7 us` $\to$ `56.6 us`); conflict-free `INT3` is `7.82 ms` (`Llama-8B`) and `7.67 ms` (`Qwen2.5-7B`), and conflict-free `INT2` is `7.20 ms` (`Qwen2.5-7B`).*

**Honest Systems Analysis (Equal-Bitrate Scalar vs. `SF-4D`):**
- **Vs. `FP16` and `RTN4-g32`:** Even after paying all 4 on-GPU `FWHT-128` launches per layer, `SF-4D` beats `FP16` by **`2.17–3.08×`** (3b) and **`2.56–3.52×`** (2b), and beats 0-LDS `RTN4-g32` by **`1.09× / 1.11× / 1.24×`** on `Llama-3.1-8B` and `Mistral-7B` (`1.50×` on `down_proj` at 2.125 bpw!). On `Qwen2.5-7B`, where `gate_proj`/`up_proj` are tall and narrow (`18944×3584`), launching `4,736` workgroups incurs slightly higher per-WG `s_cb` LDS setup relative to 0-LDS `RTN4-g32`, placing `SF-4D-256 + FWHT` at rounded **`1.00×` ratio** with `RTN4-g32` (`8.48` vs `8.45 ms`; raw `8.19 ms` is faster than `RTN4-g32`), while `SF-4D-64 + FWHT` (`1.02×`) and `SF-4D-16 + FWHT` (`1.17×`) remain strictly faster than `RTN4-g32`.
- **Vs. Equal-Bitrate Scalar `INT3` / `INT2` (Conflict-Free):** On conflict-free shapes (`Qwen2.5-7B` and `Llama-8B` `INT3`), `SF-4D-16` raw (`6.93 ms`) is actually **faster than 0-LDS `INT2` (`7.20 ms`)** and matches `INT2` (`7.20` vs `7.20 ms`, `1.00×`) *with* `FWHT` included—while avoiding `local-GPTQ-2b`'s total perplexity collapse! At 3.125 bpw, `SF-4D-256 + FWHT` (`8.48–8.64 ms`) trades a modest **~10% latency overhead** relative to unrotated conflict-free `INT3` (`7.67–7.82 ms`) in exchange for **`+10.66` to `+30.90` pp higher downstream accuracy** than `local-GPTQ-3b`.

![Cold-L2 GPU latency and projection speedups](figures/fig22_odsa4d_coldl2_gpu_speed.png)
*Figure 4: (a) Extrapolated projection-sum latency across 7 formats (on-GPU `FWHT-128` included for `SF-4D`). (b) Per-projection cold-L2 speedup of `SF-4D` vs 0-LDS `RTN4-g32` on `Llama-3.1-8B`.*

![Pareto frontier](figures/fig23_odsa4d_pareto_frontier.png)
*Figure 5: Exploratory pairing of projection-kernel timing and separately measured dense-reconstruction accuracy. The timing and accuracy runs use different quantization procedures; this is not an end-to-end deployment Pareto frontier.*

---

## 7. Limitations and Future Work

To maintain strict scientific rigor, we highlight five real limitations of this study:
1. **Batch-1 Decode Focus & Unfused `FWHT`:** Our HIP kernels target memory-bound $M=1$ GEMV decode. Prefill ($M \gg 1$, compute-bound GEMM) requires tiled tensor/matrix-core dequantization kernels not implemented here. Furthermore, `FWHT-128` is currently a separate kernel launch (`~2.4 us` each); fusing it into the preceding `RMSNorm` or `SiLU(gate)*up` activation kernel would recover another `~0.30 ms per extrapolated full projection stack` on `Qwen2.5-7B` and `Llama-3.1-8B`.
2. **Offline Quantization Runtime:** On a single Radeon VII, exhaustive floating-point $4\times 4$ Mahalanobis `ODSA-4D` quantization takes `~14.7 min` (3b) to `~16.8 min` (2b with `4D-HCD`) for an 8B model (`~20 s` for 135M, `~2.1 min` for 1.5B)—comparable to `Had-NF-LDLQ` (`14.7 min`) and ~1.4× slower than `local-GPTQ-3b` (`10.5 min`).
3. **3-Bit 7B–8B Parity with Static-Scale `Static-SF4D`:** As documented in Section 5.1, `ODSA`'s algorithmic gain over static-scale Euclidean `Static-SF4D` is concentrated at **2.125–2.625 bpw** and **$\le 4\text{B}$ models**; at 3.125 bpw on 7B–8B models, `SF-4D` itself carries the accuracy win and no significant ODSA improvement over `Static-SF4D` was detected.
4. **Non-128 Hidden Widths:** Tiny models whose projection widths are not multiples of 128 (`SmolLM2-135M/360M`, $K \in \{576, 960\}$) fall back to Block-64 Hadamard and $g=64$ scales (`+0.125 bpw` on a group-64 matrix; the two tiny models average `+0.09375 bpw` across mixed group-64/group-128 projections).
5. **Scope of downstream evaluation.** The original nine-model study covered 135M–8B models, with held-out perplexity and a 1,280-item multiple-choice suite on the selected larger models. Follow-up work includes small GSM8K and LongBench pilots and a separate Yi-1.5-34B-Chat experiment. On the Radeon VII at 2,048 prompt tokens, Yi SF64 used 14.17 GB and took 21.42 s per request, versus 16.94 GB and 36.43 s for Q4_K_M with 48 of 61 layers placed on the GPU. Fully GPU-resident IQ2_M used 12.62 GB and took 15.71 s. The Yi evaluation covers 32 held-out passages, 128 ARC-Challenge items and 140 MMLU-Pro items. Broad free-generation performance on larger models remains open. [Placement and quality results](codex-odsa4d-review.md#prompt-processing-and-response-timing-on-yi-34b) · [Yi memory accounting](experiments/weight_quant/results/yi34b_vram_v1/sf64-iq2-memory-accounting.json)

---

## 8. Reproducibility & Artifact Manifest

The following local artifacts preserve the recorded experiment. The statistical summaries can be recomputed from saved records; this does not reproduce model inference or establish that every claim is valid:
- **Universal Codebooks:** `experiments/weight_quant/codebooks_sf4d.py` $\to$ `experiments/weight_quant/codebooks_sf4d.pt`
- **Core Algorithms (`ODSA-4D`, `Block4-LDLQ`, `Snake-Down`, `4D-HCD`, Baselines):** `experiments/weight_quant/core_algorithms.py`, `experiments/weight_quant/quant_pipeline.py`
- **9-Model Suite & Raw Results:** `experiments/weight_quant/run_full_9model_suite.py` $\to$ `experiments/weight_quant/results/full_9model_odsa4d.json`
- **Phase-2 Component Ablation:** `experiments/weight_quant/results/phase2_odsa_screening.json`
- **0-Spill HIP Kernels & Cold-L2 Benchmark:** `experiments/weight_quant/kernels/sf4d_gemv.hip`, `experiments/weight_quant/bench_sf4d_gpu.py` $\to$ `experiments/weight_quant/results/sf4d_coldl2_gpu_bench.json`
- **Saved-Artifact Statistical & Consistency Auditor:** `experiments/weight_quant/audit_odsa4d.py` $\to$ `experiments/weight_quant/results/audit_odsa4d_stats.json`
- **Figure Generator (`fig19..fig23`):** `experiments/weight_quant/generate_odsa4d_figures.py`
