# BitSpike-KV broader validation — 2026-11-30

This continuation tests free-running answers with the actual packed v4 kernels. It separates new measurements from the historical short passkey and teacher-forced perplexity results. It does not certify production readiness.

## Continuing campaign — 2026-12-01

The free-generation tables later in this report are completed **v1 Qwen pilots**, not the full research campaign. The [campaign manifest](experiments/benchmark_campaign.json) records the current scope and queue paths. A 36-request Qwen1.5B smoke test completed with native-FP16 parity. The Qwen7B 1K/4K/8K/16K sweep has now completed all 216 primary attempts and 64 diagnostics; the Mistral v3 sweep has also completed 216 primary attempts and 58 eligible diagnostics; the Llama sweep has completed 216 attempts and 42 eligible diagnostics. It includes separate native HF and manual FP16 controls, dense Had4, Skip-V thresholds 3.5/4.5/5.5, and BitSpike fast/balanced/accurate. All methods pay their own prefill and initial packing costs in these new request timings.

The parameter reports now include native HF as a separate baseline alongside manual FP16 and dense Had4: [Qwen](experiments/novel_quant/results/request_qwen7b_context_sweep_v1_tradeoffs_native_v1.json) and [Mistral](experiments/novel_quant/results/request_mistral7b_context_sweep_v3_tradeoffs_native_v1.json). Existing manual-FP16/Had4 comparisons are unchanged. At 1K, BitSpike balanced is slower than native HF on both models (paired speed ratios 0.980× and 0.981×); dense Had4 and Skip-V are slightly faster than native HF but remain slower than manual FP16. Native comparisons above 1K have no successful paired windows and are explicitly excluded. These execution paths have different cache allocation and prefill behavior, so a gain over one control does not imply a gain over the other.

Repeated identical Qwen7B requests show small native-FP16 numerical differences and larger differences for quantized/skipping methods. The current request summary's first-repeat quality value is a representative observation, not proof of deterministic NLL. The [completed repeatability diagnostic](experiments/novel_quant/results/repeatability_qwen7b_v1_summary.json) separates fixed-input attention, replay from a fixed prefill cache, and freshly computed prefill. On its 1K-context, 64-target case, all 12 fixed-input FP16, Had4 and Skip-V attention runs are exact; BitSpike's maximum relative difference is approximately 3.1e-7. Full decode still varies with the prefill cache fixed (mean target-NLL differences of 0.0036–0.0039 for FP16 and 0.0368–0.0388 for BitSpike balanced). Fresh prefill caches also vary, so fresh prefill cannot be the sole cause. The responsible component is not yet established. A separate [controlled determinism diagnostic](experiments/novel_quant/audit_blas_repeatability_v2.py) tested actual projection inputs and the output head. Its first version stopped when direct rocBLAS mode changes failed verification; the [failed artifact](experiments/novel_quant/results/blas_repeatability_qwen7b_v1.json) remains preserved. [PyTorch retrieves the BLAS handle and resets its atomics mode from the deterministic-algorithms flag](https://raw.githubusercontent.com/pytorch/pytorch/v2.9.1/aten/src/ATen/cuda/CublasHandlePool.cpp). The corrected control passed a [small GPU mode-persistence check](experiments/novel_quant/results/blas_mode_control_smoke_v2.json), and the [full-model control study](experiments/novel_quant/results/blas_repeatability_qwen7b_v2_summary.json) has completed. With mode 0 verified throughout the deterministic phase, fixed-cache FP16 target-NLL differences remained 0.0021–0.0030 and BitSpike balanced differences remained 0.0410–0.0429; native HF also varied. All 22 sampled projection/head inputs repeated exactly in isolation. Thus the deterministic-mode intervention did not eliminate the observed full-decode variation. The original settings were restored. The public flag can affect operations beyond BLAS, so this intervention does not isolate BLAS alone. [AMD documents atomics as a possible reproducibility factor](https://rocm.docs.amd.com/projects/rocBLAS/en/latest/conceptual/rocblas-design-notes.html); it has not yet been established as the cause here. Timing repeats do not increase the number of quality examples.

The [completed llama.cpp dispatch audit](experiments/novel_quant/results/llamacpp_dispatch_audit_v1_summary.json) verifies all three BitSpike decode presets execute. Its short microbatch-1 PPL run exercises BitSpike, while the microbatch-128 run entirely falls back to stock attention; the latter is not BitSpike quality evidence. Counts represent layer-query positions including warmup, not unique scored tokens.

The earlier [1K partial snapshot](experiments/novel_quant/results/request_qwen7b_partial_snapshot_v1.json) is preserved for provenance. The completed 1K–16K request sweep and its full coverage accounting are reported below.

Six expanded quality studies are prepared: 128 GSM8K examples and 32 examples per LongBench task, each on Qwen7B, Mistral7B and Llama8B. They use an explicit numerical-answer format, a native HF control, and three Skip-V thresholds. Their 6,912 planned comparisons are **in progress, not completed**, and must be reported separately from v1. The preserved v4 preparations retain v2 tasks/scoring and v3 explicit OOM accounting, with short validation caches bounded to 128 tokens. Execution now uses [v7](experiments/novel_quant/eval_bitspike_quality_v7.py), retaining v5's reservation of each case's prompt plus output budget (minimum 128) for every manual method and correcting native HF generation input placement and inherited decoding processors. Before each GPU smoke, a fresh preparation and [identity gate](experiments/novel_quant/require_quality_task_identity_v3.py) must match the original examples, prompts, output budgets, model/data hashes, kernels and shared manual runtime, allowing only the documented capacity, native-placement and decoding-policy changes. v4 LongBench reserved 16,416–16,512 slots even for short cases; 43/128 Llama cases and 38/128 Mistral cases need at most 4,160 slots. The completed Mistral allocation controls and original Llama FP16 failures motivate this allocation change. CPU capacity and missingness checks pass; The v6 Qwen pilot completed 36 GSM8K attempts and 36 LongBench attempts, including three explicit LongBench OOMs. These pilot results remain separate because native HF inherited a repetition penalty that manual methods did not use. Earlier prepared artifacts remain preserved. These changes follow native-HF 4K OOMs and a Llama allocation estimate of 15.9868 GiB for GPU weights plus the full FP16 cache before scratch, which would prevent the short validation path from completing on this GPU. The bounded validation path passed its Qwen1.5B request GPU smoke and native-FP16 parity gate; full quality studies remain incomplete. All six allocation controls are complete; the Llama 8K FP16 failure-phase audit is complete and locates both reproduced failures in initial cache packing. The completed Llama 1K control below restores manual FP16; the original fixed-capacity Llama sweep had manual-FP16 OOMs at every context. Failed attempts have no quality score, are excluded from successful paired comparisons, and remain visible with their denominators; they are not imputed as wrong answers. The Mistral v1 pilot was stopped at 55/192 records because the prompt elicited literal answer labels even for FP16; original primary scores remain preserved, with a separate format diagnostic.

The first v5 Qwen7B quality invocation stopped in native HF `generate()` after one completed Skip-V tau 5.5 comparison. Its [source and failure evidence](experiments/novel_quant/results/quality_native_device_failure_v1/manifest.json) remain preserved; the partial result is not a completed quality comparison. The installed Transformers preparation step moved forward tensors to `model.device`, which is CPU because the embedding remains there, while RoPE is on GPU. The [v6 recovery](experiments/native_generation_device_recovery_v1.json) temporarily restores prepared generation tensors to the decoder device while preserving HF generation logic, cache identity, model placement, original prompts and budgets. Thirteen CPU checks pass. [Tiny-model GPU regressions](experiments/novel_quant/results/native_generation_device_gpu_v1.json) reproduce the old error on Qwen2, Mistral and Llama and match an all-GPU reference through prefill and three cached decode steps after the fix; these are device-placement tests, not real-model quality evidence. The new 183-job queue preserves all 179 unstarted v16 jobs. Fresh v6 Qwen7B preparation and both 128-task identity gates passed. Both first-four-case invocations finished with exit 0: GSM8K had 36 successes; LongBench had 33 successes and three OOMs. All earlier artifacts remain separate. The scheduler was subsequently retired at a completed-request boundary because native HF inherited Qwen's saved repetition penalty of 1.05 while manual methods use plain argmax. The [policy handoff](experiments/native_decoding_policy_handoff_v1.json) preserves these pilot results. The [v7 policy correction](experiments/native_decoding_policy_recovery_v1.json) uses a temporary fresh generation configuration and explicitly supplies EOS, padding, output budget and greedy decoding. Seventeen CPU tests and [three GPU architecture regressions](experiments/novel_quant/results/native_generation_policy_gpu_v1.json) passed. A [clean Qwen7B diagnostic](experiments/novel_quant/results/native_math_baseline_v1.json) produced exactly the same tokens with direct cached native argmax and corrected mixed-device HF generation on all four fixed GSM8K cases. Both paths answered all four incorrectly; this validates the generation paths without establishing useful task accuracy. The original prompts, cases and budgets are unchanged. The corrected v7 Qwen GSM8K first-four-case run and summary have now completed with exit 0: all 36 comparisons succeeded, all scored zero, and all four native sequences exactly matched the clean-model diagnostic. This small prefix is not an accuracy estimate for the planned 128-case study. The v18 queue retains all 175 unstarted v17 jobs and repeats the initial Qwen phases in fresh v7 artifacts. ODSA quality v2 uses the same corrected native generation policy. The corrected Qwen LongBench first-four-case phase also completed with exit 0: 33 successful executions and three native-HF OOMs. All eight manual methods scored 1.0 on the selected HotpotQA, Qasper and passage-count cases; the selected news-summary scores varied. These single cases do not establish task-wide quality. A [separate paired prompt diagnostic](experiments/math_prompt_diagnostic_plan_v1.json) compares the preserved pilot instruction with the current instruction on the same first four cases for each model. It follows the earlier Qwen pilot's 14/16 result and the current prefix's 0/4 result, which used different samples and therefore cannot isolate a prompt effect. The v19 queue retains all 175 remaining jobs unchanged and adds 24 native diagnostic requests; primary prompts, cases, budgets and scores remain unchanged. The completed [Qwen paired diagnostic](experiments/novel_quant/results/math_prompt_pair_qwen7b_v1.json) scored 4/4 with the pilot instruction versus 0/4 with the current instruction on identical cases, with generated lengths 143–260 versus 4–8 tokens. This is descriptive evidence of prompt sensitivity on four post-hoc diagnostic cases, not a population accuracy estimate. The current-prompt Qwen scores alone are insufficient for assessing useful quantization quality. After the ODSA priority and native-control studies, the original remainder resumed in queue v20. All three paired prompt diagnostics and their summary are now complete; broader reasoning comparisons remain pending.

The [completed three-model prompt report](experiments/novel_quant/results/math_prompt_pair_report_v1.json) contains 24 successful generations with identical questions, gold answers, 512-token budgets, checkpoints and declared greedy policy within each model. The [independent saved-output review](experiments/novel_quant/results/math_prompt_pair_outputs_review_v1.json) verifies task and source hashes, scores, EOS termination, cap flags and comparison with earlier ODSA FP16 outputs. It adds a separate post-hoc final-number diagnostic to expose format failures:

| Model | Current strict | Pilot strict | Current final-number diagnostic | Pilot final-number diagnostic |
|---|---:|---:|---:|---:|
| Qwen7B | 0/4 | 4/4 | 0/4 | 4/4 |
| Mistral7B | 1/4 | 0/4 | 1/4 | 1/4 |
| Llama8B | 3/4 | 0/4 | 3/4 | 3/4 |

The diagnostic accepts only a wholly numeric final hash suffix, a terminal `NUMBER:` line, or a bare numeric final line; it rejects units and arbitrary numbers in prose. It does not replace the strict benchmark metric. Llama's pilot outputs give three correct final numbers without the requested hash marker; Mistral's pilot gives one correct terminal `NUMBER: 800.`. Thus the strict Llama difference is a formatting failure on these cases, not evidence of losing three numerically correct answers. The pilot does not provide a universal prompt remedy. Only Mistral's pilot case 38 reaches the output cap. These are four fixed, post-hoc diagnostic cases per model, with no population accuracy or reasoning-validity claim.

Current-prompt output tokens match earlier ODSA FP16 runs on 4/4 Qwen, 3/4 Mistral and 3/4 Llama cases. Mistral case 38 changes from 512 capped tokens to 167 tokens ending at EOS, with a 14-token shared prefix; both strict scores are zero. Llama case 26 changes tokens after a 76-token prefix, with both outputs 225 tokens and correct. Prompts, checkpoint manifests and declared policy match, but harness/order differ; this is an observed trajectory difference with no isolated cause, not a controlled repeatability experiment. All original outputs remain preserved. The new reviewer passed ten extraction cases, a valid Llama fixture and six rejected evidence mutations.

The [independent BitSpike GSM8K audit](experiments/novel_quant/audit_bitspike_gsm8k_v1.py) now checks terminal worker evidence, unchanged task/checkpoint manifests, source and binary hashes, strict scores, EOS/cap flags and per-case capacity. Its [frozen Qwen v7 review](experiments/novel_quant/results/quality_v7_qwen7b_gsm8k_smoke_review_v1.json) confirms 36 successful attempts, no OOM and zero strict answers across all nine methods on the first four cases. Six [regression tests](experiments/novel_quant/test_audit_bitspike_gsm8k_v1.py), including nine corrupted-evidence subcases, check missing native-pair denominators, null accuracy when no native generation succeeds, and rejection of zero-imputed OOMs. These synthetic OOM checks are software validation, not measured benchmark failures. The full 128-case studies remain pending.

The [independent LongBench audit](experiments/novel_quant/audit_bitspike_longbench_v1.py) also passed on the [frozen Qwen v7 first-four-case results](experiments/novel_quant/results/quality_v7_qwen7b_longbench_smoke_review_v1.json): 33 successful generations and three native-HF OOMs across 36 attempts. It recomputes scores with hash-pinned upstream metric functions and ROUGE 1.0.1, verifies EOS and capacity accounting, and reports each task separately. Only MultiNews has successful native pairs; the other three selected tasks have null native means and zero paired-native denominators. All eight manual methods score 1.0 on those three individual cases. Six [regression tests](experiments/novel_quant/test_audit_bitspike_longbench_v1.py) passed. This validates saved evidence and missingness accounting, without establishing task-wide quality from one case per task.

The **Mistral v7 GSM8K first-four-case run is complete**: all 36 attempts and the queue summary exited successfully, with no OOMs. The [independent frozen review](experiments/novel_quant/results/quality_v7_mistral7b_gsm8k_smoke_review_v1.json) and [control comparison](experiments/novel_quant/results/quality_v7_mistral7b_gsm8k_control_comparison_v1.json) verify the following counts:

| Method | Strict correct / successful | Post-hoc hash-delimiter numeric correct | Output-budget hits |
|---|---:|---:|---:|
| Native HF | 1/4 | 1/4 | 0 |
| Manual FP16 | 1/4 | 1/4 | 1 |
| Dense Had4 | 0/4 | 1/4 | 0 |
| Skip-V tau 3.5 | 0/4 | 1/4 | 0 |
| Skip-V tau 4.5 | 0/4 | 1/4 | 0 |
| Skip-V tau 5.5 | 0/4 | 1/4 | 0 |
| BitSpike fast | 0/4 | 0/4 | 0 |
| BitSpike balanced | 1/4 | 1/4 | 1 |
| BitSpike accurate | 1/4 | 1/4 | 0 |

On case 26, Had4 and all three Skip-V thresholds produce the correct final number 243 with five or six hash marks, which fail the original strict parser. The separate post-hoc column tolerates extra hash marks; it is not a replacement metric. Fast BitSpike gives 243.50 on that case. Manual FP16 reaches the 512-token cap on case 38; balanced BitSpike reaches it on case 47. All other successful outputs end at EOS. All four native token sequences exactly match the earlier current-prompt diagnostic. Manual FP16 matches native on three cases; case 38 diverges after a 14-token prefix, with 512 capped manual tokens versus 167 native tokens ending at EOS, both scoring zero. This observed path difference does not isolate its cause. Four questions cannot establish accuracy rankings or equivalence, and differing generated lengths and timing scopes preclude speed claims from this quality run. The original 128-question study remains queued. Mistral LongBench preparation and identity checks passed; its completed first-four-case results follow below.

The **Mistral v7 LongBench first-four-case run and summary are complete**, with 31 successful generations and five OOMs across 36 attempts. The [independent frozen audit](experiments/novel_quant/results/quality_v7_mistral7b_longbench_smoke_review_v1.json) reproduces upstream metrics and verifies original tasks, EOS termination, per-case capacity and unavailable outcomes. Each table cell below represents one case, not a task-wide estimate:

| Method | HotpotQA F1 | Qasper F1 | MultiNews ROUGE-L | Passage-count score |
|---|---:|---:|---:|---:|
| Native HF | OOM | OOM | 0.172131 | OOM |
| Manual FP16 | OOM | 1.0 | 0.135021 | OOM |
| Dense Had4 | 1.0 | 1.0 | 0.155102 | 0.0 |
| Skip-V tau 3.5 | 1.0 | 1.0 | 0.177215 | 0.0 |
| Skip-V tau 4.5 | 1.0 | 1.0 | 0.157480 | 0.0 |
| Skip-V tau 5.5 | 1.0 | 1.0 | 0.121457 | 0.0 |
| BitSpike fast | 1.0 | 1.0 | 0.146119 | 0.0 |
| BitSpike balanced | 1.0 | 1.0 | 0.119048 | 0.0 |
| BitSpike accurate | 1.0 | 1.0 | 0.142857 | 0.0 |

Prompt lengths/output budgets are HotpotQA 16,383/32, Qasper 3,641/128, MultiNews 715/512 and passage count 16,384/32. Native HF OOMs on the three non-summary cases; manual FP16 OOMs on the two 16K cases. All seven compressed-cache methods fit all four cases. Every successful output ends at EOS; none reaches its output cap. Compressed methods emit seven tokens for HotpotQA, two for Qasper and three for passage counting. On passage count, the gold answer is 2: Skip-V tau 3.5 and balanced BitSpike output 1; the other compressed methods output 3. The original protocol truncates HotpotQA from 18,948 to 16,383 prompt tokens and passage count from 32,001 to 16,384. With that input truncation and both FP16 controls unavailable on passage counting, these failures cannot be attributed to quantization.

The [frozen summary and control comparison](experiments/novel_quant/results/quality_v7_mistral7b_longbench_control_comparison_v1.json) also preserve a generation difference: manual FP16's 338-token news summary exactly matches the earlier ODSA FP16 execution, while the current native HF summary has 417 tokens and diverges after eight tokens. Model/task manifests and declared greedy policy match, but harness/order differ; the cause is not isolated. All nine news scores remain reported, with no ranking generalized from a single case and no speed claim across unequal generated lengths. The planned 32 cases per LongBench task remain queued; Llama's first-four-case GSM8K run has subsequently completed; its results follow below.

The **Llama v7 GSM8K first-four-case run and summary are complete**, with all 36 generations successful and no OOMs. The [independent frozen audit](experiments/novel_quant/results/quality_v7_llama8b_gsm8k_smoke_review_v1.json) and [summary/control comparison](experiments/novel_quant/results/quality_v7_llama8b_gsm8k_control_comparison_v1.json) verify:

| Method | Strict correct / successful |
|---|---:|
| Native HF | 3/4 |
| Manual FP16 | 3/4 |
| Dense Had4 | 3/4 |
| Skip-V tau 3.5 | 3/4 |
| Skip-V tau 4.5 | 2/4 |
| Skip-V tau 5.5 | 2/4 |
| BitSpike fast | 2/4 |
| BitSpike balanced | 3/4 |
| BitSpike accurate | 3/4 |

All outputs end at EOS; none reaches the 512-token cap. Extra-hash tolerance changes none of these scores. Every method misses case 7, and every method answers cases 38 and 47 correctly. On case 26, Skip-V tau 4.5/5.5 and fast BitSpike give 242.50/242.5 instead of 243; the other six methods give 243. Thus this particular difference is numerical answer accuracy, not delimiter formatting. Four questions do not establish a population ranking or quality equivalence.

The native sequences exactly match the earlier ODSA FP16 run on all four cases, and match manual FP16 and the paired current-prompt diagnostic on three cases. On case 26, the latter two differ from native after 76 tokens, while both outputs remain 225 tokens and give the correct answer. Model/task manifests and declared greedy policy match; the harness/order difference has no isolated causal explanation. All trajectories are preserved, and unequal free-generation workloads are not used for speed claims. Llama LongBench preparation and task identity checks passed; its completed first-four-case results follow below. The full 128-question GSM8K study remains queued.

The **Llama v7 LongBench first-four-case run and summary are complete**: 17 successful generations and 19 OOMs across 36 attempts. The [independent frozen audit](experiments/novel_quant/results/quality_v7_llama8b_longbench_smoke_review_v1.json) verifies upstream scores and explicit missingness. All nine methods OOM on HotpotQA (16,329 prompt tokens, 32-token budget) and passage count (16,384/32), so those cases provide no quality comparison. Qasper (3,288/128) succeeds for all eight manual methods, each scoring F1 1.0 with three output tokens; native HF OOMs. All nine methods succeed on MultiNews (632/512):

| Method | MultiNews ROUGE-L | Output tokens |
|---|---:|---:|
| Native HF | 0.138686 | 417 |
| Manual FP16 | 0.138686 | 417 |
| Dense Had4 | 0.113879 | 389 |
| Skip-V tau 3.5 | 0.145833 | 436 |
| Skip-V tau 4.5 | 0.145215 | 446 |
| Skip-V tau 5.5 | 0.167939 | 368 |
| BitSpike fast | 0.154982 | 393 |
| BitSpike balanced | 0.132841 | 367 |
| BitSpike accurate | 0.167273 | 386 |

Every successful output ends at EOS, with no output-budget hits. The [frozen summary and control comparison](experiments/novel_quant/results/quality_v7_llama8b_longbench_control_comparison_v1.json) confirms that native HF and manual FP16 both reproduce the earlier ODSA FP16 news-summary tokens exactly. These are one-case task results with unequal availability; they establish neither broad accuracy rankings nor equivalence, and free-generation lengths are not matched workloads for speed comparisons. The full 32-case-per-task study remains queued.

All six BitSpike v7 initial quality checks are now complete and independently reviewed in the [cross-model checkpoint](experiments/novel_quant/results/bitspike_quality_v7_smoke_cross_model_review_v1.json):

| Model | GSM8K successes / OOMs | LongBench successes / OOMs |
|---|---:|---:|
| Qwen7B | 36 / 0 | 33 / 3 |
| Mistral7B | 36 / 0 | 31 / 5 |
| Llama8B | 36 / 0 | 17 / 19 |

This checkpoint covers 216 method attempts: 189 successes and 27 OOMs. It reuses eight dataset cases across three models and nine methods, rather than providing 216 independent examples. It is a frozen initial-checkpoint summary, not current full-study progress. The full campaign still requires 6,912 planned quality comparisons; Qwen's 128-question, nine-method GSM8K run has subsequently completed by resuming the existing 36 attempts; its full results follow below, and the other full studies remain queued. No primary prompts, sample sets, budgets or scores were changed.

The **full Qwen7B v7 GSM8K study is complete**: 128 fixed questions across nine methods, 1,152 successful attempts and no OOMs. The worker and summary both exited 0. The [independent full-study audit](experiments/novel_quant/results/quality_v7_qwen7b_gsm8k_full_review_v1.json) verifies all case-method pairs, original task and checkpoint manifests, strict scores, EOS flags and capacities. The [statistics review](experiments/novel_quant/results/quality_v7_qwen7b_gsm8k_full_statistics_review_v1.json) verifies all 32 paired comparisons and their 5,000-draw, seed-20261201 case bootstrap, and confirms the original 36 smoke records are unchanged:

| Method | Strict correct / 128 | Strict % | Delta vs native, pp [paired 95% interval] | Post-hoc final-number correct / 128 |
|---|---:|---:|---:|---:|
| Native HF | 21/128 | 16.41 | reference | 25/128 |
| Manual FP16 | 21/128 | 16.41 | +0.00 [+0.00, +0.00] | 24/128 |
| Dense Had4 | 19/128 | 14.84 | -1.56 [-7.81, +4.69] | 25/128 |
| Skip-V tau 3.5 | 23/128 | 17.97 | +1.56 [-3.91, +7.03] | 27/128 |
| Skip-V tau 4.5 | 21/128 | 16.41 | +0.00 [-5.47, +6.25] | 26/128 |
| Skip-V tau 5.5 | 19/128 | 14.84 | -1.56 [-7.03, +3.91] | 22/128 |
| BitSpike fast | 20/128 | 15.62 | -0.78 [-5.47, +3.91] | 23/128 |
| BitSpike balanced | 19/128 | 14.84 | -1.56 [-5.47, +2.34] | 23/128 |
| BitSpike accurate | 18/128 | 14.06 | -2.34 [-7.03, +2.34] | 20/128 |

The intervals are exploratory, conditional on these 128 sampled questions and uncorrected for multiple comparisons. All compressed-method intervals against native include zero; this does not establish equivalence, a reliable ranking, or an accuracy-preserving speedup. The native baseline is only 21/128 (16.41%), and every method's median output length is five tokens despite a step-by-step instruction. The earlier paired prompt diagnostic remains evidence that protocol wording matters. Format-invalid outputs range from 33/128 to 44/128 across methods. All generations end at EOS with no budget hits; output lengths range from three to 299 tokens across methods.

The separate post-hoc final-number rule accepts only an entirely numeric final hash suffix, a terminal `NUMBER:` line, or a bare numeric last line; it rejects arbitrary prose numbers. It improves the diagnostic counts modestly but does not replace primary strict scores or establish valid reasoning. Native and manual FP16 have identical strict correctness on all 128 questions but identical output tokens on only 125. On case 411, native emits an unmarked correct final 1110 after 180 tokens while manual emits the wrong 680 in six tokens; both strict scores are zero. Cases 417 and 536 also have different wrong outputs. Thus the zero-width strict-score interval for these controls is not a general generation-equivalence result. The differences have no isolated cause.

The full [snapshot](experiments/novel_quant/results/quality_v7_qwen7b_gsm8k_full_snapshot_v1.json) and summary are preserved separately from the initial checkpoint. Four corruption checks rejected altered bootstrap bounds, paired denominators, independently audited scores and smoke tokens. This completes one of six full BitSpike quality studies; the other five remain queued. Counting this full study plus the five other completed initial checks gives 1,332 distinct audited method attempts, without double-counting Qwen's initial 36. The broader ODSA parameter and scaling work remains in progress; the queue has started Qwen SF16 calibration/export with 32 training sequences of 512 tokens.

The [complete-sweep repeat-variation report](experiments/novel_quant/results/request_qwen7b_context_sweep_v1_variation.json) quantifies this on the 1K–16K slices. Across eight cases and three repeat pairs per case, median within-case target-NLL absolute differences are 0.0028 for manual FP16, 0.0491 for dense Had4, 0.0565 for Skip-V tau 4.5, and 0.0598 for BitSpike balanced (natural-log units). The largest repeated-run argmax disagreement is 1/64 targets for manual FP16, 5/64 for dense Had4, Skip-V and BitSpike balanced, and 9/64 for BitSpike fast. These comparisons use identical inputs; they measure numerical variation, not accuracy differences from a reference. The report preserves each case and all repeat pairs, and provides observed cross-method NLL ranges without labeling them confidence intervals. The source of this variation remains under investigation.

### Native-engine compatibility and smoke validation

Native-engine coverage is tracked separately. The [compatibility audit](experiments/novel_quant/results/native_engine_compatibility_v1.json) found that the cached Qwen3.8-27B GGUF uses `d=256, G=6`, which the compiled BitSpike dispatch guard rejects. Its historical enabled-flag timings do not establish a BitSpike gain. The completed runtime check below confirms fallback. The second full native study now uses Ministral-3-8B-Q8_0 (`d=128, G=4`), after a completed 20-job dispatch smoke test; Qwen2.5-Coder-14B-Q5_K_M remains the other native model. The [Qwen14B native smoke test](experiments/novel_quant/results/llamacpp_native_requests_smoke_v1_summary.json) completed 20/20 jobs with full layer offload: ten separate dispatch diagnostics and ten primary timings, covering combined requests and decode-only scopes. All three presets executed BitSpike (384 layer-query positions per diagnostic); stock controls executed zero BitSpike calls. At context 512 and eight output tokens, all BitSpike presets were slower than the FP16-KV control in these single-sample timings. This establishes dispatch and harness viability, not a general performance ranking. The Qwen14B timing matrix and linked prose-PPL study are complete below; both [native studies](experiments/native_engine_studies_v4.json) now have completed timing and prose-PPL evidence.

#### Completed Qwen27B runtime compatibility check

The [runtime audit](experiments/novel_quant/results/llamacpp_qwen27b_compatibility_audit_v1.json) closes the cached Qwen3.8-27B check at context 512 with eight outputs. All 20 planned records are accounted for: eight successful stock records (four primary timings and four diagnostics), six BitSpike-enabled diagnostics that fall back, and six corresponding BitSpike primary timings marked unavailable without execution. Thus 14 native processes actually ran, each exiting 0 with 66/66 layers offloaded. Every enabled diagnostic records 192 unsupported calls covering 8,320 layer-query positions and zero BitSpike calls; these counts include prefill and decode, not unique scored tokens. The four stock diagnostics record the same positions with BitSpike disabled.

The [38-file archive](experiments/novel_quant/results/llamacpp_qwen27b_compatibility_archive_v1/complete_manifest.json) preserves 4,842,097 bytes of raw logs and source/build evidence. Every hash, recorded timing, dispatch count, offload result and skipped-primary association was independently checked. The driver and summary each exited 0. Completion here establishes compatibility behavior, not a valid BitSpike performance or quality result; the six primary timings were deliberately not run after failed activation gates. This runtime evidence confirms the `d=256, G=6` source-guard finding and does not rehabilitate historical enabled-flag speed claims.

### Native Qwen14B: completed timing and prose-PPL studies

The Qwen2.5-Coder-14B-Q5_K_M study has completed **240/240 timing and dispatch jobs**: 180 primary samples and 60 separate diagnostics, spanning contexts 512/4096, output lengths 64/256/512, combined/decode-only scopes, five variants and three fresh-process timing repetitions. The five separate, timing-linked prose-PPL retries have also completed. Together these provide 245 validated timing, diagnostic and quality observations; one earlier PPL attempt remains rejected and preserved. The [archived timing snapshot](experiments/novel_quant/results/llamacpp_native_qwen14b_archive_v1/timing_snapshot.json) retains the full plan and explicitly reports partial timing scope. Its [archive manifest](experiments/novel_quant/results/llamacpp_native_qwen14b_archive_v1/timing_manifest.json) verifies 490 files (79,661,742 bytes), preserving raw logs, the prose input, build manifest and source identities in the workspace. The exact source capture is unchanged; only log paths and snapshot metadata are relocated. Model and executable files are identified by hashes but are not copied.

![Native Qwen14B request and decode timing comparisons](figures/fig33_native_qwen14b_request_timings_v1.png)

The [figure data](experiments/novel_quant/results/llamacpp_native_qwen14b_timing_report_v1.json) and [4K context audit](experiments/novel_quant/results/llamacpp_native_qwen14b_c4096_report_v1.json) verify raw-log hashes, raw-versus-stored timings and dispatch, and full offload of all 49 layers. Every BitSpike diagnostic executes the native kernel; stock controls execute zero BitSpike calls. Primary timing processes disable audit counters. All 60 timing medians/ranges and 120 paired baseline comparisons were independently recomputed from archived native samples. The figure preserves observed three-pair ranges, including outliers; these are not confidence intervals.

| Context | Output tokens | FP16 combined (s) | Q4_0 combined (s) | BitSpike balanced combined (s) | FP16 decode (s) | Q4_0 decode (s) | BitSpike balanced decode (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | 64 | 2.7098 | 2.7529 | 2.8432 | 1.4771 | 1.5058 | 1.5875 |
| 512 | 256 | 7.1824 | 7.2645 | 7.6228 | 5.9191 | 5.9997 | 6.3745 |
| 512 | 512 | 13.1483 | 13.3269 | 14.0608 | 11.9309 | 12.0990 | 12.8365 |
| 4096 | 64 | 11.7462 | 11.6214 | 11.6433 | 1.8830 | 1.6516 | 1.7260 |
| 4096 | 256 | 17.3949 | 16.5378 | 16.7470 | 7.5167 | 6.5843 | 6.8747 |
| 4096 | 512 | 25.4171 | 23.1090 | 23.6225 | 15.5038 | 13.1622 | 13.6431 |

These are median engine times. Model loading is excluded, and decode-only timing also excludes depth prefill. At context 512, all BitSpike presets are slower than native FP16 and Q4_0. At 4K, all three presets are faster than FP16, but their median paired speedups versus Q4_0 remain below one in every case. Balanced BitSpike's paired FP16 speedups at 64/256/512 outputs are **1.009/1.039/1.076× combined** and **1.094/1.093/1.138× decode only**. Q4_0 reaches **1.011/1.052/1.098× combined** and **1.137/1.142/1.179× decode only**. Every observed BitSpike/FP16 paired range is below one at 512 and above one at 4K. These are three observations per cell, not a statistical or general-hardware guarantee. Skip-V is not implemented in this native backend; its three thresholds are covered by the separate Python studies.

The named-buffer inventories ([512 context](experiments/novel_quant/results/llamacpp_native_qwen14b_c512_buffers_v1.json), [4K context](experiments/novel_quant/results/llamacpp_native_qwen14b_c4096_buffers_v1.json)) independently check all 240 stderr logs. FP16 and every BitSpike preset retain identical base KV sizes: 144/192 MiB at context 512 and 816/864 MiB at 4K, for outputs 64-or-256/512 respectively. Q4_0 logs 40.5/54 MiB and 229.5/243 MiB, plus a separate 3.75 MiB rotation buffer. BitSpike additionally allocates private packed shadow buffers outside these named entries. The GPU model buffer is 9,505.88 MiB, with a separate 510.47 MiB CPU-mapped host model buffer. Logged sizes retain two-decimal precision and exclude private workspace, driver and allocator overhead; they are not peak measurements or complete allocation totals. No native BitSpike cache-memory saving is established.

Timing uses synthetic tokens and fresh processes without warmup, with HIP graphs disabled. It does not establish warmed serving throughput, multi-request cache-lifecycle correctness or answer quality. Separate prose-PPL jobs use microbatch 1 throughout to exercise the decode path, whereas the timing jobs use microbatch 128 for stock prefill. Their PPL is therefore a separate decode-path diagnostic, not the exact stock-prefilled timing workload or an accuracy-matched speed frontier. It processes 8,192 tokens and scores 4,094 targets; engine PPL is printed to four decimals, and its standard error is not a paired confidence interval over methods or new prompts. The PPL study is complete below; the second native model remains a separate ongoing study. Historical 8K/16K native measurements are not revalidated by this 512/4K study.

The [logging-recovery record](experiments/native_ppl_logging_recovery_v1.json) preserves the original FP16 PPL rejection: the engine exited 0, but default logging omitted the full-offload line required by the audit. Its [rejected source and raw logs](experiments/novel_quant/results/llamacpp_native_qwen14b_archive_v1/rejected_ppl_f16_v1_manifest.json) remain archived and are not accepted as a validated quality baseline. [Runner v3](experiments/novel_quant/bench_llamacpp_bitspike_requests_v3.py) adds explicit verbosity 5 only to PPL commands; all timing definitions are unchanged. The five-job retry validates model, prose, build, binaries and shared sources against the 240 archived timing records. All five retries and the terminal report have completed and passed independent raw-log, 49/49 offload, dispatch, scoring-scope and timing-parent identity checks. [Queue v15](experiments/research_continuation_queue_v15.json) completed the Qwen quality recovery, then stopped at the Ministral metadata-decoding failure below. [Queue v16](experiments/research_continuation_queue_v16.json) preserves every unstarted original job and runs the corrected Ministral study.

#### Completed native prose-PPL comparison

The [archived quality study](experiments/novel_quant/results/llamacpp_native_qwen14b_ppl_archive_v3/complete_snapshot.json) and [raw-log-validated report](experiments/novel_quant/results/llamacpp_native_qwen14b_ppl_archived_report_v3.json) complete all five variants, with engine and report exits 0. The [archive manifest](experiments/novel_quant/results/llamacpp_native_qwen14b_ppl_archive_v3/complete_manifest.json) preserves 23 files. Model, prose, build, binaries and shared-source identities match the 240-record timing study. All five PPL runs offload 49/49 layers and score 4,094 target positions from two 4K chunks (8,192 processed tokens). The Q5_K_M model weights are identical across variants; FP16 here describes KV storage, not model-weight precision.

| KV method | PPL | PPL change vs FP16 KV | Mean NLL change from rounded PPL |
|---|---:|---:|---:|
| Native FP16 KV | 8.9638 | +0.000% | +0.000000 |
| Native Q4_0 KV | 8.9879 | +0.269% | +0.002685 |
| BitSpike fast | 9.0086 | +0.500% | +0.004985 |
| BitSpike balanced | 9.0217 | +0.646% | +0.006439 |
| BitSpike accurate | 8.9909 | +0.302% | +0.003019 |

All three BitSpike presets execute 393,216 layer-query positions (48 layers × 8,192 processed positions), with zero unsupported, below-minimum or stock-prefill outcomes. The two stock controls execute zero BitSpike calls. This is 100% of counted layer-query positions in this PPL workload, not a fraction of unique scored tokens. All five PPL values, dispatch totals and ten baseline comparisons were independently checked against archived raw logs.

Q4_0 has lower observed PPL than all three BitSpike presets on this sample and faster median timings in every tested case. BitSpike accurate is closest to Q4_0 by PPL, but its approximately 0.033% higher point estimate does not establish equivalence. Fast has lower observed PPL than balanced here, so the preset labels do not establish an accuracy ordering. There is one usable PPL run per variant on one prose sample. The engine's standard errors remain in the raw report; they are not paired confidence intervals or uncertainty across new prompts. Derived NLL changes use PPL printed to four decimals. This microbatch-1 decode-path test differs from the stock-prefilled timing workload and establishes neither an accuracy-matched speed frontier nor downstream answer accuracy.

The earlier [512-context snapshot](experiments/novel_quant/results/llamacpp_native_qwen14b_c512_snapshot_v1.json) and [report](experiments/novel_quant/results/llamacpp_native_qwen14b_c512_report_v1.json) remain preserved. The complete timing matrix and linked quality report supersede their partial coverage; the original rejected combined-run artifact remains preserved.

### Native Ministral8B: completed timing and prose-PPL studies

The [fresh smoke retry](experiments/novel_quant/results/llamacpp_native_requests_ministral8b_smoke_v2.json) completes 20/20 jobs and passes its [completion gate](experiments/novel_quant/results/llamacpp_native_requests_ministral8b_smoke_v2_summary.json): ten primary timings and ten separate diagnostics at context 512 with eight output tokens. All 35 layers are offloaded. Each of the six BitSpike diagnostics executes 272 native calls (34 attention layers × eight decode positions); stock controls execute zero. All raw hashes, structured timing values, offload counts and decoding metadata were independently checked. The [portable smoke archive](experiments/novel_quant/results/llamacpp_native_ministral8b_smoke_archive_v2/complete_manifest.json) preserves 50 files; all hashes and all 20 relocated records match the original evidence. This establishes dispatch and harness viability, not a repeated performance ranking. The full 245-job study has completed with [runner v4](experiments/novel_quant/bench_llamacpp_bitspike_requests_v4.py).

The [original smoke failure](experiments/novel_quant/results/llamacpp_ministral8b_smoke_rejected_v1/manifest.json) is preserved: verbose tokenizer metadata was truncated mid-UTF8 character, causing the wrapper to fail before recording the native return code. It supplies no accepted timing record. The [encoding recovery](experiments/native_log_encoding_recovery_v1.json) keeps raw bytes/hashes, records replacement decoding only for malformed metadata, and requires strict UTF8 for structured stdout and machine-record lines. Four regression checks cover the real failure, corrupted audit data, metadata mismatches and legacy Qwen logs. All 245 native job definitions and all completed Qwen reports remain unchanged. The smoke is rerun in a fresh directory; the [191-job v16 queue](experiments/research_continuation_queue_v16.json) preserves every unstarted benchmark job.

#### Completed two-context timing matrix

The [archived timing snapshot](experiments/novel_quant/results/llamacpp_native_ministral8b_archive_v1/timing_snapshot.json) completes **240/240 jobs**: 180 primary timings and 60 separate diagnostics across contexts 512/4096, output lengths 64/256/512, five KV methods, two timing scopes and three fresh-process timing repetitions. Its [manifest](experiments/novel_quant/results/llamacpp_native_ministral8b_archive_v1/timing_manifest.json) preserves 491 files (83,784,385 bytes), including raw logs, prose and source/build evidence; model and binaries are identified by hashes, not copied. All archive hashes and all 240 relocated records were independently checked against the exact source capture.

![Native Ministral8B request and decode timings](figures/fig34_native_ministral8b_request_timings_v1.png)

The [figure data](experiments/novel_quant/results/llamacpp_native_ministral8b_timing_report_v1.json) and context audits ([512](experiments/novel_quant/results/llamacpp_native_ministral8b_c512_archived_report_v1.json), [4096](experiments/novel_quant/results/llamacpp_native_ministral8b_c4096_report_v1.json)) validate 35/35 layer offload for every process. Each BitSpike diagnostic executes exactly 34 attention layers times its output length, with no unsupported fallback; stock controls execute zero BitSpike calls. Primary timing counters are disabled. All 60 timing medians/ranges, 120 paired comparisons and 240 named-buffer inventories were independently recomputed from raw logs. Figure 34 displays 48 method points with all observed three-pair ranges and was visually checked.

| Context | Output tokens | FP16 combined (s) | Q4_0 combined (s) | BitSpike balanced combined (s) | FP16 decode (s) | Q4_0 decode (s) | BitSpike balanced decode (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 64 | 1.6045 | 1.6931 | 1.7213 | 0.9638 | 1.0200 | 1.0670 |
| 512 | 256 | 4.5017 | 4.7742 | 4.9429 | 3.9401 | 4.0984 | 4.2862 |
| 512 | 512 | 8.3986 | 8.8470 | 9.2257 | 7.7676 | 8.2656 | 8.5442 |
| 4096 | 64 | 5.8989 | 6.0880 | 6.0772 | 1.0139 | 1.1206 | 1.1469 |
| 4096 | 256 | 8.9629 | 9.4515 | 9.4352 | 4.0721 | 4.4525 | 4.5151 |
| 4096 | 512 | 13.0364 | 13.9246 | 13.9281 | 8.1137 | 8.9922 | 8.9712 |

FP16 KV is faster than Q4_0 and all three BitSpike presets in all 12 context/output/scope cells; every observed paired ratio versus FP16 is below one. At context 512, every BitSpike/Q4_0 paired ratio is also below one. At 4K, fast BitSpike's combined-request median paired ratios versus Q4_0 are 1.0051/1.0067/1.0050 for 64/256/512 outputs, with all three observed ratios above one in each cell. Balanced is slightly faster than Q4_0 at 64/256 combined outputs and approximately tied at 512. Decode-only comparisons are less favorable: fast's Q4_0 ratios are 0.9957/1.0014/1.0089, with both longer-output ranges crossing one; balanced's 512-output range also crosses one. Accurate's median Q4_0 ratio is below one in every tested cell. These small differences and three-pair ranges are descriptive, not confidence intervals or a general performance guarantee.

The named-buffer inventories ([512](experiments/novel_quant/results/llamacpp_native_ministral8b_c512_archived_buffers_v1.json), [4096](experiments/novel_quant/results/llamacpp_native_ministral8b_c4096_buffers_v1.json)) show identical base KV for FP16 and all BitSpike presets: 102/136 MiB at context 512 and 578/612 MiB at 4K, for 64-or-256/512 outputs respectively. Q4_0 logs 28.69/38.25 MiB at 512 and 162.56/172.12 MiB at 4K, plus a separate 2.66 MiB rotation buffer. GPU model storage is 8,059.08 MiB, with a separate 544 MiB CPU-mapped host model buffer. BitSpike additionally retains private packed shadow storage outside these entries. Logged sizes are rounded to two decimals and exclude private workspace, driver and allocator overhead; they are neither complete totals nor peak memory. No native BitSpike memory saving is established.

All variants use identical Q8_0 model weights. Timings use synthetic tokens in fresh processes without warmup, with HIP graphs disabled. Combined timing includes prefill and decode; decode-only excludes depth prefill, and both exclude model loading. The five separate microbatch-1 prose-PPL jobs have completed below. Their distinct workload does not establish quality equivalence or an accuracy-matched frontier for the timing matrix. It does not establish warmed serving, multi-request cache reuse or downstream answer accuracy. Skip-V is not implemented in this native backend; its comparisons remain in the Python studies. Qwen14B's 4K FP16-relative gain does not reproduce on Ministral in this matrix. The models have different weights, widths, layer counts and head grouping; these measurements do not isolate the cause of that difference.

The earlier [512-only source capture](experiments/novel_quant/results/llamacpp_native_ministral8b_c512_capture_v1.json) and [partial report](experiments/novel_quant/results/llamacpp_native_ministral8b_c512_report_v1.json) remain preserved; the full timing matrix supersedes their partial coverage. The separate quality report is complete below.

#### Completed native prose-PPL comparison

The [complete archived study](experiments/novel_quant/results/llamacpp_native_ministral8b_archive_v1/complete_snapshot.json) and [validated quality report](experiments/novel_quant/results/llamacpp_native_ministral8b_ppl_archived_report_v1.json) complete all **245/245 planned jobs**. The driver, summary and quality reporter each exited 0. The [complete archive manifest](experiments/novel_quant/results/llamacpp_native_ministral8b_archive_v1/complete_manifest.json) verifies 501 files (85,793,249 bytes), reusing the unchanged 240 timing records and adding ten quality logs. Every relocated row matches the source capture; model/prose/build identities and all job definitions remain unchanged.

All five PPL runs offload 35/35 layers and score 4,094 targets from two 4K chunks (8,192 processed tokens). Each BitSpike preset executes 278,528 layer-query positions (34 attention layers × 8,192), with zero disabled, unsupported, below-minimum or stock-prefill positions. Both stock controls execute zero BitSpike calls. Raw logs also confirm Q4_0 KV storage for that control and retained FP16 KV for the other variants. All five PPL values, ten baseline comparisons, raw hashes, scoring scope and dispatch counts were independently checked.

| KV method | PPL | PPL change vs FP16 KV | Mean NLL change from rounded PPL |
|---|---:|---:|---:|
| Native FP16 KV | 8.1369 | +0.000% | +0.000000 |
| Native Q4_0 KV | 8.1621 | +0.310% | +0.003092 |
| BitSpike fast | 8.3192 | +2.240% | +0.022157 |
| BitSpike balanced | 8.2231 | +1.059% | +0.010538 |
| BitSpike accurate | 8.2024 | +0.805% | +0.008018 |

Every BitSpike preset has higher observed PPL than both controls on this sample. Accurate's PPL is approximately 0.494% above Q4_0; fast's is approximately 1.925% above Q4_0 alongside its small 4K combined-request timing gains over Q4_0. Against FP16 KV, every BitSpike preset has both slower timing observations and higher prose PPL in this study. These point estimates do not establish statistical significance, equivalence or a general accuracy-speed frontier. This is one usable PPL run per variant on one prose sample. Engine standard errors are not paired confidence intervals or uncertainty over new prompts. Derived NLL changes use four-decimal PPL, and microbatch-1 decode-path quality differs from the stock-prefilled timing workload. Absolute PPL across these two model/tokenizer pairs is not a direct model-quality comparison. Expanded downstream answer-quality testing remains separate and pending.

### Completed Qwen7B request sweep: 1K–16K

The [completed raw sweep](experiments/novel_quant/results/request_qwen7b_context_sweep_v1.json), [validated summary](experiments/novel_quant/results/request_qwen7b_context_sweep_v1_summary.json) and [scaling report](experiments/novel_quant/results/request_qwen7b_context_sweep_v1_scaling.json) cover four contexts, nine methods, two held-out windows and three timing repeats: 216/216 primary attempts, with 198 successes and 18 native-HF OOMs. All 64 separate manual-method diagnostics also completed. Each cell below summarizes six attempts with 64 replay targets. Windows overlap across context settings, and timing repeats are not additional quality tasks. Native/manual FP16 NLL parity passed on the two available 1K cases; OOMs prevent that check at longer contexts. Earlier partial snapshots remain preserved.

| Prompt tokens | Manual FP16 | Dense Had4 | Skip-V tau 4.5 | BitSpike balanced | Native HF |
|---|---:|---:|---:|---:|---:|
| 1,024 | 11.0255 s | 11.3055 s | 11.3405 s | 11.6826 s | 11.4513 s |
| 4,096 | 16.0576 s | 16.3716 s | 16.4106 s | 16.7217 s | 6/6 OOM |
| 8,192 | 24.0896 s | 24.4532 s | 24.4642 s | 24.7698 s | 6/6 OOM |
| 16,384 | 46.1506 s | 46.5839 s | 46.6099 s | 46.8743 s | 6/6 OOM |

These are median whole-request times. Neither Skip-V nor BitSpike beats manual FP16 or dense Had4 at any of the four contexts in this harness. Native HF OOMs are missing measurements, not zero latency or evidence of native-quality parity at those lengths.

The manual caches all reserve 16,448 tokens: FP16 uses 899.6 MiB, dense Had4 and Skip-V 232.0 MiB, and BitSpike balanced 235.5 MiB. BitSpike's extra metadata makes its allocated cache slightly larger than dense Had4's. Cache reduction does not translate directly into peak whole-model memory reduction: maximum allocated GPU memory at 8K is 14.1697 GiB for manual FP16 versus 14.0301 GiB for all three displayed quantized methods. Weights, prefill temporaries and diagnostic logits contribute to that peak. At 16K, the maximum allocated GPU memory is identical across all manual methods: 14.8154 GiB. Prefill determines that peak, so compressed decode caches provide no reduction in this particular whole-request peak metric. Native HF uses a dynamic cache, so its allocation policy differs from the manual methods.

![Completed Qwen7B request latency and memory scaling, 1K–16K](figures/fig26_bitspike_request_qwen7b_complete_v1.png)

Separate instrumented 8K requests provide a narrower attention-path comparison. The values below average two windows, with 64 decode steps per request and all layers included. They are not repeated primary latency measurements; GPU events include rotations and can include dispatch gaps.

| Method | Summed attention events per request | Mean retained fraction |
|---|---:|---:|
| Manual FP16 | 0.2004 s | 100% |
| Dense Had4 | 0.3085 s | 100% |
| Skip-V tau 4.5 | 0.3495 s | 5.33% |
| BitSpike balanced | 0.2810 s | 10.78% |

BitSpike balanced improves this instrumented attention measurement relative to dense Had4 and Skip-V at 8K, while remaining slower than FP16. Its primary whole-request and decode measurements remain slower than all three. The attention events occupy only a small part of the roughly ten-second instrumented decode; improvements there cannot be read as equivalent whole-model gains. Retained fractions describe the measured KV-head union counts, not allocated cache reduction, and the thresholds are not accuracy-matched. At 16K, summed attention events average 0.3189 s for FP16, 0.4734 s for Had4, 0.5113 s for Skip-V and 0.3524 s for BitSpike balanced. BitSpike balanced retains 7.34% versus Skip-V's 3.05%; it still has higher whole-request latency. Its median phases are 36.133 s prefill, 0.338 s initial packing and 10.404 s decode (medians need not add exactly).

### Skip-V thresholds and BitSpike presets

The [parameter comparison report](experiments/novel_quant/results/request_qwen7b_context_sweep_v1_tradeoffs.json) includes all three Skip-V thresholds and all three BitSpike presets at all four contexts, with comparisons against both manual FP16 and dense Had4. It requires complete primary/diagnostic coverage and excludes an entire paired window if any planned repetition fails. Native HF therefore has no paired comparison above 1K. The 16K slice below has two windows, 64 targets per window and three timing repetitions, giving **128 unique quality targets**, not 384.

| Method | Median request (s) | Mean retained fraction | Mean target NLL change vs FP16 | Observed repeat range for mean NLL change |
|---|---:|---:|---:|---:|
| Manual FP16 | 46.1506 | 100% | 0 | — |
| Dense Had4 | 46.5839 | 100% | +0.00778 | −0.00552 to +0.01921 |
| Skip-V tau 3.5 | 46.6036 | 1.63% | +0.01513 | +0.00710 to +0.02135 |
| Skip-V tau 4.5 | 46.6099 | 3.05% | +0.01132 | +0.00283 to +0.02010 |
| Skip-V tau 5.5 | 46.6307 | 5.41% | +0.01184 | +0.00528 to +0.01720 |
| BitSpike fast | 46.8500 | 3.75% | +0.01078 | +0.00174 to +0.01837 |
| BitSpike balanced | 46.8743 | 7.34% | +0.00106 | −0.00957 to +0.01258 |
| BitSpike accurate | 46.9293 | 14.03% | −0.00394 | −0.01524 to +0.00972 |

Positive NLL change means worse conditional target likelihood. Each window first averages its repetitions; the final mean weights the two windows equally. The ranges enumerate all observed method/reference repeat combinations within each window and average their bounds. **They are descriptive repeat ranges, not confidence intervals or uncertainty over new prompts.** The small differences and overlapping ranges do not establish a broad quality ranking. In particular, the negative observed mean for BitSpike accurate is not evidence that quantization improves the model. Retained fractions come from separate instrumented requests and describe KV-head unions, not cache allocation. Thresholds across the two methods are not accuracy-matched.

### Mistral7B: completed 1K–16K sweep

The [full Mistral v3 sweep](experiments/novel_quant/results/request_mistral7b_context_sweep_v3.json) completed with exit code 0 and passed its [completion gate](experiments/novel_quant/results/request_mistral7b_context_sweep_v3_completion.json): **216/216 primary attempts, 180 successes, 36 OOMs and all 58 eligible diagnostics**. Native HF and manual FP16 each succeed only at 1K and fail all six attempts at each longer context. The two available native/manual FP16 checks pass; these do not establish parity where either control is unavailable. Every setting uses two windows, 64 targets and three timing repeats, with a fixed 16,448-token manual allocation. Earlier partial snapshots remain preserved.

| Prompt tokens | Manual FP16 | Dense Had4 | Skip-V tau 4.5 | BitSpike balanced | Native HF |
|---|---:|---:|---:|---:|---:|
| 1,024 | 9.6087 s | 10.0874 s | 10.1109 s | 10.5096 s | 10.3126 s |
| 4,096 | 6/6 OOM | 16.0786 s | 16.0713 s | 16.4903 s | 6/6 OOM |
| 8,192 | 6/6 OOM | 25.7606 s | 25.7558 s | 26.2143 s | 6/6 OOM |
| 16,384 | 6/6 OOM | 53.5682 s | 53.5688 s | 54.0246 s | 6/6 OOM |

These are median whole-request times. BitSpike balanced is slower than dense Had4 at every context. Skip-V differences at longer contexts are small relative to observed variation; they do not establish a reliable end-to-end advantage. See the [validated summary](experiments/novel_quant/results/request_mistral7b_context_sweep_v3_summary.json), [complete scaling report](experiments/novel_quant/results/request_mistral7b_context_sweep_v3_scaling.json), [parameter comparisons](experiments/novel_quant/results/request_mistral7b_context_sweep_v3_tradeoffs.json) and [repeat-variation report](experiments/novel_quant/results/request_mistral7b_context_sweep_v3_variation.json).

![Completed Mistral7B request latency and memory scaling](figures/fig28_bitspike_request_mistral7b_complete_v1.png)

Both native HF and manual FP16 are unavailable above 1K; their missing points are OOMs, not zero latency or memory. Allocated manual caches are 2,056.125 MiB for FP16, 530.1875 MiB for Had4/Skip-V and 538.21875 MiB for BitSpike. BitSpike therefore has slightly larger cache allocation than Had4. At 16K, all successful compressed methods reach the same measured whole-request peak of 15.10365 GiB, dominated by prefill. GPU allocated memory excludes host storage and driver allocations. At 1K, FP16's large reservation raises its measured peak to 15.3023 GiB versus native HF's 13.7949 GiB; their allocation policies differ.

Detailed parameter comparisons follow; the 1K slice has 54/54 successes and 16/16 diagnostics.

| Method | Median 1K whole request (s) | Median paired speedup vs manual FP16 |
|---|---:|---:|
| Native HF | 10.3126 | 0.932× |
| Manual FP16 | 9.6087 | 1.000× |
| Dense Had4 | 10.0874 | 0.952× |
| Skip-V tau 3.5 | 10.1028 | 0.951× |
| Skip-V tau 4.5 | 10.1109 | 0.951× |
| Skip-V tau 5.5 | 10.1055 | 0.951× |
| BitSpike fast | 10.5087 | 0.914× |
| BitSpike balanced | 10.5096 | 0.915× |
| BitSpike accurate | 10.5096 | 0.914× |

This slice uses two held-out windows, 64 replay targets and three timing repeats, with the full 16,448-token manual cache capacity reserved even at 1K. Both available native/manual FP16 checks pass: mean target-NLL differences are 0.00161 and 0.00280, with no argmax disagreements. These checks do not establish full-logit equivalence or downstream answer quality. The separate attention-event sums average 0.0816 s for FP16, 0.1762 s for Had4, 0.1758 s for Skip-V tau 4.5 and 0.1956 s for BitSpike balanced. Neither skipping method improves whole-request time here. The longer-context results below have different memory coverage.

The **4K slice completed 54/54 attempts: 42 compressed-cache successes and 12 FP16 OOMs**, plus all 14 eligible diagnostics. Both manual FP16 and native HF failed all six attempts across the two windows. One manual failure attempted a 34 MiB allocation with 15.02 GiB allocated by PyTorch and about 664 MiB reserved but unused; this does not distinguish capacity pressure from fragmentation. The full 16,448-token reservation is a potentially avoidable cost at shorter contexts.

| Method | Median 4K whole request (s) | Median paired speedup vs dense Had4 |
|---|---:|---:|
| Native HF / manual FP16 | 6/6 OOM each | — |
| Dense Had4 | 16.0786 | 1.0000× |
| Skip-V tau 3.5 | 16.0812 | 0.9998× |
| Skip-V tau 4.5 | 16.0713 | 0.9996× |
| Skip-V tau 5.5 | 16.0894 | 0.9997× |
| BitSpike fast | 16.4887 | 0.9743× |
| BitSpike balanced | 16.4903 | 0.9753× |
| BitSpike accurate | 16.5089 | 0.9733× |

The [paired comparison](experiments/novel_quant/results/request_mistral7b_partial_snapshot_v2_had4_comparison.json) matches window and repetition. The median of paired ratios need not equal the ratio of marginal median times, explaining the small apparent reversal for Skip-V tau 4.5. Dense Had4's observed range is 16.037–16.117 s, versus 16.059–16.132 s for Skip-V tau 4.5; these are descriptive ranges, not confidence intervals. No meaningful Skip-V latency gain is established by this sample. BitSpike is approximately 2.5–2.7% slower than dense Had4. Separate diagnostic attention events average 0.2298 s for Had4, 0.2281 s for Skip-V tau 4.5 and 0.2192 s for BitSpike balanced. That small attention-path reduction does not produce a whole-request gain. FP16 OOMs provide neither a latency ratio nor evidence of native-quality parity at 4K.

The **8K slice also completed 54/54 attempts: 42 compressed-cache successes, 12 FP16 OOMs and all 14 eligible diagnostics**. Its [paired timing comparison](experiments/novel_quant/results/request_mistral7b_partial_snapshot_v3_had4_comparison.json) and [diagnostic report](experiments/novel_quant/results/request_mistral7b_partial_snapshot_v3_scaling.json) show:

| Method | Median 8K request (s) | Paired speedup vs Had4 | Separate attention events (s) | Mean retained fraction |
|---|---:|---:|---:|---:|
| Native HF / manual FP16 | 6/6 OOM each | — | — | — |
| Dense Had4 | 25.7606 | 1.0000× | 0.3043 | 100% |
| Skip-V tau 3.5 | 25.7486 | 1.0002× | 0.2846 | 3.02% |
| Skip-V tau 4.5 | 25.7558 | 1.0012× | 0.2902 | 3.64% |
| Skip-V tau 5.5 | 25.7644 | 1.0001× | 0.2986 | 4.40% |
| BitSpike fast | 26.1880 | 0.9839× | 0.2408 | 3.79% |
| BitSpike balanced | 26.2143 | 0.9833× | 0.2481 | 5.50% |
| BitSpike accurate | 26.2241 | 0.9826× | 0.2701 | 10.48% |

Skip-V's largest observed paired median improvement is approximately 0.12%; this small two-window sample does not establish a reliable latency advantage. Dense Had4 ranges from 25.748 to 26.045 s across its six primary attempts, while Skip-V tau 4.5 ranges from 25.713 to 25.800 s. BitSpike balanced reduces the separate instrumented attention-event total by about 18% versus Had4, yet its whole request is approximately 1.7% slower. Events include rotations and dispatch gaps, and are not primary wall-clock measurements. Retained fractions are KV-head unions rather than allocated cache reductions; thresholds remain unmatched for accuracy. No FP16 quality comparison is available at 8K in this allocation protocol.

The **16K slice completed 54/54 attempts: 42 successes, 12 FP16 OOMs and all 14 eligible diagnostics**. Its parameter results, using dense Had4 as the available reference, are:

| Method | Median 16K request (s) | Paired speedup vs Had4 | Mean target NLL change vs Had4 | Mean retained fraction |
|---|---:|---:|---:|---:|
| Dense Had4 | 53.5682 | 1.0000× | 0 | 100% |
| Skip-V tau 3.5 | 53.5305 | 1.0008× | +0.04628 | 2.52% |
| Skip-V tau 4.5 | 53.5688 | 1.0003× | +0.03110 | 3.04% |
| Skip-V tau 5.5 | 53.5265 | 1.0006× | +0.02763 | 3.60% |
| BitSpike fast | 54.0146 | 0.9914× | +0.03893 | 3.10% |
| BitSpike balanced | 54.0246 | 0.9915× | +0.02155 | 4.31% |
| BitSpike accurate | 54.1005 | 0.9907× | +0.01716 | 7.78% |

Positive NLL change means worse conditional target likelihood on these 128 unique targets. Each window averages its timing repetitions before the two windows are combined. Every skipping method has a positive observed repeat-combination range relative to Had4 here, but these ranges are not confidence intervals over new prompts, and this is not downstream answer accuracy. The complete parameter report retains the ranges and window-level values; the two-window sample cannot support a broad quality ranking.

At 16K, BitSpike balanced's separate attention-event total is 0.3043 s versus Had4's 0.4625 s (about 34% lower) and Skip-V tau 4.5's 0.4165 s. That reduction does not become an end-to-end gain. Median phases are approximately 44.259 s prefill, 0.763 s initial packing and 9.003 s decode for BitSpike balanced, versus 44.269 s, 0.521 s and 8.784 s for Had4; separate medians need not sum exactly. Numerical repeat variation remains present, so small NLL differences must not be treated as deterministic quality improvements.

The [capacity supplement](experiments/capacity_supplement_studies_v1.json) therefore adds six single-context Mistral/Llama studies at 1K, 4K and 8K, reserving only context plus 64 target tokens for every manual method. These retain all nine methods, two windows and three repeats (324 planned primary attempts plus diagnostics). All three Mistral supplements are complete: 162 attempts, 150 successes, 12 native-HF OOMs and 48 diagnostics. Manual FP16 succeeds in all 18 requests across 1K/4K/8K. All three Llama controls are also complete. Across the six supplements there are 324 attempts, 294 successes, 30 OOMs and 94 eligible diagnostics; a separate phase audit locates the reproduced Llama8K FP16 failures in initial cache packing. The preceding smaller Mistral feasibility run has **completed all 18 attempts (17 successes, one native-HF OOM) and 16 diagnostics**. Manual FP16 succeeded at 4K with a 4,160-token reservation, where all three original attempts on the identical window failed with the 16,448-token reservation. The [comparison artifact](experiments/novel_quant/results/request_mistral7b_capacity_smoke_v1_comparison_v2.json) verifies identical cases, runtime provenance and kernel hashes. This is one window and one repeat, establishing feasibility rather than a reliable latency or quality ranking. Native HF still OOMs at 4K; its own dynamic cache is unaffected by the manual reservation. In the full supplements, window 0 matches the original sweep but window 1 moves because the invocation's case stride changes, so pairing must use token hashes. No new 16K capacity control is needed because its reservation would be identical to the original.

For Mistral's 32 layers, eight KV heads and 128-wide heads, FP16 K/V payload storage is 128 KiB per reserved token. Successful requests measure cache allocations of 2,156,003,328 bytes at capacity 16,448 and 545,390,592 bytes at capacity 4,160: an exact **1.5 GiB reduction in cache storage**. Both include 128 KiB of extra metadata. The original measurement comes from successful 1K requests, since its 4K FP16 attempts failed. The new 4K FP16 request took 15.539 s with 13.852 GiB peak GPU allocation. Whole-request peak memory includes more than the cache, and unequal repetition counts and fresh processes prevent attributing cross-run latency changes solely to capacity. The available 1K native/manual target-NLL parity check passes; native 4K OOM prevents that check at 4K.

#### Completed Mistral 1K allocation control

The [1K control](experiments/novel_quant/results/request_mistral7b_capacity_c1024_v1.json) reserves **1,088 tokens** rather than 16,448 and completes **54/54 successful requests and 16/16 diagnostics**. Its [completion/parity gate](experiments/novel_quant/results/request_mistral7b_capacity_c1024_v1_summary.json) passes both native/manual FP16 target-NLL checks: mean absolute differences are 0.00198 and 0.00217, with no argmax disagreements. These are target-NLL checks, not full-logit or downstream-quality equivalence. All nine methods use two windows, three timing repetitions and 64 replay targets.

| Method | Median whole request | Allocated manual cache | Maximum whole-request GPU allocation |
|---|---:|---:|---:|
| Manual FP16 | 9.5851 s | 136.125 MiB | 13.4305 GiB |
| Dense Had4 | 10.0707 s | 35.1875 MiB | 13.3964 GiB |
| Skip-V tau 4.5 | 10.0790 s | 35.1875 MiB | 13.3964 GiB |
| BitSpike balanced | 10.4949 s | 35.7188 MiB | 13.3964 GiB |
| Native HF | 10.3159 s | dynamic native cache | 13.7944 GiB |

The [cross-capacity report](experiments/novel_quant/results/request_mistral7b_capacity_c1024_v1_comparison.json) verifies matching runtime/kernel provenance and pairs **only window 0**, whose token hash matches the original sweep. The new window 1 starts at 1,088 rather than 16,448 and is explicitly excluded from the cross-study comparison despite having the same case ID. The table above summarizes both windows within the new study; its cohort must not be pooled with the original two-window results.

Measured FP16 cache storage falls from 2,056.125 to 136.125 MiB, exactly **1.875 GiB less**. Had4/Skip-V cache storage falls by 495 MiB and BitSpike by 502.5 MiB. On the matching first window, FP16 whole-request peak allocation falls from 15.3023 to 13.4305 GiB. The compressed methods share the same 13.3964 GiB peak in this run despite their slightly different cache sizes, illustrating the contribution of other request allocations. Native HF uses its own dynamic cache. Cross-run timing differences remain descriptive because execution occurs in separate processes; the [within-study parameter report](experiments/novel_quant/results/request_mistral7b_capacity_c1024_v1_tradeoffs.json) still shows manual FP16 faster than every compressed method. This 1K result measures footprint reduction where original FP16 requests already succeeded; the repeated 4K recovery result follows below.

#### Completed Mistral 4K allocation control

The [repeated 4K control](experiments/novel_quant/results/request_mistral7b_capacity_c4096_v1.json) reserves 4,160 tokens and completes all 54 attempts: **48 successful requests, six native-HF OOMs, and 16 eligible diagnostics**. Manual FP16 succeeds in all six attempts. This extends the earlier single-request feasibility smoke to two windows and three repetitions. Native HF still fails every request, so the [completion gate](experiments/novel_quant/results/request_mistral7b_capacity_c4096_v1_summary.json) establishes coverage but **does not establish native/manual FP16 target-NLL parity at 4K**.

| Method | Median whole request | Allocated manual cache |
|---|---:|---:|
| Manual FP16 | 15.4999 s | 520.125 MiB |
| Dense Had4 | 16.0599 s | 134.1875 MiB |
| Skip-V tau 3.5 | 16.0549 s | 134.1875 MiB |
| Skip-V tau 4.5 | 16.0522 s | 134.1875 MiB |
| Skip-V tau 5.5 | 16.0517 s | 134.1875 MiB |
| BitSpike balanced | 16.4836 s | 136.2188 MiB |
| Native HF | six OOMs | dynamic native cache |

The [cross-capacity report](experiments/novel_quant/results/request_mistral7b_capacity_c4096_v1_comparison.json) pairs only token-identical window 0; window 1 shifts with the capacity and is excluded. The original sweep failed all six manual-FP16 4K attempts. Its fixed cache footprint was measured from successful 1K requests, not from failed 4K allocations: 2,056.125 MiB versus the new 520.125 MiB, exactly **1.5 GiB less**. OOMs have no latency ratio. Within the new study, all three Skip-V settings remain slower than manual FP16 and approximately tied with dense Had4. Balanced BitSpike is about 6.3% slower than manual FP16 by the ratio of whole-request medians. The [parameter report](experiments/novel_quant/results/request_mistral7b_capacity_c4096_v1_tradeoffs.json) retains paired timing and target-NLL results; these short replay windows do not establish downstream generation quality.

On the 128 unique replay targets, parameter changes are not a monotonic quality ranking:

| Method | Mean target-NLL change vs manual FP16 | Observed repeat-combination range | Retained fraction |
|---|---:|---:|---:|
| Skip-V tau 3.5 | -0.00289 | [-0.00552, -0.00050] | 4.11% |
| Skip-V tau 4.5 | +0.01125 | [+0.00808, +0.01461] | 4.79% |
| Skip-V tau 5.5 | +0.02092 | [+0.01820, +0.02320] | 5.88% |
| BitSpike balanced | +0.01433 | [+0.00971, +0.01845] | 7.46% |

Positive NLL changes are worse conditional likelihood. Each window averages its three repetitions; the range holds the two windows fixed and is **not a confidence interval**. The negative change at Skip-V tau 3.5 is confined to this target set and does not establish improved downstream accuracy. Retained fractions count KV-head unions in separate instrumented requests, not cache allocation reductions. All three Skip-V thresholds allocate the same cache; lower retention does not imply lower resident memory.

#### Completed Mistral 8K allocation control

The [8K control](experiments/novel_quant/results/request_mistral7b_capacity_c8192_v1.json) reserves **8,256 tokens** and finishes with **48 successful requests, six native-HF OOMs and 16 diagnostics**. The process and [coverage gate](experiments/novel_quant/results/request_mistral7b_capacity_c8192_v1_summary.json) both exit successfully. Manual FP16 succeeds in all six requests, extending the 4K recovery to 8K. Native HF fails all six requests, so native/manual target-NLL parity remains unavailable at this context; the coverage gate is not a parity pass.

| Method | Median whole request | Allocated manual cache | Mean target-NLL change vs manual FP16 |
|---|---:|---:|---:|
| Manual FP16 | 25.1668 s | 1,032.125 MiB | 0 |
| Dense Had4 | 25.7890 s | 266.1875 MiB | −0.02456 |
| Skip-V tau 3.5 | 25.7347 s | 266.1875 MiB | −0.01595 |
| Skip-V tau 4.5 | 25.7323 s | 266.1875 MiB | −0.01919 |
| Skip-V tau 5.5 | 25.7588 s | 266.1875 MiB | −0.01576 |
| BitSpike fast | 26.1871 s | 270.2188 MiB | −0.01213 |
| BitSpike balanced | 26.1919 s | 270.2188 MiB | −0.00800 |
| BitSpike accurate | 26.2213 s | 270.2188 MiB | −0.01093 |
| Native HF | six OOMs | dynamic native cache | unavailable |

Manual FP16 remains fastest. Balanced BitSpike is about **4.1% slower** by the ratio of whole-request medians. Separate instrumented attention totals average 0.1817 s for FP16, 0.3064 s for Had4, 0.2900 s for Skip-V tau 4.5 and 0.2471 s for balanced BitSpike. BitSpike's roughly 19% lower attention total than Had4 does not yield a whole-request gain. These diagnostic totals come from separate requests.

The [capacity comparison](experiments/novel_quant/results/request_mistral7b_capacity_c8192_v1_comparison.json) verifies runtime/kernel identities and pairs only token-identical window 0. Its three original manual-FP16 OOMs become three successes. Window 1 shifts and remains excluded from cross-study comparisons. FP16 cache storage falls from 2,056.125 to 1,032.125 MiB, exactly **1 GiB less**; the original cache measurement comes from successful 1K requests, not failed 8K allocations. The new FP16 whole-request peak is 14.4151 GiB. Had4/Skip-V cache storage falls by 264 MiB, but their matching-window peak changes by only 0.25 MiB, to 14.1931 GiB. Cache-byte reductions therefore must not be presented as equal whole-request peak reductions.

The [parameter report](experiments/novel_quant/results/request_mistral7b_capacity_c8192_v1_tradeoffs.json) averages repetitions within each of the two windows, giving 128 unique replay targets. All compressed methods have negative mean NLL deltas versus manual FP16 on this target set, and their observed repeat-combination ranges remain negative. This is conditional likelihood on a small fixed sample, not evidence of improved downstream accuracy or a general quality ranking. Retained fractions are 3.08%/3.68%/4.41% for Skip-V tau 3.5/4.5/5.5 and 3.82%/5.50%/10.43% for BitSpike fast/balanced/accurate. Threshold labels are not accuracy-matched. All 16 usable method/baseline comparisons were independently checked against raw per-token NLL and paired request times; comparisons against native HF have no successful paired windows.

### Completed Llama8B sweep: usable timings through 8K

The [raw sweep](experiments/novel_quant/results/request_llama8b_context_sweep_v3.json), [completion gate](experiments/novel_quant/results/request_llama8b_context_sweep_v3_completion.json), [summary](experiments/novel_quant/results/request_llama8b_context_sweep_v3_summary.json), [scaling report](experiments/novel_quant/results/request_llama8b_context_sweep_v3_scaling.json) and [parameter comparisons](experiments/novel_quant/results/request_llama8b_context_sweep_v3_tradeoffs.json) cover **216/216 primary attempts: 132 successes and 84 OOMs**, with all **42 eligible separate diagnostics**. The benchmark exited successfully and passed the successor queue's coverage gate. Nine methods were attempted at 1K, 4K, 8K and 16K, with two held-out windows, three timing repetitions and 64 replay targets per request. Manual caches reserve 16,448 tokens throughout.

| Prompt tokens | Manual FP16 | Dense Had4 | Skip-V tau 4.5 | BitSpike balanced | Native HF |
|---|---:|---:|---:|---:|---:|
| 1,024 | 6/6 OOM | 10.3021 s | 10.3215 s | 10.7276 s | 10.5227 s |
| 4,096 | 6/6 OOM | 16.2898 s | 16.2869 s | 16.7024 s | 6/6 OOM |
| 8,192 | 6/6 OOM | 25.9782 s | 25.9509 s | 26.4063 s | 6/6 OOM |
| 16,384 | 6/6 OOM | 6/6 OOM | 6/6 OOM | 6/6 OOM | 6/6 OOM |

All three BitSpike presets are slower than Had4 at every context with successful measurements. At 1K, balanced BitSpike is also about 1.9% slower than native HF by paired request ratios. **Every method fails all six 16K attempts**, including the other Skip-V thresholds and BitSpike presets. These are missing latency and quality observations, not zero-valued points. One compressed-cache failure attempted another 70 MiB with 15.25 GiB already allocated by PyTorch and 374.91 MiB reserved but unused; the error alone does not distinguish the contributing allocation costs or fragmentation.

![Completed Llama8B request and memory measurements, with OOM contexts identified](figures/fig30_bitspike_request_llama8b_complete_v1.png)

Manual FP16 fails all 24 attempts, so **no full-request native/manual FP16 target-NLL parity check is available**. Bounded preflight matched four greedy tokens, which does not validate the full 64-target requests. Native HF supplies a successful full-model reference only at 1K. The completed context-sized supplements below restore manual-FP16 coverage at 1K and 4K, while 8K still fails during initial cache packing; a 16K reservation would be identical to this sweep.

At 4K, all seven compressed methods succeed, giving 42 successes and 12 FP16 OOMs plus 14 diagnostics. Skip-V's tiny timing differences from Had4 depend on whether pooled medians or paired ratios are used and fall within observed timing spread. Had4 ranges from 16.2761–16.3057 s and Skip-V tau 4.5 from 16.2827–16.3113 s. Balanced BitSpike's separate attention-event sum is 0.2167 s versus Had4's 0.2299 s (about 5.7% lower), but whole requests are about 2.5% slower. Median initial packing/decode times are 0.2376/9.1228 s versus Had4's 0.1715/8.7632 s.

The **8K slice also completes 42 successes, 12 FP16 OOMs and 14 diagnostics**. Its full parameter comparison against Had4 is:

| Method | Median whole request | Median paired speedup vs Had4 | Mean target-NLL change vs Had4 | Retained fraction |
|---|---:|---:|---:|---:|
| Dense Had4 | 25.9782 s | 1.0000× | 0 | 100% |
| Skip-V tau 3.5 | 25.9561 s | 1.0007× | +0.06685 | 1.53% |
| Skip-V tau 4.5 | 25.9509 s | 1.0014× | +0.04836 | 2.10% |
| Skip-V tau 5.5 | 25.9657 s | 1.0008× | +0.03791 | 2.94% |
| BitSpike fast | 26.4001 s | 0.9839× | +0.05746 | 2.39% |
| BitSpike balanced | 26.4063 s | 0.9840× | +0.03797 | 4.28% |
| BitSpike accurate | 26.4351 s | 0.9830× | +0.02703 | 9.48% |

Had4's observed 8K request range is 25.9671–26.3534 s; Skip-V tau 4.5 ranges from 25.9288–25.9842 s, and balanced BitSpike from 26.3944–26.4282 s. The small Skip-V advantage is not an established general speedup. Balanced BitSpike reduces the separate attention-event sum to 0.2458 s from Had4's 0.3045 s (**about 19% lower**), but whole requests remain **about 1.6% slower**. Median packing/decode times are 0.3978/9.1525 s versus Had4's 0.2688/8.8379 s; independently calculated medians need not sum exactly. Attention-event totals do not cover the whole decoder or request.

Positive NLL changes at 8K mean worse target likelihood on these **128 unique targets**, after averaging repetitions within each window. Every skipping method has a positive observed aggregate repeat-combination range relative to Had4 here. The 4K comparison has negative changes for every skipping method on its different target set (balanced BitSpike −0.05371 versus +0.03797 at 8K). Those ranges hold two windows fixed and are not confidence intervals over new prompts. Neither slice establishes a general quality ranking, an improvement over FP16, or downstream reasoning performance.

Had4/Skip-V allocate 530.1875 MiB of cache capacity and BitSpike 538.21875 MiB. Maximum whole-request GPU allocations for Had4/Skip-V versus BitSpike are 14.5840/14.5917 GiB at 1K, 14.6165/14.7355 GiB at 4K, and 14.9219/14.9506 GiB at 8K. Native HF's dynamic cache gives a lower 1K peak of 14.5234 GiB. Cache compression ratios must not be substituted for whole-model memory savings.

The [repeat-variation report](experiments/novel_quant/results/request_llama8b_context_sweep_v3_variation.json) still shows numerical variation. Across successful cases, median repeat-pair target-NLL absolute differences are 0.04284 for Had4, 0.04419 for Skip-V tau 4.5 and 0.03658 for balanced BitSpike, with up to 6, 4 and 3 prediction changes out of 64 targets, respectively. Native HF's median difference is 0.00162 with no prediction changes, but it covers only the two 1K cases, whereas compressed methods cover six cases through 8K. The populations differ, so those medians are not matched-case estimates of the added quantization variation.

Earlier [1K](experiments/novel_quant/results/request_llama8b_partial_snapshot_v1.json), [1K/4K](experiments/novel_quant/results/request_llama8b_partial_snapshot_v2.json) and [1K/4K/8K](experiments/novel_quant/results/request_llama8b_partial_snapshot_v3.json) snapshots remain preserved. The final reports above supersede their partial completeness status. Broader free-generation quality, longer output lengths, allocation controls and native-engine validation remain separate campaign work.

#### Completed Llama 1K allocation control

The [Llama 1K control](experiments/novel_quant/results/request_llama8b_capacity_c1024_v1.json) reserves **1,088 tokens** and completes **54/54 successful requests and 16/16 diagnostics**. Its process and [completion/parity gate](experiments/novel_quant/results/request_llama8b_capacity_c1024_v1_summary.json) both exit successfully. Manual FP16 succeeds in all six attempts, where the original fixed-capacity sweep failed all six 1K attempts.

The existing gate's first-repetition native/manual target-NLL checks pass on both windows, with mean absolute differences 0.00287/0.00307 and no argmax disagreements. The additional [all-repetition audit](experiments/novel_quant/results/request_llama8b_capacity_c1024_v1_repeat_parity.json) checks all six pairs: all pass, mean absolute differences span 0.00192–0.00307, the maximum individual target-NLL difference is 0.02041, and no argmax disagreements occur. This establishes agreement on these replay targets, not full-logit equivalence or downstream generation quality.

| Method | Median whole request | Allocated manual cache | Mean target-NLL change vs manual FP16 |
|---|---:|---:|---:|
| Manual FP16 | 9.8040 s | 136.125 MiB | 0 |
| Dense Had4 | 10.2817 s | 35.1875 MiB | +0.01839 |
| Skip-V tau 3.5 | 10.2989 s | 35.1875 MiB | +0.06450 |
| Skip-V tau 4.5 | 10.3036 s | 35.1875 MiB | +0.05090 |
| Skip-V tau 5.5 | 10.3064 s | 35.1875 MiB | +0.02213 |
| BitSpike fast | 10.7147 s | 35.7188 MiB | +0.03707 |
| BitSpike balanced | 10.7200 s | 35.7188 MiB | +0.02036 |
| BitSpike accurate | 10.7235 s | 35.7188 MiB | +0.00964 |
| Native HF | 10.5213 s | dynamic native cache | +0.00026 |

Manual FP16 is fastest; balanced BitSpike is about **9.3% slower** by the ratio of medians. Whole-request peaks are 14.1590 GiB for manual FP16, 14.1249 GiB for all compressed methods, and 14.5229 GiB for native HF. The [capacity comparison](experiments/novel_quant/results/request_llama8b_capacity_c1024_v1_comparison.json) pairs only token-identical window 0 and verifies runtime/kernel identities. Its three original FP16 OOMs become three successes; **no original Llama FP16 cache-byte or peak measurement exists**, because every original FP16 request failed. The new 136.125 MiB cache is measured, but a measured old-to-new FP16 cache reduction cannot be reported. Measured Had4/Skip-V cache reductions are 495 MiB and BitSpike's is 502.5 MiB. The shifted second window stays in the new study and is excluded from cross-study comparisons.

The [parameter report](experiments/novel_quant/results/request_llama8b_capacity_c1024_v1_tradeoffs.json) averages repetitions within each window, giving 128 unique targets. All compressed methods have positive mean NLL changes versus manual FP16, with positive observed repeat-combination ranges. These are small-sample conditional-likelihood costs, not a broad downstream ranking. The ranges hold windows fixed and are not confidence intervals. All 27 method/baseline comparisons and all six native/manual repetition checks were independently recomputed from raw paired times and per-token NLL values.

#### Completed Llama 4K allocation control

The [Llama 4K control](experiments/novel_quant/results/request_llama8b_capacity_c4096_v1.json) reserves **4,160 tokens** and completes **48 successful requests, six native-HF OOMs and 16 diagnostics**. The process and [coverage gate](experiments/novel_quant/results/request_llama8b_capacity_c4096_v1_summary.json) both exit successfully. Manual FP16 succeeds in all six requests; native HF fails all six. The [repetition audit](experiments/novel_quant/results/request_llama8b_capacity_c4096_v1_repeat_parity.json) therefore has **zero of six available pairs**. Coverage is complete, but no native/manual target-NLL parity result is available at 4K.

| Method | Median whole request | Allocated manual cache | Mean target-NLL change vs manual FP16 |
|---|---:|---:|---:|
| Manual FP16 | 15.7100 s | 520.125 MiB | 0 |
| Dense Had4 | 16.2580 s | 134.1875 MiB | +0.07005 |
| Skip-V tau 3.5 | 16.2679 s | 134.1875 MiB | +0.05757 |
| Skip-V tau 4.5 | 16.2618 s | 134.1875 MiB | +0.08679 |
| Skip-V tau 5.5 | 16.2767 s | 134.1875 MiB | +0.06157 |
| BitSpike fast | 16.6946 s | 136.2188 MiB | +0.03488 |
| BitSpike balanced | 16.6928 s | 136.2188 MiB | +0.02413 |
| BitSpike accurate | 16.7194 s | 136.2188 MiB | +0.02465 |
| Native HF | six OOMs | dynamic native cache | unavailable |

Manual FP16 remains fastest. Balanced BitSpike is about **6.3% slower** by the ratio of request medians. Separate attention totals average 0.1243 s for FP16, 0.2304 s for Had4, 0.2255 s for Skip-V tau 4.5 and 0.2211 s for balanced BitSpike. The roughly 4% lower balanced-BitSpike attention total than Had4 does not yield a whole-request gain. Peak GPU allocation is 14.5809 GiB for manual FP16 and 14.4654 GiB for every compressed method.

The [capacity comparison](experiments/novel_quant/results/request_llama8b_capacity_c4096_v1_comparison.json) pairs only token-identical window 0 and verifies runtime/kernel identities: its three original manual-FP16 OOMs become three successes. Window 1 shifts and is excluded from cross-study comparisons. The new FP16 cache and peak are measured; **the original Llama FP16 cache/peak is unavailable**, so no measured old-to-new FP16 memory or latency reduction is claimed. Measured Had4/Skip-V cache storage falls by 396 MiB and BitSpike's by 402 MiB; these cache changes are distinct from whole-request peak changes.

The [parameter report](experiments/novel_quant/results/request_llama8b_capacity_c4096_v1_tradeoffs.json) averages repetitions within each window, retaining 128 unique replay targets. Every compressed method has a positive mean NLL change versus FP16, and its observed repeat-combination range stays positive. BitSpike presets have smaller mean NLL increases than dense Had4 on this sample, while taking longer whole requests; this does not establish a general downstream-quality ranking. Skip-V's changes are not monotonic in its threshold. Retained fractions are 2.66%/3.57%/5.05% for Skip-V tau 3.5/4.5/5.5 and 4.24%/7.76%/17.26% for BitSpike fast/balanced/accurate. Retention is measured in separate instrumented requests and is not cache allocation. All 16 usable method/baseline comparisons were independently recomputed from raw request pairs and per-token NLL. Repeat-combination ranges are not confidence intervals.

#### Completed Llama 8K allocation control and failure-phase audit

The [Llama 8K control](experiments/novel_quant/results/request_llama8b_capacity_c8192_v1.json) reserves **8,256 tokens** and completes **42 successful requests, 12 OOMs and all 14 eligible compressed-method diagnostics**. The process and [coverage gate](experiments/novel_quant/results/request_llama8b_capacity_c8192_v1_summary.json) both exit successfully. Manual FP16 and native HF each fail all six attempts. The [repetition audit](experiments/novel_quant/results/request_llama8b_capacity_c8192_v1_repeat_parity.json) therefore has zero available native/manual pairs. Completion does not imply successful controls or parity.

| Method | Median whole request | Allocated manual cache | Mean target-NLL change vs dense Had4 |
|---|---:|---:|---:|
| Dense Had4 | 25.9861 s | 266.1875 MiB | 0 |
| Skip-V tau 3.5 | 25.9761 s | 266.1875 MiB | +0.07866 |
| Skip-V tau 4.5 | 25.9848 s | 266.1875 MiB | +0.05396 |
| Skip-V tau 5.5 | 25.9775 s | 266.1875 MiB | +0.04649 |
| BitSpike fast | 26.4075 s | 270.2188 MiB | +0.03457 |
| BitSpike balanced | 26.4268 s | 270.2188 MiB | +0.02949 |
| BitSpike accurate | 26.4524 s | 270.2188 MiB | +0.02690 |
| Manual FP16 | six OOMs | unavailable | unavailable |
| Native HF | six OOMs | dynamic native cache | unavailable |

Skip-V's median paired speedups versus Had4 are 1.00021/1.00067/1.00045 for tau 3.5/4.5/5.5, approximately tied. All BitSpike presets are slower; balanced BitSpike is about **1.7% slower** by the ratio of whole-request medians despite its separate attention total being about 18.6% lower (0.2478 s versus 0.3043 s for Had4). Skip-V tau 4.5 averages 0.2903 s of separate attention events. All successful methods reach the same 14.9216 GiB whole-request peak. Retained fractions are 1.54%/2.11%/2.93% for the three Skip-V thresholds and 2.31%/4.07%/8.87% for BitSpike fast/balanced/accurate; these are not allocated-cache fractions.

The [capacity comparison](experiments/novel_quant/results/request_llama8b_capacity_c8192_v1_comparison.json) verifies source/kernel identities and pairs only token-identical window 0. Both old and new FP16 controls fail its three repetitions, so their latency and measured cache/peak comparisons remain unavailable. Window 1 shifts and is excluded from cross-study comparisons. Had4/Skip-V cache allocation falls by 264 MiB and BitSpike's by 268 MiB. The matched Had4/Skip-V request peak falls by only about 0.24 MiB, illustrating why cache-byte reductions are not whole-request peak reductions.

The [parameter report](experiments/novel_quant/results/request_llama8b_capacity_c8192_v1_tradeoffs.json) uses 128 unique targets, averaging repetitions within each window. All six skipping/preset methods have positive NLL changes versus Had4 and positive observed repeat-combination ranges. These fixed-window ranges are not confidence intervals or broad downstream-quality rankings. Every one of the seven usable Had4-baseline comparisons was independently recomputed from raw paired times and per-token values; no successful FP16-baseline comparison exists.

The separate [phase audit](experiments/novel_quant/results/request_llama8b_scoring_memory_audit_v1.json) **completed successfully and reproduced both window failures during initial cache packing, before decode or scoring**. All six original FP16 errors have the same text; both diagnostic probes reproduce that exact 16 MiB allocation error. The audit uses identical model/runtime/kernel identities, token hashes and the 8,256-token reservation, with one instrumented FP16 replay per source window after bounded warmup. It does not reproduce the original full shuffled method/repetition history, so the direct phase observation applies to these two probes. Original primary OOM records remain unchanged.

The diagnostic first verified all **63,488 finite FP16 bit patterns** convert identically on CPU and GPU, and that the original GPU-stack scorer and CPU-stack scorer produce identical full rows on **64 targets with a 128,256-token vocabulary**. Neither real-model probe reached scoring, and neither used the CPU fallback. There is therefore no demonstrated scoring recovery or reason from this audit to change the scoring protocol. The [resolution gate](experiments/research_continuation_queue_v14.json) passed, and the serialized native-engine campaign continued.

Both probes finish prefill with 14.0109 GiB allocated and a 14.9216 GiB observed peak. The subsequent initial-cache-packing failure reaches a 15.1280 GiB peak; the exception handler observes 15.1123 GiB allocated and 15.6816 GiB reserved. These snapshots locate the failure in the implemented initialization path. They do not establish a minimum footprint for the final FP16 cache or prove that allocator fragmentation caused the failure. The audit publishes no request latency, changes no allocator flags or model placement, and does not bypass inference failures. The [handoff record](experiments/scoring_memory_handoff_v1.json) confirms that the benchmark child was never signaled and all 192 unstarted jobs were preserved.

### Cross-model Skip-V and BitSpike comparison

![Whole-request speed and target-likelihood changes across three models](figures/fig31_bitspike_skipv_three_model_tradeoffs_v1.png)

[Figure 31 data](experiments/novel_quant/results/request_three_model_tradeoffs_v1.json) and the [reproducible plotter](experiments/novel_quant/plot_request_tradeoffs.py) combine the three completed original context sweeps, preserving each model/context cohort. **Eleven panels and 66 method points** have complete common coverage: two windows, 64 replay targets per window and three repetitions. The Llama16K panel is explicitly unavailable because every method OOMs. Capacity supplements use different second windows and are not pooled into this figure.

The horizontal axis is median paired whole-request speedup relative to dense Had4; values greater than one are faster. Across all three Skip-V thresholds and usable contexts, ranges are **0.99707–0.99993× for Qwen, 0.99819–1.00121× for Mistral, and 0.99840–1.00135× for Llama**. These small differences do not establish a convincing speed advantage. Every BitSpike preset has a ratio below one in every usable panel. Dense Had4 is a local compressed control; the figure does not substitute for comparisons with manual FP16 or native inference engines.

The vertical axis is mean target-NLL change relative to Had4, with repetitions averaged within each window. Bars show observed repeat-combination ranges with the two windows fixed, **not confidence intervals**. All six methods have positive mean changes for Llama8K and Mistral16K, while all have negative changes for Llama4K on a different target set. The sign changes do not establish context-length causality or a general downstream-quality ranking. Threshold values across Skip-V and BitSpike are not accuracy-matched. All 66 plotted speed ratios and NLL deltas were independently recomputed from the raw request pairs and per-token values; source and plotting/validation-code hashes are recorded in the figure data.

### Allocation controls across both models

![Paired request speed and peak allocation in the six completed controls](figures/fig32_bitspike_capacity_controls_v1.png)

[Figure 32 data](experiments/novel_quant/results/capacity_controls_complete_v1_report.json) and its [reproducible reporter](experiments/novel_quant/report_capacity_controls.py) combine all six completed controls with their context-plus-64 reservations. The report validates complete primary/diagnostic coverage, both input-window hashes and starts, method settings, runtime identities within each model, and the matching Llama8K phase-audit source. All nine methods remain in the figure data; the figure displays five representative methods.

Manual FP16 has the fastest whole-request median in all five controls where its six requests succeed. Its Llama8K point is absent because all six requests fail; the separate two-probe audit locates reproduced failures in initial cache packing. Native HF is available only at 1K for each model. The speed axis uses paired Had4/method request-time ratios, so values greater than one are faster. Balanced BitSpike's median is below one in all six controls. Skip-V's small differences remain close to parity. Some 8K observed paired ranges cross one; the whiskers preserve those observations and are not confidence intervals.

The memory panel uses maximum PyTorch allocated bytes from successful requests, including model and request temporaries. It excludes driver and reserved-unused memory and does not equate cache storage with whole-request peaks. No timing or memory value is imputed for OOM groups. All 49 successful method groups and five omitted OOM groups were independently checked against raw records; the 25 displayed points per metric and their full paired-ratio ranges were also checked for axis clipping. This figure summarizes the allocation controls separately from the original fixed-capacity cohorts in Figure 31.

### Native/manual agreement across all repetitions

The supplementary [repetition auditor](experiments/novel_quant/report_request_native_parity.py) applies the existing strict target-NLL thresholds (mean absolute difference below 0.03; maximum below 0.2) to every planned native/manual FP16 pair. The original completion gate checks only the first repetition per window. This supplementary report preserves that gate's outcome and exposes later repetitions separately; argmax disagreement is reported but is not itself a pass criterion.

| Completed study | Available native/manual pairs | Planned pairs | Available-pair outcome |
|---|---:|---:|---|
| [Qwen original 1K–16K](experiments/novel_quant/results/request_qwen7b_context_sweep_v1_repeat_parity.json) | 6 | 24 | all pass; only 1K available |
| [Mistral original 1K–16K](experiments/novel_quant/results/request_mistral7b_context_sweep_v3_repeat_parity.json) | 6 | 24 | all pass; only 1K available |
| [Llama original 1K–16K](experiments/novel_quant/results/request_llama8b_context_sweep_v3_repeat_parity.json) | 0 | 24 | unavailable |
| [Mistral 1K allocation control](experiments/novel_quant/results/request_mistral7b_capacity_c1024_v1_repeat_parity.json) | 6 | 6 | all pass |
| [Mistral 4K allocation control](experiments/novel_quant/results/request_mistral7b_capacity_c4096_v1_repeat_parity.json) | 0 | 6 | unavailable |
| [Mistral 8K allocation control](experiments/novel_quant/results/request_mistral7b_capacity_c8192_v1_repeat_parity.json) | 0 | 6 | unavailable |
| [Llama 1K allocation control](experiments/novel_quant/results/request_llama8b_capacity_c1024_v1_repeat_parity.json) | 6 | 6 | all pass |
| [Llama 4K allocation control](experiments/novel_quant/results/request_llama8b_capacity_c4096_v1_repeat_parity.json) | 0 | 6 | unavailable |
| [Llama 8K allocation control](experiments/novel_quant/results/request_llama8b_capacity_c8192_v1_repeat_parity.json) | 0 | 6 | unavailable |

OOM pairs have no parity value. All available pairs passing does not establish agreement at unavailable contexts, and repeated checks on the same tokens are not additional quality examples. The [three auditor tests](experiments/novel_quant/test_request_native_parity.py) verify that a later-repetition mismatch is detected even when the original first-repetition gate passes, that OOM-only comparisons cannot pass vacuously, and that incomplete studies are rejected.

## Generation-pilot protocol and checks

- Common exact FP16 prefill; each method then appends its own generated K/V and generates greedily without gold answer tokens.
- Controls: FP16, dense Hadamard-4b, one-pass Hadamard-4b Skip-V (tau=4.5), BitSpike-Bal (kappa=1.5, tau=4.5), BitSpike-Acc (kappa=2, tau=5.5). Sink=4 and recent=64 throughout. Skip-V is a fixed control, not separately accuracy-matched to each setting.
- Incrementally appended versus freshly packed cache parity is checked, as is four-token FP16 generation against native Hugging Face inference. Existing dense/sparse kernel parity checks run before evaluation.
- Generated tokens, predictions, gold answers, exact prompt IDs/hashes, per-token attention timings, survival rates, and peak allocated GPU memory are retained.
- Decode wall time includes per-token Python packing and device transfers but excludes shared prefill and initial cache quantization. Attention events include rotations and can include dispatch gaps. Neither metric is an optimized engine speedup; no cold-L2 flush is used in these generation runs. Methods can generate different sequences and lengths.
- These are paired subsets on Qwen2.5-7B-Instruct, not all-model or full-benchmark results. Small samples cannot establish equivalence.

## Custom stress pilot

Custom tasks cover distractor retrieval, multi-hop chains, eight-entry aggregation, and chronological state tracking at 4k and 16k. This pilot uses raw completion prompts, not standardized chat-based leaderboard settings. First-line exact matching is used, including answer-format requirements. The configured raw-prompt GSM8K stage was intentionally stopped after all 80 stress records were saved: the model often continued with invented follow-up questions. A separate chat-template GSM8K evaluation replaces that stage; the original artifact remains unmodified.

Status: **partial / raw-math stage superseded**, 80/120 originally configured records; all 80 custom stress records completed.

| Task / prompt length | FP16 | Dense Had4 | Skip-V | BitSpike-Bal | BitSpike-Acc |
|---|---:|---:|---:|---:|---:|
| aggregation / 16384 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| aggregation / 4096 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| multihop / 16384 | 0/2 | 1/2 | 1/2 | 1/2 | 1/2 |
| multihop / 4096 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 |
| retrieval / 16384 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| retrieval / 4096 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| tracking / 16384 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| tracking / 4096 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 |

Cells are correct/examples completed, not percentages. A failure shared with FP16 does not isolate a quantization defect. Token-budget hits, paired losses/gains and Wilson intervals are in the machine-readable summary. Raw-prompt models may continue with invented subsequent questions after their first answer.

## Official LongBench v1 subset

Uses the [official LongBench data and evaluation definitions](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench), pinned dataset revision `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`, deterministic random sampling, model chat templates, official output budgets, and QA F1 / ROUGE-L / passage-count scoring. Each input is capped at 16k including the chat wrapper by documented head/tail truncation. This differs from the upstream wrapper/truncation protocol and is not a full leaderboard submission.

The LongBench run places the output head on GPU while keeping input embeddings on CPU. Its timing must not be pooled with the pilot, which offloads the output head to CPU.

Status: **complete**, 160/160 method/example records.

| Task (score × 100) | FP16 | Dense Had4 | Skip-V | BitSpike-Bal | BitSpike-Acc |
|---|---:|---:|---:|---:|---:|
| hotpotqa | 72.50 (n=8) | 72.50 (n=8) | 72.50 (n=8) | 68.75 (n=8) | 72.50 (n=8) |
| qasper | 33.51 (n=8) | 33.51 (n=8) | 33.51 (n=8) | 33.51 (n=8) | 33.51 (n=8) |
| multi_news | 25.39 (n=8) | 25.76 (n=8) | 26.00 (n=8) | 26.79 (n=8) | 26.35 (n=8) |
| passage_count | 25.00 (n=8) | 25.00 (n=8) | 37.50 (n=8) | 25.00 (n=8) | 25.00 (n=8) |

QA F1, ROUGE-L and counting are different metrics; no pooled accuracy is reported. The JSON summary retains per-task paired score differences and exploratory resampling intervals. Input and output truncations are counted separately.

## Chat-format GSM8K reasoning subset

Sixteen deterministically sampled test problems, proper model chat formatting, 512-token generation budget, and exact numeric final-answer scoring. Gold reasoning/answers are never included in model inputs. These are zero-shot paired subset results, not the standard few-shot leaderboard protocol.

Status: **complete**, 80/80 records.

| Method | Correct / completed | Lost vs FP16 | Gained vs FP16 | At output budget |
|---|---:|---:|---:|---:|
| bitspike_acc | 14/16 | 0 | 0 | 0 |
| bitspike_bal | 13/16 | 1 | 0 | 0 |
| fp16 | 14/16 | 0 | 0 | 0 |
| had4 | 13/16 | 1 | 0 | 0 |
| had4_skip | 15/16 | 0 | 1 | 0 |

Paired losses/gains use only cases completed by both methods; full comparisons require a complete run. Output truncation is recorded separately in the raw results.

## Historical evidence and remaining scope

The old 80/80 passkey table was teacher-forced token matching. Under deterministic causal evaluation, all-token-correct matching can imply the same short greedy answer; this does not invalidate every successful passkey. Its limitation is narrow task and generation coverage. The new tests explicitly generate their own answers.

Still outside this study: quantized prefill, 32k–128k stress, multiple model families, batch serving, native llama.cpp cache lifecycle correctness, production memory accounting, and quality-matched cold-cache throughput on these tasks. No new production-readiness or universal speedup claim is justified.

The separate ODSA-4D review is in [codex-odsa4d-review.md](codex-odsa4d-review.md). Its missing-integration finding was followed by a [72-request actual packed-model pilot](experiments/weight_quant/results/odsa_model_qwen15b_sf64_pilot_v1_summary.json): packed/dense parity passed, but prefill overhead outweighed the decode improvement and quantization worsened short-suffix PPL. A subsequent [144-request, 64-target prefill comparison](experiments/weight_quant/results/odsa_qwen15b_sf64_prefill_v2_summary.json) passed all packed/dense parity gates and measured 1.61–1.67× whole-request speedup with rotated prefill, while suffix PPL remained 34–50% worse than FP16. Those are pooled medians: installation-level speedups ranged from about 1.22× to 1.68×, so the next ODSA runs use a balanced four-repetition schedule. The output length differs from the earlier pilot; original packed prefill also became faster than FP16 at 64 targets. Broader models, calibration, bitrates and downstream quality remain pending; see [PAPER_ODSA4D.md](PAPER_ODSA4D.md). The requested Gemini continuation hit its account quota; the continuation is attributed to Codex.

## Reproduction

```sh
/home/james/.venvs/stochastic/bin/python -m unittest experiments.novel_quant.test_bitspike_generation experiments.novel_quant.test_bitspike_longbench experiments.novel_quant.test_bitspike_gsm8k
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 /home/james/.venvs/stochastic/bin/python experiments/novel_quant/eval_bitspike_generation.py --model qwen25_7b --contexts 4096 16384 --samples 2 --gsm8k 0 --out experiments/novel_quant/results/generation_stress_only_reproduction.json
uv pip install --target /tmp/bitspike-longbench-v1/vendor --no-deps rouge==1.0.1
/home/james/.venvs/stochastic/bin/python experiments/novel_quant/eval_bitspike_longbench.py --prepare-only --download --gpu-head --out /tmp/longbench-plan.json
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 /home/james/.venvs/stochastic/bin/python experiments/novel_quant/eval_bitspike_longbench.py --model qwen25_7b --tasks hotpotqa qasper multi_news passage_count --count 8 --max-context 16384 --gpu-head --out experiments/novel_quant/results/longbench_v1_qwen7b.json
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 /home/james/.venvs/stochastic/bin/python experiments/novel_quant/eval_bitspike_gsm8k.py --model qwen25_7b --count 16 --gpu-head --out experiments/novel_quant/results/gsm8k_chat_qwen7b.json
/home/james/.venvs/stochastic/bin/python experiments/novel_quant/report_bitspike_validation.py
```

Raw data and source hashes are in `experiments/novel_quant/results/`. Resume requires matching protocol and source hashes; use a new output path after changing the harness.

## Actual ODSA export GPU check

Single-matrix actual-export parity: **passed**, 6/6 cases. This includes explicit Snake permutation and equalization processing, and is not a full-model integration or performance result.

![Completed paired subset results](figures/fig24_bitspike_broader_validation.png)

Run state: `experiments/novel_quant/results/validation_run_status.json`. The local finisher refreshes this report at checkpoints and renders the figure only after both benchmark subsets complete.
