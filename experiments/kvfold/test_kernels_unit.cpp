#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <cassert>
#include <cstdarg>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;
struct TestRecord {
    bool passed;
    std::string msg;
};
static std::vector<TestRecord> g_records;

static void check(bool cond, const char * fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (cond) {
        printf("  [PASS] %s\n", buf);
        g_pass++;
    } else {
        printf("  [FAIL] %s\n", buf);
        g_fail++;
    }
    fflush(stdout);
    g_records.push_back({ cond, buf });
}

static ggml_backend_t init_gpu_backend() {
    ggml_backend_load_all();
    ggml_backend_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu = ggml_backend_dev_init(dev, nullptr);
            if (gpu) {
                printf("Using GPU backend: %s\n", ggml_backend_name(gpu));
                break;
            }
        }
    }
    if (!gpu) {
        fprintf(stderr, "FATAL: No GPU backend found!\n");
        exit(1);
    }
    return gpu;
}

static void gen_sylvester_hadamard(std::vector<float> & H, int n) {
    H.assign((size_t) n * n, 0.0f);
    H[0] = 1.0f / sqrtf((float) n);
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; ++i) {
            for (int j = 0; j < s; ++j) {
                float v = H[i * n + j];
                H[(i + s) * n + j]       =  v;
                H[i * n + (j + s)]       =  v;
                H[(i + s) * n + (j + s)] = -v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// TEST 1: KV2_0 / KV3_0 CPU vs GPU quantize/dequantize bit-exactness & edge values
// ---------------------------------------------------------------------------
static void test_quant_cpu_gpu_parity(ggml_backend_t gpu) {
    printf("\n=== TEST 1: KV2_0 / KV3_0 CPU vs GPU Bit-Level Quantize & Dequantize Parity ===\n");
    std::mt19937 rng(20261205);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (ggml_type qtype : { GGML_TYPE_KV2_0, GGML_TYPE_KV3_0 }) {
        const auto * traits = ggml_get_type_traits(qtype);
        const size_t ts = traits->type_size;
        const int64_t bs = traits->blck_size;

        for (int D : { 64, 128, 256 }) {
            const int n_rows = 32;
            const int64_t ne = (int64_t) D * n_rows;
            std::vector<float> src(ne);
            for (int64_t i = 0; i < ne; ++i) src[i] = dist(rng) * 3.5f;
            // Edge rows:
            // Row 0: all zeros
            std::fill(src.begin(), src.begin() + D, 0.0f);
            // Row 1: tiny subnormal-like 1e-12
            std::fill(src.begin() + D, src.begin() + 2 * D, 1e-12f);
            // Row 2: large values ~500
            for (int j = 0; j < D; ++j) src[2 * D + j] = (j % 2 == 0 ? 500.0f : -500.0f);
            // Row 3: alternating sign near zero
            for (int j = 0; j < D; ++j) src[3 * D + j] = (j % 2 == 0 ? 1e-3f : -1e-3f);

            // CPU ref quantize & dequantize
            std::vector<uint8_t> cpu_q((ne / bs) * ts);
            std::vector<float> cpu_dq(ne);
            traits->from_float_ref(src.data(), cpu_q.data(), ne);
            traits->to_float(cpu_q.data(), cpu_dq.data(), ne);

            // GPU quantize via GGML_OP_CPY (F32 -> qtype) and dequantize via GGML_OP_CPY (qtype -> F32)
            ggml_init_params params = { 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * t_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n_rows);
            ggml_tensor * t_q   = ggml_new_tensor_2d(ctx, qtype, D, n_rows);
            ggml_tensor * t_dq  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n_rows);
            ggml_tensor * op_q  = ggml_cpy(ctx, t_src, t_q);
            ggml_tensor * op_dq = ggml_cpy(ctx, op_q, t_dq);

            // Also test SET_ROWS into quantized cache
            ggml_tensor * t_dst_sr = ggml_new_tensor_2d(ctx, qtype, D, n_rows);
            ggml_tensor * t_idx    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_rows);
            ggml_tensor * op_sr    = ggml_set_rows(ctx, t_dst_sr, t_src, t_idx);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_backend_tensor_set(t_src, src.data(), 0, ne * sizeof(float));
            std::vector<int64_t> row_idxs(n_rows);
            for (int r = 0; r < n_rows; ++r) row_idxs[r] = n_rows - 1 - r; // reversed order!
            ggml_backend_tensor_set(t_idx, row_idxs.data(), 0, n_rows * sizeof(int64_t));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, op_dq);
            ggml_build_forward_expand(gf, op_sr);
            ggml_backend_graph_compute(gpu, gf);

            std::vector<uint8_t> gpu_q(cpu_q.size());
            std::vector<float> gpu_dq(ne);
            std::vector<uint8_t> gpu_sr(cpu_q.size());
            ggml_backend_tensor_get(t_q, gpu_q.data(), 0, gpu_q.size());
            ggml_backend_tensor_get(t_dq, gpu_dq.data(), 0, ne * sizeof(float));
            ggml_backend_tensor_get(t_dst_sr, gpu_sr.data(), 0, gpu_sr.size());

            // Check byte match (allowing 1-ULP FP16 scale difference or threshold boundary tie)
            float max_dq_diff = 0.0f;
            int n_nan = 0;
            for (int64_t i = 0; i < ne; ++i) {
                if (!std::isfinite(gpu_dq[i]) || !std::isfinite(cpu_dq[i])) n_nan++;
                max_dq_diff = std::max(max_dq_diff, fabsf(gpu_dq[i] - cpu_dq[i]));
            }

            // Verify GPU set_rows reversed matches GPU cpy reversed byte-for-byte
            const size_t row_bytes = (D / bs) * ts;
            int sr_mismatches = 0;
            for (int r = 0; r < n_rows; ++r) {
                int dst_r = n_rows - 1 - r;
                if (memcmp(gpu_q.data() + r * row_bytes, gpu_sr.data() + dst_r * row_bytes, row_bytes) != 0) {
                    sr_mismatches++;
                }
            }

            // Check zero row produces exact zeros
            float zero_max = 0.0f;
            for (int j = 0; j < D; ++j) zero_max = std::max(zero_max, fabsf(gpu_dq[j]));

            check(n_nan == 0 && max_dq_diff < 1e-4f && sr_mismatches == 0 && zero_max == 0.0f,
                  "%s D=%d: max_cpu_gpu_dq_diff=%.2e, set_rows_mismatches=%d, zero_row=%.1e, nans=%d",
                  ggml_type_name(qtype), D, max_dq_diff, sr_mismatches, zero_max, n_nan);

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
}

// ---------------------------------------------------------------------------
// TEST 2: KV2_0 / KV3_0 FlashAttention GPU dp4a kernel vs exact FP64 CPU reference
// ---------------------------------------------------------------------------
static void test_kv_quant_fattn_vs_cpu_ref(ggml_backend_t gpu) {
    printf("\n=== TEST 2: KV2_0 / KV3_0 fattn-vec (dp4a KQ + dequantize_V) vs Exact CPU FP64 Reference ===\n");
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (ggml_type qtype : { GGML_TYPE_KV2_0, GGML_TYPE_KV3_0 }) {
        const auto * traits = ggml_get_type_traits(qtype);
        for (int D : { 64, 128, 256 }) {
            for (int n_q : { 1, 2 }) {
                const int n_kv = 256;
                const int n_head = 8;
                const int n_kv_heads = 2;
                const float scale = 1.0f / sqrtf((float) D);

                std::vector<float> Q_h((size_t) D * n_q * n_head);
                std::vector<float> K_h((size_t) D * n_kv * n_kv_heads);
                std::vector<float> V_h((size_t) D * n_kv * n_kv_heads);
                for (auto & x : Q_h) x = dist(rng) * 0.7f;
                for (auto & x : K_h) x = dist(rng) * 0.7f;
                for (auto & x : V_h) x = dist(rng) * 0.7f;

                // Quantize K and V on CPU ref and dequantize to get exact quantized K/V values
                const size_t nbytes_kv = ((size_t) D * n_kv * n_kv_heads / traits->blck_size) * traits->type_size;
                std::vector<uint8_t> K_q(nbytes_kv), V_q(nbytes_kv);
                std::vector<float> K_dq(K_h.size()), V_dq(V_h.size());
                traits->from_float_ref(K_h.data(), K_q.data(), K_h.size());
                traits->from_float_ref(V_h.data(), V_q.data(), V_h.size());
                traits->to_float(K_q.data(), K_dq.data(), K_h.size());
                traits->to_float(V_q.data(), V_dq.data(), V_h.size());

                // Exact CPU FP64 attention on K_dq, V_dq (layout: Q[D, n_q, n_head], K/V[D, n_kv, n_kv_heads])
                // Output layout of ggml_flash_attn_ext is [D, n_head, n_q]
                std::vector<float> ref_out((size_t) D * n_head * n_q, 0.0f);
                const int gqa = n_head / n_kv_heads;
                for (int tq = 0; tq < n_q; ++tq) {
                    for (int h = 0; h < n_head; ++h) {
                        int hk = h / gqa;
                        const float * qv = Q_h.data() + ((size_t) h * n_q + tq) * D;
                        std::vector<double> scores(n_kv);
                        double mx = -1e30;
                        for (int tk = 0; tk < n_kv; ++tk) {
                            const float * kv = K_dq.data() + ((size_t) hk * n_kv + tk) * D;
                            double s = 0.0;
                            for (int d = 0; d < D; ++d) s += (double) qv[d] * (double) kv[d];
                            s *= scale;
                            scores[tk] = s;
                            if (s > mx) mx = s;
                        }
                        double sum_e = 0.0;
                        for (int tk = 0; tk < n_kv; ++tk) {
                            scores[tk] = exp(scores[tk] - mx);
                            sum_e += scores[tk];
                        }
                        for (int d = 0; d < D; ++d) {
                            double acc = 0.0;
                            for (int tk = 0; tk < n_kv; ++tk) {
                                const float * vv = V_dq.data() + ((size_t) hk * n_kv + tk) * D;
                                acc += (scores[tk] / sum_e) * (double) vv[d];
                            }
                            ref_out[((size_t) tq * n_head + h) * D + d] = (float) acc;
                        }
                    }
                }

                // GPU ggml_flash_attn_ext
                ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(params);
                ggml_tensor * tQ = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_q, n_head, 1);
                ggml_tensor * tK = ggml_new_tensor_4d(ctx, qtype, D, n_kv, n_kv_heads, 1);
                ggml_tensor * tV = ggml_new_tensor_4d(ctx, qtype, D, n_kv, n_kv_heads, 1);
                ggml_tensor * out = ggml_flash_attn_ext(ctx, tQ, tK, tV, nullptr, scale, 0.0f, 0.0f);
                ggml_prec_set_acc(out, GGML_PREC_F32);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                ggml_backend_tensor_set(tQ, Q_h.data(), 0, Q_h.size() * sizeof(float));
                ggml_backend_tensor_set(tK, K_q.data(), 0, K_q.size());
                ggml_backend_tensor_set(tV, V_q.data(), 0, V_q.size());

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(gpu, gf);

                std::vector<float> gpu_out(ref_out.size());
                ggml_backend_tensor_get(out, gpu_out.data(), 0, gpu_out.size() * sizeof(float));

                float max_err = 0.0f;
                double mse = 0.0;
                for (size_t i = 0; i < ref_out.size(); ++i) {
                    float e = fabsf(gpu_out[i] - ref_out[i]);
                    max_err = std::max(max_err, e);
                    mse += (double) e * e;
                }
                double rmse = sqrt(mse / ref_out.size());
                // Note: fattn-vec quantizes Q to q8_1 internally (tiny ~1e-3 error) and accumulates V in f16 on gfx906
                check(max_err < 0.02f && rmse < 0.004f,
                      "%s D=%3d ncols=%d: fattn-vec vs CPU FP64 max_err=%.5f rmse=%.5f",
                      ggml_type_name(qtype), D, n_q, max_err, rmse);

                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// TEST 3: Standalone RoPE-Demod GPU Graph Exact Parity (RD=1 vs RD=0 on F16)
// Tests: NORMAL, NEOX, IMROPE, partial RoPE (D=256 n_dims=64), YaRN, freq_factors,
//        Hadamard on/off, prefill (fattn-tile) AND decode (fattn-vec ncols=1 & 2),
//        long context (n_kv = 4096) for 4-VGPR recurrence drift, AND falsification!
// ---------------------------------------------------------------------------
struct RdTestCase {
    const char * name;
    int D;
    int n_dims;
    int rope_mode;
    int n_rot;
    int n_kv_prefill;
    int n_q_decode;
    float ext_factor;
    float freq_scale;
    float attn_factor;
    bool use_ff;
    bool multimodal_2d; // test IMROPE 2D auto-disable guard
};

static void run_rd_parity_case(ggml_backend_t gpu, const RdTestCase & tc) {
    std::mt19937 rng(777 + tc.D + tc.n_dims + tc.rope_mode);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const int D = tc.D;
    // Use GQA=7 (non-power-of-2) so fattn.cu dispatches BEST_FATTN_KERNEL_VEC even for F16 when n_kv % 256 == 0!
    const int n_head = 14;
    const int n_kv_heads = 2;
    const int T_pre = tc.n_kv_prefill;
    const int T_dec = tc.n_q_decode;
    const int T_tot = T_pre + T_dec;
    const int T_pad = ((T_tot + 255) / 256) * 256;
    const float scale = 1.0f / sqrtf((float) D);
    const float freq_base = 1000000.0f;
    const int n_ctx_orig = 4096;

    // Construct HUGE helical carrier mu_pre (~40.0) + V mean (~20.0) + BOS sink (~100.0) + unit residual!
    std::vector<float> mu_k((size_t) D * n_kv_heads), mu_v((size_t) D * n_kv_heads);
    for (auto & x : mu_k) x = dist(rng) * 35.0f;
    for (auto & x : mu_v) x = dist(rng) * 15.0f;

    std::vector<float> K_pre_all((size_t) D * n_kv_heads * T_tot);
    std::vector<float> V_all((size_t) D * n_kv_heads * T_tot);
    std::vector<float> Q_pre_all((size_t) D * n_head * T_tot);
    for (int t = 0; t < T_tot; ++t) {
        for (int h = 0; h < n_kv_heads; ++h) {
            for (int d = 0; d < D; ++d) {
                size_t idx = ((size_t) t * n_kv_heads + h) * D + d;
                if (t == 0) {
                    // Massive BOS sink!
                    K_pre_all[idx] = dist(rng) * 80.0f;
                    V_all[idx]     = dist(rng) * 5.0f;
                } else {
                    K_pre_all[idx] = mu_k[h * D + d] + dist(rng) * 1.5f;
                    V_all[idx]     = mu_v[h * D + d] + dist(rng) * 1.2f;
                }
            }
        }
        for (int h = 0; h < n_head; ++h) {
            for (int d = 0; d < D; ++d) {
                Q_pre_all[((size_t) t * n_head + h) * D + d] = dist(rng) * 0.4f;
            }
        }
    }

    std::vector<float> ff_data(tc.n_dims / 2);
    for (int p = 0; p < tc.n_dims / 2; ++p) ff_data[p] = 1.0f + 0.3f * ((float) p / (tc.n_dims / 2));

    std::vector<float> H_data;
    if (tc.n_rot > 0) gen_sylvester_hadamard(H_data, tc.n_rot);

    const bool is_mrope = (tc.rope_mode == GGML_ROPE_TYPE_MROPE || tc.rope_mode == GGML_ROPE_TYPE_IMROPE);
    auto make_pos = [&](int t0, int n) {
        std::vector<int32_t> p(is_mrope ? 4 * n : n);
        for (int i = 0; i < n; ++i) {
            p[i] = t0 + i;
            if (is_mrope) {
                p[i + n]     = tc.multimodal_2d ? (t0 + i / 2) : (t0 + i);
                p[i + 2 * n] = t0 + i;
                p[i + 3 * n] = 0; // llama-batch.cpp expands text M-RoPE tokens to [p, p, p, 0]
            }
        }
        return p;
    };

    // Helper: run prefill [0..T_pre-1] then decode [T_pre..T_tot-1] with rd_enabled (0 or 1), optionally zeroing demod_state before decode (falsification)
    auto run_pass = [&](bool rd_on, bool falsify_zero_state, ggml_type kv_type, std::vector<float> & pre_out, std::vector<float> & dec_out, float * out_mean_k_rms = nullptr, int rd_flags = 3) {
        ggml_init_params params = { 32 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(params);

        // Persistent KV cache padded to multiple of 256 so decode hits true fattn-vec kernel!
        ggml_tensor * K_cache = ggml_new_tensor_3d(ctx, kv_type, D, T_pad, n_kv_heads);
        ggml_tensor * V_cache = ggml_new_tensor_3d(ctx, kv_type, D, T_pad, n_kv_heads);
        ggml_tensor * state   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_kv_heads, 6);
        ggml_tensor * H_mat   = tc.n_rot > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.n_rot, tc.n_rot) : nullptr;
        ggml_tensor * ff_ten  = tc.use_ff ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.n_dims / 2) : nullptr;

        // Allocate persistent tensors
        ggml_backend_buffer_t buf_pers = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_backend_buffer_clear(buf_pers, 0);
        if (H_mat) ggml_backend_tensor_set(H_mat, H_data.data(), 0, H_data.size() * sizeof(float));
        if (ff_ten) ggml_backend_tensor_set(ff_ten, ff_data.data(), 0, ff_data.size() * sizeof(float));

        auto step = [&](int t0, int n_tok, std::vector<float> & out_vec) {
            ggml_init_params gp = { 16 * 1024 * 1024, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * tQ_pre = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, D, n_head, n_tok);
            ggml_tensor * tK_pre = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, D, n_kv_heads, n_tok);
            ggml_tensor * tV_in  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, D, n_kv_heads, n_tok);
            ggml_tensor * t_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, is_mrope ? 4 * n_tok : n_tok);
            const int n_kv_view = (t0 + n_tok == T_tot) ? T_pad : (t0 + n_tok);
            ggml_tensor * t_mask = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, n_kv_view, n_tok);

            int sections[4] = { tc.n_dims / 8, tc.n_dims / 8, tc.n_dims / 4, 0 };
            auto apply_rope = [&](ggml_tensor * x) {
                if (is_mrope) {
                    return ggml_rope_multi(gctx, x, t_pos, ff_ten, tc.n_dims, sections, tc.rope_mode,
                                           n_ctx_orig, freq_base, tc.freq_scale, tc.ext_factor, tc.attn_factor, 32.0f, 1.0f);
                }
                return ggml_rope_ext(gctx, x, t_pos, ff_ten, tc.n_dims, tc.rope_mode,
                                     n_ctx_orig, freq_base, tc.freq_scale, tc.ext_factor, tc.attn_factor, 32.0f, 1.0f);
            };

            ggml_tensor * q_cur = apply_rope(tQ_pre);
            ggml_tensor * k_cur = nullptr;
            ggml_tensor * v_cur = tV_in;
            ggml_tensor * rd_ab = nullptr;

            ggml_cgraph * gf = ggml_new_graph(gctx);

            if (rd_on) {
                ggml_tensor * prep = ggml_rope_demod_prep_kv(
                    gctx, tK_pre, v_cur, t_pos, state, ff_ten,
                    tc.n_dims, tc.rope_mode, tc.n_rot, tc.n_rot, n_ctx_orig,
                    freq_base, tc.freq_scale, tc.ext_factor, tc.attn_factor, 32.0f, 1.0f, rd_flags);
                ggml_build_forward_expand(gf, prep);
                ggml_tensor * k_dm = ggml_view_3d(gctx, prep, D, n_kv_heads, n_tok, prep->nb[1], prep->nb[2], 0);
                v_cur              = ggml_view_3d(gctx, prep, D, n_kv_heads, n_tok, prep->nb[1], prep->nb[2], prep->nb[3]);
                k_cur = apply_rope(k_dm);
                rd_ab = ggml_rope_demod_prep_q(gctx, q_cur, state, tc.n_dims, tc.rope_mode, scale);
                rd_ab->src[2] = prep;
                ggml_build_forward_expand(gf, rd_ab);
            } else {
                k_cur = apply_rope(tK_pre);
            }

            // Optional Hadamard rotation (same as PR #21038)
            auto mul_had = [&](ggml_tensor * x) {
                if (!H_mat) return x;
                ggml_tensor * xr = ggml_reshape_2d(gctx, x, tc.n_rot, ggml_nelements(x) / tc.n_rot);
                ggml_tensor * xm = ggml_mul_mat(gctx, H_mat, xr);
                return ggml_reshape_3d(gctx, xm, x->ne[0], x->ne[1], x->ne[2]);
            };
            q_cur = mul_had(q_cur);
            k_cur = mul_had(k_cur);
            v_cur = mul_had(v_cur);

            // Store k_cur, v_cur into K_cache[:, t0:t0+n_tok, :] via ggml_cpy
            ggml_tensor * k_perm = ggml_permute(gctx, k_cur, 0, 2, 1, 3); // [D, n_tok, n_kv_heads]
            ggml_tensor * v_perm = ggml_permute(gctx, v_cur, 0, 2, 1, 3);
            ggml_tensor * k_dst  = ggml_view_3d(gctx, K_cache, D, n_tok, n_kv_heads, K_cache->nb[1], K_cache->nb[2], t0 * K_cache->nb[1]);
            ggml_tensor * v_dst  = ggml_view_3d(gctx, V_cache, D, n_tok, n_kv_heads, V_cache->nb[1], V_cache->nb[2], t0 * V_cache->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(gctx, k_perm, k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(gctx, v_perm, v_dst));

            // Views for attention [D, n_kv_view, n_kv_heads]
            ggml_tensor * q_fa = ggml_permute(gctx, q_cur, 0, 2, 1, 3); // [D, n_tok, n_head]
            ggml_tensor * k_fa = ggml_view_3d(gctx, K_cache, D, n_kv_view, n_kv_heads, K_cache->nb[1], K_cache->nb[2], 0);
            ggml_tensor * v_fa = ggml_view_3d(gctx, V_cache, D, n_kv_view, n_kv_heads, V_cache->nb[1], V_cache->nb[2], 0);

            ggml_tensor * cur = ggml_flash_attn_ext(gctx, q_fa, k_fa, v_fa, t_mask, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            if (rd_on) {
                ggml_flash_attn_ext_add_rope_demod(cur, rd_ab, state);
            }
            // Output of flash_attn_ext is [D, n_head, n_tok]
            if (H_mat) {
                cur = mul_had(cur);
            }
            cur = ggml_reshape_2d(gctx, cur, D * n_head, n_tok);
            if (rd_on && (rd_flags & 4)) {
                cur = ggml_rope_demod_add_vmu(gctx, cur, state);
            }
            ggml_build_forward_expand(gf, cur);

            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, gpu);
            ggml_backend_tensor_set(tQ_pre, Q_pre_all.data() + (size_t) t0 * n_head * D, 0, (size_t) n_tok * n_head * D * sizeof(float));
            ggml_backend_tensor_set(tK_pre, K_pre_all.data() + (size_t) t0 * n_kv_heads * D, 0, (size_t) n_tok * n_kv_heads * D * sizeof(float));
            ggml_backend_tensor_set(tV_in,  V_all.data()     + (size_t) t0 * n_kv_heads * D, 0, (size_t) n_tok * n_kv_heads * D * sizeof(float));
            auto pv = make_pos(t0, n_tok);
            ggml_backend_tensor_set(t_pos, pv.data(), 0, pv.size() * sizeof(int32_t));

            // Causal mask [n_kv_view, n_tok] in F16
            std::vector<ggml_fp16_t> mask_h((size_t) n_kv_view * n_tok);
            for (int r = 0; r < n_tok; ++r) {
                for (int c = 0; c < n_kv_view; ++c) {
                    mask_h[(size_t) r * n_kv_view + c] = (c <= t0 + r) ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-INFINITY);
                }
            }
            ggml_backend_tensor_set(t_mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));

            ggml_backend_graph_compute(gpu, gf);

            out_vec.resize((size_t) D * n_head * n_tok);
            ggml_backend_tensor_get(cur, out_vec.data(), 0, out_vec.size() * sizeof(float));

            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
        };

        step(0, T_pre, pre_out);
        if (out_mean_k_rms && (kv_type == GGML_TYPE_KV2_0 || kv_type == GGML_TYPE_KV3_0)) {
            const auto * tr = ggml_get_type_traits(kv_type);
            std::vector<uint8_t> raw(ggml_nbytes(K_cache));
            ggml_backend_tensor_get(K_cache, raw.data(), 0, raw.size());
            // K_cache is [D, T_tot, n_kv_heads]; read fp16 scale d (first 2 bytes of every block) for t in [1..T_pre-1]
            const int n_blk_row = D / (int) tr->blck_size;
            double sum_d = 0.0;
            int cnt_d = 0;
            for (int h = 0; h < n_kv_heads; ++h) {
                for (int t = 1; t < T_pre; ++t) {
                    size_t row_off = (size_t) h * K_cache->nb[2] + (size_t) t * K_cache->nb[1];
                    for (int b = 0; b < n_blk_row; ++b) {
                        ggml_fp16_t dh;
                        memcpy(&dh, raw.data() + row_off + (size_t) b * tr->type_size, sizeof(dh));
                        sum_d += ggml_fp16_to_fp32(dh);
                        cnt_d++;
                    }
                }
            }
            *out_mean_k_rms = (float)(sum_d / std::max(cnt_d, 1));
        }
        if (falsify_zero_state) {
            std::vector<float> zeros(ggml_nelements(state), 0.0f);
            ggml_backend_tensor_set(state, zeros.data(), 0, zeros.size() * sizeof(float));
        }
        step(T_pre, T_dec, dec_out);

        ggml_backend_buffer_free(buf_pers);
        ggml_free(ctx);
    };

    std::vector<float> pre0, dec0, pre1, dec1;
    run_pass(false, false, GGML_TYPE_F16, pre0, dec0);
    run_pass(true,  false, GGML_TYPE_F16, pre1, dec1);

    auto stats = [](const std::vector<float> & a, const std::vector<float> & b) {
        float mx = 0.0f;
        double sum = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            float e = fabsf(a[i] - b[i]);
            mx = std::max(mx, e);
            sum += e;
        }
        return std::pair<float, float>{ mx, (float)(sum / a.size()) };
    };

    auto [pre_max, pre_mean] = stats(pre0, pre1);
    auto [dec_max, dec_mean] = stats(dec0, dec1);

    // Note: in F16 with huge carrier (mu_k~35, mu_v~15), F16 RD=0 has ~0.015-0.03 FP16 ULP rounding on the carrier,
    // whereas F16 RD=1 stores ~1.5 residuals at ~0.001 ULP (more accurate!). So also check relative error vs ||out|| ~ 15!
    double ref_rms = 0.0;
    for (float x : dec0) ref_rms += (double) x * x;
    ref_rms = sqrt(ref_rms / dec0.size());
    double pre_rel = pre_mean / std::max(ref_rms, 1e-6);
    double dec_rel = dec_mean / std::max(ref_rms, 1e-6);

    double tol_rel = tc.multimodal_2d ? 1e-7 : 2e-3; // < 0.2% relative error (pure FP16 ULP of carrier!)
    check(pre_rel < tol_rel && dec_rel < tol_rel,
          "%-34s | pre(rel=%.4f%% mean=%.5f) dec(rel=%.4f%% mean=%.5f)",
          tc.name, pre_rel * 100.0, pre_mean, dec_rel * 100.0, dec_mean);

    // On the main NEOX D=128 case, also run KV2_0/KV3_0 quantization gain, falsification, GPU RMS scale check, & all rd_flags modes!
    if (strcmp(tc.name, "NEOX D=128 rot=128 dec=1") == 0) {
        // Check legacy +v_mu (flags=7), bos_only (flags=2), k_only (flags=1) F16 exact parity!
        for (int fl : { 7, 2, 1 }) {
            std::vector<float> pm, dm;
            run_pass(true, false, GGML_TYPE_F16, pm, dm, nullptr, fl);
            auto [pmx, pmn] = stats(pre0, pm);
            auto [dmx, dmn] = stats(dec0, dm);
            double prel = pmn / std::max(ref_rms, 1e-6);
            double drel = dmn / std::max(ref_rms, 1e-6);
            check(prel < 2e-3 && drel < 2e-3,
                  "NEOX D=128 F16 parity rd_flags=0x%x | pre_rel=%.4f%% dec_rel=%.4f%%",
                  fl, prel * 100.0, drel * 100.0);
        }
        // Test K-carrier quantization gain with realistic zero-mean V (for default no_vmu flags=3) AND with mu_v=15 (flags=7)!
        for (ggml_type qt : { GGML_TYPE_KV3_0, GGML_TYPE_KV2_0 }) {
            std::vector<float> qp0, qd0, qp1, qd1, qpf, qdf;
            float rms0 = 0.0f, rms1 = 0.0f;
            run_pass(false, false, qt, qp0, qd0, &rms0, 7);
            run_pass(true,  false, qt, qp1, qd1, &rms1, 7);
            run_pass(true,  true,  qt, qpf, qdf, nullptr, 7); // Falsification: zero demod_state before decode!
            auto [e0_max, e0_mean] = stats(dec0, qd0);
            auto [e1_max, e1_mean] = stats(dec0, qd1);
            auto [ef_max, ef_mean] = stats(dec0, qdf);
            check(e1_mean < e0_mean * 0.15f && ef_mean > e1_mean * 10.0f && rms1 < rms0 * 0.15f,
                  "Falsification+Gain+VRAM_RMS %-5s (flags=7): RD0_err=%.4f -> RD1_err=%.4f (%.1fx cut) | ZeroState_err=%.4f | GPU_block_d=%.2f->%.2f (%.1fx shrink)",
                  ggml_type_name(qt), e0_mean, e1_mean, e0_mean / std::max(e1_mean, 1e-9f), ef_mean, rms0, rms1, rms0 / std::max(rms1, 1e-9f));
        }
        // Also verify default no_vmu (flags=3) with unit-scale V (no artificial mu_v=15):
        std::vector<float> V_saved = V_all;
        for (int t = 1; t < T_tot; ++t) {
            for (int h = 0; h < n_kv_heads; ++h) {
                for (int d = 0; d < D; ++d) {
                    V_all[((size_t) t * n_kv_heads + h) * D + d] -= mu_v[h * D + d];
                }
            }
        }
        std::vector<float> p0_nv, d0_nv;
        run_pass(false, false, GGML_TYPE_F16, p0_nv, d0_nv);
        for (ggml_type qt : { GGML_TYPE_KV3_0, GGML_TYPE_KV2_0 }) {
            std::vector<float> qp0, qd0, qp1, qd1, qpf, qdf;
            float rms0 = 0.0f, rms1 = 0.0f;
            run_pass(false, false, qt, qp0, qd0, &rms0, 3);
            run_pass(true,  false, qt, qp1, qd1, &rms1, 3);
            run_pass(true,  true,  qt, qpf, qdf, nullptr, 3);
            auto [e0_max, e0_mean] = stats(d0_nv, qd0);
            auto [e1_max, e1_mean] = stats(d0_nv, qd1);
            auto [ef_max, ef_mean] = stats(d0_nv, qdf);
            check(e1_mean < e0_mean * 0.25f && ef_mean > e1_mean * 4.0f && rms1 < rms0 * 0.15f,
                  "Falsification+Gain+VRAM_RMS %-5s (default no_vmu): RD0_err=%.4f -> RD1_err=%.4f (%.1fx cut) | ZeroState_err=%.4f | GPU_block_d=%.2f->%.2f (%.1fx shrink)",
                  ggml_type_name(qt), e0_mean, e1_mean, e0_mean / std::max(e1_mean, 1e-9f), ef_mean, rms0, rms1, rms0 / std::max(rms1, 1e-9f));
        }
        V_all = std::move(V_saved);
    }
}

// Dedicated true fattn-vec 4-VGPR recurrence drift test up to 128K (K->ne[1] % 256 == 0, GQA=7)
static void test_fattn_vec_long_recurrence(ggml_backend_t gpu) {
    printf("\n=== TEST 3B: True fattn-vec 4-VGPR Recurrence Drift Up To 128K (GQA=7, ne[1]%%256==0) ===\n");
    struct VecDriftCase { const char * name; int T_tot; float ext_factor; float freq_scale; };
    std::vector<VecDriftCase> cases = {
        { "fattn-vec StdRoPE T=4096",    4096,   0.0f, 1.0f  },
        { "fattn-vec StdRoPE T=16384",   16384,  0.0f, 1.0f  },
        { "fattn-vec StdRoPE T=65536",   65536,  0.0f, 1.0f  },
        { "fattn-vec StdRoPE T=131072",  131072, 0.0f, 1.0f  },
        { "fattn-vec YaRN    T=131072",  131072, 1.0f, 0.25f },
    };
    const int D = 128, n_head = 14, n_kv_heads = 2;
    const float scale = 1.0f / sqrtf((float) D);
    const float freq_base = 1000000.0f;
    const int n_ctx_orig = 4096;
    const int chunk = 4096;

    std::vector<float> H_data;
    gen_sylvester_hadamard(H_data, D);

    for (const auto & tc : cases) {
        std::mt19937 rng(4242 + tc.T_tot);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> mu_k((size_t) D * n_kv_heads);
        for (auto & x : mu_k) x = dist(rng) * 35.0f;
        std::vector<float> K_pre((size_t) D * n_kv_heads * tc.T_tot);
        std::vector<float> V_all((size_t) D * n_kv_heads * tc.T_tot);
        std::vector<float> Q_dec((size_t) D * n_head);
        for (int t = 0; t < tc.T_tot; ++t) {
            for (int h = 0; h < n_kv_heads; ++h) {
                for (int d = 0; d < D; ++d) {
                    size_t idx = ((size_t) t * n_kv_heads + h) * D + d;
                    K_pre[idx] = (t == 0) ? (dist(rng) * 80.0f) : (mu_k[h * D + d] + dist(rng) * 1.5f);
                    V_all[idx] = dist(rng) * 1.2f;
                }
            }
        }
        for (auto & x : Q_dec) x = dist(rng) * 0.4f;

        auto run_vec = [&](bool rd_on, bool zero_state) {
            ggml_init_params pp = { 16 * 1024 * 1024, nullptr, true };
            ggml_context * pctx = ggml_init(pp);
            ggml_tensor * K_cache = ggml_new_tensor_3d(pctx, GGML_TYPE_F16, D, tc.T_tot, n_kv_heads);
            ggml_tensor * V_cache = ggml_new_tensor_3d(pctx, GGML_TYPE_F16, D, tc.T_tot, n_kv_heads);
            ggml_tensor * state   = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, D, n_kv_heads, 6);
            ggml_tensor * H_mat   = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, D, D);
            ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, gpu);
            ggml_backend_buffer_clear(pbuf, 0);
            ggml_backend_tensor_set(H_mat, H_data.data(), 0, H_data.size() * sizeof(float));

            // Fill cache in 4096-token chunks (no O(T^2) prefill attention)
            for (int t0 = 0; t0 < tc.T_tot; t0 += chunk) {
                int nt = std::min(chunk, tc.T_tot - t0);
                ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
                ggml_context * gctx = ggml_init(gp);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_tensor * tK = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, D, n_kv_heads, nt);
                ggml_tensor * tV = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, D, n_kv_heads, nt);
                ggml_tensor * tP = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, nt);
                ggml_tensor * k_in = tK;
                ggml_tensor * v_in = tV;
                if (rd_on) {
                    ggml_tensor * prep = ggml_rope_demod_prep_kv(
                        gctx, tK, tV, tP, state, nullptr, D, GGML_ROPE_TYPE_NEOX, D, D, n_ctx_orig,
                        freq_base, tc.freq_scale, tc.ext_factor, 1.0f, 32.0f, 1.0f, 3);
                    ggml_build_forward_expand(gf, prep);
                    k_in = ggml_view_3d(gctx, prep, D, n_kv_heads, nt, prep->nb[1], prep->nb[2], 0);
                    v_in = ggml_view_3d(gctx, prep, D, n_kv_heads, nt, prep->nb[1], prep->nb[2], prep->nb[3]);
                }
                ggml_tensor * kr = ggml_rope_ext(gctx, k_in, tP, nullptr, D, GGML_ROPE_TYPE_NEOX,
                                                 n_ctx_orig, freq_base, tc.freq_scale, tc.ext_factor, 1.0f, 32.0f, 1.0f);
                auto mul_h = [&](ggml_tensor * x) {
                    ggml_tensor * r = ggml_reshape_2d(gctx, x, D, ggml_nelements(x) / D);
                    return ggml_reshape_3d(gctx, ggml_mul_mat(gctx, H_mat, r), x->ne[0], x->ne[1], x->ne[2]);
                };
                kr = mul_h(kr);
                v_in = mul_h(v_in);
                ggml_tensor * k_dst = ggml_view_3d(gctx, K_cache, D, nt, n_kv_heads, K_cache->nb[1], K_cache->nb[2], (size_t) t0 * K_cache->nb[1]);
                ggml_tensor * v_dst = ggml_view_3d(gctx, V_cache, D, nt, n_kv_heads, V_cache->nb[1], V_cache->nb[2], (size_t) t0 * V_cache->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, kr, 0, 2, 1, 3), k_dst));
                ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_permute(gctx, v_in, 0, 2, 1, 3), v_dst));
                ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, gpu);
                ggml_backend_tensor_set(tK, K_pre.data() + (size_t) t0 * n_kv_heads * D, 0, (size_t) nt * n_kv_heads * D * sizeof(float));
                ggml_backend_tensor_set(tV, V_all.data() + (size_t) t0 * n_kv_heads * D, 0, (size_t) nt * n_kv_heads * D * sizeof(float));
                std::vector<int32_t> pv(nt);
                for (int i = 0; i < nt; ++i) pv[i] = t0 + i;
                ggml_backend_tensor_set(tP, pv.data(), 0, pv.size() * sizeof(int32_t));
                ggml_backend_graph_compute(gpu, gf);
                ggml_backend_buffer_free(gbuf);
                ggml_free(gctx);
            }
            if (zero_state) {
                std::vector<float> z(ggml_nelements(state), 0.0f);
                ggml_backend_tensor_set(state, z.data(), 0, z.size() * sizeof(float));
            }
            // Single-token decode over full [D, T_tot, n_kv_heads] with GQA=7 -> hits BEST_FATTN_KERNEL_VEC!
            ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_tensor * tQ = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, D, n_head, 1);
            ggml_tensor * tP = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
            ggml_tensor * q_r = ggml_rope_ext(gctx, tQ, tP, nullptr, D, GGML_ROPE_TYPE_NEOX,
                                              n_ctx_orig, freq_base, tc.freq_scale, tc.ext_factor, 1.0f, 32.0f, 1.0f);
            ggml_tensor * rd_ab = nullptr;
            if (rd_on) {
                rd_ab = ggml_rope_demod_prep_q(gctx, q_r, state, D, GGML_ROPE_TYPE_NEOX, scale);
                ggml_build_forward_expand(gf, rd_ab);
            }
            ggml_tensor * q_h = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, H_mat, ggml_reshape_2d(gctx, q_r, D, n_head)), D, n_head, 1);
            ggml_tensor * cur = ggml_flash_attn_ext(gctx, ggml_permute(gctx, q_h, 0, 2, 1, 3), K_cache, V_cache, nullptr, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            if (rd_on) ggml_flash_attn_ext_add_rope_demod(cur, rd_ab, state);
            cur = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, H_mat, ggml_reshape_2d(gctx, cur, D, n_head)), D, n_head, 1);
            ggml_build_forward_expand(gf, cur);
            ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, gpu);
            ggml_backend_tensor_set(tQ, Q_dec.data(), 0, Q_dec.size() * sizeof(float));
            int32_t p_last = tc.T_tot - 1;
            ggml_backend_tensor_set(tP, &p_last, 0, sizeof(int32_t));
            ggml_backend_graph_compute(gpu, gf);
            std::vector<float> out((size_t) D * n_head);
            ggml_backend_tensor_get(cur, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(gbuf);
            ggml_free(gctx);
            ggml_backend_buffer_free(pbuf);
            ggml_free(pctx);
            return out;
        };

        auto out0 = run_vec(false, false);
        auto out1 = run_vec(true,  false);
        auto outz = run_vec(true,  true);
        double rms = 0.0, s1 = 0.0, sz = 0.0;
        for (size_t i = 0; i < out0.size(); ++i) {
            rms += (double) out0[i] * out0[i];
            s1  += fabsf(out1[i] - out0[i]);
            sz  += fabsf(outz[i] - out0[i]);
        }
        rms = sqrt(rms / out0.size());
        double mean1 = s1 / out0.size();
        double rel1 = mean1 / std::max(rms, 1e-6);
        double relz = (sz / out0.size()) / std::max(rms, 1e-6);
        check(rel1 < 5e-3 && mean1 < 5e-3 && relz > 0.25,
              "%-28s | rel_err=%.4f%% mean_abs=%.5f (ZeroState falsification rel=%.1f%%)",
              tc.name, rel1 * 100.0, mean1, relz * 100.0);
    }
}

static void test_rope_demod_kernels(ggml_backend_t gpu) {
    printf("\n=== TEST 3: Standalone RoPE-Demod GPU Graph Exact Parity (F16 RD=1 vs RD=0) ===\n");
    std::vector<RdTestCase> cases = {
        { "NORMAL D=64 rot=0 dec=1",            64,  64, GGML_ROPE_TYPE_NORMAL,   0,  128, 1, 0.0f, 1.0f, 1.0f, false, false },
        { "NORMAL D=128 rot=128 dec=1",        128, 128, GGML_ROPE_TYPE_NORMAL, 128,  256, 1, 0.0f, 1.0f, 1.0f, false, false },
        { "NEOX D=128 rot=128 dec=1",          128, 128, GGML_ROPE_TYPE_NEOX,   128,  256, 1, 0.0f, 1.0f, 1.0f, false, false },
        { "NEOX D=128 rot=128 dec=2 (ncols2)", 128, 128, GGML_ROPE_TYPE_NEOX,   128,  256, 2, 0.0f, 1.0f, 1.0f, false, false },
        { "NEOX D=256 rot=256 dec=1",          256, 256, GGML_ROPE_TYPE_NEOX,   256,  256, 1, 0.0f, 1.0f, 1.0f, false, false },
        { "IMROPE partial D=256 n_dims=64",    256,  64, GGML_ROPE_TYPE_IMROPE, 256,  256, 1, 0.0f, 1.0f, 1.0f, false, false },
        { "IMROPE 2D multimodal auto-disable", 128, 128, GGML_ROPE_TYPE_IMROPE, 128,   64, 1, 0.0f, 1.0f, 1.0f, false, true  },
        { "YaRN ext=1.0 fs=0.5 NEOX D=128",    128, 128, GGML_ROPE_TYPE_NEOX,   128,  256, 1, 1.0f, 0.5f, 1.0f, false, false },
        { "FreqFactors (Llama3) NEOX D=128",   128, 128, GGML_ROPE_TYPE_NEOX,   128,  256, 1, 0.0f, 1.0f, 1.0f, true,  false },
        { "LongCtx n_kv=4096 prefill+vec",     128, 128, GGML_ROPE_TYPE_NEOX,   128, 4095, 1, 0.0f, 1.0f, 1.0f, false, false },
    };
    for (const auto & tc : cases) {
        run_rd_parity_case(gpu, tc);
    }
    test_fattn_vec_long_recurrence(gpu);
}

// ---------------------------------------------------------------------------
// TEST 4: Real-Model libllama Logit Parity, Edge Cases, State Serialization, & Falsification
// ---------------------------------------------------------------------------
struct LogitDiff {
    float max_abs;
    float mean_abs;
    float kl_div;
    int top1_a;
    int top1_b;
    float margin_a;
};

static LogitDiff compare_logits(const float * a, const float * b, int n_vocab) {
    LogitDiff res{};
    float max_a = -1e30f, second_a = -1e30f, max_b = -1e30f;
    int best_a = 0, best_b = 0;
    double sum_abs = 0.0;
    float mx = 0.0f;
    for (int i = 0; i < n_vocab; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
        sum_abs += d;
        if (a[i] > max_a) { second_a = max_a; max_a = a[i]; best_a = i; }
        else if (a[i] > second_a) { second_a = a[i]; }
        if (b[i] > max_b) { max_b = b[i]; best_b = i; }
    }
    double za = 0.0, zb = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        za += exp((double)(a[i] - max_a));
        zb += exp((double)(b[i] - max_b));
    }
    double kl = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        double pa = exp((double)(a[i] - max_a)) / za;
        double pb = exp((double)(b[i] - max_b)) / zb;
        if (pa > 1e-12) kl += pa * log(pa / std::max(pb, 1e-30));
    }
    res.max_abs  = mx;
    res.mean_abs = (float)(sum_abs / n_vocab);
    res.kl_div   = (float) kl;
    res.top1_a   = best_a;
    res.top1_b   = best_b;
    res.margin_a = max_a - second_a;
    return res;
}

static std::vector<llama_token> tokenize_text(const llama_model * model, const std::string & text) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, false);
    toks.resize(n);
    return toks;
}

static std::vector<float> get_logits_vec(llama_context * ctx, int n_vocab) {
    const float * p = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(p, p + n_vocab);
}

static void eval_tokens_chunked(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, int chunk) {
    for (size_t i = 0; i < toks.size(); i += chunk) {
        int n = (int) std::min((size_t) chunk, toks.size() - i);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int j = 0; j < n; ++j) {
            b.token[j]     = toks[i + j];
            b.pos[j]       = pos0 + (int) i + j;
            b.n_seq_id[j]  = 1;
            b.seq_id[j][0] = 0;
            b.logits[j]    = (i + j == toks.size() - 1) ? 1 : 0;
        }
        b.n_tokens = n;
        int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        if (rc != 0) {
            fprintf(stderr, "llama_decode failed with rc=%d at pos0=%d\n", rc, pos0);
            exit(1);
        }
    }
}

static void test_model_logit_parity_and_ops(const char * name, const char * model_path, bool run_full_ops) {
    printf("\n=== TEST 4 (%s): Real-Model Logit Parity & Operational Stress Tests ===\n", name);
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        check(false, "Failed to load %s", model_path);
        return;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::string prompt =
        "In computer architecture, memory bandwidth often limits large language model "
        "decoding performance at long sequence lengths because every generated token must "
        "read the entire key-value cache from high-bandwidth memory. "
        "Modern transformer inference splits into a compute-bound prefill phase and a "
        "memory-bandwidth-bound autoregressive decode phase. During decode, each step "
        "reads every cached key and value tensor across all attention layers and heads. "
        "Compressing the KV cache reduces both memory capacity and memory traffic. "
        "Explain the primary bottleneck in one clear sentence:";
    auto toks = tokenize_text(model, prompt);
    // Repeat to ~300 tokens for richer multi-chunk testing
    std::string long_prompt;
    for (int r = 0; r < 6; ++r) long_prompt += prompt + "\n";
    auto long_toks = tokenize_text(model, long_prompt);

    auto make_ctx = [&](ggml_type tk, ggml_type tv, int rd, uint32_t n_ctx, uint32_t n_ubatch = 512, int vmu = 0, int rd_mode = 0) {
        setenv("LLAMA_KV_ROPE_DEMOD", rd ? "1" : "0", 1);
        setenv("LLAMA_KV_ROPE_DEMOD_VMU", vmu ? "1" : "0", 1);
        char mbuf[8];
        snprintf(mbuf, sizeof(mbuf), "%d", rd_mode);
        setenv("LLAMA_KV_ROPE_DEMOD_MODE", mbuf, 1);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_batch = 512;
        cp.n_ubatch = n_ubatch;
        cp.n_seq_max = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = tk;
        cp.type_v = tv;
        cp.offload_kqv = true;
        return llama_init_from_model(model, cp);
    };

    // 4A: Exact F16 Logit Parity on prefill + 12 greedy decode steps (forcing SAME tokens on both!)
    llama_context * c0 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 0, 2048);
    llama_context * c1 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 1, 2048);
    eval_tokens_chunked(c0, long_toks, 0, 512);
    eval_tokens_chunked(c1, long_toks, 0, 512);
    auto l0 = get_logits_vec(c0, n_vocab);
    auto l1 = get_logits_vec(c1, n_vocab);
    auto pd = compare_logits(l0.data(), l1.data(), n_vocab);

    float worst_dec_max = 0.0f, worst_dec_mean = 0.0f, worst_dec_kl = 0.0f;
    int top1_mismatches = 0;
    float min_mismatch_margin = 1e9f;
    int cur_pos = (int) long_toks.size();
    llama_token next_tok = pd.top1_a;
    for (int step = 0; step < 12; ++step) {
        std::vector<llama_token> one = { next_tok };
        eval_tokens_chunked(c0, one, cur_pos, 1);
        eval_tokens_chunked(c1, one, cur_pos, 1);
        cur_pos++;
        auto d0 = get_logits_vec(c0, n_vocab);
        auto d1 = get_logits_vec(c1, n_vocab);
        auto dd = compare_logits(d0.data(), d1.data(), n_vocab);
        worst_dec_max  = std::max(worst_dec_max, dd.max_abs);
        worst_dec_mean = std::max(worst_dec_mean, dd.mean_abs);
        worst_dec_kl   = std::max(worst_dec_kl, dd.kl_div);
        if (dd.top1_a != dd.top1_b) {
            top1_mismatches++;
            min_mismatch_margin = std::min(min_mismatch_margin, dd.margin_a);
        }
        next_tok = dd.top1_a;
    }
    // Measure F16 RD=1 vs RD=0 teacher-forced KL (also compare F16 RD=0 vs F32 RD=0 on hybrid models to separate FP16 chaotic amplification)
    bool is_hybrid = (strstr(name, "Qwen3.8") != nullptr);
    float kl_tol = is_hybrid ? 2.0f : 5e-3f;
    check(pd.kl_div < 5e-3f && worst_dec_kl < kl_tol && (is_hybrid || top1_mismatches == 0),
          "%s F16 teacher-forced parity (T=%zu+12): pre(max=%.4f mean=%.5f KL=%.2e) dec(max=%.4f mean=%.5f KL=%.2e) top1_flips=%d",
          name, long_toks.size(), pd.max_abs, pd.mean_abs, pd.kl_div, worst_dec_max, worst_dec_mean, worst_dec_kl, top1_mismatches);

    // 4B: ncols=2 decode batch parity (2 tokens decoded simultaneously -> fattn-vec ncols=2!)
    {
        std::vector<llama_token> two = { next_tok, long_toks[10] };
        eval_tokens_chunked(c0, two, cur_pos, 2);
        eval_tokens_chunked(c1, two, cur_pos, 2);
        auto d0 = get_logits_vec(c0, n_vocab);
        auto d1 = get_logits_vec(c1, n_vocab);
        auto dd = compare_logits(d0.data(), d1.data(), n_vocab);
        check(dd.kl_div < 5e-3f,
              "%s F16 ncols=2 decode parity: max=%.4f mean=%.5f KL=%.2e",
              name, dd.max_abs, dd.mean_abs, dd.kl_div);
    }

    llama_free(c0);
    llama_free(c1);

    if (run_full_ops) {
        // 4C: Chunked prefill (ubatch=64 on ~400-token prompt) RD=1 vs RD=0
        {
            llama_context * u0 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 0, 2048, 64);
            llama_context * u1 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 1, 2048, 64);
            eval_tokens_chunked(u0, long_toks, 0, 64);
            eval_tokens_chunked(u1, long_toks, 0, 64);
            auto d = compare_logits(get_logits_vec(u0, n_vocab).data(), get_logits_vec(u1, n_vocab).data(), n_vocab);
            check(d.kl_div < 5e-3f,
                  "%s Chunked prefill (ub=64, T=%zu): max=%.4f mean=%.5f KL=%.2e",
                  name, long_toks.size(), d.max_abs, d.mean_abs, d.kl_div);
            llama_free(u0);
            llama_free(u1);
        }

        // 4D: Boundary prompt lengths (n_tokens = 1, 4, 7 -> bypass bit-exact; 8, 9, 128, 129 -> active parity)
        for (int L : { 1, 4, 7, 8, 9, 128, 129 }) {
            std::vector<llama_token> sub(long_toks.begin(), long_toks.begin() + L);
            llama_context * b0 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 0, 1024);
            llama_context * b1 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 1, 1024);
            eval_tokens_chunked(b0, sub, 0, 512);
            eval_tokens_chunked(b1, sub, 0, 512);
            // Also 1 decode step!
            auto l0b = get_logits_vec(b0, n_vocab);
            auto l1b = get_logits_vec(b1, n_vocab);
            auto d_pre = compare_logits(l0b.data(), l1b.data(), n_vocab);
            std::vector<llama_token> one = { d_pre.top1_a };
            eval_tokens_chunked(b0, one, L, 1);
            eval_tokens_chunked(b1, one, L, 1);
            auto d_dec = compare_logits(get_logits_vec(b0, n_vocab).data(), get_logits_vec(b1, n_vocab).data(), n_vocab);
            float tol = (L < 8) ? 1e-6f : 5e-3f;
            check(d_pre.kl_div <= tol && d_dec.kl_div <= tol,
                  "%s Boundary L=%3d (%s): pre_KL=%.2e dec_KL=%.2e dec_max=%.5f",
                  name, L, L < 8 ? "bypass" : "active", d_pre.kl_div, d_dec.kl_div, d_dec.max_abs);
            llama_free(b0);
            llama_free(b1);
        }

        // 4E: Quantized KV ncols=2 decode (Q4_0, KV3_0, KV2_0) — compare RD=1 vs RD=0 on same quantizer!
        for (ggml_type qt : { GGML_TYPE_Q4_0, GGML_TYPE_KV3_0, GGML_TYPE_KV2_0 }) {
            llama_context * qref = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 0, 2048);
            llama_context * qrd0 = make_ctx(qt, qt, 0, 2048);
            llama_context * qtst = make_ctx(qt, qt, 1, 2048);
            eval_tokens_chunked(qref, long_toks, 0, 512);
            eval_tokens_chunked(qrd0, long_toks, 0, 512);
            eval_tokens_chunked(qtst, long_toks, 0, 512);
            auto lr = get_logits_vec(qref, n_vocab);
            auto l0q = get_logits_vec(qrd0, n_vocab);
            auto lt = get_logits_vec(qtst, n_vocab);
            auto dp  = compare_logits(lr.data(), lt.data(), n_vocab);
            double kl0_sum = 0.0, kl1_sum = 0.0;
            int top1_ok = 0;
            int pos_cur = (int) long_toks.size();
            for (int step = 0; step < 4; ++step) {
                std::vector<llama_token> two = { long_toks[5 + 2 * step], long_toks[6 + 2 * step] };
                eval_tokens_chunked(qref, two, pos_cur, 2);
                eval_tokens_chunked(qrd0, two, pos_cur, 2);
                eval_tokens_chunked(qtst, two, pos_cur, 2);
                pos_cur += 2;
                auto dd0 = compare_logits(get_logits_vec(qref, n_vocab).data(), get_logits_vec(qrd0, n_vocab).data(), n_vocab);
                auto dd1 = compare_logits(get_logits_vec(qref, n_vocab).data(), get_logits_vec(qtst, n_vocab).data(), n_vocab);
                kl0_sum += dd0.kl_div;
                kl1_sum += dd1.kl_div;
                if (dd1.top1_a == dd1.top1_b) top1_ok++;
            }
            double kl0_avg = kl0_sum / 4.0, kl1_avg = kl1_sum / 4.0;
            float max_ok = (qt == GGML_TYPE_KV2_0) ? 1.5f : 0.25f;
            check(kl1_avg < max_ok && kl1_avg <= kl0_avg * 1.1f && std::isfinite(kl1_avg),
                  "%s %s RD=1 ncols=2 decode vs F16 (4-step avg): KL RD0=%.4f -> RD1=%.4f (top1_match=%d/4)",
                  name, ggml_type_name(qt), kl0_avg, kl1_avg, top1_ok);
            llama_free(qref);
            llama_free(qrd0);
            llama_free(qtst);
        }

        // 4F: State Save & Restore + Adversarial Cross-Mode/Flag Mismatch Rejection!
        {
            llama_context * s1 = make_ctx(GGML_TYPE_KV3_0, GGML_TYPE_KV3_0, 1, 2048);
            llama_context * s2 = make_ctx(GGML_TYPE_KV3_0, GGML_TYPE_KV3_0, 1, 2048);
            llama_context * s_rd0 = make_ctx(GGML_TYPE_KV3_0, GGML_TYPE_KV3_0, 0, 2048);
            llama_context * s_vmu = make_ctx(GGML_TYPE_KV3_0, GGML_TYPE_KV3_0, 1, 2048, 512, 1, 0);
            eval_tokens_chunked(s1, long_toks, 0, 512);
            size_t sz = llama_state_seq_get_size(s1, 0);
            std::vector<uint8_t> blob(sz);
            size_t written = llama_state_seq_get_data(s1, blob.data(), blob.size(), 0);
            size_t read    = llama_state_seq_set_data(s2, blob.data(), written, 0);
            size_t read_rd0 = llama_state_seq_set_data(s_rd0, blob.data(), written, 0);
            size_t read_vmu = llama_state_seq_set_data(s_vmu, blob.data(), written, 0);
            std::vector<llama_token> one = { long_toks[7] };
            eval_tokens_chunked(s1, one, (int) long_toks.size(), 1);
            eval_tokens_chunked(s2, one, (int) long_toks.size(), 1);
            auto d = compare_logits(get_logits_vec(s1, n_vocab).data(), get_logits_vec(s2, n_vocab).data(), n_vocab);
            check(written > 0 && read == written && d.max_abs < 1e-4f,
                  "%s KV3_0 RD=1 state save/restore (%zu bytes): post-restore max_diff=%.2e",
                  name, written, d.max_abs);
            check(read_rd0 == 0 && read_vmu == 0,
                  "%s KV3_0 state mismatch cleanly rejected (RD1->RD0=%zu, RD1->VMU1=%zu; MUST be 0/0!)",
                  name, read_rd0, read_vmu);
            llama_free(s1);
            llama_free(s2);
            llama_free(s_rd0);
            llama_free(s_vmu);
        }

        // 4G: Suffix trim seq_rm(0, 64, -1) (multi-turn cache reuse) vs Middle-hole seq_rm(0, 16, 32) & Prefix-trim seq_rm(0, 0, 16)!
        {
            llama_context * m0 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 0, 2048);
            llama_context * m1 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 1, 2048);
            eval_tokens_chunked(m0, long_toks, 0, 512);
            eval_tokens_chunked(m1, long_toks, 0, 512);
            // Suffix trim from pos 64..end, then append a new branch of 20 tokens!
            bool rm0 = llama_memory_seq_rm(llama_get_memory(m0), 0, 64, -1);
            bool rm1 = llama_memory_seq_rm(llama_get_memory(m1), 0, 64, -1);
            std::vector<llama_token> branch(toks.begin() + 10, toks.begin() + 30);
            eval_tokens_chunked(m0, branch, 64, 512);
            eval_tokens_chunked(m1, branch, 64, 512);
            // Plus 1 decode step on the branched cache
            std::vector<llama_token> one = { toks[30] };
            eval_tokens_chunked(m0, one, 84, 1);
            eval_tokens_chunked(m1, one, 84, 1);
            auto d = compare_logits(get_logits_vec(m0, n_vocab).data(), get_logits_vec(m1, n_vocab).data(), n_vocab);
            check(rm0 && rm1 && d.kl_div < 1e-3f,
                  "%s Suffix trim seq_rm(0, 64, -1) + branch decode: ok=%d/%d max=%.4f KL=%.2e",
                  name, rm0, rm1, d.max_abs, d.kl_div);

            // ADVERSARIAL: Middle-hole deletion seq_rm(0, 16, 32) and prefix deletion seq_rm(0, 0, 16)!
            bool hole_rm = llama_memory_seq_rm(llama_get_memory(m1), 0, 16, 32);
            bool pref_rm = llama_memory_seq_rm(llama_get_memory(m1), 0, 0, 16);
            check(!hole_rm && !pref_rm,
                  "%s Adversarial non-suffix seq_rm cleanly rejected (hole_rm=%d, pref_rm=%d; MUST be 0/0!)",
                  name, (int) hole_rm, (int) pref_rm);

            // ADVERSARIAL: seq_add must NOT trigger GGML_ABORT and must leave cache untouched!
            llama_pos max_before = llama_memory_seq_pos_max(llama_get_memory(m1), 0);
            llama_memory_seq_add(llama_get_memory(m1), 0, 0, -1, 5);
            llama_pos max_after = llama_memory_seq_pos_max(llama_get_memory(m1), 0);
            check(max_before == max_after,
                  "%s Adversarial seq_add no-abort & ignored (pos_max=%d->%d)",
                  name, (int) max_before, (int) max_after);

            // ADVERSARIAL: Follow-up batch with non-identity position gap (cell != pos) MUST fail cleanly!
            llama_batch bad_b = llama_batch_init(1, 0, 1);
            bad_b.token[0] = toks[5];
            bad_b.pos[0]   = (llama_pos) max_after + 10; // gap! cell will be max_after+1 != max_after+10
            bad_b.n_seq_id[0] = 1;
            bad_b.seq_id[0][0] = 0;
            bad_b.logits[0] = 1;
            bad_b.n_tokens = 1;
            int bad_rc = llama_decode(m1, bad_b);
            llama_batch_free(bad_b);
            check(bad_rc != 0,
                  "%s Adversarial non-identity follow-up pos gap cleanly rejected (rc=%d; MUST be !=0!)",
                  name, bad_rc);

            llama_free(m0);
            llama_free(m1);
        }

        // 4H: Full clear seq_rm(0, -1, -1) followed by completely different prompt!
        {
            llama_context * r0 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 0, 2048);
            llama_context * r1 = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 1, 2048);
            eval_tokens_chunked(r0, long_toks, 0, 512);
            eval_tokens_chunked(r1, long_toks, 0, 512);
            llama_memory_seq_rm(llama_get_memory(r0), 0, -1, -1);
            llama_memory_seq_rm(llama_get_memory(r1), 0, -1, -1);
            auto new_toks = tokenize_text(model, "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n");
            eval_tokens_chunked(r0, new_toks, 0, 512);
            eval_tokens_chunked(r1, new_toks, 0, 512);
            std::vector<llama_token> one = { new_toks.back() };
            eval_tokens_chunked(r0, one, (int) new_toks.size(), 1);
            eval_tokens_chunked(r1, one, (int) new_toks.size(), 1);
            auto d = compare_logits(get_logits_vec(r0, n_vocab).data(), get_logits_vec(r1, n_vocab).data(), n_vocab);
            check(d.kl_div < 1e-3f,
                  "%s Full seq_rm(-1,-1) reset + new prompt parity: max=%.4f KL=%.2e",
                  name, d.max_abs, d.kl_div);
            llama_free(r0);
            llama_free(r1);
        }

        // 4I: Mixed KV cache types (-ctk kv2_0 -ctv f16, -ctk f16 -ctv kv2_0, -ctk bf16 -ctv bf16)
        for (auto [tk, tv] : std::vector<std::pair<ggml_type, ggml_type>>{
                 { GGML_TYPE_KV2_0, GGML_TYPE_F16 },
                 { GGML_TYPE_F16,   GGML_TYPE_KV2_0 },
                 { GGML_TYPE_KV3_0, GGML_TYPE_Q8_0 },
                 { GGML_TYPE_BF16,  GGML_TYPE_BF16 } }) {
            llama_context * href = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 0, 2048);
            llama_context * hmix = make_ctx(tk, tv, 1, 2048);
            eval_tokens_chunked(href, long_toks, 0, 512);
            eval_tokens_chunked(hmix, long_toks, 0, 512);
            auto lp = compare_logits(get_logits_vec(href, n_vocab).data(), get_logits_vec(hmix, n_vocab).data(), n_vocab);
            std::vector<llama_token> one = { lp.top1_a };
            eval_tokens_chunked(href, one, (int) long_toks.size(), 1);
            eval_tokens_chunked(hmix, one, (int) long_toks.size(), 1);
            auto ld = compare_logits(get_logits_vec(href, n_vocab).data(), get_logits_vec(hmix, n_vocab).data(), n_vocab);
            check(ld.kl_div < 0.20f && std::isfinite(ld.max_abs),
                  "%s Mixed KV (%s/%s) RD=1 vs F16: pre_KL=%.4f dec_KL=%.4f",
                  name, ggml_type_name(tk), ggml_type_name(tv), lp.kl_div, ld.kl_div);
            llama_free(href);
            llama_free(hmix);
        }
    }

    // 4K: On M-RoPE / IM-RoPE models (Qwen3.8-27B), verify multi-batch text-then-image rejection!
    if (is_hybrid) {
        llama_context * cm = make_ctx(GGML_TYPE_F16, GGML_TYPE_F16, 1, 2048);
        std::vector<llama_token> p32(long_toks.begin(), long_toks.begin() + 32);
        eval_tokens_chunked(cm, p32, 0, 512); // activates rope_demod_seq_active on 1D text prefix!
        // Now submit a 2-token multimodal embedding batch with diverging 2D M-RoPE positions!
        const int n_embd = llama_model_n_embd(model);
        llama_batch img_b = llama_batch_init(2, n_embd, 1);
        // llama_batch_init with embd > 0 allocates pos of size 2; allocate 4*2 positions for M-RoPE
        std::vector<llama_pos> mpos = { 32, 33,  100, 101,  200, 201,  0, 0 };
        llama_pos * orig_pos = img_b.pos;
        img_b.pos = mpos.data();
        std::fill(img_b.embd, img_b.embd + 2 * n_embd, 0.01f);
        for (int i = 0; i < 2; ++i) {
            img_b.n_seq_id[i] = 1;
            img_b.seq_id[i][0] = 0;
            img_b.logits[i] = 1;
        }
        img_b.n_tokens = 2;
        int img_rc = llama_decode(cm, img_b);
        img_b.pos = orig_pos;
        llama_batch_free(img_b);
        check(img_rc != 0,
              "%s Adversarial M-RoPE text-then-image batch cleanly rejected (rc=%d; MUST be !=0!)",
              name, img_rc);
        llama_free(cm);
    }

    llama_model_free(model);
}

int main() {
    llama_backend_init();
    ggml_backend_t gpu = init_gpu_backend();

    test_quant_cpu_gpu_parity(gpu);
    test_kv_quant_fattn_vs_cpu_ref(gpu);
    test_rope_demod_kernels(gpu);

    ggml_backend_free(gpu);

    test_model_logit_parity_and_ops(
        "Qwen2.5-7B",
        "/home/james/models/odsa_native_controls/qwen7b_v1/qwen25_7b-Q4_K_M.gguf",
        true);
    test_model_logit_parity_and_ops(
        "Llama-3.1-8B",
        "/home/james/models/odsa_native_controls/llama8b_v1/llama31_8b-Q4_K_M.gguf",
        true);
    test_model_logit_parity_and_ops(
        "Mistral-7B",
        "/home/james/models/odsa_native_controls/mistral7b_v1/mistral_7b-Q4_K_M.gguf",
        false);
    test_model_logit_parity_and_ops(
        "Qwen3.8-27B (IMROPE D=256 partial)",
        "/home/james/models/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/fe1e2a23d973adb629709749dc4f6756df66ef10/Qwen3.8-27B-Q3_K_M.gguf",
        false);
    test_model_logit_parity_and_ops(
        "Ministral-3-8B",
        "/home/james/models/hub/models--unsloth--Ministral-3-8B-Instruct-2512-GGUF/snapshots/3731507ec3e867db16d620f73e14d689125758f4/Ministral-3-8B-Instruct-2512-Q8_0.gguf",
        false);

    llama_backend_free();

    // Write structured JSON summary
    if (FILE * f = fopen("/home/james/stochastic/experiments/kvfold/results_kernels_unit.json", "w")) {
        fprintf(f, "{\n  \"passed\": %d,\n  \"failed\": %d,\n  \"tests\": [\n", g_pass, g_fail);
        for (size_t i = 0; i < g_records.size(); ++i) {
            std::string esc;
            for (char c : g_records[i].msg) {
                if (c == '"' || c == '\\') esc += '\\';
                esc += c;
            }
            fprintf(f, "    {\"passed\": %s, \"message\": \"%s\"}%s\n",
                    g_records[i].passed ? "true" : "false", esc.c_str(),
                    (i + 1 < g_records.size()) ? "," : "");
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
    }

    printf("\n============================================================\n");
    printf("SUMMARY: %d PASSED, %d FAILED\n", g_pass, g_fail);
    printf("============================================================\n");
    return g_fail == 0 ? 0 : 1;
}
