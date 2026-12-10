/*
 * VerifOpt V11 — Production IEEE-754 Fused CUDA Kernel Library (`verifopt_cuda.cu`)
 *
 * STRICT IEEE-754 PARITY RULE:
 *   MUST be compiled WITHOUT `--use_fast_math`!
 *   - Uses `rintf` (IEEE round-to-nearest-even, exact match to `torch.round`)
 *   - Uses `truncf` (exact match to `torch.trunc`)
 *   - Uses exact right=False bucketize count `sum(x > mids[m])`
 *   - Uses `__half2float(__float2half_rn(clamp(x, -65504, 65504)))` for FP16 scales
 *   - Warp-uniform zero-change & acceptance gates (`dL < -1e-12f`) proved in Why3
 *
 * Exports (extern "C"):
 *   1. verifopt_cuda_version           : API/ABI version check
 *   2. verifopt_fused_sb_ldlq_256      : 1-warp=1-row 4-col Schur-LDLQ (affine/sym/q4_0/lut, B<=256)
 *   3. verifopt_fused_sb_cd4_256       : 1-warp=1-row 4-col H_{4x4}^{-1} Block CD (affine/sym/q4_0/lut, B<=256)
 *   4. verifopt_fused_32blk_coupled    : 1-warp=1-row C-candidate 32-elem Schur-LDLQ & Coupled CD (MXFP4/Q4_0/IQ4_NL)
 *   5. verifopt_fused_32elem_multiclip : 1-warp=1-block 32-elem 5-clip x 2-sign x 2-LS / E8M0 sim & base fit
 *   6. verifopt_fused_iq3_4d_argmax    : Shared-memory 4D codebook argmax (IQ3_S 512x4 & IQ3_XXS 256x4), zero 8GB temp!
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#ifdef _WIN32
#define VO_EXPORT extern "C" __declspec(dllexport)
#else
#define VO_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int VO_CUDA_ABI_VERSION = 1200;

/* Quantizer kinds matching src/cuda_fused_ops.py */
static constexpr int KIND_AFFINE     = 0;  /* q4_K, q5_K: round((w + ml) * inv_dl) in [0, qhi], qval = dl * q - ml */
static constexpr int KIND_SYM        = 1;  /* q6_K, q8_0: round(w * inv_dl) in [qlo, qhi], qval = dl * q */
static constexpr int KIND_Q4_0_TRUNC = 2;  /* q4_0 LDLQ/sim: trunc(w * inv_dl + 8.5) in [0, 15], qval = dl * (q - 8) */
static constexpr int KIND_LUT        = 3;  /* iq4_nl, iq4_xs, mxfp4: bucketize(w * inv_dl, mids), optional code remap */
static constexpr int KIND_Q4_0_ROUND = 4;  /* q4_0 CD: round(w * inv_dl + 8.0) in [0, 15], qval = dl * (q - 8) */

__device__ __forceinline__ float vo_safe_f16_rt(float x) {
    if (!isfinite(x)) return 0.0f;
    x = fminf(fmaxf(x, -65504.0f), 65504.0f);
    return __half2float(__float2half_rn(x));
}

__device__ __forceinline__ float vo_e8m0_to_fp32_half(uint8_t e) {
    if (e < 2u) {
        return (e == 0u) ? 0.0f : ldexpf(0.5f, -127);
    }
    uint32_t bits = static_cast<uint32_t>(e - 1u) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float vo_quant_scalar(
    float w,
    float dl,
    float inv_dl,
    float ml,
    int kind,
    float qlo,
    float qhi,
    const float* __restrict__ lut_vals,
    const float* __restrict__ lut_mids,
    const int32_t* __restrict__ lut_codes,
    int n_mids,
    int32_t& code_out
) {
    if (kind == KIND_AFFINE) {
        if (dl > 0.0f) {
            float qf = fminf(fmaxf(rintf(__fmul_rn(__fadd_rn(w, ml), inv_dl)), 0.0f), qhi);
            code_out = static_cast<int32_t>(qf);
            return __fsub_rn(__fmul_rn(dl, qf), ml);
        }
        code_out = 0;
        return -ml;
    }
    if (kind == KIND_SYM) {
        if (fabsf(dl) > 1e-30f) {
            float qf = fminf(fmaxf(rintf(__fmul_rn(w, inv_dl)), qlo), qhi);
            code_out = static_cast<int32_t>(qf);
            return __fmul_rn(dl, qf);
        }
        code_out = 0;
        return 0.0f;
    }
    if (kind == KIND_Q4_0_TRUNC) {
        if (fabsf(dl) > 1e-30f) {
            float qf = fminf(fmaxf(truncf(__fadd_rn(__fmul_rn(w, inv_dl), 8.5f)), 0.0f), 15.0f);
            code_out = static_cast<int32_t>(qf);
            return __fmul_rn(dl, __fsub_rn(qf, 8.0f));
        }
        code_out = 8;
        return 0.0f;
    }
    if (kind == KIND_Q4_0_ROUND) {
        if (fabsf(dl) > 1e-30f) {
            float qf = fminf(fmaxf(rintf(__fadd_rn(__fmul_rn(w, inv_dl), 8.0f)), 0.0f), 15.0f);
            code_out = static_cast<int32_t>(qf);
            return __fmul_rn(dl, __fsub_rn(qf, 8.0f));
        }
        code_out = 8;
        return 0.0f;
    }
    /* KIND_LUT */
    float s = w * inv_dl;
    int bidx = 0;
    #pragma unroll
    for (int m = 0; m < 15; ++m) {
        if (m < n_mids) {
            bidx += (s > lut_mids[m]) ? 1 : 0;
        }
    }
    code_out = (lut_codes != nullptr) ? lut_codes[bidx] : bidx;
    return dl * lut_vals[bidx];
}

__device__ __forceinline__ float vo_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float vo_warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float vo_warp_min(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float vo_halfwarp_sum(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float vo_halfwarp_max(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

/* -------------------------------------------------------------------------
 * Kernel 1: Fused 4-Col Schur-LDLQ over B <= 256 cols (B % 32 == 0)
 * 1 warp = 1 row; 4 warps = 128 threads/block.
 * ------------------------------------------------------------------------- */
__global__ void k_fused_sb_ldlq_256(
    const float* __restrict__ W_in,
    const float* __restrict__ dl_in,
    const float* __restrict__ inv_dl_in,
    const float* __restrict__ ml_in,
    const float* __restrict__ P_full,      /* (nb4 - 1, 4, B) */
    const float* __restrict__ lut_vals,
    const float* __restrict__ lut_mids,
    const int32_t* __restrict__ lut_codes,
    int32_t* __restrict__ codes_out,
    float* __restrict__ W_comp_out,
    float* __restrict__ W_hat_out,
    int O,
    int B,
    int kind,
    float qlo,
    float qhi,
    int n_lut
) {
    __shared__ float s_lut_vals[16];
    __shared__ float s_lut_mids[15];
    __shared__ int32_t s_lut_codes[16];
    int has_lut_codes = (lut_codes != nullptr) ? 1 : 0;
    int n_mids = (n_lut > 0) ? (n_lut - 1) : 0;

    if (kind == KIND_LUT && threadIdx.x < 16) {
        if (threadIdx.x < n_lut) {
            s_lut_vals[threadIdx.x] = lut_vals[threadIdx.x];
            if (has_lut_codes) s_lut_codes[threadIdx.x] = lut_codes[threadIdx.x];
        }
        if (threadIdx.x < n_mids) {
            s_lut_mids[threadIdx.x] = lut_mids[threadIdx.x];
        }
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= O) return;

    int K = B >> 5;  /* <= 8 */
    int nb4 = B >> 2;
    size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(B);

    float w[8];
    float wh[8];
    int32_t cd[8];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < K) {
            int col = (k << 5) + lane;
            w[k] = W_in[row_off + col];
        } else {
            w[k] = 0.0f;
        }
        wh[k] = 0.0f;
        cd[k] = 0;
    }

    const int32_t* lut_c_ptr = has_lut_codes ? s_lut_codes : nullptr;

    for (int b = 0; b < nb4; ++b) {
        int k_own = b >> 3;
        int l0 = (b & 7) << 2;
        int j0 = b << 2;

        float my_err = 0.0f;
        if (lane >= l0 && lane < l0 + 4) {
            int col = j0 + (lane - l0);
            float wb = w[k_own];
            float dl_v = dl_in[row_off + col];
            float idl_v = inv_dl_in[row_off + col];
            float ml_v = (ml_in != nullptr) ? ml_in[row_off + col] : 0.0f;
            int32_t c_val = 0;
            float q_val = vo_quant_scalar(
                wb, dl_v, idl_v, ml_v, kind, qlo, qhi,
                s_lut_vals, s_lut_mids, lut_c_ptr, n_mids, c_val
            );
            cd[k_own] = c_val;
            wh[k_own] = q_val;
            my_err = wb - q_val;
        }

        float e0 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 0);
        float e1 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 1);
        float e2 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 2);
        float e3 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 3);

        if (b + 1 < nb4 && (e0 != 0.0f || e1 != 0.0f || e2 != 0.0f || e3 != 0.0f)) {
            const float* Pb0 = P_full + (static_cast<size_t>(b) * 4 + 0) * B;
            const float* Pb1 = Pb0 + B;
            const float* Pb2 = Pb1 + B;
            const float* Pb3 = Pb2 + B;
            int j1 = j0 + 4;
            for (int k = k_own; k < K; ++k) {
                int col = (k << 5) + lane;
                if (col >= j1) {
                    float acc = e0 * Pb0[col];
                    acc += e1 * Pb1[col];
                    acc += e2 * Pb2[col];
                    acc += e3 * Pb3[col];
                    w[k] -= acc;
                }
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < K) {
            int col = (k << 5) + lane;
            codes_out[row_off + col] = cd[k];
            W_comp_out[row_off + col] = w[k];
            if (W_hat_out != nullptr) {
                W_hat_out[row_off + col] = wh[k];
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Kernel 2: Fused 4-Col H_{4x4}^{-1} Block Coordinate Descent (B <= 256)
 * 1 warp = 1 row; warp-uniform zero-change & exact dL < -1e-12f gate.
 * ------------------------------------------------------------------------- */
__global__ void k_fused_sb_cd4_256(
    float* __restrict__ w_hat,
    int32_t* __restrict__ codes,
    float* __restrict__ G,
    const float* __restrict__ H_SS,        /* (B, B) */
    const float* __restrict__ H4,          /* (nb4, 4, 4) */
    const float* __restrict__ H4_inv,      /* (nb4, 4, 4) */
    const float* __restrict__ dl_in,
    const float* __restrict__ inv_dl_in,
    const float* __restrict__ ml_in,
    const float* __restrict__ lut_vals,
    const float* __restrict__ lut_mids,
    const int32_t* __restrict__ lut_codes,
    int O,
    int B,
    int kind,
    float qlo,
    float qhi,
    int n_lut,
    int n_sweeps
) {
    __shared__ float s_H4[64][16];
    __shared__ float s_H4_inv[64][16];
    __shared__ float s_lut_vals[16];
    __shared__ float s_lut_mids[15];
    __shared__ int32_t s_lut_codes[16];

    int nb4 = B >> 2;
    int has_lut_codes = (lut_codes != nullptr) ? 1 : 0;
    int n_mids = (n_lut > 0) ? (n_lut - 1) : 0;

    int total_h4 = nb4 * 16;
    for (int idx = threadIdx.x; idx < total_h4; idx += blockDim.x) {
        int b = idx >> 4;
        int e = idx & 15;
        s_H4[b][e] = H4[idx];
        s_H4_inv[b][e] = H4_inv[idx];
    }
    if (kind == KIND_LUT && threadIdx.x < 16) {
        if (threadIdx.x < n_lut) {
            s_lut_vals[threadIdx.x] = lut_vals[threadIdx.x];
            if (has_lut_codes) s_lut_codes[threadIdx.x] = lut_codes[threadIdx.x];
        }
        if (threadIdx.x < n_mids) {
            s_lut_mids[threadIdx.x] = lut_mids[threadIdx.x];
        }
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= O) return;

    int K = B >> 5;
    size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(B);

    float wh[8];
    float g[8];
    int32_t cd[8];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < K) {
            int col = (k << 5) + lane;
            wh[k] = w_hat[row_off + col];
            g[k] = G[row_off + col];
            cd[k] = codes[row_off + col];
        } else {
            wh[k] = 0.0f;
            g[k] = 0.0f;
            cd[k] = 0;
        }
    }

    const int32_t* lut_c_ptr = has_lut_codes ? s_lut_codes : nullptr;

    for (int sw = 0; sw < n_sweeps; ++sw) {
        for (int b = 0; b < nb4; ++b) {
            int k_own = b >> 3;
            int l0 = (b & 7) << 2;
            int j0 = b << 2;

            float g0 = __shfl_sync(0xFFFFFFFFu, g[k_own], l0 + 0);
            float g1 = __shfl_sync(0xFFFFFFFFu, g[k_own], l0 + 1);
            float g2 = __shfl_sync(0xFFFFFFFFu, g[k_own], l0 + 2);
            float g3 = __shfl_sync(0xFFFFFFFFu, g[k_own], l0 + 3);

            float my_dq = 0.0f;
            float w_cand = 0.0f;
            int32_t c_cand = 0;
            if (lane >= l0 && lane < l0 + 4) {
                int m = lane - l0;
                int col = j0 + m;
                const float* hi = s_H4_inv[b];
                float step = g0 * hi[0 * 4 + m] + g1 * hi[1 * 4 + m]
                           + g2 * hi[2 * 4 + m] + g3 * hi[3 * 4 + m];
                float tgt = wh[k_own] - step;
                float dl_v = dl_in[row_off + col];
                float idl_v = inv_dl_in[row_off + col];
                float ml_v = (ml_in != nullptr) ? ml_in[row_off + col] : 0.0f;
                w_cand = vo_quant_scalar(
                    tgt, dl_v, idl_v, ml_v, kind, qlo, qhi,
                    s_lut_vals, s_lut_mids, lut_c_ptr, n_mids, c_cand
                );
                my_dq = w_cand - wh[k_own];
            }

            float dq0 = __shfl_sync(0xFFFFFFFFu, my_dq, l0 + 0);
            float dq1 = __shfl_sync(0xFFFFFFFFu, my_dq, l0 + 1);
            float dq2 = __shfl_sync(0xFFFFFFFFu, my_dq, l0 + 2);
            float dq3 = __shfl_sync(0xFFFFFFFFu, my_dq, l0 + 3);

            /* Warp-uniform zero-change shortcut (proved invariant in Why3) */
            if (dq0 == 0.0f && dq1 == 0.0f && dq2 == 0.0f && dq3 == 0.0f) {
                continue;
            }

            const float* h4 = s_H4[b];
            float dqh0 = dq0 * h4[0]  + dq1 * h4[4]  + dq2 * h4[8]  + dq3 * h4[12];
            float dqh1 = dq0 * h4[1]  + dq1 * h4[5]  + dq2 * h4[9]  + dq3 * h4[13];
            float dqh2 = dq0 * h4[2]  + dq1 * h4[6]  + dq2 * h4[10] + dq3 * h4[14];
            float dqh3 = dq0 * h4[3]  + dq1 * h4[7]  + dq2 * h4[11] + dq3 * h4[15];
            float dL = dq0 * (2.0f * g0 + dqh0)
                     + dq1 * (2.0f * g1 + dqh1)
                     + dq2 * (2.0f * g2 + dqh2)
                     + dq3 * (2.0f * g3 + dqh3);

            if (dL < -1e-12f) {
                if (lane >= l0 && lane < l0 + 4) {
                    wh[k_own] = w_cand;
                    cd[k_own] = c_cand;
                }
                const float* Hr0 = H_SS + static_cast<size_t>(j0 + 0) * B;
                const float* Hr1 = Hr0 + B;
                const float* Hr2 = Hr1 + B;
                const float* Hr3 = Hr2 + B;
                for (int k = 0; k < K; ++k) {
                    int col = (k << 5) + lane;
                    g[k] += dq0 * Hr0[col] + dq1 * Hr1[col] + dq2 * Hr2[col] + dq3 * Hr3[col];
                }
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < K) {
            int col = (k << 5) + lane;
            w_hat[row_off + col] = wh[k];
            codes[row_off + col] = cd[k];
            G[row_off + col] = g[k];
        }
    }
}

/* -------------------------------------------------------------------------
 * Kernel 3: Fused 32-Col C-Candidate Coupled Schur-LDLQ & Coupled CD
 * 1 warp = 1 row (lane 0..31 = column 0..31 in `pi32` order).
 *   - If `w_cur_pi == nullptr`: LDLQ mode, minimizes (q - W_tgt)^T H_bb_pi (q - W_tgt).
 *   - If `w_cur_pi != nullptr`: CD mode, minimizes (q - w_cur)^T (2*G_b_pi + H_bb_pi*(q - w_cur)).
 * Writes outputs scattered back to native [0..31] order via `inv_pi` (or identity if null).
 * ------------------------------------------------------------------------- */
__global__ void k_fused_32blk_coupled(
    const float* __restrict__ W_tgt_pi,    /* (O, 32) already permuted by pi32 */
    const float* __restrict__ d_cands,     /* (C, O) */
    const float* __restrict__ P_local,     /* (7, 4, 32) padded to 32 cols */
    const float* __restrict__ H_bb_pi,     /* (32, 32) permuted by pi32 */
    const float* __restrict__ w_cur_pi,    /* (O, 32) or nullptr for LDLQ mode */
    const float* __restrict__ G_b_pi,      /* (O, 32) or nullptr for LDLQ mode */
    const int32_t* __restrict__ pi32,      /* (32,) native_col = pi32[lane], or nullptr */
    const float* __restrict__ lut_vals,
    const float* __restrict__ lut_mids,
    int32_t* __restrict__ best_k_out,      /* (O,) */
    float* __restrict__ best_metric_out,   /* (O,) */
    int32_t* __restrict__ best_codes_out,  /* (O, 32) native order */
    float* __restrict__ best_what_out,     /* (O, 32) native order */
    int O,
    int C,
    int kind,
    int n_lut
) {
    __shared__ float s_P[7][4][32];
    __shared__ float s_H[32][32];
    __shared__ float s_diff[4][32];
    __shared__ float s_lut_vals[16];
    __shared__ float s_lut_mids[15];
    __shared__ int32_t s_pi[32];

    int n_mids = (n_lut > 0) ? (n_lut - 1) : 0;

    /* Load P_local (896 floats) and H_bb_pi (1024 floats) into shared memory */
    for (int idx = threadIdx.x; idx < 7 * 4 * 32; idx += blockDim.x) {
        int k = idx >> 7;
        int m = (idx >> 5) & 3;
        int c = idx & 31;
        s_P[k][m][c] = P_local[idx];
    }
    for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
        s_H[idx >> 5][idx & 31] = H_bb_pi[idx];
    }
    if (threadIdx.x < 32) {
        s_pi[threadIdx.x] = (pi32 != nullptr) ? pi32[threadIdx.x] : threadIdx.x;
    }
    if (kind == KIND_LUT && threadIdx.x < 16) {
        if (threadIdx.x < n_lut) s_lut_vals[threadIdx.x] = lut_vals[threadIdx.x];
        if (threadIdx.x < n_mids) s_lut_mids[threadIdx.x] = lut_mids[threadIdx.x];
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= O) return;

    size_t row_off = static_cast<size_t>(row) * 32;
    float w_orig = W_tgt_pi[row_off + lane];
    bool is_cd = (w_cur_pi != nullptr);
    float w_cur = is_cd ? w_cur_pi[row_off + lane] : w_orig;
    float g_cur = is_cd ? G_b_pi[row_off + lane] : 0.0f;

    float best_metric = 1e38f;
    int best_k = 0;
    float best_q = 0.0f;
    int32_t best_c = 0;

    for (int ci = 0; ci < C; ++ci) {
        float d = d_cands[static_cast<size_t>(ci) * O + row];
        float inv_d = (fabsf(d) > 1e-30f) ? (1.0f / d) : 0.0f;
        float w = w_orig;
        float q_val = 0.0f;
        int32_t c_val = 0;

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            int l0 = b << 2;
            float my_err = 0.0f;
            if (lane >= l0 && lane < l0 + 4) {
                q_val = vo_quant_scalar(
                    w, d, inv_d, 0.0f, kind, 0.0f, 15.0f,
                    s_lut_vals, s_lut_mids, nullptr, n_mids, c_val
                );
                my_err = w - q_val;
            }
            float e0 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 0);
            float e1 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 1);
            float e2 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 2);
            float e3 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 3);
            if (b < 7 && lane >= l0 + 4) {
                w -= (e0 * s_P[b][0][lane] + e1 * s_P[b][1][lane]
                    + e2 * s_P[b][2][lane] + e3 * s_P[b][3][lane]);
            }
        }

        float diff = q_val - w_cur;
        s_diff[warp_id][lane] = diff;
        __syncwarp();

        float h_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            h_dot += s_diff[warp_id][j] * s_H[j][lane];
        }
        float term = is_cd ? (diff * (2.0f * g_cur + h_dot)) : (diff * h_dot);
        float metric = vo_warp_sum(term);

        if (ci == 0 || metric < best_metric) {
            best_metric = metric;
            best_k = ci;
            best_q = q_val;
            best_c = c_val;
        }
    }

    int native_col = s_pi[lane];
    best_codes_out[row_off + native_col] = best_c;
    best_what_out[row_off + native_col] = best_q;
    if (lane == 0) {
        best_k_out[row] = best_k;
        if (best_metric_out != nullptr) {
            best_metric_out[row] = best_metric;
        }
    }
}

/* -------------------------------------------------------------------------
 * Kernel 4: Fused 32-Elem Multi-Clip Simulator & Base Fitter
 * 1 warp = 1 32-elem block (lane 0..31 = element 0..31).
 * Supports:
 *   mode 0 = q4_0   (5 clips x 2 signs x 2 LS iters -> best_d_f16, best_wq, best_codes)
 *   mode 1 = iq4_nl (5 clips x 2 signs x 2 LS iters -> best_d_f16, best_wq, best_codes)
 *   mode 2 = mxfp4  (4 E8M0 offsets {0,-1,-2,+1}    -> best_e8m0,  best_wq, best_codes)
 *   mode 3 = q8_0   (exact amax/127 -> best_d_f16, best_wq, best_codes)
 * ------------------------------------------------------------------------- */
__global__ void k_fused_32elem_multiclip(
    const float* __restrict__ W_in,        /* (O, n_b, 32) contiguous (N_blk, 32) */
    const float* __restrict__ imp_in,      /* (n_b, 32) broadcast over O */
    const float* __restrict__ lut_vals,
    const float* __restrict__ lut_mids,
    const int32_t* __restrict__ lut_codes,
    float* __restrict__ W_out,             /* (N_blk, 32) or nullptr */
    float* __restrict__ d_out,             /* (N_blk,) FP32-valued FP16 scale, or nullptr */
    uint8_t* __restrict__ e_out,           /* (N_blk,) E8M0 byte for mxfp4, or nullptr */
    int32_t* __restrict__ codes_out,       /* (N_blk, 32) or nullptr */
    int O,
    int n_b,
    int mode,
    int n_lut
) {
    __shared__ float s_lut_vals[16];
    __shared__ float s_lut_mids[15];
    __shared__ int32_t s_lut_codes[16];
    int has_lut_codes = (lut_codes != nullptr) ? 1 : 0;
    int n_mids = (n_lut > 0) ? (n_lut - 1) : 0;

    if ((mode == 1 || mode == 2) && threadIdx.x < 16) {
        if (threadIdx.x < n_lut) {
            s_lut_vals[threadIdx.x] = lut_vals[threadIdx.x];
            if (has_lut_codes) s_lut_codes[threadIdx.x] = lut_codes[threadIdx.x];
        }
        if (threadIdx.x < n_mids) {
            s_lut_mids[threadIdx.x] = lut_mids[threadIdx.x];
        }
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int total_blks = O * n_b;
    if (blk >= total_blks) return;

    int bi = blk % n_b;
    float w = W_in[static_cast<size_t>(blk) * 32 + lane];
    float imp = fmaxf(imp_in[static_cast<size_t>(bi) * 32 + lane], 1e-12f);

    /* Warp-wide amax */
    float amax = fabsf(w);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    if (mode == 3) {
        /* q8_0 */
        float d = vo_safe_f16_rt(amax / 127.0f);
        float qf = (d > 0.0f) ? fminf(fmaxf(rintf(w / fmaxf(d, 1e-30f)), -127.0f), 127.0f) : 0.0f;
        if (W_out != nullptr) W_out[static_cast<size_t>(blk) * 32 + lane] = d * qf;
        if (codes_out != nullptr) codes_out[static_cast<size_t>(blk) * 32 + lane] = static_cast<int32_t>(qf);
        if (d_out != nullptr && lane == 0) d_out[blk] = d;
        return;
    }

    if (mode == 2) {
        /* mxfp4: 4 E8M0 offsets {0, -1, -2, +1} */
        const int de_arr[4] = {0, -1, -2, 1};
        int e0 = 0;
        if (amax > 0.0f) {
            float ef = floorf(log2f(fmaxf(amax, 1e-30f))) - 2.0f + 127.0f;
            ef = fminf(fmaxf(ef, 0.0f), 254.0f);
            e0 = static_cast<int>(ef);
        }
        float best_err = 1e38f;
        float best_wq = 0.0f;
        int32_t best_c = 0;
        uint8_t best_e = 0u;
        float best_d = 0.0f;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ec_i = (amax > 0.0f) ? min(max(e0 + de_arr[k], 0), 254) : 0;
            uint8_t ec = static_cast<uint8_t>(ec_i);
            float dc = vo_e8m0_to_fp32_half(ec);
            float inv_d = (dc > 0.0f) ? (1.0f / fmaxf(dc, 1e-30f)) : 0.0f;
            float s = w * inv_d;
            int bidx = 0;
            #pragma unroll
            for (int m = 0; m < 14; ++m) {
                bidx += (s > s_lut_mids[m]) ? 1 : 0;
            }
            float wq = dc * s_lut_vals[bidx];
            float diff = w - wq;
            float err = vo_warp_sum(imp * diff * diff);
            if (k == 0 || err < best_err) {
                best_err = err;
                best_wq = wq;
                best_c = has_lut_codes ? s_lut_codes[bidx] : bidx;
                best_e = ec;
                best_d = dc;
            }
        }
        if (W_out != nullptr) W_out[static_cast<size_t>(blk) * 32 + lane] = best_wq;
        if (codes_out != nullptr) codes_out[static_cast<size_t>(blk) * 32 + lane] = best_c;
        if (e_out != nullptr && lane == 0) e_out[blk] = best_e;
        if (d_out != nullptr && lane == 0) d_out[blk] = best_d;
        return;
    }

    /* mode 0 = q4_0, mode 1 = iq4_nl: 5 clips x 2 signs x 2 weighted LS iters */
    const float clips[5] = {0.82f, 0.88f, 0.93f, 0.97f, 1.00f};
    float amax_c = fmaxf(amax, 1e-30f);
    float denom_init = (mode == 0) ? 8.0f : 127.0f;

    float best_err = 1e38f;
    float best_wq = 0.0f;
    float best_d = 0.0f;
    int32_t best_c = (mode == 0) ? 8 : 0;

    #pragma unroll
    for (int ci = 0; ci < 5; ++ci) {
        #pragma unroll
        for (int si = 0; si < 2; ++si) {
            float sgn = (si == 0) ? 1.0f : -1.0f;
            float d = (sgn * clips[ci] * amax_c) / denom_init;

            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                float inv_d = (fabsf(d) > 1e-30f) ? (1.0f / d) : 0.0f;
                float qv;
                if (mode == 0) {
                    qv = fminf(fmaxf(truncf(w * inv_d + 8.5f), 0.0f), 15.0f) - 8.0f;
                } else {
                    float s = w * inv_d;
                    int bidx = 0;
                    #pragma unroll
                    for (int m = 0; m < 15; ++m) bidx += (s > s_lut_mids[m]) ? 1 : 0;
                    qv = s_lut_vals[bidx];
                }
                float num = vo_warp_sum(imp * w * qv);
                float den = vo_warp_sum(imp * qv * qv);
                if (den > 1e-30f) d = num / den;
            }

            float d16 = vo_safe_f16_rt(d);
            float inv_d = (fabsf(d16) > 1e-30f) ? (1.0f / d16) : 0.0f;
            int32_t c_val;
            float wq;
            if (mode == 0) {
                if (fabsf(d16) > 1e-30f) {
                    float qf = fminf(fmaxf(truncf(w * inv_d + 8.5f), 0.0f), 15.0f);
                    c_val = static_cast<int32_t>(qf);
                    wq = d16 * (qf - 8.0f);
                } else {
                    c_val = 8;
                    wq = 0.0f;
                }
            } else {
                float s = w * inv_d;
                int bidx = 0;
                #pragma unroll
                for (int m = 0; m < 15; ++m) bidx += (s > s_lut_mids[m]) ? 1 : 0;
                c_val = bidx;
                wq = d16 * s_lut_vals[bidx];
            }
            float diff = w - wq;
            float err = vo_warp_sum(imp * diff * diff);
            if ((ci == 0 && si == 0) || err < best_err) {
                best_err = err;
                best_wq = wq;
                best_d = d16;
                best_c = c_val;
            }
        }
    }

    if (W_out != nullptr) W_out[static_cast<size_t>(blk) * 32 + lane] = best_wq;
    if (codes_out != nullptr) codes_out[static_cast<size_t>(blk) * 32 + lane] = best_c;
    if (d_out != nullptr && lane == 0) d_out[blk] = best_d;
}

/* -------------------------------------------------------------------------
 * Kernel 5: Shared-Memory 4D Codebook Nearest-Point Search (IQ3_S & IQ3_XXS)
 * Eliminates the 8 GB `flat_aw @ grid.T` intermediate matrix completely!
 * 1 thread = 1 quad (4 elements). Grid size G in {256, 512} stored in shared mem!
 * ------------------------------------------------------------------------- */
__global__ void k_fused_iq3_4d_argmax(
    const float* __restrict__ aw,          /* (M, 4) non-negative/signed quad targets */
    const float* __restrict__ s_quad,      /* (M,) sub-block scale per quad */
    const float* __restrict__ grid,        /* (G, 4), G <= 512 */
    const float* __restrict__ grid_sq,     /* (G,) */
    int32_t* __restrict__ idx_out,         /* (M,) */
    int M,
    int G
) {
    __shared__ float4 s_grid[512];
    __shared__ float s_gsq[512];

    for (int i = threadIdx.x; i < G; i += blockDim.x) {
        s_grid[i] = make_float4(grid[i * 4 + 0], grid[i * 4 + 1], grid[i * 4 + 2], grid[i * 4 + 3]);
        s_gsq[i] = grid_sq[i];
    }
    __syncthreads();

    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    float x0 = aw[static_cast<size_t>(m) * 4 + 0];
    float x1 = aw[static_cast<size_t>(m) * 4 + 1];
    float x2 = aw[static_cast<size_t>(m) * 4 + 2];
    float x3 = aw[static_cast<size_t>(m) * 4 + 3];
    float half_s = 0.5f * s_quad[m];

    int best_i = 0;
    float best_score = -1e38f;

    for (int g = 0; g < G; ++g) {
        float4 gv = s_grid[g];
        float dot = x0 * gv.x + x1 * gv.y + x2 * gv.z + x3 * gv.w;
        float sc = dot - half_s * s_gsq[g];
        if (sc > best_score) {
            best_score = sc;
            best_i = g;
        }
    }
    idx_out[m] = best_i;
}

/* =========================================================================
 * C ABI Entry Points
 * ========================================================================= */
VO_EXPORT int verifopt_cuda_version(void) {
    return VO_CUDA_ABI_VERSION;
}

VO_EXPORT int verifopt_fused_sb_ldlq_256(
    const float* W_in,
    const float* dl_in,
    const float* inv_dl_in,
    const float* ml_in,
    const float* P_full,
    const float* lut_vals,
    const float* lut_mids,
    const int32_t* lut_codes,
    int32_t* codes_out,
    float* W_comp_out,
    float* W_hat_out,
    int O,
    int B,
    int kind,
    float qlo,
    float qhi,
    int n_lut,
    void* stream_ptr
) {
    if (O <= 0 || B <= 0 || B > 256 || (B & 31) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int warps_per_blk = 4;
    int threads = warps_per_blk * 32;
    int blocks = (O + warps_per_blk - 1) / warps_per_blk;
    k_fused_sb_ldlq_256<<<blocks, threads, 0, stream>>>(
        W_in, dl_in, inv_dl_in, ml_in, P_full,
        lut_vals, lut_mids, lut_codes,
        codes_out, W_comp_out, W_hat_out,
        O, B, kind, qlo, qhi, n_lut
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_sb_cd4_256(
    float* w_hat,
    int32_t* codes,
    float* G,
    const float* H_SS,
    const float* H4,
    const float* H4_inv,
    const float* dl_in,
    const float* inv_dl_in,
    const float* ml_in,
    const float* lut_vals,
    const float* lut_mids,
    const int32_t* lut_codes,
    int O,
    int B,
    int kind,
    float qlo,
    float qhi,
    int n_lut,
    int n_sweeps,
    void* stream_ptr
) {
    if (O <= 0 || B <= 0 || B > 256 || (B & 31) != 0 || n_sweeps <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int warps_per_blk = 4;
    int threads = warps_per_blk * 32;
    int blocks = (O + warps_per_blk - 1) / warps_per_blk;
    k_fused_sb_cd4_256<<<blocks, threads, 0, stream>>>(
        w_hat, codes, G, H_SS, H4, H4_inv,
        dl_in, inv_dl_in, ml_in,
        lut_vals, lut_mids, lut_codes,
        O, B, kind, qlo, qhi, n_lut, n_sweeps
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_32blk_coupled(
    const float* W_tgt_pi,
    const float* d_cands,
    const float* P_local,
    const float* H_bb_pi,
    const float* w_cur_pi,
    const float* G_b_pi,
    const int32_t* pi32,
    const float* lut_vals,
    const float* lut_mids,
    int32_t* best_k_out,
    float* best_metric_out,
    int32_t* best_codes_out,
    float* best_what_out,
    int O,
    int C,
    int kind,
    int n_lut,
    void* stream_ptr
) {
    if (O <= 0 || C <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int warps_per_blk = 4;
    int threads = warps_per_blk * 32;
    int blocks = (O + warps_per_blk - 1) / warps_per_blk;
    k_fused_32blk_coupled<<<blocks, threads, 0, stream>>>(
        W_tgt_pi, d_cands, P_local, H_bb_pi, w_cur_pi, G_b_pi, pi32,
        lut_vals, lut_mids,
        best_k_out, best_metric_out, best_codes_out, best_what_out,
        O, C, kind, n_lut
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_32elem_multiclip(
    const float* W_in,
    const float* imp_in,
    const float* lut_vals,
    const float* lut_mids,
    const int32_t* lut_codes,
    float* W_out,
    float* d_out,
    uint8_t* e_out,
    int32_t* codes_out,
    int O,
    int n_b,
    int mode,
    int n_lut,
    void* stream_ptr
) {
    if (O <= 0 || n_b <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total_blks = O * n_b;
    constexpr int warps_per_blk = 4;
    int threads = warps_per_blk * 32;
    int blocks = (total_blks + warps_per_blk - 1) / warps_per_blk;
    k_fused_32elem_multiclip<<<blocks, threads, 0, stream>>>(
        W_in, imp_in, lut_vals, lut_mids, lut_codes,
        W_out, d_out, e_out, codes_out,
        O, n_b, mode, n_lut
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_iq3_4d_argmax(
    const float* aw,
    const float* s_quad,
    const float* grid,
    const float* grid_sq,
    int32_t* idx_out,
    int M,
    int G,
    void* stream_ptr
) {
    if (M <= 0 || G <= 0 || G > 512) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 256;
    int blocks = (M + threads - 1) / threads;
    k_fused_iq3_4d_argmax<<<blocks, threads, 0, stream>>>(
        aw, s_quad, grid, grid_sq, idx_out, M, G
    );
    return static_cast<int>(cudaGetLastError());
}

/* =========================================================================
 * V11.2 Fused Super-Block Fitters & Sub-Scale / 32-Blk Coupled CD/LDLQ
 * Strictly IEEE-754 (NO --use_fast_math), 1 warp = 1 superblock / 1 row!
 * ========================================================================= */

/* -------------------------------------------------------------------------
 * Kernel 6a: Fused Q4_K (qmax=15) / Q5_K (qmax=31) Super-Block Fitter
 * Exact 1-to-1 mirror of `_fit_qkx2_params` (6-clip LS + refine_iters).
 * 1 warp = 1 superblock (256 elems = 8 sub-blocks x 32 lanes).
 * ------------------------------------------------------------------------- */
__global__ void k_fused_fit_qkx2_256(
    const float* __restrict__ W_in,     /* (O, n_sb * 256) */
    const float* __restrict__ imp_in,   /* (n_sb * 256,) */
    float* __restrict__ d_out,          /* (O * n_sb,) fp32 exact f16-rounded */
    float* __restrict__ dmin_out,       /* (O * n_sb,) fp32 exact f16-rounded */
    int32_t* __restrict__ sc_out,       /* (O * n_sb, 8) */
    int32_t* __restrict__ mn_out,       /* (O * n_sb, 8) */
    int32_t* __restrict__ q_out,        /* (O * n_sb, 256) */
    float* __restrict__ w_hat_out,      /* optional (O * n_sb, 256) */
    int O,
    int n_sb,
    int qmax,
    int refine_iters
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sb_glob = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int total_sb = O * n_sb;
    if (sb_glob >= total_sb) return;

    int sb_col = sb_glob % n_sb;
    size_t w_base = static_cast<size_t>(sb_glob) * 256;
    size_t imp_base = static_cast<size_t>(sb_col) * 256;
    float qmax_f = static_cast<float>(qmax);

    float w[8], imp[8];
    float raw_sc[8], raw_mn[8];
    float wsum_a[8], wx_a[8];

    static constexpr float CLIPS[6] = {1.0f, 0.96f, 0.91f, 0.85f, 0.78f, 0.70f};

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        float wv = W_in[w_base + (s << 5) + lane];
        float iv = fmaxf(imp_in[imp_base + (s << 5) + lane], 1e-12f);
        w[s] = wv;
        imp[s] = iv;

        float wmin = fminf(vo_warp_min(wv), 0.0f);
        float wmax = fmaxf(vo_warp_max(wv), 0.0f);
        float wsum = fmaxf(vo_warp_sum(iv), 1e-30f);
        float wx = vo_warp_sum(iv * wv);
        wsum_a[s] = wsum;
        wx_a[s] = wx;

        float best_err = 3.402823466e+38f;
        float best_sc = 0.0f, best_mn = 0.0f;

        #pragma unroll
        for (int ci = 0; ci < 6; ++ci) {
            float clip = CLIPS[ci];
            float mn0 = fmaxf(-wmin * clip, 0.0f);
            float sc0 = fmaxf((wmax * clip + mn0) / qmax_f, 1e-30f);
            float q0 = fminf(fmaxf(rintf((wv + mn0) / sc0), 0.0f), qmax_f);
            float wq = vo_warp_sum(iv * q0);
            float wqq = vo_warp_sum(iv * q0 * q0);
            float wqx = vo_warp_sum(iv * q0 * wv);
            float det = wsum * wqq - wq * wq;
            float sc_ls = sc0, mn_ls = mn0;
            if (det > 1e-24f) {
                sc_ls = fmaxf((wsum * wqx - wq * wx) / det, 0.0f);
                mn_ls = fmaxf((wq * wqx - wqq * wx) / det, 0.0f);
            }
            float q2 = (sc_ls > 1e-30f) ? fminf(fmaxf(rintf((wv + mn_ls) / sc_ls), 0.0f), qmax_f) : 0.0f;
            float diff = wv - (sc_ls * q2 - mn_ls);
            float err = vo_warp_sum(iv * diff * diff);
            if (ci == 0 || err < best_err) {
                best_err = err;
                best_sc = sc_ls;
                best_mn = mn_ls;
            }
        }
        raw_sc[s] = best_sc;
        raw_mn[s] = best_mn;
    }

    float max_sc = 0.0f, max_mn = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        max_sc = fmaxf(max_sc, raw_sc[s]);
        max_mn = fmaxf(max_mn, raw_mn[s]);
    }
    float d = vo_safe_f16_rt(max_sc / 63.0f);
    float dmin = vo_safe_f16_rt(max_mn / 63.0f);

    int sc_i[8], mn_i[8];
    float q[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        sc_i[s] = (d > 0.0f) ? static_cast<int>(fminf(fmaxf(rintf(raw_sc[s] / d), 0.0f), 63.0f)) : 0;
        mn_i[s] = (dmin > 0.0f) ? static_cast<int>(fminf(fmaxf(rintf(raw_mn[s] / dmin), 0.0f), 63.0f)) : 0;
        float dl = d * static_cast<float>(sc_i[s]);
        float ml = dmin * static_cast<float>(mn_i[s]);
        q[s] = (dl > 0.0f) ? fminf(fmaxf(rintf((w[s] + ml) / dl), 0.0f), qmax_f) : 0.0f;
    }

    for (int it = 0; it < refine_iters; ++it) {
        /* Step A: Joint closed-form FP16 (d, dmin) solve across all 256 elements */
        float cur_err = 0.0f, suu = 0.0f, suv = 0.0f, svv = 0.0f, sux = 0.0f, svx = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float u = static_cast<float>(sc_i[s]) * q[s];
            float v = static_cast<float>(mn_i[s]);
            float diff = w[s] - (d * u - dmin * v);
            float iv = imp[s];
            cur_err += iv * diff * diff;
            suu += iv * u * u;
            suv += iv * u * v;
            svv += iv * v * v;
            sux += iv * u * w[s];
            svx += iv * v * w[s];
        }
        cur_err = vo_warp_sum(cur_err);
        suu = vo_warp_sum(suu);
        suv = vo_warp_sum(suv);
        svv = vo_warp_sum(svv);
        sux = vo_warp_sum(sux);
        svx = vo_warp_sum(svx);

        float det2 = suu * svv - suv * suv;
        float d_new, dm_new;
        if (det2 > 1e-24f) {
            d_new = (svv * sux - suv * svx) / det2;
            dm_new = (suv * sux - suu * svx) / det2;
        } else {
            d_new = (suu > 1e-24f) ? (sux / suu) : d;
            dm_new = (svv > 1e-24f) ? (-svx / svv) : dmin;
        }
        float d_c = vo_safe_f16_rt(fmaxf(d_new, 0.0f));
        float dm_c = vo_safe_f16_rt(fmaxf(dm_new, 0.0f));

        float qc[8];
        float cand_err = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float dl_c = d_c * static_cast<float>(sc_i[s]);
            float ml_c = dm_c * static_cast<float>(mn_i[s]);
            float qv = (dl_c > 0.0f) ? fminf(fmaxf(rintf((w[s] + ml_c) / dl_c), 0.0f), qmax_f) : 0.0f;
            qc[s] = qv;
            float diff = w[s] - (dl_c * qv - ml_c);
            cand_err += imp[s] * diff * diff;
        }
        cand_err = vo_warp_sum(cand_err);
        if (cand_err < cur_err) {
            d = d_c;
            dmin = dm_c;
            #pragma unroll
            for (int s = 0; s < 8; ++s) q[s] = qc[s];
        }

        /* Step B: Exact 4-corner discrete 6-bit (sc_i, mn_i) polish per 32-elem sub-block */
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float iv = imp[s], wv = w[s], qv = q[s];
            float wsum = wsum_a[s], wx = wx_a[s];
            float wq = vo_warp_sum(iv * qv);
            float wqq = vo_warp_sum(iv * qv * qv);
            float wqx = vo_warp_sum(iv * qv * wv);
            float det_s = wsum * wqq - wq * wq;
            float sc_cont = (det_s > 1e-24f) ? fmaxf((wsum * wqx - wq * wx) / det_s, 0.0f) : (d * static_cast<float>(sc_i[s]));
            float mn_cont = (det_s > 1e-24f) ? fmaxf((wq * wqx - wqq * wx) / det_s, 0.0f) : (dmin * static_cast<float>(mn_i[s]));
            int sc_f = (d > 0.0f) ? static_cast<int>(fminf(fmaxf(floorf(sc_cont / d), 0.0f), 63.0f)) : 0;
            int mn_f = (dmin > 0.0f) ? static_cast<int>(fminf(fmaxf(floorf(mn_cont / dmin), 0.0f), 63.0f)) : 0;

            float dl_cur = d * static_cast<float>(sc_i[s]);
            float ml_cur = dmin * static_cast<float>(mn_i[s]);
            float diff_cur = wv - (dl_cur * qv - ml_cur);
            float best_se = vo_warp_sum(iv * diff_cur * diff_cur);
            int b_sc = sc_i[s], b_mn = mn_i[s];
            float b_q = qv;

            #pragma unroll
            for (int ds = 0; ds <= 1; ++ds) {
                int st = min(sc_f + ds, 63);
                float dl_t = d * static_cast<float>(st);
                #pragma unroll
                for (int dm = 0; dm <= 1; ++dm) {
                    int mt = min(mn_f + dm, 63);
                    float ml_t = dmin * static_cast<float>(mt);
                    float qt = (dl_t > 0.0f) ? fminf(fmaxf(rintf((wv + ml_t) / dl_t), 0.0f), qmax_f) : 0.0f;
                    float dt = wv - (dl_t * qt - ml_t);
                    float et = vo_warp_sum(iv * dt * dt);
                    if (et < best_se) {
                        best_se = et;
                        b_sc = st;
                        b_mn = mt;
                        b_q = qt;
                    }
                }
            }
            sc_i[s] = b_sc;
            mn_i[s] = b_mn;
            q[s] = b_q;
        }
    }

    if (lane == 0) {
        d_out[sb_glob] = d;
        dmin_out[sb_glob] = dmin;
    }
    if (lane < 8) {
        sc_out[static_cast<size_t>(sb_glob) * 8 + lane] = sc_i[lane];
        mn_out[static_cast<size_t>(sb_glob) * 8 + lane] = mn_i[lane];
    }
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int col = (s << 5) + lane;
        if (q_out != nullptr) q_out[w_base + col] = static_cast<int32_t>(q[s]);
        if (w_hat_out != nullptr) {
            w_hat_out[w_base + col] = d * static_cast<float>(sc_i[s]) * q[s] - dmin * static_cast<float>(mn_i[s]);
        }
    }
}

/* -------------------------------------------------------------------------
 * Kernel 6b: Fused Q6_K (16x16 signed sub-scales) Super-Block Fitter
 * 1 warp = 1 superblock (lanes 0..15 = even sb 2k, lanes 16..31 = odd sb 2k+1).
 * ------------------------------------------------------------------------- */
__global__ void k_fused_fit_q6k_256(
    const float* __restrict__ W_in,
    const float* __restrict__ imp_in,
    float* __restrict__ d_out,
    int32_t* __restrict__ s_out,       /* (O * n_sb, 16) */
    int32_t* __restrict__ q_out,       /* (O * n_sb, 256) */
    float* __restrict__ w_hat_out,     /* optional */
    int O,
    int n_sb,
    int n_clips,                       /* 1 = {1.0}, 3 = {0.90, 0.95, 1.00} */
    int refine_iters
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int half = lane >> 4;   /* 0 or 1 */
    int hlane = lane & 15;  /* 0..15 */
    int sb_glob = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int total_sb = O * n_sb;
    if (sb_glob >= total_sb) return;

    int sb_col = sb_glob % n_sb;
    size_t w_base = static_cast<size_t>(sb_glob) * 256;
    size_t imp_base = static_cast<size_t>(sb_col) * 256;

    float w[8], imp[8], s_sb[8];
    static constexpr float CLIPS3[3] = {0.90f, 0.95f, 1.00f};

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int sb = (k << 1) | half;
        int col = (sb << 4) + hlane;
        float wv = W_in[w_base + col];
        float iv = fmaxf(imp_in[imp_base + col], 1e-12f);
        w[k] = wv;
        imp[k] = iv;

        /* Find element with max |w| in this 16-elem half-warp */
        float aw = fabsf(wv);
        float max_aw = vo_halfwarp_max(aw);
        unsigned int m_mask = __ballot_sync(0xFFFFFFFFu, aw == max_aw);
        unsigned int half_mask = half ? (m_mask >> 16) : (m_mask & 0xFFFFu);
        int argm = (half_mask != 0u) ? (__ffs(half_mask) - 1) : 0;
        float w_at_max = __shfl_sync(0xFFFFFFFFu, wv, (half << 4) + argm);

        float best_err = 3.402823466e+38f;
        float best_s = 0.0f;
        int nc = (n_clips == 3) ? 3 : 1;
        for (int ci = 0; ci < nc; ++ci) {
            float clip = (nc == 3) ? CLIPS3[ci] : 1.0f;
            float sc = (clip * w_at_max) / -32.0f;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float inv_s = (fabsf(sc) > 1e-30f) ? (1.0f / sc) : 0.0f;
                float qv = fminf(fmaxf(rintf(wv * inv_s), -32.0f), 31.0f);
                float num = vo_halfwarp_sum(iv * wv * qv);
                float den = vo_halfwarp_sum(iv * qv * qv);
                if (den > 1e-30f) sc = num / den;
            }
            float inv_s = (fabsf(sc) > 1e-30f) ? (1.0f / sc) : 0.0f;
            float qv = fminf(fmaxf(rintf(wv * inv_s), -32.0f), 31.0f);
            float diff = wv - sc * qv;
            float err = vo_halfwarp_sum(iv * diff * diff);
            if (ci == 0 || err < best_err) {
                best_err = err;
                best_s = sc;
            }
        }
        s_sb[k] = best_s;
    }

    float max_abs_s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) max_abs_s = fmaxf(max_abs_s, fabsf(s_sb[k]));
    max_abs_s = vo_warp_max(max_abs_s);

    /* Choose d_f16 (single or 3-clip) */
    int nc = (n_clips == 3) ? 3 : 1;
    float d = 0.0f;
    int s_i[8];
    float q[8];
    float best_sbe = 3.402823466e+38f;
    for (int ci = 0; ci < nc; ++ci) {
        float d_clip = (nc == 3) ? CLIPS3[ci] : 1.0f;
        float d_t = vo_safe_f16_rt((d_clip * max_abs_s) / 127.0f);
        float tot_e = 0.0f;
        int st_a[8];
        float qt_a[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int si = (d_t > 0.0f) ? static_cast<int>(fminf(fmaxf(rintf(s_sb[k] / d_t), -128.0f), 127.0f)) : 0;
            float dl = d_t * static_cast<float>(si);
            float inv_dl = (fabsf(dl) > 1e-30f) ? (1.0f / dl) : 0.0f;
            float qv = fminf(fmaxf(rintf(w[k] * inv_dl), -32.0f), 31.0f);
            float diff = w[k] - dl * qv;
            tot_e += imp[k] * diff * diff;
            st_a[k] = si;
            qt_a[k] = qv;
        }
        tot_e = vo_warp_sum(tot_e);
        if (ci == 0 || tot_e < best_sbe) {
            best_sbe = tot_e;
            d = d_t;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { s_i[k] = st_a[k]; q[k] = qt_a[k]; }
        }
    }

    for (int it = 0; it < refine_iters; ++it) {
        float cur_e = 0.0f, suu = 0.0f, sux = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float u = static_cast<float>(s_i[k]) * q[k];
            float diff = w[k] - d * u;
            cur_e += imp[k] * diff * diff;
            suu += imp[k] * u * u;
            sux += imp[k] * u * w[k];
        }
        cur_e = vo_warp_sum(cur_e);
        suu = vo_warp_sum(suu);
        sux = vo_warp_sum(sux);
        float d_c = vo_safe_f16_rt((suu > 1e-24f) ? (sux / suu) : d);
        float cand_e = 0.0f;
        float qc[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dl = d_c * static_cast<float>(s_i[k]);
            float inv_dl = (fabsf(dl) > 1e-30f) ? (1.0f / dl) : 0.0f;
            float qv = fminf(fmaxf(rintf(w[k] * inv_dl), -32.0f), 31.0f);
            qc[k] = qv;
            float diff = w[k] - dl * qv;
            cand_e += imp[k] * diff * diff;
        }
        cand_e = vo_warp_sum(cand_e);
        if (cand_e < cur_e) {
            d = d_c;
            #pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = qc[k];
        }

        /* Polish int8 sub-scales (2-corner ds in {0, 1}) */
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float iv = imp[k], wv = w[k], qv = q[k];
            float num = vo_halfwarp_sum(iv * wv * qv);
            float den = vo_halfwarp_sum(iv * qv * qv);
            float sc_flt = (den > 1e-30f && fabsf(d) > 1e-30f) ? ((num / den) / d) : static_cast<float>(s_i[k]);
            int sc_f = static_cast<int>(fminf(fmaxf(floorf(sc_flt), -128.0f), 127.0f));
            float diff_cur = wv - (d * static_cast<float>(s_i[k])) * qv;
            float best_e = vo_halfwarp_sum(iv * diff_cur * diff_cur);
            int b_si = s_i[k];
            float b_qi = qv;
            #pragma unroll
            for (int ds = 0; ds <= 1; ++ds) {
                int st = min(max(sc_f + ds, -128), 127);
                float dlt = d * static_cast<float>(st);
                float inv_dlt = (fabsf(dlt) > 1e-30f) ? (1.0f / dlt) : 0.0f;
                float qt = fminf(fmaxf(rintf(wv * inv_dlt), -32.0f), 31.0f);
                float dt = wv - dlt * qt;
                float et = vo_halfwarp_sum(iv * dt * dt);
                if (et < best_e) {
                    best_e = et;
                    b_si = st;
                    b_qi = qt;
                }
            }
            s_i[k] = b_si;
            q[k] = b_qi;
        }
    }

    if (lane == 0) d_out[sb_glob] = d;
    if (hlane == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int sb = (k << 1) | half;
            s_out[static_cast<size_t>(sb_glob) * 16 + sb] = s_i[k];
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int sb = (k << 1) | half;
        int col = (sb << 4) + hlane;
        if (q_out != nullptr) q_out[w_base + col] = static_cast<int32_t>(q[k]);
        if (w_hat_out != nullptr) {
            w_hat_out[w_base + col] = (d * static_cast<float>(s_i[k])) * q[k];
        }
    }
}

/* -------------------------------------------------------------------------
 * Kernel 6c: Fused IQ4_XS (8x32 non-linear LUT + 6-bit signed scale) Fitter
 * 1 warp = 1 superblock (256 elems = 8 sub-blocks x 32 lanes).
 * ------------------------------------------------------------------------- */
__global__ void k_fused_fit_iq4xs_256(
    const float* __restrict__ W_in,
    const float* __restrict__ imp_in,
    const float* __restrict__ lut_vals,   /* (16,) */
    const float* __restrict__ lut_mids,   /* (15,) */
    float* __restrict__ d_out,
    int32_t* __restrict__ ls_out,         /* (O * n_sb, 8) signed [-32, 31] */
    int32_t* __restrict__ idx_out,        /* (O * n_sb, 256) */
    float* __restrict__ w_hat_out,        /* optional */
    int O,
    int n_sb,
    int n_dclips,                         /* 1 = {1.0}, 3 = {0.90, 0.95, 1.00} */
    int refine_iters
) {
    __shared__ float s_kv[16];
    __shared__ float s_mids[15];
    if (threadIdx.x < 16) s_kv[threadIdx.x] = lut_vals[threadIdx.x];
    if (threadIdx.x < 15) s_mids[threadIdx.x] = lut_mids[threadIdx.x];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sb_glob = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int total_sb = O * n_sb;
    if (sb_glob >= total_sb) return;

    int sb_col = sb_glob % n_sb;
    size_t w_base = static_cast<size_t>(sb_glob) * 256;
    size_t imp_base = static_cast<size_t>(sb_col) * 256;

    float w[8], imp[8], s_sb[8];
    static constexpr float CLIPS3[3] = {0.85f, 0.93f, 1.00f};
    static constexpr float DCLIPS3[3] = {0.90f, 0.95f, 1.00f};

    auto lut_idx = [&](float x) -> int {
        int b = 0;
        #pragma unroll
        for (int m = 0; m < 15; ++m) b += (x > s_mids[m]) ? 1 : 0;
        return b;
    };

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        float wv = W_in[w_base + (s << 5) + lane];
        float iv = fmaxf(imp_in[imp_base + (s << 5) + lane], 1e-12f);
        w[s] = wv;
        imp[s] = iv;
        float amax = fmaxf(vo_warp_max(fabsf(wv)), 1e-30f);

        float best_err = 3.402823466e+38f;
        float best_s = 0.0f;
        int nc = (n_dclips == 3) ? 3 : 1;
        for (int ci = 0; ci < nc; ++ci) {
            float clip = (nc == 3) ? CLIPS3[ci] : 1.0f;
            #pragma unroll
            for (int si = 0; si < 2; ++si) {
                float sgn = (si == 0) ? 1.0f : -1.0f;
                float s0 = (sgn * clip * amax) / 127.0f;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float inv_s = (fabsf(s0) > 1e-30f) ? (1.0f / s0) : 0.0f;
                    float qv = s_kv[lut_idx(wv * inv_s)];
                    float num = vo_warp_sum(iv * wv * qv);
                    float den = vo_warp_sum(iv * qv * qv);
                    if (den > 1e-30f) s0 = num / den;
                }
                float inv_s = (fabsf(s0) > 1e-30f) ? (1.0f / s0) : 0.0f;
                float qv = s_kv[lut_idx(wv * inv_s)];
                float diff = wv - s0 * qv;
                float err = vo_warp_sum(iv * diff * diff);
                if ((ci == 0 && si == 0) || err < best_err) {
                    best_err = err;
                    best_s = s0;
                }
            }
        }
        s_sb[s] = best_s;
    }

    float s_max = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) s_max = fmaxf(s_max, fabsf(s_sb[s]));

    int ndc = (n_dclips == 3) ? 3 : 1;
    float d = 0.0f;
    int ls_s[8], idx[8];
    float best_sbe = 3.402823466e+38f;
    for (int ci = 0; ci < ndc; ++ci) {
        float d_clip = (ndc == 3) ? DCLIPS3[ci] : 1.0f;
        float d_t = vo_safe_f16_rt((d_clip * s_max) / 31.0f);
        float tot_e = 0.0f;
        int lt_a[8], it_a[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int ls = (d_t > 0.0f) ? static_cast<int>(fminf(fmaxf(rintf(s_sb[s] / d_t), -32.0f), 31.0f)) : 0;
            float dl = d_t * static_cast<float>(ls);
            float inv_dl = (fabsf(dl) > 1e-30f) ? (1.0f / dl) : 0.0f;
            int id = lut_idx(w[s] * inv_dl);
            float diff = w[s] - dl * s_kv[id];
            tot_e += imp[s] * diff * diff;
            lt_a[s] = ls;
            it_a[s] = id;
        }
        tot_e = vo_warp_sum(tot_e);
        if (ci == 0 || tot_e < best_sbe) {
            best_sbe = tot_e;
            d = d_t;
            #pragma unroll
            for (int s = 0; s < 8; ++s) { ls_s[s] = lt_a[s]; idx[s] = it_a[s]; }
        }
    }

    for (int it = 0; it < refine_iters; ++it) {
        float cur_e = 0.0f, suu = 0.0f, sux = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float u = static_cast<float>(ls_s[s]) * s_kv[idx[s]];
            float diff = w[s] - d * u;
            cur_e += imp[s] * diff * diff;
            suu += imp[s] * u * u;
            sux += imp[s] * u * w[s];
        }
        cur_e = vo_warp_sum(cur_e);
        suu = vo_warp_sum(suu);
        sux = vo_warp_sum(sux);
        float d_c = vo_safe_f16_rt(fmaxf((suu > 1e-24f) ? (sux / suu) : d, 0.0f));
        float cand_e = 0.0f;
        int id_c[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float dl = d_c * static_cast<float>(ls_s[s]);
            float inv_dl = (fabsf(dl) > 1e-30f) ? (1.0f / dl) : 0.0f;
            int id = lut_idx(w[s] * inv_dl);
            id_c[s] = id;
            float diff = w[s] - dl * s_kv[id];
            cand_e += imp[s] * diff * diff;
        }
        cand_e = vo_warp_sum(cand_e);
        if (cand_e < cur_e) {
            d = d_c;
            #pragma unroll
            for (int s = 0; s < 8; ++s) idx[s] = id_c[s];
        }
    }

    if (lane == 0) d_out[sb_glob] = d;
    if (lane < 8) ls_out[static_cast<size_t>(sb_glob) * 8 + lane] = ls_s[lane];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int col = (s << 5) + lane;
        if (idx_out != nullptr) idx_out[w_base + col] = idx[s];
        if (w_hat_out != nullptr) {
            w_hat_out[w_base + col] = (d * static_cast<float>(ls_s[s])) * s_kv[idx[s]];
        }
    }
}

/* -------------------------------------------------------------------------
 * Kernel 7: Fused Sub-Block Discrete Scale CD Sweep over 256 cols
 * Replaces the 49ms `for sb in range(8/16)` Python loop in `polish_sb_full_h_gpu`!
 * Modes:
 *   0 = AFFINE (q4_K/q5_K, 8x32, 25-pt (sc, mn) in [0, 63])
 *   1 = Q6K    (q6_K, 16x16, 5-pt s_i in [-128, 127])
 *   2 = IQ4XS  (iq4_xs, 8x32, LUT, 5-pt ls_s in [-32, 31])
 *   3 = 32F16  (q8_0/q4_0/iq4_nl, 8x32, closed-form FP16 d polish)
 *   4 = 32MXFP4 (mxfp4, 8x32, 3-pt {ec, ec-1, ec+1} E8M0 polish)
 * 1 warp = 1 row; G[8] held in registers across all 8/16 sub-blocks!
 * ------------------------------------------------------------------------- */
static constexpr int SUBCD_AFFINE  = 0;
static constexpr int SUBCD_Q6K     = 1;
static constexpr int SUBCD_IQ4XS   = 2;
static constexpr int SUBCD_32F16   = 3;
static constexpr int SUBCD_32MXFP4 = 4;

__global__ void k_fused_sb_subscale_cd_256(
    float* __restrict__ w_hat,           /* (O, 256) in/out */
    float* __restrict__ G_io,            /* (O, 256) in/out */
    const float* __restrict__ H_sym,     /* (256, 256) */
    const int32_t* __restrict__ q_in,    /* (O, 256) codes */
    const float* __restrict__ d_row,     /* (O,) for modes 0,1,2; nullptr for 3,4 */
    const float* __restrict__ dm_row,    /* (O,) for mode 0; nullptr otherwise */
    int32_t* __restrict__ sc_io,         /* (O, 8) for 0,2; (O, 16) for 1; nullptr for 3,4 */
    int32_t* __restrict__ mn_io,         /* (O, 8) for 0; nullptr otherwise */
    float* __restrict__ d32_io,          /* (O, 8) fp32 exact-f16 for 3,4; nullptr otherwise */
    uint8_t* __restrict__ e32_io,        /* (O, 8) for mode 4; nullptr otherwise */
    const float* __restrict__ lut_vals,  /* (16,) for modes 2,3(iq4_nl),4 */
    int O,
    int mode,
    int sub_kind                         /* for mode 3: 0=q8_0(q), 1=q4_0(q-8), 2=iq4_nl(lut[q]) */
) {
    __shared__ float s_Hbb[32][32];
    __shared__ float s_lut[16];
    int n_lut_lim = (mode == SUBCD_32MXFP4) ? 15 : 16;
    if (lut_vals != nullptr && threadIdx.x < n_lut_lim) s_lut[threadIdx.x] = lut_vals[threadIdx.x];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int valid = (row < O) ? 1 : 0;

    size_t row_off = valid ? (static_cast<size_t>(row) * 256) : 0;
    float G[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        G[k] = valid ? G_io[row_off + (k << 5) + lane] : 0.0f;
    }

    if (mode == SUBCD_Q6K) {
        float d_v = valid ? d_row[row] : 0.0f;
        float inv_dv = (fabsf(d_v) > 1e-30f) ? (1.0f / d_v) : 0.0f;
        for (int sb = 0; sb < 16; ++sb) {
            int s0 = sb << 4;
            /* Cooperative load of 16x16 H_bb into s_Hbb[0..15][0..15] */
            for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                int r0 = idx >> 4, c0 = idx & 15;
                s_Hbb[r0][c0] = H_sym[static_cast<size_t>(s0 + r0) * 256 + (s0 + c0)];
            }
            __syncthreads();

            if (valid) {
                int in16 = (lane < 16);
                float qb = in16 ? static_cast<float>(q_in[row_off + s0 + lane]) : 0.0f;
                int g_reg = sb >> 1;
                int g_lane = ((sb & 1) << 4) + (lane & 15);
                float g_sub = __shfl_sync(0xFFFFFFFFu, G[g_reg], g_lane);
                float qb_H = 0.0f;
                if (in16) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        float qj = __shfl_sync(0xFFFFFFFFu, qb, j);
                        qb_H += qj * s_Hbb[j][lane];
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) (void)__shfl_sync(0xFFFFFFFFu, qb, j);
                }
                float h_qq = vo_warp_sum(in16 ? (qb_H * qb) : 0.0f);
                float g_q = vo_warp_sum(in16 ? (g_sub * qb) : 0.0f);
                int sc_c = sc_io[static_cast<size_t>(row) * 16 + sb];
                float alpha_opt = (h_qq > 1e-24f) ? (-g_q / h_qq) : 0.0f;
                int sc_fl = static_cast<int>(fminf(fmaxf(floorf(static_cast<float>(sc_c) + alpha_opt * inv_dv), -128.0f), 127.0f));
                int cands[5] = {
                    sc_c, sc_fl, min(sc_fl + 1, 127), max(sc_c - 1, -128), min(sc_c + 1, 127)
                };
                float best_dL = 0.0f;
                int best_sc = sc_c;
                #pragma unroll
                for (int ci = 1; ci < 5; ++ci) {
                    float al = d_v * static_cast<float>(cands[ci] - sc_c);
                    float dL = al * (2.0f * g_q + al * h_qq);
                    if (dL < best_dL - 1e-12f && dL < -1e-12f) {
                        best_dL = dL;
                        best_sc = cands[ci];
                    }
                }
                if (best_sc != sc_c) {
                    if (lane == 0) sc_io[static_cast<size_t>(row) * 16 + sb] = best_sc;
                    float delta_b = (d_v * static_cast<float>(best_sc - sc_c)) * qb;
                    if (in16) w_hat[row_off + s0 + lane] += delta_b;
                    for (int j = 0; j < 16; ++j) {
                        float dj = __shfl_sync(0xFFFFFFFFu, delta_b, j);
                        if (dj != 0.0f) {
                            const float* Hrow = H_sym + static_cast<size_t>(s0 + j) * 256;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                G[k] += dj * Hrow[(k << 5) + lane];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        /* 8 sub-blocks of 32 elements each: modes 0 (AFFINE), 2 (IQ4XS), 3 (32F16), 4 (32MXFP4) */
        float d_v = (valid && d_row != nullptr) ? d_row[row] : 0.0f;
        float dm_v = (valid && dm_row != nullptr) ? dm_row[row] : 0.0f;
        float inv_dv = (fabsf(d_v) > 1e-30f) ? (1.0f / d_v) : 0.0f;
        float inv_dmv = (fabsf(dm_v) > 1e-30f) ? (1.0f / dm_v) : 0.0f;

        for (int sb = 0; sb < 8; ++sb) {
            int s0 = sb << 5;
            /* Cooperative load of 32x32 H_bb into shared memory */
            for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
                int r0 = idx >> 5, c0 = idx & 31;
                s_Hbb[r0][c0] = H_sym[static_cast<size_t>(s0 + r0) * 256 + (s0 + c0)];
            }
            __syncthreads();

            if (valid) {
                int32_t q_raw = q_in[row_off + s0 + lane];
                float ub;
                if (mode == SUBCD_AFFINE) {
                    ub = static_cast<float>(q_raw);
                } else if (mode == SUBCD_IQ4XS || mode == SUBCD_32MXFP4) {
                    ub = s_lut[q_raw];
                } else {
                    /* SUBCD_32F16 */
                    ub = (sub_kind == 0) ? static_cast<float>(q_raw)
                       : (sub_kind == 1) ? (static_cast<float>(q_raw) - 8.0f)
                       : s_lut[q_raw];
                }

                float ub_H = 0.0f;
                float h1_col = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float uj = __shfl_sync(0xFFFFFFFFu, ub, j);
                    float hij = s_Hbb[j][lane];
                    ub_H += uj * hij;
                    if (mode == SUBCD_AFFINE) h1_col += hij;
                }
                float h_uu = vo_warp_sum(ub_H * ub);
                float g_u = vo_warp_sum(G[sb] * ub);
                float delta_b = 0.0f;
                int changed = 0;

                if (mode == SUBCD_AFFINE) {
                    float h_u1 = vo_warp_sum(ub_H);
                    float h_11 = vo_warp_sum(h1_col);
                    float g_1 = vo_warp_sum(G[sb]);
                    float det_b = h_uu * h_11 - h_u1 * h_u1;
                    float alpha_opt = (det_b > 1e-24f) ? ((-h_11 * g_u + h_u1 * g_1) / det_b) : 0.0f;
                    float beta_opt  = (det_b > 1e-24f) ? ((-h_u1 * g_u + h_uu * g_1) / det_b) : 0.0f;
                    int sc_c = sc_io[static_cast<size_t>(row) * 8 + sb];
                    int mn_c = mn_io[static_cast<size_t>(row) * 8 + sb];
                    int sc_fl = static_cast<int>(fminf(fmaxf(floorf(static_cast<float>(sc_c) + alpha_opt * inv_dv), 0.0f), 63.0f));
                    int mn_fl = static_cast<int>(fminf(fmaxf(floorf(static_cast<float>(mn_c) + beta_opt * inv_dmv), 0.0f), 63.0f));
                    int sc_m[5] = {sc_c, max(sc_c - 1, 0), min(sc_c + 1, 63), sc_fl, min(sc_fl + 1, 63)};
                    int mn_m[5] = {mn_c, max(mn_c - 1, 0), min(mn_c + 1, 63), mn_fl, min(mn_fl + 1, 63)};
                    float best_dL = 0.0f;
                    int best_sc = sc_c, best_mn = mn_c;
                    #pragma unroll
                    for (int si = 0; si < 5; ++si) {
                        float al = d_v * static_cast<float>(sc_m[si] - sc_c);
                        #pragma unroll
                        for (int mi = 0; mi < 5; ++mi) {
                            float be = dm_v * static_cast<float>(mn_m[mi] - mn_c);
                            float dL = 2.0f * (al * g_u - be * g_1) + (al * al) * h_uu - 2.0f * (al * be) * h_u1 + (be * be) * h_11;
                            if (dL < best_dL) {
                                best_dL = dL;
                                best_sc = sc_m[si];
                                best_mn = mn_m[mi];
                            }
                        }
                    }
                    if (best_dL < -1e-12f && (best_sc != sc_c || best_mn != mn_c)) {
                        if (lane == 0) {
                            sc_io[static_cast<size_t>(row) * 8 + sb] = best_sc;
                            mn_io[static_cast<size_t>(row) * 8 + sb] = best_mn;
                        }
                        delta_b = (d_v * static_cast<float>(best_sc - sc_c)) * ub - (dm_v * static_cast<float>(best_mn - mn_c));
                        changed = 1;
                    }
                } else if (mode == SUBCD_IQ4XS) {
                    int sc_c = sc_io[static_cast<size_t>(row) * 8 + sb];
                    float alpha_opt = (h_uu > 1e-24f) ? (-g_u / h_uu) : 0.0f;
                    int sc_fl = static_cast<int>(fminf(fmaxf(floorf(static_cast<float>(sc_c) + alpha_opt * inv_dv), -32.0f), 31.0f));
                    int sc_m[5] = {sc_c, sc_fl, min(sc_fl + 1, 31), max(sc_c - 1, -32), min(sc_c + 1, 31)};
                    float best_dL = 0.0f;
                    int best_sc = sc_c;
                    #pragma unroll
                    for (int ci = 1; ci < 5; ++ci) {
                        float al = d_v * static_cast<float>(sc_m[ci] - sc_c);
                        float dL = al * (2.0f * g_u + al * h_uu);
                        if (dL < best_dL) {
                            best_dL = dL;
                            best_sc = sc_m[ci];
                        }
                    }
                    if (best_dL < -1e-12f && best_sc != sc_c) {
                        if (lane == 0) sc_io[static_cast<size_t>(row) * 8 + sb] = best_sc;
                        delta_b = (d_v * static_cast<float>(best_sc - sc_c)) * ub;
                        changed = 1;
                    }
                } else if (mode == SUBCD_32F16) {
                    float dc_cur = d32_io[static_cast<size_t>(row) * 8 + sb];
                    float dd_opt = (h_uu > 1e-24f) ? (-g_u / h_uu) : 0.0f;
                    float dc_cand = vo_safe_f16_rt(dc_cur + dd_opt);
                    float dd_act = dc_cand - dc_cur;
                    float dL = dd_act * (2.0f * g_u + dd_act * h_uu);
                    if (dL < -1e-12f && dd_act != 0.0f) {
                        if (lane == 0) d32_io[static_cast<size_t>(row) * 8 + sb] = dc_cand;
                        delta_b = dd_act * ub;
                        changed = 1;
                    }
                } else {
                    /* SUBCD_32MXFP4 */
                    int ec = static_cast<int>(e32_io[static_cast<size_t>(row) * 8 + sb]);
                    float dc_cur = d32_io[static_cast<size_t>(row) * 8 + sb];
                    int em[3] = {ec, max(ec - 1, 0), min(ec + 1, 254)};
                    float best_dL = 0.0f;
                    int best_e = ec;
                    float best_dn = dc_cur;
                    #pragma unroll
                    for (int ci = 1; ci < 3; ++ci) {
                        float dn = vo_e8m0_to_fp32_half(static_cast<uint8_t>(em[ci]));
                        float dd = dn - dc_cur;
                        float dL = dd * (2.0f * g_u + dd * h_uu);
                        if (dL < best_dL) {
                            best_dL = dL;
                            best_e = em[ci];
                            best_dn = dn;
                        }
                    }
                    if (best_dL < -1e-12f && best_e != ec) {
                        if (lane == 0) {
                            e32_io[static_cast<size_t>(row) * 8 + sb] = static_cast<uint8_t>(best_e);
                            d32_io[static_cast<size_t>(row) * 8 + sb] = best_dn;
                        }
                        delta_b = (best_dn - dc_cur) * ub;
                        changed = 1;
                    }
                }

                if (changed) {
                    w_hat[row_off + s0 + lane] += delta_b;
                    for (int j = 0; j < 32; ++j) {
                        float dj = __shfl_sync(0xFFFFFFFFu, delta_b, j);
                        if (dj != 0.0f) {
                            const float* Hrow = H_sym + static_cast<size_t>(s0 + j) * 256;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                G[k] += dj * Hrow[(k << 5) + lane];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (valid) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            G_io[row_off + (k << 5) + lane] = G[k];
        }
    }
}

/* -------------------------------------------------------------------------
 * Kernel 8a: Full-Superblock (8 x 32) Coupled Scale-LDLQ for MXFP4 / Q4_0 / IQ4_NL
 * Replaces the entire Python `for bi in range(8):` loop + outer 32-col diffusion
 * in `mxfp4_coupled_e8m0_sb_ldlq` & `q40_iq4nl_coupled_5pt_sb_ldlq`!
 * mode: 0 = MXFP4 (4 E8M0 offsets {0,-1,-2,+1}), 1 = Q4_0 (10 cands), 2 = IQ4_NL (10 cands)
 * ------------------------------------------------------------------------- */
__global__ void k_fused_32blk_ldlq_256(
    const float* __restrict__ W_perm,     /* (O, 256) in block-order col_perm */
    const float* __restrict__ P_pad_all,  /* (8, 7, 4, 32) */
    const float* __restrict__ H_bb_pi,    /* (8, 32, 32) in intra-block pi order */
    const int32_t* __restrict__ pi_all,   /* (8, 32) */
    const float* __restrict__ T32_all,    /* (7, 32, 256) precomputed U_bb^{-1} U[b0:b1, :] */
    const int32_t* __restrict__ b_ord,    /* (8,) maps bi -> orig_b */
    const float* __restrict__ lut_vals,   /* (16,) for modes 0, 2 */
    const float* __restrict__ lut_mids,   /* (15,) for modes 0, 2 */
    uint8_t* __restrict__ e_out,          /* (O, 8) for mode 0 */
    float* __restrict__ d_out,            /* (O, 8) for modes 1, 2 (exact f16-rounded) */
    int32_t* __restrict__ c_out,          /* (O, 8, 32) in orig block & native col order */
    float* __restrict__ wh_out,           /* (O, 8, 32) in orig block & native col order */
    int O,
    int mode
) {
    __shared__ float s_Hpi[32][32];
    __shared__ float s_P[7][4][32];
    __shared__ int32_t s_pi[32];
    __shared__ float s_lv[16];
    __shared__ float s_lm[15];
    int n_lut_lim = (mode == 0) ? 15 : 16;
    int n_mids = (mode == 0) ? 14 : 15;
    if (lut_vals != nullptr && threadIdx.x < n_lut_lim) s_lv[threadIdx.x] = lut_vals[threadIdx.x];
    if (lut_mids != nullptr && threadIdx.x < n_mids) s_lm[threadIdx.x] = lut_mids[threadIdx.x];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int valid = (row < O) ? 1 : 0;

    size_t row_off = valid ? (static_cast<size_t>(row) * 256) : 0;
    float W[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        W[k] = valid ? W_perm[row_off + (k << 5) + lane] : 0.0f;
    }

    static constexpr int DE_MX[4] = {0, -1, -2, 1};
    static constexpr float CLIPS5[5] = {0.82f, 0.88f, 0.93f, 0.97f, 1.00f};
    static constexpr float MULTS5[5] = {0.88f, 0.94f, 1.00f, 1.06f, -1.00f};
    int C = (mode == 0) ? 4 : 5;
    int qkind = (mode == 1) ? KIND_Q4_0_TRUNC : KIND_LUT;

    for (int bi = 0; bi < 8; ++bi) {
        for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
            int r0 = idx >> 5, c0 = idx & 31;
            s_Hpi[r0][c0] = H_bb_pi[(static_cast<size_t>(bi) * 32 + r0) * 32 + c0];
        }
        for (int idx = threadIdx.x; idx < 7 * 4 * 32; idx += blockDim.x) {
            int k = idx >> 7;
            int r = (idx >> 5) & 3;
            int c = idx & 31;
            s_P[k][r][c] = P_pad_all[((static_cast<size_t>(bi) * 7 + k) * 4 + r) * 32 + c];
        }
        if (threadIdx.x < 32) {
            s_pi[threadIdx.x] = (pi_all != nullptr) ? pi_all[bi * 32 + threadIdx.x] : threadIdx.x;
        }
        __syncthreads();

        if (valid) {
            float wb_nat = W[bi];
            int p_lane = s_pi[lane];
            float wb_pi = __shfl_sync(0xFFFFFFFFu, wb_nat, p_lane);
            float amax = vo_warp_max(fabsf(wb_nat));

            int e0 = 0;
            float d0_ls = 0.0f;
            if (mode == 0 && amax > 0.0f) {
                e0 = static_cast<int>(fminf(fmaxf(floorf(log2f(fmaxf(amax, 1e-30f))) - 2.0f + 127.0f, 0.0f), 254.0f));
            } else if (mode != 0 && amax > 0.0f) {
                /* Exact 5-pt x 2-sign weighted-LS base scale d0 (matches fit_q40_iq4nl_5pt_base!) */
                float imp_pi = fmaxf(s_Hpi[lane][lane], 1e-12f);
                float denom = (mode == 1) ? 8.0f : 127.0f;
                float best_ls_e = 3.402823466e+38f;
                for (int k5 = 0; k5 < 5; ++k5) {
                    float clip = CLIPS5[k5];
                    #pragma unroll
                    for (int sg = 0; sg < 2; ++sg) {
                        float d_t = ((sg == 0 ? 1.0f : -1.0f) * clip * amax) / denom;
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            float inv_dt = (fabsf(d_t) > 1e-30f) ? (1.0f / d_t) : 0.0f;
                            int32_t cv = 0;
                            float qv = vo_quant_scalar(wb_pi, 1.0f, inv_dt, 0.0f, qkind, 0.0f, 15.0f, s_lv, s_lm, nullptr, n_mids, cv);
                            float num = vo_warp_sum(imp_pi * wb_pi * qv);
                            float den = vo_warp_sum(imp_pi * qv * qv);
                            if (den > 1e-30f) d_t = num / den;
                        }
                        d_t = vo_safe_f16_rt(d_t);
                        float inv_dt = (fabsf(d_t) > 1e-30f) ? (1.0f / d_t) : 0.0f;
                        int32_t cv = 0;
                        float wq = vo_quant_scalar(wb_pi, d_t, inv_dt, 0.0f, qkind, 0.0f, 15.0f, s_lv, s_lm, nullptr, n_mids, cv);
                        float df = wb_pi - wq;
                        float er = vo_warp_sum(imp_pi * df * df);
                        if ((k5 == 0 && sg == 0) || er < best_ls_e) {
                            best_ls_e = er;
                            d0_ls = d_t;
                        }
                    }
                }
            }

            float best_err = 3.402823466e+38f;
            float best_wh_pi = 0.0f;
            int32_t best_c_pi = 0;
            uint8_t best_e = 0;
            float best_d = 0.0f;

            for (int ci = 0; ci < C; ++ci) {
                float dc = 0.0f;
                uint8_t ec_u = 0;
                if (mode == 0) {
                    int ec = (amax > 0.0f) ? min(max(e0 + DE_MX[ci], 0), 254) : 0;
                    ec_u = static_cast<uint8_t>(ec);
                    dc = vo_e8m0_to_fp32_half(ec_u);
                } else {
                    dc = vo_safe_f16_rt(d0_ls * MULTS5[ci]);
                }
                float idc = (fabsf(dc) > 1e-30f) ? (1.0f / dc) : 0.0f;

                float w_work = wb_pi;
                float q_val_me = 0.0f;
                int32_t c_me = 0;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    int j0 = b << 2;
                    float my_err = 0.0f;
                    if (lane >= j0 && lane < j0 + 4) {
                        int32_t cv = 0;
                        float qv = vo_quant_scalar(
                            w_work, dc, idc, 0.0f, qkind, 0.0f, 15.0f,
                            s_lv, s_lm, nullptr, n_mids, cv
                        );
                        c_me = cv;
                        q_val_me = qv;
                        my_err = w_work - qv;
                    }
                    float e_0 = __shfl_sync(0xFFFFFFFFu, my_err, j0 + 0);
                    float e_1 = __shfl_sync(0xFFFFFFFFu, my_err, j0 + 1);
                    float e_2 = __shfl_sync(0xFFFFFFFFu, my_err, j0 + 2);
                    float e_3 = __shfl_sync(0xFFFFFFFFu, my_err, j0 + 3);
                    if (b < 7 && lane >= j0 + 4) {
                        float acc = e_0 * s_P[b][0][lane];
                        acc += e_1 * s_P[b][1][lane];
                        acc += e_2 * s_P[b][2][lane];
                        acc += e_3 * s_P[b][3][lane];
                        w_work -= acc;
                    }
                }
                float diff = q_val_me - wb_pi;
                float hd = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float dj = __shfl_sync(0xFFFFFFFFu, diff, j);
                    hd += dj * s_Hpi[j][lane];
                }
                float err = vo_warp_sum(diff * hd);
                if (ci == 0 || err < best_err) {
                    best_err = err;
                    best_wh_pi = q_val_me;
                    best_c_pi = c_me;
                    best_e = ec_u;
                    best_d = dc;
                }
            }

            /* Scatter from pi order back to native 0..31 col order */
            int orig_b = b_ord[bi];
            size_t out_off = row_off + static_cast<size_t>(orig_b) * 32;
            c_out[out_off + p_lane] = best_c_pi;
            wh_out[out_off + p_lane] = best_wh_pi;
            if (lane == 0) {
                if (mode == 0) e_out[static_cast<size_t>(row) * 8 + orig_b] = best_e;
                else d_out[static_cast<size_t>(row) * 8 + orig_b] = best_d;
            }

            /* Outer 32-col Schur diffusion into remaining blocks (bi+1..7) */
            if (bi < 7) {
                /* Recover best_wh in native order via shared/register shuffle: since p_lane is a bijection,
                   we know wb_pi - best_wh_pi is the error at column p_lane; diffuse using T32_all[bi]
                   which is indexed in native col order (row r of T32_all[bi] corresponds to col r in 0..31)! */
                float res_pi = wb_pi - best_wh_pi;
                const float* Tbi = T32_all + static_cast<size_t>(bi) * 32 * 256;
                for (int j = 0; j < 32; ++j) {
                    float rj = __shfl_sync(0xFFFFFFFFu, res_pi, j);
                    int col_j = s_pi[j];
                    if (rj != 0.0f) {
                        const float* Trow = Tbi + static_cast<size_t>(col_j) * 256;
                        for (int k = bi + 1; k < 8; ++k) {
                            W[k] -= rj * Trow[(k << 5) + lane];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* -------------------------------------------------------------------------
 * Kernel 8b: Full-Superblock (8 x 32) Coupled Scale+Code CD Sweep for MXFP4 / Q4_0 / IQ4_NL
 * Replaces the entire Python `for bi in range(8):` loop in `mxfp4_coupled_e8m0_cd_sb`
 * & `q40_iq4nl_coupled_cd_sb` (including closed-form FP16 d Newton polish for Q4_0/IQ4_NL)!
 * 1 warp = 1 row; G[8] and w_hat[8] held in registers across all 8 blocks!
 * ------------------------------------------------------------------------- */
__global__ void k_fused_32blk_cd_sweep_256(
    float* __restrict__ w_hat_io,         /* (O, 256) in/out */
    int32_t* __restrict__ c_io,           /* (O, 256) in/out */
    float* __restrict__ G_io,             /* (O, 256) in/out */
    uint8_t* __restrict__ e_io,           /* (O, 8) in/out for mode 0 */
    float* __restrict__ d_io,             /* (O, 8) in/out exact f16-rounded */
    const float* __restrict__ H_sym,      /* (256, 256) */
    const float* __restrict__ H32_inv,    /* (8, 32, 32) */
    const float* __restrict__ P_pad_all,  /* (8, 7, 4, 32) */
    const float* __restrict__ H_bb_pi,    /* (8, 32, 32) in pi order */
    const int32_t* __restrict__ pi_all,   /* (8, 32) */
    const float* __restrict__ lut_vals,   /* (16,) for modes 0, 2 */
    const float* __restrict__ lut_mids,   /* (15,) for modes 0, 2 */
    int O,
    int mode                              /* 0 = MXFP4, 1 = Q4_0, 2 = IQ4_NL */
) {
    __shared__ float s_Hpi[32][32];
    __shared__ float s_Hinv[32][32];
    __shared__ float s_Hbb[32][32];
    __shared__ float s_P[7][4][32];
    __shared__ int32_t s_pi[32];
    __shared__ float s_lv[16];
    __shared__ float s_lm[15];
    int n_lut_lim = (mode == 0) ? 15 : 16;
    int n_mids = (mode == 0) ? 14 : 15;
    if (lut_vals != nullptr && threadIdx.x < n_lut_lim) s_lv[threadIdx.x] = lut_vals[threadIdx.x];
    if (lut_mids != nullptr && threadIdx.x < n_mids) s_lm[threadIdx.x] = lut_mids[threadIdx.x];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int valid = (row < O) ? 1 : 0;

    size_t row_off = valid ? (static_cast<size_t>(row) * 256) : 0;
    float G[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        G[k] = valid ? G_io[row_off + (k << 5) + lane] : 0.0f;
    }

    static constexpr int DE_MX[4] = {0, -1, -2, 1};
    static constexpr float MULTS5[5] = {0.90f, 0.95f, 1.05f, 1.10f, -1.00f};
    int C = (mode == 0) ? 6 : 5;
    int qkind = (mode == 1) ? KIND_Q4_0_TRUNC : KIND_LUT;

    for (int bi = 0; bi < 8; ++bi) {
        int s0 = bi << 5;
        for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
            int r0 = idx >> 5, c0 = idx & 31;
            s_Hpi[r0][c0]  = H_bb_pi[(static_cast<size_t>(bi) * 32 + r0) * 32 + c0];
            s_Hinv[r0][c0] = H32_inv[(static_cast<size_t>(bi) * 32 + r0) * 32 + c0];
            s_Hbb[r0][c0]  = H_sym[static_cast<size_t>(s0 + r0) * 256 + (s0 + c0)];
        }
        for (int idx = threadIdx.x; idx < 7 * 4 * 32; idx += blockDim.x) {
            int k = idx >> 7;
            int r = (idx >> 5) & 3;
            int c = idx & 31;
            s_P[k][r][c] = P_pad_all[((static_cast<size_t>(bi) * 7 + k) * 4 + r) * 32 + c];
        }
        if (threadIdx.x < 32) {
            s_pi[threadIdx.x] = (pi_all != nullptr) ? pi_all[bi * 32 + threadIdx.x] : threadIdx.x;
        }
        __syncthreads();

        if (valid) {
            float w_cur = w_hat_io[row_off + s0 + lane];
            float g_b = G[bi];
            /* Newton target: w_tgt = w_cur - G_b @ H32_inv[bi] */
            float gh = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                float gj = __shfl_sync(0xFFFFFFFFu, g_b, j);
                gh += gj * s_Hinv[j][lane];
            }
            float w_tgt = w_cur - gh;

            int p_lane = s_pi[lane];
            float w_tgt_pi = __shfl_sync(0xFFFFFFFFu, w_tgt, p_lane);
            float w_cur_pi = __shfl_sync(0xFFFFFFFFu, w_cur, p_lane);
            float g_b_pi   = __shfl_sync(0xFFFFFFFFu, g_b, p_lane);

            int ec_cur = (mode == 0) ? static_cast<int>(e_io[static_cast<size_t>(row) * 8 + bi]) : 0;
            float d_cur = d_io[static_cast<size_t>(row) * 8 + bi];
            float amax_t = (mode == 0) ? vo_warp_max(fabsf(w_tgt)) : 0.0f;
            int e_tgt = 0;
            if (mode == 0 && amax_t > 0.0f) {
                e_tgt = static_cast<int>(fminf(fmaxf(floorf(log2f(fmaxf(amax_t, 1e-30f))) - 2.0f + 127.0f, 0.0f), 254.0f));
            }

            float best_dL = 0.0f;
            int best_ci = -1;
            float best_wh_pi = w_cur_pi;
            int32_t best_c_pi = 0;
            uint8_t best_e = static_cast<uint8_t>(ec_cur);
            float best_d = d_cur;

            for (int ci = 0; ci < C; ++ci) {
                float dc = 0.0f;
                uint8_t ec_u = 0;
                if (mode == 0) {
                    int ec = 0;
                    if (ci < 4) {
                        ec = (ec_cur > 0) ? min(max(ec_cur + DE_MX[ci], 1), 254) : 0;
                    } else if (ci == 4) {
                        ec = (amax_t > 0.0f) ? min(max(e_tgt, 1), 254) : 0;
                    } else {
                        ec = (amax_t > 0.0f) ? min(max(e_tgt - 1, 1), 254) : 0;
                    }
                    ec_u = static_cast<uint8_t>(ec);
                    dc = vo_e8m0_to_fp32_half(ec_u);
                } else {
                    dc = vo_safe_f16_rt(d_cur * MULTS5[ci]);
                }
                float idc = (fabsf(dc) > 1e-30f) ? (1.0f / dc) : 0.0f;

                float w_work = w_tgt_pi;
                float q_val_me = 0.0f;
                int32_t c_me = 0;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    int j0 = b << 2;
                    float my_err = 0.0f;
                    if (lane >= j0 && lane < j0 + 4) {
                        int32_t cv = 0;
                        float qv = vo_quant_scalar(
                            w_work, dc, idc, 0.0f, qkind, 0.0f, 15.0f,
                            s_lv, s_lm, nullptr, n_mids, cv
                        );
                        c_me = cv;
                        q_val_me = qv;
                        my_err = w_work - qv;
                    }
                    float e_0 = __shfl_sync(0xFFFFFFFFu, my_err, j0 + 0);
                    float e_1 = __shfl_sync(0xFFFFFFFFu, my_err, j0 + 1);
                    float e_2 = __shfl_sync(0xFFFFFFFFu, my_err, j0 + 2);
                    float e_3 = __shfl_sync(0xFFFFFFFFu, my_err, j0 + 3);
                    if (b < 7 && lane >= j0 + 4) {
                        float acc = e_0 * s_P[b][0][lane];
                        acc += e_1 * s_P[b][1][lane];
                        acc += e_2 * s_P[b][2][lane];
                        acc += e_3 * s_P[b][3][lane];
                        w_work -= acc;
                    }
                }
                float dq_pi = q_val_me - w_cur_pi;
                float hdq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float dj = __shfl_sync(0xFFFFFFFFu, dq_pi, j);
                    hdq += dj * s_Hpi[j][lane];
                }
                float dL = vo_warp_sum(dq_pi * (2.0f * g_b_pi + hdq));
                if (dL < best_dL) {
                    best_dL = dL;
                    best_ci = ci;
                    best_wh_pi = q_val_me;
                    best_c_pi = c_me;
                    best_e = ec_u;
                    best_d = dc;
                }
            }

            if (best_ci >= 0 && best_dL < -1e-12f) {
                if (lane == 0) {
                    if (mode == 0) e_io[static_cast<size_t>(row) * 8 + bi] = best_e;
                    d_io[static_cast<size_t>(row) * 8 + bi] = best_d;
                }
                d_cur = best_d;
                c_io[row_off + s0 + p_lane] = best_c_pi;
                w_hat_io[row_off + s0 + p_lane] = best_wh_pi;
                __syncwarp(0xFFFFFFFFu);
                float dq_pi = best_wh_pi - w_cur_pi;
                for (int j = 0; j < 32; ++j) {
                    float dj = __shfl_sync(0xFFFFFFFFu, dq_pi, j);
                    int col_j = s_pi[j];
                    if (dj != 0.0f) {
                        const float* Hrow = H_sym + static_cast<size_t>(s0 + col_j) * 256;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            G[k] += dj * Hrow[(k << 5) + lane];
                        }
                    }
                }
            }

            /* For Q4_0 / IQ4_NL: closed-form fixed-code FP16 d Newton polish under full H_eff */
            if (mode != 0) {
                int32_t cv = c_io[row_off + s0 + lane];
                float ub = (mode == 1) ? (static_cast<float>(cv) - 8.0f) : s_lv[cv];
                float ub_H = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float uj = __shfl_sync(0xFFFFFFFFu, ub, j);
                    ub_H += uj * s_Hbb[j][lane];
                }
                float h_uu = vo_warp_sum(ub_H * ub);
                float g_u = vo_warp_sum(G[bi] * ub);
                float dd_opt = (h_uu > 1e-24f) ? (-g_u / h_uu) : 0.0f;
                float dc_cand = vo_safe_f16_rt(d_cur + dd_opt);
                float dd_act = dc_cand - d_cur;
                float dL2 = dd_act * (2.0f * g_u + dd_act * h_uu);
                if (dL2 < -1e-12f && dd_act != 0.0f) {
                    if (lane == 0) d_io[static_cast<size_t>(row) * 8 + bi] = dc_cand;
                    float db2 = dd_act * ub;
                    w_hat_io[row_off + s0 + lane] += db2;
                    for (int j = 0; j < 32; ++j) {
                        float dj = __shfl_sync(0xFFFFFFFFu, db2, j);
                        if (dj != 0.0f) {
                            const float* Hrow = H_sym + static_cast<size_t>(s0 + j) * 256;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                G[k] += dj * Hrow[(k << 5) + lane];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            G_io[row_off + (k << 5) + lane] = G[k];
        }
    }
}

/* ---------------- C ABI Exports for V11.2 Kernels ---------------- */
VO_EXPORT int verifopt_fused_fit_qkx2_256(
    const float* W_in, const float* imp_in,
    float* d_out, float* dmin_out, int32_t* sc_out, int32_t* mn_out,
    int32_t* q_out, float* w_hat_out,
    int O, int n_sb, int qmax, int refine_iters, void* stream_ptr
) {
    if (O <= 0 || n_sb <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total_sb = O * n_sb;
    constexpr int warps_per_blk = 4;
    int blocks = (total_sb + warps_per_blk - 1) / warps_per_blk;
    k_fused_fit_qkx2_256<<<blocks, warps_per_blk * 32, 0, stream>>>(
        W_in, imp_in, d_out, dmin_out, sc_out, mn_out, q_out, w_hat_out,
        O, n_sb, qmax, refine_iters
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_fit_q6k_256(
    const float* W_in, const float* imp_in,
    float* d_out, int32_t* s_out, int32_t* q_out, float* w_hat_out,
    int O, int n_sb, int n_clips, int refine_iters, void* stream_ptr
) {
    if (O <= 0 || n_sb <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total_sb = O * n_sb;
    constexpr int warps_per_blk = 4;
    int blocks = (total_sb + warps_per_blk - 1) / warps_per_blk;
    k_fused_fit_q6k_256<<<blocks, warps_per_blk * 32, 0, stream>>>(
        W_in, imp_in, d_out, s_out, q_out, w_hat_out,
        O, n_sb, n_clips, refine_iters
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_fit_iq4xs_256(
    const float* W_in, const float* imp_in,
    const float* lut_vals, const float* lut_mids,
    float* d_out, int32_t* ls_out, int32_t* idx_out, float* w_hat_out,
    int O, int n_sb, int n_dclips, int refine_iters, void* stream_ptr
) {
    if (O <= 0 || n_sb <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int total_sb = O * n_sb;
    constexpr int warps_per_blk = 4;
    int blocks = (total_sb + warps_per_blk - 1) / warps_per_blk;
    k_fused_fit_iq4xs_256<<<blocks, warps_per_blk * 32, 0, stream>>>(
        W_in, imp_in, lut_vals, lut_mids, d_out, ls_out, idx_out, w_hat_out,
        O, n_sb, n_dclips, refine_iters
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_sb_subscale_cd_256(
    float* w_hat, float* G_io, const float* H_sym, const int32_t* q_in,
    const float* d_row, const float* dm_row,
    int32_t* sc_io, int32_t* mn_io, float* d32_io, uint8_t* e32_io,
    const float* lut_vals, int O, int mode, int sub_kind, void* stream_ptr
) {
    if (O <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int warps_per_blk = 4;
    int blocks = (O + warps_per_blk - 1) / warps_per_blk;
    k_fused_sb_subscale_cd_256<<<blocks, warps_per_blk * 32, 0, stream>>>(
        w_hat, G_io, H_sym, q_in, d_row, dm_row, sc_io, mn_io, d32_io, e32_io,
        lut_vals, O, mode, sub_kind
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_32blk_ldlq_256(
    const float* W_perm, const float* P_pad_all, const float* H_bb_pi,
    const int32_t* pi_all, const float* T32_all, const int32_t* b_ord,
    const float* lut_vals, const float* lut_mids,
    uint8_t* e_out, float* d_out, int32_t* c_out, float* wh_out,
    int O, int mode, void* stream_ptr
) {
    if (O <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int warps_per_blk = 4;
    int blocks = (O + warps_per_blk - 1) / warps_per_blk;
    k_fused_32blk_ldlq_256<<<blocks, warps_per_blk * 32, 0, stream>>>(
        W_perm, P_pad_all, H_bb_pi, pi_all, T32_all, b_ord, lut_vals, lut_mids,
        e_out, d_out, c_out, wh_out, O, mode
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int verifopt_fused_32blk_cd_sweep_256(
    float* w_hat_io, int32_t* c_io, float* G_io,
    uint8_t* e_io, float* d_io,
    const float* H_sym, const float* H32_inv, const float* P_pad_all,
    const float* H_bb_pi, const int32_t* pi_all,
    const float* lut_vals, const float* lut_mids,
    int O, int mode, void* stream_ptr
) {
    if (O <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int warps_per_blk = 4;
    int blocks = (O + warps_per_blk - 1) / warps_per_blk;
    k_fused_32blk_cd_sweep_256<<<blocks, warps_per_blk * 32, 0, stream>>>(
        w_hat_io, c_io, G_io, e_io, d_io,
        H_sym, H32_inv, P_pad_all, H_bb_pi, pi_all,
        lut_vals, lut_mids, O, mode
    );
    return static_cast<int>(cudaGetLastError());
}

/* =========================================================================
 * VerifOpt V13 Universal Modality-Agnostic Strict IEEE-754 Kernels (ABI 1200)
 *   - vopt_generic_block_quant_affine_f32
 *   - vopt_generic_block_ldlq_affine_f32
 *   - vopt_generic_morton3d_u64
 *   - vopt_generic_quat_canonicalize_f32
 * ========================================================================= */

__device__ __forceinline__ float vo_halfwarp_min(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

/* -------------------------------------------------------------------------
 * Universal Kernel A: Generic Groupwise Affine/Symmetric Block Quantizer
 * Supports bits in {2,3,4,5,6,8}, group_size in {16,32,64,128},
 * symmetric in {0,1}, fp16_scales in {0,1}, arbitrary clip_ratios (<=16),
 * and optional per-column importance weights broadcast per row.
 * ------------------------------------------------------------------------- */
__global__ void k_generic_block_quant_affine_f32(
    const float* __restrict__ W_in,          /* (N_groups, G) contiguous */
    const float* __restrict__ imp_in,        /* (n_g_row, G) or nullptr */
    const float* __restrict__ clip_ratios,   /* (n_clips,) or nullptr */
    uint8_t* __restrict__ codes_out,         /* (N_groups, G) */
    float* __restrict__ scales_out,          /* (N_groups,) */
    float* __restrict__ zeros_out,           /* (N_groups,) */
    float* __restrict__ W_hat_out,           /* (N_groups, G) or nullptr */
    int N_groups,
    int n_g_row,
    int G,
    int bits,
    int symmetric,
    int fp16_scales,
    int n_clips
) {
    __shared__ float s_clips[16];
    int eff_clips = (clip_ratios != nullptr && n_clips > 0) ? min(n_clips, 16) : 1;
    if (threadIdx.x < eff_clips) {
        s_clips[threadIdx.x] = (clip_ratios != nullptr && n_clips > 0) ? clip_ratios[threadIdx.x] : 1.0f;
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_blk = blockDim.x >> 5;

    int grp = 0;
    int sub_lane = lane;
    int E = 1;
    bool is_half = (G == 16);
    if (is_half) {
        int sub_w = lane >> 4;
        sub_lane = lane & 15;
        grp = (blockIdx.x * warps_per_blk + warp_id) * 2 + sub_w;
        E = 1;
    } else {
        grp = blockIdx.x * warps_per_blk + warp_id;
        E = G >> 5;  /* 1 for 32, 2 for 64, 4 for 128 */
    }
    if (grp >= N_groups) return;

    int g_col = (n_g_row > 0) ? (grp % n_g_row) : 0;
    size_t g_off = static_cast<size_t>(grp) * static_cast<size_t>(G);
    size_t i_off = static_cast<size_t>(g_col) * static_cast<size_t>(G);
    int stride = is_half ? 16 : 32;

    float w[4];
    float imp[4];
    float loc_min = 1e38f;
    float loc_max = -1e38f;
    float loc_amax = 0.0f;

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        if (e < E) {
            int j = e * stride + sub_lane;
            float v = W_in[g_off + j];
            w[e] = v;
            imp[e] = (imp_in != nullptr) ? fmaxf(imp_in[i_off + j], 1e-12f) : 1.0f;
            loc_min = fminf(loc_min, v);
            loc_max = fmaxf(loc_max, v);
            loc_amax = fmaxf(loc_amax, fabsf(v));
        } else {
            w[e] = 0.0f;
            imp[e] = 0.0f;
        }
    }

    float g_min = is_half ? vo_halfwarp_min(loc_min) : vo_warp_min(loc_min);
    float g_max = is_half ? vo_halfwarp_max(loc_max) : vo_warp_max(loc_max);
    float g_amax = is_half ? vo_halfwarp_max(loc_amax) : vo_warp_max(loc_amax);

    int qmax_u = (1 << bits) - 1;
    float qmax_uf = static_cast<float>(qmax_u);
    int qmax_s = (1 << (bits - 1)) - 1;
    float qmax_sf = static_cast<float>(qmax_s);

    float best_err = 1e38f;
    float best_scale = 0.0f;
    float best_zero = 0.0f;
    uint8_t best_c[4] = {0, 0, 0, 0};
    float best_wh[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int ci = 0; ci < eff_clips; ++ci) {
        float r = s_clips[ci];
        float sc = 0.0f;
        float zp = 0.0f;
        if (symmetric != 0) {
            float sc_raw = __fmul_rn(g_amax, r) / qmax_sf;
            sc = (fp16_scales != 0) ? vo_safe_f16_rt(sc_raw) : sc_raw;
            zp = 0.0f;
        } else {
            float lo = g_min;
            float hi = g_max;
            if (r < 1.0f) {
                float mid = __fmul_rn(0.5f, __fadd_rn(g_min, g_max));
                float half = __fmul_rn(__fmul_rn(0.5f, __fsub_rn(g_max, g_min)), r);
                lo = __fsub_rn(mid, half);
                hi = __fadd_rn(mid, half);
            }
            float sc_raw = __fsub_rn(hi, lo) / qmax_uf;
            sc = (fp16_scales != 0) ? vo_safe_f16_rt(sc_raw) : sc_raw;
            zp = (fp16_scales != 0) ? vo_safe_f16_rt(lo) : lo;
        }

        float inv_sc = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
        float loc_err = 0.0f;
        uint8_t cur_c[4] = {0, 0, 0, 0};
        float cur_wh[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (e < E) {
                float wh_v = 0.0f;
                int c_i = 0;
                if (symmetric != 0) {
                    if (sc > 1e-30f) {
                        float qs = fminf(fmaxf(rintf(__fmul_rn(w[e], inv_sc)), -qmax_sf), qmax_sf);
                        c_i = static_cast<int>(qs) + qmax_s;
                        wh_v = __fmul_rn(sc, qs);
                    } else {
                        c_i = qmax_s;
                        wh_v = 0.0f;
                    }
                } else {
                    if (sc > 1e-30f) {
                        float qf = fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(w[e], zp), inv_sc)), 0.0f), qmax_uf);
                        c_i = static_cast<int>(qf);
                        wh_v = __fadd_rn(__fmul_rn(sc, qf), zp);
                    } else {
                        c_i = 0;
                        wh_v = zp;
                    }
                }
                cur_c[e] = static_cast<uint8_t>(c_i);
                cur_wh[e] = wh_v;
                float diff = __fsub_rn(w[e], wh_v);
                loc_err = __fadd_rn(loc_err, __fmul_rn(imp[e], __fmul_rn(diff, diff)));
            }
        }

        float err = is_half ? vo_halfwarp_sum(loc_err) : vo_warp_sum(loc_err);
        if (ci == 0 || err < best_err) {
            best_err = err;
            best_scale = sc;
            best_zero = zp;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                best_c[e] = cur_c[e];
                best_wh[e] = cur_wh[e];
            }
        }
    }

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        if (e < E) {
            int j = e * stride + sub_lane;
            codes_out[g_off + j] = best_c[e];
            if (W_hat_out != nullptr) {
                W_hat_out[g_off + j] = best_wh[e];
            }
        }
    }
    if (sub_lane == 0) {
        scales_out[grp] = best_scale;
        zeros_out[grp] = best_zero;
    }
}

/* -------------------------------------------------------------------------
 * Universal Kernel B: Generic 4-Col Schur-LDLQ on Groupwise Affine/Symmetric
 * Takes upper-triangular inverse Cholesky U_block (B, B), B <= 256, B % 4 == 0,
 * B % group_size == 0. Solves 4x4 upper-triangular pivot in registers directly!
 * ------------------------------------------------------------------------- */
__global__ void k_generic_block_ldlq_affine_f32(
    const float* __restrict__ W_in,       /* (M, B) */
    const float* __restrict__ U_block,    /* (B, B) upper triangular */
    const float* __restrict__ scales_in,  /* (M, n_g) */
    const float* __restrict__ zeros_in,   /* (M, n_g) */
    uint8_t* __restrict__ codes_out,      /* (M, B) */
    float* __restrict__ W_hat_out,        /* (M, B) */
    int M,
    int B,
    int group_size,
    int bits,
    int symmetric
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= M) return;

    int K = (B + 31) >> 5;  /* <= 8 */
    int nb4 = B >> 2;
    int n_g = B / group_size;
    size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(B);
    size_t g_row_off = static_cast<size_t>(row) * static_cast<size_t>(n_g);

    int qmax_u = (1 << bits) - 1;
    float qmax_uf = static_cast<float>(qmax_u);
    int qmax_s = (1 << (bits - 1)) - 1;
    float qmax_sf = static_cast<float>(qmax_s);

    float w[8];
    float wh[8];
    uint8_t cd[8];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int col = (k << 5) + lane;
        if (k < K && col < B) {
            w[k] = W_in[row_off + col];
        } else {
            w[k] = 0.0f;
        }
        wh[k] = 0.0f;
        cd[k] = 0u;
    }

    for (int b = 0; b < nb4; ++b) {
        int j0 = b << 2;
        int k_own = j0 >> 5;
        int l0 = j0 & 31;

        float my_err = 0.0f;
        if (lane >= l0 && lane < l0 + 4) {
            int col = j0 + (lane - l0);
            int g_idx = col / group_size;
            float sc = scales_in[g_row_off + g_idx];
            float zp = (symmetric != 0) ? 0.0f : zeros_in[g_row_off + g_idx];
            float wb = w[k_own];
            float q_val = 0.0f;
            int c_i = 0;
            if (symmetric != 0) {
                if (sc > 1e-30f) {
                    float qs = fminf(fmaxf(rintf(__fmul_rn(wb, 1.0f / sc)), -qmax_sf), qmax_sf);
                    c_i = static_cast<int>(qs) + qmax_s;
                    q_val = __fmul_rn(sc, qs);
                } else {
                    c_i = qmax_s;
                    q_val = 0.0f;
                }
            } else {
                if (sc > 1e-30f) {
                    float qf = fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(wb, zp), 1.0f / sc)), 0.0f), qmax_uf);
                    c_i = static_cast<int>(qf);
                    q_val = __fadd_rn(__fmul_rn(sc, qf), zp);
                } else {
                    c_i = 0;
                    q_val = zp;
                }
            }
            cd[k_own] = static_cast<uint8_t>(c_i);
            wh[k_own] = q_val;
            my_err = __fsub_rn(wb, q_val);
        }

        float r0 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 0);
        float r1 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 1);
        float r2 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 2);
        float r3 = __shfl_sync(0xFFFFFFFFu, my_err, l0 + 3);

        if (b + 1 < nb4 && (r0 != 0.0f || r1 != 0.0f || r2 != 0.0f || r3 != 0.0f)) {
            const float* U0 = U_block + static_cast<size_t>(j0 + 0) * B;
            const float* U1 = U0 + B;
            const float* U2 = U1 + B;
            const float* U3 = U2 + B;

            float u00 = U0[j0 + 0];
            float u01 = U0[j0 + 1];
            float u02 = U0[j0 + 2];
            float u03 = U0[j0 + 3];
            float u11 = U1[j0 + 1];
            float u12 = U1[j0 + 2];
            float u13 = U1[j0 + 3];
            float u22 = U2[j0 + 2];
            float u23 = U2[j0 + 3];
            float u33 = U3[j0 + 3];

            float x0 = (fabsf(u00) > 1e-30f) ? (r0 / u00) : 0.0f;
            float x1 = (fabsf(u11) > 1e-30f) ? (__fsub_rn(r1, __fmul_rn(x0, u01)) / u11) : 0.0f;
            float x2 = (fabsf(u22) > 1e-30f) ? (__fsub_rn(__fsub_rn(r2, __fmul_rn(x0, u02)), __fmul_rn(x1, u12)) / u22) : 0.0f;
            float x3 = (fabsf(u33) > 1e-30f) ? (__fsub_rn(__fsub_rn(__fsub_rn(r3, __fmul_rn(x0, u03)), __fmul_rn(x1, u13)), __fmul_rn(x2, u23)) / u33) : 0.0f;

            int j1 = j0 + 4;
            for (int k = k_own; k < K; ++k) {
                int col = (k << 5) + lane;
                if (col >= j1 && col < B) {
                    float acc = __fmul_rn(x0, U0[col]);
                    acc = __fadd_rn(acc, __fmul_rn(x1, U1[col]));
                    acc = __fadd_rn(acc, __fmul_rn(x2, U2[col]));
                    acc = __fadd_rn(acc, __fmul_rn(x3, U3[col]));
                    w[k] = __fsub_rn(w[k], acc);
                }
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int col = (k << 5) + lane;
        if (k < K && col < B) {
            codes_out[row_off + col] = cd[k];
            if (W_hat_out != nullptr) {
                W_hat_out[row_off + col] = wh[k];
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Universal Kernel C: 63-Bit 3D Morton (Z-Order) Key Generator
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ uint64_t vo_split_by_3_u64(uint64_t x) {
    x &= 0x1FFFFFull;
    x = (x | (x << 32)) & 0x1F00000000FFFFull;
    x = (x | (x << 16)) & 0x1F0000FF0000FFull;
    x = (x | (x << 8))  & 0x100F00F00F00F00Full;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ull;
    x = (x | (x << 2))  & 0x1249249249249249ull;
    return x;
}

__global__ void k_generic_morton3d_u64(
    const float* __restrict__ xyz,          /* (N, 3) */
    const float* __restrict__ min_xyz,      /* (3,) or nullptr */
    const float* __restrict__ inv_span_xyz, /* (3,) or nullptr */
    uint64_t* __restrict__ keys_out,        /* (N,) */
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float x = xyz[static_cast<size_t>(i) * 3 + 0];
    float y = xyz[static_cast<size_t>(i) * 3 + 1];
    float z = xyz[static_cast<size_t>(i) * 3 + 2];

    if (min_xyz != nullptr && inv_span_xyz != nullptr) {
        x = __fmul_rn(__fsub_rn(x, min_xyz[0]), inv_span_xyz[0]);
        y = __fmul_rn(__fsub_rn(y, min_xyz[1]), inv_span_xyz[1]);
        z = __fmul_rn(__fsub_rn(z, min_xyz[2]), inv_span_xyz[2]);
    }

    x = isfinite(x) ? fminf(fmaxf(x, 0.0f), 1.0f) : 0.0f;
    y = isfinite(y) ? fminf(fmaxf(y, 0.0f), 1.0f) : 0.0f;
    z = isfinite(z) ? fminf(fmaxf(z, 0.0f), 1.0f) : 0.0f;

    uint64_t qx = static_cast<uint64_t>(fminf(fmaxf(rintf(__fmul_rn(x, 2097151.0f)), 0.0f), 2097151.0f));
    uint64_t qy = static_cast<uint64_t>(fminf(fmaxf(rintf(__fmul_rn(y, 2097151.0f)), 0.0f), 2097151.0f));
    uint64_t qz = static_cast<uint64_t>(fminf(fmaxf(rintf(__fmul_rn(z, 2097151.0f)), 0.0f), 2097151.0f));

    uint64_t key = vo_split_by_3_u64(qx) | (vo_split_by_3_u64(qy) << 1) | (vo_split_by_3_u64(qz) << 2);
    keys_out[i] = key;
}

/* -------------------------------------------------------------------------
 * Universal Kernel D: Strict IEEE-754 Quaternion Canonicalization (w >= 0)
 * ------------------------------------------------------------------------- */
__global__ void k_generic_quat_canonicalize_f32(
    const float* __restrict__ quats_in,   /* (N, 4) in (w, x, y, z) */
    float* __restrict__ quats_out,        /* (N, 4) */
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    size_t off = static_cast<size_t>(i) * 4;
    float w = quats_in[off + 0];
    float x = quats_in[off + 1];
    float y = quats_in[off + 2];
    float z = quats_in[off + 3];

    float n2 = __fadd_rn(
        __fadd_rn(__fmul_rn(w, w), __fmul_rn(x, x)),
        __fadd_rn(__fmul_rn(y, y), __fmul_rn(z, z))
    );

    if (!(n2 > 1e-24f) || !isfinite(n2)) {
        quats_out[off + 0] = 1.0f;
        quats_out[off + 1] = 0.0f;
        quats_out[off + 2] = 0.0f;
        quats_out[off + 3] = 0.0f;
        return;
    }

    float inv_n = 1.0f / sqrtf(n2);
    float sgn = (w < 0.0f) ? -1.0f : 1.0f;
    float scale = __fmul_rn(sgn, inv_n);
    float nw = __fmul_rn(w, scale);
    float nx = __fmul_rn(x, scale);
    float ny = __fmul_rn(y, scale);
    float nz = __fmul_rn(z, scale);
    if (nw == 0.0f) nw = 0.0f;  /* eliminate -0.0f on q_w */

    quats_out[off + 0] = nw;
    quats_out[off + 1] = nx;
    quats_out[off + 2] = ny;
    quats_out[off + 3] = nz;
}

/* ---------------- C ABI Exports for V13 Universal Kernels ---------------- */
VO_EXPORT int vopt_generic_block_quant_affine_f32(
    const float* W_in,
    const float* imp_in,
    const float* clip_ratios,
    uint8_t* codes_out,
    float* scales_out,
    float* zeros_out,
    float* W_hat_out,
    int N_groups,
    int n_g_row,
    int group_size,
    int bits,
    int symmetric,
    int fp16_scales,
    int n_clips,
    void* stream_ptr
) {
    if (N_groups <= 0) return -1;
    if (group_size != 16 && group_size != 32 && group_size != 64 && group_size != 128) return -2;
    if (bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int warps_per_blk = 4;
    int groups_per_blk = (group_size == 16) ? (warps_per_blk * 2) : warps_per_blk;
    int blocks = (N_groups + groups_per_blk - 1) / groups_per_blk;
    k_generic_block_quant_affine_f32<<<blocks, warps_per_blk * 32, 0, stream>>>(
        W_in, imp_in, clip_ratios, codes_out, scales_out, zeros_out, W_hat_out,
        N_groups, n_g_row, group_size, bits, symmetric, fp16_scales, n_clips
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int vopt_generic_block_ldlq_affine_f32(
    const float* W_in,
    const float* U_block,
    const float* scales_in,
    const float* zeros_in,
    uint8_t* codes_out,
    float* W_hat_out,
    int M,
    int B,
    int group_size,
    int bits,
    int symmetric,
    void* stream_ptr
) {
    if (M <= 0 || B <= 0 || B > 256 || (B & 3) != 0) return -1;
    if (group_size != 16 && group_size != 32 && group_size != 64 && group_size != 128) return -2;
    if ((B % group_size) != 0) return -3;
    if (bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8) return -4;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int warps_per_blk = 4;
    int blocks = (M + warps_per_blk - 1) / warps_per_blk;
    k_generic_block_ldlq_affine_f32<<<blocks, warps_per_blk * 32, 0, stream>>>(
        W_in, U_block, scales_in, zeros_in, codes_out, W_hat_out,
        M, B, group_size, bits, symmetric
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int vopt_generic_morton3d_u64(
    const float* xyz,
    const float* min_xyz,
    const float* inv_span_xyz,
    uint64_t* keys_out,
    int N,
    void* stream_ptr
) {
    if (N <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int threads = 256;
    int blocks = (N + threads - 1) / threads;
    k_generic_morton3d_u64<<<blocks, threads, 0, stream>>>(
        xyz, min_xyz, inv_span_xyz, keys_out, N
    );
    return static_cast<int>(cudaGetLastError());
}

VO_EXPORT int vopt_generic_quat_canonicalize_f32(
    const float* quats_in,
    float* quats_out,
    int N,
    void* stream_ptr
) {
    if (N <= 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    constexpr int threads = 256;
    int blocks = (N + threads - 1) / threads;
    k_generic_quat_canonicalize_f32<<<blocks, threads, 0, stream>>>(
        quats_in, quats_out, N
    );
    return static_cast<int>(cudaGetLastError());
}
