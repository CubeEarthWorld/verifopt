/* ============================================================================
 * verifopt_abi.h — Unified Zero-Dependency C-ABI for VerifOpt v0.1.0
 *
 * Covers:
 *   1. verifopt_core      (`vo_*`)            : Blackwell MXFP8 (VEC32_UE8M0),
 *      unbiased 20-bit SR-E4M3FN, 128x4 UE8M0 swizzle, E8M0 Po2 integer-shift
 *      equilibration, zero-subnormal SR-BF16, Cayley SO(d), Cholesky-LDLQ,
 *      Pareto/2D-MCKP solvers, 8-format GGML block codec, structural vitality audit
 *   2. verifopt_train     (`verifopt_train_*`): Model-agnostic training engine
 *      (SR-BF16, Kahan-BF16, Resident MXFP8+SR, MXFP8 GradAccum, Lazy Sparse
 *      Banks, ZeRO-1 sharding, Po2 state transport, Fair domain weights, PI box)
 *   3. verifopt_inference (`verifopt_inf_*`)  : Inspect, Optimize, Density,
 *      Zero-TCB Disk Verifier, Native SysInfo (JSON C-ABI ready for C/Rust/WebUI)
 *
 * Formally verified in `proofs/verifopt_complete.mlw` (Why3 + Z3, 139/139 Valid, 0 axioms).
 * Directly callable from C, C++, Rust, and thin FFI bindings.
 * License: MIT
 * ============================================================================ */

#ifndef VERIFOPT_ABI_H
#define VERIFOPT_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VERIFOPT_ABI_VERSION 10100u

/* ============================================================================
 * Shared Enums & Structs
 * ============================================================================ */

typedef enum VoPrecisionPolicy {
    VO_PREC_FP32              = 0,
    VO_PREC_BF16_SR           = 1,
    VO_PREC_BF16_KAHAN        = 2,
    VO_PREC_MXFP8_RESIDENT_SR = 3
} VoPrecisionPolicy;

typedef enum VoSparseDecayPolicy {
    VO_SPARSE_EXACT_ALGEBRAIC  = 0,
    VO_SPARSE_BOUNDED_IDLE_CAP = 1,
    VO_SPARSE_ACTIVITY_COUPLED = 2
} VoSparseDecayPolicy;

typedef enum VoGgmlQtype {
    VO_GGML_Q8_0   = 0,
    VO_GGML_Q4_0   = 1,
    VO_GGML_MXFP4  = 2,
    VO_GGML_IQ4_NL = 3,
    VO_GGML_Q4_K   = 4,
    VO_GGML_Q5_K   = 5,
    VO_GGML_Q6_K   = 6,
    VO_GGML_Q3_K   = 7,
    VO_GGML_IQ4_XS = 8
} VoGgmlQtype;

typedef struct VoMxfp8SteStats {
    double  rel_l2_err;
    double  crest_factor;
    double  e8m0_clip_frac;
    uint8_t finite;
    uint8_t _pad[7];
} VoMxfp8SteStats;

typedef struct VoVitalityReport {
    uint64_t total_elems;
    uint64_t nonfinite_count;
    uint64_t bf16_subnormal_count;
    uint64_t zero_count;
    uint64_t dead_rows;
    uint64_t dead_cols;
    double   rms;
    double   max_abs;
    double   top1_energy_share;
    uint8_t  healthy;
    uint8_t  _pad[7];
} VoVitalityReport;

typedef struct VerifOptConfig {
    float    lr;
    float    min_lr;
    int32_t  warmup_steps;
    int32_t  total_steps;
    float    beta1;
    float    beta2;
    float    eps;
    float    weight_decay;
    int32_t  num_domains;
    float    tau_fair;
    float    eta_fair;
    float    tau_trust;
    float    max_grad_norm;
    float    moe_deadzone;
    float    moe_bias_lr;
    int32_t  condition_every;
    int32_t  po2_cap;
    float    spectral_s0_cap;
    float    spectral_top1_cap;
    uint32_t precision_policy;
    uint32_t sparse_decay_policy;
    int32_t  max_idle_wd_steps;
    uint8_t  use_mxfp8_momentum;
    uint8_t  _pad[3];
} VerifOptConfig;

typedef struct VerifOptScheduleScalars {
    int32_t step;
    int32_t is_fin;
    float   lr;
    float   grad_norm;
    float   grad_norm_ema;
    float   scale_alpha;
    float   step_alpha;
    float   wd_alpha;
    float   eps_fold;
} VerifOptScheduleScalars;

typedef struct VerifOptDensityReport {
    size_t  neurons_before;
    size_t  neurons_after;
    size_t  removed;
    size_t  dense_elements_before;
    size_t  dense_elements_after;
    double  cosine_similarity;
    double  max_abs_diff;
    uint8_t exact;
    uint8_t _pad[7];
} VerifOptDensityReport;

/* ============================================================================
 * 1. verifopt_core C-ABI (`vo_*`)
 * ============================================================================ */

uint32_t vo_abi_version(void);
uint32_t vo_num_threads(void);

/* Blackwell Block-32 MXFP8 (VEC32_UE8M0) + Unbiased 20-bit SR-E4M3FN */
int32_t vo_mxfp8_pack_f32(
    const float* src, size_t rows, size_t cols,
    uint8_t use_sr, uint32_t sr_seed, uint32_t sr_offset,
    uint8_t* out_q, uint8_t* out_s
);
int32_t vo_mxfp8_unpack_f32(
    const uint8_t* q_u8, const uint8_t* s_u8,
    size_t rows, size_t cols, float* out_f32
);
int32_t vo_mxfp8_accum_f32_sr(
    uint8_t* q_inout, uint8_t* s_inout, const float* g_micro_f32,
    size_t rows, size_t cols, float inv_n_acc, uint32_t sr_seed, uint32_t sr_offset
);

/* Blackwell 128x4 UE8M0 Scale Swizzle / Unswizzle */
int32_t vo_blackwell_ue8m0_swizzle(
    const uint8_t* src_rm, size_t rows, size_t k_blocks,
    uint8_t* dst_swizzled, size_t* out_total_bytes
);
int32_t vo_blackwell_ue8m0_unswizzle(
    const uint8_t* src_swizzled, size_t rows, size_t k_blocks, uint8_t* dst_rm
);

/* Exact E8M0 Integer-Shift Po2 Equilibration for Resident MXFP8 SwiGLU */
int32_t vo_po2_equilibrate_swiglu_mxfp8_channel_major(
    const uint8_t* q_up, uint8_t* s_up,
    const uint8_t* q_dn_t, uint8_t* s_dn_t,
    size_t h_dim, size_t d_dim, int32_t po2_cap,
    int32_t* out_k_shifts, size_t* out_num_shifted
);

/* Sawtooth MXFP8 Quantizer & WHT-32 STE */
int32_t vo_mxfp8_quantize(
    const float* w, size_t rows, size_t cols, const float* imp,
    const int32_t* exp_offsets, size_t n_offsets,
    uint8_t* out_q, uint8_t* out_u8, float* out_dequant, double* out_mse
);
int32_t vo_mxfp8_block32_ste_f32(
    const float* x, size_t rows, size_t cols,
    uint8_t conditioned_wht, double scale_clip_factor, uint8_t with_stats,
    float* out_deq, VoMxfp8SteStats* out_stats
);

/* Exact Math, Gauge Equilibration, SR-BF16, Spectral Cap, Cayley, LDLQ, Vitality */
double  vo_cosine_similarity_f32(const float* a, const float* b, size_t len);
double  vo_cosine_similarity_f64(const double* a, const double* b, size_t len);
int32_t vo_dead_swiglu_indices_f32(
    const float* gate, const float* up, const float* down,
    const float* b_gate, const float* b_up,
    size_t inter, size_t hidden, int64_t* out_indices, size_t* out_count
);
void    vo_safe_dual_po2_interval(
    int32_t mul_exp_min, int32_t mul_exp_max,
    int32_t div_exp_min, int32_t div_exp_max,
    int32_t po2_cap, int32_t* out_lo, int32_t* out_hi
);
int32_t vo_safe_dual_po2_select_k(
    int32_t k_ideal, int32_t mul_exp_min, int32_t mul_exp_max,
    int32_t div_exp_min, int32_t div_exp_max, int32_t po2_cap
);
int32_t vo_po2_equilibrate_swiglu_f32(
    float* w_up, float* w_dn, size_t h_dim, size_t d_dim, int32_t po2_cap,
    uint8_t repair_bf16_subnormals, int32_t* out_k_shifts, size_t* out_num_shifted
);
int32_t vo_po2_equilibrate_swiglu_bf16(
    uint16_t* w_up, uint16_t* w_dn, size_t h_dim, size_t d_dim, int32_t po2_cap,
    uint8_t repair_bf16_subnormals, int32_t* out_k_shifts, size_t* out_num_shifted
);
int32_t vo_sr_bf16_round_f32(
    const float* input_f32, size_t len, uint32_t seed, uint32_t offset, uint16_t* out_bf16_bits
);
int32_t vo_wd_1d_cancel_f32(
    float* p_inout, const float* p_old, size_t len, double lr, double wd
);
int32_t vo_orthogonal_bulk_spectral_cap_f32(
    float* mat, size_t rows, size_t cols, double max_top1_share, uint32_t iters,
    double* out_share_before, double* out_share_after
);
int32_t vo_fair_floor_fisher_f32(
    const float* imp_in, size_t len, double tau_fair, double fair_eta, size_t n_experts,
    float* out_imp, double* out_min_before, double* out_min_after, double* out_frac_floored
);
int32_t vo_cayley_orthogonal_f32(
    const float* m_in, size_t d, float* out_q, double* out_ortho_err
);
int32_t vo_hessian_ldlq_block_f32(
    const float* w_rows, const float* h_mat, size_t rows, size_t cols,
    uint32_t n_bits, double damp, float* out_deq, double* out_h_err
);
int32_t vo_audit_matrix_vitality_f32(
    const float* mat, size_t rows, size_t cols, double max_top1_share,
    uint8_t compute_spectral, VoVitalityReport* out_report
);
int32_t vo_audit_matrix_vitality_bf16(
    const uint16_t* bits, size_t rows, size_t cols, double max_top1_share,
    uint8_t compute_spectral, VoVitalityReport* out_report
);

/* Pareto / 2D-MCKP Mixed-Precision Solvers & Multi-Threaded GGML Block Codec */
int32_t vo_lower_convex_hull(
    const double* costs, const double* errs, size_t n, size_t* out_indices, size_t* out_len
);
int32_t vo_solve_mckp_fixed_lambda(
    const size_t* item_offsets, size_t n_items,
    const double* opt_bytes, const double* opt_lat, const double* opt_err, size_t total_opts,
    double budget_bytes, double lam, uint8_t has_lat_budget, double budget_lat_us,
    size_t* out_chosen_local, double* out_stats5
);
int32_t vo_prune_speed_dominated(
    const size_t* item_offsets, size_t n_items,
    const double* opt_bytes, const double* opt_lat, const double* opt_err,
    const uint8_t* opt_is_copy, size_t total_opts,
    double budget_bytes, uint8_t prune_el_dominated,
    uint8_t* out_keep, size_t* out_n_pruned
);
int32_t vo_primal_polish_2d(
    const size_t* item_offsets, size_t n_items,
    const double* opt_bytes, const double* opt_lat, const double* opt_tg, const double* opt_err,
    size_t total_opts, size_t* chosen_local_inout,
    double budget_bytes, double target_lat_us, uint8_t has_tg_budget, double target_tg_us,
    double* out_stats3
);
int32_t vo_ggml_dequant_f32(
    uint32_t qtype_id, const uint8_t* raw, size_t raw_len, size_t rows, size_t cols, float* out_f32
);
int32_t vo_ggml_quant_f32(
    uint32_t qtype_id, const float* w, const float* imp, size_t rows, size_t cols,
    size_t refine_iters, const float* clip_grid, size_t n_clips,
    uint8_t* out_raw, size_t out_raw_len, float* out_deq, double* out_abs_err, double* out_rel_err
);

/* ============================================================================
 * 2. verifopt_train C-ABI (`verifopt_train_*`)
 * ============================================================================ */

uint32_t       verifopt_train_abi_version(void);
VerifOptConfig verifopt_train_default_config(void);

int32_t verifopt_train_compute_step_scalars(
    int32_t cur_step, float cur_grad_norm_ema, double sq_sum_total, uint8_t loss_is_finite,
    const VerifOptConfig* cfg, VerifOptScheduleScalars* out_scalars
);
int32_t verifopt_train_grad_moments_bf16(
    const uint16_t* g_bf16, float* r_obs, float* c_obs, double* sq_sum_acc,
    size_t b_tot, size_t rows, size_t cols
);
int32_t verifopt_train_grad_moments_mxfp8(
    const uint8_t* g_e4m3, const uint8_t* g_e8m0, float* r_obs, float* c_obs, double* sq_sum_acc,
    size_t b_tot, size_t rows, size_t cols
);
int32_t verifopt_train_step_matrix_bf16_inplace(
    uint16_t* w_bf16, const uint16_t* g_bf16, uint16_t* kahan_c,
    uint8_t* m_e4m3, uint8_t* m_e8m0, float* v1, float* v2,
    const float* r_obs, const float* c_obs,
    size_t b_tot, size_t rows, size_t cols,
    float b1, float b2, float scale_alpha, float step_alpha, float wd_alpha, float eps_fold,
    int32_t has_wd, uint32_t sr_seed, int32_t is_fin
);
int32_t verifopt_train_step_matrix_mxfp8_resident_inplace(
    uint8_t* w_e4m3, uint8_t* w_e8m0, const void* g_data, const uint8_t* g_e8m0, uint32_t grad_kind,
    uint8_t* m_e4m3, uint8_t* m_e8m0, float* v1, float* v2,
    const float* r_obs, const float* c_obs,
    size_t b_tot, size_t rows, size_t cols,
    float b1, float b2, float scale_alpha, float step_alpha, float wd_alpha, float eps_fold,
    int32_t has_wd, uint32_t sr_seed, int32_t is_fin
);
int32_t verifopt_train_step_vec_inplace(
    void* w_ptr, const void* g_ptr, int32_t w_is_bf16,
    float* m_f32, float* v_f32, size_t n,
    float b1, float b2, float scale_alpha, float step_alpha, float wd_alpha, float eps_fold,
    int32_t has_wd, int32_t is_norm, uint32_t sr_seed, int32_t is_fin
);
int32_t verifopt_train_step_sparse_banks_f32(
    float* w_f32, const float* g_f32, float* m_f32, float* v1, float* v2, int32_t* last_step,
    const float* r_obs, const float* c_obs, size_t b_tot, size_t rows, size_t cols,
    int32_t next_step, float b1, float b2, float scale_alpha, float step_alpha, float wd_alpha,
    float eps_fold, int32_t has_wd, uint32_t sparse_policy, int32_t max_idle_wd_steps,
    int32_t is_fin, size_t* out_active_banks
);
int32_t verifopt_train_flush_sparse_banks_f32(
    float* w_f32, float* m_f32, float* v1, float* v2, int32_t* last_step,
    size_t b_tot, size_t rows, size_t cols, int32_t cur_step,
    float b1, float b2, float wd_keep, int32_t has_wd,
    uint32_t sparse_policy, int32_t max_idle_wd_steps, size_t* out_flushed
);
int32_t verifopt_train_po2_equilibrate_swiglu_bf16(
    uint16_t* w_gu, uint16_t* w_dn,
    uint8_t* mc_gu, uint8_t* ms_gu, uint8_t* mc_dn, uint8_t* ms_dn,
    float* v1_gu, float* v2_gu, float* v1_dn, float* v2_dn,
    size_t b_tot, size_t h_dim, size_t d_dim, int32_t po2_cap, size_t* out_num_shifted
);
int32_t verifopt_train_po2_equilibrate_swiglu_mxfp8(
    const uint8_t* q_up, uint8_t* s_up, const uint8_t* q_dn_t, uint8_t* s_dn_t,
    uint8_t* ms_up, uint8_t* ms_dn_t,
    float* v1_up, float* v2_up, float* v1_dn_t, float* v2_dn_t,
    size_t b_tot, size_t h_dim, size_t d_dim, int32_t po2_cap, size_t* out_num_shifted
);
int32_t verifopt_train_fair_domain_weights(
    const float* domain_ema, size_t num_domains, const int32_t* domain_ids, size_t n_samples,
    float tau_fair, float eta_fair, float* out_weights
);
int32_t verifopt_train_pi_zero_sum_bias_update(
    float* bias_inout, float* integral_inout, const float* usage, size_t n_experts,
    float target_share, float deadzone_frac, float kp, float ki, float clip_abs, float decay
);
int32_t verifopt_train_zero1_shard_range(
    size_t total_rows, size_t num_shards, size_t rank,
    size_t* out_start, size_t* out_end, size_t* out_rows_per_shard
);
int32_t verifopt_train_compact_swiglu_file(
    const char* src_path_utf8, const char* dst_path_utf8, VerifOptDensityReport* out_report
);
/* Emit StableHLO MLIR (PJRT C-ABI + tf.aliasing_output zero-copy buffer donation) for a
 * declarative VerifOpt optimizer step. role: 0=Matrix2D, 1=NormGain1D, 2=NoDecay. */
int32_t verifopt_train_emit_stablehlo_step(
    size_t rows, size_t cols, uint8_t is_bf16, uint8_t use_kahan, uint32_t role,
    float beta1, float beta2, float weight_decay, float eps,
    char* out_buf, size_t out_cap, size_t* out_written
);

/* ============================================================================
 * 3. verifopt_inference C-ABI (`verifopt_inf_*`)
 * ============================================================================ */

uint32_t verifopt_inf_abi_version(void);
int32_t  verifopt_inf_sysinfo_json(char* out_buf, size_t out_cap);
int32_t  verifopt_inf_inspect_json(const char* path_utf8, char* out_buf, size_t out_cap);
int32_t  verifopt_inf_verify_json(
    const char* src_utf8, const char* dst_utf8, const char* mode_utf8,
    const char* spec_utf8, const char* vcert_utf8, const char* imatrix_utf8,
    uint32_t threads, char* out_buf, size_t out_cap
);
int32_t  verifopt_inf_density_json(
    const char* src_utf8, const char* dst_utf8, char* out_buf, size_t out_cap
);
int32_t  verifopt_inf_optimize_json(
    const char* src_utf8, const char* dst_utf8, uint32_t level,
    const char* dynamic_quant_utf8, double target_bpw, const char* imatrix_utf8,
    uint8_t verify_strict, char* out_buf, size_t out_cap
);

#ifdef __cplusplus
}
#endif

#endif /* VERIFOPT_ABI_H */
