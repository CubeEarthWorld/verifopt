//! VerifOpt-Train Native Rust + C-ABI Library (`verifopt_train`).
//! 0 external crates — directly callable from C, C++, Rust, and thin FFI bindings.

pub mod density;
pub mod engine;
pub mod graph;

use std::path::Path;
use verifopt_core::numerics::{SparseDecayPolicy, ABI_VERSION};

use density::DensityReport;
use engine::{GradSource, VerifOptConfig, VerifOptScheduleScalars};

#[no_mangle]
pub extern "C" fn verifopt_train_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn verifopt_train_default_config() -> VerifOptConfig {
    VerifOptConfig::default()
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_compute_step_scalars(
    cur_step: i32,
    cur_grad_norm_ema: f32,
    sq_sum_total: f64,
    loss_is_finite: u8,
    cfg: *const VerifOptConfig,
    out_scalars: *mut VerifOptScheduleScalars,
) -> i32 {
    if cfg.is_null() || out_scalars.is_null() {
        return -1;
    }
    *out_scalars = engine::compute_step_scalars(
        cur_step,
        cur_grad_norm_ema,
        sq_sum_total,
        loss_is_finite != 0,
        &*cfg,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_grad_moments_bf16(
    g_bf16: *const u16,
    r_obs: *mut f32,
    c_obs: *mut f32,
    sq_sum_acc: *mut f64,
    b_tot: usize,
    rows: usize,
    cols: usize,
) -> i32 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        return 0;
    }
    if g_bf16.is_null() || r_obs.is_null() || c_obs.is_null() {
        return -1;
    }
    let sq = engine::grad_moments_matrix_bf16_impl(
        std::slice::from_raw_parts(g_bf16, b_tot * rows * cols),
        std::slice::from_raw_parts_mut(r_obs, b_tot * rows),
        std::slice::from_raw_parts_mut(c_obs, b_tot * cols),
        b_tot,
        rows,
        cols,
    );
    if !sq_sum_acc.is_null() {
        *sq_sum_acc += sq;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_grad_moments_mxfp8(
    g_e4m3: *const u8,
    g_e8m0: *const u8,
    r_obs: *mut f32,
    c_obs: *mut f32,
    sq_sum_acc: *mut f64,
    b_tot: usize,
    rows: usize,
    cols: usize,
) -> i32 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        return 0;
    }
    if g_e4m3.is_null() || g_e8m0.is_null() || r_obs.is_null() || c_obs.is_null() {
        return -1;
    }
    let nb = (cols + 31) / 32;
    let sq = engine::grad_moments_matrix_mxfp8_impl(
        std::slice::from_raw_parts(g_e4m3, b_tot * rows * cols),
        std::slice::from_raw_parts(g_e8m0, b_tot * rows * nb),
        std::slice::from_raw_parts_mut(r_obs, b_tot * rows),
        std::slice::from_raw_parts_mut(c_obs, b_tot * cols),
        b_tot,
        rows,
        cols,
    );
    if !sq_sum_acc.is_null() {
        *sq_sum_acc += sq;
    }
    0
}

/// Single-pass in-place BF16 matrix update.
/// Pass `kahan_c == NULL` for 0-byte unbiased SR-BF16, or non-null for Kahan-24bit BF16.
#[no_mangle]
pub unsafe extern "C" fn verifopt_train_step_matrix_bf16_inplace(
    w_bf16: *mut u16,
    g_bf16: *const u16,
    kahan_c: *mut u16,
    m_e4m3: *mut u8,
    m_e8m0: *mut u8,
    v1: *mut f32,
    v2: *mut f32,
    r_obs: *const f32,
    c_obs: *const f32,
    b_tot: usize,
    rows: usize,
    cols: usize,
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: i32,
    sr_seed: u32,
    is_fin: i32,
) -> i32 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        return 0;
    }
    if w_bf16.is_null() || g_bf16.is_null() || m_e4m3.is_null() || m_e8m0.is_null()
        || v1.is_null() || v2.is_null() || r_obs.is_null() || c_obs.is_null()
    {
        return -1;
    }
    let nb = (cols + 31) / 32;
    let total = b_tot * rows * cols;
    let kc = if kahan_c.is_null() { None } else { Some(std::slice::from_raw_parts_mut(kahan_c, total)) };
    engine::step_matrix_bf16_inplace_impl(
        std::slice::from_raw_parts_mut(w_bf16, total),
        GradSource::Bf16(std::slice::from_raw_parts(g_bf16, total)),
        kc,
        std::slice::from_raw_parts_mut(m_e4m3, total),
        std::slice::from_raw_parts_mut(m_e8m0, b_tot * rows * nb),
        std::slice::from_raw_parts_mut(v1, b_tot * rows),
        std::slice::from_raw_parts_mut(v2, b_tot * cols),
        std::slice::from_raw_parts(r_obs, b_tot * rows),
        std::slice::from_raw_parts(c_obs, b_tot * cols),
        b_tot,
        rows,
        cols,
        b1,
        b2,
        scale_alpha,
        step_alpha,
        wd_alpha,
        eps_fold,
        has_wd != 0,
        sr_seed,
        is_fin != 0,
    );
    0
}

/// Single-pass in-place Resident Block-32 MXFP8 + unbiased 20-bit SR-E4M3FN matrix update!
/// `grad_kind`: 0 = F32 (`g_data` is `const float*`), 1 = BF16 (`const uint16_t*`), 2 = MXFP8 (`g_data` is `const uint8_t*` + `g_e8m0`).
#[no_mangle]
pub unsafe extern "C" fn verifopt_train_step_matrix_mxfp8_resident_inplace(
    w_e4m3: *mut u8,
    w_e8m0: *mut u8,
    g_data: *const std::ffi::c_void,
    g_e8m0: *const u8,
    grad_kind: u32,
    m_e4m3: *mut u8,
    m_e8m0: *mut u8,
    v1: *mut f32,
    v2: *mut f32,
    r_obs: *const f32,
    c_obs: *const f32,
    b_tot: usize,
    rows: usize,
    cols: usize,
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: i32,
    sr_seed: u32,
    is_fin: i32,
) -> i32 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        return 0;
    }
    if w_e4m3.is_null() || w_e8m0.is_null() || g_data.is_null() || m_e4m3.is_null()
        || m_e8m0.is_null() || v1.is_null() || v2.is_null() || r_obs.is_null() || c_obs.is_null()
    {
        return -1;
    }
    let nb = (cols + 31) / 32;
    let total = b_tot * rows * cols;
    let grad = match grad_kind {
        0 => GradSource::F32(std::slice::from_raw_parts(g_data as *const f32, total)),
        1 => GradSource::Bf16(std::slice::from_raw_parts(g_data as *const u16, total)),
        2 => {
            if g_e8m0.is_null() { return -1; }
            GradSource::Mxfp8(
                std::slice::from_raw_parts(g_data as *const u8, total),
                std::slice::from_raw_parts(g_e8m0, b_tot * rows * nb),
            )
        }
        _ => return -2,
    };
    engine::step_matrix_mxfp8_resident_inplace_impl(
        std::slice::from_raw_parts_mut(w_e4m3, total),
        std::slice::from_raw_parts_mut(w_e8m0, b_tot * rows * nb),
        grad,
        std::slice::from_raw_parts_mut(m_e4m3, total),
        std::slice::from_raw_parts_mut(m_e8m0, b_tot * rows * nb),
        std::slice::from_raw_parts_mut(v1, b_tot * rows),
        std::slice::from_raw_parts_mut(v2, b_tot * cols),
        std::slice::from_raw_parts(r_obs, b_tot * rows),
        std::slice::from_raw_parts(c_obs, b_tot * cols),
        b_tot,
        rows,
        cols,
        b1,
        b2,
        scale_alpha,
        step_alpha,
        wd_alpha,
        eps_fold,
        has_wd != 0,
        sr_seed,
        is_fin != 0,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_step_vec_inplace(
    w_ptr: *mut std::ffi::c_void,
    g_ptr: *const std::ffi::c_void,
    w_is_bf16: i32,
    m_f32: *mut f32,
    v_f32: *mut f32,
    n: usize,
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: i32,
    is_norm: i32,
    sr_seed: u32,
    is_fin: i32,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if w_ptr.is_null() || g_ptr.is_null() || m_f32.is_null() || v_f32.is_null() {
        return -1;
    }
    let ms = std::slice::from_raw_parts_mut(m_f32, n);
    let vs = std::slice::from_raw_parts_mut(v_f32, n);
    if w_is_bf16 != 0 {
        engine::step_vec_bf16_inplace_impl(
            std::slice::from_raw_parts_mut(w_ptr as *mut u16, n),
            std::slice::from_raw_parts(g_ptr as *const u16, n),
            ms,
            vs,
            b1,
            b2,
            scale_alpha,
            step_alpha,
            wd_alpha,
            eps_fold,
            has_wd != 0,
            is_norm != 0,
            sr_seed,
            is_fin != 0,
        );
    } else {
        engine::step_vec_f32_inplace_impl(
            std::slice::from_raw_parts_mut(w_ptr as *mut f32, n),
            std::slice::from_raw_parts(g_ptr as *const f32, n),
            ms,
            vs,
            b1,
            b2,
            scale_alpha,
            step_alpha,
            wd_alpha,
            eps_fold,
            has_wd != 0,
            is_norm != 0,
            is_fin != 0,
        );
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_step_sparse_banks_f32(
    w_f32: *mut f32,
    g_f32: *const f32,
    m_f32: *mut f32,
    v1: *mut f32,
    v2: *mut f32,
    last_step: *mut i32,
    r_obs: *const f32,
    c_obs: *const f32,
    b_tot: usize,
    rows: usize,
    cols: usize,
    next_step: i32,
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: i32,
    sparse_policy: u32,
    max_idle_wd_steps: i32,
    is_fin: i32,
    out_active_banks: *mut usize,
) -> i32 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        if !out_active_banks.is_null() { *out_active_banks = 0; }
        return 0;
    }
    if w_f32.is_null() || g_f32.is_null() || m_f32.is_null() || v1.is_null()
        || v2.is_null() || last_step.is_null() || r_obs.is_null() || c_obs.is_null()
    {
        return -1;
    }
    let pol = SparseDecayPolicy::from_u32(sparse_policy).unwrap_or(SparseDecayPolicy::BoundedIdleCap);
    let total = b_tot * rows * cols;
    let act = engine::step_sparse_banks_f32_inplace_impl(
        std::slice::from_raw_parts_mut(w_f32, total),
        std::slice::from_raw_parts(g_f32, total),
        std::slice::from_raw_parts_mut(m_f32, total),
        std::slice::from_raw_parts_mut(v1, b_tot * rows),
        std::slice::from_raw_parts_mut(v2, b_tot * cols),
        std::slice::from_raw_parts_mut(last_step, b_tot),
        std::slice::from_raw_parts(r_obs, b_tot * rows),
        std::slice::from_raw_parts(c_obs, b_tot * cols),
        b_tot,
        rows,
        cols,
        next_step,
        b1,
        b2,
        scale_alpha,
        step_alpha,
        wd_alpha,
        eps_fold,
        has_wd != 0,
        pol,
        max_idle_wd_steps,
        is_fin != 0,
    );
    if !out_active_banks.is_null() { *out_active_banks = act; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_flush_sparse_banks_f32(
    w_f32: *mut f32,
    m_f32: *mut f32,
    v1: *mut f32,
    v2: *mut f32,
    last_step: *mut i32,
    b_tot: usize,
    rows: usize,
    cols: usize,
    cur_step: i32,
    b1: f32,
    b2: f32,
    wd_keep: f32,
    has_wd: i32,
    sparse_policy: u32,
    max_idle_wd_steps: i32,
    out_flushed: *mut usize,
) -> i32 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        if !out_flushed.is_null() { *out_flushed = 0; }
        return 0;
    }
    if w_f32.is_null() || m_f32.is_null() || v1.is_null() || v2.is_null() || last_step.is_null() {
        return -1;
    }
    let pol = SparseDecayPolicy::from_u32(sparse_policy).unwrap_or(SparseDecayPolicy::BoundedIdleCap);
    let total = b_tot * rows * cols;
    let fl = engine::flush_sparse_banks_f32_inplace_impl(
        std::slice::from_raw_parts_mut(w_f32, total),
        std::slice::from_raw_parts_mut(m_f32, total),
        std::slice::from_raw_parts_mut(v1, b_tot * rows),
        std::slice::from_raw_parts_mut(v2, b_tot * cols),
        std::slice::from_raw_parts_mut(last_step, b_tot),
        b_tot,
        rows,
        cols,
        cur_step,
        b1,
        b2,
        wd_keep,
        has_wd != 0,
        pol,
        max_idle_wd_steps,
    );
    if !out_flushed.is_null() { *out_flushed = fl; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_po2_equilibrate_swiglu_bf16(
    w_gu: *mut u16,
    w_dn: *mut u16,
    mc_gu: *mut u8,
    ms_gu: *mut u8,
    mc_dn: *mut u8,
    ms_dn: *mut u8,
    v1_gu: *mut f32,
    v2_gu: *mut f32,
    v1_dn: *mut f32,
    v2_dn: *mut f32,
    b_tot: usize,
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
    out_num_shifted: *mut usize,
) -> i32 {
    if b_tot == 0 || h_dim == 0 || d_dim == 0 {
        if !out_num_shifted.is_null() { *out_num_shifted = 0; }
        return 0;
    }
    if w_gu.is_null() || w_dn.is_null() || mc_gu.is_null() || ms_gu.is_null() || mc_dn.is_null()
        || ms_dn.is_null() || v1_gu.is_null() || v2_gu.is_null() || v1_dn.is_null() || v2_dn.is_null()
    {
        return -1;
    }
    let nb_d = (d_dim + 31) / 32;
    let nb_h = (h_dim + 31) / 32;
    let n = engine::equilibrate_swiglu_bf16_with_state_impl(
        std::slice::from_raw_parts_mut(w_gu, b_tot * 2 * h_dim * d_dim),
        std::slice::from_raw_parts_mut(w_dn, b_tot * d_dim * h_dim),
        std::slice::from_raw_parts_mut(mc_gu, b_tot * 2 * h_dim * d_dim),
        std::slice::from_raw_parts_mut(ms_gu, b_tot * 2 * h_dim * nb_d),
        std::slice::from_raw_parts_mut(mc_dn, b_tot * d_dim * h_dim),
        std::slice::from_raw_parts_mut(ms_dn, b_tot * d_dim * nb_h),
        std::slice::from_raw_parts_mut(v1_gu, b_tot * 2 * h_dim),
        std::slice::from_raw_parts_mut(v2_gu, b_tot * d_dim),
        std::slice::from_raw_parts_mut(v1_dn, b_tot * d_dim),
        std::slice::from_raw_parts_mut(v2_dn, b_tot * h_dim),
        b_tot,
        h_dim,
        d_dim,
        po2_cap,
    );
    if !out_num_shifted.is_null() { *out_num_shifted = n; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_po2_equilibrate_swiglu_mxfp8(
    q_up: *const u8,
    s_up: *mut u8,
    q_dn_t: *const u8,
    s_dn_t: *mut u8,
    ms_up: *mut u8,
    ms_dn_t: *mut u8,
    v1_up: *mut f32,
    v2_up: *mut f32,
    v1_dn_t: *mut f32,
    v2_dn_t: *mut f32,
    b_tot: usize,
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
    out_num_shifted: *mut usize,
) -> i32 {
    if b_tot == 0 || h_dim == 0 || d_dim == 0 {
        if !out_num_shifted.is_null() { *out_num_shifted = 0; }
        return 0;
    }
    if q_up.is_null() || s_up.is_null() || q_dn_t.is_null() || s_dn_t.is_null()
        || ms_up.is_null() || ms_dn_t.is_null() || v1_up.is_null() || v2_up.is_null()
        || v1_dn_t.is_null() || v2_dn_t.is_null()
    {
        return -1;
    }
    let nb = (d_dim + 31) / 32;
    let n = engine::equilibrate_swiglu_mxfp8_with_state_impl(
        std::slice::from_raw_parts(q_up, b_tot * h_dim * d_dim),
        std::slice::from_raw_parts_mut(s_up, b_tot * h_dim * nb),
        std::slice::from_raw_parts(q_dn_t, b_tot * h_dim * d_dim),
        std::slice::from_raw_parts_mut(s_dn_t, b_tot * h_dim * nb),
        std::slice::from_raw_parts_mut(ms_up, b_tot * h_dim * nb),
        std::slice::from_raw_parts_mut(ms_dn_t, b_tot * h_dim * nb),
        std::slice::from_raw_parts_mut(v1_up, b_tot * h_dim),
        std::slice::from_raw_parts_mut(v2_up, b_tot * d_dim),
        std::slice::from_raw_parts_mut(v1_dn_t, b_tot * h_dim),
        std::slice::from_raw_parts_mut(v2_dn_t, b_tot * d_dim),
        b_tot,
        h_dim,
        d_dim,
        po2_cap,
    );
    if !out_num_shifted.is_null() { *out_num_shifted = n; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_fair_domain_weights(
    domain_ema: *const f32,
    num_domains: usize,
    domain_ids: *const i32,
    n_samples: usize,
    tau_fair: f32,
    eta_fair: f32,
    out_weights: *mut f32,
) -> i32 {
    if num_domains == 0 || n_samples == 0 {
        return 0;
    }
    if domain_ema.is_null() || domain_ids.is_null() || out_weights.is_null() {
        return -1;
    }
    engine::compute_fair_domain_weights_impl(
        std::slice::from_raw_parts(domain_ema, num_domains),
        std::slice::from_raw_parts(domain_ids, n_samples),
        tau_fair,
        eta_fair,
        std::slice::from_raw_parts_mut(out_weights, n_samples),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_pi_zero_sum_bias_update(
    bias_inout: *mut f32,
    integral_inout: *mut f32,
    usage: *const f32,
    n_experts: usize,
    target_share: f32,
    deadzone_frac: f32,
    kp: f32,
    ki: f32,
    clip_abs: f32,
    decay: f32,
) -> i32 {
    if n_experts == 0 {
        return 0;
    }
    if bias_inout.is_null() || usage.is_null() {
        return -1;
    }
    let ig = if integral_inout.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts_mut(integral_inout, n_experts))
    };
    engine::pi_zero_sum_bias_update_impl(
        std::slice::from_raw_parts_mut(bias_inout, n_experts),
        ig,
        std::slice::from_raw_parts(usage, n_experts),
        target_share,
        deadzone_frac,
        kp,
        ki,
        clip_abs,
        decay,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_zero1_shard_range(
    total_rows: usize,
    num_shards: usize,
    rank: usize,
    out_start: *mut usize,
    out_end: *mut usize,
    out_rows_per_shard: *mut usize,
) -> i32 {
    let (s, e, rps) = engine::zero1_shard_row_range(total_rows, num_shards, rank);
    if !out_start.is_null() { *out_start = s; }
    if !out_end.is_null() { *out_end = e; }
    if !out_rows_per_shard.is_null() { *out_rows_per_shard = rps; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_train_compact_swiglu_file(
    src_path_utf8: *const std::os::raw::c_char,
    dst_path_utf8: *const std::os::raw::c_char,
    out_report: *mut DensityReport,
) -> i32 {
    if src_path_utf8.is_null() || out_report.is_null() {
        return -1;
    }
    let src_s = match std::ffi::CStr::from_ptr(src_path_utf8).to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let dst_opt = if dst_path_utf8.is_null() {
        None
    } else {
        match std::ffi::CStr::from_ptr(dst_path_utf8).to_str() {
            Ok(s) if !s.is_empty() => Some(Path::new(s)),
            _ => None,
        }
    };
    match density::compact_swiglu_checkpoint(Path::new(src_s), dst_opt) {
        Ok(rep) => {
            *out_report = rep;
            0
        }
        Err(_) => -3,
    }
}

/// Emit StableHLO MLIR (PJRT C-ABI ready, with `tf.aliasing_output` zero-copy buffer donation)
/// for a declarative VerifOpt optimizer step over `rows x cols` weights (`is_bf16 != 0` selects
/// BF16+Kahan, `role`: 0 = Matrix2D, 1 = NormGain1D, 2 = NoDecay).
/// Returns 0 on success, -1 on invalid args, -2 on non-finite hyperparams, -3 if truncated.
#[no_mangle]
pub unsafe extern "C" fn verifopt_train_emit_stablehlo_step(
    rows: usize,
    cols: usize,
    is_bf16: u8,
    use_kahan: u8,
    role: u32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
    eps: f32,
    out_buf: *mut std::os::raw::c_char,
    out_cap: usize,
    out_written: *mut usize,
) -> i32 {
    if out_buf.is_null() || out_cap == 0 || rows == 0 {
        return -1;
    }
    if !beta1.is_finite() || !beta2.is_finite() || !weight_decay.is_finite() || !eps.is_finite()
        || !(0.0 < beta1 && beta1 < 1.0)
        || !(0.0 < beta2 && beta2 < 1.0)
        || weight_decay < 0.0
        || eps < 0.0
    {
        return -2;
    }
    let param_role = match role {
        0 => graph::ParamRole::Matrix2D,
        1 => graph::ParamRole::NormGain1D,
        2 => graph::ParamRole::NoDecay,
        _ => return -1,
    };
    let shape = if cols == 0 { vec![rows] } else { vec![rows, cols] };
    let dtype = if is_bf16 != 0 { graph::DType::BF16 } else { graph::DType::F32 };
    let spec = graph::ParamSpec {
        name: "w".into(),
        shape,
        dtype,
        role: param_role,
        kahan: use_kahan != 0,
    };
    let built = graph::build_verifopt_step_graph(
        &[spec],
        graph::GraphOptHyperparams { beta1, beta2, weight_decay, eps },
    );
    let opt = graph::optimize_graph(&built.graph);
    let mlir = graph::emit_stablehlo_with_aliasing(&opt, "verifopt_step", &built.aliases);
    let bytes = mlir.as_bytes();
    if !out_written.is_null() {
        *out_written = bytes.len();
    }
    if bytes.len() + 1 > out_cap {
        let take = out_cap - 1;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, take);
        *(out_buf as *mut u8).add(take) = 0;
        return -3;
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, bytes.len());
    *(out_buf as *mut u8).add(bytes.len()) = 0;
    0
}

/// Emit compact low-memory StableHLO MLIR (Factored Row+Col `v1`/`v2` + optional BF16 momentum +
/// Kahan-24bit BF16 + `tf.aliasing_output` zero-copy buffer donation).
/// Returns 0 on success, -1 on invalid args, -2 on non-finite hyperparams, -3 if truncated.
#[no_mangle]
pub unsafe extern "C" fn verifopt_train_emit_stablehlo_compact_step(
    rows: usize,
    cols: usize,
    is_bf16: u8,
    m_is_bf16: u8,
    factored_v: u8,
    use_kahan: u8,
    role: u32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
    eps: f32,
    out_buf: *mut std::os::raw::c_char,
    out_cap: usize,
    out_written: *mut usize,
) -> i32 {
    if out_buf.is_null() || out_cap == 0 || rows == 0 {
        return -1;
    }
    if !beta1.is_finite() || !beta2.is_finite() || !weight_decay.is_finite() || !eps.is_finite()
        || !(0.0 < beta1 && beta1 < 1.0)
        || !(0.0 < beta2 && beta2 < 1.0)
        || weight_decay < 0.0
        || eps < 0.0
    {
        return -2;
    }
    let param_role = match role {
        0 => graph::ParamRole::Matrix2D,
        1 => graph::ParamRole::NormGain1D,
        2 => graph::ParamRole::NoDecay,
        _ => return -1,
    };
    let shape = if cols == 0 { vec![rows] } else { vec![rows, cols] };
    let spec = graph::CompactParamSpec {
        name: "w".into(),
        shape,
        dtype: if is_bf16 != 0 { graph::DType::BF16 } else { graph::DType::F32 },
        m_dtype: if m_is_bf16 != 0 { graph::DType::BF16 } else { graph::DType::F32 },
        v_mode: if factored_v != 0 {
            graph::SecondMomentMode::FactoredRowColF32
        } else {
            graph::SecondMomentMode::FullF32
        },
        role: param_role,
        kahan: use_kahan != 0,
    };
    let built = graph::build_verifopt_compact_step_graph(
        &[spec],
        graph::GraphOptHyperparams { beta1, beta2, weight_decay, eps },
    );
    let opt = graph::optimize_graph(&built.graph);
    let mlir = graph::emit_stablehlo_with_aliasing(&opt, "verifopt_compact_step", &built.aliases);
    let bytes = mlir.as_bytes();
    if !out_written.is_null() {
        *out_written = bytes.len();
    }
    if bytes.len() + 1 > out_cap {
        let take = out_cap - 1;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, take);
        *(out_buf as *mut u8).add(take) = 0;
        return -3;
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, bytes.len());
    *(out_buf as *mut u8).add(bytes.len()) = 0;
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use verifopt_core::numerics::{bf16_is_subnormal, bf16_to_f32, f32_to_bf16_rne};

    #[test]
    fn test_bf16_sr_step_no_subnormals_and_finite() {
        let rows = 16usize;
        let cols = 64usize;
        let mut w: Vec<u16> = (0..(rows * cols))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.17).sin() * 0.1))
            .collect();
        let g: Vec<u16> = (0..(rows * cols))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.29).cos() * 0.02))
            .collect();
        let mut st = engine::VerifOptMatrixState::new(1, rows, cols, true, false, false);
        let mut r_obs = vec![0.0f32; rows];
        let mut c_obs = vec![0.0f32; cols];
        let sq = engine::grad_moments_matrix_bf16_impl(&g, &mut r_obs, &mut c_obs, 1, rows, cols);
        let cfg = VerifOptConfig::default();
        let sc = engine::compute_step_scalars(0, 1.0, sq, true, &cfg);
        assert_eq!(sc.step, 1);
        assert_eq!(sc.is_fin, 1);
        engine::step_matrix_bf16_inplace_impl(
            &mut w,
            GradSource::Bf16(&g),
            None,
            &mut st.m_e4m3,
            &mut st.m_e8m0,
            &mut st.v1,
            &mut st.v2,
            &r_obs,
            &c_obs,
            1,
            rows,
            cols,
            cfg.beta1,
            cfg.beta2,
            sc.scale_alpha,
            sc.step_alpha,
            sc.wd_alpha,
            sc.eps_fold,
            true,
            42,
            true,
        );
        for &bits in &w {
            assert!(!bf16_is_subnormal(bits), "BF16 subnormal leaked: {bits:#06x}");
            assert!(bf16_to_f32(bits).is_finite());
        }
    }

    #[test]
    fn test_resident_mxfp8_sr_training_converges_and_footprint() {
        // Minimize quadratic 0.5 * ||W - W_target||^2 using Resident MXFP8 + 20-bit SR-E4M3FN!
        let rows = 8usize;
        let cols = 64usize;
        let n = rows * cols;
        let w_init: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let w_target: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).cos() * 0.5).collect();
        let mut st = engine::VerifOptMxfp8MatrixState::from_f32(&w_init, 1, rows, cols, false);
        // Exact compact footprint: weights (1.03125) + momentum (1.03125) + tiny v1/v2 < 2.25 B/p
        assert!(st.bytes_per_param() < 2.75, "bytes/p={}", st.bytes_per_param());

        let cfg = VerifOptConfig { lr: 5e-2, min_lr: 5e-2, warmup_steps: 1, total_steps: 200, weight_decay: 0.0, ..Default::default() };
        let mse = |w: &[f32]| -> f64 {
            w.iter().zip(w_target.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>() / (n as f64)
        };
        let loss0 = mse(&st.unpack_f32());
        let mut r_obs = vec![0.0f32; rows];
        let mut c_obs = vec![0.0f32; cols];
        let mut ema = 1.0f32;
        for step in 0..80 {
            let cur = st.unpack_f32();
            let g: Vec<f32> = cur.iter().zip(w_target.iter()).map(|(&a, &b)| a - b).collect();
            let sq = engine::grad_moments_matrix_f32_impl(&g, &mut r_obs, &mut c_obs, 1, rows, cols);
            let sc = engine::compute_step_scalars(step, ema, sq, true, &cfg);
            ema = sc.grad_norm_ema;
            engine::step_matrix_mxfp8_resident_inplace_impl(
                &mut st.w_e4m3,
                &mut st.w_e8m0,
                GradSource::F32(&g),
                &mut st.m_e4m3,
                &mut st.m_e8m0,
                &mut st.v1,
                &mut st.v2,
                &r_obs,
                &c_obs,
                1,
                rows,
                cols,
                cfg.beta1,
                cfg.beta2,
                sc.scale_alpha,
                sc.step_alpha,
                sc.wd_alpha,
                sc.eps_fold,
                false,
                1000 + step as u32,
                true,
            );
        }
        let loss1 = mse(&st.unpack_f32());
        assert!(loss1 < loss0 * 0.05, "Resident MXFP8 failed to converge: {loss0} -> {loss1}");
    }

    #[test]
    fn test_mxfp8_grad_accum_footprint_and_unbiased_mean() {
        let rows = 8usize;
        let cols = 64usize;
        let n = rows * cols;
        let n_acc = 4usize;
        let mbs: Vec<Vec<f32>> = (0..n_acc)
            .map(|mi| (0..n).map(|i| (((i + mi * 31) as f32) * 0.17).sin() * 0.05).collect())
            .collect();
        let mut true_avg = vec![0.0f64; n];
        for mb in &mbs {
            for i in 0..n { true_avg[i] += (mb[i] as f64) / (n_acc as f64); }
        }
        let sample = engine::Mxfp8GradAccum::new(rows, cols);
        assert!((sample.bytes_per_param() - 1.03125).abs() < 1e-12);

        let trials = 64usize;
        let mut mean_acc = vec![0.0f64; n];
        for ti in 0..trials {
            let mut acc = engine::Mxfp8GradAccum::new(rows, cols);
            for (mi, mb) in mbs.iter().enumerate() {
                acc.accumulate_f32(mb, 1.0 / (n_acc as f32), (1000 + ti * 17 + mi) as u32);
            }
            let deq = acc.dequant_f32();
            for i in 0..n { mean_acc[i] += (deq[i] as f64) / (trials as f64); }
        }
        let mean_abs_err: f64 = mean_acc.iter().zip(true_avg.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>() / (n as f64);
        assert!(mean_abs_err < 1.5e-3, "MXFP8 grad accum bias too high: {mean_abs_err}");
    }

    #[test]
    fn test_lazy_decay_exact_parity_with_dense_and_bounded_floor() {
        let b_tot = 4usize;
        let rows = 8usize;
        let cols = 32usize;
        let total = b_tot * rows * cols;
        let w0: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();

        // Compare ExactAlgebraic lazy vs dense over 6 steps:
        // steps 1..5: only expert 0 active; step 6: expert 1 wakes up; experts 2,3 stay idle until flush!
        let mut w_dense = w0.clone();
        let mut m_dense = vec![0.0f32; total];
        let mut v1_d = vec![1e-30f32; b_tot * rows];
        let mut v2_d = vec![1e-30f32; b_tot * cols];

        let mut w_lazy = w0.clone();
        let mut m_lazy = vec![0.0f32; total];
        let mut v1_l = vec![1e-30f32; b_tot * rows];
        let mut v2_l = vec![1e-30f32; b_tot * cols];
        let mut ls_l = vec![0i32; b_tot];

        let cfg = VerifOptConfig {
            lr: 1e-2, min_lr: 1e-2, warmup_steps: 0, total_steps: 50,
            weight_decay: 0.10, beta1: 0.9, beta2: 0.99, eps: 1e-8,
            ..Default::default()
        };
        let mut r_obs = vec![0.0f32; b_tot * rows];
        let mut c_obs = vec![0.0f32; b_tot * cols];

        for si in 0..6 {
            let mut g = vec![0.0f32; total];
            for i in 0..(rows * cols) {
                g[i] = (((i + si * 7) as f32) * 0.23).cos() * 0.05;
            }
            if si == 5 {
                for i in 0..(rows * cols) {
                    g[rows * cols + i] = (((i + 99) as f32) * 0.31).sin() * 0.05;
                }
            }
            let sq = engine::grad_moments_matrix_f32_impl(&g, &mut r_obs, &mut c_obs, b_tot, rows, cols);
            let sc = engine::compute_step_scalars(si as i32, 1.0, sq, true, &cfg);

            // Dense: update all 4 banks via exact same step with dt=0
            let mut ls_all = vec![si as i32; b_tot];
            // Force all banks active in dense reference by running per-bank dense update directly:
            let alpha_sq = sc.scale_alpha * sc.scale_alpha;
            for b in 0..b_tot {
                let mut rsum = 0.0f64;
                for r in 0..rows {
                    let v1n = (cfg.beta2 * v1_d[b * rows + r] + (1.0 - cfg.beta2) * r_obs[b * rows + r] * alpha_sq).max(1e-30);
                    v1_d[b * rows + r] = v1n;
                    rsum += v1n as f64;
                }
                let irm = (1.0 / (rsum / (rows as f64)).max(1e-30)) as f32;
                for c in 0..cols {
                    v2_d[b * cols + c] = (cfg.beta2 * v2_d[b * cols + c] + (1.0 - cfg.beta2) * c_obs[b * cols + c] * alpha_sq).max(1e-30);
                }
                for r in 0..rows {
                    let rsq = (v1_d[b * rows + r] * irm).sqrt();
                    for c in 0..cols {
                        let idx = (b * rows + r) * cols + c;
                        let gv = g[idx] * sc.scale_alpha;
                        let mc = cfg.beta1 * m_dense[idx] + (1.0 - cfg.beta1) * gv;
                        m_dense[idx] = mc;
                        let wf = w_dense[idx];
                        w_dense[idx] = wf + sc.step_alpha * (mc / (rsq * v2_d[b * cols + c].sqrt() + sc.eps_fold)) + sc.wd_alpha * wf;
                    }
                }
                ls_all[b] = sc.step;
            }
            let _ = ls_all;

            let act = engine::step_sparse_banks_f32_inplace_impl(
                &mut w_lazy, &g, &mut m_lazy, &mut v1_l, &mut v2_l, &mut ls_l,
                &r_obs, &c_obs, b_tot, rows, cols, sc.step,
                cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold,
                true, SparseDecayPolicy::ExactAlgebraic, 0, true,
            );
            assert_eq!(act, if si == 5 { 2 } else { 1 });
        }
        // Experts 2 & 3 never touched before flush!
        assert_eq!(ls_l[2], 0);
        assert_eq!(ls_l[3], 0);
        // Active expert 0 & awakened expert 1 match dense algebraically!
        let err_e0: f32 = (0..(rows * cols)).map(|i| (w_lazy[i] - w_dense[i]).abs()).fold(0.0, f32::max);
        let err_e1: f32 = (rows * cols..2 * rows * cols).map(|i| (w_lazy[i] - w_dense[i]).abs()).fold(0.0, f32::max);
        assert!(err_e0 < 1e-6, "expert 0 err={err_e0}");
        assert!(err_e1 < 1e-5, "awakened expert 1 err={err_e1}");

        // Flush brings idle experts 2 & 3 into 100% parity with dense!
        let wd_keep = 1.0 - cfg.lr * cfg.weight_decay;
        let flushed = engine::flush_sparse_banks_f32_inplace_impl(
            &mut w_lazy, &mut m_lazy, &mut v1_l, &mut v2_l, &mut ls_l,
            b_tot, rows, cols, 6, cfg.beta1, cfg.beta2, wd_keep,
            true, SparseDecayPolicy::ExactAlgebraic, 0,
        );
        assert_eq!(flushed, 2);
        let err_all: f32 = (0..total).map(|i| (w_lazy[i] - w_dense[i]).abs()).fold(0.0, f32::max);
        assert!(err_all < 1e-5, "post-flush err={err_all}");

        // ActivityCoupled policy guarantees idle banks NEVER decay to zero even after 10,000 steps!
        let mut w_safe = vec![1.0f32; total];
        let mut m_safe = vec![0.0f32; total];
        let mut v1_s = vec![1e-30f32; b_tot * rows];
        let mut v2_s = vec![1e-30f32; b_tot * cols];
        let mut ls_s = vec![0i32; b_tot];
        engine::flush_sparse_banks_f32_inplace_impl(
            &mut w_safe, &mut m_safe, &mut v1_s, &mut v2_s, &mut ls_s,
            b_tot, rows, cols, 10_000, cfg.beta1, cfg.beta2, 0.99,
            true, SparseDecayPolicy::ActivityCoupled, 0,
        );
        assert_eq!(w_safe[0], 1.0, "ActivityCoupled must preserve sleeping expert weights");
    }

    #[test]
    fn test_pi_zero_sum_box_and_fair_weights_and_round_robin_and_zero1() {
        let mut bias = vec![0.35f32, 0.25, -0.1, -0.2, 0.4, -0.05, 0.1, -0.3];
        let mut integral = vec![0.0f32; 8];
        let usage = [0.25f32, 0.20, 0.05, 0.05, 0.20, 0.10, 0.10, 0.05];
        engine::pi_zero_sum_bias_update_impl(&mut bias, Some(&mut integral), &usage, 0.125, 0.10, 0.05, 0.02, 0.45, 0.98);
        let sum: f64 = bias.iter().map(|&x| x as f64).sum();
        assert!(sum.abs() < 1e-5, "PI zero-sum violated: sum={sum}");
        for &b in &bias {
            assert!(b.abs() <= 0.45 + 1e-6, "PI box violated: {b}");
        }

        // Fair domain weights
        let ema = [5.0f32, 0.01, 2.0, 1.0];
        let ids = [0i32, 1, 2, 3];
        let mut w_dom = [0.0f32; 4];
        engine::compute_fair_domain_weights_impl(&ema, &ids, 0.15, 0.5, &mut w_dom);
        let w_mean: f64 = w_dom.iter().map(|&x| x as f64).sum::<f64>() / 4.0;
        assert!((w_mean - 1.0).abs() < 1e-5);
        assert!(w_dom[1] > 0.5, "minority domain must stay protected");

        // 1/32 round-robin covers all 65 matrices within 32 steps
        let mut rr = engine::SpectralRoundRobin::default();
        let mut covered = vec![false; 65];
        for _ in 0..32 {
            let (s, cnt) = rr.next_range(65);
            for off in 0..cnt {
                covered[(s + off) % 65] = true;
            }
        }
        assert!(covered.iter().all(|&c| c));

        // ZeRO-1 partition covers every row exactly once
        let mut seen = vec![0usize; 130];
        for rank in 0..4 {
            let (s, e, _) = engine::zero1_shard_row_range(130, 4, rank);
            for r in s..e { seen[r] += 1; }
        }
        assert!(seen.iter().all(|&c| c == 1));
    }

    #[test]
    fn test_density_compaction_and_npz_vopt_safetensors_roundtrip() {
        let inter = 8usize;
        let hidden = 16usize;
        let mut gate: Vec<f32> = (0..(inter * hidden)).map(|i| ((i as f32) * 0.19).sin()).collect();
        let mut up: Vec<f32> = (0..(inter * hidden)).map(|i| ((i as f32) * 0.27).cos()).collect();
        let mut down: Vec<f32> = (0..(hidden * inter)).map(|i| ((i as f32) * 0.33).sin()).collect();
        // Zero out neuron 1 (gate), neuron 4 (up), neuron 6 (down)
        for h in 0..hidden { gate[1 * hidden + h] = 0.0; }
        for h in 0..hidden { up[4 * hidden + h] = 0.0; }
        for h in 0..hidden { down[h * inter + 6] = 0.0; }

        let tmp = std::env::temp_dir();
        let npz_in = tmp.join("verifopt_test_swiglu_in.npz");
        let npz_out = tmp.join("verifopt_test_swiglu_out.npz");
        let vopt_in = tmp.join("verifopt_test_swiglu_in.vopt");
        let vopt_out = tmp.join("verifopt_test_swiglu_out.vopt");
        let st_in = tmp.join("verifopt_test_swiglu_in.safetensors");
        let st_out = tmp.join("verifopt_test_swiglu_out.safetensors");

        let mut map = std::collections::BTreeMap::new();
        map.insert("w_gate".into(), density::F32Tensor { shape: vec![inter, hidden], data: gate });
        map.insert("w_up".into(), density::F32Tensor { shape: vec![inter, hidden], data: up });
        map.insert("w_down".into(), density::F32Tensor { shape: vec![hidden, inter], data: down });
        density::write_npz_stored(&npz_in, &map).unwrap();
        density::write_vopt_weights(&vopt_in, &map).unwrap();
        density::write_safetensors_f32(&st_in, &map).unwrap();

        for (src, dst) in [(&npz_in, &npz_out), (&vopt_in, &vopt_out), (&st_in, &st_out)] {
            let rep = density::compact_swiglu_checkpoint(src, Some(dst)).unwrap();
            assert_eq!(rep.removed, 3);
            assert_eq!(rep.neurons_after, 5);
            assert_eq!(rep.exact, 1);
            assert!((rep.cosine_similarity - 1.0).abs() < 1e-12);
        }

        for p in [&npz_in, &npz_out, &vopt_in, &vopt_out, &st_in, &st_out] {
            let _ = std::fs::remove_file(p);
        }
    }
}
