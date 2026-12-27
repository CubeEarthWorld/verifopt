//! VerifOpt Core Native C-ABI Library (`verifopt_core`).
//! Zero external crates, MIT license, formally verified in `proofs/verifopt_complete.mlw`.

pub mod mixed_quant;
pub mod numerics;

use mixed_quant::GgmlQtype;
use numerics::{VoMxfp8SteStats, VoVitalityReport, ABI_VERSION};

#[no_mangle]
pub extern "C" fn vo_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn vo_num_threads() -> u32 {
    numerics::num_threads() as u32
}

// ============================================================================
// OCP MXFP8 (VEC32_UE8M0) + Blackwell 128x4 Swizzle + Unbiased 20-bit SR-E4M3FN
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn vo_mxfp8_pack_f32(
    src: *const f32,
    rows: usize,
    cols: usize,
    use_sr: u8,
    sr_seed: u32,
    sr_offset: u32,
    out_q: *mut u8,
    out_s: *mut u8,
) -> i32 {
    if rows == 0 || cols == 0 {
        return 0;
    }
    if src.is_null() || out_q.is_null() || out_s.is_null() {
        return -1;
    }
    let nb = (cols + 31) / 32;
    numerics::mxfp8_pack_f32_impl(
        std::slice::from_raw_parts(src, rows * cols),
        rows,
        cols,
        use_sr != 0,
        sr_seed,
        sr_offset,
        std::slice::from_raw_parts_mut(out_q, rows * cols),
        std::slice::from_raw_parts_mut(out_s, rows * nb),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_mxfp8_unpack_f32(
    q_u8: *const u8,
    s_u8: *const u8,
    rows: usize,
    cols: usize,
    out_f32: *mut f32,
) -> i32 {
    if rows == 0 || cols == 0 {
        return 0;
    }
    if q_u8.is_null() || s_u8.is_null() || out_f32.is_null() {
        return -1;
    }
    let nb = (cols + 31) / 32;
    numerics::mxfp8_unpack_f32_impl(
        std::slice::from_raw_parts(q_u8, rows * cols),
        std::slice::from_raw_parts(s_u8, rows * nb),
        rows,
        cols,
        std::slice::from_raw_parts_mut(out_f32, rows * cols),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_mxfp8_accum_f32_sr(
    q_inout: *mut u8,
    s_inout: *mut u8,
    g_micro_f32: *const f32,
    rows: usize,
    cols: usize,
    inv_n_acc: f32,
    sr_seed: u32,
    sr_offset: u32,
) -> i32 {
    if rows == 0 || cols == 0 {
        return 0;
    }
    if q_inout.is_null() || s_inout.is_null() || g_micro_f32.is_null() {
        return -1;
    }
    let nb = (cols + 31) / 32;
    numerics::mxfp8_accum_f32_sr_impl(
        std::slice::from_raw_parts_mut(q_inout, rows * cols),
        std::slice::from_raw_parts_mut(s_inout, rows * nb),
        std::slice::from_raw_parts(g_micro_f32, rows * cols),
        rows,
        cols,
        inv_n_acc,
        sr_seed,
        sr_offset,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_blackwell_ue8m0_swizzle(
    src_rm: *const u8,
    rows: usize,
    k_blocks: usize,
    dst_swizzled: *mut u8,
    out_total_bytes: *mut usize,
) -> i32 {
    let (m_pad, k_pad) = numerics::blackwell_ue8m0_swizzle_dims(rows, k_blocks);
    let total = m_pad * k_pad;
    if !out_total_bytes.is_null() {
        *out_total_bytes = total;
    }
    if rows == 0 || k_blocks == 0 {
        return 0;
    }
    if src_rm.is_null() || dst_swizzled.is_null() {
        return -1;
    }
    numerics::blackwell_ue8m0_swizzle_impl(
        std::slice::from_raw_parts(src_rm, rows * k_blocks),
        rows,
        k_blocks,
        std::slice::from_raw_parts_mut(dst_swizzled, total),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_blackwell_ue8m0_unswizzle(
    src_swizzled: *const u8,
    rows: usize,
    k_blocks: usize,
    dst_rm: *mut u8,
) -> i32 {
    if rows == 0 || k_blocks == 0 {
        return 0;
    }
    if src_swizzled.is_null() || dst_rm.is_null() {
        return -1;
    }
    let (m_pad, k_pad) = numerics::blackwell_ue8m0_swizzle_dims(rows, k_blocks);
    numerics::blackwell_ue8m0_unswizzle_impl(
        std::slice::from_raw_parts(src_swizzled, m_pad * k_pad),
        rows,
        k_blocks,
        std::slice::from_raw_parts_mut(dst_rm, rows * k_blocks),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_po2_equilibrate_swiglu_mxfp8_channel_major(
    q_up: *const u8,
    s_up: *mut u8,
    q_dn_t: *const u8,
    s_dn_t: *mut u8,
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
    out_k_shifts: *mut i32,
    out_num_shifted: *mut usize,
) -> i32 {
    if h_dim == 0 || d_dim == 0 {
        if !out_num_shifted.is_null() { *out_num_shifted = 0; }
        return 0;
    }
    if q_up.is_null() || s_up.is_null() || q_dn_t.is_null() || s_dn_t.is_null() {
        return -1;
    }
    let nb = (d_dim + 31) / 32;
    let ks = if out_k_shifts.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts_mut(out_k_shifts, h_dim))
    };
    let n = numerics::po2_equilibrate_swiglu_mxfp8_channel_major_impl(
        std::slice::from_raw_parts(q_up, h_dim * d_dim),
        std::slice::from_raw_parts_mut(s_up, h_dim * nb),
        std::slice::from_raw_parts(q_dn_t, h_dim * d_dim),
        std::slice::from_raw_parts_mut(s_dn_t, h_dim * nb),
        h_dim,
        d_dim,
        po2_cap,
        ks,
    );
    if !out_num_shifted.is_null() { *out_num_shifted = n; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_mxfp8_quantize(
    w: *const f32,
    rows: usize,
    cols: usize,
    imp: *const f32,
    exp_offsets: *const i32,
    n_offsets: usize,
    out_q: *mut u8,
    out_u8: *mut u8,
    out_dequant: *mut f32,
    out_mse: *mut f64,
) -> i32 {
    if out_mse.is_null() {
        return -1;
    }
    if rows == 0 || cols == 0 {
        *out_mse = 0.0;
        return 0;
    }
    if w.is_null() || out_q.is_null() || out_u8.is_null() || out_dequant.is_null() {
        return -1;
    }
    let nb = (cols + 31) / 32;
    let w_s = std::slice::from_raw_parts(w, rows * cols);
    let imp_s = if imp.is_null() { None } else { Some(std::slice::from_raw_parts(imp, cols)) };
    let offs_s = if exp_offsets.is_null() || n_offsets == 0 { &[] } else { std::slice::from_raw_parts(exp_offsets, n_offsets) };
    let oq = std::slice::from_raw_parts_mut(out_q, rows * cols);
    let ou = std::slice::from_raw_parts_mut(out_u8, rows * nb);
    let od = std::slice::from_raw_parts_mut(out_dequant, rows * cols);
    *out_mse = numerics::mxfp8_quantize_impl(w_s, rows, cols, imp_s, offs_s, oq, ou, od);
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_mxfp8_block32_ste_f32(
    x: *const f32,
    rows: usize,
    cols: usize,
    conditioned_wht: u8,
    scale_clip_factor: f64,
    with_stats: u8,
    out_deq: *mut f32,
    out_stats: *mut VoMxfp8SteStats,
) -> i32 {
    if out_stats.is_null() || (rows > 0 && cols > 0 && (x.is_null() || out_deq.is_null())) {
        return -1;
    }
    let n = rows * cols;
    let xs = if n > 0 { std::slice::from_raw_parts(x, n) } else { &[] };
    let od = if n > 0 { std::slice::from_raw_parts_mut(out_deq, n) } else { &mut [] };
    *out_stats = numerics::mxfp8_block32_ste_f32_impl(
        xs, rows, cols, conditioned_wht != 0, scale_clip_factor, with_stats != 0, od,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_cosine_similarity_f32(a: *const f32, b: *const f32, len: usize) -> f64 {
    if len == 0 || a.is_null() || b.is_null() {
        return f64::NAN;
    }
    numerics::cosine_similarity_f32_impl(
        std::slice::from_raw_parts(a, len),
        std::slice::from_raw_parts(b, len),
    )
}

#[no_mangle]
pub unsafe extern "C" fn vo_cosine_similarity_f64(a: *const f64, b: *const f64, len: usize) -> f64 {
    if len == 0 || a.is_null() || b.is_null() {
        return f64::NAN;
    }
    numerics::cosine_similarity_f64_impl(
        std::slice::from_raw_parts(a, len),
        std::slice::from_raw_parts(b, len),
    )
}

#[no_mangle]
pub unsafe extern "C" fn vo_dead_swiglu_indices_f32(
    gate: *const f32,
    up: *const f32,
    down: *const f32,
    b_gate: *const f32,
    b_up: *const f32,
    inter: usize,
    hidden: usize,
    out_indices: *mut i64,
    out_count: *mut usize,
) -> i32 {
    if out_count.is_null() {
        return -1;
    }
    if inter == 0 || hidden == 0 {
        *out_count = 0;
        return 0;
    }
    if gate.is_null() || up.is_null() || down.is_null() || out_indices.is_null() {
        return -1;
    }
    let g = std::slice::from_raw_parts(gate, inter * hidden);
    let u = std::slice::from_raw_parts(up, inter * hidden);
    let d = std::slice::from_raw_parts(down, hidden * inter);
    let bg = if b_gate.is_null() { None } else { Some(std::slice::from_raw_parts(b_gate, inter)) };
    let bu = if b_up.is_null() { None } else { Some(std::slice::from_raw_parts(b_up, inter)) };
    let o = std::slice::from_raw_parts_mut(out_indices, inter);
    *out_count = numerics::dead_swiglu_indices_f32_impl(g, u, d, bg, bu, inter, hidden, o);
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_safe_dual_po2_interval(
    mul_exp_min: i32,
    mul_exp_max: i32,
    div_exp_min: i32,
    div_exp_max: i32,
    po2_cap: i32,
    out_lo: *mut i32,
    out_hi: *mut i32,
) {
    let (lo, hi) = numerics::safe_dual_po2_interval_impl(mul_exp_min, mul_exp_max, div_exp_min, div_exp_max, po2_cap);
    if !out_lo.is_null() { *out_lo = lo; }
    if !out_hi.is_null() { *out_hi = hi; }
}

#[no_mangle]
pub extern "C" fn vo_safe_dual_po2_select_k(
    k_ideal: i32,
    mul_exp_min: i32,
    mul_exp_max: i32,
    div_exp_min: i32,
    div_exp_max: i32,
    po2_cap: i32,
) -> i32 {
    numerics::safe_dual_po2_select_k_impl(k_ideal, mul_exp_min, mul_exp_max, div_exp_min, div_exp_max, po2_cap)
}

#[no_mangle]
pub unsafe extern "C" fn vo_po2_equilibrate_swiglu_f32(
    w_up: *mut f32,
    w_dn: *mut f32,
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
    repair_bf16_subnormals: u8,
    out_k_shifts: *mut i32,
    out_num_shifted: *mut usize,
) -> i32 {
    if h_dim == 0 || d_dim == 0 {
        if !out_num_shifted.is_null() { *out_num_shifted = 0; }
        return 0;
    }
    if w_up.is_null() || w_dn.is_null() {
        return -1;
    }
    let u = std::slice::from_raw_parts_mut(w_up, h_dim * d_dim);
    let d = std::slice::from_raw_parts_mut(w_dn, d_dim * h_dim);
    let ks = if out_k_shifts.is_null() { None } else { Some(std::slice::from_raw_parts_mut(out_k_shifts, h_dim)) };
    let n = numerics::po2_equilibrate_swiglu_f32_impl(u, d, h_dim, d_dim, po2_cap, repair_bf16_subnormals != 0, ks);
    if !out_num_shifted.is_null() { *out_num_shifted = n; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_po2_equilibrate_swiglu_bf16(
    w_up: *mut u16,
    w_dn: *mut u16,
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
    repair_bf16_subnormals: u8,
    out_k_shifts: *mut i32,
    out_num_shifted: *mut usize,
) -> i32 {
    if h_dim == 0 || d_dim == 0 {
        if !out_num_shifted.is_null() { *out_num_shifted = 0; }
        return 0;
    }
    if w_up.is_null() || w_dn.is_null() {
        return -1;
    }
    let u = std::slice::from_raw_parts_mut(w_up, h_dim * d_dim);
    let d = std::slice::from_raw_parts_mut(w_dn, d_dim * h_dim);
    let ks = if out_k_shifts.is_null() { None } else { Some(std::slice::from_raw_parts_mut(out_k_shifts, h_dim)) };
    let n = numerics::po2_equilibrate_swiglu_bf16_impl(u, d, h_dim, d_dim, po2_cap, repair_bf16_subnormals != 0, ks);
    if !out_num_shifted.is_null() { *out_num_shifted = n; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_sr_bf16_round_f32(
    input_f32: *const f32,
    len: usize,
    seed: u32,
    offset: u32,
    out_bf16_bits: *mut u16,
) -> i32 {
    if len == 0 {
        return 0;
    }
    if input_f32.is_null() || out_bf16_bits.is_null() {
        return -1;
    }
    numerics::sr_bf16_round_f32_impl(
        std::slice::from_raw_parts(input_f32, len),
        seed,
        offset,
        std::slice::from_raw_parts_mut(out_bf16_bits, len),
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_wd_1d_cancel_f32(
    p_inout: *mut f32,
    p_old: *const f32,
    len: usize,
    lr: f64,
    wd: f64,
) -> i32 {
    if len == 0 {
        return 0;
    }
    if p_inout.is_null() || p_old.is_null() {
        return -1;
    }
    numerics::wd_1d_cancel_f32_impl(
        std::slice::from_raw_parts_mut(p_inout, len),
        std::slice::from_raw_parts(p_old, len),
        lr,
        wd,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_orthogonal_bulk_spectral_cap_f32(
    mat: *mut f32,
    rows: usize,
    cols: usize,
    max_top1_share: f64,
    iters: u32,
    out_share_before: *mut f64,
    out_share_after: *mut f64,
) -> i32 {
    if rows == 0 || cols == 0 {
        if !out_share_before.is_null() { *out_share_before = 0.0; }
        if !out_share_after.is_null() { *out_share_after = 0.0; }
        return 0;
    }
    if mat.is_null() {
        return -1;
    }
    let m = std::slice::from_raw_parts_mut(mat, rows * cols);
    let (sb, sa) = numerics::orthogonal_bulk_spectral_cap_f32_impl(m, rows, cols, max_top1_share, iters as usize);
    if !out_share_before.is_null() { *out_share_before = sb; }
    if !out_share_after.is_null() { *out_share_after = sa; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_fair_floor_fisher_f32(
    imp_in: *const f32,
    len: usize,
    tau_fair: f64,
    fair_eta: f64,
    n_experts: usize,
    out_imp: *mut f32,
    out_min_before: *mut f64,
    out_min_after: *mut f64,
    out_frac_floored: *mut f64,
) -> i32 {
    if len == 0 {
        if !out_min_before.is_null() { *out_min_before = 1.0; }
        if !out_min_after.is_null() { *out_min_after = 1.0; }
        if !out_frac_floored.is_null() { *out_frac_floored = 0.0; }
        return 0;
    }
    if imp_in.is_null() || out_imp.is_null() {
        return -1;
    }
    let (mb, ma, ff) = numerics::fair_floor_fisher_f32_impl(
        std::slice::from_raw_parts(imp_in, len),
        tau_fair,
        fair_eta,
        n_experts,
        std::slice::from_raw_parts_mut(out_imp, len),
    );
    if !out_min_before.is_null() { *out_min_before = mb; }
    if !out_min_after.is_null() { *out_min_after = ma; }
    if !out_frac_floored.is_null() { *out_frac_floored = ff; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_cayley_orthogonal_f32(
    m_in: *const f32,
    d: usize,
    out_q: *mut f32,
    out_ortho_err: *mut f64,
) -> i32 {
    if d == 0 {
        if !out_ortho_err.is_null() { *out_ortho_err = 0.0; }
        return 0;
    }
    if m_in.is_null() || out_q.is_null() {
        return -1;
    }
    match numerics::cayley_orthogonal_f64_impl(
        std::slice::from_raw_parts(m_in, d * d),
        d,
        std::slice::from_raw_parts_mut(out_q, d * d),
    ) {
        Ok(err) => {
            if !out_ortho_err.is_null() { *out_ortho_err = err; }
            0
        }
        Err(c) => c,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vo_hessian_ldlq_block_f32(
    w_rows: *const f32,
    h_mat: *const f32,
    rows: usize,
    cols: usize,
    n_bits: u32,
    damp: f64,
    out_deq: *mut f32,
    out_h_err: *mut f64,
) -> i32 {
    if rows == 0 || cols == 0 {
        if !out_h_err.is_null() { *out_h_err = 0.0; }
        return 0;
    }
    if w_rows.is_null() || h_mat.is_null() || out_deq.is_null() {
        return -1;
    }
    match numerics::hessian_ldlq_block_f32_impl(
        std::slice::from_raw_parts(w_rows, rows * cols),
        std::slice::from_raw_parts(h_mat, cols * cols),
        rows,
        cols,
        n_bits,
        damp,
        std::slice::from_raw_parts_mut(out_deq, rows * cols),
    ) {
        Ok(err) => {
            if !out_h_err.is_null() { *out_h_err = err; }
            0
        }
        Err(c) => c,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vo_audit_matrix_vitality_f32(
    mat: *const f32,
    rows: usize,
    cols: usize,
    max_top1_share: f64,
    compute_spectral: u8,
    out_report: *mut VoVitalityReport,
) -> i32 {
    if out_report.is_null() || (rows > 0 && cols > 0 && mat.is_null()) {
        return -1;
    }
    let sl = if rows > 0 && cols > 0 { std::slice::from_raw_parts(mat, rows * cols) } else { &[] };
    *out_report = numerics::audit_matrix_vitality_f32_impl(sl, rows, cols, max_top1_share, compute_spectral != 0);
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_audit_matrix_vitality_bf16(
    bits: *const u16,
    rows: usize,
    cols: usize,
    max_top1_share: f64,
    compute_spectral: u8,
    out_report: *mut VoVitalityReport,
) -> i32 {
    if out_report.is_null() || (rows > 0 && cols > 0 && bits.is_null()) {
        return -1;
    }
    let sl = if rows > 0 && cols > 0 { std::slice::from_raw_parts(bits, rows * cols) } else { &[] };
    *out_report = numerics::audit_matrix_vitality_bf16_impl(sl, rows, cols, max_top1_share, compute_spectral != 0);
    0
}

// ============================================================================
// Mixed-Precision Optimization & Multi-Threaded GGML Block Quantization FFI
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn vo_lower_convex_hull(
    costs: *const f64,
    errs: *const f64,
    n: usize,
    out_indices: *mut usize,
    out_len: *mut usize,
) -> i32 {
    if out_len.is_null() {
        return -1;
    }
    if n == 0 {
        *out_len = 0;
        return 0;
    }
    if costs.is_null() || errs.is_null() || out_indices.is_null() {
        return -1;
    }
    let h = mixed_quant::lower_convex_hull_indices(
        std::slice::from_raw_parts(costs, n),
        std::slice::from_raw_parts(errs, n),
    );
    let o = std::slice::from_raw_parts_mut(out_indices, n);
    for (i, &v) in h.iter().enumerate() {
        o[i] = v;
    }
    *out_len = h.len();
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_solve_mckp_fixed_lambda(
    item_offsets: *const usize,
    n_items: usize,
    opt_bytes: *const f64,
    opt_lat: *const f64,
    opt_err: *const f64,
    total_opts: usize,
    budget_bytes: f64,
    lam: f64,
    has_lat_budget: u8,
    budget_lat_us: f64,
    out_chosen_local: *mut usize,
    out_stats5: *mut f64,
) -> i32 {
    if n_items == 0 {
        if !out_stats5.is_null() {
            std::slice::from_raw_parts_mut(out_stats5, 5).fill(0.0);
        }
        return 0;
    }
    if item_offsets.is_null() || opt_bytes.is_null() || opt_lat.is_null() || opt_err.is_null() || out_chosen_local.is_null() {
        return -1;
    }
    let offs = std::slice::from_raw_parts(item_offsets, n_items + 1);
    let b = std::slice::from_raw_parts(opt_bytes, total_opts);
    let l = std::slice::from_raw_parts(opt_lat, total_opts);
    let e = std::slice::from_raw_parts(opt_err, total_opts);
    let ch = std::slice::from_raw_parts_mut(out_chosen_local, n_items);
    let bl = if has_lat_budget != 0 { Some(budget_lat_us) } else { None };
    match mixed_quant::solve_mckp_fixed_lambda_impl(offs, b, l, e, budget_bytes, lam, bl, ch) {
        Ok((tb, tl, te, min_b, max_b)) => {
            if !out_stats5.is_null() {
                let s = std::slice::from_raw_parts_mut(out_stats5, 5);
                s[0] = tb;
                s[1] = tl;
                s[2] = te;
                s[3] = min_b;
                s[4] = max_b;
            }
            0
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vo_prune_speed_dominated(
    item_offsets: *const usize,
    n_items: usize,
    opt_bytes: *const f64,
    opt_lat: *const f64,
    opt_err: *const f64,
    opt_is_copy: *const u8,
    total_opts: usize,
    budget_bytes: f64,
    prune_el_dominated: u8,
    out_keep: *mut u8,
    out_n_pruned: *mut usize,
) -> i32 {
    if n_items == 0 || total_opts == 0 {
        if !out_n_pruned.is_null() { *out_n_pruned = 0; }
        return 0;
    }
    if item_offsets.is_null() || opt_bytes.is_null() || opt_lat.is_null() || opt_err.is_null() || opt_is_copy.is_null() || out_keep.is_null() {
        return -1;
    }
    let n_pruned = mixed_quant::prune_speed_dominated_impl(
        std::slice::from_raw_parts(item_offsets, n_items + 1),
        std::slice::from_raw_parts(opt_bytes, total_opts),
        std::slice::from_raw_parts(opt_lat, total_opts),
        std::slice::from_raw_parts(opt_err, total_opts),
        std::slice::from_raw_parts(opt_is_copy, total_opts),
        budget_bytes,
        prune_el_dominated != 0,
        std::slice::from_raw_parts_mut(out_keep, total_opts),
    );
    if !out_n_pruned.is_null() { *out_n_pruned = n_pruned; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_primal_polish_2d(
    item_offsets: *const usize,
    n_items: usize,
    opt_bytes: *const f64,
    opt_lat: *const f64,
    opt_tg: *const f64,
    opt_err: *const f64,
    total_opts: usize,
    chosen_local_inout: *mut usize,
    budget_bytes: f64,
    target_lat_us: f64,
    has_tg_budget: u8,
    target_tg_us: f64,
    out_stats3: *mut f64,
) -> i32 {
    if n_items == 0 {
        if !out_stats3.is_null() {
            std::slice::from_raw_parts_mut(out_stats3, 3).fill(0.0);
        }
        return 0;
    }
    if item_offsets.is_null() || opt_bytes.is_null() || opt_lat.is_null() || opt_tg.is_null() || opt_err.is_null() || chosen_local_inout.is_null() {
        return -1;
    }
    let (tb, tl, te) = mixed_quant::primal_polish_2d_impl(
        std::slice::from_raw_parts(item_offsets, n_items + 1),
        std::slice::from_raw_parts(opt_bytes, total_opts),
        std::slice::from_raw_parts(opt_lat, total_opts),
        std::slice::from_raw_parts(opt_tg, total_opts),
        std::slice::from_raw_parts(opt_err, total_opts),
        std::slice::from_raw_parts_mut(chosen_local_inout, n_items),
        budget_bytes,
        target_lat_us,
        if has_tg_budget != 0 { Some(target_tg_us) } else { None },
    );
    if !out_stats3.is_null() {
        let s = std::slice::from_raw_parts_mut(out_stats3, 3);
        s[0] = tb;
        s[1] = tl;
        s[2] = te;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn vo_ggml_dequant_f32(
    qtype_id: u32,
    raw: *const u8,
    raw_len: usize,
    rows: usize,
    cols: usize,
    out_f32: *mut f32,
) -> i32 {
    let qt = match GgmlQtype::from_u32(qtype_id) {
        Some(q) => q,
        None => return -1,
    };
    if rows == 0 || cols == 0 {
        return 0;
    }
    if raw.is_null() || out_f32.is_null() {
        return -1;
    }
    match mixed_quant::ggml_dequant_f32_impl(
        qt,
        std::slice::from_raw_parts(raw, raw_len),
        rows,
        cols,
        std::slice::from_raw_parts_mut(out_f32, rows * cols),
    ) {
        Ok(()) => 0,
        Err(c) => c,
    }
}

#[no_mangle]
pub unsafe extern "C" fn vo_ggml_quant_f32(
    qtype_id: u32,
    w: *const f32,
    imp: *const f32,
    rows: usize,
    cols: usize,
    refine_iters: usize,
    clip_grid: *const f32,
    n_clips: usize,
    out_raw: *mut u8,
    out_raw_len: usize,
    out_deq: *mut f32,
    out_abs_err: *mut f64,
    out_rel_err: *mut f64,
) -> i32 {
    let qt = match GgmlQtype::from_u32(qtype_id) {
        Some(q) => q,
        None => return -1,
    };
    if rows == 0 || cols == 0 {
        if !out_abs_err.is_null() { *out_abs_err = 0.0; }
        if !out_rel_err.is_null() { *out_rel_err = 0.0; }
        return 0;
    }
    if w.is_null() {
        return -1;
    }
    let w_s = std::slice::from_raw_parts(w, rows * cols);
    let imp_s = if imp.is_null() { None } else { Some(std::slice::from_raw_parts(imp, cols)) };
    let clips = if clip_grid.is_null() || n_clips == 0 { &[] } else { std::slice::from_raw_parts(clip_grid, n_clips) };
    let oraw = if out_raw.is_null() || out_raw_len == 0 {
        None
    } else {
        Some(std::slice::from_raw_parts_mut(out_raw, out_raw_len))
    };
    let odeq = if out_deq.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts_mut(out_deq, rows * cols))
    };
    match mixed_quant::ggml_quant_f32_impl(qt, w_s, imp_s, rows, cols, refine_iters, clips, oraw, odeq) {
        Ok((ae, re)) => {
            if !out_abs_err.is_null() { *out_abs_err = ae; }
            if !out_rel_err.is_null() { *out_rel_err = re; }
            0
        }
        Err(c) => c,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e4m3fn_fast_bitwise_exact_parity_with_f64_reference() {
        // Exhaustively verify all 256 LUT entries round-trip identically and dense edge cases match f64 reference.
        for b in 0u8..=255 {
            let v = numerics::e4m3fn_to_f32(b);
            if b == 0x7F || b == 0xFF {
                assert!(v.is_nan());
                assert_eq!(numerics::f32_to_e4m3fn_fast(v), 0x7F);
            } else {
                let re = numerics::f32_to_e4m3fn_fast(v);
                assert_eq!(re, b, "roundtrip mismatch for byte {b:#04x} val={v}");
                assert_eq!(re, numerics::f32_to_e4m3fn(v as f64));
            }
        }
        // Check 100,000 points across subnormals, boundaries, ties-to-even, saturation, infinities
        let specials = [
            0.0f32, -0.0, 1e-12, 1.0 / 1024.0, 3.0 / 1024.0, 15.0 / 1024.0,
            0.015625, 0.015625 - 1e-6, 0.015625 + 1e-6,
            1.0, 1.0625, 1.1875, 1.9375, 2.0,
            416.0, 432.0, 447.9999, 448.0, 448.1, 1e9, -448.0, -1e9, f32::INFINITY, f32::NEG_INFINITY,
        ];
        for &x in &specials {
            assert_eq!(
                numerics::f32_to_e4m3fn_fast(x),
                numerics::f32_to_e4m3fn(x as f64),
                "fast vs f64 mismatch at {x}"
            );
        }
        for i in -50_000..=50_000 {
            let x = (i as f32) * 0.01013;
            assert_eq!(
                numerics::f32_to_e4m3fn_fast(x),
                numerics::f32_to_e4m3fn(x as f64),
                "mismatch at {x}"
            );
        }
    }

    #[test]
    fn test_sr_e4m3fn_unbiased_normal_and_subnormal_and_no_nan() {
        // Test normal, boundary-near-448, and subnormal values for exact unbiased expectation
        for &target in &[0.0053f32, 0.0149, 0.0234, 1.03125, -3.37, 430.5, 447.5] {
            let n = 65_536usize;
            let mut sum = 0.0f64;
            for i in 0..n {
                let d = numerics::splitmix32_dither(i as u32, 0xCAFE_BABE);
                let q = numerics::f32_to_e4m3fn_sr(target, d);
                assert_ne!(q & 0x7F, 0x7F, "SR-E4M3FN must never emit NaN for finite {target}");
                sum += numerics::e4m3fn_to_f32(q) as f64;
            }
            let mean = sum / (n as f64);
            let tol = (target.abs() as f64 * 5e-3).max(2e-4);
            assert!(
                (mean - (target as f64)).abs() < tol,
                "SR-E4M3FN bias too high for {target}: mean={mean}, tol={tol}"
            );
        }
    }

    #[test]
    fn test_blackwell_128x4_ue8m0_swizzle_bijection() {
        for &(rows, kb) in &[(1, 1), (32, 4), (128, 4), (130, 7), (257, 13)] {
            let (m_pad, k_pad) = numerics::blackwell_ue8m0_swizzle_dims(rows, kb);
            let mut seen = vec![false; m_pad * k_pad];
            for r in 0..m_pad {
                for k in 0..k_pad {
                    let off = numerics::blackwell_ue8m0_swizzle_offset(r, k, k_pad);
                    assert!(off < m_pad * k_pad);
                    assert!(!seen[off], "duplicate swizzle offset {off}");
                    seen[off] = true;
                    assert_eq!(numerics::blackwell_ue8m0_unswizzle_coords(off, k_pad), (r, k));
                }
            }
            let src: Vec<u8> = (0..(rows * kb)).map(|i| ((i % 200) + 20) as u8).collect();
            let mut swz = vec![0u8; m_pad * k_pad];
            let mut back = vec![0u8; rows * kb];
            numerics::blackwell_ue8m0_swizzle_impl(&src, rows, kb, &mut swz);
            numerics::blackwell_ue8m0_unswizzle_impl(&swz, rows, kb, &mut back);
            assert_eq!(src, back);
        }
    }

    #[test]
    fn test_e8m0_integer_shift_po2_equilibration_exact_invariance() {
        let h_dim = 8usize;
        let d_dim = 64usize;
        let nb = d_dim / 32;
        let mut w_up = vec![0.0f32; h_dim * d_dim];
        let mut w_dn_t = vec![0.0f32; h_dim * d_dim];
        for h in 0..h_dim {
            let scale_u = if h % 2 == 0 { 0.0625f32 } else { 16.0f32 };
            let scale_d = if h % 2 == 0 { 16.0f32 } else { 0.0625f32 };
            for d in 0..d_dim {
                w_up[h * d_dim + d] = (((d as f32) * 0.31 + (h as f32)).sin()) * scale_u;
                w_dn_t[h * d_dim + d] = (((d as f32) * 0.19 - (h as f32)).cos()) * scale_d;
            }
        }
        let mut q_up = vec![0u8; h_dim * d_dim];
        let mut s_up = vec![127u8; h_dim * nb];
        let mut q_dn = vec![0u8; h_dim * d_dim];
        let mut s_dn = vec![127u8; h_dim * nb];
        numerics::mxfp8_pack_f32_impl(&w_up, h_dim, d_dim, false, 0, 0, &mut q_up, &mut s_up);
        numerics::mxfp8_pack_f32_impl(&w_dn_t, h_dim, d_dim, false, 0, 0, &mut q_dn, &mut s_dn);

        let mut u_before = vec![0.0f32; h_dim * d_dim];
        let mut d_before = vec![0.0f32; h_dim * d_dim];
        numerics::mxfp8_unpack_f32_impl(&q_up, &s_up, h_dim, d_dim, &mut u_before);
        numerics::mxfp8_unpack_f32_impl(&q_dn, &s_dn, h_dim, d_dim, &mut d_before);
        let q_up_orig = q_up.clone();
        let q_dn_orig = q_dn.clone();

        let mut ks = vec![0i32; h_dim];
        let shifted = numerics::po2_equilibrate_swiglu_mxfp8_channel_major_impl(
            &q_up, &mut s_up, &q_dn, &mut s_dn, h_dim, d_dim, 6, Some(&mut ks),
        );
        assert_eq!(shifted, h_dim);
        // Zero mantissa/code touch!
        assert_eq!(q_up, q_up_orig);
        assert_eq!(q_dn, q_dn_orig);

        let mut u_after = vec![0.0f32; h_dim * d_dim];
        let mut d_after = vec![0.0f32; h_dim * d_dim];
        numerics::mxfp8_unpack_f32_impl(&q_up, &s_up, h_dim, d_dim, &mut u_after);
        numerics::mxfp8_unpack_f32_impl(&q_dn, &s_dn, h_dim, d_dim, &mut d_after);
        for i in 0..(h_dim * d_dim) {
            let p0 = (u_before[i] as f64) * (d_before[i] as f64);
            let p1 = (u_after[i] as f64) * (d_after[i] as f64);
            assert_eq!(p0, p1, "exact E8M0 bilinear invariance violated at {i}");
        }
    }

    #[test]
    fn test_po2_safety_and_bilinear_invariance() {
        assert_eq!(numerics::safe_dual_po2_select_k_impl(0, 0, 254, 127, 127, 6), 0);
        assert_eq!(numerics::safe_dual_po2_select_k_impl(3, 120, 130, 120, 130, 6), 3);

        let mut wu = vec![0.25f32, 0.5, 0.125, 0.25];
        let mut wd = vec![4.0f32, 8.0, 2.0, 4.0];
        let prod_before: Vec<f32> = (0..2).map(|h| wu[h * 2] * wd[h]).collect();
        let mut ks = vec![0i32; 2];
        let shifted = numerics::po2_equilibrate_swiglu_f32_impl(&mut wu, &mut wd, 2, 2, 6, false, Some(&mut ks));
        assert_eq!(shifted, 2);
        let prod_after: Vec<f32> = (0..2).map(|h| wu[h * 2] * wd[h]).collect();
        assert_eq!(prod_before, prod_after);
    }

    #[test]
    fn test_sr_bf16_unbiased_and_mxfp8_nonfinite() {
        let val = 1.0f32 + 2.0f32.powi(-8);
        let inp = vec![val; 65536];
        let mut out = vec![0u16; 65536];
        numerics::sr_bf16_round_f32_impl(&inp, 0x12345678, 0, &mut out);
        let mean: f64 = out.iter().map(|&b| numerics::bf16_to_f32(b) as f64).sum::<f64>() / 65536.0;
        assert!((mean - (val as f64)).abs() < 5e-4, "mean={mean}");

        let x = [1.0f32, f32::INFINITY];
        let mut deq = [0.0f32; 2];
        let st = numerics::mxfp8_block32_ste_f32_impl(&x, 1, 2, false, 1.0, true, &mut deq);
        assert_eq!(st.finite, 0);
        assert!(deq[0].is_nan() && deq[1].is_nan());

        let w: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();
        let mut q = vec![0u8; 64];
        let mut u = vec![0u8; 2];
        let mut wh = vec![0.0f32; 64];
        let mse = numerics::mxfp8_quantize_impl(&w, 1, 64, None, &[0, -1], &mut q, &mut u, &mut wh);
        assert!(mse >= 0.0 && mse < 1e-2);
    }

    #[test]
    fn test_dead_swiglu_with_and_without_bias() {
        let gate = [1.0f32, 2.0, 0.0, 0.0, 3.0, 4.0];
        let up = [1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0];
        let down = [1.0f32, 1.0, 1.0, 2.0, 2.0, 2.0];
        let mut out = [0i64; 3];
        let cnt = numerics::dead_swiglu_indices_f32_impl(&gate, &up, &down, None, None, 3, 2, &mut out);
        assert_eq!(cnt, 2);
        assert_eq!(&out[..2], &[1, 2]);
        let bg = [0.0f32, 0.5, 0.0];
        let cnt2 = numerics::dead_swiglu_indices_f32_impl(&gate, &up, &down, Some(&bg), None, 3, 2, &mut out);
        assert_eq!(cnt2, 1);
        assert_eq!(out[0], 2);
    }

    #[test]
    fn test_pareto_mckp_and_polish_monotonic() {
        let offsets = [0usize, 3, 6];
        let bytes = [100.0, 200.0, 400.0, 100.0, 200.0, 400.0];
        let lat = [10.0, 12.0, 15.0, 10.0, 12.0, 15.0];
        let err = [10.0, 3.0, 0.5, 20.0, 6.0, 1.0];
        let mut chosen = [0usize; 2];
        assert!(mixed_quant::solve_mckp_fixed_lambda_impl(&offsets, &bytes, &lat, &err, 150.0, 0.0, None, &mut chosen).is_err());
        let (tb1, _, te1, _, _) = mixed_quant::solve_mckp_fixed_lambda_impl(&offsets, &bytes, &lat, &err, 300.0, 0.0, None, &mut chosen).unwrap();
        assert!(tb1 <= 300.0 + 1e-6);
        assert_eq!(chosen, [0, 1]);
        let (tb2, _, te2, _, _) = mixed_quant::solve_mckp_fixed_lambda_impl(&offsets, &bytes, &lat, &err, 600.0, 0.0, None, &mut chosen).unwrap();
        assert!(tb2 <= 600.0 + 1e-6);
        assert!(te2 < te1);
    }

    #[test]
    fn test_ggml_pack_dequant_roundtrip_all_formats() {
        let rows = 4usize;
        let cols = 256usize;
        let mut w = vec![0.0f32; rows * cols];
        for i in 0..w.len() {
            w[i] = ((i as f32 * 0.37).sin() * 0.8) + ((i as f32 * 0.13).cos() * 0.25);
        }
        let formats = [
            GgmlQtype::Q8_0,
            GgmlQtype::Q4_0,
            GgmlQtype::Mxfp4,
            GgmlQtype::Iq4Nl,
            GgmlQtype::Q4K,
            GgmlQtype::Q5K,
            GgmlQtype::Q6K,
            GgmlQtype::Iq4Xs,
        ];
        for qt in formats {
            let nb = rows * (cols / qt.block_size());
            let mut raw = vec![0u8; nb * qt.type_size()];
            let mut deq_pack = vec![0.0f32; rows * cols];
            let (ae, re) = mixed_quant::ggml_quant_f32_impl(
                qt, &w, None, rows, cols, 2, &[1.0], Some(&mut raw), Some(&mut deq_pack),
            ).unwrap();
            assert!(ae >= 0.0 && re < 0.08, "format {qt:?} rel_err={re}");
            let mut deq_read = vec![0.0f32; rows * cols];
            mixed_quant::ggml_dequant_f32_impl(qt, &raw, rows, cols, &mut deq_read).unwrap();
            for i in 0..w.len() {
                assert!(
                    (deq_pack[i] - deq_read[i]).abs() < 1e-5,
                    "format {qt:?} mismatch at {i}: {} vs {}",
                    deq_pack[i], deq_read[i]
                );
            }
        }
    }

    #[test]
    fn test_cayley_so_d_and_hessian_ldlq_beats_rtn() {
        let d = 16usize;
        let m: Vec<f32> = (0..(d * d)).map(|i| ((i as f32) * 0.73).sin() * 0.6).collect();
        let mut q = vec![0.0f32; d * d];
        let ortho_err = numerics::cayley_orthogonal_f64_impl(&m, d, &mut q).unwrap();
        assert!(ortho_err < 1e-12, "Cayley ortho error {ortho_err}");

        // Correlated Hessian: LDLQ must beat naive RTN in H-weighted quadratic error
        let rows = 8usize;
        let cols = 16usize;
        let w: Vec<f32> = (0..(rows * cols)).map(|i| ((i as f32) * 0.41).sin() * 0.9).collect();
        let mut h = vec![0.0f32; cols * cols];
        for i in 0..cols {
            for j in 0..cols {
                h[i * cols + j] = 0.85f32.powi((i as i32 - j as i32).abs());
            }
        }
        let mut deq_ldlq = vec![0.0f32; rows * cols];
        let err_ldlq = numerics::hessian_ldlq_block_f32_impl(&w, &h, rows, cols, 4, 0.01, &mut deq_ldlq).unwrap();
        // Compare against naive RTN
        let mut err_rtn = 0.0f64;
        for r in 0..rows {
            let src = &w[r * cols..(r + 1) * cols];
            let amax = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-30);
            let sc = amax / 7.0;
            let diff: Vec<f64> = src.iter().map(|&v| (v as f64) - ((v / sc).round_ties_even().clamp(-7.0, 7.0) * sc) as f64).collect();
            for i in 0..cols {
                for j in 0..cols {
                    let hij = h[i * cols + j] as f64 + if i == j { 0.01 } else { 0.0 };
                    err_rtn += diff[i] * hij * diff[j];
                }
            }
        }
        assert!(err_ldlq < err_rtn, "LDLQ ({err_ldlq}) should beat RTN ({err_rtn})");
    }

    #[test]
    fn test_fair_floor_and_spectral_cap_and_wd_cancel() {
        let imp = [10.0f32, 10.0, 0.0, 0.0];
        let mut out = [0.0f32; 4];
        let (mb, ma, ff) = numerics::fair_floor_fisher_f32_impl(&imp, 0.15, 0.05, 2, &mut out);
        assert!(mb < 0.1 && ma >= 0.14 && ff >= 0.5);

        let mut mat = vec![0.0f32; 16 * 16];
        for i in 0..16 {
            mat[i * 16 + i] = 1.0;
            for j in 0..16 {
                mat[i * 16 + j] += 2.0 * (if j % 2 == 0 { 1.0 } else { -1.0 });
            }
        }
        let (sb, sa) = numerics::orthogonal_bulk_spectral_cap_f32_impl(&mut mat, 16, 16, 0.45, 12);
        assert!(sb > 0.80 && sa <= 0.455, "sb={sb}, sa={sa}");

        let p_old = [1.5f32, -2.25, 0.75];
        let mut p = [1.5 * 0.9999 - 0.0002, -2.25 * 0.9999 + 0.0005, 0.75 * 0.9999 - 0.0001];
        numerics::wd_1d_cancel_f32_impl(&mut p, &p_old, 1e-3, 0.1);
        assert!((p[0] - (1.5 - 0.0002)).abs() < 1e-6);
    }
}
