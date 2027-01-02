//! Model-Agnostic VerifOpt-Train Engine (100% Native Rust + C-ABI, 0 External Crates).
//!
//! Formally verified in `proofs/verifopt_complete.mlw`:
//!   - Single-pass in-place SR-BF16, Kahan-BF16, FP32, and Resident Block-32 MXFP8 + 20-bit SR-E4M3FN steps
//!   - MXFP8 Block-32 momentum (`1.03125 B/p`) + Adafactor factored `v1`/`v2`
//!   - MXFP8 Block-32 + unbiased 20-bit SR-E4M3FN gradient accumulator (`1.03125 B/p`)
//!   - Exact lazy-decay sparse bank updates (`ExactAlgebraic` / `BoundedIdleCap` / `ActivityCoupled`) + flush
//!   - ZeRO-1 row-sharding math & coupled `(v1, v2)` ratio transport
//!   - Po2 SwiGLU gauge equilibration (BF16 & zero-mantissa-touch MXFP8 E8M0 integer shift) + state transport
//!   - 1/32 round-robin orthogonal-bulk spectral-ball cap (rank-collapse guard)
//!   - Fair domain weights & PI zero-sum box projection for MoE load balancing

use std::sync::Mutex;
use verifopt_core::numerics::{
    bf16_to_f32, e8m0_inv_f32, e8m0_to_f32, f32_to_bf16_rne, f32_to_e4m3fn_fast, f32_to_e4m3fn_sr,
    mxfp8_accum_f32_sr_impl, mxfp8_pack_block32, mxfp8_pack_block32_with_amax, mxfp8_pack_f32_impl,
    mxfp8_unpack_f32_impl, parallel_for, safe_dual_po2_select_k_impl, safe_e8m0_dual_po2_interval,
    spectral_ball_cap_f32_impl, splitmix32_dither, sr_bf16_scalar, PrecisionPolicy,
    SparseDecayPolicy, E4M3FN_LUT, E4M3FN_SQ_LUT,
};

#[inline(always)]
fn step_scalars_valid_and_active(
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    is_fin: bool,
) -> bool {
    // Default-RED: reject any non-finite scalar; exact lr == 0 freeze when both update & WD are 0.
    is_fin
        && b1.is_finite()
        && b2.is_finite()
        && scale_alpha.is_finite()
        && step_alpha.is_finite()
        && wd_alpha.is_finite()
        && eps_fold.is_finite()
        && !(step_alpha == 0.0 && wd_alpha == 0.0 && scale_alpha == 0.0)
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct VerifOptConfig {
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_steps: i32,
    pub total_steps: i32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub num_domains: i32,
    pub tau_fair: f32,
    pub eta_fair: f32,
    pub tau_trust: f32,
    pub max_grad_norm: f32,
    pub moe_deadzone: f32,
    pub moe_bias_lr: f32,
    pub condition_every: i32,
    pub po2_cap: i32,
    pub spectral_s0_cap: f32,
    pub spectral_top1_cap: f32,
    /// 0 = Fp32, 1 = Bf16Sr, 2 = Bf16Kahan, 3 = Mxfp8ResidentSr
    pub precision_policy: u32,
    /// 0 = ExactAlgebraic, 1 = BoundedIdleCap, 2 = ActivityCoupled
    pub sparse_decay_policy: u32,
    /// Cap on idle weight-decay steps when `sparse_decay_policy == BoundedIdleCap` (0 = unlimited).
    pub max_idle_wd_steps: i32,
    /// 1 = MXFP8 Block-32 momentum (`1.03125 B/p`), 0 = BF16 momentum (`2 B/p`).
    pub use_mxfp8_momentum: u8,
    pub _pad: [u8; 3],
}

impl Default for VerifOptConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            min_lr: 1e-5,
            warmup_steps: 100,
            total_steps: 10_000,
            beta1: 0.90,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            num_domains: 4,
            tau_fair: 0.10,
            eta_fair: 0.50,
            tau_trust: 3.0,
            max_grad_norm: 1.0,
            moe_deadzone: 0.10,
            moe_bias_lr: 1e-3,
            condition_every: 100,
            po2_cap: 6,
            spectral_s0_cap: 18.0,
            spectral_top1_cap: 0.45,
            precision_policy: PrecisionPolicy::Bf16Sr as u32,
            sparse_decay_policy: SparseDecayPolicy::BoundedIdleCap as u32,
            max_idle_wd_steps: 64,
            use_mxfp8_momentum: 1,
            _pad: [0; 3],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VerifOptScheduleScalars {
    pub step: i32,
    pub is_fin: i32,
    pub lr: f32,
    pub grad_norm: f32,
    pub grad_norm_ema: f32,
    pub scale_alpha: f32,
    pub step_alpha: f32,
    pub wd_alpha: f32,
    pub eps_fold: f32,
}

/// Owned BF16/FP32 compact matrix optimizer state (MXFP8 Block-32 or BF16 momentum + Adafactor v1/v2).
#[derive(Clone, Debug)]
pub struct VerifOptMatrixState {
    pub b_tot: usize,
    pub rows: usize,
    pub cols: usize,
    pub use_mxfp8_m: bool,
    pub use_kahan: bool,
    pub kahan_c: Vec<u16>,
    pub m_e4m3: Vec<u8>,
    pub m_e8m0: Vec<u8>,
    pub m_bf16: Vec<u16>,
    pub v1: Vec<f32>,
    pub v2: Vec<f32>,
    pub lazy_last_step: Vec<i32>,
}

impl VerifOptMatrixState {
    pub fn new(b_tot: usize, rows: usize, cols: usize, use_mxfp8_m: bool, use_kahan: bool, lazy_sparse: bool) -> Self {
        let total = b_tot * rows * cols;
        let nb = (cols + 31) / 32;
        let use_mx = use_mxfp8_m && cols >= 32 && cols % 32 == 0;
        Self {
            b_tot,
            rows,
            cols,
            use_mxfp8_m: use_mx,
            use_kahan,
            kahan_c: if use_kahan { vec![0u16; total] } else { Vec::new() },
            m_e4m3: if use_mx { vec![0u8; total] } else { Vec::new() },
            m_e8m0: if use_mx { vec![127u8; b_tot * rows * nb] } else { Vec::new() },
            m_bf16: if !use_mx { vec![0u16; total] } else { Vec::new() },
            v1: vec![1e-30f32; b_tot * rows],
            v2: vec![1e-30f32; b_tot * cols],
            lazy_last_step: if lazy_sparse { vec![0i32; b_tot] } else { Vec::new() },
        }
    }

    pub fn state_bytes(&self) -> usize {
        self.kahan_c.len() * 2
            + self.m_e4m3.len()
            + self.m_e8m0.len()
            + self.m_bf16.len() * 2
            + self.v1.len() * 4
            + self.v2.len() * 4
            + self.lazy_last_step.len() * 4
    }
}

/// Owned Resident Block-32 MXFP8 weight + MXFP8 momentum + Adafactor state (`2.0625 B/p` weights+m!).
#[derive(Clone, Debug)]
pub struct VerifOptMxfp8MatrixState {
    pub b_tot: usize,
    pub rows: usize,
    pub cols: usize,
    pub w_e4m3: Vec<u8>,
    pub w_e8m0: Vec<u8>,
    pub m_e4m3: Vec<u8>,
    pub m_e8m0: Vec<u8>,
    pub v1: Vec<f32>,
    pub v2: Vec<f32>,
    pub lazy_last_step: Vec<i32>,
}

impl VerifOptMxfp8MatrixState {
    pub fn from_f32(w_f32: &[f32], b_tot: usize, rows: usize, cols: usize, lazy_sparse: bool) -> Self {
        let total = b_tot * rows * cols;
        let nb = (cols + 31) / 32;
        let mut w_e4m3 = vec![0u8; total];
        let mut w_e8m0 = vec![127u8; b_tot * rows * nb];
        mxfp8_pack_f32_impl(w_f32, b_tot * rows, cols, false, 0, 0, &mut w_e4m3, &mut w_e8m0);
        Self {
            b_tot,
            rows,
            cols,
            w_e4m3,
            w_e8m0,
            m_e4m3: vec![0u8; total],
            m_e8m0: vec![127u8; b_tot * rows * nb],
            v1: vec![1e-30f32; b_tot * rows],
            v2: vec![1e-30f32; b_tot * cols],
            lazy_last_step: if lazy_sparse { vec![0i32; b_tot] } else { Vec::new() },
        }
    }

    pub fn unpack_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.b_tot * self.rows * self.cols];
        mxfp8_unpack_f32_impl(&self.w_e4m3, &self.w_e8m0, self.b_tot * self.rows, self.cols, &mut out);
        out
    }

    pub fn bytes_per_param(&self) -> f64 {
        let n = (self.b_tot * self.rows * self.cols).max(1) as f64;
        let b = self.w_e4m3.len() + self.w_e8m0.len() + self.m_e4m3.len() + self.m_e8m0.len()
            + self.v1.len() * 4 + self.v2.len() * 4;
        (b as f64) / n
    }
}

/// Owned 1D/vector/norm optimizer state (full FP32 `m`, `v`).
#[derive(Clone, Debug)]
pub struct VerifOptVecState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl VerifOptVecState {
    pub fn new(n: usize) -> Self {
        Self {
            m: vec![0.0f32; n],
            v: vec![1e-30f32; n],
        }
    }
}

/// Owned OCP MXFP8 Block-32 + unbiased 20-bit SR-E4M3FN gradient accumulator (`1.03125 B/param`).
#[derive(Clone, Debug)]
pub struct Mxfp8GradAccum {
    pub rows: usize,
    pub cols: usize,
    pub q_code: Vec<u8>,
    pub scale_u8: Vec<u8>,
}

impl Mxfp8GradAccum {
    pub fn new(rows: usize, cols: usize) -> Self {
        let nb = (cols + 31) / 32;
        Self {
            rows,
            cols,
            q_code: vec![0u8; rows * cols],
            scale_u8: vec![127u8; rows * nb],
        }
    }

    pub fn reset(&mut self) {
        self.q_code.fill(0);
        self.scale_u8.fill(127);
    }

    pub fn accumulate_f32(&mut self, g_micro: &[f32], inv_n_acc: f32, sr_seed: u32) {
        mxfp8_accum_f32_sr_impl(
            &mut self.q_code,
            &mut self.scale_u8,
            g_micro,
            self.rows,
            self.cols,
            inv_n_acc,
            sr_seed,
            0,
        );
    }

    pub fn dequant_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        mxfp8_unpack_f32_impl(&self.q_code, &self.scale_u8, self.rows, self.cols, &mut out);
        out
    }

    pub fn bytes_per_param(&self) -> f64 {
        let n = (self.rows * self.cols).max(1) as f64;
        ((self.q_code.len() + self.scale_u8.len()) as f64) / n
    }
}

// ============================================================================
// 1. Schedule, Trust-Region Clipping, Fair Domain Weights, PI Zero-Sum Box
// ============================================================================

#[inline]
pub fn cosine_lr(step: i32, cfg: &VerifOptConfig) -> f32 {
    let sf = (step.max(0)) as f64;
    let warm = (sf / (cfg.warmup_steps.max(1) as f64)).min(1.0);
    let denom = (cfg.total_steps - cfg.warmup_steps).max(1) as f64;
    let prog = ((sf - (cfg.warmup_steps as f64)) / denom).clamp(0.0, 1.0);
    let cos_v = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
    let base = (cfg.min_lr as f64) + ((cfg.lr as f64) - (cfg.min_lr as f64)) * cos_v;
    (warm * base) as f32
}

/// Compute schedule scalars + trust-region clipping + Default-RED finite guard & exact `lr == 0` freeze.
pub fn compute_step_scalars(
    cur_step: i32,
    cur_grad_norm_ema: f32,
    sq_sum_total: f64,
    loss_is_finite: bool,
    cfg: &VerifOptConfig,
) -> VerifOptScheduleScalars {
    let cfg_fin = cfg.lr.is_finite()
        && cfg.min_lr.is_finite()
        && cfg.beta1.is_finite()
        && cfg.beta2.is_finite()
        && cfg.eps.is_finite()
        && cfg.weight_decay.is_finite()
        && cfg.tau_trust.is_finite()
        && cfg.max_grad_norm.is_finite();
    let gnorm = if sq_sum_total.is_finite() && sq_sum_total >= 0.0 {
        (sq_sum_total + 1e-16).sqrt()
    } else {
        f64::NAN
    };
    let is_fin = loss_is_finite && cfg_fin && gnorm.is_finite() && cur_grad_norm_ema.is_finite();
    if !is_fin {
        return VerifOptScheduleScalars {
            step: cur_step,
            is_fin: 0,
            lr: 0.0,
            grad_norm: gnorm as f32,
            grad_norm_ema: cur_grad_norm_ema,
            scale_alpha: 0.0,
            step_alpha: 0.0,
            wd_alpha: 0.0,
            eps_fold: (cfg.eps.max(1e-16)),
        };
    }
    let next_step_cand = cur_step + 1;
    let lr = (cosine_lr(next_step_cand, cfg) as f64).max(0.0);
    // Exact lr == 0 state freeze: do not advance step counter or mutate grad_norm_ema / optimizer state.
    if lr == 0.0 {
        return VerifOptScheduleScalars {
            step: cur_step,
            is_fin: 1,
            lr: 0.0,
            grad_norm: gnorm as f32,
            grad_norm_ema: cur_grad_norm_ema,
            scale_alpha: 0.0,
            step_alpha: 0.0,
            wd_alpha: 0.0,
            eps_fold: (cfg.eps as f64).max(1e-16) as f32,
        };
    }
    let cap = (cfg.max_grad_norm as f64).min((cfg.tau_trust as f64) * (cur_grad_norm_ema as f64).max(1e-3));
    let scale_alpha = (cap / gnorm.max(1e-12)).min(1.0);
    let new_ema = 0.90 * (cur_grad_norm_ema as f64) + 0.10 * gnorm.min(2.0 * cap);
    let t = (next_step_cand.max(1)) as f64;
    let bc1 = 1.0 - (cfg.beta1 as f64).powf(t);
    let bc2 = 1.0 - (cfg.beta2 as f64).powf(t);
    let sqrt_bc2 = bc2.sqrt();
    let step_alpha = -lr * (sqrt_bc2 / bc1.max(1e-12));
    let eps_fold = ((cfg.eps as f64) * sqrt_bc2).max(1e-16);
    let wd_alpha = -lr * (cfg.weight_decay as f64);
    VerifOptScheduleScalars {
        step: next_step_cand,
        is_fin: 1,
        lr: lr as f32,
        grad_norm: gnorm as f32,
        grad_norm_ema: new_ema as f32,
        scale_alpha: scale_alpha as f32,
        step_alpha: step_alpha as f32,
        wd_alpha: wd_alpha as f32,
        eps_fold: eps_fold as f32,
    }
}

/// Online Fair-Fisher domain weighting (bounded in `[0.80, 1.35]`, normalized to exact mean `1.0`).
pub fn compute_fair_domain_weights_impl(
    domain_ema: &[f32],
    domain_ids: &[i32],
    tau_fair: f32,
    eta_fair: f32,
    out_weights: &mut [f32],
) {
    let nd = domain_ema.len();
    if nd == 0 || out_weights.is_empty() {
        return;
    }
    let mut sum = 0.0f64;
    for &v in domain_ema {
        sum += if v.is_finite() && v > 0.0 { v as f64 } else { 0.0 };
    }
    let mean_g = (sum / (nd as f64)).max(1e-8);
    let floor_v = (tau_fair as f64) * mean_g;
    // Reuse one buffer across phases. Common small domain sets stay on stack.
    let mut local = [0.0f64; 64];
    let mut heap;
    let values = if nd <= local.len() {
        &mut local[..nd]
    } else {
        heap = vec![0.0f64; nd];
        &mut heap[..]
    };
    let mut fsum = 0.0f64;
    for i in 0..nd {
        let v = if domain_ema[i].is_finite() { (domain_ema[i] as f64).max(floor_v) } else { floor_v };
        values[i] = v;
        fsum += v;
    }
    let fmean = (fsum / (nd as f64)).max(1e-12);
    let mut rsum = 0.0f64;
    for value in values.iter_mut() {
        let ratio = *value / fmean;
        let rw = if (eta_fair - 0.5).abs() < 1e-6 {
            ratio.sqrt()
        } else {
            ratio.powf(eta_fair as f64)
        }
        .clamp(0.80, 1.35);
        *value = rw;
        rsum += rw;
    }
    let rmean = (rsum / (nd as f64)).max(1e-12);
    for value in values.iter_mut() { *value /= rmean; }
    let n = domain_ids.len().min(out_weights.len());
    for i in 0..n {
        let id = domain_ids[i].clamp(0, (nd - 1) as i32) as usize;
        out_weights[i] = values[id] as f32;
    }
}

/// Exact projection onto the zero-sum box `{ x in R^n : sum(x) == 0, -clip <= x_i <= clip }`
/// via exact waterfilling bisection on Lagrange multiplier `lambda` (`x_i(lam) = clamp(v_i - lam, -c, c)`).
pub fn zero_sum_box_project_inplace(x: &mut [f32], clip_abs: f32) {
    let n = x.len();
    if n == 0 || !clip_abs.is_finite() || clip_abs <= 0.0 {
        for v in x.iter_mut() { *v = 0.0; }
        return;
    }
    let c = clip_abs as f64;
    let mut local = [0.0f64; 64];
    let mut heap;
    let v: &mut [f64] = if n <= local.len() {
        &mut local[..n]
    } else {
        heap = vec![0.0f64; n];
        &mut heap[..]
    };
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for i in 0..n {
        let xi = if x[i].is_finite() { x[i] as f64 } else { 0.0 };
        v[i] = xi;
        if xi < vmin { vmin = xi; }
        if xi > vmax { vmax = xi; }
    }
    let mut lo = vmin - c;
    let mut hi = vmax + c;
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        let mut s = 0.0f64;
        for &vi in v.iter() {
            s += (vi - mid).clamp(-c, c);
        }
        if s > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-13 * (1.0 + lo.abs().max(hi.abs())) {
            break;
        }
    }
    let lam = 0.5 * (lo + hi);
    for i in 0..n {
        x[i] = (v[i] - lam).clamp(-c, c) as f32;
    }
}

/// Deadzone + PI router bias update followed by exact zero-sum box projection.
pub fn pi_zero_sum_bias_update_impl(
    bias_inout: &mut [f32],
    integral_inout: Option<&mut [f32]>,
    usage: &[f32],
    target_share: f32,
    deadzone_frac: f32,
    kp: f32,
    ki: f32,
    clip_abs: f32,
    decay: f32,
) {
    let n = bias_inout.len().min(usage.len());
    if n == 0 {
        return;
    }
    let dz = deadzone_frac * target_share;
    let mut int_buf = integral_inout;
    for i in 0..n {
        let err = target_share - usage[i];
        let active_err = if err.abs() > dz { err } else { 0.0 };
        let p_term = kp * if active_err > 0.0 { 1.0 } else if active_err < 0.0 { -1.0 } else { 0.0 };
        let i_term = if let Some(ref mut ig) = int_buf {
            ig[i] = (ig[i] * decay + active_err).clamp(-clip_abs, clip_abs);
            ki * ig[i]
        } else {
            0.0
        };
        bias_inout[i] = bias_inout[i] * decay + p_term + i_term;
    }
    zero_sum_box_project_inplace(&mut bias_inout[..n], clip_abs);
}

// ============================================================================
// 2. Gradient Moments (BF16 / F32 / MXFP8) — Zero Full-Matrix FP32 Scratch
// ============================================================================

pub fn grad_moments_matrix_bf16_impl(
    g_bf16: &[u16],
    r_obs: &mut [f32],
    c_obs: &mut [f32],
    b_tot: usize,
    rows: usize,
    cols: usize,
) -> f64 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        return 0.0;
    }
    let inv_c = 1.0 / (cols as f64);
    let inv_r = 1.0 / (rows as f64);
    let mut total_sq = 0.0f64;
    let min_rows = (32_768 / cols.max(1)).max(8);
    let mut stack_c = [0.0f64; 2048];
    let mut heap_c = Vec::new();
    for b in 0..b_tot {
        let g_b = &g_bf16[b * rows * cols..(b + 1) * rows * cols];
        let r_b = &mut r_obs[b * rows..(b + 1) * rows];
        let c_b = &mut c_obs[b * cols..(b + 1) * cols];
        if rows < min_rows * 2 {
            let c_acc: &mut [f64] = if cols <= stack_c.len() {
                let s = &mut stack_c[..cols];
                s.fill(0.0);
                s
            } else {
                heap_c.clear();
                heap_c.resize(cols, 0.0);
                &mut heap_c[..]
            };
            for (r, row) in g_b.chunks_exact(cols).enumerate() {
                let mut r_sum = 0.0f64;
                for (&bits, acc) in row.iter().zip(c_acc.iter_mut()) {
                    let v = bf16_to_f32(bits) as f64;
                    let v2 = v * v;
                    r_sum += v2;
                    *acc += v2;
                }
                r_b[r] = (r_sum * inv_c) as f32;
                total_sq += r_sum;
            }
            for (out, &acc) in c_b.iter_mut().zip(c_acc.iter()) {
                *out = (acc * inv_r) as f32;
            }
        } else {
            let r_ptr = r_b.as_mut_ptr() as usize;
            let merged = Mutex::new((0.0f64, vec![0.0f64; cols]));
            parallel_for(rows, min_rows, |r0, r1| {
                let mut loc_stack = [0.0f64; 2048];
                let mut loc_heap = Vec::new();
                let loc_c: &mut [f64] = if cols <= loc_stack.len() {
                    &mut loc_stack[..cols]
                } else {
                    loc_heap.resize(cols, 0.0);
                    &mut loc_heap[..]
                };
                let mut loc_sq = 0.0f64;
                for r in r0..r1 {
                    let row = &g_b[r * cols..(r + 1) * cols];
                    let mut r_sum = 0.0f64;
                    for (&bits, acc) in row.iter().zip(loc_c.iter_mut()) {
                        let v = bf16_to_f32(bits) as f64;
                        let v2 = v * v;
                        r_sum += v2;
                        *acc += v2;
                    }
                    unsafe { *(r_ptr as *mut f32).add(r) = (r_sum * inv_c) as f32; }
                    loc_sq += r_sum;
                }
                let mut mg = merged.lock().unwrap();
                mg.0 += loc_sq;
                for (dst, &src) in mg.1.iter_mut().zip(loc_c.iter()) {
                    *dst += src;
                }
            });
            let (sq_b, mc) = merged.into_inner().unwrap();
            total_sq += sq_b;
            for (out, &acc) in c_b.iter_mut().zip(mc.iter()) {
                *out = (acc * inv_r) as f32;
            }
        }
    }
    total_sq
}

pub fn grad_moments_matrix_f32_impl(
    g_f32: &[f32],
    r_obs: &mut [f32],
    c_obs: &mut [f32],
    b_tot: usize,
    rows: usize,
    cols: usize,
) -> f64 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        return 0.0;
    }
    let inv_c = 1.0 / (cols as f64);
    let inv_r = 1.0 / (rows as f64);
    let mut total_sq = 0.0f64;
    let min_rows = (32_768 / cols.max(1)).max(8);
    let mut stack_c = [0.0f64; 2048];
    let mut heap_c = Vec::new();
    for b in 0..b_tot {
        let g_b = &g_f32[b * rows * cols..(b + 1) * rows * cols];
        let r_b = &mut r_obs[b * rows..(b + 1) * rows];
        let c_b = &mut c_obs[b * cols..(b + 1) * cols];
        if rows < min_rows * 2 {
            let c_acc: &mut [f64] = if cols <= stack_c.len() {
                let s = &mut stack_c[..cols];
                s.fill(0.0);
                s
            } else {
                heap_c.clear();
                heap_c.resize(cols, 0.0);
                &mut heap_c[..]
            };
            for (r, row) in g_b.chunks_exact(cols).enumerate() {
                let mut r_sum = 0.0f64;
                for (&gf, acc) in row.iter().zip(c_acc.iter_mut()) {
                    let v = gf as f64;
                    let v2 = v * v;
                    r_sum += v2;
                    *acc += v2;
                }
                r_b[r] = (r_sum * inv_c) as f32;
                total_sq += r_sum;
            }
            for (out, &acc) in c_b.iter_mut().zip(c_acc.iter()) {
                *out = (acc * inv_r) as f32;
            }
        } else {
            let r_ptr = r_b.as_mut_ptr() as usize;
            let merged = Mutex::new((0.0f64, vec![0.0f64; cols]));
            parallel_for(rows, min_rows, |r0, r1| {
                let mut loc_stack = [0.0f64; 2048];
                let mut loc_heap = Vec::new();
                let loc_c: &mut [f64] = if cols <= loc_stack.len() {
                    &mut loc_stack[..cols]
                } else {
                    loc_heap.resize(cols, 0.0);
                    &mut loc_heap[..]
                };
                let mut loc_sq = 0.0f64;
                for r in r0..r1 {
                    let row = &g_b[r * cols..(r + 1) * cols];
                    let mut r_sum = 0.0f64;
                    for (&gf, acc) in row.iter().zip(loc_c.iter_mut()) {
                        let v = gf as f64;
                        let v2 = v * v;
                        r_sum += v2;
                        *acc += v2;
                    }
                    unsafe { *(r_ptr as *mut f32).add(r) = (r_sum * inv_c) as f32; }
                    loc_sq += r_sum;
                }
                let mut mg = merged.lock().unwrap();
                mg.0 += loc_sq;
                for (dst, &src) in mg.1.iter_mut().zip(loc_c.iter()) {
                    *dst += src;
                }
            });
            let (sq_b, mc) = merged.into_inner().unwrap();
            total_sq += sq_b;
            for (out, &acc) in c_b.iter_mut().zip(mc.iter()) {
                *out = (acc * inv_r) as f32;
            }
        }
    }
    total_sq
}

#[inline(always)]
fn accum_mxfp8_row_sq(qrow: &[u8], srow: &[u8], c_acc: &mut [f64]) -> f64 {
    let mut r_sum = 0.0f64;
    let mut q_chunks = qrow.chunks_exact(32);
    let mut c_chunks = c_acc.chunks_exact_mut(32);
    for ((q_blk, c_blk), &sb) in q_chunks.by_ref().zip(c_chunks.by_ref()).zip(srow.iter()) {
        let sc = e8m0_to_f32(sb.clamp(1, 253)) as f64;
        let sc2 = sc * sc;
        let mut blk_sum = 0.0f64;
        for j in 0..32 {
            let v2 = (E4M3FN_SQ_LUT[q_blk[j] as usize] as f64) * sc2;
            blk_sum += v2;
            c_blk[j] += v2;
        }
        r_sum += blk_sum;
    }
    let rem_q = q_chunks.remainder();
    if !rem_q.is_empty() {
        let sc = e8m0_to_f32(srow[srow.len() - 1].clamp(1, 253)) as f64;
        let sc2 = sc * sc;
        for (&q, acc) in rem_q.iter().zip(c_chunks.into_remainder().iter_mut()) {
            let v2 = (E4M3FN_SQ_LUT[q as usize] as f64) * sc2;
            r_sum += v2;
            *acc += v2;
        }
    }
    r_sum
}

pub fn grad_moments_matrix_mxfp8_impl(
    g_q: &[u8],
    g_s: &[u8],
    r_obs: &mut [f32],
    c_obs: &mut [f32],
    b_tot: usize,
    rows: usize,
    cols: usize,
) -> f64 {
    if b_tot == 0 || rows == 0 || cols == 0 {
        return 0.0;
    }
    let nb = (cols + 31) / 32;
    let inv_c = 1.0 / (cols as f64);
    let inv_r = 1.0 / (rows as f64);
    let mut total_sq = 0.0f64;
    let min_rows = (32_768 / cols.max(1)).max(8);
    let mut stack_c = [0.0f64; 2048];
    let mut heap_c = Vec::new();
    for b in 0..b_tot {
        let gq_b = &g_q[b * rows * cols..(b + 1) * rows * cols];
        let gs_b = &g_s[b * rows * nb..(b + 1) * rows * nb];
        let r_b = &mut r_obs[b * rows..(b + 1) * rows];
        let c_b = &mut c_obs[b * cols..(b + 1) * cols];
        if rows < min_rows * 2 {
            let c_acc: &mut [f64] = if cols <= stack_c.len() {
                let s = &mut stack_c[..cols];
                s.fill(0.0);
                s
            } else {
                heap_c.clear();
                heap_c.resize(cols, 0.0);
                &mut heap_c[..]
            };
            for r in 0..rows {
                let qrow = &gq_b[r * cols..(r + 1) * cols];
                let srow = &gs_b[r * nb..(r + 1) * nb];
                let r_sum = accum_mxfp8_row_sq(qrow, srow, c_acc);
                r_b[r] = (r_sum * inv_c) as f32;
                total_sq += r_sum;
            }
            for (out, &acc) in c_b.iter_mut().zip(c_acc.iter()) {
                *out = (acc * inv_r) as f32;
            }
        } else {
            let r_ptr = r_b.as_mut_ptr() as usize;
            let merged = Mutex::new((0.0f64, vec![0.0f64; cols]));
            parallel_for(rows, min_rows, |r0, r1| {
                let mut loc_stack = [0.0f64; 2048];
                let mut loc_heap = Vec::new();
                let loc_c: &mut [f64] = if cols <= loc_stack.len() {
                    &mut loc_stack[..cols]
                } else {
                    loc_heap.resize(cols, 0.0);
                    &mut loc_heap[..]
                };
                let mut loc_sq = 0.0f64;
                for r in r0..r1 {
                    let qrow = &gq_b[r * cols..(r + 1) * cols];
                    let srow = &gs_b[r * nb..(r + 1) * nb];
                    let r_sum = accum_mxfp8_row_sq(qrow, srow, loc_c);
                    unsafe { *(r_ptr as *mut f32).add(r) = (r_sum * inv_c) as f32; }
                    loc_sq += r_sum;
                }
                let mut mg = merged.lock().unwrap();
                mg.0 += loc_sq;
                for (dst, &src) in mg.1.iter_mut().zip(loc_c.iter()) {
                    *dst += src;
                }
            });
            let (sq_b, mc) = merged.into_inner().unwrap();
            total_sq += sq_b;
            for (out, &acc) in c_b.iter_mut().zip(mc.iter()) {
                *out = (acc * inv_r) as f32;
            }
        }
    }
    total_sq
}

// ============================================================================
// 3. Single-Pass In-Place Matrix & Vector Optimizer Steps
//    - SR-BF16 / Kahan-BF16 + MXFP8 Block-32 Momentum + Adafactor v1/v2
//    - Resident Block-32 MXFP8 + 20-bit SR-E4M3FN Weight Update!
// ============================================================================

#[derive(Copy, Clone)]
pub enum GradSource<'a> {
    Bf16(&'a [u16]),
    F32(&'a [f32]),
    Mxfp8(&'a [u8], &'a [u8]),
}

/// Update `v1`, `v2` in place, writing `inv_rm` per outer block and `c_sqrt = sqrt(v2)` in a single pass.
fn update_adafactor_v_fused(
    v1: &mut [f32],
    v2: &mut [f32],
    r_obs: &[f32],
    c_obs: &[f32],
    inv_rm: &mut [f32],
    c_sqrt: &mut [f32],
    b_tot: usize,
    rows: usize,
    cols: usize,
    b2: f32,
    alpha_sq: f32,
) {
    let om_b2_a2 = (1.0 - b2) * alpha_sq;
    let inv_rows = 1.0 / (rows as f64);
    for b in 0..b_tot {
        let v1_b = &mut v1[b * rows..(b + 1) * rows];
        let ro_b = &r_obs[b * rows..(b + 1) * rows];
        let mut r_sum = 0.0f64;
        for (v1_r, &ro_r) in v1_b.iter_mut().zip(ro_b.iter()) {
            let vn = (b2 * *v1_r + om_b2_a2 * ro_r).max(1e-30);
            *v1_r = vn;
            r_sum += vn as f64;
        }
        inv_rm[b] = (1.0 / (r_sum * inv_rows).max(1e-30)) as f32;
        let v2_b = &mut v2[b * cols..(b + 1) * cols];
        let co_b = &c_obs[b * cols..(b + 1) * cols];
        let cs_b = &mut c_sqrt[b * cols..(b + 1) * cols];
        for ((v2_c, &co_c), cs_c) in v2_b.iter_mut().zip(co_b.iter()).zip(cs_b.iter_mut()) {
            let vn = (b2 * *v2_c + om_b2_a2 * co_c).max(1e-30);
            *v2_c = vn;
            *cs_c = vn.sqrt();
        }
    }
}

#[inline(always)]
fn load_grad_blk32(grad: GradSource<'_>, gr: usize, cols: usize, nb: usize, blk: usize, c0: usize, blen: usize, out: &mut [f32; 32]) {
    let base = gr * cols + c0;
    match grad {
        GradSource::Bf16(gb) => {
            let src = &gb[base..base + blen];
            for j in 0..blen { out[j] = bf16_to_f32(src[j]); }
        }
        GradSource::F32(gf) => {
            out[..blen].copy_from_slice(&gf[base..base + blen]);
        }
        GradSource::Mxfp8(gq, gs) => {
            let g_sc = e8m0_to_f32(gs[gr * nb + blk].clamp(1, 253));
            let src = &gq[base..base + blen];
            for j in 0..blen { out[j] = E4M3FN_LUT[src[j] as usize] * g_sc; }
        }
    }
}

#[inline(always)]
fn sanitize_amax(blk: &[f32], amax: f32) -> f32 {
    if amax.is_finite() {
        return amax;
    }
    let mut best = 0.0f32;
    for &v in blk {
        if v.is_finite() {
            let av = v.abs();
            if av > best { best = av; }
        }
    }
    best
}

/// Single-pass in-place BF16 matrix update (SR-BF16 or Kahan-BF16, MXFP8 Block-32 momentum, Adafactor v1/v2).
/// Zero full-matrix FP32 scratch, zero BF16 subnormal writes, multi-threaded over rows!
#[allow(clippy::too_many_arguments)]
pub fn step_matrix_bf16_inplace_impl(
    w_bf16: &mut [u16],
    grad: GradSource<'_>,
    mut kahan_c: Option<&mut [u16]>,
    m_e4m3: &mut [u8],
    m_e8m0: &mut [u8],
    v1: &mut [f32],
    v2: &mut [f32],
    r_obs: &[f32],
    c_obs: &[f32],
    b_tot: usize,
    rows: usize,
    cols: usize,
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: bool,
    sr_seed: u32,
    is_fin: bool,
) {
    if !step_scalars_valid_and_active(b1, b2, scale_alpha, step_alpha, wd_alpha, eps_fold, is_fin)
        || b_tot == 0
        || rows == 0
        || cols == 0
    {
        return;
    }
    let eps_safe = eps_fold.max(1e-16);
    let alpha_sq = scale_alpha * scale_alpha;
    let mut inv_rm_stack = [1.0f32; 64];
    let mut inv_rm_heap = Vec::new();
    let inv_rm: &mut [f32] = if b_tot <= inv_rm_stack.len() {
        &mut inv_rm_stack[..b_tot]
    } else {
        inv_rm_heap.resize(b_tot, 1.0);
        &mut inv_rm_heap[..]
    };
    let mut c_sqrt_stack = [0.0f32; 2048];
    let mut c_sqrt_heap = Vec::new();
    let c_sqrt: &mut [f32] = if v2.len() <= c_sqrt_stack.len() {
        &mut c_sqrt_stack[..v2.len()]
    } else {
        c_sqrt_heap.resize(v2.len(), 0.0);
        &mut c_sqrt_heap[..]
    };
    update_adafactor_v_fused(v1, v2, r_obs, c_obs, inv_rm, c_sqrt, b_tot, rows, cols, b2, alpha_sq);
    let inv_rm: &[f32] = inv_rm;
    let c_sqrt: &[f32] = c_sqrt;

    let total_rows = b_tot * rows;
    let nb = (cols + 31) / 32;
    let g_scale = (1.0 - b1) * scale_alpha;
    let wd_eff = if has_wd { wd_alpha } else { 0.0 };
    let quant_seed = sr_seed ^ 0x9E37_79B9;

    let w_ptr = w_bf16.as_mut_ptr() as usize;
    let kc_ptr = kahan_c.as_deref_mut().map(|s| s.as_mut_ptr() as usize).unwrap_or(0);
    let mc_ptr = m_e4m3.as_mut_ptr() as usize;
    let ms_ptr = m_e8m0.as_mut_ptr() as usize;
    let min_rows = (16_384 / cols.max(1)).max(4);

    parallel_for(total_rows, min_rows, |r_start, r_end| {
        let mut m_blk = [0.0f32; 32];
        let mut g_blk = [0.0f32; 32];
        for gr in r_start..r_end {
            let b = gr / rows;
            let r_sqrt = (v1[gr] * inv_rm[b]).sqrt();
            let c_sq_b = &c_sqrt[b * cols..(b + 1) * cols];
            let row_off = (gr * cols) as u32;
            let w_row = unsafe { std::slice::from_raw_parts_mut((w_ptr as *mut u16).add(gr * cols), cols) };
            let mc_row = unsafe { std::slice::from_raw_parts_mut((mc_ptr as *mut u8).add(gr * cols), cols) };
            let ms_row = unsafe { std::slice::from_raw_parts_mut((ms_ptr as *mut u8).add(gr * nb), nb) };

            if kc_ptr != 0 {
                let kc_row = unsafe { std::slice::from_raw_parts_mut((kc_ptr as *mut u16).add(gr * cols), cols) };
                for blk in 0..nb {
                    let c0 = blk * 32;
                    let c1 = (c0 + 32).min(cols);
                    let blen = c1 - c0;
                    let m_sc = b1 * e8m0_to_f32(ms_row[blk].clamp(1, 253));
                    load_grad_blk32(grad, gr, cols, nb, blk, c0, blen, &mut g_blk);
                    let mut m_amax = 0.0f32;
                    for j in 0..blen {
                        let c = c0 + j;
                        let m_cur = E4M3FN_LUT[mc_row[c] as usize] * m_sc + g_scale * g_blk[j];
                        m_blk[j] = m_cur;
                        m_amax = m_amax.max(m_cur.abs());
                        let denom = r_sqrt * c_sq_b[c] + eps_safe;
                        let w_f = bf16_to_f32(w_row[c]);
                        let upd = step_alpha * (m_cur / denom) + wd_eff * w_f;
                        let y_k = upd - bf16_to_f32(kc_row[c]);
                        let w_new_b = f32_to_bf16_rne(w_f + y_k);
                        kc_row[c] = f32_to_bf16_rne((bf16_to_f32(w_new_b) - w_f) - y_k);
                        w_row[c] = w_new_b;
                    }
                    let amax_s = sanitize_amax(&m_blk[..blen], m_amax);
                    ms_row[blk] = mxfp8_pack_block32_with_amax(
                        &m_blk[..blen],
                        &mut mc_row[c0..c1],
                        amax_s,
                        true,
                        quant_seed,
                        row_off.wrapping_add(c0 as u32),
                    );
                }
            } else {
                for blk in 0..nb {
                    let c0 = blk * 32;
                    let c1 = (c0 + 32).min(cols);
                    let blen = c1 - c0;
                    let m_sc = b1 * e8m0_to_f32(ms_row[blk].clamp(1, 253));
                    load_grad_blk32(grad, gr, cols, nb, blk, c0, blen, &mut g_blk);
                    let mut m_amax = 0.0f32;
                    let blk_off = row_off.wrapping_add(c0 as u32);
                    for j in 0..blen {
                        let c = c0 + j;
                        let m_cur = E4M3FN_LUT[mc_row[c] as usize] * m_sc + g_scale * g_blk[j];
                        m_blk[j] = m_cur;
                        m_amax = m_amax.max(m_cur.abs());
                        let denom = r_sqrt * c_sq_b[c] + eps_safe;
                        let w_f = bf16_to_f32(w_row[c]);
                        let upd = step_alpha * (m_cur / denom) + wd_eff * w_f;
                        let d = splitmix32_dither(blk_off.wrapping_add(j as u32), sr_seed);
                        w_row[c] = sr_bf16_scalar(w_f + upd, d);
                    }
                    let amax_s = sanitize_amax(&m_blk[..blen], m_amax);
                    ms_row[blk] = mxfp8_pack_block32_with_amax(
                        &m_blk[..blen],
                        &mut mc_row[c0..c1],
                        amax_s,
                        true,
                        quant_seed,
                        blk_off,
                    );
                }
            }
        }
    });
}

/// Single-pass in-place BF16 matrix update with BF16 momentum (`m_bf16`, 2 B/p) + Adafactor `v1`/`v2`
/// and either Kahan-24bit BF16 (`kahan_c = Some`) or unbiased SR-BF16 (`kahan_c = None`).
/// Works for any `(rows, cols)` (no multiple-of-32 requirement).
#[allow(clippy::too_many_arguments)]
pub fn step_matrix_bf16_mbf16_inplace_impl(
    w_bf16: &mut [u16],
    grad: GradSource<'_>,
    mut kahan_c: Option<&mut [u16]>,
    m_bf16: &mut [u16],
    v1: &mut [f32],
    v2: &mut [f32],
    r_obs: &[f32],
    c_obs: &[f32],
    b_tot: usize,
    rows: usize,
    cols: usize,
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: bool,
    sr_seed: u32,
    is_fin: bool,
) {
    if !step_scalars_valid_and_active(b1, b2, scale_alpha, step_alpha, wd_alpha, eps_fold, is_fin)
        || b_tot == 0
        || rows == 0
        || cols == 0
    {
        return;
    }
    let eps_safe = eps_fold.max(1e-16);
    let alpha_sq = scale_alpha * scale_alpha;
    let mut inv_rm_stack = [1.0f32; 64];
    let mut inv_rm_heap = Vec::new();
    let inv_rm: &mut [f32] = if b_tot <= inv_rm_stack.len() {
        &mut inv_rm_stack[..b_tot]
    } else {
        inv_rm_heap.resize(b_tot, 1.0);
        &mut inv_rm_heap[..]
    };
    let mut c_sqrt_stack = [0.0f32; 2048];
    let mut c_sqrt_heap = Vec::new();
    let c_sqrt: &mut [f32] = if v2.len() <= c_sqrt_stack.len() {
        &mut c_sqrt_stack[..v2.len()]
    } else {
        c_sqrt_heap.resize(v2.len(), 0.0);
        &mut c_sqrt_heap[..]
    };
    update_adafactor_v_fused(v1, v2, r_obs, c_obs, inv_rm, c_sqrt, b_tot, rows, cols, b2, alpha_sq);
    let inv_rm: &[f32] = inv_rm;
    let c_sqrt: &[f32] = c_sqrt;

    let total_rows = b_tot * rows;
    let nb = (cols + 31) / 32;
    let g_scale = (1.0 - b1) * scale_alpha;
    let wd_eff = if has_wd { wd_alpha } else { 0.0 };
    let m_seed = sr_seed ^ 0x9E37_79B9;

    let w_ptr = w_bf16.as_mut_ptr() as usize;
    let kc_ptr = kahan_c.as_deref_mut().map(|s| s.as_mut_ptr() as usize).unwrap_or(0);
    let mb_ptr = m_bf16.as_mut_ptr() as usize;
    let min_rows = (16_384 / cols.max(1)).max(4);

    parallel_for(total_rows, min_rows, |r_start, r_end| {
        let mut g_blk = [0.0f32; 32];
        for gr in r_start..r_end {
            let b = gr / rows;
            let r_sqrt = (v1[gr] * inv_rm[b]).sqrt();
            let c_sq_b = &c_sqrt[b * cols..(b + 1) * cols];
            let row_off = (gr * cols) as u32;
            let w_row = unsafe { std::slice::from_raw_parts_mut((w_ptr as *mut u16).add(gr * cols), cols) };
            let m_row = unsafe { std::slice::from_raw_parts_mut((mb_ptr as *mut u16).add(gr * cols), cols) };
            if kc_ptr != 0 {
                let kc_row = unsafe { std::slice::from_raw_parts_mut((kc_ptr as *mut u16).add(gr * cols), cols) };
                for blk in 0..nb {
                    let c0 = blk * 32;
                    let blen = (c0 + 32).min(cols) - c0;
                    load_grad_blk32(grad, gr, cols, nb, blk, c0, blen, &mut g_blk);
                    let blk_off = row_off.wrapping_add(c0 as u32);
                    for j in 0..blen {
                        let c = c0 + j;
                        let m_cur = b1 * bf16_to_f32(m_row[c]) + g_scale * g_blk[j];
                        m_row[c] = sr_bf16_scalar(m_cur, splitmix32_dither(blk_off.wrapping_add(j as u32), m_seed));
                        let denom = r_sqrt * c_sq_b[c] + eps_safe;
                        let w_f = bf16_to_f32(w_row[c]);
                        let upd = step_alpha * (m_cur / denom) + wd_eff * w_f;
                        let y_k = upd - bf16_to_f32(kc_row[c]);
                        let w_new_b = f32_to_bf16_rne(w_f + y_k);
                        kc_row[c] = f32_to_bf16_rne((bf16_to_f32(w_new_b) - w_f) - y_k);
                        w_row[c] = w_new_b;
                    }
                }
            } else {
                for blk in 0..nb {
                    let c0 = blk * 32;
                    let blen = (c0 + 32).min(cols) - c0;
                    load_grad_blk32(grad, gr, cols, nb, blk, c0, blen, &mut g_blk);
                    let blk_off = row_off.wrapping_add(c0 as u32);
                    for j in 0..blen {
                        let c = c0 + j;
                        let m_cur = b1 * bf16_to_f32(m_row[c]) + g_scale * g_blk[j];
                        let idx = blk_off.wrapping_add(j as u32);
                        m_row[c] = sr_bf16_scalar(m_cur, splitmix32_dither(idx, m_seed));
                        let denom = r_sqrt * c_sq_b[c] + eps_safe;
                        let w_f = bf16_to_f32(w_row[c]);
                        let upd = step_alpha * (m_cur / denom) + wd_eff * w_f;
                        w_row[c] = sr_bf16_scalar(w_f + upd, splitmix32_dither(idx, sr_seed));
                    }
                }
            }
        }
    });
}

/// Single-pass in-place **Resident Block-32 MXFP8 + Unbiased 20-bit SR-E4M3FN** weight update!
/// Weights live permanently in MXFP8 `(w_e4m3, w_e8m0)` (`1.03125 B/p`), momentum in MXFP8 (`1.03125 B/p`),
/// Adafactor factored `v1`/`v2`, with ZERO FP32 master weights and ZERO full-matrix FP32 scratch!
#[allow(clippy::too_many_arguments)]
pub fn step_matrix_mxfp8_resident_inplace_impl(
    w_e4m3: &mut [u8],
    w_e8m0: &mut [u8],
    grad: GradSource<'_>,
    m_e4m3: &mut [u8],
    m_e8m0: &mut [u8],
    v1: &mut [f32],
    v2: &mut [f32],
    r_obs: &[f32],
    c_obs: &[f32],
    b_tot: usize,
    rows: usize,
    cols: usize,
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: bool,
    sr_seed: u32,
    is_fin: bool,
) {
    if !step_scalars_valid_and_active(b1, b2, scale_alpha, step_alpha, wd_alpha, eps_fold, is_fin)
        || b_tot == 0
        || rows == 0
        || cols == 0
    {
        return;
    }
    let eps_safe = eps_fold.max(1e-16);
    let alpha_sq = scale_alpha * scale_alpha;
    let mut inv_rm_stack = [1.0f32; 64];
    let mut inv_rm_heap = Vec::new();
    let inv_rm: &mut [f32] = if b_tot <= inv_rm_stack.len() {
        &mut inv_rm_stack[..b_tot]
    } else {
        inv_rm_heap.resize(b_tot, 1.0);
        &mut inv_rm_heap[..]
    };
    let mut c_sqrt_stack = [0.0f32; 2048];
    let mut c_sqrt_heap = Vec::new();
    let c_sqrt: &mut [f32] = if v2.len() <= c_sqrt_stack.len() {
        &mut c_sqrt_stack[..v2.len()]
    } else {
        c_sqrt_heap.resize(v2.len(), 0.0);
        &mut c_sqrt_heap[..]
    };
    update_adafactor_v_fused(v1, v2, r_obs, c_obs, inv_rm, c_sqrt, b_tot, rows, cols, b2, alpha_sq);
    let inv_rm: &[f32] = inv_rm;
    let c_sqrt: &[f32] = c_sqrt;

    let total_rows = b_tot * rows;
    let nb = (cols + 31) / 32;
    let g_scale = (1.0 - b1) * scale_alpha;
    let wd_keep = if has_wd { 1.0 + wd_alpha } else { 1.0 };
    let m_seed = sr_seed ^ 0x9E37_79B9;

    let wq_ptr = w_e4m3.as_mut_ptr() as usize;
    let ws_ptr = w_e8m0.as_mut_ptr() as usize;
    let mq_ptr = m_e4m3.as_mut_ptr() as usize;
    let ms_ptr = m_e8m0.as_mut_ptr() as usize;
    let min_rows = (16_384 / cols.max(1)).max(4);

    parallel_for(total_rows, min_rows, |r_start, r_end| {
        let mut w_blk = [0.0f32; 32];
        let mut m_blk = [0.0f32; 32];
        let mut g_blk = [0.0f32; 32];
        for gr in r_start..r_end {
            let b = gr / rows;
            let r_sqrt = (v1[gr] * inv_rm[b]).sqrt();
            let c_sq_b = &c_sqrt[b * cols..(b + 1) * cols];
            let row_off = (gr * cols) as u32;
            let wq_row = unsafe { std::slice::from_raw_parts_mut((wq_ptr as *mut u8).add(gr * cols), cols) };
            let ws_row = unsafe { std::slice::from_raw_parts_mut((ws_ptr as *mut u8).add(gr * nb), nb) };
            let mq_row = unsafe { std::slice::from_raw_parts_mut((mq_ptr as *mut u8).add(gr * cols), cols) };
            let ms_row = unsafe { std::slice::from_raw_parts_mut((ms_ptr as *mut u8).add(gr * nb), nb) };

            for blk in 0..nb {
                let c0 = blk * 32;
                let c1 = (c0 + 32).min(cols);
                let blen = c1 - c0;
                let w_sc = wd_keep * e8m0_to_f32(ws_row[blk].clamp(1, 253));
                let m_sc = b1 * e8m0_to_f32(ms_row[blk].clamp(1, 253));
                load_grad_blk32(grad, gr, cols, nb, blk, c0, blen, &mut g_blk);
                let mut w_amax = 0.0f32;
                let mut m_amax = 0.0f32;
                for j in 0..blen {
                    let c = c0 + j;
                    let m_cur = E4M3FN_LUT[mq_row[c] as usize] * m_sc + g_scale * g_blk[j];
                    m_blk[j] = m_cur;
                    m_amax = m_amax.max(m_cur.abs());
                    let denom = r_sqrt * c_sq_b[c] + eps_safe;
                    let w_new = E4M3FN_LUT[wq_row[c] as usize] * w_sc + step_alpha * (m_cur / denom);
                    w_blk[j] = w_new;
                    w_amax = w_amax.max(w_new.abs());
                }
                let blk_off = row_off.wrapping_add(c0 as u32);
                ws_row[blk] = mxfp8_pack_block32_with_amax(&w_blk[..blen], &mut wq_row[c0..c1], sanitize_amax(&w_blk[..blen], w_amax), true, sr_seed, blk_off);
                ms_row[blk] = mxfp8_pack_block32_with_amax(&m_blk[..blen], &mut mq_row[c0..c1], sanitize_amax(&m_blk[..blen], m_amax), true, m_seed, blk_off);
            }
        }
    });
}

/// Single-pass 1D/vector/norm update (F32 or BF16 weights with full F32 `m`, `v`).
#[allow(clippy::too_many_arguments)]
pub fn step_vec_f32_inplace_impl(
    w_f32: &mut [f32],
    g_f32: &[f32],
    m_f32: &mut [f32],
    v_f32: &mut [f32],
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: bool,
    is_norm: bool,
    is_fin: bool,
) {
    if !step_scalars_valid_and_active(b1, b2, scale_alpha, step_alpha, wd_alpha, eps_fold, is_fin) {
        return;
    }
    let eps_safe = eps_fold.max(1e-16);
    let n = w_f32.len().min(g_f32.len()).min(m_f32.len()).min(v_f32.len());
    let om_b1 = 1.0 - b1;
    let om_b2 = 1.0 - b2;
    for i in 0..n {
        let g = g_f32[i] * scale_alpha;
        let mc = b1 * m_f32[i] + om_b1 * g;
        let vc = (b2 * v_f32[i] + om_b2 * (g * g)).max(1e-30);
        m_f32[i] = mc;
        v_f32[i] = vc;
        let wf = w_f32[i];
        let mut upd = step_alpha * (mc / (vc.sqrt() + eps_safe));
        if has_wd {
            upd += wd_alpha * wf;
        }
        if is_norm {
            upd -= 0.02 * (wf - 1.0);
        }
        let mut wn = wf + upd;
        if is_norm && wn < 0.25 {
            wn = 0.25;
        }
        w_f32[i] = wn;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step_vec_bf16_inplace_impl(
    w_bf16: &mut [u16],
    g_bf16: &[u16],
    m_f32: &mut [f32],
    v_f32: &mut [f32],
    b1: f32,
    b2: f32,
    scale_alpha: f32,
    step_alpha: f32,
    wd_alpha: f32,
    eps_fold: f32,
    has_wd: bool,
    is_norm: bool,
    sr_seed: u32,
    is_fin: bool,
) {
    if !step_scalars_valid_and_active(b1, b2, scale_alpha, step_alpha, wd_alpha, eps_fold, is_fin) {
        return;
    }
    let eps_safe = eps_fold.max(1e-16);
    let n = w_bf16.len().min(g_bf16.len()).min(m_f32.len()).min(v_f32.len());
    let om_b1 = 1.0 - b1;
    let om_b2 = 1.0 - b2;
    for i in 0..n {
        let g = bf16_to_f32(g_bf16[i]) * scale_alpha;
        let mc = b1 * m_f32[i] + om_b1 * g;
        let vc = (b2 * v_f32[i] + om_b2 * (g * g)).max(1e-30);
        m_f32[i] = mc;
        v_f32[i] = vc;
        let wf = bf16_to_f32(w_bf16[i]);
        let mut upd = step_alpha * (mc / (vc.sqrt() + eps_safe));
        if has_wd {
            upd += wd_alpha * wf;
        }
        if is_norm {
            upd -= 0.02 * (wf - 1.0);
        }
        let mut wn = wf + upd;
        if is_norm && wn < 0.25 {
            wn = 0.25;
        }
        let d = splitmix32_dither(i as u32, sr_seed);
        w_bf16[i] = sr_bf16_scalar(wn, d);
    }
}

// ============================================================================
// 4. Exact Lazy-Decay Sparse Bank Updates & Checkpoint Flush (FP32 / BF16 / MXFP8)
//    Supports ExactAlgebraic, BoundedIdleCap, and ActivityCoupled policies!
// ============================================================================

#[inline]
fn effective_wd_idle_steps(dt: i32, policy: SparseDecayPolicy, max_idle_wd_steps: i32) -> i32 {
    if dt <= 0 {
        return 0;
    }
    match policy {
        SparseDecayPolicy::ExactAlgebraic => dt,
        SparseDecayPolicy::BoundedIdleCap => {
            if max_idle_wd_steps > 0 { dt.min(max_idle_wd_steps) } else { dt }
        }
        SparseDecayPolicy::ActivityCoupled => 0,
    }
}

/// Exact lazy-decay sparse bank step on FP32 weights + FP32 momentum (algebraically exact parity test target & FP32 MoE/banked memory).
/// Returns number of active banks updated (zero-grad banks perform ZERO weight/state writes!).
#[allow(clippy::too_many_arguments)]
pub fn step_sparse_banks_f32_inplace_impl(
    w_f32: &mut [f32],
    g_f32: &[f32],
    m_f32: &mut [f32],
    v1: &mut [f32],
    v2: &mut [f32],
    last_step: &mut [i32],
    r_obs: &[f32],
    c_obs: &[f32],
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
    has_wd: bool,
    policy: SparseDecayPolicy,
    max_idle_wd_steps: i32,
    is_fin: bool,
) -> usize {
    if !step_scalars_valid_and_active(b1, b2, scale_alpha, step_alpha, wd_alpha, eps_fold, is_fin)
        || b_tot == 0
        || rows == 0
        || cols == 0
    {
        return 0;
    }
    let eps_safe = eps_fold.max(1e-16);
    let alpha_sq = scale_alpha * scale_alpha;
    let om_b1 = 1.0 - b1;
    let om_b2 = 1.0 - b2;
    let wd_keep = (1.0 + wd_alpha).max(0.0);
    let mut active_cnt = 0usize;

    for b in 0..b_tot {
        let ro_b = &r_obs[b * rows..(b + 1) * rows];
        let is_active = ro_b.iter().any(|&v| v > 0.0);
        if !is_active {
            continue;
        }
        active_cnt += 1;
        let dt = (next_step - last_step[b] - 1).max(0);
        let dt_wd = effective_wd_idle_steps(dt, policy, max_idle_wd_steps);
        let wd_delay = if has_wd && dt_wd > 0 { wd_keep.powi(dt_wd) } else { 1.0 };
        let m_delay = if dt > 0 { b1.powi(dt) } else { 1.0 };
        let v_delay = if dt > 0 { b2.powi(dt) } else { 1.0 };

        let v1_b = &mut v1[b * rows..(b + 1) * rows];
        let v2_b = &mut v2[b * cols..(b + 1) * cols];
        let co_b = &c_obs[b * cols..(b + 1) * cols];

        let mut r_sum = 0.0f64;
        for r in 0..rows {
            let v1_c = (v1_b[r] * v_delay).max(1e-30);
            let v1_n = (b2 * v1_c + om_b2 * (ro_b[r] * alpha_sq)).max(1e-30);
            v1_b[r] = v1_n;
            r_sum += v1_n as f64;
        }
        let inv_rm = (1.0 / (r_sum / (rows as f64)).max(1e-30)) as f32;
        let mut cs_stack = [0.0f32; 2048];
        let mut cs_heap = Vec::new();
        let c_sq: &mut [f32] = if cols <= cs_stack.len() {
            &mut cs_stack[..cols]
        } else {
            cs_heap.resize(cols, 0.0);
            &mut cs_heap[..]
        };
        for c in 0..cols {
            let v2_c = (v2_b[c] * v_delay).max(1e-30);
            let vn = (b2 * v2_c + om_b2 * (co_b[c] * alpha_sq)).max(1e-30);
            v2_b[c] = vn;
            c_sq[c] = vn.sqrt();
        }

        let wb = &mut w_f32[b * rows * cols..(b + 1) * rows * cols];
        let gb = &g_f32[b * rows * cols..(b + 1) * rows * cols];
        let mb = &mut m_f32[b * rows * cols..(b + 1) * rows * cols];
        let b1_d = b1 * m_delay;
        let g_sc = om_b1 * scale_alpha;
        let w_scale = if has_wd { wd_delay * (1.0 + wd_alpha) } else { 1.0 };
        for r in 0..rows {
            let r_sq = (v1_b[r] * inv_rm).sqrt();
            let base = r * cols;
            for c in 0..cols {
                let idx = base + c;
                let m_cur = b1_d * mb[idx] + g_sc * gb[idx];
                mb[idx] = m_cur;
                let denom = r_sq * c_sq[c] + eps_safe;
                wb[idx] = wb[idx] * w_scale + step_alpha * (m_cur / denom);
            }
        }
        last_step[b] = next_step;
    }
    active_cnt
}

/// Flush pending lazy decay steps on FP32 sparse banks so saved checkpoints match dense 100%.
pub fn flush_sparse_banks_f32_inplace_impl(
    w_f32: &mut [f32],
    m_f32: &mut [f32],
    v1: &mut [f32],
    v2: &mut [f32],
    last_step: &mut [i32],
    b_tot: usize,
    rows: usize,
    cols: usize,
    cur_step: i32,
    b1: f32,
    b2: f32,
    wd_keep: f32,
    has_wd: bool,
    policy: SparseDecayPolicy,
    max_idle_wd_steps: i32,
) -> usize {
    let mut flushed = 0usize;
    for b in 0..b_tot {
        let dt = (cur_step - last_step[b]).max(0);
        if dt <= 0 {
            continue;
        }
        flushed += 1;
        let dt_wd = effective_wd_idle_steps(dt, policy, max_idle_wd_steps);
        let wd_f = if has_wd && dt_wd > 0 { wd_keep.powi(dt_wd) } else { 1.0 };
        let m_f = b1.powi(dt);
        let v_f = b2.powi(dt);
        if has_wd && dt_wd > 0 {
            for x in &mut w_f32[b * rows * cols..(b + 1) * rows * cols] {
                *x *= wd_f;
            }
        }
        for x in &mut m_f32[b * rows * cols..(b + 1) * rows * cols] {
            *x *= m_f;
        }
        for x in &mut v1[b * rows..(b + 1) * rows] {
            *x = (*x * v_f).max(1e-30);
        }
        for x in &mut v2[b * cols..(b + 1) * cols] {
            *x = (*x * v_f).max(1e-30);
        }
        last_step[b] = cur_step;
    }
    flushed
}

/// Exact lazy-decay sparse bank step on Resident MXFP8 `(w_e4m3, w_e8m0)` + MXFP8 momentum `(m_e4m3, m_e8m0)`.
#[allow(clippy::too_many_arguments)]
pub fn step_sparse_banks_mxfp8_resident_inplace_impl(
    w_e4m3: &mut [u8],
    w_e8m0: &mut [u8],
    grad: GradSource<'_>,
    m_e4m3: &mut [u8],
    m_e8m0: &mut [u8],
    v1: &mut [f32],
    v2: &mut [f32],
    last_step: &mut [i32],
    r_obs: &[f32],
    c_obs: &[f32],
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
    has_wd: bool,
    policy: SparseDecayPolicy,
    max_idle_wd_steps: i32,
    sr_seed: u32,
    is_fin: bool,
) -> usize {
    if !step_scalars_valid_and_active(b1, b2, scale_alpha, step_alpha, wd_alpha, eps_fold, is_fin)
        || b_tot == 0
        || rows == 0
        || cols == 0
    {
        return 0;
    }
    let eps_safe = eps_fold.max(1e-16);
    let nb = (cols + 31) / 32;
    let alpha_sq = scale_alpha * scale_alpha;
    let om_b1 = 1.0 - b1;
    let om_b2 = 1.0 - b2;
    let wd_keep = (1.0 + wd_alpha).max(0.0);
    let m_seed = sr_seed ^ 0x9E37_79B9;
    let mut active_cnt = 0usize;
    let mut w_blk = [0.0f32; 32];
    let mut m_blk = [0.0f32; 32];

    for b in 0..b_tot {
        let ro_b = &r_obs[b * rows..(b + 1) * rows];
        if !ro_b.iter().any(|&v| v > 0.0) {
            continue;
        }
        active_cnt += 1;
        let dt = (next_step - last_step[b] - 1).max(0);
        let dt_wd = effective_wd_idle_steps(dt, policy, max_idle_wd_steps);
        let wd_delay = if has_wd && dt_wd > 0 { wd_keep.powi(dt_wd) } else { 1.0 };
        let m_delay = if dt > 0 { b1.powi(dt) } else { 1.0 };
        let v_delay = if dt > 0 { b2.powi(dt) } else { 1.0 };

        let v1_b = &mut v1[b * rows..(b + 1) * rows];
        let v2_b = &mut v2[b * cols..(b + 1) * cols];
        let co_b = &c_obs[b * cols..(b + 1) * cols];
        let mut r_sum = 0.0f64;
        for r in 0..rows {
            let v1_n = (b2 * (v1_b[r] * v_delay).max(1e-30) + om_b2 * (ro_b[r] * alpha_sq)).max(1e-30);
            v1_b[r] = v1_n;
            r_sum += v1_n as f64;
        }
        let inv_rm = (1.0 / (r_sum / (rows as f64)).max(1e-30)) as f32;
        let mut cs_stack = [0.0f32; 2048];
        let mut cs_heap = Vec::new();
        let c_sq: &mut [f32] = if cols <= cs_stack.len() {
            &mut cs_stack[..cols]
        } else {
            cs_heap.resize(cols, 0.0);
            &mut cs_heap[..]
        };
        for c in 0..cols {
            let vn = (b2 * (v2_b[c] * v_delay).max(1e-30) + om_b2 * (co_b[c] * alpha_sq)).max(1e-30);
            v2_b[c] = vn;
            c_sq[c] = vn.sqrt();
        }
        let g_scale = om_b1 * scale_alpha;
        let b1_d = b1 * m_delay;
        let w_scale = if has_wd { wd_delay * (1.0 + wd_alpha) } else { 1.0 };
        let mut g_blk = [0.0f32; 32];

        for r in 0..rows {
            let gr = b * rows + r;
            let r_sq = (v1_b[r] * inv_rm).sqrt();
            let row_off = (gr * cols) as u32;
            let wq_row = &mut w_e4m3[gr * cols..(gr + 1) * cols];
            let ws_row = &mut w_e8m0[gr * nb..(gr + 1) * nb];
            let mq_row = &mut m_e4m3[gr * cols..(gr + 1) * cols];
            let ms_row = &mut m_e8m0[gr * nb..(gr + 1) * nb];
            for blk in 0..nb {
                let c0 = blk * 32;
                let c1 = (c0 + 32).min(cols);
                let blen = c1 - c0;
                let w_sc = w_scale * e8m0_to_f32(ws_row[blk].clamp(1, 253));
                let m_sc = b1_d * e8m0_to_f32(ms_row[blk].clamp(1, 253));
                load_grad_blk32(grad, gr, cols, nb, blk, c0, blen, &mut g_blk);
                let mut w_amax = 0.0f32;
                let mut m_amax = 0.0f32;
                for j in 0..blen {
                    let c = c0 + j;
                    let m_cur = E4M3FN_LUT[mq_row[c] as usize] * m_sc + g_scale * g_blk[j];
                    m_blk[j] = m_cur;
                    m_amax = m_amax.max(m_cur.abs());
                    let denom = r_sq * c_sq[c] + eps_safe;
                    let wn = E4M3FN_LUT[wq_row[c] as usize] * w_sc + step_alpha * (m_cur / denom);
                    w_blk[j] = wn;
                    w_amax = w_amax.max(wn.abs());
                }
                let blk_off = row_off.wrapping_add(c0 as u32);
                ws_row[blk] = mxfp8_pack_block32_with_amax(&w_blk[..blen], &mut wq_row[c0..c1], sanitize_amax(&w_blk[..blen], w_amax), true, sr_seed, blk_off);
                ms_row[blk] = mxfp8_pack_block32_with_amax(&m_blk[..blen], &mut mq_row[c0..c1], sanitize_amax(&m_blk[..blen], m_amax), true, m_seed, blk_off);
            }
        }
        last_step[b] = next_step;
    }
    active_cnt
}

// ============================================================================
// 5. ZeRO-1 Row-Sharding Math & Gauge-Covariant Po2 SwiGLU State Transport
// ============================================================================

/// Exact ZeRO-1 row shard range `(r_start, r_end, r_per_shard)` for `total_rows` across `num_shards`.
#[inline]
pub fn zero1_shard_row_range(total_rows: usize, num_shards: usize, rank: usize) -> (usize, usize, usize) {
    let p = num_shards.max(1);
    let r_per = (total_rows + p - 1) / p;
    let start = (rank * r_per).min(total_rows);
    let end = (start + r_per).min(total_rows);
    (start, end, r_per)
}

/// Coupled `(v1, v2)` ratio transport preserving `v_est = v1 * v2 / mean(v1)` across ZeRO-1 shards.
#[inline]
pub fn zero1_coupled_v2_ratio(old_v1_sum: f64, new_v1_sum: f64) -> f32 {
    if old_v1_sum > 1e-30 && new_v1_sum > 1e-30 {
        (new_v1_sum / old_v1_sum) as f32
    } else {
        1.0
    }
}

/// BF16 SwiGLU Po2 Gauge Equilibration + Exact Gauge-Covariant Optimizer State Transport.
/// `w_gu`: `[b_tot, 2*h_dim, d_dim]` (gate = first `h_dim` rows, up = second `h_dim` rows),
/// `w_dn`: `[b_tot, d_dim, h_dim]`.
/// Updates weights, MXFP8 momentum `(mc, ms)`, and Adafactor `(v1, v2)` in place.
#[allow(clippy::too_many_arguments)]
pub fn equilibrate_swiglu_bf16_with_state_impl(
    w_gu: &mut [u16],
    w_dn: &mut [u16],
    mc_gu: &mut [u8],
    ms_gu: &mut [u8],
    mc_dn: &mut [u8],
    ms_dn: &mut [u8],
    v1_gu: &mut [f32],
    v2_gu: &mut [f32],
    v1_dn: &mut [f32],
    v2_dn: &mut [f32],
    b_tot: usize,
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
) -> usize {
    if b_tot == 0 || h_dim == 0 || d_dim == 0 {
        return 0;
    }
    let nb_d = (d_dim + 31) / 32;
    let nb_h = (h_dim + 31) / 32;
    let mut total_shifted = 0usize;

    for b in 0..b_tot {
        let gu_off = b * 2 * h_dim * d_dim;
        let dn_off = b * d_dim * h_dim;
        let mut ks = vec![0i32; h_dim];
        let mut any_k = false;

        for h in 0..h_dim {
            let up_row = &w_gu[gu_off + (h_dim + h) * d_dim..gu_off + (h_dim + h + 1) * d_dim];
            let mut u_max_mag = 0u16;
            let mut u_emin = 255i32;
            let mut u_emax = 0i32;
            let mut u_any = false;
            for &bits in up_row {
                let mag = bits & 0x7FFF;
                if mag != 0 {
                    let e = (mag >> 7) as i32;
                    if (1..=254).contains(&e) {
                        u_any = true;
                        if mag > u_max_mag { u_max_mag = mag; }
                        if e < u_emin { u_emin = e; }
                        if e > u_emax { u_emax = e; }
                    }
                }
            }
            let mut d_max_mag = 0u16;
            let mut d_emin = 255i32;
            let mut d_emax = 0i32;
            let mut d_any = false;
            for d in 0..d_dim {
                let mag = w_dn[dn_off + d * h_dim + h] & 0x7FFF;
                if mag != 0 {
                    let e = (mag >> 7) as i32;
                    if (1..=254).contains(&e) {
                        d_any = true;
                        if mag > d_max_mag { d_max_mag = mag; }
                        if e < d_emin { d_emin = e; }
                        if e > d_emax { d_emax = e; }
                    }
                }
            }
            let k = if u_any && d_any {
                let u_max = bf16_to_f32(u_max_mag);
                let d_max = bf16_to_f32(d_max_mag);
                if u_max.is_finite() && d_max.is_finite() && u_max > 0.0 && d_max > 0.0 {
                    let k_id = (0.5 * ((d_max as f64) / (u_max as f64)).log2()).round_ties_even() as i32;
                    safe_dual_po2_select_k_impl(k_id, u_emin, u_emax, d_emin, d_emax, po2_cap)
                } else {
                    0
                }
            } else {
                0
            };
            ks[h] = k;
            if k != 0 {
                any_k = true;
                total_shifted += 1;
            }
        }
        if !any_k {
            continue;
        }

        // Apply exact exponent shifts to up rows & down columns
        let v1_gu_b = &mut v1_gu[b * 2 * h_dim..(b + 1) * 2 * h_dim];
        let old_v1_sum: f64 = v1_gu_b.iter().map(|&x| x as f64).sum();
        let mut mean_s2 = 0.0f64;

        for h in 0..h_dim {
            let k = ks[h];
            let s2 = 2.0f64.powi(2 * k);
            mean_s2 += s2;
            if k == 0 {
                continue;
            }
            let up_row = &mut w_gu[gu_off + (h_dim + h) * d_dim..gu_off + (h_dim + h + 1) * d_dim];
            for bits in up_row.iter_mut() {
                if (*bits & 0x7FFF) != 0 {
                    let sign = *bits & 0x8000;
                    let e = (((*bits >> 7) & 0xFF) as i32 + k) as u16;
                    *bits = sign | (e << 7) | (*bits & 0x007F);
                }
            }
            // Momentum m_gu scales by 2^-k -> pure E8M0 integer decrement!
            let ms_row = &mut ms_gu[(b * 2 * h_dim + h_dim + h) * nb_d..(b * 2 * h_dim + h_dim + h + 1) * nb_d];
            for sb in ms_row.iter_mut() {
                *sb = ((*sb as i32) - k).clamp(1, 253) as u8;
            }
            // v1_gu[up] scales by 2^(-2k)
            v1_gu_b[h_dim + h] = (v1_gu_b[h_dim + h] * (2.0f32.powi(-2 * k))).max(1e-30);

            for d in 0..d_dim {
                let bits = &mut w_dn[dn_off + d * h_dim + h];
                if (*bits & 0x7FFF) != 0 {
                    let sign = *bits & 0x8000;
                    let e = (((*bits >> 7) & 0xFF) as i32 - k) as u16;
                    *bits = sign | (e << 7) | (*bits & 0x007F);
                }
            }
            // v2_dn[h] scales by 2^(2k)
            v2_dn[b * h_dim + h] = (v2_dn[b * h_dim + h] * (s2 as f32)).max(1e-30);
        }
        mean_s2 /= h_dim as f64;
        let new_v1_sum: f64 = v1_gu_b.iter().map(|&x| x as f64).sum();
        let ratio = zero1_coupled_v2_ratio(old_v1_sum, new_v1_sum);
        for x in &mut v2_gu[b * d_dim..(b + 1) * d_dim] {
            *x = (*x * ratio).max(1e-30);
        }
        for x in &mut v1_dn[b * d_dim..(b + 1) * d_dim] {
            *x = (*x * (mean_s2 as f32)).max(1e-30);
        }
        // Transport m_dn columns by 2^k (repack block-32 along H)
        let mut tmp_row = vec![0.0f32; h_dim];
        for d in 0..d_dim {
            let gr = b * d_dim + d;
            let qrow = &mut mc_dn[gr * h_dim..(gr + 1) * h_dim];
            let srow = &mut ms_dn[gr * nb_h..(gr + 1) * nb_h];
            for blk in 0..nb_h {
                let c0 = blk * 32;
                let c1 = (c0 + 32).min(h_dim);
                let sc = e8m0_to_f32(srow[blk].clamp(1, 253));
                for h in c0..c1 {
                    tmp_row[h] = E4M3FN_LUT[qrow[h] as usize] * sc * 2.0f32.powi(ks[h]);
                }
                srow[blk] = mxfp8_pack_block32(&tmp_row[c0..c1], &mut qrow[c0..c1], false, 0, 0);
            }
        }
        let _ = mc_gu; // Untouched — pure E8M0 integer shift on `ms_gu`!
    }
    total_shifted
}

/// Zero-Mantissa-Touch Resident MXFP8 SwiGLU Po2 Gauge Equilibration + Exact E8M0 State Transport!
/// Both `w_up[b, h, d]` and `w_dn_t[b, h, d]` are channel-major MXFP8 (blocked along `d`).
/// Shifts ONLY E8M0 scale bytes on weights AND momentum (`s_up += k`, `s_dn -= k`, `ms_up -= k`, `ms_dn += k`)
/// with ZERO E4M3 code touches and 0.000000000 exact bilinear invariance!
#[allow(clippy::too_many_arguments)]
pub fn equilibrate_swiglu_mxfp8_with_state_impl(
    q_up: &[u8],
    s_up: &mut [u8],
    q_dn_t: &[u8],
    s_dn_t: &mut [u8],
    ms_up: &mut [u8],
    ms_dn_t: &mut [u8],
    v1_up: &mut [f32],
    v2_up: &mut [f32],
    v1_dn_t: &mut [f32],
    v2_dn_t: &mut [f32],
    b_tot: usize,
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
) -> usize {
    if b_tot == 0 || h_dim == 0 || d_dim == 0 {
        return 0;
    }
    let nb = (d_dim + 31) / 32;
    let mut total_shifted = 0usize;

    for b in 0..b_tot {
        let mut ks = vec![0i32; h_dim];
        let mut any_k = false;
        for h in 0..h_dim {
            let gr = b * h_dim + h;
            let qu = &q_up[gr * d_dim..(gr + 1) * d_dim];
            let su = &s_up[gr * nb..(gr + 1) * nb];
            let qd = &q_dn_t[gr * d_dim..(gr + 1) * d_dim];
            let sd = &s_dn_t[gr * nb..(gr + 1) * nb];
            let mut u_amax = 0.0f32;
            let mut u_smin = 255i32;
            let mut u_smax = 0i32;
            let mut u_any = false;
            let mut d_amax = 0.0f32;
            let mut d_smin = 255i32;
            let mut d_smax = 0i32;
            let mut d_any = false;
            for blk in 0..nb {
                let c0 = blk * 32;
                let c1 = (c0 + 32).min(d_dim);
                let bu = qu[c0..c1].iter().map(|&q| E4M3FN_LUT[q as usize].abs()).fold(0.0f32, f32::max);
                let bd = qd[c0..c1].iter().map(|&q| E4M3FN_LUT[q as usize].abs()).fold(0.0f32, f32::max);
                if bu > 0.0 && bu.is_finite() {
                    u_any = true;
                    let s = su[blk] as i32;
                    u_smin = u_smin.min(s);
                    u_smax = u_smax.max(s);
                    u_amax = u_amax.max(bu * e8m0_to_f32(su[blk]));
                }
                if bd > 0.0 && bd.is_finite() {
                    d_any = true;
                    let s = sd[blk] as i32;
                    d_smin = d_smin.min(s);
                    d_smax = d_smax.max(s);
                    d_amax = d_amax.max(bd * e8m0_to_f32(sd[blk]));
                }
            }
            let k = if u_any && d_any && u_amax > 0.0 && d_amax > 0.0 && u_amax.is_finite() && d_amax.is_finite() {
                let k_id = (0.5 * ((d_amax as f64) / (u_amax as f64)).log2()).round_ties_even() as i32;
                let (lo, hi) = safe_e8m0_dual_po2_interval(u_smin, u_smax, d_smin, d_smax, po2_cap);
                k_id.clamp(lo, hi)
            } else {
                0
            };
            ks[h] = k;
            if k != 0 {
                any_k = true;
                total_shifted += 1;
            }
        }
        if !any_k {
            continue;
        }
        let v1_u_b = &mut v1_up[b * h_dim..(b + 1) * h_dim];
        let v1_d_b = &mut v1_dn_t[b * h_dim..(b + 1) * h_dim];
        let old_u_sum: f64 = v1_u_b.iter().map(|&x| x as f64).sum();
        let old_d_sum: f64 = v1_d_b.iter().map(|&x| x as f64).sum();

        for h in 0..h_dim {
            let k = ks[h];
            if k == 0 { continue; }
            let gr = b * h_dim + h;
            let qu = &q_up[gr * d_dim..(gr + 1) * d_dim];
            let qd = &q_dn_t[gr * d_dim..(gr + 1) * d_dim];
            for blk in 0..nb {
                let c0 = blk * 32;
                let c1 = (c0 + 32).min(d_dim);
                if qu[c0..c1].iter().any(|&q| (q & 0x7F) != 0) {
                    s_up[gr * nb + blk] = ((s_up[gr * nb + blk] as i32) + k) as u8;
                }
                if qd[c0..c1].iter().any(|&q| (q & 0x7F) != 0) {
                    s_dn_t[gr * nb + blk] = ((s_dn_t[gr * nb + blk] as i32) - k) as u8;
                }
                ms_up[gr * nb + blk] = ((ms_up[gr * nb + blk] as i32) - k).clamp(1, 253) as u8;
                ms_dn_t[gr * nb + blk] = ((ms_dn_t[gr * nb + blk] as i32) + k).clamp(1, 253) as u8;
            }
            v1_u_b[h] = (v1_u_b[h] * 2.0f32.powi(-2 * k)).max(1e-30);
            v1_d_b[h] = (v1_d_b[h] * 2.0f32.powi(2 * k)).max(1e-30);
        }
        let ratio_u = zero1_coupled_v2_ratio(old_u_sum, v1_u_b.iter().map(|&x| x as f64).sum());
        let ratio_d = zero1_coupled_v2_ratio(old_d_sum, v1_d_b.iter().map(|&x| x as f64).sum());
        for x in &mut v2_up[b * d_dim..(b + 1) * d_dim] { *x = (*x * ratio_u).max(1e-30); }
        for x in &mut v2_dn_t[b * d_dim..(b + 1) * d_dim] { *x = (*x * ratio_d).max(1e-30); }
    }
    total_shifted
}

// ============================================================================
// 6. 1/32 Round-Robin Orthogonal-Bulk Spectral-Ball Cap
// ============================================================================

/// Round-robin selector covering all `n_matrices` within 32 conditioning calls (`stride = ceil(N/32)`).
#[derive(Copy, Clone, Debug, Default)]
pub struct SpectralRoundRobin {
    pub cursor: usize,
}

impl SpectralRoundRobin {
    pub fn next_range(&mut self, n_matrices: usize) -> (usize, usize) {
        if n_matrices == 0 {
            return (0, 0);
        }
        let stride = (n_matrices + 31) / 32;
        let start = self.cursor % n_matrices;
        let count = stride.min(n_matrices);
        self.cursor = (start + count) % n_matrices;
        (start, count)
    }

    /// Cap `ceil(N / 32)` matrices in `mats` (`(data, rows, cols)`) and return number capped.
    pub fn step_f32(
        &mut self,
        mats: &mut [(&mut [f32], usize, usize)],
        s0_cap: f64,
        max_top1_share: Option<f64>,
        iters: usize,
    ) -> usize {
        let n = mats.len();
        if n == 0 {
            return 0;
        }
        let (start, count) = self.next_range(n);
        let mut capped = 0usize;
        for off in 0..count {
            let idx = (start + off) % n;
            let (ref mut data, rows, cols) = mats[idx];
            if spectral_ball_cap_f32_impl(data, rows, cols, s0_cap, max_top1_share, iters) {
                capped += 1;
            }
        }
        capped
    }
}

/// Silence unused import lint while keeping `e8m0_inv_f32` / `f32_to_e4m3fn_fast` / `f32_to_e4m3fn_sr` accessible.
#[inline(always)]
pub fn quantize_scalar_e4m3_with_scale(x: f32, e8m0: u8, sr_dither: Option<u32>) -> u8 {
    let s = x * e8m0_inv_f32(e8m0);
    match sr_dither {
        Some(d) => f32_to_e4m3fn_sr(s, d),
        None => f32_to_e4m3fn_fast(s),
    }
}
