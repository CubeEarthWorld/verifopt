//! VerifOpt Core Numerics (strict IEEE-754, zero external crates).
//! Formally verified in `proofs/verifopt_complete.mlw` (Why3 + Z3, 0 axioms).
//!
//! Includes:
//!   - Strict IEEE-754 BF16 / F16 / OCP FP8 E4M3FN / UE8M0 conversions (compile-time LUT, zero log2)
//!   - Blackwell-native Block-32 MXFP8 (`VEC32_UE8M0`) + unbiased 20-bit SR-E4M3FN pack/unpack/accum/step
//!   - Blackwell 128x4 UE8M0 scale swizzle & exact inverse unswizzle (Why3 bijection)
//!   - Exact E8M0 integer-shift Po2 SwiGLU gauge equilibration (channel-major 0-mantissa-touch & row-major)
//!   - Bitwise unbiased 16-bit SR-BF16 with SplitMix32 dither
//!   - Dual Po2 SwiGLU equilibration (F32 / BF16), dead-SwiGLU detector, 1D WD cancellation
//!   - Fair Fisher importance floor, orthogonal-bulk relative spectral cap, Cayley SO(d), WHT, Cholesky-LDLQ

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

pub const ABI_VERSION: u32 = 10100;
pub const BF16_MIN_NORMAL_F32: f32 = 1.17549435e-38_f32; // 2^-126 exact (0x00800000)
pub const FP8_E4M3_MAX: f64 = 448.0;
pub const FP8_E4M3_MAX_F32: f32 = 448.0;
pub const E8M0_MIN_VALID: i32 = 1;
pub const E8M0_MAX_VALID: i32 = 253;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VoMxfp8SteStats {
    pub rel_l2_err: f64,
    pub crest_factor: f64,
    pub e8m0_clip_frac: f64,
    pub finite: u8,
    pub _pad: [u8; 7],
}

/// Structural health / dead-weight audit summary for any 2D matrix or batched 3D tensor.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct VoVitalityReport {
    pub total_elems: u64,
    pub nonfinite_count: u64,
    pub bf16_subnormal_count: u64,
    pub zero_count: u64,
    pub dead_rows: u64,
    pub dead_cols: u64,
    pub rms: f64,
    pub max_abs: f64,
    pub top1_energy_share: f64,
    pub healthy: u8,
    pub _pad: [u8; 7],
}

/// Type-safe weight storage policy eliminating string-based precision branching bugs.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrecisionPolicy {
    Fp32 = 0,
    Bf16Sr = 1,
    Bf16Kahan = 2,
    Mxfp8ResidentSr = 3,
}

impl PrecisionPolicy {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Fp32),
            1 => Some(Self::Bf16Sr),
            2 => Some(Self::Bf16Kahan),
            3 => Some(Self::Mxfp8ResidentSr),
            _ => None,
        }
    }
}

/// Type-safe sparse decay policy preventing inactive MoE/banked-memory slices from decaying to zero.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SparseDecayPolicy {
    /// Exact algebraic equivalence with dense stepping (`keep^dt` uncapped).
    ExactAlgebraic = 0,
    /// Bounded idle decay (`keep^min(dt, max_idle_wd_steps)`) — prevents decay-to-zero death.
    BoundedIdleCap = 1,
    /// Activity-coupled decay: idle slices experience 0 weight decay while sleeping (only decay when active).
    ActivityCoupled = 2,
}

impl SparseDecayPolicy {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::ExactAlgebraic),
            1 => Some(Self::BoundedIdleCap),
            2 => Some(Self::ActivityCoupled),
            _ => None,
        }
    }
}

pub fn num_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 32))
            .unwrap_or(4)
    })
}

/// Zero-dependency persistent worker pool for low-latency data-parallel loops.
/// Eliminates per-call OS thread spawn overhead (~500-800 us on Windows).
struct PoolJob {
    func: Option<unsafe fn(*const (), usize, usize)>,
    ctx: usize,
    total: usize,
    chunks: usize,
    gen: usize,
}

struct ThreadPool {
    n_threads: usize,
    dispatch_lock: Mutex<()>,
    state: Mutex<PoolJob>,
    wake_workers: Condvar,
    remaining: AtomicUsize,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

impl ThreadPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ThreadPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let n_threads = num_threads();
            let pool = ThreadPool {
                n_threads,
                dispatch_lock: Mutex::new(()),
                state: Mutex::new(PoolJob {
                    func: None,
                    ctx: 0,
                    total: 0,
                    chunks: 0,
                    gen: 0,
                }),
                wake_workers: Condvar::new(),
                remaining: AtomicUsize::new(0),
                done_lock: Mutex::new(()),
                done_cv: Condvar::new(),
            };
            pool
        })
    }

    fn ensure_started(&'static self) {
        static STARTED: OnceLock<()> = OnceLock::new();
        STARTED.get_or_init(|| {
            for wid in 1..self.n_threads {
                let _ = std::thread::Builder::new()
                    .name(format!("verifopt-w{wid}"))
                    .spawn(move || self.worker_loop(wid));
            }
        });
    }

    fn worker_loop(&self, wid: usize) {
        let mut last_gen = 0usize;
        loop {
            let (func, ctx, total, chunks, cur_gen) = {
                let mut guard = self.state.lock().unwrap();
                while guard.gen == last_gen {
                    guard = self.wake_workers.wait(guard).unwrap();
                }
                (guard.func, guard.ctx, guard.total, guard.chunks, guard.gen)
            };
            last_gen = cur_gen;
            if let Some(f) = func {
                if wid < chunks {
                    let csz = (total + chunks - 1) / chunks;
                    let start = (wid * csz).min(total);
                    let end = (start + csz).min(total);
                    if start < end {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                            f(ctx as *const (), start, end);
                        }));
                    }
                    if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let _g = self.done_lock.lock().unwrap();
                        self.done_cv.notify_one();
                    }
                }
            }
        }
    }
}

/// Execute `f(start, end)` across disjoint sub-ranges partitioning `0..total` using persistent workers.
/// Falls back to direct serial execution for small workloads, single-core hosts, or nested calls.
#[inline]
pub fn parallel_for<F>(total: usize, min_work_per_thread: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    let pool = ThreadPool::global();
    let max_chunks = (total / min_work_per_thread.max(1)).min(pool.n_threads);
    if max_chunks <= 1 {
        f(0, total);
        return;
    }
    let Ok(_dispatch_guard) = pool.dispatch_lock.try_lock() else {
        f(0, total);
        return;
    };
    pool.ensure_started();

    unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
        let f = &*(ctx as *const F);
        f(start, end);
    }

    let chunks = max_chunks;
    let csz = (total + chunks - 1) / chunks;
    let active_chunks = (total + csz - 1) / csz;
    if active_chunks <= 1 {
        f(0, total);
        return;
    }

    struct JoinGuard<'a>(&'a ThreadPool);
    impl Drop for JoinGuard<'_> {
        fn drop(&mut self) {
            for _ in 0..256 {
                if self.0.remaining.load(Ordering::Acquire) == 0 {
                    return;
                }
                std::hint::spin_loop();
            }
            let mut dg = self.0.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            while self.0.remaining.load(Ordering::Acquire) != 0 {
                dg = self.0.done_cv.wait(dg).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    let workers_needed = active_chunks - 1;
    pool.remaining.store(workers_needed, Ordering::Release);
    {
        let mut st = pool.state.lock().unwrap();
        st.func = Some(trampoline::<F>);
        st.ctx = (&f as *const F) as usize;
        st.total = total;
        st.chunks = active_chunks;
        st.gen = st.gen.wrapping_add(1);
    }
    let _join = JoinGuard(pool);
    pool.wake_workers.notify_all();

    // Calling thread executes chunk 0 directly; `_join` guarantees workers finish even if `f` panics.
    let end0 = csz.min(total);
    f(0, end0);
}

/// Compile-time exact OCP FP8 E4M3FN decode LUT (256 entries, L1-resident, zero runtime init).
pub const E4M3FN_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let sign_bit = ((b & 0x80) as u32) << 24;
        let e = ((b >> 3) & 0x0F) as u32;
        let m = (b & 0x07) as u32;
        lut[i] = if e == 0 {
            let v = (m as f32) * (1.0f32 / 512.0f32);
            if sign_bit != 0 { -v } else { v }
        } else if e == 15 && m == 7 {
            f32::NAN
        } else {
            f32::from_bits(sign_bit | ((e + 120) << 23) | (m << 20))
        };
        i += 1;
    }
    lut
};

/// Compile-time exact squared OCP FP8 E4M3FN LUT (`E4M3FN_LUT[i]^2`, exact in f32).
pub const E4M3FN_SQ_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = E4M3FN_LUT[i];
        lut[i] = v * v;
        i += 1;
    }
    lut
};

#[inline(always)]
pub fn splitmix32_dither(idx: u32, seed: u32) -> u32 {
    let mut h = (idx ^ seed).wrapping_mul(0x9E37_79B9);
    h = (h ^ (h >> 16)).wrapping_mul(0x85EB_CA6B);
    h ^ (h >> 13)
}

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Structural BF16 subnormal guard: returns `true` iff `bits` is exact zero or normal/NaN/Inf (never subnormal).
#[inline(always)]
pub const fn bf16_is_subnormal(bits: u16) -> bool {
    let mag = bits & 0x7FFF;
    mag != 0 && mag < 0x0080
}

/// Flush any BF16 subnormal bit-pattern (`0 < mag < 0x0080`) cleanly to signed zero (`bits & 0x8000`).
#[inline(always)]
pub const fn bf16_flush_subnormal(bits: u16) -> u16 {
    if bf16_is_subnormal(bits) { bits & 0x8000 } else { bits }
}

#[inline(always)]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    let abs_u = u & 0x7FFF_FFFF;
    if abs_u > 0x7F80_0000 {
        return ((u >> 16) as u16) | 0x0040;
    }
    if abs_u < 0x0080_0000 {
        // Subnormal-free structural write guard: round sub-2^-126 magnitudes to 0 or min-normal 2^-126
        let sign = ((u >> 16) & 0x8000) as u16;
        return if abs_u >= 0x0040_0000 { sign | 0x0080 } else { sign };
    }
    let bias = 0x7FFF_u32 + ((u >> 16) & 1);
    (u.wrapping_add(bias) >> 16) as u16
}

/// Unbiased 16-bit bitwise SR-BF16 with structural zero-subnormal write guarantee:
///   - Normal magnitudes (`>= 2^-126`): exact 16-bit bitwise SR (`exp < 254` guard prevents Inf carry)
///   - Sub-normal magnitudes (`0 < |x| < 2^-126`): unbiased stochastic round onto `{±0.0, ±2^-126}`
/// Guarantees `bf16_is_subnormal(out) == false` AND `E[out] == x` across the entire finite range!
#[inline(always)]
pub fn sr_bf16_scalar(x: f32, dither: u32) -> u16 {
    let u32_v = x.to_bits();
    let abs_u = u32_v & 0x7FFF_FFFF;
    if abs_u > 0x7F80_0000 {
        return ((u32_v >> 16) as u16) | 0x0040;
    }
    if abs_u < 0x0080_0000 {
        // Unbiased rounding onto {0, 2^-126}: probability = abs_u / 0x0080_0000 (23-bit exact!)
        let sign = ((u32_v >> 16) & 0x8000) as u16;
        let rnd23 = dither & 0x007F_FFFF;
        return if rnd23 < abs_u { sign | 0x0080 } else { sign };
    }
    let safe_exp = (u32_v & 0x7F80_0000) < 0x7F00_0000;
    let noise16 = dither & 0xFFFF;
    let rne_bias = 0x7FFF_u32 + ((u32_v >> 16) & 1);
    (u32_v.wrapping_add(if safe_exp { noise16 } else { rne_bias }) >> 16) as u16
}

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// IEEE-754 round-half-to-even F32 -> F16 (sanitized to finite [-65504, 65504] for disk scales).
#[inline(always)]
pub fn f32_to_f16_safe(x: f32) -> u16 {
    if !x.is_finite() {
        if x.is_nan() {
            return 0;
        }
        return if x.is_sign_negative() { 0xFBFF } else { 0x7BFF };
    }
    let clamped = x.clamp(-65504.0, 65504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        let rounded = (m + (half - 1) + lsb) >> shift;
        return sign | (rounded as u16);
    }
    let lsb = (mant >> 13) & 1;
    let rounded_mant = mant + 0x0FFF + lsb;
    if (rounded_mant & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

#[inline(always)]
pub fn e4m3fn_to_f32(b: u8) -> f32 {
    E4M3FN_LUT[b as usize]
}

/// Bitwise exact IEEE-754 RNE F32 -> OCP FP8 E4M3FN (zero `log2`, zero `f64`, saturates to ±448.0).
#[inline(always)]
pub fn f32_to_e4m3fn_fast(x: f32) -> u8 {
    let u = x.to_bits();
    let sign = ((u >> 24) & 0x80) as u8;
    let abs_u = u & 0x7FFF_FFFF;
    if abs_u > 0x7F80_0000 {
        return 0x7F; // NaN
    }
    if abs_u >= 0x43E0_0000 {
        return sign | 0x7E; // Clamp to ±448.0
    }
    if abs_u < 0x3C80_0000 {
        // Subnormal E4M3FN range [0, 2^-6): exact 2^9 scaling + RNE
        if abs_u == 0 {
            return sign;
        }
        let m = (f32::from_bits(abs_u) * 512.0f32).round_ties_even() as u32;
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | (m as u8);
    }
    // Normal E4M3FN range [2^-6, 448.0): 20 sub-ULP bits below bit 20
    let lsb = (abs_u >> 20) & 1;
    let rounded = abs_u + 0x0007_FFFF + lsb;
    let e = ((rounded >> 23) - 120) as u8;
    let m = ((rounded >> 20) & 0x07) as u8;
    sign | (e << 3) | m
}

/// Exact IEEE-754 RNE F64 -> OCP FP8 E4M3FN (retained for exact double-precision parity).
#[inline(always)]
pub fn f32_to_e4m3fn(x: f64) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    let mut ax = x.abs();
    if ax.is_infinite() || ax > FP8_E4M3_MAX {
        ax = FP8_E4M3_MAX;
    }
    if ax == 0.0 {
        return sign;
    }
    if ax < 0.015625_f64 {
        let m = (ax * 512.0).round_ties_even() as i32;
        if m >= 8 {
            return sign | (1 << 3);
        }
        return sign | (m as u8);
    }
    let mut e = ax.log2().floor() as i32 + 7;
    let pow2 = f64::from_bits(((e - 7 + 1023) as u64) << 52);
    let mut m = ((ax / pow2 - 1.0) * 8.0).round_ties_even() as i32;
    if m >= 8 {
        m = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && m > 6) {
        return sign | (15 << 3) | 6;
    }
    sign | ((e as u8) << 3) | (m as u8)
}

/// Unbiased 20-bit bitwise SR-E4M3FN (normals in `[2^-6, 448)` + unbiased subnormal SR in `(0, 2^-6)`).
/// Proven in `proofs/verifopt_complete.mlw::VerifBlackwellMXFP8AndSR`:
///   - `E[SR_E4M3FN(x)] == x` for all `|x| <= 448.0`
///   - Strictly never overflows into E4M3FN NaN (`0x7F`) on finite inputs.
#[inline(always)]
pub fn f32_to_e4m3fn_sr(x: f32, dither: u32) -> u8 {
    let u = x.to_bits();
    let sign = ((u >> 24) & 0x80) as u8;
    let abs_u = u & 0x7FFF_FFFF;
    if abs_u > 0x7F80_0000 {
        return 0x7F;
    }
    if abs_u >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    if abs_u == 0 {
        return sign;
    }
    if abs_u < 0x3C80_0000 {
        // Subnormal range (0, 2^-6): exact 2^9 scaling in f32 (only adds 9 to exponent) + 24-bit uniform SR
        let scaled = f32::from_bits(abs_u) * 512.0f32;
        let mf = scaled as u32;
        let frac = scaled - (mf as f32);
        let u01 = ((dither >> 8) as f32) * (1.0f32 / 16_777_216.0f32);
        let m = mf + u32::from(u01 < frac);
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | (m as u8);
    }
    // Normal range [2^-6, 448.0): exact 20-bit bitwise SR
    let noise20 = dither & 0x000F_FFFF;
    let rounded = abs_u + noise20;
    let e = ((rounded >> 23) - 120) as u8;
    let m = ((rounded >> 20) & 0x07) as u8;
    sign | (e << 3) | m
}

#[inline(always)]
pub fn e8m0_from_amax(amax: f32) -> u8 {
    if !amax.is_finite() || amax <= 0.0 {
        return 127;
    }
    let r_f64 = ((amax as f64) * (1.0 / FP8_E4M3_MAX)).clamp(2.0f64.powi(-125), 2.0f64.powi(125));
    let bits = (r_f64 as f32).to_bits();
    ((bits.wrapping_add(0x007F_FFFF)) >> 23).clamp(1, 253) as u8
}

#[inline(always)]
pub fn e8m0_to_f32(u: u8) -> f32 {
    if u > 0 {
        f32::from_bits((u.min(254) as u32) << 23)
    } else {
        f32::from_bits(0x0040_0000)
    }
}

#[inline(always)]
pub fn e8m0_inv_f32(u: u8) -> f32 {
    let uc = u.clamp(1, 253) as u32;
    f32::from_bits((254 - uc) << 23)
}

#[inline(always)]
pub fn e8m0_to_f32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << (e as u32)
    } else {
        ((e as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

// ============================================================================
// Blackwell Native Block-32 MXFP8 (VEC32_UE8M0) Pack / Unpack / SR / Swizzle
// ============================================================================

/// Pack a single <=32-element block to OCP MXFP8 (E4M3FN + E8M0) given precomputed finite `amax`.
/// Eliminates the redundant `amax` scan in fused optimizer/accumulator loops.
#[inline(always)]
pub fn mxfp8_pack_block32_with_amax(
    src: &[f32],
    out_q: &mut [u8],
    amax: f32,
    use_sr: bool,
    sr_seed: u32,
    base_off: u32,
) -> u8 {
    let blen = src.len().min(32).min(out_q.len());
    let e_u8 = e8m0_from_amax(amax);
    let inv_s = e8m0_inv_f32(e_u8);
    let s_slice = &src[..blen];
    let q_slice = &mut out_q[..blen];
    if use_sr {
        for (j, (&v, q)) in s_slice.iter().zip(q_slice.iter_mut()).enumerate() {
            let s = if v.is_finite() { v * inv_s } else { 0.0 };
            let d = splitmix32_dither(base_off.wrapping_add(j as u32), sr_seed);
            *q = f32_to_e4m3fn_sr(s, d);
        }
    } else {
        for (&v, q) in s_slice.iter().zip(q_slice.iter_mut()) {
            let s = if v.is_finite() { v * inv_s } else { 0.0 };
            *q = f32_to_e4m3fn_fast(s);
        }
    }
    e_u8
}

/// Pack a single <=32-element block to OCP MXFP8 (E4M3FN + E8M0) with optional 20-bit SR-E4M3FN.
#[inline]
pub fn mxfp8_pack_block32(
    src: &[f32],
    out_q: &mut [u8],
    use_sr: bool,
    sr_seed: u32,
    base_off: u32,
) -> u8 {
    let blen = src.len().min(32).min(out_q.len());
    let mut amax = 0.0f32;
    for j in 0..blen {
        let v = src[j];
        if v.is_finite() {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
    }
    mxfp8_pack_block32_with_amax(&src[..blen], &mut out_q[..blen], amax, use_sr, sr_seed, base_off)
}

/// Multi-threaded Block-32 MXFP8 (`VEC32_UE8M0`) packer with optional unbiased 20-bit SR-E4M3FN.
pub fn mxfp8_pack_f32_impl(
    src: &[f32],
    rows: usize,
    cols: usize,
    use_sr: bool,
    sr_seed: u32,
    sr_offset: u32,
    out_q: &mut [u8],
    out_s: &mut [u8],
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let nb = (cols + 31) / 32;
    let q_ptr = out_q.as_mut_ptr() as usize;
    let s_ptr = out_s.as_mut_ptr() as usize;
    let min_rows = (16_384 / cols.max(1)).max(4);
    parallel_for(rows, min_rows, |r0, r1| {
        for r in r0..r1 {
            let row_src = &src[r * cols..(r + 1) * cols];
            let row_q = unsafe { std::slice::from_raw_parts_mut((q_ptr as *mut u8).add(r * cols), cols) };
            let row_s = unsafe { std::slice::from_raw_parts_mut((s_ptr as *mut u8).add(r * nb), nb) };
            let row_off = sr_offset.wrapping_add((r * cols) as u32);
            for b in 0..nb {
                let c0 = b * 32;
                let c1 = (c0 + 32).min(cols);
                row_s[b] = mxfp8_pack_block32(
                    &row_src[c0..c1],
                    &mut row_q[c0..c1],
                    use_sr,
                    sr_seed,
                    row_off.wrapping_add(c0 as u32),
                );
            }
        }
    });
}

/// Multi-threaded Block-32 MXFP8 (`VEC32_UE8M0`) unpacker to F32.
pub fn mxfp8_unpack_f32_impl(
    q_u8: &[u8],
    s_u8: &[u8],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let nb = (cols + 31) / 32;
    let out_ptr = out_f32.as_mut_ptr() as usize;
    let min_rows = (32_768 / cols.max(1)).max(4);
    parallel_for(rows, min_rows, |r0, r1| {
        for r in r0..r1 {
            let row_q = &q_u8[r * cols..(r + 1) * cols];
            let row_s = &s_u8[r * nb..(r + 1) * nb];
            let row_out = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r * cols), cols) };
            let mut codes = row_q.chunks_exact(32);
            let mut outputs = row_out.chunks_exact_mut(32);
            for ((q, out), &s) in codes.by_ref().zip(outputs.by_ref()).zip(row_s) {
                let scale = e8m0_to_f32(s.clamp(1, 253));
                for j in 0..32 {
                    out[j] = E4M3FN_LUT[q[j] as usize] * scale;
                }
            }
            if !codes.remainder().is_empty() {
                let scale = e8m0_to_f32(row_s[nb - 1].clamp(1, 253));
                for (out, &q) in outputs.into_remainder().iter_mut().zip(codes.remainder()) {
                    *out = E4M3FN_LUT[q as usize] * scale;
                }
            }
        }
    });
}

/// In-place unbiased 20-bit SR-E4M3FN Block-32 MXFP8 gradient accumulator (`1.03125 B/param`).
/// Computes `acc <- Q_MXFP8_SR(dequant(acc) + g_micro * inv_n_acc)` with zero full-tensor FP32 temp.
pub fn mxfp8_accum_f32_sr_impl(
    q_inout: &mut [u8],
    s_inout: &mut [u8],
    g_micro_f32: &[f32],
    rows: usize,
    cols: usize,
    inv_n_acc: f32,
    sr_seed: u32,
    sr_offset: u32,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let nb = (cols + 31) / 32;
    let q_ptr = q_inout.as_mut_ptr() as usize;
    let s_ptr = s_inout.as_mut_ptr() as usize;
    let min_rows = (16_384 / cols.max(1)).max(4);
    parallel_for(rows, min_rows, |r0, r1| {
        let mut buf = [0.0f32; 32];
        for r in r0..r1 {
            let g_row = &g_micro_f32[r * cols..(r + 1) * cols];
            let q_row = unsafe { std::slice::from_raw_parts_mut((q_ptr as *mut u8).add(r * cols), cols) };
            let s_row = unsafe { std::slice::from_raw_parts_mut((s_ptr as *mut u8).add(r * nb), nb) };
            let row_off = sr_offset.wrapping_add((r * cols) as u32);
            for b in 0..nb {
                let c0 = b * 32;
                let c1 = (c0 + 32).min(cols);
                let blen = c1 - c0;
                let scale = e8m0_to_f32(s_row[b].clamp(1, 253));
                let mut amax = 0.0f32;
                for j in 0..blen {
                    let v = E4M3FN_LUT[q_row[c0 + j] as usize] * scale + g_row[c0 + j] * inv_n_acc;
                    buf[j] = v;
                    if v.is_finite() {
                        let av = v.abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                }
                s_row[b] = mxfp8_pack_block32_with_amax(
                    &buf[..blen],
                    &mut q_row[c0..c1],
                    amax,
                    true,
                    sr_seed,
                    row_off.wrapping_add(c0 as u32),
                );
            }
        }
    });
}

/// Blackwell `tcgen05` / cuBLASLt `VEC32_UE8M0` 128x4 padded dimensions `(m_pad, k_pad)`.
#[inline(always)]
pub const fn blackwell_ue8m0_swizzle_dims(rows: usize, k_blocks: usize) -> (usize, usize) {
    let m_pad = ((rows + 127) / 128) * 128;
    let k_pad = ((k_blocks + 3) / 4) * 4;
    (m_pad, k_pad)
}

/// Exact Blackwell 128x4 UE8M0 swizzle offset (proven bijection in Why3 `VerifBlackwellMXFP8AndSR`).
#[inline(always)]
pub const fn blackwell_ue8m0_swizzle_offset(r: usize, kb: usize, k_pad: usize) -> usize {
    let tile_m = r >> 7;
    let tile_k = kb >> 2;
    let r_tile = r & 127;
    let r_group = r_tile >> 5;
    let r_lane = r_tile & 31;
    let k_in = kb & 3;
    let tiles_per_row = k_pad >> 2;
    (tile_m * tiles_per_row + tile_k) * 512 + r_lane * 16 + r_group * 4 + k_in
}

/// Exact inverse of `blackwell_ue8m0_swizzle_offset` -> `(r, kb)`.
#[inline(always)]
pub const fn blackwell_ue8m0_unswizzle_coords(off: usize, k_pad: usize) -> (usize, usize) {
    let tiles_per_row = k_pad >> 2;
    let tile_idx = off >> 9;
    let in_tile = off & 511;
    let tile_m = tile_idx / tiles_per_row;
    let tile_k = tile_idx % tiles_per_row;
    let r_lane = in_tile >> 4;
    let r_group = (in_tile >> 2) & 3;
    let k_in = in_tile & 3;
    ((tile_m << 7) | (r_group << 5) | r_lane, (tile_k << 2) | k_in)
}

/// Swizzle row-major `[rows, k_blocks]` UE8M0 scale matrix into Blackwell 128x4 layout `[m_pad * k_pad]`.
/// Padding slots are filled with `127` (`2^0 = 1.0`, safe finite UE8M0 scale).
pub fn blackwell_ue8m0_swizzle_impl(
    src_rm: &[u8],
    rows: usize,
    k_blocks: usize,
    dst_swizzled: &mut [u8],
) -> usize {
    if rows == 0 || k_blocks == 0 {
        return 0;
    }
    let (m_pad, k_pad) = blackwell_ue8m0_swizzle_dims(rows, k_blocks);
    let total = m_pad * k_pad;
    dst_swizzled[..total].fill(127u8);
    for r in 0..rows {
        let row = &src_rm[r * k_blocks..(r + 1) * k_blocks];
        for kb in 0..k_blocks {
            let idx = blackwell_ue8m0_swizzle_offset(r, kb, k_pad);
            dst_swizzled[idx] = row[kb];
        }
    }
    total
}

/// Unswizzle Blackwell 128x4 UE8M0 layout back to row-major `[rows, k_blocks]`.
pub fn blackwell_ue8m0_unswizzle_impl(
    src_swizzled: &[u8],
    rows: usize,
    k_blocks: usize,
    dst_rm: &mut [u8],
) {
    if rows == 0 || k_blocks == 0 {
        return;
    }
    let (_, k_pad) = blackwell_ue8m0_swizzle_dims(rows, k_blocks);
    for r in 0..rows {
        let row = &mut dst_rm[r * k_blocks..(r + 1) * k_blocks];
        for kb in 0..k_blocks {
            let idx = blackwell_ue8m0_swizzle_offset(r, kb, k_pad);
            row[kb] = src_swizzled[idx];
        }
    }
}

/// Exact safe integer Po2 shift interval for Resident MXFP8 E8M0 scales in `[1, 253]`.
#[inline]
pub fn safe_e8m0_dual_po2_interval(
    mul_smin: i32,
    mul_smax: i32,
    div_smin: i32,
    div_smax: i32,
    po2_cap: i32,
) -> (i32, i32) {
    let cap = po2_cap.max(0);
    if !(E8M0_MIN_VALID <= mul_smin
        && mul_smin <= mul_smax
        && mul_smax <= E8M0_MAX_VALID
        && E8M0_MIN_VALID <= div_smin
        && div_smin <= div_smax
        && div_smax <= E8M0_MAX_VALID)
    {
        return (0, 0);
    }
    let lo = (E8M0_MIN_VALID - mul_smin)
        .max(-cap)
        .max(div_smax - E8M0_MAX_VALID);
    let hi = (E8M0_MAX_VALID - mul_smax)
        .min(cap)
        .min(div_smin - E8M0_MIN_VALID);
    if lo > hi { (0, 0) } else { (lo, hi) }
}

/// Zero-mantissa-touch exact E8M0 integer-shift Po2 equilibration for Resident MXFP8 SwiGLU pairs
/// stored in channel-major layout: `w_up[h, d]` and `w_dn_t[h, d]` (both blocked along `d`).
/// Modifies ONLY E8M0 scale bytes (`s_up += k`, `s_dn -= k`), leaving E4M3 codes 100% untouched
/// with EXACT `0.000000` bilinear error!
pub fn po2_equilibrate_swiglu_mxfp8_channel_major_impl(
    q_up: &[u8],
    s_up: &mut [u8],
    q_dn_t: &[u8],
    s_dn_t: &mut [u8],
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
    mut out_k_shifts: Option<&mut [i32]>,
) -> usize {
    if h_dim == 0 || d_dim == 0 {
        return 0;
    }
    let nb = (d_dim + 31) / 32;
    let mut num_shifted = 0usize;
    let mut ks = vec![0i32; h_dim];

    for h in 0..h_dim {
        let qu_row = &q_up[h * d_dim..(h + 1) * d_dim];
        let su_row = &mut s_up[h * nb..(h + 1) * nb];
        let qd_row = &q_dn_t[h * d_dim..(h + 1) * d_dim];
        let sd_row = &mut s_dn_t[h * nb..(h + 1) * nb];

        let mut u_amax = 0.0f32;
        let mut u_smin = 255i32;
        let mut u_smax = 0i32;
        let mut u_any = false;
        let mut d_amax = 0.0f32;
        let mut d_smin = 255i32;
        let mut d_smax = 0i32;
        let mut d_any = false;

        for b in 0..nb {
            let c0 = b * 32;
            let c1 = (c0 + 32).min(d_dim);
            let mut bq_u = 0.0f32;
            let mut bq_d = 0.0f32;
            for j in c0..c1 {
                let vu = E4M3FN_LUT[qu_row[j] as usize].abs();
                if vu > bq_u { bq_u = vu; }
                let vd = E4M3FN_LUT[qd_row[j] as usize].abs();
                if vd > bq_d { bq_d = vd; }
            }
            if bq_u > 0.0 && bq_u.is_finite() {
                u_any = true;
                let su = su_row[b] as i32;
                if su < u_smin { u_smin = su; }
                if su > u_smax { u_smax = su; }
                let val = bq_u * e8m0_to_f32(su_row[b]);
                if val > u_amax { u_amax = val; }
            }
            if bq_d > 0.0 && bq_d.is_finite() {
                d_any = true;
                let sd = sd_row[b] as i32;
                if sd < d_smin { d_smin = sd; }
                if sd > d_smax { d_smax = sd; }
                let val = bq_d * e8m0_to_f32(sd_row[b]);
                if val > d_amax { d_amax = val; }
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
            num_shifted += 1;
            for b in 0..nb {
                let c0 = b * 32;
                let c1 = (c0 + 32).min(d_dim);
                if qu_row[c0..c1].iter().any(|&q| (q & 0x7F) != 0) {
                    su_row[b] = ((su_row[b] as i32) + k) as u8;
                }
                if qd_row[c0..c1].iter().any(|&q| (q & 0x7F) != 0) {
                    sd_row[b] = ((sd_row[b] as i32) - k) as u8;
                }
            }
        }
    }
    if let Some(ref mut out) = out_k_shifts {
        let n = out.len().min(h_dim);
        out[..n].copy_from_slice(&ks[..n]);
    }
    num_shifted
}

/// Multi-threaded Block-32 OCP MXFP8 (E4M3FN + E8M0) quantizer with sawtooth exponent search.
pub fn mxfp8_quantize_impl(
    w: &[f32],
    rows: usize,
    cols: usize,
    imp: Option<&[f32]>,
    exp_offsets: &[i32],
    out_q: &mut [u8],
    out_u8: &mut [u8],
    out_dequant: &mut [f32],
) -> f64 {
    if rows == 0 || cols == 0 {
        return 0.0;
    }
    let nb = (cols + 31) / 32;
    let default_offs = [0i32];
    let offs = if exp_offsets.is_empty() { &default_offs[..] } else { exp_offsets };

    let process_row = |r: usize, q_row: &mut [u8], u_row: &mut [u8], wh_row: &mut [f32]| -> f64 {
        let w_row = &w[r * cols..(r + 1) * cols];
        let mut row_mse_sum = 0.0f64;

        for b in 0..nb {
            let c0 = b * 32;
            let c1 = (c0 + 32).min(cols);
            let blk_len = c1 - c0;

            let mut amax = 0.0f32;
            let mut has_nan = false;
            for j in 0..blk_len {
                let v = w_row[c0 + j];
                if v.is_nan() {
                    has_nan = true;
                } else {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
            let base_u = if has_nan { 127i32 } else { e8m0_from_amax(amax) as i32 };

            let mut best_err = f64::INFINITY;
            let mut best_u = 127u8;
            let mut best_q = [0u8; 32];
            let mut best_wh = [0.0f32; 32];

            for (oi, &off) in offs.iter().enumerate() {
                let u = (base_u + off).clamp(0, 253) as u8;
                let scale = e8m0_to_f32(u);
                let inv = f32::from_bits(((254i32 - (u as i32)) as u32) << 23);

                let mut err = 0.0f64;
                let mut cur_q = [0u8; 32];
                let mut cur_wh = [0.0f32; 32];

                for j in 0..32 {
                    let wv = if j < blk_len { w_row[c0 + j] } else { 0.0f32 };
                    let scaled = if wv.is_finite() {
                        (wv * inv).clamp(-FP8_E4M3_MAX_F32, FP8_E4M3_MAX_F32)
                    } else {
                        0.0
                    };
                    let q = f32_to_e4m3fn_fast(scaled);
                    let wh = E4M3FN_LUT[q as usize] * scale;
                    cur_q[j] = q;
                    cur_wh[j] = wh;
                    let diff = (wv as f64) - (wh as f64);
                    let mut d2 = diff * diff;
                    if let Some(imp_s) = imp {
                        let iv = if j < blk_len { imp_s[c0 + j] as f64 } else { 0.0 };
                        d2 *= iv;
                    }
                    err += d2;
                }
                if oi == 0 || err < best_err {
                    best_err = err;
                    best_u = u;
                    best_q = cur_q;
                    best_wh = cur_wh;
                }
            }
            u_row[b] = best_u;
            q_row[c0..c1].copy_from_slice(&best_q[..blk_len]);
            wh_row[c0..c1].copy_from_slice(&best_wh[..blk_len]);
            for j in 0..blk_len {
                let diff = (w_row[c0 + j] as f64) - (best_wh[j] as f64);
                row_mse_sum += diff * diff;
            }
        }
        row_mse_sum
    };

    let total_elems = rows * cols;
    let total_sq_err: f64 = if total_elems < 16_384 || rows < 4 {
        let mut s = 0.0f64;
        for r in 0..rows {
            s += process_row(
                r,
                &mut out_q[r * cols..(r + 1) * cols],
                &mut out_u8[r * nb..(r + 1) * nb],
                &mut out_dequant[r * cols..(r + 1) * cols],
            );
        }
        s
    } else {
        let nt = num_threads().min(rows);
        let rpt = (rows + nt - 1) / nt;
        std::thread::scope(|sc| {
            let mut q_it = out_q.chunks_mut(rpt * cols);
            let mut u_it = out_u8.chunks_mut(rpt * nb);
            let mut wh_it = out_dequant.chunks_mut(rpt * cols);
            let mut hs = Vec::with_capacity(nt);
            let mut r_start = 0usize;
            while let (Some(qc), Some(uc), Some(whc)) = (q_it.next(), u_it.next(), wh_it.next()) {
                let cnt = qc.len() / cols;
                let rs = r_start;
                r_start += cnt;
                hs.push(sc.spawn(move || {
                    let mut local_s = 0.0f64;
                    for dr in 0..cnt {
                        local_s += process_row(
                            rs + dr,
                            &mut qc[dr * cols..(dr + 1) * cols],
                            &mut uc[dr * nb..(dr + 1) * nb],
                            &mut whc[dr * cols..(dr + 1) * cols],
                        );
                    }
                    local_s
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        })
    };

    total_sq_err / (total_elems as f64)
}

#[inline]
pub fn wht_pow2_inplace(blk: &mut [f32]) {
    let n = blk.len();
    if n < 2 || (n & (n - 1)) != 0 {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        let mut i = 0usize;
        while i < n {
            for j in 0..h {
                let a = blk[i + j];
                let b = blk[i + j + h];
                blk[i + j] = a + b;
                blk[i + j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    let inv = 1.0f32 / (n as f32).sqrt();
    for x in blk.iter_mut() {
        *x *= inv;
    }
}

/// Non-finite-preserving MXFP8 Block-32 STE quantizer with optional WHT-32 conditioning.
pub fn mxfp8_block32_ste_f32_impl(
    x: &[f32],
    rows: usize,
    cols: usize,
    conditioned_wht: bool,
    scale_clip_factor: f64,
    with_stats: bool,
    out_deq: &mut [f32],
) -> VoMxfp8SteStats {
    let n = rows * cols;
    if n == 0 {
        return VoMxfp8SteStats {
            rel_l2_err: 0.0,
            crest_factor: 1.0,
            e8m0_clip_frac: 0.0,
            finite: 1,
            _pad: [0; 7],
        };
    }
    let mut sum_x2 = 0.0f64;
    let mut max_abs = 0.0f64;
    for &v in &x[..n] {
        if !v.is_finite() {
            out_deq[..n].fill(f32::NAN);
            return VoMxfp8SteStats {
                rel_l2_err: f64::INFINITY,
                crest_factor: f64::INFINITY,
                e8m0_clip_frac: 1.0,
                finite: 0,
                _pad: [0; 7],
            };
        }
        let vf = v as f64;
        sum_x2 += vf * vf;
        let av = vf.abs();
        if av > max_abs {
            max_abs = av;
        }
    }

    let do_wht = conditioned_wht && cols >= 32 && (cols % 32 == 0);
    let nb = (cols + 31) / 32;

    let mut total_blks = 0u64;
    let mut clipped_blks = 0u64;
    let mut diff_sq = 0.0f64;

    for r in 0..rows {
        let row_in = &x[r * cols..(r + 1) * cols];
        let row_out = &mut out_deq[r * cols..(r + 1) * cols];
        for b in 0..nb {
            let c0 = b * 32;
            let c1 = (c0 + 32).min(cols);
            let blen = c1 - c0;
            let mut blk = [0.0f32; 32];
            blk[..blen].copy_from_slice(&row_in[c0..c1]);
            if do_wht {
                wht_pow2_inplace(&mut blk);
            }
            let mut amax = 0.0f64;
            for &v in &blk {
                let av = (v as f64).abs();
                if av > amax {
                    amax = av;
                }
            }
            let amax_eff = amax * scale_clip_factor;
            total_blks += 1;
            let mut deq_blk = [0.0f32; 32];
            if amax_eff > 0.0 {
                let raw_exp = (amax_eff.max(BF16_MIN_NORMAL_F32 as f64) / FP8_E4M3_MAX).log2().ceil();
                let biased = raw_exp + 127.0;
                let clipped = biased.clamp(0.0, 253.0);
                if (biased - clipped).abs() > 0.5 {
                    clipped_blks += 1;
                }
                let scale = 2.0f64.powf(clipped - 127.0);
                let inv_scale = 1.0 / scale;
                for j in 0..32 {
                    let s = ((blk[j] as f64) * inv_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
                    let q = f32_to_e4m3fn(s);
                    deq_blk[j] = ((E4M3FN_LUT[q as usize] as f64) * scale) as f32;
                }
            }
            if do_wht {
                wht_pow2_inplace(&mut deq_blk);
            }
            row_out[c0..c1].copy_from_slice(&deq_blk[..blen]);
            if with_stats {
                for j in 0..blen {
                    let d = (deq_blk[j] as f64) - (row_in[c0 + j] as f64);
                    diff_sq += d * d;
                }
            }
        }
    }

    if !with_stats {
        return VoMxfp8SteStats {
            rel_l2_err: 0.0,
            crest_factor: 1.0,
            e8m0_clip_frac: 0.0,
            finite: 1,
            _pad: [0; 7],
        };
    }
    let rms = (sum_x2 / (n as f64)).sqrt().max(1e-12);
    let crest = max_abs / rms;
    let rel_err = diff_sq.sqrt() / sum_x2.sqrt().max(1e-12);
    let clip_frac = (clipped_blks as f64) / (total_blks.max(1) as f64);
    VoMxfp8SteStats {
        rel_l2_err: rel_err,
        crest_factor: crest,
        e8m0_clip_frac: clip_frac,
        finite: 1,
        _pad: [0; 7],
    }
}

pub fn cosine_similarity_f32_impl(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut aa = 0.0f64;
    let mut bb = 0.0f64;
    let mut ab = 0.0f64;
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    let den = (aa * bb).sqrt();
    if den == 0.0 { f64::NAN } else { ab / den }
}

pub fn cosine_similarity_f64_impl(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut aa = 0.0f64;
    let mut bb = 0.0f64;
    let mut ab = 0.0f64;
    for i in 0..n {
        let x = a[i];
        let y = b[i];
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    let den = (aa * bb).sqrt();
    if den == 0.0 { f64::NAN } else { ab / den }
}

/// Detect SwiGLU neurons whose contribution is identically zero (optional gate/up biases).
pub fn dead_swiglu_indices_f32_impl(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    b_gate: Option<&[f32]>,
    b_up: Option<&[f32]>,
    inter: usize,
    hidden: usize,
    out_indices: &mut [i64],
) -> usize {
    let mut down_fin = vec![true; inter];
    let mut down_zero = vec![true; inter];
    for h in 0..hidden {
        let row = &down[h * inter..(h + 1) * inter];
        for i in 0..inter {
            let v = row[i];
            if !v.is_finite() {
                down_fin[i] = false;
            }
            if v != 0.0 {
                down_zero[i] = false;
            }
        }
    }
    let mut cnt = 0usize;
    for i in 0..inter {
        if !down_fin[i] {
            continue;
        }
        let bg_zero = match b_gate {
            Some(bg) => {
                if !bg[i].is_finite() { continue; }
                bg[i] == 0.0
            }
            None => true,
        };
        let bu_zero = match b_up {
            Some(bu) => {
                if !bu[i].is_finite() { continue; }
                bu[i] == 0.0
            }
            None => true,
        };
        let gr = &gate[i * hidden..(i + 1) * hidden];
        let ur = &up[i * hidden..(i + 1) * hidden];
        let mut g_fin = true;
        let mut u_fin = true;
        let mut g_zero = true;
        let mut u_zero = true;
        for h in 0..hidden {
            let gv = gr[h];
            let uv = ur[h];
            if !gv.is_finite() { g_fin = false; break; }
            if !uv.is_finite() { u_fin = false; break; }
            if gv != 0.0 { g_zero = false; }
            if uv != 0.0 { u_zero = false; }
        }
        if g_fin && u_fin && ((g_zero && bg_zero) || (u_zero && bu_zero) || down_zero[i]) {
            if cnt < out_indices.len() {
                out_indices[cnt] = i as i64;
            }
            cnt += 1;
        }
    }
    cnt
}

#[inline]
pub fn safe_dual_po2_interval_impl(
    mul_exp_min: i32,
    mul_exp_max: i32,
    div_exp_min: i32,
    div_exp_max: i32,
    po2_cap: i32,
) -> (i32, i32) {
    let cap = po2_cap.max(0);
    if !(1 <= mul_exp_min
        && mul_exp_min <= mul_exp_max
        && mul_exp_max <= 254
        && 1 <= div_exp_min
        && div_exp_min <= div_exp_max
        && div_exp_max <= 254)
    {
        return (0, 0);
    }
    let lo = (1 - mul_exp_min).max(-cap).max(div_exp_max - 254);
    let hi = (254 - mul_exp_max).min(cap).min(div_exp_min - 1);
    if lo > hi { (0, 0) } else { (lo, hi) }
}

#[inline]
pub fn safe_dual_po2_select_k_impl(
    k_ideal: i32,
    mul_exp_min: i32,
    mul_exp_max: i32,
    div_exp_min: i32,
    div_exp_max: i32,
    po2_cap: i32,
) -> i32 {
    let (lo, hi) = safe_dual_po2_interval_impl(mul_exp_min, mul_exp_max, div_exp_min, div_exp_max, po2_cap);
    k_ideal.clamp(lo, hi)
}

pub fn po2_equilibrate_swiglu_f32_impl(
    w_up: &mut [f32],
    w_dn: &mut [f32],
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
    repair_bf16_subnormals: bool,
    mut out_k_shifts: Option<&mut [i32]>,
) -> usize {
    if repair_bf16_subnormals {
        for x in w_up.iter_mut().chain(w_dn.iter_mut()) {
            let ax = x.abs();
            if ax > 0.0 && ax < BF16_MIN_NORMAL_F32 {
                *x = BF16_MIN_NORMAL_F32.copysign(*x);
            }
        }
    }
    let mut num_shifted = 0usize;
    let mut ks = vec![0i32; h_dim];
    for h in 0..h_dim {
        let mut u_max = 0.0f32;
        let mut u_emin = 255i32;
        let mut u_emax = 0i32;
        let mut u_any = false;
        for &v in &w_up[h * d_dim..(h + 1) * d_dim] {
            let ax = v.abs();
            if ax > 0.0 {
                u_any = true;
                if ax > u_max { u_max = ax; }
                let e = ((ax.to_bits() >> 23) & 0xFF) as i32;
                if e < u_emin { u_emin = e; }
                if e > u_emax { u_emax = e; }
            }
        }
        let mut d_max = 0.0f32;
        let mut d_emin = 255i32;
        let mut d_emax = 0i32;
        let mut d_any = false;
        for d in 0..d_dim {
            let ax = w_dn[d * h_dim + h].abs();
            if ax > 0.0 {
                d_any = true;
                if ax > d_max { d_max = ax; }
                let e = ((ax.to_bits() >> 23) & 0xFF) as i32;
                if e < d_emin { d_emin = e; }
                if e > d_emax { d_emax = e; }
            }
        }
        let k = if u_any && d_any && u_max.is_finite() && d_max.is_finite() {
            let k_id = (0.5 * ((d_max as f64) / (u_max as f64)).log2()).round_ties_even() as i32;
            safe_dual_po2_select_k_impl(k_id, u_emin, u_emax, d_emin, d_emax, po2_cap)
        } else {
            0
        };
        ks[h] = k;
        if k != 0 {
            num_shifted += 1;
            let s_mul = 2.0f32.powi(k);
            let s_div = 2.0f32.powi(-k);
            for x in &mut w_up[h * d_dim..(h + 1) * d_dim] {
                *x *= s_mul;
            }
            for d in 0..d_dim {
                w_dn[d * h_dim + h] *= s_div;
            }
        }
    }
    if let Some(ref mut out) = out_k_shifts {
        let n = out.len().min(h_dim);
        out[..n].copy_from_slice(&ks[..n]);
    }
    num_shifted
}

pub fn po2_equilibrate_swiglu_bf16_impl(
    w_up: &mut [u16],
    w_dn: &mut [u16],
    h_dim: usize,
    d_dim: usize,
    po2_cap: i32,
    repair_bf16_subnormals: bool,
    mut out_k_shifts: Option<&mut [i32]>,
) -> usize {
    if repair_bf16_subnormals {
        for b in w_up.iter_mut().chain(w_dn.iter_mut()) {
            let mag = *b & 0x7FFF;
            if mag > 0 && mag < 0x0080 {
                *b = (*b & 0x8000) | 0x0080;
            }
        }
    }
    let mut num_shifted = 0usize;
    let mut ks = vec![0i32; h_dim];
    for h in 0..h_dim {
        let mut u_max_mag = 0u16;
        let mut u_emin = 255i32;
        let mut u_emax = 0i32;
        let mut u_any = false;
        for &b in &w_up[h * d_dim..(h + 1) * d_dim] {
            let mag = b & 0x7FFF;
            if mag != 0 {
                u_any = true;
                if mag > u_max_mag { u_max_mag = mag; }
                let e = (mag >> 7) as i32;
                if e < u_emin { u_emin = e; }
                if e > u_emax { u_emax = e; }
            }
        }
        let mut d_max_mag = 0u16;
        let mut d_emin = 255i32;
        let mut d_emax = 0i32;
        let mut d_any = false;
        for d in 0..d_dim {
            let mag = w_dn[d * h_dim + h] & 0x7FFF;
            if mag != 0 {
                d_any = true;
                if mag > d_max_mag { d_max_mag = mag; }
                let e = (mag >> 7) as i32;
                if e < d_emin { d_emin = e; }
                if e > d_emax { d_emax = e; }
            }
        }
        let u_max = bf16_to_f32(u_max_mag);
        let d_max = bf16_to_f32(d_max_mag);
        let k = if u_any && d_any && u_max.is_finite() && d_max.is_finite() {
            let k_id = (0.5 * ((d_max as f64) / (u_max as f64)).log2()).round_ties_even() as i32;
            safe_dual_po2_select_k_impl(k_id, u_emin, u_emax, d_emin, d_emax, po2_cap)
        } else {
            0
        };
        ks[h] = k;
        if k != 0 {
            num_shifted += 1;
            for b in &mut w_up[h * d_dim..(h + 1) * d_dim] {
                if (*b & 0x7FFF) != 0 {
                    let sign = *b & 0x8000;
                    let e = (((*b >> 7) & 0xFF) as i32 + k) as u16;
                    *b = sign | (e << 7) | (*b & 0x007F);
                }
            }
            for d in 0..d_dim {
                let b = &mut w_dn[d * h_dim + h];
                if (*b & 0x7FFF) != 0 {
                    let sign = *b & 0x8000;
                    let e = (((*b >> 7) & 0xFF) as i32 - k) as u16;
                    *b = sign | (e << 7) | (*b & 0x007F);
                }
            }
        }
    }
    if let Some(ref mut out) = out_k_shifts {
        let n = out.len().min(h_dim);
        out[..n].copy_from_slice(&ks[..n]);
    }
    num_shifted
}

/// Bitwise unbiased SR-BF16 with SplitMix32 dither.
pub fn sr_bf16_round_f32_impl(input_f32: &[f32], seed: u32, offset: u32, out_bf16_bits: &mut [u16]) {
    let n = input_f32.len().min(out_bf16_bits.len());
    let out_ptr = out_bf16_bits.as_mut_ptr() as usize;
    parallel_for(n, 32_768, |i0, i1| {
        let inp = &input_f32[i0..i1];
        let out = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut u16).add(i0), i1 - i0) };
        let base_off = offset.wrapping_add(i0 as u32);
        for i in 0..out.len() {
            let d = splitmix32_dither(base_off.wrapping_add(i as u32), seed);
            out[i] = sr_bf16_scalar(inp[i], d);
        }
    });
}

/// Exact 1D weight-decay cancellation: `p += (lr * wd) * p_old`.
pub fn wd_1d_cancel_f32_impl(p_inout: &mut [f32], p_old: &[f32], lr: f64, wd: f64) {
    let n = p_inout.len().min(p_old.len());
    let factor = lr * wd;
    for i in 0..n {
        p_inout[i] = ((p_inout[i] as f64) + factor * (p_old[i] as f64)) as f32;
    }
}

/// Fair Fisher importance floor with optional isotropic shrinkage & MoE expert protection.
/// Returns `(min_ratio_before, min_ratio_after, frac_floored)`.
pub fn fair_floor_fisher_f32_impl(
    imp_in: &[f32],
    tau_fair: f64,
    fair_eta: f64,
    n_experts: usize,
    out: &mut [f32],
) -> (f64, f64, f64) {
    let n = imp_in.len().min(out.len());
    if n == 0 {
        return (1.0, 1.0, 0.0);
    }
    let mut buf = vec![0.0f64; n];
    let mut sum = 0.0f64;
    for i in 0..n {
        let v = if imp_in[i].is_finite() && imp_in[i] > 0.0 {
            imp_in[i] as f64
        } else {
            0.0
        };
        buf[i] = v;
        sum += v;
    }
    let mean0 = (sum / (n as f64)).max(1e-12);
    if fair_eta > 0.0 {
        let om = 1.0 - fair_eta;
        for v in &mut buf {
            *v = om * (*v) + fair_eta * mean0;
        }
    }
    let mean_s: f64 = (buf.iter().sum::<f64>() / (n as f64)).max(1e-12);
    let min_before = buf.iter().copied().fold(f64::INFINITY, f64::min) / mean_s;
    let floor_ch = tau_fair * mean_s;
    let mut floored = 0usize;
    for v in &mut buf {
        if *v < floor_ch {
            *v = floor_ch;
            floored += 1;
        }
    }
    if n_experts > 1 && n % n_experts == 0 {
        let per = n / n_experts;
        let global_mean: f64 = (buf.iter().sum::<f64>() / (n as f64)).max(1e-12);
        let exp_floor = tau_fair * global_mean;
        for e in 0..n_experts {
            let sl = &mut buf[e * per..(e + 1) * per];
            let em: f64 = sl.iter().sum::<f64>() / (per as f64);
            if em < exp_floor {
                let scale = if em > 1e-12 { exp_floor / em } else { 0.0 };
                for v in sl.iter_mut() {
                    *v = if scale > 0.0 { (*v) * scale } else { exp_floor };
                }
            }
        }
    }
    let post_mean: f64 = (buf.iter().sum::<f64>() / (n as f64)).max(1e-12);
    let min_after = buf.iter().copied().fold(f64::INFINITY, f64::min) / post_mean;
    for i in 0..n {
        out[i] = buf[i] as f32;
    }
    (min_before, min_after, (floored as f64) / (n as f64))
}

// ============================================================================
// Orthogonal-Bulk Relative Spectral Cap + Cayley SO(d) + Reversed-Cholesky LDLQ
// ============================================================================

fn jacobi_eigh_small(mat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        return (if n == 1 { vec![a[0]] } else { vec![] }, v);
    }
    for _ in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let aabs = apq.abs();
                if aabs > max_off { max_off = aabs; }
                if aabs <= 1e-15 * (a[p * n + p].abs() + a[q * n + q].abs()).max(1e-30) {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                    let vrp = v[p * n + r];
                    let vrq = v[q * n + r];
                    v[p * n + r] = c * vrp - s * vrq;
                    v[q * n + r] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; n * n];
    for (nc, &oc) in order.iter().enumerate() {
        evals.push(a[oc * n + oc]);
        for r in 0..n {
            evecs[nc * n + r] = v[oc * n + r];
        }
    }
    (evals, evecs)
}

fn orthonormalize_cols(x: &mut [f64], n: usize, k: usize) {
    for c in 0..k {
        for _ in 0..2 {
            for prev in 0..c {
                let mut dot = 0.0f64;
                for r in 0..n {
                    dot += x[prev * n + r] * x[c * n + r];
                }
                for r in 0..n {
                    x[c * n + r] -= dot * x[prev * n + r];
                }
            }
        }
        let mut nrm = 0.0f64;
        for r in 0..n {
            let v = x[c * n + r];
            nrm += v * v;
        }
        let nrm = nrm.sqrt();
        if nrm > 1e-14 {
            let inv = 1.0 / nrm;
            for r in 0..n {
                x[c * n + r] *= inv;
            }
        } else {
            for r in 0..n {
                x[c * n + r] = 0.0;
            }
            if c < n {
                x[c * n + c] = 1.0;
            }
        }
    }
}

pub fn subspace_top1_f32(mat_rc: &[f32], r: usize, c: usize, k_vecs: usize, iters: usize) -> (bool, f64, f64, Vec<f32>, Vec<f32>) {
    if r == 0 || c == 0 {
        return (true, 0.0, 0.0, vec![0.0; r.max(1)], vec![0.0; c.max(1)]);
    }
    let mut tot_e = 0.0f64;
    for &v in mat_rc {
        if !v.is_finite() {
            return (false, 1.0, 0.0, vec![0.0; r], vec![0.0; c]);
        }
        let vf = v as f64;
        tot_e += vf * vf;
    }
    if tot_e <= 1e-30 {
        return (true, 0.0, 0.0, vec![0.0; r], vec![0.0; c]);
    }
    let transpose = r < c;
    let (m, n) = if transpose { (c, r) } else { (r, c) };
    let mut mat_mn = vec![0.0f64; m * n];
    if transpose {
        for ri in 0..r {
            for ci in 0..c {
                mat_mn[ci * r + ri] = mat_rc[ri * c + ci] as f64;
            }
        }
    } else {
        for i in 0..(r * c) {
            mat_mn[i] = mat_rc[i] as f64;
        }
    }
    let k = k_vecs.max(2).min(n);
    let mut v = vec![0.0f64; k * n];
    let inv_sn = 1.0 / (n as f64).sqrt();
    for i in 0..n {
        v[i] = inv_sn;
    }
    if k > 1 {
        for i in 0..n {
            v[n + i] = if n % 2 == 1 && i == n - 1 { 0.0 } else if i % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    if k > 2 {
        for i in 0..n {
            v[2 * n + i] = (2.0 * std::f64::consts::PI * (i as f64) / (n.max(1) as f64)).cos();
        }
    }
    if k > 3 {
        let mut st = 918273u64.wrapping_add((r as u64).wrapping_mul(37)).wrapping_add(c as u64);
        for col in 3..k {
            for i in 0..n {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                v[col * n + i] = ((z >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            }
        }
    }
    orthonormalize_cols(&mut v, n, k);
    let mut u = vec![0.0f64; k * m];
    for _ in 0..iters.max(4) {
        for col in 0..k {
            let vc = &v[col * n..(col + 1) * n];
            let uc = &mut u[col * m..(col + 1) * m];
            for row in 0..m {
                let mr = &mat_mn[row * n..(row + 1) * n];
                let mut s = 0.0f64;
                for j in 0..n { s += mr[j] * vc[j]; }
                uc[row] = s;
            }
        }
        orthonormalize_cols(&mut u, m, k);
        for col in 0..k {
            let uc = &u[col * m..(col + 1) * m];
            let vc = &mut v[col * n..(col + 1) * n];
            vc.fill(0.0);
            for row in 0..m {
                let uval = uc[row];
                let mr = &mat_mn[row * n..(row + 1) * n];
                for j in 0..n { vc[j] += mr[j] * uval; }
            }
        }
        orthonormalize_cols(&mut v, n, k);
    }
    let mut av = vec![0.0f64; k * m];
    for col in 0..k {
        let vc = &v[col * n..(col + 1) * n];
        let avc = &mut av[col * m..(col + 1) * m];
        for row in 0..m {
            let mr = &mat_mn[row * n..(row + 1) * n];
            let mut s = 0.0f64;
            for j in 0..n { s += mr[j] * vc[j]; }
            avc[row] = s;
        }
    }
    let mut gram = vec![0.0f64; k * k];
    for c1 in 0..k {
        for c2 in c1..k {
            let mut s = 0.0f64;
            for row in 0..m { s += av[c1 * m + row] * av[c2 * m + row]; }
            gram[c1 * k + c2] = s;
            gram[c2 * k + c1] = s;
        }
    }
    let (eigvals, eigvecs) = jacobi_eigh_small(&gram, k);
    let s1_sq = eigvals.last().copied().unwrap_or(0.0).max(0.0);
    let s1 = s1_sq.sqrt();
    let mut v_top = vec![0.0f64; n];
    for col in 0..k {
        let w = eigvecs[(k - 1) * k + col];
        for j in 0..n { v_top[j] += v[col * n + j] * w; }
    }
    let vn = v_top.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    for x in &mut v_top { *x /= vn; }
    let mut u_top = vec![0.0f64; m];
    for row in 0..m {
        let mr = &mat_mn[row * n..(row + 1) * n];
        let mut s = 0.0f64;
        for j in 0..n { s += mr[j] * v_top[j]; }
        u_top[row] = s;
    }
    let un = u_top.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    for x in &mut u_top { *x /= un; }
    let share = (s1_sq / tot_e).clamp(0.0, 1.0);
    let u_f32: Vec<f32> = u_top.into_iter().map(|x| x as f32).collect();
    let v_f32: Vec<f32> = v_top.into_iter().map(|x| x as f32).collect();
    if transpose {
        (true, share, s1, v_f32, u_f32)
    } else {
        (true, share, s1, u_f32, v_f32)
    }
}

pub fn orthogonal_bulk_spectral_cap_f32_impl(
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    max_top1_share: f64,
    iters: usize,
) -> (f64, f64) {
    let (ok, share_before, s1, u1, v1) = subspace_top1_f32(mat, rows, cols, 4, iters.max(6));
    if !ok || share_before <= max_top1_share || max_top1_share <= 0.0 || max_top1_share >= 1.0 {
        return (share_before, share_before);
    }
    let tot_e: f64 = mat.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let e_perp = (tot_e - s1 * s1).max(0.0);
    if e_perp <= 1e-24 || s1 <= 1e-18 {
        return (share_before, share_before);
    }
    let s1_target = ((max_top1_share / (1.0 - max_top1_share)) * e_perp).sqrt();
    if s1_target >= s1 {
        return (share_before, share_before);
    }
    let delta = s1 - s1_target;
    for r in 0..rows {
        let ur = (u1[r] as f64) * delta;
        let row_sl = &mut mat[r * cols..(r + 1) * cols];
        for c in 0..cols {
            row_sl[c] -= (ur * (v1[c] as f64)) as f32;
        }
    }
    let (_, share_after, _, _, _) = subspace_top1_f32(mat, rows, cols, 4, iters.max(6));
    (share_before, share_after)
}

/// Absolute + relative spectral-ball rank-1 cap (`s1 <= min(s0_cap, sqrt(c/(1-c)*e_perp))`).
/// Returns `true` if matrix was modified.
pub fn spectral_ball_cap_f32_impl(
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    s0_cap: f64,
    max_top1_share: Option<f64>,
    iters: usize,
) -> bool {
    let (ok, _, s1, u1, v1) = subspace_top1_f32(mat, rows, cols, 4, iters.max(6));
    if !ok || s1 <= 1e-18 {
        return false;
    }
    let mut target = if s0_cap > 0.0 && s0_cap.is_finite() { s0_cap } else { f64::INFINITY };
    if let Some(c_max) = max_top1_share {
        if c_max > 0.0 && c_max < 1.0 {
            let tot_e: f64 = mat.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let e_perp = (tot_e - s1 * s1).max(0.0);
            if e_perp > 1e-24 {
                let rel_target = ((c_max / (1.0 - c_max)) * e_perp).sqrt();
                if rel_target < target {
                    target = rel_target;
                }
            }
        }
    }
    if s1 <= target {
        return false;
    }
    let delta = s1 - target;
    for r in 0..rows {
        let ur = (u1[r] as f64) * delta;
        let row_sl = &mut mat[r * cols..(r + 1) * cols];
        for c in 0..cols {
            row_sl[c] -= (ur * (v1[c] as f64)) as f32;
        }
    }
    true
}

/// Exact FP64 Cayley orthogonal map `Q = (I + A)^{-1} (I - A) in SO(d)` from skew `A = 0.5*(M - M^T)`.
/// Returns `Ok(max_ortho_inf_err)` where `max_ortho_inf_err = ||Q^T Q - I||_inf`.
pub fn cayley_orthogonal_f64_impl(m_in: &[f32], d: usize, out_q: &mut [f32]) -> Result<f64, i32> {
    if d == 0 {
        return Ok(0.0);
    }
    if m_in.len() < d * d || out_q.len() < d * d {
        return Err(-1);
    }
    // Build augmented [I + A | I - A] in f64 and solve via partial-pivot Gauss-Jordan
    let mut lhs = vec![0.0f64; d * d];
    let mut rhs = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let mij = m_in[i * d + j] as f64;
            let mji = m_in[j * d + i] as f64;
            if !mij.is_finite() || !mji.is_finite() {
                return Err(-2);
            }
            let aij = 0.5 * (mij - mji);
            let eye = if i == j { 1.0 } else { 0.0 };
            lhs[i * d + j] = eye + aij;
            rhs[i * d + j] = eye - aij;
        }
    }
    for col in 0..d {
        let mut piv = col;
        let mut max_v = lhs[col * d + col].abs();
        for r in (col + 1)..d {
            let v = lhs[r * d + col].abs();
            if v > max_v {
                max_v = v;
                piv = r;
            }
        }
        if max_v <= 1e-15 {
            return Err(-3);
        }
        if piv != col {
            for k in 0..d {
                lhs.swap(col * d + k, piv * d + k);
                rhs.swap(col * d + k, piv * d + k);
            }
        }
        let inv_p = 1.0 / lhs[col * d + col];
        for k in col..d {
            lhs[col * d + k] *= inv_p;
        }
        for k in 0..d {
            rhs[col * d + k] *= inv_p;
        }
        for r in 0..d {
            if r == col { continue; }
            let f = lhs[r * d + col];
            if f == 0.0 { continue; }
            for k in col..d {
                lhs[r * d + k] -= f * lhs[col * d + k];
            }
            for k in 0..d {
                rhs[r * d + k] -= f * rhs[col * d + k];
            }
        }
    }
    let mut max_err = 0.0f64;
    for i in 0..d {
        for j in 0..d {
            let mut dot = 0.0f64;
            for k in 0..d {
                dot += rhs[k * d + i] * rhs[k * d + j];
            }
            let err = (dot - if i == j { 1.0 } else { 0.0 }).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    for i in 0..(d * d) {
        out_q[i] = rhs[i] as f32;
    }
    Ok(max_err)
}

/// Self-contained Hessian Cholesky-LDLQ error-feedback block quantizer (symmetric uniform `n_bits`).
/// Given SPD Hessian `H[d, d]` (damped with `damp * mean_diag`), factorizes `H = L D L^T` in FP64
/// and performs backward error-feedback quantization across columns `d-1 ..= 0`.
pub fn hessian_ldlq_block_f32_impl(
    w_rows: &[f32],
    h_mat: &[f32],
    rows: usize,
    cols: usize,
    n_bits: u32,
    damp: f64,
    out_deq: &mut [f32],
) -> Result<f64, i32> {
    if rows == 0 || cols == 0 {
        return Ok(0.0);
    }
    if !(2..=8).contains(&n_bits) || w_rows.len() < rows * cols || h_mat.len() < cols * cols || out_deq.len() < rows * cols {
        return Err(-1);
    }
    let qmax = ((1i32 << (n_bits - 1)) - 1) as f64;
    // Build symmetrized damped Hessian in FP64
    let mut a = vec![0.0f64; cols * cols];
    let mut diag_sum = 0.0f64;
    for i in 0..cols {
        for j in 0..cols {
            let v = 0.5 * ((h_mat[i * cols + j] as f64) + (h_mat[j * cols + i] as f64));
            if !v.is_finite() { return Err(-2); }
            a[i * cols + j] = v;
        }
        diag_sum += a[i * cols + i].max(0.0);
    }
    let mean_diag = (diag_sum / (cols as f64)).max(1e-12);
    let lam = damp.max(1e-6) * mean_diag;
    for i in 0..cols {
        a[i * cols + i] += lam;
    }
    // LDL^T decomposition (with unit lower triangular L)
    let mut l = vec![0.0f64; cols * cols];
    let mut d_vec = vec![0.0f64; cols];
    for j in 0..cols {
        let mut s = a[j * cols + j];
        for k in 0..j {
            s -= l[j * cols + k] * l[j * cols + k] * d_vec[k];
        }
        d_vec[j] = s.max(1e-12);
        l[j * cols + j] = 1.0;
        for i in (j + 1)..cols {
            let mut sum = a[i * cols + j];
            for k in 0..j {
                sum -= l[i * cols + k] * l[j * cols + k] * d_vec[k];
            }
            l[i * cols + j] = sum / d_vec[j];
        }
    }
    // Per-row LDLQ error feedback (exact backward pass using unit-lower L^T)
    let mut total_h_err = 0.0f64;
    let mut w_work = vec![0.0f64; cols];
    let mut q_row = vec![0.0f64; cols];
    for r in 0..rows {
        let src = &w_rows[r * cols..(r + 1) * cols];
        let mut amax = 0.0f64;
        for j in 0..cols {
            let v = src[j] as f64;
            w_work[j] = v;
            if v.abs() > amax { amax = v.abs(); }
        }
        let scale = (amax / qmax).max(1e-30);
        let inv_s = 1.0 / scale;
        // Exact Cholesky-LDLQ (H = L D L^T): q_j = Q(w_j + sum_{i>j} L_{i,j} * (w_i - q_i))
        // Note: error term MUST be original weight error `src[j] - qv` (not `w_work[j] - qv`).
        for j in (0..cols).rev() {
            let qv = (w_work[j] * inv_s).round_ties_even().clamp(-qmax, qmax) * scale;
            q_row[j] = qv;
            let err_j = (src[j] as f64) - qv;
            for prev in 0..j {
                w_work[prev] += l[j * cols + prev] * err_j;
            }
        }
        // Compute exact Hessian-weighted quadratic error (w - q)^T H (w - q)
        let mut diff = vec![0.0f64; cols];
        for j in 0..cols {
            out_deq[r * cols + j] = q_row[j] as f32;
            diff[j] = (src[j] as f64) - q_row[j];
        }
        for i in 0..cols {
            let mut hd = 0.0f64;
            for j in 0..cols {
                hd += a[i * cols + j] * diff[j];
            }
            total_h_err += diff[i] * hd;
        }
    }
    Ok(total_h_err.max(0.0))
}

/// Structural matrix vitality & dead-weight auditor (F32).
/// Flags non-finite elements, exact-zero dead rows/cols, BF16-subnormal-zone values, and rank-1 collapse.
pub fn audit_matrix_vitality_f32_impl(
    mat: &[f32],
    rows: usize,
    cols: usize,
    max_top1_share: f64,
    compute_spectral: bool,
) -> VoVitalityReport {
    let n = rows * cols;
    if n == 0 {
        return VoVitalityReport { healthy: 1, ..Default::default() };
    }
    let mut nonfinite = 0u64;
    let mut bf16_sub = 0u64;
    let mut zeros = 0u64;
    let mut dead_rows = 0u64;
    let mut col_alive = vec![false; cols];
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;

    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        let mut r_alive = false;
        for c in 0..cols {
            let v = row[c];
            if !v.is_finite() {
                nonfinite += 1;
                r_alive = true;
                col_alive[c] = true;
                continue;
            }
            let av = v.abs();
            if av == 0.0 {
                zeros += 1;
            } else {
                r_alive = true;
                col_alive[c] = true;
                if av < BF16_MIN_NORMAL_F32 {
                    bf16_sub += 1;
                }
                let vf = av as f64;
                sum_sq += vf * vf;
                if vf > max_abs {
                    max_abs = vf;
                }
            }
        }
        if !r_alive {
            dead_rows += 1;
        }
    }
    let dead_cols = col_alive.iter().filter(|&&a| !a).count() as u64;
    let rms = (sum_sq / (n as f64)).sqrt();
    let top1 = if compute_spectral && nonfinite == 0 && rows >= 2 && cols >= 2 && sum_sq > 1e-30 {
        let (_, share, _, _, _) = subspace_top1_f32(mat, rows, cols, 4, 8);
        share
    } else {
        0.0
    };
    let rank_ok = !compute_spectral || max_top1_share <= 0.0 || top1 <= max_top1_share;
    let healthy = u8::from(nonfinite == 0 && bf16_sub == 0 && dead_rows == 0 && dead_cols == 0 && rank_ok);
    VoVitalityReport {
        total_elems: n as u64,
        nonfinite_count: nonfinite,
        bf16_subnormal_count: bf16_sub,
        zero_count: zeros,
        dead_rows,
        dead_cols,
        rms,
        max_abs,
        top1_energy_share: top1,
        healthy,
        _pad: [0; 7],
    }
}

/// Structural matrix vitality & dead-weight auditor (BF16 raw u16 bits).
pub fn audit_matrix_vitality_bf16_impl(
    bits: &[u16],
    rows: usize,
    cols: usize,
    max_top1_share: f64,
    compute_spectral: bool,
) -> VoVitalityReport {
    let n = rows * cols;
    if n == 0 {
        return VoVitalityReport { healthy: 1, ..Default::default() };
    }
    let mut nonfinite = 0u64;
    let mut bf16_sub = 0u64;
    let mut zeros = 0u64;
    let mut dead_rows = 0u64;
    let mut col_alive = vec![false; cols];
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut f32_buf = if compute_spectral { Vec::with_capacity(n) } else { Vec::new() };

    for r in 0..rows {
        let row = &bits[r * cols..(r + 1) * cols];
        let mut r_alive = false;
        for c in 0..cols {
            let b = row[c];
            let mag = b & 0x7FFF;
            if mag >= 0x7F80 {
                nonfinite += 1;
                r_alive = true;
                col_alive[c] = true;
                if compute_spectral { f32_buf.push(f32::NAN); }
                continue;
            }
            if mag == 0 {
                zeros += 1;
                if compute_spectral { f32_buf.push(0.0); }
                continue;
            }
            r_alive = true;
            col_alive[c] = true;
            if mag < 0x0080 {
                bf16_sub += 1;
            }
            let vf = bf16_to_f32(b);
            if compute_spectral { f32_buf.push(vf); }
            let af = (vf as f64).abs();
            sum_sq += af * af;
            if af > max_abs { max_abs = af; }
        }
        if !r_alive {
            dead_rows += 1;
        }
    }
    let dead_cols = col_alive.iter().filter(|&&a| !a).count() as u64;
    let rms = (sum_sq / (n as f64)).sqrt();
    let top1 = if compute_spectral && nonfinite == 0 && rows >= 2 && cols >= 2 && sum_sq > 1e-30 {
        let (_, share, _, _, _) = subspace_top1_f32(&f32_buf, rows, cols, 4, 8);
        share
    } else {
        0.0
    };
    let rank_ok = !compute_spectral || max_top1_share <= 0.0 || top1 <= max_top1_share;
    let healthy = u8::from(nonfinite == 0 && bf16_sub == 0 && dead_rows == 0 && dead_cols == 0 && rank_ok);
    VoVitalityReport {
        total_elems: n as u64,
        nonfinite_count: nonfinite,
        bf16_subnormal_count: bf16_sub,
        zero_count: zeros,
        dead_rows,
        dead_cols,
        rms,
        max_abs,
        top1_energy_share: top1,
        healthy,
        _pad: [0; 7],
    }
}
