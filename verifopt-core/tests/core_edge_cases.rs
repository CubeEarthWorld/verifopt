//! Core edge-case, concurrency safety, LUT parity, and Why3 invariant tests for `verifopt-core`.

use std::sync::atomic::{AtomicUsize, Ordering};
use verifopt_core::numerics::{
    bf16_is_subnormal, mxfp8_pack_block32, mxfp8_pack_block32_with_amax, parallel_for,
    safe_dual_po2_interval_impl, safe_e8m0_dual_po2_interval, sr_bf16_scalar, E4M3FN_LUT,
    E4M3FN_SQ_LUT,
};

#[test]
fn test_e4m3fn_sq_lut_exact_parity() {
    for i in 0..256 {
        let v = E4M3FN_LUT[i];
        let sq = E4M3FN_SQ_LUT[i];
        if v.is_nan() {
            assert!(sq.is_nan());
        } else {
            assert_eq!(sq.to_bits(), (v * v).to_bits(), "sq LUT mismatch at {i:#04x}");
        }
    }
}

#[test]
fn test_mxfp8_pack_block32_with_amax_bitwise_parity() {
    let cases: [&[f32]; 5] = [
        &[0.0; 32],
        &[1e-30, -1e-30, 0.0, 2.5, -400.0, 12.25, -0.015625, 0.001953125],
        &[f32::NAN, 1.0, f32::INFINITY, -3.5, f32::NEG_INFINITY, 0.25],
        &[1e20, -1e20, 1e-20, 0.0],
        &[448.0, -448.0, 447.9, -447.9, 1.0, -1.0, 0.5, -0.5, 0.125],
    ];
    for (ci, src) in cases.iter().enumerate() {
        for use_sr in [false, true] {
            let mut q1 = vec![0u8; src.len()];
            let mut q2 = vec![0u8; src.len()];
            let s1 = mxfp8_pack_block32(src, &mut q1, use_sr, 0xDEAD_BEEF, ci as u32);
            let mut amax = 0.0f32;
            for &v in *src {
                if v.is_finite() {
                    let av = v.abs();
                    if av > amax { amax = av; }
                }
            }
            let s2 = mxfp8_pack_block32_with_amax(src, &mut q2, amax, use_sr, 0xDEAD_BEEF, ci as u32);
            assert_eq!(s1, s2, "scale mismatch case={ci} sr={use_sr}");
            assert_eq!(q1, q2, "code mismatch case={ci} sr={use_sr}");
        }
    }
}

#[test]
fn test_parallel_for_coverage_nested_and_panic_safety() {
    for &n in &[0usize, 1, 2, 7, 128, 4096, 65_537] {
        let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        parallel_for(n, 16, |s, e| {
            for i in s..e {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "coverage mismatch for n={n}");
    }

    // Nested parallel_for must fall back cleanly to serial without deadlock
    let total = AtomicUsize::new(0);
    parallel_for(128, 8, |s, e| {
        parallel_for(e - s, 2, |a, b| {
            total.fetch_add(b - a, Ordering::Relaxed);
        });
    });
    assert_eq!(total.load(Ordering::Relaxed), 128);

    // Caller-thread panic inside parallel_for must still join all workers safely, and subsequent calls succeed
    let res = std::panic::catch_unwind(|| {
        parallel_for(1024, 16, |s, e| {
            if s == 0 {
                panic!("intentional caller-chunk panic");
            }
            let mut acc = 0usize;
            for i in s..e { acc = acc.wrapping_add(i); }
            std::hint::black_box(acc);
        });
    });
    assert!(res.is_err());

    let after = AtomicUsize::new(0);
    parallel_for(512, 16, |s, e| {
        after.fetch_add(e - s, Ordering::Relaxed);
    });
    assert_eq!(after.load(Ordering::Relaxed), 512);
}

#[test]
fn test_why3_invariants_zero_subnormal_bf16_and_po2_bounds() {
    // Exhaustively test subnormal/tiny/boundary f32 inputs through sr_bf16_scalar
    let samples = [
        0.0f32, -0.0, 1e-44, -1e-44, 1e-40, 5e-39, 1.1754942e-38, 1.17549435e-38,
        -1.17549435e-38, 1e-20, 1.0, 3.3895314e38, -3.3895314e38, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
    ];
    for &x in &samples {
        for d in [0u32, 1, 0x0040_0000, 0x007F_FFFF, 0xFFFF_FFFF] {
            let b = sr_bf16_scalar(x, d);
            assert!(!bf16_is_subnormal(b), "BF16 subnormal leaked for x={x}, d={d:#x} -> {b:#06x}");
        }
    }

    // Why3 Dual Po2 interval invariants: shifted exponents stay strictly inside [1, 254] / [1, 253]
    for &(u_min, u_max, d_min, d_max, cap) in &[
        (1, 254, 1, 254, 6),
        (5, 250, 10, 240, 8),
        (120, 130, 120, 130, 6),
        (1, 10, 245, 254, 10),
    ] {
        let (lo, hi) = safe_dual_po2_interval_impl(u_min, u_max, d_min, d_max, cap);
        assert!(lo <= 0 && hi >= 0);
        for k in [lo, 0, hi] {
            assert!(u_min + k >= 1 && u_max + k <= 254);
            assert!(d_min - k >= 1 && d_max - k <= 254);
        }
        let (elo, ehi) = safe_e8m0_dual_po2_interval(u_min.min(253), u_max.min(253), d_min.min(253), d_max.min(253), cap);
        assert!(elo <= 0 && ehi >= 0);
        for k in [elo, 0, ehi] {
            assert!(u_min.min(253) + k >= 1 && u_max.min(253) + k <= 253);
            assert!(d_min.min(253) - k >= 1 && d_max.min(253) - k <= 253);
        }
    }

    // Core C-ABI null-pointer rejection & zero-len no-op
    assert_eq!(unsafe { verifopt_core::vo_mxfp8_pack_f32(std::ptr::null(), 4, 32, 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut()) }, -1);
    assert_eq!(unsafe { verifopt_core::vo_mxfp8_pack_f32(std::ptr::null(), 0, 32, 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut()) }, 0);
    assert!(unsafe { verifopt_core::vo_cosine_similarity_f32(std::ptr::null(), std::ptr::null(), 4) }.is_nan());
}
