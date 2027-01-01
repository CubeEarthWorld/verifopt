use verifopt_core::numerics::{e4m3fn_to_f32, e8m0_to_f32, mxfp8_unpack_f32_impl};
use verifopt_train::engine::compute_fair_domain_weights_impl;

#[test]
fn fair_bitwise() {
    for nd in [0, 1, 32, 63, 64, 65, 257] {
        let ema: Vec<_> = (0..nd)
            .map(|i| match i % 17 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => i as f32 - 10.0,
            })
            .collect();
        let ids: Vec<_> = (-2..nd + 3).rev().collect();
        for eta in [0.5, 0.33, 1.25] {
            let mut expected = vec![-9.0; ids.len() + 2];
            let mut actual = expected.clone();
            reference_weights(&ema, &ids, 0.25, eta, &mut expected);
            compute_fair_domain_weights_impl(&ema, &ids, 0.25, eta, &mut actual);
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(a, e)| a.to_bits() == e.to_bits()));
        }
    }
}

#[test]
fn unpack_bitwise() {
    for cols in (0..=97).chain([1024, 1025]) {
        let rows = 9;
        let nb = (cols + 31) / 32;
        let q: Vec<_> = (0..rows * cols).map(|i| i as u8).collect();
        let s: Vec<_> = (0..rows * nb).map(|i| (i * 127) as u8).collect();
        let mut out = vec![-9.0; q.len() + 1];
        mxfp8_unpack_f32_impl(&q, &s, rows, cols, &mut out);
        for i in 0..q.len() {
            let scale = e8m0_to_f32(s[i / cols * nb + (i % cols) / 32].clamp(1, 253));
            assert_eq!(out[i].to_bits(), (e4m3fn_to_f32(q[i]) * scale).to_bits());
        }
        assert_eq!(out[q.len()], -9.0);
    }
}

// Pre-optimization implementation retained as a bitwise oracle.
fn reference_weights(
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
        sum += if v.is_finite() && v > 0.0 {
            v as f64
        } else {
            0.0
        };
    }
    let mean_g = (sum / (nd as f64)).max(1e-8);
    let floor_v = (tau_fair as f64) * mean_g;
    let mut floored = vec![0.0f64; nd];
    let mut fsum = 0.0f64;
    for i in 0..nd {
        let v = if domain_ema[i].is_finite() {
            (domain_ema[i] as f64).max(floor_v)
        } else {
            floor_v
        };
        floored[i] = v;
        fsum += v;
    }
    let fmean = (fsum / (nd as f64)).max(1e-12);
    let mut raw = vec![0.0f64; nd];
    let mut rsum = 0.0f64;
    for i in 0..nd {
        let ratio = floored[i] / fmean;
        let rw = if (eta_fair - 0.5).abs() < 1e-6 {
            ratio.sqrt()
        } else {
            ratio.powf(eta_fair as f64)
        }
        .clamp(0.80, 1.35);
        raw[i] = rw;
        rsum += rw;
    }
    let rmean = (rsum / (nd as f64)).max(1e-12);
    let norm: Vec<f32> = raw.iter().map(|&x| (x / rmean) as f32).collect();
    let n = domain_ids.len().min(out_weights.len());
    for i in 0..n {
        let id = domain_ids[i].clamp(0, (nd - 1) as i32) as usize;
        out_weights[i] = norm[id];
    }
}
