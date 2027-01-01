use std::{hint::black_box, time::Instant};
use verifopt_core::numerics::mxfp8_unpack_f32_impl;
use verifopt_train::engine::compute_fair_domain_weights_impl;

fn median(label: &str, reps: usize, mut op: impl FnMut()) {
    for _ in 0..100 {
        op();
    }
    let mut samples = [0.0; 31];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..reps {
            op();
        }
        *sample = start.elapsed().as_nanos() as f64 / reps as f64;
    }
    samples.sort_by(f64::total_cmp);
    println!("{label}: {:.2} ns/op", samples[15]);
}

fn main() {
    let ema: Vec<_> = (1..=32).map(|i| i as f32 * 0.01).collect();
    let ids: Vec<_> = (0..16).map(|i| i * 7 % 32).collect();
    let mut weights = [0.0; 16];
    median("fair 32 domains 16 ids", 20000, || {
        compute_fair_domain_weights_impl(
            black_box(&ema),
            black_box(&ids),
            0.25,
            0.5,
            black_box(&mut weights),
        );
        black_box(&weights);
    });
    let q: Vec<_> = (0..32 * 1024).map(|i| i as u8).collect();
    let s = vec![127; 1024];
    let mut out = vec![0.0; q.len()];
    median("unpack 32 x 1024", 500, || {
        mxfp8_unpack_f32_impl(black_box(&q), black_box(&s), 32, 1024, black_box(&mut out));
        black_box(&out);
    });
}
