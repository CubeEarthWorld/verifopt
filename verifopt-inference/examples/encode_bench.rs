use std::{hint::black_box, time::Instant};
use verifopt_inference::containers::{encode_f32_to_dtype_bytes, GGML_F32};

fn original(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
fn main() {
    let vals = vec![1.25; 4096 * 1024];
    let optimized = |xs: &[f32]| encode_f32_to_dtype_bytes(xs, GGML_F32).unwrap();
    assert_eq!(original(&vals), optimized(&vals));
    let mut timings = [Vec::new(), Vec::new()];
    let funcs: [fn(&[f32]) -> Vec<u8>; 2] = [original, optimized];
    for round in 0..36 {
        for i in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            let out = black_box(funcs[i](black_box(&vals)));
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            drop(out);
            if round >= 5 { timings[i].push(elapsed); }
        }
    }
    for t in &mut timings { t.sort_by(f64::total_cmp); }
    println!("F32 16 MiB median ms: {:.4} -> {:.4}", timings[0][15], timings[1][15]);
}
