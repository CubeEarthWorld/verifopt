use std::{hint::black_box, time::Instant};
use verifopt_core::numerics::{
    f32_to_bf16_rne, mxfp8_accum_f32_sr_impl, mxfp8_pack_f32_impl, SparseDecayPolicy,
};
use verifopt_train::engine::{
    grad_moments_matrix_bf16_impl, grad_moments_matrix_mxfp8_impl,
    step_matrix_bf16_inplace_impl, step_matrix_mxfp8_resident_inplace_impl,
    step_sparse_banks_f32_inplace_impl, step_vec_f32_inplace_impl,
    zero_sum_box_project_inplace, GradSource, VerifOptMatrixState, VerifOptMxfp8MatrixState,
};

fn median_us(label: &str, warmup: usize, reps: usize, mut op: impl FnMut()) {
    for _ in 0..warmup {
        op();
    }
    let mut samples = [0.0f64; 15];
    for s in &mut samples {
        let t0 = Instant::now();
        for _ in 0..reps {
            op();
        }
        *s = t0.elapsed().as_secs_f64() * 1e6 / (reps as f64);
    }
    samples.sort_by(f64::total_cmp);
    println!("{label:<34}: {:9.2} us/op", samples[7]);
}

fn main() {
    let rows = 512usize;
    let cols = 512usize;
    let n = rows * cols;
    let nb = cols / 32;

    let w_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.25).collect();
    let g_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos() * 0.02).collect();
    let mut w_bf16: Vec<u16> = w_f32.iter().map(|&x| f32_to_bf16_rne(x)).collect();
    let g_bf16: Vec<u16> = g_f32.iter().map(|&x| f32_to_bf16_rne(x)).collect();
    let mut g_q = vec![0u8; n];
    let mut g_s = vec![127u8; rows * nb];
    mxfp8_pack_f32_impl(&g_f32, rows, cols, false, 0, 0, &mut g_q, &mut g_s);

    let mut r_obs = vec![0.0f32; rows];
    let mut c_obs = vec![0.0f32; cols];

    median_us("grad_moments_bf16 (512x512)", 3, 20, || {
        let sq = grad_moments_matrix_bf16_impl(
            black_box(&g_bf16),
            black_box(&mut r_obs),
            black_box(&mut c_obs),
            1,
            rows,
            cols,
        );
        black_box(sq);
    });

    median_us("grad_moments_mxfp8 (512x512)", 3, 20, || {
        let sq = grad_moments_matrix_mxfp8_impl(
            black_box(&g_q),
            black_box(&g_s),
            black_box(&mut r_obs),
            black_box(&mut c_obs),
            1,
            rows,
            cols,
        );
        black_box(sq);
    });

    let mut st_sr = VerifOptMatrixState::new(1, rows, cols, true, false, false);
    median_us("step_matrix_bf16_sr (512x512)", 3, 10, || {
        step_matrix_bf16_inplace_impl(
            black_box(&mut w_bf16),
            GradSource::Bf16(black_box(&g_bf16)),
            None,
            &mut st_sr.m_e4m3,
            &mut st_sr.m_e8m0,
            &mut st_sr.v1,
            &mut st_sr.v2,
            &r_obs,
            &c_obs,
            1,
            rows,
            cols,
            0.9,
            0.999,
            1.0,
            -1e-3,
            -1e-5,
            1e-8,
            true,
            42,
            true,
        );
    });

    let mut st_kh = VerifOptMatrixState::new(1, rows, cols, true, true, false);
    median_us("step_matrix_bf16_kahan (512x512)", 3, 10, || {
        step_matrix_bf16_inplace_impl(
            black_box(&mut w_bf16),
            GradSource::Bf16(black_box(&g_bf16)),
            Some(&mut st_kh.kahan_c),
            &mut st_kh.m_e4m3,
            &mut st_kh.m_e8m0,
            &mut st_kh.v1,
            &mut st_kh.v2,
            &r_obs,
            &c_obs,
            1,
            rows,
            cols,
            0.9,
            0.999,
            1.0,
            -1e-3,
            -1e-5,
            1e-8,
            true,
            42,
            true,
        );
    });

    let mut st_mx = VerifOptMxfp8MatrixState::from_f32(&w_f32, 1, rows, cols, false);
    median_us("step_matrix_mxfp8_res (512x512)", 3, 10, || {
        step_matrix_mxfp8_resident_inplace_impl(
            &mut st_mx.w_e4m3,
            &mut st_mx.w_e8m0,
            GradSource::F32(black_box(&g_f32)),
            &mut st_mx.m_e4m3,
            &mut st_mx.m_e8m0,
            &mut st_mx.v1,
            &mut st_mx.v2,
            &r_obs,
            &c_obs,
            1,
            rows,
            cols,
            0.9,
            0.999,
            1.0,
            -1e-3,
            -1e-5,
            1e-8,
            true,
            42,
            true,
        );
    });

    // Sparse banks: 4 x 128 x 256 (2 active)
    let (sb_tot, srows, scols) = (4usize, 128usize, 256usize);
    let sn = sb_tot * srows * scols;
    let mut sw = vec![0.1f32; sn];
    let mut sg = vec![0.0f32; sn];
    for i in 0..(2 * srows * scols) {
        sg[i] = ((i as f32) * 0.17).sin() * 0.01;
    }
    let mut sm = vec![0.0f32; sn];
    let mut sv1 = vec![1e-6f32; sb_tot * srows];
    let mut sv2 = vec![1e-6f32; sb_tot * scols];
    let mut sls = vec![0i32; sb_tot];
    let mut sro = vec![0.0f32; sb_tot * srows];
    let mut sco = vec![0.0f32; sb_tot * scols];
    for i in 0..(2 * srows) { sro[i] = 1e-4; }
    for i in 0..(2 * scols) { sco[i] = 1e-4; }
    let mut step_ctr = 1i32;
    median_us("step_sparse_f32 (4x128x256,2act)", 3, 20, || {
        step_ctr += 1;
        let act = step_sparse_banks_f32_inplace_impl(
            black_box(&mut sw),
            black_box(&sg),
            &mut sm,
            &mut sv1,
            &mut sv2,
            &mut sls,
            &sro,
            &sco,
            sb_tot,
            srows,
            scols,
            step_ctr,
            0.9,
            0.999,
            1.0,
            -1e-3,
            -1e-5,
            1e-8,
            true,
            SparseDecayPolicy::BoundedIdleCap,
            64,
            true,
        );
        black_box(act);
    });

    // 1D vec step (65536 elems)
    let vn = 65536usize;
    let mut vw = vec![1.0f32; vn];
    let vg: Vec<f32> = (0..vn).map(|i| ((i as f32) * 0.11).cos() * 0.01).collect();
    let mut vm = vec![0.0f32; vn];
    let mut vv = vec![1e-6f32; vn];
    median_us("step_vec_f32 (65536, wd+norm)", 5, 50, || {
        step_vec_f32_inplace_impl(
            black_box(&mut vw),
            black_box(&vg),
            &mut vm,
            &mut vv,
            0.9,
            0.999,
            1.0,
            -1e-3,
            -1e-5,
            1e-8,
            true,
            true,
            true,
        );
    });

    // MXFP8 grad accum
    let mut aq = vec![0u8; n];
    let mut a_s = vec![127u8; rows * nb];
    median_us("mxfp8_accum_f32_sr (512x512)", 3, 15, || {
        mxfp8_accum_f32_sr_impl(
            black_box(&mut aq),
            black_box(&mut a_s),
            black_box(&g_f32),
            rows,
            cols,
            0.25,
            99,
            0,
        );
    });

    // Zero-sum box project (32 experts)
    let mut zb = vec![0.2f32; 32];
    median_us("zero_sum_box_project (32 exp)", 20, 2000, || {
        for (i, v) in zb.iter_mut().enumerate() {
            *v = (i as f32 - 12.0) * 0.05;
        }
        zero_sum_box_project_inplace(black_box(&mut zb), 0.45);
        black_box(&zb);
    });
}
