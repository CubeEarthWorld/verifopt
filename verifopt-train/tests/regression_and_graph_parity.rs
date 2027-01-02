//! Comprehensive static, edge-case, C-ABI, and Declarative SSA Graph / StableHLO / PJRT parity tests.

use std::ffi::CStr;
use verifopt_core::numerics::{bf16_is_subnormal, bf16_to_f32, e8m0_to_f32, f32_to_bf16_rne, E4M3FN_LUT};
use verifopt_train::engine::{
    compute_step_scalars, grad_moments_matrix_bf16_impl, grad_moments_matrix_f32_impl,
    grad_moments_matrix_mxfp8_impl, step_matrix_bf16_inplace_impl,
    step_matrix_bf16_mbf16_inplace_impl, step_matrix_mxfp8_resident_inplace_impl,
    step_sparse_banks_f32_inplace_impl, step_sparse_banks_mxfp8_resident_inplace_impl,
    step_vec_bf16_inplace_impl, step_vec_f32_inplace_impl, GradSource, VerifOptConfig,
    VerifOptMatrixState, VerifOptMxfp8MatrixState,
};
use verifopt_train::graph::{
    build_verifopt_compact_step_graph, build_verifopt_step_graph, differentiate,
    emit_stablehlo_with_aliasing, eval_graph_f32, optimize_graph,
    step_verifopt_adamw_cautious_f32_inplace, step_verifopt_compact_matrix_f32_inplace,
    CompactParamSpec, DType, Graph, GraphOptHyperparams, ParamRole, ParamSpec, SecondMomentMode,
};
use verifopt_core::numerics::{mxfp8_pack_f32_impl, SparseDecayPolicy};

#[test]
fn test_default_red_nan_inf_fail_closed_all_steps() {
    let cfg = VerifOptConfig::default();

    // 1. compute_step_scalars rejects NaN/Inf/negative sq_sum/loss_is_finite=false/non-finite cfg/ema
    for (sq, loss_ok, ema, c) in [
        (f64::NAN, true, 1.0f32, cfg),
        (f64::INFINITY, true, 1.0, cfg),
        (-1.0, true, 1.0, cfg),
        (1.0, false, 1.0, cfg),
        (1.0, true, f32::NAN, cfg),
        (1.0, true, f32::INFINITY, cfg),
        (1.0, true, 1.0, VerifOptConfig { lr: f32::NAN, ..cfg }),
        (1.0, true, 1.0, VerifOptConfig { beta1: f32::INFINITY, ..cfg }),
        (1.0, true, 1.0, VerifOptConfig { eps: f32::NAN, ..cfg }),
    ] {
        let sc = compute_step_scalars(7, ema, sq, loss_ok, &c);
        assert_eq!(sc.is_fin, 0);
        assert_eq!(sc.step, 7, "step must not advance on Default-RED");
        assert_eq!(sc.scale_alpha, 0.0);
        assert_eq!(sc.step_alpha, 0.0);
        assert_eq!(sc.wd_alpha, 0.0);
        assert!(sc.eps_fold >= 1e-16 || c.eps.is_nan());
    }

    // 2. Matrix BF16, Matrix MXFP8, Vec F32, Vec BF16, Sparse F32, Sparse MXFP8 must NOT mutate on NaN/Inf or is_fin=false
    let (rows, cols) = (8usize, 64usize);
    let n = rows * cols;
    let mut w_bf16: Vec<u16> = (0..n).map(|i| f32_to_bf16_rne(((i as f32) * 0.13).sin() * 0.2)).collect();
    let g_bf16: Vec<u16> = (0..n).map(|i| f32_to_bf16_rne(((i as f32) * 0.29).cos() * 0.05)).collect();
    let mut kc = vec![0u16; n];
    let mut st = VerifOptMatrixState::new(1, rows, cols, true, true, false);
    let ro = vec![0.01f32; rows];
    let co = vec![0.01f32; cols];
    let w_orig = w_bf16.clone();
    let m_orig = st.m_e4m3.clone();
    let v1_orig = st.v1.clone();

    for &(step_a, is_fin) in &[(-1e-3f32, false), (f32::NAN, true), (f32::INFINITY, true)] {
        step_matrix_bf16_inplace_impl(
            &mut w_bf16, GradSource::Bf16(&g_bf16), Some(&mut kc), &mut st.m_e4m3, &mut st.m_e8m0,
            &mut st.v1, &mut st.v2, &ro, &co, 1, rows, cols,
            0.9, 0.999, 1.0, step_a, -1e-5, 1e-8, true, 1, is_fin,
        );
        assert_eq!(w_bf16, w_orig);
        assert_eq!(st.m_e4m3, m_orig);
        assert_eq!(st.v1, v1_orig);
    }

    let w_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 0.3).collect();
    let g_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.31).cos() * 0.04).collect();
    let mut mx = VerifOptMxfp8MatrixState::from_f32(&w_f32, 1, rows, cols, false);
    let mx_w_orig = mx.w_e4m3.clone();
    let mx_s_orig = mx.w_e8m0.clone();
    step_matrix_mxfp8_resident_inplace_impl(
        &mut mx.w_e4m3, &mut mx.w_e8m0, GradSource::F32(&g_f32),
        &mut mx.m_e4m3, &mut mx.m_e8m0, &mut mx.v1, &mut mx.v2, &ro, &co,
        1, rows, cols, 0.9, 0.999, f32::NAN, -1e-3, -1e-5, 1e-8, true, 2, true,
    );
    assert_eq!(mx.w_e4m3, mx_w_orig);
    assert_eq!(mx.w_e8m0, mx_s_orig);

    let mut vw = vec![1.0f32; 32];
    let vg = vec![0.1f32; 32];
    let mut vm = vec![0.0f32; 32];
    let mut vv = vec![1e-6f32; 32];
    step_vec_f32_inplace_impl(&mut vw, &vg, &mut vm, &mut vv, 0.9, 0.99, 1.0, f32::NEG_INFINITY, 0.0, 1e-8, false, true, true);
    assert!(vw.iter().all(|&x| x == 1.0));
    assert!(vm.iter().all(|&x| x == 0.0));

    let mut vwb = vec![f32_to_bf16_rne(1.0); 32];
    let vgb = vec![f32_to_bf16_rne(0.1); 32];
    step_vec_bf16_inplace_impl(&mut vwb, &vgb, &mut vm, &mut vv, 0.9, 0.99, 1.0, -1e-3, f32::NAN, 1e-8, true, true, 5, true);
    assert!(vwb.iter().all(|&b| b == f32_to_bf16_rne(1.0)));

    let mut sw = w_f32.clone();
    let mut sm = vec![0.0f32; n];
    let mut sv1 = vec![1e-6f32; rows];
    let mut sv2 = vec![1e-6f32; cols];
    let mut ls = vec![0i32; 1];
    let act = step_sparse_banks_f32_inplace_impl(
        &mut sw, &g_f32, &mut sm, &mut sv1, &mut sv2, &mut ls, &ro, &co,
        1, rows, cols, 1, 0.9, 0.99, 1.0, f32::NAN, -1e-5, 1e-8, true,
        SparseDecayPolicy::ExactAlgebraic, 0, true,
    );
    assert_eq!(act, 0);
    assert_eq!(sw, w_f32);
    assert_eq!(ls[0], 0);

    let act_mx = step_sparse_banks_mxfp8_resident_inplace_impl(
        &mut mx.w_e4m3, &mut mx.w_e8m0, GradSource::F32(&g_f32),
        &mut mx.m_e4m3, &mut mx.m_e8m0, &mut mx.v1, &mut mx.v2, &mut ls, &ro, &co,
        1, rows, cols, 1, 0.9, 0.99, 1.0, -1e-3, -1e-5, f32::NAN, true,
        SparseDecayPolicy::BoundedIdleCap, 64, 9, true,
    );
    assert_eq!(act_mx, 0);
    assert_eq!(mx.w_e4m3, mx_w_orig);
}

#[test]
fn test_lr_zero_exact_state_freeze() {
    let cfg = VerifOptConfig { lr: 0.0, min_lr: 0.0, warmup_steps: 10, total_steps: 100, ..Default::default() };
    let sc = compute_step_scalars(5, 1.25, 4.0, true, &cfg);
    assert_eq!(sc.is_fin, 1);
    assert_eq!(sc.lr, 0.0);
    assert_eq!(sc.step, 5, "lr == 0 must NOT advance step counter");
    assert_eq!(sc.grad_norm_ema, 1.25, "lr == 0 must NOT mutate grad_norm_ema");
    assert_eq!(sc.scale_alpha, 0.0);
    assert_eq!(sc.step_alpha, 0.0);
    assert_eq!(sc.wd_alpha, 0.0);

    // Passing lr == 0 scalars to matrix/vec step must freeze weights & moments bit-identically
    let (rows, cols) = (4usize, 32usize);
    let mut w_bf16: Vec<u16> = (0..(rows * cols)).map(|i| f32_to_bf16_rne(0.25 + (i as f32) * 1e-3)).collect();
    let g_bf16: Vec<u16> = vec![f32_to_bf16_rne(0.5); rows * cols];
    let mut st = VerifOptMatrixState::new(1, rows, cols, true, false, false);
    let ro = vec![0.25f32; rows];
    let co = vec![0.25f32; cols];
    let w_snap = w_bf16.clone();
    let v1_snap = st.v1.clone();
    let m_snap = st.m_e4m3.clone();
    step_matrix_bf16_inplace_impl(
        &mut w_bf16, GradSource::Bf16(&g_bf16), None, &mut st.m_e4m3, &mut st.m_e8m0,
        &mut st.v1, &mut st.v2, &ro, &co, 1, rows, cols,
        cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, true, 7, sc.is_fin != 0,
    );
    assert_eq!(w_bf16, w_snap);
    assert_eq!(st.v1, v1_snap);
    assert_eq!(st.m_e4m3, m_snap);

    // Same exact freeze inside the declarative SSA graph for lr == 0, lr = -1, lr = NaN, lr = +Inf, is_fin = 0
    let specs = vec![
        ParamSpec { name: "w".into(), shape: vec![2, 4], dtype: DType::BF16, role: ParamRole::Matrix2D, kahan: true },
        ParamSpec { name: "norm".into(), shape: vec![4], dtype: DType::F32, role: ParamRole::NormGain1D, kahan: false },
    ];
    let built = build_verifopt_step_graph(&specs, GraphOptHyperparams::default());
    let opt = optimize_graph(&built.graph);
    let p_w: Vec<f32> = (0..8).map(|i| bf16_to_f32(f32_to_bf16_rne(0.1 * (i as f32 + 1.0)))).collect();
    let p_n = vec![0.20f32, 0.30, 0.90, 1.10]; // includes values < 0.40 to test norm barrier is gated!
    let m_w = vec![0.05f32; 8];
    let m_n = vec![-0.02f32; 4];
    let v_w = vec![0.01f32; 8];
    let v_n = vec![0.02f32; 4];
    let c_w = vec![bf16_to_f32(f32_to_bf16_rne(1e-4)); 8];
    let step = vec![3.0f32];
    let g_w = vec![0.5f32; 8];
    let g_n = vec![0.2f32; 4];

    for &(lr, fin) in &[(0.0f32, 1.0f32), (-1e-3, 1.0), (f32::NAN, 1.0), (f32::INFINITY, 1.0), (1e-3, 0.0), (1e-3, f32::NAN)] {
        let args = vec![
            p_w.clone(), p_n.clone(), m_w.clone(), m_n.clone(), v_w.clone(), v_n.clone(),
            c_w.clone(), step.clone(), g_w.clone(), g_n.clone(), vec![lr], vec![fin],
        ];
        for g in [&built.graph, &opt] {
            let outs = eval_graph_f32(g, &args).unwrap();
            assert_eq!(outs[0], p_w, "p_w mutated for lr={lr}, fin={fin}");
            assert_eq!(outs[1], p_n, "p_n mutated for lr={lr}, fin={fin}");
            assert_eq!(outs[2], m_w, "m_w mutated for lr={lr}, fin={fin}");
            assert_eq!(outs[3], m_n, "m_n mutated for lr={lr}, fin={fin}");
            assert_eq!(outs[4], v_w, "v_w mutated for lr={lr}, fin={fin}");
            assert_eq!(outs[5], v_n, "v_n mutated for lr={lr}, fin={fin}");
            assert_eq!(outs[6], c_w, "c_w mutated for lr={lr}, fin={fin}");
            assert_eq!(outs[7], step, "step mutated for lr={lr}, fin={fin}");
        }
    }
}

#[test]
fn test_extreme_gradients_tiny_and_huge_finite_and_no_subnormals() {
    let (rows, cols) = (8usize, 64usize);
    let n = rows * cols;
    let cfg = VerifOptConfig { eps: 0.0, ..Default::default() }; // force 1e-16 floor check
    for &g_scale in &[1e-20f32, 1e-35, 1e12, -1e12] {
        let g_f32 = vec![g_scale; n];
        let mut r_obs = vec![0.0f32; rows];
        let mut c_obs = vec![0.0f32; cols];
        let sq = grad_moments_matrix_f32_impl(&g_f32, &mut r_obs, &mut c_obs, 1, rows, cols);
        let sc = compute_step_scalars(0, 1.0, sq, true, &cfg);
        assert_eq!(sc.is_fin, 1);
        assert!(sc.eps_fold >= 1e-16, "eps floor violated: {}", sc.eps_fold);

        let mut w_bf16: Vec<u16> = (0..n).map(|i| f32_to_bf16_rne(((i as f32) * 0.07).sin() * 0.1)).collect();
        let mut st = VerifOptMatrixState::new(1, rows, cols, true, false, false);
        step_matrix_bf16_inplace_impl(
            &mut w_bf16, GradSource::F32(&g_f32), None, &mut st.m_e4m3, &mut st.m_e8m0,
            &mut st.v1, &mut st.v2, &r_obs, &c_obs, 1, rows, cols,
            cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, true, 13, true,
        );
        for &b in &w_bf16 {
            assert!(!bf16_is_subnormal(b), "BF16 subnormal leaked at g_scale={g_scale}");
            assert!(bf16_to_f32(b).is_finite(), "non-finite BF16 at g_scale={g_scale}");
        }
        for &q in &st.m_e4m3 {
            assert_ne!(q & 0x7F, 0x7F, "E4M3FN NaN leaked in momentum at g_scale={g_scale}");
        }
    }
}

#[test]
fn test_grad_moments_parallel_parity_bf16_f32_mxfp8() {
    // Exercise both serial (< min_rows*2) and parallel (512x512) paths against sequential f64 reference
    for &(rows, cols) in &[(7usize, 35usize), (512usize, 512usize)] {
        let n = rows * cols;
        let nb = (cols + 31) / 32;
        let g_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).sin() * 0.3).collect();
        let g_bf16: Vec<u16> = g_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let mut g_q = vec![0u8; n];
        let mut g_s = vec![127u8; rows * nb];
        mxfp8_pack_f32_impl(&g_f32, rows, cols, false, 0, 0, &mut g_q, &mut g_s);

        let check = |vals: &[f32], sq: f64, r_obs: &[f32], c_obs: &[f32]| {
            let mut ref_sq = 0.0f64;
            let mut ref_c = vec![0.0f64; cols];
            for r in 0..rows {
                let mut rs = 0.0f64;
                for c in 0..cols {
                    let v = vals[r * cols + c] as f64;
                    let v2 = v * v;
                    rs += v2;
                    ref_c[c] += v2;
                }
                let exp_r = (rs / cols as f64) as f32;
                assert!((r_obs[r] - exp_r).abs() <= 1e-6 * exp_r.abs().max(1.0));
                ref_sq += rs;
            }
            assert!((sq - ref_sq).abs() <= 1e-9 * ref_sq.abs().max(1.0));
            for c in 0..cols {
                let exp_c = (ref_c[c] / rows as f64) as f32;
                assert!((c_obs[c] - exp_c).abs() <= 1e-6 * exp_c.abs().max(1.0));
            }
        };

        let (mut ro, mut co) = (vec![0.0f32; rows], vec![0.0f32; cols]);
        let sq_f = grad_moments_matrix_f32_impl(&g_f32, &mut ro, &mut co, 1, rows, cols);
        check(&g_f32, sq_f, &ro, &co);

        let bf_vals: Vec<f32> = g_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let sq_b = grad_moments_matrix_bf16_impl(&g_bf16, &mut ro, &mut co, 1, rows, cols);
        check(&bf_vals, sq_b, &ro, &co);

        let mut mx_vals = vec![0.0f32; n];
        for r in 0..rows {
            for b in 0..nb {
                let sc = e8m0_to_f32(g_s[r * nb + b].clamp(1, 253));
                for c in (b * 32)..((b + 1) * 32).min(cols) {
                    mx_vals[r * cols + c] = E4M3FN_LUT[g_q[r * cols + c] as usize] * sc;
                }
            }
        }
        let sq_m = grad_moments_matrix_mxfp8_impl(&g_q, &g_s, &mut ro, &mut co, 1, rows, cols);
        check(&mx_vals, sq_m, &ro, &co);
    }
}

#[test]
fn test_declarative_graph_opt_and_direct_kernel_parity_f32_and_bf16_kahan() {
    let specs = vec![
        ParamSpec { name: "w_f32".into(), shape: vec![4, 8], dtype: DType::F32, role: ParamRole::Matrix2D, kahan: false },
        ParamSpec { name: "w_bf16".into(), shape: vec![4, 8], dtype: DType::BF16, role: ParamRole::Matrix2D, kahan: true },
        ParamSpec { name: "norm".into(), shape: vec![8], dtype: DType::F32, role: ParamRole::NormGain1D, kahan: false },
        ParamSpec { name: "emb".into(), shape: vec![8], dtype: DType::F32, role: ParamRole::NoDecay, kahan: false },
    ];
    let hp = GraphOptHyperparams::default();
    let built = build_verifopt_step_graph(&specs, hp);
    let opt = optimize_graph(&built.graph);
    assert!(opt.nodes.len() < built.graph.nodes.len(), "optimize_graph must eliminate redundant nodes");
    assert_eq!(built.aliases.len(), 14); // 4p + 4m + 4v + 1c + 1step

    // Initial state
    let mut g_state_raw: Vec<Vec<f32>> = vec![
        (0..32).map(|i| ((i as f32) * 0.21).sin() * 0.5).collect(),
        (0..32).map(|i| bf16_to_f32(f32_to_bf16_rne(((i as f32) * 0.37).cos() * 0.5))).collect(),
        vec![0.35, 0.39, 0.41, 0.50, 0.90, 1.0, 1.05, 1.20], // triggers smooth C^1 barrier below 0.40
        (0..8).map(|i| (i as f32 - 3.5) * 0.2).collect(),
        vec![0.0f32; 32],
        vec![0.0f32; 32],
        vec![0.0f32; 8],
        vec![0.0f32; 8],
        vec![0.0f32; 32],
        vec![0.0f32; 32],
        vec![0.0f32; 8],
        vec![0.0f32; 8],
        vec![0.0f32; 32], // kahan c for w_bf16
        vec![0.0f32],     // opt.step
    ];
    let mut g_state_opt = g_state_raw.clone();

    // Direct pure-Rust fused kernel state
    let mut d_w0 = g_state_raw[0].clone();
    let mut d_w1 = g_state_raw[1].clone();
    let mut d_w2 = g_state_raw[2].clone();
    let mut d_w3 = g_state_raw[3].clone();
    let mut d_m0 = g_state_raw[4].clone();
    let mut d_m1 = g_state_raw[5].clone();
    let mut d_m2 = g_state_raw[6].clone();
    let mut d_m3 = g_state_raw[7].clone();
    let mut d_v0 = g_state_raw[8].clone();
    let mut d_v1 = g_state_raw[9].clone();
    let mut d_v2 = g_state_raw[10].clone();
    let mut d_v3 = g_state_raw[11].clone();
    let mut d_c1 = g_state_raw[12].clone();
    let mut d_s0 = 0.0f32;
    let mut d_s1 = 0.0f32;
    let mut d_s2 = 0.0f32;
    let mut d_s3 = 0.0f32;

    for t in 0..10 {
        let lr = 5e-4f32;
        let g0: Vec<f32> = (0..32).map(|i| (((i + t * 5) as f32) * 0.27).cos() * 0.15).collect();
        let g1: Vec<f32> = (0..32).map(|i| bf16_to_f32(f32_to_bf16_rne((((i + t * 3) as f32) * 0.19).sin() * 0.12))).collect();
        let g2: Vec<f32> = (0..8).map(|i| if i < 2 { 2.5 } else { (((i + t) as f32) * 0.4).sin() * 0.1 }).collect();
        let g3: Vec<f32> = (0..8).map(|i| (((i + t * 7) as f32) * 0.33).cos() * 0.2).collect();

        let mut args_raw = g_state_raw.clone();
        args_raw.extend([g0.clone(), g1.clone(), g2.clone(), g3.clone(), vec![lr], vec![1.0]]);
        g_state_raw = eval_graph_f32(&built.graph, &args_raw).unwrap();

        let mut args_opt = g_state_opt.clone();
        args_opt.extend([g0.clone(), g1.clone(), g2.clone(), g3.clone(), vec![lr], vec![1.0]]);
        g_state_opt = eval_graph_f32(&opt, &args_opt).unwrap();

        step_verifopt_adamw_cautious_f32_inplace(&mut d_w0, &g0, &mut d_m0, &mut d_v0, None, &mut d_s0, lr, ParamRole::Matrix2D, hp, true, false);
        step_verifopt_adamw_cautious_f32_inplace(&mut d_w1, &g1, &mut d_m1, &mut d_v1, Some(&mut d_c1), &mut d_s1, lr, ParamRole::Matrix2D, hp, true, true);
        step_verifopt_adamw_cautious_f32_inplace(&mut d_w2, &g2, &mut d_m2, &mut d_v2, None, &mut d_s2, lr, ParamRole::NormGain1D, hp, true, false);
        step_verifopt_adamw_cautious_f32_inplace(&mut d_w3, &g3, &mut d_m3, &mut d_v3, None, &mut d_s3, lr, ParamRole::NoDecay, hp, true, false);
    }

    // 1. Raw graph vs Optimized graph: exact parity
    for (i, (a, b)) in g_state_raw.iter().zip(&g_state_opt).enumerate() {
        let max_d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-6, "raw vs opt mismatch at out[{i}]: {max_d}");
    }
    // 2. Optimized graph vs Direct pure-Rust fused kernel: < 1e-6 parity
    let direct_outs: [&[f32]; 13] = [
        &d_w0, &d_w1, &d_w2, &d_w3, &d_m0, &d_m1, &d_m2, &d_m3, &d_v0, &d_v1, &d_v2, &d_v3, &d_c1,
    ];
    for (i, direct) in direct_outs.iter().enumerate() {
        let max_d = g_state_opt[i].iter().zip(*direct).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-6, "graph vs direct mismatch at out[{i}]: {max_d}");
    }
    assert_eq!(g_state_opt[13][0], 10.0);
    // 3. Smooth C^1 RMSNorm lower barrier strictly keeps all norm gains > 0.25!
    assert!(d_w2.iter().all(|&x| x > 0.25 && x.is_finite()), "norm barrier violated: {d_w2:?}");
}

#[test]
fn test_kahan_bf16_vs_f32_small_update_precision() {
    // At lr=1e-4, naive RNE BF16 stalls completely on |w| ~ 1.0 (ULP = 1/128 = 7.8e-3),
    // whereas Kahan BF16 matches F32 trajectory closely!
    let hp = GraphOptHyperparams { weight_decay: 0.0, ..Default::default() };
    let mut w_f32 = vec![1.0f32; 16];
    let mut m_f32 = vec![0.0f32; 16];
    let mut v_f32 = vec![0.0f32; 16];
    let mut s_f32 = 0.0f32;

    let mut w_k = vec![1.0f32; 16];
    let mut c_k = vec![0.0f32; 16];
    let mut m_k = vec![0.0f32; 16];
    let mut v_k = vec![0.0f32; 16];
    let mut s_k = 0.0f32;

    let g = vec![0.25f32; 16];
    for _ in 0..200 {
        step_verifopt_adamw_cautious_f32_inplace(&mut w_f32, &g, &mut m_f32, &mut v_f32, None, &mut s_f32, 1e-4, ParamRole::NoDecay, hp, true, false);
        step_verifopt_adamw_cautious_f32_inplace(&mut w_k, &g, &mut m_k, &mut v_k, Some(&mut c_k), &mut s_k, 1e-4, ParamRole::NoDecay, hp, true, true);
    }
    let recon_k = w_k[0] + c_k[0];
    assert!((recon_k - w_f32[0]).abs() < 2e-4, "Kahan BF16 drifted from F32: kahan={recon_k}, f32={}", w_f32[0]);
    assert!(w_k[0] < 0.99, "Kahan BF16 must not stall: {}", w_k[0]);
}

#[test]
fn test_graph_nan_preserving_optimization_never_folds_x_mul_zero() {
    let mut g = Graph::new();
    let x = g.arg("x", vec![4], DType::F32, false);
    let zero = g.const_f32(0.0, vec![4], DType::F32);
    let one = g.const_f32(1.0, vec![4], DType::F32);
    let p0 = g.add(x, zero);
    let p1 = g.mul(p0, one);
    let y = g.mul(p1, zero);
    g.outputs = vec![y];
    let opt = optimize_graph(&g);
    let inp = vec![vec![1.0f32, -2.0, f32::NAN, f32::INFINITY]];
    let r_raw = eval_graph_f32(&g, &inp).unwrap();
    let r_opt = eval_graph_f32(&opt, &inp).unwrap();
    assert!(r_raw[0][2].is_nan() && r_opt[0][2].is_nan(), "NaN erased by x * 0 folding!");
    assert!(r_raw[0][3].is_nan() && r_opt[0][3].is_nan(), "Inf * 0 must stay NaN!");
}

#[test]
fn test_graph_symbolic_ad_finite_difference_parity() {
    let mut g = Graph::new();
    let x = g.arg("x", vec![2, 3], DType::F32, true);
    let s = g.arg("s", vec![3], DType::F32, true);
    let sb = g.broadcast_in_dim(s, vec![2, 3], vec![1]);
    let xs = g.mul(x, sb);
    let sq = g.mul(xs, xs);
    let c1 = g.const_f32(1.5, vec![2, 3], DType::F32);
    let sp = g.add(sq, c1);
    let rs = g.rsqrt(sp);
    let ex = g.exp(rs);
    let sum1 = g.reduce_sum(ex, 1, false);
    let loss = g.reduce_sum(sum1, 0, false);

    let grads = differentiate(&mut g, loss, &[x, s]);
    g.outputs = vec![loss, grads[0], grads[1]];
    let opt = optimize_graph(&g);

    let mut args = vec![
        vec![0.4f32, -0.7, 0.25, -0.3, 0.9, -0.5],
        vec![1.2f32, 0.8, -0.6],
    ];
    let outs = eval_graph_f32(&opt, &args).unwrap();
    let eps = 1e-3f32;
    for pi in 0..2 {
        for k in 0..args[pi].len() {
            let orig = args[pi][k];
            args[pi][k] = orig + eps;
            let lp = eval_graph_f32(&opt, &args).unwrap()[0][0];
            args[pi][k] = orig - eps;
            let lm = eval_graph_f32(&opt, &args).unwrap()[0][0];
            args[pi][k] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (outs[1 + pi][k] - fd).abs() < 1e-3,
                "AD mismatch param={pi} idx={k}: sym={} fd={fd}",
                outs[1 + pi][k]
            );
        }
    }
}

#[test]
fn test_stablehlo_mlir_emission_and_c_abi_contracts() {
    // 1. Valid BF16 + Kahan Matrix2D StableHLO emission via C-ABI
    let mut buf = vec![0i8; 32768];
    let mut written = 0usize;
    let rc = unsafe {
        verifopt_train::verifopt_train_emit_stablehlo_step(
            64, 128, 1, 1, 0, 0.90, 0.95, 0.10, 1e-16, buf.as_mut_ptr(), buf.len(), &mut written,
        )
    };
    assert_eq!(rc, 0);
    assert!(written > 200);
    let mlir = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
    assert!(mlir.contains("module @verifopt"));
    assert!(mlir.contains("func.func public @verifopt_step"));
    assert!(mlir.contains("{tf.aliasing_output = 0 : i32}"));
    assert!(mlir.contains("{tf.aliasing_output = 4 : i32}")); // p, m, v, c, step all donated!
    assert!(mlir.contains("tensor<64x128xbf16>"));
    assert!(mlir.contains("stablehlo.rsqrt"));
    assert!(mlir.contains("stablehlo.exponential"));

    // 2. NormGain1D role emits C^1 barrier ops & 1D tensor type when cols == 0
    let rc_n = unsafe {
        verifopt_train::verifopt_train_emit_stablehlo_step(
            128, 0, 0, 0, 1, 0.90, 0.95, 0.10, 1e-16, buf.as_mut_ptr(), buf.len(), &mut written,
        )
    };
    assert_eq!(rc_n, 0);
    let mlir_n = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
    assert!(mlir_n.contains("tensor<128xf32>"));
    assert!(mlir_n.contains("dense<4.00000006e-1>") || mlir_n.contains("4.00000006e-1") || mlir_n.contains("0.4"));

    // 3. Default-RED C-ABI validation: null buf, zero rows, bad role, NaN beta, small buf truncation
    assert_eq!(unsafe { verifopt_train::verifopt_train_emit_stablehlo_step(8, 8, 0, 0, 0, 0.9, 0.95, 0.1, 1e-16, std::ptr::null_mut(), 100, std::ptr::null_mut()) }, -1);
    assert_eq!(unsafe { verifopt_train::verifopt_train_emit_stablehlo_step(0, 8, 0, 0, 0, 0.9, 0.95, 0.1, 1e-16, buf.as_mut_ptr(), buf.len(), std::ptr::null_mut()) }, -1);
    assert_eq!(unsafe { verifopt_train::verifopt_train_emit_stablehlo_step(8, 8, 0, 0, 99, 0.9, 0.95, 0.1, 1e-16, buf.as_mut_ptr(), buf.len(), std::ptr::null_mut()) }, -1);
    assert_eq!(unsafe { verifopt_train::verifopt_train_emit_stablehlo_step(8, 8, 0, 0, 0, f32::NAN, 0.95, 0.1, 1e-16, buf.as_mut_ptr(), buf.len(), std::ptr::null_mut()) }, -2);
    assert_eq!(unsafe { verifopt_train::verifopt_train_emit_stablehlo_step(8, 8, 0, 0, 0, 1.0, 0.95, 0.1, 1e-16, buf.as_mut_ptr(), buf.len(), std::ptr::null_mut()) }, -2);
    let mut tiny = [0i8; 16];
    assert_eq!(unsafe { verifopt_train::verifopt_train_emit_stablehlo_step(8, 8, 0, 0, 0, 0.9, 0.95, 0.1, 1e-16, tiny.as_mut_ptr(), tiny.len(), &mut written) }, -3);
    assert!(written > 16);

    // 4. Null pointer guards on core train C-ABI entry points
    assert_eq!(unsafe { verifopt_train::verifopt_train_compute_step_scalars(0, 1.0, 1.0, 1, std::ptr::null(), std::ptr::null_mut()) }, -1);
    let mut s = 0usize;
    let mut e = 0usize;
    let mut rps = 0usize;
    assert_eq!(unsafe { verifopt_train::verifopt_train_zero1_shard_range(100, 4, 2, &mut s, &mut e, &mut rps) }, 0);
    assert_eq!((s, e, rps), (50, 75, 25));

    // Also verify emit_stablehlo_with_aliasing directly on empty-alias graph
    let mut g = Graph::new();
    let a = g.arg("a", vec![4], DType::F32, false);
    let b = g.arg("b", vec![4], DType::F32, false);
    let c = g.add(a, b);
    g.outputs = vec![c];
    let s_add = emit_stablehlo_with_aliasing(&g, "add4", &[]);
    assert!(s_add.contains("stablehlo.add %arg0, %arg1 : tensor<4xf32>"));
}

#[test]
fn test_compact_factored_graph_parity_and_stablehlo_reduction() {
    let specs = vec![
        CompactParamSpec {
            name: "w_compact".into(),
            shape: vec![4, 8],
            dtype: DType::BF16,
            m_dtype: DType::BF16,
            v_mode: SecondMomentMode::FactoredRowColF32,
            role: ParamRole::Matrix2D,
            kahan: true,
        },
        CompactParamSpec {
            name: "norm".into(),
            shape: vec![8],
            dtype: DType::F32,
            m_dtype: DType::F32,
            v_mode: SecondMomentMode::FactoredRowColF32, // 1D auto-falls back to FullF32
            role: ParamRole::NormGain1D,
            kahan: false,
        },
    ];
    // For a 4096x4096 matrix: m(BF16)=2B + v1/v2=0.002B + kahan(BF16)=2B = 4.002 B/p vs 8.0 B/p full F32 AdamW
    let big = CompactParamSpec {
        name: "big".into(),
        shape: vec![4096, 4096],
        dtype: DType::BF16,
        m_dtype: DType::BF16,
        v_mode: SecondMomentMode::FactoredRowColF32,
        role: ParamRole::Matrix2D,
        kahan: false,
    };
    assert!(big.state_bytes_per_param() < 2.01, "expected ~2.002 B/p, got {}", big.state_bytes_per_param());

    let hp = GraphOptHyperparams::default();
    let built = build_verifopt_compact_step_graph(&specs, hp);
    let opt = optimize_graph(&built.graph);
    assert!(opt.nodes.len() < built.graph.nodes.len());
    // Mutable args: 2 p + 2 m + (v1, v2, v_norm) + 1 c + 1 step = 9
    assert_eq!(built.aliases.len(), 9);

    let p0: Vec<f32> = (0..32).map(|i| bf16_to_f32(f32_to_bf16_rne(((i as f32) * 0.23).sin() * 0.5))).collect();
    let p1 = vec![0.36, 0.39, 0.42, 0.80, 0.95, 1.0, 1.05, 1.15];
    let mut state_opt: Vec<Vec<f32>> = vec![
        p0.clone(),
        p1.clone(),
        vec![0.0f32; 32],
        vec![0.0f32; 8],
        vec![1e-30f32; 4], // v1
        vec![1e-30f32; 8], // v2
        vec![0.0f32; 8],   // v_norm
        vec![0.0f32; 32],  // kahan c
        vec![0.0f32],      // step
    ];

    // 1. Default-RED freeze on lr == 0 / NaN / is_fin == 0
    for &(lr, fin) in &[(0.0f32, 1.0f32), (f32::NAN, 1.0), (1e-3, 0.0)] {
        let mut args = state_opt.clone();
        args.extend([vec![0.3f32; 32], vec![0.2f32; 8], vec![lr], vec![fin]]);
        let outs = eval_graph_f32(&opt, &args).unwrap();
        assert_eq!(outs, state_opt, "compact graph mutated on lr={lr}, fin={fin}");
    }

    // 2. Multi-step parity against direct pure-Rust fused kernel
    let mut d_w = p0.clone();
    let mut d_m = vec![0.0f32; 32];
    let mut d_v1 = vec![1e-30f32; 4];
    let mut d_v2 = vec![1e-30f32; 8];
    let mut d_c = vec![0.0f32; 32];
    let mut d_step = 0.0f32;
    for t in 0..12 {
        let lr = 5e-4f32;
        let g0: Vec<f32> = (0..32).map(|i| bf16_to_f32(f32_to_bf16_rne((((i + t * 5) as f32) * 0.19).cos() * 0.15))).collect();
        let g1: Vec<f32> = (0..8).map(|i| (((i + t * 3) as f32) * 0.31).sin() * 0.2).collect();
        let mut args = state_opt.clone();
        args.extend([g0.clone(), g1.clone(), vec![lr], vec![1.0]]);
        state_opt = eval_graph_f32(&opt, &args).unwrap();

        step_verifopt_compact_matrix_f32_inplace(
            &mut d_w, &g0, &mut d_m, &mut d_v1, &mut d_v2, Some(&mut d_c),
            &mut d_step, 4, 8, lr, ParamRole::Matrix2D, hp, true, true, true,
        );
    }
    for (label, a, b) in [
        ("w", &state_opt[0], &d_w),
        ("m", &state_opt[2], &d_m),
        ("v1", &state_opt[4], &d_v1),
        ("v2", &state_opt[5], &d_v2),
        ("c", &state_opt[7], &d_c),
    ] {
        let md = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(md < 1e-6, "compact graph vs direct kernel mismatch on {label}: {md}");
    }
    assert!(state_opt[1].iter().all(|&x| x > 0.25 && x.is_finite()));

    // 3. C-ABI StableHLO compact emitter + predicate deduplication check
    let mut buf = vec![0i8; 65536];
    let mut written = 0usize;
    let rc = unsafe {
        verifopt_train::verifopt_train_emit_stablehlo_compact_step(
            64, 128, 1, 1, 1, 1, 0, 0.90, 0.95, 0.10, 1e-16, buf.as_mut_ptr(), buf.len(), &mut written,
        )
    };
    assert_eq!(rc, 0);
    let mlir = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
    assert!(mlir.contains("func.func public @verifopt_compact_step"));
    assert!(mlir.contains("tensor<64xf32>"));
    assert!(mlir.contains("tensor<128xf32>"));
    assert!(mlir.contains("{tf.aliasing_output = 5 : i32}")); // p, m, v1, v2, c, step
    let n_sel = mlir.matches("stablehlo.select").count();
    let n_cmp = mlir.matches("stablehlo.compare GT").count();
    assert!(n_cmp < n_sel, "predicate cache should deduplicate compare GT ops: cmp={n_cmp}, sel={n_sel}");
}

#[test]
fn test_lowbit_1200_step_convergence_matches_fp32_without_drift() {
    // 1,200-step ill-conditioned quadratic minimization (32x64, cond ~ 50, small lr=4e-4):
    // Naive BF16 RNE stalls completely due to ULP truncation; VerifOpt low-bit modes match FP32!
    let (rows, cols) = (32usize, 64usize);
    let n = rows * cols;
    let steps = 1200usize;
    let lr = 8e-4f32;

    let w_init: Vec<f32> = (0..n).map(|i| 0.5 + ((i as f32) * 0.13).sin() * 0.4).collect();
    let w_target: Vec<f32> = (0..n).map(|i| 0.5 + ((i as f32) * 0.27).cos() * 0.25).collect();
    // Row/col anisotropic curvature (condition number ~ 50)
    let curv: Vec<f32> = (0..n)
        .map(|i| {
            let r = (i / cols) as f32 / (rows as f32);
            let c = (i % cols) as f32 / (cols as f32);
            0.2 + 4.8 * (0.5 * r + 0.5 * c)
        })
        .collect();
    let loss_fn = |w: &[f32]| -> f64 {
        w.iter()
            .zip(&w_target)
            .zip(&curv)
            .map(|((&wi, &wt), &k)| 0.5 * (k as f64) * ((wi - wt) as f64).powi(2))
            .sum::<f64>()
            / (n as f64)
    };
    let loss0 = loss_fn(&w_init);

    let cfg = VerifOptConfig {
        lr,
        min_lr: lr,
        warmup_steps: 1,
        total_steps: steps as i32,
        beta1: 0.90,
        beta2: 0.99,
        eps: 1e-8,
        weight_decay: 0.0,
        max_grad_norm: 100.0,
        tau_trust: 100.0,
        ..Default::default()
    };

    // 1. Full FP32 AdamW baseline (12.0 B/param)
    let mut w_fp32 = w_init.clone();
    let mut m_fp32 = vec![0.0f32; n];
    let mut v_fp32 = vec![0.0f32; n];
    for s in 1..=steps {
        let bc1 = 1.0 - cfg.beta1.powi(s as i32);
        let bc2 = 1.0 - cfg.beta2.powi(s as i32);
        let step_a = -lr * (bc2.sqrt() / bc1);
        let eps_f = cfg.eps * bc2.sqrt();
        for i in 0..n {
            let g = curv[i] * (w_fp32[i] - w_target[i]);
            m_fp32[i] = cfg.beta1 * m_fp32[i] + (1.0 - cfg.beta1) * g;
            v_fp32[i] = cfg.beta2 * v_fp32[i] + (1.0 - cfg.beta2) * g * g;
            w_fp32[i] += step_a * (m_fp32[i] / (v_fp32[i].sqrt() + eps_f));
        }
    }
    let loss_fp32 = loss_fn(&w_fp32);

    // 2. Naive BF16 RNE (no Kahan, no SR) — expected to stall at high loss!
    let mut w_naive: Vec<u16> = w_init.iter().map(|&x| f32_to_bf16_rne(x)).collect();
    let mut m_naive = vec![0.0f32; n];
    let mut v_naive = vec![0.0f32; n];
    for s in 1..=steps {
        let bc1 = 1.0 - cfg.beta1.powi(s as i32);
        let bc2 = 1.0 - cfg.beta2.powi(s as i32);
        let step_a = -lr * (bc2.sqrt() / bc1);
        let eps_f = cfg.eps * bc2.sqrt();
        for i in 0..n {
            let wf = bf16_to_f32(w_naive[i]);
            let g = curv[i] * (wf - w_target[i]);
            m_naive[i] = cfg.beta1 * m_naive[i] + (1.0 - cfg.beta1) * g;
            v_naive[i] = cfg.beta2 * v_naive[i] + (1.0 - cfg.beta2) * g * g;
            w_naive[i] = f32_to_bf16_rne(wf + step_a * (m_naive[i] / (v_naive[i].sqrt() + eps_f)));
        }
    }
    let w_naive_f: Vec<f32> = w_naive.iter().map(|&b| bf16_to_f32(b)).collect();
    let loss_naive = loss_fn(&w_naive_f);

    // 3. VerifOpt BF16 + Kahan-24bit + MXFP8 momentum + Factored v1/v2 (~5.09 B/param vs 12 B/p)
    let mut w_kh_mx: Vec<u16> = w_init.iter().map(|&x| f32_to_bf16_rne(x)).collect();
    let mut st_kh_mx = VerifOptMatrixState::new(1, rows, cols, true, true, false);
    let mut r_obs = vec![0.0f32; rows];
    let mut c_obs = vec![0.0f32; cols];
    let mut g_buf = vec![0.0f32; n];
    let mut ema = 10.0f32;
    for s in 0..steps {
        for i in 0..n {
            let wf = bf16_to_f32(w_kh_mx[i]);
            g_buf[i] = curv[i] * (wf - w_target[i]);
        }
        let sq = grad_moments_matrix_f32_impl(&g_buf, &mut r_obs, &mut c_obs, 1, rows, cols);
        let sc = compute_step_scalars(s as i32, ema, sq, true, &cfg);
        ema = sc.grad_norm_ema;
        step_matrix_bf16_inplace_impl(
            &mut w_kh_mx, GradSource::F32(&g_buf), Some(&mut st_kh_mx.kahan_c),
            &mut st_kh_mx.m_e4m3, &mut st_kh_mx.m_e8m0, &mut st_kh_mx.v1, &mut st_kh_mx.v2,
            &r_obs, &c_obs, 1, rows, cols, cfg.beta1, cfg.beta2,
            sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, false, 100 + s as u32, true,
        );
    }
    let w_kh_mx_f: Vec<f32> = w_kh_mx.iter().map(|&b| bf16_to_f32(b)).collect();
    let loss_kh_mx = loss_fn(&w_kh_mx_f);

    // 4. VerifOpt BF16 + SR-BF16 (0-byte Kahan) + MXFP8 momentum + Factored v1/v2 (~3.09 B/param vs 12 B/p)
    let mut w_sr_mx: Vec<u16> = w_init.iter().map(|&x| f32_to_bf16_rne(x)).collect();
    let mut st_sr_mx = VerifOptMatrixState::new(1, rows, cols, true, false, false);
    ema = 10.0;
    for s in 0..steps {
        for i in 0..n {
            g_buf[i] = curv[i] * (bf16_to_f32(w_sr_mx[i]) - w_target[i]);
        }
        let sq = grad_moments_matrix_f32_impl(&g_buf, &mut r_obs, &mut c_obs, 1, rows, cols);
        let sc = compute_step_scalars(s as i32, ema, sq, true, &cfg);
        ema = sc.grad_norm_ema;
        step_matrix_bf16_inplace_impl(
            &mut w_sr_mx, GradSource::F32(&g_buf), None,
            &mut st_sr_mx.m_e4m3, &mut st_sr_mx.m_e8m0, &mut st_sr_mx.v1, &mut st_sr_mx.v2,
            &r_obs, &c_obs, 1, rows, cols, cfg.beta1, cfg.beta2,
            sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, false, 5000 + s as u32, true,
        );
    }
    let w_sr_mx_f: Vec<f32> = w_sr_mx.iter().map(|&b| bf16_to_f32(b)).collect();
    let loss_sr_mx = loss_fn(&w_sr_mx_f);

    // 5. VerifOpt BF16 + Kahan-24bit + BF16 momentum + Factored v1/v2 (~6.09 B/param)
    let mut w_kh_bf: Vec<u16> = w_init.iter().map(|&x| f32_to_bf16_rne(x)).collect();
    let mut st_kh_bf = VerifOptMatrixState::new(1, rows, cols, false, true, false);
    ema = 10.0;
    for s in 0..steps {
        for i in 0..n {
            g_buf[i] = curv[i] * (bf16_to_f32(w_kh_bf[i]) - w_target[i]);
        }
        let sq = grad_moments_matrix_f32_impl(&g_buf, &mut r_obs, &mut c_obs, 1, rows, cols);
        let sc = compute_step_scalars(s as i32, ema, sq, true, &cfg);
        ema = sc.grad_norm_ema;
        step_matrix_bf16_mbf16_inplace_impl(
            &mut w_kh_bf, GradSource::F32(&g_buf), Some(&mut st_kh_bf.kahan_c),
            &mut st_kh_bf.m_bf16, &mut st_kh_bf.v1, &mut st_kh_bf.v2,
            &r_obs, &c_obs, 1, rows, cols, cfg.beta1, cfg.beta2,
            sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, false, 9000 + s as u32, true,
        );
    }
    let w_kh_bf_f: Vec<f32> = w_kh_bf.iter().map(|&b| bf16_to_f32(b)).collect();
    let loss_kh_bf = loss_fn(&w_kh_bf_f);

    // 6. Compact SSA-equivalent Cautious BF16 + Kahan-24bit + BF16 momentum + Factored v1/v2
    let mut w_cs = w_init.iter().map(|&x| bf16_to_f32(f32_to_bf16_rne(x))).collect::<Vec<_>>();
    let mut c_cs = vec![0.0f32; n];
    let mut m_cs = vec![0.0f32; n];
    let mut v1_cs = vec![1e-30f32; rows];
    let mut v2_cs = vec![1e-30f32; cols];
    let mut s_cs = 0.0f32;
    let hp_cs = GraphOptHyperparams { beta1: 0.90, beta2: 0.99, weight_decay: 0.0, eps: 1e-8 };
    for _ in 0..steps {
        for i in 0..n {
            g_buf[i] = curv[i] * (w_cs[i] - w_target[i]);
        }
        step_verifopt_compact_matrix_f32_inplace(
            &mut w_cs, &g_buf, &mut m_cs, &mut v1_cs, &mut v2_cs, Some(&mut c_cs),
            &mut s_cs, rows, cols, lr, ParamRole::NoDecay, hp_cs, true, true, true,
        );
    }
    let loss_cs = loss_fn(&w_cs);

    // Verify all low-bit weights are finite and subnormal-free
    for &b in w_kh_mx.iter().chain(w_sr_mx.iter()).chain(w_kh_bf.iter()) {
        assert!(!bf16_is_subnormal(b), "BF16 subnormal leaked: {b:#06x}");
        assert!(bf16_to_f32(b).is_finite());
    }

    // Memory footprint assertions (weights + optimizer state)
    let bpp_kh_mx = (2 * n + st_kh_mx.state_bytes()) as f64 / (n as f64);
    let bpp_sr_mx = (2 * n + st_sr_mx.state_bytes()) as f64 / (n as f64);
    assert!(bpp_kh_mx < 5.3, "Kahan+MXFP8+Factored B/p too high: {bpp_kh_mx}");
    assert!(bpp_sr_mx < 3.3, "SR+MXFP8+Factored B/p too high: {bpp_sr_mx}");

    eprintln!(
        "[1200-step low-bit parity] init={loss0:.5} | FP32(12B/p)={loss_fp32:.6} | NaiveBF16={loss_naive:.5} | Kahan+MXFP8({bpp_kh_mx:.2}B/p)={loss_kh_mx:.6} | SR+MXFP8({bpp_sr_mx:.2}B/p)={loss_sr_mx:.6} | Kahan+BF16m={loss_kh_bf:.6} | CompactSSA={loss_cs:.6}"
    );

    // Convergence assertions: naive BF16 stalls, while all VerifOpt low-bit modes reach FP32 level!
    assert!(loss_naive > loss0 * 0.5, "test problem should expose naive BF16 RNE stalling: {loss0} -> {loss_naive}");
    assert!(loss_fp32 < 1e-4, "FP32 baseline should converge: {loss_fp32}");
    assert!(loss_kh_mx < 5e-4 && loss_kh_mx < loss_naive * 0.01, "Kahan+MXFP8 failed: {loss_kh_mx} vs fp32={loss_fp32}, naive={loss_naive}");
    assert!(loss_sr_mx < 5e-4 && loss_sr_mx < loss_naive * 0.01, "SR+MXFP8 failed: {loss_sr_mx} vs fp32={loss_fp32}, naive={loss_naive}");
    assert!(loss_kh_bf < 5e-4 && loss_kh_bf < loss_naive * 0.01, "Kahan+BF16m failed: {loss_kh_bf} vs fp32={loss_fp32}, naive={loss_naive}");
    assert!(loss_cs < 5e-4 && loss_cs < loss_naive * 0.01, "Compact Cautious SSA failed: {loss_cs} vs fp32={loss_fp32}, naive={loss_naive}");
}
