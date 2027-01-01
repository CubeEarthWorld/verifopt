//! Unified Zero-Dependency Native VerifOpt CLI (`verifopt`).
//!
//! Subcommands:
//!   - `sysinfo [--json]`
//!   - `inspect <path> [--json]`
//!   - `optimize --src <p> --out <p> [--level 0..4] [--dynamic-quant off|pareto|synergy] [--target-bpw F] [--imatrix <p>] [--verify-mode strict|off] [--json]`
//!   - `verify --src <p> --dst <p> [--mode auto|disk-exact|disk-quant|witness] [--spec <p>] [--vcert <p>] [--imatrix <p>] [--threads N] [--json]`
//!   - `density --src <p> [--out <p>] [--json]`
//!   - `train-selftest [--json]`
//!   - `train-bench [--steps N] [--hidden D] [--mxfp8-resident] [--json]`
//!   - `train-density --src <p.npz|.safetensors|.vopt> [--out <p>] [--json]`
//!   - `train-graph [--rows R] [--cols C] [--bf16] [--kahan] [--role matrix|norm|nodecay]`

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use verifopt_core::numerics::{
    bf16_is_subnormal, bf16_to_f32, f32_to_bf16_rne, mxfp8_quantize_impl, num_threads, ABI_VERSION,
};
use verifopt_inference::pipeline::{inspect_model, optimize_density_model, optimize_model, OptimizeOptions};
use verifopt_inference::sysinfo::{get_sysinfo, sysinfo_to_json};
use verifopt_inference::verifier::verify_auto;
use verifopt_inference::WHY3_VALID_VCS_CURRENT;
use verifopt_train::density::{compact_swiglu_checkpoint, prune_dead_swiglu_f32};
use verifopt_train::engine::{
    compute_step_scalars, grad_moments_matrix_bf16_impl, grad_moments_matrix_f32_impl,
    step_matrix_bf16_inplace_impl, step_matrix_mxfp8_resident_inplace_impl, GradSource,
    Mxfp8GradAccum, VerifOptConfig, VerifOptMatrixState, VerifOptMxfp8MatrixState,
};
use verifopt_train::graph::{
    build_verifopt_step_graph, emit_stablehlo_with_aliasing, optimize_graph, DType,
    GraphOptHyperparams, ParamRole, ParamSpec,
};

fn usage() {
    eprintln!(
        "VerifOpt v0.1.0 (Native Rust + C-ABI, 0 External Crates)\n\
         Usage:\n\
           verifopt sysinfo [--json]\n\
           verifopt inspect <path> [--json]\n\
           verifopt optimize --src <p> --out <p> [--level 0..4] [--dynamic-quant off|pareto|synergy] [--target-bpw F] [--imatrix <p>] [--verify-mode strict|off] [--json]\n\
           verifopt verify --src <p> --dst <p> [--mode auto|disk-exact|disk-quant|witness] [--spec <p>] [--vcert <p>] [--imatrix <p>] [--threads N] [--json]\n\
           verifopt density --src <p> [--out <p>] [--json]\n\
           verifopt train-selftest [--json]\n\
           verifopt train-bench [--steps N] [--hidden D] [--mxfp8-resident] [--json]\n\
           verifopt train-density --src <p.npz|.safetensors|.vopt> [--out <p>] [--json]\n\
           verifopt train-graph [--rows R] [--cols C] [--bf16] [--kahan] [--role matrix|norm|nodecay]"
    );
}

fn flag_val<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].as_str())
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn cmd_sysinfo(args: &[String]) -> ExitCode {
    let info = get_sysinfo(WHY3_VALID_VCS_CURRENT);
    let cwd = env::current_dir().ok();
    if has_flag(args, "--json") {
        println!("{}", sysinfo_to_json(&info, cwd.as_deref()));
    } else {
        println!(
            "VerifOpt v0.1.0 (Rust + C-ABI v{}) | OS: {} {} | CPU: {} logical cores | RAM: {:.2}/{:.2} GB",
            info.abi_version, info.os_name, info.arch, info.cpu_logical_cores, info.ram_avail_gb, info.ram_total_gb
        );
        println!(
            "Why3 Formal Proofs: {} Valid (0 Axioms) | Zero-TCB Rust Verifier: built-in",
            info.why3_valid_vcs
        );
    }
    ExitCode::SUCCESS
}

fn cmd_inspect(args: &[String]) -> ExitCode {
    let Some(target) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("inspect requires <path>");
        return ExitCode::from(2);
    };
    match inspect_model(Path::new(target)) {
        Ok(rep) => {
            if has_flag(args, "--json") {
                println!("{}", rep.json);
            } else {
                println!(
                    "Model: {} [{}] ({}, {:.2} MiB) | Arch: {} ({}L, {} tensors, {:.4}B params) | Quantized={} ({:.3} bpw) | Rec Level={}",
                    rep.name, rep.modality, rep.format, rep.file_size_bytes as f64 / (1024.0 * 1024.0),
                    rep.architecture, rep.n_layers, rep.n_tensors, rep.param_count as f64 / 1e9,
                    rep.is_quantized, rep.avg_bpw, rep.recommended_level
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("inspect error: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_optimize(args: &[String]) -> ExitCode {
    let (Some(src), Some(out)) = (flag_val(args, "--src"), flag_val(args, "--out")) else {
        eprintln!("optimize requires --src <path> --out <path>");
        return ExitCode::from(2);
    };
    let level = match flag_val(args, "--level").unwrap_or("2") {
        "0" | "lossless" => 0,
        "1" | "accuracy" => 1,
        "2" | "speedbal" => 2,
        "3" | "turbo" => 3,
        "4" | "ultra" => 4,
        other => other.parse().unwrap_or(2),
    };
    let opts = OptimizeOptions {
        src_path: PathBuf::from(src),
        dst_path: PathBuf::from(out),
        level,
        dynamic_quant: flag_val(args, "--dynamic-quant").unwrap_or("off").to_string(),
        target_bpw: flag_val(args, "--target-bpw").and_then(|s| s.parse::<f64>().ok()),
        imatrix_path: flag_val(args, "--imatrix").map(PathBuf::from),
        spec_out: flag_val(args, "--spec-out").map(PathBuf::from),
        verify_strict: flag_val(args, "--verify-mode").unwrap_or("strict") != "off",
        alignment: flag_val(args, "--alignment").and_then(|s| s.parse().ok()).unwrap_or(256),
        ..Default::default()
    };
    match optimize_model(&opts) {
        Ok(rep) => {
            println!("{}", rep.json);
            if rep.ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        Err(e) => {
            eprintln!("optimize error: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_verify(args: &[String]) -> ExitCode {
    let mode = flag_val(args, "--mode").unwrap_or("auto");
    let src = flag_val(args, "--src").unwrap_or("");
    let dst = flag_val(args, "--dst").unwrap_or("");
    let spec = flag_val(args, "--spec").map(Path::new);
    let vcert = flag_val(args, "--vcert").or_else(|| flag_val(args, "--witness")).map(Path::new);
    let imat = flag_val(args, "--imatrix").map(Path::new);
    let threads = flag_val(args, "--threads").and_then(|s| s.parse().ok()).unwrap_or_else(num_threads);
    let rep = verify_auto(Path::new(src), Path::new(dst), mode, spec, vcert, imat, threads);
    println!("{}", rep.json);
    if rep.ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
}

fn cmd_density(args: &[String]) -> ExitCode {
    let Some(src) = flag_val(args, "--src") else {
        eprintln!("density requires --src <path>");
        return ExitCode::from(2);
    };
    let dst = flag_val(args, "--out").map(Path::new);
    match optimize_density_model(Path::new(src), dst) {
        Ok(rep) => {
            println!("{}", rep.json);
            if rep.ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        Err(e) => {
            eprintln!("density error: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_train_selftest() -> ExitCode {
    let t0 = Instant::now();
    let (rows, cols) = (8usize, 64usize);
    let w_f32: Vec<f32> = (0..(rows * cols)).map(|i| ((i as f32) * 0.17).sin() * 0.2).collect();
    let mut q = vec![0u8; rows * cols];
    let mut e = vec![0u8; rows * (cols / 32)];
    let mut wh = vec![0.0f32; rows * cols];
    let mse = mxfp8_quantize_impl(&w_f32, rows, cols, None, &[0, -1], &mut q, &mut e, &mut wh);

    // 1. BF16 SR step + zero-subnormal check
    let mut w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let g_bf16: Vec<u16> = (0..(rows * cols)).map(|i| f32_to_bf16_rne(((i as f32) * 0.29).cos() * 0.01)).collect();
    let mut st = VerifOptMatrixState::new(1, rows, cols, true, false, false);
    let (mut ro, mut co) = (vec![0.0f32; rows], vec![0.0f32; cols]);
    let sq = grad_moments_matrix_bf16_impl(&g_bf16, &mut ro, &mut co, 1, rows, cols);
    let cfg = VerifOptConfig::default();
    let sc = compute_step_scalars(0, 1.0, sq, true, &cfg);
    step_matrix_bf16_inplace_impl(
        &mut w_bf16, GradSource::Bf16(&g_bf16), None, &mut st.m_e4m3, &mut st.m_e8m0,
        &mut st.v1, &mut st.v2, &ro, &co, 1, rows, cols,
        cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, true, 7, true,
    );
    let bf16_ok = w_bf16.iter().all(|&b| !bf16_is_subnormal(b) && bf16_to_f32(b).is_finite());

    // 2. Resident MXFP8 + 20-bit SR-E4M3FN step + MXFP8 grad accum check
    let mut mxf_st = VerifOptMxfp8MatrixState::from_f32(&w_f32, 1, rows, cols, false);
    let mut acc = Mxfp8GradAccum::new(rows, cols);
    let g_f32: Vec<f32> = (0..(rows * cols)).map(|i| ((i as f32) * 0.31).sin() * 0.02).collect();
    acc.accumulate_f32(&g_f32, 1.0, 99);
    step_matrix_mxfp8_resident_inplace_impl(
        &mut mxf_st.w_e4m3, &mut mxf_st.w_e8m0, GradSource::Mxfp8(&acc.q_code, &acc.scale_u8),
        &mut mxf_st.m_e4m3, &mut mxf_st.m_e8m0, &mut mxf_st.v1, &mut mxf_st.v2,
        &ro, &co, 1, rows, cols, cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, true, 11, true,
    );
    let mxf_ok = mxf_st.unpack_f32().iter().all(|v| v.is_finite());

    // 3. Lossless SwiGLU density check
    let mut gate = vec![0.5f32; 6 * 8];
    let up = vec![0.3f32; 6 * 8];
    let mut down = vec![0.4f32; 8 * 6];
    for h in 0..8 { gate[2 * 8 + h] = 0.0; down[h * 6 + 4] = 0.0; }
    let pr = prune_dead_swiglu_f32(&gate, &up, &down, None, None, 6, 8).unwrap();
    let ok = bf16_ok && mxf_ok && mse.is_finite() && pr.report.removed == 2 && pr.report.exact == 1;
    println!(
        "{{\"ok\":{},\"abi_version\":{},\"mxfp8_mse\":{:.6e},\"bf16_zero_subnormal\":{},\"mxfp8_resident_finite\":{},\"mxfp8_grad_accum_b_per_param\":{:.5},\"density_removed\":{},\"density_cosine\":{:.9},\"elapsed_ms\":{:.3}}}",
        ok, ABI_VERSION, mse, bf16_ok, mxf_ok, acc.bytes_per_param(), pr.report.removed, pr.report.cosine_similarity, t0.elapsed().as_secs_f64() * 1000.0
    );
    if ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
}

fn cmd_train_bench(args: &[String]) -> ExitCode {
    let steps: usize = flag_val(args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(20);
    let hidden: usize = flag_val(args, "--hidden").and_then(|s| s.parse().ok()).unwrap_or(512);
    let mxfp8_res = has_flag(args, "--mxfp8-resident");
    let cfg = VerifOptConfig { total_steps: (steps * 2).max(10) as i32, warmup_steps: 2, ..Default::default() };
    let n = hidden * hidden;
    let w_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.02).collect();
    let g_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos() * 0.01).collect();
    let mut ro = vec![0.0f32; hidden];
    let mut co = vec![0.0f32; hidden];

    let (ms_per_step, bytes_per_param, finite) = if mxfp8_res {
        let mut st0 = VerifOptMxfp8MatrixState::from_f32(&w_f32, 1, hidden, hidden, false);
        let mut st1 = VerifOptMxfp8MatrixState::from_f32(&w_f32, 1, hidden, hidden, false);
        let bpp = st0.bytes_per_param();
        let t0 = Instant::now();
        for s in 0..steps {
            let sq = grad_moments_matrix_f32_impl(&g_f32, &mut ro, &mut co, 1, hidden, hidden);
            let sc = compute_step_scalars(s as i32, 1.0, sq * 2.0, true, &cfg);
            step_matrix_mxfp8_resident_inplace_impl(
                &mut st0.w_e4m3, &mut st0.w_e8m0, GradSource::F32(&g_f32), &mut st0.m_e4m3, &mut st0.m_e8m0,
                &mut st0.v1, &mut st0.v2, &ro, &co, 1, hidden, hidden,
                cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, true, s as u32, true,
            );
            step_matrix_mxfp8_resident_inplace_impl(
                &mut st1.w_e4m3, &mut st1.w_e8m0, GradSource::F32(&g_f32), &mut st1.m_e4m3, &mut st1.m_e8m0,
                &mut st1.v1, &mut st1.v2, &ro, &co, 1, hidden, hidden,
                cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, true, (s + 1000) as u32, true,
            );
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (steps.max(1) as f64);
        (ms, bpp, st0.unpack_f32().iter().all(|v| v.is_finite()))
    } else {
        let mut w0: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let mut w1 = w0.clone();
        let g0: Vec<u16> = g_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let mut st0 = VerifOptMatrixState::new(1, hidden, hidden, true, false, false);
        let mut st1 = VerifOptMatrixState::new(1, hidden, hidden, true, false, false);
        let bpp = (w0.len() * 2 + st0.state_bytes()) as f64 / (n as f64);
        let t0 = Instant::now();
        for s in 0..steps {
            let sq = grad_moments_matrix_bf16_impl(&g0, &mut ro, &mut co, 1, hidden, hidden);
            let sc = compute_step_scalars(s as i32, 1.0, sq * 2.0, true, &cfg);
            step_matrix_bf16_inplace_impl(
                &mut w0, GradSource::Bf16(&g0), None, &mut st0.m_e4m3, &mut st0.m_e8m0,
                &mut st0.v1, &mut st0.v2, &ro, &co, 1, hidden, hidden,
                cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, true, s as u32, true,
            );
            step_matrix_bf16_inplace_impl(
                &mut w1, GradSource::Bf16(&g0), None, &mut st1.m_e4m3, &mut st1.m_e8m0,
                &mut st1.v1, &mut st1.v2, &ro, &co, 1, hidden, hidden,
                cfg.beta1, cfg.beta2, sc.scale_alpha, sc.step_alpha, sc.wd_alpha, sc.eps_fold, true, (s + 1000) as u32, true,
            );
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (steps.max(1) as f64);
        (ms, bpp, w0.iter().all(|&b| !bf16_is_subnormal(b) && bf16_to_f32(b).is_finite()))
    };

    let mparams_per_s = ((2 * n) as f64 / 1e6) / (ms_per_step / 1000.0).max(1e-9);
    println!(
        "{{\"backend\":\"rust_cpu_mt\",\"threads\":{},\"mode\":\"{}\",\"steps\":{},\"hidden\":{},\"params\":{},\"ms_per_step\":{:.4},\"mparams_per_s\":{:.2},\"bytes_per_param\":{:.4},\"finite\":{}}}",
        num_threads(),
        if mxfp8_res { "mxfp8_resident_sr" } else { "bf16_sr_mxfp8_m" },
        steps, hidden, 2 * n, ms_per_step, mparams_per_s, bytes_per_param, finite
    );
    if finite { ExitCode::SUCCESS } else { ExitCode::from(1) }
}

fn cmd_train_density(args: &[String]) -> ExitCode {
    let Some(src) = flag_val(args, "--src") else {
        eprintln!("train-density requires --src <p.npz|.safetensors|.vopt>");
        return ExitCode::from(2);
    };
    let dst = flag_val(args, "--out").map(Path::new);
    match compact_swiglu_checkpoint(Path::new(src), dst) {
        Ok(rep) => {
            println!(
                "{{\"neurons_before\":{},\"neurons_after\":{},\"removed\":{},\"dense_elements_before\":{},\"dense_elements_after\":{},\"cosine_similarity\":{:.9},\"max_abs_diff\":{:.3e},\"exact\":{}}}",
                rep.neurons_before, rep.neurons_after, rep.removed, rep.dense_elements_before,
                rep.dense_elements_after, rep.cosine_similarity, rep.max_abs_diff, rep.exact != 0
            );
            if rep.exact != 0 { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        Err(e) => {
            eprintln!("train-density error: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_train_graph(args: &[String]) -> ExitCode {
    let rows: usize = flag_val(args, "--rows").and_then(|s| s.parse().ok()).unwrap_or(512);
    let cols: usize = flag_val(args, "--cols").and_then(|s| s.parse().ok()).unwrap_or(512);
    let dtype = if has_flag(args, "--bf16") { DType::BF16 } else { DType::F32 };
    let kahan = has_flag(args, "--kahan");
    let role = match flag_val(args, "--role").unwrap_or("matrix") {
        "norm" => ParamRole::NormGain1D,
        "nodecay" => ParamRole::NoDecay,
        _ => ParamRole::Matrix2D,
    };
    let shape = if cols == 0 { vec![rows] } else { vec![rows, cols] };
    let built = build_verifopt_step_graph(
        &[ParamSpec { name: "w".into(), shape, dtype, role, kahan }],
        GraphOptHyperparams::default(),
    );
    let opt = optimize_graph(&built.graph);
    print!("{}", emit_stablehlo_with_aliasing(&opt, "verifopt_step", &built.aliases));
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        return ExitCode::from(2);
    }
    let sub = &args[1];
    let rest = &args[2..];
    match sub.as_str() {
        "sysinfo" => cmd_sysinfo(rest),
        "inspect" => cmd_inspect(rest),
        "optimize" => cmd_optimize(rest),
        "verify" => cmd_verify(rest),
        "density" => cmd_density(rest),
        "train-selftest" => cmd_train_selftest(),
        "train-bench" => cmd_train_bench(rest),
        "train-density" => cmd_train_density(rest),
        "train-graph" => cmd_train_graph(rest),
        "-h" | "--help" | "help" => { usage(); ExitCode::SUCCESS }
        other => {
            eprintln!("Unknown subcommand: {other}");
            usage();
            ExitCode::from(2)
        }
    }
}
