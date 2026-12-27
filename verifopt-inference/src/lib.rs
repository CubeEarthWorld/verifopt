//! VerifOpt-Inference Native Rust + C-ABI Library (`verifopt_inference`).
//! Zero external crates, zero Python/PyTorch/JAX dependencies.
//! Directly callable from C/C++/Rust and from thin Python WebUI `ctypes` bindings.

pub mod containers;
pub mod pipeline;
pub mod sysinfo;
pub mod verifier;

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use verifopt_core::numerics::{num_threads, ABI_VERSION};

pub const WHY3_VALID_VCS_CURRENT: u32 = 139;

fn copy_json_to_buf(json: &str, out_buf: *mut c_char, out_cap: usize) -> i32 {
    if out_buf.is_null() || out_cap == 0 {
        return -1;
    }
    let cstr = match CString::new(json) {
        Ok(c) => c,
        Err(_) => return -2,
    };
    let bytes = cstr.as_bytes_with_nul();
    if bytes.len() > out_cap {
        let take = out_cap - 1;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, take);
            *(out_buf as *mut u8).add(take) = 0;
        }
        return -3; // truncated
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, bytes.len());
    }
    0
}

unsafe fn cstr_to_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() { None } else { CStr::from_ptr(p).to_str().ok() }
}

#[no_mangle]
pub extern "C" fn verifopt_inf_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_inf_sysinfo_json(out_buf: *mut c_char, out_cap: usize) -> i32 {
    let info = sysinfo::get_sysinfo(WHY3_VALID_VCS_CURRENT);
    let json = sysinfo::sysinfo_to_json(&info, None);
    copy_json_to_buf(&json, out_buf, out_cap)
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_inf_inspect_json(
    path_utf8: *const c_char,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    let Some(p) = cstr_to_str(path_utf8) else { return -1; };
    match pipeline::inspect_model(Path::new(p)) {
        Ok(rep) => copy_json_to_buf(&rep.json, out_buf, out_cap),
        Err(e) => {
            let err_j = format!("{{\"error\":\"{}\"}}", containers::json_escape(&e));
            let _ = copy_json_to_buf(&err_j, out_buf, out_cap);
            -4
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_inf_verify_json(
    src_utf8: *const c_char,
    dst_utf8: *const c_char,
    mode_utf8: *const c_char,
    spec_utf8: *const c_char,
    vcert_utf8: *const c_char,
    imatrix_utf8: *const c_char,
    threads: u32,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    let Some(src) = cstr_to_str(src_utf8) else { return -1; };
    let Some(dst) = cstr_to_str(dst_utf8) else { return -1; };
    let mode = cstr_to_str(mode_utf8).unwrap_or("auto");
    let spec = cstr_to_str(spec_utf8).filter(|s| !s.is_empty()).map(Path::new);
    let vcert = cstr_to_str(vcert_utf8).filter(|s| !s.is_empty()).map(Path::new);
    let imat = cstr_to_str(imatrix_utf8).filter(|s| !s.is_empty()).map(Path::new);
    let nt = if threads == 0 { num_threads() } else { threads as usize };
    let rep = verifier::verify_auto(Path::new(src), Path::new(dst), mode, spec, vcert, imat, nt);
    let rc = copy_json_to_buf(&rep.json, out_buf, out_cap);
    if rc != 0 { return rc; }
    if rep.ok { 0 } else { 1 }
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_inf_density_json(
    src_utf8: *const c_char,
    dst_utf8: *const c_char,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    let Some(src) = cstr_to_str(src_utf8) else { return -1; };
    let dst = cstr_to_str(dst_utf8).filter(|s| !s.is_empty()).map(Path::new);
    match pipeline::optimize_density_model(Path::new(src), dst) {
        Ok(rep) => {
            let rc = copy_json_to_buf(&rep.json, out_buf, out_cap);
            if rc != 0 { return rc; }
            if rep.ok { 0 } else { 1 }
        }
        Err(e) => {
            let err_j = format!("{{\"ok\":false,\"error\":\"{}\"}}", containers::json_escape(&e));
            let _ = copy_json_to_buf(&err_j, out_buf, out_cap);
            -4
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn verifopt_inf_optimize_json(
    src_utf8: *const c_char,
    dst_utf8: *const c_char,
    level: u32,
    dynamic_quant_utf8: *const c_char,
    target_bpw: f64,
    imatrix_utf8: *const c_char,
    verify_strict: u8,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    let Some(src) = cstr_to_str(src_utf8) else { return -1; };
    let Some(dst) = cstr_to_str(dst_utf8) else { return -1; };
    let dq = cstr_to_str(dynamic_quant_utf8).unwrap_or("off").to_string();
    let imat = cstr_to_str(imatrix_utf8).filter(|s| !s.is_empty()).map(PathBuf::from);
    let opts = pipeline::OptimizeOptions {
        src_path: PathBuf::from(src),
        dst_path: PathBuf::from(dst),
        level,
        dynamic_quant: dq,
        target_bpw: if target_bpw > 0.0 && target_bpw.is_finite() { Some(target_bpw) } else { None },
        imatrix_path: imat,
        verify_strict: verify_strict != 0,
        ..Default::default()
    };
    match pipeline::optimize_model(&opts) {
        Ok(rep) => {
            let rc = copy_json_to_buf(&rep.json, out_buf, out_cap);
            if rc != 0 { return rc; }
            if rep.ok { 0 } else { 1 }
        }
        Err(e) => {
            let err_j = format!("{{\"ok\":false,\"error\":\"{}\"}}", containers::json_escape(&e));
            let _ = copy_json_to_buf(&err_j, out_buf, out_cap);
            -4
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use containers::{
        encode_f32_to_dtype_bytes, make_gguf_kv_str, make_gguf_kv_u32, write_gguf_v3, write_ply_3dgs_f32,
        GgufTensorOut, Ply3dgs, GGML_BF16, GGML_F32,
    };

    fn make_synthetic_gguf(path: &Path, with_dead_neurons: bool) {
        let hidden = 64usize;
        let inter = 32usize;
        let mut gate: Vec<f32> = (0..(inter * hidden)).map(|i| (((i as f32) * 0.17).sin() * 0.5) + 0.05).collect();
        let mut up: Vec<f32> = (0..(inter * hidden)).map(|i| (((i as f32) * 0.23).cos() * 0.0625) + 0.01).collect();
        let mut down: Vec<f32> = (0..(hidden * inter)).map(|i| (((i as f32) * 0.31).sin() * 8.0) + 0.5).collect();
        if with_dead_neurons {
            for h in 0..hidden { gate[2 * hidden + h] = 0.0; }
            for h in 0..hidden { up[5 * hidden + h] = 0.0; }
            for h in 0..hidden { down[h * inter + 7] = 0.0; }
        }
        let norm = vec![1.0f32; hidden];
        let g_b = encode_f32_to_dtype_bytes(&gate, GGML_BF16).unwrap();
        let u_b = encode_f32_to_dtype_bytes(&up, GGML_BF16).unwrap();
        let d_b = encode_f32_to_dtype_bytes(&down, GGML_BF16).unwrap();
        let n_b = encode_f32_to_dtype_bytes(&norm, GGML_F32).unwrap();

        let kvs = vec![
            make_gguf_kv_str("general.architecture", "llama"),
            make_gguf_kv_u32("llama.block_count", 1),
            make_gguf_kv_u32("llama.embedding_length", hidden as u32),
            make_gguf_kv_u32("llama.feed_forward_length", inter as u32),
        ];
        let tensors = vec![
            GgufTensorOut { name: "blk.0.ffn_norm.weight".into(), shape: vec![hidden], dtype_code: GGML_F32, data: &n_b },
            GgufTensorOut { name: "blk.0.ffn_gate.weight".into(), shape: vec![inter, hidden], dtype_code: GGML_BF16, data: &g_b },
            GgufTensorOut { name: "blk.0.ffn_up.weight".into(), shape: vec![inter, hidden], dtype_code: GGML_BF16, data: &u_b },
            GgufTensorOut { name: "blk.0.ffn_down.weight".into(), shape: vec![hidden, inter], dtype_code: GGML_BF16, data: &d_b },
        ];
        write_gguf_v3(path, &kvs, &tensors, 256).unwrap();
    }

    #[test]
    fn test_gguf_inspect_density_level0_and_pareto_quant_end_to_end() {
        let tmp = std::env::temp_dir();
        let src = tmp.join("verifopt_inf_synth_src.gguf");
        let dst_den = tmp.join("verifopt_inf_synth_dense.gguf");
        let dst_l0 = tmp.join("verifopt_inf_synth_l0.gguf");
        let dst_q = tmp.join("verifopt_inf_synth_q.gguf");
        make_synthetic_gguf(&src, true);

        // 1. Inspect
        let ins = pipeline::inspect_model(&src).unwrap();
        assert_eq!(ins.architecture, "llama");
        assert_eq!(ins.n_layers, 1);
        assert_eq!(ins.n_tensors, 4);
        assert!(!ins.is_quantized);

        // 2. Lossless Density Compaction (exact cosine == 1.000000)
        let den = pipeline::optimize_density_model(&src, Some(&dst_den)).unwrap();
        assert!(den.ok && den.rewritten);
        assert_eq!(den.removed_neurons, 3);
        assert!(den.exact && (den.cosine_similarity - 1.0).abs() < 1e-12);

        // 3. Level 0 Lossless Po2 Equilibration + Zero-TCB `disk-exact` Verification!
        let mut o0 = pipeline::OptimizeOptions::default();
        o0.src_path = src.clone();
        o0.dst_path = dst_l0.clone();
        o0.level = 0;
        let r0 = pipeline::optimize_model(&o0).unwrap();
        assert!(r0.ok && r0.verified, "L0 failed: {}", r0.json);

        // 4. Pareto Mixed Quantization (on larger 256-col synthetic model) + Zero-TCB `disk-quant`!
        let src_q = tmp.join("verifopt_inf_synth_qsrc.gguf");
        let hidden = 256usize;
        let inter = 256usize;
        let g: Vec<f32> = (0..(inter * hidden)).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
        let u: Vec<f32> = (0..(inter * hidden)).map(|i| ((i as f32) * 0.17).cos() * 0.4).collect();
        let d: Vec<f32> = (0..(hidden * inter)).map(|i| ((i as f32) * 0.19).sin() * 0.4).collect();
        let gb = encode_f32_to_dtype_bytes(&g, GGML_BF16).unwrap();
        let ub = encode_f32_to_dtype_bytes(&u, GGML_BF16).unwrap();
        let db = encode_f32_to_dtype_bytes(&d, GGML_BF16).unwrap();
        let kvs = vec![
            make_gguf_kv_str("general.architecture", "llama"),
            make_gguf_kv_u32("llama.block_count", 1),
        ];
        let ts = vec![
            GgufTensorOut { name: "blk.0.ffn_gate.weight".into(), shape: vec![inter, hidden], dtype_code: GGML_BF16, data: &gb },
            GgufTensorOut { name: "blk.0.ffn_up.weight".into(), shape: vec![inter, hidden], dtype_code: GGML_BF16, data: &ub },
            GgufTensorOut { name: "blk.0.ffn_down.weight".into(), shape: vec![hidden, inter], dtype_code: GGML_BF16, data: &db },
        ];
        write_gguf_v3(&src_q, &kvs, &ts, 256).unwrap();

        let mut oq = pipeline::OptimizeOptions::default();
        oq.src_path = src_q.clone();
        oq.dst_path = dst_q.clone();
        oq.level = 2;
        oq.dynamic_quant = "synergy".into();
        oq.target_bpw = Some(4.8);
        let rq = pipeline::optimize_model(&oq).unwrap();
        assert!(rq.ok && rq.verified, "Quant failed: {}", rq.json);
        assert!(rq.achieved_bpw < 6.0 && rq.achieved_bpw > 4.0, "bpw={}", rq.achieved_bpw);

        for p in [&src, &dst_den, &dst_l0, &dst_l0.with_extension("vcert"), &src_q, &dst_q, &dst_q.with_extension("spec.txt")] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn test_3dgs_ply_lossless_morton_and_quat_canonical() {
        let tmp = std::env::temp_dir();
        let src = tmp.join("verifopt_test_scene_in.ply");
        let dst = tmp.join("verifopt_test_scene_out.ply");
        let n = 256usize;
        let props: Vec<String> = vec!["x", "y", "z", "f_dc_0", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
            .into_iter().map(String::from).collect();
        let np = props.len();
        let mut data = vec![0.0f32; n * np];
        for i in 0..n {
            // Scrambled coordinates so Morton sort dramatically lowers step distance
            let j = (i * 73 + 19) % n;
            data[i * np + 0] = (j % 16) as f32;
            data[i * np + 1] = ((j / 16) % 16) as f32;
            data[i * np + 2] = (i % 4) as f32;
            data[i * np + 8] = if i % 2 == 0 { -2.0 } else { 2.0 };
            data[i * np + 9] = 1.0;
            data[i * np + 10] = -0.5;
            data[i * np + 11] = 0.5;
        }
        write_ply_3dgs_f32(&src, &Ply3dgs { prop_names: props, n_gaussians: n, data }).unwrap();
        let mut opts = pipeline::OptimizeOptions::default();
        opts.src_path = src.clone();
        opts.dst_path = dst.clone();
        opts.level = 0;
        let rep = pipeline::optimize_model(&opts).unwrap();
        assert!(rep.ok);
        let out_ply = containers::read_ply_3dgs_f32(&dst).unwrap();
        assert_eq!(out_ply.n_gaussians, n);
        for i in 0..n {
            let rw = out_ply.data[i * np + 8];
            let rx = out_ply.data[i * np + 9];
            let ry = out_ply.data[i * np + 10];
            let rz = out_ply.data[i * np + 11];
            assert!(rw >= 0.0, "quaternion double-cover not canonicalized");
            let norm = (rw * rw + rx * rx + ry * ry + rz * rz).sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "quaternion not unit norm: {norm}");
        }
        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }
}
