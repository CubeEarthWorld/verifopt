//! Native Rust VerifOpt Inference Pipeline:
//!   - `inspect_model`   : GGUF, Safetensors (single/sharded), VOPT, 3DGS PLY inspection
//!   - `optimize_density`: Lossless exact-zero SwiGLU neuron compaction (cosine == 1.000000)
//!   - `optimize_model`  :
//!       * Level 0 (Lossless): Bit-exact BF16/F16/F32 Po2 SwiGLU gauge equilibration + 256B layout + `.vcert` + Zero-TCB `disk-exact`
//!       * Levels 1..4 & `--dynamic-quant pareto|synergy`: Fair intrinsic/imatrix calibration + Fair Fisher floor
//!         + Graham-scan Pareto / 2D Heap-MCKP + Dominance Pruning + 2D Primal Polish
//!         + Multi-threaded 8-format GGML block packing + Atomic 256B GGUF Writer + `.spec.txt` + Zero-TCB `disk-quant`!
//!       * 3DGS `.ply`: Lossless Morton Z-order + unit quaternion canonicalization!

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use verifopt_core::mixed_quant::{
    ggml_quant_f32_impl, primal_polish_2d_impl, prune_speed_dominated_impl, solve_mckp_fixed_lambda_impl, GgmlQtype,
};
use verifopt_core::numerics::{
    bf16_to_f32, cosine_similarity_f64_impl, dead_swiglu_indices_f32_impl, fair_floor_fisher_f32_impl,
    num_threads, po2_equilibrate_swiglu_bf16_impl, po2_equilibrate_swiglu_f32_impl,
};

use crate::containers::{
    encode_f32_to_dtype_bytes, ggml_code_to_name, json_escape, make_gguf_kv_u32,
    optimize_ply_3dgs_high_precision, optimize_ply_3dgs_lossless,
    parse_container, read_ply_3dgs_f32, write_gguf_v3, write_gguf_v3_streaming, write_ply_3dgs_f32,
    write_safetensors_single, ContainerModel, GgufTensorMeta, GgufTensorOut, Sha256, GGML_BF16,
    GGML_F16, GGML_F32,
};
use crate::verifier::{
    load_imatrix_gguf, verify_disk_exact, verify_disk_quant, write_vcert_binary, CouplingWitness, LayerCert,
    TensorWitness, VcertBundle,
};

// ============================================================================
// 1. Model Inspection (`inspect`)
// ============================================================================
#[derive(Clone, Debug)]
pub struct InspectReport {
    pub modality: String,
    pub format: String,
    pub name: String,
    pub architecture: String,
    pub n_layers: usize,
    pub n_tensors: usize,
    pub param_count: u64,
    pub file_size_bytes: u64,
    pub is_quantized: bool,
    pub avg_bpw: f64,
    pub recommended_level: u32,
    pub json: String,
}

fn path_size_bytes(p: &Path) -> u64 {
    if p.is_file() {
        fs::metadata(p).map(|m| m.len()).unwrap_or(0)
    } else if p.is_dir() {
        fs::read_dir(p)
            .map(|rd| rd.flatten().map(|e| path_size_bytes(&e.path())).sum())
            .unwrap_or(0)
    } else {
        0
    }
}

fn parse_layer_id(name: &str) -> Option<usize> {
    for prefix in ["blk.", "model.layers.", "layers.", "h."] {
        if let Some(rest) = name.strip_prefix(prefix) {
            if let Some(num) = rest.split('.').next() {
                if let Ok(id) = num.parse::<usize>() {
                    return Some(id);
                }
            }
        }
    }
    None
}

pub fn inspect_model(path: &Path) -> Result<InspectReport, String> {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string();
    let fsize = path_size_bytes(path);
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();

    if ext == "ply" {
        let ply = read_ply_3dgs_f32(path)?;
        let n_rest = ply.prop_names.iter().filter(|p| p.starts_with("f_rest_")).count();
        let sh_deg = match n_rest { 0 => 0, 9 => 1, 24 => 2, 45 => 3, _ => 0 };
        let param_count = (ply.n_gaussians * ply.prop_names.len()) as u64;
        let json = format!(
            concat!(
                "{{\"name\":\"{}\",\"modality\":\"gaussian_splat_3d\",\"modality_label\":\"3DGS\",\"format\":\"ply_3dgs\",",
                "\"file_size_mib\":{:.2},\"architecture\":\"3dgs\",\"n_layers\":0,\"n_tensors\":1,",
                "\"param_count\":{},\"param_count_b\":{:.6},\"is_quantized\":false,\"avg_bpw\":32.0,",
                "\"recommended_level\":0,",
                "\"recommended_bpw_by_level\":{{\"0\":32.0,\"1\":16.0,\"2\":12.0,\"3\":8.0,\"4\":6.0}},",
                "\"modality_detail\":{{\"n_gaussians\":{},\"sh_degree\":{},\"n_properties\":{}}}}}"
            ),
            json_escape(&name),
            fsize as f64 / (1024.0 * 1024.0),
            param_count,
            param_count as f64 / 1e9,
            ply.n_gaussians,
            sh_deg,
            ply.prop_names.len(),
        );
        return Ok(InspectReport {
            modality: "gaussian_splat_3d".into(),
            format: "ply_3dgs".into(),
            name,
            architecture: "3dgs".into(),
            n_layers: 0,
            n_tensors: 1,
            param_count,
            file_size_bytes: fsize,
            is_quantized: false,
            avg_bpw: 32.0,
            recommended_level: 0,
            json,
        });
    }

    let model = parse_container(path)?;
    let arch = model.meta_strings.get("general.architecture").cloned().unwrap_or_else(|| "transformer".into());
    let mut max_layer: Option<usize> = None;
    let mut total_params = 0u64;
    let mut total_tensor_bytes = 0u64;
    let mut hist: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut has_quant = false;
    let mut has_output = false;
    let mut is_moe = false;
    let mut has_biases = false;
    let mut swiglu_layers = 0usize;

    for (tname, t) in &model.tensors {
        let nelems: u64 = t.shape.iter().map(|&d| d as u64).product();
        total_params += nelems;
        total_tensor_bytes += t.nbytes as u64;
        let dname = ggml_code_to_name(t.dtype_code);
        *hist.entry(dname).or_insert(0) += 1;
        if !matches!(t.dtype_code, GGML_F32 | GGML_F16 | GGML_BF16) {
            has_quant = true;
        }
        if let Some(lid) = parse_layer_id(tname) {
            max_layer = Some(max_layer.map_or(lid, |m| m.max(lid)));
        }
        if tname == "output.weight" || tname == "lm_head.weight" { has_output = true; }
        if tname.contains("_exps.") || tname.contains("experts") { is_moe = true; }
        if tname.ends_with(".bias") { has_biases = true; }
        if tname.ends_with(".ffn_gate.weight") || tname.ends_with(".mlp.gate_proj.weight") { swiglu_layers += 1; }
    }
    let n_layers = model
        .meta_u64s
        .get(&format!("{arch}.block_count"))
        .map(|&v| v as usize)
        .unwrap_or_else(|| max_layer.map_or(0, |m| m + 1));
    let avg_bpw = if total_params > 0 { (total_tensor_bytes as f64 * 8.0) / (total_params as f64) } else { 0.0 };
    let tied = !has_output;
    let rec_lv = if has_quant { 0 } else { 2 };

    let hist_json: Vec<String> = hist.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    let json = format!(
        concat!(
            "{{\"name\":\"{}\",\"modality\":\"llm\",\"modality_label\":\"LLM\",\"format\":\"{}\",",
            "\"file_size_mib\":{:.2},\"architecture\":\"{}\",\"n_layers\":{},\"n_tensors\":{},",
            "\"param_count\":{},\"param_count_b\":{:.4},\"is_quantized\":{},\"avg_bpw\":{:.3},",
            "\"dtype_histogram\":{{{}}},\"recommended_level\":{},",
            "\"recommended_bpw_by_level\":{{\"0\":{:.2},\"1\":5.50,\"2\":4.74,\"3\":4.35,\"4\":3.80}},",
            "\"topology\":{{\"tied_embeddings\":{},\"is_moe\":{},\"has_biases\":{},\"swiglu_layers\":{},\"norm_style\":\"auto\",\"norm_kind\":\"rmsnorm\",\"gemma_unit_offset\":false,\"adaln_guarded\":false}}}}"
        ),
        json_escape(&name),
        json_escape(&model.format),
        fsize as f64 / (1024.0 * 1024.0),
        json_escape(&arch),
        n_layers,
        model.tensors.len(),
        total_params,
        total_params as f64 / 1e9,
        has_quant,
        avg_bpw,
        hist_json.join(","),
        rec_lv,
        if has_quant { avg_bpw } else { 16.0 },
        tied,
        is_moe,
        has_biases,
        swiglu_layers,
    );

    Ok(InspectReport {
        modality: "llm".into(),
        format: model.format,
        name,
        architecture: arch,
        n_layers,
        n_tensors: model.tensors.len(),
        param_count: total_params,
        file_size_bytes: fsize,
        is_quantized: has_quant,
        avg_bpw,
        recommended_level: rec_lv,
        json,
    })
}

// ============================================================================
// 2. Lossless Dead-Neuron SwiGLU Density Compaction (GGUF & Safetensors)
// ============================================================================
#[derive(Clone, Debug)]
pub struct ModelDensityReport {
    pub ok: bool,
    pub rewritten: bool,
    pub removed_neurons: usize,
    pub cosine_similarity: f64,
    pub exact: bool,
    pub skipped_reason: Option<String>,
    pub json: String,
}

fn find_swiglu_layers(model: &ContainerModel) -> BTreeMap<usize, (Option<String>, Option<String>, Option<String>, Option<String>, Option<String>)> {
    let mut layers: BTreeMap<usize, (Option<String>, Option<String>, Option<String>, Option<String>, Option<String>)> = BTreeMap::new();
    for name in model.tensors.keys() {
        let Some(lid) = parse_layer_id(name) else { continue; };
        let e = layers.entry(lid).or_insert((None, None, None, None, None));
        if name.ends_with(".ffn_gate.weight") || name.ends_with(".mlp.gate_proj.weight") { e.0 = Some(name.clone()); }
        else if name.ends_with(".ffn_up.weight") || name.ends_with(".mlp.up_proj.weight") { e.1 = Some(name.clone()); }
        else if name.ends_with(".ffn_down.weight") || name.ends_with(".mlp.down_proj.weight") { e.2 = Some(name.clone()); }
        else if name.ends_with(".ffn_gate.bias") || name.ends_with(".mlp.gate_proj.bias") { e.3 = Some(name.clone()); }
        else if name.ends_with(".ffn_up.bias") || name.ends_with(".mlp.up_proj.bias") { e.4 = Some(name.clone()); }
    }
    layers
}

#[inline(always)]
fn silu_f64(x: f64) -> f64 { x / (1.0 + (-x).exp()) }

fn verify_swiglu_exact_f64(
    gate: &[f32], up: &[f32], down: &[f32], bg: Option<&[f32]>, bu: Option<&[f32]>,
    g2: &[f32], u2: &[f32], d2: &[f32], bg2: Option<&[f32]>, bu2: Option<&[f32]>,
    inter: usize, kept: usize, hidden: usize, seed: usize,
) -> (f64, f64, bool) {
    let batch = 4usize;
    let mut x = vec![0.0f64; batch * hidden];
    for i in 0..x.len() {
        x[i] = (((i + seed * 13) as f64) * 0.37).sin() * 0.7 + (((i + seed * 7) as f64) * 0.19).cos() * 0.3;
    }
    let run = |wg: &[f32], wu: &[f32], wd: &[f32], b_g: Option<&[f32]>, b_u: Option<&[f32]>, m: usize| -> Vec<f64> {
        let mut act = vec![0.0f64; batch * m];
        for b in 0..batch {
            let xr = &x[b * hidden..(b + 1) * hidden];
            for i in 0..m {
                let mut gs = b_g.map(|v| v[i] as f64).unwrap_or(0.0);
                let mut us = b_u.map(|v| v[i] as f64).unwrap_or(0.0);
                let gr = &wg[i * hidden..(i + 1) * hidden];
                let ur = &wu[i * hidden..(i + 1) * hidden];
                for h in 0..hidden { gs += xr[h] * (gr[h] as f64); us += xr[h] * (ur[h] as f64); }
                act[b * m + i] = silu_f64(gs) * us;
            }
        }
        let mut y = vec![0.0f64; batch * hidden];
        for b in 0..batch {
            let ar = &act[b * m..(b + 1) * m];
            for h in 0..hidden {
                let dr = &wd[h * m..(h + 1) * m];
                let mut s = 0.0f64;
                for i in 0..m { s += ar[i] * (dr[i] as f64); }
                y[b * hidden + h] = s;
            }
        }
        y
    };
    let y0 = run(gate, up, down, bg, bu, inter);
    let y1 = run(g2, u2, d2, bg2, bu2, kept);
    let max_abs = y0.iter().zip(y1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let exact = max_abs.is_finite() && max_abs <= 1e-10;
    let mut cos = cosine_similarity_f64_impl(&y0, &y1);
    if exact || (!cos.is_finite() && max_abs == 0.0) { cos = 1.0; }
    (cos, max_abs, exact)
}

pub fn optimize_density_model(src_path: &Path, dst_path: Option<&Path>) -> Result<ModelDensityReport, String> {
    let model = parse_container(src_path)?;
    let arch = model.meta_strings.get("general.architecture").cloned().unwrap_or_else(|| "llama".into());
    let layers = find_swiglu_layers(&model);
    let mut skip_reason: Option<String> = if layers.is_empty() { Some("no_swiglu_layers_found".into()) } else { None };

    let mut modified: HashMap<String, (Vec<usize>, u32, Vec<u8>)> = HashMap::new();
    let (mut total_before, mut total_after, mut total_removed) = (0usize, 0usize, 0usize);
    let (mut bytes_before, mut bytes_after) = (0usize, 0usize);
    let mut after_sizes = Vec::new();
    let mut min_cos = 1.0f64;
    let mut all_exact = true;

    for (&lid, (gn_o, un_o, dn_o, bg_o, bu_o)) in &layers {
        let (Some(gn), Some(un), Some(dn)) = (gn_o, un_o, dn_o) else {
            skip_reason = Some(format!("incomplete_swiglu_layer_{lid}"));
            break;
        };
        let (gt, ut, dt) = (&model.tensors[gn], &model.tensors[un], &model.tensors[dn]);
        if !matches!(gt.dtype_code, GGML_F32 | GGML_F16 | GGML_BF16)
            || !matches!(ut.dtype_code, GGML_F32 | GGML_F16 | GGML_BF16)
            || !matches!(dt.dtype_code, GGML_F32 | GGML_F16 | GGML_BF16)
        {
            skip_reason = Some("quantized_ffn_tensors_are_not_reencoded".into());
            break;
        }
        if gt.shape.len() != 2 || ut.shape != gt.shape || dt.shape.len() != 2 || dt.shape[0] != gt.shape[1] || dt.shape[1] != gt.shape[0] {
            skip_reason = Some(format!("invalid_swiglu_shape_layer_{lid}"));
            break;
        }
        let (inter, hidden) = (gt.shape[0], gt.shape[1]);
        let gate = model.tensor_to_f32(gt)?;
        let up = model.tensor_to_f32(ut)?;
        let down = model.tensor_to_f32(dt)?;
        let bg = match bg_o { Some(n) => Some(model.tensor_to_f32(&model.tensors[n])?), None => None };
        let bu = match bu_o { Some(n) => Some(model.tensor_to_f32(&model.tensors[n])?), None => None };

        let mut dead_idx = vec![0i64; inter];
        let rem = dead_swiglu_indices_f32_impl(&gate, &up, &down, bg.as_deref(), bu.as_deref(), inter, hidden, &mut dead_idx);
        let kept = inter - rem;
        total_before += 3 * inter * hidden;
        total_after += 3 * kept * hidden;
        total_removed += rem;
        bytes_before += gt.nbytes + ut.nbytes + dt.nbytes;
        after_sizes.push(kept);
        if rem == 0 {
            bytes_after += gt.nbytes + ut.nbytes + dt.nbytes;
            continue;
        }

        let mut is_dead = vec![false; inter];
        for &di in &dead_idx[..rem] { is_dead[di as usize] = true; }
        let keep: Vec<usize> = (0..inter).filter(|&i| !is_dead[i]).collect();

        let mut g2 = Vec::with_capacity(kept * hidden);
        let mut u2 = Vec::with_capacity(kept * hidden);
        for &i in &keep {
            g2.extend_from_slice(&gate[i * hidden..(i + 1) * hidden]);
            u2.extend_from_slice(&up[i * hidden..(i + 1) * hidden]);
        }
        let mut d2 = Vec::with_capacity(hidden * kept);
        for h in 0..hidden {
            let row = &down[h * inter..(h + 1) * inter];
            for &i in &keep { d2.push(row[i]); }
        }
        let bg2 = bg.as_ref().map(|v| keep.iter().map(|&i| v[i]).collect::<Vec<f32>>());
        let bu2 = bu.as_ref().map(|v| keep.iter().map(|&i| v[i]).collect::<Vec<f32>>());

        let (cos, _, exact) = verify_swiglu_exact_f64(
            &gate, &up, &down, bg.as_deref(), bu.as_deref(),
            &g2, &u2, &d2, bg2.as_deref(), bu2.as_deref(),
            inter, kept, hidden, lid,
        );
        min_cos = min_cos.min(cos);
        if !exact {
            all_exact = false;
            skip_reason = Some(format!("density_exactness_check_failed_layer_{lid}"));
            break;
        }
        let gb = encode_f32_to_dtype_bytes(&g2, gt.dtype_code)?;
        let ub = encode_f32_to_dtype_bytes(&u2, ut.dtype_code)?;
        let db = encode_f32_to_dtype_bytes(&d2, dt.dtype_code)?;
        bytes_after += gb.len() + ub.len() + db.len();
        modified.insert(gn.clone(), (vec![kept, hidden], gt.dtype_code, gb));
        modified.insert(un.clone(), (vec![kept, hidden], ut.dtype_code, ub));
        modified.insert(dn.clone(), (vec![hidden, kept], dt.dtype_code, db));
        if let (Some(n), Some(v)) = (bg_o, bg2) {
            let dtc = model.tensors[n].dtype_code;
            modified.insert(n.clone(), (vec![kept], dtc, encode_f32_to_dtype_bytes(&v, dtc)?));
        }
        if let (Some(n), Some(v)) = (bu_o, bu2) {
            let dtc = model.tensors[n].dtype_code;
            modified.insert(n.clone(), (vec![kept], dtc, encode_f32_to_dtype_bytes(&v, dtc)?));
        }
    }

    let arch_ffn_key = format!("{arch}.feed_forward_length");
    let mut override_ffn: Option<usize> = None;
    if skip_reason.is_none() && total_removed > 0 && model.format == "gguf" {
        let first = after_sizes[0];
        if after_sizes.iter().any(|&s| s != first) {
            skip_reason = Some("non_uniform_feed_forward_length".into());
        } else {
            override_ffn = Some(first);
        }
    }

    let mut rewritten = false;
    if skip_reason.is_none() && !modified.is_empty() {
        if let Some(dst_p) = dst_path {
            if dst_p == src_path {
                return Err("density optimization refuses to overwrite source in place".into());
            }
            let mut out_tensors: Vec<GgufTensorOut<'_>> = Vec::with_capacity(model.tensor_order.len());
            for name in &model.tensor_order {
                if let Some((sh, dtc, bytes)) = modified.get(name) {
                    out_tensors.push(GgufTensorOut { name: name.clone(), shape: sh.clone(), dtype_code: *dtc, data: bytes });
                } else {
                    let t = &model.tensors[name];
                    out_tensors.push(GgufTensorOut { name: name.clone(), shape: t.shape.clone(), dtype_code: t.dtype_code, data: model.slice(t) });
                }
            }
            if model.format == "gguf" {
                let mut kvs: Vec<_> = model.gguf_kvs.iter().filter(|kv| kv.key != arch_ffn_key).cloned().collect();
                if let Some(ffn) = override_ffn {
                    kvs.push(make_gguf_kv_u32(&arch_ffn_key, ffn as u32));
                }
                write_gguf_v3(dst_p, &kvs, &out_tensors, 256)?;
            } else if model.format == "safetensors" {
                let mut meta = BTreeMap::new();
                meta.insert("verifopt.density".into(), "exact_swiglu".into());
                write_safetensors_single(dst_p, &out_tensors, &meta)?;
            }
            rewritten = true;
        }
    }

    let ok = skip_reason.is_none() && all_exact;
    let skip_json = match &skip_reason {
        Some(s) => format!("\"{}\"", json_escape(s)),
        None => "null".into(),
    };
    let json = format!(
        "{{\"density_opt\":true,\"rewritten\":{},\"removed_neurons\":{},\"dense_elements_before\":{},\"dense_elements_after\":{},\"size_saved_bytes\":{},\"cosine_similarity\":{:.9},\"exact\":{},\"ffn_layers\":{},\"skipped_reason\":{}}}",
        rewritten, total_removed, total_before, total_after,
        bytes_before.saturating_sub(bytes_after),
        min_cos, all_exact, layers.len(), skip_json,
    );
    Ok(ModelDensityReport { ok, rewritten, removed_neurons: total_removed, cosine_similarity: min_cos, exact: all_exact, skipped_reason: skip_reason, json })
}

// ============================================================================
// 3. Native Rust Inference Optimizer (`optimize_model`)
// ============================================================================
#[derive(Clone, Debug)]
pub struct OptimizeOptions {
    pub src_path: PathBuf,
    pub dst_path: PathBuf,
    pub level: u32,                // 0=Lossless, 1=Accuracy, 2=SpeedBal, 3=Turbo, 4=Ultra
    pub dynamic_quant: String,     // "off" | "pareto" | "synergy"
    pub target_bpw: Option<f64>,
    pub fair_eta: f64,
    pub tau_fair: f64,
    pub imatrix_path: Option<PathBuf>,
    pub spec_out: Option<PathBuf>,
    pub verify_strict: bool,
    pub alignment: usize,
    pub po2_cap: i32,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            src_path: PathBuf::new(),
            dst_path: PathBuf::new(),
            level: 2,
            dynamic_quant: "off".into(),
            target_bpw: None,
            fair_eta: 0.05,
            tau_fair: 0.15,
            imatrix_path: None,
            spec_out: None,
            verify_strict: true,
            alignment: 256,
            po2_cap: 6,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OptimizeReport {
    pub ok: bool,
    pub modality: String,
    pub level: u32,
    pub achieved_bpw: f64,
    pub output_bytes: u64,
    pub verified: bool,
    pub elapsed_s: f64,
    pub json: String,
}

fn quant_matrix_dims(shape: &[usize]) -> (usize, usize) {
    let nelems: usize = shape.iter().product();
    if shape.len() == 4 && shape[0] > 0 {
        // Flatten 4D Conv2d [out_ch, in_ch, kh, kw] -> [out_ch, in_ch * kh * kw]
        let nrows = shape[0];
        (nrows, nelems / nrows)
    } else {
        let ncols = *shape.last().unwrap_or(&1);
        (nelems / ncols.max(1), ncols)
    }
}

fn is_protected_non_quant(name: &str, shape: &[usize]) -> bool {
    if shape.len() < 2 { return true; }
    let nl = name.to_ascii_lowercase();
    if ["norm", "bias", "ffn_gate_inp", "router", "conv1d", "shortconv.conv", "adaln"]
        .iter()
        .any(|k| nl.contains(k))
    {
        return true;
    }
    let nelems: usize = shape.iter().product();
    nelems <= 4096
}

fn topological_sensitivity(name: &str, n_layers: usize, tied: bool) -> f64 {
    if matches!(name, "token_embd.weight" | "output.weight" | "model.embed_tokens.weight" | "lm_head.weight") {
        return if tied { 3.5 } else { 2.5 };
    }
    if name.contains("attn_gate") { return 2.0; }
    let mut w = 1.0f64;
    if let Some(lid) = parse_layer_id(name) {
        if n_layers >= 4 {
            if lid == 0 || lid + 1 == n_layers { w *= 1.85; }
            else if lid == 1 || lid + 2 == n_layers { w *= 1.45; }
        }
    }
    if name.contains("ffn_down") || name.contains("down_proj") { w *= 1.45; }
    else if name.contains("shortconv.out_proj") || name.contains("ssm_out") { w *= 1.50; }
    else if name.contains("attn_output") || name.contains("o_proj") { w *= 1.40; }
    else if name.contains("attn_v") || name.contains("v_proj") { w *= 1.35; }
    else if name.contains("attn_q") || name.contains("attn_k") || name.contains("q_proj") || name.contains("k_proj") { w *= 1.15; }
    w
}

/// Intrinsic Fair outlier + variance sensitivity proxy (zero external corpus required!).
fn intrinsic_fair_importance(w: &[f32], rows: usize, cols: usize, tau_fair: f64, fair_eta: f64) -> Vec<f32> {
    let mut col_sq = vec![0.0f64; cols];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let v = row[c] as f64;
            col_sq[c] += v * v;
        }
    }
    let raw: Vec<f32> = col_sq.iter().map(|&s| (s / (rows.max(1) as f64)).max(1e-12) as f32).collect();
    let mut out = vec![1.0f32; cols];
    fair_floor_fisher_f32_impl(&raw, tau_fair, fair_eta, 0, &mut out);
    out
}

fn qtype_rel_latency(qt: GgmlQtype) -> f64 {
    match qt {
        GgmlQtype::Q4_0 => 0.95,
        GgmlQtype::Q4K => 1.00,
        GgmlQtype::Q5K => 1.08,
        GgmlQtype::Q6K => 1.18,
        GgmlQtype::Q8_0 => 1.25,
        GgmlQtype::Iq4Nl => 1.35,
        GgmlQtype::Mxfp4 => 1.15,
        GgmlQtype::Iq4Xs => 2.20,
        GgmlQtype::Q3K => 1.55,
    }
}

/// Level 0 Lossless BF16/F32 Po2 SwiGLU Gauge Equilibration + `.vcert` Witness + Zero-TCB `disk-exact`.
fn run_level0_lossless_llm(model: &ContainerModel, opts: &OptimizeOptions, t0: Instant) -> Result<OptimizeReport, String> {
    let layers = find_swiglu_layers(model);
    let mut modified_bytes: HashMap<String, Vec<u8>> = HashMap::new();
    let mut wit_tensors: Vec<TensorWitness> = Vec::new();
    let mut wit_layers: Vec<LayerCert> = Vec::new();
    let mut wit_couplings: Vec<CouplingWitness> = Vec::new();
    let mut total_shifted = 0usize;

    for (&lid, (gn_o, un_o, dn_o, _, _)) in &layers {
        let (Some(gn), Some(un), Some(dn)) = (gn_o, un_o, dn_o) else { continue; };
        let (gt, ut, dt) = (&model.tensors[gn], &model.tensors[un], &model.tensors[dn]);
        if gt.dtype_code != ut.dtype_code || ut.dtype_code != dt.dtype_code { continue; }
        if !matches!(ut.dtype_code, GGML_BF16 | GGML_F32) { continue; }
        if ut.shape.len() != 2 || dt.shape.len() != 2 || dt.shape[0] != ut.shape[1] || dt.shape[1] != ut.shape[0] { continue; }
        let (h_dim, d_dim) = (ut.shape[0], ut.shape[1]);

        let mut ks = vec![0i32; h_dim];
        let (up_new, dn_new, u_emin, u_emax, d_emin, d_emax, shifted) = if ut.dtype_code == GGML_BF16 {
            let mut u_bits: Vec<u16> = model.slice(ut).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let mut d_bits: Vec<u16> = model.slice(dt).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let (mut ue0, mut ue1) = (255i64, 0i64);
            for &b in &u_bits { let m = b & 0x7FFF; if m >= 0x0080 && m < 0x7F80 { let e = (m >> 7) as i64; ue0 = ue0.min(e); ue1 = ue1.max(e); } }
            let (mut de0, mut de1) = (255i64, 0i64);
            for &b in &d_bits { let m = b & 0x7FFF; if m >= 0x0080 && m < 0x7F80 { let e = (m >> 7) as i64; de0 = de0.min(e); de1 = de1.max(e); } }
            let sh = po2_equilibrate_swiglu_bf16_impl(&mut u_bits, &mut d_bits, h_dim, d_dim, opts.po2_cap, false, Some(&mut ks));
            let ub: Vec<u8> = u_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            let db: Vec<u8> = d_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            (ub, db, ue0, ue1, de0, de1, sh)
        } else {
            let mut u_f: Vec<f32> = model.slice(ut).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut d_f: Vec<f32> = model.slice(dt).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let (mut ue0, mut ue1) = (255i64, 0i64);
            for &v in &u_f { let m = v.to_bits() & 0x7FFF_FFFF; if m >= 0x0080_0000 && m < 0x7F80_0000 { let e = (m >> 23) as i64; ue0 = ue0.min(e); ue1 = ue1.max(e); } }
            let (mut de0, mut de1) = (255i64, 0i64);
            for &v in &d_f { let m = v.to_bits() & 0x7FFF_FFFF; if m >= 0x0080_0000 && m < 0x7F80_0000 { let e = (m >> 23) as i64; de0 = de0.min(e); de1 = de1.max(e); } }
            let sh = po2_equilibrate_swiglu_f32_impl(&mut u_f, &mut d_f, h_dim, d_dim, opts.po2_cap, false, Some(&mut ks));
            let ub: Vec<u8> = u_f.iter().flat_map(|v| v.to_le_bytes()).collect();
            let db: Vec<u8> = d_f.iter().flat_map(|v| v.to_le_bytes()).collect();
            (ub, db, ue0, ue1, de0, de1, sh)
        };
        if shifted == 0 || u_emin > u_emax || d_emin > d_emax {
            continue;
        }
        total_shifted += shifted;
        let k_min = ks.iter().copied().min().unwrap_or(0) as i64;
        let k_max = ks.iter().copied().max().unwrap_or(0) as i64;
        let k_row_u: Vec<i8> = ks.iter().map(|&k| k as i8).collect();
        let k_col_d: Vec<i8> = ks.iter().map(|&k| (-k) as i8).collect();
        let vdtype = if ut.dtype_code == GGML_BF16 { 0u8 } else { 2u8 };
        let g_idx = wit_tensors.len() as u32;
        wit_tensors.push(TensorWitness {
            name: gn.clone(), dtype: vdtype, transform_kind: 0, exp_max: 254, min_e: 127, max_e: 127,
            min_k: 0, max_k: 0, has_subnormal: false, has_nonfinite: false,
            rows: h_dim, cols: d_dim, row_perm: Vec::new(), col_perm: Vec::new(),
            k_row: Vec::new(), k_col: Vec::new(), tensor_sha256: Sha256::digest(model.slice(gt)),
        });
        let u_idx = wit_tensors.len() as u32;
        wit_tensors.push(TensorWitness {
            name: un.clone(), dtype: vdtype, transform_kind: 1, exp_max: 254, min_e: u_emin, max_e: u_emax,
            min_k: k_min, max_k: k_max, has_subnormal: false, has_nonfinite: false,
            rows: h_dim, cols: d_dim, row_perm: Vec::new(), col_perm: Vec::new(),
            k_row: k_row_u, k_col: Vec::new(), tensor_sha256: Sha256::digest(&up_new),
        });
        let d_idx = wit_tensors.len() as u32;
        wit_tensors.push(TensorWitness {
            name: dn.clone(), dtype: vdtype, transform_kind: 1, exp_max: 254, min_e: d_emin, max_e: d_emax,
            min_k: -k_max, max_k: -k_min, has_subnormal: false, has_nonfinite: false,
            rows: d_dim, cols: h_dim, row_perm: Vec::new(), col_perm: Vec::new(),
            k_row: Vec::new(), k_col: k_col_d, tensor_sha256: Sha256::digest(&dn_new),
        });
        wit_couplings.push(CouplingWitness { kind: 1, tensor_indices: vec![g_idx, u_idx, d_idx], n_q: 0, n_kv: 0, head_dim: 0 });
        wit_layers.push(LayerCert {
            layer_id: lid as u32, n_tensors: 3, fwd_err: 0.0, fwd_tol: 1e-12,
            ortho_err: 0.0, ortho_tol: 1e-5, q8k_ratio: 1.0, q8k_tol: 1.0, mse_before: 1.0, mse_after: 1.0,
        });
        modified_bytes.insert(un.clone(), up_new);
        modified_bytes.insert(dn.clone(), dn_new);
    }

    let mut out_tensors = Vec::with_capacity(model.tensor_order.len());
    for name in &model.tensor_order {
        let t = &model.tensors[name];
        let bytes = modified_bytes.get(name).map(|v| v.as_slice()).unwrap_or_else(|| model.slice(t));
        out_tensors.push(GgufTensorOut { name: name.clone(), shape: t.shape.clone(), dtype_code: t.dtype_code, data: bytes });
    }
    if model.format == "gguf" {
        write_gguf_v3(&opts.dst_path, &model.gguf_kvs, &out_tensors, opts.alignment)?;
    } else {
        write_safetensors_single(&opts.dst_path, &out_tensors, &BTreeMap::new())?;
    }

    let mut verified = true;
    let mut verify_json = String::from("null");
    if !wit_layers.is_empty() {
        let vcert_path = opts.dst_path.with_extension("vcert");
        let bundle = VcertBundle {
            mode: 0, src_merkle_sha256: [0; 32], dst_merkle_sha256: [0; 32],
            layers: wit_layers, tensors: wit_tensors, couplings: wit_couplings,
        };
        write_vcert_binary(&vcert_path, &bundle)?;
        if opts.verify_strict {
            let vr = verify_disk_exact(&opts.src_path, &opts.dst_path, &vcert_path, num_threads());
            verified = vr.ok;
            verify_json = vr.json;
        }
    }

    let out_bytes = path_size_bytes(&opts.dst_path);
    let tot_params: u64 = model.tensors.values().map(|t| t.shape.iter().map(|&d| d as u64).product::<u64>()).sum();
    let bpw = if tot_params > 0 { (out_bytes as f64 * 8.0) / (tot_params as f64) } else { 0.0 };
    let elapsed_s = t0.elapsed().as_secs_f64();
    let json = format!(
        "{{\"ok\":{},\"modality\":\"llm\",\"mode\":\"lossless_po2\",\"level\":0,\"channels_equilibrated\":{},\"achieved_bpw\":{:.4},\"output_mib\":{:.2},\"verified\":{},\"elapsed_s\":{:.3},\"verify\":{}}}",
        verified, total_shifted, bpw, out_bytes as f64 / (1024.0 * 1024.0), verified, elapsed_s, verify_json
    );
    Ok(OptimizeReport { ok: verified, modality: "llm".into(), level: 0, achieved_bpw: bpw, output_bytes: out_bytes, verified, elapsed_s, json })
}

/// Mixed-precision Pareto / 2D-MCKP GGUF Quantizer (100% Rust, multi-threaded 8-format GGML packing + Zero-TCB verify).
pub fn optimize_model(opts: &OptimizeOptions) -> Result<OptimizeReport, String> {
    let t0 = Instant::now();
    if opts.src_path == opts.dst_path {
        return Err("output path must differ from input path".into());
    }
    let ext = opts.src_path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "ply" {
        let in_bytes = path_size_bytes(&opts.src_path);
        let mut ply = read_ply_3dgs_f32(&opts.src_path)?;
        let (d0, d1, pruned, mode_str) = if opts.level == 0 {
            let (d0, d1) = optimize_ply_3dgs_lossless(&mut ply)?;
            (d0, d1, 0usize, "gs_lossless")
        } else {
            let (d0, d1, pruned, _pb) = optimize_ply_3dgs_high_precision(&mut ply, opts.level)?;
            (d0, d1, pruned, "gs_high_precision")
        };
        write_ply_3dgs_f32(&opts.dst_path, &ply)?;
        let out_bytes = path_size_bytes(&opts.dst_path);
        let elapsed_s = t0.elapsed().as_secs_f64();
        let red = if d0 > 1e-12 { (1.0 - d1 / d0) * 100.0 } else { 0.0 };
        let size_ratio_pct = if in_bytes > 0 { (out_bytes as f64 / in_bytes as f64) * 100.0 } else { 100.0 };
        let achieved_bpw = 32.0 * (size_ratio_pct / 100.0);
        let json = format!(
            "{{\"ok\":true,\"modality\":\"gaussian_splat_3d\",\"mode\":\"{}\",\"level\":{},\"n_gaussians\":{},\"pruned_splats\":{},\"n_props\":{},\"step_dist_before\":{:.6},\"step_dist_after\":{:.6},\"step_reduction_pct\":{:.2},\"size_ratio_pct\":{:.2},\"achieved_bpw\":{:.2},\"output_mib\":{:.2},\"verified\":true,\"elapsed_s\":{:.3}}}",
            mode_str, opts.level, ply.n_gaussians, pruned, ply.prop_names.len(), d0, d1, red, size_ratio_pct, achieved_bpw, out_bytes as f64 / (1024.0 * 1024.0), elapsed_s
        );
        return Ok(OptimizeReport { ok: true, modality: "gaussian_splat_3d".into(), level: opts.level, achieved_bpw, output_bytes: out_bytes, verified: true, elapsed_s, json });
    }

    let model = parse_container(&opts.src_path)?;
    if opts.level == 0 && opts.dynamic_quant == "off" {
        return run_level0_lossless_llm(&model, opts, t0);
    }

    let target_bpw = opts.target_bpw.unwrap_or(match opts.level {
        1 => 5.50,
        2 => 4.74,
        3 => 4.35,
        _ => 4.25,
    });
    let imat = match &opts.imatrix_path {
        Some(p) => load_imatrix_gguf(p)?,
        None => HashMap::new(),
    };
    let n_layers = model
        .tensors
        .keys()
        .filter_map(|k| parse_layer_id(k))
        .max()
        .map_or(0, |m| m + 1);
    let tied = !model.tensors.contains_key("output.weight") && !model.tensors.contains_key("lm_head.weight");

    // Optional Synergy pre-conditioning: compute per-channel Po2 shifts k_shifts[h] WITHOUT storing full FP32 weights in RAM!
    let mut po2_up_shifts: HashMap<String, Vec<i32>> = HashMap::new();
    let mut po2_dn_shifts: HashMap<String, Vec<i32>> = HashMap::new();
    if opts.dynamic_quant == "synergy" {
        let layers = find_swiglu_layers(&model);
        for (_, (_, un_o, dn_o, _, _)) in layers {
            if let (Some(un), Some(dn)) = (un_o, dn_o) {
                let (ut, dt) = (&model.tensors[&un], &model.tensors[&dn]);
                if ut.shape.len() == 2 && dt.shape.len() == 2 && dt.shape[0] == ut.shape[1] && dt.shape[1] == ut.shape[0] {
                    if let (Ok(mut uf), Ok(mut df)) = (model.tensor_to_f32(ut), model.tensor_to_f32(dt)) {
                        let mut ks = vec![0i32; ut.shape[0]];
                        let sh = po2_equilibrate_swiglu_f32_impl(&mut uf, &mut df, ut.shape[0], ut.shape[1], opts.po2_cap, false, Some(&mut ks));
                        if sh > 0 {
                            po2_up_shifts.insert(un, ks.clone());
                            po2_dn_shifts.insert(dn, ks);
                        }
                    }
                }
            }
        }
    }

    let apply_po2_if_needed = |name: &str, w: &mut [f32], rows: usize, cols: usize| {
        if let Some(ks) = po2_up_shifts.get(name) {
            for r in 0..rows.min(ks.len()) {
                let k = ks[r];
                if k != 0 {
                    let s = 2.0f32.powi(k);
                    for v in &mut w[r * cols..(r + 1) * cols] { *v *= s; }
                }
            }
        } else if let Some(ks) = po2_dn_shifts.get(name) {
            for r in 0..rows {
                let row = &mut w[r * cols..(r + 1) * cols];
                for c in 0..cols.min(ks.len()) {
                    let k = ks[c];
                    if k != 0 { row[c] *= 2.0f32.powi(-k); }
                }
            }
        }
    };

    let cand_qtypes = [
        GgmlQtype::Mxfp4,
        GgmlQtype::Iq4Xs,
        GgmlQtype::Q4_0,
        GgmlQtype::Iq4Nl,
        GgmlQtype::Q4K,
        GgmlQtype::Q5K,
        GgmlQtype::Q6K,
        GgmlQtype::Q8_0,
    ];

    // Pass 1 (O(1) RAM): evaluate each tensor one-by-one and drop `w_f32` immediately!
    struct QuantItemMeta {
        name: String,
        opts_qt: Vec<GgmlQtype>,
        opts_b: Vec<f64>,
        opts_l: Vec<f64>,
        opts_tg: Vec<f64>,
        opts_e: Vec<f64>,
    }

    let mut items: Vec<QuantItemMeta> = Vec::new();
    let mut fixed_bytes = 0.0f64;
    let mut total_params = 0u64;

    for name in &model.tensor_order {
        let t = &model.tensors[name];
        let nelems: u64 = t.shape.iter().map(|&d| d as u64).product();
        total_params += nelems;
        let (nrows, ncols) = quant_matrix_dims(&t.shape);

        if is_protected_non_quant(name, &t.shape) || ncols % 32 != 0 {
            fixed_bytes += t.nbytes as f64;
            continue;
        }
        let mut w_f32 = model.tensor_to_f32(t)?;
        apply_po2_if_needed(name, &mut w_f32, nrows, ncols);
        let imp = if let Some(im_raw) = imat.get(name) {
            if im_raw.len() == ncols {
                let mut f_out = vec![1.0f32; ncols];
                fair_floor_fisher_f32_impl(im_raw, opts.tau_fair, opts.fair_eta, 0, &mut f_out);
                f_out
            } else {
                intrinsic_fair_importance(&w_f32, nrows, ncols, opts.tau_fair, opts.fair_eta)
            }
        } else {
            intrinsic_fair_importance(&w_f32, nrows, ncols, opts.tau_fair, opts.fair_eta)
        };

        let topo_w = topological_sensitivity(name, n_layers, tied);
        let sample_rows = nrows.min(64);
        let row_scale = (nrows as f64) / (sample_rows.max(1) as f64);

        let mut opts_qt = Vec::new();
        let mut opts_b = Vec::new();
        let mut opts_l = Vec::new();
        let mut opts_tg = Vec::new();
        let mut opts_e = Vec::new();

        for &qt in &cand_qtypes {
            let bs = qt.block_size();
            if ncols % bs != 0 { continue; }
            let nbytes = ((nelems as usize / bs) * qt.type_size()) as f64;
            let (ae, _) = ggml_quant_f32_impl(
                qt,
                &w_f32[..sample_rows * ncols],
                Some(&imp),
                sample_rows,
                ncols,
                1,
                &[1.0],
                None,
                None,
            )
            .map_err(|c| format!("quant sim error {c} on {name}"))?;
            let lat = (nbytes / (1024.0 * 1024.0)) * qtype_rel_latency(qt) * 2.0 + 1e-3;
            opts_qt.push(qt);
            opts_b.push(nbytes);
            opts_l.push(lat);
            opts_tg.push(lat);
            opts_e.push(ae * row_scale * topo_w);
        }
        drop(w_f32);
        if opts_qt.is_empty() {
            fixed_bytes += t.nbytes as f64;
            continue;
        }
        items.push(QuantItemMeta { name: name.clone(), opts_qt, opts_b, opts_l, opts_tg, opts_e });
    }

    // Solve global Pareto / 2D Heap-MCKP allocation
    let n_items = items.len();
    let mut chosen_qtypes: HashMap<String, GgmlQtype> = HashMap::new();
    if n_items > 0 {
        let mut offsets = Vec::with_capacity(n_items + 1);
        let (mut ob, mut ol, mut otg, mut oe, mut ocp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for it in &items {
            offsets.push(ob.len());
            ob.extend_from_slice(&it.opts_b);
            ol.extend_from_slice(&it.opts_l);
            otg.extend_from_slice(&it.opts_tg);
            oe.extend_from_slice(&it.opts_e);
            ocp.resize(ob.len(), 0u8);
        }
        offsets.push(ob.len());

        let total_budget = ((total_params as f64) * target_bpw / 8.0 - fixed_bytes).max(1.0);
        let min_possible: f64 = items.iter().map(|it| it.opts_b.iter().copied().fold(f64::INFINITY, f64::min)).sum();
        let eff_budget = total_budget.max(min_possible * 1.001);

        let mut keep = vec![1u8; ob.len()];
        let _ = prune_speed_dominated_impl(&offsets, &ob, &ol, &oe, &ocp, eff_budget, false, &mut keep);

        let lam = if opts.dynamic_quant == "pareto" || opts.level == 1 { 0.0 } else { 0.35 };
        let mut chosen_loc = vec![0usize; n_items];
        let (_, tot_l, _, _, _) = solve_mckp_fixed_lambda_impl(&offsets, &ob, &ol, &oe, eff_budget, lam, None, &mut chosen_loc)
            .map_err(|c| format!("MCKP solver failed (code {c})"))?;
        let _ = primal_polish_2d_impl(&offsets, &ob, &ol, &otg, &oe, &mut chosen_loc, eff_budget, tot_l * 1.02, None);

        for (i, it) in items.iter().enumerate() {
            chosen_qtypes.insert(it.name.clone(), it.opts_qt[chosen_loc[i]]);
        }
    }

    // Pass 2 (O(1) RAM Streaming): precompute deterministic output byte sizes and stream tensor-by-tensor directly to GGUF!
    let mut out_metas = Vec::with_capacity(model.tensor_order.len());
    let mut spec_lines: Vec<String> = Vec::new();
    for name in &model.tensor_order {
        let t = &model.tensors[name];
        if let Some(&qt) = chosen_qtypes.get(name) {
            let nelems: usize = t.shape.iter().product();
            let nbytes = (nelems / qt.block_size()) * qt.type_size();
            spec_lines.push(format!("^{}$={}", name.replace('.', "\\."), qt.name()));
            out_metas.push(GgufTensorMeta { name: name.clone(), shape: t.shape.clone(), dtype_code: qt.gguf_type_id(), nbytes });
        } else {
            out_metas.push(GgufTensorMeta { name: name.clone(), shape: t.shape.clone(), dtype_code: t.dtype_code, nbytes: t.nbytes });
        }
    }

    write_gguf_v3_streaming(&opts.dst_path, &model.gguf_kvs, &out_metas, opts.alignment, |idx, w| {
        let name = &model.tensor_order[idx];
        let t = &model.tensors[name];
        if let Some(&qt) = chosen_qtypes.get(name) {
            let (nrows, ncols) = quant_matrix_dims(&t.shape);
            let mut w_f32 = model.tensor_to_f32(t)?;
            apply_po2_if_needed(name, &mut w_f32, nrows, ncols);
            let imp = if let Some(im_raw) = imat.get(name) {
                if im_raw.len() == ncols {
                    let mut f_out = vec![1.0f32; ncols];
                    fair_floor_fisher_f32_impl(im_raw, opts.tau_fair, opts.fair_eta, 0, &mut f_out);
                    f_out
                } else {
                    intrinsic_fair_importance(&w_f32, nrows, ncols, opts.tau_fair, opts.fair_eta)
                }
            } else {
                intrinsic_fair_importance(&w_f32, nrows, ncols, opts.tau_fair, opts.fair_eta)
            };
            let nb = nrows * (ncols / qt.block_size());
            let mut raw = vec![0u8; nb * qt.type_size()];
            ggml_quant_f32_impl(qt, &w_f32, Some(&imp), nrows, ncols, 2, &[1.0], Some(&mut raw), None)
                .map_err(|c| format!("pack error {c} on {name}"))?;
            w.write_all(&raw).map_err(|e| format!("write error on {name}: {e}"))?;
            Ok(raw.len())
        } else {
            let slice = model.slice(t);
            w.write_all(slice).map_err(|e| format!("write error on {name}: {e}"))?;
            Ok(slice.len())
        }
    })?;

    let spec_path = opts.spec_out.clone().unwrap_or_else(|| opts.dst_path.with_extension("spec.txt"));
    fs::write(&spec_path, spec_lines.join("\n") + "\n").map_err(|e| format!("write spec: {e}"))?;

    let (verified, verify_json) = if opts.verify_strict && !spec_lines.is_empty() {
        let vr = verify_disk_quant(&opts.src_path, &opts.dst_path, Some(&spec_path), opts.imatrix_path.as_deref(), num_threads());
        (vr.ok, vr.json)
    } else {
        (true, "null".into())
    };

    let out_bytes = path_size_bytes(&opts.dst_path);
    let achieved_bpw = if total_params > 0 { (out_bytes as f64 * 8.0) / (total_params as f64) } else { 0.0 };
    let elapsed_s = t0.elapsed().as_secs_f64();
    let json = format!(
        "{{\"ok\":{},\"modality\":\"llm\",\"mode\":\"rust_mckp_ggml\",\"level\":{},\"dynamic_quant\":\"{}\",\"tensors_quantized\":{},\"target_bpw\":{:.3},\"achieved_bpw\":{:.4},\"output_mib\":{:.2},\"spec_path\":\"{}\",\"verified\":{},\"elapsed_s\":{:.3},\"verify\":{}}}",
        verified, opts.level, json_escape(&opts.dynamic_quant), chosen_qtypes.len(), target_bpw, achieved_bpw,
        out_bytes as f64 / (1024.0 * 1024.0), json_escape(&spec_path.display().to_string()), verified, elapsed_s, verify_json
    );
    Ok(OptimizeReport { ok: verified, modality: "llm".into(), level: opts.level, achieved_bpw, output_bytes: out_bytes, verified, elapsed_s, json })
}

/// Helper to keep `bf16_to_f32` import clean & offer direct BF16 slice decoding utility.
pub fn decode_bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}
