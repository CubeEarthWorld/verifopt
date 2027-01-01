//! Zero-TCB Direct Disk-Byte & Formally Verified Reflection Core Verifier.
//!
//! Tier-1 decision predicates mirror `proofs/verifopt_complete.mlw::VerifiedReflectionCoreC`
//! (and `tools/verif_core_extracted.c`) identically in pure `i64` arithmetic.
//! Supports: `witness`, `disk-exact`, `disk-quant`, and `auto` modes + `.vcert` writer.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::containers::{
    dequant_row_checked, ggml_block_info, ggml_code_to_name, ggml_name_to_code, hex_encode,
    json_escape, parse_container, parse_gguf, BinReader, Sha256, GGML_BF16, GGML_F16, GGML_F32,
    GGML_IQ3_S, GGML_IQ3_XXS, GGML_IQ4_NL, GGML_IQ4_XS, GGML_MXFP4, GGML_Q3_K, GGML_Q4_0,
    GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
};

// ============================================================================
// 1. Formally Proven Tier-1 Decision Core (`VerifiedReflectionCoreC` mirror)
// ============================================================================
const F64_POS_INF_BITS: i64 = 9218868437227405312; // 0x7ff0_0000_0000_0000

#[inline(always)]
pub const fn check_f64_nonneg_le_core(a: i64, b: i64) -> i64 {
    if 0 <= a && a <= b && b < F64_POS_INF_BITS { 1 } else { 0 }
}

#[inline(always)]
pub const fn check_tensor_cert_core(
    min_e: i64,
    max_e: i64,
    min_k: i64,
    max_k: i64,
    exp_max: i64,
    has_subnormal: i64,
    has_nonfinite: i64,
    parse_ok: i64,
) -> i64 {
    if parse_ok != 1 || has_subnormal != 0 || has_nonfinite != 0 {
        return 0;
    }
    if !(exp_max == 30 || exp_max == 254) {
        return 0;
    }
    if !(1 <= min_e && min_e <= max_e && max_e <= exp_max) {
        return 0;
    }
    let neg_emax = -exp_max;
    if !(neg_emax <= min_k && min_k <= max_k && max_k <= exp_max) {
        return 0;
    }
    let lo_after = min_e + min_k;
    let hi_after = max_e + max_k;
    if 1 <= lo_after && hi_after <= exp_max { 1 } else { 0 }
}

#[inline(always)]
pub const fn check_layer_cert_core(
    n_tensors: i64,
    parse_ok: i64,
    fwd_err_b: i64,
    fwd_tol_b: i64,
    ortho_err_b: i64,
    ortho_tol_b: i64,
    q8k_ratio_b: i64,
    q8k_tol_b: i64,
    mse_before_b: i64,
    mse_after_b: i64,
) -> i64 {
    if parse_ok != 1 || n_tensors <= 0 {
        return 0;
    }
    if check_f64_nonneg_le_core(fwd_err_b, fwd_tol_b) == 1
        && check_f64_nonneg_le_core(ortho_err_b, ortho_tol_b) == 1
        && check_f64_nonneg_le_core(q8k_ratio_b, q8k_tol_b) == 1
        && check_f64_nonneg_le_core(mse_after_b, mse_before_b) == 1
    {
        1
    } else {
        0
    }
}

#[inline(always)]
pub const fn check_global_summary_core(
    n_layers: i64,
    n_tensors: i64,
    n_failed: i64,
    sum_before_b: i64,
    sum_after_b: i64,
) -> i64 {
    if n_layers > 0
        && n_tensors > 0
        && n_failed == 0
        && check_f64_nonneg_le_core(sum_after_b, sum_before_b) == 1
    {
        1
    } else {
        0
    }
}

#[inline(always)]
fn f64_to_why3_bits(x: f64) -> i64 {
    if x.is_nan() {
        0x7ff8_0000_0000_0000u64 as i64
    } else if x == 0.0 {
        0
    } else {
        x.to_bits() as i64
    }
}

#[inline(always)]
fn fast_packed_u16_exact<const ONE_EXP: u16, const INF_EXP: u16, const EXP_MAX: i64, const MANT_BITS: u32>(
    b0: u16,
    b1: u16,
    net_k: i64,
) -> bool {
    let mag0 = b0 & 0x7FFF;
    if mag0 == 0 {
        return (b1 & 0x7FFF) == 0;
    }
    if mag0 < ONE_EXP || mag0 >= INF_EXP || net_k < -EXP_MAX || net_k > EXP_MAX {
        return false;
    }
    let delta = (net_k as i32) << MANT_BITS;
    let mag_next = i32::from(mag0) + delta;
    mag_next >= i32::from(ONE_EXP)
        && mag_next < i32::from(INF_EXP)
        && i32::from(b1) == i32::from(b0) + delta
}

#[inline(always)]
fn fast_zero_shift_u16_exact<const ONE_EXP: u16, const INF_EXP: u16>(b0: u16, b1: u16) -> bool {
    let mag0 = b0 & 0x7FFF;
    if mag0 == 0 {
        return (b1 & 0x7FFF) == 0;
    }
    b0 == b1 && mag0 >= ONE_EXP && mag0 < INF_EXP
}

#[inline(always)]
fn fast_packed_u32_exact(b0: u32, b1: u32, net_k: i64) -> bool {
    const ONE_EXP: u32 = 0x0080_0000;
    const INF_EXP: u32 = 0x7F80_0000;
    const EXP_MAX: i64 = 254;
    let mag0 = b0 & 0x7FFF_FFFF;
    if mag0 == 0 {
        return (b1 & 0x7FFF_FFFF) == 0;
    }
    if mag0 < ONE_EXP || mag0 >= INF_EXP || net_k < -EXP_MAX || net_k > EXP_MAX {
        return false;
    }
    let delta = net_k << 23;
    let mag_next = i64::from(mag0) + delta;
    mag_next >= i64::from(ONE_EXP)
        && mag_next < i64::from(INF_EXP)
        && i64::from(b1) == i64::from(b0) + delta
}

#[inline(always)]
fn fast_zero_shift_u32_exact(b0: u32, b1: u32) -> bool {
    const ONE_EXP: u32 = 0x0080_0000;
    const INF_EXP: u32 = 0x7F80_0000;
    let mag0 = b0 & 0x7FFF_FFFF;
    if mag0 == 0 {
        return (b1 & 0x7FFF_FFFF) == 0;
    }
    b0 == b1 && mag0 >= ONE_EXP && mag0 < INF_EXP
}

// ============================================================================
// 2. Binary `.vcert` V3 Structures, Parser, and Writer
// ============================================================================
#[derive(Clone, Debug)]
pub struct LayerCert {
    pub layer_id: u32,
    pub n_tensors: u32,
    pub fwd_err: f64,
    pub fwd_tol: f64,
    pub ortho_err: f64,
    pub ortho_tol: f64,
    pub q8k_ratio: f64,
    pub q8k_tol: f64,
    pub mse_before: f64,
    pub mse_after: f64,
}

#[derive(Clone, Debug)]
pub struct TensorWitness {
    pub name: String,
    pub dtype: u8,
    pub transform_kind: u8,
    pub exp_max: i64,
    pub min_e: i64,
    pub max_e: i64,
    pub min_k: i64,
    pub max_k: i64,
    pub has_subnormal: bool,
    pub has_nonfinite: bool,
    pub rows: usize,
    pub cols: usize,
    pub row_perm: Vec<u32>,
    pub col_perm: Vec<u32>,
    pub k_row: Vec<i8>,
    pub k_col: Vec<i8>,
    pub tensor_sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct CouplingWitness {
    pub kind: u8,
    pub tensor_indices: Vec<u32>,
    pub n_q: u32,
    pub n_kv: u32,
    pub head_dim: u32,
}

#[derive(Clone, Debug)]
pub struct VcertBundle {
    pub mode: u8,
    pub src_merkle_sha256: [u8; 32],
    pub dst_merkle_sha256: [u8; 32],
    pub layers: Vec<LayerCert>,
    pub tensors: Vec<TensorWitness>,
    pub couplings: Vec<CouplingWitness>,
}

pub fn write_vcert_binary(path: &Path, bundle: &VcertBundle) -> Result<(), String> {
    let mut out = Vec::new();
    out.extend_from_slice(b"VOPT3\0\0\0");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.push(bundle.mode);
    out.push(0u8);
    out.extend_from_slice(&(bundle.layers.len() as u32).to_le_bytes());
    out.extend_from_slice(&(bundle.tensors.len() as u32).to_le_bytes());
    out.extend_from_slice(&(bundle.couplings.len() as u32).to_le_bytes());
    out.extend_from_slice(&bundle.src_merkle_sha256);
    out.extend_from_slice(&bundle.dst_merkle_sha256);

    for l in &bundle.layers {
        out.extend_from_slice(&l.layer_id.to_le_bytes());
        out.extend_from_slice(&l.n_tensors.to_le_bytes());
        for v in [l.fwd_err, l.fwd_tol, l.ortho_err, l.ortho_tol, l.q8k_ratio, l.q8k_tol, l.mse_before, l.mse_after] {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    for t in &bundle.tensors {
        let nb = t.name.as_bytes();
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(nb);
        out.push(t.dtype);
        out.push(t.transform_kind);
        out.extend_from_slice(&(t.exp_max as i32).to_le_bytes());
        out.extend_from_slice(&(t.min_e as i32).to_le_bytes());
        out.extend_from_slice(&(t.max_e as i32).to_le_bytes());
        out.extend_from_slice(&(t.min_k as i32).to_le_bytes());
        out.extend_from_slice(&(t.max_k as i32).to_le_bytes());
        let flags = u8::from(t.has_subnormal) | (u8::from(t.has_nonfinite) << 1);
        out.push(flags);
        out.extend_from_slice(&(t.rows as u32).to_le_bytes());
        out.extend_from_slice(&(t.cols as u32).to_le_bytes());
        out.extend_from_slice(&(t.row_perm.len() as u32).to_le_bytes());
        for &p in &t.row_perm { out.extend_from_slice(&p.to_le_bytes()); }
        out.extend_from_slice(&(t.col_perm.len() as u32).to_le_bytes());
        for &p in &t.col_perm { out.extend_from_slice(&p.to_le_bytes()); }
        out.extend_from_slice(&(t.k_row.len() as u32).to_le_bytes());
        for &k in &t.k_row { out.push(k as u8); }
        out.extend_from_slice(&(t.k_col.len() as u32).to_le_bytes());
        for &k in &t.k_col { out.push(k as u8); }
        out.extend_from_slice(&0.0f64.to_bits().to_le_bytes());
        out.extend_from_slice(&0.0f64.to_bits().to_le_bytes());
        out.extend_from_slice(&t.tensor_sha256);
    }
    for c in &bundle.couplings {
        out.push(c.kind);
        out.push(c.tensor_indices.len() as u8);
        for &i in &c.tensor_indices { out.extend_from_slice(&i.to_le_bytes()); }
        out.extend_from_slice(&c.n_q.to_le_bytes());
        out.extend_from_slice(&c.n_kv.to_le_bytes());
        out.extend_from_slice(&c.head_dim.to_le_bytes());
    }
    fs::write(path, &out).map_err(|e| format!("write {}: {e}", path.display()))
}

fn parse_vcert_binary(data: &[u8]) -> Result<VcertBundle, String> {
    let mut r = BinReader::new(data);
    if r.take(8)? != b"VOPT3\0\0\0" { return Err("invalid .vcert magic".into()); }
    let version = r.u32()?;
    if version != 3 { return Err(format!("unsupported .vcert version {version}")); }
    let mode = r.u8()?;
    let _container = r.u8()?;
    let n_layers = r.u32()? as usize;
    let n_tensors = r.u32()? as usize;
    let n_couplings = r.u32()? as usize;
    let src_merkle_sha256 = r.bytes32()?;
    let dst_merkle_sha256 = r.bytes32()?;

    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        layers.push(LayerCert {
            layer_id: r.u32()?, n_tensors: r.u32()?,
            fwd_err: r.f64_bits()?, fwd_tol: r.f64_bits()?,
            ortho_err: r.f64_bits()?, ortho_tol: r.f64_bits()?,
            q8k_ratio: r.f64_bits()?, q8k_tol: r.f64_bits()?,
            mse_before: r.f64_bits()?, mse_after: r.f64_bits()?,
        });
    }
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name_len = r.u16()? as usize;
        let name = std::str::from_utf8(r.take(name_len)?).map_err(|_| "bad utf8")?.to_string();
        let dtype = r.u8()?;
        let transform_kind = r.u8()?;
        let exp_max = i64::from(r.i32()?);
        let min_e = i64::from(r.i32()?);
        let max_e = i64::from(r.i32()?);
        let min_k = i64::from(r.i32()?);
        let max_k = i64::from(r.i32()?);
        let flags = r.u8()?;
        let rows = r.u32()? as usize;
        let cols = r.u32()? as usize;
        let rp_len = r.u32()? as usize;
        let mut row_perm = Vec::with_capacity(rp_len);
        for _ in 0..rp_len { row_perm.push(r.u32()?); }
        let cp_len = r.u32()? as usize;
        let mut col_perm = Vec::with_capacity(cp_len);
        for _ in 0..cp_len { col_perm.push(r.u32()?); }
        let kr_len = r.u32()? as usize;
        let k_row: Vec<i8> = r.take(kr_len)?.iter().map(|&b| b as i8).collect();
        let kc_len = r.u32()? as usize;
        let k_col: Vec<i8> = r.take(kc_len)?.iter().map(|&b| b as i8).collect();
        let _ = r.f64_bits()?;
        let _ = r.f64_bits()?;
        let tensor_sha256 = r.bytes32()?;
        tensors.push(TensorWitness {
            name, dtype, transform_kind, exp_max, min_e, max_e, min_k, max_k,
            has_subnormal: (flags & 1) != 0, has_nonfinite: (flags & 2) != 0,
            rows, cols, row_perm, col_perm, k_row, k_col, tensor_sha256,
        });
    }
    let mut couplings = Vec::with_capacity(n_couplings);
    for _ in 0..n_couplings {
        let kind = r.u8()?;
        let n_idx = r.u8()? as usize;
        let mut tensor_indices = Vec::with_capacity(n_idx);
        for _ in 0..n_idx { tensor_indices.push(r.u32()?); }
        couplings.push(CouplingWitness { kind, tensor_indices, n_q: r.u32()?, n_kv: r.u32()?, head_dim: r.u32()? });
    }
    Ok(VcertBundle { mode, src_merkle_sha256, dst_merkle_sha256, layers, tensors, couplings })
}

fn parse_f64_exact(s: &str) -> Result<f64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map(f64::from_bits).map_err(|_| format!("bad hex f64 '{s}'"))
    } else {
        s.parse::<f64>().map_err(|_| format!("bad f64 '{s}'"))
    }
}

fn parse_tsv(content: &str) -> Result<VcertBundle, String> {
    let mut layers = Vec::new();
    let mut tensors = Vec::new();
    for (lineno, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let cols: Vec<&str> = line.split('\t').collect();
        match cols[0] {
            "LAYER" if cols.len() == 11 => {
                layers.push(LayerCert {
                    layer_id: cols[1].parse().map_err(|_| format!("line {}", lineno + 1))?,
                    n_tensors: cols[2].parse().map_err(|_| format!("line {}", lineno + 1))?,
                    fwd_err: parse_f64_exact(cols[3])?, fwd_tol: parse_f64_exact(cols[4])?,
                    ortho_err: parse_f64_exact(cols[5])?, ortho_tol: parse_f64_exact(cols[6])?,
                    q8k_ratio: parse_f64_exact(cols[7])?, q8k_tol: parse_f64_exact(cols[8])?,
                    mse_before: parse_f64_exact(cols[9])?, mse_after: parse_f64_exact(cols[10])?,
                });
            }
            "TENSOR" if cols.len() == 10 => {
                tensors.push(TensorWitness {
                    name: format!("layer_{}_{}", cols[1], cols[2]),
                    dtype: 0, transform_kind: 1,
                    exp_max: cols[3].parse().map_err(|_| format!("line {}", lineno + 1))?,
                    min_e: cols[4].parse().map_err(|_| format!("line {}", lineno + 1))?,
                    max_e: cols[5].parse().map_err(|_| format!("line {}", lineno + 1))?,
                    min_k: cols[6].parse().map_err(|_| format!("line {}", lineno + 1))?,
                    max_k: cols[7].parse().map_err(|_| format!("line {}", lineno + 1))?,
                    has_subnormal: cols[8] == "1" || cols[8] == "true",
                    has_nonfinite: cols[9] == "1" || cols[9] == "true",
                    rows: 0, cols: 0, row_perm: Vec::new(), col_perm: Vec::new(),
                    k_row: Vec::new(), k_col: Vec::new(), tensor_sha256: [0; 32],
                });
            }
            _ => return Err(format!("line {}: malformed witness record", lineno + 1)),
        }
    }
    Ok(VcertBundle {
        mode: 0, src_merkle_sha256: [0; 32], dst_merkle_sha256: [0; 32],
        layers, tensors, couplings: Vec::new(),
    })
}

fn load_witness(path: &Path) -> Result<VcertBundle, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.starts_with(b"VOPT3\0\0\0") {
        parse_vcert_binary(&bytes)
    } else {
        parse_tsv(std::str::from_utf8(&bytes).map_err(|_| "bad utf8 TSV")?)
    }
}

fn check_bijection(perm: &[u32], expected_len: usize) -> bool {
    if perm.is_empty() { return true; }
    if perm.len() != expected_len { return false; }
    let mut seen = vec![false; expected_len];
    for &p in perm {
        let idx = p as usize;
        if idx >= expected_len || seen[idx] { return false; }
        seen[idx] = true;
    }
    true
}

fn verify_tier1(bundle: &VcertBundle) -> (bool, usize, usize, f64, f64, Option<String>) {
    let mut valid_l = 0usize;
    let mut fail = 0usize;
    let mut sum_b = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut first_fail = None;
    for l in &bundle.layers {
        let ok = check_layer_cert_core(
            i64::from(l.n_tensors), 1,
            f64_to_why3_bits(l.fwd_err), f64_to_why3_bits(l.fwd_tol),
            f64_to_why3_bits(l.ortho_err), f64_to_why3_bits(l.ortho_tol),
            f64_to_why3_bits(l.q8k_ratio), f64_to_why3_bits(l.q8k_tol),
            f64_to_why3_bits(l.mse_before), f64_to_why3_bits(l.mse_after),
        ) == 1;
        if ok { valid_l += 1; sum_b += l.mse_before; sum_a += l.mse_after; }
        else { fail += 1; if first_fail.is_none() { first_fail = Some(format!("layer_{}", l.layer_id)); } }
    }
    let mut valid_t = 0usize;
    for t in &bundle.tensors {
        let ok = if matches!(t.transform_kind, 0 | 3 | 4) {
            !t.has_nonfinite
        } else {
            check_tensor_cert_core(
                t.min_e, t.max_e, t.min_k, t.max_k, t.exp_max,
                i64::from(t.has_subnormal), i64::from(t.has_nonfinite), 1,
            ) == 1
        };
        if ok { valid_t += 1; }
        else { fail += 1; if first_fail.is_none() { first_fail = Some(format!("tensor_{}", t.name)); } }
    }
    let ok = check_global_summary_core(
        bundle.layers.len() as i64, bundle.tensors.len() as i64, fail as i64,
        f64_to_why3_bits(sum_b), f64_to_why3_bits(sum_a),
    ) == 1;
    (ok, valid_l + valid_t, fail, sum_b, sum_a, first_fail)
}

fn verify_couplings(bundle: &VcertBundle) -> Result<(), String> {
    let ts = &bundle.tensors;
    for (ci, c) in bundle.couplings.iter().enumerate() {
        for &idx in &c.tensor_indices {
            if (idx as usize) >= ts.len() { return Err(format!("coupling {ci}: bad index {idx}")); }
        }
        match c.kind {
            0 => {
                if c.tensor_indices.len() < 2 { return Err(format!("coupling {ci}: NormLinear needs >=2")); }
                let norm = &ts[c.tensor_indices[0] as usize];
                for &wi in &c.tensor_indices[1..] {
                    let w = &ts[wi as usize];
                    if norm.k_row.len() != w.k_col.len() { return Err(format!("coupling {ci}: len mismatch")); }
                    for j in 0..norm.k_row.len() {
                        if i32::from(norm.k_row[j]) != -i32::from(w.k_col[j]) {
                            return Err(format!("coupling {ci}: NormLinear conservation violated at {j}"));
                        }
                    }
                }
            }
            1 => {
                if c.tensor_indices.len() != 3 { return Err(format!("coupling {ci}: SwiGLU needs 3")); }
                let g = &ts[c.tensor_indices[0] as usize];
                let u = &ts[c.tensor_indices[1] as usize];
                let d = &ts[c.tensor_indices[2] as usize];
                if g.row_perm != u.row_perm || u.row_perm != d.col_perm { return Err(format!("coupling {ci}: perm mismatch")); }
                if g.k_row.iter().any(|&k| k != 0) { return Err(format!("coupling {ci}: nonzero gate k_row")); }
                if u.k_row.len() != d.k_col.len() { return Err(format!("coupling {ci}: SwiGLU k len mismatch")); }
                for j in 0..u.k_row.len() {
                    if i32::from(u.k_row[j]) != -i32::from(d.k_col[j]) {
                        return Err(format!("coupling {ci}: SwiGLU conservation violated at {j}"));
                    }
                }
            }
            2 => {
                if c.tensor_indices.len() != 3 { return Err(format!("coupling {ci}: ShortConv needs 3")); }
                let conv = &ts[c.tensor_indices[1] as usize];
                let outp = &ts[c.tensor_indices[2] as usize];
                if conv.k_row.len() != outp.k_col.len() { return Err(format!("coupling {ci}: ShortConv k len mismatch")); }
                for j in 0..conv.k_row.len() {
                    if i32::from(conv.k_row[j]) != -i32::from(outp.k_col[j]) {
                        return Err(format!("coupling {ci}: ShortConv conservation violated at {j}"));
                    }
                }
            }
            3 => {
                if c.tensor_indices.len() != 2 { return Err(format!("coupling {ci}: AttnVO needs 2")); }
                let v = &ts[c.tensor_indices[0] as usize];
                let o = &ts[c.tensor_indices[1] as usize];
                let (nq, nkv, hd) = (c.n_q as usize, c.n_kv as usize, c.head_dim as usize);
                if nkv == 0 || nq % nkv != 0 || v.k_row.len() != nkv * hd || o.k_col.len() != nq * hd {
                    return Err(format!("coupling {ci}: AttnVO dim mismatch"));
                }
                let grp = nq / nkv;
                for hkv in 0..nkv {
                    for g in 0..grp {
                        for d in 0..hd {
                            if i32::from(o.k_col[(hkv * grp + g) * hd + d]) != -i32::from(v.k_row[hkv * hd + d]) {
                                return Err(format!("coupling {ci}: AttnVO conservation violated"));
                            }
                        }
                    }
                }
            }
            _ => return Err(format!("coupling {ci}: unknown kind {}", c.kind)),
        }
    }
    Ok(())
}

fn verify_one_modified_tensor(src: &[u8], dst: &[u8], dt: u32, tw: &TensorWitness) -> Result<u64, String> {
    if !check_bijection(&tw.row_perm, tw.rows) || !check_bijection(&tw.col_perm, tw.cols) {
        return Err(format!("{}: non-bijective permutation", tw.name));
    }
    let rows = tw.rows.max(1);
    let cols = tw.cols.max(1);
    if tw.transform_kind == 0 {
        if src != dst { return Err(format!("{}: identity mismatch", tw.name)); }
        return Ok((rows * cols) as u64);
    }
    let elem_sz = match dt { GGML_BF16 | GGML_F16 => 2usize, GGML_F32 => 4usize, _ => return Err(format!("{}: bad dt {dt}", tw.name)) };
    if src.len() != rows * cols * elem_sz || dst.len() != rows * cols * elem_sz {
        return Err(format!("{}: byte len mismatch", tw.name));
    }
    let row_bytes = cols * elem_sz;
    let contiguous_cols = tw.col_perm.is_empty() && tw.k_col.is_empty();
    for r in 0..rows {
        let sr = if tw.row_perm.is_empty() { r } else { tw.row_perm[r] as usize };
        let kr = if tw.k_row.is_empty() { 0i64 } else { i64::from(tw.k_row[r]) };
        let srow = &src[sr * row_bytes..(sr + 1) * row_bytes];
        let drow = &dst[r * row_bytes..(r + 1) * row_bytes];
        for c in 0..cols {
            let sc = if tw.col_perm.is_empty() { c } else { tw.col_perm[c] as usize };
            let kc = if tw.k_col.is_empty() { 0i64 } else { i64::from(tw.k_col[c]) };
            let net_k = kr + kc;
            let ok = match dt {
                GGML_BF16 => {
                    let b0 = u16::from_le_bytes([srow[sc * 2], srow[sc * 2 + 1]]);
                    let b1 = u16::from_le_bytes([drow[c * 2], drow[c * 2 + 1]]);
                    if contiguous_cols && kr == 0 { fast_zero_shift_u16_exact::<0x0080, 0x7F80>(b0, b1) }
                    else { fast_packed_u16_exact::<0x0080, 0x7F80, 254, 7>(b0, b1, net_k) }
                }
                GGML_F16 => {
                    let b0 = u16::from_le_bytes([srow[sc * 2], srow[sc * 2 + 1]]);
                    let b1 = u16::from_le_bytes([drow[c * 2], drow[c * 2 + 1]]);
                    if contiguous_cols && kr == 0 { fast_zero_shift_u16_exact::<0x0400, 0x7C00>(b0, b1) }
                    else { fast_packed_u16_exact::<0x0400, 0x7C00, 30, 10>(b0, b1, net_k) }
                }
                GGML_F32 => {
                    let b0 = u32::from_le_bytes([srow[sc * 4], srow[sc * 4 + 1], srow[sc * 4 + 2], srow[sc * 4 + 3]]);
                    let b1 = u32::from_le_bytes([drow[c * 4], drow[c * 4 + 1], drow[c * 4 + 2], drow[c * 4 + 3]]);
                    if contiguous_cols && kr == 0 { fast_zero_shift_u32_exact(b0, b1) }
                    else { fast_packed_u32_exact(b0, b1, net_k) }
                }
                _ => false,
            };
            if !ok {
                return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k={net_k}", tw.name));
            }
        }
    }
    Ok((rows * cols) as u64)
}

#[derive(Clone, Debug)]
pub struct VerifyReport {
    pub mode: String,
    pub ok: bool,
    pub json: String,
}

pub fn verify_witness(wit_path: &Path) -> VerifyReport {
    let t0 = Instant::now();
    let bundle = match load_witness(wit_path) {
        Ok(b) => b,
        Err(e) => return VerifyReport { mode: "witness".into(), ok: false, json: format!("{{\"mode\":\"witness\",\"global_ok\":false,\"error\":\"{}\"}}", json_escape(&e)) },
    };
    let (ok, valid, failed, sum_b, sum_a, _) = verify_tier1(&bundle);
    let c_res = verify_couplings(&bundle);
    let global_ok = ok && c_res.is_ok();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    VerifyReport {
        mode: "witness".into(),
        ok: global_ok,
        json: format!(
            "{{\"mode\":\"witness\",\"global_ok\":{},\"layers\":{},\"tensors\":{},\"valid\":{},\"failed\":{},\"sum_before\":{:.12e},\"sum_after\":{:.12e},\"verify_ms\":{:.2}}}",
            global_ok, bundle.layers.len(), bundle.tensors.len(), valid, failed + usize::from(c_res.is_err()), sum_b, sum_a, ms
        ),
    }
}

pub fn verify_disk_exact(src_p: &Path, dst_p: &Path, wit_p: &Path, n_threads: usize) -> VerifyReport {
    let t0 = Instant::now();
    let fail = |msg: &str| VerifyReport {
        mode: "disk-exact".into(), ok: false,
        json: format!("{{\"mode\":\"disk-exact\",\"global_ok\":false,\"error\":\"{}\"}}", json_escape(msg)),
    };
    let bundle = match load_witness(wit_p) { Ok(b) => b, Err(e) => return fail(&e) };
    let (t1_ok, t1_valid, _, sum_b, sum_a, t1_err) = verify_tier1(&bundle);
    if !t1_ok { return fail(&t1_err.unwrap_or_else(|| "tier1_failed".into())); }
    if let Err(e) = verify_couplings(&bundle) { return fail(&e); }
    let src_m = match parse_container(src_p) { Ok(m) => m, Err(e) => return fail(&format!("src: {e}")) };
    let dst_m = match parse_container(dst_p) { Ok(m) => m, Err(e) => return fail(&format!("dst: {e}")) };
    if src_m.meta_hash != dst_m.meta_hash { return fail("metadata_mismatch"); }
    if src_m.tensors.len() != dst_m.tensors.len() { return fail("tensor_count_mismatch"); }
    for (name, st) in &src_m.tensors {
        let Some(dt) = dst_m.tensors.get(name) else { return fail(&format!("missing_tensor:{name}")); };
        if st.shape != dt.shape || st.dtype_code != dt.dtype_code || st.nbytes != dt.nbytes {
            return fail(&format!("shape_or_dtype_mismatch:{name}"));
        }
    }
    let wit_map: HashMap<&str, &TensorWitness> = bundle.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let names: Vec<&String> = src_m.tensors.keys().collect();
    let chunk_sz = (names.len() + n_threads.max(1) - 1) / n_threads.max(1);
    let results: Vec<Result<(u64, usize, usize, Vec<(String, [u8; 32], [u8; 32])>), String>> = thread::scope(|s| {
        let mut hs = Vec::new();
        for chunk in names.chunks(chunk_sz.max(1)) {
            let (sr, dr, wm) = (&src_m, &dst_m, &wit_map);
            hs.push(s.spawn(move || {
                let (mut elems, mut mod_c, mut unt_c) = (0u64, 0usize, 0usize);
                let mut hashes = Vec::with_capacity(chunk.len());
                for name in chunk {
                    let sb = sr.slice(&sr.tensors[*name]);
                    let db = dr.slice(&dr.tensors[*name]);
                    let sh = Sha256::digest(sb);
                    let dh = Sha256::digest(db);
                    if let Some(tw) = wm.get(name.as_str()) {
                        if tw.tensor_sha256 != [0; 32] && tw.tensor_sha256 != dh {
                            return Err(format!("{name}: tensor_sha256 mismatch"));
                        }
                        elems += verify_one_modified_tensor(sb, db, sr.tensors[*name].dtype_code, tw)?;
                        mod_c += 1;
                    } else {
                        if sb != db { return Err(format!("{name}: untouched tensor modified")); }
                        unt_c += 1;
                    }
                    hashes.push(((*name).clone(), sh, dh));
                }
                Ok((elems, mod_c, unt_c, hashes))
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut total_elems, mut mod_tot, mut unt_tot) = (0u64, 0usize, 0usize);
    let mut all_hashes = Vec::with_capacity(names.len());
    for r in results {
        match r {
            Ok((e, m, u, h)) => { total_elems += e; mod_tot += m; unt_tot += u; all_hashes.extend(h); }
            Err(e) => return fail(&e),
        }
    }
    all_hashes.sort_by(|a, b| a.0.cmp(&b.0));
    let (mut sm, mut dm) = (Sha256::new(), Sha256::new());
    for (n, sh, dh) in &all_hashes {
        sm.update(n.as_bytes()); sm.update(sh);
        dm.update(n.as_bytes()); dm.update(dh);
    }
    let src_merkle = sm.finalize();
    let dst_merkle = dm.finalize();
    let merkle_ok = (bundle.src_merkle_sha256 == [0; 32] || bundle.src_merkle_sha256 == src_merkle)
        && (bundle.dst_merkle_sha256 == [0; 32] || bundle.dst_merkle_sha256 == dst_merkle);
    let global_ok = merkle_ok && mod_tot > 0;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    VerifyReport {
        mode: "disk-exact".into(),
        ok: global_ok,
        json: format!(
            "{{\"mode\":\"disk-exact\",\"global_ok\":{},\"tier1_valid\":{},\"couplings_verified\":{},\"modified_tensors\":{},\"untouched_tensors\":{},\"elements_verified\":{},\"mse_before\":{:.6},\"mse_after\":{:.6},\"src_merkle_sha256\":\"{}\",\"dst_merkle_sha256\":\"{}\",\"verify_ms\":{:.2}}}",
            global_ok, t1_valid, bundle.couplings.len(), mod_tot, unt_tot, total_elems, sum_b, sum_a,
            hex_encode(&src_merkle), hex_encode(&dst_merkle), ms
        ),
    }
}

fn parse_quant_spec(spec_path: &Path) -> Result<HashMap<String, u32>, String> {
    let bytes = fs::read(spec_path).map_err(|e| format!("read spec {}: {e}", spec_path.display()))?;
    if bytes.starts_with(b"VOPT3\0\0\0") {
        let b = parse_vcert_binary(&bytes)?;
        let mut m = HashMap::new();
        for t in b.tensors {
            let code = match t.dtype {
                0 => GGML_BF16, 1 => GGML_F16, 2 => GGML_F32,
                10 => GGML_Q4_0, 11 => GGML_Q4_K, 12 => GGML_Q5_K, 13 => GGML_Q6_K,
                14 => GGML_Q8_0, 15 => GGML_IQ4_XS, 16 => GGML_IQ3_S, 17 => GGML_Q3_K,
                18 => GGML_MXFP4, 19 => GGML_IQ4_NL, 20 => GGML_IQ3_XXS,
                _ => continue,
            };
            m.insert(t.name, code);
        }
        return Ok(m);
    }
    let content = std::str::from_utf8(&bytes).map_err(|_| "spec not utf8")?;
    let mut rules = HashMap::new();
    for line in content.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') { continue; }
        let Some((pat, qname)) = l.split_once('=') else { return Err(format!("malformed spec line: '{l}'")); };
        let Some(code) = ggml_name_to_code(qname.trim()) else { return Err(format!("unknown qtype '{qname}'")); };
        let clean = pat.trim().trim_start_matches('^').trim_end_matches('$').replace("\\.", ".");
        rules.insert(clean, code);
    }
    Ok(rules)
}

pub fn load_imatrix_gguf(path: &Path) -> Result<HashMap<String, Vec<f32>>, String> {
    let m = parse_gguf(path)?;
    let mut out = HashMap::new();
    for (name, t) in &m.tensors {
        if let Some(base) = name.strip_suffix(".in_sum2") {
            let raw = m.slice(t);
            let n = raw.len() / 4;
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let v = f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
                vals.push(if v.is_finite() && v > 0.0 { v } else { 0.0 });
            }
            let cnt = m.tensors.get(&format!("{base}.counts")).and_then(|ct| {
                let cr = m.slice(ct);
                if cr.len() >= 4 {
                    let c0 = f32::from_le_bytes(cr[0..4].try_into().unwrap());
                    if c0.is_finite() && c0 > 1.0 { Some(c0) } else { None }
                } else { None }
            }).unwrap_or(1.0);
            for v in &mut vals { *v = (*v / cnt).max(1e-12); }
            out.insert(base.to_string(), vals);
        }
    }
    Ok(out)
}

pub fn verify_disk_quant(
    src_p: &Path,
    dst_p: &Path,
    spec_p: Option<&Path>,
    imat_p: Option<&Path>,
    n_threads: usize,
) -> VerifyReport {
    let t0 = Instant::now();
    let fail = |msg: &str| VerifyReport {
        mode: "disk-quant".into(), ok: false,
        json: format!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"{}\"}}", json_escape(msg)),
    };
    let rules = match spec_p {
        Some(p) => match parse_quant_spec(p) { Ok(r) => Some(r), Err(e) => return fail(&e) },
        None => None,
    };
    let src_m = match parse_container(src_p) { Ok(m) => m, Err(e) => return fail(&format!("src: {e}")) };
    let dst_m = match parse_container(dst_p) { Ok(m) => m, Err(e) => return fail(&format!("dst: {e}")) };
    let imap = match imat_p {
        Some(p) => match load_imatrix_gguf(p) { Ok(im) => im, Err(e) => return fail(&format!("imatrix: {e}")) },
        None => HashMap::new(),
    };
    if src_m.tensors.len() != dst_m.tensors.len() { return fail("tensor_count_mismatch"); }
    let mut quant_names = Vec::new();
    let mut checked = 0usize;
    for (name, st) in &src_m.tensors {
        let Some(dt) = dst_m.tensors.get(name) else { return fail(&format!("missing_tensor:{name}")); };
        if st.shape != dt.shape { return fail(&format!("shape_mismatch:{name}")); }
        let is_quant = !matches!(dt.dtype_code, GGML_F32 | GGML_F16 | GGML_BF16) && dt.dtype_code < 100;
        if is_quant { quant_names.push(name.clone()); }
        if let Some(ref rmap) = rules {
            if let Some(&exp_code) = rmap.get(name) {
                checked += 1;
                if dt.dtype_code != exp_code {
                    return fail(&format!("{name}: expected {}, got {}", ggml_code_to_name(exp_code), ggml_code_to_name(dt.dtype_code)));
                }
            }
        } else if is_quant {
            checked += 1;
        }
    }
    let total_quant = quant_names.len();
    if rules.is_some() && (total_quant == 0 || checked != total_quant) {
        return fail(&format!("spec coverage mismatch: checked={checked}, total_quant={total_quant}"));
    }

    let all_names: Vec<String> = dst_m.tensors.keys().cloned().collect();
    let mut jobs: Vec<(usize, usize, usize, bool)> = Vec::new();
    for (ti, name) in all_names.iter().enumerate() {
        let dt = &dst_m.tensors[name];
        let nelems: usize = dt.shape.iter().product();
        let (nrows, _ncols) = if dt.shape.len() == 4 && dt.shape[0] > 0 {
            (dt.shape[0], nelems / dt.shape[0])
        } else {
            let c = *dt.shape.last().unwrap_or(&1);
            (nelems / c.max(1), c)
        };
        if nrows == 0 { jobs.push((ti, 0, 0, true)); }
        else {
            let mut r0 = 0usize;
            while r0 < nrows {
                let r1 = (r0 + 1024).min(nrows);
                jobs.push((ti, r0, r1, r0 == 0));
                r0 = r1;
            }
        }
    }
    let next_job = AtomicUsize::new(0);
    let results: Vec<Result<(u64, f64, f64, f64, Vec<(String, [u8; 32])>), String>> = thread::scope(|s| {
        let mut hs = Vec::new();
        let workers = n_threads.max(1).min(jobs.len().max(1));
        for _ in 0..workers {
            let (sr, dr, im, nr, jr, cr) = (&src_m, &dst_m, &imap, &all_names, &jobs, &next_job);
            hs.push(s.spawn(move || {
                let (mut blocks_ok, mut mse_s, mut wmse_s, mut max_a) = (0u64, 0.0f64, 0.0f64, 0.0f64);
                let mut hashes = Vec::new();
                let (mut r_src, mut r_dst) = (Vec::<f32>::new(), Vec::<f32>::new());
                loop {
                    let ji = cr.fetch_add(1, Ordering::Relaxed);
                    if ji >= jr.len() { break; }
                    let (ti, rs, re, do_h) = jr[ji];
                    let name = &nr[ti];
                    let (st, dt) = (&sr.tensors[name], &dr.tensors[name]);
                    let (sb, db) = (sr.slice(st), dr.slice(dt));
                    if do_h { hashes.push((name.clone(), Sha256::digest(db))); }
                    if dt.dtype_code >= 100 || st.dtype_code >= 100 {
                        if sb != db {
                            return Err(format!("{name}: passthrough integer/raw byte mismatch"));
                        }
                        continue;
                    }
                    let nelems: usize = dt.shape.iter().product();
                    let ncols = if dt.shape.len() == 4 && dt.shape[0] > 0 {
                        nelems / dt.shape[0]
                    } else {
                        *dt.shape.last().unwrap_or(&1)
                    };
                    let (s_bs, s_ts) = ggml_block_info(st.dtype_code).map_err(|e| format!("{name}: {e}"))?;
                    let (d_bs, d_ts) = ggml_block_info(dt.dtype_code).map_err(|e| format!("{name}: {e}"))?;
                    let (s_rb, d_rb) = ((ncols / s_bs) * s_ts, (ncols / d_bs) * d_ts);
                    r_src.resize(ncols, 0.0);
                    r_dst.resize(ncols, 0.0);
                    let imp = im.get(name);
                    for r in rs..re {
                        dequant_row_checked(&sb[r * s_rb..(r + 1) * s_rb], ncols, st.dtype_code, &mut r_src)
                            .map_err(|_| format!("{name}: non-finite in src row {r}"))?;
                        let nb = dequant_row_checked(&db[r * d_rb..(r + 1) * d_rb], ncols, dt.dtype_code, &mut r_dst)
                            .map_err(|_| format!("{name}: NaN/Inf scale in dst row {r}"))?;
                        blocks_ok += nb as u64;
                        for j in 0..ncols {
                            let diff = f64::from(r_src[j]) - f64::from(r_dst[j]);
                            let ad = diff.abs();
                            if ad > max_a { max_a = ad; }
                            let d2 = diff * diff;
                            mse_s += d2;
                            wmse_s += if let Some(iv) = imp { if j < iv.len() { d2 * f64::from(iv[j]) } else { d2 } } else { d2 };
                        }
                    }
                }
                Ok((blocks_ok, mse_s, wmse_s, max_a, hashes))
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut tot_blk, mut tot_mse, mut tot_wmse, mut max_a) = (0u64, 0.0f64, 0.0f64, 0.0f64);
    let mut all_hashes = Vec::with_capacity(all_names.len());
    for r in results {
        match r {
            Ok((b, m, wm, ma, h)) => { tot_blk += b; tot_mse += m; tot_wmse += wm; max_a = max_a.max(ma); all_hashes.extend(h); }
            Err(e) => return fail(&e),
        }
    }
    all_hashes.sort_by(|a, b| a.0.cmp(&b.0));
    let mut dm = Sha256::new();
    for (n, h) in &all_hashes { dm.update(n.as_bytes()); dm.update(h); }
    let dst_merkle = dm.finalize();
    let global_ok = tot_mse.is_finite() && tot_wmse.is_finite() && max_a.is_finite();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    VerifyReport {
        mode: "disk-quant".into(),
        ok: global_ok,
        json: format!(
            "{{\"mode\":\"disk-quant\",\"global_ok\":{},\"checked\":{},\"total_quant\":{},\"blocks_verified\":{},\"nan_inf_blocks\":0,\"total_mse\":{:.6e},\"total_w_mse\":{:.6e},\"max_abs_err\":{:.6e},\"dst_merkle_sha256\":\"{}\",\"verify_ms\":{:.2}}}",
            global_ok, checked, total_quant, tot_blk, tot_mse, tot_wmse, max_a, hex_encode(&dst_merkle), ms
        ),
    }
}

pub fn verify_auto(
    src_p: &Path,
    dst_p: &Path,
    mode: &str,
    spec_p: Option<&Path>,
    vcert_p: Option<&Path>,
    imat_p: Option<&Path>,
    n_threads: usize,
) -> VerifyReport {
    match mode {
        "witness" => match vcert_p.or(spec_p) {
            Some(w) => verify_witness(w),
            None => VerifyReport { mode: "witness".into(), ok: false, json: "{\"mode\":\"witness\",\"global_ok\":false,\"error\":\"--vcert or --spec required\"}".into() },
        },
        "disk-exact" => {
            let cand = vcert_p.map(|p| p.to_path_buf()).unwrap_or_else(|| dst_p.with_extension("vcert"));
            verify_disk_exact(src_p, dst_p, &cand, n_threads)
        }
        "disk-quant" => verify_disk_quant(src_p, dst_p, spec_p, imat_p, n_threads),
        _ => {
            let vcert_c = vcert_p.map(|p| p.to_path_buf()).unwrap_or_else(|| dst_p.with_extension("vcert"));
            if vcert_c.is_file() {
                return verify_disk_exact(src_p, dst_p, &vcert_c, n_threads);
            }
            let spec_c = spec_p.map(|p| p.to_path_buf()).or_else(|| {
                let s = dst_p.with_extension("spec.txt");
                if s.is_file() { Some(s) } else { None }
            });
            verify_disk_quant(src_p, dst_p, spec_c.as_deref(), imat_p, n_threads)
        }
    }
}
