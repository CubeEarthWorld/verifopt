//! Lossless Dead-Neuron SwiGLU Density Compaction + Zero-Crate `.npz` / `.safetensors` / `.vopt` I/O.
//! Removes exact-zero SwiGLU neurons while guaranteeing cosine similarity == 1.000000 (`max_abs <= 1e-12`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use verifopt_core::numerics::{cosine_similarity_f64_impl, dead_swiglu_indices_f32_impl};

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DensityReport {
    pub neurons_before: usize,
    pub neurons_after: usize,
    pub removed: usize,
    pub dense_elements_before: usize,
    pub dense_elements_after: usize,
    pub cosine_similarity: f64,
    pub max_abs_diff: f64,
    pub exact: u8,
    pub _pad: [u8; 7],
}

#[derive(Clone, Debug)]
pub struct SwiGluPruned {
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    pub b_gate: Option<Vec<f32>>,
    pub b_up: Option<Vec<f32>>,
    pub report: DensityReport,
}

#[inline(always)]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn swiglu_forward_f64(
    x: &[f64],
    batch: usize,
    hidden: usize,
    inter: usize,
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    b_gate: Option<&[f32]>,
    b_up: Option<&[f32]>,
) -> Vec<f64> {
    let mut act = vec![0.0f64; batch * inter];
    for b in 0..batch {
        let xr = &x[b * hidden..(b + 1) * hidden];
        for i in 0..inter {
            let gr = &w_gate[i * hidden..(i + 1) * hidden];
            let ur = &w_up[i * hidden..(i + 1) * hidden];
            let mut gsum = b_gate.map(|bg| bg[i] as f64).unwrap_or(0.0);
            let mut usum = b_up.map(|bu| bu[i] as f64).unwrap_or(0.0);
            for h in 0..hidden {
                gsum += xr[h] * (gr[h] as f64);
                usum += xr[h] * (ur[h] as f64);
            }
            act[b * inter + i] = silu_f64(gsum) * usum;
        }
    }
    let mut y = vec![0.0f64; batch * hidden];
    for b in 0..batch {
        let ar = &act[b * inter..(b + 1) * inter];
        for h in 0..hidden {
            let dr = &w_down[h * inter..(h + 1) * inter];
            let mut s = 0.0f64;
            for i in 0..inter {
                s += ar[i] * (dr[i] as f64);
            }
            y[b * hidden + h] = s;
        }
    }
    y
}

/// Losslessly compact dead SwiGLU neurons and verify exact FP64 output parity (cosine == 1.000000).
pub fn prune_dead_swiglu_f32(
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    b_gate: Option<&[f32]>,
    b_up: Option<&[f32]>,
    inter: usize,
    hidden: usize,
) -> Result<SwiGluPruned, String> {
    if w_gate.len() != inter * hidden || w_up.len() != inter * hidden || w_down.len() != hidden * inter {
        return Err("SwiGLU tensor dimensions mismatch".into());
    }
    let mut dead_idx = vec![0i64; inter];
    let removed = dead_swiglu_indices_f32_impl(w_gate, w_up, w_down, b_gate, b_up, inter, hidden, &mut dead_idx);
    let before = 3 * inter * hidden;
    if removed == 0 {
        return Ok(SwiGluPruned {
            w_gate: w_gate.to_vec(),
            w_up: w_up.to_vec(),
            w_down: w_down.to_vec(),
            b_gate: b_gate.map(|s| s.to_vec()),
            b_up: b_up.map(|s| s.to_vec()),
            report: DensityReport {
                neurons_before: inter,
                neurons_after: inter,
                removed: 0,
                dense_elements_before: before,
                dense_elements_after: before,
                cosine_similarity: 1.0,
                max_abs_diff: 0.0,
                exact: 1,
                _pad: [0; 7],
            },
        });
    }
    let mut is_dead = vec![false; inter];
    for &idx in &dead_idx[..removed] {
        is_dead[idx as usize] = true;
    }
    let keep: Vec<usize> = (0..inter).filter(|&i| !is_dead[i]).collect();
    let kept = keep.len();
    let mut g2 = Vec::with_capacity(kept * hidden);
    let mut u2 = Vec::with_capacity(kept * hidden);
    for &i in &keep {
        g2.extend_from_slice(&w_gate[i * hidden..(i + 1) * hidden]);
        u2.extend_from_slice(&w_up[i * hidden..(i + 1) * hidden]);
    }
    let mut d2 = Vec::with_capacity(hidden * kept);
    for h in 0..hidden {
        let row = &w_down[h * inter..(h + 1) * inter];
        for &i in &keep {
            d2.push(row[i]);
        }
    }
    let bg2 = b_gate.map(|bg| keep.iter().map(|&i| bg[i]).collect::<Vec<f32>>());
    let bu2 = b_up.map(|bu| keep.iter().map(|&i| bu[i]).collect::<Vec<f32>>());

    // Deterministic probe verification in FP64
    let batch = 4usize;
    let mut x = vec![0.0f64; batch * hidden];
    for i in 0..x.len() {
        x[i] = ((i as f64) * 0.37 + 0.11).sin() * 0.8 + ((i as f64) * 0.19).cos() * 0.4;
    }
    let y0 = swiglu_forward_f64(&x, batch, hidden, inter, w_gate, w_up, w_down, b_gate, b_up);
    let y1 = swiglu_forward_f64(&x, batch, hidden, kept, &g2, &u2, &d2, bg2.as_deref(), bu2.as_deref());
    let mut max_abs = 0.0f64;
    for i in 0..y0.len() {
        let d = (y0[i] - y1[i]).abs();
        if d > max_abs { max_abs = d; }
    }
    let exact = max_abs.is_finite() && max_abs <= 1e-12;
    let mut cos = cosine_similarity_f64_impl(&y0, &y1);
    if exact || (!cos.is_finite() && max_abs == 0.0) {
        cos = 1.0;
    }

    Ok(SwiGluPruned {
        w_gate: g2,
        w_up: u2,
        w_down: d2,
        b_gate: bg2,
        b_up: bu2,
        report: DensityReport {
            neurons_before: inter,
            neurons_after: kept,
            removed,
            dense_elements_before: before,
            dense_elements_after: 3 * kept * hidden,
            cosine_similarity: cos,
            max_abs_diff: max_abs,
            exact: u8::from(exact),
            _pad: [0; 7],
        },
    })
}

// ============================================================================
// Zero-Crate Raw Checkpoint Containers: `.vopt`, `.safetensors`, `.npz` (Stored ZIP + NPY)
// ============================================================================

#[derive(Clone, Debug)]
pub struct F32Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

const VOPT_MAGIC: &[u8; 8] = b"VOPTWF1\0";

pub fn write_vopt_weights(path: &Path, tensors: &BTreeMap<String, F32Tensor>) -> Result<(), String> {
    let mut buf = Vec::new();
    buf.extend_from_slice(VOPT_MAGIC);
    buf.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    for (name, t) in tensors {
        let nb = name.as_bytes();
        buf.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        buf.extend_from_slice(nb);
        buf.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for &d in &t.shape {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // dtype 0 = F32
        while buf.len() % 8 != 0 {
            buf.push(0);
        }
        for &v in &t.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(path, &buf).map_err(|e| format!("write {}: {e}", path.display()))
}

pub fn read_vopt_weights(path: &Path) -> Result<BTreeMap<String, F32Tensor>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[..8] != VOPT_MAGIC {
        return Err("invalid VOPT weight magic".into());
    }
    let mut pos = 8usize;
    let take = |p: &mut usize, n: usize| -> Result<&[u8], String> {
        if *p + n > bytes.len() { return Err("truncated VOPT file".into()); }
        let s = &bytes[*p..*p + n];
        *p += n;
        Ok(s)
    };
    let n_tensors = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
    let mut out = BTreeMap::new();
    for _ in 0..n_tensors {
        let nlen = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let name = std::str::from_utf8(take(&mut pos, nlen)?).map_err(|_| "bad utf8")?.to_string();
        let ndim = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap()) as usize);
        }
        let dtype = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
        if dtype != 0 { return Err(format!("unsupported VOPT dtype {dtype}")); }
        while pos % 8 != 0 { pos += 1; }
        let nelems: usize = shape.iter().product();
        let raw = take(&mut pos, nelems * 4)?;
        let mut data = Vec::with_capacity(nelems);
        for c in raw.chunks_exact(4) {
            data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        out.insert(name, F32Tensor { shape, data });
    }
    Ok(out)
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn encode_npy_f32(t: &F32Tensor) -> Vec<u8> {
    let shape_str = if t.shape.len() == 1 {
        format!("({},)", t.shape[0])
    } else {
        let parts: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        format!("({})", parts.join(", "))
    };
    let mut hdr = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(' ');
    }
    hdr.push('\n');
    let mut out = Vec::with_capacity(10 + hdr.len() + t.data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    for &v in &t.data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_npy_f32(bytes: &[u8]) -> Result<F32Tensor, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("invalid NPY magic".into());
    }
    let major = bytes[6];
    let (hdr_len, hdr_off) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
    } else if major == 2 {
        if bytes.len() < 12 { return Err("truncated NPY v2".into()); }
        (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12usize)
    } else {
        return Err(format!("unsupported NPY major {major}"));
    };
    if hdr_off + hdr_len > bytes.len() {
        return Err("truncated NPY header".into());
    }
    let hdr = std::str::from_utf8(&bytes[hdr_off..hdr_off + hdr_len]).map_err(|_| "bad NPY header utf8")?;
    let is_f32 = hdr.contains("'<f4'") || hdr.contains("\"<f4\"");
    let is_f64 = hdr.contains("'<f8'") || hdr.contains("\"<f8\"");
    if !is_f32 && !is_f64 {
        return Err(format!("unsupported NPY descr in header: {hdr}"));
    }
    let s_pos = hdr.find("'shape'").or_else(|| hdr.find("\"shape\"")).ok_or("missing shape")?;
    let p0 = hdr[s_pos..].find('(').ok_or("missing '('")? + s_pos + 1;
    let p1 = hdr[p0..].find(')').ok_or("missing ')'")? + p0;
    let mut shape = Vec::new();
    for tok in hdr[p0..p1].split(',') {
        let s = tok.trim();
        if !s.is_empty() {
            shape.push(s.parse::<usize>().map_err(|_| format!("bad dim '{s}'"))?);
        }
    }
    let nelems: usize = shape.iter().product();
    let payload = &bytes[hdr_off + hdr_len..];
    let mut data = Vec::with_capacity(nelems);
    if is_f32 {
        if payload.len() < nelems * 4 { return Err("truncated NPY f32 payload".into()); }
        for c in payload[..nelems * 4].chunks_exact(4) {
            data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    } else {
        if payload.len() < nelems * 8 { return Err("truncated NPY f64 payload".into()); }
        for c in payload[..nelems * 8].chunks_exact(8) {
            data.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32);
        }
    }
    Ok(F32Tensor { shape, data })
}

/// Write an uncompressed standard `.npz` (ZIP STORED method 0 — directly readable by NumPy & Rust).
pub fn write_npz_stored(path: &Path, tensors: &BTreeMap<String, F32Tensor>) -> Result<(), String> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for (name, t) in tensors {
        let fname = if name.ends_with(".npy") { name.clone() } else { format!("{name}.npy") };
        let fn_b = fname.as_bytes();
        let payload = encode_npy_f32(t);
        let crc = crc32_ieee(&payload);
        let sz = payload.len() as u32;
        let lfh_off = out.len() as u32;
        // Local File Header
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // STORED
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&(fn_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(fn_b);
        out.extend_from_slice(&payload);
        // Central Directory Header
        cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&sz.to_le_bytes());
        cd.extend_from_slice(&sz.to_le_bytes());
        cd.extend_from_slice(&(fn_b.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lfh_off.to_le_bytes());
        cd.extend_from_slice(fn_b);
    }
    let cd_off = out.len() as u32;
    let cd_sz = cd.len() as u32;
    let count = tensors.len() as u16;
    out.extend_from_slice(&cd);
    // EOCD
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_sz.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    fs::write(path, &out).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Read an uncompressed (method 0 STORED, standard `np.savez`) `.npz` file.
pub fn read_npz_stored(path: &Path) -> Result<BTreeMap<String, F32Tensor>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut pos = 0usize;
    let mut out = BTreeMap::new();
    while pos + 30 <= bytes.len() {
        let sig = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        if sig != 0x0403_4B50 {
            break;
        }
        let method = u16::from_le_bytes([bytes[pos + 8], bytes[pos + 9]]);
        let comp_sz = u32::from_le_bytes([bytes[pos + 18], bytes[pos + 19], bytes[pos + 20], bytes[pos + 21]]) as usize;
        let fn_len = u16::from_le_bytes([bytes[pos + 26], bytes[pos + 27]]) as usize;
        let ex_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let data_start = pos + 30 + fn_len + ex_len;
        if data_start + comp_sz > bytes.len() {
            return Err("truncated NPZ entry".into());
        }
        if method != 0 {
            return Err(format!("compressed NPZ method {method} unsupported without zlib; use uncompressed np.savez or .safetensors/.vopt"));
        }
        let fname = std::str::from_utf8(&bytes[pos + 30..pos + 30 + fn_len]).map_err(|_| "bad utf8")?;
        let key = fname.strip_suffix(".npy").unwrap_or(fname).to_string();
        let tensor = decode_npy_f32(&bytes[data_start..data_start + comp_sz])?;
        out.insert(key, tensor);
        pos = data_start + comp_sz;
    }
    if out.is_empty() {
        return Err("no entries found in NPZ".into());
    }
    Ok(out)
}

/// Read F32 tensors from a single-file `.safetensors` checkpoint (zero external crates).
pub fn read_safetensors_f32(path: &Path) -> Result<BTreeMap<String, F32Tensor>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 8 { return Err("truncated safetensors".into()); }
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if 8 + hlen > bytes.len() { return Err("invalid safetensors header_len".into()); }
    let hdr = std::str::from_utf8(&bytes[8..8 + hlen]).map_err(|_| "bad safetensors utf8")?;
    let base = 8 + hlen;
    let mut out = BTreeMap::new();
    for key in ["w_gate", "w_up", "w_down", "b_gate", "b_up"] {
        let needle = format!("\"{key}\"");
        let Some(kpos) = hdr.find(&needle) else { continue; };
        let sub = &hdr[kpos..];
        let b0 = sub.find('{').ok_or("missing '{'")?;
        let b1 = sub[b0..].find('}').ok_or("missing '}'")? + b0;
        let obj = &sub[b0..=b1];
        let sh_p = obj.find("\"shape\"").ok_or("missing shape")?;
        let s0 = obj[sh_p..].find('[').ok_or("missing '['")? + sh_p + 1;
        let s1 = obj[s0..].find(']').ok_or("missing ']'")? + s0;
        let mut shape = Vec::new();
        for tok in obj[s0..s1].split(',') {
            let t = tok.trim();
            if !t.is_empty() { shape.push(t.parse::<usize>().map_err(|_| "bad dim")?); }
        }
        let of_p = obj.find("\"data_offsets\"").ok_or("missing data_offsets")?;
        let o0 = obj[of_p..].find('[').ok_or("missing '['")? + of_p + 1;
        let o1 = obj[o0..].find(']').ok_or("missing ']'")? + o0;
        let offs: Vec<usize> = obj[o0..o1]
            .split(',')
            .filter_map(|t| t.trim().parse::<usize>().ok())
            .collect();
        if offs.len() != 2 || base + offs[1] > bytes.len() { return Err("bad offsets".into()); }
        let raw = &bytes[base + offs[0]..base + offs[1]];
        let nelems: usize = shape.iter().product();
        let mut data = Vec::with_capacity(nelems);
        if obj.contains("\"F32\"") {
            if raw.len() < nelems * 4 { return Err("truncated F32 tensor".into()); }
            for c in raw[..nelems * 4].chunks_exact(4) {
                data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        } else if obj.contains("\"BF16\"") {
            if raw.len() < nelems * 2 { return Err("truncated BF16 tensor".into()); }
            for c in raw[..nelems * 2].chunks_exact(2) {
                data.push(verifopt_core::numerics::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        } else if obj.contains("\"F16\"") {
            if raw.len() < nelems * 2 { return Err("truncated F16 tensor".into()); }
            for c in raw[..nelems * 2].chunks_exact(2) {
                data.push(verifopt_core::numerics::f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        } else {
            return Err("unsupported safetensors dtype for SwiGLU compaction".into());
        }
        out.insert(key.to_string(), F32Tensor { shape, data });
    }
    Ok(out)
}

pub fn write_safetensors_f32(path: &Path, tensors: &BTreeMap<String, F32Tensor>) -> Result<(), String> {
    let mut header = String::from("{");
    let mut off = 0usize;
    for (i, (k, t)) in tensors.iter().enumerate() {
        if i > 0 { header.push(','); }
        let nbytes = t.data.len() * 4;
        let sh: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{k}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            sh.join(","),
            off,
            off + nbytes
        ));
        off += nbytes;
    }
    header.push('}');
    while header.len() % 8 != 0 { header.push(' '); }
    let mut buf = Vec::with_capacity(8 + header.len() + off);
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    for t in tensors.values() {
        for &v in &t.data { buf.extend_from_slice(&v.to_le_bytes()); }
    }
    fs::write(path, &buf).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Compact a standalone SwiGLU checkpoint file (`.npz`, `.safetensors`, or `.vopt`) containing `w_gate`, `w_up`, `w_down`.
pub fn compact_swiglu_checkpoint(src: &Path, dst: Option<&Path>) -> Result<DensityReport, String> {
    let ext = src.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let tensors = match ext.as_str() {
        "vopt" => read_vopt_weights(src)?,
        "npz" => read_npz_stored(src)?,
        "safetensors" => read_safetensors_f32(src)?,
        _ => return Err(format!("unsupported train-density container '.{ext}' (use .npz, .safetensors, or .vopt)")),
    };
    let wg = tensors.get("w_gate").ok_or("missing 'w_gate'")?;
    let wu = tensors.get("w_up").ok_or("missing 'w_up'")?;
    let wd = tensors.get("w_down").ok_or("missing 'w_down'")?;
    if wg.shape.len() != 2 || wu.shape != wg.shape || wd.shape.len() != 2 || wd.shape[0] != wg.shape[1] || wd.shape[1] != wg.shape[0] {
        return Err("invalid SwiGLU tensor shapes".into());
    }
    let inter = wg.shape[0];
    let hidden = wg.shape[1];
    let bg = tensors.get("b_gate").map(|t| t.data.as_slice());
    let bu = tensors.get("b_up").map(|t| t.data.as_slice());
    let pruned = prune_dead_swiglu_f32(&wg.data, &wu.data, &wd.data, bg, bu, inter, hidden)?;
    if let Some(dst_p) = dst {
        if pruned.report.exact == 0 {
            return Err("density exactness check failed".into());
        }
        let mut out_map = BTreeMap::new();
        out_map.insert("w_gate".into(), F32Tensor { shape: vec![pruned.report.neurons_after, hidden], data: pruned.w_gate });
        out_map.insert("w_up".into(), F32Tensor { shape: vec![pruned.report.neurons_after, hidden], data: pruned.w_up });
        out_map.insert("w_down".into(), F32Tensor { shape: vec![hidden, pruned.report.neurons_after], data: pruned.w_down });
        if let Some(bg2) = pruned.b_gate {
            out_map.insert("b_gate".into(), F32Tensor { shape: vec![pruned.report.neurons_after], data: bg2 });
        }
        if let Some(bu2) = pruned.b_up {
            out_map.insert("b_up".into(), F32Tensor { shape: vec![pruned.report.neurons_after], data: bu2 });
        }
        let dext = dst_p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        match dext.as_str() {
            "vopt" => write_vopt_weights(dst_p, &out_map)?,
            "safetensors" => write_safetensors_f32(dst_p, &out_map)?,
            _ => write_npz_stored(dst_p, &out_map)?,
        }
    }
    Ok(pruned.report)
}
