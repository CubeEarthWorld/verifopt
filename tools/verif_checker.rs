// VerifOpt V4 — Zero-TCB Direct Disk-Byte & Why3-Extracted C Core Parallel Verifier (Rust + C)
// Tier-1 decision core is machine-extracted verbatim via `why3 extract -D c` from
// `why3/code_audit.mlw::VerifiedReflectionCoreC` -> `tools/verif_core_extracted.c` and
// statically linked via `extern "C"` (closing TCB Gap 4).
// Zero external crates, zero compiler warnings (`rustc -O -D warnings`).
//
// Modes:
//   verif_checker <witness.tsv|.vcert> [threads]
//   verif_checker --mode witness --witness <path> [--threads N]
//   verif_checker --mode disk-exact --src <path> --dst <path> --witness <path.vcert> [--threads N]
//   verif_checker --mode disk-quant --src <path> --dst <path> --spec <spec.txt|.vcert> [--imatrix <imat.gguf>] [--threads N]

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::thread;
use std::time::Instant;

// ============================================================================
// 1. Zero-Crate Read-Only OS Mmap (Windows CreateFileMappingW / Unix mmap)
// ============================================================================
#[cfg(windows)]
mod os_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use std::ptr;
    use std::slice;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    extern "system" {
        fn CreateFileMappingW(
            hfile: *mut c_void,
            attrs: *const c_void,
            protect: u32,
            max_hi: u32,
            max_lo: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            hmapping: *mut c_void,
            access: u32,
            off_hi: u32,
            off_lo: u32,
            bytes: usize,
        ) -> *const u8;
        fn UnmapViewOfFile(addr: *const u8) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }

    pub struct MmapRo {
        _file: File,
        mapping: *mut c_void,
        ptr: *const u8,
        len: usize,
    }
    unsafe impl Send for MmapRo {}
    unsafe impl Sync for MmapRo {}

    impl MmapRo {
        pub fn open(path: &Path) -> Result<Self, String> {
            let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let len = file
                .metadata()
                .map_err(|e| format!("metadata {}: {e}", path.display()))?
                .len() as usize;
            if len == 0 {
                return Ok(Self {
                    _file: file,
                    mapping: ptr::null_mut(),
                    ptr: ptr::null(),
                    len: 0,
                });
            }
            let mapping = unsafe {
                CreateFileMappingW(file.as_raw_handle(), ptr::null(), PAGE_READONLY, 0, 0, ptr::null())
            };
            if mapping.is_null() {
                return Err(format!("CreateFileMappingW failed for {}", path.display()));
            }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
            if ptr.is_null() {
                unsafe { CloseHandle(mapping); }
                return Err(format!("MapViewOfFile failed for {}", path.display()));
            }
            Ok(Self { _file: file, mapping, ptr, len })
        }

        #[inline(always)]
        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(self.ptr, self.len) }
            }
        }
    }

    impl Drop for MmapRo {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { UnmapViewOfFile(self.ptr); }
            }
            if !self.mapping.is_null() {
                unsafe { CloseHandle(self.mapping); }
            }
        }
    }
}

#[cfg(unix)]
mod os_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;
    use std::ptr;
    use std::slice;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    pub struct MmapRo {
        _file: File,
        ptr: *const u8,
        len: usize,
    }
    unsafe impl Send for MmapRo {}
    unsafe impl Sync for MmapRo {}

    impl MmapRo {
        pub fn open(path: &Path) -> Result<Self, String> {
            let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let len = file.metadata().map_err(|e| format!("stat {}: {e}", path.display()))?.len() as usize;
            if len == 0 {
                return Ok(Self { _file: file, ptr: ptr::null(), len: 0 });
            }
            let p = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
            if p as isize == -1 {
                return Err(format!("mmap failed for {}", path.display()));
            }
            Ok(Self { _file: file, ptr: p as *const u8, len })
        }

        #[inline(always)]
        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 { &[] } else { unsafe { slice::from_raw_parts(self.ptr, self.len) } }
        }
    }

    impl Drop for MmapRo {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                unsafe { munmap(self.ptr as *mut c_void, self.len); }
            }
        }
    }
}

use os_mmap::MmapRo;

// ============================================================================
// 2. Pure-Rust FIPS 180-4 SHA-256 (Zero Crates)
// ============================================================================
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let delta = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.h[i] = self.h[i].wrapping_add(delta[i]);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = 64 - self.buf_len;
            let zeros = [0u8; 64];
            self.update(&zeros[..pad]);
        }
        let pad = 56 - self.buf_len;
        let zeros = [0u8; 64];
        self.update(&zeros[..pad]);
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }

    fn digest(data: &[u8]) -> [u8; 32] {
        let mut s = Self::new();
        s.update(data);
        s.finalize()
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

// ============================================================================
// 3. Tier-1 Formally Proven Why3-Extracted C Decision Core (verif_core_extracted.c)
// ============================================================================
extern "C" {
    fn check_tensor_cert_c(
        min_e: i64,
        max_e: i64,
        min_k: i64,
        max_k: i64,
        exp_max: i64,
        has_subnormal: i64,
        has_nonfinite: i64,
        parse_ok: i64,
    ) -> i64;
    fn check_layer_cert_c(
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
    ) -> i64;
    fn check_global_summary_c(
        n_layers: i64,
        n_tensors: i64,
        n_failed: i64,
        sum_before_b: i64,
        sum_after_b: i64,
    ) -> i64;
}

/// Exact order-preserving IEEE-754 f64 -> i64 bit mapping for `VerifiedReflectionCoreC`.
/// Normalizes -0.0 -> 0 and maps NaN -> quiet positive NaN (> 0x7ff0_0000_0000_0000).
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

#[derive(Clone, Debug)]
struct LayerCert {
    layer_id: u32,
    n_tensors: u32,
    fwd_err: f64,
    fwd_tol: f64,
    ortho_err: f64,
    ortho_tol: f64,
    q8k_ratio: f64,
    q8k_tol: f64,
    mse_before: f64,
    mse_after: f64,
}

#[derive(Clone, Debug)]
struct TensorWitness {
    name: String,
    dtype: u8,
    transform_kind: u8,
    exp_max: i64,
    min_e: i64,
    max_e: i64,
    min_k: i64,
    max_k: i64,
    has_subnormal: bool,
    has_nonfinite: bool,
    rows: usize,
    cols: usize,
    row_perm: Vec<u32>,
    col_perm: Vec<u32>,
    k_row: Vec<i8>,
    k_col: Vec<i8>,
    tensor_sha256: [u8; 32],
}

#[derive(Clone, Debug)]
struct CouplingWitness {
    kind: u8, // 0=NormLinear, 1=SwiGLU, 2=ShortConv, 3=AttnVO_GQA
    tensor_indices: Vec<u32>,
    n_q: u32,
    n_kv: u32,
    head_dim: u32,
}

#[derive(Debug)]
struct VcertBundle {
    mode: u8,
    src_merkle_sha256: [u8; 32],
    dst_merkle_sha256: [u8; 32],
    layers: Vec<LayerCert>,
    tensors: Vec<TensorWitness>,
    couplings: Vec<CouplingWitness>,
}

#[inline(always)]
fn check_tensor_cert_i64(t: &TensorWitness) -> bool {
    if t.transform_kind == 4 || t.transform_kind == 3 || t.transform_kind == 0 {
        // Quantized / OrthoHad / Identity tensors do not apply Po2 exponent shifts
        return !t.has_nonfinite;
    }
    unsafe {
        check_tensor_cert_c(
            t.min_e,
            t.max_e,
            t.min_k,
            t.max_k,
            t.exp_max,
            i64::from(t.has_subnormal),
            i64::from(t.has_nonfinite),
            1,
        ) == 1
    }
}

#[inline(always)]
fn check_layer_cert_v3(l: &LayerCert) -> bool {
    unsafe {
        check_layer_cert_c(
            i64::from(l.n_tensors),
            1,
            f64_to_why3_bits(l.fwd_err),
            f64_to_why3_bits(l.fwd_tol),
            f64_to_why3_bits(l.ortho_err),
            f64_to_why3_bits(l.ortho_tol),
            f64_to_why3_bits(l.q8k_ratio),
            f64_to_why3_bits(l.q8k_tol),
            f64_to_why3_bits(l.mse_before),
            f64_to_why3_bits(l.mse_after),
        ) == 1
    }
}

// Formally proven bidirectionally equivalent (`<->`) to field-unpacked `strict_float_elem_exact`
// in `why3/code_audit.mlw::PackedBitwisePo2OptimizationAudit` (23/23 Valid, 0 Axioms).
#[inline(always)]
fn fast_packed_u16_exact<
    const ONE_EXP: u16,
    const INF_EXP: u16,
    const EXP_MAX: i64,
    const MANT_BITS: u32,
>(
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
// 4. Binary .vcert & V3 Text TSV Parsers
// ============================================================================
struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self { Self { data, pos: 0 } }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos.checked_add(n).map_or(true, |end| end > self.data.len()) {
            return Err(format!("unexpected EOF at {} (need {n})", self.pos));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> Result<i32, String> { Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn f64_bits(&mut self) -> Result<f64, String> { Ok(f64::from_bits(self.u64()?)) }
    fn bytes32(&mut self) -> Result<[u8; 32], String> { Ok(self.take(32)?.try_into().unwrap()) }
}

fn parse_vcert_binary(data: &[u8]) -> Result<VcertBundle, String> {
    let mut r = BinReader::new(data);
    let magic = r.take(8)?;
    if magic != b"VOPT3\0\0\0" {
        return Err("invalid .vcert magic".to_string());
    }
    let version = r.u32()?;
    if version != 3 {
        return Err(format!("unsupported .vcert version {version}"));
    }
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
            layer_id: r.u32()?,
            n_tensors: r.u32()?,
            fwd_err: r.f64_bits()?,
            fwd_tol: r.f64_bits()?,
            ortho_err: r.f64_bits()?,
            ortho_tol: r.f64_bits()?,
            q8k_ratio: r.f64_bits()?,
            q8k_tol: r.f64_bits()?,
            mse_before: r.f64_bits()?,
            mse_after: r.f64_bits()?,
        });
    }

    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name_len = r.u16()? as usize;
        let name = std::str::from_utf8(r.take(name_len)?)
            .map_err(|_| "invalid utf8 tensor name")?
            .to_string();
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
        let kr_bytes = r.take(kr_len)?;
        let k_row: Vec<i8> = kr_bytes.iter().map(|&b| b as i8).collect();

        let kc_len = r.u32()? as usize;
        let kc_bytes = r.take(kc_len)?;
        let k_col: Vec<i8> = kc_bytes.iter().map(|&b| b as i8).collect();

        let _cert_w_mse = r.f64_bits()?;
        let _cert_max_abs = r.f64_bits()?;
        let tensor_sha256 = r.bytes32()?;

        tensors.push(TensorWitness {
            name,
            dtype,
            transform_kind,
            exp_max,
            min_e,
            max_e,
            min_k,
            max_k,
            has_subnormal: (flags & 1) != 0,
            has_nonfinite: (flags & 2) != 0,
            rows,
            cols,
            row_perm,
            col_perm,
            k_row,
            k_col,
            tensor_sha256,
        });
    }

    let mut couplings = Vec::with_capacity(n_couplings);
    for _ in 0..n_couplings {
        let kind = r.u8()?;
        let n_idx = r.u8()? as usize;
        let mut tensor_indices = Vec::with_capacity(n_idx);
        for _ in 0..n_idx { tensor_indices.push(r.u32()?); }
        let n_q = r.u32()?;
        let n_kv = r.u32()?;
        let head_dim = r.u32()?;
        couplings.push(CouplingWitness { kind, tensor_indices, n_q, n_kv, head_dim });
    }

    Ok(VcertBundle {
        mode,
        src_merkle_sha256,
        dst_merkle_sha256,
        layers,
        tensors,
        couplings,
    })
}

fn parse_f64_exact(s: &str, field: &str) -> Result<f64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let bits = u64::from_str_radix(hex, 16).map_err(|_| format!("bad hex f64 for {field}: '{s}'"))?;
        Ok(f64::from_bits(bits))
    } else {
        s.parse::<f64>().map_err(|_| format!("bad f64 for {field}: '{s}'"))
    }
}

fn parse_bool_strict(s: &str, field: &str) -> Result<bool, String> {
    match s {
        "0" | "false" => Ok(false),
        "1" | "true" => Ok(true),
        _ => Err(format!("invalid bool for {field}: '{s}'")),
    }
}

fn parse_tsv_v3(content: &str) -> Result<VcertBundle, String> {
    let mut layers = Vec::new();
    let mut tensors = Vec::new();
    for (lineno, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        match cols[0] {
            "LAYER" => {
                if cols.len() != 11 {
                    return Err(format!("line {}: LAYER expects 11 cols, got {}", lineno + 1, cols.len()));
                }
                layers.push(LayerCert {
                    layer_id: cols[1].parse().map_err(|_| format!("line {}: bad layer_id", lineno + 1))?,
                    n_tensors: cols[2].parse().map_err(|_| format!("line {}: bad n_tensors", lineno + 1))?,
                    fwd_err: parse_f64_exact(cols[3], "fwd_err")?,
                    fwd_tol: parse_f64_exact(cols[4], "fwd_tol")?,
                    ortho_err: parse_f64_exact(cols[5], "ortho_err")?,
                    ortho_tol: parse_f64_exact(cols[6], "ortho_tol")?,
                    q8k_ratio: parse_f64_exact(cols[7], "q8k_ratio")?,
                    q8k_tol: parse_f64_exact(cols[8], "q8k_tol")?,
                    mse_before: parse_f64_exact(cols[9], "mse_before")?,
                    mse_after: parse_f64_exact(cols[10], "mse_after")?,
                });
            }
            "TENSOR" => {
                if cols.len() != 10 {
                    return Err(format!("line {}: TENSOR expects 10 cols, got {}", lineno + 1, cols.len()));
                }
                tensors.push(TensorWitness {
                    name: format!("layer_{}_{}", cols[1], cols[2]),
                    dtype: 0,
                    transform_kind: 1,
                    exp_max: cols[3].parse().map_err(|_| format!("line {}: bad exp_max", lineno + 1))?,
                    min_e: cols[4].parse().map_err(|_| format!("line {}: bad min_e", lineno + 1))?,
                    max_e: cols[5].parse().map_err(|_| format!("line {}: bad max_e", lineno + 1))?,
                    min_k: cols[6].parse().map_err(|_| format!("line {}: bad min_k", lineno + 1))?,
                    max_k: cols[7].parse().map_err(|_| format!("line {}: bad max_k", lineno + 1))?,
                    has_subnormal: parse_bool_strict(cols[8], "has_subnormal")?,
                    has_nonfinite: parse_bool_strict(cols[9], "has_nonfinite")?,
                    rows: 0,
                    cols: 0,
                    row_perm: Vec::new(),
                    col_perm: Vec::new(),
                    k_row: Vec::new(),
                    k_col: Vec::new(),
                    tensor_sha256: [0; 32],
                });
            }
            _ => {
                // Reject legacy 12-column malformed or unknown rows with clear error
                if cols.len() == 12 {
                    // Legacy V2 TSV support with V3 strict i64 + min_k<=max_k checks!
                    let lid: u32 = cols[0].parse().map_err(|_| format!("line {}: bad layer", lineno + 1))?;
                    tensors.push(TensorWitness {
                        name: format!("layer_{}_{}", lid, cols[1]),
                        dtype: 0,
                        transform_kind: 1,
                        exp_max: 254,
                        min_e: cols[2].parse().map_err(|_| format!("line {}: bad min_e", lineno + 1))?,
                        max_e: cols[3].parse().map_err(|_| format!("line {}: bad max_e", lineno + 1))?,
                        min_k: cols[4].parse().map_err(|_| format!("line {}: bad min_k", lineno + 1))?,
                        max_k: cols[5].parse().map_err(|_| format!("line {}: bad max_k", lineno + 1))?,
                        has_subnormal: parse_bool_strict(cols[6], "has_subnormal")?,
                        has_nonfinite: parse_bool_strict(cols[7], "has_nonfinite")?,
                        rows: 0,
                        cols: 0,
                        row_perm: Vec::new(),
                        col_perm: Vec::new(),
                        k_row: Vec::new(),
                        k_col: Vec::new(),
                        tensor_sha256: [0; 32],
                    });
                    layers.push(LayerCert {
                        layer_id: lid,
                        n_tensors: 1,
                        fwd_err: parse_f64_exact(cols[8], "fwd_err")?,
                        fwd_tol: parse_f64_exact(cols[9], "fwd_tol")?,
                        ortho_err: 0.0,
                        ortho_tol: 1e-5,
                        q8k_ratio: 1.0,
                        q8k_tol: 1.0,
                        mse_before: parse_f64_exact(cols[10], "mse_before")?,
                        mse_after: parse_f64_exact(cols[11], "mse_after")?,
                    });
                } else {
                    return Err(format!("line {}: unknown record type '{}'", lineno + 1, cols[0]));
                }
            }
        }
    }
    Ok(VcertBundle {
        mode: 0,
        src_merkle_sha256: [0; 32],
        dst_merkle_sha256: [0; 32],
        layers,
        tensors,
        couplings: Vec::new(),
    })
}

fn load_witness(path: &Path) -> Result<VcertBundle, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.starts_with(b"VOPT3\0\0\0") {
        parse_vcert_binary(&bytes)
    } else {
        let s = std::str::from_utf8(&bytes).map_err(|_| "invalid utf8 in witness TSV")?;
        parse_tsv_v3(s)
    }
}

// ============================================================================
// 5. Pure-Rust Container Parsers: GGUF v2/v3 & Safetensors (Single + Sharded)
// ============================================================================
#[derive(Clone, Debug)]
struct ContainerTensor {
    shape: Vec<usize>, // canonical row-major (outer -> inner)
    dtype_code: u32,   // GGMLQuantizationType id (or mapped from Safetensors)
    shard_idx: usize,
    offset: usize,
    nbytes: usize,
}

struct ContainerModel {
    shards: Vec<MmapRo>,
    tensors: BTreeMap<String, ContainerTensor>,
    meta_hash: [u8; 32],
}

impl ContainerModel {
    #[inline(always)]
    fn slice(&self, t: &ContainerTensor) -> &[u8] {
        &self.shards[t.shard_idx].as_slice()[t.offset..t.offset + t.nbytes]
    }
}

// GGML type constants
const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_Q4_0: u32 = 2;
const GGML_Q8_0: u32 = 8;
const GGML_Q3_K: u32 = 11;
const GGML_Q4_K: u32 = 12;
const GGML_Q5_K: u32 = 13;
const GGML_Q6_K: u32 = 14;
const GGML_IQ3_XXS: u32 = 18;
const GGML_IQ4_NL: u32 = 20;
const GGML_IQ3_S: u32 = 21;
const GGML_IQ4_XS: u32 = 23;
const GGML_BF16: u32 = 30;
const GGML_MXFP4: u32 = 39;

fn ggml_block_info(dtype_code: u32) -> Result<(usize, usize), String> {
    match dtype_code {
        GGML_F32 => Ok((1, 4)),
        GGML_F16 | GGML_BF16 => Ok((1, 2)),
        GGML_Q4_0 => Ok((32, 18)),
        GGML_Q8_0 => Ok((32, 34)),
        GGML_Q3_K => Ok((256, 110)),
        GGML_Q4_K => Ok((256, 144)),
        GGML_Q5_K => Ok((256, 176)),
        GGML_Q6_K => Ok((256, 210)),
        GGML_IQ3_XXS => Ok((256, 98)),
        GGML_IQ4_NL => Ok((32, 18)),
        GGML_IQ3_S => Ok((256, 110)),
        GGML_IQ4_XS => Ok((256, 136)),
        GGML_MXFP4 => Ok((32, 17)),
        3 => Ok((32, 20)),   // Q4_1
        6 => Ok((32, 22)),   // Q5_0
        7 => Ok((32, 24)),   // Q5_1
        10 => Ok((256, 84)), // Q2_K
        _ => Err(format!("unsupported ggml dtype code {dtype_code}")),
    }
}

fn ggml_name_to_code(name: &str) -> Option<u32> {
    match name.to_ascii_lowercase().as_str() {
        "f32" => Some(GGML_F32),
        "f16" => Some(GGML_F16),
        "bf16" => Some(GGML_BF16),
        "q4_0" => Some(GGML_Q4_0),
        "q8_0" => Some(GGML_Q8_0),
        "q3_k" => Some(GGML_Q3_K),
        "q4_k" => Some(GGML_Q4_K),
        "q5_k" => Some(GGML_Q5_K),
        "q6_k" => Some(GGML_Q6_K),
        "iq3_xxs" => Some(GGML_IQ3_XXS),
        "iq4_nl" => Some(GGML_IQ4_NL),
        "iq3_s" => Some(GGML_IQ3_S),
        "iq4_xs" => Some(GGML_IQ4_XS),
        "mxfp4" => Some(GGML_MXFP4),
        _ => None,
    }
}

fn ggml_code_to_name(code: u32) -> &'static str {
    match code {
        GGML_F32 => "f32",
        GGML_F16 => "f16",
        GGML_BF16 => "bf16",
        GGML_Q4_0 => "q4_0",
        GGML_Q8_0 => "q8_0",
        GGML_Q3_K => "q3_K",
        GGML_Q4_K => "q4_K",
        GGML_Q5_K => "q5_K",
        GGML_Q6_K => "q6_K",
        GGML_IQ3_XXS => "iq3_xxs",
        GGML_IQ4_NL => "iq4_nl",
        GGML_IQ3_S => "iq3_s",
        GGML_IQ4_XS => "iq4_xs",
        GGML_MXFP4 => "mxfp4",
        _ => "other",
    }
}

fn skip_gguf_value(r: &mut BinReader<'_>, vtype: u32) -> Result<Option<u64>, String> {
    match vtype {
        0 | 1 | 7 => { let v = r.u8()? as u64; Ok(Some(v)) }
        2 | 3 => { let v = r.u16()? as u64; Ok(Some(v)) }
        4 | 5 | 6 => { let v = r.u32()? as u64; Ok(Some(v)) }
        10 | 11 | 12 => { let v = r.u64()?; Ok(Some(v)) }
        8 => {
            let len = r.u64()? as usize;
            r.take(len)?;
            Ok(None)
        }
        9 => {
            let elem_t = r.u32()?;
            let count = r.u64()? as usize;
            match elem_t {
                0 | 1 | 7 => { r.take(count)?; }
                2 | 3 => { r.take(count * 2)?; }
                4 | 5 | 6 => { r.take(count * 4)?; }
                10 | 11 | 12 => { r.take(count * 8)?; }
                _ => {
                    for _ in 0..count {
                        skip_gguf_value(r, elem_t)?;
                    }
                }
            }
            Ok(None)
        }
        _ => Err(format!("unknown GGUF kv value type {vtype}")),
    }
}

fn parse_gguf(path: &Path) -> Result<ContainerModel, String> {
    let mmap = MmapRo::open(path)?;
    let data = mmap.as_slice();
    let mut r = BinReader::new(data);
    if r.take(4)? != b"GGUF" {
        return Err(format!("not a GGUF file: {}", path.display()));
    }
    let version = r.u32()?;
    if version != 2 && version != 3 {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let n_tensors = r.u64()? as usize;
    let n_kv = r.u64()? as usize;

    let mut alignment: usize = 32;
    let mut kv_entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for _ in 0..n_kv {
        let klen = r.u64()? as usize;
        let key = std::str::from_utf8(r.take(klen)?).map_err(|_| "bad utf8 kv key")?.to_string();
        let val_start = r.pos;
        let vtype = r.u32()?;
        let scalar = skip_gguf_value(&mut r, vtype)?;
        let val_end = r.pos;
        if key == "general.alignment" {
            if let Some(a) = scalar {
                if a > 0 { alignment = a as usize; }
            }
            continue;
        }
        if key.starts_with("verifopt.") || key == "general.file_type" || key == "general.quantization_version" {
            continue;
        }
        kv_entries.insert(key, data[val_start..val_end].to_vec());
    }
    let mut mh = Sha256::new();
    for (k, v) in &kv_entries {
        mh.update(k.as_bytes());
        mh.update(&[0]);
        mh.update(v);
    }
    let meta_hash = mh.finalize();

    let mut raw_tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let nlen = r.u64()? as usize;
        let name = std::str::from_utf8(r.take(nlen)?).map_err(|_| "bad utf8 tensor name")?.to_string();
        let ndim = r.u32()? as usize;
        let mut gguf_dims = Vec::with_capacity(ndim);
        for _ in 0..ndim { gguf_dims.push(r.u64()? as usize); }
        gguf_dims.reverse(); // GGUF stores inner-first; reverse to canonical row-major (outer -> inner)
        let dtype_code = r.u32()?;
        let rel_off = r.u64()? as usize;
        raw_tensors.push((name, gguf_dims, dtype_code, rel_off));
    }

    let data_base = ((r.pos + alignment - 1) / alignment) * alignment;
    let mut tensors = BTreeMap::new();
    for (name, shape, dtype_code, rel_off) in raw_tensors {
        let (bs, ts) = ggml_block_info(dtype_code)?;
        let nelems: usize = shape.iter().product();
        if nelems % bs != 0 {
            return Err(format!("tensor {name} nelems {nelems} not multiple of block_size {bs}"));
        }
        let nbytes = (nelems / bs) * ts;
        let offset = data_base + rel_off;
        if offset + nbytes > data.len() {
            return Err(format!("tensor {name} exceeds EOF ({} > {})", offset + nbytes, data.len()));
        }
        tensors.insert(name, ContainerTensor {
            shape,
            dtype_code,
            shard_idx: 0,
            offset,
            nbytes,
        });
    }

    Ok(ContainerModel { shards: vec![mmap], tensors, meta_hash })
}

// Minimal recursive-descent JSON parser for Safetensors headers
#[derive(Debug)]
enum JsonVal {
    Obj(BTreeMap<String, JsonVal>),
    Arr(Vec<JsonVal>),
    Str(String),
    Num(i64),
    Other,
}

struct JsonParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.i >= self.s.len() || self.s[self.i] != b'"' {
            return Err("expected json string".into());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            self.i += 1;
            if c == b'"' { return Ok(out); }
            if c == b'\\' {
                if self.i >= self.s.len() { return Err("truncated json escape".into()); }
                let e = self.s[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.i + 4 > self.s.len() { return Err("bad \\u".into()); }
                        let hex = std::str::from_utf8(&self.s[self.i..self.i + 4]).map_err(|_| "bad utf8")?;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| "bad \\u hex")?;
                        self.i += 4;
                        if let Some(ch) = char::from_u32(code) { out.push(ch); }
                    }
                    _ => out.push(e as char),
                }
            } else {
                out.push(c as char);
            }
        }
        Err("unterminated json string".into())
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.i >= self.s.len() { return Err("unexpected json EOF".into()); }
        match self.s[self.i] {
            b'{' => {
                self.i += 1;
                let mut m = BTreeMap::new();
                self.skip_ws();
                if self.i < self.s.len() && self.s[self.i] == b'}' {
                    self.i += 1;
                    return Ok(JsonVal::Obj(m));
                }
                loop {
                    let k = self.parse_str()?;
                    self.skip_ws();
                    if self.i >= self.s.len() || self.s[self.i] != b':' { return Err("expected ':'".into()); }
                    self.i += 1;
                    let v = self.parse_val()?;
                    m.insert(k, v);
                    self.skip_ws();
                    if self.i >= self.s.len() { return Err("unterminated object".into()); }
                    if self.s[self.i] == b',' { self.i += 1; continue; }
                    if self.s[self.i] == b'}' { self.i += 1; break; }
                    return Err("expected ',' or '}'".into());
                }
                Ok(JsonVal::Obj(m))
            }
            b'[' => {
                self.i += 1;
                let mut a = Vec::new();
                self.skip_ws();
                if self.i < self.s.len() && self.s[self.i] == b']' {
                    self.i += 1;
                    return Ok(JsonVal::Arr(a));
                }
                loop {
                    a.push(self.parse_val()?);
                    self.skip_ws();
                    if self.i >= self.s.len() { return Err("unterminated array".into()); }
                    if self.s[self.i] == b',' { self.i += 1; continue; }
                    if self.s[self.i] == b']' { self.i += 1; break; }
                    return Err("expected ',' or ']'".into());
                }
                Ok(JsonVal::Arr(a))
            }
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b'-' | b'0'..=b'9' => {
                let start = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                let txt = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "bad num")?;
                if let Ok(n) = txt.parse::<i64>() { Ok(JsonVal::Num(n)) } else { Ok(JsonVal::Other) }
            }
            _ => {
                while self.i < self.s.len() && self.s[self.i].is_ascii_alphabetic() { self.i += 1; }
                Ok(JsonVal::Other)
            }
        }
    }
}

fn st_dtype_to_code(dt: &str) -> u32 {
    match dt {
        "BF16" => GGML_BF16,
        "F16" => GGML_F16,
        "F32" => GGML_F32,
        "F64" => 100,
        "I64" => 101,
        "I32" => 102,
        "I16" => 103,
        "I8" => 104,
        "U64" => 105,
        "U32" => 106,
        "U16" => 107,
        "U8" => 108,
        "BOOL" => 109,
        "F8_E4M3" => 110,
        "F8_E5M2" => 111,
        _ => 199,
    }
}

fn parse_safetensors_shard(
    path: &Path,
    shard_idx: usize,
    tensors: &mut BTreeMap<String, ContainerTensor>,
    mh: &mut Sha256,
) -> Result<MmapRo, String> {
    let mmap = MmapRo::open(path)?;
    let data = mmap.as_slice();
    if data.len() < 8 { return Err(format!("truncated safetensors {}", path.display())); }
    let hlen = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    if hlen % 8 != 0 || 8 + hlen > data.len() {
        return Err(format!("invalid safetensors header_len {hlen} in {}", path.display()));
    }
    let mut jp = JsonParser { s: &data[8..8 + hlen], i: 0 };
    let JsonVal::Obj(root) = jp.parse_val()? else { return Err("safetensors header not object".into()); };
    let base = 8 + hlen;
    for (k, v) in root {
        if k == "__metadata__" {
            if let JsonVal::Obj(mm) = v {
                for (mk, mv) in mm {
                    if mk.starts_with("verifopt.") { continue; }
                    mh.update(mk.as_bytes());
                    if let JsonVal::Str(s) = mv { mh.update(s.as_bytes()); }
                }
            }
            continue;
        }
        let JsonVal::Obj(info) = v else { continue; };
        let Some(JsonVal::Str(dt)) = info.get("dtype") else { return Err(format!("missing dtype for {k}")); };
        let Some(JsonVal::Arr(sh)) = info.get("shape") else { return Err(format!("missing shape for {k}")); };
        let Some(JsonVal::Arr(offs)) = info.get("data_offsets") else { return Err(format!("missing offsets for {k}")); };
        if offs.len() != 2 { return Err(format!("bad data_offsets for {k}")); }
        let (JsonVal::Num(s0), JsonVal::Num(s1)) = (&offs[0], &offs[1]) else { return Err("bad offset nums".into()); };
        if *s0 < 0 || *s1 < *s0 { return Err(format!("invalid offset range for {k}")); }
        let offset = base + (*s0 as usize);
        let nbytes = (*s1 - *s0) as usize;
        if offset + nbytes > data.len() { return Err(format!("tensor {k} exceeds shard EOF")); }
        let mut shape = Vec::with_capacity(sh.len());
        for d in sh {
            let JsonVal::Num(n) = d else { return Err("bad shape dim".into()); };
            shape.push(*n as usize);
        }
        tensors.insert(k, ContainerTensor {
            shape,
            dtype_code: st_dtype_to_code(dt),
            shard_idx,
            offset,
            nbytes,
        });
    }
    Ok(mmap)
}

fn parse_container(path: &Path) -> Result<ContainerModel, String> {
    if path.is_dir() {
        let idx = path.join("model.safetensors.index.json");
        if idx.exists() {
            return parse_container(&idx);
        }
        let single = path.join("model.safetensors");
        if single.exists() {
            return parse_container(&single);
        }
        return Err(format!("no safetensors found in dir {}", path.display()));
    }
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "gguf" {
        return parse_gguf(path);
    }
    if ext == "safetensors" {
        let mut tensors = BTreeMap::new();
        let mut mh = Sha256::new();
        let mmap = parse_safetensors_shard(path, 0, &mut tensors, &mut mh)?;
        return Ok(ContainerModel { shards: vec![mmap], tensors, meta_hash: mh.finalize() });
    }
    if ext == "json" {
        let raw = fs::read(path).map_err(|e| format!("read index {}: {e}", path.display()))?;
        let mut jp = JsonParser { s: &raw, i: 0 };
        let JsonVal::Obj(root) = jp.parse_val()? else { return Err("index json not object".into()); };
        let Some(JsonVal::Obj(wm)) = root.get("weight_map") else { return Err("missing weight_map".into()); };
        let mut shard_names: Vec<String> = wm.values().filter_map(|v| match v { JsonVal::Str(s) => Some(s.clone()), _ => None }).collect();
        shard_names.sort();
        shard_names.dedup();
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut tensors = BTreeMap::new();
        let mut mh = Sha256::new();
        for (idx, sname) in shard_names.iter().enumerate() {
            let mm = parse_safetensors_shard(&parent.join(sname), idx, &mut tensors, &mut mh)?;
            shards.push(mm);
        }
        return Ok(ContainerModel { shards, tensors, meta_hash: mh.finalize() });
    }
    Err(format!("unsupported container format: {}", path.display()))
}

// ============================================================================
// 6. Exact IEEE-754 FP16 & GGML Block Dequantizers (0-diff vs ggml-quants.c)
// ============================================================================
#[inline(always)]
fn f16_is_finite(bits: u16) -> bool {
    ((bits >> 10) & 0x1F) != 0x1F
}

#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    let s = u32::from((bits >> 15) & 1) << 31;
    let e = u32::from((bits >> 10) & 0x1F);
    let m = u32::from(bits & 0x3FF);
    if e == 0 {
        if m == 0 {
            f32::from_bits(s)
        } else {
            let mut mm = m;
            let mut ee = 127 - 14;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            mm &= 0x3FF;
            f32::from_bits(s | (ee << 23) | (mm << 13))
        }
    } else if e == 31 {
        f32::from_bits(s | 0x7F800000 | (m << 13))
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

#[inline(always)]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline(always)]
fn read_f16_checked(b: &[u8]) -> Result<f32, ()> {
    let bits = u16::from_le_bytes([b[0], b[1]]);
    if !f16_is_finite(bits) { return Err(()); }
    Ok(f16_to_f32(bits))
}

#[inline(always)]
fn e8m0_to_f32_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 { 0x00200000u32 << x } else { u32::from(x - 1) << 23 };
    f32::from_bits(bits)
}

const KVALUES_IQ4NL: [f32; 16] = [
    -127., -104., -83., -65., -49., -35., -22., -10.,
    1., 13., 25., 38., 53., 69., 89., 113.,
];
const KVALUES_MXFP4: [f32; 16] = [
    0., 1., 2., 3., 4., 6., 8., 12., 0., -1., -2., -3., -4., -6., -8., -12.,
];
const KSIGNS_IQ2XXS: [u8; 128] = [
    0x00,0x81,0x82,0x03,0x84,0x05,0x06,0x87,0x88,0x09,0x0a,0x8b,0x0c,0x8d,0x8e,0x0f,
    0x90,0x11,0x12,0x93,0x14,0x95,0x96,0x17,0x18,0x99,0x9a,0x1b,0x9c,0x1d,0x1e,0x9f,
    0xa0,0x21,0x22,0xa3,0x24,0xa5,0xa6,0x27,0x28,0xa9,0xaa,0x2b,0xac,0x2d,0x2e,0xaf,
    0x30,0xb1,0xb2,0x33,0xb4,0x35,0x36,0xb7,0xb8,0x39,0x3a,0xbb,0x3c,0xbd,0xbe,0x3f,
    0xc0,0x41,0x42,0xc3,0x44,0xc5,0xc6,0x47,0x48,0xc9,0xca,0x4b,0xcc,0x4d,0x4e,0xcf,
    0x50,0xd1,0xd2,0x53,0xd4,0x55,0x56,0xd7,0xd8,0x59,0x5a,0xdb,0x5c,0xdd,0xde,0x5f,
    0x60,0xe1,0xe2,0x63,0xe4,0x65,0x66,0xe7,0xe8,0x69,0x6a,0xeb,0x6c,0xed,0xee,0x6f,
    0xf0,0x71,0x72,0xf3,0x74,0xf5,0xf6,0x77,0x78,0xf9,0xfa,0x7b,0xfc,0x7d,0x7e,0xff,
];

const IQ3S_HEX: &str = concat!(
    "0000010002000500070010001100120014001600200021002500330040004200",
    "4500470051005300600062007100740077000001010102010401100111011501",
    "2001230127013101350144016101650172010002010205020702100213021602",
    "2102250230023402420245024702510253027002730203031103150320032203",
    "3103330336034403500352036703710375030004130417042104240432044004",
    "4304510470040205040520052205260533054105450547056605730506061106",
    "1306310652067106000702070407200722072607330750075407001001100210",
    "0410101011101310151017102010221031103410361054105610611072100011",
    "0111031106111011141121113011331141115011521170117611001212121512",
    "1712201224123212401243125512601272120113041307131013131321132713",
    "3013341341136213701303140514121414143114331442144614501454140115",
    "1015131521153015321551152016241627164416461601170317101712172117",
    "3517411762177017002001200320052007201020122014201620212023202720",
    "3020322041204320452050205220672070207320752000210221102113211721",
    "2221252131213421422151210122042207222122232230223722412253225722",
    "7122742200230223052311232223242331233323422350236623012407242024",
    "2324322435244124722475240425112522253725402553257025002602260726",
    "2126552661260527112726273027432750270230113013301530173022303130",
    "3330353042304430473051306330713001310331053114312131233140316031",
    "7231763100321232203232323432503201331033143321332333273330334133",
    "4333473355337333033411341634223431345234603464340135103512352535",
    "3235443556357335163641360137033720372237353700400440124020402440",
    "2740324041405040704002410741114113412241304135414341514155410142",
    "0342104215422142334240425742624270420443114313432043224331433543",
    "0044024424443744404471440545074521456245134634466046104715473047",
    "4347514702501050145022504050445047505250665074500151035105511251",
    "2151325172510052115223523052365253520253075310532753445351536553",
    "7353015404542054325446541255265551555355425602570457225711601360",
    "1560316033606060006120612761646112623462426255626262706200631463",
    "2163406325644364626400650365346560650566406611671367007004700770",
    "2070227036704070547062700271117124714371457101720472107216722172",
    "3072517202733273357353730174057413742074507422754275027631760077"
);

const IQ3XXS_HEX: &str = concat!(
    "0000020004001100130017002000220031004200730075000101030110011201",
    "2101250130013201410154017001000202020402110220022202310233023702",
    "5102570275020103070310031203250370031304370444045704730475040105",
    "0705320552053506640610071407160743076107011003101010121021102310",
    "3010321034104710501000110211111120112211011203121012121221123012",
    "7212001302132013311346136613011405145014201524154615711505162217",
    "4017002002201120132020202220262031204220012103210521102112212121",
    "3021632167217021002202221122172220222222372240225522012310231423",
    "7023742335245324032527254125742501270327162745270130103012302130",
    "2330503065307230003102312031313144314631013203321032253252327232",
    "1133333330344734723400350635223555351436363663363337603704401740",
    "3540374053405740744120423742404260426642074345430444514464442545",
    "4345704505471047124730471250415070500051065126515551145232527252",
    "0253535310542354275472540255315550562457425724604460466064602161",
    "6161176264623063366344640565526533660367216703700570077010703270",
    "5270267140711272457252720073157333736073217441740075027524753076"
);

fn decode_iq3_grid<const N: usize>(hex: &str, map: [f32; 8]) -> [[f32; 4]; N] {
    let b = hex.as_bytes();
    let mut out = [[0.0f32; 4]; N];
    let hex_val = |c: u8| -> u8 { if c > 0x40 { (c + 9) & 0x0F } else { c & 0x0F } };
    for q in 0..N {
        for j in 0..2 {
            let p = (q * 2 + j) * 2;
            let byte = (hex_val(b[p]) << 4) | hex_val(b[p + 1]);
            out[q][2 * j] = map[(byte & 0x07) as usize];
            out[q][2 * j + 1] = map[((byte >> 4) & 0x07) as usize];
        }
    }
    out
}

fn iq3s_grid() -> &'static [[f32; 4]; 512] {
    static CELL: OnceLock<[[f32; 4]; 512]> = OnceLock::new();
    CELL.get_or_init(|| decode_iq3_grid::<512>(IQ3S_HEX, [1., 3., 5., 7., 9., 11., 13., 15.]))
}

fn iq3xxs_grid() -> &'static [[f32; 4]; 256] {
    static CELL: OnceLock<[[f32; 4]; 256]> = OnceLock::new();
    CELL.get_or_init(|| decode_iq3_grid::<256>(IQ3XXS_HEX, [4., 12., 20., 28., 36., 44., 52., 62.]))
}

// Dequantizes 1 row of `ncols` elements into `out`, returning Err(()) if ANY scale is NaN/Inf.
fn dequant_row_checked(raw: &[u8], ncols: usize, dtype_code: u32, out: &mut [f32]) -> Result<usize, ()> {
    match dtype_code {
        GGML_F32 => {
            for j in 0..ncols {
                let v = f32::from_le_bytes(raw[4 * j..4 * j + 4].try_into().unwrap());
                if !v.is_finite() { return Err(()); }
                out[j] = v;
            }
            Ok(ncols)
        }
        GGML_F16 => {
            for j in 0..ncols {
                out[j] = read_f16_checked(&raw[2 * j..2 * j + 2])?;
            }
            Ok(ncols)
        }
        GGML_BF16 => {
            for j in 0..ncols {
                let bits = u16::from_le_bytes([raw[2 * j], raw[2 * j + 1]]);
                if ((bits >> 7) & 0xFF) == 0xFF { return Err(()); }
                out[j] = bf16_to_f32(bits);
            }
            Ok(ncols)
        }
        GGML_Q4_0 => {
            let nb = ncols / 32;
            for b in 0..nb {
                let blk = &raw[b * 18..(b + 1) * 18];
                let d = read_f16_checked(&blk[0..2])?;
                let o = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let q = blk[2 + j];
                    o[j] = d * ((q & 0x0F) as i32 - 8) as f32;
                    o[j + 16] = d * ((q >> 4) as i32 - 8) as f32;
                }
            }
            Ok(nb)
        }
        GGML_Q8_0 => {
            let nb = ncols / 32;
            for b in 0..nb {
                let blk = &raw[b * 34..(b + 1) * 34];
                let d = read_f16_checked(&blk[0..2])?;
                let o = &mut out[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    o[j] = d * (blk[2 + j] as i8) as f32;
                }
            }
            Ok(nb)
        }
        GGML_MXFP4 => {
            let nb = ncols / 32;
            for b in 0..nb {
                let blk = &raw[b * 17..(b + 1) * 17];
                if blk[0] == 255 { return Err(()); }
                let d = e8m0_to_f32_half(blk[0]);
                let o = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let q = blk[1 + j];
                    o[j] = d * KVALUES_MXFP4[(q & 0x0F) as usize];
                    o[j + 16] = d * KVALUES_MXFP4[(q >> 4) as usize];
                }
            }
            Ok(nb)
        }
        GGML_IQ4_NL => {
            let nb = ncols / 32;
            for b in 0..nb {
                let blk = &raw[b * 18..(b + 1) * 18];
                let d = read_f16_checked(&blk[0..2])?;
                let o = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let q = blk[2 + j];
                    o[j] = d * KVALUES_IQ4NL[(q & 0x0F) as usize];
                    o[j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize];
                }
            }
            Ok(nb)
        }
        GGML_IQ4_XS => {
            let nb = ncols / 256;
            for b in 0..nb {
                let blk = &raw[b * 136..(b + 1) * 136];
                let d = read_f16_checked(&blk[0..2])?;
                let sh = u16::from_le_bytes([blk[2], blk[3]]);
                let sl = &blk[4..8];
                let qs = &blk[8..136];
                for sb in 0..8 {
                    let ls_lo = if (sb & 1) == 0 { sl[sb / 2] & 0x0F } else { sl[sb / 2] >> 4 };
                    let ls_hi = ((sh >> (2 * sb)) & 0x03) as u8;
                    let ls = (ls_lo | (ls_hi << 4)) as i32 - 32; // verified: dl = d * (ls - 32)
                    let dl = d * (ls as f32);
                    let o = &mut out[b * 256 + sb * 32..b * 256 + (sb + 1) * 32];
                    let q = &qs[sb * 16..(sb + 1) * 16];
                    for j in 0..16 {
                        o[j] = dl * KVALUES_IQ4NL[(q[j] & 0x0F) as usize];
                        o[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize];
                    }
                }
            }
            Ok(nb)
        }
        GGML_Q4_K => {
            let nb = ncols / 256;
            for b in 0..nb {
                let blk = &raw[b * 144..(b + 1) * 144];
                let d = read_f16_checked(&blk[0..2])?;
                let dmin = read_f16_checked(&blk[2..4])?;
                let scb = &blk[4..16];
                let qs = &blk[16..144];
                let mut sc = [0u8; 8];
                let mut mn = [0u8; 8];
                for i in 0..4 {
                    sc[i] = scb[i] & 0x3F;
                    mn[i] = scb[i + 4] & 0x3F;
                    sc[i + 4] = (scb[i + 8] & 0x0F) | ((scb[i] >> 2) & 0x30);
                    mn[i + 4] = (scb[i + 8] >> 4) | ((scb[i + 4] >> 2) & 0x30);
                }
                for g in 0..4 {
                    let dl0 = d * f32::from(sc[2 * g]);
                    let ml0 = dmin * f32::from(mn[2 * g]);
                    let dl1 = d * f32::from(sc[2 * g + 1]);
                    let ml1 = dmin * f32::from(mn[2 * g + 1]);
                    let q = &qs[g * 32..(g + 1) * 32];
                    let base = b * 256 + g * 64;
                    for j in 0..32 {
                        out[base + j] = dl0 * f32::from(q[j] & 0x0F) - ml0;
                        out[base + 32 + j] = dl1 * f32::from(q[j] >> 4) - ml1;
                    }
                }
            }
            Ok(nb)
        }
        GGML_Q5_K => {
            let nb = ncols / 256;
            for b in 0..nb {
                let blk = &raw[b * 176..(b + 1) * 176];
                let d = read_f16_checked(&blk[0..2])?;
                let dmin = read_f16_checked(&blk[2..4])?;
                let scb = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut sc = [0u8; 8];
                let mut mn = [0u8; 8];
                for i in 0..4 {
                    sc[i] = scb[i] & 0x3F;
                    mn[i] = scb[i + 4] & 0x3F;
                    sc[i + 4] = (scb[i + 8] & 0x0F) | ((scb[i] >> 2) & 0x30);
                    mn[i + 4] = (scb[i + 8] >> 4) | ((scb[i + 4] >> 2) & 0x30);
                }
                for g in 0..4 {
                    let dl0 = d * f32::from(sc[2 * g]);
                    let ml0 = dmin * f32::from(mn[2 * g]);
                    let dl1 = d * f32::from(sc[2 * g + 1]);
                    let ml1 = dmin * f32::from(mn[2 * g + 1]);
                    let q = &qs[g * 32..(g + 1) * 32];
                    let base = b * 256 + g * 64;
                    let bit0 = 2 * g;
                    let bit1 = 2 * g + 1;
                    for j in 0..32 {
                        let q0 = (q[j] & 0x0F) | (((qh[j] >> bit0) & 1) << 4);
                        let q1 = (q[j] >> 4) | (((qh[j] >> bit1) & 1) << 4);
                        out[base + j] = dl0 * f32::from(q0) - ml0;
                        out[base + 32 + j] = dl1 * f32::from(q1) - ml1;
                    }
                }
            }
            Ok(nb)
        }
        GGML_Q6_K => {
            let nb = ncols / 256;
            for b in 0..nb {
                let blk = &raw[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = read_f16_checked(&blk[208..210])?;
                for half in 0..2 {
                    let qlh = &ql[half * 64..(half + 1) * 64];
                    let qhh = &qh[half * 32..(half + 1) * 32];
                    let sch = &sc[half * 8..(half + 1) * 8];
                    let base = b * 256 + half * 128;
                    for j in 0..32 {
                        let is = j / 16;
                        let q1 = ((qlh[j] & 0x0F) | ((qhh[j] & 0x03) << 4)) as i32 - 32;
                        let q2 = ((qlh[j + 32] & 0x0F) | (((qhh[j] >> 2) & 0x03) << 4)) as i32 - 32;
                        let q3 = ((qlh[j] >> 4) | (((qhh[j] >> 4) & 0x03) << 4)) as i32 - 32;
                        let q4 = ((qlh[j + 32] >> 4) | (((qhh[j] >> 6) & 0x03) << 4)) as i32 - 32;
                        out[base + j] = d * (sch[is] as i8) as f32 * (q1 as f32);
                        out[base + j + 32] = d * (sch[is + 2] as i8) as f32 * (q2 as f32);
                        out[base + j + 64] = d * (sch[is + 4] as i8) as f32 * (q3 as f32);
                        out[base + j + 96] = d * (sch[is + 6] as i8) as f32 * (q4 as f32);
                    }
                }
            }
            Ok(nb)
        }
        GGML_Q3_K => {
            let nb = ncols / 256;
            for b in 0..nb {
                let blk = &raw[b * 110..(b + 1) * 110];
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let scb = &blk[96..108];
                let d = read_f16_checked(&blk[108..110])?;
                let mut scales = [0i32; 16];
                for i in 0..8 {
                    let h0 = (scb[8 + (i & 3)] >> (2 * (i >> 2))) & 0x03;
                    scales[i] = ((scb[i] & 0x0F) | (h0 << 4)) as i32 - 32;
                    let h1 = (scb[8 + (i & 3)] >> (2 * ((i >> 2) + 2))) & 0x03;
                    scales[i + 8] = ((scb[i] >> 4) | (h1 << 4)) as i32 - 32;
                }
                for half in 0..2 {
                    let qsh = &qs[half * 32..(half + 1) * 32];
                    for sh in 0..4 {
                        let bit_idx = half * 4 + sh;
                        let sb_base = half * 8 + sh * 2;
                        for j in 0..32 {
                            let ql = ((qsh[j] >> (2 * sh)) & 0x03) as i32;
                            let hbit = ((hmask[j] >> bit_idx) & 1) as i32;
                            let q = ql - ((hbit ^ 1) << 2);
                            let dl = d * (scales[sb_base + j / 16] as f32);
                            out[b * 256 + bit_idx * 32 + j] = dl * (q as f32);
                        }
                    }
                }
            }
            Ok(nb)
        }
        GGML_IQ3_S => {
            let grid = iq3s_grid();
            let nb = ncols / 256;
            for b in 0..nb {
                let blk = &raw[b * 110..(b + 1) * 110];
                let d = read_f16_checked(&blk[0..2])?;
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scb = &blk[106..110];
                for sb in 0..8 {
                    let sc = if (sb & 1) == 0 { scb[sb / 2] & 0x0F } else { scb[sb / 2] >> 4 };
                    let db = d * (1.0 + 2.0 * f32::from(sc));
                    for q in 0..8 {
                        let qi = sb * 8 + q;
                        let idx = usize::from(qs[qi]) | (usize::from((qh[sb] >> q) & 1) << 8);
                        let g = grid[idx];
                        let sbyte = signs[sb * 4 + q / 2];
                        let sshift = (q & 1) * 4;
                        let base = b * 256 + sb * 32 + q * 4;
                        for k in 0..4 {
                            let sgn = if ((sbyte >> (sshift + k)) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                            out[base + k] = db * g[k] * sgn;
                        }
                    }
                }
            }
            Ok(nb)
        }
        GGML_IQ3_XXS => {
            let grid = iq3xxs_grid();
            let nb = ncols / 256;
            for b in 0..nb {
                let blk = &raw[b * 98..(b + 1) * 98];
                let d = read_f16_checked(&blk[0..2])?;
                let qs = &blk[2..66];
                let sc = &blk[66..98];
                for sb in 0..8 {
                    let u = u32::from_le_bytes(sc[sb * 4..(sb + 1) * 4].try_into().unwrap());
                    let db = d * (0.5 + ((u >> 28) & 0x0F) as f32) * 0.5;
                    for pair in 0..4 {
                        let sbyte = KSIGNS_IQ2XXS[((u >> (7 * pair)) & 0x7F) as usize];
                        let g0 = grid[usize::from(qs[sb * 8 + pair * 2])];
                        let g1 = grid[usize::from(qs[sb * 8 + pair * 2 + 1])];
                        let base = b * 256 + sb * 32 + pair * 8;
                        for k in 0..4 {
                            let s0 = if ((sbyte >> k) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                            let s1 = if ((sbyte >> (k + 4)) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                            out[base + k] = db * g0[k] * s0;
                            out[base + 4 + k] = db * g1[k] * s1;
                        }
                    }
                }
            }
            Ok(nb)
        }
        _ => Err(()),
    }
}

// ============================================================================
// 7. Tier-1 & Tier-2 Verification Modes
// ============================================================================
fn verify_tier1(bundle: &VcertBundle) -> (bool, usize, usize, f64, f64, Option<String>) {
    let mut valid_l = 0usize;
    let mut fail = 0usize;
    let mut sum_b = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut first_fail: Option<String> = None;

    // Deterministic ordered 1x-per-layer reduction (fixes B20!)
    for l in &bundle.layers {
        if check_layer_cert_v3(l) {
            valid_l += 1;
            sum_b += l.mse_before;
            sum_a += l.mse_after;
        } else {
            fail += 1;
            if first_fail.is_none() {
                first_fail = Some(format!("layer_{}", l.layer_id));
            }
        }
    }
    let mut valid_t = 0usize;
    for t in &bundle.tensors {
        if check_tensor_cert_i64(t) {
            valid_t += 1;
        } else {
            fail += 1;
            if first_fail.is_none() {
                first_fail = Some(format!("tensor_{}", t.name));
            }
        }
    }
    let ok = unsafe {
        check_global_summary_c(
            bundle.layers.len() as i64,
            bundle.tensors.len() as i64,
            fail as i64,
            f64_to_why3_bits(sum_b),
            f64_to_why3_bits(sum_a),
        ) == 1
    };
    if !ok && first_fail.is_none() {
        first_fail = Some(if bundle.layers.is_empty() || bundle.tensors.is_empty() {
            "empty_noop_witness".into()
        } else {
            "global_mse_regression".into()
        });
    }
    (ok, valid_l + valid_t, fail, sum_b, sum_a, first_fail)
}

fn check_bijection(perm: &[u32], expected_len: usize) -> bool {
    if perm.is_empty() {
        return true;
    }
    if perm.len() != expected_len {
        return false;
    }
    let mut seen = vec![false; expected_len];
    for &p in perm {
        let idx = p as usize;
        if idx >= expected_len || seen[idx] {
            return false;
        }
        seen[idx] = true;
    }
    true
}

fn verify_couplings(bundle: &VcertBundle) -> Result<(), String> {
    let ts = &bundle.tensors;
    for (ci, c) in bundle.couplings.iter().enumerate() {
        for &idx in &c.tensor_indices {
            if (idx as usize) >= ts.len() {
                return Err(format!("coupling {ci}: out-of-range tensor index {idx}"));
            }
        }
        match c.kind {
            0 => {
                // NormLinear: [norm, w1, ...] -> k_row(norm)[j] == -k_col(w)[j]
                if c.tensor_indices.len() < 2 {
                    return Err(format!("coupling {ci}: NormLinear needs >=2 tensors"));
                }
                let norm = &ts[c.tensor_indices[0] as usize];
                for &wi in &c.tensor_indices[1..] {
                    let w = &ts[wi as usize];
                    if norm.k_row.len() != w.k_col.len() {
                        return Err(format!("coupling {ci}: NormLinear k len mismatch {} vs {}", norm.name, w.name));
                    }
                    for j in 0..norm.k_row.len() {
                        if i32::from(norm.k_row[j]) != -i32::from(w.k_col[j]) {
                            return Err(format!("coupling {ci}: NormLinear conservation violated at {j}"));
                        }
                    }
                }
            }
            1 => {
                // SwiGLU: [gate, up, down]
                if c.tensor_indices.len() != 3 {
                    return Err(format!("coupling {ci}: SwiGLU needs 3 tensors"));
                }
                let g = &ts[c.tensor_indices[0] as usize];
                let u = &ts[c.tensor_indices[1] as usize];
                let d = &ts[c.tensor_indices[2] as usize];
                if g.row_perm != u.row_perm || u.row_perm != d.col_perm {
                    return Err(format!("coupling {ci}: SwiGLU perm mismatch"));
                }
                if g.k_row.iter().any(|&k| k != 0) {
                    return Err(format!("coupling {ci}: SwiGLU gate has nonzero k_row"));
                }
                if u.k_row.len() != d.k_col.len() {
                    return Err(format!("coupling {ci}: SwiGLU k len mismatch"));
                }
                for j in 0..u.k_row.len() {
                    if i32::from(u.k_row[j]) != -i32::from(d.k_col[j]) {
                        return Err(format!("coupling {ci}: SwiGLU conservation violated at {j}"));
                    }
                }
            }
            2 => {
                // ShortConv: [in_proj, conv, out_proj]
                if c.tensor_indices.len() != 3 {
                    return Err(format!("coupling {ci}: ShortConv needs 3 tensors"));
                }
                let inp = &ts[c.tensor_indices[0] as usize];
                let conv = &ts[c.tensor_indices[1] as usize];
                let outp = &ts[c.tensor_indices[2] as usize];
                if conv.row_perm != outp.col_perm {
                    return Err(format!("coupling {ci}: ShortConv conv/out perm mismatch"));
                }
                if !outp.col_perm.is_empty() {
                    let ch = outp.col_perm.len();
                    if inp.row_perm.len() != 3 * ch {
                        return Err(format!("coupling {ci}: ShortConv in_proj perm len != 3*C"));
                    }
                    for chunk in 0..3 {
                        for j in 0..ch {
                            if inp.row_perm[chunk * ch + j] != (chunk * ch) as u32 + outp.col_perm[j] {
                                return Err(format!("coupling {ci}: ShortConv 3-chunk perm mismatch"));
                            }
                        }
                    }
                }
                if conv.k_row.len() != outp.k_col.len() {
                    return Err(format!("coupling {ci}: ShortConv k len mismatch"));
                }
                for j in 0..conv.k_row.len() {
                    if i32::from(conv.k_row[j]) != -i32::from(outp.k_col[j]) {
                        return Err(format!("coupling {ci}: ShortConv conservation violated at {j}"));
                    }
                }
            }
            3 => {
                // AttnVO_GQA: [v, o]
                if c.tensor_indices.len() != 2 {
                    return Err(format!("coupling {ci}: AttnVO_GQA needs 2 tensors"));
                }
                let v = &ts[c.tensor_indices[0] as usize];
                let o = &ts[c.tensor_indices[1] as usize];
                let nq = c.n_q as usize;
                let nkv = c.n_kv as usize;
                let hd = c.head_dim as usize;
                if nkv == 0 || nq % nkv != 0 || v.k_row.len() != nkv * hd || o.k_col.len() != nq * hd {
                    return Err(format!("coupling {ci}: AttnVO_GQA dim mismatch"));
                }
                let grp = nq / nkv;
                for hkv in 0..nkv {
                    for g in 0..grp {
                        for d in 0..hd {
                            let v_k = i32::from(v.k_row[hkv * hd + d]);
                            let o_k = i32::from(o.k_col[(hkv * grp + g) * hd + d]);
                            if o_k != -v_k {
                                return Err(format!("coupling {ci}: AttnVO_GQA conservation violated"));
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

fn verify_one_modified_tensor(
    src: &[u8],
    dst: &[u8],
    dt: u32,
    tw: &TensorWitness,
) -> Result<u64, String> {
    if !check_bijection(&tw.row_perm, tw.rows) {
        return Err(format!("{}: row_perm is not a bijection", tw.name));
    }
    if !check_bijection(&tw.col_perm, tw.cols) {
        return Err(format!("{}: col_perm is not a bijection", tw.name));
    }
    if !tw.k_row.is_empty() && tw.k_row.len() != tw.rows {
        return Err(format!("{}: k_row len mismatch", tw.name));
    }
    if !tw.k_col.is_empty() && tw.k_col.len() != tw.cols {
        return Err(format!("{}: k_col len mismatch", tw.name));
    }

    let rows = tw.rows.max(1);
    let cols = tw.cols.max(1);
    if tw.transform_kind == 0 {
        if src != dst { return Err(format!("{}: identity tensor bytes differ", tw.name)); }
        return Ok((rows * cols) as u64);
    }

    if tw.transform_kind == 2 {
        // GemmaOffsetNorm on F32 1D vector: dst[j] ~= ((src[j] + 1.0) * 2^k[j] - 1.0)
        if dt != GGML_F32 || src.len() != rows * 4 || dst.len() != rows * 4 {
            return Err(format!("{}: GemmaOffsetNorm requires F32 1D", tw.name));
        }
        for r in 0..rows {
            let sr = if tw.row_perm.is_empty() { r } else { tw.row_perm[r] as usize };
            let v0 = f32::from_le_bytes(src[4 * sr..4 * sr + 4].try_into().unwrap());
            let v1 = f32::from_le_bytes(dst[4 * r..4 * r + 4].try_into().unwrap());
            if !v0.is_finite() || !v1.is_finite() {
                return Err(format!("{}: non-finite in GemmaOffsetNorm", tw.name));
            }
            let k = if tw.k_row.is_empty() { 0 } else { i32::from(tw.k_row[r]) };
            let exp = ((f64::from(v0) + 1.0) * 2.0_f64.powi(k) - 1.0) as f32;
            let ulp = (v1.to_bits() as i64 - exp.to_bits() as i64).abs();
            if ulp > 2 && (v1 - exp).abs() > 1e-6 {
                return Err(format!("{}: GemmaOffsetNorm mismatch at {r}: got {v1}, expected {exp}", tw.name));
            }
        }
        return Ok(rows as u64);
    }

    // TransformKind 1 = Po2Perm (bit-exact BF16 / F16 / F32, Why3-verified packed bitwise fast path)
    let elem_sz = match dt {
        GGML_BF16 | GGML_F16 => 2usize,
        GGML_F32 => 4usize,
        _ => return Err(format!("{}: unsupported dtype {dt} for Po2Perm", tw.name)),
    };
    if src.len() != rows * cols * elem_sz || dst.len() != rows * cols * elem_sz {
        return Err(format!("{}: byte length mismatch vs ({rows}x{cols}*{elem_sz})", tw.name));
    }

    let contiguous_cols = tw.col_perm.is_empty() && tw.k_col.is_empty();
    let row_bytes = cols * elem_sz;

    match dt {
        GGML_BF16 => {
            for r in 0..rows {
                let sr = if tw.row_perm.is_empty() { r } else { tw.row_perm[r] as usize };
                let kr = if tw.k_row.is_empty() { 0i64 } else { i64::from(tw.k_row[r]) };
                let srow = &src[sr * row_bytes..(sr + 1) * row_bytes];
                let drow = &dst[r * row_bytes..(r + 1) * row_bytes];
                if contiguous_cols {
                    if kr == 0 {
                        for (c, (sb, db)) in srow.chunks_exact(2).zip(drow.chunks_exact(2)).enumerate() {
                            if !fast_zero_shift_u16_exact::<0x0080, 0x7F80>(
                                u16::from_le_bytes([sb[0], sb[1]]),
                                u16::from_le_bytes([db[0], db[1]]),
                            ) {
                                return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k=0", tw.name));
                            }
                        }
                    } else {
                        for (c, (sb, db)) in srow.chunks_exact(2).zip(drow.chunks_exact(2)).enumerate() {
                            if !fast_packed_u16_exact::<0x0080, 0x7F80, 254, 7>(
                                u16::from_le_bytes([sb[0], sb[1]]),
                                u16::from_le_bytes([db[0], db[1]]),
                                kr,
                            ) {
                                return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k={kr}", tw.name));
                            }
                        }
                    }
                } else {
                    for c in 0..cols {
                        let sc = if tw.col_perm.is_empty() { c } else { tw.col_perm[c] as usize };
                        let kc = if tw.k_col.is_empty() { 0i64 } else { i64::from(tw.k_col[c]) };
                        let net_k = kr + kc;
                        let b0 = u16::from_le_bytes([srow[sc * 2], srow[sc * 2 + 1]]);
                        let b1 = u16::from_le_bytes([drow[c * 2], drow[c * 2 + 1]]);
                        if !fast_packed_u16_exact::<0x0080, 0x7F80, 254, 7>(b0, b1, net_k) {
                            return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k={net_k}", tw.name));
                        }
                    }
                }
            }
        }
        GGML_F16 => {
            for r in 0..rows {
                let sr = if tw.row_perm.is_empty() { r } else { tw.row_perm[r] as usize };
                let kr = if tw.k_row.is_empty() { 0i64 } else { i64::from(tw.k_row[r]) };
                let srow = &src[sr * row_bytes..(sr + 1) * row_bytes];
                let drow = &dst[r * row_bytes..(r + 1) * row_bytes];
                if contiguous_cols {
                    if kr == 0 {
                        for (c, (sb, db)) in srow.chunks_exact(2).zip(drow.chunks_exact(2)).enumerate() {
                            if !fast_zero_shift_u16_exact::<0x0400, 0x7C00>(
                                u16::from_le_bytes([sb[0], sb[1]]),
                                u16::from_le_bytes([db[0], db[1]]),
                            ) {
                                return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k=0", tw.name));
                            }
                        }
                    } else {
                        for (c, (sb, db)) in srow.chunks_exact(2).zip(drow.chunks_exact(2)).enumerate() {
                            if !fast_packed_u16_exact::<0x0400, 0x7C00, 30, 10>(
                                u16::from_le_bytes([sb[0], sb[1]]),
                                u16::from_le_bytes([db[0], db[1]]),
                                kr,
                            ) {
                                return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k={kr}", tw.name));
                            }
                        }
                    }
                } else {
                    for c in 0..cols {
                        let sc = if tw.col_perm.is_empty() { c } else { tw.col_perm[c] as usize };
                        let kc = if tw.k_col.is_empty() { 0i64 } else { i64::from(tw.k_col[c]) };
                        let net_k = kr + kc;
                        let b0 = u16::from_le_bytes([srow[sc * 2], srow[sc * 2 + 1]]);
                        let b1 = u16::from_le_bytes([drow[c * 2], drow[c * 2 + 1]]);
                        if !fast_packed_u16_exact::<0x0400, 0x7C00, 30, 10>(b0, b1, net_k) {
                            return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k={net_k}", tw.name));
                        }
                    }
                }
            }
        }
        GGML_F32 => {
            for r in 0..rows {
                let sr = if tw.row_perm.is_empty() { r } else { tw.row_perm[r] as usize };
                let kr = if tw.k_row.is_empty() { 0i64 } else { i64::from(tw.k_row[r]) };
                let srow = &src[sr * row_bytes..(sr + 1) * row_bytes];
                let drow = &dst[r * row_bytes..(r + 1) * row_bytes];
                if contiguous_cols {
                    if kr == 0 {
                        for (c, (sb, db)) in srow.chunks_exact(4).zip(drow.chunks_exact(4)).enumerate() {
                            if !fast_zero_shift_u32_exact(
                                u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]),
                                u32::from_le_bytes([db[0], db[1], db[2], db[3]]),
                            ) {
                                return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k=0", tw.name));
                            }
                        }
                    } else {
                        for (c, (sb, db)) in srow.chunks_exact(4).zip(drow.chunks_exact(4)).enumerate() {
                            if !fast_packed_u32_exact(
                                u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]),
                                u32::from_le_bytes([db[0], db[1], db[2], db[3]]),
                                kr,
                            ) {
                                return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k={kr}", tw.name));
                            }
                        }
                    }
                } else {
                    for c in 0..cols {
                        let sc = if tw.col_perm.is_empty() { c } else { tw.col_perm[c] as usize };
                        let kc = if tw.k_col.is_empty() { 0i64 } else { i64::from(tw.k_col[c]) };
                        let net_k = kr + kc;
                        let b0 = u32::from_le_bytes([srow[sc * 4], srow[sc * 4 + 1], srow[sc * 4 + 2], srow[sc * 4 + 3]]);
                        let b1 = u32::from_le_bytes([drow[c * 4], drow[c * 4 + 1], drow[c * 4 + 2], drow[c * 4 + 3]]);
                        if !fast_packed_u32_exact(b0, b1, net_k) {
                            return Err(format!("{}: bit-exact mismatch at ({r},{c}) net_k={net_k}", tw.name));
                        }
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok((rows * cols) as u64)
}

fn run_disk_exact(src_p: &Path, dst_p: &Path, wit_p: &Path, n_threads: usize) -> i32 {
    let t0 = Instant::now();
    let bundle = match load_witness(wit_p) {
        Ok(b) => b,
        Err(e) => {
            println!("{{\"global_ok\":false,\"error\":\"{}\"}}", e.replace('"', "'"));
            return 1;
        }
    };
    let (t1_ok, t1_valid, t1_fail, sum_b, sum_a, t1_err) = verify_tier1(&bundle);
    if !t1_ok {
        println!(
            "{{\"mode\":\"disk-exact\",\"global_ok\":false,\"tier1_ok\":false,\"valid\":{},\"failed\":{},\"error\":\"{}\"}}",
            t1_valid, t1_fail, t1_err.unwrap_or_default().replace('"', "'")
        );
        return 1;
    }
    if let Err(e) = verify_couplings(&bundle) {
        println!("{{\"mode\":\"disk-exact\",\"global_ok\":false,\"error\":\"{}\"}}", e.replace('"', "'"));
        return 1;
    }
    let src_m = match parse_container(src_p) {
        Ok(m) => m,
        Err(e) => { println!("{{\"global_ok\":false,\"error\":\"src: {}\"}}", e.replace('"', "'")); return 1; }
    };
    let dst_m = match parse_container(dst_p) {
        Ok(m) => m,
        Err(e) => { println!("{{\"global_ok\":false,\"error\":\"dst: {}\"}}", e.replace('"', "'")); return 1; }
    };
    if src_m.meta_hash != dst_m.meta_hash {
        println!("{{\"mode\":\"disk-exact\",\"global_ok\":false,\"error\":\"metadata_mismatch\"}}");
        return 1;
    }
    if src_m.tensors.len() != dst_m.tensors.len() {
        println!("{{\"mode\":\"disk-exact\",\"global_ok\":false,\"error\":\"tensor_count_mismatch\"}}");
        return 1;
    }
    for (name, st) in &src_m.tensors {
        let Some(dt) = dst_m.tensors.get(name) else {
            println!("{{\"mode\":\"disk-exact\",\"global_ok\":false,\"error\":\"missing_tensor:{}\"}}", name);
            return 1;
        };
        if st.shape != dt.shape || st.dtype_code != dt.dtype_code || st.nbytes != dt.nbytes {
            println!("{{\"mode\":\"disk-exact\",\"global_ok\":false,\"error\":\"shape_or_dtype_mismatch:{}\"}}", name);
            return 1;
        }
    }

    let wit_map: HashMap<&str, &TensorWitness> = bundle.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let names: Vec<&String> = src_m.tensors.keys().collect();
    let chunk_sz = (names.len() + n_threads - 1) / n_threads.max(1);

    let results: Vec<Result<(u64, usize, usize, Vec<(String, [u8; 32], [u8; 32])>), String>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in names.chunks(chunk_sz.max(1)) {
            let src_ref = &src_m;
            let dst_ref = &dst_m;
            let wm_ref = &wit_map;
            handles.push(s.spawn(move || {
                let mut elems = 0u64;
                let mut mod_cnt = 0usize;
                let mut unt_cnt = 0usize;
                let mut hashes = Vec::with_capacity(chunk.len());
                for name in chunk {
                    let st = &src_ref.tensors[*name];
                    let dt = &dst_ref.tensors[*name];
                    let sb = src_ref.slice(st);
                    let db = dst_ref.slice(dt);
                    let sh = Sha256::digest(sb);
                    let dh = Sha256::digest(db);
                    if let Some(tw) = wm_ref.get(name.as_str()) {
                        if tw.tensor_sha256 != [0; 32] && tw.tensor_sha256 != dh {
                            return Err(format!("{name}: tensor_sha256 mismatch"));
                        }
                        elems += verify_one_modified_tensor(sb, db, st.dtype_code, tw)?;
                        mod_cnt += 1;
                    } else {
                        if sb != db {
                            return Err(format!("{name}: untouched tensor modified on disk!"));
                        }
                        unt_cnt += 1;
                    }
                    hashes.push(((*name).clone(), sh, dh));
                }
                Ok((elems, mod_cnt, unt_cnt, hashes))
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total_elems = 0u64;
    let mut mod_total = 0usize;
    let mut unt_total = 0usize;
    let mut all_hashes: Vec<(String, [u8; 32], [u8; 32])> = Vec::with_capacity(names.len());
    for r in results {
        match r {
            Ok((e, m, u, h)) => {
                total_elems += e;
                mod_total += m;
                unt_total += u;
                all_hashes.extend(h);
            }
            Err(e) => {
                println!("{{\"mode\":\"disk-exact\",\"global_ok\":false,\"error\":\"{}\"}}", e.replace('"', "'"));
                return 1;
            }
        }
    }
    all_hashes.sort_by(|a, b| a.0.cmp(&b.0));
    let mut sm = Sha256::new();
    let mut dm = Sha256::new();
    for (name, sh, dh) in &all_hashes {
        sm.update(name.as_bytes()); sm.update(sh);
        dm.update(name.as_bytes()); dm.update(dh);
    }
    let src_merkle = sm.finalize();
    let dst_merkle = dm.finalize();
    let merkle_ok = (bundle.src_merkle_sha256 == [0; 32] || bundle.src_merkle_sha256 == src_merkle)
        && (bundle.dst_merkle_sha256 == [0; 32] || bundle.dst_merkle_sha256 == dst_merkle);
    let global_ok = merkle_ok && mod_total > 0;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{{\"mode\":\"disk-exact\",\"global_ok\":{},\"tier1_valid\":{},\"couplings_verified\":{},\"modified_tensors\":{},\"untouched_tensors\":{},\"elements_verified\":{},\"mse_before\":{:.6},\"mse_after\":{:.6},\"src_merkle_sha256\":\"{}\",\"dst_merkle_sha256\":\"{}\",\"verify_ms\":{:.2}}}",
        global_ok, t1_valid, bundle.couplings.len(), mod_total, unt_total, total_elems,
        sum_b, sum_a, hex_encode(&src_merkle), hex_encode(&dst_merkle), ms
    );
    if global_ok { 0 } else { 1 }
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
    let content = std::str::from_utf8(&bytes).map_err(|_| "spec not valid utf8")?;
    let mut rules = HashMap::new();
    for line in content.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') { continue; }
        let Some((pat, qname)) = l.split_once('=') else {
            return Err(format!("malformed spec line: '{l}'"));
        };
        let Some(code) = ggml_name_to_code(qname.trim()) else {
            return Err(format!("unknown ggml type in spec: '{qname}'"));
        };
        // Unescape exact anchored ^name$ pattern emitted by MCKP
        let clean = pat.trim().trim_start_matches('^').trim_end_matches('$').replace("\\.", ".");
        rules.insert(clean, code);
    }
    Ok(rules)
}

fn load_imatrix_gguf(path: &Path) -> Result<HashMap<String, Vec<f32>>, String> {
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
            let cnt = if let Some(ct) = m.tensors.get(&format!("{base}.counts")) {
                let cr = m.slice(ct);
                if cr.len() >= 4 {
                    let c0 = f32::from_le_bytes(cr[0..4].try_into().unwrap());
                    if c0.is_finite() && c0 > 1.0 { c0 } else { 1.0 }
                } else { 1.0 }
            } else { 1.0 };
            for v in &mut vals { *v = (*v / cnt).max(1e-12); }
            out.insert(base.to_string(), vals);
        }
    }
    Ok(out)
}

fn run_disk_quant(
    src_p: &Path,
    dst_p: &Path,
    spec_p: &Path,
    imat_p: Option<&Path>,
    n_threads: usize,
) -> i32 {
    let t0 = Instant::now();
    let rules = match parse_quant_spec(spec_p) {
        Ok(r) => r,
        Err(e) => { println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"{}\"}}", e.replace('"', "'")); return 1; }
    };
    if rules.is_empty() {
        println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"checked\":0,\"error\":\"empty_spec\"}}");
        return 1;
    }
    let src_m = match parse_container(src_p) {
        Ok(m) => m,
        Err(e) => { println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"src: {}\"}}", e.replace('"', "'")); return 1; }
    };
    let dst_m = match parse_container(dst_p) {
        Ok(m) => m,
        Err(e) => { println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"dst: {}\"}}", e.replace('"', "'")); return 1; }
    };
    let imap = match imat_p {
        Some(p) => match load_imatrix_gguf(p) {
            Ok(im) => im,
            Err(e) => { println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"imatrix: {}\"}}", e.replace('"', "'")); return 1; }
        },
        None => HashMap::new(),
    };

    if src_m.tensors.len() != dst_m.tensors.len() {
        println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"tensor_count_mismatch\"}}");
        return 1;
    }
    let mut quant_names = Vec::new();
    let mut checked = 0usize;
    let mut mismatches = Vec::new();
    for (name, st) in &src_m.tensors {
        let Some(dt) = dst_m.tensors.get(name) else {
            println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"missing_tensor:{name}\"}}");
            return 1;
        };
        if st.shape != dt.shape {
            println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"shape_mismatch:{name}\"}}");
            return 1;
        }
        let is_quant = !matches!(dt.dtype_code, GGML_F32 | GGML_F16 | GGML_BF16);
        if is_quant {
            quant_names.push(name.clone());
        }
        // Match exact rule OR substring fallback only for explicit unanchored pattern (still exact checked!)
        if let Some(&exp_code) = rules.get(name) {
            checked += 1;
            if dt.dtype_code != exp_code {
                mismatches.push(format!("{name}: expected {}, got {}", ggml_code_to_name(exp_code), ggml_code_to_name(dt.dtype_code)));
            }
        } else if is_quant {
            // Check suffix match ONLY if rule explicitly targets suffix (e.g., attn_gate.weight)
            if let Some((_k, &exp_code)) = rules.iter().find(|(k, _)| !k.starts_with("blk.") && name.ends_with(k.as_str())) {
                checked += 1;
                if dt.dtype_code != exp_code {
                    mismatches.push(format!("{name}: expected {}, got {}", ggml_code_to_name(exp_code), ggml_code_to_name(dt.dtype_code)));
                }
            }
        }
    }

    let total_quant = quant_names.len();
    if total_quant == 0 || checked != total_quant || !mismatches.is_empty() {
        println!(
            "{{\"mode\":\"disk-quant\",\"global_ok\":false,\"checked\":{},\"total_quant\":{},\"mismatches\":{},\"first_mismatch\":\"{}\"}}",
            checked, total_quant, mismatches.len(), mismatches.first().cloned().unwrap_or_else(|| "checked_ne_total_quant".into()).replace('"', "'")
        );
        return 1;
    }

    let all_names: Vec<String> = dst_m.tensors.keys().cloned().collect();
    // V11 Zero-Crate Work-Stealing + Row-Chunking for Large Tensors (e.g. 128K-row token_embd!):
    // Splits tensors with nrows > 1024 across threads while hashing each tensor's full `db` once
    // (100% bitwise-identical Merkle SHA-256, ~5x faster wall-clock!).
    let mut jobs: Vec<(usize, usize, usize, bool)> = Vec::new();
    for (ti, name) in all_names.iter().enumerate() {
        let dt = &dst_m.tensors[name];
        let ncols = *dt.shape.last().unwrap_or(&1);
        let nrows: usize = dt.shape.iter().product::<usize>() / ncols.max(1);
        let r_chunk = 1024usize;
        if nrows == 0 {
            jobs.push((ti, 0, 0, true));
        } else {
            let mut r0 = 0usize;
            while r0 < nrows {
                let r1 = (r0 + r_chunk).min(nrows);
                jobs.push((ti, r0, r1, r0 == 0));
                r0 = r1;
            }
        }
    }
    let next_job = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<Result<(u64, u64, f64, f64, f64, Vec<(String, [u8; 32])>), String>> = thread::scope(|s| {
        let mut handles = Vec::new();
        let workers = n_threads.max(1).min(jobs.len().max(1));
        for _ in 0..workers {
            let src_ref = &src_m;
            let dst_ref = &dst_m;
            let imap_ref = &imap;
            let names_ref = &all_names;
            let jobs_ref = &jobs;
            let counter_ref = &next_job;
            handles.push(s.spawn(move || {
                let mut blocks_ok = 0u64;
                let mut mse_sum = 0.0f64;
                let mut wmse_sum = 0.0f64;
                let mut max_abs = 0.0f64;
                let mut hashes = Vec::new();
                let mut row_src = Vec::<f32>::new();
                let mut row_dst = Vec::<f32>::new();

                loop {
                    let j_idx = counter_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if j_idx >= jobs_ref.len() {
                        break;
                    }
                    let (ti, r_start, r_end, do_hash) = jobs_ref[j_idx];
                    let name = &names_ref[ti];
                    let st = &src_ref.tensors[name];
                    let dt = &dst_ref.tensors[name];
                    let sb = src_ref.slice(st);
                    let db = dst_ref.slice(dt);
                    if do_hash {
                        hashes.push((name.clone(), Sha256::digest(db)));
                    }

                    let ncols = *dt.shape.last().unwrap_or(&1);
                    let (s_bs, s_ts) = ggml_block_info(st.dtype_code).map_err(|e| format!("{name}: {e}"))?;
                    let (d_bs, d_ts) = ggml_block_info(dt.dtype_code).map_err(|e| format!("{name}: {e}"))?;
                    let s_row_bytes = (ncols / s_bs) * s_ts;
                    let d_row_bytes = (ncols / d_bs) * d_ts;
                    row_src.resize(ncols, 0.0);
                    row_dst.resize(ncols, 0.0);
                    let imp = imap_ref.get(name);

                    for r in r_start..r_end {
                        let sr = &sb[r * s_row_bytes..(r + 1) * s_row_bytes];
                        let dr = &db[r * d_row_bytes..(r + 1) * d_row_bytes];
                        if dequant_row_checked(sr, ncols, st.dtype_code, &mut row_src).is_err() {
                            return Err(format!("{name}: non-finite in src row {r}"));
                        }
                        match dequant_row_checked(dr, ncols, dt.dtype_code, &mut row_dst) {
                            Ok(nb) => blocks_ok += nb as u64,
                            Err(()) => {
                                return Err(format!("{name}: NaN/Inf scale in dst row {r}"));
                            }
                        }
                        let mut r_mse = 0.0f64;
                        let mut r_wmse = 0.0f64;
                        for j in 0..ncols {
                            let diff = f64::from(row_src[j]) - f64::from(row_dst[j]);
                            let ad = diff.abs();
                            if ad > max_abs { max_abs = ad; }
                            let d2 = diff * diff;
                            r_mse += d2;
                            if let Some(iv) = imp {
                                if j < iv.len() { r_wmse += d2 * f64::from(iv[j]); }
                            } else {
                                r_wmse += d2;
                            }
                        }
                        mse_sum += r_mse;
                        wmse_sum += r_wmse;
                    }
                }
                Ok((blocks_ok, 0u64, mse_sum, wmse_sum, max_abs, hashes))
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total_blocks = 0u64;
    let mut total_nan_inf = 0u64;
    let mut total_mse = 0.0f64;
    let mut total_wmse = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut all_hashes = Vec::with_capacity(all_names.len());
    for r in results {
        match r {
            Ok((b, ni, m, wm, ma, h)) => {
                total_blocks += b;
                total_nan_inf += ni;
                total_mse += m;
                total_wmse += wm;
                if ma > max_abs { max_abs = ma; }
                all_hashes.extend(h);
            }
            Err(e) => {
                println!("{{\"mode\":\"disk-quant\",\"global_ok\":false,\"error\":\"{}\"}}", e.replace('"', "'"));
                return 1;
            }
        }
    }
    all_hashes.sort_by(|a, b| a.0.cmp(&b.0));
    let mut dm = Sha256::new();
    for (n, h) in &all_hashes { dm.update(n.as_bytes()); dm.update(h); }
    let dst_merkle = dm.finalize();
    let global_ok = total_nan_inf == 0 && total_mse.is_finite() && total_wmse.is_finite() && max_abs.is_finite() && checked == total_quant && total_quant > 0;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{{\"mode\":\"disk-quant\",\"global_ok\":{},\"checked\":{},\"total_quant\":{},\"blocks_verified\":{},\"nan_inf_blocks\":{},\"total_mse\":{:.6e},\"total_w_mse\":{:.6e},\"max_abs_err\":{:.6e},\"dst_merkle_sha256\":\"{}\",\"verify_ms\":{:.2}}}",
        global_ok, checked, total_quant, total_blocks, total_nan_inf,
        total_mse, total_wmse, max_abs, hex_encode(&dst_merkle), ms
    );
    if global_ok { 0 } else { 1 }
}

fn run_witness_mode(path: &Path, n_threads: usize) -> i32 {
    let t_load = Instant::now();
    let bundle = match load_witness(path) {
        Ok(b) => b,
        Err(e) => {
            println!("{{\"total\":0,\"valid\":0,\"failed\":1,\"global_ok\":false,\"parse_error\":\"{}\"}}", e.replace('"', "'"));
            return 1;
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let t_ver = Instant::now();
    let (ok, valid, failed, sum_b, sum_a, first_fail) = verify_tier1(&bundle);
    let c_res = verify_couplings(&bundle);
    let global_ok = ok && c_res.is_ok();
    let total = bundle.layers.len() + bundle.tensors.len();
    let verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
    if let Some(ref ff) = first_fail {
        eprintln!("[verif_checker] First failure: {ff}");
    }
    if let Err(ref ce) = c_res {
        eprintln!("[verif_checker] Coupling error: {ce}");
    }
    println!(
        "{{\"mode\":\"witness\",\"vcert_mode\":{},\"layers\":{},\"tensors\":{},\"total\":{},\"valid\":{},\"failed\":{},\"global_ok\":{},\"sum_before\":{:.15e},\"sum_after\":{:.15e},\"threads\":{},\"load_ms\":{:.3},\"verify_ms\":{:.3},\"total_ms\":{:.3}}}",
        bundle.mode, bundle.layers.len(), bundle.tensors.len(), total, valid,
        failed + usize::from(c_res.is_err()), global_ok, sum_b, sum_a, n_threads,
        load_ms, verify_ms, load_ms + verify_ms
    );
    if global_ok { 0 } else { 1 }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:\n  verif_checker <witness.tsv|.vcert> [threads]\n  verif_checker --mode witness --witness <path> [--threads N]\n  verif_checker --mode disk-exact --src <p> --dst <p> --witness <p> [--threads N]\n  verif_checker --mode disk-quant --src <p> --dst <p> --spec <p> [--imatrix <p>] [--threads N]");
        std::process::exit(2);
    }

    let default_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    if !args[1].starts_with("--") {
        let threads = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(default_threads);
        std::process::exit(run_witness_mode(Path::new(&args[1]), threads));
    }

    let mut mode = String::new();
    let mut src: Option<PathBuf> = None;
    let mut dst: Option<PathBuf> = None;
    let mut witness: Option<PathBuf> = None;
    let mut spec: Option<PathBuf> = None;
    let mut imatrix: Option<PathBuf> = None;
    let mut threads = default_threads;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => { i += 1; mode = args.get(i).cloned().unwrap_or_default(); }
            "--src" => { i += 1; src = args.get(i).map(PathBuf::from); }
            "--dst" => { i += 1; dst = args.get(i).map(PathBuf::from); }
            "--witness" => { i += 1; witness = args.get(i).map(PathBuf::from); }
            "--spec" => { i += 1; spec = args.get(i).map(PathBuf::from); }
            "--imatrix" => { i += 1; imatrix = args.get(i).map(PathBuf::from); }
            "--threads" => { i += 1; threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default_threads); }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let code = match mode.as_str() {
        "witness" => match witness {
            Some(ref w) => run_witness_mode(w, threads),
            None => { eprintln!("--witness required"); 2 }
        },
        "disk-exact" => match (src, dst, witness) {
            (Some(ref s), Some(ref d), Some(ref w)) => run_disk_exact(s, d, w, threads),
            _ => { eprintln!("--src, --dst, --witness required"); 2 }
        },
        "disk-quant" => match (src, dst, spec) {
            (Some(ref s), Some(ref d), Some(ref sp)) => run_disk_quant(s, d, sp, imatrix.as_deref(), threads),
            _ => { eprintln!("--src, --dst, --spec required"); 2 }
        },
        _ => { eprintln!("Invalid --mode '{mode}'"); 2 }
    };
    std::process::exit(code);
}
