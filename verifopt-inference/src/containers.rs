//! Zero-Crate OS Mmap, FIPS 180-4 SHA-256, GGUF v2/v3 Reader & 256B Writer,
//! Safetensors (Single & Sharded) Reader & Writer, `.vopt` Reader & Writer,
//! 3DGS `.ply` Reader & Writer (Morton Z-order + Quaternion Canonicalizer),
//! and Exact Checked GGML Block Dequantizer (all 11 GGML formats).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

use verifopt_core::numerics::{bf16_to_f32, e8m0_to_f32_half, f16_to_f32, f32_to_bf16_rne, f32_to_f16_safe};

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
        fn MapViewOfFile(hmapping: *mut c_void, access: u32, off_hi: u32, off_lo: u32, bytes: usize) -> *const u8;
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
            let len = file.metadata().map_err(|e| format!("metadata {}: {e}", path.display()))?.len() as usize;
            if len == 0 {
                return Ok(Self { _file: file, mapping: ptr::null_mut(), ptr: ptr::null(), len: 0 });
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
            if self.len == 0 { &[] } else { unsafe { slice::from_raw_parts(self.ptr, self.len) } }
        }
    }

    impl Drop for MmapRo {
        fn drop(&mut self) {
            if !self.ptr.is_null() { unsafe { UnmapViewOfFile(self.ptr); } }
            if !self.mapping.is_null() { unsafe { CloseHandle(self.mapping); } }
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

pub use os_mmap::MmapRo;

// ============================================================================
// 2. Pure-Rust FIPS 180-4 SHA-256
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

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub fn new() -> Self {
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
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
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
            h = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        let delta = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.h[i] = self.h[i].wrapping_add(delta[i]);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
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

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        let zeros = [0u8; 64];
        if self.buf_len > 56 {
            let pad = 64 - self.buf_len;
            self.update(&zeros[..pad]);
        }
        let pad = 56 - self.buf_len;
        self.update(&zeros[..pad]);
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }

    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut s = Self::new();
        s.update(data);
        s.finalize()
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

// ============================================================================
// 3. Binary Reader & Minimal JSON Parser
// ============================================================================
pub struct BinReader<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl<'a> BinReader<'a> {
    pub fn new(data: &'a [u8]) -> Self { Self { data, pos: 0 } }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos.checked_add(n).map_or(true, |end| end > self.data.len()) {
            return Err(format!("unexpected EOF at {} (need {n})", self.pos));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    pub fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    pub fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    pub fn i32(&mut self) -> Result<i32, String> { Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    pub fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    pub fn f64_bits(&mut self) -> Result<f64, String> { Ok(f64::from_bits(self.u64()?)) }
    pub fn bytes32(&mut self) -> Result<[u8; 32], String> { Ok(self.take(32)?.try_into().unwrap()) }
}

#[derive(Debug)]
pub enum JsonVal {
    Obj(BTreeMap<String, JsonVal>),
    Arr(Vec<JsonVal>),
    Str(String),
    Num(i64),
    Other,
}

pub struct JsonParser<'a> {
    pub s: &'a [u8],
    pub i: usize,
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
    pub fn parse_val(&mut self) -> Result<JsonVal, String> {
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

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

// ============================================================================
// 4. Unified Container Model (GGUF v2/v3, Safetensors Single/Sharded, VOPT)
// ============================================================================
pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q4_0: u32 = 2;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q3_K: u32 = 11;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_Q5_K: u32 = 13;
pub const GGML_Q6_K: u32 = 14;
pub const GGML_IQ3_XXS: u32 = 18;
pub const GGML_IQ4_NL: u32 = 20;
pub const GGML_IQ3_S: u32 = 21;
pub const GGML_IQ4_XS: u32 = 23;
pub const GGML_BF16: u32 = 30;
pub const GGML_MXFP4: u32 = 39;

pub fn ggml_block_info(dtype_code: u32) -> Result<(usize, usize), String> {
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
        3 => Ok((32, 20)),
        6 => Ok((32, 22)),
        7 => Ok((32, 24)),
        10 => Ok((256, 84)),
        // Safetensors passthrough non-quantized dtypes (F64/I64/U64/I32/U32/I16/U16/I8/U8/BOOL/FP8)
        100 | 101 | 105 => Ok((1, 8)),
        102 | 106 => Ok((1, 4)),
        103 | 107 => Ok((1, 2)),
        104 | 108 | 109 | 110 | 111 => Ok((1, 1)),
        _ => Err(format!("unsupported ggml dtype code {dtype_code}")),
    }
}

pub fn ggml_name_to_code(name: &str) -> Option<u32> {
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

pub fn ggml_code_to_name(code: u32) -> &'static str {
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

#[derive(Clone, Debug)]
pub struct ContainerTensor {
    pub shape: Vec<usize>, // canonical row-major (outer -> inner)
    pub dtype_code: u32,
    pub shard_idx: usize,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Clone, Debug)]
pub struct GgufKvRaw {
    pub key: String,
    pub raw_type_and_value: Vec<u8>,
}

pub struct ContainerModel {
    pub format: String, // "gguf" | "safetensors" | "safetensors_sharded" | "vopt"
    pub shards: Vec<MmapRo>,
    pub tensors: BTreeMap<String, ContainerTensor>,
    pub tensor_order: Vec<String>,
    pub meta_hash: [u8; 32],
    pub gguf_kvs: Vec<GgufKvRaw>,
    pub meta_strings: BTreeMap<String, String>,
    pub meta_u64s: BTreeMap<String, u64>,
    pub alignment: usize,
}

impl ContainerModel {
    #[inline(always)]
    pub fn slice(&self, t: &ContainerTensor) -> &[u8] {
        &self.shards[t.shard_idx].as_slice()[t.offset..t.offset + t.nbytes]
    }

    pub fn tensor_to_f32(&self, t: &ContainerTensor) -> Result<Vec<f32>, String> {
        let raw = self.slice(t);
        let ncols = *t.shape.last().unwrap_or(&1);
        let nelems: usize = t.shape.iter().product();
        let nrows = nelems / ncols.max(1);
        let (bs, ts) = ggml_block_info(t.dtype_code)?;
        if ncols % bs != 0 {
            return Err(format!("ncols {ncols} not multiple of block_size {bs}"));
        }
        let row_bytes = (ncols / bs) * ts;
        let mut out = vec![0.0f32; nelems];
        for r in 0..nrows {
            dequant_row_checked(
                &raw[r * row_bytes..(r + 1) * row_bytes],
                ncols,
                t.dtype_code,
                &mut out[r * ncols..(r + 1) * ncols],
            )
            .map_err(|_| format!("non-finite scale or data in row {r}"))?;
        }
        Ok(out)
    }
}

fn skip_gguf_value(r: &mut BinReader<'_>, vtype: u32) -> Result<(Option<u64>, Option<String>), String> {
    match vtype {
        0 | 1 | 7 => Ok((Some(r.u8()? as u64), None)),
        2 | 3 => Ok((Some(r.u16()? as u64), None)),
        4 | 5 | 6 => Ok((Some(r.u32()? as u64), None)),
        10 | 11 | 12 => Ok((Some(r.u64()?), None)),
        8 => {
            let len = r.u64()? as usize;
            let bytes = r.take(len)?;
            let s = std::str::from_utf8(bytes).ok().map(|v| v.to_string());
            Ok((None, s))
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
            Ok((None, None))
        }
        _ => Err(format!("unknown GGUF kv value type {vtype}")),
    }
}

pub fn parse_gguf(path: &Path) -> Result<ContainerModel, String> {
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
    let mut kv_entries: BTreeMap<&str, &[u8]> = BTreeMap::new();
    let mut gguf_kvs = Vec::with_capacity(n_kv);
    let mut meta_strings = BTreeMap::new();
    let mut meta_u64s = BTreeMap::new();

    for _ in 0..n_kv {
        let klen = r.u64()? as usize;
        let key = std::str::from_utf8(r.take(klen)?).map_err(|_| "bad utf8 kv key")?;
        let val_start = r.pos;
        let vtype = r.u32()?;
        let (scalar, s_val) = skip_gguf_value(&mut r, vtype)?;
        let val_end = r.pos;
        let raw_tv = &data[val_start..val_end];
        if let Some(sv) = s_val {
            meta_strings.insert(key.to_owned(), sv);
        }
        if let Some(uv) = scalar {
            meta_u64s.insert(key.to_owned(), uv);
        }
        gguf_kvs.push(GgufKvRaw { key: key.to_owned(), raw_type_and_value: raw_tv.to_vec() });
        if key == "general.alignment" {
            if let Some(a) = scalar {
                if a > 0 { alignment = a as usize; }
            }
            continue;
        }
        if key.starts_with("verifopt.") || key == "general.file_type" || key == "general.quantization_version" {
            continue;
        }
        kv_entries.insert(key, raw_tv);
    }
    let mut mh = Sha256::new();
    for (k, v) in &kv_entries {
        mh.update(k.as_bytes());
        mh.update(&[0]);
        mh.update(v);
    }
    let meta_hash = mh.finalize();

    let mut raw_tensors = Vec::with_capacity(n_tensors);
    let mut tensor_order = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let nlen = r.u64()? as usize;
        let name = std::str::from_utf8(r.take(nlen)?).map_err(|_| "bad utf8 tensor name")?.to_string();
        let ndim = r.u32()? as usize;
        let mut gguf_dims = Vec::with_capacity(ndim);
        for _ in 0..ndim { gguf_dims.push(r.u64()? as usize); }
        gguf_dims.reverse();
        let dtype_code = r.u32()?;
        let rel_off = r.u64()? as usize;
        tensor_order.push(name.clone());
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
        tensors.insert(name, ContainerTensor { shape, dtype_code, shard_idx: 0, offset, nbytes });
    }

    Ok(ContainerModel {
        format: "gguf".into(),
        shards: vec![mmap],
        tensors,
        tensor_order,
        meta_hash,
        gguf_kvs,
        meta_strings,
        meta_u64s,
        alignment,
    })
}

/// Write a valid GGUF v3 file atomically (via `.tmp` + rename) with exact alignment (default 256B).
pub struct GgufTensorOut<'a> {
    pub name: String,
    pub shape: Vec<usize>, // canonical row-major (outer -> inner)
    pub dtype_code: u32,
    pub data: &'a [u8],
}

pub struct GgufTensorMeta {
    pub name: String,
    pub shape: Vec<usize>, // canonical row-major (outer -> inner)
    pub dtype_code: u32,
    pub nbytes: usize,
}

/// Streaming O(1)-RAM GGUF v3 writer: writes header + tensor table first from known byte sizes,
/// then streams each tensor payload directly to disk via `produce(index) -> Result<Vec<u8>, String>`!
pub fn write_gguf_v3_streaming<F>(
    dst_path: &Path,
    kvs: &[GgufKvRaw],
    metas: &[GgufTensorMeta],
    alignment: usize,
    mut produce: F,
) -> Result<(), String>
where
    F: FnMut(usize, &mut BufWriter<File>) -> Result<usize, String>,
{
    let align = alignment.max(32);
    let mut all_kvs: Vec<GgufKvRaw> = kvs
        .iter()
        .filter(|kv| kv.key != "general.alignment")
        .cloned()
        .collect();
    let mut align_tv = Vec::with_capacity(8);
    align_tv.extend_from_slice(&4u32.to_le_bytes());
    align_tv.extend_from_slice(&(align as u32).to_le_bytes());
    all_kvs.push(GgufKvRaw { key: "general.alignment".into(), raw_type_and_value: align_tv });

    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let tmp_path = dst_path.with_extension("gguf.tmp");
    let file = File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);

    let mut pos = 0usize;
    let write_all_cnt = |w: &mut BufWriter<File>, pos: &mut usize, b: &[u8]| -> Result<(), String> {
        w.write_all(b).map_err(|e| format!("write error: {e}"))?;
        *pos += b.len();
        Ok(())
    };

    write_all_cnt(&mut w, &mut pos, b"GGUF")?;
    write_all_cnt(&mut w, &mut pos, &3u32.to_le_bytes())?;
    write_all_cnt(&mut w, &mut pos, &(metas.len() as u64).to_le_bytes())?;
    write_all_cnt(&mut w, &mut pos, &(all_kvs.len() as u64).to_le_bytes())?;

    for kv in &all_kvs {
        let kb = kv.key.as_bytes();
        write_all_cnt(&mut w, &mut pos, &(kb.len() as u64).to_le_bytes())?;
        write_all_cnt(&mut w, &mut pos, kb)?;
        write_all_cnt(&mut w, &mut pos, &kv.raw_type_and_value)?;
    }

    let mut rel_offs = Vec::with_capacity(metas.len());
    let mut cur_rel = 0usize;
    for m in metas {
        let aligned = ((cur_rel + align - 1) / align) * align;
        rel_offs.push(aligned);
        cur_rel = aligned + m.nbytes;
    }

    for (m, &rel) in metas.iter().zip(rel_offs.iter()) {
        let nb = m.name.as_bytes();
        write_all_cnt(&mut w, &mut pos, &(nb.len() as u64).to_le_bytes())?;
        write_all_cnt(&mut w, &mut pos, nb)?;
        write_all_cnt(&mut w, &mut pos, &(m.shape.len() as u32).to_le_bytes())?;
        for &d in m.shape.iter().rev() {
            write_all_cnt(&mut w, &mut pos, &(d as u64).to_le_bytes())?;
        }
        write_all_cnt(&mut w, &mut pos, &m.dtype_code.to_le_bytes())?;
        write_all_cnt(&mut w, &mut pos, &(rel as u64).to_le_bytes())?;
    }

    let pad_hdr = (((pos + align - 1) / align) * align) - pos;
    let zeros = vec![0u8; align];
    if pad_hdr > 0 {
        write_all_cnt(&mut w, &mut pos, &zeros[..pad_hdr])?;
    }

    let mut written_rel = 0usize;
    for (idx, (m, &rel)) in metas.iter().zip(rel_offs.iter()).enumerate() {
        if rel > written_rel {
            let mut rem = rel - written_rel;
            while rem > 0 {
                let take = rem.min(zeros.len());
                write_all_cnt(&mut w, &mut pos, &zeros[..take])?;
                rem -= take;
            }
            written_rel = rel;
        }
        let n_written = produce(idx, &mut w)?;
        if n_written != m.nbytes {
            return Err(format!("streaming size mismatch on {}: wrote {n_written}, expected {}", m.name, m.nbytes));
        }
        pos += n_written;
        written_rel += n_written;
    }
    w.flush().map_err(|e| format!("flush error: {e}"))?;
    drop(w);
    fs::rename(&tmp_path, dst_path).map_err(|e| format!("rename to {}: {e}", dst_path.display()))?;
    Ok(())
}

pub fn write_gguf_v3(
    dst_path: &Path,
    kvs: &[GgufKvRaw],
    tensors: &[GgufTensorOut<'_>],
    alignment: usize,
) -> Result<(), String> {
    let metas: Vec<GgufTensorMeta> = tensors
        .iter()
        .map(|t| GgufTensorMeta {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype_code: t.dtype_code,
            nbytes: t.data.len(),
        })
        .collect();
    write_gguf_v3_streaming(dst_path, kvs, &metas, alignment, |idx, w| {
        w.write_all(tensors[idx].data).map_err(|e| format!("write error: {e}"))?;
        Ok(tensors[idx].data.len())
    })
}

pub fn make_gguf_kv_u32(key: &str, val: u32) -> GgufKvRaw {
    let mut b = Vec::with_capacity(8);
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&val.to_le_bytes());
    GgufKvRaw { key: key.into(), raw_type_and_value: b }
}

pub fn make_gguf_kv_str(key: &str, val: &str) -> GgufKvRaw {
    let vb = val.as_bytes();
    let mut b = Vec::with_capacity(12 + vb.len());
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&(vb.len() as u64).to_le_bytes());
    b.extend_from_slice(vb);
    GgufKvRaw { key: key.into(), raw_type_and_value: b }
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

pub fn code_to_st_dtype(code: u32) -> &'static str {
    match code {
        GGML_BF16 => "BF16",
        GGML_F16 => "F16",
        GGML_F32 => "F32",
        _ => "U8",
    }
}

fn parse_safetensors_shard(
    path: &Path,
    shard_idx: usize,
    tensors: &mut BTreeMap<String, ContainerTensor>,
    tensor_order: &mut Vec<String>,
    mh: &mut Sha256,
) -> Result<MmapRo, String> {
    let mmap = MmapRo::open(path)?;
    let data = mmap.as_slice();
    if data.len() < 8 { return Err(format!("truncated safetensors {}", path.display())); }
    let hlen = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    if 8 + hlen > data.len() {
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
        tensor_order.push(k.clone());
        tensors.insert(k, ContainerTensor { shape, dtype_code: st_dtype_to_code(dt), shard_idx, offset, nbytes });
    }
    Ok(mmap)
}

pub fn write_safetensors_single(
    dst_path: &Path,
    tensors: &[GgufTensorOut<'_>],
    metadata: &BTreeMap<String, String>,
) -> Result<(), String> {
    let mut header = String::from("{");
    let mut first = true;
    if !metadata.is_empty() {
        header.push_str("\"__metadata__\":{");
        for (mi, (k, v)) in metadata.iter().enumerate() {
            if mi > 0 { header.push(','); }
            header.push_str(&format!("\"{}\":\"{}\"", json_escape(k), json_escape(v)));
        }
        header.push('}');
        first = false;
    }
    let mut off = 0usize;
    for t in tensors {
        if !first { header.push(','); }
        first = false;
        let end = off + t.data.len();
        let sh_s: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            json_escape(&t.name),
            code_to_st_dtype(t.dtype_code),
            sh_s.join(","),
            off,
            end
        ));
        off = end;
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let tmp = dst_path.with_extension("safetensors.tmp");
    let file = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(&(header.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
    for t in tensors {
        w.write_all(t.data).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    fs::rename(&tmp, dst_path).map_err(|e| format!("rename {}: {e}", dst_path.display()))?;
    Ok(())
}

pub fn parse_vopt_container(path: &Path) -> Result<ContainerModel, String> {
    let mmap = MmapRo::open(path)?;
    let data = mmap.as_slice();
    if data.len() < 12 || &data[..8] != b"VOPTWF1\0" {
        return Err(format!("not a VOPT weight file: {}", path.display()));
    }
    let mut r = BinReader::new(data);
    r.take(8)?;
    let n_tensors = r.u32()? as usize;
    let mut tensors = BTreeMap::new();
    let mut tensor_order = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let nlen = r.u32()? as usize;
        let name = std::str::from_utf8(r.take(nlen)?).map_err(|_| "bad utf8")?.to_string();
        let ndim = r.u32()? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim { shape.push(r.u64()? as usize); }
        let dtype_code = r.u32()?;
        while r.pos % 8 != 0 { r.pos += 1; }
        let (bs, ts) = ggml_block_info(dtype_code)?;
        let nelems: usize = shape.iter().product();
        let nbytes = (nelems / bs) * ts;
        let offset = r.pos;
        r.take(nbytes)?;
        tensor_order.push(name.clone());
        tensors.insert(name, ContainerTensor { shape, dtype_code, shard_idx: 0, offset, nbytes });
    }
    Ok(ContainerModel {
        format: "vopt".into(),
        shards: vec![mmap],
        tensors,
        tensor_order,
        meta_hash: [0; 32],
        gguf_kvs: Vec::new(),
        meta_strings: BTreeMap::new(),
        meta_u64s: BTreeMap::new(),
        alignment: 8,
    })
}

pub fn parse_container(path: &Path) -> Result<ContainerModel, String> {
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
    if ext == "vopt" {
        return parse_vopt_container(path);
    }
    if ext == "safetensors" {
        let mut tensors = BTreeMap::new();
        let mut order = Vec::new();
        let mut mh = Sha256::new();
        let mmap = parse_safetensors_shard(path, 0, &mut tensors, &mut order, &mut mh)?;
        return Ok(ContainerModel {
            format: "safetensors".into(),
            shards: vec![mmap],
            tensors,
            tensor_order: order,
            meta_hash: mh.finalize(),
            gguf_kvs: Vec::new(),
            meta_strings: BTreeMap::new(),
            meta_u64s: BTreeMap::new(),
            alignment: 8,
        });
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
        let mut order = Vec::new();
        let mut mh = Sha256::new();
        for (idx, sname) in shard_names.iter().enumerate() {
            let mm = parse_safetensors_shard(&parent.join(sname), idx, &mut tensors, &mut order, &mut mh)?;
            shards.push(mm);
        }
        return Ok(ContainerModel {
            format: "safetensors_sharded".into(),
            shards,
            tensors,
            tensor_order: order,
            meta_hash: mh.finalize(),
            gguf_kvs: Vec::new(),
            meta_strings: BTreeMap::new(),
            meta_u64s: BTreeMap::new(),
            alignment: 8,
        });
    }
    Err(format!("unsupported container format: {}", path.display()))
}

pub fn encode_f32_to_dtype_bytes(vals: &[f32], dtype_code: u32) -> Result<Vec<u8>, String> {
    match dtype_code {
        GGML_F32 => {
            #[cfg(target_endian = "little")]
            {
                // SAFETY: f32 has no padding. The byte view covers exactly the
                // borrowed slice, requires alignment 1 and is copied immediately.
                let raw = unsafe {
                    std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals))
                };
                Ok(raw.to_vec())
            }
            #[cfg(target_endian = "big")]
            Ok(vals.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        GGML_BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals { out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes()); }
            Ok(out)
        }
        GGML_F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals { out.extend_from_slice(&f32_to_f16_safe(v).to_le_bytes()); }
            Ok(out)
        }
        _ => Err(format!("cannot encode dense f32 directly to dtype {dtype_code}")),
    }
}

// ============================================================================
// 5. Exact Checked GGML Block Dequantizer (All 11 Formats, Zero NaN/Inf)
// ============================================================================
#[inline(always)]
fn f16_is_finite(bits: u16) -> bool { ((bits >> 10) & 0x1F) != 0x1F }

#[inline(always)]
fn read_f16_checked(b: &[u8]) -> Result<f32, ()> {
    let bits = u16::from_le_bytes([b[0], b[1]]);
    if !f16_is_finite(bits) { return Err(()); }
    Ok(f16_to_f32(bits))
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

pub fn dequant_row_checked(raw: &[u8], ncols: usize, dtype_code: u32, out: &mut [f32]) -> Result<usize, ()> {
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
            for j in 0..ncols { out[j] = read_f16_checked(&raw[2 * j..2 * j + 2])?; }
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
                for j in 0..32 { o[j] = d * (blk[2 + j] as i8) as f32; }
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
                    let ls = (ls_lo | (ls_hi << 4)) as i32 - 32;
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
// 6. 3DGS PLY Parser/Writer + 63-bit Morton Z-Order + Quaternion Canonicalizer
// ============================================================================
#[inline(always)]
fn split_by_3_u21(x: u32) -> u64 {
    let mut v = (x as u64) & 0x1F_FFFF;
    v = (v | (v << 32)) & 0x001F_0000_0000_FFFF;
    v = (v | (v << 16)) & 0x001F_0000_FF00_00FF;
    v = (v | (v << 8)) & 0x100F_00F0_0F00_F00F;
    v = (v | (v << 4)) & 0x10C3_0C30_C30C_30C3;
    v = (v | (v << 2)) & 0x1249_2492_4924_9249;
    v
}

#[inline(always)]
pub fn morton3d_key(qx: u32, qy: u32, qz: u32) -> u64 {
    split_by_3_u21(qx) | (split_by_3_u21(qy) << 1) | (split_by_3_u21(qz) << 2)
}

pub struct Ply3dgs {
    pub prop_names: Vec<String>,
    pub n_gaussians: usize,
    /// Row-major `[n_gaussians * n_props]` f32 (standard binary_little_endian 3DGS PLY).
    pub data: Vec<f32>,
}

pub fn read_ply_3dgs_f32(path: &Path) -> Result<Ply3dgs, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let marker = b"end_header\n";
    let (hdr_end, body_start) = if let Some(pos) = bytes.windows(marker.len()).position(|w| w == marker) {
        (pos, pos + marker.len())
    } else {
        let marker_crlf = b"end_header\r\n";
        let pos = bytes.windows(marker_crlf.len()).position(|w| w == marker_crlf)
            .ok_or("PLY missing end_header")?;
        (pos, pos + marker_crlf.len())
    };
    let hdr = std::str::from_utf8(&bytes[..hdr_end]).map_err(|_| "bad PLY header utf8")?;
    let mut n_vertices = 0usize;
    let mut prop_names = Vec::new();
    let mut is_ascii = false;
    let mut in_vertex = false;
    for line in hdr.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() { continue; }
        match parts[0] {
            "format" if parts.len() >= 2 => { is_ascii = parts[1] == "ascii"; }
            "element" if parts.len() >= 3 => {
                in_vertex = parts[1] == "vertex";
                if in_vertex { n_vertices = parts[2].parse().map_err(|_| "bad vertex count")?; }
            }
            "property" if in_vertex && parts.len() >= 3 && parts[1] != "list" => {
                prop_names.push(parts[2].to_string());
            }
            _ => {}
        }
    }
    let n_props = prop_names.len();
    if n_props == 0 { return Err("PLY has 0 vertex properties".into()); }
    let mut data = Vec::with_capacity(n_vertices * n_props);
    if is_ascii {
        let body = std::str::from_utf8(&bytes[body_start..]).map_err(|_| "bad ascii PLY")?;
        for line in body.lines().take(n_vertices) {
            for tok in line.split_whitespace().take(n_props) {
                data.push(tok.parse::<f32>().map_err(|_| "bad ascii float")?);
            }
        }
    } else {
        let need = n_vertices * n_props * 4;
        if body_start + need > bytes.len() { return Err("truncated binary PLY".into()); }
        for c in bytes[body_start..body_start + need].chunks_exact(4) {
            data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    }
    Ok(Ply3dgs { prop_names, n_gaussians: n_vertices, data })
}

pub fn write_ply_3dgs_f32(path: &Path, ply: &Ply3dgs) -> Result<(), String> {
    let mut out = Vec::with_capacity(512 + ply.data.len() * 4);
    out.extend_from_slice(b"ply\nformat binary_little_endian 1.0\n");
    out.extend_from_slice(format!("element vertex {}\n", ply.n_gaussians).as_bytes());
    for p in &ply.prop_names {
        out.extend_from_slice(format!("property float {p}\n").as_bytes());
    }
    out.extend_from_slice(b"end_header\n");
    for &v in &ply.data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, &out).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Lossless Level-0 3DGS optimization: quaternion double-cover canonicalization (`R(-q)=R(q)`, `q_w >= 0`, `||q||=1`)
/// + 63-bit 3D Morton Z-order spatial sorting! Returns `(step_dist_before, step_dist_after)`.
pub fn optimize_ply_3dgs_lossless(ply: &mut Ply3dgs) -> Result<(f64, f64), String> {
    let np = ply.prop_names.len();
    let n = ply.n_gaussians;
    let find = |k: &str| ply.prop_names.iter().position(|p| p == k);
    let (Some(ix), Some(iy), Some(iz)) = (find("x"), find("y"), find("z")) else {
        return Err("PLY missing x/y/z".into());
    };
    let rot_idx = match (find("rot_0"), find("rot_1"), find("rot_2"), find("rot_3")) {
        (Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
        _ => None,
    };
    let step_dist = |data: &[f32]| -> f64 {
        if n < 2 { return 0.0; }
        let mut s = 0.0f64;
        for i in 1..n {
            let dx = (data[i * np + ix] - data[(i - 1) * np + ix]) as f64;
            let dy = (data[i * np + iy] - data[(i - 1) * np + iy]) as f64;
            let dz = (data[i * np + iz] - data[(i - 1) * np + iz]) as f64;
            s += (dx * dx + dy * dy + dz * dz).sqrt();
        }
        s / ((n - 1) as f64)
    };
    let dist_before = step_dist(&ply.data);

    // 1. Canonicalize quaternions (unit norm + q_w >= 0)
    if let Some([r0, r1, r2, r3]) = rot_idx {
        for i in 0..n {
            let base = i * np;
            let q = [ply.data[base + r0] as f64, ply.data[base + r1] as f64, ply.data[base + r2] as f64, ply.data[base + r3] as f64];
            let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            if norm > 1e-12 {
                let sgn = if q[0] < 0.0 { -1.0 } else { 1.0 };
                let inv = sgn / norm;
                ply.data[base + r0] = (q[0] * inv) as f32;
                ply.data[base + r1] = (q[1] * inv) as f32;
                ply.data[base + r2] = (q[2] * inv) as f32;
                ply.data[base + r3] = (q[3] * inv) as f32;
            }
        }
    }

    // 2. 63-bit 3D Morton Z-order spatial sort
    if n > 1 {
        let (mut minx, mut maxx) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut miny, mut maxy) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut minz, mut maxz) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in 0..n {
            let x = ply.data[i * np + ix];
            let y = ply.data[i * np + iy];
            let z = ply.data[i * np + iz];
            minx = minx.min(x); maxx = maxx.max(x);
            miny = miny.min(y); maxy = maxy.max(y);
            minz = minz.min(z); maxz = maxz.max(z);
        }
        let sx = 2_097_151.0f64 / ((maxx - minx) as f64).max(1e-12);
        let sy = 2_097_151.0f64 / ((maxy - miny) as f64).max(1e-12);
        let sz = 2_097_151.0f64 / ((maxz - minz) as f64).max(1e-12);
        let mut keys: Vec<(u64, usize)> = (0..n)
            .map(|i| {
                let qx = (((ply.data[i * np + ix] - minx) as f64) * sx).clamp(0.0, 2_097_151.0) as u32;
                let qy = (((ply.data[i * np + iy] - miny) as f64) * sy).clamp(0.0, 2_097_151.0) as u32;
                let qz = (((ply.data[i * np + iz] - minz) as f64) * sz).clamp(0.0, 2_097_151.0) as u32;
                (morton3d_key(qx, qy, qz), i)
            })
            .collect();
        keys.sort_unstable_by_key(|&(k, idx)| (k, idx));
        let mut sorted = vec![0.0f32; ply.data.len()];
        for (dst_i, &(_, src_i)) in keys.iter().enumerate() {
            sorted[dst_i * np..(dst_i + 1) * np].copy_from_slice(&ply.data[src_i * np..(src_i + 1) * np]);
        }
        ply.data = sorted;
    }
    let dist_after = step_dist(&ply.data);
    Ok((dist_before, dist_after))
}

/// High-precision lossy 3DGS `.ply` compression targeting <= 50% file size while preserving
/// standard `binary_little_endian 1.0` `.ply` compatibility and full FP32 geometry/color/rotation:
///   1. Runs lossless Morton Z-order + unit quaternion canonicalization (`optimize_ply_3dgs_lossless`)
///   2. Prunes non-finite or near-invisible splats (`sigmoid(opacity) < thresh`)
///   3. Strips all-zero unused normal columns (`nx`, `ny`, `nz`)
///   4. Keeps full FP32 `x,y,z`, `f_dc_0..2`, `opacity`, `scale_0..2`, `rot_0..3` and caps
///      high-order SH (`f_rest_*`) by level: L1 -> 24 (SH2), L2 -> 9 (SH1, ~35% size), L3+ -> 0 (SH0).
pub fn optimize_ply_3dgs_high_precision(ply: &mut Ply3dgs, level: u32) -> Result<(f64, f64, usize, usize), String> {
    let (d0, d1) = optimize_ply_3dgs_lossless(ply)?;
    let np = ply.prop_names.len();
    let n_before = ply.n_gaussians;
    let props_before = np;
    let op_idx = ply.prop_names.iter().position(|p| p == "opacity");

    let op_thresh: f32 = match level {
        1 => 0.005,
        2 => 0.01,
        _ => 0.02,
    };
    let max_f_rest: usize = match level {
        1 => 24, // SH degree 2
        2 => 9,  // SH degree 1 (~37% of 62-prop PLY before opacity pruning)
        _ => 0,  // SH degree 0
    };

    // Determine kept property indices
    let mut keep_cols: Vec<usize> = Vec::with_capacity(np);
    for (ci, name) in ply.prop_names.iter().enumerate() {
        if matches!(name.as_str(), "nx" | "ny" | "nz") {
            let all_zero = (0..n_before).all(|i| ply.data[i * np + ci] == 0.0);
            if all_zero {
                continue;
            }
        }
        if let Some(rest_idx_str) = name.strip_prefix("f_rest_") {
            if let Ok(ridx) = rest_idx_str.parse::<usize>() {
                if ridx >= max_f_rest {
                    continue;
                }
            }
        }
        keep_cols.push(ci);
    }
    if keep_cols.is_empty() {
        return Err("PLY compression kept 0 properties".into());
    }

    let new_np = keep_cols.len();
    let mut new_data: Vec<f32> = Vec::with_capacity(n_before * new_np);
    let mut n_kept = 0usize;
    for i in 0..n_before {
        let row = &ply.data[i * np..(i + 1) * np];
        if let Some(oi) = op_idx {
            let logit = row[oi];
            if !logit.is_finite() {
                continue;
            }
            let sig = 1.0 / (1.0 + (-logit).exp());
            if sig < op_thresh {
                continue;
            }
        }
        if !keep_cols.iter().all(|&ci| row[ci].is_finite()) {
            continue;
        }
        for &ci in &keep_cols {
            new_data.push(row[ci]);
        }
        n_kept += 1;
    }

    // Fallback: never prune a scene down to 0 splats
    if n_kept == 0 {
        return Ok((d0, d1, 0, props_before));
    }
    ply.prop_names = keep_cols.into_iter().map(|ci| ply.prop_names[ci].clone()).collect();
    ply.n_gaussians = n_kept;
    ply.data = new_data;
    Ok((d0, d1, n_before - n_kept, props_before))
}
