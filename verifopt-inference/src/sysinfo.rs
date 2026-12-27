//! Native Zero-Crate OS, CPU, RAM, Disk, and VerifOpt Runtime Introspection.

use std::path::Path;
use verifopt_core::numerics::{num_threads, ABI_VERSION};

use crate::containers::json_escape;

pub const PRODUCT_NAME: &str = "VerifOpt";
pub const SDK_VERSION: &str = "0.1.0";
pub const WHY3_AXIOMS: u32 = 0;

#[derive(Clone, Debug)]
pub struct SysInfo {
    pub os_name: &'static str,
    pub arch: &'static str,
    pub cpu_logical_cores: usize,
    pub ram_total_gb: f64,
    pub ram_avail_gb: f64,
    pub abi_version: u32,
    pub why3_valid_vcs: u32,
}

#[cfg(windows)]
fn query_ram_gb() -> (f64, f64) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
    if ok != 0 {
        let gib = (1024.0 * 1024.0 * 1024.0) as f64;
        (st.ull_total_phys as f64 / gib, st.ull_avail_phys as f64 / gib)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(not(windows))]
fn query_ram_gb() -> (f64, f64) {
    let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else { return (0.0, 0.0); };
    let (mut tot, mut avail) = (0.0f64, 0.0f64);
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                tot = kb / (1024.0 * 1024.0);
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                avail = kb / (1024.0 * 1024.0);
            }
        }
    }
    (tot, avail)
}

pub fn get_sysinfo(why3_vcs: u32) -> SysInfo {
    let (rt, ra) = query_ram_gb();
    SysInfo {
        os_name: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        cpu_logical_cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(num_threads()),
        ram_total_gb: (rt * 100.0).round() / 100.0,
        ram_avail_gb: (ra * 100.0).round() / 100.0,
        abi_version: ABI_VERSION,
        why3_valid_vcs: why3_vcs,
    }
}

pub fn sysinfo_to_json(info: &SysInfo, repo_root: Option<&Path>) -> String {
    let root_s = repo_root.map(|p| json_escape(&p.display().to_string())).unwrap_or_default();
    format!(
        concat!(
            "{{\"product_name\":\"{}\",\"sdk_version\":\"{}\",\"runtime\":\"rust_cabi_zero_crate\",",
            "\"repo_root\":\"{}\",",
            "\"os\":{{\"system\":\"{}\",\"machine\":\"{}\"}},",
            "\"cpu\":{{\"cores_logical\":{}}},",
            "\"ram\":{{\"total_gb\":{:.2},\"available_gb\":{:.2}}},",
            "\"shared_core\":{{\"abi_version\":{},\"implementation\":\"rust\"}},",
            "\"rust_verifier\":{{\"available\":true,\"zero_tcb\":true}},",
            "\"why3\":{{\"total_valid\":{},\"axioms\":{}}},",
            "\"supported_modalities\":[\"llm\",\"gaussian_splat_3d\"],",
            "\"supported_formats\":[\"gguf\",\"safetensors\",\"safetensors_sharded\",\"vopt\",\"npz\",\"ply_3dgs\"]}}"
        ),
        PRODUCT_NAME,
        SDK_VERSION,
        root_s,
        info.os_name,
        info.arch,
        info.cpu_logical_cores,
        info.ram_total_gb,
        info.ram_avail_gb,
        info.abi_version,
        info.why3_valid_vcs,
        WHY3_AXIOMS,
    )
}
