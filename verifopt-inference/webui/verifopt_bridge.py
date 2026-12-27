"""Thin pure-Python C-ABI bridge from VerifOpt WebUI to the native Rust `verifopt_inference` DLL.

Zero ML framework dependencies (pure Python stdlib ctypes).
"""
from __future__ import annotations

import ctypes
import dataclasses
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

PRODUCT_NAME = "VerifOpt"
SDK_VERSION = "0.1.0"

WHY3_THEOREMS_VALID = 128
WHY3_AUDIT_VALID = 11
WHY3_TOTAL_VALID = WHY3_THEOREMS_VALID + WHY3_AUDIT_VALID
WHY3_AXIOMS = 0

SUPPORTED_MODALITIES: tuple[str, ...] = ("llm", "gaussian_splat_3d")
SUPPORTED_FORMATS: tuple[str, ...] = (
    "gguf",
    "safetensors",
    "safetensors_sharded",
    "vopt",
    "npz",
    "ply_3dgs",
)
STORAGE_MODES: tuple[str, ...] = ("auto", "packed", "compat", "vgs", "ply")
DYNAMIC_QUANT_MODES: tuple[str, ...] = ("off", "pareto", "synergy")
CALIB_MODES: tuple[str, ...] = ("fair_intrinsic", "file", "imatrix", "none")
VERIFY_MODES: tuple[str, ...] = ("auto", "witness", "disk-exact", "disk-quant")

VERIFOPT_LEVELS: dict[int, dict[str, Any]] = {
    0: {
        "level": 0,
        "name": "lossless",
        "label": "Level 0 — Lossless / Bit-Exact Po2",
        "description": "Bit-exact Po2 SwiGLU gauge equilibration + 256B layout + Zero-TCB disk-exact verification, or 3DGS Morton Z-order + quaternion canonicalization.",
        "speed_mode": "accuracy",
        "use_dual_mckp": False,
    },
    1: {
        "level": 1,
        "name": "accuracy",
        "label": "Level 1 — Accuracy",
        "description": "Peak OOD fidelity with Fair Fisher floor (tau=0.15) and Pareto bit allocation (~5.50 bpw).",
        "speed_mode": "accuracy",
        "use_dual_mckp": True,
    },
    2: {
        "level": 2,
        "name": "speedbal",
        "label": "Level 2 — Speed-Balanced",
        "description": "Optimal 2D-MCKP Pareto balance between throughput, compression, and accuracy (~4.74 bpw).",
        "speed_mode": "speedbal",
        "use_dual_mckp": True,
    },
    3: {
        "level": 3,
        "name": "turbo",
        "label": "Level 3 — Turbo",
        "description": "High-throughput mixed GGML quantization with compact memory footprint (~4.35 bpw).",
        "speed_mode": "turbo",
        "use_dual_mckp": True,
    },
    4: {
        "level": 4,
        "name": "ultra",
        "label": "Level 4 — Ultra-Compact",
        "description": "Maximum compression for tight memory budgets (~4.25 bpw).",
        "speed_mode": "ultra",
        "use_dual_mckp": True,
    },
}

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_INF_ROOT = Path(__file__).resolve().parent.parent
_LIB: ctypes.CDLL | None = None


def _dll_name() -> str:
    if os.name == "nt":
        return "verifopt_inference.dll"
    if sys.platform == "darwin":
        return "libverifopt_inference.dylib"
    return "libverifopt_inference.so"


def _cli_name() -> str:
    return "verifopt.exe" if os.name == "nt" else "verifopt"


def resolve_cli_binary() -> Path | None:
    env_p = os.environ.get("VERIFOPT_BIN", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cand = _WORKSPACE_ROOT / "target" / "release" / _cli_name()
    if cand.is_file():
        return cand
    found = shutil.which(_cli_name()) or shutil.which("verifopt")
    return Path(found) if found else None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    name = _dll_name()
    cands = []
    env_p = os.environ.get("VERIFOPT_INFERENCE_LIB", "").strip()
    if env_p:
        cands.append(Path(env_p))
    cands.extend([
        _WORKSPACE_ROOT / "target" / "release" / name,
        _INF_ROOT / "target" / "release" / name,
    ])
    dll_path = next((c for c in cands if c.is_file()), None)
    if dll_path is None:
        manifest = _WORKSPACE_ROOT / "Cargo.toml"
        if manifest.is_file():
            subprocess.run(
                ["cargo", "build", "--release", "--manifest-path", str(manifest)],
                check=True,
            )
            dll_path = _WORKSPACE_ROOT / "target" / "release" / name
    if dll_path is None or not dll_path.is_file():
        raise RuntimeError(f"Native Rust library '{name}' not found. Run `cargo build --release`.")
    lib = ctypes.CDLL(str(dll_path))
    lib.verifopt_inf_abi_version.argtypes = []
    lib.verifopt_inf_abi_version.restype = ctypes.c_uint32

    lib.verifopt_inf_sysinfo_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.verifopt_inf_sysinfo_json.restype = ctypes.c_int32

    lib.verifopt_inf_inspect_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.verifopt_inf_inspect_json.restype = ctypes.c_int32

    lib.verifopt_inf_verify_json.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.verifopt_inf_verify_json.restype = ctypes.c_int32

    lib.verifopt_inf_density_json.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.verifopt_inf_density_json.restype = ctypes.c_int32

    lib.verifopt_inf_optimize_json.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p,
        ctypes.c_double, ctypes.c_char_p, ctypes.c_uint8, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.verifopt_inf_optimize_json.restype = ctypes.c_int32

    _LIB = lib
    return lib


def _call_json(fn: Callable[..., int], *args: Any, buf_size: int = 65536) -> tuple[int, dict[str, Any]]:
    buf = ctypes.create_string_buffer(buf_size)
    rc = int(fn(*args, buf, buf_size))
    raw = buf.value.decode("utf-8", errors="replace").strip()
    data = json.loads(raw) if raw else {}
    return rc, data


def _b(s: str | Path | None) -> bytes | None:
    return None if s is None else str(s).encode("utf-8")


def resolve_level_id(level: int | str) -> int:
    if isinstance(level, int):
        if level in VERIFOPT_LEVELS:
            return level
        raise ValueError(f"level must be in 0..4, got {level}")
    low = str(level).strip().lower()
    if low.isdigit() and int(low) in VERIFOPT_LEVELS:
        return int(low)
    for lv, meta in VERIFOPT_LEVELS.items():
        if meta["name"] == low:
            return lv
    raise ValueError(f"Unknown level '{level}'")


@dataclass
class OptimizeConfig:
    src_path: str
    out_path: str
    level: int | str = 2
    storage_mode: str = "auto"
    dynamic_quant: str = "off"
    target_bpw: float | None = None
    max_spectral_bound: float | None = None
    speed_gain_pct: float | None = None
    pp_weight: float | None = None
    speed_mode: str | None = None
    calib_mode: str = "fair_intrinsic"
    calib_file: str | None = None
    fair_kappa_max: float = 2000.0
    fair_fisher_floor: float = 0.15
    enable_vo_cayley: bool = True
    enable_block_cayley: bool | None = None
    enable_sibling_comp: bool | None = None
    enable_quad_perm: bool | None = None
    enable_e2e_polish: bool = True
    e2e_polish_steps: int | None = None
    preserve_codes: bool | None = None
    verify_mode: str = "rust_strict"
    use_cuda_fused: bool = False
    alignment: int = 256
    seed: int = 42
    n_calib_seqs: int = 64
    n_fisher_seqs: int = 24
    n_val_seqs: int = 16
    seq_len: int = 512
    candidate_qtypes: list[str] | None = None
    emb_min_bpw: float | None = None
    spec_out: str | None = None
    json_out: str | None = None

    def validate(self) -> int:
        lv = resolve_level_id(self.level)
        if self.storage_mode not in STORAGE_MODES:
            raise ValueError(f"storage_mode must be in {STORAGE_MODES}")
        if self.dynamic_quant not in DYNAMIC_QUANT_MODES:
            raise ValueError(f"dynamic_quant must be in {DYNAMIC_QUANT_MODES}")
        if self.target_bpw is not None and not (2.0 <= float(self.target_bpw) <= 16.0):
            raise ValueError("target_bpw must be in [2.0, 16.0]")
        al = int(self.alignment)
        if al < 16 or al > 4096 or (al & (al - 1)) != 0:
            raise ValueError(f"alignment must be a power of 2 in [16, 4096], got {al}")
        if self.calib_mode == "file" and not (self.calib_file and str(self.calib_file).strip()):
            raise ValueError("calib_file is required when calib_mode='file'")
        return lv

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_effective_config(cfg: OptimizeConfig) -> dict[str, Any]:
    lv = cfg.validate()
    meta = VERIFOPT_LEVELS[lv]
    return {
        "level": lv,
        "level_name": meta["name"],
        "dynamic_quant": cfg.dynamic_quant,
        "target_bpw": cfg.target_bpw,
        "verify_mode": cfg.verify_mode,
        "alignment": cfg.alignment,
        "runtime": "rust_cabi_zero_crate",
    }


def get_system_info() -> dict[str, Any]:
    lib = _load_lib()
    _, info = _call_json(lib.verifopt_inf_sysinfo_json)
    du = shutil.disk_usage(_WORKSPACE_ROOT)
    cli_p = resolve_cli_binary()
    why3 = {
        "theorems_valid": WHY3_THEOREMS_VALID,
        "audit_valid": WHY3_AUDIT_VALID,
        "total_valid": WHY3_TOTAL_VALID,
        "axioms": WHY3_AXIOMS,
    }
    levels_pub = [
        {
            "level": lv["level"],
            "name": lv["name"],
            "label": lv["label"],
            "description": lv["description"],
            "speed_mode": lv["speed_mode"],
            "use_dual_mckp": lv["use_dual_mckp"],
        }
        for lv in VERIFOPT_LEVELS.values()
    ]
    info["os"] = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
    }
    info["disk"] = {
        "total_gb": round(du.total / (1024 ** 3), 2),
        "free_gb": round(du.free / (1024 ** 3), 2),
    }
    info["gpu"] = {
        "cuda_available": False,
        "device_count": 0,
        "name": None,
        "vram_total_gb": None,
        "vram_free_gb": None,
        "compute_capability": None,
        "bf16_supported": False,
    }
    info["cuda_fused"] = {"available": False, "strict_ieee754": True, "runtime": "rust_cpu_mt"}
    info["rust_verifier"] = {"available": True, "zero_tcb": True, "path": str(cli_p) if cli_p else "embedded_cdylib"}
    info["llama_cpp"] = {"llama_bench_available": False, "llama_perplexity_available": False}
    info["storage_modes"] = list(STORAGE_MODES)
    info["levels"] = levels_pub
    info["defaults"] = {
        "calib_mode": "fair_intrinsic",
        "fair_kappa_max": 2000.0,
        "fair_fisher_floor": 0.15,
        "storage_mode": "auto",
        "alignment": 256,
    }
    info["why3"] = why3
    info["why3_proofs"] = why3
    info["repo_root"] = str(_INF_ROOT)
    return info


def _inspect_npz_stdlib(p: Path) -> dict[str, Any]:
    """Pure-stdlib (zero-NumPy) .npz header inspector."""
    import ast
    import struct
    import zipfile

    n_tensors = 0
    param_count = 0
    total_bytes = 0
    hist: dict[str, int] = {}
    with zipfile.ZipFile(p, "r") as zf:
        for info in zf.infolist():
            if not info.filename.endswith(".npy"):
                continue
            with zf.open(info, "r") as f:
                magic = f.read(6)
                if magic != b"\x93NUMPY":
                    continue
                ver = f.read(2)
                hlen = struct.unpack("<H", f.read(2))[0] if ver[0] == 1 else struct.unpack("<I", f.read(4))[0]
                hdr = ast.literal_eval(f.read(hlen).decode("latin-1"))
                descr = str(hdr.get("descr", "<f4"))
                shape = tuple(hdr.get("shape", ()))
                elems = 1
                for d in shape:
                    elems *= int(d)
                itemsize = int("".join(ch for ch in descr if ch.isdigit()) or "4")
                n_tensors += 1
                param_count += elems
                total_bytes += elems * itemsize
                hist[descr] = hist.get(descr, 0) + 1
    if n_tensors == 0:
        raise RuntimeError(f"No .npy arrays found in {p}")
    fsize = p.stat().st_size
    avg_bpw = (total_bytes * 8.0 / param_count) if param_count > 0 else 16.0
    return {
        "name": p.name,
        "path": str(p.resolve()),
        "modality": "llm",
        "modality_label": "LLM",
        "format": "npz",
        "file_size_mib": round(fsize / (1024 * 1024), 2),
        "architecture": "transformer",
        "n_layers": 1,
        "n_tensors": n_tensors,
        "param_count": param_count,
        "param_count_b": round(param_count / 1e9, 4),
        "is_quantized": False,
        "avg_bpw": round(avg_bpw, 3),
        "dtype_histogram": hist,
        "recommended_level": 0,
        "recommended_bpw_by_level": {"0": round(avg_bpw, 2), "1": 5.50, "2": 4.74, "3": 4.35, "4": 3.80},
        "topology": {"tied_embeddings": False, "is_moe": False, "has_biases": False, "swiglu_layers": 0},
    }


def inspect_model(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model path does not exist: {p}")
    if p.is_file() and p.suffix.lower() == ".npz":
        return _inspect_npz_stdlib(p)
    lib = _load_lib()
    rc, data = _call_json(lib.verifopt_inf_inspect_json, _b(p))
    if rc != 0:
        raise RuntimeError(data.get("error", f"inspect failed (rc={rc})"))
    data["path"] = str(p.resolve())
    # Detect MLX directory metadata (config.json with quantization block)
    if p.is_dir():
        cfg_p = p / "config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(cfg, dict) and "quantization" in cfg:
                    data["format"] = "mlx"
                    data["is_quantized"] = True
            except ValueError:
                pass
    return data


def optimize_model(
    cfg: OptimizeConfig,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    lv = cfg.validate()
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Optimization cancelled before start")
    t0 = time.perf_counter()
    if progress_cb:
        progress_cb({
            "stage": "rust_cabi",
            "stage_label": "Rust Native Optimizer",
            "pct": 10.0,
            "elapsed_s": 0.0,
            "eta_s": None,
            "message": f"Running native Rust + C-ABI optimization (Level {lv}, dynamic_quant={cfg.dynamic_quant})...",
            "metrics": {},
        })
    lib = _load_lib()
    rc, data = _call_json(
        lib.verifopt_inf_optimize_json,
        _b(cfg.src_path),
        _b(cfg.out_path),
        ctypes.c_uint32(lv),
        _b(cfg.dynamic_quant),
        ctypes.c_double(float(cfg.target_bpw) if cfg.target_bpw is not None else 0.0),
        _b(cfg.calib_file if cfg.calib_file and str(cfg.calib_file).endswith(".gguf") else None),
        ctypes.c_uint8(0 if cfg.verify_mode == "off" else 1),
    )
    if rc != 0:
        raise RuntimeError(data.get("error", f"optimize failed (rc={rc})"))
    if progress_cb:
        progress_cb({
            "stage": "done",
            "stage_label": "Complete",
            "pct": 100.0,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "eta_s": 0.0,
            "message": f"Verified={data.get('verified')} | Output={data.get('output_mib')} MiB | BPW={data.get('achieved_bpw')}",
            "metrics": data,
        })
    return data


def verify_model(
    src_path: str | Path,
    dst_path: str | Path,
    mode: str = "auto",
    spec_path: str | Path | None = None,
    vcert_path: str | Path | None = None,
    threads: int = 16,
) -> dict[str, Any]:
    sp, dp = Path(src_path), Path(dst_path)
    if not sp.exists():
        raise FileNotFoundError(f"Source path does not exist: {sp}")
    if not dp.exists():
        raise FileNotFoundError(f"Destination path does not exist: {dp}")
    if mode not in VERIFY_MODES:
        raise ValueError(f"mode must be in {VERIFY_MODES}, got '{mode}'")
    lib = _load_lib()
    rc, data = _call_json(
        lib.verifopt_inf_verify_json,
        _b(sp),
        _b(dp),
        _b(mode),
        _b(spec_path),
        _b(vcert_path),
        None,
        ctypes.c_uint32(max(1, int(threads))),
    )
    ok = bool(rc == 0 and data.get("global_ok", False))
    return {
        "ok": ok,
        "mode": data.get("mode", mode),
        "src": str(sp),
        "dst": str(dp),
        "checker_path": str(resolve_cli_binary() or "verifopt_inference"),
        "rust_certificate": data,
    }


def optimize_density(src_path: str | Path, dst_path: str | Path | None = None) -> dict[str, Any]:
    lib = _load_lib()
    rc, data = _call_json(lib.verifopt_inf_density_json, _b(src_path), _b(dst_path))
    data["ok"] = bool(rc == 0)
    return data
