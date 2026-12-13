"""
VerifOpt — Cross-Platform (Windows + Linux) Unified Multi-Modality Python SDK (`verifopt_sdk.py`).

Clean public API imported directly by `verifopt_cli.py` and the WebUI across ALL 4 modalities:
  - LLMs (`gguf`, `safetensors`, `safetensors_sharded`, `mlx`, `pytorch`, `npz`)
  - Diffusion Image pipelines (`diffusers_pipeline` — DiT / UNet / Text Encoder / VAE)
  - Diffusion Language Models (`diffusion_lm` — looped AdaLN transformers)
  - 3D Gaussian Splatting (`ply_3dgs`, `vgs`)

Public functions:
  - `get_system_info() -> dict`
  - `inspect_model(path: str | Path) -> dict`
  - `OptimizeConfig` & `optimize_model(config, progress_cb=None, cancel_event=None) -> dict`
  - `verify_model(src_path, dst_path, mode="auto") -> dict`
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch

import cuda_fused_ops
import universal_kernels
from algebraic_fusion import verify_gguf_execution_layout
from arch_graph import build_arch_graph
from diffusion_opt import (
    LEVEL_PRESETS as DIFFUSION_LEVEL_PRESETS,
    inspect_diffusion_target,
    optimize_diffusion_model,
)
from fair_dynamic_quant import (
    DYNAMIC_QUANT_MODES,
    run_fair_dynamic_quant,
)
from gaussian_splat_opt import (
    GS_LEVEL_PRESETS,
    inspect_3dgs_target,
    is_3dgs_file,
    optimize_3dgs,
)
from ggml_codec import GGML_SPECS
from mckp_planner import write_tensor_type_file
from verif_pipeline import (
    REPO_ROOT,
    DEFAULT_ENABLE_QUAD_PERM,
    DEFAULT_ENABLE_SIBLING_COMP,
    LEVELS as _PIPELINE_LEVELS,
    compute_recommended_bpw_by_level,
    resolve_level_id,
    run_pipeline,
)
from weight_store import (
    GGUFWeightStore,
    MLXWeightStore,
    NPZWeightStore,
    PyTorchWeightStore,
    SafetensorsWeightStore,
    open_weight_store,
)
from why3_cert import _resolve_rust_checker, verify_disk_exact_rust, verify_disk_quant_rust

PRODUCT_NAME = "VerifOpt"
SDK_VERSION = "0.2.0"

# Updated from full Why3 Z3 verification logs (incl. Module 37 FairDynamicParetoQuantV02)
WHY3_THEOREMS_VALID = 1932
WHY3_AUDIT_VALID = 140
WHY3_TOTAL_VALID = WHY3_THEOREMS_VALID + WHY3_AUDIT_VALID
WHY3_AXIOMS = 0

SUPPORTED_MODALITIES: tuple[str, ...] = (
    "llm",
    "diffusion_image",
    "diffusion_lm",
    "gaussian_splat_3d",
)

SUPPORTED_FORMATS: tuple[str, ...] = (
    "gguf",
    "safetensors",
    "safetensors_sharded",
    "mlx",
    "pytorch",
    "npz",
    "diffusers_pipeline",
    "diffusion_lm",
    "ply_3dgs",
    "vgs",
    "spz4",
)

MODALITY_LABELS: dict[str, str] = {
    "llm": "LLM",
    "diffusion_image": "Diffusion Image",
    "diffusion_lm": "Diffusion LM",
    "gaussian_splat_3d": "3DGS",
}

STORAGE_MODES: tuple[str, ...] = ("auto", "packed", "compat", "vgs", "ply", "spz4")

# Clean product-level degradation presets (zero internal round labels).
VERIFOPT_LEVELS: dict[int, dict[str, Any]] = {
    0: {
        **_PIPELINE_LEVELS[0],
        "label": "Level 0 — Lossless / Zero-Flip",
        "description": (
            "Bit-exact Po2 gauge + 256B layout on FP/BF16 LLMs, --preserve-codes Q8_K denoise on quantized GGUFs, "
            "lossless AdaLN/VAE cleanup on Diffusion, or Morton Z-order + quaternion canonicalization on 3DGS."
        ),
    },
    1: {
        **_PIPELINE_LEVELS[1],
        "label": "Level 1 — Accuracy",
        "description": "Peak OOD fidelity with tight spectral/visual error bounds and full conditioning protection.",
    },
    2: {
        **_PIPELINE_LEVELS[2],
        "label": "Level 2 — Speed-Balanced",
        "description": "Optimal Pareto balance between throughput, compression, and accuracy.",
    },
    3: {
        **_PIPELINE_LEVELS[3],
        "label": "Level 3 — Turbo",
        "description": "High-throughput compression with compact memory footprint.",
    },
    4: {
        **_PIPELINE_LEVELS[4],
        "label": "Level 4 — Ultra-Compact",
        "description": "Maximum compression for constrained VRAM and disk budgets.",
    },
}

# Backward-compatible internal alias for legacy regression tests
LEVELS = VERIFOPT_LEVELS


def _exe_suffix() -> str:
    return ".exe" if platform.system() == "Windows" else ""


def _resolve_tool(rel_stem: str, env_var: str | None = None) -> Path | None:
    if env_var:
        ev = os.environ.get(env_var)
        if ev and Path(ev).exists():
            return Path(ev)
    suf = _exe_suffix()
    cand = REPO_ROOT / f"{rel_stem}{suf}"
    if cand.exists():
        return cand
    found = shutil.which(f"{Path(rel_stem).name}{suf}") or shutil.which(Path(rel_stem).name)
    return Path(found) if found else None


def _get_ram_info_gb() -> dict[str, float | None]:
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return {
                    "total_gb": round(st.ullTotalPhys / (1024 ** 3), 2),
                    "available_gb": round(st.ullAvailPhys / (1024 ** 3), 2),
                }
        except Exception:
            pass
    else:
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
            tot_kb, avail_kb = None, None
            for line in meminfo.splitlines():
                if line.startswith("MemTotal:"):
                    tot_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
            if tot_kb is not None:
                return {
                    "total_gb": round(tot_kb / (1024 ** 2), 2),
                    "available_gb": round(avail_kb / (1024 ** 2), 2) if avail_kb is not None else None,
                }
        except Exception:
            pass
    return {"total_gb": None, "available_gb": None}


def get_system_info() -> dict[str, Any]:
    """Return cross-platform hardware, runtime, CUDA kernel ABI, Rust verifier, Why3 proof count, and SDK capabilities."""
    ram = _get_ram_info_gb()
    du = shutil.disk_usage(REPO_ROOT)

    cuda_avail = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    gpu_info: dict[str, Any] = {
        "cuda_available": cuda_avail,
        "device_count": int(torch.cuda.device_count()) if cuda_avail else 0,
        "name": None,
        "vram_total_gb": None,
        "vram_free_gb": None,
        "compute_capability": None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if cuda_avail else False,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
    }
    if cuda_avail and torch.cuda.device_count() > 0:
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        gpu_info.update({
            "name": props.name,
            "vram_total_gb": round(total_b / (1024 ** 3), 2),
            "vram_free_gb": round(free_b / (1024 ** 3), 2),
            "compute_capability": f"{props.major}.{props.minor}",
        })

    rust_path = _resolve_rust_checker()
    rust_avail = bool(rust_path and rust_path.exists())
    bench_path = _resolve_tool("tools/llama-cpp/llama-bench", "VERIFOPT_LLAMA_BENCH")
    ppl_path = _resolve_tool("tools/llama-cpp/llama-perplexity", "VERIFOPT_LLAMA_PERPLEXITY")

    cf_info = dict(cuda_fused_ops.cuda_fused_info())
    uk_info = universal_kernels.universal_cuda_info()
    if cf_info.get("abi_version") is None and uk_info.get("abi_version") is not None:
        cf_info["abi_version"] = uk_info["abi_version"]
    cf_info["universal_available"] = bool(uk_info.get("available"))
    cf_info["strict_ieee754"] = True

    levels_public = [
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

    why3_info = {
        "theorems_valid": WHY3_THEOREMS_VALID,
        "audit_valid": WHY3_AUDIT_VALID,
        "total_valid": WHY3_TOTAL_VALID,
        "axioms": WHY3_AXIOMS,
    }

    return {
        "product_name": PRODUCT_NAME,
        "sdk_version": SDK_VERSION,
        "repo_root": str(REPO_ROOT),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "cpu": {
            "cores_logical": int(os.cpu_count() or 1),
            "processor": platform.processor() or platform.machine(),
        },
        "ram": ram,
        "disk": {
            "total_gb": round(du.total / (1024 ** 3), 2),
            "free_gb": round(du.free / (1024 ** 3), 2),
        },
        "gpu": gpu_info,
        "cuda_fused": cf_info,
        "rust_verifier": {
            "available": rust_avail,
            "path": str(rust_path) if rust_avail else None,
        },
        "llama_cpp": {
            "llama_bench_available": bool(bench_path and bench_path.exists()),
            "llama_bench_path": str(bench_path) if bench_path else None,
            "llama_perplexity_available": bool(ppl_path and ppl_path.exists()),
            "llama_perplexity_path": str(ppl_path) if ppl_path else None,
        },
        "supported_modalities": list(SUPPORTED_MODALITIES),
        "supported_formats": list(SUPPORTED_FORMATS),
        "storage_modes": list(STORAGE_MODES),
        "levels": levels_public,
        "defaults": {
            "calib_mode": "fair_intrinsic",
            "fair_kappa_max": 2000.0,
            "fair_fisher_floor": 0.15,
            "enable_sibling_comp": DEFAULT_ENABLE_SIBLING_COMP,
            "enable_quad_perm": DEFAULT_ENABLE_QUAD_PERM,
            "storage_mode": "auto",
            "alignment": 256,
        },
        "why3": why3_info,
        "why3_proofs": why3_info,
    }


def _detect_public_format(path: Path, store: Any) -> str:
    if isinstance(store, GGUFWeightStore):
        return "gguf"
    if isinstance(store, MLXWeightStore):
        return "mlx"
    if isinstance(store, SafetensorsWeightStore):
        if path.is_dir() or path.name.endswith(".safetensors.index.json"):
            shard_files = list(path.glob("*.safetensors")) if path.is_dir() else []
            if path.name.endswith(".safetensors.index.json") or len(shard_files) > 1 or (path / "model.safetensors.index.json").exists():
                return "safetensors_sharded"
        return "safetensors"
    if isinstance(store, PyTorchWeightStore):
        return "pytorch"
    if isinstance(store, NPZWeightStore):
        return "npz"
    return str(getattr(store, "format_name", "unknown"))


def _compute_path_size_bytes(path: Path) -> int:
    if path.is_file():
        return int(path.stat().st_size)
    if path.is_dir():
        return int(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()))
    return 0


def _recommended_outputs_for_path(src: Path, modality: str) -> dict[str, str]:
    if modality == "gaussian_splat_3d":
        stem = src.stem
        return {
            str(lv): str(src.parent / f"{stem}_verifopt_l{lv}_{meta['name']}{'.ply' if lv == 0 else '.vgs'}")
            for lv, meta in VERIFOPT_LEVELS.items()
        }
    if modality in ("diffusion_image", "diffusion_lm"):
        stem = src.name if src.is_dir() else src.stem
        return {
            str(lv): str(src.parent / f"{stem}_verifopt_l{lv}_{meta['name']}")
            for lv, meta in VERIFOPT_LEVELS.items()
        }
    if src.is_dir():
        stem, ext = src.name, ""
    elif src.name.lower().endswith(".safetensors.index.json"):
        src = src.parent
        stem, ext = src.name, ""
    else:
        stem, ext = src.stem, src.suffix
    return {
        str(lv): str(src.parent / f"{stem}_verifopt_l{lv}_{meta['name']}{ext}")
        for lv, meta in VERIFOPT_LEVELS.items()
    }


def _try_inspect_diffusion(p: Path) -> dict[str, Any] | None:
    """Header-only check for Diffusion Image pipelines (`model_index.json`) and Diffusion LMs (`basil_duodit`, etc.)."""
    is_cand = False
    if p.is_dir():
        if (p / "model_index.json").exists():
            is_cand = True
        elif (p / "config.json").exists():
            # Never hijack MLX quantized directories
            try:
                cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
                if isinstance(cfg, dict) and "quantization" not in cfg:
                    is_cand = True
            except Exception:
                pass
    elif p.is_file() and p.suffix.lower() == ".safetensors":
        is_cand = True

    if not is_cand:
        return None

    try:
        dinfo = inspect_diffusion_target(p)
    except Exception:
        return None

    ttype = dinfo.get("target_type")
    if ttype not in ("diffusion_image_pipeline", "diffusion_lm", "diffusion_image_component"):
        return None

    modality = str(dinfo["modality"])
    size_bytes = int(dinfo.get("total_size_bytes") or _compute_path_size_bytes(p))
    # Estimate params from safetensors weight bytes (~2 bytes/param for FP16/BF16)
    est_params = max(size_bytes // 2, 0)
    rec_bpw = {lv: float(pr["target_bpw"]) for lv, pr in DIFFUSION_LEVEL_PRESETS.items()}

    if ttype == "diffusion_image_pipeline":
        comps = dinfo.get("components", {})
        comp_summary = {
            cname: {
                "class_name": cmeta.get("class_name"),
                "n_tensors": int(cmeta.get("n_tensors", 0)),
                "size_mib": round(int(cmeta.get("size_bytes", 0)) / (1024 * 1024), 2),
                "has_adaln": bool(cmeta.get("has_adaln", False)),
                "protected": cname.lower() == "vae",
            }
            for cname, cmeta in comps.items()
        }
        dtype_hist = {
            f"{cname} ({cmeta.get('class_name', '')})": int(cmeta.get("n_tensors", 0))
            for cname, cmeta in comps.items()
            if int(cmeta.get("n_tensors", 0)) > 0
        }
        n_layers = 0
        for cname in ("transformer", "unet"):
            c_cfg = comps.get(cname, {}).get("config", {})
            raw_nl = c_cfg.get("num_layers") or c_cfg.get("n_layers") or len(c_cfg.get("down_block_types", []))
            if isinstance(raw_nl, int) and raw_nl > 0:
                n_layers = raw_nl
                break
        return {
            "path": str(p),
            "name": p.name,
            "modality": "diffusion_image",
            "modality_label": MODALITY_LABELS["diffusion_image"],
            "format": "diffusers_pipeline",
            "architecture": str(dinfo.get("pipeline_class", "DiffusionPipeline")),
            "naming": "diffusers",
            "n_layers": n_layers,
            "n_tensors": int(dinfo.get("total_tensors", 0)),
            "param_count": est_params,
            "param_count_b": round(est_params / 1e9, 4),
            "file_size_bytes": size_bytes,
            "file_size_mib": round(size_bytes / (1024 * 1024), 2),
            "is_quantized": False,
            "avg_bpw": 16.0,
            "dtype_histogram": dtype_hist,
            "topology": {
                "norm_style": "DIFFUSION_PIPELINE",
                "norm_kind": "ADALN_MODULATED" if dinfo.get("has_adaln") else "GROUP_OR_LAYER_NORM",
                "norm_offset": 0.0,
                "tied_embeddings": False,
                "gemma_unit_offset": False,
                "is_moe": False,
                "n_experts": 0,
                "has_biases": True,
                "adaln_guarded": bool(dinfo.get("has_adaln", False)),
                "rms_eps": 1e-5,
                "n_q_heads": 0,
                "n_kv_heads": 0,
                "head_dim": 0,
                "n_swiglu_units": 0,
                "n_attn_units": 0,
                "n_shortconv_units": 0,
                "unknown_tensor_count": 0,
                "global_ortho_safe": False,
            },
            "modality_detail": {
                "target_type": ttype,
                "pipeline_class": dinfo.get("pipeline_class"),
                "components": comp_summary,
                "component_names": list(comps.keys()),
                "has_adaln": bool(dinfo.get("has_adaln", False)),
                "vae_protected": "vae" in comps,
            },
            "recommended_level": 2,
            "recommended_bpw_by_level": rec_bpw,
            "recommended_output_paths": _recommended_outputs_for_path(p, "diffusion_image"),
        }

    # Diffusion LM or standalone DiT/UNet component
    is_dlm = ttype == "diffusion_lm"
    fmt = "diffusion_lm" if is_dlm else "diffusers_pipeline"
    loop_layers = list(dinfo.get("loop_layers") or [])
    loop_k = int(dinfo.get("loop_inference_loops") or 1)
    return {
        "path": str(p),
        "name": p.name,
        "modality": modality,
        "modality_label": MODALITY_LABELS.get(modality, modality),
        "format": fmt,
        "architecture": str(dinfo.get("model_type") or dinfo.get("class_name") or ttype),
        "naming": "diffusion_lm" if is_dlm else "diffusers",
        "n_layers": int(dinfo.get("n_layers") or 0),
        "n_tensors": int(dinfo.get("n_tensors") or 0),
        "param_count": est_params,
        "param_count_b": round(est_params / 1e9, 4),
        "file_size_bytes": size_bytes,
        "file_size_mib": round(size_bytes / (1024 * 1024), 2),
        "is_quantized": False,
        "avg_bpw": 16.0,
        "dtype_histogram": {"BF16/FP16": int(dinfo.get("n_tensors") or 0)},
        "topology": {
            "norm_style": "LOOPED_ADALN_DIT" if loop_layers else "ADALN_DIT",
            "norm_kind": "ADALN_MODULATED" if dinfo.get("has_adaln") else "LAYERNORM",
            "norm_offset": 0.0,
            "tied_embeddings": False,
            "gemma_unit_offset": False,
            "is_moe": False,
            "n_experts": 0,
            "has_biases": True,
            "adaln_guarded": bool(dinfo.get("has_adaln", False)),
            "rms_eps": 1e-5,
            "n_q_heads": int((dinfo.get("config") or {}).get("n_heads") or 0),
            "n_kv_heads": int((dinfo.get("config") or {}).get("n_heads") or 0),
            "head_dim": 0,
            "n_swiglu_units": 0,
            "n_attn_units": int(dinfo.get("n_layers") or 0),
            "n_shortconv_units": 0,
            "unknown_tensor_count": 0,
            "global_ortho_safe": False,
        },
        "modality_detail": {
            "target_type": ttype,
            "model_type": dinfo.get("model_type"),
            "class_name": dinfo.get("class_name"),
            "has_adaln": bool(dinfo.get("has_adaln", False)),
            "loop_layers": loop_layers,
            "loop_inference_loops": loop_k,
            "block_size": dinfo.get("block_size"),
            "noise_schedule": dinfo.get("noise_schedule"),
            "dim": int(dinfo.get("dim") or 0),
            "vocab_size": int(dinfo.get("vocab_size") or 0),
        },
        "recommended_level": 2,
        "recommended_bpw_by_level": rec_bpw,
        "recommended_output_paths": _recommended_outputs_for_path(p, modality),
    }


def inspect_model(path: str | Path) -> dict[str, Any]:
    """
    Fast, low-memory universal model inspection across ALL 4 modalities and 10 formats:
      - LLM: `gguf`, `safetensors`, `safetensors_sharded`, `mlx`, `pytorch`, `npz`
      - Diffusion Image: `diffusers_pipeline`
      - Diffusion LM: `diffusion_lm`
      - 3DGS: `ply_3dgs`, `vgs`
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model path does not exist: {p}")

    # 1. 3D Gaussian Splatting (.ply / .vgs)
    if is_3dgs_file(p):
        gs_info = inspect_3dgs_target(p)
        n_g = int(gs_info["n_gaussians"])
        n_p = int(gs_info["n_properties"])
        n_vals = n_g * n_p
        return {
            "path": str(p),
            "name": p.name,
            "modality": "gaussian_splat_3d",
            "modality_label": MODALITY_LABELS["gaussian_splat_3d"],
            "format": gs_info["format"],
            "architecture": f"3DGS (SH-{gs_info['sh_degree']})",
            "naming": "3dgs",
            "n_layers": int(gs_info["sh_degree"]),
            "n_tensors": n_p,
            "param_count": n_vals,
            "param_count_b": round(n_vals / 1e9, 6),
            "file_size_bytes": gs_info["size_bytes"],
            "file_size_mib": gs_info["size_mib"],
            "is_quantized": bool(gs_info["is_quantized"]),
            "avg_bpw": float(gs_info["avg_bpw"]),
            "dtype_histogram": {
                ("SPZ4_ZSTD" if gs_info["format"] == "spz4" else ("VGS_PACKED" if gs_info["is_quantized"] else "F32")): n_p
            },
            "topology": {
                "norm_style": "3DGS_SPLAT",
                "norm_kind": f"SH_DEGREE_{gs_info['sh_degree']}",
                "norm_offset": 0.0,
                "tied_embeddings": False,
                "gemma_unit_offset": False,
                "is_moe": False,
                "n_experts": 0,
                "has_biases": False,
                "adaln_guarded": False,
                "rms_eps": 0.0,
                "n_q_heads": 0,
                "n_kv_heads": 0,
                "head_dim": 0,
                "n_swiglu_units": 0,
                "n_attn_units": 0,
                "n_shortconv_units": 0,
                "unknown_tensor_count": 0,
                "global_ortho_safe": False,
            },
            "modality_detail": {
                "n_gaussians": n_g,
                "sh_degree": int(gs_info["sh_degree"]),
                "n_properties": n_p,
                "bbox_min": gs_info["bbox_min"],
                "bbox_max": gs_info["bbox_max"],
                "unnormalized_quat_pct": gs_info["unnormalized_quat_pct"],
                "spatial_mean_step_dist": gs_info["spatial_mean_step_dist"],
            },
            "recommended_level": int(gs_info["recommended_level"]),
            "recommended_bpw_by_level": gs_info["recommended_bpw_by_level"],
            "recommended_output_paths": _recommended_outputs_for_path(p, "gaussian_splat_3d"),
        }

    # 2. Diffusion Image pipeline or Diffusion LM
    diff_info = _try_inspect_diffusion(p)
    if diff_info is not None:
        return diff_info

    # 3. LLM / WeightStore formats (GGUF, Safetensors, Sharded, MLX, PyTorch, NPZ)
    size_bytes = _compute_path_size_bytes(p)
    with open_weight_store(p) as store:
        fmt = _detect_public_format(p, store)
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology

        param_count = 0
        dtype_hist: dict[str, int] = {}
        is_quantized = False
        quant_bits = 0.0
        quant_elems = 0
        has_biases = False
        adaln_guarded = (topo.norm_kind == "ADALN_MODULATED")

        for name, sp in specs.items():
            ne = 1
            for d in sp.shape:
                ne *= int(d)
            param_count += ne
            key_dt = sp.quant_scheme if sp.quant_scheme is not None else sp.dtype
            dtype_hist[key_dt] = dtype_hist.get(key_dt, 0) + 1
            if sp.quant_scheme is not None:
                is_quantized = True
                if sp.quant_scheme in GGML_SPECS:
                    quant_bits += ne * GGML_SPECS[sp.quant_scheme].bpw
                    quant_elems += ne
                elif str(sp.quant_scheme).startswith("mlx_affine_"):
                    try:
                        bits_m = float(str(sp.quant_scheme).split("_")[-1].rstrip("b"))
                    except ValueError:
                        bits_m = 4.5
                    quant_bits += ne * bits_m
                    quant_elems += ne
            elif len(sp.shape) >= 2 and "norm" not in name and "conv" not in name:
                dt_b = 16.0 if sp.dtype in ("BF16", "F16") else (32.0 if sp.dtype == "F32" else 8.0)
                quant_bits += ne * dt_b
                quant_elems += ne
            nl = name.lower()
            if nl.endswith(".bias") or nl.endswith("_bias"):
                has_biases = True
            if "adaln" in nl or "ada_ln" in nl or "modulation" in nl:
                adaln_guarded = True

        if not has_biases:
            has_biases = any(
                any(x is not None for x in (u.gate_bias, u.up_bias, u.down_bias))
                for u in graph.swiglu_units
            ) or any(
                any(x is not None for x in (u.q_bias, u.k_bias, u.v_bias, u.o_bias))
                for u in graph.attn_units
            ) or any(
                any(x is not None for x in (u.in_bias, u.conv_bias, u.out_bias))
                for u in graph.shortconv_units
            )

        is_moe = bool(
            topo.n_experts > 0
            or any(u.is_moe_3d or u.expert_idx is not None or u.moe_router_key is not None for u in graph.swiglu_units)
        )
        gemma_unit_offset = bool(topo.norm_kind == "RMS_OFFSET_PLUS1" or abs(float(topo.norm_offset)) > 1e-6)
        avg_bpw = round(quant_bits / max(quant_elems, 1), 3) if quant_elems > 0 else 16.0
        rec_bpw = compute_recommended_bpw_by_level(specs, topo, is_quantized)
        rec_level = 0 if (is_quantized and fmt == "gguf") else (2 if fmt == "gguf" else 0)

        return {
            "path": str(p),
            "name": p.name,
            "modality": "llm",
            "modality_label": MODALITY_LABELS["llm"],
            "format": fmt,
            "architecture": topo.arch,
            "naming": topo.naming,
            "n_layers": int(topo.n_layers),
            "n_tensors": len(specs),
            "param_count": int(param_count),
            "param_count_b": round(param_count / 1e9, 4),
            "file_size_bytes": int(size_bytes),
            "file_size_mib": round(size_bytes / (1024 * 1024), 2),
            "is_quantized": is_quantized,
            "avg_bpw": avg_bpw,
            "dtype_histogram": dict(sorted(dtype_hist.items())),
            "topology": {
                "norm_style": topo.residual_topology,
                "norm_kind": topo.norm_kind,
                "norm_offset": float(topo.norm_offset),
                "tied_embeddings": bool(topo.tied_embeddings),
                "gemma_unit_offset": gemma_unit_offset,
                "is_moe": is_moe,
                "n_experts": int(topo.n_experts),
                "has_biases": bool(has_biases),
                "adaln_guarded": bool(adaln_guarded),
                "rms_eps": float(topo.rms_eps),
                "n_q_heads": int(topo.n_q_heads[0]) if topo.n_q_heads else 0,
                "n_kv_heads": int(topo.n_kv_heads[0]) if topo.n_kv_heads else 0,
                "head_dim": int(topo.head_dim[0]) if topo.head_dim else 0,
                "n_swiglu_units": len(graph.swiglu_units),
                "n_attn_units": len(graph.attn_units),
                "n_shortconv_units": len(graph.shortconv_units),
                "unknown_tensor_count": len(graph.unknown_keys),
                "global_ortho_safe": bool(graph.global_ortho_safe),
            },
            "modality_detail": {},
            "recommended_level": rec_level,
            "recommended_bpw_by_level": rec_bpw,
            "recommended_output_paths": _recommended_outputs_for_path(p, "llm"),
        }


@dataclass
class OptimizeConfig:
    """Declarative VerifOpt optimization configuration (serializable for WebUI / CLI)."""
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
    use_cuda_fused: bool = True
    alignment: int = 256
    seed: int = 42
    # Optional tuning knobs (exposed for tests & power users)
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
            raise ValueError(f"Invalid storage_mode '{self.storage_mode}'. Valid: {STORAGE_MODES}")
        if self.dynamic_quant not in DYNAMIC_QUANT_MODES:
            raise ValueError(f"Invalid dynamic_quant '{self.dynamic_quant}'. Valid: {DYNAMIC_QUANT_MODES}")
        if self.target_bpw is not None:
            is_gs = Path(self.src_path).suffix.lower() in (".ply", ".vgs", ".spz")
            lo_bpw, hi_bpw = (1.5, 16.0) if is_gs else ((2.0, 16.0) if self.dynamic_quant != "off" else (3.0, 8.5))
            if not (lo_bpw <= float(self.target_bpw) <= hi_bpw):
                raise ValueError(f"target_bpw must be in [{lo_bpw}, {hi_bpw}], got {self.target_bpw}")
        if self.max_spectral_bound is not None and float(self.max_spectral_bound) <= 0.0:
            raise ValueError(f"max_spectral_bound must be > 0, got {self.max_spectral_bound}")
        if self.calib_mode not in ("fair_intrinsic", "fair_balanced", "data_free", "file"):
            raise ValueError(f"Invalid calib_mode '{self.calib_mode}'")
        if self.calib_mode == "file" and not self.calib_file:
            raise ValueError("calib_file is required when calib_mode='file'")
        if float(self.fair_kappa_max) < 1.0:
            raise ValueError(f"fair_kappa_max must be >= 1.0, got {self.fair_kappa_max}")
        if not (0.0 < float(self.fair_fisher_floor) <= 1.0):
            raise ValueError(f"fair_fisher_floor must be in (0, 1], got {self.fair_fisher_floor}")
        if self.verify_mode not in ("rust_strict", "fast", "off"):
            raise ValueError(f"Invalid verify_mode '{self.verify_mode}'")
        if int(self.alignment) <= 0 or (int(self.alignment) & (int(self.alignment) - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of 2, got {self.alignment}")
        return lv

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_effective_config(config: OptimizeConfig | dict[str, Any]) -> dict[str, Any]:
    """Resolve Level 0..4 defaults + overrides without running optimization (ideal for UI preview)."""
    cfg_obj = config if isinstance(config, OptimizeConfig) else OptimizeConfig(**config)
    lv = cfg_obj.validate()
    lv_meta = VERIFOPT_LEVELS[lv]
    eff: dict[str, Any] = {
        "level": lv,
        "level_name": lv_meta["name"],
        "storage_mode": cfg_obj.storage_mode,
        "dynamic_quant": cfg_obj.dynamic_quant,
        "speed_mode": cfg_obj.speed_mode or lv_meta["speed_mode"],
        "use_dual_mckp": bool(lv_meta["use_dual_mckp"]),
        "speed_gain_pct": cfg_obj.speed_gain_pct if cfg_obj.speed_gain_pct is not None else lv_meta["speed_gain_pct"],
        "pp_weight": cfg_obj.pp_weight if cfg_obj.pp_weight is not None else lv_meta["pp_weight"],
        "target_bpw": cfg_obj.target_bpw,
        "calib_mode": cfg_obj.calib_mode,
        "fair_kappa_max": cfg_obj.fair_kappa_max,
        "fair_fisher_floor": cfg_obj.fair_fisher_floor,
        "enable_vo_cayley": cfg_obj.enable_vo_cayley,
        "enable_block_cayley": (
            cfg_obj.enable_block_cayley
            if cfg_obj.enable_block_cayley is not None
            else (lv_meta["global_rot_mode"] == "block_cayley")
        ),
        "enable_sibling_comp": (
            DEFAULT_ENABLE_SIBLING_COMP
            if cfg_obj.enable_sibling_comp is None
            else bool(cfg_obj.enable_sibling_comp)
        ),
        "enable_quad_perm": (
            (DEFAULT_ENABLE_QUAD_PERM if (lv == 4 or (cfg_obj.target_bpw is not None and cfg_obj.target_bpw < 4.30)) else False)
            if cfg_obj.enable_quad_perm is None
            else bool(cfg_obj.enable_quad_perm)
        ),
        "enable_e2e_polish": cfg_obj.enable_e2e_polish and lv > 0,
        "e2e_polish_steps": cfg_obj.e2e_polish_steps if cfg_obj.e2e_polish_steps is not None else lv_meta["e2e_polish_steps"],
        "preserve_codes": cfg_obj.preserve_codes,
        "verify_mode": cfg_obj.verify_mode,
        "use_cuda_fused": cfg_obj.use_cuda_fused,
        "alignment": cfg_obj.alignment,
        "seed": cfg_obj.seed,
    }
    if cfg_obj.target_bpw is not None and cfg_obj.target_bpw >= 6.0 and cfg_obj.speed_gain_pct is None:
        eff["use_dual_mckp"] = False
        if cfg_obj.speed_mode is None:
            eff["speed_mode"] = "balanced"
    if Path(cfg_obj.src_path).exists():
        info = inspect_model(cfg_obj.src_path)
        eff["modality"] = info["modality"]
        if eff["target_bpw"] is None:
            eff["target_bpw"] = info["recommended_bpw_by_level"][lv]
        if eff["preserve_codes"] is None:
            eff["preserve_codes"] = bool(lv == 0 and info["is_quantized"] and info["modality"] == "llm")
        eff["exact_zero_error"] = bool(lv == 0 and not info["is_quantized"])
    return eff


def _detect_modality_fast(src_path: str | Path) -> str:
    p = Path(src_path)
    if is_3dgs_file(p):
        return "gaussian_splat_3d"
    diff = _try_inspect_diffusion(p)
    if diff is not None:
        return str(diff["modality"])
    return "llm"


def optimize_model(
    config: OptimizeConfig | dict[str, Any],
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """Run unified VerifOpt optimization across LLM, Diffusion Image, Diffusion LM, and 3DGS."""
    cfg_obj = config if isinstance(config, OptimizeConfig) else OptimizeConfig(**config)
    lv = cfg_obj.validate()

    modality = _detect_modality_fast(cfg_obj.src_path)
    cert_meta = {
        "why3_valid_vcs": WHY3_TOTAL_VALID,
        "why3_theorems_valid": WHY3_THEOREMS_VALID,
        "why3_audit_valid": WHY3_AUDIT_VALID,
        "why3_axioms": WHY3_AXIOMS,
        "cuda_abi": universal_kernels.universal_cuda_info().get("abi_version"),
    }

    if modality == "gaussian_splat_3d":
        dev = "cuda" if (cfg_obj.use_cuda_fused and torch.cuda.is_available()) else "cpu"
        res = optimize_3dgs(
            src_path=cfg_obj.src_path,
            dst_path=cfg_obj.out_path,
            level=lv,
            target_bpw=cfg_obj.target_bpw,
            storage_mode=cfg_obj.storage_mode,
            device=dev,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        res["version"] = f"{PRODUCT_NAME} v{SDK_VERSION}"
        res["certificate"] = cert_meta
        if cfg_obj.json_out:
            Path(cfg_obj.json_out).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        return res

    if modality in ("diffusion_image", "diffusion_lm"):
        eff_storage = "compat" if cfg_obj.storage_mode in ("compat", "ply") else "packed"
        dev = "cuda" if (cfg_obj.use_cuda_fused and torch.cuda.is_available()) else "cpu"
        res = optimize_diffusion_model(
            src_path=cfg_obj.src_path,
            dst_path=cfg_obj.out_path,
            level=lv,
            target_bpw=cfg_obj.target_bpw,
            storage_mode=eff_storage,
            enable_vo_rotation=cfg_obj.enable_vo_cayley,
            device=dev,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        res["version"] = f"{PRODUCT_NAME} v{SDK_VERSION}"
        res["certificate"] = cert_meta
        if cfg_obj.json_out:
            Path(cfg_obj.json_out).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        return res

    # Bonus mode: Domain-Fair Speed-Aware Pareto Dynamic Quantization (off / pareto / synergy)
    if cfg_obj.dynamic_quant != "off":
        auto_ldlq_synergy = (
            cfg_obj.dynamic_quant == "synergy"
            and cfg_obj.calib_mode != "data_free"
            and torch.cuda.is_available()
        )
        res = run_fair_dynamic_quant(
            src_path=cfg_obj.src_path,
            out_path=cfg_obj.out_path,
            mode=cfg_obj.dynamic_quant,
            target_bpw=cfg_obj.target_bpw,
            level=lv,
            calib_mode=cfg_obj.calib_mode,
            calib_file=cfg_obj.calib_file,
            fair_fisher_floor=cfg_obj.fair_fisher_floor,
            candidate_qtypes=cfg_obj.candidate_qtypes,
            emb_min_bpw=cfg_obj.emb_min_bpw,
            alignment=cfg_obj.alignment,
            spec_out=cfg_obj.spec_out,
            json_out=cfg_obj.json_out,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            enable_ldlq_synergy=auto_ldlq_synergy,
        )
        res["version"] = f"{PRODUCT_NAME} v{SDK_VERSION} (Dynamic Pareto: {cfg_obj.dynamic_quant})"
        res["certificate"] = cert_meta
        return res

    # Map clean public speed_mode aliases to internal planner keys if supplied
    _speed_alias = {
        "speed_balanced": "speedbal",
        "speedbal": "speedbal",
        "ultra": "ultra",
    }
    eff_speed_mode = _speed_alias.get(cfg_obj.speed_mode, cfg_obj.speed_mode) if cfg_obj.speed_mode else None

    res = run_pipeline(
        src_path=cfg_obj.src_path,
        out_path=cfg_obj.out_path,
        level=lv,
        target_bpw=cfg_obj.target_bpw,
        preserve_codes=cfg_obj.preserve_codes,
        speed_mode=eff_speed_mode,
        speed_gain_pct=cfg_obj.speed_gain_pct,
        pp_weight=cfg_obj.pp_weight,
        max_spectral_bound=cfg_obj.max_spectral_bound,
        calib_mode=cfg_obj.calib_mode,
        calib_file=cfg_obj.calib_file,
        n_calib_seqs=cfg_obj.n_calib_seqs,
        n_fisher_seqs=cfg_obj.n_fisher_seqs,
        n_val_seqs=cfg_obj.n_val_seqs,
        seq_len=cfg_obj.seq_len,
        fair_kappa_max=cfg_obj.fair_kappa_max,
        fair_fisher_floor=cfg_obj.fair_fisher_floor,
        candidate_qtypes=cfg_obj.candidate_qtypes,
        emb_min_bpw=cfg_obj.emb_min_bpw,
        enable_vo_cayley=cfg_obj.enable_vo_cayley,
        enable_block_cayley=cfg_obj.enable_block_cayley,
        enable_sibling_comp=cfg_obj.enable_sibling_comp,
        enable_quad_perm=cfg_obj.enable_quad_perm,
        enable_e2e_polish=cfg_obj.enable_e2e_polish,
        e2e_polish_steps=cfg_obj.e2e_polish_steps,
        verify_mode=cfg_obj.verify_mode,
        use_cuda_fused=cfg_obj.use_cuda_fused,
        alignment=cfg_obj.alignment,
        seed=cfg_obj.seed,
        spec_out=cfg_obj.spec_out,
        json_out=cfg_obj.json_out,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    res["modality"] = "llm"
    res["version"] = f"{PRODUCT_NAME} v{SDK_VERSION} (Level {lv} {VERIFOPT_LEVELS[lv]['name']})"
    res["certificate"] = {**(res.get("certificate") or res.get("certificate") or {}), **cert_meta}
    return res


def verify_model(
    src_path: str | Path,
    dst_path: str | Path,
    mode: str = "auto",
    spec_path: str | Path | None = None,
    vcert_path: str | Path | None = None,
    threads: int = 16,
) -> dict[str, Any]:
    """
    Zero-TCB Rust verification wrapper (`verif_checker`) supporting `auto`, `disk-exact`, and `disk-quant`.
    Also checks 256B execution-order GGUF alignment when `dst_path` is a GGUF file.
    """
    src_p = Path(src_path)
    dst_p = Path(dst_path)
    if not src_p.exists():
        raise FileNotFoundError(f"Source model not found: {src_p}")
    if not dst_p.exists():
        raise FileNotFoundError(f"Destination model not found: {dst_p}")

    checker = _resolve_rust_checker()
    if not checker.exists():
        raise FileNotFoundError(f"Rust verif_checker binary not found at {checker}")

    eff_mode = mode.strip().lower().replace("_", "-")
    cand_vcert = Path(vcert_path) if vcert_path else None
    cand_spec = Path(spec_path) if spec_path else None

    if cand_vcert is None:
        for probe in (
            dst_p.with_suffix(".vcert"),
            dst_p.parent / f"{dst_p.stem}_verifopt_l0.vcert",
            dst_p.parent / f"{dst_p.stem}_l0.vcert",
        ):
            if probe.exists():
                cand_vcert = probe
                break
    if cand_spec is None and dst_p.with_suffix(".spec.txt").exists():
        cand_spec = dst_p.with_suffix(".spec.txt")

    if eff_mode == "auto":
        if cand_vcert is not None and cand_vcert.exists():
            eff_mode = "disk-exact"
        else:
            eff_mode = "disk-quant"

    tmp_spec: Path | None = None
    try:
        if eff_mode == "disk-exact":
            if cand_vcert is None or not cand_vcert.exists():
                raise FileNotFoundError(
                    f"disk-exact verification requires a .vcert witness file (checked {cand_vcert})"
                )
            rust_res = verify_disk_exact_rust(src_p, dst_p, cand_vcert, threads=threads)
        elif eff_mode == "disk-quant":
            if cand_spec is None or not cand_spec.exists():
                with open_weight_store(dst_p) as ds:
                    alloc = {k: sp.quant_scheme for k, sp in ds.specs().items() if sp.quant_scheme is not None}
                fd, tmp_name = tempfile.mkstemp(prefix="verifopt_spec_", suffix=".txt")
                os.close(fd)
                tmp_spec = Path(tmp_name)
                write_tensor_type_file(alloc, tmp_spec)
                cand_spec = tmp_spec
            rust_res = verify_disk_quant_rust(src_p, dst_p, cand_spec, threads=threads)
        else:
            raise ValueError(f"Invalid verify mode '{mode}'. Use 'auto', 'disk-exact', or 'disk-quant'.")
    finally:
        if tmp_spec is not None and tmp_spec.exists():
            tmp_spec.unlink(missing_ok=True)

    layout_audit = None
    if dst_p.suffix.lower() == ".gguf":
        layout_audit = verify_gguf_execution_layout(dst_p, expected_alignment=256)

    return {
        "ok": bool(rust_res.get("global_ok", False)),
        "mode": eff_mode,
        "src": str(src_p),
        "dst": str(dst_p),
        "checker_path": str(checker),
        "layout_audit": layout_audit,
        "rust_certificate": rust_res,
    }


__all__ = [
    "DYNAMIC_QUANT_MODES",
    "MODALITY_LABELS",
    "OptimizeConfig",
    "PRODUCT_NAME",
    "SDK_VERSION",
    "STORAGE_MODES",
    "SUPPORTED_FORMATS",
    "SUPPORTED_MODALITIES",
    "LEVELS",
    "VERIFOPT_LEVELS",
    "WHY3_AUDIT_VALID",
    "WHY3_AXIOMS",
    "WHY3_THEOREMS_VALID",
    "WHY3_TOTAL_VALID",
    "get_system_info",
    "inspect_model",
    "optimize_model",
    "resolve_effective_config",
    "verify_model",
]
