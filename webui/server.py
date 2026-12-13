"""
VerifOpt WebUI backend (`webui/server.py`) — FastAPI + Uvicorn, Windows + Linux.

Thin HTTP layer over `src/verifopt_sdk.py`: system telemetry, a safe directory browser
across LLM / Diffusion Image / Diffusion LM / 3DGS targets, model inspection, CLI preview,
background optimization jobs with Server-Sent Events, and standalone Zero-TCB Rust verification.
The frontend is static (no Node build step).

Run:  python webui/server.py --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import math
import mimetypes
import os
import shlex
import string
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Clean unified product version metadata (shown in the header badge and certificates).
VERIFOPT_ADOPTED_VERSION = "v0.1"
VERIFOPT_ADOPTED_LABEL = "VerifOpt v0.1"

WEBUI_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEBUI_DIR.parent
STATIC_DIR = WEBUI_DIR / "static"
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from verifopt_sdk import (  # noqa: E402
    OptimizeConfig,
    PRODUCT_NAME,
    SDK_VERSION,
    STORAGE_MODES,
    SUPPORTED_FORMATS,
    SUPPORTED_MODALITIES,
    VERIFOPT_LEVELS,
    WHY3_AUDIT_VALID,
    WHY3_AXIOMS,
    WHY3_THEOREMS_VALID,
    WHY3_TOTAL_VALID,
    get_system_info,
    inspect_model,
    optimize_model,
    resolve_effective_config,
    verify_model,
)

# Windows can map .js to text/plain via the registry, which makes browsers refuse ES modules.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

MIB = 1024 * 1024
ROOTS_SENTINEL = "__roots__"
MODEL_EXTS = {
    ".gguf": "gguf",
    ".safetensors": "safetensors",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".bin": "pytorch",
    ".npz": "npz",
    ".ply": "ply_3dgs",
    ".vgs": "vgs",
    ".spz": "spz4",
}
CALIB_EXTS = {".txt", ".jsonl", ".md", ".json"}
_DIFFUSION_LM_MODEL_TYPES = {"basil_duodit", "llada", "dream", "mdlm", "diffusion_lm", "sedd", "d3pm"}
_SKIP_PROBE_DIRS = {"node_modules", "__pycache__", "$recycle.bin", "system volume information"}
_PROBE_ENTRY_LIMIT = 4096
_BROWSE_ENTRY_LIMIT = 5000
_SIZE_PRESERVING = {"lossless_po2", "preserve_codes_denoise", "weight_store_gauge_prep", "diff_lossless", "gs_lossless"}

TERMINAL_EVENTS = {"complete", "error", "cancelled"}
SSE_POLL_S = 0.2
SSE_KEEPALIVE_S = 10.0
MAX_LOG_LINES = 20000
MAX_LOG_LINE_CHARS = 2000
MAX_ERROR_CHARS = 4000

_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
ALLOWED_HOSTS_ENV = "VERIFOPT_WEBUI_ALLOWED_HOSTS"


def _err(status: int, code: str, message: str) -> HTTPException:
    """All API errors carry a stable `code` (localized by the UI) plus the raw message."""
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def _jsonable(o: Any) -> Any:
    """Make SDK results strictly JSON-safe (NaN/inf, tuples, Paths, numpy/torch scalars)."""
    if o is None or isinstance(o, (str, bool, int)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else str(o)
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    item = getattr(o, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return str(o)


def _path_size_bytes(p: Path) -> int:
    try:
        if p.is_file():
            return int(p.stat().st_size)
        return int(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()))
    except OSError:
        return 0


# ---------------------------------------------------------------------------
# App + DNS-rebinding guard
# ---------------------------------------------------------------------------
def _host_name(header: str) -> str:
    h = header.strip().lower()
    if h.startswith("["):
        return h[1:].split("]", 1)[0]
    return h.rsplit(":", 1)[0] if ":" in h else h


class HostGuard:
    """
    This server browses the filesystem and writes model files, so a foreign `Host` header
    (DNS rebinding from a web page) is rejected. Binding to a non-loopback address through
    the launchers sets VERIFOPT_WEBUI_ALLOWED_HOSTS=* (explicit operator opt-in).
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            allowed = [
                h.strip().lower()
                for h in os.environ.get(ALLOWED_HOSTS_ENV, ",".join(_LOOPBACK_HOSTS)).split(",")
                if h.strip()
            ]
            if "*" not in allowed:
                raw = dict(scope.get("headers") or []).get(b"host", b"").decode("latin-1")
                if _host_name(raw) not in allowed:
                    resp = JSONResponse(
                        {"detail": {"code": "host_not_allowed", "message": f"Host '{raw}' is not allowed"}},
                        status_code=403,
                    )
                    await resp(scope, receive, send)
                    return
        await self.app(scope, receive, send)


app = FastAPI(title="VerifOpt WebUI", version=SDK_VERSION, docs_url="/api/docs", redoc_url=None)
app.add_middleware(HostGuard)


@app.exception_handler(Exception)
async def _unhandled_error(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        {"detail": {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]}},
        status_code=500,
    )


class _NoCacheStatic(StaticFiles):
    """Revalidate on every load so an upgraded WebUI never runs stale cached modules."""

    async def get_response(self, path: str, scope: Any) -> Response:
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", _NoCacheStatic(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# 1-2. Health + system info
# ---------------------------------------------------------------------------
@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "product_name": PRODUCT_NAME,
        "sdk_version": SDK_VERSION,
        "adopted_version": VERIFOPT_ADOPTED_VERSION,
        "adopted_label": VERIFOPT_ADOPTED_LABEL,
    }


def _sysinfo_cpu_fallback() -> dict[str, Any]:
    """Safe sysinfo fallback when CUDA_VISIBLE_DEVICES='' triggers PyTorch's device_count==0 quirk."""
    import platform
    import shutil
    import torch
    import cuda_fused_ops
    import universal_kernels
    from verifopt_sdk import _get_ram_info_gb, _resolve_rust_checker, _resolve_tool
    from verif_pipeline_v12 import V12_DEFAULT_ENABLE_QUAD_PERM, V12_DEFAULT_ENABLE_SIBLING_COMP

    du = shutil.disk_usage(REPO_ROOT)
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
            "use_dual_mckp": lv["use_v10_dual_mckp"],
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
        "ram": _get_ram_info_gb(),
        "disk": {
            "total_gb": round(du.total / (1024 ** 3), 2),
            "free_gb": round(du.free / (1024 ** 3), 2),
        },
        "gpu": {
            "cuda_available": False,
            "device_count": 0,
            "name": None,
            "vram_total_gb": None,
            "vram_free_gb": None,
            "compute_capability": None,
            "bf16_supported": False,
            "torch_version": torch.__version__,
            "cuda_version": getattr(torch.version, "cuda", None),
        },
        "cuda_fused": cf_info,
        "rust_verifier": {"available": rust_avail, "path": str(rust_path) if rust_avail else None},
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
            "enable_sibling_comp": V12_DEFAULT_ENABLE_SIBLING_COMP,
            "enable_quad_perm": V12_DEFAULT_ENABLE_QUAD_PERM,
            "storage_mode": "auto",
            "alignment": 256,
        },
        "why3": why3_info,
        "why3_proofs": why3_info,
    }


@app.get("/api/sysinfo")
def api_sysinfo() -> dict[str, Any]:
    try:
        info = _jsonable(get_system_info())
    except (AssertionError, RuntimeError):
        info = _jsonable(_sysinfo_cpu_fallback())
    info.setdefault("supported_formats", list(SUPPORTED_FORMATS))
    info.setdefault("supported_modalities", list(SUPPORTED_MODALITIES))
    info.update({
        "product_name": PRODUCT_NAME,
        "adopted_version": VERIFOPT_ADOPTED_VERSION,
        "adopted_label": VERIFOPT_ADOPTED_LABEL,
        "workspace_root": str(REPO_ROOT),
        "workspace_models_dir": str(REPO_ROOT / "models"),
        "home_dir": str(Path.home()),
        "path_sep": os.sep,
    })
    return info


# ---------------------------------------------------------------------------
# 3. Directory browser
# ---------------------------------------------------------------------------
def _fs_roots() -> list[str]:
    if os.name == "nt":
        return [f"{c}:{os.sep}" for c in string.ascii_uppercase if os.path.exists(f"{c}:{os.sep}")]
    roots = ["/"]
    home = str(Path.home())
    if home not in roots:
        roots.append(home)
    return roots


def _shortcuts() -> list[dict[str, str]]:
    cands = (
        ("models", "models/", REPO_ROOT / "models"),
        ("workspace", "Workspace", REPO_ROOT),
        ("home", "Home", Path.home()),
    )
    return [{"id": i, "label": label, "path": str(p)} for i, label, p in cands if p.is_dir()]


def _probe_diffusers_size(path: str) -> int:
    """Bounded size sum over immediate non-hidden component folders of a diffusers pipeline."""
    total = 0
    try:
        with os.scandir(path) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                if e.is_file():
                    total += e.stat().st_size
                elif e.is_dir():
                    with os.scandir(e.path) as sub:
                        for i, se in enumerate(sub):
                            if i >= 256:
                                break
                            if se.is_file():
                                total += se.stat().st_size
    except OSError:
        pass
    return total


def _probe_model_dir(path: str, name: str) -> tuple[str | None, int | None]:
    """Classify a directory as diffusers_pipeline / diffusion_lm / mlx / safetensors_sharded / safetensors (bounded)."""
    if name.startswith(".") or name.lower() in _SKIP_PROBE_DIRS:
        return None, None
    try:
        # 1. Modular diffusers pipeline directory (`model_index.json`)
        if os.path.isfile(os.path.join(path, "model_index.json")):
            return "diffusers_pipeline", _probe_diffusers_size(path)

        has_index = os.path.isfile(os.path.join(path, "model.safetensors.index.json"))
        cfg_path = os.path.join(path, "config.json")
        has_cfg = os.path.isfile(cfg_path)
        if not (has_index or has_cfg):
            return None, None
        n_st, has_npz, size = 0, False, 0
        with os.scandir(path) as it:
            for i, e in enumerate(it):
                if i >= _PROBE_ENTRY_LIMIT:
                    break
                if not e.is_file():
                    continue
                size += e.stat().st_size
                low = e.name.lower()
                if low.endswith(".safetensors"):
                    n_st += 1
                elif low == "weights.npz":
                    has_npz = True
        if not (has_index or n_st or has_npz):
            return None, None

        cfg: dict[str, Any] = {}
        if has_cfg and os.path.getsize(cfg_path) <= 4 * MIB:
            try:
                loaded = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg = loaded
            except ValueError:
                pass

        # 2. Diffusion Language Model (`basil_duodit`, LLaDA, Dream, MDLM, ...)
        mtype = str(cfg.get("model_type", "")).lower()
        if mtype in _DIFFUSION_LM_MODEL_TYPES or (bool(cfg.get("adaLN", False)) and ("loop_layers" in cfg or "block_size" in cfg)):
            return "diffusion_lm", size

        # 3. MLX / Safetensors (same precedence as verifopt_sdk.open_weight_store)
        is_mlx = has_npz or ("quantization" in cfg)
        if is_mlx:
            return "mlx", size
        return ("safetensors_sharded" if (has_index or n_st > 1) else "safetensors"), size
    except OSError:
        return None, None


def _browse_entry(e: os.DirEntry, filt: str) -> dict[str, Any] | None:
    try:
        is_dir = e.is_dir()
    except OSError:
        return None
    item: dict[str, Any] = {
        "name": e.name,
        "path": e.path,
        "is_dir": is_dir,
        "size_bytes": None,
        "size_mib": None,
        "is_model": False,
        "is_model_dir": False,
        "is_calib": False,
        "model_kind": None,
    }
    if is_dir:
        kind, size = _probe_model_dir(e.path, e.name)
        if kind:
            item.update(is_model_dir=True, model_kind=kind, size_bytes=size, size_mib=round(size / MIB, 2))
        return item
    low = e.name.lower()
    ext = os.path.splitext(low)[1]
    kind = MODEL_EXTS.get(ext)
    is_calib = filt == "calib" and ext in CALIB_EXTS
    if (filt == "models" and not kind) or (filt == "calib" and not is_calib):
        return None
    try:
        size = e.stat().st_size
    except OSError:
        size = None
    item.update(
        is_model=bool(kind),
        model_kind=kind,
        is_calib=is_calib,
        size_bytes=size,
        size_mib=round(size / MIB, 2) if size is not None else None,
    )
    return item


@app.get("/api/browse")
def api_browse(path: str = "", filter: str = "all") -> dict[str, Any]:  # noqa: A002 - public query name
    if filter not in ("all", "models", "calib"):
        raise _err(400, "invalid_filter", f"filter must be all|models|calib, got '{filter}'")
    roots = _fs_roots()
    base = {"roots": roots, "shortcuts": _shortcuts(), "filter": filter, "path_sep": os.sep, "truncated": False}
    if path == ROOTS_SENTINEL:
        entries = [
            {"name": r, "path": r, "is_dir": True, "size_bytes": None, "size_mib": None,
             "is_model": False, "is_model_dir": False, "is_calib": False, "model_kind": None}
            for r in roots
        ]
        return {**base, "current_path": ROOTS_SENTINEL, "parent_path": None, "entries": entries}

    try:
        if path.strip():
            target = Path(os.path.abspath(os.path.expanduser(path.strip())))
        else:
            models = REPO_ROOT / "models"
            target = models if models.is_dir() else REPO_ROOT
        if not target.exists():
            raise _err(404, "not_found", f"Path does not exist: {target}")
        if not target.is_dir():
            raise _err(400, "not_a_directory", f"Not a directory: {target}")
        entries = []
        truncated = False
        with os.scandir(target) as it:
            for e in it:
                item = _browse_entry(e, filter)
                if item is None:
                    continue
                if len(entries) >= _BROWSE_ENTRY_LIMIT:
                    truncated = True
                    break
                entries.append(item)
    except HTTPException:
        raise
    except PermissionError as exc:
        raise _err(403, "permission_denied", f"Permission denied: {exc}") from exc
    except FileNotFoundError as exc:
        raise _err(404, "not_found", f"Path does not exist: {exc}") from exc
    except (OSError, ValueError) as exc:
        raise _err(400, "invalid_path", f"Cannot browse path: {exc}") from exc

    entries.sort(key=lambda x: (not x["is_dir"], x["name"].lower()))
    parent = target.parent
    return {
        **base,
        "current_path": str(target),
        "parent_path": str(parent) if parent != target else None,
        "entries": entries,
        "truncated": truncated,
    }


# ---------------------------------------------------------------------------
# 4. Inspect
# ---------------------------------------------------------------------------
class InspectPayload(BaseModel):
    path: str = Field(min_length=1)


def _effective_strategy(level: int, fmt: str, is_quantized: bool, modality: str = "llm") -> str:
    """Resolve user-facing strategy key across LLM, Diffusion, and 3DGS."""
    if modality == "gaussian_splat_3d":
        return "gs_lossless" if level == 0 else "gs_packed"
    if modality in ("diffusion_image", "diffusion_lm"):
        return "diff_lossless" if level == 0 else "diff_packed"
    if fmt != "gguf":
        return "lossless_po2" if (level == 0 and not is_quantized) else "weight_store_gauge_prep"
    if level == 0:
        return "preserve_codes_denoise" if is_quantized else "lossless_po2"
    return str(VERIFOPT_LEVELS[level]["name"])


def _recommended_output_paths(src: Path, modality: str = "llm") -> dict[str, str]:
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


def _augment_inspect(info: dict[str, Any]) -> dict[str, Any]:
    modality = str(info.get("modality", "llm"))
    fmt = str(info["format"])
    quant = bool(info["is_quantized"])
    size = float(info["file_size_mib"])
    avg = float(info["avg_bpw"])
    params = int(info["param_count"])
    rec = {int(k): float(v) for k, v in info["recommended_bpw_by_level"].items()}

    estimates: dict[str, Any] = {}
    for lv, meta in VERIFOPT_LEVELS.items():
        strategy = _effective_strategy(lv, fmt, quant, modality=modality)
        if strategy in _SIZE_PRESERVING:
            bpw, est = rec.get(0, avg), size
        elif modality == "gaussian_splat_3d":
            bpw = rec[lv]
            # Morton-ordered .vgs with zlib achieves ~0.82x of raw packed bit-ratio
            est = size * min(max((bpw / max(avg, 1.0)) * 0.82, 0.04), 1.0)
        elif modality in ("diffusion_image", "diffusion_lm"):
            bpw = rec[lv]
            est = size * min(max(bpw / max(avg, 1.0), 0.15), 1.0)
        elif not quant:
            bpw = rec[lv]
            est = params * bpw / 8 / (1024 ** 2)
        else:
            bpw = rec[lv]
            est = size * min(max(bpw / max(avg, 1.0), 0.05), 2.0)
        estimates[str(lv)] = {
            "level": lv,
            "name": meta["name"],
            "recommended_bpw": round(bpw, 2),
            "estimated_size_mib": round(est, 2),
            "effective_strategy": strategy,
            "size_preserving": strategy in _SIZE_PRESERVING,
        }
    info["composable_mode"] = bool(modality == "llm" and quant and fmt == "gguf")
    if "recommended_output_paths" not in info:
        info["recommended_output_paths"] = _recommended_output_paths(Path(info["path"]), modality=modality)
    info["level_estimates"] = estimates
    return info


@app.post("/api/inspect")
def api_inspect(payload: InspectPayload) -> dict[str, Any]:
    try:
        info = inspect_model(payload.path.strip())
    except FileNotFoundError as exc:
        raise _err(404, "not_found", str(exc)) from exc
    except Exception as exc:
        raise _err(400, "inspect_failed", f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]) from exc
    return _augment_inspect(_jsonable(info))


# ---------------------------------------------------------------------------
# 5. CLI preview
# ---------------------------------------------------------------------------
class OptimizePayload(BaseModel):
    """Mirror of `verifopt_sdk.OptimizeConfig` (unknown fields are rejected)."""
    model_config = ConfigDict(extra="forbid")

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
    e2e_polish_steps: int | None = Field(default=None, ge=0)
    preserve_codes: bool | None = None
    verify_mode: str = "rust_strict"
    use_cuda_fused: bool = True
    alignment: int = 256
    seed: int = 42
    n_calib_seqs: int = Field(default=64, ge=1)
    n_fisher_seqs: int = Field(default=24, ge=1)
    n_val_seqs: int = Field(default=16, ge=1)
    seq_len: int = Field(default=512, ge=8)
    candidate_qtypes: list[str] | None = None
    emb_min_bpw: float | None = None
    spec_out: str | None = None
    json_out: str | None = None


_CFG_DEFAULTS: dict[str, Any] = {
    f.name: f.default for f in dataclasses.fields(OptimizeConfig) if f.default is not dataclasses.MISSING
}
_SDK_ONLY_FIELDS = ("n_calib_seqs", "n_fisher_seqs", "n_val_seqs", "seq_len")


def _to_config(payload: OptimizePayload) -> tuple[OptimizeConfig, int]:
    data = payload.model_dump()
    for key in ("src_path", "out_path"):
        data[key] = data[key].strip()
        if not data[key]:
            raise _err(400, "invalid_config", f"{key} must not be empty")
    for key in ("calib_file", "speed_mode", "spec_out", "json_out"):
        if isinstance(data[key], str):
            data[key] = data[key].strip() or None
    if data["candidate_qtypes"] is not None and not data["candidate_qtypes"]:
        raise _err(400, "invalid_config", "candidate_qtypes must not be empty (use null for the level default)")
    cfg = OptimizeConfig(**data)
    try:
        lv = cfg.validate()
    except (ValueError, TypeError) as exc:
        raise _err(400, "invalid_config", str(exc)) from exc
    return cfg, lv


def _build_cli_args(cfg: OptimizeConfig, lv: int) -> tuple[list[str], list[str]]:
    """Exact `verifopt_cli.py optimize` argv; flags equal to their defaults are omitted."""
    d = _CFG_DEFAULTS
    a = ["python", "src/verifopt_cli.py", "optimize", "--src", cfg.src_path, "--out", cfg.out_path]

    def val(flag: str, attr: str) -> None:
        v = getattr(cfg, attr)
        if v is not None and v != d[attr]:
            a.extend([flag, str(v)])

    if lv != d["level"]:
        a.extend(["--level", str(lv)])
    val("--storage-mode", "storage_mode")
    val("--dynamic-quant", "dynamic_quant")
    val("--target-bpw", "target_bpw")
    val("--max-spectral-bound", "max_spectral_bound")
    val("--speed-gain-pct", "speed_gain_pct")
    val("--pp-weight", "pp_weight")
    val("--speed-mode", "speed_mode")
    val("--calib-mode", "calib_mode")
    val("--calib-file", "calib_file")
    val("--fair-kappa-max", "fair_kappa_max")
    val("--fair-fisher-floor", "fair_fisher_floor")
    if not cfg.enable_vo_cayley:
        a.append("--no-vo-cayley")
    if cfg.enable_block_cayley is not None:
        a.append("--enable-block-cayley" if cfg.enable_block_cayley else "--no-block-cayley")
    if cfg.enable_sibling_comp is not None:
        a.append("--enable-sibling-comp" if cfg.enable_sibling_comp else "--disable-sibling-comp")
    if cfg.enable_quad_perm is not None:
        a.append("--enable-quad-perm" if cfg.enable_quad_perm else "--disable-quad-perm")
    if not cfg.enable_e2e_polish:
        a.append("--no-e2e-polish")
    val("--e2e-steps", "e2e_polish_steps")
    if cfg.preserve_codes:
        a.append("--preserve-codes")
    val("--verify-mode", "verify_mode")
    if not cfg.use_cuda_fused:
        a.append("--no-cuda-fused")
    val("--alignment", "alignment")
    val("--seed", "seed")
    if cfg.candidate_qtypes is not None:
        a.extend(["--qtypes", ",".join(cfg.candidate_qtypes)])
    val("--emb-min-bpw", "emb_min_bpw")
    val("--spec-out", "spec_out")
    val("--json-out", "json_out")

    sdk_only = [f"{k}={getattr(cfg, k)}" for k in _SDK_ONLY_FIELDS if getattr(cfg, k) != d[k]]
    if cfg.preserve_codes is False:
        sdk_only.append("preserve_codes=False")
    return a, sdk_only


def _quote_command(args: list[str]) -> str:
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


@app.post("/api/preview-cli")
def api_preview_cli(payload: OptimizePayload) -> dict[str, Any]:
    cfg, lv = _to_config(payload)
    args, sdk_only = _build_cli_args(cfg, lv)
    try:
        effective = _jsonable(resolve_effective_config(cfg))
    except Exception as exc:
        effective = {
            "level": lv,
            "level_name": VERIFOPT_LEVELS[lv]["name"],
            "resolve_error": f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS],
        }
    return {"command": _quote_command(args), "args": args, "effective": effective, "sdk_only": sdk_only}


# ---------------------------------------------------------------------------
# 6-11. Jobs
# ---------------------------------------------------------------------------
@dataclass
class Job:
    job_id: str
    config: dict[str, Any]
    cli_command: str
    input_size_mib: float
    level: int
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    traceback: str | None = None
    cancel_requested: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False

    def _emit(self, kind: str, data: Any) -> None:
        self.events.append({"type": kind, "data": data})

    def log(self, line: str) -> None:
        line = line.rstrip()
        if not line:
            return
        with self.lock:
            if self.closed or len(self.logs) > MAX_LOG_LINES:
                return
            if len(self.logs) == MAX_LOG_LINES:
                line = f"[webui] log truncated after {MAX_LOG_LINES} lines"
            line = line[:MAX_LOG_LINE_CHARS]
            self.logs.append(line)
            self._emit("log", {"line": line, "t": round(time.time(), 3)})

    def on_progress(self, ev: dict[str, Any]) -> None:
        ev = _jsonable(ev)
        with self.lock:
            if self.closed:
                return
            self.progress = ev
            self.logs.append(f"[{ev.get('pct', 0):5.1f}%] {ev.get('stage_label', '')}: {ev.get('message', '')}")
            self._emit("progress", ev)

    def start(self) -> None:
        with self.lock:
            self.status = "running"
            self.started_at = time.time()
        self.log("[webui] job started")

    def finish(self, status: str, *, result: Any = None, error: str | None = None, tb: str | None = None) -> None:
        with self.lock:
            if self.closed:
                return
            self.status = status
            self.finished_at = time.time()
            self.result = result
            self.error = error[:MAX_ERROR_CHARS] if error else None
            self.traceback = tb
            if status == "succeeded":
                self._emit("complete", {"job": self._detail()})
            elif status == "cancelled":
                self._emit("cancelled", {"job": self._summary(), "message": self.error})
            else:
                self._emit("error", {"error": self.error, "traceback": tb, "job": self._summary()})
            self.closed = True

    def _summary(self) -> dict[str, Any]:
        res = self.result or {}
        prog = self.progress or {}
        end = self.finished_at or time.time()
        return {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round(end - self.started_at, 2) if self.started_at else None,
            "src_path": self.config["src_path"],
            "out_path": self.config["out_path"],
            "model_name": Path(self.config["src_path"]).name,
            "modality": res.get("modality"),
            "level": self.level,
            "level_name": VERIFOPT_LEVELS[self.level]["name"],
            "input_size_mib": self.input_size_mib,
            "output_mib": res.get("output_mib"),
            "achieved_bpw": res.get("achieved_bpw"),
            "progress_pct": prog.get("pct"),
            "stage": prog.get("stage"),
            "cancel_requested": self.cancel_requested,
            "error": self.error,
        }

    def _detail(self) -> dict[str, Any]:
        return {
            **self._summary(),
            "config": self.config,
            "cli_command": self.cli_command,
            "progress": self.progress,
            "logs": list(self.logs),
            "result": self.result,
            "traceback": self.traceback,
            "n_events": len(self.events),
        }

    def summary(self) -> dict[str, Any]:
        with self.lock:
            return self._summary()

    def detail(self) -> dict[str, Any]:
        with self.lock:
            return self._detail()


_JOBS: dict[str, Job] = {}
_JOBS_LOCK = threading.Lock()
_GPU_LOCK = threading.Lock()


class _JobStdout:
    """Tee: pipeline prints stay on the server console and are mirrored line-by-line into the job log."""

    def __init__(self, job: Job, stream: Any) -> None:
        self._job, self._stream, self._buf, self._lock = job, stream, "", threading.Lock()

    def write(self, s: str) -> int:
        if self._stream is not None:
            self._stream.write(s)
        with self._lock:
            *lines, self._buf = (self._buf + s).split("\n")
        for ln in lines:
            self._job.log(ln.rstrip("\r").rsplit("\r", 1)[-1])
        return len(s)

    def flush(self) -> None:
        if self._stream is not None:
            self._stream.flush()

    def close_tail(self) -> None:
        with self._lock:
            tail, self._buf = self._buf, ""
        self._job.log(tail.rsplit("\r", 1)[-1])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _run_job(job: Job, cfg: OptimizeConfig) -> None:
    while not _GPU_LOCK.acquire(timeout=0.25):
        if job.cancel_event.is_set():
            job.finish("cancelled", error="Cancelled while queued")
            return
    try:
        job.start()
        tee = _JobStdout(job, sys.stdout)
        try:
            with contextlib.redirect_stdout(tee):
                try:
                    result = optimize_model(cfg, progress_cb=job.on_progress, cancel_event=job.cancel_event)
                finally:
                    tee.close_tail()
        except InterruptedError as exc:
            job.finish("cancelled", error=str(exc) or "Cancelled")
        except Exception as exc:
            tb_tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-6:])
            job.finish("failed", error=f"{type(exc).__name__}: {exc}", tb=tb_tail[-MAX_ERROR_CHARS:])
        else:
            job.finish("succeeded", result=_jsonable(result))
    finally:
        _GPU_LOCK.release()


def _get_job(job_id: str) -> Job:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise _err(404, "job_not_found", f"Unknown job: {job_id}")
    return job


@app.post("/api/jobs", status_code=201)
def api_create_job(payload: OptimizePayload) -> dict[str, Any]:
    cfg, lv = _to_config(payload)
    src, out = Path(cfg.src_path), Path(cfg.out_path)
    if not src.exists():
        raise _err(404, "not_found", f"Model path does not exist: {src}")
    if src.resolve() == out.resolve():
        raise _err(400, "same_path", "Output path must differ from input path")
    args, _ = _build_cli_args(cfg, lv)
    job = Job(
        job_id=uuid.uuid4().hex[:12],
        config=_jsonable(cfg.to_dict()),
        cli_command=_quote_command(args),
        input_size_mib=round(_path_size_bytes(src) / MIB, 2),
        level=lv,
    )
    with _JOBS_LOCK:
        _JOBS[job.job_id] = job
    if _GPU_LOCK.locked():
        job.log("[webui] queued behind a running optimization")
    threading.Thread(target=_run_job, args=(job, cfg), name=f"verifopt-job-{job.job_id}", daemon=True).start()
    return job.detail()


@app.get("/api/jobs")
def api_list_jobs() -> list[dict[str, Any]]:
    with _JOBS_LOCK:
        jobs = list(_JOBS.values())
    return [j.summary() for j in sorted(jobs, key=lambda j: j.created_at, reverse=True)]


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    return _get_job(job_id).detail()


def _iso(ts: float | None) -> str | None:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)) if ts else None


@app.get("/api/jobs/{job_id}/certificate")
def api_job_certificate(job_id: str) -> Response:
    job = _get_job(job_id)
    d = job.detail()
    if d["status"] != "succeeded" or d["result"] is None:
        raise _err(409, "job_not_completed", f"Job {job_id} has no certificate (status: {d['status']})")
    body = {
        "certificate_type": "verifopt_webui_job_certificate",
        "product_name": PRODUCT_NAME,
        "sdk_version": SDK_VERSION,
        "adopted_version": VERIFOPT_ADOPTED_VERSION,
        "adopted_label": VERIFOPT_ADOPTED_LABEL,
        "job_id": job_id,
        "status": d["status"],
        "created_at": _iso(d["created_at"]),
        "started_at": _iso(d["started_at"]),
        "finished_at": _iso(d["finished_at"]),
        "elapsed_s": d["elapsed_s"],
        "cli_command": d["cli_command"],
        "config": d["config"],
        "input_size_mib": d["input_size_mib"],
        "result": d["result"],
    }
    return Response(
        json.dumps(body, indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="verifopt_certificate_{job_id}.json"'},
    )


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str, request: Request) -> StreamingResponse:
    job = _get_job(job_id)
    last = request.headers.get("last-event-id", "")
    start = int(last) + 1 if last.isdigit() else 0

    async def stream():
        cursor, idle = start, 0.0
        while True:
            with job.lock:
                closed = job.closed
                batch = job.events[cursor:]
            if batch:
                idle = 0.0
                for ev in batch:
                    data = json.dumps(ev["data"], ensure_ascii=False, separators=(",", ":"))
                    yield f"id: {cursor}\nevent: {ev['type']}\ndata: {data}\n\n"
                    cursor += 1
                if batch[-1]["type"] in TERMINAL_EVENTS:
                    return
                continue
            if closed or await request.is_disconnected():
                return
            await asyncio.sleep(SSE_POLL_S)
            idle += SSE_POLL_S
            if idle >= SSE_KEEPALIVE_S:
                idle = 0.0
                yield ": keepalive\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict[str, Any]:
    job = _get_job(job_id)
    if not job.closed:
        job.cancel_requested = True
        job.cancel_event.set()
        job.log("[webui] cancellation requested (stops at the next pipeline checkpoint)")
    return job.summary()


# ---------------------------------------------------------------------------
# 12. Standalone verification
# ---------------------------------------------------------------------------
class VerifyPayload(BaseModel):
    src_path: str = Field(min_length=1)
    dst_path: str = Field(min_length=1)
    mode: str = "auto"
    spec_path: str | None = None
    vcert_path: str | None = None
    threads: int = Field(default=16, ge=1, le=512)


@app.post("/api/verify")
async def api_verify(payload: VerifyPayload) -> dict[str, Any]:
    try:
        res = await asyncio.to_thread(
            verify_model,
            payload.src_path.strip(),
            payload.dst_path.strip(),
            mode=payload.mode,
            spec_path=(payload.spec_path or "").strip() or None,
            vcert_path=(payload.vcert_path or "").strip() or None,
            threads=payload.threads,
        )
    except FileNotFoundError as exc:
        raise _err(404, "not_found", str(exc)) from exc
    except ValueError as exc:
        raise _err(400, "verify_invalid", str(exc)[:MAX_ERROR_CHARS]) from exc
    except (RuntimeError, OSError) as exc:
        raise _err(400, "verify_failed", f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]) from exc
    return _jsonable(res)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=f"VerifOpt WebUI ({VERIFOPT_ADOPTED_LABEL})")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes (development)")
    args = parser.parse_args(argv)

    import uvicorn

    if args.host not in _LOOPBACK_HOSTS and ALLOWED_HOSTS_ENV not in os.environ:
        os.environ[ALLOWED_HOSTS_ENV] = "*"
        print(
            f"[webui] WARNING: binding to {args.host} exposes filesystem browsing and model writes "
            "to that network without authentication.",
            file=sys.stderr,
        )
    if args.reload:
        uvicorn.run("server:app", host=args.host, port=args.port, reload=True,
                    app_dir=str(WEBUI_DIR), reload_dirs=[str(WEBUI_DIR)])
    else:
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
