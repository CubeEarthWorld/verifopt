"""
VerifOpt V13 — Universal Modality-Agnostic Strict IEEE-754 Kernel Library (`universal_kernels.py`).

Serves ANY modality (LLM, Diffusion Image DiT/UNet, Diffusion LM, 3DGS, robotics/geometry)
with zero GGUF dependency:
  1. `generic_block_quant_affine`  : multi-clip groupwise affine/symmetric quantization (bits in {2,3,4,5,6,8}, G in {16,32,64,128})
  2. `generic_block_ldlq_affine`   : 4-col Schur-LDLQ error-feedback quantization from inverse Cholesky U (with strict per-row H-gate)
  3. `generic_morton3d_keys`       : 63-bit 3D Morton (Z-order) space-filling curve keys
  4. `generic_quat_canonicalize`   : strict IEEE-754 unit-sphere normalization & double-cover canonicalization (q_w >= 0)
  5. `pack_uint_codes` / `unpack_uint_codes` : exact vectorized bit-packing for {2,3,4,5,6,8}-bit uint8 codes
  6. `universal_mckp_allocate`     : first-principles Graham-scan lower-hull + max-heap MCKP bit allocator

Loads `tools/verifopt_cuda.dll` (Windows) or `tools/verifopt_cuda.so` (Linux) with ABI >= 1200,
falling back transparently to bit-equivalent vectorized PyTorch on CPU/Linux.
"""
from __future__ import annotations

import ctypes
import heapq
import math
import os
import platform
from pathlib import Path
from typing import Any, Sequence

import torch

MIN_UNIVERSAL_ABI = 1200
VALID_BITS = (2, 3, 4, 5, 6, 8)
VALID_GROUP_SIZES = (16, 32, 64, 128)

USE_UNIVERSAL_CUDA: bool = os.environ.get("VERIFOPT_DISABLE_CUDA_FUSED", "0") != "1"

_LIB: ctypes.CDLL | None = None
_LIB_ATTEMPTED: bool = False
_LIB_ERROR: str | None = None
_LIB_PATH: Path | None = None
_LIB_ABI: int | None = None


def _default_lib_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    ext = ".dll" if platform.system() == "Windows" else ".so"
    return root / "tools" / f"verifopt_cuda{ext}"


def _configure_universal_signatures(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_int = ctypes.c_int

    lib.verifopt_cuda_version.argtypes = []
    lib.verifopt_cuda_version.restype = c_int

    lib.vopt_generic_block_quant_affine_f32.argtypes = [
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_vp,
    ]
    lib.vopt_generic_block_quant_affine_f32.restype = c_int

    lib.vopt_generic_block_ldlq_affine_f32.argtypes = [
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp,
        c_int, c_int, c_int, c_int, c_int, c_vp,
    ]
    lib.vopt_generic_block_ldlq_affine_f32.restype = c_int

    lib.vopt_generic_morton3d_u64.argtypes = [c_vp, c_vp, c_vp, c_vp, c_int, c_vp]
    lib.vopt_generic_morton3d_u64.restype = c_int

    lib.vopt_generic_quat_canonicalize_f32.argtypes = [c_vp, c_vp, c_int, c_vp]
    lib.vopt_generic_quat_canonicalize_f32.restype = c_int


def _ensure_loaded() -> ctypes.CDLL | None:
    global _LIB, _LIB_ATTEMPTED, _LIB_ERROR, _LIB_PATH, _LIB_ABI
    if _LIB_ATTEMPTED:
        return _LIB
    _LIB_ATTEMPTED = True
    p = _default_lib_path()
    _LIB_PATH = p
    if not p.exists():
        _LIB_ERROR = f"Library not found: {p}"
        return None
    try:
        if platform.system() == "Windows":
            cuda_path = os.environ.get("CUDA_PATH")
            if cuda_path:
                bin_dir = os.path.join(cuda_path, "bin")
                if os.path.isdir(bin_dir):
                    os.add_dll_directory(bin_dir)
        lib = ctypes.CDLL(str(p))
        _configure_universal_signatures(lib)
        ver = int(lib.verifopt_cuda_version())
        if ver < MIN_UNIVERSAL_ABI:
            _LIB_ERROR = f"ABI {ver} < required {MIN_UNIVERSAL_ABI}"
            return None
        _LIB = lib
        _LIB_ABI = ver
        return _LIB
    except Exception as exc:
        _LIB_ERROR = str(exc)
        return None


def universal_cuda_available(device: torch.device | str | None = None) -> bool:
    if not USE_UNIVERSAL_CUDA or not torch.cuda.is_available():
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    return _ensure_loaded() is not None


def universal_cuda_info() -> dict[str, Any]:
    lib = _ensure_loaded()
    return {
        "available": universal_cuda_available(),
        "lib_path": str(_LIB_PATH) if _LIB_PATH else None,
        "abi_version": _LIB_ABI if lib is not None else None,
        "error": _LIB_ERROR,
        "strict_ieee754": True,
    }


def _ptr(t: torch.Tensor | None) -> int:
    return int(t.data_ptr()) if t is not None else 0


def _stream(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _safe_f16_rt(x: torch.Tensor) -> torch.Tensor:
    y = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    return y.clamp(-65504.0, 65504.0).to(torch.float16).float()


# ---------------------------------------------------------------------------
# 1. Exact Vectorized Bit-Packing / Unpacking for {2, 3, 4, 5, 6, 8} bits
# ---------------------------------------------------------------------------
@torch.no_grad()
def pack_uint_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack uint8 codes in [0, 2^bits - 1] into a compact 1D uint8 tensor (exact bits/elem)."""
    if bits not in VALID_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {VALID_BITS}")
    flat = codes.reshape(-1).to(torch.uint8).contiguous()
    n = flat.numel()
    if bits == 8:
        return flat
    if bits == 4:
        pad = (-n) % 2
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        pairs = flat.view(-1, 2)
        return (pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)
    if bits == 2:
        pad = (-n) % 4
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        quads = flat.view(-1, 4)
        return (
            (quads[:, 0] & 0x03)
            | ((quads[:, 1] & 0x03) << 2)
            | ((quads[:, 2] & 0x03) << 4)
            | ((quads[:, 3] & 0x03) << 6)
        )
    if bits == 3:
        # 8 x 3-bit values -> 24 bits -> 3 uint8 bytes
        pad = (-n) % 8
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        g = flat.view(-1, 8).to(torch.int32) & 0x07
        v = (
            g[:, 0]
            | (g[:, 1] << 3)
            | (g[:, 2] << 6)
            | (g[:, 3] << 9)
            | (g[:, 4] << 12)
            | (g[:, 5] << 15)
            | (g[:, 6] << 18)
            | (g[:, 7] << 21)
        )
        out = torch.empty((v.shape[0], 3), device=flat.device, dtype=torch.uint8)
        out[:, 0] = (v & 0xFF).to(torch.uint8)
        out[:, 1] = ((v >> 8) & 0xFF).to(torch.uint8)
        out[:, 2] = ((v >> 16) & 0xFF).to(torch.uint8)
        return out.reshape(-1)
    if bits == 5:
        # 8 x 5-bit values -> 40 bits -> 5 uint8 bytes
        pad = (-n) % 8
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        g = flat.view(-1, 8).to(torch.int64) & 0x1F
        v = (
            g[:, 0]
            | (g[:, 1] << 5)
            | (g[:, 2] << 10)
            | (g[:, 3] << 15)
            | (g[:, 4] << 20)
            | (g[:, 5] << 25)
            | (g[:, 6] << 30)
            | (g[:, 7] << 35)
        )
        out = torch.empty((v.shape[0], 5), device=flat.device, dtype=torch.uint8)
        for b in range(5):
            out[:, b] = ((v >> (8 * b)) & 0xFF).to(torch.uint8)
        return out.reshape(-1)
    # bits == 6: 4 x 6-bit values -> 24 bits -> 3 uint8 bytes
    pad = (-n) % 4
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    g = flat.view(-1, 4).to(torch.int32) & 0x3F
    v = g[:, 0] | (g[:, 1] << 6) | (g[:, 2] << 12) | (g[:, 3] << 18)
    out = torch.empty((v.shape[0], 3), device=flat.device, dtype=torch.uint8)
    out[:, 0] = (v & 0xFF).to(torch.uint8)
    out[:, 1] = ((v >> 8) & 0xFF).to(torch.uint8)
    out[:, 2] = ((v >> 16) & 0xFF).to(torch.uint8)
    return out.reshape(-1)


@torch.no_grad()
def unpack_uint_codes(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    """Unpack 1D uint8 packed tensor back to `numel` uint8 codes in [0, 2^bits - 1]."""
    if bits not in VALID_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {VALID_BITS}")
    p = packed.reshape(-1).to(torch.uint8).contiguous()
    if bits == 8:
        return p[:numel]
    if bits == 4:
        out = torch.empty((p.numel(), 2), device=p.device, dtype=torch.uint8)
        out[:, 0] = p & 0x0F
        out[:, 1] = (p >> 4) & 0x0F
        return out.reshape(-1)[:numel]
    if bits == 2:
        out = torch.empty((p.numel(), 4), device=p.device, dtype=torch.uint8)
        out[:, 0] = p & 0x03
        out[:, 1] = (p >> 2) & 0x03
        out[:, 2] = (p >> 4) & 0x03
        out[:, 3] = (p >> 6) & 0x03
        return out.reshape(-1)[:numel]
    if bits == 3:
        b = p.view(-1, 3).to(torch.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        out = torch.empty((b.shape[0], 8), device=p.device, dtype=torch.uint8)
        for k in range(8):
            out[:, k] = ((v >> (3 * k)) & 0x07).to(torch.uint8)
        return out.reshape(-1)[:numel]
    if bits == 5:
        b = p.view(-1, 5).to(torch.int64)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24) | (b[:, 4] << 32)
        out = torch.empty((b.shape[0], 8), device=p.device, dtype=torch.uint8)
        for k in range(8):
            out[:, k] = ((v >> (5 * k)) & 0x1F).to(torch.uint8)
        return out.reshape(-1)[:numel]
    # bits == 6
    b = p.view(-1, 3).to(torch.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    out = torch.empty((b.shape[0], 4), device=p.device, dtype=torch.uint8)
    for k in range(4):
        out[:, k] = ((v >> (6 * k)) & 0x3F).to(torch.uint8)
    return out.reshape(-1)[:numel]


@torch.no_grad()
def dequantize_block_affine(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    bits: int,
    group_size: int,
    symmetric: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize uint8 groupwise codes `(..., N)` with scales/zeros `(..., n_g)` back to float (zero-copy broadcast)."""
    orig_shape = codes.shape
    N = orig_shape[-1]
    M = codes.numel() // N
    n_g = (N + group_size - 1) // group_size
    if N % group_size == 0:
        c_blk = codes.reshape(M, n_g, group_size).float()
        s_blk = scales.reshape(M, n_g, 1).float()
        if symmetric:
            qmax_s = float((1 << (bits - 1)) - 1)
            out = s_blk * (c_blk - qmax_s)
        else:
            assert zeros is not None
            z_blk = zeros.reshape(M, n_g, 1).float()
            out = s_blk * c_blk + z_blk
        return out.reshape(orig_shape).to(out_dtype)
    c2 = codes.reshape(M, N).float()
    s_exp = scales.reshape(M, n_g, 1).float().expand(M, n_g, group_size).reshape(M, n_g * group_size)[:, :N]
    if symmetric:
        qmax_s = float((1 << (bits - 1)) - 1)
        out = s_exp * (c2 - qmax_s)
    else:
        assert zeros is not None
        z_exp = zeros.reshape(M, n_g, 1).float().expand(M, n_g, group_size).reshape(M, n_g * group_size)[:, :N]
        out = s_exp * c2 + z_exp
    return out.reshape(orig_shape).to(out_dtype)


# ---------------------------------------------------------------------------
# 2. Universal Primitive A: Generic Groupwise Affine/Symmetric Block Quantizer
# ---------------------------------------------------------------------------
def _pad_last_dim_edge(w2d: torch.Tensor, group_size: int, imp: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    M, N = w2d.shape
    pad = (-N) % group_size
    if pad == 0:
        return w2d, imp, 0
    # Edge-repeat last column so min/max/amax of partial tail group are 100% invariant
    tail = w2d[:, -1:].expand(M, pad)
    w_pad = torch.cat([w2d, tail], dim=1).contiguous()
    if imp is not None:
        imp_pad = torch.cat([imp.reshape(N), torch.full((pad,), 1e-12, device=w2d.device, dtype=torch.float32)], dim=0)
    else:
        imp_pad = torch.cat(
            [torch.ones(N, device=w2d.device, dtype=torch.float32), torch.full((pad,), 1e-12, device=w2d.device, dtype=torch.float32)],
            dim=0,
        )
    return w_pad, imp_pad, pad


@torch.no_grad()
def _block_quant_pytorch(
    w_grp: torch.Tensor,      # (N_groups, G) fp32
    imp_row: torch.Tensor | None,  # (n_g_row, G) fp32 or None
    n_g_row: int,
    bits: int,
    symmetric: bool,
    clip_ratios: Sequence[float],
    fp16_scales: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N_groups, G = w_grp.shape
    dev = w_grp.device
    if imp_row is not None:
        n_rows = N_groups // n_g_row
        imp = imp_row.clamp(min=1e-12).unsqueeze(0).expand(n_rows, n_g_row, G).reshape(N_groups, G)
    else:
        imp = None

    g_min = w_grp.amin(dim=-1)
    g_max = w_grp.amax(dim=-1)
    g_amax = w_grp.abs().amax(dim=-1)

    qmax_u = float((1 << bits) - 1)
    qmax_ut = torch.tensor(qmax_u, device=dev, dtype=torch.float32)
    qmax_s = (1 << (bits - 1)) - 1
    qmax_sf = float(qmax_s)
    qmax_st = torch.tensor(qmax_sf, device=dev, dtype=torch.float32)
    one_t = torch.tensor(1.0, device=dev, dtype=torch.float32)

    best_err = torch.full((N_groups,), float("inf"), device=dev, dtype=torch.float32)
    best_sc = torch.zeros((N_groups,), device=dev, dtype=torch.float32)
    best_zp = torch.zeros((N_groups,), device=dev, dtype=torch.float32)
    best_codes = torch.zeros((N_groups, G), device=dev, dtype=torch.uint8)
    best_wh = torch.zeros((N_groups, G), device=dev, dtype=torch.float32)

    ratios = list(clip_ratios) if clip_ratios else [1.0]
    for ci, r_val in enumerate(ratios):
        r = float(r_val)
        if symmetric:
            sc_raw = torch.div(g_amax * r, qmax_st)
            sc = _safe_f16_rt(sc_raw) if fp16_scales else sc_raw
            zp = torch.zeros_like(sc)
            pos = sc > 1e-30
            inv_sc = torch.where(pos, torch.div(one_t, sc.clamp(min=1e-30)), torch.zeros_like(sc))
            qs = torch.round(w_grp * inv_sc.unsqueeze(-1)).clamp(-qmax_sf, qmax_sf)
            qs = torch.where(pos.unsqueeze(-1), qs, torch.zeros_like(qs))
            codes = (qs.to(torch.int32) + qmax_s).to(torch.uint8)
            wh = sc.unsqueeze(-1) * qs
        else:
            if r < 1.0:
                mid = 0.5 * (g_min + g_max)
                half = (0.5 * (g_max - g_min)) * r
                lo = mid - half
                hi = mid + half
            else:
                lo = g_min
                hi = g_max
            sc_raw = torch.div(hi - lo, qmax_ut)
            sc = _safe_f16_rt(sc_raw) if fp16_scales else sc_raw
            zp = _safe_f16_rt(lo) if fp16_scales else lo
            pos = sc > 1e-30
            inv_sc = torch.where(pos, torch.div(one_t, sc.clamp(min=1e-30)), torch.zeros_like(sc))
            qf = torch.round((w_grp - zp.unsqueeze(-1)) * inv_sc.unsqueeze(-1)).clamp(0.0, qmax_u)
            qf = torch.where(pos.unsqueeze(-1), qf, torch.zeros_like(qf))
            codes = qf.to(torch.uint8)
            wh = torch.where(pos.unsqueeze(-1), sc.unsqueeze(-1) * qf + zp.unsqueeze(-1), zp.unsqueeze(-1))

        diff = w_grp - wh
        sq = diff * diff
        err = (sq * imp).sum(dim=-1) if imp is not None else sq.sum(dim=-1)
        better = torch.ones((N_groups,), device=dev, dtype=torch.bool) if ci == 0 else (err < best_err)
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better, sc, best_sc)
        best_zp = torch.where(better, zp, best_zp)
        best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
        best_wh = torch.where(better.unsqueeze(-1), wh, best_wh)

    return best_codes, best_sc, best_zp, best_wh


@torch.no_grad()
def generic_block_quant_affine(
    W: torch.Tensor,
    bits: int,
    group_size: int = 64,
    symmetric: bool = False,
    clip_grid: Sequence[float] = (0.88, 0.94, 1.0),
    imp: torch.Tensor | None = None,
    fp16_scales: bool = True,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Universal groupwise affine/symmetric block quantizer with multi-clip MSE search.
    Returns `(q_codes: uint8 W.shape, scales: (*W.shape[:-1], n_g), zeros: (*W.shape[:-1], n_g), W_deq: fp32 W.shape, mse: float)`.
    """
    if bits not in VALID_BITS:
        raise ValueError(f"bits must be in {VALID_BITS}, got {bits}")
    if group_size not in VALID_GROUP_SIZES:
        raise ValueError(f"group_size must be in {VALID_GROUP_SIZES}, got {group_size}")

    orig_shape = W.shape
    N = orig_shape[-1]
    M = W.numel() // N
    dev = W.device
    w2d = W.reshape(M, N).contiguous().float()
    imp_f = imp.to(device=dev, dtype=torch.float32).reshape(N) if imp is not None else None
    w_pad, imp_pad, pad = _pad_last_dim_edge(w2d, group_size, imp_f)
    N_pad = w_pad.shape[1]
    n_g_row = N_pad // group_size
    N_groups = M * n_g_row
    w_grp = w_pad.reshape(N_groups, group_size).contiguous()
    imp_row = imp_pad.reshape(n_g_row, group_size).contiguous() if imp_pad is not None else None

    use_cuda = (not force_pytorch) and universal_cuda_available(dev)
    if use_cuda:
        lib = _ensure_loaded()
        assert lib is not None
        clips_t = torch.tensor(list(clip_grid) if clip_grid else [1.0], device=dev, dtype=torch.float32).contiguous()
        codes_g = torch.empty((N_groups, group_size), device=dev, dtype=torch.uint8)
        scales_g = torch.empty((N_groups,), device=dev, dtype=torch.float32)
        zeros_g = torch.empty((N_groups,), device=dev, dtype=torch.float32)
        wh_g = torch.empty((N_groups, group_size), device=dev, dtype=torch.float32)
        rc = int(lib.vopt_generic_block_quant_affine_f32(
            _ptr(w_grp), _ptr(imp_row), _ptr(clips_t),
            _ptr(codes_g), _ptr(scales_g), _ptr(zeros_g), _ptr(wh_g),
            N_groups, n_g_row, group_size, bits, int(bool(symmetric)), int(bool(fp16_scales)),
            int(clips_t.numel()), _stream(dev),
        ))
        if rc != 0:
            raise RuntimeError(f"vopt_generic_block_quant_affine_f32 failed with error {rc}")
    else:
        codes_g, scales_g, zeros_g, wh_g = _block_quant_pytorch(
            w_grp, imp_row, n_g_row, bits, symmetric, clip_grid, fp16_scales
        )

    codes_out = codes_g.reshape(M, N_pad)[:, :N].contiguous().reshape(orig_shape)
    wh_out = wh_g.reshape(M, N_pad)[:, :N].contiguous().reshape(orig_shape)
    scale_shape = (*orig_shape[:-1], n_g_row)
    scales_out = scales_g.reshape(scale_shape)
    zeros_out = zeros_g.reshape(scale_shape)
    if fp16_scales:
        scales_out = scales_out.to(torch.float16)
        zeros_out = zeros_out.to(torch.float16)

    mse = float(((w2d - wh_out.reshape(M, N)) ** 2).mean().item())
    return codes_out, scales_out, zeros_out, wh_out, mse


# ---------------------------------------------------------------------------
# 3. Universal Primitive B: Generic 4-Col Schur-LDLQ Error-Feedback Quantizer
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_hessian_u_inv(
    H: torch.Tensor,
    damp_beta: float = 0.01,
    max_kappa: float = 2000.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Compute numerically stable upper-triangular inverse Cholesky U (U^T U = H_lam^{-1})
    using exact Reversed Cholesky (J H J = L L^T -> U = J L^{-1} J) with automatic
    condition-number clamping kappa(H_lam) <= max_kappa!
    Returns `(U: fp32 (N, N), dead: bool (N,), lam_used: float)`.
    """
    dev = H.device
    N = H.shape[0]
    H_sym = 0.5 * (H.float() + H.float().T)
    diag = H_sym.diagonal()
    dead = diag <= 1e-12
    H_work = H_sym.clone()
    if bool(dead.any().item()):
        H_work[dead, :] = 0.0
        H_work[:, dead] = 0.0
        H_work[dead, dead] = 1.0

    # Enforce kappa <= max_kappa via Gershgorin / spectral-norm upper bound
    active_diag = H_work.diagonal()
    mean_d = float(active_diag.mean().clamp(min=1e-12).item())
    # Power-iteration estimate of lambda_max (10 steps, exact upper scale)
    v = torch.ones((N, 1), device=dev, dtype=torch.float32) / math.sqrt(max(N, 1))
    for _ in range(10):
        v = H_work @ v
        nrm = float(v.norm().item())
        if nrm > 1e-12:
            v = v / nrm
    lam_max = float((v.T @ (H_work @ v)).item())
    lam_kappa = max(lam_max / max(max_kappa - 1.0, 1.0), 0.0)
    lam = max(damp_beta * mean_d, lam_kappa, 1e-8)

    eye = torch.eye(N, device=dev, dtype=torch.float32)
    idx_rev = torch.arange(N - 1, -1, -1, device=dev)
    for scale_mult in (1.0, 2.0, 5.0, 15.0, 50.0, 200.0):
        lam_try = lam * scale_mult
        H_reg = H_work + lam_try * eye
        H_rev = H_reg.index_select(0, idx_rev).index_select(1, idx_rev)
        L_rev, info = torch.linalg.cholesky_ex(H_rev)
        if int(info.item()) == 0:
            L_inv = torch.linalg.solve_triangular(L_rev, eye, upper=False)
            U = L_inv.index_select(0, idx_rev).index_select(1, idx_rev).contiguous()
            if torch.isfinite(U).all():
                return U, dead, lam_try
    # Fallback diagonal U
    d_inv = torch.rsqrt(H_work.diagonal().clamp(min=1e-8))
    return torch.diag(d_inv), dead, lam * 200.0


@torch.no_grad()
def block_ldlq_tile_raw(
    W_tile: torch.Tensor,      # (M, B) fp32
    U_block: torch.Tensor,     # (B, B) fp32 upper-triangular
    scales: torch.Tensor,      # (M, n_g) fp32
    zeros: torch.Tensor,       # (M, n_g) fp32
    bits: int,
    group_size: int,
    symmetric: bool = False,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-level 4-col Schur-LDLQ tile kernel (B <= 256, B % 4 == 0, B % group_size == 0)."""
    M, B = W_tile.shape
    dev = W_tile.device
    W_c = W_tile.contiguous().float()
    U_c = U_block.contiguous().float()
    sc_c = scales.contiguous().float()
    zp_c = zeros.contiguous().float()

    use_cuda = (not force_pytorch) and universal_cuda_available(dev)
    if use_cuda:
        lib = _ensure_loaded()
        assert lib is not None
        codes_out = torch.empty((M, B), device=dev, dtype=torch.uint8)
        wh_out = torch.empty((M, B), device=dev, dtype=torch.float32)
        rc = int(lib.vopt_generic_block_ldlq_affine_f32(
            _ptr(W_c), _ptr(U_c), _ptr(sc_c), _ptr(zp_c),
            _ptr(codes_out), _ptr(wh_out),
            M, B, group_size, bits, int(bool(symmetric)), _stream(dev),
        ))
        if rc != 0:
            raise RuntimeError(f"vopt_generic_block_ldlq_affine_f32 failed with error {rc}")
        return codes_out, wh_out

    # Exact PyTorch 4-col Schur-LDLQ fallback matching CUDA kernel IEEE-754 ops
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        W = W_c.clone()
        codes = torch.empty((M, B), device=dev, dtype=torch.uint8)
        wh = torch.empty((M, B), device=dev, dtype=torch.float32)
        qmax_u = float((1 << bits) - 1)
        qmax_s = (1 << (bits - 1)) - 1
        qmax_sf = float(qmax_s)

        for j0 in range(0, B, 4):
            j1 = j0 + 4
            g_idx = j0 // group_size
            sc = sc_c[:, g_idx : g_idx + 1]
            zp = zp_c[:, g_idx : g_idx + 1]
            wb = W[:, j0:j1]
            pos = sc > 1e-30
            inv_sc = torch.where(pos, 1.0 / sc.clamp(min=1e-30), torch.zeros_like(sc))
            if symmetric:
                qs = torch.round(wb * inv_sc).clamp(-qmax_sf, qmax_sf)
                qs = torch.where(pos, qs, torch.zeros_like(qs))
                c_blk = (qs.to(torch.int32) + qmax_s).to(torch.uint8)
                q_blk = sc * qs
            else:
                qf = torch.round((wb - zp) * inv_sc).clamp(0.0, qmax_u)
                qf = torch.where(pos, qf, torch.zeros_like(qf))
                c_blk = qf.to(torch.uint8)
                q_blk = torch.where(pos, sc * qf + zp, zp)
            codes[:, j0:j1] = c_blk
            wh[:, j0:j1] = q_blk

            if j1 < B:
                r = wb - q_blk
                U4 = U_c[j0:j1, j0:j1]
                x0 = torch.where(U4[0, 0].abs() > 1e-30, r[:, 0] / U4[0, 0], torch.zeros_like(r[:, 0]))
                x1 = torch.where(U4[1, 1].abs() > 1e-30, (r[:, 1] - x0 * U4[0, 1]) / U4[1, 1], torch.zeros_like(r[:, 1]))
                x2 = torch.where(
                    U4[2, 2].abs() > 1e-30,
                    (r[:, 2] - x0 * U4[0, 2] - x1 * U4[1, 2]) / U4[2, 2],
                    torch.zeros_like(r[:, 2]),
                )
                x3 = torch.where(
                    U4[3, 3].abs() > 1e-30,
                    (r[:, 3] - x0 * U4[0, 3] - x1 * U4[1, 3] - x2 * U4[2, 3]) / U4[3, 3],
                    torch.zeros_like(r[:, 3]),
                )
                U_tail = U_c[j0:j1, j1:]
                acc = (
                    x0.unsqueeze(1) * U_tail[0:1, :]
                    + x1.unsqueeze(1) * U_tail[1:2, :]
                    + x2.unsqueeze(1) * U_tail[2:3, :]
                    + x3.unsqueeze(1) * U_tail[3:4, :]
                )
                W[:, j1:] = W[:, j1:] - acc
        return codes, wh
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def generic_block_ldlq_affine(
    W: torch.Tensor,
    U: torch.Tensor,
    bits: int,
    group_size: int = 64,
    symmetric: bool = False,
    clip_grid: Sequence[float] = (0.88, 0.94, 1.0),
    H: torch.Tensor | None = None,
    fp16_scales: bool = True,
    force_pytorch: bool = False,
    monotonic_gate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Universal 4-col Schur-LDLQ error-feedback block quantization for ANY matrix W (M, N)
    given upper-triangular inverse Cholesky U (N, N) (U^T U = H_lam^{-1}).
    Includes strict per-row Hessian monotonicity gate against multi-clip RTN.
    Returns `(q_codes: uint8 (M,N), scales: (M,n_g), zeros: (M,n_g), W_deq: fp32 (M,N), h_loss: float)`.
    """
    orig_shape = W.shape
    N = orig_shape[-1]
    M = W.numel() // N
    dev = W.device
    w2d = W.reshape(M, N).contiguous().float()
    U_f = U.to(device=dev, dtype=torch.float32).contiguous()
    H_f = (0.5 * (H.to(device=dev, dtype=torch.float32) + H.to(device=dev, dtype=torch.float32).T)) if H is not None else None

    pad = (-N) % group_size
    N_pad = N + pad
    if pad > 0:
        w_pad = torch.cat([w2d, w2d[:, -1:].expand(M, pad)], dim=1).contiguous()
        U_pad = torch.eye(N_pad, device=dev, dtype=torch.float32)
        U_pad[:N, :N] = U_f
    else:
        w_pad = w2d
        U_pad = U_f

    # Importance for initial scale fit and RTN baseline
    if H_f is not None:
        imp_full = H_f.diagonal().clamp(min=1e-12)
    else:
        u_diag_inv = 1.0 / U_f.diagonal().abs().clamp(min=1e-12)
        imp_full = (u_diag_inv * u_diag_inv).clamp(min=1e-12)
    if pad > 0:
        imp_pad = torch.cat([imp_full, torch.full((pad,), 1e-12, device=dev, dtype=torch.float32)], dim=0)
    else:
        imp_pad = imp_full

    # RTN baseline for strict per-row monotonicity gate
    rtn_codes, rtn_sc, rtn_zp, rtn_wh, _ = generic_block_quant_affine(
        w2d, bits=bits, group_size=group_size, symmetric=symmetric,
        clip_grid=clip_grid, imp=imp_full, fp16_scales=fp16_scales, force_pytorch=force_pytorch,
    )

    tile_max = (256 // group_size) * group_size
    W_work = w_pad.clone()
    codes_tiles: list[torch.Tensor] = []
    sc_tiles: list[torch.Tensor] = []
    zp_tiles: list[torch.Tensor] = []
    wh_tiles: list[torch.Tensor] = []

    for c0 in range(0, N_pad, tile_max):
        c1 = min(c0 + tile_max, N_pad)
        B = c1 - c0
        W_pre = W_work[:, c0:c1].contiguous()
        U_SS = U_pad[c0:c1, c0:c1].contiguous()
        eye_B = torch.eye(B, device=dev, dtype=torch.float32)
        U_inv = torch.linalg.solve_triangular(U_SS, eye_B, upper=True)
        imp_s = (U_inv * U_inv).sum(dim=1).clamp(min=1e-12)
        if c1 > N:
            imp_s[N - c0 :] = 1e-12

        _, sc_s, zp_s, _, _ = generic_block_quant_affine(
            W_pre, bits=bits, group_size=group_size, symmetric=symmetric,
            clip_grid=clip_grid, imp=imp_s, fp16_scales=fp16_scales, force_pytorch=force_pytorch,
        )
        sc_f = sc_s.float()
        zp_f = zp_s.float()
        c_s, wh_s = block_ldlq_tile_raw(
            W_pre, U_SS, sc_f, zp_f, bits=bits, group_size=group_size,
            symmetric=symmetric, force_pytorch=force_pytorch,
        )
        codes_tiles.append(c_s)
        sc_tiles.append(sc_s)
        zp_tiles.append(zp_s)
        wh_tiles.append(wh_s)

        if c1 < N_pad:
            E_disk = torch.linalg.solve_triangular(U_SS, W_pre - wh_s, upper=True, left=False)
            W_work[:, c1:].addmm_(E_disk, U_pad[c0:c1, c1:], alpha=-1.0)

    ldlq_codes = torch.cat(codes_tiles, dim=1)[:, :N].contiguous()
    ldlq_sc = torch.cat(sc_tiles, dim=1).contiguous()
    ldlq_zp = torch.cat(zp_tiles, dim=1).contiguous()
    ldlq_wh = torch.cat(wh_tiles, dim=1)[:, :N].contiguous()

    def _row_h_loss(w_hat: torch.Tensor) -> torch.Tensor:
        diff = w2d - w_hat
        if H_f is not None:
            return ((diff @ H_f) * diff).sum(dim=-1)
        e = torch.linalg.solve_triangular(U_f, diff, upper=True, left=False)
        return (e * e).sum(dim=-1)

    row_loss_ldlq = _row_h_loss(ldlq_wh)
    if monotonic_gate:
        row_loss_rtn = _row_h_loss(rtn_wh)
        use_ldlq = torch.isfinite(row_loss_ldlq) & (row_loss_ldlq <= row_loss_rtn)
        final_codes = torch.where(use_ldlq.unsqueeze(-1), ldlq_codes, rtn_codes)
        final_sc = torch.where(use_ldlq.unsqueeze(-1), ldlq_sc, rtn_sc)
        final_zp = torch.where(use_ldlq.unsqueeze(-1), ldlq_zp, rtn_zp)
        final_wh = torch.where(use_ldlq.unsqueeze(-1), ldlq_wh, rtn_wh)
        final_loss = float(torch.where(use_ldlq, row_loss_ldlq, row_loss_rtn).sum().item())
    else:
        final_codes, final_sc, final_zp, final_wh = ldlq_codes, ldlq_sc, ldlq_zp, ldlq_wh
        final_loss = float(row_loss_ldlq.sum().item())

    n_g = N_pad // group_size
    scale_shape = (*orig_shape[:-1], n_g)
    return (
        final_codes.reshape(orig_shape),
        final_sc.reshape(scale_shape),
        final_zp.reshape(scale_shape),
        final_wh.reshape(orig_shape),
        final_loss,
    )


# ---------------------------------------------------------------------------
# 4. Universal Primitive C: 63-Bit 3D Morton (Z-Order) Keys
# ---------------------------------------------------------------------------
def _split_by_3_torch(x: torch.Tensor) -> torch.Tensor:
    x = x & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    x = (x | (x << 2)) & 0x1249249249249249
    return x


@torch.no_grad()
def generic_morton3d_keys(
    xyz: torch.Tensor,
    min_xyz: torch.Tensor | None = None,
    max_xyz: torch.Tensor | None = None,
    already_normalized: bool = False,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """
    Compute 63-bit 3D Morton (Z-order) space-filling keys from 3D coordinates `(N, 3)`.
    Returns `int64` tensor of shape `(N,)` with bit-63 == 0 (identical bit pattern to `uint64`
    and directly sortable with `torch.argsort`).
    """
    assert xyz.ndim == 2 and xyz.shape[1] == 3, f"Expected (N, 3), got {tuple(xyz.shape)}"
    N = xyz.shape[0]
    dev = xyz.device
    xyz_c = xyz.contiguous().float()
    if N == 0:
        return torch.empty((0,), device=dev, dtype=torch.int64)

    if already_normalized:
        mn_t = None
        inv_t = None
    else:
        mn_t = (min_xyz.to(device=dev, dtype=torch.float32).reshape(3) if min_xyz is not None else xyz_c.amin(dim=0)).contiguous()
        mx_t = (max_xyz.to(device=dev, dtype=torch.float32).reshape(3) if max_xyz is not None else xyz_c.amax(dim=0)).contiguous()
        span = mx_t - mn_t
        inv_t = torch.where(span > 1e-12, 1.0 / span.clamp(min=1e-12), torch.zeros_like(span)).contiguous()

    use_cuda = (not force_pytorch) and universal_cuda_available(dev)
    if use_cuda:
        lib = _ensure_loaded()
        assert lib is not None
        keys_out = torch.empty((N,), device=dev, dtype=torch.int64)
        rc = int(lib.vopt_generic_morton3d_u64(
            _ptr(xyz_c), _ptr(mn_t), _ptr(inv_t), _ptr(keys_out), N, _stream(dev)
        ))
        if rc != 0:
            raise RuntimeError(f"vopt_generic_morton3d_u64 failed with error {rc}")
        return keys_out

    u = xyz_c if (mn_t is None or inv_t is None) else ((xyz_c - mn_t.unsqueeze(0)) * inv_t.unsqueeze(0))
    u = torch.where(torch.isfinite(u), u.clamp(0.0, 1.0), torch.zeros_like(u))
    q = torch.round(u * 2097151.0).clamp(0.0, 2097151.0).to(torch.int64)
    return _split_by_3_torch(q[:, 0]) | (_split_by_3_torch(q[:, 1]) << 1) | (_split_by_3_torch(q[:, 2]) << 2)


# ---------------------------------------------------------------------------
# 5. Universal Primitive D: Strict IEEE-754 Quaternion Canonicalization
# ---------------------------------------------------------------------------
@torch.no_grad()
def generic_quat_canonicalize(
    quats: torch.Tensor,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """
    Strict IEEE-754 unit-sphere normalization & double-cover canonicalization:
        q -> sign(q_w) * q / ||q||_2  with q_w >= 0,  and ||q|| == 0 -> (1, 0, 0, 0).
    Supports `(..., 4)` in `(w, x, y, z)` layout.
    """
    assert quats.shape[-1] == 4, f"Expected last dim 4, got {tuple(quats.shape)}"
    orig_shape = quats.shape
    N = quats.numel() // 4
    dev = quats.device
    q2d = quats.reshape(N, 4).contiguous().float()
    if N == 0:
        return q2d.reshape(orig_shape)

    use_cuda = (not force_pytorch) and universal_cuda_available(dev)
    if use_cuda:
        lib = _ensure_loaded()
        assert lib is not None
        out = torch.empty((N, 4), device=dev, dtype=torch.float32)
        rc = int(lib.vopt_generic_quat_canonicalize_f32(_ptr(q2d), _ptr(out), N, _stream(dev)))
        if rc != 0:
            raise RuntimeError(f"vopt_generic_quat_canonicalize_f32 failed with error {rc}")
        return out.reshape(orig_shape)

    w, x, y, z = q2d[:, 0], q2d[:, 1], q2d[:, 2], q2d[:, 3]
    n2 = (w * w + x * x) + (y * y + z * z)
    valid = torch.isfinite(n2) & (n2 > 1e-24)
    inv_n = torch.where(valid, 1.0 / torch.sqrt(n2.clamp(min=1e-24)), torch.zeros_like(n2))
    sgn = torch.where(w < 0.0, -1.0, 1.0)
    scale = sgn * inv_n
    nw = torch.where(valid, w * scale, torch.ones_like(w))
    nx = torch.where(valid, x * scale, torch.zeros_like(x))
    ny = torch.where(valid, y * scale, torch.zeros_like(y))
    nz = torch.where(valid, z * scale, torch.zeros_like(z))
    nw = torch.where(nw == 0.0, torch.zeros_like(nw), nw)
    return torch.stack([nw, nx, ny, nz], dim=-1).reshape(orig_shape)


# ---------------------------------------------------------------------------
# 6. Universal First-Principles Graham-Scan + Max-Heap MCKP Bit Allocator
# ---------------------------------------------------------------------------
def _lower_convex_hull(pts: list[tuple[Any, float, float]]) -> list[tuple[Any, float, float]]:
    """
    pts: list of (option_id, total_bits, distortion).
    Returns strictly increasing cost, strictly decreasing distortion lower convex hull.
    """
    # Deduplicate same cost keeping strictly minimal distortion
    pts_sorted = sorted(pts, key=lambda p: (p[1], p[2]))
    monotone: list[tuple[Any, float, float]] = []
    for p in pts_sorted:
        if monotone and abs(p[1] - monotone[-1][1]) <= 1e-12:
            if p[2] < monotone[-1][2]:
                monotone[-1] = p
            continue
        if monotone and p[2] >= monotone[-1][2]:
            continue  # Strictly dominated (higher cost, no lower error)
        monotone.append(p)

    hull: list[tuple[Any, float, float]] = []
    for p in monotone:
        while len(hull) >= 2:
            _, x1, y1 = hull[-2]
            _, x2, y2 = hull[-1]
            _, x3, y3 = p
            # Slope (y2-y1)/(x2-x1) <= (y3-y2)/(x3-x2) means p2 is above or collinear with segment p1-p3
            if (y2 - y1) * (x3 - x2) >= (y3 - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def universal_mckp_allocate(
    items: list[dict[str, Any]],
    target_avg_bits: float,
    min_bits_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Pure first-principles convex-hull + O(N log N) active-edge max-heap MCKP allocator.
    Usable across LLM, Diffusion Image, Diffusion LM, and 3DGS without modality-specific hacks!

    Each item dict:
      {
        "name": str,
        "n_params": int,
        "candidates": [(option_id, eff_bits_per_param, weighted_distortion), ...]
      }
    Returns dict with:
      "choices": {name: option_id}, "chosen_bits": {name: eff_bits},
      "achieved_avg_bits": float, "total_distortion": float, "infeasible_clamped": bool.
    """
    min_map = min_bits_map or {}
    total_params = sum(int(it["n_params"]) for it in items)
    if total_params <= 0:
        return {"choices": {}, "chosen_bits": {}, "achieved_avg_bits": 0.0, "total_distortion": 0.0, "infeasible_clamped": False}

    budget_bits = float(target_avg_bits) * float(total_params)
    hulls: list[list[tuple[Any, float, float]]] = []
    names: list[str] = []
    n_params_list: list[int] = []

    for it in items:
        name = str(it["name"])
        np_i = int(it["n_params"])
        min_b = float(min_map.get(name, 0.0))
        cands = [c for c in it["candidates"] if float(c[1]) >= min_b - 1e-9]
        if not cands:
            cands = [max(it["candidates"], key=lambda c: float(c[1]))]
        pts = [(c[0], float(c[1]) * float(np_i), float(c[2])) for c in cands]
        hull = _lower_convex_hull(pts)
        hulls.append(hull)
        names.append(name)
        n_params_list.append(np_i)

    idx = [0] * len(items)
    cur_bits = sum(h[0][1] for h in hulls)
    infeasible_clamped = cur_bits > budget_bits + 1e-6

    # Max-heap via negative marginal gain -(delta_err / delta_bits)
    heap: list[tuple[float, int, int]] = []
    for i, h in enumerate(hulls):
        if len(h) > 1:
            db = h[1][1] - h[0][1]
            de = h[0][2] - h[1][2]  # > 0
            slope = de / max(db, 1e-12)
            heapq.heappush(heap, (-slope, i, 0))

    while heap and not infeasible_clamped:
        neg_slope, i, k = heapq.heappop(heap)
        if idx[i] != k:
            continue
        h = hulls[i]
        db = h[k + 1][1] - h[k][1]
        if cur_bits + db <= budget_bits + 1e-6:
            idx[i] = k + 1
            cur_bits += db
            if k + 2 < len(h):
                db2 = h[k + 2][1] - h[k + 1][1]
                de2 = h[k + 1][2] - h[k + 2][2]
                heapq.heappush(heap, (-(de2 / max(db2, 1e-12)), i, k + 1))

    choices: dict[str, Any] = {}
    chosen_bits: dict[str, float] = {}
    total_dist = 0.0
    for i, name in enumerate(names):
        opt_id, b_tot, err = hulls[i][idx[i]]
        choices[name] = opt_id
        chosen_bits[name] = b_tot / max(float(n_params_list[i]), 1.0)
        total_dist += err

    return {
        "choices": choices,
        "chosen_bits": chosen_bits,
        "achieved_avg_bits": cur_bits / float(total_params),
        "total_distortion": total_dist,
        "infeasible_clamped": infeasible_clamped,
    }
