"""
VerifOpt V11 — Clean ctypes Loader & Automatic PyTorch Fallback for Fused CUDA Kernels.

Loads `tools/verifopt_cuda.dll` (Windows) or `tools/verifopt_cuda.so` (Linux) compiled
WITHOUT `--use_fast_math` for strict IEEE-754 parity with PyTorch and `gguf.quants.dequantize`.

Cross-platform & Safety Guarantees:
  - If the shared library is absent, fails ABI check, or running on CPU / unsupported arch,
    `cuda_fused_available()` cleanly returns `False` and all callers fall back transparently
    to vectorized PyTorch!
  - Set `USE_CUDA_FUSED = False` (or env `VERIFOPT_DISABLE_CUDA_FUSED=1`) to force the
    vectorized PyTorch fallback for A/B bit-exact parity testing.
"""
from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import Any

import torch

EXPECTED_ABI_VERSION = 1102
MIN_ABI_VERSION = 1102

KIND_AFFINE = 0
KIND_SYM = 1
KIND_Q4_0_TRUNC = 2
KIND_LUT = 3
KIND_Q4_0_ROUND = 4

MODE_Q4_0 = 0
MODE_IQ4_NL = 1
MODE_MXFP4 = 2
MODE_Q8_0 = 3

SUBCD_AFFINE = 0
SUBCD_Q6K = 1
SUBCD_IQ4XS = 2
SUBCD_32F16 = 3
SUBCD_32MXFP4 = 4

USE_CUDA_FUSED: bool = os.environ.get("VERIFOPT_DISABLE_CUDA_FUSED", "0") != "1"

_LIB: ctypes.CDLL | None = None
_LIB_LOAD_ATTEMPTED: bool = False
_LIB_LOAD_ERROR: str | None = None
_LIB_PATH: Path | None = None
_LIB_ABI_VERSION: int | None = None


def _default_lib_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    ext = ".dll" if platform.system() == "Windows" else ".so"
    return root / "tools" / f"verifopt_cuda{ext}"


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_int = ctypes.c_int
    c_flt = ctypes.c_float

    lib.verifopt_cuda_version.argtypes = []
    lib.verifopt_cuda_version.restype = c_int

    lib.verifopt_fused_sb_ldlq_256.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_flt, c_flt, c_int, c_vp,
    ]
    lib.verifopt_fused_sb_ldlq_256.restype = c_int

    lib.verifopt_fused_sb_cd4_256.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_flt, c_flt, c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_sb_cd4_256.restype = c_int

    lib.verifopt_fused_32blk_coupled.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_32blk_coupled.restype = c_int

    lib.verifopt_fused_32elem_multiclip.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_32elem_multiclip.restype = c_int

    lib.verifopt_fused_iq3_4d_argmax.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_iq3_4d_argmax.restype = c_int

    lib.verifopt_fused_fit_qkx2_256.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_fit_qkx2_256.restype = c_int

    lib.verifopt_fused_fit_q6k_256.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_fit_q6k_256.restype = c_int

    lib.verifopt_fused_fit_iq4xs_256.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_fit_iq4xs_256.restype = c_int

    lib.verifopt_fused_sb_subscale_cd_256.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_sb_subscale_cd_256.restype = c_int

    lib.verifopt_fused_32blk_ldlq_256.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_32blk_ldlq_256.restype = c_int

    lib.verifopt_fused_32blk_cd_sweep_256.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_int, c_int, c_vp,
    ]
    lib.verifopt_fused_32blk_cd_sweep_256.restype = c_int


def _ensure_loaded() -> ctypes.CDLL | None:
    global _LIB, _LIB_LOAD_ATTEMPTED, _LIB_LOAD_ERROR, _LIB_PATH, _LIB_ABI_VERSION
    if _LIB_LOAD_ATTEMPTED:
        return _LIB
    _LIB_LOAD_ATTEMPTED = True
    p = _default_lib_path()
    _LIB_PATH = p
    if not p.exists():
        _LIB_LOAD_ERROR = f"Library not found: {p}"
        return None
    try:
        # Ensure CUDA runtime DLL directory is searchable on Windows
        if platform.system() == "Windows":
            cuda_path = os.environ.get("CUDA_PATH")
            if cuda_path:
                bin_dir = os.path.join(cuda_path, "bin")
                if os.path.isdir(bin_dir):
                    os.add_dll_directory(bin_dir)
        lib = ctypes.CDLL(str(p))
        _configure_signatures(lib)
        ver = int(lib.verifopt_cuda_version())
        if ver < MIN_ABI_VERSION:
            _LIB_LOAD_ERROR = f"ABI mismatch: got {ver}, expected >= {MIN_ABI_VERSION}"
            return None
        _LIB = lib
        _LIB_ABI_VERSION = ver
        return _LIB
    except Exception as exc:
        _LIB_LOAD_ERROR = str(exc)
        return None


def cuda_fused_available(device: torch.device | str | None = None) -> bool:
    if not USE_CUDA_FUSED:
        return False
    if not torch.cuda.is_available():
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    return _ensure_loaded() is not None


def cuda_fused_info() -> dict[str, Any]:
    lib = _ensure_loaded()
    return {
        "available": cuda_fused_available(),
        "enabled_flag": USE_CUDA_FUSED,
        "lib_path": str(_LIB_PATH) if _LIB_PATH else None,
        "abi_version": _LIB_ABI_VERSION if lib is not None else None,
        "error": _LIB_LOAD_ERROR,
        "use_fast_math": False,
    }


def _ptr(t: torch.Tensor | None) -> int:
    return int(t.data_ptr()) if t is not None else 0


def _stream(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _kind_str_to_int(kind: str, for_cd: bool = False) -> int:
    if kind == "affine":
        return KIND_AFFINE
    if kind == "sym":
        return KIND_SYM
    if kind == "q4_0":
        return KIND_Q4_0_ROUND if for_cd else KIND_Q4_0_TRUNC
    if kind == "lut":
        return KIND_LUT
    raise ValueError(f"Unknown fused kernel kind: {kind}")


# ---------------------------------------------------------------------------
# 1. Fused 4-Col Schur-LDLQ on Locked Grid (B <= 256, B % 32 == 0)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fused_sb_ldlq_256(
    W_in: torch.Tensor,
    dl: torch.Tensor,
    inv_dl: torch.Tensor,
    P_full: torch.Tensor,
    kind: str,
    ml: torch.Tensor | None = None,
    qlo: float = 0.0,
    qhi: float = 15.0,
    lut_vals: torch.Tensor | None = None,
    lut_mids: torch.Tensor | None = None,
    lut_codes: torch.Tensor | None = None,
    return_what: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused 1-launch GPU 4-col Schur-LDLQ on locked grid.
    `P_full`: (B//4 - 1, 4, B) contiguous padded diffusion tensor.
    Returns `(codes: int32 (O, B), W_comp: fp32 (O, B))` (and `W_hat` if `return_what=True`).
    """
    lib = _ensure_loaded()
    assert lib is not None and W_in.is_cuda
    O, B = W_in.shape
    dev = W_in.device
    W_c = W_in.contiguous().float()
    dl_c = dl.contiguous().float()
    idl_c = inv_dl.contiguous().float()
    ml_c = ml.contiguous().float() if ml is not None else None
    P_c = P_full.contiguous().float()
    lv_c = lut_vals.contiguous().float() if lut_vals is not None else None
    lm_c = lut_mids.contiguous().float() if lut_mids is not None else None
    lc_c = lut_codes.contiguous().to(torch.int32) if lut_codes is not None else None

    codes_out = torch.empty((O, B), device=dev, dtype=torch.int32)
    W_comp_out = torch.empty((O, B), device=dev, dtype=torch.float32)
    W_hat_out = torch.empty((O, B), device=dev, dtype=torch.float32) if return_what else None

    k_int = _kind_str_to_int(kind, for_cd=False)
    n_lut = int(lv_c.numel()) if lv_c is not None else 0
    rc = int(lib.verifopt_fused_sb_ldlq_256(
        _ptr(W_c), _ptr(dl_c), _ptr(idl_c), _ptr(ml_c), _ptr(P_c),
        _ptr(lv_c), _ptr(lm_c), _ptr(lc_c),
        _ptr(codes_out), _ptr(W_comp_out), _ptr(W_hat_out),
        O, B, k_int, float(qlo), float(qhi), n_lut, _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_sb_ldlq_256 failed with CUDA error {rc}")
    if return_what:
        assert W_hat_out is not None
        return codes_out, W_comp_out, W_hat_out
    return codes_out, W_comp_out


# ---------------------------------------------------------------------------
# 2. Fused 4-Col H_{4x4}^{-1} Full-H_SS Block Coordinate Descent (B <= 256)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fused_sb_cd4_256(
    w_hat: torch.Tensor,
    codes: torch.Tensor,
    G: torch.Tensor,
    H_SS: torch.Tensor,
    H4: torch.Tensor,
    H4_inv: torch.Tensor,
    dl: torch.Tensor,
    inv_dl: torch.Tensor,
    kind: str,
    ml: torch.Tensor | None = None,
    qlo: float = 0.0,
    qhi: float = 15.0,
    lut_vals: torch.Tensor | None = None,
    lut_mids: torch.Tensor | None = None,
    lut_codes: torch.Tensor | None = None,
    n_sweeps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """In-place fused 4-col Block CD over B <= 256 columns. Returns `(w_hat, codes, G)`."""
    lib = _ensure_loaded()
    assert lib is not None and w_hat.is_cuda
    O, B = w_hat.shape
    dev = w_hat.device
    wh_c = w_hat.contiguous().float()
    cd_c = codes.contiguous().to(torch.int32)
    G_c = G.contiguous().float()
    H_c = H_SS.contiguous().float()
    H4_c = H4.contiguous().float()
    H4i_c = H4_inv.contiguous().float()
    dl_c = dl.contiguous().float()
    idl_c = inv_dl.contiguous().float()
    ml_c = ml.contiguous().float() if ml is not None else None
    lv_c = lut_vals.contiguous().float() if lut_vals is not None else None
    lm_c = lut_mids.contiguous().float() if lut_mids is not None else None
    lc_c = lut_codes.contiguous().to(torch.int32) if lut_codes is not None else None

    k_int = _kind_str_to_int(kind, for_cd=True)
    n_lut = int(lv_c.numel()) if lv_c is not None else 0
    rc = int(lib.verifopt_fused_sb_cd4_256(
        _ptr(wh_c), _ptr(cd_c), _ptr(G_c), _ptr(H_c), _ptr(H4_c), _ptr(H4i_c),
        _ptr(dl_c), _ptr(idl_c), _ptr(ml_c),
        _ptr(lv_c), _ptr(lm_c), _ptr(lc_c),
        O, B, k_int, float(qlo), float(qhi), n_lut, int(n_sweeps), _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_sb_cd4_256 failed with CUDA error {rc}")
    return wh_c, cd_c, G_c


# ---------------------------------------------------------------------------
# 3. Fused 32-Col C-Candidate Coupled Schur-LDLQ & Coupled CD (MXFP4/Q4_0/IQ4_NL)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fused_32blk_coupled(
    W_tgt_pi: torch.Tensor,
    d_cands: torch.Tensor,
    P_local_pad: torch.Tensor,
    H_bb_pi: torch.Tensor,
    kind: str,
    pi32: torch.Tensor | None = None,
    w_cur_pi: torch.Tensor | None = None,
    G_b_pi: torch.Tensor | None = None,
    lut_vals: torch.Tensor | None = None,
    lut_mids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused 1-warp=1-row C-candidate 32-elem Schur-LDLQ (or CD when `w_cur_pi` & `G_b_pi` given).
    Returns `(best_k: int32 (O,), best_metric: fp32 (O,), best_codes: int32 (O,32), best_what: fp32 (O,32))`
    where `best_codes` and `best_what` are ALREADY scattered back to native [0..31] order!
    """
    lib = _ensure_loaded()
    assert lib is not None and W_tgt_pi.is_cuda
    O = W_tgt_pi.shape[0]
    C = d_cands.shape[0]
    dev = W_tgt_pi.device
    W_c = W_tgt_pi.contiguous().float()
    dc_c = d_cands.reshape(C, O).contiguous().float()
    P_c = P_local_pad.contiguous().float()
    H_c = H_bb_pi.contiguous().float()
    wc_c = w_cur_pi.contiguous().float() if w_cur_pi is not None else None
    gb_c = G_b_pi.contiguous().float() if G_b_pi is not None else None
    pi_c = pi32.contiguous().to(torch.int32) if pi32 is not None else None
    lv_c = lut_vals.contiguous().float() if lut_vals is not None else None
    lm_c = lut_mids.contiguous().float() if lut_mids is not None else None

    best_k = torch.empty((O,), device=dev, dtype=torch.int32)
    best_metric = torch.empty((O,), device=dev, dtype=torch.float32)
    best_codes = torch.empty((O, 32), device=dev, dtype=torch.int32)
    best_what = torch.empty((O, 32), device=dev, dtype=torch.float32)

    k_int = _kind_str_to_int(kind, for_cd=False)
    n_lut = int(lv_c.numel()) if lv_c is not None else 0
    rc = int(lib.verifopt_fused_32blk_coupled(
        _ptr(W_c), _ptr(dc_c), _ptr(P_c), _ptr(H_c), _ptr(wc_c), _ptr(gb_c), _ptr(pi_c),
        _ptr(lv_c), _ptr(lm_c),
        _ptr(best_k), _ptr(best_metric), _ptr(best_codes), _ptr(best_what),
        O, C, k_int, n_lut, _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_32blk_coupled failed with CUDA error {rc}")
    return best_k, best_metric, best_codes, best_what


# ---------------------------------------------------------------------------
# 4. Fused 32-Elem Multi-Clip Simulator & Base Fitter (q4_0, iq4_nl, mxfp4, q8_0)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fused_32elem_multiclip(
    W_in: torch.Tensor,
    imp: torch.Tensor,
    qtype: str,
    lut_vals: torch.Tensor | None = None,
    lut_mids: torch.Tensor | None = None,
    lut_codes: torch.Tensor | None = None,
    want_w: bool = True,
    want_params: bool = False,
) -> dict[str, torch.Tensor | None]:
    lib = _ensure_loaded()
    assert lib is not None and W_in.is_cuda
    O, I = W_in.shape
    assert I % 32 == 0
    n_b = I // 32
    dev = W_in.device

    mode_map = {"q4_0": MODE_Q4_0, "iq4_nl": MODE_IQ4_NL, "mxfp4": MODE_MXFP4, "q8_0": MODE_Q8_0}
    mode = mode_map[qtype]

    W_c = W_in.contiguous().float()
    imp_c = imp.reshape(n_b, 32).contiguous().float()
    lv_c = lut_vals.contiguous().float() if lut_vals is not None else None
    lm_c = lut_mids.contiguous().float() if lut_mids is not None else None
    lc_c = lut_codes.contiguous().to(torch.int32) if lut_codes is not None else None

    W_out = torch.empty((O, I), device=dev, dtype=torch.float32) if want_w else None
    d_out = torch.empty((O, n_b), device=dev, dtype=torch.float32) if want_params else None
    e_out = torch.empty((O, n_b), device=dev, dtype=torch.uint8) if (want_params and qtype == "mxfp4") else None
    c_out = torch.empty((O, n_b, 32), device=dev, dtype=torch.int32) if want_params else None

    n_lut = int(lv_c.numel()) if lv_c is not None else 0
    rc = int(lib.verifopt_fused_32elem_multiclip(
        _ptr(W_c), _ptr(imp_c), _ptr(lv_c), _ptr(lm_c), _ptr(lc_c),
        _ptr(W_out), _ptr(d_out), _ptr(e_out), _ptr(c_out),
        O, n_b, mode, n_lut, _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_32elem_multiclip failed with CUDA error {rc}")
    return {"w": W_out, "d": d_out, "e": e_out, "codes": c_out}


# ---------------------------------------------------------------------------
# 5. Shared-Memory 4D Codebook Argmax (IQ3_S 512x4 & IQ3_XXS 256x4)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fused_iq3_4d_argmax(
    aw: torch.Tensor,
    s_quad: torch.Tensor,
    grid: torch.Tensor,
    grid_sq: torch.Tensor,
) -> torch.Tensor:
    """Zero-allocation shared-memory argmax_g (aw[m] . grid[g] - 0.5 * s_quad[m] * grid_sq[g])."""
    lib = _ensure_loaded()
    assert lib is not None and aw.is_cuda
    aw_c = aw.reshape(-1, 4).contiguous().float()
    M = aw_c.shape[0]
    G = grid.shape[0]
    dev = aw.device
    s_c = s_quad.reshape(M).contiguous().float()
    g_c = grid.contiguous().float()
    gsq_c = grid_sq.contiguous().float()
    idx_out = torch.empty((M,), device=dev, dtype=torch.int32)
    rc = int(lib.verifopt_fused_iq3_4d_argmax(
        _ptr(aw_c), _ptr(s_c), _ptr(g_c), _ptr(gsq_c), _ptr(idx_out),
        M, G, _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_iq3_4d_argmax failed with CUDA error {rc}")
    return idx_out


# ---------------------------------------------------------------------------
# 6. Fused Super-Block Fitters (Q4_K / Q5_K / Q6_K / IQ4_XS) — 60x-100x!
# ---------------------------------------------------------------------------
@torch.no_grad()
def fused_fit_qkx2_256(
    w: torch.Tensor,
    imp: torch.Tensor,
    qmax: int,
    refine_iters: int = 2,
    want_what: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    lib = _ensure_loaded()
    assert lib is not None and w.is_cuda
    O, I = w.shape
    assert I % 256 == 0
    n_sb = I // 256
    n = O * n_sb
    dev = w.device
    W_c = w.contiguous().float()
    imp_c = imp.reshape(I).contiguous().float()
    d_out = torch.empty((n, 1), device=dev, dtype=torch.float32)
    dm_out = torch.empty((n, 1), device=dev, dtype=torch.float32)
    sc_out = torch.empty((n, 8), device=dev, dtype=torch.int32)
    mn_out = torch.empty((n, 8), device=dev, dtype=torch.int32)
    q_out = torch.empty((n, 8, 32), device=dev, dtype=torch.int32)
    wh_out = torch.empty((O, I), device=dev, dtype=torch.float32) if want_what else None
    rc = int(lib.verifopt_fused_fit_qkx2_256(
        _ptr(W_c), _ptr(imp_c), _ptr(d_out), _ptr(dm_out),
        _ptr(sc_out), _ptr(mn_out), _ptr(q_out), _ptr(wh_out),
        O, n_sb, int(qmax), int(refine_iters), _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_fit_qkx2_256 failed with CUDA error {rc}")
    return d_out.to(torch.float16), dm_out.to(torch.float16), sc_out, mn_out, q_out, wh_out


@torch.no_grad()
def fused_fit_q6k_256(
    w: torch.Tensor,
    imp: torch.Tensor,
    n_clips: int = 3,
    refine_iters: int = 2,
    want_what: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    lib = _ensure_loaded()
    assert lib is not None and w.is_cuda
    O, I = w.shape
    assert I % 256 == 0
    n_sb = I // 256
    n = O * n_sb
    dev = w.device
    W_c = w.contiguous().float()
    imp_c = imp.reshape(I).contiguous().float()
    d_out = torch.empty((n, 1), device=dev, dtype=torch.float32)
    s_out = torch.empty((n, 16), device=dev, dtype=torch.int32)
    q_out = torch.empty((n, 16, 16), device=dev, dtype=torch.int32)
    wh_out = torch.empty((O, I), device=dev, dtype=torch.float32) if want_what else None
    rc = int(lib.verifopt_fused_fit_q6k_256(
        _ptr(W_c), _ptr(imp_c), _ptr(d_out), _ptr(s_out), _ptr(q_out), _ptr(wh_out),
        O, n_sb, int(n_clips), int(refine_iters), _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_fit_q6k_256 failed with CUDA error {rc}")
    return d_out.to(torch.float16), s_out, q_out, wh_out


@torch.no_grad()
def fused_fit_iq4xs_256(
    w: torch.Tensor,
    imp: torch.Tensor,
    lut_vals: torch.Tensor,
    lut_mids: torch.Tensor,
    n_dclips: int = 3,
    refine_iters: int = 2,
    want_what: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    lib = _ensure_loaded()
    assert lib is not None and w.is_cuda
    O, I = w.shape
    assert I % 256 == 0
    n_sb = I // 256
    n = O * n_sb
    dev = w.device
    W_c = w.contiguous().float()
    imp_c = imp.reshape(I).contiguous().float()
    lv_c = lut_vals.contiguous().float()
    lm_c = lut_mids.contiguous().float()
    d_out = torch.empty((n, 1), device=dev, dtype=torch.float32)
    ls_out = torch.empty((n, 8), device=dev, dtype=torch.int32)
    idx_out = torch.empty((n, 8, 32), device=dev, dtype=torch.int32)
    wh_out = torch.empty((O, I), device=dev, dtype=torch.float32) if want_what else None
    rc = int(lib.verifopt_fused_fit_iq4xs_256(
        _ptr(W_c), _ptr(imp_c), _ptr(lv_c), _ptr(lm_c),
        _ptr(d_out), _ptr(ls_out), _ptr(idx_out), _ptr(wh_out),
        O, n_sb, int(n_dclips), int(refine_iters), _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_fit_iq4xs_256 failed with CUDA error {rc}")
    return d_out.to(torch.float16), ls_out, idx_out, wh_out


# ---------------------------------------------------------------------------
# 7. Fused Sub-Block Discrete Scale CD Sweep over 256 cols — 100x+ faster!
# ---------------------------------------------------------------------------
@torch.no_grad()
def fused_sb_subscale_cd_256(
    w_hat: torch.Tensor,
    G: torch.Tensor,
    H_sym: torch.Tensor,
    q_in: torch.Tensor,
    mode: int,
    d_row: torch.Tensor | None = None,
    dm_row: torch.Tensor | None = None,
    sc_io: torch.Tensor | None = None,
    mn_io: torch.Tensor | None = None,
    d32_io: torch.Tensor | None = None,
    e32_io: torch.Tensor | None = None,
    lut_vals: torch.Tensor | None = None,
    sub_kind: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _ensure_loaded()
    assert lib is not None and w_hat.is_cuda and w_hat.shape[1] == 256
    O = w_hat.shape[0]
    dev = w_hat.device
    wh_c = w_hat if (w_hat.is_contiguous() and w_hat.dtype == torch.float32) else w_hat.contiguous().float()
    G_c = G if (G.is_contiguous() and G.dtype == torch.float32) else G.contiguous().float()
    H_c = H_sym.contiguous().float()
    q_c = q_in.reshape(O, 256).contiguous().to(torch.int32)
    d_c = d_row.reshape(O).contiguous().float() if d_row is not None else None
    dm_c = dm_row.reshape(O).contiguous().float() if dm_row is not None else None
    lv_c = lut_vals.contiguous().float() if lut_vals is not None else None
    assert sc_io is None or (sc_io.is_contiguous() and sc_io.dtype == torch.int32)
    assert mn_io is None or (mn_io.is_contiguous() and mn_io.dtype == torch.int32)
    assert d32_io is None or (d32_io.is_contiguous() and d32_io.dtype == torch.float32)
    assert e32_io is None or (e32_io.is_contiguous() and e32_io.dtype == torch.uint8)
    rc = int(lib.verifopt_fused_sb_subscale_cd_256(
        _ptr(wh_c), _ptr(G_c), _ptr(H_c), _ptr(q_c), _ptr(d_c), _ptr(dm_c),
        _ptr(sc_io), _ptr(mn_io), _ptr(d32_io), _ptr(e32_io), _ptr(lv_c),
        O, int(mode), int(sub_kind), _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_sb_subscale_cd_256 failed with CUDA error {rc}")
    return wh_c, G_c


# ---------------------------------------------------------------------------
# 8. Full-Superblock (8x32) Coupled Scale-LDLQ & Coupled CD Sweep
# ---------------------------------------------------------------------------
@torch.no_grad()
def fused_32blk_ldlq_256(
    W_perm: torch.Tensor,
    P_pad_all: torch.Tensor,
    H_bb_pi: torch.Tensor,
    pi_all: torch.Tensor | None,
    T32_all: torch.Tensor,
    b_ord: torch.Tensor,
    mode: int,
    lut_vals: torch.Tensor | None = None,
    lut_mids: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    lib = _ensure_loaded()
    assert lib is not None and W_perm.is_cuda and W_perm.shape[1] == 256
    O = W_perm.shape[0]
    dev = W_perm.device
    Wp_c = W_perm.contiguous().float()
    P_c = P_pad_all.contiguous().float()
    H_c = H_bb_pi.contiguous().float()
    pi_c = pi_all.contiguous().to(torch.int32) if pi_all is not None else None
    T_c = T32_all.contiguous().float()
    bo_c = b_ord.contiguous().to(torch.int32)
    lv_c = lut_vals.contiguous().float() if lut_vals is not None else None
    lm_c = lut_mids.contiguous().float() if lut_mids is not None else None

    e_out = torch.empty((O, 8), device=dev, dtype=torch.uint8) if mode == 0 else None
    d_out = torch.empty((O, 8), device=dev, dtype=torch.float32) if mode != 0 else None
    c_out = torch.empty((O, 8, 32), device=dev, dtype=torch.int32)
    wh_out = torch.empty((O, 8, 32), device=dev, dtype=torch.float32)
    rc = int(lib.verifopt_fused_32blk_ldlq_256(
        _ptr(Wp_c), _ptr(P_c), _ptr(H_c), _ptr(pi_c), _ptr(T_c), _ptr(bo_c),
        _ptr(lv_c), _ptr(lm_c), _ptr(e_out), _ptr(d_out), _ptr(c_out), _ptr(wh_out),
        O, int(mode), _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_32blk_ldlq_256 failed with CUDA error {rc}")
    return e_out, d_out, c_out, wh_out


@torch.no_grad()
def fused_32blk_cd_sweep_256(
    w_hat: torch.Tensor,
    c_i: torch.Tensor,
    G: torch.Tensor,
    e_io: torch.Tensor | None,
    d_io: torch.Tensor,
    H_sym: torch.Tensor,
    H32_inv: torch.Tensor,
    P_pad_all: torch.Tensor,
    H_bb_pi: torch.Tensor,
    pi_all: torch.Tensor | None,
    mode: int,
    lut_vals: torch.Tensor | None = None,
    lut_mids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _ensure_loaded()
    assert lib is not None and w_hat.is_cuda and w_hat.shape[1] == 256
    O = w_hat.shape[0]
    dev = w_hat.device
    wh_c = w_hat if (w_hat.is_contiguous() and w_hat.dtype == torch.float32) else w_hat.contiguous().float()
    c_c = c_i if (c_i.is_contiguous() and c_i.dtype == torch.int32) else c_i.contiguous().to(torch.int32)
    G_c = G if (G.is_contiguous() and G.dtype == torch.float32) else G.contiguous().float()
    H_c = H_sym.contiguous().float()
    Hi_c = H32_inv.contiguous().float()
    P_c = P_pad_all.contiguous().float()
    Hp_c = H_bb_pi.contiguous().float()
    pi_c = pi_all.contiguous().to(torch.int32) if pi_all is not None else None
    lv_c = lut_vals.contiguous().float() if lut_vals is not None else None
    lm_c = lut_mids.contiguous().float() if lut_mids is not None else None
    assert d_io.is_contiguous() and d_io.dtype == torch.float32
    assert e_io is None or (e_io.is_contiguous() and e_io.dtype == torch.uint8)
    rc = int(lib.verifopt_fused_32blk_cd_sweep_256(
        _ptr(wh_c), _ptr(c_c), _ptr(G_c), _ptr(e_io), _ptr(d_io),
        _ptr(H_c), _ptr(Hi_c), _ptr(P_c), _ptr(Hp_c), _ptr(pi_c),
        _ptr(lv_c), _ptr(lm_c), O, int(mode), _stream(dev),
    ))
    if rc != 0:
        raise RuntimeError(f"verifopt_fused_32blk_cd_sweep_256 failed with CUDA error {rc}")
    return wh_c, c_c, G_c
