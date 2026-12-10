"""
VerifOpt V3 — Exact Unified GPU GGML Codec (Dequantizer & Simulator).

Single source of truth shared by:
  - WeightStore (GGUF quantized tensor read/dequantization)
  - VerifOpt V3 gauge optimizer (exact super-block loss + Q8_K activation penalty)
  - 2D Heap-MCKP planner (exact rate-distortion error evaluation, fixes B12)

Covers: F32, F16, BF16, Q4_0, Q8_0, MXFP4, IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K, IQ3_S, IQ3_XXS.
All dequantizers match gguf.quants.dequantize / llama.cpp ggml-quants.c to <1e-5 (typically 0.0 exact).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES
from gguf import quants as gq


@dataclass(frozen=True)
class GGMLTypeSpec:
    name: str
    qtype: GGMLQuantizationType
    block_size: int
    type_size: int
    bpw: float
    act_block_size: int  # 32 for Q8_1 (Q4_0/Q8_0/MXFP4/IQ4_NL), 256 for Q8_K (K/IQ-quants)


GGML_SPECS: dict[str, GGMLTypeSpec] = {
    "iq3_xxs": GGMLTypeSpec("iq3_xxs", GGMLQuantizationType.IQ3_XXS, 256,  98,  98 * 8 / 256, 256),
    "iq3_s":   GGMLTypeSpec("iq3_s",   GGMLQuantizationType.IQ3_S,   256, 110, 110 * 8 / 256, 256),
    "q3_K":    GGMLTypeSpec("q3_K",    GGMLQuantizationType.Q3_K,    256, 110, 110 * 8 / 256, 256),
    "mxfp4":   GGMLTypeSpec("mxfp4",   GGMLQuantizationType.MXFP4,    32,  17,  17 * 8 /  32,  32),
    "iq4_xs":  GGMLTypeSpec("iq4_xs",  GGMLQuantizationType.IQ4_XS,  256, 136, 136 * 8 / 256, 256),
    "q4_0":    GGMLTypeSpec("q4_0",    GGMLQuantizationType.Q4_0,     32,  18,  18 * 8 /  32,  32),
    "iq4_nl":  GGMLTypeSpec("iq4_nl",  GGMLQuantizationType.IQ4_NL,   32,  18,  18 * 8 /  32,  32),
    "q4_K":    GGMLTypeSpec("q4_K",    GGMLQuantizationType.Q4_K,    256, 144, 144 * 8 / 256, 256),
    "q5_K":    GGMLTypeSpec("q5_K",    GGMLQuantizationType.Q5_K,    256, 176, 176 * 8 / 256, 256),
    "q6_K":    GGMLTypeSpec("q6_K",    GGMLQuantizationType.Q6_K,    256, 210, 210 * 8 / 256, 256),
    "q8_0":    GGMLTypeSpec("q8_0",    GGMLQuantizationType.Q8_0,     32,  34,  34 * 8 /  32,  32),
    "bf16":    GGMLTypeSpec("bf16",    GGMLQuantizationType.BF16,      1,   2, 16.0,            1),
    "f16":     GGMLTypeSpec("f16",     GGMLQuantizationType.F16,       1,   2, 16.0,            1),
    "f32":     GGMLTypeSpec("f32",     GGMLQuantizationType.F32,       1,   4, 32.0,            1),
}

QTYPE_TO_NAME: dict[GGMLQuantizationType, str] = {s.qtype: k for k, s in GGML_SPECS.items()}

IQ4_NL_KVALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
MXFP4_KVALUES = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)

_GRID_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def _get_const(name: str, device: torch.device | str) -> torch.Tensor:
    dev_str = str(device)
    key = (name, dev_str)
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    if name == "iq4_nl":
        t = torch.tensor(IQ4_NL_KVALUES, device=device, dtype=torch.float32)
    elif name == "mxfp4":
        t = torch.tensor(MXFP4_KVALUES, device=device, dtype=torch.float32)
    elif name == "iq3_s_grid":
        gq.IQ3_S.init_grid()
        t = torch.from_numpy(gq.IQ3_S.grid.reshape(512, 4).copy()).to(device=device, dtype=torch.float32)
    elif name == "iq3_xxs_grid":
        gq.IQ3_XXS.init_grid()
        t = torch.from_numpy(gq.IQ3_XXS.grid.reshape(256, 4).copy()).to(device=device, dtype=torch.float32)
    elif name == "ksigns":
        arr = np.frombuffer(gq.IQ2_XXS.ksigns, dtype=np.uint8).copy()
        t = torch.from_numpy(arr).to(device=device)
    else:
        raise ValueError(f"Unknown constant table: {name}")
    _GRID_CACHE[key] = t
    return t


def _u8_to_f16_fp32(b: torch.Tensor) -> torch.Tensor:
    """View contiguous (..., 2) uint8 tensor as little-endian float16 -> float32."""
    return b.contiguous().view(torch.float16).squeeze(-1).float()


def _e8m0_to_fp32_half_torch(e: torch.Tensor) -> torch.Tensor:
    """Exact match to ggml_e8m0_to_fp32_half (gguf.quants.MXFP4.e8m0_to_fp32_half)."""
    eu = e.to(torch.int32)
    bits = torch.where(eu < 2, torch.full_like(eu, 0x00200000) << eu, (eu - 1) << 23)
    return bits.view(torch.float32)


def _q4k_unpack_scale_min_gpu(scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack (N, 12) uint8 scales into (sc: (N, 8), mn: (N, 8)) float32."""
    s = scales.reshape(-1, 3, 4).to(torch.int32)
    d, m, m_d = s[:, 0, :], s[:, 1, :], s[:, 2, :]
    sc = torch.cat([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], dim=-1)
    mn = torch.cat([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], dim=-1)
    return sc.float(), mn.float()


# ---------------------------------------------------------------------------
# Vectorized GPU Dequantizers (0.0-diff match to gguf.quants.dequantize)
# ---------------------------------------------------------------------------
@torch.no_grad()
def dequantize_gpu(
    raw: bytes | bytearray | memoryview | np.ndarray | torch.Tensor,
    shape: tuple[int, ...],
    qtype: GGMLQuantizationType | str,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Dequantize raw GGML bytes directly on GPU to FP32 of `shape`."""
    if isinstance(qtype, str):
        qtype = GGML_SPECS[qtype].qtype

    if isinstance(raw, torch.Tensor):
        u8 = raw.to(device=device, dtype=torch.uint8).reshape(-1)
    else:
        import warnings
        if isinstance(raw, np.ndarray):
            arr = raw.view(np.uint8).reshape(-1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                u8 = torch.from_numpy(arr).to(device=device)
        else:
            # Zero-copy read-only buffer view transferred directly to GPU (never mutated, 0 CPU RAM alloc!)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                u8 = torch.frombuffer(raw, dtype=torch.uint8).to(device=device)

    if qtype == GGMLQuantizationType.F32:
        return u8.view(torch.float32).reshape(shape)
    if qtype == GGMLQuantizationType.F16:
        return u8.view(torch.float16).float().reshape(shape)
    if qtype == GGMLQuantizationType.BF16:
        return u8.view(torch.bfloat16).float().reshape(shape)

    if qtype == GGMLQuantizationType.Q4_0:
        b = u8.reshape(-1, 18)
        d = _u8_to_f16_fp32(b[:, :2]).unsqueeze(-1)
        qs = b[:, 2:].to(torch.int32)
        lo = (qs & 0x0F) - 8
        hi = (qs >> 4) - 8
        q = torch.cat([lo, hi], dim=-1).float()
        return (d * q).reshape(shape)

    if qtype == GGMLQuantizationType.Q8_0:
        b = u8.reshape(-1, 34)
        d = _u8_to_f16_fp32(b[:, :2]).unsqueeze(-1)
        qs = b[:, 2:].view(torch.int8).float()
        return (d * qs).reshape(shape)

    if qtype == GGMLQuantizationType.MXFP4:
        b = u8.reshape(-1, 17)
        d = _e8m0_to_fp32_half_torch(b[:, 0:1])
        qs = b[:, 1:].to(torch.int64)
        idx = torch.cat([qs & 0x0F, qs >> 4], dim=-1)
        kv = _get_const("mxfp4", u8.device)
        return (d * kv[idx]).reshape(shape)

    if qtype == GGMLQuantizationType.IQ4_NL:
        b = u8.reshape(-1, 18)
        d = _u8_to_f16_fp32(b[:, :2]).unsqueeze(-1)
        qs = b[:, 2:].to(torch.int64)
        idx = torch.cat([qs & 0x0F, qs >> 4], dim=-1)
        kv = _get_const("iq4_nl", u8.device)
        return (d * kv[idx]).reshape(shape)

    if qtype == GGMLQuantizationType.IQ4_XS:
        b = u8.reshape(-1, 136)
        n = b.shape[0]
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)  # (n, 1)
        sh = b[:, 2:4].contiguous().view(torch.uint16).to(torch.int32)  # (n, 1)
        sl = b[:, 4:8].to(torch.int32)  # (n, 4)
        sl_u = torch.stack([sl & 0x0F, sl >> 4], dim=-1).reshape(n, 8)
        shifts = torch.arange(0, 16, 2, device=u8.device, dtype=torch.int32).view(1, 8)
        sh_u = (sh >> shifts) & 0x03
        # Verified exact formula: dl = d * (ls - 32)
        scales = ((sl_u | (sh_u << 4)) - 32).float()  # (n, 8)
        dl = (d * scales).unsqueeze(-1)  # (n, 8, 1)
        qs = b[:, 8:].reshape(n, 8, 16).to(torch.int64)
        idx = torch.cat([qs & 0x0F, qs >> 4], dim=-1)  # (n, 8, 32)
        kv = _get_const("iq4_nl", u8.device)
        return (dl * kv[idx]).reshape(shape)

    if qtype == GGMLQuantizationType.Q4_K:
        b = u8.reshape(-1, 144)
        n = b.shape[0]
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        dmin = _u8_to_f16_fp32(b[:, 2:4]).unsqueeze(-1)
        sc, mn = _q4k_unpack_scale_min_gpu(b[:, 4:16])
        dl = (d * sc).unsqueeze(-1)
        ml = (dmin * mn).unsqueeze(-1)
        qs = b[:, 16:].reshape(n, 4, 32).to(torch.int32)
        q = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(n, 8, 32).float()
        return (dl * q - ml).reshape(shape)

    if qtype == GGMLQuantizationType.Q5_K:
        b = u8.reshape(-1, 176)
        n = b.shape[0]
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        dmin = _u8_to_f16_fp32(b[:, 2:4]).unsqueeze(-1)
        sc, mn = _q4k_unpack_scale_min_gpu(b[:, 4:16])
        dl = (d * sc).unsqueeze(-1)
        ml = (dmin * mn).unsqueeze(-1)
        qh = b[:, 16:48].to(torch.int32)  # (n, 32)
        shifts = torch.arange(8, device=u8.device, dtype=torch.int32).view(1, 8, 1)
        qh_bits = ((qh.unsqueeze(1) >> shifts) & 1) << 4  # (n, 8, 32)
        qs = b[:, 48:].reshape(n, 4, 32).to(torch.int32)
        ql = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(n, 8, 32)
        q = (ql | qh_bits).float()
        return (dl * q - ml).reshape(shape)

    if qtype == GGMLQuantizationType.Q6_K:
        b = u8.reshape(-1, 210)
        n = b.shape[0]
        ql = b[:, :128].reshape(n, 2, 64).to(torch.int32)
        qh = b[:, 128:192].reshape(n, 2, 32).to(torch.int32)
        scales = b[:, 192:208].view(torch.int8).float()  # (n, 16)
        d = _u8_to_f16_fp32(b[:, 208:210]).unsqueeze(-1)
        dl = (d * scales).unsqueeze(-1)  # (n, 16, 1)
        ql_u = torch.stack([ql & 0x0F, ql >> 4], dim=2).reshape(n, 8, 32)
        qhs = torch.arange(0, 8, 2, device=u8.device, dtype=torch.int32).view(1, 1, 4, 1)
        qh_u = ((qh.unsqueeze(2) >> qhs) & 0x03).reshape(n, 8, 32)
        q = ((ql_u | (qh_u << 4)) - 32).reshape(n, 16, 16).float()
        return (dl * q).reshape(shape)

    if qtype == GGMLQuantizationType.Q3_K:
        b = u8.reshape(-1, 110)
        n = b.shape[0]
        hmask = b[:, :32].to(torch.int32)  # (n, 32)
        qs = b[:, 32:96].reshape(n, 2, 32).to(torch.int32)
        scales_b = b[:, 96:108].to(torch.int32)
        d = _u8_to_f16_fp32(b[:, 108:110]).unsqueeze(-1)
        ls = torch.cat([scales_b[:, :8] & 0x0F, scales_b[:, :8] >> 4], dim=-1)  # (n, 16)
        hs_s = torch.arange(0, 8, 2, device=u8.device, dtype=torch.int32).view(1, 4, 1)
        hs = ((scales_b[:, 8:12].unsqueeze(1) >> hs_s) & 0x03).reshape(n, 16)
        scales = ((ls | (hs << 4)) - 32).float()
        dl = (d * scales).unsqueeze(-1)  # (n, 16, 1)
        q_s = torch.arange(0, 8, 2, device=u8.device, dtype=torch.int32).view(1, 1, 4, 1)
        ql = ((qs.unsqueeze(2) >> q_s) & 0x03).reshape(n, 16, 16)
        h_s = torch.arange(8, device=u8.device, dtype=torch.int32).view(1, 8, 1)
        qh = (((hmask.unsqueeze(1) >> h_s) & 1) ^ 1).reshape(n, 16, 16)
        q = (ql - (qh << 2)).float()
        return (dl * q).reshape(shape)

    if qtype == GGMLQuantizationType.IQ3_S:
        b = u8.reshape(-1, 110)
        n = b.shape[0]
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)  # (n, 1)
        qs = b[:, 2:66].to(torch.int64)  # (n, 64)
        qh = b[:, 66:74].to(torch.int64)  # (n, 8)
        signs_b = b[:, 74:106].to(torch.int32)  # (n, 32)
        scales_b = b[:, 106:110].to(torch.int32)  # (n, 4)
        sc = torch.stack([scales_b & 0x0F, scales_b >> 4], dim=-1).reshape(n, 8)
        db = (d * (1.0 + 2.0 * sc.float())).reshape(n, 8, 1, 1)
        s_sh = torch.arange(8, device=u8.device, dtype=torch.int32).view(1, 1, 8)
        s_bits = (signs_b.unsqueeze(-1) >> s_sh) & 1  # (n, 32, 8)
        signs = torch.where(s_bits == 0, 1.0, -1.0).reshape(n, 8, 4, 8)
        qh_sh = torch.arange(8, device=u8.device, dtype=torch.int64).view(1, 1, 8)
        qh_bits = ((qh.unsqueeze(-1) >> qh_sh) & 1).reshape(n, 64)
        idx = qs | (qh_bits << 8)  # (n, 64)
        grid = _get_const("iq3_s_grid", u8.device)[idx].reshape(n, 8, 4, 8)
        return (db * grid * signs).reshape(shape)

    if qtype == GGMLQuantizationType.IQ3_XXS:
        b = u8.reshape(-1, 98)
        n = b.shape[0]
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)  # (n, 1)
        qs = b[:, 2:66].to(torch.int64)  # (n, 64)
        sc_u32 = b[:, 66:98].contiguous().view(torch.int32)  # (n, 8) (interpreted as unsigned bits)
        # Logical right shift by 28 on 32-bit pattern
        sc_hi = ((sc_u32 >> 28) & 0x0F).float()
        db = (d * (0.5 + sc_hi) * 0.5).reshape(n, 8, 1, 1)
        ksigns = _get_const("ksigns", u8.device)
        s_sh = torch.tensor([0, 7, 14, 21], device=u8.device, dtype=torch.int32).view(1, 1, 4)
        s_idx = ((sc_u32.unsqueeze(-1) >> s_sh) & 0x7F).to(torch.int64)  # (n, 8, 4)
        s_bytes = ksigns[s_idx].to(torch.int32)  # (n, 8, 4)
        b_sh = torch.arange(8, device=u8.device, dtype=torch.int32).view(1, 1, 1, 8)
        s_bits = (s_bytes.unsqueeze(-1) >> b_sh) & 1
        signs = torch.where(s_bits == 0, 1.0, -1.0)  # (n, 8, 4, 8)
        grid = _get_const("iq3_xxs_grid", u8.device)[qs].reshape(n, 8, 4, 8)
        return (db * grid * signs).reshape(shape)

    # Fallback to gguf.quants.dequantize for exotic legacy types (Q2_K, IQ2_*, Q4_1, Q5_0/1)
    bs, ts = GGML_QUANT_SIZES[qtype]
    arr_cpu = u8.cpu().numpy().reshape((*shape[:-1], shape[-1] // bs * ts))
    return torch.from_numpy(gq.dequantize(arr_cpu, qtype).copy()).to(device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Exact GPU Quantization Simulators (Single Source of Truth, Fixes B12!)
# ---------------------------------------------------------------------------
def _to_f16_fp32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).float()


@torch.no_grad()
def _sim_qkx2_chunk(w: torch.Tensor, imp: torch.Tensor, qmax: int) -> torch.Tensor:
    """
    Exact vectorized GPU mirror of llama.cpp make_qkx2_quants (Q4_K: qmax=15, Q5_K: qmax=31).
    256-elem super-blocks = 8x32 sub-blocks with weighted LS (sc, mn), FP16 (d, dmin), 6-bit scales.
    """
    out_dim, in_dim = w.shape
    from cuda_fused_ops import cuda_fused_available, fused_fit_qkx2_256
    if cuda_fused_available(w.device) and (in_dim % 256 == 0):
        _, _, _, _, _, wh = fused_fit_qkx2_256(w, imp, qmax, refine_iters=0, want_what=True)
        assert wh is not None
        return wh
    n_sb = in_dim // 256
    ws = w.reshape(out_dim, n_sb, 8, 32)
    imp_sb = imp.reshape(1, n_sb, 8, 32).clamp(min=1e-12)
    # llama.cpp make_qkx2_quants weight: imp * (sigma^2 + x^2)
    sigma2 = (ws * ws).mean(dim=-1, keepdim=True)
    wt = imp_sb * (sigma2 + ws * ws)

    wmin = ws.amin(dim=-1, keepdim=True).clamp(max=0.0)
    wmax = ws.amax(dim=-1, keepdim=True).clamp(min=0.0)
    qmax_f = float(qmax)

    # 4-point clip search + 2x2 weighted LS refinement per 32-elem sub-block
    best_err = None
    best_sc = None
    best_mn = None
    wsum = wt.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    wx = (wt * ws).sum(dim=-1, keepdim=True)
    for clip in (1.0, 0.93, 0.86, 0.78):
        mn0 = (-wmin * clip).clamp(min=0.0)
        sc0 = ((wmax * clip + mn0) / qmax_f).clamp(min=1e-30)
        q = torch.clamp(torch.round((ws + mn0) / sc0), 0.0, qmax_f)
        # Closed-form 2x2 weighted LS for (sc, mn) given q: min sum wt * (sc*q - mn - ws)^2
        wq = (wt * q).sum(dim=-1, keepdim=True)
        wqq = (wt * q * q).sum(dim=-1, keepdim=True)
        wqx = (wt * q * ws).sum(dim=-1, keepdim=True)
        det = wsum * wqq - wq * wq
        valid = det > 1e-24
        sc_ls = torch.where(valid, (wsum * wqx - wq * wx) / det.clamp(min=1e-24), sc0).clamp(min=0.0)
        mn_ls = torch.where(valid, (wq * wqx - wqq * wx) / det.clamp(min=1e-24), mn0).clamp(min=0.0)
        diff = ws - (sc_ls * q - mn_ls)
        err = (imp_sb * diff * diff).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_sc, best_mn = err, sc_ls, mn_ls
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc_ls, best_sc)
            best_mn = torch.where(better, mn_ls, best_mn)

    raw_sc = best_sc.squeeze(-1)  # (out, n_sb, 8)
    raw_mn = best_mn.squeeze(-1)
    # Quantize super-block (d, dmin) to FP16 and (sc, mn) to 6-bit unsigned [0..63]
    d = _to_f16_fp32(raw_sc.amax(dim=-1, keepdim=True) / 63.0)
    dmin = _to_f16_fp32(raw_mn.amax(dim=-1, keepdim=True) / 63.0)
    sc_i = torch.where(d > 0, torch.clamp(torch.round(raw_sc / d.clamp(min=1e-30)), 0.0, 63.0), torch.zeros_like(raw_sc))
    mn_i = torch.where(dmin > 0, torch.clamp(torch.round(raw_mn / dmin.clamp(min=1e-30)), 0.0, 63.0), torch.zeros_like(raw_mn))
    dl = (d * sc_i).unsqueeze(-1)
    ml = (dmin * mn_i).unsqueeze(-1)
    q_final = torch.where(dl > 0, torch.clamp(torch.round((ws + ml) / dl.clamp(min=1e-30)), 0.0, qmax_f), torch.zeros_like(ws))
    return (dl * q_final - ml).reshape(out_dim, in_dim)


@torch.no_grad()
def _sim_q6k_q3k_chunk(w: torch.Tensor, imp: torch.Tensor, q_lo: int, q_hi: int, sc_max: int) -> torch.Tensor:
    """Exact GPU mirror of llama.cpp make_qx_quants for Q6_K ([-32,31], sc_max=127) and Q3_K ([-4,3], sc_max=31)."""
    out_dim, in_dim = w.shape
    from cuda_fused_ops import cuda_fused_available, fused_fit_q6k_256
    if q_lo == -32 and q_hi == 31 and sc_max == 127 and cuda_fused_available(w.device) and (in_dim % 256 == 0):
        _, _, _, wh = fused_fit_q6k_256(w, imp, n_clips=1, refine_iters=0, want_what=True)
        assert wh is not None
        return wh
    n_sb = in_dim // 256
    ws = w.reshape(out_dim, n_sb, 16, 16)
    imp_sb = imp.reshape(1, n_sb, 16, 16).clamp(min=1e-12)
    # Init scale from signed max element (matches make_qx_quants)
    idx_max = ws.abs().argmax(dim=-1, keepdim=True)
    x_max = torch.gather(ws, -1, idx_max)
    s = x_max / float(q_lo)  # q_lo is negative (-32 or -4)
    for _ in range(2):
        inv_s = torch.where(s.abs() > 1e-30, 1.0 / s.clamp(min=-1e30, max=1e30), torch.zeros_like(s))
        inv_s = torch.where(s.abs() > 1e-30, 1.0 / torch.where(s.abs() > 1e-30, s, torch.ones_like(s)), torch.zeros_like(s))
        q = torch.clamp(torch.round(ws * inv_s), float(q_lo), float(q_hi))
        num = (imp_sb * ws * q).sum(dim=-1, keepdim=True)
        den = (imp_sb * q * q).sum(dim=-1, keepdim=True)
        s = torch.where(den > 1e-30, num / den.clamp(min=1e-30), s)
    s_sb = s.squeeze(-1)  # (out, n_sb, 16)
    d = _to_f16_fp32(s_sb.abs().amax(dim=-1, keepdim=True) / float(sc_max))
    s_i = torch.where(d > 0, torch.clamp(torch.round(s_sb / d.clamp(min=1e-30)), -float(sc_max + 1), float(sc_max)), torch.zeros_like(s_sb))
    dl = (d * s_i).unsqueeze(-1)
    inv_dl = torch.where(dl.abs() > 1e-30, 1.0 / torch.where(dl.abs() > 1e-30, dl, torch.ones_like(dl)), torch.zeros_like(dl))
    q_f = torch.clamp(torch.round(ws * inv_dl), float(q_lo), float(q_hi))
    return (dl * q_f).reshape(out_dim, in_dim)


@torch.no_grad()
def _sim_iq4_xs_chunk(w: torch.Tensor, imp: torch.Tensor) -> torch.Tensor:
    """
    Exact GPU simulator for IQ4_XS: 8x32 sub-blocks, dl = d_f16 * (ls - 32), signed ls-32 in [-32, 31],
    testing BOTH +/- sign of sub-block scale due to asymmetric kvalues [-127..+113].
    """
    out_dim, in_dim = w.shape
    n_sb = in_dim // 256
    kv = _get_const("iq4_nl", w.device)  # (16,) sorted ascending
    mids = 0.5 * (kv[:-1] + kv[1:])
    from cuda_fused_ops import cuda_fused_available, fused_fit_iq4xs_256
    if cuda_fused_available(w.device) and (in_dim % 256 == 0):
        _, _, _, wh = fused_fit_iq4xs_256(w, imp, kv, mids, n_dclips=1, refine_iters=0, want_what=True)
        assert wh is not None
        return wh
    ws = w.reshape(out_dim, n_sb, 8, 32)
    imp_sb = imp.reshape(1, n_sb, 8, 32).clamp(min=1e-12)

    amax = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    # Test both +amax/127 and -amax/127 initial signs, run 1 weighted LS refine
    best_s = None
    best_err = None
    for sgn in (1.0, -1.0):
        s0 = (sgn * amax) / 127.0
        for _ in range(2):
            inv_s = 1.0 / torch.where(s0.abs() > 1e-30, s0, torch.ones_like(s0))
            inv_s = torch.where(s0.abs() > 1e-30, inv_s, torch.zeros_like(inv_s))
            idx = torch.bucketize(ws * inv_s, mids)
            q = kv[idx]
            num = (imp_sb * ws * q).sum(dim=-1, keepdim=True)
            den = (imp_sb * q * q).sum(dim=-1, keepdim=True)
            s0 = torch.where(den > 1e-30, num / den.clamp(min=1e-30), s0)
        idx = torch.bucketize(ws / torch.where(s0.abs() > 1e-30, s0, torch.ones_like(s0)), mids)
        diff = ws - s0 * kv[idx]
        err = (imp_sb * diff * diff).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s0
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s0, best_s)

    s_sb = best_s.squeeze(-1)  # (out, n_sb, 8)
    d = _to_f16_fp32(s_sb.abs().amax(dim=-1, keepdim=True) / 31.0)
    ls_signed = torch.where(d > 0, torch.clamp(torch.round(s_sb / d.clamp(min=1e-30)), -32.0, 31.0), torch.zeros_like(s_sb))
    dl = (d * ls_signed).unsqueeze(-1)
    inv_dl = torch.where(dl.abs() > 1e-30, 1.0 / torch.where(dl.abs() > 1e-30, dl, torch.ones_like(dl)), torch.zeros_like(dl))
    idx = torch.bucketize(ws * inv_dl, mids)
    return (dl * kv[idx]).reshape(out_dim, in_dim)


@torch.no_grad()
def _sim_iq3_s_chunk(w: torch.Tensor, imp: torch.Tensor) -> torch.Tensor:
    """Exact GPU simulator for IQ3_S: 8x32 sub-blocks (64 quads of 4), db = d_f16*(1+2*sc), 512-entry 4D grid."""
    out_dim, in_dim = w.shape
    n_sb = in_dim // 256
    ws = w.reshape(out_dim, n_sb, 8, 8, 4)  # (out, n_sb, 8 subblocks, 8 quads, 4)
    imp_q = imp.reshape(1, n_sb, 8, 8, 4).clamp(min=1e-12)
    grid = _get_const("iq3_s_grid", w.device)  # (512, 4), values in {1,3,5,7,9,11,13,15}
    grid_sq = (grid * grid).sum(dim=-1)  # (512,)

    signs = torch.where(ws < 0, -1.0, 1.0)
    aw = ws.abs()
    # Initial sub-block scale estimate from max abs / 15
    s_sb = aw.amax(dim=(-1, -2)) / 15.0  # (out, n_sb, 8)
    # 1st pass: nearest 4D grid point (V11 shared-memory CUDA kernel eliminates 8GB dots temp!)
    flat_aw = aw.reshape(-1, 4)
    flat_s = s_sb.unsqueeze(-1).expand(out_dim, n_sb, 8, 8).reshape(-1, 1).clamp(min=1e-30)
    from cuda_fused_ops import cuda_fused_available, fused_iq3_4d_argmax
    use_cu_iq3 = cuda_fused_available(w.device)
    if use_cu_iq3:
        idx = fused_iq3_4d_argmax(flat_aw, flat_s, grid, grid_sq).long()
    else:
        dots = flat_aw @ grid.T  # (M, 512)
        scores = dots - 0.5 * flat_s * grid_sq.unsqueeze(0)
        idx = scores.argmax(dim=-1)
    q = grid[idx].reshape(out_dim, n_sb, 8, 8, 4)
    # Weighted LS sub-block scale refine
    num = (imp_q * aw * q).sum(dim=(-1, -2))
    den = (imp_q * q * q).sum(dim=(-1, -2))
    s_sb = torch.where(den > 1e-30, num / den.clamp(min=1e-30), s_sb)

    # Quantize super-block d to FP16 and 4-bit odd scale (1 + 2*sc), sc in [0..15] -> max factor 31
    d = _to_f16_fp32(s_sb.amax(dim=-1, keepdim=True) / 31.0)
    sc_i = torch.where(d > 0, torch.clamp(torch.round(0.5 * (s_sb / d.clamp(min=1e-30) - 1.0)), 0.0, 15.0), torch.zeros_like(s_sb))
    db = d * (1.0 + 2.0 * sc_i)  # (out, n_sb, 8)
    # Final grid re-index under quantized db
    flat_db = db.unsqueeze(-1).expand(out_dim, n_sb, 8, 8).reshape(-1, 1)
    if use_cu_iq3:
        idx2 = fused_iq3_4d_argmax(flat_aw, flat_db, grid, grid_sq).long()
    else:
        idx2 = (dots - 0.5 * flat_db * grid_sq.unsqueeze(0)).argmax(dim=-1)
    q2 = grid[idx2].reshape(out_dim, n_sb, 8, 8, 4)
    return (db.unsqueeze(-1).unsqueeze(-1) * q2 * signs).reshape(out_dim, in_dim)


@torch.no_grad()
def _sim_iq3_xxs_chunk(w: torch.Tensor, imp: torch.Tensor) -> torch.Tensor:
    """Exact GPU simulator for IQ3_XXS: 8x32 sub-blocks, db = d_f16*(0.5+sc)*0.5, 256-entry 4D grid + 7-bit parity signs."""
    out_dim, in_dim = w.shape
    n_sb = in_dim // 256
    ws = w.reshape(out_dim, n_sb, 8, 8, 4)
    imp_q = imp.reshape(1, n_sb, 8, 8, 4).clamp(min=1e-12)
    grid = _get_const("iq3_xxs_grid", w.device)  # (256, 4), max val 62
    grid_sq = (grid * grid).sum(dim=-1)

    signs = torch.where(ws < 0, -1.0, 1.0)
    # Enforce even-parity sign constraint per 8-elem group (ksigns has even popcount!)
    signs8 = signs.reshape(out_dim, n_sb, 8, 4, 8)
    aw8 = ws.abs().reshape(out_dim, n_sb, 8, 4, 8)
    neg_cnt = (signs8 < 0).sum(dim=-1)
    odd_parity = (neg_cnt & 1) == 1
    min_pos = aw8.argmin(dim=-1, keepdim=True)
    flip_mask = torch.zeros_like(signs8, dtype=torch.bool).scatter_(-1, min_pos, odd_parity.unsqueeze(-1))
    signs = torch.where(flip_mask, -signs8, signs8).reshape(out_dim, n_sb, 8, 8, 4)

    eff_aw = (ws * signs).clamp(min=0.0)
    s_sb = eff_aw.amax(dim=(-1, -2)) / 62.0
    flat_aw = eff_aw.reshape(-1, 4)
    flat_s = s_sb.unsqueeze(-1).expand(out_dim, n_sb, 8, 8).reshape(-1, 1).clamp(min=1e-30)
    from cuda_fused_ops import cuda_fused_available, fused_iq3_4d_argmax
    use_cu_iq3 = cuda_fused_available(w.device)
    if use_cu_iq3:
        idx = fused_iq3_4d_argmax(flat_aw, flat_s, grid, grid_sq).long()
    else:
        dots = flat_aw @ grid.T
        idx = (dots - 0.5 * flat_s * grid_sq.unsqueeze(0)).argmax(dim=-1)
    q = grid[idx].reshape(out_dim, n_sb, 8, 8, 4)
    num = (imp_q * eff_aw * q).sum(dim=(-1, -2))
    den = (imp_q * q * q).sum(dim=(-1, -2))
    s_sb = torch.where(den > 1e-30, num / den.clamp(min=1e-30), s_sb)

    # db = d * (0.5 + sc) * 0.5, sc in [0..15] -> max factor 7.75
    d = _to_f16_fp32(s_sb.amax(dim=-1, keepdim=True) / 7.75)
    sc_i = torch.where(d > 0, torch.clamp(torch.round(2.0 * s_sb / d.clamp(min=1e-30) - 0.5), 0.0, 15.0), torch.zeros_like(s_sb))
    db = d * (0.5 + sc_i) * 0.5
    flat_db = db.unsqueeze(-1).expand(out_dim, n_sb, 8, 8).reshape(-1, 1)
    if use_cu_iq3:
        idx2 = fused_iq3_4d_argmax(flat_aw, flat_db, grid, grid_sq).long()
    else:
        idx2 = (dots - 0.5 * flat_db * grid_sq.unsqueeze(0)).argmax(dim=-1)
    q2 = grid[idx2].reshape(out_dim, n_sb, 8, 8, 4)
    return (db.unsqueeze(-1).unsqueeze(-1) * q2 * signs).reshape(out_dim, in_dim)


@torch.no_grad()
def _sim_32elem_chunk(w: torch.Tensor, imp: torch.Tensor, qtype: str) -> torch.Tensor:
    """Exact 32-element block simulators for Q4_0, Q8_0, MXFP4, IQ4_NL (V11 fused CUDA 27x-50x faster!)."""
    from cuda_fused_ops import cuda_fused_available, fused_32elem_multiclip
    if qtype in ("q8_0", "q4_0", "mxfp4", "iq4_nl") and cuda_fused_available(w.device):
        lv = lm = lc = None
        if qtype == "iq4_nl":
            lv = _get_const("iq4_nl", w.device)
            lm = 0.5 * (lv[:-1] + lv[1:])
        elif qtype == "mxfp4":
            lv = torch.tensor(_MXFP4_SORTED_VALS, device=w.device, dtype=torch.float32)
            lm = 0.5 * (lv[:-1] + lv[1:])
            lc = torch.tensor(_MXFP4_SORTED_CODES, device=w.device, dtype=torch.int32)
        out = fused_32elem_multiclip(w, imp, qtype, lut_vals=lv, lut_mids=lm, lut_codes=lc, want_w=True)
        assert out["w"] is not None
        return out["w"]

    out_dim, in_dim = w.shape
    n_b = in_dim // 32
    ws = w.reshape(out_dim, n_b, 32)
    imp_b = imp.reshape(1, n_b, 32).clamp(min=1e-12)

    if qtype == "q8_0":
        d = _to_f16_fp32(ws.abs().amax(dim=-1, keepdim=True) / 127.0)
        q = torch.where(d > 0, torch.clamp(torch.round(ws / d.clamp(min=1e-30)), -127.0, 127.0), torch.zeros_like(ws))
        return (d * q).reshape(out_dim, in_dim)

    if qtype == "q4_0":
        amax = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        best_err, best_wq = None, None
        for clip in (0.82, 0.88, 0.93, 0.97, 1.00):
            for sgn in (1.0, -1.0):
                d = (sgn * clip * amax) / 8.0
                for _ in range(2):
                    inv_d = torch.where(d.abs() > 1e-30, 1.0 / torch.where(d.abs() > 1e-30, d, torch.ones_like(d)), torch.zeros_like(d))
                    q = torch.clamp(torch.trunc(ws * inv_d + 8.5), 0.0, 15.0) - 8.0
                    num = (imp_b * ws * q).sum(dim=-1, keepdim=True)
                    den = (imp_b * q * q).sum(dim=-1, keepdim=True)
                    d = torch.where(den > 1e-30, num / den.clamp(min=1e-30), d)
                d = _to_f16_fp32(d)
                inv_d = torch.where(d.abs() > 1e-30, 1.0 / torch.where(d.abs() > 1e-30, d, torch.ones_like(d)), torch.zeros_like(d))
                wq = d * (torch.clamp(torch.trunc(ws * inv_d + 8.5), 0.0, 15.0) - 8.0)
                err = (imp_b * (ws - wq) ** 2).sum(dim=-1, keepdim=True)
                if best_err is None:
                    best_err, best_wq = err, wq
                else:
                    m = err < best_err
                    best_err = torch.where(m, err, best_err)
                    best_wq = torch.where(m, wq, best_wq)
        return best_wq.reshape(out_dim, in_dim)

    if qtype == "mxfp4":
        amax = ws.abs().amax(dim=-1, keepdim=True)
        e0 = torch.where(amax > 0, torch.floor(torch.log2(amax.clamp(min=1e-30))) - 2.0 + 127.0, torch.zeros_like(amax)).clamp(0.0, 254.0).to(torch.int32)
        vals = torch.tensor([-12., -8., -6., -4., -3., -2., -1., 0., 1., 2., 3., 4., 6., 8., 12.], device=w.device)
        mids = 0.5 * (vals[:-1] + vals[1:])
        best_err = None
        best_wq = None
        for de in (0, -1, -2, 1):
            ec = torch.where(amax > 0, (e0 + de).clamp(0, 254), torch.zeros_like(e0)).to(torch.uint8)
            dc = _e8m0_to_fp32_half_torch(ec)
            inv_d = torch.where(dc > 0, 1.0 / dc.clamp(min=1e-30), torch.zeros_like(dc))
            wq = dc * vals[torch.bucketize(ws * inv_d, mids)]
            err = (imp_b * (ws - wq) ** 2).sum(dim=-1, keepdim=True)
            if best_err is None:
                best_err, best_wq = err, wq
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                best_wq = torch.where(m, wq, best_wq)
        return best_wq.reshape(out_dim, in_dim)

    if qtype == "iq4_nl":
        kv = _get_const("iq4_nl", w.device)
        mids = 0.5 * (kv[:-1] + kv[1:])
        amax = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        best_wq = None
        best_err = None
        for clip in (0.82, 0.88, 0.93, 0.97, 1.00):
            for sgn in (1.0, -1.0):
                d = (sgn * clip * amax) / 127.0
                for _ in range(2):
                    inv_d = torch.where(d.abs() > 1e-30, 1.0 / torch.where(d.abs() > 1e-30, d, torch.ones_like(d)), torch.zeros_like(d))
                    q = kv[torch.bucketize(ws * inv_d, mids)]
                    num = (imp_b * ws * q).sum(dim=-1, keepdim=True)
                    den = (imp_b * q * q).sum(dim=-1, keepdim=True)
                    d = torch.where(den > 1e-30, num / den.clamp(min=1e-30), d)
                d = _to_f16_fp32(d)
                inv_d = torch.where(d.abs() > 1e-30, 1.0 / torch.where(d.abs() > 1e-30, d, torch.ones_like(d)), torch.zeros_like(d))
                wq = d * kv[torch.bucketize(ws * inv_d, mids)]
                diff = ws - wq
                err = (imp_b * diff * diff).sum(dim=-1, keepdim=True)
                if best_err is None:
                    best_err, best_wq = err, wq
                else:
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    best_wq = torch.where(better, wq, best_wq)
        return best_wq.reshape(out_dim, in_dim)

    raise ValueError(f"Unsupported 32-elem qtype: {qtype}")


@torch.no_grad()
def sim_quant_dequant_gpu(w: torch.Tensor, imp: torch.Tensor, qtype: str, chunk_rows: int = 4096) -> torch.Tensor:
    """Return exact simulated dequantized weight tensor for `qtype` (chunked to cap VRAM on huge vocab/MoE)."""
    if qtype in ("bf16", "f16", "f32"):
        if qtype == "bf16":
            return w.to(torch.bfloat16).float()
        if qtype == "f16":
            return w.to(torch.float16).float()
        return w.float()

    spec = GGML_SPECS[qtype]
    out_dim, in_dim = w.shape
    if in_dim % spec.block_size != 0:
        raise ValueError(f"in_dim={in_dim} not divisible by {qtype} block_size={spec.block_size}")

    # Smaller chunk for IQ3_S/IQ3_XXS only on PyTorch fallback (CUDA shared-mem kernel needs 0 (M,512) temp!)
    from cuda_fused_ops import cuda_fused_available
    if qtype in ("iq3_s", "iq3_xxs"):
        max_el = 16_777_216 if cuda_fused_available(w.device) else 262_144
    else:
        max_el = 16_777_216 if cuda_fused_available(w.device) else 4_194_304
    eff_chunk = max(1, min(chunk_rows, max_el // max(in_dim, 1)))
    if out_dim <= eff_chunk:
        return _sim_dispatch(w, imp, qtype)

    out = torch.empty_like(w)
    for r0 in range(0, out_dim, eff_chunk):
        r1 = min(r0 + eff_chunk, out_dim)
        out[r0:r1] = _sim_dispatch(w[r0:r1], imp, qtype)
    return out


def _sim_dispatch(w: torch.Tensor, imp: torch.Tensor, qtype: str) -> torch.Tensor:
    if qtype == "bf16":
        return w.to(torch.bfloat16).float()
    if qtype == "f16":
        return w.to(torch.float16).float()
    if qtype == "f32":
        return w.float()
    if qtype == "q4_K":
        return _sim_qkx2_chunk(w, imp, 15)
    if qtype == "q5_K":
        return _sim_qkx2_chunk(w, imp, 31)
    if qtype == "q6_K":
        return _sim_q6k_q3k_chunk(w, imp, -32, 31, 127)
    if qtype == "q3_K":
        return _sim_q6k_q3k_chunk(w, imp, -4, 3, 31)
    if qtype == "iq4_xs":
        return _sim_iq4_xs_chunk(w, imp)
    if qtype == "iq3_s":
        return _sim_iq3_s_chunk(w, imp)
    if qtype == "iq3_xxs":
        return _sim_iq3_xxs_chunk(w, imp)
    if qtype in ("q4_0", "q8_0", "mxfp4", "iq4_nl"):
        return _sim_32elem_chunk(w, imp, qtype)
    raise ValueError(f"Unknown qtype: {qtype}")


@torch.no_grad()
def sim_quant_mse(
    w: torch.Tensor,
    imp: torch.Tensor,
    qtype: str,
    chunk_rows: int = 4096,
) -> tuple[float, float]:
    """
    Exact activation-weighted quantization MSE for `qtype` (chunked, zero VRAM spike).
    Returns (abs_err, rel_err) where ref = sum_{i,j} w_{ij}^2 * imp_j.
    """
    spec = GGML_SPECS[qtype]
    out_dim, in_dim = w.shape
    imp_row = imp.reshape(1, in_dim).clamp(min=1e-12)
    max_el = 262_144 if qtype in ("iq3_s", "iq3_xxs") else 4_194_304
    eff_chunk = max(1, min(chunk_rows, max_el // max(in_dim, 1)))
    if in_dim % spec.block_size != 0:
        raise ValueError(f"in_dim={in_dim} not divisible by {qtype} block_size={spec.block_size}")

    err_acc = 0.0
    ref_acc = 0.0
    for r0 in range(0, out_dim, eff_chunk):
        r1 = min(r0 + eff_chunk, out_dim)
        wc = w[r0:r1]
        wq = _sim_dispatch(wc, imp, qtype)
        diff = wc - wq
        err_acc += float(((diff * diff) * imp_row).sum().item())
        ref_acc += float(((wc * wc) * imp_row).sum().item())
    return err_acc, err_acc / (ref_acc + 1e-30)


@torch.no_grad()
def q4k_fast_per_sb_mse(w: torch.Tensor, imp: torch.Tensor, include_q8k: bool = True, kappa_x: float = 4.5) -> torch.Tensor:
    """
    Fast vectorized per-superblock Q4_K + optional Q8_K activation quantization MSE (n_sb,).
    Used inside hot gauge search loops; exact FP16 (d, dmin) + 6-bit (sc, mn).
    """
    out_dim, in_dim = w.shape
    n_sb = in_dim // 256
    ws = w.reshape(out_dim, n_sb, 8, 32)
    imp_sb = imp.reshape(1, n_sb, 8, 32)
    wmin = ws.amin(dim=-1).clamp(max=0.0)
    wmax = ws.amax(dim=-1).clamp(min=0.0)
    raw_sc = ((wmax - wmin) / 15.0).clamp(min=1e-30)
    raw_mn = (-wmin).clamp(min=0.0)
    d_sc = _to_f16_fp32(raw_sc.amax(dim=-1, keepdim=True) / 63.0).clamp(min=1e-30)
    sc_q = (torch.clamp(torch.round(raw_sc / d_sc), 0.0, 63.0) * d_sc).unsqueeze(-1).clamp(min=1e-30)
    d_mn = _to_f16_fp32(raw_mn.amax(dim=-1, keepdim=True) / 63.0).clamp(min=1e-30)
    mn_q = (torch.clamp(torch.round(raw_mn / d_mn), 0.0, 63.0) * d_mn).unsqueeze(-1)
    q = torch.clamp(torch.round((ws + mn_q) / sc_q), 0.0, 15.0)
    diff = ws - (q * sc_q - mn_q)
    w_mse = ((diff * diff) * imp_sb).sum(dim=(0, 2, 3))
    if not include_q8k:
        return w_mse
    # Q8_K activation noise term: (delta_x^2 / 12) * sum_{j in B_m} ||W_{:,j}||_2^2
    # where delta_x = (kappa_x / 127) * max_{j in B_m} sqrt(imp_j)
    act_peak_sq = imp_sb.amax(dim=(2, 3)).squeeze(0)  # (n_sb,)
    delta_x_sq = ((kappa_x / 127.0) ** 2) * act_peak_sq
    w_energy = (ws * ws).sum(dim=(0, 2, 3))
    return w_mse + (delta_x_sq / 12.0) * w_energy


# ---------------------------------------------------------------------------
# V4 Direct GPU-Native Bit-Exact GGML Packers & Alternating Super-Block Polish
# Eliminates CPU `llama-quantize.exe` completely!
# ---------------------------------------------------------------------------
V4_PACKABLE_QTYPES = ("q4_0", "q8_0", "mxfp4", "iq4_nl", "q4_K", "q5_K", "q6_K", "iq4_xs", "iq3_s", "iq3_xxs")

_MXFP4_SORTED_VALS = (-12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
_MXFP4_SORTED_CODES = (15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7)


def _safe_f16(x: torch.Tensor) -> torch.Tensor:
    """Sanitize finite FP16 tensor (guarantees 0 NaN/Inf scales on disk)."""
    return torch.nan_to_num(x, nan=0.0, posinf=65504.0, neginf=-65504.0).clamp(-65504.0, 65504.0).to(torch.float16)


def _f16_to_u8_pair(x_f16: torch.Tensor) -> torch.Tensor:
    """View (N, 1) or (N,) float16 tensor as contiguous (N, 2) little-endian uint8."""
    return x_f16.reshape(-1, 1).contiguous().view(torch.uint8)


def _pack_q4k_scales_gpu(sc_i: torch.Tensor, mn_i: torch.Tensor) -> torch.Tensor:
    """Pack (N, 8) int32 sc, mn in [0, 63] into exact (N, 12) uint8 Q4_K/Q5_K scale bytes."""
    sc = sc_i.to(torch.int32).clamp(0, 63)
    mn = mn_i.to(torch.int32).clamp(0, 63)
    sc_lo, sc_hi = sc[:, :4], sc[:, 4:]
    mn_lo, mn_hi = mn[:, :4], mn[:, 4:]
    b0 = (sc_lo & 0x3F) | ((sc_hi & 0x30) << 2)
    b1 = (mn_lo & 0x3F) | ((mn_hi & 0x30) << 2)
    b2 = (sc_hi & 0x0F) | ((mn_hi & 0x0F) << 4)
    return torch.cat([b0, b1, b2], dim=-1).to(torch.uint8)


def _safe_inv(x: torch.Tensor) -> torch.Tensor:
    nz = x.abs() > 1e-30
    return torch.where(nz, 1.0 / torch.where(nz, x, torch.ones_like(x)), torch.zeros_like(x))


@torch.no_grad()
def _fit_qkx2_params(
    w: torch.Tensor,
    imp: torch.Tensor,
    qmax: int,
    refine_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fit & alternating-polish Q4_K (qmax=15) or Q5_K (qmax=31) parameters on GPU.
    Returns (d_f16: (N,1), dmin_f16: (N,1), sc_i: (N,8) int32, mn_i: (N,8) int32, q_i: (N,8,32) int32)
    where N = out_dim * (in_dim // 256).
    """
    out_dim, in_dim = w.shape
    from cuda_fused_ops import cuda_fused_available, fused_fit_qkx2_256
    if cuda_fused_available(w.device) and (in_dim % 256 == 0):
        d_f16, dm_f16, sc_i, mn_i, q_i, _ = fused_fit_qkx2_256(w, imp, qmax, refine_iters=refine_iters, want_what=False)
        return d_f16, dm_f16, sc_i, mn_i, q_i
    n_sb = in_dim // 256
    n = out_dim * n_sb
    ws = w.reshape(n, 8, 32)
    imp_sb = imp.reshape(1, n_sb, 8, 32).expand(out_dim, n_sb, 8, 32).reshape(n, 8, 32).clamp(min=1e-12)
    qmax_f = float(qmax)

    # 6-point clip search + exact 2x2 weighted LS per 32-elem sub-block
    # Combine direct Hessian importance imp_sb (exact KLD objective) with mild outlier focus on clip init
    wmin = ws.amin(dim=-1, keepdim=True).clamp(max=0.0)
    wmax = ws.amax(dim=-1, keepdim=True).clamp(min=0.0)
    wsum = imp_sb.sum(dim=-1, keepdim=True).clamp(min=1e-30)
    wx = (imp_sb * ws).sum(dim=-1, keepdim=True)

    best_err = None
    best_sc = None
    best_mn = None
    for clip in (1.0, 0.96, 0.91, 0.85, 0.78, 0.70):
        mn0 = (-wmin * clip).clamp(min=0.0)
        sc0 = ((wmax * clip + mn0) / qmax_f).clamp(min=1e-30)
        q = torch.clamp(torch.round((ws + mn0) / sc0), 0.0, qmax_f)
        wq = (imp_sb * q).sum(dim=-1, keepdim=True)
        wqq = (imp_sb * q * q).sum(dim=-1, keepdim=True)
        wqx = (imp_sb * q * ws).sum(dim=-1, keepdim=True)
        det = wsum * wqq - wq * wq
        valid = det > 1e-24
        sc_ls = torch.where(valid, (wsum * wqx - wq * wx) / det.clamp(min=1e-24), sc0).clamp(min=0.0)
        mn_ls = torch.where(valid, (wq * wqx - wqq * wx) / det.clamp(min=1e-24), mn0).clamp(min=0.0)
        q2 = torch.where(sc_ls > 1e-30, torch.clamp(torch.round((ws + mn_ls) / sc_ls.clamp(min=1e-30)), 0.0, qmax_f), torch.zeros_like(ws))
        diff = ws - (sc_ls * q2 - mn_ls)
        err = (imp_sb * diff * diff).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_sc, best_mn = err, sc_ls, mn_ls
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc_ls, best_sc)
            best_mn = torch.where(better, mn_ls, best_mn)

    raw_sc = best_sc.squeeze(-1)  # (n, 8)
    raw_mn = best_mn.squeeze(-1)  # (n, 8)

    d_f16 = _safe_f16(raw_sc.amax(dim=-1, keepdim=True) / 63.0)
    dmin_f16 = _safe_f16(raw_mn.amax(dim=-1, keepdim=True) / 63.0)
    d = d_f16.float()
    dmin = dmin_f16.float()
    sc_i = torch.where(d > 0, torch.clamp(torch.round(raw_sc / d.clamp(min=1e-30)), 0.0, 63.0), torch.zeros_like(raw_sc)).to(torch.int32)
    mn_i = torch.where(dmin > 0, torch.clamp(torch.round(raw_mn / dmin.clamp(min=1e-30)), 0.0, 63.0), torch.zeros_like(raw_mn)).to(torch.int32)

    dl = (d * sc_i.float()).unsqueeze(-1)
    ml = (dmin * mn_i.float()).unsqueeze(-1)
    q = torch.where(dl > 0, torch.clamp(torch.round((ws + ml) / dl.clamp(min=1e-30)), 0.0, qmax_f), torch.zeros_like(ws))

    # Alternating super-block coordinate refinement (monotonically non-increasing weighted MSE!)
    for _ in range(refine_iters):
        # Step A: Joint closed-form FP16 (d, dmin) solve across all 256 elements of each super-block
        u = sc_i.float().unsqueeze(-1) * q  # (n, 8, 32)
        v = mn_i.float().unsqueeze(-1).expand_as(ws)
        cur_diff = ws - (d.unsqueeze(-1) * u - dmin.unsqueeze(-1) * v)
        cur_sb_err = (imp_sb * cur_diff * cur_diff).sum(dim=(1, 2), keepdim=True)  # (n, 1, 1)

        suu = (imp_sb * u * u).sum(dim=(1, 2))
        suv = (imp_sb * u * v).sum(dim=(1, 2))
        svv = (imp_sb * v * v).sum(dim=(1, 2))
        sux = (imp_sb * u * ws).sum(dim=(1, 2))
        svx = (imp_sb * v * ws).sum(dim=(1, 2))
        det2 = suu * svv - suv * suv
        ok2 = det2 > 1e-24
        d_new = torch.where(ok2, (svv * sux - suv * svx) / det2.clamp(min=1e-24), torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.squeeze(-1)))
        dm_new = torch.where(ok2, (suv * sux - suu * svx) / det2.clamp(min=1e-24), torch.where(svv > 1e-24, -svx / svv.clamp(min=1e-24), dmin.squeeze(-1)))
        d_cand_f16 = _safe_f16(d_new.clamp(min=0.0)).unsqueeze(-1)
        dm_cand_f16 = _safe_f16(dm_new.clamp(min=0.0)).unsqueeze(-1)
        d_c, dm_c = d_cand_f16.float(), dm_cand_f16.float()
        dl_c = (d_c * sc_i.float()).unsqueeze(-1)
        ml_c = (dm_c * mn_i.float()).unsqueeze(-1)
        q_c = torch.where(dl_c > 0, torch.clamp(torch.round((ws + ml_c) / dl_c.clamp(min=1e-30)), 0.0, qmax_f), torch.zeros_like(ws))
        cand_diff = ws - (dl_c * q_c - ml_c)
        cand_sb_err = (imp_sb * cand_diff * cand_diff).sum(dim=(1, 2), keepdim=True)
        accept = (cand_sb_err < cur_sb_err).squeeze(-1)  # (n, 1)
        d_f16 = torch.where(accept, d_cand_f16, d_f16)
        dmin_f16 = torch.where(accept, dm_cand_f16, dmin_f16)
        d, dmin = d_f16.float(), dmin_f16.float()
        q = torch.where(accept.unsqueeze(-1), q_c, q)

        # Step B: Exact 4-corner discrete 6-bit (sc_i, mn_i) polish per 32-elem sub-block
        wq = (imp_sb * q).sum(dim=-1, keepdim=True)
        wqq = (imp_sb * q * q).sum(dim=-1, keepdim=True)
        wqx = (imp_sb * q * ws).sum(dim=-1, keepdim=True)
        det_s = wsum * wqq - wq * wq
        ok_s = det_s > 1e-24
        sc_cont = torch.where(ok_s, (wsum * wqx - wq * wx) / det_s.clamp(min=1e-24), (d * sc_i.float()).unsqueeze(-1)).clamp(min=0.0).squeeze(-1)
        mn_cont = torch.where(ok_s, (wq * wqx - wqq * wx) / det_s.clamp(min=1e-24), (dmin * mn_i.float()).unsqueeze(-1)).clamp(min=0.0).squeeze(-1)
        sc_flt = torch.where(d > 0, sc_cont / d.clamp(min=1e-30), torch.zeros_like(sc_cont))
        mn_flt = torch.where(dmin > 0, mn_cont / dmin.clamp(min=1e-30), torch.zeros_like(mn_cont))
        sc_f = torch.floor(sc_flt).clamp(0.0, 63.0).to(torch.int32)
        mn_f = torch.floor(mn_flt).clamp(0.0, 63.0).to(torch.int32)

        dl_cur = (d * sc_i.float()).unsqueeze(-1)
        ml_cur = (dmin * mn_i.float()).unsqueeze(-1)
        best_sub_err = (imp_sb * (ws - (dl_cur * q - ml_cur)) ** 2).sum(dim=-1)  # (n, 8)
        best_sc_i, best_mn_i, best_q = sc_i, mn_i, q
        for ds in (0, 1):
            sc_try = (sc_f + ds).clamp(0, 63)
            dl_try = (d * sc_try.float()).unsqueeze(-1)
            for dm in (0, 1):
                mn_try = (mn_f + dm).clamp(0, 63)
                ml_try = (dmin * mn_try.float()).unsqueeze(-1)
                q_try = torch.where(dl_try > 0, torch.clamp(torch.round((ws + ml_try) / dl_try.clamp(min=1e-30)), 0.0, qmax_f), torch.zeros_like(ws))
                err_try = (imp_sb * (ws - (dl_try * q_try - ml_try)) ** 2).sum(dim=-1)
                imp_m = err_try < best_sub_err
                best_sub_err = torch.where(imp_m, err_try, best_sub_err)
                best_sc_i = torch.where(imp_m, sc_try, best_sc_i)
                best_mn_i = torch.where(imp_m, mn_try, best_mn_i)
                best_q = torch.where(imp_m.unsqueeze(-1), q_try, best_q)
        sc_i, mn_i, q = best_sc_i, best_mn_i, best_q

    return d_f16, dmin_f16, sc_i, mn_i, q.to(torch.int32)


@torch.no_grad()
def _pack_qkx2_from_params(
    d_f16: torch.Tensor,
    dmin_f16: torch.Tensor,
    sc_i: torch.Tensor,
    mn_i: torch.Tensor,
    q_i: torch.Tensor,
    qmax: int,
) -> torch.Tensor:
    """Pack (d_f16, dmin_f16, sc_i, mn_i, q_i) into exact (N, 144) [Q4_K] or (N, 176) [Q5_K] uint8 bytes."""
    n = sc_i.shape[0]
    d_u8 = _f16_to_u8_pair(d_f16)
    dm_u8 = _f16_to_u8_pair(dmin_f16)
    sc_u8 = _pack_q4k_scales_gpu(sc_i, mn_i)  # (n, 12)
    qp = q_i.clamp(0, qmax).reshape(n, 4, 2, 32)
    qs = ((qp[:, :, 0, :] & 0x0F) | ((qp[:, :, 1, :] & 0x0F) << 4)).reshape(n, 128).to(torch.uint8)
    if qmax == 15:
        return torch.cat([d_u8, dm_u8, sc_u8, qs], dim=-1)
    shifts = torch.arange(8, device=q_i.device, dtype=torch.int32).view(1, 8, 1)
    qh = (((q_i.clamp(0, 31) >> 4) & 1) << shifts).sum(dim=1).to(torch.uint8)  # (n, 32)
    return torch.cat([d_u8, dm_u8, sc_u8, qh, qs], dim=-1)


@torch.no_grad()
def _pack_q6k_chunk(w: torch.Tensor, imp: torch.Tensor, refine_iters: int = 2) -> torch.Tensor:
    out_dim, in_dim = w.shape
    n_sb = in_dim // 256
    n = out_dim * n_sb
    from cuda_fused_ops import cuda_fused_available, fused_fit_q6k_256
    if cuda_fused_available(w.device) and (in_dim % 256 == 0):
        d_f16, s_i, q_i, _ = fused_fit_q6k_256(w, imp, n_clips=1, refine_iters=refine_iters, want_what=False)
        return _pack_q6k_from_params(d_f16, s_i, q_i.float()).reshape(n, 210)
    ws = w.reshape(n, 16, 16)
    imp_sb = imp.reshape(1, n_sb, 16, 16).expand(out_dim, n_sb, 16, 16).reshape(n, 16, 16).clamp(min=1e-12)

    idx_max = ws.abs().argmax(dim=-1, keepdim=True)
    s = torch.gather(ws, -1, idx_max) / -32.0
    for _ in range(2):
        inv_s = _safe_inv(s)
        q = torch.clamp(torch.round(ws * inv_s), -32.0, 31.0)
        num = (imp_sb * ws * q).sum(dim=-1, keepdim=True)
        den = (imp_sb * q * q).sum(dim=-1, keepdim=True)
        s = torch.where(den > 1e-30, num / den.clamp(min=1e-30), s)
    s_sb = s.squeeze(-1)  # (n, 16)
    d_f16 = _safe_f16(s_sb.abs().amax(dim=-1, keepdim=True) / 127.0)
    d = d_f16.float()
    s_i = torch.where(d > 0, torch.clamp(torch.round(s_sb / d.clamp(min=1e-30)), -128.0, 127.0), torch.zeros_like(s_sb)).to(torch.int32)
    dl = (d * s_i.float()).unsqueeze(-1)
    q = torch.clamp(torch.round(ws * _safe_inv(dl)), -32.0, 31.0)

    for _ in range(refine_iters):
        u = s_i.float().unsqueeze(-1) * q
        cur_err = (imp_sb * (ws - d.unsqueeze(-1) * u) ** 2).sum(dim=(1, 2), keepdim=True)
        suu = (imp_sb * u * u).sum(dim=(1, 2), keepdim=True)
        sux = (imp_sb * u * ws).sum(dim=(1, 2), keepdim=True)
        d_cand_f16 = _safe_f16(torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.unsqueeze(-1))).squeeze(-1)
        d_c = d_cand_f16.float()
        dl_c = (d_c * s_i.float()).unsqueeze(-1)
        q_c = torch.clamp(torch.round(ws * _safe_inv(dl_c)), -32.0, 31.0)
        cand_err = (imp_sb * (ws - dl_c * q_c) ** 2).sum(dim=(1, 2), keepdim=True)
        acc = (cand_err < cur_err).squeeze(-1)
        d_f16 = torch.where(acc, d_cand_f16, d_f16)
        d = d_f16.float()
        q = torch.where(acc.unsqueeze(-1), q_c, q)

        # Polish int8 sub-scales
        num = (imp_sb * ws * q).sum(dim=-1)
        den = (imp_sb * q * q).sum(dim=-1)
        sc_flt = torch.where((den > 1e-30) & (d.abs() > 1e-30), (num / den.clamp(min=1e-30)) / torch.where(d.abs() > 1e-30, d, torch.ones_like(d)), s_i.float())
        sc_f = torch.floor(sc_flt).clamp(-128.0, 127.0).to(torch.int32)
        best_e = (imp_sb * (ws - (d * s_i.float()).unsqueeze(-1) * q) ** 2).sum(dim=-1)
        best_s, best_q = s_i, q
        for ds in (0, 1):
            st = (sc_f + ds).clamp(-128, 127)
            dlt = (d * st.float()).unsqueeze(-1)
            qt = torch.clamp(torch.round(ws * _safe_inv(dlt)), -32.0, 31.0)
            et = (imp_sb * (ws - dlt * qt) ** 2).sum(dim=-1)
            m = et < best_e
            best_e = torch.where(m, et, best_e)
            best_s = torch.where(m, st, best_s)
            best_q = torch.where(m.unsqueeze(-1), qt, best_q)
        s_i, q = best_s, best_q

    u_i = (q.to(torch.int32) + 32).clamp(0, 63).reshape(n, 2, 4, 32)
    ql0 = (u_i[:, :, 0, :] & 0x0F) | ((u_i[:, :, 2, :] & 0x0F) << 4)
    ql1 = (u_i[:, :, 1, :] & 0x0F) | ((u_i[:, :, 3, :] & 0x0F) << 4)
    ql = torch.cat([ql0, ql1], dim=-1).reshape(n, 128).to(torch.uint8)
    qh = (
        ((u_i[:, :, 0, :] >> 4) & 3)
        | (((u_i[:, :, 1, :] >> 4) & 3) << 2)
        | (((u_i[:, :, 2, :] >> 4) & 3) << 4)
        | (((u_i[:, :, 3, :] >> 4) & 3) << 6)
    ).reshape(n, 64).to(torch.uint8)
    sc_u8 = s_i.to(torch.int8).view(torch.uint8).reshape(n, 16)
    d_u8 = _f16_to_u8_pair(d_f16)
    return torch.cat([ql, qh, sc_u8, d_u8], dim=-1)


@torch.no_grad()
def _pack_iq4_xs_chunk(w: torch.Tensor, imp: torch.Tensor, refine_iters: int = 2) -> torch.Tensor:
    out_dim, in_dim = w.shape
    n_sb = in_dim // 256
    n = out_dim * n_sb
    kv = _get_const("iq4_nl", w.device)
    mids = 0.5 * (kv[:-1] + kv[1:])
    from cuda_fused_ops import cuda_fused_available, fused_fit_iq4xs_256
    if cuda_fused_available(w.device) and (in_dim % 256 == 0):
        d_f16, ls_signed, idx, _ = fused_fit_iq4xs_256(w, imp, kv, mids, n_dclips=1, refine_iters=refine_iters, want_what=False)
        return _pack_iq4_xs_from_params(d_f16, ls_signed, idx).reshape(n, 136)
    ws = w.reshape(n, 8, 32)
    imp_sb = imp.reshape(1, n_sb, 8, 32).expand(out_dim, n_sb, 8, 32).reshape(n, 8, 32).clamp(min=1e-12)

    amax = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    best_s = None
    best_err = None
    for sgn in (1.0, -1.0):
        s0 = (sgn * amax) / 127.0
        for _ in range(2):
            idx = torch.bucketize(ws * _safe_inv(s0), mids)
            q = kv[idx]
            num = (imp_sb * ws * q).sum(dim=-1, keepdim=True)
            den = (imp_sb * q * q).sum(dim=-1, keepdim=True)
            s0 = torch.where(den > 1e-30, num / den.clamp(min=1e-30), s0)
        idx = torch.bucketize(ws * _safe_inv(s0), mids)
        err = (imp_sb * (ws - s0 * kv[idx]) ** 2).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s0
        else:
            m = err < best_err
            best_err = torch.where(m, err, best_err)
            best_s = torch.where(m, s0, best_s)

    s_sb = best_s.squeeze(-1)  # (n, 8)
    d_f16 = _safe_f16(s_sb.abs().amax(dim=-1, keepdim=True) / 31.0)
    d = d_f16.float()
    ls_signed = torch.where(d > 0, torch.clamp(torch.round(s_sb / d.clamp(min=1e-30)), -32.0, 31.0), torch.zeros_like(s_sb)).to(torch.int32)
    dl = (d * ls_signed.float()).unsqueeze(-1)
    idx = torch.bucketize(ws * _safe_inv(dl), mids)

    for _ in range(refine_iters):
        u = ls_signed.float().unsqueeze(-1) * kv[idx]
        cur_err = (imp_sb * (ws - d.unsqueeze(-1) * u) ** 2).sum(dim=(1, 2), keepdim=True)
        suu = (imp_sb * u * u).sum(dim=(1, 2), keepdim=True)
        sux = (imp_sb * u * ws).sum(dim=(1, 2), keepdim=True)
        d_cand_f16 = _safe_f16(torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.unsqueeze(-1)).clamp(min=0.0)).squeeze(-1)
        d_c = d_cand_f16.float()
        dl_c = (d_c * ls_signed.float()).unsqueeze(-1)
        idx_c = torch.bucketize(ws * _safe_inv(dl_c), mids)
        cand_err = (imp_sb * (ws - dl_c * kv[idx_c]) ** 2).sum(dim=(1, 2), keepdim=True)
        acc = (cand_err < cur_err).squeeze(-1)
        d_f16 = torch.where(acc, d_cand_f16, d_f16)
        d = d_f16.float()
        idx = torch.where(acc.unsqueeze(-1), idx_c, idx)

        # Polish signed 6-bit ls_signed in [-32, 31] (plus sign flip check!)
        q = kv[idx]
        num = (imp_sb * ws * q).sum(dim=-1)
        den = (imp_sb * q * q).sum(dim=-1)
        sc_flt = torch.where((den > 1e-30) & (d > 0), (num / den.clamp(min=1e-30)) / d.clamp(min=1e-30), ls_signed.float())
        sc_f = torch.floor(sc_flt).clamp(-32.0, 31.0).to(torch.int32)
        best_e = (imp_sb * (ws - (d * ls_signed.float()).unsqueeze(-1) * kv[idx]) ** 2).sum(dim=-1)
        best_ls, best_idx = ls_signed, idx
        for cand_ls in (sc_f, (sc_f + 1).clamp(-32, 31), (-ls_signed).clamp(-32, 31)):
            dlt = (d * cand_ls.float()).unsqueeze(-1)
            it = torch.bucketize(ws * _safe_inv(dlt), mids)
            et = (imp_sb * (ws - dlt * kv[it]) ** 2).sum(dim=-1)
            m = et < best_e
            best_e = torch.where(m, et, best_e)
            best_ls = torch.where(m, cand_ls, best_ls)
            best_idx = torch.where(m.unsqueeze(-1), it, best_idx)
        ls_signed, idx = best_ls, best_idx

    ls_u = (ls_signed + 32).clamp(0, 63)  # (n, 8)
    shifts = torch.arange(0, 16, 2, device=w.device, dtype=torch.int32).view(1, 8)
    sh_u16 = (((ls_u >> 4) & 0x03) << shifts).sum(dim=-1).to(torch.uint16).contiguous().view(torch.uint8).reshape(n, 2)
    sl_42 = ls_u.reshape(n, 4, 2)
    sl_u8 = ((sl_42[:, :, 0] & 0x0F) | ((sl_42[:, :, 1] & 0x0F) << 4)).to(torch.uint8)
    idx_i32 = idx.to(torch.int32)
    qs = ((idx_i32[:, :, :16] & 0x0F) | ((idx_i32[:, :, 16:] & 0x0F) << 4)).reshape(n, 128).to(torch.uint8)
    d_u8 = _f16_to_u8_pair(d_f16)
    return torch.cat([d_u8, sh_u16, sl_u8, qs], dim=-1)


@torch.no_grad()
def _pack_iq3_s_chunk(w: torch.Tensor, imp: torch.Tensor, refine_iters: int = 2) -> torch.Tensor:
    out_dim, in_dim = w.shape
    n_sb = in_dim // 256
    n = out_dim * n_sb
    ws = w.reshape(n, 8, 8, 4)
    imp_q = imp.reshape(1, n_sb, 8, 8, 4).expand(out_dim, n_sb, 8, 8, 4).reshape(n, 8, 8, 4).clamp(min=1e-12)
    grid = _get_const("iq3_s_grid", w.device)  # (512, 4)
    grid_sq = (grid * grid).sum(dim=-1)  # (512,)

    is_neg = ws < 0
    aw = ws.abs()
    s_sb = aw.amax(dim=(-1, -2)) / 15.0  # (n, 8)
    flat_aw = aw.reshape(-1, 4)
    flat_s = s_sb.unsqueeze(-1).expand(n, 8, 8).reshape(-1, 1).clamp(min=1e-30)
    dots = flat_aw @ grid.T
    idx = (dots - 0.5 * flat_s * grid_sq.unsqueeze(0)).argmax(dim=-1)
    q = grid[idx].reshape(n, 8, 8, 4)
    num = (imp_q * aw * q).sum(dim=(-1, -2))
    den = (imp_q * q * q).sum(dim=(-1, -2))
    s_sb = torch.where(den > 1e-30, num / den.clamp(min=1e-30), s_sb)

    d_f16 = _safe_f16(s_sb.amax(dim=-1, keepdim=True) / 31.0)
    d = d_f16.float()
    sc_i = torch.where(d > 0, torch.clamp(torch.round(0.5 * (s_sb / d.clamp(min=1e-30) - 1.0)), 0.0, 15.0), torch.zeros_like(s_sb)).to(torch.int32)
    db = d * (1.0 + 2.0 * sc_i.float())
    flat_db = db.unsqueeze(-1).expand(n, 8, 8).reshape(-1, 1)
    idx = (dots - 0.5 * flat_db * grid_sq.unsqueeze(0)).argmax(dim=-1)

    for _ in range(refine_iters):
        q = grid[idx].reshape(n, 8, 8, 4)
        u = (1.0 + 2.0 * sc_i.float()).unsqueeze(-1).unsqueeze(-1) * q
        cur_err = (imp_q * (aw - d.unsqueeze(-1).unsqueeze(-1) * u) ** 2).sum(dim=(1, 2, 3))
        suu = (imp_q * u * u).sum(dim=(1, 2, 3))
        sux = (imp_q * u * aw).sum(dim=(1, 2, 3))
        d_cand_f16 = _safe_f16(torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.squeeze(-1)).clamp(min=0.0)).unsqueeze(-1)
        d_c = d_cand_f16.float()
        db_c = d_c * (1.0 + 2.0 * sc_i.float())
        idx_c = (dots - 0.5 * db_c.unsqueeze(-1).expand(n, 8, 8).reshape(-1, 1) * grid_sq.unsqueeze(0)).argmax(dim=-1)
        q_c = grid[idx_c].reshape(n, 8, 8, 4)
        cand_err = (imp_q * (aw - db_c.unsqueeze(-1).unsqueeze(-1) * q_c) ** 2).sum(dim=(1, 2, 3))
        acc = (cand_err < cur_err).unsqueeze(-1)
        d_f16 = torch.where(acc, d_cand_f16, d_f16)
        d = d_f16.float()
        idx = torch.where(acc.unsqueeze(-1).expand(n, 8, 8).reshape(-1), idx_c, idx)

        # Polish 4-bit odd scale sc_i in [0, 15]
        q = grid[idx].reshape(n, 8, 8, 4)
        num = (imp_q * aw * q).sum(dim=(-1, -2))
        den = (imp_q * q * q).sum(dim=(-1, -2))
        s_opt = torch.where(den > 1e-30, num / den.clamp(min=1e-30), d * (1.0 + 2.0 * sc_i.float()))
        sc_flt = torch.where(d > 0, 0.5 * (s_opt / d.clamp(min=1e-30) - 1.0), torch.zeros_like(s_opt))
        sc_f = torch.floor(sc_flt).clamp(0.0, 15.0).to(torch.int32)
        best_e = (imp_q * (aw - (d * (1.0 + 2.0 * sc_i.float())).unsqueeze(-1).unsqueeze(-1) * q) ** 2).sum(dim=(-1, -2))
        best_sc = sc_i
        best_idx = idx.reshape(n, 8, 8)
        dots_88 = dots.reshape(n, 8, 8, 512)
        for ds in (0, 1):
            st = (sc_f + ds).clamp(0, 15)
            dbt = d * (1.0 + 2.0 * st.float())
            it = (dots_88 - 0.5 * dbt.unsqueeze(-1).unsqueeze(-1) * grid_sq.view(1, 1, 1, 512)).argmax(dim=-1)
            qt = grid[it]
            et = (imp_q * (aw - dbt.unsqueeze(-1).unsqueeze(-1) * qt) ** 2).sum(dim=(-1, -2))
            m = et < best_e
            best_e = torch.where(m, et, best_e)
            best_sc = torch.where(m, st, best_sc)
            best_idx = torch.where(m.unsqueeze(-1), it, best_idx)
        sc_i = best_sc
        idx = best_idx.reshape(-1)

    idx_64 = idx.reshape(n, 64).to(torch.int32)
    qs = (idx_64 & 0xFF).to(torch.uint8)
    bit8 = torch.arange(8, device=w.device, dtype=torch.int32).view(1, 1, 8)
    qh = (((idx_64.reshape(n, 8, 8) >> 8) & 1) << bit8).sum(dim=-1).to(torch.uint8)
    signs_b = (is_neg.reshape(n, 32, 8).to(torch.int32) << bit8).sum(dim=-1).to(torch.uint8)
    sc_42 = sc_i.reshape(n, 4, 2)
    scales_b = ((sc_42[:, :, 0] & 0x0F) | ((sc_42[:, :, 1] & 0x0F) << 4)).to(torch.uint8)
    d_u8 = _f16_to_u8_pair(d_f16)
    return torch.cat([d_u8, qs, qh, signs_b, scales_b], dim=-1)


@torch.no_grad()
def _project_even_parity_signs_8(
    w8: torch.Tensor,
    imp8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact weighted optimal even-parity sign projection per 8-element group (`ksigns_iq2xs[128]`):
      For each 8-elem group, starts from unconstrained `is_neg = (w8 < 0)`.
      If popcount(is_neg) is odd, flips the single coordinate minimizing weighted flip impact `imp8 * |w8|`.
    Returns `(is_neg: bool[..., 8], signs: float32[..., 8])` guaranteed even parity!
    """
    is_neg = w8 < 0.0
    odd = (is_neg.sum(dim=-1) & 1) == 1
    cost = imp8 * w8.abs()
    min_pos = cost.argmin(dim=-1, keepdim=True)
    flip_mask = torch.zeros_like(is_neg).scatter_(-1, min_pos, odd.unsqueeze(-1))
    is_neg = is_neg ^ flip_mask
    signs = torch.where(is_neg, -1.0, 1.0)
    return is_neg, signs


@torch.no_grad()
def _pack_iq3_xxs_from_params(
    d_f16: torch.Tensor,
    sc_i: torch.Tensor,
    idx_64: torch.Tensor,
    is_neg_256: torch.Tensor,
) -> torch.Tensor:
    """
    Bit-exact GPU packer for IQ3_XXS (98 B / 256 elems):
      d: f16 (2B), qs: u8[64], scales_and_signs: u32[8] (32B).
    Requires `is_neg_256` to have even popcount in every 8-element group!
    Since `ksigns_iq2xs[idx] & 0x7F == idx` and bit 7 is the exact even-parity bit,
    the 7-bit table index for any even-parity 8-bit sign mask is simply bits 0..6!
    """
    n = sc_i.shape[0]
    dev = sc_i.device
    d_u8 = _f16_to_u8_pair(d_f16)
    qs = idx_64.reshape(n, 64).clamp(0, 255).to(torch.uint8)
    bit7 = torch.arange(7, device=dev, dtype=torch.int32).view(1, 1, 1, 7)
    neg_848 = is_neg_256.reshape(n, 8, 4, 8)
    s_idx = (neg_848[..., :7].to(torch.int32) << bit7).sum(dim=-1)  # (n, 8, 4) in [0..127]
    sc_cl = sc_i.reshape(n, 8).to(torch.int32).clamp(0, 15)
    u32 = (
        (s_idx[:, :, 0] & 0x7F)
        | ((s_idx[:, :, 1] & 0x7F) << 7)
        | ((s_idx[:, :, 2] & 0x7F) << 14)
        | ((s_idx[:, :, 3] & 0x7F) << 21)
        | (sc_cl << 28)
    ).to(torch.int32).contiguous()
    sc_u8 = u32.view(torch.uint8).reshape(n, 32)
    return torch.cat([d_u8, qs, sc_u8], dim=-1)


@torch.no_grad()
def _pack_iq3_xxs_chunk(w: torch.Tensor, imp: torch.Tensor, refine_iters: int = 2) -> torch.Tensor:
    """
    Exact vectorized GPU packer for IQ3_XXS (98 B/256):
      8x32 sub-blocks, db = d_f16 * (0.5 + sc_i) * 0.5, 256-entry 4D iq3xxs_grid,
      7-bit even-parity ksigns_iq2xs[128] sign indices.
    Matches `gguf.quants.dequantize` & `verif_checker.exe` to 0.0e+00!
    """
    out_dim, in_dim = w.shape
    n_sb = in_dim // 256
    n = out_dim * n_sb
    ws = w.reshape(n, 8, 4, 8)
    imp_8 = imp.reshape(1, n_sb, 8, 4, 8).expand(out_dim, n_sb, 8, 4, 8).reshape(n, 8, 4, 8).clamp(min=1e-12)
    grid = _get_const("iq3_xxs_grid", w.device)  # (256, 4), values in {4..62}
    grid_sq = (grid * grid).sum(dim=-1)  # (256,)

    is_neg, signs = _project_even_parity_signs_8(ws, imp_8)
    # Signed aligned magnitudes: any parity-flipped element stays negative so argmax naturally prefers min grid entry 4!
    eff_aw = (ws * signs).reshape(n, 8, 8, 4)
    imp_q = imp_8.reshape(n, 8, 8, 4)

    s_sb = eff_aw.clamp(min=0.0).amax(dim=(-1, -2)) / 62.0  # (n, 8)
    flat_aw = eff_aw.reshape(-1, 4)
    flat_s = s_sb.unsqueeze(-1).expand(n, 8, 8).reshape(-1, 1).clamp(min=1e-30)
    dots = flat_aw @ grid.T  # (n*64, 256)
    idx = (dots - 0.5 * flat_s * grid_sq.unsqueeze(0)).argmax(dim=-1)
    q = grid[idx].reshape(n, 8, 8, 4)
    num = (imp_q * eff_aw * q).sum(dim=(-1, -2))
    den = (imp_q * q * q).sum(dim=(-1, -2))
    s_sb = torch.where(den > 1e-30, (num / den.clamp(min=1e-30)).clamp(min=0.0), s_sb)

    # db = d * (0.5 + sc_i) * 0.5, sc_i in [0..15] -> max factor 7.75
    d_f16 = _safe_f16(s_sb.amax(dim=-1, keepdim=True) / 7.75)
    d = d_f16.float()
    sc_i = torch.where(
        d > 0.0,
        torch.clamp(torch.round(2.0 * s_sb / d.clamp(min=1e-30) - 0.5), 0.0, 15.0),
        torch.zeros_like(s_sb),
    ).to(torch.int32)
    db = d * (0.5 + sc_i.float()) * 0.5
    flat_db = db.unsqueeze(-1).expand(n, 8, 8).reshape(-1, 1)
    idx = (dots - 0.5 * flat_db * grid_sq.unsqueeze(0)).argmax(dim=-1)

    for _ in range(refine_iters):
        q = grid[idx].reshape(n, 8, 8, 4)
        u = ((0.5 + sc_i.float()) * 0.5).unsqueeze(-1).unsqueeze(-1) * q
        cur_err = (imp_q * (eff_aw - d.unsqueeze(-1).unsqueeze(-1) * u) ** 2).sum(dim=(1, 2, 3))
        suu = (imp_q * u * u).sum(dim=(1, 2, 3))
        sux = (imp_q * u * eff_aw).sum(dim=(1, 2, 3))
        d_cand_f16 = _safe_f16(
            torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.squeeze(-1)).clamp(min=0.0)
        ).unsqueeze(-1)
        d_c = d_cand_f16.float()
        db_c = d_c * (0.5 + sc_i.float()) * 0.5
        idx_c = (dots - 0.5 * db_c.unsqueeze(-1).expand(n, 8, 8).reshape(-1, 1) * grid_sq.unsqueeze(0)).argmax(dim=-1)
        q_c = grid[idx_c].reshape(n, 8, 8, 4)
        cand_err = (imp_q * (eff_aw - db_c.unsqueeze(-1).unsqueeze(-1) * q_c) ** 2).sum(dim=(1, 2, 3))
        acc = (cand_err < cur_err).unsqueeze(-1)
        d_f16 = torch.where(acc, d_cand_f16, d_f16)
        d = d_f16.float()
        idx = torch.where(acc.unsqueeze(-1).expand(n, 8, 8).reshape(-1), idx_c, idx)

        # Polish 4-bit scale sc_i in [0, 15] per sub-block
        q = grid[idx].reshape(n, 8, 8, 4)
        num = (imp_q * eff_aw * q).sum(dim=(-1, -2))
        den = (imp_q * q * q).sum(dim=(-1, -2))
        s_opt = torch.where(den > 1e-30, (num / den.clamp(min=1e-30)).clamp(min=0.0), d * (0.5 + sc_i.float()) * 0.5)
        sc_flt = torch.where(d > 0.0, 2.0 * s_opt / d.clamp(min=1e-30) - 0.5, torch.zeros_like(s_opt))
        sc_f = torch.floor(sc_flt).clamp(0.0, 15.0).to(torch.int32)
        best_e = (imp_q * (eff_aw - (d * (0.5 + sc_i.float()) * 0.5).unsqueeze(-1).unsqueeze(-1) * q) ** 2).sum(dim=(-1, -2))
        best_sc = sc_i
        best_idx = idx.reshape(n, 8, 8)
        dots_88 = dots.reshape(n, 8, 8, 256)
        for ds in (0, 1):
            st = (sc_f + ds).clamp(0, 15)
            dbt = d * (0.5 + st.float()) * 0.5
            it = (dots_88 - 0.5 * dbt.unsqueeze(-1).unsqueeze(-1) * grid_sq.view(1, 1, 1, 256)).argmax(dim=-1)
            qt = grid[it]
            et = (imp_q * (eff_aw - dbt.unsqueeze(-1).unsqueeze(-1) * qt) ** 2).sum(dim=(-1, -2))
            m = et < best_e
            best_e = torch.where(m, et, best_e)
            best_sc = torch.where(m, st, best_sc)
            best_idx = torch.where(m.unsqueeze(-1), it, best_idx)
        sc_i = best_sc
        idx = best_idx.reshape(-1)

    return _pack_iq3_xxs_from_params(d_f16, sc_i, idx.reshape(n, 64), is_neg.reshape(n, 256))


@torch.no_grad()
def _pack_32elem_chunk(w: torch.Tensor, imp: torch.Tensor, qtype: str, refine_iters: int = 2) -> torch.Tensor:
    out_dim, in_dim = w.shape
    n_b = in_dim // 32
    n = out_dim * n_b
    ws = w.reshape(n, 32)
    imp_b = imp.reshape(1, n_b, 32).expand(out_dim, n_b, 32).reshape(n, 32).clamp(min=1e-12)

    if qtype == "q8_0":
        d_f16 = _safe_f16(ws.abs().amax(dim=-1, keepdim=True) / 127.0)
        d = d_f16.float()
        q = torch.where(d > 0, torch.clamp(torch.round(ws / d.clamp(min=1e-30)), -127.0, 127.0), torch.zeros_like(ws)).to(torch.int8)
        return torch.cat([_f16_to_u8_pair(d_f16), q.view(torch.uint8)], dim=-1)

    if qtype == "q4_0":
        amax = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        best_err, best_df, best_qi = None, None, None
        for clip in (0.82, 0.88, 0.93, 0.97, 1.00):
            for sgn in (1.0, -1.0):
                d = (sgn * clip * amax) / 8.0
                for _ in range(max(2, refine_iters)):
                    q_i = torch.clamp(torch.trunc(ws * _safe_inv(d) + 8.5), 0.0, 15.0)
                    qf = q_i - 8.0
                    num = (imp_b * ws * qf).sum(dim=-1, keepdim=True)
                    den = (imp_b * qf * qf).sum(dim=-1, keepdim=True)
                    d = torch.where(den > 1e-30, num / den.clamp(min=1e-30), d)
                d_f16 = _safe_f16(d)
                df = d_f16.float()
                q_i = torch.where(df.abs() > 1e-30, torch.clamp(torch.trunc(ws * _safe_inv(df) + 8.5), 0.0, 15.0), torch.full_like(ws, 8.0))
                err = (imp_b * (ws - df * (q_i - 8.0)) ** 2).sum(dim=-1, keepdim=True)
                if best_err is None:
                    best_err, best_df, best_qi = err, d_f16, q_i
                else:
                    m = err < best_err
                    best_err = torch.where(m, err, best_err)
                    best_df = torch.where(m, d_f16, best_df)
                    best_qi = torch.where(m, q_i, best_qi)
        q_i = best_qi.to(torch.int32)
        qs = ((q_i[:, :16] & 0x0F) | ((q_i[:, 16:] & 0x0F) << 4)).to(torch.uint8)
        return torch.cat([_f16_to_u8_pair(best_df), qs], dim=-1)

    if qtype == "mxfp4":
        amax = ws.abs().amax(dim=-1, keepdim=True)
        e0 = torch.where(amax > 0, torch.floor(torch.log2(amax.clamp(min=1e-30))) - 2.0 + 127.0, torch.zeros_like(amax)).clamp(0.0, 254.0).to(torch.int32)
        svals = torch.tensor(_MXFP4_SORTED_VALS, device=w.device, dtype=torch.float32)
        scodes = torch.tensor(_MXFP4_SORTED_CODES, device=w.device, dtype=torch.int32)
        mids = 0.5 * (svals[:-1] + svals[1:])
        # Test e0 + {0, -1, -2, +1} per 32-elem block under exact weighted MSE!
        best_err = None
        best_e = e0
        best_code = None
        for de in (0, -1, -2, 1):
            ec = torch.where(amax > 0, (e0 + de).clamp(0, 254), torch.zeros_like(e0)).to(torch.uint8)
            dc = _e8m0_to_fp32_half_torch(ec)
            bidx = torch.bucketize(ws * _safe_inv(dc), mids)
            wq = dc * svals[bidx]
            err = (imp_b * (ws - wq) ** 2).sum(dim=-1, keepdim=True)
            code_c = scodes[bidx]
            if best_err is None:
                best_err, best_e, best_code = err, ec, code_c
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                best_e = torch.where(m, ec, best_e)
                best_code = torch.where(m, code_c, best_code)
        qs = ((best_code[:, :16] & 0x0F) | ((best_code[:, 16:] & 0x0F) << 4)).to(torch.uint8)
        return torch.cat([best_e.reshape(n, 1), qs], dim=-1)

    if qtype == "iq4_nl":
        kv = _get_const("iq4_nl", w.device)
        mids = 0.5 * (kv[:-1] + kv[1:])
        amax = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        best_err = None
        best_d_f16 = None
        best_idx = None
        for clip in (0.82, 0.88, 0.93, 0.97, 1.00):
            for sgn in (1.0, -1.0):
                d = (sgn * clip * amax) / 127.0
                for _ in range(max(2, refine_iters)):
                    idx = torch.bucketize(ws * _safe_inv(d), mids)
                    q = kv[idx]
                    num = (imp_b * ws * q).sum(dim=-1, keepdim=True)
                    den = (imp_b * q * q).sum(dim=-1, keepdim=True)
                    d = torch.where(den > 1e-30, num / den.clamp(min=1e-30), d)
                d_f16 = _safe_f16(d)
                d_f = d_f16.float()
                idx = torch.bucketize(ws * _safe_inv(d_f), mids)
                err = (imp_b * (ws - d_f * kv[idx]) ** 2).sum(dim=-1, keepdim=True)
                if best_err is None:
                    best_err, best_d_f16, best_idx = err, d_f16, idx
                else:
                    m = err < best_err
                    best_err = torch.where(m, err, best_err)
                    best_d_f16 = torch.where(m, d_f16, best_d_f16)
                    best_idx = torch.where(m, idx, best_idx)
        idx_i = best_idx.to(torch.int32)
        qs = ((idx_i[:, :16] & 0x0F) | ((idx_i[:, 16:] & 0x0F) << 4)).to(torch.uint8)
        return torch.cat([_f16_to_u8_pair(best_d_f16), qs], dim=-1)

    raise ValueError(f"Unsupported 32-elem pack qtype: {qtype}")


@torch.no_grad()
def pack_ggml_blocks_gpu(
    w_fp32: torch.Tensor,
    qtype: str | GGMLQuantizationType,
    imp: torch.Tensor | None = None,
    refine_iters: int = 2,
) -> torch.Tensor:
    """
    Pack a 2D (out_dim, in_dim) FP32 tensor on GPU into exact GGML raw uint8 blocks of shape:
      - Quantized types: (out_dim, in_dim // block_size, type_size) uint8 on same device
      - Unquantized (`bf16`/`f16`/`f32`): flat uint8 on same device
    """
    if isinstance(qtype, GGMLQuantizationType):
        qtype = QTYPE_TO_NAME[qtype]
    if qtype == "bf16":
        return w_fp32.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1)
    if qtype == "f16":
        return _safe_f16(w_fp32).contiguous().view(torch.uint8).reshape(-1)
    if qtype == "f32":
        return torch.nan_to_num(w_fp32.float(), nan=0.0, posinf=0.0, neginf=0.0).contiguous().view(torch.uint8).reshape(-1)

    spec = GGML_SPECS[qtype]
    w2d = w_fp32.reshape(-1, w_fp32.shape[-1]).float()
    out_dim, in_dim = w2d.shape
    if in_dim % spec.block_size != 0:
        raise ValueError(f"in_dim={in_dim} not divisible by {qtype} block_size={spec.block_size}")
    if imp is None:
        imp_use = torch.ones(in_dim, device=w2d.device, dtype=torch.float32)
    else:
        imp_use = imp.to(device=w2d.device, dtype=torch.float32).reshape(-1)
        assert imp_use.numel() == in_dim, f"imp len {imp_use.numel()} != in_dim {in_dim}"

    max_el = 262_144 if qtype in ("iq3_s", "iq3_xxs") else 8_388_608
    if out_dim * in_dim > max_el:
        eff_chunk = max(1, max_el // max(in_dim, 1))
        n_sb = in_dim // spec.block_size
        out_blk = torch.empty((out_dim, n_sb, spec.type_size), device=w2d.device, dtype=torch.uint8)
        for r0 in range(0, out_dim, eff_chunk):
            r1 = min(r0 + eff_chunk, out_dim)
            out_blk[r0:r1] = pack_ggml_blocks_gpu(w2d[r0:r1], qtype, imp=imp_use, refine_iters=refine_iters)
        return out_blk

    if qtype == "q4_K":
        d_f16, dm_f16, sc_i, mn_i, q_i = _fit_qkx2_params(w2d, imp_use, 15, refine_iters=refine_iters)
        raw = _pack_qkx2_from_params(d_f16, dm_f16, sc_i, mn_i, q_i, 15)
    elif qtype == "q5_K":
        d_f16, dm_f16, sc_i, mn_i, q_i = _fit_qkx2_params(w2d, imp_use, 31, refine_iters=refine_iters)
        raw = _pack_qkx2_from_params(d_f16, dm_f16, sc_i, mn_i, q_i, 31)
    elif qtype == "q6_K":
        raw = _pack_q6k_chunk(w2d, imp_use, refine_iters=refine_iters)
    elif qtype == "iq4_xs":
        raw = _pack_iq4_xs_chunk(w2d, imp_use, refine_iters=refine_iters)
    elif qtype == "iq3_s":
        raw = _pack_iq3_s_chunk(w2d, imp_use, refine_iters=refine_iters)
    elif qtype == "iq3_xxs":
        raw = _pack_iq3_xxs_chunk(w2d, imp_use, refine_iters=refine_iters)
    elif qtype in ("q4_0", "q8_0", "mxfp4", "iq4_nl"):
        raw = _pack_32elem_chunk(w2d, imp_use, qtype, refine_iters=refine_iters)
    else:
        raise ValueError(f"Direct GPU packer does not support qtype={qtype}")
    return raw.reshape(out_dim, in_dim // spec.block_size, spec.type_size)


@torch.no_grad()
def pack_ggml_tensor(
    w_fp32: torch.Tensor,
    qtype: str | GGMLQuantizationType,
    imp: torch.Tensor | None = None,
    refine_iters: int = 2,
    chunk_rows: int = 4096,
) -> bytes:
    """
    Vectorized GPU-native bit-exact GGML packer returning exact raw GGML bytes for any tensor shape.
    Chunked over rows to keep VRAM bounded on huge embeddings (128K x 2048) and 70B layers!
    """
    if isinstance(qtype, GGMLQuantizationType):
        qtype = QTYPE_TO_NAME[qtype]
    if qtype in ("bf16", "f16", "f32"):
        return pack_ggml_blocks_gpu(w_fp32, qtype).cpu().numpy().tobytes()

    spec = GGML_SPECS[qtype]
    w2d = w_fp32.reshape(-1, w_fp32.shape[-1]).float()
    out_dim, in_dim = w2d.shape
    max_el = 262_144 if qtype in ("iq3_s", "iq3_xxs") else 4_194_304
    eff_chunk = max(1, min(chunk_rows, max_el // max(in_dim, 1)))
    if out_dim <= eff_chunk:
        return pack_ggml_blocks_gpu(w2d, qtype, imp=imp, refine_iters=refine_iters).reshape(-1).cpu().numpy().tobytes()

    n_sb = in_dim // spec.block_size
    out_cpu = np.empty((out_dim, n_sb, spec.type_size), dtype=np.uint8)
    for r0 in range(0, out_dim, eff_chunk):
        r1 = min(r0 + eff_chunk, out_dim)
        blk = pack_ggml_blocks_gpu(w2d[r0:r1], qtype, imp=imp, refine_iters=refine_iters)
        out_cpu[r0:r1] = blk.cpu().numpy()
    return out_cpu.tobytes()


@torch.no_grad()
def fit_locked_sb_grid(
    w_sb: torch.Tensor, qtype: str, imp_sb: torch.Tensor, refine_iters: int = 1
) -> dict[str, Any]:
    """
    Optimal importance-weighted locked super-block scale fit for exact zero-drift LDLQ!
    Fits optimal scales ONCE via `pack_ggml_blocks_gpu(..., imp=imp_sb, refine_iters=refine_iters)`
    and extracts exact scale grids from the packed header bytes, so `pack_locked_sb_codes`
    reproduces LDLQ codepoints onto disk with 0.0 scale drift!
    """
    out_dim, bsz = w_sb.shape
    dev = w_sb.device
    spec = GGML_SPECS[qtype]
    blk0 = pack_ggml_blocks_gpu(w_sb, qtype, imp=imp_sb, refine_iters=refine_iters)  # (out_dim, n_native, ts)
    b = blk0.reshape(-1, spec.type_size)
    n = b.shape[0]

    if qtype in ("q4_K", "q5_K"):
        qmax = 15.0 if qtype == "q4_K" else 31.0
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        dmin = _u8_to_f16_fp32(b[:, 2:4]).unsqueeze(-1)
        sc, mn = _q4k_unpack_scale_min_gpu(b[:, 4:16])
        dl = (d * sc).unsqueeze(-1).expand(n, 8, 32).reshape(out_dim, bsz)
        ml = (dmin * mn).unsqueeze(-1).expand(n, 8, 32).reshape(out_dim, bsz)
        return {"kind": "affine", "qtype": qtype, "blk0": blk0, "dl": dl, "inv_dl": _safe_inv(dl), "ml": ml, "qmax": qmax}

    if qtype == "q6_K":
        scales = b[:, 192:208].view(torch.int8).float()
        d = _u8_to_f16_fp32(b[:, 208:210]).unsqueeze(-1)
        dl = (d * scales).unsqueeze(-1).expand(n, 16, 16).reshape(out_dim, bsz)
        return {"kind": "sym", "qtype": qtype, "blk0": blk0, "dl": dl, "inv_dl": _safe_inv(dl), "qlo": -32.0, "qhi": 31.0}

    if qtype == "q8_0":
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        dl = d.expand(n, 32).reshape(out_dim, bsz)
        return {"kind": "sym", "qtype": qtype, "blk0": blk0, "dl": dl, "inv_dl": _safe_inv(dl), "qlo": -127.0, "qhi": 127.0}

    if qtype == "q4_0":
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        dl = d.expand(n, 32).reshape(out_dim, bsz)
        return {"kind": "q4_0", "qtype": qtype, "blk0": blk0, "dl": dl, "inv_dl": _safe_inv(dl)}

    if qtype == "mxfp4":
        d = _e8m0_to_fp32_half_torch(b[:, 0:1])
        dl = d.expand(n, 32).reshape(out_dim, bsz)
        svals = torch.tensor(_MXFP4_SORTED_VALS, device=dev, dtype=torch.float32)
        scodes = torch.tensor(_MXFP4_SORTED_CODES, device=dev, dtype=torch.int32)
        return {"kind": "lut", "qtype": qtype, "blk0": blk0, "dl": dl, "inv_dl": _safe_inv(dl),
                "vals": svals, "codes": scodes, "mids": 0.5 * (svals[:-1] + svals[1:])}

    if qtype == "iq4_nl":
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        dl = d.expand(n, 32).reshape(out_dim, bsz)
        kv = _get_const("iq4_nl", dev)
        return {"kind": "lut", "qtype": qtype, "blk0": blk0, "dl": dl, "inv_dl": _safe_inv(dl),
                "vals": kv, "codes": None, "mids": 0.5 * (kv[:-1] + kv[1:])}

    if qtype == "iq4_xs":
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        sh = b[:, 2:4].contiguous().view(torch.uint16).to(torch.int32)
        sl = b[:, 4:8].to(torch.int32)
        sl_u = torch.stack([sl & 0x0F, sl >> 4], dim=-1).reshape(n, 8)
        shifts = torch.arange(0, 16, 2, device=dev, dtype=torch.int32).view(1, 8)
        scales = ((sl_u | (((sh >> shifts) & 0x03) << 4)) - 32).float()
        dl = (d * scales).unsqueeze(-1).expand(n, 8, 32).reshape(out_dim, bsz)
        kv = _get_const("iq4_nl", dev)
        return {"kind": "lut", "qtype": qtype, "blk0": blk0, "dl": dl, "inv_dl": _safe_inv(dl),
                "vals": kv, "codes": None, "mids": 0.5 * (kv[:-1] + kv[1:])}

    if qtype == "iq3_s":
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        scales_b = b[:, 106:110].to(torch.int32)
        sc = torch.stack([scales_b & 0x0F, scales_b >> 4], dim=-1).reshape(n, 8)
        db = (d * (1.0 + 2.0 * sc.float())).reshape(out_dim, bsz // 32)
        grid = _get_const("iq3_s_grid", dev)
        return {"kind": "iq3_s", "qtype": qtype, "blk0": blk0, "db": db, "grid": grid, "grid_sq": (grid * grid).sum(dim=-1)}

    if qtype == "iq3_xxs":
        d = _u8_to_f16_fp32(b[:, 0:2]).unsqueeze(-1)
        sc_u32 = b[:, 66:98].contiguous().view(torch.int32)
        sc = ((sc_u32 >> 28) & 0x0F).float()
        db = (d * (0.5 + sc) * 0.5).reshape(out_dim, bsz // 32)
        grid = _get_const("iq3_xxs_grid", dev)
        return {"kind": "iq3_xxs", "qtype": qtype, "blk0": blk0, "db": db, "grid": grid, "grid_sq": (grid * grid).sum(dim=-1)}

    raise ValueError(f"Unsupported locked grid qtype: {qtype}")


@torch.no_grad()
def quantize_slice_locked(
    w_blk: torch.Tensor, grid: dict[str, Any], j0: int, j1: int, return_codes: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Vectorized locked-grid quantizer for column slice `w_blk` (out_dim, j1-j0)."""
    kind = grid["kind"]
    dl = grid["dl"][:, j0:j1]
    inv_dl = grid["inv_dl"][:, j0:j1]
    if kind == "affine":
        ml = grid["ml"][:, j0:j1]
        q_i = torch.where(dl > 0, torch.clamp(torch.round((w_blk + ml) * inv_dl), 0.0, grid["qmax"]), torch.zeros_like(w_blk))
        q_val = dl * q_i - ml
        return (q_val, q_i.to(torch.int32)) if return_codes else q_val
    if kind == "sym":
        q_i = torch.where(dl.abs() > 1e-30, torch.clamp(torch.round(w_blk * inv_dl), grid["qlo"], grid["qhi"]), torch.zeros_like(w_blk))
        q_val = dl * q_i
        return (q_val, q_i.to(torch.int32)) if return_codes else q_val
    if kind == "q4_0":
        q_i = torch.where(dl.abs() > 1e-30, torch.clamp(torch.trunc(w_blk * inv_dl + 8.5), 0.0, 15.0), torch.full_like(w_blk, 8.0))
        q_val = dl * (q_i - 8.0)
        return (q_val, q_i.to(torch.int32)) if return_codes else q_val
    if kind == "lut":
        bidx = torch.bucketize(w_blk * inv_dl, grid["mids"])
        q_val = dl * grid["vals"][bidx]
        if return_codes:
            codes = grid["codes"][bidx] if grid["codes"] is not None else bidx.to(torch.int32)
            return q_val, codes
        return q_val
    raise ValueError(f"Unsupported scalar col grid kind: {kind}")


@torch.no_grad()
def pack_locked_sb_codes(
    grid: dict[str, Any], codes: torch.Tensor, signs_neg: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Splice exact LDLQ integer codes into the locked header/scale bytes of `grid['blk0']`.
    Guarantees dequantize_gpu(result) == Q_sb with ZERO scale drift!
    """
    qtype = grid["qtype"]
    blk = grid["blk0"].clone()  # (out_dim, n_native, ts)
    out_dim, n_native, ts = blk.shape
    n = out_dim * n_native
    b = blk.reshape(n, ts)

    if qtype == "q4_K":
        q4 = codes.reshape(n, 4, 2, 32).clamp(0, 15)
        b[:, 16:] = (q4[:, :, 0, :] | (q4[:, :, 1, :] << 4)).reshape(n, 128).to(torch.uint8)
    elif qtype == "q5_K":
        q8 = codes.reshape(n, 8, 32).clamp(0, 31)
        q4 = q8.reshape(n, 4, 2, 32)
        shifts = torch.arange(8, device=b.device, dtype=torch.int32).view(1, 8, 1)
        b[:, 16:48] = (((q8 >> 4) & 1) << shifts).sum(dim=1).to(torch.uint8)
        b[:, 48:] = ((q4[:, :, 0, :] & 0x0F) | ((q4[:, :, 1, :] & 0x0F) << 4)).reshape(n, 128).to(torch.uint8)
    elif qtype == "q6_K":
        u_i = (codes + 32).clamp(0, 63).reshape(n, 2, 4, 32)
        ql0 = (u_i[:, :, 0, :] & 0x0F) | ((u_i[:, :, 2, :] & 0x0F) << 4)
        ql1 = (u_i[:, :, 1, :] & 0x0F) | ((u_i[:, :, 3, :] & 0x0F) << 4)
        b[:, :128] = torch.cat([ql0, ql1], dim=-1).reshape(n, 128).to(torch.uint8)
        b[:, 128:192] = (
            ((u_i[:, :, 0, :] >> 4) & 3)
            | (((u_i[:, :, 1, :] >> 4) & 3) << 2)
            | (((u_i[:, :, 2, :] >> 4) & 3) << 4)
            | (((u_i[:, :, 3, :] >> 4) & 3) << 6)
        ).reshape(n, 64).to(torch.uint8)
    elif qtype == "iq4_xs":
        c = codes.reshape(n, 8, 32).clamp(0, 15)
        b[:, 8:] = ((c[:, :, :16] & 0x0F) | ((c[:, :, 16:] & 0x0F) << 4)).reshape(n, 128).to(torch.uint8)
    elif qtype == "iq3_s":
        assert signs_neg is not None
        idx_64 = codes.reshape(n, 64).clamp(0, 511)
        b[:, 2:66] = (idx_64 & 0xFF).to(torch.uint8)
        bit8 = torch.arange(8, device=b.device, dtype=torch.int32).view(1, 1, 8)
        b[:, 66:74] = (((idx_64.reshape(n, 8, 8) >> 8) & 1) << bit8).sum(dim=-1).to(torch.uint8)
        b[:, 74:106] = (signs_neg.reshape(n, 32, 8).to(torch.int32) << bit8).sum(dim=-1).to(torch.uint8)
    elif qtype == "iq3_xxs":
        assert signs_neg is not None
        idx_64 = codes.reshape(n, 64).clamp(0, 255)
        b[:, 2:66] = idx_64.to(torch.uint8)
        sc_u32 = b[:, 66:98].contiguous().view(torch.int32)
        sc_hi = (sc_u32 >> 28) & 0x0F
        bit7 = torch.arange(7, device=b.device, dtype=torch.int32).view(1, 1, 1, 7)
        neg_848 = signs_neg.reshape(n, 8, 4, 8)
        s_idx = (neg_848[..., :7].to(torch.int32) << bit7).sum(dim=-1)
        u32_new = (
            (s_idx[:, :, 0] & 0x7F)
            | ((s_idx[:, :, 1] & 0x7F) << 7)
            | ((s_idx[:, :, 2] & 0x7F) << 14)
            | ((s_idx[:, :, 3] & 0x7F) << 21)
            | (sc_hi << 28)
        ).to(torch.int32).contiguous()
        b[:, 66:98] = u32_new.view(torch.uint8).reshape(n, 32)
    elif qtype == "q8_0":
        b[:, 2:] = codes.reshape(n, 32).clamp(-127, 127).to(torch.int8).view(torch.uint8)
    elif qtype in ("q4_0", "iq4_nl"):
        c = codes.reshape(n, 32).clamp(0, 15)
        b[:, 2:] = ((c[:, :16] & 0x0F) | ((c[:, 16:] & 0x0F) << 4)).to(torch.uint8)
    elif qtype == "mxfp4":
        c = codes.reshape(n, 32).clamp(0, 15)
        b[:, 1:] = ((c[:, :16] & 0x0F) | ((c[:, 16:] & 0x0F) << 4)).to(torch.uint8)
    else:
        raise ValueError(f"Unsupported pack_locked_sb_codes qtype: {qtype}")
    return b.reshape(out_dim, n_native, ts)


@torch.no_grad()
def quantize_col_locked(w_col: torch.Tensor, grid: dict[str, Any], j: int) -> torch.Tensor:
    return quantize_slice_locked(w_col.unsqueeze(1), grid, j, j + 1).squeeze(1)


# ---------------------------------------------------------------------------
# V6 Full-H_SS Coupled Alternating Discrete Super-Block Coordinate Descent
# Strictly non-increasing in per-row full-Hessian quadratic loss:
#     L_r(W_hat) = (W_hat[r] - W_pre[r]) H_SS (W_hat[r] - W_pre[r])^T
# Guarantees 0.0e+00 round-trip parity vs gguf.quants.dequantize!
# ---------------------------------------------------------------------------
@torch.no_grad()
def _sb_row_h_loss(w_hat: torch.Tensor, w_pre: torch.Tensor, H_SS: torch.Tensor) -> torch.Tensor:
    diff = w_hat - w_pre
    return ((diff @ H_SS) * diff).sum(dim=-1)


@torch.no_grad()
def _unpack_q4k_q5k_full(blk: torch.Tensor, qtype: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack (O, 1, 144/176) uint8 -> (d_f16 (O,1), dmin_f16 (O,1), sc_i (O,8), mn_i (O,8), q_i (O,8,32))."""
    O = blk.shape[0]
    b = blk.reshape(O, -1)
    d_f16 = b[:, 0:2].contiguous().view(torch.float16)
    dm_f16 = b[:, 2:4].contiguous().view(torch.float16)
    sc_f, mn_f = _q4k_unpack_scale_min_gpu(b[:, 4:16])
    sc_i, mn_i = sc_f.to(torch.int32), mn_f.to(torch.int32)
    if qtype == "q4_K":
        qs = b[:, 16:].reshape(O, 4, 32).to(torch.int32)
        q_i = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(O, 8, 32)
    else:
        qh = b[:, 16:48].to(torch.int32)
        shifts = torch.arange(8, device=b.device, dtype=torch.int32).view(1, 8, 1)
        qh_bits = ((qh.unsqueeze(1) >> shifts) & 1) << 4
        qs = b[:, 48:].reshape(O, 4, 32).to(torch.int32)
        ql = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(O, 8, 32)
        q_i = ql | qh_bits
    return d_f16, dm_f16, sc_i, mn_i, q_i


@torch.no_grad()
def _unpack_q6k_full(blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    O = blk.shape[0]
    b = blk.reshape(O, 210)
    ql = b[:, :128].reshape(O, 2, 64).to(torch.int32)
    qh = b[:, 128:192].reshape(O, 2, 32).to(torch.int32)
    s_i = b[:, 192:208].view(torch.int8).to(torch.int32)
    d_f16 = b[:, 208:210].contiguous().view(torch.float16)
    ql_u = torch.stack([ql & 0x0F, ql >> 4], dim=2).reshape(O, 8, 32)
    qhs = torch.arange(0, 8, 2, device=b.device, dtype=torch.int32).view(1, 1, 4, 1)
    qh_u = ((qh.unsqueeze(2) >> qhs) & 0x03).reshape(O, 8, 32)
    q_i = ((ql_u | (qh_u << 4)) - 32).reshape(O, 16, 16)
    return d_f16, s_i, q_i


@torch.no_grad()
def _pack_q6k_from_params(d_f16: torch.Tensor, s_i: torch.Tensor, q_i: torch.Tensor) -> torch.Tensor:
    O = s_i.shape[0]
    u_i = (q_i.to(torch.int32) + 32).clamp(0, 63).reshape(O, 2, 4, 32)
    ql0 = (u_i[:, :, 0, :] & 0x0F) | ((u_i[:, :, 2, :] & 0x0F) << 4)
    ql1 = (u_i[:, :, 1, :] & 0x0F) | ((u_i[:, :, 3, :] & 0x0F) << 4)
    ql = torch.cat([ql0, ql1], dim=-1).reshape(O, 128).to(torch.uint8)
    qh = (
        ((u_i[:, :, 0, :] >> 4) & 3)
        | (((u_i[:, :, 1, :] >> 4) & 3) << 2)
        | (((u_i[:, :, 2, :] >> 4) & 3) << 4)
        | (((u_i[:, :, 3, :] >> 4) & 3) << 6)
    ).reshape(O, 64).to(torch.uint8)
    sc_u8 = s_i.clamp(-128, 127).to(torch.int8).view(torch.uint8).reshape(O, 16)
    d_u8 = _f16_to_u8_pair(d_f16)
    return torch.cat([ql, qh, sc_u8, d_u8], dim=-1).reshape(O, 1, 210)


@torch.no_grad()
def _unpack_iq4_xs_full(blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    O = blk.shape[0]
    b = blk.reshape(O, 136)
    d_f16 = b[:, 0:2].contiguous().view(torch.float16)
    sh = b[:, 2:4].contiguous().view(torch.uint16).to(torch.int32)
    sl = b[:, 4:8].to(torch.int32)
    sl_u = torch.stack([sl & 0x0F, sl >> 4], dim=-1).reshape(O, 8)
    shifts = torch.arange(0, 16, 2, device=b.device, dtype=torch.int32).view(1, 8)
    ls_signed = (sl_u | (((sh >> shifts) & 0x03) << 4)) - 32
    qs = b[:, 8:].reshape(O, 8, 16).to(torch.int32)
    idx = torch.cat([qs & 0x0F, qs >> 4], dim=-1)  # (O, 8, 32)
    return d_f16, ls_signed, idx


@torch.no_grad()
def _pack_iq4_xs_from_params(d_f16: torch.Tensor, ls_signed: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    O = ls_signed.shape[0]
    ls_u = (ls_signed.clamp(-32, 31) + 32).clamp(0, 63)
    shifts = torch.arange(0, 16, 2, device=d_f16.device, dtype=torch.int32).view(1, 8)
    sh_u16 = (((ls_u >> 4) & 0x03) << shifts).sum(dim=-1).to(torch.uint16).contiguous().view(torch.uint8).reshape(O, 2)
    sl_42 = ls_u.reshape(O, 4, 2)
    sl_u8 = ((sl_42[:, :, 0] & 0x0F) | ((sl_42[:, :, 1] & 0x0F) << 4)).to(torch.uint8)
    c = idx.clamp(0, 15).reshape(O, 8, 32)
    qs = ((c[:, :, :16] & 0x0F) | ((c[:, :, 16:] & 0x0F) << 4)).reshape(O, 128).to(torch.uint8)
    d_u8 = _f16_to_u8_pair(d_f16)
    return torch.cat([d_u8, sh_u16, sl_u8, qs], dim=-1).reshape(O, 1, 136)


@torch.no_grad()
def _cd_codes_tiled_scalar(
    w_hat: torch.Tensor,
    codes: torch.Tensor,
    G: torch.Tensor,
    H_SS: torch.Tensor,
    dl: torch.Tensor,
    inv_dl: torch.Tensor,
    kind: str,
    ml: torch.Tensor | None = None,
    qlo: float = 0.0,
    qhi: float = 15.0,
    lut_vals: torch.Tensor | None = None,
    lut_mids: torch.Tensor | None = None,
    tile: int = 16,
    H4: torch.Tensor | None = None,
    H4_inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Zero-sync GPU 1-sweep Full-H_SS coupled discrete code coordinate descent!
    V11 dispatches to bit-exact fused CUDA kernel `verifopt_fused_sb_cd4_256` (167x-226x faster!)
    with automatic clean fallback to vectorized PyTorch on non-CUDA / non-DLL hosts.
    """
    O, B = w_hat.shape
    dev = w_hat.device
    if B % 4 == 0:
        nb4 = B // 4
        if H4 is None or H4_inv is None:
            H4 = H_SS.reshape(nb4, 4, nb4, 4).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
            dm = H4.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-24)
            eye4 = torch.eye(4, device=dev, dtype=torch.float32).unsqueeze(0)
            H4_inv = torch.linalg.inv(H4 + 1e-4 * dm.view(nb4, 1, 1) * eye4)

        from cuda_fused_ops import cuda_fused_available, fused_sb_cd4_256
        if cuda_fused_available(dev) and B <= 256 and (B % 32 == 0):
            return fused_sb_cd4_256(
                w_hat, codes, G, H_SS, H4, H4_inv, dl, inv_dl,
                kind=kind, ml=ml, qlo=qlo, qhi=qhi,
                lut_vals=lut_vals, lut_mids=lut_mids, n_sweeps=1,
            )

        z4 = torch.zeros((O, 4), device=dev, dtype=torch.float32)
        c8 = torch.full((O, 4), 8.0, device=dev, dtype=torch.float32) if kind == "q4_0" else None

        for b in range(nb4):
            j0, j1 = b * 4, b * 4 + 4
            G_b = G[:, j0:j1]
            w_cur = w_hat[:, j0:j1]
            tgt = w_cur - G_b @ H4_inv[b]
            dl_b = dl[:, j0:j1]
            idl_b = inv_dl[:, j0:j1]

            if kind == "affine":
                assert ml is not None
                ml_b = ml[:, j0:j1]
                c_cand = torch.where(dl_b > 0.0, torch.clamp(torch.round((tgt + ml_b) * idl_b), 0.0, qhi), z4).to(torch.int32)
                w_cand = dl_b * c_cand.float() - ml_b
            elif kind == "sym":
                c_cand = torch.where(dl_b.abs() > 1e-30, torch.clamp(torch.round(tgt * idl_b), qlo, qhi), z4).to(torch.int32)
                w_cand = dl_b * c_cand.float()
            elif kind == "q4_0":
                assert c8 is not None
                c_cand = torch.where(dl_b.abs() > 1e-30, torch.clamp(torch.round(tgt * idl_b + 8.0), 0.0, 15.0), c8).to(torch.int32)
                w_cand = dl_b * (c_cand.float() - 8.0)
            else:  # "lut"
                assert lut_vals is not None and lut_mids is not None
                bidx = torch.bucketize(tgt * idl_b, lut_mids)
                c_cand = bidx.to(torch.int32)
                w_cand = dl_b * lut_vals[bidx]

            dq = w_cand - w_cur
            dL = (dq * (2.0 * G_b + dq @ H4[b])).sum(dim=-1)
            acc = (dL < -1e-12).unsqueeze(-1)
            dq_acc = torch.where(acc, dq, z4)
            codes[:, j0:j1] = torch.where(acc, c_cand, codes[:, j0:j1])
            w_hat[:, j0:j1] = w_cur + dq_acc
            G.addmm_(dq_acc, H_SS[j0:j1, :])
        return w_hat, codes, G

    h_diag = H_SS.diagonal()
    inv_h_diag = torch.where(h_diag > 1e-24, 1.0 / h_diag.clamp(min=1e-24), torch.zeros_like(h_diag))
    zeros_o = torch.zeros(O, device=dev, dtype=torch.float32)

    for t0 in range(0, B, tile):
        t1 = min(t0 + tile, B)
        tw = t1 - t0
        G_t = G[:, t0:t1].clone()
        H_t = H_SS[t0:t1, t0:t1]
        d_tile = torch.zeros((O, tw), device=dev, dtype=torch.float32)
        for k in range(tw):
            j = t0 + k
            h_jj = h_diag[j]
            ih_jj = inv_h_diag[j]
            g_j = G_t[:, k]
            w_cur = w_hat[:, j]
            dl_j = dl[:, j]
            idl_j = inv_dl[:, j]
            tgt = w_cur - g_j * ih_jj

            if kind == "affine":
                assert ml is not None
                ml_j = ml[:, j]
                c_cand = torch.where(dl_j > 0.0, torch.clamp(torch.round((tgt + ml_j) * idl_j), 0.0, qhi), zeros_o).to(torch.int32)
                w_cand = dl_j * c_cand.float() - ml_j
            elif kind == "sym":
                c_cand = torch.where(dl_j.abs() > 1e-30, torch.clamp(torch.round(tgt * idl_j), qlo, qhi), zeros_o).to(torch.int32)
                w_cand = dl_j * c_cand.float()
            elif kind == "q4_0":
                c_cand = torch.where(dl_j.abs() > 1e-30, torch.clamp(torch.round(tgt * idl_j + 8.0), 0.0, 15.0), torch.full_like(tgt, 8.0)).to(torch.int32)
                w_cand = dl_j * (c_cand.float() - 8.0)
            else:  # "lut"
                assert lut_vals is not None and lut_mids is not None
                bidx = torch.bucketize(tgt * idl_j, lut_mids)
                c_cand = bidx.to(torch.int32)
                w_cand = dl_j * lut_vals[bidx]

            delta = w_cand - w_cur
            dL = delta * (2.0 * g_j + h_jj * delta)
            acc = dL < -1e-12
            delta_acc = torch.where(acc, delta, zeros_o)
            codes[:, j] = torch.where(acc, c_cand, codes[:, j])
            w_hat[:, j] = w_cur + delta_acc
            d_tile[:, k] = delta_acc
            G_t.add_(delta_acc.unsqueeze(1) * H_t[k : k + 1, :])
        G.addmm_(d_tile, H_SS[t0:t1, :])
    return w_hat, codes, G


@torch.no_grad()
def polish_sb_full_h_gpu(
    blk_init: torch.Tensor,
    w_pre: torch.Tensor,
    H_SS: torch.Tensor,
    qtype: str,
    cd_sweeps: int = 2,
    H4: torch.Tensor | None = None,
    H4_inv: torch.Tensor | None = None,
    w_hat0: torch.Tensor | None = None,
    loss0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    V6/V11 GPU Full-H_SS Coupled Alternating Discrete Super-Block Coordinate Descent!
    Uses Why3-proved 6-scalar/3-scalar Gram sufficient-statistics refit + fused CUDA CD4 & subscale CD!
    Strictly enforces per-row loss_after <= loss_before and 0.0 round-trip match vs `dequantize_gpu`!
    Returns (polished_blk, w_hat_disk_fp32).
    """
    O, B = w_pre.shape
    dev = w_pre.device
    spec = GGML_SPECS[qtype]
    H_sym = 0.5 * (H_SS.float() + H_SS.float().T)
    if w_hat0 is None:
        w_hat0 = dequantize_gpu(blk_init.reshape(-1), (O, B), qtype, device=dev)
    if cd_sweeps <= 0:
        return blk_init, w_hat0
    if loss0 is None:
        loss0 = _sb_row_h_loss(w_hat0, w_pre, H_sym)
    zeros_o = torch.zeros(O, device=dev, dtype=torch.float32)
    if B % 4 == 0 and (H4 is None or H4_inv is None):
        nb4 = B // 4
        H4 = H_sym.reshape(nb4, 4, nb4, 4).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        dm4 = H4.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-24)
        eye4 = torch.eye(4, device=dev, dtype=torch.float32).unsqueeze(0)
        H4_inv = torch.linalg.inv(H4 + 1e-4 * dm4.view(nb4, 1, 1) * eye4)

    # ---------------- Q4_K / Q5_K (256-elem affine super-block) ----------------
    if qtype in ("q4_K", "q5_K") and B == 256:
        from fast_math_opt import exact_6scalar_gram_refit_affine
        qmax = 15 if qtype == "q4_K" else 31
        d_f16, dm_f16, sc_i, mn_i, q_i = _unpack_q4k_q5k_full(blk_init, qtype)
        d, dm = d_f16.float(), dm_f16.float()
        w_hat = ((d * sc_i.float()).unsqueeze(-1) * q_i.float() - (dm * mn_i.float()).unsqueeze(-1)).reshape(O, 256)
        loss_cur = loss0.clone()
        ones32 = torch.ones((O, 32), device=dev, dtype=torch.float32)

        for sw_i in range(cd_sweeps):
            # Step 1: Exact cancellation-free 6-scalar Gram (d_f16, dmin_f16) refit (Why3 Module 26b!)
            # Skip redundant entry refit on sweep 0 when cd_sweeps==1 (final post-CD refit runs right below!)
            if cd_sweeps > 1 or sw_i > 0:
                U = (sc_i.float().unsqueeze(-1) * q_i.float()).reshape(O, 256)
                mn_f = mn_i.float()
                V = mn_f.unsqueeze(-1).expand(O, 8, 32).reshape(O, 256)
                dc_f16, mc_f16, dL_dm = exact_6scalar_gram_refit_affine(U, V, w_pre, H_sym, d, dm, V_blk8=mn_f)
                acc = dL_dm < -1e-12
                d_f16 = torch.where(acc.unsqueeze(-1), dc_f16, d_f16)
                dm_f16 = torch.where(acc.unsqueeze(-1), mc_f16, dm_f16)
                d, dm = d_f16.float(), dm_f16.float()
                w_hat = torch.where(acc.unsqueeze(-1), d * U - dm * V, w_hat)
                loss_cur = torch.where(acc, (loss_cur + dL_dm).clamp(min=0.0), loss_cur)

            # Step 2: Vectorized 25-point full-H_SS discrete 6-bit (sc_b, mn_b) search per 32-elem sub-block
            G = (w_hat - w_pre) @ H_sym
            d_v, dm_v = d.squeeze(-1), dm.squeeze(-1)
            from cuda_fused_ops import SUBCD_AFFINE, cuda_fused_available, fused_sb_subscale_cd_256
            if cuda_fused_available(dev):
                sc_i = sc_i.contiguous()
                mn_i = mn_i.contiguous()
                w_hat, G = fused_sb_subscale_cd_256(
                    w_hat, G, H_sym, q_i, SUBCD_AFFINE,
                    d_row=d_v, dm_row=dm_v, sc_io=sc_i, mn_io=mn_i,
                )
            else:
                inv_dv, inv_dmv = _safe_inv(d_v), _safe_inv(dm_v)
                for sb in range(8):
                    s0, s1 = sb * 32, (sb + 1) * 32
                    H_bb = H_sym[s0:s1, s0:s1]
                    G_b = G[:, s0:s1]
                    qb = q_i[:, sb, :].float()
                    qb_H = qb @ H_bb
                    h_qq = (qb_H * qb).sum(-1)
                    h_q1 = (qb_H * ones32).sum(-1)
                    h_11 = H_bb.sum()
                    g_q = (G_b * qb).sum(-1)
                    g_1 = G_b.sum(-1)

                    det_b = h_qq * h_11 - h_q1 * h_q1
                    ok_b = det_b > 1e-24
                    alpha_opt = torch.where(ok_b, (-h_11 * g_q + h_q1 * g_1) / det_b.clamp(min=1e-24), zeros_o)
                    beta_opt = torch.where(ok_b, (-h_q1 * g_q + h_qq * g_1) / det_b.clamp(min=1e-24), zeros_o)
                    sc_c = sc_i[:, sb]
                    mn_c = mn_i[:, sb]
                    sc_fl = torch.floor(sc_c.float() + alpha_opt * inv_dv).clamp(0.0, 63.0).to(torch.int32)
                    mn_fl = torch.floor(mn_c.float() + beta_opt * inv_dmv).clamp(0.0, 63.0).to(torch.int32)

                    sc_mat = torch.stack([sc_c, (sc_c - 1).clamp(0, 63), (sc_c + 1).clamp(0, 63), sc_fl, (sc_fl + 1).clamp(0, 63)], dim=-1)
                    mn_mat = torch.stack([mn_c, (mn_c - 1).clamp(0, 63), (mn_c + 1).clamp(0, 63), mn_fl, (mn_fl + 1).clamp(0, 63)], dim=-1)
                    al = (d_v[:, None] * (sc_mat - sc_c[:, None]).float()).unsqueeze(2)
                    be = (dm_v[:, None] * (mn_mat - mn_c[:, None]).float()).unsqueeze(1)
                    dL_25 = (
                        2.0 * (al * g_q[:, None, None] - be * g_1[:, None, None])
                        + (al * al) * h_qq[:, None, None]
                        - 2.0 * (al * be) * h_q1[:, None, None]
                        + (be * be) * h_11
                    ).reshape(O, 25)
                    best_dL, best_k = dL_25.min(dim=-1)
                    use_k = torch.where(best_dL < -1e-12, best_k, torch.zeros_like(best_k))
                    best_sc = sc_mat.gather(1, (use_k // 5).unsqueeze(1)).squeeze(1)
                    best_mn = mn_mat.gather(1, (use_k % 5).unsqueeze(1)).squeeze(1)

                    a_best = (d_v * (best_sc - sc_c).float()).unsqueeze(-1)
                    b_best = (dm_v * (best_mn - mn_c).float()).unsqueeze(-1)
                    delta_b = a_best * qb - b_best
                    sc_i[:, sb] = best_sc
                    mn_i[:, sb] = best_mn
                    w_hat[:, s0:s1] += delta_b
                    G.addmm_(delta_b, H_sym[s0:s1, :])

            # Step 3: Full-H_SS coupled discrete code CD sweep over all 256 columns
            dl = (d * sc_i.float()).unsqueeze(-1).expand(O, 8, 32).reshape(O, 256)
            ml = (dm * mn_i.float()).unsqueeze(-1).expand(O, 8, 32).reshape(O, 256)
            q_flat = q_i.reshape(O, 256)
            w_hat, q_flat, G = _cd_codes_tiled_scalar(
                w_hat, q_flat, G, H_sym, dl, _safe_inv(dl), kind="affine", ml=ml, qlo=0.0, qhi=float(qmax),
                H4=H4, H4_inv=H4_inv,
            )
            q_i = q_flat.reshape(O, 8, 32)
            if sw_i + 1 < cd_sweeps:
                loss_cur = _sb_row_h_loss(w_hat, w_pre, H_sym)

        # Final FP16 (d, dmin) polish via exact cancellation-free 6-scalar Gram delta!
        U = (sc_i.float().unsqueeze(-1) * q_i.float()).reshape(O, 256)
        mn_f = mn_i.float()
        V = mn_f.unsqueeze(-1).expand(O, 8, 32).reshape(O, 256)
        dc_f16, mc_f16, dL_dm = exact_6scalar_gram_refit_affine(U, V, w_pre, H_sym, d, dm, V_blk8=mn_f)
        acc = dL_dm < -1e-12
        d_f16 = torch.where(acc.unsqueeze(-1), dc_f16, d_f16)
        dm_f16 = torch.where(acc.unsqueeze(-1), mc_f16, dm_f16)
        w_hat = torch.where(acc.unsqueeze(-1), d_f16.float() * U - dm_f16.float() * V, w_hat)
        blk_new = _pack_qkx2_from_params(d_f16, dm_f16, sc_i, mn_i, q_i, qmax).reshape(O, 1, spec.type_size)

    # ---------------- Q6_K (256-elem, 16x16 signed sub-scales) ----------------
    elif qtype == "q6_K" and B == 256:
        d_f16, s_i, q_i = _unpack_q6k_full(blk_init)
        d = d_f16.float()
        w_hat = ((d * s_i.float()).unsqueeze(-1) * q_i.float()).reshape(O, 256)
        loss_cur = loss0.clone()

        for _ in range(cd_sweeps):
            U = (s_i.float().unsqueeze(-1) * q_i.float()).reshape(O, 256)
            UH = U @ H_sym
            suu, sux = (UH * U).sum(-1), (UH * w_pre).sum(-1)
            dc_f16 = _safe_f16(torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.squeeze(-1))).unsqueeze(-1)
            w_cand = dc_f16.float() * U
            l_cand = _sb_row_h_loss(w_cand, w_pre, H_sym)
            acc = l_cand < loss_cur - 1e-12
            d_f16 = torch.where(acc.unsqueeze(-1), dc_f16, d_f16)
            d = d_f16.float()
            w_hat = torch.where(acc.unsqueeze(-1), w_cand, w_hat)
            loss_cur = torch.where(acc, l_cand, loss_cur)

            G = (w_hat - w_pre) @ H_sym
            d_v = d.squeeze(-1)
            from cuda_fused_ops import SUBCD_Q6K, cuda_fused_available, fused_sb_subscale_cd_256
            if cuda_fused_available(dev):
                s_i = s_i.contiguous()
                w_hat, G = fused_sb_subscale_cd_256(
                    w_hat, G, H_sym, q_i, SUBCD_Q6K, d_row=d_v, sc_io=s_i,
                )
            else:
                inv_dv = _safe_inv(d_v)
                for sb in range(16):
                    s0, s1 = sb * 16, (sb + 1) * 16
                    H_bb = H_sym[s0:s1, s0:s1]
                    qb = q_i[:, sb, :].float()
                    h_qq = ((qb @ H_bb) * qb).sum(-1)
                    g_q = (G[:, s0:s1] * qb).sum(-1)
                    sc_c = s_i[:, sb]
                    alpha_opt = torch.where(h_qq > 1e-24, -g_q / h_qq.clamp(min=1e-24), zeros_o)
                    sc_fl = torch.floor(sc_c.float() + alpha_opt * inv_dv).clamp(-128.0, 127.0).to(torch.int32)
                    sc_mat = torch.stack([sc_c, sc_fl, (sc_fl + 1).clamp(-128, 127), (sc_c - 1).clamp(-128, 127), (sc_c + 1).clamp(-128, 127)], dim=-1)
                    al = d_v[:, None] * (sc_mat - sc_c[:, None]).float()
                    dL_5 = al * (2.0 * g_q[:, None] + al * h_qq[:, None])
                    best_dL, best_k = dL_5.min(dim=-1)
                    use_k = torch.where(best_dL < -1e-12, best_k, torch.zeros_like(best_k))
                    best_sc = sc_mat.gather(1, use_k.unsqueeze(1)).squeeze(1)
                    delta_b = (d_v * (best_sc - sc_c).float()).unsqueeze(-1) * qb
                    s_i[:, sb] = best_sc
                    w_hat[:, s0:s1] += delta_b
                    G.addmm_(delta_b, H_sym[s0:s1, :])

            dl = (d * s_i.float()).unsqueeze(-1).expand(O, 16, 16).reshape(O, 256)
            q_flat = q_i.reshape(O, 256)
            w_hat, q_flat, G = _cd_codes_tiled_scalar(
                w_hat, q_flat, G, H_sym, dl, _safe_inv(dl), kind="sym", qlo=-32.0, qhi=31.0,
                H4=H4, H4_inv=H4_inv,
            )
            q_i = q_flat.reshape(O, 16, 16)
            loss_cur = _sb_row_h_loss(w_hat, w_pre, H_sym)

        blk_new = _pack_q6k_from_params(d_f16, s_i, q_i)

    # ---------------- IQ4_XS (256-elem, 8x32 non-linear LUT + signed 6-bit scale) ----------------
    elif qtype == "iq4_xs" and B == 256:
        kv = _get_const("iq4_nl", dev)
        mids = 0.5 * (kv[:-1] + kv[1:])
        d_f16, ls_s, idx = _unpack_iq4_xs_full(blk_init)
        d = d_f16.float()
        w_hat = ((d * ls_s.float()).unsqueeze(-1) * kv[idx]).reshape(O, 256)
        loss_cur = loss0.clone()

        for sw_i in range(cd_sweeps):
            U = (ls_s.float().unsqueeze(-1) * kv[idx]).reshape(O, 256)
            UH = U @ H_sym
            suu, sux = (UH * U).sum(-1), (UH * w_pre).sum(-1)
            dc_f16 = _safe_f16(torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.squeeze(-1)).clamp(min=0.0)).unsqueeze(-1)
            w_cand = dc_f16.float() * U
            l_cand = _sb_row_h_loss(w_cand, w_pre, H_sym)
            acc = l_cand < loss_cur - 1e-12
            d_f16 = torch.where(acc.unsqueeze(-1), dc_f16, d_f16)
            d = d_f16.float()
            w_hat = torch.where(acc.unsqueeze(-1), w_cand, w_hat)
            loss_cur = torch.where(acc, l_cand, loss_cur)

            G = (w_hat - w_pre) @ H_sym
            d_v = d.squeeze(-1)
            from cuda_fused_ops import SUBCD_IQ4XS, cuda_fused_available, fused_sb_subscale_cd_256
            if cuda_fused_available(dev):
                ls_s = ls_s.contiguous()
                w_hat, G = fused_sb_subscale_cd_256(
                    w_hat, G, H_sym, idx, SUBCD_IQ4XS, d_row=d_v, sc_io=ls_s, lut_vals=kv,
                )
            else:
                inv_dv = _safe_inv(d_v)
                for sb in range(8):
                    s0, s1 = sb * 32, (sb + 1) * 32
                    H_bb = H_sym[s0:s1, s0:s1]
                    qb = kv[idx[:, sb, :]]
                    h_qq = ((qb @ H_bb) * qb).sum(-1)
                    g_q = (G[:, s0:s1] * qb).sum(-1)
                    sc_c = ls_s[:, sb]
                    alpha_opt = torch.where(h_qq > 1e-24, -g_q / h_qq.clamp(min=1e-24), zeros_o)
                    sc_fl = torch.floor(sc_c.float() + alpha_opt * inv_dv).clamp(-32.0, 31.0).to(torch.int32)
                    sc_mat = torch.stack([sc_c, sc_fl, (sc_fl + 1).clamp(-32, 31), (sc_c - 1).clamp(-32, 31), (sc_c + 1).clamp(-32, 31)], dim=-1)
                    al = d_v[:, None] * (sc_mat - sc_c[:, None]).float()
                    dL_5 = al * (2.0 * g_q[:, None] + al * h_qq[:, None])
                    best_dL, best_k = dL_5.min(dim=-1)
                    use_k = torch.where(best_dL < -1e-12, best_k, torch.zeros_like(best_k))
                    best_sc = sc_mat.gather(1, use_k.unsqueeze(1)).squeeze(1)
                    delta_b = (d_v * (best_sc - sc_c).float()).unsqueeze(-1) * qb
                    ls_s[:, sb] = best_sc
                    w_hat[:, s0:s1] += delta_b
                    G.addmm_(delta_b, H_sym[s0:s1, :])

            dl = (d * ls_s.float()).unsqueeze(-1).expand(O, 8, 32).reshape(O, 256)
            idx_flat = idx.reshape(O, 256)
            w_hat, idx_flat, G = _cd_codes_tiled_scalar(
                w_hat, idx_flat, G, H_sym, dl, _safe_inv(dl), kind="lut", lut_vals=kv, lut_mids=mids,
                H4=H4, H4_inv=H4_inv,
            )
            idx = idx_flat.reshape(O, 8, 32)
            if sw_i + 1 < cd_sweeps:
                loss_cur = _sb_row_h_loss(w_hat, w_pre, H_sym)

        blk_new = _pack_iq4_xs_from_params(d_f16, ls_s, idx)

    # ---------------- 32-elem types (Q4_0, IQ4_NL, Q8_0, MXFP4) batched over B_outer ----------------
    elif qtype in ("q4_0", "iq4_nl", "q8_0", "mxfp4") and (B % 32 == 0):
        n_b = B // 32
        b = blk_init.reshape(O, n_b, spec.type_size)
        if qtype == "mxfp4":
            e_u8 = b[:, :, 0].clone()
            d = _e8m0_to_fp32_half_torch(e_u8)
            qs = b[:, :, 1:].to(torch.int32)
            raw_c = torch.cat([qs & 0x0F, qs >> 4], dim=-1)
            svals = torch.tensor(_MXFP4_SORTED_VALS, device=dev, dtype=torch.float32)
            scodes = torch.tensor(_MXFP4_SORTED_CODES, device=dev, dtype=torch.int32)
            mids = 0.5 * (svals[:-1] + svals[1:])
            inv_code = torch.zeros(16, device=dev, dtype=torch.int32)
            for si, scv in enumerate(_MXFP4_SORTED_CODES):
                inv_code[scv] = si
            inv_code[8] = 7
            c_i = inv_code[raw_c.long()].reshape(O, B)
            w_hat = (d.unsqueeze(-1) * svals[c_i.reshape(O, n_b, 32).long()]).reshape(O, B)
        elif qtype == "q8_0":
            d_f16 = b[:, :, 0:2].contiguous().view(torch.float16).squeeze(-1)
            d = d_f16.float()
            c_i = b[:, :, 2:].view(torch.int8).to(torch.int32).reshape(O, B)
            w_hat = (d.unsqueeze(-1) * c_i.reshape(O, n_b, 32).float()).reshape(O, B)
        else:
            d_f16 = b[:, :, 0:2].contiguous().view(torch.float16).squeeze(-1)
            d = d_f16.float()
            qs = b[:, :, 2:].to(torch.int32)
            c_i = torch.cat([qs & 0x0F, qs >> 4], dim=-1).reshape(O, B)
            if qtype == "q4_0":
                w_hat = (d.unsqueeze(-1) * (c_i.reshape(O, n_b, 32).float() - 8.0)).reshape(O, B)
            else:
                kv = _get_const("iq4_nl", dev)
                mids = 0.5 * (kv[:-1] + kv[1:])
                w_hat = (d.unsqueeze(-1) * kv[c_i.reshape(O, n_b, 32).long()]).reshape(O, B)

        G = (w_hat - w_pre) @ H_sym
        from cuda_fused_ops import SUBCD_32F16, SUBCD_32MXFP4, cuda_fused_available, fused_sb_subscale_cd_256
        use_cu_32sub = cuda_fused_available(dev) and (B == 256)
        for _ in range(cd_sweeps):
            if use_cu_32sub:
                d = d.contiguous()
                if qtype == "mxfp4":
                    e_u8 = e_u8.contiguous()
                    w_hat, G = fused_sb_subscale_cd_256(
                        w_hat, G, H_sym, c_i, SUBCD_32MXFP4, d32_io=d, e32_io=e_u8, lut_vals=svals,
                    )
                else:
                    sk = 0 if qtype == "q8_0" else (1 if qtype == "q4_0" else 2)
                    w_hat, G = fused_sb_subscale_cd_256(
                        w_hat, G, H_sym, c_i, SUBCD_32F16, d32_io=d,
                        lut_vals=(kv if qtype == "iq4_nl" else None), sub_kind=sk,
                    )
                    d_f16 = d.to(torch.float16)
            else:
                for bi in range(n_b):
                    s0, s1 = bi * 32, (bi + 1) * 32
                    H_bb = H_sym[s0:s1, s0:s1]
                    if qtype == "q4_0":
                        ub = c_i[:, s0:s1].float() - 8.0
                    elif qtype == "q8_0":
                        ub = c_i[:, s0:s1].float()
                    elif qtype == "iq4_nl":
                        ub = kv[c_i[:, s0:s1].long()]
                    else:
                        ub = svals[c_i[:, s0:s1].long()]
                    h_uu = ((ub @ H_bb) * ub).sum(-1)
                    g_u = (G[:, s0:s1] * ub).sum(-1)
                    if qtype == "mxfp4":
                        ec = e_u8[:, bi].to(torch.int32)
                        dc_cur = d[:, bi]
                        e_mat = torch.stack([ec, (ec - 1).clamp(0, 254), (ec + 1).clamp(0, 254)], dim=-1)
                        d_mat = _e8m0_to_fp32_half_torch(e_mat.to(torch.uint8))
                        dd = d_mat - dc_cur[:, None]
                        dL_3 = dd * (2.0 * g_u[:, None] + dd * h_uu[:, None])
                        best_dL, best_k = dL_3.min(dim=-1)
                        use_k = torch.where(best_dL < -1e-12, best_k, torch.zeros_like(best_k))
                        best_e = e_mat.gather(1, use_k.unsqueeze(1)).squeeze(1).to(torch.uint8)
                        d_new = _e8m0_to_fp32_half_torch(best_e)
                        delta_b = (d_new - dc_cur).unsqueeze(-1) * ub
                        e_u8[:, bi] = best_e
                        d[:, bi] = d_new
                        w_hat[:, s0:s1] += delta_b
                        G.addmm_(delta_b, H_sym[s0:s1, :])
                    else:
                        dd_opt = torch.where(h_uu > 1e-24, -g_u / h_uu.clamp(min=1e-24), zeros_o)
                        dc_cand = _safe_f16(d[:, bi] + dd_opt)
                        dd_act = dc_cand.float() - d[:, bi]
                        dL = dd_act * (2.0 * g_u + dd_act * h_uu)
                        acc = dL < -1e-12
                        dd_a = torch.where(acc, dd_act, zeros_o)
                        d_f16[:, bi] = torch.where(acc, dc_cand, d_f16[:, bi])
                        d[:, bi] = d_f16[:, bi].float()
                        delta_b = dd_a.unsqueeze(-1) * ub
                        w_hat[:, s0:s1] += delta_b
                        G.addmm_(delta_b, H_sym[s0:s1, :])

            dl = d.unsqueeze(-1).expand(O, n_b, 32).reshape(O, B)
            if qtype == "q4_0":
                w_hat, c_i, G = _cd_codes_tiled_scalar(w_hat, c_i, G, H_sym, dl, _safe_inv(dl), kind="q4_0", H4=H4, H4_inv=H4_inv)
            elif qtype == "q8_0":
                w_hat, c_i, G = _cd_codes_tiled_scalar(w_hat, c_i, G, H_sym, dl, _safe_inv(dl), kind="sym", qlo=-127.0, qhi=127.0, H4=H4, H4_inv=H4_inv)
            elif qtype == "iq4_nl":
                w_hat, c_i, G = _cd_codes_tiled_scalar(w_hat, c_i, G, H_sym, dl, _safe_inv(dl), kind="lut", lut_vals=kv, lut_mids=mids, H4=H4, H4_inv=H4_inv)
            else:
                w_hat, c_i, G = _cd_codes_tiled_scalar(w_hat, c_i, G, H_sym, dl, _safe_inv(dl), kind="lut", lut_vals=svals, lut_mids=mids, H4=H4, H4_inv=H4_inv)

        if qtype == "q8_0":
            q_u8 = c_i.clamp(-127, 127).to(torch.int8).view(torch.uint8).reshape(O * n_b, 32)
            blk_new = torch.cat([_f16_to_u8_pair(d_f16.reshape(-1, 1)), q_u8], dim=-1).reshape(O, n_b, 34)
        elif qtype == "mxfp4":
            mc = scodes[c_i.long()].reshape(O * n_b, 32)
            qs = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
            blk_new = torch.cat([e_u8.reshape(O * n_b, 1), qs], dim=-1).reshape(O, n_b, 17)
        else:
            mc = c_i.clamp(0, 15).reshape(O * n_b, 32)
            qs = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
            blk_new = torch.cat([_f16_to_u8_pair(d_f16.reshape(-1, 1)), qs], dim=-1).reshape(O, n_b, 18)

    # ---------------- IQ3_S (256-elem, 4D 512-entry codebook + 4-bit odd scales) ----------------
    elif qtype == "iq3_s" and B == 256:
        b = blk_init.reshape(O, 110)
        d_f16 = b[:, 0:2].contiguous().view(torch.float16)
        d = d_f16.float()
        qs_b = b[:, 2:66].to(torch.int64)
        qh_b = b[:, 66:74].to(torch.int64)
        qh_sh = torch.arange(8, device=dev, dtype=torch.int64).view(1, 1, 8)
        idx = qs_b | ((((qh_b.unsqueeze(-1) >> qh_sh) & 1).reshape(O, 64)) << 8)
        signs_b = b[:, 74:106].to(torch.int32)
        s_sh = torch.arange(8, device=dev, dtype=torch.int32).view(1, 1, 8)
        is_neg = (((signs_b.unsqueeze(-1) >> s_sh) & 1).reshape(O, 256) == 1)
        scales_b = b[:, 106:110].to(torch.int32)
        sc_i = torch.stack([scales_b & 0x0F, scales_b >> 4], dim=-1).reshape(O, 8)
        grid = _get_const("iq3_s_grid", dev)
        grid_sq = (grid * grid).sum(dim=-1)
        signs = torch.where(is_neg, -1.0, 1.0)
        w_hat = ((d * (1.0 + 2.0 * sc_i.float())).reshape(O, 8, 1, 1) * grid[idx].reshape(O, 8, 8, 4)).reshape(O, 256) * signs
        loss_cur = loss0.clone()

        # Precompute all 64 4x4 damped inverses in ONE batched GPU op!
        H_q_all = H_sym.reshape(64, 4, 64, 4).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()  # (64, 4, 4)
        d_means = H_q_all.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-24)
        eye4 = torch.eye(4, device=dev, dtype=torch.float32).unsqueeze(0)
        H_inv4_all = torch.linalg.inv(H_q_all + 1e-4 * d_means.view(64, 1, 1) * eye4)

        for _ in range(cd_sweeps):
            U = ((1.0 + 2.0 * sc_i.float()).reshape(O, 8, 1, 1) * grid[idx].reshape(O, 8, 8, 4)).reshape(O, 256) * signs
            UH = U @ H_sym
            suu, sux = (UH * U).sum(-1), (UH * w_pre).sum(-1)
            dc_f16 = _safe_f16(torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.squeeze(-1)).clamp(min=0.0)).unsqueeze(-1)
            w_cand = dc_f16.float() * U
            l_cand = _sb_row_h_loss(w_cand, w_pre, H_sym)
            acc = l_cand < loss_cur - 1e-12
            d_f16 = torch.where(acc.unsqueeze(-1), dc_f16, d_f16)
            d = d_f16.float()
            w_hat = torch.where(acc.unsqueeze(-1), w_cand, w_hat)
            loss_cur = torch.where(acc, l_cand, loss_cur)

            G = (w_hat - w_pre) @ H_sym
            d_v = d.squeeze(-1)
            inv_dv = _safe_inv(d_v)
            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                H_bb = H_sym[s0:s1, s0:s1]
                ub = grid[idx[:, sb * 8 : (sb + 1) * 8]].reshape(O, 32) * signs[:, s0:s1]
                h_uu = ((ub @ H_bb) * ub).sum(-1)
                g_u = (G[:, s0:s1] * ub).sum(-1)
                sc_c = sc_i[:, sb]
                alpha_opt = torch.where(h_uu > 1e-24, -g_u / h_uu.clamp(min=1e-24), zeros_o)
                sc_fl = torch.floor(sc_c.float() + 0.5 * alpha_opt * inv_dv).clamp(0.0, 15.0).to(torch.int32)
                sc_mat = torch.stack([sc_c, sc_fl, (sc_fl + 1).clamp(0, 15), (sc_c - 1).clamp(0, 15), (sc_c + 1).clamp(0, 15)], dim=-1)
                al = 2.0 * d_v[:, None] * (sc_mat - sc_c[:, None]).float()
                dL_5 = al * (2.0 * g_u[:, None] + al * h_uu[:, None])
                best_dL, best_k = dL_5.min(dim=-1)
                use_k = torch.where(best_dL < -1e-12, best_k, torch.zeros_like(best_k))
                best_sc = sc_mat.gather(1, use_k.unsqueeze(1)).squeeze(1)
                delta_b = (2.0 * d_v * (best_sc - sc_c).float()).unsqueeze(-1) * ub
                sc_i[:, sb] = best_sc
                w_hat[:, s0:s1] += delta_b
                G.addmm_(delta_b, H_sym[s0:s1, :])

            db_all = d * (1.0 + 2.0 * sc_i.float())
            for qk in range(64):
                j0, j1 = qk * 4, (qk + 1) * 4
                H_qq = H_q_all[qk]
                G_q = G[:, j0:j1]
                w_cur = w_hat[:, j0:j1]
                w_tgt = w_cur - G_q @ H_inv4_all[qk]
                neg_c = w_tgt < 0.0
                sgn_c = torch.where(neg_c, -1.0, 1.0)
                db_k = db_all[:, qk // 8].unsqueeze(1)
                idx_c = (w_tgt.abs() @ grid.T - 0.5 * db_k * grid_sq.unsqueeze(0)).argmax(dim=-1)
                w_cand = db_k * grid[idx_c] * sgn_c
                delta_q = w_cand - w_cur
                dL = (delta_q * (2.0 * G_q + delta_q @ H_qq)).sum(dim=-1)
                acc = dL < -1e-12
                dq_acc = torch.where(acc.unsqueeze(-1), delta_q, torch.zeros_like(delta_q))
                idx[:, qk] = torch.where(acc, idx_c, idx[:, qk])
                is_neg[:, j0:j1] = torch.where(acc.unsqueeze(-1), neg_c, is_neg[:, j0:j1])
                signs[:, j0:j1] = torch.where(is_neg[:, j0:j1], -1.0, 1.0)
                w_hat[:, j0:j1] = w_cur + dq_acc
                G.addmm_(dq_acc, H_sym[j0:j1, :])
            loss_cur = _sb_row_h_loss(w_hat, w_pre, H_sym)

        idx_64 = idx.to(torch.int32)
        qs = (idx_64 & 0xFF).to(torch.uint8)
        bit8 = torch.arange(8, device=dev, dtype=torch.int32).view(1, 1, 8)
        qh = (((idx_64.reshape(O, 8, 8) >> 8) & 1) << bit8).sum(dim=-1).to(torch.uint8)
        signs_out = (is_neg.reshape(O, 32, 8).to(torch.int32) << bit8).sum(dim=-1).to(torch.uint8)
        sc_42 = sc_i.reshape(O, 4, 2)
        scales_out = ((sc_42[:, :, 0] & 0x0F) | ((sc_42[:, :, 1] & 0x0F) << 4)).to(torch.uint8)
        blk_new = torch.cat([_f16_to_u8_pair(d_f16), qs, qh, signs_out, scales_out], dim=-1).reshape(O, 1, 110)

    # ---------------- IQ3_XXS (256-elem, 4D 256-entry grid + 4-bit scales + 8-elem parity signs) ----------------
    elif qtype == "iq3_xxs" and B == 256:
        b = blk_init.reshape(O, 98)
        d_f16 = b[:, 0:2].contiguous().view(torch.float16)
        d = d_f16.float()
        idx = b[:, 2:66].to(torch.int64)  # (O, 64)
        sc_u32 = b[:, 66:98].contiguous().view(torch.int32)  # (O, 8)
        sc_i = (sc_u32 >> 28) & 0x0F  # (O, 8)
        ksigns = _get_const("ksigns", dev)
        s_sh = torch.tensor([0, 7, 14, 21], device=dev, dtype=torch.int32).view(1, 1, 4)
        s_idx = ((sc_u32.unsqueeze(-1) >> s_sh) & 0x7F).to(torch.int64)  # (O, 8, 4)
        s_bytes = ksigns[s_idx].to(torch.int32)
        b_sh = torch.arange(8, device=dev, dtype=torch.int32).view(1, 1, 1, 8)
        is_neg = (((s_bytes.unsqueeze(-1) >> b_sh) & 1) == 1).reshape(O, 256)
        signs = torch.where(is_neg, -1.0, 1.0)
        grid = _get_const("iq3_xxs_grid", dev)
        grid_sq = (grid * grid).sum(dim=-1)
        w_hat = ((d * (0.5 + sc_i.float()) * 0.5).reshape(O, 8, 1, 1) * grid[idx].reshape(O, 8, 8, 4)).reshape(O, 256) * signs
        loss_cur = loss0.clone()

        # Precompute all 32 8x8 damped inverses in ONE batched GPU op (jointly resolves 8-elem parity + 2 quads!)
        H_8_all = H_sym.reshape(32, 8, 32, 8).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()  # (32, 8, 8)
        d_means8 = H_8_all.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-24)
        eye8 = torch.eye(8, device=dev, dtype=torch.float32).unsqueeze(0)
        H_inv8_all = torch.linalg.inv(H_8_all + 1e-4 * d_means8.view(32, 1, 1) * eye8)
        h_diag_8_all = H_8_all.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12)  # (32, 8)

        for _ in range(cd_sweeps):
            # Step 1: Exact full-H_SS FP16 super-block scale d solve
            U = (((0.5 + sc_i.float()) * 0.5).reshape(O, 8, 1, 1) * grid[idx].reshape(O, 8, 8, 4)).reshape(O, 256) * signs
            UH = U @ H_sym
            suu, sux = (UH * U).sum(-1), (UH * w_pre).sum(-1)
            dc_f16 = _safe_f16(torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.squeeze(-1)).clamp(min=0.0)).unsqueeze(-1)
            w_cand = dc_f16.float() * U
            l_cand = _sb_row_h_loss(w_cand, w_pre, H_sym)
            acc = l_cand < loss_cur - 1e-12
            d_f16 = torch.where(acc.unsqueeze(-1), dc_f16, d_f16)
            d = d_f16.float()
            w_hat = torch.where(acc.unsqueeze(-1), w_cand, w_hat)
            loss_cur = torch.where(acc, l_cand, loss_cur)

            # Step 2: Exact full-H_SS 4-bit sub-block scale sc_i in [0..15] polish
            G = (w_hat - w_pre) @ H_sym
            d_v = d.squeeze(-1)
            inv_dv = _safe_inv(d_v)
            for sb in range(8):
                s0, s1 = sb * 32, (sb + 1) * 32
                H_bb = H_sym[s0:s1, s0:s1]
                ub = grid[idx[:, sb * 8 : (sb + 1) * 8]].reshape(O, 32) * signs[:, s0:s1]
                h_uu = ((ub @ H_bb) * ub).sum(-1)
                g_u = (G[:, s0:s1] * ub).sum(-1)
                sc_c = sc_i[:, sb]
                alpha_opt = torch.where(h_uu > 1e-24, -g_u / h_uu.clamp(min=1e-24), zeros_o)
                # db = d * (0.5 + sc) * 0.5 => delta_db = 0.5 * d * (sc_new - sc_c)
                sc_fl = torch.floor(sc_c.float() + 2.0 * alpha_opt * inv_dv).clamp(0.0, 15.0).to(torch.int32)
                sc_mat = torch.stack([sc_c, sc_fl, (sc_fl + 1).clamp(0, 15), (sc_c - 1).clamp(0, 15), (sc_c + 1).clamp(0, 15)], dim=-1)
                al = 0.5 * d_v[:, None] * (sc_mat - sc_c[:, None]).float()
                dL_5 = al * (2.0 * g_u[:, None] + al * h_uu[:, None])
                best_dL, best_k = dL_5.min(dim=-1)
                use_k = torch.where(best_dL < -1e-12, best_k, torch.zeros_like(best_k))
                best_sc = sc_mat.gather(1, use_k.unsqueeze(1)).squeeze(1)
                delta_b = (0.5 * d_v * (best_sc - sc_c).float()).unsqueeze(-1) * ub
                sc_i[:, sb] = best_sc
                w_hat[:, s0:s1] += delta_b
                G.addmm_(delta_b, H_sym[s0:s1, :])

            # Step 3: Exact 8-element joint parity-sign + 2-quad 4D-lattice CD under H_8x8
            db_all = d * (0.5 + sc_i.float()) * 0.5  # (O, 8)
            for pair in range(32):
                j0, j1 = pair * 8, (pair + 1) * 8
                H_88 = H_8_all[pair]
                G_8 = G[:, j0:j1]
                w_cur = w_hat[:, j0:j1]
                w_tgt = w_cur - G_8 @ H_inv8_all[pair]
                neg_c, sgn_c = _project_even_parity_signs_8(w_tgt, h_diag_8_all[pair].unsqueeze(0))
                db_k = db_all[:, pair // 4].unsqueeze(1)  # (O, 1)
                wt_s = (w_tgt * sgn_c).reshape(O * 2, 4)
                db_k2 = db_k.expand(O, 2).reshape(O * 2, 1)
                idx_pair = (wt_s @ grid.T - 0.5 * db_k2 * grid_sq.unsqueeze(0)).argmax(dim=-1).reshape(O, 2)
                w_cand = (db_k * grid[idx_pair].reshape(O, 8)) * sgn_c
                delta_8 = w_cand - w_cur
                dL = (delta_8 * (2.0 * G_8 + delta_8 @ H_88)).sum(dim=-1)
                acc = dL < -1e-12
                dq_acc = torch.where(acc.unsqueeze(-1), delta_8, torch.zeros_like(delta_8))
                idx[:, pair * 2 : pair * 2 + 2] = torch.where(acc.unsqueeze(-1), idx_pair, idx[:, pair * 2 : pair * 2 + 2])
                is_neg[:, j0:j1] = torch.where(acc.unsqueeze(-1), neg_c, is_neg[:, j0:j1])
                signs[:, j0:j1] = torch.where(is_neg[:, j0:j1], -1.0, 1.0)
                w_hat[:, j0:j1] = w_cur + dq_acc
                G.addmm_(dq_acc, H_sym[j0:j1, :])
            loss_cur = _sb_row_h_loss(w_hat, w_pre, H_sym)

        blk_new = _pack_iq3_xxs_from_params(d_f16, sc_i, idx, is_neg).reshape(O, 1, 98)
    else:
        return blk_init, w_hat0

    # Strict Per-Row Disk-Exact Monotonicity Gate (NEVER allows any row to regress!)
    # Scalar/LUT formats already maintain exact disk-rounded `w_hat` in registers (0.0e+00 vs dequantize_gpu)!
    if qtype in ("q4_K", "q5_K", "q6_K", "iq4_xs", "q8_0", "q4_0", "iq4_nl", "mxfp4"):
        w_hat_new = w_hat
    else:
        w_hat_new = dequantize_gpu(blk_new.reshape(-1), (O, B), qtype, device=dev)
    loss_new = _sb_row_h_loss(w_hat_new, w_pre, H_sym)
    keep_new = loss_new < loss0
    blk_final = torch.where(keep_new.view(O, 1, 1), blk_new, blk_init)
    w_hat_final = torch.where(keep_new.view(O, 1), w_hat_new, w_hat0)
    return blk_final, w_hat_final

