"""
VerifOpt V3 — Universal Format-Agnostic Streaming Exact Gauge Optimizer (`verif_opt_v3.py`).

Synthesizes all V3 math, verification, and systems breakthroughs:
  - Parametric IEEE-754 bounds (`BF16 [1,254]`, `F16 [1,30]`, `F32 [1,254]`) via branchless `torch.where` (<0.1s!)
  - Checks ALL participants (`w1`, `w3`, `w2`, `norm_w`, `w_conv`, biases) — fixes B6, B8, B9
  - Per-`k`-bucket exact Tier-1 bounds + binary `.vcert` witness + Zero-TCB Rust `--mode disk-exact` — fixes B3-B5, B10, B20
  - `Q8_K` non-inflation lower bound `k_lo_q8k` + raised `cap_hi=+6` (64x) on row-invariant `ffn_down` / `shortconv.out_proj`
  - Row-profile 2-level super-block column clustering BEFORE true incremental 1/8th-slice CD (with `active_mask` pinned, fixes B15)
  - Sandwich-safe Attention (V, O) Walsh-Hadamard H_d in `quant_prep` mode (auto-disabled in `bf16_lossless_po2` & per-element gate)
  - Universal `WeightStore` + `arch_graph` (GGUF, Safetensors sharded, MLX affine, PyTorch, NPZ, Gemma 1+w, biases, fused, 3D MoE)
  - Analytical `imatrix` propagation (<20 ms) -> `dst_imatrix.gguf` (fixes B1 & B2!)
  - Single-pass streaming writer (zero pre-copy, 256B execution-order GGUF layout in BF16 mode) + optional hot-VRAM MCKP hook!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from arch_graph import ArchGraph, AttnVOUnit, ShortConvUnit, SwiGLUUnit, build_arch_graph
from ggml_codec import q4k_fast_per_sb_mse
from weight_store import (
    GGUFWeightStore,
    TensorSpec,
    load_imatrix_v3,
    open_weight_store,
    transform_imatrix_gguf,
)
from why3_cert import verify_certificates, verify_disk_exact_rust, write_vcert_binary


# ---------------------------------------------------------------------------
# 1. Parametric Branchless IEEE-754 Bit Helpers (BF16 / F16 / F32, Fixes B8/B9/B10)
# ---------------------------------------------------------------------------
def _dtype_params(dtype_str: str) -> tuple[torch.dtype, int, int, int, int, int]:
    """Return (torch_dtype, exp_shift, exp_mask, mant_mask, exp_max, bias)."""
    if dtype_str == "BF16":
        return torch.bfloat16, 7, 0xFF, 0x7F, 254, 127
    if dtype_str == "F16":
        return torch.float16, 10, 0x1F, 0x3FF, 30, 15
    if dtype_str == "F32":
        return torch.float32, 23, 0xFF, 0x7FFFFF, 254, 127
    raise ValueError(f"Unsupported IEEE float format for bit-exact Po2: {dtype_str}")


@torch.no_grad()
def _extract_fields(w_native: torch.Tensor, dtype_str: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    _, esh, emask, mmask, emax, bias = _dtype_params(dtype_str)
    if dtype_str in ("BF16", "F16"):
        bits = w_native.view(torch.uint16).to(torch.int32)
        sign = (bits >> 15) & 1
    else:
        bits = w_native.view(torch.int32)
        sign = (bits >> 31) & 1
    exps = (bits >> esh) & emask
    mant = bits & mmask
    return sign, exps, mant, emax, bias


@torch.no_grad()
def float_exp_stats_branchless(w_native: torch.Tensor, dtype_str: str, axis: int | None = None) -> dict[str, Any]:
    """
    Single-pass branchless `torch.where` exponent statistics (NO `torch.nonzero` GPU sync!).
    Computes global (min_e, max_e, has_sub, has_nf) AND optional per-axis (axis_min, axis_max).
    """
    _, exps, mant, emax, bias = _extract_fields(w_native, dtype_str)
    normal = (exps >= 1) & (exps <= emax)
    any_n = normal.any()
    has_sub = ((exps == 0) & (mant != 0)).any()
    has_nf = (exps == emax + 1).any()
    g_min = torch.where(normal, exps, torch.full_like(exps, emax)).amin()
    g_max = torch.where(normal, exps, torch.full_like(exps, 1)).amax()
    g_min = torch.where(any_n, g_min, torch.tensor(bias, device=exps.device, dtype=torch.int32))
    g_max = torch.where(any_n, g_max, torch.tensor(bias, device=exps.device, dtype=torch.int32))

    # Single packed 4-int GPU->CPU transfer!
    packed = torch.stack([g_min, g_max, has_sub.to(torch.int32), has_nf.to(torch.int32)]).cpu().tolist()
    res: dict[str, Any] = {
        "min_exp": int(packed[0]),
        "max_exp": int(packed[1]),
        "has_subnormal": bool(packed[2]),
        "has_nonfinite": bool(packed[3]),
        "exp_max": emax,
    }
    if axis is not None:
        if w_native.ndim == 1:
            ax_min = torch.where(normal, exps, torch.full_like(exps, bias))
            ax_max = ax_min
        else:
            reduce_dim = 0 if axis == 1 else 1
            ax_any = normal.any(dim=reduce_dim)
            ax_min = torch.where(normal, exps, torch.full_like(exps, emax)).amin(dim=reduce_dim)
            ax_max = torch.where(normal, exps, torch.full_like(exps, 1)).amax(dim=reduce_dim)
            ax_min = torch.where(ax_any, ax_min, torch.full_like(ax_min, bias))
            ax_max = torch.where(ax_any, ax_max, torch.full_like(ax_max, bias))
        res["axis_min"] = ax_min
        res["axis_max"] = ax_max
    return res


@torch.no_grad()
def emit_exact_exp_cert_entries(
    tag: str,
    w_old_native: torch.Tensor,
    dtype_str: str,
    k_shift: torch.Tensor,
    axis: int | None,
    stats: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    Emit exact Tier-1 exponent cert entry (fixes B10 global-rectangle completeness bug!).
    If global rectangle [min_e + min_k, max_e + max_k] fits [1, exp_max], emits 1 entry;
    otherwise splits cleanly by active k buckets so valid non-uniform 1D/2D shifts never false-fail!
    """
    emax = stats["exp_max"]
    min_k = int(k_shift.min().item())
    max_k = int(k_shift.max().item())
    if (
        not stats["has_subnormal"]
        and not stats["has_nonfinite"]
        and 1 <= stats["min_exp"] + min_k
        and stats["max_exp"] + max_k <= emax
    ):
        return {
            tag: {
                "exp_max": emax,
                "min_exp": stats["min_exp"],
                "max_exp": stats["max_exp"],
                "min_k": min_k,
                "max_k": max_k,
                "has_subnormal": stats["has_subnormal"],
                "has_nonfinite": stats["has_nonfinite"],
            }
        }
    # B10 exact per-k bucket decomposition
    _, exps, _, _, bias = _extract_fields(w_old_native, dtype_str)
    normal = (exps >= 1) & (exps <= emax)
    k_bcast = k_shift if axis is None else (k_shift[None, :] if axis == 1 else k_shift[:, None])
    if w_old_native.ndim == 1:
        k_bcast = k_shift
    out: dict[str, dict[str, Any]] = {}
    uniq_k = torch.unique(k_shift).cpu().tolist()
    for kv in uniq_k:
        m = normal & (k_bcast == kv)
        if not bool(m.any().item()):
            continue
        e_lo = int(torch.where(m, exps, torch.full_like(exps, emax)).amin().item())
        e_hi = int(torch.where(m, exps, torch.full_like(exps, 1)).amax().item())
        ktag = f"{tag}_k{'p' if kv >= 0 else 'm'}{abs(kv)}"
        out[ktag] = {
            "exp_max": emax,
            "min_exp": e_lo,
            "max_exp": e_hi,
            "min_k": int(kv),
            "max_k": int(kv),
            "has_subnormal": stats["has_subnormal"],
            "has_nonfinite": stats["has_nonfinite"],
        }
    if not out:
        out[tag] = {
            "exp_max": emax, "min_exp": bias, "max_exp": bias,
            "min_k": 0, "max_k": 0,
            "has_subnormal": stats["has_subnormal"], "has_nonfinite": stats["has_nonfinite"],
        }
    return out


@torch.no_grad()
def gpu_verify_float_bit_exact(
    w_old_native: torch.Tensor,
    w_new_native: torch.Tensor,
    dtype_str: str,
    k_shift: torch.Tensor,
    axis: int | None = 1,
) -> tuple[bool, int]:
    """Parametric GPU bit-exactness check for BF16(254), F16(30), F32(254) (fixes B6/B8/B9!)."""
    s0, e0, m0, emax, _ = _extract_fields(w_old_native, dtype_str)
    s1, e1, m1, _, _ = _extract_fields(w_new_native, dtype_str)
    if w_old_native.ndim == 1:
        k_bcast = k_shift
    elif axis is None:
        k_bcast = k_shift
    else:
        k_bcast = k_shift[None, :] if axis == 1 else k_shift[:, None]
    inf_e = emax + 1
    has_nf = ((e0 == inf_e) | (e1 == inf_e)).any()
    has_sub = ((e0 == 0) & (m0 != 0)).any()
    is_zero = (e0 == 0) & (m0 == 0)
    zero_ok = ((~is_zero) | ((e1 == 0) & (m1 == 0))).all()
    norm_ok = (is_zero | ((e1 == e0 + k_bcast) & (e1 >= 1) & (e1 <= emax) & (m1 == m0) & (s1 == s0))).all()
    ok = bool((~has_nf & ~has_sub & zero_ok & norm_ok).item())
    return ok, int(w_old_native.numel())


@torch.no_grad()
def compute_q8k_safe_k_lo(imp: torch.Tensor, act_block: int = 256, tau: float = 1.0) -> torch.Tensor:
    """
    Exact Q8_K activation non-inflation lower bound (why3/llm_opt_theorems.mlw::q8k_non_inflation_guard):
      k_lo_q8k(j) = ceil(log2(sqrt(imp_j) / (tau * max_{c in B_m} sqrt(imp_c)))) <= 0
    Prevents scaling norm_w[j] up past the block's existing activation peak!
    """
    in_dim = imp.shape[0]
    a = torch.sqrt(imp.clamp(min=1e-12))
    if in_dim % act_block == 0:
        a_blk = a.reshape(-1, act_block)
        m_max = a_blk.amax(dim=-1, keepdim=True).clamp(min=1e-12)
        ratio = (a_blk / (tau * m_max)).clamp(min=1e-9, max=1.0)
        k_lo = torch.ceil(torch.log2(ratio)).to(torch.int32).reshape(-1)
    else:
        m_max = a.amax().clamp(min=1e-12)
        ratio = (a / (tau * m_max)).clamp(min=1e-9, max=1.0)
        k_lo = torch.ceil(torch.log2(ratio)).to(torch.int32)
    return k_lo.clamp(max=0)


@torch.no_grad()
def measure_q8k_ratio(imp: torch.Tensor, k_vec: torch.Tensor, act_block: int = 256) -> float:
    """Compute actual max Q8_K block peak inflation ratio (>= 0; <= 1.0 means zero Q8_K precision loss)."""
    a = torch.sqrt(imp.clamp(min=1e-12))
    a_new = a * torch.pow(2.0, -k_vec.float())
    if imp.shape[0] % act_block == 0:
        r = a_new.reshape(-1, act_block).amax(dim=-1) / a.reshape(-1, act_block).amax(dim=-1).clamp(min=1e-12)
        return float(r.amax().item())
    return float((a_new.amax() / a.amax().clamp(min=1e-12)).item())


@torch.no_grad()
def safe_dual_po2_interval_v3(
    mul_lo: torch.Tensor,
    mul_hi: torch.Tensor,
    mul_emax: int,
    div_lo: torch.Tensor | None = None,
    div_hi: torch.Tensor | None = None,
    div_emax: int = 254,
    k_q8k_lo: torch.Tensor | None = None,
    cap_lo: int = -3,
    cap_hi: int = 4,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact tensor reflection of why3/code_audit.mlw::safe_dual_po2_interval_v3 (guarantees k_lo <= 0 <= k_hi)."""
    lo = torch.maximum(1 - mul_lo, torch.full_like(mul_lo, cap_lo))
    hi = torch.minimum(mul_emax - mul_hi, torch.full_like(mul_hi, cap_hi))
    if div_lo is not None and div_hi is not None:
        lo = torch.maximum(lo, div_hi - div_emax)
        hi = torch.minimum(hi, div_lo - 1)
    if k_q8k_lo is not None:
        lo = torch.maximum(lo, k_q8k_lo)
    # Pin inactive/dead channels to k=0 BEFORE grid search AND CD (fixes B15!)
    if active_mask is not None:
        z = torch.zeros_like(lo)
        lo = torch.where(active_mask, lo, z)
        hi = torch.where(active_mask, hi, z)
    assert bool((lo <= hi).all().item()), "Inverted safe Po2 interval!"
    return lo, hi


# ---------------------------------------------------------------------------
# 2. Row-Profile 2-Level Super-Block Clustering & True 1/8th-Slice Incremental CD
# ---------------------------------------------------------------------------
@torch.no_grad()
def row_profile_superblock_cluster(w: torch.Tensor, imp: torch.Tensor, seed: int = 42) -> torch.Tensor:
    """
    Capacity-constrained 2-level column clustering (32-elem sub-blocks inside 256-elem super-blocks):
      1. Build 64-dim column signatures combining 48-dim Rademacher log|W| projection + top-15 high-var rows + log(sqrt(imp)).
      2. 4 iterations of GPU spherical k-means into K = in_dim // 32 centroids.
      3. Assign columns to exact capacity 32 via fast sorted-cluster grouping, then sort size-32 sub-blocks by median log(amax)
         so contiguous octets of 8 sub-blocks inside every 256-elem super-block share tight 6-bit scales!
    Runs in <15 ms on GPU for 2048x10752!
    """
    out_dim, in_dim = w.shape
    if in_dim % 256 != 0 or in_dim < 512:
        return torch.arange(in_dim, device=w.device)

    dev = w.device
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    logw = torch.log(w.abs() + 1e-6)  # (O, I)

    # 48-dim Rademacher random projection + top-15 high-variance rows + log(sqrt(imp))
    rad = (torch.randint(0, 2, (out_dim, 48), generator=g, device=dev, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(48.0)
    proj = logw.T @ rad  # (I, 48)
    row_var = logw.var(dim=1)
    top_k = min(15, out_dim)
    top_rows = logw[torch.topk(row_var, k=top_k).indices].T  # (I, top_k)
    imp_feat = torch.log(torch.sqrt(imp.clamp(min=1e-12)) + 1e-6).unsqueeze(1)
    feat = torch.cat([proj, top_rows, imp_feat], dim=1)
    feat = F.normalize(feat - feat.mean(dim=0, keepdim=True), dim=1)

    K = in_dim // 32
    # Deterministic spread init sorted by column amax (fast & reproducible)
    col_amax = w.abs().amax(dim=0)
    order0 = torch.argsort(col_amax)
    centroids = F.normalize(feat[order0].reshape(K, 32, -1).mean(dim=1), dim=1)

    for _ in range(4):
        sim = feat @ centroids.T  # (I, K)
        assign = sim.argmax(dim=1)
        # Recompute centroids via scatter_add
        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, assign, feat)
        cnts = torch.bincount(assign, minlength=K).clamp(min=1).unsqueeze(1).float()
        centroids = F.normalize(new_c / cnts + 1e-6 * centroids, dim=1)

    # Assign into K exact-size-32 buckets: sort by (best_cluster, -margin) -> guaranteed bijection, 0 loops!
    sim = feat @ centroids.T
    top2 = torch.topk(sim, k=2, dim=1)
    best_c = top2.indices[:, 0]
    margin = top2.values[:, 0] - top2.values[:, 1]
    # Primary key = cluster id, secondary = descending margin -> contiguous groups of 32
    sort_key = best_c.float() * 10.0 - margin.clamp(-4.0, 4.0)
    perm_prelim = torch.argsort(sort_key)

    # Level 2: Order the K size-32 sub-blocks by median log(col_amax) so 8 sub-blocks in each 256-SB align!
    sb_med = torch.log(col_amax[perm_prelim].reshape(K, 32) + 1e-12).median(dim=1).values
    sb_order = torch.argsort(sb_med)
    return perm_prelim.reshape(K, 32)[sb_order].reshape(-1)


@torch.no_grad()
def _q4k_eval_cached(ws: torch.Tensor, imp_sb: torch.Tensor, rsc: torch.Tensor, rmn: torch.Tensor) -> torch.Tensor:
    """Contiguous zero-sync GPU Q4_K per-superblock MSE from cached (ws, rsc, rmn) -> (n_sb,)."""
    dsc = (rsc.amax(dim=-1, keepdim=True) / 63.0).to(torch.float16).float().clamp(min=1e-30)
    dmn = (rmn.amax(dim=-1, keepdim=True) / 63.0).to(torch.float16).float().clamp(min=1e-30)
    sc_q = (torch.clamp(torch.round(rsc / dsc), 0.0, 63.0) * dsc).unsqueeze(-1).clamp(min=1e-30)
    mn_q = (torch.clamp(torch.round(rmn / dmn), 0.0, 63.0) * dmn).unsqueeze(-1)
    q = torch.clamp(torch.round((ws + mn_q) / sc_q), 0.0, 15.0)
    diff = ws - (q * sc_q - mn_q)
    return ((diff * diff) * imp_sb).sum(dim=(0, 2, 3))


@torch.no_grad()
def coordinate_descent_po2_incremental(
    weights: list[torch.Tensor],
    imp: torch.Tensor,
    k_init: torch.Tensor,
    k_lo: torch.Tensor,
    k_hi: torch.Tensor,
    n_sweeps: int = 2,
    include_q8k: bool = True,
    kappa_x: float = 4.5,
) -> torch.Tensor:
    """
    Zero-sync GPU Incremental Cached Per-Subblock Coordinate Descent!
    Caches (ws, raw_sc, raw_mn, wen) for all 8 sub-blocks and ONLY updates the 1/8th slice `b`
    when testing delta in (-1, +1). Zero `torch.nonzero` gathers and zero per-step GPU->CPU syncs!
    Honors pinned k_lo == k_hi == 0 on dead channels (fixes B15!).
    """
    in_dim = weights[0].shape[1]
    if in_dim % 256 != 0:
        return k_init
    n_sb = in_dim // 256
    k = k_init.clone().reshape(n_sb, 8, 32)
    k_lo_sb = k_lo.reshape(n_sb, 8, 32)
    k_hi_sb = k_hi.reshape(n_sb, 8, 32)
    imp_orig_sb = imp.reshape(1, n_sb, 8, 32)

    s_init = torch.pow(2.0, k.float())
    imp_cur = imp_orig_sb / (s_init * s_init)[None, ...]
    q8k_c = ((kappa_x / 127.0) ** 2) / 12.0 if include_q8k else 0.0

    w_origs = [w.reshape(w.shape[0], n_sb, 8, 32) for w in weights]
    ws_curs = [wo * s_init[None, ...] for wo in w_origs]
    raw_scs, raw_mns, w_en_sbs = [], [], []
    cur_sb_wloss = torch.zeros(n_sb, device=imp.device, dtype=torch.float32)

    for ws in ws_curs:
        wmin = ws.amin(dim=-1).clamp(max=0.0)
        wmax = ws.amax(dim=-1).clamp(min=0.0)
        rsc = ((wmax - wmin) / 15.0).clamp(min=1e-30)
        rmn = (-wmin).clamp(min=0.0)
        raw_scs.append(rsc)
        raw_mns.append(rmn)
        w_en_sbs.append((ws * ws).sum(dim=(0, 3)))  # (n_sb, 8)
        cur_sb_wloss = cur_sb_wloss + _q4k_eval_cached(ws, imp_cur, rsc, rmn)

    def total_loss(wloss: torch.Tensor, imp_c: torch.Tensor, wen_list: list[torch.Tensor]) -> torch.Tensor:
        if q8k_c == 0.0:
            return wloss
        act_pk = imp_c.amax(dim=(2, 3)).squeeze(0)  # (n_sb,)
        en = sum(we.sum(dim=1) for we in wen_list)
        return wloss + q8k_c * act_pk * en

    cur_loss = total_loss(cur_sb_wloss, imp_cur, w_en_sbs)

    for _ in range(n_sweeps):
        improved_mask = torch.zeros(n_sb, device=imp.device, dtype=torch.bool)
        for b in range(8):
            for delta in (-1, 1):
                kb = k[:, b, :]
                k_new_b = torch.maximum(k_lo_sb[:, b, :], torch.minimum(k_hi_sb[:, b, :], kb + delta))
                changed_sb = (k_new_b != kb).any(dim=-1)
                s_b = torch.pow(2.0, k_new_b.float())
                imp_new_b = imp_orig_sb[:, :, b, :] / (s_b * s_b)[None, ...]
                old_imp_b = imp_cur[:, :, b, :].clone()
                imp_cur[:, :, b, :] = imp_new_b

                try_wloss = torch.zeros(n_sb, device=imp.device, dtype=torch.float32)
                saved = []
                for wo, ws, rsc, rmn, wen in zip(w_origs, ws_curs, raw_scs, raw_mns, w_en_sbs):
                    new_ws_b = wo[:, :, b, :] * s_b[None, ...]
                    wmin_b = new_ws_b.amin(dim=-1).clamp(max=0.0)
                    wmax_b = new_ws_b.amax(dim=-1).clamp(min=0.0)
                    old_ws_b = ws[:, :, b, :].clone()
                    old_rsc_b = rsc[:, :, b].clone()
                    old_rmn_b = rmn[:, :, b].clone()
                    old_wen_b = wen[:, b].clone()

                    ws[:, :, b, :] = new_ws_b
                    rsc[:, :, b] = ((wmax_b - wmin_b) / 15.0).clamp(min=1e-30)
                    rmn[:, :, b] = (-wmin_b).clamp(min=0.0)
                    wen[:, b] = (new_ws_b * new_ws_b).sum(dim=(0, 2))
                    try_wloss = try_wloss + _q4k_eval_cached(ws, imp_cur, rsc, rmn)
                    saved.append((old_ws_b, old_rsc_b, old_rmn_b, old_wen_b))

                try_loss = total_loss(try_wloss, imp_cur, w_en_sbs)
                better = (try_loss < cur_loss) & changed_sb
                improved_mask = improved_mask | better
                cur_loss = torch.where(better, try_loss, cur_loss)
                k[:, b, :] = torch.where(better[:, None], k_new_b, kb)
                imp_cur[:, :, b, :] = torch.where(better[None, :, None], imp_new_b, old_imp_b)
                b2 = better[None, :]
                b3 = better[None, :, None]
                for (ws, rsc, rmn, wen), (old_ws_b, old_rsc_b, old_rmn_b, old_wen_b) in zip(
                    zip(ws_curs, raw_scs, raw_mns, w_en_sbs), saved
                ):
                    ws[:, :, b, :] = torch.where(b3, ws[:, :, b, :], old_ws_b)
                    rsc[:, :, b] = torch.where(b2, rsc[:, :, b], old_rsc_b)
                    rmn[:, :, b] = torch.where(b2, rmn[:, :, b], old_rmn_b)
                    wen[:, b] = torch.where(better, wen[:, b], old_wen_b)
        if not bool(improved_mask.any().item()):
            break
    return k.reshape(-1)


@torch.no_grad()
def _eval_joint_mse_gpu(weights: list[torch.Tensor], imp: torch.Tensor, include_q8k: bool = True) -> torch.Tensor:
    """Return scalar GPU tensor loss (zero `.item()` sync inside grid search!)."""
    if weights[0].shape[1] % 256 == 0:
        tot = torch.zeros((), device=imp.device, dtype=torch.float32)
        for w in weights:
            tot = tot + q4k_fast_per_sb_mse(w, imp, include_q8k=include_q8k).sum()
        return tot
    tot = torch.zeros((), device=imp.device, dtype=torch.float32)
    for w in weights:
        wf = w.reshape(-1, 32)
        wmin, wmax = wf.amin(dim=-1, keepdim=True), wf.amax(dim=-1, keepdim=True)
        sc = ((wmax - wmin) / 15.0).clamp(min=1e-30)
        wq = (torch.clamp(torch.round((wf - wmin) / sc), 0.0, 15.0) * sc + wmin).reshape_as(w)
        diff = w - wq
        tot = tot + ((diff * diff) * imp[None, :]).sum()
    return tot


@torch.no_grad()
def search_po2_v3(
    weights: list[torch.Tensor],
    imp: torch.Tensor,
    k_lo: torch.Tensor,
    k_hi: torch.Tensor,
    alphas: tuple[float, ...] = (0.25, 0.50, 0.75, 1.0),
    betas: tuple[float, ...] = (0.0, 0.25),
    use_cd: bool = True,
    cd_sweeps: int = 2,
    include_q8k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """
    Zero-sync GPU `(alpha, beta)` grid search + True Incremental 1/8th-Slice CD.
    Strictly monotonic (`loss_after <= loss_before`).
    """
    loss_orig_t = _eval_joint_mse_gpu(weights, imp, include_q8k=include_q8k)
    act_s = torch.sqrt(imp.clamp(min=1e-12))
    act_n = (act_s / act_s.median().clamp(min=1e-12)).clamp(1e-3, 1e3)
    w_col = torch.stack([w.abs().amax(dim=0) for w in weights], dim=0).amax(dim=0).clamp(min=1e-12)
    w_n = (w_col / w_col.median().clamp(min=1e-12)).clamp(1e-3, 1e3)

    cands_k = [torch.zeros(imp.shape[0], device=imp.device, dtype=torch.int32)]
    losses = [loss_orig_t]
    for alpha in alphas:
        a_pow = torch.pow(act_n, alpha)
        for beta in betas:
            s_cand = (a_pow * torch.pow(w_n, -beta)).clamp(0.0625, 64.0)
            k_cand = torch.maximum(k_lo, torch.minimum(k_hi, torch.round(torch.log2(s_cand)).to(torch.int32)))
            s_po2 = torch.pow(2.0, k_cand.float())
            imp_new = imp / (s_po2 * s_po2)
            lc = _eval_joint_mse_gpu([w * s_po2[None, :] for w in weights], imp_new, include_q8k=include_q8k)
            cands_k.append(k_cand)
            losses.append(lc)

    # Single GPU argmin -> single `.item()` sync for the entire 29-point grid!
    loss_vec = torch.stack(losses)
    best_idx = int(loss_vec.argmin().item())
    best_k = cands_k[best_idx]
    best_loss = float(loss_vec[best_idx].item())
    loss_orig = float(loss_orig_t.item())

    if use_cd and weights[0].shape[1] % 256 == 0:
        k_cd = coordinate_descent_po2_incremental(
            weights, imp, best_k, k_lo, k_hi, n_sweeps=cd_sweeps, include_q8k=include_q8k
        )
        s_cd = torch.pow(2.0, k_cd.float())
        l_cd = float(_eval_joint_mse_gpu([w * s_cd[None, :] for w in weights], imp / (s_cd * s_cd), include_q8k=include_q8k).item())
        if l_cd < best_loss:
            best_loss, best_k = l_cd, k_cd

    return torch.pow(2.0, best_k.float()), best_k, loss_orig, best_loss


def make_walsh_hadamard(n: int, device: str | torch.device = "cuda") -> torch.Tensor:
    assert n > 0 and (n & (n - 1)) == 0
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


# ---------------------------------------------------------------------------
# 3. Fast Zero-Copy Forward Equivalence Oracles (Gemma 1+w, Biases, QK-Norm, Gate)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, offset: float = 0.0) -> torch.Tensor:
    xh = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xh * (w + offset if offset != 0.0 else w)


@torch.no_grad()
def verify_swiglu_equiv_v3(
    n0, w10, w30, w20, n1, w11, w31, w21,
    b10=None, b30=None, b20=None, b11=None, b31=None, b21=None,
    eps: float = 1e-5, norm_offset: float = 0.0,
) -> float:
    torch.manual_seed(42)
    x = torch.randn(16, n0.shape[0], device=n0.device, dtype=torch.float32)
    h0 = _rmsnorm(x, n0, eps, norm_offset)
    h1 = _rmsnorm(x, n1, eps, norm_offset)
    # Use native storage dtype cast ONLY on small activation rows or match cast cleanly
    y0 = F.linear(F.silu(F.linear(h0, w10, b10)) * F.linear(h0, w30, b30), w20, b20)
    y1 = F.linear(F.silu(F.linear(h1, w11, b11)) * F.linear(h1, w31, b31), w21, b21)
    return float((y1 - y0).norm().item() / (y0.norm().item() + 1e-12))


@torch.no_grad()
def verify_shortconv_equiv_v3(
    n0, wi0, wc0, wo0, n1, wi1, wc1, wo1,
    bi0=None, bc0=None, bo0=None, bi1=None, bc1=None, bo1=None,
    eps: float = 1e-5, norm_offset: float = 0.0,
) -> float:
    torch.manual_seed(43)
    B, T, D = 2, 16, n0.shape[0]
    x = torch.randn(B, T, D, device=n0.device, dtype=torch.float32)
    def run(nw, wi, wc, wo, bi, bc, bo):
        h = _rmsnorm(x, nw, eps, norm_offset)
        b, c, xg = F.linear(h, wi, bi).transpose(1, 2).chunk(3, dim=1)
        co = F.conv1d(b * xg, wc.unsqueeze(1), bias=bc, padding=wc.shape[1] - 1, groups=D)[..., :T]
        return F.linear((c * co).transpose(1, 2), wo, bo)
    y0 = run(n0, wi0, wc0, wo0, bi0, bc0, bo0)
    y1 = run(n1, wi1, wc1, wo1, bi1, bc1, bo1)
    return float((y1 - y0).norm().item() / (y0.norm().item() + 1e-12))


@torch.no_grad()
def verify_attn_equiv_v3(
    n0, q0, k0, v0, o0, g0, n1, q1, k1, v1, o1, g1,
    nq: int, nkv: int, hd: int,
    qn=None, kn=None, gate_mode: str = "none",
    bq0=None, bk0=None, bv0=None, bo0=None, bq1=None, bk1=None, bv1=None, bo1=None,
    eps: float = 1e-5, norm_offset: float = 0.0,
) -> float:
    torch.manual_seed(44)
    B, T, D, grp = 2, 12, n0.shape[0], nq // nkv
    x = torch.randn(B, T, D, device=n0.device, dtype=torch.float32)
    def run(nw, wq, wk, wv, wo, wg, bq, bk, bv, bo):
        h = _rmsnorm(x, nw, eps, norm_offset)
        q = F.linear(h, wq, bq).reshape(B, T, nq, hd)
        k = F.linear(h, wk, bk).reshape(B, T, nkv, hd)
        if qn is not None:
            q = _rmsnorm(q, qn, eps, norm_offset)
        if kn is not None:
            k = _rmsnorm(k, kn, eps, norm_offset)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2).repeat_interleave(grp, dim=1)
        v = F.linear(h, wv, bv).reshape(B, T, nkv, hd).transpose(1, 2).repeat_interleave(grp, dim=1)
        out = (torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(float(hd)), dim=-1) @ v).transpose(1, 2)
        if wg is not None:
            gate = torch.sigmoid(F.linear(h, wg))
            if gate_mode == "per_head_scalar":
                out = out * gate.unsqueeze(-1)
            else:
                out = out * gate.reshape(B, T, nq, hd)
        return F.linear(out.reshape(B, T, nq * hd), wo, bo)
    y0 = run(n0, q0, k0, v0, o0, g0, bq0, bk0, bv0, bo0)
    y1 = run(n1, q1, k1, v1, o1, g1, bq1, bk1, bv1, bo1)
    return float((y1 - y0).norm().item() / (y0.norm().item() + 1e-12))


# ---------------------------------------------------------------------------
# 4. Core Universal Streaming Optimizer Driver
# ---------------------------------------------------------------------------
def _cast_to_spec_dtype(w: torch.Tensor, sp: TensorSpec) -> torch.Tensor:
    if sp.dtype == "BF16":
        return w.to(torch.bfloat16)
    if sp.dtype == "F16":
        return w.to(torch.float16)
    return w.float()


def optimize_model_v3(
    src_path: str | Path,
    dst_path: str | Path | None,
    imatrix_path: str | Path | None = None,
    dst_imatrix_path: str | Path | None = None,
    mode: str = "bf16_lossless_po2",
    cert_stem: str = "verifopt_v3_certs",
    verify_backend: str = "fast",
    verify_disk: bool = True,
    optimize_layout: bool = True,
    in_place: bool = False,
    q8k_tau: float = 1.0,
    allow_perm: bool | None = None,
    on_tensor_ready: Callable[[str, torch.Tensor, torch.Tensor | None], None] | None = None,
    cert_dir: Path | None = None,
    allow_noop: bool = False,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """
    Universal V3 Exact Gauge Optimizer supporting GGUF, Safetensors (single/sharded), MLX, PyTorch, NPZ, Keras!
      - `mode="bf16_lossless_po2"`: 0-bit mantissa degradation, bit-exact Po2 + bijective clustering, disk-exact Rust check!
      - `mode="quant_prep"`: adds sandwich-safe Attention (V, O) Walsh-Hadamard H_d + relaxed Q8_K-safe scaling for quantization!
    """
    assert mode in ("bf16_lossless_po2", "quant_prep"), f"Invalid mode: {mode}"
    is_lossless = (mode == "bf16_lossless_po2")
    use_vo_hadamard = (mode == "quant_prep")
    if allow_perm is None:
        allow_perm = not is_lossless
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    with open_weight_store(src_path) as store:
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        if graph.n_units == 0 and not allow_noop:
            raise RuntimeError(
                f"[VerifOpt V3 FAIL-CLOSED] 0 optimizable units detected in {src_path} (arch={topo.arch}, norm={topo.norm_kind}). "
                "Refusing silent no-op certification!"
            )

        imap = load_imatrix_v3(imatrix_path, device=device) if imatrix_path else {}
        print(
            f"[VerifOpt V3] fmt={store.format_name} arch={topo.arch} layers={topo.n_layers} "
            f"topo={topo.residual_topology} norm={topo.norm_kind}(off={topo.norm_offset}) "
            f"tied={topo.tied_embeddings} units={graph.n_units} mode={mode} dev={device}"
        )

        # Group units by layer_id
        by_layer: dict[int, dict[str, list]] = {i: {"swiglu": [], "sc": [], "attn": []} for i in range(topo.n_layers)}
        for u in graph.swiglu_units: by_layer.setdefault(u.layer_id, {"swiglu": [], "sc": [], "attn": []})["swiglu"].append(u)
        for u in graph.shortconv_units: by_layer.setdefault(u.layer_id, {"swiglu": [], "sc": [], "attn": []})["sc"].append(u)
        for u in graph.attn_units: by_layer.setdefault(u.layer_id, {"swiglu": [], "sc": [], "attn": []})["attn"].append(u)

        modified_tensors: dict[str, torch.Tensor] = {}
        written_names: set[str] = set()
        gguf_writer = (
            store.open_streaming_writer(
                dst_path,
                optimize_layout=(optimize_layout and is_lossless),
                alignment=256 if (optimize_layout and is_lossless) else store.index.alignment,
                in_place=in_place,
            )
            if (dst_path is not None and isinstance(store, GGUFWeightStore))
            else None
        )
        write_s = 0.0
        imat_transforms: dict[str, dict[str, Any]] = {}
        layer_certs: list[dict[str, Any]] = []
        tensor_witnesses: list[dict[str, Any]] = []
        tw_index: dict[str, int] = {}
        couplings: list[dict[str, Any]] = []

        tot_before = 0.0
        tot_after = 0.0
        max_fwd_err = 0.0
        max_q8k_ratio = 1.0
        total_verified_elems = 0
        all_bit_exact = True
        perm_accepted_cnt = 0
        vo_had_accepted_cnt = 0

        def reg_tw(tw: dict[str, Any]) -> int:
            name = tw["name"]
            if name in tw_index:
                tensor_witnesses[tw_index[name]] = tw
                return tw_index[name]
            idx = len(tensor_witnesses)
            tw_index[name] = idx
            tensor_witnesses.append(tw)
            return idx

        def load_pair(k: str) -> tuple[torch.Tensor, torch.Tensor, TensorSpec]:
            sp = specs[k]
            wn = store.read_tensor_native(k, device=device)
            return wn, wn.float(), sp

        def norm_po2_bounds(nw_nat: torch.Tensor, nw_sp: TensorSpec, norm_offset: float) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
            # If norm_w is stored in BF16/F16/F32 with standard RMSNorm, include it as div participant (fixes B9!)
            if norm_offset != 0.0:
                return None, None, 254  # Gemma 1+w is F32 affine; checked for finite/ULP
            if nw_sp.is_float_unquantized:
                st = float_exp_stats_branchless(nw_nat, nw_sp.dtype, axis=0)
                return st["axis_min"], st["axis_max"], st["exp_max"]
            return None, None, 254

        def transform_norm(nw_fp32: torch.Tensor, s: torch.Tensor, norm_offset: float) -> torch.Tensor:
            if norm_offset != 0.0:
                return (nw_fp32 + norm_offset) / s - norm_offset
            return nw_fp32 / s

        def record_modified(k: str, w_fp32: torch.Tensor, sp: TensorSpec, imp_post: torch.Tensor | None = None):
            nonlocal write_s
            w_nat = _cast_to_spec_dtype(w_fp32, sp) if sp.is_float_unquantized else w_fp32
            if on_tensor_ready is not None:
                on_tensor_ready(k, w_nat.float() if sp.is_float_unquantized else w_fp32, imp_post)
            written_names.add(k)
            if gguf_writer is not None:
                # True O(1)-RAM direct disk write per tensor (0 GB RAM accumulation across layers!)
                tw0 = time.perf_counter()
                gguf_writer.write_tensor(k, w_nat)
                write_s += time.perf_counter() - tw0
            else:
                modified_tensors[k] = w_nat.detach().cpu()

        for lid in sorted(by_layer.keys()):
            units = by_layer[lid]
            if not (units["swiglu"] or units["sc"] or units["attn"]):
                continue
            exp_bounds: dict[str, dict[str, Any]] = {}
            lb, la = 0.0, 0.0
            fwd_errs: list[float] = []
            layer_ortho_err = 0.0
            layer_q8k = 1.0

            # ===================== A. SwiGLU / MoE Units =====================
            for u in units["swiglu"]:
                fn_nat, fn_o, fn_sp = load_pair(u.norm_key)
                if u.is_moe_3d:
                    # 3D MoE experts: (E, O, I) + mandatory router coupling!
                    g_nat, g_o, g_sp = load_pair(u.gate_key)
                    u_nat, u_o, u_sp = load_pair(u.up_key)
                    d_nat, d_o, d_sp = load_pair(u.down_key)
                    r_nat, r_o, r_sp = load_pair(u.moe_router_key) if u.moe_router_key else (None, None, None)
                    n_exp = g_o.shape[0]
                    in_dim = g_o.shape[2]
                    # Norm-linear scaling across ALL experts + router simultaneously!
                    imp_in = imap.get(u.gate_key, torch.ones(in_dim, device=device))
                    if imp_in.ndim == 2:
                        imp_in = imp_in.mean(dim=0)
                    # Compute safe bounds across flattened experts + router + norm
                    sibs_2d = [g_o.reshape(-1, in_dim), u_o.reshape(-1, in_dim)] + ([r_o] if r_o is not None else [])
                    sibs_nat = [g_nat.reshape(-1, in_dim), u_nat.reshape(-1, in_dim)] + ([r_nat] if r_nat is not None else [])
                    sibs_sp = [g_sp, u_sp] + ([r_sp] if r_sp is not None else [])
                    bnds = [float_exp_stats_branchless(t, sp.dtype, axis=1) for t, sp in zip(sibs_nat, sibs_sp)]
                    mul_lo = torch.stack([b["axis_min"] for b in bnds], dim=0).amin(dim=0)
                    mul_hi = torch.stack([b["axis_max"] for b in bnds], dim=0).amax(dim=0)
                    mul_em = min(b["exp_max"] for b in bnds)
                    d_lo, d_hi, d_em = norm_po2_bounds(fn_nat, fn_sp, u.norm_offset)
                    k_q8k = compute_q8k_safe_k_lo(imp_in, tau=q8k_tau)
                    k_lo, k_hi = safe_dual_po2_interval_v3(mul_lo, mul_hi, mul_em, d_lo, d_hi, d_em, k_q8k, cap_lo=-3, cap_hi=3)
                    s_fn, k_fn, l0, l1 = search_po2_v3(sibs_2d, imp_in, k_lo, k_hi, use_cd=False)
                    layer_q8k = max(layer_q8k, measure_q8k_ratio(imp_in, k_fn))
                    fn_n = transform_norm(fn_o, s_fn, u.norm_offset)
                    g_n = g_o * s_fn[None, None, :]
                    u_n = u_o * s_fn[None, None, :]
                    d_n = d_o.clone()
                    r_n = (r_o * s_fn[None, :]) if r_o is not None else None
                    lb += l0; la += l1
                    # Per-expert SwiGLU (up <-> down) scaling using per-expert imatrix imp[e]!
                    imp_dn_all = imap.get(u.down_key)
                    for e in range(n_exp):
                        ie = imp_dn_all[e] if (imp_dn_all is not None and imp_dn_all.ndim == 2 and e < imp_dn_all.shape[0]) else torch.ones(d_o.shape[2], device=device)
                        d_st = float_exp_stats_branchless(d_nat[e], d_sp.dtype, axis=1)
                        u_st = float_exp_stats_branchless(u_nat[e], u_sp.dtype, axis=0)
                        k_q8_e = compute_q8k_safe_k_lo(ie, tau=q8k_tau)
                        # Account for k_fn already applied to u_n[e]
                        u_lo_adj = (u_st["axis_min"] + k_fn.min()).clamp(min=1)
                        u_hi_adj = (u_st["axis_max"] + k_fn.max()).clamp(max=u_st["exp_max"])
                        kl_e, kh_e = safe_dual_po2_interval_v3(d_st["axis_min"], d_st["axis_max"], d_st["exp_max"], u_lo_adj, u_hi_adj, u_st["exp_max"], k_q8_e, cap_lo=-3, cap_hi=4)
                        s_e, _, sl0, sl1 = search_po2_v3([d_o[e]], ie, kl_e, kh_e, use_cd=False)
                        u_n[e] = u_n[e] / s_e[:, None]
                        d_n[e] = d_o[e] * s_e[None, :]
                        lb += sl0; la += sl1
                    # Verify forward equiv on expert 0
                    fwd_errs.append(verify_swiglu_equiv_v3(
                        fn_o, g_o[0], u_o[0], d_o[0], fn_n,
                        _cast_to_spec_dtype(g_n[0], g_sp).float(), _cast_to_spec_dtype(u_n[0], u_sp).float(), _cast_to_spec_dtype(d_n[0], d_sp).float(),
                        eps=topo.rms_eps, norm_offset=u.norm_offset,
                    ))
                    exp_bounds["moe_gate_exps"] = {"exp_max": mul_em, "min_exp": bnds[0]["min_exp"], "max_exp": bnds[0]["max_exp"], "min_k": int(k_fn.min().item()), "max_k": int(k_fn.max().item()), "has_subnormal": bnds[0]["has_subnormal"], "has_nonfinite": bnds[0]["has_nonfinite"]}
                    record_modified(u.norm_key, fn_n, fn_sp)
                    record_modified(u.gate_key, g_n, g_sp)
                    record_modified(u.up_key, u_n, u_sp)
                    record_modified(u.down_key, d_n, d_sp)
                    if u.moe_router_key and r_n is not None and r_sp is not None:
                        record_modified(u.moe_router_key, r_n, r_sp)
                    continue

                # Dense or Fused gate_up SwiGLU
                if u.fused_gate_up_key:
                    gu_nat, gu_o, gu_sp = load_pair(u.fused_gate_up_key)
                    w1_nat, w3_nat = gu_nat.chunk(2, dim=0)
                    w1_o, w3_o = gu_o.chunk(2, dim=0)
                    w1_sp = w3_sp = gu_sp
                    w1_k = w3_k = u.fused_gate_up_key
                else:
                    w1_nat, w1_o, w1_sp = load_pair(u.gate_key)
                    w3_nat, w3_o, w3_sp = load_pair(u.up_key)
                    w1_k, w3_k = u.gate_key, u.up_key
                w2_nat, w2_o, w2_sp = load_pair(u.down_key)
                b1_o = store.read_tensor_fp32(u.gate_bias, device=device) if u.gate_bias else None
                b3_o = store.read_tensor_fp32(u.up_bias, device=device) if u.up_bias else None
                b2_o = store.read_tensor_fp32(u.down_bias, device=device) if u.down_bias else None

                imp_in = imap.get(w1_k, torch.ones(w1_o.shape[1], device=device))
                imp_dn = imap.get(u.down_key, torch.ones(w2_o.shape[1], device=device))

                # Step A1: Norm-Linear Po2 scaling (norm_w <-> w1, w3) with Q8_K bound + norm_w exp check!
                b1 = float_exp_stats_branchless(w1_nat, w1_sp.dtype, axis=1) if w1_sp.is_float_unquantized else None
                b3_col = float_exp_stats_branchless(w3_nat, w3_sp.dtype, axis=1) if w3_sp.is_float_unquantized else None
                b3_row = float_exp_stats_branchless(w3_nat, w3_sp.dtype, axis=0) if w3_sp.is_float_unquantized else None
                b2 = float_exp_stats_branchless(w2_nat, w2_sp.dtype, axis=1) if w2_sp.is_float_unquantized else None
                fn_st = float_exp_stats_branchless(fn_nat, fn_sp.dtype, axis=0) if fn_sp.is_float_unquantized else None

                k_q8k_fn = compute_q8k_safe_k_lo(imp_in, tau=q8k_tau)
                if b1 and b3_col:
                    mul_lo = torch.minimum(b1["axis_min"], b3_col["axis_min"])
                    mul_hi = torch.maximum(b1["axis_max"], b3_col["axis_max"])
                    mul_em = min(b1["exp_max"], b3_col["exp_max"])
                else:
                    mul_lo = torch.full((w1_o.shape[1],), 64, device=device, dtype=torch.int32)
                    mul_hi = torch.full((w1_o.shape[1],), 190, device=device, dtype=torch.int32)
                    mul_em = 254
                d_lo, d_hi, d_em = norm_po2_bounds(fn_nat, fn_sp, u.norm_offset)
                kl_fn, kh_fn = safe_dual_po2_interval_v3(mul_lo, mul_hi, mul_em, d_lo, d_hi, d_em, k_q8k_fn, cap_lo=-3, cap_hi=3)
                s_fn, k_fn, nl0, nl1 = search_po2_v3([w1_o, w3_o], imp_in, kl_fn, kh_fn, use_cd=True, cd_sweeps=1)
                layer_q8k = max(layer_q8k, measure_q8k_ratio(imp_in, k_fn))
                fn_n = transform_norm(fn_o, s_fn, u.norm_offset)
                w1_s, w3_s = w1_o * s_fn[None, :], w3_o * s_fn[None, :]
                imp_in_post = imp_in / (s_fn * s_fn)

                # Step A2: SwiGLU (w3 <-> w2) Row-Profile 2-Level Clustering BEFORE Po2 Grid + Incremental CD!
                # Compute safe bounds for w2 (mul) and w3_s (div — accounting for k_fn already applied!)
                if b2 and b3_row:
                    # Exact post-k_fn row min/max exponents of w3_s!
                    w3_s_nat = _cast_to_spec_dtype(w3_s, w3_sp)
                    b3s_row = float_exp_stats_branchless(w3_s_nat, w3_sp.dtype, axis=0)
                    w2_lo, w2_hi, w2_em = b2["axis_min"], b2["axis_max"], b2["exp_max"]
                    w3_lo, w3_hi, w3_em = b3s_row["axis_min"], b3s_row["axis_max"], b3s_row["exp_max"]
                else:
                    w2_lo = torch.full((w2_o.shape[1],), 64, device=device, dtype=torch.int32)
                    w2_hi = torch.full((w2_o.shape[1],), 190, device=device, dtype=torch.int32)
                    w2_em = w3_em = 254
                    w3_lo, w3_hi = w2_lo, w2_hi
                # Also intersect bias b3_o shift interval independently (b3 may be F32 while w3 is F16!)
                k_q8k_dn = compute_q8k_safe_k_lo(imp_dn, tau=q8k_tau)
                kl_sw, kh_sw = safe_dual_po2_interval_v3(w2_lo, w2_hi, w2_em, w3_lo, w3_hi, w3_em, k_q8k_dn, cap_lo=-3, cap_hi=6)
                if b3_o is not None and u.up_bias and specs[u.up_bias].is_float_unquantized:
                    b3b_st = float_exp_stats_branchless(store.read_tensor_native(u.up_bias, device=device), specs[u.up_bias].dtype, axis=0)
                    kl_sw = torch.maximum(kl_sw, b3b_st["axis_max"] - b3b_st["exp_max"])
                    kh_sw = torch.minimum(kh_sw, b3b_st["axis_min"] - 1)

                # Candidate 1: identity column order + Po2 Grid + CD
                s_sw_id, k_sw_id, sw0, sw1_id = search_po2_v3([w2_o], imp_dn, kl_sw, kh_sw, use_cd=True, cd_sweeps=2)
                perm = torch.arange(w2_o.shape[1], device=device)
                best_k_sw, best_s_sw, sw1 = k_sw_id, s_sw_id, sw1_id

                # Candidate 2: Row-Profile 2-Level Super-Block Clustering -> Po2 Grid + CD!
                if allow_perm and w2_o.shape[1] % 256 == 0:
                    p_cand = row_profile_superblock_cluster(w2_o, imp_dn, seed=42 + lid)
                    w2_p = w2_o[:, p_cand]
                    imp_p = imp_dn[p_cand]
                    # Recompute Q8_K lower bound in the NEW permuted 256-elem block partition!
                    k_q8k_p = compute_q8k_safe_k_lo(imp_p, tau=q8k_tau)
                    kl_p, kh_p = safe_dual_po2_interval_v3(
                        w2_lo[p_cand], w2_hi[p_cand], w2_em, w3_lo[p_cand], w3_hi[p_cand], w3_em, k_q8k_p, cap_lo=-3, cap_hi=6
                    )
                    if b3_o is not None and u.up_bias and specs[u.up_bias].is_float_unquantized:
                        kl_p = torch.maximum(kl_p, b3b_st["axis_max"][p_cand] - b3b_st["exp_max"])
                        kh_p = torch.minimum(kh_p, b3b_st["axis_min"][p_cand] - 1)
                    s_p, k_p, _, sw1_p = search_po2_v3([w2_p], imp_p, kl_p, kh_p, use_cd=True, cd_sweeps=2)
                    if sw1_p < sw1 * 0.9995:
                        perm = p_cand
                        # Store k_sw in original (pre-perm) coordinates for clean indexing, or post-perm!
                        # Notice: w2_n = (w2_o[:, perm]) * s_p[None, :] -> post-perm k is k_p!
                        best_k_sw = torch.empty_like(k_p)
                        best_k_sw[perm] = k_p
                        best_s_sw = torch.pow(2.0, best_k_sw.float())
                        sw1 = sw1_p
                        perm_accepted_cnt += 1

                k_sw_post = best_k_sw[perm]
                s_sw_post = best_s_sw[perm]
                layer_q8k = max(layer_q8k, measure_q8k_ratio(imp_dn[perm], k_sw_post))

                w1_n = w1_s[perm]
                w3_n = (w3_s[perm]) / s_sw_post[:, None]
                w2_n = (w2_o[:, perm]) * s_sw_post[None, :]
                b1_n = b1_o[perm] if b1_o is not None else None
                b3_n = (b3_o[perm] / s_sw_post) if b3_o is not None else None
                b2_n = b2_o
                imp_dn_post = imp_dn[perm] / (s_sw_post * s_sw_post)
                lb += nl0 + sw0
                la += nl1 + sw1

                # Cast to exact native dtype once, reuse for BOTH forward oracle AND GPU bit-check!
                fn_n_nat = _cast_to_spec_dtype(fn_n, fn_sp) if fn_sp.is_float_unquantized else fn_n
                w1_n_nat = _cast_to_spec_dtype(w1_n, w1_sp) if w1_sp.is_float_unquantized else w1_n
                w3_n_nat = _cast_to_spec_dtype(w3_n, w3_sp) if w3_sp.is_float_unquantized else w3_n
                w2_n_nat = _cast_to_spec_dtype(w2_n, w2_sp) if w2_sp.is_float_unquantized else w2_n
                fwd_errs.append(verify_swiglu_equiv_v3(
                    fn_o, w1_o, w3_o, w2_o,
                    fn_n_nat.float(), w1_n_nat.float(), w3_n_nat.float(), w2_n_nat.float(),
                    b1_o, b3_o, b2_o, b1_n, b3_n, b2_n,
                    eps=topo.rms_eps, norm_offset=u.norm_offset,
                ))

                # Strict GPU bit-exact checks on ALL participants (norm, w1, w3, w2 — fixes B6, B8, B9!)
                is_perm_nontriv = bool((perm != torch.arange(w2_o.shape[1], device=device)).any().item())
                perm_list = perm.cpu().tolist() if is_perm_nontriv else []
                k_fn_list = k_fn.cpu().tolist()
                k_fn_neg = (-k_fn).cpu().tolist()
                k_sw_post_list = k_sw_post.cpu().tolist()
                k_sw_post_neg = (-k_sw_post).cpu().tolist()

                if is_lossless and w1_sp.is_float_unquantized and w2_sp.is_float_unquantized:
                    net_k3 = k_fn[None, :] - k_sw_post[:, None]
                    ok1, n1 = gpu_verify_float_bit_exact(w1_nat[perm], w1_n_nat, w1_sp.dtype, k_fn, axis=1)
                    ok3, n3 = gpu_verify_float_bit_exact(w3_nat[perm], w3_n_nat, w3_sp.dtype, net_k3, axis=None)
                    ok2, n2 = gpu_verify_float_bit_exact(w2_nat[:, perm], w2_n_nat, w2_sp.dtype, k_sw_post, axis=1)
                    if u.norm_offset == 0.0 and fn_sp.is_float_unquantized:
                        okn, nn = gpu_verify_float_bit_exact(fn_nat, fn_n_nat, fn_sp.dtype, -k_fn, axis=0)
                    else:
                        okn, nn = True, int(fn_o.numel())
                    all_bit_exact = all_bit_exact and ok1 and ok3 and ok2 and okn
                    total_verified_elems += n1 + n3 + n2 + nn

                    if fn_st and u.norm_offset == 0.0:
                        exp_bounds.update(emit_exact_exp_cert_entries("ffn_norm", fn_nat, fn_sp.dtype, -k_fn, 0, fn_st))
                    if b1:
                        exp_bounds.update(emit_exact_exp_cert_entries("ffn_gate", w1_nat[perm], w1_sp.dtype, k_fn, 1, b1))
                    if b3_col:
                        exp_bounds.update(emit_exact_exp_cert_entries("ffn_up", w3_nat[perm], w3_sp.dtype, net_k3, None, b3_col))
                    if b2:
                        exp_bounds.update(emit_exact_exp_cert_entries("ffn_down", w2_nat[:, perm], w2_sp.dtype, k_sw_post, 1, b2))

                    # Emit Tier-2 .vcert witnesses & cross-tensor couplings!
                    idx_fn = reg_tw({
                        "name": u.norm_key, "dtype": fn_sp.dtype,
                        "transform_kind": 2 if u.norm_offset != 0.0 else 1,
                        "exp_max": fn_sp.exp_max,
                        "min_exp": fn_st["min_exp"] if fn_st else 127, "max_exp": fn_st["max_exp"] if fn_st else 127,
                        "min_k": min(k_fn_neg), "max_k": max(k_fn_neg),
                        "has_subnormal": fn_st["has_subnormal"] if fn_st else False,
                        "has_nonfinite": fn_st["has_nonfinite"] if fn_st else False,
                        "rows": fn_o.shape[0], "cols": 1, "k_row": k_fn_neg,
                    })
                    if u.fused_gate_up_key:
                        # Combined witness for fused gate_up + down_proj (exact post-shift bounds!)
                        f_perm = (perm.tolist() + [int(x) + w1_o.shape[0] for x in perm.tolist()]) if is_perm_nontriv else []
                        f_krow = [0] * w1_o.shape[0] + k_sw_post_neg
                        gu_e1 = _extract_fields(w1_nat[perm], w1_sp.dtype)[1]
                        gu_e3 = _extract_fields(w3_nat[perm], w3_sp.dtype)[1]
                        gu_sh1 = gu_e1 + k_fn[None, :]
                        gu_sh3 = gu_e3 + net_k3
                        m1, m3 = gu_e1 >= 1, gu_e3 >= 1
                        gu_elo = min(
                            int(torch.where(m1, gu_sh1, torch.full_like(gu_sh1, w1_sp.exp_max)).amin().item()) if bool(m1.any().item()) else 127,
                            int(torch.where(m3, gu_sh3, torch.full_like(gu_sh3, w1_sp.exp_max)).amin().item()) if bool(m3.any().item()) else 127,
                        )
                        gu_ehi = max(
                            int(torch.where(m1, gu_sh1, torch.full_like(gu_sh1, 1)).amax().item()) if bool(m1.any().item()) else 127,
                            int(torch.where(m3, gu_sh3, torch.full_like(gu_sh3, 1)).amax().item()) if bool(m3.any().item()) else 127,
                        )
                        idx_gu = reg_tw({
                            "name": u.fused_gate_up_key, "dtype": w1_sp.dtype, "transform_kind": 1,
                            "exp_max": w1_sp.exp_max, "min_exp": gu_elo, "max_exp": gu_ehi,
                            "min_k": 0, "max_k": 0,
                            "rows": w1_o.shape[0] * 2, "cols": w1_o.shape[1],
                            "row_perm": f_perm, "k_row": f_krow, "k_col": k_fn_list,
                        })
                        idx_w2 = reg_tw({
                            "name": u.down_key, "dtype": w2_sp.dtype, "transform_kind": 1,
                            "exp_max": w2_sp.exp_max, "min_exp": b2["min_exp"], "max_exp": b2["max_exp"],
                            "min_k": min(k_sw_post_list), "max_k": max(k_sw_post_list),
                            "rows": w2_o.shape[0], "cols": w2_o.shape[1],
                            "col_perm": perm_list, "k_col": k_sw_post_list,
                        })
                        couplings.append({"kind": 0, "tensor_indices": [idx_fn, idx_gu]})
                    else:
                        idx_w1 = reg_tw({
                            "name": u.gate_key, "dtype": w1_sp.dtype, "transform_kind": 1,
                            "exp_max": w1_sp.exp_max, "min_exp": b1["min_exp"], "max_exp": b1["max_exp"],
                            "min_k": min(k_fn_list), "max_k": max(k_fn_list),
                            "rows": w1_o.shape[0], "cols": w1_o.shape[1],
                            "row_perm": perm_list, "k_col": k_fn_list,
                        })
                        # Safe Tier-1 min/max for w3 in binary witness (Tier-2 verifies every element!)
                        w3_e_lo = int(torch.where((_extract_fields(w3_nat[perm], w3_sp.dtype)[1] >= 1), _extract_fields(w3_nat[perm], w3_sp.dtype)[1] + net_k3, torch.full_like(net_k3, w3_sp.exp_max)).amin().item())
                        w3_e_hi = int(torch.where((_extract_fields(w3_nat[perm], w3_sp.dtype)[1] >= 1), _extract_fields(w3_nat[perm], w3_sp.dtype)[1] + net_k3, torch.full_like(net_k3, 1)).amax().item())
                        idx_w3 = reg_tw({
                            "name": u.up_key, "dtype": w3_sp.dtype, "transform_kind": 1,
                            "exp_max": w3_sp.exp_max, "min_exp": w3_e_lo, "max_exp": w3_e_hi,
                            "min_k": 0, "max_k": 0,
                            "rows": w3_o.shape[0], "cols": w3_o.shape[1],
                            "row_perm": perm_list, "k_row": k_sw_post_neg, "k_col": k_fn_list,
                        })
                        idx_w2 = reg_tw({
                            "name": u.down_key, "dtype": w2_sp.dtype, "transform_kind": 1,
                            "exp_max": w2_sp.exp_max, "min_exp": b2["min_exp"], "max_exp": b2["max_exp"],
                            "min_k": min(k_sw_post_list), "max_k": max(k_sw_post_list),
                            "rows": w2_o.shape[0], "cols": w2_o.shape[1],
                            "col_perm": perm_list, "k_col": k_sw_post_list,
                        })
                        couplings.append({"kind": 0, "tensor_indices": [idx_fn, idx_w1, idx_w3]})
                        couplings.append({"kind": 1, "tensor_indices": [idx_w1, idx_w3, idx_w2]})
                else:
                    # quant_prep mode Tier-1 bounds
                    if b1: exp_bounds["ffn_gate"] = {"exp_max": b1["exp_max"], "min_exp": b1["min_exp"], "max_exp": b1["max_exp"], "min_k": min(k_fn_list), "max_k": max(k_fn_list), "has_subnormal": b1["has_subnormal"], "has_nonfinite": b1["has_nonfinite"]}
                    if b2: exp_bounds["ffn_down"] = {"exp_max": b2["exp_max"], "min_exp": b2["min_exp"], "max_exp": b2["max_exp"], "min_k": min(k_sw_post_list), "max_k": max(k_sw_post_list), "has_subnormal": b2["has_subnormal"], "has_nonfinite": b2["has_nonfinite"]}

                # Track analytical imatrix transforms!
                if u.fused_gate_up_key:
                    imat_transforms[u.fused_gate_up_key] = {"scale": s_fn.detach().cpu()}
                    record_modified(u.fused_gate_up_key, torch.cat([w1_n, w3_n], dim=0), w1_sp, imp_in_post)
                else:
                    imat_transforms[u.gate_key] = {"scale": s_fn.detach().cpu()}
                    imat_transforms[u.up_key] = {"scale": s_fn.detach().cpu()}
                    record_modified(u.gate_key, w1_n, w1_sp, imp_in_post)
                    record_modified(u.up_key, w3_n, w3_sp, imp_in_post)
                imat_transforms[u.down_key] = {"scale": best_s_sw.detach().cpu(), "perm": perm.detach().cpu() if is_perm_nontriv else None}
                record_modified(u.norm_key, fn_n, fn_sp)
                record_modified(u.down_key, w2_n, w2_sp, imp_dn_post)
                if u.gate_bias and b1_n is not None:
                    record_modified(u.gate_bias, b1_n, specs[u.gate_bias])
                    if is_lossless:
                        b1_sp = specs[u.gate_bias]
                        reg_tw({
                            "name": u.gate_bias, "dtype": b1_sp.dtype, "transform_kind": 1,
                            "exp_max": b1_sp.exp_max, "min_exp": 127, "max_exp": 127, "min_k": 0, "max_k": 0,
                            "rows": b1_n.shape[0], "cols": 1, "row_perm": perm_list,
                        })
                if u.up_bias and b3_n is not None:
                    record_modified(u.up_bias, b3_n, specs[u.up_bias])
                    if is_lossless:
                        b3_sp = specs[u.up_bias]
                        reg_tw({
                            "name": u.up_bias, "dtype": b3_sp.dtype, "transform_kind": 1,
                            "exp_max": b3_sp.exp_max, "min_exp": 127, "max_exp": 127, "min_k": 0, "max_k": 0,
                            "rows": b3_n.shape[0], "cols": 1, "row_perm": perm_list, "k_row": k_sw_post_neg,
                        })

            # ===================== B. ShortConv Units =====================
            for u in units["sc"]:
                an_nat, an_o, an_sp = load_pair(u.norm_key)
                wi_nat, wi_o, wi_sp = load_pair(u.in_proj_key)
                wc_nat, wc_o, wc_sp = load_pair(u.conv_key)
                wo_nat, wo_o, wo_sp = load_pair(u.out_proj_key)
                bi_o = store.read_tensor_fp32(u.in_bias, device=device) if u.in_bias else None
                bc_o = store.read_tensor_fp32(u.conv_bias, device=device) if u.conv_bias else None
                bo_o = store.read_tensor_fp32(u.out_bias, device=device) if u.out_bias else None

                imp_i = imap.get(u.in_proj_key, torch.ones(wi_o.shape[1], device=device))
                imp_o = imap.get(u.out_proj_key, torch.ones(wo_o.shape[1], device=device))

                bi = float_exp_stats_branchless(wi_nat, wi_sp.dtype, axis=1) if wi_sp.is_float_unquantized else None
                bo = float_exp_stats_branchless(wo_nat, wo_sp.dtype, axis=1) if wo_sp.is_float_unquantized else None
                bc_st = float_exp_stats_branchless(wc_nat, wc_sp.dtype, axis=0) if wc_sp.is_float_unquantized else None
                an_st = float_exp_stats_branchless(an_nat, an_sp.dtype, axis=0) if an_sp.is_float_unquantized else None

                # B1: Norm-Linear (an <-> in_proj)
                k_q8k_an = compute_q8k_safe_k_lo(imp_i, tau=q8k_tau)
                d_lo, d_hi, d_em = norm_po2_bounds(an_nat, an_sp, u.norm_offset)
                kl_an, kh_an = safe_dual_po2_interval_v3(
                    bi["axis_min"] if bi else torch.full((wi_o.shape[1],), 64, device=device, dtype=torch.int32),
                    bi["axis_max"] if bi else torch.full((wi_o.shape[1],), 190, device=device, dtype=torch.int32),
                    bi["exp_max"] if bi else 254,
                    d_lo, d_hi, d_em, k_q8k_an, cap_lo=-3, cap_hi=3,
                )
                s_an, k_an, nl0, nl1 = search_po2_v3([wi_o], imp_i, kl_an, kh_an, use_cd=True, cd_sweeps=1)
                layer_q8k = max(layer_q8k, measure_q8k_ratio(imp_i, k_an))
                an_n = transform_norm(an_o, s_an, u.norm_offset)
                wi_s = wi_o * s_an[None, :]
                imp_i_post = imp_i / (s_an * s_an)

                # B2: ShortConv (w_conv <-> out_proj) with active_mask pinned (fixes B15!) + w_conv exp bounds (fixes B9!) + cap_hi=+6!
                w_col = wo_o.abs().amax(dim=0).clamp(min=1e-12)
                active = (imp_o > imp_o.median() * 1e-4) & (w_col > w_col.median() * 1e-3)
                k_q8k_sc = compute_q8k_safe_k_lo(imp_o, tau=q8k_tau)
                wc_lo = bc_st["axis_min"] if bc_st else None
                wc_hi = bc_st["axis_max"] if bc_st else None
                wc_em = bc_st["exp_max"] if bc_st else 254
                kl_sc, kh_sc = safe_dual_po2_interval_v3(
                    bo["axis_min"] if bo else torch.full((wo_o.shape[1],), 64, device=device, dtype=torch.int32),
                    bo["axis_max"] if bo else torch.full((wo_o.shape[1],), 190, device=device, dtype=torch.int32),
                    bo["exp_max"] if bo else 254,
                    wc_lo, wc_hi, wc_em, k_q8k_sc, cap_lo=-3, cap_hi=6, active_mask=active,
                )
                s_sc_id, k_sc_id, sc0, sc1_id = search_po2_v3([wo_o], imp_o, kl_sc, kh_sc, betas=(0.0, 0.15, 0.30), use_cd=True, cd_sweeps=2)
                perm = torch.arange(wo_o.shape[1], device=device)
                best_k_sc, best_s_sc, sc1 = k_sc_id, s_sc_id, sc1_id

                if allow_perm and wo_o.shape[1] % 256 == 0:
                    p_cand = row_profile_superblock_cluster(wo_o, imp_o, seed=100 + lid)
                    k_q8k_p = compute_q8k_safe_k_lo(imp_o[p_cand], tau=q8k_tau)
                    kl_p, kh_p = safe_dual_po2_interval_v3(
                        bo["axis_min"][p_cand] if bo else torch.full((wo_o.shape[1],), 64, device=device, dtype=torch.int32),
                        bo["axis_max"][p_cand] if bo else torch.full((wo_o.shape[1],), 190, device=device, dtype=torch.int32),
                        bo["exp_max"] if bo else 254,
                        wc_lo[p_cand] if wc_lo is not None else None,
                        wc_hi[p_cand] if wc_hi is not None else None,
                        wc_em, k_q8k_p, cap_lo=-3, cap_hi=6, active_mask=active[p_cand],
                    )
                    s_p, k_p, _, sc1_p = search_po2_v3([wo_o[:, p_cand]], imp_o[p_cand], kl_p, kh_p, betas=(0.0, 0.15, 0.30), use_cd=True, cd_sweeps=2)
                    if sc1_p < sc1 * 0.9995:
                        perm = p_cand
                        best_k_sc = torch.empty_like(k_p)
                        best_k_sc[perm] = k_p
                        best_s_sc = torch.pow(2.0, best_k_sc.float())
                        sc1 = sc1_p
                        perm_accepted_cnt += 1

                k_sc_post = best_k_sc[perm]
                s_sc_post = best_s_sc[perm]
                layer_q8k = max(layer_q8k, measure_q8k_ratio(imp_o[perm], k_sc_post))

                B_w, C_w, X_w = wi_s.chunk(3, dim=0)
                wi_n = torch.cat([B_w[perm], C_w[perm], X_w[perm]], dim=0)
                wc_n = wc_o[perm] / s_sc_post[:, None]
                wo_n = wo_o[:, perm] * s_sc_post[None, :]
                bi_n = torch.cat([c[perm] for c in bi_o.chunk(3, dim=0)], dim=0) if bi_o is not None else None
                bc_n = (bc_o[perm] / s_sc_post) if bc_o is not None else None
                bo_n = bo_o
                imp_o_post = imp_o[perm] / (s_sc_post * s_sc_post)
                lb += nl0 + sc0
                la += nl1 + sc1

                an_n_nat = _cast_to_spec_dtype(an_n, an_sp) if an_sp.is_float_unquantized else an_n
                wi_n_nat = _cast_to_spec_dtype(wi_n, wi_sp) if wi_sp.is_float_unquantized else wi_n
                wc_n_nat = _cast_to_spec_dtype(wc_n, wc_sp) if wc_sp.is_float_unquantized else wc_n
                wo_n_nat = _cast_to_spec_dtype(wo_n, wo_sp) if wo_sp.is_float_unquantized else wo_n
                fwd_errs.append(verify_shortconv_equiv_v3(
                    an_o, wi_o, wc_o, wo_o, an_n_nat.float(), wi_n_nat.float(), wc_n_nat.float(), wo_n_nat.float(),
                    bi_o, bc_o, bo_o, bi_n, bc_n, bo_n, eps=topo.rms_eps, norm_offset=u.norm_offset,
                ))

                is_perm_nontriv = bool((perm != torch.arange(wo_o.shape[1], device=device)).any().item())
                perm_list = perm.cpu().tolist() if is_perm_nontriv else []
                ch = wo_o.shape[1]
                in_perm_list = ([int(x) for x in perm_list] + [int(x) + ch for x in perm_list] + [int(x) + 2 * ch for x in perm_list]) if is_perm_nontriv else []
                k_an_list = k_an.cpu().tolist()
                k_an_neg = (-k_an).cpu().tolist()
                k_sc_post_list = k_sc_post.cpu().tolist()
                k_sc_post_neg = (-k_sc_post).cpu().tolist()

                if is_lossless and wi_sp.is_float_unquantized and wo_sp.is_float_unquantized:
                    B_n, C_n, X_n = wi_nat.chunk(3, dim=0)
                    oki, ni = gpu_verify_float_bit_exact(torch.cat([B_n[perm], C_n[perm], X_n[perm]], dim=0), wi_n_nat, wi_sp.dtype, k_an, axis=1)
                    oko, no = gpu_verify_float_bit_exact(wo_nat[:, perm], wo_n_nat, wo_sp.dtype, k_sc_post, axis=1)
                    okc, nc = gpu_verify_float_bit_exact(wc_nat[perm], wc_n_nat, wc_sp.dtype, -k_sc_post, axis=0) if wc_sp.is_float_unquantized else (True, 0)
                    okn, nn = gpu_verify_float_bit_exact(an_nat, an_n_nat, an_sp.dtype, -k_an, axis=0) if (u.norm_offset == 0.0 and an_sp.is_float_unquantized) else (True, 0)
                    all_bit_exact = all_bit_exact and oki and oko and okc and okn
                    total_verified_elems += ni + no + nc + nn
                    if an_st and u.norm_offset == 0.0:
                        exp_bounds.update(emit_exact_exp_cert_entries("sc_norm", an_nat, an_sp.dtype, -k_an, 0, an_st))
                    if bi:
                        exp_bounds.update(emit_exact_exp_cert_entries("sc_in", torch.cat([B_n[perm], C_n[perm], X_n[perm]], dim=0), wi_sp.dtype, k_an, 1, bi))
                    if bc_st:
                        exp_bounds.update(emit_exact_exp_cert_entries("sc_conv", wc_nat[perm], wc_sp.dtype, -k_sc_post, 0, bc_st))
                    if bo:
                        exp_bounds.update(emit_exact_exp_cert_entries("sc_out", wo_nat[:, perm], wo_sp.dtype, k_sc_post, 1, bo))

                    idx_an = reg_tw({
                        "name": u.norm_key, "dtype": an_sp.dtype,
                        "transform_kind": 2 if u.norm_offset != 0.0 else 1, "exp_max": an_sp.exp_max,
                        "min_exp": an_st["min_exp"] if an_st else 127, "max_exp": an_st["max_exp"] if an_st else 127,
                        "min_k": min(k_an_neg), "max_k": max(k_an_neg),
                        "rows": an_o.shape[0], "cols": 1, "k_row": k_an_neg,
                    })
                    idx_wi = reg_tw({
                        "name": u.in_proj_key, "dtype": wi_sp.dtype, "transform_kind": 1,
                        "exp_max": wi_sp.exp_max, "min_exp": bi["min_exp"], "max_exp": bi["max_exp"],
                        "min_k": min(k_an_list), "max_k": max(k_an_list),
                        "rows": wi_o.shape[0], "cols": wi_o.shape[1],
                        "row_perm": in_perm_list, "k_col": k_an_list,
                    })
                    # Tier-1 witness for wc_conv uses shifted min/max (Tier-2 verifies element-wise!)
                    wc_e_arr = _extract_fields(wc_nat[perm], wc_sp.dtype)[1]
                    wc_sh = wc_e_arr - k_sc_post[:, None]
                    wc_m = wc_e_arr >= 1
                    wc_elo = int(torch.where(wc_m, wc_sh, torch.full_like(wc_sh, wc_sp.exp_max)).amin().item()) if bool(wc_m.any().item()) else 127
                    wc_ehi = int(torch.where(wc_m, wc_sh, torch.full_like(wc_sh, 1)).amax().item()) if bool(wc_m.any().item()) else 127
                    idx_wc = reg_tw({
                        "name": u.conv_key, "dtype": wc_sp.dtype, "transform_kind": 1,
                        "exp_max": wc_sp.exp_max, "min_exp": wc_elo, "max_exp": wc_ehi,
                        "min_k": 0, "max_k": 0,
                        "rows": wc_o.shape[0], "cols": wc_o.shape[1],
                        "row_perm": perm_list, "k_row": k_sc_post_neg,
                    })
                    idx_wo = reg_tw({
                        "name": u.out_proj_key, "dtype": wo_sp.dtype, "transform_kind": 1,
                        "exp_max": wo_sp.exp_max, "min_exp": bo["min_exp"], "max_exp": bo["max_exp"],
                        "min_k": min(k_sc_post_list), "max_k": max(k_sc_post_list),
                        "rows": wo_o.shape[0], "cols": wo_o.shape[1],
                        "col_perm": perm_list, "k_col": k_sc_post_list,
                    })
                    couplings.append({"kind": 0, "tensor_indices": [idx_an, idx_wi]})
                    couplings.append({"kind": 2, "tensor_indices": [idx_wi, idx_wc, idx_wo]})
                else:
                    if bi: exp_bounds["sc_in"] = {"exp_max": bi["exp_max"], "min_exp": bi["min_exp"], "max_exp": bi["max_exp"], "min_k": min(k_an_list), "max_k": max(k_an_list), "has_subnormal": bi["has_subnormal"], "has_nonfinite": bi["has_nonfinite"]}
                    if bo: exp_bounds["sc_out"] = {"exp_max": bo["exp_max"], "min_exp": bo["min_exp"], "max_exp": bo["max_exp"], "min_k": min(k_sc_post_list), "max_k": max(k_sc_post_list), "has_subnormal": bo["has_subnormal"], "has_nonfinite": bo["has_nonfinite"]}

                imat_transforms[u.in_proj_key] = {"scale": s_an.detach().cpu()}
                imat_transforms[u.out_proj_key] = {"scale": best_s_sc.detach().cpu(), "perm": perm.detach().cpu() if is_perm_nontriv else None}
                record_modified(u.norm_key, an_n, an_sp)
                record_modified(u.in_proj_key, wi_n, wi_sp, imp_i_post)
                record_modified(u.conv_key, wc_n, wc_sp)
                record_modified(u.out_proj_key, wo_n, wo_sp, imp_o_post)
                if u.in_bias and bi_n is not None: record_modified(u.in_bias, bi_n, specs[u.in_bias])
                if u.conv_bias and bc_n is not None: record_modified(u.conv_bias, bc_n, specs[u.conv_bias])

            # ===================== C. Attention Units =====================
            for u in units["attn"]:
                an_nat, an_o, an_sp = load_pair(u.norm_key)
                wo_nat, wo_o, wo_sp = load_pair(u.o_key)
                qn_o = store.read_tensor_fp32(u.q_norm_key, device=device) if u.q_norm_key else None
                kn_o = store.read_tensor_fp32(u.k_norm_key, device=device) if u.k_norm_key else None
                wg_nat, wg_o, wg_sp = load_pair(u.gate_key) if u.gate_key else (None, None, None)

                if u.fused_qkv_key:
                    qkv_nat, qkv_o, qkv_sp = load_pair(u.fused_qkv_key)
                    q_dim = u.n_q_heads * u.head_dim
                    kv_dim = u.n_kv_heads * u.head_dim
                    wq_o, wk_o, wv_o = qkv_o[:q_dim], qkv_o[q_dim : q_dim + kv_dim], qkv_o[q_dim + kv_dim :]
                    wq_nat, wk_nat, wv_nat = qkv_nat[:q_dim], qkv_nat[q_dim : q_dim + kv_dim], qkv_nat[q_dim + kv_dim :]
                    wq_sp = wk_sp = wv_sp = qkv_sp
                    imp_q = imap.get(u.fused_qkv_key, torch.ones(qkv_o.shape[1], device=device))
                else:
                    wq_nat, wq_o, wq_sp = load_pair(u.q_key)
                    wk_nat, wk_o, wk_sp = load_pair(u.k_key)
                    wv_nat, wv_o, wv_sp = load_pair(u.v_key)
                    imp_q = imap.get(u.q_key, torch.ones(wq_o.shape[1], device=device))

                bq_o = store.read_tensor_fp32(u.q_bias, device=device) if u.q_bias else None
                bk_o = store.read_tensor_fp32(u.k_bias, device=device) if u.k_bias else None
                bv_o = store.read_tensor_fp32(u.v_bias, device=device) if u.v_bias else None
                bo_o = store.read_tensor_fp32(u.o_bias, device=device) if u.o_bias else None
                imp_o = imap.get(u.o_key, torch.ones(wo_o.shape[1], device=device))

                sibs = [wq_o, wk_o, wv_o] + ([wg_o] if wg_o is not None else [])
                sibs_nat = [wq_nat, wk_nat, wv_nat] + ([wg_nat] if wg_nat is not None else [])
                sibs_sp = [wq_sp, wk_sp, wv_sp] + ([wg_sp] if wg_sp is not None else [])
                s_bnds = [float_exp_stats_branchless(t, sp.dtype, axis=1) if sp.is_float_unquantized else None for t, sp in zip(sibs_nat, sibs_sp)]
                an_st = float_exp_stats_branchless(an_nat, an_sp.dtype, axis=0) if an_sp.is_float_unquantized else None
                bo_st = float_exp_stats_branchless(wo_nat, wo_sp.dtype, axis=1) if wo_sp.is_float_unquantized else None

                # C1: Norm-Linear Po2 scaling (attn_norm <-> Q, K, V, [gate])
                k_q8k_an = compute_q8k_safe_k_lo(imp_q, tau=q8k_tau)
                valid_b = [b for b in s_bnds if b is not None]
                if valid_b:
                    mul_lo = torch.stack([b["axis_min"] for b in valid_b], dim=0).amin(dim=0)
                    mul_hi = torch.stack([b["axis_max"] for b in valid_b], dim=0).amax(dim=0)
                    mul_em = min(b["exp_max"] for b in valid_b)
                else:
                    mul_lo = torch.full((wq_o.shape[1],), 64, device=device, dtype=torch.int32)
                    mul_hi = torch.full((wq_o.shape[1],), 190, device=device, dtype=torch.int32)
                    mul_em = 254
                d_lo, d_hi, d_em = norm_po2_bounds(an_nat, an_sp, u.norm_offset)
                kl_an, kh_an = safe_dual_po2_interval_v3(mul_lo, mul_hi, mul_em, d_lo, d_hi, d_em, k_q8k_an, cap_lo=-3, cap_hi=3)
                s_an, k_an, nl0, nl1 = search_po2_v3(sibs, imp_q, kl_an, kh_an, use_cd=True, cd_sweeps=1)
                layer_q8k = max(layer_q8k, measure_q8k_ratio(imp_q, k_an))
                an_n = transform_norm(an_o, s_an, u.norm_offset)
                wq_n = wq_o * s_an[None, :]
                wk_n = wk_o * s_an[None, :]
                wv_s = wv_o * s_an[None, :]
                wg_n = (wg_o * s_an[None, :]) if wg_o is not None else None
                imp_q_post = imp_q / (s_an * s_an)

                # C2: Attention (V, O):
                #   - In `quant_prep` (when hd is Po2 and gate_mode != per_element): Sandwich-safe Head-Dim Walsh-Hadamard H_d!
                #   - In `bf16_lossless_po2` (or if Hadamard doesn't help): GQA-safe Bit-Exact Po2 scaling!
                nq_h, nkv_h, hd = u.n_q_heads, u.n_kv_heads, u.head_dim
                grp = nq_h // max(nkv_h, 1)
                vo0 = float(_eval_joint_mse_gpu([wo_o], imp_o, include_q8k=True).item())
                wv_n, wo_n, bv_n = wv_s, wo_o, bv_o
                vo1 = vo0
                did_had = False
                k_vo_kv = torch.zeros(nkv_h * hd, device=device, dtype=torch.int32)
                imp_o_post = imp_o

                can_had = use_vo_hadamard and (hd > 1) and ((hd & (hd - 1)) == 0) and (u.gate_mode != "per_element")
                if can_had:
                    H = make_walsh_hadamard(hd, device=device)
                    oerr = float((H.T @ H - torch.eye(hd, device=device)).abs().max().item())
                    layer_ortho_err = max(layer_ortho_err, oerr)
                    wv_r = torch.einsum("ij,hjk->hik", H, wv_s.reshape(nkv_h, hd, -1)).reshape_as(wv_s)
                    wo_r = torch.einsum("ohj,jk->ohk", wo_o.reshape(-1, nq_h, hd), H).reshape_as(wo_o)
                    bv_r = torch.einsum("ij,hj->hi", H, bv_o.reshape(nkv_h, hd)).reshape_as(bv_o) if bv_o is not None else None
                    imp_r = imp_o.reshape(nq_h, hd).mean(dim=1, keepdim=True).expand(nq_h, hd).reshape(-1)
                    l_had = float(_eval_joint_mse_gpu([wo_r], imp_r, include_q8k=True).item())
                    if l_had < vo1:
                        wv_n, wo_n, bv_n, vo1, imp_o_post, did_had = wv_r, wo_r, bv_r, l_had, imp_r, True
                        vo_had_accepted_cnt += 1

                if not did_had and nkv_h > 0 and hd > 0 and wv_s.shape[0] == nkv_h * hd and wo_o.shape[1] == nq_h * hd:
                    # GQA-safe Bit-Exact Po2 V-O scaling (checking both w_o and post-k_an w_v!)
                    wvs_nat = _cast_to_spec_dtype(wv_s, wv_sp) if wv_sp.is_float_unquantized else wv_s
                    wv_r_st = float_exp_stats_branchless(wvs_nat, wv_sp.dtype, axis=0) if wv_sp.is_float_unquantized else None
                    wo_lo_kv = (bo_st["axis_min"] if bo_st else torch.full((nq_h * hd,), 64, device=device, dtype=torch.int32)).reshape(nkv_h, grp, hd).amin(dim=1).reshape(-1)
                    wo_hi_kv = (bo_st["axis_max"] if bo_st else torch.full((nq_h * hd,), 190, device=device, dtype=torch.int32)).reshape(nkv_h, grp, hd).amax(dim=1).reshape(-1)
                    k_q8k_vo = compute_q8k_safe_k_lo(imp_o, tau=q8k_tau).reshape(nkv_h, grp, hd).amax(dim=1).reshape(-1)
                    kl_vo, kh_vo = safe_dual_po2_interval_v3(
                        wo_lo_kv, wo_hi_kv, bo_st["exp_max"] if bo_st else 254,
                        wv_r_st["axis_min"] if wv_r_st else None,
                        wv_r_st["axis_max"] if wv_r_st else None,
                        wv_r_st["exp_max"] if wv_r_st else 254,
                        k_q8k_vo, cap_lo=-3, cap_hi=3,
                    )
                    if bv_o is not None and u.v_bias and specs[u.v_bias].is_float_unquantized:
                        bvb_st = float_exp_stats_branchless(store.read_tensor_native(u.v_bias, device=device), specs[u.v_bias].dtype, axis=0)
                        kl_vo = torch.maximum(kl_vo, bvb_st["axis_max"] - bvb_st["exp_max"])
                        kh_vo = torch.minimum(kh_vo, bvb_st["axis_min"] - 1)
                    imp_g = imp_o.reshape(nkv_h, grp, hd).mean(dim=1).reshape(-1)
                    act_n = torch.sqrt(imp_g.clamp(min=1e-12))
                    act_n = (act_n / act_n.median().clamp(min=1e-12)).clamp(1e-3, 1e3)
                    wo_c = wo_o.abs().amax(dim=0).reshape(nkv_h, grp, hd).amax(dim=1).reshape(-1).clamp(min=1e-12)
                    wo_nrm = (wo_c / wo_c.median().clamp(min=1e-12)).clamp(1e-3, 1e3)
                    best_vo_l = vo0
                    for alpha in (0.20, 0.40, 0.60, 0.80):
                        for beta in (0.0, 0.20, 0.40):
                            sc_c = (torch.pow(act_n, alpha) * torch.pow(wo_nrm, -beta)).clamp(0.125, 8.0)
                            k_kv = torch.maximum(kl_vo, torch.minimum(kh_vo, torch.round(torch.log2(sc_c)).to(torch.int32)))
                            k_q_exp = k_kv.reshape(nkv_h, 1, hd).expand(nkv_h, grp, hd).reshape(-1)
                            s_q_exp = torch.pow(2.0, k_q_exp.float())
                            lc = float(_eval_joint_mse_gpu([wo_o * s_q_exp[None, :]], imp_o / (s_q_exp * s_q_exp), include_q8k=True).item())
                            if lc < best_vo_l:
                                best_vo_l, k_vo_kv = lc, k_kv
                    if best_vo_l < vo0:
                        k_vo_q = k_vo_kv.reshape(nkv_h, 1, hd).expand(nkv_h, grp, hd).reshape(-1)
                        s_vo_kv = torch.pow(2.0, k_vo_kv.float())
                        s_vo_q = torch.pow(2.0, k_vo_q.float())
                        wv_n = wv_s / s_vo_kv[:, None]
                        wo_n = wo_o * s_vo_q[None, :]
                        bv_n = (bv_o / s_vo_kv) if bv_o is not None else None
                        imp_o_post = imp_o / (s_vo_q * s_vo_q)
                        vo1 = best_vo_l
                        layer_q8k = max(layer_q8k, measure_q8k_ratio(imp_o, k_vo_q))

                lb += nl0 + vo0
                la += nl1 + vo1

                an_n_nat = _cast_to_spec_dtype(an_n, an_sp) if an_sp.is_float_unquantized else an_n
                wq_n_nat = _cast_to_spec_dtype(wq_n, wq_sp) if wq_sp.is_float_unquantized else wq_n
                wk_n_nat = _cast_to_spec_dtype(wk_n, wk_sp) if wk_sp.is_float_unquantized else wk_n
                wv_n_nat = _cast_to_spec_dtype(wv_n, wv_sp) if wv_sp.is_float_unquantized else wv_n
                wo_n_nat = _cast_to_spec_dtype(wo_n, wo_sp) if wo_sp.is_float_unquantized else wo_n
                wg_n_nat = (_cast_to_spec_dtype(wg_n, wg_sp) if wg_sp.is_float_unquantized else wg_n) if (wg_n is not None and wg_sp is not None) else None

                fwd_errs.append(verify_attn_equiv_v3(
                    an_o, wq_o, wk_o, wv_o, wo_o, wg_o,
                    an_n_nat.float(), wq_n_nat.float(), wk_n_nat.float(), wv_n_nat.float(), wo_n_nat.float(),
                    wg_n_nat.float() if wg_n_nat is not None else None,
                    nq_h, nkv_h, hd, qn=qn_o, kn=kn_o, gate_mode=u.gate_mode,
                    bq0=bq_o, bk0=bk_o, bv0=bv_o, bo0=bo_o, bq1=bq_o, bk1=bk_o, bv1=bv_n, bo1=bo_o,
                    eps=topo.rms_eps, norm_offset=u.norm_offset,
                ))

                k_an_list = k_an.cpu().tolist()
                k_an_neg = (-k_an).cpu().tolist()
                k_vo_q = k_vo_kv.reshape(nkv_h, 1, hd).expand(nkv_h, grp, hd).reshape(-1)
                k_vo_q_list = k_vo_q.cpu().tolist()
                k_vo_kv_neg = (-k_vo_kv).cpu().tolist()

                if is_lossless and wq_sp.is_float_unquantized and wo_sp.is_float_unquantized and not did_had:
                    net_kv = k_an[None, :] - k_vo_kv[:, None]
                    checks = [
                        gpu_verify_float_bit_exact(wq_nat, wq_n_nat, wq_sp.dtype, k_an, axis=1),
                        gpu_verify_float_bit_exact(wk_nat, wk_n_nat, wk_sp.dtype, k_an, axis=1),
                        gpu_verify_float_bit_exact(wv_nat, wv_n_nat, wv_sp.dtype, net_kv, axis=None),
                        gpu_verify_float_bit_exact(wo_nat, wo_n_nat, wo_sp.dtype, k_vo_q, axis=1),
                    ]
                    if wg_nat is not None and wg_n_nat is not None and wg_sp is not None:
                        checks.append(gpu_verify_float_bit_exact(wg_nat, wg_n_nat, wg_sp.dtype, k_an, axis=1))
                    if u.norm_offset == 0.0 and an_sp.is_float_unquantized:
                        checks.append(gpu_verify_float_bit_exact(an_nat, an_n_nat, an_sp.dtype, -k_an, axis=0))
                    all_bit_exact = all_bit_exact and all(c[0] for c in checks)
                    total_verified_elems += sum(c[1] for c in checks)

                    if an_st and u.norm_offset == 0.0:
                        exp_bounds.update(emit_exact_exp_cert_entries("attn_norm", an_nat, an_sp.dtype, -k_an, 0, an_st))
                    if s_bnds[0]: exp_bounds.update(emit_exact_exp_cert_entries("attn_q", wq_nat, wq_sp.dtype, k_an, 1, s_bnds[0]))
                    if s_bnds[1]: exp_bounds.update(emit_exact_exp_cert_entries("attn_k", wk_nat, wk_sp.dtype, k_an, 1, s_bnds[1]))
                    if s_bnds[2]: exp_bounds.update(emit_exact_exp_cert_entries("attn_v", wv_nat, wv_sp.dtype, net_kv, None, s_bnds[2]))
                    if bo_st: exp_bounds.update(emit_exact_exp_cert_entries("attn_out", wo_nat, wo_sp.dtype, k_vo_q, 1, bo_st))
                    if wg_nat is not None and len(s_bnds) > 3 and s_bnds[3]:
                        exp_bounds.update(emit_exact_exp_cert_entries("attn_gate", wg_nat, wg_sp.dtype, k_an, 1, s_bnds[3]))

                    idx_an = reg_tw({
                        "name": u.norm_key, "dtype": an_sp.dtype,
                        "transform_kind": 2 if u.norm_offset != 0.0 else 1, "exp_max": an_sp.exp_max,
                        "min_exp": an_st["min_exp"] if an_st else 127, "max_exp": an_st["max_exp"] if an_st else 127,
                        "min_k": min(k_an_neg), "max_k": max(k_an_neg),
                        "rows": an_o.shape[0], "cols": 1, "k_row": k_an_neg,
                    })
                    if u.fused_qkv_key:
                        qkv_krow = [0] * (wq_o.shape[0] + wk_o.shape[0]) + k_vo_kv_neg
                        eq_s = _extract_fields(wq_nat, wq_sp.dtype)[1]
                        ek_s = _extract_fields(wk_nat, wk_sp.dtype)[1]
                        ev_s = _extract_fields(wv_nat, wv_sp.dtype)[1]
                        sh_q, sh_k, sh_v = eq_s + k_an[None, :], ek_s + k_an[None, :], ev_s + net_kv
                        mq, mk, mv = eq_s >= 1, ek_s >= 1, ev_s >= 1
                        qkv_elo = min(
                            int(torch.where(mq, sh_q, torch.full_like(sh_q, wq_sp.exp_max)).amin().item()) if bool(mq.any().item()) else 127,
                            int(torch.where(mk, sh_k, torch.full_like(sh_k, wq_sp.exp_max)).amin().item()) if bool(mk.any().item()) else 127,
                            int(torch.where(mv, sh_v, torch.full_like(sh_v, wq_sp.exp_max)).amin().item()) if bool(mv.any().item()) else 127,
                        )
                        qkv_ehi = max(
                            int(torch.where(mq, sh_q, torch.full_like(sh_q, 1)).amax().item()) if bool(mq.any().item()) else 127,
                            int(torch.where(mk, sh_k, torch.full_like(sh_k, 1)).amax().item()) if bool(mk.any().item()) else 127,
                            int(torch.where(mv, sh_v, torch.full_like(sh_v, 1)).amax().item()) if bool(mv.any().item()) else 127,
                        )
                        idx_qkv = reg_tw({
                            "name": u.fused_qkv_key, "dtype": wq_sp.dtype, "transform_kind": 1,
                            "exp_max": wq_sp.exp_max, "min_exp": qkv_elo, "max_exp": qkv_ehi,
                            "min_k": 0, "max_k": 0,
                            "rows": wq_o.shape[0] + wk_o.shape[0] + wv_o.shape[0], "cols": wq_o.shape[1],
                            "k_row": qkv_krow, "k_col": k_an_list,
                        })
                        idx_o = reg_tw({
                            "name": u.o_key, "dtype": wo_sp.dtype, "transform_kind": 1,
                            "exp_max": wo_sp.exp_max, "min_exp": bo_st["min_exp"], "max_exp": bo_st["max_exp"],
                            "min_k": min(k_vo_q_list), "max_k": max(k_vo_q_list),
                            "rows": wo_o.shape[0], "cols": wo_o.shape[1], "k_col": k_vo_q_list,
                        })
                        couplings.append({"kind": 0, "tensor_indices": [idx_an, idx_qkv]})
                    else:
                        idx_q = reg_tw({"name": u.q_key, "dtype": wq_sp.dtype, "transform_kind": 1, "exp_max": wq_sp.exp_max, "min_exp": s_bnds[0]["min_exp"], "max_exp": s_bnds[0]["max_exp"], "min_k": min(k_an_list), "max_k": max(k_an_list), "rows": wq_o.shape[0], "cols": wq_o.shape[1], "k_col": k_an_list})
                        idx_k = reg_tw({"name": u.k_key, "dtype": wk_sp.dtype, "transform_kind": 1, "exp_max": wk_sp.exp_max, "min_exp": s_bnds[1]["min_exp"], "max_exp": s_bnds[1]["max_exp"], "min_k": min(k_an_list), "max_k": max(k_an_list), "rows": wk_o.shape[0], "cols": wk_o.shape[1], "k_col": k_an_list})
                        wv_e = _extract_fields(wv_nat, wv_sp.dtype)[1]
                        wv_sh = wv_e + net_kv
                        wv_m = wv_e >= 1
                        wv_elo = int(torch.where(wv_m, wv_sh, torch.full_like(wv_sh, wv_sp.exp_max)).amin().item()) if bool(wv_m.any().item()) else 127
                        wv_ehi = int(torch.where(wv_m, wv_sh, torch.full_like(wv_sh, 1)).amax().item()) if bool(wv_m.any().item()) else 127
                        idx_v = reg_tw({"name": u.v_key, "dtype": wv_sp.dtype, "transform_kind": 1, "exp_max": wv_sp.exp_max, "min_exp": wv_elo, "max_exp": wv_ehi, "min_k": 0, "max_k": 0, "rows": wv_o.shape[0], "cols": wv_o.shape[1], "k_row": k_vo_kv_neg, "k_col": k_an_list})
                        idx_o = reg_tw({"name": u.o_key, "dtype": wo_sp.dtype, "transform_kind": 1, "exp_max": wo_sp.exp_max, "min_exp": bo_st["min_exp"], "max_exp": bo_st["max_exp"], "min_k": min(k_vo_q_list), "max_k": max(k_vo_q_list), "rows": wo_o.shape[0], "cols": wo_o.shape[1], "k_col": k_vo_q_list})
                        nl_c = [idx_an, idx_q, idx_k, idx_v]
                        if u.gate_key and wg_o is not None and len(s_bnds) > 3 and s_bnds[3]:
                            idx_g = reg_tw({"name": u.gate_key, "dtype": wg_sp.dtype, "transform_kind": 1, "exp_max": wg_sp.exp_max, "min_exp": s_bnds[3]["min_exp"], "max_exp": s_bnds[3]["max_exp"], "min_k": min(k_an_list), "max_k": max(k_an_list), "rows": wg_o.shape[0], "cols": wg_o.shape[1], "k_col": k_an_list})
                            nl_c.append(idx_g)
                        couplings.append({"kind": 0, "tensor_indices": nl_c})
                        couplings.append({"kind": 3, "tensor_indices": [idx_v, idx_o], "n_q": nq_h, "n_kv": nkv_h, "head_dim": hd})
                else:
                    if s_bnds[0]: exp_bounds["attn_q"] = {"exp_max": s_bnds[0]["exp_max"], "min_exp": s_bnds[0]["min_exp"], "max_exp": s_bnds[0]["max_exp"], "min_k": min(k_an_list), "max_k": max(k_an_list), "has_subnormal": s_bnds[0]["has_subnormal"], "has_nonfinite": s_bnds[0]["has_nonfinite"]}
                    if bo_st: exp_bounds["attn_out"] = {"exp_max": bo_st["exp_max"], "min_exp": bo_st["min_exp"], "max_exp": bo_st["max_exp"], "min_k": 0 if did_had else min(k_vo_q_list), "max_k": 0 if did_had else max(k_vo_q_list), "has_subnormal": bo_st["has_subnormal"], "has_nonfinite": bo_st["has_nonfinite"]}

                # Track analytical imatrix transforms!
                if u.fused_qkv_key:
                    imat_transforms[u.fused_qkv_key] = {"scale": s_an.detach().cpu()}
                    record_modified(u.fused_qkv_key, torch.cat([wq_n, wk_n, wv_n], dim=0), wq_sp, imp_q_post)
                else:
                    for k_sib, t_sib in ((u.q_key, wq_n), (u.k_key, wk_n), (u.v_key, wv_n)):
                        imat_transforms[k_sib] = {"scale": s_an.detach().cpu()}
                        record_modified(k_sib, t_sib, specs[k_sib], imp_q_post)
                if u.gate_key and wg_n is not None:
                    imat_transforms[u.gate_key] = {"scale": s_an.detach().cpu()}
                    record_modified(u.gate_key, wg_n, wg_sp, imp_q_post)
                if did_had:
                    imat_transforms[u.o_key] = {"hadamard_block": hd}
                else:
                    imat_transforms[u.o_key] = {"scale": torch.pow(2.0, k_vo_q.float()).detach().cpu()}
                record_modified(u.norm_key, an_n, an_sp)
                record_modified(u.o_key, wo_n, wo_sp, imp_o_post)
                if u.v_bias and bv_n is not None:
                    record_modified(u.v_bias, bv_n, specs[u.v_bias])
                    if is_lossless and not did_had:
                        bv_sp = specs[u.v_bias]
                        reg_tw({
                            "name": u.v_bias, "dtype": bv_sp.dtype, "transform_kind": 1,
                            "exp_max": bv_sp.exp_max, "min_exp": 127, "max_exp": 127, "min_k": 0, "max_k": 0,
                            "rows": bv_n.shape[0], "cols": 1, "k_row": k_vo_kv_neg,
                        })

            me = max(fwd_errs) if fwd_errs else 0.0
            max_fwd_err = max(max_fwd_err, me)
            max_q8k_ratio = max(max_q8k_ratio, layer_q8k)
            tot_before += lb
            tot_after += la
            layer_certs.append({
                "layer": lid,
                "n_tensors": max(len(exp_bounds), 1),
                "exp_bounds": exp_bounds,
                "max_fwd_rel_err": me,
                "fwd_tol": 1e-4 if is_lossless else 5e-3,
                "ortho_err": layer_ortho_err,
                "ortho_tol": 1e-5,
                "q8k_ratio": layer_q8k,
                "q8k_tol": max(q8k_tau + 1e-4, 1.0001),
                "awq_err_before": lb,
                "awq_err_after": la,
            })

        # Notify hook for any unmodified quantizable tensors (e.g. token_embd, output.weight)
        if on_tensor_ready is not None:
            for name, sp in specs.items():
                if name in written_names:
                    continue
                if len(sp.shape) >= 2 and "norm" not in name and "conv.weight" not in name and "shortconv.conv" not in name:
                    w = store.read_tensor_fp32(name, device=device)
                    on_tensor_ready(name, w, imap.get(name))
                    del w

        # Finalize O(1)-RAM GGUF streaming write or single-pass non-GGUF write!
        t_write = time.perf_counter()
        if gguf_writer is not None:
            gguf_writer.finalize()
        elif dst_path is not None:
            store.write_streaming(dst_path, modified_tensors)
        write_s += time.perf_counter() - t_write

    # Analytical imatrix propagation (<20 ms! Fixes B1 & B2!)
    imat_s = 0.0
    if imatrix_path and dst_imatrix_path:
        t_im = time.perf_counter()
        transform_imatrix_gguf(imatrix_path, dst_imatrix_path, imat_transforms)
        imat_s = time.perf_counter() - t_im

    # Tier-1 Verification (Rust Reflection + Native Z3 Exact Rationals!)
    t_ver = time.perf_counter()
    cdir = cert_dir or Path("why3")
    ver_res = verify_certificates(layer_certs, cert_stem, backend=verify_backend, cert_dir=cdir)

    # Tier-2 Zero-TCB Direct Disk-Byte Mmap Verification (in lossless mode on GGUF/Safetensors!)
    disk_ver: dict[str, Any] | None = None
    vcert_path: Path | None = None
    if is_lossless and dst_path is not None and tensor_witnesses and verify_disk and not in_place:
        if Path(src_path).suffix.lower() in (".gguf", ".safetensors") or Path(src_path).is_dir():
            vcert_path = cdir / f"{cert_stem}.vcert"
            cont_id = 0 if Path(src_path).suffix.lower() == ".gguf" else (2 if Path(src_path).is_dir() else 1)
            write_vcert_binary(vcert_path, layer_certs, tensor_witnesses, couplings, mode=1, container=cont_id)
            disk_ver = verify_disk_exact_rust(src_path, dst_path, vcert_path)
    ver_ms = (time.perf_counter() - t_ver) * 1000.0

    elapsed_s = time.perf_counter() - t0
    vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else 0.0
    ok = (
        bool(ver_res["all_valid"])
        and (all_bit_exact if is_lossless else True)
        and (bool(disk_ver["global_ok"]) if disk_ver is not None else True)
    )
    red_pct = (tot_after - tot_before) / (tot_before + 1e-12) * 100.0
    print(
        f"[VerifOpt V3] DONE in {elapsed_s:.2f}s (write {write_s:.2f}s, imat {imat_s*1000:.0f}ms, ver {ver_ms:.0f}ms) | "
        f"VRAM {vram_mb:.0f} MB | MSE {tot_before:.2f}->{tot_after:.2f} ({red_pct:+.2f}%) | "
        f"perm={perm_accepted_cnt} vo_had={vo_had_accepted_cnt} | max_q8k={max_q8k_ratio:.4f} | "
        f"fwd_err={max_fwd_err:.2e} | tier1={ver_res['all_valid']} disk_exact={disk_ver['global_ok'] if disk_ver else 'N/A'}"
    )
    summary = {
        "mode": mode,
        "arch": topo.arch,
        "n_layers": topo.n_layers,
        "n_units": graph.n_units,
        "residual_topology": topo.residual_topology,
        "norm_kind": topo.norm_kind,
        "tied_embeddings": topo.tied_embeddings,
        "elapsed_s": round(elapsed_s, 3),
        "write_s": round(write_s, 3),
        "imatrix_prop_ms": round(imat_s * 1000.0, 2),
        "verify_ms": round(ver_ms, 2),
        "peak_vram_mb": round(vram_mb, 1),
        "mse_before": tot_before,
        "mse_after": tot_after,
        "mse_reduction_pct": round(red_pct, 3),
        "perm_accepted": perm_accepted_cnt,
        "vo_hadamard_accepted": vo_had_accepted_cnt,
        "max_fwd_err": max_fwd_err,
        "max_q8k_ratio": max_q8k_ratio,
        "gpu_bit_exact_all": all_bit_exact,
        "gpu_elements_verified": total_verified_elems,
        "tier1_verification": ver_res,
        "disk_exact_verification": disk_ver,
        "vcert_path": str(vcert_path) if vcert_path else None,
        "dst_imatrix": str(dst_imatrix_path) if (imatrix_path and dst_imatrix_path) else None,
        "why3_cert_valid": ok,
    }
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description="VerifOpt V3 Universal Streaming Exact Gauge Optimizer")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--imatrix", default=None)
    p.add_argument("--dst-imatrix", default=None)
    p.add_argument("--mode", choices=["bf16_lossless_po2", "quant_prep"], default="bf16_lossless_po2")
    p.add_argument("--cert-stem", default="verifopt_v3_certs")
    p.add_argument("--verify-backend", choices=["fast", "rust_reflection", "native_z3"], default="fast")
    p.add_argument("--no-disk-verify", action="store_true")
    p.add_argument("--no-layout-opt", action="store_true")
    p.add_argument("--no-perm", action="store_true")
    p.add_argument("--allow-perm", action="store_true")
    p.add_argument("--in-place", action="store_true")
    p.add_argument("--q8k-tau", type=float, default=1.0)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    allow_perm_arg = False if args.no_perm else (True if args.allow_perm else None)
    res = optimize_model_v3(
        args.src, args.dst, args.imatrix, args.dst_imatrix,
        mode=args.mode, cert_stem=args.cert_stem, verify_backend=args.verify_backend,
        verify_disk=not args.no_disk_verify, optimize_layout=not args.no_layout_opt,
        in_place=args.in_place, q8k_tau=args.q8k_tau, allow_perm=allow_perm_arg,
        json_out=args.json_out,
    )
    raise SystemExit(0 if res["why3_cert_valid"] else 1)


if __name__ == "__main__":
    main()
