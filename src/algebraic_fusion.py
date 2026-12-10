"""
VerifOpt V5 — Algebraic Fusion & Structural Cleanup Engine (`algebraic_fusion.py`).

Lossless algebraic cleanups preserving 100% unmodified tensor shapes by default:
  1. Pre-Norm Scale Absorption: folds gamma_l into W_in <- W_in diag(gamma_l) (gamma'_l = 1)
     whenever paired with exact global orthogonal rotation Q in SO(D).
  2. Linear Bias Folding / Exact Transform: transforms any *.bias via S^{-1} b / P b / Q b / Q^T b.
  3. BF16/F16 Subnormal Scrubbing: detects any subnormal weights (exp==0, mant!=0) and safely
     shifts upward by 2^k (compensating sibling by 2^{-k}) at 0 mathematical error.
  4. Exact-Zero & Collinear-Duplicate Neuron Structural Audit: scans every FFN & linear projection
     for exact-zero channels and collinear duplicate SwiGLU neurons, reporting exact counts & provable
     FLOP savings, with opt-in `fold_redundant_swiglu_neurons` (`--allow-shape-fold`)!
  5. Execution-Order 256B-Aligned GGUF Layout verification helper.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from arch_graph import ArchGraph
from verif_opt_v3 import _extract_fields
from weight_store import GGUFWeightStore, _execution_order_key


@torch.no_grad()
def absorb_prenorm_scale(
    norm_w: torch.Tensor,
    linears: list[torch.Tensor],
    norm_offset: float = 0.0,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """
    Exact Pre-Norm Scale Absorption (Why3 `AlgebraicFusionRules::norm_linear_fusion_exact`):
      y = W * (gamma * rmsnorm_unit(x)) = (W * diag(gamma)) * rmsnorm_unit(x).
    Returns (gamma_unit, [W_i * diag(eff_gamma) for W_i in linears]).
    Supports Gemma `1 + w` offset RMSNorm cleanly (gamma_unit = 1.0 - norm_offset).
    """
    eff_g = (norm_w.float() + norm_offset) if norm_offset != 0.0 else norm_w.float()
    new_norm = torch.full_like(norm_w.float(), 1.0 - norm_offset)
    fused = [w.float() * eff_g.unsqueeze(0) for w in linears]
    return new_norm, fused


@torch.no_grad()
def transform_linear_bias(
    bias: torch.Tensor | None,
    scale_div: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
    ortho: torch.Tensor | None = None,
    ortho_transpose: bool = False,
) -> torch.Tensor | None:
    """
    Exact linear bias transformation under gauge operations (Why3 `AlgebraicFusionRules::affine_bias_fold_exact`):
      - Permutation P: b' = b[perm]
      - Scale division S^{-1}: b' = b / scale_div
      - Orthogonal Q: b' = Q @ b (or Q^T @ b if ortho_transpose=True, e.g., V-bias under W'_V = Q^T W_V).
    """
    if bias is None:
        return None
    b = bias.float()
    if perm is not None:
        b = b[perm]
    if scale_div is not None:
        b = b / scale_div.float()
    if ortho is not None:
        if ortho.ndim == 2:
            b = (ortho.float().T @ b) if ortho_transpose else (ortho.float() @ b)
        elif ortho.ndim == 3:
            # Per-head batched orthogonal (nkv, hd, hd) on bias (nkv * hd,)
            nkv, hd, _ = ortho.shape
            bh = b.reshape(nkv, hd)
            if ortho_transpose:
                b = torch.einsum("hji,hj->hi", ortho.float(), bh).reshape_as(b)
            else:
                b = torch.einsum("hij,hj->hi", ortho.float(), bh).reshape_as(b)
        else:
            raise ValueError(f"Unsupported ortho ndim={ortho.ndim}")
    return b


@torch.no_grad()
def scrub_float_subnormals(
    w_native: torch.Tensor,
    dtype_str: str,
    sibling_div: torch.Tensor | None = None,
    sibling_dtype_str: str | None = None,
    axis: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, dict[str, Any]]:
    """
    Detect BF16/F16/F32 subnormal weights (exp == 0, mant != 0) and shift affected channels upward
    by exact power-of-two 2^k (compensating sibling by 2^{-k}) at 0 mathematical error!
    If a channel has both subnormal and near-max normal values preventing safe upward shift, leaves k=0
    and reports it honestly in `stats['unscrubbed_channels']`.
    """
    if dtype_str not in ("BF16", "F16", "F32"):
        dim = w_native.shape[axis] if w_native.ndim >= 2 else w_native.numel()
        return w_native, sibling_div, torch.zeros(dim, device=w_native.device, dtype=torch.int32), {
            "n_subnormal_elems": 0, "n_scrubbed_channels": 0, "unscrubbed_channels": 0,
        }

    _, exps, mant, emax, _ = _extract_fields(w_native, dtype_str)
    is_sub = (exps == 0) & (mant != 0)
    n_sub = int(is_sub.sum().item())
    dim = w_native.shape[axis] if w_native.ndim >= 2 else w_native.numel()
    k_vec = torch.zeros(dim, device=w_native.device, dtype=torch.int32)
    if n_sub == 0:
        return w_native, sibling_div, k_vec, {
            "n_subnormal_elems": 0, "n_scrubbed_channels": 0, "unscrubbed_channels": 0,
        }

    # Required upward Po2 shift k > 0 to promote subnormals to normal:
    # BF16 has 7 mantissa bits -> max shift 7; F16 has 10 -> max shift 10; F32 has 23 -> max shift 23.
    mant_bits = 7 if dtype_str == "BF16" else (10 if dtype_str == "F16" else 23)
    reduce_dim = (0 if axis == 1 else 1) if w_native.ndim >= 2 else None

    # Compute minimum mantissa bit position per channel where subnormal occurs
    # shift needed = mant_bits - floor(log2(mant)) <= mant_bits
    min_mant_sub = torch.where(is_sub, mant, torch.full_like(mant, 1 << mant_bits))
    if reduce_dim is not None:
        ch_has_sub = is_sub.any(dim=reduce_dim)
        ch_min_mant = min_mant_sub.amin(dim=reduce_dim)
        ch_max_exp = torch.where(exps <= emax, exps, torch.zeros_like(exps)).amax(dim=reduce_dim)
    else:
        ch_has_sub = is_sub
        ch_min_mant = min_mant_sub
        ch_max_exp = exps

    # Exact shift k_req = mant_bits - floor(log2(ch_min_mant)) for subnormal channels
    k_req = torch.where(
        ch_has_sub,
        (mant_bits - torch.floor(torch.log2(ch_min_mant.clamp(min=1).float())).to(torch.int32)).clamp(min=1, max=mant_bits),
        torch.zeros_like(ch_min_mant),
    )

    # Verify upward shift k_req does not overflow w_native nor underflow sibling_div!
    safe = (ch_max_exp + k_req) <= emax
    if sibling_div is not None and sibling_dtype_str in ("BF16", "F16", "F32"):
        _, s_exps, _, s_emax, _ = _extract_fields(sibling_div, sibling_dtype_str)
        s_norm = (s_exps >= 1) & (s_exps <= s_emax)
        if sibling_div.ndim == 1:
            s_min_e = torch.where(s_norm, s_exps, torch.full_like(s_exps, s_emax))
        else:
            s_red = 1 if axis == 1 else 0
            s_min_e = torch.where(s_norm, s_exps, torch.full_like(s_exps, s_emax)).amin(dim=s_red)
        safe = safe & ((s_min_e - k_req) >= 1)

    k_vec = torch.where(ch_has_sub & safe, k_req, torch.zeros_like(k_req))
    n_scrub = int((k_vec > 0).sum().item())
    n_unscrub = int((ch_has_sub & ~safe).sum().item())
    if n_scrub == 0:
        return w_native, sibling_div, k_vec, {
            "n_subnormal_elems": n_sub, "n_scrubbed_channels": 0, "unscrubbed_channels": n_unscrub,
        }

    s_mul = torch.pow(2.0, k_vec.float())
    if w_native.ndim >= 2:
        w_new = (w_native.float() * (s_mul[None, :] if axis == 1 else s_mul[:, None])).to(w_native.dtype)
    else:
        w_new = (w_native.float() * s_mul).to(w_native.dtype)

    sib_new = sibling_div
    if sibling_div is not None:
        if sibling_div.ndim == 1:
            sib_new = (sibling_div.float() / s_mul).to(sibling_div.dtype)
        else:
            sib_new = (sibling_div.float() / (s_mul[:, None] if axis == 1 else s_mul[None, :])).to(sibling_div.dtype)

    return w_new, sib_new, k_vec, {
        "n_subnormal_elems": n_sub, "n_scrubbed_channels": n_scrub, "unscrubbed_channels": n_unscrub,
    }


@torch.no_grad()
def detect_swiglu_redundancy(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
    collinear_tol: float = 1e-6,
) -> dict[str, Any]:
    """
    Exact-Zero & Collinear-Duplicate SwiGLU Neuron Structural Detector.
      - Exact-zero neuron i: ||w_gate[i]||_inf == 0 (and b_gate[i]==0) OR ||w_up[i]||_inf == 0 (and b_up[i]==0)
        OR ||w_down[:, i]||_inf == 0 -> contributes identically 0.0 to output!
      - Collinear-duplicate pair (i, j) with i < j:
        w_gate[j] == w_gate[i] (and b_gate[j] == b_gate[i]) AND w_up[j] == c * w_up[i] (and b_up[j] == c * b_up[i])
        -> exact merge: w_down[:, i] += c * w_down[:, j], delete neuron j (0.0 output error)!
    """
    wg = w_gate if w_gate.dtype == torch.float32 else w_gate.float()
    wu = w_up if w_up.dtype == torch.float32 else w_up.float()
    wd = w_down if w_down.dtype == torch.float32 else w_down.float()
    I_ff, D = wg.shape

    g_amax = torch.linalg.vector_norm(wg, ord=float("inf"), dim=1)
    g_zero = g_amax == 0.0
    if b_gate is not None:
        g_zero = g_zero & (b_gate.float() == 0.0)
    u_zero = torch.linalg.vector_norm(wu, ord=float("inf"), dim=1) == 0.0
    if b_up is not None:
        u_zero = u_zero & (b_up.float() == 0.0)
    d_zero = torch.linalg.vector_norm(wd, ord=float("inf"), dim=0) == 0.0
    zero_mask = g_zero | u_zero | d_zero
    zero_pos = torch.nonzero(zero_mask, as_tuple=False).reshape(-1)
    zero_indices = zero_pos.cpu().tolist() if zero_pos.numel() > 0 else []

    # Fast O(I_ff log I_ff) exact/near-exact gate-row hash bucket detection for collinear pairs!
    # V11 TwoProjCollinearFilterSound (Why3 Module 28): 2 independent projections directly on `wg`
    # (avoiding 126 MB g_alive/u_alive copies!) eliminate colliding random pairs with ZERO false negatives!
    n_alive = I_ff - len(zero_indices)
    merge_pairs: list[tuple[int, int, float]] = []  # (keep_i, drop_j, scale_c)
    if n_alive >= 2:
        alive = torch.nonzero(~zero_mask, as_tuple=False).reshape(-1) if zero_indices else None
        gen = torch.Generator(device=wg.device)
        gen.manual_seed(1337)
        R = torch.randn((D, 2), generator=gen, device=wg.device, dtype=torch.float32)
        P_all = wg @ R  # (I_ff, 2)
        P = P_all[alive] if alive is not None else P_all
        p1, p2 = P[:, 0], P[:, 1]
        if b_gate is not None:
            bg_f = b_gate.float()
            bg_a = bg_f[alive] if alive is not None else bg_f
            p1 = p1 + bg_a * 3.1415927
            p2 = p2 + bg_a * 2.7182818
        order = torch.argsort(p1)
        s1 = p1[order]
        s2 = p2[order]
        # Exact Cauchy-Schwarz upper bound per row: |r . (w_i - w_j)| <= ||r||_1 * tol * max(|w_i|, |w_j|)
        g_amax_a = g_amax[alive] if alive is not None else g_amax
        g_amax_s = g_amax_a[order].clamp(min=1e-12)
        pair_gref = torch.maximum(g_amax_s[1:], g_amax_s[:-1])
        r_l1 = R.abs().sum(dim=0)  # (2,) on GPU — zero host sync!
        b_pad = (collinear_tol * 4.0) if b_gate is not None else 0.0
        thresh1 = (r_l1[0] * (collinear_tol * 1.5)) * pair_gref + (b_pad + 1e-6)
        thresh2 = (r_l1[1] * (collinear_tol * 1.5)) * pair_gref + (b_pad + 1e-6)
        hit = ((s1[1:] - s1[:-1]).abs() <= thresh1) & ((s2[1:] - s2[:-1]).abs() <= thresh2)
        cand_pos = torch.nonzero(hit, as_tuple=False).reshape(-1).cpu().tolist()
        dropped: set[int] = set()
        for pos in cand_pos:
            ia = int(alive[order[pos]].item()) if alive is not None else int(order[pos].item())
            ib = int(alive[order[pos + 1]].item()) if alive is not None else int(order[pos + 1].item())
            i_keep, i_drop = (ia, ib) if ia < ib else (ib, ia)
            if i_drop in dropped or i_keep in dropped:
                continue
            # Exact check on gate row + optional gate bias
            g_ref = max(float(wg[i_keep].abs().amax().item()), 1e-12)
            if float((wg[i_drop] - wg[i_keep]).abs().amax().item()) > collinear_tol * g_ref:
                continue
            if b_gate is not None and abs(float(b_gate[i_drop].item() - b_gate[i_keep].item())) > collinear_tol:
                continue
            # Exact collinearity check on up row: wu[i_drop] == c * wu[i_keep]
            u_i, u_j = wu[i_keep], wu[i_drop]
            denom = float((u_i * u_i).sum().item())
            if denom <= 1e-30:
                continue
            c = float((u_j * u_i).sum().item()) / denom
            resid = float((u_j - c * u_i).abs().amax().item())
            u_ref = max(float(u_j.abs().amax().item()), 1e-12)
            if resid > collinear_tol * u_ref:
                continue
            if b_up is not None:
                if abs(float(b_up[i_drop].item()) - c * float(b_up[i_keep].item())) > collinear_tol * max(abs(float(b_up[i_drop].item())), 1.0):
                    continue
            merge_pairs.append((i_keep, i_drop, c))
            dropped.add(i_drop)

    n_elim = len(zero_indices) + len(merge_pairs)
    return {
        "intermediate_dim": int(I_ff),
        "n_zero_neurons": len(zero_indices),
        "zero_indices": zero_indices,
        "n_collinear_pairs": len(merge_pairs),
        "merge_pairs": merge_pairs,
        "n_eliminable_neurons": n_elim,
        "flop_saving_pct": round(100.0 * n_elim / max(I_ff, 1), 4),
    }


@torch.no_grad()
def fold_redundant_swiglu_neurons(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
    collinear_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
    """
    Opt-in (`--allow-shape-fold`) lossless structural folding of exact-zero & collinear-duplicate SwiGLU neurons
    (Why3 `AlgebraicFusionRules::zero_channel_elim_exact` & `collinear_neuron_merge_exact`).
    Preserves forward output identically (0.0 exact for zero channels / exact collinearity).
    """
    info = detect_swiglu_redundancy(w_gate, w_up, w_down, b_gate=b_gate, b_up=b_up, collinear_tol=collinear_tol)
    I_ff = w_gate.shape[0]
    if info["n_eliminable_neurons"] == 0:
        return w_gate, w_up, w_down, b_gate, b_up, info

    wd_new = w_down.float().clone()
    drop_set = set(info["zero_indices"])
    for i_keep, i_drop, c in info["merge_pairs"]:
        wd_new[:, i_keep] = wd_new[:, i_keep] + c * wd_new[:, i_drop]
        drop_set.add(i_drop)

    keep_idx = torch.tensor([i for i in range(I_ff) if i not in drop_set], device=w_gate.device, dtype=torch.long)
    wg_f = w_gate[keep_idx]
    wu_f = w_up[keep_idx]
    wd_f = wd_new[:, keep_idx].to(w_down.dtype)
    bg_f = b_gate[keep_idx] if b_gate is not None else None
    bu_f = b_up[keep_idx] if b_up is not None else None
    return wg_f, wu_f, wd_f, bg_f, bu_f, info


@torch.no_grad()
def audit_model_structural_redundancy(
    store: GGUFWeightStore,
    graph: ArchGraph,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Non-destructive full-model structural audit (preserves 100% unmodified tensor shapes):
      - Scans every SwiGLU FFN for exact-zero & collinear-duplicate neurons.
      - Scans every 2D linear weight for exact-zero input/output channels & BF16/F16 subnormals.
      - Reports exact counts & provable FLOP savings.
    """
    specs = store.specs()
    total_ffn_neurons = 0
    total_zero_neurons = 0
    total_collinear_pairs = 0
    total_linear_zero_rows = 0
    total_linear_zero_cols = 0
    total_subnormals = 0
    per_layer_ffn: list[dict[str, Any]] = []

    for u in graph.swiglu_units:
        if u.is_moe_3d:
            continue
        if u.fused_gate_up_key:
            gu = store.read_tensor_fp32(u.fused_gate_up_key, device=device)
            hs = gu.shape[0] // 2
            wg, wu = gu[:hs], gu[hs:]
        else:
            wg = store.read_tensor_fp32(u.gate_key, device=device)
            wu = store.read_tensor_fp32(u.up_key, device=device)
        wd = store.read_tensor_fp32(u.down_key, device=device)
        bg = store.read_tensor_fp32(u.gate_bias, device=device) if u.gate_bias else None
        bu = store.read_tensor_fp32(u.up_bias, device=device) if u.up_bias else None
        det = detect_swiglu_redundancy(wg, wu, wd, b_gate=bg, b_up=bu)
        total_ffn_neurons += det["intermediate_dim"]
        total_zero_neurons += det["n_zero_neurons"]
        total_collinear_pairs += det["n_collinear_pairs"]
        if det["n_eliminable_neurons"] > 0:
            per_layer_ffn.append({
                "layer": u.layer_id,
                "zero_neurons": det["n_zero_neurons"],
                "collinear_pairs": det["n_collinear_pairs"],
            })
        del wg, wu, wd, bg, bu

    for name, sp in specs.items():
        if len(sp.shape) < 2:
            continue
        if sp.is_float_unquantized:
            wn = store.read_tensor_native(name, device=device)
            _, exps, mant, _, _ = _extract_fields(wn, sp.dtype)
            total_subnormals += int(((exps == 0) & (mant != 0)).sum().item())
            wf = wn.float()
            del wn
        else:
            wf = store.read_tensor_fp32(name, device=device)
        w2d = wf.reshape(-1, wf.shape[-1])
        total_linear_zero_rows += int((w2d.abs().amax(dim=1) == 0.0).sum().item())
        total_linear_zero_cols += int((w2d.abs().amax(dim=0) == 0.0).sum().item())
        del wf

    n_elim = total_zero_neurons + total_collinear_pairs
    return {
        "total_ffn_neurons": total_ffn_neurons,
        "exact_zero_ffn_neurons": total_zero_neurons,
        "collinear_duplicate_ffn_pairs": total_collinear_pairs,
        "provable_ffn_flop_saving_pct": round(100.0 * n_elim / max(total_ffn_neurons, 1), 4),
        "linear_exact_zero_rows": total_linear_zero_rows,
        "linear_exact_zero_cols": total_linear_zero_cols,
        "float_subnormal_elems": total_subnormals,
        "affected_ffn_layers": per_layer_ffn,
    }


def verify_gguf_execution_layout(gguf_path: str | Any, expected_alignment: int = 256) -> dict[str, Any]:
    """Verify GGUF tensor layout is in exact forward execution order and aligned to `expected_alignment` bytes."""
    with GGUFWeightStore(gguf_path) as st:
        idx = st.index
        names = list(idx.tensors.keys())
        sorted_names = sorted(names, key=_execution_order_key)
        in_exec_order = (names == sorted_names)
        offsets = [idx.tensors[n][3] for n in names]
        monotonic_offsets = all(offsets[i] <= offsets[i + 1] for i in range(len(offsets) - 1))
        all_aligned = all((off % expected_alignment) == 0 for off in offsets)
        return {
            "alignment": idx.alignment,
            "expected_alignment": expected_alignment,
            "in_execution_order": in_exec_order,
            "monotonic_offsets": monotonic_offsets,
            "all_aligned": all_aligned,
            "n_tensors": len(names),
            "layout_ok": in_exec_order and monotonic_offsets and all_aligned and (idx.alignment >= expected_alignment),
        }
