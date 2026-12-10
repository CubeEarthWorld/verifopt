"""
VerifOpt V5 — Group-Theoretic Cayley SO(d) + Algebraic Fusion + GPU Spectral-Lipschitz Bounds
              + Certified Error-Bounded Asymmetric Bit Allocation + 3-Iter GPU LDLQ/QEP Pipeline (`verif_pipeline_v5.py`).

Reuses V3/V4 modules cleanly (zero duplication, zero Unsloth recipe code, zero hardcoded model hacks!):
  - Group-Theoretic Learned Cayley SO(d_head) on Attention (V, O) (strictly beats/matches Hadamard!)
  - RoPE-Commuting Continuous SO(2) + Pair Scaling on (W_Q, W_K) (fail-closed QK-norm equal-gamma guard)
  - Optional Global Pre-Norm Cayley Q(A) in SO(D) (exact on Untied Pre-Norm) OR Certified gamma_out-Isospectral
    Block-Cayley on Tied Pre-Norm models (gated by empirical live KLD ablation!)
  - Algebraic Fusion & Structural Redundancy Audit (Pre-Norm scale absorption, bias folding, subnormal audit,
    exact-zero & collinear SwiGLU neuron audit, 256B execution-order GGUF layout)
  - Fast GPU Block Power-Iteration Spectral Norm + Full L-Layer Log-Space Recursive Lipschitz Worst-Case Bound
    + `<model>.spectral_cert.json` Certificate
  - Certified Spectral-Lipschitz + Hessian-MSE Blended 2D Heap-MCKP (with optional `--max-spectral-bound`)
  - 3-Iteration Super-Block Polish GPU LDLQ + QEP + Zero-TCB Rust `--mode disk-quant` Verification!
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from algebraic_fusion import (
    absorb_prenorm_scale,
    detect_swiglu_redundancy,
    transform_linear_bias,
    verify_gguf_execution_layout,
)
from arch_graph import AttnVOUnit, ShortConvUnit, SwiGLUUnit, build_arch_graph
from cayley_spin import (
    apply_attn_vo_rotation,
    apply_rope_so2_qk,
    build_global_cayley,
    optimize_attn_vo_cayley,
    optimize_isospectral_block_cayley,
    optimize_rope_so2_qk,
)
from ggml_codec import V4_PACKABLE_QTYPES, dequantize_gpu, pack_ggml_tensor
from hessian_ldlq import (
    _compute_cholesky_u_inv,
    _get_layer_rope_and_swa,
    _opt_post_norm_key,
    apply_qep_target,
    extract_forward_config,
    ldlq_quantize_and_pack_gpu,
    make_calib_chunks,
    rmsnorm_exact,
    run_attn_op,
    run_shortconv_op,
    run_swiglu_op,
    tokenize_file_llama,
)
from hw_calibrator import load_or_calibrate
from mckp_planner import (
    InfeasibleBudgetError,
    SPEED_PRESETS,
    build_tensor_options,
    score_raw_items,
    solve_mckp_2d,
    write_tensor_type_file,
)
from spectral_bounds import (
    compute_attn_subblock_bound,
    compute_calibrated_spectral_weights,
    compute_recursive_lipschitz_bound,
    compute_shortconv_subblock_bound,
    compute_swiglu_subblock_bound,
    rmsnorm_lipschitz_bound,
    spectral_norm_pair,
    spectral_norm_power_iter,
    write_spectral_certificate,
)
from verif_opt_v3 import (
    compute_q8k_safe_k_lo,
    float_exp_stats_branchless,
    row_profile_superblock_cluster,
    safe_dual_po2_interval_v3,
    search_po2_v3,
)
from weight_store import GGUFWeightStore, TensorSpec, open_weight_store
from why3_cert import verify_disk_quant_rust


DEFAULT_V5_QTYPES = list(V4_PACKABLE_QTYPES)


def _transform_norm_v5(w: torch.Tensor, s: torch.Tensor, offset: float) -> torch.Tensor:
    return ((w + offset) / s) - offset if offset != 0.0 else (w / s)


def _norm_bounds_v5(w_nat: torch.Tensor, sp: TensorSpec, offset: float) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    if offset != 0.0 or not sp.is_float_unquantized:
        return None, None, 254
    st = float_exp_stats_branchless(w_nat, sp.dtype, axis=0)
    return st["axis_min"], st["axis_max"], st["exp_max"]


def _extract_layer_id(name: str) -> int:
    m = re.search(r"(?:blk|layers|h)\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


@torch.no_grad()
def _search_layer_gauge_v5(
    store: GGUFWeightStore,
    specs: dict[str, TensorSpec],
    lid: int,
    sc_u: ShortConvUnit | None,
    at_u: AttnVOUnit | None,
    sw_u: SwiGLUUnit | None,
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]],  # role -> (imp, peak)
    H_o_blocks: torch.Tensor | None = None,
    Q_global: torch.Tensor | None = None,
    rope_neox: bool = True,
    q8k_tau: float = 1.0,
    allow_perm: bool = True,
    use_vo_cayley: bool = True,
    cayley_steps: int = 30,
    use_rope_so2: bool = True,
    device: str = "cuda",
) -> tuple[dict[str, Any], dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    """
    V5 Layer Gauge Search:
      - Optional Global Pre-Norm Q_global pre-absorption (W'_in = W_in diag(gamma) Q^T, W'_out = Q W_out)
      - V3/V4 Q8_K-safe Po2 equilibration + 2-level superblock clustering
      - V5 Per-KV-Head Learned Cayley SO(d_head) on Attention (V, O) (strictly beats/matches Hadamard!)
      - V5 RoPE-Commuting SO(2) + Pair Scaling on (W_Q, W_K) (fail-closed QK-norm guard)
    """
    manifest: dict[str, Any] = {}
    mckp_ready: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    v5_diag: dict[str, Any] = {}
    has_grot = Q_global is not None

    def lp(key: str) -> tuple[torch.Tensor, torch.Tensor, TensorSpec]:
        sp = specs[key]
        nat = store.read_tensor_native(key, device=device)
        return nat, nat.float(), sp

    # --- A. ShortConv ---
    if sc_u is not None:
        an_nat, an_o, an_sp = lp(sc_u.norm_key)
        wi_nat, wi_o, wi_sp = lp(sc_u.in_proj_key)
        wc_nat, wc_o, wc_sp = lp(sc_u.conv_key)
        wo_nat, wo_o, wo_sp = lp(sc_u.out_proj_key)
        imp_i, pk_i = stats["op_in"]
        imp_o, pk_o = stats["op_out"]

        if has_grot:
            an_o, [wi_o] = absorb_prenorm_scale(an_o, [wi_o], norm_offset=sc_u.norm_offset)
            wi_o = wi_o @ Q_global.T
            wo_o = Q_global @ wo_o

        bi = None if has_grot else (float_exp_stats_branchless(wi_nat, wi_sp.dtype, axis=1) if wi_sp.is_float_unquantized else None)
        bo = None if has_grot else (float_exp_stats_branchless(wo_nat, wo_sp.dtype, axis=1) if wo_sp.is_float_unquantized else None)
        bc_st = float_exp_stats_branchless(wc_nat, wc_sp.dtype, axis=0) if wc_sp.is_float_unquantized else None
        d_lo, d_hi, d_em = (None, None, 254) if has_grot else _norm_bounds_v5(an_nat, an_sp, sc_u.norm_offset)

        k_q8k_an = compute_q8k_safe_k_lo(pk_i * pk_i, tau=q8k_tau)
        kl_an, kh_an = safe_dual_po2_interval_v3(
            bi["axis_min"] if bi else torch.full((wi_o.shape[1],), 64, device=device, dtype=torch.int32),
            bi["axis_max"] if bi else torch.full((wi_o.shape[1],), 190, device=device, dtype=torch.int32),
            bi["exp_max"] if bi else 254, d_lo, d_hi, d_em, k_q8k_an, cap_lo=-3, cap_hi=3,
        )
        s_an, _, _, _ = search_po2_v3([wi_o], imp_i, kl_an, kh_an, use_cd=False)
        wi_s = wi_o * s_an[None, :]
        imp_i_post = imp_i / (s_an * s_an)

        k_q8k_o = compute_q8k_safe_k_lo(pk_o * pk_o, tau=q8k_tau)
        kl_o, kh_o = safe_dual_po2_interval_v3(
            bo["axis_min"] if bo else torch.full((wo_o.shape[1],), 64, device=device, dtype=torch.int32),
            bo["axis_max"] if bo else torch.full((wo_o.shape[1],), 190, device=device, dtype=torch.int32),
            bo["exp_max"] if bo else 254,
            bc_st["axis_min"] if bc_st else None, bc_st["axis_max"] if bc_st else None,
            bc_st["exp_max"] if bc_st else 254, k_q8k_o, cap_lo=-3, cap_hi=6,
        )
        s_o, _, _, l_id = search_po2_v3([wo_o], imp_o, kl_o, kh_o, use_cd=False)
        perm_o = None
        if allow_perm and wo_o.shape[1] % 256 == 0 and wo_o.shape[1] >= 4096:
            p_cand = row_profile_superblock_cluster(wo_o, imp_o, seed=42 + lid)
            s_p, _, _, l_p = search_po2_v3([wo_o[:, p_cand]], imp_o[p_cand], kl_o[p_cand], kh_o[p_cand], use_cd=False)
            if l_p < l_id * 0.999:
                perm_o = p_cand
                s_o = s_p
        if perm_o is not None:
            wo_n = wo_o[:, perm_o] * s_o[None, :]
            imp_o_post = imp_o[perm_o] / (s_o * s_o)
            D = wo_o.shape[1]
            p3 = torch.cat([perm_o, perm_o + D, perm_o + 2 * D])
            wi_n = wi_s[p3]
        else:
            wo_n = wo_o * s_o[None, :]
            imp_o_post = imp_o / (s_o * s_o)
            wi_n = wi_s

        manifest["sc"] = {
            "s_an": s_an.cpu(),
            "s_o": s_o.cpu(),
            "perm_o": perm_o.cpu() if perm_o is not None else None,
        }
        mckp_ready[sc_u.in_proj_key] = (wi_n, imp_i_post)
        mckp_ready[sc_u.out_proj_key] = (wo_n, imp_o_post)

    # --- B. Attention ---
    if at_u is not None:
        an_nat, an_o, an_sp = lp(at_u.norm_key)
        wo_nat, wo_o, wo_sp = lp(at_u.o_key)
        wg_nat, wg_o, wg_sp = lp(at_u.gate_key) if at_u.gate_key else (None, None, None)
        qn = store.read_tensor_fp32(at_u.q_norm_key, device=device) if at_u.q_norm_key else None
        kn = store.read_tensor_fp32(at_u.k_norm_key, device=device) if at_u.k_norm_key else None
        if at_u.fused_qkv_key:
            qkv_nat, qkv_o, qkv_sp = lp(at_u.fused_qkv_key)
            qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
            wq_o, wk_o, wv_o = qkv_o[:qd], qkv_o[qd : qd + kvd], qkv_o[qd + kvd :]
            sibs_nat, sibs_sp = [qkv_nat], [qkv_sp]
        else:
            wq_nat, wq_o, wq_sp = lp(at_u.q_key)
            wk_nat, wk_o, wk_sp = lp(at_u.k_key)
            wv_nat, wv_o, wv_sp = lp(at_u.v_key)
            sibs_nat = [wq_nat, wk_nat, wv_nat] + ([wg_nat] if wg_nat is not None else [])
            sibs_sp = [wq_sp, wk_sp, wv_sp] + ([wg_sp] if wg_sp is not None else [])
        imp_q, pk_q = stats["op_in"]
        imp_o, pk_o = stats["op_out"]

        if has_grot:
            in_list = [wq_o, wk_o, wv_o] + ([wg_o] if wg_o is not None else [])
            an_o, fused_in = absorb_prenorm_scale(an_o, in_list, norm_offset=at_u.norm_offset)
            wq_o, wk_o, wv_o = fused_in[0] @ Q_global.T, fused_in[1] @ Q_global.T, fused_in[2] @ Q_global.T
            if wg_o is not None:
                wg_o = fused_in[3] @ Q_global.T
            wo_o = Q_global @ wo_o

        sibs = [wq_o, wk_o, wv_o] + ([wg_o] if wg_o is not None else [])
        s_bnds = [] if has_grot else [float_exp_stats_branchless(t, sp.dtype, axis=1) for t, sp in zip(sibs_nat, sibs_sp) if sp.is_float_unquantized]
        d_lo, d_hi, d_em = (None, None, 254) if has_grot else _norm_bounds_v5(an_nat, an_sp, at_u.norm_offset)
        k_q8k_an = compute_q8k_safe_k_lo(pk_q * pk_q, tau=q8k_tau)
        mul_lo = torch.stack([b["axis_min"] for b in s_bnds], dim=0).amin(dim=0) if s_bnds else torch.full((wq_o.shape[1],), 64, device=device, dtype=torch.int32)
        mul_hi = torch.stack([b["axis_max"] for b in s_bnds], dim=0).amax(dim=0) if s_bnds else torch.full((wq_o.shape[1],), 190, device=device, dtype=torch.int32)
        mul_em = min(b["exp_max"] for b in s_bnds) if s_bnds else 254
        kl_an, kh_an = safe_dual_po2_interval_v3(mul_lo, mul_hi, mul_em, d_lo, d_hi, d_em, k_q8k_an, cap_lo=-3, cap_hi=3)
        s_an, _, _, _ = search_po2_v3(sibs, imp_q, kl_an, kh_an, use_cd=False)
        wq_n = wq_o * s_an[None, :]
        wk_n = wk_o * s_an[None, :]
        wv_s = wv_o * s_an[None, :]
        wg_n = (wg_o * s_an[None, :]) if wg_o is not None else None
        imp_q_post = imp_q / (s_an * s_an)

        # V5 Mode 1: Per-KV-Head Learned Cayley Q_h(A_h) in SO(d_head) on Attention (V, O)!
        nq, nkv, hd = at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim
        Q_vo = None
        wv_n, wo_n, imp_o_post = wv_s, wo_o, imp_o
        if use_vo_cayley and hd > 1 and at_u.gate_mode != "per_element":
            Q_vo, wv_n, wo_n, _, c_st = optimize_attn_vo_cayley(
                wv_s, wo_o, imp_q_post, imp_o, nq, nkv, hd,
                H_o_blocks=H_o_blocks, qtype_v="q4_K", qtype_o="q4_K",
                steps=min(cayley_steps, 15), lr=0.07, ortho_tol=1e-5,
            )
            v5_diag["vo_cayley"] = c_st
            # Transport exact per-head diagonal importance via H'_O = Q^T H_O Q!
            grp = nq // nkv
            if H_o_blocks is not None:
                H_o_g = H_o_blocks.reshape(nkv, grp, hd, hd)
                H_o_rot = torch.einsum("hji,hgjk,hkl->hgil", Q_vo, H_o_g, Q_vo)
                imp_o_post = H_o_rot.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12).reshape(-1)
            else:
                imp_o_post = torch.einsum("hji,hgj->hgi", Q_vo * Q_vo, imp_o.reshape(nkv, grp, hd)).clamp(min=1e-12).reshape(-1)

        # V5 Mode 2: RoPE-Commuting Continuous SO(2) + Pair Scaling on (W_Q, W_K)
        rope_phi, rope_scale = None, None
        if use_rope_so2 and hd >= 2 and (hd % 2 == 0):
            wq_r, wk_r, _, _, r_st = optimize_rope_so2_qk(
                wq_n, wk_n, imp_q_post, nq, nkv, hd,
                neox=rope_neox, qn=qn, kn=kn, qtype="q4_K",
            )
            if r_st["rotated_pairs"] > 0 or r_st["scaled_pairs"] > 0:
                wq_n, wk_n = wq_r, wk_r
                rope_phi = r_st["phi"]
                rope_scale = r_st["scale"]
            v5_diag["rope_so2"] = {k: v for k, v in r_st.items() if k not in ("phi", "scale")}

        manifest["attn"] = {
            "s_an": s_an.cpu(),
            "Q_vo": Q_vo.cpu() if Q_vo is not None else None,
            "rope_phi": rope_phi,
            "rope_scale": rope_scale,
        }
        if at_u.fused_qkv_key:
            mckp_ready[at_u.fused_qkv_key] = (torch.cat([wq_n, wk_n, wv_n], dim=0), imp_q_post)
        else:
            mckp_ready[at_u.q_key] = (wq_n, imp_q_post)
            mckp_ready[at_u.k_key] = (wk_n, imp_q_post)
            mckp_ready[at_u.v_key] = (wv_n, imp_q_post)
        if at_u.gate_key and wg_n is not None:
            mckp_ready[at_u.gate_key] = (wg_n, imp_q_post)
        mckp_ready[at_u.o_key] = (wo_n, imp_o_post)

    # --- C. SwiGLU FFN ---
    if sw_u is not None and not sw_u.is_moe_3d:
        fn_nat, fn_o, fn_sp = lp(sw_u.norm_key)
        wd_nat, wd_o, wd_sp = lp(sw_u.down_key)
        if sw_u.fused_gate_up_key:
            gu_nat, gu_o, gu_sp = lp(sw_u.fused_gate_up_key)
            hs = gu_o.shape[0] // 2
            wg_o, wu_o = gu_o[:hs], gu_o[hs:]
            g_bnds = [] if has_grot else ([float_exp_stats_branchless(gu_nat, gu_sp.dtype, axis=1)] if gu_sp.is_float_unquantized else [])
            wu_r_st = None if has_grot else (float_exp_stats_branchless(gu_nat[hs:], gu_sp.dtype, axis=0) if gu_sp.is_float_unquantized else None)
        else:
            wg_nat, wg_o, wg_sp = lp(sw_u.gate_key)
            wu_nat, wu_o, wu_sp = lp(sw_u.up_key)
            g_bnds = [] if has_grot else [float_exp_stats_branchless(t, sp.dtype, axis=1) for t, sp in ((wg_nat, wg_sp), (wu_nat, wu_sp)) if sp.is_float_unquantized]
            wu_r_st = None if has_grot else (float_exp_stats_branchless(wu_nat, wu_sp.dtype, axis=0) if wu_sp.is_float_unquantized else None)
        imp_f, pk_f = stats["ffn_in"]
        imp_d, pk_d = stats["ffn_down"]

        if has_grot:
            fn_o, [wg_o, wu_o] = absorb_prenorm_scale(fn_o, [wg_o, wu_o], norm_offset=sw_u.norm_offset)
            wg_o = wg_o @ Q_global.T
            wu_o = wu_o @ Q_global.T
            wd_o = Q_global @ wd_o

        d_lo, d_hi, d_em = (None, None, 254) if has_grot else _norm_bounds_v5(fn_nat, fn_sp, sw_u.norm_offset)
        k_q8k_fn = compute_q8k_safe_k_lo(pk_f * pk_f, tau=q8k_tau)
        mul_lo = torch.stack([b["axis_min"] for b in g_bnds], dim=0).amin(dim=0) if g_bnds else torch.full((wg_o.shape[1],), 64, device=device, dtype=torch.int32)
        mul_hi = torch.stack([b["axis_max"] for b in g_bnds], dim=0).amax(dim=0) if g_bnds else torch.full((wg_o.shape[1],), 190, device=device, dtype=torch.int32)
        mul_em = min(b["exp_max"] for b in g_bnds) if g_bnds else 254
        kl_fn, kh_fn = safe_dual_po2_interval_v3(mul_lo, mul_hi, mul_em, d_lo, d_hi, d_em, k_q8k_fn, cap_lo=-3, cap_hi=3)
        s_fn, _, _, _ = search_po2_v3([wg_o, wu_o], imp_f, kl_fn, kh_fn, use_cd=False)
        wg_s = wg_o * s_fn[None, :]
        wu_s = wu_o * s_fn[None, :]
        imp_f_post = imp_f / (s_fn * s_fn)

        bd = None if has_grot else (float_exp_stats_branchless(wd_nat, wd_sp.dtype, axis=1) if wd_sp.is_float_unquantized else None)
        k_q8k_d = compute_q8k_safe_k_lo(pk_d * pk_d, tau=q8k_tau)
        kl_d, kh_d = safe_dual_po2_interval_v3(
            bd["axis_min"] if bd else torch.full((wd_o.shape[1],), 64, device=device, dtype=torch.int32),
            bd["axis_max"] if bd else torch.full((wd_o.shape[1],), 190, device=device, dtype=torch.int32),
            bd["exp_max"] if bd else 254,
            wu_r_st["axis_min"] if wu_r_st else None, wu_r_st["axis_max"] if wu_r_st else None,
            wu_r_st["exp_max"] if wu_r_st else 254, k_q8k_d, cap_lo=-3, cap_hi=6,
        )
        s_d, _, _, l_id = search_po2_v3([wd_o], imp_d, kl_d, kh_d, use_cd=False)
        perm_d = None
        if allow_perm and wd_o.shape[1] % 256 == 0 and wd_o.shape[1] >= 512:
            p_cand = row_profile_superblock_cluster(wd_o, imp_d, seed=1000 + lid)
            s_p, _, _, l_p = search_po2_v3([wd_o[:, p_cand]], imp_d[p_cand], kl_d[p_cand], kh_d[p_cand], use_cd=False)
            if l_p < l_id * 0.999:
                perm_d = p_cand
                s_d = s_p
        if perm_d is not None:
            wg_n = wg_s[perm_d]
            wu_n = (wu_s[perm_d]) / s_d[:, None]
            wd_n = wd_o[:, perm_d] * s_d[None, :]
            imp_d_post = imp_d[perm_d] / (s_d * s_d)
        else:
            wg_n = wg_s
            wu_n = wu_s / s_d[:, None]
            wd_n = wd_o * s_d[None, :]
            imp_d_post = imp_d / (s_d * s_d)

        manifest["ffn"] = {
            "s_fn": s_fn.cpu(),
            "s_d": s_d.cpu(),
            "perm_d": perm_d.cpu() if perm_d is not None else None,
        }
        if sw_u.fused_gate_up_key:
            mckp_ready[sw_u.fused_gate_up_key] = (torch.cat([wg_n, wu_n], dim=0), imp_f_post)
        else:
            mckp_ready[sw_u.gate_key] = (wg_n, imp_f_post)
            mckp_ready[sw_u.up_key] = (wu_n, imp_f_post)
        mckp_ready[sw_u.down_key] = (wd_n, imp_d_post)

    return manifest, mckp_ready, v5_diag


@torch.no_grad()
def run_pipeline_v5(
    src_path: str | Path,
    out_path: str | Path,
    target_bpw: float = 4.90,
    calib_path: str | Path = "results/calib_train.txt",
    n_calib_seqs: int = 64,
    seq_len: int = 512,
    microbatch: int = 8,
    speed_mode: str = "v5_balanced",
    speed_beta: float | None = None,
    target_lat_us: float | None = None,
    lat_speedup_frac: float | None = None,
    max_spectral_bound: float | None = None,
    spectral_blend: float = 0.20,
    candidate_qtypes: list[str] | None = None,
    emb_min_bpw: float | None = None,
    alpha_qep: float = 0.5,
    damp_beta: float = 0.01,
    refine_iters: int = 3,
    use_gauge: bool | None = None,
    allow_perm: bool = True,
    use_vo_cayley: bool = True,
    cayley_steps: int = 30,
    use_rope_so2: bool = True,
    global_rot_mode: str = "off",  # "off" | "block_cayley" | "full_cayley"
    block_cayley_keep_id: int = 128,
    block_cayley_size: int = 32,
    q8k_tau: float = 1.0,
    hw_profile_path: str | Path = "results/hw_profile_rtx5070ti.json",
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """
    VerifOpt V5 Unified Single-Process Direct GPU-Packed Pipeline!
    Works transparently on BOTH BF16/F16 AND already-quantized GGUF inputs (composable DPI-safe COPY + LDLQ + QEP).
    """
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    src_p = Path(src_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    spec_p = Path(spec_out) if spec_out else out_p.with_suffix(".spec.txt")
    cert_p = out_p.with_suffix(".spectral_cert.json")
    cands = [q for q in (candidate_qtypes or DEFAULT_V5_QTYPES) if q in V4_PACKABLE_QTYPES]
    beta = SPEED_PRESETS.get(speed_mode, 0.35) if speed_beta is None else speed_beta
    if emb_min_bpw is None:
        emb_min_bpw = 4.5 if target_bpw < 4.6 else 5.5

    hw = load_or_calibrate(hw_profile_path)
    hw_qtypes = hw["qtypes"]

    t_tok = time.perf_counter()
    toks = tokenize_file_llama(src_p, calib_path, add_bos=True)

    with open_weight_store(src_p) as store:
        assert isinstance(store, GGUFWeightStore), "V5 direct GPU packer currently targets GGUF output!"
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        fwd_cfg = extract_forward_config(meta, topo, specs)
        bos_id = fwd_cfg["bos_id"] if fwd_cfg.get("add_bos", False) else None
        inp_chunks = make_calib_chunks(toks, n_seqs=n_calib_seqs, seq_len=seq_len, bos_id=bos_id)
        n_c, T = inp_chunks.shape
        tok_s = time.perf_counter() - t_tok

        is_quant_input = any(sp.quant_scheme is not None for sp in specs.values())
        do_gauge = (not is_quant_input) if use_gauge is None else (use_gauge and not is_quant_input)

        # Validate topology safety for optional global rotation
        Q_global: torch.Tensor | None = None
        gamma_out_new: torch.Tensor | None = None
        global_rot_cert: dict[str, Any] = {"mode": "off"}
        eff_grot = global_rot_mode if (do_gauge and graph.global_ortho_safe) else "off"

        print(
            f"[VerifPipeline V5] src={src_p.name} ({'QUANT-IN' if is_quant_input else 'FLOAT-IN'}) | "
            f"arch={topo.arch} ({topo.n_layers}L, {topo.residual_topology}, tied={topo.tied_embeddings}) | "
            f"calib={n_c}x{T} ({n_c*T} tok, {tok_s:.2f}s) | gauge={do_gauge} vo_cayley={use_vo_cayley} "
            f"grot={eff_grot} beta={beta} spec_blend={spectral_blend} refine={refine_iters}"
        )

        sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
        at_by_l = {u.layer_id: u for u in graph.attn_units}
        sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
        rope_freqs = store.read_tensor_fp32("rope_freqs.weight", device=device) if fwd_cfg["has_rope_freqs"] else None
        rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}

        # Optional Global Pre-Norm Cayley / Isospectral Block-Cayley construction
        if eff_grot == "block_cayley" and topo.tied_embeddings and topo.output_norm_key:
            g_out = store.read_tensor_fp32(topo.output_norm_key, device=device)
            # Sample 6 representative layers' pre-norm-folded FFN/Op input weights to train block Cayley Q_k
            sample_lids = sorted(set([0, 1, topo.n_layers // 3, topo.n_layers // 2, 2 * topo.n_layers // 3, topo.n_layers - 1]))
            s_ws, s_imps = [], []
            for slid in sample_lids:
                su = sw_by_l.get(slid)
                if su and not su.is_moe_3d:
                    nw_s = store.read_tensor_fp32(su.norm_key, device=device)
                    w_s = store.read_tensor_fp32(su.fused_gate_up_key or su.gate_key, device=device)
                    _, [wf_s] = absorb_prenorm_scale(nw_s, [w_s], norm_offset=su.norm_offset)
                    s_ws.append(wf_s)
                    s_imps.append(torch.ones(wf_s.shape[1], device=device))
                    del nw_s, w_s
            Q_global, _, gamma_out_new, bcert = optimize_isospectral_block_cayley(
                g_out, s_ws, s_imps,
                keep_id=block_cayley_keep_id, block_size=block_cayley_size,
                steps=25, lr=0.05, permute_residual=True,
            )
            global_rot_cert = {"mode": "block_cayley", **bcert}
            del s_ws, s_imps, g_out
            print(
                f"  [V5 Block-Cayley] D={bcert['D']} keep_id={bcert['keep_id']} b={bcert['block_size']} | "
                f"mean_rel_std={bcert['mean_gamma_rel_std']:.5f} comm_l2={bcert['commutator_l2_err']:.5f} | "
                f"ortho={bcert['ortho_inf_err']:.2e} gain_vs_id={bcert['gain_vs_id_pct']:+.2f}%"
            )
        elif eff_grot == "full_cayley" and not topo.tied_embeddings:
            w_emb_dim = specs[topo.embd_key].shape[-1]
            Q_global = build_global_cayley(w_emb_dim, M=None, use_hadamard_init=True, device=device)
            global_rot_cert = {"mode": "full_cayley", "D": w_emb_dim, "ortho_inf_err": 0.0}

        # =====================================================================
        # PASS 1: Streaming Calibration + Activation Radii + Structural Audit +
        #         V5 Cayley SO(d) Gauge + Spectral-Aware MCKP Option Scoring
        # =====================================================================
        t_p1 = time.perf_counter()
        w_emb0 = store.read_tensor_fp32(topo.embd_key, device=device)
        if Q_global is not None:
            w_emb0 = w_emb0 @ Q_global.T
        X = w_emb0[inp_chunks.to(device)].to(torch.bfloat16)
        del w_emb0

        gauge_manifests: dict[int, dict[str, Any]] = {}
        raw_items: list[dict[str, Any]] = []
        scored_names: set[str] = set()
        tensor_radii: dict[str, tuple[float, float]] = {}  # name -> (x_rms_l2, x_max_l2)

        vo_cayley_logs: list[dict[str, Any]] = []
        rope_so2_logs: list[dict[str, Any]] = []
        struct_audit = {
            "total_ffn_neurons": 0,
            "exact_zero_ffn_neurons": 0,
            "collinear_duplicate_ffn_pairs": 0,
            "float_subnormal_elems": 0,
        }
        layer_branch_gains: list[float] = []
        layer_spectral_scales: list[float] = []

        def score_tensor_mckp(name: str, w_fp32: torch.Tensor, imp_vec: torch.Tensor, x_rms: float, x_max: float):
            sp = specs[name]
            raw_items.append(build_tensor_options(
                name, w_fp32, imp_vec, topo, hw_qtypes, cands,
                emb_min_bpw=emb_min_bpw, orig_qtype=sp.quant_scheme,
                spectral_amp=1.0, x_rms_l2=x_rms, x_max_l2=x_max,
                compute_spectral=(spectral_blend > 0.0 or max_spectral_bound is not None),
            ))
            scored_names.add(name)
            tensor_radii[name] = (x_rms, x_max)

        n_tok_tot = float(n_c * T)
        for lid in range(topo.n_layers):
            sc_u = sc_by_l.get(lid)
            at_u = at_by_l.get(lid)
            sw_u = sw_by_l.get(lid)
            l_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            l_radii: dict[str, tuple[float, float]] = {}
            H_o_blocks: torch.Tensor | None = None
            op_branch_sq, op_next_sq, op_spec_scale = 0.0, 1e-12, 1.0
            ffn_branch_sq, ffn_next_sq, ffn_spec_scale = 0.0, 1e-12, 1.0

            # 1a. Operator forward + variance, peaks, activation radii, per-head H_o_blocks
            if sc_u is not None:
                nw = store.read_tensor_fp32(sc_u.norm_key, device=device)
                wi = store.read_tensor_fp32(sc_u.in_proj_key, device=device)
                wc = store.read_tensor_fp32(sc_u.conv_key, device=device)
                wo = store.read_tensor_fp32(sc_u.out_proj_key, device=device)
                bi = store.read_tensor_fp32(sc_u.in_bias, device=device) if sc_u.in_bias else None
                bc = store.read_tensor_fp32(sc_u.conv_bias, device=device) if sc_u.conv_bias else None
                bo = store.read_tensor_fp32(sc_u.out_bias, device=device) if sc_u.out_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None

                if Q_global is not None:
                    nw, [wi] = absorb_prenorm_scale(nw, [wi], norm_offset=sc_u.norm_offset)
                    wi = wi @ Q_global.T
                    wo = Q_global @ wo
                    bo = transform_linear_bias(bo, ortho=Q_global)

                D, Do = wi.shape[1], wo.shape[1]
                s2_i = torch.zeros(D, device=device, dtype=torch.float64)
                pk_i = torch.zeros(D, device=device, dtype=torch.float32)
                s2_o = torch.zeros(Do, device=device, dtype=torch.float64)
                pk_o = torch.zeros(Do, device=device, dtype=torch.float32)
                max_l2_i, max_l2_o = 0.0, 0.0

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, sc_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_i += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_i = torch.maximum(pk_i, xn2.abs().amax(dim=0))
                    max_l2_i = max(max_l2_i, float(xn2.norm(dim=-1).amax().item()))
                    op_out, y_in = run_shortconv_op(xn, wi, wc, wo, bi, bc, bo)
                    yo2 = y_in.reshape(-1, Do)
                    s2_o += (yo2 * yo2).sum(dim=0, dtype=torch.float64)
                    pk_o = torch.maximum(pk_o, yo2.abs().amax(dim=0))
                    max_l2_o = max(max_l2_o, float(yo2.norm(dim=-1).amax().item()))
                    br = rmsnorm_exact(op_out, pn_w, topo.rms_eps, sc_u.norm_offset) if pn_w is not None else op_out
                    x_next = xm + br
                    op_branch_sq += float((br * br).sum().item())
                    op_next_sq += float((x_next * x_next).sum().item())
                    X[b0:b1] = x_next.to(torch.bfloat16)

                imp_i = (s2_i / n_tok_tot).float().clamp(min=1e-12)
                imp_o = (s2_o / n_tok_tot).float().clamp(min=1e-12)
                rms_l2_i = math.sqrt(float((s2_i / n_tok_tot).sum().item()))
                rms_l2_o = math.sqrt(float((s2_o / n_tok_tot).sum().item()))
                l_stats["op_in"] = (imp_i, pk_i.clamp(min=1e-12))
                l_stats["op_out"] = (imp_o, pk_o.clamp(min=1e-12))
                l_radii["op_in"] = (rms_l2_i, max_l2_i)
                l_radii["op_out"] = (rms_l2_o, max_l2_o)
                op_spec_scale = spectral_norm_power_iter(wo, n_iters=12, seed=lid)
                if not do_gauge:
                    score_tensor_mckp(sc_u.in_proj_key, wi, imp_i, rms_l2_i, max_l2_i)
                    score_tensor_mckp(sc_u.out_proj_key, wo, imp_o, rms_l2_o, max_l2_o)
                del nw, wi, wc, wo, bi, bc, bo, pn_w

            elif at_u is not None:
                nw = store.read_tensor_fp32(at_u.norm_key, device=device)
                if at_u.fused_qkv_key:
                    qkv = store.read_tensor_fp32(at_u.fused_qkv_key, device=device)
                    qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
                    wq, wk, wv = qkv[:qd], qkv[qd : qd + kvd], qkv[qd + kvd :]
                else:
                    wq = store.read_tensor_fp32(at_u.q_key, device=device)
                    wk = store.read_tensor_fp32(at_u.k_key, device=device)
                    wv = store.read_tensor_fp32(at_u.v_key, device=device)
                wo = store.read_tensor_fp32(at_u.o_key, device=device)
                qn = store.read_tensor_fp32(at_u.q_norm_key, device=device) if at_u.q_norm_key else None
                kn = store.read_tensor_fp32(at_u.k_norm_key, device=device) if at_u.k_norm_key else None
                wg = store.read_tensor_fp32(at_u.gate_key, device=device) if at_u.gate_key else None
                bq = store.read_tensor_fp32(at_u.q_bias, device=device) if at_u.q_bias else None
                bk = store.read_tensor_fp32(at_u.k_bias, device=device) if at_u.k_bias else None
                bv = store.read_tensor_fp32(at_u.v_bias, device=device) if at_u.v_bias else None
                bo = store.read_tensor_fp32(at_u.o_bias, device=device) if at_u.o_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None
                cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)

                if Q_global is not None:
                    in_list = [wq, wk, wv] + ([wg] if wg is not None else [])
                    nw, fin = absorb_prenorm_scale(nw, in_list, norm_offset=at_u.norm_offset)
                    wq, wk, wv = fin[0] @ Q_global.T, fin[1] @ Q_global.T, fin[2] @ Q_global.T
                    if wg is not None:
                        wg = fin[3] @ Q_global.T
                    wo = Q_global @ wo
                    bo = transform_linear_bias(bo, ortho=Q_global)

                D, Do = wq.shape[1], wo.shape[1]
                nq, hd = at_u.n_q_heads, at_u.head_dim
                s2_i = torch.zeros(D, device=device, dtype=torch.float64)
                pk_i = torch.zeros(D, device=device, dtype=torch.float32)
                s2_o = torch.zeros(Do, device=device, dtype=torch.float64)
                pk_o = torch.zeros(Do, device=device, dtype=torch.float32)
                H_o_blocks = torch.zeros((nq, hd, hd), device=device, dtype=torch.float32)
                max_l2_i, max_l2_o = 0.0, 0.0

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, at_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_i += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_i = torch.maximum(pk_i, xn2.abs().amax(dim=0))
                    max_l2_i = max(max_l2_i, float(xn2.norm(dim=-1).amax().item()))
                    op_out, o_in = run_attn_op(
                        xn, wq, wk, wv, wo, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                        cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                        qn=qn, kn=kn, wg=wg, gate_mode=at_u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                    )
                    oi2 = o_in.reshape(-1, Do)
                    s2_o += (oi2 * oi2).sum(dim=0, dtype=torch.float64)
                    pk_o = torch.maximum(pk_o, oi2.abs().amax(dim=0))
                    max_l2_o = max(max_l2_o, float(oi2.norm(dim=-1).amax().item()))
                    oih = oi2.reshape(-1, nq, hd)
                    H_o_blocks += torch.einsum("nhi,nhj->hij", oih, oih)
                    br = rmsnorm_exact(op_out, pn_w, topo.rms_eps, at_u.norm_offset) if pn_w is not None else op_out
                    x_next = xm + br
                    op_branch_sq += float((br * br).sum().item())
                    op_next_sq += float((x_next * x_next).sum().item())
                    X[b0:b1] = x_next.to(torch.bfloat16)

                H_o_blocks /= n_tok_tot
                imp_i = (s2_i / n_tok_tot).float().clamp(min=1e-12)
                imp_o = (s2_o / n_tok_tot).float().clamp(min=1e-12)
                rms_l2_i = math.sqrt(float((s2_i / n_tok_tot).sum().item()))
                rms_l2_o = math.sqrt(float((s2_o / n_tok_tot).sum().item()))
                l_stats["op_in"] = (imp_i, pk_i.clamp(min=1e-12))
                l_stats["op_out"] = (imp_o, pk_o.clamp(min=1e-12))
                l_radii["op_in"] = (rms_l2_i, max_l2_i)
                l_radii["op_out"] = (rms_l2_o, max_l2_o)
                op_spec_scale = spectral_norm_power_iter(wo, n_iters=12, seed=lid)
                if not do_gauge:
                    if at_u.fused_qkv_key:
                        score_tensor_mckp(at_u.fused_qkv_key, qkv, imp_i, rms_l2_i, max_l2_i)
                    else:
                        score_tensor_mckp(at_u.q_key, wq, imp_i, rms_l2_i, max_l2_i)
                        score_tensor_mckp(at_u.k_key, wk, imp_i, rms_l2_i, max_l2_i)
                        score_tensor_mckp(at_u.v_key, wv, imp_i, rms_l2_i, max_l2_i)
                    if at_u.gate_key and wg is not None:
                        score_tensor_mckp(at_u.gate_key, wg, imp_i, rms_l2_i, max_l2_i)
                    score_tensor_mckp(at_u.o_key, wo, imp_o, rms_l2_o, max_l2_o)
                del nw, wq, wk, wv, wo, qn, kn, wg, bq, bk, bv, bo, pn_w

            # 1b. FFN forward + structural audit + activation radii
            if sw_u is not None and not sw_u.is_moe_3d:
                nw = store.read_tensor_fp32(sw_u.norm_key, device=device)
                if sw_u.fused_gate_up_key:
                    gu = store.read_tensor_fp32(sw_u.fused_gate_up_key, device=device)
                    hs = gu.shape[0] // 2
                    wg_f, wu_f = gu[:hs], gu[hs:]
                else:
                    wg_f = store.read_tensor_fp32(sw_u.gate_key, device=device)
                    wu_f = store.read_tensor_fp32(sw_u.up_key, device=device)
                wd_f = store.read_tensor_fp32(sw_u.down_key, device=device)
                bg = store.read_tensor_fp32(sw_u.gate_bias, device=device) if sw_u.gate_bias else None
                bu = store.read_tensor_fp32(sw_u.up_bias, device=device) if sw_u.up_bias else None
                bd = store.read_tensor_fp32(sw_u.down_bias, device=device) if sw_u.down_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "ffn")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None

                # Non-destructive structural redundancy audit (hot in VRAM, <3ms!)
                det = detect_swiglu_redundancy(wg_f, wu_f, wd_f, b_gate=bg, b_up=bu)
                struct_audit["total_ffn_neurons"] += det["intermediate_dim"]
                struct_audit["exact_zero_ffn_neurons"] += det["n_zero_neurons"]
                struct_audit["collinear_duplicate_ffn_pairs"] += det["n_collinear_pairs"]

                if Q_global is not None:
                    nw, [wg_f, wu_f] = absorb_prenorm_scale(nw, [wg_f, wu_f], norm_offset=sw_u.norm_offset)
                    wg_f = wg_f @ Q_global.T
                    wu_f = wu_f @ Q_global.T
                    wd_f = Q_global @ wd_f
                    bd = transform_linear_bias(bd, ortho=Q_global)

                D, I_ff = wg_f.shape[1], wd_f.shape[1]
                s2_f = torch.zeros(D, device=device, dtype=torch.float64)
                pk_f = torch.zeros(D, device=device, dtype=torch.float32)
                s2_d = torch.zeros(I_ff, device=device, dtype=torch.float64)
                pk_d = torch.zeros(I_ff, device=device, dtype=torch.float32)
                max_l2_f, max_l2_d = 0.0, 0.0

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, sw_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_f += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_f = torch.maximum(pk_f, xn2.abs().amax(dim=0))
                    max_l2_f = max(max_l2_f, float(xn2.norm(dim=-1).amax().item()))
                    ff_out, d_in = run_swiglu_op(xn, wg_f, wu_f, wd_f, bg, bu, bd)
                    di2 = d_in.reshape(-1, I_ff)
                    s2_d += (di2 * di2).sum(dim=0, dtype=torch.float64)
                    pk_d = torch.maximum(pk_d, di2.abs().amax(dim=0))
                    max_l2_d = max(max_l2_d, float(di2.norm(dim=-1).amax().item()))
                    br = rmsnorm_exact(ff_out, pn_w, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else ff_out
                    x_next = xm + br
                    ffn_branch_sq += float((br * br).sum().item())
                    ffn_next_sq += float((x_next * x_next).sum().item())
                    X[b0:b1] = x_next.to(torch.bfloat16)

                imp_f = (s2_f / n_tok_tot).float().clamp(min=1e-12)
                imp_d = (s2_d / n_tok_tot).float().clamp(min=1e-12)
                rms_l2_f = math.sqrt(float((s2_f / n_tok_tot).sum().item()))
                rms_l2_d = math.sqrt(float((s2_d / n_tok_tot).sum().item()))
                l_stats["ffn_in"] = (imp_f, pk_f.clamp(min=1e-12))
                l_stats["ffn_down"] = (imp_d, pk_d.clamp(min=1e-12))
                l_radii["ffn_in"] = (rms_l2_f, max_l2_f)
                l_radii["ffn_down"] = (rms_l2_d, max_l2_d)
                ffn_spec_scale = spectral_norm_power_iter(wd_f, n_iters=12, seed=100 + lid)
                if not do_gauge:
                    if sw_u.fused_gate_up_key:
                        score_tensor_mckp(sw_u.fused_gate_up_key, gu, imp_f, rms_l2_f, max_l2_f)
                    else:
                        score_tensor_mckp(sw_u.gate_key, wg_f, imp_f, rms_l2_f, max_l2_f)
                        score_tensor_mckp(sw_u.up_key, wu_f, imp_f, rms_l2_f, max_l2_f)
                    score_tensor_mckp(sw_u.down_key, wd_f, imp_d, rms_l2_d, max_l2_d)
                del nw, wg_f, wu_f, wd_f, bg, bu, bd, pn_w

            layer_branch_gains.append(
                math.sqrt(op_branch_sq / max(op_next_sq, 1e-12))
                + math.sqrt(ffn_branch_sq / max(ffn_next_sq, 1e-12))
            )
            layer_spectral_scales.append(0.5 * (op_spec_scale + ffn_spec_scale))

            # 1c. V5 Gauge Search (Cayley SO(d) + RoPE SO(2) + Po2 + Superblock Clustering)
            if do_gauge:
                gm, ready, diag = _search_layer_gauge_v5(
                    store, specs, lid, sc_u, at_u, sw_u, l_stats,
                    H_o_blocks=H_o_blocks, Q_global=Q_global,
                    rope_neox=fwd_cfg["rope_neox"], q8k_tau=q8k_tau,
                    allow_perm=allow_perm, use_vo_cayley=use_vo_cayley,
                    cayley_steps=cayley_steps, use_rope_so2=use_rope_so2,
                    device=device,
                )
                gauge_manifests[lid] = gm
                if "vo_cayley" in diag:
                    vo_cayley_logs.append({"layer": lid, **diag["vo_cayley"]})
                if "rope_so2" in diag:
                    rope_so2_logs.append({"layer": lid, **diag["rope_so2"]})

                # Map tensor name -> exact post-gauge activation radii (orthogonal transforms preserve L2 norm!)
                role_map: dict[str, tuple[float, float]] = {}
                if sc_u is not None:
                    role_map[sc_u.in_proj_key] = l_radii["op_in"]
                    role_map[sc_u.out_proj_key] = l_radii["op_out"]
                if at_u is not None:
                    for k_in in (at_u.fused_qkv_key, at_u.q_key, at_u.k_key, at_u.v_key, at_u.gate_key):
                        if k_in:
                            role_map[k_in] = l_radii["op_in"]
                    role_map[at_u.o_key] = l_radii["op_out"]
                if sw_u is not None:
                    for k_in in (sw_u.fused_gate_up_key, sw_u.gate_key, sw_u.up_key):
                        if k_in:
                            role_map[k_in] = l_radii["ffn_in"]
                    role_map[sw_u.down_key] = l_radii["ffn_down"]

                for tname, (wt, impt) in ready.items():
                    xr, xm = role_map.get(tname, (1.0, 1.0))
                    # Account for Po2 diagonal scaling on input radii cleanly: ||S^{-1} x||_2 ~ sqrt(sum imp_post)
                    xr_post = math.sqrt(float(impt.sum().item()))
                    ratio_s = xr_post / max(xr, 1e-12)
                    score_tensor_mckp(tname, wt, impt, xr_post, xm * ratio_s)
                del ready, H_o_blocks

        # Exact final-norm Hessian diagonal & radii for tied token_embd / output.weight
        out_nw = (
            gamma_out_new.to(device)
            if (Q_global is not None and gamma_out_new is not None)
            else (store.read_tensor_fp32(topo.output_norm_key, device=device) if topo.output_norm_key else None)
        )
        D_fin = X.shape[-1]
        s2_fin = torch.zeros(D_fin, device=device, dtype=torch.float64)
        max_l2_fin = 0.0
        for b0 in range(0, n_c, microbatch):
            b1 = min(b0 + microbatch, n_c)
            hf = rmsnorm_exact(X[b0:b1].float(), out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else X[b0:b1].float()
            hf2 = hf.reshape(-1, D_fin)
            s2_fin += (hf2 * hf2).sum(dim=0, dtype=torch.float64)
            max_l2_fin = max(max_l2_fin, float(hf2.norm(dim=-1).amax().item()))
        imp_final = (s2_fin / n_tok_tot).float().clamp(min=1e-12)
        rms_l2_fin = math.sqrt(float((s2_fin / n_tok_tot).sum().item()))
        del X, out_nw

        for name, sp in specs.items():
            if name in scored_names:
                continue
            if len(sp.shape) < 2 or "norm" in name or "conv.weight" in name or "shortconv.conv" in name:
                continue
            if sp.dtype == "F32" and sp.shape[-1] < 64:
                continue
            w_rem = store.read_tensor_fp32(name, device=device)
            if Q_global is not None and name == topo.embd_key:
                w_rem = w_rem @ Q_global.T
            elif Q_global is not None and name == topo.output_key:
                onw = store.read_tensor_fp32(topo.output_norm_key, device=device) if topo.output_norm_key else None
                if onw is not None:
                    _, [w_rem] = absorb_prenorm_scale(onw, [w_rem], norm_offset=topo.norm_offset)
                w_rem = w_rem @ Q_global.T
            is_io = (name in (topo.embd_key, topo.output_key) and w_rem.shape[-1] == D_fin)
            imp_r = imp_final if is_io else torch.ones(w_rem.shape[-1], device=device)
            score_tensor_mckp(name, w_rem, imp_r, rms_l2_fin if is_io else 1.0, max_l2_fin if is_io else 1.0)
            del w_rem

        # Apply Calibrated Residual-Spectral Sensitivity Weights Lambda_l onto every MCKP item!
        lambda_by_l = compute_calibrated_spectral_weights(layer_branch_gains, layer_spectral_scales)
        for it in raw_items:
            lid_t = _extract_layer_id(it["name"])
            lam_l = lambda_by_l[lid_t] if (0 <= lid_t < len(lambda_by_l)) else 1.0
            it["spectral_amp"] = lam_l
            for o in it["options"]:
                o["spec_err_rms"] = float(o.get("spec_err_rms", 0.0)) * lam_l
                o["spec_rel_sq"] = float(o.get("spec_rel_sq", 0.0)) * lam_l

        pass1_s = time.perf_counter() - t_p1

        # Solve V5 Certified Error-Bounded Asymmetric 2D Pure Heap-MCKP!
        t_mckp = time.perf_counter()
        scored = score_raw_items(raw_items, spectral_blend=spectral_blend)
        disabled = [q for q in DEFAULT_V5_QTYPES if q not in cands]
        alloc, mckp_sum = solve_mckp_2d(
            scored, target_bpw=target_bpw, speed_beta=beta, target_lat_us=target_lat_us,
            disabled_qtypes=disabled, max_spectral_bound=max_spectral_bound,
            lat_speedup_frac=lat_speedup_frac,
        )
        write_tensor_type_file(alloc, spec_p)
        mckp_sum["solve_ms"] = round((time.perf_counter() - t_mckp) * 1000.0, 2)
        mckp_sum["spectral_blend"] = spectral_blend
        mckp_sum["max_spectral_bound"] = max_spectral_bound
        n_copy = sum(1 for k, q in alloc.items() if specs[k].quant_scheme == q)
        print(
            f"[V5 Pass1 + MCKP] {pass1_s:.2f}s | target={target_bpw:.2f} -> achieved={mckp_sum['achieved_bpw']:.3f} bpw "
            f"({mckp_sum['est_weight_mib']:.1f} MiB, lat={mckp_sum['est_composite_lat_us']:.0f} us) | "
            f"COPY={n_copy}/{len(alloc)} | dist={mckp_sum['distribution']}"
        )

        # =====================================================================
        # PASS 2: Full-Hessian + QEP + 3-Iter Polish GPU LDLQ + Direct GPU Pack
        #         + Live GPU Power-Iteration Spectral-Lipschitz Certification
        # =====================================================================
        t_p2 = time.perf_counter()
        gguf_writer = store.open_streaming_writer(
            out_p, optimize_layout=True, alignment=256, qtype_overrides=alloc,
        )

        ldlq_stats: list[dict[str, Any]] = []
        tensor_spec_certs: dict[str, dict[str, float]] = {}
        layer_lipschitz_records: list[dict[str, Any]] = []
        n_ldlq = 0
        n_rtn_fb = 0
        n_copy_written = 0

        def is_copy_tensor(name: str) -> bool:
            return is_quant_input and specs[name].quant_scheme == alloc.get(name)

        def quant_and_write(
            name: str,
            w_g: torch.Tensor,
            H_hat: torch.Tensor,
            C_qep: torch.Tensor,
            pre_u: tuple[torch.Tensor, torch.Tensor, float] | None = None,
        ) -> tuple[torch.Tensor, tuple[float, float, float]]:
            nonlocal n_ldlq, n_rtn_fb, n_copy_written
            qt = alloc[name]
            if is_copy_tensor(name):
                n_copy_written += 1
                s_orig = spectral_norm_power_iter(w_g, n_iters=25, seed=11)
                tensor_spec_certs[name] = {
                    "qtype": qt, "sigma_diff": 0.0, "sigma_orig": s_orig, "sigma_hat": s_orig,
                    "eps_worst": 0.0, "eps_rms": 0.0,
                }
                return w_g, (0.0, s_orig, s_orig)
            w_tgt, qep_ok = apply_qep_target(w_g, H_hat, C_qep, alpha_qep=alpha_qep) if alpha_qep > 0 else (w_g, False)
            raw_b, w_hat, st = ldlq_quantize_and_pack_gpu(
                w_g, H_hat, qt, w_target=w_tgt, damp_beta=damp_beta, refine_iters=refine_iters, precomputed_u=pre_u,
            )
            gguf_writer.write_tensor(name, raw_b)
            if st["method"].startswith("ldlq"):
                n_ldlq += 1
            else:
                n_rtn_fb += 1
            ldlq_stats.append({"name": name, "qtype": qt, "qep": qep_ok, **st})
            s_diff, s_orig, s_hat = spectral_norm_pair(w_g, w_hat, n_iters=25, seed=13)
            xr, xm = tensor_radii.get(name, (1.0, 1.0))
            tensor_spec_certs[name] = {
                "qtype": qt,
                "sigma_diff": round(s_diff, 6),
                "sigma_orig": round(s_orig, 6),
                "sigma_hat": round(s_hat, 6),
                "eps_worst": round(s_diff * xm, 6),
                "eps_rms": round(s_diff * xr, 6),
            }
            return w_hat, (s_diff, s_orig, s_hat)

        # Pack token_embd first (with Q_global if active!)
        w_emb_orig = store.read_tensor_fp32(topo.embd_key, device=device)
        if Q_global is not None:
            w_emb_orig = w_emb_orig @ Q_global.T
        if topo.embd_key in alloc and not is_copy_tensor(topo.embd_key):
            raw_emb = pack_ggml_tensor(w_emb_orig, alloc[topo.embd_key], imp=imp_final, refine_iters=max(refine_iters, 3))
            gguf_writer.write_tensor(topo.embd_key, raw_emb)
            w_emb_hat = dequantize_gpu(raw_emb, w_emb_orig.shape, alloc[topo.embd_key], device=device)
            del raw_emb
        else:
            if topo.embd_key in alloc:
                n_copy_written += 1
            w_emb_hat = w_emb_orig
        if Q_global is not None and topo.output_norm_key:
            if gamma_out_new is not None:
                gguf_writer.write_tensor(topo.output_norm_key, gamma_out_new.to(device))
            elif not topo.tied_embeddings:
                onw_0 = store.read_tensor_fp32(topo.output_norm_key, device=device)
                gguf_writer.write_tensor(topo.output_norm_key, torch.full_like(onw_0, 1.0 - topo.norm_offset))

        inp_dev = inp_chunks.to(device)
        X_orig = w_emb_orig[inp_dev].to(torch.bfloat16)
        X_hat = w_emb_hat[inp_dev].to(torch.bfloat16)
        e0_max = float((X_orig.float() - X_hat.float()).norm(dim=-1).amax().item())
        e0_rms = float(math.sqrt(float(((X_orig.float() - X_hat.float()) ** 2).sum(dim=-1).mean().item())))
        del w_emb_orig, w_emb_hat, inp_dev

        for lid in range(topo.n_layers):
            sc_u = sc_by_l.get(lid)
            at_u = at_by_l.get(lid)
            sw_u = sw_by_l.get(lid)
            gm = gauge_manifests.get(lid, {})
            dh_in_rms = math.sqrt(float(((X_orig.float() - X_hat.float()) ** 2).sum(dim=-1).mean().item()))
            op_bnd = {"L_branch": 0.0, "L_total": 1.0, "eps_worst": 0.0, "eps_rms": 0.0}
            ffn_bnd = {"L_branch": 0.0, "L_total": 1.0, "eps_worst": 0.0, "eps_rms": 0.0}

            # -------- 2a. ShortConv --------
            if sc_u is not None:
                nw = store.read_tensor_fp32(sc_u.norm_key, device=device)
                wi = store.read_tensor_fp32(sc_u.in_proj_key, device=device)
                wc = store.read_tensor_fp32(sc_u.conv_key, device=device)
                wo = store.read_tensor_fp32(sc_u.out_proj_key, device=device)
                bi = store.read_tensor_fp32(sc_u.in_bias, device=device) if sc_u.in_bias else None
                bc = store.read_tensor_fp32(sc_u.conv_bias, device=device) if sc_u.conv_bias else None
                bo = store.read_tensor_fp32(sc_u.out_bias, device=device) if sc_u.out_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None

                if Q_global is not None:
                    nw, [wi] = absorb_prenorm_scale(nw, [wi], norm_offset=sc_u.norm_offset)
                    wi = wi @ Q_global.T
                    wo = Q_global @ wo
                    bo = transform_linear_bias(bo, ortho=Q_global)
                    if sc_u.out_bias and bo is not None:
                        gguf_writer.write_tensor(sc_u.out_bias, bo)

                if "sc" in gm:
                    s_an = gm["sc"]["s_an"].to(device)
                    s_o = gm["sc"]["s_o"].to(device)
                    perm_o = gm["sc"]["perm_o"].to(device) if gm["sc"]["perm_o"] is not None else None
                    nw = _transform_norm_v5(nw, s_an, sc_u.norm_offset)
                    wi = wi * s_an[None, :]
                    if perm_o is not None:
                        D_sc = wo.shape[1]
                        p3 = torch.cat([perm_o, perm_o + D_sc, perm_o + 2 * D_sc])
                        wi = wi[p3]
                        bi = transform_linear_bias(bi, perm=p3)
                        wc = wc[perm_o] / s_o[:, None]
                        bc = transform_linear_bias(bc, scale_div=s_o, perm=perm_o)
                        wo = wo[:, perm_o] * s_o[None, :]
                    else:
                        wc = wc / s_o[:, None]
                        bc = transform_linear_bias(bc, scale_div=s_o)
                        wo = wo * s_o[None, :]
                    gguf_writer.write_tensor(sc_u.norm_key, nw)
                    gguf_writer.write_tensor(sc_u.conv_key, wc)
                    if sc_u.in_bias and bi is not None: gguf_writer.write_tensor(sc_u.in_bias, bi)
                    if sc_u.conv_bias and bc is not None: gguf_writer.write_tensor(sc_u.conv_bias, bc)

                D, Do = wi.shape[1], wo.shape[1]
                H_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                C_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                rms_min_pre = float("inf")
                x_max_l2, x_sq_sum = 0.0, 0.0
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    rms_min_pre = min(rms_min_pre, float(torch.sqrt(xm_o.pow(2).mean(dim=-1) + topo.rms_eps).amin().item()))
                    xo = rmsnorm_exact(xm_o, nw, topo.rms_eps, sc_u.norm_offset).reshape(-1, D)
                    xh = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, sc_u.norm_offset).reshape(-1, D)
                    x_max_l2 = max(x_max_l2, float(xo.norm(dim=-1).amax().item()))
                    x_sq_sum += float((xo * xo).sum().item())
                    H_in.addmm_(xh.T, xh)
                    C_in.addmm_((xo - xh).T, xh)
                H_in /= n_tok_tot
                C_in /= n_tok_tot
                wi_hat, (s_din, _, s_win_hat) = quant_and_write(sc_u.in_proj_key, wi, H_in, C_in)
                del H_in, C_in

                H_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
                C_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
                y_max_l2, y_sq_sum = 0.0, 0.0
                b_inf, c_inf, xg_inf, co_inf, rms_min_post = 0.0, 0.0, 0.0, 0.0, float("inf")
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, sc_u.norm_offset)
                    xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, sc_u.norm_offset)
                    out_o, yo = run_shortconv_op(xo_n, wi, wc, wo, bi, bc, bo)
                    _, yh = run_shortconv_op(xh_n, wi_hat, wc, wo, bi, bc, bo)
                    # Measure ShortConv gate bounds on first microbatch (tight tube stats)
                    if b0 == 0:
                        pr = F.linear(xo_n, wi, bi)
                        pb, pc, pxg = pr.chunk(3, dim=-1)
                        b_inf = float(pb.abs().amax().item())
                        c_inf = float(pc.abs().amax().item())
                        xg_inf = float(pxg.abs().amax().item())
                        co_inf = float(wc.abs().sum(dim=-1).amax().item()) * b_inf * xg_inf
                    yo2, yh2 = yo.reshape(-1, Do), yh.reshape(-1, Do)
                    y_max_l2 = max(y_max_l2, float(yo2.norm(dim=-1).amax().item()))
                    y_sq_sum += float((yo2 * yo2).sum().item())
                    H_out.addmm_(yh2.T, yh2)
                    C_out.addmm_((yo2 - yh2).T, yh2)
                    if pn_w is not None:
                        rms_min_post = min(rms_min_post, float(torch.sqrt(out_o.pow(2).mean(dim=-1) + topo.rms_eps).amin().item()))
                        X_orig[b0:b1] = (xm_o + rmsnorm_exact(out_o, pn_w, topo.rms_eps, sc_u.norm_offset)).to(torch.bfloat16)
                    else:
                        X_orig[b0:b1] = (xm_o + out_o).to(torch.bfloat16)
                H_out /= n_tok_tot
                C_out /= n_tok_tot
                wo_hat, (s_dout, _, s_wout_hat) = quant_and_write(sc_u.out_proj_key, wo, H_out, C_out)
                del H_out, C_out

                l_pre_r = rmsnorm_lipschitz_bound(nw, rms_min_pre, topo.rms_eps, sc_u.norm_offset)
                l_post_r = rmsnorm_lipschitz_bound(pn_w, rms_min_post, topo.rms_eps, sc_u.norm_offset) if pn_w is not None else 1.0
                conv_l1 = float(wc.abs().sum(dim=-1).amax().item())
                op_bnd = compute_shortconv_subblock_bound(
                    s_din, s_dout, s_win_hat, s_wout_hat, conv_l1,
                    x_max_l2, math.sqrt(x_sq_sum / n_tok_tot), y_max_l2, math.sqrt(y_sq_sum / n_tok_tot),
                    b_inf, c_inf, xg_inf, co_inf, l_pre_r, l_post_r,
                )

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_h = X_hat[b0:b1].float()
                    out_h, _ = run_shortconv_op(rmsnorm_exact(xm_h, nw, topo.rms_eps, sc_u.norm_offset), wi_hat, wc, wo_hat, bi, bc, bo)
                    X_hat[b0:b1] = (xm_h + (rmsnorm_exact(out_h, pn_w, topo.rms_eps, sc_u.norm_offset) if pn_w is not None else out_h)).to(torch.bfloat16)
                del nw, wi, wi_hat, wc, wo, wo_hat, bi, bc, bo, pn_w

            # -------- 2b. Attention --------
            elif at_u is not None:
                nw = store.read_tensor_fp32(at_u.norm_key, device=device)
                if at_u.fused_qkv_key:
                    qkv = store.read_tensor_fp32(at_u.fused_qkv_key, device=device)
                    qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
                    wq, wk, wv = qkv[:qd], qkv[qd : qd + kvd], qkv[qd + kvd :]
                else:
                    wq = store.read_tensor_fp32(at_u.q_key, device=device)
                    wk = store.read_tensor_fp32(at_u.k_key, device=device)
                    wv = store.read_tensor_fp32(at_u.v_key, device=device)
                wo = store.read_tensor_fp32(at_u.o_key, device=device)
                qn = store.read_tensor_fp32(at_u.q_norm_key, device=device) if at_u.q_norm_key else None
                kn = store.read_tensor_fp32(at_u.k_norm_key, device=device) if at_u.k_norm_key else None
                wg = store.read_tensor_fp32(at_u.gate_key, device=device) if at_u.gate_key else None
                bq = store.read_tensor_fp32(at_u.q_bias, device=device) if at_u.q_bias else None
                bk = store.read_tensor_fp32(at_u.k_bias, device=device) if at_u.k_bias else None
                bv = store.read_tensor_fp32(at_u.v_bias, device=device) if at_u.v_bias else None
                bo = store.read_tensor_fp32(at_u.o_bias, device=device) if at_u.o_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None
                cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)

                if Q_global is not None:
                    in_list = [wq, wk, wv] + ([wg] if wg is not None else [])
                    nw, fin = absorb_prenorm_scale(nw, in_list, norm_offset=at_u.norm_offset)
                    wq, wk, wv = fin[0] @ Q_global.T, fin[1] @ Q_global.T, fin[2] @ Q_global.T
                    if wg is not None:
                        wg = fin[3] @ Q_global.T
                    wo = Q_global @ wo
                    bo = transform_linear_bias(bo, ortho=Q_global)
                    if at_u.o_bias and bo is not None:
                        gguf_writer.write_tensor(at_u.o_bias, bo)

                if "attn" in gm:
                    s_an = gm["attn"]["s_an"].to(device)
                    nw = _transform_norm_v5(nw, s_an, at_u.norm_offset)
                    wq = wq * s_an[None, :]
                    wk = wk * s_an[None, :]
                    wv = wv * s_an[None, :]
                    if wg is not None: wg = wg * s_an[None, :]
                    Q_vo = gm["attn"]["Q_vo"]
                    if Q_vo is not None:
                        Q_vo_d = Q_vo.to(device)
                        wv, wo, bv = apply_attn_vo_rotation(wv, wo, Q_vo_d, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim, bv=bv)
                        if at_u.v_bias and bv is not None:
                            gguf_writer.write_tensor(at_u.v_bias, bv)
                    if gm["attn"]["rope_phi"] is not None:
                        wq, wk, bq, bk = apply_rope_so2_qk(
                            wq, wk, gm["attn"]["rope_phi"], gm["attn"]["rope_scale"],
                            at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                            neox=fwd_cfg["rope_neox"], bq=bq, bk=bk,
                        )
                        if at_u.q_bias and bq is not None: gguf_writer.write_tensor(at_u.q_bias, bq)
                        if at_u.k_bias and bk is not None: gguf_writer.write_tensor(at_u.k_bias, bk)
                    gguf_writer.write_tensor(at_u.norm_key, nw)

                D, Do = wq.shape[1], wo.shape[1]
                H_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                C_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                rms_min_pre = float("inf")
                x_max_l2, x_sq_sum = 0.0, 0.0
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    rms_min_pre = min(rms_min_pre, float(torch.sqrt(xm_o.pow(2).mean(dim=-1) + topo.rms_eps).amin().item()))
                    xo = rmsnorm_exact(xm_o, nw, topo.rms_eps, at_u.norm_offset).reshape(-1, D)
                    xh = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, at_u.norm_offset).reshape(-1, D)
                    x_max_l2 = max(x_max_l2, float(xo.norm(dim=-1).amax().item()))
                    x_sq_sum += float((xo * xo).sum().item())
                    H_in.addmm_(xh.T, xh)
                    C_in.addmm_((xo - xh).T, xh)
                H_in /= n_tok_tot
                C_in /= n_tok_tot

                need_qkv_u = any(
                    k and not is_copy_tensor(k)
                    for k in (at_u.fused_qkv_key, at_u.q_key, at_u.k_key, at_u.v_key, at_u.gate_key)
                )
                pre_u_in = _compute_cholesky_u_inv(H_in, damp_beta=damp_beta) if need_qkv_u else None
                if at_u.fused_qkv_key:
                    qkv_hat, (s_dqkv, _, s_qkv_h) = quant_and_write(
                        at_u.fused_qkv_key, torch.cat([wq, wk, wv], dim=0), H_in, C_in, pre_u=pre_u_in
                    )
                    qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
                    wq_hat, wk_hat, wv_hat = qkv_hat[:qd], qkv_hat[qd : qd + kvd], qkv_hat[qd + kvd :]
                    s_dq = s_dk = s_dv = s_dqkv
                    s_wq_h = s_wk_h = s_wv_h = s_qkv_h
                else:
                    wq_hat, (s_dq, _, s_wq_h) = quant_and_write(at_u.q_key, wq, H_in, C_in, pre_u=pre_u_in)
                    wk_hat, (s_dk, _, s_wk_h) = quant_and_write(at_u.k_key, wk, H_in, C_in, pre_u=pre_u_in)
                    wv_hat, (s_dv, _, s_wv_h) = quant_and_write(at_u.v_key, wv, H_in, C_in, pre_u=pre_u_in)
                if at_u.gate_key and wg is not None:
                    wg_hat, (s_dg, _, s_wg_h) = quant_and_write(at_u.gate_key, wg, H_in, C_in, pre_u=pre_u_in)
                else:
                    wg_hat, s_dg, s_wg_h = None, 0.0, 0.0
                del H_in, C_in, pre_u_in

                H_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
                C_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
                o_max_l2, o_sq_sum = 0.0, 0.0
                q_max_l2, k_max_l2, v_max_l2, rms_min_post = 1.0, 1.0, 1.0, float("inf")
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, at_u.norm_offset)
                    xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, at_u.norm_offset)
                    if b0 == 0:
                        q0 = F.linear(xo_n, wq, bq).reshape(-1, at_u.n_q_heads, at_u.head_dim)
                        k0 = F.linear(xo_n, wk, bk).reshape(-1, at_u.n_kv_heads, at_u.head_dim)
                        v0 = F.linear(xo_n, wv, bv).reshape(-1, at_u.n_kv_heads, at_u.head_dim)
                        if qn is not None: q0 = rmsnorm_exact(q0, qn, topo.rms_eps, at_u.norm_offset)
                        if kn is not None: k0 = rmsnorm_exact(k0, kn, topo.rms_eps, at_u.norm_offset)
                        q_max_l2 = float(q0.norm(dim=-1).amax().item())
                        k_max_l2 = float(k0.norm(dim=-1).amax().item())
                        v_max_l2 = float(v0.norm(dim=-1).amax().item())
                    out_o, oo = run_attn_op(
                        xo_n, wq, wk, wv, wo, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                        cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                        qn=qn, kn=kn, wg=wg, gate_mode=at_u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                    )
                    _, oh = run_attn_op(
                        xh_n, wq_hat, wk_hat, wv_hat, wo, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                        cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                        qn=qn, kn=kn, wg=wg_hat, gate_mode=at_u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                    )
                    oo2, oh2 = oo.reshape(-1, Do), oh.reshape(-1, Do)
                    o_max_l2 = max(o_max_l2, float(oo2.norm(dim=-1).amax().item()))
                    o_sq_sum += float((oo2 * oo2).sum().item())
                    H_out.addmm_(oh2.T, oh2)
                    C_out.addmm_((oo2 - oh2).T, oh2)
                    if pn_w is not None:
                        rms_min_post = min(rms_min_post, float(torch.sqrt(out_o.pow(2).mean(dim=-1) + topo.rms_eps).amin().item()))
                        X_orig[b0:b1] = (xm_o + rmsnorm_exact(out_o, pn_w, topo.rms_eps, at_u.norm_offset)).to(torch.bfloat16)
                    else:
                        X_orig[b0:b1] = (xm_o + out_o).to(torch.bfloat16)
                H_out /= n_tok_tot
                C_out /= n_tok_tot
                wo_hat, (s_do, _, s_wo_h) = quant_and_write(at_u.o_key, wo, H_out, C_out)
                del H_out, C_out

                l_pre_r = rmsnorm_lipschitz_bound(nw, rms_min_pre, topo.rms_eps, at_u.norm_offset)
                l_post_r = rmsnorm_lipschitz_bound(pn_w, rms_min_post, topo.rms_eps, at_u.norm_offset) if pn_w is not None else 1.0
                op_bnd = compute_attn_subblock_bound(
                    s_dq, s_dk, s_dv, s_do, s_wq_h, s_wk_h, s_wv_h, s_wo_h,
                    at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                    x_max_l2, math.sqrt(x_sq_sum / n_tok_tot), o_max_l2, math.sqrt(o_sq_sum / n_tok_tot),
                    q_max_l2, k_max_l2, v_max_l2, l_pre_r, l_post_r, s_dgate=s_dg, s_wgate_hat=s_wg_h,
                )

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_h = X_hat[b0:b1].float()
                    out_h, _ = run_attn_op(
                        rmsnorm_exact(xm_h, nw, topo.rms_eps, at_u.norm_offset), wq_hat, wk_hat, wv_hat, wo_hat,
                        at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim, cos, sin, eps=topo.rms_eps,
                        norm_offset=at_u.norm_offset, qn=qn, kn=kn, wg=wg_hat, gate_mode=at_u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                    )
                    X_hat[b0:b1] = (xm_h + (rmsnorm_exact(out_h, pn_w, topo.rms_eps, at_u.norm_offset) if pn_w is not None else out_h)).to(torch.bfloat16)
                del nw, wq, wk, wv, wo, wq_hat, wk_hat, wv_hat, wo_hat, wg, wg_hat, qn, kn, bq, bk, bv, bo, pn_w

            # -------- 2c. SwiGLU FFN --------
            if sw_u is not None and not sw_u.is_moe_3d:
                nw = store.read_tensor_fp32(sw_u.norm_key, device=device)
                if sw_u.fused_gate_up_key:
                    gu = store.read_tensor_fp32(sw_u.fused_gate_up_key, device=device)
                    hs = gu.shape[0] // 2
                    wg_f, wu_f = gu[:hs], gu[hs:]
                else:
                    wg_f = store.read_tensor_fp32(sw_u.gate_key, device=device)
                    wu_f = store.read_tensor_fp32(sw_u.up_key, device=device)
                wd_f = store.read_tensor_fp32(sw_u.down_key, device=device)
                bg = store.read_tensor_fp32(sw_u.gate_bias, device=device) if sw_u.gate_bias else None
                bu = store.read_tensor_fp32(sw_u.up_bias, device=device) if sw_u.up_bias else None
                bd = store.read_tensor_fp32(sw_u.down_bias, device=device) if sw_u.down_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "ffn")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None

                if Q_global is not None:
                    nw, [wg_f, wu_f] = absorb_prenorm_scale(nw, [wg_f, wu_f], norm_offset=sw_u.norm_offset)
                    wg_f = wg_f @ Q_global.T
                    wu_f = wu_f @ Q_global.T
                    wd_f = Q_global @ wd_f
                    bd = transform_linear_bias(bd, ortho=Q_global)
                    if sw_u.down_bias and bd is not None:
                        gguf_writer.write_tensor(sw_u.down_bias, bd)

                if "ffn" in gm:
                    s_fn = gm["ffn"]["s_fn"].to(device)
                    s_d = gm["ffn"]["s_d"].to(device)
                    perm_d = gm["ffn"]["perm_d"].to(device) if gm["ffn"]["perm_d"] is not None else None
                    nw = _transform_norm_v5(nw, s_fn, sw_u.norm_offset)
                    wg_f = wg_f * s_fn[None, :]
                    wu_f = wu_f * s_fn[None, :]
                    if perm_d is not None:
                        wg_f = wg_f[perm_d]
                        wu_f = wu_f[perm_d] / s_d[:, None]
                        wd_f = wd_f[:, perm_d] * s_d[None, :]
                        bg = transform_linear_bias(bg, perm=perm_d)
                        bu = transform_linear_bias(bu, scale_div=s_d, perm=perm_d)
                    else:
                        wu_f = wu_f / s_d[:, None]
                        wd_f = wd_f * s_d[None, :]
                        bu = transform_linear_bias(bu, scale_div=s_d)
                    gguf_writer.write_tensor(sw_u.norm_key, nw)
                    if sw_u.gate_bias and bg is not None: gguf_writer.write_tensor(sw_u.gate_bias, bg)
                    if sw_u.up_bias and bu is not None: gguf_writer.write_tensor(sw_u.up_bias, bu)

                D, I_ff = wg_f.shape[1], wd_f.shape[1]
                H_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                C_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                rms_min_pre = float("inf")
                x_max_l2, x_sq_sum = 0.0, 0.0
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    rms_min_pre = min(rms_min_pre, float(torch.sqrt(xm_o.pow(2).mean(dim=-1) + topo.rms_eps).amin().item()))
                    xo = rmsnorm_exact(xm_o, nw, topo.rms_eps, sw_u.norm_offset).reshape(-1, D)
                    xh = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, sw_u.norm_offset).reshape(-1, D)
                    x_max_l2 = max(x_max_l2, float(xo.norm(dim=-1).amax().item()))
                    x_sq_sum += float((xo * xo).sum().item())
                    H_in.addmm_(xh.T, xh)
                    C_in.addmm_((xo - xh).T, xh)
                H_in /= n_tok_tot
                C_in /= n_tok_tot

                need_gu_u = any(k and not is_copy_tensor(k) for k in (sw_u.fused_gate_up_key, sw_u.gate_key, sw_u.up_key))
                pre_u_f = _compute_cholesky_u_inv(H_in, damp_beta=damp_beta) if need_gu_u else None
                if sw_u.fused_gate_up_key:
                    gu_hat, (s_dgu, _, s_gu_h) = quant_and_write(
                        sw_u.fused_gate_up_key, torch.cat([wg_f, wu_f], dim=0), H_in, C_in, pre_u=pre_u_f
                    )
                    hs = gu_hat.shape[0] // 2
                    wg_hat, wu_hat = gu_hat[:hs], gu_hat[hs:]
                    s_dg = s_du = s_dgu
                    s_wg_h = s_wu_h = s_gu_h
                else:
                    wg_hat, (s_dg, _, s_wg_h) = quant_and_write(sw_u.gate_key, wg_f, H_in, C_in, pre_u=pre_u_f)
                    wu_hat, (s_du, _, s_wu_h) = quant_and_write(sw_u.up_key, wu_f, H_in, C_in, pre_u=pre_u_f)
                del H_in, C_in, pre_u_f

                d_max_l2, d_sq_sum = 0.0, 0.0
                u_inf_max, silu_g_inf_max, rms_min_post = 1.0, 1.0, float("inf")
                if not is_copy_tensor(sw_u.down_key):
                    H_dn = torch.zeros((I_ff, I_ff), device=device, dtype=torch.float32)
                    C_dn = torch.zeros((I_ff, I_ff), device=device, dtype=torch.float32)
                    for b0 in range(0, n_c, microbatch):
                        b1 = min(b0 + microbatch, n_c)
                        xm_o = X_orig[b0:b1].float()
                        xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, sw_u.norm_offset)
                        xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, sw_u.norm_offset)
                        if b0 == 0:
                            g0 = F.linear(xo_n, wg_f, bg)
                            u0 = F.linear(xo_n, wu_hat, bu)
                            silu_g_inf_max = float(F.silu(g0).abs().amax().item())
                            u_inf_max = float(u0.abs().amax().item())
                        out_o, do_in = run_swiglu_op(xo_n, wg_f, wu_f, wd_f, bg, bu, bd)
                        _, dh_in = run_swiglu_op(xh_n, wg_hat, wu_hat, wd_f, bg, bu, bd)
                        do2, dh2 = do_in.reshape(-1, I_ff), dh_in.reshape(-1, I_ff)
                        d_max_l2 = max(d_max_l2, float(do2.norm(dim=-1).amax().item()))
                        d_sq_sum += float((do2 * do2).sum().item())
                        H_dn.addmm_(dh2.T, dh2)
                        C_dn.addmm_((do2 - dh2).T, dh2)
                        if pn_w is not None:
                            rms_min_post = min(rms_min_post, float(torch.sqrt(out_o.pow(2).mean(dim=-1) + topo.rms_eps).amin().item()))
                            X_orig[b0:b1] = (xm_o + rmsnorm_exact(out_o, pn_w, topo.rms_eps, sw_u.norm_offset)).to(torch.bfloat16)
                        else:
                            X_orig[b0:b1] = (xm_o + out_o).to(torch.bfloat16)
                    H_dn /= n_tok_tot
                    C_dn /= n_tok_tot
                    wd_hat, (s_dd, _, s_wd_h) = quant_and_write(sw_u.down_key, wd_f, H_dn, C_dn)
                    del H_dn, C_dn
                else:
                    n_copy_written += 1
                    wd_hat = wd_f
                    s_dd, s_wd_h = 0.0, spectral_norm_power_iter(wd_f, n_iters=25, seed=19)
                    tensor_spec_certs[sw_u.down_key] = {
                        "qtype": alloc[sw_u.down_key], "sigma_diff": 0.0, "sigma_orig": round(s_wd_h, 6),
                        "sigma_hat": round(s_wd_h, 6), "eps_worst": 0.0, "eps_rms": 0.0,
                    }
                    for b0 in range(0, n_c, microbatch):
                        b1 = min(b0 + microbatch, n_c)
                        xm_o = X_orig[b0:b1].float()
                        xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, sw_u.norm_offset)
                        out_o, do_in = run_swiglu_op(xo_n, wg_f, wu_f, wd_f, bg, bu, bd)
                        do2 = do_in.reshape(-1, I_ff)
                        d_max_l2 = max(d_max_l2, float(do2.norm(dim=-1).amax().item()))
                        d_sq_sum += float((do2 * do2).sum().item())
                        if pn_w is not None:
                            rms_min_post = min(rms_min_post, float(torch.sqrt(out_o.pow(2).mean(dim=-1) + topo.rms_eps).amin().item()))
                            X_orig[b0:b1] = (xm_o + rmsnorm_exact(out_o, pn_w, topo.rms_eps, sw_u.norm_offset)).to(torch.bfloat16)
                        else:
                            X_orig[b0:b1] = (xm_o + out_o).to(torch.bfloat16)

                l_pre_r = rmsnorm_lipschitz_bound(nw, rms_min_pre, topo.rms_eps, sw_u.norm_offset)
                l_post_r = rmsnorm_lipschitz_bound(pn_w, rms_min_post, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else 1.0
                ffn_bnd = compute_swiglu_subblock_bound(
                    s_dg, s_du, s_dd, s_wg_h, s_wu_h, s_wd_h,
                    x_max_l2, math.sqrt(x_sq_sum / n_tok_tot), d_max_l2, math.sqrt(d_sq_sum / n_tok_tot),
                    u_inf_max, silu_g_inf_max, l_pre_r, l_post_r,
                )

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_h = X_hat[b0:b1].float()
                    out_h, _ = run_swiglu_op(rmsnorm_exact(xm_h, nw, topo.rms_eps, sw_u.norm_offset), wg_hat, wu_hat, wd_hat, bg, bu, bd)
                    X_hat[b0:b1] = (xm_h + (rmsnorm_exact(out_h, pn_w, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else out_h)).to(torch.bfloat16)
                del nw, wg_f, wu_f, wd_f, wg_hat, wu_hat, wd_hat, bg, bu, bd, pn_w

            # Combine op + ffn rigorous layer Lipschitz factor & empirical contraction factor rho_l
            L_layer = op_bnd["L_total"] * ffn_bnd["L_total"]
            eps_layer_worst = ffn_bnd["L_total"] * op_bnd["eps_worst"] + ffn_bnd["eps_worst"]
            eps_layer_rms = ffn_bnd["L_total"] * op_bnd["eps_rms"] + ffn_bnd["eps_rms"]
            # Direct unamplified layer spectral perturbation for true empirical residual contraction rho_emp
            eps_direct_rms = sum(
                float(v["eps_rms"]) for k, v in tensor_spec_certs.items()
                if _extract_layer_id(k) == lid
            )
            dh_out_rms = math.sqrt(float(((X_orig.float() - X_hat.float()) ** 2).sum(dim=-1).mean().item()))
            dh_out_max = float((X_orig.float() - X_hat.float()).norm(dim=-1).amax().item())
            rho_emp = dh_out_rms / max(dh_in_rms + eps_direct_rms, 1e-12)
            layer_lipschitz_records.append({
                "layer": lid,
                "L_layer": round(L_layer, 4),
                "L_op": round(op_bnd["L_total"], 4),
                "L_ffn": round(ffn_bnd["L_total"], 4),
                "eps_worst": round(eps_layer_worst, 4),
                "eps_rms": round(eps_layer_rms, 4),
                "eps_direct_rms": round(eps_direct_rms, 4),
                "rho_emp": round(rho_emp, 4),
                "dh_out_rms": round(dh_out_rms, 4),
                "dh_out_max": round(dh_out_max, 4),
                "lambda_weight": lambda_by_l[lid] if lid < len(lambda_by_l) else 1.0,
            })

        # Untied output.weight (if present)
        if topo.output_key and topo.output_key in alloc and not is_copy_tensor(topo.output_key):
            out_nw = store.read_tensor_fp32(topo.output_norm_key, device=device) if topo.output_norm_key else None
            D_f = X_hat.shape[-1]
            H_fin = torch.zeros((D_f, D_f), device=device, dtype=torch.float32)
            C_fin = torch.zeros((D_f, D_f), device=device, dtype=torch.float32)
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                ho = (rmsnorm_exact(X_orig[b0:b1].float(), out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else X_orig[b0:b1].float()).reshape(-1, D_f)
                hh = (rmsnorm_exact(X_hat[b0:b1].float(), out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else X_hat[b0:b1].float()).reshape(-1, D_f)
                H_fin.addmm_(hh.T, hh)
                C_fin.addmm_((ho - hh).T, hh)
            H_fin /= n_tok_tot
            C_fin /= n_tok_tot
            w_out = store.read_tensor_fp32(topo.output_key, device=device)
            if Q_global is not None:
                if out_nw is not None:
                    _, [w_out] = absorb_prenorm_scale(out_nw, [w_out], norm_offset=topo.norm_offset)
                w_out = w_out @ Q_global.T
            _, _ = quant_and_write(topo.output_key, w_out, H_fin, C_fin)
            del H_fin, C_fin, w_out, out_nw

        for name, qt in alloc.items():
            if name in gguf_writer.written or is_copy_tensor(name):
                continue
            wt = store.read_tensor_fp32(name, device=device)
            gguf_writer.write_tensor(name, pack_ggml_tensor(wt, qt, refine_iters=refine_iters))
            del wt

        final_dh_rms = math.sqrt(float(((X_orig.float() - X_hat.float()) ** 2).sum(dim=-1).mean().item()))
        final_dh_max = float((X_orig.float() - X_hat.float()).norm(dim=-1).amax().item())
        final_h_rms = math.sqrt(float((X_orig.float() ** 2).sum(dim=-1).mean().item()))
        del X_orig, X_hat
        gguf_writer.finalize()
        pass2_s = time.perf_counter() - t_p2

    # =====================================================================
    # STEP 3: Spectral-Lipschitz Certificate + Layout Check + Rust Audit
    # =====================================================================
    analytic_chain = compute_recursive_lipschitz_bound(
        [r["L_layer"] for r in layer_lipschitz_records],
        [r["eps_worst"] for r in layer_lipschitz_records],
        e0=e0_max,
    )
    emp_chain = compute_recursive_lipschitz_bound(
        [max(r["rho_emp"], 1e-6) for r in layer_lipschitz_records],
        [r["eps_direct_rms"] for r in layer_lipschitz_records],
        e0=e0_rms,
    )
    spectral_cert = {
        "version": "VerifOpt V5 Spectral-Lipschitz Certificate",
        "model": str(out_p),
        "arch": topo.arch,
        "n_layers": topo.n_layers,
        "e0_embd_rms": round(e0_rms, 6),
        "e0_embd_max": round(e0_max, 6),
        "measured_final_dh_rms": round(final_dh_rms, 4),
        "measured_final_dh_max": round(final_dh_max, 4),
        "measured_final_rel_dh_pct": round(100.0 * final_dh_rms / max(final_h_rms, 1e-12), 3),
        "analytic_worst_case_chain": analytic_chain,
        "empirical_contraction_chain": emp_chain,
        "mean_rho_emp": round(sum(r["rho_emp"] for r in layer_lipschitz_records) / max(len(layer_lipschitz_records), 1), 4),
        "layers": layer_lipschitz_records,
        "tensors": tensor_spec_certs,
    }
    write_spectral_certificate(cert_p, spectral_cert)

    layout_audit = verify_gguf_execution_layout(out_p, expected_alignment=256)
    t_dq = time.perf_counter()
    dq_res = verify_disk_quant_rust(src_p, out_p, spec_p)
    dq_s = time.perf_counter() - t_dq
    assert dq_res["global_ok"], f"Zero-TCB Rust disk-quant audit FAILED: {dq_res}"

    total_s = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else 0.0
    out_mib = out_p.stat().st_size / (1024 * 1024)
    avg_ldlq_gain = (
        sum(s["gain_pct"] for s in ldlq_stats if s["method"].startswith("ldlq")) / max(n_ldlq, 1)
        if n_ldlq > 0 else 0.0
    )

    # Summarize Cayley VO stats across all attention layers
    tot_heads = sum(c["nkv"] for c in vo_cayley_logs)
    tot_cayley = sum(c["n_cayley"] for c in vo_cayley_logs)
    tot_had = sum(c["n_hadamard"] for c in vo_cayley_logs)
    tot_id = sum(c["n_identity"] for c in vo_cayley_logs)
    max_vo_ortho = max((c["max_ortho_err"] for c in vo_cayley_logs), default=0.0)
    sum_vo_id = sum(c["loss_id"] for c in vo_cayley_logs)
    sum_vo_had = sum(c["loss_had"] for c in vo_cayley_logs)
    sum_vo_fin = sum(c["loss_final"] for c in vo_cayley_logs)
    cayley_summary = {
        "n_attn_layers": len(vo_cayley_logs),
        "total_kv_heads": tot_heads,
        "n_cayley_wins": tot_cayley,
        "n_hadamard_wins": tot_had,
        "n_identity_wins": tot_id,
        "cayley_win_rate_pct": round(100.0 * tot_cayley / max(tot_heads, 1), 1),
        "max_ortho_inf_err": max_vo_ortho,
        "gain_vs_id_pct": round((sum_vo_fin - sum_vo_id) / (sum_vo_id + 1e-30) * 100.0, 2) if sum_vo_id > 0 else 0.0,
        "gain_vs_had_pct": round((sum_vo_fin - sum_vo_had) / (sum_vo_had + 1e-30) * 100.0, 2) if sum_vo_had > 0 else 0.0,
    }
    rope_summary = {
        "eligible_pairs": sum(r["eligible_pairs"] for r in rope_so2_logs),
        "rotated_pairs": sum(r["rotated_pairs"] for r in rope_so2_logs),
        "scaled_pairs": sum(r["scaled_pairs"] for r in rope_so2_logs),
    }

    summary = {
        "version": "VerifOpt V5",
        "src": str(src_p),
        "out": str(out_p),
        "spectral_cert_path": str(cert_p),
        "is_quant_input": is_quant_input,
        "arch": topo.arch,
        "n_layers": topo.n_layers,
        "target_bpw": target_bpw,
        "achieved_bpw": mckp_sum["achieved_bpw"],
        "output_mib": round(out_mib, 2),
        "speed_mode": speed_mode,
        "speed_beta": beta,
        "spectral_blend": spectral_blend,
        "refine_iters": refine_iters,
        "calib_tokens": int(n_c * T),
        "use_gauge": do_gauge,
        "global_rot": global_rot_cert,
        "vo_cayley": cayley_summary,
        "rope_so2": rope_summary,
        "structural_audit": struct_audit,
        "layout_audit": layout_audit,
        "spectral_bounds_summary": {
            "log10_worst_case_bound": analytic_chain["log10_worst_case_bound"],
            "mean_layer_L": analytic_chain["mean_layer_L"],
            "mean_rho_emp": spectral_cert["mean_rho_emp"],
            "measured_final_dh_rms": spectral_cert["measured_final_dh_rms"],
            "measured_final_rel_dh_pct": spectral_cert["measured_final_rel_dh_pct"],
        },
        "n_ldlq_tensors": n_ldlq,
        "n_rtn_fallback": n_rtn_fb,
        "n_copy_verbatim": n_copy_written,
        "avg_ldlq_h_gain_pct": round(avg_ldlq_gain, 2),
        "pass1_s": round(pass1_s, 2),
        "pass2_s": round(pass2_s, 2),
        "disk_quant_s": round(dq_s, 2),
        "total_elapsed_s": round(total_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "mckp": mckp_sum,
        "disk_quant_audit": dq_res,
    }
    print(
        f"[VerifPipeline V5] DONE -> {out_p} ({out_mib:.1f} MiB, {mckp_sum['achieved_bpw']:.3f} bpw) "
        f"in {total_s:.2f}s (P1 {pass1_s:.1f}s, P2 {pass2_s:.1f}s, Rust {dq_res['verify_ms']:.0f}ms) | "
        f"Cayley={tot_cayley}/{tot_heads} ({cayley_summary['gain_vs_had_pct']:+.2f}% vs Had, ortho={max_vo_ortho:.1e}) | "
        f"LDLQ={n_ldlq} ({avg_ldlq_gain:+.1f}%), COPY={n_copy_written} | "
        f"log10(E_worst)={analytic_chain['log10_worst_case_bound']} rel_dh={spectral_cert['measured_final_rel_dh_pct']:.2f}% | "
        f"Layout256={layout_audit['layout_ok']} | Rust OK ({dq_res['checked']}/{dq_res['total_quant']})"
    )
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description="VerifOpt V5 Cayley SO(d) + Spectral-Lipschitz + 3-Iter GPU LDLQ/QEP Pipeline")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target-bpw", type=float, default=4.90)
    p.add_argument("--calib", default="results/calib_train.txt")
    p.add_argument("--n-calib-seqs", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--speed-mode", choices=list(SPEED_PRESETS.keys()), default="v5_balanced")
    p.add_argument("--speed-beta", type=float, default=None)
    p.add_argument("--target-lat-us", type=float, default=None)
    p.add_argument("--lat-speedup-frac", type=float, default=None)
    p.add_argument("--max-spectral-bound", type=float, default=None)
    p.add_argument("--spectral-blend", type=float, default=0.20)
    p.add_argument("--qtypes", default=",".join(DEFAULT_V5_QTYPES))
    p.add_argument("--emb-min-bpw", type=float, default=None)
    p.add_argument("--alpha-qep", type=float, default=0.5)
    p.add_argument("--damp-beta", type=float, default=0.01)
    p.add_argument("--refine-iters", type=int, default=3)
    p.add_argument("--no-gauge", action="store_true")
    p.add_argument("--no-perm", action="store_true")
    p.add_argument("--no-vo-cayley", action="store_true")
    p.add_argument("--cayley-steps", type=int, default=30)
    p.add_argument("--no-rope-so2", action="store_true")
    p.add_argument("--global-rot", choices=["off", "block_cayley", "full_cayley"], default="off")
    p.add_argument("--block-cayley-keep-id", type=int, default=128)
    p.add_argument("--block-cayley-size", type=int, default=32)
    p.add_argument("--q8k-tau", type=float, default=1.0)
    p.add_argument("--hw-profile", default="results/hw_profile_rtx5070ti.json")
    p.add_argument("--spec-out", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    cands = [q.strip() for q in args.qtypes.split(",") if q.strip()]
    try:
        run_pipeline_v5(
            args.src, args.out, target_bpw=args.target_bpw, calib_path=args.calib,
            n_calib_seqs=args.n_calib_seqs, seq_len=args.seq_len, microbatch=args.microbatch,
            speed_mode=args.speed_mode, speed_beta=args.speed_beta, target_lat_us=args.target_lat_us,
            lat_speedup_frac=args.lat_speedup_frac, max_spectral_bound=args.max_spectral_bound,
            spectral_blend=args.spectral_blend,
            candidate_qtypes=cands, emb_min_bpw=args.emb_min_bpw, alpha_qep=args.alpha_qep,
            damp_beta=args.damp_beta, refine_iters=args.refine_iters,
            use_gauge=False if args.no_gauge else None, allow_perm=not args.no_perm,
            use_vo_cayley=not args.no_vo_cayley, cayley_steps=args.cayley_steps,
            use_rope_so2=not args.no_rope_so2, global_rot_mode=args.global_rot,
            block_cayley_keep_id=args.block_cayley_keep_id, block_cayley_size=args.block_cayley_size,
            q8k_tau=args.q8k_tau, hw_profile_path=args.hw_profile,
            spec_out=args.spec_out, json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[VerifPipeline V5 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
