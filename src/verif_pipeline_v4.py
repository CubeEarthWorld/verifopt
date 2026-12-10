"""
VerifOpt V4 — Single-Process Streaming Direct GPU-Packed Pipeline (`verif_pipeline_v4.py`).

Eliminates CPU `llama-quantize.exe` AND intermediate 3.5-5.1 GB BF16 disk writes completely!
  - Pass 1 (Read-Only Streaming): Calibrate exact per-layer input variance & peaks + tied `token_embd`
    final-norm Hessian, run V3 Gauge search (BF16/F16) or DPI-safe COPY evaluation (quantized GGUF),
    and solve 2D Pure Heap-MCKP using calibrated RTX 5070 Ti `hw_profile_rtx5070ti.json`.
  - Pass 2 (Single-Pass Streaming + Direct GPU Pack): Collect full symmetric Hessians H_l & QEP
    cross-covariances C_qep in microbatches, run GGML Super-Block-Coupled Cholesky LDLQ / 4D Block-LDLQ
    with Monotonicity Gate + Direct GPU GGML Bit-Packing, and write 1x sequential aligned GGUF!
  - Audit: Zero-TCB Rust Tier-2 `--mode disk-quant` verifies 100% of tensors, every block, 0 NaN/Inf scales.

ZERO Unsloth-specific recipes or vendor rules anywhere — 100% pure first-principles DPI + LDLQ + QEP + 2D Heap-MCKP!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from arch_graph import ArchGraph, AttnVOUnit, ShortConvUnit, SwiGLUUnit, build_arch_graph
from ggml_codec import GGML_SPECS, V4_PACKABLE_QTYPES, dequantize_gpu, pack_ggml_tensor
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
from verif_opt_v3 import (
    _eval_joint_mse_gpu,
    compute_q8k_safe_k_lo,
    float_exp_stats_branchless,
    make_walsh_hadamard,
    row_profile_superblock_cluster,
    safe_dual_po2_interval_v3,
    search_po2_v3,
)
from weight_store import GGUFWeightStore, TensorSpec, open_weight_store
from why3_cert import verify_disk_quant_rust


DEFAULT_V4_QTYPES = list(V4_PACKABLE_QTYPES)  # q4_0, q8_0, mxfp4, iq4_nl, q4_K, q5_K, q6_K, iq4_xs, iq3_s


def _transform_norm_v4(w: torch.Tensor, s: torch.Tensor, offset: float) -> torch.Tensor:
    return ((w + offset) / s) - offset if offset != 0.0 else (w / s)


def _norm_bounds_v4(w_nat: torch.Tensor, sp: TensorSpec, offset: float) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    if offset != 0.0 or not sp.is_float_unquantized:
        return None, None, 254
    st = float_exp_stats_branchless(w_nat, sp.dtype, axis=0)
    return st["axis_min"], st["axis_max"], st["exp_max"]


@torch.no_grad()
def _search_layer_gauge(
    store: GGUFWeightStore,
    specs: dict[str, TensorSpec],
    lid: int,
    sc_u: ShortConvUnit | None,
    at_u: AttnVOUnit | None,
    sw_u: SwiGLUUnit | None,
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]],  # role -> (imp, peak)
    q8k_tau: float = 1.0,
    allow_perm: bool = True,
    use_vo_hadamard: bool = True,
    device: str = "cuda",
) -> tuple[dict[str, Any], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """
    Search V3 Q8_K-safe Po2 + Attention V-O Hadamard + optional row-profile superblock clustering for layer `lid`
    using EXACT streaming calibration variance `imp` and EXACT per-channel peak `peak`!
    Returns (manifest_for_layer, post_gauge_weights_and_imp_for_mckp).
    """
    manifest: dict[str, Any] = {}
    mckp_ready: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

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

        bi = float_exp_stats_branchless(wi_nat, wi_sp.dtype, axis=1) if wi_sp.is_float_unquantized else None
        bo = float_exp_stats_branchless(wo_nat, wo_sp.dtype, axis=1) if wo_sp.is_float_unquantized else None
        bc_st = float_exp_stats_branchless(wc_nat, wc_sp.dtype, axis=0) if wc_sp.is_float_unquantized else None
        d_lo, d_hi, d_em = _norm_bounds_v4(an_nat, an_sp, sc_u.norm_offset)

        k_q8k_an = compute_q8k_safe_k_lo(pk_i * pk_i, tau=q8k_tau)
        kl_an, kh_an = safe_dual_po2_interval_v3(
            bi["axis_min"] if bi else torch.full((wi_o.shape[1],), 64, device=device, dtype=torch.int32),
            bi["axis_max"] if bi else torch.full((wi_o.shape[1],), 190, device=device, dtype=torch.int32),
            bi["exp_max"] if bi else 254, d_lo, d_hi, d_em, k_q8k_an, cap_lo=-3, cap_hi=3,
        )
        s_an, _, _, _ = search_po2_v3([wi_o], imp_i, kl_an, kh_an, use_cd=True, cd_sweeps=1)
        wi_s = wi_o * s_an[None, :]
        imp_i_post = imp_i / (s_an * s_an)

        # Conv <-> Out Po2 (cap_hi=+6 on row-invariant out_proj!) + optional superblock clustering
        k_q8k_o = compute_q8k_safe_k_lo(pk_o * pk_o, tau=q8k_tau)
        kl_o, kh_o = safe_dual_po2_interval_v3(
            bo["axis_min"] if bo else torch.full((wo_o.shape[1],), 64, device=device, dtype=torch.int32),
            bo["axis_max"] if bo else torch.full((wo_o.shape[1],), 190, device=device, dtype=torch.int32),
            bo["exp_max"] if bo else 254,
            bc_st["axis_min"] if bc_st else None, bc_st["axis_max"] if bc_st else None,
            bc_st["exp_max"] if bc_st else 254, k_q8k_o, cap_lo=-3, cap_hi=6,
        )
        s_o, _, _, l_id = search_po2_v3([wo_o], imp_o, kl_o, kh_o, use_cd=True, cd_sweeps=2)
        perm_o = None
        if allow_perm and wo_o.shape[1] % 256 == 0 and wo_o.shape[1] >= 512:
            p_cand = row_profile_superblock_cluster(wo_o, imp_o, seed=42 + lid)
            s_p, _, _, l_p = search_po2_v3([wo_o[:, p_cand]], imp_o[p_cand], kl_o[p_cand], kh_o[p_cand], use_cd=True, cd_sweeps=2)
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

        sibs = [wq_o, wk_o, wv_o] + ([wg_o] if wg_o is not None else [])
        s_bnds = [float_exp_stats_branchless(t, sp.dtype, axis=1) for t, sp in zip(sibs_nat, sibs_sp) if sp.is_float_unquantized]
        d_lo, d_hi, d_em = _norm_bounds_v4(an_nat, an_sp, at_u.norm_offset)
        k_q8k_an = compute_q8k_safe_k_lo(pk_q * pk_q, tau=q8k_tau)
        mul_lo = torch.stack([b["axis_min"] for b in s_bnds], dim=0).amin(dim=0) if s_bnds else torch.full((wq_o.shape[1],), 64, device=device, dtype=torch.int32)
        mul_hi = torch.stack([b["axis_max"] for b in s_bnds], dim=0).amax(dim=0) if s_bnds else torch.full((wq_o.shape[1],), 190, device=device, dtype=torch.int32)
        mul_em = min(b["exp_max"] for b in s_bnds) if s_bnds else 254
        kl_an, kh_an = safe_dual_po2_interval_v3(mul_lo, mul_hi, mul_em, d_lo, d_hi, d_em, k_q8k_an, cap_lo=-3, cap_hi=3)
        s_an, _, _, _ = search_po2_v3(sibs, imp_q, kl_an, kh_an, use_cd=True, cd_sweeps=1)
        wq_n = wq_o * s_an[None, :]
        wk_n = wk_o * s_an[None, :]
        wv_s = wv_o * s_an[None, :]
        wg_n = (wg_o * s_an[None, :]) if wg_o is not None else None
        imp_q_post = imp_q / (s_an * s_an)

        # Sandwich-safe Head-Dim Walsh-Hadamard H_d on (V, O)!
        nq, nkv, hd = at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim
        did_had = False
        wv_n, wo_n, imp_o_post = wv_s, wo_o, imp_o
        if use_vo_hadamard and hd > 1 and (hd & (hd - 1)) == 0 and at_u.gate_mode != "per_element":
            H_d = make_walsh_hadamard(hd, device=device)
            l0 = float(_eval_joint_mse_gpu([wo_o], imp_o, include_q8k=True).item())
            wo_r = torch.einsum("ohj,jk->ohk", wo_o.reshape(-1, nq, hd), H_d).reshape_as(wo_o)
            imp_r = imp_o.reshape(nq, hd).mean(dim=1, keepdim=True).expand(nq, hd).reshape(-1)
            l1 = float(_eval_joint_mse_gpu([wo_r], imp_r, include_q8k=True).item())
            if l1 < l0:
                wv_n = torch.einsum("ij,hjk->hik", H_d, wv_s.reshape(nkv, hd, -1)).reshape_as(wv_s)
                wo_n, imp_o_post, did_had = wo_r, imp_r, True

        manifest["attn"] = {"s_an": s_an.cpu(), "did_had": did_had}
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
            g_bnds = [float_exp_stats_branchless(gu_nat, gu_sp.dtype, axis=1)] if gu_sp.is_float_unquantized else []
            wu_r_st = float_exp_stats_branchless(gu_nat[hs:], gu_sp.dtype, axis=0) if gu_sp.is_float_unquantized else None
        else:
            wg_nat, wg_o, wg_sp = lp(sw_u.gate_key)
            wu_nat, wu_o, wu_sp = lp(sw_u.up_key)
            g_bnds = [float_exp_stats_branchless(t, sp.dtype, axis=1) for t, sp in ((wg_nat, wg_sp), (wu_nat, wu_sp)) if sp.is_float_unquantized]
            wu_r_st = float_exp_stats_branchless(wu_nat, wu_sp.dtype, axis=0) if wu_sp.is_float_unquantized else None
        imp_f, pk_f = stats["ffn_in"]
        imp_d, pk_d = stats["ffn_down"]

        d_lo, d_hi, d_em = _norm_bounds_v4(fn_nat, fn_sp, sw_u.norm_offset)
        k_q8k_fn = compute_q8k_safe_k_lo(pk_f * pk_f, tau=q8k_tau)
        mul_lo = torch.stack([b["axis_min"] for b in g_bnds], dim=0).amin(dim=0) if g_bnds else torch.full((wg_o.shape[1],), 64, device=device, dtype=torch.int32)
        mul_hi = torch.stack([b["axis_max"] for b in g_bnds], dim=0).amax(dim=0) if g_bnds else torch.full((wg_o.shape[1],), 190, device=device, dtype=torch.int32)
        mul_em = min(b["exp_max"] for b in g_bnds) if g_bnds else 254
        kl_fn, kh_fn = safe_dual_po2_interval_v3(mul_lo, mul_hi, mul_em, d_lo, d_hi, d_em, k_q8k_fn, cap_lo=-3, cap_hi=3)
        s_fn, _, _, _ = search_po2_v3([wg_o, wu_o], imp_f, kl_fn, kh_fn, use_cd=True, cd_sweeps=1)
        wg_s = wg_o * s_fn[None, :]
        wu_s = wu_o * s_fn[None, :]
        imp_f_post = imp_f / (s_fn * s_fn)

        # Up <-> Down Po2 (cap_hi=+6!) + optional row-profile superblock clustering
        bd = float_exp_stats_branchless(wd_nat, wd_sp.dtype, axis=1) if wd_sp.is_float_unquantized else None
        k_q8k_d = compute_q8k_safe_k_lo(pk_d * pk_d, tau=q8k_tau)
        kl_d, kh_d = safe_dual_po2_interval_v3(
            bd["axis_min"] if bd else torch.full((wd_o.shape[1],), 64, device=device, dtype=torch.int32),
            bd["axis_max"] if bd else torch.full((wd_o.shape[1],), 190, device=device, dtype=torch.int32),
            bd["exp_max"] if bd else 254,
            wu_r_st["axis_min"] if wu_r_st else None, wu_r_st["axis_max"] if wu_r_st else None,
            wu_r_st["exp_max"] if wu_r_st else 254, k_q8k_d, cap_lo=-3, cap_hi=6,
        )
        s_d, _, _, l_id = search_po2_v3([wd_o], imp_d, kl_d, kh_d, use_cd=True, cd_sweeps=2)
        perm_d = None
        if allow_perm and wd_o.shape[1] % 256 == 0 and wd_o.shape[1] >= 512:
            p_cand = row_profile_superblock_cluster(wd_o, imp_d, seed=1000 + lid)
            s_p, _, _, l_p = search_po2_v3([wd_o[:, p_cand]], imp_d[p_cand], kl_d[p_cand], kh_d[p_cand], use_cd=True, cd_sweeps=2)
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

    return manifest, mckp_ready


@torch.no_grad()
def run_pipeline_v4(
    src_path: str | Path,
    out_path: str | Path,
    target_bpw: float = 4.90,
    calib_path: str | Path = "results/calib_train.txt",
    n_calib_seqs: int = 64,
    seq_len: int = 512,
    microbatch: int = 8,
    speed_mode: str = "balanced",
    speed_beta: float | None = None,
    target_lat_us: float | None = None,
    candidate_qtypes: list[str] | None = None,
    emb_min_bpw: float = 5.5,
    alpha_qep: float = 0.5,
    damp_beta: float = 0.01,
    refine_iters: int = 1,
    use_gauge: bool | None = None,
    allow_perm: bool = True,
    q8k_tau: float = 1.0,
    hw_profile_path: str | Path = "results/hw_profile_rtx5070ti.json",
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """
    VerifOpt V4 Unified Single-Process Direct GPU-Packed Pipeline!
    Works identically on BF16/F16 AND already-quantized GGUF inputs (DPI-safe COPY + streaming LDLQ + QEP).
    """
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    src_p = Path(src_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    spec_p = Path(spec_out) if spec_out else out_p.with_suffix(".spec.txt")
    cands = [q for q in (candidate_qtypes or DEFAULT_V4_QTYPES) if q in V4_PACKABLE_QTYPES]
    beta = SPEED_PRESETS.get(speed_mode, 0.35) if speed_beta is None else speed_beta

    hw = load_or_calibrate(hw_profile_path)
    hw_qtypes = hw["qtypes"]

    # Tokenize calibration corpus using exact GGUF tokenizer (LF-normalized!)
    t_tok = time.perf_counter()
    toks = tokenize_file_llama(src_p, calib_path, add_bos=True)

    with open_weight_store(src_p) as store:
        assert isinstance(store, GGUFWeightStore), "V4 direct GPU packer currently targets GGUF output!"
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        fwd_cfg = extract_forward_config(meta, topo, specs)
        bos_id = fwd_cfg["bos_id"] if fwd_cfg.get("add_bos", False) else None
        inp_chunks = make_calib_chunks(toks, n_seqs=n_calib_seqs, seq_len=seq_len, bos_id=bos_id)
        n_c, T = inp_chunks.shape
        tok_s = time.perf_counter() - t_tok

        # Auto-detect whether input is already quantized (e.g. Composable Post-Optimization mode!)
        is_quant_input = any(sp.quant_scheme is not None for sp in specs.values())
        do_gauge = (not is_quant_input) if use_gauge is None else (use_gauge and not is_quant_input)

        print(
            f"[VerifPipeline V4] src={src_p.name} ({'QUANT-IN' if is_quant_input else 'FLOAT-IN'}) | "
            f"arch={topo.arch} ({topo.n_layers}L, {topo.residual_topology}, tied={topo.tied_embeddings}) | "
            f"calib={n_c}x{T} ({n_c*T} tok, {tok_s:.2f}s) | gauge={do_gauge} qep={alpha_qep} damp={damp_beta}"
        )

        sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
        at_by_l = {u.layer_id: u for u in graph.attn_units}
        sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
        rope_freqs = store.read_tensor_fp32("rope_freqs.weight", device=device) if fwd_cfg["has_rope_freqs"] else None
        rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}

        # =====================================================================
        # PASS 1: Read-Only Streaming Calibration + Gauge Manifest + MCKP Score
        # =====================================================================
        t_p1 = time.perf_counter()
        w_emb0 = store.read_tensor_fp32(topo.embd_key, device=device)
        X = w_emb0[inp_chunks.to(device)].to(torch.bfloat16)  # (n_c, T, D) ~134 MB
        del w_emb0

        gauge_manifests: dict[int, dict[str, Any]] = {}
        raw_items: list[dict[str, Any]] = []
        scored_names: set[str] = set()

        def score_tensor_mckp(name: str, w_fp32: torch.Tensor, imp_vec: torch.Tensor):
            sp = specs[name]
            raw_items.append(build_tensor_options(
                name, w_fp32, imp_vec, topo, hw_qtypes, cands,
                emb_min_bpw=emb_min_bpw, orig_qtype=sp.quant_scheme,
            ))
            scored_names.add(name)

        n_tok_tot = float(n_c * T)
        for lid in range(topo.n_layers):
            sc_u = sc_by_l.get(lid)
            at_u = at_by_l.get(lid)
            sw_u = sw_by_l.get(lid)
            l_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

            # 1a. Operator forward + exact variance & peak collection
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

                D = wi.shape[1]
                s2_i = torch.zeros(D, device=device, dtype=torch.float64)
                pk_i = torch.zeros(D, device=device, dtype=torch.float32)
                s2_o = torch.zeros(wo.shape[1], device=device, dtype=torch.float64)
                pk_o = torch.zeros(wo.shape[1], device=device, dtype=torch.float32)

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, sc_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_i += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_i = torch.maximum(pk_i, xn2.abs().amax(dim=0))
                    op_out, y_in = run_shortconv_op(xn, wi, wc, wo, bi, bc, bo)
                    yo2 = y_in.reshape(-1, wo.shape[1])
                    s2_o += (yo2 * yo2).sum(dim=0, dtype=torch.float64)
                    pk_o = torch.maximum(pk_o, yo2.abs().amax(dim=0))
                    X[b0:b1] = (xm + (rmsnorm_exact(op_out, pn_w, topo.rms_eps, sc_u.norm_offset) if pn_w is not None else op_out)).to(torch.bfloat16)

                l_stats["op_in"] = ((s2_i / n_tok_tot).float().clamp(min=1e-12), pk_i.clamp(min=1e-12))
                l_stats["op_out"] = ((s2_o / n_tok_tot).float().clamp(min=1e-12), pk_o.clamp(min=1e-12))
                if not do_gauge:
                    score_tensor_mckp(sc_u.in_proj_key, wi, l_stats["op_in"][0])
                    score_tensor_mckp(sc_u.out_proj_key, wo, l_stats["op_out"][0])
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

                D = wq.shape[1]
                s2_i = torch.zeros(D, device=device, dtype=torch.float64)
                pk_i = torch.zeros(D, device=device, dtype=torch.float32)
                s2_o = torch.zeros(wo.shape[1], device=device, dtype=torch.float64)
                pk_o = torch.zeros(wo.shape[1], device=device, dtype=torch.float32)

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, at_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_i += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_i = torch.maximum(pk_i, xn2.abs().amax(dim=0))
                    op_out, o_in = run_attn_op(
                        xn, wq, wk, wv, wo, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                        cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                        qn=qn, kn=kn, wg=wg, gate_mode=at_u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                    )
                    oi2 = o_in.reshape(-1, wo.shape[1])
                    s2_o += (oi2 * oi2).sum(dim=0, dtype=torch.float64)
                    pk_o = torch.maximum(pk_o, oi2.abs().amax(dim=0))
                    X[b0:b1] = (xm + (rmsnorm_exact(op_out, pn_w, topo.rms_eps, at_u.norm_offset) if pn_w is not None else op_out)).to(torch.bfloat16)

                l_stats["op_in"] = ((s2_i / n_tok_tot).float().clamp(min=1e-12), pk_i.clamp(min=1e-12))
                l_stats["op_out"] = ((s2_o / n_tok_tot).float().clamp(min=1e-12), pk_o.clamp(min=1e-12))
                if not do_gauge:
                    if at_u.fused_qkv_key:
                        score_tensor_mckp(at_u.fused_qkv_key, qkv, l_stats["op_in"][0])
                    else:
                        score_tensor_mckp(at_u.q_key, wq, l_stats["op_in"][0])
                        score_tensor_mckp(at_u.k_key, wk, l_stats["op_in"][0])
                        score_tensor_mckp(at_u.v_key, wv, l_stats["op_in"][0])
                    if at_u.gate_key and wg is not None:
                        score_tensor_mckp(at_u.gate_key, wg, l_stats["op_in"][0])
                    score_tensor_mckp(at_u.o_key, wo, l_stats["op_out"][0])
                del nw, wq, wk, wv, wo, qn, kn, wg, bq, bk, bv, bo, pn_w

            # 1b. FFN forward + exact variance & peak collection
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

                D, I_ff = wg_f.shape[1], wd_f.shape[1]
                s2_f = torch.zeros(D, device=device, dtype=torch.float64)
                pk_f = torch.zeros(D, device=device, dtype=torch.float32)
                s2_d = torch.zeros(I_ff, device=device, dtype=torch.float64)
                pk_d = torch.zeros(I_ff, device=device, dtype=torch.float32)

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, sw_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_f += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_f = torch.maximum(pk_f, xn2.abs().amax(dim=0))
                    ff_out, d_in = run_swiglu_op(xn, wg_f, wu_f, wd_f, bg, bu, bd)
                    di2 = d_in.reshape(-1, I_ff)
                    s2_d += (di2 * di2).sum(dim=0, dtype=torch.float64)
                    pk_d = torch.maximum(pk_d, di2.abs().amax(dim=0))
                    X[b0:b1] = (xm + (rmsnorm_exact(ff_out, pn_w, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else ff_out)).to(torch.bfloat16)

                l_stats["ffn_in"] = ((s2_f / n_tok_tot).float().clamp(min=1e-12), pk_f.clamp(min=1e-12))
                l_stats["ffn_down"] = ((s2_d / n_tok_tot).float().clamp(min=1e-12), pk_d.clamp(min=1e-12))
                if not do_gauge:
                    if sw_u.fused_gate_up_key:
                        score_tensor_mckp(sw_u.fused_gate_up_key, gu, l_stats["ffn_in"][0])
                    else:
                        score_tensor_mckp(sw_u.gate_key, wg_f, l_stats["ffn_in"][0])
                        score_tensor_mckp(sw_u.up_key, wu_f, l_stats["ffn_in"][0])
                    score_tensor_mckp(sw_u.down_key, wd_f, l_stats["ffn_down"][0])
                del nw, wg_f, wu_f, wd_f, bg, bu, bd, pn_w

            # 1c. Gauge search (BF16/F16) + Post-Gauge MCKP Option Scoring
            if do_gauge:
                gm, ready = _search_layer_gauge(
                    store, specs, lid, sc_u, at_u, sw_u, l_stats,
                    q8k_tau=q8k_tau, allow_perm=allow_perm, use_vo_hadamard=True, device=device,
                )
                gauge_manifests[lid] = gm
                for tname, (wt, impt) in ready.items():
                    score_tensor_mckp(tname, wt, impt)
                del ready

        # Compute EXACT final-norm Hessian diagonal for tied `token_embd` / `output.weight`!
        out_nw = store.read_tensor_fp32(topo.output_norm_key, device=device) if topo.output_norm_key else None
        D_fin = X.shape[-1]
        s2_fin = torch.zeros(D_fin, device=device, dtype=torch.float64)
        for b0 in range(0, n_c, microbatch):
            b1 = min(b0 + microbatch, n_c)
            hf = rmsnorm_exact(X[b0:b1].float(), out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else X[b0:b1].float()
            hf2 = hf.reshape(-1, D_fin)
            s2_fin += (hf2 * hf2).sum(dim=0, dtype=torch.float64)
        imp_final = (s2_fin / n_tok_tot).float().clamp(min=1e-12)
        del X, out_nw

        # Score token_embd & any remaining quantizable 2D tensors
        for name, sp in specs.items():
            if name in scored_names:
                continue
            if len(sp.shape) < 2 or "norm" in name or "conv.weight" in name or "shortconv.conv" in name:
                continue
            if sp.dtype == "F32" and sp.shape[-1] < 64:
                continue
            w_rem = store.read_tensor_fp32(name, device=device)
            imp_r = imp_final if (name in (topo.embd_key, topo.output_key) and w_rem.shape[-1] == D_fin) else torch.ones(w_rem.shape[-1], device=device)
            score_tensor_mckp(name, w_rem, imp_r)
            del w_rem

        pass1_s = time.perf_counter() - t_p1

        # Solve 2D Pure Heap-MCKP!
        t_mckp = time.perf_counter()
        scored = score_raw_items(raw_items)
        disabled = [q for q in DEFAULT_V4_QTYPES if q not in cands]
        alloc, mckp_sum = solve_mckp_2d(
            scored, target_bpw=target_bpw, speed_beta=beta, target_lat_us=target_lat_us, disabled_qtypes=disabled
        )
        write_tensor_type_file(alloc, spec_p)
        mckp_sum["solve_ms"] = round((time.perf_counter() - t_mckp) * 1000.0, 2)
        n_copy = sum(1 for k, q in alloc.items() if specs[k].quant_scheme == q)
        print(
            f"[V4 Pass1 + MCKP] {pass1_s:.2f}s | target={target_bpw:.2f} -> achieved={mckp_sum['achieved_bpw']:.3f} bpw "
            f"({mckp_sum['est_weight_mib']:.1f} MiB) | COPY={n_copy}/{len(alloc)} | dist={mckp_sum['distribution']}"
        )

        # =====================================================================
        # PASS 2: Streaming Full-Hessian + QEP + Cholesky LDLQ + Direct GPU Pack
        # =====================================================================
        t_p2 = time.perf_counter()
        gguf_writer = store.open_streaming_writer(
            out_p, optimize_layout=True, alignment=256, qtype_overrides=alloc,
        )

        ldlq_stats: list[dict[str, Any]] = []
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
        ) -> torch.Tensor:
            nonlocal n_ldlq, n_rtn_fb, n_copy_written
            qt = alloc[name]
            if is_copy_tensor(name):
                n_copy_written += 1
                return w_g  # Leave unwritten -> gguf_writer.finalize() copies raw bytes verbatim (E=0)!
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
            return w_hat

        # Pack token_embd first (using exact Pass-1 final-norm Hessian `imp_final`)!
        w_emb_orig = store.read_tensor_fp32(topo.embd_key, device=device)
        if topo.embd_key in alloc and not is_copy_tensor(topo.embd_key):
            raw_emb = pack_ggml_tensor(w_emb_orig, alloc[topo.embd_key], imp=imp_final, refine_iters=max(refine_iters, 2))
            gguf_writer.write_tensor(topo.embd_key, raw_emb)
            w_emb_hat = dequantize_gpu(raw_emb, w_emb_orig.shape, alloc[topo.embd_key], device=device)
            del raw_emb
        else:
            if topo.embd_key in alloc:
                n_copy_written += 1
            w_emb_hat = w_emb_orig

        inp_dev = inp_chunks.to(device)
        X_orig = w_emb_orig[inp_dev].to(torch.bfloat16)
        X_hat = w_emb_hat[inp_dev].to(torch.bfloat16)
        del w_emb_orig, w_emb_hat, inp_dev

        for lid in range(topo.n_layers):
            sc_u = sc_by_l.get(lid)
            at_u = at_by_l.get(lid)
            sw_u = sw_by_l.get(lid)
            gm = gauge_manifests.get(lid, {})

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

                # Apply Pass-1 Gauge Manifest (if BF16 input)
                if "sc" in gm:
                    s_an = gm["sc"]["s_an"].to(device)
                    s_o = gm["sc"]["s_o"].to(device)
                    perm_o = gm["sc"]["perm_o"].to(device) if gm["sc"]["perm_o"] is not None else None
                    nw = _transform_norm_v4(nw, s_an, sc_u.norm_offset)
                    wi = wi * s_an[None, :]
                    if perm_o is not None:
                        D_sc = wo.shape[1]
                        p3 = torch.cat([perm_o, perm_o + D_sc, perm_o + 2 * D_sc])
                        wi = wi[p3]
                        if bi is not None: bi = bi[p3]
                        wc = wc[perm_o] / s_o[:, None]
                        if bc is not None: bc = bc[perm_o] / s_o
                        wo = wo[:, perm_o] * s_o[None, :]
                    else:
                        wc = wc / s_o[:, None]
                        if bc is not None: bc = bc / s_o
                        wo = wo * s_o[None, :]
                    gguf_writer.write_tensor(sc_u.norm_key, nw)
                    gguf_writer.write_tensor(sc_u.conv_key, wc)
                    if sc_u.in_bias and bi is not None: gguf_writer.write_tensor(sc_u.in_bias, bi)
                    if sc_u.conv_bias and bc is not None: gguf_writer.write_tensor(sc_u.conv_bias, bc)

                D = wi.shape[1]
                H_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                C_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xo = rmsnorm_exact(X_orig[b0:b1].float(), nw, topo.rms_eps, sc_u.norm_offset).reshape(-1, D)
                    xh = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, sc_u.norm_offset).reshape(-1, D)
                    H_in.addmm_(xh.T, xh)
                    C_in.addmm_((xo - xh).T, xh)
                H_in /= n_tok_tot
                C_in /= n_tok_tot
                wi_hat = quant_and_write(sc_u.in_proj_key, wi, H_in, C_in)
                del H_in, C_in

                Do = wo.shape[1]
                H_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
                C_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, sc_u.norm_offset)
                    xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, sc_u.norm_offset)
                    out_o, yo = run_shortconv_op(xo_n, wi, wc, wo, bi, bc, bo)
                    _, yh = run_shortconv_op(xh_n, wi_hat, wc, wo, bi, bc, bo)
                    yo2, yh2 = yo.reshape(-1, Do), yh.reshape(-1, Do)
                    H_out.addmm_(yh2.T, yh2)
                    C_out.addmm_((yo2 - yh2).T, yh2)
                    # Advance clean stream X_orig right here (eliminates redundant forward pass!)
                    X_orig[b0:b1] = (xm_o + (rmsnorm_exact(out_o, pn_w, topo.rms_eps, sc_u.norm_offset) if pn_w is not None else out_o)).to(torch.bfloat16)
                H_out /= n_tok_tot
                C_out /= n_tok_tot
                wo_hat = quant_and_write(sc_u.out_proj_key, wo, H_out, C_out)
                del H_out, C_out

                # Advance quantized residual stream X_hat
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

                if "attn" in gm:
                    s_an = gm["attn"]["s_an"].to(device)
                    nw = _transform_norm_v4(nw, s_an, at_u.norm_offset)
                    wq = wq * s_an[None, :]
                    wk = wk * s_an[None, :]
                    wv = wv * s_an[None, :]
                    if wg is not None: wg = wg * s_an[None, :]
                    if gm["attn"]["did_had"]:
                        H_d = make_walsh_hadamard(at_u.head_dim, device=device)
                        wv = torch.einsum("ij,hjk->hik", H_d, wv.reshape(at_u.n_kv_heads, at_u.head_dim, -1)).reshape_as(wv)
                        wo = torch.einsum("ohj,jk->ohk", wo.reshape(-1, at_u.n_q_heads, at_u.head_dim), H_d).reshape_as(wo)
                        if bv is not None:
                            bv = torch.einsum("ij,hj->hi", H_d, bv.reshape(at_u.n_kv_heads, at_u.head_dim)).reshape_as(bv)
                            gguf_writer.write_tensor(at_u.v_bias, bv)
                    gguf_writer.write_tensor(at_u.norm_key, nw)

                D = wq.shape[1]
                H_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                C_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xo = rmsnorm_exact(X_orig[b0:b1].float(), nw, topo.rms_eps, at_u.norm_offset).reshape(-1, D)
                    xh = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, at_u.norm_offset).reshape(-1, D)
                    H_in.addmm_(xh.T, xh)
                    C_in.addmm_((xo - xh).T, xh)
                H_in /= n_tok_tot
                C_in /= n_tok_tot

                # Share Cholesky U across all sibling projections (Q, K, V, Gate)!
                need_qkv_u = any(
                    k and not is_copy_tensor(k)
                    for k in (at_u.fused_qkv_key, at_u.q_key, at_u.k_key, at_u.v_key, at_u.gate_key)
                )
                pre_u_in = _compute_cholesky_u_inv(H_in, damp_beta=damp_beta) if need_qkv_u else None
                if at_u.fused_qkv_key:
                    qkv_hat = quant_and_write(at_u.fused_qkv_key, torch.cat([wq, wk, wv], dim=0), H_in, C_in, pre_u=pre_u_in)
                    qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
                    wq_hat, wk_hat, wv_hat = qkv_hat[:qd], qkv_hat[qd : qd + kvd], qkv_hat[qd + kvd :]
                else:
                    wq_hat = quant_and_write(at_u.q_key, wq, H_in, C_in, pre_u=pre_u_in)
                    wk_hat = quant_and_write(at_u.k_key, wk, H_in, C_in, pre_u=pre_u_in)
                    wv_hat = quant_and_write(at_u.v_key, wv, H_in, C_in, pre_u=pre_u_in)
                wg_hat = quant_and_write(at_u.gate_key, wg, H_in, C_in, pre_u=pre_u_in) if (at_u.gate_key and wg is not None) else None
                del H_in, C_in, pre_u_in

                Do = wo.shape[1]
                H_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
                C_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, at_u.norm_offset)
                    xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, at_u.norm_offset)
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
                    H_out.addmm_(oh2.T, oh2)
                    C_out.addmm_((oo2 - oh2).T, oh2)
                    X_orig[b0:b1] = (xm_o + (rmsnorm_exact(out_o, pn_w, topo.rms_eps, at_u.norm_offset) if pn_w is not None else out_o)).to(torch.bfloat16)
                H_out /= n_tok_tot
                C_out /= n_tok_tot
                wo_hat = quant_and_write(at_u.o_key, wo, H_out, C_out)
                del H_out, C_out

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

                if "ffn" in gm:
                    s_fn = gm["ffn"]["s_fn"].to(device)
                    s_d = gm["ffn"]["s_d"].to(device)
                    perm_d = gm["ffn"]["perm_d"].to(device) if gm["ffn"]["perm_d"] is not None else None
                    nw = _transform_norm_v4(nw, s_fn, sw_u.norm_offset)
                    wg_f = wg_f * s_fn[None, :]
                    wu_f = wu_f * s_fn[None, :]
                    if perm_d is not None:
                        wg_f = wg_f[perm_d]
                        wu_f = wu_f[perm_d] / s_d[:, None]
                        wd_f = wd_f[:, perm_d] * s_d[None, :]
                        if bg is not None: bg = bg[perm_d]
                        if bu is not None: bu = bu[perm_d] / s_d
                    else:
                        wu_f = wu_f / s_d[:, None]
                        wd_f = wd_f * s_d[None, :]
                        if bu is not None: bu = bu / s_d
                    gguf_writer.write_tensor(sw_u.norm_key, nw)
                    if sw_u.gate_bias and bg is not None: gguf_writer.write_tensor(sw_u.gate_bias, bg)
                    if sw_u.up_bias and bu is not None: gguf_writer.write_tensor(sw_u.up_bias, bu)

                D, I_ff = wg_f.shape[1], wd_f.shape[1]
                H_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                C_in = torch.zeros((D, D), device=device, dtype=torch.float32)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xo = rmsnorm_exact(X_orig[b0:b1].float(), nw, topo.rms_eps, sw_u.norm_offset).reshape(-1, D)
                    xh = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, sw_u.norm_offset).reshape(-1, D)
                    H_in.addmm_(xh.T, xh)
                    C_in.addmm_((xo - xh).T, xh)
                H_in /= n_tok_tot
                C_in /= n_tok_tot

                need_gu_u = any(k and not is_copy_tensor(k) for k in (sw_u.fused_gate_up_key, sw_u.gate_key, sw_u.up_key))
                pre_u_f = _compute_cholesky_u_inv(H_in, damp_beta=damp_beta) if need_gu_u else None
                if sw_u.fused_gate_up_key:
                    gu_hat = quant_and_write(sw_u.fused_gate_up_key, torch.cat([wg_f, wu_f], dim=0), H_in, C_in, pre_u=pre_u_f)
                    hs = gu_hat.shape[0] // 2
                    wg_hat, wu_hat = gu_hat[:hs], gu_hat[hs:]
                else:
                    wg_hat = quant_and_write(sw_u.gate_key, wg_f, H_in, C_in, pre_u=pre_u_f)
                    wu_hat = quant_and_write(sw_u.up_key, wu_f, H_in, C_in, pre_u=pre_u_f)
                del H_in, C_in, pre_u_f

                # Collect full FFN-down Hessian (only if ffn_down is NOT a COPY tensor!)
                if not is_copy_tensor(sw_u.down_key):
                    H_dn = torch.zeros((I_ff, I_ff), device=device, dtype=torch.float32)
                    C_dn = torch.zeros((I_ff, I_ff), device=device, dtype=torch.float32)
                    for b0 in range(0, n_c, microbatch):
                        b1 = min(b0 + microbatch, n_c)
                        xm_o = X_orig[b0:b1].float()
                        xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, sw_u.norm_offset)
                        xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw, topo.rms_eps, sw_u.norm_offset)
                        out_o, do_in = run_swiglu_op(xo_n, wg_f, wu_f, wd_f, bg, bu, bd)
                        _, dh_in = run_swiglu_op(xh_n, wg_hat, wu_hat, wd_f, bg, bu, bd)
                        do2, dh2 = do_in.reshape(-1, I_ff), dh_in.reshape(-1, I_ff)
                        H_dn.addmm_(dh2.T, dh2)
                        C_dn.addmm_((do2 - dh2).T, dh2)
                        X_orig[b0:b1] = (xm_o + (rmsnorm_exact(out_o, pn_w, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else out_o)).to(torch.bfloat16)
                    H_dn /= n_tok_tot
                    C_dn /= n_tok_tot
                    wd_hat = quant_and_write(sw_u.down_key, wd_f, H_dn, C_dn)
                    del H_dn, C_dn
                else:
                    n_copy_written += 1
                    wd_hat = wd_f
                    for b0 in range(0, n_c, microbatch):
                        b1 = min(b0 + microbatch, n_c)
                        xm_o = X_orig[b0:b1].float()
                        out_o, _ = run_swiglu_op(rmsnorm_exact(xm_o, nw, topo.rms_eps, sw_u.norm_offset), wg_f, wu_f, wd_f, bg, bu, bd)
                        X_orig[b0:b1] = (xm_o + (rmsnorm_exact(out_o, pn_w, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else out_o)).to(torch.bfloat16)

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_h = X_hat[b0:b1].float()
                    out_h, _ = run_swiglu_op(rmsnorm_exact(xm_h, nw, topo.rms_eps, sw_u.norm_offset), wg_hat, wu_hat, wd_hat, bg, bu, bd)
                    X_hat[b0:b1] = (xm_h + (rmsnorm_exact(out_h, pn_w, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else out_h)).to(torch.bfloat16)
                del nw, wg_f, wu_f, wd_f, wg_hat, wu_hat, wd_hat, bg, bu, bd, pn_w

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
            _ = quant_and_write(topo.output_key, w_out, H_fin, C_fin)
            del H_fin, C_fin, w_out, out_nw

        # Pack any leftover allocated 2D tensors not covered by layer units
        for name, qt in alloc.items():
            if name in gguf_writer.written or is_copy_tensor(name):
                continue
            wt = store.read_tensor_fp32(name, device=device)
            gguf_writer.write_tensor(name, pack_ggml_tensor(wt, qt, refine_iters=refine_iters))
            del wt

        del X_orig, X_hat
        gguf_writer.finalize()
        pass2_s = time.perf_counter() - t_p2

    # =====================================================================
    # STEP 3: Zero-TCB Rust Tier-2 Direct Disk-Quant Verification
    # =====================================================================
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

    summary = {
        "version": "VerifOpt V4",
        "src": str(src_p),
        "out": str(out_p),
        "is_quant_input": is_quant_input,
        "arch": topo.arch,
        "n_layers": topo.n_layers,
        "target_bpw": target_bpw,
        "achieved_bpw": mckp_sum["achieved_bpw"],
        "output_mib": round(out_mib, 2),
        "speed_mode": speed_mode,
        "speed_beta": beta,
        "calib_tokens": int(n_c * T),
        "use_gauge": do_gauge,
        "alpha_qep": alpha_qep,
        "damp_beta": damp_beta,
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
        f"[VerifPipeline V4] DONE -> {out_p} ({out_mib:.1f} MiB, {mckp_sum['achieved_bpw']:.3f} bpw) "
        f"in {total_s:.2f}s (P1 {pass1_s:.1f}s, P2 {pass2_s:.1f}s, Rust {dq_res['verify_ms']:.0f}ms) | "
        f"VRAM {peak_vram_mb:.0f} MB | LDLQ={n_ldlq} (avg {avg_ldlq_gain:+.1f}% H-loss), COPY={n_copy_written}, RTN_fb={n_rtn_fb} | "
        f"Rust OK ({dq_res['checked']}/{dq_res['total_quant']}, {dq_res['blocks_verified']} blks, 0 NaN/Inf)"
    )
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description="VerifOpt V4 Direct GPU-Packed Full-Hessian LDLQ+QEP Pipeline")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target-bpw", type=float, default=4.90)
    p.add_argument("--calib", default="results/calib_train.txt")
    p.add_argument("--n-calib-seqs", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--speed-mode", choices=list(SPEED_PRESETS.keys()), default="balanced")
    p.add_argument("--speed-beta", type=float, default=None)
    p.add_argument("--target-lat-us", type=float, default=None)
    p.add_argument("--qtypes", default=",".join(DEFAULT_V4_QTYPES))
    p.add_argument("--emb-min-bpw", type=float, default=5.5)
    p.add_argument("--alpha-qep", type=float, default=0.5)
    p.add_argument("--damp-beta", type=float, default=0.01)
    p.add_argument("--refine-iters", type=int, default=1)
    p.add_argument("--no-gauge", action="store_true")
    p.add_argument("--no-perm", action="store_true")
    p.add_argument("--q8k-tau", type=float, default=1.0)
    p.add_argument("--hw-profile", default="results/hw_profile_rtx5070ti.json")
    p.add_argument("--spec-out", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    cands = [q.strip() for q in args.qtypes.split(",") if q.strip()]
    try:
        run_pipeline_v4(
            args.src, args.out, target_bpw=args.target_bpw, calib_path=args.calib,
            n_calib_seqs=args.n_calib_seqs, seq_len=args.seq_len, microbatch=args.microbatch,
            speed_mode=args.speed_mode, speed_beta=args.speed_beta, target_lat_us=args.target_lat_us,
            candidate_qtypes=cands, emb_min_bpw=args.emb_min_bpw, alpha_qep=args.alpha_qep,
            damp_beta=args.damp_beta, refine_iters=args.refine_iters,
            use_gauge=False if args.no_gauge else None, allow_perm=not args.no_perm,
            q8k_tau=args.q8k_tau, hw_profile_path=args.hw_profile,
            spec_out=args.spec_out, json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[VerifPipeline V4 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
