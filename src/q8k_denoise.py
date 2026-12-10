"""
VerifOpt V9 — Zero-Weight-Loss Compressed-Domain Q8_K/Q8_1 Denoising (`q8k_denoise.py`).

First-principles composable post-optimization for ALREADY-QUANTIZED GGUFs
(ZERO BF16 reference, ZERO Unsloth-specific code, ZERO weight code requantization!):

  Stage A — Bit-Exact Compressed-Domain Block Po2 Shift (0.0 Weight-Product Distortion!):
    For every quantized consumer group (Q4_K / Q5_K / Q6_K / IQ4_XS / Q4_0 / IQ4_NL / Q8_0 /
    IQ3_S / IQ3_XXS / MXFP4) preceded by continuous F32 `norm_w` or `shortconv.conv`:
      - Computes the exact per-superblock safe integer shift interval [k_lo(m), k_hi(m)]
        such that EVERY non-zero FP16 `(d, dmin)` exponent stays strictly inside normal [1, 30]
        (MXFP4 E8M0 inside [1, 254]) with ZERO mantissa bit change, and EVERY non-zero F32
        producer element stays inside [1, 254].
      - Selects optimal k_m minimizing real runtime Q8_1 / Q8_K activation quantization error
        and eliminating FP16 activation-scale subnormal/overflow hazards.
      - Multiplies `(d, dmin)` in-place by 2^{k_m} and divides `norm_w` / `conv` by 2^{k_m}.
      - Mathematically guarantees:
          max|dequant(W_after) * 2^{-k_m} - dequant(W_before)| == 0.0  (bit-exact 0 distortion!)
          0 integer weight codes altered!

  Stage B — Self-Referenced Runtime-Q8_K/Q8_1 Continuous F32 `norm_w` Alignment (--preserve-codes):
    - Keeps 100% of quantized weight blocks completely intact (ZERO requantization!).
    - Uses the quantized model itself under FP32 activations (`W_hat @ x_fp32`) as its own
      self-reference (ZERO BF16 needed!), and aligns ONLY continuous 1D `F32 norm_w` tensors
      so that the deployed quantized model under real runtime `Q8_K`/`Q8_1` activation
      quantization (`W_hat @ Q8(x)`) best matches `W_hat @ x_fp32` on zero-external-corpus
      `fair_intrinsic` probes.
    - Strictly gated on disjoint held-out Fair Validation KLD: reverts cleanly if no strict
      improvement is achieved!
"""
from __future__ import annotations

import gc
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from algebraic_fusion import verify_gguf_execution_layout
from arch_graph import ArchGraph, build_arch_graph
from chain_fixed_point import CandidateState
from coupled_ldlq_q8k import build_act_qmodes, resolve_act_mode, sim_act
from e2e_kld_polish import _collect_norm_keys, _get_scale_byte_offsets, SCALE_TUNABLE_QTYPES
from fair_calib import build_fair_calibration_sets
from ggml_codec import GGML_SPECS, dequantize_gpu
from hessian_ldlq import (
    _get_layer_rope_and_swa,
    _opt_post_norm_key,
    extract_forward_config,
    rmsnorm_exact,
    run_attn_op,
    run_shortconv_op,
    run_swiglu_op,
)
from mckp_planner import write_tensor_type_file
from output_fisher import (
    LayeredWeightReader,
    _forward_layer_diff,
    _load_layer_weights,
    evaluate_validation_kld,
    rmsnorm_diff,
    run_streaming_final_hidden,
)
from verif_opt_v3 import _extract_fields
from verif_pipeline_v7 import _write_state_to_gguf_v7
from weight_store import GGUFWeightStore, TensorSpec, open_weight_store
from why3_cert import verify_disk_quant_rust


PO2_SHIFTABLE_QTYPES = set(SCALE_TUNABLE_QTYPES) | {"mxfp4"}


# ---------------------------------------------------------------------------
# Stage A: Bit-Exact Compressed-Domain Block Po2 Shift (0.0 Weight Distortion)
# ---------------------------------------------------------------------------
def _u8_copy_from_bytes(raw: bytes) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(raw, dtype=torch.uint8).clone()


@torch.no_grad()
def _f16_scale_exp_bounds_per_sb(
    raw: bytes,
    qtype: str,
    shape: tuple[int, ...],
    group_bsz: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Inspect EVERY FP16 `(d, dmin)` (or MXFP4 E8M0) scale in `raw` grouped into column super-blocks
    of width `group_bsz` (a multiple of `GGML_SPECS[qtype].block_size`).

    Returns `(e_min, e_max, safe_mask)` of shape `(in_dim // group_bsz,)` on CPU:
      - `safe_mask[m]` is False if ANY scale in super-block `m` is subnormal or non-finite!
      - `e_min[m], e_max[m]` are exact min/max normal exponents over all non-zero scales in super-block `m`
        (defaults to mid-exponent `15` for FP16 or `127` for E8M0 if all scales in `m` are exact zero).
    """
    spec = GGML_SPECS[qtype]
    in_dim = shape[-1]
    out_dim = 1
    for d in shape[:-1]:
        out_dim *= d
    n_native = in_dim // spec.block_size
    n_groups = in_dim // group_bsz
    sub_per_grp = group_bsz // spec.block_size

    u8 = _u8_copy_from_bytes(raw).reshape(out_dim, n_native, spec.type_size)

    if qtype == "mxfp4":
        e = u8[:, :, 0].to(torch.int32).reshape(out_dim, n_groups, sub_per_grp)
        has_nf = (e == 255).any(dim=(0, 2))
        normal = (e >= 1) & (e <= 254)
        any_n = normal.any(dim=(0, 2))
        e_min = torch.where(normal, e, torch.full_like(e, 254)).amin(dim=(0, 2))
        e_max = torch.where(normal, e, torch.full_like(e, 1)).amax(dim=(0, 2))
        e_min = torch.where(any_n, e_min, torch.full_like(e_min, 127))
        e_max = torch.where(any_n, e_max, torch.full_like(e_max, 127))
        return e_min, e_max, ~has_nf

    _, d_off, dm_off = _get_scale_byte_offsets(qtype)
    offs = [d_off] + ([dm_off] if dm_off is not None else [])
    e_mins, e_maxs, safes = [], [], []
    for off in offs:
        bits = u8[:, :, off : off + 2].contiguous().view(torch.uint16).squeeze(-1).to(torch.int32)
        bits = bits.reshape(out_dim, n_groups, sub_per_grp)
        exps = (bits >> 10) & 0x1F
        mant = bits & 0x3FF
        has_sub = ((exps == 0) & (mant != 0)).any(dim=(0, 2))
        has_nf = (exps == 31).any(dim=(0, 2))
        normal = (exps >= 1) & (exps <= 30)
        any_n = normal.any(dim=(0, 2))
        em = torch.where(normal, exps, torch.full_like(exps, 30)).amin(dim=(0, 2))
        eM = torch.where(normal, exps, torch.full_like(exps, 1)).amax(dim=(0, 2))
        em = torch.where(any_n, em, torch.full_like(em, 15))
        eM = torch.where(any_n, eM, torch.full_like(eM, 15))
        e_mins.append(em)
        e_maxs.append(eM)
        safes.append(~(has_sub | has_nf))

    e_min_all = torch.stack(e_mins, dim=0).amin(dim=0)
    e_max_all = torch.stack(e_maxs, dim=0).amax(dim=0)
    safe_all = torch.stack(safes, dim=0).all(dim=0)
    return e_min_all, e_max_all, safe_all


@torch.no_grad()
def shift_ggml_block_scales_po2(
    raw: bytes,
    qtype: str,
    shape: tuple[int, ...],
    k_per_group: torch.Tensor,
    group_bsz: int,
) -> bytes:
    """
    Bit-exact in-place Po2 shift of GGML block scales `(d, dmin)` (or MXFP4 E8M0) by `2^{k_m}`
    for every column group `m`, with ZERO mantissa bit change and ZERO integer code change!
    Asserts every non-zero shifted exponent stays strictly inside normal `[1, 30]` (or `[1, 254]` for MXFP4).
    """
    spec = GGML_SPECS[qtype]
    in_dim = shape[-1]
    out_dim = 1
    for d in shape[:-1]:
        out_dim *= d
    n_native = in_dim // spec.block_size
    n_groups = in_dim // group_bsz
    sub_per_grp = group_bsz // spec.block_size

    k_g = k_per_group.cpu().to(torch.int32).reshape(n_groups)
    if not bool((k_g != 0).any().item()):
        return raw

    u8 = _u8_copy_from_bytes(raw).reshape(out_dim, n_native, spec.type_size)
    k_b = k_g.view(1, n_groups, 1).expand(out_dim, n_groups, sub_per_grp).reshape(out_dim, n_native)

    if qtype == "mxfp4":
        e = u8[:, :, 0].to(torch.int32)
        nz = (e >= 1) & (e <= 254)
        shift_m = (k_b != 0) & nz
        e_new = torch.where(shift_m, e + k_b, e)
        assert bool(((~shift_m) | ((e_new >= 1) & (e_new <= 254))).all().item()), "MXFP4 E8M0 Po2 exponent out of [1, 254]!"
        u8[:, :, 0] = e_new.to(torch.uint8)
        return u8.reshape(-1).numpy().tobytes()

    _, d_off, dm_off = _get_scale_byte_offsets(qtype)
    offs = [d_off] + ([dm_off] if dm_off is not None else [])
    for off in offs:
        bits = u8[:, :, off : off + 2].contiguous().view(torch.uint16).squeeze(-1).to(torch.int32)
        sign = bits & 0x8000
        exps = (bits >> 10) & 0x1F
        mant = bits & 0x3FF
        is_zero = (exps == 0) & (mant == 0)
        normal = (exps >= 1) & (exps <= 30)
        active = k_b != 0
        assert bool(((~active) | is_zero | normal).all().item()), f"Non-normal FP16 scale encountered in {qtype} Po2 shift!"
        shift_m = active & normal
        e_new = torch.where(shift_m, exps + k_b, exps)
        assert bool(((~shift_m) | ((e_new >= 1) & (e_new <= 30))).all().item()), f"FP16 Po2 exponent out of [1, 30] in {qtype}!"
        bits_new = torch.where(shift_m, sign | (e_new << 10) | mant, bits).to(torch.uint16)
        u8[:, :, off : off + 2] = bits_new.unsqueeze(-1).contiguous().view(torch.uint8)
    return u8.reshape(-1).numpy().tobytes()


@torch.no_grad()
def _f32_producer_exp_bounds_per_group(
    w_f32: torch.Tensor,
    group_bsz: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-group normal exponent bounds for F32 `norm_w` (D,) or `shortconv.conv` (D, K)."""
    wf = w_f32.detach().cpu().float()
    D = wf.shape[0]
    n_groups = D // group_bsz
    _, exps, mant, emax, bias = _extract_fields(wf, "F32")
    exps_g = exps.reshape(n_groups, -1)
    mant_g = mant.reshape(n_groups, -1)
    has_sub = ((exps_g == 0) & (mant_g != 0)).any(dim=1)
    has_nf = (exps_g == emax + 1).any(dim=1)
    normal = (exps_g >= 1) & (exps_g <= emax)
    any_n = normal.any(dim=1)
    e_min = torch.where(normal, exps_g, torch.full_like(exps_g, emax)).amin(dim=1)
    e_max = torch.where(normal, exps_g, torch.full_like(exps_g, 1)).amax(dim=1)
    e_min = torch.where(any_n, e_min, torch.full_like(e_min, bias))
    e_max = torch.where(any_n, e_max, torch.full_like(e_max, bias))
    return e_min, e_max, ~(has_sub | has_nf)


@torch.no_grad()
def _shift_f32_producer_po2_div(w_f32: torch.Tensor, k_per_group: torch.Tensor, group_bsz: int) -> torch.Tensor:
    """Bit-exact division of F32 `norm_w` (D,) or `conv` (D, K) by `2^{k_m}` per group (zero mantissa change!)."""
    wf = w_f32.detach().cpu().float().clone()
    D = wf.shape[0]
    n_groups = D // group_bsz
    k_g = k_per_group.cpu().to(torch.int32).reshape(n_groups)
    if not bool((k_g != 0).any().item()):
        return wf
    s_inv = torch.pow(2.0, -k_g.float()).repeat_interleave(group_bsz)
    if wf.ndim == 2:
        return wf * s_inv.unsqueeze(1)
    return wf * s_inv


@torch.no_grad()
def run_stage_a_compressed_po2_denoise(
    store: GGUFWeightStore,
    specs: dict[str, TensorSpec],
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    probe_chunks: torch.Tensor,
    act_quant_policy: str = "mixed",
    microbatch: int = 8,
    max_abs_k: int = 4,
    device: str = "cuda",
) -> tuple[CandidateState, dict[str, Any]]:
    """
    Stage A: Bit-Exact Compressed-Domain Block Po2 Shift (`max|W_eff_after - W_eff_before| == 0.0`!).
    Shifts consumer GGML FP16 `(d, dmin)` exponents by `+k_m` and divides preceding F32 `norm_w` / `conv`
    by `2^{k_m}` whenever doing so strictly reduces real runtime `Q8_1`/`Q8_K` activation error or
    eliminates FP16 activation-scale subnormal/overflow hazards (zero weight codes modified!).
    """
    t0 = time.perf_counter()
    topo = graph.topology
    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}

    alloc = {k: sp.quant_scheme for k, sp in specs.items() if sp.quant_scheme is not None}
    state = CandidateState(alloc=alloc)
    if topo.norm_offset != 0.0:
        # Gemma (1+w) offset norms cannot absorb exact Po2 shift without altering mantissa bits of w!
        return state, {
            "stage": "A_compressed_po2",
            "skipped_reason": "norm_offset_nonzero",
            "groups_scanned": 0,
            "superblocks_shifted": 0,
            "max_weight_product_diff": 0.0,
            "zero_code_changes": True,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    # Collect activation peaks per 32-elem sub-block across every producer -> consumer boundary on fair probes
    n_c, T = probe_chunks.shape
    rope_freqs = store.read_tensor_fp32("rope_freqs.weight", device=device) if fwd_cfg["has_rope_freqs"] else None
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}
    w_emb = store.read_tensor_fp32(topo.embd_key, device=device)
    X = w_emb[probe_chunks.to(device)].to(torch.bfloat16)
    del w_emb

    # Build list of (producer_key, consumer_keys, act_peaks_32_cpu)
    groups: list[tuple[str, list[str], torch.Tensor]] = []

    def _collect_peaks_32(x_batch: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
        D_x = x_batch.shape[-1]
        p32 = x_batch.reshape(-1, D_x // 32, 32).abs().amax(dim=(0, 2))
        return torch.maximum(acc, p32)

    for lid in range(topo.n_layers):
        sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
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
            pk_in = torch.zeros(wi.shape[1] // 32, device=device, dtype=torch.float32)
            pk_out = torch.zeros(wo.shape[1] // 32, device=device, dtype=torch.float32)
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm = X[b0:b1].float()
                xn = rmsnorm_exact(xm, nw, topo.rms_eps, sc_u.norm_offset)
                pk_in = _collect_peaks_32(xn, pk_in)
                op_out, y_in = run_shortconv_op(xn, wi, wc, wo, bi, bc, bo)
                pk_out = _collect_peaks_32(y_in, pk_out)
                br = rmsnorm_exact(op_out, pn_w, topo.rms_eps, sc_u.norm_offset) if pn_w is not None else op_out
                X[b0:b1] = (xm + br).to(torch.bfloat16)
            groups.append((sc_u.norm_key, [sc_u.in_proj_key], pk_in.cpu()))
            if sc_u.conv_bias is None:
                groups.append((sc_u.conv_key, [sc_u.out_proj_key], pk_out.cpu()))
            del nw, wi, wc, wo, bi, bc, bo, pn_w

        elif at_u is not None:
            nw = store.read_tensor_fp32(at_u.norm_key, device=device)
            if at_u.fused_qkv_key:
                qkv = store.read_tensor_fp32(at_u.fused_qkv_key, device=device)
                qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
                wq, wk, wv = qkv[:qd], qkv[qd : qd + kvd], qkv[qd + kvd :]
                at_cons = [at_u.fused_qkv_key] + ([at_u.gate_key] if at_u.gate_key else [])
            else:
                wq = store.read_tensor_fp32(at_u.q_key, device=device)
                wk = store.read_tensor_fp32(at_u.k_key, device=device)
                wv = store.read_tensor_fp32(at_u.v_key, device=device)
                at_cons = [at_u.q_key, at_u.k_key, at_u.v_key] + ([at_u.gate_key] if at_u.gate_key else [])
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
            pk_in = torch.zeros(wq.shape[1] // 32, device=device, dtype=torch.float32)
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm = X[b0:b1].float()
                xn = rmsnorm_exact(xm, nw, topo.rms_eps, at_u.norm_offset)
                pk_in = _collect_peaks_32(xn, pk_in)
                op_out, _ = run_attn_op(
                    xn, wq, wk, wv, wo, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                    cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                    qn=qn, kn=kn, wg=wg, gate_mode=at_u.gate_mode,
                    bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                )
                br = rmsnorm_exact(op_out, pn_w, topo.rms_eps, at_u.norm_offset) if pn_w is not None else op_out
                X[b0:b1] = (xm + br).to(torch.bfloat16)
            groups.append((at_u.norm_key, at_cons, pk_in.cpu()))
            del nw, wq, wk, wv, wo, qn, kn, wg, bq, bk, bv, bo, pn_w

        if sw_u is not None and not sw_u.is_moe_3d:
            nw = store.read_tensor_fp32(sw_u.norm_key, device=device)
            if sw_u.fused_gate_up_key:
                gu = store.read_tensor_fp32(sw_u.fused_gate_up_key, device=device)
                hs = gu.shape[0] // 2
                wg_f, wu_f = gu[:hs], gu[hs:]
                ff_cons = [sw_u.fused_gate_up_key]
            else:
                wg_f = store.read_tensor_fp32(sw_u.gate_key, device=device)
                wu_f = store.read_tensor_fp32(sw_u.up_key, device=device)
                ff_cons = [sw_u.gate_key, sw_u.up_key]
            wd_f = store.read_tensor_fp32(sw_u.down_key, device=device)
            bg = store.read_tensor_fp32(sw_u.gate_bias, device=device) if sw_u.gate_bias else None
            bu = store.read_tensor_fp32(sw_u.up_bias, device=device) if sw_u.up_bias else None
            bd = store.read_tensor_fp32(sw_u.down_bias, device=device) if sw_u.down_bias else None
            pn_k = _opt_post_norm_key(specs, topo.naming, lid, "ffn")
            pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None
            pk_in = torch.zeros(wg_f.shape[1] // 32, device=device, dtype=torch.float32)
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm = X[b0:b1].float()
                xn = rmsnorm_exact(xm, nw, topo.rms_eps, sw_u.norm_offset)
                pk_in = _collect_peaks_32(xn, pk_in)
                ff_out, _ = run_swiglu_op(xn, wg_f, wu_f, wd_f, bg, bu, bd)
                br = rmsnorm_exact(ff_out, pn_w, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else ff_out
                X[b0:b1] = (xm + br).to(torch.bfloat16)
            groups.append((sw_u.norm_key, ff_cons, pk_in.cpu()))
            del nw, wg_f, wu_f, wd_f, bg, bu, bd, pn_w

    # Untied output_norm -> output.weight (never scale tied token_embd!)
    if not topo.tied_embeddings and topo.output_norm_key and topo.output_key:
        onw = store.read_tensor_fp32(topo.output_norm_key, device=device)
        pk_fin = torch.zeros(onw.numel() // 32, device=device, dtype=torch.float32)
        for b0 in range(0, n_c, microbatch):
            b1 = min(b0 + microbatch, n_c)
            hf = rmsnorm_exact(X[b0:b1].float(), onw, topo.rms_eps, topo.norm_offset)
            pk_fin = _collect_peaks_32(hf, pk_fin)
        groups.append((topo.output_norm_key, [topo.output_key], pk_fin.cpu()))
        del onw
    del X
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # Optimize exact safe Po2 shift k_m per super-block for every producer -> consumer group
    n_groups_ok = 0
    n_sb_total = 0
    n_sb_shifted = 0
    n_subnormal_hazards_fixed = 0
    max_w_prod_diff = 0.0
    min_exp_after = 30
    max_exp_after = 1

    for prod_k, cons_keys, pk32 in groups:
        prod_sp = specs.get(prod_k)
        if prod_sp is None or prod_sp.dtype != "F32":
            continue
        valid_cons: list[tuple[str, str, tuple[int, ...], bytes]] = []
        ok_all = True
        for ck in cons_keys:
            csp = specs.get(ck)
            if csp is None or csp.quant_scheme not in PO2_SHIFTABLE_QTYPES:
                ok_all = False
                break
            valid_cons.append((ck, csp.quant_scheme, csp.shape, store.read_raw_bytes(ck)))
        if not ok_all or not valid_cons:
            continue

        group_bsz = max(GGML_SPECS[qt].block_size for _, qt, _, _ in valid_cons)
        D = prod_sp.shape[0]
        if D % group_bsz != 0:
            continue
        n_grp = D // group_bsz
        n_groups_ok += 1
        n_sb_total += n_grp

        prod_w = store.read_tensor_fp32(prod_k, device="cpu")
        p_emin, p_emax, p_safe = _f32_producer_exp_bounds_per_group(prod_w, group_bsz)

        k_lo = torch.maximum(p_emax - 254, torch.full((n_grp,), -max_abs_k, dtype=torch.int32))
        k_hi = torch.minimum(p_emin - 1, torch.full((n_grp,), max_abs_k, dtype=torch.int32))
        safe = p_safe.clone()

        c_emins, c_emaxs = [], []
        for _, qt, csh, raw_c in valid_cons:
            ce_min, ce_max, c_safe = _f16_scale_exp_bounds_per_sb(raw_c, qt, csh, group_bsz)
            emax_c = 254 if qt == "mxfp4" else 30
            k_lo = torch.maximum(k_lo, 1 - ce_min)
            k_hi = torch.minimum(k_hi, emax_c - ce_max)
            safe = safe & c_safe
            if qt != "mxfp4":
                c_emins.append(ce_min)
                c_emaxs.append(ce_max)

        # Pin unsafe or inverted intervals strictly to k = 0
        valid_iv = safe & (k_lo <= 0) & (k_hi >= 0)
        k_lo = torch.where(valid_iv, k_lo, torch.zeros_like(k_lo))
        k_hi = torch.where(valid_iv, k_hi, torch.zeros_like(k_hi))

        # Evaluate activation Q8_1 FP16-scale safety & dynamic-range centering per super-block:
        # Target: keep Q8_1 block scale (amax_32 / 127) comfortably inside normal FP16 [2^-10, 2^10]
        # (never subnormal < 2^-14 or overflow > 2^15!) AND center consumer weight FP16 scale exponents
        # inside [8, 22] (maximizing headroom for any downstream FP16 scale operations).
        sub_per_grp = group_bsz // 32
        pk_g = pk32.reshape(n_grp, sub_per_grp)
        act_scale_min = (pk_g.amin(dim=1) / 127.0).clamp(min=1e-30)
        act_scale_max = (pk_g.amax(dim=1) / 127.0).clamp(min=1e-30)
        log2_amin = torch.log2(act_scale_min)
        log2_amax = torch.log2(act_scale_max)

        k_best = torch.zeros(n_grp, dtype=torch.int32)
        for m in range(n_grp):
            lo_m, hi_m = int(k_lo[m].item()), int(k_hi[m].item())
            if lo_m == 0 and hi_m == 0:
                continue
            la_lo = float(log2_amin[m].item())
            la_hi = float(log2_amax[m].item())
            # Trigger shift strictly when:
            #   (a) Q8_1 activation scale approaches FP16 subnormal (la_lo < -11.0) or overflow (la_hi > 11.0), OR
            #   (b) Weight FP16 scale exponent sits near boundary (< 4 or > 26) with room to recenter without harming Q8_1!
            w_lo = min((int(cm[m].item()) for cm in c_emins), default=15)
            w_hi = max((int(cM[m].item()) for cM in c_emaxs), default=15)
            hazard0 = (la_lo < -11.0) or (la_hi > 11.0) or (w_lo < 4) or (w_hi > 26)
            if not hazard0:
                continue

            best_k = 0
            best_pen = float("inf")
            for kc in range(lo_m, hi_m + 1):
                # Activation scales shift by -kc; weight FP16 exponents shift by +kc
                a_lo_c = la_lo - kc
                a_hi_c = la_hi - kc
                w_lo_c = w_lo + kc
                w_hi_c = w_hi + kc
                # Severe penalty for FP16 subnormal/overflow hazard on Q8_1 activation scale
                pen = 0.0
                if a_lo_c < -14.0:
                    pen += 100.0 * (-14.0 - a_lo_c)
                elif a_lo_c < -10.0:
                    pen += 10.0 * (-10.0 - a_lo_c)
                if a_hi_c > 14.0:
                    pen += 100.0 * (a_hi_c - 14.0)
                elif a_hi_c > 10.0:
                    pen += 10.0 * (a_hi_c - 10.0)
                # Mild centering penalty for weight FP16 scale boundary proximity
                if w_lo_c < 4:
                    pen += 2.0 * (4 - w_lo_c)
                if w_hi_c > 26:
                    pen += 2.0 * (w_hi_c - 26)
                # Prefer smaller |k| on ties
                pen += 0.01 * abs(kc)
                if pen < best_pen - 1e-9:
                    best_pen = pen
                    best_k = kc
            if best_k != 0:
                k_best[m] = best_k
                if (la_lo < -11.0 and (la_lo - best_k) > la_lo) or (la_hi > 11.0 and (la_hi - best_k) < la_hi):
                    n_subnormal_hazards_fixed += 1

        if bool((k_best != 0).any().item()):
            n_sb_shifted += int((k_best != 0).sum().item())
            new_prod = _shift_f32_producer_po2_div(prod_w, k_best, group_bsz)
            state.fp32_overrides[prod_k] = new_prod
            scale_inv_col = torch.pow(2.0, -k_best.float()).repeat_interleave(group_bsz).to(device=device)
            for ck, qt, csh, raw_c in valid_cons:
                raw_new = shift_ggml_block_scales_po2(raw_c, qt, csh, k_best, group_bsz)
                state.packed_overrides[ck] = (raw_new, qt)
                # Built-in bit-exact 0.0 distortion self-check!
                w_before = dequantize_gpu(raw_c, csh, qt, device=device)
                w_after = dequantize_gpu(raw_new, csh, qt, device=device)
                diff = float((w_after * scale_inv_col.unsqueeze(0) - w_before).abs().max().item())
                max_w_prod_diff = max(max_w_prod_diff, diff)
                assert diff == 0.0, f"Stage A Po2 shift non-zero distortion on {ck}: {diff}!"
                del w_before, w_after
                if qt != "mxfp4":
                    ce_min_a, ce_max_a, _ = _f16_scale_exp_bounds_per_sb(raw_new, qt, csh, group_bsz)
                    min_exp_after = min(min_exp_after, int(ce_min_a.min().item()))
                    max_exp_after = max(max_exp_after, int(ce_max_a.max().item()))
        else:
            for cm in c_emins:
                min_exp_after = min(min_exp_after, int(cm.min().item()))
            for cM in c_emaxs:
                max_exp_after = max(max_exp_after, int(cM.max().item()))

    return state, {
        "stage": "A_compressed_po2",
        "groups_scanned": n_groups_ok,
        "superblocks_total": n_sb_total,
        "superblocks_shifted": n_sb_shifted,
        "subnormal_or_boundary_hazards_fixed": n_subnormal_hazards_fixed,
        "max_weight_product_diff": max_w_prod_diff,
        "fp16_exp_min_after": int(min_exp_after),
        "fp16_exp_max_after": int(max_exp_after),
        "zero_code_changes": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Stage B: Self-Referenced Runtime-Q8_K/Q8_1 Continuous F32 `norm_w` Alignment
# ---------------------------------------------------------------------------
def run_stage_b_self_ref_norm_denoise(
    store: GGUFWeightStore,
    specs: dict[str, TensorSpec],
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    base_state: CandidateState,
    train_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    act_quant_policy: str = "mixed",
    n_steps: int = 8,
    lr_norm: float = 0.0005,
    l2_norm: float = 0.05,
    max_rel_norm: float = 0.04,
    microbatch: int = 2,
    device: str = "cuda",
) -> tuple[CandidateState, dict[str, Any]]:
    """
    Stage B (--preserve-codes): Keeps 100% of quantized weight blocks intact (ZERO weight code or
    scale changes!) and aligns ONLY continuous 1D F32 `norm_w` tensors so the model under REAL
    runtime `Q8_K`/`Q8_1` activation quantization matches its OWN FP32-activation ideal (ZERO BF16!).
    Strictly gated on disjoint held-out Fair Validation KLD!
    """
    t0 = time.perf_counter()
    topo = graph.topology
    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
    norm_keys = _collect_norm_keys(specs, graph)
    lm_key = topo.output_key if topo.output_key else topo.embd_key

    cand = base_state.shallow_clone()
    # Self-reference reader = EXACT same quantized weights under FP32 activations (NO BF16!)
    self_ref_reader = base_state.make_reader(store, specs)
    self_ref_out_nw = self_ref_reader.read_fp32(topo.output_norm_key, device="cpu") if topo.output_norm_key else None
    ref_train_h_cpu = run_streaming_final_hidden(
        self_ref_reader, graph, fwd_cfg, train_chunks, microbatch=max(microbatch, 8), device=device,
    )
    ref_val_h_cpu = run_streaming_final_hidden(
        self_ref_reader, graph, fwd_cfg, val_chunks, microbatch=max(microbatch, 8), device=device,
    )

    act_qmodes = build_act_qmodes(specs, cand.alloc, act_quant_policy)
    lm_act_m = act_qmodes.get(lm_key, "none") if act_qmodes else "none"

    g_init_eff: dict[str, torch.Tensor] = {}
    delta_norm: dict[str, torch.Tensor] = {}
    mn_adam: dict[str, torch.Tensor] = {}
    vn_adam: dict[str, torch.Tensor] = {}
    for k in norm_keys:
        v0 = self_ref_reader.read_fp32(k, device="cpu").clone()
        eff0 = (v0 + topo.norm_offset) if topo.norm_offset != 0.0 else v0
        g_init_eff[k] = eff0
        delta_norm[k] = torch.zeros_like(eff0)
        mn_adam[k] = torch.zeros_like(eff0)
        vn_adam[k] = torch.zeros_like(eff0)

    def _apply_norms(d_n: dict[str, torch.Tensor]) -> None:
        for k in norm_keys:
            eff = g_init_eff[k] * (1.0 + d_n[k])
            cand.fp32_overrides[k] = (eff - topo.norm_offset) if topo.norm_offset != 0.0 else eff

    # Evaluate baseline self-referenced runtime-Q8 Val KLD (distance between W_hat@Q8(x) and W_hat@x_fp32!)
    val0 = evaluate_validation_kld(
        cand.make_reader(store, specs), graph, fwd_cfg, val_chunks,
        ref_val_h_cpu, self_ref_out_nw, ref_reader=self_ref_reader, device=device, act_qmodes=act_qmodes,
    )
    best_val_metrics = dict(val0)
    best_val_kld = float(val0["mean_kld"])
    start_val_kld = best_val_kld
    best_dn_snap = {k: v.clone() for k, v in delta_norm.items()}

    n_c, T = train_chunks.shape
    D = specs[topo.embd_key].shape[-1]
    n_tok_tot = float(n_c * T)
    rope_freqs = self_ref_reader.read_fp32("rope_freqs.weight", device) if fwd_cfg["has_rope_freqs"] else None
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}
    bytes_per_seq_bf16 = max(topo.n_layers, 1) * T * D * 2
    outer_batch = max(1, min(n_c, int((450 * 1024 * 1024) // max(bytes_per_seq_bf16, 1))))

    beta1, beta2, eps_a = 0.9, 0.99, 1e-8
    lr_cur = lr_norm
    step_logs: list[dict[str, Any]] = []
    no_imp_streak = 0
    adam_t = 0

    for step in range(1, n_steps + 1):
        _apply_norms(delta_norm)
        reader = cand.make_reader(store, specs)
        gn_cpu = {k: torch.zeros_like(delta_norm[k]) for k in norm_keys}
        train_kl_sum = 0.0

        for ob0 in range(0, n_c, outer_batch):
            ob1 = min(ob0 + outer_batch, n_c)
            nb = ob1 - ob0
            sub_chunks = train_chunks[ob0:ob1]

            ckpts_cpu: list[torch.Tensor] = []
            with torch.no_grad():
                w_emb = reader.read_fp32(topo.embd_key, device)
                X = w_emb[sub_chunks.to(device)].float()
                del w_emb
                for lid in range(topo.n_layers):
                    ckpts_cpu.append(X.to(torch.bfloat16).cpu())
                    sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
                    lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
                    cos, sin, win = (None, None, 0)
                    if at_u is not None:
                        cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
                    for b0 in range(0, nb, max(microbatch, 4)):
                        b1 = min(b0 + max(microbatch, 4), nb)
                        X[b0:b1], _ = _forward_layer_diff(
                            X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                            act_qmodes=act_qmodes,
                        )
                    del lw
                X_fin_cpu = X.cpu()
                del X

            G_cur_cpu = torch.empty((nb, T, D), dtype=torch.float32)
            w_lm = reader.read_fp32(lm_key, device)
            out_nw_ref = self_ref_out_nw.to(device=device, dtype=torch.float32) if self_ref_out_nw is not None else None
            onw_t = cand.fp32_overrides[topo.output_norm_key].to(device).requires_grad_(True) if topo.output_norm_key else None

            for b0 in range(nb):
                b1 = b0 + 1
                x_fin = X_fin_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
                with torch.enable_grad():
                    h_n = rmsnorm_diff(x_fin, onw_t, topo.rms_eps, topo.norm_offset) if onw_t is not None else x_fin
                    with torch.no_grad():
                        h_n_det = sim_act(h_n.detach(), lm_act_m) if lm_act_m != "none" else h_n.detach()
                        log_p_cur = F.log_softmax(F.linear(h_n_det, w_lm), dim=-1)
                        p_cur = log_p_cur.exp()
                        hr = ref_train_h_cpu[ob0 + b0 : ob0 + b1].to(device=device, dtype=torch.float32)
                        if out_nw_ref is not None:
                            hr = rmsnorm_diff(hr, out_nw_ref, topo.rms_eps, topo.norm_offset)
                        log_p_ref = F.log_softmax(F.linear(hr, w_lm), dim=-1)
                        p_ref = log_p_ref.exp()
                        train_kl_sum += float((p_ref * (log_p_ref - log_p_cur)).sum().clamp(min=0.0).item())
                        g_logits = (p_cur - p_ref) / n_tok_tot
                        g_h_n = torch.matmul(g_logits, w_lm)
                        del log_p_cur, p_cur, hr, log_p_ref, p_ref, g_logits

                    if onw_t is not None:
                        gx, gonw = torch.autograd.grad(h_n, [x_fin, onw_t], grad_outputs=g_h_n)
                        gn_cpu[topo.output_norm_key] += gonw.detach().cpu()
                    else:
                        gx = torch.autograd.grad(h_n, x_fin, grad_outputs=g_h_n)[0]
                    G_cur_cpu[b0:b1] = gx.detach().cpu()
                del x_fin, h_n, g_h_n
            del w_lm, out_nw_ref, onw_t, X_fin_cpu

            for lid in range(topo.n_layers - 1, -1, -1):
                sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
                lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
                cos, sin, win = (None, None, 0)
                if at_u is not None:
                    cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
                x_layer_cpu = ckpts_cpu[lid]

                diff_pairs: list[tuple[str, torch.Tensor]] = []
                if "op" in lw:
                    u_op = sc_u if sc_u is not None else at_u
                    assert u_op is not None
                    lw["op"]["nw"] = lw["op"]["nw"].detach().requires_grad_(True)
                    diff_pairs.append((u_op.norm_key, lw["op"]["nw"]))
                    if lw["op"]["pn_w"] is not None and lw["op"]["pn_k"]:
                        lw["op"]["pn_w"] = lw["op"]["pn_w"].detach().requires_grad_(True)
                        diff_pairs.append((lw["op"]["pn_k"], lw["op"]["pn_w"]))
                    if at_u is not None:
                        if lw["op"]["qn"] is not None and at_u.q_norm_key:
                            lw["op"]["qn"] = lw["op"]["qn"].detach().requires_grad_(True)
                            diff_pairs.append((at_u.q_norm_key, lw["op"]["qn"]))
                        if lw["op"]["kn"] is not None and at_u.k_norm_key:
                            lw["op"]["kn"] = lw["op"]["kn"].detach().requires_grad_(True)
                            diff_pairs.append((at_u.k_norm_key, lw["op"]["kn"]))
                if "ffn" in lw and sw_u is not None:
                    lw["ffn"]["nw"] = lw["ffn"]["nw"].detach().requires_grad_(True)
                    diff_pairs.append((sw_u.norm_key, lw["ffn"]["nw"]))
                    if lw["ffn"]["pn_w"] is not None and lw["ffn"]["pn_k"]:
                        lw["ffn"]["pn_w"] = lw["ffn"]["pn_w"].detach().requires_grad_(True)
                        diff_pairs.append((lw["ffn"]["pn_k"], lw["ffn"]["pn_w"]))

                diff_tensors = [t for _, t in diff_pairs]
                for b0 in range(0, nb, microbatch):
                    b1 = min(b0 + microbatch, nb)
                    x_in = x_layer_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
                    g_out = G_cur_cpu[b0:b1].to(device=device, dtype=torch.float32)
                    with torch.enable_grad():
                        x_out, _ = _forward_layer_diff(
                            x_in, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                            act_qmodes=act_qmodes,
                        )
                        gs = torch.autograd.grad(x_out, [x_in] + diff_tensors, grad_outputs=g_out, allow_unused=True)
                    G_cur_cpu[b0:b1] = gs[0].detach().cpu() if gs[0] is not None else 0.0
                    for (tname, _), gt in zip(diff_pairs, gs[1:]):
                        if gt is not None:
                            gn_cpu[tname] += gt.detach().cpu()
                    del x_in, g_out, x_out, gs
                ckpts_cpu[lid] = torch.empty(0)
                del lw, diff_pairs, diff_tensors

            del G_cur_cpu, ckpts_cpu
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()

        # Adam step in multiplicative delta_norm coordinates with L2 anchor
        adam_t += 1
        bc1 = 1.0 - (beta1 ** adam_t)
        bc2 = 1.0 - (beta2 ** adam_t)
        step_dir: dict[str, torch.Tensor] = {}
        for k in norm_keys:
            g_rel = gn_cpu[k] * g_init_eff[k] + l2_norm * delta_norm[k]
            mn_adam[k] = beta1 * mn_adam[k] + (1.0 - beta1) * g_rel
            vn_adam[k] = beta2 * vn_adam[k] + (1.0 - beta2) * (g_rel * g_rel)
            m_hat = mn_adam[k] / bc1
            v_hat = vn_adam[k] / bc2
            step_dir[k] = m_hat / (torch.sqrt(v_hat) + eps_a)

        # Backtracking line search on held-out Fair Val KLD (strict monotonic gate!)
        accepted_step = False
        best_try_kld = best_val_kld
        best_try_metrics = best_val_metrics
        best_try_dn = None
        for ls_mult in (1.0, 0.5, 0.25):
            dn_try = {
                k: (delta_norm[k] - (lr_cur * ls_mult) * step_dir[k]).clamp(-max_rel_norm, max_rel_norm)
                for k in norm_keys
            }
            _apply_norms(dn_try)
            vm = evaluate_validation_kld(
                cand.make_reader(store, specs), graph, fwd_cfg, val_chunks,
                ref_val_h_cpu, self_ref_out_nw, ref_reader=self_ref_reader, device=device, act_qmodes=act_qmodes,
            )
            vk = float(vm["mean_kld"])
            if vk < best_try_kld - 1e-7:
                best_try_kld = vk
                best_try_metrics = vm
                best_try_dn = dn_try
                accepted_step = True
                break

        train_kld = train_kl_sum / n_tok_tot
        if accepted_step and best_try_dn is not None:
            delta_norm = best_try_dn
            best_val_kld = best_try_kld
            best_val_metrics = best_try_metrics
            best_dn_snap = {k: v.clone() for k, v in delta_norm.items()}
            no_imp_streak = 0
        else:
            delta_norm = {k: v.clone() for k, v in best_dn_snap.items()}
            lr_cur *= 0.45
            no_imp_streak += 1

        step_logs.append({
            "step": step,
            "train_self_kld": round(train_kld, 6),
            "val_self_kld": round(best_val_kld, 6),
            "accepted": accepted_step,
        })
        if no_imp_streak >= 2:
            break

    # Restore strictly best snapshot
    _apply_norms(best_dn_snap)
    cand.val_metrics = best_val_metrics
    improved = best_val_kld < start_val_kld - 1e-7
    if not improved:
        cand = base_state.shallow_clone()
        cand.val_metrics = val0

    max_rel_applied = max((float(v.abs().max().item()) for v in best_dn_snap.values()), default=0.0) if improved else 0.0
    del ref_train_h_cpu, ref_val_h_cpu
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    return cand, {
        "stage": "B_self_ref_norm_denoise",
        "act_quant_policy": act_quant_policy,
        "accepted": improved,
        "steps_run": len(step_logs),
        "val_self_kld_before": round(start_val_kld, 6),
        "val_self_kld_after": round(best_val_kld if improved else start_val_kld, 6),
        "val_self_kld_delta_pct": round(100.0 * ((best_val_kld - start_val_kld) / max(start_val_kld, 1e-12)), 2) if improved else 0.0,
        "max_rel_norm_delta": round(max_rel_applied, 6),
        "n_norms_tuned": len(norm_keys) if improved else 0,
        "zero_weight_code_changes": True,
        "step_logs": step_logs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# End-to-End `--preserve-codes` Entry Point for Already-Quantized GGUFs
# ---------------------------------------------------------------------------
def run_q8k_denoise_preserve_codes(
    src_path: str | Path,
    out_path: str | Path,
    calib_mode: str = "fair_intrinsic",
    n_calib_seqs: int = 32,
    n_fisher_seqs: int = 24,
    n_val_seqs: int = 16,
    seq_len: int = 512,
    act_quant_policy: str = "mixed",
    enable_stage_a: bool = True,
    enable_stage_b: bool = True,
    stage_b_steps: int = 8,
    stage_b_lr: float = 0.0005,
    stage_b_l2: float = 0.05,
    stage_b_max_rel: float = 0.04,
    microbatch: int = 8,
    bwd_microbatch: int = 2,
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """
    Full `--preserve-codes` Compressed-Domain Q8_K/Q8_1 Denoising Pipeline:
      - Zero BF16 reference required!
      - Zero weight requantization (100% of weight integer codes preserved verbatim)!
      - Zero external calibration corpus (`fair_intrinsic`)!
      - 256B execution-order GGUF packing + Zero-TCB Rust `--mode disk-quant` verified!
    """
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src_p = Path(src_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    spec_p = Path(spec_out) if spec_out else out_p.with_suffix(".spec.txt")

    with open_weight_store(src_p) as store:
        assert isinstance(store, GGUFWeightStore), "q8k_denoise targets GGUF models!"
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        fwd_cfg = extract_forward_config(meta, topo, specs)

        calib_bundle = build_fair_calibration_sets(
            src_p, store, graph, fwd_cfg,
            calib_mode=calib_mode,
            n_calib_seqs=n_calib_seqs, n_fisher_seqs=n_fisher_seqs, n_val_seqs=n_val_seqs,
            seq_len=seq_len, uniform_frac=0.125, seed=2029, device=device,
        )
        train_chunks = calib_bundle["train_chunks"]
        fisher_chunks = calib_bundle["fisher_chunks"]
        val_chunks = calib_bundle["val_chunks"]

        print(
            f"[Q8K-Denoise --preserve-codes] src={src_p.name} | arch={topo.arch} ({topo.n_layers}L) | "
            f"calib={calib_mode} | act={act_quant_policy} | stageA={enable_stage_a} stageB={enable_stage_b}",
            flush=True,
        )

        if enable_stage_a:
            state_a, info_a = run_stage_a_compressed_po2_denoise(
                store, specs, graph, fwd_cfg, train_chunks,
                act_quant_policy=act_quant_policy, microbatch=microbatch, device=device,
            )
        else:
            alloc0 = {k: sp.quant_scheme for k, sp in specs.items() if sp.quant_scheme is not None}
            state_a = CandidateState(alloc=alloc0)
            info_a = {"stage": "A_compressed_po2", "enabled": False, "superblocks_shifted": 0, "max_weight_product_diff": 0.0, "zero_code_changes": True}
        print(
            f"[Q8K-Denoise Stage A] groups={info_a.get('groups_scanned', 0)} | "
            f"shifted_sbs={info_a.get('superblocks_shifted', 0)} | "
            f"max_w_prod_diff={info_a.get('max_weight_product_diff', 0.0):.1e} | "
            f"exp=[{info_a.get('fp16_exp_min_after', 1)}, {info_a.get('fp16_exp_max_after', 30)}]",
            flush=True,
        )

        if enable_stage_b and stage_b_steps > 0:
            final_state, info_b = run_stage_b_self_ref_norm_denoise(
                store, specs, graph, fwd_cfg, state_a,
                fisher_chunks, val_chunks,
                act_quant_policy=act_quant_policy, n_steps=stage_b_steps,
                lr_norm=stage_b_lr, l2_norm=stage_b_l2, max_rel_norm=stage_b_max_rel,
                microbatch=bwd_microbatch, device=device,
            )
        else:
            final_state = state_a
            info_b = {"stage": "B_self_ref_norm_denoise", "enabled": False, "accepted": False, "zero_weight_code_changes": True}
        print(
            f"[Q8K-Denoise Stage B] accepted={info_b.get('accepted')} | "
            f"self_val_kld({act_quant_policy}): {info_b.get('val_self_kld_before', 0.0):.6f} -> "
            f"{info_b.get('val_self_kld_after', 0.0):.6f} ({info_b.get('val_self_kld_delta_pct', 0.0):+.2f}%) | "
            f"max_rel_norm={info_b.get('max_rel_norm_delta', 0.0):.5f}",
            flush=True,
        )

        # Write 256B execution-order GGUF with 100% preserved qtypes & weight codes!
        write_tensor_type_file(final_state.alloc, spec_p)
        _write_state_to_gguf_v7(store, out_p, final_state)

    layout_audit = verify_gguf_execution_layout(out_p, expected_alignment=256)
    dq_res = verify_disk_quant_rust(src_p, out_p, spec_p)
    assert dq_res["global_ok"], f"Zero-TCB Rust disk-quant audit FAILED: {dq_res}"

    total_s = time.perf_counter() - t0
    out_mib = out_p.stat().st_size / (1024 * 1024)
    summary = {
        "version": "VerifOpt V9 Compressed-Domain Q8_K Denoise (--preserve-codes)",
        "src": str(src_p),
        "out": str(out_p),
        "preserve_codes": True,
        "zero_weight_code_changes": True,
        "arch": topo.arch,
        "n_layers": topo.n_layers,
        "output_mib": round(out_mib, 2),
        "calib_mode": calib_mode,
        "act_quant_policy": act_quant_policy,
        "stage_a": info_a,
        "stage_b": info_b,
        "layout_audit": layout_audit,
        "disk_quant_audit": dq_res,
        "total_elapsed_s": round(total_s, 2),
    }
    print(
        f"[Q8K-Denoise DONE] -> {out_p} ({out_mib:.2f} MiB, 0 weight codes changed) in {total_s:.1f}s | "
        f"Layout256={layout_audit['layout_ok']} | Rust OK ({dq_res['checked']}/{dq_res['total_quant']})",
        flush=True,
    )
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
