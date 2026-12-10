"""
VerifOpt V7 — End-to-End Differentiable Compressed-Domain Logit-KLD Polish (`e2e_kld_polish.py`).

Directly optimizes the ACTUAL UNMODIFIED GGML quantized blocks + continuous F32 `norm_w` parameters
against reference model logits p_ref on Domain-Fair probes (< 5 GB VRAM, bit-exact 0.0 diff vs
`gguf.quants.dequantize`, 0 NaN/Inf, strictly gated on held-out Multi-Domain Fair Validation KLD!):

  Stage 1 (`optimize_joint_norms_and_scales_e2e`):
    Jointly optimizes ALL F32 1D `norm_w` vectors AND the exact IEEE-754 FP16 super-block `(d, dmin)`
    scales of every quantized linear projection (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q4_0`, `IQ4_NL`,
    `Q8_0`, `IQ3_S`) using Straight-Through Estimator (STE) + exact IEEE-754 FP16 byte snapping at every
    step, with L2 trust-region anchoring in scale-invariant multiplicative coordinates:
        d_latent = d_0 * (1 + delta_d),   |delta_d| <= max_rel_d,   d_disk = safe_f16(d_latent)
    Uses the exact zero-unpack gradient identity:
      - Single-scale formats (W = d * U):       d KL / d delta_d    = (d_0 / d_disk) * <G_W, W_hat>
      - Affine K-quants (W = d * U - dmin * V): d KL / d delta_d    = (d_0 / d_disk) * <G_W, W_hat + dmin_disk * V>
                                                d KL / d delta_dmin = -dmin_0 * <G_W, V>

  Stage 2 (`polish_boundary_code_flips_e2e`):
    Uses exact backpropagated end-to-end logit KL gradients G_l = d KL / d W_hat_l + Fair Fisher gamma_fair
    + Fair Hessian diagonal h_fair to score adjacent integer code flips `q -> q +/- 1` inside every block:
        Delta KL_{ij}(s) ~= G_{l, ij} * delta_{ij}(s) + 0.5 * c_curv * gamma_{l, i}^{fair} * h_{l, j}^{fair} * delta_{ij}(s)^2
    Selects at most 1 strictly-improving flip per 32-element sub-block (minimizing cross-term interference),
    line-searches global flip sparsity on exact bit-packed GGML bytes, and commits STRICTLY iff held-out
    Multi-Domain Fair Validation KLD decreases!
"""
from __future__ import annotations

import gc
import math
import time
import warnings
from typing import Any

import torch
import torch.nn.functional as F

from arch_graph import ArchGraph
from chain_fixed_point import CandidateState
from coupled_ldlq_q8k import build_act_qmodes, sim_act
from ggml_codec import (
    GGML_SPECS,
    _MXFP4_SORTED_CODES,
    _MXFP4_SORTED_VALS,
    _e8m0_to_fp32_half_torch,
    _f16_to_u8_pair,
    _get_const,
    _pack_q4k_scales_gpu,
    _pack_q6k_from_params,
    _pack_iq4_xs_from_params,
    _q4k_unpack_scale_min_gpu,
    _safe_f16,
    _unpack_iq4_xs_full,
    _unpack_q4k_q5k_full,
    _unpack_q6k_full,
    dequantize_gpu,
)
from hessian_ldlq import _get_layer_rope_and_swa, _opt_post_norm_key
from output_fisher import (
    LayeredWeightReader,
    _forward_layer_diff,
    _load_layer_weights,
    build_cached_val_ref,
    evaluate_validation_kld,
    rmsnorm_diff,
)
from weight_store import GGUFWeightStore, TensorSpec


SCALE_TUNABLE_QTYPES = ("q4_K", "q5_K", "q6_K", "iq4_xs", "q4_0", "iq4_nl", "q8_0", "iq3_s", "iq3_xxs")
CODE_FLIP_QTYPES = ("q4_K", "q5_K", "q6_K", "iq4_xs", "q4_0", "iq4_nl", "mxfp4", "q8_0")


def _raw_to_u8_gpu(raw: bytes, device: str | torch.device) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(raw, dtype=torch.uint8).to(device=device)


def _get_scale_byte_offsets(qtype: str) -> tuple[int, int, int | None]:
    """Return (type_size, d_byte_off, dmin_byte_off_or_None) for FP16 scale-tunable GGML formats."""
    ts = GGML_SPECS[qtype].type_size
    if qtype in ("q4_K", "q5_K"):
        return ts, 0, 2
    if qtype == "q6_K":
        return ts, 208, None
    if qtype in ("iq4_xs", "q4_0", "iq4_nl", "q8_0", "iq3_s", "iq3_xxs"):
        return ts, 0, None
    raise ValueError(f"Unsupported FP16 scale qtype: {qtype}")


@torch.no_grad()
def extract_fp16_scales(raw: bytes, qtype: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract initial FP16 `(d, dmin)` super-block scales as 1D FP32 tensors on CPU."""
    ts, d_off, dm_off = _get_scale_byte_offsets(qtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        u8 = torch.frombuffer(raw, dtype=torch.uint8).reshape(-1, ts)
    d = u8[:, d_off : d_off + 2].contiguous().view(torch.float16).squeeze(-1).float().clone()
    dmin = (
        u8[:, dm_off : dm_off + 2].contiguous().view(torch.float16).squeeze(-1).float().clone()
        if dm_off is not None
        else None
    )
    return d, dmin


@torch.no_grad()
def patch_fp16_scales_bytes(
    raw: bytes,
    qtype: str,
    d_new: torch.Tensor,
    dmin_new: torch.Tensor | None = None,
) -> bytes:
    """
    Bit-exact IEEE-754 FP16 snap and splice of `(d_new, dmin_new)` into GGML block header bytes.
    Guarantees 0 NaN/Inf, exact block byte size, and 0.0 diff vs `gguf.quants.dequantize`!
    """
    ts, d_off, dm_off = _get_scale_byte_offsets(qtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        u8 = torch.frombuffer(raw, dtype=torch.uint8).clone().reshape(-1, ts)
    # Q4_K / Q5_K / IQ4_XS / IQ3_S require non-negative d (and dmin >= 0 for Q4_K/Q5_K)
    d_clamped = d_new.cpu().float()
    if qtype in ("q4_K", "q5_K", "iq4_xs", "iq3_s", "iq3_xxs"):
        d_clamped = d_clamped.clamp(min=0.0)
    d_f16 = _safe_f16(d_clamped)
    u8[:, d_off : d_off + 2] = _f16_to_u8_pair(d_f16)
    if dm_off is not None and dmin_new is not None:
        dm_f16 = _safe_f16(dmin_new.cpu().float().clamp(min=0.0))
        u8[:, dm_off : dm_off + 2] = _f16_to_u8_pair(dm_f16)
    return u8.reshape(-1).numpy().tobytes()


@torch.no_grad()
def patch_fp16_scales_gpu_inplace(
    u8_gpu: torch.Tensor,
    qtype: str,
    d_new: torch.Tensor,
    dmin_new: torch.Tensor | None = None,
    return_changed: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, bool]:
    """
    V11 Zero-Copy In-Place GPU FP16 `(d, dmin)` Header Splicer (~0.3 ms for entire model vs 391 ms CPU!).
    Modifies ONLY the 2-byte FP16 `(d, dmin)` header slots of `u8_gpu` in-place; 100% bit-exact match
    to `patch_fp16_scales_bytes` and `0.0e+00` diff vs `gguf.quants.dequantize`!
    """
    ts, d_off, dm_off = _get_scale_byte_offsets(qtype)
    dev = u8_gpu.device
    u8_v = u8_gpu.reshape(-1, ts)
    d_clamped = d_new.to(device=dev, dtype=torch.float32)
    if qtype in ("q4_K", "q5_K", "iq4_xs", "iq3_s", "iq3_xxs"):
        d_clamped = d_clamped.clamp(min=0.0)
    d_bytes = _f16_to_u8_pair(_safe_f16(d_clamped))
    changed = False
    if return_changed:
        changed = bool((u8_v[:, d_off : d_off + 2] != d_bytes).any().item())
    u8_v[:, d_off : d_off + 2] = d_bytes
    if dm_off is not None and dmin_new is not None:
        dm_c = dmin_new.to(device=dev, dtype=torch.float32).clamp(min=0.0)
        dm_bytes = _f16_to_u8_pair(_safe_f16(dm_c))
        if return_changed and not changed:
            changed = bool((u8_v[:, dm_off : dm_off + 2] != dm_bytes).any().item())
        u8_v[:, dm_off : dm_off + 2] = dm_bytes
    if return_changed:
        return u8_gpu, changed
    return u8_gpu


@torch.no_grad()
def _contract_gw_to_scale_grads(
    G_W: torch.Tensor,
    W_hat: torch.Tensor,
    raw: bytes | torch.Tensor,
    qtype: str,
    d0_cpu: torch.Tensor,
    dm0_cpu: torch.Tensor | None,
    row_slice: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Exact zero-unpack STE gradient contraction from weight gradient `G_W` (O_s, I) to multiplicative
    scale gradients `(g_delta_d, g_delta_dmin)` on CPU.
    V11 accepts a pre-uploaded GPU `u8` tensor (`raw: torch.Tensor`) directly — eliminating the
    384x * 180 MB = 69 GB CPU->GPU transfer bottleneck in tied LM-head Phase B!
    """
    dev = G_W.device
    spec = GGML_SPECS[qtype]
    bs, ts = spec.block_size, spec.type_size
    O_s, I = G_W.shape
    n_sb_row = I // bs
    n_blk = O_s * n_sb_row
    b_start = (row_slice[0] * n_sb_row) if row_slice is not None else 0
    b_end = b_start + n_blk

    _, d_off, dm_off = _get_scale_byte_offsets(qtype)
    u8_full = raw.reshape(-1, ts) if isinstance(raw, torch.Tensor) else _raw_to_u8_gpu(raw, dev).reshape(-1, ts)
    u8 = u8_full[b_start:b_end]
    d_disk = u8[:, d_off : d_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
    d0 = d0_cpu[b_start:b_end].to(device=dev, dtype=torch.float32)

    gw_b = G_W.reshape(n_blk, bs)
    wh_b = W_hat.reshape(n_blk, bs)

    nz_d = (d_disk.abs() > 1e-30) & (d0.abs() > 1e-30)
    ratio_d = torch.where(nz_d, d0 / torch.where(nz_d, d_disk, torch.ones_like(d_disk)), torch.zeros_like(d_disk))

    if dm_off is not None and dm0_cpu is not None:
        dm_disk = u8[:, dm_off : dm_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
        dm0 = dm0_cpu[b_start:b_end].to(device=dev, dtype=torch.float32)
        _, mn = _q4k_unpack_scale_min_gpu(u8[:, 4:16])  # (n_blk, 8)
        # Sum G_W over each 32-elem sub-block: (n_blk, 8)
        gw_sb_sum = gw_b.reshape(n_blk, 8, 32).sum(dim=-1)
        gw_dot_V = (gw_sb_sum * mn).sum(dim=-1)  # <G_W, V>
        gw_dot_wh = (gw_b * wh_b).sum(dim=-1)    # <G_W, W_hat>
        # W_hat + dm_disk * V = d_disk * U  =>  <G_W, d_disk * U> = <G_W, W_hat> + dm_disk * <G_W, V>
        g_delta_d = ratio_d * (gw_dot_wh + dm_disk * gw_dot_V)
        g_delta_dm = -(dm0 * gw_dot_V)
        return g_delta_d.cpu(), g_delta_dm.cpu()

    gw_dot_wh = (gw_b * wh_b).sum(dim=-1)
    g_delta_d = ratio_d * gw_dot_wh
    return g_delta_d.cpu(), None


def _get_raw_tensor_bytes(
    store: GGUFWeightStore,
    state: CandidateState,
    name: str,
) -> tuple[bytes, str] | None:
    """Return `(raw_bytes, qtype_str)` for any quantized tensor (from overrides or disk store)."""
    if name in state.packed_overrides:
        return state.packed_overrides[name]
    sp = store.specs().get(name)
    if sp is not None and sp.quant_scheme in SCALE_TUNABLE_QTYPES and isinstance(store, GGUFWeightStore):
        _, _, _, src_off, src_nb = store.index.tensors[name]
        store._file.seek(src_off)
        raw_b = store._file.read(src_nb)
        return raw_b, sp.quant_scheme
    return None


def _collect_norm_keys(specs: dict[str, TensorSpec], graph: ArchGraph) -> list[str]:
    topo = graph.topology
    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
    norm_keys: list[str] = []
    for lid in range(topo.n_layers):
        for u in (sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)):
            if u is not None and u.norm_key not in norm_keys:
                norm_keys.append(u.norm_key)
        if lid in at_by_l:
            au = at_by_l[lid]
            for qk in (au.q_norm_key, au.k_norm_key):
                if qk and qk not in norm_keys:
                    norm_keys.append(qk)
        for kind in ("op", "ffn"):
            pk = _opt_post_norm_key(specs, topo.naming, lid, kind)
            if pk and pk not in norm_keys:
                norm_keys.append(pk)
    if topo.output_norm_key and topo.output_norm_key not in norm_keys:
        norm_keys.append(topo.output_norm_key)
    return norm_keys


def _layer_linear_weight_slots(
    lw: dict[str, Any],
    sc_u: Any,
    at_u: Any,
    sw_u: Any,
) -> list[tuple[str, str, str]]:
    """Return list of `(tensor_name, lw_section, lw_field)` for all linear weights in one layer."""
    slots: list[tuple[str, str, str]] = []
    if "op" in lw:
        if sc_u is not None:
            slots.append((sc_u.in_proj_key, "op", "wi"))
            slots.append((sc_u.out_proj_key, "op", "wo"))
        elif at_u is not None:
            if at_u.fused_qkv_key:
                slots.append((at_u.fused_qkv_key, "op", "w_qkv"))
            else:
                slots.append((at_u.q_key, "op", "wq"))
                slots.append((at_u.k_key, "op", "wk"))
                slots.append((at_u.v_key, "op", "wv"))
            if at_u.gate_key and lw["op"]["wg"] is not None:
                slots.append((at_u.gate_key, "op", "wg"))
            slots.append((at_u.o_key, "op", "wo"))
    if "ffn" in lw and sw_u is not None:
        if sw_u.fused_gate_up_key:
            slots.append((sw_u.fused_gate_up_key, "ffn", "w_gu"))
        else:
            slots.append((sw_u.gate_key, "ffn", "wg"))
            slots.append((sw_u.up_key, "ffn", "wu"))
        slots.append((sw_u.down_key, "ffn", "wd"))
    return slots


# ---------------------------------------------------------------------------
# Stage 1: Joint Continuous F32 `norm_w` + GGML FP16 `(d, dmin)` STE Polish
# ---------------------------------------------------------------------------
def optimize_joint_norms_and_scales_e2e(
    store: GGUFWeightStore,
    specs: dict[str, TensorSpec],
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    base_state: CandidateState,
    train_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    ref_train_h_cpu: torch.Tensor,
    ref_val_h_cpu: torch.Tensor,
    ref_out_nw_cpu: torch.Tensor | None,
    ref_reader: LayeredWeightReader,
    n_steps: int = 8,
    lr_norm: float = 0.0004,
    lr_scale: float = 0.0035,
    l2_norm: float = 0.04,
    l2_scale: float = 0.03,
    max_rel_norm: float = 0.08,
    max_rel_scale: float = 0.06,
    tune_embd_scales: bool = True,
    microbatch: int = 2,
    act_quant_policy: str = "none",
    decoupled_armijo: bool = False,
    device: str = "cuda",
    cancel_event: Any | None = None,
) -> tuple[CandidateState, dict[str, Any]]:
    """
    True End-to-End Differentiable Compressed-Domain Logit-KLD Polish:
      - Jointly optimizes ALL continuous F32 `norm_w` vectors AND every quantized tensor's FP16 `(d, dmin)`
        super-block scales (STE + exact IEEE-754 FP16 byte snapping at every step!).
      - Runs with manual layer-boundary BF16 checkpointing (< 4.5 GB VRAM!).
      - Strictly gated on disjoint held-out Multi-Domain Fair Validation KLD (`val_chunks`)!
    """
    t0 = time.perf_counter()
    topo = graph.topology
    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
    norm_keys = _collect_norm_keys(specs, graph)
    lm_key = topo.output_key if topo.output_key else topo.embd_key

    cand = base_state.shallow_clone()
    act_qmodes = build_act_qmodes(specs, cand.alloc, act_quant_policy)
    lm_act_m = act_qmodes.get(lm_key, "none") if act_qmodes else "none"

    # Enumerate ALL scale-tunable quantized tensors across the model (including COPY tensors on quantized input!)
    scale_qtype: dict[str, str] = {}
    base_raw_bytes: dict[str, bytes] = {}
    d0_map: dict[str, torch.Tensor] = {}
    dm0_map: dict[str, torch.Tensor | None] = {}
    delta_d: dict[str, torch.Tensor] = {}
    delta_dm: dict[str, torch.Tensor | None] = {}
    md_adam: dict[str, torch.Tensor] = {}
    mdm_adam: dict[str, torch.Tensor | None] = {}

    # Collect all linear + LM-head tensor names in arch_graph
    quant_names: list[str] = []
    for lid in range(topo.n_layers):
        sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
        if sc_u is not None:
            quant_names.extend([sc_u.in_proj_key, sc_u.out_proj_key])
        elif at_u is not None:
            if at_u.fused_qkv_key:
                quant_names.append(at_u.fused_qkv_key)
            else:
                quant_names.extend([at_u.q_key, at_u.k_key, at_u.v_key])
            if at_u.gate_key:
                quant_names.append(at_u.gate_key)
            quant_names.append(at_u.o_key)
        if sw_u is not None and not sw_u.is_moe_3d:
            if sw_u.fused_gate_up_key:
                quant_names.append(sw_u.fused_gate_up_key)
            else:
                quant_names.extend([sw_u.gate_key, sw_u.up_key])
            quant_names.append(sw_u.down_key)
    if tune_embd_scales and lm_key and lm_key not in quant_names:
        quant_names.append(lm_key)
    if tune_embd_scales and topo.embd_key and topo.embd_key not in quant_names:
        quant_names.append(topo.embd_key)

    for qn in quant_names:
        pair = _get_raw_tensor_bytes(store, cand, qn)
        if pair is None:
            continue
        raw_b, qt = pair
        if qt not in SCALE_TUNABLE_QTYPES:
            continue
        d0, dm0 = extract_fp16_scales(raw_b, qt)
        scale_qtype[qn] = qt
        base_raw_bytes[qn] = raw_b
        d0_map[qn] = d0
        dm0_map[qn] = dm0
        delta_d[qn] = torch.zeros_like(d0)
        md_adam[qn] = torch.zeros_like(d0)
        if dm0 is not None:
            delta_dm[qn] = torch.zeros_like(dm0)
            mdm_adam[qn] = torch.zeros_like(dm0)
        else:
            delta_dm[qn] = None
            mdm_adam[qn] = None

    # Anchor continuous F32 norms in multiplicative coordinates
    reader0 = cand.make_reader(store, specs)
    g_init_eff: dict[str, torch.Tensor] = {}
    delta_norm: dict[str, torch.Tensor] = {}
    mn_adam: dict[str, torch.Tensor] = {}
    vn_adam: dict[str, torch.Tensor] = {}
    for k in norm_keys:
        v0 = reader0.read_fp32(k, device="cpu").clone()
        eff0 = (v0 + topo.norm_offset) if topo.norm_offset != 0.0 else v0
        g_init_eff[k] = eff0
        delta_norm[k] = torch.zeros_like(eff0)
        mn_adam[k] = torch.zeros_like(eff0)
        vn_adam[k] = torch.zeros_like(eff0)

    def _norm_delta_to_stored(k: str, d_t: torch.Tensor) -> torch.Tensor:
        eff = g_init_eff[k] * (1.0 + d_t)
        return (eff - topo.norm_offset) if topo.norm_offset != 0.0 else eff

    # V11 GPU-Resident Quantized Buffer & GPU Base Scales (ZERO WDDM VRAM Spill!):
    # Uploads ALL quantized tensors ONCE to GPU (~1.0-1.4 GiB for 1.7B-2.6B; auto-disables if > 4.5 GiB!)
    # and patches ONLY 2-byte FP16 (d, dmin) headers in-place on GPU (~0.3 ms vs 391 ms CPU!).
    # Keeps `dequant_cache_max_bytes = 0` so VRAM stays <= 7 GiB and Windows WDDM never spills to PCIe RAM!
    total_quant_bytes = sum(len(b) for b in base_raw_bytes.values())
    use_gpu_res = bool(str(device).startswith("cuda") and total_quant_bytes <= int(4.5 * (1024 ** 3)))
    gpu_u8_map: dict[str, tuple[torch.Tensor, str]] = {}
    d0_gpu: dict[str, torch.Tensor] = {}
    dm0_gpu: dict[str, torch.Tensor | None] = {}
    dequant_cache: dict[str, torch.Tensor] = {}
    dequant_cache_max_bytes = 0
    if use_gpu_res:
        for qn, (raw_b, qt) in cand.packed_overrides.items():
            gpu_u8_map[qn] = (_raw_to_u8_gpu(raw_b, device).clone(), qt)
        for qn, qt in scale_qtype.items():
            if qn not in gpu_u8_map:
                gpu_u8_map[qn] = (_raw_to_u8_gpu(base_raw_bytes[qn], device).clone(), qt)
            d0_gpu[qn] = d0_map[qn].to(device=device, dtype=torch.float32)
            dm0_gpu[qn] = dm0_map[qn].to(device=device, dtype=torch.float32) if dm0_map[qn] is not None else None

    applied_scale_ref: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
    applied_is_zero: dict[str, bool] = {qn: True for qn in scale_qtype}

    def _make_fast_reader(use_dq_cache: bool = True) -> LayeredWeightReader:
        return LayeredWeightReader(
            store, specs,
            packed_overrides=cand.packed_overrides,
            fp32_overrides=cand.fp32_overrides,
            gpu_u8_overrides=gpu_u8_map if use_gpu_res else None,
            dequant_cache=(dequant_cache if (use_gpu_res and use_dq_cache and dequant_cache_max_bytes > 0) else None),
            dequant_cache_max_bytes=(dequant_cache_max_bytes if (use_gpu_res and use_dq_cache) else 0),
        )

    def _apply_all_deltas(
        d_n: dict[str, torch.Tensor],
        d_s: dict[str, torch.Tensor],
        dm_s: dict[str, torch.Tensor | None],
        commit_cpu_bytes: bool = False,
    ) -> None:
        for k in norm_keys:
            cand.fp32_overrides[k] = _norm_delta_to_stored(k, d_n[k])
        # Copy ONLY tensors whose FP16 header bytes actually changed back to CPU bytes!
        for qn, qt in scale_qtype.items():
            dd = d_s[qn]
            dm = dm_s[qn]
            if use_gpu_res and not commit_cpu_bytes:
                prev_ref = applied_scale_ref.get(qn)
                if prev_ref is not None and prev_ref[0] is dd and prev_ref[1] is dm:
                    continue
                is_nz = bool((dd.abs().amax().item() > 0.0) or (dm is not None and dm.abs().amax().item() > 0.0))
                if not is_nz and applied_is_zero.get(qn, False):
                    applied_scale_ref[qn] = (dd, dm)
                    continue
                u8_t = gpu_u8_map[qn][0]
                if is_nz:
                    d_new = d0_gpu[qn] * (1.0 + dd.to(device=device, dtype=torch.float32))
                    dm_new = (dm0_gpu[qn] * (1.0 + dm.to(device=device, dtype=torch.float32))) if (dm is not None and dm0_gpu[qn] is not None) else None
                else:
                    d_new = d0_gpu[qn]
                    dm_new = dm0_gpu[qn]
                if qn in dequant_cache:
                    _, changed = patch_fp16_scales_gpu_inplace(u8_t, qt, d_new, dm_new, return_changed=True)
                    if changed:
                        dequant_cache.pop(qn, None)
                else:
                    patch_fp16_scales_gpu_inplace(u8_t, qt, d_new, dm_new, return_changed=False)
                applied_scale_ref[qn] = (dd, dm)
                applied_is_zero[qn] = not is_nz
            else:
                is_nz = bool((dd.abs().amax().item() > 0.0) or (dm is not None and dm.abs().amax().item() > 0.0))
                if is_nz:
                    if use_gpu_res:
                        u8_t = gpu_u8_map[qn][0]
                        d_new = d0_gpu[qn] * (1.0 + dd.to(device=device, dtype=torch.float32))
                        dm_new = (dm0_gpu[qn] * (1.0 + dm.to(device=device, dtype=torch.float32))) if (dm is not None and dm0_gpu[qn] is not None) else None
                        # Check whether FP16 rounding actually changed any header byte vs base before D2H copy!
                        ts_q, d_off_q, dm_off_q = _get_scale_byte_offsets(qt)
                        d_c_f16 = _safe_f16(d_new.clamp(min=0.0) if qt in ("q4_K", "q5_K", "iq4_xs", "iq3_s", "iq3_xxs") else d_new)
                        d0_f16 = _safe_f16(d0_gpu[qn].clamp(min=0.0) if qt in ("q4_K", "q5_K", "iq4_xs", "iq3_s", "iq3_xxs") else d0_gpu[qn])
                        any_ch = bool((d_c_f16 != d0_f16).any().item())
                        if (not any_ch) and dm_off_q is not None and dm_new is not None and dm0_gpu[qn] is not None:
                            any_ch = bool((_safe_f16(dm_new.clamp(min=0.0)) != _safe_f16(dm0_gpu[qn].clamp(min=0.0))).any().item())
                        if any_ch:
                            patch_fp16_scales_gpu_inplace(u8_t, qt, d_new, dm_new)
                            cand.packed_overrides[qn] = (u8_t.reshape(-1).cpu().numpy().tobytes(), qt)
                        elif qn in base_state.packed_overrides:
                            cand.packed_overrides[qn] = base_state.packed_overrides[qn]
                        elif qn in cand.packed_overrides:
                            del cand.packed_overrides[qn]
                    else:
                        d_new = d0_map[qn] * (1.0 + dd)
                        dm_new = (dm0_map[qn] * (1.0 + dm)) if (dm is not None and dm0_map[qn] is not None) else None
                        cand.packed_overrides[qn] = (patch_fp16_scales_bytes(base_raw_bytes[qn], qt, d_new, dm_new), qt)
                elif qn in base_state.packed_overrides:
                    cand.packed_overrides[qn] = base_state.packed_overrides[qn]
                elif qn in cand.packed_overrides:
                    del cand.packed_overrides[qn]

    n_c, T = train_chunks.shape
    D = specs[topo.embd_key].shape[-1]
    n_tok_tot = float(n_c * T)
    rope_freqs = reader0.read_fp32("rope_freqs.weight", device) if fwd_cfg["has_rope_freqs"] else None
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}

    # V11 Reference Cache (Why3 Module 29 `e2e_ref_cache_invariance`): upload w_lm_ref & hr_val ONCE!
    cached_val_ref = build_cached_val_ref(
        topo, val_chunks, ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device,
    )
    w_lm_ref_gpu = cached_val_ref["w_lm_ref_gpu"]
    out_nw_ref_gpu = ref_out_nw_cpu.to(device=device, dtype=torch.float32) if ref_out_nw_cpu is not None else None

    # V11 Two-Stage Exact Armijo Screen: screen inner line-search trials on an 8-seq script-balanced
    # half-slice of `val_chunks` (2x faster!) and verify EVERY winning candidate on ALL 16 `val_chunks`
    # so the commit acceptance gate remains 100% EXACT on held-out val!
    use_armijo_screen = bool(val_chunks.shape[0] >= 12 and (n_c * max(topo.n_layers, 1) * T * D * 4) > (128 * 1024 * 1024))
    if use_armijo_screen:
        val_scr_chunks = val_chunks[::2]
        ref_val_scr_h = ref_val_h_cpu[::2]
        cached_scr_ref = {
            "w_lm_ref_gpu": cached_val_ref["w_lm_ref_gpu"],
            "hr_val_gpu": cached_val_ref["hr_val_gpu"][::2].contiguous(),
            "eval_second_half": cached_val_ref["eval_second_half"],
        }
    else:
        val_scr_chunks = val_chunks
        ref_val_scr_h = ref_val_h_cpu
        cached_scr_ref = cached_val_ref

    best_val_metrics = dict(base_state.val_metrics)
    if ("mean_kld" not in best_val_metrics) or (
        act_qmodes is not None and best_val_metrics.get("_act_quant_policy") != act_quant_policy
    ):
        best_val_metrics = evaluate_validation_kld(
            _make_fast_reader(), graph, fwd_cfg, val_chunks,
            ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
            cached_val_ref=cached_val_ref,
        )
        best_val_metrics["_act_quant_policy"] = act_quant_policy
    best_val_kld = float(best_val_metrics.get("mean_kld", float("inf")))
    start_kld_eval = best_val_kld
    best_dn_snap = {k: v.clone() for k, v in delta_norm.items()}
    best_dd_snap = {k: v.clone() for k, v in delta_d.items()}
    best_ddm_snap = {k: (v.clone() if v is not None else None) for k, v in delta_dm.items()}
    step_logs: list[dict[str, Any]] = []

    # V11 VRAM/RAM-adaptive layer checkpoints: exact FP32 for tiny synthetic tests (<= 128 MB),
    # compact BF16 for real 1.7B-70B models (halves RAM/PCIe & prevents Windows pagefile thrash!).
    e2e_ckpt_fp32 = (n_c * max(topo.n_layers, 1) * T * D * 4) <= (128 * 1024 * 1024)
    bytes_per_seq_ckpt = max(topo.n_layers, 1) * T * D * (4 if e2e_ckpt_fp32 else 2)
    outer_batch = max(1, min(n_c, int((1600 * 1024 * 1024) // max(bytes_per_seq_ckpt, 1))))

    eff_bwd_mb = microbatch
    use_bf16_e2e_amp = bool((not e2e_ckpt_fp32) and str(device).startswith("cuda") and torch.cuda.is_bf16_supported())
    if str(device).startswith("cuda") and D <= 4096:
        free_b_e2e, _ = torch.cuda.mem_get_info()
        if free_b_e2e > int(4.5 * (1024 ** 3)):
            eff_bwd_mb = max(microbatch, 4)

    beta1, beta2, eps_a = 0.9, 0.99, 1e-8
    lr_n_cur, lr_s_cur = lr_norm, lr_scale
    prev_train_kld = float("inf")
    no_imp_streak = 0
    adam_t = 0
    cached_base_scr_kld: float | None = None

    for step in range(1, n_steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        _apply_all_deltas(delta_norm, delta_d, delta_dm)
        reader = _make_fast_reader()
        gn_cpu = {k: torch.zeros_like(delta_norm[k]) for k in norm_keys}
        gd_cpu = {k: torch.zeros_like(delta_d[k]) for k in scale_qtype}
        gdm_cpu = {k: (torch.zeros_like(v) if v is not None else None) for k, v in delta_dm.items()}
        train_kl_sum = 0.0

        for ob0 in range(0, n_c, outer_batch):
            ob1 = min(ob0 + outer_batch, n_c)
            nb = ob1 - ob0
            sub_chunks = train_chunks[ob0:ob1]

            # Phase A: Forward saving compact BF16 layer-boundary checkpoints on CPU
            ckpts_cpu: list[torch.Tensor] = []
            with torch.no_grad():
                w_emb = reader.read_fp32(topo.embd_key, device)
                X = w_emb[sub_chunks.to(device)].float()
                del w_emb
                for lid in range(topo.n_layers):
                    ckpts_cpu.append(X.cpu() if e2e_ckpt_fp32 else X.to(torch.bfloat16).cpu())
                    sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
                    lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
                    cos, sin, win = (None, None, 0)
                    if at_u is not None:
                        cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
                    for b0 in range(0, nb, max(microbatch, 4)):
                        b1 = min(b0 + max(microbatch, 4), nb)
                        if use_bf16_e2e_amp:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                X[b0:b1], _ = _forward_layer_diff(
                                    X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                                    act_qmodes=act_qmodes,
                                )
                        else:
                            X[b0:b1], _ = _forward_layer_diff(
                                X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                                act_qmodes=act_qmodes,
                            )
                    del lw
                X_fin_cpu = X.cpu()
                del X

            # Phase B: Exact Logits KL + Output Norm + Hoisted LM-Head Scale Gradients
            # V11 accumulates `gw_lm` once across all `nb` seqs (when <= 1.2 GB) so `_contract_gw_to_scale_grads`
            # runs ONCE per step instead of 24x4 = 96x per step!
            G_cur_cpu = torch.empty((nb, T, D), dtype=torch.float32)
            w_lm = reader.read_fp32(lm_key, device)
            w_lm_ref = w_lm_ref_gpu
            out_nw_ref = out_nw_ref_gpu
            onw_t = cand.fp32_overrides[topo.output_norm_key].to(device).requires_grad_(True) if topo.output_norm_key else None
            V_lm = w_lm.shape[0]
            lm_tunable = lm_key in scale_qtype
            if lm_tunable:
                if use_gpu_res and lm_key in gpu_u8_map:
                    lm_u8_gpu: torch.Tensor | None = gpu_u8_map[lm_key][0]
                else:
                    lm_raw_b = cand.packed_overrides[lm_key][0] if lm_key in cand.packed_overrides else base_raw_bytes[lm_key]
                    lm_u8_gpu = _raw_to_u8_gpu(lm_raw_b, device)
            else:
                lm_u8_gpu = None

            use_hoisted_gw_lm = False
            gw_lm_acc: torch.Tensor | None = None
            if lm_tunable and lm_u8_gpu is not None and (V_lm * D * 4) <= int(1.2 * (1024 ** 3)):
                if str(device).startswith("cuda"):
                    fb_b, _ = torch.cuda.mem_get_info()
                    if fb_b < int(3.0 * (1024 ** 3)) and dequant_cache:
                        dequant_cache.clear()
                        torch.cuda.empty_cache()
                        fb_b, _ = torch.cuda.mem_get_info()
                    if fb_b >= int(2.2 * (1024 ** 3)):
                        use_hoisted_gw_lm = True
                        gw_lm_acc = torch.zeros((V_lm, D), device=device, dtype=torch.float32)
                else:
                    use_hoisted_gw_lm = True
                    gw_lm_acc = torch.zeros((V_lm, D), device=device, dtype=torch.float32)

            b_lm = 2 if (use_bf16_e2e_amp and V_lm <= 160000 and T <= 512) else 1
            for b0 in range(0, nb, b_lm):
                b1 = min(b0 + b_lm, nb)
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
                        log_p_ref = F.log_softmax(F.linear(hr.to(w_lm_ref.dtype), w_lm_ref).float(), dim=-1)
                        p_ref = log_p_ref.exp()
                        train_kl_sum += float((p_ref * (log_p_ref - log_p_cur)).sum().clamp(min=0.0).item())
                        g_logits = (p_cur - p_ref) / n_tok_tot  # (1, T, V)
                        g_h_n = torch.matmul(g_logits, w_lm)

                        if lm_tunable and lm_u8_gpu is not None:
                            h2d = h_n_det.reshape(-1, D)  # (T, D)
                            gl2d = g_logits.reshape(-1, V_lm)  # (T, V)
                            if use_hoisted_gw_lm and gw_lm_acc is not None:
                                gw_lm_acc.addmm_(gl2d.T, h2d)
                            else:
                                chunk_v = 32768
                                n_sb_r = D // GGML_SPECS[scale_qtype[lm_key]].block_size
                                for r0 in range(0, V_lm, chunk_v):
                                    r1 = min(r0 + chunk_v, V_lm)
                                    gw_c = gl2d[:, r0:r1].T @ h2d  # (rc, D)
                                    gd_c, gdm_c = _contract_gw_to_scale_grads(
                                        gw_c, w_lm[r0:r1], lm_u8_gpu, scale_qtype[lm_key],
                                        d0_map[lm_key], dm0_map[lm_key], row_slice=(r0, r1),
                                    )
                                    gd_cpu[lm_key][r0 * n_sb_r : r1 * n_sb_r] += gd_c
                                    if gdm_c is not None and gdm_cpu[lm_key] is not None:
                                        gdm_cpu[lm_key][r0 * n_sb_r : r1 * n_sb_r] += gdm_c
                                    del gw_c
                        del log_p_cur, p_cur, hr, log_p_ref, p_ref, g_logits

                    if onw_t is not None:
                        gx, gonw = torch.autograd.grad(h_n, [x_fin, onw_t], grad_outputs=g_h_n)
                        gn_cpu[topo.output_norm_key] += gonw.detach().cpu()
                    else:
                        gx = torch.autograd.grad(h_n, x_fin, grad_outputs=g_h_n)[0]
                    G_cur_cpu[b0:b1] = gx.detach().cpu()
                del x_fin, h_n, g_h_n

            if use_hoisted_gw_lm and gw_lm_acc is not None and lm_u8_gpu is not None:
                chunk_v = 32768
                n_sb_r = D // GGML_SPECS[scale_qtype[lm_key]].block_size
                for r0 in range(0, V_lm, chunk_v):
                    r1 = min(r0 + chunk_v, V_lm)
                    gd_c, gdm_c = _contract_gw_to_scale_grads(
                        gw_lm_acc[r0:r1], w_lm[r0:r1], lm_u8_gpu, scale_qtype[lm_key],
                        d0_map[lm_key], dm0_map[lm_key], row_slice=(r0, r1),
                    )
                    gd_cpu[lm_key][r0 * n_sb_r : r1 * n_sb_r] += gd_c
                    if gdm_c is not None and gdm_cpu[lm_key] is not None:
                        gdm_cpu[lm_key][r0 * n_sb_r : r1 * n_sb_r] += gdm_c
                del gw_lm_acc
            del w_lm, onw_t, X_fin_cpu
            if not use_gpu_res:
                del lm_u8_gpu

            # Phase C: Layer-by-Layer Reverse Pass -> Exact Norm Grads + Exact Quantized Weight Scale Grads!
            for lid in range(topo.n_layers - 1, -1, -1):
                sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
                lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
                cos, sin, win = (None, None, 0)
                if at_u is not None:
                    cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
                x_layer_cpu = ckpts_cpu[lid]

                # Mark all F32 norms AND scale-tunable linear weights in this single layer as requires_grad
                diff_pairs: list[tuple[str, str, torch.Tensor]] = []  # (kind, name, tensor)
                if "op" in lw:
                    u_op = sc_u if sc_u is not None else at_u
                    assert u_op is not None
                    lw["op"]["nw"] = lw["op"]["nw"].detach().requires_grad_(True)
                    diff_pairs.append(("norm", u_op.norm_key, lw["op"]["nw"]))
                    if lw["op"]["pn_w"] is not None and lw["op"]["pn_k"]:
                        lw["op"]["pn_w"] = lw["op"]["pn_w"].detach().requires_grad_(True)
                        diff_pairs.append(("norm", lw["op"]["pn_k"], lw["op"]["pn_w"]))
                    if at_u is not None:
                        if lw["op"]["qn"] is not None and at_u.q_norm_key:
                            lw["op"]["qn"] = lw["op"]["qn"].detach().requires_grad_(True)
                            diff_pairs.append(("norm", at_u.q_norm_key, lw["op"]["qn"]))
                        if lw["op"]["kn"] is not None and at_u.k_norm_key:
                            lw["op"]["kn"] = lw["op"]["kn"].detach().requires_grad_(True)
                            diff_pairs.append(("norm", at_u.k_norm_key, lw["op"]["kn"]))
                if "ffn" in lw and sw_u is not None:
                    lw["ffn"]["nw"] = lw["ffn"]["nw"].detach().requires_grad_(True)
                    diff_pairs.append(("norm", sw_u.norm_key, lw["ffn"]["nw"]))
                    if lw["ffn"]["pn_w"] is not None and lw["ffn"]["pn_k"]:
                        lw["ffn"]["pn_w"] = lw["ffn"]["pn_w"].detach().requires_grad_(True)
                        diff_pairs.append(("norm", lw["ffn"]["pn_k"], lw["ffn"]["pn_w"]))

                w_slots = _layer_linear_weight_slots(lw, sc_u, at_u, sw_u)
                w_grad_acc: dict[str, torch.Tensor] = {}
                w_ref_tensor: dict[str, torch.Tensor] = {}
                for tname, sec, fld in w_slots:
                    if tname in scale_qtype:
                        wt = lw[sec][fld].detach().requires_grad_(True)
                        lw[sec][fld] = wt
                        diff_pairs.append(("weight", tname, wt))
                        w_grad_acc[tname] = torch.zeros_like(wt)
                        w_ref_tensor[tname] = wt.detach()

                diff_tensors = [t for _, _, t in diff_pairs]
                for b0 in range(0, nb, eff_bwd_mb):
                    b1 = min(b0 + eff_bwd_mb, nb)
                    x_in = x_layer_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
                    g_out = G_cur_cpu[b0:b1].to(device=device, dtype=torch.float32)
                    with torch.enable_grad():
                        if use_bf16_e2e_amp:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                x_out, _ = _forward_layer_diff(
                                    x_in, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                                    act_qmodes=act_qmodes,
                                )
                        else:
                            x_out, _ = _forward_layer_diff(
                                x_in, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                                act_qmodes=act_qmodes,
                            )
                        gs = torch.autograd.grad(x_out, [x_in] + diff_tensors, grad_outputs=g_out, allow_unused=True)
                    G_cur_cpu[b0:b1] = gs[0].detach().cpu() if gs[0] is not None else 0.0
                    for (kind, tname, _), gt in zip(diff_pairs, gs[1:]):
                        if gt is None:
                            continue
                        if kind == "norm":
                            gn_cpu[tname] += gt.detach().cpu()
                        else:
                            w_grad_acc[tname] += gt.detach()
                    del x_in, g_out, x_out, gs

                # Immediately contract each layer weight's G_W -> tiny FP16 (d, dmin) gradients & free VRAM!
                for tname, gw in w_grad_acc.items():
                    raw_cur: bytes | torch.Tensor = (
                        gpu_u8_map[tname][0]
                        if (use_gpu_res and tname in gpu_u8_map)
                        else (cand.packed_overrides[tname][0] if tname in cand.packed_overrides else base_raw_bytes[tname])
                    )
                    gd_c, gdm_c = _contract_gw_to_scale_grads(
                        gw, w_ref_tensor[tname], raw_cur, scale_qtype[tname],
                        d0_map[tname], dm0_map[tname],
                    )
                    gd_cpu[tname] += gd_c
                    if gdm_c is not None and gdm_cpu[tname] is not None:
                        gdm_cpu[tname] += gdm_c
                ckpts_cpu[lid] = torch.empty(0)
                del lw, w_grad_acc, w_ref_tensor, diff_pairs, diff_tensors

            # Input-embedding lookup gradient contribution for `token_embd` (if scale-tunable!)
            if topo.embd_key in scale_qtype:
                e_key = topo.embd_key
                e_qt = scale_qtype[e_key]
                e_bs = GGML_SPECS[e_qt].block_size
                n_sb_r = D // e_bs
                flat_ids = sub_chunks.reshape(-1)
                flat_g0 = G_cur_cpu.reshape(-1, D)
                uniq_e, inv_e = torch.unique(flat_ids, return_inverse=True)
                g_uniq = torch.zeros((uniq_e.numel(), D), dtype=torch.float32)
                g_uniq.index_add_(0, inv_e, flat_g0)
                # Gather exact dequantized rows & raw block slice for unique token IDs
                w_emb_cur = reader.read_fp32(e_key, device)
                w_sel = w_emb_cur[uniq_e.to(device)]
                del w_emb_cur
                ts_e = GGML_SPECS[e_qt].type_size
                if use_gpu_res and e_key in gpu_u8_map:
                    u8_e = gpu_u8_map[e_key][0].reshape(specs[e_key].shape[0], n_sb_r, ts_e)
                else:
                    raw_cur = cand.packed_overrides[e_key][0] if e_key in cand.packed_overrides else base_raw_bytes[e_key]
                    u8_e = _raw_to_u8_gpu(raw_cur, device).reshape(specs[e_key].shape[0], n_sb_r, ts_e)
                u8_sel = u8_e[uniq_e.to(device)].reshape(-1, ts_e)
                _, d_off, dm_off = _get_scale_byte_offsets(e_qt)
                d_disk_s = u8_sel[:, d_off : d_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
                d0_all = d0_map[e_key].reshape(specs[e_key].shape[0], n_sb_r)
                d0_s = d0_all[uniq_e].reshape(-1).to(device)
                gw_b = g_uniq.to(device).reshape(-1, e_bs)
                wh_b = w_sel.reshape(-1, e_bs)
                nz = (d_disk_s.abs() > 1e-30) & (d0_s.abs() > 1e-30)
                rat = torch.where(nz, d0_s / torch.where(nz, d_disk_s, torch.ones_like(d_disk_s)), torch.zeros_like(d_disk_s))
                if dm_off is not None and dm0_map[e_key] is not None and gdm_cpu[e_key] is not None:
                    dm_disk_s = u8_sel[:, dm_off : dm_off + 2].contiguous().view(torch.float16).squeeze(-1).float()
                    dm0_s = dm0_map[e_key].reshape(specs[e_key].shape[0], n_sb_r)[uniq_e].reshape(-1).to(device)
                    _, mn_s = _q4k_unpack_scale_min_gpu(u8_sel[:, 4:16])
                    gw_dot_V = (gw_b.reshape(-1, 8, 32).sum(-1) * mn_s).sum(-1)
                    gw_dot_wh = (gw_b * wh_b).sum(-1)
                    gd_s = (rat * (gw_dot_wh + dm_disk_s * gw_dot_V)).cpu().reshape(uniq_e.numel(), n_sb_r)
                    gdm_s = (-(dm0_s * gw_dot_V)).cpu().reshape(uniq_e.numel(), n_sb_r)
                    gd_view = gd_cpu[e_key].reshape(specs[e_key].shape[0], n_sb_r)
                    gdm_view = gdm_cpu[e_key].reshape(specs[e_key].shape[0], n_sb_r)
                    gd_view[uniq_e] += gd_s
                    gdm_view[uniq_e] += gdm_s
                else:
                    gd_s = (rat * (gw_b * wh_b).sum(-1)).cpu().reshape(uniq_e.numel(), n_sb_r)
                    gd_cpu[e_key].reshape(specs[e_key].shape[0], n_sb_r)[uniq_e] += gd_s
                del w_sel, u8_e, u8_sel, g_uniq

            del G_cur_cpu, ckpts_cpu
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()

        train_kld = train_kl_sum / n_tok_tot
        if step > 1 and train_kld > prev_train_kld * 1.15:
            lr_n_cur *= 0.40
            lr_s_cur *= 0.40
            for k in norm_keys:
                delta_norm[k] = best_dn_snap[k].clone()
                mn_adam[k].zero_()
                vn_adam[k].zero_()
            for k in scale_qtype:
                delta_d[k] = best_dd_snap[k].clone()
                md_adam[k].zero_()
                if delta_dm[k] is not None and best_ddm_snap[k] is not None:
                    delta_dm[k] = best_ddm_snap[k].clone()
                    mdm_adam[k].zero_()
            del gn_cpu, gd_cpu, gdm_cpu
            adam_t = 0
            continue
        prev_train_kld = train_kld
        adam_t += 1

        cos_mult = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(n_steps, 1)))
        base_lr_n = lr_n_cur * (0.25 + 0.75 * cos_mult)
        base_lr_s = lr_s_cur * (0.25 + 0.75 * cos_mult)
        bc1 = 1.0 - (beta1 ** adam_t)
        bc2 = 1.0 - (beta2 ** adam_t)

        # Global-RMS-Normalized Momentum for continuous F32 norms (matches scale optimizer's SNR scaling:
        # hot misaligned norms take full steps while already-aligned layers stay steady!)
        raw_norm: dict[str, torch.Tensor] = {}
        sq_sum_n, cnt_n = 0.0, 0
        for k in norm_keys:
            g_d = gn_cpu[k] * g_init_eff[k] + l2_norm * delta_norm[k]
            if not bool(torch.isfinite(g_d).all().item()):
                continue
            mn_adam[k] = beta1 * mn_adam[k] + (1.0 - beta1) * g_d
            mh_n = mn_adam[k] / bc1
            raw_norm[k] = mh_n
            sq_sum_n += float((mh_n * mh_n).sum().item())
            cnt_n += int(mh_n.numel())
        rms_n_glob = math.sqrt(sq_sum_n / max(cnt_n, 1)) + 1e-12
        norm_dir: dict[str, torch.Tensor] = {
            k: torch.clamp(mh_n / rms_n_glob, -6.0, 6.0) for k, mh_n in raw_norm.items()
        }

        # Compute Orthogonal (Scale alpha, Shift beta) Global-RMS-Normalized direction for FP16 (d, dmin):
        # Using global RMS (not per-tensor boosted RMS!) lets the natural IEEE-754 FP16 ULP (~0.1%) act as an
        # automatic SNR sparsity gate: quiet low-gradient blocks stay untouched while hot misaligned blocks step!
        raw_alpha: dict[str, torch.Tensor] = {}
        raw_beta: dict[str, torch.Tensor | None] = {}
        sq_sum_a, cnt_a = 0.0, 0
        sq_sum_b, cnt_b = 0.0, 0
        for qn in scale_qtype:
            if delta_dm[qn] is not None and gdm_cpu[qn] is not None and mdm_adam[qn] is not None:
                alpha_cur = 0.5 * (delta_d[qn] + delta_dm[qn])
                beta_cur = 0.5 * (delta_d[qn] - delta_dm[qn])
                g_a = (gd_cpu[qn] + gdm_cpu[qn]) + l2_scale * alpha_cur
                g_b = (gd_cpu[qn] - gdm_cpu[qn]) + (4.0 * l2_scale) * beta_cur
                if bool(torch.isfinite(g_a).all().item()):
                    md_adam[qn] = beta1 * md_adam[qn] + (1.0 - beta1) * g_a
                    mh_a = md_adam[qn] / bc1
                    raw_alpha[qn] = mh_a
                    sq_sum_a += float((mh_a * mh_a).sum().item())
                    cnt_a += int(mh_a.numel())
                if bool(torch.isfinite(g_b).all().item()):
                    mdm_adam[qn] = beta1 * mdm_adam[qn] + (1.0 - beta1) * g_b
                    mh_b = mdm_adam[qn] / bc1
                    raw_beta[qn] = mh_b
                    sq_sum_b += float((mh_b * mh_b).sum().item())
                    cnt_b += int(mh_b.numel())
            else:
                g_a = gd_cpu[qn] + l2_scale * delta_d[qn]
                if bool(torch.isfinite(g_a).all().item()):
                    md_adam[qn] = beta1 * md_adam[qn] + (1.0 - beta1) * g_a
                    mh_a = md_adam[qn] / bc1
                    raw_alpha[qn] = mh_a
                    raw_beta[qn] = None
                    sq_sum_a += float((mh_a * mh_a).sum().item())
                    cnt_a += int(mh_a.numel())

        rms_a_glob = math.sqrt(sq_sum_a / max(cnt_a, 1)) + 1e-12
        rms_b_glob = math.sqrt(sq_sum_b / max(cnt_b, 1)) + 1e-12
        del gn_cpu, gd_cpu, gdm_cpu

        def _build_trial_deltas(
            mult_n: float,
            mult_s: float | None = None,
        ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor | None]]:
            tn: dict[str, torch.Tensor] = {}
            td: dict[str, torch.Tensor] = {}
            tdm: dict[str, torch.Tensor | None] = {}
            s_n = base_lr_n * mult_n
            s_s = base_lr_s * (mult_n if mult_s is None else mult_s)
            for k in norm_keys:
                if k in norm_dir and s_n > 0.0:
                    tn[k] = torch.clamp(delta_norm[k] - s_n * norm_dir[k], -max_rel_norm, max_rel_norm)
                else:
                    tn[k] = delta_norm[k].clone()
            for qn in scale_qtype:
                if qn not in raw_alpha or s_s <= 0.0:
                    td[qn] = delta_d[qn]
                    tdm[qn] = delta_dm[qn]
                    continue
                step_a = s_s * torch.clamp(raw_alpha[qn] / rms_a_glob, -6.0, 6.0)
                if delta_dm[qn] is not None:
                    alpha_new = torch.clamp(0.5 * (delta_d[qn] + delta_dm[qn]) - step_a, -max_rel_scale, max_rel_scale)
                    beta_new = 0.5 * (delta_d[qn] - delta_dm[qn])
                    mh_b = raw_beta.get(qn)
                    if mh_b is not None:
                        step_b = (0.08 * s_s) * torch.clamp(mh_b / rms_b_glob, -4.0, 4.0)
                        beta_new = torch.clamp(beta_new - step_b, -0.25 * max_rel_scale, 0.25 * max_rel_scale)
                    td[qn] = torch.clamp(alpha_new + beta_new, -max_rel_scale, max_rel_scale)
                    tdm[qn] = torch.clamp(alpha_new - beta_new, -max_rel_scale, max_rel_scale)
                else:
                    td[qn] = torch.clamp(delta_d[qn] - step_a, -max_rel_scale, max_rel_scale)
                    tdm[qn] = None
            return tn, td, tdm

        # Zero-waste Armijo backtracking: cover both coarse (1.0) and fine 1-ULP (0.15) FP16 scale steps
        # plus decoupled norm-only / scale-only steps so already-tight models still polish smoothly!
        joint_pairs: list[tuple[float, float]] = (
            [(1.0, 1.0), (0.35, 0.35), (0.15, 0.15), (0.04, 0.04)]
            if (e2e_ckpt_fp32 or step == 1)
            else [(1.0, 1.0), (0.35, 0.35), (0.15, 0.15)]
        )
        decoupled_pairs: list[tuple[float, float]] = (
            [(0.35, 0.0), (0.0, 0.35), (0.15, 0.0), (0.0, 0.15), (0.05, 0.0), (0.0, 1.0)]
            if (decoupled_armijo and not e2e_ckpt_fp32)
            else ([(0.35, 0.0), (0.0, 0.35), (0.15, 0.0), (0.0, 0.10), (0.0, 1.0)] if decoupled_armijo else [])
        )

        # Baseline screen KLD at current best state (cached across steps -> saves 1 eval/step!)
        if use_armijo_screen:
            if cached_base_scr_kld is None:
                cached_base_scr_kld = float(evaluate_validation_kld(
                    _make_fast_reader(), graph, fwd_cfg, val_scr_chunks,
                    ref_val_scr_h, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                    cached_val_ref=cached_scr_ref,
                )["mean_kld"])
            base_scr_kld = cached_base_scr_kld
        else:
            base_scr_kld = best_val_kld

        improved = False
        chosen_mult = 1.0
        vm: dict[str, float] = dict(best_val_metrics)
        best_trial: tuple[float, float, float, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor | None], dict[str, float]] | None = None
        win_scr_kld: float | None = None
        screen_cands: list[tuple[float, float, float, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor | None], dict[str, float]]] = []
        verified_early = False

        # Phase 1: Joint (norm + scale) Armijo with verified-only early exit (never aborts on 8-seq false positive!)
        worse_after_win = 0
        for idx_tr, (mn, ms) in enumerate(joint_pairs):
            tn, td, tdm = _build_trial_deltas(mn, ms)
            _apply_all_deltas(tn, td, tdm)
            vm_t = evaluate_validation_kld(
                _make_fast_reader(), graph, fwd_cfg, val_scr_chunks,
                ref_val_scr_h, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                cached_val_ref=cached_scr_ref,
            )
            vk = vm_t["mean_kld"]
            if math.isfinite(vk) and vk < base_scr_kld:
                cand_t = (vk, mn, ms, tn, td, tdm, vm_t)
                screen_cands.append(cand_t)
                if best_trial is None or vk < best_trial[0]:
                    best_trial = cand_t
                    worse_after_win = 0
                    # Fast exit on strong joint step ONLY after confirming on full 16-seq val!
                    if idx_tr <= 1 and not e2e_ckpt_fp32 and use_armijo_screen:
                        vm_full = evaluate_validation_kld(
                            _make_fast_reader(), graph, fwd_cfg, val_chunks,
                            ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                            cached_val_ref=cached_val_ref,
                        )
                        vk_full = vm_full["mean_kld"]
                        if math.isfinite(vk_full) and vk_full < best_val_kld:
                            win_scr_kld = vk
                            best_trial = (vk_full, mn, ms, tn, td, tdm, vm_full)
                            verified_early = True
                            break
                        else:
                            # Screen-only false positive: drop it and keep searching smaller/decoupled steps!
                            screen_cands.pop()
                            best_trial = min(screen_cands, key=lambda x: x[0]) if screen_cands else None
                else:
                    worse_after_win += 1
                    if worse_after_win >= 2:
                        break
            elif best_trial is not None:
                worse_after_win += 1
                if worse_after_win >= 2:
                    break

        # Phase 2: Decoupled norm-only / scale-only Armijo whenever joint step didn't verify early!
        if decoupled_pairs and not verified_early:
            for mn, ms in decoupled_pairs:
                tn, td, tdm = _build_trial_deltas(mn, ms)
                _apply_all_deltas(tn, td, tdm)
                vm_t = evaluate_validation_kld(
                    _make_fast_reader(), graph, fwd_cfg, val_scr_chunks,
                    ref_val_scr_h, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                    cached_val_ref=cached_scr_ref,
                )
                vk = vm_t["mean_kld"]
                if math.isfinite(vk) and vk < base_scr_kld:
                    cand_t = (vk, mn, ms, tn, td, tdm, vm_t)
                    screen_cands.append(cand_t)
                    if best_trial is None or vk < best_trial[0]:
                        best_trial = cand_t

        # Full 16-seq exact verification gate over top-2 screen candidates when screening was used!
        if not verified_early and use_armijo_screen:
            best_trial = None
            screen_cands.sort(key=lambda x: x[0])
            for cand_vk, mn, ms, tn, td, tdm, _ in screen_cands[:2]:
                _apply_all_deltas(tn, td, tdm)
                vm_full = evaluate_validation_kld(
                    _make_fast_reader(), graph, fwd_cfg, val_chunks,
                    ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                    cached_val_ref=cached_val_ref,
                )
                vk_full = vm_full["mean_kld"]
                if math.isfinite(vk_full) and vk_full < (best_trial[0] if best_trial is not None else best_val_kld):
                    win_scr_kld = cand_vk
                    best_trial = (vk_full, mn, ms, tn, td, tdm, vm_full)

        prev_best_kld = best_val_kld
        if best_trial is not None:
            vk, mn, ms, tn, td, tdm, vm_t = best_trial
            improved = True
            if win_scr_kld is not None:
                cached_base_scr_kld = win_scr_kld
            chosen_mult = max(mn, ms)
            vm = vm_t
            delta_norm = {k: v.clone() for k, v in tn.items()}
            delta_d = {k: v.clone() for k, v in td.items()}
            delta_dm = {k: (v.clone() if v is not None else None) for k, v in tdm.items()}
            _apply_all_deltas(delta_norm, delta_d, delta_dm)
            best_val_kld = vk
            best_val_metrics = dict(vm_t)
            best_dn_snap = {k: v.clone() for k, v in delta_norm.items()}
            best_dd_snap = {k: v.clone() for k, v in delta_d.items()}
            best_ddm_snap = {k: (v.clone() if v is not None else None) for k, v in delta_dm.items()}
            if 0.0 < mn < 1.0:
                lr_n_cur *= mn
            elif mn == 0.0:
                lr_n_cur *= 0.35
            if 0.0 < ms < 1.0:
                lr_s_cur *= ms
            elif ms == 0.0:
                lr_s_cur *= 0.35
            no_imp_streak = 0

        if not improved:
            no_imp_streak += 1
            lr_n_cur *= 0.35
            lr_s_cur *= 0.35
            for k in norm_keys:
                delta_norm[k] = best_dn_snap[k].clone()
                mn_adam[k].zero_()
                vn_adam[k].zero_()
            for k in scale_qtype:
                delta_d[k] = best_dd_snap[k].clone()
                md_adam[k].zero_()
                if delta_dm[k] is not None and best_ddm_snap[k] is not None:
                    delta_dm[k] = best_ddm_snap[k].clone()
                    mdm_adam[k].zero_()
            _apply_all_deltas(delta_norm, delta_d, delta_dm)
            adam_t = 0

        del norm_dir, raw_alpha, raw_beta
        step_logs.append({
            "step": step,
            "train_kld": round(train_kld, 6),
            "val_mean_kld": vm["mean_kld"],
            "val_p99_kld": vm["p99_kld"],
            "val_top1_pct": vm["top1_pct"],
            "mult_used": chosen_mult,
            "improved": improved,
        })
        # V11 Non-Redundant Convergence Gate:
        # 1. If full Armijo backtracking (down to 0.04x/0.15x + decoupled norm/scale) failed on the current
        #    gradient, reverting & zeroing Adam would recompute the EXACT same gradient -> stop immediately!
        # 2. On large real models (`not e2e_ckpt_fp32`), stop once relative step gain < 0.1% (converged!).
        if no_imp_streak >= 1 and (not e2e_ckpt_fp32 or no_imp_streak >= 2):
            break
        if improved and (not e2e_ckpt_fp32):
            rel_step_gain = (prev_best_kld - best_val_kld) / max(prev_best_kld, 1e-12)
            if (step >= 2 and rel_step_gain < 0.001) or (step == 1 and chosen_mult <= 0.10 and rel_step_gain < 0.001):
                break

    # Restore strictly best FP16-snapped state and copy modified GPU u8 buffers ONCE to CPU bytes!
    dequant_cache.clear()
    _apply_all_deltas(best_dn_snap, best_dd_snap, best_ddm_snap, commit_cpu_bytes=True)
    gpu_u8_map.clear()
    d0_gpu.clear()
    dm0_gpu.clear()
    del cached_val_ref, w_lm_ref_gpu, out_nw_ref_gpu
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    best_val_metrics["_act_quant_policy"] = act_quant_policy
    cand.val_metrics = best_val_metrics

    # Count how many FP16 scales actually changed on disk
    n_scales_total = sum(int(v.numel()) for v in d0_map.values()) + sum(int(v.numel()) for v in dm0_map.values() if v is not None)
    n_scales_changed = 0
    for qn, qt in scale_qtype.items():
        if qn in cand.packed_overrides:
            d_fin, dm_fin = extract_fp16_scales(cand.packed_overrides[qn][0], qt)
            n_scales_changed += int((d_fin != d0_map[qn]).sum().item())
            if dm_fin is not None and dm0_map[qn] is not None:
                n_scales_changed += int((dm_fin != dm0_map[qn]).sum().item())

    start_kld = start_kld_eval
    total_norm_scalars = sum(int(v.numel()) for v in g_init_eff.values())
    del base_raw_bytes, d0_map, dm0_map, delta_d, delta_dm, md_adam, mdm_adam
    del best_dn_snap, best_dd_snap, best_ddm_snap, g_init_eff, delta_norm, mn_adam, vn_adam
    gc.collect()

    info = {
        "act_quant_policy": act_quant_policy,
        "decoupled_armijo": decoupled_armijo,
        "n_norm_tensors": len(norm_keys),
        "n_scale_tensors": len(scale_qtype),
        "total_norm_scalars": total_norm_scalars,
        "total_fp16_scales": n_scales_total,
        "fp16_scales_changed": n_scales_changed,
        "steps_run": len(step_logs),
        "start_val_kld": start_kld,
        "best_val_kld": best_val_kld,
        "val_delta_pct": round((best_val_kld - start_kld) / max(start_kld, 1e-12) * 100.0, 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "trajectory": step_logs,
    }
    return cand, info


# ---------------------------------------------------------------------------
# Stage 2: End-to-End Gradient-Guided Boundary Integer Code Flip Polish (`q +/- 1`)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _score_and_propose_flips_for_tensor(
    raw: bytes | torch.Tensor,
    shape: tuple[int, int],
    qtype: str,
    G_W: torch.Tensor,
    gamma_row: torch.Tensor | None,
    h_diag_col: torch.Tensor | None,
    curv_damp: float = 1.5,
) -> dict[str, Any] | None:
    """
    Score ALL candidate adjacent integer code flips `q -> q +/- 1` in one quantized tensor on GPU:
        dKL(s) = G_W * delta(s) + 0.5 * curv_damp * gamma_i * h_j * delta(s)^2
    Selects AT MOST 1 strictly-improving flip (`dKL < -1e-11`) per 32-element sub-block so
    simultaneous flips are nearly orthogonal (minimal cross-term Hessian interference!).
    Returns compact CPU proposal dict `(flat_indices, new_codes, scores)` or None if no improving flips.
    """
    if qtype not in CODE_FLIP_QTYPES:
        return None
    O, I = shape
    dev = G_W.device
    spec = GGML_SPECS[qtype]
    bs, ts = spec.block_size, spec.type_size
    if I % bs != 0 or I % 32 != 0:
        return None
    n_sb = I // bs
    n_blk = O * n_sb

    u8 = (raw.to(dev) if isinstance(raw, torch.Tensor) else _raw_to_u8_gpu(raw, dev)).reshape(O, n_sb, ts)
    # Build effective per-element step sizes (delta_plus, delta_minus) and current integer codes (O, I)
    if qtype in ("q4_K", "q5_K"):
        qmax = 15 if qtype == "q4_K" else 31
        d_f16, _, sc_i, _, q_i = _unpack_q4k_q5k_full(u8.reshape(n_blk, 1, ts), qtype)
        dl = (d_f16.float() * sc_i.float()).unsqueeze(-1).expand(n_blk, 8, 32).reshape(O, I)
        codes = q_i.reshape(O, I)
        c_p = (codes + 1).clamp(0, qmax)
        c_m = (codes - 1).clamp(0, qmax)
        dp = (c_p - codes).float() * dl
        dm = (c_m - codes).float() * dl
    elif qtype == "q6_K":
        d_f16, s_i, q_i = _unpack_q6k_full(u8.reshape(n_blk, 1, ts))
        dl = (d_f16.float() * s_i.float()).unsqueeze(-1).expand(n_blk, 16, 16).reshape(O, I)
        codes = q_i.reshape(O, I)  # in [-32, 31]
        c_p = (codes + 1).clamp(-32, 31)
        c_m = (codes - 1).clamp(-32, 31)
        dp = (c_p - codes).float() * dl
        dm = (c_m - codes).float() * dl
    elif qtype == "iq4_xs":
        kv = _get_const("iq4_nl", dev)
        d_f16, ls_s, idx = _unpack_iq4_xs_full(u8.reshape(n_blk, 1, ts))
        dl = (d_f16.float() * ls_s.float()).unsqueeze(-1).expand(n_blk, 8, 32).reshape(O, I)
        codes = idx.reshape(O, I)
        c_p = (codes + 1).clamp(0, 15)
        c_m = (codes - 1).clamp(0, 15)
        w0 = kv[codes.long()]
        dp = dl * (kv[c_p.long()] - w0)
        dm = dl * (kv[c_m.long()] - w0)
    elif qtype == "q4_0":
        b = u8.reshape(n_blk, 18)
        d = b[:, 0:2].contiguous().view(torch.float16).float()  # (n_blk, 1)
        qs = b[:, 2:].to(torch.int32)
        codes = torch.cat([qs & 0x0F, qs >> 4], dim=-1).reshape(O, I)
        dl = d.expand(n_blk, 32).reshape(O, I)
        c_p = (codes + 1).clamp(0, 15)
        c_m = (codes - 1).clamp(0, 15)
        dp = (c_p - codes).float() * dl
        dm = (c_m - codes).float() * dl
    elif qtype == "iq4_nl":
        kv = _get_const("iq4_nl", dev)
        b = u8.reshape(n_blk, 18)
        d = b[:, 0:2].contiguous().view(torch.float16).float()
        qs = b[:, 2:].to(torch.int32)
        codes = torch.cat([qs & 0x0F, qs >> 4], dim=-1).reshape(O, I)
        dl = d.expand(n_blk, 32).reshape(O, I)
        c_p = (codes + 1).clamp(0, 15)
        c_m = (codes - 1).clamp(0, 15)
        w0 = kv[codes.long()]
        dp = dl * (kv[c_p.long()] - w0)
        dm = dl * (kv[c_m.long()] - w0)
    elif qtype == "mxfp4":
        svals = torch.tensor(_MXFP4_SORTED_VALS, device=dev, dtype=torch.float32)
        inv_code = torch.zeros(16, device=dev, dtype=torch.int32)
        for si, scv in enumerate(_MXFP4_SORTED_CODES):
            inv_code[scv] = si
        inv_code[8] = 7
        b = u8.reshape(n_blk, 17)
        d = _e8m0_to_fp32_half_torch(b[:, 0:1])
        qs = b[:, 1:].to(torch.int32)
        raw_c = torch.cat([qs & 0x0F, qs >> 4], dim=-1)
        codes = inv_code[raw_c.long()].reshape(O, I)
        dl = d.expand(n_blk, 32).reshape(O, I)
        c_p = (codes + 1).clamp(0, 14)
        c_m = (codes - 1).clamp(0, 14)
        w0 = svals[codes.long()]
        dp = dl * (svals[c_p.long()] - w0)
        dm = dl * (svals[c_m.long()] - w0)
    elif qtype == "q8_0":
        b = u8.reshape(n_blk, 34)
        d = b[:, 0:2].contiguous().view(torch.float16).float()
        codes = b[:, 2:].view(torch.int8).to(torch.int32).reshape(O, I)
        dl = d.expand(n_blk, 32).reshape(O, I)
        c_p = (codes + 1).clamp(-127, 127)
        c_m = (codes - 1).clamp(-127, 127)
        dp = (c_p - codes).float() * dl
        dm = (c_m - codes).float() * dl
    else:
        return None

    # Exact 2nd-order curvature coefficient: 0.5 * curv_damp * gamma_i * h_j
    g_col = (
        gamma_row.to(device=dev, dtype=torch.float32).reshape(O, 1).clamp(min=1e-18)
        if (gamma_row is not None and gamma_row.numel() == O)
        else torch.ones((O, 1), device=dev, dtype=torch.float32) * 1e-4
    )
    h_row = (
        h_diag_col.to(device=dev, dtype=torch.float32).reshape(1, I).clamp(min=1e-12)
        if (h_diag_col is not None and h_diag_col.numel() == I)
        else torch.ones((1, I), device=dev, dtype=torch.float32)
    )
    curv = 0.5 * curv_damp * g_col * h_row  # (O, I)

    # Mask out boundary no-ops (where c_p == codes or c_m == codes)
    score_p = torch.where(c_p != codes, G_W * dp + curv * (dp * dp), torch.zeros_like(G_W))
    score_m = torch.where(c_m != codes, G_W * dm + curv * (dm * dm), torch.zeros_like(G_W))
    pick_p = score_p <= score_m
    best_score = torch.where(pick_p, score_p, score_m)
    best_code = torch.where(pick_p, c_p, c_m)

    # Restrict to AT MOST 1 flip per 32-element sub-block!
    n_sub32 = I // 32
    sc32 = best_score.reshape(O, n_sub32, 32)
    cd32 = best_code.reshape(O, n_sub32, 32)
    min_sc, arg_k = sc32.min(dim=-1)  # (O, n_sub32)
    valid = min_sc < -1e-11
    if not bool(valid.any().item()):
        return None

    # Compute flat indices in (O * I) for valid winning sub-blocks
    sb_rows = torch.arange(O, device=dev, dtype=torch.int64).unsqueeze(1).expand(O, n_sub32)
    sb_cols = torch.arange(n_sub32, device=dev, dtype=torch.int64).unsqueeze(0).expand(O, n_sub32) * 32 + arg_k.long()
    flat_idx = (sb_rows * I + sb_cols)[valid]
    win_codes = cd32.gather(-1, arg_k.unsqueeze(-1)).squeeze(-1)[valid].to(torch.int16)
    win_scores = min_sc[valid]
    # Keep top-K most-improving flips per tensor on GPU (caps CPU proposal memory < 25 MB!)
    max_keep = max(2048, int(O * I * 0.002))
    if win_scores.numel() > max_keep:
        top_sc, top_pos = torch.topk(win_scores, k=max_keep, largest=False)
        flat_idx = flat_idx[top_pos]
        win_codes = win_codes[top_pos]
        win_scores = top_sc
    return {
        "qtype": qtype,
        "shape": (O, I),
        "flat_idx": flat_idx.cpu(),
        "new_codes": win_codes.cpu(),
        "scores": win_scores.cpu(),
    }


@torch.no_grad()
def apply_code_flips_gpu_u8(
    u8_src: torch.Tensor,
    shape: tuple[int, int],
    qtype: str,
    flat_idx: torch.Tensor,
    new_codes: torch.Tensor,
) -> torch.Tensor:
    """
    V11 Zero-D2H GPU Code Flipper: clones `u8_src` on GPU and applies sparse integer code flips
    BIT-EXACTLY (0.0 diff vs `gguf.quants.dequantize`, preserving all FP16 headers verbatim!).
    """
    if flat_idx.numel() == 0:
        return u8_src
    O, I = shape
    spec = GGML_SPECS[qtype]
    bs, ts = spec.block_size, spec.type_size
    n_sb = I // bs
    n_blk = O * n_sb
    device = u8_src.device

    u8 = u8_src.clone().reshape(n_blk, ts)
    idx_dev = flat_idx.to(device=device, dtype=torch.int64)
    nc_dev = new_codes.to(device=device, dtype=torch.int32)

    if qtype == "q4_K":
        qs = u8[:, 16:].reshape(n_blk, 4, 32).to(torch.int32)
        q_i = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(-1)
        q_i[idx_dev] = nc_dev.clamp(0, 15)
        q4 = q_i.reshape(n_blk, 4, 2, 32)
        u8[:, 16:] = (q4[:, :, 0, :] | (q4[:, :, 1, :] << 4)).reshape(n_blk, 128).to(torch.uint8)
    elif qtype == "q5_K":
        qh = u8[:, 16:48].to(torch.int32)
        shifts = torch.arange(8, device=device, dtype=torch.int32).view(1, 8, 1)
        qh_bits = ((qh.unsqueeze(1) >> shifts) & 1) << 4
        qs = u8[:, 48:].reshape(n_blk, 4, 32).to(torch.int32)
        ql = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(n_blk, 8, 32)
        q_i = (ql | qh_bits).reshape(-1)
        q_i[idx_dev] = nc_dev.clamp(0, 31)
        q8 = q_i.reshape(n_blk, 8, 32)
        q4 = q8.reshape(n_blk, 4, 2, 32)
        u8[:, 16:48] = (((q8 >> 4) & 1) << shifts).sum(dim=1).to(torch.uint8)
        u8[:, 48:] = ((q4[:, :, 0, :] & 0x0F) | ((q4[:, :, 1, :] & 0x0F) << 4)).reshape(n_blk, 128).to(torch.uint8)
    elif qtype == "q6_K":
        d_f16, s_i, q_i = _unpack_q6k_full(u8.reshape(n_blk, 1, 210))
        q_flat = q_i.reshape(-1)
        q_flat[idx_dev] = nc_dev.clamp(-32, 31)
        u8 = _pack_q6k_from_params(d_f16, s_i, q_flat.reshape(n_blk, 16, 16)).reshape(n_blk, 210)
    elif qtype == "iq4_xs":
        qs = u8[:, 8:].reshape(n_blk, 8, 16).to(torch.int32)
        c = torch.cat([qs & 0x0F, qs >> 4], dim=-1).reshape(-1)
        c[idx_dev] = nc_dev.clamp(0, 15)
        c8 = c.reshape(n_blk, 8, 32)
        u8[:, 8:] = ((c8[:, :, :16] & 0x0F) | ((c8[:, :, 16:] & 0x0F) << 4)).reshape(n_blk, 128).to(torch.uint8)
    elif qtype in ("q4_0", "iq4_nl"):
        qs = u8[:, 2:].to(torch.int32)
        c = torch.cat([qs & 0x0F, qs >> 4], dim=-1).reshape(-1)
        c[idx_dev] = nc_dev.clamp(0, 15)
        c32 = c.reshape(n_blk, 32)
        u8[:, 2:] = ((c32[:, :16] & 0x0F) | ((c32[:, 16:] & 0x0F) << 4)).to(torch.uint8)
    elif qtype == "mxfp4":
        scodes = torch.tensor(_MXFP4_SORTED_CODES, device=device, dtype=torch.int32)
        inv_code = torch.zeros(16, device=device, dtype=torch.int32)
        for si, scv in enumerate(_MXFP4_SORTED_CODES):
            inv_code[scv] = si
        inv_code[8] = 7
        qs = u8[:, 1:].to(torch.int32)
        raw_c = torch.cat([qs & 0x0F, qs >> 4], dim=-1)
        sidx = inv_code[raw_c.long()].reshape(-1)
        sidx[idx_dev] = nc_dev.clamp(0, 14)
        mc = scodes[sidx.long()].reshape(n_blk, 32)
        u8[:, 1:] = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
    elif qtype == "q8_0":
        q_flat = u8[:, 2:].view(torch.int8).to(torch.int32).reshape(-1)
        q_flat[idx_dev] = nc_dev.clamp(-127, 127)
        u8[:, 2:] = q_flat.reshape(n_blk, 32).to(torch.int8).view(torch.uint8)
    else:
        raise ValueError(f"Unsupported bit-exact code flip qtype: {qtype}")

    return u8.reshape(-1)


@torch.no_grad()
def apply_code_flips_bit_exact(
    raw: bytes,
    shape: tuple[int, int],
    qtype: str,
    flat_idx: torch.Tensor,
    new_codes: torch.Tensor,
    device: str | torch.device = "cuda",
) -> bytes:
    """
    Apply sparse integer code flips to packed GGML bytes BIT-EXACTLY (0.0 diff vs `gguf.quants.dequantize`,
    preserving all FP16 scales and sub-block headers verbatim!).
    """
    if flat_idx.numel() == 0:
        return raw
    u8 = apply_code_flips_gpu_u8(_raw_to_u8_gpu(raw, device), shape, qtype, flat_idx, new_codes)
    return u8.reshape(-1).cpu().numpy().tobytes()


def polish_boundary_code_flips_e2e(
    store: GGUFWeightStore,
    specs: dict[str, TensorSpec],
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    base_state: CandidateState,
    train_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    ref_train_h_cpu: torch.Tensor,
    ref_val_h_cpu: torch.Tensor,
    ref_out_nw_cpu: torch.Tensor | None,
    ref_reader: LayeredWeightReader,
    gamma_fair: dict[str, torch.Tensor],
    imp_fair: dict[str, torch.Tensor],
    n_rounds: int = 2,
    curv_damp: float = 2.0,
    frac_grid: tuple[float, ...] = (0.000002, 0.00001, 0.00005, 0.00025),
    microbatch: int = 2,
    act_quant_policy: str = "none",
    device: str = "cuda",
) -> tuple[CandidateState, dict[str, Any]]:
    """
    End-to-End Gradient-Guided Boundary Integer Code Flip Polish (`q -> q +/- 1`):
      1. Computes exact end-to-end logit KL gradient G_l = d KL / d W_hat_l on Domain-Fair probes.
      2. Scores candidate boundary flips with Fair Fisher gamma_fair & Fair Hessian diag h_fair,
         capping at 1 flip per 32-elem sub-block to keep flips nearly orthogonal.
      3. Line-searches global sparsity across `frac_grid` on exact bit-packed GGML blocks and
         commits STRICTLY iff held-out Multi-Domain Fair Validation KLD decreases!
    """
    t0 = time.perf_counter()
    topo = graph.topology
    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
    lm_key = topo.output_key if topo.output_key else topo.embd_key

    incumbent = base_state.shallow_clone()
    act_qmodes = build_act_qmodes(specs, incumbent.alloc, act_quant_policy)
    lm_act_m = act_qmodes.get(lm_key, "none") if act_qmodes else "none"
    cached_val_ref = build_cached_val_ref(
        topo, val_chunks, ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device,
    )
    w_lm_ref_gpu = cached_val_ref["w_lm_ref_gpu"]
    # Upload incumbent packed overrides ONCE to GPU for fast zero-H2D val evals & Phase A/C!
    total_ov_bytes = sum(len(b) for b, _ in incumbent.packed_overrides.values())
    use_gpu_res = bool(str(device).startswith("cuda") and total_ov_bytes <= int(4.5 * (1024 ** 3)))
    inc_gpu_u8: dict[str, tuple[torch.Tensor, str]] = (
        {qn: (_raw_to_u8_gpu(rb, device), qt) for qn, (rb, qt) in incumbent.packed_overrides.items()}
        if use_gpu_res else {}
    )
    if ("mean_kld" not in incumbent.val_metrics) or (
        act_qmodes is not None and incumbent.val_metrics.get("_act_quant_policy") != act_quant_policy
    ):
        incumbent.val_metrics = evaluate_validation_kld(
            LayeredWeightReader(store, specs, incumbent.packed_overrides, incumbent.fp32_overrides, gpu_u8_overrides=inc_gpu_u8 if use_gpu_res else None),
            graph, fwd_cfg, val_chunks,
            ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
            cached_val_ref=cached_val_ref,
        )
        incumbent.val_metrics["_act_quant_policy"] = act_quant_policy
    best_val_kld = float(incumbent.val_metrics.get("mean_kld", float("inf")))
    start_val_kld = best_val_kld
    total_flips_committed = 0
    round_logs: list[dict[str, Any]] = []

    n_c, T = train_chunks.shape
    D = specs[topo.embd_key].shape[-1]
    n_tok_tot = float(n_c * T)

    # Use compact outer batch (1600 MB BF16 cap -> single outer_batch pass!)
    bytes_per_seq_bf16 = max(topo.n_layers, 1) * T * D * 2
    max_single_ob = max(1, min(n_c, int((1600 * 1024 * 1024) // max(bytes_per_seq_bf16, 1))))
    if max_single_ob < n_c:
        sel = torch.linspace(0, n_c - 1, max_single_ob).round().long()
        work_chunks = train_chunks[sel]
        work_ref_h = ref_train_h_cpu[sel]
    else:
        work_chunks = train_chunks
        work_ref_h = ref_train_h_cpu
    nb = work_chunks.shape[0]
    n_tok_w = float(nb * T)
    eff_bwd_mb = microbatch
    base_dq_cache: dict[str, torch.Tensor] = {}
    dq_max_bytes = 0
    use_bf16_cf_amp = bool(
        (nb * max(topo.n_layers, 1) * T * D * 4) > (128 * 1024 * 1024)
        and str(device).startswith("cuda")
        and torch.cuda.is_bf16_supported()
    )
    if str(device).startswith("cuda") and D <= 4096:
        fb_cf, _ = torch.cuda.mem_get_info()
        if fb_cf > int(4.5 * (1024 ** 3)):
            eff_bwd_mb = max(microbatch, 4)

    use_cf_screen = bool(val_chunks.shape[0] >= 12 and use_bf16_cf_amp)
    if use_cf_screen:
        cf_scr_chunks = val_chunks[::2]
        cf_scr_ref_h = ref_val_h_cpu[::2]
        cf_scr_cached = {
            "w_lm_ref_gpu": cached_val_ref["w_lm_ref_gpu"],
            "hr_val_gpu": cached_val_ref["hr_val_gpu"][::2].contiguous(),
            "eval_second_half": cached_val_ref["eval_second_half"],
        }
    else:
        cf_scr_chunks = val_chunks
        cf_scr_ref_h = ref_val_h_cpu
        cf_scr_cached = cached_val_ref

    for r_i in range(1, n_rounds + 1):
        reader = LayeredWeightReader(
            store, specs, incumbent.packed_overrides, incumbent.fp32_overrides,
            gpu_u8_overrides=inc_gpu_u8 if use_gpu_res else None,
            dequant_cache=base_dq_cache if (use_gpu_res and dq_max_bytes > 0) else None,
            dequant_cache_max_bytes=dq_max_bytes if use_gpu_res else 0,
        )
        rope_freqs = reader.read_fp32("rope_freqs.weight", device) if fwd_cfg["has_rope_freqs"] else None
        rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}

        # Forward saving compact BF16 checkpoints
        ckpts_cpu: list[torch.Tensor] = []
        with torch.no_grad():
            w_emb = reader.read_fp32(topo.embd_key, device)
            X = w_emb[work_chunks.to(device)].float()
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
                    if use_bf16_cf_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            X[b0:b1], _ = _forward_layer_diff(
                                X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                                act_qmodes=act_qmodes,
                            )
                    else:
                        X[b0:b1], _ = _forward_layer_diff(
                            X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                            act_qmodes=act_qmodes,
                        )
                del lw
            X_fin_cpu = X.cpu()
            del X

        # Phase B: Seed exact KL gradient G_cur_cpu (reusing GPU-cached BF16 w_lm_ref!)
        G_cur_cpu = torch.empty((nb, T, D), dtype=torch.float32)
        w_lm = reader.read_fp32(lm_key, device)
        w_lm_ref = w_lm_ref_gpu
        out_nw = reader.read_fp32(topo.output_norm_key, device) if topo.output_norm_key else None
        out_nw_ref = ref_out_nw_cpu.to(device=device, dtype=torch.float32) if ref_out_nw_cpu is not None else None
        b_lm_cf = 2 if (use_bf16_cf_amp and w_lm.shape[0] <= 160000 and T <= 512) else 1
        for b0 in range(0, nb, b_lm_cf):
            b1 = min(b0 + b_lm_cf, nb)
            x_fin = X_fin_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
            with torch.enable_grad():
                h_n = rmsnorm_diff(x_fin, out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else x_fin
                with torch.no_grad():
                    h_n_det = sim_act(h_n.detach(), lm_act_m) if lm_act_m != "none" else h_n.detach()
                    p_cur = F.softmax(F.linear(h_n_det, w_lm), dim=-1)
                    hr = work_ref_h[b0:b1].to(device=device, dtype=torch.float32)
                    if out_nw_ref is not None:
                        hr = rmsnorm_diff(hr, out_nw_ref, topo.rms_eps, topo.norm_offset)
                    p_ref = F.softmax(F.linear(hr.to(w_lm_ref.dtype), w_lm_ref).float(), dim=-1)
                    g_h_n = torch.matmul((p_cur - p_ref) / n_tok_w, w_lm)
                    del p_cur, p_ref, hr
                gx = torch.autograd.grad(h_n, x_fin, grad_outputs=g_h_n)[0]
                G_cur_cpu[b0:b1] = gx.detach().cpu()
            del x_fin, h_n, g_h_n
        del w_lm, out_nw, out_nw_ref, X_fin_cpu

        # Phase C: Layer-by-layer reverse pass collecting compact flip proposals (< 15 MB CPU!)
        proposals: dict[str, dict[str, Any]] = {}
        total_eligible_params = 0
        for lid in range(topo.n_layers - 1, -1, -1):
            sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
            lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
            cos, sin, win = (None, None, 0)
            if at_u is not None:
                cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
            x_layer_cpu = ckpts_cpu[lid]

            w_slots = _layer_linear_weight_slots(lw, sc_u, at_u, sw_u)
            diff_w: list[tuple[str, torch.Tensor, bytes, str]] = []
            w_grad_acc: dict[str, torch.Tensor] = {}
            for tname, sec, fld in w_slots:
                pair = _get_raw_tensor_bytes(store, incumbent, tname)
                if pair is None or pair[1] not in CODE_FLIP_QTYPES:
                    continue
                raw_b, qt = pair
                wt = lw[sec][fld].detach().requires_grad_(True)
                lw[sec][fld] = wt
                diff_w.append((tname, wt, raw_b, qt))
                w_grad_acc[tname] = torch.zeros_like(wt)
                total_eligible_params += int(wt.numel())

            w_tensors = [wt for _, wt, _, _ in diff_w]
            for b0 in range(0, nb, eff_bwd_mb):
                b1 = min(b0 + eff_bwd_mb, nb)
                x_in = x_layer_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
                g_out = G_cur_cpu[b0:b1].to(device=device, dtype=torch.float32)
                with torch.enable_grad():
                    if use_bf16_cf_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            x_out, _ = _forward_layer_diff(
                                x_in, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                                act_qmodes=act_qmodes,
                            )
                    else:
                        x_out, _ = _forward_layer_diff(
                            x_in, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                            act_qmodes=act_qmodes,
                        )
                    gs = torch.autograd.grad(x_out, [x_in] + w_tensors, grad_outputs=g_out, allow_unused=True)
                G_cur_cpu[b0:b1] = gs[0].detach().cpu() if gs[0] is not None else 0.0
                for (tname, _, _, _), gt in zip(diff_w, gs[1:]):
                    if gt is not None:
                        w_grad_acc[tname] += gt.detach()
                del x_in, g_out, x_out, gs

            for tname, wt, raw_b, qt in diff_w:
                raw_in: bytes | torch.Tensor = inc_gpu_u8[tname][0] if (use_gpu_res and tname in inc_gpu_u8) else raw_b
                prop = _score_and_propose_flips_for_tensor(
                    raw_in, (wt.shape[0], wt.shape[1]), qt, w_grad_acc[tname],
                    gamma_fair.get(tname), imp_fair.get(tname), curv_damp=curv_damp,
                )
                if prop is not None:
                    prop["raw_base"] = raw_b
                    proposals[tname] = prop
            ckpts_cpu[lid] = torch.empty(0)
            del lw, w_grad_acc, diff_w, w_tensors

        del G_cur_cpu, ckpts_cpu
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        if not proposals or total_eligible_params == 0:
            round_logs.append({"round": r_i, "n_candidates": 0, "committed_flips": 0, "accepted": False})
            break

        # Concatenate all candidate scores globally to find exact threshold for each sparsity fraction
        all_scores = torch.cat([p["scores"] for p in proposals.values()], dim=0)
        n_cands = int(all_scores.numel())
        sorted_scores, _ = torch.sort(all_scores)  # ascending (most negative = biggest KL drop first!)

        if use_cf_screen:
            base_cf_scr_kld = float(evaluate_validation_kld(
                reader, graph, fwd_cfg, cf_scr_chunks,
                cf_scr_ref_h, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                cached_val_ref=cf_scr_cached,
            )["mean_kld"])
        else:
            base_cf_scr_kld = best_val_kld

        best_round_kld = base_cf_scr_kld
        best_round_flips = 0
        best_round_frac = 0.0
        best_round_vm: dict[str, float] | None = None
        best_round_thresh: float | None = None

        worse_streak = 0
        for frac in frac_grid:
            k_target = min(n_cands, max(1, int(round(total_eligible_params * frac))))
            thresh = float(sorted_scores[k_target - 1].item())
            n_applied = 0
            if use_gpu_res:
                trial_gpu_u8 = dict(inc_gpu_u8)
                trial_dq = dict(base_dq_cache) if base_dq_cache else None
                for tname, prop in proposals.items():
                    mask = prop["scores"] <= thresh
                    cnt = int(mask.sum().item())
                    if cnt == 0:
                        continue
                    u8_base = inc_gpu_u8[tname][0] if tname in inc_gpu_u8 else _raw_to_u8_gpu(prop["raw_base"], device)
                    u8_new = apply_code_flips_gpu_u8(
                        u8_base, prop["shape"], prop["qtype"],
                        prop["flat_idx"][mask], prop["new_codes"][mask],
                    )
                    trial_gpu_u8[tname] = (u8_new, prop["qtype"])
                    if trial_dq is not None:
                        trial_dq.pop(tname, None)
                    n_applied += cnt
                trial_reader = LayeredWeightReader(
                    store, specs, incumbent.packed_overrides, incumbent.fp32_overrides,
                    gpu_u8_overrides=trial_gpu_u8,
                    dequant_cache=trial_dq,
                    dequant_cache_max_bytes=0,
                )
                vm = evaluate_validation_kld(
                    trial_reader, graph, fwd_cfg, cf_scr_chunks,
                    cf_scr_ref_h, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                    cached_val_ref=cf_scr_cached,
                )
                del trial_gpu_u8, trial_dq, trial_reader
            else:
                cand = incumbent.shallow_clone()
                for tname, prop in proposals.items():
                    mask = prop["scores"] <= thresh
                    cnt = int(mask.sum().item())
                    if cnt == 0:
                        continue
                    new_raw = apply_code_flips_bit_exact(
                        prop["raw_base"], prop["shape"], prop["qtype"],
                        prop["flat_idx"][mask], prop["new_codes"][mask], device=device,
                    )
                    cand.packed_overrides[tname] = (new_raw, prop["qtype"])
                    n_applied += cnt
                vm = evaluate_validation_kld(
                    LayeredWeightReader(store, specs, cand.packed_overrides, cand.fp32_overrides),
                    graph, fwd_cfg, cf_scr_chunks,
                    cf_scr_ref_h, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                    cached_val_ref=cf_scr_cached,
                )
                del cand

            if math.isfinite(vm["mean_kld"]) and vm["mean_kld"] < best_round_kld:
                best_round_kld = vm["mean_kld"]
                best_round_vm = vm
                best_round_flips = n_applied
                best_round_frac = frac
                best_round_thresh = thresh
                worse_streak = 0
            else:
                worse_streak += 1
                # Valley-stop: if we already beat incumbent and 2 larger fractions regress, OR if the first
                # 2 smallest fractions BOTH clearly regress (> 0.00015 KLD), stop cleanly!
                if best_round_vm is not None and worse_streak >= 2:
                    break
                if best_round_vm is None and worse_streak >= 2 and (vm["mean_kld"] - base_cf_scr_kld) > 0.00015:
                    break

        # Full 16-seq exact verification gate when screening found a candidate!
        if best_round_vm is not None and best_round_thresh is not None and use_cf_screen:
            ver_gpu_u8 = dict(inc_gpu_u8) if use_gpu_res else None
            ver_cand = incumbent.shallow_clone()
            for tname, prop in proposals.items():
                mask = prop["scores"] <= best_round_thresh
                if not bool(mask.any().item()):
                    continue
                if use_gpu_res and ver_gpu_u8 is not None and tname in inc_gpu_u8:
                    ver_gpu_u8[tname] = (
                        apply_code_flips_gpu_u8(inc_gpu_u8[tname][0], prop["shape"], prop["qtype"], prop["flat_idx"][mask], prop["new_codes"][mask]),
                        prop["qtype"],
                    )
                else:
                    ver_cand.packed_overrides[tname] = (
                        apply_code_flips_bit_exact(prop["raw_base"], prop["shape"], prop["qtype"], prop["flat_idx"][mask], prop["new_codes"][mask], device=device),
                        prop["qtype"],
                    )
            vm_full = evaluate_validation_kld(
                LayeredWeightReader(store, specs, ver_cand.packed_overrides, ver_cand.fp32_overrides, gpu_u8_overrides=ver_gpu_u8),
                graph, fwd_cfg, val_chunks,
                ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device, act_qmodes=act_qmodes,
                cached_val_ref=cached_val_ref,
            )
            del ver_gpu_u8, ver_cand
            if math.isfinite(vm_full["mean_kld"]) and vm_full["mean_kld"] < best_val_kld:
                best_round_kld = vm_full["mean_kld"]
                best_round_vm = vm_full
            else:
                best_round_vm = None
                best_round_thresh = None

        if best_round_vm is not None and best_round_thresh is not None:
            rel_d = (best_round_kld - best_val_kld) / max(best_val_kld, 1e-12) * 100.0
            win_cand = incumbent.shallow_clone()
            for tname, prop in proposals.items():
                mask = prop["scores"] <= best_round_thresh
                if not bool(mask.any().item()):
                    continue
                if use_gpu_res and tname in inc_gpu_u8:
                    u8_win = apply_code_flips_gpu_u8(
                        inc_gpu_u8[tname][0], prop["shape"], prop["qtype"],
                        prop["flat_idx"][mask], prop["new_codes"][mask],
                    )
                    inc_gpu_u8[tname] = (u8_win, prop["qtype"])
                    base_dq_cache.pop(tname, None)
                    win_cand.packed_overrides[tname] = (u8_win.reshape(-1).cpu().numpy().tobytes(), prop["qtype"])
                else:
                    new_raw = apply_code_flips_bit_exact(
                        prop["raw_base"], prop["shape"], prop["qtype"],
                        prop["flat_idx"][mask], prop["new_codes"][mask], device=device,
                    )
                    win_cand.packed_overrides[tname] = (new_raw, prop["qtype"])
                    if use_gpu_res:
                        inc_gpu_u8[tname] = (_raw_to_u8_gpu(new_raw, device), prop["qtype"])
                        base_dq_cache.pop(tname, None)
            win_cand.val_metrics = best_round_vm
            incumbent = win_cand
            best_val_kld = best_round_kld
            total_flips_committed += best_round_flips
            round_logs.append({
                "round": r_i,
                "n_candidates": n_cands,
                "chosen_frac": best_round_frac,
                "committed_flips": best_round_flips,
                "val_mean_kld": best_val_kld,
                "val_p99_kld": incumbent.val_metrics.get("p99_kld"),
                "val_top1_pct": incumbent.val_metrics.get("top1_pct"),
                "rel_delta_pct": round(rel_d, 3),
                "accepted": True,
            })
            del proposals, all_scores, sorted_scores
            gc.collect()
        else:
            del proposals, all_scores, sorted_scores
            gc.collect()
            round_logs.append({
                "round": r_i,
                "n_candidates": n_cands,
                "committed_flips": 0,
                "val_mean_kld": best_val_kld,
                "accepted": False,
            })
            break

    base_dq_cache.clear()
    inc_gpu_u8.clear()
    del cached_val_ref, w_lm_ref_gpu
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    info = {
        "rounds_run": len(round_logs),
        "total_flips_committed": total_flips_committed,
        "start_val_kld": start_val_kld,
        "best_val_kld": best_val_kld,
        "val_delta_pct": round((best_val_kld - start_val_kld) / max(start_val_kld, 1e-12) * 100.0, 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rounds": round_logs,
    }
    return incumbent, info
