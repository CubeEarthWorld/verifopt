"""
VerifOpt V6 — Whole-Model Chain-Propagated Fixed-Point Optimization Pipeline (`verif_pipeline_v6.py`).

Builds cleanly on V3–V5 modules (zero duplication, ZERO Unsloth-specific recipe code, ZERO hardcoded model hacks!):
  1. True 2nd-Order Diagonal Output-Fisher Collector (`output_fisher.py`, < 3.5 GB VRAM, < 2 GB RAM):
       gamma_{l, i} = E_{x, v ~ p_ref(.|x)}[ (d log p_theta(v|x) / d y_{l,i})^2 ]
     + exact analytical LM-head Fisher p*(1-p) + exact sparse input-embedding lookup Fisher.
  2. Pure Output-Fisher 2D Pure Heap-MCKP (`mckp_planner.py`, ZERO hardcoded layer-sensitivity priors!)
     paired with Blackwell GB203 empirical throughput profile (`hw_profile_rtx5070ti.json`).
  3. GPU Full-H_SS Alternating Discrete Super-Block Coordinate Descent (`ggml_codec.py` + `hessian_ldlq.py`):
     closed-form FP16 (d, dmin) + vectorized discrete (sc, mn) search + tile-batched full-H_SS code CD
     with strict per-row monotonicity & 0.0e+00 match vs `gguf.quants.dequantize`.
  4. Whole-Model Chain-Propagated Multi-Round Fixed-Point Loop (`chain_fixed_point.py`, Rounds 1 -> 2 -> 3):
     - Disjoint `calib_train` (64 seqs) vs `calib_val` (16 seqs) held-out monotonic acceptance gate
     - Round 2 dynamic bit reallocation within identical `target_bpw` budget using post-quant Fisher + measured LDLQ gain
     - Targeted high-impact chain re-quantization + coupled continuous F32 `norm_w` / `output_norm` chain alignment
     - Strict monotonic acceptance (`val_kld[t] < val_kld[t-1]`, clean rollback on non-improvement)
  5. Composable Quantized-Input Mode (e.g. Unsloth-Q4_K_M -> self-referenced V6 Opt, ZERO BF16, ZERO Unsloth code!)
  6. Spectral-Lipschitz Certificate + 256B Execution-Order GGUF Layout + Zero-TCB Rust `--mode disk-quant` Audit!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

from algebraic_fusion import (
    absorb_prenorm_scale,
    detect_swiglu_redundancy,
    transform_linear_bias,
    verify_gguf_execution_layout,
)
from arch_graph import build_arch_graph
from cayley_spin import (
    build_global_cayley,
    optimize_isospectral_block_cayley,
)
from chain_fixed_point import (
    CandidateState,
    FixedPointController,
    optimize_f32_norms_kl_distill,
    reallocate_mckp_round2,
    run_chain_quant_pass,
)
from ggml_codec import V4_PACKABLE_QTYPES
from hessian_ldlq import (
    _get_layer_rope_and_swa,
    _opt_post_norm_key,
    extract_forward_config,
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
from output_fisher import (
    LayeredWeightReader,
    collect_output_fisher,
    evaluate_validation_kld,
    run_streaming_final_hidden,
    transport_gamma_linear,
)
from spectral_bounds import (
    compute_calibrated_spectral_weights,
    compute_recursive_lipschitz_bound,
    spectral_norm_power_iter,
    write_spectral_certificate,
)
from verif_pipeline_v5 import _extract_layer_id, _search_layer_gauge_v5
from weight_store import GGUFWeightStore, open_weight_store
from why3_cert import verify_disk_quant_rust


DEFAULT_V6_QTYPES = list(V4_PACKABLE_QTYPES)


@torch.no_grad()
def _transport_gamma_rope_so2(
    gamma: torch.Tensor,
    phi: torch.Tensor,
    scale: torch.Tensor | None,
    n_heads: int,
    n_kv: int,
    hd: int,
    neox: bool,
    is_k: bool,
) -> torch.Tensor:
    """Analytically transport diagonal Output-Fisher through RoPE SO(2) pair rotation & optional scaling."""
    g = gamma.float().reshape(n_heads, hd).clone()
    half = hd // 2
    grp = n_heads // max(n_kv, 1)
    phi_h = phi.to(g.device).float().repeat_interleave(grp, dim=0) if not is_k else phi.to(g.device).float()
    c2 = torch.cos(phi_h) ** 2
    s2 = torch.sin(phi_h) ** 2
    if neox:
        g1, g2 = g[:, :half], g[:, half:]
        g1n = c2 * g1 + s2 * g2
        g2n = s2 * g1 + c2 * g2
        if scale is not None:
            sc = scale.to(g.device).float()
            sc_h = sc.repeat_interleave(grp, dim=0) if not is_k else sc
            # W_Q' = sc * R W_Q => gamma_Q' = gamma_Q / sc^2; W_K' = (1/sc) * R W_K => gamma_K' = sc^2 * gamma_K
            mult = (sc_h * sc_h) if is_k else (1.0 / (sc_h * sc_h).clamp(min=1e-12))
            g1n, g2n = g1n * mult, g2n * mult
        out = torch.cat([g1n, g2n], dim=-1)
    else:
        g1, g2 = g[:, 0::2], g[:, 1::2]
        g1n = c2 * g1 + s2 * g2
        g2n = s2 * g1 + c2 * g2
        if scale is not None:
            sc = scale.to(g.device).float()
            sc_h = sc.repeat_interleave(grp, dim=0) if not is_k else sc
            mult = (sc_h * sc_h) if is_k else (1.0 / (sc_h * sc_h).clamp(min=1e-12))
            g1n, g2n = g1n * mult, g2n * mult
        out = torch.stack([g1n, g2n], dim=-1).flatten(-2)
    return out.reshape(-1).clamp(min=1e-18)


def _write_state_to_gguf(
    store: GGUFWeightStore,
    out_p: Path,
    state: CandidateState,
    is_quant_input: bool,
) -> None:
    """Strictly sequential single-pass execution-order 256B-aligned GGUF write (0 NTFS CcZeroData spike!)."""
    specs = store.specs()
    writer = store.open_streaming_writer(
        out_p, optimize_layout=True, alignment=256, qtype_overrides=state.alloc,
    )
    copy_buf = bytearray(8 * 1024 * 1024)
    mv = memoryview(copy_buf)
    # Write EVERY tensor in strictly ascending disk-offset order, freeing packed RAM as each tensor lands!
    ordered = sorted(writer.t_dst_off.items(), key=lambda kv: kv[1][0])
    try:
        for name, (dst_off, nb, dst_qt) in ordered:
            if name in state.packed_overrides:
                raw_b, qt = state.packed_overrides.pop(name)
                if not (is_quant_input and specs[name].quant_scheme == qt):
                    writer.write_tensor(name, raw_b)
                    del raw_b
                    continue
                del raw_b
            if name in state.fp32_overrides:
                tens = state.fp32_overrides.pop(name)
                writer.write_tensor(name, tens)
                del tens
                continue
            # Untouched / COPY tensor: stream directly from source sequentially!
            _, _, src_qt, src_off, src_nb = store.index.tensors[name]
            assert src_qt == dst_qt and src_nb == nb, f"Untouched {name} qtype mismatch ({src_qt}->{dst_qt})"
            store._file.seek(src_off)
            if dst_off > writer._file_len and (dst_off - writer._file_len) <= 4096:
                writer.fio.seek(writer._file_len)
                writer.fio.write(b"\x00" * (dst_off - writer._file_len))
            else:
                writer.fio.seek(dst_off)
            rem = nb
            while rem > 0:
                cn = min(rem, len(copy_buf))
                nread = store._file.readinto(mv[:cn])
                assert nread == cn
                writer.fio.write(mv[:cn])
                rem -= cn
            if dst_off + nb > writer._file_len:
                writer._file_len = dst_off + nb
            writer.written.add(name)
    finally:
        writer.finalize()


@torch.no_grad()
def run_pipeline_v6(
    src_path: str | Path,
    out_path: str | Path,
    target_bpw: float = 4.90,
    calib_path: str | Path = "results/calib_train.txt",
    n_calib_seqs: int = 64,
    n_fisher_seqs: int = 24,
    n_val_seqs: int = 16,
    seq_len: int = 512,
    microbatch: int = 8,
    fisher_microbatch: int = 2,
    speed_mode: str = "v6_balanced",
    speed_beta: float | None = None,
    target_lat_us: float | None = None,
    lat_speedup_frac: float | None = None,
    max_spectral_bound: float | None = None,
    spectral_blend: float = 0.0,
    candidate_qtypes: list[str] | None = None,
    emb_min_bpw: float | None = None,
    alpha_qep: float = 0.5,
    damp_beta: float = 0.01,
    refine_iters: int = 3,
    cd_sweeps: int = 2,
    max_rounds: int = 3,
    fp_tol_rel: float = 0.001,
    top_k_requant: int = 18,
    enable_dynamic_realloc: bool = True,
    enable_norm_kl_align: bool = True,
    norm_kl_steps: int = 8,
    norm_kl_lr: float = 0.00025,
    norm_kl_l2: float = 0.04,
    norm_kl_max_rel: float = 0.08,
    align_norms_ridge: bool = False,
    use_gauge: bool | None = None,
    allow_perm: bool = True,
    use_vo_cayley: bool = True,
    cayley_steps: int = 30,
    use_rope_so2: bool = True,
    global_rot_mode: str = "off",
    block_cayley_keep_id: int = 256,
    block_cayley_size: int = 32,
    q8k_tau: float = 1.0,
    hw_profile_path: str | Path = "results/hw_profile_rtx5070ti.json",
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """
    VerifOpt V6 Whole-Model Chain-Propagated Fixed-Point Pipeline!
    Works transparently on BOTH BF16/F16 AND already-quantized GGUF inputs!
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
    cands = [q for q in (candidate_qtypes or DEFAULT_V6_QTYPES) if q in V4_PACKABLE_QTYPES]
    beta = SPEED_PRESETS.get(speed_mode, 0.75) if speed_beta is None else speed_beta
    if emb_min_bpw is None:
        emb_min_bpw = 4.5 if target_bpw < 4.6 else 5.5

    hw = load_or_calibrate(hw_profile_path)
    hw_qtypes = hw["qtypes"]

    # First-principles hardware-latency dominance filter (ZERO hardcoded model names!):
    # When 4-bit formats satisfy target_bpw (>= 4.28 bpw), prune any sub-4-bit format whose
    # empirical decode latency per param (us/M) is SLOWER than 4-bit formats (e.g. iq3_s on Blackwell!).
    if candidate_qtypes is None and target_bpw >= 4.28 and beta > 0.0:
        from ggml_codec import GGML_SPECS as _GS
        def _us_per_m(qn: str) -> float:
            sp_q = _GS[qn]
            mb_m = (1_000_000.0 / sp_q.block_size) * sp_q.type_size / 1e6
            return mb_m * float(hw_qtypes.get(qn, {}).get("tg_us_per_mb", 2.5))
        lat_4bit = [ _us_per_m(q) for q in cands if 4.0 <= _GS[q].bpw <= 4.6 ]
        if lat_4bit:
            max_fast_4bit_us = max(lat_4bit)
            cands = [q for q in cands if not (_GS[q].bpw < 4.0 and _us_per_m(q) > max_fast_4bit_us)]

    t_tok = time.perf_counter()
    toks = tokenize_file_llama(src_p, calib_path, add_bos=True)

    with open_weight_store(src_p) as store:
        assert isinstance(store, GGUFWeightStore), "V6 direct GPU packer targets GGUF output!"
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        fwd_cfg = extract_forward_config(meta, topo, specs)
        bos_id = fwd_cfg["bos_id"] if fwd_cfg.get("add_bos", False) else None

        # Disjoint train / validation split (ZERO overlap -> honest fixed-point acceptance gate!)
        all_chunks = make_calib_chunks(toks, n_seqs=n_calib_seqs + n_val_seqs, seq_len=seq_len, bos_id=bos_id)
        assert all_chunks.shape[0] >= n_calib_seqs + 4, f"Not enough tokens for disjoint train({n_calib_seqs})+val({n_val_seqs})"
        train_chunks = all_chunks[:n_calib_seqs]
        val_chunks = all_chunks[n_calib_seqs : n_calib_seqs + n_val_seqs]
        # Strided domain-diverse Fisher / norm-distillation subset spanning all train_chunks
        n_f = min(n_fisher_seqs, train_chunks.shape[0])
        f_idx = torch.linspace(0, train_chunks.shape[0] - 1, n_f).round().long()
        fisher_chunks = train_chunks[f_idx]
        n_c, T = train_chunks.shape
        tok_s = time.perf_counter() - t_tok

        is_quant_input = any(sp.quant_scheme is not None for sp in specs.values())
        do_gauge = (not is_quant_input) if use_gauge is None else (use_gauge and not is_quant_input)

        Q_global: torch.Tensor | None = None
        gamma_out_new: torch.Tensor | None = None
        global_rot_cert: dict[str, Any] = {"mode": "off"}
        eff_grot = global_rot_mode if (do_gauge and graph.global_ortho_safe) else "off"

        print(
            f"[VerifPipeline V6] src={src_p.name} ({'QUANT-IN' if is_quant_input else 'FLOAT-IN'}) | "
            f"arch={topo.arch} ({topo.n_layers}L, {topo.residual_topology}, tied={topo.tied_embeddings}) | "
            f"train={n_c}x{T} fisher={fisher_chunks.shape[0]}x{T} val={val_chunks.shape[0]}x{T} ({tok_s:.1f}s) | "
            f"bpw={target_bpw:.2f} beta={beta} cd={cd_sweeps} rounds={max_rounds} grot={eff_grot}",
            flush=True,
        )

        sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
        at_by_l = {u.layer_id: u for u in graph.attn_units}
        sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
        rope_freqs = store.read_tensor_fp32("rope_freqs.weight", device=device) if fwd_cfg["has_rope_freqs"] else None
        rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}
        ref_reader = LayeredWeightReader(store, specs)
        ref_out_nw_cpu = store.read_tensor_fp32(topo.output_norm_key, device="cpu") if topo.output_norm_key else None

        # =====================================================================
        # STEP 0: Reference Hidden States (Val & Fisher) + Round-1 Output-Fisher
        # =====================================================================
        t_f1 = time.perf_counter()
        ref_val_h_cpu = run_streaming_final_hidden(ref_reader, graph, fwd_cfg, val_chunks, microbatch=microbatch, device=device)
        ref_fisher_h_cpu = run_streaming_final_hidden(ref_reader, graph, fwd_cfg, fisher_chunks, microbatch=microbatch, device=device)
        fisher_r1 = collect_output_fisher(
            ref_reader, graph, fwd_cfg, fisher_chunks,
            microbatch=fisher_microbatch, seed=2026, device=device,
        )
        gamma_r1_raw: dict[str, torch.Tensor] = fisher_r1["gamma"]
        embd_uniq_ids = fisher_r1["embd_uniq_ids"]
        embd_uniq_grad_sq = fisher_r1["embd_uniq_grad_sq"]
        fisher1_s = time.perf_counter() - t_f1
        print(
            f"[V6 Output-Fisher R1] {fisher1_s:.2f}s | {len(gamma_r1_raw)} tensors | "
            f"tokens={fisher_r1['n_tokens']} | lm_sum={float(fisher_r1['lm_gamma'].sum()):.4f}",
            flush=True,
        )

        # Optional Global Pre-Norm Cayley / Isospectral Block-Cayley construction
        if eff_grot == "block_cayley" and topo.tied_embeddings and topo.output_norm_key:
            g_out = store.read_tensor_fp32(topo.output_norm_key, device=device)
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
                f"  [V6 Block-Cayley] D={bcert['D']} keep_id={bcert['keep_id']} b={bcert['block_size']} | "
                f"comm_l2={bcert['commutator_l2_err']:.5f} ortho={bcert['ortho_inf_err']:.2e} gain={bcert['gain_vs_id_pct']:+.2f}%",
                flush=True,
            )
        elif eff_grot == "full_cayley" and not topo.tied_embeddings:
            w_emb_dim = specs[topo.embd_key].shape[-1]
            Q_global = build_global_cayley(w_emb_dim, M=None, use_hadamard_init=True, device=device)
            global_rot_cert = {"mode": "full_cayley", "D": w_emb_dim, "ortho_inf_err": 0.0}

        # =====================================================================
        # PASS 1: Streaming Calibration + V5/V6 Gauge + Pure Output-Fisher MCKP
        # =====================================================================
        t_p1 = time.perf_counter()
        w_emb0 = store.read_tensor_fp32(topo.embd_key, device=device)
        if Q_global is not None:
            w_emb0 = w_emb0 @ Q_global.T
        X = w_emb0[train_chunks.to(device)].to(torch.bfloat16)
        del w_emb0

        gauge_manifests: dict[int, dict[str, Any]] = {}
        gamma_r1_gauge: dict[str, torch.Tensor] = {}
        raw_items: list[dict[str, Any]] = []
        scored_names: set[str] = set()
        tensor_radii: dict[str, tuple[float, float]] = {}

        vo_cayley_logs: list[dict[str, Any]] = []
        rope_so2_logs: list[dict[str, Any]] = []
        struct_audit = {
            "total_ffn_neurons": 0, "exact_zero_ffn_neurons": 0,
            "collinear_duplicate_ffn_pairs": 0, "float_subnormal_elems": 0,
        }
        layer_branch_gains: list[float] = []
        layer_spectral_scales: list[float] = []

        embd_uniq_gsq_gauge = embd_uniq_grad_sq
        if Q_global is not None:
            # Column transform W_emb' = W_emb @ Q_global.T => input grad rotates g0' = Q_global g0 => g0'^2 ~ g0^2 @ (Q^T)^2
            Q2 = (Q_global.float() * Q_global.float()).cpu()
            embd_uniq_gsq_gauge = embd_uniq_grad_sq.float() @ Q2.T

        def score_tensor_fisher(
            name: str, w_fp32: torch.Tensor, imp_vec: torch.Tensor,
            x_rms: float, x_max: float, gamma_vec: torch.Tensor | None,
        ) -> None:
            sp = specs[name]
            is_io_emb = (name == topo.embd_key)
            # Both tied token_embd (via chunked Schur-LDLQ+CD on H_final) and internal linear projections
            # achieve ~50–64% H-loss contraction over RTN; untied non-LM embeddings use RTN (1.0).
            r1_prior = 0.45 if (not is_io_emb or topo.tied_embeddings) else 1.0
            it = build_tensor_options(
                name, w_fp32, imp_vec, topo, hw_qtypes, cands,
                emb_min_bpw=emb_min_bpw, orig_qtype=sp.quant_scheme,
                spectral_amp=1.0, x_rms_l2=x_rms, x_max_l2=x_max,
                compute_spectral=(spectral_blend > 0.0 or max_spectral_bound is not None),
                fisher_gamma=gamma_vec,
                embd_uniq_ids=embd_uniq_ids if is_io_emb else None,
                embd_uniq_grad_sq=embd_uniq_gsq_gauge if is_io_emb else None,
                ldlq_gain_scale=r1_prior,
            )
            it["r1_ldlq_prior"] = r1_prior
            raw_items.append(it)
            scored_names.add(name)
            tensor_radii[name] = (x_rms, x_max)
            if gamma_vec is not None:
                gamma_r1_gauge[name] = gamma_vec.detach().cpu()

        n_tok_tot = float(n_c * T)
        for lid in range(topo.n_layers):
            sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
            l_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            l_radii: dict[str, tuple[float, float]] = {}
            H_o_blocks: torch.Tensor | None = None
            op_branch_sq, op_next_sq, op_spec_scale = 0.0, 1e-12, 1.0
            ffn_branch_sq, ffn_next_sq, ffn_spec_scale = 0.0, 1e-12, 1.0

            # 1a. ShortConv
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
                    gi = gamma_r1_raw.get(sc_u.in_proj_key)
                    go = gamma_r1_raw.get(sc_u.out_proj_key)
                    if go is not None and Q_global is not None:
                        go = transport_gamma_linear(go, ortho=Q_global)
                    score_tensor_fisher(sc_u.in_proj_key, wi, imp_i, rms_l2_i, max_l2_i, gi)
                    score_tensor_fisher(sc_u.out_proj_key, wo, imp_o, rms_l2_o, max_l2_o, go)
                del nw, wi, wc, wo, bi, bc, bo, pn_w

            # 1b. Attention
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
                        score_tensor_fisher(at_u.fused_qkv_key, qkv, imp_i, rms_l2_i, max_l2_i, gamma_r1_raw.get(at_u.fused_qkv_key))
                    else:
                        score_tensor_fisher(at_u.q_key, wq, imp_i, rms_l2_i, max_l2_i, gamma_r1_raw.get(at_u.q_key))
                        score_tensor_fisher(at_u.k_key, wk, imp_i, rms_l2_i, max_l2_i, gamma_r1_raw.get(at_u.k_key))
                        score_tensor_fisher(at_u.v_key, wv, imp_i, rms_l2_i, max_l2_i, gamma_r1_raw.get(at_u.v_key))
                    if at_u.gate_key and wg is not None:
                        score_tensor_fisher(at_u.gate_key, wg, imp_i, rms_l2_i, max_l2_i, gamma_r1_raw.get(at_u.gate_key))
                    go = gamma_r1_raw.get(at_u.o_key)
                    if go is not None and Q_global is not None:
                        go = transport_gamma_linear(go, ortho=Q_global)
                    score_tensor_fisher(at_u.o_key, wo, imp_o, rms_l2_o, max_l2_o, go)
                del nw, wq, wk, wv, wo, qn, kn, wg, bq, bk, bv, bo, pn_w

            # 1c. SwiGLU FFN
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
                        score_tensor_fisher(sw_u.fused_gate_up_key, gu, imp_f, rms_l2_f, max_l2_f, gamma_r1_raw.get(sw_u.fused_gate_up_key))
                    else:
                        score_tensor_fisher(sw_u.gate_key, wg_f, imp_f, rms_l2_f, max_l2_f, gamma_r1_raw.get(sw_u.gate_key))
                        score_tensor_fisher(sw_u.up_key, wu_f, imp_f, rms_l2_f, max_l2_f, gamma_r1_raw.get(sw_u.up_key))
                    gd = gamma_r1_raw.get(sw_u.down_key)
                    if gd is not None and Q_global is not None:
                        gd = transport_gamma_linear(gd, ortho=Q_global)
                    score_tensor_fisher(sw_u.down_key, wd_f, imp_d, rms_l2_d, max_l2_d, gd)
                del nw, wg_f, wu_f, wd_f, bg, bu, bd, pn_w

            layer_branch_gains.append(
                math.sqrt(op_branch_sq / max(op_next_sq, 1e-12))
                + math.sqrt(ffn_branch_sq / max(ffn_next_sq, 1e-12))
            )
            layer_spectral_scales.append(0.5 * (op_spec_scale + ffn_spec_scale))

            # 1d. Gauge Search + Analytic Output-Fisher Transport into Post-Gauge Frame!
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

                # Map tensor name -> exact post-gauge radii & transported Output-Fisher gamma!
                role_map: dict[str, tuple[float, float]] = {}
                gamma_map: dict[str, torch.Tensor | None] = {}
                if sc_u is not None:
                    role_map[sc_u.in_proj_key] = l_radii["op_in"]
                    role_map[sc_u.out_proj_key] = l_radii["op_out"]
                    gi = gamma_r1_raw.get(sc_u.in_proj_key)
                    if gi is not None and gm["sc"]["perm_o"] is not None:
                        po = gm["sc"]["perm_o"]
                        D_sc = po.numel()
                        gi = transport_gamma_linear(gi, perm=torch.cat([po, po + D_sc, po + 2 * D_sc]))
                    go = gamma_r1_raw.get(sc_u.out_proj_key)
                    if go is not None and Q_global is not None:
                        go = transport_gamma_linear(go, ortho=Q_global)
                    gamma_map[sc_u.in_proj_key] = gi
                    gamma_map[sc_u.out_proj_key] = go
                if at_u is not None:
                    for k_in in (at_u.fused_qkv_key, at_u.q_key, at_u.k_key, at_u.v_key, at_u.gate_key):
                        if k_in:
                            role_map[k_in] = l_radii["op_in"]
                    role_map[at_u.o_key] = l_radii["op_out"]
                    rphi, rsc = gm["attn"]["rope_phi"], gm["attn"]["rope_scale"]
                    Q_vo = gm["attn"]["Q_vo"]
                    if at_u.fused_qkv_key:
                        gqkv = gamma_r1_raw.get(at_u.fused_qkv_key)
                        if gqkv is not None:
                            qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
                            gq, gk, gv = gqkv[:qd], gqkv[qd : qd + kvd], gqkv[qd + kvd :]
                            if rphi is not None:
                                gq = _transport_gamma_rope_so2(gq, rphi, rsc, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim, fwd_cfg["rope_neox"], False)
                                gk = _transport_gamma_rope_so2(gk, rphi, rsc, at_u.n_kv_heads, at_u.n_kv_heads, at_u.head_dim, fwd_cfg["rope_neox"], True)
                            if Q_vo is not None:
                                gv = transport_gamma_linear(gv, ortho=Q_vo)
                            gqkv = torch.cat([gq, gk, gv], dim=0)
                        gamma_map[at_u.fused_qkv_key] = gqkv
                    else:
                        gq = gamma_r1_raw.get(at_u.q_key)
                        gk = gamma_r1_raw.get(at_u.k_key)
                        gv = gamma_r1_raw.get(at_u.v_key)
                        if rphi is not None:
                            if gq is not None:
                                gq = _transport_gamma_rope_so2(gq, rphi, rsc, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim, fwd_cfg["rope_neox"], False)
                            if gk is not None:
                                gk = _transport_gamma_rope_so2(gk, rphi, rsc, at_u.n_kv_heads, at_u.n_kv_heads, at_u.head_dim, fwd_cfg["rope_neox"], True)
                        if Q_vo is not None and gv is not None:
                            gv = transport_gamma_linear(gv, ortho=Q_vo)
                        gamma_map[at_u.q_key], gamma_map[at_u.k_key], gamma_map[at_u.v_key] = gq, gk, gv
                    if at_u.gate_key:
                        gamma_map[at_u.gate_key] = gamma_r1_raw.get(at_u.gate_key)
                    go = gamma_r1_raw.get(at_u.o_key)
                    if go is not None and Q_global is not None:
                        go = transport_gamma_linear(go, ortho=Q_global)
                    gamma_map[at_u.o_key] = go
                if sw_u is not None:
                    for k_in in (sw_u.fused_gate_up_key, sw_u.gate_key, sw_u.up_key):
                        if k_in:
                            role_map[k_in] = l_radii["ffn_in"]
                    role_map[sw_u.down_key] = l_radii["ffn_down"]
                    pd, sd = gm["ffn"]["perm_d"], gm["ffn"]["s_d"]
                    if sw_u.fused_gate_up_key:
                        ggu = gamma_r1_raw.get(sw_u.fused_gate_up_key)
                        if ggu is not None:
                            hs = ggu.numel() // 2
                            gg = transport_gamma_linear(ggu[:hs], perm=pd)
                            gu = transport_gamma_linear(ggu[hs:], scale_div=sd, perm=pd)
                            ggu = torch.cat([gg, gu], dim=0)
                        gamma_map[sw_u.fused_gate_up_key] = ggu
                    else:
                        gg = gamma_r1_raw.get(sw_u.gate_key)
                        gu = gamma_r1_raw.get(sw_u.up_key)
                        if gg is not None:
                            gg = transport_gamma_linear(gg, perm=pd)
                        if gu is not None:
                            gu = transport_gamma_linear(gu, scale_div=sd, perm=pd)
                        gamma_map[sw_u.gate_key] = gg
                        gamma_map[sw_u.up_key] = gu
                    gd = gamma_r1_raw.get(sw_u.down_key)
                    if gd is not None and Q_global is not None:
                        gd = transport_gamma_linear(gd, ortho=Q_global)
                    gamma_map[sw_u.down_key] = gd

                for tname, (wt, impt) in ready.items():
                    xr, xm = role_map.get(tname, (1.0, 1.0))
                    xr_post = math.sqrt(float(impt.sum().item()))
                    ratio_s = xr_post / max(xr, 1e-12)
                    score_tensor_fisher(tname, wt, impt, xr_post, xm * ratio_s, gamma_map.get(tname))
                del ready, H_o_blocks

        # Exact final-norm Hessian diagonal & Fisher MCKP scoring for tied token_embd / output.weight
        out_nw = (
            gamma_out_new.to(device)
            if (Q_global is not None and gamma_out_new is not None)
            else (store.read_tensor_fp32(topo.output_norm_key, device=device) if topo.output_norm_key else None)
        )
        D_fin = X.shape[-1]
        s2_fin = torch.zeros(D_fin, device=device, dtype=torch.float64)
        H_final_ref = torch.zeros((D_fin, D_fin), device=device, dtype=torch.float32)
        max_l2_fin = 0.0
        for b0 in range(0, n_c, microbatch):
            b1 = min(b0 + microbatch, n_c)
            hf = rmsnorm_exact(X[b0:b1].float(), out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else X[b0:b1].float()
            hf2 = hf.reshape(-1, D_fin)
            s2_fin += (hf2 * hf2).sum(dim=0, dtype=torch.float64)
            H_final_ref.addmm_(hf2.T, hf2)
            max_l2_fin = max(max_l2_fin, float(hf2.norm(dim=-1).amax().item()))
        H_final_ref /= n_tok_tot
        imp_final = (s2_fin / n_tok_tot).float().clamp(min=1e-12)
        rms_l2_fin = math.sqrt(float((s2_fin / n_tok_tot).sum().item()))
        del X, out_nw
        if device == "cuda":
            torch.cuda.empty_cache()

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
            score_tensor_fisher(
                name, w_rem, imp_r, rms_l2_fin if is_io else 1.0, max_l2_fin if is_io else 1.0,
                gamma_r1_raw.get(name),
            )
            del w_rem

        lambda_by_l = compute_calibrated_spectral_weights(layer_branch_gains, layer_spectral_scales)
        for it in raw_items:
            lid_t = _extract_layer_id(it["name"])
            lam_l = lambda_by_l[lid_t] if (0 <= lid_t < len(lambda_by_l)) else 1.0
            it["spectral_amp"] = lam_l
            for o in it["options"]:
                o["spec_err_rms"] = float(o.get("spec_err_rms", 0.0)) * lam_l
                o["spec_rel_sq"] = float(o.get("spec_rel_sq", 0.0)) * lam_l

        pass1_s = time.perf_counter() - t_p1

        # Solve Pure Output-Fisher 2D Pure Heap-MCKP (ZERO hardcoded sensitivity priors!)
        t_mckp = time.perf_counter()
        scored_r1 = score_raw_items(raw_items, spectral_blend=spectral_blend, use_fisher=True)
        disabled = [q for q in DEFAULT_V6_QTYPES if q not in cands]
        alloc_r1, mckp_r1 = solve_mckp_2d(
            scored_r1, target_bpw=target_bpw, speed_beta=beta, target_lat_us=target_lat_us,
            disabled_qtypes=disabled, max_spectral_bound=max_spectral_bound,
            lat_speedup_frac=lat_speedup_frac,
        )
        mckp_r1["solve_ms"] = round((time.perf_counter() - t_mckp) * 1000.0, 2)
        mckp_r1["use_fisher"] = True
        n_copy_r1 = sum(1 for k, q in alloc_r1.items() if specs[k].quant_scheme == q)
        print(
            f"[V6 Pass1 + Fisher-MCKP] {pass1_s:.1f}s | target={target_bpw:.2f} -> {mckp_r1['achieved_bpw']:.3f} bpw "
            f"({mckp_r1['est_weight_mib']:.1f} MiB, lat={mckp_r1['est_composite_lat_us']:.0f} us) | "
            f"COPY={n_copy_r1}/{len(alloc_r1)} | dist={mckp_r1['distribution']}",
            flush=True,
        )

        # =====================================================================
        # ROUND 1: Full Forward Chain QEP + LDLQ + V6 Full-H Discrete Super-Block CD
        # =====================================================================
        fp = FixedPointController(tol_rel=fp_tol_rel)
        t_r1 = time.perf_counter()
        state_r1 = run_chain_quant_pass(
            store, specs, graph, fwd_cfg, train_chunks, alloc_r1, gauge_manifests,
            gamma_r1_gauge, imp_final, tensor_radii, lambda_by_l, H_final_ref=H_final_ref,
            is_quant_input=is_quant_input, Q_global=Q_global, gamma_out_new=gamma_out_new,
            alpha_qep=alpha_qep, damp_beta=damp_beta, refine_iters=refine_iters, cd_sweeps=cd_sweeps,
            microbatch=microbatch, align_norms_ridge=align_norms_ridge, device=device,
        )
        state_r1.val_metrics = evaluate_validation_kld(
            state_r1.make_reader(store, specs), graph, fwd_cfg, val_chunks,
            ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device,
        )
        r1_s = time.perf_counter() - t_r1
        fp.try_commit(1, "round1_fisher_ldlq_cd", state_r1, extra={"elapsed_s": round(r1_s, 2), "dist": mckp_r1["distribution"]})
        print(
            f"[V6 Round 1] {r1_s:.1f}s | Held-Out Val KLD={state_r1.val_metrics['mean_kld']:.5f} "
            f"(99%={state_r1.val_metrics['p99_kld']:.4f}, Top1={state_r1.val_metrics['top1_pct']:.2f}%) | "
            f"LDLQ+CD={state_r1.n_ldlq} COPY={state_r1.n_copy_written}",
            flush=True,
        )
        del state_r1
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        active_mckp_sum = mckp_r1
        cur_gamma = gamma_r1_gauge
        norm_align_logs: list[dict[str, Any]] = []
        round_realloc_logs: list[dict[str, Any]] = []

        # =====================================================================
        # ROUNDS t = 2 .. max_rounds: True Alternating Fixed-Point Loop!
        #   Step A: Multiplicative F32 `norm_w` & `output_norm` KL-Distillation (val_kld-gated)
        #   Step B: Backward Post-Norm Output-Fisher Gamma^(t) + Gentle Round-2 Bit Reallocation
        #           + Top-K Chain Re-Quantization (val_kld-gated)
        # =====================================================================
        prev_rq_accepted = True
        for r_idx in range(2, max_rounds + 1):
            t_rd = time.perf_counter()
            best_before_round = fp.best_val_kld
            acc_nm = False
            nm_hit_plateau = False
            nm_rel_imp = 0.0

            # Step A: Coupled Continuous F32 `norm_w` & `output_norm` Chain Alignment (first!)
            # Aligning F32 norms shifts X_hat closer to X_ref across all layers BEFORE chain re-quantization.
            if enable_norm_kl_align and (r_idx == 2 or prev_rq_accepted):
                steps_here = norm_kl_steps if r_idx == 2 else max(4, norm_kl_steps // 2)
                lr_here = norm_kl_lr if r_idx == 2 else (norm_kl_lr * 0.5)
                pre_nm_kld = fp.best_val_kld
                cand_nm, nm_info = optimize_f32_norms_kl_distill(
                    store, specs, graph, fwd_cfg, fp.best_state,
                    fisher_chunks, val_chunks, ref_fisher_h_cpu, ref_val_h_cpu,
                    ref_out_nw_cpu, ref_reader,
                    n_steps=steps_here, lr=lr_here, l2_reg=norm_kl_l2,
                    max_rel_shift=norm_kl_max_rel, microbatch=fisher_microbatch, device=device,
                )
                acc_nm, _ = fp.try_commit(
                    r_idx, f"round{r_idx}_f32_norm_align", cand_nm,
                    extra={"elapsed_s": nm_info["elapsed_s"], "steps": nm_info["steps_run"]},
                )
                if acc_nm:
                    nm_rel_imp = (pre_nm_kld - fp.best_val_kld) / max(pre_nm_kld, 1e-12)
                nm_info["round"] = r_idx
                nm_info["accepted"] = acc_nm
                nm_hit_plateau = (nm_info["steps_run"] < steps_here)
                norm_align_logs.append(nm_info)
                print(
                    f"  [V6 Round {r_idx} Step A F32-Norm-Align] {nm_info['elapsed_s']:.1f}s ({nm_info['steps_run']} steps) | "
                    f"Val KLD={cand_nm.val_metrics['mean_kld']:.5f} (99%={cand_nm.val_metrics['p99_kld']:.4f}, "
                    f"Top1={cand_nm.val_metrics['top1_pct']:.2f}%) | {'ACCEPTED' if acc_nm else 'REVERTED'}",
                    flush=True,
                )
                del cand_nm
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

            # Step B: Backward Chain Sensitivity + Dynamic Bit Reallocation + Top-K Chain Re-Quantization
            incumbent = fp.best_state
            assert incumbent is not None
            acc_rq = False
            run_step_b = (r_idx == 2) or (nm_rel_imp > 0.002)
            if run_step_b:
                t_fb = time.perf_counter()
                f_rt = collect_output_fisher(
                    incumbent.make_reader(store, specs), graph, fwd_cfg, fisher_chunks,
                    microbatch=fisher_microbatch, seed=2026 + r_idx * 17,
                    ref_h_final_cpu=ref_fisher_h_cpu, ref_out_nw_cpu=ref_out_nw_cpu,
                    ref_reader=ref_reader, realized_kl_weight=0.5, device=device,
                )
                gamma_rt: dict[str, torch.Tensor] = f_rt["gamma"]
                fb_s = time.perf_counter() - t_fb
                print(
                    f"  [V6 Round {r_idx} Step B1 Backward-Fisher] {fb_s:.1f}s | train_kld={f_rt['train_kld']:.5f}",
                    flush=True,
                )

                alloc_cand = dict(incumbent.alloc)
                mckp_cand = active_mckp_sum
                changed_keys: set[str] = set()
                if r_idx == 2 and enable_dynamic_realloc:
                    alloc_r2, mckp_r2 = reallocate_mckp_round2(
                        raw_items, gamma_r1_gauge, gamma_rt, incumbent.ldlq_gain_ratio_by_tensor,
                        target_bpw=target_bpw, speed_beta=beta, target_lat_us=target_lat_us,
                        disabled_qtypes=disabled, max_spectral_bound=max_spectral_bound,
                        lat_speedup_frac=lat_speedup_frac, spectral_blend=spectral_blend,
                    )
                    changed_keys = {k for k in alloc_r2 if alloc_r2[k] != incumbent.alloc.get(k)}
                    round_realloc_logs.append({
                        "round": r_idx, "n_changed": len(changed_keys),
                        "changed_sample": sorted(list(changed_keys))[:12],
                        "new_dist": mckp_r2["distribution"],
                        "achieved_bpw": mckp_r2["achieved_bpw"],
                        "est_lat_us": mckp_r2["est_composite_lat_us"],
                    })
                    if changed_keys:
                        alloc_cand = alloc_r2
                        mckp_cand = mckp_r2
                        print(
                            f"  [V6 Round {r_idx} Step B2 Realloc] {len(changed_keys)} tensors -> dist={mckp_r2['distribution']}",
                            flush=True,
                        )

                ranked_kld = sorted(
                    ((k, v) for k, v in incumbent.realized_kld_by_tensor.items() if v > 0.0 and k != topo.embd_key),
                    key=lambda x: -x[1],
                )
                top_k_set = {k for k, _ in ranked_kld[:top_k_requant]}
                requant_set = changed_keys | top_k_set

                if requant_set:
                    t_rq = time.perf_counter()
                    cand_rq = run_chain_quant_pass(
                        store, specs, graph, fwd_cfg, train_chunks, alloc_cand, gauge_manifests,
                        gamma_rt, imp_final, tensor_radii, lambda_by_l, H_final_ref=H_final_ref,
                        is_quant_input=is_quant_input, Q_global=Q_global, gamma_out_new=gamma_out_new,
                        alpha_qep=alpha_qep, damp_beta=damp_beta, refine_iters=refine_iters, cd_sweeps=cd_sweeps,
                        microbatch=microbatch, prev_state=incumbent, target_tensors=requant_set,
                        align_norms_ridge=align_norms_ridge, device=device,
                    )
                    cand_rq.val_metrics = evaluate_validation_kld(
                        cand_rq.make_reader(store, specs), graph, fwd_cfg, val_chunks,
                        ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device,
                    )
                    rq_s = time.perf_counter() - t_rq
                    acc_rq, _ = fp.try_commit(
                        r_idx, f"round{r_idx}_chain_requant", cand_rq,
                        extra={"elapsed_s": round(rq_s, 2), "n_requant": len(requant_set), "n_realloc": len(changed_keys)},
                    )
                    if acc_rq:
                        active_mckp_sum = mckp_cand
                        cur_gamma = gamma_rt
                    print(
                        f"  [V6 Round {r_idx} Step B3 Chain-Requant] {rq_s:.1f}s ({len(requant_set)} tensors) | "
                        f"Val KLD={cand_rq.val_metrics['mean_kld']:.5f} (Top1={cand_rq.val_metrics['top1_pct']:.2f}%) | "
                        f"{'ACCEPTED' if acc_rq else 'REVERTED'}",
                        flush=True,
                    )
                    del cand_rq
                del f_rt, gamma_rt
            del incumbent
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            prev_rq_accepted = acc_rq

            # Fixed-point convergence check across full round
            round_imp = (best_before_round - fp.best_val_kld) / max(best_before_round, 1e-12)
            print(
                f"[V6 Round {r_idx} Summary] {time.perf_counter()-t_rd:.1f}s | "
                f"Best Val KLD: {best_before_round:.5f} -> {fp.best_val_kld:.5f} ({-round_imp*100:+.2f}%)",
                flush=True,
            )
            if round_imp < fp_tol_rel or (not acc_rq and nm_hit_plateau):
                print(
                    f"[V6 Fixed-Point Converged] Round {r_idx} gain {round_imp*100:.3f}% (rq_acc={acc_rq}, nm_plateau={nm_hit_plateau}) -> stopping!",
                    flush=True,
                )
                break

        # =====================================================================
        # FINAL: Release scratch RAM before single-pass GGUF write + Rust Audit
        # =====================================================================
        final_state = fp.best_state
        assert final_state is not None
        del ref_val_h_cpu, ref_fisher_h_cpu, gamma_r1_raw, gamma_r1_gauge, cur_gamma, raw_items, H_final_ref
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        t_wr = time.perf_counter()
        write_tensor_type_file(final_state.alloc, spec_p)
        _write_state_to_gguf(store, out_p, final_state, is_quant_input=is_quant_input)
        write_s = time.perf_counter() - t_wr

    analytic_chain = compute_recursive_lipschitz_bound(
        [r["L_layer"] for r in final_state.layer_lipschitz_records],
        [r["eps_worst"] for r in final_state.layer_lipschitz_records],
        e0=final_state.e0_max,
    )
    emp_chain = compute_recursive_lipschitz_bound(
        [max(r["rho_emp"], 1e-6) for r in final_state.layer_lipschitz_records],
        [r["eps_direct_rms"] for r in final_state.layer_lipschitz_records],
        e0=final_state.e0_rms,
    )
    spectral_cert = {
        "version": "VerifOpt V6 Spectral-Lipschitz & Fixed-Point Certificate",
        "model": str(out_p),
        "arch": topo.arch,
        "n_layers": topo.n_layers,
        "e0_embd_rms": round(final_state.e0_rms, 6),
        "e0_embd_max": round(final_state.e0_max, 6),
        "measured_final_dh_rms": round(final_state.final_dh_rms, 4),
        "measured_final_dh_max": round(final_state.final_dh_max, 4),
        "measured_final_rel_dh_pct": round(100.0 * final_state.final_dh_rms / max(final_state.final_h_rms, 1e-12), 3),
        "analytic_worst_case_chain": analytic_chain,
        "empirical_contraction_chain": emp_chain,
        "mean_rho_emp": round(sum(r["rho_emp"] for r in final_state.layer_lipschitz_records) / max(len(final_state.layer_lipschitz_records), 1), 4),
        "fixed_point_trajectory": fp.history,
        "layers": final_state.layer_lipschitz_records,
        "tensors": final_state.tensor_spec_certs,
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
        sum(s["gain_pct"] for s in final_state.ldlq_stats if s["method"].startswith("ldlq"))
        / max(sum(1 for s in final_state.ldlq_stats if s["method"].startswith("ldlq")), 1)
        if final_state.ldlq_stats else 0.0
    )

    tot_heads = sum(c["nkv"] for c in vo_cayley_logs)
    tot_cayley = sum(c["n_cayley"] for c in vo_cayley_logs)
    sum_vo_id = sum(c["loss_id"] for c in vo_cayley_logs)
    sum_vo_had = sum(c["loss_had"] for c in vo_cayley_logs)
    sum_vo_fin = sum(c["loss_final"] for c in vo_cayley_logs)
    cayley_summary = {
        "n_attn_layers": len(vo_cayley_logs),
        "total_kv_heads": tot_heads,
        "n_cayley_wins": tot_cayley,
        "max_ortho_inf_err": max((c["max_ortho_err"] for c in vo_cayley_logs), default=0.0),
        "gain_vs_id_pct": round((sum_vo_fin - sum_vo_id) / (sum_vo_id + 1e-30) * 100.0, 2) if sum_vo_id > 0 else 0.0,
        "gain_vs_had_pct": round((sum_vo_fin - sum_vo_had) / (sum_vo_had + 1e-30) * 100.0, 2) if sum_vo_had > 0 else 0.0,
    }

    summary = {
        "version": "VerifOpt V6",
        "src": str(src_p),
        "out": str(out_p),
        "spectral_cert_path": str(cert_p),
        "is_quant_input": is_quant_input,
        "arch": topo.arch,
        "n_layers": topo.n_layers,
        "target_bpw": target_bpw,
        "achieved_bpw": active_mckp_sum["achieved_bpw"],
        "output_mib": round(out_mib, 2),
        "speed_mode": speed_mode,
        "speed_beta": beta,
        "spectral_blend": spectral_blend,
        "refine_iters": refine_iters,
        "cd_sweeps": cd_sweeps,
        "max_rounds": max_rounds,
        "calib_train_tokens": int(n_c * T),
        "calib_fisher_tokens": int(fisher_chunks.shape[0] * T),
        "calib_val_tokens": int(val_chunks.shape[0] * T),
        "use_gauge": do_gauge,
        "global_rot": global_rot_cert,
        "vo_cayley": cayley_summary,
        "structural_audit": struct_audit,
        "layout_audit": layout_audit,
        "fixed_point_trajectory": fp.history,
        "final_val_metrics": final_state.val_metrics,
        "norm_align_logs": norm_align_logs,
        "realloc_logs": round_realloc_logs,
        "spectral_bounds_summary": {
            "log10_worst_case_bound": analytic_chain["log10_worst_case_bound"],
            "mean_layer_L": analytic_chain["mean_layer_L"],
            "mean_rho_emp": spectral_cert["mean_rho_emp"],
            "measured_final_dh_rms": spectral_cert["measured_final_dh_rms"],
            "measured_final_rel_dh_pct": spectral_cert["measured_final_rel_dh_pct"],
        },
        "n_ldlq_tensors": final_state.n_ldlq,
        "n_rtn_fallback": final_state.n_rtn_fb,
        "n_copy_verbatim": final_state.n_copy_written,
        "avg_ldlq_cd_h_gain_pct": round(avg_ldlq_gain, 2),
        "fisher1_s": round(fisher1_s, 2),
        "pass1_s": round(pass1_s, 2),
        "round1_s": round(r1_s, 2),
        "write_s": round(write_s, 2),
        "disk_quant_s": round(dq_s, 2),
        "total_elapsed_s": round(total_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "mckp": active_mckp_sum,
        "disk_quant_audit": dq_res,
    }
    print(
        f"[VerifPipeline V6] DONE -> {out_p} ({out_mib:.1f} MiB, {active_mckp_sum['achieved_bpw']:.3f} bpw) "
        f"in {total_s:.1f}s | Val KLD: {fp.history[0]['val_mean_kld']:.5f} -> {fp.best_val_kld:.5f} "
        f"(Top1={final_state.val_metrics['top1_pct']:.2f}%) | LDLQ+CD={final_state.n_ldlq} ({avg_ldlq_gain:+.1f}%) | "
        f"Layout256={layout_audit['layout_ok']} | Rust OK ({dq_res['checked']}/{dq_res['total_quant']})",
        flush=True,
    )
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description="VerifOpt V6 Whole-Model Chain-Propagated Fixed-Point Pipeline")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target-bpw", type=float, default=4.90)
    p.add_argument("--calib", default="results/calib_train.txt")
    p.add_argument("--n-calib-seqs", type=int, default=64)
    p.add_argument("--n-fisher-seqs", type=int, default=24)
    p.add_argument("--n-val-seqs", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--fisher-microbatch", type=int, default=2)
    p.add_argument("--speed-mode", choices=list(SPEED_PRESETS.keys()), default="v6_balanced")
    p.add_argument("--speed-beta", type=float, default=None)
    p.add_argument("--target-lat-us", type=float, default=None)
    p.add_argument("--lat-speedup-frac", type=float, default=None)
    p.add_argument("--max-spectral-bound", type=float, default=None)
    p.add_argument("--spectral-blend", type=float, default=0.0)
    p.add_argument("--qtypes", default=None)
    p.add_argument("--emb-min-bpw", type=float, default=None)
    p.add_argument("--alpha-qep", type=float, default=0.5)
    p.add_argument("--damp-beta", type=float, default=0.01)
    p.add_argument("--refine-iters", type=int, default=3)
    p.add_argument("--cd-sweeps", type=int, default=2)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--fp-tol-rel", type=float, default=0.001)
    p.add_argument("--top-k-requant", type=int, default=18)
    p.add_argument("--no-dynamic-realloc", action="store_true")
    p.add_argument("--no-norm-kl-align", action="store_true")
    p.add_argument("--norm-kl-steps", type=int, default=8)
    p.add_argument("--norm-kl-lr", type=float, default=0.00025)
    p.add_argument("--norm-kl-l2", type=float, default=0.04)
    p.add_argument("--norm-kl-max-rel", type=float, default=0.08)
    p.add_argument("--align-norms-ridge", action="store_true")
    p.add_argument("--no-gauge", action="store_true")
    p.add_argument("--no-perm", action="store_true")
    p.add_argument("--no-vo-cayley", action="store_true")
    p.add_argument("--cayley-steps", type=int, default=30)
    p.add_argument("--no-rope-so2", action="store_true")
    p.add_argument("--global-rot", choices=["off", "block_cayley", "full_cayley"], default="off")
    p.add_argument("--block-cayley-keep-id", type=int, default=256)
    p.add_argument("--block-cayley-size", type=int, default=32)
    p.add_argument("--q8k-tau", type=float, default=1.0)
    p.add_argument("--hw-profile", default="results/hw_profile_rtx5070ti.json")
    p.add_argument("--spec-out", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    cands = [q.strip() for q in args.qtypes.split(",") if q.strip()] if args.qtypes else None
    try:
        run_pipeline_v6(
            args.src, args.out, target_bpw=args.target_bpw, calib_path=args.calib,
            n_calib_seqs=args.n_calib_seqs, n_fisher_seqs=args.n_fisher_seqs, n_val_seqs=args.n_val_seqs,
            seq_len=args.seq_len, microbatch=args.microbatch, fisher_microbatch=args.fisher_microbatch,
            speed_mode=args.speed_mode, speed_beta=args.speed_beta, target_lat_us=args.target_lat_us,
            lat_speedup_frac=args.lat_speedup_frac, max_spectral_bound=args.max_spectral_bound,
            spectral_blend=args.spectral_blend, candidate_qtypes=cands, emb_min_bpw=args.emb_min_bpw,
            alpha_qep=args.alpha_qep, damp_beta=args.damp_beta, refine_iters=args.refine_iters,
            cd_sweeps=args.cd_sweeps, max_rounds=args.max_rounds, fp_tol_rel=args.fp_tol_rel,
            top_k_requant=args.top_k_requant,
            enable_dynamic_realloc=not args.no_dynamic_realloc,
            enable_norm_kl_align=not args.no_norm_kl_align,
            norm_kl_steps=args.norm_kl_steps, norm_kl_lr=args.norm_kl_lr,
            norm_kl_l2=args.norm_kl_l2, norm_kl_max_rel=args.norm_kl_max_rel,
            align_norms_ridge=args.align_norms_ridge,
            use_gauge=False if args.no_gauge else None, allow_perm=not args.no_perm,
            use_vo_cayley=not args.no_vo_cayley, cayley_steps=args.cayley_steps,
            use_rope_so2=not args.no_rope_so2, global_rot_mode=args.global_rot,
            block_cayley_keep_id=args.block_cayley_keep_id, block_cayley_size=args.block_cayley_size,
            q8k_tau=args.q8k_tau, hw_profile_path=args.hw_profile,
            spec_out=args.spec_out, json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[VerifPipeline V6 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
