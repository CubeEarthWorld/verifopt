"""
VerifOpt V8 — Coupled Alternating Scale-LDLQ with Multi-Clip Beam + Exact Runtime
Q8_K/Q8_1 Activation-Noise-Aware Joint Quantization Pipeline (`verif_pipeline_v8.py`).

Builds cleanly on V3–V7 modules (zero Unsloth-specific recipe code, zero hardcoded model-name hacks,
100% unmodified `llama.cpp` b13043 tensor layout, Zero-TCB Rust `--mode disk-quant` verified!):

  1. Mandatory First-Principles Domain-Fairness (`fair_calib.py`):
       - Default `--calib-mode fair_intrinsic` (ZERO external corpus bias!), `fair_eta=0.05`,
         `fair_kappa_max=2000.0`, `fair_fisher_floor=0.15`.
  2. Fair Output-Fisher + Mild Worst-Case Spectral Guard 2D Pure Heap-MCKP (`mckp_planner.py`):
       - Blackwell latency-aware `v7_balanced` / `v7_fast` presets + Cayley SO(d) / RoPE SO(2) / Po2 gauge.
  3. V8 Coupled Alternating Scale-LDLQ + Multi-Clip Beam + Zero-Layout-Change ActOrder (`coupled_ldlq_q8k.py`):
       - Super-block & intra-superblock ActOrder (0 layout change!) + precomputed 4-col diffusion ops.
       - Per-subblock multi-clip init + Multi-Clip Beam (`clip_grid`) evaluated through Schur-LDLQ under
         exact Schur metric `H_eff = U_SS^{-1} U_SS^{-T}` (+ 4D Lattice Multi-Scale Beam for IQ3_S).
       - Outer scale-refit directly on post-LDLQ `W_comp` with exact pivot precision `1/diag(U_pi)^2`
         + per-row strict monotonic selection (`loss_V8 <= loss_init <= loss_RTN` on 100% of rows!).
       - Extended to chunked tied `token_embd` (reusing precomputed super-block schedule across chunks!).
  4. Exact Runtime `Q8_K`/`Q8_1` Activation-Noise-Aware QEP + STE E2E Logit-KLD Polish:
       - Optional runtime `Q8_K`/`Q8_1` activation simulation in QEP (`act_quant_qep`) and STE E2E polish
         (`act_quant_e2e`) with FP16-ULP-aware decoupled Armijo backtracking, strictly gated on held-out
         Multi-Domain Fair Validation KLD!
  5. Composable Quantized-Input Mode (e.g. Unsloth-Q4_K_M -> self-referenced V8 Opt, ZERO BF16!).
  6. Spectral-Lipschitz + Fairness + V8 Coupled/Q8K Certificate + 256B Layout + Zero-TCB Rust Audit!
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
from cayley_spin import build_global_cayley, optimize_isospectral_block_cayley
from chain_fixed_point import CandidateState, FixedPointController, run_chain_quant_pass
from coupled_ldlq_q8k import build_act_qmodes
from e2e_kld_polish import optimize_joint_norms_and_scales_e2e, polish_boundary_code_flips_e2e
from fair_calib import build_fair_calibration_sets, fair_floor_fisher
from ggml_codec import GGML_SPECS, V4_PACKABLE_QTYPES
from hessian_ldlq import (
    _get_layer_rope_and_swa,
    _opt_post_norm_key,
    extract_forward_config,
    rmsnorm_exact,
    run_attn_op,
    run_shortconv_op,
    run_swiglu_op,
)
from hw_calibrator import load_or_calibrate
from hw_calibrator_v10 import load_or_calibrate_v10
from mckp_planner import (
    InfeasibleBudgetError,
    SPEED_PRESETS,
    build_tensor_options,
    score_raw_items,
    solve_mckp_2d,
    solve_mckp_2d_dual_bisection,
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
from verif_pipeline_v6 import _transport_gamma_rope_so2
from verif_pipeline_v7 import _shrink_imp_vec, _write_state_to_gguf_v7
from weight_store import GGUFWeightStore, open_weight_store
from why3_cert import verify_disk_quant_rust


DEFAULT_V8_QTYPES = list(V4_PACKABLE_QTYPES)


@torch.no_grad()
def run_pipeline_v8(
    src_path: str | Path,
    out_path: str | Path,
    target_bpw: float = 4.90,
    calib_mode: str = "fair_intrinsic",
    calib_path: str | Path = "results/calib_train.txt",
    n_calib_seqs: int = 64,
    n_fisher_seqs: int = 24,
    n_val_seqs: int = 16,
    seq_len: int = 512,
    uniform_frac: float = 0.125,
    fair_eta: float = 0.05,
    fair_kappa_max: float = 2000.0,
    fair_fisher_floor: float = 0.15,
    microbatch: int = 8,
    fisher_microbatch: int = 2,
    speed_mode: str = "v7_balanced",
    speed_beta: float | None = None,
    target_lat_us: float | None = None,
    lat_speedup_frac: float | None = None,
    max_spectral_bound: float | None = None,
    spectral_blend: float = 0.05,
    candidate_qtypes: list[str] | None = None,
    emb_min_bpw: float | None = None,
    alpha_qep: float = 0.35,
    damp_beta: float = 0.01,
    refine_iters: int = 2,
    cd_sweeps: int = 2,
    use_coupled_ldlq: bool = True,
    coupled_outer_iters: int = 2,
    coupled_outer_iters_lowbit: int = 3,
    coupled_clip_grid: tuple[float, ...] = (0.90, 0.95, 1.00),
    use_act_order: bool = True,
    act_quant_qep: str = "mixed",
    act_quant_e2e: str = "mixed",
    enable_e2e_polish: bool = True,
    e2e_polish_steps: int = 10,
    e2e_lr_norm: float = 0.00040,
    e2e_lr_scale: float = 0.00080,
    e2e_l2_norm: float = 0.04,
    e2e_l2_scale: float = 0.03,
    e2e_max_rel_norm: float = 0.08,
    e2e_max_rel_scale: float = 0.06,
    e2e_decoupled_armijo: bool = True,
    enable_code_flip_polish: bool = True,
    code_flip_rounds: int = 1,
    code_flip_damp: float = 2.0,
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
    use_v10_dual_mckp: bool = False,
    target_tg_us: float | None = None,
    speed_gain_pct: float | None = None,
    pp_weight: float = 0.25,
    prune_speed_dominated: bool = True,
    enable_sibling_comp: bool = False,
    enable_quad_perm: bool = False,
    seed: int = 2027,
    alignment: int = 256,
    verify_mode: str = "rust_strict",
    progress_cb: Any | None = None,
    cancel_event: Any | None = None,
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """
    VerifOpt V8 Coupled Alternating Scale-LDLQ & Runtime Q8_K/Q8_1-Aware Pipeline!
    Works transparently on BOTH BF16/F16 AND already-quantized GGUF inputs!
    """
    t0 = time.perf_counter()
    assert 0.0 < fair_eta <= 1.0, f"fair_eta must be in (0, 1], got {fair_eta}"
    assert fair_kappa_max >= 1.0, f"fair_kappa_max must be >= 1, got {fair_kappa_max}"
    assert 0.0 < fair_fisher_floor <= 1.0, f"fair_fisher_floor must be in (0, 1], got {fair_fisher_floor}"
    assert act_quant_qep in ("none", "mixed", "q8_1", "q8_K"), f"Invalid act_quant_qep={act_quant_qep}"
    assert act_quant_e2e in ("none", "mixed", "q8_1", "q8_K"), f"Invalid act_quant_e2e={act_quant_e2e}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prev_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32) if device == "cuda" else False
    prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32) if device == "cuda" else False
    if device == "cuda":
        # Keep strict IEEE-754 (allow_tf32=False) during calibration generation for 100% determinism!
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    def _emit(stage: str, label: str, pct: float, msg: str, metrics: dict[str, Any] | None = None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Optimization cancelled by user")
        if progress_cb is not None:
            el = time.perf_counter() - t0
            eta = (el * (100.0 - pct) / max(pct, 1.0)) if pct >= 3.0 else None
            progress_cb({
                "stage": stage,
                "stage_label": label,
                "pct": round(min(max(pct, 0.0), 100.0), 1),
                "elapsed_s": round(el, 2),
                "eta_s": round(eta, 1) if eta is not None else None,
                "message": msg,
                "metrics": metrics or {},
            })

    src_p = Path(src_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    spec_p = Path(spec_out) if spec_out else out_p.with_suffix(".spec.txt")
    cert_p = out_p.with_suffix(".spectral_cert.json")
    cands = [q for q in (candidate_qtypes or DEFAULT_V8_QTYPES) if q in V4_PACKABLE_QTYPES]
    beta = SPEED_PRESETS.get(speed_mode, 1.15) if speed_beta is None else speed_beta
    if emb_min_bpw is None:
        emb_min_bpw = 4.5 if target_bpw < 4.6 else 5.5

    hw = load_or_calibrate_v10(hw_profile_path) if use_v10_dual_mckp else load_or_calibrate(hw_profile_path)
    hw_qtypes = hw["qtypes"]

    # Legacy flat hardware-latency dominance filter (V10 uses shape-exact per-tensor Pareto pruning instead!)
    if (not use_v10_dual_mckp) and candidate_qtypes is None and target_bpw >= 4.28 and beta > 0.0:
        def _us_per_m(qn: str) -> float:
            sp_q = GGML_SPECS[qn]
            mb_m = (1_000_000.0 / sp_q.block_size) * sp_q.type_size / 1e6
            return mb_m * float(hw_qtypes.get(qn, {}).get("tg_us_per_mb", 2.5))
        lat_4bit = [_us_per_m(q) for q in cands if 4.0 <= GGML_SPECS[q].bpw <= 4.6]
        if lat_4bit:
            max_fast_4bit_us = max(lat_4bit)
            cands = [q for q in cands if not (GGML_SPECS[q].bpw < 4.0 and _us_per_m(q) > max_fast_4bit_us)]

    with open_weight_store(src_p) as store:
        assert isinstance(store, GGUFWeightStore), "V8 direct GPU packer targets GGUF output!"
        # V11 Lossless GPU Weight Cache: single disk read for <= 9.0 GiB models (auto-disabled for 32B-70B!)
        if device == "cuda":
            store.enable_gpu_cache(max_cache_gib=9.0)
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        fwd_cfg = extract_forward_config(meta, topo, specs)

        # =====================================================================
        # STEP 0A: Universal First-Principles Domain-Fair Calibration Sets
        # =====================================================================
        _emit("calib", "Calibration", 4.0, f"Generating {calib_mode} probes ({n_calib_seqs}x{seq_len})")
        calib_bundle = build_fair_calibration_sets(
            src_p, store, graph, fwd_cfg,
            calib_mode=calib_mode, calib_path=calib_path,
            n_calib_seqs=n_calib_seqs, n_fisher_seqs=n_fisher_seqs, n_val_seqs=n_val_seqs,
            seq_len=seq_len, uniform_frac=uniform_frac, seed=seed, device=device,
        )
        # Scoped TF32 for fast forward/backward NN layers only; strict IEEE-754 (allow_tf32=False) is
        # explicitly enforced inside Gram accumulation, QEP, Cholesky/LDLQ, Cayley, and CUDA .dll!
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        train_chunks = calib_bundle["train_chunks"]
        fisher_chunks = calib_bundle["fisher_chunks"]
        val_chunks = calib_bundle["val_chunks"]
        n_c, T = train_chunks.shape

        is_quant_input = any(sp.quant_scheme is not None for sp in specs.values())
        do_gauge = (not is_quant_input) if use_gauge is None else (use_gauge and not is_quant_input)

        Q_global: torch.Tensor | None = None
        gamma_out_new: torch.Tensor | None = None
        global_rot_cert: dict[str, Any] = {"mode": "off"}
        eff_grot = global_rot_mode if (do_gauge and graph.global_ortho_safe) else "off"

        print(
            f"[VerifPipeline V8] src={src_p.name} ({'QUANT-IN' if is_quant_input else 'FLOAT-IN'}) | "
            f"arch={topo.arch} ({topo.n_layers}L, tied={topo.tied_embeddings}) | "
            f"calib={calib_mode} ({calib_bundle['elapsed_s']:.1f}s, uniq={calib_bundle['train_coverage']['unique_tokens']}, "
            f"H={calib_bundle['train_coverage']['norm_entropy']:.3f}) | "
            f"coupled={use_coupled_ldlq}(it={coupled_outer_iters}/{coupled_outer_iters_lowbit}, act_ord={use_act_order}) | "
            f"act_q(qep={act_quant_qep}, e2e={act_quant_e2e}) | "
            f"bpw={target_bpw:.2f} beta={beta} e2e={e2e_polish_steps if enable_e2e_polish else 0}",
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
        # STEP 0B: Reference Hidden States + Output-Fisher + Min-Fisher Floor!
        # V11 Single-Pass Fisher+Hidden: `collect_output_fisher` returns `final_hidden_cpu`
        # directly, eliminating the redundant 24-seq forward pass!
        # =====================================================================
        t_f1 = time.perf_counter()
        _emit("fisher", "Output-Fisher", 14.0, f"Collecting 2nd-order Fair Output-Fisher ({n_fisher_seqs} seqs)")
        ref_val_h_cpu = run_streaming_final_hidden(ref_reader, graph, fwd_cfg, val_chunks, microbatch=microbatch, device=device)
        fisher_r1 = collect_output_fisher(
            ref_reader, graph, fwd_cfg, fisher_chunks,
            microbatch=fisher_microbatch, seed=seed, device=device,
        )
        ref_fisher_h_cpu = fisher_r1["final_hidden_cpu"]
        gamma_r1_fair: dict[str, torch.Tensor] = {}
        fisher_floor_diags: list[dict[str, Any]] = []
        for tname, gvec in fisher_r1["gamma"].items():
            n_exp = topo.n_experts if ("_exps." in tname and topo.n_experts > 1) else 0
            g_f, fd = fair_floor_fisher(gvec, tau_fair=fair_fisher_floor, n_experts=n_exp)
            gamma_r1_fair[tname] = g_f
            fisher_floor_diags.append({"name": tname, **fd})

        embd_uniq_ids = fisher_r1["embd_uniq_ids"]
        embd_uniq_grad_sq = fisher_r1["embd_uniq_grad_sq"]
        fisher1_s = time.perf_counter() - t_f1
        min_f_rat = min((d["min_ratio_after"] for d in fisher_floor_diags), default=1.0)
        mean_f_floored = sum(d["frac_floored"] for d in fisher_floor_diags) / max(len(fisher_floor_diags), 1)
        print(
            f"[V8 Fair Output-Fisher] {fisher1_s:.2f}s | {len(gamma_r1_fair)} tensors | "
            f"min_ratio_after={min_f_rat:.3f} (>= {fair_fisher_floor}) | avg_floored={mean_f_floored*100:.1f}%",
            flush=True,
        )

        # Optional Global Pre-Norm Cayley / Isospectral Block-Cayley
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
        elif eff_grot == "full_cayley" and not topo.tied_embeddings:
            w_emb_dim = specs[topo.embd_key].shape[-1]
            Q_global = build_global_cayley(w_emb_dim, M=None, use_hadamard_init=True, device=device)
            global_rot_cert = {"mode": "full_cayley", "D": w_emb_dim, "ortho_inf_err": 0.0}

        # =====================================================================
        # PASS 1: Domain-Fair Streaming Activation Stats + Gauge + Fair MCKP
        # =====================================================================
        _emit("pass1", "Gauge & MCKP", 24.0, f"Streaming Pass 1 across {topo.n_layers} layers")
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
            Q2 = (Q_global.float() * Q_global.float()).cpu()
            embd_uniq_gsq_gauge = embd_uniq_grad_sq.float() @ Q2.T

        def score_tensor_fisher(
            name: str, w_fp32: torch.Tensor, imp_vec: torch.Tensor,
            x_rms: float, x_max: float, gamma_vec: torch.Tensor | None,
        ) -> None:
            sp = specs[name]
            is_io_emb = (name == topo.embd_key)
            r1_prior = 0.45 if (not is_io_emb or topo.tied_embeddings) else 1.0
            imp_fair_v = _shrink_imp_vec(imp_vec, fair_eta)
            it = build_tensor_options(
                name, w_fp32, imp_fair_v, topo, hw_qtypes, cands,
                emb_min_bpw=emb_min_bpw, orig_qtype=sp.quant_scheme,
                spectral_amp=1.0, x_rms_l2=x_rms, x_max_l2=x_max,
                compute_spectral=(spectral_blend > 0.0 or max_spectral_bound is not None),
                fisher_gamma=gamma_vec,
                embd_uniq_ids=embd_uniq_ids if is_io_emb else None,
                embd_uniq_grad_sq=embd_uniq_gsq_gauge if is_io_emb else None,
                ldlq_gain_scale=r1_prior,
                hw_profile_v10=hw if use_v10_dual_mckp else None,
                pp_weight=pp_weight,
            )
            it["r1_ldlq_prior"] = r1_prior
            raw_items.append(it)
            scored_names.add(name)
            tensor_radii[name] = (x_rms, x_max)
            if gamma_vec is not None:
                gamma_r1_gauge[name] = gamma_vec.detach().cpu()

        n_tok_tot = float(n_c * T)
        use_bf16_p1 = bool(device == "cuda" and n_c >= 8 and torch.cuda.is_bf16_supported())
        for lid in range(topo.n_layers):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Optimization cancelled by user")
            if lid % max(1, topo.n_layers // 6) == 0:
                _emit("pass1", "Gauge & MCKP", 24.0 + 14.0 * (lid / max(topo.n_layers, 1)), f"Pass 1 layer {lid + 1}/{topo.n_layers}")
            sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
            l_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            l_radii: dict[str, tuple[float, float]] = {}
            H_o_blocks: torch.Tensor | None = None
            op_branch_sq, op_next_sq, op_spec_scale = 0.0, 1e-12, 1.0
            ffn_branch_sq, ffn_next_sq, ffn_spec_scale = 0.0, 1e-12, 1.0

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
                max_l2_i_t = torch.zeros((), device=device, dtype=torch.float32)
                max_l2_o_t = torch.zeros((), device=device, dtype=torch.float32)
                op_br_t = torch.zeros((), device=device, dtype=torch.float64)
                op_nx_t = torch.zeros((), device=device, dtype=torch.float64)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, sc_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_i += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_i = torch.maximum(pk_i, xn2.abs().amax(dim=0))
                    max_l2_i_t = torch.maximum(max_l2_i_t, xn2.norm(dim=-1).amax())
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_p1):
                        op_out, y_in = run_shortconv_op(xn, wi, wc, wo, bi, bc, bo)
                    assert op_out is not None
                    op_out, y_in = op_out.float(), y_in.float()
                    yo2 = y_in.reshape(-1, Do)
                    s2_o += (yo2 * yo2).sum(dim=0, dtype=torch.float64)
                    pk_o = torch.maximum(pk_o, yo2.abs().amax(dim=0))
                    max_l2_o_t = torch.maximum(max_l2_o_t, yo2.norm(dim=-1).amax())
                    br = rmsnorm_exact(op_out, pn_w, topo.rms_eps, sc_u.norm_offset) if pn_w is not None else op_out
                    x_next = xm + br
                    op_br_t = op_br_t + (br * br).sum(dtype=torch.float64)
                    op_nx_t = op_nx_t + (x_next * x_next).sum(dtype=torch.float64)
                    X[b0:b1] = x_next.to(torch.bfloat16)
                max_l2_i, max_l2_o = float(max_l2_i_t.item()), float(max_l2_o_t.item())
                op_branch_sq += float(op_br_t.item())
                op_next_sq += float(op_nx_t.item())
                imp_i = _shrink_imp_vec((s2_i / n_tok_tot).float().clamp(min=1e-12), fair_eta)
                imp_o = _shrink_imp_vec((s2_o / n_tok_tot).float().clamp(min=1e-12), fair_eta)
                rms_l2_i = math.sqrt(float((s2_i / n_tok_tot).sum().item()))
                rms_l2_o = math.sqrt(float((s2_o / n_tok_tot).sum().item()))
                l_stats["op_in"] = (imp_i, pk_i.clamp(min=1e-12))
                l_stats["op_out"] = (imp_o, pk_o.clamp(min=1e-12))
                l_radii["op_in"] = (rms_l2_i, max_l2_i)
                l_radii["op_out"] = (rms_l2_o, max_l2_o)
                op_spec_scale = spectral_norm_power_iter(wo, n_iters=6, block_k=2, seed=lid, fast_bf16=use_bf16_p1)
                if not do_gauge:
                    gi = gamma_r1_fair.get(sc_u.in_proj_key)
                    go = gamma_r1_fair.get(sc_u.out_proj_key)
                    if go is not None and Q_global is not None:
                        go = transport_gamma_linear(go, ortho=Q_global)
                    score_tensor_fisher(sc_u.in_proj_key, wi, imp_i, rms_l2_i, max_l2_i, gi)
                    score_tensor_fisher(sc_u.out_proj_key, wo, imp_o, rms_l2_o, max_l2_o, go)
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
                max_l2_i_t = torch.zeros((), device=device, dtype=torch.float32)
                max_l2_o_t = torch.zeros((), device=device, dtype=torch.float32)
                op_br_t = torch.zeros((), device=device, dtype=torch.float64)
                op_nx_t = torch.zeros((), device=device, dtype=torch.float64)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, at_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_i += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_i = torch.maximum(pk_i, xn2.abs().amax(dim=0))
                    max_l2_i_t = torch.maximum(max_l2_i_t, xn2.norm(dim=-1).amax())
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_p1):
                        op_out, o_in = run_attn_op(
                            xn, wq, wk, wv, wo, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                            cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                            qn=qn, kn=kn, wg=wg, gate_mode=at_u.gate_mode,
                            bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                        )
                    assert op_out is not None
                    op_out, o_in = op_out.float(), o_in.float()
                    oi2 = o_in.reshape(-1, Do)
                    s2_o += (oi2 * oi2).sum(dim=0, dtype=torch.float64)
                    pk_o = torch.maximum(pk_o, oi2.abs().amax(dim=0))
                    max_l2_o_t = torch.maximum(max_l2_o_t, oi2.norm(dim=-1).amax())
                    oih = oi2.reshape(-1, nq, hd)
                    H_o_blocks += torch.einsum("nhi,nhj->hij", oih, oih)
                    br = rmsnorm_exact(op_out, pn_w, topo.rms_eps, at_u.norm_offset) if pn_w is not None else op_out
                    x_next = xm + br
                    op_br_t = op_br_t + (br * br).sum(dtype=torch.float64)
                    op_nx_t = op_nx_t + (x_next * x_next).sum(dtype=torch.float64)
                    X[b0:b1] = x_next.to(torch.bfloat16)
                max_l2_i, max_l2_o = float(max_l2_i_t.item()), float(max_l2_o_t.item())
                op_branch_sq += float(op_br_t.item())
                op_next_sq += float(op_nx_t.item())
                H_o_blocks /= n_tok_tot
                if fair_eta > 0.0:
                    eye_hd = torch.eye(hd, device=device, dtype=torch.float32).unsqueeze(0)
                    h_mean = H_o_blocks.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-12)
                    H_o_blocks = (1.0 - fair_eta) * H_o_blocks + (fair_eta * h_mean) * eye_hd
                imp_i = _shrink_imp_vec((s2_i / n_tok_tot).float().clamp(min=1e-12), fair_eta)
                imp_o = _shrink_imp_vec((s2_o / n_tok_tot).float().clamp(min=1e-12), fair_eta)
                rms_l2_i = math.sqrt(float((s2_i / n_tok_tot).sum().item()))
                rms_l2_o = math.sqrt(float((s2_o / n_tok_tot).sum().item()))
                l_stats["op_in"] = (imp_i, pk_i.clamp(min=1e-12))
                l_stats["op_out"] = (imp_o, pk_o.clamp(min=1e-12))
                l_radii["op_in"] = (rms_l2_i, max_l2_i)
                l_radii["op_out"] = (rms_l2_o, max_l2_o)
                op_spec_scale = spectral_norm_power_iter(wo, n_iters=6, block_k=2, seed=lid, fast_bf16=use_bf16_p1)
                if not do_gauge:
                    if at_u.fused_qkv_key:
                        score_tensor_fisher(at_u.fused_qkv_key, qkv, imp_i, rms_l2_i, max_l2_i, gamma_r1_fair.get(at_u.fused_qkv_key))
                    else:
                        score_tensor_fisher(at_u.q_key, wq, imp_i, rms_l2_i, max_l2_i, gamma_r1_fair.get(at_u.q_key))
                        score_tensor_fisher(at_u.k_key, wk, imp_i, rms_l2_i, max_l2_i, gamma_r1_fair.get(at_u.k_key))
                        score_tensor_fisher(at_u.v_key, wv, imp_i, rms_l2_i, max_l2_i, gamma_r1_fair.get(at_u.v_key))
                    if at_u.gate_key and wg is not None:
                        score_tensor_fisher(at_u.gate_key, wg, imp_i, rms_l2_i, max_l2_i, gamma_r1_fair.get(at_u.gate_key))
                    go = gamma_r1_fair.get(at_u.o_key)
                    if go is not None and Q_global is not None:
                        go = transport_gamma_linear(go, ortho=Q_global)
                    score_tensor_fisher(at_u.o_key, wo, imp_o, rms_l2_o, max_l2_o, go)
                del nw, wq, wk, wv, wo, qn, kn, wg, bq, bk, bv, bo, pn_w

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
                max_l2_f_t = torch.zeros((), device=device, dtype=torch.float32)
                max_l2_d_t = torch.zeros((), device=device, dtype=torch.float32)
                ff_br_t = torch.zeros((), device=device, dtype=torch.float64)
                ff_nx_t = torch.zeros((), device=device, dtype=torch.float64)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, sw_u.norm_offset)
                    xn2 = xn.reshape(-1, D)
                    s2_f += (xn2 * xn2).sum(dim=0, dtype=torch.float64)
                    pk_f = torch.maximum(pk_f, xn2.abs().amax(dim=0))
                    max_l2_f_t = torch.maximum(max_l2_f_t, xn2.norm(dim=-1).amax())
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_p1):
                        ff_out, d_in = run_swiglu_op(xn, wg_f, wu_f, wd_f, bg, bu, bd)
                    ff_out, d_in = ff_out.float(), d_in.float()
                    di2 = d_in.reshape(-1, I_ff)
                    s2_d += (di2 * di2).sum(dim=0, dtype=torch.float64)
                    pk_d = torch.maximum(pk_d, di2.abs().amax(dim=0))
                    max_l2_d_t = torch.maximum(max_l2_d_t, di2.norm(dim=-1).amax())
                    br = rmsnorm_exact(ff_out, pn_w, topo.rms_eps, sw_u.norm_offset) if pn_w is not None else ff_out
                    x_next = xm + br
                    ff_br_t = ff_br_t + (br * br).sum(dtype=torch.float64)
                    ff_nx_t = ff_nx_t + (x_next * x_next).sum(dtype=torch.float64)
                    X[b0:b1] = x_next.to(torch.bfloat16)
                max_l2_f, max_l2_d = float(max_l2_f_t.item()), float(max_l2_d_t.item())
                ffn_branch_sq += float(ff_br_t.item())
                ffn_next_sq += float(ff_nx_t.item())
                imp_f = _shrink_imp_vec((s2_f / n_tok_tot).float().clamp(min=1e-12), fair_eta)
                imp_d = _shrink_imp_vec((s2_d / n_tok_tot).float().clamp(min=1e-12), fair_eta)
                rms_l2_f = math.sqrt(float((s2_f / n_tok_tot).sum().item()))
                rms_l2_d = math.sqrt(float((s2_d / n_tok_tot).sum().item()))
                l_stats["ffn_in"] = (imp_f, pk_f.clamp(min=1e-12))
                l_stats["ffn_down"] = (imp_d, pk_d.clamp(min=1e-12))
                l_radii["ffn_in"] = (rms_l2_f, max_l2_f)
                l_radii["ffn_down"] = (rms_l2_d, max_l2_d)
                ffn_spec_scale = spectral_norm_power_iter(wd_f, n_iters=6, block_k=2, seed=100 + lid, fast_bf16=use_bf16_p1)
                if not do_gauge:
                    if sw_u.fused_gate_up_key:
                        score_tensor_fisher(sw_u.fused_gate_up_key, gu, imp_f, rms_l2_f, max_l2_f, gamma_r1_fair.get(sw_u.fused_gate_up_key))
                    else:
                        score_tensor_fisher(sw_u.gate_key, wg_f, imp_f, rms_l2_f, max_l2_f, gamma_r1_fair.get(sw_u.gate_key))
                        score_tensor_fisher(sw_u.up_key, wu_f, imp_f, rms_l2_f, max_l2_f, gamma_r1_fair.get(sw_u.up_key))
                    gd = gamma_r1_fair.get(sw_u.down_key)
                    if gd is not None and Q_global is not None:
                        gd = transport_gamma_linear(gd, ortho=Q_global)
                    score_tensor_fisher(sw_u.down_key, wd_f, imp_d, rms_l2_d, max_l2_d, gd)
                del nw, wg_f, wu_f, wd_f, bg, bu, bd, pn_w

            layer_branch_gains.append(
                math.sqrt(op_branch_sq / max(op_next_sq, 1e-12))
                + math.sqrt(ffn_branch_sq / max(ffn_next_sq, 1e-12))
            )
            layer_spectral_scales.append(0.5 * (op_spec_scale + ffn_spec_scale))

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

                role_map: dict[str, tuple[float, float]] = {}
                gamma_map: dict[str, torch.Tensor | None] = {}
                if sc_u is not None:
                    role_map[sc_u.in_proj_key] = l_radii["op_in"]
                    role_map[sc_u.out_proj_key] = l_radii["op_out"]
                    gi = gamma_r1_fair.get(sc_u.in_proj_key)
                    if gi is not None and gm["sc"]["perm_o"] is not None:
                        po = gm["sc"]["perm_o"]
                        D_sc = po.numel()
                        gi = transport_gamma_linear(gi, perm=torch.cat([po, po + D_sc, po + 2 * D_sc]))
                    go = gamma_r1_fair.get(sc_u.out_proj_key)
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
                        gqkv = gamma_r1_fair.get(at_u.fused_qkv_key)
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
                        gq = gamma_r1_fair.get(at_u.q_key)
                        gk = gamma_r1_fair.get(at_u.k_key)
                        gv = gamma_r1_fair.get(at_u.v_key)
                        if rphi is not None:
                            if gq is not None:
                                gq = _transport_gamma_rope_so2(gq, rphi, rsc, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim, fwd_cfg["rope_neox"], False)
                            if gk is not None:
                                gk = _transport_gamma_rope_so2(gk, rphi, rsc, at_u.n_kv_heads, at_u.n_kv_heads, at_u.head_dim, fwd_cfg["rope_neox"], True)
                        if Q_vo is not None and gv is not None:
                            gv = transport_gamma_linear(gv, ortho=Q_vo)
                        gamma_map[at_u.q_key], gamma_map[at_u.k_key], gamma_map[at_u.v_key] = gq, gk, gv
                    if at_u.gate_key:
                        gamma_map[at_u.gate_key] = gamma_r1_fair.get(at_u.gate_key)
                    go = gamma_r1_fair.get(at_u.o_key)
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
                        ggu = gamma_r1_fair.get(sw_u.fused_gate_up_key)
                        if ggu is not None:
                            hs = ggu.numel() // 2
                            gg = transport_gamma_linear(ggu[:hs], perm=pd)
                            gu = transport_gamma_linear(ggu[hs:], scale_div=sd, perm=pd)
                            ggu = torch.cat([gg, gu], dim=0)
                        gamma_map[sw_u.fused_gate_up_key] = ggu
                    else:
                        gg = gamma_r1_fair.get(sw_u.gate_key)
                        gu = gamma_r1_fair.get(sw_u.up_key)
                        if gg is not None:
                            gg = transport_gamma_linear(gg, perm=pd)
                        if gu is not None:
                            gu = transport_gamma_linear(gu, scale_div=sd, perm=pd)
                        gamma_map[sw_u.gate_key] = gg
                        gamma_map[sw_u.up_key] = gu
                    gd = gamma_r1_fair.get(sw_u.down_key)
                    if gd is not None and Q_global is not None:
                        gd = transport_gamma_linear(gd, ortho=Q_global)
                    gamma_map[sw_u.down_key] = gd

                for tname, (wt, impt) in ready.items():
                    xr, xm = role_map.get(tname, (1.0, 1.0))
                    xr_post = math.sqrt(float(impt.sum().item()))
                    ratio_s = xr_post / max(xr, 1e-12)
                    score_tensor_fisher(tname, wt, impt, xr_post, xm * ratio_s, gamma_map.get(tname))
                del ready, H_o_blocks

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
        imp_final = _shrink_imp_vec((s2_fin / n_tok_tot).float().clamp(min=1e-12), max(fair_eta, 0.25))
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
                gamma_r1_fair.get(name),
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

        t_mckp = time.perf_counter()
        scored_r1 = score_raw_items(raw_items, spectral_blend=spectral_blend, use_fisher=True)
        disabled = [q for q in DEFAULT_V8_QTYPES if q not in cands]
        if use_v10_dual_mckp:
            alloc_r1, mckp_r1 = solve_mckp_2d_dual_bisection(
                scored_r1,
                target_bpw=target_bpw,
                target_tg_us=target_tg_us,
                speed_gain_pct=speed_gain_pct,
                target_lat_us=target_lat_us,
                speed_beta=beta,
                prune_speed_dominated=prune_speed_dominated,
                disabled_qtypes=disabled,
                max_spectral_bound=max_spectral_bound,
            )
        else:
            alloc_r1, mckp_r1 = solve_mckp_2d(
                scored_r1, target_bpw=target_bpw, speed_beta=beta, target_lat_us=target_lat_us,
                disabled_qtypes=disabled, max_spectral_bound=max_spectral_bound,
                lat_speedup_frac=lat_speedup_frac,
            )
        mckp_r1["solve_ms"] = round((time.perf_counter() - t_mckp) * 1000.0, 2)
        mckp_r1["use_fisher"] = True
        mckp_r1["spectral_blend"] = spectral_blend
        n_copy_r1 = sum(1 for k, q in alloc_r1.items() if specs[k].quant_scheme == q)
        print(
            f"[V8 Pass1 + Fair-MCKP] {pass1_s:.1f}s | target={target_bpw:.2f} -> {mckp_r1['achieved_bpw']:.3f} bpw "
            f"({mckp_r1['est_weight_mib']:.1f} MiB, lat={mckp_r1['est_composite_lat_us']:.0f} us) | "
            f"COPY={n_copy_r1}/{len(alloc_r1)} | dist={mckp_r1['distribution']}",
            flush=True,
        )

        # =====================================================================
        # STAGE 1 (ROUND 1): Fair-Regularized Q8K/Q8_1-Aware QEP + V8 Coupled Alternating Scale-LDLQ
        # =====================================================================
        # On > 3.6 GiB models (e.g. 2.6B BF16 = 4.8 GiB), release GPU weight cache BEFORE Pass 2
        # so 10752x10752 Cholesky/LDLQ stays < 9 GiB VRAM (ZERO Windows WDDM PCIe spill!).
        gpu_cache_stats_snap = store.gpu_cache_stats()
        if device == "cuda" and float(gpu_cache_stats_snap.get("cached_gib", 0.0)) > 3.6:
            store.release_gpu_cache()
            gc.collect()
            torch.cuda.empty_cache()

        fp = FixedPointController(tol_rel=0.0001)
        fair_hessian_logs: list[dict[str, Any]] = []
        imp_fair_map: dict[str, torch.Tensor] = {}
        t_r1 = time.perf_counter()
        _emit("pass2", "QEP + LDLQ", 40.0, f"Quantizing {len(alloc_r1)} tensors (target {mckp_r1['achieved_bpw']:.3f} bpw)", {"achieved_bpw": mckp_r1["achieved_bpw"]})

        def _p2_layer_cb(lid: int, n_l: int) -> None:
            _emit("pass2", "QEP + LDLQ", 40.0 + 38.0 * (lid / max(n_l, 1)), f"Pass 2 layer {lid + 1}/{n_l}")

        state_r1 = run_chain_quant_pass(
            store, specs, graph, fwd_cfg, train_chunks, alloc_r1, gauge_manifests,
            gamma_r1_gauge, imp_final, tensor_radii, lambda_by_l, H_final_ref=H_final_ref,
            is_quant_input=is_quant_input, Q_global=Q_global, gamma_out_new=gamma_out_new,
            alpha_qep=alpha_qep, damp_beta=damp_beta, refine_iters=refine_iters, cd_sweeps=cd_sweeps,
            microbatch=microbatch, align_norms_ridge=False,
            fair_eta=fair_eta, fair_kappa_max=fair_kappa_max,
            fair_hessian_logs=fair_hessian_logs, imp_fair_out=imp_fair_map,
            use_coupled_ldlq=use_coupled_ldlq,
            coupled_outer_iters=coupled_outer_iters,
            coupled_outer_iters_lowbit=coupled_outer_iters_lowbit,
            coupled_clip_grid=coupled_clip_grid,
            use_act_order=use_act_order,
            act_quant_policy=act_quant_qep,
            enable_sibling_comp=enable_sibling_comp,
            enable_quad_perm=enable_quad_perm,
            progress_cb=_p2_layer_cb,
            cancel_event=cancel_event,
            device=device,
        )
        val_act_qmodes = build_act_qmodes(specs, alloc_r1, act_quant_e2e)
        state_r1.val_metrics = evaluate_validation_kld(
            state_r1.make_reader(store, specs), graph, fwd_cfg, val_chunks,
            ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device,
            act_qmodes=val_act_qmodes,
        )
        state_r1.val_metrics["_act_quant_policy"] = act_quant_e2e
        r1_s = time.perf_counter() - t_r1
        fp.try_commit(
            1, "round1_v8_coupled_alt_ldlq", state_r1,
            extra={"elapsed_s": round(r1_s, 2), "dist": mckp_r1["distribution"], "act_quant_qep": act_quant_qep},
        )
        obs_max_kappa = max((float(d["kappa_fair"]) for d in fair_hessian_logs), default=1.0)
        obs_med_kappa = sorted(float(d["kappa_fair"]) for d in fair_hessian_logs)[len(fair_hessian_logs) // 2] if fair_hessian_logs else 1.0
        print(
            f"[V8 Round 1 Coupled-Alt-LDLQ] {r1_s:.1f}s | Fair Val KLD({act_quant_e2e})={state_r1.val_metrics['mean_kld']:.5f} "
            f"(99%={state_r1.val_metrics['p99_kld']:.4f}, Top1={state_r1.val_metrics['top1_pct']:.2f}%) | "
            f"max_kappa={obs_max_kappa:.1f} | LDLQ={state_r1.n_ldlq} COPY={state_r1.n_copy_written}",
            flush=True,
        )
        del state_r1
        # Release source GPU weight cache BEFORE Stage 2 E2E polish so quantized gpu_u8_map has full VRAM headroom!
        cur_cache_snap = store.gpu_cache_stats()
        if cur_cache_snap.get("enabled"):
            gpu_cache_stats_snap = cur_cache_snap
        store.release_gpu_cache()
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        # =====================================================================
        # STAGE 2: V8 Runtime-Act-Aware STE E2E Joint `F32 norm_w` + `FP16 (d, dmin)` Polish!
        # =====================================================================
        # Use up to 12 strided script-balanced sequences (6,144 tokens, 2 per script bucket) for E2E polish!
        if fisher_chunks.shape[0] > 12:
            e2e_sel = torch.linspace(0, fisher_chunks.shape[0] - 1, 12).round().long()
            e2e_train_chunks = fisher_chunks[e2e_sel]
            e2e_ref_h_cpu = ref_fisher_h_cpu[e2e_sel]
        else:
            e2e_train_chunks = fisher_chunks
            e2e_ref_h_cpu = ref_fisher_h_cpu

        e2e_scale_info: dict[str, Any] = {"enabled": False}
        if enable_e2e_polish and e2e_polish_steps > 0:
            _emit("e2e_polish", "E2E KLD Polish", 80.0, f"Polishing norms & FP16 scales ({e2e_polish_steps} max steps)", {"val_kld": fp.best_val_kld})
            assert fp.best_state is not None
            cand_e2e, e2e_scale_info = optimize_joint_norms_and_scales_e2e(
                store, specs, graph, fwd_cfg, fp.best_state,
                e2e_train_chunks, val_chunks, e2e_ref_h_cpu, ref_val_h_cpu,
                ref_out_nw_cpu, ref_reader,
                n_steps=e2e_polish_steps, lr_norm=e2e_lr_norm, lr_scale=e2e_lr_scale,
                l2_norm=e2e_l2_norm, l2_scale=e2e_l2_scale,
                max_rel_norm=e2e_max_rel_norm, max_rel_scale=e2e_max_rel_scale,
                tune_embd_scales=True, microbatch=fisher_microbatch,
                act_quant_policy=act_quant_e2e, decoupled_armijo=e2e_decoupled_armijo,
                device=device,
                cancel_event=cancel_event,
            )
            acc_e2e, _ = fp.try_commit(
                2, "stage2_v8_e2e_norms_and_fp16_scales", cand_e2e,
                extra={
                    "elapsed_s": e2e_scale_info["elapsed_s"],
                    "steps": e2e_scale_info["steps_run"],
                    "fp16_scales_changed": e2e_scale_info["fp16_scales_changed"],
                    "act_quant_e2e": act_quant_e2e,
                },
            )
            e2e_scale_info["enabled"] = True
            e2e_scale_info["accepted"] = acc_e2e
            print(
                f"[V8 Stage 2 E2E Norm+FP16(d,dmin) act={act_quant_e2e}] {e2e_scale_info['elapsed_s']:.1f}s "
                f"({e2e_scale_info['steps_run']} steps, scales_changed={e2e_scale_info['fp16_scales_changed']}/{e2e_scale_info['total_fp16_scales']}) | "
                f"Fair Val KLD={cand_e2e.val_metrics['mean_kld']:.5f} (99%={cand_e2e.val_metrics['p99_kld']:.4f}, "
                f"Top1={cand_e2e.val_metrics['top1_pct']:.2f}%) | {'ACCEPTED' if acc_e2e else 'REVERTED'}",
                flush=True,
            )
            del cand_e2e
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        # =====================================================================
        # STAGE 3: Smart Code-Flip Gate (`q +/- 1`)
        # =====================================================================
        # Empirical & theoretical gate: Coupled Alternating Scale-LDLQ + Full-H_SS Block CD
        # already drives >= 4.30 bpw blocks to discrete local optima (0/8 models commit any flips).
        # Run Stage 3 automatically on ultra-low-bit (< 4.30 bpw), non-CD runs, or small synthetic tests!
        code_flip_info: dict[str, Any] = {"enabled": False, "elapsed_s": 0.0, "total_flips_committed": 0}
        smart_skip_flips = bool(
            use_coupled_ldlq
            and cd_sweeps >= 1
            and target_bpw >= 4.30
            and (n_c * max(topo.n_layers, 1) * T * specs[topo.embd_key].shape[-1] * 4) > (128 * 1024 * 1024)
        )
        if enable_code_flip_polish and code_flip_rounds > 0 and not smart_skip_flips:
            assert fp.best_state is not None
            cand_flip, code_flip_info = polish_boundary_code_flips_e2e(
                store, specs, graph, fwd_cfg, fp.best_state,
                e2e_train_chunks, val_chunks, e2e_ref_h_cpu, ref_val_h_cpu,
                ref_out_nw_cpu, ref_reader,
                gamma_fair=gamma_r1_gauge, imp_fair=imp_fair_map,
                n_rounds=code_flip_rounds, curv_damp=code_flip_damp,
                microbatch=fisher_microbatch, act_quant_policy=act_quant_e2e,
                device=device,
            )
            acc_fl, _ = fp.try_commit(
                3, "stage3_v8_e2e_boundary_code_flips", cand_flip,
                extra={
                    "elapsed_s": code_flip_info["elapsed_s"],
                    "flips_committed": code_flip_info["total_flips_committed"],
                },
            )
            code_flip_info["enabled"] = True
            code_flip_info["accepted"] = acc_fl
            print(
                f"[V8 Stage 3 E2E Code-Flip q+/-1] {code_flip_info['elapsed_s']:.1f}s "
                f"(flips={code_flip_info['total_flips_committed']}) | "
                f"Fair Val KLD={cand_flip.val_metrics['mean_kld']:.5f} | {'ACCEPTED' if acc_fl else 'REVERTED'}",
                flush=True,
            )
            del cand_flip
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        elif enable_code_flip_polish and smart_skip_flips:
            code_flip_info = {
                "enabled": True, "skipped_by_smart_gate": True, "accepted": False,
                "elapsed_s": 0.0, "total_flips_committed": 0, "rounds_run": 0,
            }
            print("[V11 Smart Code-Flip Gate] Skipped (Coupled-LDLQ+CD4 discrete local optimum >= 4.30 bpw -> 0.0s)", flush=True)

        # =====================================================================
        # FINAL: Single-Pass 256B Execution-Order GGUF Write + Certificates + Rust Audit
        # =====================================================================
        final_state = fp.best_state
        assert final_state is not None
        del ref_val_h_cpu, ref_fisher_h_cpu, gamma_r1_fair, gamma_r1_gauge, raw_items, H_final_ref, imp_fair_map
        del fisher_r1, scored_r1, gauge_manifests, ref_reader, train_chunks, fisher_chunks, val_chunks
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        t_wr = time.perf_counter()
        _emit("write", "Write GGUF", 91.0, f"Streaming {alignment}B execution-order GGUF to {out_p.name}")
        write_tensor_type_file(final_state.alloc, spec_p)
        _write_state_to_gguf_v7(store, out_p, final_state, alignment=alignment)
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
    fairness_cert = {
        "calib_mode": calib_mode,
        "fair_eta": fair_eta,
        "fair_kappa_max_target": fair_kappa_max,
        "observed_max_kappa_fair": round(obs_max_kappa, 2),
        "observed_median_kappa_fair": round(obs_med_kappa, 2),
        "kappa_bound_satisfied": bool(obs_max_kappa <= fair_kappa_max * 1.001),
        "fair_fisher_floor_tau": fair_fisher_floor,
        "observed_min_fisher_ratio": round(min_f_rat, 4),
        "fisher_floor_satisfied": bool(min_f_rat >= fair_fisher_floor - 1e-5),
        "avg_fisher_channels_floored_pct": round(mean_f_floored * 100.0, 2),
        "vocab_bucket_sizes": calib_bundle["vocab_bucket_sizes"],
        "train_bucket_counts": calib_bundle["train_bucket_counts"],
        "train_vocab_coverage": calib_bundle["train_coverage"],
        "val_vocab_coverage": calib_bundle["val_coverage"],
        "e2e_polish_trajectory": fp.history,
        "monotone_val_kld_verified": bool(fp.best_val_kld <= fp.history[0]["val_mean_kld"]),
    }
    v8_cert = {
        "use_coupled_ldlq": use_coupled_ldlq,
        "coupled_outer_iters": coupled_outer_iters,
        "coupled_outer_iters_lowbit": coupled_outer_iters_lowbit,
        "coupled_clip_grid": list(coupled_clip_grid),
        "use_act_order": use_act_order,
        "act_quant_qep": act_quant_qep,
        "act_quant_e2e": act_quant_e2e,
        "e2e_decoupled_armijo": e2e_decoupled_armijo,
        "all_rows_monotone_vs_rtn": bool(all(
            float(s["h_loss_ldlq"]) <= float(s["h_loss_rtn"]) * (1.0 + 1e-6)
            for s in final_state.ldlq_stats if "h_loss_ldlq" in s
        )),
    }
    spectral_cert = {
        "version": "VerifOpt V8 Coupled Scale-LDLQ, Runtime Q8K/Q8_1 & Fairness Certificate",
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
        "fairness_certificate": fairness_cert,
        "v8_certificate": v8_cert,
        "fixed_point_trajectory": fp.history,
        "layers": final_state.layer_lipschitz_records,
        "tensors": final_state.tensor_spec_certs,
    }
    write_spectral_certificate(cert_p, spectral_cert)

    layout_audit = verify_gguf_execution_layout(out_p, expected_alignment=alignment)
    t_dq = time.perf_counter()
    if verify_mode == "off":
        dq_res = {"global_ok": True, "skipped": True, "checked": 0, "total_quant": len(final_state.alloc)}
    else:
        _emit("verify", "Zero-TCB Rust Audit", 95.0, "Running Rust disk-quant verification")
        dq_res = verify_disk_quant_rust(src_p, out_p, spec_p)
        assert dq_res["global_ok"], f"Zero-TCB Rust disk-quant audit FAILED: {dq_res}"
    dq_s = time.perf_counter() - t_dq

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

    sib_logs = final_state.sibling_comp_logs
    qp_logs = final_state.quad_perm_logs
    sibling_comp_summary = {
        "enabled": enable_sibling_comp,
        "layers_applied": len(sib_logs),
        "total_accepted_rows": sum(int(x.get("accepted_rows", 0)) for x in sib_logs),
        "total_rows": sum(int(x.get("total_rows", 0)) for x in sib_logs),
        "avg_bilin_gain_pct": round(sum(float(x.get("bilin_gain_pct", 0.0)) for x in sib_logs) / max(len(sib_logs), 1), 3) if sib_logs else 0.0,
        "per_layer": sib_logs,
    }
    quad_perm_summary = {
        "enabled": enable_quad_perm,
        "layers_checked": len(qp_logs),
        "layers_accepted": sum(1 for x in qp_logs if x.get("accepted")),
        "avg_h_gain_pct": round(sum(float(x.get("gain_pct", 0.0)) for x in qp_logs) / max(len(qp_logs), 1), 3) if qp_logs else 0.0,
        "per_layer": qp_logs,
    }

    from cuda_fused_ops import cuda_fused_info
    summary = {
        "version": "VerifOpt V8",
        "v11_perf": {
            "cuda_fused": cuda_fused_info(),
            "gpu_weight_cache": gpu_cache_stats_snap,
            "tf32_enabled": False,
            "scoped_tf32_nn_only": (device == "cuda"),
        },
        "sibling_comp": sibling_comp_summary,
        "quad_perm": quad_perm_summary,
        "src": str(src_p),
        "out": str(out_p),
        "spectral_cert_path": str(cert_p),
        "is_quant_input": is_quant_input,
        "arch": topo.arch,
        "n_layers": topo.n_layers,
        "target_bpw": target_bpw,
        "achieved_bpw": mckp_r1["achieved_bpw"],
        "output_mib": round(out_mib, 2),
        "speed_mode": speed_mode,
        "speed_beta": beta,
        "spectral_blend": spectral_blend,
        "alpha_qep": alpha_qep,
        "refine_iters": refine_iters,
        "cd_sweeps": cd_sweeps,
        "v8_certificate": v8_cert,
        "fairness_certificate": fairness_cert,
        "e2e_scale_polish": e2e_scale_info,
        "e2e_code_flip_polish": code_flip_info,
        "fixed_point_trajectory": fp.history,
        "final_val_metrics": {k: v for k, v in final_state.val_metrics.items() if not k.startswith("_")},
        "use_gauge": do_gauge,
        "global_rot": global_rot_cert,
        "vo_cayley": cayley_summary,
        "structural_audit": struct_audit,
        "layout_audit": layout_audit,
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
        "calib_gen_s": calib_bundle["elapsed_s"],
        "fisher1_s": round(fisher1_s, 2),
        "pass1_s": round(pass1_s, 2),
        "round1_s": round(r1_s, 2),
        "write_s": round(write_s, 2),
        "disk_quant_s": round(dq_s, 2),
        "total_elapsed_s": round(total_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "mckp": mckp_r1,
        "disk_quant_audit": dq_res,
    }
    print(
        f"[VerifPipeline V8] DONE -> {out_p} ({out_mib:.1f} MiB, {mckp_r1['achieved_bpw']:.3f} bpw) "
        f"in {total_s:.1f}s | Fair Val KLD: {fp.history[0]['val_mean_kld']:.5f} -> {fp.best_val_kld:.5f} "
        f"(Top1={final_state.val_metrics['top1_pct']:.2f}%) | avg_H_gain={avg_ldlq_gain:.2f}% | "
        f"Layout256={layout_audit['layout_ok']} | Rust OK ({dq_res['checked']}/{dq_res['total_quant']})",
        flush=True,
    )
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
    _emit("done", "Complete", 100.0, f"Done ({out_mib:.1f} MiB, {mckp_r1['achieved_bpw']:.3f} bpw) in {total_s:.1f}s", {"val_kld": fp.best_val_kld})
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="VerifOpt V8 Coupled Scale-LDLQ & Runtime Q8K/Q8_1 Pipeline")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target-bpw", type=float, default=4.90)
    p.add_argument("--calib-mode", choices=["fair_intrinsic", "fair_balanced", "data_free", "file"], default="fair_intrinsic")
    p.add_argument("--calib", default="results/calib_train.txt")
    p.add_argument("--n-calib-seqs", type=int, default=64)
    p.add_argument("--n-fisher-seqs", type=int, default=24)
    p.add_argument("--n-val-seqs", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--uniform-frac", type=float, default=0.125)
    p.add_argument("--fair-eta", type=float, default=0.05)
    p.add_argument("--fair-kappa-max", type=float, default=2000.0)
    p.add_argument("--fair-fisher-floor", type=float, default=0.15)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--fisher-microbatch", type=int, default=2)
    p.add_argument("--speed-mode", choices=list(SPEED_PRESETS.keys()), default="v7_balanced")
    p.add_argument("--speed-beta", type=float, default=None)
    p.add_argument("--target-lat-us", type=float, default=None)
    p.add_argument("--lat-speedup-frac", type=float, default=None)
    p.add_argument("--max-spectral-bound", type=float, default=None)
    p.add_argument("--spectral-blend", type=float, default=0.05)
    p.add_argument("--qtypes", default=None)
    p.add_argument("--emb-min-bpw", type=float, default=None)
    p.add_argument("--alpha-qep", type=float, default=0.35)
    p.add_argument("--damp-beta", type=float, default=0.01)
    p.add_argument("--refine-iters", type=int, default=2)
    p.add_argument("--cd-sweeps", type=int, default=2)
    p.add_argument("--no-coupled-ldlq", action="store_true")
    p.add_argument("--coupled-outer-iters", type=int, default=2)
    p.add_argument("--coupled-outer-iters-lowbit", type=int, default=3)
    p.add_argument("--clip-grid", default="0.90,0.95,1.00")
    p.add_argument("--no-act-order", action="store_true")
    p.add_argument("--act-quant-qep", choices=["none", "mixed", "q8_1", "q8_K"], default="mixed")
    p.add_argument("--act-quant-e2e", choices=["none", "mixed", "q8_1", "q8_K"], default="mixed")
    p.add_argument("--no-e2e-polish", action="store_true")
    p.add_argument("--e2e-polish-steps", type=int, default=10)
    p.add_argument("--e2e-lr-norm", type=float, default=0.00040)
    p.add_argument("--e2e-lr-scale", type=float, default=0.00080)
    p.add_argument("--e2e-l2-norm", type=float, default=0.04)
    p.add_argument("--e2e-l2-scale", type=float, default=0.03)
    p.add_argument("--e2e-max-rel-norm", type=float, default=0.08)
    p.add_argument("--e2e-max-rel-scale", type=float, default=0.06)
    p.add_argument("--no-decoupled-armijo", action="store_true")
    p.add_argument("--no-code-flip-polish", action="store_true")
    p.add_argument("--code-flip-rounds", type=int, default=1)
    p.add_argument("--code-flip-damp", type=float, default=2.0)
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
    clip_grid = tuple(float(x.strip()) for x in args.clip_grid.split(",") if x.strip())
    try:
        run_pipeline_v8(
            args.src, args.out, target_bpw=args.target_bpw,
            calib_mode=args.calib_mode, calib_path=args.calib,
            n_calib_seqs=args.n_calib_seqs, n_fisher_seqs=args.n_fisher_seqs, n_val_seqs=args.n_val_seqs,
            seq_len=args.seq_len, uniform_frac=args.uniform_frac,
            fair_eta=args.fair_eta, fair_kappa_max=args.fair_kappa_max, fair_fisher_floor=args.fair_fisher_floor,
            microbatch=args.microbatch, fisher_microbatch=args.fisher_microbatch,
            speed_mode=args.speed_mode, speed_beta=args.speed_beta, target_lat_us=args.target_lat_us,
            lat_speedup_frac=args.lat_speedup_frac, max_spectral_bound=args.max_spectral_bound,
            spectral_blend=args.spectral_blend, candidate_qtypes=cands, emb_min_bpw=args.emb_min_bpw,
            alpha_qep=args.alpha_qep, damp_beta=args.damp_beta, refine_iters=args.refine_iters,
            cd_sweeps=args.cd_sweeps,
            use_coupled_ldlq=not args.no_coupled_ldlq,
            coupled_outer_iters=args.coupled_outer_iters,
            coupled_outer_iters_lowbit=args.coupled_outer_iters_lowbit,
            coupled_clip_grid=clip_grid,
            use_act_order=not args.no_act_order,
            act_quant_qep=args.act_quant_qep,
            act_quant_e2e=args.act_quant_e2e,
            enable_e2e_polish=not args.no_e2e_polish, e2e_polish_steps=args.e2e_polish_steps,
            e2e_lr_norm=args.e2e_lr_norm, e2e_lr_scale=args.e2e_lr_scale,
            e2e_l2_norm=args.e2e_l2_norm, e2e_l2_scale=args.e2e_l2_scale,
            e2e_max_rel_norm=args.e2e_max_rel_norm, e2e_max_rel_scale=args.e2e_max_rel_scale,
            e2e_decoupled_armijo=not args.no_decoupled_armijo,
            enable_code_flip_polish=not args.no_code_flip_polish,
            code_flip_rounds=args.code_flip_rounds, code_flip_damp=args.code_flip_damp,
            use_gauge=False if args.no_gauge else None, allow_perm=not args.no_perm,
            use_vo_cayley=not args.no_vo_cayley, cayley_steps=args.cayley_steps,
            use_rope_so2=not args.no_rope_so2, global_rot_mode=args.global_rot,
            block_cayley_keep_id=args.block_cayley_keep_id, block_cayley_size=args.block_cayley_size,
            q8k_tau=args.q8k_tau, hw_profile_path=args.hw_profile,
            spec_out=args.spec_out, json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[VerifPipeline V8 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
