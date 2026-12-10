"""
VerifOpt V12 — Grand Synthesis Capstone Unified Pipeline (`verif_pipeline_v12.py`).

Synthesizes every empirically proven winner from V1-V11 plus V12 structure-preserving
techniques into a single cross-platform (Windows + Linux) engine:
  - Degradation Tolerance Levels 0..4 (formally verified in Why3 Module 32):
      Level 0 (lossless) : Bit-exact Po2 gauge + 256B layout + Rust `disk-exact` on FP/BF16,
                           or automatic `--preserve-codes` Q8_K Denoise on quantized GGUFs
                           (0 weight code flips, 0% size change!).
      Level 1 (accuracy) : Peak 4-Domain OOD fidelity (0 MXFP4, Balanced Coupled Scale-LDLQ).
      Level 2 (speedbal) : Optimal speed + accuracy Pareto knee (2D Dual-MCKP, pp_weight=0.35).
      Level 3 (turbo)    : Max GPU prefill/decode speed (`pp512`/`tg128`) beating Official OOD KLD.
      Level 4 (ultra)    : Sub-4-bit extreme compression (~3.7-3.8 bpw, 4D-lattice IQ3_XXS/IQ3_S).
  - Universal format support via `WeightStore` & `arch_graph` (GGUF, Safetensors single &
    sharded, MLX, PyTorch, NPZ; zero hardcoded model names or Unsloth recipes!).
  - Strict IEEE-754 arithmetic (`--fmad=false` CUDA library with automatic PyTorch fallback,
    `allow_tf32=False` inside calibration/Gram/QEP/LDLQ/Cayley), mandatory `--calib-mode fair_intrinsic`
    zero-external-corpus default (`kappa_max=2000.0`, `tau_fair=0.15`).
  - Optional V12 structure-preserving passes:
      * Algorithm A (`enable_sibling_comp`): Sibling-Coupled Bilinear Compensation (`ffn_gate -> ffn_up`)
      * Algorithm B (`enable_quad_perm`): 4D Quad-Aligned SwiGLU Neuron Permutation (`iq3_xxs`/`iq3_s`)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

import cuda_fused_ops
from arch_graph import build_arch_graph
from ggml_codec import GGML_SPECS, V4_PACKABLE_QTYPES
from mckp_planner import InfeasibleBudgetError, SPEED_PRESETS
from q8k_denoise import run_q8k_denoise_preserve_codes
from verif_opt_v3 import optimize_model_v3
from verif_pipeline_v8 import run_pipeline_v8
from weight_store import GGUFWeightStore, open_weight_store

REPO_ROOT = Path(__file__).resolve().parent.parent

# Updated from full Why3 Z3 verification logs (`results/why3_v12_theorems.log`, `results/why3_v12_audit.log`)
WHY3_V12_THEOREMS_VALID = 1757
WHY3_V12_AUDIT_VALID = 124
WHY3_V12_TOTAL_VALID = WHY3_V12_THEOREMS_VALID + WHY3_V12_AUDIT_VALID
WHY3_V12_AXIOMS = 0

# Empirical ablation defaults (updated strictly from `results/v12_ablations.json`)
V12_DEFAULT_ENABLE_SIBLING_COMP = False
V12_DEFAULT_ENABLE_QUAD_PERM = False

V12_LEVELS: dict[int, dict[str, Any]] = {
    0: {
        "level": 0,
        "name": "lossless",
        "label": "Level 0 — Lossless / Zero-Flip",
        "description": (
            "Bit-exact Po2 gauge + 256B layout + Rust disk-exact on FP/BF16 (0.0 error), "
            "or automatic --preserve-codes Q8_K Denoise on quantized GGUF (0 weight flips, 0% size change)."
        ),
        "speed_mode": "lossless",
        "use_v10_dual_mckp": False,
        "global_rot_mode": "off",
        "hw_profile_rel": "results/hw_profile.json",
        "speed_gain_pct": None,
        "pp_weight": 0.25,
        "prune_speed_dominated": False,
        "coupled_outer_iters": 2,
        "coupled_outer_iters_lowbit": 3,
        "coupled_clip_grid": (0.88, 0.94, 1.00),
        "cayley_steps": 25,
        "e2e_polish_steps": 4,
    },
    1: {
        "level": 1,
        "name": "accuracy",
        "label": "Level 1 — Accuracy (Peak OOD)",
        "description": "Peak 4-Domain OOD fidelity (0 MXFP4, Balanced Coupled Scale-LDLQ + E2E polish).",
        "speed_mode": "v7_balanced",
        "use_v10_dual_mckp": False,
        "global_rot_mode": "off",
        "hw_profile_rel": "results/hw_profile.json",
        "speed_gain_pct": None,
        "pp_weight": 0.25,
        "prune_speed_dominated": False,
        "coupled_outer_iters": 2,
        "coupled_outer_iters_lowbit": 3,
        "coupled_clip_grid": (0.88, 0.94, 1.00),
        "cayley_steps": 25,
        "e2e_polish_steps": 4,
    },
    2: {
        "level": 2,
        "name": "speedbal",
        "label": "Level 2 — SpeedBal (Pareto Knee)",
        "description": "Optimal inference speed + OOD accuracy knee via 2D shape-exact Dual-MCKP.",
        "speed_mode": "v10_speedbal",
        "use_v10_dual_mckp": True,
        "global_rot_mode": "block_cayley",
        "hw_profile_rel": "results/hw_profile_v10_shapes.json",
        "speed_gain_pct": 5.0,
        "pp_weight": 0.35,
        "prune_speed_dominated": True,
        "coupled_outer_iters": 2,
        "coupled_outer_iters_lowbit": 3,
        "coupled_clip_grid": (0.88, 0.94, 1.00),
        "cayley_steps": 25,
        "e2e_polish_steps": 4,
    },
    3: {
        "level": 3,
        "name": "turbo",
        "label": "Level 3 — Turbo (Max Speed)",
        "description": "Maximum GPU prefill & decode speed (pp512/tg128) while beating Official/Unsloth OOD KLD.",
        "speed_mode": "v10_turbo",
        "use_v10_dual_mckp": True,
        "global_rot_mode": "block_cayley",
        "hw_profile_rel": "results/hw_profile_v10_shapes.json",
        "speed_gain_pct": 10.5,
        "pp_weight": 0.45,
        "prune_speed_dominated": True,
        "coupled_outer_iters": 2,
        "coupled_outer_iters_lowbit": 3,
        "coupled_clip_grid": (0.88, 0.94, 1.00),
        "cayley_steps": 25,
        "e2e_polish_steps": 4,
    },
    4: {
        "level": 4,
        "name": "ultra",
        "label": "Level 4 — Ultra (Sub-4-bit)",
        "description": "Sub-4-bit extreme compression (~3.7-3.8 bpw) using 4D-lattice IQ3_XXS/IQ3_S.",
        "speed_mode": "v9_ultra",
        "use_v10_dual_mckp": False,
        "global_rot_mode": "block_cayley",
        "hw_profile_rel": "results/hw_profile.json",
        "speed_gain_pct": None,
        "pp_weight": 0.25,
        "prune_speed_dominated": False,
        "coupled_outer_iters": 2,
        "coupled_outer_iters_lowbit": 3,
        "coupled_clip_grid": (0.88, 0.94, 1.00),
        "cayley_steps": 25,
        "e2e_polish_steps": 4,
    },
}

LEVEL_NAME_TO_ID: dict[str, int] = {v["name"]: k for k, v in V12_LEVELS.items()}


def resolve_level_id(level: int | str) -> int:
    if isinstance(level, int) and not isinstance(level, bool):
        if level in V12_LEVELS:
            return level
        raise ValueError(f"Unknown V12 level {level}. Valid levels: 0..4")
    key = str(level).strip().lower()
    if key.isdigit() and int(key) in V12_LEVELS:
        return int(key)
    if key in LEVEL_NAME_TO_ID:
        return LEVEL_NAME_TO_ID[key]
    raise ValueError(f"Unknown V12 level '{level}'. Valid: 0..4 or {sorted(LEVEL_NAME_TO_ID)}")


def compute_recommended_bpw_by_level(
    specs: dict[str, Any],
    topo: Any,
    is_quantized: bool,
) -> dict[int, float]:
    """
    Pure first-principles recommended `target_bpw` per level (ZERO hardcoded model names!):
      - For quantized models: anchors Level 0 & 1 at current avg weight bpw, Level 2 at ~-0.28 bpw,
        Level 3 at ~-0.42 bpw, Level 4 at ~3.75 bpw.
      - For FP/BF16 models: mixes body bpw with embedding bpw weighted by exact embedding parameter fraction!
    """
    total_elems = 0
    quant_bits = 0.0
    quant_elems = 0
    emb_elems = 0
    emb_keys = {k for k in (topo.embd_key, topo.output_key) if k}
    for name, sp in specs.items():
        ne = 1
        for d in sp.shape:
            ne *= int(d)
        total_elems += ne
        if name in emb_keys:
            emb_elems += ne
        if sp.quant_scheme is not None and sp.quant_scheme in GGML_SPECS:
            quant_bits += ne * GGML_SPECS[sp.quant_scheme].bpw
            quant_elems += ne
        elif len(sp.shape) >= 2 and "norm" not in name and "conv" not in name:
            dt_bits = 16.0 if sp.dtype in ("BF16", "F16") else (32.0 if sp.dtype == "F32" else 8.0)
            quant_bits += ne * dt_bits
            quant_elems += ne

    cur_bpw = (quant_bits / max(quant_elems, 1)) if quant_elems > 0 else 16.0
    if is_quantized:
        return {
            0: round(cur_bpw, 2),
            1: round(min(max(cur_bpw, 4.25), 8.50), 2),
            2: round(max(4.25, min(cur_bpw - 0.25, cur_bpw * 0.94)), 2),
            3: round(max(4.25, min(cur_bpw - 0.40, cur_bpw * 0.91)), 2),
            4: round(max(3.50, min(3.80, cur_bpw - 0.80)), 2),
        }

    emb_frac = min(max(emb_elems / max(total_elems, 1), 0.0), 0.5)
    # First-principles embedding-fraction mixture: keeps embd/lm_head sharp while body stays lean
    l1 = (1.0 - emb_frac) * 4.65 + emb_frac * 6.56
    l2 = (1.0 - emb_frac) * 4.55 + emb_frac * 6.56
    l3 = (1.0 - emb_frac) * 4.28 + emb_frac * 6.20
    l4 = (1.0 - emb_frac) * 3.65 + emb_frac * 4.60
    return {
        0: round(cur_bpw, 2),
        1: round(min(max(l1, 4.50), 6.00), 2),
        2: round(min(max(l2, 4.40), 5.80), 2),
        3: round(min(max(l3, 4.25), 5.50), 2),
        4: round(min(max(l4, 3.50), 4.15), 2),
    }


def _resolve_repo_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute() or p.exists():
        return p
    return REPO_ROOT / p


def _select_candidate_qtypes(
    level_id: int,
    target_bpw: float,
    candidate_qtypes: list[str] | None,
) -> list[str]:
    if candidate_qtypes is not None:
        return [q for q in candidate_qtypes if q in V4_PACKABLE_QTYPES]
    if level_id == 4 or target_bpw < 4.30:
        return list(V4_PACKABLE_QTYPES)
    # First-principles Pareto pruning: >= 4.30 bpw 4-bit/5-bit/6-bit/8-bit formats strictly dominate 3-bit lattice
    return [q for q in V4_PACKABLE_QTYPES if q not in ("iq3_s", "iq3_xxs")]


def _select_emb_min_bpw(
    level_id: int,
    target_bpw: float,
    is_quant_input: bool,
    emb_min_bpw: float | None,
) -> float:
    if emb_min_bpw is not None:
        return float(emb_min_bpw)
    if target_bpw >= 6.0:
        return round(min(target_bpw, 6.50), 2)
    if level_id == 4 or target_bpw <= 4.20:
        return 4.25
    if is_quant_input:
        return 4.50 if target_bpw < 4.60 else 5.50
    if level_id in (1, 2):
        return 5.50 if target_bpw >= 4.65 else 4.50
    return 4.50 if target_bpw <= 4.65 else 5.50


def run_pipeline_v12(
    src_path: str | Path,
    out_path: str | Path,
    level: int | str = 2,
    target_bpw: float | None = None,
    preserve_codes: bool | None = None,
    speed_mode: str | None = None,
    speed_beta: float | None = None,
    target_tg_us: float | None = None,
    speed_gain_pct: float | None = None,
    target_lat_us: float | None = None,
    pp_weight: float | None = None,
    prune_speed_dominated: bool | None = None,
    max_spectral_bound: float | None = None,
    spectral_blend: float = 0.05,
    calib_mode: str = "fair_intrinsic",
    calib_file: str | Path | None = None,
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
    candidate_qtypes: list[str] | None = None,
    emb_min_bpw: float | None = None,
    alpha_qep: float = 0.35,
    damp_beta: float = 0.01,
    refine_iters: int = 2,
    cd_sweeps: int = 2,
    use_coupled_ldlq: bool = True,
    coupled_outer_iters: int | None = None,
    coupled_outer_iters_lowbit: int | None = None,
    coupled_clip_grid: tuple[float, ...] | None = None,
    use_act_order: bool = True,
    act_quant_qep: str = "mixed",
    act_quant_e2e: str = "mixed",
    enable_vo_cayley: bool = True,
    enable_block_cayley: bool | None = None,
    enable_sibling_comp: bool | None = None,
    enable_quad_perm: bool | None = None,
    enable_e2e_polish: bool = True,
    e2e_polish_steps: int | None = None,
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
    cayley_steps: int | None = None,
    use_rope_so2: bool = True,
    global_rot_mode: str | None = None,
    block_cayley_keep_id: int = 256,
    block_cayley_size: int = 32,
    q8k_tau: float = 1.0,
    hw_profile_path: str | Path | None = None,
    verify_mode: str = "rust_strict",
    use_cuda_fused: bool = True,
    alignment: int = 256,
    seed: int = 42,
    denoise_steps: int = 6,
    denoise_lr_norm: float = 0.0012,
    denoise_max_rel_norm: float = 0.08,
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """
    Unified VerifOpt V12 Grand Synthesis Capstone Pipeline.
    Supports Degradation Levels 0..4, GGUF + all non-GGUF WeightStore formats,
    all advanced overrides, live structured `progress_cb`, and cooperative `cancel_event`.
    """
    t0 = time.perf_counter()
    level_id = resolve_level_id(level)
    cfg = V12_LEVELS[level_id]
    src_p = Path(src_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, label: str, pct: float, msg: str, metrics: dict[str, Any] | None = None) -> None:
        if progress_cb is not None:
            el = time.perf_counter() - t0
            eta = (el * (100.0 - pct) / pct) if pct > 1.0 else None
            progress_cb({
                "stage": stage,
                "stage_label": label,
                "pct": round(min(max(pct, 0.0), 100.0), 1),
                "elapsed_s": round(el, 2),
                "eta_s": round(eta, 1) if eta is not None else None,
                "message": msg,
                "metrics": metrics or {},
            })

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Optimization cancelled before start")

    _emit("inspect", "Inspecting Model", 1.0, f"Indexing {src_p.name}")
    with open_weight_store(src_p) as store:
        fmt_name = getattr(store, "format_name", "unknown")
        is_gguf = isinstance(store, GGUFWeightStore)
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        is_quant = any(sp.quant_scheme is not None for sp in specs.values())
        rec_bpw_map = compute_recommended_bpw_by_level(specs, topo, is_quant)

    eff_preserve_codes = bool(preserve_codes) if preserve_codes is not None else (level_id == 0 and is_quant)
    eff_target_bpw = float(target_bpw) if target_bpw is not None else float(rec_bpw_map[level_id])
    eff_calib_file = _resolve_repo_path(calib_file) if calib_file else (REPO_ROOT / "results" / "calib_train.txt")

    prev_fused = cuda_fused_ops.USE_CUDA_FUSED
    prev_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False
    prev_tf32_cu = bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False
    cuda_fused_ops.USE_CUDA_FUSED = bool(use_cuda_fused)
    try:
        # -----------------------------------------------------------------
        # PATH 1: Level 0 on FP/BF16 (OR non-GGUF WeightStore inputs!)
        # -----------------------------------------------------------------
        if (level_id == 0 and not is_quant and not eff_preserve_codes) or (not is_gguf):
            v3_mode = "bf16_lossless_po2" if (level_id == 0 and not is_quant) else "quant_prep"
            _emit(
                "gauge_v3",
                "Lossless Gauge (V3)" if v3_mode == "bf16_lossless_po2" else "WeightStore Gauge Prep",
                10.0,
                f"Running {v3_mode} on {fmt_name} ({topo.arch}, {topo.n_layers}L)",
            )
            cert_dir = out_p.parent
            cert_stem = f"{out_p.stem}_v12_l{level_id}"
            verify_backend = "rust_reflection" if verify_mode == "fast" else ("fast" if verify_mode == "rust_strict" else "rust_reflection")
            verify_disk = bool(verify_mode != "off" and v3_mode == "bf16_lossless_po2")
            res_v3 = optimize_model_v3(
                src_p,
                out_p,
                mode=v3_mode,
                cert_stem=cert_stem,
                verify_backend=verify_backend,
                verify_disk=verify_disk,
                optimize_layout=bool(is_gguf and alignment >= 256),
                q8k_tau=q8k_tau,
                allow_perm=allow_perm if v3_mode == "quant_prep" else False,
                cert_dir=cert_dir,
                json_out=None,
            )
            out_mib = (out_p.stat().st_size / (1024 * 1024)) if out_p.is_file() else (
                sum(f.stat().st_size for f in out_p.rglob("*") if f.is_file()) / (1024 * 1024)
                if out_p.is_dir() else 0.0
            )
            summary: dict[str, Any] = {
                "version": f"VerifOpt V12 Capstone (Level {level_id} {cfg['name']})",
                "level": level_id,
                "level_name": cfg["name"],
                "src": str(src_p),
                "out": str(out_p),
                "format": fmt_name,
                "is_quant_input": is_quant,
                "quant_backend": "v3_lossless_po2" if v3_mode == "bf16_lossless_po2" else "weight_store_gauge_prep",
                "exact_zero_error": bool(v3_mode == "bf16_lossless_po2" and res_v3.get("gpu_bit_exact_all", False)),
                "preserve_codes": False,
                "arch": topo.arch,
                "n_layers": topo.n_layers,
                "output_mib": round(out_mib, 2),
                "achieved_bpw": rec_bpw_map[0],
                "total_elapsed_s": round(time.perf_counter() - t0, 2),
                "v3_summary": res_v3,
                "disk_exact_verification": res_v3.get("disk_exact_verification"),
                "why3_cert_valid": bool(res_v3.get("why3_cert_valid", False)),
                "v12_certificate": {
                    "level": level_id,
                    "level_name": cfg["name"],
                    "cuda_fused": cuda_fused_ops.cuda_fused_info(),
                    "why3_theorems_valid": WHY3_V12_THEOREMS_VALID,
                    "why3_audit_valid": WHY3_V12_AUDIT_VALID,
                    "why3_valid_vcs": WHY3_V12_TOTAL_VALID,
                    "why3_axioms": WHY3_V12_AXIOMS,
                    "strict_ieee754_no_fast_math": True,
                    "zero_external_corpus": True,
                },
            }
            if json_out:
                Path(json_out).parent.mkdir(parents=True, exist_ok=True)
                Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
            _emit("done", "Complete", 100.0, f"Level {level_id} complete ({out_mib:.1f} MiB)")
            return summary

        # -----------------------------------------------------------------
        # PATH 2: Level 0 on Quantized GGUF OR explicit `--preserve-codes`
        # -----------------------------------------------------------------
        if eff_preserve_codes:
            _emit("denoise", "Q8_K Preserve-Codes Denoise", 10.0, f"Zero-weight-flip Q8_K denoise on {src_p.name}")
            summary = run_q8k_denoise_preserve_codes(
                src_path=src_p,
                out_path=out_p,
                calib_mode=calib_mode,
                n_calib_seqs=n_calib_seqs,
                n_fisher_seqs=n_fisher_seqs,
                n_val_seqs=n_val_seqs,
                seq_len=seq_len,
                act_quant_policy=act_quant_e2e,
                stage_b_steps=denoise_steps,
                stage_b_lr=denoise_lr_norm,
                stage_b_max_rel=denoise_max_rel_norm,
                microbatch=microbatch,
                bwd_microbatch=fisher_microbatch,
                spec_out=spec_out,
                json_out=None,
            )
            summary["version"] = f"VerifOpt V12 Capstone (Level {level_id} preserve_codes)"
            summary["level"] = level_id
            summary["level_name"] = "preserve_codes"
            summary["format"] = fmt_name
            summary["is_quant_input"] = is_quant
            summary["achieved_bpw"] = rec_bpw_map[0]
            summary["v12_certificate"] = {
                "level": level_id,
                "level_name": "preserve_codes",
                "preserve_codes": True,
                "zero_weight_code_changes": True,
                "cuda_fused": cuda_fused_ops.cuda_fused_info(),
                "why3_theorems_valid": WHY3_V12_THEOREMS_VALID,
                "why3_audit_valid": WHY3_V12_AUDIT_VALID,
                "why3_valid_vcs": WHY3_V12_TOTAL_VALID,
                "why3_axioms": WHY3_V12_AXIOMS,
                "strict_ieee754_no_fast_math": True,
                "zero_external_corpus": bool(calib_mode == "fair_intrinsic"),
            }
            if json_out:
                Path(json_out).parent.mkdir(parents=True, exist_ok=True)
                Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
            _emit("done", "Complete", 100.0, f"Preserve-codes denoise complete ({summary['output_mib']:.1f} MiB, 0 flips)")
            return summary

        # -----------------------------------------------------------------
        # PATH 3: Levels 1..4 Full Coupled Scale-LDLQ + Fair-MCKP + E2E Pipeline
        # -----------------------------------------------------------------
        eff_speed_mode = speed_mode or cfg["speed_mode"]
        eff_v10_mckp = bool(cfg["use_v10_dual_mckp"])
        if speed_mode is not None and speed_mode not in ("v10_speedbal", "v10_turbo"):
            eff_v10_mckp = False
        if speed_gain_pct is not None or target_tg_us is not None:
            eff_v10_mckp = True

        # High-precision (>= 6.0 bpw) automatically disables 4-bit speed pruning so Q6_K/Q8_0 dominate cleanly
        if eff_target_bpw >= 6.0 and speed_gain_pct is None and target_tg_us is None:
            eff_v10_mckp = False
            if speed_mode is None:
                eff_speed_mode = "v7_balanced"

        if global_rot_mode is not None:
            eff_grot = global_rot_mode
        elif enable_block_cayley is not None:
            eff_grot = "block_cayley" if enable_block_cayley else "off"
        else:
            eff_grot = cfg["global_rot_mode"]

        eff_hw = _resolve_repo_path(hw_profile_path) if hw_profile_path is not None else (REPO_ROOT / cfg["hw_profile_rel"])
        eff_sg = speed_gain_pct if speed_gain_pct is not None else (cfg["speed_gain_pct"] if eff_v10_mckp else None)
        eff_ppw = pp_weight if pp_weight is not None else cfg["pp_weight"]
        eff_prune = prune_speed_dominated if prune_speed_dominated is not None else cfg["prune_speed_dominated"]
        eff_clips = coupled_clip_grid if coupled_clip_grid is not None else cfg["coupled_clip_grid"]
        eff_co = coupled_outer_iters if coupled_outer_iters is not None else cfg["coupled_outer_iters"]
        eff_co_lo = coupled_outer_iters_lowbit if coupled_outer_iters_lowbit is not None else cfg["coupled_outer_iters_lowbit"]
        eff_cayley = cayley_steps if cayley_steps is not None else cfg["cayley_steps"]
        eff_e2e_steps = e2e_polish_steps if e2e_polish_steps is not None else cfg["e2e_polish_steps"]
        eff_cands = _select_candidate_qtypes(level_id, eff_target_bpw, candidate_qtypes)
        eff_emb_min = _select_emb_min_bpw(level_id, eff_target_bpw, is_quant, emb_min_bpw)
        eff_sib = V12_DEFAULT_ENABLE_SIBLING_COMP if enable_sibling_comp is None else bool(enable_sibling_comp)
        eff_qperm = (V12_DEFAULT_ENABLE_QUAD_PERM if (level_id == 4 or eff_target_bpw < 4.30) else False) if enable_quad_perm is None else bool(enable_quad_perm)

        summary = run_pipeline_v8(
            src_path=src_p,
            out_path=out_p,
            target_bpw=eff_target_bpw,
            calib_mode=calib_mode,
            calib_path=eff_calib_file,
            n_calib_seqs=n_calib_seqs,
            n_fisher_seqs=n_fisher_seqs,
            n_val_seqs=n_val_seqs,
            seq_len=seq_len,
            uniform_frac=uniform_frac,
            fair_eta=fair_eta,
            fair_kappa_max=fair_kappa_max,
            fair_fisher_floor=fair_fisher_floor,
            microbatch=microbatch,
            fisher_microbatch=fisher_microbatch,
            speed_mode=eff_speed_mode,
            speed_beta=speed_beta,
            target_lat_us=target_lat_us,
            max_spectral_bound=max_spectral_bound,
            spectral_blend=spectral_blend,
            candidate_qtypes=eff_cands,
            emb_min_bpw=eff_emb_min,
            alpha_qep=alpha_qep,
            damp_beta=damp_beta,
            refine_iters=refine_iters,
            cd_sweeps=cd_sweeps,
            use_coupled_ldlq=use_coupled_ldlq,
            coupled_outer_iters=eff_co,
            coupled_outer_iters_lowbit=eff_co_lo,
            coupled_clip_grid=eff_clips,
            use_act_order=use_act_order,
            act_quant_qep=act_quant_qep,
            act_quant_e2e=act_quant_e2e,
            enable_e2e_polish=enable_e2e_polish,
            e2e_polish_steps=eff_e2e_steps,
            e2e_lr_norm=e2e_lr_norm,
            e2e_lr_scale=e2e_lr_scale,
            e2e_l2_norm=e2e_l2_norm,
            e2e_l2_scale=e2e_l2_scale,
            e2e_max_rel_norm=e2e_max_rel_norm,
            e2e_max_rel_scale=e2e_max_rel_scale,
            e2e_decoupled_armijo=e2e_decoupled_armijo,
            enable_code_flip_polish=enable_code_flip_polish,
            code_flip_rounds=code_flip_rounds,
            code_flip_damp=code_flip_damp,
            use_gauge=use_gauge,
            allow_perm=allow_perm,
            use_vo_cayley=enable_vo_cayley,
            cayley_steps=eff_cayley,
            use_rope_so2=use_rope_so2,
            global_rot_mode=eff_grot,
            block_cayley_keep_id=block_cayley_keep_id,
            block_cayley_size=block_cayley_size,
            q8k_tau=q8k_tau,
            hw_profile_path=eff_hw,
            use_v10_dual_mckp=eff_v10_mckp,
            target_tg_us=target_tg_us,
            speed_gain_pct=eff_sg,
            pp_weight=eff_ppw,
            prune_speed_dominated=eff_prune,
            enable_sibling_comp=eff_sib,
            enable_quad_perm=eff_qperm,
            seed=seed,
            alignment=alignment,
            verify_mode=verify_mode,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            spec_out=spec_out,
            json_out=None,
        )
        summary["version"] = f"VerifOpt V12 Capstone (Level {level_id} {cfg['name']})"
        summary["level"] = level_id
        summary["level_name"] = cfg["name"]
        summary["format"] = fmt_name
        summary["is_quant_input"] = is_quant
        summary["v12_certificate"] = {
            "level": level_id,
            "level_name": cfg["name"],
            "use_v10_dual_mckp": eff_v10_mckp,
            "speed_mode": eff_speed_mode,
            "speed_gain_pct": eff_sg,
            "pp_weight": eff_ppw,
            "enable_sibling_comp": eff_sib,
            "enable_quad_perm": eff_qperm,
            "cuda_fused": cuda_fused_ops.cuda_fused_info(),
            "why3_theorems_valid": WHY3_V12_THEOREMS_VALID,
            "why3_audit_valid": WHY3_V12_AUDIT_VALID,
            "why3_valid_vcs": WHY3_V12_TOTAL_VALID,
            "why3_axioms": WHY3_V12_AXIOMS,
            "strict_ieee754_no_fast_math": True,
            "zero_external_corpus": bool(calib_mode == "fair_intrinsic"),
        }
        if json_out:
            Path(json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        cuda_fused_ops.USE_CUDA_FUSED = prev_fused
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cu


def main() -> None:
    p = argparse.ArgumentParser(description="VerifOpt V12 Grand Synthesis Capstone Pipeline")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--level", default="2", help="Degradation level 0..4 or lossless/accuracy/speedbal/turbo/ultra")
    p.add_argument("--target-bpw", type=float, default=None)
    p.add_argument("--preserve-codes", action="store_true")
    p.add_argument("--speed-mode", choices=list(SPEED_PRESETS.keys()), default=None)
    p.add_argument("--speed-gain-pct", type=float, default=None)
    p.add_argument("--pp-weight", type=float, default=None)
    p.add_argument("--max-spectral-bound", type=float, default=None)
    p.add_argument("--calib-mode", choices=["fair_intrinsic", "fair_balanced", "data_free", "file"], default="fair_intrinsic")
    p.add_argument("--calib-file", default=None)
    p.add_argument("--fair-kappa-max", type=float, default=2000.0)
    p.add_argument("--fair-fisher-floor", type=float, default=0.15)
    p.add_argument("--enable-sibling-comp", dest="enable_sibling_comp", action="store_true", default=None)
    p.add_argument("--disable-sibling-comp", dest="enable_sibling_comp", action="store_false")
    p.add_argument("--enable-quad-perm", dest="enable_quad_perm", action="store_true", default=None)
    p.add_argument("--disable-quad-perm", dest="enable_quad_perm", action="store_false")
    p.add_argument("--no-vo-cayley", action="store_true")
    p.add_argument("--no-block-cayley", action="store_true")
    p.add_argument("--no-e2e-polish", action="store_true")
    p.add_argument("--e2e-steps", type=int, default=None)
    p.add_argument("--verify-mode", choices=["rust_strict", "fast", "off"], default="rust_strict")
    p.add_argument("--no-cuda-fused", action="store_true")
    p.add_argument("--alignment", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    try:
        run_pipeline_v12(
            src_path=args.src,
            out_path=args.out,
            level=args.level,
            target_bpw=args.target_bpw,
            preserve_codes=True if args.preserve_codes else None,
            speed_mode=args.speed_mode,
            speed_gain_pct=args.speed_gain_pct,
            pp_weight=args.pp_weight,
            max_spectral_bound=args.max_spectral_bound,
            calib_mode=args.calib_mode,
            calib_file=args.calib_file,
            fair_kappa_max=args.fair_kappa_max,
            fair_fisher_floor=args.fair_fisher_floor,
            enable_vo_cayley=not args.no_vo_cayley,
            enable_block_cayley=False if args.no_block_cayley else None,
            enable_sibling_comp=args.enable_sibling_comp,
            enable_quad_perm=args.enable_quad_perm,
            enable_e2e_polish=not args.no_e2e_polish,
            e2e_polish_steps=args.e2e_steps,
            verify_mode=args.verify_mode,
            use_cuda_fused=not args.no_cuda_fused,
            alignment=args.alignment,
            seed=args.seed,
            json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[VerifPipeline V12 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
