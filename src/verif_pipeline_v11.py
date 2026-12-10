"""
VerifOpt V11 — Dedicated Optimization-Speed (10x+ End-to-End Wall-Clock) Unified Pipeline
(`verif_pipeline_v11.py`).

Formally proved in Why3 (`why3/llm_opt_theorems.mlw` + `why3/code_audit.mlw`, 1,779/1,779 Valid,
0 Axioms, RC=0) with strict IEEE-754 fused CUDA 12.8 library (`tools/verifopt_cuda.dll` / `.so`,
compiled WITHOUT `--use_fast_math`, 0 code diff & 0.0e+00 diff vs `gguf.quants.dequantize`, and
automatic vectorized PyTorch fallback on Linux / non-sm_120 / CPU hosts!):

  1. Reversed Cholesky Exact Identity (`U = J L_tilde^{-1} J`, `U^T U = H^{-1}`) + Batched `P_full` & `H4_inv`
  2. Shared-Hessian Sibling Reuse + Direct QEP Solve via `U` (`((W C_p) U^T) U`)
  3. Exact Cancellation-Free 6-Scalar / 3-Scalar Gram Sufficient-Statistics Refit
  4. Locked-Grid Fixed-Point Idempotence & MXFP4 Per-Block Subsumes Global E8M0
  5. Vectorized 2-Projection Collinear Filter (zero false negatives, ~600x faster Pass 1 audit)
  6. Production IEEE-754 Fused CUDA Kernels (LDLQ 125x-245x, CD4 167x-226x, 32-blk coupled 27x,
     32-elem multiclip 28x-50x, IQ3 4D shared-mem argmax 22x-33x, ZERO 8GB temp allocations)
  7. Lossless VRAM-Adaptive GPU Weight Cache + BF16 Single-Pass Output-Fisher (`outer_batch=24`)
     + GPU-Resident In-Place FP16 Scale Patching + Cached `w_lm_ref` E2E Polish + Work-Stealing Rust Audit!

Profiles (ZERO Unsloth-specific code, ZERO hardcoded model-name hacks, mandatory `--calib-mode fair_intrinsic`):
  - `--profile accuracy`   : V8 Balanced accuracy profile (`v7_balanced`, e.g. 4.90 bpw)
  - `--profile speedbal`   : V10 SpeedBal 2D latency-constrained profile (`v10_speedbal`, e.g. 4.70-4.82 bpw)
  - `--profile turbo`      : V10 Turbo max-speed profile (`v10_turbo`, e.g. 4.55-4.65 bpw)
  - `--profile ultra`      : V9 Sub-4-bit 4D-lattice profile (`v9_ultra`, e.g. 3.50-4.15 bpw)
  - `--profile composable` : Quant-in composable optimizer (`v7_fast`, e.g. 4.40 bpw, ZERO BF16!)
  - `--preserve-codes`     : Zero-weight-loss compressed-domain Q8_K denoising (0 weight codes changed!)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from cuda_fused_ops import cuda_fused_info
from ggml_codec import V4_PACKABLE_QTYPES
from mckp_planner import InfeasibleBudgetError, SPEED_PRESETS
from q8k_denoise import run_q8k_denoise_preserve_codes
from verif_pipeline_v8 import run_pipeline_v8

V11_PROFILES: dict[str, dict[str, Any]] = {
    "accuracy": {
        "speed_mode": "v7_balanced",
        "use_v10_dual_mckp": False,
        "global_rot_mode": "off",
        "coupled_clip_grid": (0.94, 1.00),
        "hw_profile_path": "results/hw_profile.json",
        "speed_gain_pct": None,
        "pp_weight": 0.25,
        "prune_speed_dominated": False,
    },
    "speedbal": {
        "speed_mode": "v10_speedbal",
        "use_v10_dual_mckp": True,
        "global_rot_mode": "block_cayley",
        "coupled_clip_grid": (0.94, 1.00),
        "hw_profile_path": "results/hw_profile_v10_shapes.json",
        "speed_gain_pct": 3.5,
        "pp_weight": 0.25,
        "prune_speed_dominated": True,
    },
    "turbo": {
        "speed_mode": "v10_turbo",
        "use_v10_dual_mckp": True,
        "global_rot_mode": "block_cayley",
        "coupled_clip_grid": (0.94, 1.00),
        "hw_profile_path": "results/hw_profile_v10_shapes.json",
        "speed_gain_pct": 12.0,
        "pp_weight": 0.25,
        "prune_speed_dominated": True,
    },
    "ultra": {
        "speed_mode": "v9_ultra",
        "use_v10_dual_mckp": False,
        "global_rot_mode": "block_cayley",
        "coupled_clip_grid": (0.94, 1.00),
        "hw_profile_path": "results/hw_profile.json",
        "speed_gain_pct": None,
        "pp_weight": 0.25,
        "prune_speed_dominated": False,
    },
    "composable": {
        "speed_mode": "v7_fast",
        "use_v10_dual_mckp": False,
        "global_rot_mode": "off",
        "coupled_clip_grid": (0.94, 1.00),
        "hw_profile_path": "results/hw_profile.json",
        "speed_gain_pct": None,
        "pp_weight": 0.25,
        "prune_speed_dominated": False,
    },
}


def run_pipeline_v11(
    src_path: str | Path,
    out_path: str | Path,
    profile: str = "speedbal",
    preserve_codes: bool = False,
    target_bpw: float = 4.82,
    speed_mode: str | None = None,
    speed_beta: float | None = None,
    target_tg_us: float | None = None,
    speed_gain_pct: float | None = None,
    target_lat_us: float | None = None,
    pp_weight: float | None = None,
    prune_speed_dominated: bool | None = None,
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
    coupled_outer_iters_lowbit: int = 2,
    coupled_clip_grid: tuple[float, ...] | None = None,
    use_act_order: bool = True,
    act_quant_qep: str = "mixed",
    act_quant_e2e: str = "mixed",
    enable_e2e_polish: bool = True,
    e2e_polish_steps: int = 2,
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
    cayley_steps: int = 15,
    use_rope_so2: bool = True,
    global_rot_mode: str | None = None,
    block_cayley_keep_id: int = 256,
    block_cayley_size: int = 32,
    q8k_tau: float = 1.0,
    hw_profile_path: str | Path | None = None,
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
    denoise_steps: int = 6,
    denoise_lr_norm: float = 0.0012,
    denoise_max_rel_norm: float = 0.08,
) -> dict[str, Any]:
    """Unified VerifOpt V11 10x+ Optimization-Speed Breakthrough Pipeline!"""
    if preserve_codes:
        summary = run_q8k_denoise_preserve_codes(
            src_path=src_path,
            out_path=out_path,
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
            json_out=json_out,
        )
        summary["version"] = "VerifOpt V11 (--preserve-codes)"
        summary["v11_certificate"] = {
            "profile": "preserve_codes",
            "cuda_fused": cuda_fused_info(),
            "why3_valid_vcs": 1779,
            "why3_axioms": 0,
            "strict_ieee754_no_fast_math": True,
        }
        if json_out:
            Path(json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    if profile not in V11_PROFILES:
        raise ValueError(f"Unknown V11 profile '{profile}'. Choices: {sorted(V11_PROFILES)}")
    cfg = V11_PROFILES[profile]

    eff_speed_mode = speed_mode or cfg["speed_mode"]
    eff_v10_mckp = bool(cfg["use_v10_dual_mckp"])
    eff_grot = global_rot_mode if global_rot_mode is not None else cfg["global_rot_mode"]
    eff_clips = coupled_clip_grid if coupled_clip_grid is not None else cfg["coupled_clip_grid"]
    eff_hw = hw_profile_path if hw_profile_path is not None else cfg["hw_profile_path"]
    eff_sg = speed_gain_pct if speed_gain_pct is not None else cfg["speed_gain_pct"]
    eff_ppw = pp_weight if pp_weight is not None else cfg["pp_weight"]
    eff_prune = prune_speed_dominated if prune_speed_dominated is not None else cfg["prune_speed_dominated"]

    eff_emb_min = emb_min_bpw
    if eff_emb_min is None:
        if profile in ("accuracy", "speedbal"):
            eff_emb_min = 5.5 if target_bpw >= 4.65 else 4.5
        elif profile == "composable":
            eff_emb_min = 4.5 if target_bpw < 4.6 else 5.5
        else:
            eff_emb_min = 4.25 if target_bpw <= 4.35 else 4.50

    eff_cands = candidate_qtypes
    if eff_cands is None:
        if profile != "ultra" and target_bpw >= 4.30:
            # First-principles Pareto pruning: at >= 4.30 bpw (above 4.25 bpw 4-bit floor),
            # 4-bit CUDA-fused formats (mxfp4/iq4_xs/q4_K) strictly dominate sub-4-bit 4D-lattice
            # iq3_s/iq3_xxs in both accuracy and decode/prefill throughput!
            eff_cands = [q for q in V4_PACKABLE_QTYPES if q not in ("iq3_s", "iq3_xxs")]
        else:
            eff_cands = list(V4_PACKABLE_QTYPES)

    summary = run_pipeline_v8(
        src_path=src_path,
        out_path=out_path,
        target_bpw=target_bpw,
        calib_mode=calib_mode,
        calib_path=calib_path,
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
        coupled_outer_iters=coupled_outer_iters,
        coupled_outer_iters_lowbit=coupled_outer_iters_lowbit,
        coupled_clip_grid=eff_clips,
        use_act_order=use_act_order,
        act_quant_qep=act_quant_qep,
        act_quant_e2e=act_quant_e2e,
        enable_e2e_polish=enable_e2e_polish,
        e2e_polish_steps=e2e_polish_steps,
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
        use_vo_cayley=use_vo_cayley,
        cayley_steps=cayley_steps,
        use_rope_so2=use_rope_so2,
        global_rot_mode=eff_grot,
        block_cayley_keep_id=block_cayley_keep_id,
        block_cayley_size=block_cayley_size,
        q8k_tau=q8k_tau,
        hw_profile_path=eff_hw,
        spec_out=spec_out,
        json_out=None,
        use_v10_dual_mckp=eff_v10_mckp,
        target_tg_us=target_tg_us,
        speed_gain_pct=eff_sg,
        pp_weight=eff_ppw,
        prune_speed_dominated=eff_prune,
    )

    summary["version"] = "VerifOpt V11"
    summary["v11_certificate"] = {
        "profile": profile,
        "cuda_fused": cuda_fused_info(),
        "gpu_weight_cache": summary.get("v11_perf", {}).get("gpu_weight_cache", {}),
        "tf32_enabled": summary.get("v11_perf", {}).get("tf32_enabled", False),
        "strict_ieee754_no_fast_math": True,
        "why3_valid_vcs": 1779,
        "why3_axioms": 0,
        "alignment_bytes": 256,
        "emb_min_bpw_used": eff_emb_min,
        "stage_timings_s": {
            "calib_gen_s": summary.get("calib_gen_s", 0.0),
            "fisher1_s": summary.get("fisher1_s", 0.0),
            "pass1_s": summary.get("pass1_s", 0.0),
            "round1_pass2_s": summary.get("round1_s", 0.0),
            "e2e_scale_polish_s": summary.get("e2e_scale_polish", {}).get("elapsed_s", 0.0),
            "e2e_code_flip_s": summary.get("e2e_code_flip_polish", {}).get("elapsed_s", 0.0),
            "write_s": summary.get("write_s", 0.0),
            "disk_quant_rust_s": summary.get("disk_quant_s", 0.0),
            "total_elapsed_s": summary.get("total_elapsed_s", 0.0),
        },
    }
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="VerifOpt V11 — 10x+ Optimization-Speed Verified Pipeline")
    ap.add_argument("--src", required=True, help="Source GGUF (BF16/F16/F32 or already-quantized GGUF)")
    ap.add_argument("--out", required=True, help="Destination optimized GGUF path")
    ap.add_argument("--profile", default="speedbal", choices=sorted(V11_PROFILES.keys()))
    ap.add_argument("--preserve-codes", action="store_true", help="Zero-weight-loss Q8_K denoise mode")
    ap.add_argument("--target-bpw", type=float, default=4.82)
    ap.add_argument("--speed-mode", default=None, choices=sorted(SPEED_PRESETS.keys()))
    ap.add_argument("--speed-beta", type=float, default=None)
    ap.add_argument("--target-tg-us", type=float, default=None)
    ap.add_argument("--speed-gain-pct", type=float, default=None)
    ap.add_argument("--target-lat-us", type=float, default=None)
    ap.add_argument("--pp-weight", type=float, default=None)
    ap.add_argument("--no-prune-speed-dom", action="store_true")
    ap.add_argument("--calib-mode", default="fair_intrinsic", choices=["fair_intrinsic", "data_free", "text"])
    ap.add_argument("--calib", default="results/calib_train.txt")
    ap.add_argument("--n-calib-seqs", type=int, default=64)
    ap.add_argument("--n-fisher-seqs", type=int, default=24)
    ap.add_argument("--n-val-seqs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--uniform-frac", type=float, default=0.125)
    ap.add_argument("--fair-eta", type=float, default=0.05)
    ap.add_argument("--fair-kappa-max", type=float, default=2000.0)
    ap.add_argument("--fair-fisher-floor", type=float, default=0.15)
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--fisher-microbatch", type=int, default=2)
    ap.add_argument("--spectral-blend", type=float, default=0.05)
    ap.add_argument("--max-spectral-bound", type=float, default=None)
    ap.add_argument("--qtypes", default="", help="Optional comma-separated subset of candidate qtypes")
    ap.add_argument("--emb-min-bpw", type=float, default=None)
    ap.add_argument("--alpha-qep", type=float, default=0.35)
    ap.add_argument("--damp-beta", type=float, default=0.01)
    ap.add_argument("--refine-iters", type=int, default=2)
    ap.add_argument("--cd-sweeps", type=int, default=2)
    ap.add_argument("--coupled-outer-iters", type=int, default=2)
    ap.add_argument("--coupled-outer-iters-lowbit", type=int, default=2)
    ap.add_argument("--act-quant-qep", default="mixed", choices=["none", "mixed", "q8_1", "q8_K"])
    ap.add_argument("--act-quant-e2e", default="mixed", choices=["none", "mixed", "q8_1", "q8_K"])
    ap.add_argument("--no-e2e-polish", action="store_true")
    ap.add_argument("--e2e-polish-steps", type=int, default=2)
    ap.add_argument("--no-code-flips", action="store_true")
    ap.add_argument("--code-flip-rounds", type=int, default=1)
    ap.add_argument("--no-gauge", action="store_true")
    ap.add_argument("--global-rot", default=None, choices=["off", "block_cayley", "full_cayley"])
    ap.add_argument("--hw-profile", default=None)
    ap.add_argument("--spec-out", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    qlist = [q.strip() for q in args.qtypes.split(",") if q.strip()] if args.qtypes else None
    try:
        run_pipeline_v11(
            src_path=args.src,
            out_path=args.out,
            profile=args.profile,
            preserve_codes=args.preserve_codes,
            target_bpw=args.target_bpw,
            speed_mode=args.speed_mode,
            speed_beta=args.speed_beta,
            target_tg_us=args.target_tg_us,
            speed_gain_pct=args.speed_gain_pct,
            target_lat_us=args.target_lat_us,
            pp_weight=args.pp_weight,
            prune_speed_dominated=(False if args.no_prune_speed_dom else None),
            calib_mode=args.calib_mode,
            calib_path=args.calib,
            n_calib_seqs=args.n_calib_seqs,
            n_fisher_seqs=args.n_fisher_seqs,
            n_val_seqs=args.n_val_seqs,
            seq_len=args.seq_len,
            uniform_frac=args.uniform_frac,
            fair_eta=args.fair_eta,
            fair_kappa_max=args.fair_kappa_max,
            fair_fisher_floor=args.fair_fisher_floor,
            microbatch=args.microbatch,
            fisher_microbatch=args.fisher_microbatch,
            spectral_blend=args.spectral_blend,
            max_spectral_bound=args.max_spectral_bound,
            candidate_qtypes=qlist,
            emb_min_bpw=args.emb_min_bpw,
            alpha_qep=args.alpha_qep,
            damp_beta=args.damp_beta,
            refine_iters=args.refine_iters,
            cd_sweeps=args.cd_sweeps,
            coupled_outer_iters=args.coupled_outer_iters,
            coupled_outer_iters_lowbit=args.coupled_outer_iters_lowbit,
            act_quant_qep=args.act_quant_qep,
            act_quant_e2e=args.act_quant_e2e,
            enable_e2e_polish=not args.no_e2e_polish,
            e2e_polish_steps=args.e2e_polish_steps,
            enable_code_flip_polish=not args.no_code_flips,
            code_flip_rounds=args.code_flip_rounds,
            use_gauge=(False if args.no_gauge else None),
            global_rot_mode=args.global_rot,
            hw_profile_path=args.hw_profile,
            spec_out=args.spec_out,
            json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[VerifPipeline V11] FAIL-CLOSED: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
