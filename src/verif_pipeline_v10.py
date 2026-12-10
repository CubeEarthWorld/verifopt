"""
VerifOpt V10 — Dedicated Inference Execution Speed (`tg128` + `pp512`) Breakthrough Pipeline
(`verif_pipeline_v10.py`).

Builds cleanly on V3–V9 modules (zero Unsloth-specific recipe code, zero hardcoded model-name hacks,
100% unmodified `llama.cpp` b13043 tensor layout, mandatory `--calib-mode fair_intrinsic`
zero-external-corpus default, 256B execution-order alignment, Zero-TCB Rust `--mode disk-quant`!):

  1. Shape-Exact Real-Kernel GPU Latency Profile (`hw_calibrator_v10.py` -> `results/hw_profile_v10_shapes.json`):
       5 distinct shape regimes (`small_proj`, `square_proj`, `ffn_wide_out`, `ffn_wide_in`, `giant_lm_head`)
       calibrated directly against unmodified `llama-bench.exe` CUDA kernels!
  2. Speed-Format-Targeted Accuracy Booster (`speed_format_opt.py` + `coupled_ldlq_q8k.py` + `e2e_kld_polish.py`):
       - `MXFP4` Per-32-Block E8M0 Exponent-Clipping `{e-2, e-1, e, e+1}` Coupled Scale-LDLQ + Coupled `(e_b, c_b)`
         Full-`H_eff` CD + E2E Stage 3 Boundary Code Flips (`0.0e+00` diff vs `gguf.quants.dequantize`!)
       - `Q4_0` & `IQ4_NL` 5-Point Optimal Clipping `(0.82, 0.88, 0.93, 0.97, 1.00)` + Asymmetric-Sign Coupled
         Scale-LDLQ + Coupled `(d_f16, c_b)` Full-`H_eff` CD (`0.0e+00` diff!)
       - `IQ3_XXS` Multi-Clip Sub-Block Base Fitting + 4+4 Paired-Parity Cholesky LDLQ + 8x8 H_eff CD!
  3. Exact 2D Latency-Constrained Dual-Bisection Pure Heap-MCKP (`mckp_planner.py`):
       - Solves `min E` s.t. `B <= B_max` AND `L <= L_max` via 18-step exact Lagrangian Dual-Bisection
         over positive composite cost `C(lam) = B + lam * L > 0` + Graham-scan lower convex hull
         + hard shape-exact `(Error, Latency)` dominated-type pruning + 2D Primal Swap Polish!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ggml_codec import V4_PACKABLE_QTYPES
from mckp_planner import InfeasibleBudgetError, SPEED_PRESETS
from verif_pipeline_v8 import run_pipeline_v8

DEFAULT_V10_QTYPES = list(V4_PACKABLE_QTYPES)


def run_pipeline_v10(
    src_path: str | Path,
    out_path: str | Path,
    target_bpw: float = 4.60,
    target_tg_us: float | None = None,
    speed_gain_pct: float | None = 10.0,
    target_lat_us: float | None = None,
    pp_weight: float = 0.25,
    prune_speed_dominated: bool = True,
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
    speed_mode: str = "v10_speedbal",
    speed_beta: float | None = None,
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
    coupled_clip_grid: tuple[float, ...] = (0.88, 0.94, 1.00),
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
    global_rot_mode: str = "block_cayley",
    block_cayley_keep_id: int = 256,
    block_cayley_size: int = 32,
    q8k_tau: float = 1.0,
    hw_profile_path: str | Path = "results/hw_profile_v10_shapes.json",
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """Unified VerifOpt V10 Inference-Speed Breakthrough Pipeline!"""
    eff_emb_min = emb_min_bpw
    if eff_emb_min is None:
        eff_emb_min = 4.25 if target_bpw <= 4.35 else 4.50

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
        speed_mode=speed_mode,
        speed_beta=speed_beta,
        target_lat_us=target_lat_us,
        max_spectral_bound=max_spectral_bound,
        spectral_blend=spectral_blend,
        candidate_qtypes=candidate_qtypes or DEFAULT_V10_QTYPES,
        emb_min_bpw=eff_emb_min,
        alpha_qep=alpha_qep,
        damp_beta=damp_beta,
        refine_iters=refine_iters,
        cd_sweeps=cd_sweeps,
        use_coupled_ldlq=use_coupled_ldlq,
        coupled_outer_iters=coupled_outer_iters,
        coupled_outer_iters_lowbit=coupled_outer_iters_lowbit,
        coupled_clip_grid=coupled_clip_grid,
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
        global_rot_mode=global_rot_mode,
        block_cayley_keep_id=block_cayley_keep_id,
        block_cayley_size=block_cayley_size,
        q8k_tau=q8k_tau,
        hw_profile_path=hw_profile_path,
        use_v10_dual_mckp=True,
        target_tg_us=target_tg_us,
        speed_gain_pct=speed_gain_pct,
        pp_weight=pp_weight,
        prune_speed_dominated=prune_speed_dominated,
        spec_out=spec_out,
        json_out=None,
    )
    m = summary["mckp"]
    dist = m.get("distribution", {})
    summary["version"] = "VerifOpt V10"
    summary["v10_certificate"] = {
        "hw_profile_v10_shapes": str(hw_profile_path),
        "solver": m.get("solver", "v10_dual_bisection_2d_mckp"),
        "pp_weight": pp_weight,
        "speed_gain_pct_target": speed_gain_pct,
        "target_tg_us": target_tg_us,
        "prune_speed_dominated": prune_speed_dominated,
        "n_pruned_speed_dom": m.get("n_pruned_speed_dom", 0),
        "pred_tg_speedup_vs_q4k_pct": m.get("pred_tg_speedup_vs_q4k_pct", 0.0),
        "pred_pp_speedup_vs_q4k_pct": m.get("pred_pp_speedup_vs_q4k_pct", 0.0),
        "est_tg_us": m.get("est_tg_us", 0.0),
        "est_pp_us": m.get("est_pp_us", 0.0),
        "n_mxfp4_tensors": int(dist.get("mxfp4", 0)),
        "n_iq4_nl_tensors": int(dist.get("iq4_nl", 0)),
        "n_q4_0_tensors": int(dist.get("q4_0", 0)),
        "n_iq3_xxs_tensors": int(dist.get("iq3_xxs", 0)),
        "n_iq3_s_tensors": int(dist.get("iq3_s", 0)),
        "alignment_bytes": 256,
        "emb_min_bpw_used": eff_emb_min,
    }
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="VerifOpt V10 Inference Execution Speed Breakthrough Pipeline")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target-bpw", type=float, default=4.60)
    p.add_argument("--target-tg-us", type=float, default=None)
    p.add_argument("--speed-gain-pct", type=float, default=10.0)
    p.add_argument("--no-speed-gain-cap", action="store_true")
    p.add_argument("--target-lat-us", type=float, default=None)
    p.add_argument("--pp-weight", type=float, default=0.25)
    p.add_argument("--no-prune-speed-dom", action="store_true")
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
    p.add_argument("--speed-mode", choices=list(SPEED_PRESETS.keys()), default="v10_speedbal")
    p.add_argument("--speed-beta", type=float, default=None)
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
    p.add_argument("--clip-grid", default="0.88,0.94,1.00")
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
    p.add_argument("--global-rot", choices=["off", "block_cayley", "full_cayley"], default="block_cayley")
    p.add_argument("--block-cayley-keep-id", type=int, default=256)
    p.add_argument("--block-cayley-size", type=int, default=32)
    p.add_argument("--q8k-tau", type=float, default=1.0)
    p.add_argument("--hw-profile", default="results/hw_profile_v10_shapes.json")
    p.add_argument("--spec-out", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    cands = [q.strip() for q in args.qtypes.split(",") if q.strip()] if args.qtypes else None
    clip_grid = tuple(float(x.strip()) for x in args.clip_grid.split(",") if x.strip())
    sgp = None if args.no_speed_gain_cap else args.speed_gain_pct
    try:
        run_pipeline_v10(
            args.src, args.out,
            target_bpw=args.target_bpw,
            target_tg_us=args.target_tg_us,
            speed_gain_pct=sgp,
            target_lat_us=args.target_lat_us,
            pp_weight=args.pp_weight,
            prune_speed_dominated=not args.no_prune_speed_dom,
            calib_mode=args.calib_mode, calib_path=args.calib,
            n_calib_seqs=args.n_calib_seqs, n_fisher_seqs=args.n_fisher_seqs, n_val_seqs=args.n_val_seqs,
            seq_len=args.seq_len, uniform_frac=args.uniform_frac,
            fair_eta=args.fair_eta, fair_kappa_max=args.fair_kappa_max, fair_fisher_floor=args.fair_fisher_floor,
            microbatch=args.microbatch, fisher_microbatch=args.fisher_microbatch,
            speed_mode=args.speed_mode, speed_beta=args.speed_beta,
            max_spectral_bound=args.max_spectral_bound, spectral_blend=args.spectral_blend,
            candidate_qtypes=cands, emb_min_bpw=args.emb_min_bpw,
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
            q8k_tau=args.q8k_tau,
            hw_profile_path=args.hw_profile,
            spec_out=args.spec_out, json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[VerifPipeline V10 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
