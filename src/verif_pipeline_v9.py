"""
VerifOpt V9 — Sub-4-Bit 4D-Lattice Coupled Scale-LDLQ (`IQ3_XXS` + `IQ3_S`),
Zero-Weight-Loss Compressed-Domain `Q8_K` Denoising (`--preserve-codes`), &
Universal Multi-Format Verified Pipeline (`verif_pipeline_v9.py`).

Builds cleanly on V3–V8 modules (Ponytail discipline: zero duplicated code, zero Unsloth-specific
hacks, 100% unmodified `llama.cpp` b13043 tensor layout, mandatory `--calib-mode fair_intrinsic`
zero-external-corpus default, Zero-TCB Rust `--mode disk-quant` verified!):

  Mode 1 (`--preserve-codes`):
    Delegates to `q8k_denoise.run_q8k_denoise_preserve_codes(...)` for already-quantized GGUFs:
      - Stage A: Bit-exact compressed-domain block Po2 shift (0.0 weight-product distortion,
        all FP16 `(d, dmin)` exponents strictly inside [1, 30], 0 weight codes changed!).
      - Stage B: Self-referenced runtime-`Q8_K`/`Q8_1` continuous F32 `norm_w` alignment
        matching `W_hat @ Q8(x)` to `W_hat @ x_fp32` (ZERO BF16, strictly gated on held-out Fair Val KLD!).

  Mode 2 (Standard / Sub-4-Bit `v9_ultra` / Composable Compact):
    Runs V8/V9 Coupled Alternating Scale-LDLQ + Runtime `Q8_K`/`Q8_1` QEP & STE E2E Polish with:
      - All 10 GPU-packable GGML formats (`V4_PACKABLE_QTYPES`, now including `iq3_xxs` 3.0625 bpw
        with exact 8-elem parity-sign projection, 4D-lattice coupled LDLQ, and 8x8 H_eff CD!).
      - `v9_ultra` MCKP speed preset seamlessly spanning `3.50–4.15 bpw` while protecting tied
        `token_embd` and top Fair-Fisher layers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ggml_codec import V4_PACKABLE_QTYPES
from mckp_planner import InfeasibleBudgetError, SPEED_PRESETS
from q8k_denoise import run_q8k_denoise_preserve_codes
from verif_pipeline_v8 import run_pipeline_v8


DEFAULT_V9_QTYPES = list(V4_PACKABLE_QTYPES)


def run_pipeline_v9(
    src_path: str | Path,
    out_path: str | Path,
    preserve_codes: bool = False,
    target_bpw: float = 3.80,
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
    speed_mode: str = "v9_ultra",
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
    denoise_stage_a: bool = True,
    denoise_stage_b: bool = True,
    denoise_stage_b_steps: int = 8,
    denoise_stage_b_lr: float = 0.0005,
    denoise_stage_b_l2: float = 0.05,
    denoise_stage_b_max_rel: float = 0.04,
    hw_profile_path: str | Path = "results/hw_profile_rtx5070ti.json",
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
) -> dict[str, Any]:
    """Unified VerifOpt V9 entry point supporting `--preserve-codes` denoising AND Sub-4-Bit Ultra / Compact."""
    if preserve_codes:
        return run_q8k_denoise_preserve_codes(
            src_path=src_path,
            out_path=out_path,
            calib_mode=calib_mode,
            n_calib_seqs=min(n_calib_seqs, 32),
            n_fisher_seqs=n_fisher_seqs,
            n_val_seqs=n_val_seqs,
            seq_len=seq_len,
            act_quant_policy=act_quant_e2e,
            enable_stage_a=denoise_stage_a,
            enable_stage_b=denoise_stage_b,
            stage_b_steps=denoise_stage_b_steps,
            stage_b_lr=denoise_stage_b_lr,
            stage_b_l2=denoise_stage_b_l2,
            stage_b_max_rel=denoise_stage_b_max_rel,
            microbatch=microbatch,
            bwd_microbatch=fisher_microbatch,
            spec_out=spec_out,
            json_out=json_out,
        )

    eff_emb_min = emb_min_bpw
    if eff_emb_min is None:
        if target_bpw < 3.65:
            eff_emb_min = 4.25
        elif target_bpw < 4.60:
            eff_emb_min = 4.50
        else:
            eff_emb_min = 5.50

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
        lat_speedup_frac=lat_speedup_frac,
        max_spectral_bound=max_spectral_bound,
        spectral_blend=spectral_blend,
        candidate_qtypes=candidate_qtypes or DEFAULT_V9_QTYPES,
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
        spec_out=spec_out,
        json_out=None,
    )
    summary["version"] = "VerifOpt V9"
    summary["v9_certificate"] = {
        "iq3_xxs_gpu_packer_enabled": "iq3_xxs" in V4_PACKABLE_QTYPES,
        "n_packable_qtypes": len(V4_PACKABLE_QTYPES),
        "preserve_codes": False,
        "sub4bit_ultra_mode": target_bpw < 4.0,
        "emb_min_bpw_used": eff_emb_min,
        "n_iq3_xxs_tensors": int(summary["mckp"]["distribution"].get("iq3_xxs", 0)),
        "n_iq3_s_tensors": int(summary["mckp"]["distribution"].get("iq3_s", 0)),
    }
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="VerifOpt V9 Sub-4-Bit 4D-Lattice + Zero-Loss Q8_K Denoise Pipeline")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--preserve-codes", action="store_true", help="Zero-weight-loss compressed-domain Q8_K/Q8_1 denoise")
    p.add_argument("--target-bpw", type=float, default=3.80)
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
    p.add_argument("--speed-mode", choices=list(SPEED_PRESETS.keys()), default="v9_ultra")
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
    p.add_argument("--no-denoise-stage-a", action="store_true")
    p.add_argument("--no-denoise-stage-b", action="store_true")
    p.add_argument("--denoise-stage-b-steps", type=int, default=8)
    p.add_argument("--denoise-stage-b-lr", type=float, default=0.0005)
    p.add_argument("--denoise-stage-b-l2", type=float, default=0.05)
    p.add_argument("--denoise-stage-b-max-rel", type=float, default=0.04)
    p.add_argument("--hw-profile", default="results/hw_profile_rtx5070ti.json")
    p.add_argument("--spec-out", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    cands = [q.strip() for q in args.qtypes.split(",") if q.strip()] if args.qtypes else None
    clip_grid = tuple(float(x.strip()) for x in args.clip_grid.split(",") if x.strip())
    try:
        run_pipeline_v9(
            args.src, args.out,
            preserve_codes=args.preserve_codes,
            target_bpw=args.target_bpw,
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
            q8k_tau=args.q8k_tau,
            denoise_stage_a=not args.no_denoise_stage_a,
            denoise_stage_b=not args.no_denoise_stage_b,
            denoise_stage_b_steps=args.denoise_stage_b_steps,
            denoise_stage_b_lr=args.denoise_stage_b_lr,
            denoise_stage_b_l2=args.denoise_stage_b_l2,
            denoise_stage_b_max_rel=args.denoise_stage_b_max_rel,
            hw_profile_path=args.hw_profile,
            spec_out=args.spec_out, json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[VerifPipeline V9 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
