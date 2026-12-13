"""
VerifOpt — Cross-Platform Unified Multi-Modality CLI (`verifopt_cli.py`).

Subcommands (all support `--json` for machine-readable output):
  - `sysinfo`  : Print OS/CPU/RAM/GPU, CUDA kernel ABI, Rust verifier, Why3 proof count, and SDK capabilities.
  - `inspect`  : Fast universal inspection across LLM (GGUF/Safetensors/MLX/PyTorch/NPZ), Diffusion Image/LM, and 3DGS (.ply/.vgs/.spz).
  - `optimize` : Optimize any supported model using Degradation Levels 0..4 and optional overrides.
  - `verify`   : Run Zero-TCB Rust `verif_checker` (`auto` / `disk-exact` / `disk-quant`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow invoking as `python src/verifopt_cli.py ...` from any working directory
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from verifopt_sdk import (
    DYNAMIC_QUANT_MODES,
    OptimizeConfig,
    STORAGE_MODES,
    get_system_info,
    inspect_model,
    optimize_model,
    verify_model,
)


def _print_result(data: dict[str, Any], as_json: bool, title: str = "") -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
        return
    if title:
        print(f"=== {title} ===")
    print(json.dumps(data, indent=2, default=str))


def _cmd_sysinfo(args: argparse.Namespace) -> int:
    info = get_system_info()
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        gpu = info["gpu"]
        cf = info["cuda_fused"]
        w3 = info["why3"]
        print(f"{info['product_name']} v{info['sdk_version']} | OS: {info['os']['system']} {info['os']['machine']} | Python {info['os']['python_version']}")
        print(f"CPU: {info['cpu']['cores_logical']} logical cores | RAM: {info['ram']['available_gb']}/{info['ram']['total_gb']} GB | Disk Free: {info['disk']['free_gb']} GB")
        print(f"GPU: {gpu['name'] or 'CPU-only'} ({gpu['vram_free_gb']}/{gpu['vram_total_gb']} GB VRAM, SM {gpu['compute_capability']}, BF16={gpu['bf16_supported']})")
        print(f"CUDA Kernel:    available={cf.get('available')} abi={cf.get('abi_version')} strict_ieee754={cf.get('strict_ieee754')}")
        print(f"Rust Verifier:  available={info['rust_verifier']['available']} path={info['rust_verifier']['path']}")
        print(f"llama.cpp:      bench={info['llama_cpp']['llama_bench_available']} perplexity={info['llama_cpp']['llama_perplexity_available']}")
        print(f"Why3 Formal:    {w3['total_valid']} Valid ({w3['theorems_valid']} theorems + {w3['audit_valid']} audit), {w3['axioms']} Axioms")
        print(f"Modalities:     {', '.join(info['supported_modalities'])}")
        print(f"Formats:        {', '.join(info['supported_formats'])}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_model(args.path)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        mod = info.get("modality", "llm")
        det = info.get("modality_detail") or {}
        print(f"Model:      {info['name']} [{info.get('modality_label', mod)}] ({info['format']}, {info['file_size_mib']:.2f} MiB)")
        if mod == "gaussian_splat_3d":
            print(
                f"3DGS:       {det.get('n_gaussians', 0):,} Gaussians | SH-{det.get('sh_degree', 0)} "
                f"({det.get('n_properties', 0)} props) | step={det.get('spatial_mean_step_dist', 0.0):.4f} | "
                f"unnorm_quat={det.get('unnormalized_quat_pct', 0.0):.1f}%"
            )
        elif mod == "diffusion_image":
            comps = ", ".join(det.get("component_names") or [])
            print(
                f"Diffusion:  {info['architecture']} | components=[{comps}] | "
                f"adaln={det.get('has_adaln')} | vae_protected={det.get('vae_protected')}"
            )
        elif mod == "diffusion_lm":
            print(
                f"DiffLM:     {info['architecture']} ({info['n_layers']}L, dim={det.get('dim')}, "
                f"loop_layers={det.get('loop_layers')} x{det.get('loop_inference_loops')}, adaln={det.get('has_adaln')})"
            )
        else:
            t = info["topology"]
            print(f"Arch:       {info['architecture']} ({info['n_layers']}L, {info['param_count_b']:.3f}B params, {info['n_tensors']} tensors)")
            print(f"Quantized:  {info['is_quantized']} (avg {info['avg_bpw']:.3f} bpw) | Dtypes: {info['dtype_histogram']}")
            print(
                f"Topology:   {t['norm_style']}/{t['norm_kind']} | tied={t['tied_embeddings']} "
                f"gemma+1={t['gemma_unit_offset']} moe={t['is_moe']} biases={t['has_biases']} adaln_guard={t['adaln_guarded']}"
            )
        print(f"Recommend:  Level {info['recommended_level']} | BPW by level: {info['recommended_bpw_by_level']}")
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    qtypes = [x.strip() for x in args.qtypes.split(",") if x.strip()] if args.qtypes else None
    cfg = OptimizeConfig(
        src_path=args.src,
        out_path=args.out,
        level=args.level,
        storage_mode=args.storage_mode,
        dynamic_quant=args.dynamic_quant,
        target_bpw=args.target_bpw,
        max_spectral_bound=args.max_spectral_bound,
        speed_gain_pct=args.speed_gain_pct,
        pp_weight=args.pp_weight,
        speed_mode=args.speed_mode,
        calib_mode=args.calib_mode,
        calib_file=args.calib_file,
        fair_kappa_max=args.fair_kappa_max,
        fair_fisher_floor=args.fair_fisher_floor,
        enable_vo_cayley=not args.no_vo_cayley,
        enable_block_cayley=False if args.no_block_cayley else (True if args.enable_block_cayley else None),
        enable_sibling_comp=args.enable_sibling_comp,
        enable_quad_perm=args.enable_quad_perm,
        enable_e2e_polish=not args.no_e2e_polish,
        e2e_polish_steps=args.e2e_steps,
        preserve_codes=True if args.preserve_codes else None,
        verify_mode=args.verify_mode,
        use_cuda_fused=not args.no_cuda_fused,
        alignment=args.alignment,
        seed=args.seed,
        candidate_qtypes=qtypes,
        emb_min_bpw=args.emb_min_bpw,
        spec_out=args.spec_out,
        json_out=args.json_out,
    )

    def _cli_progress(ev: dict[str, Any]) -> None:
        if not args.json:
            eta_s = f" ETA {ev['eta_s']:.0f}s" if ev.get("eta_s") is not None else ""
            print(f"[{ev['pct']:5.1f}%] {ev['stage_label']}: {ev['message']} ({ev['elapsed_s']:.1f}s{eta_s})", flush=True)

    res = optimize_model(cfg, progress_cb=_cli_progress)
    _print_result(res, as_json=args.json, title="VerifOpt Optimization Result")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    res = verify_model(
        src_path=args.src,
        dst_path=args.dst,
        mode=args.mode,
        spec_path=args.spec,
        vcert_path=args.vcert,
        threads=args.threads,
    )
    _print_result(res, as_json=args.json, title="VerifOpt Verification Result")
    return 0 if res["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="verifopt", description="VerifOpt Formal-Verification Multi-Modality Optimizer CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_sys = sub.add_parser("sysinfo", help="Show hardware, CUDA kernel ABI, Rust verifier, and SDK capabilities")
    p_sys.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_sys.set_defaults(func=_cmd_sysinfo)

    p_ins = sub.add_parser("inspect", help="Inspect any LLM, Diffusion Image/LM, or 3DGS model")
    p_ins.add_argument("path", help="Path to model file or directory")
    p_ins.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_ins.set_defaults(func=_cmd_inspect)

    p_opt = sub.add_parser("optimize", help="Optimize a model with Degradation Levels 0..4")
    p_opt.add_argument("--src", required=True, help="Input model path")
    p_opt.add_argument("--out", required=True, help="Output model path")
    p_opt.add_argument("--level", default="2", help="Level 0..4 or lossless/accuracy/speedbal/turbo/ultra")
    p_opt.add_argument("--storage-mode", choices=list(STORAGE_MODES), default="auto", help="Output container/storage mode")
    p_opt.add_argument(
        "--dynamic-quant",
        choices=list(DYNAMIC_QUANT_MODES),
        default="off",
        help="Bonus Fair Pareto Dynamic Quantization mode: off (default), pareto (standalone), or synergy (VerifOpt + Pareto)",
    )
    p_opt.add_argument("--target-bpw", type=float, default=None, help="Target bits per weight/property")
    p_opt.add_argument("--max-spectral-bound", type=float, default=None)
    p_opt.add_argument("--speed-gain-pct", type=float, default=None)
    p_opt.add_argument("--pp-weight", type=float, default=None)
    p_opt.add_argument("--speed-mode", default=None)
    p_opt.add_argument("--calib-mode", choices=["fair_intrinsic", "fair_balanced", "data_free", "file"], default="fair_intrinsic")
    p_opt.add_argument("--calib-file", default=None)
    p_opt.add_argument("--fair-kappa-max", type=float, default=2000.0)
    p_opt.add_argument("--fair-fisher-floor", type=float, default=0.15)
    p_opt.add_argument("--no-vo-cayley", action="store_true")
    p_opt.add_argument("--enable-block-cayley", action="store_true")
    p_opt.add_argument("--no-block-cayley", action="store_true")
    p_opt.add_argument("--enable-sibling-comp", dest="enable_sibling_comp", action="store_true", default=None)
    p_opt.add_argument("--disable-sibling-comp", dest="enable_sibling_comp", action="store_false")
    p_opt.add_argument("--enable-quad-perm", dest="enable_quad_perm", action="store_true", default=None)
    p_opt.add_argument("--disable-quad-perm", dest="enable_quad_perm", action="store_false")
    p_opt.add_argument("--no-e2e-polish", action="store_true")
    p_opt.add_argument("--e2e-steps", type=int, default=None)
    p_opt.add_argument("--preserve-codes", action="store_true")
    p_opt.add_argument("--verify-mode", choices=["rust_strict", "fast", "off"], default="rust_strict")
    p_opt.add_argument("--no-cuda-fused", action="store_true")
    p_opt.add_argument("--alignment", type=int, default=256)
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.add_argument("--qtypes", default=None)
    p_opt.add_argument("--emb-min-bpw", type=float, default=None)
    p_opt.add_argument("--spec-out", default=None)
    p_opt.add_argument("--json-out", default=None)
    p_opt.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_opt.set_defaults(func=_cmd_optimize)

    p_ver = sub.add_parser("verify", help="Verify optimized model with Zero-TCB Rust checker")
    p_ver.add_argument("--src", required=True, help="Original source model path")
    p_ver.add_argument("--dst", required=True, help="Optimized output model path")
    p_ver.add_argument("--mode", choices=["auto", "disk-exact", "disk-quant"], default="auto")
    p_ver.add_argument("--spec", default=None, help="Optional .spec.txt path for disk-quant")
    p_ver.add_argument("--vcert", default=None, help="Optional .vcert path for disk-exact")
    p_ver.add_argument("--threads", type=int, default=16)
    p_ver.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_ver.set_defaults(func=_cmd_verify)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
