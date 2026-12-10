"""
VerifOpt — Real Multi-View GPU 3DGS Benchmark (`bench_3dgs.py`).

Generates a rich 100,000-Gaussian SH-Degree-3 scene (`models/3dgs/verifopt_bench_scene.ply`, 22.5 MiB)
and benchmarks 7 variants apples-to-apples across 8 orbiting camera views (256x256 RGB):
  1. 3DGS-FP32-Original (.ply)
  2. 3DGS-Naive-Uniform-8bit (.vgs, no Morton, no importance weighting)
  3. 3DGS-VerifOpt-L0-Lossless (.ply, Morton + Quat canonicalization)
  4. 3DGS-VerifOpt-L1-Accuracy (.vgs)
  5. 3DGS-VerifOpt-L2-SpeedBal (.vgs)
  6. 3DGS-VerifOpt-L3-Turbo (.vgs)
  7. 3DGS-VerifOpt-L4-Ultra (.vgs)

Saves:
  - `results/gaussian_splat_benchmark.json`
  - `results/3dgs_comparison_grid.png`
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gaussian_splat_opt import (
    compute_psnr_ssim,
    decode_vgs_to_ply,
    generate_benchmark_3dgs_scene,
    inspect_3dgs_target,
    make_orbit_cameras,
    optimize_3dgs,
    read_ply_3dgs,
    read_vgs,
    render_3dgs_view,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tensor_to_pil(img: torch.Tensor) -> Image.Image:
    arr = (img.clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_diff_heatmap(ref: torch.Tensor, tst: torch.Tensor, gain: float = 12.0) -> Image.Image:
    err = (ref - tst).abs().mean(dim=-1).numpy() * gain
    err = np.clip(err, 0.0, 1.0)
    # Clean inferno-like ramp (black -> violet -> orange -> yellow)
    r = np.clip(err * 2.2, 0.0, 1.0)
    g = np.clip((err - 0.35) * 2.0, 0.0, 1.0)
    b = np.clip(np.sin(err * math.pi) * 0.7, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray((rgb * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def _save_comparison_grid(
    out_png: Path,
    ref_views: list[torch.Tensor],
    variant_views: dict[str, list[torch.Tensor]],
    variant_rows: list[dict[str, Any]],
) -> None:
    """Save clean 2-row comparison grid: Row 1 = View 0 renders, Row 2 = View 3 renders, Row 3 = 12x diff heatmap."""
    cols = len(variant_rows)
    w, h = 256, 256
    pad = 8
    header_h = 40
    label_h = 34
    total_w = pad + cols * (w + pad)
    total_h = header_h + 3 * (h + label_h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 12), "VerifOpt 3DGS Multi-View Benchmark (100,000 Gaussians, SH-3, 256x256, 8-View Mean PSNR/SSIM)", fill=(236, 238, 242))

    row_specs = [
        ("View 0 (Front-Left Orbit)", 0, False),
        ("View 3 (Rear-Right Orbit)", 3, False),
        ("View 0 Abs Error (12x Gain)", 0, True),
    ]

    for ci, row in enumerate(variant_rows):
        name = row["variant"]
        short = name.replace("3DGS-", "")
        x0 = pad + ci * (w + pad)
        psnr_s = "PSNR INF" if (row["mean_psnr_db"] == "inf" or not math.isfinite(float(row["mean_psnr_db"]))) else f"PSNR {float(row['mean_psnr_db']):.2f} dB"

        for ri, (rtitle, vid, is_diff) in enumerate(row_specs):
            y0 = header_h + ri * (h + label_h + pad)
            if ri == 0:
                draw.text((x0 + 2, y0 + 2), short, fill=(240, 244, 250))
                draw.text((x0 + 2, y0 + 16), f"{row['size_mib']:.2f} MiB ({row['compression_ratio']:.1f}x) | {psnr_s}", fill=(170, 205, 245))
            elif ri == 1:
                draw.text((x0 + 2, y0 + 2), rtitle, fill=(210, 214, 222))
                draw.text((x0 + 2, y0 + 16), f"SSIM {row['mean_ssim']:.4f} | Locality -{row['spatial_locality_reduction_pct']:.1f}%", fill=(175, 225, 195))
            else:
                draw.text((x0 + 2, y0 + 10), rtitle, fill=(210, 214, 222))
            img_t = variant_views[name][vid]
            tile = _make_diff_heatmap(ref_views[vid], img_t, gain=12.0) if is_diff else _tensor_to_pil(img_t)
            canvas.paste(tile, (x0, y0 + label_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_benchmark() -> dict[str, Any]:
    scene_path = REPO_ROOT / "models" / "3dgs" / "verifopt_bench_scene.ply"
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    gen_info = generate_benchmark_3dgs_scene(scene_path, n_gaussians=100_000, seed=2026)
    insp = inspect_3dgs_target(scene_path)
    print(
        f"[3DGS Bench] Scene: {scene_path.name} ({gen_info['n_gaussians']:,} Gaussians, SH-{gen_info['sh_degree']}, "
        f"{gen_info['size_mib']:.2f} MiB, unnorm_quat={insp['unnormalized_quat_pct']:.1f}%, step={insp['spatial_mean_step_dist']:.4f})"
    )

    cams = make_orbit_cameras(n_views=8, width=256, height=256)
    gs_orig = read_ply_3dgs(scene_path)
    ref_views = [render_3dgs_view(gs_orig, c, device=DEVICE) for c in cams]

    results_rows: list[dict[str, Any]] = []
    variant_views: dict[str, list[torch.Tensor]] = {"3DGS-FP32-Original": ref_views}

    results_rows.append({
        "variant": "3DGS-FP32-Original",
        "format": "ply",
        "level": None,
        "size_mib": insp["size_mib"],
        "size_bytes": insp["size_bytes"],
        "compression_ratio": 1.0,
        "achieved_bpw": 32.0,
        "mean_psnr_db": "inf",
        "sd_psnr_db": 0.0,
        "mean_ssim": 1.0,
        "max_pixel_diff": 0.0,
        "max_pos_err": 0.0,
        "max_rot_mat_err": 0.0,
        "sh_rmse": 0.0,
        "spatial_step_before": insp["spatial_mean_step_dist"],
        "spatial_step_after": insp["spatial_mean_step_dist"],
        "spatial_locality_reduction_pct": 0.0,
        "build_sec": 0.0,
        "decode_roundtrip_max_diff": 0.0,
        "bit_allocation": "fp32",
    })

    variants = [
        ("3DGS-Naive-Uniform-8bit", dict(level=2, storage_mode="vgs", naive_uniform_bits=8, disable_morton=True), "naive8.vgs"),
        ("3DGS-VerifOpt-L0-Lossless", dict(level=0, storage_mode="ply"), "verifopt_l0.ply"),
        ("3DGS-VerifOpt-L1-Accuracy", dict(level=1, storage_mode="vgs"), "verifopt_l1.vgs"),
        ("3DGS-VerifOpt-L2-SpeedBal", dict(level=2, storage_mode="vgs"), "verifopt_l2.vgs"),
        ("3DGS-VerifOpt-L3-Turbo", dict(level=3, storage_mode="vgs"), "verifopt_l3.vgs"),
        ("3DGS-VerifOpt-L4-Ultra", dict(level=4, storage_mode="vgs"), "verifopt_l4.vgs"),
    ]

    with tempfile.TemporaryDirectory(prefix="verifopt_3dgs_bench_") as td:
        td_p = Path(td)
        for vname, kw, fname in variants:
            out_p = td_p / fname
            rep = optimize_3dgs(scene_path, out_p, device=DEVICE, **kw)

            # Decode output and verify exact decode_vgs_to_ply roundtrip for .vgs
            roundtrip_diff = 0.0
            if out_p.suffix.lower() == ".vgs":
                gs_test = read_vgs(out_p, verify_sha256=True)
                ply_rt = td_p / f"{out_p.stem}_rt.ply"
                decode_vgs_to_ply(out_p, ply_rt)
                gs_rt = read_ply_3dgs(ply_rt)
                roundtrip_diff = max(
                    float(np.abs(gs_test["xyz"] - gs_rt["xyz"]).max()),
                    float(np.abs(gs_test["rot"] - gs_rt["rot"]).max()),
                    float(np.abs(gs_test["scale"] - gs_rt["scale"]).max()),
                    float(np.abs(gs_test["f_dc"] - gs_rt["f_dc"]).max()),
                    float(np.abs(gs_test["f_rest"] - gs_rt["f_rest"]).max()),
                    float(np.abs(gs_test["opacity"] - gs_rt["opacity"]).max()),
                )
            else:
                gs_test = read_ply_3dgs(out_p)

            views = [render_3dgs_view(gs_test, c, device=DEVICE) for c in cams]
            variant_views[vname] = views

            psnrs, ssims, max_diffs = [], [], []
            for r_img, t_img in zip(ref_views, views):
                p_db, s_val, md = compute_psnr_ssim(r_img, t_img)
                psnrs.append(p_db)
                ssims.append(s_val)
                max_diffs.append(md)

            all_inf = all(math.isinf(x) for x in psnrs)
            mean_psnr: float | str = "inf" if all_inf else round(float(np.mean([x for x in psnrs if math.isfinite(x)])), 3)
            sd_psnr = 0.0 if all_inf else round(float(np.std([x for x in psnrs if math.isfinite(x)])), 3)
            mean_ssim = round(float(np.mean(ssims)), 5)
            max_px = float(np.max(max_diffs))

            row = {
                "variant": vname,
                "format": rep["storage_mode"],
                "level": rep["level"],
                "size_mib": rep["output_mib"],
                "size_bytes": out_p.stat().st_size,
                "compression_ratio": rep["compression_ratio"],
                "achieved_bpw": rep["achieved_bpw"],
                "mean_psnr_db": mean_psnr,
                "sd_psnr_db": sd_psnr,
                "mean_ssim": mean_ssim,
                "max_pixel_diff": max_px,
                "max_pos_err": rep["max_pos_err"],
                "max_rot_mat_err": rep["max_rot_mat_err"],
                "sh_rmse": rep["sh_rmse"],
                "spatial_step_before": rep["spatial_step_before"],
                "spatial_step_after": rep["spatial_step_after"],
                "spatial_locality_reduction_pct": rep["spatial_locality_reduction_pct"],
                "build_sec": rep["total_elapsed_s"],
                "decode_roundtrip_max_diff": roundtrip_diff,
                "bit_allocation": rep["bit_allocation"],
            }
            results_rows.append(row)
            psnr_disp = "INF" if mean_psnr == "inf" else f"{mean_psnr:.2f}±{sd_psnr:.2f} dB"
            print(
                f"  {vname:26s} | {row['size_mib']:6.2f} MiB ({row['compression_ratio']:5.2f}x) | "
                f"PSNR {psnr_disp:14s} | SSIM {mean_ssim:.5f} | max_px {max_px:.2e} | "
                f"loc -{row['spatial_locality_reduction_pct']:5.1f}% | pos {row['max_pos_err']:.5f} | "
                f"rot {row['max_rot_mat_err']:.5f} | {row['build_sec']:.2f}s | rt={roundtrip_diff:.1e} | bits={rep['bit_allocation']}"
            )

    out_json = REPO_ROOT / "results" / "gaussian_splat_benchmark.json"
    out_png = REPO_ROOT / "results" / "3dgs_comparison_grid.png"
    _save_comparison_grid(out_png, ref_views, variant_views, results_rows)

    payload = {
        "benchmark": "VerifOpt 3DGS Multi-View Benchmark",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "scene": {
            "path": str(scene_path.relative_to(REPO_ROOT)),
            "n_gaussians": insp["n_gaussians"],
            "sh_degree": insp["sh_degree"],
            "n_properties": insp["n_properties"],
            "size_mib": insp["size_mib"],
            "n_camera_views": 8,
            "resolution": "256x256",
            "unnormalized_quat_pct_input": insp["unnormalized_quat_pct"],
        },
        "variants": results_rows,
        "comparison_grid": str(out_png.relative_to(REPO_ROOT)),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} and {out_png}")
    return payload


if __name__ == "__main__":
    run_benchmark()
