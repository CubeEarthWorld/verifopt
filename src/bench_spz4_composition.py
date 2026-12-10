"""
VerifOpt + SPZ 4 Composable 3DGS Benchmark (8-Camera Multi-View GPU Rendering).

Evaluates 9 conditions apples-to-apples on the 100,000-Gaussian SH-3 benchmark scene:
  1. PLY-FP32-Original
  2. SPZ4-Default (sh1=5, shRest=4)
  3. SPZ4-HighQ (sh1=8, shRest=6)
  4. SPZ4-Compact (sh1=3, shRest=3)
  5. VerifOpt-L0 + SPZ4-Default (Lossless Morton+Quat pre-opt -> SPZ 4 Default)
  6. VerifOpt-L1 + SPZ4-Default (High-fidelity importance SH + Morton -> SPZ 4 Default)
  7. VerifOpt-L2 + SPZ4-Default (Balanced importance SH + Morton -> SPZ 4 Default)
  8. VerifOpt-L3 + SPZ4-Compact (Turbo importance SH + Morton -> SPZ 4 Compact)
  9. Composable: SPZ4-Default -> VerifOpt-L2 -> SPZ4 (no original .ply required)

Outputs:
  - results/spz4_composition_benchmark.json
  - results/spz4_comparison_grid.png
  - docs/assets/spz4_comparison_grid.png
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from gaussian_splat_opt import (
    compute_psnr_ssim,
    generate_benchmark_3dgs_scene,
    make_orbit_cameras,
    optimize_3dgs,
    read_ply_3dgs,
    render_3dgs_view,
)
from spz4_codec import Spz4PackOptions, load_spz4, save_spz4

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE_PLY = REPO_ROOT / "models" / "3dgs" / "verifopt_bench_scene.ply"
OUT_JSON = REPO_ROOT / "results" / "spz4_composition_benchmark.json"
OUT_PNG = REPO_ROOT / "results" / "spz4_comparison_grid.png"
DOCS_PNG = REPO_ROOT / "docs" / "assets" / "spz4_comparison_grid.png"


def _eval_8views(
    gs: dict[str, Any],
    cams: list[dict[str, Any]],
    ref_imgs: list[torch.Tensor] | None,
    device: str,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    imgs = [render_3dgs_view(gs, c, device=device) for c in cams]
    if ref_imgs is None:
        return imgs, {
            "psnr_mean_db": float("inf"),
            "psnr_std_db": 0.0,
            "psnr_min_db": float("inf"),
            "ssim_mean": 1.0,
            "max_pixel_diff": 0.0,
        }
    psnrs, ssims, mdiffs = [], [], []
    for r, t in zip(ref_imgs, imgs):
        p, s, md = compute_psnr_ssim(r, t)
        psnrs.append(p)
        ssims.append(s)
        mdiffs.append(md)
    finite_p = [p for p in psnrs if math.isfinite(p)]
    mean_p = float(np.mean(finite_p)) if finite_p else float("inf")
    std_p = float(np.std(finite_p)) if finite_p else 0.0
    min_p = float(np.min(finite_p)) if finite_p else float("inf")
    return imgs, {
        "psnr_mean_db": round(mean_p, 3) if math.isfinite(mean_p) else "inf",
        "psnr_std_db": round(std_p, 3),
        "psnr_min_db": round(min_p, 3) if math.isfinite(min_p) else "inf",
        "ssim_mean": round(float(np.mean(ssims)), 5),
        "max_pixel_diff": round(float(np.max(mdiffs)), 5),
    }


def _stream_kib(meta: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for s in meta.get("streams", []):
        out[s["name"]] = round(s["compressed_bytes"] / 1024.0, 2)
    return out


def _inferno_lut() -> np.ndarray:
    """256x3 uint8 Inferno perceptually uniform colormap LUT (no matplotlib required)."""
    anchors = np.array([
        [0, 0, 4],
        [40, 11, 84],
        [101, 21, 110],
        [159, 42, 99],
        [212, 72, 66],
        [245, 125, 21],
        [250, 193, 39],
        [252, 255, 164],
    ], dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, len(anchors))
    x_new = np.linspace(0.0, 1.0, 256)
    lut = np.stack([np.interp(x_new, x_old, anchors[:, c]) for c in range(3)], axis=1)
    return np.clip(np.rint(lut), 0, 255).astype(np.uint8)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _render_comparison_grid(
    panels: list[dict[str, Any]],
    ref_img: torch.Tensor,
    out_png: Path,
) -> None:
    """Render 2x6 comparison grid with Pillow: Row 1 = RGB View 0, Row 2 = 12x amplified abs error heatmap."""
    n_cols = len(panels)
    tile = 256
    pad_x = 14
    margin_x = 20
    header_h = 52
    top_label_h = 62
    bot_label_h = 34
    gap_y = 14
    cbar_w = 56
    margin_b = 18

    total_w = margin_x * 2 + n_cols * tile + (n_cols - 1) * pad_x + cbar_w
    total_h = header_h + top_label_h + tile + gap_y + bot_label_h + tile + margin_b

    canvas = Image.new("RGB", (total_w, total_h), (15, 17, 23))
    draw = ImageDraw.Draw(canvas)

    f_super = _load_font(18, bold=True)
    f_title = _load_font(13, bold=True)
    f_sub = _load_font(12, bold=False)
    f_small = _load_font(11, bold=False)

    super_title = "VerifOpt + SPZ 4 Composable 3DGS Compression (100,000 Gaussians, SH-3, 8-View GPU EWA Renderer)"
    tb = draw.textbbox((0, 0), super_title, font=f_super)
    draw.text(((total_w - (tb[2] - tb[0])) // 2, 14), super_title, fill=(248, 250, 252), font=f_super)

    ref_np = ref_img.numpy()
    lut = _inferno_lut()

    y_row1_lbl = header_h
    y_row1_img = y_row1_lbl + top_label_h
    y_row2_lbl = y_row1_img + tile + gap_y
    y_row2_img = y_row2_lbl + bot_label_h

    for col, p in enumerate(panels):
        x0 = margin_x + col * (tile + pad_x)
        rgb = np.clip(p["img"].numpy(), 0.0, 1.0)
        rgb_u8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        im_rgb = Image.fromarray(rgb_u8, mode="RGB")
        if im_rgb.size != (tile, tile):
            im_rgb = im_rgb.resize((tile, tile), Image.Resampling.BILINEAR)

        psnr_str = "Ref" if p["psnr"] == "inf" else f"{p['psnr']:.2f} dB"
        delta_str = ""
        if p.get("vs_spz4_def_pct") is not None:
            delta_str = f" ({p['vs_spz4_def_pct']:+.1f}%)"
        line1 = p["short_title"]
        line2 = f"{p['size_mib']:.2f} MiB ({p['ratio']:.2f}x){delta_str}"
        line3 = f"PSNR: {psnr_str} | SSIM: {p['ssim']:.4f}"

        for li, (txt, font, color) in enumerate([
            (line1, f_title, (238, 242, 255)),
            (line2, f_sub, (147, 197, 253) if delta_str else (203, 213, 225)),
            (line3, f_sub, (167, 243, 208) if p["psnr"] != "inf" else (203, 213, 225)),
        ]):
            bb = draw.textbbox((0, 0), txt, font=font)
            tw = bb[2] - bb[0]
            draw.text((x0 + (tile - tw) // 2, y_row1_lbl + li * 18), txt, fill=color, font=font)

        draw.rectangle([x0 - 1, y_row1_img - 1, x0 + tile, y_row1_img + tile], outline=(43, 50, 69), width=1)
        canvas.paste(im_rgb, (x0, y_row1_img))

        # 12x amplified error heatmap
        err = np.abs(rgb - ref_np).mean(axis=-1)
        err_idx = np.clip(np.rint(np.clip(err * 12.0, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        heat_u8 = lut[err_idx]
        im_heat = Image.fromarray(heat_u8, mode="RGB")
        if im_heat.size != (tile, tile):
            im_heat = im_heat.resize((tile, tile), Image.Resampling.BILINEAR)

        cap_bot = f"12x Error | Max Diff: {p['max_diff']:.4f}"
        bb = draw.textbbox((0, 0), cap_bot, font=f_sub)
        draw.text((x0 + (tile - (bb[2] - bb[0])) // 2, y_row2_lbl + 10), cap_bot, fill=(203, 213, 225), font=f_sub)

        draw.rectangle([x0 - 1, y_row2_img - 1, x0 + tile, y_row2_img + tile], outline=(43, 50, 69), width=1)
        canvas.paste(im_heat, (x0, y_row2_img))

    # Colorbar for 12x error heatmap
    cb_x = margin_x + n_cols * tile + (n_cols - 1) * pad_x + 14
    cb_w = 14
    cb_arr = lut[::-1][:, None, :].repeat(cb_w, axis=1)
    im_cb = Image.fromarray(cb_arr, mode="RGB").resize((cb_w, tile), Image.Resampling.BILINEAR)
    draw.rectangle([cb_x - 1, y_row2_img - 1, cb_x + cb_w, y_row2_img + tile], outline=(43, 50, 69), width=1)
    canvas.paste(im_cb, (cb_x, y_row2_img))
    draw.text((cb_x + cb_w + 5, y_row2_img - 2), "1.0", fill=(203, 213, 225), font=f_small)
    draw.text((cb_x + cb_w + 5, y_row2_img + tile // 2 - 6), "0.5", fill=(203, 213, 225), font=f_small)
    draw.text((cb_x + cb_w + 5, y_row2_img + tile - 12), "0.0", fill=(203, 213, 225), font=f_small)
    draw.text((cb_x - 4, y_row2_lbl + 10), "12x Err", fill=(203, 213, 225), font=f_small)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not SCENE_PLY.exists():
        print(f"Generating benchmark scene at {SCENE_PLY} ...")
        generate_benchmark_3dgs_scene(SCENE_PLY, n_gaussians=100_000, seed=2026)

    orig_bytes = SCENE_PLY.stat().st_size
    orig_mib = orig_bytes / (1024 * 1024)
    gs_orig = read_ply_3dgs(SCENE_PLY)
    cams = make_orbit_cameras(n_views=8, width=256, height=256)

    print(f"Loaded {SCENE_PLY.name}: {gs_orig['n_gaussians']:,} Gaussians, SH-{gs_orig['sh_degree']}, {orig_mib:.3f} MiB on {device}")
    ref_imgs, ref_metrics = _eval_8views(gs_orig, cams, None, device)

    results: list[dict[str, Any]] = []
    results.append({
        "id": "ply_fp32_original",
        "label": "PLY-FP32-Original",
        "size_bytes": orig_bytes,
        "size_mib": round(orig_mib, 4),
        "compression_ratio": 1.0,
        "size_reduction_vs_spz4_default_pct": None,
        **ref_metrics,
        "encode_time_s": 0.0,
        "decode_time_s": 0.0,
        "stream_sizes_kib": {},
    })

    grid_panels: list[dict[str, Any]] = [{
        "short_title": "PLY-FP32 Original",
        "size_mib": orig_mib,
        "ratio": 1.0,
        "vs_spz4_def_pct": None,
        "psnr": "inf",
        "ssim": 1.0,
        "max_diff": 0.0,
        "img": ref_imgs[0],
    }]

    with tempfile.TemporaryDirectory(prefix="verifopt_spz4_bench_") as tmpdir:
        tmp = Path(tmpdir)

        # Helper for vanilla SPZ 4 encoding
        def _run_vanilla(cid: str, label: str, opt: Spz4PackOptions, short_title: str | None = None) -> Path:
            out_p = tmp / f"{cid}.spz"
            t0 = time.perf_counter()
            save_spz4(gs_orig, out_p, options=opt)
            t_enc = time.perf_counter() - t0

            t1 = time.perf_counter()
            gs_dec, meta = load_spz4(out_p)
            t_dec = time.perf_counter() - t1

            imgs, m = _eval_8views(gs_dec, cams, ref_imgs, device)
            sz = out_p.stat().st_size
            entry = {
                "id": cid,
                "label": label,
                "options": {"sh1_bits": opt.sh1_bits, "sh_rest_bits": opt.sh_rest_bits, "zstd_level": opt.zstd_level},
                "size_bytes": sz,
                "size_mib": round(sz / (1024 * 1024), 4),
                "compression_ratio": round(orig_bytes / max(sz, 1), 3),
                "size_reduction_vs_spz4_default_pct": None,  # filled after baseline
                **m,
                "encode_time_s": round(t_enc, 3),
                "decode_time_s": round(t_dec, 3),
                "stream_sizes_kib": _stream_kib(meta),
            }
            results.append(entry)
            if short_title is not None:
                grid_panels.append({
                    "id": cid,
                    "short_title": short_title,
                    "size_mib": sz / (1024 * 1024),
                    "ratio": orig_bytes / max(sz, 1),
                    "vs_spz4_def_pct": None,
                    "psnr": m["psnr_mean_db"],
                    "ssim": m["ssim_mean"],
                    "max_diff": m["max_pixel_diff"],
                    "img": imgs[0],
                })
            return out_p

        # Helper for VerifOpt + SPZ 4 composition
        def _run_composed(
            cid: str,
            label: str,
            src_path: Path,
            level: int,
            opt: Spz4PackOptions,
            short_title: str | None = None,
        ) -> Path:
            out_p = tmp / f"{cid}.spz"
            t0 = time.perf_counter()
            opt_res = optimize_3dgs(
                src_path=src_path,
                dst_path=out_p,
                level=level,
                storage_mode="spz4",
                spz4_options=opt,
                device=device,
            )
            t_enc = time.perf_counter() - t0

            t1 = time.perf_counter()
            gs_dec, meta = load_spz4(out_p)
            t_dec = time.perf_counter() - t1

            imgs, m = _eval_8views(gs_dec, cams, ref_imgs, device)
            sz = out_p.stat().st_size
            entry = {
                "id": cid,
                "label": label,
                "level": level,
                "options": {"sh1_bits": opt.sh1_bits, "sh_rest_bits": opt.sh_rest_bits, "zstd_level": opt.zstd_level},
                "size_bytes": sz,
                "size_mib": round(sz / (1024 * 1024), 4),
                "compression_ratio": round(orig_bytes / max(sz, 1), 3),
                "size_reduction_vs_spz4_default_pct": None,
                "spatial_locality_reduction_pct": opt_res.get("spatial_locality_reduction_pct"),
                "sh_zero_pct": (opt_res.get("conditioning") or {}).get("sh_zero_pct"),
                **m,
                "encode_time_s": round(t_enc, 3),
                "decode_time_s": round(t_dec, 3),
                "stream_sizes_kib": _stream_kib(meta),
            }
            results.append(entry)
            if short_title is not None:
                grid_panels.append({
                    "id": cid,
                    "short_title": short_title,
                    "size_mib": sz / (1024 * 1024),
                    "ratio": orig_bytes / max(sz, 1),
                    "vs_spz4_def_pct": None,
                    "psnr": m["psnr_mean_db"],
                    "ssim": m["ssim_mean"],
                    "max_diff": m["max_pixel_diff"],
                    "img": imgs[0],
                })
            return out_p

        # 2..4: Vanilla SPZ 4 baselines
        spz4_def_path = _run_vanilla("spz4_default", "SPZ4-Default (sh1=5, shRest=4)", Spz4PackOptions(sh1_bits=5, sh_rest_bits=4), "SPZ4-Default")
        _run_vanilla("spz4_highq", "SPZ4-HighQ (sh1=8, shRest=6)", Spz4PackOptions(sh1_bits=8, sh_rest_bits=6))
        _run_vanilla("spz4_compact", "SPZ4-Compact (sh1=3, shRest=3)", Spz4PackOptions(sh1_bits=3, sh_rest_bits=3), "SPZ4-Compact")

        # 5..8: VerifOpt + SPZ 4 (from PLY)
        _run_composed("verifopt_l0_spz4_def", "VerifOpt-L0 + SPZ4-Default", SCENE_PLY, 0, Spz4PackOptions(sh1_bits=5, sh_rest_bits=4), "VerifOpt-L0 + SPZ4")
        _run_composed("verifopt_l1_spz4_def", "VerifOpt-L1 + SPZ4-Default", SCENE_PLY, 1, Spz4PackOptions(sh1_bits=5, sh_rest_bits=4))
        _run_composed("verifopt_l2_spz4_def", "VerifOpt-L2 + SPZ4-Default", SCENE_PLY, 2, Spz4PackOptions(sh1_bits=5, sh_rest_bits=4), "VerifOpt-L2 + SPZ4")
        _run_composed("verifopt_l3_spz4_cmp", "VerifOpt-L3 + SPZ4-Compact", SCENE_PLY, 3, Spz4PackOptions(sh1_bits=3, sh_rest_bits=3), "VerifOpt-L3 + SPZ4-Cmp")

        # 9: Composable Post-SPZ4 (SPZ4-Default -> VerifOpt-L2 -> SPZ4, no .ply!)
        _run_composed("composable_spz4_to_l2_spz4", "Composable: SPZ4-Default -> VerifOpt-L2 -> SPZ4", spz4_def_path, 2, Spz4PackOptions(sh1_bits=5, sh_rest_bits=4))

        # Backfill size_reduction_vs_spz4_default_pct (positive = smaller than SPZ4-Default)
        spz4_def_bytes = spz4_def_path.stat().st_size
        for r in results:
            if r["id"] == "ply_fp32_original":
                continue
            r["size_reduction_vs_spz4_default_pct"] = round(
                100.0 * (spz4_def_bytes - r["size_bytes"]) / float(spz4_def_bytes), 2
            )
        for p in grid_panels:
            pid = p.get("id")
            if pid and pid != "spz4_default":
                match = next((r for r in results if r["id"] == pid), None)
                if match is not None:
                    # Show negative delta for smaller size (e.g. -28.4% vs SPZ4)
                    p["vs_spz4_def_pct"] = -float(match["size_reduction_vs_spz4_default_pct"])

        # Render comparison grid before temp dir cleans up
        _render_comparison_grid(grid_panels, ref_imgs[0], OUT_PNG)
        DOCS_PNG.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_PNG, DOCS_PNG)

    payload = {
        "scene": str(SCENE_PLY),
        "n_gaussians": gs_orig["n_gaussians"],
        "sh_degree": gs_orig["sh_degree"],
        "n_views": len(cams),
        "resolution": "256x256",
        "device": device,
        "conditions": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print concise summary table
    print("\n" + "=" * 124)
    print(f"{'Condition':48s} | {'MiB':>6s} | {'Ratio':>6s} | {'vs SPZ4':>8s} | {'PSNR (dB)':>14s} | {'SSIM':>7s} | {'MaxDiff':>7s} | {'Enc(s)':>6s}")
    print("-" * 124)
    for r in results:
        vs_s = "-" if r["size_reduction_vs_spz4_default_pct"] is None else f"{-r['size_reduction_vs_spz4_default_pct']:+6.1f}%"
        psnr_s = "inf" if r["psnr_mean_db"] == "inf" else f"{r['psnr_mean_db']:6.2f} ± {r['psnr_std_db']:4.2f}"
        print(
            f"{r['label']:48s} | {r['size_mib']:6.3f} | {r['compression_ratio']:5.2f}x | {vs_s:>8s} | "
            f"{psnr_s:>14s} | {r['ssim_mean']:7.5f} | {r['max_pixel_diff']:7.4f} | {r['encode_time_s']:6.3f}"
        )
    print("=" * 124)
    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved PNG:  {OUT_PNG} & {DOCS_PNG}")


if __name__ == "__main__":
    main()
