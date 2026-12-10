"""
VerifOpt V13 — Full Real-Model Comparison Benchmarks (`bench_diffusion.py`).

Runs:
  0. Universal Strict IEEE-754 CUDA 12.8 Kernel Benchmarks (4 new primitives vs PyTorch fallback)
  1. Real Diffusion Image Benchmark: `stabilityai/sd-turbo` FP16 (6 variants x 8 diverse prompts, 512x512)
     + generates `results/sd_turbo_comparison_grid.png`
  2. Real Diffusion LM Benchmark: `Rhine-AI/basil-1b` (`basil_duodit` looped AdaLN, 7 variants incl.
     Loop-Depth K^2 ON vs OFF ablation x 8 multi-domain prompts x 4 noise timesteps t in {0.1,0.3,0.5,0.8})
  3. `OpenMOSS-Team/MOSS-Image-SFT` exact real-schema verification

Saves full machine-readable results to `results/diffusion_benchmark_report.json`.
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file as st_load_file

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import universal_kernels as uk
from diffusion_opt import (
    collect_module_hessians,
    inspect_diffusion_target,
    load_basil_duodit,
    load_packed_diffusion_module,
    optimize_state_dict,
)
from test_universal_diffusion import test_2_moss_image_sft_schema_verification

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Exact Image Metrics: PSNR (dB), Wang et al. 2004 Gaussian SSIM, MAE
# ---------------------------------------------------------------------------
def _gaussian_window_2d(win_size: int = 11, sigma: float = 1.5, channels: int = 3, device: str = "cpu") -> torch.Tensor:
    coords = torch.arange(win_size, dtype=torch.float32, device=device) - (win_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = torch.outer(g, g)
    return w2d.view(1, 1, win_size, win_size).expand(channels, 1, win_size, win_size).contiguous()


@torch.no_grad()
def compute_image_metrics(ref_img: Image.Image, test_img: Image.Image) -> dict[str, float]:
    """Compute exact PSNR (dB), Gaussian-window SSIM, and MAE on uint8 RGB images [0, 255]."""
    a = np.asarray(ref_img, dtype=np.float32)
    b = np.asarray(test_img, dtype=np.float32)
    diff = a - b
    mse = float(np.mean(diff * diff))
    mae_255 = float(np.mean(np.abs(diff)))
    if mse == 0.0:
        return {"psnr_db": float("inf"), "ssim": 1.0, "mae_255": 0.0, "mae_01": 0.0, "mse_01": 0.0}
    psnr = 10.0 * math.log10((255.0 * 255.0) / mse)

    # Exact Wang et al. 2004 SSIM (11x11 Gaussian sigma=1.5, L=255)
    t_a = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    t_b = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    win = _gaussian_window_2d(11, 1.5, 3, device=DEVICE)
    mu1 = F.conv2d(t_a, win, padding=5, groups=3)
    mu2 = F.conv2d(t_b, win, padding=5, groups=3)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1_sq = F.conv2d(t_a * t_a, win, padding=5, groups=3) - mu1_sq
    sig2_sq = F.conv2d(t_b * t_b, win, padding=5, groups=3) - mu2_sq
    sig12 = F.conv2d(t_a * t_b, win, padding=5, groups=3) - mu12
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu12 + c1) * (2.0 * sig12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2))
    return {
        "psnr_db": float(psnr),
        "ssim": float(ssim_map.mean().item()),
        "mae_255": mae_255,
        "mae_01": mae_255 / 255.0,
        "mse_01": mse / (255.0 * 255.0),
    }


def _time_cuda(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / float(iters)


# ---------------------------------------------------------------------------
# Section 0: Universal Strict IEEE-754 CUDA 12.8 Kernel Benchmarks
# ---------------------------------------------------------------------------
def benchmark_universal_cuda_kernels() -> dict[str, Any]:
    print("\n=== [0/3] Benchmarking 4 Universal IEEE-754 CUDA 12.8 Kernels ===")
    torch.manual_seed(42)
    out: dict[str, Any] = {"info": uk.universal_cuda_info(), "kernels": {}}

    # 1. Block quant affine on 4096x4096 (16.78M params, 4-bit, G=64, 3 clips)
    W = torch.randn(4096, 4096, device=DEVICE) * 0.25
    imp = torch.rand(4096, device=DEVICE) + 0.1
    t_cu = _time_cuda(lambda: uk.generic_block_quant_affine(W, 4, 64, False, (0.88, 0.94, 1.0), imp=imp), warmup=3, iters=10)
    t_pt = _time_cuda(lambda: uk.generic_block_quant_affine(W, 4, 64, False, (0.88, 0.94, 1.0), imp=imp, force_pytorch=True), warmup=2, iters=5)
    c1, _, _, w1, _ = uk.generic_block_quant_affine(W, 4, 64, False, (0.88, 0.94, 1.0), imp=imp)
    c2, _, _, w2, _ = uk.generic_block_quant_affine(W, 4, 64, False, (0.88, 0.94, 1.0), imp=imp, force_pytorch=True)
    err = float((w1 - w2).abs().max().item())
    out["kernels"]["vopt_generic_block_quant_affine_f32"] = {
        "shape": [4096, 4096], "bits": 4, "group_size": 64, "n_clips": 3,
        "cuda_ms": round(t_cu, 3), "pytorch_ms": round(t_pt, 3), "speedup_x": round(t_pt / max(t_cu, 1e-6), 2),
        "max_abs_err": err, "code_diffs": int((c1 != c2).sum().item()),
    }
    print(f"  block_quant_affine (4096x4096, 4b G64): CUDA={t_cu:.2f}ms vs PyTorch={t_pt:.2f}ms ({t_pt/t_cu:.1f}x) | err={err:.2e}")
    del W, imp, c1, c2, w1, w2

    # 2. Block LDLQ tile (2048x256, 4-bit, G=64)
    W = torch.randn(2048, 256, device=DEVICE) * 0.25
    X = torch.randn(1024, 256, device=DEVICE)
    H = (X.T @ X) / 1024.0
    U, _, _ = uk.compute_hessian_u_inv(H)
    _, sc, zp, _, _ = uk.generic_block_quant_affine(W, 4, 64, False)
    sc_f, zp_f = sc.float(), zp.float()
    t_cu = _time_cuda(lambda: uk.block_ldlq_tile_raw(W, U, sc_f, zp_f, 4, 64, False), warmup=3, iters=15)
    t_pt = _time_cuda(lambda: uk.block_ldlq_tile_raw(W, U, sc_f, zp_f, 4, 64, False, force_pytorch=True), warmup=2, iters=5)
    c1, w1 = uk.block_ldlq_tile_raw(W, U, sc_f, zp_f, 4, 64, False)
    c2, w2 = uk.block_ldlq_tile_raw(W, U, sc_f, zp_f, 4, 64, False, force_pytorch=True)
    err = float((w1 - w2).abs().max().item())
    out["kernels"]["vopt_generic_block_ldlq_affine_f32"] = {
        "shape": [2048, 256], "bits": 4, "group_size": 64,
        "cuda_ms": round(t_cu, 3), "pytorch_ms": round(t_pt, 3), "speedup_x": round(t_pt / max(t_cu, 1e-6), 2),
        "max_abs_err": err, "code_diffs": int((c1 != c2).sum().item()),
    }
    print(f"  block_ldlq_affine  (2048x256, 4b G64):  CUDA={t_cu:.2f}ms vs PyTorch={t_pt:.2f}ms ({t_pt/t_cu:.1f}x) | err={err:.2e}")
    del W, X, H, U, sc, zp, sc_f, zp_f, c1, c2, w1, w2

    # 3. Morton 3D (1M points)
    xyz = torch.randn(1_000_000, 3, device=DEVICE) * 50.0
    t_cu = _time_cuda(lambda: uk.generic_morton3d_keys(xyz), warmup=5, iters=20)
    t_pt = _time_cuda(lambda: uk.generic_morton3d_keys(xyz, force_pytorch=True), warmup=3, iters=10)
    k1 = uk.generic_morton3d_keys(xyz)
    k2 = uk.generic_morton3d_keys(xyz, force_pytorch=True)
    diffs = int((k1 != k2).sum().item())
    out["kernels"]["vopt_generic_morton3d_u64"] = {
        "n_points": 1_000_000, "cuda_ms": round(t_cu, 3), "pytorch_ms": round(t_pt, 3),
        "speedup_x": round(t_pt / max(t_cu, 1e-6), 2), "bit_diffs": diffs,
    }
    print(f"  morton3d_u64       (1,000,000 pts):     CUDA={t_cu:.2f}ms vs PyTorch={t_pt:.2f}ms ({t_pt/t_cu:.1f}x) | diffs={diffs}")
    del xyz, k1, k2

    # 4. Quat canonicalize (1M quaternions)
    q = torch.randn(1_000_000, 4, device=DEVICE)
    t_cu = _time_cuda(lambda: uk.generic_quat_canonicalize(q), warmup=5, iters=20)
    t_pt = _time_cuda(lambda: uk.generic_quat_canonicalize(q, force_pytorch=True), warmup=3, iters=10)
    q1 = uk.generic_quat_canonicalize(q)
    q2 = uk.generic_quat_canonicalize(q, force_pytorch=True)
    err = float((q1 - q2).abs().max().item())
    out["kernels"]["vopt_generic_quat_canonicalize_f32"] = {
        "n_quats": 1_000_000, "cuda_ms": round(t_cu, 3), "pytorch_ms": round(t_pt, 3),
        "speedup_x": round(t_pt / max(t_cu, 1e-6), 2), "max_abs_err": err,
    }
    print(f"  quat_canonicalize  (1,000,000 quats):   CUDA={t_cu:.2f}ms vs PyTorch={t_pt:.2f}ms ({t_pt/t_cu:.1f}x) | err={err:.2e}")
    del q, q1, q2
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Section 1: Real Diffusion Image Benchmark — stabilityai/sd-turbo (FP16)
# ---------------------------------------------------------------------------
SD_EVAL_PROMPTS = [
    ("Landscape", "a golden sunrise over misty alpine mountain peaks reflecting in a calm glacial lake, photorealistic"),
    ("Portrait", "studio portrait of an elderly clockmaker wearing round glasses, warm rim lighting, shallow depth of field"),
    ("Architecture", "minimalist concrete and glass museum atrium with dramatic geometric skylight shadows, architectural photography"),
    ("Typography", "a vintage neon coffee shop sign reading OPEN on a rain-slicked brick wall, sharp typography"),
    ("Macro", "extreme macro photograph of morning dew drops on a green fern leaf showing fine veins"),
    ("Anime", "vibrant anime illustration of a hillside train station overlooking the ocean at dusk, cel shaded"),
    ("Neon Night", "cyberpunk Tokyo alley at night with wet pavement reflecting pink and cyan neon signs"),
    ("Diagram", "clean isometric technical blueprint diagram of a mechanical turbofan jet engine cutaway on white background"),
]

# Completely independent fair intrinsic calibration prompts (ZERO overlap with eval!)
SD_CALIB_PROMPTS = [
    "geometric wooden blocks arranged on a matte grey studio table, soft lighting",
    "fresh citrus fruits and ceramic bowl on a linen tablecloth, natural daylight",
    "calm turquoise ocean waves breaking softly onto white sand from above",
    "cozy timber cabin surrounded by pine trees under an overcast autumn sky",
    "rows of leather bound books on wooden library shelves, warm ambient light",
    "abstract oil painting texture with bold crimson, cobalt blue, and ochre brushstrokes",
    "vintage brass compass and folded paper map resting on weathered oak planks",
    "quiet snow covered European cobblestone street at twilight with warm streetlamps",
]


def _save_sd_comparison_grid(
    grid_images: dict[str, list[Image.Image]],
    metrics_by_variant: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    cols = [
        ("SD-Turbo-FP16", "FP16 Baseline"),
        ("SD-Turbo-Naive-INT4-RTN", "Naive INT4-RTN"),
        ("SD-Turbo-VerifOpt-L1-Accuracy", "VerifOpt L1 (Acc)"),
        ("SD-Turbo-VerifOpt-L2-SpeedBal", "VerifOpt L2 (Bal)"),
    ]
    row_indices = [0, 1, 3, 5]  # Landscape, Portrait, Typography, Anime
    tile = 256
    pad = 8
    header_h = 44
    label_w = 96
    W = label_w + len(cols) * tile + (len(cols) + 1) * pad
    H = header_h + len(row_indices) * tile + (len(row_indices) + 1) * pad
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for ci, (vkey, title) in enumerate(cols):
        x0 = label_w + pad + ci * (tile + pad)
        m = metrics_by_variant[vkey]
        if vkey == "SD-Turbo-FP16":
            sub = f"{m['disk_mib']:.0f} MiB | Ref"
        else:
            sub = f"{m['disk_mib']:.0f} MiB | {m['psnr_db_mean']:.1f}dB | SSIM {m['ssim_mean']:.3f}"
        draw.text((x0 + 4, 6), title, fill=(240, 244, 250))
        draw.text((x0 + 4, 23), sub, fill=(160, 210, 255))

    for ri, pidx in enumerate(row_indices):
        y0 = header_h + pad + ri * (tile + pad)
        draw.text((8, y0 + tile // 2 - 8), SD_EVAL_PROMPTS[pidx][0], fill=(220, 224, 232))
        for ci, (vkey, _) in enumerate(cols):
            x0 = label_w + pad + ci * (tile + pad)
            im = grid_images[vkey][pidx].resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))

    canvas.save(out_path)
    print(f"  Saved visual comparison grid -> {out_path}")


@torch.no_grad()
def _run_sd_eval(pipe, prompts: list[tuple[str, str]], seeds: list[int]) -> tuple[list[Image.Image], list[torch.Tensor], float, float]:
    """Generate 8 512x512 images + final latents, measure peak VRAM (MiB) and warm latency (ms/img)."""
    # Warmup 2 runs
    for _ in range(2):
        g = torch.Generator(device=DEVICE).manual_seed(999)
        _ = pipe(prompts[0][1], num_inference_steps=4, guidance_scale=0.0, generator=g).images[0]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Capture final denoised latents via callback
    latents_out: list[torch.Tensor] = []
    imgs_out: list[Image.Image] = []
    for (_, prompt), seed in zip(prompts, seeds):
        last_lat: dict[str, torch.Tensor] = {}
        def _cb(_pipe, step_idx, _t, kwargs):
            if step_idx == 3:
                last_lat["lat"] = kwargs["latents"].detach().float().cpu()
            return kwargs
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        img = pipe(
            prompt, num_inference_steps=4, guidance_scale=0.0, generator=g,
            callback_on_step_end=_cb, callback_on_step_end_tensor_inputs=["latents"],
        ).images[0]
        imgs_out.append(img)
        latents_out.append(last_lat["lat"])
    torch.cuda.synchronize()
    peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)

    # 5 warm timed runs
    t0 = time.perf_counter()
    for i in range(5):
        g = torch.Generator(device=DEVICE).manual_seed(300 + i)
        _ = pipe(prompts[i % len(prompts)][1], num_inference_steps=4, guidance_scale=0.0, generator=g).images[0]
    torch.cuda.synchronize()
    lat_ms = 1000.0 * (time.perf_counter() - t0) / 5.0
    return imgs_out, latents_out, peak_vram_mib, lat_ms


def benchmark_sd_turbo() -> dict[str, Any]:
    print("\n=== [1/3] Real Diffusion Image Benchmark: stabilityai/sd-turbo (FP16) ===")
    from diffusers import StableDiffusionPipeline

    src_dir = REPO_ROOT / "models" / "diffusion" / "sd-turbo"
    info = inspect_diffusion_target(src_dir)
    vae_bytes = (src_dir / "vae" / "diffusion_pytorch_model.fp16.safetensors").stat().st_size
    unet_bytes = (src_dir / "unet" / "diffusion_pytorch_model.fp16.safetensors").stat().st_size
    te_bytes = (src_dir / "text_encoder" / "model.fp16.safetensors").stat().st_size
    orig_total_bytes = vae_bytes + unet_bytes + te_bytes
    orig_opt_bytes = unet_bytes + te_bytes

    def _load_fresh_pipe():
        p = StableDiffusionPipeline.from_pretrained(str(src_dir), variant="fp16", dtype=torch.float16)
        p.set_progress_bar_config(disable=True)
        return p.to(DEVICE)

    # 1. Baseline FP16 evaluation + fair uniform-timestep Hessian calibration
    pipe = _load_fresh_pipe()
    seeds = list(range(100, 108))
    ref_imgs, ref_lats, base_vram, base_ms = _run_sd_eval(pipe, SD_EVAL_PROMPTS, seeds)
    print(f"  [SD-Turbo-FP16] disk={orig_total_bytes/1048576:.1f} MiB | peak_vram={base_vram:.1f} MiB | lat={base_ms:.1f} ms/img")

    # Collect fair non-overlapping calibration Hessians across all 4 timesteps!
    t_cal = time.perf_counter()
    def _calib_forward():
        for idx, cp in enumerate(SD_CALIB_PROMPTS):
            g = torch.Generator(device=DEVICE).manual_seed(200 + idx)
            _ = pipe(cp, num_inference_steps=4, guidance_scale=0.0, generator=g).images[0]

    # Collect UNet and TextEncoder Hessians separately in 2 fast passes to keep RAM low
    h_unet = collect_module_hessians(pipe.unet, _calib_forward, max_hessian_dim=2048, device=DEVICE)
    h_te = collect_module_hessians(pipe.text_encoder, _calib_forward, max_hessian_dim=2048, device=DEVICE)
    calib_sec = time.perf_counter() - t_cal
    print(f"  Fair uniform-timestep calibration: UNet={len(h_unet)} Hessians, TE={len(h_te)} Hessians in {calib_sec:.1f}s")

    # Grab original CPU state dicts directly from loaded modules (guarantees 100% key match with Hessians!)
    unet_sd_cpu = {k: v.detach().cpu().clone() for k, v in pipe.unet.state_dict().items()}
    te_sd_cpu = {k: v.detach().cpu().clone() for k, v in pipe.text_encoder.state_dict().items()}
    unet_cfg = info["components"]["unet"]["config"]
    te_cfg = info["components"]["text_encoder"]["config"]
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    results: dict[str, Any] = {
        "model": "stabilityai/sd-turbo (FP16)",
        "inspect": {
            "pipeline_class": info["pipeline_class"],
            "orig_total_mib": round(orig_total_bytes / 1048576.0, 2),
            "unet_mib": round(unet_bytes / 1048576.0, 2),
            "text_encoder_mib": round(te_bytes / 1048576.0, 2),
            "vae_mib": round(vae_bytes / 1048576.0, 2),
        },
        "calib_sec": round(calib_sec, 2),
        "n_eval_prompts": len(SD_EVAL_PROMPTS),
        "variants": {},
    }
    results["variants"]["SD-Turbo-FP16"] = {
        "disk_mib": round(orig_total_bytes / 1048576.0, 2),
        "opt_comps_mib": round(orig_opt_bytes / 1048576.0, 2),
        "compression_ratio_total": 1.0,
        "compression_ratio_opt": 1.0,
        "achieved_bpw": 16.0,
        "peak_vram_mib": round(base_vram, 1),
        "psnr_db_mean": float("inf"),
        "psnr_db_std": 0.0,
        "ssim_mean": 1.0,
        "ssim_std": 0.0,
        "mae_255_mean": 0.0,
        "latent_mse_mean": 0.0,
        "latency_ms": round(base_ms, 2),
        "build_time_sec": 0.0,
    }
    grid_images: dict[str, list[Image.Image]] = {"SD-Turbo-FP16": ref_imgs}

    variant_specs = [
        ("SD-Turbo-Naive-INT4-RTN",      dict(level=2, target_bpw=None, uniform_naive_bits=4, uniform_naive_group=64, use_h=False, vo=False)),
        ("SD-Turbo-VerifOpt-L0-Lossless",dict(level=0, target_bpw=None, uniform_naive_bits=None, uniform_naive_group=64, use_h=False, vo=False)),
        ("SD-Turbo-VerifOpt-L1-Accuracy",dict(level=1, target_bpw=4.90, uniform_naive_bits=None, uniform_naive_group=64, use_h=True,  vo=True)),
        ("SD-Turbo-VerifOpt-L2-SpeedBal",dict(level=2, target_bpw=4.35, uniform_naive_bits=None, uniform_naive_group=64, use_h=True,  vo=True)),
        ("SD-Turbo-VerifOpt-L3-Turbo",   dict(level=3, target_bpw=3.85, uniform_naive_bits=None, uniform_naive_group=64, use_h=True,  vo=True)),
    ]

    for vname, spec in variant_specs:
        with tempfile.TemporaryDirectory(prefix=f"vopt_sd_{vname}_") as td:
            t_b0 = time.perf_counter()
            u_dir = Path(td) / "unet"
            t_dir = Path(td) / "text_encoder"
            rep_u = optimize_state_dict(
                unet_sd_cpu, u_dir, level=spec["level"], target_bpw=spec["target_bpw"],
                component_name="unet", config=unet_cfg,
                hessians=(h_unet if spec["use_h"] else None), storage_mode="packed",
                enable_vo_rotation=spec["vo"],
                uniform_naive_bits=spec["uniform_naive_bits"],
                uniform_naive_group=spec["uniform_naive_group"],
                device=DEVICE,
            )
            rep_t = optimize_state_dict(
                te_sd_cpu, t_dir, level=spec["level"], target_bpw=spec["target_bpw"],
                component_name="text_encoder", config=te_cfg,
                hessians=(h_te if spec["use_h"] else None), storage_mode="packed",
                enable_vo_rotation=spec["vo"],
                uniform_naive_bits=spec["uniform_naive_bits"],
                uniform_naive_group=spec["uniform_naive_group"],
                device=DEVICE,
            )
            build_sec = time.perf_counter() - t_b0

            # Load fresh pipeline and swap UNet + TextEncoder with REAL packed low-VRAM modules!
            pipe = _load_fresh_pipe()
            if spec["level"] == 0 and spec["uniform_naive_bits"] is None:
                pipe.unet.load_state_dict(st_load_file(str(u_dir / "verifopt_packed.safetensors"), device=DEVICE), strict=True)
                pipe.text_encoder.load_state_dict(st_load_file(str(t_dir / "verifopt_packed.safetensors"), device=DEVICE), strict=True)
            else:
                st_u = load_packed_diffusion_module(pipe.unet, u_dir, device=DEVICE, dtype=torch.float16)
                st_t = load_packed_diffusion_module(pipe.text_encoder, t_dir, device=DEVICE, dtype=torch.float16)
                assert st_u["replaced_linear"] + st_u["replaced_conv2d"] > 100, f"UNet pack load failed: {st_u}"
                assert st_t["replaced_linear"] > 50, f"TextEncoder pack load failed: {st_t}"
            gc.collect()
            torch.cuda.empty_cache()

            imgs, lats, peak_vram, lat_ms = _run_sd_eval(pipe, SD_EVAL_PROMPTS, seeds)
            if vname in ("SD-Turbo-Naive-INT4-RTN", "SD-Turbo-VerifOpt-L1-Accuracy", "SD-Turbo-VerifOpt-L2-SpeedBal"):
                grid_images[vname] = imgs

            psnrs, ssims, maes, lmse = [], [], [], []
            for ri, ti, rl, tl in zip(ref_imgs, imgs, ref_lats, lats):
                m = compute_image_metrics(ri, ti)
                psnrs.append(m["psnr_db"])
                ssims.append(m["ssim"])
                maes.append(m["mae_255"])
                lmse.append(float(((rl - tl) ** 2).mean().item()))

            all_inf = all(math.isinf(x) for x in psnrs)
            psnr_mean = float("inf") if all_inf else float(np.mean([min(x, 100.0) for x in psnrs]))
            psnr_std = 0.0 if all_inf else float(np.std([min(x, 100.0) for x in psnrs]))

            opt_disk = int(rep_u["disk_bytes"]) + int(rep_t["disk_bytes"])
            tot_disk = opt_disk + vae_bytes
            tot_opt_params = int(rep_u["total_params"]) + int(rep_t["total_params"])
            eff_bpw = 8.0 * float(opt_disk) / max(float(tot_opt_params), 1.0)

            entry = {
                "disk_mib": round(tot_disk / 1048576.0, 2),
                "opt_comps_mib": round(opt_disk / 1048576.0, 2),
                "compression_ratio_total": round(float(orig_total_bytes) / max(float(tot_disk), 1.0), 3),
                "compression_ratio_opt": round(float(orig_opt_bytes) / max(float(opt_disk), 1.0), 3),
                "achieved_bpw": round(eff_bpw, 3),
                "peak_vram_mib": round(peak_vram, 1),
                "psnr_db_mean": psnr_mean if math.isinf(psnr_mean) else round(psnr_mean, 3),
                "psnr_db_std": round(psnr_std, 3),
                "ssim_mean": round(float(np.mean(ssims)), 5),
                "ssim_std": round(float(np.std(ssims)), 5),
                "mae_255_mean": round(float(np.mean(maes)), 4),
                "latent_mse_mean": round(float(np.mean(lmse)), 7),
                "latency_ms": round(lat_ms, 2),
                "build_time_sec": round(build_sec, 2),
                "unet_ldlq_tensors": rep_u.get("ldlq_tensors", 0),
                "unet_vo_rotated": rep_u.get("vo_rotation", {}).get("pairs_rotated", 0),
                "te_ldlq_tensors": rep_t.get("ldlq_tensors", 0),
                "unet_bit_hist": rep_u.get("bit_histogram", {}),
            }
            results["variants"][vname] = entry
            p_str = "inf" if math.isinf(psnr_mean) else f"{psnr_mean:.2f}+/-{psnr_std:.2f}"
            print(
                f"  [{vname:30s}] disk={entry['disk_mib']:6.1f} MiB ({entry['compression_ratio_opt']:.2f}x opt, {eff_bpw:.2f}b) | "
                f"VRAM={peak_vram:6.1f} MiB | PSNR={p_str:11s} dB | SSIM={entry['ssim_mean']:.4f} | "
                f"latMSE={entry['latent_mse_mean']:.5f} | {lat_ms:.1f}ms | build={build_sec:.1f}s"
            )
            del pipe
            gc.collect()
            torch.cuda.empty_cache()

    _save_sd_comparison_grid(grid_images, results["variants"], RESULTS_DIR / "sd_turbo_comparison_grid.png")
    del unet_sd_cpu, te_sd_cpu, h_unet, h_te, ref_imgs, grid_images
    gc.collect()
    torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Section 2: Real Diffusion LM Benchmark — Rhine-AI/basil-1b (basil_duodit)
# ---------------------------------------------------------------------------
BASIL_EVAL_PROMPTS = [
    ("math_1", "Solve for x: 3x^2 - 7x + 2 = 0. Factoring gives (3x - 1)(x - 2) = 0, so x = 1/3 or x = 2."),
    ("math_2", "Compute the integral of x^2 * exp(x) dx using integration by parts twice: (x^2 - 2x + 2) * exp(x) + C."),
    ("code_1", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2"),
    ("code_2", "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.data = {}"),
    ("eng_1",  "The thermodynamic efficiency of a reversible Carnot heat engine depends strictly on the reservoir temperatures."),
    ("eng_2",  "During the nineteenth century, advances in precision optics transformed astronomical observation across observatories."),
    ("jp_1",   "第一原理思考とは、物理的な事実から問題を分解し、本質的な制約を使い切ることである。"),
    ("jp_2",   "量子コンピュータの誤り訂正符号は、複数の物理量子ビットから論理量子ビットを構成する。"),
]

BASIL_CALIB_TEXTS = [
    "Sum of first n integers equals n*(n+1)/2. For n=10, sum=55. Prime numbers: 2, 3, 5, 7, 11, 13, 17, 19, 23.",
    "for i in range(len(items)):\n    acc += items[i] * weights[i]\nreturn acc / max(total, 1)",
    "Matrix multiplication C = A @ B has complexity O(M*N*K) and arithmetic intensity proportional to tile size.",
    "0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz +-*/=()[]{}<>:;,.?!@#$%^&*_",
    "光速は真空中で毎秒約299792458メートルであり、特殊相対性理論の基本定数である。",
    "A balanced binary tree maintains height O(log n) so search, insertion, and deletion remain logarithmic.",
]


def _corrupt_uniform_state(tokens: torch.Tensor, t_val: float, vocab_size: int, eps: float, seed: int) -> torch.Tensor:
    """Official Basil-1B log-linear uniform-state corruption on block 1 ([32:64]), keeping block 0 clean."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = tokens.clone()
    alpha_t = eps + (1.0 - eps) * (1.0 - t_val)
    B, S = out.shape
    mask = torch.rand((B, S - 32), generator=g) > alpha_t
    rand_toks = torch.randint(0, vocab_size, (B, S - 32), generator=g, dtype=torch.long)
    out[:, 32:] = torch.where(mask, rand_toks, out[:, 32:])
    return out


def _prepare_basil_eval_batches(tok, vocab_size: int, eps: float) -> list[dict[str, Any]]:
    pad_id = 1
    batches = []
    for t_idx, t_val in enumerate((0.1, 0.3, 0.5, 0.8)):
        seqs = []
        for _, text in BASIL_EVAL_PROMPTS:
            ids = tok.encode(text).ids[:64]
            if len(ids) < 64:
                ids = ids + [pad_id] * (64 - len(ids))
            seqs.append(ids)
        x_clean = torch.tensor(seqs, dtype=torch.long)
        x_noisy = _corrupt_uniform_state(x_clean, t_val, vocab_size, eps, seed=7000 + t_idx)
        t_mat = torch.zeros((len(seqs), 64), dtype=torch.float32)
        t_mat[:, 32:] = t_val
        g = torch.Generator(device="cpu").manual_seed(8000 + t_idx)
        s0 = torch.randn((len(seqs), 64, 2048), generator=g, dtype=torch.float32) * (2048 ** -0.5)
        batches.append({"t": t_val, "x": x_noisy, "t_mat": t_mat, "s0": s0})
    return batches


@torch.no_grad()
def _eval_basil_model(
    model,
    eval_batches: list[dict[str, Any]],
    ref_logits_by_t: dict[float, torch.Tensor] | None = None,
) -> tuple[dict[float, torch.Tensor], dict[str, Any]]:
    # Warmup 2 runs + peak VRAM + 5 warm timed runs on batch 0
    b0 = eval_batches[0]
    x0 = b0["x"].to(DEVICE)
    tm0 = b0["t_mat"].to(DEVICE)
    s0 = b0["s0"].to(device=DEVICE, dtype=torch.bfloat16)
    for _ in range(2):
        _ = model(x0, t_noise=tm0, s0_noise=s0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    logits_by_t: dict[float, torch.Tensor] = {}
    kld_by_t: dict[str, float] = {}
    top1_by_t: dict[str, float] = {}
    cos_by_t: dict[str, float] = {}

    for b in eval_batches:
        t_val = b["t"]
        xb = b["x"].to(DEVICE)
        tmb = b["t_mat"].to(DEVICE)
        s0b = b["s0"].to(device=DEVICE, dtype=torch.bfloat16)
        # Evaluate in mini-batches of 4 to stay super friendly on VRAM
        outs = []
        for s in range(0, xb.shape[0], 4):
            outs.append(model(xb[s : s + 4], t_noise=tmb[s : s + 4], s0_noise=s0b[s : s + 4]).float())
        logits = torch.cat(outs, dim=0)  # (8, 64, 65536) on GPU
        # Focus metrics on the denoised noisy block [:, 32:, :] (exact diffusion prediction target!)
        logits_blk = logits[:, 32:, :]

        if ref_logits_by_t is None:
            logits_by_t[t_val] = logits_blk.cpu()
        else:
            ref = ref_logits_by_t[t_val].to(DEVICE)
            # Exact KLD(P_ref || P_q) = sum P_ref * (log P_ref - log P_q)
            lp_ref = F.log_softmax(ref, dim=-1)
            lp_q = F.log_softmax(logits_blk, dim=-1)
            p_ref = lp_ref.exp()
            kld = float((p_ref * (lp_ref - lp_q)).sum(dim=-1).clamp(min=0.0).mean().item())
            top1 = float((ref.argmax(dim=-1) == logits_blk.argmax(dim=-1)).float().mean().item()) * 100.0
            cos = float(F.cosine_similarity(ref, logits_blk, dim=-1).mean().item())
            kld_by_t[str(t_val)] = round(kld, 6)
            top1_by_t[str(t_val)] = round(top1, 3)
            cos_by_t[str(t_val)] = round(cos, 6)
            del ref, lp_ref, lp_q, p_ref
        del logits, logits_blk

    torch.cuda.synchronize()
    peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)

    # 5 warm timed forward passes (bs=1, seq=64, full 29-block looped pass!)
    x1 = x0[:1]
    tm1 = tm0[:1]
    s01 = s0[:1]
    for _ in range(2):
        _ = model(x1, t_noise=tm1, s0_noise=s01)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        _ = model(x1, t_noise=tm1, s0_noise=s01)
    torch.cuda.synchronize()
    lat_ms = 1000.0 * (time.perf_counter() - t0) / 5.0

    metrics: dict[str, Any] = {
        "peak_vram_mib": round(peak_vram_mib, 1),
        "forward_latency_ms": round(lat_ms, 2),
    }
    if ref_logits_by_t is not None:
        metrics["mean_kld"] = round(float(np.mean(list(kld_by_t.values()))), 6)
        metrics["kld_by_t"] = kld_by_t
        metrics["top1_agreement_pct"] = round(float(np.mean(list(top1_by_t.values()))), 3)
        metrics["top1_by_t"] = top1_by_t
        metrics["logit_cosine_sim"] = round(float(np.mean(list(cos_by_t.values()))), 6)
    else:
        metrics["mean_kld"] = 0.0
        metrics["kld_by_t"] = {str(t): 0.0 for t in (0.1, 0.3, 0.5, 0.8)}
        metrics["top1_agreement_pct"] = 100.0
        metrics["top1_by_t"] = {str(t): 100.0 for t in (0.1, 0.3, 0.5, 0.8)}
        metrics["logit_cosine_sim"] = 1.0
    return logits_by_t, metrics


def _loop_bit_stats(manifest: dict[str, Any], loop_layers: set[int]) -> tuple[float, float]:
    l_bits, nl_bits = [], []
    for k, m in manifest.get("quantized_tensors", {}).items():
        if "layers." not in k:
            continue
        lid = int(k.split("layers.")[1].split(".")[0])
        (l_bits if lid in loop_layers else nl_bits).append(float(m["bits"]))
    return (
        round(sum(l_bits) / max(len(l_bits), 1), 3),
        round(sum(nl_bits) / max(len(nl_bits), 1), 3),
    )


def benchmark_basil_1b() -> dict[str, Any]:
    print("\n=== [2/3] Real Diffusion LM Benchmark: Rhine-AI/basil-1b (basil_duodit) ===")
    from tokenizers import Tokenizer

    src_dir = REPO_ROOT / "models" / "diffusion" / "basil-1b"
    info = inspect_diffusion_target(src_dir)
    cfg = info["config"]
    vocab_size = int(cfg["vocab_size"])
    eps = float(cfg.get("noise_eps", 1e-3))
    loop_layers = set(int(x) for x in cfg["loop_layers"])
    orig_bytes = (src_dir / "model.safetensors").stat().st_size
    tok = Tokenizer.from_file(str(src_dir / "tokenizer" / "tokenizer.json"))
    eval_batches = _prepare_basil_eval_batches(tok, vocab_size, eps)

    # 1. Baseline BF16 evaluation + fair uniform-noise calibration across t in {0.05, 0.25, 0.50, 0.75, 0.95}
    model = load_basil_duodit(src_dir, device=DEVICE, dtype=torch.bfloat16, load_weights=True)
    ref_logits_by_t, base_m = _eval_basil_model(model, eval_batches, ref_logits_by_t=None)
    print(
        f"  [Basil-1B-BF16] disk={orig_bytes/1048576:.1f} MiB | VRAM={base_m['peak_vram_mib']:.1f} MiB | "
        f"lat={base_m['forward_latency_ms']:.2f} ms"
    )

    # Fair uniform-noise calibration (ZERO overlap with eval!)
    t_cal = time.perf_counter()
    calib_seqs = []
    for txt in BASIL_CALIB_TEXTS:
        ids = tok.encode(txt).ids[:64]
        ids = ids + [1] * (64 - len(ids))
        calib_seqs.append(ids)
    # Plus 2 full-vocab uniform random token probes (intrinsic vocabulary fairness!)
    g_u = torch.Generator(device="cpu").manual_seed(555)
    for _ in range(2):
        calib_seqs.append(torch.randint(0, vocab_size, (64,), generator=g_u).tolist())
    x_cal_clean = torch.tensor(calib_seqs, dtype=torch.long)

    def _calib_forward():
        for ti, tv in enumerate((0.05, 0.25, 0.50, 0.75, 0.95)):
            xc = _corrupt_uniform_state(x_cal_clean, tv, vocab_size, eps, seed=9000 + ti).to(DEVICE)
            tm = torch.zeros((xc.shape[0], 64), device=DEVICE, dtype=torch.float32)
            tm[:, 32:] = tv
            gc_s = torch.Generator(device="cpu").manual_seed(9100 + ti)
            s0c = (torch.randn((xc.shape[0], 64, 2048), generator=gc_s) * (2048 ** -0.5)).to(device=DEVICE, dtype=torch.bfloat16)
            for s in range(0, xc.shape[0], 4):
                _ = model(xc[s : s + 4], t_noise=tm[s : s + 4], s0_noise=s0c[s : s + 4])

    h_basil = collect_module_hessians(model, _calib_forward, max_hessian_dim=2048, device=DEVICE)
    calib_sec = time.perf_counter() - t_cal
    print(f"  Fair uniform-noise calibration (5 timesteps): {len(h_basil)} Hessians collected in {calib_sec:.1f}s")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    sd_cpu = st_load_file(str(src_dir / "model.safetensors"), device="cpu")
    results: dict[str, Any] = {
        "model": "Rhine-AI/basil-1b (basil_duodit, 14 physical / 29 looped blocks, K=4)",
        "inspect": {
            "target_type": info["target_type"],
            "model_type": info["model_type"],
            "loop_layers": info["loop_layers"],
            "loop_inference_loops": info["loop_inference_loops"],
            "adaLN": info["adaLN"],
            "orig_mib": round(orig_bytes / 1048576.0, 2),
        },
        "calib_sec": round(calib_sec, 2),
        "eval_timesteps": [0.1, 0.3, 0.5, 0.8],
        "n_eval_prompts": len(BASIL_EVAL_PROMPTS),
        "variants": {},
    }
    results["variants"]["Basil-1B-BF16"] = {
        "disk_mib": round(orig_bytes / 1048576.0, 2),
        "compression_ratio": 1.0,
        "achieved_bpw": 16.0,
        **base_m,
        "build_time_sec": 0.0,
        "loop_avg_bits": 16.0,
        "non_loop_avg_bits": 16.0,
    }

    variant_specs = [
        ("Basil-1B-Naive-INT4-RTN",       dict(level=2, target_bpw=None, naive=4,    use_h=False, vo=False, loop_amp=False)),
        ("Basil-1B-VerifOpt-L0-Lossless", dict(level=0, target_bpw=None, naive=None, use_h=False, vo=False, loop_amp=True)),
        ("Basil-1B-VerifOpt-L1-Accuracy", dict(level=1, target_bpw=4.90, naive=None, use_h=True,  vo=True,  loop_amp=True)),
        ("Basil-1B-VerifOpt-L2-SpeedBal", dict(level=2, target_bpw=4.45, naive=None, use_h=True,  vo=True,  loop_amp=True)),
        ("Basil-1B-VerifOpt-L2-NoLoopAmp",dict(level=2, target_bpw=4.45, naive=None, use_h=True,  vo=True,  loop_amp=False)),
        ("Basil-1B-VerifOpt-L3-Turbo",    dict(level=3, target_bpw=3.85, naive=None, use_h=True,  vo=True,  loop_amp=True)),
    ]

    for vname, spec in variant_specs:
        with tempfile.TemporaryDirectory(prefix=f"vopt_basil_{vname}_") as td:
            t_b0 = time.perf_counter()
            rep = optimize_state_dict(
                sd_cpu, td, level=spec["level"], target_bpw=spec["target_bpw"],
                component_name="diffusion_lm", config=cfg,
                hessians=(h_basil if spec["use_h"] else None), storage_mode="packed",
                enable_vo_rotation=spec["vo"],
                enable_loop_amplification=spec["loop_amp"],
                uniform_naive_bits=spec["naive"],
                uniform_naive_group=64,
                device=DEVICE,
            )
            build_sec = time.perf_counter() - t_b0

            m_eval = load_basil_duodit(src_dir, device="cpu", dtype=torch.bfloat16, load_weights=False)
            if spec["level"] == 0 and spec["naive"] is None:
                sd_l0 = st_load_file(str(Path(td) / "verifopt_packed.safetensors"), device=DEVICE)
                inv_f = sd_l0["backbone.rotary_emb.inv_freq"].float().clone()
                m_eval.to(device=DEVICE, dtype=torch.bfloat16)
                m_eval.load_state_dict(sd_l0, strict=True)
                m_eval.backbone.rotary_emb.inv_freq.data = inv_f.to(device=DEVICE, dtype=torch.float32)
                del sd_l0
            else:
                inv_f = sd_cpu["backbone.rotary_emb.inv_freq"].float().clone()
                load_packed_diffusion_module(m_eval, td, device=DEVICE, dtype=torch.bfloat16)
                m_eval.backbone.rotary_emb.inv_freq.data = inv_f.to(device=DEVICE, dtype=torch.float32)
            gc.collect()
            torch.cuda.empty_cache()

            _, ev = _eval_basil_model(m_eval, eval_batches, ref_logits_by_t=ref_logits_by_t)
            lb, nlb = (16.0, 16.0) if (spec["level"] == 0 and spec["naive"] is None) else _loop_bit_stats(rep, loop_layers)
            entry = {
                "disk_mib": round(rep["disk_bytes"] / 1048576.0, 2),
                "compression_ratio": round(rep["compression_ratio"], 3),
                "achieved_bpw": round(rep["achieved_bpw"], 3),
                **ev,
                "build_time_sec": round(build_sec, 2),
                "ldlq_tensors": rep.get("ldlq_tensors", 0),
                "vo_rotated": rep.get("vo_rotation", {}).get("pairs_rotated", 0),
                "loop_avg_bits": lb,
                "non_loop_avg_bits": nlb,
                "bit_histogram": rep.get("bit_histogram", {}),
            }
            results["variants"][vname] = entry
            print(
                f"  [{vname:30s}] disk={entry['disk_mib']:6.1f} MiB ({entry['compression_ratio']:.2f}x, {entry['achieved_bpw']:.2f}b) | "
                f"VRAM={entry['peak_vram_mib']:6.1f} MiB | KLD={entry['mean_kld']:.5f} | "
                f"Top1={entry['top1_agreement_pct']:6.2f}% | Cos={entry['logit_cosine_sim']:.5f} | "
                f"loop={lb:.2f}b/non={nlb:.2f}b | {entry['forward_latency_ms']:.1f}ms"
            )
            del m_eval
            gc.collect()
            torch.cuda.empty_cache()

    del sd_cpu, h_basil, ref_logits_by_t
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    report_path = RESULTS_DIR / "diffusion_benchmark_report.json"
    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    report["cuda_kernels"] = benchmark_universal_cuda_kernels()
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["sd_turbo_benchmark"] = benchmark_sd_turbo()
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["basil_1b_benchmark"] = benchmark_basil_1b()
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== [3/3] OpenMOSS-Team/MOSS-Image-SFT Real-Schema Verification ===")
    report["moss_image_sft_schema"] = test_2_moss_image_sft_schema_verification()

    # Check remaining disk space
    usage = shutil.disk_usage(REPO_ROOT)
    report["disk_free_gb"] = round(usage.free / (1024 ** 3), 2)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report -> {report_path} (C: free = {report['disk_free_gb']:.2f} GB)")


if __name__ == "__main__":
    main()
