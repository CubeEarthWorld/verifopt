"""
Step 10 Unified Benchmark & Champion Evaluation Runner for VerifOpt (V1-V12).

Subcommands:
  speed      - Unified same-session warm A-B-B-A llama-bench (reps=7, drop=2) -> results/v1_v12_unified_speed.json
  kv         - KV-cache quantization benchmark (f16/q8_0/q4_0 KLD + long-ctx speed + VRAM) -> results/v12_kv_quant_bench.json
  fairness   - Complete 4-Domain OOD Fairness KLD across all V6-V12 + baselines -> results/v1_v12_fairness_complete.json
  downstream - Incremental 5-trial (n=5) GPQA + Multi-IF + Docker TB2.1 runner with resume
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure src/ is on sys.path when invoked from repo root
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bench_warm import benchmark_interleaved, mean_sd, prewarm_gpu, query_gpu_telemetry

LLAMA_BENCH = Path("tools/llama-cpp/llama-bench.exe")
LLAMA_PPL = Path("tools/llama-cpp/llama-perplexity.exe")
WT2_TXT = Path("results/wikitext2_test.txt")

# ---------------------------------------------------------------------------
# Canonical Model Registries (Part 2, Part 3, Part 4, Part 5)
# ---------------------------------------------------------------------------
SPEED_LFM3: list[tuple[str, str]] = [
    ("LFM3-1.7B-BF16", "models/LFM3-1.7B-BF16.gguf"),
    ("LFM3-Official-Q4_K_M", "models/LFM3-1.7B-Q4_K_M.gguf"),
    ("LFM3-V6-Balanced", "models/v6/LFM3-V6-Balanced.gguf"),
    ("LFM3-V8-Balanced", "models/v8/LFM3-V8-Balanced.gguf"),
    ("LFM3-V9-Ultra38", "models/v9/LFM3-V9-Ultra38.gguf"),
    ("LFM3-V10-Turbo", "models/v10/LFM3-V10-Turbo.gguf"),
    ("LFM3-V11-Balanced", "models/v11/LFM3-V11-Balanced.gguf"),
    ("LFM3-V12-L1-Accuracy", "models/v12/LFM3-V12-L1-Accuracy.gguf"),
    ("LFM3-V12-L2-SpeedBal", "models/v12/LFM3-V12-L2-SpeedBal.gguf"),
    ("LFM3-V12-L3-Turbo", "models/v12/LFM3-V12-L3-Turbo.gguf"),
    ("LFM3-V12-L4-Ultra", "models/v12/LFM3-V12-L4-Ultra.gguf"),
]

SPEED_LFM2: list[tuple[str, str]] = [
    ("LFM2-2.6B-Exp-BF16", "models/lfm2/LFM2-2.6B-Exp-BF16.gguf"),
    ("LFM2-Liquid-Q4_K_M", "models/lfm2/LFM2-2.6B-Exp-Liquid-Q4_K_M.gguf"),
    ("LFM2-Unsloth-Q4_K_M", "models/lfm2/LFM2-2.6B-Exp-Unsloth-Q4_K_M.gguf"),
    ("LFM2-V6-Balanced", "models/v6/LFM2-V6-Balanced.gguf"),
    ("LFM2-V8-Balanced", "models/v8/LFM2-V8-Balanced.gguf"),
    ("LFM2-V9-Ultra37", "models/v9/LFM2-V9-Ultra37.gguf"),
    ("LFM2-V10-Turbo", "models/v10/LFM2-V10-Turbo.gguf"),
    ("LFM2-Unsloth-V10-Turbo", "models/v10/LFM2-Unsloth-V10-Turbo.gguf"),
    ("LFM2-Unsloth-V11-Opt", "models/v11/LFM2-Unsloth-V11-Opt.gguf"),
    ("LFM2-V12-L1-Accuracy", "models/v12/LFM2-V12-L1-Accuracy.gguf"),
    ("LFM2-V12-L2-SpeedBal", "models/v12/LFM2-V12-L2-SpeedBal.gguf"),
    ("LFM2-V12-L3-Turbo", "models/v12/LFM2-V12-L3-Turbo.gguf"),
    ("LFM2-Unsloth-V12-L0-Denoise", "models/v12/LFM2-Unsloth-V12-L0-Denoise.gguf"),
    ("LFM2-Unsloth-V12-L2-Opt", "models/v12/LFM2-Unsloth-V12-L2-Opt.gguf"),
]

KV_LFM3: list[tuple[str, str]] = [
    ("LFM3-Official-Q4_K_M", "models/LFM3-1.7B-Q4_K_M.gguf"),
    ("LFM3-V12-L1-Accuracy", "models/v12/LFM3-V12-L1-Accuracy.gguf"),
    ("LFM3-V12-L3-Turbo", "models/v12/LFM3-V12-L3-Turbo.gguf"),
]

KV_LFM2: list[tuple[str, str]] = [
    ("LFM2-Unsloth-Q4_K_M", "models/lfm2/LFM2-2.6B-Exp-Unsloth-Q4_K_M.gguf"),
    ("LFM2-V12-L1-Accuracy", "models/v12/LFM2-V12-L1-Accuracy.gguf"),
    ("LFM2-V12-L2-SpeedBal", "models/v12/LFM2-V12-L2-SpeedBal.gguf"),
    ("LFM2-Unsloth-V12-L0-Denoise", "models/v12/LFM2-Unsloth-V12-L0-Denoise.gguf"),
]

# Part 2: Exact 19 new models for 5-trial downstream evaluation (ordered V12 first, then V8/V10/V11/V9/V6)
DOWNSTREAM_LFM3: list[tuple[str, str, str]] = [
    ("LFM3-V12-L1-Accuracy", "lfm3_v12_l1_accuracy", "models/v12/LFM3-V12-L1-Accuracy.gguf"),
    ("LFM3-V12-L2-SpeedBal", "lfm3_v12_l2_speedbal", "models/v12/LFM3-V12-L2-SpeedBal.gguf"),
    ("LFM3-V12-L3-Turbo", "lfm3_v12_l3_turbo", "models/v12/LFM3-V12-L3-Turbo.gguf"),
    ("LFM3-V12-L4-Ultra", "lfm3_v12_l4_ultra", "models/v12/LFM3-V12-L4-Ultra.gguf"),
    ("LFM3-V11-Balanced", "lfm3_v11_balanced", "models/v11/LFM3-V11-Balanced.gguf"),
    ("LFM3-V10-Turbo", "lfm3_v10_turbo", "models/v10/LFM3-V10-Turbo.gguf"),
    ("LFM3-V9-Ultra38", "lfm3_v9_ultra38", "models/v9/LFM3-V9-Ultra38.gguf"),
    ("LFM3-V8-Balanced", "lfm3_v8_balanced", "models/v8/LFM3-V8-Balanced.gguf"),
    ("LFM3-V6-Balanced", "lfm3_v6_balanced", "models/v6/LFM3-V6-Balanced.gguf"),
]

DOWNSTREAM_LFM2: list[tuple[str, str, str]] = [
    ("LFM2-V12-L1-Accuracy", "lfm2_v12_l1_accuracy", "models/v12/LFM2-V12-L1-Accuracy.gguf"),
    ("LFM2-V12-L2-SpeedBal", "lfm2_v12_l2_speedbal", "models/v12/LFM2-V12-L2-SpeedBal.gguf"),
    ("LFM2-V12-L3-Turbo", "lfm2_v12_l3_turbo", "models/v12/LFM2-V12-L3-Turbo.gguf"),
    ("LFM2-Unsloth-V12-L0-Denoise", "lfm2_unsloth_v12_l0_denoise", "models/v12/LFM2-Unsloth-V12-L0-Denoise.gguf"),
    ("LFM2-Unsloth-V12-L2-Opt", "lfm2_unsloth_v12_l2_opt", "models/v12/LFM2-Unsloth-V12-L2-Opt.gguf"),
    ("LFM2-V10-Turbo", "lfm2_v10_turbo", "models/v10/LFM2-V10-Turbo.gguf"),
    ("LFM2-Unsloth-V10-Turbo", "lfm2_unsloth_v10_turbo", "models/v10/LFM2-Unsloth-V10-Turbo.gguf"),
    ("LFM2-V9-Ultra37", "lfm2_v9_ultra37", "models/v9/LFM2-V9-Ultra37.gguf"),
    ("LFM2-V8-Balanced", "lfm2_v8_balanced", "models/v8/LFM2-V8-Balanced.gguf"),
    ("LFM2-V6-Balanced", "lfm2_v6_balanced", "models/v6/LFM2-V6-Balanced.gguf"),
]


# ---------------------------------------------------------------------------
# Part 3: Unified Same-Session Warm A-B-B-A llama-bench
# ---------------------------------------------------------------------------
def _run_abba_speed(models: list[tuple[str, str]], reps: int = 7, drop: int = 2, n_prompt: int = 512, n_gen: int = 128) -> dict[str, Any]:
    """Mirrored A-B-B-A warm benchmark with per-step P0 clock keep-alive and raw sample logging."""
    for _, mp in models:
        assert Path(mp).exists(), f"Model not found: {mp}"
    prewarm_gpu(2.5)
    schedule = list(models) + list(reversed(models))
    pooled: dict[str, dict[str, list[float]]] = {lb: {"pp": [], "tg": []} for lb, _ in models}
    telemetry: list[dict[str, Any]] = []
    for step_i, (lb, mp) in enumerate(schedule):
        prewarm_gpu(0.5)  # Keep RTX 5070 Ti pinned in P0 boost across disk loads
        cmd = [
            str(LLAMA_BENCH), "-m", mp,
            "-p", str(n_prompt), "-n", str(n_gen),
            "-r", str(reps), "-ngl", "99", "-o", "json",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = json.loads(res.stdout)
        tel = query_gpu_telemetry()
        telemetry.append({"step": step_i, "label": lb, **tel})
        for r in rows:
            samples = [float(x) for x in (r.get("samples_ts") or [r["avg_ts"]])]
            warm = samples[drop:] if len(samples) > drop else samples
            key = "pp" if r.get("n_prompt", 0) > 0 else "tg"
            pooled[lb][key].extend(warm)

    summary: dict[str, Any] = {}
    print(f"\n[WarmBench A-B-B-A] reps={reps} drop={drop} (n={2*max(reps-drop,1)} pooled steady-state samples)", flush=True)
    print(f"{'Model':32s} | {'Size MiB':>8s} | {'pp512 (tok/s)':>17s} | {'tg128 (tok/s)':>15s} | {'Eff BW GB/s':>11s}", flush=True)
    for lb, mp in models:
        sz_bytes = Path(mp).stat().st_size
        sz_mib = sz_bytes / (1024 * 1024)
        pp_m, pp_sd = mean_sd(pooled[lb]["pp"])
        tg_m, tg_sd = mean_sd(pooled[lb]["tg"])
        eff_bw = (sz_bytes / 1e9) * tg_m
        summary[lb] = {
            "path": mp,
            "size_mib": round(sz_mib, 2),
            "size_gb": round(sz_bytes / 1e9, 4),
            f"pp{n_prompt}_mean": round(pp_m, 1),
            f"pp{n_prompt}_sd": round(pp_sd, 1),
            f"pp{n_prompt}_samples": [round(x, 1) for x in pooled[lb]["pp"]],
            f"tg{n_gen}_mean": round(tg_m, 1),
            f"tg{n_gen}_sd": round(tg_sd, 2),
            f"tg{n_gen}_samples": [round(x, 2) for x in pooled[lb]["tg"]],
            "eff_bw_gbs": round(eff_bw, 1),
            "n_samples": len(pooled[lb]["tg"]),
        }
        print(f"{lb:32s} | {sz_mib:8.1f} | {pp_m:9.1f} ± {pp_sd:5.1f} | {tg_m:7.1f} ± {tg_sd:4.1f} | {eff_bw:11.1f}", flush=True)
    return {"models": summary, "telemetry": telemetry}


def _attach_rel(labeled: dict[str, Any], refs: dict[str, str]) -> dict[str, Any]:
    for ref_name, ref_label in refs.items():
        r_pp = labeled[ref_label]["pp512_mean"]
        r_tg = labeled[ref_label]["tg128_mean"]
        for lb, row in labeled.items():
            row[f"pp512_vs_{ref_name}_pct"] = round(100.0 * (row["pp512_mean"] - r_pp) / r_pp, 2)
            row[f"tg128_vs_{ref_name}_pct"] = round(100.0 * (row["tg128_mean"] - r_tg) / r_tg, 2)
    return labeled


def run_unified_speed(reps: int = 7, drop: int = 2, out_path: str = "results/v1_v12_unified_speed.json") -> None:
    print("=== [Part 3] Unified Same-Session Warm A-B-B-A llama-bench ===", flush=True)
    lfm3_raw = _run_abba_speed(SPEED_LFM3, reps=reps, drop=drop)
    lfm2_raw = _run_abba_speed(SPEED_LFM2, reps=reps, drop=drop)

    out = {
        "protocol": f"ABBA_r{reps}_drop{drop}",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lfm3": {
            "models": _attach_rel(lfm3_raw["models"], {"official_q4km": "LFM3-Official-Q4_K_M"}),
            "telemetry": lfm3_raw["telemetry"],
        },
        "lfm2": {
            "models": _attach_rel(
                lfm2_raw["models"],
                {"unsloth_q4km": "LFM2-Unsloth-Q4_K_M", "liquid_q4km": "LFM2-Liquid-Q4_K_M"},
            ),
            "telemetry": lfm2_raw["telemetry"],
        },
    }
    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Part 4: KV-Cache Quantization Benchmark (f16 / q8_0 / q4_0)
# ---------------------------------------------------------------------------
def _parse_ppl_kld(txt: str) -> dict[str, Any]:
    def _m(pat: str) -> tuple[float | None, float | None]:
        m = re.search(pat, txt)
        if not m:
            return None, None
        g1 = float(m.group(1))
        g2 = float(m.group(2)) if m.lastindex and m.lastindex >= 2 else None
        return g1, g2

    mean_kld, mean_se = _m(r"Mean\s+KLD:\s+([0-9.]+)\s+±\s+([0-9.]+)")
    if mean_kld is None:
        mean_kld, mean_se = _m(r"Mean\s+KLD:\s+([0-9.]+)\s+\+/-\s+([0-9.]+)")
    if mean_kld is None:
        mean_kld, _ = _m(r"Mean\s+KLD:\s+([0-9.]+)")
    max_kld, _ = _m(r"Maximum\s+KLD:\s+([0-9.]+)")
    p99_kld, _ = _m(r"99\.0%\s+KLD:\s+([0-9.]+)")
    p95_kld, _ = _m(r"95\.0%\s+KLD:\s+([0-9.]+)")
    p90_kld, _ = _m(r"90\.0%\s+KLD:\s+([0-9.]+)")
    med_kld, _ = _m(r"Median\s+KLD:\s+([0-9.]+)")
    top1, top1_se = _m(r"Same top p:\s+([0-9.]+)\s+±\s+([0-9.]+)")
    if top1 is None:
        top1, top1_se = _m(r"Same top p:\s+([0-9.]+)\s+\+/-\s+([0-9.]+)")
    if top1 is None:
        top1, _ = _m(r"Same top p:\s+([0-9.]+)")
    ppl_q, ppl_q_se = _m(r"Mean PPL\(Q\)\s*:\s+([0-9.]+)\s+±\s+([0-9.]+)")
    return {
        "mean_kld": mean_kld,
        "mean_kld_se": mean_se,
        "p99_kld": p99_kld,
        "p95_kld": p95_kld,
        "p90_kld": p90_kld,
        "median_kld": med_kld,
        "max_kld": max_kld,
        "same_top1_pct": top1,
        "same_top1_se": top1_se,
        "ppl_q": ppl_q,
    }


def _measure_kv_vram_mib(model_path: str, kv_type: str, ctx_len: int = 2048) -> dict[str, Any]:
    cmd = [
        str(LLAMA_PPL), "-m", model_path, "-f", str(WT2_TXT),
        "--chunks", "1", "-c", str(ctx_len), "-ngl", "99",
        "-fa", "on", "-ctk", kv_type, "-ctv", kv_type, "-v",
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    # Parse all `llama_kv_cache: size = X.XX MiB ( N cells, L layers, ...), K (t): A MiB, V (t): B MiB`
    caches = []
    for m in re.finditer(
        r"llama_kv_cache:\s+size\s*=\s*([0-9.]+)\s*MiB\s*\(\s*(\d+)\s*cells,\s*(\d+)\s*layers[^)]*\),\s*K\s*\(([^)]+)\):\s*([0-9.]+)\s*MiB,\s*V\s*\(([^)]+)\):\s*([0-9.]+)\s*MiB",
        r.stdout,
    ):
        caches.append({
            "total_mib": float(m.group(1)),
            "cells": int(m.group(2)),
            "layers": int(m.group(3)),
            "type_k": m.group(4),
            "k_mib": float(m.group(5)),
            "type_v": m.group(6),
            "v_mib": float(m.group(7)),
        })
    return {
        "ctx": ctx_len,
        "total_kv_mib": round(sum(c["total_mib"] for c in caches), 3),
        "caches": caches,
    }


def _run_kv_kld_one(model_path: str, base_kld: str, kv_type: str, chunks: int = 64) -> dict[str, Any]:
    t0 = time.perf_counter()
    cmd = [
        str(LLAMA_PPL), "-m", model_path, "-f", str(WT2_TXT),
        "--chunks", str(chunks), "--kl-divergence", "--kl-divergence-base", base_kld,
        "-ngl", "99", "-fa", "on", "-ctk", kv_type, "-ctv", kv_type,
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", check=True)
    parsed = _parse_ppl_kld(r.stdout)
    parsed["elapsed_s"] = round(time.perf_counter() - t0, 2)
    parsed["chunks"] = chunks
    parsed["kv_type"] = kv_type
    return parsed


def _run_kv_speed_session(models: list[tuple[str, str]], kv_types: list[str], reps: int = 7, drop: int = 2) -> dict[str, Any]:
    prewarm_gpu(2.5)
    pairs = [(lb, mp, kv) for lb, mp in models for kv in kv_types]
    schedule = pairs + list(reversed(pairs))
    pooled: dict[tuple[str, str], dict[str, list[float]]] = {
        (lb, kv): {"pp2048_d0": [], "pp2048_d2048": [], "tg128_d0": [], "tg128_d2048": []}
        for lb, _, kv in pairs
    }
    telemetry = []
    for step_i, (lb, mp, kv) in enumerate(schedule):
        prewarm_gpu(0.4)
        cmd = [
            str(LLAMA_BENCH), "-m", mp, "-fa", "1",
            "-ctk", kv, "-ctv", kv,
            "-p", "2048", "-n", "128", "-d", "0,2048",
            "-r", str(reps), "-ngl", "99", "-o", "json",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = json.loads(res.stdout)
        tel = query_gpu_telemetry()
        telemetry.append({"step": step_i, "label": lb, "kv_type": kv, **tel})
        for r in rows:
            samples = r.get("samples_ts") or [r["avg_ts"]]
            warm = samples[drop:] if len(samples) > drop else samples
            d = int(r.get("n_depth", 0))
            if int(r.get("n_prompt", 0)) > 0:
                key = f"pp2048_d{d}"
            else:
                key = f"tg128_d{d}"
            pooled[(lb, kv)][key].extend(float(x) for x in warm)

    out_models: dict[str, Any] = {}
    for lb, mp in models:
        out_models[lb] = {}
        for kv in kv_types:
            entry: dict[str, Any] = {"n_samples": len(pooled[(lb, kv)]["tg128_d0"])}
            for k in ("pp2048_d0", "pp2048_d2048", "tg128_d0", "tg128_d2048"):
                m, sd = mean_sd(pooled[(lb, kv)][k])
                entry[f"{k}_mean"] = round(m, 1)
                entry[f"{k}_sd"] = round(sd, 2)
            out_models[lb][kv] = entry
    return {"models": out_models, "telemetry": telemetry}


def run_kv_benchmark(chunks: int = 64, reps: int = 7, drop: int = 2, out_path: str = "results/v12_kv_quant_bench.json") -> None:
    print("=== [Part 4] KV-Cache Quantization Benchmark (f16 / q8_0 / q4_0) ===", flush=True)
    kv_types = ["f16", "q8_0", "q4_0"]
    out: dict[str, Any] = {
        "protocol": {
            "kld": f"llama-perplexity --chunks {chunks} -fa on -ctk <t> -ctv <t> vs BF16 F16-KV logits",
            "speed": f"ABBA warm llama-bench -fa 1 -ctk <t> -ctv <t> -p 2048 -n 128 -d 0,2048 -r {reps} drop {drop}",
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    for fam, models, base_kld in [
        ("lfm3", KV_LFM3, "results/base_bf16.kld"),
        ("lfm2", KV_LFM2, "results/lfm2_bf16.kld"),
    ]:
        print(f"\n--- Family: {fam.upper()} ---", flush=True)
        # 1. Measure exact KV VRAM once per family (at ctx=2048 and ctx=4096)
        vram: dict[str, Any] = {}
        sample_mp = models[0][1]
        for kv in kv_types:
            v2k = _measure_kv_vram_mib(sample_mp, kv, ctx_len=2048)
            v4k = _measure_kv_vram_mib(sample_mp, kv, ctx_len=4096)
            vram[kv] = {"ctx2048_mib": v2k["total_kv_mib"], "ctx4096_mib": v4k["total_kv_mib"], "detail_2048": v2k["caches"]}
        f16_2k = vram["f16"]["ctx2048_mib"]
        f16_4k = vram["f16"]["ctx4096_mib"]
        for kv in kv_types:
            vram[kv]["saving_ctx2048_pct"] = round(100.0 * (1.0 - vram[kv]["ctx2048_mib"] / max(f16_2k, 1e-9)), 2)
            vram[kv]["saving_ctx4096_pct"] = round(100.0 * (1.0 - vram[kv]["ctx4096_mib"] / max(f16_4k, 1e-9)), 2)
        print(f"  [KV VRAM {fam.upper()}] f16={f16_2k:.2f}MiB(@2k)/{f16_4k:.2f}MiB(@4k) | "
              f"q8_0={vram['q8_0']['ctx2048_mib']:.2f}MiB (-{vram['q8_0']['saving_ctx2048_pct']}%) | "
              f"q4_0={vram['q4_0']['ctx2048_mib']:.2f}MiB (-{vram['q4_0']['saving_ctx2048_pct']}%)", flush=True)

        # 2. Accuracy: 64-chunk WT2 KLD
        kld_res: dict[str, Any] = {}
        for lb, mp in models:
            kld_res[lb] = {}
            for kv in kv_types:
                r = _run_kv_kld_one(mp, base_kld, kv, chunks=chunks)
                kld_res[lb][kv] = r
                print(
                    f"  [KV KLD] {lb:28s} {kv:4s} | Mean={r['mean_kld']:.6f} | p99={r['p99_kld']:.6f} | Top1={r['same_top1_pct']:.3f}% ({r['elapsed_s']}s)",
                    flush=True,
                )
            f16_m = kld_res[lb]["f16"]["mean_kld"]
            f16_p99 = kld_res[lb]["f16"]["p99_kld"]
            f16_t1 = kld_res[lb]["f16"]["same_top1_pct"]
            kld_res[lb]["deltas"] = {
                "q8_0_minus_f16_kld": round(kld_res[lb]["q8_0"]["mean_kld"] - f16_m, 6),
                "q4_0_minus_f16_kld": round(kld_res[lb]["q4_0"]["mean_kld"] - f16_m, 6),
                "q8_0_minus_f16_p99": round(kld_res[lb]["q8_0"]["p99_kld"] - f16_p99, 6),
                "q4_0_minus_f16_p99": round(kld_res[lb]["q4_0"]["p99_kld"] - f16_p99, 6),
                "q8_0_minus_f16_top1": round(kld_res[lb]["q8_0"]["same_top1_pct"] - f16_t1, 3),
                "q4_0_minus_f16_top1": round(kld_res[lb]["q4_0"]["same_top1_pct"] - f16_t1, 3),
            }

        # 3. Long-Context Speed (same-session warm A-B-B-A)
        speed_res = _run_kv_speed_session(models, kv_types, reps=reps, drop=drop)
        for lb, _ in models:
            for kv in kv_types:
                s = speed_res["models"][lb][kv]
                print(
                    f"  [KV SPD] {lb:28s} {kv:4s} | pp2048@0={s['pp2048_d0_mean']:8.1f} | "
                    f"tg128@0={s['tg128_d0_mean']:6.1f}±{s['tg128_d0_sd']:4.1f} | "
                    f"tg128@2048={s['tg128_d2048_mean']:6.1f}±{s['tg128_d2048_sd']:4.1f}",
                    flush=True,
                )

        out[fam] = {"kv_vram": vram, "kld": kld_res, "speed": speed_res}
        # Save incrementally after each family
        Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nSaved {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Part 5a: Complete 4-Domain OOD Fairness KLD (Zero Missing Cells!)
# ---------------------------------------------------------------------------
def run_fairness_complete(out_path: str = "results/v1_v12_fairness_complete.json") -> None:
    from eval_fairness_kld import evaluate_models_4domain, save_eval_corpus

    print("=== [Part 5a] Complete 4-Domain OOD Fairness KLD (q8_1 + fp32) ===", flush=True)
    save_eval_corpus("results/fairness_eval_4domain.json")

    lfm3_cands = [(lb, mp) for lb, mp in SPEED_LFM3 if "BF16" not in lb]
    lfm2_cands = [(lb, mp) for lb, mp in SPEED_LFM2 if "BF16" not in lb]

    out: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lfm3": {},
        "lfm2": {},
    }
    for pol in ("q8_1", "none"):
        print(f"\n--- LFM3 4-Domain (act_quant={pol}) ---", flush=True)
        out["lfm3"][pol] = evaluate_models_4domain(
            "models/LFM3-1.7B-BF16.gguf", lfm3_cands, act_quant_policy=pol
        )
        print(f"\n--- LFM2 4-Domain (act_quant={pol}) ---", flush=True)
        out["lfm2"][pol] = evaluate_models_4domain(
            "models/lfm2/LFM2-2.6B-Exp-BF16.gguf", lfm2_cands, act_quant_policy=pol
        )
        Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Part 2: Incremental 5-Trial Downstream Runner (GPQA + Multi-IF + TB2.1)
# ---------------------------------------------------------------------------
def _is_valid_r5(path: Path, expected_runs: int = 5) -> bool:
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return (
            int(d.get("runs", 0)) >= expected_runs
            and len(d.get("gpqa_stats", {}).get("runs", [])) >= expected_runs
            and len(d.get("multi_if_avg_stats", {}).get("runs", [])) >= expected_runs
        )
    except Exception:
        return False


def _is_valid_tb21(path: Path, expected_runs: int = 5) -> bool:
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return (
            int(d.get("runs", 0)) >= expected_runs
            and len(d.get("full_pass_stats", {}).get("runs", [])) >= expected_runs
            and int(d.get("n_tasks", 0)) >= 10
        )
    except Exception:
        return False


def _run_suite_one(tag: str, mpath: str, out_r5: Path, runs: int = 5, slots: int = 16, port: int = 18080) -> None:
    # Call unmodified src/eval_suite.py with exact baseline flags (--slots 16, ctx=65536 -> 4096/slot, 0 timeouts)
    cmd = [
        sys.executable, "src/eval_suite.py",
        "--model", mpath, "--tag", tag,
        "--gpqa-limit", "64", "--multiif-limit", "60",
        "--runs", str(runs), "--slots", str(slots),
        "--port", str(port), "--out", str(out_r5),
    ]
    subprocess.run(cmd, check=True)


def run_downstream(
    family: str = "all",
    mode: str = "suite",
    runs: int = 5,
    slots: int = 16,
    tb_workers: int = 4,
    only_slugs: list[str] | None = None,
) -> None:
    targets: list[tuple[str, str, str]] = []
    if family in ("all", "lfm3"):
        targets.extend(DOWNSTREAM_LFM3)
    if family in ("all", "lfm2"):
        targets.extend(DOWNSTREAM_LFM2)
    if only_slugs:
        s_set = set(only_slugs)
        targets = [t for t in targets if t[1] in s_set or t[0] in s_set]

    print(f"=== [Part 2] Downstream Runner (mode={mode}, family={family}, models={len(targets)}, runs={runs}, slots={slots}) ===", flush=True)
    for idx, (tag, slug, mpath) in enumerate(targets, 1):
        if mode in ("suite", "both"):
            out_r5 = Path(f"results/r5_{slug}.json")
            if _is_valid_r5(out_r5, runs):
                print(f"[{idx}/{len(targets)}] SKIP eval_suite {tag} (already valid: {out_r5})", flush=True)
            else:
                t0 = time.perf_counter()
                print(f"\n[{idx}/{len(targets)}] START eval_suite {tag} ({mpath}) ...", flush=True)
                _run_suite_one(tag, mpath, out_r5, runs=runs, slots=slots, port=18080)
                print(f"[{idx}/{len(targets)}] DONE eval_suite {tag} in {time.perf_counter() - t0:.1f}s -> {out_r5}", flush=True)

        if mode in ("tb21", "both"):
            out_tb = Path(f"results/tb21_r5_{slug}.json")
            if _is_valid_tb21(out_tb, runs):
                print(f"[{idx}/{len(targets)}] SKIP eval_tb21 {tag} (already valid: {out_tb})", flush=True)
            else:
                cmd = [
                    sys.executable, "src/eval_tb21.py",
                    "--model", mpath, "--tag", tag,
                    "--runs", str(runs), "--workers", str(tb_workers),
                    "--port", "18082", "--out", str(out_tb),
                ]
                last_err: Exception | None = None
                for attempt in range(1, 5):
                    t0 = time.perf_counter()
                    print(f"\n[{idx}/{len(targets)}] START eval_tb21 {tag} ({mpath}) [attempt {attempt}/4] ...", flush=True)
                    try:
                        subprocess.run(cmd, check=True)
                        subprocess.run(["docker", "container", "prune", "-f"], capture_output=True)
                        print(f"[{idx}/{len(targets)}] DONE eval_tb21 {tag} in {time.perf_counter() - t0:.1f}s -> {out_tb}", flush=True)
                        last_err = None
                        break
                    except subprocess.CalledProcessError as e:
                        last_err = e
                        print(f"[{idx}/{len(targets)}] WARN eval_tb21 {tag} attempt {attempt} failed (rc={e.returncode}); cleaning containers & waiting 60s before retry...", flush=True)
                        # Ensure Docker Desktop is alive and clean any orphaned tb21 containers
                        chk = subprocess.run(["docker", "images"], capture_output=True)
                        if chk.returncode != 0:
                            dd = Path.home() / "AppData/Local/Programs/DockerDesktop/Docker Desktop.exe"
                            if dd.exists():
                                subprocess.Popen([str(dd)])
                            for _ in range(60):
                                if subprocess.run(["docker", "images"], capture_output=True).returncode == 0:
                                    break
                                time.sleep(2)
                        ps = subprocess.run(["docker", "ps", "-a", "--filter", "name=tb21-run-", "-q"], capture_output=True, text=True)
                        if ps.returncode == 0:
                            cids = [c.strip() for c in ps.stdout.splitlines() if c.strip()]
                            if cids:
                                subprocess.run(["docker", "rm", "-f", *cids], capture_output=True)
                            subprocess.run(["docker", "container", "prune", "-f"], capture_output=True)
                        time.sleep(60)
                if last_err is not None:
                    raise last_err


def main() -> None:
    ap = argparse.ArgumentParser(description="VerifOpt Step 10 Benchmark Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_spd = sub.add_parser("speed")
    p_spd.add_argument("--reps", type=int, default=7)
    p_spd.add_argument("--drop", type=int, default=2)
    p_spd.add_argument("--out", default="results/v1_v12_unified_speed.json")

    p_kv = sub.add_parser("kv")
    p_kv.add_argument("--chunks", type=int, default=64)
    p_kv.add_argument("--reps", type=int, default=7)
    p_kv.add_argument("--drop", type=int, default=2)
    p_kv.add_argument("--out", default="results/v12_kv_quant_bench.json")

    p_fair = sub.add_parser("fairness")
    p_fair.add_argument("--out", default="results/v1_v12_fairness_complete.json")

    p_ds = sub.add_parser("downstream")
    p_ds.add_argument("--family", default="all", choices=["all", "lfm3", "lfm2"])
    p_ds.add_argument("--mode", default="suite", choices=["suite", "tb21", "both"])
    p_ds.add_argument("--runs", type=int, default=5)
    p_ds.add_argument("--slots", type=int, default=16)
    p_ds.add_argument("--tb-workers", type=int, default=4)
    p_ds.add_argument("--only", nargs="*", default=None)

    args = ap.parse_args()
    if args.cmd == "speed":
        run_unified_speed(reps=args.reps, drop=args.drop, out_path=args.out)
    elif args.cmd == "kv":
        run_kv_benchmark(chunks=args.chunks, reps=args.reps, drop=args.drop, out_path=args.out)
    elif args.cmd == "fairness":
        run_fairness_complete(out_path=args.out)
    elif args.cmd == "downstream":
        run_downstream(
            family=args.family, mode=args.mode, runs=args.runs,
            slots=args.slots, tb_workers=args.tb_workers, only_slugs=args.only,
        )


if __name__ == "__main__":
    main()
