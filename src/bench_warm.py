"""
VerifOpt V3 — Interleaved A-B-B-A Warm Steady-State `llama-bench` Harness (`bench_warm.py`).

Eliminates cold-start P8->P0 boost-clock & thermal drift bias:
  1. 3-second GPU P0 boost pre-warm (small torch CUDA matmul loop).
  2. Symmetric mirrored order [M1, M2, ..., Mk, Mk, ..., M2, M1] canceling thermal drift to first order.
  3. Runs `llama-bench.exe -r 7 -p 512 -n 128 -o json`, DROPS `samples[0:2]` warmup, pools steady-state `samples[2:]` (n=10!).
  4. Logs `nvidia-smi` (sm_clock, mem_clock, temp_c, power_w) alongside mean +/- SD & effective weight BW!
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import torch


def prewarm_gpu(seconds: float = 2.5):
    if not torch.cuda.is_available():
        return
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        _ = a @ b
    torch.cuda.synchronize()
    del a, b
    torch.cuda.empty_cache()


def query_gpu_telemetry() -> dict[str, Any]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            return {
                "sm_mhz": float(parts[0]),
                "mem_mhz": float(parts[1]),
                "temp_c": float(parts[2]),
                "power_w": float(parts[3]),
            }
    except Exception:
        pass
    return {}


def mean_sd(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
    return m, sd


def benchmark_interleaved(
    models: list[str | Path],
    llama_bench: str | Path = "tools/llama-cpp/llama-bench.exe",
    reps: int = 7,
    drop: int = 2,
    n_prompt: int = 512,
    n_gen: int = 128,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run mirrored A-B-B-A warm benchmark across `models`, returning pooled steady-state stats."""
    paths = [Path(m) for m in models]
    for p in paths:
        assert p.exists(), f"Model not found: {p}"

    prewarm_gpu(2.5)
    # Mirrored A-B-...-K-K-...-B-A schedule cancels thermal drift!
    schedule = paths + list(reversed(paths))
    pooled: dict[str, dict[str, list[float]]] = {p.name: {"pp": [], "tg": []} for p in paths}
    telemetry: list[dict[str, Any]] = []

    for step_i, mp in enumerate(schedule):
        cmd = [
            str(llama_bench), "-m", str(mp),
            "-p", str(n_prompt), "-n", str(n_gen),
            "-r", str(reps), "-ngl", "99", "-o", "json",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = json.loads(res.stdout)
        tel = query_gpu_telemetry()
        telemetry.append({"step": step_i, "model": mp.name, **tel})
        for r in rows:
            samples = r.get("samples_ts") or [r["avg_ts"]]
            warm = samples[drop:] if len(samples) > drop else samples
            key = "pp" if r.get("n_prompt", 0) > 0 else "tg"
            pooled[mp.name][key].extend(float(x) for x in warm)

    summary: dict[str, Any] = {}
    print(f"\n[WarmBench A-B-B-A] reps={reps} drop={drop} (n={2*max(reps-drop,1)} pooled steady-state samples)")
    print(f"{'Model':42s} | {'Size MiB':>8s} | {'pp512 (tok/s)':>17s} | {'tg128 (tok/s)':>15s} | {'Eff BW GB/s':>11s}")
    for mp in paths:
        sz_bytes = mp.stat().st_size
        sz_mib = sz_bytes / (1024 * 1024)
        pp_m, pp_sd = mean_sd(pooled[mp.name]["pp"])
        tg_m, tg_sd = mean_sd(pooled[mp.name]["tg"])
        eff_bw = (sz_bytes / 1e9) * tg_m
        summary[mp.name] = {
            "path": str(mp),
            "size_mib": round(sz_mib, 2),
            "size_gb": round(sz_bytes / 1e9, 4),
            f"pp{n_prompt}_mean": round(pp_m, 1),
            f"pp{n_prompt}_sd": round(pp_sd, 1),
            f"tg{n_gen}_mean": round(tg_m, 1),
            f"tg{n_gen}_sd": round(tg_sd, 2),
            "eff_bw_gbs": round(eff_bw, 1),
            "n_samples": len(pooled[mp.name]["tg"]),
        }
        print(f"{mp.name:42s} | {sz_mib:8.1f} | {pp_m:9.1f} ± {pp_sd:5.1f} | {tg_m:7.1f} ± {tg_sd:4.1f} | {eff_bw:11.1f}")

    out = {"protocol": f"ABBA_r{reps}_drop{drop}", "models": summary, "telemetry": telemetry}
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--llama-bench", default="tools/llama-cpp/llama-bench.exe")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--drop", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    benchmark_interleaved(args.models, args.llama_bench, reps=args.reps, drop=args.drop, out_json=args.out)
