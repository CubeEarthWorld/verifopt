"""
VerifOpt V3 — Live Empirical Per-Qtype Hardware Calibrator (`hw_calibrator.py`).

Synthesizes minimal L2-exceeding (>120 MiB vs 48 MiB GB203 L2) valid Llama micro-GGUFs
with finite block scales for every GGML candidate type and benchmarks ALL of them in a
SINGLE `llama-bench.exe` invocation (~4-6s total, zero hardcoded bandwidth constants!).

Covers: iq3_xxs, iq3_s, q3_K, mxfp4, iq4_xs, q4_0, iq4_nl, q4_K, q5_K, q6_K, q8_0.
Outputs `results/hw_profile_<gpu>.json` with empirical `bw_eff_gbs`, `tg_us_per_mb`,
`pp_us_per_mparam`, and per-layer fixed launch overhead `t0_us_per_layer`.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ggml_codec import GGML_SPECS

CALIB_QTYPES = [
    "q4_0", "mxfp4", "iq4_nl", "iq4_xs", "q4_K", "q5_K", "q6_K", "q8_0",
    "iq3_s", "iq3_xxs", "q3_K",
]


def _make_valid_block(qname: str) -> bytes:
    """Create 1 valid aligned GGML block with small finite scale (ggml-cuda timing is data-independent)."""
    spec = GGML_SPECS[qname]
    b = bytearray(spec.type_size)
    # Small positive finite FP16 = 0.015625 (0x2200) -> avoids any Inf/NaN in attention softmax
    f16_small = struct.pack("<H", 0x2200)
    if qname in ("q4_0", "q8_0", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs"):
        b[0:2] = f16_small
    elif qname in ("q4_K", "q5_K"):
        b[0:2] = f16_small
        b[2:4] = f16_small
        b[4:16] = bytes([0x11] * 12)
    elif qname in ("q6_K", "q3_K"):
        b[-2:] = f16_small
    elif qname == "mxfp4":
        b[0] = 121  # E8M0 small finite scale
    return bytes(b)


def _gguf_kv_str(k: str, v: str) -> bytes:
    kb, vb = k.encode(), v.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb


def _gguf_kv_u32(k: str, v: int) -> bytes:
    kb = k.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)


def _gguf_kv_f32(k: str, v: float) -> bytes:
    kb = k.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<If", 6, v)


def _gguf_kv_str_arr(k: str, arr: list[str]) -> bytes:
    kb = k.encode()
    out = bytearray(struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 8, len(arr)))
    for s in arr:
        sb = s.encode()
        out += struct.pack("<Q", len(sb)) + sb
    return bytes(out)


def _gguf_kv_f32_arr(k: str, arr: list[float]) -> bytes:
    kb = k.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 6, len(arr)) + struct.pack(f"<{len(arr)}f", *arr)


def _gguf_kv_i32_arr(k: str, arr: list[int]) -> bytes:
    kb = k.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 5, len(arr)) + struct.pack(f"<{len(arr)}i", *arr)


def write_micro_gguf(
    out_path: Path,
    qname: str,
    n_layers: int = 6,
    d_model: int = 2048,
    d_ff: int = 8192,
    n_head: int = 16,
    n_kv: int = 4,
    vocab: int = 2048,
) -> tuple[int, int]:
    """
    Emit a minimal valid Llama-arch GGUF filled with `qname` linear weights (~180-400 MiB > 48 MiB L2).
    Returns (quantized_weight_bytes, quantized_param_count).
    """
    spec = GGML_SPECS[qname]
    qcode = int(spec.qtype)
    kv_dim = (d_model // n_head) * n_kv
    align = 32

    toks = [f"t{i}" for i in range(vocab)]
    kvs = [
        _gguf_kv_str("general.architecture", "llama"),
        _gguf_kv_str("general.name", f"micro_{qname}"),
        _gguf_kv_u32("general.alignment", align),
        _gguf_kv_u32("llama.block_count", n_layers),
        _gguf_kv_u32("llama.context_length", 1024),
        _gguf_kv_u32("llama.embedding_length", d_model),
        _gguf_kv_u32("llama.feed_forward_length", d_ff),
        _gguf_kv_u32("llama.attention.head_count", n_head),
        _gguf_kv_u32("llama.attention.head_count_kv", n_kv),
        _gguf_kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        _gguf_kv_f32("llama.rope.freq_base", 10000.0),
        _gguf_kv_str("tokenizer.ggml.model", "llama"),
        _gguf_kv_str_arr("tokenizer.ggml.tokens", toks),
        _gguf_kv_f32_arr("tokenizer.ggml.scores", [0.0] * vocab),
        _gguf_kv_i32_arr("tokenizer.ggml.token_type", [1] * vocab),
        _gguf_kv_u32("tokenizer.ggml.bos_token_id", 1),
        _gguf_kv_u32("tokenizer.ggml.eos_token_id", 2),
    ]

    # Tensor list: (name, gguf_dims [in, out], qcode, is_quant)
    tlist: list[tuple[str, tuple[int, ...], int, bool]] = [
        ("token_embd.weight", (d_model, vocab), qcode, True),
    ]
    for i in range(n_layers):
        tlist.extend([
            (f"blk.{i}.attn_norm.weight", (d_model,), 0, False),
            (f"blk.{i}.attn_q.weight", (d_model, d_model), qcode, True),
            (f"blk.{i}.attn_k.weight", (d_model, kv_dim), qcode, True),
            (f"blk.{i}.attn_v.weight", (d_model, kv_dim), qcode, True),
            (f"blk.{i}.attn_output.weight", (d_model, d_model), qcode, True),
            (f"blk.{i}.ffn_norm.weight", (d_model,), 0, False),
            (f"blk.{i}.ffn_gate.weight", (d_model, d_ff), qcode, True),
            (f"blk.{i}.ffn_up.weight", (d_model, d_ff), qcode, True),
            (f"blk.{i}.ffn_down.weight", (d_ff, d_model), qcode, True),
        ])
    tlist.append(("output_norm.weight", (d_model,), 0, False))
    tlist.append(("output.weight", (d_model, vocab), qcode, True))

    entries = []
    rel = 0
    q_bytes = 0
    q_params = 0
    for name, dims, code, is_q in tlist:
        rel = ((rel + align - 1) // align) * align
        nelems = 1
        for d in dims:
            nelems *= d
        nb = (nelems // spec.block_size) * spec.type_size if is_q else nelems * 4
        if is_q:
            q_bytes += nb
            q_params += nelems
        entries.append((name, dims, code, rel, nb, is_q))
        rel += nb

    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<IQQ", 3, len(entries), len(kvs))
    for kv in kvs:
        hdr += kv
    for name, dims, code, rel_off, _, _ in entries:
        nb_n = name.encode()
        hdr += struct.pack("<Q", len(nb_n)) + nb_n
        hdr += struct.pack("<I", len(dims))
        hdr += struct.pack(f"<{len(dims)}Q", *dims)
        hdr += struct.pack("<IQ", code, rel_off)
    hdr += b"\x00" * (((len(hdr) + align - 1) // align) * align - len(hdr))

    unit_blk = _make_valid_block(qname)
    # Build 4 MiB repeated slab for ultra-fast sequential write
    slab_q = unit_blk * max(1, (4 * 1024 * 1024) // len(unit_blk))
    f32_one = struct.pack("<f", 1.0) * d_model

    with open(out_path, "wb", buffering=16 * 1024 * 1024) as f:
        f.write(hdr)
        cur = 0
        for _, _, _, rel_off, nb, is_q in entries:
            if rel_off > cur:
                f.write(b"\x00" * (rel_off - cur))
                cur = rel_off
            if not is_q:
                f.write(f32_one[:nb])
            else:
                rem = nb
                while rem >= len(slab_q):
                    f.write(slab_q)
                    rem -= len(slab_q)
                if rem > 0:
                    f.write(slab_q[:rem])
            cur += nb
    return q_bytes, q_params


def calibrate_gpu(
    llama_bench: str | Path = "tools/llama-cpp/llama-bench.exe",
    out_json: str | Path = "results/hw_profile_rtx5070ti.json",
    qtypes: list[str] | None = None,
    n_layers: int = 6,
    reps: int = 4,
) -> dict[str, Any]:
    """Run empirical llama-bench calibration across all GGML types in a single warm run."""
    t0 = time.perf_counter()
    qtypes = qtypes or CALIB_QTYPES
    bench_exe = Path(llama_bench)
    assert bench_exe.exists(), f"llama-bench not found at {bench_exe}"

    with tempfile.TemporaryDirectory(prefix="verifopt_hwcal_") as tmpdir:
        tmp = Path(tmpdir)
        meta: dict[str, dict[str, Any]] = {}
        model_args: list[str] = []

        # Include a 2-layer q4_K probe alongside 6-layer models to solve exact per-layer fixed overhead T_0!
        p_small = tmp / "micro_q4_K_L2.gguf"
        b_s, par_s = write_micro_gguf(p_small, "q4_K", n_layers=2)
        meta[p_small.name] = {"qtype": "q4_K_L2", "q_bytes": b_s, "q_params": par_s, "n_layers": 2}
        model_args += ["-m", str(p_small)]

        for qn in qtypes:
            mp = tmp / f"micro_{qn}.gguf"
            qb, qp = write_micro_gguf(mp, qn, n_layers=n_layers)
            meta[mp.name] = {"qtype": qn, "q_bytes": qb, "q_params": qp, "n_layers": n_layers}
            model_args += ["-m", str(mp)]

        gen_s = time.perf_counter() - t0
        cmd = [
            str(bench_exe),
            *model_args,
            "-p", "512", "-n", "64", "-r", str(reps), "-ngl", "99", "-o", "json",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = json.loads(res.stdout)

    # Parse warm samples (drop sample[0] cold warmup!)
    parsed: dict[str, dict[str, Any]] = {}
    gpu_desc = "unknown"
    build_commit = "unknown"
    for r in rows:
        fname = Path(r["model_filename"]).name
        gpu_desc = r.get("gpu_info", gpu_desc)
        build_commit = r.get("build_commit", build_commit)
        samples = r.get("samples_ts") or [r["avg_ts"]]
        warm = samples[1:] if len(samples) > 1 else samples
        ts = float(np.median(warm))
        key = "pp512" if r.get("n_prompt", 0) > 0 else "tg64"
        parsed.setdefault(fname, {})[key] = ts

    # Extract per-token fixed intercept from L2 vs L6 q4_K (same token_embd/output, 4 extra layers)
    m_l2 = meta["micro_q4_K_L2.gguf"]
    m_l6 = meta["micro_q4_K.gguf"]
    t_l2_ms = 1000.0 / parsed["micro_q4_K_L2.gguf"]["tg64"]
    t_l6_ms = 1000.0 / parsed["micro_q4_K.gguf"]["tg64"]
    # Estimate fixed non-GEMV launch overhead (token_embd/output/graph overhead)
    d_bytes = m_l6["q_bytes"] - m_l2["q_bytes"]
    d_time_s = max((t_l6_ms - t_l2_ms) / 1000.0, 1e-6)
    q4k_marginal_bw = (d_bytes / 1e9) / d_time_s  # GB/s pure layer-weight BW!
    t_fixed_ms = max(t_l6_ms - (m_l6["q_bytes"] / 1e9) / q4k_marginal_bw * 1000.0, 0.0)
    t_fixed_per_layer_us = (t_fixed_ms * 1000.0) / n_layers

    profiles: dict[str, dict[str, float]] = {}
    for qn in qtypes:
        fn = f"micro_{qn}.gguf"
        if fn not in parsed:
            continue
        qb = meta[fn]["q_bytes"]
        qp = meta[fn]["q_params"]
        tg_ts = parsed[fn]["tg64"]
        pp_ts = parsed[fn]["pp512"]
        t_tok_ms = 1000.0 / tg_ts
        gemv_ms = max(t_tok_ms - t_fixed_ms, t_tok_ms * 0.4)
        bw_eff_gbs = (qb / 1e9) / (gemv_ms / 1000.0)
        whole_bw_gbs = (qb / 1e9) / (t_tok_ms / 1000.0)
        # tg latency per MiB of weights (us/MiB) and pp latency per M-param (us/M-param)
        tg_us_per_mb = (1024.0 * 1024.0) / (bw_eff_gbs * 1e9) * 1e6
        pp_ms_per_tok = 1000.0 / pp_ts
        pp_us_per_mparam = (pp_ms_per_tok * 1000.0) / (qp / 1e6)
        profiles[qn] = {
            "bpw": round(GGML_SPECS[qn].bpw, 4),
            "micro_tg64_ts": round(tg_ts, 1),
            "micro_pp512_ts": round(pp_ts, 1),
            "bw_eff_gbs": round(bw_eff_gbs, 1),
            "whole_bw_gbs": round(whole_bw_gbs, 1),
            "tg_us_per_mb": round(tg_us_per_mb, 3),
            "pp_us_per_mparam": round(pp_us_per_mparam, 4),
        }

    elapsed_s = time.perf_counter() - t0
    out = {
        "gpu": gpu_desc,
        "llama_cpp_commit": build_commit,
        "calib_elapsed_s": round(elapsed_s, 2),
        "synth_elapsed_s": round(gen_s, 2),
        "t_fixed_ms_micro": round(t_fixed_ms, 4),
        "t_fixed_us_per_layer": round(t_fixed_per_layer_us, 2),
        "q4k_marginal_bw_gbs": round(q4k_marginal_bw, 1),
        "qtypes": profiles,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[HWCalibrator] Calibrated {len(profiles)} GGML qtypes on {gpu_desc} ({build_commit}) in {elapsed_s:.2f}s (synth {gen_s:.2f}s)")
    print(f"{'qtype':8s} | {'bpw':>6s} | {'BW_eff GB/s':>11s} | {'tg64 t/s':>9s} | {'pp512 t/s':>10s} | {'tg us/MiB':>9s}")
    for qn, d in profiles.items():
        print(f"{qn:8s} | {d['bpw']:6.3f} | {d['bw_eff_gbs']:11.1f} | {d['micro_tg64_ts']:9.1f} | {d['micro_pp512_ts']:10.1f} | {d['tg_us_per_mb']:9.3f}")
    return out


def load_or_calibrate(
    profile_path: str | Path = "results/hw_profile_rtx5070ti.json",
    llama_bench: str | Path = "tools/llama-cpp/llama-bench.exe",
) -> dict[str, Any]:
    p = Path(profile_path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return calibrate_gpu(llama_bench=llama_bench, out_json=p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-bench", default="tools/llama-cpp/llama-bench.exe")
    ap.add_argument("--out", default="results/hw_profile_rtx5070ti.json")
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--reps", type=int, default=4)
    args = ap.parse_args()
    calibrate_gpu(args.llama_bench, args.out, n_layers=args.n_layers, reps=args.reps)
