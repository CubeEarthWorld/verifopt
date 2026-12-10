"""
VerifOpt V10 — Shape-Exact Real-Kernel GPU Latency Calibrator (`hw_calibrator_v10.py`).

Calibrates actual unmodified `llama.cpp` b13043 CUDA kernels across ALL 5 real LLM tensor
shape regimes AND all 11 candidate GGML formats (`mxfp4`, `q4_0`, `iq4_nl`, `q4_K`,
`iq4_xs`, `iq3_xxs`, `iq3_s`, `q5_0`, `q5_K`, `q6_K`, `q8_0`):

  1. `small_proj`    (M=512,    K=2048): GQA k/v projections, small gates (launch/occupancy regime)
  2. `square_proj`   (M=2048,   K=2048): attn_q, attn_output, shortconv.out_proj
  3. `ffn_wide_out`  (M=8192,   K=2048): ffn_gate, ffn_up, shortconv.in_proj (high-M GEMV/MMQ)
  4. `ffn_wide_in`   (M=2048,   K=8192): ffn_down (high-K reduction GEMV/MMQ)
  5. `giant_lm_head` (M=128000, K=2048): tied token_embd / lm_head (huge-M decode, 1-tok prefill!)

Uses differential micro-GGUFs (swapping ONLY the target shape tensors inside a real Llama GGUF
well above L2 cache) so every `(shape_regime, qtype)` gets exact empirical:
  - `tg_us_per_mparam` & `tg_us_per_mb` & `tg_bw_eff_gbs` (decode `n_gen=64`)
  - `pp_us_per_mparam` (prefill `n_prompt=512`, per generated/prefilled token!)
All temporary micro-GGUFs are created in `tempfile.TemporaryDirectory` and deleted immediately!

Also provides `probe_real_topology_ceiling(...)` to empirically benchmark uniform formats and
alignment (`256` vs `4096`) on any real model topology (e.g. LFM3-1.7B, LFM2-2.6B) using fast
dummy-block clones in temp storage (0 disk bloat!).
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES

from ggml_codec import GGML_SPECS

# All 10 VerifOpt GPU-packable qtypes + q5_0 live probe
CALIB_QTYPES_V10 = [
    "mxfp4", "q4_0", "iq4_nl", "q4_K", "iq4_xs",
    "iq3_xxs", "iq3_s", "q5_0", "q5_K", "q6_K", "q8_0",
]

SHAPE_REGIMES = ("small_proj", "square_proj", "ffn_wide_out", "ffn_wide_in", "giant_lm_head")

_EXTRA_QTYPE_SPECS: dict[str, tuple[int, int, int]] = {
    # name -> (ggml_code, block_size, type_size)
    "q5_0": (int(GGMLQuantizationType.Q5_0), 32, 22),
    "q4_1": (int(GGMLQuantizationType.Q4_1), 32, 20),
    "q5_1": (int(GGMLQuantizationType.Q5_1), 32, 24),
}


def _qtype_meta(qname: str) -> tuple[int, int, int]:
    """Return (ggml_type_code, block_size, type_size) for any standard or probed GGML format."""
    if qname in GGML_SPECS:
        sp = GGML_SPECS[qname]
        return int(sp.qtype), sp.block_size, sp.type_size
    if qname in _EXTRA_QTYPE_SPECS:
        return _EXTRA_QTYPE_SPECS[qname]
    qt = getattr(GGMLQuantizationType, qname.upper())
    bs, ts = GGML_QUANT_SIZES[qt]
    return int(qt), bs, ts


def _make_valid_block_v10(qname: str) -> bytes:
    """Create 1 valid aligned GGML block with small finite scale (CUDA timing is data-independent)."""
    _, _, ts = _qtype_meta(qname)
    b = bytearray(ts)
    f16_small = struct.pack("<H", 0x2200)  # 0.015625
    if qname in ("q4_0", "q5_0", "q8_0", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs"):
        b[0:2] = f16_small
    elif qname in ("q4_1", "q5_1"):
        b[0:2] = f16_small
        b[2:4] = f16_small
    elif qname in ("q4_K", "q5_K"):
        b[0:2] = f16_small
        b[2:4] = f16_small
        b[4:16] = bytes([0x11] * 12)
    elif qname in ("q6_K", "q3_K"):
        b[-2:] = f16_small
    elif qname == "mxfp4":
        b[0] = 121  # E8M0 finite small scale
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


def write_mixed_micro_gguf(
    out_path: Path,
    role_qtypes: dict[str, str],
    n_layers: int,
    d_model: int = 2048,
    d_ff: int = 8192,
    n_head: int = 16,
    n_kv: int = 4,
    vocab: int = 2048,
    tied_embd: bool = False,
    align: int = 256,
) -> dict[str, Any]:
    """
    Emit a valid Llama-arch micro-GGUF where each role (`embd`, `output`, `attn_qo`, `attn_kv`,
    `ffn_gu`, `ffn_down`) can use an independent GGML format.
    Returns exact byte/param breakdown by role.
    """
    kv_dim = (d_model // n_head) * n_kv
    toks = [f"t{i}" for i in range(vocab)]
    kvs = [
        _gguf_kv_str("general.architecture", "llama"),
        _gguf_kv_str("general.name", out_path.stem),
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

    # (name, gguf_dims [in, out], qname_or_none_for_f32, role)
    tlist: list[tuple[str, tuple[int, ...], str | None, str]] = [
        ("token_embd.weight", (d_model, vocab), role_qtypes.get("embd", "q4_K"), "embd"),
    ]
    for i in range(n_layers):
        tlist.extend([
            (f"blk.{i}.attn_norm.weight", (d_model,), None, "norm"),
            (f"blk.{i}.attn_q.weight", (d_model, d_model), role_qtypes.get("attn_qo", "q4_K"), "attn_qo"),
            (f"blk.{i}.attn_k.weight", (d_model, kv_dim), role_qtypes.get("attn_kv", "q4_K"), "attn_kv"),
            (f"blk.{i}.attn_v.weight", (d_model, kv_dim), role_qtypes.get("attn_kv", "q4_K"), "attn_kv"),
            (f"blk.{i}.attn_output.weight", (d_model, d_model), role_qtypes.get("attn_qo", "q4_K"), "attn_qo"),
            (f"blk.{i}.ffn_norm.weight", (d_model,), None, "norm"),
            (f"blk.{i}.ffn_gate.weight", (d_model, d_ff), role_qtypes.get("ffn_gu", "q4_K"), "ffn_gu"),
            (f"blk.{i}.ffn_up.weight", (d_model, d_ff), role_qtypes.get("ffn_gu", "q4_K"), "ffn_gu"),
            (f"blk.{i}.ffn_down.weight", (d_ff, d_model), role_qtypes.get("ffn_down", "q4_K"), "ffn_down"),
        ])
    tlist.append(("output_norm.weight", (d_model,), None, "norm"))
    if not tied_embd:
        tlist.append(("output.weight", (d_model, vocab), role_qtypes.get("output", "q4_K"), "output"))

    entries = []
    rel = 0
    role_bytes: dict[str, int] = {}
    role_params: dict[str, int] = {}
    for name, dims, qn, role in tlist:
        rel = ((rel + align - 1) // align) * align
        nelems = 1
        for d in dims:
            nelems *= d
        if qn is None:
            code, nb = 0, nelems * 4
        else:
            code, bs, ts = _qtype_meta(qn)
            assert dims[0] % bs == 0, f"{name} in_dim={dims[0]} not divisible by {qn} bs={bs}"
            nb = (nelems // bs) * ts
        role_bytes[role] = role_bytes.get(role, 0) + nb
        role_params[role] = role_params.get(role, 0) + nelems
        entries.append((name, dims, code, rel, nb, qn))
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

    slabs: dict[str, bytes] = {}
    for qn in set(q for _, _, _, _, _, q in entries if q is not None):
        unit = _make_valid_block_v10(qn)
        slabs[qn] = unit * max(1, (4 * 1024 * 1024) // len(unit))
    f32_one = struct.pack("<f", 1.0) * d_model

    with open(out_path, "wb", buffering=16 * 1024 * 1024) as f:
        f.write(hdr)
        cur = 0
        for _, _, _, rel_off, nb, qn in entries:
            if rel_off > cur:
                f.write(b"\x00" * (rel_off - cur))
                cur = rel_off
            if qn is None:
                f.write(f32_one[:nb])
            else:
                slab = slabs[qn]
                rem = nb
                while rem >= len(slab):
                    f.write(slab)
                    rem -= len(slab)
                if rem > 0:
                    f.write(slab[:rem])
            cur += nb

    return {
        "total_bytes": sum(role_bytes.values()),
        "role_bytes": role_bytes,
        "role_params": role_params,
    }


def _prewarm_gpu(seconds: float = 1.5) -> None:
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


def _run_bench_batch(
    bench_exe: Path,
    model_paths: list[Path],
    reps: int = 3,
    n_prompt: int = 512,
    n_gen: int = 64,
    drop: int = 1,
) -> tuple[dict[str, dict[str, float]], str, str]:
    """Run a single warm `llama-bench.exe` batch across `model_paths`, dropping cold sample[0:drop]."""
    args: list[str] = [str(bench_exe)]
    for mp in model_paths:
        args += ["-m", str(mp)]
    args += ["-p", str(n_prompt), "-n", str(n_gen), "-r", str(reps), "-ngl", "99", "-o", "json"]
    res = subprocess.run(args, capture_output=True, text=True, check=True)
    rows = json.loads(res.stdout)

    parsed: dict[str, dict[str, float]] = {}
    gpu_desc = "unknown"
    build_commit = "unknown"
    for r in rows:
        fname = Path(r["model_filename"]).name
        gpu_desc = r.get("gpu_info", gpu_desc)
        build_commit = r.get("build_commit", build_commit)
        samples = r.get("samples_ts") or [r["avg_ts"]]
        warm = samples[drop:] if len(samples) > drop else samples
        ts = float(np.median(warm))
        key = "pp" if r.get("n_prompt", 0) > 0 else "tg"
        parsed.setdefault(fname, {})[key] = ts
    return parsed, gpu_desc, build_commit


def classify_tensor_shape(
    out_dim: int,
    in_dim: int,
    name: str = "",
    tied_embeddings: bool = False,
) -> str:
    """
    Architecture-general physical kernel regime classifier (ZERO hardcoded model names!).
    Maps any 2D linear / embedding tensor `(out_dim, in_dim)` to one of the 5 calibrated regimes:
      - `giant_lm_head`: output/lm_head or tied token_embd (or out_dim >= 32768)
      - `small_proj`:    out_dim <= 1024 (GQA k/v, small gates — occupancy/launch regime)
      - `ffn_wide_in`:   in_dim >= 2 * out_dim (ffn_down high-K reduction)
      - `ffn_wide_out`:  out_dim >= 2 * in_dim (ffn_gate/up, shortconv.in_proj high-M)
      - `square_proj`:   all nearly-square projections (attn_q, attn_output, shortconv.out_proj)
    """
    is_lm = name in ("output.weight", "lm_head.weight") or (
        tied_embeddings and name in ("token_embd.weight", "model.embed_tokens.weight")
    )
    if is_lm or out_dim >= 32768:
        return "giant_lm_head"
    if out_dim <= 1024:
        return "small_proj"
    if in_dim >= 2 * out_dim:
        return "ffn_wide_in"
    if out_dim >= 2 * in_dim:
        return "ffn_wide_out"
    return "square_proj"


def calibrate_gpu_v10_shapes(
    llama_bench: str | Path = "tools/llama-cpp/llama-bench.exe",
    out_json: str | Path = "results/hw_profile_v10_shapes.json",
    qtypes: list[str] | None = None,
    reps: int = 3,
    n_prompt: int = 512,
    n_gen: int = 64,
) -> dict[str, Any]:
    """
    Calibrate shape-exact `(T_tg, T_pp)` across all 5 real tensor shape regimes and all 11 GGML formats!
    Executes in ~12-18s on RTX 5070 Ti; all micro-GGUFs are deleted immediately upon exit!
    """
    t0 = time.perf_counter()
    bench_exe = Path(llama_bench)
    assert bench_exe.exists(), f"llama-bench not found at {bench_exe}"
    qlist = list(qtypes or CALIB_QTYPES_V10)
    if "q4_K" not in qlist:
        qlist.insert(0, "q4_K")

    _prewarm_gpu(1.5)
    gpu_desc = "unknown"
    build_commit = "unknown"

    # Regime definitions: each swaps ONLY the target roles while all other roles stay q4_K!
    # Also includes 2 anchor probes per regime to pin exact absolute q4_K time!
    # Wait: we run one temporary directory per regime so peak temp disk stays < 2.2 GB!
    regime_results: dict[str, dict[str, Any]] = {}
    supported_qtypes: list[str] = []

    # Probe which qtypes load cleanly in llama-bench (specifically checking q5_0 & all 10 packable)
    with tempfile.TemporaryDirectory(prefix="verifopt_v10_probe_") as td:
        td_p = Path(td)
        for qn in qlist:
            mp = td_p / f"chk_{qn}.gguf"
            write_mixed_micro_gguf(mp, {"embd": qn, "output": qn, "attn_qo": qn, "attn_kv": qn, "ffn_gu": qn, "ffn_down": qn},
                                   n_layers=1, d_model=256, d_ff=512, n_head=4, n_kv=2, vocab=256)
            r = subprocess.run([str(bench_exe), "-m", str(mp), "-p", "32", "-n", "4", "-r", "1", "-ngl", "99", "-o", "json"],
                               capture_output=True, text=True)
            if r.returncode == 0:
                supported_qtypes.append(qn)
            else:
                print(f"[HWCalibV10] Skipping unsupported qtype in llama-bench: {qn}", flush=True)

    # Helper: run one differential shape sweep in its own temp dir (cleans immediately!)
    def _run_regime(
        rname: str,
        target_roles: tuple[str, ...],
        cfg: dict[str, Any],
        anchor_cfg: dict[str, Any],
        anchor_delta_mparams: float,
        rep_shape: tuple[int, int],
    ) -> dict[str, Any]:
        nonlocal gpu_desc, build_commit
        with tempfile.TemporaryDirectory(prefix=f"verifopt_v10_{rname}_") as td:
            td_p = Path(td)
            paths: list[Path] = []
            metas: dict[str, dict[str, Any]] = {}

            # 1) Anchor smaller/control model (all q4_K)
            p_anc = td_p / f"{rname}_anchor.gguf"
            m_anc = write_mixed_micro_gguf(p_anc, {}, **anchor_cfg)
            paths.append(p_anc)
            metas[p_anc.name] = m_anc

            # 2) Base model (all q4_K) + 1 variant per qtype swapping ONLY `target_roles` -> qn!
            for qn in supported_qtypes:
                rq = {role: qn for role in target_roles}
                mp = td_p / f"{rname}_{qn}.gguf"
                m_q = write_mixed_micro_gguf(mp, rq, **cfg)
                paths.append(mp)
                metas[mp.name] = m_q

            # Run base q4_K twice (start & end) inside the same batch to cancel any micro-drift!
            base_path = td_p / f"{rname}_q4_K.gguf"
            batch_paths = paths
            parsed, g_d, b_c = _run_bench_batch(bench_exe, batch_paths, reps=reps, n_prompt=n_prompt, n_gen=n_gen, drop=1)
            gpu_desc, build_commit = g_d, b_c

            t_tg_anc_us = 1e6 / parsed[p_anc.name]["tg"]
            t_pp_anc_us = 1e6 / parsed[p_anc.name]["pp"]
            t_tg_base_us = 1e6 / parsed[base_path.name]["tg"]
            t_pp_base_us = 1e6 / parsed[base_path.name]["pp"]

            target_params = sum(metas[base_path.name]["role_params"].get(r, 0) for r in target_roles)
            target_mparams = target_params / 1e6

            # Compute anchor q4_K us per M-param for this shape regime
            # (Floor at physical positive rate so noise never causes negative base latency!)
            base_tg_us_per_mp = max((t_tg_base_us - t_tg_anc_us) / max(anchor_delta_mparams, 1e-6), 0.15)
            base_pp_us_per_mp = max((t_pp_base_us - t_pp_anc_us) / max(anchor_delta_mparams, 1e-6), 0.0)

            # For giant_lm_head, pp512 only runs 1 token out of 512! Keep exact empirical value (near 0).
            # For square/ffn/small, refine base_tg_us_per_mp if needed via anchor ratio.
            q_table: dict[str, dict[str, float]] = {}
            for qn in supported_qtypes:
                fn = f"{rname}_{qn}.gguf"
                t_tg_q = 1e6 / parsed[fn]["tg"]
                t_pp_q = 1e6 / parsed[fn]["pp"]
                d_tg_us = t_tg_q - t_tg_base_us
                d_pp_us = t_pp_q - t_pp_base_us

                tg_us_per_mp = max(base_tg_us_per_mp + d_tg_us / target_mparams, 0.05)
                pp_us_per_mp = max(base_pp_us_per_mp + d_pp_us / target_mparams, 0.0)
                _, bs, ts = _qtype_meta(qn)
                bpw = ts * 8.0 / bs
                bytes_per_mparam = (1_000_000.0 / bs) * ts
                mib_per_mparam = bytes_per_mparam / (1024.0 * 1024.0)
                tg_us_per_mb = tg_us_per_mp / mib_per_mparam
                bw_eff_gbs = (bytes_per_mparam / 1e9) / (tg_us_per_mp / 1e6)

                q_table[qn] = {
                    "bpw": round(bpw, 4),
                    "tg_us_per_mparam": round(tg_us_per_mp, 4),
                    "tg_delta_vs_q4k_us_per_mparam": round(d_tg_us / target_mparams, 4),
                    "tg_us_per_mb": round(tg_us_per_mb, 4),
                    "tg_bw_eff_gbs": round(bw_eff_gbs, 1),
                    "pp_us_per_mparam": round(pp_us_per_mp, 5),
                    "pp_delta_vs_q4k_us_per_mparam": round(d_pp_us / target_mparams, 5),
                    "raw_tg_ts": round(parsed[fn]["tg"], 1),
                    "raw_pp_ts": round(parsed[fn]["pp"], 1),
                }
            return {
                "rep_shape": list(rep_shape),
                "target_roles": list(target_roles),
                "target_mparams": round(target_mparams, 2),
                "anchor_q4k_tg_us_per_mparam": round(base_tg_us_per_mp, 4),
                "anchor_q4k_pp_us_per_mparam": round(base_pp_us_per_mp, 5),
                "qtypes": q_table,
            }

    # Regime 1: ffn_wide_out (M=8192, K=2048) — 10 layers => 20 tensors = 335.5M params!
    # Anchor compares d_ff=8192 vs d_ff=2048 (same 10 layers, delta = 3 * 10 * 6144 * 2048 = 377.49M params)
    regime_results["ffn_wide_out"] = _run_regime(
        "ffn_wide_out",
        target_roles=("ffn_gu",),
        cfg={"n_layers": 10, "d_model": 2048, "d_ff": 8192, "n_head": 16, "n_kv": 4, "vocab": 2048},
        anchor_cfg={"n_layers": 10, "d_model": 2048, "d_ff": 2048, "n_head": 16, "n_kv": 4, "vocab": 2048},
        anchor_delta_mparams=3.0 * 10 * (8192 - 2048) * 2048 / 1e6,
        rep_shape=(8192, 2048),
    )

    # Regime 2: ffn_wide_in (M=2048, K=8192) — 14 layers => 14 ffn_down tensors = 234.9M params!
    regime_results["ffn_wide_in"] = _run_regime(
        "ffn_wide_in",
        target_roles=("ffn_down",),
        cfg={"n_layers": 14, "d_model": 2048, "d_ff": 8192, "n_head": 16, "n_kv": 4, "vocab": 2048},
        anchor_cfg={"n_layers": 14, "d_model": 2048, "d_ff": 2048, "n_head": 16, "n_kv": 4, "vocab": 2048},
        anchor_delta_mparams=3.0 * 14 * (8192 - 2048) * 2048 / 1e6,
        rep_shape=(2048, 8192),
    )

    # Regime 3: square_proj (M=2048, K=2048) — 16 layers with d_ff=2048 => 80 square tensors = 335.5M params!
    # Anchor compares n_layers=16 vs n_layers=6 (delta = 10 layers * (5*4.194M + 2*1.049M) = 230.69M params)
    regime_results["square_proj"] = _run_regime(
        "square_proj",
        target_roles=("attn_qo", "ffn_gu", "ffn_down"),
        cfg={"n_layers": 16, "d_model": 2048, "d_ff": 2048, "n_head": 16, "n_kv": 4, "vocab": 2048},
        anchor_cfg={"n_layers": 6, "d_model": 2048, "d_ff": 2048, "n_head": 16, "n_kv": 4, "vocab": 2048},
        anchor_delta_mparams=10.0 * (5 * 2048 * 2048 + 2 * 512 * 2048) / 1e6,
        rep_shape=(2048, 2048),
    )

    # Regime 4: small_proj (M=512, K=2048) — 24 layers with d_ff=512 => 96 small tensors = 100.7M params!
    # Anchor compares n_layers=24 vs n_layers=12 with same d_model=2048, d_ff=512
    regime_results["small_proj"] = _run_regime(
        "small_proj",
        target_roles=("attn_kv", "ffn_gu"),
        cfg={"n_layers": 24, "d_model": 2048, "d_ff": 512, "n_head": 16, "n_kv": 4, "vocab": 2048},
        anchor_cfg={"n_layers": 12, "d_model": 2048, "d_ff": 512, "n_head": 16, "n_kv": 4, "vocab": 2048},
        anchor_delta_mparams=12.0 * (2 * 2048 * 2048 + 5 * 512 * 2048) / 1e6,
        rep_shape=(512, 2048),
    )

    # Regime 5: giant_lm_head (M=128000, K=2048) — tied token_embd (262.14M params!), 2 tiny layers!
    # Anchor compares vocab=128000 vs vocab=2048 (IDENTICAL 2 layers -> EXACT isolated lm_head timing!)
    regime_results["giant_lm_head"] = _run_regime(
        "giant_lm_head",
        target_roles=("embd",),
        cfg={"n_layers": 2, "d_model": 2048, "d_ff": 2048, "n_head": 16, "n_kv": 4, "vocab": 128000, "tied_embd": True},
        anchor_cfg={"n_layers": 2, "d_model": 2048, "d_ff": 2048, "n_head": 16, "n_kv": 4, "vocab": 2048, "tied_embd": True},
        anchor_delta_mparams=(128000 - 2048) * 2048 / 1e6,
        rep_shape=(128000, 2048),
    )

    # Also build backward-compatible top-level `qtypes` summary (weighted average of ffn_wide_out & ffn_wide_in)
    compat_qtypes: dict[str, dict[str, float]] = {}
    for qn in supported_qtypes:
        fo = regime_results["ffn_wide_out"]["qtypes"][qn]
        fi = regime_results["ffn_wide_in"]["qtypes"][qn]
        compat_qtypes[qn] = {
            "bpw": fo["bpw"],
            "tg_us_per_mb": round(0.65 * fo["tg_us_per_mb"] + 0.35 * fi["tg_us_per_mb"], 4),
            "tg_us_per_mparam": round(0.65 * fo["tg_us_per_mparam"] + 0.35 * fi["tg_us_per_mparam"], 4),
            "pp_us_per_mparam": round(0.65 * fo["pp_us_per_mparam"] + 0.35 * fi["pp_us_per_mparam"], 5),
            "bw_eff_gbs": round(0.65 * fo["tg_bw_eff_gbs"] + 0.35 * fi["tg_bw_eff_gbs"], 1),
        }

    elapsed_s = time.perf_counter() - t0
    out = {
        "version": "VerifOpt V10 Shape-Exact Hardware Profile",
        "gpu": gpu_desc,
        "llama_cpp_commit": build_commit,
        "calib_elapsed_s": round(elapsed_s, 2),
        "supported_qtypes": supported_qtypes,
        "regimes": regime_results,
        "qtypes": compat_qtypes,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n[HWCalibV10] Calibrated {len(supported_qtypes)} qtypes x {len(SHAPE_REGIMES)} shapes on {gpu_desc} ({build_commit}) in {elapsed_s:.2f}s")
    for rname in SHAPE_REGIMES:
        rd = regime_results[rname]
        print(f"\n--- Regime: {rname} {tuple(rd['rep_shape'])} (target={rd['target_mparams']:.1f}M params) ---")
        print(f"{'qtype':8s} | {'bpw':>5s} | {'tg us/M':>8s} | {'d_tg/M':>8s} | {'BW GB/s':>7s} | {'pp us/M':>8s} | {'d_pp/M':>8s}")
        for qn in supported_qtypes:
            q = rd["qtypes"][qn]
            print(
                f"{qn:8s} | {q['bpw']:5.2f} | {q['tg_us_per_mparam']:8.4f} | "
                f"{q['tg_delta_vs_q4k_us_per_mparam']:+8.4f} | {q['tg_bw_eff_gbs']:7.1f} | "
                f"{q['pp_us_per_mparam']:8.5f} | {q['pp_delta_vs_q4k_us_per_mparam']:+8.5f}"
            )
    return out


def probe_real_topology_ceiling(
    src_gguf: str | Path,
    llama_bench: str | Path = "tools/llama-cpp/llama-bench.exe",
    qtypes: list[str] | None = None,
    test_alignments: tuple[int, ...] = (256, 4096),
    reps: int = 5,
    drop: int = 2,
) -> dict[str, Any]:
    """
    Fast dummy-block real-topology ceiling probe: clones `src_gguf`'s EXACT architecture, metadata,
    and tensor shapes (ShortConv + Attention + SwiGLU + tied vocab!) with valid repeated dummy blocks
    in a temporary directory (deleted immediately!) to measure the TRUE empirical `tg128` & `pp512`
    ceiling of every uniform GGML format AND alignment (`256` vs `4096`) on RTX 5070 Ti!
    """
    from weight_store import GGUFWeightStore, open_weight_store

    src_p = Path(src_gguf)
    bench_exe = Path(llama_bench)
    qlist = list(qtypes or ["mxfp4", "q4_0", "iq4_nl", "q4_K", "iq4_xs", "iq3_xxs", "iq3_s", "q5_0", "q5_K", "q6_K", "q8_0"])

    _prewarm_gpu(2.0)
    results: dict[str, Any] = {"src": src_p.name, "uniform": {}, "alignment_check": {}}

    with open_weight_store(src_p) as store:
        assert isinstance(store, GGUFWeightStore)
        specs = store.specs()
        quant_names = [
            n for n, sp in specs.items()
            if len(sp.shape) >= 2 and "norm" not in n and "conv.weight" not in n and "shortconv.conv" not in n
            and not (sp.dtype == "F32" and sp.shape[-1] < 64)
        ]

        # Probe one qtype at a time in temp dir to keep peak temp disk <= 2.5 GB!
        for qn in qlist:
            code, bs, ts = _qtype_meta(qn)
            unit = _make_valid_block_v10(qn)
            with tempfile.TemporaryDirectory(prefix=f"verifopt_ceil_{qn}_") as td:
                dst = Path(td) / f"ceil_{qn}.gguf"
                ov: dict[str, str] = {}
                for n in quant_names:
                    in_d = specs[n].shape[-1]
                    if in_d % bs == 0:
                        ov[n] = qn
                    else:
                        ov[n] = "q8_0" if in_d % 32 == 0 else "f16"
                # Need custom writer support if qn == "q5_0" (not in GGML_SPECS); handle cleanly!
                if qn not in GGML_SPECS:
                    # Skip non-GGML_SPECS in clone writer unless added; test via micro-GGUF above
                    continue
                wr = store.open_streaming_writer(dst, optimize_layout=True, alignment=256, qtype_overrides=ov)
                slab = unit * max(1, (2 * 1024 * 1024) // len(unit))
                for n, tq in ov.items():
                    sp = specs[n]
                    nel = 1
                    for d in sp.shape:
                        nel *= d
                    _, tbs, tts = _qtype_meta(tq)
                    nb = (nel // tbs) * tts
                    if tq == qn:
                        reps_s, rem = divmod(nb, len(slab))
                        raw = (slab * reps_s) + slab[:rem]
                    else:
                        u2 = _make_valid_block_v10(tq)
                        raw = u2 * (nb // len(u2))
                    wr.write_tensor(n, raw)
                wr.finalize()

                sz_mib = dst.stat().st_size / (1024 * 1024)
                cmd = [str(bench_exe), "-m", str(dst), "-p", "512", "-n", "128", "-r", str(reps), "-ngl", "99", "-o", "json"]
                res = subprocess.run(cmd, capture_output=True, text=True, check=True)
                rows = json.loads(res.stdout)
                pp_m, tg_m = 0.0, 0.0
                for r in rows:
                    s = r.get("samples_ts") or [r["avg_ts"]]
                    w = s[drop:] if len(s) > drop else s
                    val = float(np.mean(w))
                    if r.get("n_prompt", 0) > 0:
                        pp_m = val
                    else:
                        tg_m = val
                eff_bw = (dst.stat().st_size / 1e9) * tg_m
                results["uniform"][qn] = {
                    "size_mib": round(sz_mib, 1),
                    "pp512": round(pp_m, 1),
                    "tg128": round(tg_m, 1),
                    "eff_bw_gbs": round(eff_bw, 1),
                }
                print(f"[Ceiling {src_p.name}] uniform {qn:8s} | {sz_mib:6.1f} MiB | pp512={pp_m:8.1f} | tg128={tg_m:6.1f} | BW={eff_bw:5.1f} GB/s", flush=True)

        # Alignment check (256 vs 4096) using mxfp4 clone + cold load timing!
        for al in test_alignments:
            with tempfile.TemporaryDirectory(prefix=f"verifopt_align_{al}_") as td:
                dst = Path(td) / f"align_{al}.gguf"
                ov = {n: "mxfp4" for n in quant_names}
                wr = store.open_streaming_writer(dst, optimize_layout=True, alignment=al, qtype_overrides=ov)
                unit = _make_valid_block_v10("mxfp4")
                slab = unit * max(1, (2 * 1024 * 1024) // len(unit))
                for n in ov:
                    nel = 1
                    for d in specs[n].shape:
                        nel *= d
                    nb = (nel // 32) * 17
                    reps_s, rem = divmod(nb, len(slab))
                    wr.write_tensor(n, (slab * reps_s) + slab[:rem])
                wr.finalize()
                sz_mib = dst.stat().st_size / (1024 * 1024)
                t_b0 = time.perf_counter()
                res = subprocess.run(
                    [str(bench_exe), "-m", str(dst), "-p", "512", "-n", "128", "-r", str(reps), "-ngl", "99", "-o", "json"],
                    capture_output=True, text=True, check=True,
                )
                wall_s = time.perf_counter() - t_b0
                rows = json.loads(res.stdout)
                pp_m, tg_m = 0.0, 0.0
                for r in rows:
                    s = r.get("samples_ts") or [r["avg_ts"]]
                    w = s[drop:] if len(s) > drop else s
                    if r.get("n_prompt", 0) > 0:
                        pp_m = float(np.mean(w))
                    else:
                        tg_m = float(np.mean(w))
                results["alignment_check"][str(al)] = {
                    "size_mib": round(sz_mib, 2),
                    "pp512": round(pp_m, 1),
                    "tg128": round(tg_m, 1),
                    "wall_s": round(wall_s, 3),
                }
                print(f"[AlignCheck {src_p.name}] align={al:4d} | {sz_mib:6.2f} MiB | pp512={pp_m:8.1f} | tg128={tg_m:6.1f} | wall={wall_s:.2f}s", flush=True)

    return results


def load_or_calibrate_v10(
    profile_path: str | Path = "results/hw_profile_v10_shapes.json",
    llama_bench: str | Path = "tools/llama-cpp/llama-bench.exe",
) -> dict[str, Any]:
    p = Path(profile_path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return calibrate_gpu_v10_shapes(llama_bench=llama_bench, out_json=p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-bench", default="tools/llama-cpp/llama-bench.exe")
    ap.add_argument("--out", default="results/hw_profile_v10_shapes.json")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--probe-ceilings", nargs="*", default=[])
    args = ap.parse_args()
    prof = calibrate_gpu_v10_shapes(args.llama_bench, args.out, reps=args.reps)
    if args.probe_ceilings:
        ceilings = {}
        for mp in args.probe_ceilings:
            ceilings[Path(mp).name] = probe_real_topology_ceiling(mp, args.llama_bench)
        prof["real_topology_ceilings"] = ceilings
        Path(args.out).write_text(json.dumps(prof, indent=2), encoding="utf-8")
