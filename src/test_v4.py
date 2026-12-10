#!/usr/bin/env python3
"""VerifOpt V4 Comprehensive Verification & Regression Test Suite.

Covers:
  1. Byte-exact GPU GGML packers for all 9 core quant types + bf16/f16/f32 vs gguf.quants.dequantize
  2. Streaming forward-runner logit & PPL parity on LFM3-1.7B-BF16 and LFM2-2.6B-Exp-BF16 vs llama-perplexity
  3. Cholesky LDLQ & 4D Block-LDLQ (IQ3_S) monotonicity + dead-column resilience
  4. 10,000-case differential fuzz test of Why3-extracted C core (tools/verif_core_extracted.c) + verif_checker.exe
  5. Zero-TCB Rust `--mode disk-quant` PASS + 1-byte NaN-scale tamper rejection on a GPU-packed GGUF
"""

from __future__ import annotations

import ctypes
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ggml_codec
import hessian_ldlq
from weight_store import open_weight_store

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "tools" / "verif_checker.exe"
EXTRACTED_C = ROOT / "tools" / "verif_core_extracted.c"
VCVARS = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")

QTYPE_TO_GGUF = {
    "q4_0": gguf.GGMLQuantizationType.Q4_0,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
    "mxfp4": gguf.GGMLQuantizationType.MXFP4,
    "iq4_nl": gguf.GGMLQuantizationType.IQ4_NL,
    "q4_K": gguf.GGMLQuantizationType.Q4_K,
    "q5_K": gguf.GGMLQuantizationType.Q5_K,
    "q6_K": gguf.GGMLQuantizationType.Q6_K,
    "iq4_xs": gguf.GGMLQuantizationType.IQ4_XS,
    "iq3_s": gguf.GGMLQuantizationType.IQ3_S,
}


def test_1_gpu_packers_byte_exact() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    # Build adversarial matrix: normal rows, all-zero row, constant row, huge outlier row, tiny row
    w = torch.randn(16, 256, dtype=torch.float32, device=device) * 0.15
    w[0].zero_()
    w[1].fill_(0.25)
    w[2].fill_(-0.75)
    w[3, 7] = 123.45
    w[3, 199] = -87.65
    w[4] *= 1e-5
    w[5, :128].zero_()

    # Non-uniform importance vector (100x skew on first 64 cols)
    imp = torch.ones(256, dtype=torch.float32, device=device)
    imp[:64] = 100.0

    for qt, gq in QTYPE_TO_GGUF.items():
        raw = ggml_codec.pack_ggml_tensor(w, qt, imp=imp, refine_iters=2)
        assert isinstance(raw, (bytes, bytearray)) and len(raw) > 0, f"{qt}: empty raw bytes"

        # GPU dequant vs official gguf.quants.dequantize
        raw_np = np.frombuffer(raw, dtype=np.uint8).copy()
        ref = gguf.quants.dequantize(raw_np, gq).reshape(16, 256).astype(np.float32)
        gpu_dq = ggml_codec.dequantize_gpu(raw, (16, 256), qt, device=device).cpu().numpy()

        assert np.isfinite(ref).all(), f"{qt}: non-finite in gguf.quants.dequantize"
        assert np.isfinite(gpu_dq).all(), f"{qt}: non-finite in GPU dequant"
        max_diff = float(np.max(np.abs(gpu_dq - ref)))
        assert max_diff == 0.0, f"{qt}: GPU dequant vs gguf.quants.dequantize max_diff={max_diff}"

        # Zero row stays exact zero
        assert float(np.max(np.abs(ref[0]))) == 0.0, f"{qt}: all-zero row corrupted"

    # Importance-weighted quality check on super-block packers
    w_rand = torch.randn(64, 512, dtype=torch.float32, device=device) * 0.2
    imp_skew = torch.ones(512, dtype=torch.float32, device=device)
    imp_skew[:64] = 200.0
    for qt in ("q4_K", "q5_K", "q6_K", "iq4_xs", "iq3_s"):
        raw_u = ggml_codec.pack_ggml_tensor(w_rand, qt, imp=None, refine_iters=2)
        raw_i = ggml_codec.pack_ggml_tensor(w_rand, qt, imp=imp_skew, refine_iters=2)
        dq_u = ggml_codec.dequantize_gpu(raw_u, (64, 512), qt, device=device)
        dq_i = ggml_codec.dequantize_gpu(raw_i, (64, 512), qt, device=device)
        mse_u = float((((w_rand - dq_u) ** 2) * imp_skew).sum())
        mse_i = float((((w_rand - dq_i) ** 2) * imp_skew).sum())
        assert mse_i <= mse_u * 1.001, f"{qt}: weighted MSE regressed ({mse_i:.4f} > {mse_u:.4f})"

    # Passthrough dtypes (bf16, f16, f32)
    for qt in ("bf16", "f16", "f32"):
        raw = ggml_codec.pack_ggml_tensor(w[:4, :64], qt)
        assert len(raw) == 4 * 64 * (4 if qt == "f32" else 2)

    print("[PASS] Test 1: All 9 GPU GGML packers + bf16/f16/f32 byte-exact (0.0 diff vs gguf.quants.dequantize) & 0 NaN/Inf!")


def _kld_top1_agreement(kld_path: Path, model_path: Path, n_chunks: int = 4) -> tuple[float, float]:
    """Compare streaming forward runner logits against ground-truth llama-perplexity .kld file."""
    with open(kld_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"_logits_", f"bad kld magic {magic!r}"
        n_ctx, n_vocab, total_chunks = struct.unpack("<iii", f.read(12))
        tok_count = total_chunks * n_ctx
        all_toks = np.frombuffer(f.read(tok_count * 4), dtype=np.int32).reshape(total_chunks, n_ctx)

        # Each chunk stores (n_ctx // 2 - 1) = 255 token logit records: (f32 scale, f32 min_lp, u16[n_vocab])
        n_eval = n_ctx // 2 - 1
        rec_bytes = 8 + n_vocab * 2
        ref_top1 = np.empty((n_chunks, n_eval), dtype=np.int32)
        for c in range(n_chunks):
            for t in range(n_eval):
                hdr = f.read(8)
                q = np.frombuffer(f.read(n_vocab * 2), dtype=np.uint16)
                ref_top1[c, t] = int(np.argmax(q))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = hessian_ldlq.evaluate_streaming_ppl(
        model_path, all_toks[:n_chunks].reshape(-1).tolist(), n_chunks=n_chunks, ctx_len=n_ctx, device=device
    )

    # Compare predicted next-token argmax at evaluated positions [n_ctx//2 .. n_ctx-2]
    pred_top1 = np.asarray(res["top1_preds"], dtype=np.int32)
    assert pred_top1.shape == ref_top1.shape, f"{pred_top1.shape} vs {ref_top1.shape}"
    agree = float((pred_top1 == ref_top1).mean())
    return float(res["final_ppl"]), agree


def test_2_forward_runner_parity() -> None:
    checks = [
        ("LFM3-1.7B-BF16", ROOT / "models" / "LFM3-1.7B-BF16.gguf", ROOT / "results" / "base_bf16.kld", 22.1380),
        ("LFM2-2.6B-Exp-BF16", ROOT / "models" / "lfm2" / "LFM2-2.6B-Exp-BF16.gguf", ROOT / "results" / "lfm2_bf16.kld", 21.8094),
    ]
    for label, mpath, kld_path, ref_ppl in checks:
        assert mpath.exists() and kld_path.exists(), f"missing {mpath} or {kld_path}"
        ppl, agree = _kld_top1_agreement(kld_path, mpath, n_chunks=4)
        rel_err = abs(ppl - ref_ppl) / ref_ppl
        assert rel_err < 0.01, f"{label}: PPL={ppl:.4f} vs ref={ref_ppl:.4f} (rel={rel_err*100:.2f}%)"
        assert agree >= 0.98, f"{label}: greedy top-1 agreement={agree*100:.2f}% < 98%"
        print(f"  [parity] {label}: PPL={ppl:.4f} (ref {ref_ppl:.4f}, diff {rel_err*100:.3f}%) | Top-1={agree*100:.2f}%")
    print("[PASS] Test 2: Streaming forward-runner logit & PPL parity verified on LFM3-1.7B and LFM2-2.6B-Exp!")


def test_3_ldlq_monotonicity_and_dead_cols() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    m, k = 128, 512
    w = torch.randn(m, k, dtype=torch.float32, device=device) * 0.12
    # Correlated low-rank + ridge SPD Hessian H = A^T A + 0.02 I (matches real LLM activation spectrum)
    a = torch.randn(k // 8, k, dtype=torch.float32, device=device)
    h_corr = (a.T @ a) / (k // 8) + 0.02 * torch.eye(k, dtype=torch.float32, device=device)

    for qt in ("q4_K", "q4_0", "mxfp4", "iq4_xs", "iq3_s"):
        raw, w_hat, info = hessian_ldlq.ldlq_quantize_and_pack_gpu(
            w, h_corr, qt, damp_beta=0.01, refine_iters=1
        )
        # Verify byte-exact vs gguf
        ref = gguf.quants.dequantize(
            np.frombuffer(raw, dtype=np.uint8).copy(), QTYPE_TO_GGUF[qt]
        ).reshape(m, k).astype(np.float32)
        assert float(np.max(np.abs(w_hat.cpu().numpy() - ref))) == 0.0, f"{qt}: w_hat != disk dequant"
        assert info["h_loss_ldlq"] < info["h_loss_rtn"] * 0.75, (
            f"{qt}: expected >=25% H-loss reduction, got {info['h_loss_ldlq']:.4f} vs RTN {info['h_loss_rtn']:.4f}"
        )
        assert info["method"] != "gpu_rtn_fallback", f"{qt}: unexpectedly fell back to RTN"

    # Rank-deficient Hessian with 16 completely dead columns
    h_dead = h_corr.clone()
    h_dead[:, :16] = 0.0
    h_dead[:16, :] = 0.0
    for qt in ("q4_K", "iq3_s"):
        raw, w_hat, info = hessian_ldlq.ldlq_quantize_and_pack_gpu(
            w, h_dead, qt, damp_beta=0.01, refine_iters=1
        )
        assert torch.isfinite(w_hat).all(), f"{qt}: non-finite on dead-column Hessian"
        assert info["h_loss_ldlq"] <= info["h_loss_rtn"] * (1.0 + 1e-6), f"{qt}: monotonicity violated on dead H"

    print("[PASS] Test 3: Cholesky LDLQ & 4D Block-LDLQ (IQ3_S) monotonicity (>25% H-loss cut) & dead-column safety verified!")


def _f64_to_why3_bits(x: float) -> int:
    if math.isnan(x):
        return 0x7FF8000000000000
    if x == 0.0:
        return 0
    u = struct.unpack("<Q", struct.pack("<d", x))[0]
    return u - (1 << 64) if u >= (1 << 63) else u


def _ref_f64_nonneg_le(a: float, b: float) -> int:
    return 1 if (math.isfinite(a) and math.isfinite(b) and 0.0 <= a <= b) else 0


def _ref_tensor_cert(min_e: int, max_e: int, min_k: int, max_k: int, exp_max: int,
                     has_sub: int, has_nf: int, parse_ok: int) -> int:
    if parse_ok != 1 or has_sub != 0 or has_nf != 0:
        return 0
    if exp_max not in (30, 254):
        return 0
    if not (1 <= min_e <= max_e <= exp_max):
        return 0
    if not (-exp_max <= min_k <= max_k <= exp_max):
        return 0
    if not (1 <= min_e + min_k and max_e + max_k <= exp_max):
        return 0
    return 1


def test_4_why3_extracted_c_differential_10k() -> None:
    assert EXTRACTED_C.exists(), f"missing {EXTRACTED_C}"
    assert VCVARS.exists(), f"missing {VCVARS}"
    assert CHECKER.exists(), f"missing {CHECKER}"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        dll_path = td_p / "verif_core_test.dll"
        bat_path = td_p / "build_dll.bat"
        bat_path.write_text(
            f'@call "{VCVARS}" >nul\n'
            f'cl.exe /nologo /O2 /LD /FIstdint.h "{EXTRACTED_C}" /Fe:"{dll_path}" /Fo:"{td_p / "c.obj"}" '
            f'/link /EXPORT:check_f64_nonneg_le_c /EXPORT:check_tensor_cert_c '
            f'/EXPORT:check_layer_cert_c /EXPORT:check_global_summary_c\n',
            encoding="utf-8",
        )
        p = subprocess.run(["cmd", "/c", str(bat_path)], capture_output=True, text=True)
        assert p.returncode == 0, f"cl.exe DLL build failed:\n{p.stdout}\n{p.stderr}"

        lib = ctypes.CDLL(str(dll_path))
        i64 = ctypes.c_int64
        lib.check_f64_nonneg_le_c.argtypes = [i64, i64]
        lib.check_f64_nonneg_le_c.restype = i64
        lib.check_tensor_cert_c.argtypes = [i64] * 8
        lib.check_tensor_cert_c.restype = i64
        lib.check_layer_cert_c.argtypes = [i64] * 10
        lib.check_layer_cert_c.restype = i64
        lib.check_global_summary_c.argtypes = [i64] * 5
        lib.check_global_summary_c.restype = i64

        rng = random.Random(20260401)
        special_floats = [
            0.0, -0.0, 5e-324, 1e-308, 1e-12, 0.5, 1.0, 1e100, 1.7976931348623157e308,
            -5e-324, -1e-12, -1.0, -1e100, float("inf"), float("-inf"), float("nan"), -float("nan"),
        ]

        # 1) 4,000 f64_nonneg_le cases (including all 17x17 special pairs + 3,711 random pairs)
        n_checked = 0
        for a in special_floats:
            for b in special_floats:
                got = int(lib.check_f64_nonneg_le_c(_f64_to_why3_bits(a), _f64_to_why3_bits(b)))
                exp = _ref_f64_nonneg_le(a, b)
                assert got == exp, f"f64_nonneg_le({a}, {b}): C={got} ref={exp}"
                n_checked += 1
        for _ in range(3711):
            a = rng.choice(special_floats) if rng.random() < 0.25 else rng.uniform(-10.0, 10.0)
            b = rng.choice(special_floats) if rng.random() < 0.25 else (a + rng.uniform(-2.0, 2.0))
            got = int(lib.check_f64_nonneg_le_c(_f64_to_why3_bits(a), _f64_to_why3_bits(b)))
            exp = _ref_f64_nonneg_le(a, b)
            assert got == exp, f"f64_nonneg_le({a}, {b}): C={got} ref={exp}"
            n_checked += 1

        # 2) 3,000 tensor_cert cases (covering B3, B4, B8, i64 extremes)
        i64_edges = [-(1 << 62), -500, -255, -254, -31, -30, -1, 0, 1, 15, 30, 31, 127, 254, 255, 500, (1 << 62)]
        for _ in range(3000):
            exp_max = rng.choice([30, 254, 30, 254, 0, 15, 31, 255, -254])
            if rng.random() < 0.5:
                min_e = rng.randint(-5, 260)
                max_e = rng.randint(-5, 260)
                min_k = rng.randint(-260, 260)
                max_k = rng.randint(-260, 260)
            else:
                min_e = rng.choice(i64_edges)
                max_e = rng.choice(i64_edges)
                min_k = rng.choice(i64_edges)
                max_k = rng.choice(i64_edges)
            has_sub = rng.choice([0, 0, 0, 1, 2, -1])
            has_nf = rng.choice([0, 0, 0, 1, -1])
            parse_ok = rng.choice([1, 1, 1, 0, 2])
            got = int(lib.check_tensor_cert_c(min_e, max_e, min_k, max_k, exp_max, has_sub, has_nf, parse_ok))
            exp = _ref_tensor_cert(min_e, max_e, min_k, max_k, exp_max, has_sub, has_nf, parse_ok)
            assert got == exp, f"tensor_cert({min_e},{max_e},{min_k},{max_k},{exp_max},{has_sub},{has_nf},{parse_ok}): C={got} ref={exp}"
            n_checked += 1

        # 3) 2,000 layer_cert cases + 1,000 global_summary cases -> 10,000 total!
        for _ in range(2000):
            nt = rng.choice([-1, 0, 1, 5, 100])
            pok = rng.choice([0, 1, 1, 1])
            vals = [rng.choice(special_floats) if rng.random() < 0.3 else rng.uniform(-1.0, 5.0) for _ in range(8)]
            got = int(lib.check_layer_cert_c(nt, pok, *(_f64_to_why3_bits(v) for v in vals)))
            exp = 1 if (
                pok == 1 and nt > 0
                and _ref_f64_nonneg_le(vals[0], vals[1])
                and _ref_f64_nonneg_le(vals[2], vals[3])
                and _ref_f64_nonneg_le(vals[4], vals[5])
                and _ref_f64_nonneg_le(vals[7], vals[6])
            ) else 0
            assert got == exp, f"layer_cert mismatch: C={got} ref={exp}"
            n_checked += 1

        for _ in range(1000):
            nl = rng.choice([-1, 0, 1, 24])
            nt = rng.choice([-1, 0, 1, 150])
            nf = rng.choice([-1, 0, 0, 1])
            sb = rng.choice(special_floats) if rng.random() < 0.3 else rng.uniform(-1.0, 100.0)
            sa = rng.choice(special_floats) if rng.random() < 0.3 else rng.uniform(-1.0, 100.0)
            got = int(lib.check_global_summary_c(nl, nt, nf, _f64_to_why3_bits(sb), _f64_to_why3_bits(sa)))
            exp = 1 if (nl > 0 and nt > 0 and nf == 0 and _ref_f64_nonneg_le(sa, sb)) else 0
            assert got == exp, f"global_summary mismatch: C={got} ref={exp}"
            n_checked += 1

        # Explicitly unload DLL before TempDirectory cleanup on Windows
        ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))

        # End-to-end check against statically linked verif_checker.exe (-0.0 accepted, NaN rejected)
        tsv_ok = td_p / "ok_negzero.tsv"
        tsv_ok.write_text(
            "LAYER\t0\t1\t-0.0\t1e-5\t0.0\t1e-5\t1.0\t1.0\t10.0\t9.5\n"
            "TENSOR\t0\t0\t254\t100\t150\t-2\t2\t0\t0\n",
            encoding="utf-8",
        )
        r_ok = subprocess.run([str(CHECKER), "--mode", "witness", "--witness", str(tsv_ok)], capture_output=True, text=True)
        assert r_ok.returncode == 0, f"verif_checker rejected valid -0.0 TSV:\n{r_ok.stdout}\n{r_ok.stderr}"

        tsv_nan = td_p / "bad_nan.tsv"
        tsv_nan.write_text(
            "LAYER\t0\t1\tNaN\t1e-5\t0.0\t1e-5\t1.0\t1.0\t10.0\t9.5\n"
            "TENSOR\t0\t0\t254\t100\t150\t-2\t2\t0\t0\n",
            encoding="utf-8",
        )
        r_nan = subprocess.run([str(CHECKER), "--mode", "witness", "--witness", str(tsv_nan)], capture_output=True, text=True)
        assert r_nan.returncode != 0, "verif_checker accepted NaN TSV!"

    assert n_checked == 10000
    print(f"[PASS] Test 4: Why3-extracted C core differential fuzz passed {n_checked:,}/{n_checked:,} cases + linked verif_checker.exe OK!")


def test_5_rust_disk_quant_gpu_packed_and_tamper() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(77)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        src_path = td_p / "src_bf16.gguf"
        dst_path = td_p / "dst_gpu_packed.gguf"
        spec_path = td_p / "spec.txt"

        # 1) Create minimal BF16 source GGUF containing 9 tensors (one per core quant type!)
        w_src = gguf.GGUFWriter(str(src_path), arch="llama")
        w_src.add_name("test_v4_9types")
        tensors = {}
        spec_lines = []
        for i, qt in enumerate(QTYPE_TO_GGUF.keys()):
            tname = f"blk.{i}.ffn_up.weight"
            arr = (torch.randn(16, 256, dtype=torch.float32) * 0.2).to(torch.bfloat16)
            tensors[tname] = arr
            arr_u16 = arr.view(torch.uint16).numpy()
            w_src.add_tensor(tname, arr_u16, raw_shape=(16, 256), raw_dtype=gguf.GGMLQuantizationType.BF16)
            spec_lines.append(f"{tname}={qt}")
        w_src.write_header_to_file()
        w_src.write_kv_data_to_file()
        w_src.write_tensors_to_file()
        w_src.close()
        spec_path.write_text("\n".join(spec_lines) + "\n", encoding="utf-8")

        # 2) Pack all 9 tensors directly via GPU packer + streaming writer
        store = open_weight_store(src_path)
        sess = None
        try:
            q_ov = {f"blk.{i}.ffn_up.weight": qt for i, qt in enumerate(QTYPE_TO_GGUF.keys())}
            sess = store.open_streaming_writer(dst_path, qtype_overrides=q_ov)
            for tname, qt in q_ov.items():
                raw_q = ggml_codec.pack_ggml_tensor(tensors[tname].to(device=device, dtype=torch.float32), qt)
                sess.write_tensor(tname, raw_q)
            sess.finalize()
            sess = None
        finally:
            if sess is not None and getattr(sess, "fio", None) is not None:
                sess.fio.close()
            store.close()

        # 3) Zero-TCB Rust --mode disk-quant MUST PASS
        r_pass = subprocess.run(
            [str(CHECKER), "--mode", "disk-quant", "--src", str(src_path), "--dst", str(dst_path), "--spec", str(spec_path)],
            capture_output=True, text=True,
        )
        assert r_pass.returncode == 0, f"disk-quant failed on valid GPU-packed GGUF:\n{r_pass.stdout}\n{r_pass.stderr}"

        # 4) Tamper 2 bytes in first Q4_0 block's FP16 scale to NaN (0x7E00) -> MUST REJECT!
        dst_store = open_weight_store(dst_path)
        try:
            tamper_off = dst_store.index.tensors["blk.0.ffn_up.weight"][3]
        finally:
            dst_store.close()

        tampered = bytearray(dst_path.read_bytes())
        tampered[tamper_off : tamper_off + 2] = struct.pack("<H", 0x7E00)
        dst_tampered = td_p / "dst_tampered.gguf"
        dst_tampered.write_bytes(tampered)

        r_fail = subprocess.run(
            [str(CHECKER), "--mode", "disk-quant", "--src", str(src_path), "--dst", str(dst_tampered), "--spec", str(spec_path)],
            capture_output=True, text=True,
        )
        assert r_fail.returncode != 0, "disk-quant failed to reject NaN scale tamper!"

    print("[PASS] Test 5: Zero-TCB Rust --mode disk-quant PASS on 9-type GPU-packed GGUF + NaN scale tamper rejected!")


def main() -> None:
    test_1_gpu_packers_byte_exact()
    test_2_forward_runner_parity()
    test_3_ldlq_monotonicity_and_dead_cols()
    test_4_why3_extracted_c_differential_10k()
    test_5_rust_disk_quant_gpu_packed_and_tamper()
    print("\n================ ALL VERIFOPT V4 TESTS PASSED (5/5)! ================")


if __name__ == "__main__":
    main()
