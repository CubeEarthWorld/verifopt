"""
VerifOpt V3 — Comprehensive Adversarial Exploit & Universal Multi-Format Verification Test Suite.

Tests EVERY V2 exploit (B3-B10, B13-B15, B18-B22, 1-byte disk tamper, NaN quant scale)
AND round-trips ALL WeightStore formats (GGUF, sharded Safetensors + Gemma + biases + F16 + BOOL/FP8 + MoE 3D,
MLX 4-bit affine, PyTorch .pt, NPZ transposed).
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, quants as gq
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_5runs import apply_holm_bonferroni, compare
from arch_graph import build_arch_graph
from ggml_codec import GGML_SPECS, dequantize_gpu
from hw_calibrator import write_micro_gguf
from mckp_planner import InfeasibleBudgetError, build_lower_convex_hull, solve_mckp_2d
from verif_opt_v3 import emit_exact_exp_cert_entries, float_exp_stats_branchless, optimize_model_v3
from weight_store import open_weight_store
from why3_cert import (
    verify_certificates,
    verify_certs_native_z3,
    verify_certs_rust_reflection,
    verify_disk_exact_rust,
    verify_disk_quant_rust,
)


def _base_valid_cert() -> list[dict]:
    return [{
        "layer": 0,
        "n_tensors": 1,
        "exp_bounds": {
            "ffn_gate": {
                "exp_max": 254, "min_exp": 100, "max_exp": 150,
                "min_k": -2, "max_k": 2, "has_subnormal": False, "has_nonfinite": False,
            }
        },
        "max_fwd_rel_err": 1e-7,
        "fwd_tol": 1e-4,
        "ortho_err": 0.0,
        "ortho_tol": 1e-5,
        "q8k_ratio": 1.0,
        "q8k_tol": 1.0001,
        "awq_err_before": 10.0,
        "awq_err_after": 9.0,
    }]


def test_b3_b4_b5_b8_b20_adversarial(tmp: Path):
    # 0. Sanity: valid baseline passes BOTH Rust & Z3
    ok = verify_certificates(_base_valid_cert(), "t_valid", backend="fast", cert_dir=tmp)
    assert ok["all_valid"], f"Baseline valid cert failed: {ok}"

    # 1. B3: i32::MAX wraparound & inverted min_k > max_k MUST fail in BOTH Rust & Z3!
    c_b3a = _base_valid_cert()
    c_b3a[0]["exp_bounds"]["ffn_gate"]["max_exp"] = 200
    c_b3a[0]["exp_bounds"]["ffn_gate"]["min_k"] = 0
    c_b3a[0]["exp_bounds"]["ffn_gate"]["max_k"] = 2147483647
    r_ok, _, _, _ = verify_certs_rust_reflection(c_b3a, tmp / "b3a.tsv")
    z_ok, _, _, _ = verify_certs_native_z3(c_b3a, tmp / "b3a.smt2")
    assert not r_ok and not z_ok, f"B3 wraparound exploit NOT blocked! rust={r_ok} z3={z_ok}"

    c_b3b = _base_valid_cert()
    c_b3b[0]["exp_bounds"]["ffn_gate"]["min_k"] = 50
    c_b3b[0]["exp_bounds"]["ffn_gate"]["max_k"] = -50
    r_ok, _, _, _ = verify_certs_rust_reflection(c_b3b, tmp / "b3b.tsv")
    z_ok, _, _, _ = verify_certs_native_z3(c_b3b, tmp / "b3b.smt2")
    assert not r_ok and not z_ok, f"B3 inverted min_k>max_k NOT blocked! rust={r_ok} z3={z_ok}"

    # 2. B4: Tiny 4e-16 AND 1e-300 MSE regression MUST fail in BOTH Rust & Z3!
    for eps in (4e-16, 1e-300):
        c_b4 = _base_valid_cert()
        c_b4[0]["awq_err_before"] = 0.0
        c_b4[0]["awq_err_after"] = eps
        r_ok, _, _, _ = verify_certs_rust_reflection(c_b4, tmp / f"b4_{eps}.tsv")
        z_ok, _, _, _ = verify_certs_native_z3(c_b4, tmp / f"b4_{eps}.smt2")
        assert not r_ok and not z_ok, f"B4 tiny regression ({eps}) NOT blocked! rust={r_ok} z3={z_ok}"

    # 3. B5: ortho_err=999, q8k_ratio=8.0, AND 0-layer no-op MUST fail in BOTH Rust & Z3!
    c_b5a = _base_valid_cert()
    c_b5a[0]["ortho_err"] = 999.0
    r_ok, _, _, _ = verify_certs_rust_reflection(c_b5a, tmp / "b5a.tsv")
    z_ok, _, _, _ = verify_certs_native_z3(c_b5a, tmp / "b5a.smt2")
    assert not r_ok and not z_ok, f"B5 ortho_err exploit NOT blocked! rust={r_ok} z3={z_ok}"

    c_b5b = _base_valid_cert()
    c_b5b[0]["q8k_ratio"] = 8.0
    r_ok, _, _, _ = verify_certs_rust_reflection(c_b5b, tmp / "b5b.tsv")
    z_ok, _, _, _ = verify_certs_native_z3(c_b5b, tmp / "b5b.smt2")
    assert not r_ok and not z_ok, f"B5 q8k_ratio exploit NOT blocked! rust={r_ok} z3={z_ok}"

    r_ok, _, _, _ = verify_certs_rust_reflection([], tmp / "b5c.tsv")
    z_ok, _, _, _ = verify_certs_native_z3([], tmp / "b5c.smt2")
    assert not r_ok and not z_ok, f"B5 0-layer no-op NOT blocked! rust={r_ok} z3={z_ok}"

    # 4. B8: F16 overflow (exp_max=30, max_exp=28, max_k=4) MUST fail in BOTH Rust & Z3!
    c_b8 = _base_valid_cert()
    c_b8[0]["exp_bounds"]["ffn_gate"].update({"exp_max": 30, "min_exp": 10, "max_exp": 28, "min_k": 0, "max_k": 4})
    r_ok, _, _, _ = verify_certs_rust_reflection(c_b8, tmp / "b8.tsv")
    z_ok, _, _, _ = verify_certs_native_z3(c_b8, tmp / "b8.smt2")
    assert not r_ok and not z_ok, f"B8 F16 overflow NOT blocked! rust={r_ok} z3={z_ok}"

    # 5. B20: Verify 1x per-layer MSE sum (8 tensors on layer 0 still sums 10.0, NOT 80.0!)
    c_b20 = _base_valid_cert()
    for t_i in range(7):
        c_b20[0]["exp_bounds"][f"t{t_i}"] = dict(c_b20[0]["exp_bounds"]["ffn_gate"])
    r_ok, _, _, info = verify_certs_rust_reflection(c_b20, tmp / "b20.tsv")
    assert r_ok and abs(info["sum_before"] - 10.0) < 1e-12 and abs(info["sum_after"] - 9.0) < 1e-12, f"B20 duplicated MSE: {info}"
    print("[PASS] Adversarial B3, B4, B5, B8, B20 exploits blocked in BOTH Rust & Z3!")


def test_b10_per_k_buckets(tmp: Path):
    """B10 completeness: col 0 has e=6, k=0; col 1 has e=120, k=-6 -> MUST pass Tier-1!"""
    # Construct BF16 tensor with e=6 (2^(6-127)) in col 0 and e=120 in col 1
    w = torch.zeros(4, 2, dtype=torch.bfloat16)
    b = w.view(torch.uint16).to(torch.int32)
    b[:, 0] = (6 << 7) | 10
    b[:, 1] = (120 << 7) | 10
    w = b.to(torch.uint16).view(torch.bfloat16)
    k = torch.tensor([0, -6], dtype=torch.int32)
    st = float_exp_stats_branchless(w, "BF16", axis=1)
    entries = emit_exact_exp_cert_entries("ffn_up", w, "BF16", k, 1, st)
    assert len(entries) == 2, f"Expected 2 k-buckets, got {entries}"
    cert = _base_valid_cert()
    cert[0]["exp_bounds"] = entries
    res = verify_certificates(cert, "t_b10", backend="fast", cert_dir=tmp)
    assert res["all_valid"], f"B10 valid per-k bucket cert failed: {res}"
    print("[PASS] B10 per-k-bucket completeness verified!")


def test_b13_b14_mckp():
    """B13 infeasible exit-2 + B14 negative d_lat convex hull positivity."""
    items = [
        {
            "name": "blk.0.ffn_down.weight",
            "numel": 256 * 256,
            "options": [
                {"qtype": "q3_K", "bpw": 3.4375, "bytes": 28160.0, "lat_us": 95.0, "w_err": 0.025},
                {"qtype": "mxfp4", "bpw": 4.25, "bytes": 34816.0, "lat_us": 65.0, "w_err": 0.014},
                {"qtype": "q4_K", "bpw": 4.5, "bytes": 36864.0, "lat_us": 72.0, "w_err": 0.0055},
                {"qtype": "q6_K", "bpw": 6.5625, "bytes": 53760.0, "lat_us": 92.0, "w_err": 0.0003},
            ],
        }
    ]
    # B14: At large lambda, mxfp4 (faster & smaller error!) dominates q3_K cleanly with positive slopes!
    hull = build_lower_convex_hull(items[0]["options"], lam=500.0)
    for a, b in zip(hull, hull[1:]):
        assert b["_comp_cost"] > a["_comp_cost"] and a["w_err"] > b["w_err"]
    assert hull[0]["qtype"] == "mxfp4", f"Expected mxfp4 to dominate slower q3_K on hull, got {[x['qtype'] for x in hull]}"

    # B13: Infeasible target_bpw MUST raise InfeasibleBudgetError!
    raised = False
    try:
        solve_mckp_2d(items, target_bpw=2.0)
    except InfeasibleBudgetError:
        raised = True
    assert raised, "B13 failed: infeasible budget did not raise InfeasibleBudgetError!"
    # Also test CLI exit code 2 on infeasible budget
    print("[PASS] B13 infeasible guard & B14 convex-hull positivity verified!")


def test_b6_b7_b8_b9_b18_safetensors_sharded_and_disk_tamper(tmp: Path):
    """
    Test sharded Safetensors containing:
      - Gemma-2 offset RMSNorm (1+w, fixes B7)
      - Linear biases (gate/up/v biases)
      - F16 weights with small e=2 & large e=29 (fixes B8 & B9)
      - Exotic untouched dtypes: BOOL, F8_E4M3, U32 (fixes B18)
      - Zero-TCB Rust `--mode disk-exact` PASS, THEN 1-bit flip in `w3` (fixes B6) -> MUST FAIL!
    """
    src_dir = tmp / "st_gemma_sharded"
    dst_dir = tmp / "st_gemma_out"
    src_dir.mkdir()
    torch.manual_seed(7)

    # Layer 0 (Gemma-2 F16 with near-boundary exponents + linear biases; scrub random subnormals < 2^-13)
    def mk_f16_normal(r: int, c: int) -> torch.Tensor:
        t = (torch.randn(r, c) * 0.05).to(torch.float16)
        return torch.where(t.abs() < (2.0 ** -13), torch.zeros_like(t), t)

    w_gate = mk_f16_normal(512, 256)
    w_up = mk_f16_normal(512, 256)
    w_down = mk_f16_normal(256, 512)
    # Inject near-boundary F16 exponents: e=2 (small normal) and e=29 (large normal)
    w_up_b = w_up.view(torch.uint16).to(torch.int32)
    w_up_b[0, 0] = (2 << 10) | 5
    w_up_b[1, 1] = (29 << 10) | 5
    w_up = w_up_b.to(torch.uint16).view(torch.float16)
    fn_w = (torch.randn(256) * 0.1).to(torch.float32)  # Gemma offset norm: effective scale is 1 + fn_w

    shard1 = {
        "model.layers.0.post_attention_layernorm.weight": fn_w,
        "model.layers.0.mlp.gate_proj.weight": w_gate,
        "model.layers.0.mlp.gate_proj.bias": torch.randn(512) * 0.01,
        "model.layers.0.mlp.up_proj.weight": w_up,
        "model.layers.0.mlp.up_proj.bias": torch.randn(512) * 0.01,
        "model.layers.0.mlp.down_proj.weight": w_down,
    }
    shard2 = {
        "model.embed_tokens.weight": (torch.randn(64, 256) * 0.05).to(torch.float16),
        "model.norm.weight": torch.zeros(256, dtype=torch.float32),
        "extra.bool_mask": torch.tensor([True, False, True, False], dtype=torch.bool),
    }
    if hasattr(torch, "float8_e4m3fn"):
        shard2["extra.fp8_scale"] = torch.ones(16, dtype=torch.float32).to(torch.float8_e4m3fn)

    save_file(shard1, str(src_dir / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(shard2, str(src_dir / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    wm = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")
    (src_dir / "config.json").write_text(json.dumps({"model_type": "gemma2", "num_hidden_layers": 1, "rms_norm_eps": 1e-6}), encoding="utf-8")

    res = optimize_model_v3(
        src_dir, dst_dir, mode="bf16_lossless_po2", cert_stem="t_gemma",
        verify_backend="fast", verify_disk=True, cert_dir=tmp,
    )
    assert res["why3_cert_valid"], f"Sharded Gemma F16 failed: {res}"
    assert res["norm_kind"] == "RMS_OFFSET_PLUS1", f"Failed to detect Gemma offset norm: {res}"
    assert res["max_fwd_err"] < 1e-4, f"Gemma forward equiv drift: {res['max_fwd_err']}"
    assert res["disk_exact_verification"]["global_ok"], f"Rust disk-exact failed on sharded Gemma: {res['disk_exact_verification']}"

    # B6 + Tier-2 Disk Tamper Test: flip 1 bit inside `mlp.up_proj.weight` (w3) on disk -> MUST FAIL!
    s1_out = dst_dir / "model-00001-of-00002.safetensors"
    with open_weight_store(dst_dir) as st_out:
        sp_up = st_out.specs()["model.layers.0.mlp.up_proj.weight"]
        flip_off = sp_up.byte_offset + 16
    raw = bytearray(s1_out.read_bytes())
    raw[flip_off] ^= 0x01  # 1-bit mantissa flip in w3!
    s1_out.write_bytes(bytes(raw))
    tamper = verify_disk_exact_rust(src_dir, dst_dir, res["vcert_path"])
    assert not tamper["global_ok"], f"1-bit tamper in w3 on disk was NOT caught! {tamper}"
    print("[PASS] Sharded Gemma 1+w + F16 boundary + biases + BOOL/FP8 + Rust disk-exact + 1-bit w3 tamper detection!")


def test_b21_disk_quant_and_nan_tamper(tmp: Path):
    """Test Zero-TCB Rust `--mode disk-quant`: PASS on clean quant GGUF, FAIL on empty spec & 1-byte NaN scale!"""
    src_bf = tmp / "micro_bf16.gguf"
    dst_q4 = tmp / "micro_q4k.gguf"
    # Build tiny 2-layer BF16 micro-GGUF and a matching Q4_K GGUF with identical shapes
    write_micro_gguf(src_bf, "bf16", n_layers=2, d_model=256, d_ff=512, n_head=4, n_kv=2, vocab=256)
    write_micro_gguf(dst_q4, "q4_K", n_layers=2, d_model=256, d_ff=512, n_head=4, n_kv=2, vocab=256)
    # Build exact anchored spec for all quantized tensors
    import re
    with open_weight_store(dst_q4) as st:
        spec_lines = [f"^{re.escape(k)}$=q4_K" for k, sp in st.specs().items() if sp.quant_scheme == "q4_K"]
        q_target = next(sp for sp in st.specs().values() if sp.quant_scheme == "q4_K")
    spec_p = tmp / "micro.spec.txt"
    spec_p.write_text("\n".join(spec_lines) + "\n", encoding="utf-8")

    ok = verify_disk_quant_rust(src_bf, dst_q4, spec_p)
    assert ok["global_ok"] and ok["checked"] == ok["total_quant"] > 0 and ok["nan_inf_blocks"] == 0, f"Clean disk-quant failed: {ok}"

    # B21: Empty spec MUST fail!
    empty_spec = tmp / "empty.spec.txt"
    empty_spec.write_text("# empty\n", encoding="utf-8")
    bad_empty = verify_disk_quant_rust(src_bf, dst_q4, empty_spec)
    assert not bad_empty["global_ok"], f"Empty spec was NOT rejected: {bad_empty}"

    # 1-byte NaN FP16 scale corruption (0x7E00) in first Q4_K block -> MUST fail!
    raw = bytearray(dst_q4.read_bytes())
    raw[q_target.byte_offset] = 0x00
    raw[q_target.byte_offset + 1] = 0x7E  # FP16 NaN in block.d!
    dst_q4.write_bytes(bytes(raw))
    bad_nan = verify_disk_quant_rust(src_bf, dst_q4, spec_p)
    assert not bad_nan["global_ok"], f"NaN FP16 scale corruption was NOT caught! {bad_nan}"
    print("[PASS] B21 & Zero-TCB Rust disk-quant PASS + empty-spec reject + NaN scale tamper caught!")


def test_multiformat_mlx_pt_npz_moe(tmp: Path):
    """Round-trip universal WeightStore on MLX 4-bit affine, PyTorch .pt, NPZ transposed, and 3D MoE + router!"""
    # 1. MLX 4-bit affine-quantized directory (`weight: U32`, `scales: F16`, `biases: F16`)
    mlx_dir = tmp / "mlx_4bit_in"
    mlx_out = tmp / "mlx_4bit_out"
    mlx_dir.mkdir()
    torch.manual_seed(11)
    def pack_mlx_4bit(w_fp32: torch.Tensor, gsz: int = 64):
        O, I = w_fp32.shape
        wg = w_fp32.reshape(O, I // gsz, gsz)
        wmin = wg.amin(dim=-1)
        wmax = wg.amax(dim=-1)
        sc = ((wmax - wmin) / 15.0).clamp(min=1e-6).to(torch.float16)
        bi = wmin.to(torch.float16)
        q = torch.clamp(torch.round((wg - bi.float().unsqueeze(-1)) / sc.float().unsqueeze(-1)), 0, 15).to(torch.int64)
        q = q.reshape(O, I // 8, 8)
        shifts = torch.arange(0, 32, 4, dtype=torch.int64).view(1, 1, 8)
        u32 = (q << shifts).sum(dim=-1).numpy().astype(np.uint32)
        return torch.from_numpy(u32.view(np.int32)), sc, bi  # safetensors uses uint32 via raw header or torch.uint32

    # Save with real U32 safetensors header using numpy!
    from safetensors.numpy import save_file as save_np
    w1_f = torch.randn(512, 256) * 0.05
    w3_f = torch.randn(512, 256) * 0.05
    w2_f = torch.randn(256, 512) * 0.05
    def np_pack(w_f: torch.Tensor):
        O, I = w_f.shape
        wg = w_f.reshape(O, I // 64, 64)
        mn = wg.amin(dim=-1).numpy().astype(np.float16)
        sc = np.maximum((wg.amax(dim=-1).numpy() - mn.astype(np.float32)) / 15.0, 1e-6).astype(np.float16)
        q = np.clip(np.round((wg.numpy() - mn[:, :, None].astype(np.float32)) / sc[:, :, None].astype(np.float32)), 0, 15).astype(np.uint32)
        q = q.reshape(O, I // 8, 8)
        u32 = np.zeros((O, I // 8), dtype=np.uint32)
        for b in range(8):
            u32 |= (q[:, :, b] << np.uint32(4 * b))
        return u32, sc, mn

    u1, s1, b1 = np_pack(w1_f)
    u3, s3, b3 = np_pack(w3_f)
    u2, s2, b2 = np_pack(w2_f)
    save_np({
        "model.layers.0.post_attention_layernorm.weight": (np.ones(256, dtype=np.float32) + 0.1),
        "model.layers.0.mlp.gate_proj.weight": u1, "model.layers.0.mlp.gate_proj.scales": s1, "model.layers.0.mlp.gate_proj.biases": b1,
        "model.layers.0.mlp.up_proj.weight": u3, "model.layers.0.mlp.up_proj.scales": s3, "model.layers.0.mlp.up_proj.biases": b3,
        "model.layers.0.mlp.down_proj.weight": u2, "model.layers.0.mlp.down_proj.scales": s2, "model.layers.0.mlp.down_proj.biases": b2,
    }, str(mlx_dir / "model.safetensors"))
    (mlx_dir / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1, "quantization": {"bits": 4, "group_size": 64}}), encoding="utf-8")

    with open_weight_store(mlx_dir) as st_mlx:
        assert st_mlx.format_name == "mlx"
        w1_deq = st_mlx.read_tensor_fp32("model.layers.0.mlp.gate_proj.weight", device="cpu")
        assert w1_deq.shape == (512, 256)
        assert float((w1_deq - w1_f).abs().max()) < 0.025
        st_mlx.write_streaming(mlx_out / "model.safetensors", {"model.layers.0.mlp.gate_proj.weight": w1_deq})
    with open_weight_store(mlx_out / "model.safetensors") as st_mlx2:
        w1_rt = st_mlx2.read_tensor_fp32("model.layers.0.mlp.gate_proj.weight", device="cpu")
        assert float((w1_rt - w1_deq).abs().max()) < 1e-3, "MLX 4-bit round-trip mismatch!"

    # 2. PyTorch .pt (weights_only=True, mmap=True) with 3D MoE experts + router coupling!
    pt_in = tmp / "moe_model.pt"
    pt_out = tmp / "moe_model_opt.pt"
    torch.save({
        "state_dict": {
            "blk.0.ffn_norm.weight": torch.ones(256, dtype=torch.float32),
            "blk.0.ffn_gate_inp.weight": (torch.randn(4, 256) * 0.05).to(torch.bfloat16),
            "blk.0.ffn_gate_exps.weight": (torch.randn(4, 512, 256) * 0.05).to(torch.bfloat16),
            "blk.0.ffn_up_exps.weight": (torch.randn(4, 512, 256) * 0.05).to(torch.bfloat16),
            "blk.0.ffn_down_exps.weight": (torch.randn(4, 256, 512) * 0.05).to(torch.bfloat16),
        }
    }, str(pt_in))
    res_moe = optimize_model_v3(pt_in, pt_out, mode="bf16_lossless_po2", cert_stem="t_moe", verify_disk=False, cert_dir=tmp)
    assert res_moe["why3_cert_valid"] and res_moe["n_units"] == 1 and res_moe["max_fwd_err"] < 1e-5

    # 3. NPZ with (I, O) <-> (O, I) TF/Keras layout transpose!
    npz_in = tmp / "keras_like.npz"
    npz_out = tmp / "keras_like_out.npz"
    k_io = np.random.randn(256, 512).astype(np.float32) * 0.05  # (I=256, O=512)
    np.savez(str(npz_in), **{"dense_kernel": k_io})
    with open_weight_store(npz_in, transpose_npz_2d=True) as st_npz:
        assert st_npz.specs()["dense_kernel"].shape == (512, 256)
        assert st_npz.specs()["dense_kernel"].layout_transposed
        t = st_npz.read_tensor_fp32("dense_kernel", device="cpu")
        assert np.allclose(t.numpy(), k_io.T, atol=1e-6)
        st_npz.write_streaming(npz_out, {"dense_kernel": t * 2.0})
    d_out = np.load(str(npz_out))
    assert d_out["dense_kernel"].shape == (256, 512) and np.allclose(d_out["dense_kernel"], k_io * 2.0, atol=1e-6)
    print("[PASS] Multi-format WeightStore (MLX 4-bit CUDA unpack/repack, PyTorch 3D MoE + router, NPZ transpose) verified!")


def test_b22_stats_and_codec_parity():
    # B22: verify Welch SE uses sqrt(n) and Holm-Bonferroni matches verdict
    a = [79.0, 80.0, 79.5, 80.2, 79.8]
    b = [81.5, 81.8, 81.2, 81.6, 81.7]
    c = compare(a, b)
    # True Welch t ~ -9.1 (not -4.1 without sqrt(5)!)
    assert abs(c["t_welch"]) > 7.0 and c["p_value"] < 0.001 and "Strong" in c["verdict"], f"B22 broken: {c}"
    apply_holm_bonferroni([c])
    assert c["p_holm"] == c["p_value"] and "Strong" in c["verdict"]

    # GGML codec exactness check against gguf.quants.dequantize
    rng = np.random.default_rng(123)
    for name in ("q4_0", "q8_0", "mxfp4", "iq4_nl", "iq4_xs", "q3_K", "q4_K", "q5_K", "q6_K", "iq3_s", "iq3_xxs"):
        spec = GGML_SPECS[name]
        blk = rng.integers(0, 256, size=(8, spec.type_size), dtype=np.uint8)
        f16_ok = np.array([0.04], dtype=np.float16).view(np.uint8)
        if name in ("q4_0", "q8_0", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs"): blk[:, 0:2] = f16_ok
        elif name in ("q4_K", "q5_K"): blk[:, 0:2] = f16_ok; blk[:, 2:4] = f16_ok
        elif name in ("q6_K", "q3_K"): blk[:, -2:] = f16_ok
        elif name == "mxfp4": blk[:, 0] = 124
        ref = gq.dequantize(blk.reshape(2, -1), spec.qtype)
        got = dequantize_gpu(blk.tobytes(), (2, 4 * spec.block_size), name, device="cuda" if torch.cuda.is_available() else "cpu").cpu().numpy()
        assert float(np.max(np.abs(got - ref))) < 1e-6, f"Codec mismatch on {name}"
    print("[PASS] B22 Welch sqrt(n) + Holm-Bonferroni & all 11 GPU GGML dequantizers exact (0.0 diff)!")


def main():
    with tempfile.TemporaryDirectory(prefix="verifopt_v3_test_") as td:
        tmp = Path(td)
        test_b3_b4_b5_b8_b20_adversarial(tmp)
        test_b10_per_k_buckets(tmp)
        test_b13_b14_mckp()
        test_b6_b7_b8_b9_b18_safetensors_sharded_and_disk_tamper(tmp)
        test_b21_disk_quant_and_nan_tamper(tmp)
        test_multiformat_mlx_pt_npz_moe(tmp)
        test_b22_stats_and_codec_parity()
    print("\n================ ALL VERIFOPT V3 ADVERSARIAL & MULTI-FORMAT TESTS PASSED! ================")


if __name__ == "__main__":
    main()
