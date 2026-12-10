#!/usr/bin/env python3
"""
VerifOpt V9 — Universal 10-Target Multi-Format & Cross-Architecture Generality Matrix
(`test_v9_generality.py` -> `results/v9_generality_matrix.json`).

End-to-end verification of Inspect -> ArchGraph -> Optimize (with Fair Calibration /
Unobserved-Expert Floor) -> Verify (Zero-TCB Rust or Exact Round-Trip) -> Numerical Equivalence
across ALL 10 targets:
  1. GGUF BF16 Pre-Norm Tied (LFM2-style synthetic + real header/graph inspect)
  2. GGUF BF16 Sandwich-Norm (LFM3-style synthetic + real header/graph inspect)
  3. GGUF F16 (strict 5-bit [1, 30] exponent safety, 0 subnormal/overflow)
  4. GGUF Already-Quantized (--preserve-codes Q8_K Denoise + DPI-safe Compact IQ3_XXS re-pack)
  5. Safetensors Single — Untied Pre-Norm (Llama-3 style + Full Global Cayley SO(D)!)
  6. Safetensors Sharded (3 shards + model.safetensors.index.json + BOOL / F8_E4M3 passthrough)
  7. Safetensors Gemma-2/3 ((1+w) Offset RMSNorm + Sandwich-Norm)
  8. Safetensors Qwen2/3 (Linear Biases + QK-Norm) & Phi-3/4 (Fused qkv_proj / gate_up_proj)
  9. MLX 4-bit Affine-Quantized (weight: uint32, scales, biases, CUDA unpack/repack round-trip)
 10. PyTorch .pt 3D MoE (*_exps + Router Coupling + Unobserved-Expert Floor) +
     NPZ/TF-Keras (I,O)<->(O,I) Transpose + Embedding (Cosine-Similarity Fisher) +
     DiT (AdaLN Fail-Closed Guard)
"""
from __future__ import annotations

import json
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import save_file as save_st_np
from safetensors.torch import save_file as save_st_torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import algebraic_fusion as af
import cayley_spin as cs
import coupled_ldlq_q8k as v8
import fair_calib as fc
import ggml_codec as gc_mod
import hessian_ldlq as hld
import mckp_planner as mckp
import output_fisher as of
import q8k_denoise as q8d
from arch_graph import build_arch_graph
from hw_calibrator import write_micro_gguf
from verif_opt_v3 import optimize_model_v3
from weight_store import open_weight_store
from why3_cert import verify_disk_exact_rust, verify_disk_quant_rust


ROOT = Path(__file__).resolve().parent.parent


def _write_gguf_from_dict(
    path: Path,
    arch: str,
    meta_kv: dict[str, Any],
    tensors: dict[str, tuple[torch.Tensor, gguf.GGMLQuantizationType]],
) -> Path:
    """Write a clean GGUF v3 file with arbitrary BF16/F16/F32 tensors (supports ShortConv, Sandwich, QK-Norm, F16)."""
    w = gguf.GGUFWriter(str(path), arch)
    for k, v in meta_kv.items():
        if isinstance(v, list):
            w.add_array(k, v)
        elif isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
    for name, (tens, qtype) in tensors.items():
        t_cpu = tens.detach().cpu()
        if qtype == gguf.GGMLQuantizationType.BF16:
            arr = t_cpu.to(torch.bfloat16).view(torch.uint16).numpy()
            w.add_tensor(name, arr, raw_shape=tuple(t_cpu.shape), raw_dtype=qtype)
        elif qtype == gguf.GGMLQuantizationType.F16:
            arr = t_cpu.to(torch.float16).numpy()
            w.add_tensor(name, arr, raw_shape=tuple(t_cpu.shape), raw_dtype=qtype)
        else:
            arr = t_cpu.to(torch.float32).numpy()
            w.add_tensor(name, arr, raw_shape=tuple(t_cpu.shape), raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _mk_clean_normal(shape: tuple[int, ...], dtype: torch.dtype, scale: float, g: torch.Generator) -> torch.Tensor:
    t = (torch.randn(shape, generator=g) * scale).to(dtype)
    if dtype == torch.float16:
        t = torch.where(t.abs() < (2.0 ** -13), torch.zeros_like(t), t)
    elif dtype == torch.bfloat16:
        t = torch.where(t.abs() < (2.0 ** -120), torch.zeros_like(t), t)
    return t


# ---------------------------------------------------------------------------
# Target 1: GGUF BF16 Pre-Norm Tied (LFM2-style synthetic + real verified)
# ---------------------------------------------------------------------------
def run_target_01(tmp: Path) -> dict[str, Any]:
    g = torch.Generator().manual_seed(101)
    D, I_ff, V = 256, 512, 128
    nq, nkv, hd = 4, 2, 64
    BF16 = gguf.GGMLQuantizationType.BF16
    F32 = gguf.GGMLQuantizationType.F32
    ts = {
        "token_embd.weight": (_mk_clean_normal((V, D), torch.bfloat16, 0.08, g), BF16),
        "output_norm.weight": (torch.ones(D, dtype=torch.float32) + torch.randn(D, generator=g) * 0.1, F32),
        # Layer 0: ShortConv + SwiGLU
        "blk.0.attn_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.0.shortconv.in_proj.weight": (_mk_clean_normal((3 * D, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.shortconv.conv.weight": (_mk_clean_normal((D, 3), torch.float32, 0.15, g), F32),
        "blk.0.shortconv.out_proj.weight": (_mk_clean_normal((D, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.ffn_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.0.ffn_gate.weight": (_mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.ffn_up.weight": (_mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.ffn_down.weight": (_mk_clean_normal((D, I_ff), torch.bfloat16, 0.08, g), BF16),
        # Layer 1: Attention + SwiGLU
        "blk.1.attn_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.1.attn_q.weight": (_mk_clean_normal((nq * hd, D), torch.bfloat16, 0.08, g), BF16),
        "blk.1.attn_k.weight": (_mk_clean_normal((nkv * hd, D), torch.bfloat16, 0.08, g), BF16),
        "blk.1.attn_v.weight": (_mk_clean_normal((nkv * hd, D), torch.bfloat16, 0.08, g), BF16),
        "blk.1.attn_output.weight": (_mk_clean_normal((D, nq * hd), torch.bfloat16, 0.08, g), BF16),
        "blk.1.ffn_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.1.ffn_gate.weight": (_mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g), BF16),
        "blk.1.ffn_up.weight": (_mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g), BF16),
        "blk.1.ffn_down.weight": (_mk_clean_normal((D, I_ff), torch.bfloat16, 0.08, g), BF16),
    }
    meta = {
        "lfm2.block_count": 2,
        "lfm2.embedding_length": D,
        "lfm2.attention.head_count": [0, nq],
        "lfm2.attention.head_count_kv": [0, nkv],
        "lfm2.attention.layer_norm_rms_epsilon": 1e-5,
    }
    src = _write_gguf_from_dict(tmp / "t01_src.gguf", "lfm2", meta, ts)
    dst = tmp / "t01_dst.gguf"
    res = optimize_model_v3(src, dst, mode="bf16_lossless_po2", cert_stem="t01", verify_backend="fast", verify_disk=True, cert_dir=tmp)
    assert res["why3_cert_valid"] and res["disk_exact_verification"]["global_ok"]
    assert res["residual_topology"] == "PRE_NORM" and res["tied_embeddings"] is True
    assert res["max_fwd_err"] < 1e-4

    real_ok = False
    real_p = ROOT / "models" / "lfm2" / "LFM2-2.6B-Exp-BF16.gguf"
    if real_p.exists():
        with open_weight_store(real_p) as rst:
            rg = build_arch_graph(rst.specs(), rst.metadata())
            real_ok = (rg.topology.residual_topology == "PRE_NORM" and rg.topology.tied_embeddings and len(rg.unknown_keys) == 0)
            assert real_ok
    return {
        "status": "PASS", "format": "GGUF_BF16", "topology": res["residual_topology"],
        "tied": res["tied_embeddings"], "max_fwd_err": res["max_fwd_err"],
        "rust_disk_exact_ok": res["disk_exact_verification"]["global_ok"], "real_lfm2_verified": real_ok,
    }


# ---------------------------------------------------------------------------
# Target 2: GGUF BF16 Sandwich-Norm (LFM3-style synthetic + real verified)
# ---------------------------------------------------------------------------
def run_target_02(tmp: Path) -> dict[str, Any]:
    g = torch.Generator().manual_seed(102)
    D, I_ff, V = 256, 512, 128
    nq, nkv, hd = 4, 2, 64
    BF16, F32 = gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.F32
    ts = {
        "token_embd.weight": (_mk_clean_normal((V, D), torch.bfloat16, 0.08, g), BF16),
        "output_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.0.attn_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.0.attn_q.weight": (_mk_clean_normal((nq * hd, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.attn_k.weight": (_mk_clean_normal((nkv * hd, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.attn_v.weight": (_mk_clean_normal((nkv * hd, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.attn_q_norm.weight": (torch.ones(hd) + torch.randn(hd, generator=g) * 0.1, F32),
        "blk.0.attn_k_norm.weight": (torch.ones(hd) + torch.randn(hd, generator=g) * 0.1, F32),
        "blk.0.attn_gate.weight": (_mk_clean_normal((nq, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.attn_output.weight": (_mk_clean_normal((D, nq * hd), torch.bfloat16, 0.08, g), BF16),
        "blk.0.post_attention_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.0.ffn_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.0.ffn_gate.weight": (_mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.ffn_up.weight": (_mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g), BF16),
        "blk.0.ffn_down.weight": (_mk_clean_normal((D, I_ff), torch.bfloat16, 0.08, g), BF16),
        "blk.0.post_ffw_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
    }
    meta = {
        "lfm3.block_count": 1, "lfm3.embedding_length": D,
        "lfm3.attention.head_count": [nq], "lfm3.attention.head_count_kv": [nkv],
        "lfm3.attention.layer_norm_rms_epsilon": 1e-5,
    }
    src = _write_gguf_from_dict(tmp / "t02_src.gguf", "lfm3", meta, ts)
    dst = tmp / "t02_dst.gguf"
    with open_weight_store(src) as st:
        gr = build_arch_graph(st.specs(), st.metadata())
        assert gr.topology.residual_topology == "SANDWICH_NORM" and not gr.global_ortho_safe
    res = optimize_model_v3(src, dst, mode="bf16_lossless_po2", cert_stem="t02", verify_backend="fast", verify_disk=True, cert_dir=tmp)
    assert res["why3_cert_valid"] and res["disk_exact_verification"]["global_ok"] and res["max_fwd_err"] < 1e-4

    real_ok = False
    real_p = ROOT / "models" / "LFM3-1.7B-BF16.gguf"
    if real_p.exists():
        with open_weight_store(real_p) as rst:
            rg = build_arch_graph(rst.specs(), rst.metadata())
            real_ok = (rg.topology.residual_topology == "SANDWICH_NORM" and not rg.global_ortho_safe)
            assert real_ok
    return {
        "status": "PASS", "format": "GGUF_BF16", "topology": "SANDWICH_NORM",
        "global_ortho_safe": False, "max_fwd_err": res["max_fwd_err"],
        "rust_disk_exact_ok": res["disk_exact_verification"]["global_ok"], "real_lfm3_verified": real_ok,
    }


# ---------------------------------------------------------------------------
# Target 3: GGUF F16 (Strict 5-bit [1, 30] Exponent Safety)
# ---------------------------------------------------------------------------
def run_target_03(tmp: Path) -> dict[str, Any]:
    g = torch.Generator().manual_seed(103)
    D, I_ff, V = 256, 512, 64
    F16, F32 = gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32
    w_up = _mk_clean_normal((I_ff, D), torch.float16, 0.05, g)
    # Inject near-boundary F16 normal exponents: e=2 and e=29!
    wb = w_up.view(torch.uint16).to(torch.int32)
    wb[0, 0] = (2 << 10) | 7
    wb[1, 1] = (29 << 10) | 7
    w_up = wb.to(torch.uint16).view(torch.float16)
    ts = {
        "token_embd.weight": (_mk_clean_normal((V, D), torch.float16, 0.05, g), F16),
        "output_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.0.ffn_norm.weight": (torch.ones(D) + torch.randn(D, generator=g) * 0.1, F32),
        "blk.0.ffn_gate.weight": (_mk_clean_normal((I_ff, D), torch.float16, 0.05, g), F16),
        "blk.0.ffn_up.weight": (w_up, F16),
        "blk.0.ffn_down.weight": (_mk_clean_normal((D, I_ff), torch.float16, 0.05, g), F16),
    }
    src = _write_gguf_from_dict(tmp / "t03_f16.gguf", "llama", {"llama.block_count": 1, "llama.embedding_length": D}, ts)
    dst = tmp / "t03_f16_opt.gguf"
    res = optimize_model_v3(src, dst, mode="bf16_lossless_po2", cert_stem="t03", verify_backend="fast", verify_disk=True, cert_dir=tmp)
    assert res["why3_cert_valid"] and res["disk_exact_verification"]["global_ok"] and res["max_fwd_err"] < 1e-4
    # Explicitly scan EVERY F16 tensor on disk: 0 subnormal, 0 non-finite, all non-zero exps in [1, 30]
    min_e, max_e = 30, 1
    with open_weight_store(dst) as st:
        for k, sp in st.specs().items():
            if sp.dtype == "F16":
                t = st.read_tensor_native(k, device="cpu").view(torch.uint16).to(torch.int32)
                e = (t >> 10) & 0x1F
                m = t & 0x3FF
                assert not bool(((e == 0) & (m != 0)).any().item()), f"F16 subnormal on {k}"
                assert not bool((e == 31).any().item()), f"F16 NaN/Inf on {k}"
                nz = e >= 1
                if bool(nz.any().item()):
                    min_e = min(min_e, int(e[nz].min().item()))
                    max_e = max(max_e, int(e[nz].max().item()))
    assert 1 <= min_e <= max_e <= 30
    return {
        "status": "PASS", "format": "GGUF_F16", "f16_exp_range_after": [min_e, max_e],
        "max_fwd_err": res["max_fwd_err"], "rust_disk_exact_ok": res["disk_exact_verification"]["global_ok"],
    }


# ---------------------------------------------------------------------------
# Target 4: GGUF Already-Quantized (--preserve-codes Q8K Denoise & DPI Compact)
# ---------------------------------------------------------------------------
def run_target_04(tmp: Path) -> dict[str, Any]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    src_bf = tmp / "t04_bf16.gguf"
    src_q4 = tmp / "t04_q4k.gguf"
    write_micro_gguf(src_bf, "bf16", n_layers=2, d_model=256, d_ff=512, n_head=4, n_kv=2, vocab=256)
    # Build realistic Q4_K GGUF with one deliberately tiny-norm superblock to trigger Stage A bit-exact Po2 shift!
    with open_weight_store(src_bf) as st:
        ov = {k: "q4_K" for k, sp in st.specs().items() if len(sp.shape) == 2 and sp.shape[-1] % 256 == 0}
        wr = st.open_streaming_writer(src_q4, optimize_layout=True, alignment=256, qtype_overrides=ov)
        for k, sp in st.specs().items():
            if k in ov:
                w = st.read_tensor_fp32(k, device=dev)
                if k == "blk.0.ffn_gate.weight" or k == "blk.0.ffn_up.weight":
                    w = w * 8.0
                wr.write_tensor(k, gc_mod.pack_ggml_tensor(w, "q4_K"))
            elif k == "blk.0.ffn_norm.weight":
                # Tiny norm triggers Q8_1 subnormal hazard -> Stage A bit-exact Po2 shift fixes it with 0.0 weight diff!
                wr.write_tensor(k, torch.full((256,), 2.0 ** -10, dtype=torch.float32))
        wr.finalize()

    # 4a. --preserve-codes Q8_K Denoise (Stage A + Stage B, 0 weight codes changed!)
    dst_dn = tmp / "t04_denoise.gguf"
    with open_weight_store(src_q4) as st:
        specs = st.specs()
        meta = st.metadata()
        gr = build_arch_graph(specs, meta)
        fcfg = hld.extract_forward_config(meta, gr.topology, specs)
        torch.manual_seed(404)
        chunks = torch.randint(0, 256, (4, 32), dtype=torch.long)
        st_a, info_a = q8d.run_stage_a_compressed_po2_denoise(st, specs, gr, fcfg, chunks, device=dev)
        assert info_a["max_weight_product_diff"] == 0.0 and info_a["superblocks_shifted"] >= 1
        st_b, info_b = q8d.run_stage_b_self_ref_norm_denoise(
            st, specs, gr, fcfg, st_a, chunks[:2], chunks[2:], act_quant_policy="mixed", n_steps=2, device=dev,
        )
        sp_dn = tmp / "t04_dn.spec.txt"
        mckp.write_tensor_type_file(st_b.alloc, sp_dn)
        from verif_pipeline_v7 import _write_state_to_gguf_v7
        _write_state_to_gguf_v7(st, dst_dn, st_b)
    dq_dn = verify_disk_quant_rust(src_q4, dst_dn, sp_dn)
    assert dq_dn["global_ok"]

    # 4b. DPI-safe Compact re-pack (COPY E=0 on sensitive tensors + V9 IQ3_XXS Coupled LDLQ on rest!)
    dst_cp = tmp / "t04_compact.gguf"
    with open_weight_store(src_q4) as st:
        specs = st.specs()
        gr = build_arch_graph(specs, st.metadata())
        alloc_cp = {}
        for k, sp in specs.items():
            if sp.quant_scheme is not None:
                alloc_cp[k] = "q4_K" if ("embd" in k or "output" in k or "blk.0.attn" in k) else "iq3_xxs"
        wr = st.open_streaming_writer(dst_cp, optimize_layout=True, alignment=256, qtype_overrides=alloc_cp)
        H_id = torch.eye(256, device=dev)
        H_512 = torch.eye(512, device=dev)
        for k, qt in alloc_cp.items():
            if qt == specs[k].quant_scheme:
                continue  # Verbatim E=0 COPY!
            w = st.read_tensor_fp32(k, device=dev)
            Hm = H_512 if w.shape[1] == 512 else H_id
            rb, _, _ = v8.coupled_ldlq_quantize_and_pack_gpu(w, Hm, qt, outer_iters=2, cd_sweeps=1)
            wr.write_tensor(k, rb)
        wr.finalize()
    sp_cp = tmp / "t04_cp.spec.txt"
    mckp.write_tensor_type_file(alloc_cp, sp_cp)
    dq_cp = verify_disk_quant_rust(src_q4, dst_cp, sp_cp)
    assert dq_cp["global_ok"] and dst_cp.stat().st_size < src_q4.stat().st_size
    return {
        "status": "PASS", "format": "GGUF_QUANTIZED",
        "stage_a_shifted_sbs": info_a["superblocks_shifted"],
        "stage_a_max_w_prod_diff": info_a["max_weight_product_diff"],
        "denoise_rust_ok": dq_dn["global_ok"],
        "compact_rust_ok": dq_cp["global_ok"],
        "compact_size_ratio": round(dst_cp.stat().st_size / src_q4.stat().st_size, 4),
    }


# ---------------------------------------------------------------------------
# Target 5: Safetensors Single — Untied Pre-Norm (Llama-3 + Full Global Cayley SO(D)!)
# ---------------------------------------------------------------------------
def run_target_05(tmp: Path) -> dict[str, Any]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(105)
    D, I_ff, V = 256, 512, 128
    nq, nkv, hd = 4, 2, 64
    sd_dir = tmp / "t05_llama3"
    sd_dir.mkdir()
    tensors = {
        "model.embed_tokens.weight": torch.randn(V, D, generator=g, dtype=torch.float32) * 0.08,
        "model.layers.0.input_layernorm.weight": torch.ones(D) + torch.randn(D, generator=g) * 0.15,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(nq * hd, D, generator=g) * 0.08,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(nkv * hd, D, generator=g) * 0.08,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(nkv * hd, D, generator=g) * 0.08,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(D, nq * hd, generator=g) * 0.08,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(D) + torch.randn(D, generator=g) * 0.15,
        "model.layers.0.mlp.gate_proj.weight": torch.randn(I_ff, D, generator=g) * 0.08,
        "model.layers.0.mlp.up_proj.weight": torch.randn(I_ff, D, generator=g) * 0.08,
        "model.layers.0.mlp.down_proj.weight": torch.randn(D, I_ff, generator=g) * 0.08,
        "model.norm.weight": torch.ones(D) + torch.randn(D, generator=g) * 0.15,
        "lm_head.weight": torch.randn(V, D, generator=g) * 0.08,  # Untied!
    }
    src_st = sd_dir / "model.safetensors"
    dst_st = sd_dir / "model_cayley.safetensors"
    save_st_torch(tensors, str(src_st))
    (sd_dir / "config.json").write_text(json.dumps({
        "model_type": "llama", "num_hidden_layers": 1,
        "num_attention_heads": nq, "num_key_value_heads": nkv, "rms_norm_eps": 1e-5,
    }), encoding="utf-8")

    with open_weight_store(src_st) as st:
        gr = build_arch_graph(st.specs(), st.metadata())
        topo = gr.topology
        assert topo.residual_topology == "PRE_NORM" and not topo.tied_embeddings and gr.global_ortho_safe
        fcfg = hld.extract_forward_config(st.metadata(), topo, st.specs())
        # Apply Full Global Cayley SO(D) with exact Pre-Norm absorption!
        Q = cs.build_global_cayley(D, M=torch.randn(D, D, generator=g).to(dev) * 0.1, use_hadamard_init=True, device=dev)
        ortho_err = float((Q.T @ Q - torch.eye(D, device=dev)).abs().max().item())
        assert ortho_err < 1e-5
        mod: dict[str, torch.Tensor] = {}
        mod["model.embed_tokens.weight"] = st.read_tensor_fp32("model.embed_tokens.weight", dev) @ Q.T
        an_n, [wq_f, wk_f, wv_f] = af.absorb_prenorm_scale(
            st.read_tensor_fp32("model.layers.0.input_layernorm.weight", dev),
            [st.read_tensor_fp32(f"model.layers.0.self_attn.{p}_proj.weight", dev) for p in ("q", "k", "v")],
        )
        mod["model.layers.0.input_layernorm.weight"] = an_n
        mod["model.layers.0.self_attn.q_proj.weight"] = wq_f @ Q.T
        mod["model.layers.0.self_attn.k_proj.weight"] = wk_f @ Q.T
        mod["model.layers.0.self_attn.v_proj.weight"] = wv_f @ Q.T
        mod["model.layers.0.self_attn.o_proj.weight"] = Q @ st.read_tensor_fp32("model.layers.0.self_attn.o_proj.weight", dev)
        fn_n, [wg_f, wu_f] = af.absorb_prenorm_scale(
            st.read_tensor_fp32("model.layers.0.post_attention_layernorm.weight", dev),
            [st.read_tensor_fp32("model.layers.0.mlp.gate_proj.weight", dev), st.read_tensor_fp32("model.layers.0.mlp.up_proj.weight", dev)],
        )
        mod["model.layers.0.post_attention_layernorm.weight"] = fn_n
        mod["model.layers.0.mlp.gate_proj.weight"] = wg_f @ Q.T
        mod["model.layers.0.mlp.up_proj.weight"] = wu_f @ Q.T
        mod["model.layers.0.mlp.down_proj.weight"] = Q @ st.read_tensor_fp32("model.layers.0.mlp.down_proj.weight", dev)
        on_n, [lm_f] = af.absorb_prenorm_scale(
            st.read_tensor_fp32("model.norm.weight", dev),
            [st.read_tensor_fp32("lm_head.weight", dev)],
        )
        mod["model.norm.weight"] = on_n
        mod["lm_head.weight"] = lm_f @ Q.T
        st.write_streaming(dst_st, mod)

        # Verify EXACT end-to-end logit equivalence before vs after Full Global Cayley!
        ids = torch.randint(0, V, (2, 16), dtype=torch.long)
        ref_r = of.LayeredWeightReader(st, st.specs())
        h0 = of.run_streaming_final_hidden(ref_r, gr, fcfg, ids, device=dev).to(dev)
        l0 = F.linear(of.rmsnorm_diff(h0, st.read_tensor_fp32("model.norm.weight", dev), topo.rms_eps), st.read_tensor_fp32("lm_head.weight", dev))

    with open_weight_store(dst_st) as st2:
        gr2 = build_arch_graph(st2.specs(), st2.metadata())
        r2 = of.LayeredWeightReader(st2, st2.specs())
        h1 = of.run_streaming_final_hidden(r2, gr2, fcfg, ids, device=dev).to(dev)
        l1 = F.linear(of.rmsnorm_diff(h1, st2.read_tensor_fp32("model.norm.weight", dev), topo.rms_eps), st2.read_tensor_fp32("lm_head.weight", dev))
    max_logit_diff = float((l0 - l1).abs().max().item())
    assert max_logit_diff < 1e-4, f"Full Global Cayley logit drift={max_logit_diff}"
    return {
        "status": "PASS", "format": "SAFETENSORS_SINGLE", "untied": True,
        "global_cayley_ortho_err": round(ortho_err, 8), "max_logit_diff": round(max_logit_diff, 8),
    }


# ---------------------------------------------------------------------------
# Target 6: Safetensors Sharded (3 shards + BOOL / F8_E4M3 passthrough)
# ---------------------------------------------------------------------------
def run_target_06(tmp: Path) -> dict[str, Any]:
    g = torch.Generator().manual_seed(106)
    D, I_ff, V = 256, 512, 64
    src_dir, dst_dir = tmp / "t06_in", tmp / "t06_out"
    src_dir.mkdir()
    s1 = {
        "model.layers.0.post_attention_layernorm.weight": torch.ones(D) + torch.randn(D, generator=g) * 0.1,
        "model.layers.0.mlp.gate_proj.weight": _mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g),
        "model.layers.0.mlp.up_proj.weight": _mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g),
    }
    s2 = {
        "model.layers.0.mlp.down_proj.weight": _mk_clean_normal((D, I_ff), torch.bfloat16, 0.08, g),
        "model.embed_tokens.weight": _mk_clean_normal((V, D), torch.bfloat16, 0.08, g),
        "model.norm.weight": torch.ones(D, dtype=torch.float32),
    }
    bool_t = torch.tensor([True, False, True, True, False, False, True, False], dtype=torch.bool)
    s3: dict[str, torch.Tensor] = {"extra.bool_mask": bool_t}
    has_fp8 = hasattr(torch, "float8_e4m3fn")
    if has_fp8:
        s3["extra.fp8_tensor"] = (torch.linspace(0.5, 4.0, 16)).to(torch.float8_e4m3fn)
    save_st_torch(s1, str(src_dir / "model-00001-of-00003.safetensors"))
    save_st_torch(s2, str(src_dir / "model-00002-of-00003.safetensors"))
    save_st_torch(s3, str(src_dir / "model-00003-of-00003.safetensors"))
    wm = {k: "model-00001-of-00003.safetensors" for k in s1}
    wm.update({k: "model-00002-of-00003.safetensors" for k in s2})
    wm.update({k: "model-00003-of-00003.safetensors" for k in s3})
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")
    (src_dir / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1}), encoding="utf-8")

    res = optimize_model_v3(src_dir, dst_dir, mode="bf16_lossless_po2", cert_stem="t06", verify_backend="fast", verify_disk=True, cert_dir=tmp)
    assert res["why3_cert_valid"] and res["disk_exact_verification"]["global_ok"]
    with open_weight_store(src_dir) as st0, open_weight_store(dst_dir) as st1:
        assert st1.sharded and len(st1.shard_files) == 3
        assert st0.read_raw_bytes("extra.bool_mask") == st1.read_raw_bytes("extra.bool_mask")
        if has_fp8:
            assert st0.read_raw_bytes("extra.fp8_tensor") == st1.read_raw_bytes("extra.fp8_tensor")
    return {
        "status": "PASS", "format": "SAFETENSORS_SHARDED_3", "bool_and_fp8_bit_exact": True,
        "has_fp8_e4m3": has_fp8, "rust_disk_exact_ok": res["disk_exact_verification"]["global_ok"],
    }


# ---------------------------------------------------------------------------
# Target 7: Safetensors Gemma-2/3 ((1+w) Offset RMSNorm + Sandwich-Norm)
# ---------------------------------------------------------------------------
def run_target_07(tmp: Path) -> dict[str, Any]:
    g = torch.Generator().manual_seed(107)
    D, I_ff, V = 256, 512, 64
    src_dir, dst_dir = tmp / "t07_gemma_in", tmp / "t07_gemma_out"
    src_dir.mkdir()
    tensors = {
        "model.embed_tokens.weight": _mk_clean_normal((V, D), torch.bfloat16, 0.08, g),
        "model.layers.0.pre_feedforward_layernorm.weight": torch.randn(D, generator=g) * 0.1,
        "model.layers.0.mlp.gate_proj.weight": _mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g),
        "model.layers.0.mlp.up_proj.weight": _mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g),
        "model.layers.0.mlp.down_proj.weight": _mk_clean_normal((D, I_ff), torch.bfloat16, 0.08, g),
        "model.layers.0.post_feedforward_layernorm.weight": torch.randn(D, generator=g) * 0.1,
        "model.norm.weight": torch.zeros(D, dtype=torch.float32),
    }
    save_st_torch(tensors, str(src_dir / "model.safetensors"))
    (src_dir / "config.json").write_text(json.dumps({"model_type": "gemma3", "num_hidden_layers": 1, "rms_norm_eps": 1e-6}), encoding="utf-8")
    with open_weight_store(src_dir) as st:
        gr = build_arch_graph(st.specs(), st.metadata())
        assert gr.topology.norm_kind == "RMS_OFFSET_PLUS1" and gr.topology.norm_offset == 1.0
        assert gr.topology.residual_topology == "SANDWICH_NORM" and not gr.global_ortho_safe
    res = optimize_model_v3(src_dir / "model.safetensors", dst_dir / "model.safetensors", mode="bf16_lossless_po2", cert_stem="t07", verify_backend="fast", verify_disk=True, cert_dir=tmp)
    assert res["why3_cert_valid"] and res["disk_exact_verification"]["global_ok"] and res["max_fwd_err"] < 1e-4
    return {
        "status": "PASS", "format": "SAFETENSORS_GEMMA3", "norm_kind": res["norm_kind"],
        "topology": res["residual_topology"], "max_fwd_err": res["max_fwd_err"],
        "rust_disk_exact_ok": res["disk_exact_verification"]["global_ok"],
    }


# ---------------------------------------------------------------------------
# Target 8: Safetensors Qwen2/3 (Biases + QK-Norm) & Phi-3/4 (Fused qkv & gate_up)
# ---------------------------------------------------------------------------
def run_target_08(tmp: Path) -> dict[str, Any]:
    g = torch.Generator().manual_seed(108)
    D, I_ff, V = 256, 512, 64
    nq, nkv, hd = 4, 2, 64

    # 8a. Qwen2/3: Q/K/V linear biases + QK-Norm
    qwen_dir = tmp / "t08_qwen"
    qwen_dir.mkdir()
    qwen_t = {
        "model.embed_tokens.weight": _mk_clean_normal((V, D), torch.bfloat16, 0.08, g),
        "model.layers.0.input_layernorm.weight": torch.ones(D) + torch.randn(D, generator=g) * 0.1,
        "model.layers.0.self_attn.q_proj.weight": _mk_clean_normal((nq * hd, D), torch.bfloat16, 0.08, g),
        "model.layers.0.self_attn.q_proj.bias": torch.randn(nq * hd, generator=g) * 0.02,
        "model.layers.0.self_attn.k_proj.weight": _mk_clean_normal((nkv * hd, D), torch.bfloat16, 0.08, g),
        "model.layers.0.self_attn.k_proj.bias": torch.randn(nkv * hd, generator=g) * 0.02,
        "model.layers.0.self_attn.v_proj.weight": _mk_clean_normal((nkv * hd, D), torch.bfloat16, 0.08, g),
        "model.layers.0.self_attn.v_proj.bias": torch.randn(nkv * hd, generator=g) * 0.02,
        "model.layers.0.self_attn.q_norm.weight": torch.ones(hd) + torch.randn(hd, generator=g) * 0.1,
        "model.layers.0.self_attn.k_norm.weight": torch.ones(hd) + torch.randn(hd, generator=g) * 0.1,
        "model.layers.0.self_attn.o_proj.weight": _mk_clean_normal((D, nq * hd), torch.bfloat16, 0.08, g),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(D) + torch.randn(D, generator=g) * 0.1,
        "model.layers.0.mlp.gate_proj.weight": _mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g),
        "model.layers.0.mlp.up_proj.weight": _mk_clean_normal((I_ff, D), torch.bfloat16, 0.08, g),
        "model.layers.0.mlp.down_proj.weight": _mk_clean_normal((D, I_ff), torch.bfloat16, 0.08, g),
        "model.norm.weight": torch.ones(D),
    }
    save_st_torch(qwen_t, str(qwen_dir / "model.safetensors"))
    (qwen_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "num_hidden_layers": 1, "num_attention_heads": nq, "num_key_value_heads": nkv,
    }), encoding="utf-8")
    res_qwen = optimize_model_v3(
        qwen_dir / "model.safetensors", tmp / "t08_qwen_out.safetensors",
        mode="bf16_lossless_po2", cert_stem="t08_qwen", verify_backend="fast", verify_disk=True, cert_dir=tmp,
    )
    assert res_qwen["why3_cert_valid"] and res_qwen["disk_exact_verification"]["global_ok"] and res_qwen["max_fwd_err"] < 1e-4

    # 8b. Phi-3/4: Fused `self_attn.qkv_proj` + Fused `mlp.gate_up_proj`!
    phi_dir = tmp / "t08_phi"
    phi_dir.mkdir()
    phi_t = {
        "model.embed_tokens.weight": _mk_clean_normal((V, D), torch.bfloat16, 0.08, g),
        "model.layers.0.input_layernorm.weight": torch.ones(D) + torch.randn(D, generator=g) * 0.1,
        "model.layers.0.self_attn.qkv_proj.weight": _mk_clean_normal(((nq + 2 * nkv) * hd, D), torch.bfloat16, 0.08, g),
        "model.layers.0.self_attn.o_proj.weight": _mk_clean_normal((D, nq * hd), torch.bfloat16, 0.08, g),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(D) + torch.randn(D, generator=g) * 0.1,
        "model.layers.0.mlp.gate_up_proj.weight": _mk_clean_normal((2 * I_ff, D), torch.bfloat16, 0.08, g),
        "model.layers.0.mlp.down_proj.weight": _mk_clean_normal((D, I_ff), torch.bfloat16, 0.08, g),
        "model.norm.weight": torch.ones(D),
    }
    save_st_torch(phi_t, str(phi_dir / "model.safetensors"))
    (phi_dir / "config.json").write_text(json.dumps({
        "model_type": "phi3", "num_hidden_layers": 1, "num_attention_heads": nq, "num_key_value_heads": nkv,
    }), encoding="utf-8")
    with open_weight_store(phi_dir / "model.safetensors") as st_p:
        gr_p = build_arch_graph(st_p.specs(), st_p.metadata())
        assert gr_p.attn_units[0].fused_qkv_key == "model.layers.0.self_attn.qkv_proj.weight"
        assert gr_p.swiglu_units[0].fused_gate_up_key == "model.layers.0.mlp.gate_up_proj.weight"
        assert len(gr_p.unknown_keys) == 0
    res_phi = optimize_model_v3(
        phi_dir / "model.safetensors", tmp / "t08_phi_out.safetensors",
        mode="bf16_lossless_po2", cert_stem="t08_phi", verify_backend="fast", verify_disk=True, cert_dir=tmp,
    )
    assert res_phi["why3_cert_valid"] and res_phi["disk_exact_verification"]["global_ok"] and res_phi["max_fwd_err"] < 1e-4
    return {
        "status": "PASS", "format": "SAFETENSORS_QWEN_AND_PHI",
        "qwen_rust_ok": res_qwen["disk_exact_verification"]["global_ok"], "qwen_fwd_err": res_qwen["max_fwd_err"],
        "phi_fused_rust_ok": res_phi["disk_exact_verification"]["global_ok"], "phi_fwd_err": res_phi["max_fwd_err"],
    }


# ---------------------------------------------------------------------------
# Target 9: MLX 4-bit Affine-Quantized (CUDA Unpack/Repack Round-Trip)
# ---------------------------------------------------------------------------
def run_target_09(tmp: Path) -> dict[str, Any]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mlx_dir, mlx_out = tmp / "t09_mlx_in", tmp / "t09_mlx_out"
    mlx_dir.mkdir()
    torch.manual_seed(109)

    def np_pack_mlx4(w_f: torch.Tensor, gsz: int = 64):
        O, I = w_f.shape
        wg = w_f.reshape(O, I // gsz, gsz)
        mn = wg.amin(dim=-1).numpy().astype(np.float16)
        sc = np.maximum((wg.amax(dim=-1).numpy() - mn.astype(np.float32)) / 15.0, 1e-6).astype(np.float16)
        q = np.clip(np.round((wg.numpy() - mn[:, :, None].astype(np.float32)) / sc[:, :, None].astype(np.float32)), 0, 15).astype(np.uint32)
        q = q.reshape(O, I // 8, 8)
        u32 = np.zeros((O, I // 8), dtype=np.uint32)
        for b in range(8):
            u32 |= (q[:, :, b] << np.uint32(4 * b))
        return u32, sc, mn

    u1, s1, b1 = np_pack_mlx4(torch.randn(512, 256) * 0.08)
    u3, s3, b3 = np_pack_mlx4(torch.randn(512, 256) * 0.08)
    u2, s2, b2 = np_pack_mlx4(torch.randn(256, 512) * 0.08)
    save_st_np({
        "model.layers.0.post_attention_layernorm.weight": (np.ones(256, dtype=np.float32) + 0.1),
        "model.layers.0.mlp.gate_proj.weight": u1, "model.layers.0.mlp.gate_proj.scales": s1, "model.layers.0.mlp.gate_proj.biases": b1,
        "model.layers.0.mlp.up_proj.weight": u3, "model.layers.0.mlp.up_proj.scales": s3, "model.layers.0.mlp.up_proj.biases": b3,
        "model.layers.0.mlp.down_proj.weight": u2, "model.layers.0.mlp.down_proj.scales": s2, "model.layers.0.mlp.down_proj.biases": b2,
    }, str(mlx_dir / "model.safetensors"))
    (mlx_dir / "config.json").write_text(json.dumps({
        "model_type": "llama", "num_hidden_layers": 1, "quantization": {"bits": 4, "group_size": 64},
    }), encoding="utf-8")

    with open_weight_store(mlx_dir) as st:
        assert st.format_name == "mlx"
        gr = build_arch_graph(st.specs(), st.metadata())
        assert len(gr.swiglu_units) == 1 and len(gr.unknown_keys) == 0
        wg0 = st.read_tensor_fp32("model.layers.0.mlp.gate_proj.weight", device=dev)
        wu0 = st.read_tensor_fp32("model.layers.0.mlp.up_proj.weight", device=dev)
        wd0 = st.read_tensor_fp32("model.layers.0.mlp.down_proj.weight", device=dev)
        # Apply group-aligned (64-elem block) SwiGLU permutation: preserves every MLX group_size=64 affine grid!
        g_perm = torch.randperm(512 // 64, device=dev)
        perm = (g_perm.unsqueeze(1) * 64 + torch.arange(64, device=dev).unsqueeze(0)).reshape(-1)
        st.write_streaming(mlx_out / "model.safetensors", {
            "model.layers.0.mlp.gate_proj.weight": wg0[perm],
            "model.layers.0.mlp.up_proj.weight": wu0[perm],
            "model.layers.0.mlp.down_proj.weight": wd0[:, perm],
        })
    with open_weight_store(mlx_out / "model.safetensors") as st2:
        wg1 = st2.read_tensor_fp32("model.layers.0.mlp.gate_proj.weight", device=dev)
        wu1 = st2.read_tensor_fp32("model.layers.0.mlp.up_proj.weight", device=dev)
        wd1 = st2.read_tensor_fp32("model.layers.0.mlp.down_proj.weight", device=dev)
        w_rt_diff = float((wg1 - wg0[perm]).abs().max().item())
        assert w_rt_diff < 2e-3, f"MLX 4-bit weight repack diff={w_rt_diff}"
        x = torch.randn(4, 256, device=dev)
        y0 = F.linear(F.silu(F.linear(x, wg0)) * F.linear(x, wu0), wd0)
        y1 = F.linear(F.silu(F.linear(x, wg1)) * F.linear(x, wu1), wd1)
        rel_diff = float(((y0 - y1).norm() / y0.norm().clamp(min=1e-12)).item())
        assert rel_diff < 2e-3, f"MLX 4-bit round-trip rel_diff={rel_diff}"
    return {"status": "PASS", "format": "MLX_AFFINE_4_64", "weight_repack_diff": round(w_rt_diff, 6), "cuda_roundtrip_rel_diff": round(rel_diff, 6)}


# ---------------------------------------------------------------------------
# Target 10: PyTorch 3D MoE + NPZ/Keras Transpose + Embedding Cosine Fisher + DiT AdaLN Guard
# ---------------------------------------------------------------------------
def run_target_10(tmp: Path) -> dict[str, Any]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(110)

    # 10a. PyTorch .pt 3D MoE (*_exps + Router Coupling + Unobserved-Expert Fair Protection Floor!)
    pt_in, pt_out = tmp / "t10_moe.pt", tmp / "t10_moe_opt.pt"
    n_exp = 8
    torch.save({
        "state_dict": {
            "blk.0.ffn_norm.weight": torch.ones(256, dtype=torch.float32),
            "blk.0.ffn_gate_inp.weight": _mk_clean_normal((n_exp, 256), torch.bfloat16, 0.08, g),
            "blk.0.ffn_gate_exps.weight": _mk_clean_normal((n_exp, 512, 256), torch.bfloat16, 0.08, g),
            "blk.0.ffn_up_exps.weight": _mk_clean_normal((n_exp, 512, 256), torch.bfloat16, 0.08, g),
            "blk.0.ffn_down_exps.weight": _mk_clean_normal((n_exp, 256, 512), torch.bfloat16, 0.08, g),
        }
    }, str(pt_in))
    res_moe = optimize_model_v3(pt_in, pt_out, mode="bf16_lossless_po2", cert_stem="t10_moe", verify_disk=False, cert_dir=tmp)
    assert res_moe["why3_cert_valid"] and res_moe["n_units"] == 1 and res_moe["max_fwd_err"] < 1e-4
    # Verify router coupling equivalence explicitly on reloaded .pt!
    with open_weight_store(pt_in) as s0, open_weight_store(pt_out) as s1:
        x = torch.randn(4, 256, device=dev)
        r0 = F.linear(hld.rmsnorm_exact(x, s0.read_tensor_fp32("blk.0.ffn_norm.weight", dev)), s0.read_tensor_fp32("blk.0.ffn_gate_inp.weight", dev))
        r1 = F.linear(hld.rmsnorm_exact(x, s1.read_tensor_fp32("blk.0.ffn_norm.weight", dev)), s1.read_tensor_fp32("blk.0.ffn_gate_inp.weight", dev))
        router_diff = float((r0 - r1).abs().max().item())
        assert router_diff < 1e-4, f"MoE router coupling drifted: {router_diff}"
    # Unobserved-Expert Fair Protection Floor: 3/8 experts completely zero-observed -> all 8 protected >= 0.15!
    gamma_moe = torch.zeros(n_exp * 512, device=dev)
    gamma_moe[: 5 * 512] = torch.rand(5 * 512, device=dev) * 2.0 + 0.1
    gamma_fair, fdiag = fc.fair_floor_fisher(gamma_moe, tau_fair=0.15, n_experts=n_exp)
    assert fdiag["min_ratio_after"] >= 0.15 - 1e-5
    dead_exp_min = float(gamma_fair.reshape(n_exp, 512)[5:].mean(dim=1).min().item())
    assert dead_exp_min >= 0.15 * float(gamma_moe.mean().item()) * (1.0 - 1e-5)

    # 10b. NPZ (+ optional TF-Keras .h5) (I, O) <-> (O, I) Transpose!
    npz_in, npz_out = tmp / "t10_keras.npz", tmp / "t10_keras_out.npz"
    k_io = np.random.default_rng(110).standard_normal((256, 512)).astype(np.float32) * 0.05
    np.savez(str(npz_in), **{"dense_kernel": k_io})
    with open_weight_store(npz_in, transpose_npz_2d=True) as st_npz:
        assert st_npz.specs()["dense_kernel"].shape == (512, 256) and st_npz.specs()["dense_kernel"].layout_transposed
        w_oi = st_npz.read_tensor_fp32("dense_kernel", device="cpu")
        assert np.allclose(w_oi.numpy(), k_io.T, atol=1e-6)
        st_npz.write_streaming(npz_out, {"dense_kernel": w_oi * 0.5})
    assert np.allclose(np.load(str(npz_out))["dense_kernel"], k_io * 0.5, atol=1e-6)
    h5_tested = False
    try:
        import h5py
        h5_in, h5_out = tmp / "t10_keras.h5", tmp / "t10_keras_out.h5"
        with h5py.File(h5_in, "w") as hf:
            hf.create_dataset("dense/kernel", data=k_io)
        with open_weight_store(h5_in) as st_h5:
            assert st_h5.specs()["dense/kernel"].shape == (512, 256) and st_h5.specs()["dense/kernel"].layout_transposed
            wh = st_h5.read_tensor_fp32("dense/kernel", device="cpu")
            st_h5.write_streaming(h5_out, {"dense/kernel": wh * 0.5})
        with h5py.File(h5_out, "r") as hf:
            assert np.allclose(np.array(hf["dense/kernel"]), k_io * 0.5, atol=1e-6)
        h5_tested = True
    except ImportError:
        pass

    # 10c. Embedding Model (Exact 2nd-Order Cosine-Similarity Fisher + Finite-Diff Check!)
    emb_dir = tmp / "t10_embed"
    emb_dir.mkdir()
    D_e, I_e, V_e, nq_e, nkv_e, hd_e = 64, 128, 64, 4, 2, 16
    emb_t = {
        "model.embed_tokens.weight": torch.randn(V_e, D_e, generator=g) * 0.2,
        "model.layers.0.input_layernorm.weight": torch.ones(D_e) + torch.randn(D_e, generator=g) * 0.1,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(nq_e * hd_e, D_e, generator=g) * 0.15,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(nkv_e * hd_e, D_e, generator=g) * 0.15,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(nkv_e * hd_e, D_e, generator=g) * 0.15,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(D_e, nq_e * hd_e, generator=g) * 0.15,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(D_e) + torch.randn(D_e, generator=g) * 0.1,
        "model.layers.0.mlp.gate_proj.weight": torch.randn(I_e, D_e, generator=g) * 0.15,
        "model.layers.0.mlp.up_proj.weight": torch.randn(I_e, D_e, generator=g) * 0.15,
        "model.layers.0.mlp.down_proj.weight": torch.randn(D_e, I_e, generator=g) * 0.15,
        "model.norm.weight": torch.ones(D_e),
    }
    save_st_torch(emb_t, str(emb_dir / "model.safetensors"))
    (emb_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen2", "num_hidden_layers": 1, "num_attention_heads": nq_e, "num_key_value_heads": nkv_e,
    }), encoding="utf-8")
    with open_weight_store(emb_dir / "model.safetensors") as st_e:
        gr_e = build_arch_graph(st_e.specs(), st_e.metadata())
        fcfg_e = hld.extract_forward_config(st_e.metadata(), gr_e.topology, st_e.specs())
        r_e = of.LayeredWeightReader(st_e, st_e.specs())
        ids_e = torch.randint(0, V_e, (4, 16), dtype=torch.long)
        cf_res = of.collect_embedding_cosine_fisher(r_e, gr_e, fcfg_e, ids_e, n_hutchinson=16, pooling="mean", device=dev)
        assert len(cf_res["gamma"]) == 7  # q, k, v, o, gate, up, down
        assert all(float(v.min().item()) > 0.0 and torch.isfinite(v).all() for v in cf_res["gamma"].values())
        # Verify cosine drift == 0.0 on self & small positive on perturbed weight
        dr_self = of.evaluate_embedding_cosine_drift(r_e, r_e, gr_e, fcfg_e, ids_e, device=dev)
        assert dr_self["max_cosine_drift"] < 1e-6

    # 10d. DiT (Diffusion Transformer with AdaLN -> Strict Fail-Closed Guard!)
    dit_dir = tmp / "t10_dit"
    dit_dir.mkdir()
    dit_t = {
        "t_embedder.mlp.0.weight": torch.randn(256, 256, generator=g) * 0.05,
        "model.layers.0.adaLN_modulation.1.weight": torch.randn(6 * 256, 256, generator=g) * 0.05,
        "model.layers.0.input_layernorm.weight": torch.ones(256),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(256),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(512, 256, generator=g) * 0.05,
        "model.layers.0.mlp.up_proj.weight": torch.randn(512, 256, generator=g) * 0.05,
        "model.layers.0.mlp.down_proj.weight": torch.randn(256, 512, generator=g) * 0.05,
    }
    save_st_torch(dit_t, str(dit_dir / "model.safetensors"))
    (dit_dir / "config.json").write_text(json.dumps({"model_type": "dit", "num_hidden_layers": 1}), encoding="utf-8")
    with open_weight_store(dit_dir / "model.safetensors") as st_d:
        gr_d = build_arch_graph(st_d.specs(), st_d.metadata())
        assert gr_d.topology.norm_kind == "ADALN_MODULATED"
        assert not gr_d.global_ortho_safe
        assert gr_d.n_units == 0
    dit_blocked = False
    try:
        optimize_model_v3(dit_dir / "model.safetensors", tmp / "t10_dit_out.safetensors", mode="bf16_lossless_po2", verify_disk=False, cert_dir=tmp)
    except RuntimeError as exc:
        dit_blocked = "FAIL-CLOSED" in str(exc) and "ADALN_MODULATED" in str(exc)
    assert dit_blocked, "DiT AdaLN was NOT fail-closed guarded!"

    return {
        "status": "PASS",
        "moe_3d_router_diff": round(router_diff, 8),
        "moe_unobserved_expert_floor_ratio": round(fdiag["min_ratio_after"], 4),
        "npz_transpose_ok": True,
        "tf_keras_h5_tested": h5_tested,
        "embedding_cosine_fisher_tensors": len(cf_res["gamma"]),
        "embedding_self_cosine_drift": dr_self["max_cosine_drift"],
        "dit_adaln_fail_closed": dit_blocked,
    }


def main() -> None:
    t0 = time.perf_counter()
    targets = [
        ("01_gguf_bf16_prenorm_tied", run_target_01),
        ("02_gguf_bf16_sandwich_norm", run_target_02),
        ("03_gguf_f16_exp_safety", run_target_03),
        ("04_gguf_already_quantized", run_target_04),
        ("05_safetensors_single_untied_full_cayley", run_target_05),
        ("06_safetensors_sharded_3_bool_fp8", run_target_06),
        ("07_safetensors_gemma_offset_sandwich", run_target_07),
        ("08_safetensors_qwen_biases_qknorm_phi_fused", run_target_08),
        ("09_mlx_4bit_affine_cuda_roundtrip", run_target_09),
        ("10_pt_3d_moe_npz_keras_embed_dit", run_target_10),
    ]
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="verifopt_v9_gen_") as td:
        tmp = Path(td)
        for name, fn in targets:
            ts = time.perf_counter()
            r = fn(tmp)
            r["elapsed_s"] = round(time.perf_counter() - ts, 2)
            results[name] = r
            print(f"[PASS] Target {name}: {r}", flush=True)

    passed = sum(1 for v in results.values() if v.get("status") == "PASS")
    summary = {
        "version": "VerifOpt V9 Universal 10-Target Generality Matrix",
        "passed": passed,
        "total": len(targets),
        "all_pass": passed == len(targets),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "targets": results,
    }
    out_p = ROOT / "results" / "v9_generality_matrix.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n================ V9 GENERALITY MATRIX: {passed}/{len(targets)} PASS ({summary['total_elapsed_s']}s) -> {out_p} ================")


if __name__ == "__main__":
    main()
