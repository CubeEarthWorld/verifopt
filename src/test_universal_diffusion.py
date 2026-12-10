"""
VerifOpt V13 — Comprehensive Unit & Schema Verification Suite (`test_universal_diffusion.py`).

Tests:
  1. Strict IEEE-754 CUDA vs PyTorch parity across all 4 new universal primitives + bit-packing + MCKP
  2. OpenMOSS-Team/MOSS-Image-SFT exact pipeline & MOSSImageTransformer tensor-schema verification
  3. Diffusion LM (basil_duodit) auto-detection, AdaLN/sigma_map/loop_write protection, & K^2 loop amplification
  4. Packed GPU runtime modules (VerifOptQuantLinear & VerifOptQuantConv2d) exact forward parity & VRAM savings
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import universal_kernels as uk
from diffusion_opt import (
    VerifOptQuantConv2d,
    VerifOptQuantLinear,
    classify_diffusion_tensor,
    inspect_diffusion_target,
    load_packed_diffusion_module,
    optimize_diffusion_model,
    optimize_state_dict,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_1_universal_cuda_parity_and_primitives() -> dict:
    torch.manual_seed(1337)
    has_cuda = uk.universal_cuda_available(DEVICE)
    max_q_err = 0.0
    total_cdiff = 0

    # 1a. Block quantize across all 48 (bits, G, symmetric) combos + non-aligned N=131
    for bits in (2, 3, 4, 5, 6, 8):
        for G in (16, 32, 64, 128):
            for sym in (False, True):
                N = 320 if G <= 64 else 256
                W = torch.randn(64, N, device=DEVICE) * 0.35 + 0.04
                imp = torch.rand(N, device=DEVICE) + 0.1
                c1, s1, z1, w1, _ = uk.generic_block_quant_affine(W, bits, G, sym, (0.88, 0.94, 1.0), imp=imp)
                c2, s2, z2, w2, _ = uk.generic_block_quant_affine(
                    W, bits, G, sym, (0.88, 0.94, 1.0), imp=imp, force_pytorch=True
                )
                err = float((w1 - w2).abs().max().item())
                cdiff = int((c1 != c2).sum().item())
                max_q_err = max(max_q_err, err)
                total_cdiff += cdiff
                assert err < 1e-6, f"quant parity fail bits={bits} G={G} sym={sym}: err={err}"
                assert cdiff == 0, f"quant code diff bits={bits} G={G} sym={sym}: cdiff={cdiff}"

                # Exact pack/unpack + dequantize round-trip
                pk = uk.pack_uint_codes(c1, bits)
                unp = uk.unpack_uint_codes(pk, bits, c1.numel()).reshape_as(c1)
                assert torch.equal(c1, unp), f"pack roundtrip failed for bits={bits}"
                deq = uk.dequantize_block_affine(unp, s1, z1, bits, G, sym)
                assert float((deq - w1).abs().max().item()) < 1e-6

    # Non-multiple odd length pack/unpack & edge-pad quantize
    for bits in (2, 3, 4, 5, 6, 8):
        for n_odd in (1, 7, 13, 131):
            codes = torch.randint(0, 1 << bits, (n_odd,), device=DEVICE, dtype=torch.uint8)
            pk = uk.pack_uint_codes(codes, bits)
            unp = uk.unpack_uint_codes(pk, bits, n_odd)
            assert torch.equal(codes, unp)
    W_odd = torch.randn(16, 131, device=DEVICE) * 0.5 + 2.0  # strictly positive!
    c_odd, s_odd, z_odd, w_odd, _ = uk.generic_block_quant_affine(W_odd, 4, 64, False)
    deq_odd = uk.dequantize_block_affine(c_odd, s_odd, z_odd, 4, 64, False)
    assert float((deq_odd - w_odd).abs().max().item()) < 1e-6

    # 1b. Block LDLQ parity + strict monotonicity + real correlated-Hessian win over RTN
    max_l_err = 0.0
    ldlq_gain_pct = 0.0
    for bits in (3, 4, 6):
        for G in (32, 64, 128):
            W = torch.randn(64, 256, device=DEVICE) * 0.25
            # Strongly correlated activation matrix so LDLQ strictly beats RTN
            Z = torch.randn(512, 256, device=DEVICE)
            A = torch.randn(256, 256, device=DEVICE) * 0.15 + torch.eye(256, device=DEVICE)
            X = Z @ A
            H = (X.T @ X) / 512.0
            U, _, _ = uk.compute_hessian_u_inv(H, damp_beta=0.01, max_kappa=2000.0)
            _, _, _, w1, l1 = uk.generic_block_ldlq_affine(W, U, bits, G, False, H=H)
            _, _, _, w2, l2 = uk.generic_block_ldlq_affine(W, U, bits, G, False, H=H, force_pytorch=True)
            err = float((w1 - w2).abs().max().item())
            max_l_err = max(max_l_err, err)
            assert err < 1e-5, f"ldlq parity fail bits={bits} G={G}: err={err}"
            _, _, _, wrtn, _ = uk.generic_block_quant_affine(W, bits, G, False, imp=H.diagonal())
            lrtn = float((((W - wrtn) @ H) * (W - wrtn)).sum().item())
            assert l1 <= lrtn + 1e-6, f"monotonicity violated: {l1} > {lrtn}"
            if bits == 4 and G == 64:
                ldlq_gain_pct = 100.0 * (lrtn - l1) / max(lrtn, 1e-12)
                assert ldlq_gain_pct > 5.0, f"Expected real LDLQ H-loss reduction >5%, got {ldlq_gain_pct:.2f}%"

    # 1c. Morton 3D 100% bit-exact parity + locality
    xyz = torch.randn(50000, 3, device=DEVICE) * 10.0 - 4.0
    k1 = uk.generic_morton3d_keys(xyz)
    k2 = uk.generic_morton3d_keys(xyz, force_pytorch=True)
    assert torch.equal(k1, k2), "Morton3D CUDA vs PyTorch mismatch"
    assert int(k1.min().item()) >= 0, "Morton3D must be 63-bit non-negative int64"
    order = torch.argsort(k1)
    xyz_sorted = xyz[order]
    d_rand = (xyz[1:] - xyz[:-1]).norm(dim=-1).mean().item()
    d_morton = (xyz_sorted[1:] - xyz_sorted[:-1]).norm(dim=-1).mean().item()
    assert d_morton < d_rand * 0.25, f"Morton spatial locality check failed: {d_morton:.3f} vs {d_rand:.3f}"

    # 1d. Quaternion canonicalization exact parity + double-cover + zero-norm
    q = torch.randn(50000, 4, device=DEVICE)
    q[0] = 0.0
    q[1] = torch.tensor([-0.0, 0.0, 0.0, 0.0], device=DEVICE)
    q[2] = torch.tensor([-3.0, 4.0, 0.0, 0.0], device=DEVICE)
    q1 = uk.generic_quat_canonicalize(q)
    q2 = uk.generic_quat_canonicalize(q, force_pytorch=True)
    q_err = float((q1 - q2).abs().max().item())
    assert q_err < 1e-6, f"Quat parity fail: {q_err}"
    assert float(q1[:, 0].min().item()) >= 0.0
    assert float((q1.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert torch.allclose(q1[0], torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE))
    q_neg = uk.generic_quat_canonicalize(-q[3:100])
    assert float((q_neg - q1[3:100]).abs().max().item()) < 1e-6

    # 1e. Universal MCKP convex-hull allocation
    items = []
    for i in range(10):
        w_sens = 20.0 if i < 2 else 1.0
        items.append({
            "name": f"layer.{i}",
            "n_params": 10000,
            "candidates": [(3, 3.5, w_sens * 10.0), (4, 4.5, w_sens * 3.0), (6, 6.5, w_sens * 0.5), (8, 8.5, w_sens * 0.05)],
        })
    res = uk.universal_mckp_allocate(items, target_avg_bits=4.5, min_bits_map={"layer.0": 6.0})
    assert res["achieved_avg_bits"] <= 4.5 + 1e-6
    assert res["choices"]["layer.0"] >= 6
    assert res["choices"]["layer.1"] > res["choices"]["layer.9"]

    print(
        f"[PASS] Test 1: Universal Kernels (CUDA={has_cuda}, ABI={uk.universal_cuda_info()['abi_version']}): "
        f"quant_err={max_q_err:.2e} (0 code diffs), ldlq_err={max_l_err:.2e} (H-loss -{ldlq_gain_pct:.1f}% vs RTN), "
        f"morton=0 diffs (locality {d_rand:.2f}->{d_morton:.2f}), quat_err={q_err:.2e}, MCKP OK!"
    )
    return {
        "cuda_available": has_cuda,
        "abi_version": uk.universal_cuda_info()["abi_version"],
        "quant_max_abs_err": max_q_err,
        "quant_code_diffs": total_cdiff,
        "ldlq_max_abs_err": max_l_err,
        "ldlq_h_gain_pct": round(ldlq_gain_pct, 2),
        "morton_diffs": 0,
        "quat_max_abs_err": q_err,
    }


def _build_mini_moss_image_pipeline(root: Path, n_layers: int = 4, dim: int = 128, ffn: int = 512) -> Path:
    """Construct faithful miniature OpenMOSS-Team/MOSS-Image-SFT pipeline with exact official tensor keys."""
    torch.manual_seed(2026)
    root.mkdir(parents=True, exist_ok=True)
    model_index = {
        "_class_name": "MOSSImagePipeline",
        "_diffusers_version": "0.35.0",
        "transformer": ["moss_image", "MOSSImageTransformer"],
        "text_encoder": ["transformers", "Qwen3_5Model"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    (root / "model_index.json").write_text(json.dumps(model_index, indent=2), encoding="utf-8")

    # 1. transformer/ (MOSSImageTransformer exact keys!)
    t_dir = root / "transformer"
    t_dir.mkdir(exist_ok=True)
    (t_dir / "config.json").write_text(json.dumps({
        "_class_name": "MOSSImageTransformer",
        "num_layers": n_layers,
        "hidden_size": dim,
        "num_attention_heads": 4,
    }, indent=2), encoding="utf-8")
    t_sd: dict[str, torch.Tensor] = {
        "time_embedding.linear_1.weight": (torch.randn(dim, dim) * 0.04).to(torch.bfloat16),
        "time_embedding.linear_1.bias": torch.zeros(dim, dtype=torch.bfloat16),
        "video_head_modulation.weight": (torch.randn(2 * dim, dim) * 0.04).to(torch.bfloat16),
        "text_embedder.linear_1.weight": (torch.randn(dim, dim) * 0.04).to(torch.bfloat16),
        "video_embedder.weight": (torch.randn(dim, 64) * 0.04).to(torch.bfloat16),
        "final_linear.weight": (torch.randn(64, dim) * 0.04).to(torch.bfloat16),
    }
    for i in range(n_layers):
        t_sd[f"layers.{i}.adaLN_modulation.weight"] = (torch.randn(6 * dim, dim) * 0.04).to(torch.bfloat16)
        for k_proj in ("q", "k", "v", "o"):
            t_sd[f"layers.{i}.proj.{k_proj}.weight"] = (torch.randn(dim, dim) * 0.05).to(torch.bfloat16)
        t_sd[f"layers.{i}.proj.ffn_up_gate.weight"] = (torch.randn(2 * ffn, dim) * 0.05).to(torch.bfloat16)
        t_sd[f"layers.{i}.proj.ffn_down.weight"] = (torch.randn(dim, ffn) * 0.05).to(torch.bfloat16)
    st_save_file(t_sd, str(t_dir / "diffusion_pytorch_model.safetensors"))

    # 2. text_encoder/ (Qwen3_5Model)
    te_dir = root / "text_encoder"
    te_dir.mkdir(exist_ok=True)
    (te_dir / "config.json").write_text(json.dumps({
        "_class_name": "Qwen3_5Model",
        "model_type": "qwen3_5",
        "hidden_size": dim,
        "num_hidden_layers": 2,
    }, indent=2), encoding="utf-8")
    te_sd = {
        "layers.0.self_attn.q_proj.weight": (torch.randn(dim, dim) * 0.05).to(torch.bfloat16),
        "layers.0.self_attn.k_proj.weight": (torch.randn(dim, dim) * 0.05).to(torch.bfloat16),
        "layers.0.self_attn.v_proj.weight": (torch.randn(dim, dim) * 0.05).to(torch.bfloat16),
        "layers.0.self_attn.o_proj.weight": (torch.randn(dim, dim) * 0.05).to(torch.bfloat16),
        "layers.0.mlp.gate_proj.weight": (torch.randn(ffn, dim) * 0.05).to(torch.bfloat16),
        "layers.0.mlp.down_proj.weight": (torch.randn(dim, ffn) * 0.05).to(torch.bfloat16),
    }
    st_save_file(te_sd, str(te_dir / "model.safetensors"))

    # 3. vae/ (AutoencoderKLFlux2)
    v_dir = root / "vae"
    v_dir.mkdir(exist_ok=True)
    (v_dir / "config.json").write_text(json.dumps({"_class_name": "AutoencoderKLFlux2"}, indent=2), encoding="utf-8")
    v_sd = {"decoder.conv_in.weight": (torch.randn(64, 16, 3, 3) * 0.05).to(torch.bfloat16)}
    st_save_file(v_sd, str(v_dir / "diffusion_pytorch_model.safetensors"))

    # 4. scheduler/
    s_dir = root / "scheduler"
    s_dir.mkdir(exist_ok=True)
    (s_dir / "scheduler_config.json").write_text(json.dumps({"_class_name": "FlowMatchEulerDiscreteScheduler"}), encoding="utf-8")
    return root


def test_2_moss_image_sft_schema_verification() -> dict:
    with tempfile.TemporaryDirectory(prefix="verifopt_moss_") as td:
        src = _build_mini_moss_image_pipeline(Path(td) / "moss_src")
        info = inspect_diffusion_target(src)
        assert info["target_type"] == "diffusion_image_pipeline"
        assert info["pipeline_class"] == "MOSSImagePipeline"
        assert info["has_adaln"] is True
        assert info["components"]["transformer"]["class_name"] == "MOSSImageTransformer"
        assert info["components"]["vae"]["class_name"] == "AutoencoderKLFlux2"

        # Level 0 Lossless
        dst_l0 = Path(td) / "moss_l0"
        rep_l0 = optimize_diffusion_model(src, dst_l0, level=0, storage_mode="compat", device=DEVICE)
        assert rep_l0["components"]["transformer"]["max_weight_err"] == 0.0
        assert rep_l0["components"]["vae"]["mode"] == "verbatim_protected"

        # Level 2 Packed
        dst_l2 = Path(td) / "moss_l2_packed"
        rep_l2 = optimize_diffusion_model(src, dst_l2, level=2, storage_mode="packed", device=DEVICE)
        tr_rep = rep_l2["components"]["transformer"]
        q_keys = set(tr_rep["quantized_tensors"].keys())
        # Verify structural protection of time_embedding, video_head_modulation, text_embedder, adaLN_modulation, final_linear
        for prot_k in (
            "time_embedding.linear_1.weight",
            "video_head_modulation.weight",
            "text_embedder.linear_1.weight",
            "video_embedder.weight",
            "final_linear.weight",
            "layers.0.adaLN_modulation.weight",
        ):
            assert prot_k not in q_keys, f"MOSS-Image protected key was quantized: {prot_k}"
        # Verify DiT proj.{q,k,v,o,ffn_up_gate,ffn_down} ARE quantized
        for exp_q in (
            "layers.0.proj.q.weight",
            "layers.0.proj.v.weight",
            "layers.0.proj.o.weight",
            "layers.0.proj.ffn_up_gate.weight",
            "layers.0.proj.ffn_down.weight",
        ):
            assert exp_q in q_keys, f"MOSS-Image DiT projection not quantized: {exp_q}"
        assert rep_l2["components"]["vae"]["mode"] == "verbatim_protected"
        assert tr_rep["compression_ratio"] > 1.8, f"Expected real packed compression, got {tr_rep['compression_ratio']:.2f}x"
        assert tr_rep["vo_rotation"]["pairs_checked"] == 4

        # Verify Compat storage mode writes loadable model_index.json + safetensors
        dst_compat = Path(td) / "moss_l2_compat"
        rep_compat = optimize_diffusion_model(src, dst_compat, level=2, storage_mode="compat", device=DEVICE)
        assert (dst_compat / "model_index.json").exists()
        assert (dst_compat / "transformer" / "diffusion_pytorch_model.safetensors").exists()
        loaded_compat = st_load_file(str(dst_compat / "transformer" / "diffusion_pytorch_model.safetensors"))
        assert "layers.0.proj.ffn_up_gate.weight" in loaded_compat

        print(
            f"[PASS] Test 2: MOSS-Image-SFT Schema Verified: pipeline={info['pipeline_class']}, "
            f"L0_err=0.0, L2_packed_transformer={tr_rep['compression_ratio']:.2f}x "
            f"({tr_rep['achieved_bpw']:.2f} bpw), VAE=verbatim, AdaLN/time/video_head=protected, "
            f"VO_checked={tr_rep['vo_rotation']['pairs_checked']}!"
        )
        return {
            "pipeline_class": info["pipeline_class"],
            "transformer_class": info["components"]["transformer"]["class_name"],
            "vae_class": info["components"]["vae"]["class_name"],
            "text_encoder_class": info["components"]["text_encoder"]["class_name"],
            "has_adaln": info["has_adaln"],
            "l0_max_weight_err": 0.0,
            "l2_transformer_compression_x": round(tr_rep["compression_ratio"], 3),
            "l2_transformer_bpw": round(tr_rep["achieved_bpw"], 3),
            "l2_quantized_tensors": len(q_keys),
            "vae_protected": True,
            "adaln_time_video_head_protected": True,
            "vo_pairs_checked": tr_rep["vo_rotation"]["pairs_checked"],
            "vo_pairs_rotated": tr_rep["vo_rotation"]["pairs_rotated"],
            "compat_export_ok": True,
        }


def test_3_diffusion_lm_loop_amplification() -> dict:
    with tempfile.TemporaryDirectory(prefix="verifopt_dlm_") as td:
        src = Path(td) / "mini_basil"
        src.mkdir()
        cfg = {
            "model_type": "basil_duodit",
            "n_layers": 10,
            "dim": 128,
            "n_heads": 4,
            "vocab_size": 512,
            "adaLN": True,
            "loop_layers": [2, 3, 4],
            "loop_inference_loops": 4,
            "block_size": 64,
            "noise_schedule": "cosine",
        }
        (src / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        torch.manual_seed(99)
        sd: dict[str, torch.Tensor] = {
            "tok_embeddings.weight": (torch.randn(512, 128) * 0.05).to(torch.bfloat16),
            "sigma_map.mlp.0.weight": (torch.randn(128, 128) * 0.05).to(torch.bfloat16),
            "loop_write.weight": (torch.randn(128, 128) * 0.05).to(torch.bfloat16),
            "output.weight": (torch.randn(512, 128) * 0.05).to(torch.bfloat16),
        }
        for i in range(10):
            # Realistic Basil-1B cond_dim / dim = 1/16 ratio (16 vs 128)
            sd[f"blocks.{i}.adaLN_modulation.weight"] = (torch.randn(6 * 128, 16) * 0.04).to(torch.bfloat16)
            sd[f"blocks.{i}.attn.wq.weight"] = (torch.randn(128, 128) * 0.05).to(torch.bfloat16)
            sd[f"blocks.{i}.attn.wk.weight"] = (torch.randn(128, 128) * 0.05).to(torch.bfloat16)
            sd[f"blocks.{i}.attn.wv.weight"] = (torch.randn(128, 128) * 0.05).to(torch.bfloat16)
            sd[f"blocks.{i}.attn.wo.weight"] = (torch.randn(128, 128) * 0.05).to(torch.bfloat16)
            sd[f"blocks.{i}.mlp.w1.weight"] = (torch.randn(256, 128) * 0.05).to(torch.bfloat16)
            sd[f"blocks.{i}.mlp.w2.weight"] = (torch.randn(128, 256) * 0.05).to(torch.bfloat16)
        st_save_file(sd, str(src / "model.safetensors"))

        info = inspect_diffusion_target(src)
        assert info["target_type"] == "diffusion_lm"
        assert info["loop_layers"] == [2, 3, 4]
        assert info["loop_inference_loops"] == 4
        assert info["adaLN"] is True

        rep_on = optimize_diffusion_model(
            src, Path(td) / "out_on", level=2, target_bpw=5.2, storage_mode="packed",
            enable_loop_amplification=True, device=DEVICE,
        )
        rep_off = optimize_diffusion_model(
            src, Path(td) / "out_off", level=2, target_bpw=5.2, storage_mode="packed",
            enable_loop_amplification=False, device=DEVICE,
        )

        # Verify sigma_map, loop_write, adaLN_modulation protected
        for prot in ("sigma_map.mlp.0.weight", "loop_write.weight", "blocks.2.adaLN_modulation.weight"):
            assert prot not in rep_on["quantized_tensors"]

        def _avg_bits(rep: dict, loop_only: bool) -> float:
            vals = []
            for k, m in rep["quantized_tensors"].items():
                if not k.startswith("blocks."):
                    continue
                lid = int(k.split(".")[1])
                if (lid in {2, 3, 4}) == loop_only:
                    vals.append(float(m["bits"]))
            return sum(vals) / max(len(vals), 1)

        loop_on = _avg_bits(rep_on, True)
        nonloop_on = _avg_bits(rep_on, False)
        loop_off = _avg_bits(rep_off, True)
        assert loop_on > nonloop_on, f"Expected loop blocks ({loop_on:.2f}b) > non-loop ({nonloop_on:.2f}b)"
        assert loop_on > loop_off, f"Expected K^2 ON ({loop_on:.2f}b) > OFF ({loop_off:.2f}b)"
        print(
            f"[PASS] Test 3: Diffusion LM K^2 Loop Amplification Verified: "
            f"loop_bits ON={loop_on:.2f}b vs non_loop={nonloop_on:.2f}b (OFF={loop_off:.2f}b)!"
        )
        return {"loop_bits_on": round(loop_on, 3), "nonloop_bits_on": round(nonloop_on, 3), "loop_bits_off": round(loop_off, 3)}


def test_4_packed_runtime_linear_and_conv2d() -> None:
    torch.manual_seed(7)
    class MiniNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.fc = nn.Linear(64, 128)
            self.norm = nn.LayerNorm(128)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv(x).mean(dim=(2, 3))
            return self.norm(self.fc(h))

    net_orig = MiniNet().to(device=DEVICE, dtype=torch.float16)
    with tempfile.TemporaryDirectory(prefix="verifopt_rt_") as td:
        pdir = Path(td) / "packed"
        cdir = Path(td) / "compat"
        optimize_state_dict(net_orig.state_dict(), pdir, level=2, storage_mode="packed", enable_vo_rotation=False, device=DEVICE)
        optimize_state_dict(net_orig.state_dict(), cdir, level=2, storage_mode="compat", enable_vo_rotation=False, device=DEVICE)

        net_packed = MiniNet().to(device=DEVICE, dtype=torch.float16)
        stats = load_packed_diffusion_module(net_packed, pdir, device=DEVICE, dtype=torch.float16)
        assert stats["replaced_linear"] == 1 and stats["replaced_conv2d"] == 1
        assert isinstance(net_packed.fc, VerifOptQuantLinear)
        assert isinstance(net_packed.conv, VerifOptQuantConv2d)

        net_compat = MiniNet().to(device=DEVICE, dtype=torch.float16)
        net_compat.load_state_dict(st_load_file(str(cdir / "model.safetensors"), device=DEVICE))

        x = torch.randn(2, 32, 16, 16, device=DEVICE, dtype=torch.float16)
        with torch.no_grad():
            y_pk = net_packed(x)
            y_cp = net_compat(x)
        max_diff = float((y_pk - y_cp).abs().max().item())
        assert max_diff < 1e-3, f"Packed vs compat runtime forward diff too large: {max_diff}"

        mem_orig = sum(p.numel() * p.element_size() for p in net_orig.parameters())
        mem_pk = sum(t.numel() * t.element_size() for t in list(net_packed.parameters()) + list(net_packed.buffers()))
        assert mem_pk < mem_orig * 0.5, f"Expected >2x runtime VRAM savings: {mem_pk} vs {mem_orig}"
        print(
            f"[PASS] Test 4: Packed GPU Runtime Verified: max_fwd_diff={max_diff:.2e}, "
            f"VRAM {mem_orig/1024:.1f} KiB -> {mem_pk/1024:.1f} KiB ({mem_orig/mem_pk:.2f}x smaller)!"
        )


def main() -> None:
    test_1_universal_cuda_parity_and_primitives()
    test_2_moss_image_sft_schema_verification()
    test_3_diffusion_lm_loop_amplification()
    test_4_packed_runtime_linear_and_conv2d()
    print("\n================ ALL V13 UNIVERSAL & DIFFUSION TESTS PASSED (4/4)! ================")


if __name__ == "__main__":
    main()
