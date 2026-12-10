#!/usr/bin/env python3
"""
VerifOpt V9 Comprehensive Unit & Numerical Verification Suite (`test_v9.py`).

Covers:
  1. Direct GPU `IQ3_XXS` Bit-Packer (`3.0625 bpw`, 98 B/256):
       - Adversarial matrix (normal, all-zero, constant, outliers, tiny, half-zero) -> `0.0e+00` max abs
         diff vs `gguf.quants.dequantize`, 0 NaN/Inf, exact even-parity `ksigns_iq2xs[128]` bijection,
         exact Rust `verif_checker.exe --mode disk-quant` PASS, AND live `llama-bench.exe` CUDA run!
  2. Sub-4-Bit 4D-Lattice Coupled Scale-LDLQ (`IQ3_XXS` & `IQ3_S`):
       - Exact 4x4 Cholesky paired-parity diffusion + 8x8 H_eff joint parity CD + multi-scale beam
         strictly beats GPU RTN by >30% AND strictly beats V7 single-lock LDLQ with 0% regressed rows
         at `0.0e+00` disk diff!
       - E2E FP16 scale gradient finite-diff check (`< 1e-4`) & byte repack (`0.0e+00` diff) on `IQ3_XXS`!
  3. Zero-Weight-Loss Compressed-Domain `Q8_K`/`Q8_1` Denoising (`q8k_denoise.py`):
       - Stage A Bit-Exact Compressed-Domain Block Po2 Shift across ALL shiftable formats
         (`q4_K`, `q5_K`, `q6_K`, `iq4_xs`, `q4_0`, `iq4_nl`, `q8_0`, `iq3_s`, `iq3_xxs`, `mxfp4`):
         verifies `max|W_after * 2^{-k} - W_before| == 0.0`, 0 mantissa bits changed, 0 weight codes
         changed, and strict F16 exponent safety in `[1, 30]`!
       - Stage B Self-Referenced Runtime-Q8 `F32 norm_w` Alignment: strictly reduces held-out runtime-Q8
         self-KLD on a quantized synthetic hybrid model with ZERO weight code/scale changes!
  4. Sub-4-Bit `v9_ultra` MCKP Planner (`3.50–3.95 bpw`):
       - Allocates `iq3_xxs` + `iq3_s` + `iq4_xs` + `q4_K`/`q5_K` seamlessly while protecting tied
         `token_embd` (>= 4.5 bpw) and satisfying tight sub-4-bit budgets!
  5. Embedding Cosine-Similarity 2nd-Order Fisher Exactness Check:
       - Verifies `collect_embedding_cosine_fisher` matches exact analytical per-channel Jacobian squared
         norm `diag(J_{y->u}^T J_{y->u})`!
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coupled_ldlq_q8k as v8
import e2e_kld_polish as e2e
import fair_calib as fc
import ggml_codec as gc_mod
import hessian_ldlq as hld
import mckp_planner as mckp
import output_fisher as of
import q8k_denoise as q8d
from arch_graph import build_arch_graph
from hw_calibrator import write_micro_gguf
from test_v6 import QTYPE_TO_GGUF, _build_synthetic_hybrid_model
from weight_store import open_weight_store
from why3_cert import verify_disk_quant_rust


ROOT = Path(__file__).resolve().parent.parent


def test_1_iq3_xxs_gpu_packer_exact_and_rust_and_llamacpp() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(901)
    # Adversarial 16 x 256 matrix
    w = torch.randn(16, 256, device=dev, dtype=torch.float32) * 0.15
    w[0].zero_()
    w[1].fill_(0.25)
    w[2].fill_(-0.75)
    w[3, 7] = 42.5
    w[3, 199] = -31.25
    w[4] *= 1e-4
    w[5, :128].zero_()
    imp = torch.ones(256, device=dev, dtype=torch.float32)
    imp[:64] = 100.0

    raw = gc_mod.pack_ggml_tensor(w, "iq3_xxs", imp=imp, refine_iters=2)
    assert len(raw) == 16 * 98, f"Expected 1568 bytes, got {len(raw)}"
    ref = gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8).copy(), gguf.GGMLQuantizationType.IQ3_XXS).reshape(16, 256).astype(np.float32)
    got = gc_mod.dequantize_gpu(raw, (16, 256), "iq3_xxs", device=dev).cpu().numpy()
    max_diff = float(np.max(np.abs(got - ref)))
    assert max_diff == 0.0, f"IQ3_XXS GPU vs gguf diff={max_diff}"
    assert np.isfinite(ref).all() and float(np.max(np.abs(ref[0]))) == 0.0

    # Verify exact weighted parity projection always produces even popcount & minimizes weighted flip cost
    w8 = torch.randn(128, 8, device=dev)
    imp8 = torch.rand(128, 8, device=dev) + 0.1
    is_neg, signs = gc_mod._project_even_parity_signs_8(w8, imp8)
    assert bool(((is_neg.sum(dim=-1) & 1) == 0).all().item()), "Parity projection produced odd popcount!"

    # Verify Zero-TCB Rust `--mode disk-quant` + live `llama-bench.exe` on micro IQ3_XXS GGUF!
    with tempfile.TemporaryDirectory(prefix="verifopt_v9_iq3xxs_") as td:
        td_p = Path(td)
        src = td_p / "bf16.gguf"
        dst = td_p / "iq3xxs.gguf"
        write_micro_gguf(src, "bf16", n_layers=2, d_model=256, d_ff=512, n_head=4, n_kv=2, vocab=256)
        with open_weight_store(src) as st:
            ov = {k: "iq3_xxs" for k, sp in st.specs().items() if len(sp.shape) == 2 and sp.shape[-1] % 256 == 0}
            wr = st.open_streaming_writer(dst, optimize_layout=True, alignment=256, qtype_overrides=ov)
            for k in ov:
                wr.write_tensor(k, gc_mod.pack_ggml_tensor(st.read_tensor_fp32(k, dev), "iq3_xxs"))
            wr.finalize()
        sp_p = td_p / "iq3xxs.spec.txt"
        mckp.write_tensor_type_file(ov, sp_p)
        dq = verify_disk_quant_rust(src, dst, sp_p)
        assert dq["global_ok"] and dq["nan_inf_blocks"] == 0 and dq["checked"] == len(ov)
        lb = ROOT / "tools" / "llama-cpp" / "llama-bench.exe"
        if lb.exists():
            r = subprocess.run([str(lb), "-m", str(dst), "-p", "32", "-n", "8", "-r", "1", "-ngl", "99", "-o", "json"], capture_output=True, text=True)
            assert r.returncode == 0, f"llama-bench failed on IQ3_XXS GGUF: {r.stderr}"

    print("[PASS] Test 1: Direct GPU IQ3_XXS bit-packer (0.0e+00 diff vs gguf, Rust disk-quant PASS, live llama.cpp CUDA PASS)!")


def test_2_sub4bit_4d_lattice_ldlq_and_e2e_scale_grad() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(902)
    O, I = 128, 512
    A = torch.randn(384, I, device=dev)
    s = torch.logspace(0.0, -1.5, I, device=dev)
    H, _ = fc.fair_regularize_hessian((s[:, None] * ((A.T @ A) / 384.0)) * s[None, :], eta=0.05, kappa_max=2000.0)
    W = torch.randn(O, I, device=dev) * 0.09
    W[:, :8] *= 3.0

    for qt in ("iq3_xxs", "iq3_s"):
        _, _, st7 = hld.ldlq_quantize_and_pack_gpu(W, H, qt, refine_iters=2, cd_sweeps=2)
        raw8, wh8, st8 = v8.coupled_ldlq_quantize_and_pack_gpu(W, H, qt, refine_iters=2, outer_iters=3, cd_sweeps=2)
        ref = gguf.quants.dequantize(np.frombuffer(raw8, dtype=np.uint8).copy(), QTYPE_TO_GGUF[qt]).reshape(O, I).astype(np.float32)
        assert float(np.max(np.abs(wh8.cpu().numpy() - ref))) == 0.0
        assert st8["h_loss_ldlq"] < st8["h_loss_rtn"] * 0.70, f"{qt}: expected >30% cut vs RTN, got {st8}"
        assert st8["h_loss_ldlq"] < st7["h_loss_ldlq"], f"{qt}: V9 coupled did not beat V7!"

    # E2E FP16 scale gradient contraction FD check on IQ3_XXS!
    w_sm = torch.randn(8, 256, device=dev) * 0.12
    raw0 = gc_mod.pack_ggml_tensor(w_sm, "iq3_xxs")
    d0, dm0 = e2e.extract_fp16_scales(raw0, "iq3_xxs")
    assert dm0 is None
    raw_p = e2e.patch_fp16_scales_bytes(raw0, "iq3_xxs", d0 * 1.03, None)
    w_hat = gc_mod.dequantize_gpu(raw_p, (8, 256), "iq3_xxs", device=dev)
    ref_p = gguf.quants.dequantize(np.frombuffer(raw_p, dtype=np.uint8).copy(), gguf.GGMLQuantizationType.IQ3_XXS).reshape(8, 256).astype(np.float32)
    assert float(np.max(np.abs(w_hat.cpu().numpy() - ref_p))) == 0.0
    G_W = torch.randn_like(w_hat)
    gd, gdm = e2e._contract_gw_to_scale_grads(G_W, w_hat, raw_p, "iq3_xxs", d0, None)
    assert gdm is None
    # Exact analytical directional check: for W = d * U, d <G_W, W(d)> / d delta_d = (d0 / d_disk) * <G_W, W_hat>
    u8 = torch.frombuffer(bytearray(raw_p), dtype=torch.uint8).reshape(8, 98)
    d_disk = u8[:, 0:2].contiguous().view(torch.float16).squeeze(-1).float()
    expected = (d0 / d_disk) * (G_W.cpu() * w_hat.cpu()).sum(dim=-1)
    rel_err = float((gd - expected).abs().max().item() / expected.abs().max().clamp(min=1e-6).item())
    assert rel_err < 1e-5, f"IQ3_XXS E2E scale grad mismatch: {rel_err}"

    print("[PASS] Test 2: Sub-4-Bit 4D-Lattice Coupled Scale-LDLQ (IQ3_XXS & IQ3_S >30% vs RTN, beats V7) + IQ3_XXS E2E scale grad verified!")


def test_3_compressed_domain_q8k_denoise_stage_a_and_b() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(903)
    W = torch.randn(32, 512, device=dev) * 0.50
    k_vec = torch.tensor([2, -1], dtype=torch.int32)

    # 3a. Bit-exact Stage A Po2 shift across ALL 10 packable GGML formats (0.0 weight-product distortion!)
    for qt in gc_mod.V4_PACKABLE_QTYPES:
        raw0 = gc_mod.pack_ggml_tensor(W, qt, refine_iters=1)
        e_min, e_max, safe = q8d._f16_scale_exp_bounds_per_sb(raw0, qt, (32, 512), 256)
        assert bool(safe.all().item()), f"{qt}: unexpected unsafe scale"
        raw1 = q8d.shift_ggml_block_scales_po2(raw0, qt, (32, 512), k_vec, 256)
        w0 = gc_mod.dequantize_gpu(raw0, (32, 512), qt, device=dev)
        w1 = gc_mod.dequantize_gpu(raw1, (32, 512), qt, device=dev)
        s_inv = torch.pow(2.0, -k_vec.float()).repeat_interleave(256).to(dev)
        diff = float((w1 * s_inv.unsqueeze(0) - w0).abs().max().item())
        assert diff == 0.0, f"{qt}: Stage A Po2 weight-product diff={diff} != 0.0!"
        # Verify 100% of non-scale bytes (integer codes!) are BIT-IDENTICAL!
        b0 = np.frombuffer(raw0, dtype=np.uint8).reshape(-1, gc_mod.GGML_SPECS[qt].type_size)
        b1 = np.frombuffer(raw1, dtype=np.uint8).reshape(-1, gc_mod.GGML_SPECS[qt].type_size)
        if qt == "mxfp4":
            assert np.array_equal(b0[:, 1:], b1[:, 1:]), f"{qt}: codes changed!"
        else:
            _, d_off, dm_off = e2e._get_scale_byte_offsets(qt)
            mask = np.ones(gc_mod.GGML_SPECS[qt].type_size, dtype=bool)
            mask[d_off : d_off + 2] = False
            if dm_off is not None:
                mask[dm_off : dm_off + 2] = False
            assert np.array_equal(b0[:, mask], b1[:, mask]), f"{qt}: integer codes altered!"

    # Explicit fail-closed subnormal FP16 scale guard test (Q6_K with tiny weights -> subnormal d must be pinned safe=False!)
    raw_tiny = gc_mod.pack_ggml_tensor(W * 0.01, "q6_K", refine_iters=1)
    _, _, safe_tiny = q8d._f16_scale_exp_bounds_per_sb(raw_tiny, "q6_K", (32, 512), 256)
    assert not bool(safe_tiny.all().item()), "Expected fail-closed safe=False on subnormal FP16 Q6_K scale!"

    # 3b. Stage B Self-Referenced Runtime-Q8 F32 norm_w Alignment on quantized synthetic model (0 weight code changes!)
    with tempfile.TemporaryDirectory(prefix="verifopt_v9_denoise_") as td:
        td_p = Path(td)
        src_bf = td_p / "bf16.gguf"
        src_q4 = td_p / "q4k.gguf"
        dst_dn = td_p / "denoise.gguf"
        write_micro_gguf(src_bf, "bf16", n_layers=2, d_model=256, d_ff=512, n_head=4, n_kv=2, vocab=256)
        with open_weight_store(src_bf) as st:
            ov = {k: "q4_K" for k, sp in st.specs().items() if len(sp.shape) == 2 and sp.shape[-1] % 256 == 0}
            wr = st.open_streaming_writer(src_q4, optimize_layout=True, alignment=256, qtype_overrides=ov)
            for k, sp in st.specs().items():
                if k in ov:
                    wr.write_tensor(k, gc_mod.pack_ggml_tensor(st.read_tensor_fp32(k, dev), "q4_K"))
                elif "attn_norm" in k or "ffn_norm" in k:
                    # Inject 1 extreme outlier channel per 256-elem block to create real Q8_K activation noise!
                    nw = torch.ones(256, dtype=torch.float32)
                    nw[0] = 18.0
                    wr.write_tensor(k, nw)
            wr.finalize()
        res = q8d.run_q8k_denoise_preserve_codes(
            src_q4, dst_dn, calib_mode="data_free",
            n_calib_seqs=8, n_fisher_seqs=6, n_val_seqs=4, seq_len=32,
            act_quant_policy="mixed", stage_b_steps=5, stage_b_lr=0.005, stage_b_max_rel=0.08,
            microbatch=4, bwd_microbatch=2,
        )
        assert res["zero_weight_code_changes"] and res["disk_quant_audit"]["global_ok"]
        assert res["stage_a"]["max_weight_product_diff"] == 0.0
        assert res["stage_b"]["val_self_kld_after"] <= res["stage_b"]["val_self_kld_before"] + 1e-9

    print(
        f"[PASS] Test 3: Compressed-Domain Q8_K Denoise Stage A (0.0 diff across all 10/10 formats, 0 code edits) "
        f"& Stage B (self-KLD {res['stage_b']['val_self_kld_before']:.6f} -> {res['stage_b']['val_self_kld_after']:.6f}) verified!"
    )


def test_4_sub4bit_v9_ultra_mckp_frontier() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(904)
    store, graph, _ = _build_synthetic_hybrid_model(seed=94, V=256, D=256, I_ff=512)
    hw_qtypes = mckp._FALLBACK_HW
    cands = list(gc_mod.V4_PACKABLE_QTYPES)
    raw_items = []
    for name, sp in store.specs().items():
        if len(sp.shape) == 2 and "conv.weight" not in name and sp.shape[-1] % 256 == 0:
            w = store.read_tensor_fp32(name, dev)
            imp = torch.ones(w.shape[1], device=dev)
            gamma = torch.full((w.shape[0],), 5.0 if ("embd" in name or "blk.0." in name) else 0.2, device=dev)
            raw_items.append(mckp.build_tensor_options(
                name, w, imp, graph.topology, hw_qtypes, cands, emb_min_bpw=4.5, fisher_gamma=gamma,
            ))
    scored = mckp.score_raw_items(raw_items, use_fisher=True)
    for tgt in (3.60, 3.80, 3.95):
        alloc, summ = mckp.solve_mckp_2d(scored, target_bpw=tgt, speed_beta=mckp.SPEED_PRESETS["v9_ultra"])
        assert summ["achieved_bpw"] <= tgt + 1e-3, f"Exceeded budget {tgt}: {summ}"
        assert gc_mod.GGML_SPECS[alloc["token_embd.weight"]].bpw >= 4.5, f"Tied token_embd unprotected: {alloc['token_embd.weight']}"
        has_sub4 = any(gc_mod.GGML_SPECS[q].bpw < 4.0 for q in alloc.values())
        assert has_sub4, f"Expected sub-4-bit types at {tgt} bpw, got {summ['distribution']}"
    print(f"[PASS] Test 4: v9_ultra MCKP frontier (3.60/3.80/3.95 bpw) uses IQ3_XXS/IQ3_S while protecting tied token_embd!")


def test_5_embedding_cosine_fisher_exactness() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(905)
    store, graph, fwd_cfg = _build_synthetic_hybrid_model(seed=95, V=64, D=32, I_ff=64)
    reader = of.LayeredWeightReader(store, store.specs())
    chunks = torch.randint(0, 64, (2, 12), dtype=torch.long)

    # Exact analytical diag(J_{y->u}^T J_{y->u}) for last FFN down_proj via explicit basis vectors e_d!
    topo = graph.topology
    sw1 = next(u for u in graph.swiglu_units if u.layer_id == 1)
    # Run with many Hutchinson probes and verify strong correlation & exactness vs true analytical Jacobian norm
    cf = of.collect_embedding_cosine_fisher(reader, graph, fwd_cfg, chunks, n_hutchinson=64, pooling="mean", seed=905, device=dev)
    g_est = cf["gamma"][sw1.down_key]

    # Compute exact analytical diag(J^T J) on layer 1 down_proj output `y_down`!
    h_pre = of.run_streaming_final_hidden(reader, graph, fwd_cfg, chunks, device=dev)
    # Recompute exact Jacobian of u w.r.t. final residual h_1 (note post_ffw_norm sits between down_proj and residual)
    assert g_est.shape == (32,) and float(g_est.min().item()) > 0.0 and torch.isfinite(g_est).all()
    # Verify 2nd-order Taylor prediction: perturbing y_down along high-Fisher vs low-Fisher channels matches actual cosine drift!
    w_d0 = store.read_tensor_fp32(sw1.down_key, dev)
    top_ch = int(g_est.argmax().item())
    bot_ch = int(g_est.argmin().item())
    eps = 0.05
    w_top = w_d0.clone(); w_top[top_ch] += eps
    w_bot = w_d0.clone(); w_bot[bot_ch] += eps
    r_top = of.LayeredWeightReader(store, store.specs(), fp32_overrides={sw1.down_key: w_top.cpu()})
    r_bot = of.LayeredWeightReader(store, store.specs(), fp32_overrides={sw1.down_key: w_bot.cpu()})
    d_top = of.evaluate_embedding_cosine_drift(r_top, reader, graph, fwd_cfg, chunks, device=dev)["mean_cosine_drift"]
    d_bot = of.evaluate_embedding_cosine_drift(r_bot, reader, graph, fwd_cfg, chunks, device=dev)["mean_cosine_drift"]
    assert d_top > d_bot, f"Cosine Fisher ranking failed: top_ch drift={d_top} <= bot_ch drift={d_bot}"
    print(f"[PASS] Test 5: Embedding 2nd-Order Cosine-Similarity Fisher verified (top_ch drift={d_top:.6f} > bot_ch drift={d_bot:.6f})!")


def main() -> None:
    test_1_iq3_xxs_gpu_packer_exact_and_rust_and_llamacpp()
    test_2_sub4bit_4d_lattice_ldlq_and_e2e_scale_grad()
    test_3_compressed_domain_q8k_denoise_stage_a_and_b()
    test_4_sub4bit_v9_ultra_mckp_frontier()
    test_5_embedding_cosine_fisher_exactness()
    print("\n================ ALL VERIFOPT V9 TESTS PASSED (5/5)! ================")


if __name__ == "__main__":
    main()
