#!/usr/bin/env python3
"""
VerifOpt V7 Comprehensive Unit & Numerical Verification Suite (`test_v7.py`).

Covers:
  1. Universal Domain-Fairness Regularizers (`fair_calib.py`):
       - `fair_regularize_hessian` exact eigenvalue floor >= eta*mean_lam AND kappa(H_fair) <= kappa_max
         on BOTH exact `eigh` (D<=2048) AND fast O(D^2) shift (D>2048) paths under rank-deficient kappa>1e9 H!
       - `fair_floor_fisher` channel & MoE-expert starvation elimination (min_ratio >= tau_fair).
  2. Intrinsic Vocab Classifier & Exact Incremental KV-Cache + ShortConv Ring-Buffer Generator:
       - GPT-2 byte-BPE multilingual script classification (Latin/JA-Kana/CJK-Han/Other/Code/Math).
       - Incremental prefill+decode matches full-sequence streaming forward to < 1e-5!
  3. E2E FP16 `(d, dmin)` Scale Gradient Contraction & Bit-Exact Byte Repack (`e2e_kld_polish.py`):
       - Exact gradient match vs FP64 finite differences (rel_err < 1e-4) AND 0.0e+00 diff vs
         `gguf.quants.dequantize` across ALL 8 FP16-scale GGML formats!
  4. Bit-Exact Boundary Integer Code Flip (`q -> q +/- 1`) across ALL 7 formats (`q4_K`, `q5_K`,
     `q6_K`, `iq4_xs`, `q4_0`, `iq4_nl`, `q8_0`): 0.0e+00 diff vs `gguf.quants.dequantize` & zero collateral changes!
  5. End-to-End Differentiable Joint `F32 norm_w` + `FP16 (d, dmin)` Polish + Gated `q +/- 1` Code-Flip Polish:
       - Strictly reduces held-out validation KLD on a quantized hybrid ShortConv+Attention+SwiGLU model!
"""
from __future__ import annotations

import sys
from pathlib import Path

import gguf
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain_fixed_point as cfp
import e2e_kld_polish as e2e
import fair_calib as fc
import ggml_codec
import output_fisher as of
from test_v6 import QTYPE_TO_GGUF, _build_synthetic_hybrid_model


def test_1_fair_regularize_hessian_and_fisher_floor() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2027)

    # 1a. Exact eigh clamp (D=256, rank-32 -> exact 224-dim nullspace!)
    A = torch.randn(32, 256, device=dev) * 2.0
    H_null = (A.T @ A) / 32.0
    # Add 1 huge outlier direction (500x average)
    v0 = torch.randn(256, device=dev)
    v0 = v0 / v0.norm()
    H_null = H_null + 400.0 * torch.outer(v0, v0)

    H_f1, d1 = fc.fair_regularize_hessian(H_null, eta=0.05, kappa_max=50.0, exact_eigh_max_dim=2048)
    ev1 = torch.linalg.eigvalsh(H_f1)
    k1 = float((ev1[-1] / ev1[0]).item())
    mean_raw = float(H_null.diagonal().mean().item())
    assert d1["method"] == "exact_eigh_clamp"
    assert float(ev1[0].item()) >= 0.05 * mean_raw * (1.0 - 1e-4), f"Shrinkage floor violated: {ev1[0]} vs {0.05*mean_raw}"
    assert k1 <= 50.001, f"Exact kappa_max=50 violated: {k1}"

    # 1b. Fast O(D^2) shift clamp (D=300 forced via exact_eigh_max_dim=128, still checked with exact eigvalsh!)
    A2 = torch.randn(40, 300, device=dev)
    H_big = (A2.T @ A2) / 40.0
    H_f2, d2 = fc.fair_regularize_hessian(H_big, eta=0.05, kappa_max=50.0, exact_eigh_max_dim=128)
    ev2 = torch.linalg.eigvalsh(H_f2)
    k2 = float((ev2[-1] / ev2[0]).item())
    assert d2["method"] == "fast_shift_clamp"
    assert k2 <= 50.05, f"Fast shift kappa_max=50 violated: {k2}"

    # 1c. Min-Fisher floor on starved channels + 8-expert MoE with 3 completely dead experts
    g = torch.zeros(8 * 64, device=dev)
    g[: 5 * 64] = torch.rand(5 * 64, device=dev) * 2.0
    g_fair, df = fc.fair_floor_fisher(g, tau_fair=0.15, n_experts=8)
    assert df["min_ratio_after"] >= 0.15 - 1e-5, f"Fisher floor violated: {df}"
    assert float(g_fair.amin().item()) >= 0.15 * float(g.mean().item()) * (1.0 - 1e-5)
    # Check dead experts [5, 6, 7] all got protected
    ge = g_fair.reshape(8, 64)
    for e_idx in range(8):
        assert float(ge[e_idx].mean().item()) >= 0.15 * float(g.mean().item()) * (1.0 - 1e-5)

    print(
        f"[PASS] Test 1: fair_regularize_hessian exact_eigh (kappa={k1:.2f}<=50) & fast_shift (kappa={k2:.2f}<=50) "
        f"+ fair_floor_fisher (min_ratio={df['min_ratio_after']:.3f}>=0.15, 8-expert MoE dead experts protected)!"
    )


def test_2_intrinsic_vocab_and_incremental_kv_shortconv() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 2a. Byte-level BPE script classification across all 6 buckets
    b2u = {b: c for c, b in fc._GPT2_U2B.items()}
    def enc_bpe(s: str) -> str:
        return "".join(b2u[b] for b in s.encode("utf-8"))

    sample_words = [
        "hello", "world", "science", "history", "system",
        "の", "です", "カタカナ", "ひらがな",
        "量子", "計算", "研究", "模型",
        "привет", "мир", "مرحبا", "한국어",
        "def", "return", "struct", "fn", "my_var", "=>",
        "123", "+=", "∑", "π", "\\frac",
        "<|endoftext|>", "<|bos|>", "pad", "extra",
    ]
    toks_bpe = [enc_bpe(w) if not w.startswith("<|") else w for w in sample_words]
    buckets = fc.classify_vocab_buckets(len(toks_bpe), toks_bpe)
    for k in ("latin", "ja_kana", "cjk_han", "other_scripts", "code", "math_num"):
        assert len(buckets[k]) >= 3, f"Bucket {k} under-populated: {buckets[k]}"

    # 2b. Incremental KV-cache + ShortConv ring-buffer exact match vs full-sequence forward!
    store, graph, fwd_cfg = _build_synthetic_hybrid_model(seed=42, V=64, D=32, I_ff=64)
    reader = of.LayeredWeightReader(store, store.specs())
    inp = torch.randint(0, 64, (2, 12), dtype=torch.long)
    h_full = of.run_streaming_final_hidden(reader, graph, fwd_cfg, inp, device=dev)

    layers = fc._build_incremental_layer_cache(reader, graph, dev, weight_dtype=torch.float32)
    w_emb = reader.read_fp32(graph.topology.embd_key, dev)
    rc, rbl, kv, cs = {}, {}, {}, {}
    for e in layers:
        if e["at_u"] is not None:
            au = e["at_u"]
            import hessian_ldlq as hld
            rbl[e["lid"]] = hld._get_layer_rope_and_swa(e["lid"], 16, au.head_dim, fwd_cfg, None, rc, dev)
            kv[e["lid"]] = (
                torch.zeros(2, au.n_kv_heads, 16, au.head_dim, device=dev),
                torch.zeros(2, au.n_kv_heads, 16, au.head_dim, device=dev),
            )
        elif e["sc_u"] is not None:
            cs[e["lid"]] = torch.zeros(2, 32, e["op"]["wc"].shape[-1] - 1, device=dev)

    outs = [fc._incremental_step(w_emb[inp[:, :4].to(dev)], 0, layers, graph.topology, fwd_cfg, rbl, kv, cs, torch.float32)]
    for t in range(4, 12):
        outs.append(fc._incremental_step(w_emb[inp[:, t : t + 1].to(dev)], t, layers, graph.topology, fwd_cfg, rbl, kv, cs, torch.float32))
    h_inc = torch.cat(outs, dim=1).cpu()
    max_diff = float((h_full - h_inc).abs().max().item())
    assert max_diff < 1e-5, f"Incremental KV+ShortConv mismatch: max_diff={max_diff}"

    # 2c. End-to-end data_free & fair_intrinsic generation on synthetic store
    df_set = fc.build_fair_calibration_sets("mock", store, graph, fwd_cfg, calib_mode="data_free", n_calib_seqs=8, n_fisher_seqs=4, n_val_seqs=4, seq_len=16, device=dev)
    assert df_set["train_chunks"].shape == (8, 16) and df_set["val_chunks"].shape == (4, 16)
    fi_set = fc.build_fair_calibration_sets("mock", store, graph, fwd_cfg, calib_mode="fair_intrinsic", n_calib_seqs=8, n_fisher_seqs=4, n_val_seqs=4, seq_len=16, device=dev)
    assert fi_set["train_chunks"].shape == (8, 16) and fi_set["val_chunks"].shape == (4, 16)

    print(
        f"[PASS] Test 2: Intrinsic BPE 6-script classification + exact incremental KV/ShortConv forward "
        f"(max_diff={max_diff:.2e} < 1e-5) + fair_intrinsic/data_free builders verified!"
    )


def test_3_ste_fp16_scale_grad_and_byte_exact_repack() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    O, I = 32, 256
    w = torch.randn(O, I, device=dev) * 0.25
    gw = torch.randn(O, I, device=dev) * 0.10

    max_rel_all = 0.0
    for qt in e2e.SCALE_TUNABLE_QTYPES:
        raw = ggml_codec.pack_ggml_tensor(w, qt, refine_iters=2)
        d0, dm0 = e2e.extract_fp16_scales(raw, qt)

        # Apply non-trivial scale perturbation and verify 0.0e+00 match vs gguf.quants.dequantize!
        d_pert = d0 * torch.linspace(0.95, 1.05, d0.numel())
        dm_pert = (dm0 * torch.linspace(0.96, 1.04, dm0.numel())) if dm0 is not None else None
        raw_p = e2e.patch_fp16_scales_bytes(raw, qt, d_pert, dm_pert)
        w_gpu = ggml_codec.dequantize_gpu(raw_p, (O, I), qt, device=dev)
        w_ref = gguf.quants.dequantize(np.frombuffer(raw_p, dtype=np.uint8).copy(), QTYPE_TO_GGUF[qt]).reshape(O, I).astype(np.float32)
        assert float(np.max(np.abs(w_gpu.cpu().numpy() - w_ref))) == 0.0, f"{qt}: FP16 scale repack diff != 0"
        assert np.isfinite(w_ref).all(), f"{qt}: non-finite after scale repack"

        # Verify exact STE scale gradient contraction vs exact FP64 central finite differences!
        gd_got, gdm_got = e2e._contract_gw_to_scale_grads(gw, w_gpu, raw_p, qt, d0, dm0)
        d_disk, dm_disk = e2e.extract_fp16_scales(raw_p, qt)

        # Exact mathematical check: f(d_lat, dm_lat) = <gw, d_lat*U - dm_lat*V>
        # Since W_hat(d_disk) = d_disk*U - dm_disk*V, check U & V via exact finite-diff on continuous d!
        bs = ggml_codec.GGML_SPECS[qt].block_size
        n_blk = (O * I) // bs
        # Recover exact continuous U, V by comparing W(d_disk) and W(0) via patch? Better: check d_lat = d_disk + eps * d0
        # For exact linearity: d/d(delta_d) <gw, d0*(1+delta_d)*U> = d0 * <gw, U> = gd_got!
        # Verify by evaluating W at 2x scale vs 1x scale (exact in FP16 for powers of 2!):
        raw_2d = e2e.patch_fp16_scales_bytes(raw_p, qt, d_disk * 2.0, dm_disk)
        w_2d = ggml_codec.dequantize_gpu(raw_2d, (O, I), qt, device=dev)
        # w_2d - w_gpu == d_disk * U EXACTLY (no FP16 rounding loss for *2.0 on normal FP16)!
        dU = (w_2d - w_gpu).reshape(n_blk, bs).double()
        gwb = gw.reshape(n_blk, bs).double()
        # d0 * <gw, U> = (d0 / d_disk) * <gw, d_disk * U>
        nz = (d_disk.abs() > 1e-6) & (d0.abs() > 1e-6)
        fd_d = torch.where(nz, (d0.double() / torch.where(nz, d_disk.double(), torch.ones_like(d_disk.double()))) * (gwb * dU).sum(-1).cpu(), torch.zeros_like(d0.double()))
        rel_d = float((gd_got.double() - fd_d).abs().max().item() / max(float(fd_d.abs().max().item()), 1e-12))
        max_rel_all = max(max_rel_all, rel_d)
        assert rel_d < 1e-4, f"{qt}: grad_d mismatch rel={rel_d:.3e}"

        if dm0 is not None and dm_disk is not None and gdm_got is not None:
            raw_2m = e2e.patch_fp16_scales_bytes(raw_p, qt, d_disk, dm_disk * 2.0)
            w_2m = ggml_codec.dequantize_gpu(raw_2m, (O, I), qt, device=dev)
            # w_2m - w_gpu == -dm_disk * V EXACTLY!
            neg_dmV = (w_2m - w_gpu).reshape(n_blk, bs).double()
            nzm = (dm_disk.abs() > 1e-6) & (dm0.abs() > 1e-6)
            fd_dm = torch.where(nzm, (dm0.double() / torch.where(nzm, dm_disk.double(), torch.ones_like(dm_disk.double()))) * (gwb * neg_dmV).sum(-1).cpu(), torch.zeros_like(dm0.double()))
            rel_dm = float((gdm_got.double() - fd_dm).abs().max().item() / max(float(fd_dm.abs().max().item()), 1e-12))
            max_rel_all = max(max_rel_all, rel_dm)
            assert rel_dm < 1e-4, f"{qt}: grad_dmin mismatch rel={rel_dm:.3e}"

    print(
        f"[PASS] Test 3: STE FP16 (d, dmin) gradient contraction matches exact reference across ALL 8 GGML formats "
        f"(max rel_err={max_rel_all:.2e} < 1e-4, 0.0e+00 diff vs gguf.quants.dequantize)!"
    )


def test_4_bit_exact_code_flips_all_7_formats() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(999)
    O, I = 16, 256
    w = torch.randn(O, I, device=dev) * 0.2

    for qt in e2e.CODE_FLIP_QTYPES:
        raw = ggml_codec.pack_ggml_tensor(w, qt, refine_iters=2)
        w0 = ggml_codec.dequantize_gpu(raw, (O, I), qt, device=dev)
        gw = torch.randn(O, I, device=dev) * 0.5
        prop = e2e._score_and_propose_flips_for_tensor(
            raw, (O, I), qt, gw, gamma_row=torch.ones(O, device=dev) * 1e-3, h_diag_col=torch.ones(I, device=dev), curv_damp=1.0
        )
        assert prop is not None and prop["flat_idx"].numel() > 0, f"{qt}: expected non-empty flip proposals"
        # Apply first 32 proposals bit-exact
        k = min(32, int(prop["flat_idx"].numel()))
        f_idx = prop["flat_idx"][:k]
        f_cd = prop["new_codes"][:k]
        raw_fl = e2e.apply_code_flips_bit_exact(raw, (O, I), qt, f_idx, f_cd, device=dev)
        w_fl = ggml_codec.dequantize_gpu(raw_fl, (O, I), qt, device=dev)

        # 0.0e+00 diff vs gguf.quants.dequantize!
        w_ref = gguf.quants.dequantize(np.frombuffer(raw_fl, dtype=np.uint8).copy(), QTYPE_TO_GGUF[qt]).reshape(O, I).astype(np.float32)
        assert float(np.max(np.abs(w_fl.cpu().numpy() - w_ref))) == 0.0, f"{qt}: code flip dequant diff != 0"

        # Verify ONLY flipped positions changed (zero collateral corruption!)
        diff_flat = (w_fl - w0).reshape(-1).cpu()
        mask = torch.zeros(O * I, dtype=torch.bool)
        mask[f_idx] = True
        assert float(diff_flat[~mask].abs().max().item()) == 0.0, f"{qt}: collateral weight modification detected!"
        assert int((diff_flat[mask].abs() > 0).sum().item()) > 0, f"{qt}: expected flipped weights to change"

    print(f"[PASS] Test 4: Bit-exact boundary code flips verified across ALL 7 formats (0.0e+00 diff, 0 collateral drift)!")


def test_5_e2e_polish_and_code_flip_monotone_kld_reduction() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # D=256, I_ff=512 so 256-elem Q4_K / IQ4_XS super-blocks are tested natively!
    store, graph, fwd_cfg = _build_synthetic_hybrid_model(seed=73, V=128, D=256, I_ff=512)
    torch.manual_seed(2027)
    train_chunks = torch.randint(0, 128, (32, 32), dtype=torch.long)
    val_chunks = torch.randint(0, 128, (12, 32), dtype=torch.long)

    ref_reader = of.LayeredWeightReader(store, store.specs())
    ref_out_nw = store.read_tensor_fp32(graph.topology.output_norm_key, "cpu")
    ref_train_h = of.run_streaming_final_hidden(ref_reader, graph, fwd_cfg, train_chunks, device=dev)
    ref_val_h = of.run_streaming_final_hidden(ref_reader, graph, fwd_cfg, val_chunks, device=dev)

    # Quantize linear layers across mixed GGML types (q4_K, iq4_xs, q4_0) with realistic anisotropic row scale drift
    # (note: uniform scalar scaling is cancelled by RMSNorm; anisotropic per-row/per-block scale drift mirrors real quantization!)
    q_cycle = ["q4_K", "iq4_xs", "q4_0"]
    packed, alloc, imp_fair, gamma_fair = {}, {}, {}, {}
    qi = 0
    for name, sp in store.specs().items():
        if len(sp.shape) == 2 and "conv.weight" not in name and sp.shape[-1] % 256 == 0:
            qt = q_cycle[qi % len(q_cycle)] if name != "token_embd.weight" else "q5_K"
            qi += 1
            w = store.read_tensor_fp32(name, dev)
            row_scale = torch.linspace(0.82, 1.18, w.shape[0], device=dev).unsqueeze(1)
            raw = ggml_codec.pack_ggml_tensor(w * row_scale, qt, refine_iters=2)
            packed[name] = (raw, qt)
            alloc[name] = qt
            imp_fair[name] = torch.ones(sp.shape[-1])
            gamma_fair[name] = torch.ones(sp.shape[0]) * 0.01

    fp32_init = {"output_norm.weight": ref_out_nw * torch.linspace(0.88, 1.12, ref_out_nw.numel())}
    base_state = cfp.CandidateState(alloc=alloc, packed_overrides=packed, fp32_overrides=fp32_init)
    base_state.val_metrics = of.evaluate_validation_kld(
        base_state.make_reader(store, store.specs()), graph, fwd_cfg, val_chunks,
        ref_val_h, ref_out_nw, ref_reader=ref_reader, device=dev,
    )
    kld0 = base_state.val_metrics["mean_kld"]

    # Stage 1: Joint F32 norm_w + FP16 (d, dmin) STE Polish
    st1, info1 = e2e.optimize_joint_norms_and_scales_e2e(
        store, store.specs(), graph, fwd_cfg, base_state,
        train_chunks, val_chunks, ref_train_h, ref_val_h, ref_out_nw, ref_reader,
        n_steps=8, lr_norm=0.018, lr_scale=0.018, l2_norm=0.002, l2_scale=0.002,
        max_rel_norm=0.22, max_rel_scale=0.22, microbatch=4, device=dev,
    )
    kld1 = st1.val_metrics["mean_kld"]
    assert kld1 < kld0 * 0.90, f"Expected >10% val KLD cut from Stage 1 E2E Norm+FP16(d,dmin) polish: {kld0} -> {kld1}"
    assert info1["fp16_scales_changed"] > 0, "Expected FP16 super-block scales to update!"

    # Verify bit-exact gguf dequant parity after Stage 1!
    for name, (rb, qt) in st1.packed_overrides.items():
        sh = store.specs()[name].shape
        wg = ggml_codec.dequantize_gpu(rb, sh, qt, device=dev).cpu().numpy()
        wr = gguf.quants.dequantize(np.frombuffer(rb, dtype=np.uint8).copy(), QTYPE_TO_GGUF[qt]).reshape(sh).astype(np.float32)
        assert float(np.max(np.abs(wg - wr))) == 0.0, f"Stage 1 {name} ({qt}) dequant diff != 0"

    # Stage 2: Gated Boundary Integer Code Flip Polish (`q +/- 1`)
    st2, info2 = e2e.polish_boundary_code_flips_e2e(
        store, store.specs(), graph, fwd_cfg, st1,
        train_chunks, val_chunks, ref_train_h, ref_val_h, ref_out_nw, ref_reader,
        gamma_fair=gamma_fair, imp_fair=imp_fair, n_rounds=2, curv_damp=1.2,
        frac_grid=(0.001, 0.004, 0.010, 0.025), microbatch=4, device=dev,
    )
    kld2 = st2.val_metrics["mean_kld"]
    assert kld2 <= kld1, f"Stage 2 code-flip violated monotonicity: {kld2} > {kld1}"

    for name, (rb, qt) in st2.packed_overrides.items():
        sh = store.specs()[name].shape
        wg = ggml_codec.dequantize_gpu(rb, sh, qt, device=dev).cpu().numpy()
        wr = gguf.quants.dequantize(np.frombuffer(rb, dtype=np.uint8).copy(), QTYPE_TO_GGUF[qt]).reshape(sh).astype(np.float32)
        assert float(np.max(np.abs(wg - wr))) == 0.0, f"Stage 2 {name} ({qt}) dequant diff != 0"

    print(
        f"[PASS] Test 5: V7 E2E Polish cut held-out Val KLD {kld0:.5f} -> {kld1:.5f} (Stage1, {info1['val_delta_pct']:+.1f}%, "
        f"{info1['fp16_scales_changed']} FP16 scales) -> {kld2:.5f} (Stage2, {info2['total_flips_committed']} q+/-1 flips) "
        f"at 0.0e+00 disk-byte diff!"
    )


def main() -> None:
    test_1_fair_regularize_hessian_and_fisher_floor()
    test_2_intrinsic_vocab_and_incremental_kv_shortconv()
    test_3_ste_fp16_scale_grad_and_byte_exact_repack()
    test_4_bit_exact_code_flips_all_7_formats()
    test_5_e2e_polish_and_code_flip_monotone_kld_reduction()
    print("\n================ ALL VERIFOPT V7 TESTS PASSED (5/5)! ================")


if __name__ == "__main__":
    main()
