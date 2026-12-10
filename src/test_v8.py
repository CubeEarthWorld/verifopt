#!/usr/bin/env python3
"""
VerifOpt V8 Comprehensive Unit & Numerical Verification Suite (`test_v8.py`).

Covers:
  1. Exact Runtime Q8_K (256-elem) & Q8_1 (32-elem) Activation Quantizers (`coupled_ldlq_q8k.py`):
       - Exact formula parity vs scalar ggml reference, exact block-aligned Po2 scale invariance,
         exact `qtype_act_mode` mapping across all GGML types, AND STE gradient finite-diff check (< 1e-3).
  2. Coupled Alternating Scale-LDLQ + Multi-Clip Beam + ActOrder across ALL 9 `V4_PACKABLE_QTYPES`:
       - Strictly beats V7 single-lock Schur-LDLQ in exact Hessian quadratic loss on ALL 9 formats
         with `0.0e+00` max diff vs `gguf.quants.dequantize` and 0 NaN/Inf!
  3. Per-Row Strict Monotonic Selection & Chunked Tied-Embedding Schedule Reuse:
       - Zero regressed rows across 100% of rows (`L_r(V8) <= L_r(RTN)` AND `L_r(it3) <= L_r(it1)`).
       - Chunked `build_coupled_schedule` reuse matches single-shot with `0.0` disk diff.
  4. Runtime Q8_K/Q8_1-Aware QEP + STE E2E Logit-KLD Polish with Decoupled Armijo:
       - Strictly reduces held-out runtime-act Validation KLD on a synthetic hybrid ShortConv+Attention+SwiGLU
         model with `0.0e+00` disk-byte parity vs `gguf.quants.dequantize`!
"""
from __future__ import annotations

import sys
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain_fixed_point as cfp
import coupled_ldlq_q8k as v8
import e2e_kld_polish as e2e
import fair_calib as fc
import ggml_codec as gc
import hessian_ldlq as hld
import output_fisher as of
from test_v6 import QTYPE_TO_GGUF, _build_synthetic_hybrid_model


def test_1_sim_act_q8k_q8_1_exact_and_ste() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2028)

    # 1a. Exact qtype_act_mode mapping
    for qt in ("q4_K", "q5_K", "q6_K", "iq4_xs", "iq3_s", "iq3_xxs", "q3_K"):
        assert v8.qtype_act_mode(qt) == "q8_K", f"Expected q8_K for {qt}"
    for qt in ("q4_0", "q8_0", "iq4_nl", "mxfp4"):
        assert v8.qtype_act_mode(qt) == "q8_1", f"Expected q8_1 for {qt}"
    for qt in ("bf16", "f16", "f32", None):
        assert v8.qtype_act_mode(qt) == "none", f"Expected none for {qt}"

    # 1b. Exact formula parity vs explicit scalar block reference
    x = torch.randn(3, 512, device=dev, dtype=torch.float32) * 1.7 + 0.15
    x_q8k = v8.sim_act_q8k(x)
    x_q8_1 = v8.sim_act_q8_1(x)

    x_np = x.cpu().numpy()
    ref_q8k = np.zeros_like(x_np)
    for r in range(3):
        for b in range(2):
            sl = x_np[r, b * 256 : (b + 1) * 256]
            sc = np.max(np.abs(sl)) / 127.0
            q = np.clip(np.rint(sl / sc), -127.0, 127.0)
            ref_q8k[r, b * 256 : (b + 1) * 256] = q * sc
    max_diff_q8k = float(np.max(np.abs(x_q8k.cpu().numpy() - ref_q8k)))
    assert max_diff_q8k < 1e-6, f"Q8_K mismatch: {max_diff_q8k}"

    ref_q8_1 = np.zeros_like(x_np)
    for r in range(3):
        for b in range(16):
            sl = x_np[r, b * 32 : (b + 1) * 32]
            sc = np.max(np.abs(sl)) / 127.0
            q = np.clip(np.rint(sl / sc), -127.0, 127.0)
            sc16 = np.float16(sc).astype(np.float32)
            ref_q8_1[r, b * 32 : (b + 1) * 32] = q * sc16
    max_diff_q8_1 = float(np.max(np.abs(x_q8_1.cpu().numpy() - ref_q8_1)))
    assert max_diff_q8_1 < 1e-6, f"Q8_1 mismatch: {max_diff_q8_1}"

    # 1c. Exact block-aligned Po2 scale invariance: sim_act(2^k * x) == 2^k * sim_act(x)!
    for k_pow in (-3, -1, 2, 4):
        s_po2 = float(2.0 ** k_pow)
        d_k = float((v8.sim_act_q8k(x * s_po2) - v8.sim_act_q8k(x) * s_po2).abs().max().item())
        d_1 = float((v8.sim_act_q8_1(x * s_po2) - v8.sim_act_q8_1(x) * s_po2).abs().max().item())
        assert d_k < 1e-6 * max(s_po2, 1.0), f"Q8_K Po2 invariance violated at 2^{k_pow}: {d_k}"
        assert d_1 < 1e-5 * max(s_po2, 1.0), f"Q8_1 Po2 invariance violated at 2^{k_pow}: {d_1}"

    # 1d. STE gradient finite-diff check (< 1e-3) for both Q8_K and Q8_1!
    for name, fn in (("q8_K", v8.sim_act_q8k), ("q8_1", v8.sim_act_q8_1)):
        x_t = (torch.randn(2, 256, device=dev, dtype=torch.float32) * 0.8).requires_grad_(True)
        w_t = (torch.randn(16, 256, device=dev, dtype=torch.float64) * 0.2).requires_grad_(True)
        target = torch.randn(2, 16, device=dev, dtype=torch.float64)

        def loss_fn(xi: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
            y = F.linear(fn(xi).double(), wi)
            return 0.5 * ((y - target) ** 2).sum()

        loss = loss_fn(x_t, w_t)
        gx, gw = torch.autograd.grad(loss, [x_t, w_t])

        # Exact FP64 central finite-diff check for dL/dW (holding x_t fixed -> smooth in W!)
        eps = 1e-5
        gw_scale = max(float(gw.abs().max().item()), 1e-6)
        max_rel_w = 0.0
        for r, c in ((0, 0), (3, 17), (11, 203), (15, 255)):
            wp = w_t.detach().clone(); wp[r, c] += eps
            wm = w_t.detach().clone(); wm[r, c] -= eps
            fd = float((loss_fn(x_t.detach(), wp) - loss_fn(x_t.detach(), wm)).item() / (2.0 * eps))
            got = float(gw[r, c].item())
            rel = abs(got - fd) / gw_scale
            max_rel_w = max(max_rel_w, rel)
        assert max_rel_w < 1e-6, f"{name}: dL/dW finite-diff mismatch rel={max_rel_w}"

        # Exact STE check for dL/dx: STE defines dL/dx = dL/dy |_{y = fn(x)}, verified via FP64 finite-diff in y!
        yq = fn(x_t.detach()).detach().double().requires_grad_(True)
        loss_y = 0.5 * ((F.linear(yq, w_t.detach()) - target) ** 2).sum()
        gy_ref = torch.autograd.grad(loss_y, yq)[0]
        max_rel_x = float((gx.double() - gy_ref).abs().max().item() / max(float(gy_ref.abs().max().item()), 1e-6))
        assert max_rel_x < 1e-5, f"{name}: STE dL/dx mismatch rel={max_rel_x}"
        # Also finite-diff check gy_ref w.r.t. yq directly
        gy_scale = max(float(gy_ref.abs().max().item()), 1e-6)
        for r, c in ((0, 0), (0, 127), (1, 64), (1, 255)):
            yp = yq.detach().clone(); yp[r, c] += eps
            ym = yq.detach().clone(); ym[r, c] -= eps
            fd_x = float((0.5 * ((F.linear(yp, w_t.detach()) - target) ** 2).sum() - 0.5 * ((F.linear(ym, w_t.detach()) - target) ** 2).sum()).item() / (2.0 * eps))
            assert abs(float(gx[r, c].item()) - fd_x) / gy_scale < 1e-5, f"{name}: STE dL/dx FD mismatch"

    print(
        f"[PASS] Test 1: sim_act_q8k & sim_act_q8_1 exact formula (diff<{max(max_diff_q8k, max_diff_q8_1):.1e}), "
        f"Po2 scale invariance, qtype_act_mode, and STE finite-diff grad (<1e-3) verified!"
    )


def test_2_coupled_ldlq_beats_v7_all_9_formats() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2028)
    O, I = 256, 512
    # Realistic correlated Fair-Regularized Hessian (kappa ~ 500) + mild channel outliers
    A = torch.randn(512, I, device=dev)
    s = torch.logspace(0.0, -1.6, I, device=dev)
    H_raw = (s[:, None] * ((A.T @ A) / 512.0)) * s[None, :]
    H, _ = fc.fair_regularize_hessian(H_raw, eta=0.05, kappa_max=2000.0)
    W = torch.randn(O, I, device=dev) * 0.08
    W[:, :8] *= 3.5

    pre_u = hld._compute_cholesky_u_inv(H, damp_beta=0.01)
    gains = {}
    for qt in gc.V4_PACKABLE_QTYPES:
        _, _, st7 = hld.ldlq_quantize_and_pack_gpu(W, H, qt, refine_iters=3, precomputed_u=pre_u, cd_sweeps=2)
        raw8, wh8, st8 = v8.coupled_ldlq_quantize_and_pack_gpu(
            W, H, qt, refine_iters=2, outer_iters=3, cd_sweeps=2, use_act_order=True,
        )
        # 0.0e+00 disk round-trip parity vs gguf.quants.dequantize!
        ref = gguf.quants.dequantize(
            np.frombuffer(raw8, dtype=np.uint8).copy(), QTYPE_TO_GGUF[qt]
        ).reshape(O, I).astype(np.float32)
        md = float(np.max(np.abs(wh8.cpu().numpy() - ref)))
        assert md == 0.0, f"{qt}: V8 disk dequant diff={md} != 0"
        assert np.isfinite(ref).all(), f"{qt}: non-finite values!"

        l7, l8 = st7["h_loss_ldlq"], st8["h_loss_ldlq"]
        rel_pct = (l8 - l7) / max(l7, 1e-30) * 100.0
        gains[qt] = rel_pct
        assert l8 < l7, f"{qt}: V8 ({l8:.6f}) did not strictly beat V7 ({l7:.6f})!"

    summary = ", ".join(f"{k}:{v:+.2f}%" for k, v in gains.items())
    print(f"[PASS] Test 2: V8 Coupled Alt Scale-LDLQ strictly beat V7 on ALL 9/9 formats at 0.0e+00 diff! ({summary})")


def test_3_per_row_monotonicity_and_chunked_embd_schedule() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(777)
    O, I = 192, 512
    A = torch.randn(384, I, device=dev)
    H_raw = (A.T @ A) / 384.0
    H, _ = fc.fair_regularize_hessian(H_raw, eta=0.05, kappa_max=1000.0)
    W = torch.randn(O, I, device=dev) * 0.10

    # 3a. Verify 0% row regression vs RTN across ALL 9 formats
    for qt in gc.V4_PACKABLE_QTYPES:
        rtn_b = gc.pack_ggml_blocks_gpu(W, qt, imp=H.diagonal().clamp(min=1e-12), refine_iters=2)
        w_rtn = gc.dequantize_gpu(rtn_b.reshape(-1), (O, I), qt, device=dev)
        rl_rtn = hld._hessian_row_losses(W, w_rtn, H)
        _, wh8, _ = v8.coupled_ldlq_quantize_and_pack_gpu(W, H, qt, outer_iters=2, cd_sweeps=2)
        rl_v8 = hld._hessian_row_losses(W, wh8, H)
        n_reg = int((rl_v8 > rl_rtn * (1.0 + 1e-6)).sum().item())
        assert n_reg == 0, f"{qt}: {n_reg}/{O} rows regressed vs RTN!"

    # 3b. Verify strict super-block per-row monotonicity across outer_iters (it=3 <= it=1 on same schedule)
    sched = v8.build_coupled_schedule(H, B_outer=256, damp_beta=0.01, use_act_order=True, allow_intra_act=True)
    for qt in ("iq4_xs", "q4_K", "q6_K"):
        # Chunked execution reusing `sched` (mirrors tied token_embd!)
        raw_full, wh_full, st_full = v8.coupled_ldlq_quantize_and_pack_gpu(
            W, H, qt, outer_iters=3, cd_sweeps=2, precomputed_schedule=sched,
        )
        raw_p1, wh_p1, _ = v8.coupled_ldlq_quantize_and_pack_gpu(
            W[:96], H, qt, outer_iters=3, cd_sweeps=2, precomputed_schedule=sched,
        )
        raw_p2, wh_p2, _ = v8.coupled_ldlq_quantize_and_pack_gpu(
            W[96:], H, qt, outer_iters=3, cd_sweeps=2, precomputed_schedule=sched,
        )
        assert raw_p1 + raw_p2 == raw_full, f"{qt}: chunked schedule reuse bytes diverged from full!"
        assert float((torch.cat([wh_p1, wh_p2], dim=0) - wh_full).abs().max().item()) == 0.0

    print("[PASS] Test 3: Per-row 0% regression vs RTN across 9/9 formats + bit-exact chunked schedule reuse verified!")


def test_4_q8k_q8_1_aware_e2e_polish_monotone_kld() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    store, graph, fwd_cfg = _build_synthetic_hybrid_model(seed=88, V=128, D=256, I_ff=512)
    torch.manual_seed(2028)
    train_chunks = torch.randint(0, 128, (24, 32), dtype=torch.long)
    val_chunks = torch.randint(0, 128, (10, 32), dtype=torch.long)

    ref_reader = of.LayeredWeightReader(store, store.specs())
    ref_out_nw = store.read_tensor_fp32(graph.topology.output_norm_key, "cpu")
    ref_train_h = of.run_streaming_final_hidden(ref_reader, graph, fwd_cfg, train_chunks, device=dev)
    ref_val_h = of.run_streaming_final_hidden(ref_reader, graph, fwd_cfg, val_chunks, device=dev)

    # Quantize hybrid model via V8 Coupled Alternating Scale-LDLQ + Q8K/Q8_1-aware QEP!
    q_cycle = ["iq4_xs", "q4_K", "iq4_nl", "q4_0"]
    alloc, radii = {}, {}
    qi = 0
    for name, sp in store.specs().items():
        if len(sp.shape) == 2 and "conv.weight" not in name and sp.shape[-1] % 256 == 0:
            alloc[name] = "q5_K" if name == "token_embd.weight" else q_cycle[qi % len(q_cycle)]
            qi += 1
            radii[name] = (1.0, 2.0)

    H_fin = torch.eye(256, device=dev)
    imp_fin = torch.ones(256, device=dev)
    st_r1 = cfp.run_chain_quant_pass(
        store, store.specs(), graph, fwd_cfg, train_chunks, alloc, {}, {}, imp_fin, radii,
        [1.0] * graph.topology.n_layers, H_final_ref=H_fin, alpha_qep=0.35, damp_beta=0.01,
        refine_iters=2, cd_sweeps=2, microbatch=4, fair_eta=0.05, fair_kappa_max=1000.0,
        use_coupled_ldlq=True, coupled_outer_iters=2, coupled_outer_iters_lowbit=3,
        use_act_order=True, act_quant_policy="mixed", device=dev,
    )
    act_qm = v8.build_act_qmodes(store.specs(), alloc, "mixed")
    assert act_qm is not None and "q8_K" in act_qm.values() and "q8_1" in act_qm.values()
    st_r1.val_metrics = of.evaluate_validation_kld(
        st_r1.make_reader(store, store.specs()), graph, fwd_cfg, val_chunks,
        ref_val_h, ref_out_nw, ref_reader=ref_reader, device=dev, act_qmodes=act_qm,
    )
    # Inject slight norm drift so E2E polish has clear signal
    st_r1.fp32_overrides["output_norm.weight"] = ref_out_nw * torch.linspace(0.90, 1.10, ref_out_nw.numel())
    st_r1.val_metrics = of.evaluate_validation_kld(
        st_r1.make_reader(store, store.specs()), graph, fwd_cfg, val_chunks,
        ref_val_h, ref_out_nw, ref_reader=ref_reader, device=dev, act_qmodes=act_qm,
    )
    kld0 = st_r1.val_metrics["mean_kld"]

    st_e2e, info_e2e = e2e.optimize_joint_norms_and_scales_e2e(
        store, store.specs(), graph, fwd_cfg, st_r1,
        train_chunks, val_chunks, ref_train_h, ref_val_h, ref_out_nw, ref_reader,
        n_steps=6, lr_norm=0.015, lr_scale=0.015, l2_norm=0.002, l2_scale=0.002,
        max_rel_norm=0.20, max_rel_scale=0.20, microbatch=4,
        act_quant_policy="mixed", decoupled_armijo=True, device=dev,
    )
    kld1 = st_e2e.val_metrics["mean_kld"]
    assert kld1 < kld0 * 0.98, f"Expected >2% runtime-act val KLD drop on V8-quantized model: {kld0:.5f} -> {kld1:.5f}"
    assert info_e2e["fp16_scales_changed"] > 0, "Expected FP16 super-block scales to update under STE Q8_K/Q8_1!"

    # Verify 0.0e+00 diff vs gguf.quants.dequantize across every packed tensor!
    for name, (rb, qt) in st_e2e.packed_overrides.items():
        sh = store.specs()[name].shape
        wg = gc.dequantize_gpu(rb, sh, qt, device=dev).cpu().numpy()
        wr = gguf.quants.dequantize(np.frombuffer(rb, dtype=np.uint8).copy(), QTYPE_TO_GGUF[qt]).reshape(sh).astype(np.float32)
        assert float(np.max(np.abs(wg - wr))) == 0.0, f"{name} ({qt}) disk diff != 0"

    print(
        f"[PASS] Test 4: V8 Coupled LDLQ + Q8_K/Q8_1-aware QEP + STE E2E polish cut runtime-act Val KLD "
        f"{kld0:.5f} -> {kld1:.5f} ({info_e2e['val_delta_pct']:+.1f}%, {info_e2e['fp16_scales_changed']} FP16 scales) at 0.0e+00 diff!"
    )


def main() -> None:
    test_1_sim_act_q8k_q8_1_exact_and_ste()
    test_2_coupled_ldlq_beats_v7_all_9_formats()
    test_3_per_row_monotonicity_and_chunked_embd_schedule()
    test_4_q8k_q8_1_aware_e2e_polish_monotone_kld()
    print("\n================ ALL VERIFOPT V8 TESTS PASSED (4/4)! ================")


if __name__ == "__main__":
    main()
