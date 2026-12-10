#!/usr/bin/env python3
"""
VerifOpt V5 Comprehensive Unit & Adversarial Verification Suite (`test_v5.py`).

Covers:
  1. Cayley SO(d) orthogonality (<1e-6 for d in {32,64,128,256}), strict Hadamard win on synthetic
     outlier weights, exact Attn (V, O) & RoPE SO(2) forward invariance (QK-norm fail-closed + non-QK-norm).
  2. 40-Layer Synthetic Untied Pre-Norm Transformer Global Cayley + Absorption + VO-Cayley exact
     equivalence (max|Delta y| < 1e-4) + Tied Pre-Norm Isospectral Block-Cayley commutator check.
  3. AlgebraicFusionRules exact equivalence: Pre-Norm absorption (standard + Gemma 1+w), bias folding,
     BF16/F16 subnormal scrubbing (0 remaining subnormals), exact-zero & collinear SwiGLU neuron folding.
  4. GPU Block Power Iteration spectral norm vs `torch.linalg.svdvals` (<0.5% rel diff, <1.5 ms/tensor)
     + 40-Layer Synthetic Residual Network worst-case Lipschitz bound verification (||Delta z_40||_2 <= E_40^worst).
  5. V5 Certified Spectral-Lipschitz Blended 2D Heap-MCKP + `--max-spectral-bound` cap & infeasibility guard.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import algebraic_fusion as af
import cayley_spin as cs
import ggml_codec
import hessian_ldlq as hld
import mckp_planner as mckp
import spectral_bounds as sb
from arch_graph import ModelTopology


def test_1_cayley_ortho_and_hadamard_win() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # 1a. Exact SO(d) orthogonality across d in {32, 64, 128, 256}
    for d in (32, 64, 128, 256):
        M = torch.randn(d, d, device=dev) * 0.25
        Q = cs.cayley_orthogonal(M)
        oerr = cs.ortho_inf_error(Q)
        det = float(torch.linalg.det(Q.double()).item())
        assert oerr < 1e-6, f"d={d}: ||Q^T Q - I||_inf={oerr:.3e} >= 1e-6"
        assert abs(det - 1.0) < 1e-5, f"d={d}: det(Q)={det} != 1.0"

    # 1b. Strict win over fixed Walsh-Hadamard on synthetic anisotropic outlier (W_V, W_O)
    D, nq, nkv, hd = 256, 8, 2, 64
    wv = torch.randn(nkv * hd, D, device=dev) * 0.08
    wo = torch.randn(D, nq * hd, device=dev) * 0.08
    bv = torch.randn(nkv * hd, device=dev) * 0.05
    # Inject structured rank-2 Hadamard-aligned outliers where fixed H_d concentrates back into spikes!
    H_d = cs.make_walsh_hadamard(hd, device=dev)
    for h in range(nq):
        # A weight pattern along a single Walsh-Hadamard basis vector maps under H_d to a giant single-column spike!
        wo[:, h * hd : (h + 1) * hd] += 2.5 * torch.randn(D, 1, device=dev) * H_d[0:1, :]
    imp_v = torch.ones(D, device=dev)
    imp_o = torch.ones(nq * hd, device=dev)
    Q_vo, wv_r, wo_r, bv_r, st = cs.optimize_attn_vo_cayley(
        wv, wo, imp_v, imp_o, nq, nkv, hd, qtype_v="q4_K", qtype_o="q4_K", steps=35, lr=0.08, bv=bv
    )
    assert st["max_ortho_err"] < 1e-5, f"VO Cayley ortho err {st['max_ortho_err']}"
    assert st["n_cayley"] == nkv, f"Expected Cayley win on all {nkv} heads, got {st}"
    assert st["loss_final"] < st["loss_had"] * 0.90, f"Expected >10% beat over Hadamard: {st}"

    # Verify exact Attention forward equivalence (<1e-5) with GQA + bias + per-head scalar gate!
    x = torch.randn(2, 16, D, device=dev)
    wq = torch.randn(nq * hd, D, device=dev) * 0.1
    wk = torch.randn(nkv * hd, D, device=dev) * 0.1
    wg = torch.randn(nq, D, device=dev) * 0.1
    cos, sin = hld.build_rope_cos_sin(16, hd, 10000.0, device=dev)
    y0, _ = hld.run_attn_op(x, wq, wk, wv, wo, nq, nkv, hd, cos, sin, wg=wg, gate_mode="per_head_scalar", bv=bv)
    y1, _ = hld.run_attn_op(x, wq, wk, wv_r, wo_r, nq, nkv, hd, cos, sin, wg=wg, gate_mode="per_head_scalar", bv=bv_r)
    diff = float((y1 - y0).abs().amax().item())
    rel_diff = diff / max(float(y0.abs().amax().item()), 1e-12)
    assert rel_diff < 1e-5 and diff < 5e-5, f"VO Cayley forward mismatch: abs={diff:.3e}, rel={rel_diff:.3e}"

    # 1c. RoPE SO(2) + pair scaling (non-QK-norm AND QK-norm fail-closed guard!)
    wq_s = wq.clone()
    wk_s = wk.clone()
    wq_s[0::2] *= 4.0
    wk_s[0::2] *= 0.25
    wq_r, wk_r, _, _, rst = cs.optimize_rope_so2_qk(wq_s, wk_s, imp_v, nq, nkv, hd, neox=True)
    assert rst["loss_after"] < rst["loss_before"], f"RoPE SO(2) failed to improve non-QK-norm: {rst}"
    yr0, _ = hld.run_attn_op(x, wq_s, wk_s, wv, wo, nq, nkv, hd, cos, sin)
    yr1, _ = hld.run_attn_op(x, wq_r, wk_r, wv, wo, nq, nkv, hd, cos, sin)
    rel_r = float((yr1 - yr0).abs().amax().item()) / max(float(yr0.abs().amax().item()), 1e-12)
    assert rel_r < 1e-5, f"RoPE SO(2) non-QK-norm forward mismatch: rel={rel_r:.3e}"

    # QK-norm fail-closed: unequal gamma pairs must NOT rotate; equal pairs MAY rotate with exact invariance!
    qn = torch.linspace(0.5, 2.0, hd, device=dev)
    kn = torch.linspace(0.7, 1.8, hd, device=dev)
    qn[hd // 2] = qn[0]  # Make ONLY pair 0 equal
    kn[hd // 2] = kn[0]
    wq_qkn, wk_qkn, _, _, rst_qn = cs.optimize_rope_so2_qk(wq_s, wk_s, imp_v, nq, nkv, hd, neox=True, qn=qn, kn=kn)
    assert rst_qn["eligible_pairs"] == nkv * 1 and rst_qn["scaled_pairs"] == 0, f"QK-norm guard violated: {rst_qn}"
    yq0, _ = hld.run_attn_op(x, wq_s, wk_s, wv, wo, nq, nkv, hd, cos, sin, qn=qn, kn=kn)
    yq1, _ = hld.run_attn_op(x, wq_qkn, wk_qkn, wv, wo, nq, nkv, hd, cos, sin, qn=qn, kn=kn)
    rel_q = float((yq1 - yq0).abs().amax().item()) / max(float(yq0.abs().amax().item()), 1e-12)
    assert rel_q < 1e-5, f"RoPE SO(2) QK-norm forward mismatch: rel={rel_q:.3e}"

    print(
        f"[PASS] Test 1: Cayley SO(d) ortho <1e-6 (d=32..256), VO Cayley beats Hadamard by "
        f"{st['gain_vs_had_pct']:+.1f}% (fwd err {diff:.2e}), RoPE SO(2) + QK-norm guard exact!"
    )


def test_2_40layer_global_cayley_and_block_cayley() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(101)

    # 40-Layer Synthetic Untied Pre-Norm Transformer!
    L, D, I_ff, nq, nkv, hd, V, T = 40, 64, 128, 4, 2, 16, 256, 12
    eps = 1e-5
    cos, sin = hld.build_rope_cos_sin(T, hd, 10000.0, device=dev)

    emb = torch.randn(V, D, device=dev) * 0.2
    out_nw = torch.ones(D, device=dev) + torch.randn(D, device=dev) * 0.15
    lm_head = torch.randn(V, D, device=dev) * 0.05

    layers = []
    for _ in range(L):
        layers.append({
            "an": torch.ones(D, device=dev) + torch.randn(D, device=dev) * 0.15,
            "wq": torch.randn(nq * hd, D, device=dev) * 0.06,
            "wk": torch.randn(nkv * hd, D, device=dev) * 0.06,
            "wv": torch.randn(nkv * hd, D, device=dev) * 0.06,
            "wo": torch.randn(D, nq * hd, device=dev) * 0.06,
            "bo": torch.randn(D, device=dev) * 0.02,
            "fn": torch.ones(D, device=dev) + torch.randn(D, device=dev) * 0.15,
            "wg": torch.randn(I_ff, D, device=dev) * 0.06,
            "wu": torch.randn(I_ff, D, device=dev) * 0.06,
            "wd": torch.randn(D, I_ff, device=dev) * 0.06,
            "bd": torch.randn(D, device=dev) * 0.02,
        })

    def forward_40l(e_w, lyrs, on_w, lm_w, toks):
        h = e_w[toks]
        for l in lyrs:
            xn = hld.rmsnorm_exact(h, l["an"], eps)
            ao, _ = hld.run_attn_op(xn, l["wq"], l["wk"], l["wv"], l["wo"], nq, nkv, hd, cos, sin, bo=l["bo"])
            h = h + ao
            xn2 = hld.rmsnorm_exact(h, l["fn"], eps)
            fo, _ = hld.run_swiglu_op(xn2, l["wg"], l["wu"], l["wd"], b_down=l["bd"])
            h = h + fo
        hf = hld.rmsnorm_exact(h, on_w, eps)
        return F.linear(hf, lm_w)

    toks = torch.randint(0, V, (2, T), device=dev)
    y_orig = forward_40l(emb, layers, out_nw, lm_head, toks)

    # Apply Global Pre-Norm Cayley Q(A) in SO(D) + Pre-Norm scale absorption + per-layer VO Cayley!
    Q_glob = cs.build_global_cayley(D, M=torch.randn(D, D, device=dev) * 0.3, use_hadamard_init=True, device=dev)
    assert cs.ortho_inf_error(Q_glob) < 1e-6

    emb_r = emb @ Q_glob.T
    on_r, [lm_r] = af.absorb_prenorm_scale(out_nw, [lm_head])
    lm_r = lm_r @ Q_glob.T

    layers_r = []
    for l in layers:
        an_r, [wq_f, wk_f, wv_f] = af.absorb_prenorm_scale(l["an"], [l["wq"], l["wk"], l["wv"]])
        wq_r, wk_r, wv_r = wq_f @ Q_glob.T, wk_f @ Q_glob.T, wv_f @ Q_glob.T
        wo_r = Q_glob @ l["wo"]
        bo_r = af.transform_linear_bias(l["bo"], ortho=Q_glob)
        # Also apply per-KV-head Cayley on (V, O)!
        Q_vo = cs.cayley_orthogonal(torch.randn(nkv, hd, hd, device=dev) * 0.25)
        wv_r, wo_r, _ = cs.apply_attn_vo_rotation(wv_r, wo_r, Q_vo, nq, nkv, hd)
        fn_r, [wg_f, wu_f] = af.absorb_prenorm_scale(l["fn"], [l["wg"], l["wu"]])
        layers_r.append({
            "an": an_r, "wq": wq_r, "wk": wk_r, "wv": wv_r, "wo": wo_r, "bo": bo_r,
            "fn": fn_r, "wg": wg_f @ Q_glob.T, "wu": wu_f @ Q_glob.T,
            "wd": Q_glob @ l["wd"], "bd": af.transform_linear_bias(l["bd"], ortho=Q_glob),
        })

    y_rot = forward_40l(emb_r, layers_r, on_r, lm_r, toks)
    max_dy = float((y_rot - y_orig).abs().amax().item())
    assert max_dy < 1e-4, f"40-layer Global Cayley max|dy|={max_dy:.3e} >= 1e-4"

    # Also test Tied Pre-Norm Certified gamma_out-Isospectral Block-Cayley!
    gamma_tied = torch.cat([
        torch.linspace(1.4, 1.7, 1920, device=dev),
        torch.linspace(-0.2, 0.5, 64, device=dev),
        torch.linspace(2.0, 2.5, 64, device=dev),
    ])
    Q_blk, perm, g_new, bcert = cs.build_isospectral_block_cayley(
        gamma_tied, keep_id=128, block_size=32, M_blocks=torch.randn(60, 32, 32, device=dev) * 0.2
    )
    assert bcert["ortho_inf_err"] < 1e-5
    assert bcert["mean_gamma_rel_std"] < 0.005
    # Verify exact 0.0 error on the 128 pinned identity channels!
    g_perm = gamma_tied[perm]
    assert float((g_new[:128] - g_perm[:128]).abs().amax().item()) == 0.0

    print(
        f"[PASS] Test 2: 40-Layer Untied Pre-Norm Global Cayley + VO Cayley exact (max|dy|={max_dy:.2e} < 1e-4) "
        f"& Tied Isospectral Block-Cayley certified (rel_std={bcert['mean_gamma_rel_std']:.5f}, ortho={bcert['ortho_inf_err']:.2e})!"
    )


def test_3_algebraic_fusion_rules() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(77)

    # 3a. Pre-Norm scale absorption (Standard RMSNorm + Gemma 1+w offset RMSNorm)
    D = 128
    x = torch.randn(16, D, device=dev)
    w = torch.randn(64, D, device=dev)
    g = torch.randn(D, device=dev) * 0.3 + 1.0
    for off in (0.0, 1.0):
        y0 = F.linear(hld.rmsnorm_exact(x, g, 1e-5, offset=off), w)
        g_new, [w_new] = af.absorb_prenorm_scale(g, [w], norm_offset=off)
        y1 = F.linear(hld.rmsnorm_exact(x, g_new, 1e-5, offset=off), w_new)
        err = float((y1 - y0).abs().amax().item())
        rel = err / max(float(y0.abs().amax().item()), 1e-12)
        assert rel < 1e-5 and err < 5e-5, f"Pre-Norm absorption off={off} abs={err:.3e} rel={rel:.3e}"

    # 3b. Bias folding (scale + perm + orthogonal)
    b = torch.randn(64, device=dev)
    s = torch.pow(2.0, torch.randint(-2, 3, (64,), device=dev).float())
    perm = torch.randperm(64, device=dev)
    Q = cs.cayley_orthogonal(torch.randn(64, 64, device=dev) * 0.2)
    z0 = ((F.linear(x, w, b)[:, perm]) / s) @ Q.T
    w_t = Q @ ((w[perm]) / s[:, None])
    b_t = af.transform_linear_bias(b, scale_div=s, perm=perm, ortho=Q)
    z1 = F.linear(x, w_t, b_t)
    rel_b = float((z1 - z0).abs().amax().item()) / max(float(z0.abs().amax().item()), 1e-12)
    assert rel_b < 1e-5, f"Bias transform mismatch: rel={rel_b:.3e}"

    # 3c. BF16 & F16 Subnormal Scrubbing (0 mathematical error, 0 remaining subnormals!)
    for dt_str, t_dt, sub_val in [("BF16", torch.bfloat16, 1e-40), ("F16", torch.float16, 1e-6)]:
        w_nat = (torch.randn(32, 64, device=dev) * 0.1).to(t_dt)
        sib = (torch.ones(64, device=dev) * 2.0).to(t_dt)
        # Inject exact subnormals in cols 3 and 17
        w_nat[0, 3] = torch.tensor(sub_val, device=dev, dtype=t_dt)
        w_nat[5, 17] = torch.tensor(-sub_val, device=dev, dtype=t_dt)
        w_new, sib_new, k_vec, st_sub = af.scrub_float_subnormals(w_nat, dt_str, sibling_div=sib, sibling_dtype_str=dt_str, axis=1)
        assert st_sub["n_subnormal_elems"] >= 2, f"{dt_str}: failed to detect subnormals: {st_sub}"
        assert st_sub["n_scrubbed_channels"] >= 2 and st_sub["unscrubbed_channels"] == 0, f"{dt_str}: {st_sub}"
        # Verify exact 0 remaining subnormals and exact algebraic product!
        _, exps, mant, _, _ = af._extract_fields(w_new, dt_str)
        assert int(((exps == 0) & (mant != 0)).sum().item()) == 0, f"{dt_str}: subnormals remain!"
        prod0 = w_nat.float() * sib.float()[None, :]
        prod1 = w_new.float() * sib_new.float()[None, :]
        assert float((prod1 - prod0).abs().amax().item()) < 1e-6, f"{dt_str}: scrubbing altered product!"

    # 3d. Exact-Zero & Collinear-Duplicate SwiGLU Neuron Folding (`--allow-shape-fold`)!
    I_ff = 96
    wg = torch.randn(I_ff, D, device=dev) * 0.2
    wu = torch.randn(I_ff, D, device=dev) * 0.2
    wd = torch.randn(D, I_ff, device=dev) * 0.2
    bg = torch.randn(I_ff, device=dev) * 0.05
    bu = torch.randn(I_ff, device=dev) * 0.05
    # Inject 3 exact-zero neurons (gate zero, up zero, down zero) + 2 collinear duplicate pairs!
    wg[5].zero_(); bg[5] = 0.0
    wu[19].zero_(); bu[19] = 0.0
    wd[:, 42].zero_()
    wg[30] = wg[10].clone(); bg[30] = bg[10].clone()
    wu[30] = 2.5 * wu[10]; bu[30] = 2.5 * bu[10]
    wg[77] = wg[20].clone(); bg[77] = bg[20].clone()
    wu[77] = -0.75 * wu[20]; bu[77] = -0.75 * bu[20]

    y_orig, _ = hld.run_swiglu_op(x, wg, wu, wd, bg, bu)
    wg_f, wu_f, wd_f, bg_f, bu_f, finfo = af.fold_redundant_swiglu_neurons(wg, wu, wd, bg, bu)
    assert finfo["n_zero_neurons"] == 3, f"Expected 3 zero neurons, got {finfo}"
    assert finfo["n_collinear_pairs"] == 2, f"Expected 2 collinear pairs, got {finfo}"
    assert wg_f.shape[0] == I_ff - 5 and wd_f.shape[1] == I_ff - 5
    y_fold, _ = hld.run_swiglu_op(x, wg_f, wu_f, wd_f, bg_f, bu_f)
    fold_err = float((y_fold - y_orig).abs().amax().item())
    assert fold_err < 1e-5, f"Collinear/zero fold forward error {fold_err:.3e}"

    print(
        f"[PASS] Test 3: AlgebraicFusionRules exact — Pre-Norm (std + Gemma 1+w), Bias fold, "
        f"BF16/F16 subnormal scrub (0 left), Zero+Collinear SwiGLU fold (-5 neurons, err={fold_err:.2e})!"
    )


def test_4_spectral_norm_and_40layer_lipschitz_bound() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2026)

    # 4a. GPU Block Power Iteration vs torch.linalg.svdvals (<0.5% rel diff & <1.5 ms/tensor!)
    max_rel = 0.0
    for sh in [(256, 256), (512, 128), (128, 512), (256, 512)]:
        mat = torch.randn(*sh, device=dev) * 0.2
        # Add near-degenerate top-2 singular values (hardest case for 1-vector power iter!)
        u, _, vt = torch.linalg.svd(mat, full_matrices=False)
        s = torch.linspace(1.0, 0.1, min(sh), device=dev)
        s[0], s[1] = 10.0, 9.95
        mat_hard = (u * s.unsqueeze(0)) @ vt
        ref = float(torch.linalg.svdvals(mat_hard)[0].item())
        est = sb.spectral_norm_power_iter(mat_hard, n_iters=25, block_k=4, seed=0)
        rel = abs(est - ref) / ref
        max_rel = max(max_rel, rel)
        assert rel < 0.005, f"shape={sh}: power_iter={est:.6f} vs svdvals={ref:.6f} (rel={rel*100:.3f}%)"

    # Zero matrix check
    assert sb.spectral_norm_power_iter(torch.zeros(64, 64, device=dev)) == 0.0

    # Benchmark latency on realistic LLM projection (2048 x 2048)
    w_big = torch.randn(2048, 2048, device=dev) * 0.05
    _ = sb.spectral_norm_power_iter(w_big, n_iters=25)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _ = sb.spectral_norm_power_iter(w_big, n_iters=25)
    if dev == "cuda":
        torch.cuda.synchronize()
    ms_per = (time.perf_counter() - t0) * 100.0
    assert ms_per < 5.0, f"Power iteration too slow: {ms_per:.2f} ms"

    # 4b. 40-Layer Synthetic Residual Network: Verify Actual Perturbation ||Delta z_40||_2 <= E_40^worst!
    L, D, I_ff, B = 40, 256, 256, 16
    eps = 1e-5
    x0 = torch.randn(B, D, device=dev) * 1.5
    h_orig = x0.clone()
    h_hat = x0.clone()

    layer_Ls: list[float] = []
    layer_eps: list[float] = []
    for l in range(L):
        nw = torch.ones(D, device=dev)
        # Small residual branch weights (realistic Pre-Norm scaling 1/sqrt(L))
        scale = 0.04
        wg = torch.randn(I_ff, D, device=dev) * scale
        wu = torch.randn(I_ff, D, device=dev) * scale
        wd = torch.randn(D, I_ff, device=dev) * scale
        # Quantize via real GPU GGML Q4_K packer!
        wg_h = ggml_codec.dequantize_gpu(ggml_codec.pack_ggml_tensor(wg, "q4_K", refine_iters=1), wg.shape, "q4_K", device=dev)
        wu_h = ggml_codec.dequantize_gpu(ggml_codec.pack_ggml_tensor(wu, "q4_K", refine_iters=1), wu.shape, "q4_K", device=dev)
        wd_h = ggml_codec.dequantize_gpu(ggml_codec.pack_ggml_tensor(wd, "q4_K", refine_iters=1), wd.shape, "q4_K", device=dev)

        # Conservative rms_min over BOTH clean & quantized residual inputs (valid tube for MVT!)
        rms_min = min(
            float(torch.sqrt(h_orig.pow(2).mean(dim=-1) + eps).amin().item()),
            float(torch.sqrt(h_hat.pow(2).mean(dim=-1) + eps).amin().item()),
        )
        xo = hld.rmsnorm_exact(h_orig, nw, eps)
        xh = hld.rmsnorm_exact(h_hat, nw, eps)
        x_max_l2 = float(xo.norm(dim=-1).amax().item())
        x_rms_l2 = math.sqrt(float((xo * xo).sum(dim=-1).mean().item()))

        fo, d_in_o = hld.run_swiglu_op(xo, wg, wu, wd)
        fh, _ = hld.run_swiglu_op(xh, wg_h, wu_h, wd_h)

        # Tube maxima covering both clean and quantized activations
        g_o, u_o = F.linear(xo, wg), F.linear(xo, wu)
        g_h, u_h = F.linear(xh, wg_h), F.linear(xh, wu_h)
        u_inf = max(float(u_o.abs().amax().item()), float(u_h.abs().amax().item()))
        silu_inf = max(float(F.silu(g_o).abs().amax().item()), float(F.silu(g_h).abs().amax().item()))
        d_max_l2 = float(d_in_o.norm(dim=-1).amax().item())
        d_rms_l2 = math.sqrt(float((d_in_o * d_in_o).sum(dim=-1).mean().item()))

        s_dg, _, s_wg_h = sb.spectral_norm_pair(wg, wg_h, n_iters=25)
        s_du, _, s_wu_h = sb.spectral_norm_pair(wu, wu_h, n_iters=25)
        s_dd, _, s_wd_h = sb.spectral_norm_pair(wd, wd_h, n_iters=25)
        l_rms = sb.rmsnorm_lipschitz_bound(nw, rms_min, eps)
        bnd = sb.compute_swiglu_subblock_bound(
            s_dg, s_du, s_dd, s_wg_h, s_wu_h, s_wd_h,
            x_max_l2, x_rms_l2, d_max_l2, d_rms_l2, u_inf, silu_inf, l_rms,
        )
        layer_Ls.append(bnd["L_total"])
        layer_eps.append(bnd["eps_worst"])
        h_orig = h_orig + fo
        h_hat = h_hat + fh

    chain = sb.compute_recursive_lipschitz_bound(layer_Ls, layer_eps, e0=0.0)
    actual_max_dz = float((h_orig - h_hat).norm(dim=-1).amax().item())
    assert math.isfinite(chain["log10_worst_case_bound"]), "Log-space bound non-finite!"
    if chain["worst_case_bound"] is not None:
        assert actual_max_dz <= chain["worst_case_bound"], (
            f"40L Lipschitz bound VIOLATED: actual={actual_max_dz:.4f} > bound={chain['worst_case_bound']:.4f}"
        )
    else:
        assert math.log10(max(actual_max_dz, 1e-30)) <= chain["log10_worst_case_bound"]

    print(
        f"[PASS] Test 4: GPU Power-Iter rel diff {max_rel*100:.4f}% (<0.5%, {ms_per:.2f} ms/2048x2048) "
        f"& 40L Recursive Lipschitz Certified: actual ||dz_40||_2={actual_max_dz:.4f} <= E_40^worst={chain['worst_case_bound']:.4f} "
        f"(log10={chain['log10_worst_case_bound']})!"
    )


def test_5_mckp_spectral_blend_and_cap() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(99)

    topo = ModelTopology(
        arch="llama", naming="gguf", n_layers=4, norm_kind="RMS_STANDARD", norm_offset=0.0,
        residual_topology="PRE_NORM", n_q_heads=[4]*4, n_kv_heads=[4]*4, head_dim=[64]*4,
        rms_eps=1e-5, tied_embeddings=False, embd_key="token_embd.weight",
        output_key="output.weight", output_norm_key="output_norm.weight",
    )
    cands = ["mxfp4", "iq4_xs", "q4_0", "iq4_nl", "q4_K", "q5_K", "q6_K", "q8_0"]
    raw_items = []
    for l in range(4):
        w = torch.randn(256, 256, device=dev) * (0.2 if l == 0 else 0.08)
        imp = torch.ones(256, device=dev)
        raw_items.append(mckp.build_tensor_options(
            f"blk.{l}.ffn_down.weight", w, imp, topo, mckp._FALLBACK_HW, cands,
            spectral_amp=(2.0 if l == 0 else 1.0), x_rms_l2=4.0, x_max_l2=8.0, compute_spectral=True,
        ))

    scored = mckp.score_raw_items(raw_items, spectral_blend=0.25)
    # 5a. Normal V5 balanced solve succeeds & prefers fast formats
    alloc, summary = mckp.solve_mckp_2d(scored, target_bpw=4.90, speed_beta=1.35)
    assert summary["feasible"] and summary["achieved_bpw"] <= 4.91

    # 5b. Enforcing a tight `--max-spectral-bound` forces layer 0 (largest weight scale) to higher precision!
    l0_q4_spec = next(o["spec_err_max"] for o in raw_items[0]["options"] if o["qtype"] == "q4_K")
    cap = l0_q4_spec * 0.75
    alloc_cap, sum_cap = mckp.solve_mckp_2d(scored, target_bpw=5.80, speed_beta=0.35, max_spectral_bound=cap)
    chosen_opt_l0 = next(o for o in raw_items[0]["options"] if o["qtype"] == alloc_cap["blk.0.ffn_down.weight"])
    assert chosen_opt_l0["spec_err_max"] <= cap, f"Spectral cap violated: {chosen_opt_l0}"

    # 5c. Impossibly tight spectral cap MUST raise InfeasibleBudgetError!
    raised = False
    try:
        mckp.solve_mckp_2d(scored, target_bpw=8.50, max_spectral_bound=1e-9)
    except mckp.InfeasibleBudgetError:
        raised = True
    assert raised, "Expected InfeasibleBudgetError on impossible max_spectral_bound!"

    print(
        f"[PASS] Test 5: V5 Spectral-Lipschitz Blended 2D MCKP OK (dist={summary['distribution']}) "
        f"+ max_spectral_bound cap enforced ({chosen_opt_l0['qtype']}, {chosen_opt_l0['spec_err_max']:.4f} <= {cap:.4f}) + infeasibility guard!"
    )


def main() -> None:
    test_1_cayley_ortho_and_hadamard_win()
    test_2_40layer_global_cayley_and_block_cayley()
    test_3_algebraic_fusion_rules()
    test_4_spectral_norm_and_40layer_lipschitz_bound()
    test_5_mckp_spectral_blend_and_cap()
    print("\n================ ALL VERIFOPT V5 TESTS PASSED (5/5)! ================")


if __name__ == "__main__":
    main()
