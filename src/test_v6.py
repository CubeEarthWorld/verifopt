#!/usr/bin/env python3
"""
VerifOpt V6 Comprehensive Unit & Numerical Verification Suite (`test_v6.py`).

Covers:
  1. True 2nd-Order Output-Fisher (`output_fisher.py`) exact gradient check vs finite differences (rel_err < 1e-3)
     across ShortConv, Attention (+ QK-Norm + attn_gate), SwiGLU, Sandwich-Norm, and exact analytical LM-head Fisher
     + exact gauge transport (`transport_gamma_linear`).
  2. GPU Full-H_SS Alternating Discrete Super-Block CD (`ggml_codec.py` + `hessian_ldlq.py`) across all 9 GGML
     formats: strictly reduces H-loss vs V5 LDLQ, per-row dominance vs RTN, and 0.0e+00 diff vs `gguf.quants.dequantize`.
  3. Pure Output-Fisher 2D Heap-MCKP (`mckp_planner.py`, zero hardcoded layer priors!) + Blackwell speed preference.
  4. Strict Monotonic Fixed-Point Acceptance Gate (`FixedPointController`) rejects regressing/flat rounds, reverts
     cleanly, and terminates early at tol_rel + closed-form ridge F32 norm alignment non-regression.
  5. End-to-End Checkpointed F32 `norm_w` KL-Distillation Chain Alignment strictly improves held-out validation KLD!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cayley_spin as cs
import chain_fixed_point as cfp
import ggml_codec
import hessian_ldlq as hld
import mckp_planner as mckp
import output_fisher as of
from arch_graph import build_arch_graph
from weight_store import TensorSpec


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
    "iq3_xxs": gguf.GGMLQuantizationType.IQ3_XXS,
}


class _MockStore:
    """In-memory mock GGUF store for fast deterministic synthetic verification."""

    def __init__(self, tensors: dict[str, torch.Tensor], meta: dict[str, Any]):
        self._tensors = {k: v.detach().cpu().float() for k, v in tensors.items()}
        self._meta = dict(meta)
        self._specs = {
            k: TensorSpec(
                name=k, shape=tuple(v.shape), disk_shape=tuple(reversed(v.shape)),
                dtype="F32", quant_scheme=None, layout_transposed=False,
                shard_path="mock", byte_offset=0, byte_len=v.numel() * 4,
            )
            for k, v in self._tensors.items()
        }

    def specs(self) -> dict[str, TensorSpec]:
        return self._specs

    def metadata(self) -> dict[str, Any]:
        return self._meta

    def read_tensor_fp32(self, name: str, device: str | torch.device = "cuda") -> torch.Tensor:
        return self._tensors[name].to(device=device, dtype=torch.float32)


def _build_synthetic_hybrid_model(seed: int = 7, V: int = 64, D: int = 32, I_ff: int = 64) -> tuple[_MockStore, Any, dict[str, Any]]:
    """Build a 2-layer hybrid Sandwich-Norm model (Layer 0: ShortConv + SwiGLU, Layer 1: Attn+QKNorm+Gate + SwiGLU)."""
    g = torch.Generator().manual_seed(seed)
    t: dict[str, torch.Tensor] = {}
    t["token_embd.weight"] = torch.randn(V, D, generator=g) * 0.2
    t["output_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1

    # Layer 0: ShortConv + SwiGLU (Sandwich-Norm)
    t["blk.0.attn_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1
    t["blk.0.shortconv.in_proj.weight"] = torch.randn(3 * D, D, generator=g) * 0.15
    t["blk.0.shortconv.conv.weight"] = torch.randn(D, 3, generator=g) * 0.2
    t["blk.0.shortconv.out_proj.weight"] = torch.randn(D, D, generator=g) * 0.15
    t["blk.0.post_attention_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1
    t["blk.0.ffn_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1
    t["blk.0.ffn_gate.weight"] = torch.randn(I_ff, D, generator=g) * 0.15
    t["blk.0.ffn_up.weight"] = torch.randn(I_ff, D, generator=g) * 0.15
    t["blk.0.ffn_down.weight"] = torch.randn(D, I_ff, generator=g) * 0.15
    t["blk.0.post_ffw_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1

    # Layer 1: Attention (4 Q heads, 2 KV heads, hd=8, QK-norm, per-head attn_gate) + SwiGLU
    nq, nkv, hd = 4, 2, D // 4
    t["blk.1.attn_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1
    t["blk.1.attn_q.weight"] = torch.randn(nq * hd, D, generator=g) * 0.15
    t["blk.1.attn_k.weight"] = torch.randn(nkv * hd, D, generator=g) * 0.15
    t["blk.1.attn_v.weight"] = torch.randn(nkv * hd, D, generator=g) * 0.15
    t["blk.1.attn_q_norm.weight"] = torch.ones(hd) + torch.randn(hd, generator=g) * 0.1
    t["blk.1.attn_k_norm.weight"] = torch.ones(hd) + torch.randn(hd, generator=g) * 0.1
    t["blk.1.attn_gate.weight"] = torch.randn(nq, D, generator=g) * 0.15
    t["blk.1.attn_output.weight"] = torch.randn(D, nq * hd, generator=g) * 0.15
    t["blk.1.post_attention_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1
    t["blk.1.ffn_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1
    t["blk.1.ffn_gate.weight"] = torch.randn(I_ff, D, generator=g) * 0.15
    t["blk.1.ffn_up.weight"] = torch.randn(I_ff, D, generator=g) * 0.15
    t["blk.1.ffn_down.weight"] = torch.randn(D, I_ff, generator=g) * 0.15
    t["blk.1.post_ffw_norm.weight"] = torch.ones(D) + torch.randn(D, generator=g) * 0.1

    meta = {
        "general.architecture": "lfm3",
        "lfm3.block_count": 2,
        "lfm3.attention.head_count": [0, nq],
        "lfm3.attention.head_count_kv": [0, nkv],
        "lfm3.attention.layer_norm_rms_epsilon": 1e-5,
        "lfm3.rope.freq_base": 10000.0,
    }
    store = _MockStore(t, meta)
    graph = build_arch_graph(store.specs(), meta)
    fwd_cfg = hld.extract_forward_config(meta, graph.topology, store.specs())
    return store, graph, fwd_cfg


def test_1_output_fisher_vs_finite_diff() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    store, graph, fwd_cfg = _build_synthetic_hybrid_model(seed=11, V=32, D=16, I_ff=32)
    topo = graph.topology
    torch.manual_seed(123)
    chunks = torch.randint(0, 32, (2, 8), dtype=torch.long)  # 16 tokens
    reader = of.LayeredWeightReader(store, store.specs())

    # 1a. Verify checkpointed backward Output-Fisher against exact full-graph finite differences!
    # Run collect_output_fisher with fixed seed=999; simultaneously reproduce exact v_star & finite-diff loss!
    fisher_res = of.collect_output_fisher(reader, graph, fwd_cfg, chunks, microbatch=1, seed=999, device=dev)
    gamma_col = fisher_res["gamma"]

    # Reproduce exact sampled v_star from same generator seed & exact FP64 central finite differences!
    def full_logits_with_inject(inject_key: str | None = None, inject_delta: torch.Tensor | None = None, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        w_emb = reader.read_fp32(topo.embd_key, dev).to(dtype)
        h = w_emb[chunks.to(dev)]
        sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
        at_by_l = {u.layer_id: u for u in graph.attn_units}
        sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
        rope_cache: dict = {}

        def _rms(x: torch.Tensor, w: torch.Tensor, off: float = 0.0) -> torch.Tensor:
            r = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + topo.rms_eps)
            wf = (w + off) if off != 0.0 else w
            return (x * r) * wf

        for lid in range(topo.n_layers):
            sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
            lw = of._load_layer_weights(reader, store.specs(), topo, lid, sc_u, at_u, sw_u, dev)
            if sc_u is not None:
                op = lw["op"]
                xn = _rms(h, op["nw"].to(dtype), sc_u.norm_offset)
                yi = F.linear(xn, op["wi"].to(dtype))
                if inject_key == sc_u.in_proj_key and inject_delta is not None:
                    yi = yi + inject_delta.to(dtype)
                b_t, c_t, x_t = yi.chunk(3, dim=-1)
                bx = (b_t * x_t).transpose(1, 2)
                wc = op["wc"].to(dtype)
                co = F.conv1d(F.pad(bx, (wc.shape[-1] - 1, 0)), wc.unsqueeze(1), groups=h.shape[-1])
                yo = F.linear((c_t * co.transpose(1, 2)).contiguous(), op["wo"].to(dtype))
                if inject_key == sc_u.out_proj_key and inject_delta is not None:
                    yo = yo + inject_delta.to(dtype)
                h = h + _rms(yo, op["pn_w"].to(dtype), sc_u.norm_offset)
            elif at_u is not None:
                op = lw["op"]
                cos, sin, _ = hld._get_layer_rope_and_swa(lid, chunks.shape[1], at_u.head_dim, fwd_cfg, None, rope_cache, dev)
                cos, sin = cos.to(dtype), sin.to(dtype)
                xn = _rms(h, op["nw"].to(dtype), at_u.norm_offset)
                yq = F.linear(xn, op["wq"].to(dtype))
                yk = F.linear(xn, op["wk"].to(dtype))
                yv = F.linear(xn, op["wv"].to(dtype))
                if inject_key == at_u.q_key and inject_delta is not None: yq = yq + inject_delta.to(dtype)
                if inject_key == at_u.k_key and inject_delta is not None: yk = yk + inject_delta.to(dtype)
                if inject_key == at_u.v_key and inject_delta is not None: yv = yv + inject_delta.to(dtype)
                B, T, _ = xn.shape
                q = _rms(yq.reshape(B, T, at_u.n_q_heads, at_u.head_dim), op["qn"].to(dtype))
                k = _rms(yk.reshape(B, T, at_u.n_kv_heads, at_u.head_dim), op["kn"].to(dtype))
                q = of.apply_rope_diff(q.transpose(1, 2), cos, sin, neox=fwd_cfg["rope_neox"])
                k = of.apply_rope_diff(k.transpose(1, 2), cos, sin, neox=fwd_cfg["rope_neox"]).repeat_interleave(2, dim=1)
                v = yv.reshape(B, T, at_u.n_kv_heads, at_u.head_dim).transpose(1, 2).repeat_interleave(2, dim=1)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()
                yg = F.linear(xn, op["wg"].to(dtype))
                if inject_key == at_u.gate_key and inject_delta is not None: yg = yg + inject_delta.to(dtype)
                ao = ao * torch.sigmoid(yg).unsqueeze(-1)
                yo = F.linear(ao.reshape(B, T, -1), op["wo"].to(dtype))
                if inject_key == at_u.o_key and inject_delta is not None: yo = yo + inject_delta.to(dtype)
                h = h + _rms(yo, op["pn_w"].to(dtype), at_u.norm_offset)
            if sw_u is not None:
                ffn = lw["ffn"]
                xn = _rms(h, ffn["nw"].to(dtype), sw_u.norm_offset)
                g_o = F.linear(xn, ffn["wg"].to(dtype))
                u_o = F.linear(xn, ffn["wu"].to(dtype))
                if inject_key == sw_u.gate_key and inject_delta is not None: g_o = g_o + inject_delta.to(dtype)
                if inject_key == sw_u.up_key and inject_delta is not None: u_o = u_o + inject_delta.to(dtype)
                d_o = F.linear(F.silu(g_o) * u_o, ffn["wd"].to(dtype))
                if inject_key == sw_u.down_key and inject_delta is not None: d_o = d_o + inject_delta.to(dtype)
                h = h + _rms(d_o, ffn["pn_w"].to(dtype), sw_u.norm_offset)
        hf = _rms(h, reader.read_fp32(topo.output_norm_key, dev).to(dtype))
        return F.linear(hf, w_emb)

    # Reconstruct exact sampled v_star sequence from generator seed=999 (in FP32 matching collect_output_fisher!)
    with torch.no_grad():
        logits0 = full_logits_with_inject(dtype=torch.float32)
        p0 = F.softmax(logits0, dim=-1)
        gen = torch.Generator(device=dev).manual_seed(999)
        v_stars = []
        for b0 in range(chunks.shape[0]):
            v_stars.append(torch.multinomial(p0[b0], 1, generator=gen).squeeze(-1))
        v_star_all = torch.stack(v_stars, dim=0)  # (B, T)

        def eval_loss_fn(ik: str, d_t: torch.Tensor) -> float:
            lg = full_logits_with_inject(ik, d_t, dtype=torch.float64)
            return float(F.cross_entropy(lg.reshape(-1, 32), v_star_all.reshape(-1), reduction="sum").item())

        # Verify FP64 central finite-difference exact gradient squared sum against FP32 collect_output_fisher!
        eps_fd = 1e-5
        max_rel_err = 0.0
        n_tok = float(chunks.numel())
        keys_to_check = [
            "blk.0.shortconv.in_proj.weight", "blk.0.shortconv.out_proj.weight",
            "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
            "blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight",
            "blk.1.attn_gate.weight", "blk.1.attn_output.weight",
            "blk.1.ffn_down.weight",
        ]
        for k in keys_to_check:
            od = store.specs()[k].shape[0]
            for ch in (0, od // 2):
                fd_sq = 0.0
                for b in range(chunks.shape[0]):
                    for t_pos in range(chunks.shape[1]):
                        d_pos = torch.zeros((chunks.shape[0], chunks.shape[1], od), device=dev, dtype=torch.float64)
                        d_pos[b, t_pos, ch] = eps_fd
                        lp = eval_loss_fn(k, d_pos)
                        lm = eval_loss_fn(k, -d_pos)
                        g_fd = (lp - lm) / (2.0 * eps_fd)
                        fd_sq += g_fd * g_fd
                gamma_fd = fd_sq / n_tok
                gamma_got = float(gamma_col[k][ch].item())
                rel = abs(gamma_got - gamma_fd) / max(abs(gamma_fd), 1e-8)
                max_rel_err = max(max_rel_err, rel)
                assert rel < 1e-3, f"Output-Fisher mismatch on {k}[{ch}]: got={gamma_got:.6e} vs fd={gamma_fd:.6e} (rel={rel:.3e})"

        # Verify analytical LM-head Fisher p*(1-p) exact match!
        lm_ref = (p0 * (1.0 - p0)).mean(dim=(0, 1)).cpu()
        lm_rel = float((fisher_res["lm_gamma"] - lm_ref).abs().max().item()) / float(lm_ref.max().item())
        assert lm_rel < 1e-5, f"LM-head Fisher mismatch: {lm_rel:.3e}"

    # 1b. Verify analytic transport_gamma_linear exactness
    torch.manual_seed(55)
    g0 = torch.rand(32, device=dev) + 0.1
    s = torch.pow(2.0, torch.randint(-2, 3, (32,), device=dev).float())
    perm = torch.randperm(32, device=dev)
    Q = cs.cayley_orthogonal(torch.randn(32, 32, device=dev) * 0.25)
    g_tr = of.transport_gamma_linear(g0, scale_div=s, perm=perm, ortho=Q)
    # Direct covariance diagonal: diag(Q diag(s^2 * g0[perm]) Q^T)
    cov_diag = (Q @ torch.diag((s * s) * g0[perm]) @ Q.T).diagonal()
    assert float((g_tr - cov_diag).abs().max().item()) < 1e-5

    print(
        f"[PASS] Test 1: Output-Fisher checkpointed autograd matches finite differences across all 11 hybrid projections "
        f"(max rel_err={max_rel_err:.2e} < 1e-3, LM-head err={lm_rel:.2e}) + exact gauge transport!"
    )


def test_2_full_h_discrete_cd_monotone_and_byte_exact() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2026)
    O, I = 128, 512
    w = torch.randn(O, I, device=dev) * 0.12
    A = torch.randn(I // 8, I, device=dev)
    H = (A.T @ A) / (I // 8) + 0.02 * torch.eye(I, device=dev)
    gamma_rows = torch.exp(torch.randn(O, device=dev))  # skewed positive Output-Fisher row weights!

    gains = []
    for qt, gq in QTYPE_TO_GGUF.items():
        raw5, w5, st5 = hld.ldlq_quantize_and_pack_gpu(w, H, qt, refine_iters=3, cd_sweeps=0, row_weights=gamma_rows)
        raw6, w6, st6 = hld.ldlq_quantize_and_pack_gpu(w, H, qt, refine_iters=3, cd_sweeps=2, row_weights=gamma_rows)

        # 0.0e+00 round-trip parity vs gguf.quants.dequantize!
        ref = gguf.quants.dequantize(np.frombuffer(raw6, dtype=np.uint8).copy(), gq).reshape(O, I).astype(np.float32)
        max_diff = float(np.max(np.abs(w6.cpu().numpy() - ref)))
        assert max_diff == 0.0, f"{qt}: max_diff={max_diff} != 0.0"
        assert np.isfinite(ref).all(), f"{qt}: non-finite in dequant"

        # Strict reduction vs V5 LDLQ!
        assert st6["h_loss_ldlq"] < st5["h_loss_ldlq"], (
            f"{qt}: V6 CD failed to beat V5 LDLQ ({st6['h_loss_ldlq']:.5f} >= {st5['h_loss_ldlq']:.5f})"
        )

        # Strict per-row dominance vs RTN!
        rtn_b = ggml_codec.pack_ggml_blocks_gpu(w, qt, imp=H.diagonal(), refine_iters=3)
        w_rtn = ggml_codec.dequantize_gpu(rtn_b.reshape(-1), (O, I), qt, device=dev)
        rl_rtn = hld._hessian_row_losses(w, w_rtn, H)
        rl_v6 = hld._hessian_row_losses(w, w6, H)
        assert bool((rl_v6 <= rl_rtn * (1.0 + 1e-6)).all().item()), f"{qt}: per-row monotonicity vs RTN violated!"

        delta_pct = (st6["h_loss_ldlq"] - st5["h_loss_ldlq"]) / (st5["h_loss_ldlq"] + 1e-30) * 100.0
        gains.append((qt, delta_pct))

    summary_s = ", ".join(f"{q}:{d:+.1f}%" for q, d in gains)
    print(f"[PASS] Test 2: V6 Full-H Discrete Super-Block CD strictly beats V5 across all 9 GGML formats (0.0 diff): {summary_s}")


def test_3_fisher_mckp_zero_priors_and_blackwell_speed() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(77)
    store, graph, _ = _build_synthetic_hybrid_model()
    topo = graph.topology
    cands = ["mxfp4", "iq4_xs", "q4_0", "iq4_nl", "q4_K", "q5_K", "q6_K", "q8_0"]

    # Two identical weight tensors at layers 5 & 6 (same topological_sensitivity = 1.0!),
    # EXCEPT layer 5 has 50x higher true Output-Fisher gamma!
    w_same = torch.randn(256, 256, device=dev) * 0.1
    imp = torch.ones(256, device=dev)
    g_hi = torch.full((256,), 50.0, device=dev)
    g_lo = torch.full((256,), 1.0, device=dev)

    raw_items = [
        mckp.build_tensor_options("blk.5.ffn_gate.weight", w_same, imp, topo, mckp._FALLBACK_HW, cands, fisher_gamma=g_hi),
        mckp.build_tensor_options("blk.6.ffn_gate.weight", w_same, imp, topo, mckp._FALLBACK_HW, cands, fisher_gamma=g_lo),
    ]
    scored = mckp.score_raw_items(raw_items, use_fisher=True)
    alloc, summary = mckp.solve_mckp_2d(scored, target_bpw=5.0, speed_beta=0.85)
    bpw_hi = ggml_codec.GGML_SPECS[alloc["blk.5.ffn_gate.weight"]].bpw
    bpw_lo = ggml_codec.GGML_SPECS[alloc["blk.6.ffn_gate.weight"]].bpw
    assert bpw_hi > bpw_lo, f"Fisher MCKP failed to prioritize 50x higher Fisher tensor: {alloc}"

    # Verify Blackwell speed preference: at speed_beta=1.40 & 4.50 bpw, chooses fast iq4_nl/q4_0/mxfp4 over slower iq4_xs!
    alloc_fast, _ = mckp.solve_mckp_2d(scored, target_bpw=4.50, speed_beta=1.40)
    assert "iq4_xs" not in alloc_fast.values(), f"Expected Blackwell speed weight to avoid slow iq4_xs: {alloc_fast}"

    print(
        f"[PASS] Test 3: Pure Output-Fisher MCKP allocates {alloc['blk.5.ffn_gate.weight']} ({bpw_hi} bpw) to 50x Fisher vs "
        f"{alloc['blk.6.ffn_gate.weight']} ({bpw_lo} bpw) + Blackwell speed mode chooses {alloc_fast}!"
    )


def test_4_fixed_point_gate_and_ridge_norm() -> None:
    # 4a. Monotonic Fixed-Point Acceptance Gate
    fp = cfp.FixedPointController(tol_rel=0.01)
    s1 = cfp.CandidateState(alloc={"a": "q4_K"}, val_metrics={"mean_kld": 0.050, "p99_kld": 0.30, "top1_pct": 88.0})
    s2 = cfp.CandidateState(alloc={"a": "iq4_nl"}, val_metrics={"mean_kld": 0.042, "p99_kld": 0.26, "top1_pct": 89.2})
    s3_bad = cfp.CandidateState(alloc={"a": "mxfp4"}, val_metrics={"mean_kld": 0.045, "p99_kld": 0.28, "top1_pct": 88.5})
    s4_tiny = cfp.CandidateState(alloc={"a": "q5_K"}, val_metrics={"mean_kld": 0.0419, "p99_kld": 0.259, "top1_pct": 89.3})

    acc1, stop1 = fp.try_commit(1, "r1", s1)
    assert acc1 and not stop1 and fp.best_val_kld == 0.050
    acc2, stop2 = fp.try_commit(2, "r2", s2)
    assert acc2 and not stop2 and fp.best_val_kld == 0.042 and fp.best_state.alloc["a"] == "iq4_nl"
    acc3, stop3 = fp.try_commit(3, "r3_bad", s3_bad)
    assert (not acc3) and stop3 and fp.best_val_kld == 0.042 and fp.best_state.alloc["a"] == "iq4_nl"
    acc4, stop4 = fp.try_commit(4, "r4_tiny", s4_tiny)
    assert acc4 and stop4 and fp.best_val_kld == 0.0419  # < 1% rel gain triggers early stop!

    # 4b. Closed-form Ridge F32 Norm Alignment strictly reduces residual MSE + enforces clamp
    torch.manual_seed(33)
    u_hat = torch.randn(512, 64)
    g0 = torch.ones(64)
    y_ref = u_hat * (1.06 * g0) + torch.randn(512, 64) * 0.05  # 6% quantization scale shrinkage!
    g_new, ok, delta_pct = cfp._solve_ridge_norm_align(u_hat, y_ref, g0, ridge_rel=0.05, max_rel_delta=0.12)
    assert ok and delta_pct < -1.0, f"Expected ridge norm align improvement, got ok={ok}, delta={delta_pct}"
    assert float((g_new - g0).abs().max().item()) <= 0.1201

    print(
        f"[PASS] Test 4: FixedPointController monotonic gate (rejects regression & stops early) "
        f"+ closed-form ridge norm alignment ({delta_pct:+.2f}% residual MSE) verified!"
    )


def test_5_end_to_end_f32_norm_kl_distill() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    store, graph, fwd_cfg = _build_synthetic_hybrid_model(seed=21, V=64, D=32, I_ff=64)
    torch.manual_seed(88)
    train_chunks = torch.randint(0, 64, (24, 16), dtype=torch.long)
    val_chunks = torch.randint(0, 64, (8, 16), dtype=torch.long)
    ref_reader = of.LayeredWeightReader(store, store.specs())
    ref_out_nw = store.read_tensor_fp32(graph.topology.output_norm_key, "cpu")
    ref_train_h = of.run_streaming_final_hidden(ref_reader, graph, fwd_cfg, train_chunks, device=dev)
    ref_val_h = of.run_streaming_final_hidden(ref_reader, graph, fwd_cfg, val_chunks, device=dev)

    # Simulate quantized linear weights (Q4_0) with realistic anisotropic channel-wise scale drift
    packed = {}
    alloc = {}
    fp32_init = {}
    for name, sp in store.specs().items():
        if len(sp.shape) == 2 and "conv.weight" not in name and name != "token_embd.weight" and sp.shape[-1] % 32 == 0:
            w = store.read_tensor_fp32(name, dev)
            # Anisotropic row scale drift mimicking MSE quantization shrinkage on non-uniform rows
            row_scale = torch.linspace(0.90, 1.04, w.shape[0], device=dev).unsqueeze(1)
            raw = ggml_codec.pack_ggml_tensor(w * row_scale, "q4_0", refine_iters=1)
            packed[name] = (raw, "q4_0")
            alloc[name] = "q4_0"
    # Also perturb output_norm slightly to verify end-to-end chain recovery on held-out val tokens!
    fp32_init["output_norm.weight"] = ref_out_nw * torch.linspace(0.90, 1.10, ref_out_nw.numel())

    base_state = cfp.CandidateState(alloc=alloc, packed_overrides=packed, fp32_overrides=fp32_init)
    base_state.val_metrics = of.evaluate_validation_kld(
        base_state.make_reader(store, store.specs()), graph, fwd_cfg, val_chunks,
        ref_val_h, ref_out_nw, ref_reader=ref_reader, device=dev,
    )
    opt_state, info = cfp.optimize_f32_norms_kl_distill(
        store, store.specs(), graph, fwd_cfg, base_state,
        train_chunks, val_chunks, ref_train_h, ref_val_h, ref_out_nw, ref_reader,
        n_steps=10, lr=0.025, l2_reg=0.005, max_rel_shift=0.18, microbatch=4, device=dev,
    )
    assert opt_state.val_metrics["mean_kld"] < base_state.val_metrics["mean_kld"] * 0.96, (
        f"Expected >4% val KLD cut on synthetic quantized model: {base_state.val_metrics} -> {opt_state.val_metrics}"
    )
    print(
        f"[PASS] Test 5: End-to-End Checkpointed F32 Norm KL-Distillation cut held-out Val KLD "
        f"{base_state.val_metrics['mean_kld']:.5f} -> {opt_state.val_metrics['mean_kld']:.5f} "
        f"({info['val_delta_pct']:+.1f}%) in {info['elapsed_s']:.2f}s!"
    )


def main() -> None:
    test_1_output_fisher_vs_finite_diff()
    test_2_full_h_discrete_cd_monotone_and_byte_exact()
    test_3_fisher_mckp_zero_priors_and_blackwell_speed()
    test_4_fixed_point_gate_and_ridge_norm()
    test_5_end_to_end_f32_norm_kl_distill()
    print("\n================ ALL VERIFOPT V6 TESTS PASSED (5/5)! ================")


if __name__ == "__main__":
    main()
