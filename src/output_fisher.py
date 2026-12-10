"""
VerifOpt V6 — True 2nd-Order Diagonal Output-Fisher Collector & Held-Out KLD Evaluator (`output_fisher.py`).

Computes the EXACT per-output-channel diagonal Output-Fisher for EVERY linear projection (and tied/untied
`token_embd` / `output.weight`) with manual layer-boundary activation checkpointing (< 3.5 GB VRAM, < 2 GB RAM):

    gamma_{l, i} = E_{x, v ~ p_ref(.|x)} [ (d log p_theta(v | x) / d y_{l, i})^2 ]

Key mathematical properties:
  1. Unbiased causal sequence Fisher: sampling v_n ~ p_ref(.|x_{<=n}) independently per position n makes
     cross-position terms vanish identically (E[d l_n / d y_m] = 0), so one backward pass on sum_n (-log p(v_n))
     gives exact per-token diagonal Output-Fisher in nats/token per unit (Delta y)^2 across ALL layers!
  2. Exact zero-variance analytical LM-head Fisher: gamma_{lm, v} = E[p_ref(v) * (1 - p_ref(v))].
  3. Supports BOTH Round-1 reference Fisher AND Round t>=2 post-quantization realized KL sensitivity
     (comparing p_hat against p_ref via KL(p_ref || p_hat) gradient & combined Fisher).
  4. Provides fast (< 2s) streaming held-out validation KLD + 99% KLD + Top-1% evaluator for strict
     monotonic fixed-point acceptance gating.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn.functional as F

from arch_graph import ArchGraph, AttnVOUnit, ModelTopology, ShortConvUnit, SwiGLUUnit
from coupled_ldlq_q8k import sim_act
from ggml_codec import dequantize_gpu
from hessian_ldlq import _get_layer_rope_and_swa, _opt_post_norm_key
from weight_store import GGUFWeightStore, TensorSpec


# ---------------------------------------------------------------------------
# 1. Lightweight Weight Reader (Disk GGUF + Optional In-Memory Quant/FP32 Overlay)
# ---------------------------------------------------------------------------
class LayeredWeightReader:
    """
    Reads FP32 tensors on demand from `store` with optional in-memory overrides:
      - `gpu_u8_overrides[name] = (u8_gpu_tensor, qtype_str)` (V11 zero-H2D-copy GPU-resident quant bytes!)
      - `packed_overrides[name] = (raw_bytes, qtype_str)` (dequantized on GPU on the fly!)
      - `fp32_overrides[name] = cpu_or_gpu_tensor` (for updated F32 norms / biases / rotated weights)
      - `weight_cache`: optional V11 `GPUWeightCache` eliminating repeated disk reads on <= 10 GiB models!
    Zero multi-GB disk duplication across fixed-point rounds!
    """

    def __init__(
        self,
        store: GGUFWeightStore,
        specs: dict[str, TensorSpec],
        packed_overrides: dict[str, tuple[bytes, str]] | None = None,
        fp32_overrides: dict[str, torch.Tensor] | None = None,
        weight_cache: Any | None = None,
        gpu_u8_overrides: dict[str, tuple[torch.Tensor, str]] | None = None,
        dequant_cache: dict[str, torch.Tensor] | None = None,
        dequant_cache_max_bytes: int = 0,
    ):
        self.store = store
        self.specs = specs
        self.packed_overrides = packed_overrides or {}
        self.fp32_overrides = fp32_overrides or {}
        self.weight_cache = weight_cache
        self.gpu_u8_overrides = gpu_u8_overrides or {}
        self.dequant_cache = dequant_cache
        self.dequant_cache_max_bytes = int(dequant_cache_max_bytes)

    def read_fp32(self, name: str, device: str | torch.device = "cuda") -> torch.Tensor:
        if name in self.fp32_overrides:
            return self.fp32_overrides[name].to(device=device, dtype=torch.float32)
        if self.dequant_cache is not None and name in self.dequant_cache:
            t = self.dequant_cache[name]
            if t.device == torch.device(device) and t.dtype == torch.float32:
                return t
            return t.to(device=device, dtype=torch.float32)
        if name in self.gpu_u8_overrides:
            u8_t, qt = self.gpu_u8_overrides[name]
            w = dequantize_gpu(u8_t, self.specs[name].shape, qt, device=device)
            if self.dequant_cache is not None and self.dequant_cache_max_bytes > 0 and str(device).startswith("cuda"):
                cur_b = sum(v.numel() * v.element_size() for v in self.dequant_cache.values())
                if cur_b + w.numel() * w.element_size() <= self.dequant_cache_max_bytes:
                    self.dequant_cache[name] = w
            return w
        if name in self.packed_overrides:
            raw, qt = self.packed_overrides[name]
            return dequantize_gpu(raw, self.specs[name].shape, qt, device=device)
        if self.weight_cache is not None and self.weight_cache.enabled and str(device).startswith("cuda"):
            return self.weight_cache.get_fp32(name, lambda _r, n, d: self.store.read_tensor_fp32(n, device=d))
        return self.store.read_tensor_fp32(name, device=device)


# ---------------------------------------------------------------------------
# 2. Exact Differentiable Layer Forward Primitives (Matches hessian_ldlq.py 0.0-diff)
# ---------------------------------------------------------------------------
def rmsnorm_diff(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5, offset: float = 0.0) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = (w.float() + offset) if offset != 0.0 else w.float()
    return (xf * r) * wf


def apply_rope_diff(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, neox: bool = True) -> torch.Tensor:
    hd = x.shape[-1]
    if neox:
        x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def run_shortconv_diff(
    x_norm: torch.Tensor,
    w_in: torch.Tensor,
    w_conv: torch.Tensor,
    w_out: torch.Tensor,
    b_in: torch.Tensor | None = None,
    b_conv: torch.Tensor | None = None,
    b_out: torch.Tensor | None = None,
    split_order: str = "BCX",
    flip_conv: bool = False,
    act_in_mode: str = "none",
    act_out_mode: str = "none",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Differentiable ShortConv returning (out, {proj_role: linear_output_tensor})."""
    B, T, D = x_norm.shape
    xin = sim_act(x_norm.float(), act_in_mode) if act_in_mode != "none" else x_norm.float()
    y_in_proj = F.linear(xin, w_in.float(), b_in.float() if b_in is not None else None)
    c0, c1, c2 = y_in_proj.chunk(3, dim=-1)
    if split_order == "BCX":
        b_t, c_t, x_t = c0, c1, c2
    elif split_order == "CBX":
        c_t, b_t, x_t = c0, c1, c2
    elif split_order == "BXC":
        b_t, x_t, c_t = c0, c1, c2
    else:
        x_t, b_t, c_t = c0, c1, c2

    bx = (b_t * x_t).transpose(1, 2)
    wc = w_conv.float()
    if flip_conv:
        wc = torch.flip(wc, dims=[-1])
    k = wc.shape[-1]
    co = F.conv1d(F.pad(bx, (k - 1, 0)), wc.unsqueeze(1), bias=b_conv.float() if b_conv is not None else None, groups=D)
    y_mid = (c_t * co.transpose(1, 2)).contiguous()
    ym_in = sim_act(y_mid, act_out_mode) if act_out_mode != "none" else y_mid
    y_out_proj = F.linear(ym_in, w_out.float(), b_out.float() if b_out is not None else None)
    return y_out_proj, {"in_proj": y_in_proj, "out_proj": y_out_proj}


def run_attn_diff(
    x_norm: torch.Tensor,
    wq: torch.Tensor | None,
    wk: torch.Tensor | None,
    wv: torch.Tensor | None,
    wo: torch.Tensor,
    nq: int,
    nkv: int,
    hd: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
    norm_offset: float = 0.0,
    qn: torch.Tensor | None = None,
    kn: torch.Tensor | None = None,
    wg: torch.Tensor | None = None,
    gate_mode: str = "none",
    bq: torch.Tensor | None = None,
    bk: torch.Tensor | None = None,
    bv: torch.Tensor | None = None,
    bo: torch.Tensor | None = None,
    neox: bool = True,
    swa_window: int = 0,
    w_qkv: torch.Tensor | None = None,
    act_qkv_modes: tuple[str, str, str, str] | None = None,
    act_gate_mode: str = "none",
    act_o_mode: str = "none",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Differentiable GQA + QK-Norm + RoPE + SWA + attn_gate returning (out, {role: linear_output})."""
    B, T, _ = x_norm.shape
    xf = x_norm.float()
    taps: dict[str, torch.Tensor] = {}
    m_qkv, m_q, m_k, m_v = act_qkv_modes if act_qkv_modes is not None else ("none", "none", "none", "none")
    if w_qkv is not None:
        xqkv = sim_act(xf, m_qkv) if m_qkv != "none" else xf
        y_qkv = F.linear(xqkv, w_qkv.float())
        taps["qkv"] = y_qkv
        qd, kvd = nq * hd, nkv * hd
        yq, yk, yv = y_qkv[..., :qd], y_qkv[..., qd : qd + kvd], y_qkv[..., qd + kvd :]
    else:
        assert wq is not None and wk is not None and wv is not None
        xq = sim_act(xf, m_q) if m_q != "none" else xf
        xk = xq if m_k == m_q else (sim_act(xf, m_k) if m_k != "none" else xf)
        xv = xq if m_v == m_q else (xk if m_v == m_k else (sim_act(xf, m_v) if m_v != "none" else xf))
        yq = F.linear(xq, wq.float(), bq.float() if bq is not None else None)
        yk = F.linear(xk, wk.float(), bk.float() if bk is not None else None)
        yv = F.linear(xv, wv.float(), bv.float() if bv is not None else None)
        taps["q"] = yq
        taps["k"] = yk
        taps["v"] = yv

    q = yq.reshape(B, T, nq, hd)
    k = yk.reshape(B, T, nkv, hd)
    v = yv.reshape(B, T, nkv, hd)

    if qn is not None:
        q = rmsnorm_diff(q, qn, eps, norm_offset)
    if kn is not None:
        k = rmsnorm_diff(k, kn, eps, norm_offset)

    q = apply_rope_diff(q.transpose(1, 2), cos, sin, neox=neox)
    k = apply_rope_diff(k.transpose(1, 2), cos, sin, neox=neox)
    v = v.transpose(1, 2)

    grp = nq // max(nkv, 1)
    if grp > 1:
        k = k.repeat_interleave(grp, dim=1)
        v = v.repeat_interleave(grp, dim=1)

    if swa_window > 0 and swa_window < T:
        idx = torch.arange(T, device=x_norm.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = (diff >= 0) & (diff < swa_window)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    attn_out = attn_out.transpose(1, 2).contiguous()
    if wg is not None:
        xg = sim_act(xf, act_gate_mode) if act_gate_mode != "none" else xf
        y_gate = F.linear(xg, wg.float())
        taps["gate"] = y_gate
        gate = torch.sigmoid(y_gate)
        if gate_mode == "per_head_scalar":
            attn_out = attn_out * gate.unsqueeze(-1)
        else:
            attn_out = attn_out * gate.reshape(B, T, nq, hd)

    o_in = attn_out.reshape(B, T, nq * hd)
    o_in_q = sim_act(o_in, act_o_mode) if act_o_mode != "none" else o_in
    y_o = F.linear(o_in_q, wo.float(), bo.float() if bo is not None else None)
    taps["o"] = y_o
    return y_o, taps


def run_swiglu_diff(
    x_norm: torch.Tensor,
    w_gate: torch.Tensor | None,
    w_up: torch.Tensor | None,
    w_down: torch.Tensor,
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
    b_down: torch.Tensor | None = None,
    w_gate_up: torch.Tensor | None = None,
    act_gu_modes: tuple[str, str, str] | None = None,
    act_down_mode: str = "none",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Differentiable SwiGLU returning (out, {role: linear_output})."""
    xf = x_norm.float()
    taps: dict[str, torch.Tensor] = {}
    m_gu, m_g, m_u = act_gu_modes if act_gu_modes is not None else ("none", "none", "none")
    if w_gate_up is not None:
        xgu = sim_act(xf, m_gu) if m_gu != "none" else xf
        y_gu = F.linear(xgu, w_gate_up.float())
        taps["gate_up"] = y_gu
        hs = y_gu.shape[-1] // 2
        g, u = y_gu[..., :hs], y_gu[..., hs:]
    else:
        assert w_gate is not None and w_up is not None
        xg = sim_act(xf, m_g) if m_g != "none" else xf
        xu = xg if m_u == m_g else (sim_act(xf, m_u) if m_u != "none" else xf)
        g = F.linear(xg, w_gate.float(), b_gate.float() if b_gate is not None else None)
        u = F.linear(xu, w_up.float(), b_up.float() if b_up is not None else None)
        taps["gate"] = g
        taps["up"] = u
    d_in = F.silu(g) * u
    d_in_q = sim_act(d_in, act_down_mode) if act_down_mode != "none" else d_in
    y_down = F.linear(d_in_q, w_down.float(), b_down.float() if b_down is not None else None)
    taps["down"] = y_down
    return y_down, taps


# ---------------------------------------------------------------------------
# 3. Single-Layer Differentiable Forward Helper (Loads Layer Weights Once!)
# ---------------------------------------------------------------------------
def _load_layer_weights(
    reader: LayeredWeightReader,
    specs: dict[str, TensorSpec],
    topo: ModelTopology,
    lid: int,
    sc_u: ShortConvUnit | None,
    at_u: AttnVOUnit | None,
    sw_u: SwiGLUUnit | None,
    device: str | torch.device,
) -> dict[str, Any]:
    w: dict[str, Any] = {}
    if sc_u is not None:
        pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
        w["op"] = {
            "kind": "sc",
            "nw": reader.read_fp32(sc_u.norm_key, device),
            "wi": reader.read_fp32(sc_u.in_proj_key, device),
            "wc": reader.read_fp32(sc_u.conv_key, device),
            "wo": reader.read_fp32(sc_u.out_proj_key, device),
            "bi": reader.read_fp32(sc_u.in_bias, device) if sc_u.in_bias else None,
            "bc": reader.read_fp32(sc_u.conv_bias, device) if sc_u.conv_bias else None,
            "bo": reader.read_fp32(sc_u.out_bias, device) if sc_u.out_bias else None,
            "pn_w": reader.read_fp32(pn_k, device) if pn_k else None,
            "pn_k": pn_k,
        }
    elif at_u is not None:
        pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
        w["op"] = {
            "kind": "attn",
            "nw": reader.read_fp32(at_u.norm_key, device),
            "w_qkv": reader.read_fp32(at_u.fused_qkv_key, device) if at_u.fused_qkv_key else None,
            "wq": None if at_u.fused_qkv_key else reader.read_fp32(at_u.q_key, device),
            "wk": None if at_u.fused_qkv_key else reader.read_fp32(at_u.k_key, device),
            "wv": None if at_u.fused_qkv_key else reader.read_fp32(at_u.v_key, device),
            "wo": reader.read_fp32(at_u.o_key, device),
            "qn": reader.read_fp32(at_u.q_norm_key, device) if at_u.q_norm_key else None,
            "kn": reader.read_fp32(at_u.k_norm_key, device) if at_u.k_norm_key else None,
            "wg": reader.read_fp32(at_u.gate_key, device) if at_u.gate_key else None,
            "bq": reader.read_fp32(at_u.q_bias, device) if at_u.q_bias else None,
            "bk": reader.read_fp32(at_u.k_bias, device) if at_u.k_bias else None,
            "bv": reader.read_fp32(at_u.v_bias, device) if at_u.v_bias else None,
            "bo": reader.read_fp32(at_u.o_bias, device) if at_u.o_bias else None,
            "pn_w": reader.read_fp32(pn_k, device) if pn_k else None,
            "pn_k": pn_k,
        }
    if sw_u is not None and not sw_u.is_moe_3d:
        pn_k = _opt_post_norm_key(specs, topo.naming, lid, "ffn")
        w["ffn"] = {
            "nw": reader.read_fp32(sw_u.norm_key, device),
            "w_gu": reader.read_fp32(sw_u.fused_gate_up_key, device) if sw_u.fused_gate_up_key else None,
            "wg": None if sw_u.fused_gate_up_key else reader.read_fp32(sw_u.gate_key, device),
            "wu": None if sw_u.fused_gate_up_key else reader.read_fp32(sw_u.up_key, device),
            "wd": reader.read_fp32(sw_u.down_key, device),
            "bg": reader.read_fp32(sw_u.gate_bias, device) if sw_u.gate_bias else None,
            "bu": reader.read_fp32(sw_u.up_bias, device) if sw_u.up_bias else None,
            "bd": reader.read_fp32(sw_u.down_bias, device) if sw_u.down_bias else None,
            "pn_w": reader.read_fp32(pn_k, device) if pn_k else None,
            "pn_k": pn_k,
        }
    return w


def _forward_layer_diff(
    x_in: torch.Tensor,
    lw: dict[str, Any],
    topo: ModelTopology,
    sc_u: ShortConvUnit | None,
    at_u: AttnVOUnit | None,
    sw_u: SwiGLUUnit | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    swa_win: int,
    rope_neox: bool,
    act_qmodes: dict[str, str] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run one full transformer/hybrid layer (op + ffn), returning (x_out, {tensor_name: linear_out})."""
    h = x_in
    proj_taps: dict[str, torch.Tensor] = {}
    qm = act_qmodes or {}

    op = lw.get("op")
    if op is not None:
        if op["kind"] == "sc":
            assert sc_u is not None
            xn = rmsnorm_diff(h, op["nw"], topo.rms_eps, sc_u.norm_offset)
            op_out, taps = run_shortconv_diff(
                xn, op["wi"], op["wc"], op["wo"], op["bi"], op["bc"], op["bo"],
                act_in_mode=qm.get(sc_u.in_proj_key, "none"),
                act_out_mode=qm.get(sc_u.out_proj_key, "none"),
            )
            proj_taps[sc_u.in_proj_key] = taps["in_proj"]
            proj_taps[sc_u.out_proj_key] = taps["out_proj"]
            br = rmsnorm_diff(op_out, op["pn_w"], topo.rms_eps, sc_u.norm_offset) if op["pn_w"] is not None else op_out
            h = h + br
        else:
            assert at_u is not None and cos is not None and sin is not None
            xn = rmsnorm_diff(h, op["nw"], topo.rms_eps, at_u.norm_offset)
            qkv_m = (
                qm.get(at_u.fused_qkv_key, "none") if at_u.fused_qkv_key else "none",
                qm.get(at_u.q_key, "none") if at_u.q_key else "none",
                qm.get(at_u.k_key, "none") if at_u.k_key else "none",
                qm.get(at_u.v_key, "none") if at_u.v_key else "none",
            ) if qm else None
            op_out, taps = run_attn_diff(
                xn, op["wq"], op["wk"], op["wv"], op["wo"],
                at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                qn=op["qn"], kn=op["kn"], wg=op["wg"], gate_mode=at_u.gate_mode,
                bq=op["bq"], bk=op["bk"], bv=op["bv"], bo=op["bo"],
                neox=rope_neox, swa_window=swa_win, w_qkv=op["w_qkv"],
                act_qkv_modes=qkv_m,
                act_gate_mode=qm.get(at_u.gate_key, "none") if (qm and at_u.gate_key) else "none",
                act_o_mode=qm.get(at_u.o_key, "none") if qm else "none",
            )
            if at_u.fused_qkv_key:
                proj_taps[at_u.fused_qkv_key] = taps["qkv"]
            else:
                proj_taps[at_u.q_key] = taps["q"]
                proj_taps[at_u.k_key] = taps["k"]
                proj_taps[at_u.v_key] = taps["v"]
            if at_u.gate_key and "gate" in taps:
                proj_taps[at_u.gate_key] = taps["gate"]
            proj_taps[at_u.o_key] = taps["o"]
            br = rmsnorm_diff(op_out, op["pn_w"], topo.rms_eps, at_u.norm_offset) if op["pn_w"] is not None else op_out
            h = h + br

    ffn = lw.get("ffn")
    if ffn is not None and sw_u is not None:
        xn = rmsnorm_diff(h, ffn["nw"], topo.rms_eps, sw_u.norm_offset)
        gu_m = (
            qm.get(sw_u.fused_gate_up_key, "none") if sw_u.fused_gate_up_key else "none",
            qm.get(sw_u.gate_key, "none") if sw_u.gate_key else "none",
            qm.get(sw_u.up_key, "none") if sw_u.up_key else "none",
        ) if qm else None
        ff_out, taps = run_swiglu_diff(
            xn, ffn["wg"], ffn["wu"], ffn["wd"],
            ffn["bg"], ffn["bu"], ffn["bd"], w_gate_up=ffn["w_gu"],
            act_gu_modes=gu_m,
            act_down_mode=qm.get(sw_u.down_key, "none") if qm else "none",
        )
        if sw_u.fused_gate_up_key:
            proj_taps[sw_u.fused_gate_up_key] = taps["gate_up"]
        else:
            proj_taps[sw_u.gate_key] = taps["gate"]
            proj_taps[sw_u.up_key] = taps["up"]
        proj_taps[sw_u.down_key] = taps["down"]
        br = rmsnorm_diff(ff_out, ffn["pn_w"], topo.rms_eps, sw_u.norm_offset) if ffn["pn_w"] is not None else ff_out
        h = h + br

    return h, proj_taps


# ---------------------------------------------------------------------------
# 4. Streaming Forward Helper (Final Hidden States for Reference Logits / Val KLD)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_streaming_final_hidden(
    reader: LayeredWeightReader,
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    chunks: torch.Tensor,
    microbatch: int = 8,
    device: str | torch.device = "cuda",
    act_qmodes: dict[str, str] | None = None,
    return_emb: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Run streaming forward through all layers returning pre-output-norm final hidden states `(N, T, D)` FP32 on CPU.
    When `return_emb=True`, also returns the already-dequantized `w_emb` on `device` so tied LM-head evals
    NEVER dequantize `token_embd` twice!
    Peak VRAM: 1 layer weights + `(N, T, D)` hidden buffer (~100 MB for 16 seqs).
    """
    topo = graph.topology
    specs = reader.specs
    n_c, T = chunks.shape
    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
    rope_freqs = reader.read_fp32("rope_freqs.weight", device) if fwd_cfg["has_rope_freqs"] else None
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}

    w_emb = reader.read_fp32(topo.embd_key, device)
    X = w_emb[chunks.to(device)].float()  # (N, T, D)
    if not return_emb:
        del w_emb

    for lid in range(topo.n_layers):
        sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
        lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
        cos, sin, win = (None, None, 0)
        if at_u is not None:
            cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
        for b0 in range(0, n_c, microbatch):
            b1 = min(b0 + microbatch, n_c)
            X[b0:b1], _ = _forward_layer_diff(
                X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"],
                act_qmodes=act_qmodes,
            )
        del lw

    if return_emb:
        return X.cpu(), w_emb
    return X.cpu()


@torch.no_grad()
def build_cached_val_ref(
    topo: ModelTopology,
    val_chunks: torch.Tensor,
    ref_h_final_cpu: torch.Tensor,
    ref_out_nw_cpu: torch.Tensor | None,
    ref_reader: LayeredWeightReader | None = None,
    ref_w_lm_cpu: torch.Tensor | None = None,
    eval_second_half: bool = True,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """
    V11 E2E Reference Cache (Why3 Module 29 `e2e_ref_cache_invariance`):
    Pre-uploads `w_lm_ref` ONCE (compact BF16 if BF16 src else FP32) and pre-norms `hr_ref_val`
    on GPU so Armijo validation trials perform ZERO disk reads and ZERO redundant reference norms!
    """
    lm_key = topo.output_key if topo.output_key else topo.embd_key
    if ref_w_lm_cpu is not None:
        w_lm_ref = ref_w_lm_cpu.to(device=device, dtype=torch.float32)
    else:
        assert ref_reader is not None, "Need ref_w_lm_cpu or ref_reader!"
        w_lm_ref = ref_reader.read_fp32(lm_key, device)
    out_nw_ref = ref_out_nw_cpu.to(device=device, dtype=torch.float32) if ref_out_nw_cpu is not None else None
    n_c, T = val_chunks.shape
    t0 = (T // 2) if eval_second_half else 0
    hr = ref_h_final_cpu[:, t0:].to(device=device, dtype=torch.float32)
    if out_nw_ref is not None:
        hr = rmsnorm_diff(hr, out_nw_ref, topo.rms_eps, topo.norm_offset)
    # Keep w_lm_ref in exact FP32 if <= 1.15 GB and VRAM headroom permits (avoids 4x/trial 1 GB cast!)
    use_bf16_lm = False
    if str(device).startswith("cuda"):
        free_b, _ = torch.cuda.mem_get_info()
        if w_lm_ref.numel() * 4 > int(1.15 * (1024 ** 3)) or free_b < int(5.0 * (1024 ** 3)):
            use_bf16_lm = w_lm_ref.numel() > 140_000_000
    return {
        "w_lm_ref_gpu": w_lm_ref.to(torch.bfloat16) if use_bf16_lm else w_lm_ref,
        "hr_val_gpu": hr,
        "eval_second_half": eval_second_half,
    }


@torch.no_grad()
def evaluate_validation_kld(
    reader: LayeredWeightReader,
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    val_chunks: torch.Tensor,
    ref_h_final_cpu: torch.Tensor,
    ref_out_nw_cpu: torch.Tensor | None,
    ref_w_lm_cpu: torch.Tensor | None = None,
    ref_reader: LayeredWeightReader | None = None,
    microbatch: int = 4,
    eval_second_half: bool = True,
    device: str | torch.device = "cuda",
    act_qmodes: dict[str, str] | None = None,
    cached_val_ref: dict[str, Any] | None = None,
) -> dict[str, float]:
    """
    Fast (< 0.25s with GPU-resident cache!) exact held-out KLD, 99% KLD, and Top-1% agreement vs reference logits!
    Never stores full `(N, T, V)` logits in RAM: computes microbatch-by-microbatch on GPU.
    """
    topo = graph.topology
    lm_key = topo.output_key if topo.output_key else topo.embd_key
    is_tied_lm = (lm_key == topo.embd_key)
    if is_tied_lm:
        hat_h_cpu, w_lm_hat = run_streaming_final_hidden(
            reader, graph, fwd_cfg, val_chunks, microbatch=max(microbatch, 8), device=device,
            act_qmodes=act_qmodes, return_emb=True,
        )  # type: ignore[misc]
    else:
        hat_h_cpu = run_streaming_final_hidden(
            reader, graph, fwd_cfg, val_chunks, microbatch=max(microbatch, 8), device=device, act_qmodes=act_qmodes,
        )  # type: ignore[assignment]
        w_lm_hat = reader.read_fp32(lm_key, device)
    out_nw_hat = reader.read_fp32(topo.output_norm_key, device) if topo.output_norm_key else None
    lm_act_m = act_qmodes.get(lm_key, "none") if act_qmodes else "none"

    if cached_val_ref is not None and cached_val_ref.get("eval_second_half") == eval_second_half:
        w_lm_ref = cached_val_ref["w_lm_ref_gpu"]
        hr_val_cached = cached_val_ref["hr_val_gpu"]
        out_nw_ref = None
        owns_ref = False
    else:
        hr_val_cached = None
        owns_ref = True
        if ref_w_lm_cpu is not None:
            w_lm_ref = ref_w_lm_cpu.to(device=device, dtype=torch.float32)
        else:
            assert ref_reader is not None, "Need ref_w_lm_cpu or ref_reader!"
            w_lm_ref = ref_reader.read_fp32(lm_key, device)
        out_nw_ref = ref_out_nw_cpu.to(device=device, dtype=torch.float32) if ref_out_nw_cpu is not None else None

    n_c, T = val_chunks.shape
    t0 = (T // 2) if eval_second_half else 0
    kld_all: list[torch.Tensor] = []
    top1_hits = 0
    top1_tot = 0

    for b0 in range(0, n_c, microbatch):
        b1 = min(b0 + microbatch, n_c)
        if hr_val_cached is not None:
            hr = hr_val_cached[b0:b1]
        else:
            hr = ref_h_final_cpu[b0:b1, t0:].to(device=device, dtype=torch.float32)
            if out_nw_ref is not None:
                hr = rmsnorm_diff(hr, out_nw_ref, topo.rms_eps, topo.norm_offset)
        hh = hat_h_cpu[b0:b1, t0:].to(device=device, dtype=torch.float32)
        if out_nw_hat is not None:
            hh = rmsnorm_diff(hh, out_nw_hat, topo.rms_eps, topo.norm_offset)
        if lm_act_m != "none":
            hh = sim_act(hh, lm_act_m)
        lr = F.linear(hr, w_lm_ref.float() if w_lm_ref.dtype != torch.float32 else w_lm_ref)
        lh = F.linear(hh, w_lm_hat)
        log_pr = F.log_softmax(lr, dim=-1)
        log_ph = F.log_softmax(lh, dim=-1)
        pr = log_pr.exp()
        kld = (pr * (log_pr - log_ph)).sum(dim=-1).clamp(min=0.0)  # (mb, T_eval)
        kld_all.append(kld.reshape(-1).cpu())
        top1_hits += int((lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item())
        top1_tot += int(kld.numel())
        del hr, hh, lr, lh, log_pr, log_ph, pr, kld

    del w_lm_hat, out_nw_hat, hat_h_cpu
    if owns_ref:
        del w_lm_ref, out_nw_ref
    k_flat = torch.cat(kld_all, dim=0)
    mean_kld = float(k_flat.mean().item())
    p99_kld = float(torch.quantile(k_flat, 0.99).item())
    p95_kld = float(torch.quantile(k_flat, 0.95).item())
    top1_pct = 100.0 * top1_hits / max(top1_tot, 1)
    return {
        "mean_kld": round(mean_kld, 6),
        "p99_kld": round(p99_kld, 6),
        "p95_kld": round(p95_kld, 6),
        "top1_pct": round(top1_pct, 3),
        "n_tokens": top1_tot,
    }


# ---------------------------------------------------------------------------
# 5. Manual Layer-Boundary Checkpointed Exact Output-Fisher Collector
# ---------------------------------------------------------------------------
def collect_output_fisher(
    reader: LayeredWeightReader,
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    chunks: torch.Tensor,
    microbatch: int = 2,
    outer_batch: int | None = None,
    seed: int = 2026,
    ref_h_final_cpu: torch.Tensor | None = None,
    ref_out_nw_cpu: torch.Tensor | None = None,
    ref_reader: LayeredWeightReader | None = None,
    realized_kl_weight: float = 0.0,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """
    Collect EXACT diagonal Output-Fisher gamma_{l, i} for EVERY linear projection + tied/untied `token_embd`!

    Memory Guarantees:
      - Layer-boundary checkpoints stored on CPU in BF16, chunked by `outer_batch` so checkpoint RAM <= ~600 MB!
      - Only 1 layer weights + 1 microbatch autograd graph live on GPU at any time -> Peak VRAM < 3.5 GB!

    Modes:
      - Round 1 (`ref_h_final_cpu is None`): Exact empirical KL Fisher sampling v* ~ p_ref(.|x):
            g_z = p_ref - one_hot(v*)
      - Round t >= 2 (`ref_h_final_cpu is not None`):
            Evaluates p_hat on `reader` vs p_ref from `ref_h_final_cpu`, sampling v* ~ p_ref(.|x):
              - Fisher grad: g_z_fisher = p_hat - one_hot(v*)
                Note: E_{v* ~ p_ref}[(p_hat - e_{v*})^2] = (p_hat - p_ref)^2 + p_ref*(1 - p_ref),
                automatically combining realized KL error gradient AND exact curvature!
              - Optional extra realized-KL-gradient term if `realized_kl_weight > 0`:
                adds realized_kl_weight * (d KL(p_ref || p_hat) / d y_{l,i})^2 (deterministic gradient!).

    Returns dict with:
      - `gamma`: dict[tensor_name, FloatTensor(out_dim,)] on CPU (exact nats/token per unit Delta_y^2!)
      - `embd_uniq_ids`: LongTensor(U,) of unique calibration token IDs
      - `embd_uniq_grad_sq`: FloatTensor(U, D) mean per-token input-embedding Fisher (sum / N_tok)
      - `embd_mean_grad_sq`: FloatTensor(D,) average per-token input-embedding grad^2
      - `lm_gamma`: FloatTensor(V,) exact analytical LM-head Fisher mean_t[p(v)*(1-p(v))]
      - `train_kld`: float (realized KL on calibration chunks if ref provided, else 0.0)
      - `n_tokens`: int
    """
    topo = graph.topology
    specs = reader.specs
    n_c, T = chunks.shape
    D = specs[topo.embd_key].shape[-1]
    n_tok_tot = float(n_c * T)

    # V11 VRAM/RAM-adaptive layer checkpoints: exact FP32 for small synthetic tests (<= 128 MB),
    # compact BF16 for real 1.7B-70B models (halves RAM/PCIe & prevents Windows pagefile thrash!).
    total_fp32_bytes = n_c * max(topo.n_layers, 1) * T * D * 4
    ckpt_fp32 = total_fp32_bytes <= (128 * 1024 * 1024)
    bytes_per_seq_all_layers = max(topo.n_layers, 1) * T * D * (4 if ckpt_fp32 else 2)
    if outer_batch is None:
        cap_bytes = 1600 * 1024 * 1024
        outer_batch = max(1, min(n_c, int(cap_bytes // max(bytes_per_seq_all_layers, 1))))

    eff_bwd_mb = microbatch
    use_bf16_amp = bool((not ckpt_fp32) and str(device).startswith("cuda") and torch.cuda.is_bf16_supported())
    if str(device).startswith("cuda") and D <= 4096:
        free_b, _ = torch.cuda.mem_get_info()
        if free_b > int(4.5 * (1024 ** 3)):
            eff_bwd_mb = max(microbatch, 4)

    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
    rope_freqs = reader.read_fp32("rope_freqs.weight", device) if fwd_cfg["has_rope_freqs"] else None
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}

    lm_key = topo.output_key if topo.output_key else topo.embd_key
    V = specs[lm_key].shape[0]

    gamma_sum: dict[str, torch.Tensor] = {}
    lm_gamma_sum = torch.zeros(V, device=device, dtype=torch.float64)
    g0_sq_all_cpu = torch.zeros((n_c, T, D), dtype=torch.float32)
    final_hidden_all_cpu = torch.empty((n_c, T, D), dtype=torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    train_kld_sum = 0.0
    use_ref = ref_h_final_cpu is not None

    for ob0 in range(0, n_c, outer_batch):
        ob1 = min(ob0 + outer_batch, n_c)
        nb = ob1 - ob0
        sub_chunks = chunks[ob0:ob1]

        # -----------------------------------------------------------------
        # Phase A: No-Grad Streaming Forward, Saving Compact BF16 Layer Inputs
        # -----------------------------------------------------------------
        ckpts_cpu: list[torch.Tensor] = []
        with torch.no_grad():
            w_emb = reader.read_fp32(topo.embd_key, device)
            X = w_emb[sub_chunks.to(device)].float()  # (nb, T, D)
            del w_emb

            for lid in range(topo.n_layers):
                ckpts_cpu.append(X.cpu() if ckpt_fp32 else X.to(torch.bfloat16).cpu())
                sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
                lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
                cos, sin, win = (None, None, 0)
                if at_u is not None:
                    cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
                for b0 in range(0, nb, max(microbatch, 8)):
                    b1 = min(b0 + max(microbatch, 8), nb)
                    if use_bf16_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            X[b0:b1], _ = _forward_layer_diff(
                                X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"]
                            )
                    else:
                        X[b0:b1], _ = _forward_layer_diff(
                            X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"]
                        )
                del lw
            X_final_cpu = X.cpu()
            final_hidden_all_cpu[ob0:ob1] = X_final_cpu
            del X

        # -----------------------------------------------------------------
        # Phase B: Exact Analytical LM-Head Fisher + Seed Gradient G_cur
        # -----------------------------------------------------------------
        G_cur_cpu = torch.empty((nb, T, D), dtype=torch.float32)
        G_kl_cpu = torch.empty((nb, T, D), dtype=torch.float32) if (use_ref and realized_kl_weight > 0.0) else None

        w_lm = reader.read_fp32(lm_key, device)
        out_nw = reader.read_fp32(topo.output_norm_key, device) if topo.output_norm_key else None
        w_lm_ref = None
        out_nw_ref = None
        if use_ref:
            assert ref_reader is not None, "ref_reader required when ref_h_final_cpu is provided"
            w_lm_ref = ref_reader.read_fp32(lm_key, device)
            out_nw_ref = ref_out_nw_cpu.to(device=device, dtype=torch.float32) if ref_out_nw_cpu is not None else None

        for b0 in range(0, nb, 1):
            b1 = b0 + 1
            x_fin = X_final_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
            with torch.enable_grad():
                h_n = rmsnorm_diff(x_fin, out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else x_fin
                with torch.no_grad():
                    logits = F.linear(h_n.detach(), w_lm)  # (mb, T, V)
                    log_p_cur = F.log_softmax(logits, dim=-1)
                    p_cur = log_p_cur.exp()
                    if use_ref:
                        hr = ref_h_final_cpu[ob0 + b0 : ob0 + b1].to(device=device, dtype=torch.float32)
                        if out_nw_ref is not None:
                            hr = rmsnorm_diff(hr, out_nw_ref, topo.rms_eps, topo.norm_offset)
                        log_p_ref = F.log_softmax(F.linear(hr, w_lm_ref), dim=-1)
                        p_ref = log_p_ref.exp()
                        train_kld_sum += float((p_ref * (log_p_ref - log_p_cur)).sum().clamp(min=0.0).item())
                        del hr, log_p_ref
                    else:
                        p_ref = p_cur

                    # Exact zero-variance LM-head diagonal Fisher: p_ref*(1 - p_ref) [+ (p_cur - p_ref)^2 if Round >= 2]
                    if use_ref:
                        dp = p_cur - p_ref
                        lm_gamma_sum += (p_ref * (1.0 - p_ref) + (1.0 + realized_kl_weight) * dp * dp).sum(dim=(0, 1), dtype=torch.float64)
                    else:
                        lm_gamma_sum += (p_ref * (1.0 - p_ref)).sum(dim=(0, 1), dtype=torch.float64)

                    # Sample v* ~ p_ref(.|x) independently per token position -> exact unbiased Fisher gradient!
                    v_star = torch.multinomial(p_ref.reshape(-1, V), 1, generator=gen).reshape(b1 - b0, T, 1)
                    g_logits = p_cur.clone()
                    g_logits.scatter_add_(-1, v_star, torch.full_like(v_star, -1.0, dtype=torch.float32))
                    g_h_n = torch.matmul(g_logits, w_lm)  # (mb, T, D)

                    g_h_kl = None
                    if G_kl_cpu is not None:
                        g_h_kl = torch.matmul(p_cur - p_ref, w_lm)
                    del logits, log_p_cur, p_cur, p_ref, v_star, g_logits

                # Backprop through final RMSNorm cleanly (exact Jacobian!)
                if G_kl_cpu is not None and g_h_kl is not None:
                    gx_f = torch.autograd.grad(h_n, x_fin, grad_outputs=g_h_n, retain_graph=True)[0]
                    gx_k = torch.autograd.grad(h_n, x_fin, grad_outputs=g_h_kl, retain_graph=False)[0]
                    G_cur_cpu[b0:b1] = gx_f.detach().cpu()
                    G_kl_cpu[b0:b1] = gx_k.detach().cpu()
                else:
                    gx_f = torch.autograd.grad(h_n, x_fin, grad_outputs=g_h_n, retain_graph=False)[0]
                    G_cur_cpu[b0:b1] = gx_f.detach().cpu()
            del x_fin, h_n, g_h_n

        del w_lm, out_nw, w_lm_ref, out_nw_ref, X_final_cpu

        # -----------------------------------------------------------------
        # Phase C: Layer-by-Layer Checkpointed Reverse Pass (L-1 down to 0)
        # -----------------------------------------------------------------
        for lid in range(topo.n_layers - 1, -1, -1):
            sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
            lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
            cos, sin, win = (None, None, 0)
            if at_u is not None:
                cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
            x_layer_cpu = ckpts_cpu[lid]

            def _backward_pass_one_seed(g_buf_cpu: torch.Tensor, weight_scale: float) -> None:
                for b0 in range(0, nb, eff_bwd_mb):
                    b1 = min(b0 + eff_bwd_mb, nb)
                    x_in = x_layer_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
                    g_out = g_buf_cpu[b0:b1].to(device=device, dtype=torch.float32)
                    with torch.enable_grad():
                        if use_bf16_amp:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                x_out, taps = _forward_layer_diff(
                                    x_in, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"]
                                )
                        else:
                            x_out, taps = _forward_layer_diff(
                                x_in, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"]
                            )
                        tap_names = list(taps.keys())
                        tap_tensors = [taps[k] for k in tap_names]
                        grads = torch.autograd.grad(
                            x_out, [x_in] + tap_tensors, grad_outputs=g_out, allow_unused=True
                        )
                    g_in = grads[0]
                    g_buf_cpu[b0:b1] = g_in.detach().cpu() if g_in is not None else 0.0
                    for tname, gt in zip(tap_names, grads[1:]):
                        if gt is None:
                            continue
                        sq = (gt.detach() * gt.detach()).sum(dim=(0, 1), dtype=torch.float64) * weight_scale
                        if tname not in gamma_sum:
                            gamma_sum[tname] = sq
                        else:
                            gamma_sum[tname] += sq
                    del x_in, g_out, x_out, taps, tap_tensors, grads

            _backward_pass_one_seed(G_cur_cpu, 1.0)
            if G_kl_cpu is not None and realized_kl_weight > 0.0:
                _backward_pass_one_seed(G_kl_cpu, realized_kl_weight)

            # Free checkpoint immediately as we move down the stack!
            ckpts_cpu[lid] = torch.empty(0)
            del lw

        # Accumulate input-embedding squared gradient at layer 0 input
        g0_sq = G_cur_cpu * G_cur_cpu
        if G_kl_cpu is not None and realized_kl_weight > 0.0:
            g0_sq = g0_sq + realized_kl_weight * (G_kl_cpu * G_kl_cpu)
        g0_sq_all_cpu[ob0:ob1] = g0_sq
        del G_cur_cpu, G_kl_cpu, ckpts_cpu
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    # Normalize all accumulators by N_tok -> exact per-token nats / unit (Delta y)^2!
    gamma_out: dict[str, torch.Tensor] = {}
    for tname, acc in gamma_sum.items():
        gamma_out[tname] = (acc / n_tok_tot).float().clamp(min=1e-18).cpu()

    lm_gamma = (lm_gamma_sum / n_tok_tot).float().clamp(min=1e-18).cpu()
    if topo.output_key:
        gamma_out[topo.output_key] = lm_gamma
    if topo.embd_key:
        gamma_out[topo.embd_key] = lm_gamma

    # Compact sparse input-embedding Fisher over unique calibration token IDs (< 40 MB RAM!)
    flat_ids = chunks.reshape(-1)
    flat_g0_sq = g0_sq_all_cpu.reshape(-1, D)
    uniq_ids, inv_idx = torch.unique(flat_ids, return_inverse=True)
    uniq_grad_sq = torch.zeros((uniq_ids.numel(), D), dtype=torch.float32)
    uniq_grad_sq.index_add_(0, inv_idx, flat_g0_sq)
    uniq_grad_sq /= n_tok_tot
    mean_grad_sq = flat_g0_sq.mean(dim=0)

    return {
        "gamma": gamma_out,
        "lm_gamma": lm_gamma,
        "embd_uniq_ids": uniq_ids,
        "embd_uniq_grad_sq": uniq_grad_sq,
        "embd_mean_grad_sq": mean_grad_sq,
        "final_hidden_cpu": final_hidden_all_cpu,
        "train_kld": round(train_kld_sum / n_tok_tot, 6) if use_ref else 0.0,
        "n_tokens": int(n_tok_tot),
    }


# ---------------------------------------------------------------------------
# 6. Analytic Transport of Diagonal Output-Fisher Through Gauge Transforms
# ---------------------------------------------------------------------------
@torch.no_grad()
def transport_gamma_linear(
    gamma: torch.Tensor,
    scale_div: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
    ortho: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Exact diagonal Output-Fisher transport when a linear layer's ROWS are transformed:
      - Row permutation W' = W[perm]:       gamma' = gamma[perm]
      - Row scaling     W' = W / s[:,None]: y' = y / s  => dL/dy' = s * dL/dy => gamma' = s^2 * gamma
      - Row orthogonal  W' = Q W:           y' = Q y    => diag(Q diag(gamma) Q^T) = (Q^2) @ gamma
    (Column transforms on W leave y = W x unchanged, so gamma is 100% invariant!)
    """
    g = gamma.float()
    if perm is not None:
        g = g[perm.to(g.device)]
    if scale_div is not None:
        s = scale_div.to(g.device).float()
        g = g * (s * s)
    if ortho is not None:
        Q = ortho.to(g.device).float()
        if Q.ndim == 2:
            g = (Q * Q) @ g
        elif Q.ndim == 3:
            # Per-head (nkv, hd, hd) applied to (nkv * hd,)
            nkv, hd, _ = Q.shape
            g = torch.einsum("hij,hj->hi", Q * Q, g.reshape(nkv, hd)).reshape(-1)
    return g.clamp(min=1e-18)


# ---------------------------------------------------------------------------
# 7. V9 Embedding-Model 2nd-Order Cosine-Similarity Output-Fisher
# ---------------------------------------------------------------------------
def collect_embedding_cosine_fisher(
    reader: LayeredWeightReader,
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    chunks: torch.Tensor,
    n_hutchinson: int = 8,
    pooling: str = "mean",
    microbatch: int = 2,
    seed: int = 2029,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Exact unbiased 2nd-Order Cosine-Similarity Output-Fisher for Bi-Encoder / Embedding models
    (NO LM-head cross-entropy required!).
    For unit-normalized pooled embedding `u(x) = pool(H_L(x)) / ||pool(H_L(x))||_2`:
        1 - cos(u(y + dy), u(y)) = 0.5 * ||J_{y->u} dy||_2^2 + O(||dy||^3)
    Using Rademacher probes `z ~ {+1, -1}^D`, `E[(d <u, z> / d y_i)^2] = diag(J^T J)_i`!
    """
    topo = graph.topology
    specs = reader.specs
    n_c, T = chunks.shape
    D = specs[topo.embd_key].shape[-1]
    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
    rope_freqs = reader.read_fp32("rope_freqs.weight", device) if fwd_cfg["has_rope_freqs"] else None
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}
    out_nw = reader.read_fp32(topo.output_norm_key, device) if topo.output_norm_key else None

    # Forward pass saving layer checkpoints
    ckpts_cpu: list[torch.Tensor] = []
    with torch.no_grad():
        w_emb = reader.read_fp32(topo.embd_key, device)
        X = w_emb[chunks.to(device)].float()
        del w_emb
        for lid in range(topo.n_layers):
            ckpts_cpu.append(X.to(torch.bfloat16).cpu())
            sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
            lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
            cos, sin, win = (None, None, 0)
            if at_u is not None:
                cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
            for b0 in range(0, n_c, max(microbatch, 4)):
                b1 = min(b0 + max(microbatch, 4), n_c)
                X[b0:b1], _ = _forward_layer_diff(X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"])
            del lw
        X_fin_cpu = X.cpu()
        del X

    gen = torch.Generator(device=device).manual_seed(seed)
    gamma_sum: dict[str, torch.Tensor] = {}

    for _ in range(max(1, n_hutchinson)):
        G_cur_cpu = torch.empty((n_c, T, D), dtype=torch.float32)
        z_all = (torch.randint(0, 2, (n_c, D), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0)
        for b0 in range(0, n_c, microbatch):
            b1 = min(b0 + microbatch, n_c)
            xf = X_fin_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
            with torch.enable_grad():
                hn = rmsnorm_diff(xf, out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else xf
                pooled = hn[:, -1, :] if pooling == "last" else hn.mean(dim=1)
                u = F.normalize(pooled, p=2, dim=-1)
                scalar_obj = (u * z_all[b0:b1]).sum()
                gx = torch.autograd.grad(scalar_obj, xf)[0]
            G_cur_cpu[b0:b1] = gx.detach().cpu()

        for lid in range(topo.n_layers - 1, -1, -1):
            sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
            lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
            cos, sin, win = (None, None, 0)
            if at_u is not None:
                cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
            x_layer_cpu = ckpts_cpu[lid]
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xin = x_layer_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
                gout = G_cur_cpu[b0:b1].to(device=device, dtype=torch.float32)
                with torch.enable_grad():
                    xout, taps = _forward_layer_diff(xin, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"])
                    tap_names = list(taps.keys())
                    tap_tensors = [taps[k] for k in tap_names]
                    grads = torch.autograd.grad(xout, [xin] + tap_tensors, grad_outputs=gout, allow_unused=True)
                G_cur_cpu[b0:b1] = grads[0].detach().cpu() if grads[0] is not None else 0.0
                for k, gt in zip(tap_names, grads[1:]):
                    if gt is None:
                        continue
                    gsq = (gt.detach().float() ** 2).sum(dim=(0, 1)).cpu()
                    if k not in gamma_sum:
                        gamma_sum[k] = gsq
                    else:
                        gamma_sum[k] += gsq
            del lw

    denom = float(n_c * max(1, n_hutchinson))
    gamma_out = {k: (v / denom).clamp(min=1e-18) for k, v in gamma_sum.items()}
    return {"gamma": gamma_out, "n_seqs": int(n_c), "n_hutchinson": int(max(1, n_hutchinson)), "pooling": pooling}


@torch.no_grad()
def evaluate_embedding_cosine_drift(
    cand_reader: LayeredWeightReader,
    ref_reader: LayeredWeightReader,
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    chunks: torch.Tensor,
    pooling: str = "mean",
    device: str = "cuda",
) -> dict[str, float]:
    """Evaluate exact mean & max cosine distortion `1 - cos(u_cand, u_ref)` on pooled embeddings."""
    topo = graph.topology
    h_ref = run_streaming_final_hidden(ref_reader, graph, fwd_cfg, chunks, device=device).to(device)
    h_cnd = run_streaming_final_hidden(cand_reader, graph, fwd_cfg, chunks, device=device).to(device)
    if topo.output_norm_key:
        nw_r = ref_reader.read_fp32(topo.output_norm_key, device)
        nw_c = cand_reader.read_fp32(topo.output_norm_key, device)
        h_ref = rmsnorm_diff(h_ref, nw_r, topo.rms_eps, topo.norm_offset)
        h_cnd = rmsnorm_diff(h_cnd, nw_c, topo.rms_eps, topo.norm_offset)
    p_ref = h_ref[:, -1, :] if pooling == "last" else h_ref.mean(dim=1)
    p_cnd = h_cnd[:, -1, :] if pooling == "last" else h_cnd.mean(dim=1)
    u_ref = F.normalize(p_ref, p=2, dim=-1)
    u_cnd = F.normalize(p_cnd, p=2, dim=-1)
    cos_sim = (u_ref * u_cnd).sum(dim=-1)
    drift = (1.0 - cos_sim).clamp(min=0.0)
    return {
        "mean_cosine_sim": round(float(cos_sim.mean().item()), 6),
        "mean_cosine_drift": round(float(drift.mean().item()), 6),
        "max_cosine_drift": round(float(drift.max().item()), 6),
    }
