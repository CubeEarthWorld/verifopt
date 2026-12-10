"""
VerifOpt V4 — Streaming GGUF/Safetensors-Native Exact Forward Runner,
Full-Hessian Collector, Cross-Layer QEP, and GGML Super-Block-Coupled Cholesky LDLQ.

Supports:
  - LFM3-1.7B (Sandwich-Norm, ShortConv width-7, QK-Norm, per-head attn_gate, SWA + partial RoPE rope_freqs, SwiGLU)
  - LFM2-2.6B-Exp (Pre-Norm, ShortConv width-3, QK-Norm, GQA + RoPE, SwiGLU, token_embd_norm)
  - Llama / Qwen / Mistral / Gemma (Pre-Norm/Sandwich, Gemma 1+w RMSNorm, linear biases, tied/untied lm_head)
  - Both unquantized BF16/F16 AND already-quantized GGUF inputs transparently via WeightStore!
"""
from __future__ import annotations

import ast
import math
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from arch_graph import ArchGraph, AttnVOUnit, ModelTopology, ShortConvUnit, SwiGLUUnit, build_arch_graph
from ggml_codec import (
    GGML_SPECS,
    dequantize_gpu,
    fit_locked_sb_grid,
    pack_ggml_blocks_gpu,
    pack_ggml_tensor,
    pack_locked_sb_codes,
    polish_sb_full_h_gpu,
    quantize_col_locked,
    quantize_slice_locked,
)
from weight_store import open_weight_store


# ---------------------------------------------------------------------------
# 1. Exact Tokenization via llama-tokenize.exe (Zero Vocab Mismatch!)
# ---------------------------------------------------------------------------
def tokenize_file_llama(
    model_path: str | Path,
    text_path: str | Path,
    llama_tokenize: str | Path = "tools/llama-cpp/llama-tokenize.exe",
    add_bos: bool = True,
) -> list[int]:
    """Tokenize `text_path` using the exact GGUF tokenizer via unmodified `llama-tokenize.exe` (LF-normalized)."""
    text_lf = Path(text_path).read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    cmd = [str(llama_tokenize), "-m", str(model_path), "--stdin", "--ids"]
    if not add_bos:
        cmd.append("--no-bos")
    res = subprocess.run(cmd, input=text_lf, capture_output=True, text=True, encoding="utf-8", check=True)
    # Find the Python list line `[...]` in stdout
    for line in reversed(res.stdout.splitlines()):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            return [int(x) for x in ast.literal_eval(s)]
    raise RuntimeError(f"Failed to parse token IDs from llama-tokenize stdout: {res.stdout[:200]}")


def make_calib_chunks(
    token_ids: list[int],
    n_seqs: int = 64,
    seq_len: int = 512,
    bos_id: int | None = None,
) -> torch.Tensor:
    """Slice flat token IDs into (n_seqs, seq_len) int64 tensor, optionally prepending BOS per chunk."""
    chunks: list[list[int]] = []
    if bos_id is not None:
        stride = seq_len - 1
        for i in range(n_seqs):
            s = i * stride
            if s + stride > len(token_ids):
                break
            chunk = [bos_id] + token_ids[s : s + stride]
            chunks.append(chunk)
    else:
        for i in range(n_seqs):
            s = i * seq_len
            if s + seq_len > len(token_ids):
                break
            chunks.append(token_ids[s : s + seq_len])
    assert len(chunks) > 0, f"Not enough tokens ({len(token_ids)}) for seq_len={seq_len}"
    return torch.tensor(chunks, dtype=torch.long)


# ---------------------------------------------------------------------------
# 2. Exact Streaming Layer-by-Layer Forward Primitives
# ---------------------------------------------------------------------------
@torch.no_grad()
def rmsnorm_exact(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5, offset: float = 0.0) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = (w.float() + offset) if offset != 0.0 else w.float()
    return (xf * r) * wf


@torch.no_grad()
def build_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    freq_base: float,
    rope_freqs: torch.Tensor | None = None,
    device: str | torch.device = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (cos, sin) of shape (1, 1, seq_len, head_dim // 2) in FP32."""
    half = head_dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float64)
    inv_freq = 1.0 / (float(freq_base) ** (2.0 * idx / float(head_dim)))
    if rope_freqs is not None:
        rf = rope_freqs.to(device=device, dtype=torch.float64).reshape(-1)[:half]
        # llama.cpp ggml_rope_ext: theta_i = base^(-2i/d) / rope_freqs[i]; >=1e20 means NoPE (0 angle)
        inv_freq = torch.where(rf.abs() >= 1e20, torch.zeros_like(inv_freq), inv_freq / rf.clamp(min=1e-30))
    pos = torch.arange(seq_len, device=device, dtype=torch.float64)
    angles = torch.outer(pos, inv_freq)  # (seq_len, half)
    cos = torch.cos(angles).float().view(1, 1, seq_len, half)
    sin = torch.sin(angles).float().view(1, 1, seq_len, half)
    return cos, sin


@torch.no_grad()
def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    neox: bool = True,
) -> torch.Tensor:
    """Apply rotary position embedding to x: (B, n_heads, T, head_dim)."""
    hd = x.shape[-1]
    if neox:
        x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        return torch.cat([y1, y2], dim=-1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack([y1, y2], dim=-1).flatten(-2)


def extract_forward_config(meta: dict[str, Any], topo: ModelTopology, specs: dict[str, Any]) -> dict[str, Any]:
    """Extract RoPE, SWA, ShortConv, and Sandwich-Norm parameters cleanly from GGUF/HF metadata."""
    arch = topo.arch
    cfg = meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}
    freq_base = float(meta.get(f"{arch}.rope.freq_base") or cfg.get("rope_theta") or 10000.0)
    freq_base_swa = float(meta.get(f"{arch}.rope.freq_base_swa") or freq_base)
    swa_window = int(meta.get(f"{arch}.attention.sliding_window") or cfg.get("sliding_window") or 0)
    raw_pat = meta.get(f"{arch}.attention.sliding_window_pattern")
    if isinstance(raw_pat, (list, tuple)) and len(raw_pat) >= topo.n_layers:
        swa_pattern = [bool(v) for v in raw_pat[: topo.n_layers]]
    else:
        swa_pattern = [False] * topo.n_layers

    # In llama.cpp, lfm2/lfm3/qwen/gemma/mistral/phi use NeoX (half-split) RoPE; llama uses interleaved unless noted
    rope_neox = arch not in ("llama",)
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    add_bos = meta.get("tokenizer.ggml.add_bos_token")
    if add_bos is None:
        add_bos = bos_id is not None and arch != "lfm3"
    has_rope_freqs = "rope_freqs.weight" in specs
    return {
        "arch": arch,
        "freq_base": freq_base,
        "freq_base_swa": freq_base_swa,
        "swa_window": swa_window,
        "swa_pattern": swa_pattern,
        "rope_neox": rope_neox,
        "bos_id": int(bos_id) if bos_id is not None else None,
        "add_bos": bool(add_bos),
        "has_rope_freqs": has_rope_freqs,
    }


def _opt_post_norm_key(specs: dict[str, Any], naming: str, lid: int, kind: str) -> str | None:
    if naming == "gguf":
        cands = (
            (f"blk.{lid}.post_attention_norm.weight", f"blk.{lid}.attn_post_norm.weight")
            if kind == "op"
            else (f"blk.{lid}.post_ffw_norm.weight", f"blk.{lid}.ffn_post_norm.weight")
        )
    else:
        if kind == "op":
            # In HF Pre-Norm (Llama/Qwen/Mistral/Phi), `post_attention_layernorm` is the FFN pre-norm!
            # It is ONLY a true Sandwich post-attention norm when a separate FFN pre/post norm exists (Gemma-2/3).
            is_hf_sandwich = (
                f"model.layers.{lid}.pre_feedforward_layernorm.weight" in specs
                or f"model.layers.{lid}.post_feedforward_layernorm.weight" in specs
                or f"model.layers.{lid}.ffn_norm.weight" in specs
            )
            cands = (f"model.layers.{lid}.post_attention_layernorm.weight",) if is_hf_sandwich else ()
        else:
            cands = (f"model.layers.{lid}.post_feedforward_layernorm.weight",)
    return next((k for k in cands if k in specs), None)


@torch.no_grad()
def run_shortconv_op(
    x_norm: torch.Tensor,
    w_in: torch.Tensor,
    w_conv: torch.Tensor,
    w_out: torch.Tensor | None,
    b_in: torch.Tensor | None = None,
    b_conv: torch.Tensor | None = None,
    b_out: torch.Tensor | None = None,
    split_order: str = "BCX",
    flip_conv: bool = False,
    act_in_mode: str = "none",
    act_out_mode: str = "none",
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """
    Exact ShortConv forward on `x_norm: (B, T, D)`.
    Returns (out: (B, T, D), out_proj_input: (B, T, D)).
    """
    B, T, D = x_norm.shape
    xin = x_norm.float()
    if act_in_mode != "none":
        from coupled_ldlq_q8k import sim_act
        xin = sim_act(xin, act_in_mode)
    proj = F.linear(xin, w_in.float(), b_in.float() if b_in is not None else None)
    c0, c1, c2 = proj.chunk(3, dim=-1)
    if split_order == "BCX":
        b_t, c_t, x_t = c0, c1, c2
    elif split_order == "CBX":
        c_t, b_t, x_t = c0, c1, c2
    elif split_order == "BXC":
        b_t, x_t, c_t = c0, c1, c2
    else:
        x_t, b_t, c_t = c0, c1, c2

    bx = (b_t * x_t).transpose(1, 2)  # (B, D, T)
    wc = w_conv.float()
    if flip_conv:
        wc = torch.flip(wc, dims=[-1])
    k = wc.shape[-1]
    bx_pad = F.pad(bx, (k - 1, 0))
    co = F.conv1d(bx_pad, wc.unsqueeze(1), bias=b_conv.float() if b_conv is not None else None, groups=D)
    y_in = (c_t * co.transpose(1, 2)).contiguous()  # (B, T, D)
    if w_out is None:
        return None, y_in
    y_in_q = y_in
    if act_out_mode != "none":
        from coupled_ldlq_q8k import sim_act
        y_in_q = sim_act(y_in, act_out_mode)
    out = F.linear(y_in_q, w_out.float(), b_out.float() if b_out is not None else None)
    return out, y_in


@torch.no_grad()
def run_attn_op(
    x_norm: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor | None,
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
    act_q_mode: str = "none",
    act_k_mode: str = "none",
    act_v_mode: str = "none",
    act_gate_mode: str = "none",
    act_o_mode: str = "none",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact GQA + QK-Norm + RoPE + optional SWA + optional attn_gate forward on `x_norm: (B, T, D)`.
    Returns (out: (B, T, D), o_proj_input: (B, T, nq*hd)).
    """
    B, T, _ = x_norm.shape
    xf = x_norm.float()
    if act_q_mode != "none" or act_k_mode != "none" or act_v_mode != "none" or act_gate_mode != "none" or act_o_mode != "none":
        from coupled_ldlq_q8k import sim_act
        xq = sim_act(xf, act_q_mode) if act_q_mode != "none" else xf
        xk = xq if act_k_mode == act_q_mode else (sim_act(xf, act_k_mode) if act_k_mode != "none" else xf)
        xv = xq if act_v_mode == act_q_mode else (xk if act_v_mode == act_k_mode else (sim_act(xf, act_v_mode) if act_v_mode != "none" else xf))
    else:
        xq = xk = xv = xf
    q = F.linear(xq, wq.float(), bq.float() if bq is not None else None).reshape(B, T, nq, hd)
    k = F.linear(xk, wk.float(), bk.float() if bk is not None else None).reshape(B, T, nkv, hd)
    v = F.linear(xv, wv.float(), bv.float() if bv is not None else None).reshape(B, T, nkv, hd)

    if qn is not None:
        q = rmsnorm_exact(q, qn, eps, norm_offset)
    if kn is not None:
        k = rmsnorm_exact(k, kn, eps, norm_offset)

    q = apply_rope(q.transpose(1, 2), cos, sin, neox=neox)  # (B, nq, T, hd)
    k = apply_rope(k.transpose(1, 2), cos, sin, neox=neox)  # (B, nkv, T, hd)
    v = v.transpose(1, 2)  # (B, nkv, T, hd)

    grp = nq // max(nkv, 1)
    if grp > 1:
        k = k.repeat_interleave(grp, dim=1)
        v = v.repeat_interleave(grp, dim=1)

    if swa_window > 0 and swa_window < T:
        idx = torch.arange(T, device=x_norm.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # q_pos - k_pos
        mask = (diff >= 0) & (diff < swa_window)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    attn_out = attn_out.transpose(1, 2).contiguous()  # (B, T, nq, hd)
    if wg is not None:
        xg = xf
        if act_gate_mode != "none":
            from coupled_ldlq_q8k import sim_act
            xg = sim_act(xf, act_gate_mode)
        gate = torch.sigmoid(F.linear(xg, wg.float()))
        if gate_mode == "per_head_scalar":
            attn_out = attn_out * gate.unsqueeze(-1)
        else:
            attn_out = attn_out * gate.reshape(B, T, nq, hd)

    o_in = attn_out.reshape(B, T, nq * hd)
    if wo is None:
        return None, o_in
    o_in_q = o_in
    if act_o_mode != "none":
        from coupled_ldlq_q8k import sim_act
        o_in_q = sim_act(o_in, act_o_mode)
    out = F.linear(o_in_q, wo.float(), bo.float() if bo is not None else None)
    return out, o_in


@torch.no_grad()
def run_swiglu_op(
    x_norm: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
    b_down: torch.Tensor | None = None,
    act_gate_mode: str = "none",
    act_up_mode: str = "none",
    act_down_mode: str = "none",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact SwiGLU forward on `x_norm: (B, T, D)`. Returns (out, down_proj_input)."""
    xf = x_norm.float()
    if act_gate_mode != "none" or act_up_mode != "none" or act_down_mode != "none":
        from coupled_ldlq_q8k import sim_act
        xg = sim_act(xf, act_gate_mode) if act_gate_mode != "none" else xf
        xu = xg if act_up_mode == act_gate_mode else (sim_act(xf, act_up_mode) if act_up_mode != "none" else xf)
    else:
        xg = xu = xf
    g = F.linear(xg, w_gate.float(), b_gate.float() if b_gate is not None else None)
    u = F.linear(xu, w_up.float(), b_up.float() if b_up is not None else None)
    d_in = F.silu(g) * u
    d_in_q = d_in
    if act_down_mode != "none":
        from coupled_ldlq_q8k import sim_act
        d_in_q = sim_act(d_in, act_down_mode)
    out = F.linear(d_in_q, w_down.float(), b_down.float() if b_down is not None else None)
    return out, d_in


def _get_layer_rope_and_swa(
    lid: int,
    seq_len: int,
    hd: int,
    fwd_cfg: dict[str, Any],
    rope_freqs: torch.Tensor | None,
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]],
    device: str | torch.device,
    swa_true_is_swa: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Resolve exact per-layer RoPE (cos, sin) and sliding window for layer `lid`."""
    pat_val = fwd_cfg["swa_pattern"][lid] if lid < len(fwd_cfg["swa_pattern"]) else False
    is_swa = (pat_val if swa_true_is_swa else (not pat_val)) if fwd_cfg["swa_window"] > 0 else False
    key = (is_swa, hd)
    if key not in rope_cache:
        base = fwd_cfg["freq_base_swa"] if is_swa else fwd_cfg["freq_base"]
        # In LFM3: SWA layers use standard full RoPE with freq_base_swa; global layers use rope_freqs.weight (partial RoPE)!
        rf = None if is_swa else rope_freqs
        rope_cache[key] = build_rope_cos_sin(seq_len, hd, base, rope_freqs=rf, device=device)
    cos, sin = rope_cache[key]
    win = fwd_cfg["swa_window"] if is_swa else 0
    return cos, sin, win


@torch.no_grad()
def evaluate_streaming_ppl(
    model_path: str | Path,
    token_ids: list[int],
    n_chunks: int = 4,
    ctx_len: int = 512,
    microbatch: int = 4,
    device: str = "cuda",
    split_order: str = "BCX",
    flip_conv: bool = False,
    swa_true_is_swa: bool = True,
    rope_freqs_on_swa: bool = False,
    post_norm_inside_res: bool = True,
) -> dict[str, Any]:
    """
    Streaming layer-by-layer perplexity & greedy top-1 evaluator (zero full-model VRAM!).
    Matches llama-perplexity.exe evaluation protocol (evaluates second half of each `ctx_len` chunk).
    """
    with open_weight_store(model_path) as store:
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        fwd_cfg = extract_forward_config(meta, topo, specs)

        # llama-perplexity splits token_ids directly into contiguous ctx_len chunks,
        # prepending BOS at chunk[0] for chunks >= 1 when tokenizer.ggml.add_bos_token is true.
        bos_id = fwd_cfg["bos_id"] if fwd_cfg.get("add_bos", False) else None
        chunks = []
        for ci in range(n_chunks):
            s = ci * ctx_len
            if s + ctx_len > len(token_ids):
                break
            ch = list(token_ids[s : s + ctx_len])
            if bos_id is not None and ci > 0:
                ch[0] = bos_id
            chunks.append(ch)
        inp = torch.tensor(chunks, dtype=torch.long)  # (N_c, T)
        n_c, T = inp.shape

        # Embed tokens (FP32 residual stream matches llama.cpp FP32 residual precision!)
        w_emb = store.read_tensor_fp32(topo.embd_key, device=device)
        X = w_emb[inp.to(device)].float()  # (N_c, T, D)
        del w_emb

        rope_freqs = store.read_tensor_fp32("rope_freqs.weight", device=device) if fwd_cfg["has_rope_freqs"] else None
        rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}

        sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
        at_by_l = {u.layer_id: u for u in graph.attn_units}
        sw_by_l = {u.layer_id: u for u in graph.swiglu_units}

        for lid in range(topo.n_layers):
            # 1. Operator (ShortConv or Attention)
            if lid in sc_by_l:
                u = sc_by_l[lid]
                nw = store.read_tensor_fp32(u.norm_key, device=device)
                wi = store.read_tensor_fp32(u.in_proj_key, device=device)
                wc = store.read_tensor_fp32(u.conv_key, device=device)
                wo = store.read_tensor_fp32(u.out_proj_key, device=device)
                bi = store.read_tensor_fp32(u.in_bias, device=device) if u.in_bias else None
                bc = store.read_tensor_fp32(u.conv_bias, device=device) if u.conv_bias else None
                bo = store.read_tensor_fp32(u.out_bias, device=device) if u.out_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, u.norm_offset)
                    op_out, _ = run_shortconv_op(xn, wi, wc, wo, bi, bc, bo, split_order=split_order, flip_conv=flip_conv)
                    if pn_w is not None:
                        if post_norm_inside_res:
                            X[b0:b1] = xm + rmsnorm_exact(op_out, pn_w, topo.rms_eps, u.norm_offset)
                        else:
                            X[b0:b1] = rmsnorm_exact(xm + op_out, pn_w, topo.rms_eps, u.norm_offset)
                    else:
                        X[b0:b1] = xm + op_out
                del nw, wi, wc, wo, bi, bc, bo, pn_w
            elif lid in at_by_l:
                u = at_by_l[lid]
                nw = store.read_tensor_fp32(u.norm_key, device=device)
                if u.fused_qkv_key:
                    qkv = store.read_tensor_fp32(u.fused_qkv_key, device=device)
                    qd, kvd = u.n_q_heads * u.head_dim, u.n_kv_heads * u.head_dim
                    wq, wk, wv = qkv[:qd], qkv[qd : qd + kvd], qkv[qd + kvd :]
                else:
                    wq = store.read_tensor_fp32(u.q_key, device=device)
                    wk = store.read_tensor_fp32(u.k_key, device=device)
                    wv = store.read_tensor_fp32(u.v_key, device=device)
                wo = store.read_tensor_fp32(u.o_key, device=device)
                qn = store.read_tensor_fp32(u.q_norm_key, device=device) if u.q_norm_key else None
                kn = store.read_tensor_fp32(u.k_norm_key, device=device) if u.k_norm_key else None
                wg = store.read_tensor_fp32(u.gate_key, device=device) if u.gate_key else None
                bq = store.read_tensor_fp32(u.q_bias, device=device) if u.q_bias else None
                bk = store.read_tensor_fp32(u.k_bias, device=device) if u.k_bias else None
                bv = store.read_tensor_fp32(u.v_bias, device=device) if u.v_bias else None
                bo = store.read_tensor_fp32(u.o_bias, device=device) if u.o_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None

                pat_val = fwd_cfg["swa_pattern"][lid] if lid < len(fwd_cfg["swa_pattern"]) else False
                is_swa = (pat_val if swa_true_is_swa else (not pat_val)) if fwd_cfg["swa_window"] > 0 else False
                rkey = (is_swa, u.head_dim)
                if rkey not in rope_cache:
                    base = fwd_cfg["freq_base_swa"] if is_swa else fwd_cfg["freq_base"]
                    rf = rope_freqs if (rope_freqs_on_swa or not is_swa) else None
                    rope_cache[rkey] = build_rope_cos_sin(T, u.head_dim, base, rope_freqs=rf, device=device)
                cos, sin = rope_cache[rkey]
                win = fwd_cfg["swa_window"] if is_swa else 0

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, u.norm_offset)
                    op_out, _ = run_attn_op(
                        xn, wq, wk, wv, wo, u.n_q_heads, u.n_kv_heads, u.head_dim,
                        cos, sin, eps=topo.rms_eps, norm_offset=u.norm_offset,
                        qn=qn, kn=kn, wg=wg, gate_mode=u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                    )
                    if pn_w is not None:
                        if post_norm_inside_res:
                            X[b0:b1] = xm + rmsnorm_exact(op_out, pn_w, topo.rms_eps, u.norm_offset)
                        else:
                            X[b0:b1] = rmsnorm_exact(xm + op_out, pn_w, topo.rms_eps, u.norm_offset)
                    else:
                        X[b0:b1] = xm + op_out
                del nw, wq, wk, wv, wo, qn, kn, wg, bq, bk, bv, bo, pn_w

            # 2. FFN (SwiGLU)
            if lid in sw_by_l:
                u = sw_by_l[lid]
                nw = store.read_tensor_fp32(u.norm_key, device=device)
                if u.fused_gate_up_key:
                    gu = store.read_tensor_fp32(u.fused_gate_up_key, device=device)
                    h_sz = gu.shape[0] // 2
                    wg_f, wu_f = gu[:h_sz], gu[h_sz:]
                else:
                    wg_f = store.read_tensor_fp32(u.gate_key, device=device)
                    wu_f = store.read_tensor_fp32(u.up_key, device=device)
                wd_f = store.read_tensor_fp32(u.down_key, device=device)
                bg = store.read_tensor_fp32(u.gate_bias, device=device) if u.gate_bias else None
                bu = store.read_tensor_fp32(u.up_bias, device=device) if u.up_bias else None
                bd = store.read_tensor_fp32(u.down_bias, device=device) if u.down_bias else None
                pn_k = _opt_post_norm_key(specs, topo.naming, lid, "ffn")
                pn_w = store.read_tensor_fp32(pn_k, device=device) if pn_k else None

                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm = X[b0:b1].float()
                    xn = rmsnorm_exact(xm, nw, topo.rms_eps, u.norm_offset)
                    ff_out, _ = run_swiglu_op(xn, wg_f, wu_f, wd_f, bg, bu, bd)
                    if pn_w is not None:
                        if post_norm_inside_res:
                            X[b0:b1] = xm + rmsnorm_exact(ff_out, pn_w, topo.rms_eps, u.norm_offset)
                        else:
                            X[b0:b1] = rmsnorm_exact(xm + ff_out, pn_w, topo.rms_eps, u.norm_offset)
                    else:
                        X[b0:b1] = xm + ff_out
                del nw, wg_f, wu_f, wd_f, bg, bu, bd, pn_w

        # Final norm + LM head
        out_nw = store.read_tensor_fp32(topo.output_norm_key, device=device) if topo.output_norm_key else None
        lm_key = topo.output_key if topo.output_key else topo.embd_key
        w_lm = store.read_tensor_fp32(lm_key, device=device)

        first = T // 2  # llama-perplexity evaluates positions [T//2 .. T-2] predicting [T//2+1 .. T-1]
        cum_nll = 0.0
        cum_cnt = 0
        chunk_ppls = []
        top1_preds = []
        for ci in range(n_c):
            h_c = X[ci].float()
            if out_nw is not None:
                h_c = rmsnorm_exact(h_c, out_nw, topo.rms_eps, topo.norm_offset)
            # Only compute logits for evaluated slice [first .. T-2] to keep VRAM tiny!
            logits = F.linear(h_c[first : T - 1], w_lm)
            targets = inp[ci, first + 1 : T].to(device)
            nll = F.cross_entropy(logits, targets, reduction="sum").item()
            cum_nll += nll
            cum_cnt += int(targets.numel())
            chunk_ppls.append(round(math.exp(cum_nll / cum_cnt), 4))
            top1_preds.append(logits.argmax(dim=-1).cpu().tolist())
        del w_lm, out_nw
        return {
            "arch": topo.arch,
            "n_chunks": n_c,
            "chunk_ppls": chunk_ppls,
            "final_ppl": chunk_ppls[-1],
            "top1_preds": top1_preds,
        }


# ---------------------------------------------------------------------------
# 3. Cross-Layer QEP & GGML Super-Block-Coupled Cholesky LDLQ / 4D Block-LDLQ
# ---------------------------------------------------------------------------
@torch.no_grad()
def _hessian_quad_loss(
    w_orig: torch.Tensor,
    w_hat: torch.Tensor,
    H: torch.Tensor,
    row_weights: torch.Tensor | None = None,
) -> float:
    """Exact second-order quadratic loss tr(diag(row_weights) (W - W_hat) H (W - W_hat)^T)."""
    diff = (w_orig - w_hat).float()
    row_l = ((diff @ H.float()) * diff).sum(dim=-1)
    if row_weights is not None:
        return float((row_l * row_weights.to(device=row_l.device, dtype=torch.float32).reshape(-1)).sum().item())
    return float(row_l.sum().item())


@torch.no_grad()
def _hessian_row_losses(w_orig: torch.Tensor, w_hat: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    diff = (w_orig - w_hat).float()
    return ((diff @ H.float()) * diff).sum(dim=-1)


@torch.no_grad()
def _compute_cholesky_u_inv(H: torch.Tensor, damp_beta: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Compute numerically stable upper-triangular Cholesky factor U of H_lam^{-1} (U^T U = H_lam^{-1}).
    V11 uses Why3-proved `ReversedCholeskyExactIdentity` (J H J = L L^T -> U = J L^{-1} J):
    1x Cholesky + 1x TRSM instead of 3x O(F^3) factorizations, mathematically identical!
    """
    from fast_math_opt import reversed_cholesky_u_inv
    return reversed_cholesky_u_inv(H, damp_beta=damp_beta)


@torch.no_grad()
def apply_qep_target(
    w_orig: torch.Tensor,
    H_hat: torch.Tensor,
    C_qep: torch.Tensor,
    alpha_qep: float = 0.5,
    damp_beta: float = 0.02,
    max_rel_shift: float = 0.25,
    pre_sched: Any | None = None,
) -> tuple[torch.Tensor, bool]:
    """
    Closed-form Cross-Layer Quantization Error Propagation (QEP) target correction in fast normalized FP32:
      W_target = W_orig + alpha_qep * W_orig @ (Delta_X^T X_hat) @ (H_hat + lam I)^{-1}
    V11 Why3 Module 25b `qep_direct_solve_via_u`: when `pre_sched` is supplied for sibling projections
    (`attn_q/k/v/gate`, `ffn_gate/up`), computes `(W C) H^{-1} = ((W C_p) U^T) U` directly from cached
    upper-triangular `U` without redundant Cholesky factorization!
    """
    if alpha_qep <= 0.0:
        return w_orig, False
    dim = H_hat.shape[0]
    dev = w_orig.device
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        Hd = 0.5 * (H_hat.float() + H_hat.float().T)
        mean_d = float(Hd.diagonal().mean().clamp(min=1e-12).item())

        if pre_sched is not None and getattr(pre_sched, "U", None) is not None and pre_sched.U.shape[0] == dim:
            # Exact direct solve in permuted coordinates: U^T U = H_p_norm^{-1} (Why3 Module 25b!)
            cp = pre_sched.col_perm
            inv_cp = pre_sched.inv_col_perm
            U = pre_sched.U
            wc = (w_orig.float() @ (C_qep.float() / mean_d))[:, cp]
            dW = alpha_qep * ((wc @ U.T) @ U)[:, inv_cp]
            if not bool(torch.isfinite(dW).all().item()):
                return w_orig, False
        else:
            Hd_n = Hd / mean_d
            idx = torch.arange(dim, device=dev)
            Hd_n[idx, idx] += damp_beta
            L, info = torch.linalg.cholesky_ex(Hd_n)
            del Hd_n
            if int(info.item()) != 0:
                return w_orig, False
            # Exact associativity in strict FP32: (W @ C) @ H^{-1} = cholesky_solve((W @ C)^T, L)^T!
            if w_orig.shape[0] < dim:
                rhs_wc = (w_orig.float() @ (C_qep.float() / mean_d)).T.contiguous()
                sol_wc = torch.cholesky_solve(rhs_wc, L).T
                if not bool(torch.isfinite(sol_wc).all().item()):
                    return w_orig, False
                dW = alpha_qep * sol_wc
            else:
                rhs = (C_qep.float() / mean_d).T
                sol = torch.cholesky_solve(rhs, L).T
                if not bool(torch.isfinite(sol).all().item()):
                    return w_orig, False
                dW = alpha_qep * (w_orig.float() @ sol)

        rel = float(dW.norm().item() / (w_orig.float().norm().item() + 1e-12))
        if not math.isfinite(rel) or rel <= 0.0:
            return w_orig, False
        if rel > max_rel_shift:
            dW = dW * (max_rel_shift / rel)
        return w_orig.float() + dW, True
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def ldlq_quantize_and_pack_gpu(
    w_orig: torch.Tensor,
    H: torch.Tensor,
    qtype: str,
    w_target: torch.Tensor | None = None,
    damp_beta: float = 0.01,
    refine_iters: int = 2,
    precomputed_u: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    cd_sweeps: int = 0,
    row_weights: torch.Tensor | None = None,
) -> tuple[bytes, torch.Tensor, dict[str, Any]]:
    """
    GGML Super-Block-Coupled Cholesky LDLQ / 4D Block-LDLQ with Direct GPU Bit-Packing
    AND Mandatory Monotonicity Certification Gate!

    Outer blocks align cleanly to GGML super-blocks (B_outer = 256 for K/IQ and 8x32=256 batched for 32-elem types!):
      1. Lock super-block scales on compensated slice W_pre.
      2. Diffuse intra-superblock error column-by-column (or 4-column quads for IQ3_S) via fused cuBLAS addr_.
      3. Bit-exact GPU pack super-block S -> dequantize exact disk weights W_hat_S ->
         compute true disk error E_disk_S = (W_pre - W_hat_S) U_{S,S}^{-1}.
      4. Tensor-Core BLAS-3 outer-block diffusion onto remaining super-blocks S+1.. via E_disk_S @ U_{S,R}.
      5. Monotonicity Gate: certify tr((W_eval - W_hat_LDLQ) H (W_eval - W_hat_LDLQ)^T) <= RTN loss;
         auto-escalate dampening or fall back to GPU RTN if ever violated!

    Returns: (packed_bytes, w_hat_disk_fp32, stats_dict).
    """
    w_eval = w_target if w_target is not None else w_orig
    if qtype in ("bf16", "f16", "f32"):
        raw = pack_ggml_tensor(w_eval, qtype)
        w_hat = dequantize_gpu(raw, w_eval.shape, qtype, device=w_eval.device)
        return raw, w_hat, {"method": "passthrough", "h_loss_rtn": 0.0, "h_loss_ldlq": 0.0}

    spec = GGML_SPECS[qtype]
    B_native = spec.block_size
    w2d = w_eval.reshape(-1, w_eval.shape[-1]).float()
    O, I = w2d.shape
    assert I % B_native == 0, f"in_dim={I} not divisible by {qtype} block_size={B_native}"
    # Outer block = 256 when divisible (batches 8x32 blocks into 1 GPU call for 32-elem types!)
    B_outer = 256 if (I % 256 == 0) else B_native
    H_f = 0.5 * (H.float() + H.float().T)
    diag_H = H_f.diagonal().clamp(min=1e-12)

    # Huge embedding table (e.g. 128K x 2048): chunked GPU RTN is O(1) VRAM & near-lossless at Q6_K/Q5_K
    if O > 32768:
        raw_rtn = pack_ggml_tensor(w2d, qtype, imp=diag_H, refine_iters=refine_iters)
        w_rtn_d = dequantize_gpu(raw_rtn, (O, I), qtype, device=w2d.device)
        loss_rtn = _hessian_quad_loss(w2d, w_rtn_d, H_f)
        return raw_rtn, w_rtn_d, {"method": "gpu_rtn_large", "h_loss_rtn": loss_rtn, "h_loss_ldlq": loss_rtn, "beta": 0.0}

    # Baseline GPU RTN (with exact diagonal Hessian importance & super-block polish!)
    rtn_blocks = pack_ggml_blocks_gpu(w2d, qtype, imp=diag_H, refine_iters=refine_iters)
    w_rtn = dequantize_gpu(rtn_blocks.reshape(-1), (O, I), qtype, device=w2d.device)
    rw = row_weights.to(device=w2d.device, dtype=torch.float32).reshape(-1) if row_weights is not None else None
    row_loss_rtn = _hessian_row_losses(w2d, w_rtn, H_f)
    loss_rtn = float((row_loss_rtn * rw).sum().item()) if rw is not None else float(row_loss_rtn.sum().item())

    # Track per-row best across RTN and LDLQ+CD attempts (strictly dominates whole-matrix gate for ANY rw > 0!)
    best_raw_blocks = rtn_blocks
    best_w_hat = w_rtn
    best_row_loss = row_loss_rtn
    best_loss = loss_rtn
    best_method = "gpu_rtn_fallback"
    best_beta = 0.0

    n_outer = I // B_outer
    attempts: list[tuple[float, tuple[torch.Tensor, torch.Tensor, float] | None]] = [
        (damp_beta, precomputed_u),
        (max(damp_beta * 5.0, 0.10), None),
    ]
    for try_beta, pre_u in attempts:
        try:
            U, dead, beta_used = pre_u if pre_u is not None else _compute_cholesky_u_inv(H_f, damp_beta=try_beta)
        except RuntimeError:
            continue

        W = w2d.clone()
        if bool(dead.any().item()):
            W[:, dead] = 0.0

        packed_sbs: list[torch.Tensor] = []
        w_hat_sbs: list[torch.Tensor] = []
        eye_B = torch.eye(B_outer, device=w2d.device, dtype=torch.float32) if cd_sweeps > 0 else None

        for s in range(n_outer):
            c0 = s * B_outer
            c1 = c0 + B_outer
            W_pre = W[:, c0:c1].clone()
            U_SS = U[c0:c1, c0:c1]  # (B_outer, B_outer) upper triangular
            if cd_sweeps > 0:
                # Exact Cholesky Schur-complement metric: ||(W_pre - W_hat_S) U_SS^{-1}||_F^2
                # = tr((W_pre - W_hat_S) H_eff (W_pre - W_hat_S)^T), H_eff = U_SS^{-1} U_SS^{-T}!
                assert eye_B is not None
                U_inv = torch.linalg.solve_triangular(U_SS, eye_B, upper=True)
                H_eff = U_inv @ U_inv.T
                imp_s = H_eff.diagonal().clamp(min=1e-12)
            else:
                H_eff = None
                imp_s = diag_H[c0:c1]

            # Step 3a: Fit optimal importance-weighted locked super-block scales ONCE!
            grid = fit_locked_sb_grid(W_pre, qtype, imp_s, refine_iters=refine_iters)
            W_sb = W_pre.clone()

            # Step 3b: Intra-superblock error diffusion recording exact integer codes (ZERO scale drift!)
            if qtype == "iq3_s":
                g_tbl = grid["grid"]
                g_sq = grid["grid_sq"]
                db_all = grid["db"]
                n_quads = B_outer // 4
                idx_all = torch.empty((O, n_quads), device=w2d.device, dtype=torch.int32)
                neg_all = torch.empty((O, B_outer), device=w2d.device, dtype=torch.bool)
                for qk in range(n_quads):
                    j0 = qk * 4
                    j1 = j0 + 4
                    wq_cur = W_sb[:, j0:j1]
                    is_neg = wq_cur < 0
                    sgn = torch.where(is_neg, -1.0, 1.0)
                    aw = wq_cur.abs()
                    db_k = db_all[:, qk // 8].unsqueeze(1)
                    idx_g = (aw @ g_tbl.T - 0.5 * db_k * g_sq.unsqueeze(0)).argmax(dim=-1)
                    q_quad = db_k * g_tbl[idx_g] * sgn
                    idx_all[:, qk] = idx_g.to(torch.int32)
                    neg_all[:, j0:j1] = is_neg
                    U_rr = U_SS[j0:j1, j0:j1]
                    err_r = torch.linalg.solve_triangular(U_rr, wq_cur - q_quad, upper=True, left=False)
                    if j1 < B_outer:
                        W_sb[:, j1:].addmm_(err_r, U_SS[j0:j1, j1:], alpha=-1.0)
                blk_s = pack_locked_sb_codes(grid, idx_all, signs_neg=neg_all)
            elif qtype == "iq3_xxs":
                g_tbl = grid["grid"]
                g_sq = grid["grid_sq"]
                db_all = grid["db"]
                n_pairs = B_outer // 8
                idx_all = torch.empty((O, B_outer // 4), device=w2d.device, dtype=torch.int32)
                neg_all = torch.empty((O, B_outer), device=w2d.device, dtype=torch.bool)
                u_piv = (1.0 / U_SS.diagonal().pow(2).clamp(min=1e-24)).clamp(min=1e-12)
                for pair in range(n_pairs):
                    # Quad 0: free signs + 4x4 Cholesky diffusion onto Quad 1..rest
                    qk0 = pair * 2
                    j0, j1 = qk0 * 4, qk0 * 4 + 4
                    wq0 = W_sb[:, j0:j1]
                    neg0 = wq0 < 0.0
                    sgn0 = torch.where(neg0, -1.0, 1.0)
                    db_k = db_all[:, pair // 4].unsqueeze(1)
                    idx0 = (wq0.abs() @ g_tbl.T - 0.5 * db_k * g_sq.unsqueeze(0)).argmax(dim=-1)
                    q0 = db_k * g_tbl[idx0] * sgn0
                    idx_all[:, qk0] = idx0.to(torch.int32)
                    neg_all[:, j0:j1] = neg0
                    err0 = torch.linalg.solve_triangular(U_SS[j0:j1, j0:j1], wq0 - q0, upper=True, left=False)
                    W_sb[:, j1:].addmm_(err0, U_SS[j0:j1, j1:], alpha=-1.0)

                    # Quad 1: enforce exact even parity over the 8-elem pair (neg0 + neg1)
                    qk1 = qk0 + 1
                    k0, k1 = j1, j1 + 4
                    wq1 = W_sb[:, k0:k1]
                    neg1_raw = wq1 < 0.0
                    odd = ((neg0.sum(dim=-1) + neg1_raw.sum(dim=-1)) & 1) == 1
                    cost1 = u_piv[k0:k1].unsqueeze(0) * wq1.abs()
                    min_p1 = cost1.argmin(dim=-1, keepdim=True)
                    flip1 = torch.zeros_like(neg1_raw).scatter_(-1, min_p1, odd.unsqueeze(-1))
                    neg1 = neg1_raw ^ flip1
                    sgn1 = torch.where(neg1, -1.0, 1.0)
                    idx1 = ((wq1 * sgn1) @ g_tbl.T - 0.5 * db_k * g_sq.unsqueeze(0)).argmax(dim=-1)
                    q1 = db_k * g_tbl[idx1] * sgn1
                    idx_all[:, qk1] = idx1.to(torch.int32)
                    neg_all[:, k0:k1] = neg1
                    if k1 < B_outer:
                        err1 = torch.linalg.solve_triangular(U_SS[k0:k1, k0:k1], wq1 - q1, upper=True, left=False)
                        W_sb[:, k1:].addmm_(err1, U_SS[k0:k1, k1:], alpha=-1.0)
                blk_s = pack_locked_sb_codes(grid, idx_all, signs_neg=neg_all)
            else:
                # Vectorized 4-column mini-block LDLQ -> exact locked-grid code splice!
                step = 4 if (B_outer % 4 == 0) else 1
                codes_sb = torch.empty((O, B_outer), device=w2d.device, dtype=torch.int32)
                for j0 in range(0, B_outer, step):
                    j1 = j0 + step
                    w_blk = W_sb[:, j0:j1]
                    q_blk, c_blk = quantize_slice_locked(w_blk, grid, j0, j1, return_codes=True)
                    codes_sb[:, j0:j1] = c_blk
                    if j1 < B_outer:
                        er = torch.linalg.solve_triangular(U_SS[j0:j1, j0:j1], w_blk - q_blk, upper=True, left=False)
                        W_sb[:, j1:].addmm_(er, U_SS[j0:j1, j1:], alpha=-1.0)
                blk_s = pack_locked_sb_codes(grid, codes_sb)

            # Step 3c: V6 Full-H_eff Alternating Discrete Super-Block CD Polish + Exact disk dequant!
            if cd_sweeps > 0:
                assert H_eff is not None
                blk_s, w_hat_s = polish_sb_full_h_gpu(
                    blk_s, W_pre, H_eff, qtype, cd_sweeps=cd_sweeps
                )
            else:
                w_hat_s = dequantize_gpu(blk_s.reshape(-1), (O, B_outer), qtype, device=w2d.device)
            packed_sbs.append(blk_s)
            w_hat_sbs.append(w_hat_s)

            # Step 3d: Exact disk-coupled Tensor-Core outer-block diffusion onto remaining super-blocks!
            if c1 < I:
                E_disk = torch.linalg.solve_triangular(U_SS, W_pre - w_hat_s, upper=True, left=False)
                W[:, c1:].addmm_(E_disk, U[c0:c1, c1:], alpha=-1.0)

        w_hat_ldlq = torch.cat(w_hat_sbs, dim=1)
        raw_ldlq = torch.cat(packed_sbs, dim=1)  # (O, n_native_sb, ts)
        row_loss_ldlq = _hessian_row_losses(w2d, w_hat_ldlq, H_f)
        if cd_sweeps > 0:
            # Strict per-row best splice: guarantees EVERY row_r satisfies L_r(final) <= L_r(RTN)!
            better_row = torch.isfinite(row_loss_ldlq) & (row_loss_ldlq < best_row_loss)
            if bool(better_row.any().item()):
                best_row_loss = torch.where(better_row, row_loss_ldlq, best_row_loss)
                best_w_hat = torch.where(better_row.unsqueeze(-1), w_hat_ldlq, best_w_hat)
                best_raw_blocks = torch.where(better_row.view(O, 1, 1), raw_ldlq, best_raw_blocks)
                best_loss = float((best_row_loss * rw).sum().item()) if rw is not None else float(best_row_loss.sum().item())
                best_method = "ldlq_cd_4d" if qtype in ("iq3_s", "iq3_xxs") else "ldlq_cd_sb"
                best_beta = beta_used
                if float(better_row.float().mean().item()) > 0.90:
                    break
        else:
            loss_ldlq = float((row_loss_ldlq * rw).sum().item()) if rw is not None else float(row_loss_ldlq.sum().item())
            if math.isfinite(loss_ldlq) and loss_ldlq < best_loss:
                best_loss = loss_ldlq
                best_row_loss = row_loss_ldlq
                best_w_hat = w_hat_ldlq
                best_raw_blocks = raw_ldlq
                best_method = "ldlq_4d" if qtype in ("iq3_s", "iq3_xxs") else "ldlq_sb"
                best_beta = beta_used
                break  # Monotonicity certified on first try!

    raw_bytes = best_raw_blocks.reshape(-1).cpu().numpy().tobytes()
    return raw_bytes, best_w_hat.reshape(w_orig.shape), {
        "method": best_method,
        "beta": best_beta,
        "h_loss_rtn": loss_rtn,
        "h_loss_ldlq": best_loss,
        "gain_pct": round((best_loss - loss_rtn) / (loss_rtn + 1e-30) * 100.0, 2),
    }
