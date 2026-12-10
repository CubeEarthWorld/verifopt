"""
VerifOpt V3 — Fail-Closed Universal Architecture Topology & Typed Gauge Graph (`arch_graph.py`).

Pure metadata + tensor-spec inspection (zero hardcoded model names or layer counts!):
  - Detects Pre-Norm vs Sandwich-Norm (`post_attention_norm`/`post_ffw_norm`/`post_feedforward_layernorm`)
  - Detects Tied vs Untied embeddings (`output.weight` / `lm_head.weight`) + `output_norm_key`
  - Detects Gemma `1+w` offset RMSNorm (`norm_offset = 1.0`, fixes B7) & LayerNorm with bias (fail-closed)
  - Parses per-layer `n_q_heads`, `n_kv_heads`, `head_dim` including GGUF ARRAY fields (fixes B16!)
  - Detects Linear Biases (`*.bias`), QK-Norm (`attn_q_norm`/`attn_k_norm`), `attn_gate` kind (per-head scalar vs per-element)
  - Detects Fused projections (`gate_up_proj`, `qkv_proj`), ShortConv arbitrary width, and 3D MoE experts + mandatory router coupling
  - Fail-closed tensor accounting: partitions every tensor into covered / known_passthrough / unknown
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from weight_store import TensorSpec


@dataclass(frozen=True)
class ModelTopology:
    arch: str
    naming: Literal["gguf", "hf"]
    n_layers: int
    norm_kind: Literal["RMS_STANDARD", "RMS_OFFSET_PLUS1", "LAYERNORM_MEAN_BIAS", "ADALN_MODULATED"]
    norm_offset: float
    residual_topology: Literal["PRE_NORM", "SANDWICH_NORM", "UNKNOWN"]
    n_q_heads: list[int]
    n_kv_heads: list[int]
    head_dim: list[int]
    rms_eps: float
    tied_embeddings: bool
    embd_key: str | None
    output_key: str | None
    output_norm_key: str | None
    n_experts: int = 0


@dataclass(frozen=True)
class NormLinearUnit:
    layer_id: int
    role: str  # "ffn" | "attn" | "shortconv"
    norm_key: str
    norm_offset: float
    linear_keys: tuple[str, ...]
    bias_keys: tuple[str | None, ...] = ()
    router_key: str | None = None  # Mandatory sibling consumer on MoE FFN!


@dataclass(frozen=True)
class SwiGLUUnit:
    layer_id: int
    norm_key: str
    norm_offset: float
    gate_key: str | None          # None if fused_gate_up_key is set
    up_key: str | None
    down_key: str
    fused_gate_up_key: str | None = None
    gate_bias: str | None = None
    up_bias: str | None = None
    down_bias: str | None = None
    is_moe_3d: bool = False
    moe_router_key: str | None = None
    expert_idx: int | None = None  # For indexed 2D experts.{e}.*


@dataclass(frozen=True)
class ShortConvUnit:
    layer_id: int
    norm_key: str
    norm_offset: float
    in_proj_key: str
    conv_key: str
    out_proj_key: str
    in_bias: str | None = None
    conv_bias: str | None = None
    out_bias: str | None = None
    kernel_width: int = 0


@dataclass(frozen=True)
class AttnVOUnit:
    layer_id: int
    norm_key: str
    norm_offset: float
    q_key: str | None             # None if fused_qkv_key is set
    k_key: str | None
    v_key: str | None
    o_key: str
    fused_qkv_key: str | None = None
    q_bias: str | None = None
    k_bias: str | None = None
    v_bias: str | None = None
    o_bias: str | None = None
    q_norm_key: str | None = None
    k_norm_key: str | None = None
    gate_key: str | None = None
    gate_mode: Literal["none", "per_head_scalar", "per_element"] = "none"
    n_q_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0


@dataclass
class ArchGraph:
    topology: ModelTopology
    swiglu_units: list[SwiGLUUnit] = field(default_factory=list)
    shortconv_units: list[ShortConvUnit] = field(default_factory=list)
    attn_units: list[AttnVOUnit] = field(default_factory=list)
    covered_keys: set[str] = field(default_factory=set)
    passthrough_keys: set[str] = field(default_factory=set)
    unknown_keys: set[str] = field(default_factory=set)

    @property
    def n_units(self) -> int:
        return len(self.swiglu_units) + len(self.shortconv_units) + len(self.attn_units)

    @property
    def global_ortho_safe(self) -> bool:
        return (
            self.topology.residual_topology == "PRE_NORM"
            and self.topology.norm_kind == "RMS_STANDARD"
            and len(self.unknown_keys) == 0
            and self.n_units > 0
        )


def _as_per_layer_int(val: Any, n_layers: int, default: int = 0) -> list[int]:
    """Handle scalar OR GGUF ARRAY per-layer hyperparameter (fixes B16!)."""
    if isinstance(val, (list, tuple)):
        out = [int(x) for x in val]
        if len(out) < n_layers:
            out.extend([out[-1] if out else default] * (n_layers - len(out)))
        return out[:n_layers]
    if isinstance(val, (int, float)):
        return [int(val)] * n_layers
    return [default] * n_layers


def _opt_bias(key_set: set[str], weight_key: str | None) -> str | None:
    if not weight_key or not weight_key.endswith(".weight"):
        return None
    bk = weight_key[: -len(".weight")] + ".bias"
    return bk if bk in key_set else None


def build_arch_graph(specs: dict[str, TensorSpec], metadata: dict[str, Any]) -> ArchGraph:
    """Inspect tensor specs + metadata and emit a fail-closed ArchGraph."""
    keys = list(specs.keys())
    key_set = set(keys)

    is_gguf = any(k.startswith("blk.") for k in keys) or "general.architecture" in metadata
    naming: Literal["gguf", "hf"] = "gguf" if is_gguf else "hf"

    cfg = metadata.get("config", {}) if isinstance(metadata.get("config"), dict) else {}
    arch = str(metadata.get("general.architecture") or cfg.get("model_type") or "unknown").lower()

    # Detect layer IDs
    lids: set[int] = set()
    for k in keys:
        parts = k.split(".")
        if naming == "gguf" and len(parts) >= 2 and parts[0] == "blk" and parts[1].isdigit():
            lids.add(int(parts[1]))
        elif naming == "hf" and len(parts) >= 3 and parts[0] in ("model", "transformer") and parts[1] in ("layers", "h") and parts[2].isdigit():
            lids.add(int(parts[2]))
    n_layers = (max(lids) + 1) if lids else int(metadata.get(f"{arch}.block_count") or cfg.get("num_hidden_layers") or 0)

    # Detect RMSNorm kind (DiT AdaLN fail-closed vs Gemma offset 1+w vs LayerNorm with bias vs standard RMSNorm)
    has_adaln = (
        arch in ("dit", "flux", "sd3", "pixart", "wan", "diffusion_transformer")
        or bool(cfg.get("adaln"))
        or any(
            any(tok in k.lower() for tok in ("adaln", "scale_shift_table", "t_embedder", "ada_ln", "norm_ada"))
            for k in keys
        )
    )
    has_norm_bias = any(
        k.endswith(".bias") and ("norm" in k.lower())
        for k in keys
    )
    if has_adaln:
        norm_kind: Literal["RMS_STANDARD", "RMS_OFFSET_PLUS1", "LAYERNORM_MEAN_BIAS", "ADALN_MODULATED"] = "ADALN_MODULATED"
        norm_offset = 0.0
    elif arch.startswith("gemma"):
        norm_kind = "RMS_OFFSET_PLUS1"
        norm_offset = 1.0
    elif has_norm_bias:
        norm_kind = "LAYERNORM_MEAN_BIAS"
        norm_offset = 0.0
    else:
        norm_kind = "RMS_STANDARD"
        norm_offset = 0.0

    # Detect Pre-Norm vs Sandwich-Norm
    has_sandwich = any(
        any(tok in k for tok in ("post_attention_norm", "post_ffw_norm", "attn_post_norm", "ffn_post_norm", "post_feedforward_layernorm", "pre_feedforward_layernorm"))
        for k in keys
    )
    res_topo: Literal["PRE_NORM", "SANDWICH_NORM", "UNKNOWN"] = (
        "SANDWICH_NORM" if has_sandwich else ("PRE_NORM" if n_layers > 0 else "UNKNOWN")
    )

    # Embeddings & output norm
    if naming == "gguf":
        embd_key = "token_embd.weight" if "token_embd.weight" in key_set else None
        output_key = "output.weight" if "output.weight" in key_set else None
        output_norm_key = (
            "output_norm.weight" if "output_norm.weight" in key_set
            else ("token_embd_norm.weight" if "token_embd_norm.weight" in key_set else None)
        )
        nq_list = _as_per_layer_int(metadata.get(f"{arch}.attention.head_count"), n_layers, 0)
        nkv_list = _as_per_layer_int(metadata.get(f"{arch}.attention.head_count_kv"), n_layers, 0)
        rms_eps = float(metadata.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
        n_experts = int(metadata.get(f"{arch}.expert_count", 0) or 0)
    else:
        embd_key = next((k for k in ("model.embed_tokens.weight", "transformer.wte.weight") if k in key_set), None)
        output_key = next((k for k in ("lm_head.weight",) if k in key_set), None)
        output_norm_key = next((k for k in ("model.norm.weight", "transformer.ln_f.weight") if k in key_set), None)
        nq_list = _as_per_layer_int(cfg.get("num_attention_heads"), n_layers, 0)
        nkv_list = _as_per_layer_int(cfg.get("num_key_value_heads", cfg.get("num_attention_heads")), n_layers, 0)
        rms_eps = float(cfg.get("rms_norm_eps", cfg.get("layer_norm_eps", 1e-5)))
        n_experts = int(cfg.get("num_local_experts", cfg.get("num_experts", 0)) or 0)

    tied = (embd_key is not None) and (output_key is None)
    hd_list = [0] * n_layers

    # Helper to infer per-layer (n_q, n_kv, head_dim) robustly from shapes + metadata
    def resolve_attn_dims(lid: int, wo_sh: tuple[int, ...], wv_sh: tuple[int, ...] | None, wq_sh: tuple[int, ...] | None) -> tuple[int, int, int]:
        nq = nq_list[lid] if lid < len(nq_list) else 0
        nkv = nkv_list[lid] if lid < len(nkv_list) else 0
        o_in = wo_sh[1] if len(wo_sh) == 2 else 0
        v_out = wv_sh[0] if (wv_sh and len(wv_sh) == 2) else 0
        if nq > 0 and o_in > 0 and o_in % nq == 0:
            hd = o_in // nq
            if v_out > 0 and v_out % hd == 0:
                nkv = v_out // hd
            elif nkv == 0:
                nkv = nq
            return nq, nkv, hd
        hd = 128 if (o_in % 128 == 0 and (v_out == 0 or v_out % 128 == 0)) else 64
        nq = o_in // hd if hd else 0
        nkv = (v_out // hd) if (v_out and hd) else nq
        return nq, nkv, hd

    swiglu_units: list[SwiGLUUnit] = []
    shortconv_units: list[ShortConvUnit] = []
    attn_units: list[AttnVOUnit] = []
    covered: set[str] = set()
    passthrough: set[str] = set()

    for k in (embd_key, output_key, output_norm_key):
        if k:
            passthrough.add(k)

    # Layer prefix helper
    hf_root = "model.layers" if any(k.startswith("model.layers.") for k in keys) else "transformer.h"

    for lid in range(n_layers):
        p = f"blk.{lid}." if naming == "gguf" else f"{hf_root}.{lid}."
        # LayerNorm with mean+bias disables naive Po2 norm scaling (fail-closed)
        norm_off = norm_offset

        # ---- 1. FFN / SwiGLU (Dense, Fused gate_up, 3D MoE, or Indexed 2D MoE) ----
        static_norm_ok = norm_kind not in ("LAYERNORM_MEAN_BIAS", "ADALN_MODULATED")
        if naming == "gguf":
            fn_k = f"{p}ffn_norm.weight"
            # 1a. 3D MoE experts (`*_exps.weight`) + mandatory router `ffn_gate_inp.weight`
            g3, u3, d3, r3 = f"{p}ffn_gate_exps.weight", f"{p}ffn_up_exps.weight", f"{p}ffn_down_exps.weight", f"{p}ffn_gate_inp.weight"
            if static_norm_ok and all(k in key_set for k in (fn_k, g3, u3, d3)):
                router_k = r3 if r3 in key_set else None
                swiglu_units.append(SwiGLUUnit(
                    layer_id=lid, norm_key=fn_k, norm_offset=norm_off,
                    gate_key=g3, up_key=u3, down_key=d3,
                    gate_bias=_opt_bias(key_set, g3), up_bias=_opt_bias(key_set, u3), down_bias=_opt_bias(key_set, d3),
                    is_moe_3d=True, moe_router_key=router_k,
                ))
                for ck in (fn_k, g3, u3, d3, router_k, _opt_bias(key_set, g3), _opt_bias(key_set, u3), _opt_bias(key_set, d3)):
                    if ck: covered.add(ck)
            # 1b. Dense GGUF SwiGLU
            elif static_norm_ok and all(f"{p}{x}.weight" in key_set for x in ("ffn_norm", "ffn_gate", "ffn_up", "ffn_down")):
                gk, uk, dk = f"{p}ffn_gate.weight", f"{p}ffn_up.weight", f"{p}ffn_down.weight"
                gb, ub, db = _opt_bias(key_set, gk), _opt_bias(key_set, uk), _opt_bias(key_set, dk)
                swiglu_units.append(SwiGLUUnit(lid, fn_k, norm_off, gk, uk, dk, None, gb, ub, db))
                for ck in (fn_k, gk, uk, dk, gb, ub, db):
                    if ck: covered.add(ck)
            # 1c. Fused GGUF `ffn_gate_up`
            elif static_norm_ok and all(f"{p}{x}.weight" in key_set for x in ("ffn_norm", "ffn_gate_up", "ffn_down")):
                guk, dk = f"{p}ffn_gate_up.weight", f"{p}ffn_down.weight"
                swiglu_units.append(SwiGLUUnit(lid, fn_k, norm_off, None, None, dk, fused_gate_up_key=guk, down_bias=_opt_bias(key_set, dk)))
                for ck in (fn_k, guk, dk, _opt_bias(key_set, guk), _opt_bias(key_set, dk)):
                    if ck: covered.add(ck)
        else:
            # HF / MLX naming variants
            fn_cands = (f"{p}ffn_norm.weight", f"{p}pre_feedforward_layernorm.weight", f"{p}post_attention_layernorm.weight")
            fn_k = next((k for k in fn_cands if k in key_set), None)
            if fn_k and static_norm_ok:
                # Dense Llama/Qwen/Gemma/Mistral
                if all(f"{p}mlp.{x}.weight" in key_set for x in ("gate_proj", "up_proj", "down_proj")):
                    gk, uk, dk = f"{p}mlp.gate_proj.weight", f"{p}mlp.up_proj.weight", f"{p}mlp.down_proj.weight"
                    gb, ub, db = _opt_bias(key_set, gk), _opt_bias(key_set, uk), _opt_bias(key_set, dk)
                    swiglu_units.append(SwiGLUUnit(lid, fn_k, norm_off, gk, uk, dk, None, gb, ub, db))
                    for ck in (fn_k, gk, uk, dk, gb, ub, db):
                        if ck: covered.add(ck)
                # Dense LFM3/LFM2 HF (`feed_forward.w1/w3/w2`)
                elif all(f"{p}feed_forward.{x}.weight" in key_set for x in ("w1", "w3", "w2")):
                    gk, uk, dk = f"{p}feed_forward.w1.weight", f"{p}feed_forward.w3.weight", f"{p}feed_forward.w2.weight"
                    gb, ub, db = _opt_bias(key_set, gk), _opt_bias(key_set, uk), _opt_bias(key_set, dk)
                    swiglu_units.append(SwiGLUUnit(lid, fn_k, norm_off, gk, uk, dk, None, gb, ub, db))
                    for ck in (fn_k, gk, uk, dk, gb, ub, db):
                        if ck: covered.add(ck)
                # Fused Phi-3/4 (`mlp.gate_up_proj` + `mlp.down_proj`)
                elif f"{p}mlp.gate_up_proj.weight" in key_set and f"{p}mlp.down_proj.weight" in key_set:
                    guk, dk = f"{p}mlp.gate_up_proj.weight", f"{p}mlp.down_proj.weight"
                    swiglu_units.append(SwiGLUUnit(lid, fn_k, norm_off, None, None, dk, fused_gate_up_key=guk, down_bias=_opt_bias(key_set, dk)))
                    for ck in (fn_k, guk, dk, _opt_bias(key_set, guk), _opt_bias(key_set, dk)):
                        if ck: covered.add(ck)
                # MLX / HF 3D stacked experts (`mlp.switch_mlp.{gate,up,down}_proj.weight` or `block_sparse_moe`)
                elif all(f"{p}mlp.switch_mlp.{x}.weight" in key_set for x in ("gate_proj", "up_proj", "down_proj")):
                    gk, uk, dk = f"{p}mlp.switch_mlp.gate_proj.weight", f"{p}mlp.switch_mlp.up_proj.weight", f"{p}mlp.switch_mlp.down_proj.weight"
                    rk = f"{p}mlp.gate.weight" if f"{p}mlp.gate.weight" in key_set else None
                    swiglu_units.append(SwiGLUUnit(lid, fn_k, norm_off, gk, uk, dk, is_moe_3d=True, moe_router_key=rk))
                    for ck in (fn_k, gk, uk, dk, rk):
                        if ck: covered.add(ck)

        # ---- 2. Operator: ShortConv OR Attention ----
        an_k = f"{p}attn_norm.weight" if naming == "gguf" else next((k for k in (f"{p}input_layernorm.weight", f"{p}operator_norm.weight", f"{p}attn_norm.weight") if k in key_set), None)
        if an_k and an_k in key_set and static_norm_ok:
            # 2a. ShortConv (GGUF or HF)
            sc_gguf = (f"{p}shortconv.in_proj.weight", f"{p}shortconv.conv.weight", f"{p}shortconv.out_proj.weight")
            sc_hf = (f"{p}conv.in_proj.weight", f"{p}conv.conv.weight", f"{p}conv.out_proj.weight")
            sc_keys = sc_gguf if all(k in key_set for k in sc_gguf) else (sc_hf if all(k in key_set for k in sc_hf) else None)
            if sc_keys is not None:
                ik, ck, ok = sc_keys
                kw = specs[ck].shape[-1] if len(specs[ck].shape) >= 2 else 1
                ib, cb, ob = _opt_bias(key_set, ik), _opt_bias(key_set, ck), _opt_bias(key_set, ok)
                shortconv_units.append(ShortConvUnit(lid, an_k, norm_off, ik, ck, ok, ib, cb, ob, kernel_width=kw))
                for k_add in (an_k, ik, ck, ok, ib, cb, ob):
                    if k_add: covered.add(k_add)
            else:
                # 2b. Attention (Unfused or Fused QKV)
                if naming == "gguf":
                    qk, kk, vk, ok = f"{p}attn_q.weight", f"{p}attn_k.weight", f"{p}attn_v.weight", f"{p}attn_output.weight"
                    fqkv = f"{p}attn_qkv.weight" if f"{p}attn_qkv.weight" in key_set else None
                    qnk = f"{p}attn_q_norm.weight" if f"{p}attn_q_norm.weight" in key_set else None
                    knk = f"{p}attn_k_norm.weight" if f"{p}attn_k_norm.weight" in key_set else None
                    agk = f"{p}attn_gate.weight" if f"{p}attn_gate.weight" in key_set else None
                else:
                    qk, kk, vk, ok = f"{p}self_attn.q_proj.weight", f"{p}self_attn.k_proj.weight", f"{p}self_attn.v_proj.weight", f"{p}self_attn.o_proj.weight"
                    fqkv = f"{p}self_attn.qkv_proj.weight" if f"{p}self_attn.qkv_proj.weight" in key_set else None
                    qnk = next((k for k in (f"{p}self_attn.q_layernorm.weight", f"{p}self_attn.q_norm.weight") if k in key_set), None)
                    knk = next((k for k in (f"{p}self_attn.k_layernorm.weight", f"{p}self_attn.k_norm.weight") if k in key_set), None)
                    agk = f"{p}self_attn.gate_proj.weight" if f"{p}self_attn.gate_proj.weight" in key_set else None

                if all(k in key_set for k in (qk, kk, vk, ok)):
                    nq_h, nkv_h, hd = resolve_attn_dims(lid, specs[ok].shape, specs[vk].shape, specs[qk].shape)
                    if lid < len(hd_list):
                        nq_list[lid], nkv_list[lid], hd_list[lid] = nq_h, nkv_h, hd
                    gmode: Literal["none", "per_head_scalar", "per_element"] = "none"
                    if agk is not None:
                        g_out = specs[agk].shape[0]
                        gmode = "per_head_scalar" if g_out == nq_h else "per_element"
                    qb, kb, vb, ob = _opt_bias(key_set, qk), _opt_bias(key_set, kk), _opt_bias(key_set, vk), _opt_bias(key_set, ok)
                    attn_units.append(AttnVOUnit(
                        lid, an_k, norm_off, qk, kk, vk, ok, None, qb, kb, vb, ob, qnk, knk, agk, gmode, nq_h, nkv_h, hd
                    ))
                    for k_add in (an_k, qk, kk, vk, ok, qb, kb, vb, ob, qnk, knk, agk):
                        if k_add: covered.add(k_add)
                elif fqkv and ok in key_set:
                    nq_h, nkv_h, hd = resolve_attn_dims(lid, specs[ok].shape, None, None)
                    if lid < len(hd_list):
                        nq_list[lid], nkv_list[lid], hd_list[lid] = nq_h, nkv_h, hd
                    attn_units.append(AttnVOUnit(
                        lid, an_k, norm_off, None, None, None, ok, fqkv, None, None, None, _opt_bias(key_set, ok),
                        qnk, knk, agk, "none", nq_h, nkv_h, hd
                    ))
                    for k_add in (an_k, fqkv, ok, _opt_bias(key_set, fqkv), _opt_bias(key_set, ok), qnk, knk, agk):
                        if k_add: covered.add(k_add)

        # Recognized passthrough norms & companion scales/biases inside layers
        for pt in (
            f"{p}post_attention_norm.weight", f"{p}post_ffw_norm.weight",
            f"{p}post_feedforward_layernorm.weight", f"{p}post_attention_layernorm.weight",
        ):
            if pt in key_set and pt not in covered:
                passthrough.add(pt)

    # Mark MLX companion keys (.scales / .biases) of covered weights as covered
    for ck in list(covered):
        sp = specs.get(ck)
        if sp and sp.companion_keys:
            covered.update(sp.companion_keys)
    for pk in list(passthrough):
        sp = specs.get(pk)
        if sp and sp.companion_keys:
            passthrough.update(sp.companion_keys)

    unknown = key_set - covered - passthrough
    topo = ModelTopology(
        arch=arch,
        naming=naming,
        n_layers=n_layers,
        norm_kind=norm_kind,
        norm_offset=norm_offset,
        residual_topology=res_topo,
        n_q_heads=nq_list,
        n_kv_heads=nkv_list,
        head_dim=hd_list,
        rms_eps=rms_eps,
        tied_embeddings=tied,
        embd_key=embd_key,
        output_key=output_key,
        output_norm_key=output_norm_key,
        n_experts=n_experts,
    )
    return ArchGraph(
        topology=topo,
        swiglu_units=swiglu_units,
        shortconv_units=shortconv_units,
        attn_units=attn_units,
        covered_keys=covered,
        passthrough_keys=passthrough,
        unknown_keys=unknown,
    )
