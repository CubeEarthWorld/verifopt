"""
VerifOpt V6 — Whole-Model Chain-Propagated Multi-Round Fixed-Point Engine (`chain_fixed_point.py`).

Implements the coupled L-layer fixed-point optimizer across rounds t = 1 .. T:
  1. `CandidateState`: In-memory packed GGML + FP32 norm/bias overlay with O(1) rollback (zero temp-GGUF thrashing).
  2. `run_chain_quant_pass`: Coupled forward chain 0 -> L-1 with QEP + Output-Fisher-weighted Cholesky LDLQ
     + V6 Full-H_SS Alternating Discrete Super-Block CD + optional closed-form ridge F32 `norm_w` alignment.
  3. `reallocate_mckp_with_fisher`: Dynamic Round-2 bit reallocation using post-quantization Output-Fisher Gamma^(2)
     AND exact measured Round-1 LDLQ+CD contraction ratios, strictly inside the same `target_bpw` & latency budget.
  4. `optimize_f32_norms_kl_distill`: End-to-end checkpointed KL-distillation over ONLY unquantized F32 norm vectors
     (~100K scalars = 0.004% of model params, zero quantization error, zero bytes/latency overhead, trust-region L2
     regularized + strictly gated on disjoint `calib_val` KLD!).
  5. `FixedPointController`: Strict monotonic held-out validation KLD gate (`kl_val[t] < kl_val[t-1]`,
     early-stopping at relative improvement < tol_rel, exact rollback on non-improvement).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from algebraic_fusion import absorb_prenorm_scale, transform_linear_bias
from arch_graph import ArchGraph, AttnVOUnit, ModelTopology, ShortConvUnit, SwiGLUUnit
from cayley_spin import apply_attn_vo_rotation, apply_rope_so2_qk
from coupled_ldlq_q8k import (
    CoupledMatrixSchedule,
    build_coupled_schedule,
    coupled_ldlq_quantize_and_pack_gpu,
    resolve_act_mode,
    sim_act,
)
from ggml_codec import GGML_SPECS, dequantize_gpu, pack_ggml_tensor
from hessian_ldlq import (
    _compute_cholesky_u_inv,
    _get_layer_rope_and_swa,
    _hessian_row_losses,
    _opt_post_norm_key,
    apply_qep_target,
    ldlq_quantize_and_pack_gpu,
    rmsnorm_exact,
    run_attn_op,
    run_shortconv_op,
    run_swiglu_op,
)
from mckp_planner import score_raw_items, solve_mckp_2d
from output_fisher import (
    LayeredWeightReader,
    _forward_layer_diff,
    _load_layer_weights,
    evaluate_validation_kld,
    rmsnorm_diff,
)
from spectral_bounds import (
    compute_attn_subblock_bound,
    compute_shortconv_subblock_bound,
    compute_swiglu_subblock_bound,
    rmsnorm_lipschitz_bound,
    spectral_norm_pair,
    spectral_norm_power_iter,
)
from weight_store import GGUFWeightStore, TensorSpec


def _transform_norm_po2(w: torch.Tensor, s: torch.Tensor, offset: float) -> torch.Tensor:
    return ((w + offset) / s) - offset if offset != 0.0 else (w / s)


def _solve_ridge_norm_align(
    u_hat: torch.Tensor,
    y_ref: torch.Tensor,
    gamma_0: torch.Tensor,
    norm_offset: float = 0.0,
    ridge_rel: float = 0.05,
    max_rel_delta: float = 0.12,
) -> tuple[torch.Tensor, bool, float]:
    """
    Closed-form ridge-regularized per-channel F32 RMSNorm gain alignment:
        min_g  sum_t || g * u_hat_t - y_ref_t ||_2^2 + lam * || g - g_0 ||_2^2
    where u_hat = RMSNorm_unit(x_hat) (normalized pre-gain activations) and y_ref = g_0 * RMSNorm_unit(x_ref).
    Accepts strictly iff weighted residual MSE improves on calibration tokens AND enforces trust-region clamp!
    Returns (gamma_new_stored, accepted, mse_delta_pct).
    """
    g0_eff = (gamma_0.float() + norm_offset) if norm_offset != 0.0 else gamma_0.float()
    u2 = (u_hat.float() * u_hat.float()).sum(dim=0, dtype=torch.float64)
    uy = (u_hat.float() * y_ref.float()).sum(dim=0, dtype=torch.float64)
    lam = ridge_rel * float(u2.mean().clamp(min=1e-12).item())
    g_star = ((uy + lam * g0_eff.double()) / (u2 + lam)).float()
    # Trust-region clamp around g0_eff prevents overfitting or destabilizing downstream norms
    max_d = max_rel_delta * g0_eff.abs().clamp(min=1e-3)
    g_new_eff = torch.clamp(g_star, g0_eff - max_d, g0_eff + max_d)

    err_before = float(((g0_eff * u_hat.float() - y_ref.float()) ** 2).sum().item())
    err_after = float(((g_new_eff * u_hat.float() - y_ref.float()) ** 2).sum().item())
    if not (math.isfinite(err_after) and err_after < err_before * 0.9999):
        return gamma_0, False, 0.0
    g_stored = (g_new_eff - norm_offset) if norm_offset != 0.0 else g_new_eff
    delta_pct = (err_after - err_before) / max(err_before, 1e-30) * 100.0
    return g_stored, True, delta_pct


# ---------------------------------------------------------------------------
# 1. In-Memory Candidate Model State (Zero Temp-GGUF Disk Thrashing!)
# ---------------------------------------------------------------------------
@dataclass
class CandidateState:
    alloc: dict[str, str]
    packed_overrides: dict[str, tuple[bytes, str]] = field(default_factory=dict)
    fp32_overrides: dict[str, torch.Tensor] = field(default_factory=dict)
    realized_kld_by_tensor: dict[str, float] = field(default_factory=dict)
    ldlq_gain_ratio_by_tensor: dict[str, float] = field(default_factory=dict)
    ldlq_stats: list[dict[str, Any]] = field(default_factory=list)
    tensor_spec_certs: dict[str, dict[str, float]] = field(default_factory=dict)
    layer_lipschitz_records: list[dict[str, Any]] = field(default_factory=list)
    e0_rms: float = 0.0
    e0_max: float = 0.0
    final_dh_rms: float = 0.0
    final_dh_max: float = 0.0
    final_h_rms: float = 1.0
    n_ldlq: int = 0
    n_rtn_fb: int = 0
    n_copy_written: int = 0
    val_metrics: dict[str, float] = field(default_factory=dict)
    sibling_comp_logs: list[dict[str, Any]] = field(default_factory=list)
    quad_perm_logs: list[dict[str, Any]] = field(default_factory=list)

    def shallow_clone(self) -> "CandidateState":
        return CandidateState(
            alloc=dict(self.alloc),
            packed_overrides=dict(self.packed_overrides),
            fp32_overrides={k: v.clone() for k, v in self.fp32_overrides.items()},
            realized_kld_by_tensor=dict(self.realized_kld_by_tensor),
            ldlq_gain_ratio_by_tensor=dict(self.ldlq_gain_ratio_by_tensor),
            ldlq_stats=list(self.ldlq_stats),
            tensor_spec_certs=copy.deepcopy(self.tensor_spec_certs),
            layer_lipschitz_records=copy.deepcopy(self.layer_lipschitz_records),
            e0_rms=self.e0_rms,
            e0_max=self.e0_max,
            final_dh_rms=self.final_dh_rms,
            final_dh_max=self.final_dh_max,
            final_h_rms=self.final_h_rms,
            n_ldlq=self.n_ldlq,
            n_rtn_fb=self.n_rtn_fb,
            n_copy_written=self.n_copy_written,
            val_metrics=dict(self.val_metrics),
            sibling_comp_logs=list(self.sibling_comp_logs),
            quad_perm_logs=list(self.quad_perm_logs),
        )

    def make_reader(self, store: GGUFWeightStore, specs: dict[str, TensorSpec]) -> LayeredWeightReader:
        return LayeredWeightReader(store, specs, self.packed_overrides, self.fp32_overrides)


# ---------------------------------------------------------------------------
# 2. Strict Monotonic Fixed-Point Acceptance Gate
# ---------------------------------------------------------------------------
class FixedPointController:
    """
    Certifies strict monotonic descent of held-out validation KLD across rounds t = 1..T:
      - Round 1 initializes incumbent.
      - Round t >= 2 commits STRICTLY iff `val_mean_kld < best_val_kld`!
      - Stops early when relative improvement `(best - cur) / best < tol_rel` or round rejected.
    """

    def __init__(self, tol_rel: float = 0.005):
        self.tol_rel = tol_rel
        self.best_state: CandidateState | None = None
        self.best_val_kld: float = float("inf")
        self.history: list[dict[str, Any]] = []

    def try_commit(
        self,
        round_idx: int,
        label: str,
        cand: CandidateState,
        extra: dict[str, Any] | None = None,
    ) -> tuple[bool, bool]:
        """
        Evaluate candidate against strict monotonic gate.
        Returns (accepted, should_stop_early).
        """
        cur_kld = float(cand.val_metrics["mean_kld"])
        if self.best_state is None:
            self.best_state = cand
            self.best_val_kld = cur_kld
            self.history.append({
                "round": round_idx,
                "stage": label,
                "accepted": True,
                "val_mean_kld": cur_kld,
                "val_p99_kld": cand.val_metrics.get("p99_kld"),
                "val_top1_pct": cand.val_metrics.get("top1_pct"),
                "rel_delta_pct": 0.0,
                **(extra or {}),
            })
            return True, False

        rel_imp = (self.best_val_kld - cur_kld) / max(self.best_val_kld, 1e-12)
        accepted = math.isfinite(cur_kld) and (cur_kld < self.best_val_kld)
        self.history.append({
            "round": round_idx,
            "stage": label,
            "accepted": accepted,
            "val_mean_kld": cur_kld,
            "val_p99_kld": cand.val_metrics.get("p99_kld"),
            "val_top1_pct": cand.val_metrics.get("top1_pct"),
            "prev_best_kld": self.best_val_kld,
            "rel_delta_pct": round(-rel_imp * 100.0, 3),
            **(extra or {}),
        })
        if accepted:
            self.best_state = cand
            self.best_val_kld = cur_kld
            return True, (rel_imp < self.tol_rel)
        return False, True


# ---------------------------------------------------------------------------
# 3. Coupled Forward Chain Quantizer (Full Round 1 OR Targeted Round t >= 2!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_chain_quant_pass(
    store: GGUFWeightStore,
    specs: dict[str, TensorSpec],
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    train_chunks: torch.Tensor,
    alloc: dict[str, str],
    gauge_manifests: dict[int, dict[str, Any]],
    gamma_by_tensor: dict[str, torch.Tensor],
    imp_final_ref: torch.Tensor,
    tensor_radii: dict[str, tuple[float, float]],
    lambda_by_l: list[float],
    H_final_ref: torch.Tensor | None = None,
    is_quant_input: bool = False,
    Q_global: torch.Tensor | None = None,
    gamma_out_new: torch.Tensor | None = None,
    alpha_qep: float = 0.5,
    damp_beta: float = 0.01,
    refine_iters: int = 3,
    cd_sweeps: int = 2,
    microbatch: int = 8,
    prev_state: CandidateState | None = None,
    target_tensors: set[str] | None = None,
    align_norms_ridge: bool = False,
    ridge_rel: float = 0.08,
    fair_eta: float = 0.0,
    fair_kappa_max: float = 2000.0,
    fair_hessian_logs: list[dict[str, Any]] | None = None,
    imp_fair_out: dict[str, torch.Tensor] | None = None,
    use_coupled_ldlq: bool = False,
    coupled_outer_iters: int = 2,
    coupled_outer_iters_lowbit: int = 3,
    coupled_clip_grid: tuple[float, ...] = (0.90, 0.95, 1.00),
    use_act_order: bool = True,
    act_quant_policy: str = "none",
    enable_sibling_comp: bool = False,
    enable_quad_perm: bool = False,
    progress_cb: Any | None = None,
    cancel_event: Any | None = None,
    device: str = "cuda",
) -> CandidateState:
    """
    Execute a coupled forward chain across all L layers (0 -> L-1):
      - If `prev_state is None` (Round 1): quantizes EVERY non-COPY tensor with QEP + Fisher-weighted LDLQ
        + V6 Full-H_SS Alternating Discrete Super-Block CD, plus live spectral-Lipschitz certification!
      - If `prev_state is not None` and `target_tensors is not None` (Round t >= 2):
        re-quantizes ONLY tensors in `target_tensors` (changed qtypes + top-K high-KLD tensors) while keeping
        all other tensors from `prev_state`, propagating the UPDATED quantized activations X_hat forward!
      - Optionally performs closed-form ridge-regularized F32 `norm_w` alignment (`post_*_norm` / `output_norm`).
    """
    topo = graph.topology
    n_c, T = train_chunks.shape
    n_tok_tot = float(n_c * T)
    use_bf16_fwd = bool(
        str(device).startswith("cuda")
        and (n_c * T * specs[topo.embd_key].shape[-1]) >= 2_000_000
        and torch.cuda.is_bf16_supported()
    )

    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}
    rope_freqs = store.read_tensor_fp32("rope_freqs.weight", device=device) if fwd_cfg["has_rope_freqs"] else None
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}

    if prev_state is not None:
        state = prev_state.shallow_clone()
        state.alloc = dict(alloc)
        state.layer_lipschitz_records = []
    else:
        state = CandidateState(alloc=dict(alloc))

    def _reg_h(H_mat: torch.Tensor, tag: str) -> torch.Tensor:
        if fair_eta <= 0.0:
            return H_mat
        from fair_calib import fair_regularize_hessian
        H_f, fdiag = fair_regularize_hessian(H_mat, eta=fair_eta, kappa_max=fair_kappa_max)
        if fair_hessian_logs is not None:
            fair_hessian_logs.append({"tag": tag, **fdiag})
        return H_f

    def is_copy_tensor(name: str) -> bool:
        return is_quant_input and specs[name].quant_scheme == alloc.get(name)

    def should_requant(name: str) -> bool:
        if is_copy_tensor(name):
            return False
        if prev_state is None or target_tensors is None:
            return True
        if name in target_tensors:
            return True
        # Always requant if qtype changed or not yet packed
        if name not in state.packed_overrides:
            return True
        return state.packed_overrides[name][1] != alloc[name]

    def _act_m(tname: str | None) -> str:
        if act_quant_policy == "none" or not tname:
            return "none"
        qt_t = alloc.get(tname, specs[tname].quant_scheme if tname in specs else None)
        return resolve_act_mode(qt_t, policy=act_quant_policy)

    def _sim_m(x: torch.Tensor, m: str) -> torch.Tensor:
        return sim_act(x, m) if m != "none" else x

    def quant_or_reuse(
        name: str,
        w_g: torch.Tensor,
        H_hat: torch.Tensor,
        C_qep: torch.Tensor,
        pre_u: tuple[torch.Tensor, torch.Tensor, float] | None = None,
        pre_sched: CoupledMatrixSchedule | None = None,
    ) -> tuple[torch.Tensor, tuple[float, float, float]]:
        if imp_fair_out is not None and H_hat.shape[0] == w_g.shape[1]:
            imp_fair_out[name] = H_hat.diagonal().detach().float().clamp(min=1e-12).cpu()
        qt = alloc[name]
        if is_copy_tensor(name):
            if name in state.packed_overrides:
                del state.packed_overrides[name]
            if prev_state is None:
                state.n_copy_written += 1
            s_orig = spectral_norm_power_iter(w_g, n_iters=6, block_k=2, seed=11, fast_bf16=use_bf16_fwd)
            state.tensor_spec_certs[name] = {
                "qtype": qt, "sigma_diff": 0.0, "sigma_orig": round(s_orig, 6),
                "sigma_hat": round(s_orig, 6), "eps_worst": 0.0, "eps_rms": 0.0,
            }
            state.realized_kld_by_tensor[name] = 0.0
            state.ldlq_gain_ratio_by_tensor[name] = 1.0
            return w_g, (0.0, s_orig, s_orig)

        rw = gamma_by_tensor.get(name)
        rw_dev = rw.to(device=device, dtype=torch.float32) if (rw is not None and rw.numel() == w_g.shape[0]) else None

        if not should_requant(name):
            raw_prev, qt_prev = state.packed_overrides[name]
            w_hat = dequantize_gpu(raw_prev, w_g.shape, qt_prev, device=device)
            # Re-measure realized KLD under updated H_hat & updated Gamma!
            row_l = _hessian_row_losses(w_g, w_hat, H_hat)
            kld_l = 0.5 * float((row_l * rw_dev).sum().item()) if rw_dev is not None else 0.5 * float(row_l.sum().item())
            state.realized_kld_by_tensor[name] = kld_l
            c = state.tensor_spec_certs.get(name)
            if c is not None:
                return w_hat, (c["sigma_diff"], c["sigma_orig"], c["sigma_hat"])
            s_diff, s_orig, s_hat = spectral_norm_pair(w_g, w_hat, n_iters=6, seed=13, fast_bf16=use_bf16_fwd)
            return w_hat, (s_diff, s_orig, s_hat)

        w_tgt, qep_ok = apply_qep_target(
            w_g, H_hat, C_qep * (1.0 - fair_eta) if fair_eta > 0.0 else C_qep,
            alpha_qep=alpha_qep,
            max_rel_shift=0.15 if fair_eta > 0.0 else 0.25,
            pre_sched=pre_sched,
        ) if alpha_qep > 0 else (w_g, False)
        eff_cd = (2 if GGML_SPECS[qt].bpw < 4.0 and cd_sweeps >= 2 else min(cd_sweeps, 1)) if cd_sweeps > 0 else 0
        if use_coupled_ldlq and qt not in ("bf16", "f16", "f32"):
            bpw_q = GGML_SPECS[qt].bpw
            eff_outer = 1 if bpw_q >= 6.5 else (coupled_outer_iters_lowbit if bpw_q <= 4.55 else coupled_outer_iters)
            raw_b, w_hat, st = coupled_ldlq_quantize_and_pack_gpu(
                w_g, H_hat, qt, w_target=w_tgt, damp_beta=damp_beta,
                refine_iters=min(refine_iters, 2), outer_iters=eff_outer,
                clip_grid=coupled_clip_grid, cd_sweeps=eff_cd,
                use_act_order=use_act_order, precomputed_schedule=pre_sched,
                row_weights=rw_dev,
            )
        else:
            raw_b, w_hat, st = ldlq_quantize_and_pack_gpu(
                w_g, H_hat, qt, w_target=w_tgt, damp_beta=damp_beta,
                refine_iters=refine_iters, precomputed_u=pre_u,
                cd_sweeps=eff_cd, row_weights=rw_dev,
            )
        state.packed_overrides[name] = (raw_b, qt)
        if prev_state is None:
            if st["method"].startswith("ldlq"):
                state.n_ldlq += 1
            else:
                state.n_rtn_fb += 1
        state.ldlq_stats.append({"name": name, "qtype": qt, "qep": qep_ok, **st})

        # Record exact realized KLD & LDLQ+CD contraction ratio for Round-2 dynamic bit reallocation!
        row_l = _hessian_row_losses(w_g, w_hat, H_hat)
        kld_l = 0.5 * float((row_l * rw_dev).sum().item()) if rw_dev is not None else 0.5 * float(row_l.sum().item())
        state.realized_kld_by_tensor[name] = kld_l
        if st["h_loss_rtn"] > 1e-24:
            state.ldlq_gain_ratio_by_tensor[name] = max(0.05, min(1.0, float(st["h_loss_ldlq"]) / float(st["h_loss_rtn"])))
        else:
            state.ldlq_gain_ratio_by_tensor[name] = 1.0

        s_diff, s_orig, s_hat = spectral_norm_pair(w_g, w_hat, n_iters=6, seed=13, fast_bf16=use_bf16_fwd)
        xr, xm = tensor_radii.get(name, (1.0, 1.0))
        state.tensor_spec_certs[name] = {
            "qtype": qt,
            "sigma_diff": round(s_diff, 6),
            "sigma_orig": round(s_orig, 6),
            "sigma_hat": round(s_hat, 6),
            "eps_worst": round(s_diff * xm, 6),
            "eps_rms": round(s_diff * xr, 6),
        }
        return w_hat, (s_diff, s_orig, s_hat)

    # --- Token Embedding (V6 Chunked Schur-LDLQ+CD on Tied LM-Head Hessian H_final!) ---
    w_emb_orig = store.read_tensor_fp32(topo.embd_key, device=device)
    if Q_global is not None:
        w_emb_orig = w_emb_orig @ Q_global.T
    if topo.embd_key in alloc and not is_copy_tensor(topo.embd_key):
        qt_emb = alloc[topo.embd_key]
        if should_requant(topo.embd_key):
            if H_final_ref is not None and topo.tied_embeddings and cd_sweeps > 0 and qt_emb not in ("bf16", "f16", "f32"):
                H_e = 0.5 * (H_final_ref.to(device=device, dtype=torch.float32) + H_final_ref.to(device=device, dtype=torch.float32).T)
                if fair_eta > 0.0:
                    from fair_calib import fair_regularize_hessian
                    H_e, fdiag_e = fair_regularize_hessian(
                        H_e, eta=max(fair_eta, 0.28), kappa_max=min(fair_kappa_max, 500.0)
                    )
                    if fair_hessian_logs is not None:
                        fair_hessian_logs.append({"tag": topo.embd_key, **fdiag_e})
                else:
                    mean_d = float(H_e.diagonal().mean().clamp(min=1e-12).item())
                    # Balanced tied-embedding metric: LM-head Hessian + 0.35 isotropic input-lookup regularization
                    # Slashes LM-head logit H-loss by ~-64% while keeping unseen-token input lookup error tightly bounded!
                    H_e = H_e + (0.35 * mean_d) * torch.eye(H_e.shape[0], device=device, dtype=torch.float32)
                if imp_fair_out is not None:
                    imp_fair_out[topo.embd_key] = H_e.diagonal().detach().float().clamp(min=1e-12).cpu()
                pre_u_e = None
                pre_sched_e = None
                if use_coupled_ldlq:
                    b_out_e = 256 if (H_e.shape[0] % 256 == 0) else GGML_SPECS[qt_emb].block_size
                    pre_sched_e = build_coupled_schedule(
                        H_e, B_outer=b_out_e, damp_beta=damp_beta,
                        use_act_order=use_act_order, allow_intra_act=(qt_emb not in ("iq3_s", "iq3_xxs")),
                    )
                else:
                    pre_u_e = _compute_cholesky_u_inv(H_e, damp_beta=damp_beta)
                V_tot = w_emb_orig.shape[0]
                raw_parts: list[bytes] = []
                w_hat_parts: list[torch.Tensor] = []
                loss_rtn_tot, loss_cd_tot = 0.0, 0.0
                chunk_v = 16384
                bpw_e = GGML_SPECS[qt_emb].bpw
                eff_outer_e = 1 if bpw_e >= 6.5 else (coupled_outer_iters_lowbit if bpw_e <= 4.55 else coupled_outer_iters)
                for r0 in range(0, V_tot, chunk_v):
                    r1 = min(r0 + chunk_v, V_tot)
                    if use_coupled_ldlq:
                        rb_c, wh_c, st_c = coupled_ldlq_quantize_and_pack_gpu(
                            w_emb_orig[r0:r1], H_e, qt_emb, damp_beta=damp_beta,
                            refine_iters=min(max(refine_iters, 2), 2), outer_iters=eff_outer_e,
                            clip_grid=coupled_clip_grid, cd_sweeps=cd_sweeps,
                            use_act_order=use_act_order, precomputed_schedule=pre_sched_e,
                        )
                    else:
                        rb_c, wh_c, st_c = ldlq_quantize_and_pack_gpu(
                            w_emb_orig[r0:r1], H_e, qt_emb, damp_beta=damp_beta,
                            refine_iters=max(refine_iters, 2), precomputed_u=pre_u_e, cd_sweeps=cd_sweeps,
                        )
                    raw_parts.append(rb_c)
                    w_hat_parts.append(wh_c)
                    loss_rtn_tot += float(st_c["h_loss_rtn"])
                    loss_cd_tot += float(st_c["h_loss_ldlq"])
                raw_emb = b"".join(raw_parts)
                w_emb_hat = torch.cat(w_hat_parts, dim=0)
                state.packed_overrides[topo.embd_key] = (raw_emb, qt_emb)
                if prev_state is None:
                    state.n_ldlq += 1
                state.ldlq_stats.append({
                    "name": topo.embd_key, "qtype": qt_emb, "qep": False,
                    "method": "ldlq_v8_coupled_embd" if use_coupled_ldlq else "ldlq_cd_embd",
                    "beta": damp_beta, "h_loss_rtn": loss_rtn_tot, "h_loss_ldlq": loss_cd_tot,
                    "gain_pct": round((loss_cd_tot - loss_rtn_tot) / (loss_rtn_tot + 1e-30) * 100.0, 2),
                })
                del raw_parts, w_hat_parts, raw_emb, H_e, pre_u_e, pre_sched_e
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
            else:
                raw_emb = pack_ggml_tensor(w_emb_orig, qt_emb, imp=imp_final_ref, refine_iters=max(refine_iters, 3))
                state.packed_overrides[topo.embd_key] = (raw_emb, qt_emb)
                w_emb_hat = dequantize_gpu(raw_emb, w_emb_orig.shape, qt_emb, device=device)
                del raw_emb
        else:
            raw_e, qt_e = state.packed_overrides[topo.embd_key]
            w_emb_hat = dequantize_gpu(raw_e, w_emb_orig.shape, qt_e, device=device)
    else:
        if prev_state is None and topo.embd_key in alloc:
            state.n_copy_written += 1
        w_emb_hat = w_emb_orig

    if prev_state is None and Q_global is not None and topo.output_norm_key:
        if gamma_out_new is not None:
            state.fp32_overrides[topo.output_norm_key] = gamma_out_new.detach().cpu()
        elif not topo.tied_embeddings:
            onw_0 = store.read_tensor_fp32(topo.output_norm_key, device=device)
            state.fp32_overrides[topo.output_norm_key] = torch.full_like(onw_0, 1.0 - topo.norm_offset).cpu()

    inp_dev = train_chunks.to(device)
    X_orig = w_emb_orig[inp_dev].to(torch.bfloat16)
    X_hat = w_emb_hat[inp_dev].to(torch.bfloat16)
    state.e0_max = float((X_orig.float() - X_hat.float()).norm(dim=-1).amax().item())
    state.e0_rms = float(math.sqrt(float(((X_orig.float() - X_hat.float()) ** 2).sum(dim=-1).mean().item())))
    del w_emb_orig, w_emb_hat, inp_dev

    # --- Layer-by-Layer Forward Chain (0 -> L-1) ---
    for lid in range(topo.n_layers):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Optimization cancelled by user")
        if progress_cb is not None:
            progress_cb(lid, topo.n_layers)
        sc_u = sc_by_l.get(lid)
        at_u = at_by_l.get(lid)
        sw_u = sw_by_l.get(lid)
        gm = gauge_manifests.get(lid, {})
        dh_in_rms = math.sqrt(float(((X_orig.float() - X_hat.float()) ** 2).sum(dim=-1).mean().item()))
        op_bnd = {"L_branch": 0.0, "L_total": 1.0, "eps_worst": 0.0, "eps_rms": 0.0}
        ffn_bnd = {"L_branch": 0.0, "L_total": 1.0, "eps_worst": 0.0, "eps_rms": 0.0}

        # -------- A. ShortConv --------
        if sc_u is not None:
            nw = store.read_tensor_fp32(sc_u.norm_key, device=device)
            wi = store.read_tensor_fp32(sc_u.in_proj_key, device=device)
            wc = store.read_tensor_fp32(sc_u.conv_key, device=device)
            wo = store.read_tensor_fp32(sc_u.out_proj_key, device=device)
            bi = store.read_tensor_fp32(sc_u.in_bias, device=device) if sc_u.in_bias else None
            bc = store.read_tensor_fp32(sc_u.conv_bias, device=device) if sc_u.conv_bias else None
            bo = store.read_tensor_fp32(sc_u.out_bias, device=device) if sc_u.out_bias else None
            pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
            pn_w_orig = store.read_tensor_fp32(pn_k, device=device) if pn_k else None
            pn_w_hat = state.fp32_overrides[pn_k].to(device) if (pn_k and pn_k in state.fp32_overrides) else pn_w_orig

            if Q_global is not None:
                nw, [wi] = absorb_prenorm_scale(nw, [wi], norm_offset=sc_u.norm_offset)
                wi = wi @ Q_global.T
                wo = Q_global @ wo
                bo = transform_linear_bias(bo, ortho=Q_global)
                if sc_u.out_bias and bo is not None:
                    state.fp32_overrides[sc_u.out_bias] = bo.detach().cpu()

            if "sc" in gm:
                s_an = gm["sc"]["s_an"].to(device)
                s_o = gm["sc"]["s_o"].to(device)
                perm_o = gm["sc"]["perm_o"].to(device) if gm["sc"]["perm_o"] is not None else None
                nw = _transform_norm_po2(nw, s_an, sc_u.norm_offset)
                wi = wi * s_an[None, :]
                if perm_o is not None:
                    D_sc = wo.shape[1]
                    p3 = torch.cat([perm_o, perm_o + D_sc, perm_o + 2 * D_sc])
                    wi = wi[p3]
                    bi = transform_linear_bias(bi, perm=p3)
                    wc = wc[perm_o] / s_o[:, None]
                    bc = transform_linear_bias(bc, scale_div=s_o, perm=perm_o)
                    wo = wo[:, perm_o] * s_o[None, :]
                else:
                    wc = wc / s_o[:, None]
                    bc = transform_linear_bias(bc, scale_div=s_o)
                    wo = wo * s_o[None, :]
                if sc_u.norm_key not in state.fp32_overrides:
                    state.fp32_overrides[sc_u.norm_key] = nw.detach().cpu()
                state.fp32_overrides[sc_u.conv_key] = wc.detach().cpu()
                if sc_u.in_bias and bi is not None: state.fp32_overrides[sc_u.in_bias] = bi.detach().cpu()
                if sc_u.conv_bias and bc is not None: state.fp32_overrides[sc_u.conv_bias] = bc.detach().cpu()

            nw_hat = state.fp32_overrides[sc_u.norm_key].to(device) if sc_u.norm_key in state.fp32_overrides else nw

            D, Do = wi.shape[1], wo.shape[1]
            m_sc_in = _act_m(sc_u.in_proj_key)
            m_sc_out = _act_m(sc_u.out_proj_key)
            need_sc_in = not is_copy_tensor(sc_u.in_proj_key)
            H_in = torch.zeros((D, D), device=device, dtype=torch.float32) if need_sc_in else None
            C_in = torch.zeros((D, D), device=device, dtype=torch.float32) if need_sc_in else None
            rms_min_pre_t = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            x_max_l2_t = torch.zeros((), device=device, dtype=torch.float32)
            x_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm_o = X_orig[b0:b1].float()
                rms_min_pre_t = torch.minimum(rms_min_pre_t, torch.sqrt(xm_o.pow(2).mean(dim=-1) + topo.rms_eps).amin())
                xo = rmsnorm_exact(xm_o, nw, topo.rms_eps, sc_u.norm_offset).reshape(-1, D)
                x_max_l2_t = torch.maximum(x_max_l2_t, xo.norm(dim=-1).amax())
                x_sq_sum_t = x_sq_sum_t + (xo * xo).sum(dtype=torch.float64)
                if need_sc_in and H_in is not None and C_in is not None:
                    xh = _sim_m(rmsnorm_exact(X_hat[b0:b1].float(), nw_hat, topo.rms_eps, sc_u.norm_offset).reshape(-1, D), m_sc_in)
                    H_in.addmm_(xh.T, xh)
                    C_in.addmm_((xo - xh).T, xh)
            rms_min_pre = float(rms_min_pre_t.item())
            x_max_l2 = float(x_max_l2_t.item())
            x_sq_sum = float(x_sq_sum_t.item())
            if need_sc_in and H_in is not None and C_in is not None:
                H_in /= n_tok_tot
                C_in /= n_tok_tot
                H_in = _reg_h(H_in, f"blk.{lid}.sc_in")
                wi_hat, (s_din, _, s_win_hat) = quant_or_reuse(sc_u.in_proj_key, wi, H_in, C_in)
            else:
                wi_hat, (s_din, _, s_win_hat) = quant_or_reuse(sc_u.in_proj_key, wi, torch.eye(1, device=device), torch.eye(1, device=device))
            del H_in, C_in

            need_sc_out = not is_copy_tensor(sc_u.out_proj_key)
            H_out = torch.zeros((Do, Do), device=device, dtype=torch.float32) if need_sc_out else None
            C_out = torch.zeros((Do, Do), device=device, dtype=torch.float32) if need_sc_out else None
            y_max_l2_t = torch.zeros((), device=device, dtype=torch.float32)
            y_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
            rms_min_post_t = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            b_inf, c_inf, xg_inf, co_inf = 0.0, 0.0, 0.0, 0.0
            ref_br_list = [] if (align_norms_ridge and pn_w_orig is not None) else None
            yh_cache = torch.empty((n_c, T, Do), device=device, dtype=torch.bfloat16) if (use_bf16_fwd and need_sc_out and not align_norms_ridge and (n_c * T * Do * 2) <= 256 * 1024 * 1024) else None
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm_o = X_orig[b0:b1].float()
                xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, sc_u.norm_offset)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                    out_o, yo = run_shortconv_op(xo_n, wi, wc, wo, bi, bc, bo)
                assert out_o is not None
                out_o, yo = out_o.float(), yo.float()
                if need_sc_out and H_out is not None and C_out is not None:
                    xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw_hat, topo.rms_eps, sc_u.norm_offset)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        _, yh = run_shortconv_op(xh_n, wi_hat, wc, None, bi, bc, bo, act_in_mode=m_sc_in)
                    yh = yh.float()
                    if yh_cache is not None:
                        yh_cache[b0:b1] = yh.to(torch.bfloat16)
                    yh2 = _sim_m(yh.reshape(-1, Do), m_sc_out)
                    yo2 = yo.reshape(-1, Do)
                    H_out.addmm_(yh2.T, yh2)
                    C_out.addmm_((yo2 - yh2).T, yh2)
                else:
                    yo2 = yo.reshape(-1, Do)
                if b0 == 0:
                    pr = F.linear(xo_n, wi, bi)
                    pb, pc, pxg = pr.chunk(3, dim=-1)
                    b_inf = float(pb.abs().amax().item())
                    c_inf = float(pc.abs().amax().item())
                    xg_inf = float(pxg.abs().amax().item())
                    co_inf = float(wc.abs().sum(dim=-1).amax().item()) * b_inf * xg_inf
                y_max_l2_t = torch.maximum(y_max_l2_t, yo2.norm(dim=-1).amax())
                y_sq_sum_t = y_sq_sum_t + (yo2 * yo2).sum(dtype=torch.float64)
                if pn_w_orig is not None:
                    rms_min_post_t = torch.minimum(rms_min_post_t, torch.sqrt(out_o.pow(2).mean(dim=-1) + topo.rms_eps).amin())
                    br_o = rmsnorm_exact(out_o, pn_w_orig, topo.rms_eps, sc_u.norm_offset)
                    if ref_br_list is not None:
                        ref_br_list.append(br_o.to(torch.bfloat16).cpu())
                    X_orig[b0:b1] = (xm_o + br_o).to(torch.bfloat16)
                else:
                    X_orig[b0:b1] = (xm_o + out_o).to(torch.bfloat16)
            y_max_l2 = float(y_max_l2_t.item())
            y_sq_sum = float(y_sq_sum_t.item())
            rms_min_post = float(rms_min_post_t.item())
            if need_sc_out and H_out is not None and C_out is not None:
                H_out /= n_tok_tot
                C_out /= n_tok_tot
                H_out = _reg_h(H_out, f"blk.{lid}.sc_out")
                wo_hat, (s_dout, _, s_wout_hat) = quant_or_reuse(sc_u.out_proj_key, wo, H_out, C_out)
            else:
                wo_hat, (s_dout, _, s_wout_hat) = quant_or_reuse(sc_u.out_proj_key, wo, torch.eye(1, device=device), torch.eye(1, device=device))
            del H_out, C_out

            l_pre_r = rmsnorm_lipschitz_bound(nw_hat, rms_min_pre, topo.rms_eps, sc_u.norm_offset)
            l_post_r = rmsnorm_lipschitz_bound(pn_w_hat, rms_min_post, topo.rms_eps, sc_u.norm_offset) if pn_w_hat is not None else 1.0
            conv_l1 = float(wc.abs().sum(dim=-1).amax().item())
            op_bnd = compute_shortconv_subblock_bound(
                s_din, s_dout, s_win_hat, s_wout_hat, conv_l1,
                x_max_l2, math.sqrt(x_sq_sum / n_tok_tot), y_max_l2, math.sqrt(y_sq_sum / n_tok_tot),
                b_inf, c_inf, xg_inf, co_inf, l_pre_r, l_post_r,
            )

            # Optional closed-form ridge alignment on post_attention_norm (zero quant error!)
            if align_norms_ridge and pn_k and pn_w_hat is not None and ref_br_list is not None:
                u_acc, y_acc = [], []
                for idx_mb, b0 in enumerate(range(0, n_c, microbatch)):
                    b1 = min(b0 + microbatch, n_c)
                    xm_h = X_hat[b0:b1].float()
                    out_h, _ = run_shortconv_op(
                        rmsnorm_exact(xm_h, nw_hat, topo.rms_eps, sc_u.norm_offset), wi_hat, wc, wo_hat, bi, bc, bo,
                        act_in_mode=m_sc_in, act_out_mode=m_sc_out,
                    )
                    assert out_h is not None
                    r_h = torch.rsqrt(out_h.pow(2).mean(dim=-1, keepdim=True) + topo.rms_eps)
                    u_acc.append((out_h * r_h).reshape(-1, D).cpu())
                    y_acc.append(ref_br_list[idx_mb].float().reshape(-1, D))
                u_all = torch.cat(u_acc, dim=0).to(device)
                y_all = torch.cat(y_acc, dim=0).to(device)
                pn_new, ok_pn, _ = _solve_ridge_norm_align(u_all, y_all, pn_w_hat, sc_u.norm_offset, ridge_rel=ridge_rel)
                if ok_pn:
                    pn_w_hat = pn_new
                    state.fp32_overrides[pn_k] = pn_w_hat.detach().cpu()
                del u_acc, y_acc, u_all, y_all, ref_br_list

            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm_h = X_hat[b0:b1].float()
                if yh_cache is not None:
                    yh_q = _sim_m(yh_cache[b0:b1].float(), m_sc_out)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        out_h = F.linear(yh_q, wo_hat, bo)
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        out_h, _ = run_shortconv_op(
                            rmsnorm_exact(xm_h, nw_hat, topo.rms_eps, sc_u.norm_offset), wi_hat, wc, wo_hat, bi, bc, bo,
                            act_in_mode=m_sc_in, act_out_mode=m_sc_out,
                        )
                assert out_h is not None
                out_h = out_h.float()
                X_hat[b0:b1] = (xm_h + (rmsnorm_exact(out_h, pn_w_hat, topo.rms_eps, sc_u.norm_offset) if pn_w_hat is not None else out_h)).to(torch.bfloat16)
            del yh_cache, nw, nw_hat, wi, wi_hat, wc, wo, wo_hat, bi, bc, bo, pn_w_orig, pn_w_hat

        # -------- B. Attention --------
        elif at_u is not None:
            nw = store.read_tensor_fp32(at_u.norm_key, device=device)
            if at_u.fused_qkv_key:
                qkv = store.read_tensor_fp32(at_u.fused_qkv_key, device=device)
                qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
                wq, wk, wv = qkv[:qd], qkv[qd : qd + kvd], qkv[qd + kvd :]
            else:
                wq = store.read_tensor_fp32(at_u.q_key, device=device)
                wk = store.read_tensor_fp32(at_u.k_key, device=device)
                wv = store.read_tensor_fp32(at_u.v_key, device=device)
            wo = store.read_tensor_fp32(at_u.o_key, device=device)
            qn = state.fp32_overrides[at_u.q_norm_key].to(device) if (at_u.q_norm_key and at_u.q_norm_key in state.fp32_overrides) else (store.read_tensor_fp32(at_u.q_norm_key, device=device) if at_u.q_norm_key else None)
            kn = state.fp32_overrides[at_u.k_norm_key].to(device) if (at_u.k_norm_key and at_u.k_norm_key in state.fp32_overrides) else (store.read_tensor_fp32(at_u.k_norm_key, device=device) if at_u.k_norm_key else None)
            qn_orig = store.read_tensor_fp32(at_u.q_norm_key, device=device) if at_u.q_norm_key else None
            kn_orig = store.read_tensor_fp32(at_u.k_norm_key, device=device) if at_u.k_norm_key else None
            wg = store.read_tensor_fp32(at_u.gate_key, device=device) if at_u.gate_key else None
            bq = store.read_tensor_fp32(at_u.q_bias, device=device) if at_u.q_bias else None
            bk = store.read_tensor_fp32(at_u.k_bias, device=device) if at_u.k_bias else None
            bv = store.read_tensor_fp32(at_u.v_bias, device=device) if at_u.v_bias else None
            bo = store.read_tensor_fp32(at_u.o_bias, device=device) if at_u.o_bias else None
            pn_k = _opt_post_norm_key(specs, topo.naming, lid, "op")
            pn_w_orig = store.read_tensor_fp32(pn_k, device=device) if pn_k else None
            pn_w_hat = state.fp32_overrides[pn_k].to(device) if (pn_k and pn_k in state.fp32_overrides) else pn_w_orig
            cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)

            if Q_global is not None:
                in_list = [wq, wk, wv] + ([wg] if wg is not None else [])
                nw, fin = absorb_prenorm_scale(nw, in_list, norm_offset=at_u.norm_offset)
                wq, wk, wv = fin[0] @ Q_global.T, fin[1] @ Q_global.T, fin[2] @ Q_global.T
                if wg is not None:
                    wg = fin[3] @ Q_global.T
                wo = Q_global @ wo
                bo = transform_linear_bias(bo, ortho=Q_global)
                if at_u.o_bias and bo is not None:
                    state.fp32_overrides[at_u.o_bias] = bo.detach().cpu()

            if "attn" in gm:
                s_an = gm["attn"]["s_an"].to(device)
                nw = _transform_norm_po2(nw, s_an, at_u.norm_offset)
                wq = wq * s_an[None, :]
                wk = wk * s_an[None, :]
                wv = wv * s_an[None, :]
                if wg is not None: wg = wg * s_an[None, :]
                Q_vo = gm["attn"]["Q_vo"]
                if Q_vo is not None:
                    wv, wo, bv = apply_attn_vo_rotation(wv, wo, Q_vo.to(device), at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim, bv=bv)
                    if at_u.v_bias and bv is not None:
                        state.fp32_overrides[at_u.v_bias] = bv.detach().cpu()
                if gm["attn"]["rope_phi"] is not None:
                    wq, wk, bq, bk = apply_rope_so2_qk(
                        wq, wk, gm["attn"]["rope_phi"], gm["attn"]["rope_scale"],
                        at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                        neox=fwd_cfg["rope_neox"], bq=bq, bk=bk,
                    )
                    if at_u.q_bias and bq is not None: state.fp32_overrides[at_u.q_bias] = bq.detach().cpu()
                    if at_u.k_bias and bk is not None: state.fp32_overrides[at_u.k_bias] = bk.detach().cpu()
                if at_u.norm_key not in state.fp32_overrides:
                    state.fp32_overrides[at_u.norm_key] = nw.detach().cpu()

            nw_hat = state.fp32_overrides[at_u.norm_key].to(device) if at_u.norm_key in state.fp32_overrides else nw

            D, Do = wq.shape[1], wo.shape[1]
            m_qkv = _act_m(at_u.fused_qkv_key)
            m_q = m_qkv if at_u.fused_qkv_key else _act_m(at_u.q_key)
            m_k = m_qkv if at_u.fused_qkv_key else _act_m(at_u.k_key)
            m_v = m_qkv if at_u.fused_qkv_key else _act_m(at_u.v_key)
            m_g = _act_m(at_u.gate_key) if (at_u.gate_key and wg is not None) else "none"
            m_o = _act_m(at_u.o_key)
            in_modes = sorted({m_q, m_k, m_v} | ({m_g} if (at_u.gate_key and wg is not None) else set()))
            H_in_m = {m: torch.zeros((D, D), device=device, dtype=torch.float32) for m in in_modes}
            C_in_m = {m: torch.zeros((D, D), device=device, dtype=torch.float32) for m in in_modes}
            rms_min_pre_t = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            x_max_l2_t = torch.zeros((), device=device, dtype=torch.float32)
            x_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm_o = X_orig[b0:b1].float()
                rms_min_pre_t = torch.minimum(rms_min_pre_t, torch.sqrt(xm_o.pow(2).mean(dim=-1) + topo.rms_eps).amin())
                xo = rmsnorm_exact(xm_o, nw, topo.rms_eps, at_u.norm_offset).reshape(-1, D)
                xh_raw = rmsnorm_exact(X_hat[b0:b1].float(), nw_hat, topo.rms_eps, at_u.norm_offset).reshape(-1, D)
                x_max_l2_t = torch.maximum(x_max_l2_t, xo.norm(dim=-1).amax())
                x_sq_sum_t = x_sq_sum_t + (xo * xo).sum(dtype=torch.float64)
                for m in in_modes:
                    xh = _sim_m(xh_raw, m)
                    H_in_m[m].addmm_(xh.T, xh)
                    C_in_m[m].addmm_((xo - xh).T, xh)
            rms_min_pre = float(rms_min_pre_t.item())
            x_max_l2 = float(x_max_l2_t.item())
            x_sq_sum = float(x_sq_sum_t.item())
            for m in in_modes:
                H_in_m[m] /= n_tok_tot
                C_in_m[m] /= n_tok_tot
                H_in_m[m] = _reg_h(H_in_m[m], f"blk.{lid}.attn_in" if len(in_modes) == 1 else f"blk.{lid}.attn_in.{m}")

            need_qkv_u = any(
                k and should_requant(k)
                for k in (at_u.fused_qkv_key, at_u.q_key, at_u.k_key, at_u.v_key, at_u.gate_key)
            )
            pre_u_by_m: dict[str, Any] = {}
            pre_sc_by_m: dict[str, Any] = {}
            if need_qkv_u:
                for m in in_modes:
                    if use_coupled_ldlq and D % 256 == 0:
                        pre_sc_by_m[m] = build_coupled_schedule(
                            H_in_m[m], B_outer=256, damp_beta=damp_beta,
                            use_act_order=use_act_order, allow_intra_act=True,
                        )
                    elif not use_coupled_ldlq:
                        pre_u_by_m[m] = _compute_cholesky_u_inv(H_in_m[m], damp_beta=damp_beta)

            if at_u.fused_qkv_key:
                qkv_hat, (s_dqkv, _, s_qkv_h) = quant_or_reuse(
                    at_u.fused_qkv_key, torch.cat([wq, wk, wv], dim=0),
                    H_in_m[m_qkv], C_in_m[m_qkv], pre_u=pre_u_by_m.get(m_qkv), pre_sched=pre_sc_by_m.get(m_qkv),
                )
                qd, kvd = at_u.n_q_heads * at_u.head_dim, at_u.n_kv_heads * at_u.head_dim
                wq_hat, wk_hat, wv_hat = qkv_hat[:qd], qkv_hat[qd : qd + kvd], qkv_hat[qd + kvd :]
                s_dq = s_dk = s_dv = s_dqkv
                s_wq_h = s_wk_h = s_wv_h = s_qkv_h
            else:
                wq_hat, (s_dq, _, s_wq_h) = quant_or_reuse(at_u.q_key, wq, H_in_m[m_q], C_in_m[m_q], pre_u=pre_u_by_m.get(m_q), pre_sched=pre_sc_by_m.get(m_q))
                wk_hat, (s_dk, _, s_wk_h) = quant_or_reuse(at_u.k_key, wk, H_in_m[m_k], C_in_m[m_k], pre_u=pre_u_by_m.get(m_k), pre_sched=pre_sc_by_m.get(m_k))
                wv_hat, (s_dv, _, s_wv_h) = quant_or_reuse(at_u.v_key, wv, H_in_m[m_v], C_in_m[m_v], pre_u=pre_u_by_m.get(m_v), pre_sched=pre_sc_by_m.get(m_v))
            if at_u.gate_key and wg is not None:
                wg_hat, (s_dg, _, s_wg_h) = quant_or_reuse(at_u.gate_key, wg, H_in_m[m_g], C_in_m[m_g], pre_u=pre_u_by_m.get(m_g), pre_sched=pre_sc_by_m.get(m_g))
            else:
                wg_hat, s_dg, s_wg_h = None, 0.0, 0.0
            del H_in_m, C_in_m, pre_u_by_m, pre_sc_by_m

            H_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
            C_out = torch.zeros((Do, Do), device=device, dtype=torch.float32)
            o_max_l2_t = torch.zeros((), device=device, dtype=torch.float32)
            o_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
            rms_min_post_t = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            q_max_l2, k_max_l2, v_max_l2 = 1.0, 1.0, 1.0
            ref_br_list = [] if (align_norms_ridge and pn_w_orig is not None) else None
            oh_cache = torch.empty((n_c, T, Do), device=device, dtype=torch.bfloat16) if (use_bf16_fwd and not align_norms_ridge and (n_c * T * Do * 2) <= 256 * 1024 * 1024) else None
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm_o = X_orig[b0:b1].float()
                xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, at_u.norm_offset)
                xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw_hat, topo.rms_eps, at_u.norm_offset)
                if b0 == 0:
                    q0 = F.linear(xo_n, wq, bq).reshape(-1, at_u.n_q_heads, at_u.head_dim)
                    k0 = F.linear(xo_n, wk, bk).reshape(-1, at_u.n_kv_heads, at_u.head_dim)
                    v0 = F.linear(xo_n, wv, bv).reshape(-1, at_u.n_kv_heads, at_u.head_dim)
                    if qn_orig is not None: q0 = rmsnorm_exact(q0, qn_orig, topo.rms_eps, at_u.norm_offset)
                    if kn_orig is not None: k0 = rmsnorm_exact(k0, kn_orig, topo.rms_eps, at_u.norm_offset)
                    q_max_l2 = float(q0.norm(dim=-1).amax().item())
                    k_max_l2 = float(k0.norm(dim=-1).amax().item())
                    v_max_l2 = float(v0.norm(dim=-1).amax().item())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                    out_o, oo = run_attn_op(
                        xo_n, wq, wk, wv, wo, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                        cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                        qn=qn_orig, kn=kn_orig, wg=wg, gate_mode=at_u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                    )
                    _, oh = run_attn_op(
                        xh_n, wq_hat, wk_hat, wv_hat, None, at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                        cos, sin, eps=topo.rms_eps, norm_offset=at_u.norm_offset,
                        qn=qn, kn=kn, wg=wg_hat, gate_mode=at_u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                        act_q_mode=m_q, act_k_mode=m_k, act_v_mode=m_v, act_gate_mode=m_g,
                    )
                assert out_o is not None
                out_o, oo, oh = out_o.float(), oo.float(), oh.float()
                if oh_cache is not None:
                    oh_cache[b0:b1] = oh.to(torch.bfloat16)
                oo2, oh2 = oo.reshape(-1, Do), _sim_m(oh.reshape(-1, Do), m_o)
                o_max_l2_t = torch.maximum(o_max_l2_t, oo2.norm(dim=-1).amax())
                o_sq_sum_t = o_sq_sum_t + (oo2 * oo2).sum(dtype=torch.float64)
                H_out.addmm_(oh2.T, oh2)
                C_out.addmm_((oo2 - oh2).T, oh2)
                if pn_w_orig is not None:
                    rms_min_post_t = torch.minimum(rms_min_post_t, torch.sqrt(out_o.pow(2).mean(dim=-1) + topo.rms_eps).amin())
                    br_o = rmsnorm_exact(out_o, pn_w_orig, topo.rms_eps, at_u.norm_offset)
                    if ref_br_list is not None:
                        ref_br_list.append(br_o.to(torch.bfloat16).cpu())
                    X_orig[b0:b1] = (xm_o + br_o).to(torch.bfloat16)
                else:
                    X_orig[b0:b1] = (xm_o + out_o).to(torch.bfloat16)
            o_max_l2 = float(o_max_l2_t.item())
            o_sq_sum = float(o_sq_sum_t.item())
            rms_min_post = float(rms_min_post_t.item())
            H_out /= n_tok_tot
            C_out /= n_tok_tot
            H_out = _reg_h(H_out, f"blk.{lid}.attn_out")
            wo_hat, (s_do, _, s_wo_h) = quant_or_reuse(at_u.o_key, wo, H_out, C_out)
            del H_out, C_out

            l_pre_r = rmsnorm_lipschitz_bound(nw_hat, rms_min_pre, topo.rms_eps, at_u.norm_offset)
            l_post_r = rmsnorm_lipschitz_bound(pn_w_hat, rms_min_post, topo.rms_eps, at_u.norm_offset) if pn_w_hat is not None else 1.0
            op_bnd = compute_attn_subblock_bound(
                s_dq, s_dk, s_dv, s_do, s_wq_h, s_wk_h, s_wv_h, s_wo_h,
                at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim,
                x_max_l2, math.sqrt(x_sq_sum / n_tok_tot), o_max_l2, math.sqrt(o_sq_sum / n_tok_tot),
                q_max_l2, k_max_l2, v_max_l2, l_pre_r, l_post_r, s_dgate=s_dg, s_wgate_hat=s_wg_h,
            )

            if align_norms_ridge and pn_k and pn_w_hat is not None and ref_br_list is not None:
                u_acc, y_acc = [], []
                for idx_mb, b0 in enumerate(range(0, n_c, microbatch)):
                    b1 = min(b0 + microbatch, n_c)
                    xm_h = X_hat[b0:b1].float()
                    out_h, _ = run_attn_op(
                        rmsnorm_exact(xm_h, nw_hat, topo.rms_eps, at_u.norm_offset), wq_hat, wk_hat, wv_hat, wo_hat,
                        at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim, cos, sin, eps=topo.rms_eps,
                        norm_offset=at_u.norm_offset, qn=qn, kn=kn, wg=wg_hat, gate_mode=at_u.gate_mode,
                        bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                        act_q_mode=m_q, act_k_mode=m_k, act_v_mode=m_v, act_gate_mode=m_g, act_o_mode=m_o,
                    )
                    assert out_h is not None
                    r_h = torch.rsqrt(out_h.pow(2).mean(dim=-1, keepdim=True) + topo.rms_eps)
                    u_acc.append((out_h * r_h).reshape(-1, D).cpu())
                    y_acc.append(ref_br_list[idx_mb].float().reshape(-1, D))
                u_all = torch.cat(u_acc, dim=0).to(device)
                y_all = torch.cat(y_acc, dim=0).to(device)
                pn_new, ok_pn, _ = _solve_ridge_norm_align(u_all, y_all, pn_w_hat, at_u.norm_offset, ridge_rel=ridge_rel)
                if ok_pn:
                    pn_w_hat = pn_new
                    state.fp32_overrides[pn_k] = pn_w_hat.detach().cpu()
                del u_acc, y_acc, u_all, y_all, ref_br_list

            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm_h = X_hat[b0:b1].float()
                if oh_cache is not None:
                    oh_q = _sim_m(oh_cache[b0:b1].float(), m_o)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        out_h = F.linear(oh_q, wo_hat, bo)
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        out_h, _ = run_attn_op(
                            rmsnorm_exact(xm_h, nw_hat, topo.rms_eps, at_u.norm_offset), wq_hat, wk_hat, wv_hat, wo_hat,
                            at_u.n_q_heads, at_u.n_kv_heads, at_u.head_dim, cos, sin, eps=topo.rms_eps,
                            norm_offset=at_u.norm_offset, qn=qn, kn=kn, wg=wg_hat, gate_mode=at_u.gate_mode,
                            bq=bq, bk=bk, bv=bv, bo=bo, neox=fwd_cfg["rope_neox"], swa_window=win,
                            act_q_mode=m_q, act_k_mode=m_k, act_v_mode=m_v, act_gate_mode=m_g, act_o_mode=m_o,
                        )
                assert out_h is not None
                out_h = out_h.float()
                X_hat[b0:b1] = (xm_h + (rmsnorm_exact(out_h, pn_w_hat, topo.rms_eps, at_u.norm_offset) if pn_w_hat is not None else out_h)).to(torch.bfloat16)
            del oh_cache, nw, nw_hat, wq, wk, wv, wo, wq_hat, wk_hat, wv_hat, wo_hat, wg, wg_hat, qn, kn, qn_orig, kn_orig, bq, bk, bv, bo, pn_w_orig, pn_w_hat

        # -------- C. SwiGLU FFN --------
        if sw_u is not None and not sw_u.is_moe_3d:
            nw = store.read_tensor_fp32(sw_u.norm_key, device=device)
            if sw_u.fused_gate_up_key:
                gu = store.read_tensor_fp32(sw_u.fused_gate_up_key, device=device)
                hs = gu.shape[0] // 2
                wg_f, wu_f = gu[:hs], gu[hs:]
            else:
                wg_f = store.read_tensor_fp32(sw_u.gate_key, device=device)
                wu_f = store.read_tensor_fp32(sw_u.up_key, device=device)
            wd_f = store.read_tensor_fp32(sw_u.down_key, device=device)
            bg = store.read_tensor_fp32(sw_u.gate_bias, device=device) if sw_u.gate_bias else None
            bu = store.read_tensor_fp32(sw_u.up_bias, device=device) if sw_u.up_bias else None
            bd = store.read_tensor_fp32(sw_u.down_bias, device=device) if sw_u.down_bias else None
            pn_k = _opt_post_norm_key(specs, topo.naming, lid, "ffn")
            pn_w_orig = store.read_tensor_fp32(pn_k, device=device) if pn_k else None
            pn_w_hat = state.fp32_overrides[pn_k].to(device) if (pn_k and pn_k in state.fp32_overrides) else pn_w_orig

            if Q_global is not None:
                nw, [wg_f, wu_f] = absorb_prenorm_scale(nw, [wg_f, wu_f], norm_offset=sw_u.norm_offset)
                wg_f = wg_f @ Q_global.T
                wu_f = wu_f @ Q_global.T
                wd_f = Q_global @ wd_f
                bd = transform_linear_bias(bd, ortho=Q_global)
                if sw_u.down_bias and bd is not None:
                    state.fp32_overrides[sw_u.down_bias] = bd.detach().cpu()

            if "ffn" in gm:
                s_fn = gm["ffn"]["s_fn"].to(device)
                s_d = gm["ffn"]["s_d"].to(device)
                perm_d = gm["ffn"]["perm_d"].to(device) if gm["ffn"]["perm_d"] is not None else None
                nw = _transform_norm_po2(nw, s_fn, sw_u.norm_offset)
                wg_f = wg_f * s_fn[None, :]
                wu_f = wu_f * s_fn[None, :]
                if perm_d is not None:
                    wg_f = wg_f[perm_d]
                    wu_f = wu_f[perm_d] / s_d[:, None]
                    wd_f = wd_f[:, perm_d] * s_d[None, :]
                    bg = transform_linear_bias(bg, perm=perm_d)
                    bu = transform_linear_bias(bu, scale_div=s_d, perm=perm_d)
                else:
                    wu_f = wu_f / s_d[:, None]
                    wd_f = wd_f * s_d[None, :]
                    bu = transform_linear_bias(bu, scale_div=s_d)
                if sw_u.norm_key not in state.fp32_overrides:
                    state.fp32_overrides[sw_u.norm_key] = nw.detach().cpu()
                if sw_u.gate_bias and bg is not None: state.fp32_overrides[sw_u.gate_bias] = bg.detach().cpu()
                if sw_u.up_bias and bu is not None: state.fp32_overrides[sw_u.up_bias] = bu.detach().cpu()

            nw_hat = state.fp32_overrides[sw_u.norm_key].to(device) if sw_u.norm_key in state.fp32_overrides else nw

            D, I_ff = wg_f.shape[1], wd_f.shape[1]
            m_gu = _act_m(sw_u.fused_gate_up_key)
            m_gf = m_gu if sw_u.fused_gate_up_key else _act_m(sw_u.gate_key)
            m_uf = m_gu if sw_u.fused_gate_up_key else _act_m(sw_u.up_key)
            m_dn = _act_m(sw_u.down_key)
            ff_modes = sorted({m_gf, m_uf})
            need_gu_h = any(k and (not is_copy_tensor(k)) for k in (sw_u.fused_gate_up_key, sw_u.gate_key, sw_u.up_key))
            H_in_m = {m: torch.zeros((D, D), device=device, dtype=torch.float32) for m in ff_modes} if need_gu_h else {m: torch.eye(1, device=device) for m in ff_modes}
            C_in_m = {m: torch.zeros((D, D), device=device, dtype=torch.float32) for m in ff_modes} if need_gu_h else {m: torch.eye(1, device=device) for m in ff_modes}
            rms_min_pre_t = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            x_max_l2_t = torch.zeros((), device=device, dtype=torch.float32)
            x_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm_o = X_orig[b0:b1].float()
                rms_min_pre_t = torch.minimum(rms_min_pre_t, torch.sqrt(xm_o.pow(2).mean(dim=-1) + topo.rms_eps).amin())
                xo = rmsnorm_exact(xm_o, nw, topo.rms_eps, sw_u.norm_offset).reshape(-1, D)
                x_max_l2_t = torch.maximum(x_max_l2_t, xo.norm(dim=-1).amax())
                x_sq_sum_t = x_sq_sum_t + (xo * xo).sum(dtype=torch.float64)
                if need_gu_h:
                    xh_raw = rmsnorm_exact(X_hat[b0:b1].float(), nw_hat, topo.rms_eps, sw_u.norm_offset).reshape(-1, D)
                    for m in ff_modes:
                        xh = _sim_m(xh_raw, m)
                        H_in_m[m].addmm_(xh.T, xh)
                        C_in_m[m].addmm_((xo - xh).T, xh)
            rms_min_pre = float(rms_min_pre_t.item())
            x_max_l2 = float(x_max_l2_t.item())
            x_sq_sum = float(x_sq_sum_t.item())
            if need_gu_h:
                for m in ff_modes:
                    H_in_m[m] /= n_tok_tot
                    C_in_m[m] /= n_tok_tot
                    H_in_m[m] = _reg_h(H_in_m[m], f"blk.{lid}.ffn_in" if len(ff_modes) == 1 else f"blk.{lid}.ffn_in.{m}")

            need_gu_u = any(k and should_requant(k) for k in (sw_u.fused_gate_up_key, sw_u.gate_key, sw_u.up_key))
            pre_u_f_m: dict[str, Any] = {}
            pre_sc_f_m: dict[str, Any] = {}
            if need_gu_u:
                for m in ff_modes:
                    if use_coupled_ldlq and D % 256 == 0:
                        pre_sc_f_m[m] = build_coupled_schedule(
                            H_in_m[m], B_outer=256, damp_beta=damp_beta,
                            use_act_order=use_act_order, allow_intra_act=True,
                        )
                    elif not use_coupled_ldlq:
                        pre_u_f_m[m] = _compute_cholesky_u_inv(H_in_m[m], damp_beta=damp_beta)

            if sw_u.fused_gate_up_key:
                gu_hat, (s_dgu, _, s_gu_h) = quant_or_reuse(
                    sw_u.fused_gate_up_key, torch.cat([wg_f, wu_f], dim=0),
                    H_in_m[m_gu], C_in_m[m_gu], pre_u=pre_u_f_m.get(m_gu), pre_sched=pre_sc_f_m.get(m_gu),
                )
                hs = gu_hat.shape[0] // 2
                wg_hat, wu_hat = gu_hat[:hs], gu_hat[hs:]
                s_dg = s_du = s_dgu
                s_wg_h = s_wu_h = s_gu_h
            else:
                wg_hat, (s_dg, _, s_wg_h) = quant_or_reuse(sw_u.gate_key, wg_f, H_in_m[m_gf], C_in_m[m_gf], pre_u=pre_u_f_m.get(m_gf), pre_sched=pre_sc_f_m.get(m_gf))
                do_sib_comp = (
                    enable_sibling_comp
                    and should_requant(sw_u.up_key)
                    and use_coupled_ldlq
                    and alloc[sw_u.up_key] not in ("bf16", "f16", "f32")
                )
                if do_sib_comp:
                    from v12_structure_opt import sibling_bilinear_quantize_up_gpu
                    qt_u = alloc[sw_u.up_key]
                    if imp_fair_out is not None and H_in_m[m_uf].shape[0] == wu_f.shape[1]:
                        imp_fair_out[sw_u.up_key] = H_in_m[m_uf].diagonal().detach().float().clamp(min=1e-12).cpu()
                    # Gather microbatched normalized inputs directly from VRAM X_orig / X_hat (strided if >32 seqs)
                    sib_stride = 2 if n_c > 32 else 1
                    xo_l, xhg_l, xhu_l = [], [], []
                    for b0 in range(0, n_c, microbatch * sib_stride):
                        b1 = min(b0 + microbatch, n_c)
                        xo_b = rmsnorm_exact(X_orig[b0:b1].float(), nw, topo.rms_eps, sw_u.norm_offset).reshape(-1, D)
                        xh_r = rmsnorm_exact(X_hat[b0:b1].float(), nw_hat, topo.rms_eps, sw_u.norm_offset).reshape(-1, D)
                        xh_gb = _sim_m(xh_r, m_gf)
                        xh_ub = xh_gb if m_uf == m_gf else _sim_m(xh_r, m_uf)
                        xo_l.append(xo_b)
                        xhg_l.append(xh_gb)
                        xhu_l.append(xh_ub)
                    rw_u = gamma_by_tensor.get(sw_u.up_key)
                    rw_u_dev = rw_u.to(device=device, dtype=torch.float32) if (rw_u is not None and rw_u.numel() == wu_f.shape[0]) else None
                    bpw_u = GGML_SPECS[qt_u].bpw
                    eff_out_u = 1 if bpw_u >= 6.5 else (coupled_outer_iters_lowbit if bpw_u <= 4.55 else coupled_outer_iters)
                    eff_cd_u = (2 if bpw_u < 4.0 and cd_sweeps >= 2 else min(cd_sweeps, 1)) if cd_sweeps > 0 else 0
                    raw_u, wu_hat, st_u = sibling_bilinear_quantize_up_gpu(
                        wg_f, wg_hat, wu_f, H_in_m[m_uf], C_in_m[m_uf], qt_u,
                        xo_l, xhg_l, xhu_l, b_gate=bg, b_up=bu,
                        alpha_qep=alpha_qep, fair_eta=fair_eta, damp_beta=damp_beta,
                        refine_iters=refine_iters, outer_iters=eff_out_u,
                        clip_grid=coupled_clip_grid, cd_sweeps=eff_cd_u,
                        use_act_order=use_act_order, pre_sched=pre_sc_f_m.get(m_uf),
                        row_weights=rw_u_dev,
                    )
                    del xo_l, xhg_l, xhu_l
                    state.packed_overrides[sw_u.up_key] = (raw_u, qt_u)
                    if prev_state is None:
                        if st_u["method"].startswith("ldlq"):
                            state.n_ldlq += 1
                        else:
                            state.n_rtn_fb += 1
                    state.ldlq_stats.append({"name": sw_u.up_key, "qtype": qt_u, **st_u})
                    if "sibling_comp" in st_u:
                        state.sibling_comp_logs.append({"layer": lid, "name": sw_u.up_key, "qtype": qt_u, **st_u["sibling_comp"]})
                    row_lu = _hessian_row_losses(wu_f, wu_hat, H_in_m[m_uf])
                    kld_lu = 0.5 * float((row_lu * rw_u_dev).sum().item()) if rw_u_dev is not None else 0.5 * float(row_lu.sum().item())
                    state.realized_kld_by_tensor[sw_u.up_key] = kld_lu
                    state.ldlq_gain_ratio_by_tensor[sw_u.up_key] = (
                        max(0.05, min(1.0, float(st_u["h_loss_ldlq"]) / float(st_u["h_loss_rtn"])))
                        if st_u["h_loss_rtn"] > 1e-24 else 1.0
                    )
                    s_du, s_wu_orig, s_wu_h = spectral_norm_pair(wu_f, wu_hat, n_iters=6, seed=13, fast_bf16=use_bf16_fwd)
                    xr_u, xm_u = tensor_radii.get(sw_u.up_key, (1.0, 1.0))
                    state.tensor_spec_certs[sw_u.up_key] = {
                        "qtype": qt_u, "sigma_diff": round(s_du, 6), "sigma_orig": round(s_wu_orig, 6),
                        "sigma_hat": round(s_wu_h, 6), "eps_worst": round(s_du * xm_u, 6), "eps_rms": round(s_du * xr_u, 6),
                    }
                else:
                    wu_hat, (s_du, _, s_wu_h) = quant_or_reuse(sw_u.up_key, wu_f, H_in_m[m_uf], C_in_m[m_uf], pre_u=pre_u_f_m.get(m_uf), pre_sched=pre_sc_f_m.get(m_uf))
            del H_in_m, C_in_m, pre_u_f_m, pre_sc_f_m

            d_max_l2_t = torch.zeros((), device=device, dtype=torch.float32)
            d_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
            rms_min_post_t = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            u_inf_max, silu_g_inf_max = 1.0, 1.0
            ref_br_list = [] if (align_norms_ridge and pn_w_orig is not None) else None
            need_down_h = (not is_copy_tensor(sw_u.down_key))
            dh_cache: torch.Tensor | None = None
            if need_down_h:
                H_dn = torch.zeros((I_ff, I_ff), device=device, dtype=torch.float32)
                C_dn = torch.zeros((I_ff, I_ff), device=device, dtype=torch.float32)
                if use_bf16_fwd and not align_norms_ridge and I_ff < 8192 and (n_c * T * I_ff * 2) <= 520 * 1024 * 1024:
                    dh_cache = torch.empty((n_c, T, I_ff), device=device, dtype=torch.bfloat16)
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, sw_u.norm_offset)
                    xh_n = rmsnorm_exact(X_hat[b0:b1].float(), nw_hat, topo.rms_eps, sw_u.norm_offset)
                    if b0 == 0:
                        g0 = F.linear(xo_n, wg_f, bg)
                        u0 = F.linear(xo_n, wu_hat, bu)
                        silu_g_inf_max = float(F.silu(g0).abs().amax().item())
                        u_inf_max = float(u0.abs().amax().item())
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        out_o, do_in = run_swiglu_op(xo_n, wg_f, wu_f, wd_f, bg, bu, bd)
                        xh_g = _sim_m(xh_n, m_gf)
                        xh_u = xh_g if m_uf == m_gf else _sim_m(xh_n, m_uf)
                        dh_in = F.silu(F.linear(xh_g, wg_hat, bg)) * F.linear(xh_u, wu_hat, bu)
                    out_o, do_in, dh_in = out_o.float(), do_in.float(), dh_in.float()
                    if dh_cache is not None:
                        dh_cache[b0:b1] = dh_in.to(torch.bfloat16)
                    do2, dh2 = do_in.reshape(-1, I_ff), _sim_m(dh_in.reshape(-1, I_ff), m_dn)
                    d_max_l2_t = torch.maximum(d_max_l2_t, do2.norm(dim=-1).amax())
                    d_sq_sum_t = d_sq_sum_t + (do2 * do2).sum(dtype=torch.float64)
                    # Strict IEEE-754 FP32 Gram & QEP cross-covariance (avoids 7-bit BF16 residual loss!)
                    prev_tf32_g = bool(torch.backends.cuda.matmul.allow_tf32) if str(device).startswith("cuda") else False
                    if str(device).startswith("cuda"):
                        torch.backends.cuda.matmul.allow_tf32 = False
                    try:
                        H_dn.addmm_(dh2.T, dh2)
                        C_dn.addmm_((do2 - dh2).T, dh2)
                    finally:
                        if str(device).startswith("cuda"):
                            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_g
                    if pn_w_orig is not None:
                        rms_min_post_t = torch.minimum(rms_min_post_t, torch.sqrt(out_o.pow(2).mean(dim=-1) + topo.rms_eps).amin())
                        br_o = rmsnorm_exact(out_o, pn_w_orig, topo.rms_eps, sw_u.norm_offset)
                        if ref_br_list is not None:
                            ref_br_list.append(br_o.to(torch.bfloat16).cpu())
                        X_orig[b0:b1] = (xm_o + br_o).to(torch.bfloat16)
                    else:
                        X_orig[b0:b1] = (xm_o + out_o).to(torch.bfloat16)
                H_dn /= n_tok_tot
                C_dn /= n_tok_tot
                H_dn = _reg_h(H_dn, f"blk.{lid}.ffn_down")
                qt_dn = alloc[sw_u.down_key]
                do_quad_perm = (
                    enable_quad_perm
                    and qt_dn in ("iq3_xxs", "iq3_s")
                    and (not sw_u.fused_gate_up_key)
                    and should_requant(sw_u.down_key)
                    and use_coupled_ldlq
                    and (sw_u.gate_key is not None and sw_u.gate_key in state.packed_overrides)
                    and (sw_u.up_key is not None and sw_u.up_key in state.packed_overrides)
                    and (not is_copy_tensor(sw_u.gate_key))
                    and (not is_copy_tensor(sw_u.up_key))
                )
                if do_quad_perm:
                    from v12_structure_opt import permute_packed_ggml_rows, quad_aligned_swiglu_quantize_down_gpu
                    rw_d = gamma_by_tensor.get(sw_u.down_key)
                    rw_d_dev = rw_d.to(device=device, dtype=torch.float32) if (rw_d is not None and rw_d.numel() == wd_f.shape[0]) else None
                    eff_out_d = coupled_outer_iters_lowbit
                    eff_cd_d = 2 if cd_sweeps >= 2 else cd_sweeps
                    raw_d, wd_hat, perm_q, st_d = quad_aligned_swiglu_quantize_down_gpu(
                        wd_f, H_dn, C_dn, qt_dn,
                        alpha_qep=alpha_qep, fair_eta=fair_eta, damp_beta=damp_beta,
                        refine_iters=refine_iters, outer_iters=eff_out_d,
                        clip_grid=coupled_clip_grid, cd_sweeps=eff_cd_d,
                        use_act_order=use_act_order, row_weights=rw_d_dev,
                    )
                    if perm_q is not None:
                        # Bit-exact hidden-channel permutation across (ffn_gate rows, ffn_up rows, biases, dh_cache)!
                        raw_g_old, qt_g_old = state.packed_overrides[sw_u.gate_key]
                        raw_u_old, qt_u_old = state.packed_overrides[sw_u.up_key]
                        state.packed_overrides[sw_u.gate_key] = (permute_packed_ggml_rows(raw_g_old, I_ff, perm_q), qt_g_old)
                        state.packed_overrides[sw_u.up_key] = (permute_packed_ggml_rows(raw_u_old, I_ff, perm_q), qt_u_old)
                        wg_hat = wg_hat[perm_q].contiguous()
                        wu_hat = wu_hat[perm_q].contiguous()
                        if sw_u.gate_bias and bg is not None:
                            bg = bg[perm_q].contiguous()
                            state.fp32_overrides[sw_u.gate_bias] = bg.detach().cpu()
                        if sw_u.up_bias and bu is not None:
                            bu = bu[perm_q].contiguous()
                            state.fp32_overrides[sw_u.up_bias] = bu.detach().cpu()
                        if dh_cache is not None:
                            dh_cache = dh_cache[..., perm_q].contiguous()
                        wd_ref_p = wd_f[:, perm_q].contiguous()
                        H_dn_p = H_dn[perm_q][:, perm_q].contiguous()
                    else:
                        wd_ref_p = wd_f
                        H_dn_p = H_dn
                    if imp_fair_out is not None and H_dn_p.shape[0] == wd_ref_p.shape[1]:
                        imp_fair_out[sw_u.down_key] = H_dn_p.diagonal().detach().float().clamp(min=1e-12).cpu()
                    state.packed_overrides[sw_u.down_key] = (raw_d, qt_dn)
                    if prev_state is None:
                        if st_d["method"].startswith("ldlq"):
                            state.n_ldlq += 1
                        else:
                            state.n_rtn_fb += 1
                    state.ldlq_stats.append({"name": sw_u.down_key, "qtype": qt_dn, **st_d})
                    if "quad_perm" in st_d:
                        state.quad_perm_logs.append({"layer": lid, "name": sw_u.down_key, "qtype": qt_dn, **st_d["quad_perm"]})
                    row_ld = _hessian_row_losses(wd_ref_p, wd_hat, H_dn_p)
                    kld_ld = 0.5 * float((row_ld * rw_d_dev).sum().item()) if rw_d_dev is not None else 0.5 * float(row_ld.sum().item())
                    state.realized_kld_by_tensor[sw_u.down_key] = kld_ld
                    state.ldlq_gain_ratio_by_tensor[sw_u.down_key] = (
                        max(0.05, min(1.0, float(st_d["h_loss_ldlq"]) / float(st_d["h_loss_rtn"])))
                        if st_d["h_loss_rtn"] > 1e-24 else 1.0
                    )
                    s_dd, s_wd_orig, s_wd_h = spectral_norm_pair(wd_ref_p, wd_hat, n_iters=6, seed=13, fast_bf16=use_bf16_fwd)
                    xr_d, xm_d = tensor_radii.get(sw_u.down_key, (1.0, 1.0))
                    state.tensor_spec_certs[sw_u.down_key] = {
                        "qtype": qt_dn, "sigma_diff": round(s_dd, 6), "sigma_orig": round(s_wd_orig, 6),
                        "sigma_hat": round(s_wd_h, 6), "eps_worst": round(s_dd * xm_d, 6), "eps_rms": round(s_dd * xr_d, 6),
                    }
                    del wd_ref_p, H_dn_p
                else:
                    wd_hat, (s_dd, _, s_wd_h) = quant_or_reuse(sw_u.down_key, wd_f, H_dn, C_dn)
                del H_dn, C_dn
            else:
                if prev_state is None:
                    state.n_copy_written += 1
                wd_hat = wd_f
                s_dd, s_wd_h = 0.0, spectral_norm_power_iter(wd_f, n_iters=20, seed=19)
                state.tensor_spec_certs[sw_u.down_key] = {
                    "qtype": alloc[sw_u.down_key], "sigma_diff": 0.0, "sigma_orig": round(s_wd_h, 6),
                    "sigma_hat": round(s_wd_h, 6), "eps_worst": 0.0, "eps_rms": 0.0,
                }
                state.realized_kld_by_tensor[sw_u.down_key] = 0.0
                for b0 in range(0, n_c, microbatch):
                    b1 = min(b0 + microbatch, n_c)
                    xm_o = X_orig[b0:b1].float()
                    xo_n = rmsnorm_exact(xm_o, nw, topo.rms_eps, sw_u.norm_offset)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        out_o, do_in = run_swiglu_op(xo_n, wg_f, wu_f, wd_f, bg, bu, bd)
                    out_o, do_in = out_o.float(), do_in.float()
                    do2 = do_in.reshape(-1, I_ff)
                    d_max_l2_t = torch.maximum(d_max_l2_t, do2.norm(dim=-1).amax())
                    d_sq_sum_t = d_sq_sum_t + (do2 * do2).sum(dtype=torch.float64)
                    if pn_w_orig is not None:
                        rms_min_post_t = torch.minimum(rms_min_post_t, torch.sqrt(out_o.pow(2).mean(dim=-1) + topo.rms_eps).amin())
                        br_o = rmsnorm_exact(out_o, pn_w_orig, topo.rms_eps, sw_u.norm_offset)
                        if ref_br_list is not None:
                            ref_br_list.append(br_o.to(torch.bfloat16).cpu())
                        X_orig[b0:b1] = (xm_o + br_o).to(torch.bfloat16)
                    else:
                        X_orig[b0:b1] = (xm_o + out_o).to(torch.bfloat16)
            d_max_l2 = float(d_max_l2_t.item())
            d_sq_sum = float(d_sq_sum_t.item())
            rms_min_post = float(rms_min_post_t.item())

            l_pre_r = rmsnorm_lipschitz_bound(nw_hat, rms_min_pre, topo.rms_eps, sw_u.norm_offset)
            l_post_r = rmsnorm_lipschitz_bound(pn_w_hat, rms_min_post, topo.rms_eps, sw_u.norm_offset) if pn_w_hat is not None else 1.0
            ffn_bnd = compute_swiglu_subblock_bound(
                s_dg, s_du, s_dd, s_wg_h, s_wu_h, s_wd_h,
                x_max_l2, math.sqrt(x_sq_sum / n_tok_tot), d_max_l2, math.sqrt(d_sq_sum / n_tok_tot),
                u_inf_max, silu_g_inf_max, l_pre_r, l_post_r,
            )

            if align_norms_ridge and pn_k and pn_w_hat is not None and ref_br_list is not None:
                u_acc, y_acc = [], []
                for idx_mb, b0 in enumerate(range(0, n_c, microbatch)):
                    b1 = min(b0 + microbatch, n_c)
                    xm_h = X_hat[b0:b1].float()
                    out_h, _ = run_swiglu_op(
                        rmsnorm_exact(xm_h, nw_hat, topo.rms_eps, sw_u.norm_offset), wg_hat, wu_hat, wd_hat, bg, bu, bd,
                        act_gate_mode=m_gf, act_up_mode=m_uf, act_down_mode=m_dn,
                    )
                    r_h = torch.rsqrt(out_h.pow(2).mean(dim=-1, keepdim=True) + topo.rms_eps)
                    u_acc.append((out_h * r_h).reshape(-1, D).cpu())
                    y_acc.append(ref_br_list[idx_mb].float().reshape(-1, D))
                u_all = torch.cat(u_acc, dim=0).to(device)
                y_all = torch.cat(y_acc, dim=0).to(device)
                pn_new, ok_pn, _ = _solve_ridge_norm_align(u_all, y_all, pn_w_hat, sw_u.norm_offset, ridge_rel=ridge_rel)
                if ok_pn:
                    pn_w_hat = pn_new
                    state.fp32_overrides[pn_k] = pn_w_hat.detach().cpu()
                del u_acc, y_acc, u_all, y_all, ref_br_list

            for b0 in range(0, n_c, microbatch):
                b1 = min(b0 + microbatch, n_c)
                xm_h = X_hat[b0:b1].float()
                if dh_cache is not None:
                    dh_q = _sim_m(dh_cache[b0:b1].float(), m_dn)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        out_h = F.linear(dh_q, wd_hat, bd)
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fwd):
                        out_h, _ = run_swiglu_op(
                            rmsnorm_exact(xm_h, nw_hat, topo.rms_eps, sw_u.norm_offset), wg_hat, wu_hat, wd_hat, bg, bu, bd,
                            act_gate_mode=m_gf, act_up_mode=m_uf, act_down_mode=m_dn,
                        )
                out_h = out_h.float()
                X_hat[b0:b1] = (xm_h + (rmsnorm_exact(out_h, pn_w_hat, topo.rms_eps, sw_u.norm_offset) if pn_w_hat is not None else out_h)).to(torch.bfloat16)
            del dh_cache, nw, nw_hat, wg_f, wu_f, wd_f, wg_hat, wu_hat, wd_hat, bg, bu, bd, pn_w_orig, pn_w_hat
            if I_ff >= 8192 and str(device).startswith("cuda"):
                torch.cuda.empty_cache()

        L_layer = op_bnd["L_total"] * ffn_bnd["L_total"]
        eps_layer_worst = ffn_bnd["L_total"] * op_bnd["eps_worst"] + ffn_bnd["eps_worst"]
        eps_layer_rms = ffn_bnd["L_total"] * op_bnd["eps_rms"] + ffn_bnd["eps_rms"]
        eps_direct_rms = sum(
            float(v["eps_rms"]) for k, v in state.tensor_spec_certs.items()
            if f".{lid}." in k
        )
        dh_out_rms = math.sqrt(float(((X_orig.float() - X_hat.float()) ** 2).sum(dim=-1).mean().item()))
        dh_out_max = float((X_orig.float() - X_hat.float()).norm(dim=-1).amax().item())
        rho_emp = dh_out_rms / max(dh_in_rms + eps_direct_rms, 1e-12)
        state.layer_lipschitz_records.append({
            "layer": lid,
            "L_layer": round(L_layer, 4),
            "L_op": round(op_bnd["L_total"], 4),
            "L_ffn": round(ffn_bnd["L_total"], 4),
            "eps_worst": round(eps_layer_worst, 4),
            "eps_rms": round(eps_layer_rms, 4),
            "eps_direct_rms": round(eps_direct_rms, 4),
            "rho_emp": round(rho_emp, 4),
            "dh_out_rms": round(dh_out_rms, 4),
            "dh_out_max": round(dh_out_max, 4),
            "lambda_weight": lambda_by_l[lid] if lid < len(lambda_by_l) else 1.0,
        })

    # Optional closed-form ridge alignment on final output_norm (absorbs final residual scale drift!)
    if align_norms_ridge and topo.output_norm_key:
        onw_orig = (
            gamma_out_new.to(device)
            if (Q_global is not None and gamma_out_new is not None)
            else store.read_tensor_fp32(topo.output_norm_key, device=device)
        )
        onw_hat = state.fp32_overrides[topo.output_norm_key].to(device) if topo.output_norm_key in state.fp32_overrides else onw_orig
        D_f = X_orig.shape[-1]
        u_acc, y_acc = [], []
        for b0 in range(0, n_c, microbatch):
            b1 = min(b0 + microbatch, n_c)
            xo = X_orig[b0:b1].float()
            xh = X_hat[b0:b1].float()
            yo = rmsnorm_exact(xo, onw_orig, topo.rms_eps, topo.norm_offset)
            rh = torch.rsqrt(xh.pow(2).mean(dim=-1, keepdim=True) + topo.rms_eps)
            u_acc.append((xh * rh).reshape(-1, D_f).cpu())
            y_acc.append(yo.reshape(-1, D_f).cpu())
        u_all = torch.cat(u_acc, dim=0).to(device)
        y_all = torch.cat(y_acc, dim=0).to(device)
        onw_new, ok_onw, _ = _solve_ridge_norm_align(u_all, y_all, onw_hat, topo.norm_offset, ridge_rel=ridge_rel)
        if ok_onw:
            state.fp32_overrides[topo.output_norm_key] = onw_new.detach().cpu()
        del u_acc, y_acc, u_all, y_all, onw_orig, onw_hat

    # Untied output.weight (if present)
    if topo.output_key and topo.output_key in alloc and not is_copy_tensor(topo.output_key):
        out_nw = (
            state.fp32_overrides[topo.output_norm_key].to(device)
            if (topo.output_norm_key and topo.output_norm_key in state.fp32_overrides)
            else (store.read_tensor_fp32(topo.output_norm_key, device=device) if topo.output_norm_key else None)
        )
        D_f = X_hat.shape[-1]
        m_lm_out = _act_m(topo.output_key)
        H_fin = torch.zeros((D_f, D_f), device=device, dtype=torch.float32)
        C_fin = torch.zeros((D_f, D_f), device=device, dtype=torch.float32)
        for b0 in range(0, n_c, microbatch):
            b1 = min(b0 + microbatch, n_c)
            ho = (rmsnorm_exact(X_orig[b0:b1].float(), out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else X_orig[b0:b1].float()).reshape(-1, D_f)
            hh = _sim_m((rmsnorm_exact(X_hat[b0:b1].float(), out_nw, topo.rms_eps, topo.norm_offset) if out_nw is not None else X_hat[b0:b1].float()).reshape(-1, D_f), m_lm_out)
            H_fin.addmm_(hh.T, hh)
            C_fin.addmm_((ho - hh).T, hh)
        H_fin /= n_tok_tot
        C_fin /= n_tok_tot
        H_fin = _reg_h(H_fin, topo.output_key)
        w_out = store.read_tensor_fp32(topo.output_key, device=device)
        if Q_global is not None:
            if out_nw is not None:
                _, [w_out] = absorb_prenorm_scale(out_nw, [w_out], norm_offset=topo.norm_offset)
            w_out = w_out @ Q_global.T
        _, _ = quant_or_reuse(topo.output_key, w_out, H_fin, C_fin)
        del H_fin, C_fin, w_out, out_nw

    # Remaining quantizable tensors not in standard units
    for name, qt in alloc.items():
        if name in state.packed_overrides or is_copy_tensor(name) or name == topo.embd_key or name == topo.output_key:
            continue
        wt = store.read_tensor_fp32(name, device=device)
        state.packed_overrides[name] = (pack_ggml_tensor(wt, qt, refine_iters=refine_iters), qt)
        del wt

    state.final_dh_rms = math.sqrt(float(((X_orig.float() - X_hat.float()) ** 2).sum(dim=-1).mean().item()))
    state.final_dh_max = float((X_orig.float() - X_hat.float()).norm(dim=-1).amax().item())
    state.final_h_rms = math.sqrt(float((X_orig.float() ** 2).sum(dim=-1).mean().item()))
    del X_orig, X_hat
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return state


# ---------------------------------------------------------------------------
# 4. Coupled End-to-End Checkpointed F32 `norm_w` Chain Alignment (KL Distillation!)
# ---------------------------------------------------------------------------
def optimize_f32_norms_kl_distill(
    store: GGUFWeightStore,
    specs: dict[str, TensorSpec],
    graph: ArchGraph,
    fwd_cfg: dict[str, Any],
    base_state: CandidateState,
    train_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    ref_train_h_cpu: torch.Tensor,
    ref_val_h_cpu: torch.Tensor,
    ref_out_nw_cpu: torch.Tensor | None,
    ref_reader: LayeredWeightReader,
    n_steps: int = 8,
    lr: float = 0.0015,
    l2_reg: float = 0.05,
    max_rel_shift: float = 0.08,
    microbatch: int = 2,
    device: str = "cuda",
) -> tuple[CandidateState, dict[str, Any]]:
    """
    End-to-end checkpointed KL-distillation over ONLY unquantized F32 1D norm vectors
    (`attn_norm`, `ffn_norm`, `post_attention_norm`, `post_ffw_norm`, `attn_q_norm`, `attn_k_norm`, `output_norm`):
      - Parameterized in scale-invariant multiplicative coordinates:
            gamma_eff = gamma_eff_0 * (1 + delta),   |delta| <= max_rel_shift
        so small norms (0.05) and large norms (10.0) step smoothly at identical relative rate!
      - Zero extra bytes, zero quantization error, zero runtime latency impact, 100% Rust `disk-quant` valid!
      - Strongly L2 regularized (`l2_reg` on `delta`) AND strictly gated on disjoint `val_chunks`!
    """
    t0 = time.perf_counter()
    topo = graph.topology
    sc_by_l = {u.layer_id: u for u in graph.shortconv_units}
    at_by_l = {u.layer_id: u for u in graph.attn_units}
    sw_by_l = {u.layer_id: u for u in graph.swiglu_units}

    # Enumerate all F32 1D norm keys across the model
    norm_keys: list[str] = []
    for lid in range(topo.n_layers):
        for u in (sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)):
            if u is not None and u.norm_key not in norm_keys:
                norm_keys.append(u.norm_key)
        if lid in at_by_l:
            au = at_by_l[lid]
            for qk in (au.q_norm_key, au.k_norm_key):
                if qk and qk not in norm_keys:
                    norm_keys.append(qk)
        for kind in ("op", "ffn"):
            pk = _opt_post_norm_key(specs, topo.naming, lid, kind)
            if pk and pk not in norm_keys:
                norm_keys.append(pk)
    if topo.output_norm_key and topo.output_norm_key not in norm_keys:
        norm_keys.append(topo.output_norm_key)

    cand = base_state.shallow_clone()
    reader = cand.make_reader(store, specs)

    # Anchor initial F32 norm values in scale-invariant multiplicative coords: gamma_eff = g0_eff * (1 + delta)
    g_init_eff: dict[str, torch.Tensor] = {}
    delta_cur: dict[str, torch.Tensor] = {}
    m_adam: dict[str, torch.Tensor] = {}
    v_adam: dict[str, torch.Tensor] = {}
    for k in norm_keys:
        v0 = reader.read_fp32(k, device="cpu").clone()
        eff0 = (v0 + topo.norm_offset) if topo.norm_offset != 0.0 else v0
        g_init_eff[k] = eff0
        delta_cur[k] = torch.zeros_like(eff0)
        m_adam[k] = torch.zeros_like(eff0)
        v_adam[k] = torch.zeros_like(eff0)

    def _delta_to_stored(k: str, d_t: torch.Tensor) -> torch.Tensor:
        eff = g_init_eff[k] * (1.0 + d_t)
        return (eff - topo.norm_offset) if topo.norm_offset != 0.0 else eff

    n_c, T = train_chunks.shape
    D = specs[topo.embd_key].shape[-1]
    n_tok_tot = float(n_c * T)
    rope_freqs = reader.read_fp32("rope_freqs.weight", device) if fwd_cfg["has_rope_freqs"] else None
    rope_cache: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = {}
    lm_key = topo.output_key if topo.output_key else topo.embd_key

    best_val_kld = float(base_state.val_metrics.get("mean_kld", float("inf")))
    best_delta_snap = {k: v.clone() for k, v in delta_cur.items()}
    best_val_metrics = dict(base_state.val_metrics)
    step_logs: list[dict[str, Any]] = []

    bytes_per_seq = max(topo.n_layers, 1) * T * D * 4
    outer_batch = max(1, min(n_c, int((400 * 1024 * 1024) // max(bytes_per_seq, 1))))

    beta1, beta2, eps_a = 0.9, 0.99, 1e-8
    eff_lr = lr
    prev_train_kld = float("inf")
    no_imp_streak = 0

    for step in range(1, n_steps + 1):
        for k in norm_keys:
            cand.fp32_overrides[k] = _delta_to_stored(k, delta_cur[k])
        reader = cand.make_reader(store, specs)
        grads_cpu = {k: torch.zeros_like(delta_cur[k]) for k in norm_keys}
        train_kl_sum = 0.0

        for ob0 in range(0, n_c, outer_batch):
            ob1 = min(ob0 + outer_batch, n_c)
            nb = ob1 - ob0
            sub_chunks = train_chunks[ob0:ob1]

            ckpts_cpu: list[torch.Tensor] = []
            with torch.no_grad():
                w_emb = reader.read_fp32(topo.embd_key, device)
                X = w_emb[sub_chunks.to(device)].float()
                del w_emb
                for lid in range(topo.n_layers):
                    ckpts_cpu.append(X.cpu())
                    sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
                    lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
                    cos, sin, win = (None, None, 0)
                    if at_u is not None:
                        cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
                    for b0 in range(0, nb, max(microbatch, 4)):
                        b1 = min(b0 + max(microbatch, 4), nb)
                        X[b0:b1], _ = _forward_layer_diff(
                            X[b0:b1], lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"]
                        )
                    del lw
                X_fin_cpu = X.cpu()
                del X

            G_cur_cpu = torch.empty((nb, T, D), dtype=torch.float32)
            w_lm = reader.read_fp32(lm_key, device)
            w_lm_ref = ref_reader.read_fp32(lm_key, device)
            out_nw_ref = ref_out_nw_cpu.to(device=device, dtype=torch.float32) if ref_out_nw_cpu is not None else None
            onw_t = cand.fp32_overrides[topo.output_norm_key].to(device).requires_grad_(True) if topo.output_norm_key else None

            for b0 in range(nb):
                b1 = b0 + 1
                x_fin = X_fin_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
                with torch.enable_grad():
                    h_n = rmsnorm_diff(x_fin, onw_t, topo.rms_eps, topo.norm_offset) if onw_t is not None else x_fin
                    with torch.no_grad():
                        log_p_cur = F.log_softmax(F.linear(h_n.detach(), w_lm), dim=-1)
                        p_cur = log_p_cur.exp()
                        hr = ref_train_h_cpu[ob0 + b0 : ob0 + b1].to(device=device, dtype=torch.float32)
                        if out_nw_ref is not None:
                            hr = rmsnorm_diff(hr, out_nw_ref, topo.rms_eps, topo.norm_offset)
                        log_p_ref = F.log_softmax(F.linear(hr, w_lm_ref), dim=-1)
                        p_ref = log_p_ref.exp()
                        train_kl_sum += float((p_ref * (log_p_ref - log_p_cur)).sum().clamp(min=0.0).item())
                        g_h_n = torch.matmul((p_cur - p_ref) / n_tok_tot, w_lm)
                        del log_p_cur, p_cur, hr, log_p_ref, p_ref
                    if onw_t is not None:
                        gx, gonw = torch.autograd.grad(h_n, [x_fin, onw_t], grad_outputs=g_h_n)
                        grads_cpu[topo.output_norm_key] += gonw.detach().cpu()
                    else:
                        gx = torch.autograd.grad(h_n, x_fin, grad_outputs=g_h_n)[0]
                    G_cur_cpu[b0:b1] = gx.detach().cpu()
                del x_fin, h_n, g_h_n
            del w_lm, w_lm_ref, out_nw_ref, onw_t, X_fin_cpu

            for lid in range(topo.n_layers - 1, -1, -1):
                sc_u, at_u, sw_u = sc_by_l.get(lid), at_by_l.get(lid), sw_by_l.get(lid)
                lw = _load_layer_weights(reader, specs, topo, lid, sc_u, at_u, sw_u, device)
                cos, sin, win = (None, None, 0)
                if at_u is not None:
                    cos, sin, win = _get_layer_rope_and_swa(lid, T, at_u.head_dim, fwd_cfg, rope_freqs, rope_cache, device)
                x_layer_cpu = ckpts_cpu[lid]

                layer_norm_pairs: list[tuple[str, torch.Tensor]] = []
                if "op" in lw:
                    u_op = sc_u if sc_u is not None else at_u
                    assert u_op is not None
                    lw["op"]["nw"] = lw["op"]["nw"].detach().requires_grad_(True)
                    layer_norm_pairs.append((u_op.norm_key, lw["op"]["nw"]))
                    if lw["op"]["pn_w"] is not None and lw["op"]["pn_k"]:
                        lw["op"]["pn_w"] = lw["op"]["pn_w"].detach().requires_grad_(True)
                        layer_norm_pairs.append((lw["op"]["pn_k"], lw["op"]["pn_w"]))
                    if at_u is not None:
                        if lw["op"]["qn"] is not None and at_u.q_norm_key:
                            lw["op"]["qn"] = lw["op"]["qn"].detach().requires_grad_(True)
                            layer_norm_pairs.append((at_u.q_norm_key, lw["op"]["qn"]))
                        if lw["op"]["kn"] is not None and at_u.k_norm_key:
                            lw["op"]["kn"] = lw["op"]["kn"].detach().requires_grad_(True)
                            layer_norm_pairs.append((at_u.k_norm_key, lw["op"]["kn"]))
                if "ffn" in lw and sw_u is not None:
                    lw["ffn"]["nw"] = lw["ffn"]["nw"].detach().requires_grad_(True)
                    layer_norm_pairs.append((sw_u.norm_key, lw["ffn"]["nw"]))
                    if lw["ffn"]["pn_w"] is not None and lw["ffn"]["pn_k"]:
                        lw["ffn"]["pn_w"] = lw["ffn"]["pn_w"].detach().requires_grad_(True)
                        layer_norm_pairs.append((lw["ffn"]["pn_k"], lw["ffn"]["pn_w"]))

                n_tensors = [t for _, t in layer_norm_pairs]
                for b0 in range(0, nb, microbatch):
                    b1 = min(b0 + microbatch, nb)
                    x_in = x_layer_cpu[b0:b1].to(device=device, dtype=torch.float32).requires_grad_(True)
                    g_out = G_cur_cpu[b0:b1].to(device=device, dtype=torch.float32)
                    with torch.enable_grad():
                        x_out, _ = _forward_layer_diff(
                            x_in, lw, topo, sc_u, at_u, sw_u, cos, sin, win, fwd_cfg["rope_neox"]
                        )
                        gs = torch.autograd.grad(x_out, [x_in] + n_tensors, grad_outputs=g_out, allow_unused=True)
                    G_cur_cpu[b0:b1] = gs[0].detach().cpu() if gs[0] is not None else 0.0
                    for (nk, _), g_n in zip(layer_norm_pairs, gs[1:]):
                        if g_n is not None:
                            grads_cpu[nk] += g_n.detach().cpu()
                    del x_in, g_out, x_out, gs
                ckpts_cpu[lid] = torch.empty(0)
                del lw
            del G_cur_cpu, ckpts_cpu
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()

        train_kld = train_kl_sum / n_tok_tot
        # Auto-backtrack if train_kld ever spikes (prevents overshoot!)
        if step > 1 and train_kld > prev_train_kld * 1.15:
            eff_lr *= 0.35
            for k in norm_keys:
                delta_cur[k] = best_delta_snap[k].clone()
                m_adam[k].zero_()
                v_adam[k].zero_()
            continue
        prev_train_kld = train_kld

        # Scale-invariant multiplicative gradient: d KL / d delta = g0_eff * (d KL / d gamma)
        # Global gradient-norm clip + cosine LR decay + L2 anchor on delta!
        step_lr = eff_lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(n_steps, 1)))
        bc1 = 1.0 - (beta1 ** step)
        bc2 = 1.0 - (beta2 ** step)
        for k in norm_keys:
            g_delta = grads_cpu[k] * g_init_eff[k] + l2_reg * delta_cur[k]
            if not bool(torch.isfinite(g_delta).all().item()):
                continue
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g_delta
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g_delta * g_delta)
            m_hat = m_adam[k] / bc1
            v_hat = v_adam[k] / bc2
            upd = delta_cur[k] - step_lr * m_hat / (torch.sqrt(v_hat) + eps_a)
            delta_cur[k] = torch.clamp(upd, -max_rel_shift, max_rel_shift)

        # Evaluate on disjoint held-out val_chunks after EVERY step (costs only ~1.5s!)
        for k in norm_keys:
            cand.fp32_overrides[k] = _delta_to_stored(k, delta_cur[k])
        vm = evaluate_validation_kld(
            cand.make_reader(store, specs), graph, fwd_cfg, val_chunks,
            ref_val_h_cpu, ref_out_nw_cpu, ref_reader=ref_reader, device=device,
        )
        improved = vm["mean_kld"] < best_val_kld
        if improved:
            best_val_kld = vm["mean_kld"]
            best_delta_snap = {k: v.clone() for k, v in delta_cur.items()}
            best_val_metrics = dict(vm)
            no_imp_streak = 0
        else:
            no_imp_streak += 1
            eff_lr *= 0.45
            # Reset to best snapshot on non-improvement so next step searches at halved LR from best!
            for k in norm_keys:
                delta_cur[k] = best_delta_snap[k].clone()
                m_adam[k].zero_()
                v_adam[k].zero_()
        step_logs.append({
            "step": step, "train_kld": round(train_kld, 6),
            "val_mean_kld": vm["mean_kld"], "val_p99_kld": vm["p99_kld"],
            "val_top1_pct": vm["top1_pct"], "improved": improved,
        })
        if no_imp_streak >= 3:
            break

    for k in norm_keys:
        cand.fp32_overrides[k] = _delta_to_stored(k, best_delta_snap[k])
    cand.val_metrics = best_val_metrics
    info = {
        "n_norm_tensors": len(norm_keys),
        "total_norm_scalars": sum(int(v.numel()) for v in g_init_eff.values()),
        "steps_run": len(step_logs),
        "start_val_kld": base_state.val_metrics.get("mean_kld"),
        "best_val_kld": best_val_kld,
        "val_delta_pct": round((best_val_kld - base_state.val_metrics.get("mean_kld", best_val_kld)) / max(base_state.val_metrics.get("mean_kld", 1e-12), 1e-12) * 100.0, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "trajectory": step_logs,
    }
    return cand, info


# ---------------------------------------------------------------------------
# 5. Dynamic Round-2 Bit Reallocation via Post-Quantization Output-Fisher
# ---------------------------------------------------------------------------
def reallocate_mckp_round2(
    raw_items_base: list[dict[str, Any]],
    gamma_r1: dict[str, torch.Tensor],
    gamma_r2: dict[str, torch.Tensor],
    ldlq_gain_ratio: dict[str, float],
    target_bpw: float,
    speed_beta: float,
    target_lat_us: float | None = None,
    disabled_qtypes: list[str] | None = None,
    max_spectral_bound: float | None = None,
    lat_speedup_frac: float | None = None,
    spectral_blend: float = 0.0,
) -> tuple[dict[str, str], dict[str, Any]]:
    """
    Re-score MCKP options for Round 2 using damped post-quantization Output-Fisher shift
    `sqrt(sum(gamma_r2) / sum(gamma_r1))` (clamped gently to [0.65, 1.60]) strictly inside
    the EXACT same `target_bpw` & Blackwell latency budget!
    """
    updated_items: list[dict[str, Any]] = []
    for it in raw_items_base:
        name = it["name"]
        g1 = gamma_r1.get(name)
        g2 = gamma_r2.get(name)
        if g1 is not None and g2 is not None:
            s1 = float(g1.sum().item())
            s2 = float(g2.sum().item())
            ratio_g = math.sqrt(max(s2, 1e-30) / max(s1, 1e-30))
            ratio_g = min(max(ratio_g, 0.65), 1.60)
        else:
            ratio_g = 1.0

        new_opts = []
        for o in it["options"]:
            if o.get("is_copy"):
                new_opts.append(dict(o))
            else:
                new_opts.append({**o, "fisher_kld": float(o.get("fisher_kld", 0.0)) * ratio_g})
        updated_items.append({**it, "options": new_opts})

    scored = score_raw_items(updated_items, spectral_blend=spectral_blend, use_fisher=True)
    return solve_mckp_2d(
        scored,
        target_bpw=target_bpw,
        speed_beta=speed_beta,
        target_lat_us=target_lat_us,
        disabled_qtypes=disabled_qtypes,
        max_spectral_bound=max_spectral_bound,
        lat_speedup_frac=lat_speedup_frac,
    )
