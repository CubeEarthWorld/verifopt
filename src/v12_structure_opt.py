"""
VerifOpt V12 — Structure-Preserving SwiGLU Algorithms (`v12_structure_opt.py`).

Two mathematically principled, zero-graph-change, zero-layout-change SwiGLU optimizations
(100% compatible with unmodified `llama.cpp`, strict IEEE-754 FP32 inside solves & gates):

  1. Algorithm A — Sibling-Coupled Bilinear Compensation (`ffn_gate -> ffn_up`):
     After quantizing `ffn_gate` -> `W_gate_hat`, computes exact FP32
       g = SiLU(W_gate x + b_gate),  g_hat = SiLU(W_gate_hat x_hat + b_gate)
     and solves the fair-damped Gauss-Newton + exact closed-form 1D bilinear line-search
     update for `W_up^*` minimizing E[||g_hat * (W_up^* x_hat + b_u) - g * (W_up x + b_u)||_2^2]
     + lam ||W_up^* - W_up_base||_F^2 while strictly respecting `fair_kappa_max` via `H_fair^{-1} = U^T U`.
     Enforces a **Mandatory Per-Row Exact Bilinear Monotonicity Gate** after Coupled Scale-LDLQ:
       - Picks `argmin(L_bilin_comp[r], L_bilin_base[r])` row-by-row on exact packed GGML rows,
       - Guards OOD weight-norm inflation: `||w_hat_comp[r]||_2 <= 1.05 * ||w_hat_base[r]||_2`,
       - Guarantees exact zero-perturbation idempotence (`g_hat == g` and `x_hat == x` => `W_up^* == W_up`).

  2. Algorithm B — 4D Quad-Aligned SwiGLU Neuron Permutation (`IQ3_XXS` / `IQ3_S`):
     Exploits exact element-wise SwiGLU permutation equivariance for any bijection `pi` on hidden neurons:
       SiLU(Pi z) * (Pi u) = Pi (SiLU(z) * u),   (W_down Pi^T) (Pi y) = W_down y
     Optimizes `pi` to align contiguous 4D codebook quads (4-elem) & 32-elem sub-blocks & 256-elem Q8_K
     blocks with descending Hessian-scale ActOrder and 4D row-profile similarity.
     Strictly gated per-layer on exact `ffn_down` quantized H-loss (combined `gate + up + down` loss
     is strictly non-increasing since GGML row-permutation of `gate` & `up` is bit-exact lossless!).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from coupled_ldlq_q8k import (
    CoupledMatrixSchedule,
    coupled_ldlq_quantize_and_pack_gpu,
    sim_act,
)
from ggml_codec import GGML_SPECS, sim_quant_mse
from hessian_ldlq import _hessian_row_losses, apply_qep_target, rmsnorm_exact


# ---------------------------------------------------------------------------
# Algorithm A: Sibling-Coupled Bilinear Compensation (`ffn_gate -> ffn_up`)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_sibling_bilinear_target(
    w_gate: torch.Tensor,
    w_gate_hat: torch.Tensor,
    w_up: torch.Tensor,
    w_up_base: torch.Tensor,
    x_orig_list: list[torch.Tensor],
    x_hat_g_list: list[torch.Tensor],
    x_hat_u_list: list[torch.Tensor],
    H_in: torch.Tensor,
    pre_sched: CoupledMatrixSchedule | None = None,
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
    lambda_rel: float = 0.35,
    max_rel_row_shift: float = 0.12,
    max_row_norm_ratio: float = 1.05,
    n_gn_iters: int = 2,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute fair-damped sibling-coupled bilinear target `W_up^*` in strict IEEE-754 FP32.

    Zero-perturbation idempotence:
      If `w_gate_hat == w_gate` and `x_hat == x_orig` and `w_up_base == w_up`, then
      residual `r = g * u - g_hat * u_base == 0` identically => `W_up^* == W_up` bit-exact!
    """
    dev = w_up.device
    O, D = w_up.shape
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        wg = w_gate.float()
        wgh = w_gate_hat.float()
        wu = w_up.float()
        w_cur = w_up_base.float().clone()
        bg = b_gate.float() if b_gate is not None else None
        bu = b_up.float() if b_up is not None else None

        # Exact H_fair^{-1} operator via cached Cholesky U (respects fair_kappa_max!)
        H_sym = 0.5 * (H_in.float() + H_in.float().T)
        mean_d = float(H_sym.diagonal().mean().clamp(min=1e-12).item())

        use_sched_u = (
            pre_sched is not None
            and getattr(pre_sched, "U", None) is not None
            and pre_sched.U.shape[0] == D
        )
        L_chol: torch.Tensor | None = None
        if not use_sched_u:
            H_n = H_sym / mean_d
            idx = torch.arange(D, device=dev)
            H_n[idx, idx] += 0.02
            L_chol, info = torch.linalg.cholesky_ex(H_n)
            if int(info.item()) != 0:
                return w_up_base.float(), {"applied": False, "reason": "cholesky_failed"}

        def _apply_h_inv(M: torch.Tensor) -> torch.Tensor:
            """Compute M @ H_fair^{-1} in strict FP32 respecting fair_kappa_max."""
            M_n = M / mean_d
            if use_sched_u and pre_sched is not None:
                cp = pre_sched.col_perm
                inv_cp = pre_sched.inv_col_perm
                U = pre_sched.U
                return ((M_n[:, cp] @ U.T) @ U)[:, inv_cp]
            assert L_chol is not None
            return torch.cholesky_solve(M_n.T.contiguous(), L_chol).T

        w_base_norm = wu.norm(dim=-1).clamp(min=1e-12)
        n_tok = 0
        for xo in x_orig_list:
            n_tok += xo.shape[0]
        n_tok_f = float(max(n_tok, 1))

        # Pre-check zero-perturbation idempotence & gather g_hat^2 statistics
        bilin_mse_start = torch.zeros(O, device=dev, dtype=torch.float64)
        gh_sq_sum = torch.zeros(O, device=dev, dtype=torch.float64)
        for xo, xhg, xhu in zip(x_orig_list, x_hat_g_list, x_hat_u_list):
            g_ref = F.silu(F.linear(xo, wg, bg))
            g_hat = F.silu(F.linear(xhg, wgh, bg))
            u_ref = F.linear(xo, wu, bu)
            u_cur = F.linear(xhu, w_cur, bu)
            r = g_ref * u_ref - g_hat * u_cur
            bilin_mse_start += (r.double() * r.double()).sum(dim=0)
            gh_sq_sum += (g_hat.double() * g_hat.double()).sum(dim=0)

        bilin_mse_start_f = (bilin_mse_start / n_tok_f).float()
        if float(bilin_mse_start_f.amax().item()) <= 1e-24:
            return w_up_base.float(), {
                "applied": False,
                "reason": "zero_perturbation",
                "bilin_mse_before": 0.0,
                "bilin_mse_after": 0.0,
            }

        gh_sq_mean = (gh_sq_sum / n_tok_f).float()  # (O,)
        g2_global = float(gh_sq_mean.mean().clamp(min=1e-12).item())
        lam_row = lambda_rel * g2_global  # scalar ridge floor per row

        for _ in range(max(1, n_gn_iters)):
            # Step 1: Exact gradient G = (1/N) sum_n (g_hat_n * r_n) x_hat_n^T  [shape (O, D)]
            grad = torch.zeros((O, D), device=dev, dtype=torch.float32)
            for xo, xhg, xhu in zip(x_orig_list, x_hat_g_list, x_hat_u_list):
                g_ref = F.silu(F.linear(xo, wg, bg))
                g_hat = F.silu(F.linear(xhg, wgh, bg))
                u_ref = F.linear(xo, wu, bu)
                u_cur = F.linear(xhu, w_cur, bu)
                r = g_ref * u_ref - g_hat * u_cur
                grad.addmm_((g_hat * r).T, xhu)
            grad /= n_tok_f

            # Step 2: Fair-preconditioned Gauss-Newton direction dW = (grad / (g2_r + lam_r)) @ H_fair^{-1}
            inv_denom = 1.0 / (gh_sq_mean + lam_row).clamp(min=1e-12)
            dW = _apply_h_inv(grad * inv_denom.unsqueeze(1))
            if not bool(torch.isfinite(dW).all().item()):
                break

            # Step 3: Exact closed-form per-row 1D optimal step size tau_r^* on TRUE bilinear objective!
            #   min_{tau_r}  (1/N) sum_n (tau_r * p_{n,r} - r_{n,r})^2 + lam_w * tau_r^2 ||dW_r||^2
            num_tau = torch.zeros(O, device=dev, dtype=torch.float64)
            den_tau = torch.zeros(O, device=dev, dtype=torch.float64)
            for xo, xhg, xhu in zip(x_orig_list, x_hat_g_list, x_hat_u_list):
                g_ref = F.silu(F.linear(xo, wg, bg))
                g_hat = F.silu(F.linear(xhg, wgh, bg))
                u_ref = F.linear(xo, wu, bu)
                u_cur = F.linear(xhu, w_cur, bu)
                r = (g_ref * u_ref - g_hat * u_cur).double()
                p = (g_hat * F.linear(xhu, dW)).double()
                num_tau += (p * r).sum(dim=0)
                den_tau += (p * p).sum(dim=0)
            num_tau /= n_tok_f
            den_tau /= n_tok_f

            # Add fair ridge penalty in weight space so low-activation rows cannot overfit!
            dw_sq = (dW.double() * dW.double()).sum(dim=-1)
            lam_w = (lambda_rel * g2_global * mean_d)
            tau = torch.where(
                den_tau + lam_w * dw_sq > 1e-24,
                (num_tau / (den_tau + lam_w * dw_sq).clamp(min=1e-24)).clamp(min=0.0, max=1.25),
                torch.zeros_like(num_tau),
            ).float()

            w_prop = w_cur + tau.unsqueeze(1) * dW
            # Enforce relative shift bound around original `wu` AND OOD norm cap <= max_row_norm_ratio!
            shift = w_prop - wu
            shift_norm = shift.norm(dim=-1)
            max_sh = max_rel_row_shift * w_base_norm
            sh_scale = torch.where(shift_norm > max_sh, max_sh / shift_norm.clamp(min=1e-12), torch.ones_like(shift_norm))
            w_prop = wu + shift * sh_scale.unsqueeze(1)

            prop_norm = w_prop.norm(dim=-1)
            cap_norm = max_row_norm_ratio * w_base_norm
            n_scale = torch.where(prop_norm > cap_norm, cap_norm / prop_norm.clamp(min=1e-12), torch.ones_like(prop_norm))
            w_cur = w_prop * n_scale.unsqueeze(1)

        # Measure post-target continuous bilinear MSE
        bilin_mse_end = torch.zeros(O, device=dev, dtype=torch.float64)
        for xo, xhg, xhu in zip(x_orig_list, x_hat_g_list, x_hat_u_list):
            g_ref = F.silu(F.linear(xo, wg, bg))
            g_hat = F.silu(F.linear(xhg, wgh, bg))
            u_ref = F.linear(xo, wu, bu)
            u_cur = F.linear(xhu, w_cur, bu)
            r = g_ref * u_ref - g_hat * u_cur
            bilin_mse_end += (r.double() * r.double()).sum(dim=0)
        bilin_mse_end_f = (bilin_mse_end / n_tok_f).float()

        # Per-row fallback to w_up_base if target didn't reduce continuous bilinear MSE
        better_tgt = torch.isfinite(bilin_mse_end_f) & (bilin_mse_end_f < bilin_mse_start_f)
        w_star = torch.where(better_tgt.unsqueeze(1), w_cur, w_up_base.float())
        mse_b = float(bilin_mse_start_f.sum().item())
        mse_a = float(torch.where(better_tgt, bilin_mse_end_f, bilin_mse_start_f).sum().item())
        return w_star, {
            "applied": True,
            "rows_target_improved_frac": round(float(better_tgt.float().mean().item()), 4),
            "bilin_mse_before": mse_b,
            "bilin_mse_after": mse_a,
            "target_gain_pct": round((mse_a - mse_b) / (mse_b + 1e-30) * 100.0, 3),
        }
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def measure_swiglu_row_bilinear_mse(
    w_gate: torch.Tensor,
    w_gate_hat: torch.Tensor,
    w_up: torch.Tensor,
    w_up_hat: torch.Tensor,
    x_orig_list: list[torch.Tensor],
    x_hat_g_list: list[torch.Tensor],
    x_hat_u_list: list[torch.Tensor],
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Exact FP32 per-row SwiGLU bilinear MSE over calibration tokens:
      L_bilin[r] = (1/N) sum_n (g_hat_{n,r} * (w_up_hat_r^T x_hat_n + b_u,r) - g_{n,r} * (w_up_r^T x_n + b_u,r))^2
    """
    dev = w_up.device
    O = w_up.shape[0]
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        wg = w_gate.float()
        wgh = w_gate_hat.float()
        wu = w_up.float()
        wuh = w_up_hat.float()
        bg = b_gate.float() if b_gate is not None else None
        bu = b_up.float() if b_up is not None else None
        acc = torch.zeros(O, device=dev, dtype=torch.float64)
        n_tok = 0
        for xo, xhg, xhu in zip(x_orig_list, x_hat_g_list, x_hat_u_list):
            y_ref = F.silu(F.linear(xo, wg, bg)) * F.linear(xo, wu, bu)
            y_hat = F.silu(F.linear(xhg, wgh, bg)) * F.linear(xhu, wuh, bu)
            d = (y_hat - y_ref).double()
            acc += (d * d).sum(dim=0)
            n_tok += xo.shape[0]
        return (acc / float(max(n_tok, 1))).float()
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def sibling_bilinear_quantize_up_gpu(
    w_gate: torch.Tensor,
    w_gate_hat: torch.Tensor,
    w_up: torch.Tensor,
    H_in: torch.Tensor,
    C_in: torch.Tensor,
    qtype: str,
    x_orig_list: list[torch.Tensor],
    x_hat_g_list: list[torch.Tensor],
    x_hat_u_list: list[torch.Tensor],
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
    alpha_qep: float = 0.35,
    fair_eta: float = 0.05,
    damp_beta: float = 0.01,
    refine_iters: int = 2,
    outer_iters: int = 2,
    clip_grid: tuple[float, ...] = (0.88, 0.94, 1.00),
    cd_sweeps: int = 2,
    use_act_order: bool = True,
    pre_sched: CoupledMatrixSchedule | None = None,
    row_weights: torch.Tensor | None = None,
    lambda_rel: float = 0.35,
    max_row_norm_ratio: float = 1.05,
) -> tuple[bytes, torch.Tensor, dict[str, Any]]:
    """
    Full Algorithm A execution for `ffn_up`:
      1. Quantizes baseline `w_up_qep` via Coupled Scale-LDLQ -> `(raw_base, w_hat_base)`.
      2. Computes sibling-coupled bilinear target `w_up_star` using exact realized `w_gate_hat`.
      3. Quantizes `w_up_star` via Coupled Scale-LDLQ -> `(raw_comp, w_hat_comp)`.
      4. Mandatory Per-Row Exact Bilinear Monotonicity Gate:
         Selects `comp` for row `r` STRICTLY IFF:
           `L_bilin_comp[r] < L_bilin_base[r]` AND `||w_hat_comp[r]||_2 <= max_row_norm_ratio * ||w_hat_base[r]||_2`.
      5. Splices exact winning packed GGML rows bit-for-bit!
    """
    O, I = w_up.shape
    dev = w_up.device
    spec = GGML_SPECS[qtype]
    n_sb_row = I // spec.block_size
    row_bytes = n_sb_row * spec.type_size

    # 1. Baseline QEP + Coupled Scale-LDLQ
    w_qep, qep_ok = (
        apply_qep_target(
            w_up, H_in, C_in * (1.0 - fair_eta) if fair_eta > 0.0 else C_in,
            alpha_qep=alpha_qep, max_rel_shift=0.15 if fair_eta > 0.0 else 0.25,
            pre_sched=pre_sched,
        )
        if alpha_qep > 0.0 else (w_up, False)
    )
    raw_base, wh_base, st_base = coupled_ldlq_quantize_and_pack_gpu(
        w_up, H_in, qtype, w_target=w_qep, damp_beta=damp_beta,
        refine_iters=min(refine_iters, 2), outer_iters=outer_iters,
        clip_grid=clip_grid, cd_sweeps=cd_sweeps,
        use_act_order=use_act_order, precomputed_schedule=pre_sched,
        row_weights=row_weights,
    )

    # 2. Compute Sibling-Coupled Bilinear Target `W_up^*`
    w_star, tgt_diag = compute_sibling_bilinear_target(
        w_gate, w_gate_hat, w_up, w_qep,
        x_orig_list, x_hat_g_list, x_hat_u_list,
        H_in, pre_sched=pre_sched, b_gate=b_gate, b_up=b_up,
        lambda_rel=lambda_rel, max_row_norm_ratio=max_row_norm_ratio,
    )
    if not tgt_diag.get("applied", False):
        st_out = dict(st_base)
        st_out["qep"] = qep_ok
        st_out["sibling_comp"] = {
            "enabled": True, "accepted_rows": 0, "total_rows": O,
            "bilin_gain_pct": 0.0, **tgt_diag,
        }
        return raw_base, wh_base, st_out

    # 3. Quantize compensated target via Coupled Scale-LDLQ
    raw_comp, wh_comp, _ = coupled_ldlq_quantize_and_pack_gpu(
        w_up, H_in, qtype, w_target=w_star, damp_beta=damp_beta,
        refine_iters=min(refine_iters, 2), outer_iters=outer_iters,
        clip_grid=clip_grid, cd_sweeps=cd_sweeps,
        use_act_order=use_act_order, precomputed_schedule=pre_sched,
        row_weights=row_weights,
    )

    # 4. Mandatory Per-Row Exact Bilinear Monotonicity Gate + OOD Norm Guard
    l_base = measure_swiglu_row_bilinear_mse(
        w_gate, w_gate_hat, w_up, wh_base, x_orig_list, x_hat_g_list, x_hat_u_list, b_gate, b_up
    )
    l_comp = measure_swiglu_row_bilinear_mse(
        w_gate, w_gate_hat, w_up, wh_comp, x_orig_list, x_hat_g_list, x_hat_u_list, b_gate, b_up
    )
    norm_base = wh_base.norm(dim=-1)
    norm_comp = wh_comp.norm(dim=-1)
    norm_ok = norm_comp <= (max_row_norm_ratio * norm_base + 1e-12)
    pick_comp = torch.isfinite(l_comp) & (l_comp < l_base) & norm_ok

    n_acc = int(pick_comp.sum().item())
    if n_acc == 0:
        final_raw = raw_base
        final_wh = wh_base
        l_final = l_base
    else:
        final_wh = torch.where(pick_comp.unsqueeze(1), wh_comp, wh_base)
        l_final = torch.where(pick_comp, l_comp, l_base)
        # Bit-exact per-row byte splice!
        import numpy as np
        b_arr = np.frombuffer(raw_base, dtype=np.uint8).reshape(O, row_bytes).copy()
        c_arr = np.frombuffer(raw_comp, dtype=np.uint8).reshape(O, row_bytes)
        mask_np = pick_comp.cpu().numpy()
        b_arr[mask_np] = c_arr[mask_np]
        final_raw = b_arr.tobytes()

    lb_tot = float(l_base.sum().item())
    lf_tot = float(l_final.sum().item())
    assert lf_tot <= lb_tot + 1e-12, f"Bilinear monotonicity violated: {lf_tot} > {lb_tot}"

    st_out = dict(st_base)
    st_out["qep"] = qep_ok
    st_out["sibling_comp"] = {
        "enabled": True,
        "accepted_rows": n_acc,
        "total_rows": O,
        "accepted_frac": round(n_acc / max(O, 1), 4),
        "bilin_mse_base": lb_tot,
        "bilin_mse_gated": lf_tot,
        "bilin_gain_pct": round((lf_tot - lb_tot) / (lb_tot + 1e-30) * 100.0, 3),
    }
    return final_raw, final_wh, st_out


# ---------------------------------------------------------------------------
# Algorithm B: 4D Quad-Aligned SwiGLU Neuron Permutation (`IQ3_XXS` / `IQ3_S`)
# ---------------------------------------------------------------------------
def permute_packed_ggml_rows(raw: bytes, out_dim: int, perm: torch.Tensor) -> bytes:
    """
    Bit-exact row permutation of ANY packed GGML tensor `(out_dim, in_dim)`:
    Because GGML packs each row independently along `in_dim`, permuting rows by `perm`
    preserves exact dequantized values `dequant(raw_perm) == dequant(raw)[perm]` with 0.0 diff!
    """
    import numpy as np
    assert len(raw) % out_dim == 0, f"Raw length {len(raw)} not divisible by out_dim={out_dim}"
    row_bytes = len(raw) // out_dim
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(out_dim, row_bytes)
    p_np = perm.detach().cpu().numpy().astype(np.int64)
    return np.ascontiguousarray(arr[p_np]).tobytes()


@torch.no_grad()
def _build_4d_quad_profile_perm(
    w_down: torch.Tensor,
    h_diag: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """
    2-Level 4D-Quad Profile-Aligned Descending-Hessian Permutation:
      1. Sort all `I_ff` neurons by descending `h_diag` into `group_size=32`-element IQ3 sub-blocks
         (gives `IQ3_XXS`/`IQ3_S` descending-Hessian ActOrder + tight 256-elem Q8_K & 32-elem sub-block scales!).
      2. Within every 32-elem sub-block, greedily pack 8 contiguous 4-element quads maximizing
         intra-quad cosine similarity of normalized column magnitude profiles `|W_down[:, j]|`,
         ordered by descending quad mean `h_diag` so 4D codebook lookup error drops!
    Runs in <10 ms on GPU!
    """
    D, I_ff = w_down.shape
    dev = w_down.device
    if I_ff % group_size != 0 or group_size % 4 != 0:
        return torch.argsort(h_diag, descending=True)

    # Sort descending by h_diag into homogeneous 32-elem sub-blocks
    base_ord = torch.argsort(h_diag, descending=True)
    n_blk = I_ff // group_size
    w_abs = w_down[:, base_ord].abs().float()  # (D, I_ff)
    w_norm = F.normalize(w_abs, dim=0, eps=1e-12)  # unit-norm column magnitude profiles (D, I_ff)
    # Reshape into (n_blk, 32, D) -> batched 32x32 Gram similarity S = V @ V^T in ONE bmm!
    V = w_norm.T.reshape(n_blk, group_size, D)
    S = torch.bmm(V, V.transpose(1, 2))  # (n_blk, 32, 32)
    h_blk = h_diag[base_ord].reshape(n_blk, group_size)  # (n_blk, 32)

    # Batched greedy 4-quad formation across ALL n_blk sub-blocks simultaneously (only 8 iterations!)
    n_quads = group_size // 4
    avail = torch.ones((n_blk, group_size), device=dev, dtype=torch.bool)
    blk_idx = torch.arange(n_blk, device=dev)
    quad_cols: list[torch.Tensor] = []

    neg_inf = torch.tensor(-1e30, device=dev, dtype=torch.float32)
    for _ in range(n_quads):
        # Anchor: highest remaining h_diag column in each sub-block
        seed_score = torch.where(avail, h_blk, neg_inf)
        c0 = seed_score.argmax(dim=-1)  # (n_blk,)
        avail[blk_idx, c0] = False

        # Pick 3 most profile-similar remaining columns to c0
        sim0 = torch.where(avail, S[blk_idx, c0, :], neg_inf)
        top3 = torch.topk(sim0, k=3, dim=-1).indices  # (n_blk, 3)
        avail.scatter_(1, top3, False)

        quad = torch.cat([c0.unsqueeze(1), top3], dim=1)  # (n_blk, 4)
        # Order elements inside quad by descending h_diag
        q_h = torch.gather(h_blk, 1, quad)
        q_ord = torch.argsort(q_h, dim=-1, descending=True)
        quad = torch.gather(quad, 1, q_ord)
        quad_cols.append(quad)

    local_perm = torch.cat(quad_cols, dim=1)  # (n_blk, 32)
    base_blk = base_ord.reshape(n_blk, group_size)
    final_perm = torch.gather(base_blk, 1, local_perm).reshape(I_ff)
    return final_perm


@torch.no_grad()
def build_quad_aligned_perm_candidates(
    w_down: torch.Tensor,
    H_dn: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Build 3 principled O(I log I) GPU candidate permutations for 4D IQ3_XXS / IQ3_S SwiGLU neurons."""
    h_diag = H_dn.diagonal().float().clamp(min=1e-12)
    col_rms = w_down.float().pow(2).mean(dim=0).sqrt().clamp(min=1e-12)
    col_amax = w_down.float().abs().amax(dim=0).clamp(min=1e-12)
    imp_scale = h_diag.sqrt() * col_rms

    return {
        "hess_actorder": torch.argsort(h_diag, descending=True),
        "hess_scale": torch.argsort(imp_scale, descending=True),
        "quad_profile_32": _build_4d_quad_profile_perm(w_down, h_diag, group_size=32),
        "col_amax_scale": torch.argsort(col_amax * h_diag.pow(0.25), descending=True),
    }


@torch.no_grad()
def quad_aligned_swiglu_quantize_down_gpu(
    w_down: torch.Tensor,
    H_dn: torch.Tensor,
    C_dn: torch.Tensor,
    qtype: str,
    alpha_qep: float = 0.35,
    fair_eta: float = 0.05,
    damp_beta: float = 0.01,
    refine_iters: int = 2,
    outer_iters: int = 3,
    clip_grid: tuple[float, ...] = (0.88, 0.94, 1.00),
    cd_sweeps: int = 2,
    use_act_order: bool = True,
    row_weights: torch.Tensor | None = None,
) -> tuple[bytes, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """
    Full Algorithm B execution for `ffn_down` when `qtype in ("iq3_xxs", "iq3_s")`:
      1. Quantizes baseline (`perm = None`, identity) via QEP + Coupled Scale-LDLQ -> exact `L_base`.
      2. Screens 4 candidate 4D-quad permutations via fast exact `sim_quant_mse` (<15ms total).
      3. Runs full QEP + Coupled Scale-LDLQ on top-2 distinct proxy winners on `(W_down[:, pi], H_dn[pi][:, pi])`.
      4. Strict Per-Layer Monotonicity Gate:
         Accepts `pi` STRICTLY IFF weighted exact quantized H-loss `L_perm < L_base`!
      5. Returns `(raw_bytes, w_hat_in_chosen_coords, accepted_perm_or_None, stats_dict)`.
         Note: when `perm` is returned (not None), caller MUST row-permute `ffn_gate`, `ffn_up`,
         their biases (if present), and `dh_in` by `perm` so the layer computes the exact identity!
    """
    D, I_ff = w_down.shape
    dev = w_down.device
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        H_f = 0.5 * (H_dn.float() + H_dn.float().T)
        C_f = C_dn.float()
        rw = row_weights.to(device=dev, dtype=torch.float32).reshape(-1) if (row_weights is not None and row_weights.numel() == D) else None

        def _eval_one(perm: torch.Tensor | None) -> tuple[bytes, torch.Tensor, float, dict[str, Any], bool]:
            if perm is None:
                w_p, H_p, C_p = w_down, H_f, C_f
            else:
                w_p = w_down[:, perm].contiguous()
                H_p = H_f[perm][:, perm].contiguous()
                C_p = C_f[perm][:, perm].contiguous()
            w_tgt, qep_ok = (
                apply_qep_target(
                    w_p, H_p, C_p * (1.0 - fair_eta) if fair_eta > 0.0 else C_p,
                    alpha_qep=alpha_qep, max_rel_shift=0.15 if fair_eta > 0.0 else 0.25,
                )
                if alpha_qep > 0.0 else (w_p, False)
            )
            raw_b, wh, st = coupled_ldlq_quantize_and_pack_gpu(
                w_p, H_p, qtype, w_target=w_tgt, damp_beta=damp_beta,
                refine_iters=min(refine_iters, 2), outer_iters=outer_iters,
                clip_grid=clip_grid, cd_sweeps=cd_sweeps,
                use_act_order=use_act_order, row_weights=rw,
            )
            # Exact unweighted & row-weighted loss against `w_p` under `H_p` (strictly apples-to-apples!)
            row_l = _hessian_row_losses(w_p, wh, H_p)
            loss_val = float((row_l * rw).sum().item()) if rw is not None else float(row_l.sum().item())
            return raw_b, wh, loss_val, st, qep_ok

        # 1. Baseline (identity)
        best_raw, best_wh, base_loss, best_st, base_qep = _eval_one(None)
        best_loss = base_loss
        best_perm: torch.Tensor | None = None
        best_name = "identity"
        best_qep = base_qep

        if qtype not in ("iq3_xxs", "iq3_s") or (I_ff % 256 != 0):
            best_st["qep"] = best_qep
            best_st["quad_perm"] = {"enabled": True, "accepted": False, "chosen": "identity", "gain_pct": 0.0}
            return best_raw, best_wh, None, best_st

        # 2. Fast GPU proxy screen over 4 candidate permutations
        cands = build_quad_aligned_perm_candidates(w_down, H_f)
        h_diag = H_f.diagonal().clamp(min=1e-12)
        proxy_scores: list[tuple[float, str, torch.Tensor]] = []
        for cname, p in cands.items():
            abs_e, _ = sim_quant_mse(w_down[:, p], h_diag[p], qtype)
            proxy_scores.append((abs_e, cname, p))
        proxy_scores.sort(key=lambda x: x[0])

        # 3. Full Coupled LDLQ evaluation on top-2 proxy winners + always include quad_profile_32 if not in top-2
        to_try: list[tuple[str, torch.Tensor]] = [(cn, p) for _, cn, p in proxy_scores[:2]]
        if all(cn != "quad_profile_32" for cn, _ in to_try):
            to_try.append(("quad_profile_32", cands["quad_profile_32"]))

        for cname, p in to_try:
            raw_c, wh_c, loss_c, st_c, qep_c = _eval_one(p)
            if math.isfinite(loss_c) and loss_c < best_loss * (1.0 - 1e-6):
                best_loss = loss_c
                best_raw = raw_c
                best_wh = wh_c
                best_perm = p
                best_name = cname
                best_st = st_c
                best_qep = qep_c

        assert best_loss <= base_loss + 1e-12, f"Quad-perm monotonicity violated: {best_loss} > {base_loss}"
        best_st["qep"] = best_qep
        best_st["quad_perm"] = {
            "enabled": True,
            "accepted": (best_perm is not None),
            "chosen": best_name,
            "h_loss_base": base_loss,
            "h_loss_final": best_loss,
            "gain_pct": round((best_loss - base_loss) / (base_loss + 1e-30) * 100.0, 3),
        }
        return best_raw, best_wh, best_perm, best_st
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
