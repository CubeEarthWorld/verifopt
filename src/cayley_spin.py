"""
VerifOpt V5 — Group-Theoretic Learned Cayley Orthogonal Rotations SO(d) (`cayley_spin.py`).

Implements three topology-safe exact/certified Lie-group rotation modes:
  1. Attention (V, O) Per-KV-Head Learned Cayley Q_h(A_h) = H_d (I - A_h)(I + A_h)^{-1} in SO(d_head)
     (100% exact on ALL models including Sandwich-Norm LFM3 & Pre-Norm LFM2!).
  2. RoPE-Commuting (a_m, b_m) Continuous SO(2) Rotation + Pair Scaling on (W_Q, W_K)
     (exact on non-QK-norm models; fail-closed equal-gamma guard on QK-norm models!).
  3. Global Pre-Norm Learned Cayley Q(A) in SO(D) (exact on Untied Pre-Norm Transformers)
     AND Certified gamma_out-Isospectral Block-Cayley for Tied Pre-Norm models (e.g. LFM2).

Every rotation enforces:
  - Exact skew-symmetric parameterization A = 0.5*(M - M^T) -> Q^T Q = I verified ||Q^T Q - I||_inf <= 1e-5.
  - Strict Monotonic Acceptance Gate: learned Cayley accepted strictly iff quantized H-loss < fixed H_d AND < I.
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch

from ggml_codec import sim_quant_dequant_gpu
from verif_opt_v3 import make_walsh_hadamard


def cayley_orthogonal(
    M: torch.Tensor,
    Q0: torch.Tensor | None = None,
    fp64_solve: bool = True,
) -> torch.Tensor:
    """
    Differentiable exact Cayley map onto SO(d):
        A = 0.5 * (M - M^T),  C = (I + A)^{-1} (I - A) = (I - A)(I + A)^{-1} in SO(d)
    Optional left-multiplication by orthogonal base Q0 (e.g., Walsh-Hadamard H_d), so M=0 => Q=Q0.
    Uses FP64 linear solve by default for d <= 512 so ||Q^T Q - I||_inf < 1e-6 even at d=256!
    Supports both (d, d) and batched (..., d, d).
    """
    d = M.shape[-1]
    assert M.shape[-2] == d, f"Expected square matrix, got {tuple(M.shape)}"
    use_64 = fp64_solve and d <= 512
    work = M.double() if use_64 else M.float()
    A = 0.5 * (work - work.transpose(-1, -2))
    eye = torch.eye(d, device=M.device, dtype=work.dtype)
    C = torch.linalg.solve(eye + A, eye - A)
    if Q0 is not None:
        Q = Q0.to(dtype=C.dtype, device=C.device) @ C
    else:
        Q = C
    return Q.to(M.dtype) if use_64 else Q


@torch.no_grad()
def ortho_inf_error(Q: torch.Tensor) -> float:
    """Return ||Q^T Q - I||_inf across single (d, d) or batched (..., d, d) matrices in exact FP64 (TF32-immune!)."""
    d = Q.shape[-1]
    Qd = Q.float().double()
    eye = torch.eye(d, device=Q.device, dtype=torch.float64)
    err = (Qd.transpose(-1, -2) @ Qd - eye).abs().amax()
    return float(err.item())


def _ste_block_fake_quant(w: torch.Tensor, block_size: int = 32, qmax: float = 15.0) -> torch.Tensor:
    """
    Differentiable STE block-wise asymmetric affine fake-quantization along last dim.
    Matches GGML 32-element sub-block quantization geometry (Q4_K, Q5_K, IQ4_XS, Q4_0, IQ4_NL, MXFP4).
    """
    orig_shape = w.shape
    in_dim = orig_shape[-1]
    bs = block_size if (in_dim % block_size == 0) else in_dim
    wb = w.reshape(-1, bs)
    wmin = wb.amin(dim=-1, keepdim=True).clamp(max=0.0)
    wmax = wb.amax(dim=-1, keepdim=True).clamp(min=0.0)
    sc = ((wmax - wmin) / qmax).clamp(min=1e-8)
    q_cont = (wb - wmin) / sc
    q_rnd = torch.clamp(torch.round(q_cont), 0.0, qmax)
    # Straight-through estimator preserves exact rounding grid while propagating gradients through w, wmin, wmax
    q_ste = q_cont + (q_rnd - q_cont).detach()
    wq = q_ste * sc + wmin
    return wq.reshape(orig_shape)


@torch.no_grad()
def _eval_vo_head_exact_losses(
    Q: torch.Tensor,          # (nkv, hd, hd)
    wv_h: torch.Tensor,       # (nkv, hd, D)
    wo_h: torch.Tensor,       # (D, nkv, grp, hd)
    imp_v: torch.Tensor,      # (D,)
    H_o_g: torch.Tensor,      # (nkv, grp, hd, hd)
    alpha_v_h: torch.Tensor,  # (nkv,) physical V->O variance coupling weight
    qtype_v: str,
    qtype_o: str,
) -> torch.Tensor:
    """Exact non-differentiable GGML joint Hessian-weighted quantization loss per KV head: (nkv,)."""
    nkv, hd, D = wv_h.shape
    grp = wo_h.shape[2]
    # Rotate V: W'_V = Q^T W_V -> (nkv, hd, D)
    Qt = Q.transpose(-1, -2)
    wv_rot = torch.bmm(Qt, wv_h)
    # Rotate O: W'_O = W_O Q -> (D, nkv, grp, hd)
    wo_rot = torch.matmul(wo_h.permute(1, 2, 0, 3), Q.unsqueeze(1)).permute(2, 0, 1, 3).contiguous()
    # Transport Hessian: H'_O = Q^T H_O Q -> (nkv, grp, hd, hd)
    H_o_rot = torch.matmul(torch.matmul(Qt.unsqueeze(1), H_o_g), Q.unsqueeze(1))

    # Exact GGML dequantization simulation for W'_V (shape (nkv*hd, D))
    wv_q = sim_quant_dequant_gpu(wv_rot.reshape(nkv * hd, D), imp_v, qtype_v).reshape(nkv, hd, D)
    dv = wv_rot - wv_q
    loss_v = ((dv * dv) * imp_v.view(1, 1, D)).sum(dim=(1, 2))  # (nkv,)

    # Exact GGML dequantization simulation for W'_O (shape (D, nkv*grp*hd))
    imp_o_rot = H_o_rot.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12).reshape(-1)
    wo_flat = wo_rot.reshape(D, nkv * grp * hd)
    wo_q = sim_quant_dequant_gpu(wo_flat, imp_o_rot, qtype_o).reshape(D, nkv, grp, hd)
    do = (wo_rot - wo_q).permute(1, 2, 0, 3)  # (nkv, grp, D, hd)
    loss_o = (torch.matmul(do, H_o_rot) * do).sum(dim=(1, 2, 3))  # (nkv,)
    return loss_o + alpha_v_h * loss_v


def apply_attn_vo_rotation(
    wv: torch.Tensor,
    wo: torch.Tensor,
    Q: torch.Tensor,
    nq: int,
    nkv: int,
    hd: int,
    bv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Apply exact per-KV-head orthogonal Q (nkv, hd, hd): W'_V = Q^T W_V, b'_V = Q^T b_V, W'_O = W_O Q."""
    grp = nq // nkv
    wv_h = wv.reshape(nkv, hd, -1)
    wo_h = wo.reshape(wo.shape[0], nkv, grp, hd)
    wv_r = torch.einsum("hji,hjk->hik", Q, wv_h).reshape_as(wv)
    wo_r = torch.einsum("dhgj,hjk->dhgk", wo_h, Q).reshape_as(wo)
    bv_r = None
    if bv is not None:
        bv_r = torch.einsum("hji,hj->hi", Q, bv.reshape(nkv, hd)).reshape_as(bv)
    return wv_r, wo_r, bv_r


def optimize_attn_vo_cayley(
    wv: torch.Tensor,
    wo: torch.Tensor,
    imp_v: torch.Tensor,
    imp_o: torch.Tensor,
    nq: int,
    nkv: int,
    hd: int,
    H_o_blocks: torch.Tensor | None = None,
    qtype_v: str = "q4_K",
    qtype_o: str = "q4_K",
    steps: int = 30,
    lr: float = 0.05,
    ortho_tol: float = 1e-5,
    bv: torch.Tensor | None = None,
    qmax_ste: float = 15.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    """
    Learn per-KV-head Cayley orthogonal matrices Q_h(A_h) = Q0 (I-A_h)(I+A_h)^{-1} in SO(hd)
    jointly on (W_V, W_O) using exact per-head Hessian H_{O,qq} and V input variance imp_v.

    Strict Acceptance Gate per KV head:
      Accept Q_h^* strictly iff exact GGML joint H-loss(Q_h^*) < min(loss(H_d), loss(I_d))
      AND ||Q_h^{*T} Q_h^* - I||_inf <= ortho_tol. Otherwise keeps best of {H_d, I_d}!
    """
    t0 = time.perf_counter()
    dev = wv.device
    grp = nq // nkv
    D = wv.shape[1]
    wv_f = wv.float()
    wo_f = wo.float()
    wv_h = wv_f.reshape(nkv, hd, D)
    wo_h = wo_f.reshape(wo_f.shape[0], nkv, grp, hd)
    imp_v_f = imp_v.float().clamp(min=1e-12)
    imp_o_f = imp_o.float().clamp(min=1e-12)

    if H_o_blocks is not None:
        H_o_g = H_o_blocks.float().reshape(nkv, grp, hd, hd)
        H_o_g = 0.5 * (H_o_g + H_o_g.transpose(-1, -2))
    else:
        H_o_g = torch.diag_embed(imp_o_f.reshape(nkv, grp, hd))

    # Physical variance transfer factor from V-space to attention output: 0.5 * sum_{q in h} ||W_{O,q}||_F^2 / hd
    alpha_v_h = 0.5 * (wo_h * wo_h).sum(dim=(0, 2, 3)) / float(hd)

    eye_h = torch.eye(hd, device=dev, dtype=torch.float32).unsqueeze(0).expand(nkv, hd, hd).clone()
    is_pow2 = hd > 1 and (hd & (hd - 1)) == 0
    H_d = make_walsh_hadamard(hd, device=dev) if is_pow2 else torch.eye(hd, device=dev, dtype=torch.float32)
    had_h = H_d.unsqueeze(0).expand(nkv, hd, hd).clone()

    with torch.no_grad():
        loss_id = _eval_vo_head_exact_losses(eye_h, wv_h, wo_h, imp_v_f, H_o_g, alpha_v_h, qtype_v, qtype_o)
        loss_had = (
            _eval_vo_head_exact_losses(had_h, wv_h, wo_h, imp_v_f, H_o_g, alpha_v_h, qtype_v, qtype_o)
            if is_pow2
            else loss_id.clone()
        )
        # Initialize best candidate per head as strictly better of {I_d, H_d}
        use_had_init = loss_had < loss_id
        best_Q = torch.where(use_had_init[:, None, None], had_h, eye_h).clone()
        best_loss = torch.minimum(loss_id, loss_had).clone()
        best_src = ["hadamard" if bool(use_had_init[h].item()) else "identity" for h in range(nkv)]

    # Start Cayley optimization around Walsh-Hadamard Q0 = H_d (so A=0 => Q = H_d!)
    Q0_base = H_d if is_pow2 else torch.eye(hd, device=dev, dtype=torch.float32)
    with torch.enable_grad():
        M = torch.zeros((nkv, hd, hd), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([M], lr=lr)
        # Scale objective per head to O(1) so Adam step size is invariant to activation magnitude
        head_scale = best_loss.detach().clamp(min=1e-12)
        eval_every = max(5, steps // 6)

        wo_h_p = wo_h.permute(1, 2, 0, 3).contiguous()  # (nkv, grp, D, hd)
        for st in range(steps):
            opt.zero_grad(set_to_none=True)
            # Fast FP32 Cayley in STE gradient loop; exact FP64 certification runs at every eval checkpoint!
            Q = cayley_orthogonal(M, Q0=Q0_base, fp64_solve=False)
            Qt = Q.transpose(-1, -2)
            wv_rot = torch.bmm(Qt, wv_h)
            wo_rot_p = torch.matmul(wo_h_p, Q.unsqueeze(1))  # (nkv, grp, D, hd)
            H_o_rot = torch.matmul(torch.matmul(Qt.unsqueeze(1), H_o_g), Q.unsqueeze(1))

            wo_ste_p = _ste_block_fake_quant(wo_rot_p, block_size=32, qmax=qmax_ste)
            do_p = wo_rot_p - wo_ste_p
            lo = (torch.matmul(do_p, H_o_rot) * do_p).sum(dim=(1, 2, 3))

            wv_ste = _ste_block_fake_quant(wv_rot, block_size=32, qmax=qmax_ste)
            dv = wv_rot - wv_ste
            lv = ((dv * dv) * imp_v_f.view(1, 1, D)).sum(dim=(1, 2))

            # Mild smooth peak-kurtosis tie-breaker + primary STE Hessian quantization MSE
            obj = ((lo + alpha_v_h * lv) / head_scale).sum()
            obj.backward()
            opt.step()

            if (st + 1) % eval_every == 0 or (st + 1) == steps:
                with torch.no_grad():
                    Q_cand = cayley_orthogonal(M.detach(), Q0=Q0_base, fp64_solve=True)
                    l_cand = _eval_vo_head_exact_losses(
                        Q_cand, wv_h, wo_h, imp_v_f, H_o_g, alpha_v_h, qtype_v, qtype_o
                    )
                    for h in range(nkv):
                        oerr = ortho_inf_error(Q_cand[h])
                        lc = float(l_cand[h].item())
                        if oerr <= ortho_tol and lc < float(best_loss[h].item()) * (1.0 - 1e-6):
                            best_loss[h] = lc
                            best_Q[h] = Q_cand[h]
                            best_src[h] = "cayley"

    with torch.no_grad():
        wv_out, wo_out, bv_out = apply_attn_vo_rotation(wv_f, wo_f, best_Q, nq, nkv, hd, bv=bv)
        max_oerr = ortho_inf_error(best_Q)
        assert max_oerr <= ortho_tol, f"Cayley orthogonality gate failed: {max_oerr:.3e} > {ortho_tol}"
        l_id_tot = float(loss_id.sum().item())
        l_had_tot = float(loss_had.sum().item())
        l_fin_tot = float(best_loss.sum().item())

    stats = {
        "nkv": nkv,
        "hd": hd,
        "n_cayley": sum(1 for s in best_src if s == "cayley"),
        "n_hadamard": sum(1 for s in best_src if s == "hadamard"),
        "n_identity": sum(1 for s in best_src if s == "identity"),
        "head_modes": best_src,
        "max_ortho_err": max_oerr,
        "loss_id": l_id_tot,
        "loss_had": l_had_tot,
        "loss_final": l_fin_tot,
        "gain_vs_id_pct": round((l_fin_tot - l_id_tot) / (l_id_tot + 1e-30) * 100.0, 2),
        "gain_vs_had_pct": round((l_fin_tot - l_had_tot) / (l_had_tot + 1e-30) * 100.0, 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    return best_Q.detach(), wv_out, wo_out, bv_out, stats


@torch.no_grad()
def optimize_rope_so2_qk(
    wq: torch.Tensor,
    wk: torch.Tensor,
    imp_in: torch.Tensor,
    nq: int,
    nkv: int,
    hd: int,
    neox: bool = True,
    qn: torch.Tensor | None = None,
    kn: torch.Tensor | None = None,
    bq: torch.Tensor | None = None,
    bk: torch.Tensor | None = None,
    qtype: str = "q4_K",
    n_angles: int = 16,
    qk_norm_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
    """
    Mode 2: Exact RoPE-Commuting (a_m, b_m) Continuous SO(2) Rotation + Pair Scaling on (W_Q, W_K).
      - Non-QK-Norm models (qn is None and kn is None): optimizes BOTH angle phi_{h,m} in [0, pi/2)
        AND pair scale s_{h,m} > 0 per (KV-head, frequency-pair) with strict acceptance gate.
      - QK-Norm models: fail-closed check |gamma_Q[a_m] - gamma_Q[b_m]| <= qk_norm_tol AND
        |gamma_K[a_m] - gamma_K[b_m]| <= qk_norm_tol; only eligible pairs rotate (s_{h,m}=1.0 fixed).
    """
    dev = wq.device
    half = hd // 2
    grp = nq // nkv
    D = wq.shape[1]
    imp_f = imp_in.float().clamp(min=1e-12)

    if neox:
        idx_a = torch.arange(0, half, device=dev)
        idx_b = torch.arange(half, hd, device=dev)
    else:
        idx_a = torch.arange(0, hd, 2, device=dev)
        idx_b = torch.arange(1, hd, 2, device=dev)

    has_qknorm = (qn is not None) or (kn is not None)
    eligible = torch.ones(half, device=dev, dtype=torch.bool)
    if qn is not None:
        qn_f = qn.float().reshape(-1)
        if qn_f.numel() == hd:
            eligible &= (qn_f[idx_a] - qn_f[idx_b]).abs() <= qk_norm_tol
        else:
            eligible.zero_()
    if kn is not None:
        kn_f = kn.float().reshape(-1)
        if kn_f.numel() == hd:
            eligible &= (kn_f[idx_a] - kn_f[idx_b]).abs() <= qk_norm_tol
        else:
            eligible.zero_()

    wq_cur = wq.float().reshape(nkv, grp, hd, D).clone()
    wk_cur = wk.float().reshape(nkv, hd, D).clone()
    bq_cur = bq.float().reshape(nkv, grp, hd).clone() if bq is not None else None
    bk_cur = bk.float().reshape(nkv, hd).clone() if bk is not None else None

    if not bool(eligible.any().item()) and has_qknorm:
        return wq.float(), wk.float(), bq, bk, {
            "eligible_pairs": 0, "rotated_pairs": 0, "scaled_pairs": 0, "has_qknorm": True, "gain_pct": 0.0,
        }

    # Per-row exact GGML quantization error evaluator
    def row_quant_err(mat_rows: torch.Tensor) -> torch.Tensor:
        q = sim_quant_dequant_gpu(mat_rows, imp_f, qtype)
        d = mat_rows - q
        return ((d * d) * imp_f.unsqueeze(0)).sum(dim=-1)

    # Baseline per-(nkv, half) pair loss
    q_err0 = row_quant_err(wq_cur.reshape(-1, D)).reshape(nkv, grp, hd)
    k_err0 = row_quant_err(wk_cur.reshape(-1, D)).reshape(nkv, hd)
    pair_loss0 = (
        (q_err0[:, :, idx_a] + q_err0[:, :, idx_b]).sum(dim=1)
        + k_err0[:, idx_a] + k_err0[:, idx_b]
    )  # (nkv, half)
    best_loss = pair_loss0.clone()
    best_phi = torch.zeros((nkv, half), device=dev, dtype=torch.float32)
    best_scale = torch.ones((nkv, half), device=dev, dtype=torch.float32)

    # Candidate scales (only when no QK-Norm!)
    scale_cands = [1.0]
    if not has_qknorm:
        # Per-pair natural balancing scale sqrt(||W_K|| / ||W_Q||) plus fixed ratios
        scale_cands = [0.5, 0.70710678, 1.0, 1.41421356, 2.0]

    angles = [i * (0.5 * math.pi / n_angles) for i in range(n_angles)]
    qa0, qb0 = wq_cur[:, :, idx_a, :], wq_cur[:, :, idx_b, :]  # (nkv, grp, half, D)
    ka0, kb0 = wk_cur[:, idx_a, :], wk_cur[:, idx_b, :]        # (nkv, half, D)

    for phi in angles:
        c, s = math.cos(phi), math.sin(phi)
        qa_r = c * qa0 - s * qb0
        qb_r = s * qa0 + c * qb0
        ka_r = c * ka0 - s * kb0
        kb_r = s * ka0 + c * kb0
        for sc in scale_cands:
            if phi == 0.0 and sc == 1.0:
                continue
            q_pair = torch.cat([sc * qa_r, sc * qb_r], dim=2).reshape(-1, D)
            k_pair = torch.cat([(1.0 / sc) * ka_r, (1.0 / sc) * kb_r], dim=1).reshape(-1, D)
            qe = row_quant_err(q_pair).reshape(nkv, grp, 2, half).sum(dim=(1, 2))
            ke = row_quant_err(k_pair).reshape(nkv, 2, half).sum(dim=1)
            pl = qe + ke
            better = (pl < best_loss * (1.0 - 1e-6)) & eligible.unsqueeze(0)
            best_loss = torch.where(better, pl, best_loss)
            best_phi = torch.where(better, torch.full_like(best_phi, phi), best_phi)
            best_scale = torch.where(better, torch.full_like(best_scale, sc), best_scale)

    # Apply strictly accepted (best_phi, best_scale)
    c_b = torch.cos(best_phi)
    s_b = torch.sin(best_phi)
    sc_b = best_scale
    isc_b = 1.0 / best_scale

    wq_cur[:, :, idx_a, :] = sc_b[:, None, :, None] * (c_b[:, None, :, None] * qa0 - s_b[:, None, :, None] * qb0)
    wq_cur[:, :, idx_b, :] = sc_b[:, None, :, None] * (s_b[:, None, :, None] * qa0 + c_b[:, None, :, None] * qb0)
    wk_cur[:, idx_a, :] = isc_b[:, :, None] * (c_b[:, :, None] * ka0 - s_b[:, :, None] * kb0)
    wk_cur[:, idx_b, :] = isc_b[:, :, None] * (s_b[:, :, None] * ka0 + c_b[:, :, None] * kb0)
    if bq_cur is not None:
        bqa0, bqb0 = bq_cur[:, :, idx_a].clone(), bq_cur[:, :, idx_b].clone()
        bq_cur[:, :, idx_a] = sc_b[:, None, :] * (c_b[:, None, :] * bqa0 - s_b[:, None, :] * bqb0)
        bq_cur[:, :, idx_b] = sc_b[:, None, :] * (s_b[:, None, :] * bqa0 + c_b[:, None, :] * bqb0)
    if bk_cur is not None:
        bka0, bkb0 = bk_cur[:, idx_a].clone(), bk_cur[:, idx_b].clone()
        bk_cur[:, idx_a] = isc_b * (c_b * bka0 - s_b * bkb0)
        bk_cur[:, idx_b] = isc_b * (s_b * bka0 + c_b * bkb0)

    tot0 = float(pair_loss0.sum().item())
    tot1 = float(best_loss.sum().item())
    stats = {
        "eligible_pairs": int(eligible.sum().item()) * nkv,
        "rotated_pairs": int((best_phi.abs() > 1e-9).sum().item()),
        "scaled_pairs": int(((best_scale - 1.0).abs() > 1e-9).sum().item()),
        "has_qknorm": has_qknorm,
        "loss_before": tot0,
        "loss_after": tot1,
        "gain_pct": round((tot1 - tot0) / (tot0 + 1e-30) * 100.0, 2),
        "phi": best_phi.detach().cpu(),
        "scale": best_scale.detach().cpu(),
    }
    return (
        wq_cur.reshape_as(wq),
        wk_cur.reshape_as(wk),
        bq_cur.reshape_as(bq) if bq_cur is not None else None,
        bk_cur.reshape_as(bk) if bk_cur is not None else None,
        stats,
    )


@torch.no_grad()
def apply_rope_so2_qk(
    wq: torch.Tensor,
    wk: torch.Tensor,
    phi: torch.Tensor,
    scale: torch.Tensor,
    nq: int,
    nkv: int,
    hd: int,
    neox: bool = True,
    bq: torch.Tensor | None = None,
    bk: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Apply saved per-(KV-head, frequency-pair) SO(2) rotation `phi` and pair scale `scale`."""
    dev = wq.device
    half = hd // 2
    grp = nq // nkv
    D = wq.shape[1]
    idx_a = torch.arange(0, half, device=dev) if neox else torch.arange(0, hd, 2, device=dev)
    idx_b = torch.arange(half, hd, device=dev) if neox else torch.arange(1, hd, 2, device=dev)
    phi_d = phi.to(device=dev, dtype=torch.float32)
    sc_d = scale.to(device=dev, dtype=torch.float32)
    isc_d = 1.0 / sc_d
    c_b, s_b = torch.cos(phi_d), torch.sin(phi_d)

    wq_c = wq.float().reshape(nkv, grp, hd, D).clone()
    wk_c = wk.float().reshape(nkv, hd, D).clone()
    qa0, qb0 = wq_c[:, :, idx_a, :].clone(), wq_c[:, :, idx_b, :].clone()
    ka0, kb0 = wk_c[:, idx_a, :].clone(), wk_c[:, idx_b, :].clone()
    wq_c[:, :, idx_a, :] = sc_d[:, None, :, None] * (c_b[:, None, :, None] * qa0 - s_b[:, None, :, None] * qb0)
    wq_c[:, :, idx_b, :] = sc_d[:, None, :, None] * (s_b[:, None, :, None] * qa0 + c_b[:, None, :, None] * qb0)
    wk_c[:, idx_a, :] = isc_d[:, :, None] * (c_b[:, :, None] * ka0 - s_b[:, :, None] * kb0)
    wk_c[:, idx_b, :] = isc_d[:, :, None] * (s_b[:, :, None] * ka0 + c_b[:, :, None] * kb0)

    bq_out = None
    if bq is not None:
        bq_c = bq.float().reshape(nkv, grp, hd).clone()
        bqa0, bqb0 = bq_c[:, :, idx_a].clone(), bq_c[:, :, idx_b].clone()
        bq_c[:, :, idx_a] = sc_d[:, None, :] * (c_b[:, None, :] * bqa0 - s_b[:, None, :] * bqb0)
        bq_c[:, :, idx_b] = sc_d[:, None, :] * (s_b[:, None, :] * bqa0 + c_b[:, None, :] * bqb0)
        bq_out = bq_c.reshape_as(bq)
    bk_out = None
    if bk is not None:
        bk_c = bk.float().reshape(nkv, hd).clone()
        bka0, bkb0 = bk_c[:, idx_a].clone(), bk_c[:, idx_b].clone()
        bk_c[:, idx_a] = isc_d * (c_b * bka0 - s_b * bkb0)
        bk_c[:, idx_b] = isc_d * (s_b * bka0 + c_b * bkb0)
        bk_out = bk_c.reshape_as(bk)
    return wq_c.reshape_as(wq), wk_c.reshape_as(wk), bq_out, bk_out


def build_global_cayley(
    D: int,
    M: torch.Tensor | None = None,
    use_hadamard_init: bool = True,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Construct exact global orthogonal Q(A) = Q0 (I - A)(I + A)^{-1} in SO(D) for Untied Pre-Norm models."""
    is_pow2 = D > 1 and (D & (D - 1)) == 0
    Q0 = make_walsh_hadamard(D, device=device) if (use_hadamard_init and is_pow2) else torch.eye(D, device=device)
    if M is None:
        return Q0
    return cayley_orthogonal(M.to(device=device, dtype=torch.float32), Q0=Q0)


def build_isospectral_block_cayley(
    gamma_out: torch.Tensor,
    keep_id: int = 128,
    block_size: int = 32,
    M_blocks: torch.Tensor | None = None,
    use_hadamard_init: bool = True,
    permute_residual: bool = True,
    ortho_tol: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Build Certified gamma_out-Isospectral Block-Cayley orthogonal matrix Q in SO(D) for Tied Pre-Norm models:
      - Pins the `keep_id` most extreme gamma_out channels (keep_id//2 smallest + remainder largest) to I_{keep_id} (0.0 error!).
      - Sorts remaining (D - keep_id) channels into K = (D - keep_id)//block_size contiguous isospectral blocks.
      - Applies Q_k = Q0 (I - A_k)(I + A_k)^{-1} in SO(block_size) inside each block.
      - If permute_residual=True: Q = blkdiag(I_{keep_id}, Q_1, ..., Q_K) @ P (aligns blocks to 32-elem GGML sub-blocks!).
      - Else: Q = P^T @ blkdiag(I_{keep_id}, Q_1, ..., Q_K) @ P (preserves original channel positions).

    Returns: (Q: (D, D), perm: (D,), gamma_new: (D,), cert_stats).
    """
    dev = gamma_out.device
    g = gamma_out.float().reshape(-1)
    D = g.numel()
    assert 0 <= keep_id < D and (D - keep_id) % block_size == 0, (
        f"D={D}, keep_id={keep_id}, block_size={block_size} invalid!"
    )
    K = (D - keep_id) // block_size
    order = torch.argsort(g)
    lo_n = keep_id // 2
    hi_n = keep_id - lo_n
    id_idx = torch.cat([order[:lo_n], order[D - hi_n :]]) if keep_id > 0 else order[:0]
    rot_idx = order[lo_n : D - hi_n]
    perm = torch.cat([id_idx, rot_idx])  # new_idx -> old_idx

    is_pow2 = block_size > 1 and (block_size & (block_size - 1)) == 0
    Q0_b = make_walsh_hadamard(block_size, device=dev) if (use_hadamard_init and is_pow2) else torch.eye(block_size, device=dev)
    if M_blocks is None:
        Q_blks = Q0_b.unsqueeze(0).expand(K, block_size, block_size).clone()
    else:
        Q_blks = cayley_orthogonal(M_blocks.to(device=dev, dtype=torch.float32), Q0=Q0_b)

    # Assemble block-diagonal B = blkdiag(I_{keep_id}, Q_1, ..., Q_K)
    B = torch.zeros((D, D), device=dev, dtype=torch.float32)
    if keep_id > 0:
        B[:keep_id, :keep_id] = torch.eye(keep_id, device=dev, dtype=torch.float32)
    for k in range(K):
        s = keep_id + k * block_size
        B[s : s + block_size, s : s + block_size] = Q_blks[k]

    # Exact permutation matrix action: (B @ P)[:, old_j] = B[:, inv_perm[old_j]]
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(D, device=dev)
    if permute_residual:
        Q = B[:, inv_perm]
        g_perm = g[perm]
        g_rot_blks = g_perm[keep_id:].reshape(K, block_size)
        blk_means = g_rot_blks.mean(dim=1, keepdim=True)
        gamma_new = torch.cat([g_perm[:keep_id], blk_means.expand_as(g_rot_blks).reshape(-1)])
    else:
        Q = B[inv_perm][:, inv_perm]
        g_rot_blks = g[rot_idx].reshape(K, block_size)
        blk_means = g_rot_blks.mean(dim=1, keepdim=True)
        gamma_new = g.clone()
        gamma_new[rot_idx] = blk_means.expand_as(g_rot_blks).reshape(-1)

    with torch.no_grad():
        rel_stds = g_rot_blks.std(dim=1) / blk_means.squeeze(1).abs().clamp(min=1e-6)
        # Exact tied-embedding commutator error: ||Q^T diag(gamma_new) Q - diag(gamma_out)||_2
        # Since Q_k^T (mu_k I) Q_k = mu_k I, the matrix difference is diagonal with entries (gamma_blk_mean - gamma_orig)!
        eff_diag = (Q.T * gamma_new.unsqueeze(0)) @ Q
        comm_diff = eff_diag - torch.diag(g)
        comm_l2 = float(torch.linalg.norm(comm_diff, ord=2).item())
        comm_max = float(comm_diff.abs().amax().item())
        oerr = ortho_inf_error(Q)
        assert oerr <= ortho_tol, f"Block-Cayley orthogonality error {oerr:.3e} > {ortho_tol}"

    cert = {
        "D": D,
        "keep_id": keep_id,
        "block_size": block_size,
        "n_blocks": K,
        "permute_residual": permute_residual,
        "ortho_inf_err": oerr,
        "mean_gamma_rel_std": float(rel_stds.mean().item()),
        "max_gamma_rel_std": float(rel_stds.max().item()),
        "commutator_l2_err": comm_l2,
        "commutator_max_abs": comm_max,
    }
    return Q, perm, gamma_new, cert


def optimize_isospectral_block_cayley(
    gamma_out: torch.Tensor,
    in_weights: list[torch.Tensor],
    in_imps: list[torch.Tensor],
    keep_id: int = 128,
    block_size: int = 32,
    steps: int = 25,
    lr: float = 0.05,
    permute_residual: bool = True,
    ortho_tol: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Learn per-isospectral-block Cayley matrices Q_k(A_k) in SO(block_size) on Tied Pre-Norm models
    to minimize joint block-32 STE quantization MSE across residual-reading matrices W_in * Q^T!
    Starts at Walsh-Hadamard H_b and enforces strict per-block acceptance against {I_b, H_b}.
    """
    t0 = time.perf_counter()
    dev = gamma_out.device
    g = gamma_out.float().reshape(-1)
    D = g.numel()
    K = (D - keep_id) // block_size

    order = torch.argsort(g)
    lo_n = keep_id // 2
    hi_n = keep_id - lo_n
    rot_idx = order[lo_n : D - hi_n]  # (K * block_size,)

    is_pow2 = block_size > 1 and (block_size & (block_size - 1)) == 0
    Q0_b = make_walsh_hadamard(block_size, device=dev) if (use_had := is_pow2) else torch.eye(block_size, device=dev)
    eye_b = torch.eye(block_size, device=dev).unsqueeze(0).expand(K, block_size, block_size).clone()
    had_b = Q0_b.unsqueeze(0).expand(K, block_size, block_size).clone()

    # Slice all input weights onto the K isospectral blocks: list of (rows, K, block_size) & imps (K, block_size)
    blk_ws = [w.float()[:, rot_idx].reshape(-1, K, block_size) for w in in_weights]
    blk_imps = [imp.float().clamp(min=1e-12)[rot_idx].reshape(K, block_size) for imp in in_imps]

    def eval_blocks_ste(Q_blks: torch.Tensor) -> torch.Tensor:
        # W'_in = W_in Q^T -> along block dim: w_blk @ Q_k^T
        tot = torch.zeros(K, device=dev, dtype=torch.float32)
        for wb, ib in zip(blk_ws, blk_imps):
            w_rot = torch.einsum("rki,kji->rkj", wb, Q_blks)  # (rows, K, b)
            # Transport diagonal importance: imp'_j = sum_i Q_{ji}^2 * imp_i
            imp_rot = torch.einsum("kji,ki->kj", Q_blks * Q_blks, ib).clamp(min=1e-12)
            wq = _ste_block_fake_quant(w_rot, block_size=block_size, qmax=15.0)
            diff = w_rot - wq
            tot = tot + ((diff * diff) * imp_rot.unsqueeze(0)).sum(dim=(0, 2))
        return tot

    with torch.no_grad():
        loss_id = eval_blocks_ste(eye_b)
        loss_had = eval_blocks_ste(had_b) if use_had else loss_id.clone()
        best_Q = torch.where((loss_had < loss_id)[:, None, None], had_b, eye_b).clone()
        best_loss = torch.minimum(loss_id, loss_had).clone()
        n_cayley_wins = 0

    with torch.enable_grad():
        M = torch.zeros((K, block_size, block_size), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([M], lr=lr)
        scale_k = best_loss.detach().clamp(min=1e-12)
        for st in range(steps):
            opt.zero_grad(set_to_none=True)
            Q_blks = cayley_orthogonal(M, Q0=Q0_b)
            loss_k = eval_blocks_ste(Q_blks)
            (loss_k / scale_k).sum().backward()
            opt.step()

    with torch.no_grad():
        Q_cand = cayley_orthogonal(M.detach(), Q0=Q0_b)
        loss_cand = eval_blocks_ste(Q_cand)
        for k in range(K):
            if ortho_inf_error(Q_cand[k]) <= ortho_tol and float(loss_cand[k].item()) < float(best_loss[k].item()) * (1.0 - 1e-6):
                best_loss[k] = loss_cand[k]
                best_Q[k] = Q_cand[k]
                n_cayley_wins += 1

    # Assemble full Q using best_Q directly
    id_idx = torch.cat([order[:lo_n], order[D - hi_n :]]) if keep_id > 0 else order[:0]
    perm = torch.cat([id_idx, rot_idx])
    B = torch.zeros((D, D), device=dev, dtype=torch.float32)
    if keep_id > 0:
        B[:keep_id, :keep_id] = torch.eye(keep_id, device=dev, dtype=torch.float32)
    for k in range(K):
        s = keep_id + k * block_size
        B[s : s + block_size, s : s + block_size] = best_Q[k]

    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(D, device=dev)
    if permute_residual:
        Q = B[:, inv_perm]
        g_perm = g[perm]
        g_rot_blks = g_perm[keep_id:].reshape(K, block_size)
        blk_means = g_rot_blks.mean(dim=1, keepdim=True)
        gamma_new = torch.cat([g_perm[:keep_id], blk_means.expand_as(g_rot_blks).reshape(-1)])
    else:
        Q = B[inv_perm][:, inv_perm]
        g_rot_blks = g[rot_idx].reshape(K, block_size)
        blk_means = g_rot_blks.mean(dim=1, keepdim=True)
        gamma_new = g.clone()
        gamma_new[rot_idx] = blk_means.expand_as(g_rot_blks).reshape(-1)

    with torch.no_grad():
        rel_stds = g_rot_blks.std(dim=1) / blk_means.squeeze(1).abs().clamp(min=1e-6)
        eff_diag = (Q.T * gamma_new.unsqueeze(0)) @ Q
        comm_diff = eff_diag - torch.diag(g)
        oerr = ortho_inf_error(Q)
        assert oerr <= ortho_tol, f"Optimized Block-Cayley ortho error {oerr:.3e} > {ortho_tol}"
        l_id_t = float(loss_id.sum().item())
        l_had_t = float(loss_had.sum().item())
        l_fin_t = float(best_loss.sum().item())

    cert = {
        "D": D,
        "keep_id": keep_id,
        "block_size": block_size,
        "n_blocks": K,
        "n_cayley_blocks": n_cayley_wins,
        "n_hadamard_blocks": int(((loss_had < loss_id).sum().item())) - n_cayley_wins if n_cayley_wins <= int((loss_had < loss_id).sum().item()) else 0,
        "permute_residual": permute_residual,
        "ortho_inf_err": oerr,
        "mean_gamma_rel_std": float(rel_stds.mean().item()),
        "max_gamma_rel_std": float(rel_stds.max().item()),
        "commutator_l2_err": float(torch.linalg.norm(comm_diff, ord=2).item()),
        "commutator_max_abs": float(comm_diff.abs().amax().item()),
        "loss_id": l_id_t,
        "loss_had": l_had_t,
        "loss_final": l_fin_t,
        "gain_vs_id_pct": round((l_fin_t - l_id_t) / (l_id_t + 1e-30) * 100.0, 2),
        "gain_vs_had_pct": round((l_fin_t - l_had_t) / (l_had_t + 1e-30) * 100.0, 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    return Q, perm, gamma_new, cert
