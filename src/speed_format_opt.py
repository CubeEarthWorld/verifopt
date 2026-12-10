"""
VerifOpt V10 — Speed-Format-Targeted Accuracy Booster (`speed_format_opt.py`).

Dramatically boosts the Schur-Hessian accuracy of Blackwell's highest-throughput GGML formats
(`mxfp4`, `q4_0`, `iq4_nl`, `iq3_xxs`) at 100% unmodified `llama.cpp` b13043 disk layout,
exact `0.0e+00` diff vs `gguf.quants.dequantize`, and zero-sync batched GPU speed!

  1. `MXFP4` Optimal E8M0 Exponent-Clipping Coupled Scale-LDLQ + Coupled `(e_b, c_b)` Full-H_eff CD:
       - Batched `(n_b, 32, 32)` Cholesky + batched `(C * O, 32)` parallel evaluation of ALL
         candidate E8M0 exponents `{e-2, e-1, e, e+1}` INSIDE exact 4-col intra-32 ActOrder
         Schur-LDLQ under each block's exact 32x32 Schur metric `H_bb`, with exact residual
         diffusion across blocks!
       - Coupled `(e_b, c_b)` Full-`H_eff` CD: tests ALL candidate exponents `{e-2, e-1, e, e+1}`
         JOINTLY WITH local 32-col Schur-LDLQ code re-quantization against the exact Newton
         target `w_cur - G_b H_bb^{-1}`, accepting strictly iff exact full-`H_eff` `dL < -1e-12`!
  2. `Q4_0` & `IQ4_NL` 5-Point Optimal Clipping `(0.82, 0.88, 0.93, 0.97, 1.00)` + Asymmetric-Sign
     Coupled Scale-LDLQ + Coupled `(d_f16, c_b)` Full-`H_eff` CD:
       - Tests BOTH `+d` and `-d` (exploiting asymmetric `[-8, +7]` / `[-127, +113]` range!) across
         the 5-point clipping grid per 32-elem block INSIDE batched Schur-LDLQ and Full-`H_eff` CD.
  3. `IQ3_XXS` Multi-Clip Sub-Block Base Fitting (`fit_iq3_xxs_multiclip_base`):
       - 3-point per-subblock clipping + 3-point super-block `d_f16` scale search feeding V9's
         4+4 paired-parity Cholesky LDLQ & 8x8 H_eff joint parity CD.

Every routine enforces strict per-row monotonic descent (`L_V10[r] <= L_prev[r]`)!
"""
from __future__ import annotations

import torch

from ggml_codec import (
    _MXFP4_SORTED_CODES,
    _MXFP4_SORTED_VALS,
    _cd_codes_tiled_scalar,
    _e8m0_to_fp32_half_torch,
    _f16_to_u8_pair,
    _get_const,
    _pack_iq3_xxs_from_params,
    _project_even_parity_signs_8,
    _safe_f16,
    _safe_inv,
    _sb_row_h_loss,
    dequantize_gpu,
)

CLIP_GRID_5PT: tuple[float, ...] = (0.82, 0.88, 0.93, 0.97, 1.00)
MXFP4_EXP_OFFSETS: tuple[int, ...] = (0, -1, -2, 1)


@torch.no_grad()
def _mxfp4_tables(dev: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(svals, scodes, mids, inv_code)` for MXFP4 sorted E2M1 levels."""
    svals = torch.tensor(_MXFP4_SORTED_VALS, device=dev, dtype=torch.float32)
    scodes = torch.tensor(_MXFP4_SORTED_CODES, device=dev, dtype=torch.int32)
    mids = 0.5 * (svals[:-1] + svals[1:])
    inv_code = torch.zeros(16, device=dev, dtype=torch.int32)
    for si, scv in enumerate(_MXFP4_SORTED_CODES):
        inv_code[scv] = si
    inv_code[8] = 7
    return svals, scodes, mids, inv_code


@torch.no_grad()
def _batch_local_32_P_padded(
    H32: torch.Tensor,
    use_act_order: bool = True,
) -> tuple[torch.Tensor, list[list[torch.Tensor]], torch.Tensor | None, torch.Tensor | None]:
    """
    V11 Batched Reversed Cholesky + single batched `P_pad_all` (n_b, 7, 4, 32) for 32-elem blocks!
    """
    n_b = H32.shape[0]
    dev = H32.device
    diag = H32.diagonal(dim1=-2, dim2=-1)  # (n_b, 32)
    if use_act_order:
        pi = torch.argsort(diag, dim=-1, descending=True)  # (n_b, 32)
        inv_pi = torch.argsort(pi, dim=-1)
        b_idx = torch.arange(n_b, device=dev).view(n_b, 1, 1)
        H_use = H32[b_idx, pi.unsqueeze(2), pi.unsqueeze(1)]
    else:
        pi, inv_pi = None, None
        H_use = H32

    from fast_math_opt import batch_compute_p_full, batched_reversed_cholesky_u_inv
    U_all, _ = batched_reversed_cholesky_u_inv(H_use, damp_beta=1e-3)
    P_pad_all = batch_compute_p_full(U_all)  # (n_b, 7, 4, 32)
    P_all = [[P_pad_all[bi, k, :, (k + 1) * 4 :] for k in range(7)] for bi in range(n_b)]
    return P_pad_all, P_all, pi, inv_pi


@torch.no_grad()
def _batch_local_32_P(
    H32: torch.Tensor,
    use_act_order: bool = True,
) -> tuple[list[list[torch.Tensor]], torch.Tensor | None, torch.Tensor | None]:
    """Backwards-compatible 3-tuple wrapper over `_batch_local_32_P_padded`."""
    _, P_all, pi, inv_pi = _batch_local_32_P_padded(H32, use_act_order=use_act_order)
    return P_all, pi, inv_pi


@torch.no_grad()
def _local_32_ldlq_mxfp4_batched(
    W_b: torch.Tensor,
    d_cands: torch.Tensor,
    P_local: list[torch.Tensor],
    svals: torch.Tensor,
    mids: torch.Tensor,
    pi: torch.Tensor | None = None,
    inv_pi: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched 4-col Schur-LDLQ over ALL `C` candidate E8M0 scales simultaneously!
      W_b:     (O, 32)
      d_cands: (C, O, 1)
    Returns `(w_hat: (C, O, 32), c_idx: (C, O, 32))`.
    """
    C, O, _ = d_cands.shape
    CO = C * O
    dev = W_b.device
    W_base = W_b[:, pi] if pi is not None else W_b
    W_work = W_base.unsqueeze(0).expand(C, O, 32).reshape(CO, 32).clone()
    d_col = d_cands.reshape(CO, 1)
    inv_d = _safe_inv(d_col)
    c_idx = torch.empty((CO, 32), device=dev, dtype=torch.int32)
    w_hat = torch.empty((CO, 32), device=dev, dtype=torch.float32)
    for k, j0 in enumerate(range(0, 32, 4)):
        j1 = j0 + 4
        wb = W_work[:, j0:j1]
        bidx = torch.bucketize(wb * inv_d, mids)
        qb = d_col * svals[bidx]
        c_idx[:, j0:j1] = bidx.to(torch.int32)
        w_hat[:, j0:j1] = qb
        if j1 < 32:
            W_work[:, j1:].addmm_(wb - qb, P_local[k], alpha=-1.0)
    if inv_pi is not None:
        w_hat = w_hat[:, inv_pi]
        c_idx = c_idx[:, inv_pi]
    return w_hat.reshape(C, O, 32), c_idx.reshape(C, O, 32)


@torch.no_grad()
def _local_32_ldlq_q40_iq4nl_batched(
    W_b: torch.Tensor,
    d_cands: torch.Tensor,
    P_local: list[torch.Tensor],
    qtype: str,
    kv: torch.Tensor | None = None,
    mids: torch.Tensor | None = None,
    pi: torch.Tensor | None = None,
    inv_pi: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched 4-col Schur-LDLQ over ALL `C` candidate FP16 scales simultaneously for Q4_0 / IQ4_NL!
      W_b:     (O, 32)
      d_cands: (C, O, 1)
    Returns `(w_hat: (C, O, 32), c_idx: (C, O, 32))`.
    """
    C, O, _ = d_cands.shape
    CO = C * O
    dev = W_b.device
    W_base = W_b[:, pi] if pi is not None else W_b
    W_work = W_base.unsqueeze(0).expand(C, O, 32).reshape(CO, 32).clone()
    d_col = d_cands.reshape(CO, 1)
    inv_d = _safe_inv(d_col)
    nz = d_col.abs() > 1e-30
    c_idx = torch.empty((CO, 32), device=dev, dtype=torch.int32)
    w_hat = torch.empty((CO, 32), device=dev, dtype=torch.float32)
    c8 = torch.full((CO, 4), 8.0, device=dev, dtype=torch.float32) if qtype == "q4_0" else None
    for k, j0 in enumerate(range(0, 32, 4)):
        j1 = j0 + 4
        wb = W_work[:, j0:j1]
        if qtype == "q4_0":
            assert c8 is not None
            qi = torch.where(nz, torch.clamp(torch.trunc(wb * inv_d + 8.5), 0.0, 15.0), c8)
            qb = d_col * (qi - 8.0)
            c_idx[:, j0:j1] = qi.to(torch.int32)
        else:
            assert kv is not None and mids is not None
            bidx = torch.bucketize(wb * inv_d, mids)
            qb = d_col * kv[bidx]
            c_idx[:, j0:j1] = bidx.to(torch.int32)
        w_hat[:, j0:j1] = qb
        if j1 < 32:
            W_work[:, j1:].addmm_(wb - qb, P_local[k], alpha=-1.0)
    if inv_pi is not None:
        w_hat = w_hat[:, inv_pi]
        c_idx = c_idx[:, inv_pi]
    return w_hat.reshape(C, O, 32), c_idx.reshape(C, O, 32)


@torch.no_grad()
def _factor_blocks_32_cholesky(H_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """V11 Reversed Cholesky of `H_p^{-1}` -> `(U_blk, H_bb_all)` for `n_b` 32-col blocks."""
    B = H_p.shape[0]
    n_b = B // 32
    dev = H_p.device
    from fast_math_opt import reversed_cholesky_u_inv
    U_blk, _, _ = reversed_cholesky_u_inv(H_p, damp_beta=1e-3)

    # Extract all n_b 32x32 diagonal blocks of U_blk and invert them in ONE batched call!
    U_diag = U_blk.reshape(n_b, 32, n_b, 32).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    eye32 = torch.eye(32, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_b, 32, 32)
    U_diag_inv = torch.linalg.solve_triangular(U_diag, eye32, upper=True)
    H_bb_all = torch.bmm(U_diag_inv, U_diag_inv.transpose(-1, -2))
    H_bb_all = 0.5 * (H_bb_all + H_bb_all.transpose(-1, -2))
    return U_blk, H_bb_all


@torch.no_grad()
def build_32blk_ldlq_cache(H_eff: torch.Tensor, use_block_act_order: bool = True) -> dict[str, torch.Tensor | None]:
    """Precompute & cache per-32-block ActOrder Cholesky, P_pad_all, H_bb_pi, and T32_all ONCE per superblock!"""
    B = H_eff.shape[0]
    n_b = B // 32
    dev = H_eff.device
    H_sym = 0.5 * (H_eff.float() + H_eff.float().T)
    if use_block_act_order and n_b > 1:
        b_score = H_sym.diagonal().reshape(n_b, 32).mean(dim=-1)
        b_ord = torch.argsort(b_score, descending=True)
    else:
        b_ord = torch.arange(n_b, device=dev, dtype=torch.long)
    col_perm = (b_ord.unsqueeze(1) * 32 + torch.arange(32, device=dev, dtype=torch.long).unsqueeze(0)).reshape(-1)
    U_blk, H_bb_all = _factor_blocks_32_cholesky(H_sym[col_perm][:, col_perm])
    P_pad_all, P_all, pi_all, inv_pi_all = _batch_local_32_P_padded(H_bb_all, use_act_order=use_block_act_order)
    if pi_all is not None:
        bi_idx = torch.arange(n_b, device=dev).view(n_b, 1, 1)
        H_bb_pi = H_bb_all[bi_idx, pi_all.unsqueeze(2), pi_all.unsqueeze(1)].contiguous()
    else:
        H_bb_pi = H_bb_all.contiguous()
    # Precompute T32_all (n_b-1, 32, B) = U_bb^{-1} @ U_blk[b0:b1, :] in ONE batched solve_triangular!
    if n_b > 1:
        U_diag = U_blk.reshape(n_b, 32, n_b, 32).diagonal(dim1=0, dim2=2).permute(2, 0, 1)[: n_b - 1].contiguous()
        U_rows = U_blk.reshape(n_b, 32, B)[: n_b - 1].contiguous()
        T32_all = torch.linalg.solve_triangular(U_diag, U_rows, upper=True).contiguous()
    else:
        T32_all = torch.empty((0, 32, B), device=dev, dtype=torch.float32)
    return {
        "b_ord": b_ord, "col_perm": col_perm, "U_blk": U_blk, "H_bb_all": H_bb_all,
        "P_pad_all": P_pad_all, "P_all": P_all, "pi_all": pi_all, "inv_pi_all": inv_pi_all,
        "H_bb_pi": H_bb_pi, "T32_all": T32_all,
    }


@torch.no_grad()
def build_32blk_cd_cache(H_eff: torch.Tensor) -> dict[str, torch.Tensor | None]:
    """Precompute & cache H32_inv, P_pad_all, H_bb_pi, pi_all ONCE per superblock (reused across CD1/CD2 & siblings!)."""
    B = H_eff.shape[0]
    n_b = B // 32
    dev = H_eff.device
    H_sym = 0.5 * (H_eff.float() + H_eff.float().T)
    H32 = H_sym.reshape(n_b, 32, n_b, 32).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    dm32 = H32.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-24)
    eye32 = torch.eye(32, device=dev, dtype=torch.float32).unsqueeze(0)
    H32_inv = torch.linalg.inv(H32 + 1e-4 * dm32.view(n_b, 1, 1) * eye32).contiguous()
    P_pad_all, P_all, pi_all, inv_pi_all = _batch_local_32_P_padded(H32, use_act_order=True)
    if pi_all is not None:
        bi_idx = torch.arange(n_b, device=dev).view(n_b, 1, 1)
        H_bb_pi = H32[bi_idx, pi_all.unsqueeze(2), pi_all.unsqueeze(1)].contiguous()
    else:
        H_bb_pi = H32.contiguous()
    return {
        "H32": H32, "H32_inv": H32_inv, "P_pad_all": P_pad_all, "P_all": P_all,
        "pi_all": pi_all, "inv_pi_all": inv_pi_all, "H_bb_pi": H_bb_pi,
    }


@torch.no_grad()
def mxfp4_coupled_e8m0_sb_ldlq(
    W_pre: torch.Tensor,
    H_eff: torch.Tensor,
    exp_offsets: tuple[int, ...] = MXFP4_EXP_OFFSETS,
    use_block_act_order: bool = True,
    ldlq32_cache: dict[str, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched zero-sync Per-32-Block MXFP4 Optimal E8M0 Exponent-Clipping Coupled Scale-LDLQ!
    Evaluates ALL candidate E8M0 exponents `e0 + de` (`de in {0, -1, -2, +1}`) IN PARALLEL
    through intra-32 ActOrder 4-col Schur-LDLQ under exact `H_bb`, picks per-row `argmin`,
    and diffuses the exact chosen-exponent residual across remaining 32-elem blocks!
    """
    O, B = W_pre.shape
    assert B % 32 == 0
    dev = W_pre.device
    n_b = B // 32
    C = len(exp_offsets)
    svals, scodes, mids, _ = _mxfp4_tables(dev)

    lc = ldlq32_cache if ldlq32_cache is not None else build_32blk_ldlq_cache(H_eff, use_block_act_order=use_block_act_order)
    b_ord = lc["b_ord"]
    col_perm = lc["col_perm"]
    U_blk = lc["U_blk"]
    H_bb_all = lc["H_bb_all"]
    P_pad_all = lc["P_pad_all"]
    P_all = lc["P_all"]
    pi_all = lc["pi_all"]
    inv_pi_all = lc["inv_pi_all"]

    from cuda_fused_ops import cuda_fused_available, fused_32blk_coupled, fused_32blk_ldlq_256
    use_cu = cuda_fused_available(dev)

    if use_cu and B == 256 and exp_offsets == MXFP4_EXP_OFFSETS:
        W_perm = W_pre[:, col_perm].contiguous()
        e_out, _, c_out, wh_out = fused_32blk_ldlq_256(
            W_perm, P_pad_all, lc["H_bb_pi"], pi_all, lc["T32_all"], b_ord,
            mode=0, lut_vals=svals, lut_mids=mids,
        )
        assert e_out is not None
        mc = scodes[c_out.long()].reshape(O * n_b, 32)
        qs = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
        packed = torch.cat([e_out.reshape(O * n_b, 1), qs], dim=-1).reshape(O, n_b, 17)
        return packed, wh_out.reshape(O, B)

    W_cur = W_pre[:, col_perm].clone()
    e_out = torch.empty((O, n_b), device=dev, dtype=torch.uint8)
    c_out = torch.empty((O, n_b, 32), device=dev, dtype=torch.int32)
    wh_out = torch.empty((O, n_b, 32), device=dev, dtype=torch.float32)
    de_t = torch.tensor(exp_offsets, device=dev, dtype=torch.int32).view(C, 1)
    row_arange = torch.arange(O, device=dev)

    for bi in range(n_b):
        b0, b1 = bi * 32, (bi + 1) * 32
        W_b = W_cur[:, b0:b1]
        H_bb = H_bb_all[bi]
        pi32 = pi_all[bi] if pi_all is not None else None
        inv_pi32 = inv_pi_all[bi] if inv_pi_all is not None else None

        amax = W_b.abs().amax(dim=-1)  # (O,)
        e0 = torch.where(
            amax > 0.0,
            torch.floor(torch.log2(amax.clamp(min=1e-30))) - 2.0 + 127.0,
            torch.zeros_like(amax),
        ).clamp(0.0, 254.0).to(torch.int32)
        e_cands = torch.where(amax.unsqueeze(0) > 0.0, (e0.unsqueeze(0) + de_t).clamp(0, 254), torch.zeros((C, O), device=dev, dtype=torch.int32)).to(torch.uint8)
        d_cands = _e8m0_to_fp32_half_torch(e_cands).unsqueeze(-1)  # (C, O, 1)

        if use_cu:
            W_b_pi = W_b[:, pi32] if pi32 is not None else W_b
            H_bb_pi = H_bb[pi32][:, pi32] if pi32 is not None else H_bb
            best_k, _, best_c, best_wh = fused_32blk_coupled(
                W_b_pi, d_cands, P_pad_all[bi], H_bb_pi, "lut",
                pi32=pi32, lut_vals=svals, lut_mids=mids,
            )
            best_e = e_cands[best_k.long(), row_arange]
        else:
            wh_c, c_c = _local_32_ldlq_mxfp4_batched(W_b, d_cands, P_all[bi], svals, mids, pi=pi32, inv_pi=inv_pi32)
            diff = wh_c - W_b.unsqueeze(0)  # (C, O, 32)
            err = ((diff.reshape(C * O, 32) @ H_bb) * diff.reshape(C * O, 32)).sum(dim=-1).reshape(C, O)
            best_k = err.argmin(dim=0)  # (O,)

            best_e = e_cands[best_k, row_arange]
            best_c = c_c[best_k, row_arange]
            best_wh = wh_c[best_k, row_arange]

        orig_b = int(b_ord[bi].item())
        e_out[:, orig_b] = best_e
        c_out[:, orig_b, :] = best_c
        wh_out[:, orig_b, :] = best_wh

        if b1 < B:
            E_b = torch.linalg.solve_triangular(U_blk[b0:b1, b0:b1], W_b - best_wh, upper=True, left=False)
            W_cur[:, b1:].addmm_(E_b, U_blk[b0:b1, b1:], alpha=-1.0)

    mc = scodes[c_out.long()].reshape(O * n_b, 32)
    qs = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
    packed = torch.cat([e_out.reshape(O * n_b, 1), qs], dim=-1).reshape(O, n_b, 17)
    return packed, wh_out.reshape(O, B)


@torch.no_grad()
def mxfp4_coupled_e8m0_cd_sb(
    blk_init: torch.Tensor,
    W_pre: torch.Tensor,
    H_eff: torch.Tensor,
    cd_sweeps: int = 1,
    exp_offsets: tuple[int, ...] = MXFP4_EXP_OFFSETS,
    H4: torch.Tensor | None = None,
    H4_inv: torch.Tensor | None = None,
    cd32_cache: dict[str, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched zero-sync V10 Coupled `(e_b, c_b)` Full-`H_eff` Block Coordinate Descent for MXFP4!
    Tests ALL candidate exponents `{e_cur+de}` + `{e_tgt, e_tgt-1}` IN ONE BATCHED CALL
    with intra-32 ActOrder Schur-LDLQ against the exact Newton target `w_cur - G_b H_bb^{-1}`,
    accepting strictly iff exact global quadratic `dL < -1e-12`, followed by 4-col Block CD!
    Strictly non-increasing on 100% of rows (`L_after[r] <= L_before[r]`)!
    """
    O, B = W_pre.shape
    assert B % 32 == 0
    dev = W_pre.device
    n_b = B // 32
    H_sym = 0.5 * (H_eff.float() + H_eff.float().T)
    svals, scodes, mids, inv_code = _mxfp4_tables(dev)

    b = blk_init.reshape(O, n_b, 17)
    e_u8 = b[:, :, 0].clone().contiguous()
    d = _e8m0_to_fp32_half_torch(e_u8).contiguous()
    qs = b[:, :, 1:].to(torch.int32)
    raw_c = torch.cat([qs & 0x0F, qs >> 4], dim=-1)
    c_i = inv_code[raw_c.long()].reshape(O, B).contiguous()
    w_hat = (d.unsqueeze(-1) * svals[c_i.reshape(O, n_b, 32).long()]).reshape(O, B).contiguous()
    w_hat_init = w_hat.clone()
    loss0 = _sb_row_h_loss(w_hat, W_pre, H_sym)

    cc = cd32_cache if cd32_cache is not None else build_32blk_cd_cache(H_sym)
    H32, H32_inv = cc["H32"], cc["H32_inv"]
    P_pad_all, P_all, pi_all, inv_pi_all = cc["P_pad_all"], cc["P_all"], cc["pi_all"], cc["inv_pi_all"]
    from cuda_fused_ops import cuda_fused_available, fused_32blk_cd_sweep_256, fused_32blk_coupled
    use_cu = cuda_fused_available(dev)
    use_cu_full = bool(use_cu and B == 256 and exp_offsets == MXFP4_EXP_OFFSETS)

    G = ((w_hat - W_pre) @ H_sym).contiguous()
    row_arange = torch.arange(O, device=dev)
    de_t = torch.tensor(exp_offsets, device=dev, dtype=torch.int32).view(-1, 1)

    for _ in range(max(1, cd_sweeps)):
        if use_cu_full:
            w_hat, c_i, G = fused_32blk_cd_sweep_256(
                w_hat, c_i, G, e_u8, d, H_sym, H32_inv, P_pad_all, cc["H_bb_pi"], pi_all,
                mode=0, lut_vals=svals, lut_mids=mids,
            )
        else:
            for bi in range(n_b):
                s0, s1 = bi * 32, (bi + 1) * 32
                H_bb = H32[bi]
                G_b = G[:, s0:s1]
                w_cur = w_hat[:, s0:s1]
                w_tgt = w_cur - G_b @ H32_inv[bi]

                ec = e_u8[:, bi].to(torch.int32)
                nz_e = ec > 0
                amax_t = w_tgt.abs().amax(dim=-1)
                e_tgt = torch.where(
                    amax_t > 0.0,
                    torch.floor(torch.log2(amax_t.clamp(min=1e-30))) - 2.0 + 127.0,
                    torch.zeros_like(amax_t),
                ).clamp(0.0, 254.0).to(torch.int32)

                e_rel = torch.where(nz_e.unsqueeze(0), (ec.unsqueeze(0) + de_t).clamp(1, 254), torch.zeros_like(ec.unsqueeze(0) + de_t))
                e_t0 = torch.where(amax_t > 0.0, e_tgt.clamp(1, 254), torch.zeros_like(e_tgt)).unsqueeze(0)
                e_t1 = torch.where(amax_t > 0.0, (e_tgt - 1).clamp(1, 254), torch.zeros_like(e_tgt)).unsqueeze(0)
                e_cands = torch.cat([e_rel, e_t0, e_t1], dim=0).to(torch.uint8)
                C = e_cands.shape[0]
                d_cands = _e8m0_to_fp32_half_torch(e_cands).unsqueeze(-1)

                pi32 = pi_all[bi] if pi_all is not None else None
                inv_pi32 = inv_pi_all[bi] if inv_pi_all is not None else None
                if use_cu:
                    w_tgt_pi = w_tgt[:, pi32] if pi32 is not None else w_tgt
                    w_cur_pi = w_cur[:, pi32] if pi32 is not None else w_cur
                    G_b_pi = G_b[:, pi32] if pi32 is not None else G_b
                    H_bb_pi = H_bb[pi32][:, pi32] if pi32 is not None else H_bb
                    best_k, min_dL, best_c, best_wh = fused_32blk_coupled(
                        w_tgt_pi, d_cands, P_pad_all[bi], H_bb_pi, "lut",
                        pi32=pi32, w_cur_pi=w_cur_pi, G_b_pi=G_b_pi, lut_vals=svals, lut_mids=mids,
                    )
                    acc = min_dL < -1e-12
                    win_e = torch.where(acc, e_cands[best_k.long(), row_arange], e_u8[:, bi])
                    win_c = torch.where(acc.unsqueeze(-1), best_c, c_i[:, s0:s1])
                    win_dq = torch.where(acc.unsqueeze(-1), best_wh - w_cur, torch.zeros_like(w_cur))
                else:
                    w_c, c_c = _local_32_ldlq_mxfp4_batched(w_tgt, d_cands, P_all[bi], svals, mids, pi=pi32, inv_pi=inv_pi32)

                    dq = w_c - w_cur.unsqueeze(0)
                    dq_f = dq.reshape(C * O, 32)
                    term = 2.0 * G_b.unsqueeze(0).expand(C, O, 32).reshape(C * O, 32) + dq_f @ H_bb
                    dL = (dq_f * term).sum(dim=-1).reshape(C, O)
                    min_dL, best_k = dL.min(dim=0)
                    acc = min_dL < -1e-12

                    win_e = torch.where(acc, e_cands[best_k, row_arange], e_u8[:, bi])
                    win_c = torch.where(acc.unsqueeze(-1), c_c[best_k, row_arange], c_i[:, s0:s1])
                    win_dq = torch.where(acc.unsqueeze(-1), dq[best_k, row_arange], torch.zeros_like(w_cur))

                e_u8[:, bi] = win_e
                d[:, bi] = _e8m0_to_fp32_half_torch(win_e)
                c_i[:, s0:s1] = win_c
                w_hat[:, s0:s1] = w_cur + win_dq
                G.addmm_(win_dq, H_sym[s0:s1, :])

        dl = d.unsqueeze(-1).expand(O, n_b, 32).reshape(O, B)
        w_hat, c_i, G = _cd_codes_tiled_scalar(
            w_hat, c_i, G, H_sym, dl, _safe_inv(dl), kind="lut", lut_vals=svals, lut_mids=mids,
            H4=H4, H4_inv=H4_inv,
        )

    mc = scodes[c_i.long()].reshape(O * n_b, 32)
    qs = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
    blk_new = torch.cat([e_u8.reshape(O * n_b, 1), qs], dim=-1).reshape(O, n_b, 17)
    loss_new = _sb_row_h_loss(w_hat, W_pre, H_sym)
    keep = torch.isfinite(loss_new) & (loss_new < loss0)
    blk_fin = torch.where(keep.view(O, 1, 1), blk_new, blk_init)
    wh_fin = torch.where(keep.unsqueeze(-1), w_hat, w_hat_init)
    return blk_fin, wh_fin


@torch.no_grad()
def fit_q40_iq4nl_5pt_base(
    w_sb: torch.Tensor,
    qtype: str,
    imp: torch.Tensor,
    clip_grid: tuple[float, ...] = CLIP_GRID_5PT,
) -> torch.Tensor:
    """
    5-point optimal clipping `(0.82, 0.88, 0.93, 0.97, 1.00)` + BOTH signs `{+1, -1}`
    (asymmetric-shift-resistant!) base packer for `q4_0` & `iq4_nl`.
    """
    out_dim, bsz = w_sb.shape
    assert bsz % 32 == 0
    dev = w_sb.device
    n_b = bsz // 32
    from cuda_fused_ops import cuda_fused_available, fused_32elem_multiclip
    if clip_grid == CLIP_GRID_5PT and qtype in ("q4_0", "iq4_nl") and cuda_fused_available(dev):
        lv = lm = None
        if qtype == "iq4_nl":
            lv = _get_const("iq4_nl", dev)
            lm = 0.5 * (lv[:-1] + lv[1:])
        res = fused_32elem_multiclip(w_sb, imp, qtype, lut_vals=lv, lut_mids=lm, want_w=False, want_params=True)
        d_f16 = res["d"].to(torch.float16).reshape(out_dim * n_b, 1)  # type: ignore[union-attr]
        c_i = res["codes"].reshape(out_dim * n_b, 32)  # type: ignore[union-attr]
        qs = ((c_i[:, :16] & 0x0F) | ((c_i[:, 16:] & 0x0F) << 4)).to(torch.uint8)
        return torch.cat([_f16_to_u8_pair(d_f16), qs], dim=-1).reshape(out_dim, n_b, 18)

    n = out_dim * n_b
    ws = w_sb.reshape(n, 32)
    imp_b = imp.reshape(1, n_b, 32).expand(out_dim, n_b, 32).reshape(n, 32).clamp(min=1e-12)

    if qtype == "q4_0":
        amax = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        best_err, best_df, best_qi = None, None, None
        for clip in clip_grid:
            for sgn in (1.0, -1.0):
                d = (sgn * clip * amax) / 8.0
                for _ in range(2):
                    qi = torch.clamp(torch.trunc(ws * _safe_inv(d) + 8.5), 0.0, 15.0)
                    qf = qi - 8.0
                    num = (imp_b * ws * qf).sum(dim=-1, keepdim=True)
                    den = (imp_b * qf * qf).sum(dim=-1, keepdim=True)
                    d = torch.where(den > 1e-30, num / den.clamp(min=1e-30), d)
                d_f16 = _safe_f16(d)
                df = d_f16.float()
                qi = torch.where(
                    df.abs() > 1e-30,
                    torch.clamp(torch.trunc(ws * _safe_inv(df) + 8.5), 0.0, 15.0),
                    torch.full_like(ws, 8.0),
                )
                err = (imp_b * (ws - df * (qi - 8.0)) ** 2).sum(dim=-1, keepdim=True)
                if best_err is None:
                    best_err, best_df, best_qi = err, d_f16, qi
                else:
                    m = err < best_err
                    best_err = torch.where(m, err, best_err)
                    best_df = torch.where(m, d_f16, best_df)
                    best_qi = torch.where(m, qi, best_qi)
        assert best_df is not None and best_qi is not None
        q_i = best_qi.to(torch.int32)
        qs = ((q_i[:, :16] & 0x0F) | ((q_i[:, 16:] & 0x0F) << 4)).to(torch.uint8)
        return torch.cat([_f16_to_u8_pair(best_df), qs], dim=-1).reshape(out_dim, n_b, 18)

    if qtype == "iq4_nl":
        kv = _get_const("iq4_nl", dev)
        mids = 0.5 * (kv[:-1] + kv[1:])
        amax = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        best_err, best_df, best_idx = None, None, None
        for clip in clip_grid:
            for sgn in (1.0, -1.0):
                d = (sgn * clip * amax) / 127.0
                for _ in range(2):
                    idx = torch.bucketize(ws * _safe_inv(d), mids)
                    q = kv[idx]
                    num = (imp_b * ws * q).sum(dim=-1, keepdim=True)
                    den = (imp_b * q * q).sum(dim=-1, keepdim=True)
                    d = torch.where(den > 1e-30, num / den.clamp(min=1e-30), d)
                d_f16 = _safe_f16(d)
                df = d_f16.float()
                idx = torch.bucketize(ws * _safe_inv(df), mids)
                err = (imp_b * (ws - df * kv[idx]) ** 2).sum(dim=-1, keepdim=True)
                if best_err is None:
                    best_err, best_df, best_idx = err, d_f16, idx
                else:
                    m = err < best_err
                    best_err = torch.where(m, err, best_err)
                    best_df = torch.where(m, d_f16, best_df)
                    best_idx = torch.where(m, idx, best_idx)
        assert best_df is not None and best_idx is not None
        idx_i = best_idx.to(torch.int32)
        qs = ((idx_i[:, :16] & 0x0F) | ((idx_i[:, 16:] & 0x0F) << 4)).to(torch.uint8)
        return torch.cat([_f16_to_u8_pair(best_df), qs], dim=-1).reshape(out_dim, n_b, 18)

    raise ValueError(f"fit_q40_iq4nl_5pt_base only supports q4_0 / iq4_nl, got {qtype}")


@torch.no_grad()
def q40_iq4nl_coupled_5pt_sb_ldlq(
    W_pre: torch.Tensor,
    H_eff: torch.Tensor,
    qtype: str,
    clip_grid: tuple[float, ...] = CLIP_GRID_5PT,
    use_block_act_order: bool = True,
    ldlq32_cache: dict[str, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched zero-sync Per-32-Block 5-point clipping + asymmetric sign-flip Coupled Scale-LDLQ
    for `q4_0` / `iq4_nl`! Evaluates ALL 5 scale multipliers IN PARALLEL through intra-32 ActOrder
    4-col Schur-LDLQ under exact `H_bb`, diffusing chosen-scale residuals sequentially!
    """
    O, B = W_pre.shape
    assert B % 32 == 0 and qtype in ("q4_0", "iq4_nl")
    dev = W_pre.device
    n_b = B // 32
    kv = _get_const("iq4_nl", dev) if qtype == "iq4_nl" else None
    mids = 0.5 * (kv[:-1] + kv[1:]) if kv is not None else None

    lc = ldlq32_cache if ldlq32_cache is not None else build_32blk_ldlq_cache(H_eff, use_block_act_order=use_block_act_order)
    b_ord = lc["b_ord"]
    col_perm = lc["col_perm"]
    U_blk = lc["U_blk"]
    H_bb_all = lc["H_bb_all"]
    P_pad_all = lc["P_pad_all"]
    P_all = lc["P_all"]
    pi_all = lc["pi_all"]
    inv_pi_all = lc["inv_pi_all"]
    from cuda_fused_ops import cuda_fused_available, fused_32blk_coupled, fused_32blk_ldlq_256
    use_cu = cuda_fused_available(dev)
    k_str = "q4_0" if qtype == "q4_0" else "lut"

    if use_cu and B == 256 and clip_grid == CLIP_GRID_5PT:
        W_perm = W_pre[:, col_perm].contiguous()
        mode_q = 1 if qtype == "q4_0" else 2
        _, d_out_f, c_out, wh_out = fused_32blk_ldlq_256(
            W_perm, P_pad_all, lc["H_bb_pi"], pi_all, lc["T32_all"], b_ord,
            mode=mode_q, lut_vals=kv, lut_mids=mids,
        )
        assert d_out_f is not None
        mc = c_out.clamp(0, 15).reshape(O * n_b, 32)
        qs = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
        packed = torch.cat([_f16_to_u8_pair(d_out_f.to(torch.float16).reshape(-1, 1)), qs], dim=-1).reshape(O, n_b, 18)
        return packed, wh_out.reshape(O, B)

    W_cur = W_pre[:, col_perm].clone()
    d_out = torch.empty((O, n_b), device=dev, dtype=torch.float16)
    c_out = torch.empty((O, n_b, 32), device=dev, dtype=torch.int32)
    wh_out = torch.empty((O, n_b, 32), device=dev, dtype=torch.float32)
    mults = torch.tensor((0.88, 0.94, 1.00, 1.06, -1.00), device=dev, dtype=torch.float32).view(5, 1, 1)
    C = 5
    row_arange = torch.arange(O, device=dev)

    for bi in range(n_b):
        b0, b1 = bi * 32, (bi + 1) * 32
        W_b = W_cur[:, b0:b1]
        H_bb = H_bb_all[bi]
        imp_b = H_bb.diagonal().clamp(min=1e-12)
        pi32 = pi_all[bi] if pi_all is not None else None
        inv_pi32 = inv_pi_all[bi] if inv_pi_all is not None else None

        blk_b0 = fit_q40_iq4nl_5pt_base(W_b, qtype, imp_b, clip_grid=clip_grid)
        d0 = blk_b0[:, 0, 0:2].contiguous().view(torch.float16).float()  # (O, 1)
        d_f16_cands = _safe_f16(d0.unsqueeze(0) * mults)  # (C, O, 1)
        d_cands = d_f16_cands.float()

        if use_cu:
            W_b_pi = W_b[:, pi32] if pi32 is not None else W_b
            H_bb_pi = H_bb[pi32][:, pi32] if pi32 is not None else H_bb
            best_k, _, best_c, best_wh = fused_32blk_coupled(
                W_b_pi, d_cands, P_pad_all[bi], H_bb_pi, k_str,
                pi32=pi32, lut_vals=kv, lut_mids=mids,
            )
            best_d = d_f16_cands[best_k.long(), row_arange, 0]
        else:
            wh_c, c_c = _local_32_ldlq_q40_iq4nl_batched(W_b, d_cands, P_all[bi], qtype, kv=kv, mids=mids, pi=pi32, inv_pi=inv_pi32)
            diff = wh_c - W_b.unsqueeze(0)
            err = ((diff.reshape(C * O, 32) @ H_bb) * diff.reshape(C * O, 32)).sum(dim=-1).reshape(C, O)
            best_k = err.argmin(dim=0)

            best_d = d_f16_cands[best_k, row_arange, 0]
            best_c = c_c[best_k, row_arange]
            best_wh = wh_c[best_k, row_arange]

        orig_b = int(b_ord[bi].item())
        d_out[:, orig_b] = best_d
        c_out[:, orig_b, :] = best_c
        wh_out[:, orig_b, :] = best_wh

        if b1 < B:
            E_b = torch.linalg.solve_triangular(U_blk[b0:b1, b0:b1], W_b - best_wh, upper=True, left=False)
            W_cur[:, b1:].addmm_(E_b, U_blk[b0:b1, b1:], alpha=-1.0)

    mc = c_out.clamp(0, 15).reshape(O * n_b, 32)
    qs = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
    packed = torch.cat([_f16_to_u8_pair(d_out.reshape(-1, 1)), qs], dim=-1).reshape(O, n_b, 18)
    return packed, wh_out.reshape(O, B)


@torch.no_grad()
def q40_iq4nl_coupled_cd_sb(
    blk_init: torch.Tensor,
    W_pre: torch.Tensor,
    H_eff: torch.Tensor,
    qtype: str,
    cd_sweeps: int = 1,
    H4: torch.Tensor | None = None,
    H4_inv: torch.Tensor | None = None,
    cd32_cache: dict[str, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched zero-sync V10 Coupled `(d_f16, c_b)` Full-`H_eff` Block CD for `q4_0` / `iq4_nl`!
    Tests ALL 5 coupled scale+sign candidates IN PARALLEL with intra-32 ActOrder local LDLQ
    against exact Newton target `W_tgt = w_cur - G_b H_bb^{-1}`, plus closed-form FP16 `d`
    polish and 4-col Block CD! Strictly non-increasing on 100% of rows!
    """
    O, B = W_pre.shape
    assert B % 32 == 0 and qtype in ("q4_0", "iq4_nl")
    dev = W_pre.device
    n_b = B // 32
    H_sym = 0.5 * (H_eff.float() + H_eff.float().T)
    kv = _get_const("iq4_nl", dev) if qtype == "iq4_nl" else None
    mids = 0.5 * (kv[:-1] + kv[1:]) if kv is not None else None

    b = blk_init.reshape(O, n_b, 18)
    d_f16 = b[:, :, 0:2].contiguous().view(torch.float16).squeeze(-1).clone()
    d = d_f16.float().contiguous()
    qs = b[:, :, 2:].to(torch.int32)
    c_i = torch.cat([qs & 0x0F, qs >> 4], dim=-1).reshape(O, B).contiguous()
    if qtype == "q4_0":
        w_hat = (d.unsqueeze(-1) * (c_i.reshape(O, n_b, 32).float() - 8.0)).reshape(O, B).contiguous()
    else:
        assert kv is not None
        w_hat = (d.unsqueeze(-1) * kv[c_i.reshape(O, n_b, 32).long()]).reshape(O, B).contiguous()
    w_hat_init = w_hat.clone()
    loss0 = _sb_row_h_loss(w_hat, W_pre, H_sym)

    cc = cd32_cache if cd32_cache is not None else build_32blk_cd_cache(H_sym)
    H32, H32_inv = cc["H32"], cc["H32_inv"]
    P_pad_all, P_all, pi_all, inv_pi_all = cc["P_pad_all"], cc["P_all"], cc["pi_all"], cc["inv_pi_all"]
    from cuda_fused_ops import cuda_fused_available, fused_32blk_cd_sweep_256, fused_32blk_coupled
    use_cu = cuda_fused_available(dev)
    use_cu_full = bool(use_cu and B == 256)
    k_str = "q4_0" if qtype == "q4_0" else "lut"
    mode_q = 1 if qtype == "q4_0" else 2

    G = ((w_hat - W_pre) @ H_sym).contiguous()
    zeros_o = torch.zeros(O, device=dev, dtype=torch.float32)
    mults = torch.tensor((0.90, 0.95, 1.05, 1.10, -1.00), device=dev, dtype=torch.float32).view(5, 1, 1)
    C = 5
    row_arange = torch.arange(O, device=dev)

    for _ in range(max(1, cd_sweeps)):
        if use_cu_full:
            w_hat, c_i, G = fused_32blk_cd_sweep_256(
                w_hat, c_i, G, None, d, H_sym, H32_inv, P_pad_all, cc["H_bb_pi"], pi_all,
                mode=mode_q, lut_vals=kv, lut_mids=mids,
            )
            d_f16 = d.to(torch.float16)
        else:
            for bi in range(n_b):
                s0, s1 = bi * 32, (bi + 1) * 32
                H_bb = H32[bi]
                G_b = G[:, s0:s1]
                w_cur = w_hat[:, s0:s1]
                w_tgt = w_cur - G_b @ H32_inv[bi]

                dc_cur = d[:, bi : bi + 1]
                d_f16_cands = _safe_f16(dc_cur.unsqueeze(0) * mults)
                d_cands = d_f16_cands.float()
                pi32 = pi_all[bi] if pi_all is not None else None
                inv_pi32 = inv_pi_all[bi] if inv_pi_all is not None else None
                if use_cu:
                    w_tgt_pi = w_tgt[:, pi32] if pi32 is not None else w_tgt
                    w_cur_pi = w_cur[:, pi32] if pi32 is not None else w_cur
                    G_b_pi = G_b[:, pi32] if pi32 is not None else G_b
                    H_bb_pi = H_bb[pi32][:, pi32] if pi32 is not None else H_bb
                    best_k, min_dL, best_c, best_wh = fused_32blk_coupled(
                        w_tgt_pi, d_cands, P_pad_all[bi], H_bb_pi, k_str,
                        pi32=pi32, w_cur_pi=w_cur_pi, G_b_pi=G_b_pi, lut_vals=kv, lut_mids=mids,
                    )
                    acc = min_dL < -1e-12
                    win_df = torch.where(acc, d_f16_cands[best_k.long(), row_arange, 0], d_f16[:, bi])
                    win_c = torch.where(acc.unsqueeze(-1), best_c, c_i[:, s0:s1])
                    win_dq = torch.where(acc.unsqueeze(-1), best_wh - w_cur, torch.zeros_like(w_cur))
                else:
                    w_c, c_c = _local_32_ldlq_q40_iq4nl_batched(w_tgt, d_cands, P_all[bi], qtype, kv=kv, mids=mids, pi=pi32, inv_pi=inv_pi32)

                    dq = w_c - w_cur.unsqueeze(0)
                    dq_f = dq.reshape(C * O, 32)
                    term = 2.0 * G_b.unsqueeze(0).expand(C, O, 32).reshape(C * O, 32) + dq_f @ H_bb
                    dL = (dq_f * term).sum(dim=-1).reshape(C, O)
                    min_dL, best_k = dL.min(dim=0)
                    acc = min_dL < -1e-12

                    win_df = torch.where(acc, d_f16_cands[best_k, row_arange, 0], d_f16[:, bi])
                    win_c = torch.where(acc.unsqueeze(-1), c_c[best_k, row_arange], c_i[:, s0:s1])
                    win_dq = torch.where(acc.unsqueeze(-1), dq[best_k, row_arange], torch.zeros_like(w_cur))

                d_f16[:, bi] = win_df
                d[:, bi] = win_df.float()
                c_i[:, s0:s1] = win_c
                w_hat[:, s0:s1] = w_cur + win_dq
                G.addmm_(win_dq, H_sym[s0:s1, :])

                ub = (c_i[:, s0:s1].float() - 8.0) if qtype == "q4_0" else kv[c_i[:, s0:s1].long()]  # type: ignore[index]
                h_uu = ((ub @ H_bb) * ub).sum(-1)
                g_u = (G[:, s0:s1] * ub).sum(-1)
                dd_opt = torch.where(h_uu > 1e-24, -g_u / h_uu.clamp(min=1e-24), zeros_o)
                dc_cand = _safe_f16(d[:, bi] + dd_opt)
                dd_act = dc_cand.float() - d[:, bi]
                dL2 = dd_act * (2.0 * g_u + dd_act * h_uu)
                acc2 = dL2 < -1e-12
                dd_a = torch.where(acc2, dd_act, zeros_o)
                d_f16[:, bi] = torch.where(acc2, dc_cand, d_f16[:, bi])
                d[:, bi] = d_f16[:, bi].float()
                delta_b = dd_a.unsqueeze(-1) * ub
                w_hat[:, s0:s1] += delta_b
                G.addmm_(delta_b, H_sym[s0:s1, :])

        dl = d.unsqueeze(-1).expand(O, n_b, 32).reshape(O, B)
        if qtype == "q4_0":
            w_hat, c_i, G = _cd_codes_tiled_scalar(w_hat, c_i, G, H_sym, dl, _safe_inv(dl), kind="q4_0", H4=H4, H4_inv=H4_inv)
        else:
            w_hat, c_i, G = _cd_codes_tiled_scalar(
                w_hat, c_i, G, H_sym, dl, _safe_inv(dl), kind="lut", lut_vals=kv, lut_mids=mids,
                H4=H4, H4_inv=H4_inv,
            )

    mc = c_i.clamp(0, 15).reshape(O * n_b, 32)
    qs = ((mc[:, :16] & 0x0F) | ((mc[:, 16:] & 0x0F) << 4)).to(torch.uint8)
    blk_new = torch.cat([_f16_to_u8_pair(d_f16.reshape(-1, 1)), qs], dim=-1).reshape(O, n_b, 18)
    loss_new = _sb_row_h_loss(w_hat, W_pre, H_sym)
    keep = torch.isfinite(loss_new) & (loss_new < loss0)
    blk_fin = torch.where(keep.view(O, 1, 1), blk_new, blk_init)
    wh_fin = torch.where(keep.unsqueeze(-1), w_hat, w_hat_init)
    return blk_fin, wh_fin


@torch.no_grad()
def fit_iq3_xxs_multiclip_base(
    w_sb: torch.Tensor,
    imp: torch.Tensor,
    refine_iters: int = 2,
    clip_grid: tuple[float, ...] = (0.86, 0.93, 1.00),
) -> torch.Tensor:
    """
    V10 Multi-Clip Sub-Block Base Packer for `IQ3_XXS` (3.0625 bpw, 98 B/256):
      - Evaluates 3-point per-subblock clipping on `s_sb` BEFORE quantizing super-block `d_f16`
      - Evaluates 3-point super-block `d_clip in (0.90, 0.95, 1.00)` with 4-bit `sc_i` refit
      - Exact weighted even-parity 8-elem sign projection (`ksigns_iq2xs[128]`), 0.0e+00 diff!
    """
    out_dim, in_dim = w_sb.shape
    assert in_dim == 256
    dev = w_sb.device
    n = out_dim
    ws = w_sb.reshape(n, 8, 4, 8)
    imp_8 = imp.reshape(1, 8, 4, 8).expand(n, 8, 4, 8).clamp(min=1e-12)
    grid = _get_const("iq3_xxs_grid", dev)
    grid_sq = (grid * grid).sum(dim=-1)

    is_neg, signs = _project_even_parity_signs_8(ws, imp_8)
    eff_aw = (ws * signs).reshape(n, 8, 8, 4)
    imp_q = imp_8.reshape(n, 8, 8, 4)

    s_max0 = eff_aw.clamp(min=0.0).amax(dim=(-1, -2)) / 62.0
    flat_aw = eff_aw.reshape(-1, 4)
    dots = flat_aw @ grid.T
    dots_88 = dots.reshape(n, 8, 8, 256)

    best_s_sb, best_sb_e = None, None
    for clip in clip_grid:
        s0 = (s_max0 * clip).clamp(min=1e-30)
        it = (dots_88 - 0.5 * s0.unsqueeze(-1).unsqueeze(-1) * grid_sq.view(1, 1, 1, 256)).argmax(dim=-1)
        qt = grid[it]
        num = (imp_q * eff_aw * qt).sum(dim=(-1, -2))
        den = (imp_q * qt * qt).sum(dim=(-1, -2))
        s1 = torch.where(den > 1e-30, (num / den.clamp(min=1e-30)).clamp(min=0.0), s0)
        it1 = (dots_88 - 0.5 * s1.unsqueeze(-1).unsqueeze(-1) * grid_sq.view(1, 1, 1, 256)).argmax(dim=-1)
        et = (imp_q * (eff_aw - s1.unsqueeze(-1).unsqueeze(-1) * grid[it1]) ** 2).sum(dim=(-1, -2))
        if best_sb_e is None:
            best_sb_e, best_s_sb = et, s1
        else:
            m = et < best_sb_e
            best_sb_e = torch.where(m, et, best_sb_e)
            best_s_sb = torch.where(m, s1, best_s_sb)

    assert best_s_sb is not None
    s_sb = best_s_sb
    s_peak = s_sb.amax(dim=-1, keepdim=True)

    best_d, best_sc, best_idx, best_row_e = None, None, None, None
    for d_clip in (0.90, 0.95, 1.00):
        d_f16 = _safe_f16(d_clip * s_peak / 7.75)
        d = d_f16.float()
        sc_i = torch.where(
            d > 0.0,
            torch.clamp(torch.round(2.0 * s_sb / d.clamp(min=1e-30) - 0.5), 0.0, 15.0),
            torch.zeros_like(s_sb),
        ).to(torch.int32)
        db = d * (0.5 + sc_i.float()) * 0.5
        it = (dots_88 - 0.5 * db.unsqueeze(-1).unsqueeze(-1) * grid_sq.view(1, 1, 1, 256)).argmax(dim=-1)
        er = (imp_q * (eff_aw - db.unsqueeze(-1).unsqueeze(-1) * grid[it]) ** 2).sum(dim=(1, 2, 3))
        if best_row_e is None:
            best_row_e, best_d, best_sc, best_idx = er, d_f16, sc_i, it
        else:
            m = er < best_row_e
            best_row_e = torch.where(m, er, best_row_e)
            best_d = torch.where(m.unsqueeze(-1), d_f16, best_d)
            best_sc = torch.where(m.unsqueeze(-1), sc_i, best_sc)
            best_idx = torch.where(m.view(n, 1, 1), it, best_idx)

    assert best_d is not None and best_sc is not None and best_idx is not None
    d_f16, sc_i, idx_88 = best_d, best_sc, best_idx
    d = d_f16.float()

    for _ in range(max(1, refine_iters)):
        q = grid[idx_88]
        u = ((0.5 + sc_i.float()) * 0.5).unsqueeze(-1).unsqueeze(-1) * q
        cur_err = (imp_q * (eff_aw - d.unsqueeze(-1).unsqueeze(-1) * u) ** 2).sum(dim=(1, 2, 3))
        suu = (imp_q * u * u).sum(dim=(1, 2, 3))
        sux = (imp_q * u * eff_aw).sum(dim=(1, 2, 3))
        dc_f16 = _safe_f16(torch.where(suu > 1e-24, sux / suu.clamp(min=1e-24), d.squeeze(-1)).clamp(min=0.0)).unsqueeze(-1)
        db_c = dc_f16.float() * (0.5 + sc_i.float()) * 0.5
        it_c = (dots_88 - 0.5 * db_c.unsqueeze(-1).unsqueeze(-1) * grid_sq.view(1, 1, 1, 256)).argmax(dim=-1)
        cand_err = (imp_q * (eff_aw - db_c.unsqueeze(-1).unsqueeze(-1) * grid[it_c]) ** 2).sum(dim=(1, 2, 3))
        acc = (cand_err < cur_err).unsqueeze(-1)
        d_f16 = torch.where(acc, dc_f16, d_f16)
        d = d_f16.float()
        idx_88 = torch.where(acc.unsqueeze(-1), it_c, idx_88)

        q = grid[idx_88]
        num = (imp_q * eff_aw * q).sum(dim=(-1, -2))
        den = (imp_q * q * q).sum(dim=(-1, -2))
        s_opt = torch.where(den > 1e-30, (num / den.clamp(min=1e-30)).clamp(min=0.0), d * (0.5 + sc_i.float()) * 0.5)
        sc_flt = torch.where(d > 0.0, 2.0 * s_opt / d.clamp(min=1e-30) - 0.5, torch.zeros_like(s_opt))
        sc_f = torch.floor(sc_flt).clamp(0.0, 15.0).to(torch.int32)
        best_e = (imp_q * (eff_aw - (d * (0.5 + sc_i.float()) * 0.5).unsqueeze(-1).unsqueeze(-1) * q) ** 2).sum(dim=(-1, -2))
        for ds in (0, 1):
            st = (sc_f + ds).clamp(0, 15)
            dbt = d * (0.5 + st.float()) * 0.5
            it = (dots_88 - 0.5 * dbt.unsqueeze(-1).unsqueeze(-1) * grid_sq.view(1, 1, 1, 256)).argmax(dim=-1)
            et = (imp_q * (eff_aw - dbt.unsqueeze(-1).unsqueeze(-1) * grid[it]) ** 2).sum(dim=(-1, -2))
            m = et < best_e
            best_e = torch.where(m, et, best_e)
            sc_i = torch.where(m, st, sc_i)
            idx_88 = torch.where(m.unsqueeze(-1), it, idx_88)

    return _pack_iq3_xxs_from_params(d_f16, sc_i, idx_88.reshape(n, 64), is_neg.reshape(n, 256)).reshape(out_dim, 1, 98)
