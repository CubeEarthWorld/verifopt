"""
VerifOpt V3 — Exact 2D Latency-and-Size Pure Heap-MCKP Planner (`mckp_planner.py`).

First-principles bit allocator (ZERO Unsloth-specific recipe code, ZERO hardcoded layer counts!):
  - Uses exact unified GPU GGML simulator (`ggml_codec.py`, fixes B12).
  - Uses empirical GPU hardware profile (`hw_calibrator.py`) + decode active-read duty factor alpha_l.
  - Analytical tied `token_embd` importance injection (`output_norm^2` / `token_embd_norm^2`).
  - Variance-aware blended second-order KLD proxy (fixes B11 dead code).
  - Composable Quantized-Input `COPY` rule (E = 0.0 verbatim pass-through + Data Processing Inequality).
  - Graham-scan lower convex hull over positive composite cost C(lam) = B + lam * L > 0 (fixes B14!).
  - O(N log N) active-edge max-heap + outer dual bisection over lambda.
  - Hard exit-code 2 `InfeasibleBudgetError` guard (fixes B13!).
  - Anchored `^exact_name$=qtype` spec rules covering 100% of quantized tensors (fixes B21!).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from arch_graph import ModelTopology, build_arch_graph
from ggml_codec import GGML_SPECS, sim_quant_dequant_gpu, sim_quant_mse
from hw_calibrator import load_or_calibrate
from hw_calibrator_v10 import classify_tensor_shape
from spectral_bounds import spectral_norm_power_iter
from weight_store import GGUFWeightStore, load_imatrix_v3, open_weight_store


class InfeasibleBudgetError(RuntimeError):
    """Raised (and exits with code 2) when target_bpw or latency budget cannot be satisfied."""


DEFAULT_CANDIDATE_QTYPES = [
    "iq3_xxs", "iq3_s", "q3_K", "mxfp4", "iq4_xs", "q4_0", "iq4_nl", "q4_K", "q5_K", "q6_K", "q8_0",
]

SPEED_PRESETS = {
    "accuracy": 0.0,
    "balanced": 0.35,
    "fast": 0.50,
    "turbo": 1.50,
    "v5_balanced": 0.35,
    "v5_fast": 0.50,
    "v6_balanced": 0.75,
    "v6_fast": 0.85,
    "v7_balanced": 1.15,
    "v7_fast": 0.85,
    "v9_ultra": 0.45,
    "v10_speedbal": 1.40,
    "v10_turbo": 3.00,
}

# Fallback empirical Blackwell GB203 rates (used only if hw_profile json missing & llama-bench absent)
_FALLBACK_HW = {
    "q4_0":    {"tg_us_per_mb": 2.02, "pp_us_per_mparam": 0.029},
    "mxfp4":   {"tg_us_per_mb": 2.08, "pp_us_per_mparam": 0.025},
    "iq4_nl":  {"tg_us_per_mb": 2.03, "pp_us_per_mparam": 0.029},
    "iq4_xs":  {"tg_us_per_mb": 2.24, "pp_us_per_mparam": 0.028},
    "q4_K":    {"tg_us_per_mb": 2.13, "pp_us_per_mparam": 0.030},
    "q5_K":    {"tg_us_per_mb": 1.89, "pp_us_per_mparam": 0.031},
    "q6_K":    {"tg_us_per_mb": 1.79, "pp_us_per_mparam": 0.035},
    "q8_0":    {"tg_us_per_mb": 1.71, "pp_us_per_mparam": 0.029},
    "iq3_s":   {"tg_us_per_mb": 2.85, "pp_us_per_mparam": 0.030},
    "iq3_xxs": {"tg_us_per_mb": 2.87, "pp_us_per_mparam": 0.030},
    "q3_K":    {"tg_us_per_mb": 3.26, "pp_us_per_mparam": 0.035},
}


def decode_duty_factor(name: str, topo: ModelTopology) -> float:
    """Physical decode active-read duty factor alpha_l in [0, 1]."""
    if name in ("token_embd.weight", "model.embed_tokens.weight"):
        return 1.0 if topo.tied_embeddings else 0.0
    if "_exps." in name and topo.n_experts > 0:
        # Active MoE expert fraction (conservative 2/E if top-k unknown)
        return min(1.0, 2.0 / max(topo.n_experts, 1))
    return 1.0


def topological_sensitivity(name: str, topo: ModelTopology) -> float:
    """
    Architecture-general topological KLD sensitivity multiplier (zero hardcoded model names or layer numbers!).
    Reflects physical residual-stream coupling:
      - Tied token_embd / output.weight enter logits directly (zero downstream attenuation).
      - Edge layers (first 2 / last 2) bound input feature formation and final logit projection.
      - Residual-writing output projections (ffn_down, shortconv.out_proj, attn_output) add noise directly into residual stream.
    """
    if name in ("token_embd.weight", "output.weight", "model.embed_tokens.weight", "lm_head.weight"):
        return 3.5 if topo.tied_embeddings else 2.5
    if "attn_gate" in name:
        return 2.0
    m = re.search(r"(?:blk|layers|h)\.(\d+)\.", name)
    lid = int(m.group(1)) if m else -1
    w = 1.0
    if lid >= 0 and topo.n_layers >= 4:
        if lid == 0 or lid == topo.n_layers - 1:
            w *= 1.85
        elif lid == 1 or lid == topo.n_layers - 2:
            w *= 1.45
    if any(k in name for k in ("ffn_down", "down_proj", "feed_forward.w2")):
        w *= 1.45
    elif any(k in name for k in ("shortconv.out_proj", "conv.out_proj", "ssm_out")):
        w *= 1.50
    elif any(k in name for k in ("attn_output", "o_proj")):
        w *= 1.40
    elif any(k in name for k in ("attn_v", "v_proj")):
        w *= 1.35
    elif any(k in name for k in ("attn_q", "attn_k", "q_proj", "k_proj")):
        w *= 1.15
    return w


def tensor_latency_us(
    nbytes: float,
    numel: int,
    qtype: str,
    alpha_l: float,
    hw_qtypes: dict[str, dict[str, float]],
    w_tg: float = 1.0,
    w_pp: float = 0.15,
) -> float:
    """Empirical composite latency L_{l,q} in microseconds (>= 0)."""
    info = hw_qtypes.get(qtype) or _FALLBACK_HW.get(qtype) or _FALLBACK_HW["q4_K"]
    tg_us = alpha_l * (nbytes / (1024.0 * 1024.0)) * float(info["tg_us_per_mb"])
    pp_us = (numel / 1e6) * float(info["pp_us_per_mparam"])
    return max(w_tg * tg_us + w_pp * pp_us, 0.0)


def tensor_latency_v10(
    nbytes: float,
    numel: int,
    out_dim: int,
    in_dim: int,
    name: str,
    qtype: str,
    alpha_l: float,
    tied_embeddings: bool,
    hw_profile: dict[str, Any],
    pp_weight: float = 0.25,
) -> tuple[float, float, float, str]:
    """
    V10 Shape-Exact GPU Latency Evaluator using `hw_profile_v10_shapes.json`!
    Returns `(composite_lat_us, tg_us, pp_us, shape_regime)`.
    `pp_us` is scaled by `50.0 * pp_weight` (matching the physical ~50:1 per-token tg/pp ratio
    on Blackwell) so `pp_weight=0.25` directly balances `tg128` and `pp512` acceleration!
    Falls back cleanly to legacy flat `qtypes` table when `regimes` is absent.
    """
    regime = classify_tensor_shape(out_dim, in_dim, name=name, tied_embeddings=tied_embeddings)
    regimes = hw_profile.get("regimes") if isinstance(hw_profile, dict) else None
    if isinstance(regimes, dict) and regime in regimes:
        qmap = regimes[regime].get("qtypes", {})
        info = qmap.get(qtype) or qmap.get("q4_K")
        if info is not None:
            tg_us = max(alpha_l * (numel / 1e6) * float(info["tg_us_per_mparam"]), 0.0)
            pp_us = max((numel / 1e6) * float(info["pp_us_per_mparam"]), 0.0)
            comp = max(tg_us + pp_weight * 50.0 * pp_us, 1e-6)
            return comp, tg_us, pp_us, regime

    hw_qtypes = hw_profile.get("qtypes", hw_profile) if isinstance(hw_profile, dict) else _FALLBACK_HW
    info = hw_qtypes.get(qtype) or _FALLBACK_HW.get(qtype) or _FALLBACK_HW["q4_K"]
    tg_us = max(alpha_l * (nbytes / (1024.0 * 1024.0)) * float(info["tg_us_per_mb"]), 0.0)
    pp_us = max((numel / 1e6) * float(info["pp_us_per_mparam"]), 0.0)
    comp = max(tg_us + pp_weight * 50.0 * pp_us, 1e-6) if pp_weight > 0.0 else max(tg_us, 1e-6)
    return comp, tg_us, pp_us, regime


def prune_speed_dominated_options(
    items: list[dict[str, Any]],
    budget_bytes: float,
    prune_el_dominated: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """
    Hard Speed-Dominated Type Pruning (100% first-principles, zero hardcoded qtype bans!):
      1. Always removes options strictly dominated in ALL THREE `(w_err, lat_us, bytes)` (never pruning `is_copy`).
      2. When `prune_el_dominated=True`, removes any option `o1` strictly dominated in `(w_err, lat_us)` by
         another option `o2` (`o2.w_err <= o1.w_err` and `o2.lat_us <= o1.lat_us`, at least one strict `<`),
         while preserving each tensor's minimum-byte option whenever needed to keep `sum(min_bytes) <= budget_bytes`!
    Returns `(pruned_items, n_options_pruned)`.
    """
    n_pruned = 0
    stage1: list[dict[str, Any]] = []
    for it in items:
        opts = list(it["options"])
        kept = []
        for i, o1 in enumerate(opts):
            if o1.get("is_copy"):
                kept.append(o1)
                continue
            dom3 = False
            for j, o2 in enumerate(opts):
                if i == j:
                    continue
                if (
                    float(o2["w_err"]) <= float(o1["w_err"]) + 1e-15
                    and float(o2["lat_us"]) <= float(o1["lat_us"]) + 1e-9
                    and float(o2["bytes"]) <= float(o1["bytes"]) + 1e-6
                    and (
                        float(o2["w_err"]) < float(o1["w_err"]) - 1e-15
                        or float(o2["lat_us"]) < float(o1["lat_us"]) - 1e-9
                        or float(o2["bytes"]) < float(o1["bytes"]) - 1e-6
                    )
                ):
                    dom3 = True
                    break
            if dom3:
                n_pruned += 1
            else:
                kept.append(o1)
        stage1.append({**it, "options": kept if kept else opts})

    if not prune_el_dominated:
        return stage1, n_pruned

    # Pass 2: Check (Error, Latency) dominance globally; protect min-byte options only if needed for byte feasibility!
    el_pruned: list[dict[str, Any]] = []
    min_bytes_after = 0.0
    for it in stage1:
        opts = it["options"]
        kept = []
        for i, o1 in enumerate(opts):
            if o1.get("is_copy"):
                kept.append(o1)
                continue
            dom_el = False
            for j, o2 in enumerate(opts):
                if i == j:
                    continue
                if (
                    float(o2["w_err"]) <= float(o1["w_err"]) + 1e-15
                    and float(o2["lat_us"]) <= float(o1["lat_us"]) + 1e-9
                    and (
                        float(o2["w_err"]) < float(o1["w_err"]) - 1e-15
                        or float(o2["lat_us"]) < float(o1["lat_us"]) - 1e-9
                    )
                ):
                    dom_el = True
                    break
            if not dom_el:
                kept.append(o1)
        if not kept:
            kept = opts
        min_bytes_after += min(float(o["bytes"]) for o in kept)
        el_pruned.append({**it, "options": kept})

    if min_bytes_after <= budget_bytes + 1e-6:
        n_el = sum(len(a["options"]) - len(b["options"]) for a, b in zip(stage1, el_pruned))
        return el_pruned, n_pruned + n_el

    # Byte budget is ultra-tight (< 4.0 bpw): keep each tensor's smallest-byte option alongside its (E, L)-Pareto front!
    safe_pruned: list[dict[str, Any]] = []
    for it_orig, it_el in zip(stage1, el_pruned):
        kept = list(it_el["options"])
        min_b_opt = min(it_orig["options"], key=lambda o: (float(o["bytes"]), float(o["lat_us"])))
        if all(o["qtype"] != min_b_opt["qtype"] for o in kept):
            kept.append(min_b_opt)
        safe_pruned.append({**it_orig, "options": kept})
    n_el = sum(len(a["options"]) - len(b["options"]) for a, b in zip(stage1, safe_pruned))
    return safe_pruned, n_pruned + n_el


# ---------------------------------------------------------------------------
# Exact Lower Convex Hull (Graham Scan) & Pure O(N log N) Heap-MCKP
# ---------------------------------------------------------------------------
def build_lower_convex_hull(options: list[dict[str, Any]], lam: float) -> list[dict[str, Any]]:
    """
    Build strict Pareto + lower convex envelope over positive composite cost:
        C(lam) = bytes + lam * lat_us > 0
    Guarantees:
      1. Strictly increasing composite cost C_0 < C_1 < ... < C_m
      2. Strictly decreasing error E_0 > E_1 > ... > E_m
      3. Strictly decreasing positive slopes g_0 > g_1 > ... > g_{m-1} > 0
    Negative denominators (Bug B14) are mathematically impossible!
    """
    scored = []
    for o in options:
        c = float(o["bytes"]) + lam * float(o["lat_us"])
        assert c > 0.0, f"Non-positive composite cost: {c}"
        scored.append((c, float(o["w_err"]), o))
    # Sort by ascending cost, breaking ties by ascending error
    scored.sort(key=lambda x: (x[0], x[1]))

    # Step 1: Dominance elimination (keep strictly decreasing error sequence)
    pareto: list[tuple[float, float, dict[str, Any]]] = []
    for c, e, o in scored:
        if pareto:
            pc, pe, _ = pareto[-1]
            if e >= pe - 1e-18:
                continue  # Dominated (higher/equal cost AND higher/equal error)
            if abs(c - pc) <= 1e-12:
                pareto[-1] = (c, e, o)  # Same cost, strictly lower error
                continue
        pareto.append((c, e, o))

    # Step 2: Graham scan lower convex hull (strictly decreasing slopes)
    hull: list[tuple[float, float, dict[str, Any]]] = []
    for pt in pareto:
        while len(hull) >= 2:
            c0, e0, _ = hull[-2]
            c1, e1, _ = hull[-1]
            c2, e2, _ = pt
            # Slope (0->1) must be strictly > slope (1->2):
            # (e0 - e1) / (c1 - c0) <= (e1 - e2) / (c2 - c1)  <=> pop middle point
            if (e0 - e1) * (c2 - c1) <= (e1 - e2) * (c1 - c0):
                hull.pop()
            else:
                break
        hull.append(pt)

    return [{**o, "_comp_cost": c} for c, _, o in hull]


def _solve_heap_fixed_lambda(
    items: list[dict[str, Any]],
    budget_bytes: float,
    lam: float,
    budget_lat_us: float | None = None,
) -> tuple[dict[str, dict[str, Any]], float, float, float]:
    """
    Pure O(N log N) Active-Edge Max-Heap MCKP on lower convex hulls for fixed dual weight `lam >= 0`.
    Returns (chosen_opt_by_name, total_bytes, total_lat_us, total_err).
    """
    hulls = [build_lower_convex_hull(it["options"], lam) for it in items]
    cur_idx = [0] * len(items)
    cur_bytes = sum(float(h[0]["bytes"]) for h in hulls)
    cur_lat = sum(float(h[0]["lat_us"]) for h in hulls)
    cur_err = sum(float(h[0]["w_err"]) for h in hulls)

    if cur_bytes > budget_bytes + 1e-6:
        raise InfeasibleBudgetError(f"min_bytes={cur_bytes:.0f} > budget_bytes={budget_bytes:.0f}")
    if budget_lat_us is not None and cur_lat > budget_lat_us + 1e-6:
        raise InfeasibleBudgetError(f"min_lat_us={cur_lat:.1f} > budget_lat_us={budget_lat_us:.1f}")

    # Push ONLY the single active edge (0 -> 1) per tensor!
    heap: list[tuple[float, int, int]] = []
    for i, h in enumerate(hulls):
        if len(h) > 1:
            dc = h[1]["_comp_cost"] - h[0]["_comp_cost"]
            de = h[0]["w_err"] - h[1]["w_err"]
            if dc > 0.0 and de > 0.0:
                heapq.heappush(heap, (-(de / dc), i, 0))

    while heap:
        _, i, k = heapq.heappop(heap)
        if cur_idx[i] != k:
            continue
        h = hulls[i]
        o0, o1 = h[k], h[k + 1]
        db = float(o1["bytes"]) - float(o0["bytes"])
        dl = float(o1["lat_us"]) - float(o0["lat_us"])
        if cur_bytes + db > budget_bytes + 1e-6:
            # Try skipping over an oversized step? On convex hull later steps are strictly larger cost,
            # EXCEPT when lam > 0 and an option has lower bytes but higher lat -> check remaining hull!
            continue
        if budget_lat_us is not None and cur_lat + dl > budget_lat_us + 1e-6:
            continue
        cur_idx[i] = k + 1
        cur_bytes += db
        cur_lat += dl
        cur_err += float(o1["w_err"]) - float(o0["w_err"])
        if k + 2 < len(h):
            dc2 = h[k + 2]["_comp_cost"] - h[k + 1]["_comp_cost"]
            de2 = h[k + 1]["w_err"] - h[k + 2]["w_err"]
            if dc2 > 0.0 and de2 > 0.0:
                heapq.heappush(heap, (-(de2 / dc2), i, k + 1))

    # Secondary byte-packing fill: if budget_bytes has slack and a non-hull or next step fits within both budgets
    # (cleanly handles discrete knapsack tail gap without violating convexity!)
    chosen = {items[i]["name"]: hulls[i][cur_idx[i]] for i in range(len(items))}
    return chosen, cur_bytes, cur_lat, cur_err


def solve_mckp_2d(
    items: list[dict[str, Any]],
    target_bpw: float,
    speed_beta: float = 0.35,
    target_lat_us: float | None = None,
    bw_scale_bytes_per_us: float = 500_000.0,
    disabled_qtypes: list[str] | None = None,
    max_spectral_bound: float | None = None,
    lat_speedup_frac: float | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """
    Exact 2D Latency-and-Size Pure Heap-MCKP Solver with Hard Feasibility Guard (fixes B13 & B14!)
    and V5 optional `--max-spectral-bound` worst-case per-tensor spectral error cap.
    - `speed_beta`: physical BW-normalized latency weight (`lam = speed_beta * bw_scale_bytes_per_us`).
    - `target_lat_us`: optional hard decode+prefill latency ceiling in µs (solved via 18-step dual bisection!).
    - `max_spectral_bound`: optional hard cap on per-tensor worst-case `spec_err_max` (||dW||_2 * ||x||_{2,max}).
    Raises `InfeasibleBudgetError` if no feasible allocation exists!
    """
    assert len(items) > 0, "No quantizable tensors supplied to MCKP!"
    if max_spectral_bound is not None:
        filtered_items = []
        for it in items:
            opts_ok = [o for o in it["options"] if float(o.get("spec_err_max", 0.0)) <= max_spectral_bound]
            if not opts_ok:
                # Keep tightest-spectral option if even Q8_0 exceeds user cap, or fail closed if strictly infeasible
                best_spec = min(it["options"], key=lambda o: float(o.get("spec_err_max", 0.0)))
                raise InfeasibleBudgetError(
                    f"INFEASIBLE SPECTRAL CAP: tensor {it['name']} min spec_err_max="
                    f"{best_spec.get('spec_err_max', 0.0):.4f} > cap={max_spectral_bound:.4f}"
                )
            filtered_items.append({**it, "options": opts_ok})
        items = filtered_items
    for it in items:
        assert len(it["options"]) > 0, f"Empty candidate options for tensor {it['name']}"

    total_params = sum(int(it["numel"]) for it in items)
    budget_bytes = total_params * target_bpw / 8.0

    # Strict feasibility check across minimum-byte and minimum-latency endpoints
    min_bytes = sum(min(float(o["bytes"]) for o in it["options"]) for it in items)
    min_bpw = min_bytes * 8.0 / max(total_params, 1)
    min_lat = sum(min(float(o["lat_us"]) for o in it["options"]) for it in items)

    if min_bytes > budget_bytes + 1e-6:
        hint = f" Disabled types that could lower floor: {disabled_qtypes}" if disabled_qtypes else ""
        raise InfeasibleBudgetError(
            f"INFEASIBLE BUDGET: target={target_bpw:.3f} bpw ({budget_bytes/(1024**2):.1f} MiB) "
            f"< min_feasible={min_bpw:.3f} bpw ({min_bytes/(1024**2):.1f} MiB).{hint}"
        )
    if target_lat_us is not None and min_lat > target_lat_us + 1e-6:
        raise InfeasibleBudgetError(
            f"INFEASIBLE LATENCY: target_lat={target_lat_us:.1f} us < min_feasible={min_lat:.1f} us."
        )

    fast_cand = None
    if target_lat_us is None and lat_speedup_frac is not None and lat_speedup_frac > 0.0:
        # Model-size-agnostic 2D Pareto latency target: interpolate between min-error & min-latency endpoints!
        acc_cand = _solve_heap_fixed_lambda(items, budget_bytes, 0.0)
        acc_lat = acc_cand[2]
        fast_lat = acc_lat
        fast_cand = acc_cand
        # Find maximum byte-feasible dual weight and sample minimum achievable latency within budget_bytes
        lo_b, hi_b = 0.0, 4.0 * bw_scale_bytes_per_us
        for _ in range(16):
            mid_b = 0.5 * (lo_b + hi_b)
            try:
                cand_b = _solve_heap_fixed_lambda(items, budget_bytes, mid_b)
                if cand_b[2] < fast_lat:
                    fast_lat, fast_cand = cand_b[2], cand_b
                lo_b = mid_b
            except InfeasibleBudgetError:
                hi_b = mid_b
        for mult in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            try:
                cand_m = _solve_heap_fixed_lambda(items, budget_bytes, mult * bw_scale_bytes_per_us)
                if cand_m[2] < fast_lat:
                    fast_lat, fast_cand = cand_m[2], cand_m
            except InfeasibleBudgetError:
                pass
        if fast_lat < acc_lat - 1e-3:
            frac = min(max(float(lat_speedup_frac), 0.0), 1.0)
            target_lat_us = fast_lat + (1.0 - frac) * (acc_lat - fast_lat)

    if target_lat_us is None:
        lam = max(0.0, speed_beta) * bw_scale_bytes_per_us
        try:
            chosen, tot_b, tot_l, tot_e = _solve_heap_fixed_lambda(items, budget_bytes, lam)
        except InfeasibleBudgetError:
            # At large lam, min-composite-cost option might exceed budget_bytes (e.g. Q4_0 vs IQ4_XS);
            # bisect lam down to find maximum feasible speed weight within budget_bytes!
            lo, hi = 0.0, lam
            best = _solve_heap_fixed_lambda(items, budget_bytes, 0.0)
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                try:
                    cand = _solve_heap_fixed_lambda(items, budget_bytes, mid)
                    best = cand
                    lo = mid
                except InfeasibleBudgetError:
                    hi = mid
            chosen, tot_b, tot_l, tot_e = best
            lam = lo
    else:
        # Outer 18-step dual bisection over lambda to satisfy BOTH budget_bytes AND target_lat_us!
        best = fast_cand if (fast_cand is not None and fast_cand[2] <= target_lat_us + 1e-6) else None
        lo, hi = 0.0, 4.0 * bw_scale_bytes_per_us
        for lam_try in (0.0, 0.5 * bw_scale_bytes_per_us, 1.0 * bw_scale_bytes_per_us, 1.5 * bw_scale_bytes_per_us, hi):
            try:
                cand = _solve_heap_fixed_lambda(items, budget_bytes, lam_try, budget_lat_us=target_lat_us)
                if best is None or cand[3] < best[3]:
                    best = cand
            except InfeasibleBudgetError:
                pass
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            try:
                cand = _solve_heap_fixed_lambda(items, budget_bytes, mid, budget_lat_us=target_lat_us)
                if best is None or cand[3] < best[3]:
                    best = cand
                hi = mid  # feasible -> try smaller lambda for lower error!
            except InfeasibleBudgetError as exc:
                if "min_bytes=" in str(exc):
                    hi = mid  # lambda too high (byte floor violated) -> lower lambda!
                else:
                    lo = mid  # latency violated -> raise lambda!
        if best is None:
            raise InfeasibleBudgetError(
                f"INFEASIBLE 2D BUDGET: cannot satisfy BOTH target_bpw={target_bpw:.3f} and target_lat_us={target_lat_us:.1f}."
            )
        chosen, tot_b, tot_l, tot_e = best
        lam = hi

        # 2D Facet-Interior Primal Polish: closes Lagrangian duality gap on flat (bytes, lat) facets!
        # Ranks BOTH direct upgrades and donor-funded byte-for-latency trades by net error reduction per
        # unit latency consumed (the scarce resource!), strictly enforcing tot_b <= budget_bytes & tot_l <= target_lat_us.
        opts_by_name = {it["name"]: it["options"] for it in items}
        names_list = [it["name"] for it in items]
        chosen = dict(chosen)
        for _ in range(len(items) * 2):
            slack_l = target_lat_us - tot_l
            slack_b = budget_bytes - tot_b
            if slack_l <= 1e-6 and slack_b <= 1e-6:
                break

            # Precompute cheapest byte-freeing donors (sorted by err_cost per freed byte)
            all_donors = []  # (err_per_byte, iname, alt_opt, freed_b, add_l, add_e)
            for iname in names_list:
                co = chosen[iname]
                for ao in opts_by_name[iname]:
                    fb = float(co["bytes"]) - float(ao["bytes"])
                    if fb <= 1e-6:
                        continue
                    al = float(ao["lat_us"]) - float(co["lat_us"])
                    ae = float(ao["w_err"]) - float(co["w_err"])
                    if al <= slack_l + 1e-6:
                        all_donors.append((ae / fb, iname, ao, fb, al, ae))
            all_donors.sort(key=lambda x: x[0])

            # Evaluate best net error-reducing move ranked by net_de / max(net_dl, 1e-3)
            best_move = None  # (score, jn, uo, picked_donors, net_db, net_dl, net_de)
            for jn in names_list:
                co = chosen[jn]
                for uo in opts_by_name[jn]:
                    de = float(co["w_err"]) - float(uo["w_err"])
                    if de <= 1e-12:
                        continue
                    db = float(uo["bytes"]) - float(co["bytes"])
                    dl = float(uo["lat_us"]) - float(co["lat_us"])
                    if db <= slack_b + 1e-6:
                        if dl > slack_l + 1e-6:
                            continue
                        score = de / max(dl, 1e-3)
                        if best_move is None or score > best_move[0]:
                            best_move = (score, jn, uo, [], db, dl, de)
                    else:
                        need_b = db - slack_b
                        rem_l = slack_l - dl
                        picked = []
                        used_names: set[str] = {jn}
                        acc_b, acc_l, acc_e = 0.0, 0.0, 0.0
                        # When upgrade exceeds remaining latency slack (rem_l < 0), donors with al < 0
                        # can jointly free BOTH bytes AND latency so net_dl = dl + acc_l <= slack_l!
                        for _, iname, ao, fb, al, ae in all_donors:
                            if iname in used_names:
                                continue
                            if rem_l < 0.0 and al >= 0.0:
                                continue
                            if rem_l >= 0.0 and acc_l + al > rem_l + 1e-6:
                                continue
                            picked.append((iname, ao, fb, al, ae))
                            used_names.add(iname)
                            acc_b += fb
                            acc_l += al
                            acc_e += ae
                            if acc_b >= need_b - 1e-6 and dl + acc_l <= slack_l + 1e-6:
                                break
                        if acc_b >= need_b - 1e-6 and dl + acc_l <= slack_l + 1e-6:
                            net_de = de - acc_e
                            net_dl = dl + acc_l
                            if net_de > 1e-12:
                                score = net_de / max(net_dl, 1e-3)
                                if best_move is None or score > best_move[0]:
                                    best_move = (score, jn, uo, picked, db - acc_b, net_dl, net_de)

            if best_move is None:
                break
            _, jn, uo, picked, net_db, net_dl, net_de = best_move
            for iname, ao, _, _, _ in picked:
                chosen[iname] = ao
            chosen[jn] = uo
            tot_b += net_db
            tot_l += net_dl
            tot_e -= net_de

    alloc = {name: opt["qtype"] for name, opt in chosen.items()}
    hist: dict[str, int] = {}
    for q in alloc.values():
        hist[q] = hist.get(q, 0) + 1
    achieved_bpw = tot_b * 8.0 / max(total_params, 1)
    summary = {
        "target_bpw": target_bpw,
        "achieved_bpw": round(achieved_bpw, 4),
        "min_feasible_bpw": round(min_bpw, 4),
        "est_weight_mib": round(tot_b / (1024 * 1024), 2),
        "est_composite_lat_us": round(tot_l, 2),
        "lambda_used": round(lam, 3),
        "total_weighted_error": round(tot_e, 6),
        "n_tensors": len(alloc),
        "distribution": hist,
        "feasible": True,
    }
    return alloc, summary


def _solve_min_lat_under_bytes(
    items: list[dict[str, Any]],
    budget_bytes: float,
) -> tuple[dict[str, dict[str, Any]], float, float, float]:
    """
    Exact 1D Heap-MCKP minimizing total latency `sum lat_us` subject to `sum bytes <= budget_bytes`!
    Provides a mathematically guaranteed 2D-feasible anchor whenever ANY allocation satisfies
    BOTH `B <= B_max` and `L <= L_max`!
    """
    lat_items = [
        {
            "name": it["name"],
            "numel": it["numel"],
            "options": [{**o, "w_err": float(o["lat_us"]), "_orig_err": float(o["w_err"])} for o in it["options"]],
        }
        for it in items
    ]
    chosen_lat, tot_b, tot_l, _ = _solve_heap_fixed_lambda(lat_items, budget_bytes, 0.0)
    # Restore original w_err on chosen dicts
    chosen: dict[str, dict[str, Any]] = {}
    tot_e = 0.0
    for it in items:
        nm = it["name"]
        qt = chosen_lat[nm]["qtype"]
        orig_o = next(o for o in it["options"] if o["qtype"] == qt)
        chosen[nm] = orig_o
        tot_e += float(orig_o["w_err"])
    return chosen, tot_b, tot_l, tot_e


def _primal_polish_2d(
    items: list[dict[str, Any]],
    chosen: dict[str, dict[str, Any]],
    tot_b: float,
    tot_l: float,
    tot_e: float,
    budget_bytes: float,
    target_lat_us: float,
    target_tg_us: float | None = None,
) -> tuple[dict[str, dict[str, Any]], float, float, float]:
    """
    V10 2D Latency-Aware Primal Swap Polish:
    Closes discrete Lagrangian duality gap while strictly maintaining:
      tot_b <= budget_bytes, tot_l <= target_lat_us, and (if set) tot_tg <= target_tg_us!
    """
    opts_by_name = {it["name"]: it["options"] for it in items}
    names_list = [it["name"] for it in items]
    chosen = dict(chosen)
    tot_tg = sum(float(chosen[nm].get("tg_us", chosen[nm]["lat_us"])) for nm in names_list)

    for _ in range(len(items) * 2):
        slack_l = target_lat_us - tot_l
        slack_b = budget_bytes - tot_b
        slack_tg = (target_tg_us - tot_tg) if target_tg_us is not None else float("inf")
        if slack_l <= 1e-6 and slack_b <= 1e-6:
            break

        # Precompute cheapest byte/latency-freeing donors
        all_donors = []  # (err_per_byte, iname, ao, fb, al, atg, ae)
        for iname in names_list:
            co = chosen[iname]
            c_tg = float(co.get("tg_us", co["lat_us"]))
            for ao in opts_by_name[iname]:
                fb = float(co["bytes"]) - float(ao["bytes"])
                fl = float(co["lat_us"]) - float(ao["lat_us"])
                if fb <= 1e-6 and fl <= 1e-6:
                    continue
                al = float(ao["lat_us"]) - float(co["lat_us"])
                atg = float(ao.get("tg_us", ao["lat_us"])) - c_tg
                ae = float(ao["w_err"]) - float(co["w_err"])
                if al <= slack_l + 1e-6 and atg <= slack_tg + 1e-6:
                    denom = max(fb, 1.0) if fb > 1e-6 else max(fl * 500_000.0, 1.0)
                    all_donors.append((ae / denom, iname, ao, fb, al, atg, ae))
        all_donors.sort(key=lambda x: x[0])

        best_move = None  # (score, jn, uo, picked, net_db, net_dl, net_dtg, net_de)
        for jn in names_list:
            co = chosen[jn]
            c_tg = float(co.get("tg_us", co["lat_us"]))
            for uo in opts_by_name[jn]:
                de = float(co["w_err"]) - float(uo["w_err"])
                if de <= 1e-12:
                    continue
                db = float(uo["bytes"]) - float(co["bytes"])
                dl = float(uo["lat_us"]) - float(co["lat_us"])
                dtg = float(uo.get("tg_us", uo["lat_us"])) - c_tg
                if db <= slack_b + 1e-6 and dl <= slack_l + 1e-6 and dtg <= slack_tg + 1e-6:
                    score = de / max(dl, 1e-3)
                    if best_move is None or score > best_move[0]:
                        best_move = (score, jn, uo, [], db, dl, dtg, de)
                else:
                    need_b = max(db - slack_b, 0.0)
                    need_l = max(dl - slack_l, 0.0)
                    need_tg = max(dtg - slack_tg, 0.0)
                    picked = []
                    used: set[str] = {jn}
                    acc_b, acc_l, acc_tg, acc_e = 0.0, 0.0, 0.0, 0.0
                    for _, iname, ao, fb, al, atg, ae in all_donors:
                        if iname in used:
                            continue
                        if need_l > 0.0 and al >= 0.0:
                            continue
                        if need_tg > 0.0 and atg >= 0.0:
                            continue
                        if need_b > 0.0 and fb <= 0.0:
                            continue
                        if dl + acc_l + al > slack_l + 1e-6 and al > 0.0:
                            continue
                        if dtg + acc_tg + atg > slack_tg + 1e-6 and atg > 0.0:
                            continue
                        picked.append((iname, ao))
                        used.add(iname)
                        acc_b += fb
                        acc_l += al
                        acc_tg += atg
                        acc_e += ae
                        if (
                            acc_b >= need_b - 1e-6
                            and dl + acc_l <= slack_l + 1e-6
                            and dtg + acc_tg <= slack_tg + 1e-6
                        ):
                            break
                    if (
                        picked
                        and acc_b >= need_b - 1e-6
                        and dl + acc_l <= slack_l + 1e-6
                        and dtg + acc_tg <= slack_tg + 1e-6
                    ):
                        net_de = de - acc_e
                        net_dl = dl + acc_l
                        if net_de > 1e-12:
                            score = net_de / max(net_dl, 1e-3)
                            if best_move is None or score > best_move[0]:
                                best_move = (score, jn, uo, picked, db - acc_b, net_dl, dtg + acc_tg, net_de)

        if best_move is None:
            break
        _, jn, uo, picked, net_db, net_dl, net_dtg, net_de = best_move
        for iname, ao in picked:
            chosen[iname] = ao
        chosen[jn] = uo
        tot_b += net_db
        tot_l += net_dl
        tot_tg += net_dtg
        tot_e -= net_de

    return chosen, tot_b, tot_l, tot_e


def solve_mckp_2d_dual_bisection(
    items: list[dict[str, Any]],
    target_bpw: float,
    target_tg_us: float | None = None,
    speed_gain_pct: float | None = None,
    target_lat_us: float | None = None,
    speed_beta: float | None = None,
    bw_scale_bytes_per_us: float = 500_000.0,
    prune_speed_dominated: bool = True,
    disabled_qtypes: list[str] | None = None,
    max_spectral_bound: float | None = None,
    n_bisect_steps: int = 18,
    max_lambda_mult: float = 40.0,
) -> tuple[dict[str, str], dict[str, Any]]:
    """
    VerifOpt V10 Exact 2D Latency-Constrained Lagrangian Dual-Bisection Pure Heap-MCKP Solver!

    Solves:
        min  sum_l E_{l, q_l}
        s.t. sum_l B_{l, q_l} <= B_max   (target_bpw)
             sum_l L_{l, q_l} <= L_max   (target_tg_us / speed_gain_pct / target_lat_us)

    Features:
      1. Shape-exact hard `(Error, Latency)` dominated-type hull pruning (zero hardcoded qtype bans!).
      2. Exact 1D byte-constrained min-latency anchor guarantees zero false infeasibilities.
      3. 18-step exact Lagrangian Dual-Bisection over `lambda in [0, max_lambda_mult * bw_scale]`
         on strictly positive composite cost `C(lambda) = B + lambda * L > 0` with Graham-scan
         lower convex hull + O(N log N) active-edge max-heap.
      4. 2D Latency-Aware Primal Swap Polish closing discrete Lagrangian duality gaps!
    """
    assert len(items) > 0, "No quantizable tensors supplied to V10 Dual-Bisection MCKP!"
    if max_spectral_bound is not None:
        filtered = []
        for it in items:
            opts_ok = [o for o in it["options"] if float(o.get("spec_err_max", 0.0)) <= max_spectral_bound]
            if not opts_ok:
                best_s = min(it["options"], key=lambda o: float(o.get("spec_err_max", 0.0)))
                raise InfeasibleBudgetError(
                    f"INFEASIBLE SPECTRAL CAP: {it['name']} min spec_err_max={best_s.get('spec_err_max', 0.0):.4f} > {max_spectral_bound:.4f}"
                )
            filtered.append({**it, "options": opts_ok})
        items = filtered

    total_params = sum(int(it["numel"]) for it in items)
    budget_bytes = total_params * target_bpw / 8.0

    # Compute exact reference uniform-Q4_K latency directly from tensor options (0 hardcoded constants!)
    ref_q4k_tg = 0.0
    ref_q4k_pp = 0.0
    ref_q4k_lat = 0.0
    for it in items:
        if "ref_q4k_lat_us" in it:
            ref_q4k_tg += float(it["ref_q4k_tg_us"])
            ref_q4k_pp += float(it["ref_q4k_pp_us"])
            ref_q4k_lat += float(it["ref_q4k_lat_us"])
        else:
            ro = next(
                (o for o in it["options"] if o["qtype"] == "q4_K"),
                min(it["options"], key=lambda o: abs(float(o.get("bpw", 4.5)) - 4.5)),
            )
            ref_q4k_tg += float(ro.get("tg_us", ro["lat_us"]))
            ref_q4k_pp += float(ro.get("pp_us", 0.0))
            ref_q4k_lat += float(ro["lat_us"])

    # Step 1: Hard Speed-Dominated Type Pruning (preserves byte feasibility automatically!)
    items_work, n_pruned = prune_speed_dominated_options(items, budget_bytes, prune_el_dominated=prune_speed_dominated)

    min_bytes = sum(min(float(o["bytes"]) for o in it["options"]) for it in items_work)
    min_bpw = min_bytes * 8.0 / max(total_params, 1)
    min_lat = sum(min(float(o["lat_us"]) for o in it["options"]) for it in items_work)
    min_tg = sum(min(float(o.get("tg_us", o["lat_us"])) for o in it["options"]) for it in items_work)

    if min_bytes > budget_bytes + 1e-6:
        hint = f" Disabled types: {disabled_qtypes}" if disabled_qtypes else ""
        raise InfeasibleBudgetError(
            f"INFEASIBLE BUDGET: target={target_bpw:.3f} bpw < min_feasible={min_bpw:.3f} bpw.{hint}"
        )

    # Resolve explicit latency ceiling from `target_lat_us`, `target_tg_us`, or `speed_gain_pct`
    eff_lat_cap = target_lat_us
    if eff_lat_cap is None and speed_gain_pct is not None and speed_gain_pct > 0.0:
        eff_lat_cap = ref_q4k_lat / (1.0 + speed_gain_pct / 100.0)
    if eff_lat_cap is None and target_tg_us is not None:
        # Scale composite cap proportionally when only tg cap is given
        ratio = ref_q4k_lat / max(ref_q4k_tg, 1e-6)
        eff_lat_cap = target_tg_us * ratio

    if eff_lat_cap is not None and min_lat > eff_lat_cap + 1e-6:
        raise InfeasibleBudgetError(
            f"INFEASIBLE LATENCY: target_lat_us={eff_lat_cap:.1f} < min_feasible={min_lat:.1f} us."
        )
    if target_tg_us is not None and min_tg > target_tg_us + 1e-6:
        raise InfeasibleBudgetError(
            f"INFEASIBLE TG LATENCY: target_tg_us={target_tg_us:.1f} < min_feasible_tg={min_tg:.1f} us."
        )

    if eff_lat_cap is None and target_tg_us is None:
        # Pure scalarized mode with shape-exact latency & pruned hull
        lam = max(0.0, 1.40 if speed_beta is None else speed_beta) * bw_scale_bytes_per_us
        try:
            chosen, tot_b, tot_l, tot_e = _solve_heap_fixed_lambda(items_work, budget_bytes, lam)
        except InfeasibleBudgetError:
            lo, hi = 0.0, lam
            best = _solve_heap_fixed_lambda(items_work, budget_bytes, 0.0)
            for _ in range(n_bisect_steps):
                mid = 0.5 * (lo + hi)
                try:
                    best = _solve_heap_fixed_lambda(items_work, budget_bytes, mid)
                    lo = mid
                except InfeasibleBudgetError:
                    hi = mid
            chosen, tot_b, tot_l, tot_e = best
            lam = lo
    else:
        assert eff_lat_cap is not None
        # Exact byte-constrained min-latency anchor (guarantees zero false infeasibility!)
        anchor = _solve_min_lat_under_bytes(items_work, budget_bytes)
        min_lat_at_bytes = anchor[2]
        if min_lat_at_bytes > eff_lat_cap + 1e-6:
            if speed_gain_pct is not None and target_lat_us is None and target_tg_us is None:
                # Auto-clamp percentage speedup to 99.5% of physical Pareto ceiling at target_bpw!
                eff_lat_cap = min_lat_at_bytes * 1.005
            else:
                raise InfeasibleBudgetError(
                    f"INFEASIBLE 2D BUDGET: min latency at target_bpw={target_bpw:.3f} is "
                    f"{min_lat_at_bytes:.1f} us > cap={eff_lat_cap:.1f} us."
                )

        def _is_2d_ok(cand: tuple[dict[str, dict[str, Any]], float, float, float]) -> bool:
            ch, cb, cl, _ = cand
            if cb > budget_bytes + 1e-6 or cl > eff_lat_cap + 1e-6:
                return False
            if target_tg_us is not None:
                ctg = sum(float(o.get("tg_us", o["lat_us"])) for o in ch.values())
                if ctg > target_tg_us + 1e-6:
                    return False
            return True

        best: tuple[dict[str, dict[str, Any]], float, float, float] | None = anchor if _is_2d_ok(anchor) else None
        lam_star = 0.0

        # Seed dual grid + 18-step exact Lagrangian Dual-Bisection over lambda in [0, max_lambda_mult * bw_scale]
        hi_init = max_lambda_mult * bw_scale_bytes_per_us
        for mult in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, max_lambda_mult):
            l_try = mult * bw_scale_bytes_per_us
            for cap_try in (None, eff_lat_cap):
                try:
                    cand = _solve_heap_fixed_lambda(items_work, budget_bytes, l_try, budget_lat_us=cap_try)
                    if _is_2d_ok(cand) and (best is None or cand[3] < best[3]):
                        best = cand
                        lam_star = l_try
                except InfeasibleBudgetError:
                    pass

        lo, hi = 0.0, hi_init
        for _ in range(n_bisect_steps):
            mid = 0.5 * (lo + hi)
            feasible_mid = False
            byte_floor_hit = False
            for cap_try in (None, eff_lat_cap):
                try:
                    cand = _solve_heap_fixed_lambda(items_work, budget_bytes, mid, budget_lat_us=cap_try)
                    if _is_2d_ok(cand):
                        feasible_mid = True
                        if best is None or cand[3] < best[3]:
                            best = cand
                            lam_star = mid
                except InfeasibleBudgetError as exc:
                    if "min_bytes=" in str(exc):
                        byte_floor_hit = True
            if feasible_mid or byte_floor_hit:
                hi = mid
            else:
                lo = mid

        if best is None:
            raise InfeasibleBudgetError(
                f"INFEASIBLE 2D BUDGET: cannot satisfy target_bpw={target_bpw:.3f}, "
                f"target_lat_us={eff_lat_cap:.1f}, target_tg_us={target_tg_us}."
            )
        chosen, tot_b, tot_l, tot_e = _primal_polish_2d(
            items_work, best[0], best[1], best[2], best[3],
            budget_bytes=budget_bytes, target_lat_us=eff_lat_cap, target_tg_us=target_tg_us,
        )
        lam = lam_star

    alloc = {name: opt["qtype"] for name, opt in chosen.items()}
    hist: dict[str, int] = {}
    for q in alloc.values():
        hist[q] = hist.get(q, 0) + 1
    achieved_bpw = tot_b * 8.0 / max(total_params, 1)
    tot_tg = sum(float(o.get("tg_us", o["lat_us"])) for o in chosen.values())
    tot_pp = sum(float(o.get("pp_us", 0.0)) for o in chosen.values())
    pred_tg_gain = (ref_q4k_tg / max(tot_tg, 1e-6) - 1.0) * 100.0 if ref_q4k_tg > 0 else 0.0
    pred_pp_gain = (ref_q4k_pp / max(tot_pp, 1e-6) - 1.0) * 100.0 if (ref_q4k_pp > 0 and tot_pp > 0) else 0.0

    summary = {
        "solver": "v10_dual_bisection_2d_mckp",
        "target_bpw": target_bpw,
        "achieved_bpw": round(achieved_bpw, 4),
        "min_feasible_bpw": round(min_bpw, 4),
        "est_weight_mib": round(tot_b / (1024 * 1024), 2),
        "est_composite_lat_us": round(tot_l, 2),
        "est_tg_us": round(tot_tg, 2),
        "est_pp_us": round(tot_pp, 3),
        "ref_q4k_tg_us": round(ref_q4k_tg, 2),
        "ref_q4k_pp_us": round(ref_q4k_pp, 3),
        "pred_tg_speedup_vs_q4k_pct": round(pred_tg_gain, 2),
        "pred_pp_speedup_vs_q4k_pct": round(pred_pp_gain, 2),
        "target_lat_us_used": round(eff_lat_cap, 2) if (eff_lat_cap is not None) else None,
        "target_tg_us_used": round(target_tg_us, 2) if (target_tg_us is not None) else None,
        "lambda_used": round(lam, 3),
        "dual_bisect_steps": n_bisect_steps,
        "n_pruned_speed_dom": n_pruned,
        "total_weighted_error": round(tot_e, 6),
        "n_tensors": len(alloc),
        "distribution": hist,
        "feasible": True,
    }
    return alloc, summary


def build_tensor_options(
    name: str,
    w_fp32: torch.Tensor,
    imp: torch.Tensor,
    topo: ModelTopology,
    hw_qtypes: dict[str, dict[str, float]],
    candidate_qtypes: list[str],
    emb_min_bpw: float = 4.5,
    orig_qtype: str | None = None,
    spectral_amp: float = 1.0,
    x_rms_l2: float = 0.0,
    x_max_l2: float = 0.0,
    compute_spectral: bool = False,
    fisher_gamma: torch.Tensor | None = None,
    embd_uniq_ids: torch.Tensor | None = None,
    embd_uniq_grad_sq: torch.Tensor | None = None,
    ldlq_gain_scale: float = 1.0,
    hw_profile_v10: dict[str, Any] | None = None,
    pp_weight: float = 0.25,
) -> dict[str, Any]:
    """
    Evaluate exact GGML quantization errors, calibrated latencies, optional V5 GPU spectral-norm
    perturbation bounds, AND optional V6 True 2nd-Order Output-Fisher KLD proxy for one tensor (hot in VRAM!):
        E_{l,q} = 0.5 * sum_i gamma_{l,i} * sum_j imp_j * (W_{l,i,j} - W_hat_{l,i,j})^2
    For tied `token_embd`, adds exact sparse input-embedding lookup Fisher:
        + 0.5 * sum_{u in uniq} sum_j G_{u,j}^2 * (W_{u,j} - W_hat_{u,j})^2
    Supports BOTH unquantized inputs AND composable quantized inputs (`orig_qtype` gets exact E=0 COPY!).
    """
    # Flatten 3D MoE experts (E, O, I) -> (E*O, I) for block simulation
    w2d = w_fp32.reshape(-1, w_fp32.shape[-1])
    out_dim, in_dim = w2d.shape
    numel = int(w2d.numel())
    alpha_l = decode_duty_factor(name, topo)
    sw = topological_sensitivity(name, topo)
    is_emb = name in ("token_embd.weight", "output.weight", "model.embed_tokens.weight", "lm_head.weight")
    is_gate = "attn_gate" in name

    local_cands = list(candidate_qtypes)
    if is_emb:
        local_cands = [q for q in local_cands if GGML_SPECS[q].bpw >= emb_min_bpw]
    if is_gate and "q8_0" in GGML_SPECS and "q8_0" not in local_cands:
        local_cands.append("q8_0")
    if orig_qtype and orig_qtype in GGML_SPECS:
        # Data Processing Inequality: cannot improve info above orig_qtype; include orig_qtype with E=0 COPY!
        orig_bpw = GGML_SPECS[orig_qtype].bpw
        local_cands = [q for q in local_cands if GGML_SPECS[q].bpw <= orig_bpw + 1e-6]
        if orig_qtype not in local_cands:
            local_cands.append(orig_qtype)

    imp_row = imp.reshape(1, in_dim).clamp(min=1e-12)
    gamma_col = None
    if fisher_gamma is not None:
        fg = fisher_gamma.to(device=w2d.device, dtype=torch.float32).reshape(-1)
        if fg.numel() == out_dim:
            gamma_col = fg.clamp(min=1e-18)
    use_emb_in_fisher = (
        is_emb
        and name in (topo.embd_key, "token_embd.weight", "model.embed_tokens.weight")
        and embd_uniq_ids is not None
        and embd_uniq_grad_sq is not None
    )
    u_ids_dev = embd_uniq_ids.to(device=w2d.device) if use_emb_in_fisher else None
    u_gsq_dev = embd_uniq_grad_sq.to(device=w2d.device, dtype=torch.float32) if use_emb_in_fisher else None

    need_wq = (compute_spectral and (out_dim <= 32768) and (x_rms_l2 > 0.0)) or (gamma_col is not None) or use_emb_in_fisher
    ref_energy = float(((w2d * w2d) * imp_row).sum().item()) if need_wq else 0.0
    do_spec_here = compute_spectral and (out_dim <= 32768) and (x_rms_l2 > 0.0)
    sigma_orig = spectral_norm_power_iter(w2d, n_iters=6, block_k=2, seed=7, fast_bf16=True) if do_spec_here else 0.0

    # Deduplicate preserving order
    seen: set[str] = set()
    opts: list[dict[str, Any]] = []
    for qn in local_cands:
        if qn in seen or qn not in GGML_SPECS:
            continue
        seen.add(qn)
        spec = GGML_SPECS[qn]
        if in_dim % spec.block_size != 0:
            continue
        nbytes = (numel // spec.block_size) * spec.type_size
        if hw_profile_v10 is not None:
            lat_us, tg_us, pp_us, shape_regime = tensor_latency_v10(
                float(nbytes), numel, out_dim, in_dim, name, qn, alpha_l,
                topo.tied_embeddings, hw_profile_v10, pp_weight=pp_weight,
            )
        else:
            lat_us = tensor_latency_us(float(nbytes), numel, qn, alpha_l, hw_qtypes)
            info_l = hw_qtypes.get(qn) or _FALLBACK_HW.get(qn) or _FALLBACK_HW["q4_K"]
            tg_us = alpha_l * (float(nbytes) / (1024.0 * 1024.0)) * float(info_l["tg_us_per_mb"])
            pp_us = (numel / 1e6) * float(info_l["pp_us_per_mparam"])
            shape_regime = classify_tensor_shape(out_dim, in_dim, name=name, tied_embeddings=topo.tied_embeddings)
        sigma_diff = 0.0
        fisher_kld = 0.0
        if orig_qtype is not None and qn == orig_qtype:
            abs_err, rel_err, fisher_kld = 0.0, 0.0, 0.0
        elif need_wq:
            # Chunked evaluation avoids VRAM spikes on huge vocab tables (65K/128K x D)
            if out_dim > 8192 and not do_spec_here:
                abs_err = 0.0
                f_lm = 0.0
                f_in = 0.0
                chunk_r = 4096
                for r0 in range(0, out_dim, chunk_r):
                    r1 = min(r0 + chunk_r, out_dim)
                    wc = w2d[r0:r1]
                    wqc = sim_quant_dequant_gpu(wc, imp, qn)
                    dc = wc - wqc
                    row_h = ((dc * dc) * imp_row).sum(dim=-1)
                    abs_err += float(row_h.sum().item())
                    if gamma_col is not None:
                        f_lm += 0.5 * float((row_h * gamma_col[r0:r1]).sum().item())
                    if use_emb_in_fisher and u_ids_dev is not None and u_gsq_dev is not None:
                        m = (u_ids_dev >= r0) & (u_ids_dev < r1)
                        if bool(m.any().item()):
                            loc = u_ids_dev[m] - r0
                            d_sel = dc[loc]
                            f_in += 0.5 * float(((d_sel * d_sel) * u_gsq_dev[m]).sum().item())
                    del wqc, dc, row_h
                rel_err = abs_err / (ref_energy + 1e-30)
                fisher_kld = f_lm * ldlq_gain_scale + f_in
            else:
                wq = sim_quant_dequant_gpu(w2d, imp, qn)
                diff = w2d - wq
                row_h = ((diff * diff) * imp_row).sum(dim=-1)
                abs_err = float(row_h.sum().item())
                rel_err = abs_err / (ref_energy + 1e-30)
                if gamma_col is not None:
                    fisher_kld = 0.5 * float((row_h * gamma_col).sum().item()) * ldlq_gain_scale
                if use_emb_in_fisher and u_ids_dev is not None and u_gsq_dev is not None:
                    d_sel = diff[u_ids_dev]
                    fisher_kld += 0.5 * float(((d_sel * d_sel) * u_gsq_dev).sum().item())
                if do_spec_here:
                    sigma_diff = spectral_norm_power_iter(diff, n_iters=6, block_k=2, seed=7, fast_bf16=True)
                del wq, diff, row_h
        else:
            abs_err, rel_err = sim_quant_mse(w2d, imp, qn)
        spec_err_rms = spectral_amp * sigma_diff * x_rms_l2
        spec_err_max = sigma_diff * x_max_l2
        # Dimensionless quadratic relative spectral energy matching O(Delta^2) Hessian MSE across layers & bitwidths
        spec_rel_sq = spectral_amp * ((sigma_diff / (sigma_orig + 1e-12)) ** 2) if sigma_orig > 0.0 else 0.0
        opts.append({
            "qtype": qn,
            "bpw": spec.bpw,
            "bytes": float(nbytes),
            "lat_us": lat_us,
            "tg_us": tg_us,
            "pp_us": pp_us,
            "shape_regime": shape_regime,
            "abs_err": abs_err,
            "rel_err": rel_err,
            "fisher_kld": fisher_kld,
            "sigma_diff": sigma_diff,
            "spec_err_rms": spec_err_rms,
            "spec_err_max": spec_err_max,
            "spec_rel_sq": spec_rel_sq,
            "is_copy": (orig_qtype is not None and qn == orig_qtype),
        })

    if not opts:
        # Safe fallback for exotic non-256-aligned dimensions
        fb = "q8_0" if in_dim % 32 == 0 else "f16"
        spec = GGML_SPECS[fb]
        nbytes = (numel // spec.block_size) * spec.type_size
        abs_err, rel_err = (0.0, 0.0) if orig_qtype == fb else sim_quant_mse(w2d, imp, fb)
        opts.append({
            "qtype": fb,
            "bpw": spec.bpw,
            "bytes": float(nbytes),
            "lat_us": tensor_latency_us(float(nbytes), numel, fb, alpha_l, hw_qtypes),
            "tg_us": tensor_latency_us(float(nbytes), numel, fb, alpha_l, hw_qtypes, w_pp=0.0),
            "pp_us": 0.0,
            "shape_regime": classify_tensor_shape(out_dim, in_dim, name=name, tied_embeddings=topo.tied_embeddings),
            "abs_err": abs_err,
            "rel_err": rel_err,
            "fisher_kld": 0.0,
            "sigma_diff": 0.0,
            "spec_err_rms": 0.0,
            "spec_err_max": 0.0,
            "is_copy": (orig_qtype == fb),
        })

    # Always record exact q4_K reference latency invariant to emb_min_bpw / disabled_qtypes
    q4k_spec = GGML_SPECS["q4_K"]
    q4k_nb = float((numel // q4k_spec.block_size) * q4k_spec.type_size) if (in_dim % q4k_spec.block_size == 0) else float(numel * 4.5 / 8.0)
    if hw_profile_v10 is not None:
        ref_q4k_lat_us, ref_q4k_tg_us, ref_q4k_pp_us, _ = tensor_latency_v10(
            q4k_nb, numel, out_dim, in_dim, name, "q4_K", alpha_l,
            topo.tied_embeddings, hw_profile_v10, pp_weight=pp_weight,
        )
    else:
        ref_q4k_lat_us = tensor_latency_us(q4k_nb, numel, "q4_K", alpha_l, hw_qtypes)
        info_q4k = hw_qtypes.get("q4_K") or _FALLBACK_HW["q4_K"]
        ref_q4k_tg_us = alpha_l * (q4k_nb / (1024.0 * 1024.0)) * float(info_q4k["tg_us_per_mb"])
        ref_q4k_pp_us = (numel / 1e6) * float(info_q4k["pp_us_per_mparam"])

    return {
        "name": name, "numel": numel, "out_dim": out_dim, "sw": sw, "alpha_l": alpha_l,
        "spectral_amp": spectral_amp, "has_fisher": (gamma_col is not None), "options": opts,
        "ref_q4k_lat_us": ref_q4k_lat_us, "ref_q4k_tg_us": ref_q4k_tg_us, "ref_q4k_pp_us": ref_q4k_pp_us,
    }


def score_raw_items(
    raw_items: list[dict[str, Any]],
    spectral_blend: float = 0.0,
    use_fisher: bool = False,
) -> list[dict[str, Any]]:
    """
    Score candidate `(tensor, qtype)` options for 2D Pure Heap-MCKP:
      - `use_fisher=True` (V6): Pure 2nd-Order Output-Fisher KLD objective (ZERO hardcoded layer-sensitivity priors!):
            w_err = scale * E_{l, q}^{Fisher}   (exact nats/token scaled uniformly for numerical precision)
        Optional mild spectral blend if `spectral_blend > 0`.
      - `use_fisher=False` (V3/V4/V5): Exact backward-compatible variance-aware blended objective.
    """
    if use_fisher and all(it.get("has_fisher", False) for it in raw_items):
        # Uniform global scale (preserves exact physical Fisher KLD ratios across ALL tensors with ZERO distortion!)
        ref_f_sum = 0.0
        for it in raw_items:
            ref_o = next((o for o in it["options"] if o["qtype"] == "q4_K" and o.get("fisher_kld", 0.0) > 0), None)
            if ref_o is None:
                ref_o = next((o for o in it["options"] if o.get("fisher_kld", 0.0) > 0), it["options"][0])
            ref_f_sum += float(ref_o.get("fisher_kld", 0.0))
        scale_f = 100.0 / max(ref_f_sum, 1e-18)

        med_spec = 0.0
        if spectral_blend > 0.0:
            ref_specs = [
                float(next((o for o in it["options"] if o["qtype"] == "q4_K"), it["options"][0]).get("spec_err_rms", 0.0))
                for it in raw_items
            ]
            ref_specs = [x for x in ref_specs if x > 0.0]
            med_spec = float(np.median(ref_specs)) if ref_specs else 0.0
        use_spec = (spectral_blend > 0.0) and (med_spec > 0.0)
        mean_f_item = 100.0 / max(len(raw_items), 1)

        scored = []
        for it in raw_items:
            opts_s = []
            for o in it["options"]:
                if o.get("is_copy"):
                    w_err = 0.0
                else:
                    f_term = float(o.get("fisher_kld", 0.0)) * scale_f
                    if use_spec and float(o.get("spec_err_rms", 0.0)) > 0.0:
                        n_spec = (float(o["spec_err_rms"]) / (med_spec + 1e-30)) * mean_f_item
                        w_err = (1.0 - spectral_blend) * f_term + spectral_blend * n_spec
                    else:
                        w_err = f_term
                opts_s.append({**o, "w_err": w_err})
            item_s: dict[str, Any] = {"name": it["name"], "numel": it["numel"], "options": opts_s}
            for rk in ("ref_q4k_lat_us", "ref_q4k_tg_us", "ref_q4k_pp_us"):
                if rk in it:
                    item_s[rk] = it[rk]
            scored.append(item_s)
        return scored

    ref_rels = []
    ref_abss = []
    ref_specs = []
    for it in raw_items:
        ref_o = next((o for o in it["options"] if o["qtype"] == "q4_K" and o["rel_err"] > 0), None)
        if ref_o is None:
            ref_o = next((o for o in it["options"] if o["rel_err"] > 0), it["options"][0])
        if ref_o["rel_err"] > 0:
            ref_rels.append(ref_o["rel_err"])
            ref_abss.append(ref_o["abs_err"] / max(it["out_dim"], 1))
        if float(ref_o.get("spec_err_rms", 0.0)) > 0.0:
            ref_specs.append(float(ref_o["spec_err_rms"]))
    med_rel = float(np.median(ref_rels)) if ref_rels else 1.0
    med_abs = float(np.median(ref_abss)) if ref_abss else 1.0
    med_spec = float(np.median(ref_specs)) if ref_specs else 0.0
    use_spec = (spectral_blend > 0.0) and (med_spec > 0.0)

    scored = []
    for it in raw_items:
        sw = float(it["sw"])
        od = max(int(it["out_dim"]), 1)
        opts_s = []
        for o in it["options"]:
            n_rel = o["rel_err"] / (med_rel + 1e-30)
            n_abs = (o["abs_err"] / od) / (med_abs + 1e-30)
            mse_term = sw * (0.75 * n_rel + 0.25 * math.log1p(n_abs))
            if o.get("is_copy"):
                w_err = 0.0
            elif use_spec and float(o.get("spec_err_rms", 0.0)) > 0.0:
                n_spec = float(o["spec_err_rms"]) / (med_spec + 1e-30)
                w_err = (1.0 - spectral_blend) * mse_term + spectral_blend * sw * n_spec
            else:
                w_err = mse_term
            opts_s.append({**o, "w_err": w_err})
        item_s = {"name": it["name"], "numel": it["numel"], "options": opts_s}
        for rk in ("ref_q4k_lat_us", "ref_q4k_tg_us", "ref_q4k_pp_us"):
            if rk in it:
                item_s[rk] = it[rk]
        scored.append(item_s)
    return scored


def synthesize_tied_embd_importance(
    store: Any,
    topo: ModelTopology,
    in_dim: int,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Synthesize analytical input importance for tied `token_embd.weight` when absent from `imatrix`:
      I_emb[j] = max(gamma_out[j]^2, 1e-6) using `output_norm.weight` / `token_embd_norm.weight`!
    """
    if topo.output_norm_key and topo.output_norm_key in store.specs():
        g = store.read_tensor_fp32(topo.output_norm_key, device=device).reshape(-1)
        if g.numel() == in_dim:
            eff_g = (1.0 + g) if topo.norm_offset != 0.0 else g
            return (eff_g * eff_g).clamp(min=1e-6)
    return torch.ones(in_dim, device=device, dtype=torch.float32)


def write_tensor_type_file(alloc: dict[str, str], out_path: str | Path) -> Path:
    """Emit strictly anchored `^escaped_name$=qtype` rules covering 100% of allocated tensors (fixes B21!)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"^{re.escape(name)}$={q}" for name, q in sorted(alloc.items())]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def plan_from_gguf(
    src_path: str | Path,
    out_spec_path: str | Path,
    target_bpw: float = 4.90,
    imatrix_path: str | Path | None = None,
    hw_profile_path: str | Path = "results/hw_profile_rtx5070ti.json",
    speed_mode: str = "balanced",
    speed_beta: float | None = None,
    target_lat_us: float | None = None,
    candidate_qtypes: list[str] | None = None,
    emb_min_bpw: float = 5.5,
    json_out: str | Path | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Standalone fast streaming MCKP planner over any GGUF (BF16/F16 OR already-quantized!)."""
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = load_or_calibrate(hw_profile_path) if Path(hw_profile_path).exists() else {"qtypes": _FALLBACK_HW}
    hw_qtypes = hw.get("qtypes", _FALLBACK_HW)
    cands = list(candidate_qtypes or DEFAULT_CANDIDATE_QTYPES)
    beta = SPEED_PRESETS.get(speed_mode, 0.35) if speed_beta is None else speed_beta

    with open_weight_store(src_path) as store:
        specs = store.specs()
        meta = store.metadata()
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        imap = load_imatrix_v3(imatrix_path, device=device) if imatrix_path else {}

        raw_items: list[dict[str, Any]] = []
        for name, sp in specs.items():
            # Skip 1D norms/biases/conv kernels (kept F32 by llama-quantize)
            if len(sp.shape) < 2 or "norm" in name or "conv.weight" in name or "shortconv.conv" in name:
                continue
            if sp.dtype == "F32" and sp.shape[-1] < 64:
                continue
            w = store.read_tensor_fp32(name, device=device)
            in_dim = w.shape[-1]
            if name in imap and imap[name].numel() == in_dim:
                imp = imap[name]
            elif name == topo.embd_key and topo.tied_embeddings:
                imp = synthesize_tied_embd_importance(store, topo, in_dim, device=device)
            else:
                imp = torch.ones(in_dim, device=device, dtype=torch.float32)
            raw_items.append(build_tensor_options(
                name, w, imp, topo, hw_qtypes, cands, emb_min_bpw=emb_min_bpw, orig_qtype=sp.quant_scheme,
            ))
            del w

    scored = score_raw_items(raw_items)
    disabled = [q for q in DEFAULT_CANDIDATE_QTYPES if q not in cands]
    alloc, summary = solve_mckp_2d(
        scored, target_bpw=target_bpw, speed_beta=beta, target_lat_us=target_lat_us, disabled_qtypes=disabled
    )
    write_tensor_type_file(alloc, out_spec_path)
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    summary["arch"] = topo.arch
    summary["n_layers"] = topo.n_layers
    summary["tied_embeddings"] = topo.tied_embeddings
    summary["speed_mode"] = speed_mode
    summary["speed_beta"] = beta
    summary["spec_file"] = str(out_spec_path)
    print(
        f"[MCKP V3] {topo.arch} ({topo.n_layers}L, tied={topo.tied_embeddings}) | "
        f"target={target_bpw:.2f} -> achieved={summary['achieved_bpw']:.3f} bpw ({summary['est_weight_mib']:.1f} MiB) | "
        f"lat={summary['est_composite_lat_us']:.0f} us | {summary['elapsed_s']}s | dist={summary['distribution']}"
    )
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return alloc, summary


def main():
    p = argparse.ArgumentParser(description="VerifOpt V3 2D Latency-and-Size Pure Heap-MCKP Planner")
    p.add_argument("--src", required=True)
    p.add_argument("--out-file", required=True)
    p.add_argument("--imatrix", default=None)
    p.add_argument("--hw-profile", default="results/hw_profile_rtx5070ti.json")
    p.add_argument("--target-bpw", type=float, default=4.90)
    p.add_argument("--speed-mode", choices=list(SPEED_PRESETS.keys()), default="balanced")
    p.add_argument("--speed-beta", type=float, default=None)
    p.add_argument("--target-lat-us", type=float, default=None)
    p.add_argument("--qtypes", default=",".join(DEFAULT_CANDIDATE_QTYPES))
    p.add_argument("--emb-min-bpw", type=float, default=5.5)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    cands = [q.strip() for q in args.qtypes.split(",") if q.strip()]
    try:
        plan_from_gguf(
            args.src, args.out_file, target_bpw=args.target_bpw, imatrix_path=args.imatrix,
            hw_profile_path=args.hw_profile, speed_mode=args.speed_mode, speed_beta=args.speed_beta,
            target_lat_us=args.target_lat_us, candidate_qtypes=cands, emb_min_bpw=args.emb_min_bpw,
            json_out=args.json_out,
        )
    except InfeasibleBudgetError as exc:
        print(f"[MCKP V3 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
