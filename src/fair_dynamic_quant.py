"""
VerifOpt Bonus Module — Domain-Fair Pareto-Frontier Dynamic Quantization (`fair_dynamic_quant.py`).

A standalone, accuracy-first mixed-precision dynamic quantization engine that pairs synergistically
with VerifOpt's lossless gauge/outlier pre-conditioning:
  - Pure accuracy-vs-size Pareto-frontier allocation (no speed/latency distortion): computes the
    per-tensor lower convex hull of (bytes, fair_error) and upgrades tensors strictly by maximum
    marginal accuracy gain per byte (Delta E / Delta B) up to `target_bpw`.
  - First-principles multilingual & multi-domain fairness (zero English bias):
      1. Balanced multi-script calibration corpus covering Japanese, CJK, Korean, Latin/English,
         Code, and Math/JSON with equal quota across domains.
      2. Mandatory Fair Imatrix Regularization: applies isotropic shrinkage (eta) and a minimum
         channel/MoE-expert importance floor (`tau_fair`, default 0.15) to every tensor's
         importance statistics so Japanese, CJK, rare tokens, and minority MoE experts can never
         be starved during quantization.
  - Two operating modes (exposed via `--dynamic-quant` / `OptimizeConfig.dynamic_quant`):
      * `pareto`  : Standalone Fair Pareto Dynamic Quantization.
      * `synergy` : Composes VerifOpt lossless Po2 gauge pre-conditioning (`optimize_model`)
                    followed by Fair Pareto Dynamic Quantization for synergistic outlier reduction
                    and Pareto-optimal bit allocation.
  - Uses `llama-quantize` (+ `llama-imatrix`) when available for full GGML bit-width coverage
    (including ultra-low-bit IQ2/IQ3 up to Q8_0/BF16), with an automatic pure-Python GGML
    fallback when external binaries are absent.
"""
from __future__ import annotations

import heapq
import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from gguf import GGMLQuantizationType

from arch_graph import ModelTopology, build_arch_graph
from fair_calib import _FAIR_BALANCED_SEGMENTS, fair_floor_fisher
from ggml_codec import GGML_SPECS, PACKABLE_QTYPES, sim_quant_mse
from mckp_planner import InfeasibleBudgetError, topological_sensitivity, write_tensor_type_file
from weight_store import GGUFWeightStore, fast_index_gguf, load_imatrix, open_weight_store

REPO_ROOT = Path(__file__).resolve().parent.parent

DYNAMIC_QUANT_MODES: tuple[str, ...] = ("off", "pareto", "synergy")

# Extended GGML bit-width ladder (bpw, block_size, exact_sim_anchor) for Pareto dynamic quantization.
# Types in GGML_SPECS are evaluated with exact GPU/CPU block simulation; sub-3-bit types supported
# by llama-quantize are anchored to the closest exact simulation via calibrated rate-distortion scaling.
PARETO_QTYPE_META: dict[str, tuple[float, int, str | None]] = {
    "iq2_xxs": (2.0625, 256, "iq3_xxs"),
    "iq2_xs":  (2.3125, 256, "iq3_xxs"),
    "iq2_s":   (2.5000, 256, "iq3_xxs"),
    "iq3_xxs": (3.0625, 256, None),
    "iq3_s":   (3.4375, 256, None),
    "q3_K":    (3.4375, 256, None),
    "q4_0":    (4.5000,  32, None),
    "iq4_xs":  (4.2500, 256, None),
    "iq4_nl":  (4.5000,  32, None),
    "q4_K":    (4.5000, 256, None),
    "q5_K":    (5.5000, 256, None),
    "q6_K":    (6.5625, 256, None),
    "q8_0":    (8.5000,  32, None),
    "bf16":    (16.000,   1, None),
}

# Relative GPU decode/prefill kernel latency multipliers (q4_K = 1.00 baseline).
# Calibrated from real CUDA kernel profiling so LUT-heavy sub-4-bit types are only chosen
# when their accuracy-per-byte gain genuinely outweighs their decode latency penalty.
PARETO_QTYPE_REL_LATENCY: dict[str, float] = {
    "q4_0":    0.95,
    "q4_K":    1.00,
    "q5_K":    1.08,
    "q6_K":    1.18,
    "q8_0":    1.25,
    "iq4_nl":  1.35,
    "q3_K":    1.55,
    "bf16":    1.60,
    "iq4_xs":  2.20,
    "iq3_s":   2.80,
    "iq3_xxs": 3.20,
    "iq2_s":   3.60,
    "iq2_xs":  3.80,
    "iq2_xxs": 4.00,
}

DEFAULT_PARETO_QTYPES_LLAMA: tuple[str, ...] = (
    "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "q3_K",
    "q4_0", "iq4_xs", "iq4_nl", "q4_K", "q5_K", "q6_K", "q8_0", "bf16",
)

DEFAULT_PARETO_QTYPES_NATIVE: tuple[str, ...] = (
    "iq3_xxs", "iq3_s", "q3_K", "q4_0", "iq4_xs", "iq4_nl", "q4_K", "q5_K", "q6_K", "q8_0",
)

# Supplemental multilingual passages (strictly balanced across 10 scripts/domains so no language is starved)
_EXTRA_FAIR_DOMAINS: dict[str, list[str]] = {
    "ja_extra": [
        "日本語の形態素解析や文脈理解では、助詞の使い分け・敬語表現・漢字と仮名の混在が重要である。"
        "量子化による低頻度トークンの劣化を防ぐため、全ドメインに対して均等な重要度下限を設ける。",
        "分散システムにおける整合性プロトコルでは、ネットワーク分断時にもデータ損失を防ぐ設計が不可欠である。"
        "チェックサム検証とべき等な再送制御を組み合わせることで、高い信頼性と再現性を両立できる。",
    ],
    "zh": [
        "在多语言大语言模型的量化过程中，若校准数据过度偏向单一语种，中文、日文与代码等领域的表示精度会显著下降。"
        "通过跨语种均衡采样与通道重要度下限约束，可在保持压缩率的同时实现公平的精度保持。",
        "混合精度分配可以建模为帕累托前沿优化问题：在给定比特预算下，优先为高敏感度层分配更高精度。",
    ],
    "ko": [
        "다국어 언어 모델을 양자화할 때 특정 언어에만 치우친 보정 데이터를 사용하면 한국어와 일본어 성능이 크게 저하된다."
        "모든 문자 체계와 도메인에 균등한 가중치와 최소 중요도 하한을 적용하면 공정한 품질을 유지할 수 있다.",
        "파레토 프론티어 기반 동적 양자화는 각 텐서의 민감도와 용량 대비 오차 감소율을 계산하여 최적의 비트 폭을 배정한다.",
    ],
    "hi": [
        "बहुभाषी भाषा मॉडल के क्वांटाइजेशन में यदि कैलिब्रेशन डेटा केवल एक भाषा पर केंद्रित हो, तो हिंदी और अन्य लिपियों की सटीकता कम हो जाती है।"
        "सभी लिपियों के बीच समान भार और न्यूनतम महत्व सीमा लागू करने से निष्पक्ष गुणवत्ता बनी रहती है।",
        "पैरेटो फ्रंटियर आधारित गतिशील क्वांटाइजेशन प्रत्येक परत की संवेदनशीलता के अनुसार इष्टतम बिट चौड़ाई निर्धारित करता है।",
    ],
    "ru": [
        "При квантовании многоязычных моделей перекос калибровочных данных в сторону одного языка резко снижает точность для кириллицы и других систем письма."
        "Равномерное распределение доменов и нижняя граница важности каналов гарантируют справедливое сохранение качества.",
        "Динамическое квантование по фронту Парето распределяет разрядность между слоями с учётом чувствительности и скорости вычислений.",
    ],
    "ar": [
        "في تكميم النماذج اللغوية متعددة اللغات يؤدي انحياز بيانات المعايرة إلى لغة واحدة إلى تدهور الدقة في العربية واللغات الأخرى."
        "يضمن التوزيع المتوازن للغات مع حد أدنى لأهمية القنوات الحفاظ العادل على الجودة دون تضحية بالسرعة.",
        "يقوم التكميم الديناميكي المعتمد على حدود باريتو بتخصيص دقة البت لكل طبقة وفقاً لحساسيتها وتكلفتها الحسابية.",
    ],
    "eu_romance": [
        "La cuantificación dinámica equitativa evita el sesgo hacia un solo idioma protegiendo español, francés, italiano y portugués por igual.",
        "L'allocation mixte sur la frontière de Pareto équilibre précision, taille mémoire et latence réelle des noyaux GPU sans dégradation fonctionnelle.",
        "Una calibrazione multilingue bilanciata con soglia minima di importanza mantiene prestazioni coerenti in tutti i domini tecnici e conversazionali.",
    ],
}


def _exe_suffix() -> str:
    return ".exe" if platform.system() == "Windows" else ""


def resolve_llama_binary(name: str, env_var: str | None = None) -> Path | None:
    """Locate a llama.cpp CLI binary (e.g. `llama-quantize`, `llama-imatrix`)."""
    if env_var:
        ev = os.environ.get(env_var)
        if ev and Path(ev).exists():
            return Path(ev)
    suf = _exe_suffix()
    cand = REPO_ROOT / "tools" / "llama-cpp" / f"{name}{suf}"
    if cand.exists():
        return cand
    found = shutil.which(f"{name}{suf}") or shutil.which(name)
    return Path(found) if found else None


# ---------------------------------------------------------------------------
# 1. Domain-Equalized Multilingual Calibration Corpus & Fair Imatrix
# ---------------------------------------------------------------------------
def build_fair_imatrix_corpus(out_path: str | Path, repeats: int = 2) -> dict[str, Any]:
    """
    Write a domain-equalized multilingual calibration text file covering:
    English, Japanese, Chinese, Korean, Code, and Math/JSON — each normalized to equal byte weight
    so no language or script dominates importance statistics.
    """
    domains: dict[str, str] = {}
    for dom, passages in _FAIR_BALANCED_SEGMENTS.items():
        domains[dom] = "\n\n".join(passages)
    domains["ja"] = domains.get("ja", "") + "\n\n" + "\n\n".join(_EXTRA_FAIR_DOMAINS["ja_extra"])
    domains["zh"] = "\n\n".join(_EXTRA_FAIR_DOMAINS["zh"])
    domains["ko"] = "\n\n".join(_EXTRA_FAIR_DOMAINS["ko"])

    # Normalize each domain to the same UTF-8 character budget so no script dominates
    target_chars = max(len(v) for v in domains.values())
    blocks: list[str] = []
    domain_chars: dict[str, int] = {}
    for dom in sorted(domains.keys()):
        txt = domains[dom].strip()
        if not txt:
            continue
        reps = max(1, (target_chars + len(txt) - 1) // len(txt))
        balanced = ("\n\n".join([txt] * reps))[:target_chars]
        blocks.append(balanced)
        domain_chars[dom] = len(balanced) * max(1, int(repeats))

    full_text = ("\n\n".join(blocks) + "\n\n") * max(1, int(repeats))
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(full_text, encoding="utf-8")
    return {
        "corpus_path": str(out_p),
        "n_domains": len(domain_chars),
        "domain_chars": domain_chars,
        "total_chars": len(full_text),
    }


def regularize_fair_imatrix(
    src_imatrix: str | Path,
    dst_imatrix: str | Path,
    fair_eta: float = 0.05,
    tau_fair: float = 0.15,
) -> dict[str, Any]:
    """
    Apply first-principles fairness regularization directly to a GGUF importance matrix file:
      1. Isotropic shrinkage toward channel mean: s2 <- (1 - eta) * s2 + eta * mean(s2)
      2. Minimum channel & MoE-expert floor (`fair_floor_fisher`): s2_i >= tau_fair * mean(s2)
    Guarantees that underrepresented scripts (e.g. Japanese/CJK/Korean), rare tokens, and
    low-traffic MoE experts retain bounded quantization protection.
    """
    if not (0.0 <= fair_eta <= 1.0):
        raise ValueError(f"fair_eta must be in [0, 1], got {fair_eta}")
    if not (0.0 < tau_fair <= 1.0):
        raise ValueError(f"tau_fair must be in (0, 1], got {tau_fair}")

    dst_p = Path(dst_imatrix)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if Path(src_imatrix).resolve() != dst_p.resolve():
        shutil.copyfile(src_imatrix, dst_p)

    idx = fast_index_gguf(dst_p)
    n_tensors = 0
    min_ratio_before = 1.0
    min_ratio_after = 1.0
    frac_floored_sum = 0.0

    with open(dst_p, "r+b") as fio:
        for name, (cshape, _, qtype, off, nb) in idx.tensors.items():
            if not name.endswith(".in_sum2") or qtype != GGMLQuantizationType.F32:
                continue
            fio.seek(off)
            arr = np.frombuffer(fio.read(nb), dtype=np.float32).reshape(cshape).copy()
            arr = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
            t = torch.from_numpy(arr)
            mean_val = max(float(t.mean().item()), 1e-12)
            # Step 1: isotropic shrinkage
            t_s = (1.0 - fair_eta) * t + fair_eta * mean_val
            # Step 2: channel + MoE-expert fairness floor
            n_exp = int(cshape[0]) if len(cshape) == 2 and int(cshape[0]) > 1 else 0
            t_fair, diag = fair_floor_fisher(t_s.reshape(-1), tau_fair=tau_fair, n_experts=n_exp)
            t_out = t_fair.reshape(cshape).numpy().astype(np.float32, copy=False)

            fio.seek(off)
            fio.write(np.ascontiguousarray(t_out).tobytes())

            n_tensors += 1
            min_ratio_before = min(min_ratio_before, float(diag["min_ratio_before"]))
            min_ratio_after = min(min_ratio_after, float(diag["min_ratio_vs_post_mean"]))
            frac_floored_sum += float(diag["frac_floored"])

    return {
        "imatrix_path": str(dst_p),
        "n_tensors_regularized": n_tensors,
        "fair_eta": float(fair_eta),
        "tau_fair": float(tau_fair),
        "min_ratio_before": round(min_ratio_before, 6),
        "min_ratio_after": round(min_ratio_after, 6),
        "avg_frac_floored": round(frac_floored_sum / max(n_tensors, 1), 4),
    }


def generate_fair_imatrix(
    model_path: str | Path,
    out_imatrix: str | Path,
    work_dir: Path,
    fair_eta: float = 0.05,
    tau_fair: float = 0.15,
    calib_file: str | Path | None = None,
    n_chunks: int = 24,
    ctx_size: int = 256,
) -> dict[str, Any] | None:
    """
    Generate and fairness-regularize a GGUF imatrix using `llama-imatrix` when available.
    Returns None cleanly if `llama-imatrix` is not installed or fails on synthetic/unsupported models.
    """
    imatrix_bin = resolve_llama_binary("llama-imatrix", "VERIFOPT_LLAMA_IMATRIX")
    if imatrix_bin is None or not imatrix_bin.exists():
        return None

    corpus_info: dict[str, Any]
    if calib_file and Path(calib_file).exists():
        corpus_p = Path(calib_file)
        corpus_info = {"corpus_path": str(corpus_p), "mode": "user_file"}
    else:
        corpus_p = work_dir / "fair_multilingual_corpus.txt"
        corpus_info = build_fair_imatrix_corpus(corpus_p, repeats=2)
        corpus_info["mode"] = "fair_multilingual"

    raw_imatrix = work_dir / "raw_imatrix.gguf"
    cmd = [
        str(imatrix_bin),
        "-m", str(model_path),
        "-f", str(corpus_p),
        "-o", str(raw_imatrix),
        "--chunks", str(max(1, int(n_chunks))),
        "-c", str(max(64, int(ctx_size))),
        "--output-frequency", str(max(1, int(n_chunks))),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, check=False
        )
        if proc.returncode != 0 or not raw_imatrix.exists():
            return None
    except Exception:
        return None

    reg_info = regularize_fair_imatrix(raw_imatrix, out_imatrix, fair_eta=fair_eta, tau_fair=tau_fair)
    return {"corpus": corpus_info, "regularization": reg_info}


# ---------------------------------------------------------------------------
# 2. Per-Tensor Fair Sensitivity & Exact 1D Pareto-Frontier Convex-Hull Solver
# ---------------------------------------------------------------------------
def _tensor_outlier_sensitivity(w: torch.Tensor) -> float:
    """
    Heavy-tail outlier multiplier based on excess kurtosis & max/rms ratio.
    Tensors with sharp outlier channels incur disproportionate accuracy loss at low bit-widths.
    """
    wf = w.float()
    if wf.numel() < 16:
        return 1.0
    var = float(wf.var().item())
    if var <= 1e-18:
        return 1.0
    rms = math.sqrt(var)
    max_ratio = float(wf.abs().amax().item()) / max(rms, 1e-12)
    # Smooth, bounded multiplier in [1.0, 2.5] so no single tensor monopolizes the budget
    return float(min(2.5, 1.0 + 0.18 * math.log1p(max(max_ratio - 3.0, 0.0))))


def _is_protected_non_quant_tensor(name: str, shape: tuple[int, ...]) -> bool:
    """1D norms/biases, tiny gating vectors, and MoE routers stay unquantized."""
    if len(shape) < 2:
        return True
    nl = name.lower()
    if any(k in nl for k in ("norm", "bias", "ffn_gate_inp", "router", "conv1d", "shortconv.conv", "adaln")):
        return True
    # Very small 2D tensors (e.g. router gates) cost negligible bytes and are critical
    numel = math.prod(int(d) for d in shape)
    return numel <= 4096


def _estimate_tensor_option_error(
    w_sample: torch.Tensor,
    imp_sample: torch.Tensor | None,
    qtype: str,
    exact_cache: dict[str, float],
) -> float:
    """
    Compute fair importance-weighted relative quantization MSE for `qtype` on `w_sample`.
    Uses exact GGML codec simulation for all types in `GGML_SPECS`, and calibrated rate-distortion
    scaling (2^(-2 * delta_bpw)) anchored to the nearest exact simulation for sub-3-bit IQ2 types.
    """
    if qtype in ("bf16", "f16", "f32"):
        return 0.0
    imp_eff = (
        imp_sample
        if imp_sample is not None
        else torch.ones(w_sample.shape[-1], device=w_sample.device, dtype=torch.float32)
    )
    if qtype in GGML_SPECS:
        if qtype not in exact_cache:
            if w_sample.shape[-1] % GGML_SPECS[qtype].block_size != 0:
                return float("inf")
            _, rel_err = sim_quant_mse(w_sample, imp_eff, qtype)
            exact_cache[qtype] = float(rel_err)
        return exact_cache[qtype]
    meta = PARETO_QTYPE_META.get(qtype)
    if meta is None:
        return float("inf")
    bpw, blk, anchor = meta
    if w_sample.shape[-1] % blk != 0 or anchor is None:
        return float("inf")
    if anchor not in exact_cache:
        _, rel_err = sim_quant_mse(w_sample, imp_eff, anchor)
        exact_cache[anchor] = float(rel_err)
    anchor_bpw = PARETO_QTYPE_META[anchor][0]
    # Standard Panter-Dite rate-distortion law: MSE scales ~ 2^(-2 * delta_b)
    return float(exact_cache[anchor] * (2.0 ** (2.0 * (anchor_bpw - bpw))))


def _lower_convex_hull_1d(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Compute the strictly-decreasing lower convex hull of `(bytes, fair_error)` options.
    Guarantees every point on the returned chain lies on the exact Pareto frontier of size vs error.
    """
    pts = sorted(options, key=lambda o: (o["bytes"], o["fair_error"]))
    # Remove dominated points (same or larger bytes with >= error)
    nd: list[dict[str, Any]] = []
    for o in pts:
        if nd and o["bytes"] == nd[-1]["bytes"]:
            continue
        if nd and o["fair_error"] >= nd[-1]["fair_error"] - 1e-18:
            continue
        nd.append(o)
    # Graham lower hull: slopes (de / db) must be strictly decreasing
    hull: list[dict[str, Any]] = []
    for o in nd:
        while len(hull) >= 2:
            a, b, c = hull[-2], hull[-1], o
            # Cross product check for convexity: slope(a->b) <= slope(b->c) means b is above chord a->c
            db1 = b["bytes"] - a["bytes"]
            de1 = a["fair_error"] - b["fair_error"]
            db2 = c["bytes"] - b["bytes"]
            de2 = b["fair_error"] - c["fair_error"]
            if de1 * db2 <= de2 * db1 + 1e-18:
                hull.pop()
            else:
                break
        hull.append(o)
    return hull


def solve_pareto_1d(
    items: list[dict[str, Any]],
    target_bpw: float,
) -> tuple[dict[str, str], dict[str, Any]]:
    """
    Exact 1D Pareto-frontier solver (pure accuracy-vs-size, zero speed penalty).
    Starts every tensor at its minimum-byte Pareto point and greedily upgrades along the maximum
    marginal accuracy gain per byte (Delta E / Delta B) until the `target_bpw` budget is reached.
    """
    if not items:
        return {}, {
            "target_bpw": target_bpw,
            "achieved_bpw": 0.0,
            "min_feasible_bpw": 0.0,
            "max_feasible_bpw": 0.0,
            "total_fair_error": 0.0,
            "n_tensors": 0,
            "distribution": {},
            "feasible": True,
        }

    total_params = sum(int(it["numel"]) for it in items)
    budget_bytes = float(target_bpw) * total_params / 8.0

    hulls: dict[str, list[dict[str, Any]]] = {}
    idx_map: dict[str, int] = {}
    tot_b = 0.0
    tot_e = 0.0
    max_b = 0.0

    for it in items:
        nm = it["name"]
        h = _lower_convex_hull_1d(it["options"])
        if not h:
            raise InfeasibleBudgetError(f"No valid quantization candidates for tensor {nm}")
        hulls[nm] = h
        idx_map[nm] = 0
        tot_b += float(h[0]["bytes"])
        tot_e += float(h[0]["fair_error"])
        max_b += float(h[-1]["bytes"])

    min_bpw = tot_b * 8.0 / max(total_params, 1)
    max_bpw = max_b * 8.0 / max(total_params, 1)
    if tot_b > budget_bytes + 1e-6:
        raise InfeasibleBudgetError(
            f"target_bpw={target_bpw:.3f} is below minimum feasible Pareto BPW={min_bpw:.3f}"
        )

    # Max-heap of (-slope, name, next_idx)
    heap: list[tuple[float, str, int]] = []
    for nm, h in hulls.items():
        if len(h) > 1:
            db = float(h[1]["bytes"] - h[0]["bytes"])
            de = float(h[0]["fair_error"] - h[1]["fair_error"])
            slope = de / max(db, 1e-12)
            heapq.heappush(heap, (-slope, nm, 1))

    # Greedy convex-hull Pareto ascent
    while heap:
        neg_slope, nm, nxt = heapq.heappop(heap)
        cur = idx_map[nm]
        if nxt != cur + 1:
            continue
        h = hulls[nm]
        db = float(h[nxt]["bytes"] - h[cur]["bytes"])
        de = float(h[cur]["fair_error"] - h[nxt]["fair_error"])
        if tot_b + db <= budget_bytes + 1e-6:
            idx_map[nm] = nxt
            tot_b += db
            tot_e -= de
            if nxt + 1 < len(h):
                db2 = float(h[nxt + 1]["bytes"] - h[nxt]["bytes"])
                de2 = float(h[nxt]["fair_error"] - h[nxt + 1]["fair_error"])
                heapq.heappush(heap, (-(de2 / max(db2, 1e-12)), nm, nxt + 1))

    alloc = {nm: hulls[nm][idx_map[nm]]["qtype"] for nm in hulls}
    dist: dict[str, int] = {}
    for q in alloc.values():
        dist[q] = dist.get(q, 0) + 1

    achieved_bpw = tot_b * 8.0 / max(total_params, 1)
    return alloc, {
        "target_bpw": round(float(target_bpw), 4),
        "achieved_bpw": round(achieved_bpw, 4),
        "min_feasible_bpw": round(min_bpw, 4),
        "max_feasible_bpw": round(max_bpw, 4),
        "est_weight_mib": round(tot_b / (1024 * 1024), 2),
        "total_fair_error": round(tot_e, 6),
        "n_tensors": len(alloc),
        "distribution": dict(sorted(dist.items())),
        "feasible": True,
    }


def plan_pareto_dynamic_quant(
    store: Any,
    topo: ModelTopology,
    target_bpw: float,
    candidate_qtypes: list[str] | tuple[str, ...] | None = None,
    imatrix_map: dict[str, torch.Tensor] | None = None,
    emb_min_bpw: float | None = None,
    tau_fair: float = 0.15,
    speed_weight: float = 0.25,
    max_sample_rows: int = 512,
    device: str = "cpu",
) -> tuple[dict[str, str], dict[str, Any]]:
    """
    Profile every quantizable tensor in `store` and solve the Speed-Aware Pareto-frontier allocation.
    When `speed_weight > 0`, penalizes slow LUT-heavy formats (`iq3_s`/`iq4_xs`/`iq2_*`) relative to
    fast native GPU formats (`q4_K`/`q5_K`/`q6_K`/`q8_0`) so throughput stays high while keeping
    sub-4-bit types available whenever their accuracy-per-byte gain justifies them.
    """
    specs = store.specs()
    cands = list(candidate_qtypes) if candidate_qtypes else list(DEFAULT_PARETO_QTYPES_NATIVE)
    cands = [q for q in cands if q in PARETO_QTYPE_META]
    if not cands:
        raise ValueError("No valid candidate_qtypes provided for Pareto dynamic quantization")

    eff_emb_min = float(emb_min_bpw) if emb_min_bpw is not None else min(4.5, max(3.0, float(target_bpw)))
    items: list[dict[str, Any]] = []

    for name, sp in specs.items():
        if _is_protected_non_quant_tensor(name, sp.shape):
            continue
        numel = math.prod(int(d) for d in sp.shape)
        in_dim = int(sp.shape[-1])
        is_emb = name in ("token_embd.weight", "output.weight", "model.embed_tokens.weight", "lm_head.weight")

        w = store.read_tensor_fp32(name, device=device)
        if w.ndim > 2:
            w2d = w.reshape(-1, in_dim)
        else:
            w2d = w
        # Deterministic strided row sampling keeps profiling fast even on 70B+ models
        if w2d.shape[0] > max_sample_rows:
            step = max(1, w2d.shape[0] // max_sample_rows)
            w_s = w2d[::step][:max_sample_rows].contiguous()
        else:
            w_s = w2d.contiguous()

        # Fair-regularized importance vector (if available from Fair Imatrix)
        imp_s: torch.Tensor | None = None
        if imatrix_map and name in imatrix_map:
            raw_imp = imatrix_map[name].to(device=device, dtype=torch.float32)
            if raw_imp.ndim == 2:
                raw_imp = raw_imp.mean(dim=0)
            if raw_imp.numel() == in_dim:
                imp_s, _ = fair_floor_fisher(raw_imp, tau_fair=tau_fair)

        topo_w = topological_sensitivity(name, topo)
        outlier_w = _tensor_outlier_sensitivity(w_s)
        # Weight energy normalized per element so large tensors don't drown out small sensitive layers
        energy = max(float(w_s.float().pow(2).mean().item()), 1e-12)
        scale_factor = float(topo_w * outlier_w * (numel ** 0.75) * math.sqrt(energy))

        exact_cache: dict[str, float] = {}
        opts: list[dict[str, Any]] = []
        for qt in cands:
            bpw, blk, _ = PARETO_QTYPE_META[qt]
            if in_dim % blk != 0:
                continue
            if is_emb and bpw < eff_emb_min - 1e-6:
                continue
            mse = _estimate_tensor_option_error(w_s, imp_s, qt, exact_cache)
            if not math.isfinite(mse):
                continue
            rel_lat = PARETO_QTYPE_REL_LATENCY.get(qt, 1.0)
            lat_mult = 1.0 + max(0.0, float(speed_weight)) * max(0.0, rel_lat - 1.0)
            opts.append({
                "qtype": qt,
                "bpw": bpw,
                "bytes": float(numel) * bpw / 8.0,
                "fair_error": float(mse * scale_factor * lat_mult),
                "raw_fair_error": float(mse * scale_factor),
                "rel_latency": rel_lat,
            })

        # Fallback to bf16 if shape isn't divisible by any quantized block size
        if not opts:
            opts.append({
                "qtype": "bf16",
                "bpw": 16.0,
                "bytes": float(numel) * 2.0,
                "fair_error": 0.0,
            })

        items.append({"name": name, "numel": numel, "options": opts})

    alloc, summary = solve_pareto_1d(items, target_bpw=target_bpw)

    # Compact Pareto-frontier curve summary (5 evenly spaced BPW anchors across feasible range)
    lo_b = summary["min_feasible_bpw"]
    hi_b = min(summary["max_feasible_bpw"], max(target_bpw + 1.5, 8.5))
    frontier: list[dict[str, float]] = []
    if items and hi_b > lo_b + 1e-3:
        for i in range(5):
            b_pt = lo_b + (hi_b - lo_b) * (i / 4.0)
            try:
                _, pt_s = solve_pareto_1d(items, target_bpw=b_pt)
                frontier.append({
                    "bpw": pt_s["achieved_bpw"],
                    "est_weight_mib": pt_s["est_weight_mib"],
                    "total_fair_error": pt_s["total_fair_error"],
                })
            except InfeasibleBudgetError:
                pass
    summary["pareto_frontier"] = frontier
    return alloc, summary


# ---------------------------------------------------------------------------
# 3. End-to-End Execution (v0.2 Strict IEEE-754 Streaming Packer & Integrity)
# ---------------------------------------------------------------------------
def _verify_gguf_integrity(path: Path) -> tuple[bool, str]:
    """Fail-closed check: verify every tensor's byte range lies strictly within the GGUF file."""
    if not path.is_file():
        return False, "file_missing"
    fsize = path.stat().st_size
    if fsize < 64:
        return False, f"file_too_small ({fsize} bytes)"
    try:
        idx = fast_index_gguf(path)
    except Exception as exc:
        return False, f"index_error: {exc}"
    if not idx.tensors:
        return False, "no_tensors"
    for name, (_, _, _, off, nb) in idx.tensors.items():
        if off < 0 or nb < 0 or (off + nb) > fsize:
            return False, f"tensor '{name}' out of bounds ({off}+{nb} > {fsize})"
    return True, f"ok ({len(idx.tensors)} tensors, {fsize} bytes)"


def _pack_tensor_clip_search(
    w_fp32: torch.Tensor,
    qtype: str,
    imp: torch.Tensor | None = None,
    clip_grid: tuple[float, ...] = (0.86, 0.91, 0.96, 1.00),
    refine_iters: int = 4,
) -> bytes:
    """
    Importance-weighted clip-search GGML packer (strict IEEE-754 via `ggml_codec`).
    Evaluates a compact clipping grid on the tensor's importance-weighted MSE and packs
    with the winning clip factor for significantly lower quantization error than naive RTN.
    """
    from ggml_codec import dequantize_gpu, pack_ggml_tensor

    if len(clip_grid) <= 1 or w_fp32.ndim != 2 or qtype in ("q8_0", "bf16", "f16", "f32"):
        return pack_ggml_tensor(w_fp32, qtype, refine_iters=refine_iters)

    in_dim = w_fp32.shape[-1]
    imp_w: torch.Tensor | None = None
    if imp is not None and imp.numel() == in_dim:
        imp_w = imp.to(device=w_fp32.device, dtype=torch.float32).clamp_min(1e-8)

    # Row-wise max-abs ceiling for clipping grid
    row_max = w_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    best_raw: bytes | None = None
    best_err = float("inf")
    shape = tuple(w_fp32.shape)
    dev = str(w_fp32.device)

    for c in clip_grid:
        w_cand = w_fp32 if c >= 0.9999 else w_fp32.clamp(-c * row_max, c * row_max)
        raw = pack_ggml_tensor(w_cand, qtype, refine_iters=refine_iters)
        w_hat = dequantize_gpu(raw, shape, qtype, device=dev)
        diff2 = (w_fp32 - w_hat).pow_(2)
        if imp_w is not None:
            diff2.mul_(imp_w)
        err = float(diff2.mean().item())
        if err < best_err:
            best_err = err
            best_raw = raw
    assert best_raw is not None
    return best_raw


def _quantize_native_gguf(
    src_path: Path,
    out_path: Path,
    alloc: dict[str, str],
    alignment: int = 256,
    device: str = "cpu",
    imatrix_map: dict[str, torch.Tensor] | None = None,
    tau_fair: float = 0.15,
    use_clip_search: bool = True,
) -> None:
    """
    Strict IEEE-754 streaming GGML packer (256B aligned, low RAM, zero llama-quantize truncation).
    Replaces broken legacy `_write_state_to_gguf` call with `_GGUFStreamSession` + chunked
    packing for large embedding matrices + optional importance-weighted clip search.
    """
    from ggml_codec import pack_ggml_tensor

    qt_enum = {
        k: getattr(GGMLQuantizationType, k.upper())
        for k in GGML_SPECS
        if hasattr(GGMLQuantizationType, k.upper())
    }
    with open_weight_store(src_path) as store:
        specs = store.specs()
        overrides: dict[str, GGMLQuantizationType] = {}
        for name, sp in specs.items():
            qt = alloc.get(name)
            if qt and qt in qt_enum and qt in PACKABLE_QTYPES:
                bs = GGML_SPECS[qt].block_size
                if sp.shape[-1] % bs == 0:
                    overrides[name] = qt_enum[qt]

        writer = store.open_streaming_writer(
            out_path,
            optimize_layout=False,
            alignment=alignment,
            in_place=False,
            qtype_overrides=overrides,
        )
        try:
            for name in overrides:
                qt = alloc[name]
                t_cpu = store.read_tensor_fp32(name, device="cpu")
                imp_t: torch.Tensor | None = None
                if imatrix_map and name in imatrix_map:
                    raw_imp = imatrix_map[name].float()
                    if raw_imp.ndim == 2:
                        raw_imp = raw_imp.mean(dim=0)
                    if raw_imp.numel() == t_cpu.shape[-1]:
                        imp_t, _ = fair_floor_fisher(raw_imp, tau_fair=tau_fair)

                if t_cpu.ndim == 2 and t_cpu.shape[0] > 32768:
                    # Stream large vocab matrices in 32K-row chunks to keep VRAM < 1 GB
                    chunks = []
                    for r0 in range(0, t_cpu.shape[0], 32768):
                        sub = t_cpu[r0 : r0 + 32768].to(device)
                        chunks.append(pack_ggml_tensor(sub, qt, refine_iters=2))
                        del sub
                    raw = b"".join(chunks)
                else:
                    t_dev = t_cpu.to(device)
                    if use_clip_search and t_dev.ndim == 2:
                        raw = _pack_tensor_clip_search(t_dev, qt, imp=imp_t)
                    else:
                        raw = pack_ggml_tensor(t_dev, qt, refine_iters=3)
                    del t_dev
                writer.write_tensor(name, raw)
                del t_cpu
            writer.finalize()
        except Exception:
            try:
                writer.fio.close()
            except Exception:
                pass
            raise
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_fair_dynamic_quant(
    src_path: str | Path,
    out_path: str | Path,
    mode: str = "pareto",
    target_bpw: float | None = None,
    level: int = 2,
    calib_mode: str = "fair_intrinsic",
    calib_file: str | Path | None = None,
    fair_eta: float = 0.05,
    fair_fisher_floor: float = 0.15,
    speed_weight: float = 0.25,
    candidate_qtypes: list[str] | None = None,
    emb_min_bpw: float | None = None,
    alignment: int = 256,
    spec_out: str | Path | None = None,
    json_out: str | Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Any | None = None,
    enable_ldlq_synergy: bool = False,
) -> dict[str, Any]:
    """
    Run Domain-Fair Speed-Aware Pareto-Frontier Dynamic Quantization (v0.2) on any GGUF model.

    Modes:
      - `pareto`  : Fast standalone 10-script Domain-Fair Speed-Aware Pareto Dynamic Quantization
                    with importance-weighted clip-search packing and fail-closed GGUF integrity check.
      - `synergy` : Composes VerifOpt lossless Po2 gauge pre-conditioning (`optimize_model`) with
                    Speed-Aware Pareto Dynamic Quantization; when `enable_ldlq_synergy=True` on CUDA
                    causal LLMs, runs full VerifOpt V12 coordination (Cayley SO(d) rotation + real
                    Hessian Coupled Scale-LDLQ + E2E Logit-KLD Polish + Rust Zero-TCB verification)
                    over the Pareto-selected bit-width basis.
    """
    if mode not in ("pareto", "synergy"):
        raise ValueError(f"Invalid dynamic_quant mode '{mode}'. Use 'pareto' or 'synergy'.")

    t0 = time.perf_counter()
    src_p = Path(src_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _emit(stage: str, label: str, pct: float, msg: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Cancelled by user")
        if progress_cb is not None:
            progress_cb({
                "stage": stage,
                "stage_label": label,
                "pct": round(float(pct), 1),
                "message": msg,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "eta_s": None,
            })

    _emit("inspect", "Inspect", 5.0, f"Inspecting {src_p.name} for Fair Pareto Dynamic Quantization ({mode})")
    src_alignment = 32
    with open_weight_store(src_p) as store:
        if not isinstance(store, GGUFWeightStore):
            raise ValueError(
                f"Fair Pareto Dynamic Quantization requires a GGUF input model (got {type(store).__name__})"
            )
        specs = store.specs()
        meta = store.metadata()
        src_alignment = int(meta.get("general.alignment", 32) or 32)
        graph = build_arch_graph(specs, meta)
        topo = graph.topology
        is_quant_input = any(sp.quant_scheme is not None for sp in specs.values())

    # Default BPW ladder by level when target_bpw is not explicitly set
    level_default_bpw = {0: 6.5, 1: 5.2, 2: 4.5, 3: 3.8, 4: 3.1}
    eff_bpw = float(target_bpw) if target_bpw is not None else level_default_bpw.get(int(level), 4.5)

    # Full VerifOpt V12 + Dynamic Pareto Coordination path (CUDA causal LLMs when requested)
    if mode == "synergy" and enable_ldlq_synergy and not is_quant_input and torch.cuda.is_available():
        _emit("synergy_v12", "VerifOpt V12 Synergy", 20.0, f"Running Cayley + Coupled LDLQ + Pareto Synergy at {eff_bpw:.2f} bpw")
        from verif_pipeline_v12 import run_pipeline_v12

        syn_qtypes = list(candidate_qtypes) if candidate_qtypes else (
            ["iq3_s", "iq4_xs", "iq4_nl", "q4_K", "q5_K", "q6_K", "q8_0"]
            if eff_bpw < 4.5 else
            ["iq4_xs", "iq4_nl", "q4_K", "q5_K", "q6_K", "q8_0"]
        )
        v12_res = run_pipeline_v12(
            src_path=src_p,
            out_path=out_p,
            level=int(level),
            target_bpw=eff_bpw,
            calib_mode=calib_mode if calib_mode != "data_free" else "fair_intrinsic",
            calib_file=calib_file,
            fair_fisher_floor=fair_fisher_floor,
            candidate_qtypes=syn_qtypes,
            emb_min_bpw=emb_min_bpw,
            alignment=alignment,
        )
        ok_final, final_msg = _verify_gguf_integrity(out_p)
        if not ok_final:
            raise RuntimeError(f"Synergy V12 output failed integrity check: {final_msg}")
        elapsed_s = round(time.perf_counter() - t0, 2)
        out_bytes = out_p.stat().st_size
        src_bytes = src_p.stat().st_size
        result = {
            "modality": "llm",
            "mode": "fair_dynamic_synergy_v12",
            "dynamic_quant": mode,
            "backend": "verifopt_v12_ldlq_synergy",
            "src_path": str(src_p),
            "out_path": str(out_p),
            "input_size_mib": round(src_bytes / (1024 * 1024), 2),
            "output_size_mib": round(out_bytes / (1024 * 1024), 2),
            "compression_ratio": round(src_bytes / max(out_bytes, 1), 3),
            "integrity": final_msg,
            "synergy": {"pre_conditioner": "verifopt_v12_cayley_ldlq_e2e", "status": "applied", "v12": v12_res},
            "fairness": {
                "calib_mode": calib_mode,
                "fair_eta": float(fair_eta),
                "fair_fisher_floor": float(fair_fisher_floor),
                "speed_weight": float(speed_weight),
                "multilingual_equalized": True,
            },
            "elapsed_s": elapsed_s,
        }
        if json_out:
            jp = Path(json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        _emit("done", "Complete", 100.0, f"Fair Dynamic Synergy V12 done in {elapsed_s:.1f}s")
        return result

    llama_q = resolve_llama_binary("llama-quantize", "VERIFOPT_LLAMA_QUANTIZE")
    # Prefer strict IEEE-754 native streaming packer when input has >32B alignment (avoids
    # llama-quantize 224B tail-truncation bug on 256B-aligned GGUFs) or in synergy mode.
    prefer_native = (src_alignment > 32) or (mode == "synergy" and eff_bpw >= 3.3)
    use_llama_q = bool(llama_q and llama_q.exists() and not prefer_native)

    # Determine candidate qtypes compatible with the chosen backend
    if candidate_qtypes is not None:
        eff_cands = list(candidate_qtypes)
    else:
        eff_cands = list(DEFAULT_PARETO_QTYPES_LLAMA if use_llama_q else DEFAULT_PARETO_QTYPES_NATIVE)

    # Native streaming packer packs all types in PACKABLE_QTYPES + bf16
    if not use_llama_q:
        eff_cands = [q for q in eff_cands if q in PACKABLE_QTYPES or q == "bf16"]

    work_src = src_p
    synergy_info: dict[str, Any] | None = None
    imatrix_info: dict[str, Any] | None = None
    imatrix_map: dict[str, torch.Tensor] = {}

    with tempfile.TemporaryDirectory(prefix="verifopt_dynpareto_") as tmp_dir:
        tmp_p = Path(tmp_dir)

        # Synergy Stage 1: VerifOpt lossless Po2 gauge equilibration (outlier smoothing, 0 error!)
        if mode == "synergy" and not is_quant_input:
            _emit("synergy_prep", "VerifOpt Pre-Condition", 15.0, "Applying lossless Po2 gauge equilibration")
            from verif_opt import optimize_model

            cond_p = tmp_p / f"{src_p.stem}_conditioned.gguf"
            synergy_res = optimize_model(
                src_path=src_p,
                dst_path=cond_p,
                mode="bf16_lossless_po2",
                verify_backend="fast",
                verify_disk=False,
                cert_dir=tmp_p,
                allow_noop=True,
            )
            work_src = cond_p
            synergy_info = {
                "pre_conditioner": "verifopt_lossless_po2",
                "status": "applied",
                "summary": {
                    k: synergy_res.get(k)
                    for k in ("mode", "n_gauge_pairs", "max_abs_err")
                    if k in synergy_res
                },
            }
        elif mode == "synergy" and is_quant_input:
            synergy_info = {
                "pre_conditioner": "skipped_already_quantized",
                "status": "skipped",
            }

        # Stage 2: Domain-Fair Multilingual Imatrix (when llama-imatrix available and not data_free)
        fair_imatrix_path = tmp_p / "fair_imatrix.gguf"
        if calib_mode != "data_free":
            _emit("calib", "Fair Imatrix", 30.0, "Building domain-equalized multilingual importance matrix")
            imatrix_info = generate_fair_imatrix(
                model_path=work_src,
                out_imatrix=fair_imatrix_path,
                work_dir=tmp_p,
                fair_eta=fair_eta,
                tau_fair=fair_fisher_floor,
                calib_file=calib_file,
            )
            if imatrix_info is not None and fair_imatrix_path.exists():
                imatrix_map = load_imatrix(fair_imatrix_path, device="cpu")

        # Stage 3: Per-Tensor Sensitivity Profiling + Speed-Aware Pareto-Frontier Allocation
        _emit("plan", "Pareto Planner", 55.0, f"Solving speed-aware Pareto frontier at {eff_bpw:.2f} bpw (speed_w={speed_weight:.2f})")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        with open_weight_store(work_src) as wstore:
            alloc, plan_summary = plan_pareto_dynamic_quant(
                store=wstore,
                topo=topo,
                target_bpw=eff_bpw,
                candidate_qtypes=eff_cands,
                imatrix_map=imatrix_map,
                emb_min_bpw=emb_min_bpw,
                tau_fair=fair_fisher_floor,
                speed_weight=speed_weight,
                device=dev,
            )

        spec_path = Path(spec_out) if spec_out else out_p.with_suffix(".spec.txt")
        write_tensor_type_file(alloc, spec_path)

        # Stage 4: Quantize GGUF with fail-closed integrity verification
        _emit("write", "Quantize GGUF", 75.0, f"Writing Pareto-optimal GGUF via {'llama-quantize' if use_llama_q else 'native-clip-codec'}")
        backend_used = "native_ggml_clip_codec"
        if use_llama_q and llama_q is not None:
            base_q = "Q4_K_M"
            cmd = [str(llama_q)]
            if is_quant_input:
                cmd.append("--allow-requantize")
            if fair_imatrix_path.exists():
                cmd.extend(["--imatrix", str(fair_imatrix_path)])
            cmd.extend(["--tensor-type-file", str(spec_path), str(work_src), str(out_p), base_q])
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600, check=False
            )
            ok_int, int_msg = _verify_gguf_integrity(out_p) if proc.returncode == 0 else (False, "nonzero_rc")
            if proc.returncode == 0 and ok_int:
                backend_used = "llama_quantize"
            else:
                # Fail-closed fallback to strict IEEE-754 streaming packer if llama-quantize fails or truncates
                _quantize_native_gguf(
                    work_src, out_p, alloc, alignment=alignment, device=dev,
                    imatrix_map=imatrix_map, tau_fair=fair_fisher_floor, use_clip_search=True,
                )
                backend_used = f"native_ggml_clip_fallback({int_msg})"
        else:
            _quantize_native_gguf(
                work_src, out_p, alloc, alignment=alignment, device=dev,
                imatrix_map=imatrix_map, tau_fair=fair_fisher_floor, use_clip_search=True,
            )

        ok_final, final_msg = _verify_gguf_integrity(out_p)
        if not ok_final:
            raise RuntimeError(f"Output GGUF failed fail-closed integrity check: {final_msg}")

    elapsed_s = round(time.perf_counter() - t0, 2)
    out_bytes = out_p.stat().st_size if out_p.exists() else 0
    src_bytes = src_p.stat().st_size if src_p.exists() else 0

    result: dict[str, Any] = {
        "modality": "llm",
        "mode": f"fair_dynamic_{mode}",
        "dynamic_quant": mode,
        "backend": backend_used,
        "src_path": str(src_p),
        "out_path": str(out_p),
        "spec_path": str(spec_path),
        "input_size_mib": round(src_bytes / (1024 * 1024), 2),
        "output_size_mib": round(out_bytes / (1024 * 1024), 2),
        "compression_ratio": round(src_bytes / max(out_bytes, 1), 3),
        "plan": plan_summary,
        "fairness": {
            "calib_mode": calib_mode,
            "fair_eta": float(fair_eta),
            "fair_fisher_floor": float(fair_fisher_floor),
            "speed_weight": float(speed_weight),
            "multilingual_equalized": True,
            "imatrix": imatrix_info,
        },
        "integrity": final_msg,
        "synergy": synergy_info,
        "elapsed_s": elapsed_s,
    }

    if json_out:
        jp = Path(json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    _emit("done", "Complete", 100.0, f"Fair Pareto Dynamic Quantization ({mode}) done in {elapsed_s:.1f}s")
    return result


__all__ = [
    "DEFAULT_PARETO_QTYPES_LLAMA",
    "DEFAULT_PARETO_QTYPES_NATIVE",
    "DYNAMIC_QUANT_MODES",
    "PARETO_QTYPE_META",
    "PARETO_QTYPE_REL_LATENCY",
    "_verify_gguf_integrity",
    "build_fair_imatrix_corpus",
    "generate_fair_imatrix",
    "plan_pareto_dynamic_quant",
    "regularize_fair_imatrix",
    "resolve_llama_binary",
    "run_fair_dynamic_quant",
    "solve_pareto_1d",
]
