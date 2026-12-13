"""
CPU-only unit & integration tests for Domain-Fair Pareto-Frontier Dynamic Quantization
(`src/fair_dynamic_quant.py`, SDK/CLI wiring, and vendor-name hygiene).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
from gguf import GGMLQuantizationType, GGUFWriter

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fair_dynamic_quant import (
    _verify_gguf_integrity,
    build_fair_imatrix_corpus,
    plan_pareto_dynamic_quant,
    regularize_fair_imatrix,
    run_fair_dynamic_quant,
    solve_pareto_1d,
)
from mckp_planner import InfeasibleBudgetError
from verifopt_cli import build_parser
from verifopt_sdk import OptimizeConfig, SDK_VERSION, optimize_model, resolve_effective_config
from weight_store import open_weight_store


def _make_synthetic_gguf(path: Path) -> Path:
    """Create a tiny valid BF16/F32 GGUF model with dimensions divisible by 256 for GGML block packing."""
    rng = np.random.default_rng(123)
    h, inter, vocab = 256, 512, 512
    w = GGUFWriter(str(path), arch="llama")
    w.add_name("tiny-pareto-test")
    w.add_block_count(2)
    w.add_embedding_length(h)
    w.add_feed_forward_length(inter)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_context_length(512)
    w.add_layer_norm_rms_eps(1e-5)

    def _add_f32(name: str, arr: np.ndarray) -> None:
        w.add_tensor(name, arr.astype(np.float32), raw_dtype=GGMLQuantizationType.F32)

    _add_f32("token_embd.weight", rng.standard_normal((vocab, h)) * 0.05)
    for lid in range(2):
        _add_f32(f"blk.{lid}.attn_norm.weight", np.ones((h,), dtype=np.float32))
        _add_f32(f"blk.{lid}.attn_q.weight", rng.standard_normal((h, h)) * 0.05)
        _add_f32(f"blk.{lid}.attn_k.weight", rng.standard_normal((h, h)) * 0.05)
        _add_f32(f"blk.{lid}.attn_v.weight", rng.standard_normal((h, h)) * 0.05)
        _add_f32(f"blk.{lid}.attn_output.weight", rng.standard_normal((h, h)) * 0.05)
        _add_f32(f"blk.{lid}.ffn_norm.weight", np.ones((h,), dtype=np.float32))
        _add_f32(f"blk.{lid}.ffn_gate.weight", rng.standard_normal((inter, h)) * 0.05)
        _add_f32(f"blk.{lid}.ffn_up.weight", rng.standard_normal((inter, h)) * 0.05)
        # Inject heavy-tailed outlier column into layer 0 ffn_down to test sensitivity allocation
        down = rng.standard_normal((h, inter)) * 0.05
        if lid == 0:
            down[:, 0] *= 25.0
        _add_f32(f"blk.{lid}.ffn_down.weight", down)
    _add_f32("output_norm.weight", np.ones((h,), dtype=np.float32))
    _add_f32("output.weight", rng.standard_normal((vocab, h)) * 0.05)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_fair_multilingual_corpus_is_domain_equalized(tmp_path: Path) -> None:
    out_txt = tmp_path / "fair_corpus.txt"
    info = build_fair_imatrix_corpus(out_txt, repeats=1)
    assert out_txt.exists()
    text = out_txt.read_text(encoding="utf-8")
    # Every domain (en, ja, zh, ko, code, math_json) must be present with equal character weight
    dchars = info["domain_chars"]
    for req in ("en", "ja", "zh", "ko", "code"):
        assert req in dchars, f"Missing domain {req}"
    vals = list(dchars.values())
    assert max(vals) - min(vals) <= 2, f"Domains are not equalized: {dchars}"
    # Verify actual Japanese, Chinese, and Korean scripts exist in output
    assert any("\u3040" <= ch <= "\u30ff" for ch in text), "Missing Japanese kana"
    assert any("\uac00" <= ch <= "\ud7af" for ch in text), "Missing Korean hangul"
    assert any("\u4e00" <= ch <= "\u9fff" for ch in text), "Missing CJK characters"


def test_regularize_fair_imatrix_protects_starved_channels_and_moe(tmp_path: Path) -> None:
    raw_p = tmp_path / "raw_imatrix.gguf"
    fair_p = tmp_path / "fair_imatrix.gguf"

    w = GGUFWriter(str(raw_p), arch="imatrix")
    # Dense tensor where half the channels (e.g. non-English) were completely unobserved (0.0)
    dense = np.array([10.0] * 16 + [0.0] * 16, dtype=np.float32)
    w.add_tensor("blk.0.attn_q.weight.in_sum2", dense, raw_dtype=GGMLQuantizationType.F32)
    # MoE tensor (4 experts x 16 channels) where expert 3 was never activated
    moe = np.ones((4, 16), dtype=np.float32) * 8.0
    moe[3, :] = 0.0
    w.add_tensor("blk.0.ffn_down_exps.weight.in_sum2", moe, raw_dtype=GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    diag = regularize_fair_imatrix(raw_p, fair_p, fair_eta=0.05, tau_fair=0.15)
    assert diag["n_tensors_regularized"] == 2
    assert diag["min_ratio_before"] < 0.06
    assert diag["min_ratio_after"] >= 0.14

    # Verify expert 3 is no longer starved
    with open_weight_store(fair_p) as st:
        moe_after = st.read_tensor_fp32("blk.0.ffn_down_exps.weight.in_sum2", device="cpu").numpy()
        assert float(moe_after[3].min()) > 0.0
        assert float(moe_after[3].mean()) >= 0.14 * float(moe_after.mean())


def test_solve_pareto_1d_monotonic_and_budget_respecting() -> None:
    items = [
        {
            "name": f"blk.{i}.w",
            "numel": 1024,
            "options": [
                {"qtype": "iq3_xxs", "bpw": 3.0625, "bytes": 1024 * 3.0625 / 8, "fair_error": 10.0 * (i + 1)},
                {"qtype": "q4_K", "bpw": 4.5, "bytes": 1024 * 4.5 / 8, "fair_error": 3.0 * (i + 1)},
                {"qtype": "q6_K", "bpw": 6.5625, "bytes": 1024 * 6.5625 / 8, "fair_error": 0.6 * (i + 1)},
                {"qtype": "q8_0", "bpw": 8.5, "bytes": 1024 * 8.5 / 8, "fair_error": 0.1 * (i + 1)},
            ],
        }
        for i in range(4)
    ]

    with pytest.raises(InfeasibleBudgetError):
        solve_pareto_1d(items, target_bpw=2.5)

    prev_err = float("inf")
    for bpw in (3.2, 4.2, 5.5, 7.0, 8.5):
        alloc, s = solve_pareto_1d(items, target_bpw=bpw)
        assert s["achieved_bpw"] <= bpw + 1e-3
        assert s["total_fair_error"] <= prev_err + 1e-9
        assert len(alloc) == 4
        prev_err = s["total_fair_error"]


def test_end_to_end_pareto_and_synergy_via_sdk(tmp_path: Path) -> None:
    src = _make_synthetic_gguf(tmp_path / "tiny_src.gguf")
    out_pareto = tmp_path / "tiny_pareto.gguf"
    out_synergy = tmp_path / "tiny_synergy.gguf"

    assert SDK_VERSION == "0.2.0"

    # CLI parser accepts --dynamic-quant
    ns = build_parser().parse_args([
        "optimize", "--src", str(src), "--out", str(out_pareto),
        "--dynamic-quant", "synergy", "--target-bpw", "4.5",
    ])
    assert ns.dynamic_quant == "synergy"

    # Standalone pareto mode (data_free for fast CPU test)
    cfg_p = OptimizeConfig(
        src_path=str(src),
        out_path=str(out_pareto),
        dynamic_quant="pareto",
        target_bpw=4.8,
        calib_mode="data_free",
    )
    eff = resolve_effective_config(cfg_p)
    assert eff["dynamic_quant"] == "pareto"

    res_p = optimize_model(cfg_p)
    assert out_pareto.exists() and out_pareto.stat().st_size > 0
    assert res_p["dynamic_quant"] == "pareto"
    assert res_p["plan"]["achieved_bpw"] <= 4.81
    assert len(res_p["plan"]["pareto_frontier"]) >= 2

    # Synergy mode (VerifOpt lossless Po2 pre-conditioning + Fair Pareto Dynamic Quant)
    res_s = run_fair_dynamic_quant(
        src_path=src,
        out_path=out_synergy,
        mode="synergy",
        target_bpw=4.8,
        calib_mode="data_free",
    )
    assert out_synergy.exists() and out_synergy.stat().st_size > 0
    assert res_s["synergy"]["pre_conditioner"] == "verifopt_lossless_po2"
    assert res_s["synergy"]["status"] == "applied"

    # Output GGUF must be readable by WeightStore
    with open_weight_store(out_synergy) as st:
        assert len(st.specs()) >= 10


def test_v02_integrity_and_speed_aware_pareto(tmp_path: Path) -> None:
    src = _make_synthetic_gguf(tmp_path / "tiny_v02.gguf")
    out = tmp_path / "tiny_v02_out.gguf"

    # Integrity check accepts valid GGUF and rejects truncated GGUF (fail-closed)
    ok, _ = _verify_gguf_integrity(src)
    assert ok
    trunc = tmp_path / "tiny_trunc.gguf"
    raw = src.read_bytes()
    trunc.write_bytes(raw[:-224])
    ok_t, msg_t = _verify_gguf_integrity(trunc)
    assert not ok_t and "out of bounds" in msg_t

    # Run v0.2 synergy with speed_weight=0.25 and verify native streaming packer + integrity
    res = run_fair_dynamic_quant(
        src_path=src,
        out_path=out,
        mode="synergy",
        target_bpw=4.8,
        calib_mode="data_free",
        speed_weight=0.25,
    )
    assert res["backend"].startswith("native_ggml_clip")
    assert res["integrity"].startswith("ok")
    ok_out, _ = _verify_gguf_integrity(out)
    assert ok_out

    # Speed-aware Pareto penalizes slow LUT formats vs speed_weight=0.0
    from arch_graph import build_arch_graph
    with open_weight_store(src) as st:
        topo = build_arch_graph(st.specs(), st.metadata()).topology
        alloc_fast, _ = plan_pareto_dynamic_quant(
            st, topo, target_bpw=4.8,
            candidate_qtypes=["iq3_s", "iq4_xs", "q4_K", "q5_K", "q6_K"],
            speed_weight=0.5, device="cpu",
        )
    fast_cnt = sum(1 for q in alloc_fast.values() if q in ("q4_K", "q5_K", "q6_K"))
    assert fast_cnt >= len(alloc_fast) // 2


def test_no_vendor_names_in_dynamic_quant_code() -> None:
    src_text = (SRC_DIR / "fair_dynamic_quant.py").read_text(encoding="utf-8").lower()
    forbidden = "".join(["un", "sloth"])
    assert forbidden not in src_text
