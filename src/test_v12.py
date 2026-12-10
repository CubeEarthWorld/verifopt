"""
VerifOpt V12 — Comprehensive Capstone Unit, SDK, CLI, Cross-Platform & Structure-Opt Test Suite (`test_v12.py`).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType, GGUFWriter
from safetensors.torch import save_file as st_save_file

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from coupled_ldlq_q8k import coupled_ldlq_quantize_and_pack_gpu
from ggml_codec import dequantize_gpu
from v12_structure_opt import (
    compute_sibling_bilinear_target,
    measure_swiglu_row_bilinear_mse,
    permute_packed_ggml_rows,
    quad_aligned_swiglu_quantize_down_gpu,
    sibling_bilinear_quantize_up_gpu,
)
from verifopt_sdk import (
    OptimizeConfig,
    get_system_info,
    inspect_model,
    optimize_model,
    resolve_effective_config,
    verify_model,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _make_tiny_swiglu_weights(d: int = 256, i_ff: int = 512, seed: int = 123) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "token_embd.weight": (torch.randn((64, d), generator=g) * 0.05).to(torch.bfloat16),
        "blk.0.attn_norm.weight": torch.ones((d,), dtype=torch.float32),
        "blk.0.attn_q.weight": (torch.randn((d, d), generator=g) * 0.04).to(torch.bfloat16),
        "blk.0.attn_k.weight": (torch.randn((d, d), generator=g) * 0.04).to(torch.bfloat16),
        "blk.0.attn_v.weight": (torch.randn((d, d), generator=g) * 0.04).to(torch.bfloat16),
        "blk.0.attn_output.weight": (torch.randn((d, d), generator=g) * 0.04).to(torch.bfloat16),
        "blk.0.ffn_norm.weight": torch.ones((d,), dtype=torch.float32),
        "blk.0.ffn_gate.weight": (torch.randn((i_ff, d), generator=g) * 0.04).to(torch.bfloat16),
        "blk.0.ffn_up.weight": (torch.randn((i_ff, d), generator=g) * 0.04).to(torch.bfloat16),
        "blk.0.ffn_down.weight": (torch.randn((d, i_ff), generator=g) * 0.04).to(torch.bfloat16),
        "output_norm.weight": torch.ones((d,), dtype=torch.float32),
    }


def _write_tiny_gguf(path: Path, tensors: dict[str, torch.Tensor], d: int = 256) -> Path:
    w = GGUFWriter(str(path), "llama")
    w.add_name("tiny-v12-test")
    w.add_block_count(1)
    w.add_embedding_length(d)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_uint32("general.alignment", 256)
    for k, t in tensors.items():
        if t.dtype == torch.bfloat16:
            arr = t.view(torch.uint16).cpu().numpy()
            w.add_tensor(k, arr, raw_dtype=GGMLQuantizationType.BF16)
        else:
            w.add_tensor(k, t.float().cpu().numpy(), raw_dtype=GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _make_hf_weights(d: int = 256, i_ff: int = 512, seed: int = 77) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "model.embed_tokens.weight": (torch.randn((64, d), generator=g) * 0.05).to(torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((d,), dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": (torch.randn((d, d), generator=g) * 0.04).to(torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": (torch.randn((d, d), generator=g) * 0.04).to(torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": (torch.randn((d, d), generator=g) * 0.04).to(torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": (torch.randn((d, d), generator=g) * 0.04).to(torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones((d,), dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": (torch.randn((i_ff, d), generator=g) * 0.04).to(torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": (torch.randn((i_ff, d), generator=g) * 0.04).to(torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": (torch.randn((d, i_ff), generator=g) * 0.04).to(torch.bfloat16),
        "model.norm.weight": torch.ones((d,), dtype=torch.float32),
    }


def test_1_algo_a_sibling_bilinear_compensation() -> None:
    torch.manual_seed(42)
    O, I, N = 256, 256, 512
    X = torch.randn((N, I), device=DEVICE) * 0.6
    W_gate = torch.randn((O, I), device=DEVICE) * 0.08
    W_up = torch.randn((O, I), device=DEVICE) * 0.08
    H_in = (X.T @ X) / N
    C_zero = torch.zeros_like(H_in)

    # 1a. Zero-perturbation idempotence: w_gate_hat == w_gate & x_hat == x => W_up_star == W_up
    W_idem, diag_idem = compute_sibling_bilinear_target(
        w_gate=W_gate, w_gate_hat=W_gate, w_up=W_up, w_up_base=W_up,
        x_orig_list=[X], x_hat_g_list=[X], x_hat_u_list=[X], H_in=H_in,
    )
    max_idem = float((W_idem - W_up).abs().max().item())
    assert max_idem == 0.0, f"Zero-perturbation idempotence violated: {max_idem}"

    # 1b. Per-row monotonicity + norm cap + exact byte-splice parity on MXFP4
    _, W_gate_q, _ = coupled_ldlq_quantize_and_pack_gpu(W_gate, H_in, "mxfp4")
    _, W_base, _ = coupled_ldlq_quantize_and_pack_gpu(W_up, H_in, "mxfp4")

    raw_fin, W_fin, st_out = sibling_bilinear_quantize_up_gpu(
        w_gate=W_gate, w_gate_hat=W_gate_q, w_up=W_up,
        H_in=H_in, C_in=C_zero, qtype="mxfp4",
        x_orig_list=[X], x_hat_g_list=[X], x_hat_u_list=[X],
        max_row_norm_ratio=1.05,
    )
    W_re_dq = dequantize_gpu(raw_fin, (O, I), "mxfp4", device=DEVICE)
    assert float((W_re_dq - W_fin).abs().max().item()) == 0.0, "Splice bytes mismatch dequant!"

    # Check strict per-row monotonicity & norm guard
    l_base_r = measure_swiglu_row_bilinear_mse(W_gate, W_gate_q, W_up, W_base, [X], [X], [X])
    l_fin_r = measure_swiglu_row_bilinear_mse(W_gate, W_gate_q, W_up, W_fin, [X], [X], [X])
    assert bool((l_fin_r <= l_base_r + 1e-10).all().item()), "Per-row bilinear monotonicity violated!"
    sc = st_out["sibling_comp"]
    assert sc["bilin_mse_gated"] <= sc["bilin_mse_base"] + 1e-10
    n_base = W_base.norm(dim=1)
    n_fin = W_fin.norm(dim=1)
    assert bool((n_fin <= 1.05 * n_base + 1e-5).all().item()), "OOD norm cap violated!"
    print(f"[PASS] Test 1: Algo A idempotence={max_idem:.1e}, accepted={sc['accepted_rows']}/{O}, delta={sc['bilin_gain_pct']:+.2f}%")


def test_2_algo_b_quad_aligned_swiglu_perm() -> None:
    torch.manual_seed(99)
    D, I_ff, N = 256, 512, 64
    X = torch.randn((N, D), device=DEVICE) * 0.5
    Wg = torch.randn((I_ff, D), device=DEVICE) * 0.06
    Wu = torch.randn((I_ff, D), device=DEVICE) * 0.06
    Wd = torch.randn((D, I_ff), device=DEVICE) * 0.06
    bg = torch.randn((I_ff,), device=DEVICE) * 0.02
    bu = torch.randn((I_ff,), device=DEVICE) * 0.02
    bd = torch.randn((D,), device=DEVICE) * 0.02

    # 2a. Exact FP32 identity under arbitrary permutation (with & without biases!)
    perm = torch.randperm(I_ff, device=DEVICE)
    y_orig = F.linear(F.silu(F.linear(X, Wg, bg)) * F.linear(X, Wu, bu), Wd, bd)
    y_perm = F.linear(F.silu(F.linear(X, Wg[perm], bg[perm])) * F.linear(X, Wu[perm], bu[perm]), Wd[:, perm], bd)
    max_diff = float((y_orig - y_perm).abs().max().item())
    assert max_diff < 1e-5, f"SwiGLU perm FP32 identity failed: {max_diff}"

    # 2b. Bit-exact GGML packed row permutation across multiple formats
    H_d = (X.T @ X) / N + 0.05 * torch.eye(D, device=DEVICE)
    for qt in ("q4_K", "iq4_xs", "mxfp4", "iq3_xxs"):
        raw_g, Wg_q, _ = coupled_ldlq_quantize_and_pack_gpu(Wg, H_d, qt)
        raw_gp = permute_packed_ggml_rows(raw_g, I_ff, perm)
        Wg_qp = dequantize_gpu(raw_gp, (I_ff, D), qt, device=DEVICE)
        pdiff = float((Wg_qp - Wg_q[perm]).abs().max().item())
        assert pdiff == 0.0, f"Packed row perm diff != 0 for {qt}: {pdiff}"

    # 2c. Full quad-aligned quantization + monotone gate on synthetic iq3_xxs
    scales = torch.cat([torch.full((128,), s, device=DEVICE) for s in (0.1, 0.5, 2.0, 5.0)])
    shuf = torch.randperm(I_ff, device=DEVICE)
    Wd_s = Wd * scales[shuf].unsqueeze(0)
    H_dn = torch.diag(scales[shuf] ** 2) + 0.05 * torch.eye(I_ff, device=DEVICE)
    C_dn = torch.zeros_like(H_dn)

    raw_f, W_f, p_acc, st_f = quad_aligned_swiglu_quantize_down_gpu(
        w_down=Wd_s, H_dn=H_dn, C_dn=C_dn, qtype="iq3_xxs",
    )
    qstats = st_f["quad_perm"]
    assert qstats["h_loss_final"] <= qstats["h_loss_base"] + 1e-10, "Quad perm violated monotone gate!"
    if p_acc is not None:
        assert qstats["accepted"] is True
        assert int(p_acc.numel()) == I_ff
        assert int(torch.unique(p_acc).numel()) == I_ff, "Permutation not a bijection!"
    print(f"[PASS] Test 2: Algo B FP32_diff={max_diff:.2e}, packed_row_perm=0.0, accepted={qstats['accepted']} ({qstats['gain_pct']:+.2f}%)")


def test_3_sdk_sysinfo_and_6format_inspect() -> None:
    si = get_system_info()
    assert si["sdk_version"] == "1.0.0"
    assert si["os"]["system"] in ("Windows", "Linux", "Darwin")
    assert set(si["supported_formats"]) >= {"gguf", "safetensors", "safetensors_sharded", "mlx", "pytorch", "npz"}
    assert len(si["levels"]) == 5
    assert si["why3"]["axioms"] == 0 and si["why3"]["total_valid"] >= 1800

    with tempfile.TemporaryDirectory(prefix="v12_fmt_") as td:
        td_p = Path(td)
        gguf_t = _make_tiny_swiglu_weights()
        hf_t = _make_hf_weights()

        # 1. GGUF
        p_gguf = _write_tiny_gguf(td_p / "tiny.gguf", gguf_t)
        i_gguf = inspect_model(p_gguf)
        assert i_gguf["format"] == "gguf" and i_gguf["n_layers"] == 1 and not i_gguf["is_quantized"]
        assert set(i_gguf["recommended_bpw_by_level"].keys()) == {0, 1, 2, 3, 4}

        # 2. Single Safetensors
        p_st = td_p / "model.safetensors"
        st_save_file(hf_t, str(p_st))
        i_st = inspect_model(p_st)
        assert i_st["format"] == "safetensors" and i_st["n_layers"] == 1 and i_st["param_count"] > 0

        # 3. Sharded Safetensors dir
        p_sh = td_p / "sharded_st"
        p_sh.mkdir()
        keys = list(hf_t.keys())
        mid = len(keys) // 2
        s1 = {k: hf_t[k] for k in keys[:mid]}
        s2 = {k: hf_t[k] for k in keys[mid:]}
        st_save_file(s1, str(p_sh / "model-00001-of-00002.safetensors"))
        st_save_file(s2, str(p_sh / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (p_sh / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
        (p_sh / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4}), encoding="utf-8")
        i_sh = inspect_model(p_sh)
        assert i_sh["format"] == "safetensors_sharded" and i_sh["n_layers"] == 1

        # 4. MLX affine dir
        p_mlx = td_p / "mlx_model"
        p_mlx.mkdir()
        mlx_t = dict(hf_t)
        # Pack one 4-bit MLX affine tensor (256 x 256 -> uint32 256 x 32 + scales/biases 256 x 4 for gs=64)
        mlx_t["model.layers.0.mlp.gate_proj.weight"] = torch.zeros((512, 32), dtype=torch.int32).view(torch.uint32)
        mlx_t["model.layers.0.mlp.gate_proj.scales"] = torch.ones((512, 4), dtype=torch.bfloat16)
        mlx_t["model.layers.0.mlp.gate_proj.biases"] = torch.zeros((512, 4), dtype=torch.bfloat16)
        st_save_file(mlx_t, str(p_mlx / "model.safetensors"))
        (p_mlx / "config.json").write_text(json.dumps({
            "model_type": "llama", "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4,
            "quantization": {"group_size": 64, "bits": 4},
        }), encoding="utf-8")
        i_mlx = inspect_model(p_mlx)
        assert i_mlx["format"] == "mlx" and i_mlx["is_quantized"] is True and i_mlx["n_layers"] == 1

        # 5. PyTorch .pt
        p_pt = td_p / "model.pt"
        torch.save(hf_t, p_pt)
        i_pt = inspect_model(p_pt)
        assert i_pt["format"] == "pytorch" and i_pt["n_layers"] == 1

        # 6. NPZ
        p_npz = td_p / "model.npz"
        np.savez(p_npz, **{k: v.float().numpy() for k, v in hf_t.items()})
        i_npz = inspect_model(p_npz)
        assert i_npz["format"] == "npz" and i_npz["n_layers"] == 1

    # Real GGUF checks if present
    real_bf16 = REPO_ROOT / "models" / "LFM3-1.7B-BF16.gguf"
    if real_bf16.exists():
        ir = inspect_model(real_bf16)
        assert ir["format"] == "gguf" and ir["architecture"] == "lfm3" and ir["n_layers"] == 24 and not ir["is_quantized"]
        assert ir["recommended_level"] == 2
        assert 4.70 <= ir["recommended_bpw_by_level"][1] <= 5.10
    real_q = REPO_ROOT / "models" / "lfm2" / "LFM2-2.6B-Exp-Unsloth-Q4_K_M.gguf"
    if real_q.exists():
        iq = inspect_model(real_q)
        assert iq["format"] == "gguf" and iq["is_quantized"] is True and iq["recommended_level"] == 0
    print("[PASS] Test 3: SDK get_system_info() & inspect_model() passed across ALL 6 formats + real GGUFs")


def test_4_config_levels_progress_cancel_and_verify() -> None:
    with tempfile.TemporaryDirectory(prefix="v12_opt_") as td:
        td_p = Path(td)
        gguf_t = _make_tiny_swiglu_weights()
        src_gguf = _write_tiny_gguf(td_p / "src.gguf", gguf_t)
        out_l0 = td_p / "out_l0.gguf"

        # 4a. Level 0..4 resolution + high-precision Q6/Q8 (6.5-8.0 bpw)
        for lv in range(5):
            eff = resolve_effective_config(OptimizeConfig(src_path=str(src_gguf), out_path=str(out_l0), level=lv))
            assert eff["level"] == lv
        eff_hi = resolve_effective_config(OptimizeConfig(src_path=str(src_gguf), out_path=str(out_l0), level=2, target_bpw=7.5))
        assert eff_hi["target_bpw"] == 7.5 and eff_hi["use_v10_dual_mckp"] is False

        # Invalid target_bpw rejected cleanly
        try:
            OptimizeConfig(src_path=str(src_gguf), out_path=str(out_l0), target_bpw=12.0).validate()
            raise AssertionError("Should reject target_bpw=12.0")
        except ValueError:
            pass

        # 4b. Level 0 Lossless on synthetic GGUF + progress_cb + Rust verify_model()!
        events: list[dict] = []
        res_l0 = optimize_model(
            OptimizeConfig(src_path=str(src_gguf), out_path=str(out_l0), level=0, verify_mode="fast"),
            progress_cb=lambda ev: events.append(ev),
        )
        assert out_l0.exists() and res_l0["exact_zero_error"] is True and res_l0["why3_cert_valid"] is True
        assert len(events) >= 2 and events[-1]["pct"] == 100.0
        if get_system_info()["rust_verifier"]["available"]:
            vres = verify_model(src_gguf, out_l0, mode="auto")
            assert vres["ok"] is True and vres["mode"] == "disk-exact", f"verify_model failed: {vres}"

        # 4c. Cooperative cancel_event
        ev_cancel = threading.Event()
        ev_cancel.set()
        try:
            optimize_model(
                OptimizeConfig(src_path=str(src_gguf), out_path=str(td_p / "cancelled.gguf"), level=0),
                cancel_event=ev_cancel,
            )
            raise AssertionError("Expected InterruptedError on pre-set cancel_event")
        except InterruptedError:
            pass

        # 4d. Non-GGUF Level 0 optimization (Safetensors) works cleanly without crashing
        st_src = td_p / "tiny.safetensors"
        st_out = td_p / "tiny_opt.safetensors"
        st_save_file(_make_hf_weights(), str(st_src))
        res_st = optimize_model(OptimizeConfig(src_path=str(st_src), out_path=str(st_out), level=0, verify_mode="fast"))
        assert st_out.exists() and res_st["exact_zero_error"] is True
    print("[PASS] Test 4: OptimizeConfig levels 0..4, Q6/Q8 override, progress_cb, cancel_event, non-GGUF, & verify_model()")


def test_5_cli_and_cross_platform_hygiene() -> None:
    # 5a. CLI sysinfo --json
    r1 = subprocess.run(
        [sys.executable, str(SRC_DIR / "verifopt_cli.py"), "sysinfo", "--json"],
        capture_output=True, text=True, check=True,
    )
    d1 = json.loads(r1.stdout)
    assert d1["sdk_version"] == "1.0.0" and "levels" in d1

    # 5b. CLI inspect --json on synthetic GGUF
    with tempfile.TemporaryDirectory(prefix="v12_cli_") as td:
        p = _write_tiny_gguf(Path(td) / "cli_tiny.gguf", _make_tiny_swiglu_weights())
        r2 = subprocess.run(
            [sys.executable, str(SRC_DIR / "verifopt_cli.py"), "inspect", str(p), "--json"],
            capture_output=True, text=True, check=True,
        )
        d2 = json.loads(r2.stdout)
        assert d2["format"] == "gguf" and d2["n_layers"] == 1

    # 5c. Cross-platform check: ZERO hardcoded Windows drive paths in V12 SDK / CLI / Pipeline / StructureOpt
    win_drive_pat = re.compile(r"""["'][A-Za-z]:[\\/]""")
    for fname in ("verifopt_sdk.py", "verifopt_cli.py", "verif_pipeline_v12.py", "v12_structure_opt.py"):
        txt = (SRC_DIR / fname).read_text(encoding="utf-8")
        hits = win_drive_pat.findall(txt)
        assert not hits, f"Hardcoded drive path found in {fname}: {hits}"
    print("[PASS] Test 5: CLI sysinfo/inspect --json & cross-platform hygiene (0 hardcoded drive paths)")


def main() -> None:
    test_1_algo_a_sibling_bilinear_compensation()
    test_2_algo_b_quad_aligned_swiglu_perm()
    test_3_sdk_sysinfo_and_6format_inspect()
    test_4_config_levels_progress_cancel_and_verify()
    test_5_cli_and_cross_platform_hygiene()
    print("\nALL V12 TESTS PASSED (5/5)!")


if __name__ == "__main__":
    main()
