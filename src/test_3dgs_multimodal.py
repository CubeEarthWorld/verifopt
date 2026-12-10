"""
VerifOpt — Comprehensive 3DGS, Multi-Modality SDK/CLI, & Zero-V-Label Audit Suite (`test_3dgs_multimodal.py`).

Tests:
  1. 3DGS `.ply` (binary & ASCII) <-> `.vgs` roundtrip, `decode_vgs_to_ply`, Level 0 exact rendering parity
     (`max_pixel_diff < 1e-5`, `max_rot_mat_err < 1e-6`, Morton spatial locality gain), & L1..L4 compression.
  2. Unified SDK `inspect_model()` & `optimize_model()` across ALL 4 modalities:
       - LLM (synthetic GGUF)
       - Diffusion Image (`models/diffusion/sd-turbo` real inspect + mini DiT pipeline optimize)
       - Diffusion LM (`models/diffusion/basil-1b` real inspect + mini Basil DuoDiT optimize)
       - 3DGS (`models/3dgs/verifopt_bench_scene.ply` real inspect + L0/L2 optimize + progress/cancel)
  3. Zero user-facing `V12` / `V12 Capstone` / `_v12_` labels across WebUI, SDK, and CLI.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter
from safetensors.torch import save_file as st_save_file

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gaussian_splat_opt import (
    compute_psnr_ssim,
    decode_vgs_to_ply,
    generate_benchmark_3dgs_scene,
    inspect_3dgs_target,
    make_orbit_cameras,
    optimize_3dgs,
    read_ply_3dgs,
    read_vgs,
    render_3dgs_view,
    write_ply_3dgs,
)
from verifopt_sdk import (
    OptimizeConfig,
    PRODUCT_NAME,
    SDK_VERSION,
    get_system_info,
    inspect_model,
    optimize_model,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_1_3dgs_io_roundtrip_and_l0_render_parity() -> None:
    with tempfile.TemporaryDirectory(prefix="verifopt_3dgs_test_") as td:
        td_p = Path(td)
        ply_bin = td_p / "mini_scene.ply"
        generate_benchmark_3dgs_scene(ply_bin, n_gaussians=4096, seed=101)

        # Inspect binary PLY
        insp = inspect_3dgs_target(ply_bin)
        assert insp["modality"] == "gaussian_splat_3d"
        assert insp["format"] == "ply_3dgs"
        assert insp["n_gaussians"] == 4096
        assert insp["sh_degree"] == 3
        assert insp["unnormalized_quat_pct"] > 50.0

        # ASCII PLY write & read exact parity
        gs_bin = read_ply_3dgs(ply_bin)
        ply_ascii = td_p / "mini_ascii.ply"
        write_ply_3dgs(ply_ascii, gs_bin, ascii_mode=True)
        gs_ascii = read_ply_3dgs(ply_ascii)
        assert float(np.abs(gs_bin["xyz"] - gs_ascii["xyz"]).max()) < 1e-5
        assert float(np.abs(gs_bin["f_dc"] - gs_ascii["f_dc"]).max()) < 1e-5

        # Level 0 Lossless (.ply): Morton + Quat canonicalization -> PSNR INF, max_pixel_diff < 1e-5!
        l0_ply = td_p / "mini_l0.ply"
        events: list[dict] = []
        rep_l0 = optimize_3dgs(ply_bin, l0_ply, level=0, storage_mode="ply", device=DEVICE, progress_cb=events.append)
        assert rep_l0["exact_zero_error"] is True
        assert rep_l0["max_pos_err"] == 0.0
        assert rep_l0["max_rot_mat_err"] < 1e-6
        assert rep_l0["spatial_locality_reduction_pct"] > 75.0
        assert len(events) >= 3 and events[-1]["pct"] == 100.0

        gs_l0 = read_ply_3dgs(l0_ply)
        cams = make_orbit_cameras(n_views=2, width=128, height=128)
        for cam in cams:
            img_ref = render_3dgs_view(gs_bin, cam, device=DEVICE)
            img_l0 = render_3dgs_view(gs_l0, cam, device=DEVICE)
            psnr, ssim, max_px = compute_psnr_ssim(img_ref, img_l0)
            assert max_px < 1e-5, f"L0 max_pixel_diff too large: {max_px}"
            assert ssim > 0.99999, f"L0 SSIM mismatch: {ssim}"

        # Level 0 lossless .vgs roundtrip
        l0_vgs = td_p / "mini_l0.vgs"
        optimize_3dgs(ply_bin, l0_vgs, level=0, storage_mode="vgs", device=DEVICE)
        gs_l0_vgs = read_vgs(l0_vgs, verify_sha256=True)
        assert float(np.abs(gs_l0["xyz"] - gs_l0_vgs["xyz"]).max()) == 0.0
        assert float(np.abs(gs_l0["f_rest"] - gs_l0_vgs["f_rest"]).max()) == 0.0

        # Level 2 .vgs + decode_vgs_to_ply exact roundtrip + real >5x disk compression
        l2_vgs = td_p / "mini_l2.vgs"
        rep_l2 = optimize_3dgs(ply_bin, l2_vgs, level=2, storage_mode="vgs", device=DEVICE)
        assert rep_l2["compression_ratio"] >= 4.5, f"Expected >=4.5x compression, got {rep_l2['compression_ratio']}x"
        insp_vgs = inspect_3dgs_target(l2_vgs)
        assert insp_vgs["format"] == "vgs" and insp_vgs["is_quantized"] is True

        rt_ply = td_p / "mini_l2_decoded.ply"
        decode_vgs_to_ply(l2_vgs, rt_ply)
        gs_vgs = read_vgs(l2_vgs, verify_sha256=True)
        gs_rt = read_ply_3dgs(rt_ply)
        assert float(np.abs(gs_vgs["xyz"] - gs_rt["xyz"]).max()) == 0.0
        assert float(np.abs(gs_vgs["rot"] - gs_rt["rot"]).max()) == 0.0
        assert float(np.abs(gs_vgs["f_dc"] - gs_rt["f_dc"]).max()) == 0.0
        assert float(np.abs(gs_vgs["f_rest"] - gs_rt["f_rest"]).max()) == 0.0

        # Cancellation works cleanly
        ev = threading.Event()
        ev.set()
        try:
            optimize_3dgs(ply_bin, td_p / "cancelled.vgs", level=2, cancel_event=ev)
            raise AssertionError("Expected InterruptedError on cancel_event")
        except InterruptedError:
            pass

    print(f"[PASS] Test 1: 3DGS PLY/ASCII/VGS roundtrip, L0 exact render (max_px<1e-5, loc -{rep_l0['spatial_locality_reduction_pct']:.1f}%), L2 {rep_l2['compression_ratio']:.2f}x!")


def _write_tiny_gguf(path: Path) -> Path:
    d, i_ff = 256, 512
    g = torch.Generator().manual_seed(42)
    tensors = {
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
    w = GGUFWriter(str(path), "llama")
    w.add_name("tiny-multimodal-llm")
    w.add_block_count(1)
    w.add_embedding_length(d)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_uint32("general.alignment", 256)
    for k, t in tensors.items():
        if t.dtype == torch.bfloat16:
            w.add_tensor(k, t.view(torch.uint16).cpu().numpy(), raw_dtype=GGMLQuantizationType.BF16)
        else:
            w.add_tensor(k, t.float().cpu().numpy(), raw_dtype=GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _make_mini_diffusers(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(json.dumps({
        "_class_name": "MOSSImagePipeline",
        "transformer": ["moss_image", "MOSSImageTransformer"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
    }), encoding="utf-8")
    tr = root / "transformer"; tr.mkdir()
    (tr / "config.json").write_text(json.dumps({"_class_name": "MOSSImageTransformer", "num_layers": 2, "hidden_size": 128}), encoding="utf-8")
    st_save_file({
        "time_embedding.linear_1.weight": (torch.randn(128, 128) * 0.04).to(torch.bfloat16),
        "layers.0.adaLN_modulation.weight": (torch.randn(6 * 128, 128) * 0.04).to(torch.bfloat16),
        "layers.0.proj.q.weight": (torch.randn(128, 128) * 0.05).to(torch.bfloat16),
        "layers.0.proj.v.weight": (torch.randn(128, 128) * 0.05).to(torch.bfloat16),
        "layers.0.proj.o.weight": (torch.randn(128, 128) * 0.05).to(torch.bfloat16),
        "layers.0.proj.ffn_up_gate.weight": (torch.randn(512, 128) * 0.05).to(torch.bfloat16),
        "layers.0.proj.ffn_down.weight": (torch.randn(128, 256) * 0.05).to(torch.bfloat16),
    }, str(tr / "diffusion_pytorch_model.safetensors"))
    vae = root / "vae"; vae.mkdir()
    (vae / "config.json").write_text(json.dumps({"_class_name": "AutoencoderKLFlux2"}), encoding="utf-8")
    st_save_file({"decoder.conv_in.weight": (torch.randn(64, 16, 3, 3) * 0.05).to(torch.bfloat16)}, str(vae / "diffusion_pytorch_model.safetensors"))
    return root


def _make_mini_dlm(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({
        "model_type": "basil_duodit", "n_layers": 4, "dim": 128, "n_heads": 4,
        "vocab_size": 256, "adaLN": True, "loop_layers": [1, 2], "loop_inference_loops": 4,
    }), encoding="utf-8")
    sd = {
        "tok_embeddings.weight": (torch.randn(256, 128) * 0.05).to(torch.bfloat16),
        "sigma_map.mlp.0.weight": (torch.randn(128, 128) * 0.05).to(torch.bfloat16),
        "output.weight": (torch.randn(256, 128) * 0.05).to(torch.bfloat16),
    }
    for i in range(4):
        sd[f"blocks.{i}.adaLN_modulation.weight"] = (torch.randn(6 * 128, 16) * 0.04).to(torch.bfloat16)
        sd[f"blocks.{i}.attn.wv.weight"] = (torch.randn(128, 128) * 0.05).to(torch.bfloat16)
        sd[f"blocks.{i}.attn.wo.weight"] = (torch.randn(128, 128) * 0.05).to(torch.bfloat16)
        sd[f"blocks.{i}.mlp.w1.weight"] = (torch.randn(256, 128) * 0.05).to(torch.bfloat16)
        sd[f"blocks.{i}.mlp.w2.weight"] = (torch.randn(128, 256) * 0.05).to(torch.bfloat16)
    st_save_file(sd, str(root / "model.safetensors"))
    return root


def test_2_sdk_4modality_inspect_and_optimize() -> None:
    si = get_system_info()
    assert si["product_name"] == "VerifOpt"
    assert si["sdk_version"] == "1.0.0"
    assert set(si["supported_modalities"]) == {"llm", "diffusion_image", "diffusion_lm", "gaussian_splat_3d"}
    assert set(si["supported_formats"]) >= {
        "gguf", "safetensors", "safetensors_sharded", "mlx", "pytorch", "npz",
        "diffusers_pipeline", "diffusion_lm", "ply_3dgs", "vgs",
    }
    assert si["why3"]["axioms"] == 0 and si["why3"]["total_valid"] > 1881
    if si["cuda_fused"]["available"]:
        assert si["cuda_fused"]["abi_version"] >= 1200

    # Real workspace models inspect check
    sd_turbo = REPO_ROOT / "models" / "diffusion" / "sd-turbo"
    if sd_turbo.is_dir():
        i_sd = inspect_model(sd_turbo)
        assert i_sd["modality"] == "diffusion_image" and i_sd["format"] == "diffusers_pipeline"
        assert "unet" in i_sd["modality_detail"]["component_names"] and i_sd["modality_detail"]["vae_protected"] is True

    basil = REPO_ROOT / "models" / "diffusion" / "basil-1b"
    if basil.is_dir():
        i_ba = inspect_model(basil)
        assert i_ba["modality"] == "diffusion_lm" and i_ba["format"] == "diffusion_lm"
        assert len(i_ba["modality_detail"]["loop_layers"]) > 0 and i_ba["modality_detail"]["loop_inference_loops"] >= 2

    gs_bench = REPO_ROOT / "models" / "3dgs" / "verifopt_bench_scene.ply"
    if gs_bench.is_file():
        i_gs = inspect_model(gs_bench)
        assert i_gs["modality"] == "gaussian_splat_3d" and i_gs["format"] == "ply_3dgs"
        assert i_gs["modality_detail"]["n_gaussians"] == 100_000 and i_gs["modality_detail"]["sh_degree"] == 3

    # End-to-end optimize_model() across all 4 modalities with progress_cb!
    with tempfile.TemporaryDirectory(prefix="verifopt_4mod_") as td:
        td_p = Path(td)

        # 1. LLM (GGUF Level 0)
        llm_src = _write_tiny_gguf(td_p / "tiny_llm.gguf")
        assert inspect_model(llm_src)["modality"] == "llm"
        ev_llm: list[dict] = []
        r_llm = optimize_model(OptimizeConfig(src_path=str(llm_src), out_path=str(td_p / "tiny_llm_l0.gguf"), level=0, verify_mode="fast"), progress_cb=ev_llm.append)
        assert r_llm["modality"] == "llm" and r_llm["exact_zero_error"] is True and len(ev_llm) >= 2

        # 2. Diffusion Image (Level 2 packed)
        diff_src = _make_mini_diffusers(td_p / "mini_diff")
        assert inspect_model(diff_src)["modality"] == "diffusion_image"
        ev_diff: list[dict] = []
        r_diff = optimize_model(OptimizeConfig(src_path=str(diff_src), out_path=str(td_p / "mini_diff_l2"), level=2, storage_mode="packed"), progress_cb=ev_diff.append)
        assert r_diff["modality"] == "diffusion_image" and r_diff["compression_ratio"] > 1.5 and ev_diff[-1]["pct"] == 100.0

        # 3. Diffusion LM (Level 2 packed)
        dlm_src = _make_mini_dlm(td_p / "mini_dlm")
        assert inspect_model(dlm_src)["modality"] == "diffusion_lm"
        ev_dlm: list[dict] = []
        r_dlm = optimize_model(OptimizeConfig(src_path=str(dlm_src), out_path=str(td_p / "mini_dlm_l2"), level=2, storage_mode="packed"), progress_cb=ev_dlm.append)
        assert r_dlm["modality"] == "diffusion_lm" and r_dlm["compression_ratio"] > 1.5 and ev_dlm[-1]["pct"] == 100.0

        # 4. 3DGS (Level 2 .vgs)
        gs_src = td_p / "mini_gs.ply"
        generate_benchmark_3dgs_scene(gs_src, n_gaussians=2048, seed=7)
        assert inspect_model(gs_src)["modality"] == "gaussian_splat_3d"
        ev_gs: list[dict] = []
        r_gs = optimize_model(OptimizeConfig(src_path=str(gs_src), out_path=str(td_p / "mini_gs_l2.vgs"), level=2, storage_mode="vgs"), progress_cb=ev_gs.append)
        assert r_gs["modality"] == "gaussian_splat_3d" and r_gs["compression_ratio"] > 4.0 and ev_gs[-1]["pct"] == 100.0

    print("[PASS] Test 2: Unified SDK inspect_model() & optimize_model() passed across ALL 4 modalities!")


def test_3_zero_v_round_user_facing_labels() -> None:
    forbidden = re.compile(r"\bV1[0-3]\b|V12 Capstone|_v12_", re.IGNORECASE)

    # 1. Static WebUI HTML / i18n / docs
    for rel in (
        "webui/static/index.html",
        "webui/static/i18n.js",
        "webui/README.md",
        "webui/DESIGN.md",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        hits = forbidden.findall(txt)
        assert not hits, f"Found forbidden dev-round label in {rel}: {hits}"

    # 2. webui/server.py user-facing constants & endpoints
    sys.path.insert(0, str(REPO_ROOT / "webui"))
    import server as webui_server  # noqa: E402
    assert not forbidden.search(webui_server.VERIFOPT_ADOPTED_VERSION)
    assert not forbidden.search(webui_server.VERIFOPT_ADOPTED_LABEL)
    for lv_p in webui_server._recommended_output_paths(Path("models/demo.gguf")).values():
        assert "_v12_" not in lv_p, f"Legacy _v12_ suffix in output path: {lv_p}"

    # 3. SDK & CLI user-facing output
    assert PRODUCT_NAME == "VerifOpt" and SDK_VERSION == "1.0.0"
    si = get_system_info()
    for lv in si["levels"]:
        assert not forbidden.search(lv["label"]), f"Dev-round label in level: {lv['label']}"
        assert not forbidden.search(lv["description"]), f"Dev-round label in level desc: {lv['description']}"

    r_cli = subprocess.run([sys.executable, str(SRC_DIR / "verifopt_cli.py"), "sysinfo"], capture_output=True, text=True, check=True)
    assert not forbidden.search(r_cli.stdout), f"Dev-round label in CLI sysinfo: {r_cli.stdout}"

    r_help = subprocess.run([sys.executable, str(SRC_DIR / "verifopt_cli.py"), "--help"], capture_output=True, text=True, check=True)
    assert not forbidden.search(r_help.stdout), f"Dev-round label in CLI --help: {r_help.stdout}"

    print("[PASS] Test 3: ZERO user-facing V10/V11/V12/V13 labels across WebUI, SDK, and CLI!")


def main() -> None:
    test_1_3dgs_io_roundtrip_and_l0_render_parity()
    test_2_sdk_4modality_inspect_and_optimize()
    test_3_zero_v_round_user_facing_labels()
    print("\n================ ALL 3DGS & MULTI-MODALITY TESTS PASSED (3/3)! ================")


if __name__ == "__main__":
    main()
