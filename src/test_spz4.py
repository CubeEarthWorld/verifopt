"""
Unit & integration tests for SPZ v4 codec and VerifOpt + SPZ 4 composition (`src/test_spz4.py`).
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from gaussian_splat_opt import (
    _quat_to_rotmat_torch,
    compute_psnr_ssim,
    generate_benchmark_3dgs_scene,
    is_3dgs_file,
    make_orbit_cameras,
    optimize_3dgs,
    read_ply_3dgs,
    render_3dgs_view,
)
from spz4_codec import (
    SPZ4_HEADER_SIZE,
    SPZ4_MAGIC,
    SPZ4_VERSION,
    Spz4PackOptions,
    inspect_spz4,
    is_spz4_file,
    load_spz4,
    save_spz4,
)
from verifopt_sdk import OptimizeConfig, STORAGE_MODES, SUPPORTED_FORMATS, inspect_model, optimize_model


@pytest.fixture(scope="module")
def sample_scene_ply(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("spz4_scene")
    p = d / "mini_scene.ply"
    generate_benchmark_3dgs_scene(p, n_gaussians=2048, seed=1234)
    return p


def test_spz4_header_and_6stream_roundtrip(sample_scene_ply: Path, tmp_path: Path) -> None:
    gs = read_ply_3dgs(sample_scene_ply)
    spz_p = tmp_path / "roundtrip.spz"
    opt = Spz4PackOptions(sh1_bits=5, sh_rest_bits=4, fractional_bits=12, zstd_level=6)
    save_meta = save_spz4(gs, spz_p, options=opt)

    assert spz_p.exists()
    assert is_spz4_file(spz_p)
    assert is_3dgs_file(spz_p)

    # Verify exact 32-byte plaintext NGSP v4 header layout
    raw_hdr = spz_p.read_bytes()[:SPZ4_HEADER_SIZE]
    magic, version, n_pts, sh_deg, frac_bits, flags, n_streams, toc_off, reserved = struct.unpack(
        "<4sII4BI12s", raw_hdr
    )
    assert magic == SPZ4_MAGIC
    assert version == SPZ4_VERSION
    assert n_pts == gs["n_gaussians"]
    assert sh_deg == 3
    assert frac_bits == 12
    assert flags == 0
    assert n_streams == 6
    assert toc_off == 32
    assert reserved == b"\x00" * 12

    # Fast header-only inspect
    ins = inspect_spz4(spz_p)
    assert ins["format"] == "spz4"
    assert ins["n_gaussians"] == gs["n_gaussians"]
    assert ins["num_streams"] == 6
    assert len(ins["streams"]) == 6
    assert save_meta["size_bytes"] == ins["size_bytes"]

    # Full parallel ZSTD decode & accuracy bounds
    dec, _ = load_spz4(spz_p)
    assert dec["n_gaussians"] == gs["n_gaussians"]
    assert dec["sh_degree"] == 3

    pos_err = float(np.abs(dec["xyz"] - gs["xyz"]).max())
    assert pos_err <= (1.0 / (1 << 12)) + 1e-6

    # Quaternion rotation-matrix equivalence (invariant to double-cover sign)
    R_orig = _quat_to_rotmat_torch(torch.from_numpy(gs["rot"]))
    R_dec = _quat_to_rotmat_torch(torch.from_numpy(dec["rot"]))
    rot_err = float((R_orig - R_dec).abs().max().item())
    assert rot_err < 0.015


def test_spz4_sh0_five_streams(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 256
    cloud = {
        "xyz": rng.uniform(-2.0, 2.0, (n, 3)).astype(np.float32),
        "opacity": rng.uniform(-1.0, 3.0, (n, 1)).astype(np.float32),
        "f_dc": rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32),
        "f_rest": np.zeros((n, 0), dtype=np.float32),
        "scale": rng.uniform(-5.0, -1.0, (n, 3)).astype(np.float32),
        "rot": rng.standard_normal((n, 4)).astype(np.float32),
        "sh_degree": 0,
        "n_gaussians": n,
    }
    spz_p = tmp_path / "sh0.spz"
    save_spz4(cloud, spz_p)
    ins = inspect_spz4(spz_p)
    assert ins["sh_degree"] == 0
    assert ins["num_streams"] == 5
    dec, _ = load_spz4(spz_p)
    assert dec["f_rest"].shape == (n, 0)


def test_verifopt_l0_spz4_exact_parity_and_smaller(sample_scene_ply: Path, tmp_path: Path) -> None:
    gs_orig = read_ply_3dgs(sample_scene_ply)
    opt = Spz4PackOptions(sh1_bits=5, sh_rest_bits=4)

    raw_spz = tmp_path / "raw_default.spz"
    save_spz4(gs_orig, raw_spz, options=opt)

    l0_spz = tmp_path / "l0_spz4.spz"
    res_l0 = optimize_3dgs(
        src_path=sample_scene_ply,
        dst_path=l0_spz,
        level=0,
        storage_mode="spz4",
        spz4_options=opt,
        device="cpu",
    )
    assert l0_spz.exists()
    assert res_l0["storage_mode"] == "spz4"
    # Morton sorting must strictly reduce SPZ 4 ZSTD size!
    assert l0_spz.stat().st_size < raw_spz.stat().st_size

    # Verify exact rendered parity between raw SPZ4 and VerifOpt-L0 + SPZ4
    gs_raw, _ = load_spz4(raw_spz)
    gs_l0, _ = load_spz4(l0_spz)
    cam = make_orbit_cameras(n_views=1, width=64, height=64)[0]
    img_raw = render_3dgs_view(gs_raw, cam, device="cpu")
    img_l0 = render_3dgs_view(gs_l0, cam, device="cpu")
    psnr, ssim, max_diff = compute_psnr_ssim(img_raw, img_l0)
    assert ssim > 0.9999
    assert max_diff < 1e-3 or psnr > 60.0


def test_composable_spz_to_verifopt_to_spz_and_sdk(sample_scene_ply: Path, tmp_path: Path) -> None:
    assert "spz4" in SUPPORTED_FORMATS
    assert "spz4" in STORAGE_MODES

    gs_orig = read_ply_3dgs(sample_scene_ply)
    src_spz = tmp_path / "input_spz4.spz"
    save_spz4(gs_orig, src_spz, options=Spz4PackOptions(sh1_bits=5, sh_rest_bits=4))

    # SDK inspect_model on .spz
    info = inspect_model(src_spz)
    assert info["modality"] == "gaussian_splat_3d"
    assert info["format"] == "spz4"
    assert info["modality_detail"]["n_gaussians"] == gs_orig["n_gaussians"]
    assert info["modality_detail"]["sh_degree"] == 3

    # Composable optimization directly on .spz -> .spz via SDK optimize_model
    out_spz = tmp_path / "composed_l2.spz"
    cfg = OptimizeConfig(
        src_path=str(src_spz),
        out_path=str(out_spz),
        level=2,
        storage_mode="spz4",
        use_cuda_fused=False,
    )
    res = optimize_model(cfg)
    assert out_spz.exists()
    assert res["storage_mode"] == "spz4"
    assert out_spz.stat().st_size < src_spz.stat().st_size
    assert is_spz4_file(out_spz)
