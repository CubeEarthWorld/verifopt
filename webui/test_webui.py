"""
CPU-only automated test suite for the VerifOpt WebUI (`webui/server.py` + `webui/static/`).

Run (zero GPU):
    CUDA_VISIBLE_DEVICES="" pytest -v webui/test_webui.py
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# Guarantee zero GPU allocation during WebUI tests.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file as st_save_file

WEBUI_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEBUI_DIR.parent
if str(WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(WEBUI_DIR))

import server  # noqa: E402


@pytest.fixture()
def client() -> TestClient:
    return TestClient(server.app, base_url="http://127.0.0.1")


def _tiny_llama_tensors() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    h, inter, v = 32, 64, 128
    return {
        "model.embed_tokens.weight": rng.standard_normal((v, h)).astype(np.float16),
        "model.layers.0.input_layernorm.weight": np.ones((h,), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((h, h)).astype(np.float16),
        "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((h, h)).astype(np.float16),
        "model.layers.0.self_attn.v_proj.weight": rng.standard_normal((h, h)).astype(np.float16),
        "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((h, h)).astype(np.float16),
        "model.layers.0.post_attention_layernorm.weight": np.ones((h,), dtype=np.float32),
        "model.layers.0.mlp.gate_proj.weight": rng.standard_normal((inter, h)).astype(np.float16),
        "model.layers.0.mlp.up_proj.weight": rng.standard_normal((inter, h)).astype(np.float16),
        "model.layers.0.mlp.down_proj.weight": rng.standard_normal((h, inter)).astype(np.float16),
        "model.norm.weight": np.ones((h,), dtype=np.float32),
        "lm_head.weight": rng.standard_normal((v, h)).astype(np.float16),
    }


def _make_synthetic_safetensors(tmp_path: Path) -> Path:
    p = tmp_path / "tiny_model.safetensors"
    st_save_file(_tiny_llama_tensors(), str(p))
    return p


def _make_synthetic_sharded_safetensors(tmp_path: Path) -> Path:
    d = tmp_path / "tiny_sharded_model"
    d.mkdir()
    tensors = _tiny_llama_tensors()
    keys = list(tensors.keys())
    half = len(keys) // 2
    s1 = {k: tensors[k] for k in keys[:half]}
    s2 = {k: tensors[k] for k in keys[half:]}
    st_save_file(s1, str(d / "model-00001-of-00002.safetensors"))
    st_save_file(s2, str(d / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    (d / "config.json").write_text(
        json.dumps({"model_type": "llama", "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4}),
        encoding="utf-8",
    )
    return d


def _make_synthetic_mlx(tmp_path: Path) -> Path:
    d = tmp_path / "tiny_mlx_4bit"
    d.mkdir()
    # MLX 4-bit group_size=64: 8 nibbles packed into one uint32 -> (out, in // 8)
    out_dim, in_dim = 64, 64
    tensors = {
        "model.embed_tokens.weight": np.ones((128, 64), dtype=np.float16),
        "model.layers.0.input_layernorm.weight": np.ones((64,), dtype=np.float32),
        "model.layers.0.mlp.gate_proj.weight": np.zeros((out_dim, in_dim // 8), dtype=np.uint32),
        "model.layers.0.mlp.gate_proj.scales": np.ones((out_dim, in_dim // 64), dtype=np.float16),
        "model.layers.0.mlp.gate_proj.biases": np.zeros((out_dim, in_dim // 64), dtype=np.float16),
        "model.layers.0.mlp.up_proj.weight": np.zeros((out_dim, in_dim // 8), dtype=np.uint32),
        "model.layers.0.mlp.up_proj.scales": np.ones((out_dim, in_dim // 64), dtype=np.float16),
        "model.layers.0.mlp.up_proj.biases": np.zeros((out_dim, in_dim // 64), dtype=np.float16),
        "model.layers.0.mlp.down_proj.weight": np.zeros((out_dim, in_dim // 8), dtype=np.uint32),
        "model.layers.0.mlp.down_proj.scales": np.ones((out_dim, in_dim // 64), dtype=np.float16),
        "model.layers.0.mlp.down_proj.biases": np.zeros((out_dim, in_dim // 64), dtype=np.float16),
        "model.norm.weight": np.ones((64,), dtype=np.float32),
    }
    st_save_file(tensors, str(d / "model.safetensors"))
    (d / "config.json").write_text(
        json.dumps({"model_type": "llama", "quantization": {"bits": 4, "group_size": 64}}),
        encoding="utf-8",
    )
    return d


def _make_synthetic_npz(tmp_path: Path) -> Path:
    p = tmp_path / "tiny_model.npz"
    np.savez(p, **_tiny_llama_tensors())
    return p


# ---------------------------------------------------------------------------
# 1. Static pages, assets, health & HostGuard
# ---------------------------------------------------------------------------
def test_static_and_health(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "VerifOpt" in r.text
    assert "/static/app.js" in r.text

    for asset, mime in (
        ("/static/styles.css", "text/css"),
        ("/static/i18n.js", "javascript"),
        ("/static/api.js", "javascript"),
        ("/static/app.js", "javascript"),
    ):
        ar = client.get(asset)
        assert ar.status_code == 200, asset
        assert mime in ar.headers["content-type"].lower()
        assert len(ar.text) > 100

    hr = client.get("/api/health")
    assert hr.status_code == 200
    assert hr.json()["status"] == "ok"
    assert hr.json()["adopted_version"] == server.VERIFOPT_ADOPTED_VERSION


def test_host_guard_blocks_foreign_host() -> None:
    foreign = TestClient(server.app, base_url="http://evil.example")
    r = foreign.get("/api/health")
    assert r.status_code == 403
    assert r.json()["detail"]["code"] == "host_not_allowed"


# ---------------------------------------------------------------------------
# 2. System info
# ---------------------------------------------------------------------------
def test_sysinfo(client: TestClient) -> None:
    r = client.get("/api/sysinfo")
    assert r.status_code == 200
    data = r.json()
    assert data["product_name"] == "VerifOpt"
    assert data["sdk_version"] == "1.0.0"
    assert data["adopted_version"] == server.VERIFOPT_ADOPTED_VERSION
    assert len(data["levels"]) == 5
    assert [lv["level"] for lv in data["levels"]] == [0, 1, 2, 3, 4]
    assert data["why3"]["total_valid"] == 2057
    assert data["why3"]["axioms"] == 0
    assert set(data["supported_modalities"]) == {"llm", "diffusion_image", "diffusion_lm", "gaussian_splat_3d"}
    assert set(data["supported_formats"]) >= {
        "gguf", "safetensors", "safetensors_sharded", "mlx", "pytorch", "npz",
        "diffusers_pipeline", "diffusion_lm", "ply_3dgs", "vgs",
    }
    assert "os" in data and "gpu" in data and "cuda_fused" in data and "rust_verifier" in data


# ---------------------------------------------------------------------------
# 3. Cross-platform directory browser
# ---------------------------------------------------------------------------
def test_browse_models_roots_and_errors(client: TestClient, tmp_path: Path) -> None:
    # Default models/ directory
    r = client.get("/api/browse")
    assert r.status_code == 200
    data = r.json()
    assert data["current_path"]
    assert isinstance(data["entries"], list)
    assert len(data["roots"]) >= 1

    # Roots listing
    rr = client.get("/api/browse", params={"path": "__roots__"})
    assert rr.status_code == 200
    assert rr.json()["current_path"] == "__roots__"
    assert len(rr.json()["entries"]) >= 1

    # Synthetic sharded Safetensors + MLX dir detection
    _make_synthetic_sharded_safetensors(tmp_path)
    _make_synthetic_mlx(tmp_path)
    _make_synthetic_npz(tmp_path)
    tr = client.get("/api/browse", params={"path": str(tmp_path), "filter": "models"})
    assert tr.status_code == 200
    by_name = {e["name"]: e for e in tr.json()["entries"]}
    assert by_name["tiny_sharded_model"]["is_model_dir"] is True
    assert by_name["tiny_sharded_model"]["model_kind"] == "safetensors_sharded"
    assert by_name["tiny_mlx_4bit"]["is_model_dir"] is True
    assert by_name["tiny_mlx_4bit"]["model_kind"] == "mlx"
    assert by_name["tiny_model.npz"]["is_model"] is True
    assert by_name["tiny_model.npz"]["model_kind"] == "npz"

    # Error handling (never 500)
    assert client.get("/api/browse", params={"path": str(tmp_path / "does_not_exist")}).status_code == 404
    assert client.get("/api/browse", params={"path": str(tmp_path / "tiny_model.npz")}).status_code == 400
    assert client.get("/api/browse", params={"filter": "bogus"}).status_code == 400


# ---------------------------------------------------------------------------
# 4. Universal auto-detection (real GGUFs + synthetic Safetensors/MLX/NPZ)
# ---------------------------------------------------------------------------
def test_inspect_real_ggufs(client: TestClient) -> None:
    targets = [
        REPO_ROOT / "models" / "LFM3-1.7B-Q4_K_M.gguf",
        REPO_ROOT / "models" / "lfm2" / "LFM2-2.6B-Exp-Unsloth-Q4_K_M.gguf",
    ]
    for model_path in targets:
        if not model_path.exists():
            pytest.skip(f"Model not present: {model_path}")
        r = client.post("/api/inspect", json={"path": str(model_path)})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["format"] == "gguf"
        assert d["is_quantized"] is True
        assert d["composable_mode"] is True
        assert d["recommended_level"] == 0
        assert d["n_layers"] > 0
        assert d["param_count"] > 0
        assert set(d["level_estimates"].keys()) == {"0", "1", "2", "3", "4"}
        assert d["level_estimates"]["0"]["effective_strategy"] == "preserve_codes_denoise"
        assert set(d["recommended_output_paths"].keys()) == {"0", "1", "2", "3", "4"}


def test_inspect_real_multimodal_targets(client: TestClient) -> None:
    # 1. Real Diffusion Image pipeline (sd-turbo)
    sd_turbo = REPO_ROOT / "models" / "diffusion" / "sd-turbo"
    if sd_turbo.is_dir():
        br = client.get("/api/browse", params={"path": str(sd_turbo.parent), "filter": "models"})
        assert br.status_code == 200
        by_name = {e["name"]: e for e in br.json()["entries"]}
        assert by_name["sd-turbo"]["is_model_dir"] is True
        assert by_name["sd-turbo"]["model_kind"] == "diffusers_pipeline"

        ir = client.post("/api/inspect", json={"path": str(sd_turbo)})
        assert ir.status_code == 200, ir.text
        d = ir.json()
        assert d["modality"] == "diffusion_image"
        assert d["format"] == "diffusers_pipeline"
        assert "unet" in d["modality_detail"]["component_names"]
        assert d["modality_detail"]["vae_protected"] is True
        assert d["level_estimates"]["0"]["effective_strategy"] == "diff_lossless"

    # 2. Real Diffusion LM (basil-1b)
    basil = REPO_ROOT / "models" / "diffusion" / "basil-1b"
    if basil.is_dir():
        br = client.get("/api/browse", params={"path": str(basil.parent), "filter": "models"})
        assert br.status_code == 200
        by_name = {e["name"]: e for e in br.json()["entries"]}
        assert by_name["basil-1b"]["is_model_dir"] is True
        assert by_name["basil-1b"]["model_kind"] == "diffusion_lm"

        ir = client.post("/api/inspect", json={"path": str(basil)})
        assert ir.status_code == 200, ir.text
        d = ir.json()
        assert d["modality"] == "diffusion_lm"
        assert d["format"] == "diffusion_lm"
        assert len(d["modality_detail"]["loop_layers"]) > 0
        assert d["modality_detail"]["loop_inference_loops"] >= 2

    # 3. Real 3DGS benchmark scene (.ply)
    gs_ply = REPO_ROOT / "models" / "3dgs" / "verifopt_bench_scene.ply"
    if gs_ply.is_file():
        br = client.get("/api/browse", params={"path": str(gs_ply.parent), "filter": "models"})
        assert br.status_code == 200
        by_name = {e["name"]: e for e in br.json()["entries"]}
        assert by_name["verifopt_bench_scene.ply"]["is_model"] is True
        assert by_name["verifopt_bench_scene.ply"]["model_kind"] == "ply_3dgs"

        ir = client.post("/api/inspect", json={"path": str(gs_ply)})
        assert ir.status_code == 200, ir.text
        d = ir.json()
        assert d["modality"] == "gaussian_splat_3d"
        assert d["format"] == "ply_3dgs"
        assert d["modality_detail"]["n_gaussians"] == 100_000
        assert d["modality_detail"]["sh_degree"] == 3
        assert d["level_estimates"]["0"]["effective_strategy"] == "gs_lossless"
        assert d["recommended_output_paths"]["0"].endswith(".ply")
        assert d["recommended_output_paths"]["2"].endswith(".vgs")


def test_inspect_synthetic_formats_and_errors(client: TestClient, tmp_path: Path) -> None:
    st_file = _make_synthetic_safetensors(tmp_path)
    st_dir = _make_synthetic_sharded_safetensors(tmp_path)
    mlx_dir = _make_synthetic_mlx(tmp_path)
    npz_file = _make_synthetic_npz(tmp_path)

    for path, exp_fmt, exp_quant in (
        (st_file, "safetensors", False),
        (st_dir, "safetensors_sharded", False),
        (mlx_dir, "mlx", True),
        (npz_file, "npz", False),
    ):
        r = client.post("/api/inspect", json={"path": str(path)})
        assert r.status_code == 200, f"{path}: {r.text}"
        d = r.json()
        assert d["format"] == exp_fmt
        assert d["is_quantized"] is exp_quant
        assert d["n_tensors"] > 0
        assert set(d["recommended_output_paths"].keys()) == {"0", "1", "2", "3", "4"}

    assert client.post("/api/inspect", json={"path": str(tmp_path / "missing.gguf")}).status_code == 404
    bad = tmp_path / "corrupt.gguf"
    bad.write_bytes(b"NOT_A_GGUF_HEADER")
    assert client.post("/api/inspect", json={"path": str(bad)}).status_code == 400


# ---------------------------------------------------------------------------
# 5. CLI Preview & validation
# ---------------------------------------------------------------------------
def test_preview_cli_levels_and_overrides(client: TestClient) -> None:
    for lv in range(5):
        r = client.post("/api/preview-cli", json={
            "src_path": "models/in.gguf",
            "out_path": f"models/out_l{lv}.gguf",
            "level": lv,
        })
        assert r.status_code == 200, r.text
        d = r.json()
        assert "verifopt_cli.py" in d["command"]
        assert "optimize" in d["args"]
        assert d["effective"]["level"] == lv

    r2 = client.post("/api/preview-cli", json={
        "src_path": "models/in.gguf",
        "out_path": "models/out_custom.gguf",
        "level": 3,
        "storage_mode": "packed",
        "target_bpw": 4.45,
        "calib_mode": "file",
        "calib_file": "calib.txt",
        "enable_vo_cayley": False,
        "enable_block_cayley": True,
        "enable_sibling_comp": True,
        "enable_quad_perm": True,
        "preserve_codes": True,
        "verify_mode": "fast",
        "candidate_qtypes": ["q5_K", "q4_K", "iq4_xs"],
        "n_calib_seqs": 32,
    })
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    for flag in (
        "--level", "--storage-mode", "--target-bpw", "--calib-mode", "--calib-file",
        "--no-vo-cayley", "--enable-block-cayley", "--enable-sibling-comp",
        "--enable-quad-perm", "--preserve-codes", "--verify-mode", "--qtypes",
    ):
        assert flag in d2["args"], f"missing {flag} in {d2['args']}"
    assert "n_calib_seqs=32" in d2["sdk_only"]

    # Validation rejections
    assert client.post("/api/preview-cli", json={
        "src_path": "a.gguf", "out_path": "b.gguf", "target_bpw": 1.5,
    }).status_code == 400
    assert client.post("/api/preview-cli", json={
        "src_path": "a.gguf", "out_path": "b.gguf", "alignment": 100,
    }).status_code == 400
    assert client.post("/api/preview-cli", json={
        "src_path": "a.gguf", "out_path": "b.gguf", "calib_mode": "file",
    }).status_code == 400


# ---------------------------------------------------------------------------
# 6. Jobs, SSE streaming, certificate download, and cancellation (CPU-only!)
# ---------------------------------------------------------------------------
def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        ev_type = "message"
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                ev_data = line.split(":", 1)[1].strip()
        if ev_data:
            events.append((ev_type, json.loads(ev_data)))
    return events


def test_job_lifecycle_sse_and_certificate(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _make_synthetic_npz(tmp_path)
    out = tmp_path / "tiny_out.npz"

    def fake_optimize(cfg, progress_cb=None, cancel_event=None):
        if progress_cb:
            progress_cb({"stage": "inspect", "stage_label": "Inspect", "pct": 10.0, "elapsed_s": 0.05, "eta_s": 0.4, "message": "Indexing", "metrics": {}})
            progress_cb({"stage": "gauge_v3", "stage_label": "Gauge", "pct": 70.0, "elapsed_s": 0.12, "eta_s": 0.05, "message": "Optimizing", "metrics": {}})
        shutil.copyfile(cfg.src_path, cfg.out_path)
        if progress_cb:
            progress_cb({"stage": "done", "stage_label": "Complete", "pct": 100.0, "elapsed_s": 0.18, "eta_s": 0.0, "message": "Done", "metrics": {}})
        return {
            "version": "VerifOpt v1.0.0 (Level 0 lossless)",
            "modality": "llm",
            "level": 0,
            "level_name": "lossless",
            "output_mib": 0.05,
            "achieved_bpw": 16.0,
            "exact_zero_error": True,
            "total_elapsed_s": 0.18,
            "why3_cert_valid": True,
            "certificate": {"why3_valid_vcs": server.WHY3_TOTAL_VALID, "why3_axioms": 0},
        }

    monkeypatch.setattr(server, "optimize_model", fake_optimize)

    # Reject same path & missing path
    assert client.post("/api/jobs", json={"src_path": str(src), "out_path": str(src), "level": 0}).status_code == 400
    assert client.post("/api/jobs", json={"src_path": str(tmp_path / "nope.npz"), "out_path": str(out), "level": 0}).status_code == 404

    r = client.post("/api/jobs", json={"src_path": str(src), "out_path": str(out), "level": 0})
    assert r.status_code == 201, r.text
    job_id = r.json()["job_id"]

    # Stream SSE until terminal complete event
    with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw = "".join(resp.iter_text())
    events = _parse_sse(raw)
    ev_types = [t for t, _ in events]
    assert "progress" in ev_types
    assert ev_types[-1] == "complete"

    # Detail + list + downloadable certificate
    detail = client.get(f"/api/jobs/{job_id}").json()
    assert detail["status"] == "succeeded"
    assert detail["result"]["exact_zero_error"] is True
    assert any(j["job_id"] == job_id for j in client.get("/api/jobs").json())

    cert_resp = client.get(f"/api/jobs/{job_id}/certificate")
    assert cert_resp.status_code == 200
    assert "attachment" in cert_resp.headers["content-disposition"]
    cert_json = cert_resp.json()
    assert cert_json["job_id"] == job_id
    assert cert_json["result"]["certificate"]["why3_valid_vcs"] == server.WHY3_TOTAL_VALID


def test_job_cooperative_cancel(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _make_synthetic_npz(tmp_path)
    out = tmp_path / "cancel_out.npz"
    started = threading.Event()

    def cancellable_optimize(cfg, progress_cb=None, cancel_event=None):
        started.set()
        if progress_cb:
            progress_cb({"stage": "calib", "stage_label": "Calib", "pct": 15.0, "elapsed_s": 0.05, "eta_s": 2.0, "message": "Running", "metrics": {}})
        for _ in range(100):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Cancelled by user")
            time.sleep(0.02)
        return {"output_mib": 0.0}

    monkeypatch.setattr(server, "optimize_model", cancellable_optimize)

    r = client.post("/api/jobs", json={"src_path": str(src), "out_path": str(out), "level": 2})
    assert r.status_code == 201
    job_id = r.json()["job_id"]
    assert started.wait(timeout=3.0)

    cr = client.post(f"/api/jobs/{job_id}/cancel")
    assert cr.status_code == 200
    assert cr.json()["cancel_requested"] is True

    with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        raw = "".join(resp.iter_text())
    events = _parse_sse(raw)
    assert events[-1][0] == "cancelled"
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "cancelled"
    assert client.get(f"/api/jobs/{job_id}/certificate").status_code == 409


# ---------------------------------------------------------------------------
# 7. Standalone verification endpoint
# ---------------------------------------------------------------------------
def test_verify_endpoint(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.post("/api/verify", json={
        "src_path": str(tmp_path / "missing_src.gguf"),
        "dst_path": str(tmp_path / "missing_dst.gguf"),
        "mode": "auto",
    }).status_code == 404

    src = _make_synthetic_npz(tmp_path)
    dst = tmp_path / "dst.npz"
    shutil.copyfile(src, dst)

    assert client.post("/api/verify", json={
        "src_path": str(src),
        "dst_path": str(dst),
        "mode": "invalid-mode",
    }).status_code == 400

    monkeypatch.setattr(server, "verify_model", lambda *a, **kw: {
        "ok": True,
        "mode": "disk-exact",
        "src": str(src),
        "dst": str(dst),
        "checker_path": "tools/verif_checker",
        "layout_audit": {"layout_ok": True, "n_tensors": 12},
        "rust_certificate": {
            "global_ok": True,
            "verify_ms": 12.4,
            "src_merkle_sha256": "a" * 64,
            "dst_merkle_sha256": "b" * 64,
        },
    })
    ok = client.post("/api/verify", json={"src_path": str(src), "dst_path": str(dst), "mode": "auto"})
    assert ok.status_code == 200
    assert ok.json()["ok"] is True
    assert ok.json()["rust_certificate"]["global_ok"] is True


# ---------------------------------------------------------------------------
# 8. Static cross-platform, syntax, and bilingual i18n parity audit
# ---------------------------------------------------------------------------
def test_cross_platform_and_i18n_audit() -> None:
    # 1. Linux launcher strictly LF (no CRLF)
    sh_bytes = (WEBUI_DIR / "start_webui.sh").read_bytes()
    assert b"\r" not in sh_bytes, "webui/start_webui.sh must use LF-only line endings"
    assert sh_bytes.startswith(b"#!/usr/bin/env bash\n")

    # 2. Windows launcher exists
    assert (WEBUI_DIR / "start_webui.ps1").is_file()

    # 3. Zero hardcoded Windows drive paths in runtime code
    drive_pat = re.compile(r"""['"][A-Za-z]:\\""")
    for p in (
        WEBUI_DIR / "server.py",
        WEBUI_DIR / "start_webui.ps1",
        WEBUI_DIR / "start_webui.sh",
        *(WEBUI_DIR / "static").glob("*"),
    ):
        txt = p.read_text(encoding="utf-8")
        assert not drive_pat.search(txt), f"Hardcoded Windows drive path found in {p}"
        assert "C:\\Users" not in txt and "C:/Users" not in txt, f"Hardcoded user path in {p}"

    # 3b. Zero user-facing V12 / V12 Capstone / _v12_ labels in UI assets & server metadata
    forbidden = re.compile(r"\bV1[0-3]\b|V12 Capstone|_v12_", re.IGNORECASE)
    assert not forbidden.search(server.VERIFOPT_ADOPTED_VERSION)
    assert not forbidden.search(server.VERIFOPT_ADOPTED_LABEL)
    for p in (
        WEBUI_DIR / "static" / "index.html",
        WEBUI_DIR / "static" / "i18n.js",
        WEBUI_DIR / "README.md",
        WEBUI_DIR / "DESIGN.md",
    ):
        txt = p.read_text(encoding="utf-8")
        assert not forbidden.search(txt), f"Forbidden dev-round label in {p}: {forbidden.findall(txt)}"

    # 4. JS syntax check + strict 4-way (JA/EN/ZH/KO) i18n parity & placeholder audit via Node
    node = shutil.which("node")
    if node:
        for js in ("i18n.js", "api.js", "app.js"):
            r = subprocess.run([node, "--check", str(WEBUI_DIR / "static" / js)], capture_output=True, text=True)
            assert r.returncode == 0, f"node --check failed on {js}: {r.stderr}"

        check_script = (
            "import fs from 'node:fs';"
            "import { pathToFileURL } from 'node:url';"
            "const mod = await import(pathToFileURL(process.argv[1]).href);"
            "const langs = ['ja', 'en', 'zh', 'ko'];"
            "const supported = mod.SUPPORTED_LANGS || [];"
            "const supportedOk = langs.every(l => supported.includes(l)) && supported.length === langs.length;"
            "const sets = Object.fromEntries(langs.map(l => [l, new Set(Object.keys(mod.DICT[l] || {}))]));"
            "const base = sets.ja;"
            "const counts = Object.fromEntries(langs.map(l => [l, sets[l].size]));"
            "const diff = {};"
            "const emptyVals = [];"
            "const placeholderMismatches = [];"
            "const phOf = s => [...String(s).matchAll(/\\{[a-zA-Z0-9_]+\\}/g)].map(m => m[0]).sort().join(',');"
            "for (const l of langs) {"
            "  const missing = [...base].filter(k => !sets[l].has(k));"
            "  const extra = [...sets[l]].filter(k => !base.has(k));"
            "  if (missing.length || extra.length) diff[l] = { missing, extra };"
            "  for (const [k, v] of Object.entries(mod.DICT[l] || {})) {"
            "    if (typeof v !== 'string' || v.trim().length === 0) emptyVals.push(`${l}:${k}`);"
            "    if (l !== 'ja' && base.has(k) && phOf(v) !== phOf(mod.DICT.ja[k])) {"
            "      placeholderMismatches.push({ lang: l, key: k, ja: phOf(mod.DICT.ja[k]), got: phOf(v) });"
            "    }"
            "  }"
            "}"
            "const html = fs.readFileSync(process.argv[2], 'utf8');"
            "const app = fs.readFileSync(process.argv[3], 'utf8');"
            "const htmlKeys = [...html.matchAll(/data-i18n(?:-[a-z-]+)?=\"([^\"]+)\"/g)].map(m => m[1]);"
            "const appKeys = [...app.matchAll(/\\bt\\(\"([a-z0-9._-]+)\"/g)].map(m => m[1]);"
            "const missingHtml = [...new Set(htmlKeys)].filter(k => langs.some(l => !sets[l].has(k)));"
            "const missingApp = [...new Set(appKeys)].filter(k => langs.some(l => !sets[l].has(k)));"
            "console.log(JSON.stringify({supportedOk, counts, diff, emptyVals, placeholderMismatches, missingHtml, missingApp}));"
            "if (!supportedOk || Object.keys(diff).length || emptyVals.length || placeholderMismatches.length || missingHtml.length || missingApp.length) process.exit(1);"
        )
        ir = subprocess.run(
            [
                node, "--input-type=module", "-e", check_script,
                str(WEBUI_DIR / "static" / "i18n.js"),
                str(WEBUI_DIR / "static" / "index.html"),
                str(WEBUI_DIR / "static" / "app.js"),
            ],
            capture_output=True,
            text=True,
        )
        assert ir.returncode == 0, f"i18n audit failed: stdout={ir.stdout} stderr={ir.stderr}"
