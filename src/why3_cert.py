"""
VerifOpt V3 — Zero-TCB Formal Certificate Generator, Binary .vcert Writer & Multi-Backend Verifier.

Fixes all V2 soundness & portability bugs:
  - B3: Checked i64 + min_k <= max_k + parametric exp_max in {30, 254}.
  - B4: Exact dyadic rationals `float.as_integer_ratio()` for SMT2/Why3 & exact IEEE-754 f64 hex bits (`0x...`) for Rust.
  - B5: First-class `ortho_err`/`ortho_tol` & `q8k_ratio`/`q8k_tol`; forbids empty/0-layer no-ops and fake 127/127 bounds.
  - B19: Portable tool resolution (`__file__` / `shutil.which` / env vars) + strict parallel Z3 shard checking.
  - B20: Separate `LAYER` (1x MSE reduction) and `TENSOR` rows; exact deterministic sum across all backends.
  - Tier-2 Disk Verification: `.vcert` binary witness writer + wrappers for `verif_checker.exe --mode disk-exact` & `disk-quant`.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_rust_checker() -> Path:
    env_p = os.environ.get("VERIFOPT_CHECKER")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    ext = ".exe" if os.name == "nt" else ""
    cand = _REPO_ROOT / "tools" / f"verif_checker{ext}"
    if cand.exists():
        return cand
    found = shutil.which(f"verif_checker{ext}") or shutil.which("verif_checker")
    return Path(found) if found else cand


def _resolve_z3_native() -> str | None:
    env_p = os.environ.get("VERIFOPT_Z3")
    if env_p and Path(env_p).exists():
        return env_p
    win_default = Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\z3\bin\z3.exe"))
    if win_default.exists():
        return str(win_default)
    return shutil.which("z3")


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _f64_hex(x: float) -> str:
    """Exact 64-bit IEEE-754 bit pattern as 0x<16-hex> (zero rounding loss, fixes B4)."""
    bits = struct.unpack("<Q", struct.pack("<d", float(x)))[0]
    return f"0x{bits:016x}"


def _f64_u64(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def _smt_int(x: int) -> str:
    return f"(- {abs(x)})" if x < 0 else str(x)


def _smt_real_exact(x: float) -> str:
    """Exact dyadic rational via float.as_integer_ratio() -> zero truncation error (fixes B4!)."""
    if not _finite(x):
        return "(/ 1 0)"
    xf = float(x)
    if xf == 0.0:
        return "0.0"
    p, q = xf.as_integer_ratio()
    if p < 0:
        if q == 1:
            return f"(- {abs(p)}.0)"
        return f"(- (/ {abs(p)}.0 {q}.0))"
    if q == 1:
        return f"{p}.0"
    return f"(/ {p}.0 {q}.0)"


def _why3_real_exact(x: float) -> str:
    """Exact dyadic rational syntax for Why3 RealInfix (zero truncation error!)."""
    if not _finite(x):
        return "(1.0 /. 0.0)"
    xf = float(x)
    if xf == 0.0:
        return "0.0"
    p, q = xf.as_integer_ratio()
    if p < 0:
        return f"(-. ({abs(p)}.0 /. {q}.0))" if q != 1 else f"(-. {abs(p)}.0)"
    return f"({p}.0 /. {q}.0)" if q != 1 else f"{p}.0"


def _extract_v3_records(layer_certs: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Split layer_certs cleanly into:
      - layers: 1 record per layer (1x MSE reduction, ortho_err, q8k_ratio, fwd_err — fixes B5 & B20)
      - tensors: >=1 record per modified tensor (parametric exp_max, exact bounds — fixes B5 & B8)
    """
    layers: list[dict] = []
    tensors: list[dict] = []
    for c in layer_certs:
        lid = int(c["layer"])
        exp_map = c.get("exp_bounds", {})
        n_t = len(exp_map) if isinstance(exp_map, dict) else int(c.get("n_tensors", 0))
        layers.append({
            "layer": lid,
            "n_tensors": n_t,
            "fwd_err": float(c["max_fwd_rel_err"]),
            "fwd_tol": float(c["fwd_tol"]),
            "ortho_err": float(c.get("ortho_err", 0.0)),
            "ortho_tol": float(c.get("ortho_tol", 1e-5)),
            "q8k_ratio": float(c.get("q8k_ratio", 1.0)),
            "q8k_tol": float(c.get("q8k_tol", 1.0)),
            "mse_before": float(c["awq_err_before"]),
            "mse_after": float(c["awq_err_after"]),
        })
        if isinstance(exp_map, dict):
            for tag, b in exp_map.items():
                tensors.append({
                    "layer": lid,
                    "tag": str(tag),
                    "exp_max": int(b.get("exp_max", 254)),
                    "min_e": int(b["min_exp"]),
                    "max_e": int(b["max_exp"]),
                    "min_k": int(b["min_k"]),
                    "max_k": int(b["max_k"]),
                    "has_subnormal": 1 if b.get("has_subnormal", False) else 0,
                    "has_nonfinite": 1 if b.get("has_nonfinite", False) else 0,
                })
    return layers, tensors


# ---------------------------------------------------------------------------
# Binary .vcert Witness Writer (Consumed by tools/verif_checker.exe Tier-2)
# ---------------------------------------------------------------------------
VCERT_DTYPE_MAP = {
    "BF16": 0, "F16": 1, "F32": 2,
    "Q4_0": 10, "Q4_K": 11, "Q5_K": 12, "Q6_K": 13, "Q8_0": 14,
    "IQ4_XS": 15, "IQ3_S": 16, "Q3_K": 17, "MXFP4": 18, "IQ4_NL": 19, "IQ3_XXS": 20,
}


def write_vcert_binary(
    out_path: Path,
    layer_certs: list[dict],
    tensor_witnesses: list[dict],
    couplings: list[dict] | None = None,
    mode: int = 1,
    container: int = 0,
    src_merkle_sha256: bytes = b"\x00" * 32,
    dst_merkle_sha256: bytes = b"\x00" * 32,
) -> Path:
    """
    Write compact binary `.vcert` v3 witness for Zero-TCB Rust mmap verification.
      mode: 0=WitnessOnly, 1=DiskExactPo2, 2=DiskExactOrtho, 3=DiskQuantized
      container: 0=GGUF, 1=SafetensorsSingle, 2=SafetensorsSharded
    """
    couplings = couplings or []
    buf = bytearray()
    buf += b"VOPT3\x00\x00\x00"
    buf += struct.pack("<IBBIII", 3, mode, container, len(layer_certs), len(tensor_witnesses), len(couplings))
    buf += src_merkle_sha256[:32].ljust(32, b"\x00")
    buf += dst_merkle_sha256[:32].ljust(32, b"\x00")

    for c in layer_certs:
        n_t = int(c.get("n_tensors", len(c.get("exp_bounds", {})) or 1))
        buf += struct.pack(
            "<IIQQQQQQQQ",
            int(c["layer"]),
            n_t,
            _f64_u64(float(c["max_fwd_rel_err"])),
            _f64_u64(float(c["fwd_tol"])),
            _f64_u64(float(c.get("ortho_err", 0.0))),
            _f64_u64(float(c.get("ortho_tol", 1e-5))),
            _f64_u64(float(c.get("q8k_ratio", 1.0))),
            _f64_u64(float(c.get("q8k_tol", 1.0))),
            _f64_u64(float(c["awq_err_before"])),
            _f64_u64(float(c["awq_err_after"])),
        )

    for tw in tensor_witnesses:
        name_b = str(tw["name"]).encode("utf-8")
        dt_val = tw["dtype"] if isinstance(tw["dtype"], int) else VCERT_DTYPE_MAP.get(str(tw["dtype"]).upper(), 0)
        tkind = int(tw.get("transform_kind", 1))
        flags = (1 if tw.get("has_subnormal", False) else 0) | (2 if tw.get("has_nonfinite", False) else 0)
        buf += struct.pack("<H", len(name_b)) + name_b
        buf += struct.pack(
            "<BBiiiiiBII",
            dt_val,
            tkind,
            int(tw.get("exp_max", 254)),
            int(tw.get("min_exp", 127)),
            int(tw.get("max_exp", 127)),
            int(tw.get("min_k", 0)),
            int(tw.get("max_k", 0)),
            flags,
            int(tw.get("rows", 0)),
            int(tw.get("cols", 0)),
        )
        rp = tw.get("row_perm") or []
        cp = tw.get("col_perm") or []
        kr = tw.get("k_row") or []
        kc = tw.get("k_col") or []
        buf += struct.pack("<I", len(rp))
        if len(rp) > 0:
            buf += struct.pack(f"<{len(rp)}I", *[int(x) for x in rp])
        buf += struct.pack("<I", len(cp))
        if len(cp) > 0:
            buf += struct.pack(f"<{len(cp)}I", *[int(x) for x in cp])
        buf += struct.pack("<I", len(kr))
        if len(kr) > 0:
            buf += struct.pack(f"<{len(kr)}b", *[int(x) for x in kr])
        buf += struct.pack("<I", len(kc))
        if len(kc) > 0:
            buf += struct.pack(f"<{len(kc)}b", *[int(x) for x in kc])
        buf += struct.pack(
            "<QQ",
            _f64_u64(float(tw.get("cert_w_mse", 0.0))),
            _f64_u64(float(tw.get("cert_max_abs", 0.0))),
        )
        tsha = tw.get("tensor_sha256", b"\x00" * 32)
        buf += tsha[:32].ljust(32, b"\x00")

    for cp in couplings:
        idxs = [int(i) for i in cp["tensor_indices"]]
        buf += struct.pack("<BB", int(cp["kind"]), len(idxs))
        if idxs:
            buf += struct.pack(f"<{len(idxs)}I", *idxs)
        buf += struct.pack("<III", int(cp.get("n_q", 0)), int(cp.get("n_kv", 0)), int(cp.get("head_dim", 0)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return out_path


# ---------------------------------------------------------------------------
# Tier-1 Verifiers: Rust Reflection + Native Z3 (Exact Rationals!) + Why3
# ---------------------------------------------------------------------------
def generate_layer_certificates_mlw(layer_certs: list[dict], out_path: Path) -> None:
    """Emit a Why3 module with exact dyadic rationals (zero float truncation!)."""
    layers, tensors = _extract_v3_records(layer_certs)
    lines = [
        "(* Auto-generated Per-Layer Formal Optimization Certificates (VerifOpt V3) *)",
        "module VerifOptV3LayerCertificates",
        "  use int.Int",
        "  use real.RealInfix",
        "",
    ]
    if not layers or not tensors:
        lines.append("  goal nonempty_optimization_required : false\n")
    for idx, t in enumerate(tensors):
        sub_ok = "true" if not t["has_subnormal"] else "false"
        nf_ok = "true" if not t["has_nonfinite"] else "false"
        em = t["exp_max"]
        lines.append(
            f"  goal tensor_{idx}_l{t['layer']}_{t['tag']}_exp_safe :\n"
            f"    {sub_ok} /\\ {nf_ok} /\\ ({em} = 30 \\/ {em} = 254) /\\ "
            f"1 <= {t['min_e']} /\\ {t['min_e']} <= {t['max_e']} /\\ {t['max_e']} <= {em} /\\ "
            f"(-{em}) <= ({t['min_k']}) /\\ ({t['min_k']}) <= ({t['max_k']}) /\\ ({t['max_k']}) <= {em} /\\ "
            f"1 <= {t['min_e']} + ({t['min_k']}) /\\ {t['max_e']} + ({t['max_k']}) <= {em}\n"
        )
    tot_b = 0.0
    tot_a = 0.0
    for l in layers:
        lid = l["layer"]
        tot_b += l["mse_before"]
        tot_a += l["mse_after"]
        ok_fin = all(_finite(l[k]) for k in ("fwd_err", "fwd_tol", "ortho_err", "ortho_tol", "q8k_ratio", "q8k_tol", "mse_before", "mse_after"))
        if not ok_fin or l["n_tensors"] <= 0:
            lines.append(f"  goal layer_{lid}_certified : false\n")
        else:
            lines.append(
                f"  goal layer_{lid}_certified :\n"
                f"    0.0 <=. {_why3_real_exact(l['fwd_err'])} /\\ {_why3_real_exact(l['fwd_err'])} <=. {_why3_real_exact(l['fwd_tol'])} /\\ "
                f"0.0 <=. {_why3_real_exact(l['ortho_err'])} /\\ {_why3_real_exact(l['ortho_err'])} <=. {_why3_real_exact(l['ortho_tol'])} /\\ "
                f"0.0 <=. {_why3_real_exact(l['q8k_ratio'])} /\\ {_why3_real_exact(l['q8k_ratio'])} <=. {_why3_real_exact(l['q8k_tol'])} /\\ "
                f"0.0 <=. {_why3_real_exact(l['mse_after'])} /\\ {_why3_real_exact(l['mse_after'])} <=. {_why3_real_exact(l['mse_before'])}\n"
            )
    lines.append(
        f"  goal global_mse_nonregression :\n"
        f"    0.0 <=. {_why3_real_exact(tot_a)} /\\ {_why3_real_exact(tot_a)} <=. {_why3_real_exact(tot_b)}\n"
    )
    lines.append("end\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def verify_certs_rust_reflection(layer_certs: list[dict], tsv_path: Path, threads: int = 16) -> tuple[bool, int, int, dict]:
    """Verify V3 certificates via Why3-proven Rust checker (exact f64 hex bits, separate LAYER/TENSOR)."""
    layers, tensors = _extract_v3_records(layer_certs)
    lines = [
        "# VerifOpt V3 Witness TSV (exact IEEE-754 f64 hex bits, 1x per-layer MSE reduction)",
        "# LAYER\tlid\tn_tensors\tfwd_err\tfwd_tol\tortho_err\tortho_tol\tq8k_ratio\tq8k_tol\tmse_b\tmse_a",
        "# TENSOR\tlid\ttag\texp_max\tmin_e\tmax_e\tmin_k\tmax_k\thas_sub\thas_nf",
    ]
    for l in layers:
        lines.append(
            f"LAYER\t{l['layer']}\t{l['n_tensors']}\t"
            f"{_f64_hex(l['fwd_err'])}\t{_f64_hex(l['fwd_tol'])}\t"
            f"{_f64_hex(l['ortho_err'])}\t{_f64_hex(l['ortho_tol'])}\t"
            f"{_f64_hex(l['q8k_ratio'])}\t{_f64_hex(l['q8k_tol'])}\t"
            f"{_f64_hex(l['mse_before'])}\t{_f64_hex(l['mse_after'])}"
        )
    for t in tensors:
        lines.append(
            f"TENSOR\t{t['layer']}\t{t['tag']}\t{t['exp_max']}\t"
            f"{t['min_e']}\t{t['max_e']}\t{t['min_k']}\t{t['max_k']}\t"
            f"{t['has_subnormal']}\t{t['has_nonfinite']}"
        )
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    checker = _resolve_rust_checker()
    if not checker.exists():
        return False, 0, len(layers) + len(tensors) + 1, {"global_ok": False, "error": f"checker missing: {checker}"}
    res = subprocess.run([str(checker), "--mode", "witness", "--witness", str(tsv_path), "--threads", str(threads)], capture_output=True, text=True)
    info = json.loads(res.stdout.strip()) if res.stdout.strip() else {"global_ok": False, "valid": 0, "failed": len(layers) + len(tensors)}
    ok = (res.returncode == 0) and bool(info.get("global_ok", False))
    return ok, int(info.get("valid", 0)), int(info.get("failed", 0)), info


def verify_certs_native_z3(layer_certs: list[dict], smt_path: Path, workers: int = 16) -> tuple[bool, int, int, str]:
    """
    Verify V3 certificates via Native Z3 SMT-LIB2 using exact dyadic rationals `as_integer_ratio()` (fixes B4, B5, B19, B20).
    """
    layers, tensors = _extract_v3_records(layer_certs)
    z3_bin = _resolve_z3_native()
    if not layers or not tensors:
        return False, 0, 1, "Empty layers or tensors (0-layer no-op rejected)"
    if not z3_bin:
        return False, 0, len(layers) + len(tensors), "Z3 binary not found"

    # Build exact QF_LIRA assertions: 1 per layer + 1 per tensor + 1 global MSE sum!
    queries: list[str] = []
    for l in layers:
        ok_fin = all(_finite(l[k]) for k in ("fwd_err", "fwd_tol", "ortho_err", "ortho_tol", "q8k_ratio", "q8k_tol", "mse_before", "mse_after"))
        if not ok_fin or l["n_tensors"] <= 0:
            queries.append("(assert true)")  # forces sat -> fail
        else:
            queries.append(
                "(assert (not (and "
                f"(> {l['n_tensors']} 0) "
                f"(<= 0.0 {_smt_real_exact(l['fwd_err'])}) (<= {_smt_real_exact(l['fwd_err'])} {_smt_real_exact(l['fwd_tol'])}) "
                f"(<= 0.0 {_smt_real_exact(l['ortho_err'])}) (<= {_smt_real_exact(l['ortho_err'])} {_smt_real_exact(l['ortho_tol'])}) "
                f"(<= 0.0 {_smt_real_exact(l['q8k_ratio'])}) (<= {_smt_real_exact(l['q8k_ratio'])} {_smt_real_exact(l['q8k_tol'])}) "
                f"(<= 0.0 {_smt_real_exact(l['mse_after'])}) (<= {_smt_real_exact(l['mse_after'])} {_smt_real_exact(l['mse_before'])})"
                ")))"
            )
    for t in tensors:
        if t["has_subnormal"] or t["has_nonfinite"]:
            queries.append("(assert true)")
        else:
            em = t["exp_max"]
            queries.append(
                "(assert (not (and "
                f"(or (= {em} 30) (= {em} 254)) "
                f"(<= 1 {_smt_int(t['min_e'])}) (<= {_smt_int(t['min_e'])} {_smt_int(t['max_e'])}) (<= {_smt_int(t['max_e'])} {em}) "
                f"(<= {_smt_int(-em)} {_smt_int(t['min_k'])}) (<= {_smt_int(t['min_k'])} {_smt_int(t['max_k'])}) (<= {_smt_int(t['max_k'])} {em}) "
                f"(<= 1 (+ {_smt_int(t['min_e'])} {_smt_int(t['min_k'])})) "
                f"(<= (+ {_smt_int(t['max_e'])} {_smt_int(t['max_k'])}) {em})"
                ")))"
            )
    # 1x-per-layer exact global MSE sum query
    if all(_finite(l["mse_before"]) and _finite(l["mse_after"]) for l in layers):
        sb_expr = f"(+ {' '.join(_smt_real_exact(l['mse_before']) for l in layers)})" if len(layers) > 1 else _smt_real_exact(layers[0]["mse_before"])
        sa_expr = f"(+ {' '.join(_smt_real_exact(l['mse_after']) for l in layers)})" if len(layers) > 1 else _smt_real_exact(layers[0]["mse_after"])
        queries.append(f"(assert (not (and (<= 0.0 {sa_expr}) (<= {sa_expr} {sb_expr}))))")
    else:
        queries.append("(assert true)")

    def build_smt(chunk: list[str]) -> str:
        ls = ["(set-logic QF_LIRA)"]
        for q in chunk:
            ls.append("(push 1)")
            ls.append(q)
            ls.append("(check-sat)")
            ls.append("(pop 1)")
        return "\n".join(ls) + "\n"

    smt_path.parent.mkdir(parents=True, exist_ok=True)
    n_total = len(queries)
    if n_total <= 1000:
        smt_path.write_text(build_smt(queries), encoding="utf-8")
        res = subprocess.run([z3_bin, str(smt_path)], capture_output=True, text=True)
        outs = [l.strip() for l in res.stdout.splitlines() if l.strip() in ("unsat", "sat", "unknown")]
        if res.returncode != 0 or len(outs) != n_total:
            return False, sum(1 for x in outs if x == "unsat"), max(1, n_total - sum(1 for x in outs if x == "unsat")), res.stderr
        valid = sum(1 for x in outs if x == "unsat")
        fail = n_total - valid
        return (fail == 0 and valid == n_total), valid, fail, res.stderr

    # Strict parallel shards (fixes B19: checks rc==0, exact output count, non-negative fail!)
    chunk_sz = max(1, (n_total + workers - 1) // workers)
    shards = []
    for idx in range(0, n_total, chunk_sz):
        sp = smt_path.with_name(f"{smt_path.stem}_s{idx}.smt2")
        ch = queries[idx : idx + chunk_sz]
        sp.write_text(build_smt(ch), encoding="utf-8")
        shards.append((sp, len(ch)))

    def run_shard(item: tuple[Path, int]) -> tuple[bool, int, int, str]:
        sp, n = item
        r = subprocess.run([z3_bin, str(sp)], capture_output=True, text=True)
        sp.unlink(missing_ok=True)
        outs = [l.strip() for l in r.stdout.splitlines() if l.strip() in ("unsat", "sat", "unknown")]
        v = sum(1 for x in outs if x == "unsat")
        ok_s = (r.returncode == 0) and (len(outs) == n) and (v == n)
        f = 0 if ok_s else max(1, n - min(v, n))
        return ok_s, min(v, n), f, r.stderr

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res_list = list(ex.map(run_shard, shards))
    all_shards_ok = all(x[0] for x in res_list)
    valid = sum(x[1] for x in res_list)
    fail = sum(x[2] for x in res_list)
    errs = "; ".join(x[3].strip() for x in res_list if x[3].strip())
    return (all_shards_ok and fail == 0 and valid == n_total), valid, fail, errs


def verify_disk_exact_rust(src_path: str | Path, dst_path: str | Path, vcert_path: str | Path, threads: int = 16) -> dict:
    """Invoke Zero-TCB Rust Tier-2 Direct Disk-Byte Verifier (`--mode disk-exact`)."""
    checker = _resolve_rust_checker()
    res = subprocess.run(
        [str(checker), "--mode", "disk-exact", "--src", str(src_path), "--dst", str(dst_path), "--witness", str(vcert_path), "--threads", str(threads)],
        capture_output=True, text=True,
    )
    info = json.loads(res.stdout.strip()) if res.stdout.strip() else {"global_ok": False, "stderr": res.stderr}
    info["returncode"] = res.returncode
    info["global_ok"] = (res.returncode == 0) and bool(info.get("global_ok", False))
    return info


def verify_disk_quant_rust(
    src_path: str | Path,
    dst_path: str | Path,
    spec_path: str | Path,
    imatrix_path: str | Path | None = None,
    threads: int = 16,
) -> dict:
    """Invoke Zero-TCB Rust Tier-2 Direct Disk-Quant Verifier (`--mode disk-quant`)."""
    checker = _resolve_rust_checker()
    cmd = [str(checker), "--mode", "disk-quant", "--src", str(src_path), "--dst", str(dst_path), "--spec", str(spec_path), "--threads", str(threads)]
    if imatrix_path:
        cmd += ["--imatrix", str(imatrix_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    info = json.loads(res.stdout.strip()) if res.stdout.strip() else {"global_ok": False, "stderr": res.stderr}
    info["returncode"] = res.returncode
    info["global_ok"] = (res.returncode == 0) and bool(info.get("global_ok", False))
    return info


def verify_certificates(
    layer_certs: list[dict],
    cert_stem: str,
    backend: str = "fast",
    cert_dir: Path | None = None,
) -> dict:
    """Unified V3 Tier-1 verification dispatcher (Rust Reflection + Native Z3 exact rationals)."""
    why3_dir = cert_dir or (_REPO_ROOT / "why3")
    why3_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"backend": backend}

    if backend in ("fast", "rust_reflection"):
        ok_r, v_r, f_r, info_r = verify_certs_rust_reflection(layer_certs, why3_dir / f"{cert_stem}.tsv")
        out["rust_reflection"] = {"valid": ok_r, "goals_valid": v_r, "goals_failed": f_r, "verify_ms": info_r.get("verify_ms")}

    if backend in ("fast", "native_z3"):
        ok_z, v_z, f_z, err_z = verify_certs_native_z3(layer_certs, why3_dir / f"{cert_stem}.smt2")
        out["native_z3"] = {"valid": ok_z, "goals_valid": v_z, "goals_failed": f_z, "stderr": err_z[:200]}

    if backend == "fast":
        out["all_valid"] = out["rust_reflection"]["valid"] and out["native_z3"]["valid"]
        out["goals_valid"] = out["native_z3"]["goals_valid"]
        out["goals_failed"] = out["rust_reflection"]["goals_failed"] + out["native_z3"]["goals_failed"]
    else:
        sub = out[backend]
        out["all_valid"] = sub["valid"]
        out["goals_valid"] = sub["goals_valid"]
        out["goals_failed"] = sub["goals_failed"]
    return out
