"""
VerifOpt — SPZ v4 Binary Codec (`spz4_codec.py`).

Clean-room Python/NumPy implementation of the public SPZ v4 format specification:
  - 32-byte plaintext `NGSP` header (`version = 4`, little-endian)
  - Table of Contents (TOC): `numStreams × (compressedSize u64, uncompressedSize u64)`
  - Up to 6 independent ZSTD attribute streams compressed/decompressed in parallel:
      0. positions : 24-bit signed fixed-point `(x, y, z)` with `fractionalBits` (default 12)
      1. alphas    : 8-bit unsigned `round(sigmoid(opacity) * 255)`
      2. colors    : 8-bit unsigned wide RGB `round(f_dc * 0.15 * 255 + 127.5)`
      3. scales    : 8-bit unsigned log-scale `round((scale + 10) * 16)`
      4. rotations : 32-bit smallest-three normalized quaternion (`2b index + 3 × 10b signed`)
      5. sh        : 8-bit quantized SH coefficients (coefficient-major RGB-inner), absent at `shDegree=0`

License: Apache-2.0 (uses `zstandard`, BSD-3-Clause).
"""
from __future__ import annotations

import hashlib
import math
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

SPZ4_MAGIC = b"NGSP"
SPZ4_VERSION = 4
SPZ4_HEADER_FMT = "<4sII4BI12s"
SPZ4_HEADER_SIZE = 32
SPZ4_TOC_ENTRY_FMT = "<QQ"
SPZ4_TOC_ENTRY_SIZE = 16

FLAG_ANTIALIASED = 0x1
FLAG_HAS_EXTENSIONS = 0x2

COLOR_SCALE = 0.15
SQRT1_2 = math.sqrt(0.5)

_SH_DIM_BY_DEGREE = {0: 0, 1: 3, 2: 8, 3: 15, 4: 24}


@dataclass(frozen=True)
class Spz4PackOptions:
    """SPZ v4 packing options matching the public SPZ v4 specification."""
    sh1_bits: int = 5
    sh_rest_bits: int = 4
    fractional_bits: int = 12
    zstd_level: int = 6
    antialias: bool = False

    def validate(self) -> None:
        if not (1 <= int(self.sh1_bits) <= 8):
            raise ValueError(f"sh1_bits must be in 1..8, got {self.sh1_bits}")
        if not (1 <= int(self.sh_rest_bits) <= 8):
            raise ValueError(f"sh_rest_bits must be in 1..8, got {self.sh_rest_bits}")
        if not (0 <= int(self.fractional_bits) <= 23):
            raise ValueError(f"fractional_bits must be in 0..23, got {self.fractional_bits}")
        if not (1 <= int(self.zstd_level) <= 22):
            raise ValueError(f"zstd_level must be in 1..22, got {self.zstd_level}")


def _dim_for_degree(sh_degree: int) -> int:
    if sh_degree not in _SH_DIM_BY_DEGREE:
        raise ValueError(f"Unsupported sh_degree={sh_degree} (expected 0..4)")
    return _SH_DIM_BY_DEGREE[sh_degree]


def is_spz4_file(path: str | Path) -> bool:
    """Fast 8-byte header check whether `path` is an SPZ v4 (`NGSP`, version=4) file."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with p.open("rb") as f:
            head = f.read(8)
        if len(head) < 8:
            return False
        magic, version = struct.unpack("<4sI", head)
        return magic == SPZ4_MAGIC and version == SPZ4_VERSION
    except OSError:
        return False


def inspect_spz4(path: str | Path) -> dict[str, Any]:
    """
    Fast header-only inspection of an SPZ v4 file (no ZSTD decompression).
    Reads the 32-byte `NGSP` plaintext header and the TOC entries.
    """
    p = Path(path)
    size_bytes = p.stat().st_size
    if size_bytes < SPZ4_HEADER_SIZE:
        raise ValueError(f"File too small to be SPZ v4 ({size_bytes} bytes): {p}")

    with p.open("rb") as f:
        hdr_bytes = f.read(SPZ4_HEADER_SIZE)
        magic, version, num_points, sh_deg, frac_bits, flags, num_streams, toc_offset, _reserved = struct.unpack(
            SPZ4_HEADER_FMT, hdr_bytes
        )
        if magic != SPZ4_MAGIC:
            raise ValueError(f"Invalid SPZ v4 magic {magic!r} (expected {SPZ4_MAGIC!r}): {p}")
        if version != SPZ4_VERSION:
            raise ValueError(f"Unsupported SPZ version {version} (expected {SPZ4_VERSION}): {p}")
        if toc_offset < SPZ4_HEADER_SIZE or toc_offset + num_streams * SPZ4_TOC_ENTRY_SIZE > size_bytes:
            raise ValueError(f"Invalid SPZ v4 TOC offset/size in {p}")

        f.seek(toc_offset)
        toc_raw = f.read(num_streams * SPZ4_TOC_ENTRY_SIZE)

    stream_names = ["positions", "alphas", "colors", "scales", "rotations"]
    if sh_deg > 0:
        stream_names.append("sh")

    streams: list[dict[str, Any]] = []
    total_compressed = 0
    total_uncompressed = 0
    for i in range(num_streams):
        c_sz, u_sz = struct.unpack_from(SPZ4_TOC_ENTRY_FMT, toc_raw, i * SPZ4_TOC_ENTRY_SIZE)
        name = stream_names[i] if i < len(stream_names) else f"stream_{i}"
        streams.append({
            "name": name,
            "compressed_bytes": int(c_sz),
            "uncompressed_bytes": int(u_sz),
        })
        total_compressed += int(c_sz)
        total_uncompressed += int(u_sz)

    sh_dim = _dim_for_degree(int(sh_deg))
    n_props = 3 + 3 + 3 + (sh_dim * 3) + 1 + 3 + 4  # xyz + normals + f_dc + f_rest + opacity + scale + rot

    return {
        "format": "spz4",
        "path": str(p),
        "name": p.name,
        "magic": magic.decode("ascii"),
        "version": int(version),
        "n_gaussians": int(num_points),
        "sh_degree": int(sh_deg),
        "n_properties": int(n_props),
        "fractional_bits": int(frac_bits),
        "flags": int(flags),
        "antialias": bool(flags & FLAG_ANTIALIASED),
        "has_extensions": bool(flags & FLAG_HAS_EXTENSIONS),
        "num_streams": int(num_streams),
        "toc_byte_offset": int(toc_offset),
        "size_bytes": int(size_bytes),
        "size_mib": round(size_bytes / (1024 * 1024), 4),
        "total_compressed_bytes": total_compressed,
        "total_uncompressed_bytes": total_uncompressed,
        "streams": streams,
        # Note: SPZ v4 header does not record sh1_bits/sh_rest_bits (unpacking is bit-agnostic)
        "sh1_bits": None,
        "sh_rest_bits": None,
    }


# ---------------------------------------------------------------------------
# Vectorized Attribute Packers / Unpackers
# ---------------------------------------------------------------------------
def _pack_positions(xyz: np.ndarray, fractional_bits: int) -> bytes:
    """Encode (N, 3) float32 positions into 24-bit signed little-endian fixed-point bytes."""
    scale = float(1 << fractional_bits)
    q = np.rint(xyz.astype(np.float64) * scale).astype(np.int64)
    q = np.clip(q, -(1 << 23), (1 << 23) - 1).astype(np.int32)
    u = q.view(np.uint32).reshape(-1)
    out = np.empty((u.shape[0], 3), dtype=np.uint8)
    out[:, 0] = (u & 0xFF).astype(np.uint8)
    out[:, 1] = ((u >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = ((u >> 16) & 0xFF).astype(np.uint8)
    return out.tobytes()


def _unpack_positions(raw: bytes, n_points: int, fractional_bits: int) -> np.ndarray:
    """Decode 24-bit signed little-endian fixed-point bytes into (N, 3) float32 positions."""
    if n_points == 0:
        return np.zeros((0, 3), dtype=np.float32)
    b = np.frombuffer(raw, dtype=np.uint8, count=n_points * 9).reshape(n_points * 3, 3)
    v = (
        b[:, 0].astype(np.int32)
        | (b[:, 1].astype(np.int32) << 8)
        | (b[:, 2].astype(np.int32) << 16)
    )
    v = np.where(v >= 0x800000, v - 0x1000000, v)
    inv_scale = 1.0 / float(1 << fractional_bits)
    return (v.astype(np.float32) * inv_scale).reshape(n_points, 3)


def _pack_alphas(opacity: np.ndarray) -> bytes:
    """Encode (N,) or (N, 1) logit opacity via sigmoid -> uint8."""
    op = np.clip(opacity.reshape(-1).astype(np.float64), -40.0, 40.0)
    sig = 1.0 / (1.0 + np.exp(-op))
    u = np.clip(np.rint(sig * 255.0), 0.0, 255.0).astype(np.uint8)
    return u.tobytes()


def _unpack_alphas(raw: bytes, n_points: int) -> np.ndarray:
    """Decode uint8 alphas via clamped inverse-sigmoid -> (N, 1) float32 logit opacity."""
    if n_points == 0:
        return np.zeros((0, 1), dtype=np.float32)
    u = np.frombuffer(raw, dtype=np.uint8, count=n_points).astype(np.float64)
    p = np.clip(u / 255.0, 1e-6, 1.0 - 1e-6)
    op = np.log(p / (1.0 - p)).astype(np.float32)
    return op.reshape(n_points, 1)


def _pack_colors(f_dc: np.ndarray) -> bytes:
    """Encode (N, 3) SH-DC coefficients to wide-range uint8 RGB."""
    u = np.clip(np.rint(f_dc.astype(np.float64) * (COLOR_SCALE * 255.0) + (0.5 * 255.0)), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(u).tobytes()


def _unpack_colors(raw: bytes, n_points: int) -> np.ndarray:
    """Decode wide-range uint8 RGB to (N, 3) float32 SH-DC coefficients."""
    if n_points == 0:
        return np.zeros((0, 3), dtype=np.float32)
    u = np.frombuffer(raw, dtype=np.uint8, count=n_points * 3).reshape(n_points, 3).astype(np.float32)
    return ((u / 255.0) - 0.5) / COLOR_SCALE


def _pack_scales(scale: np.ndarray) -> bytes:
    """Encode (N, 3) log-scales via (scale + 10) * 16 -> uint8."""
    u = np.clip(np.rint((scale.astype(np.float64) + 10.0) * 16.0), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(u).tobytes()


def _unpack_scales(raw: bytes, n_points: int) -> np.ndarray:
    """Decode uint8 log-scales to (N, 3) float32."""
    if n_points == 0:
        return np.zeros((0, 3), dtype=np.float32)
    u = np.frombuffer(raw, dtype=np.uint8, count=n_points * 3).reshape(n_points, 3).astype(np.float32)
    return (u / 16.0) - 10.0


def _pack_rotations_smallest_three(rot_wxyz: np.ndarray) -> bytes:
    """
    Encode (N, 4) `(w, x, y, z)` quaternions into SPZ v3/v4 smallest-three 32-bit LE words.
    SPZ internal quaternion layout is `(x, y, z, w)`.
    """
    n = rot_wxyz.shape[0]
    if n == 0:
        return b""
    # Convert PLY/VerifOpt (w, x, y, z) -> SPZ (x, y, z, w) and normalize
    q = rot_wxyz[:, [1, 2, 3, 0]].astype(np.float64, copy=True)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    bad = norms[:, 0] < 1e-12
    if np.any(bad):
        q[bad] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        norms[bad] = 1.0
    q /= norms

    ar = np.arange(n)
    i_largest = np.argmax(np.abs(q), axis=1).astype(np.uint32)  # 0..3
    negate = q[ar, i_largest] < 0.0

    # Gather the 3 non-largest components in ascending index order (0..3 skipping i_largest)
    comp = i_largest.copy()
    mask_all = np.arange(4, dtype=np.uint32)[None, :] != i_largest[:, None]
    small3 = q[mask_all].reshape(n, 3)

    c_mask = float((1 << 9) - 1)  # 511.0
    for slot in range(3):
        val = small3[:, slot]
        negbit = ((val < 0.0) ^ negate).astype(np.uint32)
        mag = np.clip(np.floor(c_mask * (np.abs(val) / SQRT1_2) + 0.5), 0.0, c_mask).astype(np.uint32)
        comp = (comp << np.uint32(10)) | (negbit << np.uint32(9)) | mag

    return np.ascontiguousarray(comp, dtype="<u4").tobytes()


def _unpack_rotations_smallest_three(raw: bytes, n_points: int) -> np.ndarray:
    """Decode SPZ v3/v4 smallest-three 32-bit LE words into (N, 4) `(w, x, y, z)` float32 quaternions."""
    if n_points == 0:
        return np.zeros((0, 4), dtype=np.float32)
    comp = np.frombuffer(raw, dtype="<u4", count=n_points)
    i_largest = (comp >> np.uint32(30)).astype(np.int64)

    c_mask = np.uint32((1 << 9) - 1)
    inv_c_mask = SQRT1_2 / float((1 << 9) - 1)

    # Extract slots 2, 1, 0 from LSB to MSB
    small3 = np.empty((n_points, 3), dtype=np.float64)
    tmp = comp.copy()
    for slot in (2, 1, 0):
        mag = (tmp & c_mask).astype(np.float64)
        negbit = ((tmp >> np.uint32(9)) & np.uint32(1)) == 1
        tmp = tmp >> np.uint32(10)
        val = mag * inv_c_mask
        small3[:, slot] = np.where(negbit, -val, val)

    q_xyzw = np.zeros((n_points, 4), dtype=np.float64)
    mask_all = np.arange(4, dtype=np.int64)[None, :] != i_largest[:, None]
    q_xyzw[mask_all] = small3.reshape(-1)
    sum_sq = np.sum(small3 * small3, axis=1)
    ar = np.arange(n_points)
    q_xyzw[ar, i_largest] = np.sqrt(np.maximum(0.0, 1.0 - sum_sq))

    # Convert SPZ (x, y, z, w) -> PLY/VerifOpt (w, x, y, z)
    return np.ascontiguousarray(q_xyzw[:, [3, 0, 1, 2]], dtype=np.float32)


def _quantize_sh_array(x: np.ndarray, bits: int) -> np.ndarray:
    """SPZ bucket-centered SH quantization (0 always maps to bucket center 128)."""
    bucket = 1 << (8 - int(bits))
    q = np.rint(x.astype(np.float64) * 128.0).astype(np.int32) + 128
    # C++ integer division truncates toward zero; q + bucket//2 can be negative if x < -1.0
    # Clamp first or use exact floor-bucket on non-negative clamped range [0, 255]
    q = np.clip(q, 0, 255)
    q = ((q + bucket // 2) // bucket) * bucket
    return np.clip(q, 0, 255).astype(np.uint8)


def _pack_sh(f_rest: np.ndarray, sh_degree: int, sh1_bits: int, sh_rest_bits: int) -> bytes:
    """
    Encode PLY channel-major `f_rest` (N, 3 * sh_dim) into SPZ coefficient-major `(N, sh_dim, 3)` uint8.
    """
    sh_dim = _dim_for_degree(sh_degree)
    n = f_rest.shape[0]
    if sh_dim == 0 or n == 0:
        return b""
    # PLY layout: (N, 3, sh_dim) -> SPZ layout: (N, sh_dim, 3)
    sh = f_rest.reshape(n, 3, sh_dim).transpose(0, 2, 1)
    out = np.empty((n, sh_dim, 3), dtype=np.uint8)
    k1 = min(3, sh_dim)
    out[:, :k1, :] = _quantize_sh_array(sh[:, :k1, :], sh1_bits)
    if sh_dim > 3:
        out[:, 3:, :] = _quantize_sh_array(sh[:, 3:, :], sh_rest_bits)
    return np.ascontiguousarray(out).tobytes()


def _unpack_sh(raw: bytes, n_points: int, sh_degree: int) -> np.ndarray:
    """Decode SPZ coefficient-major `(N, sh_dim, 3)` uint8 into PLY channel-major `(N, 3 * sh_dim)` float32."""
    sh_dim = _dim_for_degree(sh_degree)
    if sh_dim == 0 or n_points == 0:
        return np.zeros((n_points, 0), dtype=np.float32)
    u = np.frombuffer(raw, dtype=np.uint8, count=n_points * sh_dim * 3).reshape(n_points, sh_dim, 3)
    sh = (u.astype(np.float32) - 128.0) / 128.0
    # SPZ (N, sh_dim, 3) -> PLY (N, 3, sh_dim) -> (N, 3 * sh_dim)
    return np.ascontiguousarray(sh.transpose(0, 2, 1).reshape(n_points, 3 * sh_dim), dtype=np.float32)


# ---------------------------------------------------------------------------
# Parallel ZSTD Stream Save / Load
# ---------------------------------------------------------------------------
def _compress_stream(payload: bytes, level: int) -> bytes:
    cctx = zstd.ZstdCompressor(level=level)
    return cctx.compress(payload)


def _decompress_stream(payload: bytes, expected_size: int) -> bytes:
    dctx = zstd.ZstdDecompressor()
    out = dctx.decompress(payload, max_output_size=max(expected_size, 1))
    if len(out) != expected_size:
        raise ValueError(f"SPZ v4 stream decompressed size mismatch: got {len(out)}, expected {expected_size}")
    return out


def save_spz4(
    cloud: dict[str, Any],
    path: str | Path,
    options: Spz4PackOptions | None = None,
) -> dict[str, Any]:
    """
    Encode a 3DGS cloud dict (`xyz`, `opacity`, `scale`, `rot`, `f_dc`, `f_rest`, `sh_degree`)
    to an SPZ v4 file with a 32-byte plaintext `NGSP` header and parallel ZSTD streams.
    """
    opt = options or Spz4PackOptions()
    opt.validate()

    xyz = np.asarray(cloud["xyz"], dtype=np.float32)
    n_points = int(xyz.shape[0])
    sh_degree = int(cloud.get("sh_degree", 0))
    sh_dim = _dim_for_degree(sh_degree)

    opacity = np.asarray(cloud["opacity"], dtype=np.float32).reshape(n_points, 1)
    f_dc = np.asarray(cloud["f_dc"], dtype=np.float32).reshape(n_points, 3)
    scale = np.asarray(cloud["scale"], dtype=np.float32).reshape(n_points, 3)
    rot = np.asarray(cloud["rot"], dtype=np.float32).reshape(n_points, 4)
    f_rest = np.asarray(cloud.get("f_rest", np.zeros((n_points, 0), dtype=np.float32)), dtype=np.float32)

    raw_streams: list[tuple[str, bytes]] = [
        ("positions", _pack_positions(xyz, opt.fractional_bits)),
        ("alphas", _pack_alphas(opacity)),
        ("colors", _pack_colors(f_dc)),
        ("scales", _pack_scales(scale)),
        ("rotations", _pack_rotations_smallest_three(rot)),
    ]
    if sh_dim > 0:
        raw_streams.append(("sh", _pack_sh(f_rest, sh_degree, opt.sh1_bits, opt.sh_rest_bits)))

    # Parallel ZSTD compression across all attribute streams (up to 6)
    with ThreadPoolExecutor(max_workers=len(raw_streams)) as pool:
        futs = [pool.submit(_compress_stream, data, opt.zstd_level) for _, data in raw_streams]
        comp_streams = [f.result() for f in futs]

    flags = FLAG_ANTIALIASED if opt.antialias else 0
    num_streams = len(raw_streams)
    toc_offset = SPZ4_HEADER_SIZE

    header_bytes = struct.pack(
        SPZ4_HEADER_FMT,
        SPZ4_MAGIC,
        SPZ4_VERSION,
        n_points,
        sh_degree,
        opt.fractional_bits,
        flags,
        num_streams,
        toc_offset,
        b"\x00" * 12,
    )

    toc_parts: list[bytes] = []
    stream_stats: dict[str, dict[str, int]] = {}
    for (name, raw_b), comp_b in zip(raw_streams, comp_streams):
        toc_parts.append(struct.pack(SPZ4_TOC_ENTRY_FMT, len(comp_b), len(raw_b)))
        stream_stats[name] = {
            "compressed_bytes": len(comp_b),
            "uncompressed_bytes": len(raw_b),
        }

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with p.open("wb") as f:
        f.write(header_bytes)
        h.update(header_bytes)
        for tp in toc_parts:
            f.write(tp)
            h.update(tp)
        for cb in comp_streams:
            f.write(cb)
            h.update(cb)

    size_bytes = p.stat().st_size
    return {
        "path": str(p),
        "version": SPZ4_VERSION,
        "n_gaussians": n_points,
        "sh_degree": sh_degree,
        "fractional_bits": opt.fractional_bits,
        "sh1_bits": opt.sh1_bits,
        "sh_rest_bits": opt.sh_rest_bits,
        "zstd_level": opt.zstd_level,
        "num_streams": num_streams,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024 * 1024), 4),
        "streams": stream_stats,
        "sha256": h.hexdigest(),
    }


def load_spz4(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Decode an SPZ v4 file with parallel ZSTD decompression back into a VerifOpt 3DGS cloud dict.
    Returns `(cloud_dict, header_meta)`.
    """
    p = Path(path)
    meta = inspect_spz4(p)
    n_points = meta["n_gaussians"]
    sh_degree = meta["sh_degree"]
    frac_bits = meta["fractional_bits"]
    num_streams = meta["num_streams"]
    toc_offset = meta["toc_byte_offset"]
    streams_meta = meta["streams"]

    expected_streams = 6 if sh_degree > 0 else 5
    if num_streams != expected_streams:
        raise ValueError(f"SPZ v4 stream count mismatch: got {num_streams}, expected {expected_streams}")

    data_offset = toc_offset + num_streams * SPZ4_TOC_ENTRY_SIZE
    comp_slices: list[tuple[bytes, int]] = []
    with p.open("rb") as f:
        f.seek(data_offset)
        for sm in streams_meta:
            c_sz = sm["compressed_bytes"]
            u_sz = sm["uncompressed_bytes"]
            buf = f.read(c_sz)
            if len(buf) != c_sz:
                raise ValueError(f"Truncated SPZ v4 stream '{sm['name']}' in {p}")
            comp_slices.append((buf, u_sz))

    with ThreadPoolExecutor(max_workers=num_streams) as pool:
        futs = [pool.submit(_decompress_stream, cb, u_sz) for cb, u_sz in comp_slices]
        raw_streams = [f.result() for f in futs]

    xyz = _unpack_positions(raw_streams[0], n_points, frac_bits)
    opacity = _unpack_alphas(raw_streams[1], n_points)
    f_dc = _unpack_colors(raw_streams[2], n_points)
    scale = _unpack_scales(raw_streams[3], n_points)
    rot = _unpack_rotations_smallest_three(raw_streams[4], n_points)
    f_rest = _unpack_sh(raw_streams[5], n_points, sh_degree) if sh_degree > 0 else np.zeros((n_points, 0), dtype=np.float32)

    sh_dim = _dim_for_degree(sh_degree)
    prop_names = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(sh_dim * 3)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )

    cloud = {
        "xyz": xyz,
        "normals": np.zeros((n_points, 3), dtype=np.float32),
        "f_dc": f_dc,
        "f_rest": f_rest,
        "opacity": opacity,
        "scale": scale,
        "rot": rot,
        "sh_degree": sh_degree,
        "property_names": prop_names,
        "n_gaussians": n_points,
    }
    return cloud, meta


__all__ = [
    "COLOR_SCALE",
    "FLAG_ANTIALIASED",
    "FLAG_HAS_EXTENSIONS",
    "SPZ4_HEADER_SIZE",
    "SPZ4_MAGIC",
    "SPZ4_VERSION",
    "Spz4PackOptions",
    "inspect_spz4",
    "is_spz4_file",
    "load_spz4",
    "save_spz4",
]
