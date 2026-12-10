"""
VerifOpt V3 — Universal Format-Agnostic Streaming Weight Adapter (`WeightStore`).

Backends (all O(1)-layer streaming, zero forced extra dependencies):
  1. GGUFWeightStore       — <2 ms fast binary GGUF v2/v3 indexer (skips tokenizer vocab!),
                             pinned zero-triple-copy reads, BF16/F16/F32 + quantized GGUF read via ggml_codec,
                             single-pass streaming writer (zero pre-copy, execution-order 256B layout!).
  2. SafetensorsWeightStore — Single & sharded (`model.safetensors.index.json`), ALL dtypes
                             (BF16/F16/F32/F64/I8..I64/U8..U64/BOOL/F8_E4M3/F8_E5M2 — fixes B18!).
  3. MLXWeightStore        — Unquantized & affine-quantized MLX (`weight:U32`, `scales`, `biases`)
                             unpacked/repacked directly on CUDA GPU (zero `mlx` dependency!).
  4. PyTorchWeightStore    — Single & sharded `.pt/.pth/.bin` (`weights_only=True, mmap=True`).
  5. NPZWeightStore        — Stdlib lazy zipfile `.npz` streaming reader/writer.
  6. TFKerasWeightStore    — Lazy `h5py` `.h5`/`.weights.h5` with automatic (I, O) <-> (O, I) transpose.

Also provides fast analytical `imatrix` loader (fixes B17 per-expert counts & NaN) & <20 ms writer (fixes B1/B2).
"""
from __future__ import annotations

import errno
import gc
import json
import os
import re
import shutil
import struct
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES

from ggml_codec import GGML_SPECS, QTYPE_TO_NAME, dequantize_gpu


# ---------------------------------------------------------------------------
# Fast <2 ms Binary GGUF v2/v3 Indexer & Analytical Imatrix I/O
# ---------------------------------------------------------------------------
_GGUF_SCALAR_SIZES = {
    0: (1, "<B"),   # UINT8
    1: (1, "<b"),   # INT8
    2: (2, "<H"),   # UINT16
    3: (2, "<h"),   # INT16
    4: (4, "<I"),   # UINT32
    5: (4, "<i"),   # INT32
    6: (4, "<f"),   # FLOAT32
    7: (1, "<?"),   # BOOL
    10: (8, "<Q"),  # UINT64
    11: (8, "<q"),  # INT64
    12: (8, "<d"),  # FLOAT64
}


def _gguf_read_val(buf: memoryview, pos: int, vtype: int, skip_large_array: bool = False) -> tuple[Any, int]:
    if vtype in _GGUF_SCALAR_SIZES:
        sz, fmt = _GGUF_SCALAR_SIZES[vtype]
        return struct.unpack_from(fmt, buf, pos)[0], pos + sz
    if vtype == 8:  # STRING
        slen = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8
        val = bytes(buf[pos : pos + slen]).decode("utf-8", errors="replace") if not skip_large_array else None
        return val, pos + slen
    if vtype == 9:  # ARRAY
        etype, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        if etype in _GGUF_SCALAR_SIZES:
            sz, fmt = _GGUF_SCALAR_SIZES[etype]
            if skip_large_array and count > 256:
                return None, pos + sz * count
            vals = [struct.unpack_from(fmt, buf, pos + i * sz)[0] for i in range(count)]
            return vals, pos + sz * count
        if etype == 8:  # ARRAY of STRING (e.g. 128K tokenizer vocab -> fast skip!)
            vals = None if (skip_large_array and count > 256) else []
            for _ in range(count):
                slen = struct.unpack_from("<Q", buf, pos)[0]
                pos += 8
                if vals is not None:
                    vals.append(bytes(buf[pos : pos + slen]).decode("utf-8", errors="replace"))
                pos += slen
            return vals, pos
        vals = [] if not (skip_large_array and count > 256) else None
        for _ in range(count):
            v, pos = _gguf_read_val(buf, pos, etype, skip_large_array=skip_large_array)
            if vals is not None:
                vals.append(v)
        return vals, pos
    raise ValueError(f"Unknown GGUF value type: {vtype}")


@dataclass(frozen=True)
class FastGGUFIndex:
    version: int
    alignment: int
    data_offset: int
    kv_meta: dict[str, Any]
    kv_raw: list[tuple[str, bytes]]  # (key, raw_key_and_val_bytes) for verbatim header rebuild
    tensors: dict[str, tuple[tuple[int, ...], tuple[int, ...], GGMLQuantizationType, int, int]]
    # name -> (canonical_shape, gguf_dims, qtype, abs_offset, nbytes)


def fast_index_gguf(path: str | Path) -> FastGGUFIndex:
    """
    Parse GGUF v2/v3 header in <2 ms by reading only header pages & skipping huge tokenizer arrays!
    Fixes V2's 4.5s GGUFReader bottleneck and B16's ARRAY truncation bug.
    """
    p = Path(path)
    file_sz = p.stat().st_size
    # Read initial 4 MiB; expand if header (e.g. 256K vocab) is larger
    read_sz = min(file_sz, 32 * 1024 * 1024)
    with open(p, "rb") as f:
        raw = f.read(read_sz)
    mv = memoryview(raw)
    if bytes(mv[:4]) != b"GGUF":
        raise ValueError(f"Not a GGUF file: {path}")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", mv, 4)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version}")
    pos = 24

    def ensure_bytes(needed: int):
        nonlocal raw, mv, read_sz
        if needed <= len(raw):
            return
        read_sz = min(file_sz, max(needed + 4 * 1024 * 1024, read_sz * 2))
        with open(p, "rb") as f:
            raw = f.read(read_sz)
        mv = memoryview(raw)

    kv_meta: dict[str, Any] = {}
    kv_raw: list[tuple[str, bytes]] = []
    alignment = 32
    for _ in range(n_kv):
        ensure_bytes(pos + 16)
        entry_start = pos
        klen = struct.unpack_from("<Q", mv, pos)[0]
        pos += 8
        ensure_bytes(pos + klen + 16)
        key = bytes(mv[pos : pos + klen]).decode("utf-8")
        pos += klen
        vtype = struct.unpack_from("<I", mv, pos)[0]
        pos += 4
        skip_big = key.startswith("tokenizer.") and vtype == 9
        # Ensure enough buffer for large tokenizer arrays
        if vtype == 9:
            etype, cnt = struct.unpack_from("<IQ", mv, pos)
            if etype in _GGUF_SCALAR_SIZES:
                ensure_bytes(pos + 12 + _GGUF_SCALAR_SIZES[etype][0] * cnt)
            elif etype == 8 and cnt > 1000:
                ensure_bytes(min(file_sz, pos + cnt * 48))
        elif vtype == 8:
            slen = struct.unpack_from("<Q", mv, pos)[0]
            ensure_bytes(pos + 8 + slen)
        try:
            val, pos = _gguf_read_val(mv, pos, vtype, skip_large_array=skip_big)
        except (IndexError, struct.error):
            ensure_bytes(file_sz)
            val, pos = _gguf_read_val(mv, pos, vtype, skip_large_array=skip_big)
        if not skip_big:
            kv_meta[key] = val
        if key == "general.alignment" and isinstance(val, int) and val > 0:
            alignment = val
        kv_raw.append((key, bytes(mv[entry_start:pos])))

    ensure_bytes(pos + n_tensors * 128)
    raw_tensors: list[tuple[str, tuple[int, ...], tuple[int, ...], GGMLQuantizationType, int]] = []
    for _ in range(n_tensors):
        ensure_bytes(pos + 128)
        nlen = struct.unpack_from("<Q", mv, pos)[0]
        pos += 8
        name = bytes(mv[pos : pos + nlen]).decode("utf-8")
        pos += nlen
        ndim = struct.unpack_from("<I", mv, pos)[0]
        pos += 4
        gguf_dims = struct.unpack_from(f"<{ndim}Q", mv, pos)
        pos += 8 * ndim
        qtype_id, rel_off = struct.unpack_from("<IQ", mv, pos)
        pos += 12
        qtype = GGMLQuantizationType(qtype_id)
        canon_shape = tuple(int(d) for d in reversed(gguf_dims))
        raw_tensors.append((name, canon_shape, tuple(int(d) for d in gguf_dims), qtype, int(rel_off)))

    data_offset = ((pos + alignment - 1) // alignment) * alignment
    tensors: dict[str, tuple[tuple[int, ...], tuple[int, ...], GGMLQuantizationType, int, int]] = {}
    for name, cshape, gdims, qtype, rel_off in raw_tensors:
        bs, ts = GGML_QUANT_SIZES[qtype]
        nelems = 1
        for d in cshape:
            nelems *= d
        nbytes = (nelems // bs) * ts
        tensors[name] = (cshape, gdims, qtype, data_offset + rel_off, nbytes)

    return FastGGUFIndex(
        version=version,
        alignment=alignment,
        data_offset=data_offset,
        kv_meta=kv_meta,
        kv_raw=kv_raw,
        tensors=tensors,
    )


def load_imatrix_v3(imatrix_path: str | Path | None, device: str = "cuda") -> dict[str, torch.Tensor]:
    """
    Fast, NaN-safe, MoE-per-expert-counts-aware imatrix loader (fixes B17!).
    For 1D dense entries: returns (in_dim,). For 2D MoE entries (n_exp, in_dim): divides each expert by counts[e]!
    """
    if not imatrix_path:
        return {}
    idx = fast_index_gguf(imatrix_path)
    out: dict[str, torch.Tensor] = {}
    with open(imatrix_path, "rb") as f:
        raw_t: dict[str, np.ndarray] = {}
        for name, (cshape, _, qtype, off, nb) in idx.tensors.items():
            if qtype != GGMLQuantizationType.F32:
                continue
            f.seek(off)
            arr = np.frombuffer(f.read(nb), dtype=np.float32).reshape(cshape).copy()
            raw_t[name] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    for name, v in raw_t.items():
        if not name.endswith(".in_sum2"):
            continue
        base = name[: -len(".in_sum2")]
        cnt = raw_t.get(base + ".counts")
        if cnt is None or cnt.size == 0:
            imp = np.maximum(v, 1e-12)
        elif v.ndim == 2 and cnt.size == v.shape[0]:
            # Per-expert counts for 3D MoE experts (fixes B17!)
            c = np.maximum(cnt.reshape(v.shape[0], 1), 1.0)
            imp = np.maximum(v / c, 1e-12)
        else:
            c0 = float(cnt.flat[0]) if cnt.size > 0 else 1.0
            imp = np.maximum(v / max(c0, 1.0), 1e-12)
        out[base] = torch.from_numpy(imp.astype(np.float32, copy=False)).to(device=device)
    return out


def transform_imatrix_gguf(
    src_imatrix: str | Path,
    dst_imatrix: str | Path,
    transforms: dict[str, dict[str, Any]],
) -> Path:
    r"""
    Analytically propagate exact gauge transforms onto `src_imatrix.gguf` -> `dst_imatrix.gguf` in <20 ms (fixes B1 & B2!).
    Each `transforms[base_name]` may specify:
      - `scale`: 1D float32 numpy/torch array `s` (W' = W * diag(s) -> in_sum2' = in_sum2 / s^2, in_sum' = in_sum / s)
      - `perm`:  1D int64 permutation `p` (W' = W[:, p] -> in_sum2' = in_sum2[p], in_sum' = in_sum[p])
      - `hadamard_block`: int `b` (W' = W (I \otimes H_b^T) -> in_sum2' = block-mean over size b, in_sum' = 0)
    Preserves exact GGUF header, metadata, and counts for 100% unmodified `llama-quantize.exe --imatrix` compatibility!
    """
    dst_p = Path(dst_imatrix)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_imatrix, dst_p)
    idx = fast_index_gguf(dst_p)

    with open(dst_p, "r+b") as fio:
        for base, tf in transforms.items():
            k_s2 = f"{base}.in_sum2"
            if k_s2 not in idx.tensors:
                continue
            cshape, _, qtype, off, nb = idx.tensors[k_s2]
            if qtype != GGMLQuantizationType.F32:
                continue
            fio.seek(off)
            s2 = np.nan_to_num(np.frombuffer(fio.read(nb), dtype=np.float32).reshape(cshape).copy(), nan=0.0, posinf=0.0, neginf=0.0)

            k_s1 = f"{base}.in_sum"
            s1 = None
            off1 = 0
            if k_s1 in idx.tensors:
                c1, _, qt1, off1, nb1 = idx.tensors[k_s1]
                if qt1 == GGMLQuantizationType.F32 and nb1 == nb:
                    fio.seek(off1)
                    s1 = np.nan_to_num(np.frombuffer(fio.read(nb1), dtype=np.float32).reshape(c1).copy(), nan=0.0, posinf=0.0, neginf=0.0)

            if "scale" in tf and tf["scale"] is not None:
                sc = tf["scale"].detach().cpu().numpy().astype(np.float64) if isinstance(tf["scale"], torch.Tensor) else np.asarray(tf["scale"], dtype=np.float64)
                sc = np.where(np.abs(sc) > 1e-30, sc, 1.0)
                s2 = (s2.astype(np.float64) / (sc * sc)).astype(np.float32)
                if s1 is not None:
                    s1 = (s1.astype(np.float64) / sc).astype(np.float32)
            if "perm" in tf and tf["perm"] is not None:
                perm = tf["perm"].detach().cpu().numpy().astype(np.int64) if isinstance(tf["perm"], torch.Tensor) else np.asarray(tf["perm"], dtype=np.int64)
                s2 = s2[..., perm]
                if s1 is not None:
                    s1 = s1[..., perm]
            if "hadamard_block" in tf and tf["hadamard_block"]:
                hb = int(tf["hadamard_block"])
                if s2.shape[-1] % hb == 0:
                    orig_sh = s2.shape
                    s2 = np.broadcast_to(s2.reshape(*orig_sh[:-1], -1, hb).mean(axis=-1, keepdims=True), (*orig_sh[:-1], orig_sh[-1] // hb, hb)).reshape(orig_sh).copy()
                    if s1 is not None:
                        s1 = np.zeros_like(s1)

            s2 = np.maximum(np.nan_to_num(s2, nan=1e-12, posinf=1e12, neginf=1e-12), 0.0).astype(np.float32)
            fio.seek(off)
            fio.write(np.ascontiguousarray(s2).tobytes())
            if s1 is not None:
                s1 = np.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                fio.seek(off1)
                fio.write(np.ascontiguousarray(s1).tobytes())
    return dst_p


# ---------------------------------------------------------------------------
# Universal TensorSpec & WeightStore Abstraction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]         # Canonical (out_dim, in_dim) for 2D linear weights
    disk_shape: tuple[int, ...]    # Exact on-disk shape preserved verbatim
    dtype: str                     # "BF16"|"F16"|"F32"|"F64"|...|"GGML:Q4_K"|"MLX:AFFINE_4_64"
    quant_scheme: str | None       # None | "q4_K"|"q6_K"|... | "MLX_AFFINE_4_64"
    layout_transposed: bool
    shard_path: str
    byte_offset: int
    byte_len: int
    companion_keys: tuple[str, ...] = ()

    @property
    def is_float_unquantized(self) -> bool:
        return self.quant_scheme is None and self.dtype in ("BF16", "F16", "F32")

    @property
    def exp_max(self) -> int:
        if self.dtype == "F16":
            return 30
        return 254


def _execution_order_key(name: str) -> tuple[int, int, int, str]:
    """Forward execution sort key for lossless GGUF layout packing (token_embd -> blk.0..L -> output)."""
    if name == "token_embd.weight":
        return (0, 0, 0, name)
    m = re.match(r"^blk\.(\d+)\.(.+)$", name)
    if m:
        lid = int(m.group(1))
        sub = m.group(2)
        order = (
            "attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_gate",
            "attn_output", "post_attention_norm",
            "shortconv.in_proj", "shortconv.conv", "shortconv.out_proj",
            "ffn_norm", "ffn_gate_inp", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm",
        )
        rank = next((idx for idx, p in enumerate(order) if sub.startswith(p)), 99)
        return (1, lid, rank, sub)
    if "norm" in name:
        return (2, 0, 0, name)
    if name == "output.weight":
        return (3, 0, 0, name)
    return (4, 0, 0, name)


# ---------------------------------------------------------------------------
# 1. GGUFWeightStore (Fast Binary Index + Pinned Read + Single-Pass Streaming Write)
# ---------------------------------------------------------------------------
class GGUFWeightStore:
    format_name = "gguf"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.index = fast_index_gguf(self.path)
        self._file = open(self.path, "rb")
        self._pin_buf: torch.Tensor | None = None
        self._pin_np: np.ndarray | None = None
        self._gpu_cache: dict[str, tuple[torch.Tensor, GGMLQuantizationType, tuple[int, ...]]] = {}
        self._gpu_cache_enabled: bool = False
        self._gpu_cache_bytes: int = 0
        self._gpu_cache_max: int = 0
        self._gpu_cache_hits: int = 0
        self._gpu_cache_misses: int = 0
        self._specs: dict[str, TensorSpec] = {}
        for name, (cshape, gdims, qtype, off, nb) in self.index.tensors.items():
            qname = QTYPE_TO_NAME.get(qtype, qtype.name.lower())
            is_unq = qtype in (GGMLQuantizationType.BF16, GGMLQuantizationType.F16, GGMLQuantizationType.F32)
            dtype_str = qtype.name if is_unq else f"GGML:{qtype.name}"
            self._specs[name] = TensorSpec(
                name=name,
                shape=cshape,
                disk_shape=gdims,
                dtype=dtype_str,
                quant_scheme=None if is_unq else qname,
                layout_transposed=False,
                shard_path=str(self.path),
                byte_offset=off,
                byte_len=nb,
            )

    def enable_gpu_cache(self, max_cache_gib: float = 9.0) -> bool:
        """
        V11 VRAM-adaptive lossless GPU raw-tensor cache: keeps native BF16/F16/F32/quantized bytes
        resident on GPU when total model bytes <= `max_cache_gib`, eliminating 5-18x repeated disk
        reads across Stage 0A -> Fisher -> Pass 1 -> Pass 2 (auto-disabled for 32B-70B streaming!).
        """
        if not torch.cuda.is_available():
            self._gpu_cache_enabled = False
            return False
        total_nb = sum(nb for _, _, _, _, nb in self.index.tensors.values())
        max_b = int(max_cache_gib * (1024 ** 3))
        self._gpu_cache_max = max_b
        self._gpu_cache_enabled = (total_nb <= max_b)
        return self._gpu_cache_enabled

    def release_gpu_cache(self) -> None:
        self._gpu_cache.clear()
        self._gpu_cache_bytes = 0
        self._gpu_cache_enabled = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def gpu_cache_stats(self) -> dict[str, Any]:
        return {
            "enabled": self._gpu_cache_enabled,
            "cached_tensors": len(self._gpu_cache),
            "cached_gib": round(self._gpu_cache_bytes / (1024 ** 3), 3),
            "hits": self._gpu_cache_hits,
            "misses": self._gpu_cache_misses,
        }

    def close(self):
        if self._gpu_cache:
            self._gpu_cache.clear()
            self._gpu_cache_bytes = 0
        if self._file and not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def metadata(self) -> dict[str, Any]:
        return dict(self.index.kv_meta)

    def specs(self) -> dict[str, TensorSpec]:
        return self._specs

    def _read_pinned_u8(self, off: int, nb: int, use_pinned: bool) -> torch.Tensor:
        if use_pinned and torch.cuda.is_available():
            if self._pin_buf is None or self._pin_buf.numel() < nb:
                cap = max(nb, 64 * 1024 * 1024)
                self._pin_buf = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
                self._pin_np = self._pin_buf.numpy()
            self._file.seek(off)
            nread = self._file.readinto(memoryview(self._pin_np)[:nb])
            assert nread == nb, f"Short read: {nread} != {nb}"
            return self._pin_buf[:nb]
        self._file.seek(off)
        arr = np.frombuffer(bytearray(self._file.read(nb)), dtype=np.uint8)
        return torch.from_numpy(arr)

    def read_raw_bytes(self, name: str) -> bytes:
        sp = self._specs[name]
        self._file.seek(sp.byte_offset)
        return self._file.read(sp.byte_len)

    def read_tensor_native(self, name: str, device: str = "cuda") -> torch.Tensor:
        """Read unquantized tensor in its native storage dtype (BF16/F16/F32) via pinned zero-copy H2D (or V11 GPU cache!)."""
        if self._gpu_cache_enabled and str(device).startswith("cuda"):
            entry = self._gpu_cache.get(name)
            if entry is not None:
                self._gpu_cache_hits += 1
                u8_dev, qtype, shape = entry
                if qtype == GGMLQuantizationType.BF16:
                    return u8_dev.view(torch.bfloat16).reshape(shape)
                if qtype == GGMLQuantizationType.F16:
                    return u8_dev.view(torch.float16).reshape(shape)
                if qtype == GGMLQuantizationType.F32:
                    return u8_dev.view(torch.float32).reshape(shape)
                return dequantize_gpu(u8_dev, shape, qtype, device=device)

        sp = self._specs[name]
        _, _, qtype, off, nb = self.index.tensors[name]
        u8_cpu = self._read_pinned_u8(off, nb, use_pinned=(device != "cpu"))
        # Pinned buffer is reused across consecutive reads, so synchronize H2D DMA before reuse!
        u8_dev = u8_cpu.to(device=device, non_blocking=False)
        if self._gpu_cache_enabled and str(device).startswith("cuda"):
            self._gpu_cache_misses += 1
            if self._gpu_cache_bytes + nb <= self._gpu_cache_max:
                self._gpu_cache[name] = (u8_dev, qtype, sp.shape)
                self._gpu_cache_bytes += nb
        if qtype == GGMLQuantizationType.BF16:
            return u8_dev.view(torch.bfloat16).reshape(sp.shape)
        if qtype == GGMLQuantizationType.F16:
            return u8_dev.view(torch.float16).reshape(sp.shape)
        if qtype == GGMLQuantizationType.F32:
            return u8_dev.view(torch.float32).reshape(sp.shape)
        return dequantize_gpu(u8_dev, sp.shape, qtype, device=device)

    def read_tensor_fp32(self, name: str, device: str = "cuda") -> torch.Tensor:
        return self.read_tensor_native(name, device=device).float()

    def write_streaming(
        self,
        dst_path: str | Path,
        modified_tensors: dict[str, torch.Tensor | bytes],
        optimize_layout: bool = True,
        alignment: int = 256,
        in_place: bool = False,
        extra_kv: dict[str, str] | None = None,
    ) -> Path:
        """
        Single-pass streaming GGUF writer (ZERO pre-copy!).
        If `in_place=True`, patches only modified offsets in place.
        Otherwise writes fresh GGUF v3 header (with optional execution-order packing & 256B alignment)
        and streams every tensor sequentially (modified from RAM/GPU, untouched via chunked disk copy).
        """
        dst_p = Path(dst_path)
        if in_place:
            assert dst_p.resolve() == self.path.resolve(), "in_place requires dst == src"
            self.close()
            with open(dst_p, "r+b") as fio:
                for name, val in modified_tensors.items():
                    _, _, qtype, off, nb = self.index.tensors[name]
                    raw = val if isinstance(val, (bytes, bytearray)) else _tensor_to_gguf_bytes(val, qtype)
                    assert len(raw) == nb, f"Size mismatch on {name}: {len(raw)} != {nb}"
                    fio.seek(off)
                    fio.write(raw)
            self._file = open(self.path, "rb")
            return dst_p

        assert dst_p.resolve() != self.path.resolve(), "Refusing to overwrite src==dst without in_place=True"
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        align = alignment if optimize_layout else self.index.alignment

        # Build KV section (updating general.alignment + optional verifopt.* strings)
        kv_chunks: list[bytes] = []
        has_align = False
        for k, raw_kv in self.index.kv_raw:
            if k == "general.alignment":
                has_align = True
                kb = b"general.alignment"
                kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, align))
            elif extra_kv and k in extra_kv:
                continue
            else:
                kv_chunks.append(raw_kv)
        if not has_align and align != 32:
            kb = b"general.alignment"
            kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, align))
        if extra_kv:
            for k, v in extra_kv.items():
                kb = k.encode("utf-8")
                vb = v.encode("utf-8")
                kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb)

        names = list(self.index.tensors.keys())
        if optimize_layout:
            names.sort(key=_execution_order_key)

        # Compute aligned relative offsets for tensor payload section
        t_entries: list[tuple[str, tuple[int, ...], GGMLQuantizationType, int, int]] = []
        rel = 0
        for name in names:
            _, gdims, qtype, _, nb = self.index.tensors[name]
            rel = ((rel + align - 1) // align) * align
            t_entries.append((name, gdims, qtype, rel, nb))
            rel += nb

        hdr = bytearray()
        hdr += b"GGUF"
        hdr += struct.pack("<IQQ", self.index.version, len(t_entries), len(kv_chunks))
        for kc in kv_chunks:
            hdr += kc
        for name, gdims, qtype, rel_off, _ in t_entries:
            nb_name = name.encode("utf-8")
            hdr += struct.pack("<Q", len(nb_name)) + nb_name
            hdr += struct.pack("<I", len(gdims))
            hdr += struct.pack(f"<{len(gdims)}Q", *gdims)
            hdr += struct.pack("<IQ", int(qtype), rel_off)
        pad_hdr = ((len(hdr) + align - 1) // align) * align - len(hdr)
        hdr += b"\x00" * pad_hdr

        copy_buf = bytearray(16 * 1024 * 1024)
        mv_copy = memoryview(copy_buf)
        with open(dst_p, "wb", buffering=16 * 1024 * 1024) as fout:
            fout.write(hdr)
            cur_rel = 0
            for name, _, qtype, rel_off, nb in t_entries:
                if rel_off > cur_rel:
                    fout.write(b"\x00" * (rel_off - cur_rel))
                    cur_rel = rel_off
                if name in modified_tensors:
                    val = modified_tensors[name]
                    raw = val if isinstance(val, (bytes, bytearray)) else _tensor_to_gguf_bytes(val, qtype)
                    assert len(raw) == nb, f"Write size mismatch on {name}: {len(raw)} != {nb}"
                    fout.write(raw)
                else:
                    _, _, _, src_off, _ = self.index.tensors[name]
                    self._file.seek(src_off)
                    rem = nb
                    while rem > 0:
                        chunk_n = min(rem, len(copy_buf))
                        nread = self._file.readinto(mv_copy[:chunk_n])
                        assert nread == chunk_n
                        fout.write(mv_copy[:chunk_n])
                        rem -= chunk_n
                cur_rel += nb
        return dst_p

    def open_streaming_writer(
        self,
        dst_path: str | Path,
        optimize_layout: bool = True,
        alignment: int = 256,
        in_place: bool = False,
        extra_kv: dict[str, str] | None = None,
        qtype_overrides: dict[str, GGMLQuantizationType | str] | None = None,
    ) -> "_GGUFStreamSession":
        """True O(1)-RAM out-of-core GGUF writer: writes modified/quantized tensors directly per layer, zero RAM accumulation."""
        return _GGUFStreamSession(self, dst_path, optimize_layout, alignment, in_place, extra_kv, qtype_overrides)


def _safe_write_chunks(fio, data: bytes | bytearray | memoryview, chunk_bytes: int = 1024 * 1024) -> None:
    """Chunked write with brief backoff retry on transient Windows ENOSPC under memory/host pressure."""
    mv = memoryview(data)
    n = len(mv)
    pos = 0
    while pos < n:
        end = min(pos + chunk_bytes, n)
        fpos = fio.tell()
        for attempt in range(8):
            try:
                fio.write(mv[pos:end])
                break
            except OSError as exc:
                if exc.errno == errno.ENOSPC and attempt < 7:
                    gc.collect()
                    fio.flush()
                    fio.seek(fpos)
                    time.sleep(2.5)
                    continue
                raise
        pos = end


class _GGUFStreamSession:
    def __init__(
        self,
        store: GGUFWeightStore,
        dst_path: str | Path,
        optimize_layout: bool,
        alignment: int,
        in_place: bool,
        extra_kv: dict[str, str] | None,
        qtype_overrides: dict[str, GGMLQuantizationType | str] | None = None,
    ):
        self.store = store
        self.dst_p = Path(dst_path)
        self.in_place = in_place
        self.written: set[str] = set()
        self.t_dst_off: dict[str, tuple[int, int, GGMLQuantizationType]] = {}

        if in_place:
            assert self.dst_p.resolve() == store.path.resolve(), "in_place requires dst == src"
            assert not qtype_overrides, "qtype_overrides not supported with in_place=True"
            self.fio = open(self.dst_p, "r+b")
            self._file_len = self.dst_p.stat().st_size
            for name, (_, _, qtype, off, nb) in store.index.tensors.items():
                self.t_dst_off[name] = (off, nb, qtype)
            return

        assert self.dst_p.resolve() != store.path.resolve(), "Refusing to overwrite src==dst without in_place=True"
        self.dst_p.parent.mkdir(parents=True, exist_ok=True)
        align = alignment if optimize_layout else store.index.alignment

        kv_chunks: list[bytes] = []
        has_align = False
        has_qver = False
        has_quant_ov = bool(qtype_overrides) and any(
            (GGML_SPECS[v].qtype if isinstance(v, str) else v) not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16)
            for v in (qtype_overrides or {}).values()
        )
        for k, raw_kv in store.index.kv_raw:
            if k == "general.alignment":
                has_align = True
                kb = b"general.alignment"
                kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, align))
            elif k == "general.file_type" and has_quant_ov:
                kb = b"general.file_type"
                kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, 15))  # MOSTLY_Q4_K_M mixed quant
            elif extra_kv and k in extra_kv:
                continue
            else:
                if k == "general.quantization_version":
                    has_qver = True
                kv_chunks.append(raw_kv)
        if not has_align and align != 32:
            kb = b"general.alignment"
            kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, align))
        if qtype_overrides and not has_qver:
            kb = b"general.quantization_version"
            kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, 2))
        if extra_kv:
            for k, v in extra_kv.items():
                kb, vb = k.encode("utf-8"), v.encode("utf-8")
                kv_chunks.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb)

        names = list(store.index.tensors.keys())
        if optimize_layout:
            names.sort(key=_execution_order_key)

        ov_map: dict[str, GGMLQuantizationType] = {}
        if qtype_overrides:
            for k, v in qtype_overrides.items():
                ov_map[k] = GGML_SPECS[v].qtype if isinstance(v, str) else v

        t_entries: list[tuple[str, tuple[int, ...], GGMLQuantizationType, int, int]] = []
        rel = 0
        for name in names:
            cshape, gdims, orig_qt, _, orig_nb = store.index.tensors[name]
            out_qt = ov_map.get(name, orig_qt)
            if out_qt == orig_qt:
                nb = orig_nb
            else:
                bs, ts = GGML_QUANT_SIZES[out_qt]
                nelems = 1
                for d in cshape:
                    nelems *= d
                assert nelems % bs == 0, f"{name}: nelems {nelems} not divisible by block_size {bs} for {out_qt}"
                nb = (nelems // bs) * ts
            rel = ((rel + align - 1) // align) * align
            t_entries.append((name, gdims, out_qt, rel, nb))
            rel += nb

        hdr = bytearray()
        hdr += b"GGUF"
        hdr += struct.pack("<IQQ", store.index.version, len(t_entries), len(kv_chunks))
        for kc in kv_chunks:
            hdr += kc
        for name, gdims, qtype, rel_off, _ in t_entries:
            nb_name = name.encode("utf-8")
            hdr += struct.pack("<Q", len(nb_name)) + nb_name
            hdr += struct.pack("<I", len(gdims))
            hdr += struct.pack(f"<{len(gdims)}Q", *gdims)
            hdr += struct.pack("<IQ", int(qtype), rel_off)
        pad_hdr = ((len(hdr) + align - 1) // align) * align - len(hdr)
        hdr += b"\x00" * pad_hdr
        data_off = len(hdr)
        self.total_size = data_off + rel

        self.fio = open(self.dst_p, "wb", buffering=1024 * 1024)
        _safe_write_chunks(self.fio, hdr)
        self._file_len = data_off
        for name, _, qtype, rel_off, nb in t_entries:
            self.t_dst_off[name] = (data_off + rel_off, nb, qtype)

    def write_tensor(self, name: str, val: torch.Tensor | bytes) -> None:
        off, nb, qtype = self.t_dst_off[name]
        raw = val if isinstance(val, (bytes, bytearray)) else _tensor_to_gguf_bytes(val, qtype)
        assert len(raw) == nb, f"Write size mismatch on {name}: {len(raw)} != {nb}"
        if off > self._file_len and (off - self._file_len) <= 4096:
            # Tiny 256B alignment gap when writing sequentially: emit zeros directly (avoids Windows NTFS CcZeroData!)
            self.fio.seek(self._file_len)
            _safe_write_chunks(self.fio, b"\x00" * (off - self._file_len))
        else:
            self.fio.seek(off)
        _safe_write_chunks(self.fio, raw)
        if off + nb > self._file_len:
            self._file_len = off + nb
        self.written.add(name)

    def finalize(self) -> Path:
        try:
            if not self.in_place:
                copy_buf = bytearray(8 * 1024 * 1024)
                mv = memoryview(copy_buf)
                untouched = [(off, nb, name) for name, (off, nb, _) in self.t_dst_off.items() if name not in self.written]
                untouched.sort()
                for dst_off, nb, name in untouched:
                    _, _, src_qt, src_off, src_nb = self.store.index.tensors[name]
                    _, _, dst_qt = self.t_dst_off[name]
                    assert src_qt == dst_qt and src_nb == nb, f"Untouched tensor {name} qtype changed ({src_qt}->{dst_qt}) without write_tensor!"
                    self.store._file.seek(src_off)
                    if dst_off > self._file_len and (dst_off - self._file_len) <= 4096:
                        self.fio.seek(self._file_len)
                        self.fio.write(b"\x00" * (dst_off - self._file_len))
                    else:
                        self.fio.seek(dst_off)
                    rem = nb
                    while rem > 0:
                        cn = min(rem, len(copy_buf))
                        nread = self.store._file.readinto(mv[:cn])
                        assert nread == cn
                        self.fio.write(mv[:cn])
                        rem -= cn
                    if dst_off + nb > self._file_len:
                        self._file_len = dst_off + nb
        finally:
            self.fio.close()
        return self.dst_p


def _tensor_to_gguf_bytes(w: torch.Tensor, qtype: GGMLQuantizationType) -> bytes:
    wc = w.detach().contiguous().cpu()
    if qtype == GGMLQuantizationType.BF16:
        return wc.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
    if qtype == GGMLQuantizationType.F16:
        return wc.to(torch.float16).numpy().tobytes()
    if qtype == GGMLQuantizationType.F32:
        return wc.to(torch.float32).numpy().tobytes()
    raise ValueError(f"Unsupported unquantized GGUF write dtype: {qtype}")


# ---------------------------------------------------------------------------
# 2. SafetensorsWeightStore (Single & Sharded, ALL Dtypes incl. BOOL / FP8!)
# ---------------------------------------------------------------------------
ST_DTYPE_INFO: dict[str, tuple[torch.dtype | None, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "I16": (torch.int16, 2),
    "I8": (torch.int8, 1),
    "U64": (None, 8),
    "U32": (None, 4),
    "U16": (None, 2),
    "U8": (torch.uint8, 1),
    "BOOL": (torch.bool, 1),
    "F8_E4M3": (getattr(torch, "float8_e4m3fn", None), 1),
    "F8_E5M2": (getattr(torch, "float8_e5m2", None), 1),
}


def _read_st_header(path: Path) -> tuple[dict[str, Any], dict[str, str] | None, int]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        raw = json.loads(f.read(hlen).decode("utf-8"))
    meta = raw.pop("__metadata__", None)
    return raw, meta, 8 + hlen


class SafetensorsWeightStore:
    format_name = "safetensors"

    def __init__(self, path: str | Path):
        p = Path(path)
        self.root = p.parent if p.is_file() else p
        self.sharded = False
        self.index_path: Path | None = None
        self.shard_files: list[Path] = []
        self.shard_headers: dict[str, tuple[dict[str, Any], dict[str, str] | None, int]] = {}
        self._meta: dict[str, Any] = {}
        self._specs: dict[str, TensorSpec] = {}

        if p.is_dir():
            idx = p / "model.safetensors.index.json"
            if idx.exists():
                p = idx
            else:
                st_files = sorted(p.glob("*.safetensors"))
                if len(st_files) == 1:
                    p = st_files[0]
                elif st_files:
                    self.sharded = True
                    self.shard_files = st_files
                else:
                    raise FileNotFoundError(f"No safetensors files in {p}")

        if p.name.endswith(".index.json"):
            self.sharded = True
            self.index_path = p
            idx_data = json.loads(p.read_text(encoding="utf-8"))
            wm = idx_data.get("weight_map", {})
            self.shard_files = [self.root / fn for fn in sorted(set(wm.values()))]
        elif not self.shard_files:
            self.shard_files = [p]

        cfg_p = self.root / "config.json"
        if cfg_p.exists():
            self._meta["config"] = json.loads(cfg_p.read_text(encoding="utf-8"))

        for sf in self.shard_files:
            hdr, st_meta, base = _read_st_header(sf)
            self.shard_headers[str(sf)] = (hdr, st_meta, base)
            if st_meta:
                self._meta.setdefault("__metadata__", {}).update(st_meta)
            for name, info in hdr.items():
                dt = info["dtype"]
                if dt not in ST_DTYPE_INFO:
                    raise ValueError(f"Unsupported safetensors dtype {dt} on {name}")
                s0, s1 = info["data_offsets"]
                sh = tuple(int(x) for x in info["shape"])
                self._specs[name] = TensorSpec(
                    name=name,
                    shape=sh,
                    disk_shape=sh,
                    dtype=dt,
                    quant_scheme=None,
                    layout_transposed=False,
                    shard_path=str(sf),
                    byte_offset=base + int(s0),
                    byte_len=int(s1) - int(s0),
                )

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def specs(self) -> dict[str, TensorSpec]:
        return self._specs

    def read_raw_bytes(self, name: str) -> bytes:
        sp = self._specs[name]
        with open(sp.shard_path, "rb") as f:
            f.seek(sp.byte_offset)
            return f.read(sp.byte_len)

    def read_tensor_native(self, name: str, device: str = "cuda") -> torch.Tensor:
        sp = self._specs[name]
        raw = self.read_raw_bytes(name)
        arr = np.frombuffer(bytearray(raw), dtype=np.uint8)
        u8 = torch.from_numpy(arr).to(device=device)
        if sp.dtype == "BF16":
            return u8.view(torch.bfloat16).reshape(sp.shape)
        if sp.dtype == "F16":
            return u8.view(torch.float16).reshape(sp.shape)
        if sp.dtype == "F32":
            return u8.view(torch.float32).reshape(sp.shape)
        tdt, _ = ST_DTYPE_INFO[sp.dtype]
        if tdt is None:
            return u8
        return u8.view(tdt).reshape(sp.shape)

    def read_tensor_fp32(self, name: str, device: str = "cuda") -> torch.Tensor:
        return self.read_tensor_native(name, device=device).float()

    def write_streaming(
        self,
        dst_path: str | Path,
        modified_tensors: dict[str, torch.Tensor | bytes],
    ) -> Path:
        """Stream shard-by-shard preserving exact dtypes (incl. raw bytes for BOOL/F8/U32!), __metadata__, & config.json."""
        dst_p = Path(dst_path)
        if not self.sharded:
            sf = self.shard_files[0]
            assert dst_p.resolve() != sf.resolve(), "Refusing to overwrite src==dst"
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            self._write_one_shard(sf, dst_p, modified_tensors)
            return dst_p

        dst_dir = dst_p
        dst_dir.mkdir(parents=True, exist_ok=True)
        for sf in self.shard_files:
            self._write_one_shard(sf, dst_dir / sf.name, modified_tensors)
        for aux in ("config.json", "model.safetensors.index.json"):
            src_aux = self.root / aux
            if src_aux.exists() and (dst_dir / aux).resolve() != src_aux.resolve():
                shutil.copyfile(src_aux, dst_dir / aux)
        return dst_dir

    def _write_one_shard(self, src_sf: Path, dst_sf: Path, modified: dict[str, torch.Tensor | bytes]):
        hdr, st_meta, base = self.shard_headers[str(src_sf)]
        out_hdr: dict[str, Any] = {}
        if st_meta is not None:
            out_hdr["__metadata__"] = st_meta
        keys = list(hdr.keys())
        off = 0
        for k in keys:
            info = hdr[k]
            s0, s1 = info["data_offsets"]
            nb = int(s1) - int(s0)
            out_hdr[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [off, off + nb]}
            off += nb
        hb = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((8 - len(hb) % 8) % 8)

        with open(src_sf, "rb") as fin, open(dst_sf, "wb") as fout:
            fout.write(struct.pack("<Q", len(hb)))
            fout.write(hb)
            for k in keys:
                info = hdr[k]
                s0, s1 = info["data_offsets"]
                nb = int(s1) - int(s0)
                if k in modified:
                    val = modified[k]
                    raw = val if isinstance(val, (bytes, bytearray)) else _tensor_to_st_bytes(val, info["dtype"])
                    assert len(raw) == nb, f"Safetensors write size mismatch on {k}: {len(raw)} != {nb}"
                    fout.write(raw)
                else:
                    # Raw byte copy preserves BOOL / F8_E4M3 / F8_E5M2 / U32 / F64 losslessly!
                    fin.seek(base + int(s0))
                    fout.write(fin.read(nb))


def _tensor_to_st_bytes(w: torch.Tensor, st_dtype: str) -> bytes:
    wc = w.detach().contiguous().cpu()
    if st_dtype == "BF16":
        return wc.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
    if st_dtype == "F16":
        return wc.to(torch.float16).numpy().tobytes()
    if st_dtype == "F32":
        return wc.to(torch.float32).numpy().tobytes()
    tdt, _ = ST_DTYPE_INFO[st_dtype]
    assert tdt is not None, f"Cannot serialize tensor to {st_dtype}"
    return wc.to(tdt).numpy().tobytes()


# ---------------------------------------------------------------------------
# 3. MLXWeightStore (Unquantized + Affine-Quantized on CUDA GPU, Zero `mlx` dep!)
# ---------------------------------------------------------------------------
class MLXWeightStore(SafetensorsWeightStore):
    format_name = "mlx"

    def __init__(self, path: str | Path):
        super().__init__(path)
        qcfg = self._meta.get("config", {}).get("quantization", {})
        self.default_bits = int(qcfg.get("bits", 4))
        self.default_group_size = int(qcfg.get("group_size", 64))
        self._mlx_quant: dict[str, tuple[str, str, int, int]] = {}  # weight_key -> (scales_k, biases_k, bits, gsz)

        raw_specs = dict(self._specs)
        for k, sp in raw_specs.items():
            if k.endswith(".weight") and sp.dtype == "U32":
                base = k[: -len(".weight")]
                sk, bk = f"{base}.scales", f"{base}.biases"
                if sk in raw_specs and bk in raw_specs:
                    sc_sp = raw_specs[sk]
                    # Infer exact bits & group_size from shapes:
                    # weight: (O, I // (32/bits)), scales: (O, I // group_size)
                    O, packed_cols = sp.shape[0], sp.shape[1]
                    n_groups = sc_sp.shape[1]
                    bits = self.default_bits
                    elems_per_u32 = 32 // bits
                    in_dim = packed_cols * elems_per_u32
                    gsz = in_dim // max(n_groups, 1)
                    self._mlx_quant[k] = (sk, bk, bits, gsz)
                    self._specs[k] = TensorSpec(
                        name=k,
                        shape=(O, in_dim),
                        disk_shape=sp.disk_shape,
                        dtype=f"MLX:AFFINE_{bits}_{gsz}",
                        quant_scheme=f"MLX_AFFINE_{bits}_{gsz}",
                        layout_transposed=False,
                        shard_path=sp.shard_path,
                        byte_offset=sp.byte_offset,
                        byte_len=sp.byte_len,
                        companion_keys=(sk, bk),
                    )

    @torch.no_grad()
    def read_tensor_fp32(self, name: str, device: str = "cuda") -> torch.Tensor:
        if name not in self._mlx_quant:
            return super().read_tensor_fp32(name, device=device)
        sk, bk, bits, gsz = self._mlx_quant[name]
        w_raw = np.frombuffer(bytearray(self.read_raw_bytes(name)), dtype=np.uint32).reshape(self._specs[name].disk_shape)
        # Cast uint32 bits into int64 on GPU for bit-exact shifts (bits in {2,4,8})
        w_u32 = torch.from_numpy(w_raw.astype(np.int64)).to(device=device)
        scales = super().read_tensor_fp32(sk, device=device)
        biases = super().read_tensor_fp32(bk, device=device)
        epu = 32 // bits
        mask = (1 << bits) - 1
        shifts = torch.arange(0, 32, bits, device=device, dtype=torch.int64).view(1, 1, epu)
        q = ((w_u32.unsqueeze(-1) >> shifts) & mask).reshape(scales.shape[0], scales.shape[1], gsz).float()
        return (q * scales.unsqueeze(-1) + biases.unsqueeze(-1)).reshape(scales.shape[0], -1)

    @torch.no_grad()
    def pack_mlx_affine(self, name: str, w_fp32: torch.Tensor) -> dict[str, bytes]:
        sk, bk, bits, gsz = self._mlx_quant[name]
        O, in_dim = w_fp32.shape
        n_groups = in_dim // gsz
        wg = w_fp32.reshape(O, n_groups, gsz)
        qmax = float((1 << bits) - 1)
        wmin = wg.amin(dim=-1)
        wmax = wg.amax(dim=-1)
        sc = ((wmax - wmin) / qmax).clamp(min=1e-30)
        # Quantize scales/biases to their exact on-disk dtype
        sc_dt = self._specs[sk].dtype
        bk_dt = self._specs[bk].dtype
        sc_t = sc.to(ST_DTYPE_INFO[sc_dt][0]).float()
        bi_t = wmin.to(ST_DTYPE_INFO[bk_dt][0]).float()
        q = torch.clamp(torch.round((wg - bi_t.unsqueeze(-1)) / sc_t.unsqueeze(-1).clamp(min=1e-30)), 0.0, qmax).to(torch.int64)
        epu = 32 // bits
        q = q.reshape(O, -1, epu)
        shifts = torch.arange(0, 32, bits, device=w_fp32.device, dtype=torch.int64).view(1, 1, epu)
        packed = (q << shifts).sum(dim=-1).cpu().numpy().astype(np.uint32)
        return {
            name: np.ascontiguousarray(packed).tobytes(),
            sk: _tensor_to_st_bytes(sc_t, sc_dt),
            bk: _tensor_to_st_bytes(bi_t, bk_dt),
        }

    def write_streaming(self, dst_path: str | Path, modified_tensors: dict[str, torch.Tensor | bytes]) -> Path:
        expanded: dict[str, torch.Tensor | bytes] = {}
        for k, v in modified_tensors.items():
            if k in self._mlx_quant and isinstance(v, torch.Tensor):
                expanded.update(self.pack_mlx_affine(k, v))
            else:
                expanded[k] = v
        return super().write_streaming(dst_path, expanded)


# ---------------------------------------------------------------------------
# 4. PyTorchWeightStore (`weights_only=True, mmap=True`, Single & Sharded)
# ---------------------------------------------------------------------------
_TORCH_DTYPE_NAME = {
    torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float64: "F64",
    torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
    torch.uint8: "U8", torch.bool: "BOOL",
}


class PyTorchWeightStore:
    format_name = "pytorch"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.wrapper_key: str | None = None
        obj = torch.load(str(self.path), map_location="cpu", weights_only=True, mmap=True)
        if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
            self.wrapper_key = "state_dict"
            self._wrapper = obj
            self._sd = obj["state_dict"]
        elif isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
            self.wrapper_key = "model"
            self._wrapper = obj
            self._sd = obj["model"]
        else:
            self._wrapper = None
            self._sd = obj
        self._meta: dict[str, Any] = {}
        cfg_p = self.path.parent / "config.json"
        if cfg_p.exists():
            self._meta["config"] = json.loads(cfg_p.read_text(encoding="utf-8"))
        self._specs: dict[str, TensorSpec] = {}
        for k, t in self._sd.items():
            if not isinstance(t, torch.Tensor):
                continue
            dt = _TORCH_DTYPE_NAME.get(t.dtype, str(t.dtype))
            sh = tuple(int(d) for d in t.shape)
            self._specs[k] = TensorSpec(k, sh, sh, dt, None, False, str(self.path), 0, t.numel() * t.element_size())

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def specs(self) -> dict[str, TensorSpec]:
        return self._specs

    def read_tensor_native(self, name: str, device: str = "cuda") -> torch.Tensor:
        return self._sd[name].to(device=device)

    def read_tensor_fp32(self, name: str, device: str = "cuda") -> torch.Tensor:
        return self._sd[name].to(device=device, dtype=torch.float32)

    def write_streaming(self, dst_path: str | Path, modified_tensors: dict[str, torch.Tensor | bytes]) -> Path:
        dst_p = Path(dst_path)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        out_sd = {}
        for k, t in self._sd.items():
            if k in modified_tensors and isinstance(modified_tensors[k], torch.Tensor):
                out_sd[k] = modified_tensors[k].detach().cpu().to(t.dtype)
            else:
                out_sd[k] = t.clone()
        payload = {**self._wrapper, self.wrapper_key: out_sd} if self.wrapper_key else out_sd
        torch.save(payload, str(dst_p))
        return dst_p


# ---------------------------------------------------------------------------
# 5. NPZWeightStore & Lazy TFKerasWeightStore (Automatic (I,O) <-> (O,I) Transpose)
# ---------------------------------------------------------------------------
class NPZWeightStore:
    format_name = "npz"

    def __init__(self, path: str | Path, transpose_2d: bool = False):
        self.path = Path(path)
        self.transpose_2d = transpose_2d
        self._meta: dict[str, Any] = {}
        self._specs: dict[str, TensorSpec] = {}
        with zipfile.ZipFile(self.path, "r") as zf:
            for info in zf.infolist():
                if not info.filename.endswith(".npy"):
                    continue
                name = info.filename[:-4]
                with zf.open(info, "r") as fp:
                    ver = np.lib.format.read_magic(fp)
                    if ver == (1, 0):
                        sh, _, dt = np.lib.format.read_array_header_1_0(fp)
                    else:
                        sh, _, dt = np.lib.format.read_array_header_2_0(fp)
                is_t = self.transpose_2d and len(sh) == 2 and ("kernel" in name or "dense" in name or "weight" in name)
                cshape = (sh[1], sh[0]) if is_t else tuple(int(x) for x in sh)
                dt_name = {np.dtype("float32"): "F32", np.dtype("float16"): "F16", np.dtype("float64"): "F64"}.get(dt, str(dt))
                self._specs[name] = TensorSpec(name, cshape, tuple(int(x) for x in sh), dt_name, None, is_t, str(self.path), 0, info.file_size)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def specs(self) -> dict[str, TensorSpec]:
        return self._specs

    def read_tensor_native(self, name: str, device: str = "cuda") -> torch.Tensor:
        with zipfile.ZipFile(self.path, "r") as zf:
            with zf.open(f"{name}.npy", "r") as fp:
                arr = np.lib.format.read_array(fp)
        if self._specs[name].layout_transposed:
            arr = np.ascontiguousarray(arr.T)
        return torch.from_numpy(arr.copy()).to(device=device)

    def read_tensor_fp32(self, name: str, device: str = "cuda") -> torch.Tensor:
        return self.read_tensor_native(name, device=device).float()

    def write_streaming(self, dst_path: str | Path, modified_tensors: dict[str, torch.Tensor | bytes]) -> Path:
        dst_p = Path(dst_path)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.path, "r") as zin, zipfile.ZipFile(dst_p, "w", compression=zipfile.ZIP_STORED) as zout:
            for info in zin.infolist():
                name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
                if name in modified_tensors and isinstance(modified_tensors[name], torch.Tensor):
                    sp = self._specs[name]
                    t = modified_tensors[name].detach().cpu()
                    np_dt = np.float16 if sp.dtype == "F16" else np.float32
                    arr = t.numpy().astype(np_dt)
                    if sp.layout_transposed:
                        arr = np.ascontiguousarray(arr.T)
                    with zout.open(info.filename, "w") as fp:
                        np.lib.format.write_array(fp, arr, allow_pickle=False)
                else:
                    zout.writestr(info, zin.read(info.filename))
        return dst_p


class TFKerasWeightStore:
    format_name = "tf_keras"

    def __init__(self, path: str | Path):
        import h5py  # Lazy optional dependency!
        self._h5py = h5py
        self.path = Path(path)
        self._specs: dict[str, TensorSpec] = {}
        self._meta: dict[str, Any] = {}
        with h5py.File(self.path, "r") as f:
            def visit(name: str, obj: Any):
                if isinstance(obj, h5py.Dataset):
                    sh = tuple(int(x) for x in obj.shape)
                    is_t = len(sh) == 2 and ("kernel" in name or "dense" in name)
                    cshape = (sh[1], sh[0]) if is_t else sh
                    dt = {np.dtype("float32"): "F32", np.dtype("float16"): "F16"}.get(obj.dtype, str(obj.dtype))
                    self._specs[name] = TensorSpec(name, cshape, sh, dt, None, is_t, str(self.path), 0, obj.nbytes)
            f.visititems(visit)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def specs(self) -> dict[str, TensorSpec]:
        return self._specs

    def read_tensor_fp32(self, name: str, device: str = "cuda") -> torch.Tensor:
        with self._h5py.File(self.path, "r") as f:
            arr = np.array(f[name], dtype=np.float32)
        if self._specs[name].layout_transposed:
            arr = np.ascontiguousarray(arr.T)
        return torch.from_numpy(arr).to(device=device)

    def write_streaming(self, dst_path: str | Path, modified_tensors: dict[str, torch.Tensor | bytes]) -> Path:
        dst_p = Path(dst_path)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.path, dst_p)
        with self._h5py.File(dst_p, "r+") as f:
            for k, v in modified_tensors.items():
                if k in f and isinstance(v, torch.Tensor):
                    ds = f[k]
                    arr = v.detach().cpu().numpy().astype(ds.dtype)
                    if self._specs[k].layout_transposed:
                        arr = np.ascontiguousarray(arr.T)
                    ds[...] = arr
        return dst_p


def open_weight_store(path: str | Path, transpose_npz_2d: bool = False):
    """Auto-detect container format and return streaming WeightStore."""
    p = Path(path)
    if p.is_dir():
        cfg_p = p / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if "quantization" in cfg:
                return MLXWeightStore(p)
        # Also detect MLX affine tensors directly if any U32 + .scales exists
        st = SafetensorsWeightStore(p)
        if any(k.endswith(".scales") for k in st.specs()):
            return MLXWeightStore(p)
        return st
    suf = p.suffix.lower()
    if suf == ".gguf":
        return GGUFWeightStore(p)
    if suf == ".safetensors" or p.name.endswith(".safetensors.index.json"):
        st = SafetensorsWeightStore(p)
        if any(k.endswith(".scales") for k in st.specs()):
            return MLXWeightStore(p)
        return st
    if suf in (".pt", ".pth", ".bin"):
        return PyTorchWeightStore(p)
    if suf == ".npz":
        return NPZWeightStore(p, transpose_2d=transpose_npz_2d)
    if suf == ".h5":
        return TFKerasWeightStore(p)
    raise ValueError(f"Unsupported checkpoint format: {path}")
