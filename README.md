<p align="center">
  <strong>English</strong> | <a href="README.ja.md">日本語</a>
</p>

# VerifOpt

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Why3 Proofs](https://img.shields.io/badge/Why3_Formal_Proofs-139%2F139_Valid_(0_Axioms)-16a34a.svg)](proofs/verifopt_complete.mlw)
[![Rust Zero-Crate](https://img.shields.io/badge/Rust-Zero_External_Crates-f97316.svg)](Cargo.toml)

**Formally verified, zero-dependency Rust + C-ABI training & inference weight optimizer with a unified CLI, C-ABI header, and optional FastAPI WebUI.**

| Path | Role | Runtime |
|---|---|---|
| [`verifopt-core/`](verifopt-core/) | Zero-crate Rust C-ABI numerical & mixed-quantization core (`cdylib` + `rlib`): Blackwell Block-32 MXFP8 (`VEC32_UE8M0`) + unbiased 20-bit SR-E4M3FN, 128×4 UE8M0 tile swizzle, exact E8M0 Po2 SwiGLU equilibration, zero-subnormal SR-BF16, Cayley $SO(d)$ rotation, Cholesky-LDLQ, Fair Fisher floor, spectral-ball cap, vitality audit, Graham-scan Pareto / 2D-MCKP solvers, 9-format MT GGML codec | Pure Rust (0 external crates) |
| [`verifopt-train/`](verifopt-train/) | Model-agnostic Rust + C-ABI training engine (`cdylib` + `rlib`): single-pass SR-BF16 / Kahan-BF16 (`3.05 B/p`) & resident Block-32 MXFP8 + 20-bit SR (`2.08 B/p`) weights, MXFP8 momentum & gradient accumulator (`1.03125 B/p`), Adafactor `v1`/`v2`, declarative SSA optimizer graph + StableHLO/PJRT C-ABI emitter (`tf.aliasing_output` zero-copy buffer donation), exact/bounded/activity-coupled lazy-decay sparse banks, ZeRO-1 row sharding, Po2 SwiGLU equilibration with state transport, round-robin spectral-ball cap, Fair domain weights, PI zero-sum box projection, lossless SwiGLU density compaction (`.npz` / `.safetensors` / `.vopt`) | Pure Rust (0 external crates) |
| [`verifopt-inference/`](verifopt-inference/) | Streaming O(1)-RAM GGUF / Safetensors / `.vopt` / 3DGS `.ply` engine (`cdylib` + `rlib`): Level-0 bit-exact Po2 + 256B atomic GGUF writer, Levels 1–4 Fair Pareto/2D-MCKP mixed quantizer, lossless SwiGLU density compaction, Zero-TCB parallel disk verifier (`disk-exact` / `disk-quant` / `.vcert` + SHA-256 Merkle), and thin FastAPI WebUI (`webui/`) | Pure Rust + thin FastAPI WebUI (`ctypes` C-ABI, 0 ML framework deps) |
| [`verifopt-cli/`](verifopt-cli/) | Unified native CLI binary (`verifopt`): `sysinfo`, `inspect`, `optimize`, `verify`, `density`, `train-selftest`, `train-bench`, `train-density`, `train-graph` | Pure Rust (0 external crates) |
| [`include/verifopt_abi.h`](include/verifopt_abi.h) | Single unified C99 ABI header exposing `vo_*` (core), `verifopt_train_*` (train), and `verifopt_inf_*` (inference) | C99 / C++ / FFI |
| [`proofs/`](proofs/) | Unified Why3 + Z3 formal verification suite (`verifopt_complete.mlw`, **12 modules, 139 / 139 Valid, 0 axioms**) including C-extractable Zero-TCB checker core | Why3 + Z3 (Docker) |

## Structural Safeguards Against Dead Neurons, Dead Weights & Silent Bugs

VerifOpt eliminates common training and post-training failure modes structurally through Rust type safety (`PrecisionPolicy`, `SparseDecayPolicy`) and Why3 formal invariants:

- **Unbiased 20-bit Stochastic Rounding (SR-E4M3FN & Zero-Subnormal SR-BF16)**: prevents small updates from stalling to zero in low-precision resident weights (`E[Q_SR(x)] = x`, bounded away from E4M3FN NaN `0x7F` and BF16 subnormals `|x| < 2^-126`).
- **Zero-Mantissa-Touch Exact E8M0 Po2 SwiGLU Equilibration**: balances `W_up` / `W_down` dynamic ranges strictly via E8M0 integer exponent shifts (`k_min..k_max`) without touching mantissas, preventing gate/down scale collapse while preserving exact bilinear invariance.
- **Activity-Coupled & Bounded Lazy-Decay Sparse Updates**: protects idle slices in MoE experts and sparse memory banks from over-decaying to zero, with algebraic parity against dense stepping and exact checkpoint flushing.
- **Orthogonal-Bulk Spectral-Ball Cap (1/32 Round-Robin)**: bounds top-1 singular growth while preserving the orthogonal bulk, preventing rank-1 collapse and dead capacity.
- **Matrix Vitality Auditor (`VoVitalityReport`) & Lossless SwiGLU Density Compaction**: flags dead/saturated channels and subnormal leakage at runtime; compacts exact-zero SwiGLU neurons with verified cosine `1.000000`.
- **Zero-TCB Independent Verification**: disk-byte Merkle SHA-256 + Why3-extracted C verification logic (`verif_core_extracted.c`) verifies outputs independently of the optimizer.

## Quick Start

### 1. Build & Test the Zero-Dependency Rust Workspace

```bash
cargo build --release --workspace
cargo test --release --workspace
```

Outputs in `target/release/`:
- CLI binary: `verifopt` (`verifopt.exe` on Windows)
- Shared C-ABI libraries: `verifopt_core`, `verifopt_train`, `verifopt_inference` (`.dll` / `.so` / `.dylib`) + unified header [`include/verifopt_abi.h`](include/verifopt_abi.h)

### 2. Unified Native CLI (`verifopt`)

```bash
# Hardware & Why3 certificate summary
./target/release/verifopt sysinfo --json

# Inspect GGUF / Safetensors (single or sharded) / VOPT / 3DGS .ply
./target/release/verifopt inspect path/to/model.gguf --json

# Level 0 lossless Po2 equilibration (or 3DGS Morton + quaternion canonicalization)
./target/release/verifopt optimize --src path/to/model.gguf --out path/to/out_l0.gguf --level 0

# Domain-Fair Pareto mixed quantization (O(1)-RAM streaming GGUF writer + Zero-TCB verify)
./target/release/verifopt optimize \
  --src path/to/model.gguf --out path/to/out_pareto.gguf --level 2 --dynamic-quant pareto --target-bpw 4.74

# Standalone Zero-TCB disk verification (auto / witness / disk-exact / disk-quant)
./target/release/verifopt verify --src path/to/src.gguf --dst path/to/out.gguf --mode auto --threads 16

# Lossless SwiGLU dead-neuron density compaction (unquantized GGUF / Safetensors)
./target/release/verifopt density --src path/to/model-bf16.gguf --out path/to/model-dense.gguf

# Training engine self-test, CPU throughput benchmark, and checkpoint density compaction
./target/release/verifopt train-selftest
./target/release/verifopt train-bench --steps 20 --hidden 512
./target/release/verifopt train-density --src ffn.npz --out ffn_dense.npz
```

### 3. Local WebUI (Thin FastAPI Layer over Rust C-ABI)

The WebUI requires only `fastapi`, `uvicorn`, and `pydantic` (zero ML framework dependencies) and calls `verifopt_inference` directly over `ctypes`.

```bash
pip install -r verifopt-inference/webui/requirements.txt
# Windows (PowerShell 5.1+)
.\verifopt-inference\webui\start_webui.ps1
# Linux / macOS
./verifopt-inference/webui/start_webui.sh
# Or directly:
python verifopt-inference/webui/server.py --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` (EN / JA / ZH / KO UI, light/dark theme, live SSE progress, downloadable JSON certificates). See [`verifopt-inference/webui/README.md`](verifopt-inference/webui/README.md).

### 4. Reproduce Why3 Formal Proofs (139 / 139 Valid, 0 Axioms)

```bash
docker build -t verifopt-why3:latest -f proofs/Dockerfile proofs
docker run --rm -v "$(pwd)/proofs:/work" verifopt-why3:latest \
  prove -P z3 -a split_vc -t 10 /work/verifopt_complete.mlw
```

## Benchmarks & Verification Results (v0.1)

### Native Rust + C-ABI Verification Summary (100% CPU-only)

| Check | Measured Result |
|---|---|
| **Why3 Formal Proofs (`proofs/verifopt_complete.mlw`)** | **139 / 139 Valid** (128 theorem VCs + 11 C-audit VCs across 12 modules), **0 axioms**, **0 `real./.`**, EXIT 0 |
| **Rust Workspace (`cargo test --release --workspace`)** | **19 / 19 PASS**, **0 compiler warnings**, **0 external crates** |
| **LFM3-1.7B Streaming Pareto Quantization (CPU, `target_bpw=4.74`)** | **984.66 MiB** (vs Official `Q4_K_M` `1,048.69 MiB`, `-6.1%`), achieved **4.7778 bpw**, **39.83 s** end-to-end CPU (O(1) RAM), Zero-TCB `disk-quant` **154 / 154 PASS** (`7,149,376` blocks, `0` NaN/Inf, `1.56 s`) |
| **WebUI + LFM3-1.7B Live HTTP/SSE Verification (CPU)** | `pytest webui/test_webui.py` **12 / 12 PASS** + live `/api/inspect`, `/api/verify` (`7,139,520` blocks, `1.69 s`), `/api/jobs` SSE + certificate (`2.46 s`, `verified=true`) |
| **Rust Training Engine (`verifopt train-bench --hidden 512`)** | **BF16-SR + MXFP8 momentum**: `2.10 ms/step` (**250.2 M params/s**, `3.05 B/p`); **Resident MXFP8 + 20-bit SR**: `2.08 ms/step` (**252.3 M params/s**, `2.08 B/p`); MXFP8 grad accum: `1.03125 B/p` |
| **Lossless Density Optimization** | Exact-zero SwiGLU neuron compaction with measured cosine **`1.000000000`** (`exact=true`); quantized models safely skipped |

### Reference GPU Benchmarks (`n = 5`, RTX 5070 Ti)

Full LLM, KV-cache, Diffusion, and 3DGS reference results and plots are documented in [`verifopt-inference/README.md`](verifopt-inference/README.md).

| Family & Model | Size (MiB) | 4-Dom OOD KLD (JA) | WT2 KLD / Top-1 | GPQA (%) | Multi-IF (%) | `pp512` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LFM3-1.7B Official `Q4_K_M` *(ref)* | 1,048.7 | `0.1342` (`0.2036`) | `0.1156` / 83.3% | 37.19±3.89 | 52.89±2.73 | 25,922 *(ref)* | 436.1 *(ref)* |
| **LFM3 VerifOpt L1 Accuracy** | 1,019.0 | **`0.0495` (`0.0645`)** | **`0.0458` / 88.8%** | **42.50±3.73** | **54.33±2.24** | 27,017 (+4.2%) | 433.6 (-0.6%) |
| **LFM3 VerifOpt L2 SpeedBal** | 992.2 | `0.0903` (`0.1050`) | `0.1368` / 81.4% | 39.37±5.11 | 53.33±4.21 | 30,060 (**+16.0%**) | 455.7 (**+4.5%**) |
| **LFM3 VerifOpt L3 Turbo** | 946.8 | `0.1298` (`0.1570`) | `0.1921` / 78.2% | 36.56±2.84 | 49.78±3.72 | **30,660 (+18.3%)** | **464.4 (+6.5%)** |
| LFM2-2.6B Unsloth `Q4_K_M` *(ref)* | 1,491.2 | `0.0767` (`0.0560`) | `0.0956` / 85.4% | 36.56±3.60 | 80.11±0.72 | 19,065 *(ref)* | 353.0 *(ref)* |
| **LFM2 VerifOpt L1 Accuracy** | 1,467.1 | **`0.0390` (`0.0262`)** | **`0.0313` / 90.8%** | 33.12±3.39 | **80.45±0.61** | 20,114 (+5.5%) | 351.1 (-0.5%) |
| **LFM2 VerifOpt L2 SpeedBal** | 1,435.7 | `0.0592` (`0.0392`) | `0.0865` / 85.1% | 35.94±4.42 | 79.44±1.24 | 21,312 (**+11.8%**) | 366.4 (**+3.8%**) |
| **LFM2 VerifOpt L3 Turbo** | 1,362.7 | `0.0759` (`0.0507`) | `0.1157` / 83.3% | 34.06±5.34 | 80.33±2.68 | **22,571 (+18.4%)** | **376.8 (+6.7%)** |

## License

MIT License. See [`LICENSE`](LICENSE).
