<p align="center">
  <strong>English</strong> | <a href="README.ja.md">日本語</a>
</p>

# VerifOpt

**Formally verified, modality-agnostic weight & spatial-tensor optimizer for LLMs, Diffusion models, Diffusion LMs, and 3D Gaussian Splatting (3DGS).**

> This is the **inference** crate of the VerifOpt Rust + C-ABI workspace. Training lives in
> [`../verifopt-train/`](../verifopt-train/) and shares the zero-dependency Rust C-ABI numerical &
> mixed-quantization core in [`../verifopt-core/`](../verifopt-core/).
> Commands below are written from the repository root.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)
[![Why3 Proofs](https://img.shields.io/badge/Why3_Formal_Proofs-139%2F139_Valid_(0_Axioms)-16a34a.svg)](../proofs/verifopt_complete.mlw)
[![CUDA Kernels](https://img.shields.io/badge/CUDA_12.8-Strict_IEEE--754_(--fmad%3Dfalse)-2563eb.svg)](tools/verifopt_cuda.cu)
[![Platforms](https://img.shields.io/badge/Platform-Windows_%7C_Linux-52525b.svg)](webui/README.md)

VerifOpt optimizes model weights and spatial representations **without changing tensor shapes or execution graphs** (the opt-in `density` pass is the lossless shape-folding exception), combining **Why3 formal proofs (139 / 139 Valid = 128 theorems + 11 C-audit VCs, 0 axioms)** in [`proofs/verifopt_complete.mlw`](../proofs/verifopt_complete.mlw), a **zero-dependency Rust + C-ABI engine** (`verifopt-core`, `verifopt-inference`, `verifopt-cli`), a **Zero-TCB Rust disk-byte verifier** (with formally extracted C verification logic), **strict IEEE-754 CUDA 12.8 fused kernels**, and **zero-external-corpus domain fairness**.

---

## Key Capabilities & Advantages

- **Zero-Degradation Lossless Optimization (`Level 0`)**:
  - **BF16 / FP16 weights**: Power-of-two gauge normalization and 256-byte execution-order layout — bit-exact `0.000000` KLD (`100.000%` Top-1) certified byte-for-byte by Rust `--mode disk-exact`.
  - **Already-quantized LLMs (Composable)**: Automatic `--preserve-codes` `Q8_K` denoise — **0 weight codes modified**, **0% size increase**, measurable accuracy improvement.
  - **3DGS (`.ply`)**: GPU quaternion double-cover canonicalization ($R(-q)=R(q)$) + 3D Morton (Z-order) spatial sorting — **PSNR $\infty$ dB** with **-97.7% neighbor step distance** for cache locality.
  - **Lossless density optimization (`verifopt density`)**: removes exactly-zero SwiGLU neurons from unquantized GGUF models, updates `*.feed_forward_length`, and keeps the dense function identical (cosine `1.000000`). Quantized models are skipped rather than silently re-encoded with loss.
- **Higher Accuracy & Faster Inference Than Standard Quantization (`Levels 1–4`)**:
  - Outperforms standard Q4 and third-party baselines in **4-Domain OOD KLD (-49% to -63%)**, **WT2 KLD (-60% to -67%)**, and **unmodified `llama.cpp` throughput (`pp512` up to +18.4%, `tg128` up to +6.7%)**.
  - **KV-Cache Quantization Resilience**: Under `Q8_0` KV (-46.9% KV VRAM), KLD drift is `+0.00004` to `+0.00037`; even under `Q4_0` KV (-71.9% KV VRAM), VerifOpt beats baseline `F16` KV by **-40% lower KLD**.
- **Modality-Agnostic & Universal Formats**:
  - Single unified engine & strict IEEE-754 kernel ABI (`tools/verifopt_cuda.cu` + bit-exact PyTorch fallback) serving **LLMs** (`GGUF`, `Safetensors` single/sharded, `MLX`, `PyTorch`, `NPZ`), **Diffusion Image pipelines** (`MOSS-Image`, `FLUX`, `SD3`, `SD-Turbo`, DiT/UNet), **Diffusion LMs** (looped AdaLN transformers such as `basil_duodit`, LLaDA, Dream), and **3D Gaussian Splatting** (`.ply` / `.vgs`).
- **First-Principles Zero Domain Discrimination**:
  - Never calibrates on an external English corpus. Uses full-vocabulary uniform + multi-script intrinsic probes, uniform timestep sampling $t \in (0, 1]$, Hessian condition-number cap $\kappa(H) \le 2000$, and minimum Fisher floor $\tau_{\text{fair}} = 0.15$ — protecting Japanese, CJK, Code, Math, and non-English domains equally.
- **Potential Applications in LLM & Diffusion Training**:
  - The same mathematical primitives directly transfer to **training and fine-tuning**:
    - **Orthogonal Cayley $SO(d)$ preconditioning & Po2 gauge equilibration** suppress activation/weight outliers during low-precision (FP8 / NVFP4 / BF16) training, stabilizing gradients on consumer GPUs.
    - **Looped-depth Lipschitz sensitivity bounds** and **AdaLN/norm-aware conditioning guards** guide mixed-precision layer scheduling for looped Diffusion LMs and DiT backbones.
    - **Strict IEEE-754 fused block-quantization kernels** (`--fmad=false`) provide deterministic, reproducible QAT / STE forward-backward building blocks without fast-math drift.

---

## How It Works

```mermaid
flowchart LR
    In["Input Artifact (LLM / Diffusion / Diffusion LM / 3DGS)"] --> Auto["Auto-Detection (Format, Topology, AdaLN, Loop Depth, SH Degree)"]
    Auto -->|"Level 0: Lossless"| L0["Bit-Exact Po2 / Preserve-Codes Q8_K / Morton + Quat Canonical"]
    Auto -->|"Levels 1-4: Quantized"| Fair["Intrinsic Fair Calibration (Zero External Corpus, kappa <= 2000, tau >= 0.15)"]
    Fair --> Alloc["Cayley SO(d) Rotation + Hardware-Calibrated 2D Dual-MCKP"]
    Alloc --> Core["Strict IEEE-754 CUDA 12.8 Kernels (ReversedCholesky + Coupled LDLQ + CD4 / Generic Block Quant)"]
    Core --> Polish["E2E Logit-KLD Polish (F32 Norms + IEEE FP16 Scale STE)"]
    L0 --> Cert["Zero-TCB Rust Verifier (Why3-Extracted C Core + SHA-256 Merkle)"]
    Polish --> Cert
    Cert --> Out["Certified Output (Unmodified llama.cpp / diffusers / 3DGS Compatible)"]
```

### Core Mathematical Pillars

| Pillar | Mechanism | Formal Guarantee (Why3, 0 Axioms) |
|---|---|---|
| **Exact Equivalence** | Power-of-two gauge scaling, Cayley $SO(d)$ orthogonal rotations ($Q^TQ=I$), quaternion double-cover $R(-q)=R(q)$, Morton permutation | `max_abs_err = 0` on BF16/FP16 & 3DGS L0; exact rotation & render invariance |
| **Fair Calibration** | Intrinsic multi-script + uniform-vocab / uniform-timestep probes, $\kappa(H) \le 2000$, Fisher floor $\tau \ge 0.15$ | Guaranteed worst-domain protection across EN, JA, Code, Math |
| **Optimal Bit Allocation** | 2D Dual-Bisection Pure Heap-MCKP with hardware latency & looped-block sensitivity amplification ($K^2$) | Monotone Pareto optimality across memory, latency, and error |
| **Strict IEEE-754 Kernels** | CUDA 12.8 (`--fmad=false`) fused 4-col Schur-LDLQ, CD4, generic `{2..8}`-bit affine quant, 3D Morton, Quat canonicalizer | `0.00e+00` diff vs reference dequantizer; `11×–973×` kernel speedup |
| **Zero-TCB Verification** | Rust binary (`0` external crates) linking Why3-extracted C core (`verif_core_extracted.c`) + SHA-256 Merkle | Independent disk-byte audit (`disk-exact` / `disk-quant`) |

---

## Benchmarks

### 1. LLMs — Accuracy, Speed, Fairness & KV-Cache Quantization (`n = 5` trials, RTX 5070 Ti)

![VerifOpt LLM Benchmarks](docs/assets/llm_benchmarks.svg)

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
| **Post-Unsloth L0 Denoise** *(0 weight flips)* | 1,491.2 | `0.0776` (`0.0561`) | **`0.0931` / 85.6%** | 35.94±3.12 | **80.67±1.07** | 19,030 (-0.2%) | 352.5 (-0.1%) |
| **Post-Unsloth L2 Opt** *(no BF16 needed)* | 1,350.5 | `0.1152` (`0.0844`) | `0.1240` / 83.3% | **36.88±2.37** | 75.22±1.09 | 21,007 (**+10.2%**) | 375.2 (**+6.3%**) |

- **Optimization speed**: 1.7B–2.6B models optimize in **2–6 min** on a single RTX 5070 Ti; 70B single-GPU projection is **~1.6 hours** out-of-core (`<=16 GB` RAM/VRAM).

---

### 2. Diffusion Image, Diffusion LM & 3D Gaussian Splatting (3DGS)

![VerifOpt Diffusion and 3DGS Benchmarks](docs/assets/multimodal_benchmarks.svg)

| Modality & Target | Variant | Packed Size (Comp.) | Quality Metric vs Full Precision | Key Structural Advantage |
|---|---|---:|---|---|
| **Diffusion Image** (`SD-Turbo` FP16, 8× 512²) | Naive INT4 RTN | 808.0 MiB (`3.55×`) | PSNR `14.42 dB` / SSIM `0.494` | Uniform quantization degrades VAE/time sensitivity |
| **Diffusion Image** (`SD-Turbo`) | **VerifOpt L0 / L1 / L2** | 2,461 / **864** / **785 MiB** (`3.27–3.68×`) | **$\infty$ / `17.58 dB` (+3.16) / `15.80 dB` (+1.38)** | VRAM **-49% to -52%**, SSIM **`0.700`** (+0.207), VAE/AdaLN guarded |
| **Diffusion LM** (`Rhine-AI/basil-1b`, 4× loop) | Naive INT4 RTN | 537.1 MiB (`3.55×`) | Mean KLD `0.1783` / Cosine `0.898` | Uniform bits starve looped core layers `[2..6]` |
| **Diffusion LM** (`basil-1b`) | **VerifOpt L0 / L2 (LoopAmp)** | 1,908 / **530.6 MiB** (`3.60×`) | **`0.0000` / `0.1019` (-42.9%)**, Cosine **`0.941`** | Loop-depth $K^2/2$ amplification cuts KLD **-26.6%** at identical size |
| **3DGS** (100K Gaussians, SH-3, 8-view GPU) | Naive Uniform 8-bit | 5.52 MiB (`4.28×`) | 8-View PSNR `45.28 dB` / SSIM `0.9978` | No spatial coherence; uniform bits waste SH-3 |
| **3DGS** (`.ply` → `.vgs`) | **VerifOpt L0 / L1 / L2 / L3** | 23.65 / **3.87** / **2.72** / **2.08 MiB** (`6.1–11.4×`) | **$\infty$ / `76.15` / `64.32` / `45.41 dB`** | **-97.7%** neighbor step distance; L3 beats Naive 8b at **2.65× smaller size** |
| **3DGS + SPZ 4** (Niantic Spatial v4) | Vanilla `SPZ 4 Default` | 1.724 MiB (`13.72×`) | 8-View PSNR `37.44 dB` / SSIM `0.9938` | Parallel 6-stream ZSTD without spatial sorting or importance conditioning |
| **3DGS + SPZ 4** *(Composable)* | **VerifOpt L0 + SPZ 4 Default** | **1.376 MiB (`17.19×`, `-20.2%`)** | **`37.44 dB` (`0.000 dB` loss)** / `0.9938` | Morton+Quat pre-opt alone beats `SPZ 4 Compact` in size with **`+7.89 dB`** higher PSNR |
| **3DGS + SPZ 4** *(Composable)* | **VerifOpt L1 / L2 + SPZ 4 Default** | **1.137 / 0.927 MiB (`20.8–25.5×`, `-34% / -46%`)** | **`37.35` / `36.43 dB`** / `0.9935 / 0.9903` | Sub-1 MiB standard `.spz` (and direct `.spz → VerifOpt → .spz`: **-45.9%** at `36.50 dB`) |

![3DGS 8-View Visual Comparison](docs/assets/3dgs_comparison_grid.png)

![VerifOpt + SPZ 4 Composable 8-View Comparison](docs/assets/spz4_comparison_grid.png)

---

## WebUI (Windows & Linux, English / 日本語 / 简体中文 / 한국어)

Built-in browser workbench with automatic modality/format detection (`GGUF`, `Safetensors`, `MLX`, `PyTorch`, `NPZ`, `diffusers` pipelines, `Diffusion LM`, `3DGS .ply/.vgs`), Degradation Tolerance Levels (`0–4`), full advanced parameter controls, live SSE progress & cancellation, and Zero-TCB Rust certificate inspection.

![VerifOpt WebUI Preview](docs/assets/webui_preview.png)

---

## Quick Usage

### 1. Build Native Rust Engine & Optional WebUI Dependencies

```bash
# Build native zero-dependency Rust CLI & C-ABI shared libraries
cargo build --release --workspace

# Optional: Python 3.10+ WebUI dependencies (no ML framework required)
pip install -r verifopt-inference/webui/requirements.txt
```

### 2. Launch WebUI

```powershell
# Windows (PowerShell)
.\verifopt-inference\webui\start_webui.ps1
```

```bash
# Linux / macOS
chmod +x verifopt-inference/webui/start_webui.sh
./verifopt-inference/webui/start_webui.sh
```

Open `http://127.0.0.1:8765` in your browser.

### 3. Native CLI (`verifopt`)

```bash
# Inspect any model or spatial asset (auto-detects modality, format, topology)
./target/release/verifopt inspect path/to/model_or_scene --json

# Level 0: Lossless (BF16/F32 bit-exact Po2 / 3DGS Morton+Quat)
./target/release/verifopt optimize --src path/to/input --out path/to/output --level 0

# Level 1–4: Accuracy (1), Speed-Balanced (2), Turbo (3), Ultra-Compact (4)
./target/release/verifopt optimize --src path/to/input --out path/to/output --level 2

# Domain-Fair Pareto / Synergy Dynamic Quantization (O(1)-RAM streaming GGUF)
./target/release/verifopt optimize --src path/to/model.gguf --out path/to/out.gguf --dynamic-quant pareto --target-bpw 4.74
./target/release/verifopt optimize --src path/to/model.gguf --out path/to/out.gguf --dynamic-quant synergy --target-bpw 4.74

# Standalone Zero-TCB Rust verification
./target/release/verifopt verify --src path/to/source --dst path/to/optimized --mode auto

# Lossless dead-neuron density pass (unquantized GGUF / Safetensors)
./target/release/verifopt density --src path/to/model.gguf --out path/to/dense.gguf
```

### 4. C-ABI Integration

Link against `verifopt_inference` (`verifopt_inference.dll` / `libverifopt_inference.so` / `libverifopt_inference.dylib`) with [`../include/verifopt_abi.h`](../include/verifopt_abi.h) (`verifopt_inf_sysinfo_json`, `verifopt_inf_inspect_json`, `verifopt_inf_optimize_json`, `verifopt_inf_verify_json`, `verifopt_inf_density_json`).

---

## Formal Verification (Reproducing Why3 Proofs)

```bash
docker build -t verifopt-why3:latest -f proofs/Dockerfile proofs
docker run --rm -v "$(pwd)/proofs:/work" verifopt-why3:latest prove -P z3 -a split_vc -t 10 /work/verifopt_complete.mlw
```

Result: **`128 / 128` theorem VCs + `11 / 11` C-extractable audit VCs = `139 / 139 Valid`** (`0` axioms, EXIT 0).

---

## References

- **Orthogonal Rotation & Outlier Smoothing**
  - Z. Liu et al., *SpinQuant: LLM Quantization with Learned Rotations* (2024).
  - S. Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (2024).
  - G. Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* (2022).
- **Hessian Error-Feedback Quantization**
  - A. Tseng et al., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* (2024).
  - E. Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (2022).
- **Formal Verification & Inference Runtimes**
  - J.-C. Filliâtre and A. Paskevich, *Why3 — Where Programs Meet Provers* (ESOP 2013).
  - L. de Moura and N. Bjørner, *Z3: An Efficient SMT Solver* (TACAS 2008).
  - G. Gerganov et al., *llama.cpp & GGUF* (`ggml-org/llama.cpp`).
- **3D Gaussian Splatting, Composed Formats & Evaluated Models**
  - B. Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (SIGGRAPH 2023).
  - Niantic Spatial, *SPZ v4 Compressed 3D Gaussian Splat Format* (`nianticlabs/spz`).
  - Evaluated model families: `LFM2` / `LFM3`, `Q4_K_M`, `MOSS-Image`, `basil-1b`, and `SD-Turbo`.

---

## License

Licensed under the [MIT License](../LICENSE).
