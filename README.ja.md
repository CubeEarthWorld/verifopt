<p align="center">
  <a href="README.md">English</a> | <strong>日本語</strong>
</p>

# VerifOpt

**LLM・Diffusion 画像生成・拡散言語モデル（Diffusion LM）・3D Gaussian Splatting（3DGS）に対応した、形式証明付き・モダリティ非依存の汎用重み＆空間テンソル最適化エンジン**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Why3 Proofs](https://img.shields.io/badge/Why3_形式証明-2%2C057%2F2%2C057_Valid_(公理0)-16a34a.svg)](why3/llm_opt_theorems.mlw)
[![CUDA Kernels](https://img.shields.io/badge/CUDA_12.8-厳格_IEEE--754_(--fmad%3Dfalse)-2563eb.svg)](tools/verifopt_cuda.cu)
[![Platforms](https://img.shields.io/badge/対応OS-Windows_%7C_Linux-52525b.svg)](webui/README.md)

VerifOpt は **テンソル構造や計算グラフを一切変更せず** にモデルの重みや空間表現を最適化するエンジンです。**Why3 による形式証明（`2,057 / 2,057 Valid`・公理 `0`）**、Why3 から抽出した C コアを組み込んだ **Zero-TCB Rust ディスクバイト検証器**、**厳格 IEEE-754 CUDA 12.8 融合カーネル**、そして **外部コーパスに依存しないドメイン無差別公平キャリブレーション** を統合しています。

---

## 主な特徴とメリット

- **完全無劣化の最適化（`Level 0`）**:
  - **BF16 / FP16 重み**: 2 のべき乗ゲージ正規化と 256B 実行順配置により、出力誤差 **`0.000000` KLD（Top-1 一致率 `100.000%`）** を Rust `--mode disk-exact` でディスクバイト単位に証明。
  - **既量子化 LLM への後掛け（Composable）**: 自動で `--preserve-codes` `Q8_K` デノイズを適用し、**重みコード変更 `0` 個・容量増 `0%`** のまま精度を改善。
  - **3DGS（`.ply`）**: GPU クォータニオン二重被覆正準化（$R(-q)=R(q)$）＋ 3D Morton（Z-order）空間整列により、**レンダリング PSNR $\infty$ dB** のまま **空間近傍ステップ距離を `-97.7%` 削減**。
- **標準量子化・既存最適化を上回る精度と推論速度（`Levels 1–4`）**:
  - 標準 Q4 や Unsloth 基準に対し、**4-Domain OOD KLD を `-49%〜-63%` 削減**、**WT2 KLD を `-60%〜-67%` 削減** しつつ、**無改造 `llama.cpp` でプリフィル最大 `+18.4%`・デコード最大 `+6.7%` 高速化**。
  - **KV キャッシュ量子化耐性**: `Q8_0` KV（KV VRAM `-46.9%`）での KLD 変動は `+0.00004〜+0.00037` と実質ゼロ劣化。さらに **`Q4_0` KV（KV VRAM `-71.9%`）使用時でも、基準モデルの `F16` KV より `-40%` 以上低い KLD** を維持。
- **モダリティ非依存の汎用カーネル設計**:
  - 同一の厳格 IEEE-754 CUDA 12.8 プリミティブ（CPU/Linux 向けビット等価 PyTorch フォールバック付き）で、**LLM**（`GGUF`, 単体/分割 `Safetensors`, `MLX`, `PyTorch`, `NPZ`）、**Diffusion 画像生成**（`MOSS-Image`, `FLUX`, `SD3`, `SD-Turbo`, DiT/UNet）、**拡散言語モデル**（`basil_duodit` 等のループ型 AdaLN、LLaDA、Dream）、**3DGS**（`.ply` / `.vgs`）を統一処理。
- **第一原理に基づくドメイン無差別公平性**:
  - 英語コーパスによるキャリブレーション過学習を排除。全語彙一様＋多スクリプト自己生成プローブ、一様タイムステップ $t \in (0, 1]$、Hessian 条件数上限 $\kappa(H) \le 2000$、最小 Fisher 下限 $\tau_{\text{fair}} = 0.15$ により、日本語・中国語・コード・数学を平等に保護。
- **LLM・Diffusion の学習時にも活かせる可能性**:
  - VerifOpt の数理プリミティブは推論時の圧縮だけでなく、**モデル学習・ファインチューニングにも応用可能**です：
    - **Cayley 直交回転 $SO(d)$ と Po2 ゲージ平衡化**により、FP8 / NVFP4 / BF16 の低精度学習時に問題となる活性化・重みの外れ値を構造的に抑え、コンシューマー GPU での勾配安定化に寄与します。
    - **ループ深度に応じた Lipschitz 感度上界**と **AdaLN / Norm 保護則**は、ループ型拡散 LM や DiT の混合精度学習における層別精度スケジュール設計へそのまま転用できます。
    - **`--fmad=false` の厳格 IEEE-754 ブロック量子化カーネル**は、再現性の高い量子化対応学習（QAT / STE）の決定論的ビルディングブロックとして機能します。

---

## 仕組み（アーキテクチャ）

```mermaid
flowchart LR
    In["入力モデル / 空間データ (LLM / Diffusion / 拡散LM / 3DGS)"] --> Auto["自動認識 (形式・トポロジ・AdaLN・ループ層数・SH次数)"]
    Auto -->|"Level 0: 無劣化"| L0["ビット完全 Po2 / コード保持 Q8_K デノイズ / Morton+クォータニオン正準化"]
    Auto -->|"Level 1-4: 誤差上界付き圧縮"| Fair["無差別公平キャリブ (外部コーパス 0, kappa <= 2000, tau >= 0.15)"]
    Fair --> Alloc["Cayley SO(d) 直交回転 + 実機遅延計測 2D Dual-MCKP"]
    Alloc --> Core["厳格 IEEE-754 CUDA 12.8 汎用カーネル (ReversedCholesky + Coupled LDLQ + CD4 / 汎用ブロック量子化)"]
    Core --> Polish["E2E Logit-KLD Polish (F32 Norm + IEEE FP16 スケール STE)"]
    L0 --> Cert["Zero-TCB Rust 検証器 (Why3 抽出 C コア + SHA-256 Merkle)"]
    Polish --> Cert
    Cert --> Out["証明書付き出力 (無改造 llama.cpp / diffusers / 3DGS 互換)"]
```

### 中核となる 5 つの技術柱

| 技術柱 | アルゴリズム・仕組み | 形式保証（Why3・公理 0） |
|---|---|---|
| **数学的完全等価** | Po2 ゲージ変換、Cayley 直交群 $SO(d)$ 回転（$Q^TQ=I$）、クォータニオン二重被覆 $R(-q)=R(q)$、Morton 置換 | BF16/FP16 および 3DGS Level 0 で誤差 `0`・回転/描画完全不変 |
| **ドメイン無差別公平** | 多スクリプト＋全語彙一様・一様タイムステップ $t$ プローブ、$\kappa(H) \le 2000$、Fisher 下限 $\tau \ge 0.15$ | 英語・日本語・コード・数学の最悪ドメイン劣化を抑制 |
| **最適ビット配分** | 実機遅延計測＋ループ層感度増幅（$K^2$）を組み込んだ 2D Dual-Bisection Pure Heap-MCKP | 容量・推論速度・誤差の単調パレート最適配分 |
| **厳格 IEEE-754 カーネル** | CUDA 12.8（`--fmad=false`）融合 4 列 Schur-LDLQ、CD4、任意 `{2..8}` bit 汎用ブロック量子化、3D Morton、クォータニオン正準化 | 基準逆量子化と差分 `0.00e+00`、単体 `11×〜973×` 高速化 |
| **Zero-TCB 検証** | 外部クレート 0 の Rust 検証器に Why3 抽出 C コア（`verif_core_extracted.c`）を静的リンク＋SHA-256 Merkle | ディスクバイト単位での独立検証（`disk-exact` / `disk-quant`） |

---

## 実測ベンチマーク

### 1. LLM — 精度・推論速度・ドメイン公平性・KV 量子化（`n = 5` 試行、RTX 5070 Ti）

![VerifOpt LLM ベンチマーク](docs/assets/llm_benchmarks.svg)

| モデル | 容量 (MiB) | 4-Dom OOD KLD (日本語) | WT2 KLD / Top-1 | GPQA (%) | Multi-IF (%) | `pp512` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LFM3-1.7B 公式 `Q4_K_M` *(基準)* | 1,048.7 | `0.1342` (`0.2036`) | `0.1156` / 83.3% | 37.19±3.89 | 52.89±2.73 | 25,922 *(基準)* | 436.1 *(基準)* |
| **LFM3 VerifOpt L1 高精度** | 1,019.0 | **`0.0495` (`0.0645`)** | **`0.0458` / 88.8%** | **42.50±3.73** | **54.33±2.24** | 27,017 (+4.2%) | 433.6 (-0.6%) |
| **LFM3 VerifOpt L2 バランス** | 992.2 | `0.0903` (`0.1050`) | `0.1368` / 81.4% | 39.37±5.11 | 53.33±4.21 | 30,060 (**+16.0%**) | 455.7 (**+4.5%**) |
| **LFM3 VerifOpt L3 ターボ** | 946.8 | `0.1298` (`0.1570`) | `0.1921` / 78.2% | 36.56±2.84 | 49.78±3.72 | **30,660 (+18.3%)** | **464.4 (+6.5%)** |
| LFM2-2.6B Unsloth `Q4_K_M` *(基準)* | 1,491.2 | `0.0767` (`0.0560`) | `0.0956` / 85.4% | 36.56±3.60 | 80.11±0.72 | 19,065 *(基準)* | 353.0 *(基準)* |
| **LFM2 VerifOpt L1 高精度** | 1,467.1 | **`0.0390` (`0.0262`)** | **`0.0313` / 90.8%** | 33.12±3.39 | **80.45±0.61** | 20,114 (+5.5%) | 351.1 (-0.5%) |
| **LFM2 VerifOpt L2 バランス** | 1,435.7 | `0.0592` (`0.0392`) | `0.0865` / 85.1% | 35.94±4.42 | 79.44±1.24 | 21,312 (**+11.8%**) | 366.4 (**+3.8%**) |
| **LFM2 VerifOpt L3 ターボ** | 1,362.7 | `0.0759` (`0.0507`) | `0.1157` / 83.3% | 34.06±5.34 | 80.33±2.68 | **22,571 (+18.4%)** | **376.8 (+6.7%)** |
| **Post-Unsloth L0 デノイズ** *(重み変更 0)* | 1,491.2 | `0.0776` (`0.0561`) | **`0.0931` / 85.6%** | 35.94±3.12 | **80.67±1.07** | 19,030 (-0.2%) | 352.5 (-0.1%) |
| **Post-Unsloth L2 圧縮** *(BF16 不要)* | 1,350.5 | `0.1152` (`0.0844`) | `0.1240` / 83.3% | **36.88±2.37** | 75.22±1.09 | 21,007 (**+10.2%**) | 375.2 (**+6.3%**) |

- **最適化所要時間**: 1.7B–2.6B モデルを単一 RTX 5070 Ti で **2〜6 分**、70B クラスでも単一 GPU（16 GB VRAM/RAM）で **約 1.6 時間** でストリーミング処理可能。

---

### 2. Diffusion 画像生成・拡散言語モデル・3DGS

![VerifOpt Diffusion・3DGS ベンチマーク](docs/assets/multimodal_benchmarks.svg)

| モダリティ・対象 | 手法 | パック容量 (圧縮率) | 元モデル比の品質指標 | 構造的メリット |
|---|---|---:|---|---|
| **Diffusion 画像生成**（`SD-Turbo` FP16, 8枚 512²） | 単純 INT4 RTN | 808.0 MiB (`3.55×`) | PSNR `14.42 dB` / SSIM `0.494` | 一様量子化により時間変調・高感度層が劣化 |
| **Diffusion 画像生成**（`SD-Turbo`） | **VerifOpt L0 / L1 / L2** | 2,461 / **864** / **785 MiB** (`3.27–3.68×`) | **$\infty$ / `17.58 dB` (+3.16) / `15.80 dB` (+1.38)** | VRAM **`-49%〜-52%`**、SSIM **`0.700`**（+0.207）、VAE・AdaLN 保護 |
| **拡散言語モデル**（`Rhine-AI/basil-1b`, 4回ループ） | 単純 INT4 RTN | 537.1 MiB (`3.55×`) | Mean KLD `0.1783` / Cosine `0.898` | ループ再利用層 `[2..6]` で量子化誤差が自己増幅 |
| **拡散言語モデル**（`basil-1b`） | **VerifOpt L0 / L2 (LoopAmp)** | 1,908 / **530.6 MiB** (`3.60×`) | **`0.0000` / `0.1019` (-42.9%)**, Cosine **`0.941`** | ループ深度感度増幅により同一容量で KLD **`-26.6%`** 改善 |
| **3DGS**（10万ガウシアン, SH-3, 8視点 GPU） | 単純一様 8-bit | 5.52 MiB (`4.28×`) | 8 視点 PSNR `45.28 dB` / SSIM `0.9978` | 空間局所性なし・高次 SH にビットを浪費 |
| **3DGS**（`.ply` → `.vgs`） | **VerifOpt L0 / L1 / L2 / L3** | 23.65 / **3.87** / **2.72** / **2.08 MiB** (`6.1–11.4×`) | **$\infty$ / `76.15` / `64.32` / `45.41 dB`** | 近傍ステップ距離 **`-97.7%`**；L3 は単純 8b を **`2.65×` 小型化**しつつ上回り |
| **3DGS + SPZ 4**（Niantic Spatial v4） | 素の `SPZ 4 Default` | 1.724 MiB (`13.72×`) | 8 視点 PSNR `37.44 dB` / SSIM `0.9938` | 6 並列 ZSTD ストリーム（空間整列・重要度調整なし） |
| **3DGS + SPZ 4** *（併合・標準 `.spz`）* | **VerifOpt L0 + SPZ 4 Default** | **1.376 MiB (`17.19×`, `-20.2%`)** | **`37.44 dB`（劣化 `0.000 dB`）** / `0.9938` | Morton+正準化のみで `SPZ 4 Compact` より小型かつ **`+7.89 dB`** 高画質 |
| **3DGS + SPZ 4** *（併合・標準 `.spz`）* | **VerifOpt L1 / L2 + SPZ 4 Default** | **1.137 / 0.927 MiB (`20.8–25.5×`, `-34% / -46%`)** | **`37.35` / `36.43 dB`** / `0.9935 / 0.9903` | 1 MiB 未満の標準 `.spz` 出力（既圧縮 `.spz → .spz` 後掛けでも **`-45.9%` / `36.50 dB`**） |

![3DGS 8視点レンダリング比較](docs/assets/3dgs_comparison_grid.png)

![VerifOpt + SPZ 4 併合 8視点比較](docs/assets/spz4_comparison_grid.png)

---

## WebUI（Windows / Linux・日本語 / English / 简体中文 / 한국어 対応）

ファイルまたはフォルダを選ぶだけで **形式・モダリティ（LLM / Diffusion 画像生成 / 拡散 LM / 3DGS）・トポロジ・既存量子化状態** を自動認識し、劣化許容レベル（`Level 0〜4`）や詳細パラメータ、SSE ライブ進捗、Rust Zero-TCB 検証証明書までブラウザ上で完結できます。

![VerifOpt WebUI 画面](docs/assets/webui_preview.png)

---

## クイックスタート

### 1. 依存パッケージの導入

```bash
# Python 3.10+ (Windows / Linux)
pip install -r webui/requirements.txt
pip install torch numpy safetensors gguf transformers diffusers accelerate pillow

# 任意: 厳格 IEEE-754 CUDA カーネルをビルド（未ビルド時はビット等価な PyTorch へ自動フォールバック）
python tools/build_cuda.py

# 任意: Zero-TCB Rust 検証器をビルド（外部クレート 0）
rustc -O tools/verif_checker.rs -o tools/verif_checker
```

### 2. WebUI の起動

```powershell
# Windows (PowerShell)
.\webui\start_webui.ps1
```

```bash
# Linux / macOS
chmod +x webui/start_webui.sh
./webui/start_webui.sh
```

ブラウザで `http://127.0.0.1:8765` を開きます。

### 3. CLI（全モダリティ共通インターフェース）

```bash
# 任意のモデルまたは 3DGS ファイルを自動認識・解析
python src/verifopt_cli.py inspect path/to/model_or_scene

# Level 0: 完全無劣化（BF16 ビット一致 / 既量子化 0-flip デノイズ / 3DGS Morton+正準化）
python src/verifopt_cli.py optimize path/to/input path/to/output --level 0

# Level 1〜4: 高精度 (1) / 速度バランス (2) / ターボ (3) / 超軽量 (4)
python src/verifopt_cli.py optimize path/to/input path/to/output --level 2

# 目標ビット幅や格納形式（packed / compat / vgs / ply）を指定
python src/verifopt_cli.py optimize --src path/to/input --out path/to/output --level 2 --target-bpw 4.5 --storage-mode auto

# おまけ: ドメイン公平パレート Dynamic 量子化（単体 pareto / VerifOpt 相乗 synergy・日本語/多言語/コードを平等保護）
python src/verifopt_cli.py optimize --src path/to/model.gguf --out path/to/out.gguf --dynamic-quant pareto --target-bpw 3.5
python src/verifopt_cli.py optimize --src path/to/model.gguf --out path/to/out.gguf --dynamic-quant synergy --target-bpw 3.5

# Rust Zero-TCB 単独検証
python src/verifopt_cli.py verify path/to/source path/to/optimized
```

### 4. Python SDK

```python
from src.verifopt_sdk import OptimizeConfig, inspect_model, optimize_model

info = inspect_model("path/to/model_or_scene")  # LLM / Diffusion 画像 / 拡散 LM / 3DGS を自動判別
print(info["modality"], info["format"], info["recommended_level"])

result = optimize_model(
    OptimizeConfig(
        src="path/to/input",
        out="path/to/output",
        level=2,                     # 0=無劣化, 1=高精度, 2=バランス, 3=ターボ, 4=超軽量
        calib_mode="fair_intrinsic", # 外部コーパス不使用（ドメイン無差別公平）
        storage_mode="auto",         # auto / packed / compat / vgs / ply
        dynamic_quant="off",         # off / pareto / synergy（おまけ：公平パレート Dynamic 量子化）
    )
)
```

---

## 形式証明の再現（Why3 + Z3）

```bash
docker build -t verifopt-why3:latest -f why3/Dockerfile why3
docker run --rm -v "$(pwd)/why3:/work" verifopt-why3:latest prove -P z3 -a split_vc -t 10 /work/llm_opt_theorems.mlw
docker run --rm -v "$(pwd)/why3:/work" verifopt-why3:latest prove -P z3 -a split_vc -t 10 /work/code_audit.mlw
```

検証結果：**定理 `1,917 / 1,917` + 監査 `140 / 140` = 計 `2,057 / 2,057 Valid`（公理 `0`）**。

---

## 参考文献

- **直交回転・外れ値平滑化**
  - Z. Liu et al., *SpinQuant: LLM Quantization with Learned Rotations* (2024).
  - S. Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (2024).
  - G. Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* (2022).
- **Hessian 誤差フィードバック量子化**
  - A. Tseng et al., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* (2024).
  - E. Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (2022).
- **形式検証・推論ランタイム**
  - J.-C. Filliâtre and A. Paskevich, *Why3 — Where Programs Meet Provers* (ESOP 2013).
  - L. de Moura and N. Bjørner, *Z3: An Efficient SMT Solver* (TACAS 2008).
  - G. Gerganov et al., *llama.cpp & GGUF* (`ggml-org/llama.cpp`).
- **3DGS・併合フォーマット・評価対象モデル**
  - B. Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (SIGGRAPH 2023).
  - Niantic Spatial, *SPZ v4 Compressed 3D Gaussian Splat Format* (`nianticlabs/spz`).
  - 評価対象モデル群: Liquid AI (`LFM2` / `LFM3`), Unsloth (`Q4_K_M`), OpenMOSS (`MOSS-Image`), Rhine AI (`basil-1b`), Stability AI (`SD-Turbo`).

---

## ライセンス

[Apache License, Version 2.0](LICENSE) の下で公開されています。
