<p align="center">
  <a href="README.md">English</a> | <strong>日本語</strong>
</p>

# VerifOpt（日本語）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Why3 Proofs](https://img.shields.io/badge/Why3_形式証明-139%2F139_Valid_(公理0)-16a34a.svg)](proofs/verifopt_complete.mlw)
[![Rust Zero-Crate](https://img.shields.io/badge/Rust-外部クレート_0-f97316.svg)](Cargo.toml)

**外部クレート 0 の Rust + C-ABI で統一構築された、Why3 形式検証済みの学習＆推論重み最適化フレームワーク（統合ネイティブ CLI・C-ABI ヘッダ・軽量 FastAPI WebUI 付属）。**

| パス | 役割 | ランタイム |
|---|---|---|
| [`verifopt-core/`](verifopt-core/) | 外部クレート 0 の Rust C-ABI 数値・混合量子化コア（`cdylib` + `rlib`）：Block-32 MXFP8（`VEC32_UE8M0`）＋不偏 20-bit SR-E4M3FN、128×4 UE8M0 スウィズル、仮数無変更の正確 E8M0 Po2 SwiGLU 平衡化、非正規化ゼロ SR-BF16、Cayley $SO(d)$ 回転、Cholesky-LDLQ、Fair Fisher 下限、スペクトル球上限、活性度監査、Graham 下凸包パレート / 2D-MCKP ソルバ、9 形式マルチスレッド GGML コーデック | 純 Rust（外部クレート 0） |
| [`verifopt-train/`](verifopt-train/) | モデル非依存 Rust + C-ABI 学習エンジン（`cdylib` + `rlib`）：単一パス SR-BF16 / Kahan-BF16（`3.05 B/p`）＆常駐 Block-32 MXFP8 + 20-bit SR（`2.08 B/p`）更新、MXFP8 モーメンタム＆勾配累積（`1.03125 B/p`）、Adafactor `v1`/`v2`、宣言的 SSA オプティマイザグラフ＋StableHLO/PJRT C-ABI エミッタ（`tf.aliasing_output` ゼロコピーバッファ供与）、正確/上限付き/活性連動の遅延減衰スパースバンク、ZeRO-1 行シャーディング、状態輸送付き Po2 SwiGLU 平衡化、1/32 ラウンドロビン直交バルク・スペクトル上限、Fair ドメイン重み、PI ゼロサム箱射影、無損失 SwiGLU 密度圧縮（`.npz` / `.safetensors` / `.vopt`） | 純 Rust（外部クレート 0） |
| [`verifopt-inference/`](verifopt-inference/) | O(1)-RAM ストリーミング GGUF / Safetensors / `.vopt` / 3DGS `.ply` エンジン（`cdylib` + `rlib`）：Level 0 ビット完全 Po2 + 256B 原子的 GGUF 書出し、Level 1–4 Fair パレート/2D-MCKP 混合量子化、無損失 SwiGLU 密度圧縮、Zero-TCB 並列ディスク検証（`disk-exact` / `disk-quant` / `.vcert` + SHA-256 Merkle）、軽量 FastAPI WebUI（`webui/`） | 純 Rust + 軽量 FastAPI WebUI（`ctypes` C-ABI、ML フレームワーク依存 0） |
| [`verifopt-cli/`](verifopt-cli/) | 統合ネイティブ CLI バイナリ（`verifopt`）：`sysinfo`, `inspect`, `optimize`, `verify`, `density`, `train-selftest`, `train-bench`, `train-density`, `train-graph` | 純 Rust（外部クレート 0） |
| [`include/verifopt_abi.h`](include/verifopt_abi.h) | `vo_*`（core）・`verifopt_train_*`（train）・`verifopt_inf_*`（inference）を統一公開する C99 ABI ヘッダ | C99 / C++ / FFI |
| [`proofs/`](proofs/) | 単一 Why3 + Z3 形式証明スイート（`verifopt_complete.mlw`、**12 モジュール・`139 / 139 Valid`・公理 0**）＋ C 抽出 Zero-TCB 検証コア | Why3 + Z3 (Docker) |

## 死んだニューロン・死んだ重み・サイレントバグの構造的防止

Rust の強い型システム（`PrecisionPolicy`, `SparseDecayPolicy`）と Why3 形式不変条件により、学習中・最適化後の構造的不具合を未然に排除します：

- **不偏 20-bit 確率丸め（SR-E4M3FN）＆非正規化ゼロ SR-BF16**：低精度常駐重みで微小更新がゼロに固着する現象を防ぎつつ（`E[Q_SR(x)] = x`）、E4M3FN NaN（`0x7F`）や BF16 subnormal（`|x| < 2^-126`）書き出しを構造的に禁止。
- **仮数無変更の正確 E8M0 整数シフト Po2 SwiGLU 平衡化**：`W_up` / `W_down` のスケール差を E8M0 指数シフトのみで均衡化し、双線形等価性を厳密に保ったままゲート/ダウン間のスケール崩壊を防止。
- **活性連動・上限付き遅延減衰スパースバンク**：MoE エキスパートや疎メモリバンクの非活性スライスが過剰減衰して死滅するのを防ぎつつ、密更新との代数的等価性およびチェックポイント同期フラッシュを保証。
- **直交バルク・スペクトル球上限（1/32 ラウンドロビン）**：最大特異値の暴走のみを抑えて直交バルクを保護し、ランク 1 崩壊によるパラメータ浪費を防止。
- **重み活性度監査（`VoVitalityReport`）＆無損失 SwiGLU 密度圧縮**：死ニューロン・飽和チャネル・subnormal 漏れを実行時診断し、完全ゼロ SwiGLU ニューロンをコサイン類似度 `1.000000` で無損失圧縮。
- **Zero-TCB 独立検証**：オプティマイザ本体から独立したディスクバイト SHA-256 Merkle ＋ Why3 抽出 C 検証コア（`verif_core_extracted.c`）で出力を監査。

## クイックスタート

### 1. 外部クレート 0 の Rust ワークスペースをビルド＆テスト

```bash
cargo build --release --workspace
cargo test --release --workspace
```

`target/release/` に以下が生成されます：
- 統合 CLI：`verifopt`（Windows では `verifopt.exe`）
- 共有 C-ABI ライブラリ：`verifopt_core`, `verifopt_train`, `verifopt_inference`（`.dll` / `.so` / `.dylib`）＋ 統合ヘッダ [`include/verifopt_abi.h`](include/verifopt_abi.h)

### 2. 統合ネイティブ CLI（`verifopt`）

```bash
# ハードウェア＆Why3 証明サマリ
./target/release/verifopt sysinfo --json

# モデル解析（GGUF / Safetensors 単体・分割 / VOPT / 3DGS .ply）
./target/release/verifopt inspect path/to/model.gguf --json

# Level 0 無劣化 Po2 平衡化（または 3DGS Morton + クォータニオン正準化）
./target/release/verifopt optimize --src path/to/model.gguf --out path/to/out_l0.gguf --level 0

# ドメイン公平パレート混合量子化（O(1)-RAM ストリーミング書出し + Zero-TCB 検証）
./target/release/verifopt optimize \
  --src path/to/model.gguf --out path/to/out_pareto.gguf --level 2 --dynamic-quant pareto --target-bpw 4.74

# 単独 Zero-TCB ディスク検証（auto / witness / disk-exact / disk-quant）
./target/release/verifopt verify --src path/to/src.gguf --dst path/to/out.gguf --mode auto --threads 16

# 無損失 SwiGLU 死ニューロン密度圧縮（未量子化 GGUF / Safetensors）
./target/release/verifopt density --src path/to/model-bf16.gguf --out path/to/model-dense.gguf

# 学習エンジン自己診断・CPU ベンチマーク・チェックポイント密度圧縮
./target/release/verifopt train-selftest
./target/release/verifopt train-bench --steps 20 --hidden 512
./target/release/verifopt train-density --src ffn.npz --out ffn_dense.npz
```

### 3. ローカル WebUI（Rust C-ABI 直結の軽量 FastAPI）

WebUI は `fastapi` / `uvicorn` / `pydantic` のみで動作し（ML フレームワーク不要）、`ctypes` 経由でネイティブ Rust `verifopt_inference` を直接呼び出します。

```bash
pip install -r verifopt-inference/webui/requirements.txt
# Windows (PowerShell 5.1+)
.\verifopt-inference\webui\start_webui.ps1
# Linux / macOS
./verifopt-inference/webui/start_webui.sh
# 直接起動:
python verifopt-inference/webui/server.py --host 127.0.0.1 --port 8765
```

ブラウザで `http://127.0.0.1:8765` を開きます（日本語 / EN / 中文 / 한국어、ライト/ダークテーマ、SSE ライブ進捗、JSON 検証証明書ダウンロード対応）。詳細は [`verifopt-inference/webui/README.md`](verifopt-inference/webui/README.md) を参照してください。

### 4. Why3 形式証明の再現（`139 / 139 Valid`・公理 0）

```bash
docker build -t verifopt-why3:latest -f proofs/Dockerfile proofs
docker run --rm -v "$(pwd)/proofs:/work" verifopt-why3:latest \
  prove -P z3 -a split_vc -t 10 /work/verifopt_complete.mlw
```

## ベンチマーク・検証結果（v0.1）

### ネイティブ Rust + C-ABI 実測サマリ（100% CPU のみ）

| 検証項目 | 実測結果 |
|---|---|
| **Why3 形式証明（`proofs/verifopt_complete.mlw`）** | **`139 / 139 Valid`**（12 モジュール：定理 `128` VC + C 抽出監査 `11` VC）、**公理 `0`**、**`real./.` `0`**、EXIT 0 |
| **Rust ワークスペース（`cargo test --release --workspace`）** | **`19 / 19 PASS`**、コンパイラ警告 **`0`**、外部クレート **`0`** |
| **LFM3-1.7B ストリーミング・パレート量子化（CPU・`target_bpw=4.74`）** | **`984.66 MiB`**（公式 `Q4_K_M` `1,048.69 MiB` 比 `-6.1%`）、実測 **`4.7778 bpw`**、CPU エンドツーエンド **`39.83 秒`**（O(1) RAM）、Zero-TCB `disk-quant` **`154 / 154 PASS`**（`7,149,376` ブロック・NaN/Inf `0`・`1.56 秒`） |
| **WebUI + LFM3-1.7B 実動作 HTTP/SSE 検証（CPU）** | `pytest webui/test_webui.py` **`12 / 12 PASS`** ＋ ライブ `/api/inspect`、`/api/verify`（`7,139,520` ブロック・`1.69 秒`）、`/api/jobs` SSE ＋ 検証証明書（`2.46 秒`・`verified=true`） |
| **Rust 学習エンジン（`verifopt train-bench --hidden 512`）** | **BF16-SR + MXFP8 モーメンタム**: `2.10 ms/step`（**`250.2 M params/s`**, `3.05 B/p`）；**常駐 MXFP8 + 20-bit SR**: `2.08 ms/step`（**`252.3 M params/s`**, `2.08 B/p`）；MXFP8 勾配累積: `1.03125 B/p` |
| **無損失 SwiGLU 密度圧縮** | 完全ゼロ SwiGLU ニューロン除去でコサイン類似度 **`1.000000000`**（`exact=true`）、量子化済みモデルは安全にスキップ |

### リファレンス GPU ベンチマーク（`n = 5`、RTX 5070 Ti）

LLM・KV キャッシュ・Diffusion・3DGS の詳細な実測表およびグラフは [`verifopt-inference/README.ja.md`](verifopt-inference/README.ja.md) を参照してください。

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

## ライセンス

MIT License（[`LICENSE`](LICENSE)）。
