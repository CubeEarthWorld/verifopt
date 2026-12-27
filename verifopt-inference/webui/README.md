# VerifOpt WebUI（日本語 / English / 简体中文 / 한국어）

Windows・Linux 両対応、Node ビルド不要の VerifOpt 形式検証ワークベンチ WebUI です。
入力モデル（LLM・Diffusion 画像生成 / 拡散言語モデル・3DGS）を選択するとモダリティ・形式・量子化状態を自動認識し、劣化許容レベル（Level 0–4）と保存形式・詳細パラメータを指定して最適化・Zero-TCB Rust 検証を実行できます。

Cross-platform (Windows & Linux) multilingual WebUI (Japanese / English / Simplified Chinese / Korean) for VerifOpt, backed directly by the native Rust C-ABI (`verifopt_bridge.py` -> `verifopt_inference`) with zero runtime Node build step and zero ML framework dependencies.

---

## 1. 依存パッケージのインストール / Install Dependencies

```bash
# uv を使う場合 (推奨 / Recommended)
uv pip install --python .venv/Scripts/python.exe -r webui/requirements.txt   # Windows
uv pip install --python .venv/bin/python -r webui/requirements.txt           # Linux

# pip を使う場合
pip install -r webui/requirements.txt
```

## 2. 起動方法 / Launch

### Windows (PowerShell 5.1+)

```powershell
.\webui\start_webui.ps1
# オプション例 / Options:
.\webui\start_webui.ps1 -Host 127.0.0.1 -Port 8765 -NoBrowser
```

### Linux / macOS (Bash)

```bash
chmod +x webui/start_webui.sh
./webui/start_webui.sh
# オプション例 / Options:
./webui/start_webui.sh --host 127.0.0.1 --port 8765 --no-browser
```

### Python 直接起動 / Direct Python Launch

```bash
python webui/server.py --host 127.0.0.1 --port 8765
```

ブラウザで `http://127.0.0.1:8765` を開きます（既定言語は日本語、ヘッダー右上で `日本語 / EN / 中文 / 한국어` とライト/ダークテーマを即時切替できます）。

モデルのパスは貼り付け・ドロップで自動解析され、`models/` 内のモデルはワンクリックで選べます。デザイントークン・状態色・レイアウト規則は [`DESIGN.md`](DESIGN.md) を参照してください。
Paths can be pasted or dropped to auto-inspect; models in `models/` are one click away. See [`DESIGN.md`](DESIGN.md) for tokens, state colours and layout rules.

---

## 3. 対応モダリティ・形式 / Supported Modalities & Formats

- **LLM**:
  - **GGUF** (`.gguf`): BF16/FP16 からの最適化、および既量子化 GGUF に対する Composable Mode（Level 0 自動 `--preserve-codes` Q8_K Denoise / Level 1–4 最適化）
  - **Safetensors** (`.safetensors` 単体 / Sharded フォルダ `model.safetensors.index.json`)
  - **MLX** (`weights.npz` または `quantization` 付き `config.json` フォルダ)
  - **PyTorch** (`.pt`, `.pth`, `.bin`) / **NumPy NPZ** (`.npz`)
- **Diffusion 画像生成 / Diffusion Image** (`model_index.json` を含む Diffusers パイプラインフォルダ: UNet / DiT / Text Encoder / VAE 自動保護、`packed` / `compat` 出力)
- **拡散言語モデル / Diffusion LM** (`basil_duodit`, LLaDA, Dream, MDLM 等: AdaLN・`sigma_map`・`loop_write` 保護 + ループ層 $K^2$ 感度増幅)
- **3D Gaussian Splatting (3DGS)** (`.ply`, `.vgs`: Level 0 Morton 空間整列 + クォータニオン正準化による PSNR ∞、Level 1–4 `.vgs` 重要度圧縮 + `.ply` 互換デコード)

## 4. API エンドポイント / HTTP & SSE Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /` & `GET /static/*` | Static workbench UI (ES modules, offline-safe) |
| `GET /api/health` | Health & adopted champion metadata |
| `GET /api/sysinfo` | Hardware, CUDA IEEE-754 fused lib, Rust verifier, Why3 proof metadata |
| `GET /api/browse?path=...&filter=...` | Cross-platform file & model-directory browser (Windows drives / Linux roots) |
| `POST /api/inspect` | Universal model auto-detection & per-level BPW/size estimates |
| `POST /api/preview-cli` | Validated reproducible `verifopt optimize ...` native CLI preview |
| `POST /api/jobs` / `GET /api/jobs` / `GET /api/jobs/{id}` | Start & inspect background optimization jobs |
| `GET /api/jobs/{id}/events` | Server-Sent Events (SSE) live progress, logs & completion stream |
| `POST /api/jobs/{id}/cancel` | Cooperative cancellation via `cancel_event` |
| `GET /api/jobs/{id}/certificate` | Download JSON optimization & formal-verification certificate |
| `POST /api/verify` | Standalone Zero-TCB Rust `verif_checker` audit (`auto` / `disk-exact` / `disk-quant`) |
