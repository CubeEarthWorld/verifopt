"""
VerifOpt V3 — Safetensors CLI Wrapper (delegates to unified `verif_opt_v3.py`, eliminating V2 B6/B7/B18 duplication).
"""
from __future__ import annotations

import argparse
from verif_opt_v3 import optimize_model_v3


def main():
    p = argparse.ArgumentParser(description="VerifOpt V3 Streaming Safetensors Optimizer (single & sharded)")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--mode", choices=["bf16_lossless_po2", "quant_prep"], default="bf16_lossless_po2")
    p.add_argument("--cert-stem", default="safetensors_v3_certs")
    p.add_argument("--verify-backend", default="fast")
    args = p.parse_args()
    res = optimize_model_v3(
        args.src, args.dst, mode=args.mode, cert_stem=args.cert_stem, verify_backend=args.verify_backend
    )
    raise SystemExit(0 if res["why3_cert_valid"] else 1)


if __name__ == "__main__":
    main()
