"""
VerifOpt V2 Unified One-Command Workflow Pipeline (Pure Heap-MCKP).

Chains in a single reproducible command:
  [1] Streaming GPU FP32 Bit-Exact Po2 + Element-Wise Bit Verification + Rust/Z3 Proof
  [2] O(N*M*log N) Heap-MCKP Optimal Bit Allocation
  [3] Unmodified llama-quantize.exe
  [4] Post-Quantization Binary GGUF Audit
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from cert_mix_quant import verify_quantized_gguf
from verif_opt import optimize_gguf_streaming


def main():
    p = argparse.ArgumentParser(description="VerifOpt V2 End-to-End One-Command Pipeline (Heap-MCKP)")
    p.add_argument("--src", required=True, help="Input BF16 GGUF")
    p.add_argument("--out", required=True, help="Final quantized GGUF output")
    p.add_argument("--work-bf16", default=None, help="Intermediate Bit-Exact Po2 BF16 GGUF (reused if --skip-opt)")
    p.add_argument("--skip-opt", action="store_true", help="Reuse existing --work-bf16 without re-running Step 1")
    p.add_argument("--imatrix", default=None, help="Optional imatrix GGUF")
    p.add_argument("--target-bpw", type=float, default=5.05, help="Target avg bpw for Heap-MCKP")
    p.add_argument("--allow-iq4xs", action="store_true", help="Allow iq4_xs in Heap-MCKP")
    p.add_argument("--emb-min-bpw", type=float, default=4.5, help="Minimum bpw for token_embd/output.weight")
    p.add_argument("--spec-out", required=True, help="Output --tensor-type-file path")
    p.add_argument("--cert-stem", default="pipeline_v2_certs")
    p.add_argument("--verify-backend", default="fast")
    p.add_argument("--llama-quantize", default="tools/llama-cpp/llama-quantize.exe")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    t0 = time.time()
    bf16_opt = args.work_bf16 or str(Path(args.out).with_suffix(".po2.bf16.gguf"))
    summary: dict = {"src": args.src, "out": args.out}

    # Step 1: Bit-Exact Po2 + GPU Element-Wise Check + Rust/Z3 Proof
    if not args.skip_opt:
        summary["opt"] = optimize_gguf_streaming(
            args.src, bf16_opt, args.imatrix, mode="bit_exact_po2",
            cert_stem=args.cert_stem, verify_backend=args.verify_backend,
        )
        assert summary["opt"]["why3_cert_valid"], "Formal verification failed!"
    else:
        assert Path(bf16_opt).exists(), f"--skip-opt specified but {bf16_opt} not found"

    # Step 2: O(N*M*log N) Heap-MCKP Optimal Bit Allocation
    cmd = [
        sys.executable, "src/cert_mix_quant.py",
        "--src", bf16_opt, "--target-bpw", str(args.target_bpw),
        "--emb-min-bpw", str(args.emb_min_bpw),
        "--out-file", args.spec_out, "--no-q3k",
    ]
    if not args.allow_iq4xs:
        cmd.append("--no-iq4xs")
    if args.imatrix:
        cmd += ["--imatrix", args.imatrix]
    subprocess.run(cmd, check=True)

    # Step 3: Unmodified llama-quantize
    t_q = time.time()
    subprocess.run([args.llama_quantize, "--tensor-type-file", args.spec_out, bf16_opt, args.out, "Q4_K_M"], check=True)
    summary["quantize_s"] = round(time.time() - t_q, 2)

    # Step 4: Post-Quantization Binary GGUF Audit
    ok, checked, mismatches = verify_quantized_gguf(args.out, args.spec_out)
    assert ok, f"Post-quant audit failed ({len(mismatches)} mismatches): {mismatches[:5]}"
    summary["post_quant_audit"] = {"ok": ok, "tensors_checked": checked}
    summary["total_elapsed_s"] = round(time.time() - t0, 2)
    summary["output_mib"] = round(Path(args.out).stat().st_size / (1024 * 1024), 1)
    print(f"[VerifPipeline V2] DONE -> {args.out} ({summary['output_mib']} MiB, {checked} tensors audited) in {summary['total_elapsed_s']}s")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
