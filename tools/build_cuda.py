"""
Cross-platform build script for VerifOpt V11 CUDA fused kernel library:
  - Windows: invokes MSVC vcvars64.bat + nvcc -O3 -arch=sm_120 --shared -> tools/verifopt_cuda.dll
  - Linux:   invokes nvcc -O3 -Xcompiler -fPIC --shared -> tools/verifopt_cuda.so

STRICT RULE: NEVER passes --use_fast_math so IEEE-754 tie-breaking matches PyTorch!
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
SRC_CU = TOOLS_DIR / "verifopt_cuda.cu"


def detect_cuda_arch() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "sm_120"


def find_nvcc() -> str:
    found = shutil.which("nvcc")
    if found:
        return found
    for ver in ("v12.8", "v12.6", "v12.4", "v12.1"):
        p = Path(rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\{ver}\bin\nvcc.exe")
        if p.exists():
            return str(p)
    raise FileNotFoundError("nvcc not found in PATH or standard CUDA toolkit directories")


def find_vcvars64() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("MSVC vcvars64.bat not found")


def build(arch: str | None = None) -> Path:
    arch = arch or detect_cuda_arch()
    nvcc = find_nvcc()
    is_win = platform.system() == "Windows"
    out_lib = TOOLS_DIR / ("verifopt_cuda.dll" if is_win else "verifopt_cuda.so")

    if is_win:
        vcvars = find_vcvars64()
        # Clean MSVC link artifacts (.exp, .lib) automatically after build
        cmd = (
            f'call "{vcvars}" >nul && '
            f'"{nvcc}" -O3 --fmad=false -arch={arch} --shared -Xcompiler "/W3,/utf-8" '
            f'-o "{out_lib}" "{SRC_CU}"'
        )
        print(f"[build_cuda] Windows nvcc build ({arch}, strict IEEE-754, NO --use_fast_math)...")
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")
        if res.stdout:
            print(res.stdout.strip())
        if res.stderr:
            print(res.stderr.strip(), file=sys.stderr)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc build failed (RC={res.returncode})")
        for ext in (".exp", ".lib"):
            junk = out_lib.with_suffix(ext)
            if junk.exists():
                junk.unlink()
    else:
        cmd = [
            nvcc, "-O3", "--fmad=false", f"-arch={arch}", "--shared",
            "-Xcompiler", "-fPIC,-Wall",
            "-o", str(out_lib), str(SRC_CU),
        ]
        print(f"[build_cuda] Linux nvcc build ({arch}, strict IEEE-754, NO --use_fast_math)...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.stdout:
            print(res.stdout.strip())
        if res.stderr:
            print(res.stderr.strip(), file=sys.stderr)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc build failed (RC={res.returncode})")

    print(f"[build_cuda] Built {out_lib} ({out_lib.stat().st_size:,} bytes)")
    return out_lib


if __name__ == "__main__":
    arch_arg = sys.argv[1] if len(sys.argv) > 1 else None
    build(arch_arg)
