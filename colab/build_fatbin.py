#!/usr/bin/env python3
"""Compile EpochFork's multi-SM CUDA fatbin on Colab (does NOT touch llama-server VRAM)."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

SRC = "/tmp/epochfork_work/kernels/cuda/src/pack_unpack.cu"
OUT = "/tmp/epochfork_work/kernels/cuda/epochfork_kernels.fatbin"


def main() -> None:
    if not os.path.isfile(SRC):
        raise FileNotFoundError(f"Missing CUDA kernel source: {SRC}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    # Detect nvcc version to pick all supported SMs (T4=75, A100=80, L4/RTX4060=89, H100=90, Blackwell=120)
    ver_out = subprocess.check_output(["nvcc", "--version"], text=True)
    print(ver_out.strip())

    gencodes = [
        "-gencode", "arch=compute_75,code=sm_75",
        "-gencode", "arch=compute_80,code=sm_80",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_90,code=sm_90",
        "-gencode", "arch=compute_120,code=sm_120",
        "-gencode", "arch=compute_120,code=compute_120",
    ]
    cmd = ["nvcc", "--fatbin", "-O3", "--use_fast_math", *gencodes, SRC, "-o", OUT]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    data = open(OUT, "rb").read()
    digest = hashlib.sha256(data).hexdigest()
    print(f"FATBIN_OK path={OUT} bytes={len(data)} sha256={digest}")


if __name__ == "__main__":
    main()
