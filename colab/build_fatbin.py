#!/usr/bin/env python3
"""Compile EpochFork's multi-SM CUDA fatbin on Colab (does NOT touch llama-server VRAM)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "kernels" / "cuda" / "src" / "pack_unpack.cu"
OUT = REPO_ROOT / "kernels" / "cuda" / "epochfork_kernels.fatbin"
MANIFEST = REPO_ROOT / "kernels" / "cuda" / "fatbin.manifest.json"


def parse_nvcc_version(ver_out: str) -> tuple[int, int]:
    """Parse `(major, minor)` CUDA toolkit version from `nvcc --version` output."""
    match = re.search(r"release\s+(\d+)\.(\d+)", ver_out)
    if not match:
        raise ValueError(f"Could not parse CUDA release version from nvcc output: {ver_out!r}")
    return int(match.group(1)), int(match.group(2))


def build_gencodes(cuda_version: tuple[int, int]) -> list[str]:
    """Build `-gencode` flags for Turing..Hopper + baseline PTX, gating Blackwell on CUDA >= 12.8."""
    # T4=75, A100=80, L4/RTX4060=89, H100=90 + baseline compute_90 PTX for forward JIT (incl. B100/B200)
    gencodes = [
        "-gencode", "arch=compute_75,code=sm_75",
        "-gencode", "arch=compute_80,code=sm_80",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_90,code=sm_90",
        "-gencode", "arch=compute_90,code=compute_90",
    ]
    if cuda_version >= (12, 8):
        # Blackwell datacenter (B100/B200 = sm_100) + workstation/consumer (sm_120) + compute_120 PTX
        gencodes.extend([
            "-gencode", "arch=compute_100,code=sm_100",
            "-gencode", "arch=compute_120,code=sm_120",
            "-gencode", "arch=compute_120,code=compute_120",
        ])
    return gencodes


def main() -> None:
    if not SRC.is_file():
        raise FileNotFoundError(f"Missing CUDA kernel source: {SRC}")
    OUT.parent.mkdir(parents=True, exist_ok=True)

    ver_out = subprocess.check_output(["nvcc", "--version"], text=True)
    print(ver_out.strip())
    cuda_version = parse_nvcc_version(ver_out)
    gencodes = build_gencodes(cuda_version)

    tmp_out = OUT.with_name(f".{OUT.name}.{os.getpid()}.tmp")
    cmd = ["nvcc", "--fatbin", "-O3", *gencodes, str(SRC), "-o", str(tmp_out)]
    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_out, OUT)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise

    src_digest = hashlib.sha256(SRC.read_bytes()).hexdigest()
    data = OUT.read_bytes()
    digest = hashlib.sha256(data).hexdigest()

    manifest_obj = {
        "source_file": "kernels/cuda/src/pack_unpack.cu",
        "fatbin_file": "kernels/cuda/epochfork_kernels.fatbin",
        "source_sha256": src_digest,
        "fatbin_sha256": digest,
        "fatbin_bytes": len(data),
        "cuda_version": f"{cuda_version[0]}.{cuda_version[1]}",
        "gencodes": [g for g in gencodes if g != "-gencode"],
    }
    tmp_manifest = MANIFEST.with_name(f".{MANIFEST.name}.{os.getpid()}.tmp")
    try:
        tmp_manifest.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, MANIFEST)
    except Exception:
        tmp_manifest.unlink(missing_ok=True)
        raise

    print(f"FATBIN_OK path={OUT} bytes={len(data)} sha256={digest} src_sha256={src_digest}")


if __name__ == "__main__":
    main()
