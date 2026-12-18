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

V2_SRC = REPO_ROOT / "kernels" / "cuda" / "src" / "v2_kernels.cu"
V2_OUT = REPO_ROOT / "kernels" / "cuda" / "epochfork_v2_kernels.fatbin"
V2_MANIFEST = REPO_ROOT / "kernels" / "cuda" / "v2_fatbin.manifest.json"

TARGETS = (
    (SRC, OUT, MANIFEST),
    (V2_SRC, V2_OUT, V2_MANIFEST),
)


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


def compile_fatbin(
    src: Path,
    out: Path,
    manifest: Path,
    cuda_version: tuple[int, int],
    gencodes: list[str],
) -> None:
    """Compile a single `.cu` source to a multi-SM `.fatbin` and publish its SHA-256 manifest atomically."""
    if not src.is_file():
        raise FileNotFoundError(f"Missing CUDA kernel source: {src}")
    out.parent.mkdir(parents=True, exist_ok=True)

    tmp_out = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    cmd = ["nvcc", "--fatbin", "-O3", *gencodes, str(src), "-o", str(tmp_out)]
    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_out, out)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise

    src_digest = hashlib.sha256(src.read_bytes()).hexdigest()
    data = out.read_bytes()
    digest = hashlib.sha256(data).hexdigest()

    manifest_obj = {
        "source_file": src.relative_to(REPO_ROOT).as_posix(),
        "fatbin_file": out.relative_to(REPO_ROOT).as_posix(),
        "source_sha256": src_digest,
        "fatbin_sha256": digest,
        "fatbin_bytes": len(data),
        "cuda_version": f"{cuda_version[0]}.{cuda_version[1]}",
        "gencodes": [g for g in gencodes if g != "-gencode"],
    }
    tmp_manifest = manifest.with_name(f".{manifest.name}.{os.getpid()}.tmp")
    try:
        tmp_manifest.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest)
    except Exception:
        tmp_manifest.unlink(missing_ok=True)
        raise

    print(f"FATBIN_OK path={out} bytes={len(data)} sha256={digest} src_sha256={src_digest}")


def main() -> None:
    ver_out = subprocess.check_output(["nvcc", "--version"], text=True)
    print(ver_out.strip())
    cuda_version = parse_nvcc_version(ver_out)
    gencodes = build_gencodes(cuda_version)

    for src, out, manifest in TARGETS:
        compile_fatbin(src, out, manifest, cuda_version, gencodes)


if __name__ == "__main__":
    main()
