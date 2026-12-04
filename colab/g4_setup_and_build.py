#!/usr/bin/env python3
"""Setup Zig 0.17.1 + Rust + maturin in /tmp/epfk_tools, compile multi-SM fatbin,
run Zig AVX-512 & Cargo Linux/Blackwell tests, and build/install the Linux cp313 wheel.

Does NOT touch /tmp/models/ or running llama-server VRAM.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

TAR_SRC = Path("/tmp/epochfork_src.tar.gz")
WORK = Path("/tmp/epochfork_work")
TOOLS = Path("/tmp/epfk_tools")
ZIG_DIR = TOOLS / "zig"
CARGO_HOME = TOOLS / "cargo"
RUSTUP_HOME = TOOLS / "rustup"


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.stdout:
        tail = res.stdout[-4000:]
        print(tail, flush=True)
    if res.returncode != 0:
        raise subprocess.CalledProcessError(res.returncode, cmd, output=res.stdout)


def ensure_zig_0171() -> Path:
    existing = list(ZIG_DIR.glob("zig-*/zig"))
    if existing and existing[0].is_file():
        print(f"Zig already installed: {existing[0]}", flush=True)
        return existing[0]

    ZIG_DIR.mkdir(parents=True, exist_ok=True)
    urls = []
    try:
        with urllib.request.urlopen("https://ziglang.org/download/index.json", timeout=20) as resp:
            idx = json.loads(resp.read().decode("utf-8"))
        if "0.17.1" in idx and "x86_64-linux" in idx["0.17.1"]:
            urls.append(idx["0.17.1"]["x86_64-linux"]["tarball"])
    except Exception as exc:
        print(f"WARN: ziglang index fetch failed ({exc}), using direct URLs", flush=True)

    urls.extend([
        "https://ziglang.org/download/0.17.1/zig-x86_64-linux-0.17.1.tar.xz",
        "https://ziglang.org/download/0.17.1/zig-linux-x86_64-0.17.1.tar.xz",
    ])
    tar_path = ZIG_DIR / "zig-0.17.1.tar.xz"
    last_err = None
    for url in urls:
        try:
            print(f"Downloading Zig 0.17.1 from {url}", flush=True)
            urllib.request.urlretrieve(url, tar_path)
            break
        except Exception as exc:
            last_err = exc
    else:
        raise RuntimeError(f"Failed to download Zig 0.17.1: {last_err}")

    run(["tar", "-xJf", str(tar_path), "-C", str(ZIG_DIR)])
    tar_path.unlink(missing_ok=True)
    bins = list(ZIG_DIR.glob("zig-*/zig"))
    if not bins:
        raise FileNotFoundError(f"Zig binary not found under {ZIG_DIR}")
    return bins[0]


def ensure_rust(env: dict[str, str]) -> Path:
    cargo_bin = CARGO_HOME / "bin" / "cargo"
    if cargo_bin.is_file():
        print(f"Cargo already installed: {cargo_bin}", flush=True)
        return CARGO_HOME / "bin"

    CARGO_HOME.mkdir(parents=True, exist_ok=True)
    RUSTUP_HOME.mkdir(parents=True, exist_ok=True)
    rustup_sh = TOOLS / "rustup-init.sh"
    urllib.request.urlretrieve("https://sh.rustup.rs", rustup_sh)
    run(["sh", str(rustup_sh), "-y", "--profile", "minimal", "--no-modify-path"], env=env)
    rustup_sh.unlink(missing_ok=True)
    return CARGO_HOME / "bin"


def main() -> None:
    if not TAR_SRC.is_file():
        raise FileNotFoundError(f"Missing uploaded tarball: {TAR_SRC}")

    # Extract fresh source tree without touching /tmp/models or existing GPU processes
    if WORK.exists():
        # Preserve target/ across rebuilds if present, clean source files cleanly
        target_bak = TOOLS / "target_bak"
        if (WORK / "target").exists():
            if target_bak.exists():
                shutil.rmtree(target_bak)
            shutil.move(str(WORK / "target"), str(target_bak))
        shutil.rmtree(WORK)
        WORK.mkdir(parents=True, exist_ok=True)
        if target_bak.exists():
            shutil.move(str(target_bak), str(WORK / "target"))
    else:
        WORK.mkdir(parents=True, exist_ok=True)

    run(["tar", "-xzf", str(TAR_SRC), "-C", str(WORK)])

    # 1. Compile multi-SM CUDA fatbin via nvcc 13.0 (sm_75, 80, 89, 90, 120 + compute_120 PTX)
    run([sys.executable, str(WORK / "colab/build_fatbin.py")], cwd=WORK)

    # 2. Prepare Zig 0.17.1 + Rust minimal toolchain in /tmp/epfk_tools
    env = os.environ.copy()
    env["CARGO_HOME"] = str(CARGO_HOME)
    env["RUSTUP_HOME"] = str(RUSTUP_HOME)
    zig_bin = ensure_zig_0171()
    cargo_bin_dir = ensure_rust(env)
    env["ZIG"] = str(zig_bin)
    env["PATH"] = f"{zig_bin.parent}:{cargo_bin_dir}:{env.get('PATH', '')}"

    run([str(zig_bin), "version"], env=env)
    run(["rustc", "--version"], env=env)
    run(["cargo", "--version"], env=env)

    # 3. Verify Zig unit tests on real AMD EPYC Zen 5 (AVX-512 x86_64_v4!)
    run([str(zig_bin), "build", "test", "--summary", "all"], cwd=WORK, env=env)

    # 4. Verify Rust workspace tests on Linux + Blackwell sm_120 libcuda.so.1 + TLS 1.3!
    run(["cargo", "test", "--workspace", "--exclude", "epochfork-py", "-j4"], cwd=WORK, env=env)

    # 5. Install maturin and build/install native cp313 Linux wheel
    if shutil.which("maturin") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "maturin"], env=env)
    wheel_dir = WORK / "dist"
    wheel_dir.mkdir(exist_ok=True)
    for old in wheel_dir.glob("*.whl"):
        old.unlink()

    run(
        [
            "maturin",
            "build",
            "--release",
            "-m",
            "crates/epochfork-py/Cargo.toml",
            "--interpreter",
            sys.executable,
            "--out",
            str(wheel_dir),
        ],
        cwd=WORK,
        env=env,
    )
    wheels = sorted(wheel_dir.glob("epochfork-*.whl"))
    if not wheels:
        raise FileNotFoundError(f"No built wheel found in {wheel_dir}")
    print(f"Built wheel: {wheels[-1]} ({wheels[-1].stat().st_size} bytes)", flush=True)
    run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", str(wheels[-1])], env=env)

    # Quick import + hw_info sanity check
    run(
        [
            sys.executable,
            "-c",
            "import epochfork, json; print('COLAB_HW_INFO:', json.dumps(epochfork.hw_info()))",
        ],
        env=env,
    )
    print("G4_SETUP_AND_BUILD_OK", flush=True)


if __name__ == "__main__":
    main()
