#!/usr/bin/env python3
"""Setup Zig 0.17.1 + Rust + maturin in /tmp/epfk_tools, compile multi-SM fatbin,
run Zig AVX-512 & Cargo Linux/Blackwell tests, and build/install the Linux cp313 wheel.

Does NOT touch /tmp/models/ or running llama-server VRAM.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
DOWNLOAD_TIMEOUT_S = 60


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


def download_verified(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None,
    timeout: int = DOWNLOAD_TIMEOUT_S,
) -> str:
    """Download `url` via `urlopen(timeout=...)` to a temp file, verify SHA-256, and `os.replace`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            with open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {digest}"
            )
        os.replace(tmp_path, dest)
        return digest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def ensure_zig_0171() -> Path:
    existing = list(ZIG_DIR.glob("zig-*/zig"))
    if existing and existing[0].is_file():
        print(f"Zig already installed: {existing[0]}", flush=True)
        return existing[0]

    ZIG_DIR.mkdir(parents=True, exist_ok=True)
    urls: list[str] = []
    expected_sha256: str | None = os.environ.get("EPFK_ZIG_0171_SHA256")
    try:
        with urllib.request.urlopen(
            "https://ziglang.org/download/index.json", timeout=DOWNLOAD_TIMEOUT_S
        ) as resp:
            idx = json.loads(resp.read().decode("utf-8"))
        entry = idx.get("0.17.1", {}).get("x86_64-linux")
        if entry:
            if "tarball" in entry:
                urls.append(entry["tarball"])
            # Never overwrite an explicit user-pinned EPFK_ZIG_0171_SHA256 with index.json!
            if expected_sha256 is None and "shasum" in entry:
                expected_sha256 = entry["shasum"]
    except Exception as exc:
        print(f"WARN: ziglang index fetch failed ({exc}), checking fallback SHA-256", flush=True)

    if not expected_sha256:
        raise RuntimeError(
            "Refusing to download Zig 0.17.1 without a verified SHA-256 "
            "(ziglang index.json did not provide 0.17.1/x86_64-linux shasum and "
            "EPFK_ZIG_0171_SHA256 is unset)"
        )

    for fallback_url in (
        "https://ziglang.org/download/0.17.1/zig-x86_64-linux-0.17.1.tar.xz",
        "https://ziglang.org/download/0.17.1/zig-linux-x86_64-0.17.1.tar.xz",
    ):
        if fallback_url not in urls:
            urls.append(fallback_url)

    tar_path = ZIG_DIR / "zig-0.17.1.tar.xz"
    last_err = None
    for url in urls:
        try:
            print(f"Downloading Zig 0.17.1 from {url}", flush=True)
            download_verified(
                url, tar_path, expected_sha256=expected_sha256, timeout=DOWNLOAD_TIMEOUT_S
            )
            break
        except Exception as exc:
            last_err = exc
    else:
        raise RuntimeError(f"Failed to download and verify Zig 0.17.1: {last_err}")

    run(["tar", "-xJf", str(tar_path), "-C", str(ZIG_DIR)])
    tar_path.unlink(missing_ok=True)
    bins = list(ZIG_DIR.glob("zig-*/zig"))
    if not bins:
        raise FileNotFoundError(f"Zig binary not found under {ZIG_DIR}")
    return bins[0]


def ensure_rust(env: dict[str, str], *, allow_unverified_rustup: bool = False) -> Path:
    cargo_bin = CARGO_HOME / "bin" / "cargo"
    if cargo_bin.is_file():
        print(f"Cargo already installed: {cargo_bin}", flush=True)
        return CARGO_HOME / "bin"

    expected_sha256 = os.environ.get("EPFK_RUSTUP_SHA256")
    allow_env = os.environ.get("EPFK_ALLOW_UNVERIFIED_RUSTUP", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if not expected_sha256:
        if not (allow_unverified_rustup or allow_env):
            raise RuntimeError(
                "Refusing to execute unverified https://sh.rustup.rs without EPFK_RUSTUP_SHA256. "
                "Set EPFK_RUSTUP_SHA256=<sha256> or pass --allow-unverified-rustup / "
                "EPFK_ALLOW_UNVERIFIED_RUSTUP=1 to override."
            )
        print(
            "WARN: Downloading rustup-init.sh without SHA-256 verification (explicit override enabled)",
            flush=True,
        )

    CARGO_HOME.mkdir(parents=True, exist_ok=True)
    RUSTUP_HOME.mkdir(parents=True, exist_ok=True)
    rustup_sh = TOOLS / "rustup-init.sh"
    download_verified(
        "https://sh.rustup.rs",
        rustup_sh,
        expected_sha256=expected_sha256,
        timeout=DOWNLOAD_TIMEOUT_S,
    )
    run(["sh", str(rustup_sh), "-y", "--profile", "minimal", "--no-modify-path"], env=env)
    rustup_sh.unlink(missing_ok=True)
    return CARGO_HOME / "bin"


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup and build EpochFork on Colab G4")
    parser.add_argument(
        "--allow-unverified-rustup",
        action="store_true",
        help="Allow downloading rustup-init.sh when EPFK_RUSTUP_SHA256 is unset",
    )
    args = parser.parse_args()

    if not TAR_SRC.is_file():
        raise FileNotFoundError(f"Missing uploaded tarball: {TAR_SRC}")

    # Ensure TOOLS parent exists before backing up target/ across rebuilds
    TOOLS.mkdir(parents=True, exist_ok=True)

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

    # 1. Compile multi-SM CUDA fatbin via nvcc (sm_75..90 + PTX, + sm_100/120 on CUDA >= 12.8)
    run([sys.executable, str(WORK / "colab/build_fatbin.py")], cwd=WORK)

    # 2. Prepare Zig 0.17.1 + Rust minimal toolchain in /tmp/epfk_tools
    env = os.environ.copy()
    env["CARGO_HOME"] = str(CARGO_HOME)
    env["RUSTUP_HOME"] = str(RUSTUP_HOME)
    zig_bin = ensure_zig_0171()
    cargo_bin_dir = ensure_rust(env, allow_unverified_rustup=args.allow_unverified_rustup)
    env["ZIG"] = str(zig_bin)
    env["PATH"] = f"{zig_bin.parent}:{cargo_bin_dir}:{env.get('PATH', '')}"

    run([str(zig_bin), "version"], env=env)
    run(["rustc", "--version"], env=env)
    run(["cargo", "--version"], env=env)

    # 3. Verify Zig unit tests on real AMD EPYC Zen 5 (AVX-512 x86_64_v4!)
    run([str(zig_bin), "build", "test", "--summary", "all"], cwd=WORK, env=env)

    # 4. Verify Rust workspace tests on Linux + Blackwell sm_120 libcuda.so.1 + TLS 1.3!
    run(["cargo", "test", "--workspace", "--exclude", "epochfork-py", "-j4"], cwd=WORK, env=env)

    # 5. Install maturin (checked in active Python environment) and build/install native wheel
    if importlib.util.find_spec("maturin") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "maturin"], env=env)
    wheel_dir = WORK / "dist"
    wheel_dir.mkdir(exist_ok=True)
    for old in wheel_dir.glob("*.whl"):
        old.unlink()

    run(
        [
            sys.executable,
            "-m",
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

    # 6. Run full Python regression & E2E test suite on Linux AVX-512 + Blackwell!
    if importlib.util.find_spec("pytest") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "pytest"], env=env)
    run([sys.executable, "-m", "pytest", "tests/python", "-v"], cwd=WORK, env=env)
    print("G4_SETUP_AND_BUILD_OK", flush=True)


if __name__ == "__main__":
    main()
