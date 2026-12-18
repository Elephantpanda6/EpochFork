use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn locate_zig_in(
    zig_env: Option<String>,
    path_env: Option<std::ffi::OsString>,
    local_app: Option<String>,
    is_windows: bool,
) -> PathBuf {
    if let Some(path) = zig_env {
        if !path.trim().is_empty() {
            let p = PathBuf::from(&path);
            if p.is_file() {
                return p;
            }
            panic!(
                "ZIG environment variable is set to '{}' which does not point to an existing executable file",
                path
            );
        }
    }
    let names: &[&str] = if is_windows { &["zig.exe"] } else { &["zig"] };
    if let Some(paths) = path_env {
        for dir in env::split_paths(&paths) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    if is_windows {
        if let Some(local_app) = local_app {
            let pkgs = Path::new(&local_app)
                .join("Microsoft")
                .join("WinGet")
                .join("Packages");
            if let Ok(entries) = std::fs::read_dir(pkgs) {
                for entry in entries.flatten() {
                    if entry.file_name().to_string_lossy().starts_with("zig.zig") {
                        if let Ok(sub) = std::fs::read_dir(entry.path()) {
                            for child in sub.flatten() {
                                let exe = child.path().join("zig.exe");
                                if exe.is_file() {
                                    return exe;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    panic!("zig 0.17.1 executable not found on PATH, ZIG env var, or WinGet packages");
}

fn locate_zig() -> PathBuf {
    locate_zig_in(
        env::var("ZIG").ok(),
        env::var_os("PATH"),
        env::var("LOCALAPPDATA").ok(),
        cfg!(windows),
    )
}

fn compile_unit(
    zig: &Path,
    zig_target: &str,
    mcpu: &str,
    opt_flag: &str,
    pic: bool,
    src: &Path,
    out_file: &Path,
    cache_dir: &Path,
) {
    let mut cmd = Command::new(zig);
    cmd.args([
        "build-lib",
        "-fllvm",
        "-target",
        zig_target,
        &format!("-mcpu={mcpu}"),
        opt_flag,
    ]);
    if pic {
        cmd.arg("-fPIC");
        cmd.arg("-fno-stack-check");
    }
    cmd.arg("--cache-dir").arg(cache_dir);
    cmd.arg(format!("-femit-bin={}", out_file.display()));
    cmd.arg(src);

    let status = cmd.status().expect("failed to invoke zig build-lib");
    assert!(
        status.success(),
        "zig build-lib failed for {} ({}) with {}",
        src.display(),
        mcpu,
        status
    );
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let kernel_src = workspace_root.join("kernels").join("cpu-x64").join("src");

    for file in ["root.zig", "avx2.zig", "avx512.zig", "fast_v2.zig"] {
        println!("cargo:rerun-if-changed={}", kernel_src.join(file).display());
    }
    println!("cargo:rerun-if-env-changed=ZIG");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    assert_eq!(
        target_arch, "x86_64",
        "EpochFork targets x86_64 exclusively (got {target_arch})"
    );

    let (zig_target, is_windows, pic) = match (target_os.as_str(), target_env.as_str()) {
        ("windows", "msvc") => ("x86_64-windows-msvc", true, false),
        ("windows", "gnu") => ("x86_64-windows-gnu", true, false),
        ("linux", "musl") => ("x86_64-linux-musl", false, true),
        ("linux", _) => ("x86_64-linux-gnu", false, true),
        other => panic!("unsupported EpochFork target: {other:?}"),
    };

    let opt_level = env::var("OPT_LEVEL").unwrap_or_else(|_| "0".to_string());
    let opt_flag = if matches!(opt_level.as_str(), "2" | "3" | "s" | "z") {
        "-OReleaseFast"
    } else {
        "-OReleaseSafe"
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cache_dir = out_dir.join("zig-cache");
    let zig = locate_zig();

    let units = [
        ("epochfork_k_avx2", "x86_64_v3", "avx2.zig"),
        ("epochfork_k_avx512", "x86_64_v4", "avx512.zig"),
        ("epochfork_k_core", "x86_64", "root.zig"),
        ("epochfork_k_fast_v2", "x86_64", "fast_v2.zig"),
    ];

    for (lib_name, mcpu, src_file) in units {
        let filename = if is_windows && target_env == "msvc" {
            format!("{lib_name}.lib")
        } else {
            format!("lib{lib_name}.a")
        };
        compile_unit(
            &zig,
            zig_target,
            mcpu,
            opt_flag,
            pic,
            &kernel_src.join(src_file),
            &out_dir.join(&filename),
            &cache_dir,
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    // Link core before ISA units so dependent symbols resolve cleanly on GNU ld as well as MSVC link.exe
    println!("cargo:rustc-link-lib=static=epochfork_k_core");
    println!("cargo:rustc-link-lib=static=epochfork_k_avx2");
    println!("cargo:rustc-link-lib=static=epochfork_k_avx512");
    println!("cargo:rustc-link-lib=static=epochfork_k_fast_v2");
}
