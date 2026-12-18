mod v2_commands;

use anyhow::Result;
use clap::{Parser, Subcommand};
use epochfork_ckpt::{list_committed_steps, load_manifest, verify_checkpoint};
use epochfork_core::{cpu_features, validate_path_component};
use epochfork_cuda::CudaContextHandle;
use epochfork_lineage::{
    bisect_checkpoint_steps, branch_run, export_blame_bundle, read_wal, wal_path, BisectVerdict,
};
use epochfork_net::{start_hub, HubClient, HubConfig, LocalLruCache};
use epochfork_store::DatasetStore;
use std::path::PathBuf;
use std::process::Command;

#[derive(Parser)]
#[command(
    name = "epochfork",
    version,
    about = "EpochFork — x86-64 + CUDA Git-style time-travel, elastic data & delta-checkpoint engine"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print detected x86-64 SIMD tier and NVIDIA CUDA Primary-Context device info.
    Hwinfo,
    /// Verify all `.epfk` shards (CRC32C + BLAKE3 Merkle roots) referenced by an MVCC view.
    Verify {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        view: String,
    },
    /// Create a zero-copy derived MVCC view quarantining specified doc IDs or low-quality docs.
    Quarantine {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        from: String,
        #[arg(long)]
        name: String,
        #[arg(long, value_delimiter = ',')]
        docs: Vec<u64>,
        #[arg(long)]
        min_quality: Option<f32>,
    },
    /// Inspect or verify committed Base/Delta checkpoints.
    Ckpt {
        #[command(subcommand)]
        action: CkptAction,
    },
    /// Verify a BLAKE3-chained Run-Lineage WAL (`run.epwal`) and report any torn crash tail.
    VerifyWal {
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        branch: String,
        #[arg(long, default_value_t = false)]
        allow_torn_tail: bool,
    },
    /// Fork a training run like Git from `(from_branch, from_step)` with zero data/checkpoint copy.
    Branch {
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        from_branch: String,
        #[arg(long)]
        from_step: u64,
        #[arg(long)]
        new_branch: String,
        #[arg(long)]
        view: String,
        #[arg(long, value_delimiter = ',')]
        drop_docs: Vec<u64>,
        #[arg(long)]
        min_quality: Option<f32>,
        #[arg(long)]
        lr: Option<f64>,
    },
    /// Export a self-contained forensic `.epbundle` for local RTX 4060 `replay_blame`.
    Blame {
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        branch: String,
        #[arg(long)]
        step: u64,
        #[arg(long)]
        view: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Binary-search committed checkpoints using an eval command (`{step}` substituted; exit 0=good, 1=bad, 125=skip).
    Bisect {
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        branch: String,
        #[arg(long)]
        good: u64,
        #[arg(long)]
        bad: u64,
        #[arg(long)]
        eval: String,
    },
    /// Run the TLS 1.3 multiplexed dataset + resumable delta-checkpoint Hub daemon.
    Serve {
        #[arg(long, default_value = "127.0.0.1:7443")]
        bind: String,
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long, env = "EPOCHFORK_HUB_TOKEN")]
        token: Option<String>,
        /// Read Hub auth token from a file (preferred over `--token` to keep secrets out of argv).
        #[arg(long)]
        token_file: Option<PathBuf>,
    },
    /// Push a committed checkpoint step (with byte-range resume & anchored base) to a Hub.
    SyncPush {
        #[arg(long)]
        addr: String,
        #[arg(long)]
        fingerprint: String,
        #[arg(long, env = "EPOCHFORK_HUB_TOKEN")]
        token: Option<String>,
        /// Read Hub auth token from a file (preferred over `--token` to keep secrets out of argv).
        #[arg(long)]
        token_file: Option<PathBuf>,
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        branch: String,
        #[arg(long)]
        step: u64,
    },
    /// Pull an MVCC dataset view or committed checkpoint step from a Hub into local storage.
    SyncPull {
        #[arg(long)]
        addr: String,
        #[arg(long)]
        fingerprint: String,
        #[arg(long, env = "EPOCHFORK_HUB_TOKEN")]
        token: Option<String>,
        /// Read Hub auth token from a file (preferred over `--token` to keep secrets out of argv).
        #[arg(long)]
        token_file: Option<PathBuf>,
        #[arg(long)]
        store: Option<PathBuf>,
        #[arg(long)]
        view: Option<String>,
        #[arg(long, default_value_t = 4096)]
        cache_mb: u64,
        #[arg(long)]
        ckpt_root: Option<PathBuf>,
        #[arg(long)]
        run: Option<String>,
        #[arg(long, default_value = "main")]
        branch: String,
        #[arg(long)]
        step: Option<u64>,
    },
    #[command(flatten)]
    V2(v2_commands::V2Command),
}

#[derive(Subcommand)]
enum CkptAction {
    List {
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        branch: String,
    },
    Verify {
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        branch: String,
        #[arg(long)]
        step: u64,
    },
}

fn resolve_hub_token(token: Option<String>, token_file: Option<PathBuf>) -> Result<String> {
    let raw = match (token, token_file) {
        (Some(_), Some(_)) => {
            anyhow::bail!("pass either --token (or EPOCHFORK_HUB_TOKEN) or --token-file, not both")
        }
        (None, None) => {
            anyhow::bail!("missing Hub auth token: pass --token-file <PATH>, --token <TOK>, or EPOCHFORK_HUB_TOKEN")
        }
        (Some(t), None) => t,
        (None, Some(path)) => {
            let content = std::fs::read_to_string(&path).map_err(|e| {
                anyhow::anyhow!("failed to read --token-file '{}': {e}", path.display())
            })?;
            content.trim_end_matches(&['\r', '\n'][..]).to_string()
        }
    };
    if raw.trim().is_empty() {
        anyhow::bail!("--token / --token-file / EPOCHFORK_HUB_TOKEN must not be empty or whitespace-only");
    }
    Ok(raw)
}

async fn wait_for_shutdown_signal() -> Result<()> {
    #[cfg(unix)]
    {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        tokio::select! {
            res = tokio::signal::ctrl_c() => {
                res?;
            }
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await?;
    }
    Ok(())
}

fn map_bisect_exit_code(code: Option<i32>) -> std::result::Result<BisectVerdict, String> {
    match code {
        Some(0) => Ok(BisectVerdict::Good),
        Some(125) => Ok(BisectVerdict::Skip),
        Some(1..=124) => Ok(BisectVerdict::Bad),
        Some(c) => Err(format!(
            "bisect eval command exited with abort code {c} (expected 0=good, 1..=124=bad, 125=skip)"
        )),
        None => Err("bisect eval command terminated by signal".to_string()),
    }
}

fn run_bisect_eval(cmd_str: &str) -> std::result::Result<BisectVerdict, String> {
    #[cfg(windows)]
    let status = {
        let wrapped = format!(
            "$ErrorActionPreference = 'Stop'; $global:LASTEXITCODE = $null; try {{ & {{ {cmd_str} }}; if ($null -ne $LASTEXITCODE) {{ exit $LASTEXITCODE }}; if (-not $?) {{ [Console]::Error.WriteLine('PowerShell bisect eval returned $false'); exit 127 }} }} catch {{ [Console]::Error.WriteLine($_.ToString()); exit 127 }}"
        );
        Command::new("powershell")
            .args(["-NoProfile", "-Command", &wrapped])
            .status()
            .map_err(|e| format!("failed to spawn PowerShell eval command: {e}"))?
    };
    #[cfg(not(windows))]
    let status = Command::new("sh")
        .args(["-c", cmd_str])
        .status()
        .map_err(|e| format!("failed to spawn sh eval command: {e}"))?;
    map_bisect_exit_code(status.code())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    run_cli(cli)
}

fn run_cli(cli: Cli) -> Result<()> {
    match cli.cmd {
        Commands::Hwinfo => {
            let feat = cpu_features();
            println!("CPU SIMD Tier : {}", feat.tier_name());
            println!("  SSE4.2      : {}", feat.sse42());
            println!("  AVX2+BMI2   : {}", feat.avx2());
            println!("  AVX-512     : {}", feat.avx512());
            match CudaContextHandle::device_count() {
                Ok(n) if n > 0 => {
                    for ord in 0..n {
                        match CudaContextHandle::device_info(ord) {
                            Ok((name, total_mem_bytes)) => {
                                println!(
                                    "CUDA Device {} : {} ({} MiB, Driver API OK, context-free)",
                                    ord,
                                    name,
                                    total_mem_bytes / (1024 * 1024)
                                );
                            }
                            Err(e) => println!("CUDA Device {} : query failed ({e})", ord),
                        }
                    }
                }
                Ok(_) => println!("CUDA          : 0 devices detected"),
                Err(e) => println!("CUDA          : unavailable ({e})"),
            }
        }
        Commands::Verify { store, view } => {
            let ds = DatasetStore::open_existing(&store)?;
            let opened = ds.open_view(&view)?;
            opened.verify_all_shards()?;
            println!(
                "VERIFIED view '{}' (hash={}, active_docs={}/{}, shards={})",
                view,
                hex::encode(opened.view_hash()),
                opened.active_doc_count(),
                opened.manifest.total_raw_docs,
                opened.manifest.shards.len()
            );
        }
        Commands::Quarantine {
            store,
            from,
            name,
            docs,
            min_quality,
        } => {
            let ds = DatasetStore::open_existing(&store)?;
            let child = ds.create_derived_view(&from, &name, &docs, min_quality)?;
            println!(
                "CREATED zero-copy MVCC view '{}' from '{}' (hash={}, active_docs={}/{})",
                child.name,
                from,
                hex::encode(child.view_hash),
                child.active_doc_count,
                child.total_raw_docs
            );
        }
        Commands::Ckpt { action } => match action {
            CkptAction::List {
                ckpt_root,
                run,
                branch,
            } => {
                let steps = list_committed_steps(&ckpt_root, &run, &branch)?;
                println!("Run '{run}' branch '{branch}' ({} checkpoints):", steps.len());
                for s in steps {
                    let m = load_manifest(&ckpt_root, &run, &branch, s)?;
                    let kind = if m.is_base { "BASE " } else { "DELTA" };
                    println!(
                        "  step {:>8} | {} (base={:<8}) | {:.2}x ({}B -> {}B) | stall={:.2}ms",
                        m.step,
                        kind,
                        m.base_step,
                        m.compression_ratio(),
                        m.total_raw_bytes,
                        m.total_compressed_bytes,
                        m.stall_us as f64 / 1000.0
                    );
                }
            }
            CkptAction::Verify {
                ckpt_root,
                run,
                branch,
                step,
            } => {
                let m = verify_checkpoint(&ckpt_root, &run, &branch, step)?;
                println!(
                    "VERIFIED checkpoint {run}@{branch}:{step} ({} tensors, BLAKE3+CRC32C OK, ratio={:.2}x)",
                    m.tensors.len(),
                    m.compression_ratio()
                );
            }
        },
        Commands::VerifyWal {
            ckpt_root,
            run,
            branch,
            allow_torn_tail,
        } => {
            validate_path_component("run", &run)?;
            validate_path_component("branch", &branch)?;
            let wp = wal_path(&ckpt_root, &run, &branch);
            if !wp.exists() {
                anyhow::bail!("WAL file '{}' not found", wp.display());
            }
            let res = read_wal(&wp)?;
            if res.torn_tail_bytes > 0 && !allow_torn_tail {
                anyhow::bail!(
                    "WAL '{}' has {} trailing torn bytes (pass --allow-torn-tail to accept torn crash tail)",
                    wp.display(),
                    res.torn_tail_bytes
                );
            }
            println!(
                "VERIFIED WAL {run}@{branch}: {} valid records, torn_tail={}B, head={}",
                res.records.len(),
                res.torn_tail_bytes,
                hex::encode(res.head_hash)
            );
        }
        Commands::Branch {
            ckpt_root,
            store,
            run,
            from_branch,
            from_step,
            new_branch,
            view,
            drop_docs,
            min_quality,
            lr,
        } => {
            let spec = branch_run(
                &ckpt_root,
                &store,
                &run,
                &from_branch,
                from_step,
                &new_branch,
                &view,
                &drop_docs,
                min_quality,
                lr,
            )?;
            println!(
                "BRANCHED {run}@{new_branch} from {from_branch}:{from_step} -> view '{}' (quarantined={:?})",
                spec.dataset_view_name, spec.quarantined_doc_ids
            );
        }
        Commands::Blame {
            ckpt_root,
            store,
            run,
            branch,
            step,
            view,
            out,
        } => {
            let b = export_blame_bundle(&ckpt_root, &store, &run, &branch, step, &view, &out)?;
            println!(
                "EXPORTED blame bundle '{}' for step {} (pre_ckpt={}, docs={}, logged_loss={:.4}, grad_norm={:.4})",
                out.display(),
                b.target_step,
                b.pre_ckpt_step,
                b.docs.len(),
                b.logged_loss,
                b.logged_grad_norm
            );
        }
        Commands::Bisect {
            ckpt_root,
            run,
            branch,
            good,
            bad,
            eval,
        } => {
            let rep =
                bisect_checkpoint_steps(&ckpt_root, &run, &branch, good, bad, |step, _manifest| {
                    let cmd_str = eval.replace("{step}", &step.to_string());
                    run_bisect_eval(&cmd_str)
                })?;
            println!(
                "BISECT COMPLETE: last_good={}, first_bad={}, tested={:?}, suspect_docs={:?}",
                rep.last_good_step, rep.first_bad_step, rep.tested_steps, rep.suspect_doc_ids
            );
        }
        Commands::Serve {
            bind,
            store,
            ckpt_root,
            token,
            token_file,
        } => {
            let token = resolve_hub_token(token, token_file)?;
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async move {
                let hub = start_hub(
                    &bind,
                    HubConfig {
                        store_root: store,
                        ckpt_root,
                        auth_token: token,
                    },
                )
                .await?;
                println!("EPOCHFORK HUB TLS 1.3 LISTENING: {}", hub.addr);
                println!("CERT_BLAKE3_FINGERPRINT={}", hub.cert_blake3_hex);
                wait_for_shutdown_signal().await?;
                hub.shutdown().await;
                Ok::<(), anyhow::Error>(())
            })?;
        }
        Commands::SyncPush {
            addr,
            fingerprint,
            token,
            token_file,
            ckpt_root,
            run,
            branch,
            step,
        } => {
            let token = resolve_hub_token(token, token_file)?;
            let rt = tokio::runtime::Runtime::new()?;
            let summary = rt.block_on(async move {
                let mut client = HubClient::connect(&addr, &fingerprint, &token).await?;
                let s = client
                    .push_checkpoint_step(&ckpt_root, &run, &branch, step)
                    .await?;
                Ok::<_, anyhow::Error>(s)
            })?;
            println!(
                "SYNC-PUSH OK: files_uploaded={}, skipped={}, sent={}B, resumed={}B",
                summary.files_uploaded,
                summary.skipped_already_committed,
                summary.total_bytes_sent,
                summary.resumed_bytes
            );
        }
        Commands::SyncPull {
            addr,
            fingerprint,
            token,
            token_file,
            store,
            view,
            cache_mb,
            ckpt_root,
            run,
            branch,
            step,
        } => {
            let token = resolve_hub_token(token, token_file)?;
            let want_view = match (store.is_some(), view.is_some()) {
                (true, true) => true,
                (false, false) => false,
                _ => anyhow::bail!("--store and --view must be provided together"),
            };
            let want_ckpt = match (ckpt_root.is_some(), run.is_some(), step.is_some()) {
                (true, true, true) => true,
                (false, false, false) => false,
                _ => anyhow::bail!("--ckpt-root, --run, and --step must all be provided together"),
            };
            if !want_view && !want_ckpt {
                anyhow::bail!(
                    "sync-pull requires either (--store and --view) or (--ckpt-root, --run, and --step)"
                );
            }
            let cache_bytes = cache_mb.checked_mul(1024 * 1024).ok_or_else(|| {
                anyhow::anyhow!("--cache-mb value {cache_mb} overflows byte count")
            })?;

            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async move {
                let mut client = HubClient::connect(&addr, &fingerprint, &token).await?;
                if let (Some(st), Some(vn)) = (store, view) {
                    let mut cache = LocalLruCache::open(&st, cache_bytes)?;
                    let vm = client.sync_view_to_cache(&vn, &mut cache).await?;
                    println!(
                        "SYNC-PULL VIEW OK: '{}' (active_docs={}, shards={}, cache_bytes={})",
                        vn,
                        vm.active_doc_count,
                        vm.shards.len(),
                        cache.total_bytes()
                    );
                }
                if let (Some(cr), Some(rid), Some(st)) = (ckpt_root, run, step) {
                    client.pull_checkpoint_step(&cr, &rid, &branch, st).await?;
                    println!("SYNC-PULL CKPT OK: {rid}@{branch}:{st} -> {}", cr.display());
                }
                Ok::<(), anyhow::Error>(())
            })?;
        }
        Commands::V2(v2) => {
            v2_commands::run_v2_command(v2)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_ckpt::{
        branch_dir, AsyncCheckpointer, CkptConfig, TensorDtype, TensorInput, TensorSource,
    };
    use epochfork_lineage::{LineageWalWriter, StepLineageRecord, GENESIS_HASH};
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "epochfork_cli_test_{tag}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn seed_checkpoints_and_wal(ckpt_root: &std::path::Path, run: &str, branch: &str, steps: &[u64]) {
        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(ckpt_root, run, branch)).unwrap();
        for (idx, &step) in steps.iter().enumerate() {
            let bytes: Vec<u8> = (0..64u32)
                .flat_map(|j| ((j + idx as u32) as f32).to_le_bytes())
                .collect();
            ckptr
                .save_async(
                    step,
                    vec![TensorInput {
                        name: "w".into(),
                        shape: vec![64],
                        dtype: TensorDtype::Fp32,
                        source: TensorSource::Host(bytes),
                    }],
                    None,
                    None,
                    "{}".into(),
                    idx == 0,
                )
                .unwrap();
            ckptr.flush().unwrap();
        }
        drop(ckptr);

        let mut wal = LineageWalWriter::open_or_create(&wal_path(ckpt_root, run, branch)).unwrap();
        for &step in steps {
            wal.append(StepLineageRecord {
                step,
                micro_batch: 0,
                doc_ids: vec![step * 10],
                doc_token_counts: vec![128],
                batch_blake3: [0u8; 32],
                loss: 1.0,
                grad_norm: 0.5,
                lr: 1e-4,
                tok_per_sec: 1000.0,
                ckpt_step: Some(step),
                view_hash: [0u8; 32],
                prev_hash: GENESIS_HASH,
                record_hash: GENESIS_HASH,
            })
            .unwrap();
        }
        wal.sync().unwrap();
    }

    #[test]
    fn cli01_exit_code_mapping_and_shell_eval_semantics() {
        // Pure exit-code mapping (cross-platform git bisect run semantics)
        assert_eq!(map_bisect_exit_code(Some(0)), Ok(BisectVerdict::Good));
        assert_eq!(map_bisect_exit_code(Some(125)), Ok(BisectVerdict::Skip));
        assert_eq!(map_bisect_exit_code(Some(1)), Ok(BisectVerdict::Bad));
        assert_eq!(map_bisect_exit_code(Some(124)), Ok(BisectVerdict::Bad));
        for abort in [None, Some(126), Some(127), Some(128), Some(9009), Some(-1)] {
            assert!(
                map_bisect_exit_code(abort).is_err(),
                "exit code {abort:?} must abort bisect"
            );
        }

        // Live subprocess execution tests (native child exit 125 => Skip; nonexistent cmd => 127 abort)
        #[cfg(windows)]
        {
            assert_eq!(run_bisect_eval("cmd /c exit 0"), Ok(BisectVerdict::Good));
            assert_eq!(run_bisect_eval("cmd /c exit 1"), Ok(BisectVerdict::Bad));
            assert_eq!(run_bisect_eval("cmd /c exit 125"), Ok(BisectVerdict::Skip));
            assert_eq!(run_bisect_eval("exit 125"), Ok(BisectVerdict::Skip));
            let err = run_bisect_eval("nonexistent_epochfork_eval_cmd_99999").unwrap_err();
            assert!(
                err.contains("127"),
                "nonexistent command must abort with exit code 127, got: {err}"
            );
        }
        #[cfg(not(windows))]
        {
            assert_eq!(run_bisect_eval("exit 0"), Ok(BisectVerdict::Good));
            assert_eq!(run_bisect_eval("exit 1"), Ok(BisectVerdict::Bad));
            assert_eq!(run_bisect_eval("exit 125"), Ok(BisectVerdict::Skip));
            assert!(run_bisect_eval("nonexistent_epochfork_eval_cmd_99999").is_err());
        }

        // End-to-end Commands::Bisect abort on nonexistent command
        let dir = TestDir::new("cli01_abort");
        seed_checkpoints_and_wal(dir.path(), "runB", "main", &[0, 2, 4]);
        let cli = Cli::try_parse_from([
            "epochfork",
            "bisect",
            "--ckpt-root",
            dir.path().to_str().unwrap(),
            "--run",
            "runB",
            "--branch",
            "main",
            "--good",
            "0",
            "--bad",
            "4",
            "--eval",
            "nonexistent_epochfork_eval_cmd_99999",
        ])
        .unwrap();
        assert!(
            run_cli(cli).is_err(),
            "Commands::Bisect must abort when eval command does not exist"
        );
    }

    #[test]
    fn cli02_verify_wal_missing_and_torn_tail_flags() {
        let dir = TestDir::new("cli02_wal");

        // 1. Missing WAL fails closed
        let cli_missing = Cli::try_parse_from([
            "epochfork",
            "verify-wal",
            "--ckpt-root",
            dir.path().to_str().unwrap(),
            "--run",
            "no_such_run",
            "--branch",
            "main",
        ])
        .unwrap();
        let err = run_cli(cli_missing).unwrap_err();
        assert!(err.to_string().contains("not found"), "got: {err}");

        // 2. Clean WAL passes
        let wp = wal_path(dir.path(), "runW", "main");
        let mut wal = LineageWalWriter::open_or_create(&wp).unwrap();
        wal.append(StepLineageRecord {
            step: 1,
            micro_batch: 0,
            doc_ids: vec![1, 2],
            doc_token_counts: vec![16, 16],
            batch_blake3: [0u8; 32],
            loss: 1.5,
            grad_norm: 0.4,
            lr: 1e-4,
            tok_per_sec: 100.0,
            ckpt_step: None,
            view_hash: [0u8; 32],
            prev_hash: GENESIS_HASH,
            record_hash: GENESIS_HASH,
        })
        .unwrap();
        wal.sync().unwrap();
        drop(wal);

        let cli_ok = Cli::try_parse_from([
            "epochfork",
            "verify-wal",
            "--ckpt-root",
            dir.path().to_str().unwrap(),
            "--run",
            "runW",
            "--branch",
            "main",
        ])
        .unwrap();
        run_cli(cli_ok).unwrap();

        // 3. Append torn crash tail -> fails WITHOUT --allow-torn-tail, passes WITH --allow-torn-tail
        {
            let mut f = OpenOptions::new().append(true).open(&wp).unwrap();
            f.write_all(&[0xDE, 0xAD, 0xBE]).unwrap();
            f.sync_all().unwrap();
        }
        let cli_torn_fail = Cli::try_parse_from([
            "epochfork",
            "verify-wal",
            "--ckpt-root",
            dir.path().to_str().unwrap(),
            "--run",
            "runW",
            "--branch",
            "main",
        ])
        .unwrap();
        let err_torn = run_cli(cli_torn_fail).unwrap_err();
        assert!(err_torn.to_string().contains("torn"), "got: {err_torn}");

        let cli_torn_allow = Cli::try_parse_from([
            "epochfork",
            "verify-wal",
            "--ckpt-root",
            dir.path().to_str().unwrap(),
            "--run",
            "runW",
            "--branch",
            "main",
            "--allow-torn-tail",
        ])
        .unwrap();
        run_cli(cli_torn_allow).unwrap();
    }

    #[test]
    fn cli03_sync_pull_cache_mb_overflow_rejected() {
        let dir = TestDir::new("cli03");
        let cli = Cli::try_parse_from([
            "epochfork",
            "sync-pull",
            "--addr",
            "127.0.0.1:1",
            "--fingerprint",
            &"0".repeat(64),
            "--token",
            "valid-tok",
            "--store",
            dir.path().to_str().unwrap(),
            "--view",
            "v1",
            "--cache-mb",
            &u64::MAX.to_string(),
        ])
        .unwrap();
        let err = run_cli(cli).unwrap_err();
        assert!(err.to_string().contains("overflows byte count"), "got: {err}");
    }

    #[test]
    fn cli04_sync_pull_flag_combinations_validated_before_connect() {
        let dir = TestDir::new("cli04");
        let dir_s = dir.path().to_str().unwrap();
        let fp = "0".repeat(64);
        let invalid_cases: Vec<Vec<&str>> = vec![
            // Neither view nor ckpt
            vec!["epochfork", "sync-pull", "--addr", "127.0.0.1:1", "--fingerprint", &fp, "--token", "tok"],
            // --store without --view
            vec!["epochfork", "sync-pull", "--addr", "127.0.0.1:1", "--fingerprint", &fp, "--token", "tok", "--store", dir_s],
            // --view without --store
            vec!["epochfork", "sync-pull", "--addr", "127.0.0.1:1", "--fingerprint", &fp, "--token", "tok", "--view", "v1"],
            // --ckpt-root alone
            vec!["epochfork", "sync-pull", "--addr", "127.0.0.1:1", "--fingerprint", &fp, "--token", "tok", "--ckpt-root", dir_s],
            // --ckpt-root + --run without --step
            vec!["epochfork", "sync-pull", "--addr", "127.0.0.1:1", "--fingerprint", &fp, "--token", "tok", "--ckpt-root", dir_s, "--run", "r1"],
            // --step alone
            vec!["epochfork", "sync-pull", "--addr", "127.0.0.1:1", "--fingerprint", &fp, "--token", "tok", "--step", "10"],
        ];

        for args in invalid_cases {
            let cli = Cli::try_parse_from(&args).unwrap();
            let err = run_cli(cli).unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains("together") || msg.contains("requires either"),
                "expected pre-connect validation error for {args:?}, got: {msg}"
            );
        }
    }

    #[test]
    fn cli05_empty_or_whitespace_token_rejected_in_serve_push_pull() {
        let dir = TestDir::new("cli05");
        let dir_s = dir.path().to_str().unwrap();
        let fp = "0".repeat(64);

        for bad_tok in ["", "   ", "\t\n"] {
            let serve = Cli::try_parse_from([
                "epochfork", "serve", "--bind", "127.0.0.1:0", "--store", dir_s, "--ckpt-root", dir_s, "--token", bad_tok,
            ])
            .unwrap();
            assert!(run_cli(serve).unwrap_err().to_string().contains("token"));

            let push = Cli::try_parse_from([
                "epochfork", "sync-push", "--addr", "127.0.0.1:1", "--fingerprint", &fp, "--token", bad_tok, "--ckpt-root", dir_s, "--run", "r1", "--step", "0",
            ])
            .unwrap();
            assert!(run_cli(push).unwrap_err().to_string().contains("token"));

            let pull = Cli::try_parse_from([
                "epochfork", "sync-pull", "--addr", "127.0.0.1:1", "--fingerprint", &fp, "--token", bad_tok, "--store", dir_s, "--view", "v1",
            ])
            .unwrap();
            assert!(run_cli(pull).unwrap_err().to_string().contains("token"));
        }
    }

    #[test]
    fn cli06_verify_uses_open_existing_without_creating_dirs() {
        let dir = TestDir::new("cli06");
        let missing_store = dir.path().join("does_not_exist_store");
        assert!(!missing_store.exists());

        let cli = Cli::try_parse_from([
            "epochfork",
            "verify",
            "--store",
            missing_store.to_str().unwrap(),
            "--view",
            "v1",
        ])
        .unwrap();
        assert!(run_cli(cli).is_err());
        assert!(
            !missing_store.exists(),
            "verify must never create nonexistent store directories"
        );
    }

    #[test]
    fn cli07_bisect_uses_manifest_only_without_restoring_tensors() {
        let dir = TestDir::new("cli07");
        seed_checkpoints_and_wal(dir.path(), "runLight", "main", &[0, 2, 4, 6]);

        // Delete the tensor data files while leaving manifests intact:
        // `bisect_checkpoints` would fail trying to restore tensors into parent RAM,
        // whereas `bisect_checkpoint_steps` only reads manifests!
        let steps_dir = branch_dir(dir.path(), "runLight", "main").join("steps");
        for step in [0u64, 2, 4, 6] {
            let dp = steps_dir.join(format!("step_{step:08}.epckpt"));
            fs::remove_file(&dp).unwrap();
        }

        // Step 2 => skip (125), Step 4 => bad (1)
        #[cfg(windows)]
        let eval_cmd = "if ({step} -eq 2) { cmd /c exit 125 } elseif ({step} -ge 4) { cmd /c exit 1 } else { cmd /c exit 0 }";
        #[cfg(not(windows))]
        let eval_cmd = "if [ {step} -eq 2 ]; then exit 125; elif [ {step} -ge 4 ]; then exit 1; else exit 0; fi";

        let cli = Cli::try_parse_from([
            "epochfork",
            "bisect",
            "--ckpt-root",
            dir.path().to_str().unwrap(),
            "--run",
            "runLight",
            "--branch",
            "main",
            "--good",
            "0",
            "--bad",
            "6",
            "--eval",
            eval_cmd,
        ])
        .unwrap();
        run_cli(cli).unwrap();
    }

    #[test]
    fn cli08_token_file_and_quarantine_open_existing() {
        let dir = TestDir::new("cli08");

        // 1. Quarantine must fail closed without creating missing store directory
        let missing_store = dir.path().join("missing_q_store");
        let q_cli = Cli::try_parse_from([
            "epochfork",
            "quarantine",
            "--store",
            missing_store.to_str().unwrap(),
            "--from",
            "v1",
            "--name",
            "v2",
            "--docs",
            "0",
        ])
        .unwrap();
        assert!(run_cli(q_cli).is_err());
        assert!(!missing_store.exists());

        // 2. --token-file trims trailing CRLF/LF and rejects empty/both/neither
        let tok_path = dir.path().join("hub.token");
        fs::write(&tok_path, "super-secret-file-token\r\n").unwrap();
        assert_eq!(
            resolve_hub_token(None, Some(tok_path.clone())).unwrap(),
            "super-secret-file-token"
        );
        assert!(resolve_hub_token(Some("inline".into()), Some(tok_path)).is_err());
        assert!(resolve_hub_token(None, None).is_err());

        let empty_tok_path = dir.path().join("empty.token");
        fs::write(&empty_tok_path, "   \r\n").unwrap();
        assert!(resolve_hub_token(None, Some(empty_tok_path)).is_err());
    }
}
