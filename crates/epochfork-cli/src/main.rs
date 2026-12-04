use anyhow::Result;
use clap::{Parser, Subcommand};
use epochfork_ckpt::{list_committed_steps, load_manifest, verify_checkpoint};
use epochfork_core::cpu_features;
use epochfork_cuda::CudaContextHandle;
use epochfork_lineage::{
    bisect_checkpoints, branch_run, export_blame_bundle, read_wal, wal_path, BisectVerdict,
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
        token: String,
    },
    /// Push a committed checkpoint step (with byte-range resume & anchored base) to a Hub.
    SyncPush {
        #[arg(long)]
        addr: String,
        #[arg(long)]
        fingerprint: String,
        #[arg(long, env = "EPOCHFORK_HUB_TOKEN")]
        token: String,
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
        token: String,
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Hwinfo => {
            let feat = cpu_features();
            println!("CPU SIMD Tier : {}", feat.tier_name());
            println!("  SSE4.2      : {}", feat.sse42());
            println!("  AVX2+BMI2   : {}", feat.avx2());
            println!("  AVX-512     : {}", feat.avx512());
            match CudaContextHandle::device_count() {
                Ok(n) if n > 0 => {
                    let ctx = CudaContextHandle::retain_primary(0)?;
                    println!(
                        "CUDA Device 0 : {} ({} MiB, Driver API Primary Context OK)",
                        ctx.info().name,
                        ctx.info().total_mem_bytes / (1024 * 1024)
                    );
                }
                Ok(_) => println!("CUDA          : 0 devices detected"),
                Err(e) => println!("CUDA          : unavailable ({e})"),
            }
        }
        Commands::Verify { store, view } => {
            let ds = DatasetStore::open_or_create(&store)?;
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
            let ds = DatasetStore::open_or_create(&store)?;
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
        } => {
            let res = read_wal(&wal_path(&ckpt_root, &run, &branch))?;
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
            let rep = bisect_checkpoints(&ckpt_root, &run, &branch, good, bad, |step, _ckpt| {
                let cmd_str = eval.replace("{step}", &step.to_string());
                #[cfg(windows)]
                let status = Command::new("powershell")
                    .args(["-NoProfile", "-Command", &cmd_str])
                    .status()?;
                #[cfg(not(windows))]
                let status = Command::new("sh").args(["-c", &cmd_str]).status()?;
                Ok(match status.code() {
                    Some(0) => BisectVerdict::Good,
                    Some(125) => BisectVerdict::Skip,
                    _ => BisectVerdict::Bad,
                })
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
        } => {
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
                tokio::signal::ctrl_c().await?;
                hub.shutdown().await;
                Ok::<(), anyhow::Error>(())
            })?;
        }
        Commands::SyncPush {
            addr,
            fingerprint,
            token,
            ckpt_root,
            run,
            branch,
            step,
        } => {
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
            store,
            view,
            cache_mb,
            ckpt_root,
            run,
            branch,
            step,
        } => {
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async move {
                let mut client = HubClient::connect(&addr, &fingerprint, &token).await?;
                if let (Some(st), Some(vn)) = (store, view) {
                    let mut cache = LocalLruCache::open(&st, cache_mb * 1024 * 1024)?;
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
    }
    Ok(())
}
