use anyhow::Result;
use clap::{Parser, Subcommand};
use epochfork_core::cpu_features;
use epochfork_cuda::CudaContextHandle;
use epochfork_store::DatasetStore;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "epochfork", version, about = "EpochFork — x86-64 + CUDA AI training data, checkpoint & time-travel engine")]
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
    }
    Ok(())
}
