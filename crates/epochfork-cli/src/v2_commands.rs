//! Waves 1–9 operator subcommands for `epochfork-cli`:
//! `ingest`, `view`, `unlearn`, `log`, `sdc-check`, `tui`, `bench`, `doctor`, and `diag-dump`.
//!
//! All commands support pure-Rust RFC 8259 JSON output via `epochfork_core::debug::json_escape`
//! (zero `serde_json` dependency) and integrate `epochfork_core::debug` diagnostics & failpoints.

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use epochfork_ckpt::branch_dir;
use epochfork_core::debug::{
    check_failpoint, check_invariant, debug_config, dump_diagnostics_json, json_escape,
    list_failpoints, record_event, snapshot_events, BackendOverride,
};
use epochfork_core::{
    cpu_features, crc32c, delta_encode_bf16, validate_path_component, validate_view_name,
    FastFeistelPermutation,
};
use epochfork_cuda::CudaContextHandle;
use epochfork_forensics::{
    read_bundle_v2, MockReplayOracle, ReplayOutcome, SdcDiscriminator, TriageVerdict,
};
use epochfork_ingest::{
    ColumnarBatchReader, DedupConfig, InMemoryShardSink, IngestPipelineConfig, JsonlTokenReader,
    MegatronBinIdxReader, PipelineReport, RecordStream, StreamingIngestPipeline,
    WebDatasetTarReader,
};
use epochfork_lineage::segmented_wal::SegmentedWalReader;
use epochfork_lineage::unlearn::{
    execute_surgical_unlearn, plan_surgical_unlearn, segmented_wal_dir, UnlearnPlan,
};
use epochfork_lineage::{read_wal, wal_path, StepLineageRecord};
use epochfork_store::{DatasetStore, DocMeta, IngestOptions};
use epochfork_telemetry::{render_ansi_dashboard, DashboardSnapshot};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Waves 1–9 operator subcommands wired into `epochfork` CLI.
#[derive(Subcommand, Debug, Clone)]
pub enum V2Command {
    /// Stream-ingest JSONL, WebDataset TAR, Megatron .bin/.idx, or EPCOL into `.epfk` v1/v2 shards.
    Ingest {
        #[arg(long)]
        input: PathBuf,
        /// Input format: `jsonl`, `tar`, `megatron`, or `epcol`.
        #[arg(long, default_value = "jsonl")]
        format: String,
        #[arg(long)]
        store: PathBuf,
        #[arg(long, default_value = "train@v1")]
        view: String,
        /// Emit `.epfk` v2 multimodal/columnar shards instead of v1 MVCC dataset store shards.
        #[arg(long, default_value_t = false)]
        v2: bool,
        #[arg(long, default_value_t = 100_000)]
        shard_max_docs: usize,
        #[arg(long, default_value_t = false)]
        dedup_minhash: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Inspect an MVCC dataset view (active docs, shard Merkle roots, token counts, view hash).
    View {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        view: String,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Plan or execute cryptographic surgical unlearning (`plan_surgical_unlearn` / `execute_surgical_unlearn`).
    Unlearn {
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        from_branch: String,
        #[arg(long)]
        new_branch: String,
        #[arg(long)]
        view: String,
        #[arg(long, value_delimiter = ',')]
        docs: Vec<u64>,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Display recent step lineage records from either v2 segmented WAL (`wal_v2/`) or v1 `run.epwal`.
    Log {
        #[arg(long)]
        ckpt_root: PathBuf,
        #[arg(long)]
        run: String,
        #[arg(long, default_value = "main")]
        branch: String,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Run automated Silent Data Corruption (SDC) vs. Toxic-Data triage (dry-run or `.epbundle` v2).
    SdcCheck {
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        step: u64,
        #[arg(long, default_value_t = 0)]
        pre_ckpt_step: u64,
        #[arg(long, default_value = "gpu-suspect-0")]
        suspect_node: String,
        #[arg(long, default_value_t = 0)]
        suspect_rank: usize,
        #[arg(long, default_value_t = 0)]
        expected_checksum: u64,
        #[arg(long, default_value_t = 0)]
        actual_checksum: u64,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Render a one-shot UTF-8/ANSI live telemetry dashboard snapshot.
    Tui {
        #[arg(long, default_value = "default")]
        run: String,
        #[arg(long, default_value = "main")]
        branch: String,
        #[arg(long, default_value_t = 0)]
        step: u64,
        #[arg(long, default_value_t = 0.0)]
        loss: f64,
        #[arg(long, default_value_t = 0.0)]
        grad_norm: f64,
        #[arg(long, default_value_t = 88)]
        width: usize,
    },
    /// Micro-benchmark local CRC32C, BF16 ordered-float delta encode, and FastFeistelPermutation.
    Bench {
        #[arg(long, default_value_t = 262_144)]
        elems: usize,
        #[arg(long, default_value_t = 16)]
        iters: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Run read-only system/CPU/CUDA/env/DebugConfig/failpoint/path diagnostics (zero dir creation, zero CUDA ctx init).
    Doctor {
        #[arg(long)]
        store: Option<PathBuf>,
        #[arg(long)]
        ckpt_root: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Dump the active `epochfork_core::debug` configuration, armed failpoints, and diagnostic ring.
    DiagDump {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

/// Executes a `V2Command` and writes formatted output to stdout.
pub fn run_v2_command(cmd: V2Command) -> Result<()> {
    let rendered = execute_v2_command(cmd)?;
    println!("{rendered}");
    Ok(())
}

/// Internal dispatcher returning the formatted string so both CLI stdout and unit tests share
/// identical execution paths without process spawning.
fn execute_v2_command(cmd: V2Command) -> Result<String> {
    check_failpoint("cli.v2.dispatch").map_err(|e| anyhow::anyhow!(e))?;

    match cmd {
        V2Command::Ingest {
            input,
            format,
            store,
            view,
            v2,
            shard_max_docs,
            dedup_minhash,
            json,
        } => cmd_ingest(
            &input,
            &format,
            &store,
            &view,
            v2,
            shard_max_docs,
            dedup_minhash,
            json,
        ),
        V2Command::View { store, view, json } => cmd_view(&store, &view, json),
        V2Command::Unlearn {
            ckpt_root,
            store,
            run,
            from_branch,
            new_branch,
            view,
            docs,
            dry_run,
            json,
        } => cmd_unlearn(
            &ckpt_root,
            &store,
            &run,
            &from_branch,
            &new_branch,
            &view,
            &docs,
            dry_run,
            json,
        ),
        V2Command::Log {
            ckpt_root,
            run,
            branch,
            limit,
            json,
        } => cmd_log(&ckpt_root, &run, &branch, limit, json),
        V2Command::SdcCheck {
            bundle,
            step,
            pre_ckpt_step,
            suspect_node,
            suspect_rank,
            expected_checksum,
            actual_checksum,
            json,
        } => cmd_sdc_check(
            bundle.as_deref(),
            step,
            pre_ckpt_step,
            &suspect_node,
            suspect_rank,
            expected_checksum,
            actual_checksum,
            json,
        ),
        V2Command::Tui {
            run,
            branch,
            step,
            loss,
            grad_norm,
            width,
        } => cmd_tui(&run, &branch, step, loss, grad_norm, width),
        V2Command::Bench { elems, iters, json } => cmd_bench(elems, iters, json),
        V2Command::Doctor {
            store,
            ckpt_root,
            json,
        } => cmd_doctor(store.as_deref(), ckpt_root.as_deref(), json),
        V2Command::DiagDump { json } => cmd_diag_dump(json),
    }
}

// ============================================================================
// Pure-Rust JSON Formatting Helpers (Zero serde_json)
// ============================================================================

fn json_str(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}

fn json_opt_str(opt: Option<&str>) -> String {
    match opt {
        Some(s) => json_str(s),
        None => "null".to_string(),
    }
}

fn json_opt_u64(opt: Option<u64>) -> String {
    match opt {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".to_string()
    }
}

fn json_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".to_string()
    }
}

fn json_u64_array(vals: &[u64]) -> String {
    let mut out = String::with_capacity(vals.len() * 6 + 2);
    out.push('[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
    out
}

fn json_str_array(vals: &[String]) -> String {
    let mut out = String::with_capacity(vals.len() * 16 + 2);
    out.push('[');
    for (i, s) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(s));
        out.push('"');
    }
    out.push(']');
    out
}

// ============================================================================
// 1. Ingest
// ============================================================================

fn resolve_megatron_paths(input: &Path) -> (PathBuf, PathBuf) {
    match input.extension().and_then(|e| e.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("idx") => {
            (input.to_path_buf(), input.with_extension("bin"))
        }
        Some(ext) if ext.eq_ignore_ascii_case("bin") => {
            (input.with_extension("idx"), input.to_path_buf())
        }
        _ => (
            PathBuf::from(format!("{}.idx", input.display())),
            PathBuf::from(format!("{}.bin", input.display())),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ingest_stream<S: RecordStream>(
    stream: &mut S,
    store: &Path,
    view: &str,
    v2: bool,
    shard_max_docs: usize,
    dedup_minhash: bool,
) -> Result<(PipelineReport, Option<String>)> {
    let cfg = IngestPipelineConfig {
        output_v2: v2,
        shard_max_docs,
        dedup: DedupConfig {
            enable_minhash: dedup_minhash,
            ..DedupConfig::default()
        },
        ..IngestPipelineConfig::default()
    };
    cfg.validate()
        .context("invalid ingest pipeline configuration")?;

    let mut pipeline = StreamingIngestPipeline::new(cfg)?;
    if v2 {
        let report = pipeline.run(stream, store)?;
        Ok((report, None))
    } else {
        let mut sink = InMemoryShardSink::new();
        let mut report = pipeline.run_with_sink(stream, &mut sink)?;
        let v1_docs: Vec<(Vec<u32>, DocMeta)> = sink
            .emitted_shards
            .into_iter()
            .flatten()
            .map(|d| {
                (
                    d.tokens,
                    DocMeta {
                        domain_id: d.domain_id,
                        quality_score: d.quality_score,
                        source_hash: d.doc_id,
                    },
                )
            })
            .collect();

        let ds = DatasetStore::open_or_create(store)?;
        let opts = IngestOptions {
            shard_max_docs,
            dedup_minhash: false,
            ..IngestOptions::default()
        };
        let store_rep = ds.ingest_tokens(view, &v1_docs, &opts)?;
        report.shards_written = store_rep
            .shard_ids
            .iter()
            .map(|id| store.join("shards").join(format!("{id}.epfk")))
            .collect();
        Ok((report, Some(store_rep.view_hash_hex)))
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_ingest(
    input: &Path,
    format: &str,
    store: &Path,
    view: &str,
    v2: bool,
    shard_max_docs: usize,
    dedup_minhash: bool,
    json: bool,
) -> Result<String> {
    validate_view_name(view)?;
    if shard_max_docs == 0 {
        bail!("--shard-max-docs must be >= 1");
    }

    let fmt_norm = format.trim().to_ascii_lowercase();
    let (report, view_hash_hex) = match fmt_norm.as_str() {
        "jsonl" => {
            let mut reader = JsonlTokenReader::open(input).with_context(|| {
                format!("failed to open JSONL input '{}'", input.display())
            })?;
            run_ingest_stream(&mut reader, store, view, v2, shard_max_docs, dedup_minhash)?
        }
        "tar" | "webdataset" | "wds" => {
            let mut reader = WebDatasetTarReader::open(input).with_context(|| {
                format!("failed to open WebDataset TAR input '{}'", input.display())
            })?;
            run_ingest_stream(&mut reader, store, view, v2, shard_max_docs, dedup_minhash)?
        }
        "megatron" => {
            let (idx_path, bin_path) = resolve_megatron_paths(input);
            let mut reader = MegatronBinIdxReader::open(&idx_path, &bin_path).with_context(
                || {
                    format!(
                        "failed to open Megatron .idx/.bin ('{}', '{}')",
                        idx_path.display(),
                        bin_path.display()
                    )
                },
            )?;
            run_ingest_stream(&mut reader, store, view, v2, shard_max_docs, dedup_minhash)?
        }
        "epcol" => {
            let mut reader = ColumnarBatchReader::open_epcol(input).with_context(|| {
                format!("failed to open EPCOL input '{}'", input.display())
            })?;
            run_ingest_stream(&mut reader, store, view, v2, shard_max_docs, dedup_minhash)?
        }
        other => {
            bail!(
                "unsupported ingest format '{other}' (expected one of: jsonl, tar, megatron, epcol)"
            );
        }
    };

    record_event(
        "cli",
        "ingest",
        format!(
            "format={fmt_norm} v2={v2} view={view} kept={}/{} shards={}",
            report.kept_docs,
            report.total_seen,
            report.shards_written.len()
        ),
        true,
    );

    if json {
        let shard_strs: Vec<String> = report
            .shards_written
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        Ok(format!(
            "{{\"command\":\"ingest\",\"format\":{},\"v2\":{},\"store\":{},\"view\":{},\"view_hash\":{},\"total_seen\":{},\"kept_docs\":{},\"empty_dropped\":{},\"exact_dups_dropped\":{},\"near_dups_dropped\":{},\"contaminated_dropped\":{},\"shards_written\":{}}}",
            json_str(&fmt_norm),
            v2,
            json_str(&store.display().to_string()),
            json_str(view),
            json_opt_str(view_hash_hex.as_deref()),
            report.total_seen,
            report.kept_docs,
            report.empty_dropped,
            report.exact_dups_dropped,
            report.near_dups_dropped,
            report.contaminated_dropped,
            json_str_array(&shard_strs),
        ))
    } else {
        let mut out = String::new();
        let mode = if v2 { "epfk-v2" } else { "epfk-v1 (MVCC)" };
        let _ = writeln!(out, "INGEST COMPLETE ({mode}, format={fmt_norm})");
        let _ = writeln!(out, "  Store        : {}", store.display());
        let _ = writeln!(out, "  View         : {view}");
        if let Some(ref vh) = view_hash_hex {
            let _ = writeln!(out, "  View Hash    : {vh}");
        }
        let _ = writeln!(
            out,
            "  Docs         : kept={} / seen={} (empty={}, exact_dup={}, near_dup={}, contaminated={})",
            report.kept_docs,
            report.total_seen,
            report.empty_dropped,
            report.exact_dups_dropped,
            report.near_dups_dropped,
            report.contaminated_dropped
        );
        let _ = write!(out, "  Shards       : {}", report.shards_written.len());
        Ok(out)
    }
}

// ============================================================================
// 2. View
// ============================================================================

fn cmd_view(store: &Path, view: &str, json: bool) -> Result<String> {
    validate_view_name(view)?;
    let ds = DatasetStore::open_existing(store)?;
    let manifest = ds.load_view_manifest(view)?;
    let excluded_count = manifest.excluded_bitmap()?.len();
    let total_tokens: u64 = manifest.shards.iter().map(|s| s.token_count).sum();
    let view_hash_hex = hex::encode(manifest.view_hash);
    let parent_hash_hex = manifest.parent_hash.map(hex::encode);

    record_event(
        "cli",
        "view",
        format!(
            "view={view} active={}/{} shards={}",
            manifest.active_doc_count,
            manifest.total_raw_docs,
            manifest.shards.len()
        ),
        true,
    );

    if json {
        let mut shards_json = String::from("[");
        for (i, s) in manifest.shards.iter().enumerate() {
            if i > 0 {
                shards_json.push(',');
            }
            let _ = write!(
                shards_json,
                "{{\"shard_id\":{},\"merkle_root\":{},\"doc_count\":{},\"token_count\":{}}}",
                json_str(&s.shard_id),
                json_str(&hex::encode(s.merkle_root)),
                s.doc_count,
                s.token_count
            );
        }
        shards_json.push(']');

        Ok(format!(
            "{{\"command\":\"view\",\"store\":{},\"view\":{},\"view_hash\":{},\"parent_hash\":{},\"active_doc_count\":{},\"total_raw_docs\":{},\"excluded_doc_count\":{},\"total_tokens\":{},\"min_quality\":{},\"shard_count\":{},\"shards\":{}}}",
            json_str(&store.display().to_string()),
            json_str(&manifest.name),
            json_str(&view_hash_hex),
            json_opt_str(parent_hash_hex.as_deref()),
            manifest.active_doc_count,
            manifest.total_raw_docs,
            excluded_count,
            total_tokens,
            json_f32(manifest.min_quality),
            manifest.shards.len(),
            shards_json,
        ))
    } else {
        let mut out = String::new();
        let _ = writeln!(out, "MVCC VIEW '{}'", manifest.name);
        let _ = writeln!(out, "  Store        : {}", store.display());
        let _ = writeln!(out, "  View Hash    : {view_hash_hex}");
        if let Some(ref ph) = parent_hash_hex {
            let _ = writeln!(out, "  Parent Hash  : {ph}");
        }
        let _ = writeln!(
            out,
            "  Active Docs  : {} / {} (excluded={})",
            manifest.active_doc_count, manifest.total_raw_docs, excluded_count
        );
        let _ = writeln!(out, "  Total Tokens : {total_tokens}");
        let _ = writeln!(out, "  Min Quality  : {}", manifest.min_quality);
        let _ = writeln!(out, "  Shards ({})  :", manifest.shards.len());
        for s in &manifest.shards {
            let _ = writeln!(
                out,
                "    - {}  docs={}  tokens={}  merkle={}",
                s.shard_id,
                s.doc_count,
                s.token_count,
                hex::encode(s.merkle_root)
            );
        }
        Ok(out.trim_end().to_string())
    }
}

// ============================================================================
// 3. Unlearn
// ============================================================================

fn format_unlearn_plan_json(plan: &UnlearnPlan) -> String {
    format!(
        "{{\"run_id\":{},\"branch\":{},\"tainted_doc_ids\":{},\"affected_docs_found\":{},\"earliest_tainted_step\":{},\"clean_rollback_step\":{},\"wal_head_blake3\":{}}}",
        json_str(&plan.run_id),
        json_str(&plan.branch),
        json_u64_array(&plan.tainted_doc_ids),
        json_u64_array(&plan.affected_docs_found),
        json_opt_u64(plan.earliest_tainted_step),
        json_opt_u64(plan.clean_rollback_step),
        json_str(&plan.wal_head_blake3_hex),
    )
}

#[allow(clippy::too_many_arguments)]
fn cmd_unlearn(
    ckpt_root: &Path,
    store: &Path,
    run: &str,
    from_branch: &str,
    new_branch: &str,
    view: &str,
    docs: &[u64],
    dry_run: bool,
    json: bool,
) -> Result<String> {
    validate_path_component("run_id", run)?;
    validate_path_component("from_branch", from_branch)?;
    validate_path_component("new_branch", new_branch)?;
    validate_view_name(view)?;

    if dry_run {
        let plan = plan_surgical_unlearn(ckpt_root, run, from_branch, docs)?;
        record_event(
            "cli",
            "unlearn.dry_run",
            format!(
                "run={run} from={from_branch} earliest={:?} rollback={:?}",
                plan.earliest_tainted_step, plan.clean_rollback_step
            ),
            true,
        );

        if json {
            Ok(format!(
                "{{\"command\":\"unlearn\",\"dry_run\":true,\"new_branch\":{},\"parent_view\":{},\"plan\":{},\"branch_spec\":null}}",
                json_str(new_branch),
                json_str(view),
                format_unlearn_plan_json(&plan),
            ))
        } else {
            let mut out = String::new();
            let _ = writeln!(out, "UNLEARN DRY-RUN (no branch or MVCC view created)");
            let _ = writeln!(out, "  Run / Branch          : {run} / {from_branch} -> {new_branch}");
            let _ = writeln!(out, "  Requested Docs        : {:?}", plan.tainted_doc_ids);
            let _ = writeln!(out, "  Affected Docs Found   : {:?}", plan.affected_docs_found);
            let _ = writeln!(out, "  Earliest Tainted Step : {:?}", plan.earliest_tainted_step);
            let _ = writeln!(out, "  Clean Rollback Step   : {:?}", plan.clean_rollback_step);
            let _ = write!(out, "  WAL Head BLAKE3       : {}", plan.wal_head_blake3_hex);
            Ok(out)
        }
    } else {
        let (plan, spec) =
            execute_surgical_unlearn(ckpt_root, store, run, from_branch, new_branch, view, docs)?;
        let spec_view_hash = hex::encode(spec.dataset_view_hash);

        record_event(
            "cli",
            "unlearn.execute",
            format!(
                "run={run} {from_branch}->{new_branch} step={} view={}",
                spec.forked_from_step, spec.dataset_view_name
            ),
            true,
        );

        if json {
            Ok(format!(
                "{{\"command\":\"unlearn\",\"dry_run\":false,\"plan\":{},\"branch_spec\":{{\"run_id\":{},\"branch\":{},\"parent_branch\":{},\"forked_from_step\":{},\"dataset_view_name\":{},\"dataset_view_hash\":{},\"quarantined_doc_ids\":{},\"cursor_rewound\":{}}}}}",
                format_unlearn_plan_json(&plan),
                json_str(&spec.run_id),
                json_str(&spec.branch),
                json_str(&spec.parent_branch),
                spec.forked_from_step,
                json_str(&spec.dataset_view_name),
                json_str(&spec_view_hash),
                json_u64_array(&spec.quarantined_doc_ids),
                spec.cursor_rewound,
            ))
        } else {
            let mut out = String::new();
            let _ = writeln!(out, "SURGICAL UNLEARN EXECUTED");
            let _ = writeln!(
                out,
                "  Forked Branch         : '{}' -> '{}' @ step {}",
                spec.parent_branch, spec.branch, spec.forked_from_step
            );
            let _ = writeln!(out, "  Earliest Tainted Step : {:?}", plan.earliest_tainted_step);
            let _ = writeln!(out, "  Clean MVCC View       : {} ({spec_view_hash})", spec.dataset_view_name);
            let _ = writeln!(out, "  Quarantined Docs      : {:?}", spec.quarantined_doc_ids);
            let _ = write!(out, "  WAL Head BLAKE3       : {}", plan.wal_head_blake3_hex);
            Ok(out)
        }
    }
}

// ============================================================================
// 4. Log (v1 `run.epwal` + v2 segmented `EPWALv2`)
// ============================================================================

struct WalLogView {
    format: &'static str,
    total_records: u64,
    segment_count: u32,
    torn_tail_bytes: u64,
    head_hash_hex: String,
    records: Vec<StepLineageRecord>,
}

fn dir_has_v2_wal(dir: &Path) -> Result<bool> {
    if !dir.is_dir() {
        return Ok(false);
    }
    let reader = SegmentedWalReader::open(dir)?;
    Ok(!reader.segment_paths()?.is_empty())
}

fn read_recent_v2_records(
    reader: &SegmentedWalReader,
    first_step: Option<u64>,
    last_step: Option<u64>,
    limit: usize,
) -> Result<Vec<StepLineageRecord>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let (Some(first), Some(last)) = (first_step, last_step) else {
        return Ok(Vec::new());
    };

    let mut collected_rev: Vec<StepLineageRecord> = Vec::new();
    if last >= first && (last - first) <= 10_000 {
        let mut s = last;
        loop {
            let mut step_recs = reader.seek_step(s)?;
            // Push in reverse so reversing at the end restores chronological micro-batch order.
            while let Some(r) = step_recs.pop() {
                collected_rev.push(r);
                if collected_rev.len() >= limit {
                    break;
                }
            }
            if collected_rev.len() >= limit || s <= first {
                break;
            }
            s -= 1;
        }
    } else {
        // Huge sparse step range: walk sparse index entries + last_step in descending order.
        let mut candidate_steps = BTreeSet::new();
        candidate_steps.insert(last);
        for entry in reader.read_index_entries()? {
            candidate_steps.insert(entry.step);
        }
        for &s in candidate_steps.iter().rev() {
            let mut step_recs = reader.seek_step(s)?;
            while let Some(r) = step_recs.pop() {
                collected_rev.push(r);
                if collected_rev.len() >= limit {
                    break;
                }
            }
            if collected_rev.len() >= limit {
                break;
            }
        }
    }

    collected_rev.reverse();
    Ok(collected_rev)
}

fn load_wal_log_view(
    ckpt_root: &Path,
    run: &str,
    branch: &str,
    limit: usize,
) -> Result<WalLogView> {
    let v2_subdir = segmented_wal_dir(ckpt_root, run, branch);
    let bdir = branch_dir(ckpt_root, run, branch);
    let v2_dir = if dir_has_v2_wal(&v2_subdir)? {
        Some(v2_subdir)
    } else if dir_has_v2_wal(&bdir)? {
        Some(bdir)
    } else {
        None
    };

    if let Some(dir) = v2_dir {
        let reader = SegmentedWalReader::open(&dir)?;
        let summary = reader.verify_all_segments()?;
        let records =
            read_recent_v2_records(&reader, summary.first_step, summary.last_step, limit)?;
        return Ok(WalLogView {
            format: "epwal_v2",
            total_records: summary.record_count,
            segment_count: summary.segment_count,
            torn_tail_bytes: summary.torn_tail_bytes,
            head_hash_hex: hex::encode(summary.head_hash),
            records,
        });
    }

    let v1_file = wal_path(ckpt_root, run, branch);
    if v1_file.exists() {
        let wal = read_wal(&v1_file)?;
        let total = wal.records.len() as u64;
        let start = wal.records.len().saturating_sub(limit);
        return Ok(WalLogView {
            format: "epwal_v1",
            total_records: total,
            segment_count: 1,
            torn_tail_bytes: wal.torn_tail_bytes,
            head_hash_hex: hex::encode(wal.head_hash),
            records: wal.records[start..].to_vec(),
        });
    }

    bail!(
        "no v1 (run.epwal) or v2 (wal_v2/) WAL found for run '{run}' branch '{branch}' under '{}'",
        ckpt_root.display()
    );
}

fn cmd_log(
    ckpt_root: &Path,
    run: &str,
    branch: &str,
    limit: usize,
    json: bool,
) -> Result<String> {
    validate_path_component("run_id", run)?;
    validate_path_component("branch", branch)?;

    let view = load_wal_log_view(ckpt_root, run, branch, limit)?;

    record_event(
        "cli",
        "log",
        format!(
            "run={run} branch={branch} format={} showing={}/{}",
            view.format,
            view.records.len(),
            view.total_records
        ),
        true,
    );

    if json {
        let mut recs_json = String::from("[");
        for (i, r) in view.records.iter().enumerate() {
            if i > 0 {
                recs_json.push(',');
            }
            let _ = write!(
                recs_json,
                "{{\"step\":{},\"micro_batch\":{},\"loss\":{},\"grad_norm\":{},\"lr\":{},\"tok_per_sec\":{},\"ckpt_step\":{},\"doc_ids\":{},\"record_hash\":{}}}",
                r.step,
                r.micro_batch,
                json_f64(r.loss),
                json_f64(r.grad_norm),
                json_f64(r.lr),
                json_f64(r.tok_per_sec),
                json_opt_u64(r.ckpt_step),
                json_u64_array(&r.doc_ids),
                json_str(&hex::encode(r.record_hash)),
            );
        }
        recs_json.push(']');

        Ok(format!(
            "{{\"command\":\"log\",\"run_id\":{},\"branch\":{},\"format\":{},\"segment_count\":{},\"total_records\":{},\"torn_tail_bytes\":{},\"head_hash\":{},\"records\":{}}}",
            json_str(run),
            json_str(branch),
            json_str(view.format),
            view.segment_count,
            view.total_records,
            view.torn_tail_bytes,
            json_str(&view.head_hash_hex),
            recs_json,
        ))
    } else {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "LINEAGE LOG run='{run}' branch='{branch}' (format={}, segments={}, records={}, torn_tail={}B)",
            view.format, view.segment_count, view.total_records, view.torn_tail_bytes
        );
        let _ = writeln!(out, "  Head BLAKE3 : {}", view.head_hash_hex);
        for r in &view.records {
            let ckpt_tag = match r.ckpt_step {
                Some(s) => format!(" ckpt={s}"),
                None => String::new(),
            };
            let _ = writeln!(
                out,
                "  step={:<8} mb={:<3} loss={:<9.4} gnorm={:<8.4} lr={:.2e} docs={:<4}{ckpt_tag} hash={}",
                r.step,
                r.micro_batch,
                r.loss,
                r.grad_norm,
                r.lr,
                r.doc_ids.len(),
                &hex::encode(r.record_hash)[..12]
            );
        }
        Ok(out.trim_end().to_string())
    }
}

// ============================================================================
// 5. SdcCheck
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn cmd_sdc_check(
    bundle: Option<&Path>,
    step: u64,
    pre_ckpt_step: u64,
    suspect_node: &str,
    suspect_rank: usize,
    expected_checksum: u64,
    actual_checksum: u64,
    json: bool,
) -> Result<String> {
    let mut eff_step = step;
    let mut eff_pre_ckpt = pre_ckpt_step;
    let mut eff_node = suspect_node.to_string();
    let mut eff_rank = suspect_rank;
    let mut eff_expected = expected_checksum;
    let mut eff_actual = actual_checksum;
    let mut doc_ids: Vec<u64> = Vec::new();
    let mut bundle_run_id: Option<String> = None;
    let mut bundle_verified = false;

    if let Some(bpath) = bundle {
        let b = read_bundle_v2(bpath).with_context(|| {
            format!("failed to read/verify .epbundle v2 '{}'", bpath.display())
        })?;
        bundle_verified = true;
        bundle_run_id = Some(b.run_id.clone());
        if eff_step == 0 {
            eff_step = b.target_step;
        }
        if eff_pre_ckpt == 0 {
            eff_pre_ckpt = b.provenance.pre_ckpt_step;
        }
        doc_ids = b.docs.iter().map(|d| d.doc_id).collect();
        if let Some(ref div) = b.rank_divergence {
            if eff_expected == 0 {
                if let Some(mc) = div.majority_checksum {
                    eff_expected = mc;
                }
            }
            if let Some(outlier) = div.outlier_ranks.first() {
                if suspect_node == "gpu-suspect-0" {
                    eff_node = outlier.node_id.clone();
                    eff_rank = outlier.rank;
                }
                if eff_actual == 0 {
                    eff_actual = outlier.output_checksum;
                }
            }
        }
    }

    if doc_ids.is_empty() {
        doc_ids.push(eff_step);
    }

    // Checksums matching => healthy canary reproduced identical spike => ToxicData.
    // Checksums diverging => spike vanished on healthy canary => HardwareSdc.
    let reproduced_spike = eff_expected == eff_actual;
    let healthy_node_id = if eff_node == "gpu-canary-0" {
        "gpu-canary-1".to_string()
    } else {
        "gpu-canary-0".to_string()
    };

    let oracle = MockReplayOracle::with_outcome(ReplayOutcome {
        reproduced_spike,
        replay_loss: if reproduced_spike { 12.0 } else { 1.95 },
        replay_grad_norm: if reproduced_spike { 45.0 } else { 1.05 },
        replay_checksum: eff_expected,
        healthy_node_id,
    });

    let verdict = SdcDiscriminator::triage(
        eff_step,
        eff_pre_ckpt,
        &doc_ids,
        &eff_node,
        eff_rank,
        eff_actual,
        &oracle,
    )?;

    let (verdict_kind, recommended_action) = match &verdict {
        TriageVerdict::ToxicData {
            recommended_action, ..
        } => ("toxic_data", recommended_action.as_str()),
        TriageVerdict::HardwareSdc {
            recommended_action, ..
        } => ("hardware_sdc", recommended_action.as_str()),
        TriageVerdict::Inconclusive { reason } => ("inconclusive", reason.as_str()),
    };

    record_event(
        "cli",
        "sdc_check",
        format!("step={eff_step} bundle={bundle_verified} verdict={verdict_kind}"),
        true,
    );

    if json {
        Ok(format!(
            "{{\"command\":\"sdc_check\",\"bundle_verified\":{},\"bundle_run_id\":{},\"step\":{},\"pre_ckpt_step\":{},\"suspect_node\":{},\"suspect_rank\":{},\"expected_checksum\":{},\"actual_checksum\":{},\"doc_ids\":{},\"verdict\":{},\"recommended_action\":{}}}",
            bundle_verified,
            json_opt_str(bundle_run_id.as_deref()),
            eff_step,
            eff_pre_ckpt,
            json_str(&eff_node),
            eff_rank,
            eff_expected,
            eff_actual,
            json_u64_array(&doc_ids),
            json_str(verdict_kind),
            json_str(recommended_action),
        ))
    } else {
        let mut out = String::new();
        let _ = writeln!(out, "SDC TRIAGE VERDICT : {}", verdict_kind.to_ascii_uppercase());
        if let Some(ref rid) = bundle_run_id {
            let _ = writeln!(out, "  Bundle Verified  : true (run='{rid}')");
        }
        let _ = writeln!(out, "  Step / Pre-Ckpt  : {eff_step} / {eff_pre_ckpt}");
        let _ = writeln!(out, "  Suspect Node/Rk  : {eff_node} (rank {eff_rank})");
        let _ = writeln!(
            out,
            "  Checksums        : expected={eff_expected:#018x} actual={eff_actual:#018x}"
        );
        let _ = writeln!(out, "  Docs Evaluated   : {:?}", doc_ids);
        let _ = write!(out, "  Action           : {recommended_action}");
        Ok(out)
    }
}

// ============================================================================
// 6. Tui
// ============================================================================

fn cmd_tui(
    run: &str,
    branch: &str,
    step: u64,
    loss: f64,
    grad_norm: f64,
    width: usize,
) -> Result<String> {
    check_invariant("cli", width >= 40, "TUI width should be >= 40 columns")
        .map_err(|e| anyhow::anyhow!(e))?;

    let mut snap = DashboardSnapshot {
        run_id: run.to_string(),
        branch: branch.to_string(),
        step,
        loss,
        grad_norm,
        ..DashboardSnapshot::default()
    };
    snap.sync_active_failpoints();

    record_event(
        "cli",
        "tui",
        format!("run={run} branch={branch} step={step} width={width}"),
        true,
    );

    Ok(render_ansi_dashboard(&snap, width))
}

// ============================================================================
// 7. Bench
// ============================================================================

fn cmd_bench(elems: usize, iters: usize, json: bool) -> Result<String> {
    check_invariant("cli", elems > 0, "bench --elems must be >= 1")
        .map_err(|e| anyhow::anyhow!(e))?;
    check_invariant("cli", iters > 0, "bench --iters must be >= 1")
        .map_err(|e| anyhow::anyhow!(e))?;

    let feat = cpu_features();
    let cfg = debug_config();

    // 1. CRC32C benchmark over `elems * 4` bytes × `iters`
    let crc_buf: Vec<u8> = (0..(elems * 4)).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();
    let t0 = Instant::now();
    let mut crc_acc = 0u32;
    for _ in 0..iters {
        crc_acc = black_box(crc32c(crc_acc, black_box(&crc_buf)));
    }
    let crc_sec = t0.elapsed().as_secs_f64().max(1e-9);
    let crc_total_bytes = (crc_buf.len() as f64) * (iters as f64);
    let crc_gb_s = crc_total_bytes / crc_sec / 1e9;

    // 2. BF16 ordered-float delta encode benchmark over `elems` u16s × `iters`
    let base_bf16: Vec<u16> = (0..elems).map(|i| (i.wrapping_mul(251) & 0xFFFF) as u16).collect();
    let cur_bf16: Vec<u16> = base_bf16.iter().map(|&v| v.wrapping_add(1)).collect();
    let mut planes = vec![0u8; elems * 2];
    let t1 = Instant::now();
    for _ in 0..iters {
        delta_encode_bf16(black_box(&cur_bf16), black_box(&base_bf16), &mut planes)
            .context("delta_encode_bf16 benchmark failed")?;
        black_box(&planes);
    }
    let delta_sec = t1.elapsed().as_secs_f64().max(1e-9);
    let delta_total_bytes = ((elems * 2) as f64) * (iters as f64);
    let delta_gb_s = delta_total_bytes / delta_sec / 1e9;
    let delta_mops = ((elems as f64) * (iters as f64)) / delta_sec / 1e6;

    // 3. FastFeistelPermutation benchmark over `elems` indices × `iters`
    let view_hash = [0x5Au8; 32];
    let prp = FastFeistelPermutation::new(elems as u64, &view_hash, 0, 42);
    let t2 = Instant::now();
    let mut prp_acc = 0u64;
    for _ in 0..iters {
        for idx in 0..(elems as u64) {
            prp_acc ^= black_box(prp.permute(black_box(idx)));
        }
    }
    let prp_sec = t2.elapsed().as_secs_f64().max(1e-9);
    let prp_mops = ((elems as f64) * (iters as f64)) / prp_sec / 1e6;

    record_event(
        "cli",
        "bench",
        format!(
            "elems={elems} iters={iters} crc={crc_gb_s:.2}GB/s delta={delta_gb_s:.2}GB/s prp={prp_mops:.2}Mops/s"
        ),
        true,
    );

    if json {
        Ok(format!(
            "{{\"command\":\"bench\",\"cpu_simd_tier\":{},\"backend_override\":{},\"elems\":{},\"iters\":{},\"crc32c\":{{\"bytes_total\":{},\"elapsed_ms\":{},\"gb_per_sec\":{},\"checksum\":{}}},\"delta_encode_bf16\":{{\"bytes_total\":{},\"elapsed_ms\":{},\"gb_per_sec\":{},\"m_ops_per_sec\":{}}},\"fast_feistel\":{{\"ops_total\":{},\"elapsed_ms\":{},\"m_ops_per_sec\":{},\"acc\":{}}}}}",
            json_str(feat.tier_name()),
            json_str(&format!("{:?}", cfg.backend_override)),
            elems,
            iters,
            crc_buf.len() * iters,
            json_f64(crc_sec * 1000.0),
            json_f64(crc_gb_s),
            crc_acc,
            elems * 2 * iters,
            json_f64(delta_sec * 1000.0),
            json_f64(delta_gb_s),
            json_f64(delta_mops),
            elems * iters,
            json_f64(prp_sec * 1000.0),
            json_f64(prp_mops),
            prp_acc,
        ))
    } else {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "EPOCHFORK MICRO-BENCHMARK (SIMD={}, backend={:?}, elems={}, iters={})",
            feat.tier_name(),
            cfg.backend_override,
            elems,
            iters
        );
        let _ = writeln!(
            out,
            "  crc32c                 : {:7.2} GB/s  ({:.2} ms, acc={crc_acc:#010x})",
            crc_gb_s,
            crc_sec * 1000.0
        );
        let _ = writeln!(
            out,
            "  delta_encode_bf16      : {:7.2} GB/s  ({:7.2} M ops/s, {:.2} ms)",
            delta_gb_s,
            delta_mops,
            delta_sec * 1000.0
        );
        let _ = write!(
            out,
            "  FastFeistelPermutation : {:7.2} M ops/s ({:.2} ms, acc={prp_acc:#018x})",
            prp_mops,
            prp_sec * 1000.0
        );
        Ok(out)
    }
}

// ============================================================================
// 8. Doctor (Zero dir creation, Zero CUDA context initialization)
// ============================================================================

struct PathCheck {
    path: String,
    exists: bool,
    is_dir: bool,
    healthy: bool,
    detail: String,
}

fn inspect_store_readonly(path: &Path) -> PathCheck {
    let path_str = path.display().to_string();
    if !path.exists() {
        return PathCheck {
            path: path_str,
            exists: false,
            is_dir: false,
            healthy: false,
            detail: "path does not exist (not created by doctor)".to_string(),
        };
    }
    if !path.is_dir() {
        return PathCheck {
            path: path_str,
            exists: true,
            is_dir: false,
            healthy: false,
            detail: "path exists but is not a directory".to_string(),
        };
    }
    let shards_dir = path.join("shards");
    let views_dir = path.join("views");
    let has_shards = shards_dir.is_dir();
    let has_views = views_dir.is_dir();
    let shard_count = if has_shards {
        std::fs::read_dir(&shards_dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("epfk"))
                    .count()
            })
            .unwrap_or(0)
    } else {
        0
    };
    let view_count = if has_views {
        std::fs::read_dir(&views_dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("cbor"))
                    .count()
            })
            .unwrap_or(0)
    } else {
        0
    };
    let healthy = has_shards && has_views;
    let detail = if healthy {
        format!("valid MVCC store (shards={shard_count}, views={view_count})")
    } else {
        format!(
            "missing MVCC layout (shards_dir={has_shards}, views_dir={has_views})"
        )
    };
    PathCheck {
        path: path_str,
        exists: true,
        is_dir: true,
        healthy,
        detail,
    }
}

fn inspect_ckpt_root_readonly(path: &Path) -> PathCheck {
    let path_str = path.display().to_string();
    if !path.exists() {
        return PathCheck {
            path: path_str,
            exists: false,
            is_dir: false,
            healthy: false,
            detail: "path does not exist (not created by doctor)".to_string(),
        };
    }
    if !path.is_dir() {
        return PathCheck {
            path: path_str,
            exists: true,
            is_dir: false,
            healthy: false,
            detail: "path exists but is not a directory".to_string(),
        };
    }
    let runs_dir = path.join("runs");
    let run_count = if runs_dir.is_dir() {
        std::fs::read_dir(&runs_dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter(|e| e.path().is_dir())
                    .count()
            })
            .unwrap_or(0)
    } else {
        0
    };
    PathCheck {
        path: path_str,
        exists: true,
        is_dir: true,
        healthy: true,
        detail: format!(
            "directory readable (runs_dir={}, run_count={run_count})",
            runs_dir.is_dir()
        ),
    }
}

fn format_path_check_json(pc: Option<&PathCheck>) -> String {
    match pc {
        None => "null".to_string(),
        Some(c) => format!(
            "{{\"path\":{},\"exists\":{},\"is_dir\":{},\"healthy\":{},\"detail\":{}}}",
            json_str(&c.path),
            c.exists,
            c.is_dir,
            c.healthy,
            json_str(&c.detail),
        ),
    }
}

fn cmd_doctor(store: Option<&Path>, ckpt_root: Option<&Path>, json: bool) -> Result<String> {
    let feat = cpu_features();
    let cfg = debug_config();
    let failpoints = list_failpoints();
    let diag_events_count = snapshot_events().len();
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    // Query CUDA strictly context-free (never calls cuDevicePrimaryCtxRetain).
    // When `EPOCHFORK_BACKEND=cpu`, skip even loading the CUDA driver library.
    let (cuda_status, cuda_devices): (String, Vec<(i32, String, u64)>) =
        if cfg.backend_override == BackendOverride::CpuFallback {
            ("skipped (BackendOverride::CpuFallback)".to_string(), Vec::new())
        } else {
            match CudaContextHandle::device_count() {
                Ok(n) if n > 0 => {
                    let mut devs = Vec::with_capacity(n as usize);
                    for ord in 0..n {
                        if let Ok((name, mem)) = CudaContextHandle::device_info(ord) {
                            devs.push((ord, name, (mem / (1024 * 1024)) as u64));
                        }
                    }
                    ("driver_ok_context_free".to_string(), devs)
                }
                Ok(_) => ("no_devices".to_string(), Vec::new()),
                Err(e) => (format!("unavailable ({e})"), Vec::new()),
            }
        };

    // Inspect non-secret environment variables (never expose EPOCHFORK_HUB_TOKEN value).
    const ENV_KEYS: [&str; 11] = [
        "EPOCHFORK_DEBUG",
        "EPOCHFORK_BACKEND",
        "EPOCHFORK_INVARIANT_MODE",
        "EPOCHFORK_FAILPOINT",
        "EPOCHFORK_DIAG_RING",
        "CUDA_VISIBLE_DEVICES",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    ];
    let mut env_pairs: Vec<(String, String)> = Vec::new();
    for key in ENV_KEYS {
        if let Ok(val) = std::env::var(key) {
            env_pairs.push((key.to_string(), val));
        }
    }
    let hub_token_set = std::env::var("EPOCHFORK_HUB_TOKEN")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);

    let store_check = store.map(inspect_store_readonly);
    let ckpt_check = ckpt_root.map(inspect_ckpt_root_readonly);

    let mut warnings: Vec<String> = Vec::new();
    if !failpoints.is_empty() {
        warnings.push(format!(
            "{} failpoint(s) currently armed: {}",
            failpoints.len(),
            failpoints.join(", ")
        ));
    }
    if let Some(ref sc) = store_check {
        if !sc.healthy {
            warnings.push(format!("store '{}': {}", sc.path, sc.detail));
        }
    }
    if let Some(ref cc) = ckpt_check {
        if !cc.healthy {
            warnings.push(format!("ckpt_root '{}': {}", cc.path, cc.detail));
        }
    }
    let healthy = store_check.as_ref().map(|c| c.healthy).unwrap_or(true)
        && ckpt_check.as_ref().map(|c| c.healthy).unwrap_or(true);

    record_event(
        "cli",
        "doctor",
        format!(
            "healthy={healthy} simd={} cuda={cuda_status} failpoints={}",
            feat.tier_name(),
            failpoints.len()
        ),
        healthy,
    );

    if json {
        let mut devs_json = String::from("[");
        for (i, (ord, name, mem_mib)) in cuda_devices.iter().enumerate() {
            if i > 0 {
                devs_json.push(',');
            }
            let _ = write!(
                devs_json,
                "{{\"ordinal\":{ord},\"name\":{},\"total_mem_mib\":{mem_mib}}}",
                json_str(name)
            );
        }
        devs_json.push(']');

        let mut env_json = String::from("{");
        for (i, (k, v)) in env_pairs.iter().enumerate() {
            if i > 0 {
                env_json.push(',');
            }
            let _ = write!(env_json, "{}:{}", json_str(k), json_str(v));
        }
        env_json.push('}');

        Ok(format!(
            "{{\"command\":\"doctor\",\"healthy\":{},\"system\":{{\"os\":{},\"arch\":{},\"pid\":{},\"cpu_threads\":{},\"cli_version\":{}}},\"cpu\":{{\"simd_tier\":{},\"sse42\":{},\"avx2\":{},\"avx512\":{}}},\"cuda\":{{\"status\":{},\"context_initialized\":false,\"devices\":{}}},\"debug_config\":{{\"trace_all\":{},\"trace_subsystems\":{},\"backend_override\":{},\"invariant_mode\":{},\"diag_ring_capacity\":{},\"diag_events_buffered\":{}}},\"armed_failpoints\":{},\"env\":{},\"hub_token_set\":{},\"store\":{},\"ckpt_root\":{},\"warnings\":{}}}",
            healthy,
            json_str(std::env::consts::OS),
            json_str(std::env::consts::ARCH),
            std::process::id(),
            cpu_threads,
            json_str(env!("CARGO_PKG_VERSION")),
            json_str(feat.tier_name()),
            feat.sse42(),
            feat.avx2(),
            feat.avx512(),
            json_str(&cuda_status),
            devs_json,
            cfg.trace_all,
            json_str_array(&cfg.trace_subsystems),
            json_str(&format!("{:?}", cfg.backend_override)),
            json_str(&format!("{:?}", cfg.invariant_mode)),
            cfg.diag_ring_capacity,
            diag_events_count,
            json_str_array(&failpoints),
            env_json,
            hub_token_set,
            format_path_check_json(store_check.as_ref()),
            format_path_check_json(ckpt_check.as_ref()),
            json_str_array(&warnings),
        ))
    } else {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "EPOCHFORK DOCTOR — status={}",
            if healthy { "HEALTHY" } else { "DEGRADED" }
        );
        let _ = writeln!(
            out,
            "  System        : {}/{} (threads={}, pid={}, v{})",
            std::env::consts::OS,
            std::env::consts::ARCH,
            cpu_threads,
            std::process::id(),
            env!("CARGO_PKG_VERSION")
        );
        let _ = writeln!(
            out,
            "  CPU SIMD      : {} (sse42={}, avx2={}, avx512={})",
            feat.tier_name(),
            feat.sse42(),
            feat.avx2(),
            feat.avx512()
        );
        let _ = writeln!(
            out,
            "  CUDA          : {} (context_initialized=false, devices={})",
            cuda_status,
            cuda_devices.len()
        );
        for (ord, name, mem_mib) in &cuda_devices {
            let _ = writeln!(out, "    - GPU {ord} : {name} ({mem_mib} MiB)");
        }
        let _ = writeln!(
            out,
            "  DebugConfig   : backend={:?} invariants={:?} trace_all={} ring={}/{}",
            cfg.backend_override,
            cfg.invariant_mode,
            cfg.trace_all,
            diag_events_count,
            cfg.diag_ring_capacity
        );
        let _ = writeln!(
            out,
            "  Failpoints    : {} armed{}",
            failpoints.len(),
            if failpoints.is_empty() {
                String::new()
            } else {
                format!(" [{}]", failpoints.join(", "))
            }
        );
        let _ = writeln!(
            out,
            "  Env Vars      : {} set (EPOCHFORK_HUB_TOKEN_SET={hub_token_set})",
            env_pairs.len()
        );
        for (k, v) in &env_pairs {
            let _ = writeln!(out, "    - {k}={v}");
        }
        if let Some(ref sc) = store_check {
            let _ = writeln!(out, "  Store Path    : {} -> {}", sc.path, sc.detail);
        }
        if let Some(ref cc) = ckpt_check {
            let _ = writeln!(out, "  Ckpt Path     : {} -> {}", cc.path, cc.detail);
        }
        if !warnings.is_empty() {
            let _ = writeln!(out, "  Warnings ({}) :", warnings.len());
            for w in &warnings {
                let _ = writeln!(out, "    ! {w}");
            }
        }
        Ok(out.trim_end().to_string())
    }
}

// ============================================================================
// 9. DiagDump
// ============================================================================

fn cmd_diag_dump(json: bool) -> Result<String> {
    if json {
        return Ok(dump_diagnostics_json());
    }

    let cfg = debug_config();
    let fps = list_failpoints();
    let events = snapshot_events();

    let mut out = String::new();
    let _ = writeln!(out, "EPOCHFORK DIAGNOSTICS DUMP");
    let _ = writeln!(out, "  Backend Override   : {:?}", cfg.backend_override);
    let _ = writeln!(out, "  Invariant Mode     : {:?}", cfg.invariant_mode);
    let _ = writeln!(out, "  Trace All          : {}", cfg.trace_all);
    let _ = writeln!(out, "  Trace Subsystems   : {:?}", cfg.trace_subsystems);
    let _ = writeln!(out, "  Armed Failpoints   : {:?}", fps);
    let _ = writeln!(out, "  Buffered Events    : {} / {}", events.len(), cfg.diag_ring_capacity);
    let tail_start = events.len().saturating_sub(16);
    for ev in &events[tail_start..] {
        let _ = writeln!(
            out,
            "    [{}][{}][{}] ok={} {}",
            ev.ts_us, ev.subsystem, ev.op, ev.ok, ev.detail
        );
    }
    Ok(out.trim_end().to_string())
}

// ============================================================================
// Unit Tests (Zero GPU, Zero Network)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_ckpt::{AsyncCheckpointer, CkptConfig, TensorDtype, TensorInput, TensorSource};
    use epochfork_core::debug::{
        clear_failpoint, register_failpoint, set_global_debug_config, FailpointAction,
    };
    use epochfork_forensics::{
        write_bundle_v2, BlameBundleV2, BlameDocV2, CheckpointProvenance, BUNDLE_V2_SCHEMA_VERSION,
    };
    use epochfork_lineage::segmented_wal::{SegmentedWalConfig, SegmentedWalWriter};
    use epochfork_lineage::{LineageWalWriter, GENESIS_HASH};
    use epochfork_telemetry::strip_ansi;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    static GLOBAL_DEBUG_LOCK: Mutex<()> = Mutex::new(());
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct FailpointGuard(&'static str);
    impl Drop for FailpointGuard {
        fn drop(&mut self) {
            clear_failpoint(self.0);
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "epochfork_cli_v2_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn doctor_does_not_create_dirs_or_init_cuda_and_reports_failpoints() {
        let _lock = GLOBAL_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let orig_cfg = debug_config();
        let mut cpu_cfg = orig_cfg.clone();
        cpu_cfg.backend_override = BackendOverride::CpuFallback;
        set_global_debug_config(cpu_cfg);

        let _fp = FailpointGuard("cli.test.doctor_probe");
        register_failpoint(
            "cli.test.doctor_probe",
            FailpointAction::Error("probe".to_string()),
        );

        let base = temp_dir("doctor");
        let missing_store = base.join("must_not_create_store");
        let missing_ckpt = base.join("must_not_create_ckpt");

        let json_out = execute_v2_command(V2Command::Doctor {
            store: Some(missing_store.clone()),
            ckpt_root: Some(missing_ckpt.clone()),
            json: true,
        })
        .unwrap();

        assert!(!missing_store.exists(), "doctor must never create store dir");
        assert!(!missing_ckpt.exists(), "doctor must never create ckpt dir");
        assert!(json_out.contains("\"command\":\"doctor\""));
        assert!(json_out.contains("\"healthy\":false"));
        assert!(json_out.contains("\"context_initialized\":false"));
        assert!(json_out.contains("cli.test.doctor_probe"));

        let text_out = execute_v2_command(V2Command::Doctor {
            store: None,
            ckpt_root: None,
            json: false,
        })
        .unwrap();
        assert!(text_out.contains("EPOCHFORK DOCTOR"));
        assert!(text_out.contains("context_initialized=false"));
        assert!(text_out.contains("cli.test.doctor_probe"));

        clear_failpoint("cli.test.doctor_probe");
        set_global_debug_config(orig_cfg);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn diag_dump_outputs_valid_json_and_human_summary() {
        let _lock = GLOBAL_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        record_event("cli_test", "diag_probe", "hello \"world\"", true);

        let json_out = execute_v2_command(V2Command::DiagDump { json: true }).unwrap();
        assert!(json_out.starts_with('{'));
        assert!(json_out.ends_with('}'));
        assert!(json_out.contains("\"backend_override\""));
        assert!(json_out.contains("\"invariant_mode\""));
        assert!(json_out.contains("\"armed_failpoints\""));
        assert!(json_out.contains("cli_test"));
        assert!(json_out.contains("hello \\\"world\\\""));

        let human_out = execute_v2_command(V2Command::DiagDump { json: false }).unwrap();
        assert!(human_out.contains("EPOCHFORK DIAGNOSTICS DUMP"));
        assert!(human_out.contains("Backend Override"));
    }

    #[test]
    fn bench_runs_all_three_kernels_and_validates_inputs() {
        let json_out = execute_v2_command(V2Command::Bench {
            elems: 4096,
            iters: 2,
            json: true,
        })
        .unwrap();
        assert!(json_out.contains("\"command\":\"bench\""));
        assert!(json_out.contains("\"crc32c\""));
        assert!(json_out.contains("\"delta_encode_bf16\""));
        assert!(json_out.contains("\"fast_feistel\""));
        assert!(json_out.contains("\"gb_per_sec\""));
        assert!(json_out.contains("\"m_ops_per_sec\""));

        let text_out = execute_v2_command(V2Command::Bench {
            elems: 1024,
            iters: 1,
            json: false,
        })
        .unwrap();
        assert!(text_out.contains("crc32c"));
        assert!(text_out.contains("delta_encode_bf16"));
        assert!(text_out.contains("FastFeistelPermutation"));

        // Zero elems/iters must fail closed under strict invariants.
        let _lock = GLOBAL_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(execute_v2_command(V2Command::Bench {
            elems: 0,
            iters: 1,
            json: false,
        })
        .is_err());
        assert!(execute_v2_command(V2Command::Bench {
            elems: 128,
            iters: 0,
            json: false,
        })
        .is_err());
    }

    #[test]
    fn tui_renders_ansi_dashboard_with_uniform_width() {
        let out = execute_v2_command(V2Command::Tui {
            run: "llama_v2_run".to_string(),
            branch: "clean_branch".to_string(),
            step: 1234,
            loss: 1.875,
            grad_norm: 0.42,
            width: 88,
        })
        .unwrap();

        let plain = strip_ansi(&out);
        assert!(plain.contains("EpochFork Live Telemetry"));
        assert!(plain.contains("llama_v2_run"));
        assert!(plain.contains("clean_branch"));
        assert!(plain.contains("1234"));
        for line in plain.lines() {
            assert_eq!(line.chars().count(), 88, "unexpected TUI line width: {line:?}");
        }
    }

    #[test]
    fn sdc_check_distinguishes_hardware_sdc_toxic_data_and_verifies_bundle_v2() {
        let _lock = GLOBAL_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_failpoint("forensics.sdc.replay");

        // 1. Diverging checksums -> HardwareSdc
        let sdc_json = execute_v2_command(V2Command::SdcCheck {
            bundle: None,
            step: 12,
            pre_ckpt_step: 10,
            suspect_node: "gpu-rack1-n4".to_string(),
            suspect_rank: 3,
            expected_checksum: 0xAAAA_1111,
            actual_checksum: 0xBAD0_C0DE,
            json: true,
        })
        .unwrap();
        assert!(sdc_json.contains("\"verdict\":\"hardware_sdc\""));
        assert!(sdc_json.contains("gpu-rack1-n4"));

        // 2. Matching checksums -> ToxicData
        let toxic_text = execute_v2_command(V2Command::SdcCheck {
            bundle: None,
            step: 12,
            pre_ckpt_step: 10,
            suspect_node: "gpu-rack1-n4".to_string(),
            suspect_rank: 3,
            expected_checksum: 0xDEAD_BEEF,
            actual_checksum: 0xDEAD_BEEF,
            json: false,
        })
        .unwrap();
        assert!(toxic_text.contains("TOXIC_DATA"));

        // 3. Verified `.epbundle` v2 artifact
        let dir = temp_dir("sdc_bundle");
        let bpath = dir.join("spike.epbundle");
        let bundle = BlameBundleV2 {
            schema_version: BUNDLE_V2_SCHEMA_VERSION,
            run_id: "moe_run".to_string(),
            branch: "main".to_string(),
            target_step: 20,
            provenance: CheckpointProvenance {
                ckpt_root: "/tmp/ckpts".to_string(),
                pre_ckpt_branch: "main".to_string(),
                pre_ckpt_step: 16,
                store_root: Some("/tmp/store".to_string()),
                view_name: "mix@v1".to_string(),
                view_hash_hex: hex::encode([0x11u8; 32]),
                wal_head_blake3_hex: hex::encode([0x22u8; 32]),
            },
            alerts: Vec::new(),
            rank_divergence: None,
            docs: vec![BlameDocV2 {
                doc_id: 777,
                tokens: vec![1, 2, 3, 4],
                domain_id: 0,
                quality_score: 0.9,
                sft_loss_mask: None,
            }],
            triage_verdict: None,
            logged_loss: 18.4,
            logged_grad_norm: 75.0,
            logged_lr: 1e-4,
            batch_blake3_hex: hex::encode([0x33u8; 32]),
        };
        write_bundle_v2(&bpath, &bundle).unwrap();

        let b_json = execute_v2_command(V2Command::SdcCheck {
            bundle: Some(bpath),
            step: 0,
            pre_ckpt_step: 0,
            suspect_node: "gpu-rack2-n1".to_string(),
            suspect_rank: 1,
            expected_checksum: 0x1111,
            actual_checksum: 0x2222,
            json: true,
        })
        .unwrap();
        assert!(b_json.contains("\"bundle_verified\":true"));
        assert!(b_json.contains("\"bundle_run_id\":\"moe_run\""));
        assert!(b_json.contains("\"step\":20"));
        assert!(b_json.contains("\"pre_ckpt_step\":16"));
        assert!(b_json.contains("\"doc_ids\":[777]"));
        assert!(b_json.contains("\"verdict\":\"hardware_sdc\""));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unlearn_dry_run_plans_rollback_without_mutating_branches() {
        let dir = temp_dir("unlearn_dry_run");
        let store_root = dir.join("store");
        let ckpt_root = dir.join("ckpts");

        let store = DatasetStore::open_or_create(&store_root).unwrap();
        let docs: Vec<(Vec<u32>, DocMeta)> = (0..12u32)
            .map(|i| {
                (
                    (0..32).map(|j| 100 + i * 40 + j).collect(),
                    DocMeta {
                        domain_id: 0,
                        quality_score: 0.95,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();
        store
            .ingest_tokens(
                "train@v1",
                &docs,
                &IngestOptions {
                    dedup_minhash: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let view_hash = store.load_view_manifest("train@v1").unwrap().view_hash;

        let mut ckptr =
            AsyncCheckpointer::open(CkptConfig::new(&ckpt_root, "run_u", "main")).unwrap();
        let mut wal =
            LineageWalWriter::open_or_create(wal_path(&ckpt_root, "run_u", "main")).unwrap();

        for step in 0..=6u64 {
            let doc_ids = if step == 5 { vec![9, 10] } else { vec![step] };
            wal.append(StepLineageRecord {
                step,
                micro_batch: 0,
                doc_ids: doc_ids.clone(),
                doc_token_counts: vec![32; doc_ids.len()],
                batch_blake3: [step as u8; 32],
                loss: 2.0,
                grad_norm: 1.0,
                lr: 1e-4,
                tok_per_sec: 10_000.0,
                ckpt_step: if step % 4 == 0 { Some(step) } else { None },
                view_hash,
                prev_hash: GENESIS_HASH,
                record_hash: GENESIS_HASH,
            })
            .unwrap();

            if step % 4 == 0 {
                ckptr
                    .save_async(
                        step,
                        vec![TensorInput {
                            name: "w".to_string(),
                            shape: vec![4],
                            dtype: TensorDtype::U8,
                            source: TensorSource::Host(vec![step as u8; 4]),
                        }],
                        None,
                        None,
                        "{}".to_string(),
                        true,
                    )
                    .unwrap();
            }
        }
        wal.sync().unwrap();
        ckptr.flush().unwrap();
        drop(ckptr);

        let dry_json = execute_v2_command(V2Command::Unlearn {
            ckpt_root: ckpt_root.clone(),
            store: store_root.clone(),
            run: "run_u".to_string(),
            from_branch: "main".to_string(),
            new_branch: "clean_gdpr".to_string(),
            view: "train@v1".to_string(),
            docs: vec![9],
            dry_run: true,
            json: true,
        })
        .unwrap();

        assert!(dry_json.contains("\"dry_run\":true"));
        assert!(dry_json.contains("\"earliest_tainted_step\":5"));
        assert!(dry_json.contains("\"clean_rollback_step\":4"));
        assert!(dry_json.contains("\"affected_docs_found\":[9]"));
        assert!(
            !branch_dir(&ckpt_root, "run_u", "clean_gdpr").exists(),
            "dry-run must not create new branch directory"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ingest_view_and_v2_log_roundtrip() {
        let dir = temp_dir("ingest_view_log");
        let jsonl_path = dir.join("sample.jsonl");
        std::fs::write(
            &jsonl_path,
            concat!(
                "{\"tokens\": [10, 20, 30, 40, 50, 60], \"domain_id\": 1, \"quality_score\": 0.9}\n",
                "{\"tokens\": [70, 80, 90, 100, 110], \"domain_id\": 2, \"quality_score\": 0.85}\n"
            ),
        )
        .unwrap();

        let store_dir = dir.join("store");
        let ing_json = execute_v2_command(V2Command::Ingest {
            input: jsonl_path,
            format: "jsonl".to_string(),
            store: store_dir.clone(),
            view: "sample@v1".to_string(),
            v2: false,
            shard_max_docs: 100,
            dedup_minhash: false,
            json: true,
        })
        .unwrap();
        assert!(ing_json.contains("\"kept_docs\":2"));

        let view_json = execute_v2_command(V2Command::View {
            store: store_dir,
            view: "sample@v1".to_string(),
            json: true,
        })
        .unwrap();
        assert!(view_json.contains("\"active_doc_count\":2"));
        assert!(view_json.contains("\"total_tokens\":11"));

        // Segmented EPWALv2 log reading
        let ckpt_root = dir.join("ckpts");
        let v2_wal_dir = segmented_wal_dir(&ckpt_root, "run_log", "main");
        let mut sw =
            SegmentedWalWriter::open_or_create(&v2_wal_dir, SegmentedWalConfig::default()).unwrap();
        for step in 0..5u64 {
            sw.append(StepLineageRecord {
                step,
                micro_batch: 0,
                doc_ids: vec![step],
                doc_token_counts: vec![16],
                batch_blake3: [step as u8; 32],
                loss: 2.5 - step as f64 * 0.1,
                grad_norm: 0.9,
                lr: 3e-4,
                tok_per_sec: 25_000.0,
                ckpt_step: None,
                view_hash: [0xAB; 32],
                prev_hash: GENESIS_HASH,
                record_hash: GENESIS_HASH,
            })
            .unwrap();
        }
        sw.sync().unwrap();
        drop(sw);

        let log_json = execute_v2_command(V2Command::Log {
            ckpt_root,
            run: "run_log".to_string(),
            branch: "main".to_string(),
            limit: 3,
            json: true,
        })
        .unwrap();
        assert!(log_json.contains("\"format\":\"epwal_v2\""));
        assert!(log_json.contains("\"total_records\":5"));
        assert!(log_json.contains("\"step\":2"));
        assert!(log_json.contains("\"step\":4"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
