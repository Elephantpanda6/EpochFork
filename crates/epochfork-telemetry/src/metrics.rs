//! Lock-free atomic metrics primitives (`Counter`, `Gauge`, fixed-bucket `Histogram`),
//! thread-safe `MetricsRegistry`, pre-registered EpochFork standard metrics, and
//! Prometheus text exposition format 0.0.4 renderer.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use epochfork_core::debug::{check_invariant, record_event};

use crate::TelemetryError;

/// Lock-free monotonic unsigned 64-bit counter.
#[derive(Debug, Default)]
pub struct Counter {
    value: AtomicU64,
}

impl Counter {
    pub fn new() -> Self {
        Self {
            value: AtomicU64::new(0),
        }
    }

    pub fn with_value(initial: u64) -> Self {
        Self {
            value: AtomicU64::new(initial),
        }
    }

    /// Increments the counter by 1 and returns the updated value.
    pub fn inc(&self) -> u64 {
        self.inc_by(1)
    }

    /// Increments the counter by `delta` and returns the updated value.
    pub fn inc_by(&self, delta: u64) -> u64 {
        self.value.fetch_add(delta, Ordering::Relaxed).wrapping_add(delta)
    }

    /// Reads the current counter value.
    pub fn get(&self) -> u64 {
        self.value.load(Ordering::Relaxed)
    }

    /// Resets the counter to zero.
    pub fn reset(&self) {
        self.value.store(0, Ordering::Relaxed);
    }
}

/// Lock-free signed 64-bit gauge.
#[derive(Debug, Default)]
pub struct Gauge {
    value: AtomicI64,
}

impl Gauge {
    pub fn new() -> Self {
        Self {
            value: AtomicI64::new(0),
        }
    }

    pub fn with_value(initial: i64) -> Self {
        Self {
            value: AtomicI64::new(initial),
        }
    }

    /// Sets the gauge to `value`.
    pub fn set(&self, value: i64) {
        self.value.store(value, Ordering::Relaxed);
    }

    /// Increments the gauge by 1 and returns the updated value.
    pub fn inc(&self) -> i64 {
        self.add(1)
    }

    /// Decrements the gauge by 1 and returns the updated value.
    pub fn dec(&self) -> i64 {
        self.sub(1)
    }

    /// Adds `delta` to the gauge and returns the updated value.
    pub fn add(&self, delta: i64) -> i64 {
        self.value.fetch_add(delta, Ordering::Relaxed).wrapping_add(delta)
    }

    /// Subtracts `delta` from the gauge and returns the updated value.
    pub fn sub(&self, delta: i64) -> i64 {
        self.value.fetch_sub(delta, Ordering::Relaxed).wrapping_sub(delta)
    }

    /// Reads the current gauge value.
    pub fn get(&self) -> i64 {
        self.value.load(Ordering::Relaxed)
    }
}

/// Point-in-time snapshot of a fixed-bucket `Histogram`.
#[derive(Debug, Clone, PartialEq)]
pub struct HistogramSnapshot {
    /// Strictly increasing finite upper bounds.
    pub bounds: Vec<f64>,
    /// Non-cumulative per-bucket counts (length = `bounds.len() + 1`, last slot is `> last_bound`).
    pub bucket_counts: Vec<u64>,
    /// Cumulative bucket counts corresponding to `bounds` (length = `bounds.len()`).
    pub cumulative_counts: Vec<u64>,
    /// Total observation count (matches `+Inf` cumulative bucket).
    pub count: u64,
    /// Sum of all observed values.
    pub sum: f64,
}

/// Lock-free fixed-bucket histogram with configurable upper bounds, atomic bucket counts,
/// and lock-free CAS `f64` sum tracking.
#[derive(Debug)]
pub struct Histogram {
    bounds: Vec<f64>,
    /// Length = `bounds.len() + 1`; index `i` holds observations in `(bounds[i-1], bounds[i]]`,
    /// and index `bounds.len()` holds observations `> bounds[bounds.len() - 1]`.
    buckets: Vec<AtomicU64>,
    count: AtomicU64,
    sum_bits: AtomicU64,
}

impl Histogram {
    /// Creates a new histogram with strictly increasing finite upper `bounds`.
    pub fn new(bounds: Vec<f64>) -> Result<Self, TelemetryError> {
        validate_histogram_bounds(&bounds)?;
        let bucket_len = bounds.len() + 1;
        let mut buckets = Vec::with_capacity(bucket_len);
        for _ in 0..bucket_len {
            buckets.push(AtomicU64::new(0));
        }
        Ok(Self {
            bounds,
            buckets,
            count: AtomicU64::new(0),
            sum_bits: AtomicU64::new(0.0f64.to_bits()),
        })
    }

    /// Default millisecond latency buckets (`0.5ms` to `5000ms`).
    pub fn default_latency_ms_bounds() -> Vec<f64> {
        vec![
            0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 5000.0,
        ]
    }

    /// Default microsecond latency buckets (`5us` to `10000us`).
    pub fn default_latency_us_bounds() -> Vec<f64> {
        vec![
            5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10_000.0,
        ]
    }

    /// Default compression ratio buckets (`1.0x` to `16.0x`).
    pub fn default_ratio_bounds() -> Vec<f64> {
        vec![1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
    }

    /// Returns the configured finite upper bounds.
    pub fn bounds(&self) -> &[f64] {
        &self.bounds
    }

    /// Records a single observation in lock-free fashion. Non-finite values (`NaN`, `±Inf`)
    /// are rejected to preserve sum and bucket invariants.
    pub fn observe(&self, value: f64) {
        if !value.is_finite() {
            let _ = check_invariant(
                "telemetry",
                false,
                "attempted to observe non-finite value into histogram",
            );
            return;
        }
        let idx = self.bucket_index(value);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        atomic_f64_add(&self.sum_bits, value);
    }

    /// Returns total observation count.
    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    /// Returns sum of all observed values.
    pub fn sum(&self) -> f64 {
        f64::from_bits(self.sum_bits.load(Ordering::Relaxed))
    }

    /// Captures a consistent snapshot where cumulative bucket counts are strictly monotonic
    /// and `count` matches the `+Inf` bucket total.
    pub fn snapshot(&self) -> HistogramSnapshot {
        let mut bucket_counts = Vec::with_capacity(self.buckets.len());
        for b in &self.buckets {
            bucket_counts.push(b.load(Ordering::Relaxed));
        }

        let mut cumulative_counts = Vec::with_capacity(self.bounds.len());
        let mut running: u64 = 0;
        for (i, &c) in bucket_counts.iter().enumerate() {
            running = running.saturating_add(c);
            if i < self.bounds.len() {
                cumulative_counts.push(running);
            }
        }
        let sum = self.sum();
        HistogramSnapshot {
            bounds: self.bounds.clone(),
            bucket_counts,
            cumulative_counts,
            count: running,
            sum,
        }
    }

    fn bucket_index(&self, value: f64) -> usize {
        for (i, &upper) in self.bounds.iter().enumerate() {
            if value <= upper {
                return i;
            }
        }
        self.bounds.len()
    }
}

fn atomic_f64_add(target: &AtomicU64, delta: f64) {
    let mut current = target.load(Ordering::Relaxed);
    loop {
        let next = (f64::from_bits(current) + delta).to_bits();
        match target.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => current = actual,
        }
    }
}

fn validate_histogram_bounds(bounds: &[f64]) -> Result<(), TelemetryError> {
    if bounds.is_empty() {
        let _ = check_invariant("telemetry", false, "histogram bounds must not be empty");
        return Err(TelemetryError::Metric(
            "histogram bounds must not be empty".to_string(),
        ));
    }
    let mut prev = f64::NEG_INFINITY;
    for &b in bounds {
        if !b.is_finite() {
            let _ = check_invariant("telemetry", false, "histogram bound must be finite");
            return Err(TelemetryError::Metric(format!(
                "histogram bound must be finite, got {b}"
            )));
        }
        if b <= prev {
            let _ = check_invariant(
                "telemetry",
                false,
                "histogram bounds must be strictly increasing",
            );
            return Err(TelemetryError::Metric(format!(
                "histogram bounds must be strictly increasing: {b} <= {prev}"
            )));
        }
        prev = b;
    }
    Ok(())
}

/// Prometheus/OTLP metric family kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    Counter,
    Gauge,
    Histogram,
}

impl MetricKind {
    pub fn prometheus_type(self) -> &'static str {
        match self {
            Self::Counter => "counter",
            Self::Gauge => "gauge",
            Self::Histogram => "histogram",
        }
    }
}

type LabelSet = Vec<(String, String)>;

enum MetricFamilySeries {
    Counter(BTreeMap<LabelSet, Arc<Counter>>),
    Gauge(BTreeMap<LabelSet, Arc<Gauge>>),
    Histogram(BTreeMap<LabelSet, Arc<Histogram>>),
}

struct MetricFamily {
    help: String,
    series: MetricFamilySeries,
}

impl MetricFamily {
    fn kind(&self) -> MetricKind {
        match &self.series {
            MetricFamilySeries::Counter(_) => MetricKind::Counter,
            MetricFamilySeries::Gauge(_) => MetricKind::Gauge,
            MetricFamilySeries::Histogram(_) => MetricKind::Histogram,
        }
    }
}

/// Snapshot of a single counter family across all label sets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CounterFamilySnapshot {
    pub name: String,
    pub help: String,
    pub series: Vec<(Vec<(String, String)>, u64)>,
}

/// Snapshot of a single gauge family across all label sets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaugeFamilySnapshot {
    pub name: String,
    pub help: String,
    pub series: Vec<(Vec<(String, String)>, i64)>,
}

/// Snapshot of a single histogram family across all label sets.
#[derive(Debug, Clone, PartialEq)]
pub struct HistogramFamilySnapshot {
    pub name: String,
    pub help: String,
    pub series: Vec<(Vec<(String, String)>, HistogramSnapshot)>,
}

/// Point-in-time snapshot of all metrics in a `MetricsRegistry`.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricsSnapshot {
    pub counters: Vec<CounterFamilySnapshot>,
    pub gauges: Vec<GaugeFamilySnapshot>,
    pub histograms: Vec<HistogramFamilySnapshot>,
}

struct StandardHandles {
    tokens_per_sec: Arc<Gauge>,
    packing_density_pct: Arc<Gauge>,
    ckpt_stall_ms: Arc<Histogram>,
    ckpt_compression_ratio: Arc<Histogram>,
    wal_append_us: Arc<Histogram>,
    hub_bytes_tx: Arc<Counter>,
    hub_bytes_rx: Arc<Counter>,
    watchdog_alerts_total: Arc<Counter>,
}

/// Thread-safe registry of named atomic counters, gauges, and histograms with label pairs
/// and pre-registered EpochFork standard metrics.
pub struct MetricsRegistry {
    families: RwLock<BTreeMap<String, MetricFamily>>,
    standard: StandardHandles,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsRegistry {
    /// Creates a new `MetricsRegistry` with all 8 standard EpochFork metrics pre-registered.
    pub fn new() -> Self {
        let mut families = BTreeMap::new();

        let tokens_per_sec = Arc::new(Gauge::new());
        let packing_density_pct = Arc::new(Gauge::new());
        let ckpt_stall_ms = Arc::new(
            Histogram::new(Histogram::default_latency_ms_bounds())
                .expect("default latency ms bounds are valid"),
        );
        let ckpt_compression_ratio = Arc::new(
            Histogram::new(Histogram::default_ratio_bounds())
                .expect("default ratio bounds are valid"),
        );
        let wal_append_us = Arc::new(
            Histogram::new(Histogram::default_latency_us_bounds())
                .expect("default latency us bounds are valid"),
        );
        let hub_bytes_tx = Arc::new(Counter::new());
        let hub_bytes_rx = Arc::new(Counter::new());
        let watchdog_alerts_total = Arc::new(Counter::new());

        insert_pre_registered_gauge(
            &mut families,
            "tokens_per_sec",
            "Current training throughput in tokens per second",
            Arc::clone(&tokens_per_sec),
        );
        insert_pre_registered_gauge(
            &mut families,
            "packing_density_pct",
            "Sequence packing density percentage (0-100)",
            Arc::clone(&packing_density_pct),
        );
        insert_pre_registered_histogram(
            &mut families,
            "ckpt_stall_ms",
            "Checkpoint stall duration in milliseconds",
            Arc::clone(&ckpt_stall_ms),
        );
        insert_pre_registered_histogram(
            &mut families,
            "ckpt_compression_ratio",
            "Checkpoint compression ratio (raw bytes / compressed bytes)",
            Arc::clone(&ckpt_compression_ratio),
        );
        insert_pre_registered_histogram(
            &mut families,
            "wal_append_us",
            "Lineage WAL append latency in microseconds",
            Arc::clone(&wal_append_us),
        );
        insert_pre_registered_counter(
            &mut families,
            "hub_bytes_tx",
            "Total bytes transmitted by EpochFork Hub",
            Arc::clone(&hub_bytes_tx),
        );
        insert_pre_registered_counter(
            &mut families,
            "hub_bytes_rx",
            "Total bytes received by EpochFork Hub",
            Arc::clone(&hub_bytes_rx),
        );
        insert_pre_registered_counter(
            &mut families,
            "watchdog_alerts_total",
            "Total watchdog alerts emitted",
            Arc::clone(&watchdog_alerts_total),
        );

        Self {
            families: RwLock::new(families),
            standard: StandardHandles {
                tokens_per_sec,
                packing_density_pct,
                ckpt_stall_ms,
                ckpt_compression_ratio,
                wal_append_us,
                hub_bytes_tx,
                hub_bytes_rx,
                watchdog_alerts_total,
            },
        }
    }

    // ---- Pre-registered standard EpochFork metric helpers ----

    /// Pre-registered `tokens_per_sec` gauge.
    pub fn tokens_per_sec(&self) -> Arc<Gauge> {
        Arc::clone(&self.standard.tokens_per_sec)
    }

    /// Pre-registered `packing_density_pct` gauge.
    pub fn packing_density_pct(&self) -> Arc<Gauge> {
        Arc::clone(&self.standard.packing_density_pct)
    }

    /// Pre-registered `ckpt_stall_ms` histogram.
    pub fn ckpt_stall_ms(&self) -> Arc<Histogram> {
        Arc::clone(&self.standard.ckpt_stall_ms)
    }

    /// Pre-registered `ckpt_compression_ratio` histogram.
    pub fn ckpt_compression_ratio(&self) -> Arc<Histogram> {
        Arc::clone(&self.standard.ckpt_compression_ratio)
    }

    /// Pre-registered `wal_append_us` histogram.
    pub fn wal_append_us(&self) -> Arc<Histogram> {
        Arc::clone(&self.standard.wal_append_us)
    }

    /// Pre-registered `hub_bytes_tx` counter.
    pub fn hub_bytes_tx(&self) -> Arc<Counter> {
        Arc::clone(&self.standard.hub_bytes_tx)
    }

    /// Pre-registered `hub_bytes_rx` counter.
    pub fn hub_bytes_rx(&self) -> Arc<Counter> {
        Arc::clone(&self.standard.hub_bytes_rx)
    }

    /// Pre-registered `watchdog_alerts_total` counter.
    pub fn watchdog_alerts_total(&self) -> Arc<Counter> {
        Arc::clone(&self.standard.watchdog_alerts_total)
    }

    // ---- General registration & lookup ----

    /// Gets or registers a named `Counter` series with custom help text and label pairs.
    pub fn register_counter(
        &self,
        name: &str,
        help: &str,
        labels: &[(&str, &str)],
    ) -> Result<Arc<Counter>, TelemetryError> {
        validate_metric_name(name)?;
        let label_set = canonicalize_labels(labels, false)?;

        {
            let guard = self.families.read().unwrap_or_else(|e| e.into_inner());
            if let Some(family) = guard.get(name) {
                match &family.series {
                    MetricFamilySeries::Counter(map) => {
                        if let Some(existing) = map.get(&label_set) {
                            return Ok(Arc::clone(existing));
                        }
                    }
                    _ => {
                        return Err(TelemetryError::Metric(format!(
                            "metric '{name}' already registered as {:?}",
                            family.kind()
                        )));
                    }
                }
            }
        }

        let mut guard = self.families.write().unwrap_or_else(|e| e.into_inner());
        let family = guard.entry(name.to_string()).or_insert_with(|| MetricFamily {
            help: help.to_string(),
            series: MetricFamilySeries::Counter(BTreeMap::new()),
        });
        let existing_kind = family.kind();
        match &mut family.series {
            MetricFamilySeries::Counter(map) => {
                let handle = map
                    .entry(label_set)
                    .or_insert_with(|| Arc::new(Counter::new()));
                Ok(Arc::clone(handle))
            }
            _ => {
                let msg = format!(
                    "metric '{name}' already registered as {:?}",
                    existing_kind
                );
                record_event("telemetry", "register_counter", &msg, false);
                Err(TelemetryError::Metric(msg))
            }
        }
    }

    /// Gets or registers a named `Counter` series using a default help string if new.
    pub fn counter(
        &self,
        name: &str,
        labels: &[(&str, &str)],
    ) -> Result<Arc<Counter>, TelemetryError> {
        self.register_counter(name, &format!("Counter metric {name}"), labels)
    }

    /// Gets or registers a named `Gauge` series with custom help text and label pairs.
    pub fn register_gauge(
        &self,
        name: &str,
        help: &str,
        labels: &[(&str, &str)],
    ) -> Result<Arc<Gauge>, TelemetryError> {
        validate_metric_name(name)?;
        let label_set = canonicalize_labels(labels, false)?;

        {
            let guard = self.families.read().unwrap_or_else(|e| e.into_inner());
            if let Some(family) = guard.get(name) {
                match &family.series {
                    MetricFamilySeries::Gauge(map) => {
                        if let Some(existing) = map.get(&label_set) {
                            return Ok(Arc::clone(existing));
                        }
                    }
                    _ => {
                        return Err(TelemetryError::Metric(format!(
                            "metric '{name}' already registered as {:?}",
                            family.kind()
                        )));
                    }
                }
            }
        }

        let mut guard = self.families.write().unwrap_or_else(|e| e.into_inner());
        let family = guard.entry(name.to_string()).or_insert_with(|| MetricFamily {
            help: help.to_string(),
            series: MetricFamilySeries::Gauge(BTreeMap::new()),
        });
        let existing_kind = family.kind();
        match &mut family.series {
            MetricFamilySeries::Gauge(map) => {
                let handle = map.entry(label_set).or_insert_with(|| Arc::new(Gauge::new()));
                Ok(Arc::clone(handle))
            }
            _ => {
                let msg = format!(
                    "metric '{name}' already registered as {:?}",
                    existing_kind
                );
                record_event("telemetry", "register_gauge", &msg, false);
                Err(TelemetryError::Metric(msg))
            }
        }
    }

    /// Gets or registers a named `Gauge` series using a default help string if new.
    pub fn gauge(
        &self,
        name: &str,
        labels: &[(&str, &str)],
    ) -> Result<Arc<Gauge>, TelemetryError> {
        self.register_gauge(name, &format!("Gauge metric {name}"), labels)
    }

    /// Gets or registers a named `Histogram` series with custom help text, label pairs,
    /// and strictly increasing finite bucket upper bounds.
    pub fn register_histogram(
        &self,
        name: &str,
        help: &str,
        labels: &[(&str, &str)],
        bounds: Vec<f64>,
    ) -> Result<Arc<Histogram>, TelemetryError> {
        validate_metric_name(name)?;
        validate_histogram_bounds(&bounds)?;
        let label_set = canonicalize_labels(labels, true)?;

        {
            let guard = self.families.read().unwrap_or_else(|e| e.into_inner());
            if let Some(family) = guard.get(name) {
                match &family.series {
                    MetricFamilySeries::Histogram(map) => {
                        if let Some(existing) = map.get(&label_set) {
                            if existing.bounds() != bounds.as_slice() {
                                return Err(TelemetryError::Metric(format!(
                                    "histogram '{name}' already registered with different bucket bounds"
                                )));
                            }
                            return Ok(Arc::clone(existing));
                        }
                    }
                    _ => {
                        return Err(TelemetryError::Metric(format!(
                            "metric '{name}' already registered as {:?}",
                            family.kind()
                        )));
                    }
                }
            }
        }

        let mut guard = self.families.write().unwrap_or_else(|e| e.into_inner());
        let family = guard.entry(name.to_string()).or_insert_with(|| MetricFamily {
            help: help.to_string(),
            series: MetricFamilySeries::Histogram(BTreeMap::new()),
        });
        let existing_kind = family.kind();
        match &mut family.series {
            MetricFamilySeries::Histogram(map) => {
                if let Some(existing) = map.get(&label_set) {
                    if existing.bounds() != bounds.as_slice() {
                        return Err(TelemetryError::Metric(format!(
                            "histogram '{name}' already registered with different bucket bounds"
                        )));
                    }
                    return Ok(Arc::clone(existing));
                }
                let hist = Arc::new(Histogram::new(bounds)?);
                map.insert(label_set, Arc::clone(&hist));
                Ok(hist)
            }
            _ => {
                let msg = format!(
                    "metric '{name}' already registered as {:?}",
                    existing_kind
                );
                record_event("telemetry", "register_histogram", &msg, false);
                Err(TelemetryError::Metric(msg))
            }
        }
    }

    /// Gets or registers a named `Histogram` series using a default help string if new.
    pub fn histogram(
        &self,
        name: &str,
        labels: &[(&str, &str)],
        bounds: Vec<f64>,
    ) -> Result<Arc<Histogram>, TelemetryError> {
        self.register_histogram(name, &format!("Histogram metric {name}"), labels, bounds)
    }

    /// Captures a structured snapshot of every metric family in deterministic name order.
    pub fn snapshot(&self) -> MetricsSnapshot {
        let guard = self.families.read().unwrap_or_else(|e| e.into_inner());
        let mut counters = Vec::new();
        let mut gauges = Vec::new();
        let mut histograms = Vec::new();

        for (name, family) in guard.iter() {
            match &family.series {
                MetricFamilySeries::Counter(map) => {
                    let series = map
                        .iter()
                        .map(|(labels, c)| (labels.clone(), c.get()))
                        .collect();
                    counters.push(CounterFamilySnapshot {
                        name: name.clone(),
                        help: family.help.clone(),
                        series,
                    });
                }
                MetricFamilySeries::Gauge(map) => {
                    let series = map
                        .iter()
                        .map(|(labels, g)| (labels.clone(), g.get()))
                        .collect();
                    gauges.push(GaugeFamilySnapshot {
                        name: name.clone(),
                        help: family.help.clone(),
                        series,
                    });
                }
                MetricFamilySeries::Histogram(map) => {
                    let series = map
                        .iter()
                        .map(|(labels, h)| (labels.clone(), h.snapshot()))
                        .collect();
                    histograms.push(HistogramFamilySnapshot {
                        name: name.clone(),
                        help: family.help.clone(),
                        series,
                    });
                }
            }
        }

        MetricsSnapshot {
            counters,
            gauges,
            histograms,
        }
    }

    /// Renders all registered metrics in valid Prometheus text exposition format 0.0.4
    /// with `# HELP`, `# TYPE`, and escaped label values.
    pub fn render_prometheus_text(&self) -> String {
        let guard = self.families.read().unwrap_or_else(|e| e.into_inner());
        let mut out = String::with_capacity(2048);

        for (name, family) in guard.iter() {
            let _ = writeln!(out, "# HELP {name} {}", escape_prom_help(&family.help));
            let _ = writeln!(out, "# TYPE {name} {}", family.kind().prometheus_type());

            match &family.series {
                MetricFamilySeries::Counter(map) => {
                    for (labels, counter) in map {
                        out.push_str(name);
                        write_prom_labels(&mut out, labels, None);
                        let _ = writeln!(out, " {}", counter.get());
                    }
                }
                MetricFamilySeries::Gauge(map) => {
                    for (labels, gauge) in map {
                        out.push_str(name);
                        write_prom_labels(&mut out, labels, None);
                        let _ = writeln!(out, " {}", gauge.get());
                    }
                }
                MetricFamilySeries::Histogram(map) => {
                    for (labels, histogram) in map {
                        let snap = histogram.snapshot();
                        for (bound, cum) in snap.bounds.iter().zip(snap.cumulative_counts.iter()) {
                            let bound_str = format_prom_f64(*bound);
                            out.push_str(name);
                            out.push_str("_bucket");
                            write_prom_labels(&mut out, labels, Some(("le", bound_str.as_str())));
                            let _ = writeln!(out, " {cum}");
                        }
                        out.push_str(name);
                        out.push_str("_bucket");
                        write_prom_labels(&mut out, labels, Some(("le", "+Inf")));
                        let _ = writeln!(out, " {}", snap.count);

                        out.push_str(name);
                        out.push_str("_sum");
                        write_prom_labels(&mut out, labels, None);
                        let _ = writeln!(out, " {}", format_prom_f64(snap.sum));

                        out.push_str(name);
                        out.push_str("_count");
                        write_prom_labels(&mut out, labels, None);
                        let _ = writeln!(out, " {}", snap.count);
                    }
                }
            }
        }

        out
    }
}

fn insert_pre_registered_counter(
    families: &mut BTreeMap<String, MetricFamily>,
    name: &str,
    help: &str,
    handle: Arc<Counter>,
) {
    let mut map = BTreeMap::new();
    map.insert(Vec::new(), handle);
    families.insert(
        name.to_string(),
        MetricFamily {
            help: help.to_string(),
            series: MetricFamilySeries::Counter(map),
        },
    );
}

fn insert_pre_registered_gauge(
    families: &mut BTreeMap<String, MetricFamily>,
    name: &str,
    help: &str,
    handle: Arc<Gauge>,
) {
    let mut map = BTreeMap::new();
    map.insert(Vec::new(), handle);
    families.insert(
        name.to_string(),
        MetricFamily {
            help: help.to_string(),
            series: MetricFamilySeries::Gauge(map),
        },
    );
}

fn insert_pre_registered_histogram(
    families: &mut BTreeMap<String, MetricFamily>,
    name: &str,
    help: &str,
    handle: Arc<Histogram>,
) {
    let mut map = BTreeMap::new();
    map.insert(Vec::new(), handle);
    families.insert(
        name.to_string(),
        MetricFamily {
            help: help.to_string(),
            series: MetricFamilySeries::Histogram(map),
        },
    );
}

fn validate_metric_name(name: &str) -> Result<(), TelemetryError> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(TelemetryError::Metric(
            "metric name must not be empty".to_string(),
        ));
    };
    if !(first.is_ascii_alphabetic() || first == '_' || first == ':') {
        return Err(TelemetryError::Metric(format!(
            "invalid Prometheus metric name '{name}'"
        )));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':') {
        return Err(TelemetryError::Metric(format!(
            "invalid Prometheus metric name '{name}'"
        )));
    }
    Ok(())
}

fn validate_label_name(name: &str, disallow_le: bool) -> Result<(), TelemetryError> {
    if disallow_le && name == "le" {
        return Err(TelemetryError::Metric(
            "label 'le' is reserved for histogram buckets".to_string(),
        ));
    }
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(TelemetryError::Metric(
            "label name must not be empty".to_string(),
        ));
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(TelemetryError::Metric(format!(
            "invalid Prometheus label name '{name}'"
        )));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(TelemetryError::Metric(format!(
            "invalid Prometheus label name '{name}'"
        )));
    }
    Ok(())
}

fn canonicalize_labels(
    labels: &[(&str, &str)],
    disallow_le: bool,
) -> Result<LabelSet, TelemetryError> {
    let mut out = Vec::with_capacity(labels.len());
    for &(k, v) in labels {
        validate_label_name(k, disallow_le)?;
        out.push((k.to_string(), v.to_string()));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    for w in out.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(TelemetryError::Metric(format!(
                "duplicate label key '{}'",
                w[0].0
            )));
        }
    }
    Ok(out)
}

fn escape_prom_help(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

fn escape_prom_label_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

fn write_prom_labels(out: &mut String, labels: &[(String, String)], extra: Option<(&str, &str)>) {
    if labels.is_empty() && extra.is_none() {
        return;
    }
    out.push('{');
    let mut first = true;
    for (k, v) in labels {
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(k);
        out.push_str("=\"");
        out.push_str(&escape_prom_label_value(v));
        out.push('"');
    }
    if let Some((k, v)) = extra {
        if !first {
            out.push(',');
        }
        out.push_str(k);
        out.push_str("=\"");
        out.push_str(&escape_prom_label_value(v));
        out.push('"');
    }
    out.push('}');
}

fn format_prom_f64(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            "+Inf".to_string()
        } else {
            "-Inf".to_string()
        }
    } else if value == 0.0 {
        "0".to_string()
    } else {
        format!("{value}")
    }
}
