//! Credit-based per-stream flow control and bounded local LRU shard cache.

use epochfork_core::{validate_shard_id, PathSafetyError};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Grace period before an orphaned `.tmp` file in the shard cache may be reaped
/// so concurrent DDP ranks sharing a cache directory never delete each other's live downloads.
const STALE_TMP_AGE: Duration = Duration::from_secs(300);

/// Credit-based per-stream flow controller preventing unbounded memory growth.
#[derive(Debug, Default)]
pub struct CreditWindow {
    credits: HashMap<u32, u64>,
}

impl CreditWindow {
    pub fn new() -> Self {
        Self {
            credits: HashMap::new(),
        }
    }

    pub fn grant(&mut self, stream_id: u32, add_bytes: u64) -> u64 {
        let entry = self.credits.entry(stream_id).or_insert(0);
        *entry = entry.saturating_add(add_bytes);
        *entry
    }

    pub fn available(&self, stream_id: u32) -> u64 {
        self.credits.get(&stream_id).copied().unwrap_or(0)
    }

    pub fn try_consume(&mut self, stream_id: u32, bytes: u64) -> bool {
        let Some(avail) = self.credits.get_mut(&stream_id) else {
            return false;
        };
        if *avail < bytes {
            return false;
        }
        *avail -= bytes;
        true
    }

    pub fn remove(&mut self, stream_id: u32) -> Option<u64> {
        self.credits.remove(&stream_id)
    }

    pub fn tracked_streams(&self) -> usize {
        self.credits.len()
    }
}

/// Bounded local LRU cache for streamed `.epfk` shard files (e.g., `/content/epochfork_cache` on Colab).
pub struct LocalLruCache {
    root: PathBuf,
    max_bytes: u64,
    total_bytes: u64,
    order: VecDeque<String>,
    sizes: HashMap<String, u64>,
    pinned: HashSet<String>,
}

impl LocalLruCache {
    pub fn open(root: impl AsRef<Path>, max_bytes: u64) -> std::io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        let shards_dir = root.join("shards");
        fs::create_dir_all(&shards_dir)?;
        fs::create_dir_all(root.join("views"))?;
        let mut cache = Self {
            root,
            max_bytes: max_bytes.max(1),
            total_bytes: 0,
            order: VecDeque::new(),
            sizes: HashMap::new(),
            pinned: HashSet::new(),
        };
        let now = SystemTime::now();
        let mut discovered: Vec<(SystemTime, String, u64)> = Vec::new();
        for ent in fs::read_dir(&shards_dir)? {
            let ent = ent?;
            let path = ent.path();
            let meta = match ent.metadata() {
                Ok(m) => m,
                Err(e) if e.kind() == ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if !meta.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // Purge stale temporary files while preserving fresh live downloads from sibling PIDs
            // (`.shard.<other_pid>.<seq>.tmp`) so concurrent DDP ranks sharing a cache dir never
            // delete each other's in-flight temp files (BUG-19).
            if fname.ends_with(".epfk.tmp") || (fname.starts_with('.') && fname.ends_with(".tmp")) {
                let is_old = meta
                    .modified()
                    .ok()
                    .and_then(|m| now.duration_since(m).ok())
                    .map_or(false, |age| age >= STALE_TMP_AGE);
                let is_sibling_live = !is_old
                    && fname
                        .split('.')
                        .skip_while(|seg| *seg != "shard")
                        .nth(1)
                        .and_then(|pid_s| pid_s.parse::<u32>().ok())
                        .map_or(false, |pid| pid != std::process::id());
                if !is_sibling_live {
                    let _ = fs::remove_file(&path);
                }
                continue;
            }
            // Only index files whose extension is exactly "epfk" and whose stem is a valid shard ID
            if path.extension().and_then(|s| s.to_str()) != Some("epfk") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if validate_shard_id(stem).is_err() || fname != format!("{stem}.epfk") {
                continue;
            }
            let sz = meta.len();
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            discovered.push((mtime, stem.to_string(), sz));
        }
        // Sort by ascending mtime so oldest shards are evicted first (true LRU across reopens).
        discovered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, stem, sz) in discovered {
            if let Some(prev) = cache.sizes.insert(stem.clone(), sz) {
                cache.total_bytes = cache.total_bytes.saturating_sub(prev);
                cache.order.retain(|s| s != &stem);
            }
            cache.order.push_back(stem);
            cache.total_bytes = cache.total_bytes.saturating_add(sz);
        }
        cache.evict_if_needed();
        Ok(cache)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    pub fn shard_path(&self, shard_id: &str) -> Result<PathBuf, PathSafetyError> {
        let valid = validate_shard_id(shard_id)?;
        Ok(self.root.join("shards").join(format!("{valid}.epfk")))
    }

    /// Pins a set of shard IDs (e.g. all shards of an active view being synced) so LRU eviction
    /// cannot self-evict earlier shards of the same view (BUG-19).
    pub fn pin_shards<'a>(&mut self, ids: impl IntoIterator<Item = &'a str>) {
        for id in ids {
            if validate_shard_id(id).is_ok() {
                self.pinned.insert(id.to_string());
            }
        }
    }

    pub fn unpin_all(&mut self) {
        self.pinned.clear();
    }

    pub fn touch(&mut self, shard_id: &str, bytes: u64) {
        if validate_shard_id(shard_id).is_err() {
            return;
        }
        if let Some(prev) = self.sizes.insert(shard_id.to_string(), bytes) {
            self.total_bytes = self.total_bytes.saturating_sub(prev);
            self.order.retain(|s| s != shard_id);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.order.push_back(shard_id.to_string());
        self.evict_if_needed();
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn tracked_count(&self) -> usize {
        self.sizes.len()
    }

    fn evict_if_needed(&mut self) {
        let mut retained = VecDeque::new();
        while self.total_bytes > self.max_bytes && self.order.len() > 1 {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if self.pinned.contains(&oldest) {
                retained.push_back(oldest);
                continue;
            }
            let remove_res = match self.shard_path(&oldest) {
                Ok(path) => fs::remove_file(path),
                Err(_) => {
                    if let Some(sz) = self.sizes.remove(&oldest) {
                        self.total_bytes = self.total_bytes.saturating_sub(sz);
                    }
                    continue;
                }
            };
            match remove_res {
                Ok(()) => {
                    if let Some(sz) = self.sizes.remove(&oldest) {
                        self.total_bytes = self.total_bytes.saturating_sub(sz);
                    }
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    if let Some(sz) = self.sizes.remove(&oldest) {
                        self.total_bytes = self.total_bytes.saturating_sub(sz);
                    }
                }
                Err(_) => {
                    // File is locked or cannot be unlinked right now; preserve tracking & total_bytes
                    retained.push_back(oldest);
                }
            }
        }
        while let Some(id) = retained.pop_back() {
            self.order.push_front(id);
        }
    }
}
