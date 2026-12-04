//! Credit-based per-stream flow control and bounded local LRU shard cache.

use epochfork_core::{validate_shard_id, PathSafetyError};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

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
}

impl LocalLruCache {
    pub fn open(root: impl AsRef<Path>, max_bytes: u64) -> std::io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        let shards_dir = root.join("shards");
        fs::create_dir_all(&shards_dir)?;
        fs::create_dir_all(root.join("views"))?;
        let mut cache = Self {
            root,
            max_bytes: max_bytes.max(1024 * 1024),
            total_bytes: 0,
            order: VecDeque::new(),
            sizes: HashMap::new(),
        };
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
            // Purge stale temporary shard download files
            if fname.ends_with(".epfk.tmp") || (fname.starts_with('.') && fname.ends_with(".tmp")) {
                let _ = fs::remove_file(&path);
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
            if let Some(prev) = cache.sizes.insert(stem.to_string(), sz) {
                cache.total_bytes = cache.total_bytes.saturating_sub(prev);
                cache.order.retain(|s| s != stem);
            }
            cache.order.push_back(stem.to_string());
            cache.total_bytes = cache.total_bytes.saturating_add(sz);
        }
        cache.evict_if_needed();
        Ok(cache)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn shard_path(&self, shard_id: &str) -> Result<PathBuf, PathSafetyError> {
        let valid = validate_shard_id(shard_id)?;
        Ok(self.root.join("shards").join(format!("{valid}.epfk")))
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
        let mut locked = VecDeque::new();
        while self.total_bytes > self.max_bytes && self.order.len() > 1 {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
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
                    locked.push_back(oldest);
                }
            }
        }
        while let Some(id) = locked.pop_back() {
            self.order.push_front(id);
        }
    }
}
