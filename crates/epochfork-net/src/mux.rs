//! Credit-based per-stream flow control and bounded local LRU shard cache.

use std::collections::{HashMap, VecDeque};
use std::fs;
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
        let avail = self.available(stream_id);
        if avail < bytes {
            return false;
        }
        self.credits.insert(stream_id, avail - bytes);
        true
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
        fs::create_dir_all(root.join("shards"))?;
        fs::create_dir_all(root.join("views"))?;
        let mut cache = Self {
            root,
            max_bytes: max_bytes.max(1024 * 1024),
            total_bytes: 0,
            order: VecDeque::new(),
            sizes: HashMap::new(),
        };
        if let Ok(rd) = fs::read_dir(cache.root.join("shards")) {
            for ent in rd.flatten() {
                if let Ok(meta) = ent.metadata() {
                    if meta.is_file() {
                        if let Some(stem) = ent.path().file_stem().and_then(|s| s.to_str()) {
                            let sz = meta.len();
                            cache.sizes.insert(stem.to_string(), sz);
                            cache.order.push_back(stem.to_string());
                            cache.total_bytes = cache.total_bytes.saturating_add(sz);
                        }
                    }
                }
            }
        }
        cache.evict_if_needed();
        Ok(cache)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn shard_path(&self, shard_id: &str) -> PathBuf {
        self.root.join("shards").join(format!("{shard_id}.epfk"))
    }

    pub fn touch(&mut self, shard_id: &str, bytes: u64) {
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

    fn evict_if_needed(&mut self) {
        while self.total_bytes > self.max_bytes && self.order.len() > 1 {
            if let Some(oldest) = self.order.pop_front() {
                if let Some(sz) = self.sizes.remove(&oldest) {
                    self.total_bytes = self.total_bytes.saturating_sub(sz);
                }
                let _ = fs::remove_file(self.shard_path(&oldest));
            }
        }
    }
}
