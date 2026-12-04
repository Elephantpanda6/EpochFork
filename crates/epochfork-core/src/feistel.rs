//! O(1)-memory, O(1)-seek bijective BLAKE3-Feistel permutation over `[0, n)`.
//! Guarantees zero duplicate and zero skipped documents across arbitrary elastic
//! `world_size`, `rank`, and `batch_size` resumptions.

use blake3::Hasher;

#[derive(Debug, Clone)]
pub struct FeistelPermutation {
    n: u64,
    half_bits: u32,
    half_mask: u64,
    round_keys: [[u8; 32]; 4],
}

impl FeistelPermutation {
    /// Creates a deterministic bijective permutation over `[0, n)` keyed by
    /// `(view_hash, epoch, seed)`.
    pub fn new(n: u64, view_hash: &[u8; 32], epoch: u32, seed: u64) -> Self {
        let half_bits = if n <= 1 {
            1
        } else {
            let bits = 64 - (n - 1).leading_zeros();
            bits.div_ceil(2).max(1)
        };
        let half_mask = (1u64 << half_bits) - 1;

        let mut round_keys = [[0u8; 32]; 4];
        for (round, rk) in round_keys.iter_mut().enumerate() {
            let mut h = Hasher::new();
            h.update(b"epochfork.feistel.v1");
            h.update(view_hash);
            h.update(&epoch.to_le_bytes());
            h.update(&seed.to_le_bytes());
            h.update(&[round as u8]);
            *rk = *h.finalize().as_bytes();
        }

        Self {
            n,
            half_bits,
            half_mask,
            round_keys,
        }
    }

    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline]
    fn round_fn(&self, round: usize, val: u64) -> u64 {
        let mut h = Hasher::new_keyed(&self.round_keys[round]);
        h.update(&val.to_le_bytes());
        let out = h.finalize();
        let bytes = out.as_bytes();
        u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) & self.half_mask
    }

    #[inline]
    fn forward_block(&self, x: u64) -> u64 {
        let mut l = x >> self.half_bits;
        let mut r = x & self.half_mask;
        for round in 0..4 {
            let f = self.round_fn(round, r);
            let next_l = r;
            let next_r = l ^ f;
            l = next_l;
            r = next_r;
        }
        (l << self.half_bits) | r
    }

    #[inline]
    fn inverse_block(&self, y: u64) -> u64 {
        let mut l = y >> self.half_bits;
        let mut r = y & self.half_mask;
        for round in (0..4).rev() {
            let f = self.round_fn(round, l);
            let prev_r = l;
            let prev_l = r ^ f;
            l = prev_l;
            r = prev_r;
        }
        (l << self.half_bits) | r
    }

    /// Maps logical position `idx` in `[0, n)` to physical document index in `[0, n)`.
    pub fn permute(&self, idx: u64) -> u64 {
        assert!(idx < self.n, "index {idx} out of bounds for n={}", self.n);
        if self.n <= 1 {
            return 0;
        }
        let mut x = idx;
        loop {
            x = self.forward_block(x);
            if x < self.n {
                return x;
            }
        }
    }

    /// Exact inverse: maps physical document index `phys_idx` back to logical epoch position.
    pub fn invert(&self, phys_idx: u64) -> u64 {
        assert!(
            phys_idx < self.n,
            "physical index {phys_idx} out of bounds for n={}",
            self.n
        );
        if self.n <= 1 {
            return 0;
        }
        let mut y = phys_idx;
        loop {
            y = self.inverse_block(y);
            if y < self.n {
                return y;
            }
        }
    }
}
