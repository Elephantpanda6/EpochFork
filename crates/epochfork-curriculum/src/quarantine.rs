//! Compact 64-bit Roaring-bitmap quarantine skip-set for zero-rewind document filtering.
//!
//! Supports both flat global document IDs (`u64` in `[0, 1 << 63)`) and domain-scoped
//! `(domain_id, local_doc_id)` keys packed into the high-bit namespace so neither
//! representation collides.

use roaring::RoaringTreemap;
use thiserror::Error;

/// High-bit namespace tag separating domain-scoped `(domain_id, local_doc_id)` keys
/// from flat global document IDs.
pub const DOMAIN_DOC_KEY_TAG: u64 = 1u64 << 63;

/// Maximum local document ID encodable in a domain-scoped quarantine key (47 bits,
/// ~140 trillion documents per domain).
pub const MAX_DOMAIN_LOCAL_DOC_ID: u64 = (1u64 << 47) - 1;

const QUARANTINE_HASH_DOMAIN: &[u8] = b"epochfork.quarantine.roaring.v1";

/// Errors produced when serializing or deserializing a [`QuarantineSkipSet`].
#[derive(Debug, Error)]
pub enum QuarantineError {
    #[error("quarantine bitmap I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("quarantine bitmap had {0} unexpected trailing bytes")]
    TrailingBytes(usize),

    #[error("local document id {local_doc_id} exceeds 47-bit domain-scoped key capacity")]
    LocalDocIdOutOfRange { local_doc_id: u64 },
}

/// Encodes a `(domain_id, local_doc_id)` pair into a domain-scoped `u64` quarantine key
/// disjoint from flat global doc IDs (`< 2^63`).
#[inline]
pub fn encode_domain_doc_id(
    domain_id: u16,
    local_doc_id: u64,
) -> Result<u64, QuarantineError> {
    if local_doc_id > MAX_DOMAIN_LOCAL_DOC_ID {
        return Err(QuarantineError::LocalDocIdOutOfRange { local_doc_id });
    }
    Ok(DOMAIN_DOC_KEY_TAG | ((domain_id as u64) << 47) | local_doc_id)
}

/// Decodes a domain-scoped quarantine key back into `(domain_id, local_doc_id)` if the
/// key carries [`DOMAIN_DOC_KEY_TAG`].
#[inline]
pub fn decode_domain_doc_id(key: u64) -> Option<(u16, u64)> {
    if (key & DOMAIN_DOC_KEY_TAG) == 0 {
        return None;
    }
    let domain_id = ((key >> 47) & 0xFFFF) as u16;
    let local_doc_id = key & MAX_DOMAIN_LOCAL_DOC_ID;
    Some((domain_id, local_doc_id))
}

/// Compressed 64-bit skip-set backed by [`roaring::RoaringTreemap`] for zero-rewind
/// live document quarantine.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QuarantineSkipSet {
    bitmap: RoaringTreemap,
}

impl QuarantineSkipSet {
    /// Creates an empty quarantine skip-set.
    pub fn new() -> Self {
        Self {
            bitmap: RoaringTreemap::new(),
        }
    }

    /// Inserts a single document ID. Returns `true` if the ID was newly quarantined.
    pub fn add_doc(&mut self, doc_id: u64) -> bool {
        self.bitmap.insert(doc_id)
    }

    /// Inserts a slice of document IDs. Returns the count of newly quarantined IDs.
    pub fn add_docs(&mut self, doc_ids: &[u64]) -> usize {
        let mut added = 0usize;
        for &id in doc_ids {
            if self.bitmap.insert(id) {
                added += 1;
            }
        }
        added
    }

    /// Inserts a domain-scoped `(domain_id, local_doc_id)` key. Returns `true` if newly added.
    pub fn add_domain_doc(
        &mut self,
        domain_id: u16,
        local_doc_id: u64,
    ) -> Result<bool, QuarantineError> {
        let key = encode_domain_doc_id(domain_id, local_doc_id)?;
        Ok(self.bitmap.insert(key))
    }

    /// Removes a document ID from quarantine. Returns `true` if it was present.
    pub fn remove_doc(&mut self, doc_id: u64) -> bool {
        self.bitmap.remove(doc_id)
    }

    /// Returns `true` if `doc_id` is currently quarantined.
    #[inline]
    pub fn contains(&self, doc_id: u64) -> bool {
        self.bitmap.contains(doc_id)
    }

    /// Returns `true` if the domain-scoped `(domain_id, local_doc_id)` key is quarantined.
    #[inline]
    pub fn contains_domain_doc(&self, domain_id: u16, local_doc_id: u64) -> bool {
        match encode_domain_doc_id(domain_id, local_doc_id) {
            Ok(key) => self.bitmap.contains(key),
            Err(_) => false,
        }
    }

    /// Total number of quarantined entries.
    #[inline]
    pub fn len(&self) -> u64 {
        self.bitmap.len()
    }

    /// Returns `true` if no documents are quarantined.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bitmap.is_empty()
    }

    /// Removes all quarantined entries.
    pub fn clear(&mut self) {
        self.bitmap.clear();
    }

    /// Iterates over all quarantined keys in ascending `u64` order.
    pub fn iter(&self) -> roaring::treemap::Iter<'_> {
        self.bitmap.iter()
    }

    /// Serializes the Roaring treemap to deterministic bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, QuarantineError> {
        let mut buf = Vec::with_capacity(self.bitmap.serialized_size());
        self.bitmap.serialize_into(&mut buf)?;
        Ok(buf)
    }

    /// Deserializes a Roaring treemap from bytes, rejecting any trailing garbage.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, QuarantineError> {
        let mut rdr = bytes;
        let bitmap = RoaringTreemap::deserialize_from(&mut rdr)?;
        if !rdr.is_empty() {
            return Err(QuarantineError::TrailingBytes(rdr.len()));
        }
        Ok(Self { bitmap })
    }

    /// Computes a domain-separated BLAKE3 digest over the canonical serialized bitmap.
    pub fn blake3_hash(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(self.bitmap.serialized_size());
        self.bitmap
            .serialize_into(&mut buf)
            .expect("in-memory RoaringTreemap serialization cannot fail");
        let mut hasher = blake3::Hasher::new();
        hasher.update(QUARANTINE_HASH_DOMAIN);
        hasher.update(&buf);
        *hasher.finalize().as_bytes()
    }

    /// Returns the lowercase hex encoding of [`Self::blake3_hash`].
    pub fn blake3_hex(&self) -> String {
        hex::encode(self.blake3_hash())
    }
}

impl FromIterator<u64> for QuarantineSkipSet {
    fn from_iter<T: IntoIterator<Item = u64>>(iter: T) -> Self {
        let mut set = Self::new();
        for id in iter {
            set.add_doc(id);
        }
        set
    }
}

impl Extend<u64> for QuarantineSkipSet {
    fn extend<T: IntoIterator<Item = u64>>(&mut self, iter: T) {
        for id in iter {
            self.add_doc(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarantine_roundtrip_hash_and_trailing_bytes() {
        let mut q = QuarantineSkipSet::new();
        assert!(q.is_empty());
        assert_eq!(q.len(), 0);
        let empty_hash = q.blake3_hash();

        assert!(q.add_doc(7));
        assert!(!q.add_doc(7));
        assert_eq!(q.add_docs(&[7, 42, 10_000_000_000]), 2);
        assert_eq!(q.len(), 3);
        assert!(q.contains(7));
        assert!(q.contains(42));
        assert!(q.contains(10_000_000_000));
        assert!(!q.contains(99));

        let hash_non_empty = q.blake3_hash();
        assert_ne!(empty_hash, hash_non_empty);
        assert_eq!(q.blake3_hex().len(), 64);

        let bytes = q.to_bytes().unwrap();
        let restored = QuarantineSkipSet::from_bytes(&bytes).unwrap();
        assert_eq!(restored, q);
        assert_eq!(restored.blake3_hash(), hash_non_empty);

        let mut trailing = bytes.clone();
        trailing.push(0xAA);
        assert!(matches!(
            QuarantineSkipSet::from_bytes(&trailing),
            Err(QuarantineError::TrailingBytes(1))
        ));
    }

    #[test]
    fn domain_scoped_keys_do_not_collide_with_global_ids() {
        let k0 = encode_domain_doc_id(0, 5).unwrap();
        let k1 = encode_domain_doc_id(1, 5).unwrap();
        assert_ne!(k0, 5);
        assert_ne!(k0, k1);
        assert_eq!(decode_domain_doc_id(5), None);
        assert_eq!(decode_domain_doc_id(k0), Some((0, 5)));
        assert_eq!(decode_domain_doc_id(k1), Some((1, 5)));

        let mut q = QuarantineSkipSet::new();
        assert!(q.add_domain_doc(0, 5).unwrap());
        assert!(q.contains_domain_doc(0, 5));
        assert!(!q.contains(5));
        assert!(!q.contains_domain_doc(1, 5));
    }
}
