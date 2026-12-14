//! Recover one atomic change page using the engine-neutral durability codec.
//!
//! A sender supplies a trusted receipt separately from the lossy symbol stream.
//! The SHA-256 commitment binds the entire ordered page, predecessor and
//! successor. It detects substitution but does not authenticate the sender.

use std::collections::BTreeMap;
use std::path::Path;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch_core::generation::ArtifactGenerationIdentityV1;
use frankensearch_durability::{CodecFacade, DecodedPayload, EncodedPayload};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{NativeChangeBatch, NativeChangeLimits, NativeHybridSnapshot, NativeLiveHybridIndex};
use crate::native_ann::{NativeWorker, checkpoint, invalid};
use crate::{Cx, SearchError, SearchResult};

/// Trusted control record for one RaptorQ-protected source page. Authenticate
/// this independently of the symbols. Decoding does not grant publication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeChangeReceipt {
    version: u32,
    predecessor: ArtifactGenerationIdentityV1,
    successor: ArtifactGenerationIdentityV1,
    source_len: u64,
    symbol_size: u32,
    source_symbols: u32,
    repair_symbols: u32,
    sha256: [u8; 32],
}

fn refused(reason: &str) -> SearchError {
    invalid("feed.repair", "invalid-page", reason)
}

impl NativeChangeBatch {
    /// Encode one admitted page on a caller-controlled CPU lane. Sorted
    /// metadata makes the wire image independent of each HashMap's seed.
    /// Retain the receipt and distribute source and repair symbols separately.
    ///
    /// # Errors
    /// Refuses an incorrect predecessor, invalid nonce, cancellation or
    /// an encoded page larger than the codec's configured block budget.
    pub fn protect(
        &self,
        cx: &Cx,
        codec: &CodecFacade,
        predecessor: ArtifactGenerationIdentityV1,
        nonce: [u8; 16],
    ) -> SearchResult<(NativeChangeReceipt, EncodedPayload)> {
        checkpoint(cx, "native_ann.feed.protect")?;
        predecessor.validate()?;
        if predecessor.sequence != self.after || nonce == predecessor.nonce {
            return Err(refused(
                "the page needs its exact predecessor and a fresh nonce",
            ));
        }
        let successor = ArtifactGenerationIdentityV1::new(self.through, nonce)?;
        let mut bytes = Vec::new();
        for event in &self.events {
            checkpoint(cx, "native_ann.feed.serialize")?;
            let mut record =
                serde_json::to_value(event).map_err(|_| refused("cannot encode a change"))?;
            record.sort_all_objects();
            serde_json::to_writer(&mut bytes, &record)
                .map_err(|_| refused("cannot encode the change page"))?;
            bytes.push(b'\n');
            if bytes.len() > codec.config().max_block_size as usize {
                return Err(refused("split the source page to fit the block budget"));
            }
        }
        let encoded = codec.encode(&bytes)?;
        checkpoint(cx, "native_ann.feed.encoded")?;
        let mut receipt = NativeChangeReceipt {
            version: 1,
            predecessor,
            successor,
            source_len: encoded.source_len,
            symbol_size: encoded.symbol_size,
            source_symbols: encoded.k_source,
            repair_symbols: u32::try_from(encoded.repair_symbols.len())
                .map_err(|_| refused("too many repair symbols"))?,
            sha256: [0; 32],
        };
        receipt.validate(codec, self.limits)?;
        receipt.sha256 = receipt.digest(&bytes);
        Ok((receipt, encoded))
    }
}

impl NativeChangeReceipt {
    /// Exact generation this page extends.
    #[must_use]
    pub const fn predecessor(&self) -> ArtifactGenerationIdentityV1 {
        self.predecessor
    }

    /// Intended generation after the whole page has been installed.
    #[must_use]
    pub const fn successor(&self) -> ArtifactGenerationIdentityV1 {
        self.successor
    }

    fn digest(&self, bytes: &[u8]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"frankensearch.native-change-page.v1");
        for id in [self.predecessor, self.successor] {
            hash.update(id.sequence.to_be_bytes());
            hash.update(id.nonce);
        }
        hash.update(self.source_len.to_be_bytes());
        hash.update(self.symbol_size.to_be_bytes());
        hash.update(self.source_symbols.to_be_bytes());
        hash.update(self.repair_symbols.to_be_bytes());
        hash.update(bytes);
        hash.finalize().into()
    }

    fn validate(&self, codec: &CodecFacade, limits: NativeChangeLimits) -> SearchResult<()> {
        self.predecessor.validate()?;
        self.successor.validate()?;
        let span = self
            .successor
            .sequence
            .saturating_sub(self.predecessor.sequence);
        let config = codec.config();
        if self.version != 1
            || self.predecessor.nonce == self.successor.nonce
            || span == 0
            || span > u64::try_from(limits.max_events).unwrap_or(u64::MAX)
            || self.symbol_size != config.symbol_size
            || self.source_len == 0
            || self.source_len > u64::from(config.max_block_size)
            || self.source_len.div_ceil(u64::from(self.symbol_size)) != u64::from(self.source_symbols)
            // Single source block, RFC 6330 K'_max and 24-bit encoding IDs.
            || self.source_symbols > 56_403
            || self.repair_symbols > config.max_repair_symbols
            || self.repair_symbols > (1 << 24) - self.source_symbols
        {
            return Err(refused(
                "receipt is incompatible with the source or codec limits",
            ));
        }
        Ok(())
    }

    /// Decode and re-admit a page without touching the index. Use this on a
    /// caller-owned CPU worker for offline recovery or forwarding. For a live
    /// receiver, [`Self::apply`] also checks the predecessor and uses its pool.
    ///
    /// # Errors
    /// Returns an error on cancellation, malformed or insufficient symbols,
    /// invalid receipt, digest mismatch or a page exceeding the receiver limits.
    pub fn recover(
        &self,
        cx: &Cx,
        codec: &CodecFacade,
        symbols: Vec<(u32, Vec<u8>)>,
        limits: NativeChangeLimits,
    ) -> SearchResult<NativeChangeBatch> {
        checkpoint(cx, "native_ann.feed.decode")?;
        self.validate(codec, limits)?;
        let mut unique = BTreeMap::new();
        for (id, data) in symbols {
            checkpoint(cx, "native_ann.feed.symbol")?;
            if id >= self.source_symbols + self.repair_symbols
                || data.len() != self.symbol_size as usize
            {
                return Err(refused("symbol ID or size outside the admitted page"));
            }
            match unique.entry(id) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(data);
                }
                std::collections::btree_map::Entry::Occupied(entry) => {
                    if entry.get() != &data {
                        return Err(refused("received conflicting copies of a symbol"));
                    }
                }
            }
        }
        let unique = unique.into_iter().collect::<Vec<_>>();
        let DecodedPayload::Success { mut data, .. } =
            codec.decode(&unique, self.source_symbols)?
        else {
            return Err(refused(
                "insufficient independent symbols to reconstruct the page",
            ));
        };
        checkpoint(cx, "native_ann.feed.decoded")?;
        let size = usize::try_from(self.source_len).map_err(|_| refused("invalid page length"))?;
        if data.len() < size || data[size..].iter().any(|&byte| byte != 0) {
            return Err(refused("invalid page length or padding"));
        }
        data.truncate(size);
        if self.digest(&data) != self.sha256 || data.pop() != Some(b'\n') {
            return Err(refused(
                "reconstructed page does not match the trusted receipt",
            ));
        }
        let events = data
            .split(|&byte| byte == b'\n')
            .map(|line| serde_json::from_slice(line).map_err(|_| refused("invalid source event")));
        let page = NativeChangeBatch::collect(cx, self.predecessor.sequence, events, limits)?;
        if page.through() != self.successor.sequence {
            return Err(refused("incomplete source page"));
        }
        Ok(page)
    }

    /// Reconstruct the source on the host pool and apply it to exactly the
    /// generation named by this receipt. Only the live index can perform the
    /// final compare-and-install. Multiple receivers can consume different
    /// symbol subsets and converge to the same source offset and nonce.
    ///
    /// # Errors
    /// Rejects stale receipts, conflicting duplicates, malformed or insufficient
    /// symbols and digest mismatches before inference. The ordinary feed limits,
    /// producer admission, concurrency and cancellation checks remain in force.
    #[allow(clippy::too_many_arguments)]
    pub async fn apply(
        &self,
        cx: &Cx,
        live: &NativeLiveHybridIndex,
        directory: impl AsRef<Path>,
        codec: CodecFacade,
        symbols: Vec<(u32, Vec<u8>)>,
        limits: NativeChangeLimits,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeHybridSnapshot> {
        if live.snapshot(cx).await?.generation() != self.predecessor {
            return Err(refused("source generation changed before repair"));
        }
        let receipt = self.clone();
        let page = NativeWorker::BUILD
            .run(cx, pool.clone(), move |worker| {
                receipt.recover(worker, &codec, symbols, limits)
            })
            .await?;
        live.apply_changes(
            cx,
            self.predecessor,
            directory,
            self.successor.nonce,
            page,
            pool,
        )
        .await
    }
}
