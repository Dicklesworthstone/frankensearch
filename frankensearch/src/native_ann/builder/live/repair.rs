//! Recover one atomic change page using the engine-neutral durability codec.
//!
//! A sender supplies a trusted receipt separately from the lossy symbol stream.
//! The version-2 SHA-256 commitment binds the entire ordered page, source offsets,
//! and both artifact identities independently. It detects substitution but does
//! not authenticate the sender. Version-1 receipts are not reinterpreted.

use std::collections::BTreeMap;
use std::path::Path;

use asupersync::runtime::blocking_pool::BlockingPoolHandle;
use frankensearch_core::generation::ArtifactGenerationIdentityV1;
use frankensearch_durability::{CodecFacade, DecodedPayload, EncodedPayload};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    NativeChangeBatch, NativeChangeLimits, NativeHybridCandidate, NativeHybridSnapshot,
    NativeLiveHybridIndex,
};
use crate::native_ann::builder::sharded::live::{
    NativeLiveShardedHybridIndex, NativeShardedCandidate, NativeShardedSnapshot,
};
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
    after: u64,
    through: u64,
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
    /// metadata makes the wire image independent of each `HashMap`'s seed.
    /// Retain the receipt and distribute source and repair symbols separately.
    ///
    /// # Errors
    /// Refuses an invalid/non-newer artifact identity, reused nonce, cancellation or
    /// an encoded page larger than the codec's configured block budget.
    pub fn protect(
        &self,
        cx: &Cx,
        codec: &CodecFacade,
        predecessor: ArtifactGenerationIdentityV1,
        successor: ArtifactGenerationIdentityV1,
    ) -> SearchResult<(NativeChangeReceipt, EncodedPayload)> {
        checkpoint(cx, "native_ann.feed.protect")?;
        Self::validate_successor(predecessor, successor)?;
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
            version: 2,
            predecessor,
            successor,
            after: self.after,
            through: self.through,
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

    /// Source offset immediately before this page, independent of artifact sequence.
    #[must_use]
    pub const fn after(&self) -> u64 {
        self.after
    }

    /// Source checkpoint established only after the complete page is installed.
    #[must_use]
    pub const fn through(&self) -> u64 {
        self.through
    }

    fn digest(&self, bytes: &[u8]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"frankensearch.native-change-page.v2");
        for id in [self.predecessor, self.successor] {
            hash.update(id.sequence.to_be_bytes());
            hash.update(id.nonce);
        }
        hash.update(self.after.to_be_bytes());
        hash.update(self.through.to_be_bytes());
        hash.update(self.source_len.to_be_bytes());
        hash.update(self.symbol_size.to_be_bytes());
        hash.update(self.source_symbols.to_be_bytes());
        hash.update(self.repair_symbols.to_be_bytes());
        hash.update(bytes);
        hash.finalize().into()
    }

    fn validate(&self, codec: &CodecFacade, limits: NativeChangeLimits) -> SearchResult<()> {
        NativeChangeBatch::validate_successor(self.predecessor, self.successor)?;
        let span = self.through.saturating_sub(self.after);
        let config = codec.config();
        if self.version != 2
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
    /// receiver, [`Self::prepare`] or [`Self::prepare_sharded`] also checks the
    /// predecessor and uses its pool before returning an installable candidate.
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
        let page = NativeChangeBatch::collect(cx, self.after, events, limits)?;
        if page.through() != self.through {
            return Err(refused("incomplete source page"));
        }
        Ok(page)
    }

    async fn recover_on_pool(
        &self,
        cx: &Cx,
        codec: CodecFacade,
        symbols: Vec<(u32, Vec<u8>)>,
        limits: NativeChangeLimits,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeChangeBatch> {
        let receipt = self.clone();
        NativeWorker::BUILD
            .run(cx, pool, move |worker| {
                receipt.recover(worker, &codec, symbols, limits)
            })
            .await
    }

    /// Reconstruct and build the complete page on the host pool without
    /// advancing the live source offset. The caller may seal and durably
    /// publish the returned candidate before installing and acknowledging it.
    ///
    /// The exact predecessor, input limits and receipt digest are checked
    /// before inference. Installation still compares the predecessor pin.
    /// Serialize durable publication and live installation under the host's
    /// existing protocol, or reconcile a lost installation race before serving
    /// or acknowledging a durable selection.
    ///
    /// # Errors
    /// Rejects stale receipts, conflicting duplicates, malformed or insufficient
    /// symbols and digest mismatches before inference. The ordinary feed limits,
    /// producer admission, concurrency and cancellation checks remain in force.
    #[allow(clippy::too_many_arguments)]
    pub async fn prepare(
        &self,
        cx: &Cx,
        live: &NativeLiveHybridIndex,
        directory: impl AsRef<Path>,
        codec: CodecFacade,
        symbols: Vec<(u32, Vec<u8>)>,
        limits: NativeChangeLimits,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeHybridCandidate> {
        let base = live.snapshot(cx).await?;
        if base.generation() != self.predecessor || base.source_offset() != Some(self.after) {
            return Err(refused(
                "artifact generation or source checkpoint changed before repair",
            ));
        }
        let page = self
            .recover_on_pool(cx, codec, symbols, limits, pool.clone())
            .await?;
        Box::pin(live.prepare_changes(cx, self.predecessor, directory, self.successor, page, pool))
            .await
    }

    /// Reconstruct, build and install this page on one ordinary live cohort.
    ///
    /// Different receivers can consume different symbol subsets and converge
    /// to the same source offset and nonce. Use [`Self::prepare`] when durable
    /// publication must precede live installation and source acknowledgement.
    ///
    /// # Errors
    /// Propagates repair, build and exact-predecessor installation failures.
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
        let candidate =
            Box::pin(self.prepare(cx, live, directory, codec, symbols, limits, pool)).await?;
        live.install(cx, &candidate).await
    }

    /// Reconstruct one source page and prepare every successor partition plus
    /// the global lexical cohort. The shard size may differ between receivers.
    /// Every receiver still consumes the same complete source records, offset
    /// and generation nonce, and nothing is selected during preparation.
    ///
    /// As with [`Self::prepare`], the host owns durable publication, installation
    /// fencing and acknowledgement. The returned candidate retains the exact
    /// predecessor needed to refuse an intervening source update.
    ///
    /// # Errors
    /// Refuses stale or invalid receipts, malformed or insufficient symbols,
    /// incompatible limits, invalid shard size, failed required tiers and
    /// cancellation. Private files may remain after a failed build.
    #[allow(clippy::too_many_arguments)]
    pub async fn prepare_sharded(
        &self,
        cx: &Cx,
        live: &NativeLiveShardedHybridIndex,
        directory: impl AsRef<Path>,
        codec: CodecFacade,
        symbols: Vec<(u32, Vec<u8>)>,
        limits: NativeChangeLimits,
        max_documents_per_shard: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeShardedCandidate> {
        let base = live.snapshot(cx).await?;
        if base.generation() != self.predecessor || base.source_offset() != Some(self.after) {
            return Err(refused(
                "artifact generation or source checkpoint changed before repair",
            ));
        }
        if max_documents_per_shard == 0 {
            return Err(refused("partition size must be positive"));
        }
        let page = self
            .recover_on_pool(cx, codec, symbols, limits, pool.clone())
            .await?;
        Box::pin(live.prepare_changes(
            cx,
            self.predecessor,
            directory,
            self.successor,
            page,
            max_documents_per_shard,
            pool,
        ))
        .await
    }

    /// Reconstruct and install a complete partitioned page in this process.
    /// Use [`Self::prepare_sharded`] when the host must durably publish first.
    ///
    /// # Errors
    /// Propagates repair, all-partition build and exact-predecessor installation
    /// failures. No successful shard prefix advances the live source offset.
    #[allow(clippy::too_many_arguments)]
    pub async fn apply_sharded(
        &self,
        cx: &Cx,
        live: &NativeLiveShardedHybridIndex,
        directory: impl AsRef<Path>,
        codec: CodecFacade,
        symbols: Vec<(u32, Vec<u8>)>,
        limits: NativeChangeLimits,
        max_documents_per_shard: usize,
        pool: BlockingPoolHandle,
    ) -> SearchResult<NativeShardedSnapshot> {
        let candidate = Box::pin(self.prepare_sharded(
            cx,
            live,
            directory,
            codec,
            symbols,
            limits,
            max_documents_per_shard,
            pool,
        ))
        .await?;
        live.install(cx, &candidate).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use frankensearch_durability::{DefaultSymbolCodec, DurabilityConfig, DurabilityMetrics};

    use super::super::NativeChange;
    use super::*;

    #[test]
    fn receipt_binds_independent_source_offsets_and_artifact_identities() {
        let cx = Cx::for_testing();
        let codec = CodecFacade::new(
            Arc::new(DefaultSymbolCodec),
            DurabilityConfig {
                symbol_size: 256,
                ..Default::default()
            },
            Arc::new(DurabilityMetrics::default()),
        )
        .unwrap();
        let limits = NativeChangeLimits {
            max_events: 1,
            ..Default::default()
        };
        let page = NativeChangeBatch::collect(
            &cx,
            20,
            [Ok(NativeChange::Delete {
                sequence: 21,
                id: "a".into(),
            })],
            limits,
        )
        .unwrap();
        let predecessor = ArtifactGenerationIdentityV1::new(7, [0x81; 16]).unwrap();
        let successor = ArtifactGenerationIdentityV1::new(101, [0x82; 16]).unwrap();
        let (receipt, wire) = page.protect(&cx, &codec, predecessor, successor).unwrap();
        assert_eq!(receipt.version, 2);
        assert_eq!(receipt.after(), 20);
        assert_eq!(receipt.through(), 21);
        let recovered = receipt
            .recover(&cx, &codec, wire.source_symbols.clone(), limits)
            .unwrap();
        assert_eq!(recovered.after(), 20);
        assert_eq!(recovered.through(), 21);
        // A one-event budget is unrelated to the 94-generation artifact gap.
        assert_eq!(receipt.successor(), successor);
        let mut old_version = receipt.clone();
        old_version.version = 1;
        let mut changed_predecessor = receipt.clone();
        changed_predecessor.predecessor.sequence = 8;
        let mut changed_successor = receipt.clone();
        changed_successor.successor.sequence = 102;
        let mut changed_nonce = receipt.clone();
        changed_nonce.successor.nonce = [0x83; 16];
        let mut shifted_offsets = receipt.clone();
        shifted_offsets.after = 19;
        shifted_offsets.through = 20;
        for changed in [
            old_version,
            changed_predecessor,
            changed_successor,
            changed_nonce,
            shifted_offsets,
        ] {
            assert!(
                changed
                    .recover(&cx, &codec, wire.source_symbols.clone(), limits)
                    .is_err()
            );
        }
        assert!(page.protect(&cx, &codec, predecessor, predecessor).is_err());
        assert!(
            page.protect(
                &cx,
                &codec,
                predecessor,
                ArtifactGenerationIdentityV1::new(6, [0x84; 16]).unwrap(),
            )
            .is_err()
        );
    }
}
