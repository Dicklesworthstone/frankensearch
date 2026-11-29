//! Exact v2 admission for the existing index cache. No generation discovery,
//! writer, persistent cache, or second selection authority is introduced.

use std::path::Path;
use std::sync::{Arc, RwLock};

use asupersync::Cx;
use frankensearch_core::{SearchError, SearchResult, TwoTierConfig};
use frankensearch_index::{FsviV2IdentityBinding, TwoTierIndex, TwoTierIndexPaths};

use super::{CachedIndex, IndexCache, IndexOpenSpec, StalenessDetector, absolute_from};

mod native;
pub use native::{NativeCachePolicy, NativeCacheTier};

fn rejected(field: &str, reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: format!("index_cache.{field}"),
        value: "admitted-v2".to_owned(),
        reason: reason.to_owned(),
    }
}

fn checkpoint(cx: &Cx) -> SearchResult<()> {
    if cx.checkpoint().is_err() || cx.is_cancel_requested() {
        return Err(SearchError::Cancelled {
            phase: "index_cache.admitted_v2".to_owned(),
            reason: "index-cache admission or installation cancelled".to_owned(),
        });
    }
    Ok(())
}

fn validate_bindings(
    paths: &TwoTierIndexPaths,
    fast: &FsviV2IdentityBinding,
    quality: Option<&FsviV2IdentityBinding>,
) -> SearchResult<()> {
    // Exact caches perform read-only admission. Constructing this role set
    // also detects configured legacy ANN paths without a feature-dependent
    // accessor: dependency feature unification can enable those paths even
    // when this crate defines no ANN feature itself.
    let mut exact = TwoTierIndexPaths::new(paths.fast_index());
    if let Some(path) = paths.quality_index() {
        exact = exact.with_quality_index(path);
    }
    if &exact != paths {
        return Err(rejected(
            "open",
            "v2 cache admission is exact and read-only; writable ANN sidecar paths are not supported",
        ));
    }
    if paths.quality_index().is_some() != quality.is_some() {
        return Err(rejected(
            "open",
            "a quality path and its exact identity binding must be supplied together",
        ));
    }
    if let Some(quality) = quality {
        let fast_identity = &fast.frozen_identity().identity;
        let quality_identity = &quality.frozen_identity().identity;
        if fast.generation() != quality.generation()
            || fast_identity.input.doc_id_semantics != quality_identity.input.doc_id_semantics
            || fast_identity.space.kind != quality_identity.space.kind
        {
            return Err(rejected(
                "open",
                "all tiers must name one complete generation, document-ID contract and semantic/control kind",
            ));
        }
    }
    Ok(())
}

fn open_exact(
    paths: &TwoTierIndexPaths,
    config: TwoTierConfig,
    fast: &FsviV2IdentityBinding,
    quality: Option<&FsviV2IdentityBinding>,
) -> SearchResult<TwoTierIndex> {
    validate_bindings(paths, fast, quality)?;
    let index = TwoTierIndex::open_admitted_v2_with_paths(paths, config, fast, quality)?;
    validate_admitted(&index)?;
    // The common index assembler can degrade a mixed publication to fast-only.
    // A caller-selected required tier must never disappear through that path.
    if index.fast_admitted_binding() != Some(fast) || index.quality_admitted_binding() != quality {
        return Err(rejected(
            "open",
            "opened resources do not retain every explicitly selected tier and binding",
        ));
    }
    Ok(index)
}

fn validate_retained(index: &TwoTierIndex) -> SearchResult<()> {
    let fast = index
        .fast_admitted_binding()
        .ok_or_else(|| rejected("replace", "the fast tier must retain exact v2 admission"))?;
    let mut paths = TwoTierIndexPaths::new(index.fast_index_path());
    if let Some(quality) = index.quality_index_path() {
        paths = paths.with_quality_index(quality);
    }
    validate_bindings(&paths, fast, index.quality_admitted_binding())?;
    for owner in [index.fast_admitted_owner(), index.quality_admitted_owner()]
        .into_iter()
        .flatten()
    {
        if !owner.published_wal_absent() {
            return Err(rejected(
                "replace",
                "cache admission requires a published WAL-absent retained owner",
            ));
        }
    }
    if index.fast_admitted_owner().is_none()
        || index.quality_index_path().is_some() != index.quality_admitted_owner().is_some()
    {
        return Err(rejected(
            "replace",
            "every selected tier must retain its validated bytes",
        ));
    }
    Ok(())
}

fn validate_admitted(index: &TwoTierIndex) -> SearchResult<()> {
    validate_retained(index)?;
    // A prebuilt candidate can carry the legacy adapter even though this
    // cache's own open specification contains only vector paths. Inspect the
    // actual retrieval policy: rebuilding paths from the retained owners loses
    // the candidate's ANN configuration, including feature-unified adapters.
    if index.has_fast_ann() {
        return Err(rejected(
            "replace",
            "this exact v2 cache cannot adopt a legacy fast-tier ANN adapter",
        ));
    }
    if index.has_native_fast_hnsw() || index.has_native_quality_hnsw() {
        return Err(rejected(
            "replace",
            "this exact v2 cache cannot adopt native ANN implicitly; use open_admitted_v2_with_native with a persisted graph recipe",
        ));
    }
    Ok(())
}

fn validate_successor_bindings(
    current: &TwoTierIndex,
    fast: &FsviV2IdentityBinding,
    quality: Option<&FsviV2IdentityBinding>,
) -> SearchResult<()> {
    validate_retained(current)?;
    if current.quality_admitted_binding().is_some() != quality.is_some() {
        return Err(rejected(
            "replace",
            "replacement cannot change required tier topology",
        ));
    }
    for (old, next) in [
        (current.fast_admitted_binding(), Some(fast)),
        (current.quality_admitted_binding(), quality),
    ] {
        if let (Some(old), Some(next)) = (old, next) {
            if old.frozen_identity().canonical_bytes != next.frozen_identity().canonical_bytes {
                return Err(rejected(
                    "replace",
                    "replacement changes the complete space, producer, input or storage identity",
                ));
            }
            let before = old.generation();
            let after = next.generation();
            if after.sequence < before.sequence
                || (after.sequence == before.sequence && after != before)
            {
                return Err(rejected(
                    "replace",
                    "replacement regresses the generation or reuses its sequence with another identity",
                ));
            }
        }
    }
    Ok(())
}

/// Also called by legacy public replace/reload entry points, so constructing a
/// candidate elsewhere cannot bypass the stricter contract after v2 admission.
pub(super) fn validate_replacement(
    current: &TwoTierIndex,
    candidate: &TwoTierIndex,
) -> SearchResult<()> {
    if current.fast_admitted_binding().is_none() {
        // Existing explicit legacy identity-enrichment behavior remains intact.
        // When the candidate is v2, its whole topology still has to be admitted.
        return if candidate.fast_admitted_binding().is_some() {
            validate_admitted(candidate)
        } else {
            Ok(())
        };
    }
    validate_admitted(candidate)?;
    validate_retained_replacement(current, candidate)
}

// Native loaders share every original identity, generation, content and
// coverage check. Only their separately admitted retrieval policy differs.
fn validate_retained_replacement(
    current: &TwoTierIndex,
    candidate: &TwoTierIndex,
) -> SearchResult<()> {
    validate_retained(candidate)?;
    let fast = candidate
        .fast_admitted_binding()
        .ok_or_else(|| rejected("replace", "replacement cannot discard v2 admission"))?;
    validate_successor_bindings(current, fast, candidate.quality_admitted_binding())?;
    for (old, new) in [
        (
            current.fast_admitted_owner(),
            candidate.fast_admitted_owner(),
        ),
        (
            current.quality_admitted_owner(),
            candidate.quality_admitted_owner(),
        ),
    ] {
        if let (Some(old), Some(new)) = (old, new)
            && old.witness().generation == new.witness().generation
            && old.witness() != new.witness()
        {
            return Err(rejected(
                "replace",
                "the same immutable generation cannot be rebound to different content or coverage",
            ));
        }
    }
    Ok(())
}

impl IndexCache {
    /// Open exact, identity-bound v2 tiers in the existing shared index cache.
    ///
    /// Bindings must come from the caller's trusted publication, not from
    /// inspecting an unknown file and relabeling it. Paths are frozen against
    /// one current-directory snapshot; no conventional filenames are discovered.
    /// Both configured tiers are required and retain their admitted byte owners.
    /// Different tier dimensions and explicitly partial document coverage remain
    /// supported. The supplied staleness detector is advisory, not authority.
    ///
    /// This route is exact and read-only: writable ANN paths are refused, not
    /// silently ignored. No model, source file, sidecar or sentinel is written.
    /// Filesystem work is synchronous on the caller's blocking lane. Cancellation
    /// brackets admission; it does not preempt a filesystem syscall or lock.
    ///
    /// # Errors
    /// Returns cancellation, path/topology, identity, v2 admission or I/O errors.
    pub fn open_admitted_v2_with_paths(
        cx: &Cx,
        paths: TwoTierIndexPaths,
        state_dir: &Path,
        config: TwoTierConfig,
        fast_binding: &FsviV2IdentityBinding,
        quality_binding: Option<&FsviV2IdentityBinding>,
        detector: Box<dyn StalenessDetector>,
    ) -> SearchResult<Self> {
        checkpoint(cx)?;
        validate_bindings(&paths, fast_binding, quality_binding)?;
        let base = std::env::current_dir()?;
        let paths = paths.into_absolute_from(&base)?;
        let state_dir = absolute_from(state_dir, &base);
        let result = open_exact(&paths, config.clone(), fast_binding, quality_binding);
        checkpoint(cx)?;
        let index = result?;
        Ok(Self {
            inner: RwLock::new(CachedIndex {
                index: Arc::new(index),
                open_spec: IndexOpenSpec::Explicit(paths),
                native_reload: None,
            }),
            detector,
            state_dir,
            config,
        })
    }

    pub(super) fn open_for_reload(&self, snapshot: &CachedIndex) -> SearchResult<TwoTierIndex> {
        let mut index = match snapshot.index.fast_admitted_binding() {
            Some(fast) => {
                let paths = snapshot.open_spec.explicit_paths().ok_or_else(|| {
                    rejected(
                        "reload",
                        "v2 reload requires a retained explicit path specification",
                    )
                })?;
                open_exact(
                    paths,
                    self.config.clone(),
                    fast,
                    snapshot.index.quality_admitted_binding(),
                )
            }
            None => snapshot.open_spec.open(self.config.clone()),
        }?;
        if let Some(native) = &snapshot.native_reload {
            let paths = snapshot.open_spec.explicit_paths().ok_or_else(|| {
                rejected("reload", "native reload requires explicit vector paths")
            })?;
            native.load(None, paths, &mut index)?;
        }
        Ok(index)
    }

    /// Load a caller-selected v2 successor and install only against `expected`.
    ///
    /// Obtain `expected` with `current()` BEFORE preparing or selecting the
    /// successor. A stale/foreign token returns `Ok(false)` before file access,
    /// and is checked again at installation. Required paths/topology and complete
    /// per-tier identities cannot change. Generation sequences may advance; a
    /// same-generation reload must retain byte/content/coverage witnesses exactly.
    /// Subsequent ordinary `reload()` uses the INSTALLED bindings, never the
    /// constructor's obsolete generation or fresh metadata discovered from disk.
    /// An opted-in native cache loads all required graph/receipt pairs with its
    /// frozen per-tier policy before installing anything. It never rebuilds a
    /// graph or replaces a missing native arm with exact retrieval.
    ///
    /// No persistent authority is changed and no candidate/predecessor is deleted.
    /// The caller owns durable publication and stable artifact path replacement.
    /// Losing an in-process race never authorizes rolling back that publication.
    ///
    /// # Errors
    /// Returns cancellation, non-v2 cache, path/topology, contract, admission or
    /// I/O errors. Every refusal preserves the installed snapshot and old readers.
    pub fn reload_admitted_v2_if_current(
        &self,
        cx: &Cx,
        expected: &Arc<TwoTierIndex>,
        fast_binding: &FsviV2IdentityBinding,
        quality_binding: Option<&FsviV2IdentityBinding>,
    ) -> SearchResult<bool> {
        self.reload_admitted_v2_with(
            cx,
            expected,
            fast_binding,
            quality_binding,
            |paths, native| {
                let result = open_exact(paths, self.config.clone(), fast_binding, quality_binding);
                checkpoint(cx)?;
                let mut index = result?;
                if let Some(native) = native {
                    native.load(Some(cx), paths, &mut index)?;
                }
                Ok(index)
            },
        )
    }

    fn reload_admitted_v2_with(
        &self,
        cx: &Cx,
        expected: &Arc<TwoTierIndex>,
        fast_binding: &FsviV2IdentityBinding,
        quality_binding: Option<&FsviV2IdentityBinding>,
        load: impl FnOnce(&TwoTierIndexPaths, Option<&NativeCachePolicy>) -> SearchResult<TwoTierIndex>,
    ) -> SearchResult<bool> {
        checkpoint(cx)?;
        let Some(snapshot) = self.snapshot_if_current(expected) else {
            return Ok(false);
        };
        let paths = snapshot.open_spec.explicit_paths().ok_or_else(|| {
            rejected("reload", "selected v2 reload requires explicit cache paths")
        })?;
        validate_bindings(paths, fast_binding, quality_binding)?;
        validate_successor_bindings(expected, fast_binding, quality_binding)?;
        let result = load(paths, snapshot.native_reload.as_ref());
        checkpoint(cx)?;
        let candidate = result?;
        if snapshot.native_reload.is_some() {
            self.install_loaded_native(Some(cx), expected, candidate)
        } else {
            self.replace_admitted_v2_if_current(cx, expected, candidate)
        }
    }

    /// Install an already-admitted exact v2 candidate without reopening it.
    ///
    /// The cache keeps this candidate's validated owners. The original explicit
    /// artifact paths, complete tier contracts and generation/content checks are
    /// enforced under the same lock as the predecessor comparison and swap.
    /// Cancellation is checked after acquiring the lock and immediately before
    /// swapping. No cancellation checkpoint or fallible reopen follows success.
    /// Destruction of retired owners occurs after releasing the cache lock.
    /// Native caches refuse this prebuilt entry point; use their cache-owned
    /// selected reload to establish the graph recipe before installation.
    ///
    /// # Errors
    /// Returns cancellation, path or v2 contract errors. A stale predecessor is
    /// `Ok(false)` and cannot alter selection. A successful install returns true.
    pub fn replace_admitted_v2_if_current(
        &self,
        cx: &Cx,
        expected: &Arc<TwoTierIndex>,
        candidate: TwoTierIndex,
    ) -> SearchResult<bool> {
        checkpoint(cx)?;
        let Some(snapshot) = self.snapshot_if_current(expected) else {
            return Ok(false);
        };
        // Resolve filesystem context outside the lock, matching legacy replace.
        if snapshot.native_reload.is_some() {
            return Err(rejected(
                "replace",
                "native caches require cache-owned reload to admit every configured graph",
            ));
        }
        let base = std::env::current_dir()?;
        let candidate = Arc::new(candidate);
        let retired = {
            let mut current = self.write_index();
            checkpoint(cx)?;
            if !Arc::ptr_eq(&current.index, expected) {
                return Ok(false);
            }
            validate_admitted(&current.index)?;
            Self::validate_replacement(&current.index, &candidate, &base)?;
            checkpoint(cx)?;
            std::mem::replace(&mut current.index, candidate)
        };
        tracing::debug!(
            target: "frankensearch.cache",
            "installed caller-admitted v2 cache successor"
        );
        drop(retired);
        Ok(true)
    }

    /// Admit a successor in new immutable paths and atomically retain its recipe.
    ///
    /// Obtain `expected` before selecting the successor from trusted publication.
    /// The supplied bindings must preserve the complete per-tier producer, input,
    /// storage and topology contract. A changed vector or graph path additionally
    /// requires a strictly newer generation sequence; copying a same-generation
    /// artifact to another directory cannot retarget this cache. Ordinary reload
    /// and prebuilt replacement retain their fixed-path contracts.
    ///
    /// `native` must preserve the installed exact/native choice independently for
    /// each tier, including each graph's parameters and seed. Its paths may change
    /// with the generation. Every required graph and receipt is admitted against
    /// the new retained vector owners before installation; missing graphs never
    /// rebuild themselves or degrade to exact retrieval.
    ///
    /// File and graph admission run outside the cache lock on the caller's
    /// blocking lane. The final predecessor comparison swaps the complete index
    /// and reopen recipe under one lock. Subsequent reloads use that recipe;
    /// in-flight readers retain the original owners. Cancellation, a failed
    /// candidate or a concurrent winner leaves both the installed owners and
    /// recipe unchanged. A stale token returns false before candidate file access.
    /// No checkpoint follows a successful swap.
    ///
    /// This is in-process adoption of caller-selected artifacts, not durable
    /// publication, authority discovery or garbage collection. The configured
    /// staleness directory and search configuration remain unchanged. No artifact,
    /// graph, receipt, sentinel or predecessor is written or deleted.
    ///
    /// # Errors
    /// Returns cancellation, identity, generation, topology, graph or file errors.
    #[allow(clippy::too_many_arguments)]
    pub fn relocate_admitted_v2_if_current(
        &self,
        cx: &Cx,
        expected: &Arc<TwoTierIndex>,
        paths: TwoTierIndexPaths,
        fast_binding: &FsviV2IdentityBinding,
        quality_binding: Option<&FsviV2IdentityBinding>,
        native: Option<NativeCachePolicy>,
    ) -> SearchResult<bool> {
        self.relocate_admitted_v2_with(
            cx,
            expected,
            paths,
            fast_binding,
            quality_binding,
            native,
            |paths, native| {
                if let Some(native) = native {
                    native.validate_paths(paths)?;
                }
                checkpoint(cx)?;
                let result = open_exact(paths, self.config.clone(), fast_binding, quality_binding);
                checkpoint(cx)?;
                let mut index = result?;
                if let Some(native) = native {
                    native.load(Some(cx), paths, &mut index)?;
                }
                Ok(index)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn relocate_admitted_v2_with(
        &self,
        cx: &Cx,
        expected: &Arc<TwoTierIndex>,
        paths: TwoTierIndexPaths,
        fast_binding: &FsviV2IdentityBinding,
        quality_binding: Option<&FsviV2IdentityBinding>,
        native: Option<NativeCachePolicy>,
        load: impl FnOnce(&TwoTierIndexPaths, Option<&NativeCachePolicy>) -> SearchResult<TwoTierIndex>,
    ) -> SearchResult<bool> {
        checkpoint(cx)?;
        let Some(previous) = self.snapshot_if_current(expected) else {
            return Ok(false);
        };
        validate_bindings(&paths, fast_binding, quality_binding)?;
        validate_successor_bindings(expected, fast_binding, quality_binding)?;
        let base = std::env::current_dir()?;
        let paths = paths.into_absolute_from(&base)?;
        let native = native
            .map(|policy| policy.into_absolute(&base))
            .transpose()?;
        match (&previous.native_reload, &native) {
            (None, None) => {}
            (Some(before), Some(after)) => before.validate_successor_policy(after)?,
            _ => {
                return Err(rejected(
                    "relocate",
                    "generation relocation cannot change the retained exact/native retrieval policy",
                ));
            }
        }
        let recipe_changed =
            previous.open_spec.explicit_paths() != Some(&paths) || previous.native_reload != native;
        if recipe_changed
            && expected.fast_admitted_binding().is_none_or(|binding| {
                fast_binding.generation().sequence <= binding.generation().sequence
            })
        {
            return Err(rejected(
                "relocate",
                "new artifact paths require a strictly newer admitted generation",
            ));
        }
        checkpoint(cx)?;
        let result = load(&paths, native.as_ref());
        checkpoint(cx)?;
        let candidate = result?;
        if candidate.fast_index_path() != paths.fast_index()
            || candidate.quality_index_path() != paths.quality_index()
            || candidate.fast_admitted_binding() != Some(fast_binding)
            || candidate.quality_admitted_binding() != quality_binding
        {
            return Err(rejected(
                "relocate",
                "loaded candidate differs from its selected artifact recipe or bindings",
            ));
        }
        if let Some(policy) = &native {
            policy.validate_presence(&candidate)?;
        } else {
            validate_admitted(&candidate)?;
        }
        let successor = CachedIndex {
            index: Arc::new(candidate),
            open_spec: IndexOpenSpec::Explicit(paths),
            native_reload: native,
        };
        let retired = {
            let mut current = self.write_index();
            checkpoint(cx)?;
            if !Arc::ptr_eq(&current.index, expected) {
                return Ok(false);
            }
            validate_retained_replacement(&current.index, &successor.index)?;
            checkpoint(cx)?;
            std::mem::replace(&mut *current, successor)
        };
        tracing::debug!(
            target: "frankensearch.cache",
            "installed relocated v2 cache generation and reload recipe"
        );
        drop(retired);
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
