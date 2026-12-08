//! Engine-neutral query trees and native default/CASS lenient parsers.
//!
//! Parsing is deliberately separated from scorer construction. The tree uses
//! stable Quill field identifiers, never Tantivy field handles, and malformed
//! user input is recovered or dropped with diagnostics rather than promoted to
//! a search error.

use std::borrow::Cow;
use std::fmt;
use std::ops::Bound;

use thiserror::Error;

use crate::schema::{Analyzer as AnalyzerKind, FieldDescriptor, FieldKind, SchemaDescriptor};
use crate::scribe::{
    CassAnalyzer, FrankensearchTokenizer, TokenAnalyzer, analyze_admitted, is_cass_cjk,
};

/// Maximum number of Unicode scalar values admitted to either native parser.
pub const MAX_QUERY_LENGTH: usize = 10_000;

/// Maximum complete prefix expansion per CASS text field and index leaf.
/// Queries that need more terms fail instead of silently omitting matches.
pub const CASS_PREFIX_EXPANSION_LIMIT: usize = 1024;

/// Bound tokenizer-driven CASS expansion independently of the input length.
const CASS_MAX_QUERY_FRAGMENTS: usize = 256;

/// CASS's compatibility grammar is recursive even though the default parser
/// uses an arena. Bound actual group tokens before entering that recursion.
const CASS_MAX_QUERY_GROUP_DEPTH: usize = 128;

/// Historical parser nesting threshold retained as a public API constant.
///
/// The arena parser no longer rejects queries at this depth. The admitted
/// query-length bound limits total work, while explicit parser and lowering
/// stacks keep nesting independent of the native call stack.
pub const MAX_QUERY_DEPTH: usize = 64;

const CONTENT_FIELD_NAME: &str = "content";
const TITLE_FIELD_NAME: &str = "title";
const TITLE_BOOST: f32 = 2.0;

/// One queryable field and its parser-time score multiplier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QueryField {
    /// Stable schema-local field identifier.
    pub field_id: u16,
    /// Multiplicative score boost applied when this branch is lowered.
    pub boost: f32,
}

impl QueryField {
    /// Construct a field target.
    #[must_use]
    pub const fn new(field_id: u16, boost: f32) -> Self {
        Self { field_id, boost }
    }
}

/// One normalized phrase term with its analyzer position.
///
/// Positions are retained even when an oversized predecessor was rejected, so
/// lowerers cannot accidentally turn a gapped phrase into an adjacent phrase.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PositionedTerm {
    /// Logical analyzer position.
    pub position: u32,
    /// Normalized term text.
    pub text: String,
}

/// One schema-typed scalar used by numeric ranges and sets.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum QueryValue {
    /// Signed 64-bit value.
    I64(i64),
    /// Unsigned 64-bit value.
    U64(u64),
    /// Exact field-typed text value after analyzer normalization.
    Str(String),
}

impl PositionedTerm {
    /// Construct a positioned phrase term.
    #[must_use]
    pub fn new(position: u32, text: impl Into<String>) -> Self {
        Self {
            position,
            text: text.into(),
        }
    }
}

/// Clause occurrence shared by query planning and scorer lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Occur {
    /// The child must match.
    Must,
    /// The child is optional unless the Boolean node has no required child.
    Should,
    /// The child must not match and contributes no score.
    MustNot,
}

/// Explicit source operator retained for fixture explanations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOperator {
    /// Explicit conjunction.
    And,
    /// Explicit disjunction.
    Or,
}

/// One owned child used while constructing a Boolean query arena.
#[derive(Debug, Clone, PartialEq)]
pub struct BooleanClause {
    /// Match occurrence.
    pub occur: Occur,
    /// Child query.
    pub query: Query,
}

impl BooleanClause {
    /// Construct a Boolean child.
    #[must_use]
    pub fn new(occur: Occur, query: Query) -> Self {
        Self { occur, query }
    }
}

/// Stable index into one [`Query`] arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QueryNodeId(usize);

impl QueryNodeId {
    const ROOT: Self = Self(usize::MAX);
    const ALL: Self = Self(usize::MAX - 1);
    const EMPTY: Self = Self(usize::MAX - 2);

    const fn index(self) -> usize {
        self.0
    }
}

/// One Boolean edge in stable construction order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryClause {
    /// Match occurrence.
    pub occur: Occur,
    /// Child node in the owning query arena.
    pub query: QueryNodeId,
}

/// One node in an engine-neutral lexical query arena.
///
/// Text and phrase leaves may target several fields when analysis produced the
/// same token sequence for each field. This preserves the default parser's
/// ordered `[content, title]` expansion without smuggling backend handles into
/// the durable query boundary.
#[derive(Debug, Clone, PartialEq)]
pub enum QueryNode {
    /// Match nothing.
    Empty,
    /// A bounded arena allocation failed before the requested shape existed.
    AllocationFailure {
        /// Number of arena entries the failed construction attempted to reserve.
        requested: usize,
    },
    /// Match every live document.
    All,
    /// One analyzed term over one or more fields.
    Term {
        /// Ordered field expansion.
        fields: Vec<QueryField>,
        /// Normalized term text.
        text: String,
    },
    /// Exact-position phrase over one or more fields.
    Phrase {
        /// Ordered field expansion.
        fields: Vec<QueryField>,
        /// Normalized terms in phrase order.
        terms: Vec<PositionedTerm>,
        /// Permitted positional slop.
        slop: u32,
        /// Whether the last term is a prefix.
        prefix: bool,
    },
    /// Boolean combination.
    Boolean {
        /// Stable construction-order children.
        clauses: Vec<QueryClause>,
        /// Explicit source operator, when one was present.
        operator: Option<BooleanOperator>,
    },
    /// Inclusive/exclusive signed numeric range.
    Range {
        /// Stable numeric field identifier.
        field_id: u16,
        /// Lower bound.
        lower: Bound<QueryValue>,
        /// Upper bound.
        upper: Bound<QueryValue>,
    },
    /// Exact set membership over one typed field.
    Set {
        /// Stable field identifier.
        field_id: u16,
        /// Values in stable source order after exact duplicate removal.
        values: Vec<QueryValue>,
    },
    /// Glob pattern over an ordered set of fields.
    Glob {
        /// Stable field identifiers.
        field_ids: Vec<u16>,
        /// Lowercased glob pattern in source syntax.
        pattern: String,
    },
    /// Explicit score multiplier.
    Boost {
        /// Wrapped query.
        query: QueryNodeId,
        /// Finite, non-negative multiplier.
        factor: f32,
    },
}

/// Owned postorder query arena with an inline root.
///
/// Every descendant child id is smaller than its parent id; the inline root is
/// addressed by a sentinel id. Recursive Boolean and boost ownership therefore
/// becomes bounded heap storage, and cloning or dropping an adversarially
/// nested query never consumes the native call stack. Keeping the root inline
/// also makes leaf, match-all, and match-none construction allocation-free.
#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    nodes: Vec<QueryNode>,
    root: QueryNode,
}

impl Query {
    const fn node_id(index: usize) -> QueryNodeId {
        QueryNodeId(index)
    }

    fn new(node: QueryNode) -> Self {
        Self {
            nodes: Vec::new(),
            root: node,
        }
    }

    /// Match nothing.
    #[must_use]
    pub fn empty() -> Self {
        Self::new(QueryNode::Empty)
    }

    fn arena_allocation_failure(requested: usize) -> Self {
        Self::new(QueryNode::AllocationFailure { requested })
    }

    /// Match every live document.
    #[must_use]
    pub fn all() -> Self {
        Self::new(QueryNode::All)
    }

    fn leaf(node: QueryNode) -> Self {
        debug_assert!(!matches!(
            node,
            QueryNode::Boolean { .. } | QueryNode::Boost { .. }
        ));
        Self::new(node)
    }

    /// Construct a term leaf.
    #[must_use]
    pub fn term(fields: Vec<QueryField>, text: String) -> Self {
        Self::leaf(QueryNode::Term { fields, text })
    }

    /// Construct a phrase leaf.
    #[must_use]
    pub fn phrase(
        fields: Vec<QueryField>,
        terms: Vec<PositionedTerm>,
        slop: u32,
        prefix: bool,
    ) -> Self {
        Self::leaf(QueryNode::Phrase {
            fields,
            terms,
            slop,
            prefix,
        })
    }

    /// Construct a typed range leaf.
    #[must_use]
    pub fn range(field_id: u16, lower: Bound<QueryValue>, upper: Bound<QueryValue>) -> Self {
        Self::leaf(QueryNode::Range {
            field_id,
            lower,
            upper,
        })
    }

    /// Construct a typed set leaf.
    #[must_use]
    pub fn set(field_id: u16, values: Vec<QueryValue>) -> Self {
        Self::leaf(QueryNode::Set { field_id, values })
    }

    /// Construct a glob leaf.
    #[must_use]
    pub fn glob(field_ids: Vec<u16>, pattern: String) -> Self {
        Self::leaf(QueryNode::Glob { field_ids, pattern })
    }

    /// Construct a Boolean arena while retaining every clause occurrence.
    #[must_use]
    pub fn boolean(clauses: Vec<BooleanClause>, operator: Option<BooleanOperator>) -> Self {
        if let Some(requested) = clauses
            .iter()
            .find_map(|clause| clause.query.allocation_failure())
        {
            return Self::arena_allocation_failure(requested);
        }
        let mut query = Self {
            nodes: Vec::new(),
            root: QueryNode::Empty,
        };
        let descendants = clauses.iter().fold(0_usize, |count, clause| {
            count.saturating_add(clause.query.nodes.len().saturating_add(1))
        });
        if query.nodes.try_reserve_exact(descendants).is_err() {
            return Self::arena_allocation_failure(descendants);
        }
        let mut flat = Vec::new();
        if flat.try_reserve_exact(clauses.len()).is_err() {
            return Self::arena_allocation_failure(clauses.len());
        }
        for clause in clauses {
            let child = query.append(clause.query);
            flat.push(QueryClause {
                occur: clause.occur,
                query: child,
            });
        }
        query.root = QueryNode::Boolean {
            clauses: flat,
            operator,
        };
        query
    }

    /// Construct a boosted query without recursive ownership.
    #[must_use]
    pub fn boost(query: Self, factor: f32) -> Self {
        if let Some(requested) = query.allocation_failure() {
            return Self::arena_allocation_failure(requested);
        }
        let mut arena = Self {
            nodes: Vec::new(),
            root: QueryNode::Empty,
        };
        if arena
            .nodes
            .try_reserve_exact(query.nodes.len().saturating_add(1))
            .is_err()
        {
            return Self::arena_allocation_failure(query.nodes.len().saturating_add(1));
        }
        let child = arena.append(query);
        arena.root = QueryNode::Boost {
            query: child,
            factor,
        };
        arena
    }

    fn push(&mut self, node: QueryNode) -> QueryNodeId {
        let id = Self::node_id(self.nodes.len());
        debug_assert!(self.nodes.len() < self.nodes.capacity());
        self.nodes.push(node);
        id
    }

    fn append(&mut self, other: Self) -> QueryNodeId {
        if other.nodes.is_empty() {
            match &other.root {
                QueryNode::All => return QueryNodeId::ALL,
                QueryNode::Empty => return QueryNodeId::EMPTY,
                _ => {}
            }
        }
        let base = self.nodes.len();
        let child_root = base.saturating_add(other.nodes.len());
        let remap = |id: QueryNodeId| {
            if id == QueryNodeId::ROOT {
                QueryNodeId(child_root)
            } else if matches!(id, QueryNodeId::ALL | QueryNodeId::EMPTY) {
                id
            } else {
                QueryNodeId(base.saturating_add(id.index()))
            }
        };
        for node in other.nodes {
            self.push(remap_query_node(node, remap));
        }
        self.push(remap_query_node(other.root, remap))
    }

    /// Root node.
    #[must_use]
    pub fn root(&self) -> &QueryNode {
        &self.root
    }

    /// Root node id.
    #[must_use]
    pub const fn root_id(&self) -> QueryNodeId {
        QueryNodeId::ROOT
    }

    /// Node by id.
    #[must_use]
    pub fn node(&self, id: QueryNodeId) -> &QueryNode {
        if id == QueryNodeId::ROOT {
            &self.root
        } else if id == QueryNodeId::ALL {
            &QueryNode::All
        } else if id == QueryNodeId::EMPTY {
            &QueryNode::Empty
        } else {
            &self.nodes[id.index()]
        }
    }

    /// Number of logical nodes, including allocation-free `All` and `Empty`
    /// children represented by sentinel edges.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.iter().chain(std::iter::once(&self.root)).fold(
            self.nodes.len().saturating_add(1),
            |count, node| {
                let sentinels = match node {
                    QueryNode::Boolean { clauses, .. } => clauses
                        .iter()
                        .filter(|clause| {
                            clause.query == QueryNodeId::ALL || clause.query == QueryNodeId::EMPTY
                        })
                        .count(),
                    QueryNode::Boost { query, .. }
                        if *query == QueryNodeId::ALL || *query == QueryNodeId::EMPTY =>
                    {
                        1
                    }
                    _ => 0,
                };
                count.saturating_add(sentinels)
            },
        )
    }

    /// Conservative owned-buffer charge for the dev-only ranked-query cache.
    ///
    /// Visit the complete arena, including nodes disconnected by query
    /// canonicalization. Walking only the root would miss allocations still
    /// retained by an exact-key clone. Overflow saturates and refuses caching.
    #[cfg(any(test, feature = "bench-internals"))]
    pub(crate) fn cache_heap_bytes(&self) -> usize {
        let mut bytes = self
            .nodes
            .capacity()
            .saturating_mul(std::mem::size_of::<QueryNode>());
        for node in self.nodes.iter().chain(std::iter::once(&self.root)) {
            let node_bytes = match node {
                QueryNode::Term { fields, text } => fields
                    .capacity()
                    .saturating_mul(std::mem::size_of::<QueryField>())
                    .saturating_add(text.capacity()),
                QueryNode::Phrase { fields, terms, .. } => {
                    let buffers = fields
                        .capacity()
                        .saturating_mul(std::mem::size_of::<QueryField>())
                        .saturating_add(
                            terms
                                .capacity()
                                .saturating_mul(std::mem::size_of::<PositionedTerm>()),
                        );
                    terms.iter().fold(buffers, |total, term| {
                        total.saturating_add(term.text.capacity())
                    })
                }
                QueryNode::Boolean { clauses, .. } => clauses
                    .capacity()
                    .saturating_mul(std::mem::size_of::<QueryClause>()),
                QueryNode::Range { lower, upper, .. } => {
                    [lower, upper].into_iter().fold(0_usize, |total, bound| {
                        total.saturating_add(match bound {
                            Bound::Included(QueryValue::Str(value))
                            | Bound::Excluded(QueryValue::Str(value)) => value.capacity(),
                            _ => 0,
                        })
                    })
                }
                QueryNode::Set { values, .. } => values.iter().fold(
                    values
                        .capacity()
                        .saturating_mul(std::mem::size_of::<QueryValue>()),
                    |total, value| {
                        total.saturating_add(match value {
                            QueryValue::Str(value) => value.capacity(),
                            QueryValue::I64(_) | QueryValue::U64(_) => 0,
                        })
                    },
                ),
                QueryNode::Glob { field_ids, pattern } => field_ids
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u16>())
                    .saturating_add(pattern.capacity()),
                QueryNode::Empty
                | QueryNode::All
                | QueryNode::AllocationFailure { .. }
                | QueryNode::Boost { .. } => 0,
            };
            bytes = bytes.saturating_add(node_bytes);
        }
        bytes
    }

    fn node_mut(&mut self, id: QueryNodeId) -> &mut QueryNode {
        if id == QueryNodeId::ROOT {
            &mut self.root
        } else {
            &mut self.nodes[id.index()]
        }
    }

    /// Whether this tree is the match-none sentinel.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(self.root(), QueryNode::Empty)
    }

    /// Failed arena reservation carried without masquerading as match-none.
    #[must_use]
    pub fn allocation_failure(&self) -> Option<usize> {
        match &self.root {
            QueryNode::AllocationFailure { requested } => Some(*requested),
            _ => None,
        }
    }
}

fn remap_query_node(
    node: QueryNode,
    remap: impl Fn(QueryNodeId) -> QueryNodeId + Copy,
) -> QueryNode {
    match node {
        QueryNode::Boolean {
            mut clauses,
            operator,
        } => {
            for clause in &mut clauses {
                clause.query = remap(clause.query);
            }
            QueryNode::Boolean { clauses, operator }
        }
        QueryNode::Boost { query, factor } => QueryNode::Boost {
            query: remap(query),
            factor,
        },
        leaf => leaf,
    }
}

/// Outcome of one [`canonicalize_query`] pass (bd-quill-duel-ast-dedup-7hsu).
///
/// Every count is score-neutral by construction: scoring clauses
/// (`Term`/`Phrase`/scoring `Must`/`Should`) are never removed, so oracle
/// conformance on duplicate-term queries is preserved exactly.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct QueryCanonicalizationReport {
    /// Exact-duplicate `MustNot` clauses removed (exclusion is idempotent).
    pub must_not_duplicates_removed: usize,
    /// Reserved for score-neutral positive-filter cleanup. Positive branches
    /// are currently all retained because ancestor boosts affect their score.
    pub filter_duplicates_removed: usize,
    /// Reserved for score-neutral field expansion cleanup. Duplicate scoring
    /// field branches are intentionally retained, so this is currently zero.
    pub duplicate_fields_removed: usize,
    /// Boolean nodes whose occurrence groups were put into the deterministic
    /// `Must`, `Should`, `MustNot` order while preserving construction order
    /// within every group.
    pub boolean_levels_sorted: usize,
    /// Glob nodes whose field list was sorted while retaining duplicates.
    pub glob_fields_canonicalized: usize,
}

/// Rank used to group canonical Boolean children: required, optional,
/// excluded. Within one group, construction order is preserved.
const fn occur_rank(occur: Occur) -> u8 {
    match occur {
        Occur::Must => 0,
        Occur::Should => 1,
        Occur::MustNot => 2,
    }
}

fn push_framed_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&bytes.len().to_be_bytes());
    out.extend_from_slice(bytes);
}

fn push_query_field_key(out: &mut Vec<u8>, field: QueryField) {
    out.extend_from_slice(&field.field_id.to_be_bytes());
    out.extend_from_slice(&field.boost.to_bits().to_be_bytes());
}

fn push_query_value_key(out: &mut Vec<u8>, value: &QueryValue) {
    match value {
        QueryValue::I64(v) => {
            out.push(0);
            out.extend_from_slice(&v.to_be_bytes());
        }
        QueryValue::U64(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_be_bytes());
        }
        QueryValue::Str(text) => {
            out.push(2);
            push_framed_bytes(out, text.as_bytes());
        }
    }
}

fn push_bound_key(out: &mut Vec<u8>, bound: &Bound<QueryValue>) {
    match bound {
        Bound::Included(value) => {
            out.push(0);
            push_query_value_key(out, value);
        }
        Bound::Excluded(value) => {
            out.push(1);
            push_query_value_key(out, value);
        }
        Bound::Unbounded => out.push(2),
    }
}

fn canonical_child_key(keys: &[Vec<u8>], id: QueryNodeId) -> &[u8] {
    if id == QueryNodeId::ALL {
        &[1]
    } else if id == QueryNodeId::EMPTY {
        &[0]
    } else {
        &keys[id.index()]
    }
}

/// Total deterministic structural key for one query subtree. Two subtrees
/// share a key iff they are structurally identical (field ids, boost bits,
/// terms, positions, bounds, values, patterns, and child order-sensitive
/// structure), so the key is safe both for deterministic ordering and for
/// exact-duplicate detection.
fn canonical_sort_key_for_node(node: &QueryNode, keys: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    match node {
        QueryNode::Empty => out.push(0),
        QueryNode::All => out.push(1),
        QueryNode::AllocationFailure { requested } => {
            out.push(9);
            out.extend_from_slice(&requested.to_be_bytes());
        }
        QueryNode::Term { fields, text } => {
            out.push(2);
            out.extend_from_slice(&fields.len().to_be_bytes());
            for field in fields {
                push_query_field_key(&mut out, *field);
            }
            push_framed_bytes(&mut out, text.as_bytes());
        }
        QueryNode::Phrase {
            fields,
            terms,
            slop,
            prefix,
        } => {
            out.push(3);
            out.extend_from_slice(&fields.len().to_be_bytes());
            for field in fields {
                push_query_field_key(&mut out, *field);
            }
            out.extend_from_slice(&terms.len().to_be_bytes());
            for term in terms {
                out.extend_from_slice(&term.position.to_be_bytes());
                push_framed_bytes(&mut out, term.text.as_bytes());
            }
            out.extend_from_slice(&slop.to_be_bytes());
            out.push(u8::from(*prefix));
        }
        QueryNode::Boolean { clauses, operator } => {
            out.push(4);
            out.push(match operator {
                None => 0,
                Some(BooleanOperator::And) => 1,
                Some(BooleanOperator::Or) => 2,
            });
            out.extend_from_slice(&clauses.len().to_be_bytes());
            for clause in clauses {
                out.push(occur_rank(clause.occur));
                push_framed_bytes(&mut out, canonical_child_key(keys, clause.query));
            }
        }
        QueryNode::Range {
            field_id,
            lower,
            upper,
        } => {
            out.push(5);
            out.extend_from_slice(&field_id.to_be_bytes());
            push_bound_key(&mut out, lower);
            push_bound_key(&mut out, upper);
        }
        QueryNode::Set { field_id, values } => {
            out.push(6);
            out.extend_from_slice(&field_id.to_be_bytes());
            out.extend_from_slice(&values.len().to_be_bytes());
            for value in values {
                push_query_value_key(&mut out, value);
            }
        }
        QueryNode::Glob { field_ids, pattern } => {
            out.push(7);
            out.extend_from_slice(&field_ids.len().to_be_bytes());
            for field_id in field_ids {
                out.extend_from_slice(&field_id.to_be_bytes());
            }
            push_framed_bytes(&mut out, pattern.as_bytes());
        }
        QueryNode::Boost {
            query: child,
            factor,
        } => {
            out.push(8);
            out.extend_from_slice(&factor.to_bits().to_be_bytes());
            push_framed_bytes(&mut out, canonical_child_key(keys, *child));
        }
    }
    out
}

#[cfg(test)]
fn canonical_sort_key(query: &Query) -> Vec<u8> {
    let mut keys = Vec::<Vec<u8>>::new();
    if keys.try_reserve_exact(query.nodes.len()).is_err() {
        return Vec::new();
    }
    for node in &query.nodes {
        keys.push(canonical_sort_key_for_node(node, &keys));
    }
    canonical_sort_key_for_node(query.root(), &keys)
}

/// Canonicalize a parsed query tree for deterministic planning and
/// score-neutral deduplication (bd-quill-duel-ast-dedup-7hsu).
///
/// The pass is iterative (bottom-up) and applies three score-neutral rules:
///
/// 1. **Deterministic occurrence groups**: Boolean children are stably grouped
///    as `Must`, `Should`, `MustNot`. Construction order within each group is
///    retained because `f32` score accumulation is not associative and the
///    oracle exposes that order in exact score bits.
/// 2. **`MustNot` dedup**: exact-duplicate exclusion clauses collapse to
///    one; exclusion is idempotent.
/// 3. **Field-list ordering**: `Glob` field ids are sorted without removing
///    duplicates. `Term`/`Phrase` expansions retain exact duplicate branches
///    because each branch contributes to the score.
///
/// Every positive branch is retained, including `All`: an ancestor boost can
/// make apparently unit-score children contribute independently. The scorer
/// owns the narrower effective-unit-`All` collapse because it sees cumulative
/// boosts during lowering.
///
/// Clause-level repetition caps are unnecessary here: `MAX_QUERY_LENGTH`
/// already bounds the source, and this pass only rewrites structure.
/// Idempotent: a second pass is a no-op and returns a zero report.
#[must_use]
pub fn canonicalize_query(query: &mut Query) -> QueryCanonicalizationReport {
    let mut report = QueryCanonicalizationReport::default();
    let mut keys = Vec::<Vec<u8>>::new();
    if keys.try_reserve_exact(query.nodes.len()).is_err() {
        return report;
    }
    for index in 0..query.nodes.len() {
        if let QueryNode::Boolean { clauses, .. } = &mut query.nodes[index] {
            let mut seen_must_not = Vec::<Vec<u8>>::new();
            if seen_must_not.try_reserve_exact(clauses.len()).is_err() {
                return report;
            }
            clauses.retain(|clause| {
                if clause.occur != Occur::MustNot {
                    return true;
                }
                let key = canonical_child_key(&keys, clause.query);
                if seen_must_not
                    .iter()
                    .any(|candidate| candidate.as_slice() == key)
                {
                    report.must_not_duplicates_removed += 1;
                    return false;
                }
                seen_must_not.push(key.to_vec());
                true
            });
            let before = clauses
                .iter()
                .map(|clause| clause.occur)
                .collect::<Vec<_>>();
            clauses.sort_by_key(|clause| occur_rank(clause.occur));
            if before
                != clauses
                    .iter()
                    .map(|clause| clause.occur)
                    .collect::<Vec<_>>()
            {
                report.boolean_levels_sorted += 1;
            }
        } else if let QueryNode::Glob { field_ids, .. } = &mut query.nodes[index] {
            let original = field_ids.clone();
            field_ids.sort_unstable();
            if *field_ids != original {
                report.glob_fields_canonicalized += 1;
            }
        }
        keys.push(canonical_sort_key_for_node(&query.nodes[index], &keys));
    }
    if let QueryNode::Boolean { clauses, .. } = &mut query.root {
        let mut seen_must_not = Vec::<Vec<u8>>::new();
        if seen_must_not.try_reserve_exact(clauses.len()).is_ok() {
            clauses.retain(|clause| {
                if clause.occur != Occur::MustNot {
                    return true;
                }
                let key = canonical_child_key(&keys, clause.query);
                if seen_must_not
                    .iter()
                    .any(|candidate| candidate.as_slice() == key)
                {
                    report.must_not_duplicates_removed += 1;
                    return false;
                }
                seen_must_not.push(key.to_vec());
                true
            });
        }
        let before = clauses
            .iter()
            .map(|clause| clause.occur)
            .collect::<Vec<_>>();
        clauses.sort_by_key(|clause| occur_rank(clause.occur));
        if before
            != clauses
                .iter()
                .map(|clause| clause.occur)
                .collect::<Vec<_>>()
        {
            report.boolean_levels_sorted += 1;
        }
    } else if let QueryNode::Glob { field_ids, .. } = &mut query.root {
        let original = field_ids.clone();
        field_ids.sort_unstable();
        if *field_ids != original {
            report.glob_fields_canonicalized += 1;
        }
    }
    report
}

/// Stable user-facing classification preserved from the incumbent adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum QueryExplanation {
    /// Empty or whitespace-only input.
    Empty,
    /// One whitespace-delimited fragment.
    Simple,
    /// Input wrapped in matching single or double quotes.
    Phrase,
    /// More than one whitespace-delimited fragment.
    Boolean,
}

impl fmt::Display for QueryExplanation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("empty"),
            Self::Simple => formatter.write_str("simple"),
            Self::Phrase => formatter.write_str("phrase"),
            Self::Boolean => formatter.write_str("boolean"),
        }
    }
}

/// Classify a raw query exactly as the shipping explanation surface does.
#[must_use]
pub fn classify_query(query: &str) -> QueryExplanation {
    classify_admitted_query(truncated_prefix(query).0)
}

fn classify_admitted_query(query: &str) -> QueryExplanation {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return QueryExplanation::Empty;
    }
    if (trimmed.starts_with('"') && trimmed.ends_with('"'))
        || (trimmed.starts_with('\'') && trimmed.ends_with('\''))
    {
        return QueryExplanation::Phrase;
    }
    if trimmed.split_whitespace().nth(1).is_none() {
        QueryExplanation::Simple
    } else {
        QueryExplanation::Boolean
    }
}

/// Parser recovery/normalization diagnostic category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryDiagnosticKind {
    /// The query exceeded [`MAX_QUERY_LENGTH`].
    Truncated,
    /// Invalid syntax was repaired or skipped.
    SyntaxRecovery,
    /// A field prefix was not present in the schema.
    UnknownField,
    /// A known field cannot be queried by this parser.
    UnsupportedField,
    /// A fragment emitted no usable query branch.
    DroppedFragment,
    /// A typed range endpoint or set member did not match its schema field.
    InvalidTypedValue,
    /// A boost was malformed or outside the finite non-negative domain.
    InvalidBoost,
    /// Match-all was added to give an all-negative user query complement semantics.
    AllNegativeRepair,
    /// The nesting cap was reached.
    DepthLimit,
    /// A bounded parser or arena allocation could not be reserved.
    AllocationFailure,
    /// An analyzed term exceeded [`MAX_TERM_BYTES`], so the branch that
    /// required it was lowered to match-nothing.
    ///
    /// The analyzer drops the oversized term and the branch cannot be
    /// satisfied without it, so the lowering is a silent change in meaning
    /// rather than a repair: the query still parses, and it can no longer
    /// match. Every other lowering of that severity announces itself here, and
    /// until this variant existed this one did not — a consumer reading the
    /// diagnostics stream could not distinguish "matched nothing" from
    /// "lowered to match nothing".
    ///
    /// [`MAX_TERM_BYTES`]: crate::grimoire::MAX_TERM_BYTES
    TermLengthLimit,
}

/// One best-effort parse diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryDiagnostic {
    /// Stable diagnostic category.
    pub kind: QueryDiagnosticKind,
    /// Human-readable contract explanation.
    pub message: String,
    /// Source byte offset, when tied to a fragment.
    pub byte_offset: Option<usize>,
    /// Source fragment, when useful and bounded by the query cap.
    pub fragment: Option<String>,
}

/// Complete output of a lenient parse.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedQuery {
    /// Recovered engine-neutral tree.
    pub query: Query,
    /// Incumbent-compatible explanation classification.
    pub explanation: QueryExplanation,
    /// Ordered recovery/truncation diagnostics.
    pub diagnostics: Vec<QueryDiagnostic>,
    /// Whether the input was truncated before lexing.
    pub was_truncated: bool,
}

/// Maximum raw-query bytes admitted by the dev-only CASS observation boundary.
///
/// Shipping parsing still admits [`MAX_QUERY_LENGTH`] Unicode scalar values.
/// This separate byte cap prevents a conformance caller from retaining an
/// arbitrarily large pre-truncation witness.
#[cfg(any(test, feature = "conformance-internals"))]
pub const MAX_CASS_OBSERVATION_RAW_QUERY_BYTES: usize = 1_048_576;

/// Maximum number of exact filter values admitted by one CASS observation.
#[cfg(any(test, feature = "conformance-internals"))]
pub const MAX_CASS_OBSERVATION_FILTER_VALUES: usize = 4_096;

/// Maximum bytes admitted for any individual exact filter value.
#[cfg(any(test, feature = "conformance-internals"))]
pub const MAX_CASS_OBSERVATION_FILTER_VALUE_BYTES: usize = 4_096;

/// Maximum aggregate bytes admitted across all exact filter values.
#[cfg(any(test, feature = "conformance-internals"))]
pub const MAX_CASS_OBSERVATION_FILTER_BYTES: usize = 1_048_576;

/// One token consumed by the native CASS grammar, including its source offset.
///
/// This is an evidence boundary rather than a second lexer: values are projected
/// from the private token stream that [`CassQueryParser`] actually lowers. Text
/// is intentionally retained here only in memory; durable gauntlet artifacts
/// must redact it before persistence.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(any(test, feature = "conformance-internals"))]
pub enum CassQueryToken {
    /// A term operand and its starting UTF-8 byte offset.
    Term { text: String, byte_offset: usize },
    /// A quoted phrase operand and its opening-quote byte offset.
    Phrase { text: String, byte_offset: usize },
    /// An explicit conjunction.
    And { byte_offset: usize },
    /// An explicit disjunction.
    Or { byte_offset: usize },
    /// An explicit or prefix negation.
    Not { byte_offset: usize },
    /// A group-opening parenthesis.
    LParen { byte_offset: usize },
    /// A group-closing parenthesis.
    RParen { byte_offset: usize },
}

/// Complete in-memory witness emitted by the real native CASS parser.
///
/// `parsed` is exactly the value returned by [`CassQueryParser::parse`]. The
/// additional fields expose the parser's actual token stream and the named
/// CASS sanitization transform so a conformance adapter does not reconstruct
/// either value from the source corpus.
#[derive(Debug, Clone, PartialEq)]
#[cfg(any(test, feature = "conformance-internals"))]
pub struct CassParsedQueryObservation {
    /// Lowered query tree, classification, diagnostics, and truncation state.
    pub parsed: ParsedQuery,
    /// Shipping CASS sanitization applied to the admitted query prefix.
    pub sanitized_query: String,
    /// Exact query prefix admitted to the shipping parser.
    pub admitted_query: String,
    /// Ordered tokens consumed by the native grammar.
    pub tokens: Vec<CassQueryToken>,
}

/// A bounded CASS observation request was rejected before witness allocation.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
#[cfg(any(test, feature = "conformance-internals"))]
pub enum CassQueryObservationError {
    /// One request dimension exceeded its fixed conformance-only cap.
    #[error("CASS observation field {field} has size {actual}, exceeding limit {limit}")]
    BoundExceeded {
        /// Stable request dimension.
        field: &'static str,
        /// Observed size, saturated to `usize::MAX` on arithmetic overflow.
        actual: usize,
        /// Maximum admitted size.
        limit: usize,
    },
}

/// Invalid schema configuration for the shipping default parser.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum QueryParserConfigError {
    /// The schema violates the dense-ID descriptor contract.
    #[error("query schema {schema} is invalid: {detail}")]
    InvalidSchema {
        /// Schema diagnostic name.
        schema: &'static str,
        /// Descriptor validation detail.
        detail: String,
    },
    /// A mandatory default field is absent.
    #[error("default query field {field} is absent from schema {schema}")]
    MissingDefaultField {
        /// Schema diagnostic name.
        schema: &'static str,
        /// Missing field name.
        field: &'static str,
    },
    /// A mandatory default field is not default-analyzed text.
    #[error("default query field {field} in schema {schema} is not default-analyzed text")]
    InvalidDefaultField {
        /// Schema diagnostic name.
        schema: &'static str,
        /// Invalid field name.
        field: &'static str,
    },
}

/// A posting-list capability an operator needs from every field it names.
///
/// Centralizing this (`bd-vmpb`) keeps capability knowledge in one table rather
/// than scattering `positions: true` special cases through lowering, so a new
/// operator cannot silently bypass the check: it must declare what it reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexCapability {
    /// The operator reads a position list, so the field must be indexed with
    /// `positions: true`.
    Positions,
}

impl fmt::Display for IndexCapability {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Positions => formatter.write_str("positions"),
        }
    }
}

/// A query names an operator the index cannot serve on that field.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum QueryCapabilityError {
    /// The query arena could not reserve its bounded node storage.
    #[error("query arena could not reserve {requested} entries")]
    ArenaAllocation {
        /// Requested arena entry count.
        requested: usize,
    },
    /// A position-dependent operator named a field indexed without positions.
    #[error(
        "operator {operator} requires {capability} on field {field} of schema {schema}, \
         which is indexed without them"
    )]
    PositionsRequired {
        /// Schema diagnostic name.
        schema: &'static str,
        /// Field the operator named, by schema name where resolvable.
        field: String,
        /// Operator that requires the capability.
        operator: QueryExplanation,
        /// Capability the operator requires.
        capability: IndexCapability,
    },
}

#[cfg(test)]
std::thread_local! {
    pub(super) static CAPABILITY_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Capabilities `query` requires that `schema` does not provide.
///
/// Position-independent operators — `Term`, `Range`, `Set`, `Glob`, `Boolean`,
/// `Boost`, `All`, `Empty` — never read a position list and are therefore valid
/// against a positionless index, matching and ranking identically to a
/// positioned one over the same documents. Only `Phrase` consumes positions.
///
/// A single-term phrase is exempt on purpose: it degenerates to a term match
/// and reads no positions, which is the same rule lowering already applies.
///
/// # Errors
///
/// Returns [`QueryCapabilityError::PositionsRequired`] naming the schema, the
/// field, and the operator — never a bare "unsupported query".
pub fn validate_index_capabilities(
    query: &Query,
    schema: SchemaDescriptor,
) -> Result<(), QueryCapabilityError> {
    #[cfg(test)]
    CAPABILITY_SCANS.with(|scans| scans.set(scans.get() + 1));
    let mut pending = Vec::new();
    if pending.try_reserve_exact(query.node_count()).is_err() {
        return Err(QueryCapabilityError::ArenaAllocation {
            requested: query.node_count(),
        });
    }
    pending.push(query.root_id());
    while let Some(node_id) = pending.pop() {
        match query.node(node_id) {
            QueryNode::AllocationFailure { requested } => {
                return Err(QueryCapabilityError::ArenaAllocation {
                    requested: *requested,
                });
            }
            QueryNode::Phrase { fields, terms, .. } if terms.len() >= 2 => {
                for field in fields {
                    let descriptor = schema
                        .fields
                        .iter()
                        .find(|candidate| candidate.id == field.field_id);
                    let positioned = matches!(
                        descriptor.map(|descriptor| descriptor.kind),
                        Some(FieldKind::Text {
                            positions: true,
                            ..
                        })
                    );
                    if !positioned {
                        return Err(QueryCapabilityError::PositionsRequired {
                            schema: schema.name,
                            field: descriptor.map_or_else(
                                || format!("#{}", field.field_id),
                                |descriptor| descriptor.name.to_owned(),
                            ),
                            operator: QueryExplanation::Phrase,
                            capability: IndexCapability::Positions,
                        });
                    }
                }
            }
            QueryNode::Boolean { clauses, .. } => {
                pending.extend(clauses.iter().rev().map(|clause| clause.query));
            }
            QueryNode::Boost { query: child, .. } => pending.push(*child),
            QueryNode::Empty
            | QueryNode::All
            | QueryNode::Term { .. }
            | QueryNode::Phrase { .. }
            | QueryNode::Range { .. }
            | QueryNode::Set { .. }
            | QueryNode::Glob { .. } => {}
        }
    }
    Ok(())
}

/// Escape every colon in free text that does not end one of `schema`'s field
/// names, so code identifiers and URLs stay literal.
///
/// The lenient parser reads `HashMap::new` or `https://x` as `field:value`
/// with an unknown field and drops the fragment. A real field prefix keeps
/// its meaning (`title:rust`, also after a group or negation), `name::x` is
/// never a field prefix, quoted phrases and typed literals are left alone,
/// and an escape the caller already wrote is kept, so applying this twice
/// changes nothing.
/// Search consumers call it on user text; the parser itself is unchanged.
#[must_use]
pub fn escape_unknown_field_colons(query: &str, schema: SchemaDescriptor) -> Cow<'_, str> {
    if !query.contains(':') {
        return Cow::Borrowed(query);
    }
    let mut escaped_query: Option<String> = None;
    let mut copied = 0;
    let mut field_start = Some(0);
    let mut after_whitespace = false;
    let mut operand_start = true;
    let mut quote = None;
    let mut escaped = false;
    let mut typed_end = 0;
    for (index, ch) in query.char_indices() {
        if index < typed_end {
            continue;
        }
        if escaped {
            escaped = false;
            continue;
        }
        if let Some(delimiter) = quote {
            if ch == '\\' {
                escaped = true;
            } else if ch == delimiter {
                quote = None;
            }
            continue;
        }
        if after_whitespace && !ch.is_whitespace() {
            // Preserve whitespace around a field separator and before its
            // value. Otherwise this is the start of a new lexical operand.
            if ch != ':' && !(operand_start && field_start.is_none()) {
                field_start = Some(index);
                operand_start = true;
            }
            after_whitespace = false;
        }
        if operand_start
            && let Some((_, length)) = comparison_operator(query, index)
            && (field_start.is_none() || field_prefix(query, index).is_none())
        {
            // Comparison bounds are bare fragments, even when they start
            // with a quote or contain colons. Match the lexer's field-prefix
            // precedence and copy the bound without opening phrase context.
            typed_end = scan_fragment_end(query, skip_whitespace(query, index + length));
            field_start = Some(typed_end);
            continue;
        }
        match ch {
            '[' | '{' if operand_start => {
                // Range/set contents have their own quote and escape grammar.
                // Copy exactly the span the lexer consumes, then begin its
                // next operand even when no whitespace separates them.
                typed_end = typed_close(query, index).map_or(query.len(), |(end, _)| end + 1);
                field_start = Some(typed_end);
                operand_start = true;
            }
            '\\' => {
                escaped = true;
                operand_start = false;
            }
            '"' | '\'' if operand_start => {
                quote = Some(ch);
                field_start = None;
                operand_start = false;
            }
            '(' | ')' => {
                field_start = Some(index + ch.len_utf8());
                operand_start = true;
            }
            '+' | '-' if operand_start && field_start.is_some() => {
                field_start = Some(index + ch.len_utf8());
            }
            ':' => {
                // Use the lexer's field grammar, not a suffix after a dash,
                // plus sign, escaped space or embedded quote in a bare word.
                let field = field_start
                    .and_then(|start| field_prefix(query, start))
                    .is_some_and(|(name, end)| {
                        if end != index + 1 || query[end..].starts_with(':') {
                            return false;
                        }
                        let name = unescape_field_name(name);
                        schema.fields.iter().any(|field| field.name == name)
                    });
                if !field {
                    let output = escaped_query.get_or_insert_with(|| {
                        String::with_capacity(query.len().saturating_add(8))
                    });
                    output.push_str(&query[copied..index]);
                    output.push('\\');
                    copied = index;
                }
                field_start = None;
                operand_start = field;
            }
            _ if ch.is_whitespace() => after_whitespace = true,
            _ => operand_start = false,
        }
    }
    // Keep unchanged fields, phrases and already escaped literals borrowed.
    // Allocate output only when an escape is required, then copy original
    // byte spans once rather than inserting into a growing string repeatedly.
    let Some(mut escaped_query) = escaped_query else {
        return Cow::Borrowed(query);
    };
    escaped_query.push_str(&query[copied..]);
    Cow::Owned(escaped_query)
}

/// Shipping lenient parser for the default `[content, title^2]` expansion.
#[derive(Debug, Clone, Copy)]
pub struct DefaultQueryParser {
    schema: SchemaDescriptor,
    default_fields: [QueryField; 2],
}

impl DefaultQueryParser {
    /// Bind the parser to a schema containing default-analyzed `content` and
    /// `title` fields.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when either mandatory field is missing or
    /// uses a non-default analyzer.
    pub fn new(schema: SchemaDescriptor) -> Result<Self, QueryParserConfigError> {
        schema
            .validate()
            .map_err(|error| QueryParserConfigError::InvalidSchema {
                schema: schema.name,
                detail: error.to_string(),
            })?;
        let content = required_default_field(schema, CONTENT_FIELD_NAME)?;
        let title = required_default_field(schema, TITLE_FIELD_NAME)?;
        Ok(Self {
            schema,
            default_fields: [
                QueryField::new(content.id, 1.0),
                QueryField::new(title.id, TITLE_BOOST),
            ],
        })
    }

    /// Parse arbitrary user input without returning a syntax error.
    #[must_use]
    pub fn parse(&self, query: &str) -> ParsedQuery {
        self.parse_lenient(query)
    }

    /// Explicitly named alias emphasizing that syntax never becomes a search
    /// failure.
    #[must_use]
    pub fn parse_lenient(&self, query: &str) -> ParsedQuery {
        let (query, was_truncated) = truncated_prefix(query);
        let mut diagnostics = Vec::new();
        if was_truncated {
            emit_diagnostic(
                &mut diagnostics,
                QueryDiagnostic {
                    kind: QueryDiagnosticKind::Truncated,
                    message: format!("query truncated to {MAX_QUERY_LENGTH} Unicode scalar values"),
                    byte_offset: Some(query.len()),
                    fragment: None,
                },
            );
        }

        let explanation = classify_admitted_query(query);
        let mut tokens = lex(query, &mut diagnostics);
        peel_redundant_outer_groups(&mut tokens);
        let mut grammar = Grammar {
            parser: *self,
            tokens,
            cursor: 0,
            diagnostics,
            lowered_atoms: Vec::new(),
            field_scopes: Vec::new(),
            allocation_failure: None,
        };
        grammar.lower_primary_tokens();
        grammar.collapse_groups();
        grammar.recover_leading_binary_operators();
        let mut parsed = grammar.parse_expression();
        grammar.recover_trailing_tokens();
        if let Some(requested) = parsed
            .as_ref()
            .and_then(|node| node.dedup_key.allocation_failure())
        {
            grammar.allocation_failure("query syntax arena", requested);
        }
        if grammar.allocation_failure.is_none() {
            if let Some(node) = parsed.as_mut() {
                rewrite_parser_syntax(node);
                trim_parser_dropped(&mut node.query, &node.dedup_key);
                // PROTOTYPE (bd-1i4j4): tantivy preserves Should nesting and
                // evaluates it with generic unions, so full flattening broke
                // f32 association parity on every unfielded multi-term shape.
                // Only the flatten's SEMANTIC duty survives: parser-dropped
                // fragments leave empty groups behind, and refusal surfaces
                // key on the collapsed Empty root.
                collapse_degenerate_groups(&mut node.query);
            }
            repair_root_all_negative(&mut parsed, &mut grammar);
        }

        let query = grammar.allocation_failure.map_or_else(
            || parsed.map_or_else(Query::empty, |node| node.query),
            Query::arena_allocation_failure,
        );
        if let Some(requested) = query.allocation_failure() {
            if !grammar
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::AllocationFailure)
            {
                grammar.push_diagnostic(QueryDiagnostic {
                    kind: QueryDiagnosticKind::AllocationFailure,
                    message: format!("query arena could not reserve {requested} entries"),
                    byte_offset: None,
                    fragment: None,
                });
            }
        }
        ParsedQuery {
            query,
            explanation,
            diagnostics: grammar.diagnostics,
            was_truncated,
        }
    }
}

fn required_default_field(
    schema: SchemaDescriptor,
    name: &'static str,
) -> Result<FieldDescriptor, QueryParserConfigError> {
    let Some(field) = schema.fields.iter().find(|field| field.name == name) else {
        return Err(QueryParserConfigError::MissingDefaultField {
            schema: schema.name,
            field: name,
        });
    };
    // Positions are deliberately NOT required here (`bd-vmpb`). A position-free
    // text index is a valid, smaller, faster configuration: every
    // position-independent operator — bare term, prefix, boolean, range, set,
    // glob — matches and ranks identically with or without them, because none
    // of them reads a position list. Requiring `positions: true` to *construct*
    // the parser made a positionless schema unqueryable end to end, so
    // `DefaultQueryParser::new` failed before any query could be parsed and the
    // QG positions_off fixture aborted the whole matrix run.
    //
    // What a default field genuinely requires is the intended analyzer, so the
    // term text a query produces matches the term text indexing produced.
    // Position-dependent operators are rejected later and precisely, by
    // [`validate_index_capabilities`], which names the offending field and
    // operator instead of disabling the schema wholesale.
    if !matches!(
        field.kind,
        FieldKind::Text {
            analyzer: AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams,
            ..
        }
    ) {
        return Err(QueryParserConfigError::InvalidDefaultField {
            schema: schema.name,
            field: name,
        });
    }
    Ok(*field)
}

/// Return the character-safe prefix accepted by the parser and log truncation.
#[must_use]
pub fn truncate_query(query: &str) -> &str {
    let (prefix, was_truncated) = truncated_prefix(query);
    if was_truncated {
        tracing::warn!(
            target: crate::tracing_conventions::TARGET,
            phase = crate::tracing_conventions::ARGUS_QUERY,
            query_len = query.len(),
            "query truncated to MAX_QUERY_LENGTH"
        );
    }
    prefix
}

fn truncated_prefix(query: &str) -> (&str, bool) {
    if query.len() <= MAX_QUERY_LENGTH {
        return (query, false);
    }
    query
        .char_indices()
        .nth(MAX_QUERY_LENGTH)
        .map_or((query, false), |(end, _)| (&query[..end], true))
}

fn emit_diagnostic(diagnostics: &mut Vec<QueryDiagnostic>, diagnostic: QueryDiagnostic) {
    tracing::warn!(
        target: crate::tracing_conventions::TARGET,
        phase = crate::tracing_conventions::ARGUS_QUERY,
        "lenient query parse diagnostic"
    );
    diagnostics.push(diagnostic);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtomDelimiter {
    None,
    SingleQuotes,
    DoubleQuotes,
}

impl AtomDelimiter {
    const fn from_quote(delimiter: char) -> Self {
        match delimiter {
            '\'' => Self::SingleQuotes,
            '"' => Self::DoubleQuotes,
            _ => Self::None,
        }
    }

    const fn is_quoted(self) -> bool {
        !matches!(self, Self::None)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AtomToken {
    raw: String,
    field: Option<String>,
    delimiter: AtomDelimiter,
    slop: u32,
    prefix: bool,
    boost: Option<String>,
    byte_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RangeToken {
    field: Option<String>,
    lower: String,
    upper: String,
    lower_inclusive: bool,
    upper_inclusive: bool,
    boost: Option<String>,
    byte_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SetToken {
    field: Option<String>,
    values: Vec<String>,
    boost: Option<String>,
    byte_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SyntaxNodeId(usize);

impl SyntaxNodeId {
    const ROOT: Self = Self(usize::MAX);

    const fn index(self) -> usize {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SyntaxNode {
    Atom {
        field: Option<String>,
        raw: String,
        delimiter: AtomDelimiter,
        slop: u32,
        prefix: bool,
    },
    Range {
        field: Option<String>,
        lower: String,
        upper: String,
        lower_inclusive: bool,
        upper_inclusive: bool,
    },
    Set {
        field: Option<String>,
        values: Vec<String>,
    },
    Regex {
        field: Option<String>,
        pattern: String,
    },
    LoweredAway(SyntaxNodeId),
    Boolean(Vec<(Option<Occur>, SyntaxNodeId)>),
    Boost {
        query: SyntaxNodeId,
        factor_bits: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SyntaxKey {
    nodes: Vec<SyntaxNode>,
    root: SyntaxNode,
    allocation_failure: Option<usize>,
}

impl SyntaxKey {
    fn leaf(root: SyntaxNode) -> Self {
        Self {
            nodes: Vec::new(),
            root,
            allocation_failure: None,
        }
    }

    fn empty_boolean() -> Self {
        Self::leaf(SyntaxNode::Boolean(Vec::new()))
    }

    const fn root_id() -> SyntaxNodeId {
        SyntaxNodeId::ROOT
    }

    fn node(&self, id: SyntaxNodeId) -> &SyntaxNode {
        if id == SyntaxNodeId::ROOT {
            &self.root
        } else {
            &self.nodes[id.index()]
        }
    }

    fn node_mut(&mut self, id: SyntaxNodeId) -> &mut SyntaxNode {
        if id == SyntaxNodeId::ROOT {
            &mut self.root
        } else {
            &mut self.nodes[id.index()]
        }
    }

    fn push(&mut self, node: SyntaxNode) -> SyntaxNodeId {
        debug_assert!(self.nodes.len() < self.nodes.capacity());
        let id = SyntaxNodeId(self.nodes.len());
        self.nodes.push(node);
        id
    }

    const fn allocation_failure(&self) -> Option<usize> {
        self.allocation_failure
    }

    fn append(&mut self, other: Self) -> SyntaxNodeId {
        let base = self.nodes.len();
        let child_root = base.saturating_add(other.nodes.len());
        let remap = |id: SyntaxNodeId| {
            if id == SyntaxNodeId::ROOT {
                SyntaxNodeId(child_root)
            } else {
                SyntaxNodeId(base.saturating_add(id.index()))
            }
        };
        for node in other.nodes {
            self.push(remap_syntax_node(node, remap));
        }
        self.push(remap_syntax_node(other.root, remap))
    }

    fn boolean(keys: Vec<(Option<Occur>, Self)>) -> Self {
        let mut syntax = Self::empty_boolean();
        if let Some(requested) = keys.iter().find_map(|(_, key)| key.allocation_failure()) {
            syntax.allocation_failure = Some(requested);
            return syntax;
        }
        let descendants = keys.iter().fold(0_usize, |count, (_, key)| {
            count.saturating_add(key.nodes.len().saturating_add(1))
        });
        if syntax.nodes.try_reserve_exact(descendants).is_err() {
            syntax.allocation_failure = Some(descendants);
            return syntax;
        }
        let mut children = Vec::new();
        if children.try_reserve_exact(keys.len()).is_err() {
            syntax.allocation_failure = Some(keys.len());
            return syntax;
        }
        for (occur, key) in keys {
            let child = syntax.append(key);
            children.push((occur, child));
        }
        syntax.root = SyntaxNode::Boolean(children);
        syntax
    }

    fn boost(query: Self, factor_bits: u64) -> Self {
        if query.allocation_failure().is_some() {
            return query;
        }
        let mut syntax = Self::empty_boolean();
        if syntax
            .nodes
            .try_reserve_exact(query.nodes.len().saturating_add(1))
            .is_err()
        {
            syntax.allocation_failure = Some(query.nodes.len().saturating_add(1));
            return syntax;
        }
        let child = syntax.append(query);
        syntax.root = SyntaxNode::Boost {
            query: child,
            factor_bits,
        };
        syntax
    }

    fn mark_lowered_away(&mut self) {
        let mut current = Self::root_id();
        while let SyntaxNode::Boost { query, .. } = self.node(current) {
            current = *query;
        }
        if self.nodes.try_reserve_exact(1).is_err() {
            self.allocation_failure = Some(1);
            return;
        }
        if current == SyntaxNodeId::ROOT {
            let child = std::mem::replace(&mut self.root, SyntaxNode::Boolean(Vec::new()));
            let child = self.push(child);
            self.root = SyntaxNode::LoweredAway(child);
        } else {
            let child = std::mem::replace(
                &mut self.nodes[current.index()],
                SyntaxNode::Boolean(Vec::new()),
            );
            let child = self.push(child);
            self.nodes[current.index()] = SyntaxNode::LoweredAway(child);
        }
    }
}

fn remap_syntax_node(
    node: SyntaxNode,
    remap: impl Fn(SyntaxNodeId) -> SyntaxNodeId + Copy,
) -> SyntaxNode {
    match node {
        SyntaxNode::LoweredAway(query) => SyntaxNode::LoweredAway(remap(query)),
        SyntaxNode::Boolean(mut keys) => {
            for (_, child) in &mut keys {
                *child = remap(*child);
            }
            SyntaxNode::Boolean(keys)
        }
        SyntaxNode::Boost { query, factor_bits } => SyntaxNode::Boost {
            query: remap(query),
            factor_bits,
        },
        leaf => leaf,
    }
}

fn take_syntax_key(slot: &mut SyntaxKey) -> SyntaxKey {
    std::mem::replace(slot, SyntaxKey::empty_boolean())
}

fn boost_syntax_key(query: SyntaxKey, raw: Option<&str>) -> SyntaxKey {
    let Some(raw) = raw else {
        return query;
    };
    let Some(factor) = raw.parse::<f64>().ok().filter(|factor| *factor >= 0.0) else {
        return query;
    };
    if parse_boost_factor(raw).is_none() {
        return query;
    }
    if (factor - 1.0).abs() <= f64::EPSILON {
        query
    } else {
        SyntaxKey::boost(query, factor.to_bits())
    }
}

#[allow(clippy::cast_possible_truncation)]
fn empty_query_for_syntax(syntax: &SyntaxKey) -> Query {
    if let Some(requested) = syntax.allocation_failure() {
        return Query::arena_allocation_failure(requested);
    }
    let mut factors = Vec::new();
    if factors
        .try_reserve_exact(syntax.nodes.len().saturating_add(1))
        .is_err()
    {
        return Query::arena_allocation_failure(syntax.nodes.len().saturating_add(1));
    }
    let mut current = SyntaxKey::root_id();
    loop {
        match syntax.node(current) {
            SyntaxNode::LoweredAway(child) => current = *child,
            SyntaxNode::Boost { query, factor_bits } => {
                factors.push(*factor_bits);
                current = *query;
            }
            SyntaxNode::Atom { .. }
            | SyntaxNode::Range { .. }
            | SyntaxNode::Set { .. }
            | SyntaxNode::Regex { .. }
            | SyntaxNode::Boolean(_) => break,
        }
    }
    let mut query = Query::empty();
    for factor_bits in factors.into_iter().rev() {
        // Tantivy parses boost syntax as f64, then lowers it to the f32 scoring
        // domain. Preserve that intentional narrowing, including overflow to
        // infinity, for differential parity.
        let factor = f64::from_bits(factor_bits) as f32;
        // Bit-exact, not approximate: `1.0_f32` has exactly one encoding, so
        // this is the same predicate as `factor != 1.0` for every input,
        // including NaN and the signed zeroes, without inviting an epsilon.
        if factor.to_bits() != 1.0_f32.to_bits() {
            query = Query::boost(query, factor);
        }
    }
    query
}

fn mark_syntax_lowered_away(mut syntax: SyntaxKey) -> SyntaxKey {
    syntax.mark_lowered_away();
    syntax
}

fn range_dedup_key(token: &RangeToken) -> SyntaxKey {
    boost_syntax_key(
        SyntaxKey::leaf(SyntaxNode::Range {
            field: token.field.clone(),
            lower: token.lower.clone(),
            upper: token.upper.clone(),
            lower_inclusive: token.lower != "*" && token.lower_inclusive,
            upper_inclusive: token.upper != "*" && token.upper_inclusive,
        }),
        token.boost.as_deref(),
    )
}

fn set_dedup_key(token: &SetToken) -> SyntaxKey {
    boost_syntax_key(
        SyntaxKey::leaf(SyntaxNode::Set {
            field: token.field.clone(),
            values: token.values.clone(),
        }),
        token.boost.as_deref(),
    )
}

fn atom_dedup_key(atom: &AtomToken) -> SyntaxKey {
    boost_syntax_key(
        SyntaxKey::leaf(SyntaxNode::Atom {
            field: atom.field.clone(),
            raw: atom.raw.clone(),
            delimiter: atom.delimiter,
            slop: atom.slop,
            prefix: atom.prefix,
        }),
        atom.boost.as_deref(),
    )
}

fn atom_cache_key(atom: &AtomToken) -> Option<String> {
    if atom
        .boost
        .as_deref()
        .is_some_and(|raw| parse_boost_factor(raw).is_none())
    {
        None
    } else {
        Some(format!("{atom:?}"))
    }
}

fn parse_boost_factor(raw: &str) -> Option<f32> {
    let (integer, fraction) = raw
        .split_once('.')
        .map_or((raw, None), |(integer, fraction)| (integer, Some(fraction)));
    if integer.is_empty()
        || !integer.bytes().all(|byte| byte.is_ascii_digit())
        || fraction.is_some_and(|fraction| {
            fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit())
        })
    {
        return None;
    }
    raw.parse::<f32>()
        .ok()
        .filter(|factor| factor.is_finite() && *factor >= 0.0)
}

#[derive(Debug, Clone, PartialEq)]
enum LexToken {
    Atom(AtomToken),
    Range(RangeToken),
    Set(SetToken),
    UnsupportedRegex {
        byte_offset: usize,
        field: Option<String>,
        pattern: String,
        boost: Option<String>,
    },
    Dropped(usize),
    And(usize),
    Or(usize),
    Not(usize),
    Plus(usize),
    Minus(usize),
    Lowered {
        node: ParsedNode,
        byte_offset: usize,
    },
    LeftParen {
        byte_offset: usize,
        field: Option<String>,
    },
    RightParen {
        byte_offset: usize,
        boost: Option<String>,
    },
}

/// Normalize depth-inert wrappers around the whole token stream before
/// precedence parsing.
///
/// Balanced unfielded, unboosted wrappers are removed. A pure chain of
/// identical unboosted field scopes keeps one innermost wrapper so it still
/// supplies the field to otherwise-unqualified leaves. Both rules avoid
/// charging semantically redundant depth against the parser limit without
/// weakening recovery for genuinely nested Boolean structure.
fn peel_redundant_outer_groups(tokens: &mut Vec<LexToken>) {
    peel_redundant_same_field_outer_scopes(tokens);

    let mut peel_count = tokens
        .iter()
        .take_while(|token| matches!(token, LexToken::LeftParen { field: None, .. }))
        .count();
    if peel_count == 0 {
        return;
    }

    let token_count = tokens.len();
    let mut depth = 0_usize;
    for (index, token) in tokens.iter().enumerate() {
        match token {
            LexToken::LeftParen { .. } => depth += 1,
            LexToken::RightParen { boost, .. } => {
                if depth == 0 {
                    return;
                }
                if depth <= peel_count && (index != token_count - depth || boost.is_some()) {
                    peel_count = depth - 1;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    if depth != 0 || peel_count == 0 {
        return;
    }

    tokens.drain(..peel_count);
    tokens.truncate(tokens.len() - peel_count);
}

/// Collapse a pure whole-stream chain of one field scope, including any
/// unfielded groups interleaved with it.
///
/// One fielded wrapper is retained: it still supplies the field scope to
/// otherwise-unqualified leaves. The interleaved unfielded groups need no
/// replacement because a group inside a field scope already inherits it, so
/// `content:((x))`, `(content:(x))` and `content:(content:(x))` all denote the
/// same query as `content:(x)` — which is exactly why charging them against the
/// depth limit turned a valid query into match-none.
///
/// A chain mixing two DIFFERENT field scopes is not inert and is refused, as is
/// an unbalanced nested body, a boost on the closing suffix, an unmatched
/// closure, or material outside that suffix; those leave the stream untouched
/// for ordinary parser recovery.
fn peel_redundant_same_field_outer_scopes(tokens: &mut Vec<LexToken>) {
    if !matches!(tokens.first(), Some(LexToken::LeftParen { .. })) {
        return;
    }
    let opening_count = tokens
        .iter()
        .take_while(|token| matches!(token, LexToken::LeftParen { .. }))
        .count();
    if opening_count < 2 {
        return;
    }
    let opening = &tokens[..opening_count];

    // The retained wrapper must be a FIELDED one. Keeping whichever opener
    // happened to be innermost would silently drop the scope when that opener
    // is an unfielded group, turning a field-scoped query into a default-field
    // one — a wrong answer rather than a refused one.
    let Some(scope_index) = opening
        .iter()
        .position(|token| matches!(token, LexToken::LeftParen { field: Some(_), .. }))
    else {
        // A wholly unfielded run is the other normalization's job.
        return;
    };
    let LexToken::LeftParen {
        field: Some(field), ..
    } = &opening[scope_index]
    else {
        return;
    };
    let uniform_scope = opening.iter().all(|token| match token {
        LexToken::LeftParen { field: None, .. } => true,
        LexToken::LeftParen {
            field: Some(candidate),
            ..
        } => candidate == field,
        _ => false,
    });
    if !uniform_scope {
        return;
    }

    let Some(body_end) = tokens.len().checked_sub(opening_count) else {
        return;
    };
    if body_end <= opening_count
        || tokens[body_end..]
            .iter()
            .any(|token| !matches!(token, LexToken::RightParen { boost: None, .. }))
    {
        return;
    }

    // Nested Boolean structure inside the repeated scopes does not make those
    // scopes meaningful: retaining one identical fielded wrapper preserves the
    // field inherited by every unqualified leaf. Prove that the body is
    // independently balanced before removing any outer pair so malformed input
    // still reaches the parser's ordinary recovery unchanged.
    let mut body_depth = 0_usize;
    for token in &tokens[opening_count..body_end] {
        match token {
            LexToken::LeftParen { .. } => body_depth += 1,
            LexToken::RightParen { .. } => {
                if body_depth == 0 {
                    return;
                }
                body_depth -= 1;
            }
            _ => {}
        }
    }
    if body_depth != 0 {
        return;
    }

    let retained = tokens[scope_index].clone();
    let peel_count = opening_count - 1;
    tokens.drain(..opening_count);
    tokens.insert(0, retained);
    tokens.truncate(tokens.len() - peel_count);
}

impl LexToken {
    const fn byte_offset(&self) -> usize {
        match self {
            Self::Atom(atom) => atom.byte_offset,
            Self::Range(token) => token.byte_offset,
            Self::Set(token) => token.byte_offset,
            Self::UnsupportedRegex {
                byte_offset: offset,
                ..
            }
            | Self::Dropped(offset)
            | Self::And(offset)
            | Self::Or(offset)
            | Self::Not(offset)
            | Self::Plus(offset)
            | Self::Minus(offset) => *offset,
            Self::Lowered { byte_offset, .. } => *byte_offset,
            Self::LeftParen { byte_offset, .. } | Self::RightParen { byte_offset, .. } => {
                *byte_offset
            }
        }
    }

    const fn can_start_operand(&self) -> bool {
        matches!(
            self,
            Self::Atom(_)
                | Self::Range(_)
                | Self::Set(_)
                | Self::UnsupportedRegex { .. }
                | Self::Dropped(_)
                | Self::Not(_)
                | Self::Plus(_)
                | Self::Minus(_)
                | Self::Lowered { .. }
                | Self::LeftParen { .. }
        )
    }
}

fn lex(query: &str, diagnostics: &mut Vec<QueryDiagnostic>) -> Vec<LexToken> {
    let mut tokens = Vec::new();
    let mut cursor = 0;
    let mut open_groups = 0_usize;

    while cursor < query.len() {
        let Some(ch) = query[cursor..].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            cursor += ch.len_utf8();
            continue;
        }

        if let Some((field, value_start)) = field_prefix(query, cursor) {
            let value_start = skip_whitespace(query, value_start);
            if query[value_start..].starts_with('(') {
                tokens.push(LexToken::LeftParen {
                    byte_offset: value_start,
                    field: Some(unescape_field_name(field)),
                });
                open_groups += 1;
                cursor = value_start + 1;
                continue;
            }
            if let Some(delimiter) = query[value_start..]
                .chars()
                .next()
                .filter(|candidate| matches!(candidate, '"' | '\''))
            {
                let (atom, next) = lex_quoted(
                    query,
                    value_start,
                    delimiter,
                    Some(unescape_field_name(field)),
                    diagnostics,
                );
                tokens.push(LexToken::Atom(atom));
                cursor = next;
                continue;
            }
            if matches!(query[value_start..].chars().next(), Some('[' | '{')) {
                let (token, next) =
                    lex_typed_range(query, cursor, Some(field), value_start, diagnostics);
                if let Some(token) = token {
                    tokens.push(token);
                } else {
                    tokens.push(LexToken::Dropped(cursor));
                }
                cursor = next;
                continue;
            }
            if let Some(open_offset) = set_open_offset(query, value_start) {
                let (token, next) =
                    lex_typed_set(query, cursor, Some(field), open_offset, diagnostics);
                if let Some(token) = token {
                    tokens.push(token);
                } else {
                    tokens.push(LexToken::Dropped(cursor));
                }
                cursor = next;
                continue;
            }
            if comparison_operator(query, value_start).is_some() {
                let (token, next) =
                    lex_comparison_range(query, cursor, Some(field), value_start, diagnostics);
                if let Some(token) = token {
                    tokens.push(token);
                } else {
                    tokens.push(LexToken::Dropped(cursor));
                }
                cursor = next;
                continue;
            }

            let end = scan_fragment_end(query, value_start);
            let fragment = &query[value_start..end];
            let (raw, boost, trailing_boost) = split_boost(fragment);
            if let Some(relative) = trailing_boost {
                emit_trailing_boost_diagnostic(diagnostics, value_start + relative);
            }
            let raw = unescape_fragment(raw).0;
            if is_regex_fragment(&raw) {
                emit_regex_diagnostic(diagnostics, cursor);
                tokens.push(unsupported_regex_token(
                    cursor,
                    Some(unescape_field_name(field)),
                    &raw,
                    boost,
                ));
            } else {
                tokens.push(LexToken::Atom(AtomToken {
                    raw,
                    field: Some(unescape_field_name(field)),
                    delimiter: AtomDelimiter::None,
                    slop: 0,
                    prefix: false,
                    boost: boost.map(str::to_owned),
                    byte_offset: cursor,
                }));
            }
            cursor = end;
            continue;
        }

        if matches!(ch, '[' | '{') {
            let (token, next) = lex_typed_range(query, cursor, None, cursor, diagnostics);
            if let Some(token) = token {
                tokens.push(token);
            } else {
                tokens.push(LexToken::Dropped(cursor));
            }
            cursor = next;
            continue;
        }
        if let Some(open_offset) = set_open_offset(query, cursor) {
            let (token, next) = lex_typed_set(query, cursor, None, open_offset, diagnostics);
            if let Some(token) = token {
                tokens.push(token);
            } else {
                tokens.push(LexToken::Dropped(cursor));
            }
            cursor = next;
            continue;
        }
        if comparison_operator(query, cursor).is_some() {
            let (token, next) = lex_comparison_range(query, cursor, None, cursor, diagnostics);
            if let Some(token) = token {
                tokens.push(token);
            } else {
                tokens.push(LexToken::Dropped(cursor));
            }
            cursor = next;
            continue;
        }

        match ch {
            '(' => {
                tokens.push(LexToken::LeftParen {
                    byte_offset: cursor,
                    field: None,
                });
                open_groups += 1;
                cursor += 1;
                continue;
            }
            ')' => {
                let (boost, next) = lex_boost_suffix(query, cursor + 1, diagnostics);
                if open_groups == 0 {
                    emit_diagnostic(
                        diagnostics,
                        QueryDiagnostic {
                            kind: QueryDiagnosticKind::SyntaxRecovery,
                            message: "syntax recovery: unmatched closing parenthesis dropped"
                                .to_owned(),
                            byte_offset: Some(cursor),
                            fragment: None,
                        },
                    );
                    tokens.push(LexToken::Dropped(cursor));
                    break;
                }
                tokens.push(LexToken::RightParen {
                    byte_offset: cursor,
                    boost,
                });
                open_groups -= 1;
                cursor = next;
                continue;
            }
            '+' => {
                tokens.push(LexToken::Plus(cursor));
                cursor += 1;
                continue;
            }
            '-' => {
                tokens.push(LexToken::Minus(cursor));
                cursor += 1;
                continue;
            }
            '"' | '\'' => {
                let (atom, next) = lex_quoted(query, cursor, ch, None, diagnostics);
                tokens.push(LexToken::Atom(atom));
                cursor = next;
                continue;
            }
            _ => {}
        }

        let end = scan_fragment_end(query, cursor);
        let fragment = &query[cursor..end];
        let field: Option<String> = None;
        let value = fragment;
        let value_offset = cursor;
        let (raw, boost, trailing_boost) = split_boost(value);
        if let Some(relative) = trailing_boost {
            emit_trailing_boost_diagnostic(diagnostics, value_offset + relative);
        }
        let (raw, raw_was_escaped) = unescape_fragment(raw);
        if is_regex_fragment(&raw) {
            emit_regex_diagnostic(diagnostics, cursor);
            tokens.push(unsupported_regex_token(cursor, None, &raw, boost));
            cursor = end;
            continue;
        }
        let operator_has_ascii_space = query.as_bytes().get(end) == Some(&b' ');
        let token = if field.is_none() && boost.is_none() && !raw_was_escaped {
            match raw.as_str() {
                "AND" if operator_has_ascii_space => LexToken::And(cursor),
                "OR" if operator_has_ascii_space => LexToken::Or(cursor),
                "NOT" if operator_has_ascii_space => LexToken::Not(cursor),
                _ => LexToken::Atom(AtomToken {
                    raw,
                    field,
                    delimiter: AtomDelimiter::None,
                    slop: 0,
                    prefix: false,
                    boost: None,
                    byte_offset: cursor,
                }),
            }
        } else {
            LexToken::Atom(AtomToken {
                raw,
                field,
                delimiter: AtomDelimiter::None,
                slop: 0,
                prefix: false,
                boost: boost.map(str::to_owned),
                byte_offset: cursor,
            })
        };
        tokens.push(token);
        cursor = end;
    }

    if tokens.len() == 1 {
        let replacement = match &tokens[0] {
            LexToken::And(offset) => Some(operator_atom("AND", *offset)),
            LexToken::Or(offset) => Some(operator_atom("OR", *offset)),
            LexToken::Not(offset) => {
                emit_diagnostic(
                    diagnostics,
                    QueryDiagnostic {
                        kind: QueryDiagnosticKind::SyntaxRecovery,
                        message: "syntax recovery: standalone NOT retained as a literal".to_owned(),
                        byte_offset: Some(*offset),
                        fragment: None,
                    },
                );
                Some(operator_atom("NOT", *offset))
            }
            _ => None,
        };
        if let Some(replacement) = replacement {
            tokens[0] = replacement;
        }
    }

    tokens
}

fn field_prefix(query: &str, start: usize) -> Option<(&str, usize)> {
    let first = query[start..].chars().next()?;
    if first == '-' || (first != '\\' && is_field_special(first)) {
        return None;
    }
    let mut escaped = false;
    let mut field_end = None;
    for (relative, ch) in query[start..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == ':' {
            let colon = start + relative;
            let end = field_end.map_or(colon, |end| start + end);
            return (end > start).then_some((&query[start..end], colon + 1));
        }
        if is_field_special(ch) && ch != ' ' {
            return None;
        }
        if ch.is_whitespace() {
            field_end.get_or_insert(relative);
            continue;
        }
        if field_end.is_some() {
            break;
        }
    }
    None
}

fn is_field_special(ch: char) -> bool {
    matches!(
        ch,
        '+' | '^'
            | '`'
            | ':'
            | '{'
            | '}'
            | '"'
            | '\''
            | '['
            | ']'
            | '('
            | ')'
            | '!'
            | '\\'
            | '*'
            | ' '
    )
}

fn unescape_field_name(field: &str) -> String {
    let mut value = String::with_capacity(field.len());
    let mut escaped = false;
    for ch in field.chars() {
        if escaped {
            if !is_field_special(ch) {
                value.push('\\');
            }
            value.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else {
            value.push(ch);
        }
    }
    if escaped {
        value.push('\\');
    }
    value
}

fn skip_whitespace(query: &str, mut cursor: usize) -> usize {
    while let Some(ch) = query[cursor..].chars().next() {
        if !ch.is_whitespace() {
            break;
        }
        cursor += ch.len_utf8();
    }
    cursor
}

fn set_open_offset(query: &str, start: usize) -> Option<usize> {
    let rest = query.get(start..)?.strip_prefix("IN")?;
    let after_in = start + 2;
    if !rest.chars().next().is_some_and(char::is_whitespace) {
        return None;
    }
    let open = skip_whitespace(query, after_in);
    query[open..].starts_with('[').then_some(open)
}

fn lex_typed_range(
    query: &str,
    byte_offset: usize,
    field: Option<&str>,
    open_offset: usize,
    diagnostics: &mut Vec<QueryDiagnostic>,
) -> (Option<LexToken>, usize) {
    let lower_inclusive = query.as_bytes().get(open_offset) == Some(&b'[');
    let (close_offset, upper_inclusive, missing_close) = typed_close(query, open_offset).map_or(
        (query.len(), lower_inclusive, true),
        |(offset, inclusive)| (offset, inclusive, false),
    );
    if missing_close {
        emit_typed_syntax_diagnostic(
            diagnostics,
            byte_offset,
            "syntax recovery: unterminated typed range retained to end of query",
        );
    }
    let interior = query[open_offset + 1..close_offset].trim();
    let Some(parts) = split_set_values(interior) else {
        emit_typed_syntax_diagnostic(
            diagnostics,
            byte_offset,
            "syntax recovery: malformed typed range dropped",
        );
        return (
            None,
            close_offset.saturating_add(usize::from(!missing_close)),
        );
    };
    let (lower, upper) = match parts.as_slice() {
        [lower, separator, upper] if separator == "TO" => (lower.clone(), upper.clone()),
        [lower, separator] if separator == "TO" => {
            emit_typed_syntax_diagnostic(
                diagnostics,
                byte_offset,
                "syntax recovery: typed range missing upper bound",
            );
            (lower.clone(), "*".to_owned())
        }
        [lower, upper] => {
            emit_typed_syntax_diagnostic(
                diagnostics,
                byte_offset,
                "syntax recovery: typed range missing keyword `TO`",
            );
            (lower.clone(), upper.clone())
        }
        [lower] => {
            emit_typed_syntax_diagnostic(
                diagnostics,
                byte_offset,
                "syntax recovery: typed range missing keyword `TO` and upper bound",
            );
            (lower.clone(), "*".to_owned())
        }
        _ => {
            emit_typed_syntax_diagnostic(
                diagnostics,
                byte_offset,
                "syntax recovery: typed range requires `lower TO upper`",
            );
            return (
                None,
                close_offset.saturating_add(usize::from(!missing_close)),
            );
        }
    };
    let after_close = close_offset.saturating_add(usize::from(!missing_close));
    let (boost, next) = lex_boost_suffix(query, after_close, diagnostics);
    (
        Some(LexToken::Range(RangeToken {
            field: field.map(unescape_field_name),
            lower,
            upper,
            lower_inclusive,
            upper_inclusive,
            boost,
            byte_offset,
        })),
        next,
    )
}

fn lex_typed_set(
    query: &str,
    byte_offset: usize,
    field: Option<&str>,
    open_offset: usize,
    diagnostics: &mut Vec<QueryDiagnostic>,
) -> (Option<LexToken>, usize) {
    let (close_offset, closed_with_bracket, missing_close) = typed_close(query, open_offset)
        .map_or((query.len(), true, true), |(offset, bracket)| {
            (offset, bracket, false)
        });
    if missing_close {
        emit_typed_syntax_diagnostic(
            diagnostics,
            byte_offset,
            "syntax recovery: unterminated typed set retained to end of query",
        );
    }
    if !missing_close && !closed_with_bracket {
        emit_typed_syntax_diagnostic(
            diagnostics,
            byte_offset,
            "syntax recovery: typed set requires square brackets",
        );
        return (None, close_offset + 1);
    }
    let after_close = close_offset.saturating_add(usize::from(!missing_close));
    let Some(values) = split_set_values(&query[open_offset + 1..close_offset]) else {
        emit_typed_syntax_diagnostic(
            diagnostics,
            byte_offset,
            "syntax recovery: malformed typed set dropped",
        );
        return (None, after_close);
    };
    let (boost, next) = lex_boost_suffix(query, after_close, diagnostics);
    (
        Some(LexToken::Set(SetToken {
            field: field.map(unescape_field_name),
            values,
            boost,
            byte_offset,
        })),
        next,
    )
}

fn split_set_values(interior: &str) -> Option<Vec<String>> {
    let mut values = Vec::new();
    let mut current = String::new();
    let mut delimiter = None;
    let mut escaped = false;
    let mut token_started = false;
    for ch in interior.chars() {
        if escaped {
            if delimiter.is_none() && !is_query_escape(ch) {
                current.push('\\');
            }
            current.push(ch);
            escaped = false;
            token_started = true;
        } else if ch == '\\' {
            escaped = true;
            token_started = true;
        } else if let Some(quote) = delimiter {
            if ch == quote {
                delimiter = None;
            } else {
                current.push(ch);
            }
        } else if matches!(ch, '"' | '\'') {
            delimiter = Some(ch);
            token_started = true;
        } else if ch == ',' {
            current.push(ch);
            token_started = true;
        } else if ch.is_whitespace() {
            if token_started {
                values.push(std::mem::take(&mut current));
                token_started = false;
            }
        } else {
            current.push(ch);
            token_started = true;
        }
    }
    if escaped || delimiter.is_some() {
        return None;
    }
    if token_started {
        values.push(current);
    }
    Some(values)
}

fn comparison_operator(query: &str, start: usize) -> Option<(&'static str, usize)> {
    for operator in [">=", "<=", ">", "<"] {
        if query[start..].starts_with(operator) {
            return Some((operator, operator.len()));
        }
    }
    None
}

fn lex_comparison_range(
    query: &str,
    byte_offset: usize,
    field: Option<&str>,
    operator_offset: usize,
    diagnostics: &mut Vec<QueryDiagnostic>,
) -> (Option<LexToken>, usize) {
    let Some((operator, operator_len)) = comparison_operator(query, operator_offset) else {
        return (None, operator_offset);
    };
    let value_start = skip_whitespace(query, operator_offset + operator_len);
    let end = scan_fragment_end(query, value_start);
    let (value, boost, trailing_boost) = split_boost(&query[value_start..end]);
    if let Some(relative) = trailing_boost {
        emit_trailing_boost_diagnostic(diagnostics, value_start + relative);
    }
    if value.is_empty() {
        emit_typed_syntax_diagnostic(
            diagnostics,
            byte_offset,
            "syntax recovery: comparison range requires a bound",
        );
        return (None, end);
    }
    let value = unescape_fragment(value).0;
    let (lower, upper, lower_inclusive, upper_inclusive) = match operator {
        ">" => (value, "*".to_owned(), false, false),
        ">=" => (value, "*".to_owned(), true, false),
        "<" => ("*".to_owned(), value, false, false),
        "<=" => ("*".to_owned(), value, false, true),
        _ => return (None, end),
    };
    (
        Some(LexToken::Range(RangeToken {
            field: field.map(unescape_field_name),
            lower,
            upper,
            lower_inclusive,
            upper_inclusive,
            boost: boost.map(str::to_owned),
            byte_offset,
        })),
        end,
    )
}

fn typed_close(query: &str, open_offset: usize) -> Option<(usize, bool)> {
    let mut delimiter = None;
    let mut escaped = false;
    for (relative, ch) in query[open_offset + 1..].char_indices() {
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if let Some(quote) = delimiter {
            if ch == quote {
                delimiter = None;
            }
        } else if matches!(ch, '"' | '\'') {
            delimiter = Some(ch);
        } else if matches!(ch, ']' | '}') {
            return Some((open_offset + 1 + relative, ch == ']'));
        }
    }
    None
}

fn emit_typed_syntax_diagnostic(
    diagnostics: &mut Vec<QueryDiagnostic>,
    byte_offset: usize,
    message: &str,
) {
    emit_diagnostic(
        diagnostics,
        QueryDiagnostic {
            kind: QueryDiagnosticKind::SyntaxRecovery,
            message: message.to_owned(),
            byte_offset: Some(byte_offset),
            fragment: None,
        },
    );
}

fn lex_boost_suffix(
    query: &str,
    start: usize,
    diagnostics: &mut Vec<QueryDiagnostic>,
) -> (Option<String>, usize) {
    if query.as_bytes().get(start) != Some(&b'^') {
        return (None, start);
    }
    let end = scan_fragment_end(query, start);
    let suffix = &query[start + 1..end];
    let (boost, trailing) = split_boost_component(suffix);
    if let Some(relative) = trailing {
        emit_trailing_boost_diagnostic(diagnostics, start + 1 + relative);
    }
    (Some(boost.to_owned()), end)
}

fn emit_trailing_boost_diagnostic(diagnostics: &mut Vec<QueryDiagnostic>, byte_offset: usize) {
    emit_diagnostic(
        diagnostics,
        QueryDiagnostic {
            kind: QueryDiagnosticKind::SyntaxRecovery,
            message: "syntax recovery: trailing boost suffix dropped".to_owned(),
            byte_offset: Some(byte_offset),
            fragment: None,
        },
    );
}

fn is_regex_fragment(raw: &str) -> bool {
    raw.starts_with('/')
}

fn unsupported_regex_token(
    byte_offset: usize,
    field: Option<String>,
    raw: &str,
    boost: Option<&str>,
) -> LexToken {
    let pattern = raw.strip_prefix('/').unwrap_or(raw);
    let pattern = pattern.strip_suffix('/').unwrap_or(pattern);
    LexToken::UnsupportedRegex {
        byte_offset,
        field,
        pattern: pattern.replace("\\/", "/"),
        boost: boost.map(str::to_owned),
    }
}

fn emit_regex_diagnostic(diagnostics: &mut Vec<QueryDiagnostic>, byte_offset: usize) {
    emit_diagnostic(
        diagnostics,
        QueryDiagnostic {
            kind: QueryDiagnosticKind::DroppedFragment,
            message: "unsupported regular-expression query dropped".to_owned(),
            byte_offset: Some(byte_offset),
            fragment: None,
        },
    );
}

fn operator_atom(raw: &str, byte_offset: usize) -> LexToken {
    LexToken::Atom(AtomToken {
        raw: raw.to_owned(),
        field: None,
        delimiter: AtomDelimiter::None,
        slop: 0,
        prefix: false,
        boost: None,
        byte_offset,
    })
}

fn scan_fragment_end(query: &str, start: usize) -> usize {
    let mut escaped = false;
    for (relative, ch) in query[start..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch.is_whitespace() || matches!(ch, '(' | ')') {
            return start + relative;
        }
    }
    query.len()
}

fn unescape_fragment(fragment: &str) -> (String, bool) {
    let mut value = String::with_capacity(fragment.len());
    let mut escaped = false;
    let mut had_escape = false;
    for ch in fragment.chars() {
        if escaped {
            if !is_query_escape(ch) {
                value.push('\\');
            }
            value.push(ch);
            escaped = false;
            had_escape = true;
        } else if ch == '\\' {
            escaped = true;
        } else {
            value.push(ch);
        }
    }
    had_escape |= escaped;
    (value, had_escape)
}

fn is_query_escape(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '^' | '`' | ':' | '[' | ']' | '{' | '}' | '"' | '\'' | '(' | ')' | '\\' | '-'
        )
}

fn lex_quoted(
    query: &str,
    quote_offset: usize,
    delimiter: char,
    field: Option<String>,
    diagnostics: &mut Vec<QueryDiagnostic>,
) -> (AtomToken, usize) {
    let content_start = quote_offset + delimiter.len_utf8();
    let mut raw = String::new();
    let mut cursor = content_start;
    let mut escaped = false;
    let mut terminated = false;
    while let Some(ch) = query[cursor..].chars().next() {
        cursor += ch.len_utf8();
        if escaped {
            raw.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == delimiter {
            terminated = true;
            break;
        } else {
            raw.push(ch);
        }
    }
    if escaped {
        raw.push('\\');
    }
    if !terminated {
        emit_diagnostic(
            diagnostics,
            QueryDiagnostic {
                kind: QueryDiagnosticKind::SyntaxRecovery,
                message: "syntax recovery: unterminated quoted fragment".to_owned(),
                byte_offset: Some(quote_offset),
                fragment: Some(raw.clone()),
            },
        );
    }

    let suffix_start = cursor;
    let suffix_end = scan_fragment_end(query, suffix_start);
    let suffix = &query[suffix_start..suffix_end];
    let parsed_suffix = parse_phrase_suffix(suffix);
    if let Some(relative) = parsed_suffix.recovery_offset {
        let byte_offset = suffix_start + relative;
        if parsed_suffix.trailing_boost {
            emit_trailing_boost_diagnostic(diagnostics, byte_offset);
        } else {
            emit_typed_syntax_diagnostic(
                diagnostics,
                byte_offset,
                if parsed_suffix.relex_suffix {
                    "syntax recovery: unsupported phrase suffix retained as a separate fragment"
                } else {
                    "syntax recovery: unsupported phrase suffix dropped"
                },
            );
        }
    }
    let next = if parsed_suffix.relex_suffix {
        suffix_start
    } else {
        suffix_end
    };
    (
        AtomToken {
            raw,
            field,
            delimiter: AtomDelimiter::from_quote(delimiter),
            slop: parsed_suffix.slop,
            prefix: parsed_suffix.prefix,
            boost: parsed_suffix.boost.map(str::to_owned),
            byte_offset: quote_offset,
        },
        next,
    )
}

struct ParsedPhraseSuffix<'a> {
    slop: u32,
    prefix: bool,
    boost: Option<&'a str>,
    recovery_offset: Option<usize>,
    trailing_boost: bool,
    relex_suffix: bool,
}

fn parse_phrase_suffix(suffix: &str) -> ParsedPhraseSuffix<'_> {
    let mut slop = 0;
    let mut prefix = false;
    let mut consumed = 0;
    if suffix.starts_with('*') {
        prefix = true;
        consumed = 1;
    } else if let Some(rest) = suffix.strip_prefix('~') {
        let digit_count = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digit_count != 0 {
            let Ok(parsed_slop) = rest[..digit_count].parse() else {
                return ParsedPhraseSuffix {
                    slop,
                    prefix,
                    boost: None,
                    recovery_offset: Some(0),
                    trailing_boost: false,
                    relex_suffix: true,
                };
            };
            slop = parsed_slop;
            consumed = 1 + digit_count;
        } else {
            return ParsedPhraseSuffix {
                slop,
                prefix,
                boost: None,
                recovery_offset: Some(0),
                trailing_boost: false,
                relex_suffix: true,
            };
        }
    }
    let rest = &suffix[consumed..];
    if let Some(boost_suffix) = rest.strip_prefix('^') {
        let (boost, trailing) = split_boost_component(boost_suffix);
        if let Some(relative) = trailing {
            return ParsedPhraseSuffix {
                slop,
                prefix,
                boost: Some(boost),
                recovery_offset: Some(consumed + 1 + relative),
                trailing_boost: true,
                relex_suffix: false,
            };
        }
        return ParsedPhraseSuffix {
            slop,
            prefix,
            boost: Some(boost_suffix),
            recovery_offset: None,
            trailing_boost: false,
            relex_suffix: false,
        };
    }
    ParsedPhraseSuffix {
        slop,
        prefix,
        boost: None,
        recovery_offset: (!rest.is_empty()).then_some(consumed),
        trailing_boost: false,
        relex_suffix: false,
    }
}

fn find_unescaped(fragment: &str, needle: char) -> Option<usize> {
    let mut escaped = false;
    for (offset, ch) in fragment.char_indices() {
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == needle {
            return Some(offset);
        }
    }
    None
}

fn split_boost(fragment: &str) -> (&str, Option<&str>, Option<usize>) {
    let Some(first) = find_unescaped(fragment, '^').filter(|offset| *offset != 0) else {
        return (fragment, None, None);
    };
    let suffix = &fragment[first + 1..];
    let (boost, trailing) = split_boost_component(suffix);
    (
        &fragment[..first],
        Some(boost),
        trailing.map(|offset| first + 1 + offset),
    )
}

fn split_boost_component(suffix: &str) -> (&str, Option<usize>) {
    let syntax_end = find_unescaped(suffix, '^').unwrap_or(suffix.len());
    let candidate = &suffix[..syntax_end];
    let integer_digits = candidate.bytes().take_while(u8::is_ascii_digit).count();
    if integer_digits == 0 {
        return (
            candidate,
            (syntax_end != suffix.len()).then_some(syntax_end),
        );
    }

    let mut valid_end = integer_digits;
    if candidate.as_bytes().get(integer_digits) == Some(&b'.') {
        let fraction_digits = candidate[integer_digits + 1..]
            .bytes()
            .take_while(u8::is_ascii_digit)
            .count();
        if fraction_digits != 0 {
            valid_end = integer_digits + 1 + fraction_digits;
        }
    }
    let trailing = if valid_end != candidate.len() {
        Some(valid_end)
    } else {
        (syntax_end != suffix.len()).then_some(syntax_end)
    };
    (&candidate[..valid_end], trailing)
}

fn trim_typed_literal(raw: &str) -> &str {
    if raw.len() >= 2 {
        let bytes = raw.as_bytes();
        if matches!(
            (bytes.first(), bytes.last()),
            (Some(&b'"'), Some(&b'"')) | (Some(&b'\''), Some(&b'\''))
        ) {
            return &raw[1..raw.len() - 1];
        }
    }
    raw
}

#[derive(Debug, Clone, PartialEq)]
struct ParsedNode {
    query: Query,
    occur: Option<Occur>,
    from_not: bool,
    dedup_key: SyntaxKey,
}

struct Grammar {
    parser: DefaultQueryParser,
    tokens: Vec<LexToken>,
    cursor: usize,
    diagnostics: Vec<QueryDiagnostic>,
    lowered_atoms: Vec<(String, Option<Query>)>,
    field_scopes: Vec<String>,
    allocation_failure: Option<usize>,
}

impl Grammar {
    fn allocation_node(&mut self, resource: &'static str, count: usize) -> ParsedNode {
        self.allocation_failure(resource, count);
        ParsedNode {
            query: Query::arena_allocation_failure(count),
            occur: None,
            from_not: false,
            dedup_key: SyntaxKey::empty_boolean(),
        }
    }

    fn allocation_failure(&mut self, resource: &'static str, count: usize) {
        if self.allocation_failure.is_none() {
            self.allocation_failure = Some(count);
        }
        self.drop_with_diagnostic(
            QueryDiagnosticKind::AllocationFailure,
            &format!("could not reserve {count} entries for {resource}"),
            self.peek().map_or(0, LexToken::byte_offset),
            None,
        );
    }

    fn lower_primary_tokens(&mut self) {
        let token_count = self.tokens.len();
        let group_count = self
            .tokens
            .iter()
            .filter(|token| matches!(token, LexToken::LeftParen { .. }))
            .count();
        let mut scoped_groups = Vec::new();
        if scoped_groups.try_reserve_exact(group_count).is_err()
            || self.field_scopes.try_reserve_exact(group_count).is_err()
            || self.lowered_atoms.try_reserve_exact(token_count).is_err()
        {
            self.allocation_failure("query parser scratch", token_count.max(group_count));
            self.tokens.clear();
            return;
        }

        self.cursor = 0;
        while let Some(token) = self.peek().cloned() {
            match token {
                LexToken::LeftParen { field, .. } => {
                    let scoped = field.is_some();
                    if let Some(field) = field {
                        self.field_scopes.push(field);
                    }
                    scoped_groups.push(scoped);
                    self.cursor += 1;
                }
                LexToken::RightParen { .. } => {
                    if scoped_groups.pop() == Some(true) {
                        let _ = self.field_scopes.pop();
                    }
                    self.cursor += 1;
                }
                LexToken::Atom(_)
                | LexToken::Range(_)
                | LexToken::Set(_)
                | LexToken::UnsupportedRegex { .. }
                | LexToken::Dropped(_) => {
                    let token_index = self.cursor;
                    let byte_offset = token.byte_offset();
                    let lowered = self.parse_primary();
                    self.tokens[token_index] =
                        lowered.map_or(LexToken::Dropped(byte_offset), |node| LexToken::Lowered {
                            node,
                            byte_offset,
                        });
                }
                LexToken::And(_)
                | LexToken::Or(_)
                | LexToken::Not(_)
                | LexToken::Plus(_)
                | LexToken::Minus(_)
                | LexToken::Lowered { .. } => self.cursor += 1,
            }
        }
        self.cursor = 0;
        self.field_scopes.clear();
    }

    fn push_group_token(&mut self, tokens: &mut Vec<LexToken>, token: LexToken) -> bool {
        if tokens.len() == tokens.capacity() && tokens.try_reserve(1).is_err() {
            self.allocation_failure("query group tokens", tokens.len().saturating_add(1));
            return false;
        }
        tokens.push(token);
        true
    }

    fn parse_flat_tokens(&mut self, tokens: Vec<LexToken>) -> Option<ParsedNode> {
        let saved_tokens = std::mem::replace(&mut self.tokens, tokens);
        let saved_cursor = std::mem::replace(&mut self.cursor, 0);
        self.recover_leading_binary_operators();
        let parsed = self.parse_expression();
        self.recover_trailing_tokens();
        self.tokens = saved_tokens;
        self.cursor = saved_cursor;
        parsed
    }

    fn collapsed_group_token(
        &mut self,
        tokens: Vec<LexToken>,
        byte_offset: usize,
        boost: Option<&str>,
        close_offset: usize,
    ) -> LexToken {
        let Some(mut node) = self.parse_flat_tokens(tokens) else {
            return LexToken::Dropped(byte_offset);
        };
        node.query = self.apply_raw_boost(node.query, boost, close_offset, None);
        node.dedup_key = boost_syntax_key(node.dedup_key, boost);
        LexToken::Lowered { node, byte_offset }
    }

    fn collapse_groups(&mut self) {
        struct GroupFrame {
            tokens: Vec<LexToken>,
            byte_offset: usize,
        }

        let input = std::mem::take(&mut self.tokens);
        let group_count = input
            .iter()
            .filter(|token| matches!(token, LexToken::LeftParen { .. }))
            .count();
        let mut frames = Vec::new();
        if frames.try_reserve_exact(group_count).is_err() {
            self.allocation_failure("query group frames", group_count);
            return;
        }
        let mut current = Vec::new();
        for token in input {
            match token {
                LexToken::LeftParen { byte_offset, .. } => {
                    frames.push(GroupFrame {
                        tokens: current,
                        byte_offset,
                    });
                    current = Vec::new();
                }
                LexToken::RightParen { byte_offset, boost } => {
                    let Some(frame) = frames.pop() else {
                        if !self.push_group_token(
                            &mut current,
                            LexToken::RightParen { byte_offset, boost },
                        ) {
                            self.tokens.clear();
                            return;
                        }
                        continue;
                    };
                    let token = self.collapsed_group_token(
                        current,
                        frame.byte_offset,
                        boost.as_deref(),
                        byte_offset,
                    );
                    current = frame.tokens;
                    if !self.push_group_token(&mut current, token) {
                        self.tokens.clear();
                        return;
                    }
                }
                token => {
                    if !self.push_group_token(&mut current, token) {
                        self.tokens.clear();
                        return;
                    }
                }
            }
        }
        while let Some(frame) = frames.pop() {
            self.syntax_diagnostic_at(
                "syntax recovery: missing closing parenthesis",
                frame.byte_offset,
            );
            let token =
                self.collapsed_group_token(current, frame.byte_offset, None, frame.byte_offset);
            current = frame.tokens;
            if !self.push_group_token(&mut current, token) {
                self.tokens.clear();
                return;
            }
        }
        self.tokens = current;
        self.cursor = 0;
    }

    fn recover_leading_binary_operators(&mut self) {
        while matches!(self.peek(), Some(LexToken::And(_) | LexToken::Or(_))) {
            let offset = self.peek().map_or(0, LexToken::byte_offset);
            self.cursor += 1;
            self.syntax_diagnostic_at("syntax recovery: leading Boolean operator dropped", offset);
        }
    }

    fn recover_operator_as_operand(&mut self) -> bool {
        let Some((raw, offset)) = self.peek().and_then(|token| match token {
            LexToken::And(offset) => Some(("AND", *offset)),
            LexToken::Or(offset) => Some(("OR", *offset)),
            _ => None,
        }) else {
            return false;
        };
        self.tokens[self.cursor] = operator_atom(raw, offset);
        self.syntax_diagnostic_at(
            "syntax recovery: repeated Boolean operator retained as a literal",
            offset,
        );
        true
    }

    fn parse_expression(&mut self) -> Option<ParsedNode> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Option<ParsedNode> {
        let mut top_nodes = Vec::new();
        let mut top_operands = 0_usize;
        let mut run_nodes = Vec::new();
        let mut run_operands = 0_usize;
        let mut run_explicit = false;
        let mut joined_from_explicit_or = false;
        let node_bound = self.tokens.len();
        if top_nodes.try_reserve_exact(node_bound).is_err()
            || run_nodes.try_reserve_exact(node_bound).is_err()
        {
            return Some(self.allocation_node("Boolean parser nodes", node_bound));
        }

        loop {
            if !self.peek().is_some_and(LexToken::can_start_operand) {
                break;
            }
            run_operands += 1;
            let mut node = self.parse_and();
            let joined_to_explicit_or = matches!(self.peek(), Some(LexToken::Or(_)));
            if let Some(node) = node.as_mut()
                && node.occur == Some(Occur::MustNot)
                && (joined_from_explicit_or || joined_to_explicit_or)
            {
                wrap_direct_negative_or_operand(node);
            }
            if let Some(node) = node {
                run_nodes.push(node);
            }
            if let Some(LexToken::Or(offset)) = self.peek() {
                let offset = *offset;
                self.cursor += 1;
                if !self.peek().is_some_and(LexToken::can_start_operand)
                    && !self.recover_operator_as_operand()
                {
                    self.syntax_diagnostic_at("syntax recovery: OR has no right operand", offset);
                    break;
                }
                run_explicit = true;
                joined_from_explicit_or = true;
            } else if !self.peek().is_some_and(LexToken::can_start_operand) {
                break;
            } else {
                joined_from_explicit_or = false;
                Self::flush_or_run(
                    &mut top_nodes,
                    &mut top_operands,
                    &mut run_nodes,
                    &mut run_operands,
                    &mut run_explicit,
                );
                if run_nodes.try_reserve_exact(node_bound).is_err() {
                    return Some(self.allocation_node("Boolean parser run", node_bound));
                }
            }
        }

        if top_operands == 0 {
            // The whole chain is one run — a pure explicit-OR chain, a pure
            // implicit chain, or a single operand. Keep the historical flat
            // combination, including its same-level duplicate-retention rule.
            return combine_or(run_nodes, run_operands, run_explicit);
        }
        Self::flush_or_run(
            &mut top_nodes,
            &mut top_operands,
            &mut run_nodes,
            &mut run_operands,
            &mut run_explicit,
        );
        combine_or(top_nodes, top_operands, false)
    }

    /// Close one explicit-`OR` run at an implicit-adjacency boundary.
    ///
    /// The pinned grammar nests an explicit `OR` expression as its own node
    /// beneath the implicit disjunction, so its operands live one level below
    /// operands joined by plain adjacency — and the duplicate-retention
    /// rewrite, which only compares children of the SAME boolean level, never
    /// dedups across that boundary. Flattening the whole mixed chain instead
    /// made Quill drop a trailing operand that duplicates an OR-run member,
    /// scoring exactly one clause short of the oracle (bd-htcun, found by the
    /// bd-bsjw campaign as a clean 2.0x score deficit on
    /// `slices OR title:Nested AND reused slices`).
    fn flush_or_run(
        top_nodes: &mut Vec<ParsedNode>,
        top_operands: &mut usize,
        run_nodes: &mut Vec<ParsedNode>,
        run_operands: &mut usize,
        run_explicit: &mut bool,
    ) {
        if *run_operands == 0 && run_nodes.is_empty() {
            return;
        }
        *top_operands += 1;
        let nodes = std::mem::take(run_nodes);
        let operands = std::mem::replace(run_operands, 0);
        let explicit = std::mem::replace(run_explicit, false);
        if explicit {
            if let Some(node) = combine_or(nodes, operands, true) {
                top_nodes.push(node);
            }
        } else {
            // An adjacency boundary closes a run immediately, so a run
            // without an explicit OR is a single implicit operand.
            top_nodes.extend(nodes);
        }
    }

    fn parse_and(&mut self) -> Option<ParsedNode> {
        let mut nodes = Vec::new();
        let node_bound = self.tokens.len();
        if nodes.try_reserve_exact(node_bound).is_err() {
            return Some(self.allocation_node("conjunction parser nodes", node_bound));
        }
        let mut syntactic_operands = 1;
        // bd-quill-shipping-conformance-parse-split-w7bsu: a `NOT` operand of
        // an explicit `AND` keeps the `MustNot` occurrence `parse_unary` gave
        // it, so `NOT A AND B` lowers to `[(MustNot, A), (Must, B)]` and means
        // "B but not A". It previously went through `wrap_not_for_and`, which
        // re-wrapped it as a POSITIVE clause holding only a `MustNot` — a
        // clause with no positive term, which matches nothing and emptied the
        // whole conjunction. See the repair note on `parse_and` below.
        if let Some(node) = self.parse_unary() {
            nodes.push(node);
        }
        let mut explicit_and = false;
        while let Some(LexToken::And(offset)) = self.peek() {
            let offset = *offset;
            self.cursor += 1;
            if !self.peek().is_some_and(LexToken::can_start_operand)
                && !self.recover_operator_as_operand()
            {
                self.syntax_diagnostic_at("syntax recovery: AND has no right operand", offset);
                break;
            }
            explicit_and = true;
            syntactic_operands += 1;
            if let Some(node) = self.parse_unary() {
                nodes.push(node);
            }
        }
        if explicit_and {
            combine_and(nodes, syntactic_operands)
        } else {
            nodes.pop()
        }
    }

    fn parse_unary(&mut self) -> Option<ParsedNode> {
        let mut occur = None;
        let mut unary_offset = None;
        let mut not_count = 0_usize;
        while let Some(token) = self.peek() {
            match token {
                LexToken::Plus(offset) => {
                    unary_offset = Some(*offset);
                    occur = Some(Occur::Must);
                    self.cursor += 1;
                }
                LexToken::Minus(offset) => {
                    unary_offset = Some(*offset);
                    occur = Some(Occur::MustNot);
                    self.cursor += 1;
                }
                LexToken::Not(offset) => {
                    unary_offset = Some(*offset);
                    not_count += 1;
                    self.cursor += 1;
                }
                _ => break,
            }
        }

        let Some(mut node) = self.parse_primary() else {
            if let Some(offset) = unary_offset {
                self.drop_with_diagnostic(
                    QueryDiagnosticKind::DroppedFragment,
                    "unparseable unary fragment dropped",
                    offset,
                    None,
                );
            }
            return None;
        };
        for _ in 1..not_count {
            let dedup_key = take_syntax_key(&mut node.dedup_key);
            node.query = Query::boolean(
                Vec::from([BooleanClause::new(Occur::MustNot, node.query)]),
                None,
            );
            node.dedup_key = negative_boolean_dedup_key(dedup_key);
        }
        if not_count != 0 {
            // A `NOT` stacked with an explicit `+`/`-` prefix (`NOT -x`) sits
            // outside the contract grammar's single-prefix fragment rule; the
            // pinned oracle collapses the stack to ONE exclusion rather than
            // composing a double negation (bd-251nt, found by the bd-bsjw
            // structure-aware campaign; oracle behavior pinned by
            // stacked_negation_prefixes_pin_oracle_semantics in the lexical
            // crate). `NOT +x` is unprobed on the oracle and takes the same
            // collapse; revisit with a probe before relying on it.
            node.occur = Some(Occur::MustNot);
            node.from_not = true;
        } else if let Some(occur) = occur {
            node.occur = Some(occur);
        }
        Some(node)
    }

    fn parse_primary(&mut self) -> Option<ParsedNode> {
        let token = self.tokens.get(self.cursor)?.clone();
        let token_offset = token.byte_offset();
        match token {
            LexToken::Lowered { node, .. } => {
                self.cursor += 1;
                Some(node)
            }
            LexToken::Atom(mut atom) => {
                self.cursor += 1;
                if atom.field.is_none() {
                    atom.field = self.field_scopes.last().cloned();
                }
                let mut dedup_key = atom_dedup_key(&atom);
                let cache_key = atom_cache_key(&atom);
                if let Some(cache_key) = cache_key.as_ref() {
                    if let Some(index) = self
                        .lowered_atoms
                        .iter()
                        .position(|(candidate, _)| candidate == cache_key)
                    {
                        let cached = self.lowered_atoms[index].1.clone();
                        if cached.is_none() {
                            dedup_key = mark_syntax_lowered_away(dedup_key);
                        }
                        let query = cached.unwrap_or_else(|| empty_query_for_syntax(&dedup_key));
                        return Some(ParsedNode {
                            query,
                            occur: None,
                            from_not: false,
                            dedup_key,
                        });
                    }
                }
                let query = self.lower_atom(&atom);
                if let Some(cache_key) = cache_key {
                    self.lowered_atoms.push((cache_key, query.clone()));
                }
                if query.is_none() {
                    dedup_key = mark_syntax_lowered_away(dedup_key);
                }
                let query = query.unwrap_or_else(|| empty_query_for_syntax(&dedup_key));
                Some(ParsedNode {
                    query,
                    occur: None,
                    from_not: false,
                    dedup_key,
                })
            }
            LexToken::Range(mut token) => {
                self.cursor += 1;
                if token.field.is_none() {
                    token.field = self.field_scopes.last().cloned();
                }
                let mut dedup_key = range_dedup_key(&token);
                let lowered = self.lower_range(&token);
                if lowered.is_none() {
                    dedup_key = mark_syntax_lowered_away(dedup_key);
                }
                let query = lowered.unwrap_or_else(|| empty_query_for_syntax(&dedup_key));
                Some(ParsedNode {
                    query,
                    occur: None,
                    from_not: false,
                    dedup_key,
                })
            }
            LexToken::Set(mut token) => {
                self.cursor += 1;
                if token.field.is_none() {
                    token.field = self.field_scopes.last().cloned();
                }
                let mut dedup_key = set_dedup_key(&token);
                let lowered = self.lower_set(&token);
                if lowered.is_none() {
                    dedup_key = mark_syntax_lowered_away(dedup_key);
                }
                let query = lowered.unwrap_or_else(|| empty_query_for_syntax(&dedup_key));
                Some(ParsedNode {
                    query,
                    occur: None,
                    from_not: false,
                    dedup_key,
                })
            }
            LexToken::UnsupportedRegex {
                mut field,
                pattern,
                boost,
                ..
            } => {
                self.cursor += 1;
                if field.is_none() {
                    field = self.field_scopes.last().cloned();
                }
                let dedup_key = mark_syntax_lowered_away(boost_syntax_key(
                    SyntaxKey::leaf(SyntaxNode::Regex { field, pattern }),
                    boost.as_deref(),
                ));
                Some(ParsedNode {
                    query: empty_query_for_syntax(&dedup_key),
                    occur: None,
                    from_not: false,
                    dedup_key,
                })
            }
            LexToken::Dropped(_) => {
                self.cursor += 1;
                None
            }
            LexToken::LeftParen { byte_offset, .. } => {
                self.cursor += 1;
                self.syntax_diagnostic_at(
                    "syntax recovery: unresolved opening parenthesis dropped",
                    byte_offset,
                );
                None
            }
            LexToken::RightParen { .. } | LexToken::And(_) | LexToken::Or(_) => None,
            LexToken::Not(_) | LexToken::Plus(_) | LexToken::Minus(_) => {
                self.syntax_diagnostic_at(
                    "syntax recovery: unexpected unary token dropped",
                    token_offset,
                );
                None
            }
        }
    }

    fn lower_atom(&mut self, atom: &AtomToken) -> Option<Query> {
        if !atom.delimiter.is_quoted() && atom.raw == "*" {
            let Some(field_name) = atom.field.as_deref() else {
                return Some(self.apply_boost(Query::all(), atom));
            };
            let Some(descriptor) = self
                .parser
                .schema
                .fields
                .iter()
                .find(|field| field.name == field_name)
                .copied()
            else {
                self.drop_with_diagnostic(
                    QueryDiagnosticKind::UnknownField,
                    &format!("unknown field {field_name}; unsupported field fragment dropped"),
                    atom.byte_offset,
                    Some(atom.raw.clone()),
                );
                return None;
            };
            if matches!(
                descriptor.kind,
                FieldKind::I64 { fast: true, .. } | FieldKind::U64 { fast: true, .. }
            ) {
                return Some(self.apply_boost(
                    Query::range(descriptor.id, Bound::Unbounded, Bound::Unbounded),
                    atom,
                ));
            }
            self.drop_with_diagnostic(
                QueryDiagnosticKind::UnsupportedField,
                &format!(
                    "field {} does not support fast-field existence queries",
                    descriptor.name
                ),
                atom.byte_offset,
                None,
            );
            return None;
        }

        let mut fields = Vec::new();
        let requested_fields = if atom.field.is_some() {
            1
        } else {
            self.parser.default_fields.len()
        };
        if fields.try_reserve_exact(requested_fields).is_err() {
            self.allocation_failure("query atom fields", requested_fields);
            return Some(Query::arena_allocation_failure(requested_fields));
        }
        if let Some(field_name) = atom.field.as_deref() {
            let Some(descriptor) = self
                .parser
                .schema
                .fields
                .iter()
                .find(|field| field.name == field_name)
                .copied()
            else {
                self.drop_with_diagnostic(
                    QueryDiagnosticKind::UnknownField,
                    &format!("unknown field {field_name}; unsupported field fragment dropped"),
                    atom.byte_offset,
                    Some(atom.raw.clone()),
                );
                return None;
            };
            fields.push(QueryField::new(
                descriptor.id,
                if descriptor.name == TITLE_FIELD_NAME {
                    TITLE_BOOST
                } else {
                    1.0
                },
            ));
        } else {
            fields.extend_from_slice(&self.parser.default_fields);
        }

        let mut field_queries = Vec::new();
        if field_queries.try_reserve_exact(fields.len()).is_err() {
            self.allocation_failure("lowered field queries", fields.len());
            return Some(Query::arena_allocation_failure(fields.len()));
        }
        for field in fields {
            let Some(descriptor) = self.field_by_id(field.field_id) else {
                continue;
            };
            let Some(query) = self.analyze_field(descriptor, field, atom) else {
                continue;
            };
            field_queries.push(query);
        }
        let query = merge_field_queries(field_queries)?;
        Some(self.apply_boost(query, atom))
    }

    fn lower_range(&mut self, token: &RangeToken) -> Option<Query> {
        let descriptor = self.resolve_typed_field(token.field.as_deref(), token.byte_offset)?;
        let (lower, lower_invalid) = self.lower_bound(
            descriptor,
            &token.lower,
            token.lower_inclusive,
            token.byte_offset,
        );
        let (upper, upper_invalid) = self.lower_bound(
            descriptor,
            &token.upper,
            token.upper_inclusive,
            token.byte_offset,
        );
        if (lower_invalid && upper_invalid)
            || matches!((&lower, &upper), (Bound::Unbounded, Bound::Unbounded))
        {
            self.push_diagnostic(QueryDiagnostic {
                kind: QueryDiagnosticKind::DroppedFragment,
                message: "typed range without a usable bound dropped".to_owned(),
                byte_offset: Some(token.byte_offset),
                fragment: None,
            });
            return None;
        }
        let query = Query::range(descriptor.id, lower, upper);
        Some(self.apply_raw_boost(query, token.boost.as_deref(), token.byte_offset, None))
    }

    fn lower_set(&mut self, token: &SetToken) -> Option<Query> {
        let descriptor = self.resolve_typed_field(token.field.as_deref(), token.byte_offset)?;
        let mut values = Vec::new();
        if values.try_reserve_exact(token.values.len()).is_err() {
            self.allocation_failure("typed set values", token.values.len());
            return Some(Query::arena_allocation_failure(token.values.len()));
        }
        for raw in &token.values {
            match Self::lower_typed_value(descriptor, raw) {
                Some(value) if !values.contains(&value) => values.push(value),
                Some(_) => {}
                None => self.push_diagnostic(QueryDiagnostic {
                    kind: QueryDiagnosticKind::InvalidTypedValue,
                    message: format!(
                        "invalid typed set member for field {}; member dropped",
                        descriptor.name
                    ),
                    byte_offset: Some(token.byte_offset),
                    fragment: None,
                }),
            }
        }
        let query = Query::set(descriptor.id, values);
        Some(self.apply_raw_boost(query, token.boost.as_deref(), token.byte_offset, None))
    }

    fn resolve_typed_field(
        &mut self,
        field_name: Option<&str>,
        byte_offset: usize,
    ) -> Option<FieldDescriptor> {
        let Some(field_name) = field_name else {
            self.drop_with_diagnostic(
                QueryDiagnosticKind::DroppedFragment,
                "typed range or set requires a field scope",
                byte_offset,
                None,
            );
            return None;
        };
        let Some(descriptor) = self
            .parser
            .schema
            .fields
            .iter()
            .find(|field| field.name == field_name)
            .copied()
        else {
            self.drop_with_diagnostic(
                QueryDiagnosticKind::UnknownField,
                &format!("unknown field {field_name}; typed fragment dropped"),
                byte_offset,
                None,
            );
            return None;
        };
        let queryable = match descriptor.kind {
            FieldKind::Keyword => true,
            FieldKind::Text {
                analyzer: AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams,
                ..
            } => true,
            FieldKind::I64 { indexed, fast } | FieldKind::U64 { indexed, fast } => indexed || fast,
            FieldKind::StoredOnly | FieldKind::Text { .. } => false,
        };
        if !queryable {
            self.drop_with_diagnostic(
                QueryDiagnosticKind::UnsupportedField,
                &format!("field {} does not support typed queries", descriptor.name),
                byte_offset,
                None,
            );
            return None;
        }
        Some(descriptor)
    }

    fn lower_bound(
        &mut self,
        descriptor: FieldDescriptor,
        raw: &str,
        inclusive: bool,
        byte_offset: usize,
    ) -> (Bound<QueryValue>, bool) {
        if raw == "*" {
            return (Bound::Unbounded, false);
        }
        let Some(value) = Self::lower_typed_value(descriptor, raw) else {
            self.push_diagnostic(QueryDiagnostic {
                kind: QueryDiagnosticKind::InvalidTypedValue,
                message: format!(
                    "invalid typed range bound for field {}; bound made unbounded",
                    descriptor.name
                ),
                byte_offset: Some(byte_offset),
                fragment: None,
            });
            return (Bound::Unbounded, true);
        };
        if inclusive {
            (Bound::Included(value), false)
        } else {
            (Bound::Excluded(value), false)
        }
    }

    fn lower_typed_value(descriptor: FieldDescriptor, raw: &str) -> Option<QueryValue> {
        let raw = trim_typed_literal(raw);
        match descriptor.kind {
            FieldKind::I64 { indexed, fast } if indexed || fast => {
                raw.parse().ok().map(QueryValue::I64)
            }
            FieldKind::U64 { indexed, fast } if indexed || fast => {
                raw.parse().ok().map(QueryValue::U64)
            }
            FieldKind::Keyword => Some(QueryValue::Str(raw.to_owned())),
            FieldKind::Text {
                analyzer: AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams,
                ..
            } => {
                let FieldKind::Text {
                    analyzer: analyzer_kind,
                    ..
                } = descriptor.kind
                else {
                    return None;
                };
                let mut analyzer = FrankensearchTokenizer::default();
                let mut terms = Vec::new();
                let report = analyze_admitted(&mut analyzer, analyzer_kind, raw, &mut |token| {
                    terms.push(token.text.clone());
                })
                .ok()?;
                if report.oversized_tokens == 0 && terms.len() == 1 {
                    terms.pop().map(QueryValue::Str)
                } else {
                    None
                }
            }
            FieldKind::StoredOnly
            | FieldKind::Text { .. }
            | FieldKind::I64 { .. }
            | FieldKind::U64 { .. } => None,
        }
    }

    fn field_by_id(&self, field_id: u16) -> Option<FieldDescriptor> {
        self.parser
            .schema
            .fields
            .get(usize::from(field_id))
            .copied()
            .filter(|field| field.id == field_id)
    }

    fn analyze_field(
        &mut self,
        descriptor: FieldDescriptor,
        field: QueryField,
        atom: &AtomToken,
    ) -> Option<Query> {
        match descriptor.kind {
            FieldKind::Text {
                analyzer: AnalyzerKind::FrankensearchDefault | AnalyzerKind::FrankensearchCjkBigrams,
                ..
            } => {
                let FieldKind::Text {
                    analyzer: analyzer_kind,
                    ..
                } = descriptor.kind
                else {
                    return None;
                };
                let mut analyzer = FrankensearchTokenizer::default();
                let mut terms = Vec::new();
                let Ok(report) =
                    analyze_admitted(&mut analyzer, analyzer_kind, &atom.raw, &mut |token| {
                        terms.push(PositionedTerm::new(token.position, token.text.clone()));
                    })
                else {
                    self.drop_with_diagnostic(
                        QueryDiagnosticKind::UnsupportedField,
                        "default analyzer implementation is unavailable",
                        atom.byte_offset,
                        None,
                    );
                    return None;
                };
                if report.oversized_tokens != 0 {
                    // The fragment is deliberately omitted: it WOULD be the
                    // oversized term itself, which by definition exceeds the
                    // bound the fragment field is documented to respect, so
                    // carrying it would push a >MAX_TERM_BYTES payload into the
                    // diagnostics stream. The byte offset still locates it.
                    self.push_diagnostic(QueryDiagnostic {
                        kind: QueryDiagnosticKind::TermLengthLimit,
                        message:
                            "analyzed term exceeds the admitted term-length bound; branch lowered to match-nothing"
                                .to_owned(),
                        byte_offset: Some(atom.byte_offset),
                        fragment: None,
                    });
                    return Some(Query::empty());
                }
                match terms.len() {
                    0 => None,
                    1 if atom.prefix => {
                        self.push_diagnostic(QueryDiagnostic {
                            kind: QueryDiagnosticKind::DroppedFragment,
                            message: "phrase prefix requires at least two analyzed terms; field branch dropped"
                                .to_owned(),
                            byte_offset: Some(atom.byte_offset),
                            fragment: None,
                        });
                        None
                    }
                    1 => terms
                        .pop()
                        .map(|term| Query::term(Vec::from([field]), term.text)),
                    _ => Some(Query::phrase(
                        Vec::from([field]),
                        terms,
                        atom.slop,
                        atom.prefix,
                    )),
                }
            }
            FieldKind::Keyword if atom.prefix => {
                self.push_diagnostic(QueryDiagnostic {
                    kind: QueryDiagnosticKind::DroppedFragment,
                    message:
                        "phrase prefix requires at least two analyzed terms; field branch dropped"
                            .to_owned(),
                    byte_offset: Some(atom.byte_offset),
                    fragment: None,
                });
                None
            }
            FieldKind::Keyword => {
                (!atom.raw.is_empty()).then(|| Query::term(Vec::from([field]), atom.raw.clone()))
            }
            FieldKind::Text { .. } => {
                self.drop_with_diagnostic(
                    QueryDiagnosticKind::UnsupportedField,
                    &format!(
                        "field {} uses an analyzer unsupported by the default parser",
                        descriptor.name
                    ),
                    atom.byte_offset,
                    Some(atom.raw.clone()),
                );
                None
            }
            FieldKind::StoredOnly
            | FieldKind::I64 { indexed: false, .. }
            | FieldKind::U64 { indexed: false, .. }
            | FieldKind::I64 { indexed: true, .. }
            | FieldKind::U64 { indexed: true, .. } => {
                self.drop_with_diagnostic(
                    QueryDiagnosticKind::UnsupportedField,
                    &format!(
                        "field {} is not a text field supported by this parser",
                        descriptor.name
                    ),
                    atom.byte_offset,
                    Some(atom.raw.clone()),
                );
                None
            }
        }
    }

    fn apply_boost(&mut self, query: Query, atom: &AtomToken) -> Query {
        self.apply_raw_boost(
            query,
            atom.boost.as_deref(),
            atom.byte_offset,
            Some(atom.raw.clone()),
        )
    }

    fn apply_raw_boost(
        &mut self,
        query: Query,
        raw_boost: Option<&str>,
        byte_offset: usize,
        fragment: Option<String>,
    ) -> Query {
        let Some(raw_boost) = raw_boost else {
            return query;
        };
        match parse_boost_factor(raw_boost) {
            // Bit-exact for the same reason as the boost-chain lowering above:
            // an identity boost is dropped, and every other factor is kept.
            Some(factor) if factor.to_bits() == 1.0_f32.to_bits() => query,
            Some(factor) => Query::boost(query, factor),
            _ => {
                self.push_diagnostic(QueryDiagnostic {
                    kind: QueryDiagnosticKind::InvalidBoost,
                    message: format!("invalid boost {raw_boost:?}; recovered branch without boost"),
                    byte_offset: Some(byte_offset),
                    fragment,
                });
                query
            }
        }
    }

    fn peek(&self) -> Option<&LexToken> {
        self.tokens.get(self.cursor)
    }

    fn push_diagnostic(&mut self, diagnostic: QueryDiagnostic) {
        emit_diagnostic(&mut self.diagnostics, diagnostic);
    }

    fn drop_with_diagnostic(
        &mut self,
        kind: QueryDiagnosticKind,
        message: &str,
        byte_offset: usize,
        fragment: Option<String>,
    ) {
        self.push_diagnostic(QueryDiagnostic {
            kind,
            message: message.to_owned(),
            byte_offset: Some(byte_offset),
            fragment,
        });
    }

    fn syntax_diagnostic_at(&mut self, message: &str, byte_offset: usize) {
        self.push_diagnostic(QueryDiagnostic {
            kind: QueryDiagnosticKind::SyntaxRecovery,
            message: message.to_owned(),
            byte_offset: Some(byte_offset),
            fragment: None,
        });
    }

    fn recover_trailing_tokens(&mut self) {
        while let Some(token) = self.tokens.get(self.cursor) {
            let offset = token.byte_offset();
            self.cursor += 1;
            self.drop_with_diagnostic(
                QueryDiagnosticKind::DroppedFragment,
                "unparseable trailing fragment dropped",
                offset,
                None,
            );
        }
    }
}

fn wrap_direct_negative_or_operand(node: &mut ParsedNode) {
    let dedup_key = take_syntax_key(&mut node.dedup_key);
    let query = std::mem::replace(&mut node.query, Query::empty());
    node.query = Query::boolean(Vec::from([BooleanClause::new(Occur::MustNot, query)]), None);
    node.occur = None;
    node.from_not = false;
    node.dedup_key = negative_boolean_dedup_key(dedup_key);
}

// `wrap_not_for_and` was REMOVED by
// bd-quill-shipping-conformance-parse-split-w7bsu. It used to re-wrap a `NOT`
// operand of an explicit `AND` into a positive clause holding only a `MustNot`,
// mirroring tantivy 0.26.1's lowering of `A AND NOT B`. That lowering is the
// defect bd-eeq0q measured: a clause with no positive term matches nothing, so
// the entire conjunction came back empty. `combine_boolean` already honours
// `node.occur`, and `parse_unary` already sets `MustNot` for a `NOT` operand,
// so deleting the wrapper is the whole repair.
//
// `wrap_direct_negative_or_operand` is deliberately NOT removed: it handles the
// `OR` side, where a bare negative operand really does need wrapping so it
// cannot become a positive alternative.

fn negative_boolean_dedup_key(child: SyntaxKey) -> SyntaxKey {
    SyntaxKey::boolean(Vec::from([(Some(Occur::MustNot), child)]))
}

/// Mirror the pinned grammar's lowering: an optional (`Should`) clause whose
/// child is an all-optional boolean splices its children into the parent.
///
/// Duplicate retention already ran on the NESTED syntax (where the pinned
/// grammar keeps explicit-`OR` runs and parenthesised groups one level below
/// the implicit disjunction — bd-htcun), but the oracle then FLATTENS
/// pure-disjunctive nesting for execution, so score accumulation associates
/// left-to-right over one flat clause list. Executing the nested shape
/// instead diverges by ULPs on boosted mixes (campaign finding: 2-ULP
/// `RankMismatch` on `((small^3.0 OR when AND this reused) OR tracing NOT
/// generic)`). Flattening after dedup reproduces the oracle's association
/// exactly. A non-`Should` occurrence or a mixed-occurrence child is a
/// boundary, as is any non-boolean node (boosts included).
/// Collapse parser-drop residue without disturbing live Should nesting
/// (bd-1i4j4).
///
/// Tantivy preserves nested `Should` groups and evaluates each level with its
/// generic union, so the f32 accumulation association follows the parse tree;
/// merging that nesting away broke score-bit parity on every unfielded
/// multi-term shape. What must still collapse is DROP RESIDUE: a fragment the
/// parser deleted leaves an empty group behind, and the typed-refusal
/// surfaces key on the query collapsing to `Empty`. Post-order: an
/// `Occur::Should` clause whose child is `Empty` or an empty `Boolean` is
/// dropped, and a `Boolean` left with no clauses becomes `Empty`. `Must` and
/// `MustNot` clauses are never touched, and singleton groups are kept —
/// lowering's `scorer_union` pops a one-child union, so the wrapper never
/// constructs and cannot change association.
#[cfg(test)]
mod pttxk_slop_probe {
    use super::*;
    #[test]
    #[ignore = "bd-1i4j4 measurement probe; run explicitly"]
    fn probe_slop_parse() {
        let parser = DefaultQueryParser::new(crate::DEFAULT_SCHEMA).expect("parser");
        let parsed = parser.parse_lenient("\"alpha beta\"~2");
        println!("PROBE diagnostics = {:?}", parsed.diagnostics);
        println!("PROBE query root = {:?}", parsed.query.root());
        println!("PROBE nodes = {}", parsed.query.node_count());
    }
}

fn collapse_degenerate_groups(query: &mut Query) {
    let mut pending = Vec::new();
    if pending.try_reserve_exact(query.node_count()).is_err() {
        return;
    }
    pending.push((query.root_id(), false));
    while let Some((node_id, visited)) = pending.pop() {
        let QueryNode::Boolean { clauses, .. } = query.node(node_id) else {
            continue;
        };
        if !visited {
            pending.push((node_id, true));
            pending.extend(clauses.iter().rev().map(|clause| (clause.query, false)));
            continue;
        }
        let is_degenerate = |query: &Query, node| match query.node(node) {
            QueryNode::Empty => true,
            QueryNode::Boolean { clauses, .. } => clauses.is_empty(),
            _ => false,
        };
        let retained_len = clauses.iter().fold(0_usize, |len, clause| {
            if clause.occur == Occur::Should && is_degenerate(query, clause.query) {
                len
            } else {
                len.saturating_add(1)
            }
        });
        if retained_len == clauses.len() {
            continue;
        }
        let mut retained = Vec::new();
        if retained.try_reserve_exact(retained_len).is_err() {
            continue;
        }
        for clause in clauses {
            if clause.occur == Occur::Should && is_degenerate(query, clause.query) {
                continue;
            }
            retained.push(*clause);
        }
        if let QueryNode::Boolean { clauses, .. } = query.node_mut(node_id) {
            *clauses = retained;
        }
    }
    // The flatten's OTHER retained duty (bd-htcun): a post-trim SINGLETON
    // `Should` group splices into its parent. Execution-neutral either way —
    // lowering's `scorer_union` pops a one-child union — but the parser-AST
    // hygiene laws (raw-identity dedup, diagnostics siblings) are pinned over
    // the spliced shape, and tantivy's own grammar rewrite performs the same
    // singleton transfer. Multi-child groups are NEVER spliced: their nesting
    // is the association the structural mirror exists to preserve.
    let mut pending = Vec::new();
    if pending.try_reserve_exact(query.node_count()).is_err() {
        return;
    }
    pending.push(query.root_id());
    while let Some(node_id) = pending.pop() {
        let QueryNode::Boolean { clauses, .. } = query.node(node_id) else {
            continue;
        };
        pending.extend(clauses.iter().map(|clause| clause.query));
        let mut spliced = Vec::new();
        if spliced.try_reserve_exact(clauses.len()).is_err() {
            continue;
        }
        let mut changed = false;
        for clause in clauses {
            if clause.occur == Occur::Should
                && let QueryNode::Boolean {
                    clauses: children, ..
                } = query.node(clause.query)
                && children.len() == 1
                && children[0].occur == Occur::Should
            {
                spliced.push(children[0]);
                changed = true;
            } else {
                spliced.push(*clause);
            }
        }
        if changed && let QueryNode::Boolean { clauses, .. } = query.node_mut(node_id) {
            *clauses = spliced;
        }
        // A Boolean holding exactly one `Should` clause is a pure wrapper:
        // a one-child union IS its child at lowering (`scorer_union` pops
        // it), and the flat-era flatten always erased it. Unwrapping keeps
        // the pinned root/sibling AST laws intact without ever touching
        // multi-child nesting.
        let QueryNode::Boolean { clauses, .. } = query.node(node_id) else {
            continue;
        };
        if clauses.len() == 1
            && clauses[0].occur == Occur::Should
            && matches!(query.node(clauses[0].query), QueryNode::Boolean { .. })
        {
            // Only a BOOLEAN child unwraps: the flat-era flatten spliced
            // Should-of-Should exclusively, so `B[Should=Range]`-style
            // wrappers around leaf nodes are pinned shapes and stay.
            let child = clauses[0].query;
            let replacement = query.node(child).clone();
            *query.node_mut(node_id) = replacement;
        }
    }
    if let QueryNode::Boolean { clauses, .. } = query.node(query.root_id())
        && clauses.is_empty()
    {
        *query = Query::empty();
    }
}

/// RETIRED from the scored parse (bd-5o5z8): tantivy preserves Should
/// nesting and evaluates it with generic unions, so the shipping pipeline
/// now runs `collapse_degenerate_groups` instead. Retained solely for the
/// tests-module legacy-pipeline replica that pins what the flat era did.
#[cfg(test)]
fn flatten_should_of_should(query: &mut Query) {
    let mut pending = Vec::new();
    if pending.try_reserve_exact(query.node_count()).is_err() {
        return;
    }
    pending.push((query.root_id(), false));
    while let Some((node_id, visited)) = pending.pop() {
        let QueryNode::Boolean { clauses, .. } = query.node(node_id) else {
            continue;
        };
        if !visited {
            pending.push((node_id, true));
            pending.extend(clauses.iter().rev().map(|clause| (clause.query, false)));
            continue;
        }
        let flattened_len = clauses.iter().fold(0_usize, |len, clause| {
            if clause.occur == Occur::Should
                && let QueryNode::Boolean {
                    clauses: children, ..
                } = query.node(clause.query)
                && children.iter().all(|child| child.occur == Occur::Should)
            {
                len.saturating_add(children.len())
            } else {
                len.saturating_add(1)
            }
        });
        if flattened_len == clauses.len() {
            continue;
        }
        let mut flattened = Vec::new();
        if flattened.try_reserve_exact(flattened_len).is_err() {
            continue;
        }
        for clause in clauses {
            if clause.occur == Occur::Should
                && let QueryNode::Boolean {
                    clauses: children, ..
                } = query.node(clause.query)
                && children.iter().all(|child| child.occur == Occur::Should)
            {
                flattened.extend_from_slice(children);
            } else {
                flattened.push(*clause);
            }
        }
        if let QueryNode::Boolean { clauses, .. } = query.node_mut(node_id) {
            *clauses = flattened;
        }
    }
}

fn combine_and(nodes: Vec<ParsedNode>, syntactic_operands: usize) -> Option<ParsedNode> {
    combine_boolean(
        nodes,
        Occur::Must,
        Some(BooleanOperator::And),
        syntactic_operands,
    )
}

fn combine_or(
    nodes: Vec<ParsedNode>,
    syntactic_operands: usize,
    explicit_or: bool,
) -> Option<ParsedNode> {
    combine_boolean(
        nodes,
        Occur::Should,
        explicit_or.then_some(BooleanOperator::Or),
        syntactic_operands,
    )
}

fn combine_boolean(
    nodes: Vec<ParsedNode>,
    default_occur: Occur,
    operator: Option<BooleanOperator>,
    syntactic_operands: usize,
) -> Option<ParsedNode> {
    let requested = nodes.len();
    let mut clauses = Vec::new();
    let mut keys = Vec::new();
    if clauses.try_reserve_exact(requested).is_err() || keys.try_reserve_exact(requested).is_err() {
        return Some(ParsedNode {
            query: Query::arena_allocation_failure(requested),
            occur: None,
            from_not: false,
            dedup_key: SyntaxKey::empty_boolean(),
        });
    }
    for node in nodes {
        let syntax_occur = node.occur.or(match operator {
            Some(BooleanOperator::And) => Some(Occur::Must),
            Some(BooleanOperator::Or) => Some(Occur::Should),
            None => None,
        });
        let occur = node.occur.unwrap_or(default_occur);
        keys.push((syntax_occur, node.dedup_key));
        clauses.push(BooleanClause::new(occur, node.query));
    }
    if clauses.is_empty() {
        return None;
    }

    if clauses.len() == 1 && syntactic_operands == 1 && clauses[0].occur != Occur::MustNot {
        let clause = clauses.pop()?;
        let (_, dedup_key) = keys.pop()?;
        return Some(ParsedNode {
            query: clause.query,
            occur: None,
            from_not: false,
            dedup_key,
        });
    }

    let dedup_key = SyntaxKey::boolean(keys);
    let query = dedup_key.allocation_failure().map_or_else(
        || Query::boolean(clauses, operator),
        Query::arena_allocation_failure,
    );
    Some(ParsedNode {
        query,
        occur: None,
        from_not: false,
        dedup_key,
    })
}

/// Mirror `tantivy-query-grammar`'s parser-AST rewrite while the raw syntax
/// identity is still paired with the lowered query tree.
///
/// The pinned grammar recurses only through Boolean clauses, so duplicates
/// beneath a non-identity boost deliberately survive. At each visited Boolean
/// it retains the first exact `(Option<Occur>, child)` pair and then flattens a
/// singleton child whose outer occurrence is implicit, transferring the
/// child's explicit occurrence to the parent clause.
fn rewrite_parser_syntax(node: &mut ParsedNode) {
    let query = &mut node.query;
    let syntax = &mut node.dedup_key;
    let mut pending = Vec::new();
    let task_count = query
        .node_count()
        .saturating_add(syntax.nodes.len().saturating_add(1));
    if pending.try_reserve_exact(task_count).is_err() {
        return;
    }
    pending.push((query.root_id(), SyntaxKey::root_id(), false));
    while let Some((query_id, syntax_id, visited)) = pending.pop() {
        if !visited {
            let (QueryNode::Boolean { clauses, .. }, SyntaxNode::Boolean(keys)) =
                (query.node(query_id), syntax.node(syntax_id))
            else {
                continue;
            };
            if clauses.len() != keys.len() {
                debug_assert_eq!(clauses.len(), keys.len());
                continue;
            }
            pending.push((query_id, syntax_id, true));
            pending.extend(
                clauses
                    .iter()
                    .zip(keys)
                    .rev()
                    .map(|(clause, (_, key))| (clause.query, *key, false)),
            );
            continue;
        }

        let (QueryNode::Boolean { clauses, .. }, SyntaxNode::Boolean(keys)) =
            (query.node(query_id), syntax.node(syntax_id))
        else {
            continue;
        };
        let mut keep = Vec::new();
        if keep.try_reserve_exact(keys.len()).is_err() {
            continue;
        }
        for (index, (occur, child)) in keys.iter().enumerate() {
            let duplicate = keys[..index].iter().any(|(prior_occur, prior_child)| {
                prior_occur == occur && syntax_subtree_eq(syntax, *prior_child, *child)
            });
            keep.push(!duplicate);
        }
        let retained = keep.iter().filter(|keep| **keep).count();
        if retained != keep.len() {
            let mut retained_keys = Vec::new();
            let mut retained_clauses = Vec::new();
            if retained_keys.try_reserve_exact(retained).is_err()
                || retained_clauses.try_reserve_exact(retained).is_err()
            {
                continue;
            }
            retained_keys.extend(
                keys.iter()
                    .zip(&keep)
                    .filter(|(_, keep)| **keep)
                    .map(|(key, _)| *key),
            );
            retained_clauses.extend(
                clauses
                    .iter()
                    .zip(&keep)
                    .filter(|(_, keep)| **keep)
                    .map(|(clause, _)| *clause),
            );
            if let SyntaxNode::Boolean(keys) = syntax.node_mut(syntax_id) {
                *keys = retained_keys;
            }
            if let QueryNode::Boolean { clauses, .. } = query.node_mut(query_id) {
                *clauses = retained_clauses;
            }
        }

        let (QueryNode::Boolean { clauses, .. }, SyntaxNode::Boolean(keys)) =
            (query.node(query_id), syntax.node(syntax_id))
        else {
            continue;
        };
        let mut replacements = Vec::new();
        if replacements.try_reserve_exact(keys.len()).is_err() {
            continue;
        }
        for ((outer_occur, child_key), outer_clause) in keys.iter().zip(clauses) {
            let replacement = if outer_occur.is_none()
                && let SyntaxNode::Boolean(inner_keys) = syntax.node(*child_key)
                && let QueryNode::Boolean {
                    clauses: inner_clauses,
                    ..
                } = query.node(outer_clause.query)
                && inner_keys.len() == 1
                && inner_clauses.len() == 1
            {
                Some((inner_keys[0], inner_clauses[0]))
            } else {
                None
            };
            replacements.push(replacement);
        }
        if let SyntaxNode::Boolean(keys) = syntax.node_mut(syntax_id) {
            for (key, replacement) in keys.iter_mut().zip(&replacements) {
                if let Some((inner_key, _)) = replacement {
                    *key = *inner_key;
                }
            }
        }
        if let QueryNode::Boolean { clauses, .. } = query.node_mut(query_id) {
            for (clause, replacement) in clauses.iter_mut().zip(replacements) {
                if let Some((_, inner_clause)) = replacement {
                    *clause = inner_clause;
                }
            }
        }
    }
}

fn syntax_subtree_eq(syntax: &SyntaxKey, left: SyntaxNodeId, right: SyntaxNodeId) -> bool {
    let mut pending = Vec::new();
    if pending
        .try_reserve_exact(syntax.nodes.len().saturating_add(1))
        .is_err()
    {
        return false;
    }
    pending.push((left, right));
    while let Some((left, right)) = pending.pop() {
        match (syntax.node(left), syntax.node(right)) {
            (SyntaxNode::LoweredAway(left), SyntaxNode::LoweredAway(right)) => {
                pending.push((*left, *right));
            }
            (SyntaxNode::Boolean(left), SyntaxNode::Boolean(right)) => {
                if left.len() != right.len()
                    || left
                        .iter()
                        .zip(right)
                        .any(|((left, _), (right, _))| left != right)
                {
                    return false;
                }
                pending.extend(
                    left.iter()
                        .zip(right)
                        .rev()
                        .map(|((_, left), (_, right))| (*left, *right)),
                );
            }
            (
                SyntaxNode::Boost {
                    query: left,
                    factor_bits: left_bits,
                },
                SyntaxNode::Boost {
                    query: right,
                    factor_bits: right_bits,
                },
            ) if left_bits == right_bits => pending.push((*left, *right)),
            (left, right) if left == right => {}
            _ => return false,
        }
    }
    true
}

/// Mirror Tantivy's post-lowering `trim_ast` for parser leaves that failed
/// semantic lowering. Intentional match-none leaves remain executable; only
/// syntax explicitly tagged `LoweredAway` disappears. A boost is a
/// boundary even when its child failed lowering.
fn trim_parser_dropped(query: &mut Query, syntax: &SyntaxKey) -> bool {
    let result_len = syntax.nodes.len().saturating_add(1);
    let mut results = Vec::new();
    if results.try_reserve_exact(result_len).is_err() {
        return false;
    }
    results.resize(result_len, false);
    let mut pending = Vec::new();
    if pending
        .try_reserve_exact(query.node_count().saturating_add(result_len))
        .is_err()
    {
        return false;
    }
    pending.push((query.root_id(), SyntaxKey::root_id(), false));
    while let Some((query_id, syntax_id, visited)) = pending.pop() {
        let result_index = if syntax_id == SyntaxNodeId::ROOT {
            syntax.nodes.len()
        } else {
            syntax_id.index()
        };
        if !visited {
            match syntax.node(syntax_id) {
                SyntaxNode::LoweredAway(_) => results[result_index] = true,
                SyntaxNode::Boost { query: child, .. } => {
                    let query_child = match query.node(query_id) {
                        QueryNode::Boost { query, .. } => *query,
                        QueryNode::Empty
                        | QueryNode::All
                        | QueryNode::AllocationFailure { .. }
                        | QueryNode::Term { .. }
                        | QueryNode::Phrase { .. }
                        | QueryNode::Boolean { .. }
                        | QueryNode::Range { .. }
                        | QueryNode::Set { .. }
                        | QueryNode::Glob { .. } => query_id,
                    };
                    pending.push((query_id, syntax_id, true));
                    pending.push((query_child, *child, false));
                }
                SyntaxNode::Boolean(keys) => {
                    let QueryNode::Boolean { clauses, .. } = query.node(query_id) else {
                        continue;
                    };
                    if clauses.len() != keys.len() {
                        debug_assert_eq!(clauses.len(), keys.len());
                        continue;
                    }
                    pending.push((query_id, syntax_id, true));
                    pending.extend(
                        clauses
                            .iter()
                            .zip(keys)
                            .rev()
                            .map(|(clause, (_, key))| (clause.query, *key, false)),
                    );
                }
                SyntaxNode::Atom { .. }
                | SyntaxNode::Range { .. }
                | SyntaxNode::Set { .. }
                | SyntaxNode::Regex { .. } => {}
            }
            continue;
        }

        match syntax.node(syntax_id) {
            SyntaxNode::Boost { query: child, .. } => {
                results[result_index] = if matches!(query.node(query_id), QueryNode::Boost { .. }) {
                    false
                } else {
                    results[child.index()]
                };
            }
            SyntaxNode::Boolean(keys) => {
                let QueryNode::Boolean { clauses, .. } = query.node(query_id) else {
                    continue;
                };
                let retained = clauses
                    .iter()
                    .zip(keys)
                    .filter(|(_, (_, key))| !results[key.index()])
                    .count();
                if retained == 0 {
                    *query.node_mut(query_id) = QueryNode::Empty;
                    results[result_index] = true;
                    continue;
                }
                if retained != clauses.len() {
                    let mut kept = Vec::new();
                    if kept.try_reserve_exact(retained).is_err() {
                        continue;
                    }
                    kept.extend(
                        clauses
                            .iter()
                            .zip(keys)
                            .filter(|(_, (_, key))| !results[key.index()])
                            .map(|(clause, _)| *clause),
                    );
                    if let QueryNode::Boolean { clauses, .. } = query.node_mut(query_id) {
                        *clauses = kept;
                    }
                }
            }
            SyntaxNode::LoweredAway(_)
            | SyntaxNode::Atom { .. }
            | SyntaxNode::Range { .. }
            | SyntaxNode::Set { .. }
            | SyntaxNode::Regex { .. } => {}
        }
    }
    results[syntax.nodes.len()]
}

fn repair_root_all_negative(node: &mut Option<ParsedNode>, grammar: &mut Grammar) {
    let Some(parsed) = node else {
        return;
    };
    if !query_is_all_negative(&parsed.query) {
        return;
    }
    match add_all_to_negative_root(&mut parsed.query) {
        Ok(false) => return,
        Ok(true) => {}
        Err(requested) => {
            parsed.query = Query::arena_allocation_failure(requested);
            grammar.allocation_failure("all-negative repair clauses", requested);
            return;
        }
    }
    grammar.push_diagnostic(QueryDiagnostic {
        kind: QueryDiagnosticKind::AllNegativeRepair,
        message: "all-negative query repaired with All".to_owned(),
        byte_offset: None,
        fragment: None,
    });
}

fn query_is_all_negative(query: &Query) -> bool {
    let mut results = Vec::new();
    if results.try_reserve_exact(query.nodes.len()).is_err() {
        return false;
    }
    for node in &query.nodes {
        let all_negative = match node {
            QueryNode::Boolean { clauses, .. } => {
                !clauses.is_empty()
                    && clauses.iter().all(|clause| {
                        clause.occur == Occur::MustNot
                            || (!matches!(clause.query, QueryNodeId::ALL | QueryNodeId::EMPTY)
                                && results[clause.query.index()])
                    })
            }
            QueryNode::Boost { query: child, .. } => {
                !matches!(*child, QueryNodeId::ALL | QueryNodeId::EMPTY) && results[child.index()]
            }
            QueryNode::Empty
            | QueryNode::All
            | QueryNode::AllocationFailure { .. }
            | QueryNode::Term { .. }
            | QueryNode::Phrase { .. }
            | QueryNode::Range { .. }
            | QueryNode::Set { .. }
            | QueryNode::Glob { .. } => false,
        };
        results.push(all_negative);
    }
    match query.root() {
        QueryNode::Boolean { clauses, .. } => {
            !clauses.is_empty()
                && clauses.iter().all(|clause| {
                    clause.occur == Occur::MustNot
                        || (!matches!(clause.query, QueryNodeId::ALL | QueryNodeId::EMPTY)
                            && results[clause.query.index()])
                })
        }
        QueryNode::Boost { query: child, .. } => {
            !matches!(*child, QueryNodeId::ALL | QueryNodeId::EMPTY) && results[child.index()]
        }
        QueryNode::Empty
        | QueryNode::All
        | QueryNode::AllocationFailure { .. }
        | QueryNode::Term { .. }
        | QueryNode::Phrase { .. }
        | QueryNode::Range { .. }
        | QueryNode::Set { .. }
        | QueryNode::Glob { .. } => false,
    }
}

fn add_all_to_negative_root(query: &mut Query) -> Result<bool, usize> {
    let mut current = query.root_id();
    while let QueryNode::Boost { query: child, .. } = query.node(current) {
        current = *child;
    }
    let QueryNode::Boolean { clauses, .. } = query.node_mut(current) else {
        return Ok(false);
    };
    if clauses.try_reserve_exact(1).is_err() {
        return Err(clauses.len().saturating_add(1));
    }
    clauses.push(QueryClause {
        occur: Occur::Should,
        query: QueryNodeId::ALL,
    });
    Ok(true)
}

fn merge_field_queries(queries: Vec<Query>) -> Option<Query> {
    let first = queries.first()?.clone();
    match first.root() {
        QueryNode::Term { text, .. }
            if queries.iter().all(
                |query| matches!(query.root(), QueryNode::Term { text: candidate, .. } if candidate == text),
            ) =>
        {
            if queries.len() == 1 {
                return queries.into_iter().next();
            }
            let requested = queries.len();
            let mut clauses = Vec::new();
            if clauses.try_reserve_exact(requested).is_err() {
                return Some(Query::arena_allocation_failure(requested));
            }
            for query in queries {
                clauses.push(BooleanClause::new(Occur::Should, query));
            }
            Some(Query::boolean(clauses, None))
        }
        QueryNode::Phrase {
            terms,
            slop,
            prefix,
            ..
        } if queries.iter().all(|query| {
            matches!(
                query.root(),
                QueryNode::Phrase {
                    terms: candidate_terms,
                    slop: candidate_slop,
                    prefix: candidate_prefix,
                    ..
                } if candidate_terms == terms
                    && candidate_slop == slop
                    && candidate_prefix == prefix
            )
        }) =>
        {
            let requested = queries.iter().fold(0_usize, |count, query| {
                let QueryNode::Phrase { fields, .. } = query.root() else {
                    return count;
                };
                count.saturating_add(fields.len())
            });
            let mut fields = Vec::new();
            if fields.try_reserve_exact(requested).is_err() {
                return Some(Query::arena_allocation_failure(requested));
            }
            for query in queries {
                let QueryNode::Phrase {
                    fields: query_fields,
                    ..
                } = query.root
                else {
                    return None;
                };
                fields.extend(query_fields);
            }
            Some(Query::phrase(fields, terms.clone(), *slop, *prefix))
        }
        QueryNode::Empty if queries.iter().all(Query::is_empty) => Some(Query::empty()),
        QueryNode::Empty
        | QueryNode::AllocationFailure { .. }
        | QueryNode::All
        | QueryNode::Term { .. }
        | QueryNode::Phrase { .. }
        | QueryNode::Boolean { .. }
        | QueryNode::Range { .. }
        | QueryNode::Set { .. }
        | QueryNode::Glob { .. }
        | QueryNode::Boost { .. } => {
            let requested = queries.len();
            let mut clauses = Vec::new();
            if clauses.try_reserve_exact(requested).is_err() {
                return Some(Query::arena_allocation_failure(requested));
            }
            for query in queries {
                clauses.push(BooleanClause::new(Occur::Should, query));
            }
            Some(Query::boolean(clauses, None))
        }
    }
}

/// Source restriction used by the native CASS query parser.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CassSourceFilter {
    /// Do not restrict the durable source identity.
    #[default]
    All,
    /// Match documents indexed from the local machine.
    Local,
    /// Match documents indexed through SSH.
    Remote,
    /// Match one exact source identifier.
    SourceId(String),
}

/// Structured filters appended to one native CASS query.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CassQueryFilters {
    /// Exact agent names, combined with OR and required by the root query.
    pub agents: Vec<String>,
    /// Exact workspace names, combined with OR and required by the root query.
    pub workspaces: Vec<String>,
    /// Inclusive lower timestamp bound.
    pub created_from: Option<i64>,
    /// Inclusive upper timestamp bound.
    pub created_to: Option<i64>,
    /// Durable source restriction.
    pub source_filter: CassSourceFilter,
}

/// Shipping wildcard classes for one CASS term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CassWildcardPattern {
    /// No wildcard, lowered through exact term queries.
    Exact(String),
    /// One trailing wildcard, expanded against the complete positional fields.
    Prefix(String),
    /// One leading wildcard, lowered through regex expansion.
    Suffix(String),
    /// Leading and trailing wildcards, lowered through regex expansion.
    Substring(String),
    /// One or more interior wildcards, lowered through regex expansion.
    Complex(String),
}

impl CassWildcardPattern {
    /// Classify and lowercase one sanitized CASS query term.
    #[must_use]
    pub fn parse(term: &str) -> Self {
        let starts_with_star = term.starts_with('*');
        let ends_with_star = term.ends_with('*');
        let core = term.trim_matches('*');
        if core.is_empty() {
            return Self::Exact(String::new());
        }
        if core.contains('*') {
            return Self::Complex(term.to_lowercase());
        }
        let core = core.to_lowercase();
        match (starts_with_star, ends_with_star) {
            (true, true) => Self::Substring(core),
            (true, false) => Self::Suffix(core),
            (false, true) => Self::Prefix(core),
            (false, false) => Self::Exact(core),
        }
    }

    /// Return the anchor-free Tantivy FST regex for regex-backed classes.
    ///
    /// The FST engine matches complete terms and rejects `^` / `$` assertions.
    #[must_use]
    pub fn to_regex(&self) -> Option<String> {
        match self {
            Self::Suffix(core) => Some(format!(".*{}", cass_escape_regex(core))),
            Self::Substring(core) => Some(format!(".*{}.*", cass_escape_regex(core))),
            Self::Complex(pattern) => Some(cass_complex_regex(pattern)),
            Self::Exact(_) | Self::Prefix(_) => None,
        }
    }
}

/// Whether `raw` carries an explicit boolean operator.
///
/// This is a lexical question, not a shape question: `QueryExplanation::Boolean`
/// answers "more than one fragment", which is true of `alpha beta` and says
/// nothing about whether the author wrote `AND`, `OR`, or `NOT`. A consumer
/// that branches on operator presence — cass does — needs the lexer's answer,
/// so this runs the same lexer the parser runs and reports whether it produced
/// an operator token.
///
/// Recovery diagnostics from the lex are discarded: a caller asking this
/// question is deciding how to route the query, not reporting on it.
#[must_use]
pub fn cass_has_boolean_operators(raw: &str) -> bool {
    let mut diagnostics = Vec::new();
    cass_lex(raw, &mut diagnostics).iter().any(|token| {
        matches!(
            token,
            CassLexToken::And { .. } | CassLexToken::Or { .. } | CassLexToken::Not { .. }
        )
    })
}

/// Sanitize a CASS query using the shipping hyphen-normalize boundary.
///
/// Alphanumeric scalars, wildcards, quotes, and hyphens survive. Every other
/// scalar becomes a space so later splitting matches the indexed tokenizer.
#[must_use]
pub fn cass_sanitize_query(raw: &str) -> String {
    raw.chars()
        .map(|ch| {
            if ch.is_alphanumeric() || matches!(ch, '*' | '"' | '-') {
                ch
            } else {
                ' '
            }
        })
        .collect()
}

fn cass_escape_regex(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len().saturating_mul(2));
    for ch in value.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$'
        ) {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

fn cass_complex_regex(pattern: &str) -> String {
    let mut regex = String::with_capacity(pattern.len().saturating_mul(2).saturating_add(2));
    if pattern.starts_with('*') {
        regex.push_str(".*");
    }
    let core = pattern.trim_start_matches('*').trim_end_matches('*');
    for ch in core.chars() {
        if ch == '*' {
            regex.push_str(".*");
        } else {
            if matches!(
                ch,
                '\\' | '.' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$'
            ) {
                regex.push('\\');
            }
            regex.push(ch);
        }
    }
    if pattern.ends_with('*') {
        regex.push_str(".*");
    }
    regex
}

/// Invalid schema configuration for [`CassQueryParser`].
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum CassQueryParserConfigError {
    /// The schema violates the dense descriptor contract.
    #[error("CASS query schema {schema} is invalid: {detail}")]
    InvalidSchema {
        /// Schema diagnostic name.
        schema: &'static str,
        /// Descriptor validation detail.
        detail: String,
    },
    /// A mandatory CASS field is absent.
    #[error("CASS query field {field} is absent from schema {schema}")]
    MissingField {
        /// Schema diagnostic name.
        schema: &'static str,
        /// Missing field name.
        field: &'static str,
    },
    /// A mandatory field has the wrong durable shape.
    #[error("CASS query field {field} has an incompatible shape in schema {schema}")]
    InvalidField {
        /// Schema diagnostic name.
        schema: &'static str,
        /// Invalid field name.
        field: &'static str,
    },
}

#[derive(Debug, Clone, Copy)]
struct CassParserFields {
    agent: u16,
    workspace: u16,
    created_at: u16,
    title: u16,
    content: u16,
    title_prefix: u16,
    content_prefix: u16,
    source_id: u16,
    origin_kind: u16,
}

impl CassParserFields {
    fn searchable(self) -> Vec<QueryField> {
        [
            self.title,
            self.content,
            self.title_prefix,
            self.content_prefix,
        ]
        .into_iter()
        .map(|field_id| QueryField::new(field_id, 1.0))
        .collect()
    }

    fn regex_fields(self) -> Vec<u16> {
        Vec::from([self.content, self.title])
    }
}

/// Native parser for the CASS Boolean grammar.
///
/// Standard precedence: NOT binds tightest, then AND (explicit, `&&`, or
/// implied between adjacent operands), then OR (`OR`, `||`). Parentheses
/// group. A `(` opens a group only at the start of a word; a `)` closes
/// the matching opener, keeping code such as `foo(bar)` intact inside groups.
/// Negation is parity-based (`NOT NOT x` is `x`), and a negative used as an
/// OR operand or as the complete root is wrapped in `All + MustNot` so it
/// denotes a complement. Malformed input is recovered with a
/// [`QueryDiagnosticKind::SyntaxRecovery`] diagnostic rather than an error.
#[derive(Debug, Clone, Copy)]
pub struct CassQueryParser {
    fields: CassParserFields,
}

impl CassQueryParser {
    /// Bind the parser to a CASS-compatible schema.
    ///
    /// # Errors
    ///
    /// Returns a typed configuration error for a missing or incompatible
    /// field, or for an invalid schema descriptor.
    pub fn new(schema: SchemaDescriptor) -> Result<Self, CassQueryParserConfigError> {
        schema
            .validate()
            .map_err(|error| CassQueryParserConfigError::InvalidSchema {
                schema: schema.name,
                detail: error.to_string(),
            })?;
        let keyword = |kind| kind == FieldKind::Keyword;
        let cass_text = |kind| {
            matches!(
                kind,
                FieldKind::Text {
                    analyzer: AnalyzerKind::CassHyphenNormalize,
                    positions: true,
                }
            )
        };
        let cass_prefix = |kind| {
            matches!(
                kind,
                FieldKind::Text {
                    analyzer: AnalyzerKind::CassPrefixNormalize,
                    positions: false,
                }
            )
        };
        let created_at = |kind| {
            matches!(
                kind,
                FieldKind::I64 {
                    indexed: true,
                    fast: true,
                }
            )
        };
        Ok(Self {
            fields: CassParserFields {
                agent: required_cass_field(schema, "agent", keyword)?.id,
                workspace: required_cass_field(schema, "workspace", keyword)?.id,
                created_at: required_cass_field(schema, "created_at", created_at)?.id,
                title: required_cass_field(schema, "title", cass_text)?.id,
                content: required_cass_field(schema, "content", cass_text)?.id,
                title_prefix: required_cass_field(schema, "title_prefix", cass_prefix)?.id,
                content_prefix: required_cass_field(schema, "content_prefix", cass_prefix)?.id,
                source_id: required_cass_field(schema, "source_id", keyword)?.id,
                origin_kind: required_cass_field(schema, "origin_kind", keyword)?.id,
            },
        })
    }

    /// Parse one CASS query and append its structured filters.
    #[must_use]
    pub fn parse(&self, raw_query: &str, filters: &CassQueryFilters) -> ParsedQuery {
        let (admitted_query, was_truncated) = truncated_prefix(raw_query);
        self.parse_admitted(
            admitted_query,
            was_truncated,
            was_truncated
                && !raw_query.trim().is_empty()
                && cass_needs_indexed_fragments(raw_query),
            filters,
            |_| {},
        )
    }

    /// Parse one CASS query and retain the exact lexer/lowering witness.
    ///
    /// This calls the same implementation as [`Self::parse`]. It exists for
    /// dev-only conformance adapters that must observe the real parser boundary
    /// without echoing or independently reparsing the input corpus.
    /// # Errors
    ///
    /// Returns a typed bound error before parsing or cloning evidence when the
    /// raw query, filter count, individual filter value, or aggregate filter
    /// bytes exceed the diagnostic contract.
    #[cfg(any(test, feature = "conformance-internals"))]
    pub fn parse_observed(
        &self,
        raw_query: &str,
        filters: &CassQueryFilters,
    ) -> Result<CassParsedQueryObservation, CassQueryObservationError> {
        cass_observation_preflight(raw_query, filters)?;
        let (admitted_query, was_truncated) = truncated_prefix(raw_query);
        let mut observed_tokens = Vec::new();
        let parsed = self.parse_admitted(
            admitted_query,
            was_truncated,
            was_truncated
                && !raw_query.trim().is_empty()
                && cass_needs_indexed_fragments(raw_query),
            filters,
            |tokens| observed_tokens.extend(tokens.iter().map(CassLexToken::observed)),
        );
        Ok(CassParsedQueryObservation {
            parsed,
            sanitized_query: cass_sanitize_query(admitted_query),
            admitted_query: admitted_query.to_owned(),
            tokens: observed_tokens,
        })
    }

    fn parse_admitted<Observe>(
        &self,
        admitted_query: &str,
        was_truncated: bool,
        refuse_unicode_truncation: bool,
        filters: &CassQueryFilters,
        mut observe_tokens: Observe,
    ) -> ParsedQuery
    where
        Observe: FnMut(&[CassLexToken]),
    {
        let mut diagnostics = Vec::new();
        if was_truncated {
            emit_diagnostic(
                &mut diagnostics,
                QueryDiagnostic {
                    kind: QueryDiagnosticKind::Truncated,
                    message: if refuse_unicode_truncation {
                        format!(
                            "CASS Unicode query exceeds {MAX_QUERY_LENGTH} characters; refusing the complete query"
                        )
                    } else {
                        format!("CASS query truncated to {MAX_QUERY_LENGTH} Unicode scalar values")
                    },
                    byte_offset: Some(admitted_query.len()),
                    fragment: None,
                },
            );
        }
        if refuse_unicode_truncation {
            observe_tokens(&[]);
            return ParsedQuery {
                query: Query::empty(),
                explanation: classify_admitted_query(admitted_query),
                diagnostics,
                was_truncated,
            };
        }
        let tokens = if admitted_query.trim().is_empty() {
            Vec::new()
        } else {
            cass_lex(admitted_query, &mut diagnostics)
        };
        let empty_operand = tokens.is_empty() && !admitted_query.trim().is_empty();
        if empty_operand {
            emit_diagnostic(
                &mut diagnostics,
                QueryDiagnostic {
                    kind: QueryDiagnosticKind::DroppedFragment,
                    message: "nonempty CASS input contains no searchable operand; matching nothing"
                        .to_owned(),
                    byte_offset: Some(0),
                    fragment: None,
                },
            );
        }
        observe_tokens(&tokens);
        let mut group_depth = 0_usize;
        for token in &tokens {
            match token {
                CassLexToken::LParen { offset } => {
                    group_depth += 1;
                    if group_depth > CASS_MAX_QUERY_GROUP_DEPTH {
                        emit_diagnostic(
                            &mut diagnostics,
                            QueryDiagnostic {
                                kind: QueryDiagnosticKind::DepthLimit,
                                message: format!(
                                    "CASS query exceeds {CASS_MAX_QUERY_GROUP_DEPTH} nested groups; refusing the complete query"
                                ),
                                byte_offset: Some(*offset),
                                fragment: None,
                            },
                        );
                        return ParsedQuery {
                            query: Query::empty(),
                            explanation: classify_admitted_query(admitted_query),
                            diagnostics,
                            was_truncated,
                        };
                    }
                }
                CassLexToken::RParen { .. } => group_depth = group_depth.saturating_sub(1),
                _ => {}
            }
        }
        let mut grammar = CassGrammar {
            parser: *self,
            tokens,
            position: 0,
            open_groups: 0,
            diagnostics,
            normalization_failed: false,
        };
        let parsed = grammar.parse();
        if parsed.is_none() && !admitted_query.trim().is_empty() && !grammar.normalization_failed {
            grammar.normalization_failure(QueryDiagnosticKind::DroppedFragment, 0);
        }
        let root = if grammar.normalization_failed || empty_operand {
            // A refusal must survive OR and NOT, rather than becoming an
            // omitted operand or the complement of an empty result.
            Query::empty()
        } else {
            parsed.map_or_else(Query::all, |node| {
                if node.negative {
                    cass_complement(node.query)
                } else {
                    node.query
                }
            })
        };
        let query = self.apply_filters(root, filters);
        if let Some(requested) = query.allocation_failure() {
            emit_diagnostic(
                &mut grammar.diagnostics,
                QueryDiagnostic {
                    kind: QueryDiagnosticKind::AllocationFailure,
                    message: format!("query arena could not reserve {requested} entries"),
                    byte_offset: None,
                    fragment: None,
                },
            );
        }
        ParsedQuery {
            query,
            explanation: classify_admitted_query(admitted_query),
            diagnostics: grammar.diagnostics,
            was_truncated,
        }
    }

    fn apply_filters(&self, root: Query, filters: &CassQueryFilters) -> Query {
        if filters.agents.is_empty()
            && filters.workspaces.is_empty()
            && filters.created_from.is_none()
            && filters.created_to.is_none()
            && filters.source_filter == CassSourceFilter::All
        {
            return root;
        }
        let mut clauses = Vec::new();
        if clauses.try_reserve_exact(5).is_err() {
            return Query::arena_allocation_failure(5);
        }
        clauses.push(BooleanClause::new(Occur::Must, root));
        if let Some(filter) = cass_string_filter(self.fields.agent, &filters.agents) {
            clauses.push(BooleanClause::new(Occur::Must, filter));
        }
        if let Some(filter) = cass_string_filter(self.fields.workspace, &filters.workspaces) {
            clauses.push(BooleanClause::new(Occur::Must, filter));
        }
        if filters.created_from.is_some() || filters.created_to.is_some() {
            clauses.push(BooleanClause::new(
                Occur::Must,
                Query::range(
                    self.fields.created_at,
                    filters.created_from.map_or(Bound::Unbounded, |value| {
                        Bound::Included(QueryValue::I64(value))
                    }),
                    filters.created_to.map_or(Bound::Unbounded, |value| {
                        Bound::Included(QueryValue::I64(value))
                    }),
                ),
            ));
        }
        let source = match &filters.source_filter {
            CassSourceFilter::All => None,
            CassSourceFilter::Local => Some((self.fields.origin_kind, "local")),
            CassSourceFilter::Remote => Some((self.fields.origin_kind, "ssh")),
            CassSourceFilter::SourceId(source_id) => {
                Some((self.fields.source_id, source_id.as_str()))
            }
        };
        if let Some((field_id, value)) = source {
            clauses.push(BooleanClause::new(
                Occur::Must,
                cass_exact_term(field_id, value.to_owned()),
            ));
        }
        if clauses.len() == 1 {
            clauses.pop().map_or_else(Query::all, |clause| clause.query)
        } else {
            Query::boolean(clauses, None)
        }
    }

    fn lower_term(&self, raw: &str) -> Result<Query, QueryDiagnosticKind> {
        if raw.trim().is_empty() {
            return Ok(Query::empty());
        }
        let parts = cass_operand_parts(raw);
        if parts.is_empty() {
            return Err(QueryDiagnosticKind::DroppedFragment);
        }
        self.lower_compound(&parts)
    }

    fn lower_compound(&self, parts: &[String]) -> Result<Query, QueryDiagnosticKind> {
        let mut queries = Vec::new();
        for part in parts {
            if let Some(query) = self.lower_term_part(part)? {
                queries.push(query);
            }
        }
        Ok(cass_required_query(queries))
    }

    fn lower_term_part(&self, raw: &str) -> Result<Option<Query>, QueryDiagnosticKind> {
        let pattern = CassWildcardPattern::parse(raw);
        let prefix = matches!(pattern, CassWildcardPattern::Prefix(_));
        match pattern {
            CassWildcardPattern::Exact(term) | CassWildcardPattern::Prefix(term) => {
                if term.is_empty() {
                    return Err(QueryDiagnosticKind::DroppedFragment);
                }
                let core = raw.trim_matches('*');
                // These separators cannot occur in an indexed word. A single
                // terminal hyphen before '*' is a valid compound prefix, though.
                let analyze_hyphens = core.is_ascii()
                    && (core.contains("--")
                        || core.starts_with('-')
                        || (!prefix && core.ends_with('-')));
                if !analyze_hyphens && cass_short_ascii_operand_is_admitted(core) {
                    if prefix {
                        // Edge-ngram columns cover only the first 4 KiB of a
                        // body and prefixes through 20 characters. They are
                        // useful for bare-term completion, but cannot answer
                        // an explicit wildcard over the complete document.
                        // The native prefix scorer validates its per-field,
                        // per-leaf expansion bound before returning any hit.
                        return Ok(Some(Query::phrase(
                            Vec::from([
                                QueryField::new(self.fields.title, 1.0),
                                QueryField::new(self.fields.content, 1.0),
                            ]),
                            vec![PositionedTerm::new(0, term)],
                            0,
                            true,
                        )));
                    }
                    return Ok(Some(Query::term(self.fields.searchable(), term)));
                }
                // Analyze the original spelling before case mapping. A mapping
                // can expand a scalar (dotted I), and the resulting token must
                // not be split again after the indexer's normalization.
                let fragments = cass_analyzed_fragments(core)?;
                if fragments.terms.is_empty() {
                    return Err(QueryDiagnosticKind::DroppedFragment);
                }
                if analyze_hyphens
                    || cass_needs_indexed_fragments(raw)
                    || cass_has_mixed_ascii_cjk(raw)
                {
                    let word_tail = fragments
                        .terms
                        .last()
                        .is_some_and(|term| !term.chars().any(is_cass_cjk));
                    let implicit_prefix = (2..=20).contains(&raw.chars().take(21).count());
                    return Ok(Some(self.lower_indexed_fragments(
                        &fragments,
                        (prefix || implicit_prefix) && fragments.ends_with_token && word_tail,
                    )));
                }
                if term.chars().any(is_cass_cjk) {
                    let terms = cass_cjk_terms(&term);
                    return Ok(Some(cass_required_query(
                        terms
                            .into_iter()
                            .map(|text| Query::term(self.fields.searchable(), text))
                            .collect(),
                    )));
                }
                Ok(Some(Query::term(self.fields.searchable(), term)))
            }
            CassWildcardPattern::Suffix(_)
            | CassWildcardPattern::Substring(_)
            | CassWildcardPattern::Complex(_) => {
                if (cass_needs_indexed_fragments(raw) && !cass_word_glob_admitted(raw))
                    || cass_has_mixed_ascii_cjk(raw)
                {
                    // A glob over one dictionary term can include Unicode
                    // letters, but cannot cross tokenizer separators or CJK
                    // bigram runs while preserving their positions.
                    return Err(QueryDiagnosticKind::DroppedFragment);
                }
                if !cass_short_ascii_operand_is_admitted(raw.trim_matches('*'))
                    && cass_analyzed_fragments(raw.trim_matches('*'))?
                        .terms
                        .is_empty()
                {
                    return Err(QueryDiagnosticKind::DroppedFragment);
                }
                Ok(Some(Query::glob(
                    self.fields.regex_fields(),
                    raw.to_lowercase(),
                )))
            }
        }
    }

    fn lower_indexed_fragments(&self, fragments: &CassIndexedFragments, prefix: bool) -> Query {
        let terms = &fragments.terms;
        let fields = Vec::from([
            QueryField::new(self.fields.title, 1.0),
            QueryField::new(self.fields.content, 1.0),
        ]);
        if !terms.iter().any(|term| term.chars().any(is_cass_cjk)) {
            if terms.len() == 1 && !prefix {
                return Query::term(fields, terms[0].clone());
            }
            // Fragments of one source word must be adjacent, ordered, and in
            // one field. An unordered conjunction admits unrelated prose.
            return Query::phrase(
                fields,
                terms
                    .iter()
                    .zip(&fragments.positions)
                    .map(|(text, position)| PositionedTerm::new(*position, text.clone()))
                    .collect(),
                0,
                prefix,
            );
        }
        // CJK bigrams share an analyzer position but are all required: treating
        // them as phrase alternatives would admit only one of the bigrams.
        // A final word prefix expands in the same full-text field as the
        // required bigrams, independently of the legacy prefix-column caps.
        let clauses = [self.fields.title, self.fields.content]
            .into_iter()
            .map(|field| {
                let required = terms
                    .iter()
                    .enumerate()
                    .map(|(index, term)| {
                        let fields = vec![QueryField::new(field, 1.0)];
                        if prefix && index + 1 == terms.len() {
                            Query::phrase(
                                fields,
                                vec![PositionedTerm::new(
                                    fragments.positions[index],
                                    term.clone(),
                                )],
                                0,
                                true,
                            )
                        } else {
                            Query::term(fields, term.clone())
                        }
                    })
                    .collect();
                BooleanClause::new(Occur::Should, cass_required_query(required))
            })
            .collect();
        Query::boolean(clauses, Some(BooleanOperator::Or))
    }

    fn lower_phrase(&self, raw: &str) -> Result<Query, QueryDiagnosticKind> {
        let parts = cass_operand_parts(raw)
            .into_iter()
            .map(|part| part.trim_matches('*').to_owned())
            .collect::<Vec<_>>();
        if parts.is_empty() {
            return Err(QueryDiagnosticKind::DroppedFragment);
        }
        for part in &parts {
            if part.is_empty()
                || part.contains('*')
                || (!cass_short_ascii_operand_is_admitted(part)
                    && cass_analyzed_fragments(part)?.terms.is_empty())
            {
                return Err(QueryDiagnosticKind::DroppedFragment);
            }
        }
        // The index keeps a hyphen only inside a word. Quoted command flags
        // and repeated hyphens must use the same token positions as the document.
        if cass_needs_indexed_fragments(raw)
            || parts.iter().any(|part| cass_has_mixed_ascii_cjk(part))
            || (raw.is_ascii()
                && parts.iter().any(|part| {
                    part.starts_with('-') || part.ends_with('-') || part.contains("--")
                }))
        {
            let fragments = cass_analyzed_fragments(&parts.join(" "))?;
            return Ok(self.lower_indexed_fragments(&fragments, false));
        }
        let terms = parts
            .iter()
            .map(|part| part.to_lowercase())
            .collect::<Vec<_>>();
        if terms.len() > CASS_MAX_QUERY_FRAGMENTS {
            return Err(QueryDiagnosticKind::DroppedFragment);
        }
        if terms.len() <= 1 || terms.iter().any(|term| term.chars().any(is_cass_cjk)) {
            return self.lower_compound(&parts);
        }
        Ok(Query::phrase(
            Vec::from([
                QueryField::new(self.fields.title, 1.0),
                QueryField::new(self.fields.content, 1.0),
            ]),
            terms
                .into_iter()
                .zip(0_u32..)
                .map(|(text, position)| PositionedTerm::new(position, text))
                .collect(),
            0,
            false,
        ))
    }
}

struct CassIndexedFragments {
    terms: Vec<String>,
    positions: Vec<u32>,
    ends_with_token: bool,
}

fn cass_needs_indexed_fragments(raw: &str) -> bool {
    raw.chars().any(|ch| !ch.is_ascii() && !is_cass_cjk(ch))
}

/// A Unicode glob may expand within one non-CJK word. Separators and CJK
/// runs require multiple dictionary terms, which one glob cannot represent.
fn cass_word_glob_admitted(raw: &str) -> bool {
    raw.chars()
        .all(|ch| matches!(ch, '*' | '-') || (ch.is_alphanumeric() && !is_cass_cjk(ch)))
}

/// A mixed operand crosses tokenizer runs even without an unsupported scalar.
/// Keep its ASCII terms and CJK run boundaries: filtering to CJK first would
/// turn `東京abc大阪` into `東京大阪`, dropping `abc` and inventing `京大`.
fn cass_has_mixed_ascii_cjk(raw: &str) -> bool {
    raw.chars().any(is_cass_cjk) && raw.bytes().any(|byte| byte.is_ascii_alphanumeric())
}

/// Preserve combining marks and original case inside affected operands.
/// ASCII punctuation still separates independent unquoted operands; repeated
/// hyphens remain separators while a single compound hyphen is retained.
fn cass_operand_parts(raw: &str) -> Vec<String> {
    if !cass_needs_indexed_fragments(raw) {
        return cass_sanitize_query(raw)
            .split_whitespace()
            .map(str::to_owned)
            .collect();
    }
    raw.split("--")
        .flat_map(|part| {
            part.split(|ch: char| {
                ch.is_whitespace()
                    || (ch.is_ascii() && !ch.is_ascii_alphanumeric() && !matches!(ch, '*' | '-'))
            })
        })
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

/// A short ASCII operand with an alphanumeric byte necessarily emits a token,
/// and no source run can exceed the analyzer's 256-byte boundary. Keep the
/// unchanged common ASCII path free of fragment/position vector allocations.
fn cass_short_ascii_operand_is_admitted(raw: &str) -> bool {
    raw.is_ascii() && raw.len() <= 256 && raw.bytes().any(|byte| byte.is_ascii_alphanumeric())
}

/// Reuse the complete indexing pipeline on the original source spelling.
/// Retain positions and distinct CJK runs, and refuse filtered required tokens
/// rather than compacting a phrase or weakening an expression under OR/NOT.
fn cass_analyzed_fragments(raw: &str) -> Result<CassIndexedFragments, QueryDiagnosticKind> {
    let mut fragments = Vec::new();
    let mut positions = Vec::new();
    let mut covered_to = 0;
    let mut filtered = false;
    let mut overflow = false;
    CassAnalyzer::default().analyze(AnalyzerKind::CassPrefixNormalize, raw, &mut |token| {
        if token.offset_from > covered_to {
            filtered |= raw[covered_to..token.offset_from]
                .chars()
                .any(char::is_alphanumeric);
        }
        covered_to = covered_to.max(token.offset_to);
        if fragments.len() < CASS_MAX_QUERY_FRAGMENTS {
            fragments.push(token.text.clone());
            positions.push(token.position);
        } else {
            overflow = true;
        }
    });
    filtered |= raw[covered_to..].chars().any(char::is_alphanumeric);
    if filtered {
        return Err(QueryDiagnosticKind::TermLengthLimit);
    }
    if overflow {
        return Err(QueryDiagnosticKind::DroppedFragment);
    }
    Ok(CassIndexedFragments {
        terms: fragments,
        positions,
        ends_with_token: covered_to == raw.len(),
    })
}

fn required_cass_field<F>(
    schema: SchemaDescriptor,
    name: &'static str,
    accepts: F,
) -> Result<FieldDescriptor, CassQueryParserConfigError>
where
    F: FnOnce(FieldKind) -> bool,
{
    let Some(field) = schema.fields.iter().find(|field| field.name == name) else {
        return Err(CassQueryParserConfigError::MissingField {
            schema: schema.name,
            field: name,
        });
    };
    if !accepts(field.kind) {
        return Err(CassQueryParserConfigError::InvalidField {
            schema: schema.name,
            field: name,
        });
    }
    Ok(*field)
}

fn cass_string_filter(field_id: u16, values: &[String]) -> Option<Query> {
    let clauses = values
        .iter()
        .map(|value| BooleanClause::new(Occur::Should, cass_exact_term(field_id, value.to_owned())))
        .collect::<Vec<_>>();
    (!clauses.is_empty()).then(|| Query::boolean(clauses, None))
}

fn cass_exact_term(field_id: u16, text: String) -> Query {
    Query::term(Vec::from([QueryField::new(field_id, 1.0)]), text)
}

fn cass_required_query(mut queries: Vec<Query>) -> Query {
    queries.retain(|query| !query.is_empty());
    match queries.len() {
        0 => Query::empty(),
        1 => queries.pop().unwrap_or_else(Query::empty),
        _ => Query::boolean(
            queries
                .into_iter()
                .map(|query| BooleanClause::new(Occur::Must, query))
                .collect(),
            Some(BooleanOperator::And),
        ),
    }
}

fn cass_cjk_terms(term: &str) -> Vec<String> {
    let chars = term
        .chars()
        .filter(|ch| is_cass_cjk(*ch))
        .collect::<Vec<_>>();
    if chars.len() <= 1 {
        return chars.into_iter().map(|ch| ch.to_string()).collect();
    }
    chars
        .windows(2)
        .map(|pair| pair.iter().collect::<String>())
        .collect()
}

fn cass_complement(query: Query) -> Query {
    Query::boolean(
        Vec::from([
            BooleanClause::new(Occur::Must, Query::all()),
            BooleanClause::new(Occur::MustNot, query),
        ]),
        None,
    )
}

#[cfg(any(test, feature = "conformance-internals"))]
fn cass_observation_preflight(
    raw_query: &str,
    filters: &CassQueryFilters,
) -> Result<(), CassQueryObservationError> {
    cass_observation_bound(
        "raw_query_bytes",
        raw_query.len(),
        MAX_CASS_OBSERVATION_RAW_QUERY_BYTES,
    )?;

    let source_value = match &filters.source_filter {
        CassSourceFilter::SourceId(value) => Some(value.as_str()),
        CassSourceFilter::All | CassSourceFilter::Local | CassSourceFilter::Remote => None,
    };
    let filter_count = filters
        .agents
        .len()
        .checked_add(filters.workspaces.len())
        .and_then(|count| count.checked_add(usize::from(source_value.is_some())))
        .unwrap_or(usize::MAX);
    cass_observation_bound(
        "filter_value_count",
        filter_count,
        MAX_CASS_OBSERVATION_FILTER_VALUES,
    )?;

    let mut aggregate_bytes = 0_usize;
    for value in filters
        .agents
        .iter()
        .chain(&filters.workspaces)
        .map(String::as_str)
        .chain(source_value)
    {
        cass_observation_bound(
            "filter_value_bytes",
            value.len(),
            MAX_CASS_OBSERVATION_FILTER_VALUE_BYTES,
        )?;
        aggregate_bytes = aggregate_bytes.saturating_add(value.len());
        cass_observation_bound(
            "aggregate_filter_bytes",
            aggregate_bytes,
            MAX_CASS_OBSERVATION_FILTER_BYTES,
        )?;
    }
    Ok(())
}

#[cfg(any(test, feature = "conformance-internals"))]
fn cass_observation_bound(
    field: &'static str,
    actual: usize,
    limit: usize,
) -> Result<(), CassQueryObservationError> {
    if actual > limit {
        return Err(CassQueryObservationError::BoundExceeded {
            field,
            actual,
            limit,
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CassLexToken {
    Term { text: String, offset: usize },
    Phrase { text: String, offset: usize },
    And { offset: usize },
    Or { offset: usize },
    Not { offset: usize },
    LParen { offset: usize },
    RParen { offset: usize },
}

impl CassLexToken {
    #[cfg(any(test, feature = "conformance-internals"))]
    fn observed(&self) -> CassQueryToken {
        match self {
            Self::Term { text, offset } => CassQueryToken::Term {
                text: text.clone(),
                byte_offset: *offset,
            },
            Self::Phrase { text, offset } => CassQueryToken::Phrase {
                text: text.clone(),
                byte_offset: *offset,
            },
            Self::And { offset } => CassQueryToken::And {
                byte_offset: *offset,
            },
            Self::Or { offset } => CassQueryToken::Or {
                byte_offset: *offset,
            },
            Self::Not { offset } => CassQueryToken::Not {
                byte_offset: *offset,
            },
            Self::LParen { offset } => CassQueryToken::LParen {
                byte_offset: *offset,
            },
            Self::RParen { offset } => CassQueryToken::RParen {
                byte_offset: *offset,
            },
        }
    }
}

fn cass_lex(query: &str, diagnostics: &mut Vec<QueryDiagnostic>) -> Vec<CassLexToken> {
    let mut tokens = Vec::new();
    let mut chars = query.char_indices().peekable();
    let mut word = String::new();
    let mut word_offset = 0_usize;
    // Match each closer to its opener: true is a Boolean group, false is
    // literal punctuation in a code term. A call's ')' must not close an
    // enclosing group and let a following OR escape that group's scope.
    let mut open_parentheses = Vec::new();
    while let Some((offset, ch)) = chars.next() {
        match ch {
            '(' if word.is_empty() => {
                tokens.push(CassLexToken::LParen { offset });
                open_parentheses.push(true);
            }
            ')' if open_parentheses.last() == Some(&true) => {
                cass_flush_word(&mut tokens, &mut word, word_offset);
                tokens.push(CassLexToken::RParen { offset });
                open_parentheses.pop();
            }
            '"' => {
                cass_flush_word(&mut tokens, &mut word, word_offset);
                let mut phrase = String::new();
                let mut closed = false;
                for (_, next) in chars.by_ref() {
                    if next == '"' {
                        closed = true;
                        break;
                    }
                    phrase.push(next);
                }
                // An explicitly quoted empty operand is still required by
                // its Boolean context. Dropping it would broaden `a AND ""`.
                tokens.push(CassLexToken::Phrase {
                    text: phrase,
                    offset,
                });
                if !closed {
                    emit_diagnostic(
                        diagnostics,
                        QueryDiagnostic {
                            kind: QueryDiagnosticKind::SyntaxRecovery,
                            message: "CASS syntax recovery: unterminated phrase".to_owned(),
                            byte_offset: Some(offset),
                            fragment: None,
                        },
                    );
                }
            }
            '&' if chars.peek().is_some_and(|(_, next)| *next == '&') => {
                chars.next();
                cass_flush_word(&mut tokens, &mut word, word_offset);
                tokens.push(CassLexToken::And { offset });
            }
            '|' if chars.peek().is_some_and(|(_, next)| *next == '|') => {
                chars.next();
                cass_flush_word(&mut tokens, &mut word, word_offset);
                tokens.push(CassLexToken::Or { offset });
            }
            '-' if word.is_empty() => tokens.push(CassLexToken::Not { offset }),
            ' ' | '\t' | '\n' => {
                cass_flush_word(&mut tokens, &mut word, word_offset);
            }
            _ => {
                match ch {
                    '(' => open_parentheses.push(false),
                    ')' => {
                        open_parentheses.pop();
                    }
                    _ => {}
                }
                if word.is_empty() {
                    word_offset = offset;
                }
                word.push(ch);
            }
        }
    }
    cass_flush_word(&mut tokens, &mut word, word_offset);
    tokens
}

fn cass_flush_word(tokens: &mut Vec<CassLexToken>, word: &mut String, offset: usize) {
    if word.is_empty() {
        return;
    }
    let text = std::mem::take(word);
    let token = if text.eq_ignore_ascii_case("AND") {
        CassLexToken::And { offset }
    } else if text.eq_ignore_ascii_case("OR") {
        CassLexToken::Or { offset }
    } else if text.eq_ignore_ascii_case("NOT") {
        CassLexToken::Not { offset }
    } else {
        CassLexToken::Term { text, offset }
    };
    tokens.push(token);
}

#[derive(Debug)]
struct CassNode {
    query: Query,
    negative: bool,
}

/// Recursive-descent parser over the lexed CASS tokens:
///
/// ```text
/// query   := or
/// or      := and (OR and)*
/// and     := unary ([AND] unary)*      adjacent operands are an implied AND
/// unary   := NOT* primary              an odd count of NOTs negates
/// primary := TERM | PHRASE | '(' or ')'
/// ```
struct CassGrammar {
    parser: CassQueryParser,
    tokens: Vec<CassLexToken>,
    position: usize,
    /// Parentheses entered and not yet closed.
    open_groups: usize,
    diagnostics: Vec<QueryDiagnostic>,
    /// Refusals cannot be recovered away or complemented by the grammar.
    normalization_failed: bool,
}

impl CassGrammar {
    fn parse(&mut self) -> Option<CassNode> {
        self.parse_or()
    }

    fn peek(&self) -> Option<&CassLexToken> {
        self.tokens.get(self.position)
    }

    /// A `)` outside any group cannot reach the parser, because the lexer
    /// emits one only while a group is open; it is recovered, not trusted.
    fn parse_or(&mut self) -> Option<CassNode> {
        let mut operands = Vec::new();
        let mut pending_or = None;
        loop {
            match self.peek() {
                None => break,
                Some(CassLexToken::RParen { .. }) if self.open_groups > 0 => break,
                Some(CassLexToken::RParen { offset }) => {
                    let offset = *offset;
                    self.position += 1;
                    self.syntax_diagnostic("unmatched ')' was ignored", offset);
                    continue;
                }
                Some(CassLexToken::Or { offset }) => {
                    let offset = *offset;
                    self.position += 1;
                    if operands.is_empty() || pending_or.is_some() {
                        self.syntax_diagnostic(
                            "OR without an adjacent operand was recovered",
                            offset,
                        );
                    }
                    pending_or = Some(offset);
                    continue;
                }
                Some(_) => {}
            }
            if let Some(node) = self.parse_and() {
                operands.push(node);
                pending_or = None;
            }
        }
        if let Some(offset) = pending_or {
            self.syntax_diagnostic("dangling binary operator has no operand", offset);
        }
        cass_combine_or(operands)
    }

    fn parse_and(&mut self) -> Option<CassNode> {
        let mut operands = Vec::new();
        let mut pending_and = None;
        loop {
            match self.peek() {
                None | Some(CassLexToken::Or { .. } | CassLexToken::RParen { .. }) => break,
                Some(CassLexToken::And { offset }) => {
                    let offset = *offset;
                    self.position += 1;
                    if operands.is_empty() || pending_and.is_some() {
                        self.syntax_diagnostic(
                            "AND without an adjacent operand was recovered",
                            offset,
                        );
                    }
                    pending_and = Some(offset);
                    continue;
                }
                Some(_) => {}
            }
            if let Some(node) = self.parse_unary() {
                operands.push(node);
            }
            pending_and = None;
        }
        if let Some(offset) = pending_and {
            self.syntax_diagnostic("dangling binary operator has no operand", offset);
        }
        cass_combine_and(operands)
    }

    fn parse_unary(&mut self) -> Option<CassNode> {
        let mut negated = false;
        let mut first_not = None;
        while let Some(CassLexToken::Not { offset }) = self.peek() {
            first_not.get_or_insert(*offset);
            negated = !negated;
            self.position += 1;
        }
        match (self.peek(), first_not) {
            (
                Some(
                    CassLexToken::Term { .. }
                    | CassLexToken::Phrase { .. }
                    | CassLexToken::LParen { .. },
                ),
                _,
            ) => {}
            (Some(CassLexToken::And { .. }), Some(offset)) => {
                self.syntax_diagnostic("NOT has no operand before AND", offset);
                return None;
            }
            (_, Some(offset)) => {
                self.syntax_diagnostic("dangling NOT has no operand", offset);
                return None;
            }
            (_, None) => return None,
        }
        let mut node = self.parse_primary()?;
        if negated {
            node.negative = !node.negative;
        }
        Some(node)
    }

    fn parse_primary(&mut self) -> Option<CassNode> {
        let token = self.tokens.get(self.position)?.clone();
        self.position += 1;
        match token {
            CassLexToken::Term { text, offset } => {
                if cass_sanitize_query(&text).trim().is_empty() {
                    self.syntax_diagnostic("unindexable term operand matches nothing", offset);
                }
                let query = match self.parser.lower_term(&text) {
                    Ok(query) => query,
                    Err(kind) => {
                        self.normalization_failure(kind, offset);
                        return None;
                    }
                };
                if query.is_empty() {
                    self.syntax_diagnostic("empty term operand was skipped", offset);
                    return None;
                }
                Some(CassNode {
                    query,
                    negative: false,
                })
            }
            CassLexToken::Phrase { text, offset } => {
                let query = match self.parser.lower_phrase(&text) {
                    Ok(query) => query,
                    Err(kind) => {
                        self.normalization_failure(kind, offset);
                        return None;
                    }
                };
                if query.is_empty() {
                    self.syntax_diagnostic("empty phrase operand was skipped", offset);
                    return None;
                }
                Some(CassNode {
                    query,
                    negative: false,
                })
            }
            CassLexToken::LParen { offset } => {
                self.open_groups += 1;
                let inner = self.parse_or();
                self.open_groups -= 1;
                if matches!(self.peek(), Some(CassLexToken::RParen { .. })) {
                    self.position += 1;
                } else {
                    self.syntax_diagnostic("unclosed '(' was closed at the end", offset);
                }
                if inner.is_none() && !self.normalization_failed {
                    self.normalization_failed = true;
                    emit_diagnostic(
                        &mut self.diagnostics,
                        QueryDiagnostic {
                            kind: QueryDiagnosticKind::DroppedFragment,
                            message: "CASS empty group has no searchable operand; refusing the complete query"
                                .to_owned(),
                            byte_offset: Some(offset),
                            fragment: None,
                        },
                    );
                }
                inner
            }
            // Operators never reach here: parse_unary admits only operands.
            CassLexToken::And { .. }
            | CassLexToken::Or { .. }
            | CassLexToken::Not { .. }
            | CassLexToken::RParen { .. } => None,
        }
    }

    fn normalization_failure(&mut self, kind: QueryDiagnosticKind, offset: usize) {
        self.normalization_failed = true;
        emit_diagnostic(
            &mut self.diagnostics,
            QueryDiagnostic {
                kind,
                message: "CASS operand cannot be represented by indexed terms within the query bounds; refusing the complete query".to_owned(),
                byte_offset: Some(offset),
                fragment: None,
            },
        );
    }

    fn syntax_diagnostic(&mut self, message: &str, offset: usize) {
        emit_diagnostic(
            &mut self.diagnostics,
            QueryDiagnostic {
                kind: QueryDiagnosticKind::SyntaxRecovery,
                message: format!("CASS syntax recovery: {message}"),
                byte_offset: Some(offset),
                fragment: None,
            },
        );
    }
}

/// Disjunction of `operands`. A negative operand denotes its complement, so
/// it is wrapped in `All + MustNot` before joining the disjunction.
fn cass_combine_or(mut operands: Vec<CassNode>) -> Option<CassNode> {
    if operands.len() <= 1 {
        return operands.pop();
    }
    let clauses = operands
        .into_iter()
        .map(|node| {
            let query = if node.negative {
                cass_complement(node.query)
            } else {
                node.query
            };
            BooleanClause::new(Occur::Should, query)
        })
        .collect();
    Some(CassNode {
        query: Query::boolean(clauses, Some(BooleanOperator::Or)),
        negative: false,
    })
}

/// Conjunction of `operands`: positives are `Must`, negatives `MustNot`. A
/// conjunction of negatives alone is anchored on `All`, since exclusions
/// need a universe to exclude from.
fn cass_combine_and(mut operands: Vec<CassNode>) -> Option<CassNode> {
    if operands.len() <= 1 {
        return operands.pop();
    }
    let mut clauses: Vec<BooleanClause> = operands
        .into_iter()
        .map(|node| {
            let occur = if node.negative {
                Occur::MustNot
            } else {
                Occur::Must
            };
            BooleanClause::new(occur, node.query)
        })
        .collect();
    if clauses.iter().all(|clause| clause.occur == Occur::MustNot) {
        if clauses.try_reserve_exact(1).is_err() {
            return None;
        }
        clauses.insert(0, BooleanClause::new(Occur::Must, Query::all()));
    }
    Some(CassNode {
        query: Query::boolean(clauses, Some(BooleanOperator::And)),
        negative: false,
    })
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "tantivy-oracle")]
    use std::collections::BTreeSet;
    use std::io::{self, Write};
    use std::sync::{Arc, Mutex};

    #[cfg(feature = "tantivy-oracle")]
    use frankensearch_core::traits::LexicalWrite;
    #[cfg(feature = "tantivy-oracle")]
    use frankensearch_core::types::IndexableDocument;
    #[cfg(feature = "tantivy-oracle")]
    use frankensearch_lexical::TantivyIndex;
    use serde_json::{Value, json};

    use super::*;
    use crate::schema::{
        Analyzer, CASS_SEMANTIC_SCHEMA, DEFAULT_SCHEMA, FSFS_CHUNK_SCHEMA, FieldDescriptor,
        FieldKind, SchemaDescriptor,
    };
    #[cfg(feature = "tantivy-oracle")]
    use crate::scribe::{CassAnalyzer, cass_generate_edge_ngrams};

    const TYPED_FIELDS: [FieldDescriptor; 7] = [
        FieldDescriptor {
            id: 0,
            name: "id",
            kind: FieldKind::Keyword,
            stored: true,
        },
        FieldDescriptor {
            id: 1,
            name: "content",
            kind: FieldKind::Text {
                analyzer: Analyzer::FrankensearchDefault,
                positions: true,
            },
            stored: true,
        },
        FieldDescriptor {
            id: 2,
            name: "title",
            kind: FieldKind::Text {
                analyzer: Analyzer::FrankensearchDefault,
                positions: true,
            },
            stored: true,
        },
        FieldDescriptor {
            id: 3,
            name: "signed",
            kind: FieldKind::I64 {
                indexed: true,
                fast: false,
            },
            stored: false,
        },
        FieldDescriptor {
            id: 4,
            name: "unsigned",
            kind: FieldKind::U64 {
                indexed: false,
                fast: true,
            },
            stored: false,
        },
        FieldDescriptor {
            id: 5,
            name: "stored",
            kind: FieldKind::StoredOnly,
            stored: true,
        },
        FieldDescriptor {
            id: 6,
            name: "summary",
            kind: FieldKind::Text {
                analyzer: Analyzer::FrankensearchDefault,
                positions: false,
            },
            stored: false,
        },
    ];

    const TYPED_SCHEMA: SchemaDescriptor = SchemaDescriptor {
        name: "query-parser-typed-test",
        fields: &TYPED_FIELDS,
    };

    fn parser() -> DefaultQueryParser {
        DefaultQueryParser::new(DEFAULT_SCHEMA).expect("default schema supports its parser")
    }

    #[test]
    fn cache_heap_bytes_includes_spare_capacity_and_disconnected_nodes() {
        const RESERVE: usize = 4_096;
        let text = || {
            let mut text = String::with_capacity(RESERVE);
            text.push('x');
            text
        };
        let cases = [
            QueryNode::Term {
                fields: Vec::with_capacity(RESERVE),
                text: String::new(),
            },
            QueryNode::Term {
                fields: Vec::new(),
                text: text(),
            },
            QueryNode::Phrase {
                fields: Vec::with_capacity(RESERVE),
                terms: Vec::new(),
                slop: 0,
                prefix: false,
            },
            QueryNode::Phrase {
                fields: Vec::new(),
                terms: Vec::with_capacity(RESERVE),
                slop: 0,
                prefix: false,
            },
            QueryNode::Phrase {
                fields: Vec::new(),
                terms: vec![PositionedTerm::new(0, text())],
                slop: 0,
                prefix: false,
            },
            QueryNode::Boolean {
                clauses: Vec::with_capacity(RESERVE),
                operator: None,
            },
            QueryNode::Range {
                field_id: 0,
                lower: Bound::Included(QueryValue::Str(text())),
                upper: Bound::Excluded(QueryValue::Str(text())),
            },
            QueryNode::Set {
                field_id: 0,
                values: Vec::with_capacity(RESERVE),
            },
            QueryNode::Set {
                field_id: 0,
                values: vec![QueryValue::Str(text())],
            },
            QueryNode::Glob {
                field_ids: Vec::with_capacity(RESERVE),
                pattern: String::new(),
            },
            QueryNode::Glob {
                field_ids: Vec::new(),
                pattern: text(),
            },
        ];
        for node in cases {
            let query = Query::new(node);
            assert!(
                query.cache_heap_bytes() >= RESERVE,
                "cache charge missed an owned buffer in {:?}",
                query.root(),
            );
        }

        let mut nodes = Vec::with_capacity(RESERVE);
        nodes.push(QueryNode::Term {
            fields: Vec::new(),
            text: text(),
        });
        let expected = nodes.capacity() * std::mem::size_of::<QueryNode>() + RESERVE;
        let query = Query {
            nodes,
            root: QueryNode::All,
        };
        assert!(query.cache_heap_bytes() >= expected);
    }

    /// Whether `node` is the default two-field expansion group of `text`:
    /// `Boolean[Should content-term, Should title-term(^2)]` — the shape an
    /// unfielded term lowers to under the structural mirror (bd-5o5z8),
    /// matching tantivy's nested `(content OR title^2)` evaluation unit.
    fn is_expansion_group(query: &Query, node: QueryNodeId, text: &str) -> bool {
        let QueryNode::Boolean { clauses, .. } = query.node(node) else {
            return false;
        };
        clauses.len() == 2
            && clauses.iter().all(|clause| clause.occur == Occur::Should)
            && is_single_field_term(query, clauses[0].query, text, QueryField::new(1, 1.0))
            && is_single_field_term(
                query,
                clauses[1].query,
                text,
                QueryField::new(2, TITLE_BOOST),
            )
    }

    fn is_single_field_term(
        query: &Query,
        node: QueryNodeId,
        text: &str,
        field: QueryField,
    ) -> bool {
        matches!(
            query.node(node),
            QueryNode::Term { fields, text: candidate }
                if candidate == text && fields.as_slice() == [field]
        )
    }

    fn is_default_term(query: &Query, text: &str) -> bool {
        let QueryNode::Boolean {
            clauses,
            operator: None,
        } = query.root()
        else {
            return false;
        };
        clauses.len() == 2
            && clauses.iter().all(|clause| clause.occur == Occur::Should)
            && is_single_field_term(query, clauses[0].query, text, QueryField::new(1, 1.0))
            && is_single_field_term(
                query,
                clauses[1].query,
                text,
                QueryField::new(2, TITLE_BOOST),
            )
    }

    fn term_leaf_count(query: &Query, text: &str) -> usize {
        let mut pending = Vec::new();
        assert!(pending.try_reserve_exact(query.node_count()).is_ok());
        pending.push(query.root_id());
        let mut count = 0;
        while let Some(node) = pending.pop() {
            match query.node(node) {
                QueryNode::Term {
                    text: candidate, ..
                } => count += usize::from(candidate == text),
                QueryNode::Boolean { clauses, .. } => {
                    pending.extend(clauses.iter().rev().map(|clause| clause.query));
                }
                QueryNode::Boost { query: child, .. } => pending.push(*child),
                QueryNode::Empty
                | QueryNode::AllocationFailure { .. }
                | QueryNode::All
                | QueryNode::Phrase { .. }
                | QueryNode::Range { .. }
                | QueryNode::Set { .. }
                | QueryNode::Glob { .. } => {}
            }
        }
        count
    }

    fn query_subtree_eq(query: &Query, left: QueryNodeId, right: QueryNodeId) -> bool {
        let mut keys = Vec::new();
        assert!(keys.try_reserve_exact(query.nodes.len()).is_ok());
        for node in &query.nodes {
            keys.push(canonical_sort_key_for_node(node, &keys));
        }
        canonical_child_key(&keys, left) == canonical_child_key(&keys, right)
    }

    #[derive(Debug, Clone, Copy)]
    struct EvalDoc {
        id: &'static str,
        content: &'static str,
        title: &'static str,
    }

    #[cfg(feature = "tantivy-oracle")]
    #[derive(Debug, Clone, Copy)]
    struct CassEvalDoc {
        msg_idx: u64,
        agent: &'static str,
        workspace: Option<&'static str>,
        created_at: Option<i64>,
        title: &'static str,
        content: &'static str,
        source_id: &'static str,
        origin_kind: &'static str,
    }

    fn analyzed_terms(text: &str) -> Vec<String> {
        let mut analyzer = FrankensearchTokenizer::default();
        let mut terms = Vec::new();
        let result = analyze_admitted(
            &mut analyzer,
            AnalyzerKind::FrankensearchDefault,
            text,
            &mut |token| terms.push(token.text.clone()),
        );
        assert!(result.is_ok(), "default analyzer is registered");
        terms
    }

    #[cfg(feature = "tantivy-oracle")]
    fn cass_analyzed_terms(text: &str, analyzer_kind: AnalyzerKind) -> Vec<PositionedTerm> {
        let mut analyzer = CassAnalyzer::default();
        let mut terms = Vec::new();
        let result = analyze_admitted(&mut analyzer, analyzer_kind, text, &mut |token| {
            terms.push(PositionedTerm::new(token.position, token.text.clone()));
        });
        assert!(result.is_ok(), "CASS analyzer is registered");
        terms
    }

    #[cfg(feature = "tantivy-oracle")]
    fn cass_field_text(doc: CassEvalDoc, field_id: u16) -> Option<&'static str> {
        match CASS_SEMANTIC_SCHEMA.fields.get(usize::from(field_id))?.name {
            "agent" => Some(doc.agent),
            "workspace" => doc.workspace,
            "title" => Some(doc.title),
            "content" => Some(doc.content),
            "source_id" => Some(doc.source_id),
            "origin_kind" => Some(doc.origin_kind),
            _ => None,
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    fn cass_field_terms(doc: CassEvalDoc, field_id: u16) -> Vec<PositionedTerm> {
        let Some(field) = CASS_SEMANTIC_SCHEMA.fields.get(usize::from(field_id)) else {
            return Vec::new();
        };
        match field.name {
            "title" => cass_analyzed_terms(doc.title, AnalyzerKind::CassHyphenNormalize),
            "content" => cass_analyzed_terms(doc.content, AnalyzerKind::CassHyphenNormalize),
            "title_prefix" => cass_analyzed_terms(
                &cass_generate_edge_ngrams(doc.title),
                AnalyzerKind::CassPrefixNormalize,
            ),
            "content_prefix" => cass_analyzed_terms(
                &cass_generate_edge_ngrams(doc.content),
                AnalyzerKind::CassPrefixNormalize,
            ),
            _ => cass_field_text(doc, field_id)
                .map_or_else(Vec::new, |text| vec![PositionedTerm::new(0, text)]),
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    fn cass_term_matches(doc: CassEvalDoc, field: QueryField, needle: &str) -> bool {
        cass_field_terms(doc, field.field_id)
            .iter()
            .any(|term| term.text == needle)
    }

    #[cfg(feature = "tantivy-oracle")]
    fn cass_phrase_matches(
        doc: CassEvalDoc,
        field: QueryField,
        phrase: &[PositionedTerm],
        prefix: bool,
    ) -> bool {
        let haystack = cass_field_terms(doc, field.field_id);
        let Some(first) = phrase.first() else {
            return false;
        };
        haystack.iter().any(|candidate| {
            (candidate.text == first.text
                || (prefix && phrase.len() == 1 && candidate.text.starts_with(&first.text)))
                && phrase.iter().enumerate().all(|(index, needle)| {
                    let position = candidate
                        .position
                        .saturating_add(needle.position.saturating_sub(first.position));
                    haystack.iter().any(|term| {
                        term.position == position
                            && if prefix && index + 1 == phrase.len() {
                                term.text.starts_with(&needle.text)
                            } else {
                                term.text == needle.text
                            }
                    })
                })
        })
    }

    #[cfg(feature = "tantivy-oracle")]
    fn cass_bound_matches(
        value: i64,
        lower: &Bound<QueryValue>,
        upper: &Bound<QueryValue>,
    ) -> bool {
        let lower_matches = match lower {
            Bound::Included(QueryValue::I64(lower)) => value >= *lower,
            Bound::Excluded(QueryValue::I64(lower)) => value > *lower,
            Bound::Unbounded => true,
            Bound::Included(_) | Bound::Excluded(_) => false,
        };
        let upper_matches = match upper {
            Bound::Included(QueryValue::I64(upper)) => value <= *upper,
            Bound::Excluded(QueryValue::I64(upper)) => value < *upper,
            Bound::Unbounded => true,
            Bound::Included(_) | Bound::Excluded(_) => false,
        };
        lower_matches && upper_matches
    }

    #[cfg(feature = "tantivy-oracle")]
    fn star_glob_matches(pattern: &str, text: &str) -> bool {
        let pattern = pattern.chars().collect::<Vec<_>>();
        let text = text.chars().collect::<Vec<_>>();
        let mut pattern_index = 0_usize;
        let mut text_index = 0_usize;
        let mut star_index = None;
        let mut star_match = 0_usize;
        while text_index < text.len() {
            if pattern.get(pattern_index) == text.get(text_index) {
                pattern_index += 1;
                text_index += 1;
            } else if pattern.get(pattern_index) == Some(&'*') {
                star_index = Some(pattern_index);
                pattern_index += 1;
                star_match = text_index;
            } else if let Some(star) = star_index {
                star_match += 1;
                text_index = star_match;
                pattern_index = star + 1;
            } else {
                return false;
            }
        }
        pattern[pattern_index..].iter().all(|ch| *ch == '*')
    }

    fn evaluate_query(query: &Query, mut evaluate_leaf: impl FnMut(&QueryNode) -> bool) -> bool {
        enum EvalTask {
            Visit(QueryNodeId),
            Boolean(QueryNodeId),
        }

        let node_count = query.node_count();
        let mut pending = Vec::new();
        let mut values = Vec::new();
        assert!(
            pending
                .try_reserve_exact(node_count.saturating_mul(2))
                .is_ok()
        );
        assert!(values.try_reserve_exact(node_count).is_ok());
        pending.push(EvalTask::Visit(query.root_id()));
        while let Some(task) = pending.pop() {
            match task {
                EvalTask::Visit(node) => match query.node(node) {
                    QueryNode::Boolean { clauses, .. } => {
                        pending.push(EvalTask::Boolean(node));
                        pending.extend(
                            clauses
                                .iter()
                                .rev()
                                .map(|clause| EvalTask::Visit(clause.query)),
                        );
                    }
                    QueryNode::Boost { query: child, .. } => {
                        pending.push(EvalTask::Visit(*child));
                    }
                    leaf => values.push(evaluate_leaf(leaf)),
                },
                EvalTask::Boolean(node) => {
                    let QueryNode::Boolean { clauses, .. } = query.node(node) else {
                        return false;
                    };
                    let mut has_must = false;
                    let mut should_count = 0_usize;
                    let mut should_match = false;
                    let mut rejected = false;
                    for clause in clauses.iter().rev() {
                        let Some(child_matches) = values.pop() else {
                            return false;
                        };
                        match clause.occur {
                            Occur::Must => {
                                has_must = true;
                                rejected |= !child_matches;
                            }
                            Occur::Should => {
                                should_count += 1;
                                should_match |= child_matches;
                            }
                            Occur::MustNot => rejected |= child_matches,
                        }
                    }
                    values.push(!rejected && (has_must || (should_count != 0 && should_match)));
                }
            }
        }
        values.pop().unwrap_or(false)
    }

    #[cfg(feature = "tantivy-oracle")]
    fn cass_ast_matches(query: &Query, doc: CassEvalDoc) -> bool {
        evaluate_query(query, |node| match node {
            QueryNode::Empty | QueryNode::AllocationFailure { .. } => false,
            QueryNode::All => true,
            QueryNode::Term { fields, text } => fields
                .iter()
                .copied()
                .any(|field| cass_term_matches(doc, field, text)),
            QueryNode::Phrase {
                fields,
                terms,
                prefix,
                ..
            } => fields
                .iter()
                .copied()
                .any(|field| cass_phrase_matches(doc, field, terms, *prefix)),
            QueryNode::Range {
                field_id,
                lower,
                upper,
            } if CASS_SEMANTIC_SCHEMA.fields[usize::from(*field_id)].name == "created_at" => doc
                .created_at
                .is_some_and(|value| cass_bound_matches(value, lower, upper)),
            QueryNode::Range { .. } => false,
            QueryNode::Set { field_id, values } => {
                cass_field_text(doc, *field_id).is_some_and(|actual| {
                    values
                        .iter()
                        .any(|value| value == &QueryValue::Str(actual.to_owned()))
                })
            }
            QueryNode::Glob { field_ids, pattern } => field_ids.iter().copied().any(|field_id| {
                cass_field_terms(doc, field_id)
                    .iter()
                    .any(|term| star_glob_matches(pattern, &term.text))
            }),
            QueryNode::Boolean { .. } | QueryNode::Boost { .. } => false,
        })
    }

    fn field_text(doc: EvalDoc, field_id: u16) -> Option<&'static str> {
        match DEFAULT_SCHEMA.fields.get(usize::from(field_id))?.name {
            "id" => Some(doc.id),
            "content" => Some(doc.content),
            "title" => Some(doc.title),
            _ => None,
        }
    }

    fn field_term_matches(doc: EvalDoc, field: QueryField, needle: &str) -> bool {
        let Some(text) = field_text(doc, field.field_id) else {
            return false;
        };
        if DEFAULT_SCHEMA.fields[usize::from(field.field_id)].kind == FieldKind::Keyword {
            text == needle
        } else {
            analyzed_terms(text).iter().any(|term| term == needle)
        }
    }

    fn field_phrase_matches(
        doc: EvalDoc,
        field: QueryField,
        phrase: &[PositionedTerm],
        prefix: bool,
    ) -> bool {
        let Some(text) = field_text(doc, field.field_id) else {
            return false;
        };
        let haystack = analyzed_terms(text);
        let Some(first_position) = phrase.first().map(|term| term.position) else {
            return false;
        };
        haystack.iter().enumerate().any(|(start, _)| {
            phrase.iter().enumerate().all(|(index, term)| {
                let relative = term.position.saturating_sub(first_position);
                let Ok(relative) = usize::try_from(relative) else {
                    return false;
                };
                let Some(candidate) = haystack.get(start.saturating_add(relative)) else {
                    return false;
                };
                if prefix && index + 1 == phrase.len() {
                    candidate.starts_with(&term.text)
                } else {
                    candidate == &term.text
                }
            })
        })
    }

    fn string_bound_matches(
        value: &str,
        lower: &Bound<QueryValue>,
        upper: &Bound<QueryValue>,
    ) -> bool {
        let lower_matches = match lower {
            Bound::Included(QueryValue::Str(lower)) => value >= lower.as_str(),
            Bound::Excluded(QueryValue::Str(lower)) => value > lower.as_str(),
            Bound::Unbounded => true,
            Bound::Included(_) | Bound::Excluded(_) => false,
        };
        let upper_matches = match upper {
            Bound::Included(QueryValue::Str(upper)) => value <= upper.as_str(),
            Bound::Excluded(QueryValue::Str(upper)) => value < upper.as_str(),
            Bound::Unbounded => true,
            Bound::Included(_) | Bound::Excluded(_) => false,
        };
        lower_matches && upper_matches
    }

    fn ast_matches(query: &Query, doc: EvalDoc) -> bool {
        evaluate_query(query, |node| match node {
            QueryNode::Empty | QueryNode::AllocationFailure { .. } => false,
            QueryNode::All => true,
            QueryNode::Term { fields, text } => fields
                .iter()
                .copied()
                .any(|field| field_term_matches(doc, field, text)),
            QueryNode::Phrase {
                fields,
                terms,
                prefix,
                ..
            } => fields
                .iter()
                .copied()
                .any(|field| field_phrase_matches(doc, field, terms, *prefix)),
            QueryNode::Range {
                field_id,
                lower,
                upper,
            } => field_text(doc, *field_id)
                .is_some_and(|value| string_bound_matches(value, lower, upper)),
            QueryNode::Set { field_id, values } => {
                field_text(doc, *field_id).is_some_and(|value| {
                    values
                        .iter()
                        .any(|candidate| candidate == &QueryValue::Str(value.to_owned()))
                })
            }
            QueryNode::Glob { field_ids, pattern } => field_ids
                .iter()
                .copied()
                .any(|field_id| field_text(doc, field_id).is_some_and(|value| value == pattern)),
            QueryNode::Boolean { .. } | QueryNode::Boost { .. } => false,
        })
    }

    fn field_name(schema: SchemaDescriptor, field_id: u16) -> &'static str {
        schema.fields[usize::from(field_id)].name
    }

    fn value_json(value: &QueryValue) -> Value {
        match value {
            QueryValue::I64(value) => json!(value),
            QueryValue::U64(value) => json!(value),
            QueryValue::Str(value) => json!(value),
        }
    }

    fn value_tag(value: &QueryValue) -> &'static str {
        match value {
            QueryValue::I64(_) => "I64",
            QueryValue::U64(_) => "U64",
            QueryValue::Str(_) => "Str",
        }
    }

    fn bound_json(bound: &Bound<QueryValue>) -> Value {
        match bound {
            Bound::Included(value) => {
                json!({ "bound": "Included", "value": value_json(value) })
            }
            Bound::Excluded(value) => {
                json!({ "bound": "Excluded", "value": value_json(value) })
            }
            Bound::Unbounded => json!({ "bound": "Unbounded" }),
        }
    }

    fn typed_tag<'a>(prefix: &'a str, values: impl IntoIterator<Item = &'a QueryValue>) -> String {
        let suffix = values.into_iter().next().map_or("Str", value_tag);
        format!("{prefix}{suffix}")
    }

    fn fixture_json(query: &Query, occur: Option<Occur>) -> Value {
        fixture_json_for_schema(DEFAULT_SCHEMA, query, occur)
    }

    fn fixture_json_for_schema(
        schema: SchemaDescriptor,
        query: &Query,
        occur: Option<Occur>,
    ) -> Value {
        enum JsonTask {
            Visit(QueryNodeId, Option<Occur>),
            BuildBoolean(QueryNodeId),
            BuildBoost(f32),
        }

        let mut pending = Vec::new();
        let mut values = Vec::new();
        assert!(
            pending
                .try_reserve_exact(query.node_count().saturating_mul(2))
                .is_ok()
        );
        assert!(values.try_reserve_exact(query.node_count()).is_ok());
        pending.push(JsonTask::Visit(query.root_id(), occur));
        while let Some(task) = pending.pop() {
            let JsonTask::Visit(node_id, occur) = task else {
                let JsonTask::BuildBoolean(node_id) = task else {
                    let JsonTask::BuildBoost(factor) = task else {
                        return Value::Null;
                    };
                    let Some(child) = values.pop() else {
                        return Value::Null;
                    };
                    values.push(json!({ "type": "Boost", "factor": factor, "query": child }));
                    continue;
                };
                let QueryNode::Boolean { clauses, operator } = query.node(node_id) else {
                    return Value::Null;
                };
                let mut children = Vec::new();
                assert!(children.try_reserve_exact(clauses.len()).is_ok());
                for clause in clauses.iter().rev() {
                    let Some(child) = values.pop() else {
                        return Value::Null;
                    };
                    children.push(json!({
                        "occur": match clause.occur {
                            Occur::Must => "Must",
                            Occur::Should => "Should",
                            Occur::MustNot => "MustNot",
                        },
                        "query": child,
                    }));
                }
                children.reverse();
                let mut value = json!({ "type": "Boolean", "children": children });
                if let Some(operator) = operator {
                    value["operator"] = json!(match operator {
                        BooleanOperator::And => "AND",
                        BooleanOperator::Or => "OR",
                    });
                }
                values.push(value);
                continue;
            };
            let value = match query.node(node_id) {
                QueryNode::Empty => json!({ "type": "Empty" }),
                QueryNode::AllocationFailure { requested } => {
                    json!({ "type": "AllocationFailure", "requested": requested })
                }
                QueryNode::All => json!({ "type": "All" }),
                QueryNode::Term { fields, text } => {
                    let fields = fields
                        .iter()
                        .map(|field| {
                            json!({
                                "name": field_name(schema, field.field_id),
                                "boost": field.boost,
                            })
                        })
                        .collect::<Vec<_>>();
                    let mut value = json!({ "type": "Term", "text": text, "fields": fields });
                    if occur == Some(Occur::MustNot) {
                        value["score"] = json!(0.0);
                    }
                    value
                }
                QueryNode::Phrase {
                    fields,
                    terms,
                    slop,
                    prefix,
                } => {
                    let fields = fields
                        .iter()
                        .map(|field| {
                            json!({
                                "name": field_name(schema, field.field_id),
                                "boost": field.boost,
                            })
                        })
                        .collect::<Vec<_>>();
                    let terms = terms
                        .iter()
                        .map(|term| term.text.as_str())
                        .collect::<Vec<_>>();
                    let mut value = json!({
                        "type": if *prefix { "PhrasePrefix" } else { "Phrase" },
                        "terms": terms,
                        "slop": slop,
                        "fields": fields,
                    });
                    if occur == Some(Occur::MustNot) {
                        value["score"] = json!(0.0);
                    }
                    value
                }
                QueryNode::Boolean { clauses, .. } => {
                    pending.push(JsonTask::BuildBoolean(node_id));
                    pending.extend(
                        clauses
                            .iter()
                            .rev()
                            .map(|clause| JsonTask::Visit(clause.query, Some(clause.occur))),
                    );
                    continue;
                }
                QueryNode::Range {
                    field_id,
                    lower,
                    upper,
                } => {
                    let values = [lower, upper].into_iter().filter_map(|bound| match bound {
                        Bound::Included(value) | Bound::Excluded(value) => Some(value),
                        Bound::Unbounded => None,
                    });
                    let mut value = json!({
                        "type": typed_tag("Range", values),
                        "field": field_name(schema, *field_id),
                        "lower": bound_json(lower),
                        "upper": bound_json(upper),
                    });
                    if schema == CASS_SEMANTIC_SCHEMA {
                        value["matched_score"] = json!(1.0);
                    }
                    value
                }
                QueryNode::Set { field_id, values } => json!({
                    "type": typed_tag("Set", values),
                    "field": field_name(schema, *field_id),
                    "values": values.iter().map(value_json).collect::<Vec<_>>(),
                }),
                QueryNode::Glob { field_ids, pattern } => json!({
                    "type": "Glob",
                    "pattern": pattern,
                    "fields": field_ids
                        .iter()
                        .map(|field_id| field_name(schema, *field_id))
                        .collect::<Vec<_>>(),
                }),
                QueryNode::Boost {
                    query: child,
                    factor,
                } => {
                    pending.push(JsonTask::BuildBoost(*factor));
                    pending.push(JsonTask::Visit(*child, occur));
                    continue;
                }
            };
            values.push(value);
        }
        values.pop().unwrap_or(Value::Null)
    }

    #[test]
    fn escape_unknown_field_colons_keeps_identifiers_and_urls_literal() {
        for (query, expected) in [
            ("HashMap::new", r"HashMap\:\:new"),
            ("std::io::Result", r"std\:\:io\:\:Result"),
            ("https://sqlite.org", r"https\://sqlite.org"),
            ("TODO: flaky", r"TODO\: flaky"),
            ("lang:rust", r"lang\:rust"),
            ("猫:rust", r"猫\:rust"),
            // A real field keeps its prefix, also after a group or negation.
            ("title:rust", "title:rust"),
            (r#"title:'not "secret"'"#, r#"title:'not "secret"'"#),
            ("(title:rust) -content:beta", "(title:rust) -content:beta"),
            (
                r#"title : "internal secret""#,
                r#"title : "internal secret""#,
            ),
            (
                "-title \t: \"internal secret\"",
                "-title \t: \"internal secret\"",
            ),
            ("needle title\u{2003}:rust", "needle title\u{2003}:rust"),
            ("unknown title :rust", "unknown title :rust"),
            ("unknown :rust", r"unknown \:rust"),
            // `title::x` is not a field prefix; a quoted phrase is literal.
            ("title::x", r"title\:\:x"),
            ("\"std::io\" error", "\"std::io\" error"),
            // An escape the caller already wrote is kept, so it is idempotent.
            (r"a\:b", r"a\:b"),
            ("plain words", "plain words"),
        ] {
            let escaped = escape_unknown_field_colons(query, crate::DEFAULT_SCHEMA);
            assert_eq!(escaped, expected, "{query}");
            if query == expected {
                let Cow::Borrowed(value) = &escaped else {
                    panic!("unchanged query must keep its original borrow: {query}");
                };
                assert_eq!(value.len(), query.len());
                assert!(std::ptr::eq(value.as_ptr(), query.as_ptr()), "{query}");
            } else {
                assert!(matches!(&escaped, Cow::Owned(_)), "{query}");
            }
            let repeated = escape_unknown_field_colons(&escaped, crate::DEFAULT_SCHEMA);
            assert_eq!(repeated, expected, "{query} twice");
            assert!(
                matches!(repeated, Cow::Borrowed(value)
                if value.len() == escaped.len() && std::ptr::eq(value.as_ptr(), escaped.as_ptr())),
                "{query} twice must preserve the adapted borrow"
            );
        }
        // Field names come from the schema at hand.
        assert_eq!(
            escape_unknown_field_colons("agent:claude HashMap::new", crate::CASS_SEMANTIC_SCHEMA),
            r"agent:claude HashMap\:\:new"
        );
        assert_eq!(
            escape_unknown_field_colons("agent:claude", crate::DEFAULT_SCHEMA),
            r"agent\:claude"
        );
        // The parser drops the raw identifier and keeps the escaped one.
        let parser = DefaultQueryParser::new(crate::DEFAULT_SCHEMA).expect("parser");
        assert!(parser.parse_lenient("HashMap::new").query.is_empty());
        let escaped = escape_unknown_field_colons("HashMap::new", crate::DEFAULT_SCHEMA);
        assert!(!parser.parse_lenient(&escaped).query.is_empty());
    }

    #[test]
    fn escape_unknown_field_colons_respects_quoted_and_escaped_operands() {
        for (query, expected) in [
            ("my-title:rust", r"my-title\:rust"),
            ("foo+title:rust", r"foo+title\:rust"),
            (r"prefix\ title:rust", r"prefix\ title\:rust"),
            (r"first \xtitle:rust", r"first \xtitle\:rust"),
            (r"prefix\(title:rust", r"prefix\(title\:rust"),
            (r"猫\ title:rust", r"猫\ title\:rust"),
            (
                r#"'inch" measurement' OR https://sqlite.org"#,
                r#"'inch" measurement' OR https\://sqlite.org"#,
            ),
            (
                r#"title:'inch" measurement' OR https://sqlite.org"#,
                r#"title:'inch" measurement' OR https\://sqlite.org"#,
            ),
            (r"'std::io' error", r"'std::io' error"),
            (
                r#"'it\'s "quoted:still"' a:b"#,
                r#"'it\'s "quoted:still"' a\:b"#,
            ),
            (r"'unterminated:literal", r"'unterminated:literal"),
            (r#""alpha\\" a:b"#, r#""alpha\\" a\:b"#),
            (r#""alpha\\\" inner:a" b:c"#, r#""alpha\\\" inner:a" b\:c"#),
            (
                r#"inch" OR https://sqlite.org"#,
                r#"inch" OR https\://sqlite.org"#,
            ),
            (
                "can't OR https://sqlite.org",
                r"can't OR https\://sqlite.org",
            ),
            (
                r#"title:bare" OR https://sqlite.org"#,
                r#"title:bare" OR https\://sqlite.org"#,
            ),
            ("title:content:rust", r"title:content\:rust"),
            ("<kind:value", r"<kind\:value"),
            (
                r#"id:(< "literal) OR https://sqlite.org"#,
                r#"id:(< "literal) OR https\://sqlite.org"#,
            ),
            (
                r#"id:(>= x:"literal) OR https://sqlite.org"#,
                r#"id:(>= x:"literal) OR https\://sqlite.org"#,
            ),
            (
                r#"id:['a " b' TO b] OR https://sqlite.org"#,
                r#"id:['a " b' TO b] OR https\://sqlite.org"#,
            ),
            (
                r#"id:IN ['a " b'] OR https://sqlite.org"#,
                r#"id:IN ['a " b'] OR https\://sqlite.org"#,
            ),
            (
                r#"id:{'a ] " b' TO z} OR https://sqlite.org"#,
                r#"id:{'a ] " b' TO z} OR https\://sqlite.org"#,
            ),
            (
                r#"id:['a " b' TO b]title:rust"#,
                r#"id:['a " b' TO b]title:rust"#,
            ),
            (
                r#"id:< "literal OR https://sqlite.org"#,
                r#"id:< "literal OR https\://sqlite.org"#,
            ),
            (
                r#"id:<"literal OR https://sqlite.org"#,
                r#"id:<"literal OR https\://sqlite.org"#,
            ),
            (
                "id:>= https://sqlite.org OR other",
                "id:>= https://sqlite.org OR other",
            ),
        ] {
            let escaped = escape_unknown_field_colons(query, crate::DEFAULT_SCHEMA);
            assert_eq!(escaped, expected, "{query}");
            assert_eq!(
                escape_unknown_field_colons(&escaped, crate::DEFAULT_SCHEMA),
                expected,
                "{query} twice",
            );
        }
    }

    #[test]
    fn default_parser_matches_pinned_tantivy_fixture_trees() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/quill_language_contract.json"
        ))
        .expect("language fixture parses");
        let cases = fixture["parse_tree_cases"]
            .as_array()
            .expect("parse tree case array");
        let expected = cases
            .iter()
            .filter(|case| case["parser"] == "default_lenient")
            .count();
        let mut executed = 0;
        for case in cases {
            if case["parser"] != "default_lenient" {
                continue;
            }
            let id = case["id"].as_str().expect("fixture id");
            let input = case["input"].as_str().expect("fixture input");
            let parsed = parser().parse(input);
            assert_eq!(
                fixture_json(&parsed.query, None),
                case["expected_ast"],
                "fixture {id}"
            );
            if let Some(expected) = case.get("expected_diagnostic").and_then(Value::as_str) {
                assert!(
                    parsed
                        .diagnostics
                        .iter()
                        .any(|diagnostic| diagnostic.message.contains(expected)),
                    "fixture {id} expected diagnostic {expected:?}, got {:?}",
                    parsed.diagnostics
                );
            } else {
                assert!(
                    parsed.diagnostics.is_empty(),
                    "fixture {id} unexpectedly diagnosed {:?}",
                    parsed.diagnostics
                );
            }
            executed += 1;
        }
        assert_eq!(executed, expected, "every pinned default parser case ran");
    }

    fn cass_parser() -> CassQueryParser {
        CassQueryParser::new(CASS_SEMANTIC_SCHEMA).expect("CASS schema supports its parser")
    }

    #[test]
    fn cass_unicode_normalization_bounds_are_inclusive_and_fail_closed() {
        let parser = cass_parser();
        let filters = CassQueryFilters::default();
        let at_ascii_limit = "A".repeat(256);
        let at_token_limit = format!("{}é", "A".repeat(254));
        let at_cyrillic_limit = "Я".repeat(128);
        let at_expanding_case_limit = "İ".repeat(128);
        let at_fragment_limit = "a\u{301}".repeat(CASS_MAX_QUERY_FRAGMENTS);
        for raw in [
            &at_ascii_limit,
            &at_token_limit,
            &at_cyrillic_limit,
            &at_expanding_case_limit,
            &at_fragment_limit,
        ] {
            let parsed = parser.parse(raw, &filters);
            assert!(!parsed.query.is_empty(), "boundary input must be admitted");
            assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        }
        let oversized_ascii = "A".repeat(257);
        let oversized_cyrillic = "Я".repeat(129);
        let oversized = format!("{}ébackup", "A".repeat(257));
        let trailing = format!("backupé{}", "A".repeat(257));
        let expanded = "a\u{301}".repeat(CASS_MAX_QUERY_FRAGMENTS + 1);
        let phrase_expanded = format!("\"{}\"", "éa ".repeat(CASS_MAX_QUERY_FRAGMENTS + 1));
        for raw in [
            &oversized_ascii,
            &oversized_cyrillic,
            &oversized,
            &trailing,
            &expanded,
            &phrase_expanded,
        ] {
            for expression in [
                raw.clone(),
                format!("NOT {raw}"),
                format!("backup OR {raw}"),
            ] {
                let parsed = parser.parse(&expression, &filters);
                assert!(parsed.query.is_empty(), "refuse {expression:?}");
                assert!(!parsed.diagnostics.is_empty(), "refusal must be explained");
            }
        }
        // The dev-only observation must execute the identical public boundary,
        // including a Unicode character outside the admitted prefix.
        let raw = format!("backup{}é", " ".repeat(MAX_QUERY_LENGTH));
        let parsed = parser.parse(&raw, &filters);
        let observed = parser
            .parse_observed(&raw, &filters)
            .expect("bounded witness");
        assert_eq!(observed.parsed, parsed);
        assert!(parsed.query.is_empty());
        assert!(parsed.was_truncated);

        for word in ["backup", "kérlek"] {
            let nested = |depth| format!("{}{word}{}", "(".repeat(depth), ")".repeat(depth));
            let boundary = parser.parse(&nested(CASS_MAX_QUERY_GROUP_DEPTH), &filters);
            assert!(
                !boundary.query.is_empty(),
                "depth boundary must be admitted"
            );
            let excessive = nested(CASS_MAX_QUERY_GROUP_DEPTH + 1);
            for raw in [
                excessive.clone(),
                format!("backup OR {excessive}"),
                format!("NOT {excessive}"),
            ] {
                let parsed = parser.parse(&raw, &filters);
                assert!(parsed.query.is_empty(), "refuse excessive group depth");
                assert!(
                    parsed
                        .diagnostics
                        .iter()
                        .any(|d| d.kind == QueryDiagnosticKind::DepthLimit)
                );
                assert_eq!(
                    parser
                        .parse_observed(&raw, &filters)
                        .expect("bounded witness")
                        .parsed,
                    parsed
                );
            }
        }
    }

    #[test]
    fn cass_unicode_fragments_follow_index_word_runs_and_case_mapping() {
        for (raw, expected) in [
            ("KÉRLEK", vec!["kérlek"]),
            ("İSTANBUL", vec!["i\u{307}stanbul"]),
            ("STRAẞE", vec!["straße"]),
            ("\u{212A}ey", vec!["key"]),
            ("éß", vec!["éß"]),
            ("ПРИВЕТ", vec!["привет"]),
            ("ΟΣ", vec!["ος"]),
        ] {
            let fragments = cass_analyzed_fragments(raw).expect("short token");
            assert_eq!(fragments.terms, expected, "{raw:?}");
        }
        assert_eq!(
            cass_analyzed_fragments("ASCII").expect("ASCII").terms,
            ["ascii"]
        );
        assert_eq!(
            cass_analyzed_fragments("kérlek搜索").expect("CJK").terms,
            ["kérlek", "搜索"]
        );
        let separated = cass_analyzed_fragments("東é京").expect("separate CJK runs");
        assert_eq!(separated.terms, ["東", "é", "京"]);
        assert_eq!(separated.positions, [0, 1, 2]);
        let prefix = cass_analyzed_fragments("café").expect("short");
        assert!(prefix.ends_with_token, "café* retains the complete word");
    }

    #[test]
    fn cass_recovered_words_keep_analyzer_positions_before_sanitizing() {
        let parser = cass_parser();
        let filters = CassQueryFilters::default();
        for (raw, expected, expected_prefix) in [
            ("kérlek", vec!["kérlek"], true),
            ("KÉRLEK", vec!["kérlek"], true),
            ("СЕРВ*", vec!["серв"], true),
            ("ke\u{301}rlek", vec!["ke", "rlek"], true),
            ("\"ke\u{301}rlek\"", vec!["ke", "rlek"], false),
        ] {
            let parsed = parser.parse(raw, &filters);
            assert!(parsed.diagnostics.is_empty(), "{raw:?}");
            let QueryNode::Phrase {
                fields,
                terms,
                slop,
                prefix,
            } = parsed.query.root()
            else {
                panic!("{raw:?} must preserve fragment adjacency");
            };
            assert_eq!(
                fields,
                &[
                    QueryField::new(parser.fields.title, 1.0),
                    QueryField::new(parser.fields.content, 1.0),
                ]
            );
            assert_eq!(
                terms
                    .iter()
                    .map(|term| term.text.as_str())
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(
                terms.iter().map(|term| term.position).collect::<Vec<_>>(),
                (0..u32::try_from(expected.len()).expect("few terms")).collect::<Vec<_>>()
            );
            assert_eq!(*slop, 0);
            assert_eq!(*prefix, expected_prefix);
        }
        assert_eq!(
            cass_operand_parts("kérlek--mentést,café ke\u{301}rlek"),
            ["kérlek", "mentést", "café", "ke\u{301}rlek"]
        );
    }

    #[test]
    fn cass_unicode_words_support_globs_without_retokenizing_case_expansions() {
        let parser = cass_parser();
        let filters = CassQueryFilters::default();
        for (raw, expected) in [
            ("*ПРИВЕТ*", "*привет*"),
            ("*СЕРВЕР", "*сервер"),
            ("СЕР*ВЕР", "сер*вер"),
            ("*kérlek*", "*kérlek*"),
            ("ké*rlek", "ké*rlek"),
            ("*İSTANBUL", "*i\u{307}stanbul"),
        ] {
            let parsed = parser.parse(raw, &filters);
            assert!(
                parsed.diagnostics.is_empty(),
                "{raw:?}: {:?}",
                parsed.diagnostics
            );
            let QueryNode::Glob { pattern, .. } = parsed.query.root() else {
                panic!("{raw:?} must preserve a single Unicode dictionary pattern");
            };
            assert_eq!(pattern, expected);
        }
        for (raw, expected) in [
            ("\"ПРИВЕТ\"", "привет"),
            ("\"İSTANBUL\"", "i\u{307}stanbul"),
            ("\"ΟΣ\"", "ος"),
        ] {
            let parsed = parser.parse(raw, &filters);
            assert!(parsed.diagnostics.is_empty(), "{raw:?}");
            let QueryNode::Term { text, .. } = parsed.query.root() else {
                panic!("{raw:?} must remain one indexed term");
            };
            assert_eq!(text, expected);
        }
    }

    #[test]
    fn cass_unsearchable_operands_refuse_the_complete_boolean_expression() {
        let parser = cass_parser();
        let filters = CassQueryFilters::default();
        for operand in [
            "🚀",
            "...",
            "*",
            "***",
            "\"\"",
            "\" \"",
            "\"***\"",
            "\"backup 🚀\"",
            "*ke\u{301}rlek*",
            "*ér🙂lek",
            "ké*東京rlek",
            "\"ké*rlek\"",
            "()",
            "( )",
            "(\u{2003})",
            "(AND OR NOT)",
            "(( ))",
            "(NOT ())",
            "((AND) OR)",
        ] {
            for raw in [
                operand.to_owned(),
                format!("NOT {operand}"),
                format!("NOT NOT {operand}"),
                format!("backup OR {operand}"),
                format!("backup {operand}"),
                format!("backup AND {operand}"),
                format!("backup AND NOT {operand}"),
                format!("NOT (backup AND {operand})"),
            ] {
                let parsed = parser.parse(&raw, &filters);
                assert!(
                    parsed.query.is_empty(),
                    "{raw:?} must refuse the entire query"
                );
                assert!(
                    parsed.diagnostics.iter().any(|diagnostic| {
                        diagnostic.kind == QueryDiagnosticKind::DroppedFragment
                    }),
                    "{raw:?} must explain its refusal"
                );
            }
        }
        for raw in [
            "AND",
            "OR",
            "NOT",
            "-",
            "()",
            "NOT ()",
            "backup AND (",
            "backup OR (NOT",
            "NOT (backup AND ((",
            "backup ((OR",
        ] {
            let parsed = parser.parse(raw, &filters);
            assert!(parsed.query.is_empty(), "{raw:?} is not a browse request");
            assert!(!parsed.diagnostics.is_empty(), "{raw:?}");
        }
        for raw in ["", " \t\u{2003}"] {
            assert!(matches!(
                parser.parse(raw, &filters).query.root(),
                QueryNode::All
            ));
        }
    }

    #[test]
    fn cass_parser_observation_uses_the_real_lexer_and_admitted_prefix() {
        let parser = cass_parser();
        let raw = "c++ \"exact phrase\" OR -deprecated";
        let filters = CassQueryFilters::default();
        let observed = parser
            .parse_observed(raw, &filters)
            .expect("bounded observation");

        assert_eq!(observed.parsed, parser.parse(raw, &filters));
        assert_eq!(observed.admitted_query, raw);
        assert_eq!(
            observed.sanitized_query,
            "c   \"exact phrase\" OR -deprecated"
        );
        assert_eq!(
            observed.tokens,
            vec![
                CassQueryToken::Term {
                    text: "c++".to_owned(),
                    byte_offset: 0,
                },
                CassQueryToken::Phrase {
                    text: "exact phrase".to_owned(),
                    byte_offset: 4,
                },
                CassQueryToken::Or { byte_offset: 19 },
                CassQueryToken::Not { byte_offset: 22 },
                CassQueryToken::Term {
                    text: "deprecated".to_owned(),
                    byte_offset: 23,
                },
            ]
        );

        let mut oversized = "auth".to_owned();
        oversized.push_str(&" ".repeat(MAX_QUERY_LENGTH - oversized.chars().count()));
        oversized.push_str("private-tail");
        let truncated = parser
            .parse_observed(&oversized, &filters)
            .expect("bounded truncated observation");
        assert!(truncated.parsed.was_truncated);
        assert_eq!(truncated.admitted_query.chars().count(), MAX_QUERY_LENGTH);
        assert!(!truncated.sanitized_query.contains("private-tail"));
        assert!(truncated.tokens.iter().all(|token| {
            !matches!(
                token,
                CassQueryToken::Term { text, .. } if text.contains("private-tail")
            )
        }));
    }

    #[test]
    fn cass_parser_observation_uses_utf8_byte_offsets_within_the_admitted_prefix() {
        let parser = cass_parser();
        let filters = CassQueryFilters::default();
        let raw = "搜索 \"éclair\" OR 尾巴";
        let observed = parser
            .parse_observed(raw, &filters)
            .expect("multibyte observation is bounded");

        assert_eq!(observed.admitted_query, raw);
        assert_eq!(
            observed.tokens,
            vec![
                CassQueryToken::Term {
                    text: "搜索".to_owned(),
                    byte_offset: 0,
                },
                CassQueryToken::Phrase {
                    text: "éclair".to_owned(),
                    byte_offset: "搜索 ".len(),
                },
                CassQueryToken::Or {
                    byte_offset: "搜索 \"éclair\" ".len(),
                },
                CassQueryToken::Term {
                    text: "尾巴".to_owned(),
                    byte_offset: "搜索 \"éclair\" OR ".len(),
                },
            ]
        );
        assert!(observed.tokens.iter().all(|token| {
            let offset = match token {
                CassQueryToken::Term { byte_offset, .. }
                | CassQueryToken::Phrase { byte_offset, .. }
                | CassQueryToken::And { byte_offset }
                | CassQueryToken::Or { byte_offset }
                | CassQueryToken::Not { byte_offset }
                | CassQueryToken::LParen { byte_offset }
                | CassQueryToken::RParen { byte_offset } => *byte_offset,
            };
            offset < observed.admitted_query.len()
                && observed.admitted_query.is_char_boundary(offset)
        }));
    }

    #[test]
    fn cass_parser_observation_rejects_hostile_bounds_before_witness_allocation() {
        let parser = cass_parser();
        let oversized_raw = "x".repeat(MAX_CASS_OBSERVATION_RAW_QUERY_BYTES + 1);
        assert_eq!(
            parser.parse_observed(&oversized_raw, &CassQueryFilters::default()),
            Err(CassQueryObservationError::BoundExceeded {
                field: "raw_query_bytes",
                actual: MAX_CASS_OBSERVATION_RAW_QUERY_BYTES + 1,
                limit: MAX_CASS_OBSERVATION_RAW_QUERY_BYTES,
            })
        );

        let oversized_filter = "x".repeat(MAX_CASS_OBSERVATION_FILTER_VALUE_BYTES + 1);
        let filters = CassQueryFilters {
            agents: vec![oversized_filter],
            ..CassQueryFilters::default()
        };
        assert_eq!(
            parser.parse_observed("bounded", &filters),
            Err(CassQueryObservationError::BoundExceeded {
                field: "filter_value_bytes",
                actual: MAX_CASS_OBSERVATION_FILTER_VALUE_BYTES + 1,
                limit: MAX_CASS_OBSERVATION_FILTER_VALUE_BYTES,
            })
        );

        let aggregate_filters = CassQueryFilters {
            agents: vec![
                "x".repeat(MAX_CASS_OBSERVATION_FILTER_VALUE_BYTES);
                MAX_CASS_OBSERVATION_FILTER_BYTES / MAX_CASS_OBSERVATION_FILTER_VALUE_BYTES
                    + 1
            ],
            ..CassQueryFilters::default()
        };
        assert!(matches!(
            parser.parse_observed("bounded", &aggregate_filters),
            Err(CassQueryObservationError::BoundExceeded {
                field: "aggregate_filter_bytes",
                ..
            })
        ));

        let filters = CassQueryFilters {
            agents: vec!["x".to_owned(); MAX_CASS_OBSERVATION_FILTER_VALUES + 1],
            ..CassQueryFilters::default()
        };
        assert_eq!(
            parser.parse_observed("bounded", &filters),
            Err(CassQueryObservationError::BoundExceeded {
                field: "filter_value_count",
                actual: MAX_CASS_OBSERVATION_FILTER_VALUES + 1,
                limit: MAX_CASS_OBSERVATION_FILTER_VALUES,
            })
        );
    }

    fn cass_filters_from_fixture(case: &Value) -> CassQueryFilters {
        let Some(filters) = case.get("filters") else {
            return CassQueryFilters::default();
        };
        let strings = |name: &str| {
            filters[name]
                .as_array()
                .map(|values| {
                    values
                        .iter()
                        .map(|value| value.as_str().expect("string filter").to_owned())
                        .collect()
                })
                .unwrap_or_default()
        };
        let source_filter = match filters["source_filter"].as_str() {
            Some("local") => CassSourceFilter::Local,
            Some("remote") => CassSourceFilter::Remote,
            Some("source_id") => CassSourceFilter::SourceId(
                filters["source_id"]
                    .as_str()
                    .expect("source_id filter value")
                    .to_owned(),
            ),
            Some(unexpected) => panic!("unexpected CASS source fixture {unexpected:?}"),
            None => CassSourceFilter::All,
        };
        CassQueryFilters {
            agents: strings("agents"),
            workspaces: strings("workspaces"),
            created_from: filters["created_from"].as_i64(),
            created_to: filters["created_to"].as_i64(),
            source_filter,
        }
    }

    fn cass_wildcard_fixture(input: &str) -> Value {
        let pattern = CassWildcardPattern::parse(input);
        let searchable = ["title", "content", "title_prefix", "content_prefix"];
        let regex_fields = ["content", "title"];
        match pattern {
            CassWildcardPattern::Exact(_) => json!({
                "type": "Glob",
                "pattern": input,
                "class": "Exact",
                "strategy": "TermQuery",
                "fields": searchable,
            }),
            CassWildcardPattern::Prefix(term) => json!({
                "type": "Glob",
                "pattern": input,
                "normalized_term": term,
                "class": "Prefix",
                "strategy": "BoundedPhrasePrefixQuery",
                "fields": ["title", "content"],
            }),
            CassWildcardPattern::Suffix(term) => json!({
                "type": "Glob",
                "pattern": input,
                "class": "Suffix",
                "strategy": "RegexQuery",
                "regex": CassWildcardPattern::Suffix(term).to_regex(),
                "fields": regex_fields,
            }),
            CassWildcardPattern::Substring(term) => json!({
                "type": "Glob",
                "pattern": input,
                "class": "Substring",
                "strategy": "RegexQuery",
                "regex": CassWildcardPattern::Substring(term).to_regex(),
                "fields": regex_fields,
            }),
            CassWildcardPattern::Complex(term) => json!({
                "type": "Glob",
                "pattern": input,
                "class": "Complex",
                "strategy": "RegexQuery",
                "regex": CassWildcardPattern::Complex(term).to_regex(),
                "fields": regex_fields,
                "question_mark_operator": false,
            }),
        }
    }

    #[test]
    fn cass_parser_matches_pinned_tantivy_fixture_trees() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/quill_language_contract.json"
        ))
        .expect("language fixture parses");
        let cases = fixture["parse_tree_cases"]
            .as_array()
            .expect("parse tree case array");
        let expected = cases.iter().filter(|case| case["parser"] == "cass").count();
        let mut executed = 0_usize;
        for case in cases {
            if case["parser"] != "cass" {
                continue;
            }
            let id = case["id"].as_str().expect("fixture id");
            let input = case["input"].as_str().expect("fixture input");
            let filters = cass_filters_from_fixture(case);
            let parsed = cass_parser().parse(input, &filters);
            let expected_ast =
                case["expected_ast"]["ref"].as_str().map_or_else(
                    || &case["expected_ast"],
                    |reference| {
                        &cases
                            .iter()
                            .find(|candidate| candidate["id"] == reference)
                            .unwrap_or_else(|| {
                                panic!("fixture {id} references missing {reference}")
                            })["expected_ast"]
                    },
                );
            if case["query_class"] == "glob" {
                assert_eq!(&cass_wildcard_fixture(input), expected_ast, "fixture {id}");
                match (CassWildcardPattern::parse(input), parsed.query.root()) {
                    (CassWildcardPattern::Exact(expected), QueryNode::Term { fields, text }) => {
                        assert_eq!(text, &expected, "native parser glob text for {id}");
                        assert_eq!(
                            fields,
                            &cass_parser().fields.searchable(),
                            "native parser glob fields for {id}"
                        );
                    }
                    (
                        CassWildcardPattern::Prefix(expected),
                        QueryNode::Phrase {
                            fields,
                            terms,
                            slop: 0,
                            prefix: true,
                        },
                    ) => {
                        assert_eq!(
                            terms,
                            &[PositionedTerm::new(0, expected)],
                            "native prefix for {id}"
                        );
                        assert_eq!(
                            fields,
                            &[
                                QueryField::new(cass_parser().fields.title, 1.0),
                                QueryField::new(cass_parser().fields.content, 1.0),
                            ],
                            "native complete prefix fields for {id}"
                        );
                    }
                    (
                        CassWildcardPattern::Suffix(_)
                        | CassWildcardPattern::Substring(_)
                        | CassWildcardPattern::Complex(_),
                        QueryNode::Glob { field_ids, pattern },
                    ) => {
                        assert_eq!(pattern, &input.to_lowercase(), "native glob for {id}");
                        assert_eq!(
                            field_ids,
                            &cass_parser().fields.regex_fields(),
                            "native parser regex fields for {id}"
                        );
                    }
                    (wildcard, query) => {
                        panic!("native parser glob mismatch for {id}: {wildcard:?} -> {query:?}")
                    }
                }
            } else {
                assert_eq!(
                    &fixture_json_for_schema(CASS_SEMANTIC_SCHEMA, &parsed.query, None),
                    expected_ast,
                    "fixture {id}"
                );
            }
            if let Some(expected_diagnostic) = case["expected_diagnostic"].as_str() {
                assert!(
                    parsed
                        .diagnostics
                        .iter()
                        .any(|diagnostic| diagnostic.message.contains(expected_diagnostic)),
                    "fixture {id} lacked diagnostic {expected_diagnostic:?}: {:?}",
                    parsed.diagnostics,
                );
            } else {
                assert!(
                    parsed.diagnostics.is_empty(),
                    "fixture {id} unexpectedly diagnosed {:?}",
                    parsed.diagnostics
                );
            }
            executed += 1;
        }
        assert_eq!(executed, expected, "every pinned CASS parser case ran");
        assert!(executed >= 39, "the full harvested CASS contract slice ran");
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn cass_helpers_match_the_shipping_adapter() {
        use frankensearch_lexical::{
            CassQueryToken as OracleToken, CassWildcardPattern as OracleWildcard,
            cass_parse_boolean_query as oracle_parse, cass_sanitize_query as oracle_sanitize,
        };

        for input in [
            "",
            "auth token",
            "auth AND token",
            "auth&&token OR cache",
            "NOT -deprecated",
            "\"exact phrase\"",
            "c++ hello_world bd-q3fy",
            "検索 abc搜索def",
            "auth\rOR\rcache",
            "NOT AND cache",
            "auth OR NOT AND deprecated",
            "(auth OR token) cache",
            "-(auth token)",
            "foo(bar) x)",
            "auth AND (token(cache) OR cache)",
            "auth AND NOT (token(cache) OR cache)",
            "(foo(bar(baz)) OR baz)",
            "((foo(bar)) OR baz)",
            "(foo(bar) OR baz",
            "((auth)",
            "(auth OR)",
            "auth ()",
        ] {
            assert_eq!(
                cass_sanitize_query(input),
                oracle_sanitize(input),
                "{input:?}"
            );
            let native = cass_lex(input, &mut Vec::new());
            let oracle = oracle_parse(input);
            let normalized_native = native
                .iter()
                .map(|token| match token {
                    CassLexToken::Term { text, .. } => ("term", text.as_str()),
                    CassLexToken::Phrase { text, .. } => ("phrase", text.as_str()),
                    CassLexToken::And { .. } => ("and", ""),
                    CassLexToken::Or { .. } => ("or", ""),
                    CassLexToken::Not { .. } => ("not", ""),
                    CassLexToken::LParen { .. } => ("(", ""),
                    CassLexToken::RParen { .. } => (")", ""),
                })
                .collect::<Vec<_>>();
            let normalized_oracle = oracle
                .iter()
                .map(|token| match token {
                    OracleToken::Term(text) => ("term", text.as_str()),
                    OracleToken::Phrase(text) => ("phrase", text.as_str()),
                    OracleToken::And => ("and", ""),
                    OracleToken::Or => ("or", ""),
                    OracleToken::Not => ("not", ""),
                    OracleToken::LParen => ("(", ""),
                    OracleToken::RParen => (")", ""),
                })
                .collect::<Vec<_>>();
            assert_eq!(normalized_native, normalized_oracle, "{input:?}");
        }

        for input in ["exact", "prefix*", "*suffix", "*middle*", "a*b*c", "f.o*"] {
            let native = CassWildcardPattern::parse(input);
            let oracle = OracleWildcard::parse(input);
            assert_eq!(format!("{native:?}"), format!("{oracle:?}"), "{input:?}");
            assert_eq!(native.to_regex(), oracle.to_regex(), "{input:?}");
        }
    }

    #[test]
    fn cass_parser_validates_configuration_and_recovers_hostile_input() {
        assert!(matches!(
            CassQueryParser::new(DEFAULT_SCHEMA),
            Err(CassQueryParserConfigError::MissingField { field: "agent", .. })
        ));

        let parser = cass_parser();
        let mut oversized = "auth".to_owned();
        oversized.push_str(&" ".repeat(MAX_QUERY_LENGTH - oversized.chars().count()));
        oversized.push_str("cache");
        let truncated = parser.parse(&oversized, &CassQueryFilters::default());
        assert!(truncated.was_truncated);
        assert!(truncated.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::Truncated
                && diagnostic.message.contains("10000 Unicode scalar values")
        }));
        assert!(matches!(
            truncated.query.root(),
            QueryNode::Term { text, .. } if text == "auth"
        ));

        for raw in [
            "AND auth",
            "auth OR",
            "NOT",
            "NOT NOT",
            "auth NOT",
            "* auth",
            "auth AND OR cache",
            "auth OR NOT AND deprecated",
            "\"***\" auth",
            "\0\0\0",
        ] {
            let parsed = parser.parse(raw, &CassQueryFilters::default());
            assert!(
                !parsed.diagnostics.is_empty(),
                "hostile input {raw:?} must explain its recovery"
            );
        }

        let recovered = parser.parse("NOT AND cache", &CassQueryFilters::default());
        assert!(matches!(
            recovered.query.root(),
            QueryNode::Term { text, .. } if text == "cache"
        ));
        // The operand-less NOT and the operand-less AND are both dropped with
        // a diagnostic, leaving `auth OR deprecated`.
        let recovered = parser.parse("auth OR NOT AND deprecated", &CassQueryFilters::default());
        assert!(matches!(
            recovered.query.root(),
            QueryNode::Boolean {
                operator: Some(BooleanOperator::Or),
                ..
            }
        ));
        assert_eq!(
            recovered.query,
            parser
                .parse("auth OR deprecated", &CassQueryFilters::default())
                .query
        );
    }

    /// The `msg_idx` result set of each `(query, filters)` case in the pinned
    /// Tantivy CASS builder, over an index of `docs`.
    #[cfg(feature = "tantivy-oracle")]
    fn cass_oracle_result_sets(
        docs: &[CassEvalDoc],
        cases: &[(&str, CassQueryFilters)],
    ) -> Vec<BTreeSet<u64>> {
        use frankensearch_lexical::tantivy_crate::collector::DocSetCollector;
        use frankensearch_lexical::{
            CassDocumentRef, CassQueryFilters as OracleFilters, CassSourceFilter as OracleSource,
            CassTantivyIndex, TantivyDocument, Value as TantivyValue, cass_build_tantivy_query,
        };

        let directory = tempfile::tempdir().expect("temporary CASS index directory");
        let mut index = CassTantivyIndex::open_or_create(directory.path()).expect("CASS index");
        let oracle_documents = docs
            .iter()
            .map(|doc| CassDocumentRef {
                agent: doc.agent,
                workspace: doc.workspace,
                workspace_original: doc.workspace,
                source_path: "/fixture/session.jsonl",
                msg_idx: doc.msg_idx,
                created_at: doc.created_at,
                title: Some(doc.title),
                content: doc.content,
                source_id: doc.source_id,
                origin_kind: doc.origin_kind,
                origin_host: None,
                conversation_id: None,
            })
            .collect::<Vec<_>>();
        index
            .add_cass_document_refs(&oracle_documents)
            .expect("index CASS oracle documents");
        index.commit().expect("commit CASS oracle documents");
        let reader = index.reader().expect("open CASS oracle reader");
        reader.reload().expect("reload committed CASS oracle");
        let searcher = reader.searcher();
        let fields = index.fields();
        cases
            .iter()
            .map(|(raw, filters)| {
                let oracle_filters = OracleFilters {
                    agents: filters.agents.clone(),
                    workspaces: filters.workspaces.clone(),
                    created_from: filters.created_from,
                    created_to: filters.created_to,
                    source_filter: match &filters.source_filter {
                        CassSourceFilter::All => OracleSource::All,
                        CassSourceFilter::Local => OracleSource::Local,
                        CassSourceFilter::Remote => OracleSource::Remote,
                        CassSourceFilter::SourceId(source_id) => {
                            OracleSource::SourceId(source_id.clone())
                        }
                    },
                };
                let oracle_query = cass_build_tantivy_query(raw, &oracle_filters, &fields);
                searcher
                    .search(&*oracle_query, &DocSetCollector)
                    .expect("search shipping CASS builder")
                    .into_iter()
                    .map(|address| {
                        let document: TantivyDocument =
                            searcher.doc(address).expect("load CASS oracle document");
                        document
                            .get_first(fields.msg_idx)
                            .and_then(|value| value.as_u64())
                            .expect("stored CASS msg_idx")
                    })
                    .collect()
            })
            .collect()
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn cass_unicode_normalization_result_sets_match_tantivy() {
        let rows = [
            ("Mentés", "Kérlek nézd ellenőrizd İstanbulban"),
            ("k", "rlek"),
            ("", "king rleking"),
            ("", "rlek k"),
            ("", "café Straße İstanbul déjà zażółć příliš"),
            ("", "cafeteria STRASSE istanbul"),
            ("", "backup k"),
            ("", "搜索测试"),
            ("", "ke\u{301}rlek"),
            ("", "k intervening rlek"),
            ("k", "rlektor 搜索"),
            ("", "kérlek 搜索"),
            ("", "cafeteria 搜索"),
            ("", "café 搜索"),
            ("k", "rlek 搜索"),
            ("", "rlek k 搜索"),
        ];
        let docs = rows
            .into_iter()
            .enumerate()
            .map(|(ordinal, (title, content))| CassEvalDoc {
                msg_idx: u64::try_from(ordinal).expect("fixture ordinal"),
                agent: if ordinal == 0 { "cláude" } else { "codex" },
                workspace: Some(if ordinal == 0 { "/café" } else { "/other" }),
                created_at: Some(i64::try_from(ordinal).expect("fixture timestamp")),
                title,
                content,
                source_id: if ordinal == 0 { "source-é" } else { "local" },
                origin_kind: if ordinal == 0 { "ssh" } else { "local" },
            })
            .collect::<Vec<_>>();
        let mut queries = [
            "kérlek",
            "KÉRLEK",
            "kér*",
            "kérl*",
            "\"kérlek\"",
            "\"kérlek nézd\"",
            "\"nézd kérlek\"",
            "\"kérlek kérlek\"",
            "\"ké*rlek\"",
            "\"ké*rlek nézd\"",
            "\"*kérlek*\"",
            "NOT \"kérlek nézd\"",
            "NOT \"kérlek kék\"",
            "backup NOT \"kérlek kék\"",
            "NOT (\"kérlek nézd\" OR \"nézd kérlek\")",
            "(kérlek OR backup) NOT mentés",
            "NOT NOT kérlek",
            "backup NOT kérlek",
            "café",
            "café*",
            "\"café\"",
            "Straße",
            "STRAẞE",
            "STRASSE",
            "İstanbul",
            "İstan*",
            "istanbul",
            "\u{212A}",
            "İ",
            "NOT \u{212A}",
            "DÉJÀ",
            "ZAŻÓŁĆ",
            "PŘÍLIŠ",
            "ke\u{301}rlek",
            "\"ke\u{301}rlek\"",
            "kérlek搜索",
            "\"kérlek搜索\"",
            "\"kérlek 搜索\"",
            "\"kérlek* 搜索\"",
            "\"café 搜索\"",
            "\"café* 搜索\"",
            "\"ké*rlek 搜索\"",
            "*érlek",
            "kér*lek",
            "*kérlek*",
            "привет",
            "éß",
            "🚀",
            "🚀*",
            "!***",
            "...",
            "\"🚀*\"",
            "\"*++*\"",
            "\"\"",
            "\" \u{2003}\"",
            "\"*** \u{2003}\"",
            "backup \u{2003}",
            "backup AND 🚀",
            "backup OR 🚀",
            "\"backup éß\"",
            "NOT \"backup éß\"",
            "",
            "\u{2003}",
            "*",
            "***",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
        for empty_operand in [
            "\"\"",
            "\" \u{2003}\"",
            "\"🚀\"",
            "()",
            "(NOT)",
            "(AND OR)",
            "(())",
            "(",
        ] {
            queries.extend([
                format!("backup AND {empty_operand}"),
                format!("kérlek AND {empty_operand}"),
                format!("backup {empty_operand}"),
                format!("{empty_operand} OR backup"),
                format!("backup OR {empty_operand}"),
                format!("NOT {empty_operand}"),
                format!("NOT NOT {empty_operand}"),
                format!("backup NOT {empty_operand}"),
                format!("NOT ({empty_operand} OR backup)"),
            ]);
        }
        for invalid in [
            format!("{}ébackup", "a".repeat(257)),
            format!("backupé{}", "a".repeat(257)),
            "aé".repeat(257),
            format!("backup{}é", " ".repeat(MAX_QUERY_LENGTH)),
        ] {
            queries.extend([
                invalid.clone(),
                format!("NOT {invalid}"),
                format!("backup OR {invalid}"),
                format!("NOT \"привет {invalid}\""),
            ]);
        }
        let at_limit = "aé".repeat(CASS_MAX_QUERY_FRAGMENTS);
        queries.push(format!("NOT \"привет {at_limit}\""));
        queries.push(format!("NOT \"{at_limit} café\""));
        queries.push("\u{2003}".repeat(MAX_QUERY_LENGTH + 1));
        for phrase in [
            format!("{} café", "a".repeat(257)),
            format!("café {}", "a".repeat(257)),
        ] {
            queries.extend([
                format!("\"{phrase}\""),
                format!("NOT \"{phrase}\""),
                format!("backup OR \"{phrase}\""),
            ]);
        }
        queries.push(format!("NOT \"café {}\"", "搜索".repeat(100)));
        for term in ["kérlek", "backup"] {
            for depth in [128, 129] {
                let nested = format!("{}{term}{}", "(".repeat(depth), ")".repeat(depth));
                queries.extend([
                    nested.clone(),
                    format!("NOT {nested}"),
                    format!("backup OR {nested}"),
                ]);
            }
        }
        queries.push(format!("\"kérlek {} nézd\"", "(".repeat(200)));
        queries.push(format!("kérlek{}", "(".repeat(200)));
        let mut cases = queries
            .iter()
            .map(|raw| (raw.as_str(), CassQueryFilters::default()))
            .collect::<Vec<_>>();
        for filters in [
            CassQueryFilters {
                agents: vec!["cláude".to_owned()],
                ..CassQueryFilters::default()
            },
            CassQueryFilters {
                workspaces: vec!["/café".to_owned()],
                ..CassQueryFilters::default()
            },
            CassQueryFilters {
                created_from: Some(0),
                created_to: Some(0),
                ..CassQueryFilters::default()
            },
            CassQueryFilters {
                source_filter: CassSourceFilter::SourceId("source-é".to_owned()),
                ..CassQueryFilters::default()
            },
        ] {
            cases.push(("kérlek", filters));
        }
        let oracle = cass_oracle_result_sets(&docs, &cases);
        let parser = cass_parser();
        for ((raw, filters), expected) in cases.iter().zip(oracle) {
            let query = parser.parse(raw, filters).query;
            let actual = docs
                .iter()
                .copied()
                .filter(|doc| cass_ast_matches(&query, *doc))
                .map(|doc| doc.msg_idx)
                .collect::<BTreeSet<_>>();
            assert_eq!(actual, expected, "CASS normalization parity for {raw:?}");
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn cass_parser_result_sets_match_the_shipping_tantivy_builder() {
        const DOCS: [CassEvalDoc; 8] = [
            CassEvalDoc {
                msg_idx: 0,
                agent: "claude",
                workspace: Some("/alpha"),
                created_at: Some(100),
                title: "Authentication Cache",
                content: "auth token cache active",
                source_id: "local-a",
                origin_kind: "local",
            },
            CassEvalDoc {
                msg_idx: 1,
                agent: "codex",
                workspace: Some("/alpha"),
                created_at: Some(200),
                title: "Legacy Authentication",
                content: "auth deprecated token",
                source_id: "remote-a",
                origin_kind: "ssh",
            },
            CassEvalDoc {
                msg_idx: 2,
                agent: "claude",
                workspace: Some("/beta"),
                created_at: Some(300),
                title: "Cache Search",
                content: "cache search engine",
                source_id: "archive-7",
                origin_kind: "local",
            },
            CassEvalDoc {
                msg_idx: 3,
                agent: "gemini",
                workspace: None,
                created_at: Some(400),
                title: "搜索引擎",
                content: "这是一个搜索引擎测试",
                source_id: "remote-b",
                origin_kind: "ssh",
            },
            CassEvalDoc {
                msg_idx: 4,
                agent: "codex",
                workspace: Some("/beta"),
                created_at: Some(500),
                title: "Error Handling",
                content: "error handling guide auth cache",
                source_id: "archive-7",
                origin_kind: "local",
            },
            CassEvalDoc {
                msg_idx: 5,
                agent: "claude",
                workspace: Some("/alpha"),
                created_at: Some(600),
                title: "Foobar Service",
                content: "foobarbaz middleware",
                source_id: "remote-c",
                origin_kind: "ssh",
            },
            CassEvalDoc {
                msg_idx: 6,
                agent: "codex",
                workspace: Some("/gamma"),
                created_at: None,
                title: "Unrelated",
                content: "nothing applicable",
                source_id: "local-b",
                origin_kind: "local",
            },
            CassEvalDoc {
                msg_idx: 7,
                agent: "claude",
                workspace: Some("/alpha"),
                created_at: Some(700),
                title: "Token Store",
                content: "token cache deprecated",
                source_id: "remote-d",
                origin_kind: "ssh",
            },
        ];

        let cases = vec![
            ("auth", CassQueryFilters::default()),
            ("auth token", CassQueryFilters::default()),
            ("auth OR token OR cache", CassQueryFilters::default()),
            // Both engines read the cass#52 grammar (GH #56); on this corpus
            // the legacy OR-binds-tighter reading differs from these.
            ("auth OR token AND cache", CassQueryFilters::default()),
            ("auth AND token OR cache", CassQueryFilters::default()),
            ("auth token OR search", CassQueryFilters::default()),
            (
                "(auth OR token) AND deprecated",
                CassQueryFilters::default(),
            ),
            (
                "auth AND (search OR deprecated)",
                CassQueryFilters::default(),
            ),
            ("NOT NOT deprecated", CassQueryFilters::default()),
            ("-(auth OR search)", CassQueryFilters::default()),
            ("cache -(token OR search)", CassQueryFilters::default()),
            (
                "deprecated OR -(auth OR cache)",
                CassQueryFilters::default(),
            ),
            ("((auth))", CassQueryFilters::default()),
            ("(auth OR cache", CassQueryFilters::default()),
            ("auth () OR search", CassQueryFilters::default()),
            ("auth && cache", CassQueryFilters::default()),
            ("auth || search", CassQueryFilters::default()),
            ("\"error handling\"", CassQueryFilters::default()),
            ("foo*", CassQueryFilters::default()),
            ("*bar", CassQueryFilters::default()),
            ("*baz", CassQueryFilters::default()),
            ("*bar*", CassQueryFilters::default()),
            ("f*bar", CassQueryFilters::default()),
            ("*foo*baz", CassQueryFilters::default()),
            ("*bar *baz", CassQueryFilters::default()),
            ("f*o", CassQueryFilters::default()),
            ("搜索", CassQueryFilters::default()),
            ("auth AND NOT deprecated", CassQueryFilters::default()),
            ("auth OR NOT deprecated", CassQueryFilters::default()),
            ("NOT deprecated", CassQueryFilters::default()),
            ("-deprecated", CassQueryFilters::default()),
            (
                "cache",
                CassQueryFilters {
                    agents: vec!["claude".to_owned(), "codex".to_owned()],
                    workspaces: vec!["/alpha".to_owned(), "/beta".to_owned()],
                    ..CassQueryFilters::default()
                },
            ),
            (
                "*cache",
                CassQueryFilters {
                    agents: vec!["claude".to_owned()],
                    workspaces: vec!["/alpha".to_owned()],
                    source_filter: CassSourceFilter::Remote,
                    ..CassQueryFilters::default()
                },
            ),
            (
                "",
                CassQueryFilters {
                    created_from: Some(200),
                    created_to: Some(500),
                    ..CassQueryFilters::default()
                },
            ),
            (
                "",
                CassQueryFilters {
                    source_filter: CassSourceFilter::Local,
                    ..CassQueryFilters::default()
                },
            ),
            (
                "",
                CassQueryFilters {
                    source_filter: CassSourceFilter::Remote,
                    ..CassQueryFilters::default()
                },
            ),
            (
                "",
                CassQueryFilters {
                    source_filter: CassSourceFilter::SourceId("archive-7".to_owned()),
                    ..CassQueryFilters::default()
                },
            ),
        ];

        let oracle_sets = cass_oracle_result_sets(&DOCS, &cases);
        for ((raw, filters), oracle) in cases.iter().zip(oracle_sets) {
            let parsed = cass_parser().parse(raw, filters);
            let native = DOCS
                .iter()
                .copied()
                .filter(|doc| cass_ast_matches(&parsed.query, *doc))
                .map(|doc| doc.msg_idx)
                .collect::<BTreeSet<_>>();
            assert_eq!(native, oracle, "result-set differential for {raw:?}");
        }
    }

    /// cass#52 grammar: result sets follow standard Boolean algebra (NOT >
    /// AND > OR, parentheses group, NOT NOT cancels) in Quill and in the
    /// pinned Tantivy oracle (GH #56). The corpus separates the standard
    /// reading from the legacy OR-binds-tighter one on every mixed case, so
    /// the legacy grammar fails each of them in either engine.
    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn cass_parser_precedence_matches_set_algebra_over_the_oracle() {
        let doc = |msg_idx: u64, content: &'static str| CassEvalDoc {
            msg_idx,
            agent: "claude",
            workspace: None,
            created_at: None,
            title: "",
            content,
            source_id: "local",
            origin_kind: "local",
        };
        let docs = [
            doc(0, "auth"),
            doc(1, "token cache"),
            doc(2, "token"),
            doc(3, "cache"),
            doc(4, "auth cache"),
        ];
        let cases: [(&str, Vec<u64>); 14] = [
            // auth ∪ (token ∩ cache); legacy: (auth ∪ token) ∩ cache = {1, 4}
            ("auth OR token AND cache", vec![0, 1, 4]),
            // (auth ∩ token) ∪ cache; legacy: auth ∩ (token ∪ cache) = {4}
            ("auth AND token OR cache", vec![1, 3, 4]),
            ("auth token OR cache", vec![1, 3, 4]),
            ("(auth OR token) AND cache", vec![1, 4]),
            ("auth AND (token OR cache)", vec![4]),
            // Literal call parentheses must not release OR from its group.
            ("auth AND (token(cache) OR cache)", vec![4]),
            ("auth AND NOT (token(cache) OR cache)", vec![0]),
            ("NOT (token(cache) OR auth)", vec![2, 3]),
            ("auth AND (token((cache)) OR cache)", vec![4]),
            ("auth AND (\"token(cache)\" OR cache)", vec![4]),
            ("NOT NOT auth", vec![0, 4]),
            ("-(token OR cache)", vec![0]),
            ("auth -(token OR cache)", vec![0]),
            ("((auth))", vec![0, 4]),
        ];
        let oracle_sets = cass_oracle_result_sets(
            &docs,
            &cases
                .iter()
                .map(|(raw, _)| (*raw, CassQueryFilters::default()))
                .collect::<Vec<_>>(),
        );
        for ((raw, expected), oracle) in cases.into_iter().zip(oracle_sets) {
            assert_eq!(
                oracle.into_iter().collect::<Vec<_>>(),
                expected,
                "oracle {raw:?}"
            );
            let parsed = cass_parser().parse(raw, &CassQueryFilters::default());
            let matched = docs
                .iter()
                .copied()
                .filter(|doc| cass_ast_matches(&parsed.query, *doc))
                .map(|doc| doc.msg_idx)
                .collect::<Vec<_>>();
            assert_eq!(matched, expected, "{raw:?} -> {:?}", parsed.query);
            assert!(
                parsed.diagnostics.is_empty(),
                "{raw:?}: {:?}",
                parsed.diagnostics
            );
        }
    }

    /// cass#52 grammar, feature-independent: equivalent spellings lower to
    /// the same tree, the two groupings of a mixed query differ, code
    /// parentheses stay inside terms, unclosed nonempty groups recover, and
    /// empty groups refuse the complete query.
    #[test]
    fn cass_parser_groups_with_parentheses_and_standard_precedence() {
        let parser = cass_parser();
        let filters = CassQueryFilters::default();
        let tree = |raw: &str| parser.parse(raw, &filters).query;

        assert_eq!(
            tree("auth OR token AND cache"),
            tree("auth OR (token AND cache)")
        );
        assert_ne!(
            tree("auth OR token AND cache"),
            tree("(auth OR token) AND cache"),
            "negative: the legacy grammar read the first as the second"
        );
        assert_eq!(
            tree("auth token OR cache"),
            tree("(auth AND token) OR cache")
        );
        assert_eq!(tree("NOT NOT auth"), tree("auth"));
        assert_eq!(tree("-(auth OR token)"), tree("NOT (auth OR token)"));
        assert_eq!(tree("((auth))"), tree("auth"));

        // `(` inside a word and `)` with no open group are term characters.
        let observed = parser
            .parse_observed("foo(bar) x)", &filters)
            .expect("bounded observation");
        assert_eq!(
            observed.tokens,
            vec![
                CassQueryToken::Term {
                    text: "foo(bar)".to_owned(),
                    byte_offset: 0,
                },
                CassQueryToken::Term {
                    text: "x)".to_owned(),
                    byte_offset: 9,
                },
            ]
        );
        let grouped = parser
            .parse_observed("-(a b)", &filters)
            .expect("bounded observation");
        assert_eq!(
            grouped.tokens,
            vec![
                CassQueryToken::Not { byte_offset: 0 },
                CassQueryToken::LParen { byte_offset: 1 },
                CassQueryToken::Term {
                    text: "a".to_owned(),
                    byte_offset: 2,
                },
                CassQueryToken::Term {
                    text: "b".to_owned(),
                    byte_offset: 4,
                },
                CassQueryToken::RParen { byte_offset: 5 },
            ]
        );

        let unclosed = parser.parse("(auth OR token", &filters);
        assert_eq!(unclosed.query, tree("auth OR token"));
        assert!(
            unclosed
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("unclosed '('")),
            "{:?}",
            unclosed.diagnostics
        );
        let empty = parser.parse("auth ()", &filters);
        assert!(empty.query.is_empty());
        assert!(
            empty.diagnostics.iter().any(|diagnostic| {
                diagnostic.kind == QueryDiagnosticKind::DroppedFragment
                    && diagnostic.message.contains("empty group")
                    && diagnostic.byte_offset == Some("auth ".len())
            }),
            "{:?}",
            empty.diagnostics
        );
    }

    #[test]
    fn cass_lexer_matches_literal_parentheses_before_boolean_group_closers() {
        use CassLexToken::{And, LParen, Not, Or, RParen, Term};

        let term = |text: &str, offset| Term {
            text: text.to_owned(),
            offset,
        };
        for (raw, expected) in [
            (
                "required AND (foo(bar) OR fallback)",
                vec![
                    term("required", 0),
                    And { offset: 9 },
                    LParen { offset: 13 },
                    term("foo(bar)", 14),
                    Or { offset: 23 },
                    term("fallback", 26),
                    RParen { offset: 34 },
                ],
            ),
            (
                "(foo(bar(baz)) OR baz)",
                vec![
                    LParen { offset: 0 },
                    term("foo(bar(baz))", 1),
                    Or { offset: 15 },
                    term("baz", 18),
                    RParen { offset: 21 },
                ],
            ),
            (
                "-(foo(bar) OR baz)",
                vec![
                    Not { offset: 0 },
                    LParen { offset: 1 },
                    term("foo(bar)", 2),
                    Or { offset: 11 },
                    term("baz", 14),
                    RParen { offset: 17 },
                ],
            ),
            (
                "((foo(bar)) OR baz)",
                vec![
                    LParen { offset: 0 },
                    LParen { offset: 1 },
                    term("foo(bar)", 2),
                    RParen { offset: 10 },
                    Or { offset: 12 },
                    term("baz", 15),
                    RParen { offset: 18 },
                ],
            ),
            (
                "(foo(bar) OR baz",
                vec![
                    LParen { offset: 0 },
                    term("foo(bar)", 1),
                    Or { offset: 10 },
                    term("baz", 13),
                ],
            ),
            ("foo(bar))", vec![term("foo(bar))", 0)]),
        ] {
            assert_eq!(cass_lex(raw, &mut Vec::new()), expected, "{raw:?}");
        }
    }

    #[test]
    fn cass_literal_calls_cannot_hide_excessive_boolean_group_depth() {
        let parser = cass_parser();
        let filters = CassQueryFilters::default();
        let nested = |depth| {
            format!(
                "{}leaf{}",
                "(foo(bar) AND ".repeat(depth),
                ")".repeat(depth)
            )
        };
        let boundary = parser.parse(&nested(CASS_MAX_QUERY_GROUP_DEPTH), &filters);
        assert!(!boundary.query.is_empty(), "the depth boundary stays valid");
        assert!(
            boundary.diagnostics.is_empty(),
            "{:?}",
            boundary.diagnostics
        );

        let excessive = nested(CASS_MAX_QUERY_GROUP_DEPTH + 1);
        for raw in [
            excessive.clone(),
            format!("backup OR {excessive}"),
            format!("NOT {excessive}"),
        ] {
            let parsed = parser.parse(&raw, &filters);
            assert!(parsed.query.is_empty(), "refuse excessive depth: {raw:?}");
            assert!(
                parsed
                    .diagnostics
                    .iter()
                    .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::DepthLimit)
            );
        }
    }

    #[test]
    fn harvested_query_corpus_never_fails_or_panics() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/queries.json"))
                .expect("query corpus parses");
        for row in fixture.as_array().expect("query rows") {
            let query = row["query"].as_str().expect("query string");
            let _ = parser().parse(query);
        }
    }

    #[cfg(feature = "tantivy-oracle")]
    #[test]
    fn parser_result_sets_match_the_pinned_tantivy_adapter() {
        const DOCS: [EvalDoc; 10] = [
            EvalDoc {
                id: "doc-a",
                content: "rust ownership error handling",
                title: "Rust",
            },
            EvalDoc {
                id: "doc-b",
                content: "rust deprecated",
                title: "Legacy Rust",
            },
            EvalDoc {
                id: "doc-c",
                content: "deprecated ownership",
                title: "Old",
            },
            EvalDoc {
                id: "doc-d",
                content: "and",
                title: "Conjunction",
            },
            EvalDoc {
                id: "doc-e",
                content: "or",
                title: "Disjunction",
            },
            EvalDoc {
                id: "doc-f",
                content: "transformers text embeddings",
                title: "Semantic Search",
            },
            EvalDoc {
                id: "doc-g",
                content: "search index new",
                title: "SearchIndex",
            },
            EvalDoc {
                id: "doc-z",
                content: "unrelated",
                title: "Nothing",
            },
            EvalDoc {
                id: "foo bar",
                content: "space sentinel",
                title: "Escaped",
            },
            EvalDoc {
                id: "foo:bar",
                content: "colon sentinel",
                title: "Escaped",
            },
        ];

        let fixture: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/queries.json"))
                .expect("query corpus parses");
        let mut queries = fixture
            .as_array()
            .expect("query rows")
            .iter()
            .map(|row| row["query"].as_str().expect("query string").to_owned())
            .collect::<Vec<_>>();
        queries.extend(
            [
                "rust OR -deprecated",
                "-rust OR deprecated",
                "-deprecated rust OR ownership",
                "rust -deprecated OR ownership",
                "rust OR -deprecated AND ownership",
                "rust OR (-deprecated)",
                "rust AND NOT deprecated",
                "rust AND -deprecated",
                "rust NOT deprecated",
                "rust NOT",
                "NOT\tdeprecated",
                "rust NOT\tdeprecated",
                "NOT NOT rust",
                "NOT NOT",
                "rust AND",
                "rust OR",
                "rust AND\townership",
                "rust\nAND ownership",
                "rust OR OR ownership",
                "rust AND AND ownership",
                "(OR rust)",
                "rust ) ownership",
                "(rust OR ownership)^2",
                "rust^2^3",
                "id:doc-a^2^3",
                "\"rust\"^2^3",
                "\"rust ownership\"~deprecated",
                "\"rust ownership\"~4294967296",
                "title:(rust OR \"error handling\")",
                "title : ownership",
                "title: ownership",
                "+title:Rust",
                "-title:Rust",
                "foo*:bar",
                r"id:foo\ bar",
                r"id:foo\:bar",
                r"id:foo\q",
                r"SearchIndex\:\:new",
                "/rust/",
                "rust OR /ownership/",
                "-/rust/ rust",
                "rust AND /ownership/ deprecated",
                "id:[doc-a TO doc-z}",
                "id:[doc-a doc-c]",
                "id:[doc-a TO",
                "id:[doc-a",
                "id: IN [doc-a doc-c]",
                "id:([doc-a TO doc-c} OR IN [doc-z])",
            ]
            .into_iter()
            .map(str::to_owned),
        );

        asupersync::test_utils::run_test_with_cx(move |cx| async move {
            let index = TantivyIndex::in_memory().expect("create Tantivy oracle");
            let documents = DOCS
                .iter()
                .map(|doc| {
                    IndexableDocument::new(doc.id, doc.content).with_title(doc.title.to_owned())
                })
                .collect::<Vec<_>>();
            index
                .index_documents(&cx, &documents)
                .await
                .expect("index oracle documents");
            index.commit(&cx).await.expect("commit oracle documents");

            let mut mismatches = Vec::new();
            for raw in queries {
                let mut oracle = index
                    .search_doc_ids(&cx, &raw, DOCS.len())
                    .expect("execute Tantivy oracle")
                    .into_iter()
                    .map(|hit| hit.doc_id.to_string())
                    .collect::<Vec<_>>();
                oracle.sort_unstable();
                let parsed = parser().parse(&raw);
                let mut quill = DOCS
                    .iter()
                    .copied()
                    .filter(|doc| ast_matches(&parsed.query, *doc))
                    .map(|doc| doc.id.to_owned())
                    .collect::<Vec<_>>();
                quill.sort_unstable();
                if quill != oracle {
                    mismatches.push(format!(
                        "{raw:?}: quill={quill:?}, oracle={oracle:?}, ast={:?}",
                        parsed.query
                    ));
                }
            }
            assert!(
                mismatches.is_empty(),
                "result-set differential mismatches:\n{}",
                mismatches.join("\n")
            );
        });
    }

    #[test]
    fn classification_preserves_incumbent_surface() {
        assert_eq!(classify_query(""), QueryExplanation::Empty);
        assert_eq!(classify_query("   "), QueryExplanation::Empty);
        assert_eq!(classify_query("rust"), QueryExplanation::Simple);
        assert_eq!(
            classify_query("  authentication  "),
            QueryExplanation::Simple
        );
        assert_eq!(
            classify_query("\"error handling\""),
            QueryExplanation::Phrase
        );
        assert_eq!(classify_query("'single quotes'"), QueryExplanation::Phrase);
        assert_eq!(classify_query("rust async"), QueryExplanation::Boolean);
        assert_eq!(QueryExplanation::Empty.to_string(), "empty");
        assert_eq!(QueryExplanation::Simple.to_string(), "simple");
        assert_eq!(QueryExplanation::Phrase.to_string(), "phrase");
        assert_eq!(QueryExplanation::Boolean.to_string(), "boolean");

        let json =
            serde_json::to_string(&QueryExplanation::Phrase).expect("query explanation serializes");
        let decoded: QueryExplanation =
            serde_json::from_str(&json).expect("query explanation deserializes");
        assert_eq!(decoded, QueryExplanation::Phrase);
    }

    #[test]
    fn empty_whitespace_and_lone_signs_lower_to_match_none() {
        for query in ["", "   ", "-", "+"] {
            assert!(
                parser().parse(query).query.is_empty(),
                "{query:?} must not become a match-all query"
            );
        }
    }

    #[test]
    fn truncation_is_character_counted_and_boundary_safe() {
        let short = "hello world";
        assert_eq!(truncate_query(short), short);

        let at_limit = "a".repeat(MAX_QUERY_LENGTH);
        assert_eq!(truncate_query(&at_limit), at_limit);

        let over = "a".repeat(MAX_QUERY_LENGTH + 3);
        assert_eq!(truncate_query(&over).len(), MAX_QUERY_LENGTH);

        let multibyte = "é".repeat(MAX_QUERY_LENGTH + 3);
        let truncated = truncate_query(&multibyte);
        assert!(truncated.is_char_boundary(truncated.len()));
        assert_eq!(truncated.chars().count(), MAX_QUERY_LENGTH);
        assert_eq!(truncated.len(), MAX_QUERY_LENGTH * 'é'.len_utf8());

        let byte_long_but_char_short = "é".repeat(MAX_QUERY_LENGTH / 2 + 1);
        assert_eq!(
            truncate_query(&byte_long_but_char_short),
            byte_long_but_char_short
        );
    }

    #[test]
    fn raw_explanations_classify_only_the_searchable_prefix() {
        let whitespace = " ".repeat(MAX_QUERY_LENGTH);
        let multibyte = "é".repeat(MAX_QUERY_LENGTH);
        for (query, expected) in [
            (format!("{whitespace}unsearchable"), QueryExplanation::Empty),
            (format!("{multibyte} extra"), QueryExplanation::Simple),
        ] {
            let parsed = parser().parse(&query);
            assert!(parsed.was_truncated);
            assert_eq!(classify_query(&query), expected);
            assert_eq!(parsed.explanation, expected);
        }
    }

    #[test]
    fn parse_reports_truncation_once_and_uses_the_prefix() {
        let query = format!("needle {}", "padding ".repeat(2_000));
        let parsed = parser().parse(&query);
        assert!(parsed.was_truncated);
        assert_eq!(
            parsed
                .diagnostics
                .iter()
                .filter(|diagnostic| diagnostic.kind == QueryDiagnosticKind::Truncated)
                .count(),
            1
        );
    }

    #[test]
    fn lenient_corners_drop_or_recover_without_error() {
        let cases = [
            "-", "+", "NOT", "AND", "OR", "rust AND", "OR rust", "@user", "#hashtag", "foo:bar",
            "a+b", "hello!", "((rust)", "rust ))",
        ];
        for case in cases {
            let _ = parser().parse(case);
        }
    }

    #[test]
    fn standalone_and_leading_operator_recovery_is_pinned() {
        for (raw, normalized) in [("AND", "and"), ("OR", "or"), ("NOT", "not")] {
            let query = parser().parse(raw).query;
            assert!(
                is_default_term(&query, normalized),
                "standalone {raw} must be retained as a literal"
            );
        }
        for raw in ["AND rust", "OR rust"] {
            let parsed = parser().parse(raw);
            assert!(is_default_term(&parsed.query, "rust"));
            assert!(
                parsed
                    .diagnostics
                    .iter()
                    .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery)
            );
        }
    }

    #[test]
    fn explicit_grouping_and_phrase_suffixes_are_retained() {
        let parsed = parser().parse("(rust OR ownership) AND \"error handling\"~2");
        assert!(matches!(
            parsed.query.root(),
            QueryNode::Boolean {
                operator: Some(BooleanOperator::And),
                ..
            }
        ));
        let QueryNode::Boolean {
            clauses,
            operator: Some(BooleanOperator::And),
        } = parsed.query.root()
        else {
            return;
        };
        assert_eq!(clauses.len(), 2);
        assert!(matches!(
            parsed.query.node(clauses[1].query),
            QueryNode::Phrase {
                slop: 2,
                prefix: false,
                ..
            }
        ));

        let recovered = parser().parse("\"error handling\"~2*");
        assert!(matches!(
            recovered.query.root(),
            QueryNode::Phrase {
                slop: 2,
                prefix: false,
                ..
            }
        ));
        assert!(recovered.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                && diagnostic.message.contains("phrase suffix")
        }));
    }

    #[test]
    fn analyzed_phrase_terms_retain_positions() {
        let query = parser().parse("src/main.rs").query;
        assert!(matches!(query.root(), QueryNode::Phrase { .. }));
        let QueryNode::Phrase { terms, .. } = query.root() else {
            return;
        };
        assert_eq!(
            terms.as_slice(),
            [
                PositionedTerm::new(0, "src"),
                PositionedTerm::new(1, "main"),
                PositionedTerm::new(2, "rs"),
            ]
        );
    }

    /// A trailing operand that duplicates an explicit-OR-run member must
    /// SURVIVE: the pinned grammar nests the OR run one level below the
    /// implicit disjunction, so duplicate retention never crosses that
    /// boundary (bd-htcun) — and the nesting then FLATTENS for execution so
    /// score accumulation associates exactly like the oracle's. A pure
    /// implicit chain still dedups.
    #[test]
    fn mixed_chain_duplicate_survives_or_run_nesting() {
        let mixed = parser().parse("alpha OR beta AND gamma alpha");
        let QueryNode::Boolean { clauses, .. } = mixed.query.root() else {
            panic!("mixed chain must lower to a boolean: {:?}", mixed.query);
        };
        // Structural mirror (bd-5o5z8): the OR-chain keeps its own group and
        // each unfielded term keeps its two-field expansion group, exactly
        // the nesting tantivy evaluates; only the trailing raw duplicate
        // survives beside it.
        assert_eq!(
            clauses.len(),
            2,
            "mirrored execution shape: the OR/AND chain group and the \
             surviving trailing duplicate group: {clauses:?}"
        );
        let QueryNode::Boolean { clauses: chain, .. } = mixed.query.node(clauses[0].query) else {
            panic!("the leading OR chain keeps its group: {clauses:?}");
        };
        assert_eq!(chain.len(), 2);
        assert!(
            is_expansion_group(&mixed.query, chain[0].query, "alpha"),
            "leading operand keeps its expansion group: {chain:?}"
        );
        let QueryNode::Boolean {
            clauses: and_arm, ..
        } = mixed.query.node(chain[1].query)
        else {
            panic!("the AND arm keeps its group: {chain:?}");
        };
        assert_eq!(and_arm.len(), 2);
        assert!(and_arm.iter().all(|clause| clause.occur == Occur::Must));
        assert!(is_expansion_group(&mixed.query, and_arm[0].query, "beta"));
        assert!(is_expansion_group(&mixed.query, and_arm[1].query, "gamma"));
        assert!(
            is_expansion_group(&mixed.query, clauses[1].query, "alpha"),
            "the trailing raw duplicate survives as its own group: {clauses:?}"
        );

        let pure = parser().parse("alpha alpha");
        let QueryNode::Boolean {
            clauses: pure_clauses,
            ..
        } = pure.query.root()
        else {
            panic!(
                "two-operand implicit chain lowers to a boolean: {:?}",
                pure.query
            );
        };
        assert_eq!(
            pure_clauses.len(),
            2,
            "a pure implicit chain retains one syntax term expanded over its two fields: \
             {pure_clauses:?}"
        );
    }

    #[test]
    fn field_ids_not_backend_handles_are_stored_in_leaves() {
        let parsed = parser().parse("title:Rust");
        assert!(matches!(
            parsed.query.root(),
            QueryNode::Term { fields, text }
                if fields.as_slice() == [QueryField::new(2, TITLE_BOOST)] && text == "rust"
        ));

        let id = parser().parse("id:Case-Sensitive");
        assert!(matches!(
            id.query.root(),
            QueryNode::Term { fields, text }
                if fields.as_slice() == [QueryField::new(0, 1.0)] && text == "Case-Sensitive"
        ));
    }

    #[test]
    fn default_terms_expand_to_per_term_should_groups() {
        let single = parser().parse("content:release").query;
        assert!(
            matches!(
                single.root(),
                QueryNode::Term { fields, text }
                    if fields.as_slice() == [QueryField::new(1, 1.0)] && text == "release"
            ),
            "an explicitly single-field term must remain one leaf"
        );

        // Structural mirror (bd-5o5z8): the parenthesised pair keeps its
        // group and each unfielded term keeps its per-term expansion group —
        // tantivy's exact evaluation tree, whose nesting decides the f32
        // association the gauntlet pins bit-for-bit.
        let parsed = parser().parse("(release OR require) OR return");
        let QueryNode::Boolean { clauses, operator } = parsed.query.root() else {
            panic!("unfielded three-term OR must lower to an ordered boolean");
        };
        assert_eq!(*operator, Some(BooleanOperator::Or));
        assert_eq!(clauses.len(), 2, "paren group plus trailing term group");
        assert!(clauses.iter().all(|clause| clause.occur == Occur::Should));
        let QueryNode::Boolean { clauses: paren, .. } = parsed.query.node(clauses[0].query) else {
            panic!("the parenthesised pair keeps its group");
        };
        assert_eq!(paren.len(), 2);
        assert!(is_expansion_group(&parsed.query, paren[0].query, "release"));
        assert!(is_expansion_group(&parsed.query, paren[1].query, "require"));
        assert!(is_expansion_group(
            &parsed.query,
            clauses[1].query,
            "return"
        ));
    }

    #[test]
    fn boosts_groups_and_scopes_canonicalize_before_dedup() {
        // The pinned Tantivy grammar removes identical syntactic children
        // before field expansion. Parentheses disappear at leaf parsing,
        // identity boosts disappear before the rewrite, and boost equality is
        // based on parsed f64 values.
        for raw in [
            "rust rust",
            "(rust) rust",
            "rust rust^1",
            "rust^2 rust^2.0",
            "rust OR rust",
        ] {
            let query = parser().parse(raw).query;
            assert_eq!(
                term_leaf_count(&query, "rust"),
                2,
                "{raw:?} must retain one syntax term expanded over two fields: {query:?}"
            );
        }

        // Syntax identity precedes analysis: case and quote delimiter remain
        // distinct even when the analyzer produces the same lowercase term.
        for raw in ["Rust rust", "\"rust\" rust", "'rust' \"rust\""] {
            let query = parser().parse(raw).query;
            assert_eq!(
                term_leaf_count(&query, "rust"),
                4,
                "{raw:?} must retain both syntax terms and both field expansions: {query:?}"
            );
        }
        // Occurrence is part of the syntax key, and duplicate exclusions merge
        // exactly as duplicate positive clauses do.
        let merged = parser().parse("-rust -rust").query;
        let count_must_not = |query: &Query| match query.root() {
            QueryNode::Boolean { clauses, .. } => clauses
                .iter()
                .filter(|clause| clause.occur == Occur::MustNot)
                .count(),
            _ => 0,
        };
        assert_eq!(count_must_not(&merged), 1, "duplicate exclusions merge");

        for raw in ["rust^2^3", "(rust)^2^3", "\"rust\"^2^3"] {
            let recovered = parser().parse(raw);
            assert!(matches!(
                recovered.query.root(),
                QueryNode::Boost { factor, .. } if factor.to_bits() == 2.0_f32.to_bits()
            ));
            assert!(recovered.diagnostics.iter().any(|diagnostic| {
                diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                    && diagnostic.message.contains("trailing boost")
            }));
        }
        let leading_decimal = parser().parse("rust^.5");
        assert!(is_default_term(&leading_decimal.query, "rust"));
        assert!(
            leading_decimal
                .diagnostics
                .iter()
                .any(|diagnostic| { diagnostic.kind == QueryDiagnosticKind::InvalidBoost })
        );
        let trailing_decimal = parser().parse("rust^2.");
        assert!(matches!(
            trailing_decimal.query.root(),
            QueryNode::Boost { factor, .. } if factor.to_bits() == 2.0_f32.to_bits()
        ));
        assert!(trailing_decimal.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                && diagnostic.message.contains("trailing boost")
        }));

        let invalid = parser().parse("rust rust^scientific1e2");
        // The invalid boost is rejected and erased from the syntax tree, so
        // the surviving atom deduplicates with its bare sibling.
        assert_eq!(term_leaf_count(&invalid.query, "rust"), 2);
        assert!(
            invalid
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::InvalidBoost)
        );

        let scoped = parser().parse("title:(rust) content:(rust)").query;
        let QueryNode::Boolean { clauses, .. } = scoped.root() else {
            return;
        };
        assert_eq!(clauses.len(), 2);
        assert!(!query_subtree_eq(
            &scoped,
            clauses[0].query,
            clauses[1].query
        ));

        let recovered = parser().parse("unknown:(bad title:good)");
        assert!(
            ast_matches(
                &recovered.query,
                EvalDoc {
                    id: "explicit-child",
                    content: "bad",
                    title: "good",
                },
            ),
            "the valid explicit inner field was not preserved: {:?}",
            recovered.query
        );
    }

    #[test]
    fn parser_syntax_rewrite_stops_at_non_identity_boosts() {
        let boosted = parser().parse("(rust rust)^2").query;
        let QueryNode::Boost { query, factor } = boosted.root() else {
            panic!("the group boost must survive");
        };
        assert_eq!(factor.to_bits(), 2.0_f32.to_bits());
        let QueryNode::Boolean { clauses, .. } = boosted.node(*query) else {
            panic!("the boosted group must retain its Boolean syntax boundary");
        };
        assert_eq!(clauses.len(), 2, "rewrite_ast does not enter Boost");
        assert!(query_subtree_eq(
            &boosted,
            clauses[0].query,
            clauses[1].query
        ));

        let siblings = parser().parse("(rust rust)^2 rust^2").query;
        let QueryNode::Boolean { clauses, .. } = siblings.root() else {
            panic!("the distinct boosted siblings must both survive");
        };
        assert_eq!(clauses.len(), 2);
        assert!(!query_subtree_eq(
            &siblings,
            clauses[0].query,
            clauses[1].query
        ));
    }

    #[test]
    fn parser_syntax_rewrite_flattens_singletons_and_transfers_occurrence() {
        // Structural mirror (bd-5o5z8): singleton wrappers still erase and
        // occurrences still transfer, but each unfielded term keeps its
        // two-field expansion group — the erased wrapper leaves the GROUP as
        // the surviving node, never a re-flattened leaf list.
        let unary = parser().parse("+a").query;
        assert!(is_expansion_group(&unary, unary.root_id(), "a"));
        let grouped = parser().parse("(+a)").query;
        assert!(is_expansion_group(&grouped, grouped.root_id(), "a"));
        let rewritten = parser().parse("(+a) a").query;
        assert!(
            is_expansion_group(&rewritten, rewritten.root_id(), "a"),
            "the raw-deduplicated singleton unwraps to the expansion group"
        );

        let boosted_empty = parser().parse("(+unknown:x^2) a").query;
        let QueryNode::Boolean { clauses, .. } = boosted_empty.root() else {
            panic!("the optional boosted-empty branch and term remain Boolean");
        };
        assert_eq!(clauses.len(), 2);
        assert!(clauses.iter().all(|clause| clause.occur == Occur::Should));
        assert!(matches!(
            boosted_empty.node(clauses[0].query),
            QueryNode::Boost { .. }
        ));
        assert!(is_expansion_group(&boosted_empty, clauses[1].query, "a"));

        let negative = parser().parse("(-a) b").query;
        let QueryNode::Boolean { clauses, .. } = negative.root() else {
            panic!("negative group plus optional term must remain Boolean");
        };
        assert_eq!(clauses.len(), 2);
        assert_eq!(clauses[0].occur, Occur::MustNot);
        assert!(is_expansion_group(&negative, clauses[0].query, "a"));
        assert_eq!(clauses[1].occur, Occur::Should);
        assert!(is_expansion_group(&negative, clauses[1].query, "b"));

        let required = parser().parse("(a AND a) b").query;
        let QueryNode::Boolean { clauses, .. } = required.root() else {
            panic!("required group plus optional term must remain Boolean");
        };
        assert_eq!(clauses.len(), 2);
        assert_eq!(clauses[0].occur, Occur::Must);
        assert!(is_expansion_group(&required, clauses[0].query, "a"));
        assert_eq!(clauses[1].occur, Occur::Should);
        assert!(is_expansion_group(&required, clauses[1].query, "b"));

        let equal_groups = parser().parse("((a AND a) b) (+a b)").query;
        let QueryNode::Boolean { clauses, .. } = equal_groups.root() else {
            panic!("recursively equal groups deduplicate and unwrap to the pair");
        };
        assert_eq!(clauses.len(), 2, "the deduplicated singleton unwraps");
        assert_eq!(clauses[0].occur, Occur::Must);
        assert!(is_expansion_group(&equal_groups, clauses[0].query, "a"));
        assert_eq!(clauses[1].occur, Occur::Should);
        assert!(is_expansion_group(&equal_groups, clauses[1].query, "b"));

        let flattened = parser().parse("(a AND a) +a").query;
        let QueryNode::Boolean { clauses, .. } = flattened.root() else {
            panic!("dedup-before-unwrap must leave the root Boolean");
        };
        assert_eq!(clauses.len(), 2, "the rewrite does not dedup a second time");
        assert!(clauses.iter().all(|clause| clause.occur == Occur::Must));
        assert!(query_subtree_eq(
            &flattened,
            clauses[0].query,
            clauses[1].query
        ));
    }

    #[test]
    fn parser_syntax_rewrite_retains_lowered_away_raw_identity_until_trim() {
        let distinct_regex = parser().parse("(a /x/) (a /y/)").query;
        let QueryNode::Boolean { clauses, .. } = distinct_regex.root() else {
            panic!("raw-distinct groups must both survive");
        };
        assert_eq!(clauses.len(), 2);
        // Raw-identity dedup ran on the NESTED syntax (distinct /x/ vs /y/
        // prevent it); under the structural mirror each survivor keeps its
        // expansion group instead of splicing to leaves (bd-5o5z8).
        assert!(
            clauses
                .iter()
                .all(|clause| { is_expansion_group(&distinct_regex, clause.query, "a") })
        );

        let duplicate_regex = parser().parse("(a /x/) (a /x/)").query;
        assert!(
            is_expansion_group(&duplicate_regex, duplicate_regex.root_id(), "a"),
            "raw-identical groups deduplicate and the singleton unwraps to the group"
        );

        let distinct_unknown = parser().parse("(a unknown:x) (a unknown:y)").query;
        let QueryNode::Boolean { clauses, .. } = distinct_unknown.root() else {
            panic!("distinct unknown-field syntax must prevent parent dedup");
        };
        assert_eq!(clauses.len(), 2);
        assert!(
            clauses
                .iter()
                .all(|clause| { is_expansion_group(&distinct_unknown, clause.query, "a") })
        );

        let boosted = parser().parse("(a AND unknown:x)^2").query;
        let QueryNode::Boost { query, .. } = boosted.root() else {
            panic!("a valid boost remains a lowering boundary");
        };
        let QueryNode::Boolean { clauses, .. } = boosted.node(*query) else {
            panic!("the boosted conjunction remains Boolean");
        };
        assert_eq!(clauses.len(), 1, "semantic drops trim inside Boost");
        assert_eq!(clauses[0].occur, Occur::Must);

        let f64_only = parser().parse("a unknown:x^1.00000001").query;
        assert!(
            is_expansion_group(&f64_only, f64_only.root_id(), "a"),
            "an f64-only boost boundary erases and the survivor keeps its group"
        );
    }

    #[test]
    fn overflowing_boost_recovers_without_nonfinite_score() {
        for overflowing in [format!("4{}", "0".repeat(38)), "9".repeat(400)] {
            let parsed = parser().parse(&format!("rust rust^{overflowing}"));
            assert!(
                parsed
                    .diagnostics
                    .iter()
                    .any(|diagnostic| { diagnostic.kind == QueryDiagnosticKind::InvalidBoost })
            );
            let QueryNode::Boolean { clauses, .. } = parsed.query.root() else {
                panic!("the recovered duplicate keeps the rewritten root clause");
            };
            assert_eq!(
                clauses.len(),
                2,
                "the invalid boost is absent before the surviving term expands by field"
            );

            let group = parser().parse(&format!("(rust rust)^{overflowing}")).query;
            let QueryNode::Boolean { clauses, .. } = group.root() else {
                panic!("the recovered group keeps its rewritten root Boolean");
            };
            assert_eq!(
                clauses.len(),
                2,
                "invalid boost cannot block child rewrite or ordered field expansion"
            );
        }
    }

    #[test]
    fn fast_numeric_field_exists_lowers_to_an_unbounded_range() {
        let typed_parser =
            DefaultQueryParser::new(TYPED_SCHEMA).expect("typed test schema is valid");
        let exists = typed_parser.parse("unsigned:*");
        assert_eq!(
            exists.query,
            Query::range(4, Bound::Unbounded, Bound::Unbounded)
        );
        assert!(exists.diagnostics.is_empty());

        let non_fast = typed_parser.parse("signed:*");
        assert_eq!(non_fast.query, Query::empty());
        assert!(non_fast.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::UnsupportedField
                && diagnostic
                    .message
                    .contains("does not support fast-field existence queries")
        }));
    }

    #[test]
    fn typed_ranges_sets_comparisons_and_partial_recovery_are_pinned() {
        let typed_parser =
            DefaultQueryParser::new(TYPED_SCHEMA).expect("typed test schema is valid");
        assert_eq!(
            typed_parser.parse("signed:[-5 TO 10}").query,
            Query::range(
                3,
                Bound::Included(QueryValue::I64(-5)),
                Bound::Excluded(QueryValue::I64(10)),
            )
        );
        assert_eq!(
            typed_parser
                .parse("unsigned: >= 18446744073709551615")
                .query,
            Query::range(
                4,
                Bound::Included(QueryValue::U64(u64::MAX)),
                Bound::Unbounded,
            )
        );

        for raw in [
            "signed:[* TO 5] signed:{* TO 5]",
            "signed:[-5 TO *] signed:[-5 TO *}",
            "signed:<5 signed:[* TO 5}",
            "signed:>=5 signed:[5 TO *]",
        ] {
            let parsed = typed_parser.parse(raw);
            let QueryNode::Boolean { clauses, .. } = parsed.query.root() else {
                panic!("equivalent unbounded ranges must retain one root clause: {raw}");
            };
            assert_eq!(
                clauses.len(),
                1,
                "unbounded delimiters normalize before parser dedup: {raw}"
            );
        }

        let partial = typed_parser.parse("unsigned:[bad TO 3]");
        assert_eq!(
            partial.query,
            Query::range(4, Bound::Unbounded, Bound::Included(QueryValue::U64(3)),)
        );
        assert!(
            partial
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::InvalidTypedValue)
        );

        let set = typed_parser.parse("unsigned: IN [1 bad 2 1]");
        assert_eq!(
            set.query,
            Query::set(4, Vec::from([QueryValue::U64(1), QueryValue::U64(2)]),)
        );
        assert_eq!(
            typed_parser.parse("unsigned: IN []").query,
            Query::set(4, Vec::new())
        );
        assert_eq!(
            parser().parse(r#"id: IN [foo,bar ""]"#).query,
            Query::set(
                0,
                Vec::from([
                    QueryValue::Str("foo,bar".to_owned()),
                    QueryValue::Str(String::new()),
                ]),
            )
        );
        assert_eq!(
            parser().parse(r#"id: IN ["foo]bar"]"#).query,
            Query::set(0, Vec::from([QueryValue::Str("foo]bar".to_owned())]))
        );
        assert_eq!(
            parser().parse(r#"id: IN ["foo\q"]"#).query,
            Query::set(0, Vec::from([QueryValue::Str("fooq".to_owned())]))
        );
        let unterminated_set = parser().parse("id: IN [doc-a doc-b");
        assert_eq!(
            unterminated_set.query,
            Query::set(
                0,
                Vec::from([
                    QueryValue::Str("doc-a".to_owned()),
                    QueryValue::Str("doc-b".to_owned()),
                ]),
            )
        );
        assert!(unterminated_set.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                && diagnostic.message.contains("unterminated typed set")
        }));
        assert_eq!(
            parser().parse(r"id:[foo\ bar TO z]").query,
            Query::range(
                0,
                Bound::Included(QueryValue::Str("foo bar".to_owned())),
                Bound::Included(QueryValue::Str("z".to_owned())),
            )
        );
        assert_eq!(
            parser().parse(r"id:[foo\\:bar TO z]").query,
            Query::range(
                0,
                Bound::Included(QueryValue::Str(r"foo\:bar".to_owned())),
                Bound::Included(QueryValue::Str("z".to_owned())),
            )
        );
        let unterminated = parser().parse("id:[a TO z");
        assert_eq!(
            unterminated.query,
            Query::range(
                0,
                Bound::Included(QueryValue::Str("a".to_owned())),
                Bound::Included(QueryValue::Str("z".to_owned())),
            )
        );
        assert!(unterminated.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                && diagnostic.message.contains("unterminated typed range")
        }));
        let missing_to = parser().parse("id:[a z]");
        assert_eq!(
            missing_to.query,
            Query::range(
                0,
                Bound::Included(QueryValue::Str("a".to_owned())),
                Bound::Included(QueryValue::Str("z".to_owned())),
            )
        );
        assert!(missing_to.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                && diagnostic.message.contains("missing keyword `TO`")
        }));
        for raw in ["id:[a TO", "id:[a"] {
            assert_eq!(
                parser().parse(raw).query,
                Query::range(
                    0,
                    Bound::Included(QueryValue::Str("a".to_owned())),
                    Bound::Unbounded,
                ),
                "{raw}"
            );
        }
        assert!(typed_parser.parse("stored:[a TO b]").query.is_empty());
        let positionless_phrase = typed_parser.parse("summary:\"two words\"");
        assert!(matches!(
            positionless_phrase.query.root(),
            QueryNode::Phrase { terms, .. } if terms.len() == 2
        ));
        assert!(matches!(
            validate_index_capabilities(&positionless_phrase.query, TYPED_SCHEMA),
            Err(QueryCapabilityError::PositionsRequired {
                schema: "query-parser-typed-test",
                ref field,
                operator: QueryExplanation::Phrase,
                capability: IndexCapability::Positions,
            }) if field == "summary"
        ));
        assert!(typed_parser.parse("signed:[* TO *]").query.is_empty());

        assert_eq!(
            parser().parse("ord:[0 TO 1]").query,
            Query::range(
                4,
                Bound::Included(QueryValue::U64(0)),
                Bound::Included(QueryValue::U64(1)),
            )
        );
        assert_eq!(
            parser().parse("ord: IN [0 1]").query,
            Query::set(4, Vec::from([QueryValue::U64(0), QueryValue::U64(1)]),)
        );
    }

    #[test]
    fn recovery_retains_valid_siblings_and_repairs_recursive_negatives() {
        for raw in ["(OR rust)", "(AND rust)"] {
            let parsed = parser().parse(raw);
            assert!(is_default_term(&parsed.query, "rust"));
            assert!(parsed.diagnostics.iter().any(|diagnostic| {
                diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                    && diagnostic.byte_offset == Some(1)
            }));
        }

        let unmatched = parser().parse("rust ) ownership");
        assert!(is_default_term(&unmatched.query, "rust"));
        assert!(unmatched.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                && diagnostic.byte_offset == Some(5)
        }));
        assert_eq!(
            parser()
                .parse("rust ))")
                .diagnostics
                .iter()
                .filter(|diagnostic| diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery)
                .count(),
            1
        );

        let all_negative = parser().parse("(-alpha) OR (-beta)");
        let QueryNode::Boolean { clauses, .. } = all_negative.query.root() else {
            return;
        };
        assert!(
            matches!(clauses.last(), Some(QueryClause { occur: Occur::Should, query })
            if matches!(all_negative.query.node(*query), QueryNode::All))
        );
        assert!(
            all_negative
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::AllNegativeRepair)
        );

        let boosted = parser().parse("(-alpha)^2");
        let QueryNode::Boost { query, .. } = boosted.query.root() else {
            panic!("boost must remain outermost");
        };
        let QueryNode::Boolean { clauses, .. } = boosted.query.node(*query) else {
            panic!("negative repair must remain inside the boost");
        };
        assert!(
            matches!(clauses.last(), Some(QueryClause { occur: Occur::Should, query })
            if matches!(boosted.query.node(*query), QueryNode::All))
        );
    }

    #[test]
    fn quoted_escapes_single_quotes_and_phrase_prefix_errors_are_pinned() {
        assert!(matches!(
            parser().parse("title:'error handling'").query.root(),
            QueryNode::Phrase { terms, .. } if terms.len() == 2
        ));
        assert!(matches!(
            parser().parse(r#"title:"say \"hello\"""#).query.root(),
            QueryNode::Phrase { terms, .. }
                if terms.iter().map(|term| term.text.as_str()).eq(["say", "hello"])
        ));
        let prefix = parser().parse("\"word\"*");
        assert!(prefix.query.is_empty());
        assert!(
            prefix
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::DroppedFragment)
        );

        let malformed_slop = parser().parse("\"rust ownership\"~deprecated");
        let QueryNode::Boolean { clauses, .. } = malformed_slop.query.root() else {
            panic!("malformed slop must retain phrase and trailing fragments");
        };
        assert_eq!(clauses.len(), 2);
        assert!(matches!(
            malformed_slop.query.node(clauses[0].query),
            QueryNode::Phrase { slop: 0, .. }
        ));
        assert!(is_expansion_group(
            &malformed_slop.query,
            clauses[1].query,
            "deprecated",
        ));
        assert!(malformed_slop.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::SyntaxRecovery
                && diagnostic
                    .message
                    .contains("retained as a separate fragment")
        }));

        let overflowing_slop = parser().parse("\"rust ownership\"~4294967296");
        let QueryNode::Boolean { clauses, .. } = overflowing_slop.query.root() else {
            panic!("overflowing slop must retain phrase and trailing fragments");
        };
        assert_eq!(clauses.len(), 2);
        assert!(matches!(
            overflowing_slop.query.node(clauses[0].query),
            QueryNode::Phrase { slop: 0, .. }
        ));
        assert!(is_expansion_group(
            &overflowing_slop.query,
            clauses[1].query,
            "4294967296",
        ));
    }

    #[test]
    fn unquoted_escapes_and_unsupported_regex_recover_without_retargeting() {
        assert_eq!(
            parser().parse(r"id:foo\ bar").query,
            Query::term(Vec::from([QueryField::new(0, 1.0)]), "foo bar".to_owned())
        );
        assert_eq!(
            parser().parse(r"id:foo\:bar").query,
            Query::term(Vec::from([QueryField::new(0, 1.0)]), "foo:bar".to_owned())
        );
        assert_eq!(
            parser().parse(r"id:foo\q").query,
            Query::term(Vec::from([QueryField::new(0, 1.0)]), r"foo\q".to_owned())
        );

        let regex = parser().parse("/rust/");
        assert!(regex.query.is_empty());
        assert!(regex.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == QueryDiagnosticKind::DroppedFragment
                && diagnostic.message.contains("regular-expression")
        }));
        let recovered = parser().parse("-/rust/ rust").query;
        let QueryNode::Boolean { clauses, .. } = recovered.root() else {
            panic!("surviving term must retain default-field expansion");
        };
        assert_eq!(clauses.len(), 2);
        assert!(is_single_field_term(
            &recovered,
            clauses[0].query,
            "rust",
            QueryField::new(1, 1.0),
        ));
        assert!(is_single_field_term(
            &recovered,
            clauses[1].query,
            "rust",
            QueryField::new(2, TITLE_BOOST),
        ));
    }

    #[test]
    fn parser_dedup_is_raw_and_preserves_distinct_normalized_fragments() {
        let distinct = parser().parse("Rust rust").query;
        assert!(matches!(distinct.root(), QueryNode::Boolean { .. }));
        assert_eq!(term_leaf_count(&distinct, "rust"), 4);

        // Idempotent MustNot clauses DO merge, even nested: the a-group and
        // one merged negation wrapper survive (bd-5o5z8 nesting).
        let recursive = parser().parse("a OR -b OR (-b)").query;
        assert!(matches!(
            recursive.root(),
            QueryNode::Boolean { clauses, .. } if clauses.len() == 2
        ));
    }

    #[test]
    fn all_negative_repair_is_root_only() {
        let query = parser().parse("rust OR (-deprecated)").query;
        assert!(matches!(query.root(), QueryNode::Boolean { .. }));
        let QueryNode::Boolean { clauses, .. } = query.root() else {
            return;
        };
        assert_eq!(clauses.len(), 2, "rust group plus the negation wrapper");
        assert!(matches!(
            query.node(clauses[1].query),
            QueryNode::Boolean { .. }
        ));
        let QueryNode::Boolean {
            clauses: negative, ..
        } = query.node(clauses[1].query)
        else {
            return;
        };
        assert_eq!(negative.len(), 1);
        assert_eq!(negative[0].occur, Occur::MustNot);
    }

    /// A position-free text schema is a valid, smaller index configuration.
    /// Before `bd-vmpb` it was unqueryable end to end: `DefaultQueryParser::new`
    /// refused to construct, so the QG `positions_off` fixture panicked and
    /// aborted every QG-1 matrix run before any evidence could be written.
    const POSITIONLESS_FIELDS: [FieldDescriptor; 2] = [
        FieldDescriptor {
            id: 0,
            name: "content",
            kind: FieldKind::Text {
                analyzer: Analyzer::FrankensearchDefault,
                positions: false,
            },
            stored: true,
        },
        FieldDescriptor {
            id: 1,
            name: "title",
            kind: FieldKind::Text {
                analyzer: Analyzer::FrankensearchDefault,
                positions: false,
            },
            stored: true,
        },
    ];
    const POSITIONLESS_SCHEMA: SchemaDescriptor = SchemaDescriptor {
        name: "query-parser-positionless-test",
        fields: &POSITIONLESS_FIELDS,
    };

    #[test]
    fn positionless_default_fields_are_accepted_and_parse_position_independent_queries() {
        let parser = DefaultQueryParser::new(POSITIONLESS_SCHEMA)
            .expect("a positionless default-analyzed schema must bind a parser (bd-vmpb)");

        // Every position-independent operator must parse AND clear the
        // capability gate on a positionless index.
        for query in [
            "alpha",
            "alpha beta",
            "alpha OR beta",
            "alpha AND beta",
            "-alpha beta",
            "content:alpha",
            "alph*",
        ] {
            let parsed = parser.parse(query);
            validate_index_capabilities(&parsed.query, POSITIONLESS_SCHEMA).unwrap_or_else(
                |error| panic!("{query:?} is position-independent and must be servable: {error}"),
            );
        }
    }

    /// The capability gate rejects a phrase regardless of whether it came
    /// from the string parser or an already-built AST.
    #[test]
    fn capability_gate_rejects_a_constructed_phrase_on_positionless_fields() {
        let phrase = Query::phrase(
            Vec::from([QueryField::new(0, 1.0)]),
            Vec::from([
                PositionedTerm {
                    position: 0,
                    text: "alpha".to_owned(),
                },
                PositionedTerm {
                    position: 1,
                    text: "beta".to_owned(),
                },
            ]),
            0,
            false,
        );

        let error = validate_index_capabilities(&phrase, POSITIONLESS_SCHEMA)
            .expect_err("a multi-term phrase reads positions and cannot be served");
        let QueryCapabilityError::PositionsRequired {
            schema,
            field,
            operator,
            capability,
        } = error
        else {
            panic!("constructed phrase must fail on missing positions");
        };
        assert_eq!(schema, "query-parser-positionless-test");
        // The error names the offending FIELD, not a bare "unsupported query".
        assert_eq!(field, "content");
        assert_eq!(operator, QueryExplanation::Phrase);
        assert_eq!(capability, IndexCapability::Positions);

        // Nesting must not launder it.
        let nested = Query::boolean(Vec::from([BooleanClause::new(Occur::Should, phrase)]), None);
        assert!(validate_index_capabilities(&nested, POSITIONLESS_SCHEMA).is_err());
    }

    #[test]
    fn positionless_parser_preserves_phrases_for_typed_capability_rejection() {
        let parser =
            DefaultQueryParser::new(POSITIONLESS_SCHEMA).expect("bind positionless parser");
        let parsed = parser.parse("\"alpha beta\"");

        assert_ne!(
            parsed.query,
            Query::empty(),
            "a capability mismatch must not silently erase the parsed branch"
        );
        let error = validate_index_capabilities(&parsed.query, POSITIONLESS_SCHEMA)
            .expect_err("the preserved phrase must fail at the typed capability boundary");
        assert!(matches!(
            error,
            QueryCapabilityError::PositionsRequired {
                schema: "query-parser-positionless-test",
                ref field,
                operator: QueryExplanation::Phrase,
                capability: IndexCapability::Positions,
            } if field == "content"
        ));
    }

    #[test]
    fn single_term_phrase_needs_no_positions() {
        let parser =
            DefaultQueryParser::new(POSITIONLESS_SCHEMA).expect("bind positionless parser");
        let parsed = parser.parse("\"alpha\"");
        // A one-term phrase degenerates to a term match and reads no position
        // list, which is the same exemption lowering already applies.
        validate_index_capabilities(&parsed.query, POSITIONLESS_SCHEMA)
            .expect("a single-term phrase reads no positions");
    }

    #[test]
    fn positioned_schema_still_serves_phrases() {
        let parser = DefaultQueryParser::new(DEFAULT_SCHEMA).expect("bind shipping parser");
        let parsed = parser.parse("\"alpha beta\"");
        validate_index_capabilities(&parsed.query, DEFAULT_SCHEMA)
            .expect("positionful behaviour must be unchanged");
    }

    #[test]
    fn schemas_without_both_default_fields_are_rejected() {
        assert!(matches!(
            DefaultQueryParser::new(FSFS_CHUNK_SCHEMA),
            Err(QueryParserConfigError::MissingDefaultField { field: "title", .. })
        ));

        // A default field with the WRONG ANALYZER is still rejected: query-time
        // term text would not match the text indexing produced, so the schema
        // genuinely cannot be served. Positions are a separate axis — see
        // `positionless_default_fields_are_accepted` (`bd-vmpb`).
        const WRONG_ANALYZER_FIELDS: [FieldDescriptor; 2] = [
            FieldDescriptor {
                id: 0,
                name: "content",
                kind: FieldKind::Text {
                    analyzer: Analyzer::CassHyphenNormalize,
                    positions: true,
                },
                stored: true,
            },
            FieldDescriptor {
                id: 1,
                name: "title",
                kind: FieldKind::Text {
                    analyzer: Analyzer::FrankensearchDefault,
                    positions: true,
                },
                stored: true,
            },
        ];
        const WRONG_ANALYZER_SCHEMA: SchemaDescriptor = SchemaDescriptor {
            name: "query-parser-wrong-analyzer-test",
            fields: &WRONG_ANALYZER_FIELDS,
        };
        assert!(matches!(
            DefaultQueryParser::new(WRONG_ANALYZER_SCHEMA),
            Err(QueryParserConfigError::InvalidDefaultField {
                field: "content",
                ..
            })
        ));

        const GAPPED_FIELDS: [FieldDescriptor; 2] = [
            FieldDescriptor {
                id: 0,
                name: "content",
                kind: FieldKind::Text {
                    analyzer: Analyzer::FrankensearchDefault,
                    positions: true,
                },
                stored: true,
            },
            FieldDescriptor {
                id: 2,
                name: "title",
                kind: FieldKind::Text {
                    analyzer: Analyzer::FrankensearchDefault,
                    positions: true,
                },
                stored: true,
            },
        ];
        const GAPPED_SCHEMA: SchemaDescriptor = SchemaDescriptor {
            name: "query-parser-gapped-test",
            fields: &GAPPED_FIELDS,
        };
        assert!(matches!(
            DefaultQueryParser::new(GAPPED_SCHEMA),
            Err(QueryParserConfigError::InvalidSchema { .. })
        ));
    }

    #[test]
    fn range_and_glob_ast_variants_use_stable_field_ids() {
        let range = Query::range(
            5,
            Bound::Included(QueryValue::I64(10)),
            Bound::Excluded(QueryValue::I64(20)),
        );
        let set = Query::set(5, Vec::from([QueryValue::I64(10), QueryValue::I64(20)]));
        let glob = Query::glob(Vec::from([6, 7]), "cache*".to_owned());
        assert!(matches!(range.root(), QueryNode::Range { field_id: 5, .. }));
        assert!(matches!(set.root(), QueryNode::Set { field_id: 5, .. }));
        assert!(
            matches!(glob.root(), QueryNode::Glob { field_ids, .. } if field_ids.as_slice() == [6, 7])
        );
    }

    #[test]
    fn parser_depth_is_independent_of_the_native_stack() {
        let mut query = "needle".to_owned();
        for _ in 0..MAX_QUERY_DEPTH + 20 {
            query = format!("needle OR ({query})");
        }
        let parsed = parser().parse(&query);
        assert!(!parsed.query.is_empty());
        assert!(
            !parsed
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::DepthLimit)
        );
    }

    #[test]
    fn redundant_outer_groups_do_not_consume_the_depth_budget() {
        let query = format!(
            "{}needle{}",
            "(".repeat(MAX_QUERY_DEPTH + 20),
            ")".repeat(MAX_QUERY_DEPTH + 20)
        );
        let parsed = parser().parse(&query);
        let unwrapped = parser().parse("needle");
        assert_eq!(parsed.query, unwrapped.query);
        assert!(
            parsed
                .diagnostics
                .iter()
                .all(|diagnostic| diagnostic.kind != QueryDiagnosticKind::DepthLimit)
        );
    }

    #[test]
    fn redundant_same_field_outer_scopes_do_not_consume_the_depth_budget() {
        let query = format!(
            "{}needle{}",
            "content:(".repeat(MAX_QUERY_DEPTH + 20),
            ")".repeat(MAX_QUERY_DEPTH + 20)
        );
        let parsed = parser().parse(&query);
        let scoped = parser().parse("content:(needle)");
        assert_eq!(parsed.query, scoped.query);
        assert!(
            parsed
                .diagnostics
                .iter()
                .all(|diagnostic| diagnostic.kind != QueryDiagnosticKind::DepthLimit)
        );
    }

    /// A chain that interleaves unfielded groups with one repeated field scope
    /// is inert for both reasons at once, so neither pure normalization claimed
    /// it and every group was charged against the depth limit.
    #[test]
    fn redundant_mixed_scope_outer_groups_do_not_consume_the_depth_budget() {
        let scoped = parser().parse("content:(needle)");
        for (label, query) in [
            (
                "unfielded innermost",
                format!(
                    "{}(needle{}",
                    "content:(".repeat(MAX_QUERY_DEPTH + 20),
                    ")".repeat(MAX_QUERY_DEPTH + 21)
                ),
            ),
            (
                "unfielded outermost",
                format!(
                    "({}needle{}",
                    "content:(".repeat(MAX_QUERY_DEPTH + 20),
                    ")".repeat(MAX_QUERY_DEPTH + 21)
                ),
            ),
        ] {
            let parsed = parser().parse(&query);
            assert_eq!(parsed.query, scoped.query, "{label}");
            assert!(
                parsed
                    .diagnostics
                    .iter()
                    .all(|diagnostic| diagnostic.kind != QueryDiagnosticKind::DepthLimit),
                "{label} must not charge the depth budget"
            );
        }
    }

    /// The retained wrapper must be the FIELDED one.
    ///
    /// Keeping whichever opener happened to be innermost would drop the scope
    /// whenever that opener is an unfielded group, quietly widening a
    /// `content`-scoped query to the default fields. That is a wrong answer,
    /// not a refused one, so it is pinned separately from the depth property.
    #[test]
    fn mixed_scope_peeling_retains_the_field_scope() {
        let peeled = parser().parse("content:((needle))");
        assert_eq!(peeled.query, parser().parse("content:(needle)").query);
        assert_ne!(
            peeled.query,
            parser().parse("(needle)").query,
            "peeling must not widen a scoped query to the default fields"
        );
    }

    #[test]
    fn same_field_outer_scope_peeling_refuses_non_pure_wrappers() {
        for raw in [
            "content:(title:(needle))",
            "content:((title:(needle)))",
            "content:(content:(needle)^2)",
            "content:(content:(needle))^2",
            "content:(content:(needle) title)",
            "content:(content:(needle)) title",
            "+content:(content:(needle))",
            "content:(content:(needle)",
        ] {
            let mut diagnostics = Vec::new();
            let mut tokens = lex(raw, &mut diagnostics);
            let original = tokens.clone();
            peel_redundant_outer_groups(&mut tokens);
            assert_eq!(tokens, original, "{raw:?} must not be normalized");
        }
    }

    #[test]
    fn deterministic_hostile_strings_do_not_panic() {
        let alphabet = b"abc XYZ0123\"'():^+-*/._@#\t\n";
        let alphabet_len = u64::try_from(alphabet.len()).expect("alphabet length fits u64");
        let mut state = 0x6a09_e667_f3bc_c909_u64;
        for length in 0..512 {
            let mut input = String::with_capacity(length);
            for _ in 0..length {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let index =
                    usize::try_from(state % alphabet_len).expect("alphabet index fits usize");
                input.push(char::from(alphabet[index]));
            }
            let _ = parser().parse(&input);
        }
    }

    #[derive(Clone, Debug)]
    struct TestLogWriter {
        buffer: Arc<Mutex<Vec<u8>>>,
    }

    impl Write for TestLogWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.buffer
                .lock()
                .expect("test log buffer lock is not poisoned")
                .extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn every_lenient_diagnostic_is_also_logged_at_warn() {
        let buffer = Arc::new(Mutex::new(Vec::<u8>::new()));
        let writer_buffer = Arc::clone(&buffer);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .without_time()
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || TestLogWriter {
                buffer: Arc::clone(&writer_buffer),
            })
            .finish();
        let capture_buffer = Arc::clone(&buffer);
        let parsed = tracing::subscriber::with_default(subscriber, || {
            let mut parsed = parser().parse("unknown_field:value \"unterminated");
            for _ in 0..256 {
                let captured_bytes = capture_buffer
                    .lock()
                    .expect("test log buffer lock is not poisoned");
                let captured = String::from_utf8_lossy(&captured_bytes).lines().count();
                if captured >= parsed.diagnostics.len() {
                    break;
                }
                drop(captured_bytes);
                tracing::callsite::rebuild_interest_cache();
                std::thread::sleep(std::time::Duration::from_millis(1));
                parsed = parser().parse("unknown_field:value \"unterminated");
            }
            parsed
        });
        assert!(!parsed.diagnostics.is_empty());
        let logs = String::from_utf8(
            buffer
                .lock()
                .expect("test log buffer lock is not poisoned")
                .clone(),
        )
        .expect("captured tracing output is UTF-8");
        let diagnostic_lines = logs
            .lines()
            .filter(|line| line.contains("lenient query parse diagnostic"))
            .collect::<Vec<_>>();
        assert!(
            diagnostic_lines.len() >= parsed.diagnostics.len(),
            "captured {} warning events for {} diagnostics: {logs:?}",
            diagnostic_lines.len(),
            parsed.diagnostics.len()
        );
        assert!(diagnostic_lines.iter().all(|line| {
            line.trim_start().starts_with("WARN ")
                && line.contains(crate::tracing_conventions::TARGET)
        }));
        assert!(!logs.contains("unknown_field"));
        assert!(!logs.contains("unterminated"));
        assert!(!logs.contains("value"));
    }

    /// Parse through the real Grammar while bypassing the public 10,000-byte
    /// truncation, so the oversized-token admission branch is exercisable.
    fn parse_untruncated(parser: &DefaultQueryParser, input: &str) -> ParsedQuery {
        let mut diagnostics = Vec::new();
        let tokens = lex(input, &mut diagnostics);
        let mut grammar = Grammar {
            parser: *parser,
            tokens,
            cursor: 0,
            diagnostics,
            lowered_atoms: Vec::new(),
            field_scopes: Vec::new(),
            allocation_failure: None,
        };
        grammar.lower_primary_tokens();
        grammar.collapse_groups();
        grammar.recover_leading_binary_operators();
        let mut parsed = grammar.parse_expression();
        grammar.recover_trailing_tokens();
        if let Some(requested) = parsed
            .as_ref()
            .and_then(|node| node.dedup_key.allocation_failure())
        {
            grammar.allocation_failure("query syntax arena", requested);
        }
        if grammar.allocation_failure.is_none() {
            if let Some(node) = parsed.as_mut() {
                rewrite_parser_syntax(node);
                trim_parser_dropped(&mut node.query, &node.dedup_key);
                flatten_should_of_should(&mut node.query);
            }
            repair_root_all_negative(&mut parsed, &mut grammar);
        }
        let arena_query = grammar.allocation_failure.map_or_else(
            || parsed.map_or_else(Query::empty, |node| node.query),
            Query::arena_allocation_failure,
        );
        ParsedQuery {
            query: arena_query,
            explanation: classify_query(input),
            diagnostics: grammar.diagnostics,
            was_truncated: false,
        }
    }

    /// One ASCII token of exactly `bytes` length plus its quoted variant.
    fn oversized_atom() -> String {
        "x".repeat(crate::grimoire::MAX_TERM_BYTES + 1)
    }

    #[test]
    fn public_query_strings_cannot_carry_oversized_tokens() {
        let parser = parser();
        // A 70,000-byte single token exceeds the 65,530-byte admission bound,
        // but the public string cap (10,000 bytes) truncates long before the
        // admission rule can ever see it.
        let query = "x".repeat(70_000);
        let parsed = parser.parse(&query);
        assert!(parsed.was_truncated);
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.kind == QueryDiagnosticKind::Truncated)
        );
        fn max_term_bytes(query: &Query) -> usize {
            let mut maximum = 0;
            let mut stack = Vec::from([query.root_id()]);
            while let Some(node_id) = stack.pop() {
                match query.node(node_id) {
                    QueryNode::Term { text, .. } => maximum = maximum.max(text.len()),
                    QueryNode::Phrase { terms, .. } => {
                        maximum = maximum
                            .max(terms.iter().map(|term| term.text.len()).max().unwrap_or(0));
                    }
                    QueryNode::Boolean { clauses, .. } => {
                        stack.extend(clauses.iter().map(|clause| clause.query));
                    }
                    QueryNode::Boost { query, .. } => stack.push(*query),
                    QueryNode::Empty
                    | QueryNode::AllocationFailure { .. }
                    | QueryNode::All
                    | QueryNode::Range { .. }
                    | QueryNode::Set { .. }
                    | QueryNode::Glob { .. } => {}
                }
            }
            maximum
        }
        assert!(
            max_term_bytes(&parsed.query) <= MAX_QUERY_LENGTH,
            "public parser must never surface a token beyond the 10,000-byte cap"
        );
    }

    #[test]
    fn oversized_standalone_and_phrase_atoms_lower_to_match_none() {
        let parser = parser();
        // Standalone oversized token: MatchNone.
        let standalone = parse_untruncated(&parser, &oversized_atom());
        assert!(
            standalone.query.is_empty(),
            "oversized standalone atom must lower to Query::Empty, got {:?}",
            standalone.query
        );
        // Oversized member of a quoted phrase: the whole phrase is MatchNone
        // (positions of surviving terms are retained; the atom still cannot
        // match because one required position is unsatisfiable).
        let phrase = parse_untruncated(&parser, &format!("\"cache {}\"", oversized_atom()));
        assert!(
            phrase.query.is_empty(),
            "phrase containing an oversized term must lower to Query::Empty, got {:?}",
            phrase.query
        );
    }

    /// The match-nothing lowering announces itself in the diagnostics stream.
    ///
    /// Until `TermLengthLimit` existed, this branch returned `Query::Empty`
    /// silently, so no consumer could tell a query that MATCHED nothing from
    /// one that was LOWERED to match nothing. The control parses an admissible
    /// term through the same path and asserts the diagnostic is absent, so a
    /// version of this test that passed by finding a diagnostic on every query
    /// would fail.
    #[test]
    fn an_oversized_term_lowering_announces_itself() {
        let parser = parser();
        let leak_probe = "x".repeat(64);

        for (label, query) in [
            ("standalone", oversized_atom()),
            ("phrase member", format!("\"cache {}\"", oversized_atom())),
        ] {
            let parsed = parse_untruncated(&parser, &query);
            assert!(
                parsed.query.is_empty(),
                "{label} must still lower to match-nothing"
            );
            let diagnostic = parsed
                .diagnostics
                .iter()
                .find(|diagnostic| diagnostic.kind == QueryDiagnosticKind::TermLengthLimit)
                .unwrap_or_else(|| {
                    panic!(
                        "{label} lowering must announce itself, got {:?}",
                        parsed
                            .diagnostics
                            .iter()
                            .map(|diagnostic| diagnostic.kind)
                            .collect::<Vec<_>>()
                    )
                });
            assert!(
                diagnostic.byte_offset.is_some(),
                "{label} diagnostic must locate the atom it lowered"
            );
            assert!(
                diagnostic.fragment.is_none() && !diagnostic.message.contains(&leak_probe),
                "{label} diagnostic must not carry the oversized term as a payload"
            );
        }

        // Control: an admissible term takes the same analyze_field path and
        // emits no length diagnostic, so the assertions above are attributable
        // to the oversized term rather than to the path being noisy.
        let ordinary = parse_untruncated(&parser, "cache");
        assert!(!ordinary.query.is_empty(), "the control must still match");
        assert!(
            ordinary
                .diagnostics
                .iter()
                .all(|diagnostic| diagnostic.kind != QueryDiagnosticKind::TermLengthLimit),
            "an admissible term must not report a length limit"
        );
    }

    #[test]
    fn oversized_clauses_keep_boolean_sibling_semantics() {
        let parser = parser();
        // Required conjunction: the parser retains the Empty clause so the
        // scorer shorts the whole conjunction to MatchNone (argus proof).
        let conjunction = parse_untruncated(&parser, &format!("cache AND {}", oversized_atom()));
        let QueryNode::Boolean { clauses, .. } = conjunction.query.root() else {
            panic!(
                "conjunction must remain a Boolean, got {:?}",
                conjunction.query
            );
        };
        assert!(
            clauses.iter().any(|clause| clause.occur == Occur::Must
                && matches!(conjunction.query.node(clause.query), QueryNode::Empty)),
            "conjunction must retain Must(Empty) for the oversized operand: {clauses:?}"
        );
        assert!(
            clauses.iter().any(|clause| clause.occur == Occur::Must
                && !matches!(conjunction.query.node(clause.query), QueryNode::Empty)),
            "conjunction must retain the matchable sibling: {clauses:?}"
        );

        // Optional disjunction: the oversized operand lowers to an Empty
        // Should clause, which the scorer drops while the matchable sibling
        // determines results (argus proof).
        let disjunction = parse_untruncated(&parser, &format!("cache OR {}", oversized_atom()));
        let QueryNode::Boolean { clauses, .. } = disjunction.query.root() else {
            panic!(
                "disjunction must remain a Boolean, got {:?}",
                disjunction.query
            );
        };
        assert!(
            clauses.iter().any(|clause| clause.occur == Occur::Should
                && matches!(disjunction.query.node(clause.query), QueryNode::Empty)),
            "disjunction must retain Should(Empty) for the oversized operand: {clauses:?}"
        );

        // Negated oversized operand: the exclusion is vacuous (an oversized
        // token matches nothing), and the parser's all-negative repair
        // inserts the All sibling that preserves complement semantics.
        let negation = parse_untruncated(&parser, &format!("-{}", oversized_atom()));
        let QueryNode::Boolean { clauses, .. } = negation.query.root() else {
            panic!(
                "repaired negation must be a Boolean, got {:?}",
                negation.query
            );
        };
        assert!(
            clauses
                .iter()
                .any(|clause| matches!(negation.query.node(clause.query), QueryNode::All)),
            "negated oversized query must gain the All sibling: {clauses:?}"
        );
        assert!(
            clauses.iter().any(|clause| clause.occur == Occur::MustNot
                && matches!(negation.query.node(clause.query), QueryNode::Empty)),
            "negated oversized operand lowers to MustNot(Empty): {clauses:?}"
        );
    }

    // ==== AST canonicalization (bd-quill-duel-ast-dedup-7hsu) ====

    fn term_clause(occur: Occur, field_id: u16, text: &str) -> BooleanClause {
        BooleanClause::new(
            occur,
            Query::term(Vec::from([QueryField::new(field_id, 1.0)]), text.to_owned()),
        )
    }

    fn range_clause(occur: Occur, field_id: u16, low: i64, high: i64) -> BooleanClause {
        BooleanClause::new(
            occur,
            Query::range(
                field_id,
                Bound::Included(QueryValue::I64(low)),
                Bound::Included(QueryValue::I64(high)),
            ),
        )
    }

    #[test]
    fn arena_append_preserves_all_and_empty_sentinels() {
        let child = Query::boolean(
            Vec::from([
                BooleanClause::new(Occur::Should, Query::all()),
                BooleanClause::new(Occur::Should, Query::empty()),
                term_clause(Occur::Should, 1, "child"),
            ]),
            None,
        );
        let query = Query::boolean(
            Vec::from([
                term_clause(Occur::Should, 1, "root"),
                BooleanClause::new(Occur::Should, child),
            ]),
            Some(BooleanOperator::Or),
        );
        let QueryNode::Boolean { clauses, .. } = query.root() else {
            panic!("outer query stays Boolean")
        };
        let QueryNode::Boolean {
            clauses: child_clauses,
            ..
        } = query.node(clauses[1].query)
        else {
            panic!("nested query stays Boolean")
        };
        assert!(matches!(query.node(child_clauses[0].query), QueryNode::All));
        assert!(matches!(
            query.node(child_clauses[1].query),
            QueryNode::Empty
        ));
    }

    #[test]
    fn canonicalize_dedups_must_not_and_preserves_distinct_exclusions() {
        let mut query = Query::boolean(
            Vec::from([
                term_clause(Occur::MustNot, 1, "alpha"),
                term_clause(Occur::MustNot, 1, "beta"),
                term_clause(Occur::MustNot, 1, "alpha"),
                term_clause(Occur::Must, 1, "gamma"),
            ]),
            None,
        );
        let report = canonicalize_query(&mut query);
        assert_eq!(report.must_not_duplicates_removed, 1);
        let QueryNode::Boolean { clauses, .. } = query.root() else {
            panic!("stays Boolean")
        };
        let must_not_terms: Vec<_> = clauses
            .iter()
            .filter(|clause| clause.occur == Occur::MustNot)
            .filter_map(|clause| match query.node(clause.query) {
                QueryNode::Term { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(must_not_terms, ["alpha", "beta"]);
    }

    #[test]
    fn canonicalize_never_dedups_scoring_clauses_for_oracle_conformance() {
        // THE CAVEAT: (A OR A) scores A twice in the oracle's sum-union, so
        // scoring duplicates MUST survive canonicalization.
        let mut should_query = Query::boolean(
            Vec::from([
                term_clause(Occur::Should, 1, "alpha"),
                term_clause(Occur::Should, 1, "alpha"),
                term_clause(Occur::Should, 1, "alpha"),
            ]),
            Some(BooleanOperator::Or),
        );
        let report = canonicalize_query(&mut should_query);
        assert_eq!(report.must_not_duplicates_removed, 0);
        assert_eq!(report.filter_duplicates_removed, 0);
        let QueryNode::Boolean { clauses, .. } = should_query.root() else {
            panic!("stays Boolean")
        };
        assert_eq!(clauses.len(), 3, "every scoring duplicate is retained");

        // Scoring Must (Term) duplicates are retained for the same reason.
        let mut must_query = Query::boolean(
            Vec::from([
                term_clause(Occur::Must, 1, "alpha"),
                term_clause(Occur::Must, 1, "alpha"),
            ]),
            Some(BooleanOperator::And),
        );
        let _ = canonicalize_query(&mut must_query);
        let QueryNode::Boolean { clauses, .. } = must_query.root() else {
            panic!("stays Boolean")
        };
        assert_eq!(clauses.len(), 2, "scoring Must duplicates are retained");
    }

    #[test]
    fn canonicalize_retains_all_positive_scorers() {
        let child = Query::boolean(
            Vec::from([
                range_clause(Occur::Must, 7, 10, 99),
                term_clause(Occur::Must, 1, "alpha"),
                range_clause(Occur::Must, 7, 10, 99),
                BooleanClause::new(Occur::Must, Query::all()),
                BooleanClause::new(Occur::Must, Query::all()),
            ]),
            None,
        );
        let mut query = Query::boost(child, 2.0);
        let report = canonicalize_query(&mut query);
        assert_eq!(report.filter_duplicates_removed, 0);
        let QueryNode::Boost {
            query: child,
            factor,
        } = query.root()
        else {
            panic!("stays boosted")
        };
        assert_eq!(factor.to_bits(), 2.0_f32.to_bits());
        let QueryNode::Boolean { clauses, .. } = query.node(*child) else {
            panic!("boosted child stays Boolean")
        };
        assert_eq!(clauses.len(), 5);
        assert_eq!(
            clauses
                .iter()
                .filter(|clause| matches!(query.node(clause.query), QueryNode::Range { .. }))
                .count(),
            2,
            "duplicate constant scorers retain both score contributions",
        );
        assert!(
            clauses
                .iter()
                .any(|clause| matches!(query.node(clause.query), QueryNode::Term { text, .. } if text == "alpha"))
        );
        assert_eq!(
            clauses
                .iter()
                .filter(|clause| matches!(query.node(clause.query), QueryNode::All))
                .count(),
            2,
            "ancestor boosts can make duplicate All children score independently",
        );
    }

    #[test]
    fn canonicalize_must_not_key_frames_distinct_string_bounds() {
        let first = Query::range(
            7,
            Bound::Included(QueryValue::Str("L".to_owned())),
            Bound::Included(QueryValue::Str("p\0\u{2}q".to_owned())),
        );
        let second = Query::range(
            7,
            Bound::Included(QueryValue::Str("L\0\u{2}p".to_owned())),
            Bound::Included(QueryValue::Str("q".to_owned())),
        );
        assert_ne!(canonical_sort_key(&first), canonical_sort_key(&second));

        let mut query = Query::boolean(
            Vec::from([
                BooleanClause::new(Occur::Must, Query::all()),
                BooleanClause::new(Occur::MustNot, first),
                BooleanClause::new(Occur::MustNot, second),
            ]),
            None,
        );
        let report = canonicalize_query(&mut query);
        assert_eq!(report.must_not_duplicates_removed, 0);
        let QueryNode::Boolean { clauses, .. } = query.root() else {
            panic!("stays Boolean")
        };
        assert_eq!(clauses.len(), 3);
    }

    #[test]
    fn canonicalize_groups_occurrences_without_reordering_scoring_clauses() {
        let mut query = Query::boolean(
            Vec::from([
                term_clause(Occur::MustNot, 1, "zzz"),
                term_clause(Occur::Must, 9, "beta"),
                BooleanClause::new(
                    Occur::Should,
                    Query::boost(term_clause(Occur::Should, 3, "alpha").query, 16_777_216.0),
                ),
                term_clause(Occur::Must, 1, "alpha"),
                BooleanClause::new(
                    Occur::Should,
                    Query::boost(term_clause(Occur::Should, 3, "gamma").query, 1.0),
                ),
                BooleanClause::new(
                    Occur::Should,
                    Query::boost(term_clause(Occur::Should, 3, "beta").query, 0.5),
                ),
            ]),
            None,
        );
        let report = canonicalize_query(&mut query);
        assert_eq!(report.boolean_levels_sorted, 1);
        let QueryNode::Boolean { clauses, .. } = query.root() else {
            panic!("stays Boolean")
        };
        let occurs: Vec<_> = clauses.iter().map(|clause| clause.occur).collect();
        assert_eq!(
            occurs,
            [
                Occur::Must,
                Occur::Must,
                Occur::Should,
                Occur::Should,
                Occur::Should,
                Occur::MustNot,
            ]
        );
        let should_factors = clauses
            .iter()
            .filter(|clause| clause.occur == Occur::Should)
            .filter_map(|clause| match query.node(clause.query) {
                QueryNode::Boost { factor, .. } => Some(*factor),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            should_factors,
            [16_777_216.0, 1.0, 0.5],
            "score-bearing Should construction order is bit-observable",
        );
    }

    #[test]
    fn canonicalize_recurses_and_is_idempotent() {
        let nested = Query::boolean(
            Vec::from([
                term_clause(Occur::MustNot, 2, "dup"),
                term_clause(Occur::MustNot, 2, "dup"),
                term_clause(Occur::Must, 2, "b"),
                term_clause(Occur::Must, 2, "a"),
            ]),
            None,
        );
        let mut query = Query::boolean(
            Vec::from([
                BooleanClause::new(Occur::Must, nested),
                term_clause(Occur::Must, 1, "outer"),
            ]),
            None,
        );
        let first = canonicalize_query(&mut query);
        assert_eq!(first.must_not_duplicates_removed, 1);
        assert!(first.boolean_levels_sorted >= 1);
        let after_first = query.clone();
        let second = canonicalize_query(&mut query);
        assert_eq!(query, after_first, "idempotent");
        assert_eq!(second.must_not_duplicates_removed, 0);
        assert_eq!(second.filter_duplicates_removed, 0);
        assert_eq!(second.boolean_levels_sorted, 0);
    }

    #[test]
    fn canonicalize_sorts_glob_fields_and_preserves_scoring_expansions() {
        let mut glob = Query::glob(Vec::from([3, 1, 3, 2, 1]), "alp*".to_owned());
        let report = canonicalize_query(&mut glob);
        assert_eq!(report.glob_fields_canonicalized, 1);
        let QueryNode::Glob { field_ids, .. } = glob.root() else {
            panic!("stays Glob")
        };
        assert_eq!(field_ids, &[1, 1, 2, 3, 3]);

        let mut term = Query::term(
            Vec::from([
                QueryField::new(1, 1.0),
                QueryField::new(2, 2.0),
                QueryField::new(1, 1.0),
                QueryField::new(1, 2.0), // same id, different boost: kept
            ]),
            "alpha".to_owned(),
        );
        let report = canonicalize_query(&mut term);
        assert_eq!(report.duplicate_fields_removed, 0);
        let QueryNode::Term { fields, .. } = term.root() else {
            panic!("stays Term")
        };
        assert_eq!(fields.len(), 4);
        assert_eq!(fields[0], QueryField::new(1, 1.0));
        assert_eq!(fields[1], QueryField::new(2, 2.0));
        assert_eq!(fields[2], QueryField::new(1, 1.0));
        assert_eq!(fields[3], QueryField::new(1, 2.0));
    }

    #[test]
    fn canonicalize_leaves_parse_fixtures_exact_when_already_canonical() {
        // A query that is already canonical is byte-stable (no report, no
        // reorder), so differential-pinned parser fixtures never drift.
        let mut query = Query::boolean(
            Vec::from([
                term_clause(Occur::Must, 1, "alpha"),
                term_clause(Occur::Should, 3, "beta"),
            ]),
            Some(BooleanOperator::And),
        );
        let original = query.clone();
        let report = canonicalize_query(&mut query);
        assert_eq!(query, original);
        assert_eq!(report.boolean_levels_sorted, 0);
    }
}
