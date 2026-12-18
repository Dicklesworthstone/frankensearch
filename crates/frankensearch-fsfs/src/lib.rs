//! fsfs scaffold crate.
//!
//! This crate establishes the standalone fsfs binary surface with explicit
//! separation between reusable runtime/config logic and UX adapters.

// Raised for the trait solver: proving Send for the nested async blocks in
// runtime.rs overflows the default limit on newer rustc.
#![recursion_limit = "512"]
#![deny(unsafe_code)] // deny (not forbid) so concurrency/lifecycle can #[allow] for kill(2)

pub mod adapters;
pub mod agent_ergonomics;
pub mod alien_recommendations;
pub mod asupersync_cx;
pub mod bead_self_doc;
pub mod catalog;
pub mod cli_e2e;
pub mod code_structure_sidecar;
pub mod concurrency;
pub mod config;
pub mod control_plane;
pub mod control_plane_error;
pub mod crate_registry;
pub mod degradation_advisor;
pub mod determinism;
pub mod evidence;
pub mod expected_loss;
pub mod explainability_screen;
pub mod explanation_payload;
pub mod file_classification;
pub mod generation_store;
pub mod high_cost_artifact;
pub mod incremental_change;
mod index_root_discovery;
pub mod interaction_matrix;
pub mod interaction_primitives;
pub mod lexical_pipeline;
#[path = "publication_admission.rs"]
pub mod lifecycle;
pub mod migration_compat;
pub mod mount_info;
pub mod orchestration;
pub mod output_schema;
pub mod packaging;
pub mod pressure;
pub mod pressure_profile_contract;
pub mod pressure_sensing;
pub mod privacy;
pub mod profiling;
pub mod progressive_quality_gate;
pub mod provenance;
pub mod query_execution;
pub mod query_expansion;
pub mod query_latency_optimization;
pub mod query_planning;
pub mod ranking_priors;
pub mod redaction;
pub mod repro;
pub mod root_discovery;
pub mod runtime {
    mod authority_append;
    pub(crate) mod authority_delete;
    mod authority_diagnostics;
    mod authority_fast_completion;
    mod authority_model_migration;
    mod authority_quality_completion;
    pub(crate) mod authority_recovery;
    mod authority_rollback;
    mod authority_search;
    pub mod deferred_quality;
    pub mod retained_batch;
    pub(crate) mod storage_admission;
    include!("runtime_retained_generation.rs");
    include!("runtime/recovery.rs");
}
pub mod shutdown;
pub mod slo_anomaly;
pub mod snippet_provenance;
pub mod stream_protocol;
pub mod telemetry;
pub mod telemetry_transport;
pub mod tracing_setup;
pub mod watcher;

pub use adapters::cli::{
    CliCommand, CliInput, CommandSource, CompletionShell, ConfigAction, OutputFormat,
    detect_auto_mode, exit_code, parse_cli_args, resolve_output_format,
};
pub use adapters::format_emitter::{
    emit_envelope, emit_envelope_string, emit_stream_frame, emit_stream_frame_string,
    meta_for_format, verify_json_toon_parity,
};
pub use adapters::tui::{
    ContextRetentionPolicy, ContextRetentionRule, FsfsScreen, FsfsTuiShellModel,
    TuiAdapterSettings, TuiKeyBindingScope, TuiKeyBindingSpec, TuiKeymapModel,
    TuiModelValidationError, TuiNavigationModel, TuiPaletteActionSpec, TuiPaletteCategory,
    TuiPaletteModel,
};
pub use agent_ergonomics::{
    CompactEnvelope, CompactError, CompactHit, CompactLevel, CompactRerank, CompactSearchResponse,
    QUERY_TEMPLATE_VERSION, QueryTemplate, RESULT_ID_PREFIX, ResultIdEntry, ResultIdRegistry,
    TemplateParam, TemplateStep, builtin_templates, compactify, parse_result_id, result_id,
};
pub use catalog::{
    CATALOG_SCHEMA_VERSION, CHANGELOG_REPLAY_BATCH_SQL, CLEANUP_TOMBSTONES_SQL, CatalogChangeKind,
    CatalogIngestionClass, CatalogPipelineStatus, DIRTY_CATALOG_LOOKUP_SQL, INDEX_CATALOG_CLEANUP,
    INDEX_CATALOG_CONTENT_HASH, INDEX_CATALOG_DIRTY_LOOKUP, INDEX_CATALOG_REVISIONS,
    INDEX_CHANGELOG_FILE_REVISION, INDEX_CHANGELOG_PENDING_APPLY, INDEX_CHANGELOG_REPLAY,
    ReplayDecision, bootstrap_catalog_schema, classify_replay_sequence, cleanup_tombstones,
    cleanup_tombstones_for_path, current_catalog_schema_version,
};
pub use cli_e2e::{
    CLI_E2E_REASON_FILESYSTEM_BINARY_BLOB_SKIPPED, CLI_E2E_REASON_FILESYSTEM_GIANT_LOG_SKIPPED,
    CLI_E2E_REASON_FILESYSTEM_MOUNT_BOUNDARY, CLI_E2E_REASON_FILESYSTEM_PERMISSION_DENIED,
    CLI_E2E_REASON_FILESYSTEM_SYMLINK_LOOP, CLI_E2E_REASON_SCENARIO_DEGRADE,
    CLI_E2E_REASON_SCENARIO_PASS, CLI_E2E_REASON_SCENARIO_START, CLI_E2E_SCHEMA_VERSION,
    CliE2eArtifactBundle, CliE2eRunConfig, CliE2eScenario, CliE2eScenarioKind,
    build_cli_e2e_filesystem_chaos_bundles, build_default_cli_e2e_bundles,
    default_cli_e2e_filesystem_chaos_scenarios, default_cli_e2e_scenarios,
    replay_command_for_scenario,
};
pub use code_structure_sidecar::{
    CODE_STRUCTURE_SIDECAR_SCHEMA_VERSION, CODE_STRUCTURE_TIE_BREAK_CONTRACT,
    CodeStructureDocument, CodeStructureLanguage, CodeStructureMatchEvidence,
    CodeStructureMatchedSignal, CodeStructureRankedCandidate, CodeStructureSidecar,
    CodeStructureSidecarConfig, CodeStructureSignal, CodeStructureSignalKind,
    DEFAULT_CODE_STRUCTURE_MAX_BOOST, DEFAULT_CODE_STRUCTURE_WEIGHT, detect_language,
    extract_code_structure_signals,
};
pub use concurrency::{
    AccessMode, ContentionMetrics, ContentionPolicy, ContentionSnapshot, LockLevel, LockOrderGuard,
    LockSentinel, PipelineStageAccess, ResourceId, ResourceToken, pipeline_access_matrix,
    read_sentinel, remove_sentinel, try_acquire_sentinel, write_sentinel,
};
pub use config::{
    CliOverrides, ConfigDiagnosticSeverity, ConfigEffectiveSnapshot, ConfigLoadResult,
    ConfigLoadedEvent, ConfigSource, ConfigSourcesUsed, ConfigWarning, Density, DiscoveryConfig,
    FsfsConfig, IndexingConfig, MountPolicyEntry, PRESSURE_PROFILE_VERSION,
    PROFILE_PRECEDENCE_CHAIN, PathExpansion, PressureConfig, PressureProfile,
    PressureProfileEffectiveSettings, PressureProfileField, PressureProfileOverrideDecision,
    PressureProfileOverridePolicy, PressureProfileResolution, PressureProfileResolutionDiagnostics,
    PrivacyConfig, ProfileOverrideSource, ProfileSchedulerMode, SearchConfig, StorageConfig,
    TextSelectionMode, TuiConfig, TuiTheme, default_config_file_path,
    default_project_config_file_path, default_user_config_file_path, emit_config_loaded,
    load_from_layered_sources, load_from_sources, load_from_str,
};
pub use degradation_advisor::{
    AdviceOutputSurface, DEGRADATION_ADVICE_SCHEMA_VERSION, DegradationAdvice,
    DegradationAdviceInput, DegradationAdviceSeverity, DegradationFailureKind,
    DegradationNextAction, advice_for_search_error, advice_for_zero_signal, classify_search_error,
    recovery_plan_for_readiness, recovery_plan_for_search_error, recovery_plan_for_zero_signal,
    semantic_readiness_for_failure, semantic_readiness_for_search_error,
    semantic_readiness_for_zero_signal, synthetic_degradation_advice_fixture,
};
pub use evidence::{
    ALL_FSFS_REASON_CODES, FsfsEventFamily, FsfsEvidenceEvent, FsfsReasonCode, ScopeDecision,
    ScopeDecisionKind, TraceLink, ValidationResult, ValidationViolation, is_valid_fsfs_reason_code,
    validate_event,
};
pub use explainability_screen::{
    ComponentRow, ConfidenceBadge, EXPLAINABILITY_SCREEN_SCHEMA_VERSION, ExplainabilityLevel,
    ExplainabilityScreenState, FusionRow, PolicyDecisionCard, RankMovementRow, RankingDecisionCard,
    TraceNode, build_policy_card, build_ranking_card,
};
pub use explanation_payload::{
    EXPLANATION_PAYLOAD_SCHEMA_VERSION, FsfsExplanationPayload, FusionContext,
    PolicyDecisionExplanation, PolicyDomain, RankMovementSnapshot, RankingExplanation,
    ScoreComponentBreakdown, ScoreComponentSource, TuiExplanationPanel,
};
pub use file_classification::{
    ChecksumMismatchAction, ConfidenceSignals, CorruptPartialPolicy, DetectedType,
    DownstreamSignals, EncodingDetector, EncodingPolicy,
    ErrorClass as FileClassificationErrorClass, FILE_CLASSIFICATION_CONTRACT_KIND,
    FILE_CLASSIFICATION_CORRUPT_EVENT_KIND, FILE_CLASSIFICATION_DECISION_KIND,
    FILE_CLASSIFICATION_SCHEMA_VERSION, FileClassificationContractDefinition,
    FileClassificationCorruptEvent, FileClassificationDecision, FileClassificationInput,
    IngestAction, IntegrityState, NormalizationPolicy, SniffFeatures, SniffHeuristics,
    TruncatedAction, UnknownEncodingAction,
};
pub use interaction_primitives::{
    CyclicFilter, INTERACTION_PRIMITIVES_SCHEMA_VERSION, InteractionBudget, InteractionCycleTiming,
    InteractionSnapshot, LatencyPhase, LayoutConstraint, LayoutDirection, PanelDescriptor,
    PanelFocusState, PanelRole, PhaseTiming, RenderTier, ScreenAction, ScreenLayout,
    VirtualizedListState, canonical_layout, fnv1a_64,
};
pub use lexical_pipeline::{
    InMemoryLexicalBackend, InMemoryLexicalEntry, LexicalAction, LexicalBatchStats, LexicalChunk,
    LexicalChunkPolicy, LexicalIndexBackend, LexicalMutation, LexicalMutationKind,
    LexicalPerformanceTargets, LexicalPipeline, LexicalToken, ParallelIngestTerminal,
    QuillLexicalBackend, QuillObservedUpsert, QuillResumeStats, QuillScaleoutRoute,
    QuillScaleoutWitness, TARGET_INCREMENTAL_P95_LATENCY_MS, TARGET_INCREMENTAL_UPDATES_PER_SECOND,
    TARGET_INITIAL_DOCS_PER_SECOND, tokenize_lexical,
};
pub use lifecycle::{
    DaemonPhase, DaemonStatus, DiskBudgetAction, DiskBudgetPolicy, DiskBudgetSnapshot,
    DiskBudgetStage, HealthStatus, INDEX_FOOTPRINT_ADVISOR_CONTRACT_KIND,
    INDEX_FOOTPRINT_ADVISOR_POLICY_VERSION, INDEX_FOOTPRINT_ADVISOR_REPORT_KIND,
    INDEX_FOOTPRINT_ADVISOR_SCHEMA_VERSION, IndexFootprintAdvisorAction,
    IndexFootprintAdvisorContractDefinition, IndexFootprintAdvisorPolicy,
    IndexFootprintAdvisorReport, IndexFootprintAdvisorRisk, IndexFootprintAdvisorSummary,
    IndexFootprintDomain, IndexFootprintDomainFootprint, IndexFootprintRecommendation,
    IndexFootprintScenario, LifecycleTracker, LimitViolation, PidFile, PidFileContents,
    ResourceLimits, ResourceUsage, SubsystemHealth, SubsystemId, WatchdogConfig,
    index_footprint_advisor_contract_definition, index_footprint_advisor_fragmented_fixture,
    index_footprint_advisor_oversized_fixture, index_footprint_advisor_small_fixture,
};
pub use mount_info::{
    ChangeDetectionStrategy, ErrorClass, FsCategory, MountEntry, MountOverride, MountPolicy,
    MountTable, ProbeResult, classify_fstype, classify_io_error, parse_proc_mounts, probe_mount,
    read_system_mounts,
};
pub use orchestration::{
    BackpressureMode, LaneBudget, OrchestrationPhase, OrchestrationState, QueuePolicy,
    QueuePushResult, ResumeToken, SchedulerMode, SchedulerPolicy, StartupBootstrapPlan, WorkItem,
    WorkKind,
};
pub use output_schema::{
    ALL_OUTPUT_ERROR_CODES, ALL_OUTPUT_WARNING_CODES, CompatibilityMode, ENVELOPE_FIELDS,
    FieldDescriptor, FieldPresence, OUTPUT_SCHEMA_MIN_SUPPORTED, OUTPUT_SCHEMA_VERSION,
    OutputEnvelope, OutputError, OutputErrorCode, OutputMeta, OutputWarning, OutputWarningCode,
    decode_envelope_toon, encode_envelope_toon, error_code_for, exit_code_for,
    is_version_compatible, output_error_from, validate_envelope,
};
pub use pressure::{
    HostPressureCollector, PressureController, PressureControllerConfig, PressureSignal,
    PressureSnapshot, PressureState, PressureTransition, ProcIoCounters, ResourceAdmissionDecision,
    ResourceAdmissionMode, ResourceBackpressure, ResourceLane, ResourcePressureGovernor,
    ResourcePressureGovernorConfig, ResourcePressureInput,
};
pub use pressure_profile_contract::{
    ContractSchedulerMode, DEFAULT_PRECEDENCE_ORDER, DriftProtection,
    KIND_CONTRACT_DEFINITION as PRESSURE_PROFILE_KIND_CONTRACT,
    KIND_PROFILE_RESOLUTION as PRESSURE_PROFILE_KIND_RESOLUTION, MigrationPolicy,
    OverrideDecision as ContractOverrideDecision, OverridePolicy as ContractOverridePolicy,
    OverrideSource as ContractOverrideSource, PRECEDENCE_CLI_OVERRIDE, PRECEDENCE_CONFIG_OVERRIDE,
    PRECEDENCE_ENV_OVERRIDE, PRECEDENCE_HARD_SAFETY_GUARDS, PRECEDENCE_PROFILE_DEFAULT,
    PressureProfileResolution as ContractPressureProfileResolution,
    PressureProfilesContractDefinition, ProfileConfig as ContractProfileConfig,
    ProfileField as ContractProfileField, ProfileId as ContractProfileId,
    ProfileSet as ContractProfileSet, REASON_OVERRIDE_APPLIED_CLI, REASON_OVERRIDE_APPLIED_CONFIG,
    REASON_OVERRIDE_APPLIED_ENV, REASON_OVERRIDE_REJECTED_INVALID, REASON_OVERRIDE_REJECTED_LOCKED,
    REASON_PROFILE_RESOLUTION_CONFLICT, REASON_PROFILE_RESOLUTION_OK, REASON_SAFETY_CLAMP_PREFIX,
    ResolutionDiagnostics as ContractResolutionDiagnostics, SafetyClamp as ContractSafetyClamp,
};
pub use pressure_sensing::{
    ControlState, HostSampler, PressureSample, PressureSensor,
    PressureThresholds as SensingThresholds, SmoothedReadings, ThresholdPair,
};
pub use privacy::{
    CORPUS_PRIVACY_PREFLIGHT_CONTRACT_KIND, CORPUS_PRIVACY_PREFLIGHT_REDACTION_PROFILE,
    CORPUS_PRIVACY_PREFLIGHT_REPORT_KIND, CORPUS_PRIVACY_PREFLIGHT_SCHEMA_VERSION,
    CorpusPreflightDecision, CorpusPreflightEvidence, CorpusPreflightFileDecision,
    CorpusPreflightOverride, CorpusPreflightRedactionAction, CorpusPreflightRule,
    CorpusPreflightSignal, CorpusPreflightSummary, CorpusPrivacyPreflightContractDefinition,
    CorpusPrivacyPreflightReport, CorpusPrivacyPreflightViolation, PathPolicies, RedactedArtifact,
    RedactionConfig, ScopeDefaults, ScopePrivacyContractDefinition, ScopeScanDecision,
    TelemetryEmissionRules, ThreatModel, corpus_privacy_preflight_contract_definition,
    corpus_privacy_preflight_override_fixture, corpus_privacy_preflight_report_fixture,
};
pub use profiling::{
    CRAWL_INGEST_OPT_TRACK_SCHEMA_VERSION, CorpusProfileSnapshot, CrawlIngestHotspot,
    CrawlIngestOptimizationTrack, CrawlIngestStage, HostProfileSnapshot, ITERATION_REASON_ACCEPTED,
    ITERATION_REASON_MULTI_CHANGE, ITERATION_REASON_NO_CHANGE, IsomorphismProofChecklistItem,
    IterationValidation, LeverSnapshot, MODEL_CACHE_DIAGNOSTICS_CONTRACT_KIND,
    MODEL_CACHE_DIAGNOSTICS_REPORT_KIND, MODEL_CACHE_DIAGNOSTICS_SCHEMA_VERSION,
    ModelCacheAdviceSeverity, ModelCacheArtifactIdentity, ModelCacheDiagnosticRule,
    ModelCacheDiagnosticsContractDefinition, ModelCacheDiagnosticsReport, ModelCacheDownloadStatus,
    ModelCacheFallbackPath, ModelCacheOperatorAdvice, ModelCacheState, ModelCacheWarmupDiagnostics,
    OPPORTUNITY_MATRIX_SCHEMA_VERSION, OneLeverIterationProtocol, OpportunityCandidate,
    OpportunityMatrix, PROFILING_WORKFLOW_SCHEMA_VERSION, ProfileArtifact, ProfileKind,
    ProfileStep, ProfileWorkflow, RankedOpportunity, RecommendedTwoTierConfig, RollbackGuardrail,
    SELF_CALIBRATING_PROFILE_SCHEMA_VERSION, SearchProfileMeasurements,
    SelfCalibratingProfileArtifact, SelfCalibratingProfileArtifactKind,
    SelfCalibratingProfileInput, SelfCalibratingProfileReport, crawl_ingest_opportunity_matrix,
    crawl_ingest_optimization_track, model_cache_cold_diagnostics_fixture,
    model_cache_diagnostics_contract_definition, model_cache_missing_offline_diagnostics_fixture,
    model_cache_warm_diagnostics_fixture,
};
pub use progressive_quality_gate::{
    ArtifactKind, FeatureLane, FeatureLaneGate, GateArtifact, GateFinding, GateStatus, GateSummary,
    GateVerdict, LexicalFallbackGate, MetricKind, OrderingGate, PROGRESSIVE_RELEASE_GATE_KIND,
    PROGRESSIVE_RELEASE_GATE_MATRIX_VERSION, PROGRESSIVE_RELEASE_GATE_SCHEMA_VERSION,
    PhaseContractGate, PhaseKind, QualityEnvelopeGate, ReleaseGateInput, ReleaseGatePack,
    default_release_gate_input,
};
pub use query_execution::{
    CancellationAction, CancellationDirective, CancellationPoint, DegradationOverride,
    DegradationStatus, DegradationTransition, DegradedRetrievalMode, FusedCandidate, FusionPolicy,
    LexicalCandidate, QueryExecutionOrchestrator, QueryExecutionPlan, RankingPriorSignals,
    RankingPriorTuning, RankingPriorWeights, RetrievalStage, SemanticCandidate, StagePlan,
};
pub use query_expansion::{
    ExpandedQuery, ExpansionResult, ExpansionStrategy, LlmBackend, expand_query,
};
pub use query_latency_optimization::{
    CorrectnessAssertion, CorrectnessProofKind, LatencyDecomposition, OptimizationMechanism,
    PhaseObservation, QUERY_LATENCY_OPT_SCHEMA_VERSION, QueryOptimizationLever, QueryPhase,
    VerificationProtocol, VerificationResult, query_path_lever_catalog,
    query_path_opportunity_matrix,
};
pub use query_planning::{
    DEFAULT_LOW_CONFIDENCE_THRESHOLD_PER_MILLE, QUERY_PLAN_METAMORPHIC_CONTRACT_KIND,
    QUERY_PLAN_METAMORPHIC_FAILURE_KIND, QUERY_PLAN_METAMORPHIC_GENERATOR_VERSION,
    QUERY_PLAN_METAMORPHIC_REPORT_KIND, QUERY_PLAN_METAMORPHIC_SCHEMA_VERSION, QueryBudgetProfile,
    QueryFallbackPath, QueryIntentClass, QueryIntentDecision, QueryPlanFailureFixturePolicy,
    QueryPlanGeneratorFamily, QueryPlanGeneratorSpec, QueryPlanInvariant, QueryPlanInvariantResult,
    QueryPlanInvariantSpec, QueryPlanInvariantStatus, QueryPlanMetamorphicCaseResult,
    QueryPlanMetamorphicContractDefinition, QueryPlanMetamorphicReport,
    QueryPlanMetamorphicSummary, QueryPlanMinimizedFailureFixture, QueryPlanObservedDecision,
    QueryPlanner, QueryPlannerConfig, RetrievalBudget, query_plan_metamorphic_contract_definition,
    query_plan_metamorphic_minimized_failure_fixture, query_plan_metamorphic_report_fixture,
};
pub use ranking_priors::{
    ALL_PRIOR_FAMILIES, DEFAULT_MAX_PRIOR_BOOST, DEFAULT_PATH_PROXIMITY_RADIUS,
    DEFAULT_RECENCY_HALF_LIFE_DAYS, DocumentPriorMetadata, MIN_PRIOR_MULTIPLIER,
    PRIOR_CONFIG_SCHEMA_VERSION, PRIOR_TIE_BREAK_CONTRACT, PriorApplicationResult, PriorApplier,
    PriorEvidence, PriorFamily, PriorFamilyConfig, QueryPriorContext, RankingPriorConfig,
    path_proximity_multiplier, project_affinity_multiplier, recency_multiplier,
    shared_prefix_depth,
};
pub use redaction::{
    ArtifactRetention, ArtifactType, DataClass, HARD_DENY_PATH_PATTERNS, MaskSeed, OutputSurface,
    REDACTION_POLICY_VERSION, RedactionPolicy, RedactionResult, RedactionTransform, TransformRule,
    classify_path, default_artifact_retention, default_rule_matrix, deterministic_hash,
    deterministic_mask, deterministic_truncate, is_hard_deny_path,
};
pub use repro::{
    ArtifactEntry, AttestationSignature, BuildProvenance, CaptureReason,
    DEGRADED_INCIDENT_SUITE_CONTRACT_KIND, DEGRADED_INCIDENT_SUITE_KIND,
    DEGRADED_INCIDENT_SUITE_SCHEMA_VERSION, DegradedIncidentExpectedOutcome,
    DegradedIncidentExpectedOutput, DegradedIncidentInjection, DegradedIncidentKind,
    DegradedIncidentLogSpec, DegradedIncidentNetworkPolicy, DegradedIncidentScenario,
    DegradedIncidentSuite, DegradedIncidentSuiteContractDefinition,
    DegradedIncidentSuiteContractKind, DegradedIncidentSuiteKindMarker, DegradedIncidentSuiteMode,
    EnvEntry, EnvSnapshot, FrameSeqRange, IndexChecksum, IndexChecksums, ModelManifest,
    ModelSnapshot, OPERATOR_WORKFLOW_PLAYBACK_REPLAY_COMMAND,
    OPERATOR_WORKFLOW_PLAYBACK_SCHEMA_VERSION, OperatorWorkflowKind,
    OperatorWorkflowPlaybackFixture, OperatorWorkflowPlaybackSuite, OperatorWorkflowReplayInput,
    OperatorWorkflowSnapshot, PACK_FILES, PROVENANCE_ATTESTATION_FILENAME, ProvenanceAttestation,
    ProvenanceStartupCheck, REPLAY_BUNDLE_CONTRACT_KIND, REPLAY_BUNDLE_MANIFEST_KIND,
    REPLAY_BUNDLE_SCHEMA_VERSION, REPRO_SCHEMA_VERSION, ReplayBundleArtifactManifest,
    ReplayBundleArtifactRef, ReplayBundleCommand, ReplayBundleContractDefinition,
    ReplayBundleContractKind, ReplayBundleEnvironment, ReplayBundleExpectedPhaseOutcome,
    ReplayBundleFixtureRef, ReplayBundleManifest, ReplayBundleManifestKind,
    ReplayBundleOutcomeStatus, ReplayBundlePhase, ReplayBundleScenarioKind,
    ReplayBundleSchemaVersion1, ReplayClientSurface, ReplayEntrypoint, ReplayMeta, ReplayMode,
    ReproInstance, ReproManifest, RetentionPolicy, RetentionTier, RuntimeProvenance,
    StartupVerificationAction, StartupVerificationAlert, StartupVerificationOutcome,
    StartupVerificationPolicy, StartupVerificationReport, StartupVerificationStatus,
    VerificationSeverity, degraded_incident_full_suite, degraded_incident_smoke_suite,
    degraded_incident_suite_contract_definition, files_for_tier, operator_workflow_playback_suite,
    should_capture_env, should_redact_env,
};
pub use runtime::{
    FsfsRuntime, InterfaceMode, VersionCheckCache, is_cache_valid, maybe_print_update_notice,
    read_version_cache, refresh_version_cache, spawn_version_cache_refresh, version_cache_path,
    write_version_cache,
};
pub use shutdown::{FORCE_EXIT_WINDOW, ShutdownCoordinator, ShutdownReason, ShutdownState};
pub use stream_protocol::{
    STREAM_PROTOCOL_VERSION, STREAM_SCHEMA_VERSION, StreamEvent, StreamEventKind,
    StreamExplainEvent, StreamFailureCategory, StreamFrame, StreamProgressEvent, StreamRerankScore,
    StreamResultEvent, StreamRetryDirective, StreamStartedEvent, StreamTerminalEvent,
    StreamTerminalStatus, StreamWarningEvent, TOON_STREAM_RECORD_SEPARATOR,
    TOON_STREAM_RECORD_SEPARATOR_BYTE, decode_stream_frame_ndjson, decode_stream_frame_toon,
    encode_stream_frame_ndjson, encode_stream_frame_toon, failure_category_for_error,
    is_retryable_error, retry_backoff_ms, terminal_event_completed, terminal_event_from_error,
    terminal_event_from_output_error, validate_stream_frame,
};
pub use tracing_setup::{
    LogFilterResolution, LogFilterSource, Verbosity, current_unicode_environment, init_subscriber,
    resolve_log_filter,
};
pub use watcher::{
    CatchupEvents, DEFAULT_BATCH_SIZE, DEFAULT_DEBOUNCE_MS, FileSnapshot, FsWatcher,
    NoopWatchIngestPipeline, WatchBatchOutcome, WatchEvent, WatchEventKind, WatchIngestFuture,
    WatchIngestOp, WatchIngestPipeline, WatcherExecutionPolicy, WatcherStats,
};
