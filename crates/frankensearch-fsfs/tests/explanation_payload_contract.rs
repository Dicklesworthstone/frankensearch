use frankensearch_core::{
    ExplainedSource, ExplanationPhase, HitExplanation, RankMovement, ScoreComponent,
};
use frankensearch_fsfs::query_execution::{
    DegradationOverride, DegradationStatus, DegradationTransition,
};
use frankensearch_fsfs::{
    CompatibilityMode, DegradationAdvice, DegradationAdviceInput, DegradationFailureKind,
    DegradedRetrievalMode, FsfsExplanationPayload, OutputEnvelope, OutputMeta,
    PolicyDecisionExplanation, PolicyDomain, RankingExplanation, TraceLink, validate_envelope,
};

fn assert_explanation_wire_rejects_drift(
    schema: &jsonschema::Validator,
    envelope: &serde_json::Value,
) {
    for (pointer, replacement) in [
        ("/data/policy_decisions/0/decision", serde_json::json!(true)),
        (
            "/data/policy_decisions/0/domain",
            serde_json::json!("other"),
        ),
        (
            "/data/policy_decisions/0/confidence_per_mille",
            serde_json::json!(1001),
        ),
        (
            "/data/ranking/components/0/terms/0/doc_freq",
            serde_json::json!(-1),
        ),
        ("/data/ranking/fusion/rrf/k", serde_json::json!("60")),
    ] {
        let mut bad = envelope.clone();
        *bad.pointer_mut(pointer).unwrap() = replacement;
        assert!(!schema.is_valid(&bad), "accepted invalid {pointer}");
    }
    let mut missing = envelope.clone();
    missing["data"]["ranking"]
        .as_object_mut()
        .unwrap()
        .remove("components");
    assert!(!schema.is_valid(&missing));
    let mut unknown = envelope.clone();
    unknown["data"]["ranking"]["fusion"]["bonus"] = serde_json::json!(42);
    assert!(!schema.is_valid(&unknown));
}

fn lexical_corpus(dir: &std::path::Path) {
    use std::fs;

    fs::create_dir(dir.join("corpus")).unwrap();
    fs::write(
        dir.join("corpus/retry.md"),
        "Recover a dropped connection with bounded exponential backoff and retry attempts.",
    )
    .unwrap();
    fs::write(
        dir.join("corpus/bread.md"),
        "Knead the dough and wait for it to rise.",
    )
    .unwrap();
    fs::write(
        dir.join("fsfs.toml"),
        "[pressure]\ndegradation_override = \"force_lexical_only\"\n[storage]\ndisk_budget_bytes = 33554432\n",
    )
    .unwrap();
}

#[test]
fn explanation_wire_retains_the_actual_lexical_plan_on_cli_and_stream() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    lexical_corpus(dir);
    let run = |args: &[&str]| {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_fsfs"))
            .current_dir(dir)
            .env_clear()
            .env("HOME", dir)
            .env("USERPROFILE", dir)
            .args(args)
            .args([
                "--index-dir",
                "./index",
                "--config",
                "./fsfs.toml",
                "--offline",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?} {output:?}");
        String::from_utf8(output.stdout).unwrap()
    };
    let parse = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
    let schema = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../schemas/fsfs-explanation-wire-v2.schema.json");
    let validator =
        jsonschema::draft202012::new(&parse(&std::fs::read_to_string(schema).unwrap())).unwrap();
    run(&["index", "./corpus", "--format", "json"]);
    let page = parse(&run(&[
        "search",
        "retry",
        "--limit",
        "1",
        "--no-daemon",
        "--explain",
        "--format",
        "json",
    ]));
    let envelope = parse(&run(&["explain", "R0", "--format", "json"]));
    validator.validate(&envelope).unwrap();
    let data = &envelope["data"];
    validator.validate(data).unwrap();
    assert_eq!(data["ranking"], page["data"]["explanations"]["retry.md"]);
    let decision = &data["policy_decisions"][0];
    assert_eq!(decision["decision"], "lexical_only");
    assert_eq!(decision["reason_code"], "query.execution.mode.lexical_only");
    assert_eq!(decision["metadata"]["skip_reason"], "lexical_only");
    assert_eq!(decision["metadata"]["quality_enabled"], "false");
    assert_eq!(
        decision["reason_code"],
        page["data"]["execution_plan"]["reason_code"]
    );
    assert_eq!(data["ranking"]["rank_movement"], serde_json::Value::Null);
    assert!(
        data["ranking"]["fusion"]["rrf"]["lexical"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert_eq!(
        data["ranking"]["components"][0]["terms"][0]["term"],
        "retry"
    );
    assert_explanation_wire_rejects_drift(&validator, &envelope);
    for format in ["table", "toon"] {
        let text = run(&["explain", "R0", "--format", format]);
        assert!(
            text.contains(decision["reason_code"].as_str().unwrap()),
            "{text}"
        );
        assert!(text.contains("lexical_only"), "{text}");
    }
    let stream = run(&[
        "search",
        "retry",
        "--limit",
        "1",
        "--no-daemon",
        "--explain",
        "--stream",
        "--format",
        "jsonl",
    ]);
    let frames: Vec<_> = stream.lines().map(parse).collect();
    let explained: Vec<_> = frames.iter().filter(|f| f["event"] == "explain").collect();
    assert_eq!(explained.len(), 1);
    validator.validate(explained[0]).unwrap();
    assert_eq!(explained[0]["payload"]["explanation"], *data);
    assert_eq!(frames.last().unwrap()["payload"]["status"], "completed");
}

fn assert_golden_json<T: serde::Serialize>(name: &str, value: &T) {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let golden_path = dir.join(format!("{name}.golden.json"));
    let actual = serde_json::to_string_pretty(value).expect("serialize golden json");

    if std::env::var("UPDATE_GOLDENS").is_ok() {
        std::fs::create_dir_all(&dir).expect("create golden directory");
        std::fs::write(&golden_path, actual.as_bytes()).expect("write golden file");
        return;
    }

    let expected = std::fs::read_to_string(&golden_path).unwrap_or_else(|_| {
        panic!(
            "Golden file not found: {}\nSet UPDATE_GOLDENS=1 to create it.",
            golden_path.display()
        );
    });

    let actual_trimmed = actual.trim_end_matches(['\n', '\r']);
    let expected_trimmed = expected.trim_end_matches(['\n', '\r']);

    if actual_trimmed != expected_trimmed {
        let actual_path = golden_path.with_extension("actual.json");
        std::fs::write(&actual_path, actual_trimmed.as_bytes()).expect("write actual file");
        panic!(
            "GOLDEN MISMATCH: {name}\nexpected: {}\nactual: {}",
            golden_path.display(),
            actual_path.display()
        );
    }
}

fn sample_ranking() -> RankingExplanation {
    let explanation = HitExplanation {
        final_score: 0.812,
        phase: ExplanationPhase::Refined,
        rank_movement: Some(RankMovement {
            initial_rank: 5,
            refined_rank: 2,
            delta: -3,
            reason: "quality model promoted result".to_owned(),
        }),
        components: vec![ScoreComponent {
            source: ExplainedSource::SemanticQuality {
                embedder: "all-MiniLM-L6-v2".to_owned(),
                cosine_sim: 0.92,
            },
            raw_score: 0.92,
            normalized_score: 0.87,
            rrf_contribution: 0.014,
            weight: 0.7,
        }],
    };

    RankingExplanation::from_hit_explanation("doc-42", &explanation, "query.explain.attached", 950)
}

#[test]
fn explanation_payload_validates_inside_output_envelope() {
    let transition = DegradationTransition {
        from: DegradedRetrievalMode::EmbedDeferred,
        to: DegradedRetrievalMode::LexicalOnly,
        changed: true,
        reason_code: "degrade.transition.lexical_only",
        status: DegradationStatus {
            banner: "Degraded mode",
            controls_hint: "override:auto|normal",
        },
        override_mode: DegradationOverride::Auto,
    };
    let payload = FsfsExplanationPayload::new("rust async search", sample_ranking())
        .with_trace(TraceLink::root(
            "01JABCDEF00000000000000000",
            "01JABCDEF00000000000000001",
        ))
        .with_policy_decision(PolicyDecisionExplanation::from(&transition));

    let envelope = OutputEnvelope::success(
        payload,
        OutputMeta::new("explain", "json").with_request_id("01JABCDEF00000000000000002"),
        "2026-02-14T00:00:00Z",
    );
    let validation = validate_envelope(&envelope, CompatibilityMode::Strict);
    assert!(
        validation.valid,
        "envelope must satisfy strict output contract"
    );

    assert_golden_json("explanation_payload_envelope_v1", &envelope);

    let encoded = serde_json::to_string(&envelope).expect("serialize output envelope");
    let decoded: serde_json::Value =
        serde_json::from_str(&encoded).expect("deserialize output envelope");
    assert_eq!(decoded["meta"]["command"].as_str(), Some("explain"));
    assert_eq!(
        decoded["data"]["schema_version"].as_str(),
        Some("fsfs.explanation.payload.v1")
    );
    assert_eq!(
        decoded["data"]["policy_decisions"][0]["reason_code"].as_str(),
        Some("degrade.transition.lexical_only")
    );
    assert_eq!(
        decoded["data"]["policy_decisions"][0]["metadata"]["manual_intervention"].as_str(),
        Some("false")
    );
    assert_eq!(
        decoded["data"]["policy_decisions"][0]["metadata"]["transition_context"].as_str(),
        Some("pressure_escalation")
    );
    assert!(
        decoded["data"]["policy_decisions"][0]["metadata"]["override_guardrail"]
            .as_str()
            .is_some_and(|text| text.contains("metadata-only and pause"))
    );
}

#[test]
fn explanation_payload_toon_and_tui_use_stable_labels() {
    let payload = FsfsExplanationPayload::new("hybrid ranking", sample_ranking())
        .with_policy_decision(PolicyDecisionExplanation {
            domain: PolicyDomain::QueryExecution,
            decision: "normal".to_owned(),
            reason_code: "query.execution.normal".to_owned(),
            confidence_per_mille: 910,
            summary: "normal execution plan".to_owned(),
            metadata: std::collections::BTreeMap::new(),
        });

    assert_golden_json("explanation_payload_tui_and_toon_v1", &payload);

    let toon = payload.to_toon();
    assert!(toon.contains("phase=refined"));
    assert!(toon.contains("source=semantic_quality"));
    assert!(toon.contains("domain=query_execution"));

    let panel = payload.to_tui_panel();
    assert_eq!(panel.title, "Explainability");
    assert!(
        panel
            .lines
            .iter()
            .any(|line| line.contains("query_execution"))
    );
}

#[test]
fn explanation_payload_includes_degradation_advice_in_json_toon_and_tui()
-> Result<(), Box<dyn std::error::Error>> {
    let advice = DegradationAdvice::from_input(DegradationAdviceInput {
        failure: DegradationFailureKind::Timeout,
        query: "hybrid ranking",
        index_dir: Some(std::path::Path::new("/tmp/fsfs-index")),
        original_error: None,
        replay_command: Some(
            "fsfs search --index-dir /tmp/fsfs-index --format json -- hybrid ranking",
        ),
    });
    let payload = FsfsExplanationPayload::new("hybrid ranking", sample_ranking())
        .with_degradation_advice(advice);

    let json = payload.to_cli_json()?;
    assert!(json.contains("degrade.advice.timeout"));
    assert!(json.contains("next_actions"));
    assert!(json.contains("replay_command"));

    let toon = payload.to_toon();
    assert!(toon.contains("advice: failure=Timeout"));
    assert!(toon.contains("degrade.advice.timeout"));
    assert!(toon.contains("next_action: order=1"));

    let panel = payload.to_tui_panel();
    assert!(
        panel
            .lines
            .iter()
            .any(|line| line.contains("degrade.advice.timeout"))
    );
    Ok(())
}
