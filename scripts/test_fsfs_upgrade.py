"""Failure controls for the published-binary migration runner."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import check_fsfs_upgrade as upgrade


class UpgradeTests(unittest.TestCase):
    def test_v1_and_v2_use_distinct_exact_pointer_frames(self):
        generation = "g-" + "a" * 32 + "-" + "b" * 8 + "-" + "0" * 16
        digest, activation = "a" * 64, "b" * 64
        v1 = f"FSFS-COMPLETE-GENERATION-v1\n{generation}\n{digest}\n"
        v2 = f"FSFS-COMPLETE-GENERATION-v2\n{generation}\n{digest}\n{activation}\n"
        self.assertEqual(upgrade.decode_pointer(v1.encode()), (generation, digest, None))
        self.assertEqual(upgrade.decode_pointer(v2.encode()), (generation, digest, activation))
        for raw in (v1.rstrip(), v2.rstrip(), v1 + activation + "\n", v1.replace("v1", "v2"),
                    v2.replace(activation, "x" * 64), v2.replace(generation, "../store"),
                    v1.replace(digest, "f"), v1.replace("\n", "\r\n")):
            with self.subTest(raw=raw), self.assertRaisesRegex(upgrade.Failure, "current_pointer"):
                upgrade.decode_pointer(raw.encode())

    def fixture(self, row):
        store = Path(tempfile.mkdtemp(prefix="fsfs-snapshot-"))
        generation = "g-" + "a" * 32 + "-" + "b" * 8 + "-" + "0" * 16
        root = store / "generations" / generation
        files = []
        for tier in ("vector", "lexical"):
            (root / tier).mkdir(parents=True)
            upgrade.write(root / tier / "index_manifest.json", [{"file_key": "doc"}])
        for name in ("vector/index.fsvi", "vector/quality.fsvi", "lexical/segment.fslx"):
            with (root / name).open("xb") as stream:
                stream.write(b"fixture")
        for path in sorted(root.glob("*/*")):
            data = path.read_bytes()
            files.append(dict(path=path.relative_to(root).as_posix(), bytes=len(data),
                              sha256=hashlib.sha256(data).hexdigest()))
        if row is not None:
            receipt = root / "FSFS-REUSE.json"
            upgrade.write(receipt, dict(checkpoint=dict(files={"doc": row})))
            data = receipt.read_bytes()
            files.append(dict(path=receipt.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        bundle = root / "FSFS-BUNDLE.json"
        upgrade.write(bundle, dict(generation=generation, files=files))
        digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
        pointer = store / "FSFS-CURRENT"
        frame = f"FSFS-COMPLETE-GENERATION-v1\n{generation}\n{digest}\n".encode()
        with pointer.open("xb") as stream:
            stream.write(frame)
        return store, pointer, bundle, frame, digest

    def test_snapshot_rejects_pointer_drift_during_membership_check(self):
        sources = {"doc": hashlib.sha256(b"source bytes").hexdigest()}
        store, pointer, bundle, frame, digest = self.fixture(
            dict(content_hash_hex=sources["doc"], lexical_indexed=True, semantic_indexed=True))
        self.assertEqual(upgrade.snapshot(store, sources)["pointer"], hashlib.sha256(frame).hexdigest())

        # Exercise drift deterministically between selection and receipt, without a sleep.
        class ChangingMembers(dict):
            def __iter__(self):
                with pointer.open("ab") as stream:
                    stream.write(b"changed")
                yield "doc"

        with self.assertRaisesRegex(upgrade.Failure, "current_pointer_changed"):
            upgrade.snapshot(store, ChangingMembers(sources))

        # Valid JSON with identical meaning must still match the attested bytes.
        with bundle.open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(upgrade.Failure, "manifest_digest"):
            upgrade.read(bundle, expected=digest, mismatch="manifest_digest")

    def test_matching_manifests_cannot_hide_stale_or_partial_source_bytes(self):
        digest = hashlib.sha256(b"current").hexdigest()
        row = dict(content_hash_hex=digest, lexical_indexed=True, semantic_indexed=True)
        for invalid, reason in [
            (None, "missing_source_evidence"),
            (dict(row, content_hash_hex=hashlib.sha256(b"old").hexdigest()), "index_source_mismatch"),
            (dict(row, lexical_indexed=False), "incomplete_index"),
            (dict(row, semantic_indexed=False), "incomplete_index"),
        ]:
            with self.subTest(row=invalid):
                store, *_ = self.fixture(invalid)
                with self.assertRaisesRegex(upgrade.Failure, reason):
                    upgrade.snapshot(store, {"doc": digest})

    def test_published_generation_has_to_match_the_index_command(self):
        index = dict(generation_id="new", manifest_sha256="abc", vector_generation=dict(id="potion"))
        state = dict(generation="new", manifest="abc", embedder_id="potion", executable_sha256="candidate")
        upgrade.validate_publication(index, state, "candidate")
        for change, reason in [
            (dict(generation="old"), "wrong_publication"),
            (dict(manifest="other"), "wrong_publication"),
            (dict(executable_sha256="old"), "wrong_index_producer"),
            (dict(embedder_id="hash"), "wrong_index_embedder"),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(upgrade.Failure, reason):
                upgrade.validate_publication(index, state | change, "candidate")

    def test_catalog_detects_wrong_digest_even_with_an_intact_preview(self):
        documents = {"base.md": "café"}
        digest = hashlib.sha256(b"caf\xc3\xa9").hexdigest().upper()
        rows = {"base.md": ["café", digest]}
        upgrade.validate_catalog(rows, documents)
        for invalid in [{}, rows | {"foreign.md": rows["base.md"]},
                        {"base.md": ["café", "0" * 64]}, {"base.md": ["other", digest]}]:
            with self.subTest(rows=invalid), self.assertRaisesRegex(upgrade.Failure, "catalog_"):
                upgrade.validate_catalog(invalid, documents)

    def test_refined_label_requires_the_expected_models_and_live_lexical_scores(self):
        query = "fruit salad recipe"
        sources = {"fruit.md": hashlib.sha256(b"fruit").hexdigest()}
        hit = dict(path="fruit.md", quality=dict(raw_score=0.23, weight=1.0))
        blend = dict(fast_embedder="fast", quality_embedder="all-MiniLM-L6-v2", hits=[hit])
        returned = dict(path="fruit.md", rank=1, score=0.03, lexical_rank=0)
        result = dict(phase="refined", query=query, returned_hits=1, hits=[returned],
                      semantic_blend=blend, vector_generation_id="fast",
                      index_freshness=dict(degraded=False), lexical_scores={"fruit.md": 1.2})
        args = query, sources, "fast", "all-minilm-l6-v2"
        self.assertEqual(upgrade.checked_hits(result, *args), ["fruit.md"])
        for change, reason in [
            (dict(phase="initial"), "no_refinement"),
            (dict(quality_timeout={}), "no_refinement"),
            (dict(skip_reason="quality_disabled"), "no_refinement"),
            (dict(returned_hits=True), "unexpected_hits"),
            (dict(hits=[None]), "unexpected_hits"),
            (dict(hits=[dict(returned, rank=True)]), "invalid_hit_rank"),
            (dict(hits=[dict(returned, rank=0)]), "invalid_hit_rank"),
            (dict(hits=[dict(returned, score=None)]), "invalid_hit_score"),
            (dict(hits=[dict(returned, score=True)]), "invalid_hit_score"),
            (dict(hits=[dict(returned, score=float("inf"))]), "invalid_hit_score"),
            (dict(hits=[dict(returned, lexical_rank=False)]), "invalid_lexical_rank"),
            (dict(hits=[dict(returned, lexical_rank=None)]), "missing_lexical_scores"),
            (dict(semantic_blend=None), "wrong_search_embedder"),
            (dict(semantic_blend=dict(blend, quality_embedder=1)), "wrong_search_embedder"),
            (dict(semantic_blend=dict(blend, quality_embedder="hash")), "wrong_search_embedder"),
            (dict(semantic_blend=dict(blend, hits=[])), "missing_semantic_hits"),
            (dict(semantic_blend=dict(blend, hits=[dict(hit, path="other.md")])), "missing_semantic_hits"),
            (dict(semantic_blend=dict(blend, hits=[dict(hit, quality=None)])), "missing_quality_scores"),
            (dict(semantic_blend=dict(blend, hits=[dict(hit, quality=dict(raw_score=1, weight=0))])),
             "missing_quality_scores"),
            (dict(vector_generation_id="other"), "wrong_search_embedder"),
            (dict(index_freshness=dict(degraded=True)), "degraded_index"),
            (dict(lexical_scores={}), "missing_lexical_scores"),
            (dict(lexical_scores={"fruit.md": True}), "missing_lexical_scores"),
            (dict(lexical_scores={"other.md": 2}), "missing_lexical_scores"),
            (dict(lexical_scores={"fruit.md": float("inf")}), "missing_lexical_scores"),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(upgrade.Failure, reason):
                upgrade.checked_hits(result | change, *args)

    def test_grade_the_declared_order_and_bind_lexical_scores_to_returned_hits(self):
        query = "BM25 ranking"
        first = dict(path="ranking.md", rank=1, score=0.015)
        second = dict(path="search.md", rank=2, score=0.032, lexical_rank=0)
        blend = dict(fast_embedder="fast", quality_embedder="quality", hits=[
            dict(path=row["path"], quality=dict(raw_score=0.5, weight=1.0))
            for row in (first, second)
        ])
        result = dict(phase="refined", query=query, returned_hits=2, hits=[first, second],
                      semantic_blend=blend, vector_generation_id="fast",
                      index_freshness=dict(degraded=False), lexical_scores={"search.md": 1.0})
        args = query, upgrade.DOCUMENTS, "fast", "quality"
        self.assertEqual(upgrade.checked_hits(result, *args), ["ranking.md", "search.md"])
        for hits, reason in [
            ([second, first], "invalid_hit_rank"),
            ([first, dict(second, rank=1)], "invalid_hit_rank"),
            ([first, dict(second, path="ranking.md")], "unexpected_hits"),
        ]:
            with self.subTest(hits=hits), self.assertRaisesRegex(upgrade.Failure, reason):
                upgrade.checked_hits(dict(result, hits=hits), *args)
        with self.assertRaisesRegex(upgrade.Failure, "missing_lexical_scores"):
            upgrade.checked_hits(dict(result, lexical_scores={"ranking.md": 1.0}), *args)

    def test_output_under_soak_is_rejected_before_any_write(self):
        root = Path(tempfile.mkdtemp(prefix="fsfs-source-"))
        corpus = root / "corpus"
        corpus.mkdir()
        alias = root / "alias"
        alias.symlink_to(corpus, target_is_directory=True)
        for source in (corpus, alias):
            result = subprocess.run([sys.executable, "-B", upgrade.__file__, "--version", "1.13.1",
                                     "--releases", root, "--models", root, "--out", source / "output",
                                     "--soak", corpus], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(result.stderr.strip(), "output_inside_corpus")
            self.assertEqual(list(corpus.iterdir()), [])

    def test_graded_result_order(self):
        query = "BM25 ranking"
        ideal = ["ranking.md", "search.md", "fruit.md"]
        self.assertEqual(upgrade.ndcg(query, ideal), 1.0)
        self.assertAlmostEqual(upgrade.ndcg(query, ["fruit.md", "ranking.md", "search.md"]),
                               (7 / 1.584962500721156 + 0.5) / (7 + 1 / 1.584962500721156))
        for invalid in ([], ["fruit.md"], ["search.md", "search.md"]):
            with self.subTest(paths=invalid), self.assertRaises(upgrade.Failure):
                upgrade.ndcg(query, invalid)

    def test_strict_absolute_quality_boundary(self):
        for left, right in [(0.29, 0.28), (0.28, 0.29), (1.0, 0.98), (0.0, 0.01)]:
            with self.subTest(left=left, right=right), self.assertRaisesRegex(
                    upgrade.Failure, "quality_regression"):
                upgrade.check_quality(left, right)
        upgrade.check_quality(0.28, 0.28999)

    def steps(self):
        names = ["baseline", "open", "upgrade", "restart1", "restart2", "rollback"]
        return [dict(step=name, started_ns=i, version="1.0.0" if name in ("baseline", "rollback") else "1.0.1",
                     state={"manifest": "prior" if name in ("baseline", "open") else "candidate"},
                     hits={query: list(judgments) for query, judgments in upgrade.JUDGMENTS.items()},
                     warnings=["config.unknown_key.warning"]) for i, name in enumerate(names)]

    def test_independent_steps_may_observe_unchanged_bytes(self):
        steps = self.steps()
        upgrade.validate_steps(steps, True)
        relabelled = steps[:4] + [dict(steps[3], step="restart2"), steps[5]]
        for invalid in (steps[:-1], steps[:4] + [steps[3], steps[5]], steps + steps[-1:], relabelled):
            with self.subTest(steps=invalid), self.assertRaisesRegex(upgrade.Failure, "receipt"):
                upgrade.validate_steps(invalid, True)

    def test_rollback_and_restart_drift(self):
        for key, value, reason in [("version", "1.0.1", "wrong_step_version"),
                                   ("state", {"manifest": "changed"}, "artifacts"),
                                   ("warnings", [], "warning_drift")]:
            steps = self.steps()
            steps[-1][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(upgrade.Failure, reason):
                upgrade.validate_steps(steps, True)
        steps = self.steps()
        steps[3]["hits"]["BM25 ranking"].reverse()
        with self.assertRaisesRegex(upgrade.Failure, "quality_regression"):
            upgrade.validate_steps(steps, True)
        steps = self.steps()
        steps[1]["hits"]["fruit salad recipe"].append("unrelated.md")
        with self.assertRaisesRegex(upgrade.Failure, "identity_drift"):
            upgrade.validate_steps(steps, True)

    def test_soak_is_mandatory_and_both_budgets_apply(self):
        limit = dict(corpus_bytes=2**31, seconds=1800, peak_bytes=2**33)
        upgrade.check_soak(limit)
        for bad in (None, dict(limit, corpus_bytes=2**31 - 1), dict(limit, seconds=1800.01),
                    dict(limit, peak_bytes=2**33 + 1), dict(limit, peak_bytes=0),
                    dict(limit, peak_bytes=True), dict(limit, seconds=True)):
            with self.subTest(metrics=bad), self.assertRaises(upgrade.Failure):
                upgrade.check_soak(bad)

    def test_failed_soak_keeps_measured_size_without_inventing_an_upgrade(self):
        root = Path(tempfile.mkdtemp(prefix="fsfs-soak-"))
        source = root / "source"
        source.mkdir()
        (source / "tiny.md").write_bytes(b"too small")
        with self.assertRaisesRegex(upgrade.Failure, "undersized_soak"):
            upgrade.matrix(root / "soak", root, {}, "old", "new", False, source)
        metrics = upgrade.read(root / "migration_soak_metrics.json")
        self.assertEqual(metrics, dict(corpus_bytes=9, index_runs={}))
        with self.assertRaisesRegex(upgrade.Failure, "soak_budget_exceeded"):
            upgrade.check_soak(metrics)

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("time") and shutil.which("timeout"),
                         "the published Linux runner requires GNU time and timeout")
    def test_failed_index_keeps_exit_status_and_measured_usage(self):
        root = Path(tempfile.mkdtemp(prefix="fsfs-index-failure-"))
        runs = {}
        with self.assertRaisesRegex(upgrade.Failure, r"baseline\.index\.exit_1"):
            upgrade.observe(root, root, {}, root, "false", "old", "baseline",
                            build=True, index_runs=runs)
        self.assertEqual(set(runs), {"baseline"})
        measured = runs["baseline"]
        self.assertEqual(measured["exit_code"], 1)
        self.assertGreater(measured["seconds"], 0)
        rss = (root / "baseline" / "index.rss").read_text()
        self.assertEqual(measured["peak_bytes"], int(rss) * 1024)
        self.assertFalse((root / "baseline" / "observation.json").exists())


if __name__ == "__main__":
    unittest.main()
