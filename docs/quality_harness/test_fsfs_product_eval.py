"""Protocol controls for both fsfs product evaluators, independent of model availability."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

import fsfs_beir_product_eval as product
import fsfs_code_product_eval as code_product


def page(phase, *paths, **extra):
    return dict(phase=phase, query="private query", hits=[dict(path=p) for p in paths],
                returned_hits=len(paths), **extra)


def reply(*payloads):
    return dict(ok=True, mode="full", query="private query", payloads=list(payloads))


def applied_head():
    return dict(status="applied", reason_code="query.stage.rerank.applied", reranked_hits=1,
                candidate_budget=30, model="cross-encoder",
                scores=[dict(rank=1, path="winner", score=0.9, original_rank=2)])


class Protocol(unittest.TestCase):
    def setUp(self):
        self.initial = page("initial", "winner")
        self.empty = page("refined")
        self.request = dict(query="private query", mode="full", limit=10, rerank=False)

    def observe(self, obj):
        return product.observe(obj, self.request, str)

    def test_empty_refined_has_zero_credit(self):
        runs, outcome, detail = self.observe(reply(self.initial, self.empty))
        self.assertEqual(outcome, "refined")
        self.assertEqual(detail["hits"], [1, 0])
        self.assertEqual(product.ndcg(runs["refined"], {"winner": 1}), 0)
        self.assertEqual(product.ndcg(runs["initial"], {"winner": 1}), 1)

    def test_absent_failed_and_error_are_distinct(self):
        self.assertEqual(self.observe(reply(self.initial))[1], "initial")
        failed = page("refinement_failed", "winner", quality_timeout={"budget_ms": 50})
        runs, outcome, detail = self.observe(reply(self.initial, failed))
        self.assertEqual((outcome, detail["reason"]), ("refinement_failed", "quality_timeout"))
        self.assertNotIn("refined", runs)
        error = dict(reply(), ok=False, error=dict(code="embedder_unavailable", message="private"))
        self.assertEqual(self.observe(error), ({}, "error", {"reason": "embedder_unavailable"}))

    def test_order_identity_and_payload_integrity(self):
        good = reply(self.initial, self.empty)
        for bad in (reply(), reply(self.empty), reply(self.initial, self.initial),
                    reply(self.empty, self.initial), reply(self.initial, self.empty, self.empty),
                    dict(good, query="wrong"), dict(good, mode="fast_only"),
                    dict(good, request_id="other"), dict(good, ok=1),
                    reply(dict(self.initial, query="wrong")), reply(dict(self.initial, hits=None)),
                    reply(dict(self.initial, returned_hits=3)), reply(page("initial", "x", "x")),
                    reply(page("initial", *map(str, range(11)))),
                    reply(self.initial, dict(self.empty, skip_reason="quality_timeout"))):
            with self.subTest(bad=bad), self.assertRaises(product.InvalidRun):
                self.observe(bad)

    def test_raw_envelope_and_normalized_payloads_are_both_exact(self):
        for raw, normalized in (
                ("Input from  mental care", "Input from mental care"),
                ('find  "two  words"  here', 'find "two  words" here'),
                ("can't  quit  'two  words'", "can't quit 'two  words'"),
                (r'field:  "a\"  b"  x\  z', r'field:  "a\"  b" x\  z'),
                ("score:>=  7   IN  [one  two]", "score:>=  7 IN  [one  two]"),
                ("α\t\x80β\u3000γ", "α β γ"),
                ("🦊" * 4095 + " tail", "🦊" * 4095),
                ("🦊" * 4096 + "x", "🦊" * 4096)):
            self.request["query"] = raw
            first = dict(self.initial, query=normalized)
            last = dict(self.empty, query=normalized)
            good = dict(reply(first, last), query=raw)
            with self.subTest(query=raw[:30]):
                self.assertEqual(self.observe(good)[1], "refined")
                for bad in (dict(good, query=normalized),
                            dict(good, payloads=[dict(first, query=raw), last]),
                            dict(good, payloads=[first, dict(last, query=raw)]),
                            dict(good, payloads=[dict(first, query=normalized + " ")])):
                    with self.assertRaises(product.InvalidRun):
                        self.observe(bad)

    def test_lexical_control_never_accepts_a_second_phase(self):
        self.request["mode"] = "lexical_only"
        control = dict(reply(self.initial), mode="lexical_only")
        self.assertEqual(self.observe(control)[1], "lexical")
        with self.assertRaises(product.InvalidRun):
            self.observe(dict(control, payloads=[self.initial, self.empty]))

    def test_rerank_requires_positive_application(self):
        applied = applied_head()
        good = reply(self.initial, page("refined", "winner", rerank=applied))
        with self.assertRaises(product.InvalidRun):
            self.observe(good)
        self.request["rerank"] = True
        self.assertTrue(self.observe(good)[2]["rerank_applied"])
        skipped = page("refined", "winner", rerank=dict(status="skipped", reason_code="timeout"))
        self.assertEqual(self.observe(reply(self.initial, skipped))[1], "rerank_skipped")
        self.assertEqual(self.observe(reply(self.initial, self.empty))[1], "rerank_skipped")
        applied["reranked_hits"] = 0
        with self.assertRaises(product.InvalidRun):
            self.observe(good)

    def test_rerank_evidence_must_describe_the_returned_head(self):
        self.request["rerank"] = True
        stage = applied_head()
        row = stage["scores"][0]
        for change in ({"reranked_hits": 2}, {"candidate_budget": 0}, {"model": ""},
                       {"scores": []}, {"scores": [dict(row, path="another")]},
                       {"scores": [dict(row, score=float("nan"))]},
                       {"scores": [dict(row, original_rank=0)]},
                       {"scores": [dict(row, original_rank=31)]},
                       {"scores": [dict(row, original_rank=True)]},
                       {"scores": [dict(row, rank=True)]}):
            with self.subTest(change=change), self.assertRaises(product.InvalidRun):
                self.observe(reply(self.initial, page("refined", "winner", rerank=stage | change)))
        with self.assertRaises(product.InvalidRun):
            self.observe(reply(dict(self.initial, rerank=stage), self.empty))
        stage["scores"].append(dict(rank=2, path="runner-up", score=0.7, original_rank=1))
        stage["reranked_hits"] = 2
        self.assertEqual(self.observe(reply(self.initial, page("refined", "winner", rerank=stage)))[1],
                         "refined")
        # The second candidate lies outside the returned page, but it still
        # cannot have a higher score than the alleged winner.
        inverted = [row, dict(stage["scores"][1], score=0.95)]
        with self.assertRaisesRegex(product.InvalidRun, "invalid_rerank_evidence"):
            self.observe(reply(self.initial, page("refined", "winner",
                                                  rerank=dict(stage, scores=inverted))))
        stage["scores"][1]["original_rank"] = 2
        with self.assertRaisesRegex(product.InvalidRun, "invalid_rerank_evidence"):
            self.observe(reply(self.initial, page("refined", "winner", rerank=stage)))

    def test_pre_rerank_control_uses_the_same_request_and_requires_all_ranks(self):
        stage = applied_head()
        payload = page("refined", "winner", rerank=stage)
        self.assertIsNone(product.original_page(payload, str))
        stage["scores"].append(dict(rank=2, path="other", score=0.4, original_rank=1))
        stage["reranked_hits"] = 2
        self.assertEqual(product.original_page(payload, str), ["other"])
        with self.assertRaisesRegex(product.InvalidRun, "invalid_document_ids"):
            product.original_page(payload, lambda _: "collision")

        warmup = "warm up the cross-encoder"
        warm = dict(reply(dict(self.initial, query=warmup), dict(payload, query=warmup)), query=warmup)
        rows = iter([warm, reply(self.initial, page("refined", "ordinary")), reply(self.initial, payload)])
        evidence = io.StringIO()
        with contextlib.redirect_stderr(evidence):
            runs, failed = product.collect(SimpleNamespace(ask=lambda _: (next(rows), 0.1)),
                                           {"q": "private query"}, ["q"], {"q": {"winner": 1}},
                                           str, "arm", ["full", "rerank"], 10, False)
        self.assertFalse(failed)
        self.assertEqual(runs, {"refined": [["ordinary"]], "pre_rerank": [["other"]],
                                "reranked": [["winner"]]})
        measured = json.loads(evidence.getvalue().splitlines()[2])
        self.assertEqual(measured["pre_rerank_grades"], [0])
        self.assertEqual(measured["pre_rerank_sha256"], product.fingerprint(["other"]))
        self.assertEqual(measured["grades"]["refined"], [1])
        self.assertNotIn("other", evidence.getvalue())

    def test_pairing_and_depth(self):
        with self.assertRaises(ValueError):
            product.bootstrap([1], [])
        for left, right in (([1], []), ([], []), ([0], [1, 0]), ([1, 0], [0])):
            with self.assertRaisesRegex(product.InvalidRun, "unpaired_scores"):
                product.compare("mismatch", left, right)
        with self.assertRaises(product.InvalidRun):
            product.evaluate(None, {"x": "a"}, ["x", "x"], {"x": {"y": 1}}, str)
        with self.assertRaises(product.InvalidRun):
            product.report("test", [], ["q"], {"q": {"winner": 1}}, 100)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            product.report("test", [["winner"]], ["q"], {"q": {"winner": 1}}, 10)
            product.compare("control", [1], [0])
        self.assertIn("R@10 ", out.getvalue())
        self.assertNotIn("R@100", out.getvalue())
        self.assertNotIn("significant", out.getvalue())

    def test_invalid_judgments_are_rejected_before_serving(self):
        for relevant in (["x", "x"], "x", [""], [], [None]):
            row = dict(id="q1", query="private query", relevant=relevant)
            reader, writer = os.pipe()
            with os.fdopen(writer, "w") as stream:
                print(json.dumps(row), file=stream)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as exit_code:
                    product.run(SimpleNamespace(command="ablate"), lambda: code_product.load(reader), str)
            self.assertEqual(exit_code.exception.code, 2)
            self.assertEqual(out.getvalue(), "")
            self.assertEqual(json.loads(err.getvalue())["verdict"], "invalid")
            self.assertNotIn("private query", err.getvalue())

    def test_materialize_confines_ids_and_refuses_overwrites_without_leaking_paths(self):
        root = Path(tempfile.mkdtemp(prefix="fsfs-corpus-"))
        out = root / "documents"
        for i, (doc, reason) in enumerate([
            ({"_id": "sample", "text": "first"}, None),
            ({"_id": "sample", "text": "changed"}, "document_already_exists"),
            ({"_id": "../outside", "text": "rejected"}, "invalid_corpus_id"),
            ({"_id": "broken", "text": 3}, "invalid_corpus_document"),
        ]):
            dataset = root / str(i)
            dataset.mkdir()
            (dataset / "corpus.jsonl").write_text(json.dumps(doc) + "\n")
            result = subprocess.run(
                [sys.executable, "-B", product.__file__, "materialize",
                 "--dataset", dataset, "--out", out],
                text=True, capture_output=True, timeout=10, check=False,
            )
            if reason:
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(json.loads(result.stderr), {"verdict": "invalid", "reason": reason})
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((out / "sample.txt").read_text(), "first\n")
        self.assertFalse((root / "outside.txt").exists())
        self.assertFalse((out / "broken.txt").exists())

    def test_missing_corpus_documents_do_not_disappear_from_the_denominator(self):
        root = Path(tempfile.mkdtemp(prefix="beir-coverage-"))
        (root / "qrels").mkdir()
        (root / "queries.jsonl").write_text("".join(
            json.dumps(dict(_id=q, text="private query")) + "\n" for q in ("a", "b", "c")))
        (root / "qrels/test.tsv").write_text(
            "query-id\tcorpus-id\tscore\na\tpresent\t1\nb\tabsent\t1\n"
            "c\tpresent\t1\nc\tabsent\t2\n")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            original = product.load(root)
            (root / "corpus.jsonl").write_text('{"_id":"present","text":"private body"}\n')
            checked = product.load(root)
        self.assertEqual(checked, original)
        self.assertEqual(checked[1], ["a", "b", "c"])
        self.assertEqual(checked[2]["c"]["absent"], 2)
        unchecked, coverage = map(json.loads, err.getvalue().splitlines())
        self.assertEqual(unchecked["corpus_coverage"], "unverified")
        self.assertEqual(coverage, dict(
            corpus_coverage="checked", documents=1, judged_queries=3, missing_documents=1,
            affected_queries=2, unreachable_queries=1,
            affected_query_ids=[product.fingerprint(q) for q in ("b", "c")]))

    def test_code_commands_refuse_existing_outputs_before_resolving_the_revision(self):
        existing = Path(tempfile.mkdtemp(prefix="existing-code-"))
        marker = existing / "source.rs"
        marker.write_text("keep this text")
        for command, output in ((code_product.materialize, existing), (code_product.build, marker)):
            with self.subTest(command=command.__name__), self.assertRaises(FileExistsError):
                command(SimpleNamespace(rev="invalid..revision", out=output))
        self.assertEqual(list(existing.iterdir()), [marker])
        self.assertEqual(marker.read_text(), "keep this text")

    def test_source_identity_uses_the_materialized_bytes_and_rejects_duplicate_ids(self):
        root = Path(tempfile.mkdtemp(prefix="fsfs-source-"))
        doc = json.dumps(dict(_id="work.7", title="  title", text="  å\n"))
        (root / "corpus.jsonl").write_text(doc + "\n")
        tree = root / "documents"
        with contextlib.redirect_stdout(io.StringIO()):
            product.materialize(SimpleNamespace(dataset=root, out=tree))
        expected = {"work.7.txt": product.digest(tree / "work.7.txt")}
        self.assertEqual(product.beir_sources(root), expected)
        with (root / "corpus.jsonl").open("a") as handle:
            handle.write(doc + "\n")
        with self.assertRaisesRegex(product.InvalidRun, "duplicate_corpus_id"):
            product.beir_sources(root)

    def test_code_source_requires_every_judged_file_and_ignores_only_blank_files(self):
        tree = Path(tempfile.mkdtemp(prefix="fsfs-code-tree-"))
        (tree / "main.rs").write_text("fn main() {}\n")
        (tree / "other.rs").write_text("fn other() {}\n")
        (tree / "blank.rs").write_text("\n")
        actual = code_product.code_sources(tree, {"q": {"main.rs": 1}})
        self.assertEqual(set(actual), {"main.rs", "other.rs"})
        for name in ("blank.rs", "missing.rs"):
            with self.assertRaisesRegex(product.InvalidRun, "missing_judged_source"):
                code_product.code_sources(tree, {"q": {name: 1}})

    def test_returned_paths_must_belong_to_the_verified_index(self):
        identify = product.checked_ids({"work.7.txt": "digest"}, lambda p: Path(p).stem)
        self.assertEqual(identify("work.7.txt"), "work.7")
        for foreign in ("../work.7.txt", "nested/work.7.txt", "/tmp/work.7.txt", "work.7.md"):
            with self.assertRaisesRegex(product.InvalidRun, "foreign_result"):
                identify(foreign)

    def test_missing_score_bounds_keep_zeros_and_all_missing(self):
        with self.assertRaisesRegex(product.InvalidRun, "empty_exposure"):
            product.exposure([])
        self.assertEqual(product.exposure([None, None])["ndcg10_bounds"], [0, 1])
        self.assertEqual(product.exposure([1, None])["ndcg10_bounds"], [0.5, 1])
        self.assertEqual(product.exposure([1, 0])["ndcg10_bounds"], [0.5, 0.5])

    def test_mixed_delivery_retains_denominator_and_redacts_text(self):
        rows = iter([reply(self.initial), reply(self.initial, self.empty),
                     dict(reply(), ok=False, error={"code": "unavailable"})])
        recorded = SimpleNamespace(ask=lambda _: (next(rows), 0.1))
        ids = ["a", "b", "c"]
        qrels = {q: {"winner": 2, "unseen": 3} for q in ids}
        evidence = io.StringIO()
        with contextlib.redirect_stderr(evidence):
            runs, failed = product.collect(recorded, dict.fromkeys(ids, "private query"),
                                           ids, qrels, str, "arm", ["full"], 100, True)
        self.assertTrue(failed)
        self.assertEqual(runs, {"delivered_full": [["winner"], [], []]})
        self.assertNotIn("private query", evidence.getvalue())
        self.assertNotIn("winner", evidence.getvalue())
        initial, empty, error, summary = map(json.loads, evidence.getvalue().splitlines())
        self.assertEqual(initial["ideal_grades"], [3, 2])
        self.assertEqual(initial["grades"], {"initial": [2]})
        self.assertEqual(empty["grades"], {"initial": [2], "refined": []})
        self.assertEqual(empty["ranking_sha256"]["refined"], product.fingerprint([]))
        self.assertEqual(error["grades"], {})
        self.assertEqual(summary["counts"], {"initial": 1, "refined": 1, "error": 1})
        self.assertEqual(summary["expected"], 3)
        self.assertEqual(summary["requested"], dict(observed=1, missing=2, ndcg10_bounds=[0, 2 / 3]))
        self.assertAlmostEqual(summary["delivered_ndcg10"], (3 / (7 + 3 / math.log2(3))) / 3)

    def test_invalid_warmup_cannot_be_hidden_by_a_good_measurement(self):
        applied = applied_head()
        measured = reply(self.initial, page("refined", "winner", rerank=applied))
        warmup = "warm up the cross-encoder"
        rows = iter([dict(reply(dict(self.initial, query=warmup)), query=warmup), measured])
        recorded = SimpleNamespace(ask=lambda _: (next(rows), 0.1))
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            runs, failed = product.collect(recorded, {"q": "private query"}, ["q"], {"q": {"winner": 1}}, str,
                                           "arm", ["rerank"], 10, False)
        self.assertTrue(failed)
        self.assertEqual(runs, {"reranked": [["winner"]]})

    def test_unresponsive_process_has_a_deadline_and_is_reaped(self):
        adapter = product.Serve.__new__(product.Serve)
        adapter.proc = subprocess.Popen(
            [sys.executable, "-B", "-c",
             "import sys; print('{\"ok\":true,\"event\":\"ready\"}',flush=True); sys.stdin.read()"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        adapter.ready = False
        adapter.timeout = 0.5
        start = time.monotonic()
        with self.assertRaisesRegex(product.InvalidRun, "response_timeout"), adapter:
            adapter.ask(self.request)
        self.assertTrue(adapter.ready)
        self.assertEqual(adapter.proc.returncode, 0)
        self.assertLess(time.monotonic() - start, 5)

    def test_pipe_timeout_truncation_size_and_duplicates(self):
        for data, reason in ((None, "response_timeout"), (b'{}', "truncated_reply"),
                             (b'!\n', "bad_json"), (b'{}\n{}\n', "extra_reply"),
                             (b'x' * 17, "oversized_reply")):
            with self.subTest(reason=reason):
                r, w = os.pipe()
                with os.fdopen(r, "rb") as reader, os.fdopen(w, "wb") as writer:
                    if data is not None:
                        writer.write(data)
                        writer.close()
                    adapter = product.Serve.__new__(product.Serve)
                    adapter.proc = SimpleNamespace(stdout=reader)
                    adapter.max_frame = 16
                    with self.assertRaisesRegex(product.InvalidRun, reason):
                        adapter.frame(product.time.monotonic() + 0.1)


@unittest.skipUnless(os.environ.get("FSFS_EVAL_BINARY"), "requires an offline fsfs model cache")
class InstalledProduct(unittest.TestCase):
    """One synthetic judgment tests accounting only. Keep the raw frames for independent review."""

    def invoke(self, name, argv, *, expected=0, stdin="", missing=False):
        env = dict(self.env)
        if missing:
            env["FRANKENSEARCH_MODEL_DIR"] = str(self.root / "empty")
        start = time.monotonic()
        result = subprocess.run(argv, input=stdin, text=True, capture_output=True,
                                cwd=self.root, env=env, timeout=180)
        elapsed = time.monotonic() - start
        (self.root / (name + ".out")).write_text(result.stdout)
        (self.root / (name + ".err")).write_text(result.stderr)
        with (self.root / "runs.jsonl").open("a") as log:
            print(json.dumps(dict(case=name, exit=result.returncode, seconds=elapsed,
                                  stdout=product.fingerprint(result.stdout),
                                  stderr=product.fingerprint(result.stderr))), file=log)
        self.assertEqual(result.returncode, expected, name)
        return result

    def check_results(self, name, result, case, command, phases, frames, requests):
        records = [json.loads(line) for line in result.stderr.splitlines()]
        arms = [r for r in records if "requests" in r]
        self.assertEqual(len(arms), 2 if command == "compare" else 1)
        for arm in arms:
            self.assertEqual(arm["verified_documents"], 5)
            self.assertIs(arm["indexed_with_hash"], False)
            self.assertGreaterEqual(arm["stored_fast_window_max_per_file"], 1)
            self.assertRegex(arm["corpus_sha256"], r"^[a-f0-9]{64}$")
        rows = [r for r in records if r.get("warmup") is False and r["arm"] != "base"]
        indices = {"ablate": [0, 1], "compare": [1], "rerank": [2, 3]}[command]
        self.assertEqual([r.get("phases", []) for r in rows], [phases[i] for i in indices], name)
        for r, i in zip(rows, indices, strict=True):
            self.assertEqual(r["query_id"], product.fingerprint("q1"))
            self.assertEqual(r["limit"], requests[i]["limit"])
            self.assertEqual(r.get("hits", []), [len(p["hits"]) for p in frames[i].get("payloads", [])])
            self.assertEqual(r["ideal_grades"], [1])
            self.assertEqual(r["grades"], {
                p["phase"]: [int(Path(h["path"]).name == "retry.txt") for h in p["hits"]]
                for p in frames[i].get("payloads", [])
            })
        if case == "full":
            self.assertIn("N=1", result.stdout)
            self.assertIn("R@10 " if command == "rerank" else "R@100 ", result.stdout)
            if command == "rerank":
                self.assertNotIn("R@100", result.stdout)
                original = sorted(frames[-1]["payloads"][-1]["rerank"]["scores"],
                                  key=lambda item: item["original_rank"])
                self.assertEqual(rows[-1]["pre_rerank_grades"],
                                 [int(Path(row["path"]).name == "retry.txt") for row in original])
                self.assertIn("same request before reranking", result.stdout)
        else:
            self.assertEqual(result.stdout, "")
            self.assertEqual(records[-1]["reason"], "required_stage_missing_or_failed")

    def test_against_independent_serve_replies(self):
        binary = Path(os.environ["FSFS_EVAL_BINARY"]).resolve()
        self.root = Path(tempfile.mkdtemp(prefix="fsfs-product-"))
        print("Synthetic product evidence in", self.root, file=sys.stderr)
        self.env = dict(HOME=str(self.root), PATH=os.environ["PATH"], FSFS_COMPLETE_GENERATIONS="1",
                        FRANKENSEARCH_MODEL_DIR=str(Path(os.environ["FRANKENSEARCH_MODEL_DIR"]).resolve()),
                        FRANKENSEARCH_OFFLINE="1", FRANKENSEARCH_CHECK_UPDATES="0",
                        RAYON_NUM_THREADS="2", OMP_NUM_THREADS="2")
        tree, store = self.root / "tree", self.root / "store"
        for folder in (tree, self.root / "qrels", self.root / "empty"):
            folder.mkdir()
        docs = {"retry": "Recover from a dropped connection with exponential backoff and bounded retries",
                "bread": "Baking a sourdough loaf", "garden": "Plant tulips in autumn",
                "piano": "Major and minor chords", "orbit": "The moon orbits the earth"}
        with (self.root / "corpus.jsonl").open("x") as corpus:
            for key, body in docs.items():
                (tree / (key + ".txt")).write_text(body + "\n")
                print(json.dumps(dict(_id=key, text=body)), file=corpus)
        query = "how to  handle a dropped connection"
        (self.root / "code.jsonl").write_text(json.dumps(dict(id="q1", query=query, relevant=["retry.txt"])))
        (self.root / "queries.jsonl").write_text(json.dumps(dict(_id="q1", text=query)))
        (self.root / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\tretry\t1\n")
        full, fast = self.root / "full.toml", self.root / "fast.toml"
        full.write_text("[search]\nquality_timeout_ms = 30000\nrerank_timeout_ms = 30000\n")
        fast.write_text("[search]\nfast_only = true\n")
        self.invoke("index", [binary, "index", tree, "--index-dir", store, "--config", full,
                              "--offline", "--format", "json"])
        self.assertTrue((store / "FSFS-CURRENT").is_file())
        here = Path(__file__).resolve().parent
        for label, other, reason in (
                ("changed", docs | {"bread": "different bytes"}, "index_source_mismatch"),
                ("missing", {"retry": docs["retry"]}, "index_membership_mismatch")):
            wrong = self.root / ("corpus-" + label)
            wrong.mkdir()
            (wrong / "qrels").mkdir()
            for path in ("queries.jsonl", "qrels/test.tsv"):
                (wrong / path).write_bytes((self.root / path).read_bytes())
            with (wrong / "corpus.jsonl").open("x") as corpus:
                for key, text in other.items():
                    print(json.dumps(dict(_id=key, text=text)), file=corpus)
            bad = self.invoke(label + "-source", [
                sys.executable, "-B", product.__file__, "ablate", "--dataset", wrong,
                "--fsfs", binary, "--index-dir", store, "--config", full,
            ], expected=2)
            self.assertEqual(bad.stdout, "")
            self.assertEqual(json.loads(bad.stderr.splitlines()[-1]),
                             dict(verdict="invalid", reason=reason))
            self.assertNotIn(query, bad.stderr)
            self.assertNotIn(str(tree), bad.stderr)
        other_tree = self.root / "other-tree"
        other_tree.mkdir()
        for key, body in docs.items():
            text = "Different content" if key == "orbit" else body
            (other_tree / (key + ".txt")).write_text(text + "\n")
        bad = self.invoke("stale-code", [
            sys.executable, "-B", code_product.__file__, "ablate", "--tree", other_tree,
            "--queries", "code.jsonl", "--fsfs", binary, "--index-dir", store,
            "--config", full, "--delivered",
        ], expected=2)
        self.assertEqual(bad.stdout, "")
        self.assertEqual(json.loads(bad.stderr), dict(verdict="invalid", reason="index_source_mismatch"))
        for case, config in (("full", full), ("fast", fast), ("missing", full)):
            missing = case == "missing"
            requests = [dict(query=query, mode=mode, limit=depth, rerank=rerank)
                        for mode, depth, rerank in [("lexical_only", 100, False), ("full", 100, False),
                                                    ("full", 10, False), ("full", 10, True)]]
            raw = self.invoke(case, [binary, "serve", "--index-dir", store, "--config", config,
                                     "--format", "jsonl"], missing=missing,
                              stdin="".join(json.dumps(r) + "\n" for r in requests))
            hello, *frames = map(json.loads, raw.stdout.splitlines())
            self.assertEqual(hello["event"], "ready")
            self.assertEqual(len(frames), len(requests))
            for request, frame in zip(requests, frames, strict=True):
                self.assertEqual((frame["query"], frame["mode"]), (query, request["mode"]))
                for payload in frame.get("payloads", []):
                    self.assertEqual(payload["query"], "how to handle a dropped connection")
            phases = [[p["phase"] for p in f.get("payloads", [])] for f in frames]
            target = {"full": ["initial", "refined"], "fast": ["initial"], "missing": []}[case]
            self.assertEqual(phases, [["initial"], target, target, target])
            if case == "full":
                self.assertEqual(frames[-1]["payloads"][-1]["rerank"]["status"], "applied")
            if missing:
                self.assertEqual(frames[1]["error"]["code"], "embedder_unavailable")
            for suite, data in (("code", ["--tree", tree, "--queries", "code.jsonl"]),
                                ("beir", ["--dataset", self.root])):
                script = here / f"fsfs_{suite}_product_eval.py"
                for command in ("ablate", "compare", "rerank"):
                    if command == "compare":
                        options = ["--fsfs", binary] if suite == "beir" else []
                        for label, cfg in (("base", full), ("candidate", config)):
                            options.extend(["--arm", label])
                            if suite == "code":
                                options.append(binary)
                            options.extend([store, cfg])
                    else:
                        options = ["--fsfs", binary, "--index-dir", store, "--config", config]
                    name = f"{case}-{suite}-{command}"
                    result = self.invoke(name, [sys.executable, "-B", script, command, *data, *options],
                                         expected=0 if case == "full" else 2, missing=missing)
                    self.check_results(name, result, case, command, phases, frames, requests)


if __name__ == "__main__":
    unittest.main()
