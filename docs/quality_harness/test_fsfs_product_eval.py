"""Protocol controls for both fsfs product evaluators, independent of model availability."""
import contextlib
import io
import json
import os
from types import SimpleNamespace
import unittest

import fsfs_beir_product_eval as product


def page(phase, *paths, **extra):
    return dict(phase=phase, query="private query", hits=[dict(path=p) for p in paths],
                returned_hits=len(paths), **extra)


def reply(*payloads):
    return dict(ok=True, mode="full", query="private query", payloads=list(payloads))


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

    def test_lexical_control_never_accepts_a_second_phase(self):
        self.request["mode"] = "lexical_only"
        control = dict(reply(self.initial), mode="lexical_only")
        self.assertEqual(self.observe(control)[1], "lexical")
        with self.assertRaises(product.InvalidRun):
            self.observe(dict(control, payloads=[self.initial, self.empty]))

    def test_rerank_requires_positive_application(self):
        applied = dict(status="applied", reason_code="query.stage.rerank.applied", reranked_hits=1)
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

    def test_pairing_and_depth(self):
        with self.assertRaises(ValueError):
            product.bootstrap([1], [])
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

    def test_mixed_delivery_retains_denominator_and_redacts_text(self):
        rows = iter([reply(self.initial), reply(self.initial, self.empty),
                     dict(reply(), ok=False, error={"code": "unavailable"})])
        recorded = SimpleNamespace(ask=lambda _: (next(rows), 0.1))
        ids = ["a", "b", "c"]
        evidence = io.StringIO()
        with contextlib.redirect_stderr(evidence):
            runs, failed = product.collect(recorded, dict.fromkeys(ids, "private query"),
                                           ids, str, "arm", ["full"], 100, True)
        self.assertTrue(failed)
        self.assertEqual(runs, {"delivered_full": [["winner"], [], []]})
        self.assertNotIn("private query", evidence.getvalue())
        self.assertNotIn("winner", evidence.getvalue())
        summary = json.loads(evidence.getvalue().splitlines()[-1])
        self.assertEqual(summary["counts"], {"initial": 1, "refined": 1, "error": 1})
        self.assertEqual(summary["expected"], 3)

    def test_invalid_warmup_cannot_be_hidden_by_a_good_measurement(self):
        applied = dict(status="applied", reason_code="query.stage.rerank.applied", reranked_hits=1)
        measured = reply(self.initial, page("refined", "winner", rerank=applied))
        warmup = "warm up the cross-encoder"
        rows = iter([dict(reply(dict(self.initial, query=warmup)), query=warmup), measured])
        recorded = SimpleNamespace(ask=lambda _: (next(rows), 0.1))
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            runs, failed = product.collect(recorded, {"q": "private query"}, ["q"], str,
                                           "arm", ["rerank"], 10, False)
        self.assertTrue(failed)
        self.assertEqual(runs, {"reranked": [["winner"]]})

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
