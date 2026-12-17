#!/usr/bin/env python3
"""Retrieval quality through the real fsfs product path, on a BEIR dataset.

Unlike the other scripts in this directory (Python proxies: model2vec + rank_bm25),
this drives a built `fsfs` binary through `fsfs serve`, so the numbers are the
product's: Quill BM25, the Model2Vec fast tier, the quality tier, RRF, blending
and the optional cross-encoder, exactly as shipped. Standard library only.

Steps (BEIR layout: corpus.jsonl, queries.jsonl, qrels/test.tsv):

  fsfs_beir_product_eval.py materialize --dataset D --out FILES
  fsfs index FILES --index-dir IDX --config CFG --format json
  fsfs_beir_product_eval.py ablate --fsfs BIN --dataset D --index-dir IDX --config CFG
  fsfs_beir_product_eval.py rerank --fsfs BIN --dataset D --index-dir IDX --config CFG
  fsfs_beir_product_eval.py compare --fsfs BIN --dataset D --arm LABEL IDX CFG --arm ...

`ablate` compares lexical_only, the full-mode Initial payload and the Refined payload
(limit 100); `rerank` compares Refined with rerank=true at limit 10 and records request
latency (set `[search] rerank_timeout_ms` in CFG high enough for the stage to finish;
the reason codes show whether it applied). `compare` runs the same queries against
indexes built with different configurations (a fast model, say) and pairs each arm's
Initial and Refined payloads with the first arm's. Strict comparisons require complete
phases. Use --delivered for a separate fallback-inclusive service report. Request
records go to stderr. Metrics include nDCG@10, MRR@10 and recall at request depth.
The paired bootstrap uses 10,000 resamples,
seed 20260922, 95% percentile interval. Decide comparisons before running; do not
retune on held-out judgments.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import select
import selectors
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import check_fsfs_upgrade as upgrade  # noqa: E402


def load(dataset):
    queries = {}
    with open(os.path.join(dataset, "queries.jsonl")) as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in queries:
                raise InvalidRun("duplicate_query_id")
            queries[o["_id"]] = o["text"]
    qrels = {}
    seen = set()
    with open(os.path.join(dataset, "qrels", "test.tsv")) as f:
        if next(f, "").strip().split("\t") != ["query-id", "corpus-id", "score"]:
            raise InvalidRun("invalid_judgment_header")
        for line in f:
            q, doc, rel = line.rstrip("\n").split("\t")
            if not q or not doc or (q, doc) in seen:
                raise InvalidRun("missing_or_duplicate_judgment")
            seen.add((q, doc))
            if int(rel) > 0:
                qrels.setdefault(q, {})[doc] = int(rel)
    qids = sorted(qrels, key=lambda q: (len(q), q))
    # Some published test splits judge documents absent from corpus.jsonl.
    # Keep their grades in the ideal ranking and keep every query in scope.
    corpus_path = os.path.join(dataset, "corpus.jsonl")
    if os.path.isfile(corpus_path):
        missing = {doc for rel in qrels.values() for doc in rel}
        documents = 0
        with open(corpus_path) as corpus:
            for line in corpus:
                document = json.loads(line)
                if not isinstance(document, dict) or not isinstance(document.get("_id"), str):
                    raise InvalidRun("invalid_corpus_document")
                missing.discard(document["_id"])
                documents += 1
        affected = [q for q in qids if not missing.isdisjoint(qrels[q])]
        emit(corpus_coverage="checked", documents=documents, judged_queries=len(qids),
             missing_documents=len(missing), affected_queries=len(affected),
             unreachable_queries=sum(missing.issuperset(qrels[q]) for q in affected),
             affected_query_ids=[fingerprint(q) for q in affected])
    else:
        emit(corpus_coverage="unverified", judged_queries=len(qids))
    return queries, qids, qrels


def ndcg(ranked, rel, k=10):
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if rel.get(d, 0))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr(ranked, rel, k=10):
    return next((1.0 / (i + 1) for i, d in enumerate(ranked[:k]) if rel.get(d, 0)), 0.0)


def recall(ranked, rel, k=100):
    return len([d for d in ranked[:k] if rel.get(d, 0)]) / len(rel)


def bootstrap(a, b, n=10000, seed=20260922):
    rnd = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    m = len(diffs)
    means = sorted(sum(diffs[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(diffs) / m, means[int(0.025 * n)], means[int(0.975 * n) - 1]


class InvalidRun(Exception):
    """A failed protocol or measurement requirement. Never include query text."""


def emit(**record):
    print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class Serve:
    timeout = 120
    max_frame = 16 * 1024 * 1024

    def __init__(self, fsfs, index_dir, config):
        self.proc = subprocess.Popen(
            [fsfs, "serve", "--index-dir", index_dir, "--config", config, "--format", "jsonl"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
        )
        self.ready = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        try:
            self.proc.stdin.close()
            try:
                status = self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
                raise InvalidRun("shutdown_timeout") from None
            if exc_type is None:
                # A descendant can keep the pipe open after the server exits.
                os.set_blocking(self.proc.stdout.fileno(), False)
                if status or self.proc.stdout.read(1) != b"":
                    raise InvalidRun("bad_exit_or_extra_reply")
        finally:
            self.proc.stdout.close()

    def frame(self, deadline):
        buf = bytearray()
        with selectors.DefaultSelector() as reader:
            reader.register(self.proc.stdout, selectors.EVENT_READ)
            while True:
                if time.monotonic() >= deadline or not reader.select(deadline - time.monotonic()):
                    raise InvalidRun("response_timeout")
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    raise InvalidRun("truncated_reply")
                buf.extend(chunk)
                if len(buf) > self.max_frame:
                    raise InvalidRun("oversized_reply")
                if b"\n" in chunk:
                    break
        if not buf.endswith(b"\n") or buf.count(b"\n") != 1:
            raise InvalidRun("extra_reply")
        try:
            obj = json.loads(buf)
        except (ValueError, RecursionError):
            raise InvalidRun("bad_json") from None
        if not isinstance(obj, dict):
            raise InvalidRun("invalid_envelope")
        return obj

    def ask(self, request):
        if not self.ready:
            hello = self.frame(time.monotonic() + self.timeout)
            if hello.get("ok") is False and isinstance(hello.get("error"), dict):
                raise InvalidRun(code(hello["error"].get("code")))
            if hello.get("event") != "ready" or hello.get("ok") is not True:
                raise InvalidRun("missing_ready")
            self.ready = True
        data = (json.dumps(request, ensure_ascii=False) + "\n").encode()
        if len(data) > self.max_frame:
            raise InvalidRun("request_too_large")
        started = time.monotonic()
        deadline = started + self.timeout
        with selectors.DefaultSelector() as writer:
            writer.register(self.proc.stdin, selectors.EVENT_WRITE)
            view = memoryview(data)
            while view:
                if time.monotonic() >= deadline or not writer.select(deadline - time.monotonic()):
                    raise InvalidRun("request_timeout")
                # A writable pipe accepts at least PIPE_BUF bytes without blocking.
                written = self.proc.stdin.write(view[:select.PIPE_BUF])
                if not written:
                    raise InvalidRun("incomplete_request")
                view = view[written:]
        reply = self.frame(deadline)
        return reply, time.monotonic() - started


def code(value):
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", value):
        return value
    return "unknown"


def check_rerank(stage, hits):
    """The scored candidate head can extend beyond the returned page."""
    count, budget = stage.get("reranked_hits"), stage.get("candidate_budget")
    scores = stage.get("scores")
    if (type(count) is not int or type(budget) is not int or not 0 < count <= budget
            or not isinstance(scores, list) or len(scores) != count
            or not isinstance(stage.get("model"), str) or not stage["model"].strip()):
        raise InvalidRun("invalid_rerank_evidence")
    seen = set()
    positions = set()
    previous_score = 1
    for rank, row in enumerate(scores, 1):
        if (not isinstance(row, dict) or type(row.get("rank")) is not int or row["rank"] != rank
                or type(row.get("original_rank")) is not int or not 1 <= row["original_rank"] <= budget
                or row["original_rank"] in positions
                or not isinstance(row.get("path"), str) or not row["path"] or row["path"] in seen
                or type(row.get("score")) not in (int, float) or not 0 <= row["score"] <= previous_score
                or (rank <= len(hits) and hits[rank - 1]["path"] != row["path"])):
            raise InvalidRun("invalid_rerank_evidence")
        seen.add(row["path"])
        positions.add(row["original_rank"])
        previous_score = row["score"]


def original_page(payload, doc_id):
    """Reconstruct the same request before scoring, only if every rank is present."""
    scores = payload["rerank"]["scores"]
    by_rank = {row["original_rank"]: doc_id(row["path"]) for row in scores}
    if not all(by_rank.values()) or len(set(by_rank.values())) != len(scores):
        raise InvalidRun("invalid_document_ids")
    ranks = range(1, len(payload["hits"]) + 1)
    # Candidates without readable text can be absent from the scored head.
    if not all(rank in by_rank for rank in ranks):
        return None
    return [by_rank[rank] for rank in ranks]


FIELD_PREFIX = re.compile(r"""(?:\\.|[^\\\s:+^\x60{}"'()\[\]!*])+\s*:""")
COMPARISON = re.compile(r"[<>]=?\s*")
SET_OPEN = re.compile(r"IN\s+(?=\[)")


def payload_query(raw):
    """Predict FsfsRuntime::normalize_search_query without rewriting the request.

    Match parsed_query::normalize_query_whitespace. Only whitespace *between*
    fragments collapses. Quoted phrases, escaped spaces, field operators and
    typed literals can all contain meaningful whitespace.
    """
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", raw)
    fragments = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        start = field = i
        operand = True
        quote = None
        literal = False
        while i < len(text):
            ch = text[i]
            if ch == "\\":
                i += 2
                operand = False
                continue
            if quote:
                if ch == quote:
                    quote = None
            elif literal:
                if ch in "\"'":
                    quote = ch
                elif ch in "]}":
                    literal, operand, field = False, True, i + 1
            elif operand and ch in "<>" and (field is None or not FIELD_PREFIX.match(text, i)):
                i = COMPARISON.match(text, i).end()
                operand, field = False, None
                continue
            elif operand and (match := SET_OPEN.match(text, i)):
                i = match.end()  # process the opening bracket as a literal next
                continue
            elif ch.isspace():
                end = i + 1
                while end < len(text) and text[end].isspace():
                    end += 1
                if end == len(text):
                    break
                before_colon = field is not None and i > field and text[end] == ":"
                after_colon = operand and field is None
                if not (before_colon or after_colon):
                    break
                i = end
                continue
            elif operand and ch in "[{\"'":
                literal = ch in "[{"
                quote = None if literal else ch
                operand, field = False, None
            elif ch in "()":
                operand, field = True, i + 1
            elif operand and ch in "+-" and field is not None:
                field = i + 1
            elif ch == ":" and field is not None and i > field:
                operand, field = True, None
            else:
                operand = False
                if ch in "+^\x60{}\"'[]!*:":
                    field = None
            i += 1
        fragments.append(text[start:i])
    normalized = " ".join(fragments)
    return normalized[:4096].rstrip() if len(normalized) > 4096 else normalized


def observe(reply, request, doc_id):
    """Return the actual rankings, accounting class and stage evidence."""
    if (reply.get("query") != request["query"] or reply.get("mode") != request["mode"]
            or reply.get("request_id") != request.get("request_id")):
        raise InvalidRun("wrong_query_or_mode")
    if reply.get("ok") is False and isinstance(reply.get("error"), dict):
        if reply.get("payloads"):
            raise InvalidRun("error_with_results")
        return {}, "error", {"reason": code(reply["error"].get("code"))}
    payloads = reply.get("payloads")
    if (reply.get("ok") is not True or reply.get("error") or not isinstance(payloads, list)
            or not all(isinstance(p, dict) for p in payloads)):
        raise InvalidRun("invalid_envelope")
    phases = [p.get("phase") for p in payloads]
    lexical = request["mode"] == "lexical_only"
    allowed = [["initial"]]
    if not lexical:
        allowed.extend([["initial", "refined"], ["initial", "refinement_failed"]])
    if phases not in allowed:
        raise InvalidRun("invalid_phase_order")
    expected_query = payload_query(request["query"])
    rankings = {}
    for p in payloads:
        if p is not payloads[-1] and p.get("rerank") is not None:
            stage = p["rerank"]
            if not isinstance(stage, dict) or stage.get("status") == "applied":
                raise InvalidRun("unexpected_rerank")
        hits = p.get("hits")
        if (p.get("query") != expected_query or not isinstance(hits, list)
                or type(p.get("returned_hits")) is not int
                or len(hits) > request["limit"] or p.get("returned_hits") != len(hits)):
            raise InvalidRun("invalid_payload")
        ids = []
        for hit in hits:
            path = hit.get("path") if isinstance(hit, dict) else None
            if not isinstance(path, str) or not path:
                raise InvalidRun("invalid_hit")
            ids.append(doc_id(path))
        if len(ids) != len(set(ids)) or any(not key for key in ids):
            raise InvalidRun("invalid_document_ids")
        rankings[p["phase"]] = ids
    last = payloads[-1]
    if phases[-1] == "refined" and (last.get("quality_timeout") is not None
                                   or last.get("skip_reason") is not None):
        raise InvalidRun("contradictory_refinement")
    rerank = last.get("rerank")
    if rerank is None:
        rerank = {}
    if not isinstance(rerank, dict):
        raise InvalidRun("invalid_rerank")
    applied = rerank.get("status") == "applied"
    if applied:
        if (not request["rerank"] or phases[-1] != "refined" or not last["hits"]
                or rerank.get("reason_code") != "query.stage.rerank.applied"):
            raise InvalidRun("unexpected_rerank")
        check_rerank(rerank, last["hits"])
    outcome = "lexical" if lexical else phases[-1]
    if request["rerank"] and outcome == "refined" and not applied:
        outcome = "rerank_skipped"
    reason = last.get("skip_reason") or rerank.get("reason_code") or outcome
    if last.get("quality_timeout") is not None:
        reason = "quality_timeout"
    policy = reply.get("policy")
    if policy is not None and not isinstance(policy, dict):
        raise InvalidRun("invalid_policy")
    model_keys = ("embedding_contracts", "fast_model", "quality_model")
    return rankings, outcome, {
        "phases": phases, "hits": [len(r) for r in rankings.values()],
        "reason": code(reason), "rerank_applied": applied, "cached": reply.get("cached"),
        "policy_sha256": fingerprint(policy),
        "models_sha256": fingerprint([(policy or {}).get(k) for k in model_keys]),
        "producer_sha256": fingerprint([last.get("vector_generation_id"), rerank.get("model")]),
    }


def report(label, runs, qids, qrels, depth):
    n = len(qids)
    if not n or len(runs) != n or depth < 10:
        raise InvalidRun("invalid_denominator_or_depth")
    per = {
        "ndcg10": [ndcg(r, qrels[q]) for r, q in zip(runs, qids)],
        "mrr10": [mrr(r, qrels[q]) for r, q in zip(runs, qids)],
        "recall": [recall(r, qrels[q], depth) for r, q in zip(runs, qids)],
    }
    print(f"{label:12} N={n} nDCG@10 {sum(per['ndcg10'])/n:.4f}  MRR@10 {sum(per['mrr10'])/n:.4f}  R@{depth} {sum(per['recall'])/n:.4f}")
    return per


def compare(label, a, b):
    if not a or len(a) != len(b):
        raise InvalidRun("unpaired_scores")
    if len(a) == 1:
        print(f"  {label}: single-query control, no inference")
        return
    mean, lo, hi = bootstrap(a, b)
    print(f"  {label}: {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] (paired query bootstrap)")


def documents(dataset):
    """Use precisely the same bytes for materialization and for verification."""
    with open(os.path.join(dataset, "corpus.jsonl"), encoding="utf-8") as corpus:
        for line in corpus:
            o = json.loads(line)
            if not isinstance(o, dict):
                raise InvalidRun("invalid_corpus_document")
            key = o.get("_id")
            if (not isinstance(key, str) or not key.strip() or "\0" in key
                    or os.path.basename(key) != key):
                raise InvalidRun("invalid_corpus_id")
            title, text = o.get("title", ""), o.get("text", "")
            if not isinstance(title, str) or not isinstance(text, str):
                raise InvalidRun("invalid_corpus_document")
            body = (title.strip() + "\n\n" + text.strip()).strip() + "\n"
            yield f"{key}.txt", body.encode("utf-8")


def beir_sources(dataset):
    if not (Path(dataset) / "corpus.jsonl").is_file():
        raise InvalidRun("missing_corpus")
    sources = {}
    for name, body in documents(dataset):
        if name in sources:
            raise InvalidRun("duplicate_corpus_id")
        sources[name] = hashlib.sha256(body).hexdigest()
    return sources


def materialize(args):
    os.makedirs(args.out, exist_ok=True)
    count = 0
    for name, body in documents(args.dataset):
        try:
            with open(os.path.join(args.out, name), "xb") as f:
                f.write(body)
        except FileExistsError:
            raise InvalidRun("document_already_exists") from None
        count += 1
    print(f"wrote {count} documents to {args.out}")


def exposure(scores):
    """Observed nDCG mass over *all* requests, with missing scores in [0, 1]."""
    if not scores:
        raise InvalidRun("empty_exposure")
    known = [score for score in scores if score is not None]
    missing = len(scores) - len(known)
    total = math.fsum(known)
    return dict(observed=len(known), missing=missing,
                ndcg10_bounds=[total / len(scores), (total + missing) / len(scores)])


def collect(serve, queries, qids, qrels, doc_id, label, lanes, depth, delivered):
    """Keep the original interleaved order and exclude warm-up from all denominators."""
    counts = {lane: Counter() for lane in lanes}
    reasons = {lane: Counter() for lane in lanes}
    requested_scores = {lane: [] for lane in lanes}
    delivered_scores = {lane: [] for lane in lanes}
    results, times, original_pages = {}, [], []
    incomplete = False
    order = [(None, "rerank")] if "rerank" in lanes else []
    order.extend((q, lane) for q in qids for lane in lanes)
    for q, lane in order:
        lexical = lane == "lexical"
        rerank = lane == "rerank"
        request = dict(query=queries[q] if q is not None else "warm up the cross-encoder",
                       mode="lexical_only" if lexical else "full", limit=depth, rerank=rerank)
        meta = dict(arm=label, lane=lane, query_id=fingerprint(q) if q is not None else None,
                    warmup=q is None, limit=depth, mode=request["mode"])
        try:
            reply, seconds = serve.ask(request)
            rankings, outcome, detail = observe(reply, request, doc_id)
            before = (original_page(reply["payloads"][-1], doc_id)
                      if detail.get("rerank_applied") else None)
        except (InvalidRun, OSError) as exc:
            reason = str(exc) if isinstance(exc, InvalidRun) else "transport_failure"
            emit(**meta, outcome="invalid", reason=reason, expected_per_lane=len(qids),
                 completed={key: value.total() for key, value in counts.items()},
                 unanswered={key: len(qids) - value.total() for key, value in counts.items()})
            raise InvalidRun(reason) from None
        if q is not None:
            # Retain enough evidence to recompute all three metrics even if
            # strict scoring fails later. An absent phase differs from [].
            rel = qrels[q]
            detail["ideal_grades"] = sorted(rel.values(), reverse=True)
            detail["grades"] = {phase: [rel.get(doc, 0) for doc in ids]
                                for phase, ids in rankings.items()}
            detail["ranking_sha256"] = {phase: fingerprint(ids)
                                        for phase, ids in rankings.items()}
            if rerank:
                original_pages.append(before)
                if before is not None:
                    detail["pre_rerank_grades"] = [rel.get(doc, 0) for doc in before]
                    detail["pre_rerank_sha256"] = fingerprint(before)
        emit(**meta, **detail, outcome=outcome, seconds=round(seconds, 6))
        valid = outcome == ("lexical" if lexical else "refined")
        if q is None:
            if not valid and not delivered:
                incomplete = True
            continue
        counts[lane][outcome] += 1
        reasons[lane][detail["reason"]] += 1
        incomplete |= not valid
        if rerank:
            times.append(seconds)
        page = rankings.get("refined", rankings.get("initial", []))
        score = ndcg(page, qrels[q])
        delivered_scores[lane].append(score)
        requested_scores[lane].append(score if valid else None)
        # No answer contributes zero only in the explicitly requested service report.
        # Strict results are withheld for the entire comparison if any arm is incomplete.
        if delivered:
            results.setdefault("delivered_" + lane, []).append(page)
        elif lexical:
            results.setdefault("lexical", []).append(rankings.get("initial"))
        elif rerank:
            results.setdefault("reranked", []).append(rankings.get("refined"))
        else:
            if "rerank" not in lanes:
                results.setdefault("initial", []).append(rankings.get("initial"))
            results.setdefault("refined", []).append(rankings.get("refined"))
    for lane in lanes:
        emit(arm=label, lane=lane, expected=len(qids), counts=counts[lane], reasons=reasons[lane],
             requested=exposure(requested_scores[lane]),
             delivered_ndcg10=math.fsum(delivered_scores[lane]) / len(qids))
    if times:
        times.sort()
        complete = sum(page is not None for page in original_pages)
        if not delivered and complete == len(qids):
            results["pre_rerank"] = original_pages
        emit(arm=label, rerank_reason_codes=reasons["rerank"],
             pre_rerank_pages=complete,
             rerank_request_s={"p50": round(times[len(times) // 2], 3),
                               "p95": round(times[int(0.95 * len(times))], 3)})
    return results, incomplete


def verified_index(index_dir, sources):
    """Check the selected bundle and both manifests, then bind paths to content."""
    store = Path(index_dir)
    if not (store / "FSFS-CURRENT").is_file():
        raise InvalidRun("missing_generation_pointer")
    try:
        state = upgrade.snapshot(store, sources)
        if "FSFS-REUSE.json" not in state["files"]:
            raise InvalidRun("missing_source_evidence")
        root = store / "generations" / state["generation"]
        receipt = upgrade.read(root / "FSFS-REUSE.json", expected=state["files"]["FSFS-REUSE.json"])
        checkpoint = receipt["checkpoint"]
        files = checkpoint["files"]
        cap = checkpoint.get("fast_window_max_per_file")
        uses_hash = checkpoint.get("embedder_is_hash_fallback")
        if ((cap is not None and (type(cap) is not int or cap < 1))
                or (uses_hash is not None and type(uses_hash) is not bool)):
            raise InvalidRun("invalid_index_bundle")
        if files.keys() != sources.keys():
            raise InvalidRun("index_membership_mismatch")
        for key, row in files.items():
            if row["lexical_indexed"] is not True or row["semantic_indexed"] is not True:
                raise InvalidRun("incomplete_index")
            if row["content_hash_hex"] != sources[key]:
                raise InvalidRun("index_source_mismatch")
    except upgrade.Failure as exc:
        if str(exc) == "current_pointer_changed":
            raise InvalidRun("index_changed") from None
        if str(exc) == "corpus_coverage":
            raise InvalidRun("index_membership_mismatch") from None
        raise InvalidRun("invalid_index_bundle") from None
    except (KeyError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
        raise InvalidRun("invalid_index_bundle") from None
    # An existing index retains its indexing settings even when a search
    # points at a config with a different cap. Report what was actually built.
    return dict(selection_sha256=state["pointer"], stored_fast_window_max_per_file=cap,
                indexed_with_hash=uses_hash)


def checked_ids(sources, doc_id):
    def identify(path):
        # Check before stripping any suffix. A foreign basename can otherwise
        # earn full relevance credit for a document that was never indexed.
        if path not in sources:
            raise InvalidRun("foreign_result")
        return doc_id(path)
    return identify


def evaluate(args, queries, qids, qrels, doc_id, source_loader=None):
    if (not qids or len(qids) != len(set(qids))
            or any(not isinstance(q, str) or not q.strip() or not isinstance(queries.get(q), str)
                   or not queries[q].strip() or not qrels.get(q)
                   for q in qids)):
        raise InvalidRun("missing_or_duplicate_judgment")
    depth = 10 if args.command == "rerank" else 100
    lanes = {"ablate": ["lexical", "full"], "compare": ["full"],
             "rerank": ["full", "rerank"]}[args.command]
    if args.command == "compare":
        arms = [(arm[0], args.fsfs, *arm[1:]) if len(arm) == 3 else tuple(arm)
                for arm in args.arm]
    else:
        arms = [("product", args.fsfs, args.index_dir, args.config)]
    if len({a[0] for a in arms}) != len(arms):
        raise InvalidRun("duplicate_arm")
    if source_loader is None:
        sources = beir_sources(args.dataset)
    else:
        sources = source_loader(qrels)
    if not sources:
        raise InvalidRun("empty_corpus")
    identify = checked_ids(sources, doc_id)
    corpus_sha256 = fingerprint(sources)
    workload = fingerprint([(q, queries[q], qrels[q]) for q in qids])
    results = {}
    invalid = False
    for label, binary, index_dir, config in arms:
        selected = verified_index(index_dir, sources)
        emit(arm=label, requests=len(qids), delivered=args.delivered, **selected,
             corpus_sha256=corpus_sha256, verified_documents=len(sources),
             workload_sha256=workload, binary_sha256=digest(shutil.which(binary) or binary),
             config_sha256=digest(config))
        with Serve(binary, index_dir, config) as serve:
            stages, incomplete = collect(serve, queries, qids, qrels, identify, label,
                                         lanes, depth, args.delivered)
            invalid |= incomplete
            for stage, runs in stages.items():
                results[label, stage] = runs
        if selected != verified_index(index_dir, sources):
            raise InvalidRun("index_changed")
    if invalid and not args.delivered:
        raise InvalidRun("required_stage_missing_or_failed")
    scores = {}
    for (label, stage), runs in results.items():
        title = f"{stage} {label}" if len(arms) > 1 else stage
        scores[label, stage] = report(title, runs, qids, qrels, depth)
    if args.delivered:
        return
    base = arms[0][0]
    if args.command == "compare":
        for label, *_ in arms[1:]:
            for stage in ("initial", "refined"):
                for metric, name in (("ndcg10", "nDCG@10"), ("recall", "R@100")):
                    compare(f"{name} {stage} {label} - {base}",
                            scores[label, stage][metric], scores[base, stage][metric])
    elif args.command == "rerank":
        for metric, name in (("ndcg10", "nDCG@10"), ("mrr10", "MRR@10")):
            compare(f"{name} reranked - ordinary refined", scores[base, "reranked"][metric],
                    scores[base, "refined"][metric])
            if (base, "pre_rerank") in scores:
                compare(f"{name} reranked - same request before reranking",
                        scores[base, "reranked"][metric], scores[base, "pre_rerank"][metric])
    else:
        for a, b in (("initial", "lexical"), ("refined", "initial"), ("refined", "lexical")):
            compare(f"nDCG@10 {a} - {b}", scores[base, a]["ndcg10"], scores[base, b]["ndcg10"])


def run(args, load_workload, doc_id, source_loader=None):
    try:
        try:
            if args.command == "materialize":
                return materialize(args)
            workload = load_workload()
        except (KeyError, ValueError, TypeError):
            raise InvalidRun("invalid_workload") from None
        evaluate(args, *workload, doc_id, source_loader)
    except InvalidRun as exc:
        emit(verdict="invalid", reason=str(exc))
        raise SystemExit(2) from None
    except (OSError, subprocess.TimeoutExpired):
        emit(verdict="invalid", reason="io_or_shutdown_failure")
        raise SystemExit(2) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("materialize")
    m.add_argument("--dataset", required=True)
    m.add_argument("--out", required=True)
    for name in ("ablate", "rerank"):
        p = sub.add_parser(name)
        p.add_argument("--delivered", action="store_true")
        p.add_argument("--fsfs", required=True)
        p.add_argument("--dataset", required=True)
        p.add_argument("--index-dir", required=True)
        p.add_argument("--config", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--delivered", action="store_true")
    c.add_argument("--fsfs", required=True)
    c.add_argument("--dataset", required=True)
    c.add_argument("--arm", nargs=3, action="append", required=True,
                   metavar=("LABEL", "INDEX_DIR", "CONFIG"),
                   help="repeat; the first arm is the baseline every other arm is paired with")
    args = parser.parse_args()
    if args.command == "compare" and len(args.arm) < 2:
        parser.error("compare needs at least two --arm")
    run(args, lambda: load(args.dataset), lambda path: os.path.basename(path).rsplit(".", 1)[0])


if __name__ == "__main__":
    main()
