#!/usr/bin/env python3
"""Run the published Linux fsfs upgrade matrix in fresh, retained directories."""

import argparse
import datetime
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tarfile
import time
from contextlib import closing

import check_fsfs_dsr_release as dsr
from check_fsfs_proxy_binary import ProbeError, parse_version

TARGET = "x86_64-unknown-linux-gnu"
DOCUMENTS = {
    "ranking.md": "BM25 ranking uses term frequencies and inverse document frequencies.",
    "search.md": "Search uses a vector index and lexical BM25 matching to retrieve documents.",
    "vectors.md": "A vector index stores dense embeddings for semantic similarity.",
    "fruit.md": "A fruit salad recipe with bananas, apples and pears for a picnic.",
}
# Human judgments, independent of release results. Unlisted documents score zero.
JUDGMENTS = {
    "BM25 ranking": {"ranking.md": 3, "search.md": 1},
    "dense vector embeddings": {"vectors.md": 3, "search.md": 1},
    "fruit salad recipe": {"fruit.md": 3},
}
CONFIG = "[search]\nquality_timeout_ms = 30000\nlegacy_check = 0\n"
SOAK_BYTES = 2 * 1024**3


class Failure(Exception):
    pass


def require(condition, code):
    if not condition:
        raise Failure(code)


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def read(path, *, expected=None, mismatch="artifact_drift"):
    # Hash the buffer we parse. Reopening the path after checking its digest
    # could admit a different manifest during publication.
    data = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(data).hexdigest() == expected, mismatch)
    try:
        return json.loads(data, object_pairs_hook=dsr.unique_object)
    except (ValueError, dsr.ReleaseError) as exc:
        raise Failure(f"invalid_json.{path.name}") from exc


def git(*args):
    return subprocess.check_output(["git", *args], cwd=dsr.ROOT, text=True, timeout=30).strip()


def releases(directory, version):
    """Use publication timestamps, with the local tag history as a gap check."""
    records = {}
    for path in directory.glob("*.json"):
        if not re.fullmatch(r"\d+\.\d+\.\d+\.json", path.name):
            continue
        data = read(path)
        require(data["tag_name"] == f"v{path.stem}", "publication_tag")
        if data["draft"] is False and data["prerelease"] is False:
            records[path.stem] = datetime.datetime.fromisoformat(data["published_at"].replace("Z", "+00:00"))
    require(version in records, "missing_release")
    ordered = sorted((date, name) for name, date in records.items() if date <= records[version])
    require(len(ordered) >= 3 and len({date for date, _ in ordered}) == len(ordered), "publication_order")
    selected = [name for _, name in ordered[-3:]]
    tags = git("tag", "--sort=-creatordate", "--list", "v[0-9]*").splitlines()
    stable = [tag[1:] for tag in tags if re.fullmatch(r"v\d+\.\d+\.\d+", tag)]
    require(version in stable, "missing_source_tag")
    start = stable.index(version)
    require(set(stable[start:start + 3]) == set(selected), "incomplete_release_history")
    return selected


def install(directory, out, version, verifier):
    source = git("rev-parse", f"v{version}^{{commit}}")
    stem = f"fsfs-{version}-{TARGET}"
    meta, archive = (directory / "dist" / f"{stem}.{ext}" for ext in ("metadata.json", "tar.xz"))
    verifier.verify(meta)
    verifier.verify(archive)
    digest = dsr.metadata(meta, version, source, "default", TARGET)
    dsr.archive_binary(archive, TARGET, digest)
    binary = out / f"fsfs-{version}"
    with tarfile.open(archive, "r:xz") as bundle, binary.open("xb") as dst:
        member = next(item for item in bundle if Path(item.name) == Path("fsfs"))
        with bundle.extractfile(member) as src:
            shutil.copyfileobj(src, dst)
    require(dsr.digest_file(binary) == digest, "extracted_digest")
    binary.chmod(0o500)
    response = subprocess.check_output([binary, "version"], cwd=out, timeout=10, env={"HOME": str(out)})
    parse_version(response, version)
    require(response.decode().strip() == read(meta)["version_output"], "signed_version_mismatch")
    write(out / f"{version}.json", dict(version=version, source=source, sha256=digest,
          reported=response.decode(), published=read(directory / f"{version}.json")["published_at"],
          metadata=dsr.digest_file(meta), archive=dsr.digest_file(archive)))
    return binary


def ndcg(query, paths):
    judgments = JUDGMENTS[query]

    def gain(scores):
        return sum((2**score - 1) / math.log2(rank + 2) for rank, score in enumerate(scores))

    require(paths and len(set(paths)) == len(paths), "missing_or_duplicate_hits")
    actual = gain(judgments.get(path, 0) for path in paths)
    require(actual > 0, "no_relevant_results")
    return actual / gain(sorted(judgments.values(), reverse=True))


def check_quality(before, after):
    # Subtract the reported scores in decimal so an exact 0.01 loss cannot
    # pass through floating-point subtraction (e.g. 0.58 versus 0.57).
    require(abs(Decimal(str(before)) - Decimal(str(after))) < Decimal("0.01"),
            "upgrade.migration.quality_regression")


def compare(before, after):
    for query in JUDGMENTS:
        left, right = before[query], after[query]
        check_quality(ndcg(query, left), ndcg(query, right))
        require(set(left) == set(right), "result_identity_drift")


def decode_pointer(raw):
    # generation_store::decode_pointer uses LF framing. Only v2 carries history.
    require(len(raw) <= 256, "current_pointer")
    fields = raw.decode("ascii").split("\n")
    v1 = len(fields) == 4 and fields[0] == "FSFS-COMPLETE-GENERATION-v1"
    v2 = len(fields) == 5 and fields[0] == "FSFS-COMPLETE-GENERATION-v2"
    require((v1 or v2) and fields[-1] == ""
            and re.fullmatch(r"g-[0-9a-f]{32}-[0-9a-f]{8}-[0-9a-f]{16}", fields[1])
            and all(re.fullmatch(r"[0-9a-f]{64}", field) for field in fields[2:-1]), "current_pointer")
    return fields[1], fields[2], fields[3] if v2 else None


def snapshot(store, sources):
    """Verify one selected generation against the expected path-to-SHA256 map."""
    pointer = store / "FSFS-CURRENT"
    selection = pointer.read_bytes()
    generation, digest, activation = decode_pointer(selection)
    if activation:
        path = store / "activation-history" / f"{activation}.json"
        record = read(path, expected=activation, mismatch="activation_digest")
        require(record["generation"] == generation and record["manifest_sha256"] == digest,
                "wrong_activation")
    root = store / "generations" / generation
    manifest = root / "FSFS-BUNDLE.json"
    bundle = read(manifest, expected=digest, mismatch="manifest_digest")
    require(bundle["generation"] == generation, "wrong_generation")
    hashes = {}
    for entry in bundle["files"]:
        name = entry["path"]
        path = root / name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts
                and path.resolve().is_relative_to(root.resolve()) and name not in hashes, "bundle_path")
        hashes[name] = dsr.digest_file(path)
        require(hashes[name] == entry["sha256"] and path.stat().st_size == entry["bytes"], "artifact_drift")
    expected_keys = sorted(sources)
    for tier in ("vector", "lexical"):
        name = f"{tier}/index_manifest.json"
        require(name in hashes, "missing_manifest")
        keys = sorted(item["file_key"] for item in read(root / name, expected=hashes[name]))
        require(keys == expected_keys, "corpus_coverage")
    require({"vector/index.fsvi", "vector/quality.fsvi"} <= hashes.keys()
            and any(key.endswith(".fslx") for key in hashes), "missing_index")
    require("FSFS-REUSE.json" in hashes, "missing_source_evidence")
    receipt = read(root / "FSFS-REUSE.json", expected=hashes["FSFS-REUSE.json"])
    checkpoint = receipt["checkpoint"]
    files = checkpoint["files"]
    cap = checkpoint.get("fast_window_max_per_file")
    uses_hash = checkpoint.get("embedder_is_hash_fallback")
    require(isinstance(files, dict) and (cap is None or (type(cap) is int and cap >= 1))
            and (uses_hash is None or type(uses_hash) is bool), "invalid_index_bundle")
    require(files.keys() == sources.keys(), "index_membership_mismatch")
    for key, row in files.items():
        require(isinstance(row, dict) and row.get("lexical_indexed") is True
                and row.get("semantic_indexed") is True, "incomplete_index")
        require(row["content_hash_hex"] == sources[key], "index_source_mismatch")
    require(pointer.read_bytes() == selection, "current_pointer_changed")
    return dict(generation=generation, manifest=digest,
                pointer=hashlib.sha256(selection).hexdigest(), files=hashes,
                stored_fast_window_max_per_file=cap, indexed_with_hash=uses_hash,
                embedder_id=checkpoint.get("embedder_id"), executable_sha256=receipt.get("executable_sha256"))


def environment(root, models, complete):
    return dict(PATH=os.environ["PATH"], HOME=str(root), TMPDIR=str(root),
                FRANKENSEARCH_MODEL_DIR=str(models), FRANKENSEARCH_ALLOW_DOWNLOAD="0",
                FRANKENSEARCH_OFFLINE="1", FRANKENSEARCH_CHECK_UPDATES="0",
                FSFS_COMPLETE_GENERATIONS=str(int(complete)), RAYON_NUM_THREADS="2", OMP_NUM_THREADS="2")


def arguments(root):
    return ["--config", str(root / "config.toml"), "--index-dir", str(root / "store"),
            "--offline", "--format", "json"]


def finite_score(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_publication(index, state, executable_sha256):
    require(index["generation_id"] == state["generation"]
            and index["manifest_sha256"] == state["manifest"], "wrong_publication")
    require(state["executable_sha256"] == executable_sha256, "wrong_index_producer")
    require(state["embedder_id"] == index["vector_generation"]["id"], "wrong_index_embedder")


def checked_hits(result, query, hashes, fast, quality):
    """A successful fallback cannot establish cross-version hybrid compatibility."""
    require(result["phase"] == "refined" and result["query"] == query
            and result.get("quality_timeout") is None and result.get("skip_reason") is None, "no_refinement")
    hits = result.get("hits")
    require(isinstance(hits, list) and type(result.get("returned_hits")) is int
            and 0 < len(hits) == result["returned_hits"] <= 10,
            "unexpected_hits")
    # nDCG uses array order. Cross-check the published ranks before grading,
    # without sorting by fused score (which need not determine final order).
    paths = []
    lexical_paths = set()
    for rank, hit in enumerate(hits, 1):
        require(isinstance(hit, dict) and isinstance(hit.get("path"), str)
                and hit["path"] in hashes and hit["path"] not in paths, "unexpected_hits")
        require(type(hit.get("rank")) is int and hit["rank"] == rank, "invalid_hit_rank")
        require(finite_score(hit.get("score")), "invalid_hit_score")
        paths.append(hit["path"])
        if hit.get("lexical_rank") is not None:
            require(type(hit["lexical_rank"]) is int and hit["lexical_rank"] >= 0, "invalid_lexical_rank")
            lexical_paths.add(hit["path"])
    blend = result.get("semantic_blend") or {}
    # 1.12.3 spells the MiniLM model ID with mixed case.
    require(isinstance(fast, str) and fast and isinstance(quality, str) and quality
            and isinstance(blend, dict) and blend.get("fast_embedder") == result.get("vector_generation_id") == fast
            and isinstance(blend.get("quality_embedder"), str)
            and blend["quality_embedder"].casefold() == quality.casefold(),
            "wrong_search_embedder")
    require(result["index_freshness"]["degraded"] is False, "degraded_index")
    evidence = blend.get("hits") or []
    require(sorted(hit["path"] for hit in evidence) == sorted(paths), "missing_semantic_hits")
    for hit in evidence:
        component = hit.get("quality")
        require(isinstance(component, dict) and finite_score(component.get("raw_score"))
                and finite_score(component.get("weight")) and component["weight"] > 0,
                "missing_quality_scores")
    scores = result.get("lexical_scores") or {}
    require(isinstance(scores, dict) and scores.keys() == lexical_paths
            and all(finite_score(score) for score in scores.values())
            and any(score > 0 for score in scores.values()),
            "missing_lexical_scores")
    return paths


def observe(root, source, hashes, models, binary, version, step, *, build, quality=None, index_runs=None):
    receipt = root / step
    receipt.mkdir()
    started_ns = time.monotonic_ns()
    store = root / "store"
    # Each restart must read the index. Keep any previous response cache as evidence.
    if (store / "query_cache").exists():
        (store / "query_cache").rename(receipt / "previous-cache")
    metrics = {}

    def run(name, *args):
        usage = receipt / f"{name}.rss"
        deadline = 1800 if name == "index" else 90
        command = ["time", "-q", "-f", "%M", "-o", usage, "timeout", "-k", "5",
                   str(deadline), binary, *args, *arguments(root)]
        start = time.monotonic()
        result = subprocess.run(command, cwd=root, env=environment(root, models, True),
                                capture_output=True, timeout=deadline + 15)
        runtime = time.monotonic() - start
        stdout = receipt / f"{name}.out"
        stdout.write_bytes(result.stdout)
        (receipt / f"{name}.err").write_bytes(result.stderr)
        # Keep a failed predecessor build distinct from a measured migration.
        # GNU time -q leaves just the RSS value even on a nonzero exit.
        measurement = dict(seconds=runtime, exit_code=result.returncode)
        if name == "index" and index_runs is not None:
            index_runs[step] = measurement
        if usage.is_file():
            rss = usage.read_text().strip()
            if rss.isdecimal():
                measurement["peak_bytes"] = int(rss) * 1024
        require(result.returncode == 0, f"{step}.{name}.exit_{result.returncode}")
        require("peak_bytes" in measurement, f"{step}.{name}.missing_rss")
        payload = read(stdout)
        require(payload["ok"] is True, f"{step}.{name}.failed")
        metrics[name] = measurement
        return payload["data"]

    if build:
        index = run("index", "index", str(source))
        require(index["generation_complete"] is True
                and index["indexed_files"] == index["discovered_files"] == len(hashes)
                and index["skipped_files"] == 0, "incomplete_index")
        for field in ("vector_generation", "quality_generation"):
            require(index[field]["is_hash_control"] is False, "missing_semantic_model")
        quality = index["quality_generation"]["id"]
    status = run("status", "status")
    require(status["version"] == version and status["index"]["exists"] is True, "status_version")
    config = run("config", "config", "list")
    warnings = [(d["field"], d["reason_code"]) for d in config["diagnostics"] if d["severity"] == "warn"]
    require(("search.legacy_check", "config.unknown_key.warning") in warnings
            and config["values"]["search"]["quality_timeout_ms"] == 30000, "config_drift")
    state = snapshot(store, hashes)
    require(state["indexed_with_hash"] is False, "missing_semantic_model")
    if build:
        validate_publication(index, state, dsr.digest_file(binary))
    hits = {}
    for number, query in enumerate(JUDGMENTS):
        result = run(f"query{number}", "search", query, "--no-daemon", "--limit", "10")
        hits[query] = checked_hits(result, query, hashes, state["embedder_id"], quality)
    require(state == snapshot(store, hashes), "read_changed_index")
    observation = dict(step=step, version=version, started_ns=started_ns, state=state,
                       metrics=metrics, warnings=warnings, hits=hits, quality_embedder=quality,
                       ndcg={q: ndcg(q, paths) for q, paths in hits.items()})
    write(receipt / "observation.json", observation)
    return observation


def validate_catalog(rows, documents):
    require(rows.keys() == documents.keys(), "catalog_membership")
    for name, text in documents.items():
        preview, digest = rows[name]
        require(preview == text and digest == hashlib.sha256(text.encode("utf-8")).hexdigest().upper(),
                "catalog_content")


def catalog(root, source, models, binary, step, documents):
    """One-window watch batches exercise the actual storage queue and WAL."""
    receipt = root / step
    receipt.mkdir()
    command = [binary, "watch", source, *arguments(root)[:-1], "jsonl"]
    with (receipt / "watch.out").open("xb") as stdout, (receipt / "watch.err").open("xb") as stderr:
        with subprocess.Popen(command, cwd=root, env=environment(root, models, False),
                              stdout=stdout, stderr=stderr) as child:
            try:
                deadline = time.monotonic() + 60
                first = b""
                while child.poll() is None and time.monotonic() < deadline:
                    with (receipt / "watch.out").open("rb") as output:
                        first = output.readline()
                    if first.endswith(b"\n"):
                        break
                    time.sleep(0.1)
                require(child.poll() is None and first.endswith(b"\n"), f"{step}.watch_start")
                try:
                    started = json.loads(first, object_pairs_hook=dsr.unique_object)
                except (ValueError, dsr.ReleaseError) as exc:
                    raise Failure(f"{step}.watch_invalid_response") from exc
                require(started["ok"] is True and started["data"]["generation_complete"] is True,
                        f"{step}.watch_incomplete")
                wal = root / "store" / "catalog.db-wal"
                size = wal.stat().st_size if wal.exists() else 0
                item = source / f"event-{step}.md"
                documents[item.name] = f"Catalog event {step} from the migration test."
                with item.open("x", encoding="utf-8") as stream:
                    stream.write(documents[item.name])
                while child.poll() is None and time.monotonic() < deadline:
                    if wal.exists() and wal.stat().st_size > size:
                        break
                    time.sleep(0.1)
                require(child.poll() is None and time.monotonic() < deadline, f"{step}.watch_ingestion")
                child.send_signal(signal.SIGINT)
                require(child.wait(timeout=30) == 0, "watch_shutdown")
            finally:
                if child.poll() is None:
                    child.kill()
    # Inspect a copy after shutdown, including uncheckpointed transactions.
    for suffix in ("", "-wal"):
        db = root / "store" / f"catalog.db{suffix}"
        if db.exists():
            shutil.copyfile(db, receipt / db.name)
    with closing(sqlite3.connect((receipt / "catalog.db").as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "catalog_integrity")
        schema = db.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()
        versions = db.execute("SELECT version FROM schema_version ORDER BY version").fetchall()
        rows = {key: [preview, digest] for key, preview, digest in db.execute(
            "SELECT doc_id, content_preview, hex(content_hash) FROM documents")}
    require(versions and item.name in rows and "base.md" in rows, "catalog_empty")
    validate_catalog(rows, documents)
    require(all((source / name).read_bytes() == text.encode("utf-8") for name, text in documents.items()),
            "source_drift")
    write(receipt / "catalog.json", dict(schema=schema, versions=versions, rows=rows))
    return schema, versions, rows


def validate_steps(steps, rollback):
    expected = ["baseline", "open", "upgrade", "restart1", "restart2"]
    if rollback:
        expected.append("rollback")
    starts = [step["started_ns"] for step in steps]
    require([step["step"] for step in steps] == expected and starts == sorted(set(starts)),
            "missing_or_duplicate_receipt")
    baseline, _, upgraded = steps[:3]
    for step in steps[1:]:
        binary = baseline if step["step"] == "rollback" else upgraded
        require(step["version"] == binary["version"], "wrong_step_version")
        compare(baseline["hits"], step["hits"])
        original = baseline if step["step"] == "open" else upgraded
        require(step["state"] == original["state"], "restart_or_rollback_changed_artifacts")
        require(step["warnings"] == baseline["warnings"], "warning_drift")


def corpus_files(source):
    files = {str(path.relative_to(source)): path for path in source.rglob("*") if path.is_file()}
    require(all(not path.is_symlink() for path in files.values()), "symlink_in_fixture")
    return files


def matrix(root, models, binaries, old, new, rollback, soak=None):
    root.mkdir()
    (root / "config.toml").write_text(CONFIG)
    if soak is None:
        source = root / "source"
        source.mkdir()
        for name, text in DOCUMENTS.items():
            (source / name).write_text(text)
        return measure_steps(root, source, models, binaries, old, new, rollback)

    # Always retain the attempted lane, even when it fails before indexing.
    # Only a verified candidate contributes top-level migration measurements.
    metrics = dict(index_runs={})
    try:
        steps = measure_steps(root, soak.resolve(strict=True), models, binaries, old, new, rollback, metrics)
        metrics.update(metrics["index_runs"]["upgrade"])
        check_soak(metrics)
        return steps
    finally:
        write(root.parent / "migration_soak_metrics.json", metrics)


def measure_steps(root, source, models, binaries, old, new, rollback, soak_metrics=None):
    files = corpus_files(source)
    sizes = {name: path.stat().st_size for name, path in files.items()}
    if soak_metrics is not None:
        soak_metrics["corpus_bytes"] = sum(sizes.values())
        require(soak_metrics["corpus_bytes"] >= SOAK_BYTES, "undersized_soak")
        require(all(name in files and files[name].read_bytes() == text.encode("utf-8")
                    for name, text in DOCUMENTS.items()),
                "missing_soak_judgments")
    hashes = {name: dsr.digest_file(path) for name, path in files.items()}
    write(root / "corpus.json", dict(sizes=sizes, sha256=hashes))
    steps = []
    # Search the predecessor in place before allowing a rebuild to conceal incompatibility.
    for step, version in (("baseline", old), ("open", new), ("upgrade", new),
                          ("restart1", new), ("restart2", new)):
        steps.append(observe(root, source, hashes, models, binaries[version], version, step,
                             build=step in ("baseline", "upgrade"),
                             index_runs=soak_metrics["index_runs"] if soak_metrics is not None else None,
                             quality=steps[-1]["quality_embedder"] if steps else None))
    if rollback:
        copy = root / "isolated"
        copy.mkdir()
        shutil.copyfile(root / "config.toml", copy / "config.toml")
        shutil.copytree(root / "store", copy / "store")
        steps.append(observe(copy, source, hashes, models, binaries[old], old, "rollback",
                             build=False, quality=steps[-1]["quality_embedder"]))
        require(snapshot(root / "store", hashes) == steps[2]["state"], "rollback_touched_original")
    validate_steps(steps, rollback)
    require(corpus_files(source) == files
            and all(dsr.digest_file(files[name]) == digest for name, digest in hashes.items()), "source_drift")
    return steps


def check_catalog(root, models, binaries, old, new, rollback):
    root.mkdir()
    (root / "config.toml").write_text("[indexing]\nfast_window_max_per_file = 1\n" + CONFIG)
    source = root / "source"
    source.mkdir()
    documents = {"base.md": DOCUMENTS["fruit.md"]}
    (source / "base.md").write_text(documents["base.md"], encoding="utf-8")
    previous = None
    for step, version in (("baseline", old), ("upgrade", new), ("restart1", new), ("restart2", new)):
        current = catalog(root, source, models, binaries[version], step, documents)
        if previous is not None:
            require(previous[2].items() <= current[2].items(), "catalog_row_loss")
            require(previous[1][-1] <= current[1][-1], "catalog_downgrade")
            if step.startswith("restart"):
                require(previous[:2] == current[:2], "non_idempotent_schema")
        previous = current
    if rollback:
        isolated = root / "isolated"
        isolated.mkdir()
        shutil.copyfile(root / "config.toml", isolated / "config.toml")
        # The index binds the absolute source root. Preserve the generated
        # inputs and put their disposable copy at that same path. Never
        # force a new corpus or change the predecessor's sentinel.
        retained = root / "retained-source"
        source.rename(retained)
        shutil.copytree(retained, source)
        store = root / "store"
        original = {path: dsr.digest_file(path) for path in store.rglob("*") if path.is_file()}
        shutil.copytree(store, isolated / "store")
        rolled = catalog(isolated, source, models, binaries[old], "rollback", documents.copy())
        require(original == {path: dsr.digest_file(path) for path in store.rglob("*") if path.is_file()},
                "rollback_touched_original")
        require(current[:2] == rolled[:2] and current[2].items() <= rolled[2].items(),
                "upgrade.migration.rollback_verification_failed")
    return current[1][-1][0]


def check_soak(metrics):
    require(metrics is not None, "missing_soak")
    require(type(metrics.get("corpus_bytes")) is int and metrics["corpus_bytes"] >= SOAK_BYTES
            and finite_score(metrics.get("seconds")) and 0 < metrics["seconds"] <= 1800
            and type(metrics.get("peak_bytes")) is int and 0 < metrics["peak_bytes"] <= 8 * 1024**3,
            "upgrade.migration.soak_budget_exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="published fsfs version without v prefix")
    parser.add_argument("--releases", required=True, type=Path, help="GitHub tag records and dist/ archives")
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new private output directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="run all small paths without release qualification")
    mode.add_argument("--soak", type=Path, help="read-only fixture directory with at least 2 GiB of documents")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.soak and out.is_relative_to(args.soak.resolve()):
        parser.exit(1, "output_inside_corpus\n")
    out.mkdir(mode=0o700)
    replay = [str(Path(__file__).resolve()), "--version", args.version,
              "--releases", str(args.releases.resolve()), "--models", str(args.models.resolve()),
              "--out", str(out) + "-replay"]
    replay.extend(["--smoke"] if args.smoke else ["--soak", str(args.soak.resolve())])
    (out / "migration_replay_command.txt").write_text(shlex.join([sys.executable, "-B", *replay]) + "\n")
    results, quality, invariants = {}, {}, {}
    status = 1
    try:
        require(platform.system() == "Linux" and platform.machine() == "x86_64", "wrong_target")
        models = args.models.resolve(strict=True)
        versions = releases(args.releases, args.version)
        verifier = dsr.MinisignVerifier("minisign")
        binaries = {v: install(args.releases, out, v, verifier) for v in versions}
        new = versions[-1]
        schemas = set()
        for lane, old in zip(("fresh", "n-1", "n-2"), reversed(versions)):
            try:
                steps = matrix(out / lane, models, binaries, old, new, lane == "n-1")
                quality[lane] = {s["step"]: s["ndcg"] for s in steps}
                schema = check_catalog(out / f"{lane}-db", models, binaries, old, new, lane == "n-1")
                schemas.add(schema)
                invariants[lane] = dict(schema=schema, manifests=[s["state"]["manifest"] for s in steps])
                results[lane] = dict(source=old, candidate=new, passed=True)
            except (Failure, OSError, ValueError, KeyError, TypeError, OverflowError,
                    sqlite3.Error, subprocess.SubprocessError) as exc:
                results[lane] = dict(source=old, candidate=new, passed=False, reason=str(exc))
            print(lane, results[lane], flush=True)
        require(all(r["passed"] for r in results.values()), "upgrade.migration.matrix_failed")
        require(len(schemas) == 1, "catalog_schema_disagreement")
        if args.smoke:
            results["soak"] = dict(passed=None, reason="unrun")
            status = 2
        else:
            results["soak"] = dict(passed=False)
            matrix(out / "soak", models, binaries, versions[1], new, False, args.soak)
            results["soak"] = dict(passed=True)
            status = 0
    except (Failure, OSError, ValueError, KeyError, TypeError, OverflowError, subprocess.SubprocessError, ProbeError,
            tarfile.TarError, dsr.ReleaseError) as exc:
        results["failure"] = str(exc)
        if "soak" in results:
            results["soak"]["reason"] = str(exc)
        print(exc, file=sys.stderr)
    finally:
        write(out / "migration_matrix_report.json", dict(target=TARGET, results=results, passed=status == 0))
        write(out / "migration_quality_regression.json", quality)
        write(out / "migration_invariants_report.json", invariants)
    return status


if __name__ == "__main__":
    sys.exit(main())
