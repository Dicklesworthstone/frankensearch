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


def snapshot(store, members):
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
    expected_keys = sorted(members)
    for tier in ("vector", "lexical"):
        name = f"{tier}/index_manifest.json"
        require(name in hashes, "missing_manifest")
        keys = sorted(item["file_key"] for item in read(root / name, expected=hashes[name]))
        require(keys == expected_keys, "corpus_coverage")
    require({"vector/index.fsvi", "vector/quality.fsvi"} <= hashes.keys()
            and any(key.endswith(".fslx") for key in hashes), "missing_index")
    require(pointer.read_bytes() == selection, "current_pointer_changed")
    return dict(generation=generation, manifest=digest,
                pointer=hashlib.sha256(selection).hexdigest(), files=hashes)


def environment(root, models, complete):
    return dict(PATH=os.environ["PATH"], HOME=str(root), TMPDIR=str(root),
                FRANKENSEARCH_MODEL_DIR=str(models), FRANKENSEARCH_ALLOW_DOWNLOAD="0",
                FRANKENSEARCH_OFFLINE="1", FRANKENSEARCH_CHECK_UPDATES="0",
                FSFS_COMPLETE_GENERATIONS=str(int(complete)), RAYON_NUM_THREADS="2", OMP_NUM_THREADS="2")


def arguments(root):
    return ["--config", str(root / "config.toml"), "--index-dir", str(root / "store"),
            "--offline", "--format", "json"]


def observe(root, source, members, models, binary, version, step, build):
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
        command = ["time", "-f", "%M", "-o", usage, "timeout", "-k", "5",
                   str(deadline), binary, *args, *arguments(root)]
        start = time.monotonic()
        result = subprocess.run(command, cwd=root, env=environment(root, models, True),
                                capture_output=True, timeout=deadline + 15)
        runtime = time.monotonic() - start
        stdout = receipt / f"{name}.out"
        stdout.write_bytes(result.stdout)
        (receipt / f"{name}.err").write_bytes(result.stderr)
        require(result.returncode == 0, f"{step}.{name}.exit_{result.returncode}")
        payload = read(stdout)
        require(payload["ok"] is True, f"{step}.{name}.failed")
        metrics[name] = dict(seconds=runtime, peak_bytes=int(usage.read_text()) * 1024)
        return payload["data"]

    if build:
        index = run("index", "index", str(source))
        require(index["generation_complete"] is True and index["discovered_files"] == len(members)
                and index["skipped_files"] == 0, "incomplete_index")
        for field in ("vector_generation", "quality_generation"):
            require(index[field]["is_hash_control"] is False, "missing_semantic_model")
    status = run("status", "status")
    require(status["version"] == version and status["index"]["exists"] is True, "status_version")
    config = run("config", "config", "list")
    warnings = [(d["field"], d["reason_code"]) for d in config["diagnostics"] if d["severity"] == "warn"]
    require(("search.legacy_check", "config.unknown_key.warning") in warnings
            and config["values"]["search"]["quality_timeout_ms"] == 30000, "config_drift")
    state = snapshot(store, members)
    hits = {}
    for number, query in enumerate(JUDGMENTS):
        result = run(f"query{number}", "search", query, "--no-daemon", "--limit", "10")
        require(result["phase"] == "refined" and result["query"] == query, "no_refinement")
        paths = [hit["path"] for hit in result["hits"]]
        require(set(paths) <= members and len(paths) == result["returned_hits"], "unexpected_hits")
        hits[query] = paths
    require(state == snapshot(store, members), "read_changed_index")
    observation = dict(step=step, version=version, started_ns=started_ns, state=state,
                       metrics=metrics, warnings=warnings, hits=hits,
                       ndcg={q: ndcg(q, paths) for q, paths in hits.items()})
    write(receipt / "observation.json", observation)
    return observation


def catalog(root, source, models, binary, step):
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
                item.write_text(f"Catalog event {step} from the migration test.")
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
    for name, (preview, digest) in rows.items():
        require(Path(name).name == name and preview == (source / name).read_text()
                and len(digest) == 64, "catalog_content")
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


def matrix(root, models, binaries, old, new, rollback, soak=None):
    root.mkdir()
    (root / "config.toml").write_text(CONFIG)
    if soak is None:
        source = root / "source"
        source.mkdir()
        for name, text in DOCUMENTS.items():
            (source / name).write_text(text)
    else:
        source = soak
    files = {str(path.relative_to(source)): path for path in source.rglob("*") if path.is_file()}
    members = set(files)
    require(all(not path.is_symlink() for path in files.values()), "symlink_in_fixture")
    sizes = {name: path.stat().st_size for name, path in files.items()}
    if soak is not None:
        require(sum(sizes.values()) >= SOAK_BYTES, "undersized_soak")
        require(all(name in files and files[name].read_text() == text for name, text in DOCUMENTS.items()),
                "missing_soak_judgments")
    hashes = {name: dsr.digest_file(path) for name, path in files.items()}
    write(root / "corpus.json", dict(sizes=sizes, sha256=hashes))
    steps = []
    # Search the predecessor in place before allowing a rebuild to conceal incompatibility.
    for step, version in (("baseline", old), ("open", new), ("upgrade", new),
                          ("restart1", new), ("restart2", new)):
        steps.append(observe(root, source, members, models, binaries[version], version, step,
                             step in ("baseline", "upgrade")))
    if rollback:
        copy = root / "isolated"
        copy.mkdir()
        shutil.copyfile(root / "config.toml", copy / "config.toml")
        shutil.copytree(root / "store", copy / "store")
        steps.append(observe(copy, source, members, models, binaries[old], old, "rollback", False))
        require(snapshot(root / "store", members) == steps[2]["state"], "rollback_touched_original")
    validate_steps(steps, rollback)
    require(all(dsr.digest_file(files[name]) == digest for name, digest in hashes.items()), "source_drift")
    return steps, sum(sizes.values())


def check_catalog(root, models, binaries, old, new, rollback):
    root.mkdir()
    (root / "config.toml").write_text("[indexing]\nfast_window_max_per_file = 1\n" + CONFIG)
    source = root / "source"
    source.mkdir()
    (source / "base.md").write_text(DOCUMENTS["fruit.md"])
    previous = None
    for step, version in (("baseline", old), ("upgrade", new), ("restart1", new), ("restart2", new)):
        current = catalog(root, source, models, binaries[version], step)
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
        rolled = catalog(isolated, source, models, binaries[old], "rollback")
        require(original == {path: dsr.digest_file(path) for path in store.rglob("*") if path.is_file()},
                "rollback_touched_original")
        require(current[:2] == rolled[:2] and current[2].items() <= rolled[2].items(),
                "upgrade.migration.rollback_verification_failed")
    return current[1][-1][0]


def check_soak(metrics):
    require(metrics is not None, "missing_soak")
    require(metrics["corpus_bytes"] >= SOAK_BYTES and 0 < metrics["seconds"] <= 1800
            and 0 < metrics["peak_bytes"] <= 8 * 1024**3, "upgrade.migration.soak_budget_exceeded")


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
                steps, _ = matrix(out / lane, models, binaries, old, new, lane == "n-1")
                quality[lane] = {s["step"]: s["ndcg"] for s in steps}
                schema = check_catalog(out / f"{lane}-db", models, binaries, old, new, lane == "n-1")
                schemas.add(schema)
                invariants[lane] = dict(schema=schema, manifests=[s["state"]["manifest"] for s in steps])
                results[lane] = dict(source=old, candidate=new, passed=True)
            except (Failure, OSError, ValueError, KeyError, sqlite3.Error, subprocess.SubprocessError) as exc:
                results[lane] = dict(source=old, candidate=new, passed=False, reason=str(exc))
            print(lane, results[lane], flush=True)
        require(all(r["passed"] for r in results.values()), "upgrade.migration.matrix_failed")
        require(len(schemas) == 1, "catalog_schema_disagreement")
        if args.smoke:
            results["soak"] = dict(passed=None, reason="unrun")
            status = 2
        else:
            source = args.soak.resolve(strict=True)
            require(not out.is_relative_to(source), "output_inside_corpus")
            steps, size = matrix(out / "soak", models, binaries, versions[1], new, False, source)
            metrics = dict(corpus_bytes=size, **steps[2]["metrics"]["index"])
            write(out / "migration_soak_metrics.json", metrics)
            check_soak(metrics)
            results["soak"] = dict(passed=True)
            status = 0
    except (Failure, OSError, ValueError, KeyError, subprocess.SubprocessError, ProbeError,
            tarfile.TarError, dsr.ReleaseError) as exc:
        results["failure"] = str(exc)
        print(exc, file=sys.stderr)
    finally:
        write(out / "migration_matrix_report.json", dict(target=TARGET, results=results, passed=status == 0))
        write(out / "migration_quality_regression.json", quality)
        write(out / "migration_invariants_report.json", invariants)
    return status


if __name__ == "__main__":
    sys.exit(main())
