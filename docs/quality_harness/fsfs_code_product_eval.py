#!/usr/bin/env python3
"""Code-search quality through the real fsfs product path, judged by this repo's history.

A query is a closed bead's title (natural language written before the fix); its relevant
documents are the Rust files changed by commits whose message names that bead. Beads touching
more than six files, titles under five words, and bead/GH identifiers in the text are dropped.
`code_queries.jsonl` is the frozen set used for the September 2026 fsfs ranking work (253
queries, built 2026-09-25; every relevant path is tracked at be75d713). Standard library
only; serving, metrics and the paired bootstrap come from fsfs_beir_product_eval.py.

  fsfs_code_product_eval.py materialize --rev REV --out TREE
  fsfs index TREE --index-dir IDX --config CFG --format json
  fsfs_code_product_eval.py ablate --fsfs BIN --tree TREE --index-dir IDX --config CFG
  fsfs_code_product_eval.py rerank --fsfs BIN --tree TREE --index-dir IDX --config CFG
  fsfs_code_product_eval.py compare --tree TREE --arm LABEL BIN IDX CFG --arm ...
  fsfs_code_product_eval.py build --out QUERIES    # regenerate the set from history

`materialize` writes the Rust files tracked under crates/ and frankensearch/ at REV
to a new directory. Use a fresh destination for `build` too.
`ablate` compares lexical_only, the full-mode Initial payload and Refined (limit 100).
`rerank` compares Refined with the applied cross-encoder at limit 10.
`compare` pairs every arm with the first; each arm names its binary, so the same call serves
a two-binary A/B on one index and a one-binary comparison of indexes. When a change should be
neutral somewhere, add that control arm (or the baseline twice as an A/A) and require 0.0000.
Relevance is binary; nDCG@10, MRR@10 and Recall@100 as in fsfs_beir_product_eval.py. Set
`[search] quality_timeout_ms` high so host load does not decide which queries refine.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fsfs_beir_product_eval as product  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FROZEN = os.path.join(HERE, "code_queries.jsonl")
BEAD = re.compile(r"\bbd-[a-z0-9]+(?:\.[0-9]+)*\b")


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], check=True, capture_output=True, text=True).stdout


def rust_files(rev):
    listed = git("ls-tree", "-r", "--name-only", rev, "--", "crates", "frankensearch").split("\n")
    return [path for path in listed if path.endswith(".rs")]


def materialize(args):
    files = rust_files(args.rev)
    os.makedirs(args.out, exist_ok=False)
    for path in files:
        target = os.path.join(args.out, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        blob = subprocess.run(["git", "-C", ROOT, "show", f"{args.rev}:{path}"],
                              check=True, capture_output=True).stdout
        with open(target, "xb") as handle:
            handle.write(blob)
    print(f"{len(files)} files at {git('rev-parse', '--short', args.rev).strip()} -> {args.out}")


def build(args):
    corpus = set(rust_files(args.rev))
    touched = {}
    log = git("log", "--format=%x01%H%x00%s%n%b%x00", "--name-only", args.rev)
    for record in log.split("\x01")[1:]:
        head, _, rest = record.partition("\x00")
        message, _, files = rest.partition("\x00")
        changed = {path for path in files.split("\n") if path in corpus}
        for bead in set(BEAD.findall(head + "\n" + message)):
            touched.setdefault(bead, set()).update(changed)
    titles = {}
    with open(os.path.join(ROOT, ".beads", "issues.jsonl")) as issues:
        for line in issues:
            bead = json.loads(line)
            if bead.get("status") == "closed":
                titles[bead["id"]] = bead["title"]
    rows = []
    for bead, files in sorted(touched.items()):
        if bead not in titles or not 1 <= len(files) <= 6:
            continue
        query = BEAD.sub(" ", titles[bead])
        query = re.sub(r"\b(GH|gh)\s*#?\d+\b|#\d+\b", " ", query)
        query = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", query)
        query = re.sub(r"\s+", " ", query).strip(" :-")
        if len(query.split()) >= 5:
            rows.append({"id": bead, "query": query, "relevant": sorted(files)})
    with open(args.out, "x") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    print(f"{len(rows)} queries over {len(corpus)} files")


def load(path):
    with open(path) as handle:
        rows = [json.loads(line) for line in handle]
    for row in rows:
        relevant = row["relevant"]
        if (not isinstance(relevant, list) or len(relevant) != len(set(relevant))
                or any(not isinstance(p, str) or not p.strip() for p in relevant)):
            raise product.InvalidRun("invalid_relevant_documents")
    return ({row["id"]: row["query"] for row in rows},
            [row["id"] for row in rows],
            {row["id"]: {p: 1 for p in row["relevant"]} for row in rows})


def code_sources(tree, qrels):
    """Match the dedicated materialized tree, including unjudged distractors."""
    root = Path(tree)
    if not root.is_dir():
        raise product.InvalidRun("missing_code_tree")
    sources = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise product.InvalidRun("invalid_code_file")
        if path.is_dir():
            continue
        if not path.is_file():
            raise product.InvalidRun("invalid_code_file")
        data = path.read_bytes()
        # fsfs omits blank sources, including test_api.rs in be75d713.
        if data.strip():
            sources[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
    if any(rel.keys() - sources.keys() for rel in qrels.values()):
        raise product.InvalidRun("missing_judged_source")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("materialize")
    m.add_argument("--rev", default="HEAD")
    m.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rev", default="HEAD")
    b.add_argument("--out", required=True)
    for command in ("ablate", "rerank"):
        a = sub.add_parser(command)
        a.add_argument("--delivered", action="store_true")
        for flag in ("--fsfs", "--tree", "--index-dir", "--config"):
            a.add_argument(flag, required=True)
        a.add_argument("--queries", default=FROZEN)
    c = sub.add_parser("compare")
    c.add_argument("--delivered", action="store_true")
    c.add_argument("--tree", required=True)
    c.add_argument("--queries", default=FROZEN)
    c.add_argument("--arm", nargs=4, action="append", required=True,
                   metavar=("LABEL", "FSFS", "INDEX_DIR", "CONFIG"),
                   help="repeat; the first arm is the baseline every other arm is paired with")
    args = parser.parse_args()
    if args.command == "compare" and len(args.arm) < 2:
        parser.error("compare needs at least two --arm")
    if args.command in ("build", "materialize"):
        try:
            return {"materialize": materialize, "build": build}[args.command](args)
        except FileExistsError:
            parser.error("output already exists, choose a fresh destination")

    product.run(args, lambda: load(args.queries), str, lambda qrels: code_sources(args.tree, qrels))


if __name__ == "__main__":
    main()
