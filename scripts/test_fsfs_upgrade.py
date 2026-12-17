"""Failure controls for the published-binary migration runner."""

import hashlib
from pathlib import Path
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

    def test_snapshot_rejects_pointer_drift_during_membership_check(self):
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
        bundle = root / "FSFS-BUNDLE.json"
        upgrade.write(bundle, dict(generation=generation, files=files))
        digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
        pointer = store / "FSFS-CURRENT"
        frame = f"FSFS-COMPLETE-GENERATION-v1\n{generation}\n{digest}\n".encode()
        with pointer.open("xb") as stream:
            stream.write(frame)
        self.assertEqual(upgrade.snapshot(store, ["doc"])["pointer"], hashlib.sha256(frame).hexdigest())

        # Exercise drift deterministically between selection and receipt, without a sleep.
        class ChangingMembers:
            def __iter__(self):
                with pointer.open("ab") as stream:
                    stream.write(b"changed")
                yield "doc"

        with self.assertRaisesRegex(upgrade.Failure, "current_pointer_changed"):
            upgrade.snapshot(store, ChangingMembers())

        # Valid JSON with identical meaning must still match the attested bytes.
        with bundle.open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(upgrade.Failure, "manifest_digest"):
            upgrade.read(bundle, expected=digest, mismatch="manifest_digest")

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
                    dict(limit, peak_bytes=2**33 + 1), dict(limit, peak_bytes=0)):
            with self.subTest(metrics=bad), self.assertRaises(upgrade.Failure):
                upgrade.check_soak(bad)


if __name__ == "__main__":
    unittest.main()
