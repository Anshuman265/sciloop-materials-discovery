"""CPU tests for experiment orchestration: resume, duplicates, oracle log, guards."""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from sciloop.loop import ExperimentError, ExperimentRunner
from sciloop.oracle import Oracle
from sciloop.storage import backup_dir
from tests.helpers import K, N_SEED, ROUNDS, StubCompute, make_root, small_config, wbm_stub


def tree_digest(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


class LoopTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ids, self.lab = make_root(self.tmp)
        self.cfg = small_config(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def runner(self, policy="hybrid", stub=None, **kw):
        stub = stub or StubCompute()
        r = ExperimentRunner(self.cfg, policy, wbm=wbm_stub(self.ids), oracle_lookup=self.lab,
                             predict_fn=stub.predict, train_fn=stub.train, **kw)
        return r, stub

    def log(self, policy):
        p = self.cfg.paths.experiment(policy) / "oracle_reveals.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()]


class TestFullRun(LoopTestBase):
    def test_all_rounds_complete_and_consistent(self):
        for policy in ["random", "uncertainty", "hybrid"]:
            with self.subTest(policy=policy):
                r, stub = self.runner(policy)
                r.run()
                exp = self.cfg.paths.experiment(policy)
                seen = set(pd.read_csv(self.tmp / "initial_labeled_seed.csv").material_id)
                for rn in range(1, ROUNDS + 1):
                    rd = exp / f"round_{rn:02d}"
                    meta = json.loads((rd / "round_complete.json").read_text())
                    self.assertEqual(meta["total_queried"], N_SEED + rn * K)
                    sel = pd.read_csv(rd / "selected.csv").material_id.tolist()
                    self.assertFalse(set(sel) & seen)
                    seen |= set(sel)
                    # marker is the newest round output
                    newest = max((p for p in rd.iterdir() if p.name != "round_complete.json"),
                                 key=lambda p: p.stat().st_mtime_ns)
                    self.assertLessEqual(newest.stat().st_mtime_ns,
                                         (rd / "round_complete.json").stat().st_mtime_ns)
                self.assertEqual(len(seen), N_SEED + ROUNDS * K)
                self.assertEqual([e["round"] for e in self.log(policy)], [1, 2, 3])
                self.assertEqual(stub.predict_calls[0], len(self.ids) - N_SEED - K)  # round 2 pool

    def test_round1_imports_recorded_selection(self):
        r, _ = self.runner("uncertainty")
        r.run(rounds=[1])
        rd = self.cfg.paths.round_dir("uncertainty", 1)
        rec = pd.read_csv(self.tmp / "round_01_uncertainty_selected.csv").material_id.tolist()
        self.assertEqual(pd.read_csv(rd / "selected.csv").material_id.tolist(), rec)
        self.assertIn("imported", self.log("uncertainty")[0]["source"])

    def test_round1_mismatch_refused(self):
        p = self.tmp / "round_01_hybrid_selected.csv"
        df = pd.read_csv(p); df.loc[0, "material_id"], df.loc[1, "material_id"] = df.loc[1, "material_id"], df.loc[0, "material_id"]
        df.to_csv(p, index=False)
        r, _ = self.runner("hybrid")
        with self.assertRaises(ExperimentError):
            r.run(rounds=[1])


class TestResume(LoopTestBase):
    def test_crash_mid_training_resumes_without_reselecting(self):
        ref_root = Path(tempfile.mkdtemp())
        try:
            # uninterrupted reference run in a separate root
            ids, lab = make_root(ref_root)
            ref_cfg = small_config(ref_root)
            ref_stub = StubCompute()
            ExperimentRunner(ref_cfg, "hybrid", wbm=wbm_stub(ids), oracle_lookup=lab,
                             predict_fn=ref_stub.predict, train_fn=ref_stub.train).run()

            r, stub = self.runner("hybrid", stub=StubCompute(fail_at=(2, 2)))
            with self.assertRaises(RuntimeError):
                r.run()
            rd2 = self.cfg.paths.round_dir("hybrid", 2)
            self.assertTrue((rd2 / "selection_complete.json").exists())
            self.assertFalse((rd2 / "round_complete.json").exists())
            self.assertEqual(stub.train_calls[-2:], [(2, 0), (2, 1)])

            r2, stub2 = self.runner("hybrid")
            r2.run()
            self.assertEqual(stub2.predict_calls, [len(self.ids) - N_SEED - 2 * K])  # only round 3 predicted
            self.assertEqual(stub2.train_calls[:3], [(2, 2), (2, 3), (2, 4)])
            self.assertEqual([e["round"] for e in self.log("hybrid")], [1, 2, 3])  # no duplicate reveal

            for rn in range(1, ROUNDS + 1):
                a = pd.read_csv(self.cfg.paths.round_dir("hybrid", rn) / "selected.csv").material_id.tolist()
                b = pd.read_csv(ref_cfg.paths.round_dir("hybrid", rn) / "selected.csv").material_id.tolist()
                self.assertEqual(a, b, f"round {rn} differs from uninterrupted run")
        finally:
            shutil.rmtree(ref_root)

    def test_crash_before_stage_marker_does_not_double_log(self):
        r, _ = self.runner("random", stub=StubCompute(fail_at=(2, 0)))
        with self.assertRaises(RuntimeError):
            r.run()
        rd2 = self.cfg.paths.round_dir("random", 2)
        (rd2 / "selection_complete.json").unlink()          # as if the crash came before the marker
        r2, stub2 = self.runner("random")
        r2.run()
        self.assertEqual([e["round"] for e in self.log("random")], [1, 2, 3])

    def test_completed_rounds_untouched_on_rerun(self):
        r, _ = self.runner("uncertainty")
        r.run(rounds=[1, 2])
        before = {n: tree_digest(self.cfg.paths.round_dir("uncertainty", n)) for n in (1, 2)}
        r2, stub2 = self.runner("uncertainty")
        r2.run()
        after = {n: tree_digest(self.cfg.paths.round_dir("uncertainty", n)) for n in (1, 2)}
        self.assertEqual(before, after)
        self.assertTrue(all(c[0] == 3 for c in stub2.train_calls))

    def test_completed_round_cannot_be_rerun(self):
        r, _ = self.runner("hybrid")
        r.run(rounds=[1])
        with self.assertRaises(ExperimentError):
            r.run_round(1, set(), "x")


class TestCommitHook(LoopTestBase):
    def test_commit_after_every_durable_stage(self):
        events = []
        r, _ = self.runner("hybrid", commit_fn=lambda: events.append(1))
        r.run(rounds=[1])
        # selection stage + 5 members + round_complete (backup disabled in tests)
        self.assertEqual(len(events), 1 + 5 + 1)


class TestBackupResume(LoopTestBase):
    def test_interrupted_backup_is_retried_on_rerun(self):
        calls, fail = [], {"on": True}

        def backup(local, remote, log_path):
            if fail["on"] and remote.endswith("round_02"):
                raise RuntimeError("client disconnected during rclone")
            calls.append(remote)
            with open(log_path, "a") as f:
                f.write(json.dumps({"remote": remote, "verified": True}) + "\n")

        r, _ = self.runner("hybrid", backup_fn=backup)
        with self.assertRaises(RuntimeError):
            r.run()
        self.assertTrue((self.cfg.paths.round_dir("hybrid", 2) / "round_complete.json").exists())
        fail["on"] = False
        r2, stub2 = self.runner("hybrid", backup_fn=backup)
        r2.run()
        self.assertEqual([c.rsplit("/", 1)[1] for c in calls], ["round_01", "round_02", "round_03"])
        self.assertEqual(stub2.train_calls[0][0], 3)          # round 2 not retrained
        r3, _ = self.runner("hybrid", backup_fn=backup)
        r3.run()                                              # nothing missing: no new backups
        self.assertEqual(len(calls), 3)


class TestGuards(LoopTestBase):
    def test_greedy_frozen(self):
        with self.assertRaises(ExperimentError):
            self.runner("greedy")

    def test_next_round_dir_blocks_incomplete_round(self):
        r, _ = self.runner("hybrid")
        r.run(rounds=[1])
        self.cfg.paths.round_dir("hybrid", 3).mkdir(parents=True)
        with self.assertRaises(ExperimentError):
            r.run()

    def test_skipping_rounds_refused(self):
        r, _ = self.runner("hybrid")
        with self.assertRaises(ExperimentError):
            r.run(rounds=[2])

    def test_config_change_refused(self):
        r, _ = self.runner("hybrid")
        r.run(rounds=[1])
        (self.cfg.paths.experiment("hybrid") / "config_snapshot.toml").write_text("# edited\n")
        r2, _ = self.runner("hybrid")
        with self.assertRaises(ExperimentError):
            r2.run()

    def test_duplicate_across_rounds_detected(self):
        r, _ = self.runner("hybrid")
        r.run(rounds=[1, 2])
        p1 = self.cfg.paths.round_dir("hybrid", 1) / "revealed.csv"
        p2 = self.cfg.paths.round_dir("hybrid", 2) / "revealed.csv"
        df2 = pd.read_csv(p2)
        df2.loc[0, "material_id"] = pd.read_csv(p1).material_id.iloc[0]
        df2.to_csv(p2, index=False)
        r2, _ = self.runner("hybrid")
        with self.assertRaises(ExperimentError):
            r2.run()


class TestOracle(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.lookup = {f"m{i}": float(i) for i in range(10)}

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_reveal_rules(self):
        o = Oracle(self.lookup, self.tmp / "log.jsonl", ["m0", "m1"])
        self.assertEqual(set(o.revealed_lookup()), {"m0", "m1"})
        df = o.reveal(["m2", "m3"], policy="p", round_number=1, source="t")
        self.assertEqual(df.oracle_target.tolist(), [2.0, 3.0])
        self.assertEqual(set(o.revealed_lookup()), {"m0", "m1", "m2", "m3"})
        with self.assertRaises(AssertionError):
            o.reveal(["m3", "m4"], policy="p", round_number=2, source="t")    # m3 already revealed
        with self.assertRaises(AssertionError):
            o.reveal(["m5", "m5"], policy="p", round_number=2, source="t")    # duplicate
        o2 = Oracle(self.lookup, self.tmp / "log.jsonl", ["m0", "m1"])
        with self.assertRaises(RuntimeError):
            o2.reveal(["m6", "m7"], policy="p", round_number=1, source="t")  # round 1 logged with other IDs
        o2.reveal(["m2", "m3"], policy="p", round_number=1, source="t")      # identical resume: allowed
        self.assertEqual(len((self.tmp / "log.jsonl").read_text().splitlines()), 1)


class TestStorage(unittest.TestCase):
    def test_copy_then_check_never_sync(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            calls = []

            def fake(cmd, **kw):
                calls.append(cmd)
                return mock.Mock(returncode=0, stderr="")

            backup_dir(tmp, "gdrive:X/round_01", log_path=tmp / "b.jsonl", runner=fake)
            self.assertEqual([c[1] for c in calls], ["copy", "check"])
            self.assertIn("--immutable", calls[0])
            self.assertIn("--one-way", calls[1])
            self.assertFalse(any("sync" in c for c in calls))
        finally:
            shutil.rmtree(tmp)

    def test_runner_invokes_backup_with_mirrored_path(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            ids, lab = make_root(tmp)
            cfg = small_config(tmp)
            seen = []
            stub = StubCompute()
            ExperimentRunner(cfg, "random", wbm=wbm_stub(ids), oracle_lookup=lab,
                             predict_fn=stub.predict, train_fn=stub.train,
                             backup_fn=lambda local, remote, log_path: seen.append(remote)).run(rounds=[1])
            self.assertEqual(seen, [f"{cfg.storage.drive_remote}/active_learning/random/round_01"])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
