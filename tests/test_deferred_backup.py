"""Deferred Drive backups for the LLM campaign: the GPU container never runs rclone; a CPU
function uploads completed rounds afterwards (idempotent, verified, incomplete rounds skipped)."""
import ast
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sciloop import storage
from tests.llm_helpers import PROJECT


def _cfg(root):
    return SimpleNamespace(paths=SimpleNamespace(root=root), storage=SimpleNamespace(drive_remote="gdrive:X"))


class TestBackupCompletedRounds(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.exp = self.root / "active_learning" / "llm_s0"
        for r, complete in ((1, True), (2, True), (3, False)):
            rd = self.exp / f"round_{r:02d}"
            (rd / "llm").mkdir(parents=True)
            (rd / "selected.csv").write_text("material_id\n")
            if complete:
                (rd / "round_complete.json").write_text("{}")
        self.calls = []

    def fake_backup(self, local, remote, *, log_path=None):
        self.calls.append((Path(local).name, remote))
        with open(log_path, "a") as f:
            f.write(json.dumps({"local": str(local), "remote": remote, "verified": True}) + "\n")

    def test_uploads_completed_unverified_rounds_only_and_is_idempotent(self):
        cfg = _cfg(self.root)
        commits = []
        rep = storage.backup_completed_rounds(cfg, self.exp, backup_fn=self.fake_backup,
                                              commit_fn=lambda: commits.append(1))
        self.assertEqual(rep["uploaded"], ["round_01", "round_02"])            # round_03 incomplete
        self.assertEqual(self.calls, [("round_01", "gdrive:X/active_learning/llm_s0/round_01"),
                                      ("round_02", "gdrive:X/active_learning/llm_s0/round_02")])
        self.assertEqual(len(commits), 2)
        rep2 = storage.backup_completed_rounds(cfg, self.exp, backup_fn=self.fake_backup)
        self.assertEqual(rep2["uploaded"], [])
        self.assertEqual(rep2["already_verified"], ["round_01", "round_02"])
        self.assertEqual(len(self.calls), 2)

    def test_remote_layout_matches_baseline_runner(self):
        rd = self.exp / "round_02"
        self.assertEqual(storage.round_remote(_cfg(self.root), rd), "gdrive:X/active_learning/llm_s0/round_02")

    def test_unverified_log_entry_is_retried(self):
        log = self.exp / "backup_log.jsonl"
        log.write_text(json.dumps({"remote": "gdrive:X/active_learning/llm_s0/round_01", "verified": False}) + "\n")
        rep = storage.backup_completed_rounds(_cfg(self.root), self.exp, backup_fn=self.fake_backup)
        self.assertIn("round_01", rep["uploaded"])

    def test_failed_upload_raises_and_is_not_logged(self):
        def failing(local, remote, *, log_path=None):
            raise storage.BackupError("rclone failed")
        with self.assertRaises(storage.BackupError):
            storage.backup_completed_rounds(_cfg(self.root), self.exp, backup_fn=failing)
        self.assertEqual(storage.verified_remotes(self.exp / "backup_log.jsonl"), set())

    def test_deferred_backup_runs_no_command(self):
        with mock.patch("subprocess.run", side_effect=AssertionError("rclone on GPU")):
            storage.deferred_backup(self.exp / "round_01", "gdrive:X/r", log_path=self.exp / "backup_log.jsonl")
        self.assertFalse((self.exp / "backup_log.jsonl").exists())


class TestModalEntryPoints(unittest.TestCase):
    def setUp(self):
        self.tree = ast.parse((PROJECT / "modal_llm.py").read_text())
        self.fns = {n.name: n for n in self.tree.body if isinstance(n, ast.FunctionDef)}

    def _deco(self, name):
        d = next(d for d in self.fns[name].decorator_list if isinstance(d, ast.Call))
        return {k.arg: ast.unparse(k.value) for k in d.keywords}

    def test_gpu_experiment_defers_backup(self):
        body = ast.unparse(self.fns["experiment"])
        self.assertIn("backup_fn=deferred_backup", body)
        self.assertEqual(self._deco("experiment")["gpu"], "'A100-40GB'")

    def test_backup_function_is_cpu_and_has_no_api_key(self):
        kw = self._deco("backup_experiment")
        self.assertNotIn("gpu", kw)
        self.assertIn("gdrive-rclone", kw["secrets"])
        self.assertNotIn("openrouter", kw["secrets"])
        self.assertNotIn("SECRETS", kw["secrets"])
        body = ast.unparse(self.fns["backup_experiment"])
        self.assertIn("backup_completed_rounds", body)
        self.assertIn("require_greedy_env=False", body)

    def test_campaign_backs_up_even_after_failure(self):
        fn = self.fns["campaign"]
        tries = [n for n in ast.walk(fn) if isinstance(n, ast.Try)]
        self.assertEqual(len(tries), 1)
        self.assertIn("experiment.remote", ast.unparse(tries[0].body))
        self.assertIn("backup_experiment.remote", ast.unparse(tries[0].finalbody))
        self.assertIn("confirm", ast.unparse(fn.args))


if __name__ == "__main__":
    unittest.main()
