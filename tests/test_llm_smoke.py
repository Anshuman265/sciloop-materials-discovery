"""S2 LLM smoke harness on a CPU miniature root (stub planner, stub compute; no API, no GPU)."""
import ast
import hashlib
import json
import re
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch

from sciloop import smoke as sm
from sciloop.config import load_config
from sciloop.llm_controller import smoke as lsm
from sciloop.llm_controller.metadata import load_controller_metadata
from sciloop.llm_controller.planner import OpenRouterPlanner
from sciloop.loop import ExperimentRunner
from tests.helpers import K, N_SEED, N_WBM, StubCompute, wbm_stub
from tests.llm_helpers import LLM_CONFIG, PROJECT, make_llm_root

RUN_ID = "s2-test"
SMOKE_ROUNDS = 2


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.prod_sha = _sha(LLM_CONFIG)
        self.tmp = Path(tempfile.mkdtemp())
        self.scratch = self.tmp / "_smoke" / RUN_ID
        self.scratch.mkdir(parents=True)
        self.ids, self.lookup, meta, sha = make_llm_root(self.scratch)
        self.prod = load_config(LLM_CONFIG, root=self.scratch)
        with mock.patch.multiple(sm, N_CANDIDATES=N_WBM, N_SEED=N_SEED, K=K, N_ROUNDS=SMOKE_ROUNDS):
            toml = sm.write_smoke_toml(self.prod, self.scratch, RUN_ID)
            self.record = lsm.apply_llm_overrides(toml, self.prod, metadata_csv=meta, metadata_sha256=sha)
        # Test-only: never back up. (backup_fn=None means "use the default rclone backup" in the base
        # runner, so the scratch TOML itself must disable it; any backup attempt also raises.)
        text, n = re.subn(r"^backup = true", "backup = false", toml.read_text(), count=1, flags=re.M)
        assert n == 1
        toml.write_text(text)
        patcher = mock.patch("sciloop.loop.backup_dir", side_effect=AssertionError("backup attempted in a test"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.toml = toml
        self.compute = StubCompute()
        self.kw = {"wbm": wbm_stub(self.ids), "oracle_lookup": self.lookup,
                   "metadata": load_controller_metadata(meta, sha),
                   "predict_fn": self.compute.predict, "train_fn": self.compute.train}

    def tearDown(self):
        shutil.rmtree(self.tmp)
        self.assertEqual(_sha(LLM_CONFIG), self.prod_sha, "production LLM config changed")


class TestSmokeConfig(Base):
    def test_only_smoke_keys_differ_from_production(self):
        prod = tomllib.loads(LLM_CONFIG.read_text())
        smoke = tomllib.loads(self.toml.read_text())
        self.assertEqual(smoke["llm"]["min_quota"], 1)
        self.assertEqual(smoke["llm"]["min_n"], 3)
        self.assertEqual(smoke["budget"]["acquisition_size"], K)
        self.assertEqual(smoke["budget"]["n_rounds"], SMOKE_ROUNDS)
        self.assertEqual(smoke["training"]["epochs"], sm.EPOCHS)
        self.assertEqual(smoke["storage"]["drive_remote"], f"gdrive:ENM5310/_smoke/{RUN_ID}")
        allowed = {("paths", k) for k in ("root", "wbm_dir", "mp_dir", "pretrained_dir", "experiment_dir")} | \
                  {("storage", "drive_remote"), ("training", "epochs")} | \
                  {("storage", "backup")} | \
                  {("budget", k) for k in ("initial_seed", "acquisition_size", "n_rounds", "oracle_budget",
                                           "candidate_pool")} | \
                  {("llm", k) for k in ("min_quota", "min_n", "metadata_csv", "metadata_sha256")}
        # ("storage", "backup") is switched off by this test's setUp only (the S2 run backs up to _smoke/)
        diff = {(t, k) for t in prod for k in prod[t]
                if isinstance(prod[t], dict) and smoke[t].get(k) != prod[t][k]}
        self.assertTrue(diff <= allowed, diff - allowed)
        # prompts/schema-bearing settings, model, provider pinning and spend caps are untouched
        for k in ("model", "provider", "provider_prefs", "pricing", "spend", "max_tokens", "max_revisions",
                  "seed_predictions_csv"):
            self.assertEqual(smoke["llm"][k], prod["llm"][k], k)
        self.assertEqual(self.record["production"]["min_quota"], 5)
        self.assertEqual(self.record["production"]["min_n"], 10)
        self.assertTrue(json.loads((self.scratch / "smoke_overrides.json").read_text())["smoke"])

    def test_outputs_scoped_to_scratch(self):
        cfg = load_config(self.toml)
        self.assertEqual(cfg.paths.root, self.scratch)
        self.assertTrue(str(cfg.paths.experiment(lsm.POLICY)).startswith(str(self.scratch)))

    def test_seed_prediction_subset_is_byte_identical(self):
        prod_root = self.tmp / "prod"
        prod_root.mkdir()
        src = self.scratch / "wbm_ensemble_predictions.csv"
        shutil.copy(src, prod_root / src.name)
        keep = self.ids[:50].tolist()
        (self.scratch / "subset_ids.json").write_text(json.dumps({"candidates": keep}))
        n = lsm.subset_seed_predictions(load_config(LLM_CONFIG, root=prod_root), self.scratch)
        self.assertEqual(n, 50)
        out = pd.read_csv(src, dtype={"material_id": str})
        ref = pd.read_csv(prod_root / src.name, dtype={"material_id": str})
        self.assertEqual(out.material_id.tolist(), keep)
        pd.testing.assert_frame_equal(out, ref[ref.material_id.isin(keep)].reset_index(drop=True))


class TestCrashResumeVerify(Base):
    def test_crash_resume_replay_and_leakage(self):
        crash = lsm.run_stage(self.scratch, "crash", torch.device("cpu"), runner_kw=self.kw)
        self.assertTrue(crash["status"].startswith("interrupted"))
        self.assertEqual(crash["completed_rounds"], [1])
        self.assertEqual(crash["planner"]["kind"], "stub")
        self.assertFalse(crash["planner"]["is_llm"])
        self.assertEqual(crash["planner"]["rounds_called"], [1, 2])     # valid C0 plan, no revisions
        self.assertEqual(crash["oracle_log_rounds"], [1, 2])            # round 2 revealed before the crash
        rd2 = self.scratch / "experiments" / lsm.POLICY / "round_02"
        self.assertFalse((rd2 / "round_complete.json").exists())

        resume = lsm.run_stage(self.scratch, "resume", torch.device("cpu"), runner_kw=self.kw)
        self.assertEqual(resume["status"], "completed")
        self.assertEqual(resume["completed_rounds"], [1, 2])
        self.assertEqual(resume["planner"]["calls"], 0)                 # saved plan reused
        self.assertEqual(resume["preexisting_files_modified"], [])
        self.assertEqual(resume["oracle_log_rounds"], [1, 2])           # no second reveal

        rep = lsm.verify_controller(self.scratch, runner_kw=self.kw)
        self.assertTrue(rep["passed"], rep["errors"])
        self.assertEqual(rep["total_evaluations"], N_SEED + SMOKE_ROUNDS * K)
        for r in ("round_01", "round_02"):
            c = rep["rounds"][r]
            self.assertEqual(c["replay"], "identical")
            self.assertTrue(c["state_hash_consistent"])
            self.assertEqual(c["planner_kinds_logged"], ["stub"])
            self.assertEqual(c["plan_status"], "accepted")
            self.assertEqual(c["cost"]["usd_estimate"], 0)

    def test_verify_detects_tampered_selection(self):
        lsm.run_stage(self.scratch, "run", torch.device("cpu"), runner_kw=self.kw)
        sel = self.scratch / "experiments" / lsm.POLICY / "round_02" / "selected.csv"
        df = pd.read_csv(sel, dtype={"material_id": str})
        df.loc[0, "material_id"], df.loc[1, "material_id"] = df.loc[1, "material_id"], df.loc[0, "material_id"]
        df.to_csv(sel, index=False)
        rep = lsm.verify_controller(self.scratch, runner_kw=self.kw)
        self.assertFalse(rep["passed"])
        self.assertTrue(rep["rounds"]["round_02"]["replay"].startswith("FAILED"))


class TestNoApi(Base):
    def test_openrouter_call_is_blocked_inside_stage(self):
        seen = []

        def spy(self_, *a, **k):
            seen.append(1)
        with mock.patch.object(OpenRouterPlanner, "call", spy):
            with mock.patch.object(lsm.sm, "run_stage", lambda *a, **k: OpenRouterPlanner.call(None) or {}):
                with self.assertRaises(lsm.ApiCallForbidden):
                    lsm.run_stage(self.scratch, "run", torch.device("cpu"), runner_kw=self.kw)
        self.assertEqual(seen, [])

    def test_non_stub_planner_refused(self):
        fake = mock.Mock(kind="openrouter", is_llm=True)
        with mock.patch.object(lsm, "make_planner", return_value=fake):
            with self.assertRaises(RuntimeError):
                lsm.run_stage(self.scratch, "run", torch.device("cpu"), runner_kw=self.kw)

    def test_no_network_client_created(self):
        with mock.patch("openai.OpenAI", side_effect=AssertionError("client created")):
            rep = lsm.run_stage(self.scratch, "run", torch.device("cpu"), runner_kw=self.kw)
        self.assertEqual(rep["completed_rounds"], [1, 2])


class TestHarnessDefaultsAndEntryPoint(unittest.TestCase):
    def test_baseline_harness_defaults_unchanged(self):
        import inspect
        for fn in (sm.smoke_runner, sm.run_stage):
            p = inspect.signature(fn).parameters
            self.assertIs(p["runner_cls"].default, ExperimentRunner)
            self.assertIsNone(p["runner_kw"].default)

    def test_modal_entry_point(self):
        src = (PROJECT / "modal_llm.py").read_text()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "smoke")
        deco = next(d for d in fn.decorator_list if isinstance(d, ast.Call))
        kw = {k.arg: ast.unparse(k.value) for k in deco.keywords}
        self.assertEqual(kw["gpu"], "'A100-40GB'")
        self.assertNotIn("openrouter", kw["secrets"])
        self.assertNotIn("SECRETS", kw["secrets"])
        # The OpenRouter key goes only to the live planning entry points, never to the stub smoke test.
        tree = ast.parse(src)
        secrets = next(ast.unparse(n.value) for n in tree.body if isinstance(n, ast.Assign)
                       and getattr(n.targets[0], "id", None) == "SECRETS")
        self.assertIn("'openrouter-api-key'", secrets)
        live = {n.name: {k.arg: ast.unparse(k.value) for d in n.decorator_list if isinstance(d, ast.Call)
                         for k in d.keywords}.get("secrets") for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertEqual({k for k, v in live.items() if v == "SECRETS"}, {"preflight", "plan_dry_run", "experiment"})
        body = ast.unparse(fn)
        for needle in ("OPENROUTER_API_KEY", "require_greedy_env=True", "lsm.setup", "lsm.run_stage", "lsm.verify",
                       "'_smoke'"):
            self.assertIn(needle, body)


if __name__ == "__main__":
    unittest.main()
