"""Hypothesis verdicts (outcome criteria, separate from forecasts), schema completeness, config consistency."""
import hashlib
import json
import re
import unittest

import numpy as np
import pandas as pd

from sciloop.config import load_config
from sciloop.llm_controller.dsl import ATOM_KINDS
from sciloop.llm_controller.evaluate import evaluate_plan, forecast_metrics, outcome_verdict, wilson
from sciloop.llm_controller.prompts import SYSTEM_PROMPT
from sciloop.llm_controller.schema import (ACTION_SCHEMA, ALLOWED_CRITERIA, CRITERIA, HYPOTHESIS_SCHEMA,
                                           HYPOTHESIS_TYPES, api_schema, check_structure)
from tests.llm_helpers import LLM_CONFIG, PROJECT, F, atom, hyp, plan

TAU = 0.1
KW = dict(tau=TAU, min_n=10, alpha=0.05, conf=0.90)


def ys(hits, n):
    return np.array([0.0] * hits + [0.5] * (n - hits))


class TestVerdicts(unittest.TestCase):
    def test_forecast_inside_interval_is_not_support(self):
        """Correction 1: 6/12 hits; a 0.5 forecast lies inside the Wilson interval, but the
        hypothesis's own criterion (hit rate >= 0.8) is refuted."""
        y = ys(6, 12)
        lo, hi = wilson(6, 12)
        self.assertTrue(lo <= 0.5 <= hi)
        v = outcome_verdict({"metric": "hit_rate_at_least", "threshold": 0.8}, y, np.zeros(12), **KW)
        self.assertEqual(v["verdict"], "refuted")
        self.assertNotIn("forecast", json.dumps(v))           # verdict never reads a forecast

    def test_verdict_independent_of_forecast(self):
        y = ys(9, 12)
        out = []
        for p in (0.01, 0.75, 0.99):
            p_ = plan([hyp("H1", "exploit_family", F(), quota=12, p=p, thr=0.5)])
            picks = pd.DataFrame({"hypothesis_id": "H1", "fallback": False, "y": y,
                                  "predicted_e_above_hull": 0.0, "surrogate_p_stable": 0.7})
            ev = evaluate_plan(p_, picks, **KW)["hypotheses"][0]
            out.append(ev["outcome"]["verdict"])
            self.assertAlmostEqual(ev["forecast"]["llm_brier"], np.mean((p - (y <= TAU)) ** 2))
            self.assertAlmostEqual(ev["forecast"]["surrogate_brier"], np.mean((0.7 - (y <= TAU)) ** 2))
        self.assertEqual(len(set(out)), 1)

    def test_hit_rate_criteria(self):
        c = {"metric": "hit_rate_at_least", "threshold": 0.7}
        self.assertEqual(outcome_verdict(c, ys(12, 12), np.zeros(12), **KW)["verdict"], "supported")
        self.assertEqual(outcome_verdict(c, ys(9, 12), np.zeros(12), **KW)["verdict"], "inconclusive")
        self.assertEqual(outcome_verdict(c, ys(2, 12), np.zeros(12), **KW)["verdict"], "refuted")
        c = {"metric": "hit_rate_at_most", "threshold": 0.4}
        self.assertEqual(outcome_verdict(c, ys(0, 15), np.zeros(15), **KW)["verdict"], "supported")
        self.assertEqual(outcome_verdict(c, ys(14, 15), np.zeros(15), **KW)["verdict"], "refuted")

    def test_insufficient_observations_inconclusive(self):
        for metric, thr in (("hit_rate_at_least", 0.5), ("median_residual_below", 0.0),
                            ("median_abs_residual_at_least", 0.05)):
            v = outcome_verdict({"metric": metric, "threshold": thr}, ys(9, 9), np.ones(9), **KW)
            self.assertEqual(v["verdict"], "inconclusive")
            self.assertEqual(v["reason"], "insufficient_observations")

    def test_residual_criteria(self):
        mu = np.full(12, 0.3)
        below = {"metric": "median_residual_below", "threshold": -0.05}
        self.assertEqual(outcome_verdict(below, mu - 0.2, mu, **KW)["verdict"], "supported")
        self.assertEqual(outcome_verdict(below, mu + 0.2, mu, **KW)["verdict"], "refuted")
        mixed = mu + np.array([-0.2, 0.2] * 6)
        self.assertEqual(outcome_verdict(below, mixed, mu, **KW)["verdict"], "inconclusive")
        above = {"metric": "median_residual_above", "threshold": 0.0}
        self.assertEqual(outcome_verdict(above, mu + 0.1, mu, **KW)["verdict"], "supported")
        ab = {"metric": "median_abs_residual_at_least", "threshold": 0.1}
        self.assertEqual(outcome_verdict(ab, mixed, mu, **KW)["verdict"], "supported")
        self.assertEqual(outcome_verdict(ab, mu + 0.01, mu, **KW)["verdict"], "refuted")
        # exact sign-test p-value: 12/12 in one direction -> 0.5**12
        v = outcome_verdict(below, mu - 0.2, mu, **KW)
        self.assertAlmostEqual(v["p_support"], 0.5 ** 12)

    def test_fallback_excluded(self):
        p_ = plan([hyp("H1", "exploit_family", F(), quota=1)])
        picks = pd.DataFrame({"hypothesis_id": ["H1", "fallback"], "fallback": [False, True], "y": [0.0, 0.0],
                              "predicted_e_above_hull": 0.0, "surrogate_p_stable": 0.5})
        ev = evaluate_plan(p_, picks, **KW)
        self.assertEqual(ev["hypotheses"][0]["n_assigned"], 1)
        self.assertEqual(ev["fallback"], {"n": 1, "hits": 1})

    def test_forecast_metrics_separate(self):
        f = forecast_metrics(0.8, [0.6, 0.6], [0.0, 0.5], tau=TAU)
        self.assertAlmostEqual(f["llm_brier"], ((0.8 - 1) ** 2 + 0.8 ** 2) / 2)
        self.assertAlmostEqual(f["surrogate_gap"], 0.5 - 0.6)


class TestSchema(unittest.TestCase):
    def test_hypothesis_fields_complete_and_required(self):
        promised = {"id", "type", "claim", "revises", "filter", "ranking", "quota", "accept_overflow",
                    "forecast", "success_criterion", "selection_scope", "composition_scope",
                    "allowed_composition"}
        self.assertEqual(set(HYPOTHESIS_SCHEMA["properties"]), promised)
        self.assertEqual(set(HYPOTHESIS_SCHEMA["required"]), promised)
        crit = HYPOTHESIS_SCHEMA["properties"]["success_criterion"]
        self.assertEqual(crit["properties"]["metric"]["enum"], list(CRITERIA))
        self.assertEqual(set(ALLOWED_CRITERIA), set(HYPOTHESIS_TYPES))
        self.assertEqual(set(ACTION_SCHEMA["required"]), {"landscape_assessment", "hypotheses", "notebook"})

        def all_objects(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    yield node
                for v in node.values():
                    yield from all_objects(v)
            elif isinstance(node, list):
                for v in node:
                    yield from all_objects(v)
        for obj in all_objects(ACTION_SCHEMA):            # strict mode: closed objects, all keys required
            self.assertIs(obj["additionalProperties"], False)
            self.assertEqual(set(obj["required"]), set(obj["properties"]))

    def test_api_schema_has_only_supported_keywords(self):
        text = json.dumps(api_schema())
        for kw in ("minimum", "maximum", "maxLength", "minLength", "pattern", "maxItems", "minItems"):
            self.assertNotIn(f'"{kw}"', text)
        self.assertIn('"anyOf"', text)

    def test_structure_checks(self):
        good = plan([hyp("H1", "exploit_family", F([atom("mu_range", high=0.0)]), quota=10)])
        self.assertEqual(check_structure(good), [])
        bad = json.loads(json.dumps(good))
        del bad["hypotheses"][0]["success_criterion"]
        self.assertTrue(check_structure(bad))
        bad = json.loads(json.dumps(good))
        bad["hypotheses"][0]["fallbacks"] = "default"
        self.assertTrue(check_structure(bad))
        bad = json.loads(json.dumps(good))
        bad["hypotheses"][0]["forecast"]["hit_rate"] = 1.5
        self.assertTrue(check_structure(bad))
        bad = json.loads(json.dumps(good))
        bad["hypotheses"][0]["id"] = "hypothesis-1"
        self.assertTrue(check_structure(bad))

    def test_prompt_documents_every_kind_and_criterion(self):
        for name in list(ATOM_KINDS) + list(CRITERIA) + list(HYPOTHESIS_TYPES):
            self.assertIn(name, SYSTEM_PROMPT)
        self.assertNotRegex(SYSTEM_PROMPT, r"wbm-\d")


class TestConfig(unittest.TestCase):
    def test_baseline_config_untouched(self):
        sha = hashlib.sha256((PROJECT / "configs" / "sciloop.toml").read_bytes()).hexdigest()
        self.assertEqual(sha, "4952b1f662e4e6fd1819394b7f618a18ac5419562833ae8d78413a33a57f5edf")

    def test_shared_tables_identical(self):
        """Shared tables are copied verbatim; the only change is the documented 5-round budget."""
        base = (PROJECT / "configs" / "sciloop.toml").read_text()
        shared = base[:base.index("[policies.greedy]")]
        five = shared.replace(
            "n_rounds = 18\noracle_budget = 2000                         # initial_seed + n_rounds * acquisition_size",
            "n_rounds = 5                                 # LLM campaign: 5 rounds (baselines: 18; compared on their "
            "first 5)\noracle_budget = 700                          # initial_seed + n_rounds * acquisition_size "
            "= 200 + 5 * 100")
        self.assertNotEqual(five, shared)
        self.assertIn(five, LLM_CONFIG.read_text())
        a, b = load_config(), load_config(LLM_CONFIG)
        for f in ("paths", "model", "training", "normalization", "seeds"):
            self.assertEqual(getattr(a, f), getattr(b, f))
        for f in ("initial_seed", "acquisition_size", "candidate_pool", "mp_structures", "stability_threshold"):
            self.assertEqual(getattr(a.budget, f), getattr(b.budget, f))
        for p in ("greedy", "random", "uncertainty", "hybrid"):
            self.assertTrue(b.policy(p).frozen)

    def test_five_round_campaign_settings(self):
        b = load_config(LLM_CONFIG).budget
        self.assertEqual((b.initial_seed, b.n_rounds, b.acquisition_size, b.oracle_budget, b.stability_threshold),
                         (200, 5, 100, 700, 0.1))
        self.assertEqual(load_config().budget.n_rounds, 18)            # baseline config untouched
        pols = load_config(LLM_CONFIG).policies
        llm_arms = [k for k, v in pols.items() if v.planner == "openrouter"]
        self.assertEqual(llm_arms, ["llm_s0"])                          # one authorized LLM campaign

    def test_protocol_constants(self):
        llm = load_config(LLM_CONFIG).extensions["llm"]
        self.assertEqual(llm["max_revisions"], 2)
        self.assertEqual((llm["provider"], llm["base_url"], llm["model"], llm["api_key_env"]),
                         ("openrouter", "https://openrouter.ai/api/v1", "qwen/qwen4-max",
                          "OPENROUTER_API_KEY"))
        self.assertEqual(llm["model_snapshot"], "qwen/qwen4-max-20261115")
        self.assertEqual(llm["reasoning_effort"], "high")
        self.assertEqual(llm["provider_prefs"], {"require_parameters": True, "only": ["alibaba"],
                                                 "ignore": ["anthropic"], "allow_fallbacks": False})
        self.assertEqual(llm["pricing"]["model"], llm["model"])
        self.assertEqual([(r["input"], r["output"], r["cached_input"]) for r in llm["pricing"]["rates"]],
                         [(1.425, 4.275, 0.07125)])
        self.assertEqual((llm["spend"]["dry_run_max_usd"], llm["spend"]["campaign_max_usd"]), (1.20, 2.00))
        text = (PROJECT / "configs" / "sciloop_llm.toml").read_text().lower()
        for stale in ("gemini", "openrouter/auto", "openrouter/free", "google-genai"):
            self.assertNotIn(stale, text)
        self.assertNotIn('"anthropic/', text)                            # no Anthropic model configured
        self.assertNotIn("models", llm)                                   # no model fallback list
        self.assertNotIn('"fallbacks"', json.dumps(llm))                  # no fallback parameter of any kind
        self.assertIs(llm["provider_prefs"]["allow_fallbacks"], False)
        meta = PROJECT / llm["metadata_csv"]
        self.assertEqual(hashlib.sha256(meta.read_bytes()).hexdigest(), llm["metadata_sha256"])

    def test_pricing_must_match_model(self):
        import dataclasses
        from sciloop.loop import ExperimentError
        from sciloop.llm_controller.runner import LLMSettings
        cfg = load_config(LLM_CONFIG)
        for change in ({"model": "openai/gpt-oss-120b"},                # model changed, pricing not
                       {"model": "openrouter/free"},                      # automatic router refused
                       {"provider": "google-gemini"},                     # no other provider
                       {"provider_prefs": {"require_parameters": False, "only": ["baidu"], "allow_fallbacks": False}},
                       {"provider_prefs": {"require_parameters": True}},                       # provider not pinned
                       {"provider_prefs": {"require_parameters": True, "only": ["baidu"]}},    # fallbacks allowed
                       {"pricing": {"model": "baidu/ernie-5.5-flash-preview:free", "rates": [{"input": 1.0}]}},
                       {"model_snapshot": "qwen/qwen3.8-max-20260902"},                     # snapshot of another model
                       {"model_snapshot": "qwen/qwen4-max"}):                               # not a dated snapshot
            with self.subTest(change):
                llm = dict(cfg.extensions["llm"], **change)
                with self.assertRaises(ExperimentError):
                    LLMSettings.from_config(dataclasses.replace(cfg, extensions=dict(cfg.extensions, llm=llm)))

    def test_strict_schema_compatibility(self):
        from sciloop.llm_controller.planner import strict_schema_problems
        from sciloop.llm_controller.schema import ACTION_SCHEMA, api_schema, check_structure
        self.assertEqual(strict_schema_problems(api_schema()), [])
        self.assertTrue(strict_schema_problems(ACTION_SCHEMA))          # unstripped bounds would be rejected
        bad = {"type": "object", "additionalProperties": False, "required": ["a"],
               "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
        self.assertTrue(strict_schema_problems(bad))                   # optional property
        from tests.llm_helpers import test_plan
        self.assertEqual(check_structure(test_plan()), [])              # bounds still enforced in code

    def test_pinned_metadata_whitelist(self):
        from sciloop.llm_controller.metadata import FORBIDDEN_FIELDS, WHITELIST
        llm = load_config(LLM_CONFIG).extensions["llm"]
        cols = pd.read_csv(PROJECT / llm["metadata_csv"], nrows=5).columns
        self.assertEqual(tuple(cols), WHITELIST)
        self.assertFalse(set(cols) & set(FORBIDDEN_FIELDS))
        sample = pd.read_csv(PROJECT / llm["metadata_csv"], nrows=2000).to_csv()
        self.assertIsNone(re.search(r"e_above_hull|e_form|bandgap", sample))


if __name__ == "__main__":
    unittest.main()
