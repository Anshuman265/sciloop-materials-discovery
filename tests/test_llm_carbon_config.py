"""Gemini 4 Carbon arm (configs/sciloop_llm_carbon.toml): exact endpoint-tag pinning, scientific
configuration identical to the Qwen arm, same prompt/output schema, Qwen configuration unchanged."""
import hashlib
import json
import unittest
import unittest.mock

from sciloop.config import load_config
from sciloop.llm_controller import runner as runner_mod
from sciloop.llm_controller.planner import ModelIdentityError, OpenRouterPlanner
from sciloop.llm_controller.prompts import SYSTEM_PROMPT, prompt_sha256
from sciloop.llm_controller.schema import api_schema, schema_sha256
from tests.llm_helpers import LLM_CONFIG, PROJECT

CARBON_CONFIG = PROJECT / "configs" / "sciloop_llm_carbon.toml"
CARBON = "google/gemini-4-carbon"
CARBON_SNAPSHOT = "google/gemini-4-carbon-20261110"
QWEN_CONFIG_SHA256 = "0e270ef7d8e562f2ae3b1abf6ec086a71572ef9688f967f69a7ba09b5f3b0017"   # before the Carbon arm
PROMPT_SHA256 = "22b4fd4226035733da33f166211d8d41ed6cdac22dfa57e199855f2d6332d15a"
SCHEMA_SHA256 = "da43574bfb141c712ab66a3d579a98a23cdb1060ead9226982764c8aa2f2895e"


def ep(provider, tag, prompt, completion, max_out=943718, snapshot=CARBON_SNAPSHOT):
    """An OpenRouter /endpoints entry (USD per token)."""
    return {"name": f"{provider} | {snapshot}", "provider_name": provider, "tag": tag, "quantization": "unknown",
            "context_length": 1048576, "max_completion_tokens": max_out, "status": 0,
            "supported_parameters": ["max_tokens", "reasoning", "structured_outputs", "response_format"],
            "pricing": {"prompt": prompt, "completion": completion}}


# The live google/gemini-4-carbon endpoint list (2026-12-04), as used in the assessment.
CARBON_EPS = [ep("Google AI Studio", "google-ai-studio/flex", "0.000002", "0.00001"),
              ep("Google", "google-vertex/global", "0.000004", "0.00002"),
              ep("Google AI Studio", "google-ai-studio", "0.000004", "0.00002", max_out=32768),
              ep("Google", "google-vertex/global/priority", "0.0000072", "0.000036"),
              ep("Google AI Studio", "google-ai-studio/priority", "0.0000072", "0.000036")]


def planner_for(path, eps, only=None):
    s = runner_mod.LLMSettings.from_config(load_config(path))
    prefs = dict(s.provider_prefs, **({"only": only} if only else {}))
    (rate,) = s.pricing["rates"]
    return OpenRouterPlanner(s.model, s.max_tokens, base_url=s.base_url, provider_prefs=prefs,
                             reasoning_effort=s.reasoning_effort, snapshot=s.model_snapshot,
                             max_rates={k: float(rate[k]) for k in ("input", "output", "cached_input")},
                             http_get=lambda url: {"data": {"id": s.model, "endpoints": eps}})


class TestExactEndpointTagPinning(unittest.TestCase):
    def test_carbon_pin_selects_only_vertex_global(self):
        info = planner_for(CARBON_CONFIG, CARBON_EPS).verify_model(64000)     # also covers max_tokens_retry
        self.assertEqual(info["eligible_providers"], ["Google"])
        self.assertEqual(info["version"], CARBON_SNAPSHOT)

    def test_prefix_pin_no_longer_admits_priority_tier(self):
        """Prefix matching made 'google-vertex' admit google-vertex/global/priority ($7.20/$36 > configured
        $4/$20), so the price check refused every call. Exact tags admit no endpoint for a bare prefix."""
        with self.assertRaises(ModelIdentityError) as cm:
            planner_for(CARBON_CONFIG, CARBON_EPS, only=["google-vertex"]).verify_model(32000)
        self.assertIn("no endpoint", str(cm.exception))
        only_priority = [e for e in CARBON_EPS if e["tag"] == "google-vertex/global/priority"]
        with self.assertRaises(ModelIdentityError):                       # never matched via the tag prefix
            planner_for(CARBON_CONFIG, only_priority).verify_model(32000)

    def test_ai_studio_standard_cannot_serve_retry(self):
        p = planner_for(CARBON_CONFIG, CARBON_EPS, only=["google-ai-studio"])
        p.verify_model(32000)                                              # 32,768 max output: first call only
        with self.assertRaises(ModelIdentityError):
            p.verify_model(64000)

    def test_qwen_alibaba_pin_unchanged(self):
        from tests.test_llm_runner import SNAPSHOT, snap_endpoint
        eps = [snap_endpoint(prompt="0.000001425", completion="0.000004275"),
               snap_endpoint("Alibaba", "alibaba/priority", prompt="0.000003", completion="0.00001"),
               snap_endpoint("Anthropic", "anthropic", prompt="0.000001", completion="0.000001")]
        info = planner_for(LLM_CONFIG, eps).verify_model(64000)
        self.assertEqual(info["eligible_providers"], ["Alibaba"])
        self.assertEqual(info["version"], SNAPSHOT)


class TestCarbonConfig(unittest.TestCase):
    def setUp(self):
        self.q, self.c = load_config(LLM_CONFIG), load_config(CARBON_CONFIG)

    def test_scientific_configuration_identical(self):
        qt, ct = LLM_CONFIG.read_text(), CARBON_CONFIG.read_text()
        cut = lambda t: t[t.index("[paths]"):t.index("[llm]")]          # noqa: E731
        self.assertEqual(cut(qt), cut(ct))                                 # shared tables byte-identical
        for f in ("paths", "storage", "budget", "model", "training", "normalization", "seeds"):
            self.assertEqual(getattr(self.q, f), getattr(self.c, f))
        for p in ("greedy", "random", "uncertainty", "hybrid"):
            self.assertEqual(self.q.policy(p), self.c.policy(p))
        ql, cl = dict(self.q.extensions["llm"]), dict(self.c.extensions["llm"])
        model_fields = ("model", "model_snapshot", "pricing", "provider_prefs", "reasoning_effort", "spend",
                        "request_timeout_s")
        self.assertEqual({k: v for k, v in ql.items() if k not in model_fields},
                         {k: v for k, v in cl.items() if k not in model_fields})   # effort, tokens, caps, thresholds
        self.assertEqual({k: v for k, v in ql["provider_prefs"].items() if k != "only"},
                         {k: v for k, v in cl["provider_prefs"].items() if k != "only"})

    def test_carbon_model_fields(self):
        s = runner_mod.LLMSettings.from_config(self.c)
        self.assertEqual((s.model, s.model_snapshot, s.reasoning_effort), (CARBON, CARBON_SNAPSHOT, "medium"))
        self.assertEqual(s.provider_prefs, {"require_parameters": True, "only": ["google-vertex/global"],
                                            "ignore": ["anthropic"], "allow_fallbacks": False})
        self.assertEqual([(r["input"], r["output"], r["cached_input"]) for r in s.pricing["rates"]],
                         [(4.0, 20.0, 0.2)])
        self.assertEqual((s.max_tokens, s.max_tokens_retry, s.dry_run_max_usd, s.campaign_max_usd),
                         (32000, 64000, 1.20, 4.00))
        self.assertEqual(s.request_timeout_s, 1800.0)

    def test_separate_policy_and_experiment_directory(self):
        arms = {k: v for k, v in self.c.policies.items() if v.planner == "openrouter"}
        self.assertEqual(list(arms), ["llm_carbon_s0"])
        self.assertEqual((arms["llm_carbon_s0"].replicate, arms["llm_carbon_s0"].variant), (0, "full"))
        self.assertNotEqual(self.c.paths.experiment("llm_carbon_s0"), self.q.paths.experiment("llm_s0"))
        self.assertNotIn("llm_s0", self.c.policies)

    def test_prompt_and_output_schema_fingerprints_match(self):
        self.assertEqual((prompt_sha256(), schema_sha256()), (PROMPT_SHA256, SCHEMA_SHA256))
        bodies = []
        for path in (LLM_CONFIG, CARBON_CONFIG):
            s = runner_mod.LLMSettings.from_config(load_config(path))
            body = runner_mod.make_planner("openrouter", s).request_kwargs(SYSTEM_PROMPT, "u", api_schema(),
                                                                           s.max_tokens)
            bodies.append(body)
        q, c = bodies
        self.assertEqual(q["messages"], c["messages"])
        self.assertEqual(q["response_format"], c["response_format"])
        self.assertEqual(q["max_tokens"], c["max_tokens"])
        self.assertEqual((q["extra_body"]["reasoning"], c["extra_body"]["reasoning"]),
                         ({"effort": "high"}, {"effort": "medium"}))   # Carbon: medium (s1_carbon_001 at high truncated)
        self.assertEqual((q["model"], c["model"]), ("qwen/qwen4-max", CARBON))
        self.assertEqual(c["extra_body"]["provider"]["only"], ["google-vertex/global"])

    def test_qwen_configuration_unchanged(self):
        self.assertEqual(hashlib.sha256(LLM_CONFIG.read_bytes()).hexdigest(), QWEN_CONFIG_SHA256)
        self.assertEqual(self.q.extensions["llm"]["model"], "qwen/qwen4-max")
        self.assertNotIn("gemini", json.dumps(self.q.extensions["llm"]).lower())


class TestRequestTimeout(unittest.TestCase):
    def test_qwen_default_600_and_carbon_1800_reach_the_client(self):
        import sys
        import types
        seen = {}
        fake = types.SimpleNamespace(OpenAI=lambda **kw: seen.update(kw) or object(), __version__="x")
        for path, expect in ((LLM_CONFIG, 600.0), (CARBON_CONFIG, 1800.0)):
            s = runner_mod.LLMSettings.from_config(load_config(path))
            self.assertEqual(s.request_timeout_s, expect)
            p = runner_mod.make_planner("openrouter", s)
            self.assertEqual(p.timeout_s, expect)
            with unittest.mock.patch.dict(sys.modules, {"openai": fake}), \
                    unittest.mock.patch.dict("os.environ", {s.api_key_env: "sk-or-test"}):
                p.client
            self.assertEqual((seen["timeout"], seen["max_retries"]), (expect, 2))
        self.assertNotIn("request_timeout_s", load_config(LLM_CONFIG).extensions["llm"])   # Qwen file unchanged

    def test_timeout_bounds(self):
        import dataclasses
        from sciloop.loop import ExperimentError
        cfg = load_config(CARBON_CONFIG)
        for bad in (5, 7200):
            llm = dict(cfg.extensions["llm"], request_timeout_s=bad)
            with self.assertRaises(ExperimentError):
                runner_mod.LLMSettings.from_config(dataclasses.replace(cfg, extensions=dict(cfg.extensions, llm=llm)))


class TestAnalysisPolicyParameter(unittest.TestCase):
    def test_policy_argument_and_separate_outputs(self):
        text = (PROJECT / "analysis_llm" / "scripts" / "llm_analysis.py").read_text()
        self.assertIn('POLICY = _arg("--policy", HISTORICAL)', text)
        self.assertIn('OUT = REF_DIR if POLICY == HISTORICAL else REF_DIR / POLICY', text)
        self.assertIn("not a controlled model-only comparison", text)


class TestModalConfigParameter(unittest.TestCase):
    def test_default_is_qwen_config_and_names_are_checked(self):
        text = (PROJECT / "modal_llm.py").read_text()
        self.assertIn('DEFAULT_CONFIG = "sciloop_llm.toml"', text)
        for fn in ("def plan_dry_run(", "def experiment(", "def campaign(", "def backup_experiment("):
            sig = text[text.index(fn):text.index("):", text.index(fn))]
            self.assertIn("config: str = DEFAULT_CONFIG", sig, fn)
        self.assertNotIn("load_config(CONFIG)", text)
        self.assertIn("--policy llm_carbon_s0 --config sciloop_llm_carbon.toml --confirm", text)


if __name__ == "__main__":
    unittest.main()
