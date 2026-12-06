"""Claude Fable 5.2 arm (configs/sciloop_llm_fable_s0.toml): the Anthropic exclusion is lifted only by an
explicit [llm].allow_anthropic = true in this config; everything but the model fields equals the Carbon arm."""
import hashlib
import unittest

from sciloop.config import load_config
from sciloop.llm_controller import runner as runner_mod
from sciloop.llm_controller.planner import ModelIdentityError, check_served_model
from sciloop.llm_controller.prompts import SYSTEM_PROMPT
from sciloop.llm_controller.schema import api_schema
from tests.llm_helpers import LLM_CONFIG, PROJECT
from tests.test_llm_carbon_config import CARBON_CONFIG, QWEN_CONFIG_SHA256, ep

FABLE_CONFIG = PROJECT / "configs" / "sciloop_llm_fable_s0.toml"
FABLE = "anthropic/claude-fable-5.2"
FABLE_SNAPSHOT = "anthropic/claude-fable-5.2-20261109"          # from the OpenRouter endpoint list, 2026-12-04
CARBON_CONFIG_SHA256 = "0dacbd78"                                 # prefix; Carbon campaign config_snapshot

# The live anthropic/claude-fable-5.2 endpoint list (2026-12-04).
FABLE_EPS = [ep("Google", "google-vertex/global", "0.000008", "0.00004", 128000, FABLE_SNAPSHOT),
             ep("Azure", "azure", "0.000008", "0.00004", 128000, FABLE_SNAPSHOT),
             ep("Anthropic", "anthropic", "0.000008", "0.00004", 128000, FABLE_SNAPSHOT),
             ep("Anthropic", "anthropic/fast", "0.000016", "0.00008", 128000, FABLE_SNAPSHOT)]


def fable_planner(eps):
    """The planner exactly as make_planner builds it, with a fake endpoint list."""
    p = runner_mod.make_planner("openrouter", runner_mod.LLMSettings.from_config(load_config(FABLE_CONFIG)))
    p._http_get = lambda url: {"data": {"id": FABLE, "endpoints": eps}}
    return p


class TestFableConfig(unittest.TestCase):
    def test_only_the_anthropic_standard_endpoint_is_eligible(self):
        info = fable_planner(FABLE_EPS).verify_model(64000)
        self.assertEqual(info["eligible_providers"], ["Anthropic"])
        self.assertEqual(info["version"], FABLE_SNAPSHOT)

    def test_fields(self):
        s = runner_mod.LLMSettings.from_config(load_config(FABLE_CONFIG))
        self.assertEqual((s.model, s.model_snapshot, s.reasoning_effort, s.allow_anthropic),
                         (FABLE, FABLE_SNAPSHOT, "medium", True))
        self.assertEqual(s.provider_prefs, {"require_parameters": True, "only": ["anthropic"],
                                            "ignore": ["google-vertex", "azure"], "allow_fallbacks": False})
        self.assertEqual([(r["input"], r["output"], r["cached_input"]) for r in s.pricing["rates"]],
                         [(8.0, 40.0, 0.2)])
        self.assertEqual((s.max_tokens, s.max_tokens_retry, s.dry_run_max_usd, s.campaign_max_usd,
                          s.request_timeout_s), (32000, 64000, 4.50, 7.00, 1800.0))

    def test_everything_else_equals_carbon(self):
        c, f = load_config(CARBON_CONFIG), load_config(FABLE_CONFIG)
        ct, ft = CARBON_CONFIG.read_text(), FABLE_CONFIG.read_text()
        cut = lambda t: t[t.index("[paths]"):t.index("[llm]")]          # noqa: E731
        self.assertEqual(cut(ct), cut(ft))
        for p in ("greedy", "random", "uncertainty", "hybrid"):
            self.assertEqual(c.policy(p), f.policy(p))
        model_fields = ("model", "model_snapshot", "pricing", "provider_prefs", "spend", "allow_anthropic")
        cl, fl = dict(c.extensions["llm"]), dict(f.extensions["llm"])
        self.assertEqual({k: v for k, v in cl.items() if k not in model_fields},
                         {k: v for k, v in fl.items() if k not in model_fields})
        arms = [k for k, v in f.policies.items() if v.planner == "openrouter"]
        self.assertEqual(arms, ["llm_fable_s0"])
        self.assertEqual(f.policies["llm_fable_s0"].replicate, 0)
        bodies = [runner_mod.make_planner("openrouter", runner_mod.LLMSettings.from_config(x)).request_kwargs(
            SYSTEM_PROMPT, "u", api_schema(), 32000) for x in (c, f)]
        for k in ("messages", "response_format", "max_tokens"):
            self.assertEqual(bodies[0][k], bodies[1][k])
        self.assertEqual(bodies[1]["extra_body"]["reasoning"], {"effort": "medium"})
        self.assertEqual(bodies[1]["extra_body"]["provider"]["only"], ["anthropic"])

    def test_served_identity(self):
        p = runner_mod.make_planner("openrouter", runner_mod.LLMSettings.from_config(load_config(FABLE_CONFIG)))
        raw = {"model": FABLE_SNAPSHOT, "provider": "Anthropic"}
        self.assertEqual(check_served_model(raw, FABLE, {"Anthropic"}, FABLE_SNAPSHOT, p.excluded_providers),
                         FABLE_SNAPSHOT)
        with self.assertRaises(ModelIdentityError):                      # default: still excluded
            check_served_model(raw, FABLE, {"Anthropic"}, FABLE_SNAPSHOT)
        with self.assertRaises(ModelIdentityError):                      # other host refused
            check_served_model(dict(raw, provider="Google"), FABLE, {"Anthropic"}, FABLE_SNAPSHOT, ())


class TestExclusionKeptElsewhere(unittest.TestCase):
    def test_qwen_and_carbon_keep_the_exclusion_and_are_unchanged(self):
        self.assertEqual(hashlib.sha256(LLM_CONFIG.read_bytes()).hexdigest(), QWEN_CONFIG_SHA256)
        self.assertTrue(hashlib.sha256(CARBON_CONFIG.read_bytes()).hexdigest().startswith(CARBON_CONFIG_SHA256))
        for path in (LLM_CONFIG, CARBON_CONFIG):
            s = runner_mod.LLMSettings.from_config(load_config(path))
            self.assertFalse(s.allow_anthropic)
            self.assertEqual(s.excluded_providers, ("anthropic",))
            self.assertEqual(runner_mod.make_planner("openrouter", s).excluded_providers, ("anthropic",))

    def test_opt_in_only_for_an_anthropic_model(self):
        import dataclasses
        from sciloop.loop import ExperimentError
        for path, val in ((CARBON_CONFIG, True), (FABLE_CONFIG, "yes")):
            cfg = load_config(path)
            llm = dict(cfg.extensions["llm"], allow_anthropic=val)
            with self.assertRaises(ExperimentError):
                runner_mod.LLMSettings.from_config(dataclasses.replace(cfg, extensions=dict(cfg.extensions, llm=llm)))
        cfg = load_config(FABLE_CONFIG)                                  # Fable without the opt-in is refused
        llm = {k: v for k, v in cfg.extensions["llm"].items() if k != "allow_anthropic"}
        with self.assertRaises(ExperimentError):
            runner_mod.LLMSettings.from_config(dataclasses.replace(cfg, extensions=dict(cfg.extensions, llm=llm)))


if __name__ == "__main__":
    unittest.main()


class TestStageAAstraConfig(unittest.TestCase):
    """Stage A replay config: only the [llm] model fields and the policy differ from the Fable config."""
    def test_astra_equals_fable_except_model_fields(self):
        astra_path = PROJECT / "configs" / "sciloop_llm_astra_stage_a.toml"
        a, f = load_config(astra_path), load_config(FABLE_CONFIG)
        cut = lambda t: t[t.index("[paths]"):t.index("[llm]")]          # noqa: E731
        self.assertEqual(cut(astra_path.read_text()), cut(FABLE_CONFIG.read_text()))
        model_fields = ("model", "model_snapshot", "pricing", "provider_prefs", "spend", "allow_anthropic")
        al, fl = dict(a.extensions["llm"]), dict(f.extensions["llm"])
        self.assertEqual({k: v for k, v in al.items() if k not in model_fields},
                         {k: v for k, v in fl.items() if k not in model_fields})
        s = runner_mod.LLMSettings.from_config(a)
        self.assertEqual((s.model, s.model_snapshot, s.provider_prefs["only"], s.allow_anthropic),
                         ("openai/gpt-6.2-astra", "openai/gpt-6.2-astra-20261117", ["openai"], False))
        self.assertEqual(s.excluded_providers, ("anthropic",))
        self.assertEqual(a.policies["llm_astra_stage_a"].replicate, 0)
        from sciloop.llm_controller import stage_a
        self.assertEqual(stage_a.ORDER, ("fable", "carbon", "astra"))
        self.assertEqual(stage_a.STAGE_CAP_USD, 13.0)


class TestAstraCampaignConfig(unittest.TestCase):
    """llm_astra_s0: the Stage A Astra settings with campaign caps; everything else equals the Fable arm."""
    def test_fields_and_equality(self):
        path = PROJECT / "configs" / "sciloop_llm_astra_s0.toml"
        a, f = load_config(path), load_config(FABLE_CONFIG)
        stage = load_config(PROJECT / "configs" / "sciloop_llm_astra_stage_a.toml")
        cut = lambda t: t[t.index("[paths]"):t.index("[llm]")]          # noqa: E731
        self.assertEqual(cut(path.read_text()), cut(FABLE_CONFIG.read_text()))
        al, sl, fl = dict(a.extensions["llm"]), dict(stage.extensions["llm"]), dict(f.extensions["llm"])
        self.assertEqual({k: v for k, v in al.items() if k != "spend"}, {k: v for k, v in sl.items() if k != "spend"})
        model_fields = ("model", "model_snapshot", "pricing", "provider_prefs", "spend", "allow_anthropic")
        self.assertEqual({k: v for k, v in al.items() if k not in model_fields},
                         {k: v for k, v in fl.items() if k not in model_fields})
        s = runner_mod.LLMSettings.from_config(a)
        self.assertEqual((s.model_snapshot, s.provider_prefs["only"], s.reasoning_effort, s.dry_run_max_usd,
                          s.campaign_max_usd), ("openai/gpt-6.2-astra-20261117", ["openai"], "medium", 1.50, 4.00))
        self.assertEqual([k for k, v in a.policies.items() if v.planner == "openrouter"], ["llm_astra_s0"])
        self.assertEqual(a.policies["llm_astra_s0"].replicate, 0)
