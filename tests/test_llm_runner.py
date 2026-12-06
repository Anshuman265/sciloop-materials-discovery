"""End-to-end controller runs on a miniature root (stub planner / mocked OpenRouter client; no API, no GPU)."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from sciloop.loop import ExperimentError, ExperimentRunner
from sciloop.llm_controller import runner as runner_mod
from sciloop.llm_controller.audit import CANARY_VALUE
from sciloop.llm_controller.candidates import CandidateFrame
from sciloop.llm_controller.metadata import load_controller_metadata
from sciloop.llm_controller.planner import (ModelIdentityError, OpenRouterPlanner, PlannerAPIError, ScriptedPlanner,
                                            StubPlanner, check_served_model, normalize_openrouter,
                                            strict_schema_problems)
from sciloop.llm_controller.runner import LLMExperimentRunner, RoundAborted, replay_round
from sciloop.llm_controller.state import RevealedHistory, build_state, state_bytes
from sciloop.oracle import Oracle
from sciloop.validate import RoundValidationError
from tests.helpers import K, N_SEED, ROUNDS, StubCompute, wbm_stub
from tests.llm_helpers import F, atom, hyp, llm_config, make_llm_root, plan, read_json, test_plan

from sciloop.config import load_config
from tests.llm_helpers import LLM_CONFIG

MODEL = load_config(LLM_CONFIG).extensions["llm"]["model"]        # configured model (OpenRouter slug)


class GuardedLookup(dict):
    """Oracle labels readable only for seed IDs or IDs already saved in some selected.csv."""

    def __init__(self, data, seed_ids, exp_root: Path):
        super().__init__(data)
        self.seed_ids, self.exp_root, self.violations = set(seed_ids), exp_root, []

    def _allowed(self, key):
        if key in self.seed_ids:
            return True
        for f in self.exp_root.glob("*/round_*/selected.csv"):
            if key in set(pd.read_csv(f, dtype={"material_id": str}).material_id):
                return True
        return False

    def __getitem__(self, key):
        if not self._allowed(key):
            self.violations.append(key)
            raise AssertionError(f"label of {key} read before it was selected and saved")
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default


class FakeObj:
    """Stands in for an openai pydantic object (model_dump only)."""

    def __init__(self, d):
        self._d = d

    def model_dump(self, mode="json", exclude_none=True):
        return json.loads(json.dumps(self._d))


USAGE = {"prompt_tokens": 3000, "completion_tokens": 2000, "total_tokens": 5000, "cost": 0,
         "prompt_tokens_details": {"cached_tokens": 2000}, "completion_tokens_details": {"reasoning_tokens": 1500}}


def endpoint(provider="ProvA", structured=True, max_out=117964, prompt="0", completion="0"):
    params = ["max_tokens", "reasoning"] + (["structured_outputs", "response_format"] if structured else [])
    return {"provider_name": provider, "tag": provider.lower(), "quantization": "fp4", "context_length": 131072,
            "max_completion_tokens": max_out, "status": 0, "supported_parameters": params,
            "pricing": {"prompt": prompt, "completion": completion}}


class FakeClient:
    """Mimics openai.OpenAI(...).chat.completions.create(...) as served by OpenRouter."""

    def __init__(self, plan_fn, served=None, provider="ProvA", finish="stop", refusal=None, text=None,
                 usage=None, no_choices=False):
        self.plan_fn, self.calls = plan_fn, []
        outer = self

        def create(**kw):
            outer.calls.append(kw)
            body = text if text is not None else json.dumps(outer.plan_fn(kw))
            d = {"id": "gen-1", "object": "chat.completion", "model": served or kw["model"], "provider": provider,
                 "usage": usage or USAGE,
                 "choices": [{"index": 0, "finish_reason": finish, "native_finish_reason": finish,
                              "message": {"role": "assistant", "content": body, "reasoning": "reasoning text",
                                          "refusal": refusal}}]}
            if no_choices:
                d["choices"] = []
            return FakeObj(d)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def fake_endpoints(model=MODEL, eps=None):
    calls = []

    def get(url):
        calls.append(url)
        return {"data": {"id": model, "name": "OpenAI: gpt-oss-120b",
                         "endpoints": [endpoint()] if eps is None else eps}}
    get.calls = calls
    return get


def usd(u, rate=(0.0, 0.0, 0.0)):
    return (u["input_tokens"] * rate[0] + (u["output_tokens"] + u["thinking_tokens"]) * rate[1]
            + u["cached_input_tokens"] * rate[2]) / 1e6


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ids, self.lookup, self.meta_path, self.sha = make_llm_root(self.tmp)
        self.cfg = llm_config(self.tmp, self.meta_path, self.sha)
        self.meta = load_controller_metadata(self.meta_path, self.sha)
        self.compute = StubCompute()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def runner(self, policy="smoke_stub", planner=None, lookup=None, cfg=None, **kw):
        planner = planner or StubPlanner(lambda ctx: test_plan())
        return LLMExperimentRunner(cfg or self.cfg, policy, planner=planner, metadata=self.meta,
                                   wbm=wbm_stub(self.ids), oracle_lookup=lookup or self.lookup,
                                   predict_fn=self.compute.predict, train_fn=self.compute.train,
                                   backup_fn=None, **kw)


class TestEndToEnd(Base):
    def test_full_run_with_oracle_guard(self):
        guard = GuardedLookup(self.lookup, pd.read_csv(self.tmp / "initial_labeled_seed.csv").material_id,
                              self.tmp / "active_learning")
        stub = StubPlanner(lambda ctx: test_plan())
        r = self.runner(planner=stub, lookup=guard)
        r.run()
        self.assertEqual(guard.violations, [])
        self.assertEqual(len(stub.calls), ROUNDS)               # one valid call per round
        queried = set()
        for rnd in range(1, ROUNDS + 1):
            rd = r.round_dir(rnd)
            self.assertTrue((rd / "round_complete.json").exists())
            sel = pd.read_csv(rd / "selected.csv")
            self.assertEqual(len(sel), K)
            self.assertFalse([c for c in sel.columns if "oracle" in c])
            for c in ("hypothesis_id", "slot_in_hypothesis", "fallback", "surrogate_p_stable", "greedy_rank"):
                self.assertIn(c, sel.columns)
            queried |= set(sel.material_id)
            llm = rd / "llm"
            for f in ("state.json", "audit_report.json", "request_001.json", "response_001.json",
                      "validator_report_001.json", "plan_validated.json", "allocation_report.json",
                      "hypothesis_verdicts.json", "ledger_after.json", "cost.json"):
                self.assertTrue((llm / f).exists(), f)
            self.assertTrue(read_json(llm / "audit_report.json")["canary_rebuild_identical"])
            for f in llm.glob("*.json"):                       # no IDs in anything sent or stored for the LLM
                if f.name.startswith(("request", "state")):
                    self.assertNotRegex(f.read_text(), r"wbm-\d+-\d+")
            ledger = read_json(llm / "ledger_after.json")
            self.assertEqual(len(ledger), 4 * rnd)
            for e in ledger:
                self.assertIn(e["verdict"], ("supported", "refuted", "inconclusive"))
        self.assertEqual(len(queried), ROUNDS * K)
        # round 2's state carries round 1's ledger and notebook (structured memory)
        st2 = read_json(r.round_dir(2) / "llm" / "state.json")
        self.assertEqual(len(st2["history"]["hypothesis_ledger"]), 4)
        self.assertEqual(st2["history"]["notebook"], "note")
        self.assertEqual(st2["budget"]["oracle_evaluations_used"], N_SEED + K)

    def test_deterministic_replay(self):
        r = self.runner()
        r.run([1, 2])
        prior = set(pd.read_csv(self.tmp / "initial_labeled_seed.csv").material_id) | \
            set(pd.read_csv(r.round_dir(1) / "selected.csv").material_id)
        replay_round(r, r.round_dir(2), 2, prior, self.lookup)          # passes
        # a different controller seed stream must NOT reproduce the stored selection (random-ranked H4)
        other = self.runner()
        object.__setattr__(other, "replicate", 1)
        with self.assertRaises(RoundValidationError):
            replay_round(other, other.round_dir(2), 2, prior, self.lookup)

    def test_resume_reuses_plan_never_recalls(self):
        r = self.runner()
        with mock.patch.object(runner_mod, "allocate", side_effect=RuntimeError("crash after plan")):
            with self.assertRaises(RuntimeError):
                r.run([1])
        # the plan is accepted only after allocation + audit; the logged response is the plan of record
        self.assertFalse((r.llm_dir(1) / "plan_validated.json").exists())
        self.assertTrue((r.llm_dir(1) / "response_001.json").exists())
        self.assertFalse((r.round_dir(1) / "selected.csv").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())

        def must_not_call(ctx):
            raise AssertionError("planner called on resume")
        r2 = self.runner(planner=StubPlanner(must_not_call))
        r2.run([1])
        self.assertTrue((r2.round_dir(1) / "round_complete.json").exists())
        self.assertEqual(len(list(r2.llm_dir(1).glob("request_*.json"))), 1)

    def test_revision_then_accept(self):
        def fn(ctx):
            p = test_plan()
            if ctx["attempt"] == 0:
                p["hypotheses"][0]["quota"] = 9                        # quotas sum to 15: invalid
            return p
        stub = StubPlanner(fn)
        r = self.runner(planner=stub)
        r.run([1])
        rec = read_json(r.llm_dir(1) / "plan_validated.json")
        self.assertEqual((rec["status"], rec["revision_calls"], rec["accepted_index"]), ("accepted", 1, 2))
        self.assertEqual(read_json(r.llm_dir(1) / "validator_report_001.json")["status"], "invalid")
        self.assertIsNotNone(stub.calls[1]["report"])                  # validator report fed back

    def test_uncovered_shortfall_is_infeasible_fails_closed_then_resumes(self):
        def short(ctx):                                               # H1 region empty, nothing absorbs it
            p = test_plan()
            p["hypotheses"][0]["filter"] = F([atom("mu_range", high=-5.0)])
            p["hypotheses"][0]["accept_overflow"] = False
            return p
        stub = StubPlanner(short)
        r = self.runner(planner=stub)
        with self.assertRaises(RoundAborted):
            r.run([1])
        llm, rd = r.llm_dir(1), r.round_dir(1)
        self.assertEqual(len(stub.calls), 3)                           # 1 call + 2 revisions, no more
        reps = [read_json(llm / f"validator_report_00{i}.json") for i in (1, 2, 3)]
        self.assertEqual([x["status"] for x in reps], ["infeasible"] * 3)
        self.assertIn("no automatic fill", reps[0]["errors"][0])
        self.assertEqual(reps[0]["feasibility"]["unfilled_after_overflow"], 4)
        self.assertEqual(stub.calls[1]["report"]["status"], "infeasible")       # fed back to the planner
        for f in ("plan_validated.json", "allocation_report.json", "consistency_audit.json"):
            self.assertFalse((llm / f).exists(), f)
        self.assertFalse((rd / "selected.csv").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())
        self.assertEqual(sorted(f.name for f in llm.glob("request_*.json")),
                         ["request_001.json", "request_002.json", "request_003.json"])
        # resume once the plan is feasible: same round, same state, appended attempt, one reveal
        sha = (llm / "state.sha256").read_text()
        good = StubPlanner(lambda ctx: test_plan())
        r2 = self.runner(planner=good)
        r2.run([1])
        self.assertEqual((llm / "state.sha256").read_text(), sha)
        self.assertEqual(read_json(llm / "plan_validated.json")["accepted_index"], 4)
        sel = pd.read_csv(rd / "selected.csv", dtype={"material_id": str})
        self.assertFalse(sel.fallback.astype(bool).any())
        self.assertTrue(set(sel.hypothesis_id.astype(str)) <= {h["id"] for h in test_plan()["hypotheses"]})
        reveals = [json.loads(x) for x in (r2.exp_dir / "oracle_reveals.jsonl").read_text().splitlines() if x]
        self.assertEqual([e["round"] for e in reveals], [1])
        replay_round(r2, rd, 1, set(r2.seed_ids), self.lookup)

    def test_shortfall_covered_by_declared_overflow_is_accepted(self):
        def covered(ctx):                                             # H2 empty; H1 (accept_overflow) absorbs
            p = test_plan()
            p["hypotheses"][1]["filter"] = F([atom("mu_range", high=-5.0)])
            return p
        stub = StubPlanner(covered)
        r = self.runner(planner=stub)
        r.run([1])
        rec = read_json(r.llm_dir(1) / "plan_validated.json")
        self.assertEqual(len(stub.calls), 3)                           # revisions offered, then accepted
        self.assertEqual(rec["status"], "accepted")
        alloc = read_json(r.llm_dir(1) / "allocation_report.json")
        self.assertEqual((alloc["unfilled_after_overflow"], alloc["hypotheses"][0]["overflow_taken"]), (0, 3))
        sel = pd.read_csv(r.round_dir(1) / "selected.csv", dtype={"material_id": str})
        self.assertFalse(sel.fallback.astype(bool).any())
        self.assertEqual([h["quota"] for h in rec["plan"]["hypotheses"]], [4, 3, 2, 1])   # quotas untouched

    def test_allocation_failure_after_acceptance_stops_before_selection(self):
        """Defensive path: an accepted plan that cannot be allocated (cannot happen when validation and
        allocation agree) stops before selected.csv; the validated plan and logs are kept, no reveal."""
        from sciloop.llm_controller.allocate import AllocationShortfall
        rep = {"hypotheses": [], "unfilled_after_overflow": 3}
        with mock.patch.object(runner_mod, "allocate", side_effect=AllocationShortfall("short", rep)):
            r = self.runner()
            for _ in range(2):                                        # repeatable: write-once file identical
                with self.assertRaises(RoundAborted):
                    r.run([1])
        llm, rd = r.llm_dir(1), r.round_dir(1)
        self.assertFalse((llm / "plan_validated.json").exists())      # not accepted before allocation + audit
        self.assertTrue((llm / "response_001.json").exists())         # the valid plan is preserved
        self.assertEqual(read_json(llm / "validator_report_001.json")["status"], "valid")
        self.assertEqual(read_json(llm / "allocation_failed.json")["report"], rep)
        self.assertFalse((rd / "selected.csv").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())
        r.run([1])                                                     # issue resolved -> same round resumes
        self.assertTrue((rd / "round_complete.json").exists())
        self.assertEqual(read_json(llm / "plan_validated.json")["accepted_index"], 1)   # logged reply reused
        self.assertEqual(len(list(llm.glob("request_*.json"))), 1)    # no new call

    def test_persistently_invalid_plan_fails_closed_then_resumes(self):
        stub = StubPlanner(lambda ctx: "not json")
        r = self.runner(planner=stub)
        with self.assertRaises(RoundAborted):
            r.run([1])
        self.assertEqual(len(stub.calls), 3)                              # 1 call + 2 revisions
        llm, rd = r.llm_dir(1), r.round_dir(1)
        self.assertFalse((llm / "plan_validated.json").exists())           # no plan, no fallback policy
        self.assertFalse((llm / "allocation_report.json").exists())
        self.assertFalse((rd / "selected.csv").exists())
        self.assertFalse((rd / "revealed.csv").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())    # no label consumed
        fail = read_json(llm / "planning_failed_003.json")
        self.assertEqual([a["status"] for a in fail["attempts"]], ["invalid"] * 3)
        sha = (llm / "state.sha256").read_text()
        logged = sorted(f.name for f in llm.iterdir())
        # resume: same round, same saved state, new append-only attempts
        good = StubPlanner(lambda ctx: test_plan())
        r2 = self.runner(planner=good)
        r2.run([1])
        self.assertEqual(len(good.calls), 1)
        self.assertEqual((llm / "state.sha256").read_text(), sha)
        self.assertTrue(set(logged) <= {f.name for f in llm.iterdir()})     # nothing removed
        self.assertEqual(read_json(llm / "plan_validated.json")["accepted_index"], 4)
        self.assertEqual(read_json(r2.llm_dir(1) / "allocation_report.json")["unfilled_after_overflow"], 0)
        reveals = [json.loads(x) for x in (r2.exp_dir / "oracle_reveals.jsonl").read_text().splitlines() if x]
        self.assertEqual([e["round"] for e in reveals], [1])
        replay_round(r2, rd, 1, set(r2.seed_ids), self.lookup)

    def test_scripted_c0(self):
        sp = ScriptedPlanner()
        r = self.runner(policy="scripted_c0", planner=sp)
        r.run([1, 2])
        self.assertEqual(len(sp.calls), 2)                             # no revisions for C0
        rec = read_json(r.llm_dir(1) / "plan_validated.json")
        self.assertEqual(rec["planner"], "scripted")
        self.assertEqual([h["id"] for h in rec["plan"]["hypotheses"]][0], "H1")


class TestCanary(Base):
    def test_unrevealed_label_cannot_enter_state(self):
        r = self.runner()
        pool = pd.read_csv(self.tmp / "initial_unlabeled_pool.csv", dtype={"material_id": str})
        frame = CandidateFrame.build(pool[["material_id", "predicted_e_above_hull", "uncertainty"]], self.meta)
        seed = list(pd.read_csv(self.tmp / "initial_labeled_seed.csv").material_id.astype(str))

        def state_for(lookup):
            o = Oracle(lookup, self.tmp / "unused.jsonl", seed)
            h = RevealedHistory.build(o.revealed_lookup(), r.seed_predictions(), [], self.meta, seed)
            return state_bytes(build_state(frame=frame, history=h, round_number=1, rounds_total=ROUNDS,
                                           batch_size=K, oracle_budget=N_SEED + ROUNDS * K, tau=0.1,
                                           ledger=[], notebook=""))
        base = state_for(self.lookup)
        planted = dict(self.lookup)
        planted[frame.ids[0]] = CANARY_VALUE                       # unrevealed candidate
        self.assertEqual(state_for(planted), base)
        # positive control: the same plant on a REVEALED (seed) material does change the state
        control = dict(self.lookup)
        control[seed[0]] = CANARY_VALUE
        self.assertNotEqual(state_for(control), base)
        self.assertNotIn(b"wbm-", base)


def router(eps=None, endpoints_model=MODEL, max_rates=None, **kw):
    return OpenRouterPlanner(MODEL, 32000, base_url="https://openrouter.ai/api/v1",
                             provider_prefs={"require_parameters": True}, max_rates=max_rates,
                             client=FakeClient(lambda kw_: test_plan(), **kw),
                             http_get=fake_endpoints(endpoints_model, eps))


def priced_cfg(test, rates, spend=None):
    """Config copy with a non-zero price schedule (exercises accounting and caps)."""
    import dataclasses
    cfg = llm_config(test.tmp, test.meta_path, test.sha, **({"spend": spend} if spend else {}))
    llm = dict(cfg.extensions["llm"], pricing=dict(cfg.extensions["llm"]["pricing"], rates=rates))
    return dataclasses.replace(cfg, extensions=dict(cfg.extensions, llm=llm))


ZERO_RATES = [{"from": "2026-01-01", "through": "9999-12-31", "input": 0.0, "output": 0.0, "cached_input": 0.0}]
CONFIG_RATES = load_config(LLM_CONFIG).extensions["llm"]["pricing"]["rates"]
SNAPSHOT = load_config(LLM_CONFIG).extensions["llm"]["model_snapshot"]

RATES_2026 = [{"from": "2026-01-01", "through": "2026-12-31", "input": 0.75, "output": 3.75, "cached_input": 0.075},
              {"from": "2027-01-01", "through": "9999-12-31", "input": 1.5, "output": 7.5, "cached_input": 0.15}]


class TestOpenRouterRequestAndParsing(Base):
    def test_request_strict_schema_provider_prefs_and_logging(self):
        p = router()
        r = self.runner(policy="llm_s0", planner=p)
        r.run([1])
        kw = p.client.calls[0]
        self.assertEqual(kw["model"], MODEL)
        self.assertNotIn("models", kw)                                 # no model fallback list
        self.assertNotIn("models", kw["extra_body"])
        for forbidden in ("temperature", "top_p", "top_k", "tools", "tool_choice", "seed", "route"):
            self.assertNotIn(forbidden, kw)
            self.assertNotIn(forbidden, kw["extra_body"])
        rf = kw["response_format"]
        self.assertEqual((rf["type"], rf["json_schema"]["strict"], rf["json_schema"]["name"]),
                         ("json_schema", True, "sciloop_plan"))
        self.assertEqual(rf["json_schema"]["schema"], runner_mod.api_schema())
        self.assertEqual(strict_schema_problems(rf["json_schema"]["schema"]), [])
        self.assertEqual(kw["extra_body"], {"provider": {"require_parameters": True}, "reasoning": {"effort": "high"}})
        self.assertEqual(kw["messages"][0]["role"], "system")
        self.assertEqual(kw["max_tokens"], 32000)
        self.assertEqual(p._http_get.calls, [f"https://openrouter.ai/api/v1/models/{MODEL}/endpoints"])
        req = read_json(r.llm_dir(1) / "request_001.json")
        self.assertEqual(req["body"], json.loads(json.dumps(kw)))
        resp = read_json(r.llm_dir(1) / "response_001.json")
        self.assertEqual((resp["requested_model"], resp["served_model"], resp["served_provider"]),
                         (MODEL, MODEL, "ProvA"))
        self.assertEqual(resp["model_info"]["eligible_providers"], ["ProvA"])
        self.assertEqual(resp["raw"]["choices"][0]["message"]["reasoning"], "reasoning text")
        self.assertEqual(resp["usage"], {"input_tokens": 1000, "cached_input_tokens": 2000, "output_tokens": 500,
                                         "thinking_tokens": 1500, "total_token_count": 5000,
                                         "reported_cost_usd": 0.0})
        cost = read_json(r.llm_dir(1) / "cost.json")
        (rate,) = CONFIG_RATES                                         # configured (paid) schedule
        expect = round(usd(resp["usage"], (rate["input"], rate["output"], rate["cached_input"])), 6)
        self.assertGreater(expect, 0)
        self.assertEqual((cost["usd_estimate"], cost["usd_computed"], cost["usd_reported"]), (expect, expect, 0.0))
        self.assertEqual(cost["tokens"]["thinking_tokens"], 1500)
        self.assertEqual(cost["provider"], "openrouter")
        self.assertTrue((r.round_dir(1) / "round_complete.json").exists())

    def test_reported_cost_counts_when_free_model_is_billed(self):
        p = router(usage=dict(USAGE, cost=0.0123))
        r = self.runner(policy="llm_s0", planner=p, cfg=priced_cfg(self, ZERO_RATES))
        r.run([1])
        cost = read_json(r.llm_dir(1) / "cost.json")
        self.assertEqual((cost["usd_computed"], cost["usd_reported"], cost["usd_estimate"]), (0.0, 0.0123, 0.0123))
        self.assertAlmostEqual(r.spent_usd([r.llm_dir(1)]), 0.0123)

    def test_rate_schedule_by_date(self):
        r = self.runner(policy="llm_s0", planner=router(), cfg=priced_cfg(self, RATES_2026))
        u = {"input_tokens": 1000, "cached_input_tokens": 2000, "output_tokens": 500, "thinking_tokens": 1500}
        d = self.tmp / "costs"
        d.mkdir()
        for i, day in enumerate(("2026-12-31", "2027-01-01", "")):
            (d / f"response_{i + 1:03d}.json").write_text(json.dumps({"usage": u, "date_utc": day}))
        c = r._cost(d)
        self.assertAlmostEqual(c["usd_estimate"], usd(u, (0.75, 3.75, 0.075)) + 2 * usd(u, (1.5, 7.5, 0.15)))

    def test_normalize_finish_reasons_and_refusals(self):
        base = {"usage": USAGE}
        cases = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal", "error": "other:error"}
        for finish, want in cases.items():
            raw = dict(base, choices=[{"finish_reason": finish, "message": {"content": "{}"}}])
            self.assertEqual(normalize_openrouter(raw)[1], want, finish)
        raw = dict(base, choices=[{"finish_reason": "stop", "message": {"content": None, "refusal": "no"}}])
        self.assertEqual(normalize_openrouter(raw)[1], "refusal")
        self.assertEqual(normalize_openrouter(dict(base, choices=[]))[1], "refusal")
        text, _, _, u, reasoning = normalize_openrouter(dict(base, choices=[{"finish_reason": "stop", "message": {
            "content": '{"a": 1}', "reasoning": "chain"}}]))
        self.assertEqual((text, reasoning), ('{"a": 1}', "chain"))        # reasoning never parsed as plan
        self.assertEqual((u["output_tokens"], u["thinking_tokens"]), (500, 1500))

    def test_refusal_and_invalid_json_go_to_revision_then_fail_closed(self):
        for kw in ({"refusal": "I cannot help"}, {"finish": "content_filter"}, {"text": "not json"},
                   {"no_choices": True}):
            with self.subTest(kw):
                tmp = Path(tempfile.mkdtemp())
                try:
                    ids, lookup, meta_path, sha = make_llm_root(tmp)
                    cfg = llm_config(tmp, meta_path, sha)
                    p = router(**kw)
                    r = LLMExperimentRunner(cfg, "llm_s0", planner=p, metadata=load_controller_metadata(meta_path, sha),
                                            wbm=wbm_stub(ids), oracle_lookup=lookup, predict_fn=self.compute.predict,
                                            train_fn=self.compute.train, backup_fn=None)
                    with self.assertRaises(RoundAborted):
                        r.run([1])
                    self.assertEqual(len(p.client.calls), 3)                 # 1 call + 2 revisions, no more
                    self.assertFalse((r.llm_dir(1) / "plan_validated.json").exists())
                    self.assertFalse((r.round_dir(1) / "selected.csv").exists())
                    self.assertEqual(read_json(r.llm_dir(1) / "validator_report_001.json")["status"], "invalid")
                finally:
                    shutil.rmtree(tmp)

    def test_length_retry_uses_larger_budget(self):
        p = router(finish="length")
        r = self.runner(policy="llm_s0", planner=p)
        with self.assertRaises(RoundAborted):                           # every attempt truncated
            r.run([1])
        self.assertEqual([c["max_tokens"] for c in p.client.calls], [32000, 64000, 64000])

    def test_api_error_and_missing_key(self):
        p = router()

        class RateLimited(Exception):
            status_code, body = 429, {"error": {"code": 429, "message": "free-models-per-day"}}

        def boom(**kw):
            raise RateLimited("429")
        p.client.chat.completions.create = boom
        r = self.runner(policy="llm_s0", planner=p)
        with self.assertRaises(RoundAborted):
            r.run([1])
        self.assertEqual(read_json(r.llm_dir(1) / "abort_001.json")["error_type"], "PlannerAPIError")
        resp = read_json(r.llm_dir(1) / "response_001.json")
        self.assertEqual(resp["raw"]["status_code"], 429)
        self.assertFalse((r.round_dir(1) / "selected.csv").exists())
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(PlannerAPIError):
                OpenRouterPlanner(MODEL, 32000, base_url="https://openrouter.ai/api/v1").client

    def test_api_key_never_logged(self):
        with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "sk-or-v1-SECRETVALUE"}):
            p = router()
            r = self.runner(policy="llm_s0", planner=p)
            r.run([1])
        for f in r.exp_dir.rglob("*"):
            if f.is_file():
                self.assertNotIn(b"SECRETVALUE", f.read_bytes(), f.name)


class TestModelIdentity(Base):
    def test_preflight_refuses_without_structured_output_endpoint(self):
        for eps, why in (([], "no endpoints (as for :free on 2026-12-03)"),
                         ([endpoint(structured=False)], "no structured outputs"),
                         ([endpoint(max_out=8192)], "max_completion_tokens below max_tokens")):
            with self.subTest(why):
                p = router(eps=eps)
                with self.assertRaises(ModelIdentityError):
                    p.call("s", "u", {}, max_tokens=32000)
                self.assertEqual(p.client.calls, [])                     # nothing sent
        p = router(endpoints_model="openai/gpt-oss-120b")                  # endpoint list of another slug
        with self.assertRaises(ModelIdentityError):
            p.call("s", "u", {}, max_tokens=10)
        p = router(eps=[endpoint(prompt="0.00000003", completion="0.00000015")], max_rates={
            "input": 0.0, "output": 0.0, "cached_input": 0.0})            # priced above the configured rates
        with self.assertRaises(ModelIdentityError):
            p.call("s", "u", {}, max_tokens=10)
        self.assertEqual(p.client.calls, [])

    def test_served_model_and_provider_checks(self):
        for kw in ({"served": "openai/gpt-oss-120b"}, {"served": "openai/gpt-oss-20b:free"},
                   {"served": "openrouter/auto"}, {"provider": "ProvB"}):
            with self.subTest(kw):
                with self.assertRaises(ModelIdentityError):
                    router(**kw).call("s", "u", {}, max_tokens=10)
        self.assertEqual(router().call("s", "u", {}, max_tokens=10).served_model, MODEL)
        with self.assertRaises(ModelIdentityError):
            check_served_model({"model": None}, MODEL)

    def test_wrong_model_aborts_round_without_selection_then_resumes(self):
        bad = router(served="openai/gpt-oss-120b")
        r = self.runner(policy="llm_s0", planner=bad)
        with self.assertRaises(RoundAborted):
            r.run([1])
        llm = r.llm_dir(1)
        self.assertEqual(read_json(llm / "abort_001.json")["error_type"], "ModelIdentityError")
        resp = read_json(llm / "response_001.json")
        self.assertEqual((resp["requested_model"], resp["served_model"]), (MODEL, "openai/gpt-oss-120b"))
        self.assertFalse((llm / "plan_validated.json").exists())
        self.assertFalse((r.round_dir(1) / "selected.csv").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())    # nothing revealed
        good = self.runner(policy="llm_s0", planner=router())
        good.run([1])
        self.assertEqual(read_json(llm / "plan_validated.json")["accepted_index"], 2)   # 001 kept, never overwritten
        self.assertTrue((r.round_dir(1) / "round_complete.json").exists())

    def test_replay_rejects_tampered_served_model(self):
        r = self.runner(policy="llm_s0", planner=router())
        r.run([1])
        f = r.llm_dir(1) / "response_001.json"
        d = read_json(f)
        d["served_model"] = "openai/gpt-oss-120b"
        f.write_text(json.dumps(d))
        with self.assertRaises(RoundValidationError):
            replay_round(r, r.round_dir(1), 1, set(r.seed_ids), self.lookup)


def snap_endpoint(provider="Alibaba", tag="alibaba", snapshot=None, **kw):
    e = endpoint(provider=provider, **kw)
    e["tag"] = tag
    e["name"] = f"{provider} | {snapshot or SNAPSHOT}"
    return e


def pinned_router(eps, served=None, max_rates=None, provider="Alibaba"):
    """The configured live planner: Alibaba pin, Anthropic excluded, pinned snapshot, configured rates."""
    s = runner_mod.LLMSettings.from_config(load_config(LLM_CONFIG))
    return OpenRouterPlanner(s.model, s.max_tokens, base_url=s.base_url, provider_prefs=s.provider_prefs,
                             max_rates=max_rates, snapshot=s.model_snapshot,
                             client=FakeClient(lambda kw_: test_plan(), served=served, provider=provider),
                             http_get=fake_endpoints(s.model, eps))


class TestPinnedSnapshotAndProvider(Base):
    """Configured live model: qwen/qwen4-max on Alibaba's endpoint, pinned snapshot; Anthropic never used."""
    LIVE_EPS = [snap_endpoint(prompt="0.000001425", completion="0.000004275"),
                snap_endpoint("Anthropic", "anthropic", prompt="0.000001", completion="0.000001"),  # never eligible
                snap_endpoint("DeepInfra", "deepinfra/fp8", prompt="0.000001", completion="0.000003"),
                snap_endpoint("Novita", "novita", structured=False)]

    def test_config_pins_one_paid_model_and_snapshot(self):
        s = runner_mod.LLMSettings.from_config(load_config(LLM_CONFIG))
        self.assertEqual((s.model, s.model_snapshot), ("qwen/qwen4-max", "qwen/qwen4-max-20261115"))
        self.assertFalse(s.model.startswith("anthropic/"))
        self.assertFalse(s.model.endswith(":free"))
        self.assertEqual(s.provider_prefs, {"require_parameters": True, "only": ["alibaba"],
                                            "ignore": ["anthropic"], "allow_fallbacks": False})
        self.assertEqual(runner_mod.accepted_served_models(s.model, s.model_snapshot), {s.model, s.model_snapshot})

    def test_only_pinned_provider_eligible_and_snapshot_logged(self):
        p = pinned_router(self.LIVE_EPS)
        info = p.verify_model(64000)                                   # also covers max_tokens_retry
        self.assertEqual(info["eligible_providers"], ["Alibaba"])    # Anthropic/DeepInfra/Novita excluded
        self.assertEqual(info["version"], SNAPSHOT)
        self.assertEqual({e["snapshot"] for e in info["endpoints"]}, {SNAPSHOT})

    def test_snapshot_drift_refused_before_sending(self):
        p = pinned_router([snap_endpoint(snapshot="qwen/qwen4-max-20270115")])
        with self.assertRaises(ModelIdentityError):
            p.call("s", "u", {}, max_tokens=32000)
        self.assertEqual(p.client.calls, [])

    def test_served_identity_accepts_slug_or_pinned_snapshot_only(self):
        for served in (None, SNAPSHOT):                               # None: FakeClient echoes the slug
            self.assertIn(pinned_router(self.LIVE_EPS, served=served).call("s", "u", {}, max_tokens=10).served_model,
                          {MODEL, SNAPSHOT})
        for served in ("qwen/qwen4-max-20270115", "qwen/qwen3.8-max-0902", "anthropic/claude-sonnet-5.5",
                       "openrouter/auto"):
            with self.subTest(served):
                with self.assertRaises(ModelIdentityError):
                    pinned_router(self.LIVE_EPS, served=served).call("s", "u", {}, max_tokens=10)

    def test_endpoint_priced_above_config_refused(self):
        (rate,) = CONFIG_RATES
        rates = {"input": rate["input"], "output": rate["output"], "cached_input": rate["cached_input"]}
        pinned_router(self.LIVE_EPS, max_rates=rates).verify_model(32000)            # at the configured price
        p = pinned_router([snap_endpoint(prompt="0.000002", completion="0.00001")], max_rates=rates)
        with self.assertRaises(ModelIdentityError):
            p.call("s", "u", {}, max_tokens=10)
        self.assertEqual(p.client.calls, [])

    def test_runner_end_to_end_with_snapshot_served_and_replay(self):
        p = OpenRouterPlanner(MODEL, 32000, base_url="https://openrouter.ai/api/v1",
                              provider_prefs={"require_parameters": True}, snapshot=SNAPSHOT,
                              client=FakeClient(lambda kw_: test_plan(), served=SNAPSHOT),  # dated id returned
                              http_get=fake_endpoints(MODEL, [snap_endpoint("ProvA", "prova")]))
        self.assertIsNone(router(served=SNAPSHOT).snapshot)          # without the pin the dated id is refused
        with self.assertRaises(ModelIdentityError):
            router(served=SNAPSHOT).call("s", "u", {}, max_tokens=10)
        r = self.runner(policy="llm_s0", planner=p)
        r.run([1])
        self.assertEqual(read_json(r.llm_dir(1) / "response_001.json")["served_model"], SNAPSHOT)
        prior = set(r.seed_ids)
        replay_round(r, r.round_dir(1), 1, prior, self.lookup)
        f = r.llm_dir(1) / "response_001.json"
        d = read_json(f)
        d["served_model"] = "qwen/qwen4-max-20270115"                # another snapshot never replays
        d["model_info"] = dict(d.get("model_info") or {}, version="qwen/qwen4-max-20270115")
        f.write_text(json.dumps(d))
        with self.assertRaises(RoundValidationError):
            replay_round(r, r.round_dir(1), 1, prior, self.lookup)

    def test_anthropic_never_eligible_even_if_pinned_by_mistake(self):
        s = runner_mod.LLMSettings.from_config(load_config(LLM_CONFIG))
        prefs = dict(s.provider_prefs, only=["anthropic", "alibaba"])  # the planner ignores it regardless
        p = OpenRouterPlanner(s.model, s.max_tokens, base_url=s.base_url, provider_prefs=prefs,
                              snapshot=s.model_snapshot, client=FakeClient(lambda kw_: test_plan()),
                              http_get=fake_endpoints(s.model, [snap_endpoint("Anthropic", "anthropic")]))
        with self.assertRaises(ModelIdentityError):
            p.call("s", "u", {}, max_tokens=10)
        self.assertEqual(p.client.calls, [])

    def test_anthropic_served_provider_refused(self):
        for prov in ("Anthropic", "anthropic"):
            with self.subTest(prov), self.assertRaises(ModelIdentityError):
                pinned_router(self.LIVE_EPS, provider=prov).call("s", "u", {}, max_tokens=10)

    def test_request_sends_pin_and_exclusion(self):
        p = pinned_router(self.LIVE_EPS)
        p.call("s", "u", {}, max_tokens=10)
        (kw,) = p.client.calls
        self.assertEqual(kw["model"], "qwen/qwen4-max")
        self.assertEqual(kw["extra_body"]["provider"], {"require_parameters": True, "only": ["alibaba"],
                                                        "ignore": ["anthropic"], "allow_fallbacks": False})
        self.assertNotIn("models", kw)
        self.assertNotIn("models", kw["extra_body"])

    def test_config_refuses_anthropic(self):
        import dataclasses
        from sciloop.loop import ExperimentError
        cfg = load_config(LLM_CONFIG)
        base = cfg.extensions["llm"]
        for change in ({"model": "anthropic/claude-sonnet-5.5", "model_snapshot": None,
                        "pricing": dict(base["pricing"], model="anthropic/claude-sonnet-5.5")},
                       {"provider_prefs": dict(base["provider_prefs"], only=["anthropic"])},
                       {"provider_prefs": dict(base["provider_prefs"], only=["anthropic/fast"])},
                       {"provider_prefs": {k: v for k, v in base["provider_prefs"].items() if k != "ignore"}}):
            with self.subTest(change):
                llm = dict(base, **change)
                with self.assertRaises(ExperimentError):
                    runner_mod.LLMSettings.from_config(dataclasses.replace(cfg, extensions=dict(cfg.extensions,
                                                                                                llm=llm)))

    def test_s1_worst_case_cost_at_configured_rates_fits_cap(self):
        cfg = llm_config(self.tmp, self.meta_path, self.sha)
        r = self.runner(policy="llm_s0", planner=router(), cfg=cfg)
        s = r.settings
        user = "x" * 60000                                             # >> the real round-1 user message
        first = r.worst_case_call_usd(user, s.max_tokens)
        retry = r.worst_case_call_usd(user, s.max_tokens_retry)
        self.assertAlmostEqual(first, (len(runner_mod.SYSTEM_PROMPT) + len(user) + len(json.dumps(
            runner_mod.api_schema()))) / 1.5 * 1.425 / 1e6 + 32000 * 4.275 / 1e6, places=9)
        self.assertLess(first, s.dry_run_max_usd)
        self.assertLess(first + first + retry, 1.20 + 0.5)              # documents the 3-call bound


class TestSpendCaps(Base):
    def test_cap_is_enforced_with_a_priced_schedule(self):
        p = router()
        r = self.runner(policy="llm_s0", planner=p, cfg=priced_cfg(self, RATES_2026))
        out = self.tmp / "dry"
        with self.assertRaises(RoundAborted):
            r.plan_only(out, max_usd=0.05)          # worst case of one call (32k at $3.75/M) is ~$0.13
        self.assertEqual(p.client.calls, [])
        self.assertEqual(read_json(out / "abort_001.json")["error_type"], "SpendCapExceeded")
        self.assertFalse((out / "request_001.json").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())

    def test_free_schedule_cap_checked_and_never_raised_by_caller(self):
        p = router()
        r = self.runner(policy="llm_s0", planner=p, cfg=priced_cfg(self, ZERO_RATES))
        summary = r.plan_only(self.tmp / "dry", max_usd=50.0)          # capped at the config's 1.20
        self.assertEqual(r._dry_run_cap, 1.20)
        self.assertEqual(summary["plan_status"], "accepted")
        self.assertEqual(len(p.client.calls), 1)
        self.assertEqual(r.worst_case_call_usd("x" * 40000, 64000), 0.0)    # zero-price schedule
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())  # plan only: no reveal
        # The cap still binds on spend OpenRouter reports, even for a :free model.
        d = self.tmp / "dry2"
        d.mkdir()
        (d / "response_001.json").write_text(json.dumps({"usage": {"reported_cost_usd": 1.25}, "date_utc": "2026-12-03"}))
        r2 = self.runner(policy="llm_s0", planner=router(), cfg=priced_cfg(self, ZERO_RATES))
        with self.assertRaises(RoundAborted):
            r2.plan_only(d)
        self.assertEqual(read_json(d / "abort_001.json")["error_type"], "SpendCapExceeded")
        self.assertEqual(r2.planner.client.calls, [])

    def test_dry_run_resume_after_api_error_is_append_only(self):
        p = router()

        def unavailable(**kw):
            raise RuntimeError("503 UNAVAILABLE")
        good = p.client.chat.completions.create
        p.client.chat.completions.create = unavailable
        r = self.runner(policy="llm_s0", planner=p)
        out = self.tmp / "llm_dry_runs" / "s1_openrouter_001"
        with self.assertRaises(RoundAborted):
            r.plan_only(out)
        first = {f.name: f.read_bytes() for f in out.iterdir()}
        p.client.chat.completions.create = good
        summary = self.runner(policy="llm_s0", planner=p).plan_only(out)
        self.assertEqual(summary["plan_status"], "accepted")
        for name, data in first.items():                                  # nothing overwritten
            self.assertEqual((out / name).read_bytes(), data)
        self.assertEqual(read_json(out / "plan_validated.json")["accepted_index"], 2)
        self.assertEqual(read_json(out / "cost.json")["calls"], 2)

    def test_campaign_cap_counts_previous_rounds(self):
        cfg = priced_cfg(self, RATES_2026, spend={"dry_run_max_usd": 1.2, "campaign_max_usd": 0.305})
        p = router()
        r = self.runner(policy="llm_s0", planner=p, cfg=cfg)
        r.worst_case_call_usd = lambda user, max_tokens: 0.30
        with mock.patch.object(runner_mod, "_today", return_value="2026-12-03"):
            r.run([1])
            self.assertAlmostEqual(r.spent_usd([r.llm_dir(1)]), 0.0084)
            with self.assertRaises(RoundAborted):
                r.run([2])
        self.assertEqual(len(p.client.calls), 1)
        self.assertEqual(read_json(r.llm_dir(2) / "abort_001.json")["error_type"], "SpendCapExceeded")
        self.assertFalse((r.round_dir(2) / "selected.csv").exists())


class TestPreflight(Base):
    def test_preflight_exact_request_and_validation(self):
        from sciloop.llm_controller.preflight import candidate_config, run_preflight
        cfg = candidate_config(self.cfg, MODEL, "ProvA")
        self.assertEqual(cfg.extensions["llm"]["provider_prefs"],
                         {"require_parameters": True, "only": ["ProvA"], "ignore": ["anthropic"],
                          "allow_fallbacks": False})                    # Anthropic exclusion kept
        p = router(eps=[endpoint("ProvA"), endpoint("ProvB")])
        p.provider_prefs = cfg.extensions["llm"]["provider_prefs"]
        r = self.runner(policy="llm_s0", planner=p, cfg=cfg)
        out = self.tmp / "llm_preflight" / "pf1" / "m"
        summ = run_preflight(r, out, trials=2, pause_s=0)
        self.assertEqual(summ["endpoint_preflight"]["eligible_providers"], ["ProvA"])   # pin applied
        self.assertEqual(summ["valid_trials"], 2)
        self.assertEqual(len(p.client.calls), 2)
        # identical to the request the runner sends in S1
        r2 = self.runner(policy="llm_s0", planner=router(), cfg=cfg)
        r2.planner.provider_prefs = p.provider_prefs
        r2.plan_only(self.tmp / "dry")
        self.assertEqual(read_json(out / "request.json"), read_json(self.tmp / "dry" / "request_001.json")["body"])
        t = read_json(out / "trial_01_attempt_0.json")
        self.assertEqual((t["validation"]["status"], t["allocation"]["n_picks"], t["allocation"]["overlaps_seed"]),
                         ("valid", K, False))
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())
        with self.assertRaises(FileExistsError):
            run_preflight(r, out, trials=1, pause_s=0)

    def test_preflight_revision_loop_matches_runner(self):
        from sciloop.llm_controller.preflight import candidate_config, run_preflight
        cfg = candidate_config(self.cfg, MODEL, "ProvA")

        def fn(kw):                                   # bad ids first, fixed after the validator report
            p = test_plan()
            if "R01-H1" not in json.dumps(kw["messages"][1]["content"]) and len(calls) == 1:
                for i, h in enumerate(p["hypotheses"]):
                    h["id"] = f"R01-H{i + 1}"
            return p
        calls = []
        pl = router()
        orig = pl.client.chat.completions.create
        pl.client.chat.completions.create = lambda **kw: (calls.append(kw), orig(**kw))[1]
        pl.client.plan_fn = fn
        pl.provider_prefs = cfg.extensions["llm"]["provider_prefs"]
        r = self.runner(policy="llm_s0", planner=pl, cfg=cfg)
        summ = run_preflight(r, self.tmp / "pf" / "rev", trials=1, pause_s=0, revisions=2)
        att = summ["trials"][0]["attempts"]
        self.assertEqual([a["validation_status"] for a in att], ["invalid", "valid"])
        self.assertEqual(att[0]["hypothesis_ids"][0], "R01-H1")
        self.assertTrue(summ["trials"][0]["ok"])
        # the revision message is the runner's own: previous plan + validator errors
        self.assertIn("'R01-H1' not in ['H1'", calls[1]["messages"][1]["content"])   # id enum (was pattern)

    def test_preflight_records_failures_without_raising(self):
        from sciloop.llm_controller.preflight import candidate_config, run_preflight
        cfg = candidate_config(self.cfg, MODEL, "ProvA")
        p = router(served="openai/gpt-oss-120b", text='{"hypotheses": "oops"}')
        p.provider_prefs = cfg.extensions["llm"]["provider_prefs"]
        r = self.runner(policy="llm_s0", planner=p, cfg=cfg)
        summ = run_preflight(r, self.tmp / "pf" / "a", trials=1, pause_s=0)
        tr = summ["trials"][0]["attempts"][0]
        self.assertEqual((tr["ok"], tr["identity_ok"], tr["json_ok"], tr["validation_status"]),
                         (False, False, True, "invalid"))
        p2 = router(eps=[endpoint("ProvB")])                                  # pinned provider absent
        p2.provider_prefs = cfg.extensions["llm"]["provider_prefs"]
        r2 = self.runner(policy="llm_s0", planner=p2, cfg=cfg)
        summ = run_preflight(r2, self.tmp / "pf" / "b", trials=1, pause_s=0)
        self.assertFalse(summ["endpoint_preflight"]["ok"])
        self.assertEqual(p2.client.calls, [])


class TestFiveRoundCampaign(Base):
    def test_five_round_feedback_loop_and_resume(self):
        cfg = llm_config(self.tmp, self.meta_path, self.sha, n_rounds=5)
        seen = []

        def fn(ctx):
            st = ctx["state"]
            seen.append((st["round"], st["rounds_total"], st["budget"]["remaining"],
                         len(st["history"]["hypothesis_ledger"]), st["history"]["notebook"]))
            p = test_plan()
            p["notebook"] = f"after round {st['round']}"
            if st["round"] >= 2:                                       # use feedback: revise a ledger entry
                p["hypotheses"][0]["revises"] = f"R{st['round'] - 1:02d}-H1"
            return p
        compute = StubCompute(fail_at=(3, 2))                          # crash mid-campaign (round 3 training)
        r = LLMExperimentRunner(cfg, "smoke_stub", planner=StubPlanner(fn), metadata=self.meta,
                                wbm=wbm_stub(self.ids), oracle_lookup=self.lookup, predict_fn=compute.predict,
                                train_fn=compute.train, backup_fn=None)
        with self.assertRaises(RuntimeError):
            r.run()
        compute.fail_at = None
        r2 = LLMExperimentRunner(cfg, "smoke_stub", planner=StubPlanner(fn), metadata=self.meta,
                                 wbm=wbm_stub(self.ids), oracle_lookup=self.lookup, predict_fn=compute.predict,
                                 train_fn=compute.train, backup_fn=None)
        r2.run()
        self.assertEqual(r2.completed_rounds(), [1, 2, 3, 4, 5])
        # one planning call per round: round 3's plan was not re-requested on resume
        self.assertEqual([s[0] for s in seen], [1, 2, 3, 4, 5])
        for rnd, total, remaining, n_ledger, notebook in seen:
            self.assertEqual(total, 5)
            self.assertEqual(remaining, (5 - rnd + 1) * K)              # budget remaining before the round
            self.assertEqual(n_ledger, 4 * (rnd - 1))                  # all earlier hypotheses are in memory
            self.assertEqual(notebook, "" if rnd == 1 else f"after round {rnd - 1}")
        queried = set()
        for rnd in range(1, 6):
            queried |= set(pd.read_csv(r2.round_dir(rnd) / "selected.csv").material_id)
        self.assertEqual(len(queried), 5 * K)
        self.assertFalse(r2.round_dir(6).exists())
        led = read_json(r2.llm_dir(5) / "ledger_after.json")
        self.assertEqual(len(led), 20)
        self.assertEqual(led[-4]["revises"], "R04-H1")


class TestRefusals(Base):
    def test_frozen_baselines_refused(self):
        for pol in ("greedy", "random", "uncertainty", "hybrid"):
            with self.assertRaises(ExperimentError):
                self.runner(policy=pol)
            with self.assertRaises(ExperimentError):            # frozen in the LLM config for the base runner too
                ExperimentRunner(self.cfg, pol, oracle_lookup=self.lookup, backup_fn=None)

    def test_planner_kind_must_match_config(self):
        with self.assertRaises(ExperimentError):
            self.runner(policy="llm_s0", planner=StubPlanner(lambda c: test_plan()))
        with self.assertRaises(ExperimentError):
            self.runner(policy="scripted_c0", planner=StubPlanner(lambda c: test_plan()))

    def test_replicate_success_requires_supported_parent(self):
        def fn(ctx):
            p = test_plan()
            if ctx["round"] == 2:
                p["hypotheses"][3] = hyp("H4", "replicate_success", F(), quota=1, revises="R01-H9")
            return p
        stub = StubPlanner(fn)
        r = self.runner(planner=stub)
        with self.assertRaises(RoundAborted):                           # round 2 never valid: fail closed
            r.run([1, 2])
        self.assertFalse((r.round_dir(2) / "selected.csv").exists())
        rep = read_json(r.llm_dir(2) / "validator_report_001.json")
        self.assertEqual(rep["status"], "invalid")
        self.assertTrue(any("replicate_success" in e or "revises" in e for e in rep["errors"]))



class TestDeferredBackupCampaign(Base):
    """GPU runner with deferred backups (as in modal_llm.experiment), then the CPU sweep."""

    def _runner(self):
        from sciloop.storage import deferred_backup
        return LLMExperimentRunner(self.cfg, "smoke_stub", planner=StubPlanner(lambda ctx: test_plan()),
                                   metadata=self.meta, wbm=wbm_stub(self.ids), oracle_lookup=self.lookup,
                                   predict_fn=self.compute.predict, train_fn=self.compute.train,
                                   backup_fn=deferred_backup)

    def test_rounds_complete_without_upload_then_cpu_sweep_backs_up(self):
        from sciloop import storage
        with mock.patch("subprocess.run", side_effect=AssertionError("rclone called in the GPU runner")):
            r = self._runner()
            r.run([1])                                            # "crash" after round 1 ...
            r2 = self._runner()                                   # ... resume in a fresh runner
            r2.run()
        self.assertEqual(r2.completed_rounds(), list(range(1, self.cfg.budget.n_rounds + 1)))
        self.assertFalse((r2.exp_dir / "backup_log.jsonl").exists())
        calls = []

        def fake(local, remote, *, log_path=None):
            calls.append(remote)
            with open(log_path, "a") as f:
                f.write(json.dumps({"remote": remote, "verified": True}) + "\n")
        rep = storage.backup_completed_rounds(self.cfg, r2.exp_dir, backup_fn=fake)
        self.assertEqual(rep["uploaded"], [f"round_{i:02d}" for i in range(1, self.cfg.budget.n_rounds + 1)])
        self.assertEqual(calls, [r2._remote(i) for i in range(1, self.cfg.budget.n_rounds + 1)])
        prior = set(r2.seed_ids)
        for i in range(1, self.cfg.budget.n_rounds + 1):           # backup deferral changes no round
            replay_round(r2, r2.round_dir(i), i, set(prior), self.lookup)
            prior |= set(pd.read_csv(r2.round_dir(i) / "selected.csv", dtype={"material_id": str}).material_id)


class TestConsistencyAuditInRunner(Base):
    def test_audit_written_before_selection_carried_to_ledger_and_replayed(self):
        r = self.runner()
        seen = {}
        orig = r.oracle.reveal

        def reveal(ids, **kw):                                         # state of the round at reveal time
            seen["audit"] = (r.llm_dir(kw["round_number"]) / "consistency_audit.json").exists()
            seen["selected"] = (r.round_dir(kw["round_number"]) / "selected.csv").exists()
            return orig(ids, **kw)
        r.oracle.reveal = reveal
        r.run([1])
        self.assertEqual(seen, {"audit": True, "selected": True})
        audit = read_json(r.llm_dir(1) / "consistency_audit.json")
        self.assertTrue(audit["never_edits_plan"])
        self.assertEqual(audit["n_critical"], 0)
        ledger = read_json(r.llm_dir(1) / "ledger_after.json")
        self.assertEqual({e["id"]: e["consistency_flags"] for e in ledger},
                         {f"R01-{h['id']}": sorted({f["code"] for f in h["flags"]}) for h in audit["hypotheses"]})
        replay_round(r, r.round_dir(1), 1, set(r.seed_ids), self.lookup)
        f = r.llm_dir(1) / "consistency_audit.json"
        d = read_json(f)
        d["hypotheses"][0]["flags"] = []
        f.write_text(json.dumps(d, indent=1))
        with self.assertRaises(RoundValidationError):
            replay_round(r, r.round_dir(1), 1, set(r.seed_ids), self.lookup)


if __name__ == "__main__":
    unittest.main()
