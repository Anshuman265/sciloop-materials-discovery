"""Machine-readable scope declarations (D10): selection_scope decides whether edge concentration is
critical; composition_scope / allowed_composition decide whether extra elements are critical. CPU
only: synthetic frames and stub planners, no API, no GPU, no reveal outside temporary test roots."""
import copy
import json
import unittest

import pandas as pd

from sciloop.llm_controller.allocate import allocate
from sciloop.llm_controller.consistency import declared_scopes, selection_preview
from sciloop.llm_controller.dsl import FilterContext
from sciloop.llm_controller.planner import C0_SCOPES, ScriptedPlanner, StubPlanner, scripted_c0_plan, \
    strict_schema_problems
from sciloop.llm_controller.prompts import SYSTEM_PROMPT
from sciloop.llm_controller.runner import LeakageError
from sciloop.llm_controller.schema import (COMPOSITION_SCOPES, HYPOTHESIS_SCHEMA, SELECTION_SCOPES, api_schema,
                                           check_structure)
from sciloop.llm_controller.validate_plan import validate_plan
from tests.llm_helpers import F, atom, hyp, plan, read_json, test_plan
from tests.test_llm_consistency_gate import AH, audit_of, s1o4_like_frame
from tests.test_llm_runner import Base

SCOPE_KEYS = ("selection_scope", "composition_scope", "allowed_composition")
NI_BOUND = F([atom("contains_any", ["Ni"])], [atom("mu_range", high=0.08)])
CLOSED_AH = {"all_of": AH["all_of"] + [{"any_of": [atom("elements_within", ["alkali", "halogen"])]}]}


def validate(p, fr=None):
    fr = fr or s1o4_like_frame()
    return validate_plan(p, frame=fr, ctx=FilterContext(), ledger_index={},
                         k=sum(h["quota"] for h in p["hypotheses"]), min_quota=1, replicate=0, round_number=1)


def flags_of(a, hid="H1"):
    return {f["code"]: f for h in a["hypotheses"] if h["id"] == hid for f in h["flags"]}


class TestScopeSchemaAndValidator(unittest.TestCase):
    def test_schema_strict_required_and_enums(self):
        for k in SCOPE_KEYS:
            self.assertIn(k, HYPOTHESIS_SCHEMA["required"])
        sent = api_schema()
        props = sent["properties"]["hypotheses"]["items"]["properties"]
        self.assertEqual(props["selection_scope"]["enum"], list(SELECTION_SCOPES))
        self.assertEqual(props["composition_scope"]["enum"], list(COMPOSITION_SCOPES))
        self.assertEqual(strict_schema_problems(sent), [])
        self.assertEqual(check_structure(test_plan()), [])

    def test_undeclared_or_unknown_scope_is_structurally_invalid(self):
        legacy = test_plan()
        for h in legacy["hypotheses"]:
            for k in SCOPE_KEYS:
                del h[k]
        self.assertTrue(any("missing" in e for e in check_structure(legacy)))
        bad = test_plan()
        bad["hypotheses"][0]["selection_scope"] = "lowest_slice"
        self.assertTrue(check_structure(bad))

    def test_semantic_scope_rules(self):
        def errs(**kw):
            return validate(plan([hyp("H1", "explore_unqueried_region", CLOSED_AH, quota=4, **kw)]))["errors"]
        self.assertEqual(errs(comp="restricted", allowed=["alkali", "halogen"]), [])
        self.assertEqual(errs(comp="restricted", allowed=["Cs", "alkali", "I"]), [])         # mixed, redundant
        self.assertEqual(errs(comp="inclusive", allowed=[]), [])                              # empty core allowed
        self.assertEqual(errs(scope="top_ranked"), [])
        self.assertTrue(any("top_ranked" in e for e in errs(scope="top_ranked", key="random")))
        self.assertTrue(any("nonempty" in e for e in errs(comp="restricted", allowed=[])))
        self.assertTrue(any("empty allowed_composition" in e for e in errs(comp="unrestricted", allowed=["alkali"])))
        self.assertTrue(any("duplicate" in e for e in errs(comp="restricted", allowed=["alkali", "alkali"])))
        self.assertTrue(any("neither element groups" in e for e in errs(comp="restricted", allowed=["alkalis"])))
        self.assertTrue(any("neither element groups" in e for e in errs(comp="inclusive", allowed=["Xx"])))


class TestSelectionScope(unittest.TestCase):
    def test_lowest_mu_objective_is_informational_with_same_statistics(self):     # S1-004 H1
        top = audit_of(plan([hyp("H1", "exploit_family", NI_BOUND, quota=8, mpc=2, scope="top_ranked")]))[0]
        reg = audit_of(plan([hyp("H1", "exploit_family", NI_BOUND, quota=8, mpc=2, scope="region")]))[0]
        ft, fr_ = flags_of(top), flags_of(reg)
        self.assertEqual(ft["bound_edge_concentration"]["severity"], "informational")
        self.assertEqual(ft["bound_edge_concentration"]["severity_basis"], "selection_scope=top_ranked")
        self.assertEqual(top["n_critical"], 0)
        self.assertEqual(fr_["bound_edge_concentration"]["severity"], "critical")      # broader-region claim
        self.assertEqual(reg["n_critical"], 1)
        tc, rc = top["hypotheses"][0]["checks"], reg["hypotheses"][0]["checks"]
        self.assertEqual(tc["bounds"], rc["bounds"])                                   # percentiles preserved
        self.assertEqual(tc["mu_percentile_of_picks_within_eligible"], rc["mu_percentile_of_picks_within_eligible"])
        self.assertLessEqual(tc["bounds"][0]["pick_percentile_within_eligible"]["max"], 0.25)

    def test_region_without_bound_concentrated_is_critical(self):
        nob = F([atom("contains_any", ["Ni"])])
        a = audit_of(plan([hyp("H1", "exploit_family", nob, quota=8, scope="region")]))[0]
        self.assertEqual(flags_of(a)["region_edge_concentration"]["severity"], "critical")
        a2 = audit_of(plan([hyp("H1", "exploit_family", nob, quota=8, key="random", scope="region")]))[0]
        self.assertNotIn("region_edge_concentration", flags_of(a2))                    # spread picks: no flag

    def test_unpicked_or_alternative_is_coverage_not_failure(self):
        lst = F([atom("contains_group", ["lanthanide"])], [atom("contains_any", ["Pb", "Sn", "Ga"])],
                [atom("contains_group", ["halogen"], negate=True)])
        for sc in ("top_ranked", "region"):
            a = audit_of(plan([hyp("H1", "exploit_family", lst, quota=6, scope=sc)]))[0]
            self.assertEqual(flags_of(a)["listed_alternative_unpicked"]["severity"], "informational")
            cov = a["hypotheses"][0]["checks"]["alternative_coverage"]
            self.assertTrue(any(c["eligible"] > 0 and c["picked"] == 0 for c in cov))   # still reported

    def test_legacy_plan_uses_conservative_defaults(self):
        p = plan([hyp("H1", "exploit_family", NI_BOUND, quota=8)])
        for k in SCOPE_KEYS:
            del p["hypotheses"][0][k]
        a = audit_of(p)[0]
        sc = a["hypotheses"][0]["checks"]["scope"]
        self.assertEqual((sc["selection_scope"], sc["composition_scope"], sc["scope_declared"]),
                         ("region", "unrestricted", False))
        self.assertEqual(flags_of(a)["bound_edge_concentration"]["severity"], "critical")
        self.assertTrue(declared_scopes(test_plan()["hypotheses"][0])["scope_declared"])


class TestCompositionScope(unittest.TestCase):
    def test_restricted_violation_is_critical(self):                                 # S1-004 H4
        a, picks, fr, _ = audit_of(plan([hyp("H1", "explore_unqueried_region", AH, quota=6,
                                             comp="restricted", allowed=["alkali", "halogen"])]))
        f = flags_of(a)["composition_scope_violated"]
        self.assertEqual(f["severity"], "critical")
        cs = a["hypotheses"][0]["checks"]["composition"]["scope"]
        self.assertEqual(cs["outside_element_counts"], {"Pt": 6})          # the six K-Pt-F picks
        self.assertEqual((cs["eligible_outside"], cs["eligible_inside"]), (10, 12))
        self.assertEqual(cs["picks_outside"], 6)
        self.assertNotIn("unconstrained_additional_elements", flags_of(a))           # superseded by the scope check

    def test_restricted_satisfied_by_elements_within(self):
        for allowed in (["alkali", "halogen"], ["Cs", "I", "Na", "Rb", "Br"]):
            a = audit_of(plan([hyp("H1", "explore_unqueried_region", CLOSED_AH, quota=6, key="random",
                                   comp="restricted", allowed=allowed)]))[0]
            cs = a["hypotheses"][0]["checks"]["composition"]["scope"]
            self.assertEqual((cs["picks_outside"], cs["eligible_outside"]), (0, 0))
            self.assertNotIn("composition_scope_violated", flags_of(a))
            self.assertEqual(a["n_critical"], 0)

    def test_restricted_intermetallic_with_anion_picks_is_critical(self):           # S1-004 H5
        loose = F([atom("contains_group", ["lanthanide"])], [atom("contains_any", ["Pb", "Sn", "Ga"])])
        a = audit_of(plan([hyp("H1", "exploit_family", loose, quota=10, scope="top_ranked", comp="restricted",
                               allowed=["lanthanide", "Pb", "Sn", "Ga"])]))[0]
        self.assertIn("I", a["hypotheses"][0]["checks"]["composition"]["scope"]["outside_element_counts"])
        self.assertEqual({c["code"] for c in a["critical"]}, {"composition_scope_violated"})

    def test_inclusive_reports_additional_elements_without_blocking(self):
        a = audit_of(plan([hyp("H1", "explore_unqueried_region", AH, quota=6, scope="top_ranked",
                               comp="inclusive", allowed=["alkali", "halogen"])]))[0]
        f = flags_of(a)["composition_additional_elements"]
        self.assertEqual(f["severity"], "informational")
        cs = a["hypotheses"][0]["checks"]["composition"]["scope"]
        self.assertEqual(cs["additional_element_counts"], {"Pt": 6})
        self.assertEqual(cs["core_source"], "allowed_composition")
        self.assertEqual(a["n_critical"], 0)
        a2 = audit_of(plan([hyp("H1", "explore_unqueried_region", AH, quota=6, scope="top_ranked",
                                comp="inclusive")]))[0]
        self.assertEqual(a2["hypotheses"][0]["checks"]["composition"]["scope"]["core_source"],
                         "filter_named_elements")

    def test_unrestricted_reports_diagnostics_without_blocking(self):
        a = audit_of(plan([hyp("H1", "explore_unqueried_region", AH, quota=6, scope="top_ranked")]))[0]
        fl = flags_of(a)
        self.assertNotIn("composition_scope_violated", fl)
        self.assertNotIn("composition_additional_elements", fl)
        self.assertEqual(fl["unconstrained_additional_elements"]["severity"], "informational")
        self.assertIn("Pt", a["hypotheses"][0]["checks"]["composition"]["element_counts"])
        self.assertEqual(a["n_critical"], 0)


class TestScopePreviewAndPrompt(unittest.TestCase):
    def test_preview_carries_scopes_and_passes_leakage_check(self):
        p = plan([hyp("H1", "explore_unqueried_region", AH, quota=6, comp="restricted", allowed=["alkali", "halogen"]),
                  hyp("H2", "exploit_family", NI_BOUND, quota=6, scope="top_ranked")])
        a, _, fr, _ = audit_of(p)
        pv = selection_preview(a)
        h1, h2 = pv["hypotheses"]
        self.assertEqual((h1["composition_scope"], h1["allowed_composition"]), ("restricted", ["alkali", "halogen"]))
        self.assertEqual(h1["composition_scope_diagnostics"]["picks_outside"], 6)
        self.assertEqual(h2["selection_scope"], "top_ranked")
        self.assertEqual(json.dumps(pv), json.dumps(selection_preview(audit_of(p)[0])))   # deterministic
        checker = type("R", (), {})()
        from sciloop.llm_controller.runner import LLMExperimentRunner
        LLMExperimentRunner._check_preview(checker, pv, fr)                          # no exception
        leaked = copy.deepcopy(pv)
        leaked["hypotheses"][0]["allowed_composition"] = [str(fr.ids[3])]
        with self.assertRaises(LeakageError):
            LLMExperimentRunner._check_preview(checker, leaked, fr)

    def test_prompt_documents_scopes(self):
        for needle in ("selection_scope", "top_ranked", "composition_scope", "allowed_composition",
                       "restricted", "inclusive", "unrestricted", "never its claim text"):
            self.assertIn(needle, SYSTEM_PROMPT)


class TestC0Frozen(unittest.TestCase):
    STATE = {"budget": {"batch_size": 20},
             "element_table": {"columns": ["element", "n_pool", "n_revealed", "median_residual_revealed(n>=3)"],
                               "rows": [["Ni", 200, 6, -0.05], ["Cs", 10, 5, 0.02]]}}

    def test_c0_selection_identical_with_and_without_declarations(self):
        p = scripted_c0_plan(self.STATE)
        self.assertEqual(check_structure(p), [])
        self.assertTrue(all({k: h[k] for k in SCOPE_KEYS} == C0_SCOPES for h in p["hypotheses"]))
        bare = copy.deepcopy(p)
        for h in bare["hypotheses"]:
            for k in SCOPE_KEYS:
                del h[k]
        fr = s1o4_like_frame()
        a, ra = allocate(p, fr, FilterContext(), k=20, replicate=0, round_number=1)
        b, rb = allocate(bare, fr, FilterContext(), k=20, replicate=0, round_number=1)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(json.dumps(ra, sort_keys=True), json.dumps(rb, sort_keys=True))


class TestScopeRunner(Base):
    def violating(self):
        p = test_plan()
        p["hypotheses"][1].update(composition_scope="restricted", allowed_composition=["O", "Li"])
        return p

    def test_restricted_violation_triggers_preview_and_revision(self):
        stub = StubPlanner(lambda ctx: self.violating() if ctx["preview"] is None else test_plan(),
                           consistency_gate=True)
        r = self.runner(planner=stub)
        r.run([1])
        llm = r.llm_dir(1)
        self.assertEqual({c["code"] for c in read_json(llm / "consistency_audit_001.json")["critical"]},
                         {"composition_scope_violated"})
        pv = read_json(llm / "selection_preview_001.json")
        self.assertEqual(pv["hypotheses"][1]["composition_scope"], "restricted")
        rec = read_json(llm / "plan_validated.json")
        self.assertEqual((rec["accepted_index"], rec["selection_preview_index"]), (2, 1))
        alloc = read_json(llm / "allocation_report.json")
        self.assertEqual((alloc["planner"], alloc["consistency_gate"]), ("stub", True))

    def test_unresolved_restricted_violation_fails_closed(self):
        stub = StubPlanner(lambda ctx: self.violating(), consistency_gate=True)
        r = self.runner(planner=stub)
        with self.assertRaises(Exception):
            r.run([1])
        llm = r.llm_dir(1)
        self.assertTrue((llm / "consistency_failed_002.json").exists())
        self.assertFalse((r.round_dir(1) / "selected.csv").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())

    def test_scope_revision_is_deterministic_across_independent_runs(self):
        outs = []
        for name in ("a", "b"):
            stub = StubPlanner(lambda ctx: self.violating() if ctx["preview"] is None else test_plan(),
                               consistency_gate=True)
            out = self.tmp / "llm_dry_runs" / name
            self.runner(planner=stub).plan_only(out)
            outs.append(out)
        for f in ("consistency_audit_001.json", "selection_preview_001.json", "consistency_audit_002.json",
                  "consistency_audit.json"):
            self.assertEqual((outs[0] / f).read_bytes(), (outs[1] / f).read_bytes(), f)
        self.assertEqual(read_json(outs[0] / "request_002.json")["body"], read_json(outs[1] / "request_002.json")["body"])

    def test_c0_is_ungated_and_labelled(self):
        r = self.runner(policy="scripted_c0", planner=ScriptedPlanner())
        r.run([1])
        alloc = read_json(r.llm_dir(1) / "allocation_report.json")
        self.assertEqual((alloc["planner"], alloc["consistency_gate"]), ("scripted", False))
        plan_ = read_json(r.llm_dir(1) / "plan_validated.json")["plan"]
        self.assertTrue(all(h["selection_scope"] == "top_ranked" for h in plan_["hypotheses"]))


if __name__ == "__main__":
    unittest.main()
