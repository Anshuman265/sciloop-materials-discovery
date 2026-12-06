"""elements_within, consistency-audit severities, the label-free selection preview and the fail-closed
selection-preview revision (S1-004 follow-up). CPU only: synthetic frames and stub planners, no API."""
import hashlib
import json
import re
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import sciloop.llm_controller.runner as runner_mod
from sciloop.llm_controller.allocate import allocate
from sciloop.llm_controller.candidates import CandidateFrame, sigma_quantiles
from sciloop.llm_controller.consistency import (CRITICAL_CODES, INFORMATIONAL_CODES, SCOPE_DEPENDENT_CODES,
                                                consistency_audit, critical_flags,
                                                selection_preview)
from sciloop.llm_controller.dsl import ELEMENT_GROUPS, FilterContext, Vocabulary, atom_mask, validate_atom
from sciloop.llm_controller.planner import (OpenRouterPlanner, ScriptedPlanner, StubPlanner,
                                            strict_schema_problems)
from sciloop.llm_controller.prompts import SYSTEM_PROMPT
from sciloop.llm_controller.runner import ExperimentError, RoundAborted, replay_round
from sciloop.llm_controller.schema import ACTION_SCHEMA, api_schema, check_structure
from sciloop.validate import RoundValidationError
from tests.llm_helpers import F, atom, hyp, plan, read_json, test_plan
from tests.test_llm_runner import Base


# -- synthetic frame reproducing the S1-004 H4 / H5 / H6 situations ----------------------------------
def s1o4_like_frame():
    rows = []
    # alkali hexafluoroplatinates / arsenates: lowest mu (as in the real pool)
    rows += [(("F", "K", "Pt"), -0.010 + 0.0001 * i) for i in range(6)]
    rows += [(("As", "Cs", "F"), -0.005 + 0.0001 * i) for i in range(4)]
    # pure alkali halides: slightly higher mu
    rows += [(("Cs", "I"), 0.005 + 0.001 * i) for i in range(6)] + [(("Br", "Na", "Rb"), 0.010 + 0.001 * i)
                                                                    for i in range(6)]
    # lanthanide halides / tellurides (anions) at low mu, anion-free intermetallics just above
    rows += [(("I", "Nd", "Pb"), -0.008 + 0.0002 * i) for i in range(10)]
    rows += [(("La", "Sn"), -0.001 + 0.0005 * i) for i in range(10)]
    rows += [(("Ga", "Nd"), 0.004 + 0.0005 * i) for i in range(10)]
    # a broad family for bound tests: Ni-Si over a wide mu range, one extreme outlier
    rows += [(("Ni", "Si", "Th"), -0.20)] + [(("Ni", "Si", "Th"), 0.0005 * i) for i in range(199)]
    n = len(rows)
    els = [r[0] for r in rows]
    mu = np.array([r[1] for r in rows], float)
    sigma = np.linspace(0.005, 0.05, n)
    return CandidateFrame(ids=np.array([f"wbm-9-{i}" for i in range(n)]), mu=mu, sigma=sigma,
                          sigma_q=sigma_quantiles(sigma), elements=els, arity=np.array([len(e) for e in els]),
                          chemsys=np.array(["-".join(sorted(e)) + f"#{i}" for i, e in enumerate(els)]),
                          prototype=np.array(["p"] * n), n_sites=np.full(n, 8))


def audit_of(p, fr=None, k=None):
    fr = fr or s1o4_like_frame()
    k = k or sum(h["quota"] for h in p["hypotheses"])
    picks, _ = allocate(p, fr, FilterContext(), k=k, replicate=0, round_number=1)
    a = consistency_audit(p, picks, fr, FilterContext(), state={}, k=k, min_n=5, replicate=0, round_number=1)
    return a, picks, fr, {h["id"]: {f["code"]: f["severity"] for f in h["flags"]} for h in a["hypotheses"]}


AH = F([atom("contains_group", ["alkali"])], [atom("contains_group", ["halogen"])])


class TestElementsWithin(unittest.TestCase):
    def setUp(self):
        self.fr = s1o4_like_frame()
        self.vocab = Vocabulary.from_frame(self.fr)

    def test_alkali_halide_filter_rejects_pt_and_as_fluorides(self):      # S1-004 H4
        loose = atom_mask(atom("contains_group", ["alkali"]), self.fr, FilterContext()) & \
            atom_mask(atom("contains_group", ["halogen"]), self.fr, FilterContext())
        closed = loose & atom_mask(atom("elements_within", ["alkali", "halogen"]), self.fr, FilterContext())
        loose_els = {e for i in np.flatnonzero(loose) for e in self.fr.elements[i]}
        closed_els = {e for i in np.flatnonzero(closed) for e in self.fr.elements[i]}
        self.assertTrue({"Pt", "As"} <= loose_els)
        self.assertFalse({"Pt", "As"} & closed_els)
        self.assertEqual(int(closed.sum()), 12)                               # CsI and NaRbBr only
        a, _, _, f = audit_of(plan([hyp("H1", "explore_unqueried_region", AH, quota=6)]))   # mu_asc, as S1-004
        self.assertEqual(f["H1"].get("unconstrained_additional_elements"), "informational")
        closed_flt = {"all_of": AH["all_of"] + [{"any_of": [atom("elements_within", ["alkali", "halogen"])]}]}
        a2, picks2, fr2, f2 = audit_of(plan([hyp("H1", "explore_unqueried_region", closed_flt, quota=6)]))
        self.assertNotIn("unconstrained_additional_elements", f2["H1"])
        self.assertTrue(all(set(fr2.elements[p]) <= {"Cs", "I", "Na", "Rb", "Br"} for p in picks2.position))

    def test_validation_edge_cases(self):
        ok = lambda vals, neg=False: validate_atom(atom("elements_within", vals, negate=neg), self.vocab, "a")
        self.assertEqual(ok(["alkali", "halogen"]), [])
        self.assertEqual(ok(["Ni", "Si", "actinide"]), [])                    # mixed elements and groups
        self.assertEqual(ok(["Cs", "alkali"]), [])                            # redundant element: allowed
        self.assertTrue(any("1..50" in e for e in ok([])))                     # empty list rejected
        self.assertTrue(any("unknown" in e for e in ok(["alkalis"])))          # invalid group
        self.assertTrue(any("unknown" in e for e in ok(["Xx"])))               # unknown element
        self.assertTrue(any("duplicate" in e for e in ok(["alkali", "alkali"])))
        self.assertTrue(any("low/high" in e for e in validate_atom(
            {"kind": "elements_within", "values": ["alkali"], "low": 0.0, "high": None, "negate": False},
            self.vocab, "a")))
        self.assertEqual(ok(["alkali", "halogen"], neg=True), [])

    def test_semantics_mixed_redundant_and_negated(self):
        m = lambda vals, neg=False: atom_mask(atom("elements_within", vals, negate=neg), self.fr, FilterContext())
        np.testing.assert_array_equal(m(["Cs", "alkali", "halogen"]), m(["alkali", "halogen"]))
        np.testing.assert_array_equal(m(["alkali", "halogen"], True), ~m(["alkali", "halogen"]))
        ni = m(["Ni", "Si", "actinide"])
        self.assertEqual(int(ni.sum()), 200)
        self.assertTrue(all(set(self.fr.elements[i]) <= {"Ni", "Si", *ELEMENT_GROUPS["actinide"]}
                            for i in np.flatnonzero(ni)))

    def test_schema_strict_and_backward_compatible(self):
        sent = api_schema()
        kinds = sent["properties"]["hypotheses"]["items"]["properties"]["filter"]["properties"]["all_of"][
            "items"]["properties"]["any_of"]["items"]["properties"]["kind"]["enum"]
        self.assertIn("elements_within", kinds)
        self.assertEqual(strict_schema_problems(sent), [])
        self.assertEqual(check_structure(test_plan()), [])                    # plans without the new atom stay valid
        p = test_plan()
        p["hypotheses"][0]["filter"]["all_of"].append({"any_of": [atom("elements_within", ["transition_3d", "O"])]})
        self.assertEqual(check_structure(p, ACTION_SCHEMA), [])


class TestAuditSeverities(unittest.TestCase):
    def test_intermetallic_claim_with_anion_picks_is_informational(self):   # S1-004 H5
        loose = F([atom("contains_group", ["lanthanide"])], [atom("contains_any", ["Pb", "Sn", "Ga"])])
        a, picks, fr, f = audit_of(plan([hyp("H1", "exploit_family", loose, quota=10)]))
        self.assertEqual(f["H1"].get("unconstrained_anion_formers"), "informational")
        self.assertTrue(all("I" in fr.elements[p] for p in picks.position))     # all anion picks, as in S1-004
        encoded = {"all_of": loose["all_of"] + [{"any_of": [atom("contains_group", ["halogen", "chalcogen"],
                                                                  negate=True)]},
                                                 {"any_of": [atom("contains_any", ["N", "P", "H", "C"], negate=True)]}]}
        a2, picks2, fr2, f2 = audit_of(plan([hyp("H1", "exploit_family", encoded, quota=10)]))
        self.assertNotIn("unconstrained_anion_formers", f2["H1"])
        self.assertFalse(any(set(fr2.elements[p]) & {"I", "Br", "F", "O"} for p in picks2.position))
        # unconstrained is reported, not called a contradiction
        self.assertIn("not that the claim is contradicted", a["hypotheses"][0]["unverifiable"][0])

    def test_metal_family_with_metal_partners_is_not_flagged(self):          # S1-004 H1-H3 analogue
        a, _, _, f = audit_of(plan([hyp("H1", "exploit_family",
                                        F([atom("contains_any", ["Ni"])], [atom("contains_any", ["Si"])]),
                                        key="random", quota=10)]))
        self.assertNotIn("unconstrained_anion_formers", f["H1"])
        self.assertIn("Th", a["hypotheses"][0]["checks"]["composition"]["unconstrained_element_counts"])

    def test_one_sided_mu_bound_with_mu_asc_is_critical(self):               # S1-004 H2/H4/H5/H6
        ni = F([atom("contains_any", ["Ni"])], [atom("mu_range", high=0.08)])
        _, _, _, f = audit_of(plan([hyp("H1", "exploit_family", ni, quota=8)]))
        self.assertEqual(f["H1"].get("bound_edge_concentration"), "critical")
        _, _, _, f2 = audit_of(plan([hyp("H1", "exploit_family", ni, key="random", quota=8)]))
        self.assertNotIn("bound_edge_concentration", f2["H1"])
        # no declared bound: the lowest slice of the region is critical for a region claim ...
        nob = F([atom("contains_any", ["Ni"])])
        _, _, _, f3 = audit_of(plan([hyp("H1", "exploit_family", nob, quota=8)]))
        self.assertEqual(f3["H1"].get("region_edge_concentration"), "critical")
        self.assertNotIn("bound_edge_concentration", f3["H1"])
        # ... and informational when the hypothesis declares it tests the top of its ranking
        _, _, _, f4 = audit_of(plan([hyp("H1", "exploit_family", nob, quota=8, scope="top_ranked")]))
        self.assertEqual(f4["H1"].get("region_edge_concentration"), "informational")

    def test_outlier_does_not_hide_edge_concentration(self):
        # the Ni-Si family has one mu = -0.20 outlier: the value span of the picks is > 70% of the
        # eligible span (the version-1 measure would pass), but every pick is in the lowest 5% by rank
        ni = F([atom("contains_any", ["Ni"])], [atom("mu_range", low=-0.25, high=0.1)])
        a, picks, fr, f = audit_of(plan([hyp("H1", "exploit_family", ni, quota=8)]))
        b = a["hypotheses"][0]["checks"]["bounds"][0]
        span_cov = (b["pick_values"]["max"] - b["pick_values"]["min"]) / \
            (b["eligible_values"]["max"] - b["eligible_values"]["min"])
        self.assertGreater(span_cov, 0.6)
        self.assertLess(b["pick_percentile_within_eligible"]["max"], 0.05)
        self.assertEqual(f["H1"].get("bound_edge_concentration"), "critical")

    def test_listed_alternative_unpicked_is_informational_and_split_covers_it(self):
        lst = F([atom("contains_group", ["lanthanide"])], [atom("contains_any", ["Pb", "Sn", "Ga"])],
                [atom("contains_group", ["halogen"], negate=True)])
        _, _, _, f = audit_of(plan([hyp("H1", "exploit_family", lst, quota=6)]))
        self.assertEqual(f["H1"].get("listed_alternative_unpicked"), "informational")
        split = plan([hyp(f"H{i + 1}", "exploit_family",
                          F([atom("contains_group", ["lanthanide"])], [atom("contains_any", [e])]), key="random",
                          quota=3) for i, e in enumerate(["Sn", "Ga"])])
        a, _, _, f2 = audit_of(split)
        self.assertEqual(a["n_critical"], 0)

    def test_greedy_overlap_reported(self):
        a, _, _, f = audit_of(plan([hyp("H1", "explore_unqueried_region", AH, quota=6)]), k=6)
        h = a["hypotheses"][0]["checks"]
        # global top-6 = the Ni-Si outlier + the 5 lowest Pt fluorides; H4-like picks take all 5 of them
        self.assertEqual((h["greedy_topk_overlap"], h["greedy_topk_eligible"]), (5, 5))
        self.assertEqual(f["H1"]["greedy_like"], "informational")
        self.assertEqual(a["plan_greedy_topk_overlap"], 5)

    def test_severity_partition(self):
        self.assertEqual(set(CRITICAL_CODES), {"composition_scope_violated", "filter_constraint_violated"})
        self.assertEqual(set(SCOPE_DEPENDENT_CODES), {"bound_edge_concentration", "region_edge_concentration"})
        self.assertFalse(set(CRITICAL_CODES) & set(INFORMATIONAL_CODES) | set(SCOPE_DEPENDENT_CODES)
                         & (set(CRITICAL_CODES) | set(INFORMATIONAL_CODES)))


class TestSelectionPreview(unittest.TestCase):
    def test_preview_is_label_free_and_deterministic(self):
        p = plan([hyp("H1", "exploit_family", F([atom("contains_any", ["Ni"])], [atom("mu_range", high=0.08)]),
                      quota=8),
                  hyp("H2", "explore_unqueried_region", AH, quota=4)])
        a, picks, fr, _ = audit_of(p)
        pv = selection_preview(a)
        self.assertEqual(json.dumps(pv), json.dumps(selection_preview(audit_of(p)[0])))
        text = json.dumps(pv)
        ids = set(fr.ids)
        self.assertFalse([t for t in re.findall(r"[A-Za-z0-9_.:+-]+", text) if t in ids])
        self.assertNotRegex(text, r"wbm-\d+-\d+")
        for forbidden in ("oracle", "e_above_hull", "material_id", "formula", "chemsys", "\"y\""):
            self.assertNotIn(forbidden, text)
        h = pv["hypotheses"][0]
        for key in ("element_counts_in_picks", "unconstrained_element_counts_in_picks",
                    "mu_percentile_of_picks_within_eligible", "greedy_top_k_overlap", "quota", "n_picks",
                    "n_eligible", "flags"):
            self.assertIn(key, h)
        self.assertEqual(pv["critical"], a["critical"])

    def test_prompt_documents_new_rules(self):
        for needle in ("elements_within", "a filter admits every element it does not exclude",
                       "This holds for one-sided bounds too", "one label-free preview",
                       "the round stops and nothing is evaluated", "mu_asc samples only the low edge",
                       "The audit never changes the plan"):
            self.assertIn(needle, SYSTEM_PROMPT)


# -- runner: fail-closed selection-preview revision ----------------------------------------------------
def critical_plan():
    """test_plan with H1 restricted by a one-sided mu bound ranked by mu_asc and declared a region claim
    (critical edge concentration)."""
    p = test_plan()
    p["hypotheses"][0]["filter"]["all_of"].append({"any_of": [atom("mu_range", high=0.5)]})
    p["hypotheses"][0]["selection_scope"] = "region"
    return p


class TestPreviewRevision(Base):
    def gated(self, fn):
        return StubPlanner(fn, consistency_gate=True)

    def test_production_gate_defaults(self):
        self.assertTrue(OpenRouterPlanner.consistency_gate)
        self.assertFalse(ScriptedPlanner.consistency_gate)
        self.assertFalse(StubPlanner(lambda c: None).consistency_gate)

    def test_revision_resolves_critical_flags(self):
        stub = self.gated(lambda ctx: critical_plan() if ctx["preview"] is None else test_plan())
        r = self.runner(planner=stub)
        r.run([1])
        llm = r.llm_dir(1)
        self.assertEqual(len(stub.calls), 2)
        self.assertIsNotNone(stub.calls[1]["preview"])
        self.assertEqual(read_json(llm / "consistency_audit_001.json")["critical"][0]["code"],
                         "bound_edge_concentration")
        self.assertTrue((llm / "selection_preview_001.json").exists())
        self.assertEqual(read_json(llm / "request_002.json")["kind"], "selection_preview_revision")
        self.assertIn("Selection preview (JSON):", read_json(llm / "request_002.json")["body"]["user"])
        rec = read_json(llm / "plan_validated.json")
        self.assertEqual((rec["accepted_index"], rec["selection_preview_index"], rec["revision_calls"]), (2, 1, 1))
        self.assertEqual(read_json(llm / "consistency_audit.json")["n_critical"], 0)
        self.assertTrue((r.round_dir(1) / "round_complete.json").exists())   # round validation ran the replay

    def test_unresolved_critical_flags_stop_before_reveal(self):
        stub = self.gated(lambda ctx: critical_plan())
        r = self.runner(planner=stub)
        with self.assertRaises(RoundAborted):
            r.run([1])
        llm, rd = r.llm_dir(1), r.round_dir(1)
        self.assertEqual(len(stub.calls), 2)                     # one preview revision, not the third call
        fail = read_json(llm / "consistency_failed_002.json")
        self.assertEqual(fail["selection_preview_index"], 1)
        self.assertEqual({c["code"] for c in fail["critical_flags_remaining"]}, {"bound_edge_concentration"})
        for f in ("request_001.json", "response_001.json", "validator_report_001.json", "consistency_audit_001.json",
                  "selection_preview_001.json", "request_002.json", "response_002.json", "validator_report_002.json",
                  "consistency_audit_002.json"):
            self.assertTrue((llm / f).exists(), f)
        self.assertFalse((llm / "plan_validated.json").exists())
        self.assertFalse((rd / "selected.csv").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())

    def test_invalid_revision_never_lets_the_flagged_plan_proceed(self):
        stub = self.gated(lambda ctx: critical_plan() if ctx["attempt"] == 0 else "not json")
        r = self.runner(planner=stub)
        with self.assertRaises(RoundAborted):
            r.run([1])
        llm = r.llm_dir(1)
        self.assertEqual(len(stub.calls), 3)                     # preview revision + one validator revision
        fail = read_json(llm / "consistency_failed_003.json")
        self.assertEqual([a["status"] for a in fail["attempts"]], ["valid", "invalid", "invalid"])
        self.assertFalse((llm / "plan_validated.json").exists())
        self.assertFalse((r.round_dir(1) / "selected.csv").exists())
        self.assertFalse((r.exp_dir / "oracle_reveals.jsonl").exists())
        # the original flagged plan offered again after the invalid revision is still refused
        stub2 = self.gated(lambda ctx: critical_plan() if ctx["attempt"] != 1 else "not json")
        r2 = self.runner(planner=stub2)
        with self.assertRaises(RoundAborted):
            r2.run([1])
        self.assertTrue((r2.llm_dir(1) / "consistency_failed_006.json").exists())
        self.assertFalse((r2.round_dir(1) / "selected.csv").exists())

    def test_call_limit_never_exceeded(self):
        seq = {0: "not json", 1: "not json"}
        stub = self.gated(lambda ctx: seq.get(ctx["attempt"], critical_plan()))
        r = self.runner(planner=stub)
        with self.assertRaises(RoundAborted):                    # valid-but-critical on the last call: no preview
            r.run([1])
        self.assertEqual(len(stub.calls), 3)
        self.assertTrue((r.llm_dir(1) / "consistency_failed_003.json").exists())
        self.assertFalse(list(r.llm_dir(1).glob("selection_preview_*.json")))

    def test_resume_after_fail_closed_starts_new_session(self):
        r = self.runner(planner=self.gated(lambda ctx: critical_plan()))
        with self.assertRaises(RoundAborted):
            r.run([1])
        stub = self.gated(lambda ctx: test_plan())
        r2 = self.runner(planner=stub)
        r2.run([1])
        rec = read_json(r2.llm_dir(1) / "plan_validated.json")
        self.assertEqual((rec["session_start"], rec["accepted_index"]), (3, 3))
        self.assertEqual(len(stub.calls), 1)

    def test_crash_resume_reuses_logged_calls_and_replays(self):
        stub = self.gated(lambda ctx: critical_plan() if ctx["preview"] is None else test_plan())
        r = self.runner(planner=stub)
        real = runner_mod.validate_plan
        calls = {"n": 0}

        def crash_on_second(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("container lost after response_002")
            return real(*a, **kw)
        with mock.patch.object(runner_mod, "validate_plan", side_effect=crash_on_second):
            with self.assertRaises(RuntimeError):
                r.run([1])
        llm = r.llm_dir(1)
        self.assertTrue((llm / "response_002.json").exists())
        snapshot = {f.name: f.read_bytes() for f in llm.iterdir()}

        def must_not_call(ctx):
            raise AssertionError("planner called on resume")
        r2 = self.runner(planner=self.gated(must_not_call))
        r2.run([1])                                              # both responses reused: no API call
        for name, data in snapshot.items():
            self.assertEqual((llm / name).read_bytes(), data, name)   # nothing logged was rewritten
        self.assertEqual(read_json(llm / "plan_validated.json")["accepted_index"], 2)
        self.assertEqual(len(list(llm.glob("request_*.json"))), 2)
        prior = set(r2.seed_ids)
        replay_round(r2, r2.round_dir(1), 1, prior, self.lookup)
        for victim in ("selection_preview_001.json", "consistency_audit_001.json"):
            f = llm / victim
            orig = f.read_bytes()
            d = json.loads(orig)
            d["hypotheses"][0]["flags"] = []
            f.write_text(json.dumps(d, indent=1))
            with self.assertRaises(RoundValidationError):
                replay_round(r2, r2.round_dir(1), 1, prior, self.lookup)
            f.write_bytes(orig)

    def test_interrupted_call_is_resent_once(self):
        stub = self.gated(lambda ctx: critical_plan() if ctx["preview"] is None else test_plan())
        r = self.runner(planner=stub)
        orig_call = stub.call

        def call(*a, **kw):
            if kw["context"]["attempt"] == 1:
                raise RuntimeError("interrupted during the preview revision call")
            return orig_call(*a, **kw)
        stub.call = call
        with self.assertRaises(RuntimeError):
            r.run([1])
        llm = r.llm_dir(1)
        self.assertTrue((llm / "request_002.json").exists())
        self.assertFalse((llm / "response_002.json").exists())
        stub2 = self.gated(lambda ctx: critical_plan() if ctx["preview"] is None else test_plan())
        r2 = self.runner(planner=stub2)
        r2.run([1])
        self.assertEqual([c["attempt"] for c in stub2.calls], [1])   # only the interrupted call is re-sent

    def test_scripted_c0_is_audited_but_never_gated(self):
        r = self.runner(policy="scripted_c0", planner=ScriptedPlanner())
        r.run([1])
        rec = read_json(r.llm_dir(1) / "plan_validated.json")
        self.assertFalse(rec["consistency_gate"])
        self.assertTrue((r.llm_dir(1) / "consistency_audit.json").exists())

    def test_completed_historical_dry_run_is_never_rewritten(self):
        out = self.tmp / "llm_dry_runs" / "s1_old"
        r = self.runner(planner=StubPlanner(lambda c: test_plan()))
        r.plan_only(out)
        # emulate an S1-003/S1-004 directory written by the version-1 audit
        f = out / "consistency_audit.json"
        d = read_json(f)
        d["version"] = "sciloop-consistency/1.0"
        f.write_text(json.dumps(d, indent=1))
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
        with self.assertRaises(ExperimentError):
            self.runner(planner=StubPlanner(lambda c: test_plan())).plan_only(out)
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
