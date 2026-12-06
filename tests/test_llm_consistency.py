"""Pre-selection hypothesis consistency audit: synthetic frames reproducing the S1 failure modes."""
import copy
import json
import unittest

import numpy as np
import pandas as pd

from sciloop.llm_controller.allocate import allocate
from sciloop.llm_controller.candidates import CandidateFrame, sigma_quantiles
from sciloop.llm_controller.consistency import consistency_audit, ledger_flags
from sciloop.llm_controller.dsl import FilterContext
from sciloop.llm_controller.prompts import SYSTEM_PROMPT
from tests.llm_helpers import F, atom, hyp, plan

N = 400


def frame():
    rng = np.random.default_rng(0)
    arity = np.array([4] * 200 + [5] * 200)
    mu = np.where(arity == 4, rng.uniform(-0.05, 0.02, N), rng.uniform(0.0, 0.06, N))   # arity 5 ranks later
    sigma = rng.uniform(0.005, 0.05, N)
    els = [("Rh", "Sn", "La", "O") if i % 2 == 0 else ("Pd", "Sn", "La", "O") for i in range(200)] + \
          [("Li", "Na", "K", "Cl", "Br")] * 200
    return CandidateFrame(ids=np.array([f"m-{i}" for i in range(N)]), mu=mu, sigma=sigma,
                          sigma_q=sigma_quantiles(sigma), elements=els, arity=arity,
                          chemsys=np.array([f"cs{i}" for i in range(N)]), prototype=np.array(["p"] * N),
                          n_sites=np.full(N, 8))


STATE = {"element_table": {"columns": ["element", "median_residual_revealed(n>=3)"],
                           "rows": [["Rh", 0.081], ["Pd", 0.025], ["Pt", -0.046], ["Li", None]]}}


def run(p, k=None, min_n=10):
    fr, ctx = frame(), FilterContext()
    k = k or sum(h["quota"] for h in p["hypotheses"])
    picks, _ = allocate(p, fr, ctx, k=k, replicate=0, round_number=1)
    a = consistency_audit(p, picks, fr, ctx, state=STATE, k=k, min_n=min_n, replicate=0, round_number=1)
    return a, {h["id"]: {f["code"] for f in h["flags"]} for h in a["hypotheses"]}


def crit(h, metric="hit_rate_at_least", thr=0.4):
    h["success_criterion"] = {"metric": metric, "threshold": thr}
    return h


class TestConsistencyAudit(unittest.TestCase):
    def test_listed_arity_without_picks_is_flagged(self):          # S1 H4
        p = plan([hyp("H1", "explore_unqueried_region", F([atom("arity_in", ["4", "5"])]), quota=10)])
        a, f = run(p)
        self.assertIn("listed_alternative_unpicked", f["H1"])
        cov = {c["alternative"]: c for c in a["hypotheses"][0]["checks"]["alternative_coverage"]}
        self.assertEqual(cov["arity_in=5"]["picked"], 0)
        self.assertEqual(cov["arity_in=5"]["eligible"], 200)
        # the consistent version: each arity has its own hypothesis
        p2 = plan([hyp("H1", "explore_unqueried_region", F([atom("arity_in", ["4"])]), quota=5),
                   hyp("H2", "explore_unqueried_region", F([atom("arity_in", ["5"])]), quota=5)])
        self.assertNotIn("listed_alternative_unpicked", set().union(*run(p2)[1].values()))

    def test_interval_sampled_at_one_edge_is_flagged(self):        # S1-003 H5 (two-sided bound)
        mu_band = F([atom("mu_range", low=0.0, high=0.06)], [atom("arity_in", ["5"])])
        _, f = run(plan([hyp("H1", "probe_surrogate_weakness", mu_band, quota=10)]))
        self.assertIn("bound_edge_concentration", f["H1"])
        _, f2 = run(plan([hyp("H1", "probe_surrogate_weakness", mu_band, key="random", quota=10)]))
        self.assertNotIn("bound_edge_concentration", f2["H1"])

    def test_sigma_preference_of_ranking_is_flagged(self):         # S1 H1
        _, f = run(plan([hyp("H1", "exploit_family", F(), key="mu_minus_k_sigma", k=1, quota=10)]))
        self.assertIn("prefers_high_sigma", f["H1"])
        _, f2 = run(plan([hyp("H1", "exploit_family", F(), key="mu_asc", quota=10)]))
        self.assertNotIn("prefers_high_sigma", f2["H1"])
        _, f3 = run(plan([hyp("H1", "exploit_family", F(), key="mu_plus_k_sigma", k=1, quota=10)]))
        self.assertIn("prefers_low_sigma", f3["H1"])

    def test_overpredicted_elements_flagged_unless_excluded(self):  # S1 H2
        flt = F([atom("arity_in", ["4"])])
        _, f = run(plan([hyp("H1", "exploit_family", flt, key="random", quota=20)]))
        self.assertIn("overpredicted_elements_selected", f["H1"])   # Rh (+0.081) in ~half the picks
        excl = F([atom("arity_in", ["4"])], [atom("contains_any", ["Rh"], negate=True)])
        _, f2 = run(plan([hyp("H1", "exploit_family", excl, key="random", quota=20)]))
        self.assertNotIn("overpredicted_elements_selected", f2["H1"])

    def test_greedy_like_and_displacement_are_flagged(self):        # S1 H6
        p = plan([hyp("H1", "exploit_family", F([atom("arity_in", ["4"])]), quota=10),
                  hyp("H2", "exploit_family", F(), quota=10)])
        a, f = run(p)
        self.assertIn("greedy_like", f["H2"])
        self.assertIn("displaced_by_earlier", f["H2"])
        self.assertEqual(a["hypotheses"][1]["checks"]["own_top_taken_by_earlier"]["by"], ["H1"])

    def test_power_flags_never_change_thresholds(self):
        p = plan([crit(hyp("H1", "exploit_family", F(), quota=5, p=0.5, scope="top_ranked"), thr=0.4),
                  crit(hyp("H2", "exploit_family", F(), quota=15, p=0.95, scope="top_ranked"), thr=0.4)])
        before = copy.deepcopy(p)
        a, f = run(p, min_n=10)
        self.assertIn("quota_below_min_n", f["H1"])
        self.assertIn("support_requires_above_forecast", f["H1"])
        self.assertNotIn("support_requires_above_forecast", f["H2"])
        self.assertEqual(p, before)                                    # audit never edits the plan
        self.assertTrue(a["never_edits_plan"])
        self.assertEqual(a["n_critical"], 0)                           # power flags are informational

    def test_deterministic_label_free_and_unverifiable_listed(self):
        p = plan([hyp("H1", "exploit_family", F(), key="random", quota=10)])
        a1, _ = run(p)
        a2, _ = run(p)
        self.assertEqual(json.dumps(a1), json.dumps(a2))
        self.assertNotIn("m-", json.dumps(a1))                          # no material ids
        self.assertTrue(all(h["unverifiable"] for h in a1["hypotheses"]))
        self.assertEqual(set(ledger_flags(a1)), {"H1"})

    def test_prompt_states_consistency_rules(self):
        for needle in ("internally consistent", "mu_asc samples only the low edge",
                       "greedy reference, not an independent control", "negated atom",
                       "The audit never changes the plan"):
            self.assertIn(needle, SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
