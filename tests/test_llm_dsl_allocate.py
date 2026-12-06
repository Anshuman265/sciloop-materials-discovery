"""DSL (element pairs, composed CNF filters, groups, flags), validation, ranking and allocation."""
import unittest

import numpy as np
import pandas as pd

from sciloop.llm_controller.allocate import AllocationShortfall, allocate
from sciloop.llm_controller.candidates import CandidateFrame, sigma_quantiles
from sciloop.llm_controller.dsl import (FilterContext, Vocabulary, filter_digest, filter_mask, filter_summary,
                                        validate_filter, validate_ranking)
from tests.llm_helpers import F, atom, hyp, plan

FORMULAS = ["Fe1 O2", "Fe2 O3 S1", "Ni1 S2", "Na1 Ni1 S2", "La1 Sn3", "Ce1 Rh1 Sn1", "Li1 Fe1 O2", "Se2 Sn1",
            "Fe1 S1", "In1 Rh1", "La1 Se1 O1", "Na1 Cl1"]


def frame(mu=None, sigma=None):
    n = len(FORMULAS)
    ids = [f"m{i}" for i in range(n)]
    from sciloop.llm_controller.metadata import parse_elements
    els = [parse_elements(f) for f in FORMULAS]
    meta = pd.DataFrame({"elements": els, "arity": [len(e) for e in els], "chemsys": ["-".join(e) for e in els],
                         "prototype": ["P1" if i % 2 else "P2" for i in range(n)], "n_sites": list(range(2, 2 + n))},
                        index=ids)
    pp = pd.DataFrame({"material_id": ids,
                       "predicted_e_above_hull": mu if mu is not None else np.linspace(-0.2, 0.35, n),
                       "uncertainty": sigma if sigma is not None else np.linspace(0.01, 0.12, n)[::-1]})
    return CandidateFrame.build(pp, meta)


def sel(fr, flt, ctx=None):
    return [FORMULAS[i] for i in np.flatnonzero(filter_mask(flt, fr, ctx or FilterContext()))]


class TestFilters(unittest.TestCase):
    def setUp(self):
        self.fr = frame()
        self.vocab = Vocabulary.from_frame(self.fr)

    def test_element_pair_filter(self):
        got = sel(self.fr, F([atom("element_pair_any", ["Fe-O"])]))
        self.assertEqual(got, ["Fe1 O2", "Fe2 O3 S1", "Li1 Fe1 O2"])
        # order of the pair does not matter; several pairs are OR-ed
        self.assertEqual(sel(self.fr, F([atom("element_pair_any", ["O-Fe"])])), got)
        two = sel(self.fr, F([atom("element_pair_any", ["Fe-O", "Ni-S"])]))
        self.assertEqual(set(two), {"Fe1 O2", "Fe2 O3 S1", "Ni1 S2", "Na1 Ni1 S2", "Li1 Fe1 O2"})
        # containing one element of the pair is not enough
        self.assertNotIn("Fe1 S1", got)
        self.assertNotIn("La1 Se1 O1", got)

    def test_composed_filter(self):
        # (contains S or Se) AND NOT contains O AND (ternary) -> chalcogenides without oxygen, 3 elements
        flt = F([atom("contains_any", ["S", "Se"])], [atom("contains_any", ["O"], negate=True)],
                [atom("arity_in", ["3"])])
        self.assertEqual(sel(self.fr, flt), ["Na1 Ni1 S2"])
        # OR inside a clause across different kinds: (pair Sn-Rh) OR (lanthanide AND ... via next clause)
        flt = F([atom("element_pair_any", ["Sn-Rh"]), atom("contains_group", ["lanthanide"])],
                [atom("contains_any", ["Sn"])])
        self.assertEqual(sel(self.fr, flt), ["La1 Sn3", "Ce1 Rh1 Sn1"])

    def test_conditional_trend_with_history_and_ranges(self):
        # "Sn compounds are stable, but only in chemical systems not yet evaluated and with mu <= 0.2"
        ctx = FilterContext(queried_chemsys={"La-Sn"}, hit_chemsys={"Fe-O"})
        flt = F([atom("contains_any", ["Sn"])], [atom("unqueried_chemsys")], [atom("mu_range", high=0.2)])
        self.assertEqual(sel(self.fr, flt, ctx), ["Ce1 Rh1 Sn1", "Se2 Sn1"])   # La-Sn excluded (queried)
        self.assertEqual(sel(self.fr, F([atom("chemsys_with_revealed_hit")]), ctx), ["Fe1 O2"])
        self.assertEqual(len(sel(self.fr, F([atom("n_sites_range", low=5, high=6)]))), 2)
        self.assertEqual(len(sel(self.fr, F([atom("sigma_quantile_range", low=0.75)]))), 4)  # 9/12..12/12
        self.assertEqual(sel(self.fr, F([atom("prototype_in", ["P1"])]))[:1], ["Fe2 O3 S1"])
        self.assertEqual(len(sel(self.fr, F())), len(FORMULAS))      # empty all_of = whole pool

    def test_validation(self):
        ok = F([atom("element_pair_any", ["Fe-O"])], [atom("contains_group", ["chalcogen"], negate=True)],
               [atom("mu_range", low=-0.1, high=0.1)], [atom("unqueried_chemsys")])
        self.assertEqual(validate_filter(ok, self.vocab), [])
        bad = {
            "unknown element": F([atom("contains_any", ["Xx"])]),
            "pair same element": F([atom("element_pair_any", ["Fe-Fe"])]),
            "pair malformed": F([atom("element_pair_any", ["FeO"])]),
            "pair unknown element": F([atom("element_pair_any", ["Fe-Zz"])]),
            "unknown group": F([atom("contains_group", ["metals"])]),
            "unknown chemsys": F([atom("chemsys_in", ["Au-Fe"])]),
            "range with values": F([atom("mu_range", ["x"], high=0.1)]),
            "range empty": F([atom("mu_range")]),
            "low > high": F([atom("mu_range", low=0.2, high=0.1)]),
            "quantile > 1": F([atom("sigma_quantile_range", low=0.5, high=1.5)]),
            "flag with params": F([atom("unqueried_chemsys", ["Fe"])]),
            "set with range": F([atom("contains_any", ["Fe"], low=0.0)]),
            "unknown kind": F([atom("formula_like", ["Fe"])]),
            "empty clause": {"all_of": [{"any_of": []}]},
            "extra key": {"all_of": [], "any_of": []},
        }
        for name, flt in bad.items():
            with self.subTest(name):
                self.assertTrue(validate_filter(flt, self.vocab), name)
        self.assertEqual(validate_filter(F([atom("chemsys_in", ["O-Fe"])]), self.vocab), [])  # canonicalized

    def test_ranking_validation_and_digest(self):
        self.assertEqual(validate_ranking({"key": "mu_minus_k_sigma", "k": 1.0, "max_per_chemsys": 2}), [])
        self.assertTrue(validate_ranking({"key": "mu_minus_k_sigma", "k": None, "max_per_chemsys": None}))
        self.assertTrue(validate_ranking({"key": "mu_asc", "k": 1.0, "max_per_chemsys": None}))
        self.assertTrue(validate_ranking({"key": "mu_plus_k_sigma", "k": 4.0, "max_per_chemsys": None}))
        self.assertTrue(validate_ranking({"key": "mu_asc", "k": None, "max_per_chemsys": 0}))
        a = F([atom("contains_any", ["S", "Se"])], [atom("arity_in", ["3"])])
        b = F([atom("arity_in", ["3"])], [atom("contains_any", ["Se", "S"])])
        self.assertEqual(filter_digest(a), filter_digest(b))
        self.assertIn("contains_any[S,Se]", filter_summary(a))

    def test_sigma_quantiles(self):
        q = sigma_quantiles(np.array([0.3, 0.1, 0.2, 0.2]))
        np.testing.assert_allclose(q, [1.0, 0.25, 0.75, 0.75])


class TestAllocate(unittest.TestCase):
    def setUp(self):
        self.fr = frame()
        self.ctx = FilterContext()

    def run_plan(self, hyps, k, replicate=0, round_number=1):
        return allocate(plan(hyps), self.fr, self.ctx, k=k, replicate=replicate, round_number=round_number)

    def test_quota_order_and_max_per_chemsys(self):
        hs = [hyp("H1", "exploit_family", F([atom("contains_any", ["Fe", "Sn"])]), mpc=1, quota=3),
              hyp("H2", "exploit_family", F(), quota=2)]
        picks, rep = self.run_plan(hs, 5)
        self.assertEqual(len(picks), 5)
        self.assertEqual(picks.material_id.nunique(), 5)
        h1 = picks[picks.hypothesis_id == "H1"]
        self.assertEqual(len(h1), 3)
        self.assertTrue(h1.material_id.map(lambda m: FORMULAS[int(m[1:])]).str.contains("Fe|Sn").all())
        # lowest mu first within the region
        self.assertTrue((np.diff(h1.ranking_score.to_numpy()) >= 0).all())
        self.assertEqual(rep["unfilled_after_overflow"], 0)
        self.assertFalse(picks.fallback.any())

    def test_overflow_then_shortfall_raises_no_greedy_fill(self):
        hs = [hyp("H1", "exploit_family", F([atom("contains_any", ["Rh"])]), quota=4),       # only 2 eligible
              hyp("H2", "exploit_family", F([atom("contains_any", ["Sn"])]), quota=1, overflow=True)]
        with self.assertRaises(AllocationShortfall) as cm:
            self.run_plan(hs, 5)
        rep = cm.exception.report
        self.assertEqual(rep["hypotheses"][0]["shortfall"], 2)
        # Sn: 3 candidates; Ce-Rh-Sn already taken by H1, H2 takes 1, 1 left for overflow
        self.assertEqual(rep["hypotheses"][1]["overflow_taken"], 1)
        self.assertEqual(rep["unfilled_after_overflow"], 1)
        # feasibility mode: the partial picks, never a greedy substitute, quotas unchanged
        picks, rep = allocate(plan(hs), self.fr, self.ctx, k=5, replicate=0, round_number=1, strict=False)
        self.assertEqual(len(picks), 4)
        self.assertEqual(set(picks.hypothesis_id), {"H1", "H2"})
        self.assertFalse(picks.fallback.any())
        self.assertEqual([h["quota"] for h in hs], [4, 1])
        hs[1]["accept_overflow"] = False
        _, rep = allocate(plan(hs), self.fr, self.ctx, k=5, replicate=0, round_number=1, strict=False)
        self.assertEqual(rep["unfilled_after_overflow"], 2)

    def test_declared_overflow_covering_shortfall_is_allowed(self):
        hs = [hyp("H1", "exploit_family", F([atom("contains_any", ["Rh"])]), quota=4),       # only 2 eligible
              hyp("H2", "exploit_family", F(), quota=1, overflow=True)]                   # whole pool
        picks, rep = self.run_plan(hs, 5)
        self.assertEqual(len(picks), 5)
        self.assertEqual((rep["shortfall_before_overflow"], rep["unfilled_after_overflow"]), (2, 0))
        self.assertEqual(int(picks.overflow.sum()), 2)
        self.assertTrue(picks[picks.overflow].hypothesis_id.eq("H2").all())

    def test_empty_plan_cannot_be_allocated(self):
        with self.assertRaises(AllocationShortfall):
            allocate(plan([]), self.fr, self.ctx, k=4, replicate=0, round_number=1)
        picks, rep = allocate(plan([]), self.fr, self.ctx, k=4, replicate=0, round_number=1, strict=False)
        self.assertEqual((len(picks), rep["unfilled_after_overflow"]), (0, 4))

    def test_random_ranking_is_seeded(self):
        hs = [hyp("H1", "explore_unqueried_region", F(), key="random", quota=6)]
        a, _ = self.run_plan(hs, 6, replicate=0)
        b, _ = self.run_plan(hs, 6, replicate=0)
        c, _ = self.run_plan(hs, 6, replicate=1)
        self.assertEqual(a.material_id.tolist(), b.material_id.tolist())
        self.assertNotEqual(a.material_id.tolist(), c.material_id.tolist())


if __name__ == "__main__":
    unittest.main()
