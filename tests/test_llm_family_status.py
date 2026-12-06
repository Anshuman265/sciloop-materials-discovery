"""Family-depletion feedback (state schema 1.1): label-free re-application of earlier filters to the pool."""
import json
import unittest

import numpy as np
import pandas as pd

from sciloop.llm_controller.allocate import allocate
from sciloop.llm_controller.candidates import CandidateFrame, sigma_quantiles
from sciloop.llm_controller.dsl import FilterContext
from sciloop.llm_controller.prompts import SYSTEM_PROMPT
from sciloop.llm_controller.state import (FAMILY_STATUS_MAX_ROWS, LEGACY_SCHEMA_VERSION, SCHEMA_VERSION,
                                          family_status)
from tests.llm_helpers import F, atom, hyp, plan, read_json
from tests.test_llm_runner import Base

N = 300


def frame(mask_out=()):
    """Two families: Rh-Sn (mu -0.10..+0.20 ascending) and Li-Cl (mu 0.00..0.30)."""
    keep = np.array([i not in set(mask_out) for i in range(N)])
    mu = np.r_[np.linspace(-0.10, 0.20, 150), np.linspace(0.0, 0.30, 150)]
    els = [("Rh", "Sn")] * 150 + [("Li", "Cl")] * 150
    ids = np.array([f"m-{i}" for i in range(N)])
    sigma = np.full(N, 0.02)
    return CandidateFrame(ids=ids[keep], mu=mu[keep], sigma=sigma[keep], sigma_q=sigma_quantiles(sigma[keep]),
                          elements=[e for e, k in zip(els, keep) if k], arity=np.full(keep.sum(), 2),
                          chemsys=np.array([f"cs{i}" for i in range(N)])[keep],
                          prototype=np.array(["p"] * keep.sum()), n_sites=np.full(keep.sum(), 4))


RH = F([atom("contains_all", ["Rh", "Sn"])])
LI = F([atom("contains_all", ["Li", "Cl"])])


def round1():
    p = plan([hyp("H1", "exploit_family", RH, quota=20), hyp("H2", "exploit_family", LI, key="random", quota=10)])
    fr, ctx = frame(), FilterContext()
    picks, _ = allocate(p, fr, ctx, k=30, replicate=0, round_number=1)
    sel = picks.assign(predicted_e_above_hull=fr.mu[picks.position.to_numpy()])
    return p, sel, set(picks.position.tolist())


class TestFamilyStatus(unittest.TestCase):
    def test_depletion_values_from_current_pool_only(self):
        p, sel, used = round1()
        fr2, ctx = frame(mask_out=used), FilterContext()
        fs = family_status(fr2, ctx, [(1, p, sel)], replicate=0, round_number=2, batch_size=30)
        rows = {r[0]: dict(zip(fs["columns"], r)) for r in fs["rows"]}
        rh = rows["R01-H1"]
        self.assertEqual(rh["n_picked"], 20)
        self.assertEqual(rh["n_eligible_now"], 130)                         # 150 - 20 picked
        self.assertAlmostEqual(rh["best_mu_now"], round(float(np.linspace(-0.10, 0.20, 150)[20]), 3))
        self.assertGreater(rh["shift_next_minus_picked"], 0.03)            # next 20 are worse than the used 20
        self.assertEqual(rh["n_next_quota_now"], 20)
        self.assertIsNotNone(fs["pool_lowest_mu_batch_median_now"])

    def test_dedup_cap_and_determinism(self):
        p, sel, used = round1()
        prior = [(q, p, sel) for q in (1, 2, 3)]                           # same filters every round
        fr2 = frame(mask_out=used)
        fs = family_status(fr2, FilterContext(), prior, replicate=0, round_number=4, batch_size=30)
        self.assertEqual([r[0] for r in fs["rows"]], ["R03-H1", "R03-H2"])  # most recent instance kept
        many = plan([hyp(f"H{i}", "exploit_family", F([atom("mu_range", high=0.3 - i / 1000)]), quota=1)
                     for i in range(1, 25)])
        fs2 = family_status(fr2, FilterContext(), [(1, many, sel.assign(hypothesis_id="x"))], replicate=0,
                            round_number=2, batch_size=30)
        self.assertEqual(len(fs2["rows"]), FAMILY_STATUS_MAX_ROWS)
        again = family_status(fr2, FilterContext(), prior, replicate=0, round_number=4, batch_size=30)
        self.assertEqual(json.dumps(fs), json.dumps(again))

    def test_label_free_signature_and_values(self):
        """family_status takes no labels; selected.csv oracle-like columns would be ignored."""
        p, sel, used = round1()
        fr2 = frame(mask_out=used)
        a = family_status(fr2, FilterContext(), [(1, p, sel)], replicate=0, round_number=2, batch_size=30)
        b = family_status(fr2, FilterContext(), [(1, p, sel.assign(oracle_target=-9.0))], replicate=0,
                          round_number=2, batch_size=30)
        self.assertEqual(json.dumps(a), json.dumps(b))
        self.assertNotIn("m-", json.dumps(a))                              # no material identifiers

    def test_prompt_documents_family_status(self):
        self.assertIn("history.family_status", SYSTEM_PROMPT)
        self.assertIn("Earlier success alone does not justify reuse", SYSTEM_PROMPT)


class TestFamilyStatusInRunner(Base):
    def test_round_states_carry_family_status_and_replay(self):
        r = self.runner()
        r.run()
        st1 = read_json(r.round_dir(1) / "llm" / "state.json")
        st2 = read_json(r.round_dir(2) / "llm" / "state.json")
        self.assertEqual(st2["schema_version"], SCHEMA_VERSION)
        self.assertEqual(st1["history"]["family_status"]["rows"], [])         # nothing earlier in round 1
        ids2 = [row[0] for row in st2["history"]["family_status"]["rows"]]
        self.assertEqual(ids2, ["R01-H1", "R01-H2", "R01-H3", "R01-H4"])      # only rounds < 2
        self.assertTrue(read_json(r.round_dir(2) / "llm" / "audit_report.json")["canary_rebuild_identical"])

    def test_legacy_schema_rebuilds_without_family_status(self):
        r = self.runner()
        r.run([1])
        frame_ = CandidateFrame.build(pd.read_csv(r.round_dir(1) / "pool_predictions.csv",
                                                  dtype={"material_id": str}), self.meta)
        hist = r._history(1, {m: self.lookup[m] for m in r.seed_ids})
        legacy = r._state(1, frame_, hist, [], "", schema_version=LEGACY_SCHEMA_VERSION)
        self.assertEqual(legacy["schema_version"], LEGACY_SCHEMA_VERSION)
        self.assertNotIn("family_status", legacy["history"])


if __name__ == "__main__":
    unittest.main()
