"""Regression tests: plan-local hypothesis ids (H1..H8) vs ledger ids (R<round>-H<n>).

S1 (ERNIE, s1_openrouter_001; Qwen4-Max, s1_openrouter_003) both wrote the ledger form "R01-H1" as the
plan id on the first call and needed one revision. Root cause: the system prompt never defined `id`
(its only id example was the ledger form under `revises`), and api_schema() stripped the id `pattern`
before sending, so strict decoding could not enforce it. The id is now an enum (kept by api_schema)
and the prompt defines it.
"""
import copy
import json
import unittest

from sciloop.llm_controller.ledger import ledger_entries
from sciloop.llm_controller.planner import strict_schema_problems
from sciloop.llm_controller.prompts import SYSTEM_PROMPT, render_user_message
from sciloop.llm_controller.schema import (ACTION_SCHEMA, HYPOTHESIS_IDS, MAX_HYPOTHESES, api_schema,
                                           check_structure)
from tests.llm_helpers import test_plan


def _id_schema(schema):
    return schema["properties"]["hypotheses"]["items"]["properties"]["id"]


class TestHypothesisIdSource(unittest.TestCase):
    def test_sent_schema_constrains_id(self):
        sent = api_schema()
        self.assertEqual(_id_schema(sent), {"type": "string", "enum": [f"H{i}" for i in range(1, 9)]})
        self.assertEqual(_id_schema(sent), _id_schema(ACTION_SCHEMA))       # nothing stripped
        self.assertEqual(strict_schema_problems(sent), [])
        self.assertEqual(len(HYPOTHESIS_IDS), MAX_HYPOTHESES)
        self.assertEqual(ACTION_SCHEMA["properties"]["hypotheses"]["maxItems"], MAX_HYPOTHESES)

    def test_prompt_defines_id_and_separates_ledger_form(self):
        lines = SYSTEM_PROMPT.splitlines()
        id_line = next(ln for ln in lines if ln.startswith("- id:"))
        self.assertIn('"H1"', id_line)
        self.assertIn("no round prefix", id_line)
        self.assertIn("used only in revises, never in id", id_line)
        # id is described before every other hypothesis field
        fields = [ln.split(":")[0] for ln in lines if ln.startswith("- ")]
        self.assertEqual(fields[0], "- id")
        rev_line = next(ln for ln in lines if ln.startswith("- revises:"))
        self.assertIn('"R03-H2"', rev_line)

    def test_structure_accepts_plan_ids_and_rejects_ledger_ids(self):
        good = test_plan()
        self.assertEqual(check_structure(good), [])
        for bad in ("R01-H1", "h1", "H0", "H9", "H10", "1", "H1 ", "R1-H1"):
            with self.subTest(bad):
                p = copy.deepcopy(good)
                p["hypotheses"][0]["id"] = bad
                errs = check_structure(p)
                self.assertTrue(any("hypotheses[0].id" in e for e in errs), errs)

    def test_s1_first_call_failure_mode_is_caught_structurally(self):
        """The exact S1 failure: every id written as R01-H<n>."""
        p = copy.deepcopy(test_plan())
        for i, h in enumerate(p["hypotheses"], 1):
            h["id"] = f"R01-H{i}"
        errs = check_structure(p)
        self.assertEqual(len([e for e in errs if ".id:" in e]), len(p["hypotheses"]))

    def test_ledger_prefixes_round(self):
        p = test_plan()
        ev = {"hypotheses": [{"id": h["id"], "n_assigned": h["quota"], "quota_filled": True,
                              "outcome": {"metric": h["success_criterion"]["metric"],
                                          "threshold": h["success_criterion"]["threshold"],
                                          "verdict": "inconclusive"}, "forecast": {}}
                             for h in p["hypotheses"]]}
        entries = ledger_entries(3, p, ev)
        self.assertEqual([e["id"] for e in entries], [f"R03-{h['id']}" for h in p["hypotheses"]])

    def test_user_message_carries_no_conflicting_id_instruction(self):
        state = {"round": 1, "rounds_total": 5, "budget": {"batch_size": 100}}
        msg = render_user_message(state, min_quota=5, min_n=10)
        self.assertNotIn("R01-H", msg)
        self.assertIn(json.dumps(state, separators=(",", ":")), msg)


if __name__ == "__main__":
    unittest.main()
