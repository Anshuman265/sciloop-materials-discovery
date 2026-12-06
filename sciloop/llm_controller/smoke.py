"""Stage S2: GPU smoke test of the LLM controller (stub planner; no API).

Reuses the Phase 2 smoke harness (`sciloop.smoke`): the same miniature scratch
root (2,048 real WBM candidates, 20 real seed materials, real labels and real
pretrained-ensemble predictions; 10 picks x 2 rounds; 1 epoch), the same
crash-at-(round 2, member 2) interruption, resume and checkpoint/backup checks.
Only the runner class (`LLMExperimentRunner`), the policy (`smoke_stub`, whose
StubPlanner returns the C0 plan) and a few smoke-only [llm] values differ.

Everything is written under <root>/_smoke/<run_id>/ (and its Drive mirror).
Production configs, prompts, schemas and data are only read.

Smoke-only [llm] overrides (written into the scratch TOML, recorded in
smoke_overrides.json; configs/sciloop_llm.toml is not touched):
  min_quota 5 -> 1   at 10 picks the C0 blocks get floor(0.15*10) = 1 pick, which is
                     below the production minimum of 5 and would make every plan invalid
  min_n     10 -> 3  with <= 10 picks per hypothesis every verdict would be
                     `insufficient_observations`; 3 exercises the verdict tests
  metadata_csv       absolute path: the repository-relative default would resolve
                     against the scratch TOML's location
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from unittest import mock

import pandas as pd

from .. import smoke as sm
from ..config import load_config
from .planner import OpenRouterPlanner, StubPlanner
from .runner import LLMExperimentRunner, LLMSettings, make_planner, replay_round
from .sanitize import text_violations

POLICY = "smoke_stub"
SMOKE_LLM_OVERRIDES = {"min_quota": 1, "min_n": 3}


class ApiCallForbidden(AssertionError):
    pass


def _forbidden(*a, **k):
    raise ApiCallForbidden("S2 smoke must not contact OpenRouter")


def apply_llm_overrides(toml_path: Path, prod_cfg, metadata_csv=None, metadata_sha256=None) -> dict:
    """Rewrite only the smoke-only [llm] keys in the scratch TOML; return the record of changes."""
    toml_path = Path(toml_path)
    s = LLMSettings.from_config(prod_cfg)
    values = {"min_quota": str(SMOKE_LLM_OVERRIDES["min_quota"]),
              "min_n": str(SMOKE_LLM_OVERRIDES["min_n"]),
              "metadata_csv": f'"{metadata_csv or s.metadata_csv}"'}
    if metadata_sha256 is not None:
        values["metadata_sha256"] = f'"{metadata_sha256}"'
    text = toml_path.read_text()
    for key, v in values.items():
        text, n = re.subn(rf"^({key}\s*=\s*)[^#\n]*?(\s*(#.*)?)$", rf"\g<1>{v}\g<2>", text, count=1, flags=re.M)
        assert n == 1, key
    text = "# S2 LLM smoke: smoke-only [llm] overrides " + json.dumps(values) + "\n" + text
    toml_path.write_text(text)
    record = {"source_config": str(prod_cfg.source),
              "source_sha256": hashlib.sha256(Path(prod_cfg.source).read_bytes()).hexdigest(),
              "production": {"min_quota": s.min_quota, "min_n": s.min_n, "metadata_csv": str(s.metadata_csv),
                             "metadata_sha256": s.metadata_sha256},
              "smoke": {k: json.loads(v) if not v.startswith('"') else v.strip('"') for k, v in values.items()},
              "budget": {"n_candidates": sm.N_CANDIDATES, "n_seed": sm.N_SEED, "acquisition_size": sm.K,
                         "n_rounds": sm.N_ROUNDS, "epochs": sm.EPOCHS}}
    sm._dump(toml_path.parent / "smoke_overrides.json", record)
    return record


def subset_seed_predictions(prod_cfg, scratch: Path) -> int:
    """Copy the label-free pretrained-ensemble rows of the subset into the scratch root, byte for byte."""
    s = LLMSettings.from_config(prod_cfg)
    keep = set(json.loads((scratch / "subset_ids.json").read_text())["candidates"])
    src = prod_cfg.paths.p(s.seed_predictions_csv)
    lines = src.read_text().splitlines(keepends=True)
    if not lines[0].startswith("material_id,"):
        raise RuntimeError(f"{src}: unexpected header {lines[0]!r}")
    out = [lines[0]] + [ln for ln in lines[1:] if ln.split(",", 1)[0] in keep]
    (scratch / s.seed_predictions_csv).write_text("".join(out))
    return len(out) - 1


def setup(prod_cfg, scratch: Path, run_id: str, device) -> dict:
    """Phase 2 miniature root (no baseline Round 1 files) + LLM inputs + smoke-only overrides."""
    if "llm" not in prod_cfg.extensions:
        raise RuntimeError("S2 setup needs the LLM config (configs/sciloop_llm.toml)")
    rep = sm.setup(prod_cfg, scratch, run_id, device, policies=())
    rep["llm_overrides"] = apply_llm_overrides(scratch / "sciloop_smoke.toml", prod_cfg)
    rep["seed_prediction_rows"] = subset_seed_predictions(prod_cfg, scratch)
    return rep


def _planner() -> StubPlanner:
    p = make_planner("stub", None)
    if not isinstance(p, StubPlanner) or p.is_llm:
        raise RuntimeError("S2 requires the stub planner")
    return p


def run_stage(scratch: Path, stage: str, device, commit_fn=None, runner_kw=None) -> dict:
    """crash / resume / run of `smoke_stub` through the shared harness; OpenRouter calls raise."""
    planner = _planner()
    kw = {"planner": planner, **(runner_kw or {})}
    with mock.patch.object(OpenRouterPlanner, "call", _forbidden), \
            mock.patch.object(OpenRouterPlanner, "verify_model", _forbidden):
        rep = sm.run_stage(scratch, POLICY, stage, device, commit_fn,
                           runner_cls=LLMExperimentRunner, runner_kw=kw)
    rep["planner"] = {"kind": planner.kind, "is_llm": planner.is_llm, "calls": len(planner.calls),
                      "rounds_called": [c.get("round") for c in planner.calls]}
    return rep


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_controller(scratch: Path, device=None, runner_kw=None) -> dict:
    """Independent post-run checks: deterministic replay, state hashes, leakage, no API, budget."""
    cfg = load_config(scratch / "sciloop_smoke.toml")
    kw = {"planner": _planner(), **(runner_kw or {})}            # read-only: run() is never called
    if "wbm" not in kw:
        ids = json.loads((scratch / "subset_ids.json").read_text())["candidates"]
        kw["wbm"] = sm.subset_wbm(sm.load_wbm(cfg.paths.wbm), ids)
    runner = LLMExperimentRunner(cfg, POLICY, device=device, **kw)
    k, n_rounds = cfg.budget.acquisition_size, cfg.budget.n_rounds
    seed = set(runner.seed_ids)
    pool = set(pd.read_csv(cfg.paths.p(cfg.paths.initial_pool_csv), dtype={"material_id": str}).material_id)
    log = [json.loads(x) for x in (runner.exp_dir / "oracle_reveals.jsonl").read_text().splitlines() if x.strip()]
    rep = {"rounds": {}, "errors": []}
    err = rep["errors"].append
    prior = set(seed)
    with mock.patch.object(OpenRouterPlanner, "call", _forbidden):
        for r in range(1, n_rounds + 1):
            rd, llm = runner.round_dir(r), runner.llm_dir(r)
            chk = {}
            try:
                replay_round(runner, rd, r, set(prior), runner.oracle_lookup)
                chk["replay"] = "identical"
            except Exception as e:                                      # noqa: BLE001
                chk["replay"] = f"FAILED: {e}"
                err(f"round {r}: replay failed")
            sha = _sha(llm / "state.json")
            rec = json.loads((llm / "plan_validated.json").read_text())
            req_shas = {json.loads(f.read_text())["state_sha256"] for f in llm.glob("request_*.json")}
            chk["state_sha256"] = sha
            chk["state_hash_consistent"] = (sha == (llm / "state.sha256").read_text().strip()
                                            == rec["state_sha256"] and req_shas == {sha})
            audit = json.loads((llm / "audit_report.json").read_text())
            chk["audit"] = {k2: audit.get(k2) for k2 in ("passed", "violations", "canary_rebuild_identical",
                                                          "canary_material_is_unrevealed", "n_revealed")}
            chk["audit_n_revealed_expected"] = len(prior)
            sel = pd.read_csv(rd / "selected.csv", dtype={"material_id": str})
            ids = sel.material_id.tolist()
            rev = pd.read_csv(rd / "revealed.csv", dtype={"material_id": str})
            entry = [e for e in log if e["round"] == r]
            chk["selection"] = {"n": len(ids), "unique": len(set(ids)), "overlap_prior": len(set(ids) & prior),
                                "overlap_seed": len(set(ids) & seed), "outside_pool": len(set(ids) - pool),
                                "fallback": int(sel.fallback.astype(bool).sum()),
                                "oracle_columns": [c for c in sel.columns if "oracle" in c],
                                "revealed_equals_selected": rev.material_id.tolist() == ids,
                                "reveal_log_entries": len(entry),
                                "reveal_log_matches": len(entry) == 1 and entry[0]["material_ids"] == ids}
            chk["plan_status"] = rec["status"]
            chk["planner_kinds_logged"] = sorted({json.loads(f.read_text())["planner"]
                                                  for f in llm.glob("request_*.json")})
            chk["id_violations_in_prompts"] = {f.name: v for f in sorted(llm.glob("*.json"))
                                               if f.name.startswith(("state", "request"))
                                               for v in [text_violations(f.read_text())] if v}
            cost = json.loads((llm / "cost.json").read_text())
            chk["cost"] = {"usd_estimate": cost["usd_estimate"], "calls": cost["calls"]}
            chk["round_complete"] = (rd / "round_complete.json").exists()
            rep["rounds"][f"round_{r:02d}"] = chk
            s = chk["selection"]
            if not (s["n"] == s["unique"] == k and s["overlap_prior"] == 0 and s["outside_pool"] == 0
                    and not s["oracle_columns"] and s["revealed_equals_selected"] and s["reveal_log_matches"]):
                err(f"round {r}: selection/reveal check failed")
            if not chk["state_hash_consistent"]:
                err(f"round {r}: state hash inconsistent")
            if not (audit.get("passed") and not audit.get("violations") and audit.get("canary_rebuild_identical")
                    and audit.get("n_revealed") == len(prior)):
                err(f"round {r}: leakage audit failed")
            if chk["planner_kinds_logged"] != ["stub"] or chk["id_violations_in_prompts"]:
                err(f"round {r}: non-stub request or ID leak")
            if cost["usd_estimate"] != 0:
                err(f"round {r}: nonzero API cost")
            if not chk["round_complete"]:
                err(f"round {r}: not complete")
            prior |= set(ids)
    rep["reveal_log_rounds"] = [e["round"] for e in log]
    rep["total_evaluations"] = len(prior)
    rep["expected_evaluations"] = cfg.budget.oracle_budget
    rep["extra_round_dirs"] = sorted(p.name for p in runner.exp_dir.glob("round_*")
                                     if int(p.name.split("_")[1]) > n_rounds)
    if rep["reveal_log_rounds"] != list(range(1, n_rounds + 1)):
        err("reveal log is not exactly one entry per round")
    if len(prior) != cfg.budget.oracle_budget or rep["extra_round_dirs"]:
        err("evaluation budget mismatch or extra rounds")
    rep["passed"] = not rep["errors"]
    print(json.dumps({k2: v for k2, v in rep.items() if k2 != "rounds"}, indent=2), flush=True)
    return rep


def verify(scratch: Path, device) -> dict:
    """Phase 2 checkpoint + Drive checks for `smoke_stub`, then the controller checks."""
    return {"harness": sm.verify(scratch, device, policies=(POLICY,)),
            "controller": verify_controller(scratch, device)}
