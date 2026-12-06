"""Stage A: retrospective controller replay on the five saved llm_carbon_s0 round states.

For each model and round r, the saved Carbon state for round r (state.json; verified to rebuild
byte-identically from the Carbon experiment's stored inputs) is sent with the same system prompt, output
schema, user message, validator, allocation and consistency gate as the campaign (LLMExperimentRunner._plan
of the model's own runner). The accepted plan is allocated on the same candidate frame (Carbon round r's
pool_predictions.csv) with the same RNG stream (replicate 0, round r). No oracle reveal, no training, no
writes to any campaign directory; outputs go to <root>/llm_stage_a/<model>/round_NN/.

Oracle labels are NOT read here. Retrospective hits are computed afterwards by the analysis script.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .runner import LLMExperimentRunner, RoundAborted, _dump, write_once
from .state import state_bytes
from .prompts import render_user_message
from .candidates import CandidateFrame

SOURCE_CONFIG, SOURCE_POLICY = "sciloop_llm_carbon.toml", "llm_carbon_s0"
MODELS = {                                    # key -> (config file, policy used for the model's settings)
    "fable": ("sciloop_llm_fable_s0.toml", "llm_fable_s0"),
    "carbon": ("sciloop_llm_carbon.toml", "llm_carbon_s0"),
    "astra": ("sciloop_llm_astra_stage_a.toml", "llm_astra_stage_a"),
}
ORDER = ("fable", "carbon", "astra")
N_ROUNDS = 5
STAGE_CAP_USD = 13.00
OUT_COLUMNS = ["material_id", "hypothesis_id", "predicted_e_above_hull", "uncertainty", "overflow"]


def _request_user(llm: Path) -> str:
    body = json.loads((llm / "request_001.json").read_text())["body"]
    return next(m["content"] for m in body["messages"] if m["role"] == "user")


def round_inputs(src: LLMExperimentRunner, r: int) -> dict:
    """Saved Carbon round-r inputs. Raises unless the stored state rebuilds byte-identically and the
    rebuilt initial user message equals Carbon's logged round-r request (same prompt the models get)."""
    rd, llm = src.round_dir(r), src.llm_dir(r)
    raw = (llm / "state.json").read_bytes()
    prior = set(src.seed_ids)
    for q in range(1, r):
        prior |= set(pd.read_csv(src.round_dir(q) / "selected.csv", dtype={"material_id": str}).material_id)
    lookup = {m: src.oracle_lookup[m] for m in prior}          # labels the saved state already contains
    frame = CandidateFrame.build(pd.read_csv(rd / "pool_predictions.csv", dtype={"material_id": str}),
                                 src.metadata)
    history = src._history(r, lookup)
    ledger, notebook = src._memory(r)
    state = src._state(r, frame, history, ledger, notebook, schema_version=json.loads(raw)["schema_version"])
    if state_bytes(state) != raw:
        raise RuntimeError(f"{llm}/state.json does not rebuild byte-identically")
    s = src.settings
    user = render_user_message(state, min_quota=s.min_quota, min_n=s.min_n)
    if user != _request_user(llm):
        raise RuntimeError(f"{llm}: rebuilt user message differs from Carbon's logged request")
    greedy = frame_greedy_top(rd, src.cfg.budget.acquisition_size)
    return {"state": state, "frame": frame, "ctx": src._context(frame, history), "ledger": ledger,
            "notebook": notebook, "user": user, "state_sha256": (llm / "state.sha256").read_text().strip(),
            "n_pool": len(frame.ids), "greedy_top": greedy}


def frame_greedy_top(rd: Path, k: int) -> list:
    pp = pd.read_csv(rd / "pool_predictions.csv", dtype={"material_id": str})
    return pp.sort_values(["predicted_e_above_hull", "material_id"]).material_id.head(k).tolist()


def model_runner(cfg_dir: str, key: str, load_config, commit_fn=None) -> LLMExperimentRunner:
    cfg_file, policy = MODELS[key]
    return LLMExperimentRunner(load_config(f"{cfg_dir}/{cfg_file}"), policy, backup_fn=None, commit_fn=commit_fn)


def stage_spent(runners: dict, root: Path) -> dict:
    out = {}
    for key, run in runners.items():
        dirs = sorted((root / key).glob("round_*")) if (root / key).exists() else []
        out[key] = run.spent_usd(dirs)
    return out


def replay_round(run: LLMExperimentRunner, inp: dict, r: int, out_dir: Path, cap_usd: float) -> dict:
    """One model, one saved state: plan (+ campaign revision rules), allocate, audit. Resumable: a saved
    plan_validated.json or logged response is reused; a finished round (replay_summary.json) is skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / "replay_summary.json"
    if done.exists():
        return json.loads(done.read_text())
    run._dry_run_dir, run._dry_run_cap = out_dir, cap_usd      # spend scope: this dir, remaining Stage A cap
    if not (out_dir / "state.sha256").exists():
        write_once(out_dir / "state.sha256", text=inp["state_sha256"] + "\n")     # the replayed Carbon state
    try:
        rec = run._plan(r, inp["state"], inp["frame"], inp["ctx"], inp["ledger"], inp["notebook"], out_dir)
    except RoundAborted as e:
        summary = {"round": r, "status": "failed", "error": str(e), "cost": run._cost(out_dir)}
        # Only a planning outcome is final (no valid plan / critical flags after revision: the campaign's own
        # fail-closed markers). Spend-cap stops and API errors (e.g. HTTP 402 credit) are retried on a later run.
        if any(out_dir.glob("planning_failed_*.json")) or any(out_dir.glob("consistency_failed_*.json")):
            write_once(done, summary)
        return summary
    picks, alloc = run._allocate_or_stop(rec, inp["frame"], inp["ctx"], r, out_dir)
    audit = run._final_audit(rec, picks, inp["frame"], inp["ctx"], inp["state"], r, out_dir)
    sel = picks[OUT_COLUMNS].copy()
    sel.to_csv(out_dir / "selected_replay.csv", index=False)
    write_once(out_dir / "allocation_report.json", alloc)
    ids = sel.material_id.astype(str).tolist()
    summary = {"round": r, "status": "accepted", "model": run.settings.model, "n_picks": len(ids),
               "unique": len(set(ids)) == len(ids), "calls": len(rec["attempts"]),
               "revision_calls": rec["revision_calls"], "attempts": rec["attempts"],
               "critical_flags": audit["critical"], "plan_greedy_topk_overlap": audit["plan_greedy_topk_overlap"],
               "greedy_top100_overlap": len(set(ids) & set(inp["greedy_top"])),
               "cost": run._cost(out_dir), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_once(done, summary)
    return summary


def preflight(src: LLMExperimentRunner, runners: dict) -> dict:
    """Zero-cost: verify the five states, the endpoints (free GET) and worst-case spend per call."""
    rounds = {}
    for r in range(1, N_ROUNDS + 1):
        inp = round_inputs(src, r)
        rounds[r] = {"state_sha256": inp["state_sha256"][:12], "user_chars": len(inp["user"]),
                     "n_pool": inp["n_pool"],
                     "worst_case_usd": {k: round(run.worst_case_call_usd(inp["user"], run.settings.max_tokens), 4)
                                        for k, run in runners.items()}}
    models = {}
    for k, run in runners.items():
        info = run.planner.verify_model(run.settings.max_tokens_retry)
        models[k] = {"model": run.settings.model, "snapshot": info["version"],
                     "eligible_providers": info["eligible_providers"], "pin": run.settings.provider_prefs["only"],
                     "rates": run.planner.max_rates, "reasoning_effort": run.settings.reasoning_effort,
                     "max_tokens": run.settings.max_tokens}
    return {"rounds": rounds, "models": models}


def summarize(root: Path) -> str:
    return _dump({k: [json.loads(p.read_text()) for p in sorted((root / k).glob("round_*/replay_summary.json"))]
                  for k in ORDER if (root / k).exists()})
