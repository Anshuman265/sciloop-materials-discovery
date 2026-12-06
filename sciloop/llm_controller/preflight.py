"""Free-model preflight: the exact S1 planner request, sent without the plan loop.

For one candidate OpenRouter model, build and audit the real round-1 state
exactly as plan_only does, then send the unchanged planner request
(OpenRouterPlanner.request_kwargs: same system prompt, user message, strict
json_schema, provider preferences, reasoning effort, max_tokens) `trials`
times and record, per trial and without raising: endpoint preflight, HTTP
outcome, served model and provider, identity check, finish reason, token
usage, JSON parse, structural and semantic plan validation, and a dry-run
allocation. No revisions, no reveal, no training, no writes outside `out_dir`.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import pandas as pd

from .allocate import allocate
from .candidates import CandidateFrame
from .planner import ModelIdentityError, PlannerError, _to_dict, check_served_model, normalize_openrouter
from .prompts import SYSTEM_PROMPT, render_user_message
from .schema import api_schema, check_structure
from .validate_plan import validate_plan


def candidate_config(cfg, model: str, provider: str):
    """Config copy for one candidate: the model, its zero-price schedule and the provider pin."""
    llm = dict(cfg.extensions["llm"])
    llm["model"] = model
    llm["pricing"] = dict(llm["pricing"], model=model)
    llm["provider_prefs"] = dict(llm["provider_prefs"], only=[provider], allow_fallbacks=False)
    return dataclasses.replace(cfg, extensions=dict(cfg.extensions, llm=llm))


def _write(path: Path, obj) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; preflight never overwrites")
    path.write_text(json.dumps(obj, indent=1, default=str))


def _ids(plan) -> list:
    hs = plan.get("hypotheses") if isinstance(plan, dict) else None
    return [h.get("id") for h in hs if isinstance(h, dict)] if isinstance(hs, list) else []


def _attempt(planner, body, frame, ctx, k, s, replicate, queried, info) -> dict:
    """Send one request body; record outcome, identity, usage and full validation (never raises)."""
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "max_tokens": body["max_tokens"]}
    t0 = time.perf_counter()
    try:
        raw = _to_dict(planner.client.chat.completions.create(**body))
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, stage="http", status_code=getattr(e, "status_code", None),
                   error=repr(e)[:2000], body=getattr(e, "body", None))
        return rec
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    rec["served_model"], rec["served_provider"] = raw.get("model"), raw.get("provider")
    try:
        check_served_model(raw, s.model, set(info["eligible_providers"]), excluded=s.excluded_providers)
        rec["identity_ok"] = True
    except ModelIdentityError as e:
        rec["identity_ok"], rec["identity_error"] = False, str(e)
    text, stop, details, usage, reasoning = normalize_openrouter(raw)
    rec.update(stop_reason=stop, stop_details=details, usage=usage,
               reasoning_chars=len(reasoning or ""), content_chars=len(text or ""))
    plan, report = None, None
    if stop == "end_turn":
        try:
            plan = json.loads(text or "")
            rec["json_ok"] = True
        except json.JSONDecodeError as e:
            rec["json_ok"], rec["json_error"] = False, str(e)
            report = {"status": "invalid", "errors": [f"response is not valid JSON: {e}"]}
    else:
        report = {"status": "invalid", "errors": [stop, details]}
    if plan is not None:
        rec["structure_errors"] = check_structure(plan)
        report = validate_plan(plan, frame=frame, ctx=ctx, ledger_index={}, k=k, min_quota=s.min_quota,
                               replicate=replicate, round_number=1)
        if report["status"] in ("valid", "valid_with_shortfall"):
            picks, alloc = allocate(plan, frame, ctx, k=k, replicate=replicate, round_number=1)
            rec["allocation"] = {"n_picks": int(len(picks)), "unique": int(picks.material_id.nunique()),
                                 "overlaps_seed": bool(set(picks.material_id) & queried),
                                 "overflow_picks": int(picks.overflow.sum()),
                                 "picks_per_hypothesis": picks.hypothesis_id.value_counts().sort_index().to_dict()}
    rec["validation"] = report
    rec["plan"] = plan
    rec["ok"] = bool(rec.get("identity_ok") and (report or {}).get("status") == "valid")
    rec["raw"] = raw
    return rec


def run_preflight(runner, out_dir: Path, trials: int = 2, pause_s: float = 4.0, revisions: int = 0) -> dict:
    """`trials` independent plans. With revisions > 0, each trial follows the runner's revision
    loop exactly (same revision message, same report fields, larger max_tokens after a length
    stop), up to min(revisions, [llm].max_revisions) revision calls."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    s, planner = runner.settings, runner.planner
    revisions = min(int(revisions), s.max_revisions)
    queried = set(runner.seed_ids)
    pool = pd.read_csv(runner.cfg.paths.p(runner.cfg.paths.initial_pool_csv), dtype={"material_id": str})
    frame = CandidateFrame.build(pool[["material_id", "predicted_e_above_hull", "uncertainty"]], runner.metadata)
    state, history = runner._audited_state(1, frame, runner.oracle.revealed_lookup(), [], "", out_dir)
    ctx = runner._context(frame, history)
    schema = api_schema()
    k = runner.cfg.budget.acquisition_size
    summary = {"model": s.model, "provider_prefs": planner.provider_prefs, "max_tokens": s.max_tokens,
               "revisions_allowed": revisions,
               "audit_passed": json.loads((out_dir / "audit_report.json").read_text())["passed"], "trials": []}
    try:
        info = planner.verify_model(s.max_tokens_retry if revisions else s.max_tokens)
        summary["endpoint_preflight"] = {"ok": True, **info}
    except PlannerError as e:
        summary["endpoint_preflight"] = {"ok": False, "error": str(e), "info": getattr(e, "raw", None)}
        _write(out_dir / "preflight_summary.json", summary)
        return summary
    first = render_user_message(state, min_quota=s.min_quota, min_n=s.min_n, previous_plan=None, validator_report=None)
    _write(out_dir / "request.json", planner.request_kwargs(SYSTEM_PROMPT, first, schema, s.max_tokens))
    for t in range(1, trials + 1):
        prev_plan = prev_report = None
        max_tokens = s.max_tokens
        attempts = []
        for a in range(revisions + 1):
            user = render_user_message(state, min_quota=s.min_quota, min_n=s.min_n,
                                       previous_plan=prev_plan, validator_report=prev_report)
            body = planner.request_kwargs(SYSTEM_PROMPT, user, schema, max_tokens)
            rec = dict(_attempt(planner, body, frame, ctx, k, s, runner.replicate, queried, info),
                       trial=t, attempt=a)
            _write(out_dir / f"trial_{t:02d}_attempt_{a}.json", rec)
            attempts.append(rec)
            time.sleep(pause_s)
            rep = rec.get("validation") or {}
            if rec.get("stage") == "http" or rep.get("status") == "valid" or not rec.get("identity_ok", True):
                break
            if rec.get("stop_reason") == "max_tokens":
                max_tokens = s.max_tokens_retry
            prev_plan = rec.get("plan")
            prev_report = {k2: rep.get(k2) for k2 in ("status", "errors", "feasibility")}
        last = attempts[-1]
        summary["trials"].append({
            "trial": t, "ok": last.get("ok"), "calls": len(attempts),
            "attempts": [{k2: x.get(k2) for k2 in ("attempt", "ok", "stage", "status_code", "seconds", "served_model",
                                                    "served_provider", "identity_ok", "stop_reason", "json_ok", "usage")}
                         | {"validation_status": (x.get("validation") or {}).get("status"),
                            "validation_errors": ((x.get("validation") or {}).get("errors") or [])[:10],
                            "hypothesis_ids": _ids(x.get("plan")),
                            "allocation": x.get("allocation")} for x in attempts]})
    summary["valid_trials"] = sum(1 for x in summary["trials"] if x.get("ok"))
    _write(out_dir / "preflight_summary.json", summary)
    return summary
