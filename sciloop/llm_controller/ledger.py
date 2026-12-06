"""Structured memory carried between rounds.

Memory for round r = round r-1's `llm/ledger_after.json` (every hypothesis
ever issued, with its criterion, verdict and forecast scores) plus round
r-1's notebook text from `llm/plan_validated.json`. Each round writes its own
`ledger_after.json` once; no file is ever updated in place.
"""
from __future__ import annotations

import json
from pathlib import Path

from .consistency import ledger_flags
from .dsl import filter_digest, filter_summary
from .sanitize import sanitize_free_text


def _r(x, d=3):
    return None if x is None else round(float(x), d)


def ledger_entries(round_number: int, plan: dict, evaluation: dict, audit: dict | None = None) -> list:
    out = []
    flags = ledger_flags(audit)
    by_id = {h["id"]: h for h in plan["hypotheses"]}
    for ev in evaluation["hypotheses"]:
        h = by_id[ev["id"]]
        o, f = ev["outcome"], ev["forecast"]
        observed = {k: _r(o[k]) for k in ("rate", "wilson_low", "wilson_high", "median_residual",
                                          "median_abs_residual", "p_support", "p_refute") if o.get(k) is not None}
        out.append({
            "id": f"R{round_number:02d}-{h['id']}",
            "round": round_number,
            "type": h["type"],
            "claim": sanitize_free_text(h["claim"][:200]),
            "revises": h["revises"],
            "filter_digest": filter_digest(h["filter"]),
            "filter_summary": filter_summary(h["filter"]),
            "ranking": h["ranking"]["key"] + (f"(k={h['ranking']['k']:g})" if h["ranking"]["k"] is not None else ""),
            "quota": h["quota"],
            **({k: h[k] for k in ("selection_scope", "composition_scope", "allowed_composition")}
               if "selection_scope" in h else {}),
            "n_assigned": ev["n_assigned"],
            "quota_filled": ev["quota_filled"],
            "criterion": f"{o['metric']} {o['threshold']:g}",
            "verdict": o["verdict"],
            "observed": observed,
            "hits": f.get("hits", 0),
            "realized_hit_rate": _r(f.get("realized_hit_rate")),
            "llm_forecast": _r(f.get("llm_forecast")),
            "surrogate_forecast": _r(f.get("surrogate_forecast")),
            "llm_brier": _r(f.get("llm_brier")),
            "surrogate_brier": _r(f.get("surrogate_brier")),
            **({"consistency_flags": flags.get(h["id"], [])} if audit is not None else {}),
        })
    return out


def load_memory(llm_dir_prev: Path | None) -> tuple:
    """(ledger list, notebook str) from the previous round's llm/ directory."""
    if llm_dir_prev is None:
        return [], ""
    ledger = json.loads((llm_dir_prev / "ledger_after.json").read_text())
    plan = json.loads((llm_dir_prev / "plan_validated.json").read_text())
    return ledger, sanitize_free_text(plan["plan"]["notebook"])


def ledger_index(ledger: list) -> dict:
    return {e["id"]: e for e in ledger}


def forecast_skill(ledger: list) -> dict:
    """Cumulative pick-weighted forecast scores over all evaluated hypotheses."""
    rows = [e for e in ledger if e["n_assigned"] > 0 and e["llm_brier"] is not None]
    n = sum(e["n_assigned"] for e in rows)
    if n == 0:
        return {"n_picks": 0}

    def w(key):
        return round(sum(e[key] * e["n_assigned"] for e in rows) / n, 4)
    return {"n_picks": n, "llm_brier": w("llm_brier"), "surrogate_brier": w("surrogate_brier"),
            "realized_hit_rate": w("realized_hit_rate"), "mean_llm_forecast": w("llm_forecast"),
            "mean_surrogate_forecast": w("surrogate_forecast")}
