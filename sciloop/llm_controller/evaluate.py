"""Hypothesis evaluation after reveal (deterministic).

Two separate things are measured for every hypothesis:

1. Scientific outcome (the verdict). Each hypothesis carries a typed,
   measurable `success_criterion` fixed before selection. The verdict tests
   that criterion on the revealed labels of the hypothesis's own picks:

   hit_rate_at_least t     supported if the 90% Wilson lower bound >= t;
                           refuted if the upper bound < t
   hit_rate_at_most t      supported if the upper bound <= t; refuted if the lower bound > t
   median_residual_below m one-sided exact sign test on residuals y - mu (mu at
                           selection), H1: median < m; supported if p <= alpha;
                           refuted if the opposite one-sided test has p <= alpha
   median_residual_above m mirror image
   median_abs_residual_at_least m
                           sign test on |y - mu| >= m vs < m, same rule

   Fewer than `min_n` observations (picks, or non-tied residuals for the
   residual tests) -> inconclusive. Otherwise a verdict that is neither
   supported nor refuted is inconclusive. A forecast is never evidence: the
   LLM's hit-rate forecast plays no part in the verdict.

2. Forecast skill (reported separately, never a verdict): Brier score of the
   LLM's hit-rate forecast over the picks, Brier score of the seed-calibrated
   surrogate P(stable) for the same picks, and both calibration gaps.

Fallback picks belong to no hypothesis and are excluded.
"""
from __future__ import annotations

import math

import numpy as np

from .stats import binom_sf_half, norm_ppf


def wilson(k: int, n: int, conf: float = 0.90) -> tuple:
    if n == 0:
        return 0.0, 1.0
    z = norm_ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _one_sided(successes: int, n: int) -> float:
    return binom_sf_half(successes, n)


def outcome_verdict(criterion: dict, y, mu, *, tau: float, min_n: int, alpha: float, conf: float) -> dict:
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    metric, t = criterion["metric"], float(criterion["threshold"])
    n = len(y)
    out = {"metric": metric, "threshold": t, "n": n}
    if metric in ("hit_rate_at_least", "hit_rate_at_most"):
        k = int((y <= tau).sum())
        lo, hi = wilson(k, n, conf)
        out.update(hits=k, rate=(k / n if n else None), wilson_low=lo, wilson_high=hi, conf=conf)
        insufficient = n < min_n
        if insufficient:
            v = "inconclusive"
        elif metric == "hit_rate_at_least":
            v = "supported" if lo >= t else "refuted" if hi < t else "inconclusive"
        else:
            v = "supported" if hi <= t else "refuted" if lo > t else "inconclusive"
    else:
        r = y - mu
        if metric == "median_abs_residual_at_least":
            sup, opp = int((np.abs(r) >= t).sum()), int((np.abs(r) < t).sum())
        elif metric == "median_residual_below":
            sup, opp = int((r < t).sum()), int((r > t).sum())
        else:  # median_residual_above
            sup, opp = int((r > t).sum()), int((r < t).sum())
        n_eff = sup + opp
        p_sup, p_opp = _one_sided(sup, n_eff), _one_sided(opp, n_eff)
        out.update(n_supporting=sup, n_opposing=opp, n_ties=n - n_eff, p_support=p_sup, p_refute=p_opp,
                   alpha=alpha, median_residual=(float(np.median(r)) if n else None),
                   median_abs_residual=(float(np.median(np.abs(r))) if n else None))
        insufficient = n_eff < min_n
        if insufficient:
            v = "inconclusive"
        else:
            v = "supported" if p_sup <= alpha else "refuted" if p_opp <= alpha else "inconclusive"
    out["verdict"] = v
    out["reason"] = "insufficient_observations" if insufficient else "criterion_test"
    return out


def forecast_metrics(llm_p: float, surrogate_p, y, *, tau: float) -> dict:
    y = np.asarray(y, dtype=np.float64)
    hit = (y <= tau).astype(np.float64)
    sp = np.asarray(surrogate_p, dtype=np.float64)
    if len(y) == 0:
        return {"n": 0}
    return {
        "n": int(len(y)),
        "hits": int(hit.sum()),
        "realized_hit_rate": float(hit.mean()),
        "llm_forecast": float(llm_p),
        "surrogate_forecast": float(sp.mean()),
        "llm_brier": float(np.mean((llm_p - hit) ** 2)),
        "surrogate_brier": float(np.mean((sp - hit) ** 2)),
        "llm_gap": float(hit.mean() - llm_p),
        "surrogate_gap": float(hit.mean() - sp.mean()),
    }


def evaluate_plan(plan: dict, picks, *, tau: float, min_n: int, alpha: float, conf: float) -> dict:
    """picks: DataFrame with hypothesis_id, fallback, predicted_e_above_hull,
    surrogate_p_stable and the revealed label column `y`."""
    hyps = []
    for h in plan["hypotheses"]:
        sub = picks[(picks.hypothesis_id == h["id"]) & (~picks.fallback)]
        y = sub.y.to_numpy()
        hyps.append({
            "id": h["id"], "type": h["type"], "revises": h["revises"], "quota": h["quota"],
            "n_assigned": int(len(sub)), "quota_filled": bool(len(sub) >= h["quota"]),
            "outcome": outcome_verdict(h["success_criterion"], y, sub.predicted_e_above_hull.to_numpy(),
                                       tau=tau, min_n=min_n, alpha=alpha, conf=conf),
            "forecast": forecast_metrics(h["forecast"]["hit_rate"], sub.surrogate_p_stable.to_numpy(), y, tau=tau),
        })
    fb = picks[picks.fallback]
    return {"hypotheses": hyps,
            "fallback": {"n": int(len(fb)), "hits": int((fb.y <= tau).sum())},
            "round_hits": int((picks.y <= tau).sum()), "n_picks": int(len(picks))}
