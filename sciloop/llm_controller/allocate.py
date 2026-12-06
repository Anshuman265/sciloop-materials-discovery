"""Deterministic budget allocation (protocol §5).

Allocate(plan) is a pure function of (candidate frame, filter context, plan,
seeds). Material IDs come only from the candidate frame, so an invented ID is
impossible. Ties are broken by pool order (stable sort).

    for each hypothesis in priority order:
        eligible = filter(frame) minus already chosen
        order    = stable argsort of the ranking score over eligible
        take in order, skipping chemical systems that already hold
        max_per_chemsys picks of this hypothesis, until quota or exhausted
    shortfall -> accept_overflow hypotheses continue their own ordered lists
    remaining shortfall -> AllocationShortfall (strict) / reported as unfilled (feasibility).
    There is no greedy fallback: picks come only from the plan's own hypotheses, and quotas
    and rankings are never altered. The `fallback` column of selected.csv is kept (always
    False) for schema compatibility.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .candidates import CandidateFrame
from .dsl import FilterContext, filter_mask, ranking_scores

SEED_BASE = 7310


class AllocationShortfall(RuntimeError):
    """The plan cannot fill the batch from its own hypotheses (including declared overflow)."""

    def __init__(self, msg, report):
        super().__init__(msg)
        self.report = report


def hypothesis_rng(replicate: int, round_number: int, h_index: int) -> np.random.Generator:
    return np.random.default_rng([SEED_BASE, int(replicate), int(round_number), int(h_index)])


@dataclass
class _Walker:
    order: np.ndarray        # frame positions, ranked
    scores: np.ndarray       # score per position in `order`
    pos: int
    per_chemsys: Counter
    max_per_chemsys: int | None


def allocate(plan: dict, frame: CandidateFrame, ctx: FilterContext, *, k: int,
             replicate: int, round_number: int, strict: bool = True) -> tuple:
    """Return (picks DataFrame, report dict). If the plan's hypotheses (with their declared
    overflow) cannot provide k unique picks: strict -> AllocationShortfall; otherwise the partial
    picks are returned with report["unfilled_after_overflow"] > 0 (feasibility only)."""
    chosen = np.zeros(len(frame), bool)
    rows, report = [], {"hypotheses": [], "seed_base": SEED_BASE, "replicate": replicate,
                        "round": round_number}
    walkers = []

    def take(h, w: _Walker, n_wanted: int, overflow: bool) -> int:
        taken = 0
        while taken < n_wanted and w.pos < len(w.order):
            p = int(w.order[w.pos])
            s = float(w.scores[w.pos])
            w.pos += 1
            if chosen[p]:
                continue
            cs = frame.chemsys[p]
            if w.max_per_chemsys is not None and w.per_chemsys[cs] >= w.max_per_chemsys:
                continue
            chosen[p] = True
            w.per_chemsys[cs] += 1
            rows.append({"position": p, "hypothesis_id": h["id"], "ranking_key": h["ranking"]["key"],
                         "ranking_score": s, "overflow": overflow, "fallback": False})
            taken += 1
        return taken

    for i, h in enumerate(plan["hypotheses"]):
        mask = filter_mask(h["filter"], frame, ctx)
        eligible_total = int(mask.sum())
        mask &= ~chosen
        rng = hypothesis_rng(replicate, round_number, i) if h["ranking"]["key"] == "random" else None
        scores = ranking_scores(h["ranking"], frame, rng)
        idx = np.flatnonzero(mask)
        order = idx[np.argsort(scores[idx], kind="stable")]
        w = _Walker(order=order, scores=scores[order], pos=0, per_chemsys=Counter(),
                    max_per_chemsys=h["ranking"]["max_per_chemsys"])
        walkers.append(w)
        taken = take(h, w, h["quota"], overflow=False)
        report["hypotheses"].append({
            "id": h["id"], "quota": h["quota"], "eligible_in_pool": eligible_total,
            "eligible_after_higher_priority": int(mask.sum()), "taken": taken,
            "shortfall": h["quota"] - taken, "overflow_taken": 0,
            "rng": [SEED_BASE, replicate, round_number, i] if rng is not None else None})
    # Shortfall relative to the batch size (an empty plan cannot fill anything).
    shortfall = k - len(rows)
    report["shortfall_before_overflow"] = shortfall

    for i, h in enumerate(plan["hypotheses"]):
        if shortfall == 0:
            break
        if h["accept_overflow"]:
            got = take(h, walkers[i], shortfall, overflow=True)
            report["hypotheses"][i]["overflow_taken"] = got
            shortfall -= got

    report["unfilled_after_overflow"] = shortfall
    if shortfall > 0 and strict:
        short = {h["id"]: h["shortfall"] for h in report["hypotheses"] if h["shortfall"] > 0}
        raise AllocationShortfall(f"plan fills {k - shortfall} of {k} picks (per-hypothesis shortfall {short}, "
                                  f"not absorbed by accept_overflow); no greedy fallback", report)

    picks = pd.DataFrame(rows, columns=["position", "hypothesis_id", "ranking_key", "ranking_score",
                                        "overflow", "fallback"])
    picks["position"] = picks.position.astype(np.int64)
    picks[["overflow", "fallback"]] = picks[["overflow", "fallback"]].astype(bool)
    if picks.position.nunique() != len(picks) or (strict and len(picks) != k):
        raise AssertionError(f"allocation produced {len(picks)} unique picks, expected {k}")
    picks["slot_in_hypothesis"] = picks.groupby("hypothesis_id").cumcount()
    picks["material_id"] = frame.ids[picks.position.to_numpy()]
    picks["predicted_e_above_hull"] = frame.mu[picks.position.to_numpy()]
    picks["uncertainty"] = frame.sigma[picks.position.to_numpy()]
    greedy_rank = np.empty(len(frame), np.int64)
    greedy_rank[np.argsort(frame.mu, kind="stable")] = np.arange(len(frame))
    picks["greedy_rank"] = greedy_rank[picks.position.to_numpy()]
    report["n_picks"] = int(len(picks))
    return picks, report


def feasibility(plan: dict, frame: CandidateFrame, ctx: FilterContext, *, k: int,
                replicate: int, round_number: int) -> dict:
    """Dry run of the allocation: per-hypothesis eligible counts and shortfalls (counts only)."""
    _, rep = allocate(plan, frame, ctx, k=k, replicate=replicate, round_number=round_number, strict=False)
    return {"hypotheses": [{key: h[key] for key in ("id", "quota", "eligible_in_pool",
                                                      "eligible_after_higher_priority", "taken", "shortfall",
                                                      "overflow_taken")} for h in rep["hypotheses"]],
            "shortfall_before_overflow": rep["shortfall_before_overflow"],
            "unfilled_after_overflow": rep["unfilled_after_overflow"]}
