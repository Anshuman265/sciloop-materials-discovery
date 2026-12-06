"""Semantic validation of a parsed plan and its feasibility report."""
from __future__ import annotations

import re

from .allocate import feasibility
from .dsl import ELEMENT_GROUPS, FilterContext, Vocabulary, validate_filter, validate_ranking
from .schema import ALLOWED_CRITERIA, check_structure

LEDGER_ID = re.compile(r"^R[0-9]{2}-H[0-9]{1,2}$")


def _criterion_errors(h, w) -> list:
    c = h["success_criterion"]
    errs = []
    if c["metric"] not in ALLOWED_CRITERIA[h["type"]]:
        errs.append(f"{w}: type {h['type']} must use one of {list(ALLOWED_CRITERIA[h['type']])}, "
                    f"got {c['metric']}")
    t = c["threshold"]
    if c["metric"].startswith("hit_rate"):
        if not 0.0 < t < 1.0:
            errs.append(f"{w}: hit-rate threshold must be in (0, 1)")
    elif c["metric"] == "median_abs_residual_at_least":
        if not 0.0 < t <= 1.0:
            errs.append(f"{w}: residual magnitude threshold must be in (0, 1] eV/atom")
    elif not -1.0 <= t <= 1.0:
        errs.append(f"{w}: residual threshold must be in [-1, 1] eV/atom")
    return errs


def _scope_errors(h, w, vocab) -> list:
    """Semantic checks of the scope declarations (structure and enums are checked by the schema)."""
    errs = []
    if h["selection_scope"] == "top_ranked" and h["ranking"]["key"] == "random":
        errs.append(f"{w}: selection_scope top_ranked needs a ranking that orders candidates, not random")
    comp, vals = h["composition_scope"], h["allowed_composition"]
    if comp == "restricted" and not vals:
        errs.append(f"{w}: composition_scope restricted needs a nonempty allowed_composition")
    if comp == "unrestricted" and vals:
        errs.append(f"{w}: composition_scope unrestricted must have an empty allowed_composition")
    if len(set(vals)) != len(vals):
        errs.append(f"{w}: allowed_composition has duplicate values")
    bad = [v for v in vals if v not in ELEMENT_GROUPS and v not in vocab.elements]
    if bad:
        errs.append(f"{w}: allowed_composition values {bad} are neither element groups "
                    f"{sorted(ELEMENT_GROUPS)} nor elements of the pool")
    return errs


def validate_plan(plan, *, frame, ctx: FilterContext, ledger_index: dict, k: int, min_quota: int,
                  replicate: int, round_number: int) -> dict:
    errs = check_structure(plan)
    if errs:
        return {"status": "invalid", "errors": errs, "feasibility": None, "shortfall": None}
    vocab = Vocabulary.from_frame(frame)
    hyps = plan["hypotheses"]
    ids = [h["id"] for h in hyps]
    if len(set(ids)) != len(ids):
        errs.append(f"hypothesis ids are not unique: {ids}")
    total = sum(h["quota"] for h in hyps)
    if total != k:
        errs.append(f"quotas sum to {total}, must equal the batch size {k}")
    for i, h in enumerate(hyps):
        w = f"hypotheses[{i}] ({h['id']})"
        if h["quota"] < min_quota:
            errs.append(f"{w}: quota {h['quota']} < minimum {min_quota}")
        errs += _criterion_errors(h, w)
        rv = h["revises"]
        if rv is not None:
            if not LEDGER_ID.match(rv) or rv not in ledger_index:
                errs.append(f"{w}: revises {rv!r} is not a ledger id (format R<round>-H<n>, e.g. R03-H2)")
        if h["type"] == "replicate_success":
            if rv is None or rv not in ledger_index:
                errs.append(f"{w}: replicate_success must name the supported ledger hypothesis it replicates")
            elif ledger_index[rv]["verdict"] != "supported":
                errs.append(f"{w}: replicate_success must revise a 'supported' hypothesis; "
                            f"{rv} is {ledger_index[rv]['verdict']}")
        errs += validate_filter(h["filter"], vocab, f"{w}.filter")
        errs += validate_ranking(h["ranking"], f"{w}.ranking")
        errs += _scope_errors(h, w, vocab)
    if errs:
        return {"status": "invalid", "errors": errs, "feasibility": None, "shortfall": None}

    # A shortfall covered by the plan's own accept_overflow hypotheses is "valid_with_shortfall";
    # a shortfall nothing in the plan can absorb makes the plan "infeasible" (no greedy fallback).
    feas = feasibility(plan, frame, ctx, k=k, replicate=replicate, round_number=round_number)
    short, unfilled = feas["shortfall_before_overflow"], feas["unfilled_after_overflow"]
    if unfilled > 0:
        per = {h["id"]: h["shortfall"] for h in feas["hypotheses"] if h["shortfall"] > 0}
        return {"status": "infeasible", "feasibility": feas, "shortfall": short,
                "errors": [f"the plan fills only {k - unfilled} of {k} picks: per-hypothesis shortfall {per} "
                           f"is not absorbed by any accept_overflow hypothesis. There is no automatic fill; "
                           f"widen filters, move quota to hypotheses with eligible candidates, or set "
                           f"accept_overflow on a hypothesis that can absorb the gap."]}
    return {"status": "valid" if short == 0 else "valid_with_shortfall", "errors": [],
            "feasibility": feas, "shortfall": short}
