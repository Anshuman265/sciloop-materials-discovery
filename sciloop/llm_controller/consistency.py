"""Pre-selection hypothesis consistency audit (label-free, deterministic) and selection preview.

Runs on the allocated picks BEFORE selected.csv is written and before any oracle label is read.
Inputs are only the candidate frame (pool mu/sigma + whitelisted metadata), the filter context,
the plan and the planner state; no label is touched. The audit never edits a plan, a quota, a
success threshold or the selection. The free-text claim is never parsed: every check is about the
executable filter, ranking and quota, the compositions they actually select, and the
hypothesis's machine-readable scope declarations (selection_scope, composition_scope,
allowed_composition; schema.py). Severities that depend on intent are decided by those
declarations only, never by the claim text or by the filter alone.

Severity
  critical       a deterministic disagreement between what the hypothesis declares and what it
                 selects. For revisable planners the runner sends one label-free selection
                 preview and asks for one revision; if a critical flag remains, the round stops
                 before selected.csv and any oracle reveal (runner._plan).
  informational  recorded in the audit and the ledger; never stops a round.

Critical codes (always)
  composition_scope_violated    composition_scope restricted: a pick contains an element outside
                                allowed_composition
  filter_constraint_violated    a pick does not satisfy its own filter (defensive invariant)

Scope-dependent codes (critical for selection_scope "region", informational for "top_ranked")
  bound_edge_concentration      a declared mu / sigma-quantile bound (one- or two-sided, the only
                                atom of its clause) is sampled at one edge: every pick lies in the
                                lowest (or highest) EDGE_PERCENTILE of the eligible values by rank.
                                Percentile ranks, not value spans, so one outlier cannot hide it.
  region_edge_concentration     no declared mu bound, and every pick lies in the lowest (or
                                highest) EDGE_PERCENTILE of the region by mu.
                                For top_ranked the concentration is the stated objective (e.g. the
                                lowest-mu slice); for region it means the picks do not represent the
                                region the claim is about. The percentile statistics are recorded in
                                both cases.

Informational codes
  listed_alternative_unpicked   an alternative listed in an OR-clause (e.g. one element of a
                                contains_any list) has eligible candidates but receives no pick. An
                                OR-clause admits any of its alternatives and does not require each to
                                be represented, so this is a coverage limitation, not a contradiction
                                (S1-005 readiness review); the per-alternative coverage is recorded.
  composition_additional_elements
                                composition_scope inclusive: picks contain elements beyond the
                                declared core (or, with an empty core, beyond the filter's named
                                elements); reported, never blocking
  unconstrained_anion_formers   (unrestricted only) the filter requires only non-anion elements, and >= 25% of picks
                                contain anion-forming elements it neither requires nor excludes
  unconstrained_additional_elements
                                the filter requires an anion-forming element, and >= 50% of picks
                                contain elements it neither requires, allows (elements_within) nor
                                excludes. Neither composition flag is a contradiction of the
                                hypothesis: it states what the filter leaves open.
  prefers_high_sigma / prefers_low_sigma, overpredicted_elements_selected, greedy_like,
  displaced_by_earlier, quota_below_min_n, support_requires_above_forecast   (as in version 1)

Plans without scope declarations (logged before D10, e.g. S1-003 and S1-004) are audited with
LEGACY_SCOPES (region, unrestricted) and marked scope_declared=false; new plans must declare them.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .allocate import hypothesis_rng
from .dsl import ELEMENT_GROUPS, allowed_elements, atom_mask, filter_mask, ranking_scores
from .evaluate import wilson

AUDIT_VERSION = "sciloop-consistency/3.0"
PREVIEW_VERSION = "sciloop-selection-preview/2.0"
CRITICAL_CODES = ("composition_scope_violated", "filter_constraint_violated")
SCOPE_DEPENDENT_CODES = ("bound_edge_concentration", "region_edge_concentration")
INFORMATIONAL_CODES = ("listed_alternative_unpicked", "composition_additional_elements", "unconstrained_anion_formers",
                       "unconstrained_additional_elements", "prefers_high_sigma", "prefers_low_sigma", "overpredicted_elements_selected", "greedy_like",
                       "displaced_by_earlier", "quota_below_min_n", "support_requires_above_forecast")
OVERPREDICTED_RESIDUAL = 0.05     # eV/atom: state median residual at or above this = over-predicted
OVERPREDICTED_SHARE = 0.25        # pick share containing such elements that triggers the flag
EDGE_PERCENTILE = 0.25            # picks all within the lowest/highest quarter of the eligible ranks
EDGE_MIN_RATIO = 4                # concentration is only meaningful if eligible >= 4 x picks
ANION_FORMERS = frozenset(ELEMENT_GROUPS["halogen"] + ELEMENT_GROUPS["chalcogen"] + ["N", "P", "H", "C"])
UNCONSTRAINED_ANION_SHARE = 0.25
UNCONSTRAINED_EXTRA_SHARE = 0.50
EXPANDABLE = ("contains_any", "contains_group", "element_pair_any", "chemsys_in", "prototype_in", "arity_in")
INTERVAL_KINDS = ("mu_range", "sigma_quantile_range")
LEGACY_SCOPES = {"selection_scope": "region", "composition_scope": "unrestricted", "allowed_composition": []}
UNVERIFIABLE = ("claim text is not parsed: agreement between the claim's wording and the filter, "
                "ranking and quota is not machine-verified; composition flags state what the filter "
                "leaves unconstrained, not that the claim is contradicted")


def _r(x, d=4):
    return None if x is None else round(float(x), d)


def _flag(code, detail, *, selection_scope=None):
    if code in SCOPE_DEPENDENT_CODES:
        assert selection_scope in ("region", "top_ranked"), selection_scope
        return {"code": code, "severity": "critical" if selection_scope == "region" else "informational",
                "detail": detail, "severity_basis": f"selection_scope={selection_scope}"}
    assert code in CRITICAL_CODES or code in INFORMATIONAL_CODES, code
    return {"code": code, "severity": "critical" if code in CRITICAL_CODES else "informational", "detail": detail}


def declared_scopes(h) -> dict:
    """The hypothesis's scope declarations; LEGACY_SCOPES for plans logged before they existed."""
    declared = all(k in h for k in LEGACY_SCOPES)
    src = h if declared else LEGACY_SCOPES
    return {"selection_scope": src["selection_scope"], "composition_scope": src["composition_scope"],
            "allowed_composition": list(src["allowed_composition"]), "scope_declared": declared}


def _alternatives(clause):
    """(label, atom) per OR-alternative of a clause; multi-valued OR-type atoms expand per value."""
    out = []
    for a in clause["any_of"]:
        if a["kind"] in EXPANDABLE and not a["negate"] and len(a["values"]) > 1:
            out += [(f"{a['kind']}={v}", dict(a, values=[v])) for v in a["values"]]
        else:
            out.append((_label(a), a))
    return out


def _label(a):
    neg = "NOT " if a["negate"] else ""
    if a["values"]:
        return f"{neg}{a['kind']}={','.join(map(str, a['values']))}"
    if a["low"] is not None or a["high"] is not None:
        return f"{neg}{a['kind']}[{a['low']},{a['high']}]"
    return f"{neg}{a['kind']}"


def overpredicted_elements(state) -> list:
    t = (state or {}).get("element_table") or {}
    cols, rows = t.get("columns") or [], t.get("rows") or []
    if "median_residual_revealed(n>=3)" not in cols:
        return []
    i_el, i_res = cols.index("element"), cols.index("median_residual_revealed(n>=3)")
    return sorted(r[i_el] for r in rows if r[i_res] is not None and r[i_res] >= OVERPREDICTED_RESIDUAL)


def composition_constraints(flt) -> dict:
    """What the filter says about elements. named: elements required by some positive set atom
    (contains_all / contains_any / contains_group / element_pair_any, OR-alternatives included);
    allowed: intersection of positive elements_within sets that are the only atom of their clause
    (None if there is none); excluded: elements removed by a negated contains_any / contains_group."""
    named, excluded, allowed = set(), set(), None
    for c in flt["all_of"]:
        for a in c["any_of"]:
            k, vals = a["kind"], a["values"]
            if k in ("contains_all", "contains_any") and not a["negate"]:
                named |= set(vals)
            elif k == "contains_group" and not a["negate"]:
                named |= {e for g in vals for e in ELEMENT_GROUPS[g]}
            elif k == "element_pair_any" and not a["negate"]:
                named |= {e for v in vals for e in v.split("-")}
            elif k == "contains_any" and a["negate"]:
                excluded |= set(vals)
            elif k == "contains_group" and a["negate"]:
                excluded |= {e for g in vals for e in ELEMENT_GROUPS[g]}
        if len(c["any_of"]) == 1 and c["any_of"][0]["kind"] == "elements_within" and not c["any_of"][0]["negate"]:
            s = set(allowed_elements(c["any_of"][0]["values"]))
            allowed = s if allowed is None else allowed & s
    return {"named": sorted(named), "allowed": None if allowed is None else sorted(allowed),
            "excluded": sorted(excluded)}


def _own_top(h, i, frame, ctx, replicate, round_number) -> list:
    """The hypothesis's first `quota` candidates as if it were filled first (same walk rules)."""
    rng = hypothesis_rng(replicate, round_number, i) if h["ranking"]["key"] == "random" else None
    scores = ranking_scores(h["ranking"], frame, rng)
    idx = np.flatnonzero(filter_mask(h["filter"], frame, ctx))
    order = idx[np.argsort(scores[idx], kind="stable")]
    cap, seen, out = h["ranking"]["max_per_chemsys"], {}, []
    for p in order:
        cs = frame.chemsys[p]
        if cap is not None and seen.get(cs, 0) >= cap:
            continue
        seen[cs] = seen.get(cs, 0) + 1
        out.append(int(p))
        if len(out) == h["quota"]:
            break
    return out


def _percentiles(values_eligible: np.ndarray, values_picked: np.ndarray) -> np.ndarray:
    """Fraction of eligible candidates with value <= each pick's value (rank-based, outlier-robust)."""
    s = np.sort(values_eligible, kind="stable")
    return np.searchsorted(s, values_picked, side="right") / len(s)


def _qstats(x):
    if len(x) == 0:
        return None
    return {"min": _r(np.min(x)), "median": _r(np.median(x)), "max": _r(np.max(x))}


def _counts(c: Counter) -> dict:
    return {k: int(v) for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))}


def consistency_audit(plan, picks, frame, ctx, *, state, k: int, min_n: int, replicate: int,
                      round_number: int, conf: float = 0.90) -> dict:
    hyps = plan.get("hypotheses") or []
    greedy = set(np.argsort(frame.mu, kind="stable")[:k].tolist())
    over = overpredicted_elements(state)
    over_mask = np.zeros(len(frame), bool)
    for e in over:
        over_mask |= frame.element_mask(e)
    pos_by_h = {hid: g.position.astype(int).tolist() for hid, g in picks.groupby("hypothesis_id")}
    ovf_by_h = {hid: int(g.overflow.astype(bool).sum()) for hid, g in picks.groupby("hypothesis_id")}
    owner = dict(zip(picks.position.astype(int), picks.hypothesis_id.astype(str)))
    order_ids = [h["id"] for h in hyps]
    out = []
    for i, h in enumerate(hyps):
        pos = np.array(pos_by_h.get(h["id"], []), dtype=np.int64)
        n_pk = len(pos)
        elig = filter_mask(h["filter"], frame, ctx)
        n_el = int(elig.sum())
        key, kk = h["ranking"]["key"], h["ranking"]["k"]
        scope = declared_scopes(h)
        sel = scope["selection_scope"]
        flags = []
        checks = {"n_picks": n_pk, "n_overflow_picks": ovf_by_h.get(h["id"], 0), "quota": h["quota"],
                  "n_eligible": n_el, "scope": scope}

        # 0. every pick satisfies its own filter (defensive; allocation guarantees it)
        if n_pk and not elig[pos].all():
            flags.append(_flag("filter_constraint_violated",
                               f"{int((~elig[pos]).sum())} picks do not satisfy the hypothesis filter"))

        # 1. every listed OR-alternative that has eligible candidates should receive picks
        cov = []
        for ci, clause in enumerate(h["filter"]["all_of"]):
            alts = _alternatives(clause)
            if len(alts) < 2:
                continue
            for label, a in alts:
                am = atom_mask(a, frame, ctx)
                a_el, a_pk = int((elig & am).sum()), int(am[pos].sum()) if n_pk else 0
                cov.append({"clause": ci, "alternative": label, "eligible": a_el, "picked": a_pk})
                if a_el > 0 and a_pk == 0:
                    flags.append(_flag("listed_alternative_unpicked",
                                       f"{label}: {a_el} eligible, 0 picked (ranking {key} fills the quota "
                                       f"from other alternatives; coverage limitation, the OR-clause does not "
                                       f"require each alternative)"))
        checks["alternative_coverage"] = cov

        # 2. declared mu / sigma bounds: percentile coverage of the eligible values (one- or two-sided)
        bounds, has_mu_bound = [], False
        for clause in h["filter"]["all_of"]:
            if len(clause["any_of"]) != 1:
                continue                                   # a bound OR-ed with other atoms does not restrict
            a = clause["any_of"][0]
            if a["kind"] not in INTERVAL_KINDS or a["negate"]:
                continue
            has_mu_bound |= a["kind"] == "mu_range"
            x = frame.mu if a["kind"] == "mu_range" else frame.sigma_q
            xe, xp = x[elig], x[pos]
            pct = _percentiles(xe, xp) if n_pk and n_el else np.array([])
            bounds.append({"atom": _label(a), "one_sided": a["low"] is None or a["high"] is None,
                           "eligible_values": _qstats(xe), "pick_values": _qstats(xp),
                           "pick_percentile_within_eligible": _qstats(pct),
                           "eligible_above_highest_pick": int((xe > xp.max()).sum()) if n_pk else None,
                           "eligible_below_lowest_pick": int((xe < xp.min()).sum()) if n_pk else None})
            edge = _edge(pct, n_pk, n_el)
            if edge:
                flags.append(_flag("bound_edge_concentration",
                                   f"{_label(a)}: all {n_pk} picks lie in the {edge[0]} {edge[1]:.1%} of the "
                                   f"{n_el} eligible values (ranking {key}; selection_scope {sel}). "
                                   + (_TOP_NOTE if sel == "top_ranked" else
                                      "The bound does not shape the selection: the picks do not represent the "
                                      "bounded region the claim is about."), selection_scope=sel))
        checks["bounds"] = bounds

        # 3. mu position of the picks within the eligible region (always reported)
        mu_pct = _percentiles(frame.mu[elig], frame.mu[pos]) if n_pk and n_el else np.array([])
        checks["mu_of_picks"] = _qstats(frame.mu[pos])
        checks["mu_of_eligible"] = _qstats(frame.mu[elig])
        checks["mu_percentile_of_picks_within_eligible"] = _qstats(mu_pct)
        edge = None if has_mu_bound else _edge(mu_pct, n_pk, n_el)
        if edge:
            flags.append(_flag("region_edge_concentration",
                               f"all {n_pk} picks lie in the {edge[0]} {edge[1]:.1%} of the {n_el} eligible "
                               f"candidates by mu (ranking {key}; selection_scope {sel}). "
                               + (_TOP_NOTE if sel == "top_ranked" else
                                  "The picks do not represent the region the claim is about."),
                               selection_scope=sel))

        # 4. composition: what the filter constrains vs what the picks contain
        cons = composition_constraints(h["filter"])
        named = set(cons["named"]) | set(cons["allowed"] or [])
        pk_els = [set(frame.elements[p]) for p in pos]
        unc = [s - named for s in pk_els]
        ionic = bool(named & ANION_FORMERS)
        checks["composition"] = {
            "constraints": cons,
            "filter_requires_anion_former": ionic,
            "element_counts": _counts(Counter(e for s in pk_els for e in s)),
            "arity_counts": {str(a): int(c) for a, c in sorted(Counter(frame.arity[pos].tolist()).items())},
            "unconstrained_element_counts": _counts(Counter(e for s in unc for e in s)),
            "unconstrained_group_pick_share": {
                g: _r(np.mean([bool(s & set(m)) for s in unc]), 3) for g, m in ELEMENT_GROUPS.items()
                if any(s & set(m) for s in unc)},
        }
        cs = _composition_scope(scope, named, pk_els, elig, frame)
        checks["composition"]["scope"] = cs
        if cs["mode"] == "restricted" and cs["picks_outside"]:
            flags.append(_flag("composition_scope_violated",
                               f"composition_scope restricted to {scope['allowed_composition']}: "
                               f"{cs['picks_outside']} of {n_pk} picks contain elements outside it "
                               f"{dict(list(cs['outside_element_counts'].items())[:8])}; "
                               f"{cs['eligible_outside']} of {n_el} eligible candidates are outside it "
                               f"(the filter does not enforce the declared composition)"))
        elif cs["mode"] == "inclusive" and cs["picks_with_additional"]:
            flags.append(_flag("composition_additional_elements",
                               f"{cs['picks_with_additional']} of {n_pk} picks contain elements beyond the core "
                               f"{cs['core']}: {dict(list(cs['additional_element_counts'].items())[:8])}"))
        if n_pk and cs["mode"] == "unrestricted":
            if not ionic:
                share = float(np.mean([bool(s & ANION_FORMERS) for s in unc]))
                if share >= UNCONSTRAINED_ANION_SHARE:
                    els = _counts(Counter(e for s in unc for e in s & ANION_FORMERS))
                    flags.append(_flag("unconstrained_anion_formers",
                                       f"{share:.0%} of picks contain anion-forming elements {els} that the "
                                       f"filter neither requires nor excludes"))
            else:
                share = float(np.mean([bool(s) for s in unc]))
                if share >= UNCONSTRAINED_EXTRA_SHARE:
                    els = _counts(Counter(e for s in unc for e in s))
                    flags.append(_flag("unconstrained_additional_elements",
                                       f"{share:.0%} of picks contain elements {dict(list(els.items())[:8])} that "
                                       f"the filter neither requires, allows (elements_within) nor excludes"))

        # 5. ranking's treatment of uncertainty (must be stated in the claim; not verifiable)
        med_pk = float(np.median(frame.sigma_q[pos])) if n_pk else None
        med_el = float(np.median(frame.sigma_q[elig])) if elig.any() else None
        checks["sigma_quantile_median"] = {"picks": _r(med_pk, 3), "eligible": _r(med_el, 3)}
        if key == "sigma_desc" or (key == "mu_minus_k_sigma" and (kk or 0) > 0):
            flags.append(_flag("prefers_high_sigma",
                               f"ranking {key} favours uncertain candidates (median sigma quantile "
                               f"{med_pk:.2f} vs eligible {med_el:.2f}); the claim must state this"
                               if med_pk is not None and med_el is not None else f"ranking {key} favours high sigma"))
        elif key == "mu_plus_k_sigma" and (kk or 0) > 0:
            flags.append(_flag("prefers_low_sigma",
                               f"ranking {key} favours confident candidates; the claim must state this"))

        # 6. elements the state marks as over-predicted
        share_over = float(over_mask[pos].mean()) if n_pk else 0.0
        checks["overpredicted_elements"] = {"elements": over, "pick_share": _r(share_over, 3)}
        if over and share_over >= OVERPREDICTED_SHARE and not (set(over) & set(cons["excluded"])):
            flags.append(_flag("overpredicted_elements_selected",
                               f"{share_over:.0%} of picks contain elements with state median residual "
                               f">= +{OVERPREDICTED_RESIDUAL} eV/atom; the claim must say it tests them"))

        # 7. overlap with greedy (lowest mu over the whole pool, batch size k)
        g_n = int(sum(int(p) in greedy for p in pos))
        g_el = int(sum(1 for p in greedy if elig[p]))
        checks["greedy_topk_overlap"] = g_n
        checks["greedy_topk_share"] = _r(g_n / n_pk if n_pk else 0.0, 3)
        checks["greedy_topk_eligible"] = g_el
        if n_pk and g_n / n_pk >= 0.5:
            flags.append(_flag("greedy_like",
                               f"{g_n} of {n_pk} picks are in the greedy top-{k} ({g_el} of the region's "
                               f"candidates are): a greedy reference, not an independent control"))

        # 8. order effect: own top candidates taken by earlier hypotheses
        top = _own_top(h, i, frame, ctx, replicate, round_number)
        earlier = set(order_ids[:i])
        lost = [p for p in top if owner.get(p) in earlier]
        checks["own_top_taken_by_earlier"] = {"n": len(lost), "of": len(top),
                                              "by": sorted({owner[p] for p in lost})}
        if top and len(lost) >= max(1, int(np.ceil(0.1 * h["quota"]))):
            flags.append(_flag("displaced_by_earlier",
                               f"{len(lost)} of its top {len(top)} candidates were taken by "
                               f"{sorted({owner[p] for p in lost})}"))

        # 9. statistical power at this quota (thresholds are never changed here)
        c = h["success_criterion"]
        if h["quota"] < min_n:
            flags.append(_flag("quota_below_min_n", f"quota {h['quota']} < {min_n}: the verdict will be inconclusive"))
        if c["metric"] == "hit_rate_at_least":
            n = h["quota"]
            need = next((x for x in range(n + 1) if wilson(x, n, conf)[0] >= c["threshold"]), None)
            checks["hits_needed_for_support"] = {"hits": need, "of": n}
            fc = h["forecast"]["hit_rate"]
            if need is None or need / n > fc:
                flags.append(_flag("support_requires_above_forecast",
                                   f"support needs {need}/{n} hits ({need / n:.0%}) > forecast {fc:.2f}"
                                   if need is not None else f"support impossible at n={n}"))
        out.append({"id": h["id"], "type": h["type"], "checks": checks, "flags": flags,
                    "unverifiable": [UNVERIFIABLE]})
    all_pos = picks.position.astype(int).tolist()
    plan_greedy = int(sum(p in greedy for p in all_pos))
    critical = [{"id": h["id"], "code": f["code"], "detail": f["detail"]}
                for h in out for f in h["flags"] if f["severity"] == "critical"]
    return {"version": AUDIT_VERSION, "round": round_number, "never_edits_plan": True,
            "note": "label-free; computed before selected.csv and any reveal; never changes the plan. "
                    "For revisable planners, critical flags not resolved by one revision stop the round.",
            "critical_codes": list(CRITICAL_CODES),
            "scope_dependent_codes": {c: {"region": "critical", "top_ranked": "informational"}
                                      for c in SCOPE_DEPENDENT_CODES},
            "plan_greedy_topk_overlap": plan_greedy,
            "plan_greedy_topk_share": _r(plan_greedy / len(all_pos) if all_pos else 0.0, 3),
            "fallback_picks": int(picks.fallback.astype(bool).sum()) if "fallback" in picks else 0,
            "hypotheses": out, "n_flags": sum(len(h["flags"]) for h in out),
            "n_critical": len(critical), "critical": critical,
            "flag_codes": sorted({f["code"] for h in out for f in h["flags"]})}


_TOP_NOTE = ("Declared top_ranked: the edge is the stated objective, so a verdict describes these top-ranked "
             "candidates, not the whole region.")


def _edge(pct, n_pk, n_el):
    """(edge, share) if every pick lies in the lowest/highest EDGE_PERCENTILE of the eligible ranks."""
    if n_pk < 2 or n_el < EDGE_MIN_RATIO * n_pk:
        return None
    if pct.max() <= EDGE_PERCENTILE:
        return "lowest", float(pct.max())
    if pct.min() > 1 - EDGE_PERCENTILE:
        return "highest", float(1 - pct.min() + 1 / n_el)
    return None


def _composition_scope(scope, named, pk_els, elig, frame) -> dict:
    """Composition diagnostics for the declared composition_scope (always reported)."""
    mode = scope["composition_scope"]
    out = {"mode": mode, "allowed_composition": scope["allowed_composition"]}
    if mode == "restricted":
        allowed = allowed_elements(scope["allowed_composition"])
        outside = [s - allowed for s in pk_els]
        idx = np.flatnonzero(elig)
        n_out_el = int(sum(not set(frame.elements[i]) <= allowed for i in idx))
        out.update({"allowed_elements": sorted(allowed), "picks_outside": int(sum(bool(o) for o in outside)),
                    "outside_element_counts": _counts(Counter(e for o in outside for e in o)),
                    "eligible_outside": n_out_el, "eligible_inside": int(len(idx) - n_out_el)})
    elif mode == "inclusive":
        core = set(allowed_elements(scope["allowed_composition"])) if scope["allowed_composition"] else set(named)
        extra = [s - core for s in pk_els]
        out.update({"core": sorted(core),
                    "core_source": "allowed_composition" if scope["allowed_composition"] else "filter_named_elements",
                    "picks_with_additional": int(sum(bool(x) for x in extra)),
                    "additional_element_counts": _counts(Counter(e for x in extra for e in x))})
    return out


def critical_flags(audit: dict) -> list:
    return list(audit.get("critical") or [])


def selection_preview(audit: dict) -> dict:
    """Label-free preview of what the plan's filters select, built ONLY from the audit (aggregates:
    element and arity counts, unconstrained elements, mu values and percentiles, greedy overlap,
    quota/selection counts, flags). No material identifiers, formulas, chemical systems or labels."""
    hyps = []
    for h in audit["hypotheses"]:
        c = h["checks"]
        comp = c["composition"]
        hyps.append({
            "id": h["id"], "selection_scope": c["scope"]["selection_scope"],
            "composition_scope": c["scope"]["composition_scope"],
            "allowed_composition": c["scope"]["allowed_composition"],
            "scope_declared": c["scope"]["scope_declared"],
            "composition_scope_diagnostics": comp["scope"],
            "quota": c["quota"], "n_picks": c["n_picks"], "n_overflow_picks": c["n_overflow_picks"],
            "n_eligible": c["n_eligible"],
            "element_counts_in_picks": comp["element_counts"],
            "arity_counts_in_picks": comp["arity_counts"],
            "filter_composition_constraints": comp["constraints"],
            "unconstrained_element_counts_in_picks": comp["unconstrained_element_counts"],
            "mu_of_picks": c["mu_of_picks"], "mu_of_eligible": c["mu_of_eligible"],
            "mu_percentile_of_picks_within_eligible": c["mu_percentile_of_picks_within_eligible"],
            "declared_bounds": c["bounds"],
            "alternative_coverage": c["alternative_coverage"],
            "greedy_top_k_overlap": c["greedy_topk_overlap"],
            "flags": h["flags"],
        })
    return {"version": PREVIEW_VERSION, "round": audit["round"],
            "note": "Label-free preview of the candidates your filters select. Nothing has been evaluated. "
                    "Counts and mu statistics only; no material identifiers.",
            "critical": audit["critical"], "critical_codes": audit["critical_codes"],
            "scope_dependent_codes": audit["scope_dependent_codes"],
            "plan_greedy_top_k_overlap": audit["plan_greedy_topk_overlap"], "hypotheses": hyps}


def ledger_flags(audit: dict | None) -> dict:
    """hypothesis id -> sorted flag codes (what later rounds see in the ledger)."""
    if not audit:
        return {}
    return {h["id"]: sorted({f["code"] for f in h["flags"]}) for h in audit["hypotheses"]}
