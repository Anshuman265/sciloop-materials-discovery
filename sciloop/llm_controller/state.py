"""Discovery state shown to the planner (aggregates only, no material IDs).

Allowed inputs, and nothing else:
  - CandidateFrame: unqueried pool, current surrogate mu/sigma, whitelisted metadata
  - RevealedHistory: labels from Oracle.revealed_lookup() (seed + completed
    selections), each with the surrogate mu/sigma it had when it was selected
    (seed: pretrained-ensemble predictions; rounds: that round's selected.csv)
  - the controller's own ledger and notebook

The builder is a pure function of these inputs; the audit rebuilds it and
requires byte-identical JSON.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .candidates import CandidateFrame
from .dsl import ELEMENT_GROUPS
from .consistency import _own_top
from .dsl import filter_digest, filter_mask
from .ledger import forecast_skill
from .stats import spearman

SCHEMA_VERSION = "sciloop-llm-state/1.1"          # 1.1 adds history.family_status
LEGACY_SCHEMA_VERSION = "sciloop-llm-state/1.0"   # S3 llm_s0 states (no family_status); replayed as-is
FAMILY_STATUS_MAX_ROWS = 16


class LeakageError(RuntimeError):
    pass


@dataclass(frozen=True)
class RevealedHistory:
    """Revealed materials only. `df` columns: material_id, y, mu_sel, sigma_sel,
    round (0 = seed), hypothesis_id, fallback, elements, arity, chemsys, prototype."""
    df: pd.DataFrame

    @classmethod
    def build(cls, revealed_lookup: dict, seed_predictions: pd.DataFrame, round_selections: list,
              metadata: pd.DataFrame, seed_ids) -> "RevealedHistory":
        """revealed_lookup: Oracle.revealed_lookup(); seed_predictions: material_id,
        predicted_e_above_hull, uncertainty (label-free); round_selections: list of
        (round, selected.csv DataFrame) for completed selections."""
        sp = seed_predictions.set_index(seed_predictions.material_id.astype(str))
        seed_ids = sorted(map(str, seed_ids))
        rows = [{"material_id": m, "mu_sel": float(sp.loc[m, "predicted_e_above_hull"]),
                 "sigma_sel": float(sp.loc[m, "uncertainty"]), "round": 0, "hypothesis_id": "seed",
                 "fallback": False} for m in seed_ids]
        for r, sel in round_selections:
            for t in sel.itertuples(index=False):
                rows.append({"material_id": str(t.material_id), "mu_sel": float(t.predicted_e_above_hull),
                             "sigma_sel": float(t.uncertainty), "round": int(r),
                             "hypothesis_id": str(getattr(t, "hypothesis_id", "baseline")),
                             "fallback": bool(getattr(t, "fallback", False))})
        df = pd.DataFrame(rows)
        ids = set(df.material_id)
        if len(ids) != len(df):
            raise LeakageError("revealed history has duplicate materials")
        if ids != set(revealed_lookup):
            raise LeakageError(f"revealed history ({len(ids)}) != oracle revealed set ({len(revealed_lookup)})")
        df["y"] = [float(revealed_lookup[m]) for m in df.material_id]
        meta = metadata.loc[df.material_id]
        df["elements"] = list(meta.elements)
        df["arity"] = meta.arity.to_numpy()
        df["chemsys"] = meta.chemsys.to_numpy()
        df["prototype"] = meta.prototype.to_numpy()
        return cls(df.reset_index(drop=True))

    def queried_chemsys(self) -> set:
        return set(self.df.chemsys)

    def hit_chemsys(self, tau: float) -> set:
        return set(self.df.chemsys[self.df.y <= tau])


def _r(x, d=3):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, d)


def _resid_med(sub: pd.DataFrame, min_n: int = 3):
    return _r((sub.y - sub.mu_sel).median()) if len(sub) >= min_n else None


def _surrogate_quality(h: pd.DataFrame, tau: float) -> dict:
    if len(h) == 0:
        return {"n": 0}
    res = h.y - h.mu_sel
    stable = h.y <= tau
    pred = h.mu_sel <= tau
    return {
        "n": int(len(h)), "mae": _r(res.abs().mean()), "median_residual": _r(res.median()),
        "spearman_mu_y": _r(spearman(h.mu_sel, h.y)) if len(h) >= 3 else None,
        "precision_pred_stable": _r(stable[pred].mean()) if pred.any() else None,
        "recall_stable": _r(pred[stable].mean()) if stable.any() else None,
        "frac_abs_err_within_2sigma": _r((res.abs() <= 2 * h.sigma_sel).mean()),
    }


def family_status(frame: CandidateFrame, ctx, prior: list, *, replicate: int, round_number: int,
                  batch_size: int) -> dict:
    """Label-free depletion of earlier hypothesis families on the CURRENT pool.

    prior: [(round q, plan dict, selected.csv DataFrame of round q)] for completed rounds q < round_number.
    For each earlier hypothesis (deduplicated by filter + ranking, most recent kept; at most
    FAMILY_STATUS_MAX_ROWS, most recent rounds first) the same filter and ranking (incl. max_per_chemsys,
    consistency._own_top) are re-applied to the current unqueried pool. Inputs: the current surrogate mu,
    whitelisted metadata, the filter context (revealed history only) and the surrogate mu each earlier pick
    had when it was selected. No oracle label is read here."""
    rows, seen = [], set()
    for q, plan, sel in sorted(prior, key=lambda t: -t[0]):
        mu_prev = sel.groupby(sel.hypothesis_id.astype(str)).predicted_e_above_hull
        for i, h in enumerate(plan["hypotheses"]):
            rk = h["ranking"]
            key = (filter_digest(h["filter"]), rk["key"], rk["k"], rk["max_per_chemsys"])
            if key in seen:
                continue
            seen.add(key)
            n_el = int(filter_mask(h["filter"], frame, ctx).sum())
            nxt = _own_top(h, i, frame, ctx, replicate, round_number)
            prev = mu_prev.get_group(h["id"]) if h["id"] in mu_prev.groups else None
            m_prev = float(prev.median()) if prev is not None and len(prev) else None
            m_next = float(np.median(frame.mu[nxt])) if nxt else None
            rows.append([f"R{q:02d}-{h['id']}", h["quota"], int(len(prev)) if prev is not None else 0,
                         _r(m_prev), n_el, _r(float(frame.mu[filter_mask(h["filter"], frame, ctx)].min()))
                         if n_el else None, len(nxt), _r(m_next),
                         _r(m_next - m_prev) if m_next is not None and m_prev is not None else None])
    rows = rows[:FAMILY_STATUS_MAX_ROWS]
    frontier = np.sort(frame.mu, kind="stable")[:batch_size]
    return {"columns": ["ledger_id", "quota", "n_picked", "median_mu_of_picks_at_selection",
                        "n_eligible_now", "best_mu_now", "n_next_quota_now", "median_mu_next_quota_now",
                        "shift_next_minus_picked"],
            "rows": rows,
            "pool_lowest_mu_batch_median_now": _r(float(np.median(frontier))),
            "note": "label-free: earlier filters and rankings re-applied to the current unqueried pool with the "
                    "current surrogate; picked mu = surrogate mu when those picks were selected (earlier "
                    "surrogate). A large positive shift or few eligible candidates means the family is depleted."}


def build_state(*, frame: CandidateFrame, history: RevealedHistory, round_number: int, rounds_total: int,
                batch_size: int, oracle_budget: int, tau: float, ledger: list, notebook: str,
                variant: str = "full", family: dict | None = None,
                schema_version: str = SCHEMA_VERSION) -> dict:
    if variant != "full":
        raise NotImplementedError(f"state variant {variant!r} is not implemented in S0")
    H = history.df
    acquired = H[H["round"] > 0]
    mu, sig = frame.mu, frame.sigma
    ps = mu <= tau
    sq90 = float(np.quantile(sig, 0.9))
    hist_elements = H.elements.tolist()

    # rounds
    rounds = []
    for r, g in acquired.groupby("round", sort=True):
        hits = int((g.y <= tau).sum())
        rounds.append({"round": int(r), "n": int(len(g)), "hits": hits, "hit_rate": _r(hits / len(g)),
                       "fallback_picks": int(g.fallback.sum()),
                       "mae": _r((g.y - g.mu_sel).abs().mean()),
                       "median_residual": _r((g.y - g.mu_sel).median())})

    # element table
    vocab = sorted(frame.element_vocab | {e for t in hist_elements for e in t})
    el_rows = []
    for e in vocab:
        m = frame.element_mask(e) if e in frame.element_vocab else np.zeros(len(frame), bool)
        hm = np.fromiter((e in t for t in hist_elements), bool, len(H))
        sub = H[hm]
        el_rows.append([e, int(m.sum()), int(ps[m].sum()),
                        _r(np.median(mu[m])) if m.any() else None,
                        _r(np.median(sig[m]), 4) if m.any() else None,
                        _r((sig[m] > sq90).mean(), 2) if m.any() else None,
                        int(len(sub)), int((sub.y <= tau).sum()), _resid_med(sub)])

    # arity
    ar_rows = []
    for a in sorted(set(frame.arity.tolist()) | set(H.arity.tolist())):
        m = frame.arity == a
        sub = H[H.arity == a]
        ar_rows.append([int(a), int(m.sum()), int(ps[m].sum()), _r(np.median(sig[m]), 4) if m.any() else None,
                        int(len(sub)), int((sub.y <= tau).sum()), _resid_med(sub)])

    # element pairs: top 60 by predicted-stable count in the pool
    pc, pcs = Counter(), Counter()
    for t, s in zip(frame.elements, ps):
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                pc[(t[i], t[j])] += 1
                pcs[(t[i], t[j])] += int(s)
    hpc, hps = Counter(), Counter()
    for t, y in zip(hist_elements, H.y):
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                hpc[(t[i], t[j])] += 1
                hps[(t[i], t[j])] += int(y <= tau)
    top_pairs = sorted(pc, key=lambda p: (-pcs[p], -pc[p], p))[:60]
    pair_rows = [["-".join(p), pc[p], pcs[p], hpc[p], hps[p]] for p in top_pairs]

    # prototypes: top 40 by predicted-stable count
    P = pd.DataFrame({"proto": frame.prototype, "ps": ps, "mu": mu, "sig": sig})
    g = P.groupby("proto").agg(n=("ps", "size"), n_ps=("ps", "sum"), mmu=("mu", "median"), msd=("sig", "median"))
    g = g.reset_index().sort_values(["n_ps", "n", "proto"], ascending=[False, False, True]).head(40)
    hp = H.groupby("prototype").agg(n=("y", "size"), hits=("y", lambda v: int((v <= tau).sum())))
    proto_rows = [[t.proto, int(t.n), int(t.n_ps), _r(t.mmu), _r(t.msd, 4),
                   int(hp.n.get(t.proto, 0)), int(hp.hits.get(t.proto, 0))] for t in g.itertuples()]

    # chemical systems
    C = pd.DataFrame({"cs": frame.chemsys, "ps": ps, "mu": mu, "sig": sig})
    cg = C.groupby("cs").agg(n=("ps", "size"), n_ps=("ps", "sum"), best=("mu", "min"), msd=("sig", "median"))
    cg = cg.reset_index()
    hc = H.groupby("chemsys").agg(n=("y", "size"), hits=("y", lambda v: int((v <= tau).sum())))

    def cs_rows(d):
        return [[t.cs, int(t.n), int(t.n_ps), _r(t.best), _r(t.msd, 4),
                 int(hc.n.get(t.cs, 0)), int(hc.hits.get(t.cs, 0))] for t in d.itertuples()]
    big = cg[cg.n >= 5]
    top_ps = big.sort_values(["n_ps", "best", "cs"], ascending=[False, True, True]).head(40)
    top_sig = big.sort_values(["msd", "cs"], ascending=[False, True]).head(20)
    hq = hc.reset_index().sort_values(["n", "hits", "chemsys"], ascending=[False, False, True]).head(40)
    cgi = cg.set_index("cs")
    queried_rows = [[t.chemsys, int(cgi.n.get(t.chemsys, 0)), int(cgi.n_ps.get(t.chemsys, 0)),
                     _r(cgi.best.get(t.chemsys)) if t.chemsys in cgi.index else None,
                     int(t.n), int(t.hits)] for t in hq.itertuples()]

    seed = H[H["round"] == 0]
    used = len(H)
    if schema_version not in (SCHEMA_VERSION, LEGACY_SCHEMA_VERSION):
        raise ValueError(f"unknown state schema {schema_version!r}")
    state = {
        "schema_version": schema_version,
        "round": round_number,
        "rounds_total": rounds_total,
        "budget": {"oracle_evaluations_used": used, "remaining": oracle_budget - used,
                   "batch_size": batch_size, "stability_threshold_eV_per_atom": tau},
        "history": {
            "rounds": rounds,
            "seed_hits": int((seed.y <= tau).sum()),
            "cumulative_hits_acquired": int((acquired.y <= tau).sum()),
            "hypothesis_ledger": ledger,
            "forecast_skill": forecast_skill(ledger),
            "notebook": notebook,
            **({"family_status": family} if schema_version == SCHEMA_VERSION else {}),
        },
        "surrogate_quality": {
            "all_revealed": _surrogate_quality(H, tau),
            "last_round": _surrogate_quality(acquired[acquired["round"] == acquired["round"].max()], tau)
            if len(acquired) else {"n": 0},
            "note": "residual = revealed E_hull - surrogate mu at the time the material was selected",
        },
        "pool_overview": {
            "n_candidates": int(len(frame)), "n_pred_stable": int(ps.sum()),
            "n_chemsys": int(len(cg)), "median_candidates_per_chemsys": float(cg.n.median()),
            "sigma_quantiles": {str(q): _r(np.quantile(sig, q), 4) for q in (0.1, 0.5, 0.9, 0.99)},
            "mu_quantiles": {str(q): _r(np.quantile(mu, q)) for q in (0.01, 0.1, 0.5, 0.9)},
        },
        "arity_table": {"columns": ["n_elements", "n_pool", "n_pred_stable", "median_sigma", "n_revealed",
                                    "n_revealed_stable", "median_residual_revealed(n>=3)"], "rows": ar_rows},
        "element_table": {"columns": ["element", "n_pool", "n_pred_stable", "median_mu", "median_sigma",
                                      "frac_sigma_top10pct", "n_revealed", "n_revealed_stable",
                                      "median_residual_revealed(n>=3)"], "rows": el_rows},
        "element_pair_table": {"columns": ["element_pair", "n_pool_containing", "n_pred_stable", "n_revealed",
                                           "n_revealed_stable"], "rows": pair_rows},
        "prototype_table": {"columns": ["prototype_initial", "n_pool", "n_pred_stable", "median_mu",
                                        "median_sigma", "n_revealed", "n_revealed_stable"], "rows": proto_rows},
        "chemsys_tables": {
            "columns": ["chemsys", "n_pool", "n_pred_stable", "best_mu", "median_sigma", "n_revealed",
                        "n_revealed_stable"],
            "top_by_predicted_stable": cs_rows(top_ps),
            "top_by_uncertainty": cs_rows(top_sig),
            "most_queried_columns": ["chemsys", "n_pool", "n_pred_stable", "best_mu", "n_revealed",
                                     "n_revealed_stable"],
            "most_queried": queried_rows,
        },
        "element_groups": ELEMENT_GROUPS,
    }
    return state


def state_bytes(state: dict) -> bytes:
    return json.dumps(state, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def state_sha256(state: dict) -> str:
    return hashlib.sha256(state_bytes(state)).hexdigest()
