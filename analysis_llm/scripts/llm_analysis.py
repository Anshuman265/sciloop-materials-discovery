"""Post-campaign analysis of a 5-round LLM campaign (CPU only, read-only inputs).

    python analysis_llm/scripts/llm_analysis.py                          # llm_s0 (Qwen4-Max S3) -> analysis_llm/
    python analysis_llm/scripts/llm_analysis.py --policy llm_carbon_s0   # -> analysis_llm/llm_carbon_s0/

For a policy other than llm_s0 the outputs go to analysis_llm/<policy>/ (the S3 outputs are never
written), and comparison_by_B.csv also lists the historical llm_s0 rows. That comparison is NOT a
controlled model-only comparison: llm_s0 used state schema 1.0 without family-depletion feedback (prompt
8317b46c), while llm_carbon_s0 uses schema 1.1 with it (prompt 22b4fd42), a different model, provider
and reasoning effort. One trajectory per arm.

Inputs (never written):
  DATA_ROOT/active_learning/<policy>/round_0{1..5}/    downloaded copy of the campaign
  DATA_ROOT/wbm_oracle_labels.csv, initial_* csv         shared oracle / seed / round-1 pool
  analysis/trajectories.csv                              frozen Phase 3 baseline picks (rounds 1..5 used)
  analysis_llm/baseline_first5_reference.csv             frozen baselines, rounds 1..5
Definitions are the Phase 3 ones (analysis/scripts/s2_discovery.py, s6_diversity.py): a hit is an
acquired material with oracle E_hull <= 0.1 eV/atom; the shared 200-material seed is excluded;
B = oracle evaluations including the seed. Every number is labelled as an ORACLE outcome (revealed
labels) or a FORECAST (surrogate or LLM). One LLM trajectory; baselines truncated at round 5.

Outputs: analysis_llm[/<policy>]/{llm_round_metrics,comparison_by_B,hypotheses,selection_vs_greedy,cost,
diversity_first5}.csv, figures/, llm_evaluation_manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (COLOR, DATA_ROOT, GRID, LABEL, POLICIES, READ_FILES, TEXT, TEXT2,  # noqa: E402
                                     THRESHOLDS, _load_json, _read_csv, oracle, seed_ids, setup_matplotlib,
                                     wbm_meta)
from analysis.scripts.s2_discovery import base_rate  # noqa: E402
from analysis.scripts.s6_diversity import stats as diversity_stats  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
HISTORICAL = "llm_s0"           # Qwen4-Max S3 campaign (state schema 1.0): historical reference
CARBON = "llm_carbon_s0"        # Gemini 4 Carbon campaign (schema 1.1): reference for later arms (e.g. llm_fable_s0)
FABLE = "llm_fable_s0"          # Claude Fable 5.2 campaign (schema 1.1): reference for arms after it (llm_astra_s0)


def _arg(name: str, default: str) -> str:
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


POLICY = _arg("--policy", HISTORICAL)
REF_DIR = PROJECT / "analysis_llm"                  # baseline_first5_reference.csv; llm_s0 outputs
OUT = REF_DIR if POLICY == HISTORICAL else REF_DIR / POLICY
FIG = OUT / "figures"
REF_ARMS = [] if POLICY == HISTORICAL else [HISTORICAL] + ([CARBON] if POLICY != CARBON else []) \
    + ([FABLE] if POLICY not in (CARBON, FABLE) else [])
REF_METRICS = {HISTORICAL: REF_DIR / "llm_round_metrics.csv", CARBON: REF_DIR / CARBON / "llm_round_metrics.csv",
               FABLE: REF_DIR / FABLE / "llm_round_metrics.csv"}
COMPARABILITY_NOTE = (
    "Historical, not a controlled model-only comparison: llm_s0 (Qwen4-Max, effort high, Alibaba) used state "
    "schema 1.0 without family-depletion feedback (prompt 8317b46c); this campaign uses state schema 1.1 with "
    "family-depletion feedback (prompt 22b4fd42) and its own model, effort and provider. One trajectory per arm."
    + ("" if POLICY in (HISTORICAL, CARBON) else
       " llm_carbon_s0 (Gemini 4 Carbon, effort medium, google-vertex/global) used the same schema 1.1, prompt, "
       "effort, budget and controller seed; it differs from this arm in model and provider only, but is still a "
       "single trajectory per arm.")
    + ("" if FABLE not in REF_ARMS else
       " llm_fable_s0 (Claude Fable 5.2, effort medium, Anthropic) likewise differs from this arm in model and "
       "provider only."))
N_ROUNDS, K, N_SEED, THRESH = 5, 100, 200, 0.1
LLM_COLOR = "#f47230"           # dataviz slot 2 (orange) vs Greedy slot 1 (blue): validated pair
GREEDY_COLOR = "#257de0"
OTHER_GRAY = "#8c8c8c"          # >2 series exceed the palette cap: other baselines gray + direct labels
OTHER_STYLE = {"random": ("--", "s"), "hybrid": ("-.", "^"), "uncertainty": (":", "D")}
HIST_COLOR = "#00b894"          # dataviz slot 3 (aqua): first three slots validate all-pairs; historical llm_s0
EXP = DATA_ROOT / "active_learning" / POLICY


def rd(r: int) -> Path:
    return EXP / f"round_{r:02d}"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_campaign() -> dict:
    """Integrity of the downloaded campaign: 5 complete rounds, unique picks, labels = oracle."""
    lab, seed = oracle(), set(seed_ids())
    queried, out = set(seed), {"rounds": []}
    for r in range(1, N_ROUNDS + 1):
        meta = _load_json(rd(r) / "round_complete.json")
        sel = _read_csv(rd(r) / "selected.csv", dtype={"material_id": str})
        rev = _read_csv(rd(r) / "revealed.csv", dtype={"material_id": str})
        ids = sel.material_id.tolist()
        c = {"round": r, "completed": bool(meta.get("completed")), "n": len(ids),
             "unique": len(set(ids)) == K, "disjoint_from_queried": not (set(ids) & queried),
             "revealed_equals_selected": rev.material_id.tolist() == ids,
             "labels_equal_oracle": bool(np.array_equal(rev.oracle_target.to_numpy(),
                                                        lab.loc[ids].to_numpy())),
             "fallback_picks": int(sel.fallback.astype(bool).sum()),
             "total_queried": meta.get("total_queried")}
        queried |= set(ids)
        c["passed"] = all(c[k] for k in ("completed", "unique", "disjoint_from_queried",
                                         "revealed_equals_selected", "labels_equal_oracle")) \
            and c["n"] == K and c["fallback_picks"] == 0 and c["total_queried"] == N_SEED + r * K
        out["rounds"].append(c)
    out["passed"] = all(c["passed"] for c in out["rounds"]) and len(queried) == N_SEED + N_ROUNDS * K
    if not out["passed"]:
        raise SystemExit(f"campaign integrity check failed: {json.dumps(out, indent=1)}")
    return out


def round_metrics() -> pd.DataFrame:
    """Phase 3 round_metrics_discovery columns for POLICY (oracle outcomes)."""
    rows, best, cum = [], np.inf, {t: 0 for t in THRESHOLDS}
    for r in range(1, N_ROUNDS + 1):
        sel = _read_csv(rd(r) / "selected.csv", dtype={"material_id": str})
        y = oracle().loc[sel.material_id].to_numpy()
        best = min(best, y.min())
        row = {"policy": POLICY, "round": r, "acquired_cum": r * K, "oracle_evals_incl_seed": N_SEED + r * K,
               "hits": int((y <= THRESH).sum()), "hit_rate": float((y <= THRESH).mean()),
               "target_mean": y.mean(), "target_median": np.median(y), "target_std": y.std(ddof=1),
               "target_q05": np.quantile(y, 0.05), "target_q25": np.quantile(y, 0.25),
               "target_q75": np.quantile(y, 0.75), "target_q95": np.quantile(y, 0.95),
               "target_min": y.min(), "target_max": y.max(), "best_so_far": best,
               "sel_pred_mean": sel.predicted_e_above_hull.mean(), "sel_pred_std_mean": sel.uncertainty.mean()}
        for t in THRESHOLDS:
            n = int((y <= t).sum())
            cum[t] += n
            row[f"n_le_{t:g}"], row[f"cum_le_{t:g}"] = n, cum[t]
        rows.append(row)
    d = pd.DataFrame(rows)
    d["cum_hits"] = d.hits.cumsum()
    return d


def comparison(rm: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    keep = ["policy", "round", "B", "hits", "hit_rate", "cum_hits", "best_so_far", "cum_le_0", "cum_le_0.05"]
    llm = rm.rename(columns={"oracle_evals_incl_seed": "B"})[keep]
    parts = [ref[keep], llm]
    for arm in REF_ARMS:                    # reference LLM arms (Qwen S3 schema 1.0; Carbon; see COMPARABILITY_NOTE)
        hist = _read_csv(REF_METRICS[arm]).rename(columns={"oracle_evals_incl_seed": "B"})
        parts.append(hist[keep])
    d = pd.concat(parts, ignore_index=True)
    g = d[d.policy == "greedy"].set_index("round").cum_hits
    d["cum_hits_minus_greedy"] = d.cum_hits - d["round"].map(g)
    return d.sort_values(["round", "policy"]).reset_index(drop=True)


def hypotheses() -> pd.DataFrame:
    rows = []
    for r in range(1, N_ROUNDS + 1):
        llm = rd(r) / "llm"
        plan = {h["id"]: h for h in _load_json(llm / "plan_validated.json")["plan"]["hypotheses"]}
        ledger = {e["id"]: e for e in _load_json(llm / "ledger_after.json") if e["round"] == r}
        for hid, h in plan.items():
            e = ledger[f"R{r:02d}-{hid}"]
            rows.append({"round": r, "id": e["id"], "type": h["type"], "claim": h["claim"],
                         "revises": h["revises"], "filter": e["filter_summary"], "ranking": e["ranking"],
                         "selection_scope": h.get("selection_scope"), "composition_scope": h.get("composition_scope"),
                         "allowed_composition": ";".join(h.get("allowed_composition") or []),
                         "quota": h["quota"], "n_assigned": e["n_assigned"], "criterion": e["criterion"],
                         "verdict_ORACLE": e["verdict"], "hits_ORACLE": e["hits"],
                         "realized_hit_rate_ORACLE": e["realized_hit_rate"],
                         "llm_forecast_FORECAST": e["llm_forecast"],
                         "surrogate_forecast_FORECAST": e["surrogate_forecast"],
                         "llm_brier": e["llm_brier"], "surrogate_brier": e["surrogate_brier"],
                         "consistency_flags": ";".join(e.get("consistency_flags") or [])})
    return pd.DataFrame(rows)


def selection_vs_greedy(ref_traj: pd.DataFrame) -> pd.DataFrame:
    """Per round: overlap of LLM picks with (a) greedy top-100 on the LLM's OWN pool predictions
    (counterfactual, label-free) and (b) the frozen Greedy baseline's actual picks of rounds 1..5."""
    greedy_ids = set(ref_traj[ref_traj.policy == "greedy"].material_id.astype(str))
    rows = []
    for r in range(1, N_ROUNDS + 1):
        sel = _read_csv(rd(r) / "selected.csv", dtype={"material_id": str})
        pool = _read_csv(DATA_ROOT / "initial_unlabeled_pool.csv" if r == 1 else rd(r) / "pool_predictions.csv",
                         dtype={"material_id": str})
        top = set(pool.sort_values("predicted_e_above_hull", kind="stable").material_id.head(K))
        alloc = _load_json(rd(r) / "llm" / "allocation_report.json")
        pv = _load_json(rd(r) / "llm" / "plan_validated.json")
        rows.append({"round": r, "overlap_own_greedy_top100": len(set(sel.material_id) & top),
                     "overlap_frozen_greedy_first5_picks": len(set(sel.material_id) & greedy_ids),
                     "mean_mu_picks_FORECAST": sel.predicted_e_above_hull.mean(),
                     "mean_mu_own_greedy_top100_FORECAST": pool.set_index("material_id").loc[
                         list(top)].predicted_e_above_hull.mean(),
                     "overflow_picks": int(sel.overflow.astype(bool).sum()),
                     "n_hypotheses": len(pv["plan"]["hypotheses"]), "planning_calls": len(pv["attempts"]),
                     "revision_calls": pv["revision_calls"],
                     "selection_preview_used": pv.get("selection_preview_index") is not None,
                     "plan_status": alloc.get("plan_status")})
    return pd.DataFrame(rows)


def cost() -> pd.DataFrame:
    rows = []
    for r in range(1, N_ROUNDS + 1):
        c = _load_json(rd(r) / "llm" / "cost.json")
        meta = _load_json(rd(r) / "round_complete.json")
        tm = _load_json(rd(r) / "training_metrics.json")
        resp = [_load_json(p) for p in sorted((rd(r) / "llm").glob("response_*.json"))]
        t0, t1 = (pd.Timestamp(meta[k]) for k in ("started", "finished"))
        rows.append({"round": r, "api_calls": c["calls"], **{f"{k}": v for k, v in c["tokens"].items()},
                     "api_usd": c["usd_estimate"], "api_usd_reported": c["usd_reported"],
                     "campaign_api_usd_through_round": c["campaign_usd_through_round"],
                     "api_seconds": c["api_seconds"],
                     "served_models": ";".join(sorted({x.get("served_model") or "" for x in resp})),
                     "served_providers": ";".join(sorted({x.get("served_provider") or "" for x in resp})),
                     "round_wall_minutes": round((t1 - t0).total_seconds() / 60, 2),
                     "train_seconds": round(sum(m["train_seconds"] for m in tm), 1), "gpu": meta.get("gpu")})
    return pd.DataFrame(rows)


def diversity(ref_traj: pd.DataFrame) -> pd.DataFrame:
    lab, meta = oracle(), wbm_meta()
    rows = []
    llm_ids = pd.concat([_read_csv(rd(r) / "selected.csv", dtype={"material_id": str}).material_id
                         for r in range(1, N_ROUNDS + 1)]).tolist()
    for pol, ids in [(POLICY, llm_ids)] + [(p, ref_traj[ref_traj.policy == p].material_id.astype(str).tolist())
                                           for p in POLICIES]:
        hits = [m for m in ids if lab.loc[m] <= THRESH]
        for subset, s in (("all_acquired", ids), ("hits_only", hits)):
            if s:
                rows.append({"policy": pol, "subset": subset, **diversity_stats(s, meta, lab)})
    return pd.DataFrame(rows)


# -- figures ---------------------------------------------------------------------
def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def figures(cmp: pd.DataFrame, hyp: pd.DataFrame, p0: float):
    setup_matplotlib()
    x = np.arange(0, N_ROUNDS + 1) * K + N_SEED
    order = ["greedy", "random", "hybrid", "uncertainty", POLICY]
    name = {**LABEL, POLICY: f"LLM ({POLICY})"}
    hist = POLICY != HISTORICAL and HISTORICAL in set(cmp.policy)
    if hist:                                  # historical Qwen S3 arm (schema 1.0; not a controlled comparison)
        order.insert(-1, HISTORICAL)
        name[HISTORICAL] = "LLM (llm_s0, historical)"
    carbon = CARBON in REF_ARMS and CARBON in set(cmp.policy)
    if carbon:                                # 4 LLM/greedy series exceed the 3-colour cap: Carbon aqua, Qwen gray
        order.insert(-1, CARBON)
        name[CARBON] = "LLM (llm_carbon_s0)"
    fable = FABLE in REF_ARMS and FABLE in set(cmp.policy)
    if fable:                                 # fifth LLM/greedy series: gray, own marker, direct label
        order.insert(-1, FABLE)
        name[FABLE] = "LLM (llm_fable_s0)"
    ref_color = {HISTORICAL: OTHER_GRAY if carbon else HIST_COLOR, CARBON: HIST_COLOR, FABLE: OTHER_GRAY}

    # 1 cumulative discoveries vs B
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    exp = p0 * (x - N_SEED)
    band = 1.96 * np.sqrt((x - N_SEED) * p0 * (1 - p0))
    ax.fill_between(x, exp - band, exp + band, color="#cccccc", alpha=0.5, lw=0, label="Random expectation (95%)")
    ends = []
    for pol in order:
        y = np.r_[0, cmp[cmp.policy == pol].sort_values("round").cum_hits.to_numpy()]
        llm = pol == POLICY
        if pol in (HISTORICAL, CARBON, FABLE) and pol != POLICY:
            mk = "P" if pol == FABLE else ("v" if (pol == HISTORICAL and carbon) else "o")
            ax.plot(x, y, color=ref_color[pol], lw=1.8, ls="--" if pol == HISTORICAL else "-",
                    marker=mk, ms=3.5, label=name[pol], zorder=3)
        elif llm or pol == "greedy":
            ax.plot(x, y, color=LLM_COLOR if llm else GREEDY_COLOR, lw=2.4, marker="o", ms=4, label=name[pol],
                    zorder=3)
        else:
            ls, mk = OTHER_STYLE[pol]
            ax.plot(x, y, color=OTHER_GRAY, lw=1.3, ls=ls, marker=mk, ms=3, label=name[pol], zorder=2)
        ends.append((y[-1], name[pol]))
    ends.sort(reverse=True)
    last = 1e9
    for v, lbl in ends:                      # de-collide direct labels downward (keeps the top one off the title)
        yy = min(v, last - 22)
        ax.annotate(f"{lbl}: {int(v)}", (x[-1], v), xytext=(x[-1] + 12, yy), textcoords="data", fontsize=7.5,
                    color=TEXT, va="center")
        last = yy
    ax.set(xlabel="Oracle evaluations B (including 200 shared seeds)",
           ylabel=f"Cumulative stable discoveries (E$_{{hull}}$ ≤ {THRESH} eV/atom)",
           title="Cumulative discoveries, rounds 1–5 (oracle outcomes)", xlim=(180, 860), xticks=x)
    ax.legend(loc="upper left", fontsize=7.5)
    _save(fig, "fig_llm01_cumulative_discoveries")

    # 2 hits per round: LLM vs Greedy as bars, other baselines as gray markers
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    r = np.arange(1, N_ROUNDS + 1)
    w = 0.34
    for off, pol, col in ((-w / 2, "greedy", GREEDY_COLOR), (w / 2, POLICY, LLM_COLOR)):
        y = cmp[cmp.policy == pol].sort_values("round").hits.to_numpy()
        bars = ax.bar(r + off, y, width=w * 0.92, color=col, label=name[pol])
        for b, v in zip(bars, y):
            ax.annotate(str(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7, color=TEXT)
    for pol in ("random", "hybrid", "uncertainty"):
        y = cmp[cmp.policy == pol].sort_values("round").hits.to_numpy()
        ax.plot(r + 0.47, y, ls="none", marker=OTHER_STYLE[pol][1], ms=5, color=OTHER_GRAY,
                markeredgecolor="white", markeredgewidth=0.8, label=name[pol])
    if hist:
        y = cmp[cmp.policy == HISTORICAL].sort_values("round").hits.to_numpy()
        if carbon:
            ax.plot(r + 0.47, y, ls="none", marker="v", ms=5, color=OTHER_GRAY, markeredgecolor="white",
                    markeredgewidth=0.8, label=name[HISTORICAL])
        else:
            ax.plot(r + w / 2, y, ls="none", marker="_", ms=16, mew=2.4, color=HIST_COLOR,
                    label=name[HISTORICAL], zorder=4)
    if fable:
        y = cmp[cmp.policy == FABLE].sort_values("round").hits.to_numpy()
        ax.plot(r + 0.47, y, ls="none", marker="P", ms=5, color=OTHER_GRAY, markeredgecolor="white",
                markeredgewidth=0.8, label=name[FABLE])
    if carbon:
        y = cmp[cmp.policy == CARBON].sort_values("round").hits.to_numpy()
        ax.plot(r + w / 2, y, ls="none", marker="_", ms=16, mew=2.4, color=HIST_COLOR, label=name[CARBON],
                zorder=4)
    ax.axhline(100 * p0, color=TEXT2, lw=1, ls=":", label=f"Pool base rate ({p0:.0%})")
    ax.set(xlabel="Round", ylabel="Hits per 100 acquisitions", title="Stable discoveries per round (oracle outcomes)",
           ylim=(0, 110), xticks=r, xlim=(0.5, 5.75))
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    _save(fig, "fig_llm02_hits_per_round")

    # 3 forecast vs realized hit rate per hypothesis (forecasts vs oracle outcomes)
    h = hyp.dropna(subset=["realized_hit_rate_ORACLE"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    for ax, col, ttl in ((axes[0], "llm_forecast_FORECAST", "LLM forecast"),
                         (axes[1], "surrogate_forecast_FORECAST", "Surrogate P(stable)")):
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--")
        ax.scatter(h[col], h.realized_hit_rate_ORACLE, s=np.clip(h.n_assigned, 8, 60), color=LLM_COLOR,
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel=f"{ttl} (forecast)", title=ttl)
    axes[0].set_ylabel("Realized hit rate (oracle)")
    fig.suptitle("Forecast calibration per hypothesis (marker area ∝ picks)", fontsize=10)
    _save(fig, "fig_llm03_forecast_calibration")

    # 4 verdicts by hypothesis type
    t = pd.crosstab(hyp.type, hyp.verdict_ORACLE)
    cols = [c for c in ("supported", "refuted", "inconclusive") if c in t.columns]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    left = np.zeros(len(t))
    shade = {"supported": "#257de0", "refuted": "#f47230", "inconclusive": "#b3b3b3"}
    for c in cols:
        ax.barh(t.index, t[c], left=left, color=shade[c], label=c, height=0.6, edgecolor="white", linewidth=2)
        for yi, (l, v) in enumerate(zip(left, t[c])):
            if v:
                ax.annotate(str(v), (l + v / 2, yi), ha="center", va="center", fontsize=7.5, color="white")
        left += t[c].to_numpy()
    ax.set(xlabel="Hypotheses (all 5 rounds)", title="Hypothesis verdicts by type (oracle outcomes)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7.5, ncol=3, loc="lower right")
    _save(fig, "fig_llm04_verdicts_by_type")


def main():
    integ = check_campaign()
    OUT.mkdir(parents=True, exist_ok=True)
    ref = _read_csv(REF_DIR / "baseline_first5_reference.csv")
    traj = _read_csv(PROJECT / "analysis" / "trajectories.csv")
    traj = traj[traj.policy.isin(POLICIES) & (traj["round"] <= N_ROUNDS)]
    p0, _, n_pool = base_rate()
    rm = round_metrics()
    cmp = comparison(rm, ref)
    hyp = hypotheses()
    sg = selection_vs_greedy(traj)
    cst = cost()
    div = diversity(traj)
    outs = {"llm_round_metrics.csv": rm, "comparison_by_B.csv": cmp, "hypotheses.csv": hyp,
            "selection_vs_greedy.csv": sg, "cost.csv": cst, "diversity_first5.csv": div}
    for f, d in outs.items():
        d.to_csv(OUT / f, index=False)
    figures(cmp, hyp, p0)
    final = cmp[cmp["round"] == N_ROUNDS].set_index("policy")
    manifest = {
        "description": f"Post-campaign analysis of {POLICY} (5 rounds, B = 700). CPU only; inputs read-only.",
        **({} if POLICY == HISTORICAL else {"policy": POLICY, "historical_reference": HISTORICAL,
                                            "comparability_note": COMPARABILITY_NOTE}),
        **({"reference_arms": REF_ARMS} if CARBON in REF_ARMS else {}),
        "data_root": str(DATA_ROOT), "pool_base_rate_ORACLE": p0, "pool_size_excl_seed": n_pool,
        "integrity": integ,
        "cum_hits_at_B700_ORACLE": {p: int(final.loc[p, "cum_hits"]) for p in final.index},
        "verdict_counts": hyp.verdict_ORACLE.value_counts().to_dict(),
        "api_usd_total": float(cst.api_usd.sum()),
        "inputs_sha256": {str(Path(p).relative_to(DATA_ROOT)) if str(p).startswith(str(DATA_ROOT)) else str(p):
                          sha(p) for p in sorted(READ_FILES)},
        "outputs_sha256": {f: sha(OUT / f) for f in outs},
    }
    (OUT / "llm_evaluation_manifest.json").write_text(json.dumps(manifest, indent=1, default=float) + "\n")
    print(json.dumps({k: manifest[k] for k in ("cum_hits_at_B700_ORACLE", "verdict_counts", "api_usd_total")},
                     indent=1))


if __name__ == "__main__":
    main()
