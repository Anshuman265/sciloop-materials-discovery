"""Stage 5: why does Greedy perform well? Baselines, artifacts, sensitivity.

Everything here uses stored artifacts only:
  * selection-time surrogate predictions (pool_predictions / selected)
  * stored oracle labels (evaluation only, never fed to any policy)
  * WBM summary metadata (formula, prototype, uncorrected WBM hull energy)

Outputs:
  analysis/greedy_investigation.json
  analysis/baselines.csv
  analysis/anomalous_targets.csv
  figures fig11-fig13
"""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (ANALYSIS, COLOR, K, LABEL, N_ROUNDS, POLICIES, TEXT2, THRESH, direct_label,
                                     oracle, pool_predictions, savefig, seed_ids, setup_matplotlib, wbm_meta)

ANOM = -0.5            # E_hull below this is treated as a suspected reference-hull artifact (sensitivity only)
BUDGET = N_ROUNDS * K  # 1800 acquisitions after the seed
RNG_SEED = 20261204


def elements(formula: str):
    return sorted(set(re.findall(r"[A-Z][a-z]?", formula)))


def chemsys(formula: str):
    return "-".join(elements(formula))


def main():
    lab = oracle()
    seed = set(seed_ids())
    meta = wbm_meta()
    pool_ids = [m for m in lab.index if m not in seed]
    y = lab.loc[pool_ids]
    md = meta.loc[pool_ids]
    traj = pd.read_csv(ANALYSIS / "trajectories.csv")
    out = {}

    # ---------- 1. static-screening baselines (no retraining, same 1,800 budget) -------------------
    p1 = pool_predictions("greedy", 1).set_index("material_id")       # pretrained ensemble, round-1 pool
    p1 = p1.loc[pool_ids]
    rows = []

    def add(name, ids, kind, note):
        t = lab.loc[list(ids)]
        rows.append({"baseline": name, "kind": kind, "n": len(t), "hits_le_0.1": int((t <= THRESH).sum()),
                     "hit_rate": float((t <= THRESH).mean()), "n_le_0": int((t <= 0).sum()),
                     "n_lt_minus0.5": int((t < ANOM).sum()), "note": note})

    for pol in POLICIES:
        add(f"{pol} (active learning, measured)", traj[traj.policy == pol].material_id, "measured",
            "18 rounds x 100, model retrained each round")
    add("pretrained top-1800 by mu (static, no retraining)", p1.predicted_e_above_hull.nsmallest(BUDGET).index,
        "derived", "one-shot screening with the round-1 (MP-only) ensemble")
    add("pretrained top-1800 by mu - 1*sigma (static LCB)",
        (p1.predicted_e_above_hull - p1.uncertainty).nsmallest(BUDGET).index, "derived", "optimistic bound")
    add("pretrained top-1800 by mu + 1*sigma (static UCB-pessimistic)",
        (p1.predicted_e_above_hull + p1.uncertainty).nsmallest(BUDGET).index, "derived", "conservative bound")
    # trivial non-ML heuristics
    n_el = md.formula.map(lambda f: len(elements(f)))
    step = pd.Series([int(m.split("-")[1]) for m in pool_ids], index=pool_ids)
    rng = np.random.default_rng(RNG_SEED)
    tie = pd.Series(rng.random(len(pool_ids)), index=pool_ids)
    for name, key in [("fewest elements, then smallest n_sites", n_el * 1e4 + md.n_sites + tie * 1e-3),
                      ("lowest WBM step (wbm-1 first)", step + tie * 1e-3),
                      ("most negative e_form_per_atom_wbm (label-derived; leakage reference only)",
                       md.e_form_per_atom_wbm)]:
        kind = "leaky reference" if "leakage" in name else "derived"
        add(name, key.nsmallest(BUDGET).index, kind, "non-ML heuristic")
    add("oracle top-1800 (upper bound)", y.nsmallest(BUDGET).index, "derived", "perfect knowledge")
    rr = [(lab.loc[rng.choice(pool_ids, BUDGET, replace=False)] <= THRESH).sum() for _ in range(200)]
    rows.append({"baseline": "random expectation (200 draws)", "kind": "derived", "n": BUDGET,
                 "hits_le_0.1": float(np.mean(rr)), "hit_rate": float(np.mean(rr) / BUDGET),
                 "note": f"sd {np.std(rr):.1f}, 95% [{np.quantile(rr, .025):.0f}, {np.quantile(rr, .975):.0f}]"})
    base = pd.DataFrame(rows)
    base.to_csv(ANALYSIS / "baselines.csv", index=False)
    out["baselines"] = base.to_dict(orient="records")

    # overlap between greedy's picks and the static top-1800
    g = set(traj[traj.policy == "greedy"].material_id)
    static = set(p1.predicted_e_above_hull.nsmallest(BUDGET).index)
    out["greedy_vs_static_top1800_overlap"] = len(g & static)

    # ---------- 2. anomalous (very negative) targets ---------------------------------------------
    an = pd.DataFrame({"oracle_target": y, "e_above_hull_wbm": md.e_above_hull_wbm,
                       "e_corr_mp2020": md.e_correction_per_atom_mp2020, "formula": md.formula,
                       "chemsys": md.formula.map(chemsys), "prototype": md.protostructure_spglib})
    an = an[an.oracle_target < ANOM].sort_values("oracle_target")
    who = traj.groupby("material_id").policy.apply(lambda s: ",".join(sorted(set(s))))
    an["acquired_by"] = an.index.map(who).fillna("")
    an["pretrained_mu"] = p1.loc[an.index, "predicted_e_above_hull"]
    an.to_csv(ANALYSIS / "anomalous_targets.csv", index_label="material_id")
    el_counts = pd.Series([e for f in an.formula for e in elements(f)]).value_counts()
    out["anomalous"] = {
        "definition": f"oracle_target < {ANOM} eV/atom (suspected sparse reference-hull artifact; hypothesis)",
        "n_in_pool": int(len(an)), "n_lt_minus1": int((an.oracle_target < -1).sum()),
        "corr_with_uncorrected_wbm_hull": float(np.corrcoef(an.oracle_target, an.e_above_hull_wbm)[0, 1]),
        "median_abs_mp2020_correction": float(an.e_corr_mp2020.abs().median()),
        "median_target_minus_wbm_hull": float((an.oracle_target - an.e_above_hull_wbm).median()),
        "top_elements": el_counts.head(12).to_dict(),
        "top_chemsys": an.chemsys.value_counts().head(10).to_dict(),
        "acquired_by_policy": {p: int(an.acquired_by.str.contains(p).sum()) for p in POLICIES},
        "pretrained_mu_median": float(an.pretrained_mu.median()),
        # two visually distinct families in fig13
        "n_consistent_with_wbm_hull(|target-wbm|<0.2)": int(((an.oracle_target - an.e_above_hull_wbm).abs() < 0.2).sum()),
        "n_wbm_hull_ge_-0.2_but_target_lt_-0.5": int((an.e_above_hull_wbm >= -0.2).sum()),
        "greedy_picks_in_consistent_family": int((an.acquired_by.str.contains("greedy")
                                                  & ((an.oracle_target - an.e_above_hull_wbm).abs() < 0.2)).sum()),
    }
    pa_pool = md.formula.str.contains(r"Pa(?![a-z])", regex=True)
    out["protactinium"] = {
        "n_Pa_in_pool": int(pa_pool.sum()), "frac_of_pool": float(pa_pool.mean()),
        "stable_frac_Pa": float((y[pa_pool.values] <= THRESH).mean()),
        "stable_frac_non_Pa": float((y[~pa_pool.values] <= THRESH).mean()),
        "n_Pa_in_static_top1800": int(len(static & set(md.index[pa_pool.values]))),
        "greedy_Pa_picks_per_round": traj[traj.policy == "greedy"].assign(
            pa=lambda d: d.material_id.isin(set(md.index[pa_pool.values]))).groupby("round").pa.sum().to_dict(),
        "interpretation": "hypothesis: MP has very few Pa reference phases, so Pa compounds sit far below a "
                          "sparse hull; the label, not only the model, makes them look stable",
    }

    # ---------- 3. sensitivity of hit counts ---------------------------------------------------
    sens = {}
    pa = set(md.index[md.formula.str.contains(r"Pa(?![a-z])", regex=True)])
    for pol in POLICIES:
        t = traj[traj.policy == pol]
        h = t.oracle_target <= THRESH
        sens[pol] = {
            "hits": int(h.sum()),
            "hits_excluding_target_lt_-0.5": int((h & (t.oracle_target >= ANOM)).sum()),
            "hits_excluding_Pa_compounds": int((h & ~t.material_id.isin(pa)).sum()),
            "n_Pa_picks": int(t.material_id.isin(pa).sum()),
            "hits_rounds_1_16": int(h[t["round"] <= 16].sum()),
            "mean_target_of_hits": float(t.oracle_target[h].mean()),
            "median_target_of_hits": float(t.oracle_target[h].median()),
        }
    out["hit_sensitivity"] = sens

    # ---------- 4. greedy calibration on its own picks ------------------------------------------
    gt = traj[traj.policy == "greedy"]
    err = gt.pred_mean - gt.oracle_target
    out["greedy_picks"] = {
        "mae_on_picks": float(err.abs().mean()), "bias_on_picks(pred-target)": float(err.mean()),
        "mae_on_picks_excl_anomalous": float(err[gt.oracle_target >= ANOM].abs().mean()),
        "frac_pred_le_0.1": float((gt.pred_mean <= THRESH).mean()),
        "per_round_mae": gt.assign(e=err.abs()).groupby("round").e.mean().round(4).to_dict(),
        "per_round_bias": gt.assign(e=err).groupby("round").e.mean().round(4).to_dict(),
        "per_round_pred_mean_max": gt.groupby("round").pred_mean.max().round(4).to_dict(),
    }
    # how deep into the stable region does the pool get? (supply side of the greedy curve)
    out["pool_supply"] = {"n_stable_in_pool": int((y <= THRESH).sum()),
                          "n_pred_le_0.1_pretrained": int((p1.predicted_e_above_hull <= THRESH).sum()),
                          "precision_of_pred_le_0.1_pretrained": float(
                              (y[p1.predicted_e_above_hull <= THRESH] <= THRESH).mean())}

    # ---------- 5. leakage evidence summary -------------------------------------------------------
    integ = json.loads((ANALYSIS / "integrity_checks.json").read_text())
    r1 = traj[(traj.policy == "greedy") & (traj["round"] == 1)]
    out["leakage_evidence"] = {
        "selection_reproduced_from_pre_reveal_predictions_all_rounds": {
            p: all(rc["selection_reproduced_from_saved_pool_predictions"] for rc in integ["policies"][p]["rounds"])
            for p in POLICIES},
        "training_set_equals_seed_plus_revealed": {
            p: all(rc.get("training_set_equals_seed_plus_revealed", True) for rc in integ["policies"][p]["rounds"])
            for p in POLICIES},
        "greedy_round1_hit_rate_with_MP_only_model": float(r1.hit.mean()),
        "note": "Round 1 uses an ensemble trained only on MP (no WBM labels) and already reaches this hit rate; "
                "high Greedy performance therefore does not require any WBM label leakage.",
    }

    (ANALYSIS / "greedy_investigation.json").write_text(json.dumps(out, indent=2, default=float))
    plots(traj, base, an, p1, y)
    print(base[["baseline", "hits_le_0.1", "hit_rate"]].to_string())
    print(json.dumps({k: out[k] for k in ["greedy_vs_static_top1800_overlap", "hit_sensitivity", "pool_supply"]},
                     indent=1, default=float))
    print(json.dumps(out["anomalous"], indent=1, default=float))


def plots(traj, base, an, p1, y):
    setup_matplotlib()
    # fig11 baselines
    b = base[base.baseline.str.contains("measured|static|random exp|oracle top|fewest|lowest WBM")].copy()
    b = b[~b.baseline.str.contains("UCB|LCB")]
    order = b.sort_values("hits_le_0.1")
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    cols = []
    for name in order.baseline:
        pol = next((p for p in POLICIES if name.startswith(p + " ") and "measured" in name), None)
        cols.append(COLOR[pol] if pol else "#b3b3b3")
    bars = ax.barh(range(len(order)), order["hits_le_0.1"], color=cols, height=0.7)
    labels = [n.replace(" (active learning, measured)", " (measured)") for n in order.baseline]
    ax.set_yticks(range(len(order)), labels, fontsize=7.5)
    for bb, v in zip(bars, order["hits_le_0.1"]):
        ax.annotate(f"{v:.0f}", (v, bb.get_y() + bb.get_height() / 2), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=7, color=TEXT2)
    ax.set(xlabel=f"Stable materials (E$_{{hull}}$ ≤ {THRESH}) in 1,800 acquisitions",
           title="Active-learning policies vs static and trivial baselines")
    ax.grid(axis="y", visible=False)
    savefig(fig, "fig11_baselines")

    # fig12 greedy: predicted vs revealed for its picks, by round
    gt = traj[traj.policy == "greedy"]
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    sc = ax.scatter(gt.pred_mean, gt.oracle_target, c=gt["round"], cmap="Blues", s=8, vmin=-4, vmax=18,
                    edgecolors="none")
    lim = (-2.9, 0.9)
    ax.plot(lim, lim, color=TEXT2, lw=0.8, ls="--")
    ax.axhline(THRESH, color=TEXT2, lw=0.8, ls=":")
    ax.set(xlim=(-1.4, 0.3), ylim=lim, xlabel="Surrogate mean at selection (eV/atom)",
           ylabel="Revealed oracle E$_{hull}$ (eV/atom)", title="Greedy picks: prediction vs oracle")
    fig.colorbar(sc, ax=ax, label="Round", shrink=0.8)
    savefig(fig, "fig12_greedy_pred_vs_oracle")

    # fig13 anomalous targets: oracle vs uncorrected WBM hull
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    isg = an.acquired_by.str.contains("greedy")
    ax.scatter(an.e_above_hull_wbm[~isg], an.oracle_target[~isg], s=10, color="#b3b3b3", label="Not acquired by Greedy")
    ax.scatter(an.e_above_hull_wbm[isg], an.oracle_target[isg], s=12, color=COLOR["greedy"],
               label="Acquired by Greedy")
    ax.plot((-3, 0.5), (-3, 0.5), color=TEXT2, lw=0.8, ls="--")
    ax.set(xlabel="e_above_hull_wbm (original WBM hull, uncorrected)",
           ylabel="Oracle target (MP2020-corrected, MP hull)",
           title=f"Pool materials with oracle E$_{{hull}}$ < {ANOM} eV/atom")
    ax.legend(fontsize=8)
    savefig(fig, "fig13_anomalous_targets")


if __name__ == "__main__":
    main()
