"""Stage 7: why do the uncertainty-driven policies acquire few stable materials?

Decomposes the hybrid score z(mu) - z(sigma) on every saved candidate pool, measures how the
pool's sigma distribution and the sigma-stability relation drive the uncertainty / hybrid
picks, and reports overlap between each policy's picks and the other rules' top-100 on the
same pool. Diagnostic only: no alternative formula is proposed or evaluated here.

Outputs: analysis/acquisition_analysis.csv, analysis/acquisition_summary.json, figures fig16-fig17.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (ANALYSIS, COLOR, K, LABEL, N_ROUNDS, POLICIES, TEXT2, THRESH, direct_label,
                                     oracle, pool_predictions, savefig, setup_matplotlib)
from sciloop.acquisition import greedy, hybrid, hybrid_score, uncertainty


def main():
    lab = oracle()
    rows = []
    for pol in POLICIES:
        for r in range(1, N_ROUNDS + 1):
            p = pool_predictions(pol, r)
            mu = p.predicted_e_above_hull.to_numpy(np.float64)
            sd = p.uncertainty.to_numpy(np.float64)
            y = lab.loc[p.material_id].to_numpy()
            zmu = (mu - mu.mean()) / (mu.std() + 1e-8)
            zsd = (sd - sd.mean()) / (sd.std() + 1e-8)
            h = hybrid(mu, sd, K)
            g, u = greedy(mu, sd, K), uncertainty(mu, sd, K)
            s = hybrid_score(mu, sd)
            st = y <= THRESH
            row = {
                "policy_pool": pol, "round": r, "n_pool": len(mu),
                "sigma_mean": sd.mean(), "sigma_median": np.median(sd), "sigma_max": sd.max(),
                "sigma_skew": stats.skew(sd), "z_sigma_max": zsd.max(), "z_mu_min": zmu.min(),
                "corr_mu_sigma_pearson": np.corrcoef(mu, sd)[0, 1],
                "corr_mu_sigma_spearman": stats.spearmanr(mu, sd)[0],
                "spearman_sigma_target": stats.spearmanr(sd, y)[0],
                # hybrid picks on this pool: which term dominates?
                "hyb_picks_mean_z_mu": zmu[h].mean(), "hyb_picks_mean_neg_z_sigma": (-zsd[h]).mean(),
                "hyb_picks_frac_score_from_sigma": float(np.mean(np.abs(zsd[h]) / (np.abs(zsd[h]) + np.abs(zmu[h])))),
                "hyb_overlap_with_uncertainty_top100": len(set(h) & set(u)),
                "hyb_overlap_with_greedy_top100": len(set(h) & set(g)),
                "greedy_overlap_with_uncertainty_top100": len(set(g) & set(u)),
                "hyb_score_min": s.min(),
                # counterfactual hit counts on the SAME saved pool (derived, labels used for evaluation only)
                "stable_in_greedy_top100": int(st[g].sum()), "stable_in_uncertainty_top100": int(st[u].sum()),
                "stable_in_hybrid_top100": int(st[h].sum()),
                "pool_stable_frac": float(st.mean()),
                "stable_frac_top1pct_sigma": float(st[sd >= np.quantile(sd, .99)].mean()),
                "stable_frac_bottom50pct_sigma": float(st[sd <= np.median(sd)].mean()),
            }
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(ANALYSIS / "acquisition_analysis.csv", index=False)

    summ = {}
    for pol in POLICIES:
        x = d[d.policy_pool == pol]
        summ[pol] = {c: [round(float(x[c].iloc[0]), 4), round(float(x[c].mean()), 4), round(float(x[c].iloc[-1]), 4)]
                     for c in ["corr_mu_sigma_spearman", "spearman_sigma_target", "sigma_skew", "z_sigma_max",
                               "z_mu_min", "hyb_picks_mean_z_mu", "hyb_picks_mean_neg_z_sigma",
                               "hyb_picks_frac_score_from_sigma", "hyb_overlap_with_uncertainty_top100",
                               "hyb_overlap_with_greedy_top100", "stable_frac_top1pct_sigma",
                               "stable_frac_bottom50pct_sigma", "pool_stable_frac"]}
    summ["_format"] = "[round 1, mean over rounds 1-18, round 18] on the policy's own saved pools"
    # conditional evidence: within a mu decile, does higher sigma mean less stable?
    cond = pd.read_csv(ANALYSIS / "uncertainty_conditional_on_mu.csv")
    c1 = cond[(cond.policy == "all") & (cond["round"] == 1)].pivot(index="mu_decile", columns="sigma_tercile",
                                                                   values="frac_stable")
    summ["round1_stable_frac_by_mu_decile_and_sigma_tercile"] = c1.round(3).to_dict()
    (ANALYSIS / "acquisition_summary.json").write_text(json.dumps(summ, indent=1))
    plots(d)
    print(json.dumps(summ, indent=1))


def plots(d):
    setup_matplotlib()
    # fig16: hybrid picks term decomposition per round
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=False)
    x = d[d.policy_pool == "hybrid"]
    ax = axes[0]
    ax.plot(x["round"], x.hyb_picks_mean_z_mu, color=COLOR["greedy"], marker="o", ms=3, label="mean z(μ)")
    ax.plot(x["round"], x.hyb_picks_mean_neg_z_sigma, color=COLOR["uncertainty"], marker="o", ms=3,
            label="mean −z(σ)")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set(xlabel="Round", ylabel="Contribution to hybrid score\n(selected 100, lower = preferred)",
           title="Hybrid picks: score decomposition", xticks=range(1, 19, 2))
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(x["round"], x.hyb_overlap_with_uncertainty_top100, color=COLOR["uncertainty"], marker="o", ms=3,
            label="∩ uncertainty top-100")
    ax.plot(x["round"], x.hyb_overlap_with_greedy_top100, color=COLOR["greedy"], marker="o", ms=3,
            label="∩ greedy top-100")
    ax.set(xlabel="Round", ylabel="Overlap of hybrid's 100 picks", ylim=(0, 100),
           title="Same pool: hybrid vs other rules", xticks=range(1, 19, 2))
    ax.legend(fontsize=8)
    savefig(fig, "fig16_hybrid_decomposition")

    # fig17: stable fraction of top-100 by each rule on the same pool (hybrid's pools)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for col, pol in [("stable_in_greedy_top100", "greedy"), ("stable_in_hybrid_top100", "hybrid"),
                     ("stable_in_uncertainty_top100", "uncertainty")]:
        ax.plot(x["round"], x[col], color=COLOR[pol], marker="o", ms=3, label=f"{LABEL[pol]} rule")
        direct_label(ax, 18, x[col].iloc[-1], pol)
    ax.plot(x["round"], 100 * x.pool_stable_frac, color=TEXT2, ls=":", lw=1, label="Pool base rate × 100")
    ax.set(xlabel="Round", ylabel="Stable materials in the rule's top-100",
           title="Each rule applied to the Hybrid run's saved pools (retrospective)", ylim=(0, 102),
           xlim=(0.5, 20.5), xticks=range(1, 19))
    ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1, 0.55))
    savefig(fig, "fig17_rules_on_same_pool")


if __name__ == "__main__":
    main()
