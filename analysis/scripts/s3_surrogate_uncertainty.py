"""Stage 3: surrogate quality and uncertainty informativeness.

Three evaluation sets, never mixed:
  A. Queried materials   - prediction made at selection time vs the label revealed
                           afterwards. Genuine out-of-sample, but selection-biased.
  B. Full remaining pool - RETROSPECTIVE evaluation only: the saved pool predictions
                           of every round scored against stored oracle labels that no
                           policy ever saw. (Approved by the user, evaluation only.)
  C. Held-out sets       - see s4_heldout.py (MP test/val, fixed WBM hold-out).

Outputs: analysis/surrogate_pool_metrics.csv, analysis/surrogate_queried_metrics.csv,
         analysis/uncertainty_analysis.csv, figures fig06-fig10.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (ANALYSIS, COLOR, LABEL, N_ROUNDS, POLICIES, TEXT2, THRESH, direct_label,
                                     oracle, pool_predictions, savefig, setup_matplotlib, wbm_meta)

N_BINS = 10


def reg_metrics(y, mu):
    e = mu - y
    ss_res, ss_tot = np.sum(e ** 2), np.sum((y - y.mean()) ** 2)
    return {"n": len(y), "mae": np.mean(np.abs(e)), "rmse": np.sqrt(np.mean(e ** 2)), "r2": 1 - ss_res / ss_tot,
            "bias": e.mean(), "pearson": stats.pearsonr(mu, y)[0], "spearman": stats.spearmanr(mu, y)[0]}


def cls_metrics(y, mu, k=100):
    stable, pred = y <= THRESH, mu <= THRESH
    tp = np.sum(stable & pred)
    prec = tp / max(pred.sum(), 1)
    rec = tp / max(stable.sum(), 1)
    top = np.argsort(mu, kind="stable")[:k]
    return {"precision_at_0.1": prec, "recall_at_0.1": rec, "f1_at_0.1": 2 * prec * rec / max(prec + rec, 1e-12),
            "precision_top100": stable[top].mean(), "base_rate": stable.mean(),
            "enrichment_top100": stable[top].mean() / stable.mean()}


def main():
    lab = oracle()
    meta = wbm_meta()
    n_el = meta.formula.str.findall(r"[A-Z][a-z]?").apply(lambda x: len(set(x)))
    relax = meta.site_stats_fingerprint_init_final_norm_diff
    elements = meta.formula.str.findall(r"[A-Z][a-z]?").apply(lambda x: sorted(set(x)))
    el_freq = elements.explode().value_counts()
    rarity = elements.apply(lambda els: min(el_freq[e] for e in els))          # count of rarest element in WBM pool
    fblock = set("La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Ac Th Pa U Np Pu".split())
    has_f = elements.apply(lambda els: any(e in fblock for e in els))

    pool_rows, unc_rows, cond_rows = [], [], []
    keep = {}
    for pol in POLICIES:
        for r in range(1, N_ROUNDS + 1):
            if pol != "greedy" and r == 1:          # identical to greedy round 1 (same pretrained pool)
                continue
            p = pool_predictions(pol, r)
            y = lab.loc[p.material_id].to_numpy()
            mu, sd = p.predicted_e_above_hull.to_numpy().astype(float), p.uncertainty.to_numpy().astype(float)
            ens = "pretrained" if r == 1 else f"{pol}_r{r - 1:02d}"
            row = {"policy": "all" if r == 1 else pol, "round": r, "ensemble": ens,
                   **reg_metrics(y, mu), **cls_metrics(y, mu)}
            ae = np.abs(mu - y)
            row["spearman_sigma_abs_err"] = stats.spearmanr(sd, ae)[0]
            row["spearman_sigma_target"] = stats.spearmanr(sd, y)[0]
            row["spearman_sigma_mu"] = stats.spearmanr(sd, mu)[0]
            row["frac_within_1sigma"] = np.mean(ae <= sd)
            row["frac_within_2sigma"] = np.mean(ae <= 2 * sd)
            row["sigma_mean"] = sd.mean()
            row["rms_z"] = np.sqrt(np.mean(((mu - y) / sd) ** 2))
            pool_rows.append(row)
            # uncertainty deciles
            q = pd.qcut(sd, N_BINS, labels=False, duplicates="drop")
            for b in range(N_BINS):
                m = q == b
                unc_rows.append({"policy": row["policy"], "round": r, "sigma_decile": b + 1, "n": int(m.sum()),
                                 "sigma_mean": sd[m].mean(), "rmse": np.sqrt(np.mean((mu[m] - y[m]) ** 2)),
                                 "mae": ae[m].mean(), "frac_stable": np.mean(y[m] <= THRESH),
                                 "target_mean": y[m].mean(), "pred_mean": mu[m].mean(),
                                 "frac_within_1sigma": np.mean(ae[m] <= sd[m]),
                                 "frac_within_2sigma": np.mean(ae[m] <= 2 * sd[m]),
                                 "n_elements_mean": n_el.loc[p.material_id[m]].mean(),
                                 "frac_f_block": has_f.loc[p.material_id[m]].mean(),
                                 "relaxation_fp_diff_median": relax.loc[p.material_id[m]].median(),
                                 "rarest_element_count_median": rarity.loc[p.material_id[m]].median()})
            # is sigma informative beyond mu? stable fraction vs sigma tercile within mu deciles
            if r in (1, 10, 18):
                qm = pd.qcut(mu, N_BINS, labels=False, duplicates="drop")
                for b in range(N_BINS):
                    mm = qm == b
                    st = pd.qcut(sd[mm], 3, labels=["low", "mid", "high"])
                    for t in ["low", "mid", "high"]:
                        k = np.asarray(st == t)
                        cond_rows.append({"policy": row["policy"], "round": r, "mu_decile": b + 1, "sigma_tercile": t,
                                          "n": int(k.sum()), "frac_stable": np.mean(y[mm][k] <= THRESH),
                                          "mae": ae[mm][k].mean()})
            if (pol == "greedy" and r == 1) or r == 18:
                keep[row["policy"], r] = (y, mu, sd, p.material_id.to_numpy())
            print(pol, r, f"MAE {row['mae']:.4f} rho {row['spearman']:.3f} sig~|err| {row['spearman_sigma_abs_err']:.3f}",
                  flush=True)

    pool = pd.DataFrame(pool_rows)
    pool.to_csv(ANALYSIS / "surrogate_pool_metrics.csv", index=False)
    unc = pd.DataFrame(unc_rows)
    unc.to_csv(ANALYSIS / "uncertainty_analysis.csv", index=False)
    pd.DataFrame(cond_rows).to_csv(ANALYSIS / "uncertainty_conditional_on_mu.csv", index=False)

    # queried-material metrics (selection-biased)
    traj = pd.read_csv(ANALYSIS / "trajectories.csv")
    qrows = []
    for (pol, r), g in traj.groupby(["policy", "round"]):
        y, mu, sd = g.oracle_target.to_numpy(), g.pred_mean.to_numpy(), g.pred_std.to_numpy()
        m = reg_metrics(y, mu)
        m.update(policy=pol, round=r, spearman_sigma_abs_err=stats.spearmanr(sd, np.abs(mu - y))[0],
                 frac_within_2sigma=np.mean(np.abs(mu - y) <= 2 * sd))
        qrows.append(m)
    for pol, g in traj.groupby("policy"):
        m = reg_metrics(g.oracle_target.to_numpy(), g.pred_mean.to_numpy())
        m.update(policy=pol, round="all")
        qrows.append(m)
    qd = pd.DataFrame(qrows)
    qd.to_csv(ANALYSIS / "surrogate_queried_metrics.csv", index=False)

    figures(pool, unc, qd, keep)


def figures(pool, unc, qd, keep):
    setup_matplotlib()
    r1 = pool[pool["round"] == 1].iloc[0]

    # fig06 pool-wide MAE / Spearman per round per policy
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for metric, ax, lab_ in [("mae", axes[0], "MAE on remaining pool (eV/atom)"),
                             ("spearman", axes[1], "Spearman ρ (prediction vs label)")]:
        for pol in POLICIES:
            d = pool[(pool.policy == pol)]
            xs = [1] + d["round"].tolist()
            ys = [r1[metric]] + d[metric].tolist()
            ax.plot(xs, ys, color=COLOR[pol], marker="o", ms=2.5, label=LABEL[pol])
            direct_label(ax, xs[-1], ys[-1], pol)
        ax.set(xlabel="Round (ensemble trained through round − 1)", ylabel=lab_, xlim=(0.5, 20.5),
               xticks=[1, 5, 10, 15, 18])
    axes[0].legend(fontsize=7)
    fig.suptitle("Surrogate quality on the full remaining WBM pool (retrospective; labels never seen by policies)",
                 fontsize=9)
    savefig(fig, "fig06_surrogate_pool_by_round")

    # fig07 parity + residual histograms (pretrained, and greedy/random round 18 pool)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, key, title in [(axes[0], ("all", 1), "Pretrained ensemble (round 1 pool)"),
                           (axes[1], ("greedy", 18), "Greedy ensemble r17 (round 18 pool)"),
                           (axes[2], ("random", 18), "Random ensemble r17 (round 18 pool)")]:
        y, mu, sd, _ = keep[key]
        h = ax.hexbin(y, mu, gridsize=70, bins="log", cmap="Blues", mincnt=1, extent=(-1.5, 3, -1.5, 3))
        ax.plot([-1.5, 3], [-1.5, 3], color=TEXT2, lw=0.8, ls="--")
        ax.axvline(THRESH, color=TEXT2, lw=0.6, ls=":")
        ax.axhline(THRESH, color=TEXT2, lw=0.6, ls=":")
        m = reg_metrics(y, mu)
        ax.set(title=title, xlabel="Oracle E$_{hull}$ (eV/atom)", ylabel="Ensemble mean (eV/atom)",
               xlim=(-1.5, 3), ylim=(-1.5, 3))
        ax.text(0.03, 0.97, f"MAE {m['mae']:.3f}\nR² {m['r2']:.2f}\nρ {m['spearman']:.2f}", transform=ax.transAxes,
                va="top", fontsize=7.5)
    fig.colorbar(h, ax=axes, shrink=0.8, label="count (log)")
    savefig(fig, "fig07_parity_pool")

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bins = np.linspace(-1, 1, 81)
    for key, pol, lab_ in [(("all", 1), "random", None)]:
        pass
    y, mu, _, _ = keep[("all", 1)]
    ax.hist(mu - y, bins=bins, histtype="step", color=TEXT2, lw=1.5, density=True, label="Pretrained (round 1 pool)")
    for pol in POLICIES:
        y, mu, _, _ = keep[(pol, 18)]
        ax.hist(mu - y, bins=bins, histtype="step", color=COLOR[pol], lw=1.3, density=True,
                label=f"{LABEL[pol]} r17 ensemble")
    ax.set(xlabel="Residual: prediction − oracle (eV/atom)", ylabel="Density", title="Residual distribution on the pool")
    ax.legend(fontsize=7)
    savefig(fig, "fig08_residuals_pool")

    # fig09 uncertainty: error and stable fraction by sigma decile (pretrained + r18)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    sets = [("all", 1, "Pretrained", TEXT2)] + [(p, 18, LABEL[p] + " r17", COLOR[p]) for p in POLICIES]
    for pol, r, lab_, c in sets:
        d = unc[(unc.policy == pol) & (unc["round"] == r)]
        axes[0].plot(d.sigma_mean, d.rmse, color=c, marker="o", ms=3, label=lab_)
        axes[1].plot(d.sigma_decile, d.frac_stable, color=c, marker="o", ms=3, label=lab_)
        axes[2].plot(d.sigma_decile, d.frac_within_2sigma, color=c, marker="o", ms=3, label=lab_)
    lim = max(unc.sigma_mean.max(), 0.2)
    axes[0].plot([0, lim], [0, lim], color=TEXT2, ls="--", lw=0.8, label="RMSE = σ (calibrated)")
    axes[0].plot([0, lim], [0, 2 * lim], color=TEXT2, ls=":", lw=0.8, label="RMSE = 2σ")
    axes[0].set(xlabel="Mean ensemble σ in decile (eV/atom)", ylabel="RMSE in decile (eV/atom)",
                title="Reliability: error vs predicted σ")
    axes[1].set(xlabel="σ decile (1 = most confident)", ylabel="Fraction stable (≤ 0.1 eV/atom)",
                title="Stability by uncertainty decile", xticks=range(1, 11))
    axes[2].axhline(0.954, color=TEXT2, ls="--", lw=0.8)
    axes[2].set(xlabel="σ decile", ylabel="Fraction |error| ≤ 2σ", title="Coverage (Gaussian 2σ = 95.4%)",
                xticks=range(1, 11), ylim=(0, 1))
    axes[0].legend(fontsize=6.5)
    for ax in axes[1:]:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    savefig(fig, "fig09_uncertainty_reliability")

    # fig10 queried-material MAE per round (selection-biased) per policy
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for pol in POLICIES:
        d = qd[(qd.policy == pol) & (qd["round"] != "all")].copy()
        d["round"] = d["round"].astype(int)
        d = d.sort_values("round")
        ax.plot(d["round"], d.mae, color=COLOR[pol], marker="o", ms=3, label=LABEL[pol])
        direct_label(ax, 18, d.mae.iloc[-1], pol)
    ax.set(xlabel="Round", ylabel="MAE on the 100 acquired materials (eV/atom)", xlim=(0.5, 20.5),
           title="Prediction error on acquired materials (selection-biased)", xticks=[1, 5, 10, 15, 18])
    ax.legend(fontsize=7)
    savefig(fig, "fig10_queried_mae")


if __name__ == "__main__":
    main()
