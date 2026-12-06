"""Stage 4: held-out surrogate quality per ensemble (pretrained + 4 policies x 18 rounds).

Input: analysis/data/heldout_predictions.npz (from modal_eval.py, CPU-only, read-only on saved checkpoints).
Evaluation sets:
  mp_test      MP chemical-split TEST (never used for training or checkpoint selection) -> independent
  mp_val       MP chemical-split VAL  (used for best-epoch selection)                    -> optimistic
  wbm_holdout  20,000 WBM materials never queried by any policy (fixed, rng 20261203)    -> independent
Also reports the training-time best_mp_val_mae (selection-biased; NOT a test metric).

Outputs: analysis/heldout_metrics.csv, figures fig18-fig19.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (ANALYSIS, COLOR, LABEL, POLICIES, READ_FILES, TEXT2, THRESH, direct_label,
                                     oracle, savefig, setup_matplotlib, training_metrics)

NPZ = ANALYSIS / "data" / "heldout_predictions.npz"


def metrics(pred, y):
    mu, sd = pred.mean(0), pred.std(0)          # population std over 5 members (matches production)
    e = mu - y
    ss_res, ss_tot = float((e ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    stable, pstable = y <= THRESH, mu <= THRESH
    tp = int((stable & pstable).sum())
    order = np.argsort(mu, kind="stable")
    return {
        "n": len(y), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
        "r2": 1 - ss_res / ss_tot, "bias": float(e.mean()),
        "pearson": float(np.corrcoef(mu, y)[0, 1]), "spearman": float(stats.spearmanr(mu, y)[0]),
        "precision_stable": tp / max(int(pstable.sum()), 1), "recall_stable": tp / max(int(stable.sum()), 1),
        "precision_top1pct": float(stable[order[: len(y) // 100]].mean()), "base_rate_stable": float(stable.mean()),
        "sigma_mean": float(sd.mean()), "spearman_sigma_abs_err": float(stats.spearmanr(sd, np.abs(e))[0]),
        "coverage_2sigma": float((np.abs(e) <= 2 * sd).mean()),
        "rms_z": float(np.sqrt(np.mean((e / np.maximum(sd, 1e-8)) ** 2))),
    }


def main():
    READ_FILES.add(str(NPZ))
    z = np.load(NPZ)
    keys = [str(k) for k in z["keys"]]
    lab = oracle()
    y_wbm = lab.loc[[str(i) for i in z["wbm_holdout_ids"]]].to_numpy()
    sets = {"mp_test": z["mp_test_target"], "mp_val": z["mp_val_target"], "wbm_holdout": y_wbm}
    rows = []
    for i, k in enumerate(keys):
        pol, r = k.rsplit("_r", 1)
        r = int(r)
        tm = None
        if pol != "pretrained":
            tm = float(np.mean([m["best_mp_val_mae"] for m in training_metrics(pol, r)]))
        for s, y in sets.items():
            rows.append({"policy": pol, "round": r, "eval_set": s, **metrics(z[s][i].astype(np.float64), y),
                         "train_log_best_mp_val_mae_mean (selection-biased)": tm})
    d = pd.DataFrame(rows)
    # pretrained row duplicated as round 0 of every policy for plotting convenience
    d.to_csv(ANALYSIS / "heldout_metrics.csv", index=False)
    plots(d)
    show = d[(d["round"].isin([0, 1, 18]))][["policy", "round", "eval_set", "mae", "rmse", "r2", "spearman",
                                              "precision_top1pct", "spearman_sigma_abs_err", "coverage_2sigma"]]
    with pd.option_context("display.width", 200):
        print(show.round(4).to_string())


def plots(d):
    setup_matplotlib()
    pre = d[d.policy == "pretrained"].set_index("eval_set")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    for ax, (s, title, col) in zip(axes, [("mp_test", "MP test (independent)", "mae"),
                                          ("wbm_holdout", "WBM hold-out, 20k never queried", "mae"),
                                          ("wbm_holdout", "WBM hold-out: Spearman ρ", "spearman")]):
        ax.axhline(pre.loc[s, col], color=TEXT2, ls=":", lw=1, label="Pretrained (round 0)")
        for pol in POLICIES:
            x = d[(d.policy == pol) & (d.eval_set == s)]
            ax.plot(x["round"], x[col], color=COLOR[pol], marker="o", ms=2.5, lw=1.5, label=LABEL[pol])
        ax.set(xlabel="Ensemble after round", title=title, xticks=range(0, 19, 3),
               ylabel="MAE (eV/atom)" if col == "mae" else "Spearman ρ")
    axes[0].legend(fontsize=7)
    fig.suptitle("Surrogate quality on held-out data, by acquisition policy", fontsize=10)
    fig.tight_layout()
    savefig(fig, "fig18_heldout_quality")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for pol in POLICIES:
        x = d[(d.policy == pol) & (d.eval_set == "wbm_holdout")]
        ax.plot(x["round"], x.coverage_2sigma, color=COLOR[pol], marker="o", ms=3, label=LABEL[pol])
        direct_label(ax, 18, x.coverage_2sigma.iloc[-1], pol)
    ax.axhline(0.954, color=TEXT2, ls="--", lw=1, label="Nominal Gaussian 95.4%")
    ax.axhline(pre.loc["wbm_holdout", "coverage_2sigma"], color=TEXT2, ls=":", lw=1, label="Pretrained")
    ax.set(xlabel="Ensemble after round", ylabel="Fraction of |error| ≤ 2σ", ylim=(0, 1),
           title="Ensemble σ calibration on the WBM hold-out", xlim=(-0.5, 20.5), xticks=range(0, 19, 3))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1, 0.35))
    savefig(fig, "fig19_heldout_calibration")


if __name__ == "__main__":
    main()
