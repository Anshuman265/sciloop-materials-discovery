"""Stage 2: discovery performance (measured from revealed oracle labels).

Outputs: analysis/round_metrics.csv (discovery columns), figures fig01-fig05.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (ANALYSIS, COLOR, K, LABEL, N_ROUNDS, POLICIES, TEXT2, THRESH, THRESHOLDS,
                                     direct_label, oracle, savefig, seed_ids, setup_matplotlib)


def base_rate():
    lab = oracle().drop(list(seed_ids()))
    return float((lab <= THRESH).mean()), {t: float((lab <= t).mean()) for t in THRESHOLDS}, len(lab)


def round_metrics(traj):
    rows = []
    for pol in POLICIES:
        t = traj[traj.policy == pol]
        best = np.inf
        cum = {th: 0 for th in THRESHOLDS}
        for r in range(1, N_ROUNDS + 1):
            y = t[t["round"] == r].oracle_target.to_numpy()
            mu = t[t["round"] == r].pred_mean.to_numpy()
            best = min(best, y.min())
            row = {"policy": pol, "round": r, "acquired_cum": r * K, "oracle_evals_incl_seed": 200 + r * K,
                   "hits": int((y <= THRESH).sum()), "hit_rate": float((y <= THRESH).mean()),
                   "target_mean": y.mean(), "target_median": np.median(y), "target_std": y.std(ddof=1),
                   "target_q05": np.quantile(y, .05), "target_q25": np.quantile(y, .25),
                   "target_q75": np.quantile(y, .75), "target_q95": np.quantile(y, .95),
                   "target_min": y.min(), "target_max": y.max(), "best_so_far": best,
                   "sel_pred_mean": mu.mean(), "sel_pred_std_mean": t[t["round"] == r].pred_std.mean()}
            for th in THRESHOLDS:
                n = int((y <= th).sum())
                cum[th] += n
                row[f"n_le_{th:g}"] = n
                row[f"cum_le_{th:g}"] = cum[th]
            rows.append(row)
    d = pd.DataFrame(rows)
    d["cum_hits"] = d.groupby("policy").hits.cumsum()
    return d


def plots(rm, p0):
    setup_matplotlib()
    x = np.arange(1, N_ROUNDS + 1) * K

    # fig01 cumulative stable discoveries vs oracle evaluations
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    exp = p0 * x
    band = 1.96 * np.sqrt(x * p0 * (1 - p0))
    ax.fill_between(x, exp - band, exp + band, color="#cccccc", alpha=0.5, lw=0, label="Random expectation (95%)")
    ax.plot(x, x, color=TEXT2, lw=1, ls="--", label="Every query a hit")
    for pol in POLICIES:
        y = rm[rm.policy == pol].cum_hits.to_numpy()
        ax.plot(x, y, color=COLOR[pol], marker="o", ms=3, label=LABEL[pol])
        direct_label(ax, x[-1], y[-1], pol)
    ax.set(xlabel="Oracle evaluations acquired (excluding 200 shared seeds)",
           ylabel=f"Cumulative stable discoveries (E$_{{hull}}$ ≤ {THRESH} eV/atom)",
           title="Cumulative stable discoveries", xlim=(0, 1980), ylim=(0, 1850))
    ax.legend(loc="upper left", fontsize=8)
    savefig(fig, "fig01_cumulative_discoveries")

    # fig02 per-round hit rate
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.axhline(p0, color=TEXT2, lw=1, ls=":", label=f"Pool base rate ({p0:.1%})")
    for pol in POLICIES:
        y = rm[rm.policy == pol].hit_rate.to_numpy()
        ax.plot(range(1, 19), y, color=COLOR[pol], marker="o", ms=3, label=LABEL[pol])
        direct_label(ax, 18, y[-1], pol)
    ax.set(xlabel="Round", ylabel="Stable discovery rate per round", title="Stable discovery rate per round",
           ylim=(0, 1.02), xlim=(0.5, 19.8), xticks=range(1, 19))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(loc="center right", fontsize=8, bbox_to_anchor=(1.0, 0.62))
    savefig(fig, "fig02_hit_rate_per_round")

    # fig03 target distribution per round (small multiples, shared axes)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True, sharey=True)
    for ax, pol in zip(axes.flat, POLICIES):
        d = rm[rm.policy == pol]
        ax.fill_between(d["round"], d.target_q05, d.target_q95, color=COLOR[pol], alpha=0.18, lw=0, label="5–95%")
        ax.fill_between(d["round"], d.target_q25, d.target_q75, color=COLOR[pol], alpha=0.40, lw=0, label="IQR")
        ax.plot(d["round"], d.target_median, color=COLOR[pol], label="Median")
        ax.plot(d["round"], d.target_mean, color=COLOR[pol], ls="--", lw=1.2, label="Mean")
        ax.axhline(THRESH, color=TEXT2, lw=0.8, ls=":")
        ax.set_title(LABEL[pol])
    for ax in axes[1]:
        ax.set_xlabel("Round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Revealed E$_{hull}$ (eV/atom)")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Oracle target of acquired materials per round (dotted: 0.1 eV/atom)", fontsize=10)
    savefig(fig, "fig03_target_distribution_per_round")

    # fig04 best target vs evaluations
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for pol in POLICIES:
        y = rm[rm.policy == pol].best_so_far.to_numpy()
        ax.step(x, y, where="post", color=COLOR[pol], label=LABEL[pol])
        direct_label(ax, x[-1], y[-1], pol)
    ax.set(xlabel="Oracle evaluations acquired", ylabel="Lowest E$_{hull}$ found so far (eV/atom)",
           title="Best (lowest) target discovered", xlim=(0, 1980))
    ax.legend(fontsize=8)
    savefig(fig, "fig04_best_target")

    # fig05 counts at multiple thresholds (end of campaign)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    last = rm[rm["round"] == N_ROUNDS].set_index("policy")
    w = 0.2
    for i, pol in enumerate(POLICIES):
        vals = [last.loc[pol, f"cum_le_{th:g}"] for th in THRESHOLDS]
        bars = ax.bar(np.arange(len(THRESHOLDS)) + (i - 1.5) * w, vals, width=w * 0.92, color=COLOR[pol],
                      label=LABEL[pol])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=6.5, color=TEXT2)
    ax.set_xticks(range(len(THRESHOLDS)), [f"≤ {t:g}" for t in THRESHOLDS])
    ax.set(xlabel="Threshold on E$_{hull}$ (eV/atom)", ylabel="Materials found (of 1,800 acquired)",
           title="Discoveries at multiple stability thresholds")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    savefig(fig, "fig05_threshold_counts")


def main():
    traj = pd.read_csv(ANALYSIS / "trajectories.csv")
    p0, p_th, n_pool = base_rate()
    rm = round_metrics(traj)
    rm.to_csv(ANALYSIS / "round_metrics_discovery.csv", index=False)
    plots(rm, p0)
    print("pool base rate (excl. seed)", round(p0, 4), {k: round(v, 4) for k, v in p_th.items()}, n_pool)
    print(rm[rm["round"] == 18][["policy", "cum_hits"] + [f"cum_le_{t:g}" for t in THRESHOLDS] + ["best_so_far"]])


if __name__ == "__main__":
    main()
