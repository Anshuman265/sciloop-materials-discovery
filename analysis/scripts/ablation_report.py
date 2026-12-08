"""Multi-seed architecture ablation -> summary CSV, LaTeX table, figure (CPU only).

    python analysis/scripts/ablation_report.py

Reads analysis/ablation_arch_seeds/<arm>_s<seed>/result.json (and ensemble_metrics.json if present).
Writes analysis/ablation_arch_seeds/summary.csv, per_seed.csv, paired_tests.csv,
report/ablation_table.tex and report/figures/ablation_seeds.{pdf,png}.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "analysis" / "ablation_arch_seeds"
REPORT = ROOT / "report"
ARMS = ["T", "T0", "M"]
SEEDS = [42, 123, 456, 789, 2026]
NAME = {"T": "Transformer (2 layers)", "T0": "Transformer, no attention", "M": "Mean-pool MLP"}
SHORT = {"T": "Transformer", "T0": "No attention", "M": "Mean-pool MLP"}
COLOR = {"T": "#257de0", "T0": "#f47230", "M": "#00b894"}       # validated dataviz slots 1-3
METRICS = [  # (column, label, higher_is_better, fmt)
    ("mp_mae", "MP-test MAE", False, "{:.4f}"),
    ("mp_r2", "MP-test $R^2$", True, "{:.3f}"),
    ("wbm_mae", "WBM MAE", False, "{:.3f}"),
    ("wbm_spearman", "WBM Spearman", True, "{:.3f}"),
    ("wbm_p100", "WBM top-100 prec.", True, "{:.3f}"),
    ("wbm_p500", "WBM top-500 prec.", True, "{:.3f}"),
    ("wbm_p1800", "WBM top-1800 prec.", True, "{:.3f}"),
    ("epochs", "Best epoch", None, "{:.1f}"),
]


def load():
    rows = []
    for arm, seed in itertools.product(ARMS, SEEDS):
        f = D / f"{arm}_s{seed}" / "result.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        w = r["wbm_pool"]
        rows.append({"arm": arm, "seed": seed, "n_params": r["n_params"],
                     "mp_mae": r["mp_test"]["MAE"], "mp_rmse": r["mp_test"]["RMSE"], "mp_r2": r["mp_test"]["R2"],
                     "wbm_mae": w["MAE"], "wbm_r2": w["R2"], "wbm_spearman": w["spearman"],
                     "wbm_p100": w["precision_top100"], "wbm_p500": w["precision_top500"],
                     "wbm_p1800": w["precision_top1800"], "epochs": r["train"]["best_epoch"] + 1,
                     "epochs_run": r["train"]["epochs_run"], "minutes": r["seconds_total"] / 60,
                     "wbm_n": w["n"], "base_rate": w["base_rate"]})
    return pd.DataFrame(rows)


def paired(df, a, b, col):
    x = df[df.arm == a].set_index("seed")[col]
    y = df[df.arm == b].set_index("seed")[col]
    s = sorted(set(x.index) & set(y.index))
    d = (x.loc[s] - y.loc[s]).to_numpy()
    n = len(d)
    if n < 2:
        return None
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    p_t = stats.ttest_rel(x.loc[s], y.loc[s]).pvalue if se > 0 else 0.0
    # exact sign-flip permutation test (two-sided)
    obs = abs(d.mean())
    flips = [abs((d * np.array(sg)).mean()) for sg in itertools.product([1, -1], repeat=n)]
    p_perm = float(np.mean([f >= obs - 1e-15 for f in flips]))
    return {"a": a, "b": b, "metric": col, "n": n, "mean_diff": m, "ci_lo": m - t * se, "ci_hi": m + t * se,
            "p_paired_t": float(p_t), "p_signflip": p_perm, "a_better_all_seeds": None}


def main():
    df = load()
    if df.empty:
        raise SystemExit("no results yet")
    df.sort_values(["arm", "seed"]).to_csv(D / "per_seed.csv", index=False)
    summ = df.groupby("arm").agg(["mean", "std"]).drop(columns=["seed"], level=0)
    summ.to_csv(D / "summary.csv")
    tests = []
    for a, b in [("T", "M"), ("T", "T0"), ("T0", "M")]:
        for col, _, hib, _ in METRICS[:-1]:
            r = paired(df, a, b, col)
            if r:
                da = df[df.arm == a].set_index("seed")[col]
                db = df[df.arm == b].set_index("seed")[col]
                s = sorted(set(da.index) & set(db.index))
                r["a_better_all_seeds"] = bool(all((da.loc[s] > db.loc[s]) if hib else (da.loc[s] < db.loc[s])))
                tests.append(r)
    pd.DataFrame(tests).to_csv(D / "paired_tests.csv", index=False)

    # ---- LaTeX table: mean ± sd over seeds
    counts = df.groupby("arm").seed.count()
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Architecture ablation, mean $\pm$ s.d.\ over seeds (n per arm in brackets). MP-test: "
             r"chemical-system test split (32{,}232). WBM: all 215{,}288 non-seed pool materials, scored "
             r"retrospectively against stored labels (base rate 53.7\%). Top-$k$ precision: fraction of the "
             r"$k$ lowest-predicted candidates with $\Ehull \le 0.1$.}",
             r"\label{tab:ablation}",
             r"\begin{tabular}{l" + "c" * len(ARMS) + "}", r"\toprule",
             "Metric & " + " & ".join(f"{SHORT[a]} [{counts.get(a, 0)}]" for a in ARMS) + r"\\",
             r"\midrule",
             "Parameters & " + " & ".join(f"{int(df[df.arm == a].n_params.iloc[0]):,}".replace(",", "{,}")
                                          if (df.arm == a).any() else "--" for a in ARMS) + r"\\"]
    for col, lab, hib, fmt in METRICS:
        cells = []
        means = {a: df[df.arm == a][col].mean() for a in ARMS if (df.arm == a).any()}
        best = None if hib is None or not means else (max if hib else min)(means, key=means.get)
        for a in ARMS:
            v = df[df.arm == a][col]
            if v.empty:
                cells.append("--")
                continue
            s = fmt.format(v.mean()) + (r" $\pm$ " + fmt.format(v.std(ddof=1)) if len(v) > 1 else "")
            cells.append(r"\textbf{" + s + "}" if a == best else s)
        lines.append(f"{lab} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (REPORT / "ablation_table.tex").write_text("\n".join(lines) + "\n")

    # ---- figure: per-seed dots for three key metrics
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    panels = [("mp_mae", "MP-test MAE (eV/atom)\nlower is better"),
              ("wbm_spearman", "WBM pool Spearman ρ\nhigher is better"),
              ("wbm_p500", "WBM top-500 precision\nhigher is better")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    rng = np.random.default_rng(0)
    for ax, (col, title) in zip(axes, panels):
        for i, a in enumerate(ARMS):
            v = df[df.arm == a][col].to_numpy()
            if len(v) == 0:
                continue
            x = i + rng.uniform(-0.12, 0.12, len(v))
            ax.scatter(x, v, s=34, color=COLOR[a], edgecolor="white", linewidth=1.0, zorder=3)
            ax.hlines(v.mean(), i - 0.3, i + 0.3, color="#191919", lw=2, zorder=4)
        ax.set_xticks(range(len(ARMS)), [SHORT[a].replace(" ", "\n", 1) for a in ARMS])
        ax.set_title(title, fontsize=9, color="#191919")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    out = REPORT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ablation_seeds.{ext}", dpi=220, bbox_inches="tight")
    print(df.groupby("arm")[[c for c, *_ in METRICS] + ["minutes"]].agg(["mean", "std"]).round(4).T)
    print(pd.DataFrame(tests).round(5).to_string())


if __name__ == "__main__":
    main()
