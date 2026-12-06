"""Final consolidated figures for the SciLoop write-up (campaign setting only; Stage A is not mixed in).

    python analysis_llm/scripts/final_astra_behavior.py   # first: writes analysis_llm/final/*.csv
    python analysis_llm/scripts/final_figures.py          # -> analysis_llm/final/figures/

Inputs are existing analysis outputs only (no campaign file is written):
  analysis_llm/llm_astra_s0/{comparison_by_B,diversity_first5,extremes_first5}.csv   (all 8 arms, B <= 700)
  analysis_llm/{.,llm_carbon_s0,llm_fable_s0,llm_astra_s0}/{hypotheses,cost}.csv
  analysis_llm/final/{astra_composition_groups,forecast_calibration_picklevel}.csv
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import GRID, TEXT, TEXT2, setup_matplotlib  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
A = PROJECT / "analysis_llm"
FIN = A / "final"
FIG = FIN / "figures"
# controller -> (label, colour, marker); categorical slots 1-5 of the dataviz reference palette, fixed order,
# validated (light): all checks pass; contrast WARN -> every series is also direct-labelled / marker-coded.
ARM = {"greedy": ("Greedy", "#257de0", "o"), "llm_astra_s0": ("Astra", "#f47230", "D"),
       "llm_carbon_s0": ("Carbon", "#00b894", "s"), "llm_fable_s0": ("Fable", "#f2a600", "P"),
       "llm_s0": ("Qwen", "#ee7fac", "v")}
LLM = ["llm_astra_s0", "llm_carbon_s0", "llm_fable_s0", "llm_s0"]
WEAK = {"random": ("Random", ":"), "hybrid": ("Hybrid", "-."), "uncertainty": ("Uncertainty", "--")}
HYP = {"llm_s0": A / "hypotheses.csv", "llm_carbon_s0": A / "llm_carbon_s0/hypotheses.csv",
       "llm_fable_s0": A / "llm_fable_s0/hypotheses.csv", "llm_astra_s0": A / "llm_astra_s0/hypotheses.csv"}
COST = {"llm_s0": A / "cost.csv", "llm_carbon_s0": A / "llm_carbon_s0/cost.csv",
        "llm_fable_s0": A / "llm_fable_s0/cost.csv", "llm_astra_s0": A / "llm_astra_s0/cost.csv"}
NOTE = "Single trajectory per controller; hit = oracle E_hull ≤ 0.1 eV/atom (stored WBM DFT labels)."


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("figure:", name)


def foot(fig, text=NOTE, y=-0.02):
    fig.text(0.01, y, text, fontsize=7, color=TEXT2, ha="left", va="top")


def label_ends(ax, items, x, min_gap):
    """items: [(y, text)] direct labels at x, de-collided downward."""
    last = None
    for y, t in sorted(items, reverse=True):
        yy = y if last is None else min(y, last - min_gap)
        ax.annotate(t, (x, yy), xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=TEXT, va="center")
        last = yy


def fig1_cumulative(c):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    B0 = [200]
    ends = []
    for p, (lab, ls) in WEAK.items():
        s = c[c.policy == p].sort_values("B")
        a.plot(B0 + s.B.tolist(), [0] + s.cum_hits.tolist(), color="#9c9c9c", ls=ls, lw=1.4)
        ends.append((s.cum_hits.iloc[-1], f"{lab} {s.cum_hits.iloc[-1]}"))
    strong = []
    for p in ["greedy"] + LLM:
        lab, col, mk = ARM[p]
        s = c[c.policy == p].sort_values("B")
        a.plot(B0 + s.B.tolist(), [0] + s.cum_hits.tolist(), color=col, marker=mk, ms=4, lw=1.8 if p != "llm_astra_s0" else 2.4)
        strong.append((s.cum_hits.iloc[-1], f"{lab} {s.cum_hits.iloc[-1]}"))
    label_ends(a, ends, 700, 28)
    label_ends(a, strong, 700, 24)
    a.set_xlim(190, 860)
    a.set_xticks(range(200, 701, 100))
    a.set_xlabel("Oracle evaluations B (incl. 200 shared seeds)")
    a.set_ylabel("Cumulative hits (E_hull ≤ 0.1 eV/atom)")
    a.set_title("a  Cumulative discoveries, all controllers", loc="left")
    # panel b: difference from greedy
    b.axhline(0, color=ARM["greedy"][1], lw=1.6)
    b.annotate("Greedy = 0 (reference)", (210, 0), xytext=(0, 5), textcoords="offset points", fontsize=7.5, va="bottom")
    items = []
    for p in LLM:
        lab, col, mk = ARM[p]
        s = c[c.policy == p].sort_values("B")
        b.plot(B0 + s.B.tolist(), [0] + s.cum_hits_minus_greedy.tolist(), color=col, marker=mk, ms=4.5,
               lw=2.4 if p == "llm_astra_s0" else 1.6)
        v = int(s.cum_hits_minus_greedy.iloc[-1])
        items.append((v, f"{lab} {v:+d}"))
    label_ends(b, items, 700, 1.6)
    b.set_xlim(190, 800)
    b.set_xticks(range(200, 701, 100))
    b.set_ylim(-18, 10)
    b.set_xlabel("Oracle evaluations B")
    b.set_ylabel("Cumulative hits minus Greedy")
    b.set_title("b  LLM controllers relative to Greedy", loc="left")
    fig.tight_layout()
    foot(fig, NOTE + " Astra vs Greedy at B = 700: +4 hits, Fisher p = 0.59 (not significant). "
                     "Qwen ran an earlier controller version (not a controlled comparison).")
    save(fig, "final01_cumulative_discoveries")


def fig2_rounds(c):
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    off = dict(zip(["greedy"] + LLM, np.linspace(-0.2, 0.2, 5)))
    for p in ["greedy"] + LLM:
        lab, col, mk = ARM[p]
        s = c[c.policy == p].sort_values("round")
        x = s["round"].to_numpy() + off[p]
        ax.plot(x, s.hits, color=col, marker=mk, ms=6, lw=0, label=f"{lab} ({s.hits.sum()}/500)")
        ax.plot(x, s.hits, color=col, lw=0.8, alpha=0.5)
    ax.set_ylim(84, 101.5)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Round (100 acquisitions each)")
    ax.set_ylabel("Hits per 100 acquisitions")
    ax.set_title("Per-round discovery performance", loc="left")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.30), fontsize=7.5, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    foot(fig, "Hit = oracle E_hull ≤ 0.1 eV/atom; one trajectory per controller. Off-scale baselines per round: Random 51–60, Hybrid 19–43, Uncertainty 5–37\n(pool base rate 54%).",
         y=0.0)
    save(fig, "final02_hits_per_round")


def fig3_diversity(dv):
    order = ["greedy"] + LLM + ["random"]
    lab = {**{p: v[0] for p, v in ARM.items()}, "random": "Random (reference)"}
    col = {**{p: v[1] for p, v in ARM.items()}, "random": "#c9c9c9"}
    metrics = [("n_unique_prototypes", "Distinct prototypes", "{:.0f}"),
               ("n_unique_chemsys", "Distinct chemical systems", "{:.0f}"),
               ("element_entropy", "Element entropy (nats)", "{:.2f}"),
               ("top_element_share", "Share of picks with top element", "{:.0%}")]
    fig, axs = plt.subplots(1, 4, figsize=(10.2, 2.9), sharey=True)
    for ax, (m, t, fmt) in zip(axs, metrics):
        vals = [float(dv.loc[p, m]) for p in order]
        y = np.arange(len(order))[::-1]
        ax.barh(y, vals, color=[col[p] for p in order], height=0.62, edgecolor="white", linewidth=2)
        for yy, v, p in zip(y, vals, order):
            extra = f" ({dv.loc[p, 'top_element']})" if m == "top_element_share" else ""
            ax.annotate(fmt.format(v) + extra, (v, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7)
        ax.set_title(t, fontsize=8.5, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.32)
    axs[0].set_yticks(np.arange(len(order))[::-1])
    axs[0].set_yticklabels([lab[p] for p in order])
    fig.suptitle("Diversity of the 500 acquisitions (rounds 1–5; Phase 3 definitions)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    foot(fig, "Random is shown as the unbiased-sampling reference. Element entropy over 'materials containing element'. "
              "Single trajectory per controller.")
    save(fig, "final03_diversity")


def fig4_chemistry(comp):
    # a: element share heatmap from diversity top5 lists is too sparse -> recompute shares from composition CSVs
    el = pd.read_csv(FIN / "element_shares.csv", index_col=0)
    arms = [ARM[p][0] for p in ["greedy"] + LLM]
    el = el[arms]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 4.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
    im = a.imshow(el.to_numpy(), cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
    a.set_xticks(range(len(arms)))
    a.set_xticklabels(arms)
    a.set_yticks(range(len(el)))
    a.set_yticklabels(el.index)
    a.grid(False)
    for i in range(el.shape[0]):
        for j in range(el.shape[1]):
            v = el.iat[i, j]
            a.text(j, i, f"{v:.0%}" if v >= 0.005 else "·", ha="center", va="center", fontsize=6.8,
                   color="white" if v > 0.35 else TEXT)
    a.set_title("a  Share of picks containing element", loc="left")
    fig.colorbar(im, ax=a, fraction=0.04, pad=0.02).ax.tick_params(labelsize=7)
    # b: materials at/below the hull (E_hull <= 0) split by chemistry
    cats = [("actinide-containing", "Actinide-containing", "#6a4ce2"), ("F-containing", "F-containing", "#f47230"),
            ("other", "Other", "#c9c9c9")]
    y = np.arange(len(arms))[::-1]
    left = np.zeros(len(arms))
    for key, name, colr in cats:
        vals = []
        for arm in arms:
            g = comp[comp.arm == arm].set_index("group")
            act = g.loc["actinide-containing", "n_le_0_ORACLE"]
            f_all = g.loc["F-containing", "n_le_0_ORACLE"]
            tot = g.loc["all", "n_le_0_ORACLE"]
            f_noact = FNOACT[arm]
            vals.append({"actinide-containing": act, "F-containing": f_noact, "other": tot - act - f_noact}[key])
        vals = np.array(vals, float)
        b.barh(y, vals, left=left, color=colr, height=0.6, edgecolor="white", linewidth=2, label=name)
        for yy, l, v in zip(y, left, vals):
            if v >= 18:
                b.text(l + v / 2, yy, f"{v:.0f}", ha="center", va="center", fontsize=7,
                       color="white" if colr == "#6a4ce2" else TEXT)
        left += vals
    for yy, t in zip(y, left):
        b.text(t + 4, yy, f"{t:.0f}", va="center", fontsize=7.5)
    b.set_yticks(y)
    b.set_yticklabels(arms)
    b.set_xlim(0, 400)
    b.grid(axis="y", visible=False)
    b.set_xlabel("Acquired materials with E_hull ≤ 0 (of 500)")
    b.set_title("b  At-or-below-hull materials by chemistry", loc="left")
    b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.33), ncol=3, fontsize=7.5)
    fig.tight_layout()
    foot(fig, "Actinides: Ac, Th, Pa, U, Np, Pu, Am, Cm. F-containing segment excludes materials that also contain an "
              "actinide. Element rows: union of each arm's top elements.", y=-0.03)
    save(fig, "final04_chemistry")


def fig5_hypotheses():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.0))
    arms = LLM
    y = np.arange(len(arms))[::-1]
    vcol = {"supported": "#257de0", "inconclusive": "#c9c9c9", "refuted": "#ec4647"}
    left = np.zeros(len(arms))
    H = {p: pd.read_csv(HYP[p]) for p in arms}
    for v in ("supported", "inconclusive", "refuted"):
        vals = np.array([(H[p].verdict_ORACLE == v).sum() for p in arms], float)
        a.barh(y, vals, left=left, color=vcol[v], height=0.6, edgecolor="white", linewidth=2,
               label=f"{v} ({int(vals.sum())})")
        for yy, l, n in zip(y, left, vals):
            if n:
                a.text(l + n / 2, yy, f"{n:.0f}", ha="center", va="center", fontsize=7.5,
                       color="white" if v == "supported" else TEXT)
        left += vals
    a.set_yticks(y)
    a.set_yticklabels([ARM[p][0] for p in arms])
    a.grid(axis="y", visible=False)
    a.set_xlabel("Hypotheses (ORACLE verdicts)")
    a.set_title("a  Hypothesis verdicts", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=7.5)
    # b: share of the 500 picks allocated by hypothesis type
    types = [("replicate_success", "replicate success", "#257de0"), ("exploit_family", "exploit family", "#f47230"),
             ("explore_unqueried_region", "explore unqueried", "#00b894"),
             ("probe_surrogate_weakness", "probe surrogate / resolve σ", "#f2a600")]
    left = np.zeros(len(arms))
    for t, name, colr in types:
        vals = []
        for p in arms:
            h = H[p]
            m = h.type.isin([t, "uncertainty_resolution"]) if t == "probe_surrogate_weakness" else h.type == t
            vals.append(h[m].n_assigned.sum())
        vals = np.array(vals, float)
        b.barh(y, vals, left=left, color=colr, height=0.6, edgecolor="white", linewidth=2, label=name)
        for yy, l, n in zip(y, left, vals):
            if n >= 40:
                b.text(l + n / 2, yy, f"{n:.0f}", ha="center", va="center", fontsize=7.5,
                       color="white" if colr == "#257de0" else TEXT)
        left += vals
    b.set_yticks(y)
    b.set_yticklabels([ARM[p][0] for p in arms])
    b.grid(axis="y", visible=False)
    b.set_xlim(0, 500)
    b.set_xlabel("Acquisitions allocated (of 500)")
    b.set_title("b  Budget by hypothesis type", loc="left")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    foot(fig, "No hypothesis was refuted in any arm. Verdicts use pre-registered criteria evaluated on revealed labels "
              "(Wilson bound, min n = 10). Qwen: earlier controller version.", y=-0.06)
    save(fig, "final05_hypotheses")


def fig6_cost(c):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    gpu = {"llm_astra_s0": 35.7, "llm_carbon_s0": 56.1, "llm_fable_s0": 36.8, "llm_s0": 47.0}   # round wall-minutes
    hits = c[c.B == 700].set_index("policy").cum_hits
    for p in LLM:
        lab, col, mk = ARM[p]
        usd = pd.read_csv(COST[p]).api_usd.sum()
        ax.scatter(usd, hits[p], s=30 + 2.2 * gpu[p], color=col, marker=mk, edgecolor="white", linewidth=1.2, zorder=3)
        dy = {"llm_carbon_s0": 12, "llm_fable_s0": -12}.get(p, 0)
        ax.annotate(f"{lab}: {hits[p]} hits, ${usd:.2f} API, {gpu[p]:.0f} GPU-min", (usd, hits[p]),
                    xytext=(9, dy), textcoords="offset points", fontsize=7.5, va="center")
    ax.axhline(hits["greedy"], color=ARM["greedy"][1], lw=1.4, ls="--")
    ax.annotate("Greedy: 482 hits, no LLM API cost", (0.02, hits["greedy"]), xytext=(0, 4), textcoords="offset points",
                fontsize=7.5, color=TEXT)
    ax.set_xlim(0, 4.2)
    ax.set_ylim(460, 492)
    ax.set_xlabel("LLM API cost for the 5-round campaign (USD, OpenRouter)")
    ax.set_ylabel("Hits at B = 700")
    ax.set_title("Cost versus discovery performance (full campaigns)", loc="left")
    fig.tight_layout()
    foot(fig, "Marker area ∝ A100 round wall time (training + inference + planning). GPU at roughly $1.4–2.2 per "
              "campaign (wall-time estimate). Greedy's GPU time is not comparable (rounds 1–2 ran on Colab).", y=-0.03)
    save(fig, "final06_cost_vs_performance")


def fig7_calibration(cal):
    cal = cal.set_index("arm")
    arms = [ARM[p][0] for p in LLM]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.0))
    y = np.arange(len(arms))[::-1]
    for yy, arm, p in zip(y, arms, LLM):
        r = cal.loc[arm]
        a.plot([r.surrogate_brier, r.llm_brier], [yy, yy], color=GRID, lw=3, zorder=1)
        a.scatter(r.llm_brier, yy, color=ARM[p][1], marker=ARM[p][2], s=46, zorder=3, edgecolor="white")
        a.scatter(r.surrogate_brier, yy, color="white", edgecolor=TEXT2, marker="o", s=40, zorder=3, linewidth=1.3)
        a.annotate(f"LLM {r.llm_brier:.3f} / surrogate {r.surrogate_brier:.3f}", (max(r.llm_brier, r.surrogate_brier), yy),
                   xytext=(8, 0), textcoords="offset points", fontsize=7, va="center")
    a.set_yticks(y)
    a.set_yticklabels(arms)
    a.set_xlim(0.02, 0.13)
    a.grid(axis="y", visible=False)
    a.set_xlabel("Pick-weighted Brier score (lower is better)")
    a.set_title("a  LLM forecast (filled) vs surrogate P(stable) (open)", loc="left", fontsize=9)
    for yy, arm, p in zip(y, arms, LLM):
        r = cal.loc[arm]
        a_ = r.diff_llm_minus_surrogate
        b.plot([r.diff_ci95_lo_cluster_boot, r.diff_ci95_hi_cluster_boot], [yy, yy], color=ARM[p][1], lw=2.2)
        b.scatter(a_, yy, color=ARM[p][1], marker=ARM[p][2], s=40, zorder=3, edgecolor="white")
        b.annotate(f"{a_:+.4f} [{r.diff_ci95_lo_cluster_boot:+.4f}, {r.diff_ci95_hi_cluster_boot:+.4f}]",
                   (max(r.diff_ci95_hi_cluster_boot, 0), yy), xytext=(8, 0), textcoords="offset points", fontsize=7, va="center")
    b.axvline(0, color=TEXT2, lw=1)
    b.set_yticks(y)
    b.set_yticklabels(arms)
    b.set_xlim(-0.01, 0.04)
    b.grid(axis="y", visible=False)
    b.set_xlabel("Brier difference, LLM − surrogate (95% CI)")
    b.set_title("b  < 0 means the LLM forecast was better", loc="left", fontsize=9)
    fig.tight_layout()
    foot(fig, "Brier per acquisition: hypothesis-level LLM hit-rate forecast vs seed-calibrated surrogate P(stable), "
              "outcome = revealed hit. CI: bootstrap over hypotheses (10,000 resamples), within one trajectory.", y=-0.03)
    save(fig, "final07_forecast_calibration")


FNOACT: dict = {}


def main():
    setup_matplotlib()
    c = pd.read_csv(A / "llm_astra_s0/comparison_by_B.csv")
    dv = pd.concat([pd.read_csv(A / d / "diversity_first5.csv")
                    for d in ("llm_astra_s0", "llm_carbon_s0", "llm_fable_s0", ".")])
    dv = dv[dv.subset == "all_acquired"].drop_duplicates("policy").set_index("policy")
    comp = pd.read_csv(FIN / "astra_composition_groups.csv")
    cal = pd.read_csv(FIN / "forecast_calibration_picklevel.csv")
    FNOACT.update(pd.read_csv(FIN / "le0_F_without_actinide.csv", index_col=0).n.to_dict())
    fig1_cumulative(c)
    fig2_rounds(c)
    fig3_diversity(dv)
    fig4_chemistry(comp)
    fig5_hypotheses()
    fig6_cost(c)
    fig7_calibration(cal)


if __name__ == "__main__":
    main()
