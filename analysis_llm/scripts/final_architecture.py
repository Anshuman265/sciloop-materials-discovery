"""SciLoop architecture diagram -> analysis_llm/final/figures/final00_architecture.{png,pdf,svg}

    python analysis_llm/scripts/final_architecture.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[2] / "analysis_llm" / "final" / "figures"
TEXT, TEXT2 = "#191919", "#666666"
DET, DET_EDGE = "#e8f1fc", "#257de0"          # deterministic code / ML
LLM, LLM_EDGE = "#fde7dc", "#f47230"          # LLM decision
ORA, ORA_EDGE = "#efefef", "#666666"          # oracle (stored labels)


def box(ax, x, y, w, h, title, body, fc, ec, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.6,
                                ls=ls))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=9.5, weight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top", fontsize=7.2, color=TEXT, linespacing=1.3)


def arrow(ax, a, b, text=None, rad=0.0, color=TEXT2, tx=0, ty=0.12, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.5, color=color,
                                 connectionstyle=f"arc3,rad={rad}", ls=ls))
    if text:
        ax.text((a[0] + b[0]) / 2 + tx, (a[1] + b[1]) / 2 + ty, text, ha="center", va="bottom", fontsize=7,
                color=TEXT2, style="italic")


def main():
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 21.4)
    ax.set_ylim(0, 10)
    ax.axis("off")
    W, H = 4.6, 1.95
    xs = [0.25, 5.65, 11.05, 16.45]
    yt, yb = 6.7, 1.0
    # lane for the LLM
    ax.add_patch(FancyBboxPatch((16.2, 0.12), 5.0, 3.35, boxstyle="round,pad=0.02,rounding_size=0.2", fc="none",
                                ec=LLM_EDGE, lw=1.0, ls=(0, (4, 3))))
    ax.text(18.7, 0.22, "LLM decides WHAT to test; never picks IDs,\nnever sees unrevealed labels",
            ha="center", va="bottom", fontsize=6.6, color=LLM_EDGE)
    ax.add_patch(FancyBboxPatch((0.05, 0.12), 15.95, 3.35, boxstyle="round,pad=0.02,rounding_size=0.2", fc="none",
                                ec=DET_EDGE, lw=1.0, ls=(0, (4, 3))))
    ax.text(8.0, 0.3, "Deterministic code decides WHICH materials (seeded, replayable, audited)", ha="center",
            va="bottom", fontsize=6.6, color=DET_EDGE)

    box(ax, xs[0], yt, W, H, "1  WBM candidate pool",
        "215,488 hypothetical crystals\n200-material shared seed\n100 acquisitions / round, 5 rounds\n(B = 700 oracle evaluations)",
        DET, DET_EDGE)
    box(ax, xs[1], yt, W, H, "2  Frozen MACE-MP-0",
        "per-atom 128-d embeddings\n(computed once, never fine-tuned)\nWBM pool + 154,718 MP structures",
        DET, DET_EDGE)
    box(ax, xs[2], yt, W, H, "3  Transformer ensemble",
        "5 × AtomTransformer (d=128, 4 heads,\n2 layers, masked mean pool)\nμ = mean, σ = std of E_hull\nfine-tuned each round: MP train + revealed",
        DET, DET_EDGE)
    box(ax, xs[3], yt, W, H, "4  Scientific state",
        "label-free summaries of the pool:\nelement / prototype / chemsys tables,\nsurrogate quality, history, hypothesis\nledger, family-depletion feedback",
        DET, DET_EDGE)
    box(ax, xs[3], yb, W, H, "5  LLM planner",
        "strict JSON schema; 2–7 hypotheses,\neach: filter DSL + ranking + quota\n+ hit-rate forecast + success criterion\n(OpenRouter; model & provider pinned)",
        LLM, LLM_EDGE)
    box(ax, xs[2], yb, W, H, "6  Validator + gate",
        "schema & DSL checks, quotas sum to 100,\nconsistency audit; ≤ 2 revisions,\nfail closed (no silent fallback)",
        DET, DET_EDGE)
    box(ax, xs[1], yb, W, H, "7  Deterministic acquisition",
        "apply filters to the unqueried pool,\nrank by μ (or seeded RNG), fill quotas,\ncaps e.g. 1 per chemical system,\nwrite selected.csv BEFORE any reveal",
        DET, DET_EDGE)
    box(ax, xs[0], yb, W, H, "8  Oracle evaluation",
        "stored WBM DFT E_hull\n(MP2020-corrected, vs MP hull),\nlooked up only after selection;\nappend-only reveal log\nhit = E_hull ≤ 0.1 eV/atom",
        ORA, ORA_EDGE, ls="--")

    cy_t, cy_b = yt + H / 2, yb + H / 2
    for i in range(3):
        arrow(ax, (xs[i] + W + 0.05, cy_t), (xs[i + 1] - 0.05, cy_t))
    arrow(ax, (xs[3] + W / 2, yt - 0.05), (xs[3] + W / 2, yb + H + 0.05), "state.json", tx=-0.75, ty=-0.1)
    arrow(ax, (xs[3] - 0.05, cy_b), (xs[2] + W + 0.05, cy_b), "plan", ty=-0.42)
    arrow(ax, (xs[2] - 0.05, cy_b), (xs[1] + W + 0.05, cy_b), "valid\nplan", ty=-0.62)
    arrow(ax, (xs[1] - 0.05, cy_b), (xs[0] + W + 0.05, cy_b), "100\nIDs", ty=-0.62)
    # feedback: oracle -> up -> right -> ensemble (orthogonal route, clear of the boxes' text)
    yh, xo, xe = 5.55, xs[0] + W / 2, xs[2] + W / 2
    ax.plot([xo, xo, xe - 0.0], [yb + H + 0.05, yh, yh], color=DET_EDGE, lw=1.8, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((xe, yh), (xe, yt - 0.05), arrowstyle="-|>", mutation_scale=13, lw=1.8,
                                 color=DET_EDGE))
    ax.text(xo + 0.25, yh - 0.15, "9  Feedback: revealed labels → retrain ensemble; hypothesis verdicts,\n"
                                  "ledger, notebook and family depletion → next round's state", fontsize=7.4,
            color=DET_EDGE, ha="left", va="top")
    ax.text(0.1, 9.75, "SciLoop: uncertainty-aware, LLM-controlled closed-loop materials discovery (one round)",
            fontsize=11.5, weight="bold", color=TEXT, va="top")
    for (fc, ec, lab), x in zip([(DET, DET_EDGE, "deterministic code / ML"), (LLM, LLM_EDGE, "LLM decision"),
                                  (ORA, ORA_EDGE, "oracle (stored DFT labels, no new DFT)")], [0.15, 3.6, 6.2]):
        ax.add_patch(FancyBboxPatch((x, 9.0), 0.35, 0.28, boxstyle="round,pad=0.01", fc=fc, ec=ec, lw=1.2))
        ax.text(x + 0.5, 9.14, lab, fontsize=7.6, va="center", color=TEXT)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"final00_architecture.{ext}", dpi=220, bbox_inches="tight")
    print("figure: final00_architecture")


if __name__ == "__main__":
    main()
