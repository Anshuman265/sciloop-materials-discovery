"""Stage 6: chemical / structural diversity of acquired materials (WBM summary metadata).

Outputs: analysis/diversity_analysis.csv (policy x scope x subset), analysis/diversity_elements.csv,
figures fig14-fig15.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (ANALYSIS, COLOR, K, LABEL, N_ROUNDS, POLICIES, TEXT2, THRESH, direct_label,
                                     oracle, pool_predictions, savefig, seed_ids, setup_matplotlib, wbm_meta)

BUDGET = N_ROUNDS * K


def elements(f):
    return sorted(set(re.findall(r"[A-Z][a-z]?", f)))


def entropy(counter):
    p = np.array(list(counter.values()), float)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def stats(ids, meta, lab):
    m = meta.loc[list(ids)]
    el = Counter(e for f in m.formula for e in elements(f))          # materials containing each element
    cs = Counter("-".join(elements(f)) for f in m.formula)
    proto = Counter(p.split(":")[0] for p in m.protostructure_spglib)  # AFLOW-style prototype label
    nel = m.formula.map(lambda f: len(elements(f)))
    n = len(m)
    top_el, top_el_n = el.most_common(1)[0]
    y = lab.loc[list(ids)]
    return {
        "n": n, "n_stable": int((y <= THRESH).sum()),
        "n_unique_elements": len(el), "element_entropy": entropy(el),
        "top_element": top_el, "top_element_share": top_el_n / n,
        "top5_elements": ";".join(f"{e}:{c}" for e, c in el.most_common(5)),
        "n_unique_chemsys": len(cs), "chemsys_entropy": entropy(cs),
        "top10_chemsys_share": sum(c for _, c in cs.most_common(10)) / n,
        "n_unique_prototypes": len(proto), "prototype_entropy": entropy(proto),
        "top10_prototype_share": sum(c for _, c in proto.most_common(10)) / n,
        "top3_prototypes": ";".join(f"{p}:{c}" for p, c in proto.most_common(3)),
        "frac_binary": float((nel == 2).mean()), "frac_ternary": float((nel == 3).mean()),
        "frac_quaternary_plus": float((nel >= 4).mean()), "mean_n_sites": float(m.n_sites.mean()),
    }


def main():
    lab, meta = oracle(), wbm_meta()
    seed = set(seed_ids())
    pool = [m for m in lab.index if m not in seed]
    traj = pd.read_csv(ANALYSIS / "trajectories.csv")
    p1 = pool_predictions("greedy", 1).set_index("material_id").loc[pool]
    rng = np.random.default_rng(20261205)
    rows = []
    refs = {"pool (all 215,288)": pool,
            "random subsample of pool (1,800)": list(rng.choice(pool, BUDGET, replace=False)),
            "pretrained static top-1800": list(p1.predicted_e_above_hull.nsmallest(BUDGET).index)}
    for name, ids in refs.items():
        rows.append({"policy": name, "subset": "all acquired", **stats(ids, meta, lab)})
    for pol in POLICIES:
        t = traj[traj.policy == pol]
        rows.append({"policy": pol, "subset": "all acquired", **stats(t.material_id, meta, lab)})
        rows.append({"policy": pol, "subset": "stable hits only", **stats(t.material_id[t.hit], meta, lab)})
    div = pd.DataFrame(rows)
    div.to_csv(ANALYSIS / "diversity_analysis.csv", index=False)

    # per-round diversity (unique chemsys / top element share per round of 100)
    pr = []
    for pol in POLICIES:
        for r in range(1, N_ROUNDS + 1):
            s = stats(traj[(traj.policy == pol) & (traj["round"] == r)].material_id, meta, lab)
            pr.append({"policy": pol, "round": r, **{k: s[k] for k in
                       ["n_unique_elements", "top_element", "top_element_share", "n_unique_chemsys",
                        "n_unique_prototypes", "element_entropy"]}})
    pr = pd.DataFrame(pr)
    pr.to_csv(ANALYSIS / "diversity_per_round.csv", index=False)

    # element frequency per policy vs pool (fraction of materials containing element)
    pm = meta.loc[pool]
    pool_el = Counter(e for f in pm.formula for e in elements(f))
    eld = pd.DataFrame([{"element": e, "pool_frac": c / len(pool)} for e, c in pool_el.items()]).set_index("element")
    has = {e: pm.formula.str.contains(rf"{e}(?![a-z])", regex=True).to_numpy() for e in eld.index}
    yv = lab.loc[pool].to_numpy()
    eld["pool_stable_frac"] = [float((yv[has[e]] <= THRESH).mean()) for e in eld.index]
    for pol in POLICIES:
        t = traj[traj.policy == pol]
        c = Counter(e for f in meta.loc[t.material_id].formula for e in elements(f))
        eld[f"{pol}_frac"] = [c.get(e, 0) / len(t) for e in eld.index]
    eld = eld.sort_values("pool_frac", ascending=False)
    eld.to_csv(ANALYSIS / "diversity_elements.csv")
    plots(div, pr, eld)
    show = ["policy", "subset", "n", "n_stable", "n_unique_elements", "top_element", "top_element_share",
            "n_unique_chemsys", "top10_chemsys_share", "n_unique_prototypes", "top10_prototype_share",
            "frac_binary", "frac_quaternary_plus"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(div[show].round(3).to_string())
        print(pr.groupby("policy")[["n_unique_chemsys", "top_element_share"]].agg(["min", "mean", "max"]).round(2))


def plots(div, pr, eld):
    setup_matplotlib()
    # fig14 per-round top-element share
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for pol in POLICIES:
        d = pr[pr.policy == pol]
        ax.plot(d["round"], d.top_element_share, color=COLOR[pol], marker="o", ms=3, label=LABEL[pol])
        direct_label(ax, 18, d.top_element_share.iloc[-1], pol)
    ax.set(xlabel="Round", ylabel="Share of the round's 100 picks containing\nits most common element",
           title="Chemical concentration per round", ylim=(0, 1.05), xlim=(0.5, 20.5), xticks=range(1, 19))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.45))
    savefig(fig, "fig14_concentration_per_round")

    # fig15 enrichment of the 12 most over-represented elements in greedy picks
    e = eld.assign(enr=eld.greedy_frac / eld.pool_frac).query("greedy_frac > 0.02").sort_values(
        "enr", ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    w = 0.2
    x = np.arange(len(e))
    for i, pol in enumerate(POLICIES):
        ax.bar(x + (i - 1.5) * w, e[f"{pol}_frac"], width=w * 0.92, color=COLOR[pol], label=LABEL[pol])
    ax.scatter(x, e.pool_frac, marker="_", s=180, color="#191919", zorder=3, label="Pool frequency")
    ax.set_xticks(x, e.index)
    ax.set(ylabel="Fraction of acquired materials\ncontaining the element", xlabel="Element",
           title="Elements most over-represented in Greedy's picks")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, 0.75)
    ax.legend(fontsize=7.5, ncol=5, loc="upper right")
    savefig(fig, "fig15_element_enrichment")


if __name__ == "__main__":
    main()
