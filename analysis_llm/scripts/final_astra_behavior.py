"""Final analysis: Astra's scientific behaviour, from existing campaign artifacts only.

    python analysis_llm/scripts/final_astra_behavior.py      # -> analysis_llm/final/

Read-only. CPU only. No controller sees anything produced here; no experiment is rerun.
Oracle labels used here are the stored WBM labels:
  * of ACQUIRED materials (already revealed during the campaigns)  -> marked [M]
  * of NON-acquired pool materials, for retrospective reference only -> marked [D-retro]
    (same "evaluation only" use as Phase 3 / Stage A; never fed to any policy)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import DATA_ROOT, oracle, seed_ids, wbm_meta  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "analysis_llm" / "final"
AL = DATA_ROOT / "active_learning"
ARMS = {"greedy": "Greedy", "llm_carbon_s0": "Carbon", "llm_fable_s0": "Fable", "llm_s0": "Qwen",
        "llm_astra_s0": "Astra"}
HYP_CSV = {"llm_s0": "analysis_llm/hypotheses.csv", "llm_carbon_s0": "analysis_llm/llm_carbon_s0/hypotheses.csv",
           "llm_fable_s0": "analysis_llm/llm_fable_s0/hypotheses.csv",
           "llm_astra_s0": "analysis_llm/llm_astra_s0/hypotheses.csv"}
TAU, K = 0.1, 100
ACTINIDES = {"Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm"}
RNG = np.random.default_rng(0)            # bootstrap only


def els(f):
    return set(re.findall(r"[A-Z][a-z]?", f))


def picks(policy):
    rows = []
    for r in range(1, 6):
        if policy == "greedy":
            p = DATA_ROOT / "round_01_greedy_selected.csv" if r == 1 else \
                AL / "greedy" / ("round_02_corrected" if r == 2 else f"round_{r:02d}") / "selected.csv"
        else:
            p = AL / policy / f"round_{r:02d}" / "selected.csv"
        d = pd.read_csv(p, dtype={"material_id": str})
        d["round"] = r
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def annotate(d, lab, meta):
    d = d.copy()
    d["y"] = lab.loc[d.material_id].to_numpy()
    f = meta.loc[d.material_id].formula.to_numpy()
    d["elements"] = [els(x) for x in f]
    d["formula"] = f
    d["chemsys"] = ["-".join(sorted(e)) for e in d.elements]
    d["prototype"] = [p.split(":")[0] for p in meta.loc[d.material_id].protostructure_spglib]
    d["has_F"] = [("F" in e) for e in d.elements]
    d["has_Pa"] = [("Pa" in e) for e in d.elements]
    d["has_actinide"] = [bool(e & ACTINIDES) for e in d.elements]
    d["hit"] = d.y <= TAU
    return d


def group_stats(d, mask, name):
    s = d[mask]
    return {"group": name, "n": len(s), "hits_ORACLE": int(s.hit.sum()),
            "hit_rate": float(s.hit.mean()) if len(s) else np.nan,
            "n_le_0_ORACLE": int((s.y <= 0).sum()), "frac_le_0": float((s.y <= 0).mean()) if len(s) else np.nan,
            "n_le_0.05_ORACLE": int((s.y <= 0.05).sum()),
            "median_e_hull_ORACLE": float(s.y.median()) if len(s) else np.nan,
            "min_e_hull_ORACLE": float(s.y.min()) if len(s) else np.nan}


def brier_by_pick(policy, d):
    """Per-pick LLM (hypothesis forecast) vs seed-calibrated surrogate P(stable), on hypothesis picks."""
    h = pd.read_csv(PROJECT / HYP_CSV[policy])
    h["key"] = h["round"].astype(int).astype(str) + ":" + h["id"].str.split("-").str[-1]
    fc = dict(zip(h.key, h.llm_forecast_FORECAST))
    s = d[d.hypothesis_id.notna()].copy()
    s["key"] = s["round"].astype(str) + ":" + s.hypothesis_id.astype(str)
    s["llm_f"] = s.key.map(fc)
    s["o"] = s.hit.astype(float)
    s = s[s.llm_f.notna()]
    s["b_llm"] = (s.llm_f - s.o) ** 2
    s["b_sur"] = (s.surrogate_p_stable - s.o) ** 2
    return s


def cluster_boot(s, n=10000):
    """Bootstrap over hypotheses (clusters) of the pick-weighted Brier difference LLM - surrogate."""
    g = s.groupby("key").agg(n=("o", "size"), bl=("b_llm", "sum"), bs=("b_sur", "sum"))
    idx = RNG.integers(0, len(g), size=(n, len(g)))
    nn, bl, bs = g.n.to_numpy()[idx].sum(1), g.bl.to_numpy()[idx].sum(1), g.bs.to_numpy()[idx].sum(1)
    diff = (bl - bs) / nn
    return float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5)), float((diff < 0).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab, meta = oracle(), wbm_meta()
    seed = set(seed_ids())
    P = {p: annotate(picks(p), lab, meta) for p in ARMS}

    # 1. composition groups per arm [M]
    comp = []
    for p, d in P.items():
        for name, m in [("all", d.hit | ~d.hit), ("F-containing", d.has_F), ("no F", ~d.has_F),
                        ("Pa-containing", d.has_Pa), ("actinide-containing", d.has_actinide),
                        ("no actinide", ~d.has_actinide)]:
            comp.append({"arm": ARMS[p], **group_stats(d, m, name)})
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "astra_composition_groups.csv", index=False)
    # element shares (union of each arm's top-6 elements) and F-without-actinide E_hull <= 0 counts [M]
    shares = {ARMS[p]: Counter(e for s in d.elements for e in s) for p, d in P.items()}
    top = []
    for cnt in shares.values():
        top += [e for e, _ in cnt.most_common(6) if e not in top]
    pd.DataFrame({arm: [cnt[e] / K / 5 for e in top] for arm, cnt in shares.items()}, index=top) \
        .rename_axis("element").to_csv(OUT / "element_shares.csv")
    pd.DataFrame({"n": {ARMS[p]: int(((d.y <= 0) & d.has_F & ~d.has_actinide).sum()) for p, d in P.items()}}) \
        .rename_axis("arm").to_csv(OUT / "le0_F_without_actinide.csv")

    # 2. Astra: hits by hypothesis arm [M]
    a = P["llm_astra_s0"]
    h = pd.read_csv(PROJECT / HYP_CSV["llm_astra_s0"])
    h["key"] = h["round"].astype(str) + ":" + h["id"].str.split("-").str[-1]

    def family(row):
        f = str(row["filter"])
        if "contains_all[F]" in f:
            return "F-containing (lowest mu, 1 per chemsys)"
        if "arity_in[2]" in f:
            return "non-F binaries (lowest mu, 1 per chemsys)"
        if "contains_all[Ni]" in f:
            return "Ni-containing probes"
        return "greedy reference (excl. Rh/Hf/Zr/Pu)"
    fam = dict(zip(h.key, h.apply(family, axis=1)))
    a["key"] = a["round"].astype(str) + ":" + a.hypothesis_id.astype(str)
    a["arm_family"] = a.key.map(fam)
    fam_rows = []
    for (r, f), s in a.groupby(["round", "arm_family"]):
        fam_rows.append({"round": r, "family": f, **{k: v for k, v in group_stats(s, s.hit | ~s.hit, f).items()
                                                      if k != "group"}})
    for f, s in a.groupby("arm_family"):
        fam_rows.append({"round": "all", "family": f, **{k: v for k, v in group_stats(s, s.hit | ~s.hit, f).items()
                                                         if k != "group"}})
    pd.DataFrame(fam_rows).to_csv(OUT / "astra_hits_by_hypothesis_family.csv", index=False)

    # 3. chemical systems / prototypes / elements behind Astra's hits [M]
    hits = a[a.hit]
    tops = []
    for col in ("prototype", "chemsys"):
        for k, c in Counter(hits[col]).most_common(15):
            tops.append({"kind": col, "value": k, "n_hits": c, "n_picks": int((a[col] == k).sum())})
    el = Counter(e for s in hits.elements for e in s)
    for k, c in el.most_common(15):
        tops.append({"kind": "element", "value": k, "n_hits": c,
                     "n_picks": int(sum(k in s for s in a.elements))})
    pd.DataFrame(tops).to_csv(OUT / "astra_top_hit_families.csv", index=False)
    n_cs_hits = len(set(hits.chemsys))
    max_per_cs = int(a.groupby(["round", "chemsys"]).size().max())

    # 4. influence of hypotheses on selection: picks inside vs outside own greedy top-100 [M] and the
    #    own-surrogate greedy top-100 counterfactual on the same states [D-retro]
    inf = []
    for p in ("llm_carbon_s0", "llm_fable_s0", "llm_s0", "llm_astra_s0"):
        d = P[p]
        inside = []
        cf_hits = cf_le0 = cf_F = 0
        for r in range(1, 6):
            pp = pd.read_csv((DATA_ROOT / "initial_unlabeled_pool.csv") if r == 1 else
                             AL / p / f"round_{r:02d}" / "pool_predictions.csv", dtype={"material_id": str})
            g = pp.sort_values(["predicted_e_above_hull", "material_id"], kind="stable").material_id.head(K)
            gs = set(g)
            inside += [m in gs for m in d[d["round"] == r].material_id]
            y = lab.loc[g]
            cf_hits += int((y <= TAU).sum())
            cf_le0 += int((y <= 0).sum())
            cf_F += int(sum("F" in els(f) for f in meta.loc[g].formula))
        d = d.assign(in_greedy=inside)
        gi, go = group_stats(d, d.in_greedy, "in"), group_stats(d, ~d.in_greedy, "out")
        inf.append({"arm": ARMS[p], "picks_in_own_greedy_top100": gi["n"], "hits_in": gi["hits_ORACLE"],
                    "hit_rate_in": gi["hit_rate"], "le0_in": gi["n_le_0_ORACLE"],
                    "picks_outside": go["n"], "hits_outside": go["hits_ORACLE"], "hit_rate_outside": go["hit_rate"],
                    "le0_outside": go["n_le_0_ORACLE"],
                    "own_greedy_top100_counterfactual_hits_DRETRO": cf_hits,
                    "own_greedy_top100_counterfactual_le0_DRETRO": cf_le0,
                    "own_greedy_top100_F_picks": cf_F, "actual_hits": int(d.hit.sum())})
    pd.DataFrame(inf).to_csv(OUT / "hypothesis_influence.csv", index=False)

    # 5. pool context for fluorides (round-1 pool, retrospective) [D-retro]
    pool = [m for m in lab.index if m not in seed]
    pf = meta.loc[pool].formula.map(lambda f: "F" in els(f)).to_numpy()
    py = lab.loc[pool].to_numpy()
    p1 = pd.read_csv(DATA_ROOT / "initial_unlabeled_pool.csv", dtype={"material_id": str}).set_index("material_id")
    mu = p1.loc[pool].predicted_e_above_hull.to_numpy()
    ctx = {"pool_n": len(pool), "pool_F_n": int(pf.sum()), "pool_F_share": float(pf.mean()),
           "pool_F_hit_rate_DRETRO": float((py[pf] <= TAU).mean()),
           "pool_nonF_hit_rate_DRETRO": float((py[~pf] <= TAU).mean()),
           "pool_F_le0_given_hit_DRETRO": float((py[pf] <= 0).sum() / (py[pf] <= TAU).sum()),
           "pool_nonF_le0_given_hit_DRETRO": float((py[~pf] <= 0).sum() / (py[~pf] <= TAU).sum()),
           "pool_F_pred_stable_round1": int((mu[pf] <= TAU).sum()),
           "pool_F_share_of_lowest_mu_1000_round1": float(pf[np.argsort(mu, kind="stable")[:1000]].mean()),
           "seed_F_n": int(sum("F" in els(f) for f in meta.loc[list(seed)].formula)),
           "seed_F_hits": int(sum(("F" in els(f)) and lab[m] <= TAU
                                  for m, f in zip(meta.loc[list(seed)].index, meta.loc[list(seed)].formula)))}

    # 6. forecast calibration, pick level, with a cluster (hypothesis) bootstrap [M]
    cal = []
    for p in ("llm_s0", "llm_carbon_s0", "llm_fable_s0", "llm_astra_s0"):
        s = brier_by_pick(p, P[p])
        lo, hi, pneg = cluster_boot(s)
        cal.append({"arm": ARMS[p], "n_picks": len(s), "n_hypotheses": s.key.nunique(),
                    "mean_llm_forecast": float(s.llm_f.mean()), "mean_surrogate_p": float(s.surrogate_p_stable.mean()),
                    "realized_hit_rate": float(s.o.mean()), "llm_brier": float(s.b_llm.mean()),
                    "surrogate_brier": float(s.b_sur.mean()), "diff_llm_minus_surrogate": float((s.b_llm - s.b_sur).mean()),
                    "diff_ci95_lo_cluster_boot": lo, "diff_ci95_hi_cluster_boot": hi,
                    "boot_frac_llm_better": pneg,
                    "always_predict_realized_rate_brier": float(s.o.mean() * (1 - s.o.mean()))})
    pd.DataFrame(cal).to_csv(OUT / "forecast_calibration_picklevel.csv", index=False)

    # 7. deepest materials: what the < -0.3 eV/atom tail is made of [M]
    tail = []
    for p, d in P.items():
        t = d[d.y <= -0.3]
        tail.append({"arm": ARMS[p], "n_le_-0.3": len(t), "n_le_-0.3_actinide": int(t.has_actinide.sum()),
                     "n_le_-0.3_F": int(t.has_F.sum()),
                     "deepest": "; ".join(f"{f.replace(' ', '')} {y:.3f}" for f, y in
                                          t.sort_values("y")[["formula", "y"]].head(5).itertuples(index=False))})
    pd.DataFrame(tail).to_csv(OUT / "deep_tail.csv", index=False)

    summary = {"pool_context_DRETRO": ctx, "astra_hit_chemsys_distinct": n_cs_hits,
               "astra_max_picks_per_chemsys_per_round": max_per_cs,
               "astra_F_picks": int(a.has_F.sum()), "astra_F_picks_from_F_hypotheses":
                   int(a[a.arm_family.str.startswith("F-")].has_F.sum()),
               "astra_F_picks_outside_F_hypotheses": int(a[~a.arm_family.str.startswith("F-")].has_F.sum()),
               "astra_Pa_picks": int(a.has_Pa.sum()), "astra_actinide_picks": int(a.has_actinide.sum())}
    (OUT / "astra_behavior_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    pd.set_option("display.width", 250)
    print(comp.to_string(index=False))
    print(pd.DataFrame(fam_rows).to_string(index=False))
    print(pd.DataFrame(tops).to_string(index=False))
    print(pd.DataFrame(inf).to_string(index=False))
    print(pd.DataFrame(cal).to_string(index=False))
    print(pd.DataFrame(tail).to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
