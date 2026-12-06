"""Design diagnostic (not controller code): build an example ROUND-1 discovery state from real inputs and size it.

Inputs allowed for round 1: pretrained ensemble mu/sigma on the initial pool (initial_unlabeled_pool.csv),
the 200 SEED labels (already revealed to every policy), and PRE-DFT metadata only: formula, n_sites,
protostructure_spglib_initial_structure. No other WBM label or DFT-derived column is read.
Output: design/examples/round01_state_example.json and size statistics.
"""
import json, re, sys, numpy as np, pandas as pd
from collections import Counter
from scipy import stats
import os
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT)
from analysis.scripts.common import DATA_ROOT, WBM_SUMMARY

TAU = 0.1
WHITELIST = ["material_id", "formula", "n_sites", "protostructure_spglib_initial_structure"]
meta = pd.read_csv(WBM_SUMMARY, usecols=WHITELIST).set_index("material_id")
pool = pd.read_csv(DATA_ROOT / "initial_unlabeled_pool.csv").set_index("material_id")
seed = pd.read_csv(DATA_ROOT / "initial_labeled_seed.csv").set_index("material_id")
pre = pd.read_csv(DATA_ROOT / "wbm_ensemble_predictions.csv").set_index("material_id")

def els(f): return tuple(sorted(set(re.findall(r"[A-Z][a-z]?", f))))
P = pool.join(meta)
P["els"] = P.formula.map(els); P["arity"] = P.els.map(len); P["chemsys"] = P.els.map("-".join)
P["proto"] = P.protostructure_spglib_initial_structure.str.split(":").str[0]
P["pred_stable"] = P.predicted_e_above_hull <= TAU
sq90 = P.uncertainty.quantile(.9)
S = seed.join(pre).join(meta); S["els"] = S.formula.map(els); S["resid"] = S.oracle_target - S.predicted_e_above_hull
S["stable"] = S.oracle_target <= TAU

def r(x, d=3): return None if pd.isna(x) else round(float(x), d)

# element table (materials containing element)
rows = []
for e in sorted({e for t in P.els for e in t}):
    m = P.els.map(lambda t: e in t); s = S.els.map(lambda t: e in t)
    rows.append([e, int(m.sum()), int(P.pred_stable[m].sum()), r(P.predicted_e_above_hull[m].median()),
                 r(P.uncertainty[m].median(), 4), r((P.uncertainty[m] > sq90).mean(), 2),
                 int(s.sum()), int(S.stable[s].sum()), r(S.resid[s].median()) if s.sum() >= 3 else None])
element_table = {"columns": ["element", "n_pool", "n_pred_stable", "median_mu", "median_sigma", "frac_sigma_top10pct",
                             "n_revealed", "n_revealed_stable", "median_residual_revealed(n>=3)"], "rows": rows}
# arity
arity = [[int(a), int((P.arity == a).sum()), int(P.pred_stable[P.arity == a].sum()), r(P.uncertainty[P.arity == a].median(), 4),
          int((S.els.map(len) == a).sum()), int(S.stable[S.els.map(len) == a].sum())] for a in sorted(P.arity.unique())]
# prototype families (initial structure), top 40 by predicted-stable count
g = P.groupby("proto").agg(n=("pred_stable", "size"), n_ps=("pred_stable", "sum"), mmu=("predicted_e_above_hull", "median"),
                           msd=("uncertainty", "median")).sort_values("n_ps", ascending=False)
proto_table = {"columns": ["prototype_initial", "n_pool", "n_pred_stable", "median_mu", "median_sigma"],
               "rows": [[i, int(x.n), int(x.n_ps), r(x.mmu), r(x.msd, 4)] for i, x in g.head(40).iterrows()]}
# element-pair (binary sub-system) table: top 60 pairs by predicted-stable count among materials containing both
pc = Counter(); pcs = Counter(); psd = {}
for t, ps in zip(P.els, P.pred_stable):
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            pc[(t[i], t[j])] += 1; pcs[(t[i], t[j])] += int(ps)
pairs = sorted(pc, key=lambda k: -pcs[k])[:60]
pair_table = {"columns": ["element_pair", "n_pool_containing", "n_pred_stable"], "rows": [["-".join(k), pc[k], pcs[k]] for k in pairs]}
# chemical systems with >=5 candidates: top 40 by n_pred_stable, top 20 by median sigma
cg = P.groupby("chemsys").agg(n=("pred_stable", "size"), n_ps=("pred_stable", "sum"), best=("predicted_e_above_hull", "min"),
                              msd=("uncertainty", "median"))
cg = cg[cg.n >= 5]
top_cs = cg.sort_values(["n_ps", "best"], ascending=[False, True]).head(40)
unc_cs = cg.sort_values("msd", ascending=False).head(20)
cs_cols = ["chemsys", "n_pool", "n_pred_stable", "best_mu", "median_sigma"]
fmt = lambda d: [[i, int(x.n), int(x.n_ps), r(x.best), r(x.msd, 4)] for i, x in d.iterrows()]
# surrogate quality (prequential on revealed: seed under pretrained ensemble)
sq = {"n": int(len(S)), "mae": r((S.resid.abs()).mean()), "median_residual": r(S.resid.median()),
      "spearman_mu_y": r(stats.spearmanr(S.predicted_e_above_hull, S.oracle_target)[0]),
      "precision_pred_stable": r(S.stable[S.predicted_e_above_hull <= TAU].mean()),
      "recall_stable": r((S.predicted_e_above_hull <= TAU)[S.stable].mean()),
      "frac_abs_err_within_2sigma": r((S.resid.abs() <= 2 * S.uncertainty).mean()),
      "note": "computed only from labels revealed so far, using predictions made before each label was revealed"}
state = {
  "schema_version": "sciloop-llm-state/0.1", "round": 1, "rounds_total": 18,
  "budget": {"oracle_evaluations_used": 200, "remaining": 1800, "batch_size": 100, "stability_threshold_eV_per_atom": TAU},
  "history": {"rounds": [], "cumulative_hits_acquired": 0, "seed_hits": int(S.stable.sum()), "hypothesis_ledger": [], "notebook": ""},
  "surrogate_quality": sq,
  "pool_overview": {"n_candidates": int(len(P)), "n_pred_stable": int(P.pred_stable.sum()), "n_chemsys": int(P.chemsys.nunique()),
                    "median_candidates_per_chemsys": float(P.chemsys.value_counts().median()),
                    "sigma_quantiles": {q: r(P.uncertainty.quantile(q), 4) for q in [0.1, 0.5, 0.9, 0.99]},
                    "mu_quantiles": {q: r(P.predicted_e_above_hull.quantile(q)) for q in [0.01, 0.1, 0.5, 0.9]}},
  "arity_table": {"columns": ["n_elements", "n_pool", "n_pred_stable", "median_sigma", "n_revealed", "n_revealed_stable"], "rows": arity},
  "element_table": element_table, "element_pair_table": pair_table, "prototype_table": proto_table,
  "chemsys_tables": {"columns": cs_cols, "top_by_predicted_stable": fmt(top_cs), "top_by_uncertainty": fmt(unc_cs)},
}
out = json.dumps(state, separators=(",", ":"))
open(PROJECT + "/design/examples/round01_state_example.json", "w").write(json.dumps(state, indent=1))
print("state chars (compact JSON):", len(out), "| est tokens (chars/3.2):", int(len(out) / 3.2))
for k, v in state.items():
    print(f"  {k:22s} {len(json.dumps(v, separators=(',', ':'))):7d} chars")
print("n initial prototypes:", P.proto.nunique(), "| chemsys with >=5 candidates:", len(cg), "| pred stable:", int(P.pred_stable.sum()))
