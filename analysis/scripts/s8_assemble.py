"""Stage 8: assemble deliverable tables and the provenance manifest.

Outputs:
  analysis/round_metrics.csv     one row per (policy, round); column prefixes say what is measured:
      (none)      discovery from revealed oracle labels of the round's 100 picks         [measured]
      sel_pool_   selection-time ensemble (after round r-1) vs stored labels of the whole
                  round-r candidate pool (retrospective, evaluation only)                 [derived]
      sel_picks_  selection-time predictions vs revealed labels of the 100 picks          [derived]
      mptest_/mpval_/wbmho_  ensemble trained AFTER round r on held-out sets              [derived]
      trainlog_   training-time MP-val MAE used for checkpoint selection (biased)         [measured, not a test]
      acq_/div_   acquisition decomposition and per-round diversity                       [derived]
  analysis/metrics_summary.csv   one row per policy (+ reference rows)
  analysis/analysis_manifest.json
"""
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (ANALYSIS, DATA_ROOT, N_ROUNDS, POLICIES, PROJECT, THRESH, THRESHOLDS,
                                     WBM_SUMMARY)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prefixed(df, prefix, drop=()):
    keep = [c for c in df.columns if c not in ("policy", "round", *drop)]
    return df[["policy", "round", *keep]].rename(columns={c: prefix + c for c in keep})


def round_metrics():
    disc = pd.read_csv(ANALYSIS / "round_metrics_discovery.csv")
    pool = pd.read_csv(ANALYSIS / "surrogate_pool_metrics.csv")
    pool = pool[pool.policy.isin(POLICIES)]
    picks = pd.read_csv(ANALYSIS / "surrogate_queried_metrics.csv")
    picks = picks[picks["round"].astype(str) != "all"].astype({"round": int})   # drop pooled 1,800-pick rows
    ho = pd.read_csv(ANALYSIS / "heldout_metrics.csv")
    acq = pd.read_csv(ANALYSIS / "acquisition_analysis.csv").rename(columns={"policy_pool": "policy"})
    div = pd.read_csv(ANALYSIS / "diversity_per_round.csv")
    out = disc
    out = out.merge(prefixed(pool, "sel_pool_", drop=("ensemble",)), on=["policy", "round"], how="left")
    out = out.merge(prefixed(picks, "sel_picks_"), on=["policy", "round"], how="left")
    tl = "train_log_best_mp_val_mae_mean (selection-biased)"
    for s, pre in [("mp_test", "mptest_"), ("mp_val", "mpval_"), ("wbm_holdout", "wbmho_")]:
        x = ho[(ho.eval_set == s) & ho.policy.isin(POLICIES)].drop(columns=["eval_set", tl])
        out = out.merge(prefixed(x, pre), on=["policy", "round"], how="left")
    t = ho[(ho.eval_set == "mp_val") & ho.policy.isin(POLICIES)][["policy", "round", tl]]
    out = out.merge(t.rename(columns={tl: "trainlog_best_mp_val_mae_mean_selection_biased"}),
                    on=["policy", "round"], how="left")
    out = out.merge(prefixed(acq, "acq_", drop=("n_pool",)), on=["policy", "round"], how="left")
    out = out.merge(prefixed(div, "div_"), on=["policy", "round"], how="left")
    out.to_csv(ANALYSIS / "round_metrics.csv", index=False)
    return out


def summary(rm):
    ho = pd.read_csv(ANALYSIS / "heldout_metrics.csv")
    pool = pd.read_csv(ANALYSIS / "surrogate_pool_metrics.csv")
    div = pd.read_csv(ANALYSIS / "diversity_analysis.csv")
    gi = json.loads((ANALYSIS / "greedy_investigation.json").read_text())
    base = pd.read_csv(ANALYSIS / "baselines.csv")
    rows = []
    for pol in POLICIES:
        x = rm[rm.policy == pol]
        last = x[x["round"] == N_ROUNDS].iloc[0]
        d = div[(div.policy == pol) & (div.subset == "all acquired")].iloc[0]
        r = {"policy": pol, "kind": "measured (stored oracle labels of acquired materials)",
             "oracle_evals_incl_seed": int(last.oracle_evals_incl_seed), "acquired": int(last.acquired_cum),
             "stable_hits_le_0.1": int(last.cum_hits), "hit_rate": last.cum_hits / last.acquired_cum,
             **{f"n_le_{t:g}": int(last[f"cum_le_{t:g}"]) for t in THRESHOLDS},
             "best_target": float(last.best_so_far),
             "hits_excl_target_lt_-0.5": gi["hit_sensitivity"][pol]["hits_excluding_target_lt_-0.5"],
             "hits_excl_Pa_compounds": gi["hit_sensitivity"][pol]["hits_excluding_Pa_compounds"],
             "n_Pa_picks": gi["hit_sensitivity"][pol]["n_Pa_picks"],
             "first_round_hit_rate_below_base": int(x[x.hit_rate < 0.5368]["round"].min())
             if (x.hit_rate < 0.5368).any() else None}
        for s, pre in [("mp_test", "mptest"), ("wbm_holdout", "wbmho")]:
            e = ho[(ho.policy == pol) & (ho.eval_set == s) & (ho["round"] == N_ROUNDS)].iloc[0]
            for c in ["mae", "rmse", "r2", "spearman", "coverage_2sigma", "spearman_sigma_abs_err"]:
                r[f"{pre}_r18_{c}"] = e[c]
        p = pool[(pool.policy == pol) & (pool["round"] == N_ROUNDS)].iloc[0]
        r.update({"sel_pool_r18_mae": p.mae, "sel_pool_r18_spearman": p.spearman,
                  "sel_pool_r18_precision_top100": p.precision_top100})
        r.update({f"div_{c}": d[c] for c in ["n_unique_elements", "top_element", "top_element_share",
                                             "n_unique_chemsys", "n_unique_prototypes", "frac_binary"]})
        rows.append(r)
    pre = {"policy": "pretrained (round 0, MP only)", "kind": "derived (held-out evaluation)"}
    for s, pp in [("mp_test", "mptest"), ("wbm_holdout", "wbmho")]:
        e = ho[(ho.policy == "pretrained") & (ho.eval_set == s)].iloc[0]
        for c in ["mae", "rmse", "r2", "spearman", "coverage_2sigma", "spearman_sigma_abs_err"]:
            pre[f"{pp}_r18_{c}"] = e[c]
    rows.append(pre)
    for _, b in base[~base.kind.eq("measured")].iterrows():
        rows.append({"policy": b.baseline, "kind": f"{b.kind} baseline (same 1,800 budget)",
                     "acquired": b.n, "stable_hits_le_0.1": b["hits_le_0.1"], "hit_rate": b.hit_rate})
    s = pd.DataFrame(rows)
    s.to_csv(ANALYSIS / "metrics_summary.csv", index=False)
    return s


def manifest():
    inputs = sorted({*DATA_ROOT.glob("active_learning/*/round_*/selected.csv"),
                     *DATA_ROOT.glob("active_learning/*/round_*/revealed.csv"),
                     *DATA_ROOT.glob("active_learning/*/round_*/pool_predictions.csv"),
                     *DATA_ROOT.glob("active_learning/*/round_*/ensemble_predictions.npy"),
                     *DATA_ROOT.glob("active_learning/*/round_*/training_metrics.json"),
                     *DATA_ROOT.glob("active_learning/*/round_*/training_results.csv"),
                     *DATA_ROOT.glob("active_learning/*/round_*/cumulative_labeled.csv"),
                     *DATA_ROOT.glob("round_01_greedy_*.csv"),
                     DATA_ROOT / "wbm_oracle_labels.csv", DATA_ROOT / "initial_labeled_seed.csv",
                     DATA_ROOT / "initial_unlabeled_pool.csv", DATA_ROOT / "wbm_prepared" / "ids.npy",
                     DATA_ROOT / "mp_prepared" / "chemical_splits.npz"})
    scripts = sorted((ANALYSIS / "scripts").glob("*.py"))
    outputs = sorted([p for p in ANALYSIS.rglob("*") if p.is_file() and "scripts" not in p.parts
                      and "external" not in p.parts and p.name != "analysis_manifest.json"
                      and "__pycache__" not in p.parts])
    rel = lambda p: str(p.relative_to(DATA_ROOT)) if DATA_ROOT in p.parents else str(p.relative_to(PROJECT))
    m = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": "Phase 3 read-only scientific analysis",
        "data_root_local_copy": str(DATA_ROOT),
        "data_root_origin": "Modal volume enm5310-project-data:/workspace/ENM5310 (downloaded read-only with "
                            "`modal volume get`; nothing written back)",
        "config": {"path": "configs/sciloop.toml", "sha256": sha(PROJECT / "configs" / "sciloop.toml"),
                   "pinned_in_launch_manifest": json.loads(
                       (PROJECT / "configs" / "launch_manifest.json").read_text())["config"]["sha256"],
                   "stability_threshold_eV_per_atom": THRESH, "thresholds": THRESHOLDS,
                   "seed": 200, "batch": 100, "rounds": N_ROUNDS, "ensemble_members": 5},
        "analysis_random_seeds": {"wbm_holdout_selection": 20261203, "baseline_tie_break_and_random_draws": 20261204,
                                  "diversity_random_subsample": 20261205},
        "external_data": {"path": rel(WBM_SUMMARY), "sha256": sha(WBM_SUMMARY),
                          "source": "WBM summary table, Figshare file 64706751 (Matbench Discovery)",
                          "approval": "user approved download in chat (Phase 3)"},
        "user_approvals": [
            "Download of wbm-summary.csv.gz (metadata: formula, prototype, uncorrected WBM hull).",
            "Pool-wide use of stored oracle labels: evaluation only, retrospective, never fed to any policy.",
        ],
        "compute": {"local": f"{platform.platform()} python {platform.python_version()}",
                    "modal": "analysis/scripts/modal_eval.py: CPU-only (4 cores, 16 GiB) inference of saved "
                             "checkpoints with production load_model/predict_pool; no GPU, no training, "
                             "no writes to the volume"},
        "scripts_in_order": [rel(p) for p in [ANALYSIS / "scripts" / f for f in
                             ["s1_trajectories.py", "s2_discovery.py", "s3_surrogate_uncertainty.py",
                              "modal_eval.py", "s4_heldout.py", "s5_greedy_investigation.py",
                              "s6_diversity.py", "s7_acquisition.py", "s8_assemble.py"]]],
        "scripts": {rel(p): sha(p) for p in scripts},
        "inputs": {rel(p): sha(p) for p in inputs if p.exists()},
        "outputs": {rel(p): sha(p) for p in outputs},
    }
    (ANALYSIS / "analysis_manifest.json").write_text(json.dumps(m, indent=1))
    print("manifest:", len(m["inputs"]), "inputs,", len(m["scripts"]), "scripts,", len(m["outputs"]), "outputs")


def main():
    rm = round_metrics()
    s = summary(rm)
    print("round_metrics", rm.shape, "| metrics_summary", s.shape)
    manifest()


if __name__ == "__main__":
    main()
