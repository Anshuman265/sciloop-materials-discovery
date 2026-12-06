"""Stage 1: reconstruct every policy trajectory and run integrity / leakage checks.

Outputs:
  analysis/trajectories.csv      one row per acquired material (policy, round, rank, mu, sigma, label)
  analysis/integrity_checks.json every check, with pass/fail and evidence
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from analysis.scripts.common import (ANALYSIS, DATA_ROOT, K, N_ROUNDS, N_SEED, POLICIES, THRESH, _load_npy,
                                     _read_csv, oracle, pool_predictions, revealed, round_dir, seed_ids, selected)
from sciloop.acquisition import select
from sciloop.config import load_config

SEEDS = load_config().seeds
RULE = {"greedy": "greedy", "random": "random", "uncertainty": "uncertainty", "hybrid": "hybrid"}
REPORTED = {"greedy": 1705, "random": 980, "hybrid": 469, "uncertainty": 285}


def main():
    lab = oracle()
    seed = list(seed_ids())
    checks = {"data_root": str(DATA_ROOT)}

    # --- alignment: prepared WBM IDs vs oracle table ------------------------
    ids = _load_npy(DATA_ROOT / "wbm_prepared" / "ids.npy").astype(str)
    checks["alignment"] = {
        "n_wbm_ids": int(len(ids)), "n_oracle": int(len(lab)),
        "same_id_set": set(ids) == set(lab.index), "ids_unique": len(set(ids)) == len(ids),
        "seed_in_oracle": all(m in lab.index for m in seed), "n_seed": len(seed),
        "seed_labels_match_oracle": bool(np.allclose(
            _read_csv(DATA_ROOT / "initial_labeled_seed.csv").oracle_target.to_numpy(),
            lab.loc[seed].to_numpy(), atol=0)),
        "note": "byte-level embedding/ID alignment vs the original shards was verified in Phase 0 (0 mismatches)",
    }

    rows, pol_checks = [], {}
    for pol in POLICIES:
        queried = list(seed)
        qset = set(seed)
        c = {"rounds": []}
        for r in range(1, N_ROUNDS + 1):
            sel, rev, pool = selected(pol, r), revealed(pol, r), pool_predictions(pol, r)
            sid = sel.material_id.tolist()
            pool_ids = pool.material_id.tolist()
            mu, sd = pool.predicted_e_above_hull.to_numpy(), pool.uncertainty.to_numpy()
            idx = select(RULE[pol], mu, sd, K, round_number=r, seeds=SEEDS)
            repro = [pool_ids[i] for i in idx] == sid
            pos = {m: i for i, m in enumerate(pool_ids)}
            sel_mu_match = all(np.isclose(pool.predicted_e_above_hull.iloc[pos[m]], v, rtol=0, atol=1e-6)
                               for m, v in zip(sid, sel.predicted_e_above_hull) if m in pos)
            labels = lab.loc[sid].to_numpy()
            rc = {
                "round": r,
                "n_selected": len(sid), "unique": len(set(sid)) == K,
                "disjoint_from_queried": not (set(sid) & qset),
                "pool_is_complement_of_queried": set(pool_ids) == set(lab.index) - qset,
                "selection_reproduced_from_saved_pool_predictions": repro,
                "selected_mu_equals_pool_mu": sel_mu_match,
                "revealed_ids_equal_selected_in_order": rev.material_id.tolist() == sid,
                "revealed_labels_equal_oracle": bool(np.array_equal(rev.oracle_target.to_numpy(), labels)),
            }
            cum_p = round_dir(pol, r) / "cumulative_labeled.csv"
            if cum_p.exists():
                cum = set(_read_csv(cum_p).material_id.astype(str))
                rc["training_set_equals_seed_plus_revealed"] = cum == qset | set(sid)
            c["rounds"].append(rc)
            for rank, (m, mu_m, sd_m) in enumerate(zip(sid, sel.predicted_e_above_hull, sel.uncertainty)):
                rows.append({"policy": pol, "round": r, "rank": rank, "material_id": m,
                             "pred_mean": float(mu_m), "pred_std": float(sd_m),
                             "oracle_target": float(lab[m]), "hit": bool(lab[m] <= THRESH)})
            queried += sid
            qset |= set(sid)
        t = pd.DataFrame([x for x in rows if x["policy"] == pol])
        c["total_queried_incl_seed"] = len(qset)
        c["acquired"] = len(t)
        c["hits"] = int(t.hit.sum())
        c["reported_hits"] = REPORTED[pol]
        c["hits_match_reported"] = c["hits"] == REPORTED[pol]
        c["all_round_checks_pass"] = all(all(v for k, v in rc.items() if k != "round") for rc in c["rounds"])
        c["failed"] = [(rc["round"], k) for rc in c["rounds"] for k, v in rc.items() if k != "round" and not v]
        pol_checks[pol] = c
        print(pol, "hits", c["hits"], "reported", REPORTED[pol], "| all checks pass:", c["all_round_checks_pass"],
              "| failed:", c["failed"])
    checks["policies"] = pol_checks

    # Greedy historical Round 2: stale vs corrected selection
    stale = set(_read_csv(DATA_ROOT / "active_learning/greedy/round_02/selected.csv").material_id.astype(str))
    corr = set(selected("greedy", 2).material_id)
    later = set(pd.DataFrame(rows).query("policy=='greedy' and round>2").material_id)
    checks["greedy_round02_stale_vs_corrected"] = {
        "overlap": len(stale & corr), "stale_only": len(stale - corr),
        "stale_only_selected_later": len((stale - corr) & later),
        "official": "round_02_corrected (selection) + round_02/ (models)",
    }
    traj = pd.DataFrame(rows)
    traj.to_csv(ANALYSIS / "trajectories.csv", index=False)
    (ANALYSIS / "integrity_checks.json").write_text(json.dumps(checks, indent=2, default=str))
    print("wrote trajectories.csv", traj.shape)


if __name__ == "__main__":
    main()
