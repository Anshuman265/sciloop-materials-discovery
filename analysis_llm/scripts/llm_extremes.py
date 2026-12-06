"""Lowest hull and formation energies among the first 500 acquisitions (CPU only, read-only inputs).

    python analysis_llm/scripts/llm_extremes.py --policy llm_carbon_s0   # -> analysis_llm/llm_carbon_s0/

Per arm (the given LLM policy, the historical llm_s0 if different, and the four frozen baselines truncated
at round 5): lowest oracle E_hull (wbm_oracle_labels.csv) and lowest formation energy per atom from the
WBM summary (e_form_per_atom_wbm and e_form_per_atom_mp2020_corrected), with the material and formula.
All values are precomputed WBM DFT labels of acquired materials (ORACLE side); no new DFT calculations.
The shared 200-material seed is excluded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import DATA_ROOT, POLICIES, _read_csv, oracle, wbm_meta  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
HISTORICAL = "llm_s0"
N_ROUNDS = 5


def _arg(name: str, default: str) -> str:
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def llm_ids(policy: str) -> list:
    base = DATA_ROOT / "active_learning" / policy
    return pd.concat([_read_csv(base / f"round_{r:02d}" / "selected.csv", dtype={"material_id": str}).material_id
                      for r in range(1, N_ROUNDS + 1)]).tolist()


def main():
    policy = _arg("--policy", HISTORICAL)
    out = PROJECT / "analysis_llm" if policy == HISTORICAL else PROJECT / "analysis_llm" / policy
    out.mkdir(parents=True, exist_ok=True)
    traj = _read_csv(PROJECT / "analysis" / "trajectories.csv")
    traj = traj[traj.policy.isin(POLICIES) & (traj["round"] <= N_ROUNDS)]
    refs = [] if policy == HISTORICAL else [HISTORICAL] + (["llm_carbon_s0"] if policy != "llm_carbon_s0" else []) \
        + (["llm_fable_s0"] if policy not in ("llm_carbon_s0", "llm_fable_s0") else [])
    arms = [(policy, llm_ids(policy))] + [(r, llm_ids(r)) for r in refs] \
        + [(p, traj[traj.policy == p].material_id.astype(str).tolist()) for p in POLICIES]
    lab, meta = oracle(), wbm_meta()
    rows = []
    for pol, ids in arms:
        y = lab.loc[ids]
        m = meta.loc[ids]
        row = {"policy": pol, "n_acquired": len(ids), "hits_le_0.1_ORACLE": int((y <= 0.1).sum()),
               "n_le_0_ORACLE": int((y <= 0.0).sum())}
        for col, key in (("e_hull", None), ("e_form_wbm", "e_form_per_atom_wbm"),
                         ("e_form_mp2020", "e_form_per_atom_mp2020_corrected")):
            s = y if key is None else m[key]
            mid = s.idxmin()
            row.update({f"lowest_{col}_ORACLE": float(s.min()), f"lowest_{col}_material": mid,
                        f"lowest_{col}_formula": meta.loc[mid, "formula"]})
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(out / "extremes_first5.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
