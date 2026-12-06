"""Frozen-baseline reference for the 5-round LLM campaign (read-only on Phase 3 outputs).

Reads analysis/round_metrics_discovery.csv and analysis/trajectories.csv (never written),
keeps rounds 1..N_ROUNDS only, cross-checks per-round hits against the per-pick oracle
reveals, and writes analysis_llm/baseline_first5_reference.{csv,json}. Hits are oracle
labels (e_above_hull <= 0.1 eV/atom) of acquired materials; the shared 200-material seed is
excluded. 18-round results are deliberately not used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("greedy", "random", "uncertainty", "hybrid")
N_ROUNDS, K, SEED, THRESHOLD = 5, 100, 200, 0.1


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(analysis: Path) -> pd.DataFrame:
    m = pd.read_csv(analysis / "round_metrics_discovery.csv")
    t = pd.read_csv(analysis / "trajectories.csv")
    m = m[m.policy.isin(POLICIES) & (m["round"] <= N_ROUNDS)].copy()
    t = t[t.policy.isin(POLICIES) & (t["round"] <= N_ROUNDS)]
    if sorted(m.groupby("policy").size().items()) != sorted((p, N_ROUNDS) for p in POLICIES):
        raise SystemExit("round_metrics_discovery.csv does not contain rounds 1..5 for every baseline")
    # cross-check against per-pick oracle labels
    chk = t.assign(hit=t.oracle_target <= THRESHOLD).groupby(["policy", "round"]).agg(
        n=("material_id", "size"), uniq=("material_id", "nunique"), hits=("hit", "sum"))
    for (p, r), row in chk.iterrows():
        mrow = m[(m.policy == p) & (m["round"] == r)].iloc[0]
        if row.n != K or row.uniq != K or int(row.hits) != int(mrow.hits):
            raise SystemExit(f"cross-check failed for {p} round {r}: {row.to_dict()} vs hits={mrow.hits}")
    for p in POLICIES:
        if t[t.policy == p].material_id.nunique() != N_ROUNDS * K:
            raise SystemExit(f"{p}: repeated material within rounds 1..{N_ROUNDS}")
    out = m[["policy", "round", "acquired_cum", "oracle_evals_incl_seed", "hits", "hit_rate", "cum_hits",
             "best_so_far", "cum_le_0", "cum_le_0.05"]].rename(columns={"oracle_evals_incl_seed": "B"})
    return out.sort_values(["policy", "round"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, default=ROOT / "analysis")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis_llm")
    a = ap.parse_args()
    ref = build(a.analysis)
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / "baseline_first5_reference.csv"
    if csv.exists() and csv.read_text() != ref.to_csv(index=False):
        raise SystemExit(f"{csv} exists with different content; refusing to overwrite")
    csv.write_text(ref.to_csv(index=False))
    final = ref[ref["round"] == N_ROUNDS].set_index("policy")
    summary = {
        "description": "Frozen baselines restricted to their first 5 rounds (B = 700 oracle evaluations "
                       "incl. 200 seed). Reference for the 5-round LLM campaign; 18-round results not used.",
        "n_rounds": N_ROUNDS, "acquisition_size": K, "initial_seed": SEED, "threshold_ev_per_atom": THRESHOLD,
        "hits_at_B700": {p: int(final.loc[p, "cum_hits"]) for p in POLICIES},
        "cum_hits_by_B": {p: dict(zip(ref[ref.policy == p].B.astype(int).astype(str),
                                      ref[ref.policy == p].cum_hits.astype(int))) for p in POLICIES},
        "inputs_sha256": {f: sha256(a.analysis / f) for f in ("round_metrics_discovery.csv", "trajectories.csv")},
        "output_csv_sha256": sha256(csv),
    }
    (a.out / "baseline_first5_reference.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["hits_at_B700"]), "->", a.out)


if __name__ == "__main__":
    main()
