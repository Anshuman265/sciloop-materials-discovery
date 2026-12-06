"""Stage A: retrospective comparison of controllers replayed on the five saved llm_carbon_s0 states.

    python analysis_llm/scripts/stage_a_analysis.py      # -> analysis_llm/stage_a/

Inputs (read-only): <DATA_ROOT>/llm_stage_a/<model>/round_NN/ (replay outputs), the llm_carbon_s0 campaign
(states, pool predictions, historical picks), wbm_oracle_labels.csv and the WBM summary. Oracle labels are
used ONLY here, retrospectively: the models never saw the labels of the materials they picked.

This is NOT an independent discovery campaign. Every replay of round r sees Carbon's round-r state (built
from Carbon's own earlier picks and reveals); a model's picks never change its later states.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.scripts.common import DATA_ROOT, _read_csv, oracle, wbm_meta  # noqa: E402
from analysis.scripts.s6_diversity import stats as diversity_stats  # noqa: E402
from sciloop.llm_controller.calibration import p_stable  # noqa: E402
from sciloop.llm_controller.evaluate import evaluate_plan  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "analysis_llm" / "stage_a"
STAGE = DATA_ROOT / "llm_stage_a"
CARBON = DATA_ROOT / "active_learning" / "llm_carbon_s0"
FABLE = DATA_ROOT / "active_learning" / "llm_fable_s0"
MODELS = ("fable", "carbon", "astra")
N_ROUNDS, K, TAU = 5, 100, 0.1
MIN_N, ALPHA, CONF = 10, 0.05, 0.90                       # [llm] min_n, verdict_alpha, wilson_conf (all configs)


def _json(p: Path):
    return json.loads(_read_text(p))


def _read_text(p: Path) -> str:
    return Path(p).read_text()


def greedy_top(r: int) -> set:
    pp = _read_csv(CARBON / f"round_{r:02d}" / "pool_predictions.csv", dtype={"material_id": str})
    return set(pp.sort_values(["predicted_e_above_hull", "material_id"]).material_id.head(K))


def campaign_picks(exp: Path, r: int) -> pd.DataFrame:
    return _read_csv(exp / f"round_{r:02d}" / "selected.csv", dtype={"material_id": str})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab, meta = oracle(), wbm_meta()
    cal = _json(CARBON / "seed_calibration.json")
    rows, hyp_rows, picks_all = [], [], {}
    for m in MODELS:
        for r in range(1, N_ROUNDS + 1):
            d = STAGE / m / f"round_{r:02d}"
            s = _json(d / "replay_summary.json") if (d / "replay_summary.json").exists() else None
            if s is None:
                rows.append({"model": m, "round": r, "status": "not_run"})
                continue
            cost = s["cost"]
            row = {"model": m, "round": r, "status": s["status"], "calls": cost["calls"],
                   "revision_calls": s.get("revision_calls"), "api_usd": cost["usd_estimate"],
                   "api_seconds": cost["api_seconds"], **{f"tok_{k}": v for k, v in cost["tokens"].items()},
                   "served": ";".join(sorted({f"{(_json(f).get('served_model'))}|{_json(f).get('served_provider')}"
                                              for f in d.glob("response_*.json")}))}
            valid = [json.loads(_read_text(f)) for f in sorted(d.glob("validator_report_*.json"))]
            row["validator_statuses"] = ";".join(v["status"] for v in valid)
            if s["status"] == "accepted":
                sel = _read_csv(d / "selected_replay.csv", dtype={"material_id": str})
                ids = sel.material_id.tolist()
                picks_all[(m, r)] = ids
                y = lab.loc[ids]
                plan = _json(d / "plan_validated.json")["plan"]
                p = sel.copy()
                p["y"] = y.to_numpy()
                p["fallback"] = p.hypothesis_id.isna()
                p["surrogate_p_stable"] = p_stable(p.predicted_e_above_hull, p.uncertainty, cal, TAU)
                ev = evaluate_plan(plan, p, tau=TAU, min_n=MIN_N, alpha=ALPHA, conf=CONF)
                for h, hp in zip(ev["hypotheses"], plan["hypotheses"]):
                    hyp_rows.append({"model": m, "round": r, "id": h["id"], "type": hp["type"],
                                     "quota": h["quota"], "n_assigned": h["n_assigned"],
                                     "verdict_ORACLE": h["outcome"]["verdict"],
                                     "hits_ORACLE": int((p[p.hypothesis_id == h["id"]].y <= TAU).sum()),
                                     "llm_brier": (h["forecast"] or {}).get("llm_brier"),
                                     "surrogate_brier": (h["forecast"] or {}).get("surrogate_brier"),
                                     "llm_forecast_FORECAST": hp["forecast"]["hit_rate"]})
                row.update({"n_picks": len(ids), "unique": len(set(ids)) == len(ids),
                            "hits_ORACLE": int((y <= TAU).sum()), "n_le_0_ORACLE": int((y <= 0).sum()),
                            "greedy_top100_overlap": len(set(ids) & greedy_top(r)),
                            "overlap_carbon_campaign_pick": len(set(ids) & set(campaign_picks(CARBON, r).material_id)),
                            "n_hypotheses": len(plan["hypotheses"]),
                            "mean_mu_FORECAST": float(sel.predicted_e_above_hull.mean()),
                            "critical_flags": len(s.get("critical_flags") or [])})
            rows.append(row)
    rnd = pd.DataFrame(rows)

    # references on the same states: the round's greedy top-100 (same surrogate), Carbon's campaign picks
    ref = []
    for r in range(1, N_ROUNDS + 1):
        g = sorted(greedy_top(r))
        c = campaign_picks(CARBON, r).material_id.tolist()
        for name, ids in (("greedy_top100_same_state", g), ("carbon_campaign_picks", c)):
            y = lab.loc[ids]
            picks_all[(name, r)] = ids
            ref.append({"model": name, "round": r, "status": "reference", "n_picks": len(ids),
                        "hits_ORACLE": int((y <= TAU).sum()), "n_le_0_ORACLE": int((y <= 0).sum()),
                        "greedy_top100_overlap": len(set(ids) & set(g))})
    rnd = pd.concat([rnd, pd.DataFrame(ref)], ignore_index=True)
    rnd.to_csv(OUT / "stage_a_rounds.csv", index=False)

    # pairwise overlap between model selections, per round
    names = list(MODELS) + ["greedy_top100_same_state", "carbon_campaign_picks"]
    ov = []
    for r in range(1, N_ROUNDS + 1):
        for a, b in itertools.combinations(names, 2):
            if (a, r) in picks_all and (b, r) in picks_all:
                ov.append({"round": r, "a": a, "b": b, "overlap": len(set(picks_all[(a, r)]) & set(picks_all[(b, r)]))})
    ov = pd.DataFrame(ov)
    ov.to_csv(OUT / "stage_a_pairwise_overlap.csv", index=False)

    hyp = pd.DataFrame(hyp_rows)
    hyp.to_csv(OUT / "stage_a_hypotheses.csv", index=False)

    # aggregates over the five rounds (only models with all five rounds accepted are totalled as /500)
    agg, div = [], []
    fable_hist = sum(int((lab.loc[campaign_picks(FABLE, r).material_id] <= TAU).sum()) for r in range(1, 6))
    for name in names:
        sub = rnd[(rnd.model == name) & rnd.status.isin(["accepted", "reference"])]
        ids = [i for r in range(1, N_ROUNDS + 1) for i in picks_all.get((name, r), [])]
        a = {"model": name, "rounds_completed": len(sub), "n_picks": len(ids),
             "hits_ORACLE": int(sub.hits_ORACLE.sum()), "hit_rate": float(sub.hits_ORACLE.sum() / max(len(ids), 1)),
             "n_le_0_ORACLE": int(sub.n_le_0_ORACLE.sum()), "greedy_top100_overlap": int(sub.greedy_top100_overlap.sum())}
        if name in MODELS:
            allr = rnd[rnd.model == name]
            a.update({"api_usd": float(allr.api_usd.fillna(0).sum()), "api_seconds": float(allr.api_seconds.fillna(0).sum()),
                      "calls": int(allr.calls.fillna(0).sum()), "revision_calls": int(allr.revision_calls.fillna(0).sum()),
                      "failed_rounds": int((allr.status == "failed").sum()),
                      "input_tokens": int(allr.tok_input_tokens.fillna(0).sum()),
                      "output_tokens": int(allr.tok_output_tokens.fillna(0).sum()),
                      "reasoning_tokens": int(allr.tok_thinking_tokens.fillna(0).sum())})
            a["usd_per_hit"] = a["api_usd"] / a["hits_ORACLE"] if a["hits_ORACLE"] else None
        if ids:
            div.append({"model": name, **diversity_stats(ids, meta, lab)})
        agg.append(a)
    agg = pd.DataFrame(agg)
    full = {r["model"]: (int(r["hits_ORACLE"]), int(r["n_picks"])) for _, r in agg.iterrows()}
    tests = []
    for a, b in [("astra", "fable"), ("astra", "carbon"), ("fable", "carbon"), ("astra", "greedy_top100_same_state"),
                 ("fable", "greedy_top100_same_state"), ("carbon", "greedy_top100_same_state"),
                 ("carbon", "carbon_campaign_picks")]:
        if full.get(a, (0, 0))[1] == 500 and full.get(b, (0, 0))[1] == 500:
            ha, hb = full[a][0], full[b][0]
            tests.append({"a": a, "b": b, "hits_a": ha, "hits_b": hb, "diff_points": (ha - hb) / 5,
                          "fisher_p": float(fisher_exact([[ha, 500 - ha], [hb, 500 - hb]])[1])})
    for m in MODELS:
        if full.get(m, (0, 0))[1] == 500:
            tests.append({"a": m, "b": "fable_campaign_historical (different states)", "hits_a": full[m][0],
                          "hits_b": fable_hist, "diff_points": (full[m][0] - fable_hist) / 5,
                          "fisher_p": float(fisher_exact([[full[m][0], 500 - full[m][0]], [fable_hist, 500 - fable_hist]])[1])})
    agg.to_csv(OUT / "stage_a_aggregate.csv", index=False)
    pd.DataFrame(div).to_csv(OUT / "stage_a_diversity.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "stage_a_tests.csv", index=False)
    if not hyp.empty:
        hyp.groupby(["model", "verdict_ORACLE"]).size().unstack(fill_value=0).to_csv(OUT / "stage_a_verdicts.csv")
    pd.DataFrame([{"model": m, "round": r, "material_id": i} for (m, r), ids in picks_all.items() if m in MODELS
                  for i in ids]).to_csv(OUT / "stage_a_selected_ids.csv", index=False)
    print(agg.to_string(index=False))
    print(pd.DataFrame(tests).to_string(index=False))
    print(pd.DataFrame(div)[["model", "n_unique_prototypes", "n_unique_chemsys", "n_unique_elements",
                             "element_entropy", "top_element", "top_element_share"]].to_string(index=False))
    if not hyp.empty:
        print(hyp.groupby(["model", "verdict_ORACLE"]).size().unstack(fill_value=0))
        print(hyp.groupby(["model", "type"]).size().unstack(fill_value=0))
    print(rnd[["model", "round", "status", "hits_ORACLE", "greedy_top100_overlap", "calls", "api_usd",
               "api_seconds", "validator_statuses"]].to_string(index=False))
    print(ov.pivot_table(index=["a", "b"], values="overlap", aggfunc="sum").to_string())


if __name__ == "__main__":
    main()
