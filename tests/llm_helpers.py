"""Miniature project roots and stub planners for LLM-controller CPU tests (no API, no GPU)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sciloop.config import load_config
from sciloop.llm_controller.metadata import build_controller_metadata
from tests.helpers import K, N_SEED, N_WBM, ROUNDS, make_root

PROJECT = Path(__file__).resolve().parents[1]
LLM_CONFIG = PROJECT / "configs" / "sciloop_llm.toml"
ELEMENTS = ["Li", "Na", "O", "S", "Se", "Fe", "Ni", "Sn", "In", "La", "Ce", "Rh"]
PROTOS = ["AB_cP2_221_a_b", "AB2_hP3_191_a_d", "ABC_oP12_62_c_c_c", "A2BC_cF16_225_c_a_b"]


def make_llm_root(root: Path):
    """make_root (no baseline Round 1 files) + pretrained predictions + whitelisted metadata."""
    root = Path(root)
    ids, lookup = make_root(root, policies=())
    rng = np.random.default_rng(1)
    pd.DataFrame({"material_id": ids, "predicted_e_above_hull": rng.normal(0.15, 0.3, len(ids)),
                  "uncertainty": rng.gamma(2.0, 0.01, len(ids))}).to_csv(
        root / "wbm_ensemble_predictions.csv", index=False)
    rows = []
    for m in ids:
        n_el = int(rng.choice([2, 3, 4], p=[0.4, 0.45, 0.15]))
        els = rng.choice(ELEMENTS, n_el, replace=False)
        rows.append({"material_id": m, "formula": " ".join(f"{e}{int(rng.integers(1, 4))}" for e in els),
                     "n_sites": float(rng.integers(2, 20)),
                     "protostructure_spglib_initial_structure": f"{PROTOS[int(rng.integers(len(PROTOS)))]}:"
                                                               + "-".join(sorted(els)),
                     # forbidden columns present in the source summary, as in the real file
                     "e_above_hull_mp2020_corrected_ppd_mp": lookup[m], "volume": 10.0})
    summary = root / "summary.csv.gz"
    pd.DataFrame(rows).to_csv(summary, index=False)
    meta = root / "controller_metadata.csv.gz"
    sha = build_controller_metadata(summary, ids, meta)
    return ids, lookup, meta, sha


def llm_config(root: Path, meta: Path, sha: str, n_rounds: int = ROUNDS, **llm_overrides):
    cfg = load_config(LLM_CONFIG, root=root)
    budget = dataclasses.replace(cfg.budget, initial_seed=N_SEED, acquisition_size=K, n_rounds=n_rounds,
                                 oracle_budget=N_SEED + n_rounds * K, candidate_pool=N_WBM)
    storage = dataclasses.replace(cfg.storage, backup=False)
    llm = dict(cfg.extensions["llm"], min_quota=1, min_n=3, metadata_csv=str(meta), metadata_sha256=sha)
    llm.update(llm_overrides)
    return dataclasses.replace(cfg, budget=budget, storage=storage, extensions=dict(cfg.extensions, llm=llm))


def atom(kind, values=(), low=None, high=None, negate=False):
    return {"kind": kind, "values": list(values), "low": low, "high": high, "negate": negate}


def F(*clauses):
    """F([a1, a2], [a3]) -> (a1 OR a2) AND a3."""
    return {"all_of": [{"any_of": list(c)} for c in clauses]}


def hyp(hid, typ, flt, key="mu_asc", k=None, mpc=None, quota=1, overflow=False, p=0.5,
        metric="hit_rate_at_least", thr=0.5, revises=None, scope="region", comp="unrestricted", allowed=()):
    return {"id": hid, "type": typ, "claim": f"test hypothesis {hid}", "revises": revises, "filter": flt,
            "ranking": {"key": key, "k": k, "max_per_chemsys": mpc}, "quota": quota, "accept_overflow": overflow,
            "forecast": {"hit_rate": p}, "success_criterion": {"metric": metric, "threshold": thr},
            "selection_scope": scope, "composition_scope": comp, "allowed_composition": list(allowed)}


def plan(hyps, notebook="note"):
    keys = ("promising_regions", "underexplored_regions", "surrogate_weaknesses", "high_uncertainty_regions",
            "lessons_from_previous_rounds")
    return {"landscape_assessment": {k: [] for k in keys}, "hypotheses": hyps, "notebook": notebook}


def test_plan(ctx=None):
    """A valid 10-pick plan, internally consistent under the consistency audit (no critical flags):
    composed filters, a group, a negated element pair, a negated element, a sigma bound sampled by a
    random ranking, and the ranking kinds mu_asc, mu_minus_k_sigma, sigma_desc and random. Ordered
    rankings declare selection_scope top_ranked; the random one declares region."""
    return plan([
        hyp("H1", "exploit_family", F([atom("contains_group", ["transition_3d"])],
                                      [atom("element_pair_any", ["Fe-O"], negate=True)]),
            mpc=2, quota=4, overflow=True, p=0.6, thr=0.5, scope="top_ranked",
            comp="inclusive", allowed=["transition_3d"]),
        hyp("H2", "probe_surrogate_weakness", F([atom("contains_any", ["O"])],
                                                [atom("contains_any", ["Li"], negate=True)]),
            key="mu_minus_k_sigma", k=1.0, quota=3, metric="median_residual_below", thr=0.0, scope="top_ranked"),
        hyp("H3", "uncertainty_resolution", F(),
            key="sigma_desc", quota=2, metric="median_abs_residual_at_least", thr=0.05, scope="top_ranked"),
        hyp("H4", "explore_unqueried_region", F([atom("unqueried_chemsys")], [atom("arity_in", ["3"])],
                                                [atom("sigma_quantile_range", low=0.5, high=1.0)]),
            key="random", quota=1, p=0.3, thr=0.3),
    ])


def read_json(p):
    return json.loads(Path(p).read_text())
