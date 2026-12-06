"""Validation of a round's outputs before its completion marker is written."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .acquisition import select
from .model import AtomTransformer


class RoundValidationError(AssertionError):
    pass


def validate_round(round_dir, *, round_number, policy, rule, prior_queried,
                   oracle_lookup, cfg, check_models=True, reproduce_selection=True):
    """Raise RoundValidationError listing every failed check.

    reproduce_selection=False skips the acquisition.select() replay; callers
    with their own selection rule (the LLM controller) replay it themselves.
    """
    rd = Path(round_dir)
    k = cfg.budget.acquisition_size
    n_members = cfg.model.ensemble_size
    errors = []

    def chk(cond, msg):
        if not cond:
            errors.append(msg)
        return cond

    required = ["selected.csv", "revealed.csv", "cumulative_labeled.csv",
                "pool_predictions.csv", "training_metrics.json"]
    required += [f"model_{m}.pt" for m in range(n_members)]
    if round_number >= 2:
        required.append("ensemble_predictions.npy")
    missing = [f for f in required if not (rd / f).exists()]
    if missing:
        raise RoundValidationError(f"{rd}: missing {missing}")

    sel = pd.read_csv(rd / "selected.csv")
    rev = pd.read_csv(rd / "revealed.csv")
    cum = pd.read_csv(rd / "cumulative_labeled.csv")
    pp = pd.read_csv(rd / "pool_predictions.csv")
    sel_ids = sel.material_id.astype(str).tolist()

    # Selection
    chk(len(sel_ids) == k and len(set(sel_ids)) == k, f"selected: expected {k} unique IDs")
    chk(not (set(sel_ids) & prior_queried), "selected overlaps previously queried materials")
    chk(not [c for c in sel.columns if "oracle" in c], "selected.csv contains oracle columns")
    chk((sel["policy"] == policy).all() and (sel["round"] == round_number).all(),
        "selected.csv round/policy columns")

    # Pool and predictions
    pool_ids = pp.material_id.astype(str).tolist()
    chk(len(pool_ids) == cfg.budget.candidate_pool - len(prior_queried),
        "pool size != candidate pool - previously queried")
    chk(not (set(pool_ids) & prior_queried), "pool contains queried materials")
    chk(set(sel_ids) <= set(pool_ids), "selected IDs not in pool")
    if round_number >= 2:
        npy = np.load(rd / "ensemble_predictions.npy")
        chk(npy.shape == (n_members, len(pool_ids)), f"ensemble_predictions shape {npy.shape}")
        if npy.shape == (n_members, len(pool_ids)):
            chk(np.allclose(npy.mean(0), pp.predicted_e_above_hull, atol=1e-6), "csv mean != npy mean")
            chk(np.allclose(npy.std(0), pp.uncertainty, atol=1e-6), "csv std != npy std")
            mu, sigma = npy.mean(0), npy.std(0)
        else:
            mu = sigma = None
    else:
        mu = pp.predicted_e_above_hull.to_numpy()
        sigma = pp.uncertainty.to_numpy()
    if mu is not None and reproduce_selection:
        idx = select(rule, mu, sigma, k, round_number=round_number, seeds=cfg.seeds)
        chk([pool_ids[i] for i in idx] == sel_ids, "selection does not reproduce from stored predictions")

    # Reveal
    chk(rev.material_id.astype(str).tolist() == sel_ids, "revealed IDs != selected IDs")
    chk(all(oracle_lookup[m] == t for m, t in zip(rev.material_id.astype(str), rev.oracle_target)),
        "revealed labels != oracle")

    # Cumulative
    expected = prior_queried | set(sel_ids)
    cum_ids = cum.material_id.astype(str).tolist()
    chk(len(cum_ids) == len(expected) and set(cum_ids) == expected, "cumulative_labeled mismatch")
    chk(all(oracle_lookup[m] == t for m, t in zip(cum_ids, cum.oracle_target)), "cumulative labels != oracle")

    # Training
    metrics = json.loads((rd / "training_metrics.json").read_text())
    chk([m["member"] for m in metrics] == list(range(n_members)), "training_metrics members")
    chk(all(np.isfinite(m["best_mp_val_mae"]) for m in metrics), "non-finite best MP val MAE")
    if check_models:
        for m in range(n_members):
            try:
                state = torch.load(rd / f"model_{m}.pt", map_location="cpu", weights_only=True)
                AtomTransformer().load_state_dict(state, strict=True)
            except Exception as e:  # noqa: BLE001
                errors.append(f"model_{m}.pt does not load: {e}")
    chk(not list(rd.glob("*.partial")), "leftover .partial checkpoint")

    if errors:
        raise RoundValidationError(f"{rd}:\n  - " + "\n  - ".join(errors))
