"""Synthetic project roots for CPU tests (no real data, no GPU)."""
from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sciloop.acquisition import select
from sciloop.config import load_config
from sciloop.data import WBMData, load_oracle_lookup
from sciloop.model import AtomTransformer

N_WBM = 400
N_SEED = 20
K = 10
ROUNDS = 3

# Optional real-data root (a read-only copy of /workspace/ENM5310).
REAL_ROOT = os.environ.get("SCILOOP_TEST_ROOT")


def small_config(root: Path):
    cfg = load_config(root=root)
    budget = dataclasses.replace(
        cfg.budget, initial_seed=N_SEED, acquisition_size=K, n_rounds=ROUNDS,
        oracle_budget=N_SEED + ROUNDS * K, candidate_pool=N_WBM)
    storage = dataclasses.replace(cfg.storage, backup=False)
    return dataclasses.replace(cfg, budget=budget, storage=storage)


def make_root(root: Path, policies=("random", "uncertainty", "hybrid")):
    """Write a miniature project root mirroring the real file layout."""
    root = Path(root)
    rng = np.random.default_rng(0)
    ids = np.array([f"wbm-1-{i}" for i in range(1, N_WBM + 1)])
    labels = rng.normal(0.1, 0.2, N_WBM)
    pd.DataFrame({"material_id": ids, "oracle_target": labels}).to_csv(root / "wbm_oracle_labels.csv", index=False)

    seed_ids = rng.choice(ids, N_SEED, replace=False)
    lab = dict(zip(ids, labels))
    pd.DataFrame({"material_id": seed_ids, "oracle_target": [lab[m] for m in seed_ids]}).to_csv(
        root / "initial_labeled_seed.csv", index=False)
    pool = pd.DataFrame({"material_id": [m for m in ids if m not in set(seed_ids)]})
    pool["predicted_e_above_hull"] = rng.normal(0.15, 0.3, len(pool))
    pool["uncertainty"] = rng.gamma(2.0, 0.01, len(pool))
    pool.to_csv(root / "initial_unlabeled_pool.csv", index=False)

    cfg = small_config(root)
    for pol in policies:
        idx = select(cfg.policy(pol).rule, pool.predicted_e_above_hull.to_numpy(),
                     pool.uncertainty.to_numpy(), K, round_number=1, seeds=cfg.seeds)
        sel = pool.iloc[idx].copy(); sel["round"] = 1; sel["policy"] = pol
        sel.to_csv(root / f"round_01_{pol}_selected.csv", index=False)
        rev = sel[["material_id"]].copy(); rev["oracle_target"] = [lab[m] for m in rev.material_id]
        rev.to_csv(root / f"round_01_{pol}_revealed.csv", index=False)

    (root / "ensemble").mkdir()
    torch.manual_seed(0)
    for m in range(5):
        torch.save(AtomTransformer().state_dict(), root / "ensemble" / f"model_{m}.pt")
    # Labels as production reads them (CSV round-trip), not the in-memory floats.
    return ids, load_oracle_lookup(root / "wbm_oracle_labels.csv")


def wbm_stub(ids) -> WBMData:
    return WBMData(embeddings=None, offsets=None, ids=np.asarray(ids), id_to_idx={m: i for i, m in enumerate(ids)})


class StubCompute:
    """Deterministic stand-ins for inference and training (no real compute)."""

    def __init__(self, fail_at=None):
        self.fail_at = fail_at          # (round, member) to raise at
        self.predict_calls = []
        self.train_calls = []

    def predict(self, checkpoint_paths, pool_ids):
        self.predict_calls.append(len(pool_ids))
        out = np.zeros((len(checkpoint_paths), len(pool_ids)), dtype=np.float32)
        for m, p in enumerate(checkpoint_paths):
            h = int(hashlib.sha256(Path(p).read_bytes()).hexdigest()[:8], 16)
            r = np.random.default_rng(h)
            vals = {mid: r.normal() for mid in sorted(pool_ids)}
            out[m] = [vals[mid] for mid in pool_ids]
        return out

    def train(self, member, ckpt_in, ckpt_out, labeled_ids, round_number, revealed_lookup):
        if self.fail_at == (round_number, member):
            raise RuntimeError("simulated crash")
        assert set(labeled_ids) <= set(revealed_lookup), "training saw an unrevealed label"
        assert len(revealed_lookup) == len(labeled_ids), "lookup holds more than revealed labels"
        self.train_calls.append((round_number, member))
        state = torch.load(ckpt_in, map_location="cpu", weights_only=True)
        state = {k: v + 1e-3 * (round_number + 1) for k, v in state.items()}
        partial = Path(str(ckpt_out) + ".partial")
        torch.save(state, partial)
        partial.replace(ckpt_out)
        return 0.03, [{"epoch": 1, "train_mse_normalized": 0.01, "val_mae_eV_per_atom": 0.03}]
