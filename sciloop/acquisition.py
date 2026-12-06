"""Acquisition policies.

Source: notebook cell 81 (Round 1 for all four policies) and cell 9
(Greedy rounds 3-18). Every rule returns positions into the current pool,
ordered by priority. Lower predicted energy above hull is better.

Sorting uses kind="stable" (as cell 9's Greedy). Cell 81 used NumPy's default
sort; for the stored Round 1 inputs both give identical selections (tested).

Random seeds (approved Phase 0 decision):
    Round 1:      default_rng(43)            -- cell 81, already executed
    Round r >= 2: default_rng([43, r])
"""
from __future__ import annotations

import numpy as np

RULES = ("random", "greedy", "uncertainty", "hybrid")


def greedy(mu, sigma, k, rng=None, kind="stable"):
    """Lowest ensemble-mean prediction first."""
    return np.argsort(mu, kind=kind)[:k]


def uncertainty(mu, sigma, k, rng=None, kind="stable"):
    """Highest ensemble standard deviation first."""
    return np.argsort(-sigma, kind=kind)[:k]


def hybrid_score(mu, sigma):
    """cell 81: standardized score over the current pool, lower is better.

    Computed in float64 (cell 81 read mu/sigma from CSV as float64).
    """
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    mu_z = (mu - mu.mean()) / (mu.std() + 1e-8)
    sigma_z = (sigma - sigma.mean()) / (sigma.std() + 1e-8)
    return mu_z - sigma_z


def hybrid(mu, sigma, k, rng=None, kind="stable"):
    return np.argsort(hybrid_score(mu, sigma), kind=kind)[:k]


def random(mu, sigma, k, rng=None, kind="stable"):
    """Uniform without replacement over pool positions (cell 81)."""
    if rng is None:
        raise ValueError("random acquisition needs an explicit rng")
    return rng.choice(len(mu), k, replace=False)


_DISPATCH = {"random": random, "greedy": greedy, "uncertainty": uncertainty, "hybrid": hybrid}


def random_rng(round_number: int, seeds) -> np.random.Generator:
    if round_number == 1:
        return np.random.default_rng(seeds.random_round1_rng)
    return np.random.default_rng(list(seeds.random_round_rng) + [round_number])


def select(rule, mu, sigma, k, *, round_number, seeds, kind="stable"):
    """Return k pool positions chosen by `rule`. Uses no oracle information."""
    if rule not in _DISPATCH:
        raise KeyError(f"unknown acquisition rule {rule!r}")
    rng = random_rng(round_number, seeds) if rule == "random" else None
    idx = np.asarray(_DISPATCH[rule](np.asarray(mu), np.asarray(sigma), k, rng=rng, kind=kind))
    if len(idx) != k or len(np.unique(idx)) != k:
        raise AssertionError(f"{rule}: expected {k} unique positions, got {len(np.unique(idx))}")
    return idx
