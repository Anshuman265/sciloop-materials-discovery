"""Per-round candidate frame: unqueried pool, surrogate mu/sigma, whitelisted metadata.

Row order is the pool order of pool_predictions.csv (prepared-array order for
rounds >= 2, initial_unlabeled_pool.csv order for round 1). All ties in the
allocator are broken by this order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CandidateFrame:
    ids: np.ndarray            # (n,) str
    mu: np.ndarray             # (n,) float64
    sigma: np.ndarray          # (n,) float64
    sigma_q: np.ndarray        # (n,) float64, empirical quantile of sigma within this pool, in (0, 1]
    elements: list             # (n,) tuples of element symbols
    arity: np.ndarray
    chemsys: np.ndarray        # (n,) str
    prototype: np.ndarray      # (n,) str
    n_sites: np.ndarray
    _element_masks: dict = field(default_factory=dict, repr=False)

    def __len__(self):
        return len(self.ids)

    @classmethod
    def build(cls, pool_predictions: pd.DataFrame, metadata: pd.DataFrame) -> "CandidateFrame":
        """pool_predictions: material_id, predicted_e_above_hull, uncertainty (pool order)."""
        ids = pool_predictions.material_id.astype(str).to_numpy()
        if not set(ids) <= set(metadata.index):
            missing = [m for m in ids if m not in metadata.index]
            raise KeyError(f"{len(missing)} pool IDs have no controller metadata")
        meta = metadata.loc[ids]
        mu = pool_predictions.predicted_e_above_hull.to_numpy(dtype=np.float64)
        sigma = pool_predictions.uncertainty.to_numpy(dtype=np.float64)
        return cls(
            ids=ids, mu=mu, sigma=sigma, sigma_q=sigma_quantiles(sigma),
            elements=list(meta.elements), arity=meta.arity.to_numpy(np.int64),
            chemsys=meta.chemsys.to_numpy(str), prototype=meta.prototype.to_numpy(str),
            n_sites=meta.n_sites.to_numpy(np.int64))

    def element_mask(self, element: str) -> np.ndarray:
        m = self._element_masks.get(element)
        if m is None:
            m = np.fromiter((element in t for t in self.elements), dtype=bool, count=len(self))
            self._element_masks[element] = m
        return m

    @property
    def element_vocab(self) -> set:
        return {e for t in self.elements for e in t}


def sigma_quantiles(sigma: np.ndarray) -> np.ndarray:
    """Fraction of the pool with sigma <= this candidate's sigma (ties share the max rank)."""
    sigma = np.asarray(sigma, dtype=np.float64)
    order = np.sort(sigma, kind="stable")
    return np.searchsorted(order, sigma, side="right") / len(sigma)
