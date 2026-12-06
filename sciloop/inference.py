"""Pool inference.

Source: notebook cell 9 predict_pool. Same batching (pool order, fixed batch
size), same padding, same de-normalization, float32 output of shape
(n_members, n_pool).
"""
from __future__ import annotations

import numpy as np
import torch

from .data import WBMData, get_structure


def predict_pool(models, pool_ids, *, wbm: WBMData, target_mean: float,
                 target_std: float, batch_size: int, device, verbose=True):
    """
    Returns:
        predictions: (n_members, N) denormalized predictions
    """

    predictions = np.zeros(
        (len(models), len(pool_ids)),
        dtype=np.float32
    )

    for member, model in enumerate(models):
        model.eval()

        for start in range(
            0, len(pool_ids), batch_size
        ):
            batch_ids = pool_ids[
                start:start + batch_size
            ]

            structures = [
                get_structure(
                    wbm.embeddings,
                    wbm.offsets,
                    wbm.id_to_idx[mid]
                )
                for mid in batch_ids
            ]

            max_atoms = max(x.shape[0] for x in structures)

            x = torch.zeros(
                len(structures), max_atoms, 128,
                dtype=torch.float32
            )

            mask = torch.zeros(
                len(structures), max_atoms,
                dtype=torch.bool
            )

            for i, atoms in enumerate(structures):
                n = atoms.shape[0]
                x[i, :n] = torch.from_numpy(
                    np.asarray(
                        atoms, dtype=np.float32
                    ).copy()
                )
                mask[i, :n] = True

            x = x.to(device)
            mask = mask.to(device)

            with torch.no_grad():
                pred = model(x, mask)

            pred = (
                pred.cpu().numpy() * target_std
                + target_mean
            )

            predictions[
                member, start:start + len(batch_ids)
            ] = pred

        if verbose:
            print(
                f"  Inference complete: member {member+1}/{len(models)}",
                flush=True,
            )

    return predictions
