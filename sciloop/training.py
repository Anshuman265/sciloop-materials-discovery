"""Ensemble-member fine-tuning.

Source: notebook cell 9 (set_seed, collate_samples, CombinedTrainingDataset,
MPValidationDataset, train_member). Hyperparameters come from the config,
whose values equal the cell 9 constants. The order of RNG-consuming calls is
unchanged (seed -> model construction -> loaders -> epochs), so a seeded run
follows the same random streams as cell 9.

The only operational change: the best-so-far checkpoint is written to
`<name>.partial` and atomically renamed to `<name>` when the member finishes,
so an interrupted member never leaves a file that looks complete. The saved
bytes are the same state_dict cell 9 would have saved.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .data import MPData, WBMData, get_structure
from .model import load_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_samples(batch):
    embeddings, targets = zip(*batch)

    max_atoms = max(x.shape[0] for x in embeddings)

    x = torch.zeros(
        len(embeddings),
        max_atoms,
        128,
        dtype=torch.float32
    )

    mask = torch.zeros(
        len(embeddings),
        max_atoms,
        dtype=torch.bool
    )

    for i, atoms in enumerate(embeddings):
        n = atoms.shape[0]
        x[i, :n] = torch.from_numpy(
            np.asarray(atoms, dtype=np.float32).copy()
        )
        mask[i, :n] = True

    y = torch.tensor(targets, dtype=torch.float32)

    return x, mask, y


class CombinedTrainingDataset(Dataset):
    """
    Full MP training split + all currently revealed WBM labels.
    MP and WBM targets use the same fixed normalization.
    """

    def __init__(self, wbm_labeled_ids, mp: MPData, wbm: WBMData,
                 oracle_lookup: dict, target_mean: float, target_std: float):
        self.mp = mp
        self.wbm = wbm
        self.mp_indices = mp.train_idx
        self.wbm_indices = np.array(
            [wbm.id_to_idx[mid] for mid in wbm_labeled_ids],
            dtype=np.int64
        )

        self.mp_y = (
            mp.targets[self.mp_indices] - target_mean
        ) / target_std

        self.wbm_y = np.array(
            [
                (oracle_lookup[mid] - target_mean) / target_std
                for mid in wbm_labeled_ids
            ],
            dtype=np.float32
        )

    def __len__(self):
        return len(self.mp_indices) + len(self.wbm_indices)

    def __getitem__(self, index):
        n_mp = len(self.mp_indices)

        if index < n_mp:
            idx = int(self.mp_indices[index])
            atoms = get_structure(
                self.mp.embeddings, self.mp.offsets, idx
            )
            target = float(self.mp_y[index])
        else:
            j = index - n_mp
            idx = int(self.wbm_indices[j])
            atoms = get_structure(
                self.wbm.embeddings, self.wbm.offsets, idx
            )
            target = float(self.wbm_y[j])

        return atoms, target


class MPValidationDataset(Dataset):
    def __init__(self, mp: MPData, target_mean: float, target_std: float):
        self.mp = mp
        self.target_mean = target_mean
        self.target_std = target_std

    def __len__(self):
        return len(self.mp.val_idx)

    def __getitem__(self, index):
        idx = int(self.mp.val_idx[index])
        atoms = get_structure(
            self.mp.embeddings, self.mp.offsets, idx
        )
        target = float(
            (self.mp.targets[idx] - self.target_mean) / self.target_std
        )
        return atoms, target


def train_member(member, checkpoint_in, checkpoint_out, labeled_ids,
                 round_number, *, mp, wbm, oracle_lookup, cfg, device):
    """cell 9 train_member. Returns (best_val_mae, history)."""
    tr = cfg.training
    target_mean = cfg.normalization.target_mean
    target_std = cfg.normalization.target_std
    checkpoint_out = Path(checkpoint_out)
    partial = checkpoint_out.with_name(checkpoint_out.name + ".partial")

    set_seed(cfg.seeds.member_seed(round_number, member))

    model = load_model(checkpoint_in, device)

    train_dataset = CombinedTrainingDataset(
        labeled_ids, mp, wbm, oracle_lookup, target_mean, target_std
    )
    val_dataset = MPValidationDataset(mp, target_mean, target_std)

    train_loader = DataLoader(
        train_dataset,
        batch_size=tr.batch_size,
        shuffle=True,
        collate_fn=collate_samples,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=tr.batch_size,
        shuffle=False,
        collate_fn=collate_samples,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tr.learning_rate,
        weight_decay=tr.weight_decay
    )

    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    history = []

    for epoch in range(tr.epochs):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for x, mask, y in train_loader:
            x = x.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            predictions = model(x, mask)
            loss = criterion(predictions, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), tr.grad_clip
            )

            optimizer.step()

            train_loss_sum += loss.item() * len(y)
            train_count += len(y)

        train_loss = train_loss_sum / train_count

        model.eval()
        val_abs_error = 0.0
        val_count = 0

        with torch.no_grad():
            for x, mask, y in val_loader:
                x = x.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                predictions = model(x, mask)

                val_abs_error += (
                    torch.abs(predictions - y).sum().item()
                )
                val_count += len(y)

        val_mae = (
            val_abs_error / val_count
        ) * target_std

        history.append({
            "epoch": epoch + 1,
            "train_mse_normalized": train_loss,
            "val_mae_eV_per_atom": val_mae
        })

        print(
            f"  Member {member} | "
            f"Epoch {epoch+1}/{tr.epochs} | "
            f"Train MSE: {train_loss:.6f} | "
            f"MP Val MAE: {val_mae:.6f}",
            flush=True,
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae

            torch.save(
                model.state_dict(),
                partial
            )

    if not partial.exists():
        raise RuntimeError(f"Member {member}: no finite validation MAE; nothing saved")
    os.replace(partial, checkpoint_out)

    del model, optimizer, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_val_mae, history
