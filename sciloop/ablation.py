"""Multi-seed architecture ablation (design/seed_ablation_plan.md).

Arms
    T   AtomTransformer, exactly sciloop/model.py (= notebook cells 58/71).
    M   MeanPoolMLP, verbatim from notebook cell 58.
    T0  AtomTransformer with the encoder replaced by identity: same input projection,
        masked mean pooling and regression head, no self-attention.

Training and evaluation are notebook cells 57 (dataset, collate) and 59 (train_model,
evaluate_model), copied without changes to the optimisation logic. The only edits:
globals (device, target_mean, target_std) become arguments, the sklearn metrics are
replaced by their numpy equivalents (same formulas), and per-epoch history is returned.

Output paths are new and separate from every campaign directory. Nothing here reads or
writes the reveal log, the campaign checkpoints or the pretrained ensemble.
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .model import AtomTransformer

ARMS = ("T", "M", "T0")
SEEDS = (42, 123, 456, 789, 2026)          # notebook cell 65/67 ensemble seeds
TOPK = (100, 500, 1800)
HIT = 0.1                                  # eV/atom


# --------------------------------------------------------------------- models
class MeanPoolMLP(nn.Module):
    """Notebook cell 58, verbatim."""

    def __init__(self, input_dim=128, hidden_dim=256):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, mask):
        mask_float = mask.unsqueeze(-1).float()

        pooled = (x * mask_float).sum(dim=1)
        pooled = pooled / mask_float.sum(dim=1).clamp(min=1)

        return self.network(pooled).squeeze(-1)


class _IdentityEncoder(nn.Module):
    def forward(self, x, src_key_padding_mask=None):
        return x


class NoAttentionTransformer(AtomTransformer):
    """AtomTransformer whose encoder is the identity (ablates self-attention only).

    The parent constructor still builds the encoder (so the RNG stream consumed before the
    head matches arm T); it is then discarded.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.encoder = _IdentityEncoder()


def build_model(arm: str) -> nn.Module:
    if arm == "T":
        return AtomTransformer()
    if arm == "M":
        return MeanPoolMLP()
    if arm == "T0":
        return NoAttentionTransformer()
    raise ValueError(arm)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------- cell 57 data
class MaterialsDataset(Dataset):
    """Cell 57, with the arrays passed in instead of re-loaded per dataset."""

    def __init__(self, indices, X, offsets, targets):
        self.indices = np.asarray(indices)
        self.X = X
        self.offsets = offsets
        self.targets = targets

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        material_idx = self.indices[idx]

        start = self.offsets[material_idx]
        end = self.offsets[material_idx + 1]

        embedding = np.array(
            self.X[start:end],
            dtype=np.float32,
            copy=True
        )

        return (
            torch.from_numpy(embedding),
            torch.tensor(self.targets[material_idx], dtype=torch.float32)
        )


def collate_materials(batch):
    """Cell 57, verbatim."""
    embeddings, targets = zip(*batch)

    max_atoms = max(x.shape[0] for x in embeddings)
    batch_size = len(embeddings)
    feature_dim = embeddings[0].shape[-1]

    padded = torch.zeros(
        batch_size, max_atoms, feature_dim
    )

    mask = torch.zeros(batch_size, max_atoms, dtype=torch.bool)

    for i, x in enumerate(embeddings):
        n = x.shape[0]
        padded[i, :n] = x
        mask[i, :n] = True

    return padded, mask, torch.stack(targets)


# ------------------------------------------------------ cell 59 train / eval
def _mae(t, p):
    return float(np.mean(np.abs(np.asarray(t) - np.asarray(p))))


def _metrics(t, p):
    t, p = np.asarray(t, dtype=np.float64), np.asarray(p, dtype=np.float64)
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    return {"MAE": _mae(t, p), "RMSE": float(np.sqrt(np.mean((t - p) ** 2))), "R2": 1.0 - ss_res / ss_tot}


def train_model(model, train_loader, val_loader, *, device, target_mean, target_std,
                epochs=50, patience=7, log=print):
    """Cell 59 train_model (AdamW 3e-4, wd 1e-4, clip 1.0, early stopping on val MAE)."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-4
    )
    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    best_state = None
    best_epoch = -1
    patience_counter = 0
    history = []

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for x, mask, y in train_loader:
            x = x.to(device)
            mask = mask.to(device)
            y = ((y.to(device) - target_mean) / target_std)

            optimizer.zero_grad()
            predictions = model(x, mask)
            loss = criterion(predictions, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_losses.append(loss.item())

        model.eval()
        val_predictions, val_targets = [], []

        with torch.no_grad():
            for x, mask, y in val_loader:
                x = x.to(device)
                mask = mask.to(device)

                pred = model(x, mask)
                pred = pred * target_std + target_mean

                val_predictions.extend(pred.cpu().numpy())
                val_targets.extend(y.numpy())

        val_mae = _mae(val_targets, val_predictions)
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_mae": val_mae})

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0:
            log(f"Epoch {epoch:02d} | Train loss: {np.mean(train_losses):.4f} | Val MAE: {val_mae:.5f} eV/atom")

        if patience_counter >= patience:
            log(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model, {"best_val_mae": best_val_mae, "best_epoch": best_epoch, "epochs_run": len(history),
                   "history": history}


def predict_loader(model, loader, *, device, target_mean, target_std):
    """Cell 59 evaluate_model, returning the predictions too."""
    model.eval()
    predictions, targets = [], []

    with torch.no_grad():
        for x, mask, y in loader:
            x = x.to(device)
            mask = mask.to(device)

            pred = model(x, mask)
            pred = pred * target_std + target_mean

            predictions.extend(pred.cpu().numpy())
            targets.extend(y.numpy())

    return np.asarray(predictions, dtype=np.float32), np.asarray(targets, dtype=np.float32)


# ------------------------------------------------------------ WBM evaluation
def wbm_metrics(pred, target):
    """Out-of-distribution metrics on the non-seed WBM pool (retrospective, stored labels)."""
    from scipy.stats import spearmanr
    pred, target = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    out = _metrics(target, pred)
    out["spearman"] = float(spearmanr(pred, target).statistic)
    order = np.argsort(pred, kind="stable")
    for k in TOPK:
        if k <= len(pred):
            out[f"hits_top{k}"] = int((target[order[:k]] <= HIT).sum())
            out[f"precision_top{k}"] = out[f"hits_top{k}"] / k
    out["n"] = int(len(pred))
    out["base_rate"] = float((target <= HIT).mean())
    return out


# ------------------------------------------------------------------ one run
def run_one(arm, seed, *, mp_dir, wbm_dir, pool_csv, oracle_csv, out_dir, device,
            expected_norm=None, subset=None, epochs=50, patience=7, log=print):
    """Train one (arm, seed), evaluate on MP chemical-system test and the WBM pool.

    Write-once: refuses to run if result.json already exists in out_dir.
    """
    import pandas as pd
    from .data import load_wbm
    from .inference import predict_pool

    out_dir = Path(out_dir)
    if (out_dir / "result.json").exists():
        raise FileExistsError(f"{out_dir}/result.json exists; runs are write-once")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    mp_dir = Path(mp_dir)
    emb = mp_dir / "mp_embeddings.npy"
    X = np.load(emb if emb.exists() else mp_dir / "embeddings.npy", mmap_mode="r")
    offsets = np.load(mp_dir / "offsets.npy")
    targets = np.load(mp_dir / "targets.npy")
    splits = np.load(mp_dir / "chemical_splits.npz")
    tr, va, te = (np.asarray(splits[k]) for k in ("train", "val", "test"))
    if subset:
        rs = np.random.default_rng(0)
        tr, va, te = (np.sort(rs.choice(a, min(len(a), n), replace=False)) for a, n in
                      zip((tr, va, te), subset))

    # cell 64: normalisation from the (full) chemical-split training targets
    y_train = np.asarray(targets)[np.asarray(splits["train"])]
    target_mean, target_std = float(y_train.mean()), float(y_train.std())
    if expected_norm is not None:
        assert abs(target_mean - expected_norm[0]) < 1e-6 and abs(target_std - expected_norm[1]) < 1e-6, \
            (target_mean, target_std, expected_norm)

    set_seed(seed)
    model = build_model(arm).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))

    mk = lambda idx, shuffle: DataLoader(MaterialsDataset(idx, X, offsets, targets), batch_size=64,
                                         shuffle=shuffle, collate_fn=collate_materials, num_workers=0)
    model, train_info = train_model(model, mk(tr, True), mk(va, False), device=device,
                                    target_mean=target_mean, target_std=target_std,
                                    epochs=epochs, patience=patience, log=log)
    t_train = time.time() - t0

    test_pred, test_true = predict_loader(model, mk(te, False), device=device,
                                          target_mean=target_mean, target_std=target_std)
    mp_test = _metrics(test_true, test_pred)

    wbm = load_wbm(Path(wbm_dir))
    pool_ids = pd.read_csv(pool_csv, dtype={"material_id": str}).material_id.tolist()
    if subset:
        pool_ids = pool_ids[: subset[3]]
    oracle = pd.read_csv(oracle_csv, dtype={"material_id": str}).drop_duplicates("material_id") \
        .set_index("material_id").oracle_target
    wbm_pred = predict_pool([model], pool_ids, wbm=wbm, target_mean=target_mean, target_std=target_std,
                            batch_size=512, device=device, verbose=False)[0]
    wbm_true = oracle.loc[pool_ids].to_numpy(dtype=np.float64)
    wbm = wbm_metrics(wbm_pred, wbm_true)

    tmp = out_dir / "model.pt.partial"
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, out_dir / "model.pt")
    np.save(out_dir / "mp_test_pred.npy", test_pred)
    np.save(out_dir / "wbm_pool_pred.npy", wbm_pred.astype(np.float32))

    result = {
        "arm": arm, "seed": seed, "n_params": n_params, "subset": subset,
        "target_mean": target_mean, "target_std": target_std,
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "train": train_info, "mp_test": mp_test, "wbm_pool": wbm,
        "seconds_train": t_train, "seconds_total": time.time() - t0,
        "device": str(device), "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    tmp = out_dir / "result.json.partial"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out_dir / "result.json")
    return result
