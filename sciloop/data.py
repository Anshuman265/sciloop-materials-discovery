"""Prepared-array loading and structure access.

Source: notebook cell 9 ("LOAD DATA", "INITIAL QUERIED SET", get_structure).
The module-level globals of cell 9 are held in two containers instead.
Loading dtypes and memory-mapping choices are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def get_structure(embeddings, offsets, idx):
    """cell 9: atom embeddings of structure `idx` (a view into the memmap)."""
    start = int(offsets[idx])
    end = int(offsets[idx + 1])
    return embeddings[start:end]


def find_split(keys, candidates):
    """cell 9: locate a split key without assuming a naming convention."""
    for key in candidates:
        if key in keys:
            return key

    for key in keys:
        low = key.lower()
        if any(candidate in low for candidate in candidates):
            return key

    raise KeyError(
        f"Could not find split among {candidates}. "
        f"Available keys: {list(keys)}"
    )


def read_ids(path):
    """cell 9: set of material IDs in a CSV with a material_id column."""
    df = pd.read_csv(path)
    if "material_id" not in df.columns:
        raise KeyError(f"material_id missing from {path}")
    return set(df["material_id"].astype(str))


@dataclass
class WBMData:
    embeddings: np.ndarray      # memmap (n_atoms, 128) float32
    offsets: np.ndarray         # (n_structures + 1,) int64
    ids: np.ndarray             # (n_structures,) str
    id_to_idx: dict

    def __len__(self):
        return len(self.ids)


@dataclass
class MPData:
    embeddings: np.ndarray      # memmap (n_atoms, 128) float32
    offsets: np.ndarray
    targets: np.ndarray         # float32, energy above hull (eV/atom)
    train_idx: np.ndarray       # int64, chemical-system split
    val_idx: np.ndarray


def load_wbm(wbm_dir: Path) -> WBMData:
    wbm_dir = Path(wbm_dir)
    embeddings = np.load(wbm_dir / "embeddings.npy", mmap_mode="r")
    offsets = np.load(wbm_dir / "offsets.npy")
    ids = np.load(wbm_dir / "ids.npy").astype(str)
    assert len(offsets) == len(ids) + 1
    id_to_idx = {material_id: i for i, material_id in enumerate(ids)}
    assert len(id_to_idx) == len(ids), "duplicate WBM IDs"
    return WBMData(embeddings, offsets, ids, id_to_idx)


def load_mp(mp_dir: Path) -> MPData:
    mp_dir = Path(mp_dir)
    embeddings = np.load(
        mp_dir / "mp_embeddings.npy", mmap_mode="r"
    ) if (mp_dir / "mp_embeddings.npy").exists() else np.load(
        mp_dir / "embeddings.npy", mmap_mode="r"
    )
    offsets = np.load(mp_dir / "offsets.npy")
    targets = np.load(mp_dir / "targets.npy").astype(np.float32)

    split_file = np.load(mp_dir / "chemical_splits.npz")
    train_key = find_split(split_file.files, ["train_idx", "train_indices", "train"])
    val_key = find_split(split_file.files, ["val_idx", "val_indices", "validation", "val"])

    train_idx = np.asarray(split_file[train_key])
    val_idx = np.asarray(split_file[val_key])
    if train_idx.dtype == bool:
        train_idx = np.flatnonzero(train_idx)
    if val_idx.dtype == bool:
        val_idx = np.flatnonzero(val_idx)
    train_idx = train_idx.astype(np.int64)
    val_idx = val_idx.astype(np.int64)

    assert len(offsets) == len(targets) + 1
    assert len(train_idx) > 0 and len(val_idx) > 0
    return MPData(embeddings, offsets, targets, train_idx, val_idx)


def load_oracle_lookup(oracle_csv: Path) -> dict:
    """cell 9: material_id -> oracle_target (eV/atom)."""
    oracle_df = pd.read_csv(oracle_csv)
    oracle_df["material_id"] = oracle_df["material_id"].astype(str)
    assert "oracle_target" in oracle_df.columns
    oracle_df = oracle_df.drop_duplicates("material_id").set_index("material_id")
    return oracle_df["oracle_target"].to_dict()
