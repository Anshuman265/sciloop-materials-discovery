#!/usr/bin/env python
# coding: utf-8

# # Environment Setup

# In[1]:


get_ipython().system('rclone lsd gdrive:')


# In[2]:


get_ipython().system('rclone copy "gdrive:ENM5310/data"      "/workspace/enm5310/data" -P')

get_ipython().system('rclone copy "/workspace/enm5310/checkpoints"      "gdrive:ENM5310/checkpoints" -P')

import torch
import os

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("Working directory:", os.getcwd())


# In[4]:


get_ipython().system('rclone listremotes')
get_ipython().system('rclone lsf gdrive:ENM5310/')
get_ipython().system('ls -lah /workspace')


# In[5]:


get_ipython().system('mkdir -p /workspace/ENM5310')

get_ipython().system('rclone copy gdrive:ENM5310/wbm_prepared /workspace/ENM5310/wbm_prepared --progress --immutable')

get_ipython().system('rclone copy gdrive:ENM5310/mp_prepared /workspace/ENM5310/mp_prepared --progress --immutable')


# In[6]:


get_ipython().system('rclone check gdrive:ENM5310/wbm_prepared /workspace/ENM5310/wbm_prepared --one-way')
get_ipython().system('rclone check gdrive:ENM5310/mp_prepared /workspace/ENM5310/mp_prepared --one-way')

import numpy as np

B = "/workspace/ENM5310"

print("WBM:", np.load(f"{B}/wbm_prepared/embeddings.npy", mmap_mode="r").shape)
print("WBM offsets:", np.load(f"{B}/wbm_prepared/offsets.npy", mmap_mode="r").shape)
print("WBM IDs:", np.load(f"{B}/wbm_prepared/ids.npy", mmap_mode="r").shape)

print("MP:", np.load(f"{B}/mp_prepared/mp_embeddings.npy", mmap_mode="r").shape)
print("MP offsets:", np.load(f"{B}/mp_prepared/offsets.npy", mmap_mode="r").shape)
print("MP targets:", np.load(f"{B}/mp_prepared/targets.npy", mmap_mode="r").shape)


# In[7]:


import os
import subprocess
import numpy as np
from pathlib import Path

DRIVE = "gdrive:ENM5310"
LOCAL = Path("/workspace/ENM5310")
LOCAL.mkdir(parents=True, exist_ok=True)

def run(cmd):
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def copy(src, dst):
    run(["rclone", "copy", src, str(dst), "--progress", "--immutable"])

def check(src, dst):
    run(["rclone", "check", src, str(dst), "--one-way"])

print("=" * 65)
print("1. VERIFY PREPARED ARRAYS")
print("=" * 65)

expected = {
    "wbm_prepared/embeddings.npy": (1683439, 128),
    "wbm_prepared/offsets.npy": (215489,),
    "wbm_prepared/ids.npy": (215488,),
    "mp_prepared/mp_embeddings.npy": (4864217, 128),
    "mp_prepared/offsets.npy": (154719,),
    "mp_prepared/targets.npy": (154718,),
    "mp_prepared/ids.npy": (154718,),
}

for filename, shape in expected.items():
    path = LOCAL / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    actual = np.load(path, mmap_mode="r").shape
    assert actual == shape, f"{filename}: expected {shape}, got {actual}"
    print(f"OK  {filename}: {actual}")

print("\n" + "=" * 65)
print("2. COPY REMAINING DATA FILES")
print("=" * 65)

files = [
    "wbm_oracle_labels.csv",
    "chemical_splits.npz",
    "initial_labeled_seed.csv",
    "initial_unlabeled_pool.csv",
    "wbm_ensemble_predictions.csv",
    "wbm_predictions.csv",
    "round_01_greedy_selected.csv",
    "round_01_greedy_revealed.csv",
    "round_01_hybrid_selected.csv",
    "round_01_hybrid_revealed.csv",
    "round_01_random_selected.csv",
    "round_01_random_revealed.csv",
    "round_01_uncertainty_selected.csv",
    "round_01_uncertainty_revealed.csv",
    "transformer_chemical_split.pt",
    "transformer_random_split.pt",
    "mlp_random_split.pt",
]

for filename in files:
    copy(f"{DRIVE}/{filename}", LOCAL)

print("\n" + "=" * 65)
print("3. COPY CHECKPOINTS AND HISTORY DIRECTORIES")
print("=" * 65)

directories = [
    "ensemble",
    "active_learning",
    "ensemble_predictions",
]

for directory in directories:
    copy(f"{DRIVE}/{directory}", LOCAL / directory)

print("\n" + "=" * 65)
print("4. VERIFY COPIED DATA")
print("=" * 65)

for filename in files:
    check(f"{DRIVE}/{filename}", LOCAL)

for directory in directories:
    check(f"{DRIVE}/{directory}", LOCAL / directory)

print("\n" + "=" * 65)
print("5. VERIFY CRITICAL PROJECT FILES")
print("=" * 65)

required = [
    "wbm_oracle_labels.csv",
    "chemical_splits.npz",
    "initial_labeled_seed.csv",
    "initial_unlabeled_pool.csv",
    "ensemble",
    "active_learning/greedy",
]

for item in required:
    path = LOCAL / item
    assert path.exists(), f"Missing critical path: {path}"
    print(f"OK  {item}")

import pandas as pd

oracle = pd.read_csv(LOCAL / "wbm_oracle_labels.csv")
seed = pd.read_csv(LOCAL / "initial_labeled_seed.csv")
pool = pd.read_csv(LOCAL / "initial_unlabeled_pool.csv")

print(f"\nOracle rows: {len(oracle):,}")
print(f"Initial seed rows: {len(seed):,}")
print(f"Initial pool rows: {len(pool):,}")

assert len(oracle) == 215488
assert len(seed) == 200
assert len(pool) == 215288

print("\n" + "=" * 65)
print("6. VERIFY TRANSFORMER CHECKPOINTS")
print("=" * 65)

import torch

checkpoint_dir = LOCAL / "ensemble"
for i in range(5):
    path = checkpoint_dir / f"model_{i}.pt"
    assert path.exists(), f"Missing checkpoint: {path}"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    print(f"OK  model_{i}.pt loaded ({path.stat().st_size / 1e6:.1f} MB)")
    del checkpoint

print("\n" + "=" * 65)
print("7. ENVIRONMENT")
print("=" * 65)

print("Working directory:", LOCAL)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), "GB")

print("\n" + "=" * 65)
print("MIGRATION CHECKS PASSED")
print("Working data:", LOCAL)
print("Drive backup:", DRIVE)
print("=" * 65)


# In[1]:


import subprocess
from pathlib import Path

DRIVE = "gdrive:ENM5310"
LOCAL = Path("/workspace/ENM5310")

# Retry only the interrupted and essential checkpoint/history transfers.
items = [
    ("transformer_random_split.pt", LOCAL),
    ("ensemble", LOCAL / "ensemble"),
    ("active_learning", LOCAL / "active_learning"),
    ("ensemble_predictions", LOCAL / "ensemble_predictions"),
]

for src, dst in items:
    print(f"\nTransferring {src}...")
    subprocess.run(
        ["rclone", "copy", f"{DRIVE}/{src}", str(dst),
         "--immutable", "--transfers", "1", "--checkers", "1"],
        check=True
    )

print("\nRecovery transfers completed.")


# In[2]:


import os
import gc
import numpy as np
import pandas as pd
import torch
from pathlib import Path

ROOT = Path("/workspace/ENM5310")
errors, warnings = [], []

def check(condition, message):
    if condition:
        print(f"  [OK] {message}")
    else:
        print(f"  [FAIL] {message}")
        errors.append(message)

def inspect_csv(name, expected_rows=None, required_columns=None):
    path = ROOT / name
    if not path.is_file():
        check(False, f"{name} exists")
        return None
    try:
        df = pd.read_csv(path)
        check(
            expected_rows is None or len(df) == expected_rows,
            f"{name}: {len(df):,} rows"
        )
        if required_columns:
            check(
                set(required_columns).issubset(df.columns),
                f"{name}: required columns present"
            )
        return df
    except Exception as e:
        check(False, f"{name}: {e}")
        return None

print("=" * 65)
print("ENM5310 — COMPLETE LOCAL MIGRATION AUDIT")
print("=" * 65)

# 1. Prepared arrays
print("\n[1] PREPARED ARRAYS")

array_specs = {
    "wbm_prepared/embeddings.npy": (1683439, 128),
    "wbm_prepared/offsets.npy": (215489,),
    "wbm_prepared/ids.npy": (215488,),
    "mp_prepared/mp_embeddings.npy": (4864217, 128),
    "mp_prepared/offsets.npy": (154719,),
    "mp_prepared/targets.npy": (154718,),
    "mp_prepared/ids.npy": (154718,),
}

for name, expected_shape in array_specs.items():
    try:
        arr = np.load(ROOT / name, mmap_mode="r")
        check(arr.shape == expected_shape, f"{name}: {arr.shape}")
        check(np.isfinite(arr).all(), f"{name}: finite values")
        del arr
    except Exception as e:
        check(False, f"{name}: {e}")

# 2. Core datasets
print("\n[2] CORE DATASETS")

oracle = inspect_csv(
    "wbm_oracle_labels.csv", 215488,
    ["material_id", "oracle_target"]
)
seed = inspect_csv("initial_labeled_seed.csv", 200)
pool = inspect_csv("initial_unlabeled_pool.csv", 215288)

if oracle is not None:
    check(oracle["material_id"].is_unique, "Oracle material IDs unique")
    check(oracle["oracle_target"].notna().all(), "Oracle targets non-null")

if seed is not None and pool is not None:
    check(
        "material_id" in seed.columns and "material_id" in pool.columns,
        "Seed and pool contain material_id"
    )
    if "material_id" in seed.columns and "material_id" in pool.columns:
        check(
            set(seed.material_id).isdisjoint(set(pool.material_id)),
            "Initial seed and pool are disjoint"
        )

# 3. Chemical split
print("\n[3] CHEMICAL SPLITS")

for name in ["chemical_splits.npz", "mp_prepared/chemical_splits.npz"]:
    path = ROOT / name
    try:
        with np.load(path) as split:
            print(f"  {name}: keys={split.files}")
            check(len(split.files) > 0, f"{name} readable")
    except Exception as e:
        check(False, f"{name}: {e}")

# 4. Fixed acquisition baseline files
print("\n[4] ROUND 1 BASELINES")

for policy in ["greedy", "hybrid", "random", "uncertainty"]:
    for suffix in ["selected", "revealed"]:
        name = f"round_01_{policy}_{suffix}.csv"
        df = inspect_csv(name)
        if df is not None:
            check(len(df) > 0, f"{name} non-empty")

# 5. Checkpoint inventory and loading
print("\n[5] TRANSFORMER CHECKPOINTS")

checkpoint_dirs = {
    "Pretrained ensemble": ROOT / "ensemble",
    "Greedy Round 1": ROOT / "active_learning/greedy/round_01",
    "Greedy Round 2": ROOT / "active_learning/greedy/round_02",
    "Greedy Round 2 corrected": ROOT / "active_learning/greedy/round_02_corrected",
}

for label, directory in checkpoint_dirs.items():
    print(f"\n  {label}: {directory}")
    if directory.is_dir():
        for f in sorted(directory.glob("*")):
            if f.is_file():
                print(f"    {f.name} ({f.stat().st_size / 1e6:.2f} MB)")
    else:
        print("    Directory absent")
        warnings.append(f"{label} directory absent")

# Load original ensemble and Round 2 checkpoints
for label, directory in [
    ("Pretrained ensemble", ROOT / "ensemble"),
    ("Greedy Round 2", ROOT / "active_learning/greedy/round_02"),
]:
    for i in range(5):
        path = directory / f"model_{i}.pt"
        try:
            check(path.is_file(), f"{label}: model_{i}.pt exists")
            if path.is_file():
                state = torch.load(
                    path, map_location="cpu", weights_only=False
                )
                check(isinstance(state, (dict, torch.nn.Module)),
                      f"{label}: model_{i}.pt loads")
                del state
                gc.collect()
        except Exception as e:
            check(False, f"{label}: model_{i}.pt load error: {e}")

# 6. Active learning history
print("\n[6] ACTIVE LEARNING HISTORY")

history = ROOT / "active_learning/greedy"
check(history.is_dir(), "Greedy history directory exists")

if history.is_dir():
    for f in sorted(history.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(ROOT)} ({f.stat().st_size / 1e6:.2f} MB)")

# 7. Other transferred files
print("\n[7] OTHER PROJECT FILES")

for name in [
    "wbm_ensemble_predictions.csv",
    "wbm_predictions.csv",
    "transformer_chemical_split.pt",
    "transformer_random_split.pt",
    "mlp_random_split.pt",
]:
    check((ROOT / name).is_file(), f"{name} exists")

# 8. GPU and environment
print("\n[8] COMPUTE ENVIRONMENT")

print("  PyTorch:", torch.__version__)
print("  CUDA:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("  GPU:", torch.cuda.get_device_name(0))
    print("  VRAM:",
          round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
          "GB")
    check(torch.cuda.get_device_capability(0)[0] >= 7,
          "GPU supports modern CUDA workloads")

# 9. Final report
print("\n" + "=" * 65)
print("FINAL MIGRATION REPORT")
print("=" * 65)

print("Working directory:", ROOT)
print("Errors:", len(errors))
print("Warnings:", len(warnings))

if errors:
    print("\nFAILED CHECKS:")
    for e in errors:
        print(" -", e)
    print("\nMIGRATION AUDIT FAILED — resolve listed issues.")
else:
    print("\n<READY> ALL CRITICAL CHECKS PASSED")
    print("Data, checkpoints, history and compute environment verified.")
    print("Next: resume Greedy Round 3 inference.")

if warnings:
    print("\nWarnings:")
    for w in warnings:
        print(" -", w)

print("=" * 65)


# In[1]:


# ============================================================
# SCILOOP: GREEDY ACTIVE LEARNING — ROUNDS 03 TO 18
# 5-member Transformer ensemble | 100 acquisitions per round
# ============================================================

import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# -------------------- CONFIGURATION --------------------

ROOT = Path("/workspace/ENM5310")
WBM_DIR = ROOT / "wbm_prepared"
MP_DIR = ROOT / "mp_prepared"
AL_DIR = ROOT / "active_learning" / "greedy"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_MEMBERS = 5
N_ROUNDS = 18
ACQUISITION_SIZE = 100
START_ROUND = 3

BATCH_SIZE = 64
INFERENCE_BATCH_SIZE = 512
EPOCHS = 5

LR = 5e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

TARGET_MEAN = 0.1740136593580246
TARGET_STD = 0.45373836159706116

SEED = 42

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# -------------------- REPRODUCIBILITY --------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------- LOAD DATA --------------------

print("\nLoading prepared arrays...")

wbm_embeddings = np.load(
    WBM_DIR / "embeddings.npy", mmap_mode="r"
)
wbm_offsets = np.load(
    WBM_DIR / "offsets.npy"
)
wbm_ids = np.load(
    WBM_DIR / "ids.npy"
).astype(str)

mp_embeddings = np.load(
    MP_DIR / "mp_embeddings.npy", mmap_mode="r"
) if (MP_DIR / "mp_embeddings.npy").exists() else np.load(
    MP_DIR / "embeddings.npy", mmap_mode="r"
)

mp_offsets = np.load(MP_DIR / "offsets.npy")
mp_targets = np.load(MP_DIR / "targets.npy").astype(np.float32)

split_file = np.load(MP_DIR / "chemical_splits.npz")

print("WBM embeddings:", wbm_embeddings.shape)
print("WBM candidates:", len(wbm_ids))
print("MP embeddings:", mp_embeddings.shape)
print("MP structures:", len(mp_targets))
print("Chemical split keys:", split_file.files)

# Find train and validation index arrays without assuming
# a particular naming convention.
def find_split(keys, candidates):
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

train_key = find_split(
    split_file.files,
    ["train_idx", "train_indices", "train"]
)
val_key = find_split(
    split_file.files,
    ["val_idx", "val_indices", "validation", "val"]
)

mp_train_idx = np.asarray(split_file[train_key])
mp_val_idx = np.asarray(split_file[val_key])

if mp_train_idx.dtype == bool:
    mp_train_idx = np.flatnonzero(mp_train_idx)
if mp_val_idx.dtype == bool:
    mp_val_idx = np.flatnonzero(mp_val_idx)

mp_train_idx = mp_train_idx.astype(np.int64)
mp_val_idx = mp_val_idx.astype(np.int64)

print("MP train:", len(mp_train_idx))
print("MP validation:", len(mp_val_idx))

assert len(wbm_offsets) == len(wbm_ids) + 1
assert len(mp_offsets) == len(mp_targets) + 1
assert len(mp_train_idx) > 0 and len(mp_val_idx) > 0


# -------------------- ORACLE LABELS --------------------

oracle_df = pd.read_csv(ROOT / "wbm_oracle_labels.csv")
oracle_df["material_id"] = oracle_df["material_id"].astype(str)

ORACLE_COL = "oracle_target"
assert ORACLE_COL in oracle_df.columns

oracle_df = oracle_df.drop_duplicates(
    "material_id"
).set_index("material_id")

oracle_lookup = oracle_df[ORACLE_COL].to_dict()

wbm_id_to_idx = {
    material_id: i
    for i, material_id in enumerate(wbm_ids)
}

print("Oracle labels:", len(oracle_lookup))


# -------------------- INITIAL QUERIED SET --------------------

def read_ids(path):
    df = pd.read_csv(path)
    if "material_id" not in df.columns:
        raise KeyError(f"material_id missing from {path}")
    return set(df["material_id"].astype(str))


seed_ids = read_ids(ROOT / "initial_labeled_seed.csv")

round1_ids = read_ids(
    ROOT / "round_01_greedy_revealed.csv"
)

round2_ids = read_ids(
    AL_DIR / "round_02_corrected" / "revealed.csv"
)

queried_ids = seed_ids | round1_ids | round2_ids

assert len(seed_ids) == 200, f"Expected 200 seeds, got {len(seed_ids)}"
assert len(round1_ids) == 100, f"Expected 100 Round 1 labels, got {len(round1_ids)}"
assert len(round2_ids) == 100, f"Expected 100 Round 2 labels, got {len(round2_ids)}"
assert len(queried_ids) == 400, (
    f"Expected 400 unique queried materials, got {len(queried_ids)}"
)

print("\nInitial queried materials:", len(queried_ids))
print("Initial remaining pool:", len(wbm_ids) - len(queried_ids))


# -------------------- TRANSFORMER MODEL --------------------

class AtomTransformer(nn.Module):
    def __init__(
        self,
        input_dim=128,
        d_model=128,
        n_heads=4,
        n_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            input_dim, d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )

        self.regression_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)
        x = self.encoder(
            x,
            src_key_padding_mask=~mask
        )

        mask_float = mask.unsqueeze(-1).float()

        pooled = (
            (x * mask_float).sum(dim=1)
            / mask_float.sum(dim=1).clamp(min=1.0)
        )

        return self.regression_head(pooled).squeeze(-1)


def load_model(checkpoint):
    model = AtomTransformer().to(DEVICE)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    return model


# -------------------- BATCH COLLATION --------------------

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


def get_structure(embeddings, offsets, idx):
    start = int(offsets[idx])
    end = int(offsets[idx + 1])
    return embeddings[start:end]


# -------------------- TRAINING DATASET --------------------

class CombinedTrainingDataset(Dataset):
    """
    Full MP training split + all currently revealed WBM labels.
    MP and WBM targets use the same fixed normalization.
    """

    def __init__(self, wbm_labeled_ids):
        self.mp_indices = mp_train_idx
        self.wbm_indices = np.array(
            [wbm_id_to_idx[mid] for mid in wbm_labeled_ids],
            dtype=np.int64
        )

        self.mp_y = (
            mp_targets[self.mp_indices] - TARGET_MEAN
        ) / TARGET_STD

        self.wbm_y = np.array(
            [
                (oracle_lookup[mid] - TARGET_MEAN) / TARGET_STD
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
                mp_embeddings, mp_offsets, idx
            )
            target = float(self.mp_y[index])
        else:
            j = index - n_mp
            idx = int(self.wbm_indices[j])
            atoms = get_structure(
                wbm_embeddings, wbm_offsets, idx
            )
            target = float(self.wbm_y[j])

        return atoms, target


class MPValidationDataset(Dataset):
    def __len__(self):
        return len(mp_val_idx)

    def __getitem__(self, index):
        idx = int(mp_val_idx[index])
        atoms = get_structure(
            mp_embeddings, mp_offsets, idx
        )
        target = float(
            (mp_targets[idx] - TARGET_MEAN) / TARGET_STD
        )
        return atoms, target


# -------------------- FINE-TUNING --------------------

def train_member(member, checkpoint_in, checkpoint_out,
                 labeled_ids, round_number):

    set_seed(SEED + round_number * 100 + member)

    model = load_model(checkpoint_in)

    train_dataset = CombinedTrainingDataset(labeled_ids)
    val_dataset = MPValidationDataset()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_samples,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_samples,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    history = []

    for epoch in range(EPOCHS):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for x, mask, y in train_loader:
            x = x.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            predictions = model(x, mask)
            loss = criterion(predictions, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP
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
                x = x.to(DEVICE, non_blocking=True)
                mask = mask.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)

                predictions = model(x, mask)

                val_abs_error += (
                    torch.abs(predictions - y).sum().item()
                )
                val_count += len(y)

        val_mae = (
            val_abs_error / val_count
        ) * TARGET_STD

        history.append({
            "epoch": epoch + 1,
            "train_mse_normalized": train_loss,
            "val_mae_eV_per_atom": val_mae
        })

        print(
            f"  Member {member} | "
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train MSE: {train_loss:.6f} | "
            f"MP Val MAE: {val_mae:.6f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae

            torch.save(
                model.state_dict(),
                checkpoint_out
            )

    del model, optimizer, train_loader, val_loader
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return best_val_mae, history


# -------------------- POOL INFERENCE --------------------

def predict_pool(models, pool_ids):
    """
    Returns:
        predictions: (5, N) denormalized predictions
    """

    predictions = np.zeros(
        (N_MEMBERS, len(pool_ids)),
        dtype=np.float32
    )

    for member, model in enumerate(models):
        model.eval()

        for start in range(
            0, len(pool_ids), INFERENCE_BATCH_SIZE
        ):
            batch_ids = pool_ids[
                start:start + INFERENCE_BATCH_SIZE
            ]

            structures = [
                get_structure(
                    wbm_embeddings,
                    wbm_offsets,
                    wbm_id_to_idx[mid]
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

            x = x.to(DEVICE)
            mask = mask.to(DEVICE)

            with torch.no_grad():
                pred = model(x, mask)

            pred = (
                pred.cpu().numpy() * TARGET_STD
                + TARGET_MEAN
            )

            predictions[
                member, start:start + len(batch_ids)
            ] = pred

        print(
            f"  Inference complete: member {member+1}/{N_MEMBERS}"
        )

    return predictions


# -------------------- CHECKPOINT MANAGEMENT --------------------

current_checkpoint_dir = AL_DIR / "round_02"

for member in range(N_MEMBERS):
    path = current_checkpoint_dir / f"model_{member}.pt"
    assert path.exists(), f"Missing checkpoint: {path}"

current_checkpoints = [
    current_checkpoint_dir / f"model_{m}.pt"
    for m in range(N_MEMBERS)
]


# -------------------- ROUND EXECUTION --------------------

for round_number in range(START_ROUND, N_ROUNDS + 1):

    round_name = f"round_{round_number:02d}"
    round_dir = AL_DIR / round_name
    completion_file = round_dir / "round_complete.json"

    print("\n" + "=" * 70)
    print(f"STARTING {round_name.upper()}")
    print("=" * 70)

    # Resume already completed rounds.
    if completion_file.exists():
        print(f"{round_name} already completed. Loading its outputs.")

        revealed = pd.read_csv(
            round_dir / "revealed.csv"
        )
        queried_ids.update(
            revealed["material_id"].astype(str)
        )

        current_checkpoint_dir = round_dir
        current_checkpoints = [
            round_dir / f"model_{m}.pt"
            for m in range(N_MEMBERS)
        ]

        for path in current_checkpoints:
            assert path.exists(), f"Missing checkpoint: {path}"

        continue

    # Never overwrite an incomplete round.
    if round_dir.exists():
        raise RuntimeError(
            f"{round_dir} already exists but has no completion "
            "marker. Inspect it before proceeding; no files overwritten."
        )

    round_dir.mkdir(parents=True)

    # Build remaining pool.
    pool_ids = [
        mid for mid in wbm_ids
        if mid not in queried_ids
    ]

    assert len(pool_ids) == len(wbm_ids) - len(queried_ids)
    assert len(pool_ids) >= ACQUISITION_SIZE

    print("Previously queried:", len(queried_ids))
    print("Remaining pool:", len(pool_ids))

    # 1. Load current ensemble.
    models = [
        load_model(path)
        for path in current_checkpoints
    ]

    # 2. Predict remaining pool.
    print("\nRunning ensemble inference...")

    ensemble_predictions = predict_pool(
        models, pool_ids
    )

    del models
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Calculate ensemble statistics.
    mean_prediction = ensemble_predictions.mean(axis=0)
    uncertainty = ensemble_predictions.std(axis=0)

    pool_predictions = pd.DataFrame({
        "material_id": pool_ids,
        "predicted_e_above_hull": mean_prediction,
        "uncertainty": uncertainty
    })

    pool_predictions.to_csv(
        round_dir / "pool_predictions.csv",
        index=False
    )

    np.save(
        round_dir / "ensemble_predictions.npy",
        ensemble_predictions
    )

    # 4. Greedy acquisition: lowest predicted hull energy.
    order = np.argsort(mean_prediction, kind="stable")
    selected_indices = order[:ACQUISITION_SIZE]

    selected = pool_predictions.iloc[
        selected_indices
    ].copy().reset_index(drop=True)

    selected["round"] = round_number
    selected["policy"] = "greedy"

    selected_ids = selected["material_id"].astype(str).tolist()

    assert len(set(selected_ids)) == ACQUISITION_SIZE
    assert not (set(selected_ids) & queried_ids)

    selected.to_csv(
        round_dir / "selected.csv",
        index=False
    )

    # 5. Reveal oracle labels.
    missing_labels = [
        mid for mid in selected_ids
        if mid not in oracle_lookup
    ]

    assert not missing_labels, (
        f"Missing oracle labels for {len(missing_labels)} materials"
    )

    revealed = selected[["material_id"]].copy()
    revealed["oracle_target"] = [
        oracle_lookup[mid] for mid in selected_ids
    ]
    revealed["round"] = round_number
    revealed["policy"] = "greedy"

    revealed.to_csv(
        round_dir / "revealed.csv",
        index=False
    )

    queried_ids.update(selected_ids)

    # 6. Save cumulative labeled dataset.
    cumulative_ids = sorted(queried_ids)

    cumulative = pd.DataFrame({
        "material_id": cumulative_ids,
        "oracle_target": [
            oracle_lookup[mid] for mid in cumulative_ids
        ]
    })

    cumulative.to_csv(
        round_dir / "cumulative_labeled.csv",
        index=False
    )

    print("\nAcquisition summary:")
    print("Selected:", len(selected_ids))
    print(
        "Mean revealed hull energy:",
        float(revealed["oracle_target"].mean())
    )
    print(
        "Best revealed hull energy:",
        float(revealed["oracle_target"].min())
    )
    print(
        "Revealed stable candidates (<= 0.1):",
        int((revealed["oracle_target"] <= 0.1).sum())
    )
    print("Total queried:", len(queried_ids))

    # 7. Fine-tune all five ensemble members.
    print("\nFine-tuning ensemble on accumulated labels...")
    print("WBM training labels:", len(queried_ids))
    print("MP training structures:", len(mp_train_idx))

    member_results = []

    for member in range(N_MEMBERS):
        checkpoint_out = (
            round_dir / f"model_{member}.pt"
        )

        best_mae, history = train_member(
            member=member,
            checkpoint_in=current_checkpoints[member],
            checkpoint_out=checkpoint_out,
            labeled_ids=cumulative_ids,
            round_number=round_number
        )

        member_results.append({
            "member": member,
            "best_mp_val_mae": best_mae,
            "history": history
        })

    with open(round_dir / "training_metrics.json", "w") as f:
        json.dump(member_results, f, indent=2)

    # 8. Update checkpoint pointers.
    current_checkpoint_dir = round_dir
    current_checkpoints = [
        round_dir / f"model_{m}.pt"
        for m in range(N_MEMBERS)
    ]

    # 9. Completion marker is written LAST.
    metadata = {
        "round": round_number,
        "policy": "greedy",
        "acquisition_size": ACQUISITION_SIZE,
        "total_queried": len(queried_ids),
        "remaining_pool": len(wbm_ids) - len(queried_ids),
        "ensemble_size": N_MEMBERS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "target_mean": TARGET_MEAN,
        "target_std": TARGET_STD,
        "completed": True
    }

    with open(completion_file, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{round_name.upper()} COMPLETE")
    print("Saved to:", round_dir)

    # Explicitly release memory.
    del ensemble_predictions
    del pool_predictions
    del selected
    del revealed
    del cumulative

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# -------------------- FINAL SUMMARY --------------------

print("\n" + "=" * 70)
print("ROUNDS 03–18 FINISHED")
print("=" * 70)

print("Total queried:", len(queried_ids))
print("Expected total:", 2000)
print("Remaining pool:", len(wbm_ids) - len(queried_ids))

assert len(queried_ids) == 2000, (
    f"Expected 2000 queried materials, got {len(queried_ids)}"
)

print("\nRound directories:")
for r in range(START_ROUND, N_ROUNDS + 1):
    path = AL_DIR / f"round_{r:02d}"
    print(path, "COMPLETE" if (
        path / "round_complete.json"
    ).exists() else "INCOMPLETE")

print("\nAll rounds completed successfully.")


# In[2]:


import pandas as pd
import numpy as np

ROOT = "/workspace/ENM5310"

df = pd.read_csv(f"{ROOT}/wbm_oracle_labels.csv")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

y = df["oracle_target"]

print("\nTarget statistics:")
print(y.describe(percentiles=[
    0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999
]))

print("\nNegative values:", (y < 0).sum())
print("Zero values:", (y == 0).sum())
print("Positive values:", (y > 0).sum())

print("\nMost negative observations:")
print(
    df.nsmallest(20, "oracle_target").to_string(index=False)
)

print("\nNaN values:", y.isna().sum())
print("Infinite values:", (~np.isfinite(y)).sum())


# In[ ]:





# In[6]:


import requests
import gzip
import io
import numpy as np
import pandas as pd

ROOT = "/workspace/ENM5310"
TARGET = "e_above_hull_mp2020_corrected_ppd_mp"

# 1. Download the previously verified working Figshare file.
URL = "https://ndownloader.figshare.com/files/64706751"

response = requests.get(URL, timeout=180)
response.raise_for_status()

content = response.content

assert len(content) > 1_000_000, (
    f"Unexpectedly small download: {len(content)} bytes"
)
assert content[:2] == b"\x1f\x8b", "Download is not a valid gzip file"

print(f"Downloaded: {len(content) / 1024**2:.2f} MB")

# 2. Decompress and load directly. No matbench_discovery import.
csv_bytes = gzip.decompress(content)
reference_df = pd.read_csv(io.BytesIO(csv_bytes))

print("Reference shape:", reference_df.shape)
print("Reference columns:", reference_df.columns.tolist())

assert TARGET in reference_df.columns

# 3. Identify material ID column.
id_candidates = ["material_id", "mat_id", "id"]
id_col = next(
    (c for c in id_candidates if c in reference_df.columns),
    None
)
assert id_col is not None, (
    f"Could not identify material ID column: "
    f"{reference_df.columns.tolist()}"
)

reference_df[id_col] = reference_df[id_col].astype(str).str.strip()

reference = (
    reference_df
    .drop_duplicates(id_col)
    .set_index(id_col)[TARGET]
)

# 4. Load our oracle labels.
ours_df = pd.read_csv(f"{ROOT}/wbm_oracle_labels.csv")
ours_df["material_id"] = (
    ours_df["material_id"].astype(str).str.strip()
)

ours = (
    ours_df
    .drop_duplicates("material_id")
    .set_index("material_id")["oracle_target"]
)

# 5. Compare.
comparison = pd.concat(
    [
        ours.rename("our_target"),
        reference.rename("official_target")
    ],
    axis=1,
    join="outer"
)

matched = comparison.dropna()

difference = (
    matched["our_target"] - matched["official_target"]
).abs()

print("\n========== COMPARISON ==========")
print("Our labels:", len(ours))
print("Official labels:", len(reference))
print("Matched IDs:", len(matched))
print("Only in ours:", comparison["official_target"].isna().sum())
print("Only in reference:", comparison["our_target"].isna().sum())

print("\nMaximum absolute difference:", difference.max())
print("Mean absolute difference:", difference.mean())
print(
    "Matches within 1e-8:",
    np.isclose(
        matched["our_target"],
        matched["official_target"],
        atol=1e-8,
        rtol=0
    ).sum()
)

print("\nLargest discrepancies:")
print(
    matched.assign(abs_diff=difference)
    .sort_values("abs_diff", ascending=False)
    .head(15)
)

# 6. Final verification.
all_match = (
    len(matched) == len(ours) == len(reference)
    and np.allclose(
        matched["our_target"],
        matched["official_target"],
        atol=1e-8,
        rtol=0
    )
)

print("\nRESULT:", "ALL LABELS MATCH" if all_match else "MISMATCH FOUND")


# In[7]:


import subprocess

SRC = "/workspace/ENM5310/active_learning/greedy"
DST = "gdrive:ENM5310/active_learning/greedy"

# Non-destructive backup: does not delete existing Drive files.
subprocess.run([
    "rclone", "copy", SRC, DST,
    "--progress",
    "--transfers", "8",
    "--checkers", "16",
], check=True)

# Verify local files against the Drive backup.
subprocess.run([
    "rclone", "check", SRC, DST,
    "--one-way",
], check=True)

print("BACKUP AND VERIFICATION COMPLETE")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:


get_ipython().system('pip -q install ijson')


# In[4]:


# Cell 1: installs (restart the runtime if pip asks you to)
get_ipython().system('pip install -q mace-torch matbench-discovery pymatgen')


# # Imports

# In[ ]:


import os
import bz2
import requests
import pandas as pd

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from matbench_discovery.data import DataFiles

# --------------------------------------------------
# 1. Locate and validate structure archive
# --------------------------------------------------

structure_file = str(DataFiles.wbm_initial_structures.path)

print("Structure file:", structure_file)

def valid_bz2(path):
    if not os.path.exists(path):
        return False
    if os.path.getsize(path) < 1_000_000:
        return False
    with open(path, "rb") as f:
        return f.read(3) == b"BZh"

# --------------------------------------------------
# 2. Download only if archive is invalid
# --------------------------------------------------

if not valid_bz2(structure_file):

    print("Archive invalid or incomplete. Downloading...")

    url = "https://ndownloader.figshare.com/files/40344466"
    temp_file = structure_file + ".part"

    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))

    response = session.get(
        url,
        stream=True,
        timeout=(30, 180)
    )
    response.raise_for_status()

    total_bytes = 0

    with open(temp_file, "wb") as f:
        for chunk in response.iter_content(8 * 1024 * 1024):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)

                if total_bytes % (100 * 1024 * 1024) < len(chunk):
                    print(f"Downloaded: {total_bytes / 1e6:.1f} MB")

    response.close()

    assert valid_bz2(temp_file), "Downloaded archive failed validation."

    os.replace(temp_file, structure_file)

print("Archive size (MB):", round(os.path.getsize(structure_file)/1e6, 2))
print("Archive validation: PASSED")

# --------------------------------------------------
# 3. Load column-oriented JSON (NOT JSON Lines)
# --------------------------------------------------

print("\nLoading crystal structures...")

df_structures = pd.read_json(
    structure_file,
    compression="bz2",
    orient="columns"
)

print("Loaded structure dataset:", df_structures.shape)

# --------------------------------------------------
# 4. Validate and normalize identifiers
# --------------------------------------------------

required = ["material_id", "formula_from_cse", "initial_structure"]

assert all(c in df_structures.columns for c in required)

df_structures = df_structures[required].copy()

wbm["material_id"] = wbm["material_id"].astype(str)
df_structures["material_id"] = df_structures["material_id"].astype(str)

print("Summary unique IDs:", wbm["material_id"].nunique())
print("Structure unique IDs:", df_structures["material_id"].nunique())

# --------------------------------------------------
# 5. Validate overlap BEFORE merging
# --------------------------------------------------

summary_ids = set(wbm["material_id"])
structure_ids = set(df_structures["material_id"])

overlap = summary_ids.intersection(structure_ids)

print("\nID MATCHING")
print("Summary IDs:", len(summary_ids))
print("Structure IDs:", len(structure_ids))
print("Overlapping IDs:", len(overlap))
print("Summary coverage:", round(len(overlap)/len(summary_ids)*100, 2), "%")

# --------------------------------------------------
# 6. Merge
# --------------------------------------------------

assert df_structures["material_id"].is_unique, \
    "Duplicate material IDs in structure dataset."

df_model = wbm.merge(
    df_structures,
    on="material_id",
    how="inner",
    validate="one_to_one"
)

df_model_unique = df_model[
    df_model["unique_prototype"] == True
].copy()

# --------------------------------------------------
# 7. Final report
# --------------------------------------------------

print("\n" + "="*45)
print("DATA ENGINEERING REPORT")
print("="*45)

print("WBM summary:", len(wbm))
print("WBM structures:", len(df_structures))
print("Successful joins:", len(df_model))
print("Unique-prototype materials:", len(df_model_unique))

print("\nMissing values:")
print(df_model[
    ["initial_structure",
     "e_above_hull_wbm",
     "e_above_hull_mp2020_corrected_ppd_mp"]
].isna().sum())

print("\nJoined sample:")
display(df_model[
    ["material_id", "formula", "e_above_hull_wbm",
     "e_above_hull_mp2020_corrected_ppd_mp"]
].head())

print("\nDATA ENGINEERING COMPLETE")


# In[ ]:


import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ID_COL = "material_id"

TARGET_COL = "e_above_hull_mp2020_corrected_ppd_mp"

LABEL_COLS = [
    "e_above_hull_wbm",
    "e_above_hull_mp2020_corrected_ppd_mp"
]

# --------------------------------------------------
# 2. Validate integrated dataset
# --------------------------------------------------

assert ID_COL in df_model_unique.columns
assert TARGET_COL in df_model_unique.columns
assert "initial_structure" in df_model_unique.columns

assert df_model_unique[ID_COL].is_unique

# --------------------------------------------------
# 3. Construct hidden oracle table
# --------------------------------------------------

oracle_table = df_model_unique[
    [ID_COL] + LABEL_COLS
].copy()

for col in LABEL_COLS:
    oracle_table[col] = pd.to_numeric(
        oracle_table[col], errors="coerce"
    )

# Retain candidates with valid primary oracle labels
oracle_table = oracle_table.dropna(
    subset=[TARGET_COL]
).reset_index(drop=True)

# --------------------------------------------------
# 4. Construct candidate pool
# --------------------------------------------------

candidate_columns = [
    "material_id",
    "formula",
    "formula_from_cse",
    "initial_structure"
]

candidate_pool = df_model_unique[
    candidate_columns
].copy()

# Retain only candidates with oracle evaluations
candidate_pool = candidate_pool[
    candidate_pool[ID_COL].isin(oracle_table[ID_COL])
].reset_index(drop=True)

# --------------------------------------------------
# 5. Validate separation
# --------------------------------------------------

assert candidate_pool[ID_COL].is_unique
assert oracle_table[ID_COL].is_unique

assert not set(LABEL_COLS).intersection(
    candidate_pool.columns
)

assert set(candidate_pool[ID_COL]) == set(
    oracle_table[ID_COL]
)

assert candidate_pool["initial_structure"].notna().all()

# --------------------------------------------------
# 6. Final report
# --------------------------------------------------

print("=" * 50)
print("CANDIDATE / ORACLE SEPARATION")
print("=" * 50)

print("Candidate pool:", len(candidate_pool))
print("Oracle table:", len(oracle_table))

print("\nCandidate columns:")
print(candidate_pool.columns.tolist())

print("\nOracle columns:")
print(oracle_table.columns.tolist())

print("\nMissing values in candidate pool:")
print(candidate_pool.isna().sum())

print("\nTarget distribution:")
print(oracle_table[TARGET_COL].describe())

print("\nSeparation validation: PASSED")


# In[ ]:


# Inspect available Materials Project datasets
print("Available MP-related datasets:\n")

for name in dir(DataFiles):
    if any(key in name.lower() for key in
           ["mp", "train", "structure", "entry", "trajectory"]):
        print(name)

# Inspect relevant WBM energy columns
print("\nWBM formation energy columns:")

for col in wbm.columns:
    if "form" in col.lower() or "hull" in col.lower():
        print(col)

# Check whether corrected formation energies are available
target_col = "e_form_per_atom_mp2020_corrected"

if target_col in wbm.columns:
    print("\nCorrected formation energy statistics:")
    print(wbm.loc[
        wbm["unique_prototype"] == True, target_col
    ].describe())


# In[ ]:


import os

MP_DIR = "/content"

files = [
    "mp_computed_structure_entries.json.gz",
    "mp_energies.csv.gz",
    "mp_elemental_ref_entries.json.gz",
    "mp_patched_phase_diagram.pkl.gz"
]

for filename in files:
    path = os.path.join(MP_DIR, filename)

    assert os.path.exists(path), f"Missing: {filename}"
    print(filename, round(os.path.getsize(path) / 1e6, 2), "MB")

print("\nAll files uploaded successfully.")


# In[ ]:


import gzip
import pandas as pd
import json
import os

MP_DIR = "/content"

# 1. Inspect MP energies
energies_path = f"{MP_DIR}/mp_energies.csv.gz"

mp_energies_sample = pd.read_csv(
    energies_path, nrows=5
)

print("MP ENERGIES")
print("Columns:", mp_energies_sample.columns.tolist())
display(mp_energies_sample.head())

# 2. Inspect computed structure entries
entries_path = f"{MP_DIR}/mp_computed_structure_entries.json.gz"

with gzip.open(entries_path, "rt") as f:
    print("\nMP STRUCTURE ENTRIES (first 2000 chars)")
    print(f.read(2000))

# 3. Inspect elemental references
refs_path = f"{MP_DIR}/mp_elemental_ref_entries.json.gz"

with gzip.open(refs_path, "rt") as f:
    print("\nELEMENTAL REFERENCES")
    print(f.read(2000))


# In[ ]:


get_ipython().system('pip -q install ijson')

import gzip
import ijson
import pandas as pd

# 1. Inspect MP energy dataset
mp_energies = pd.read_csv("/content/mp_energies.csv.gz")

print("MP energy records:", len(mp_energies))
print("\nEnergy types:")
print(mp_energies["energy_type"].value_counts(dropna=False))

print("\nMissing values:")
print(mp_energies.isna().sum())

print("\nFormation energy statistics:")
print(mp_energies["formation_energy_per_atom"].describe())

# 2. Inspect structure archive's top-level schema
path = "/content/mp_computed_structure_entries.json.gz"

top_level_keys = []

with gzip.open(path, "rb") as f:
    for prefix, event, value in ijson.parse(f):
        if prefix == "" and event == "map_key":
            top_level_keys.append(value)
            print("Field:", value)

            if len(top_level_keys) >= 12:
                break

print("\nTop-level fields:", top_level_keys)


# In[ ]:


import gzip
import ijson
import pandas as pd
import os

# 1. Load energy metadata
mp = pd.read_csv("/content/mp_energies.csv.gz")

print("MP energy records:", len(mp))
print("Duplicate material IDs:", mp.material_id.duplicated().sum())

# 2. Stream structure IDs without loading structures into RAM
structure_path = "/content/mp_computed_structure_entries.json.gz"

structure_ids = set()

with gzip.open(structure_path, "rb") as f:
    for idx, mid in ijson.kvitems(f, "material_id"):
        structure_ids.add(str(mid))

print("MP structure IDs:", len(structure_ids))

# 3. Inspect one actual structure entry
with gzip.open(structure_path, "rb") as f:
    first_entry = next(ijson.kvitems(f, "entry"))[1]

print("\nEntry fields:", list(first_entry.keys()))
print("Has structure:", "structure" in first_entry)

# 4. Match energy records and structures
energy_ids = set(mp.material_id.astype(str))
overlap = energy_ids & structure_ids

print("\nDATASET VALIDATION")
print("Energy records:", len(mp))
print("Unique energy IDs:", len(energy_ids))
print("Structure IDs:", len(structure_ids))
print("Matched IDs:", len(overlap))
print("Energy coverage:", round(100 * len(overlap) / len(energy_ids), 2), "%")

# 5. Check target quality
print("\nENERGY TYPE DISTRIBUTION")
print(mp.energy_type.value_counts())

print("\nMissing formation energies:", mp.formation_energy_per_atom.isna().sum())

print("\nAUDIT COMPLETE")


# In[ ]:


import ijson
import gzip
import pandas as pd

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from decimal import Decimal


def convert_decimals(obj):
    if isinstance(obj, Decimal):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_decimals(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_decimals(v) for v in obj]
    return obj


# 1. Prepare MP training metadata
mp_training = mp_energies[
    [
        "material_id",
        "formula",
        "formation_energy_per_atom",
        "energy_above_hull",
        "energy_type"
    ]
].copy()

mp_training = mp_training.rename(
    columns={
        "formation_energy_per_atom": "target"
    }
)

assert mp_training.material_id.is_unique
assert mp_training.target.notna().all()

# 2. Extract one structure entry
structure_path = "/content/mp_computed_structure_entries.json.gz"

with gzip.open(structure_path, "rb") as f:
    first_entry = next(
        ijson.kvitems(f, "entry")
    )[1]

# Convert Decimal values
structure_dict = convert_decimals(first_entry["structure"])

# Convert to pymatgen
structure = Structure.from_dict(structure_dict)

# Convert to ASE
atoms = AseAtomsAdaptor.get_atoms(structure)

print("Material:", structure.composition.reduced_formula)
print("Atoms:", len(atoms))
print("ASE conversion: SUCCESS")

material_id = first_entry["data"]["material_id"]

label = mp_training.loc[
    mp_training.material_id == material_id,
    "target"
].iloc[0]

print("MP TRAINING DATA")
print("Records:", len(mp_training))
print("Target:", "formation_energy_per_atom")

print("\nSTRUCTURE CONVERSION")
print("Material:", material_id)
print("Formula:", structure.composition.reduced_formula)
print("Number of atoms:", len(atoms))
print("ASE conversion: SUCCESS")
print("Training label:", label)


# In[ ]:


import torch
from mace.calculators import mace_mp

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# Load pretrained MACE-MP-0
calculator = mace_mp(
    model="medium",
    device="cuda" if torch.cuda.is_available() else "cpu",
    default_dtype="float32"
)

print("MACE-MP-0 loaded successfully")


# In[ ]:


print(calculator.models[0])
print("\nModel modules:")

for name, module in calculator.models[0].named_modules():
    if name:
        print(name, type(module).__name__)


# In[ ]:


import torch

model = calculator.models[0]
model.eval()

# Convert ASE structure into MACE graph
batch = calculator._atoms_to_batch(atoms)
batch_dict = batch.to_dict()

# Direct model forward pass
with torch.no_grad():
    output = model(
        batch_dict,
        compute_force=False
    )

node_feats = output["node_feats"]

print("Full node feature shape:", node_feats.shape)

# Final 128-dimensional scalar representation
embeddings = node_feats[:, -128:]

print("Final embedding shape:", embeddings.shape)
print("Embedding dtype:", embeddings.dtype)
print("Embedding device:", embeddings.device)
print("Embedding finite:", torch.isfinite(embeddings).all().item())


# In[ ]:


model = calculator.models[0]

for i, product in enumerate(model.products):
    print(
        f"Block {i}:",
        product.linear.irreps_out,
        "Dimension:",
        product.linear.irreps_out.dim
    )

print("\nFinal embedding dimension:",
      model.products[-1].linear.irreps_out.dim)


# In[ ]:


import gzip
import ijson
import torch
import time
import numpy as np

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from decimal import Decimal

embeddings_100 = []
labels_100 = []
ids_100 = []

energy_lookup = mp_training.set_index("material_id")["target"]

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
start = time.time()

with gzip.open(structure_path, "rb") as f:
    material_ids = dict(ijson.kvitems(f, "material_id"))

with gzip.open(structure_path, "rb") as f:
    for i, entry in ijson.kvitems(f, "entry"):
        if len(embeddings_100) >= 100:
            break

        mid = material_ids.get(i)

        if mid not in energy_lookup.index:
            continue

        structure = Structure.from_dict(
            convert_decimals(entry["structure"])
        )

        atoms = AseAtomsAdaptor.get_atoms(structure)
        batch = calculator._atoms_to_batch(atoms)

        with torch.no_grad():
            output = model(batch.to_dict(), compute_force=False)

        embeddings_100.append(
            output["node_feats"][:, -128:].cpu().numpy()
        )
        labels_100.append(energy_lookup.loc[mid])
        ids_100.append(mid)

torch.cuda.synchronize()
elapsed = time.time() - start

print("Structures processed:", len(embeddings_100))
print("Elapsed time:", round(elapsed, 2), "seconds")
print("Throughput:", round(len(embeddings_100) / elapsed, 2), "structures/sec")
print("Peak GPU memory (GB):",
      round(torch.cuda.max_memory_allocated() / 1e9, 3))
print("Embedding dimensions:", set(x.shape[1] for x in embeddings_100))


# In[ ]:


import gzip
import ijson
import torch
import time
import numpy as np

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

# Load 100 structures into ASE first
structures_100 = []

with gzip.open(structure_path, "rb") as f:
    for i, entry in ijson.kvitems(f, "entry"):
        if len(structures_100) >= 100:
            break

        structure = Structure.from_dict(
            convert_decimals(entry["structure"])
        )
        structures_100.append(AseAtomsAdaptor.get_atoms(structure))

print("Structures loaded:", len(structures_100))


# In[ ]:


import inspect
from mace.data import AtomicData, config_from_atoms
from mace.tools import torch_geometric

print("AtomicData.from_config:")
print(inspect.signature(AtomicData.from_config))

print("\nBatch implementation:")
print(torch_geometric)


# In[ ]:


import inspect
from mace.tools import torch_geometric

single_batch = calculator._atoms_to_batch(structures_100[0])

print("Output type:", type(single_batch))
print("Batch class:", torch_geometric.Batch)
print("Batch attributes:", single_batch.keys)
print("Calculator conversion method:")
print(inspect.getsource(calculator._atoms_to_batch))


# In[ ]:


import torch
import time
from mace.data import AtomicData, config_from_atoms, KeySpecification
from mace.tools import torch_geometric, torch_tools

def atoms_to_graph(atoms):
    keyspec = KeySpecification(
        info_keys=calculator.info_keys,
        arrays_keys=calculator.arrays_keys
    )

    with torch_tools.default_dtype(calculator.default_dtype):
        config = config_from_atoms(
            atoms,
            key_specification=keyspec,
            head_name=calculator.head
        )

        return AtomicData.from_config(
            config,
            z_table=calculator.z_table,
            cutoff=calculator.r_max,
            heads=calculator.available_heads
        )

# Precompute graph objects
graphs = [atoms_to_graph(atoms) for atoms in structures_100]

print("Graphs created:", len(graphs))

# Benchmark different batch sizes
for batch_size in [1, 4, 8, 16, 32]:

    torch.cuda.reset_peak_memory_stats()
    start = time.time()

    for i in range(0, len(graphs), batch_size):
        batch = torch_geometric.Batch.from_data_list(
            graphs[i:i + batch_size]
        ).to(calculator.device)

        with torch.no_grad():
            output = model(batch.to_dict(), compute_force=False)

    torch.cuda.synchronize()
    elapsed = time.time() - start

    print(
        f"Batch {batch_size:2d} | "
        f"Time {elapsed:.2f}s | "
        f"Throughput {len(graphs)/elapsed:.2f} structures/s | "
        f"Peak GPU {torch.cuda.max_memory_allocated()/1e9:.3f} GB"
    )


# In[ ]:


import gzip
import ijson
import time
import torch

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

BATCH_SIZE = 32
N_TEST = 500

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start = time.time()
graphs_batch = []
processed = 0

with gzip.open(structure_path, "rb") as f:
    material_ids = dict(ijson.kvitems(f, "material_id"))

with gzip.open(structure_path, "rb") as f:
    for i, entry in ijson.kvitems(f, "entry"):

        if processed >= N_TEST:
            break

        mid = material_ids.get(i)
        if mid not in energy_lookup.index:
            continue

        structure = Structure.from_dict(
            convert_decimals(entry["structure"])
        )
        atoms = AseAtomsAdaptor.get_atoms(structure)

        graphs_batch.append(atoms_to_graph(atoms))
        processed += 1

        if len(graphs_batch) == BATCH_SIZE or processed == N_TEST:
            batch = torch_geometric.Batch.from_data_list(
                graphs_batch
            ).to(calculator.device)

            with torch.no_grad():
                output = model(batch.to_dict(), compute_force=False)

            graphs_batch = []

torch.cuda.synchronize()
elapsed = time.time() - start

print("Structures processed:", processed)
print("Total time:", round(elapsed, 2), "seconds")
print("End-to-end throughput:", round(processed / elapsed, 2), "structures/sec")
print("Peak GPU memory:", round(torch.cuda.max_memory_allocated()/1e9, 3), "GB")


# In[ ]:


import gzip
import ijson
import time

N = 500

times = {
    "Decimal conversion": 0.0,
    "Pymatgen conversion": 0.0,
    "ASE conversion": 0.0,
    "Graph construction": 0.0
}

count = 0

with gzip.open(structure_path, "rb") as f:
    for i, entry in ijson.kvitems(f, "entry"):

        if count >= N:
            break

        t = time.perf_counter()
        structure_dict = convert_decimals(entry["structure"])
        times["Decimal conversion"] += time.perf_counter() - t

        t = time.perf_counter()
        structure = Structure.from_dict(structure_dict)
        times["Pymatgen conversion"] += time.perf_counter() - t

        t = time.perf_counter()
        atoms = AseAtomsAdaptor.get_atoms(structure)
        times["ASE conversion"] += time.perf_counter() - t

        t = time.perf_counter()
        graph = atoms_to_graph(atoms)
        times["Graph construction"] += time.perf_counter() - t

        count += 1

print(f"Profiled {count} structures")
for stage, elapsed in times.items():
    print(f"{stage}: {elapsed:.4f}s ({elapsed/count*1000:.2f} ms/structure)")


# In[ ]:


import gzip
import ijson
import time

N = 2000
count = 0
start = time.perf_counter()

with gzip.open(structure_path, "rb") as f:
    for i, entry in ijson.kvitems(f, "entry"):
        if count >= N:
            break

        structure = Structure.from_dict(
            convert_decimals(entry["structure"])
        )
        atoms = AseAtomsAdaptor.get_atoms(structure)
        graph = atoms_to_graph(atoms)

        count += 1

elapsed = time.perf_counter() - start

print("Structures:", count)
print("Total time:", round(elapsed, 3), "s")
print("Throughput:", round(count / elapsed, 2), "structures/s")


# In[ ]:


import gzip
import ijson
import time
import torch

N = 2000
BATCH_SIZE = 32

graphs_batch = []
processed = 0

torch.cuda.synchronize()
start = time.perf_counter()

with gzip.open(structure_path, "rb") as f:
    for i, entry in ijson.kvitems(f, "entry"):

        if processed >= N:
            break

        structure = Structure.from_dict(
            convert_decimals(entry["structure"])
        )
        atoms = AseAtomsAdaptor.get_atoms(structure)
        graphs_batch.append(atoms_to_graph(atoms))
        processed += 1

        if len(graphs_batch) == BATCH_SIZE or processed == N:
            batch = torch_geometric.Batch.from_data_list(
                graphs_batch
            ).to(calculator.device)

            with torch.no_grad():
                output = model(batch.to_dict(), compute_force=False)

            graphs_batch = []

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print("Processed:", processed)
print("Total time:", round(elapsed, 2), "s")
print("End-to-end throughput:", round(processed / elapsed, 2), "structures/s")


# In[ ]:


import os
import gzip
import ijson
import time
import numpy as np
import torch

OUTPUT_DIR = "/content/mp_embeddings"
BATCH_SIZE = 32
SHARD_SIZE = 2048

os.makedirs(OUTPUT_DIR, exist_ok=True)

energy_lookup = mp_training.set_index("material_id")["target"]

# Map archive indices to Materials Project IDs
with gzip.open(structure_path, "rb") as f:
    material_ids = dict(ijson.kvitems(f, "material_id"))

graphs_batch = []
batch_ids = []
batch_labels = []

shard_embeddings = []
shard_ids = []
shard_labels = []
shard_counts = []

processed = 0
shard_number = 0

torch.cuda.synchronize()
start = time.perf_counter()

def save_shard():
    global shard_number

    embeddings = np.concatenate(shard_embeddings, axis=0)
    counts = np.asarray(shard_counts, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(counts)])

    path = os.path.join(
        OUTPUT_DIR, f"mp_embeddings_{shard_number:03d}.npz"
    )

    np.savez(
        path,
        embeddings=embeddings,
        ids=np.asarray(shard_ids),
        labels=np.asarray(shard_labels, dtype=np.float32),
        atom_counts=counts,
        offsets=offsets
    )

    shard_number += 1
    print(f"Saved shard {shard_number} | Total structures: {processed}")

    shard_embeddings.clear()
    shard_ids.clear()
    shard_labels.clear()
    shard_counts.clear()


with gzip.open(structure_path, "rb") as f:

    for idx, entry in ijson.kvitems(f, "entry"):

        mid = material_ids.get(idx)

        if mid not in energy_lookup.index:
            continue

        structure = Structure.from_dict(
            convert_decimals(entry["structure"])
        )
        atoms = AseAtomsAdaptor.get_atoms(structure)

        graphs_batch.append(atoms_to_graph(atoms))
        batch_ids.append(mid)
        batch_labels.append(energy_lookup.loc[mid])

        if len(graphs_batch) == BATCH_SIZE:

            batch = torch_geometric.Batch.from_data_list(
                graphs_batch
            ).to(calculator.device)

            with torch.no_grad():
                output = model(batch.to_dict(), compute_force=False)

            shard_embeddings.append(
                output["node_feats"][:, -128:].cpu().numpy()
            )

            shard_counts.extend(
                [g["node_attrs"].shape[0] for g in graphs_batch]
            )
            shard_ids.extend(batch_ids)
            shard_labels.extend(batch_labels)

            processed += len(graphs_batch)

            graphs_batch.clear()
            batch_ids.clear()
            batch_labels.clear()

            if len(shard_ids) >= SHARD_SIZE:
                save_shard()

# Process remaining structures
if graphs_batch:
    batch = torch_geometric.Batch.from_data_list(
        graphs_batch
    ).to(calculator.device)

    with torch.no_grad():
        output = model(batch.to_dict(), compute_force=False)

    shard_embeddings.append(
        output["node_feats"][:, -128:].cpu().numpy()
    )
    shard_counts.extend(
        [g["node_attrs"].shape[0] for g in graphs_batch]
    )
    shard_ids.extend(batch_ids)
    shard_labels.extend(batch_labels)

    processed += len(graphs_batch)

if shard_ids:
    save_shard()

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print("\nEXTRACTION COMPLETE")
print("Structures:", processed)
print("Expected:", len(energy_lookup))
print("Shards:", shard_number)
print("Elapsed minutes:", round(elapsed / 60, 2))
print("Throughput:", round(processed / elapsed, 2), "structures/sec")
print("Output:", OUTPUT_DIR)


# In[ ]:


import os
import glob
import numpy as np

shard_files = sorted(
    glob.glob("/content/mp_embeddings/mp_embeddings_*.npz")
)

saved_ids = set()
total_structures = 0
total_atoms = 0

for path in shard_files:
    with np.load(path) as data:
        total_structures += len(data["ids"])
        total_atoms += int(data["atom_counts"].sum())
        saved_ids.update(data["ids"].tolist())

print("Saved shards:", len(shard_files))
print("Saved structures:", total_structures)
print("Unique IDs:", len(saved_ids))
print("Total atoms:", total_atoms)
print("Last shard:", os.path.basename(shard_files[-1]))


# In[ ]:


import os
import glob
import gzip
import ijson
import time
import numpy as np
import torch

OUTPUT_DIR = "/content/mp_embeddings"
BATCH_SIZE = 8
SHARD_SIZE = 2048

# Recover completed structures
shard_files = sorted(glob.glob(f"{OUTPUT_DIR}/mp_embeddings_*.npz"))

saved_ids = set()
for path in shard_files:
    with np.load(path) as data:
        saved_ids.update(data["ids"].tolist())

energy_lookup = mp_training.set_index("material_id")["target"]

# Adaptive inference: split batches automatically after CUDA OOM
def infer_graphs(graph_list):
    try:
        batch = torch_geometric.Batch.from_data_list(
            graph_list
        ).to(calculator.device)

        with torch.no_grad():
            output = model(batch.to_dict(), compute_force=False)

        ptr = batch.ptr.cpu().tolist()
        node_features = output["node_feats"][:, -128:].cpu().numpy()

        results = [
            node_features[ptr[j]:ptr[j+1]]
            for j in range(len(graph_list))
        ]

        del batch, output
        return results

    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise

        del batch
        torch.cuda.empty_cache()

        if len(graph_list) == 1:
            raise

        midpoint = len(graph_list) // 2

        return (
            infer_graphs(graph_list[:midpoint])
            + infer_graphs(graph_list[midpoint:])
        )


# Resume extraction
shard_number = len(shard_files)
processed = len(saved_ids)

shard_embeddings = []
shard_ids = []
shard_labels = []
shard_counts = []

graphs_batch = []
batch_ids = []
batch_labels = []

def save_shard():
    global shard_number

    embeddings = np.concatenate(shard_embeddings, axis=0)
    counts = np.asarray(shard_counts, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(counts)])

    path = os.path.join(
        OUTPUT_DIR,
        f"mp_embeddings_{shard_number:03d}.npz"
    )

    np.savez(
        path,
        embeddings=embeddings,
        ids=np.asarray(shard_ids),
        labels=np.asarray(shard_labels, dtype=np.float32),
        atom_counts=counts,
        offsets=offsets
    )

    shard_number += 1
    print(f"Saved shard {shard_number} | Total: {processed}")

    shard_embeddings.clear()
    shard_ids.clear()
    shard_labels.clear()
    shard_counts.clear()


def process_batch():
    global processed

    if not graphs_batch:
        return

    results = infer_graphs(graphs_batch)

    shard_embeddings.extend(results)
    shard_counts.extend([len(x) for x in results])
    shard_ids.extend(batch_ids)
    shard_labels.extend(batch_labels)

    processed += len(graphs_batch)

    graphs_batch.clear()
    batch_ids.clear()
    batch_labels.clear()

    if len(shard_ids) >= SHARD_SIZE:
        save_shard()


torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()

with gzip.open(structure_path, "rb") as f:
    material_ids = dict(ijson.kvitems(f, "material_id"))

with gzip.open(structure_path, "rb") as f:
    for idx, entry in ijson.kvitems(f, "entry"):

        mid = material_ids.get(idx)

        if mid is None or mid in saved_ids:
            continue

        if mid not in energy_lookup.index:
            continue

        structure = Structure.from_dict(
            convert_decimals(entry["structure"])
        )
        atoms = AseAtomsAdaptor.get_atoms(structure)

        graphs_batch.append(atoms_to_graph(atoms))
        batch_ids.append(mid)
        batch_labels.append(float(energy_lookup.loc[mid]))

        if len(graphs_batch) >= BATCH_SIZE:
            process_batch()

        if processed % 10000 == 0 and processed > len(saved_ids):
            print("Progress:", processed)

# Remaining structures
process_batch()

if shard_ids:
    save_shard()

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print("\nRESUMPTION COMPLETE")
print("Total structures:", processed)
print("Expected structures:", len(energy_lookup))
print("Remaining:", len(energy_lookup) - processed)
print("Total shards:", shard_number)
print("Elapsed minutes:", round(elapsed / 60, 2))
print("Peak GPU memory (GB):",
      round(torch.cuda.max_memory_allocated() / 1e9, 3))


# In[ ]:


import glob
import numpy as np
import os

files = sorted(glob.glob("/content/mp_embeddings/mp_embeddings_*.npz"))

all_ids = []
all_labels = []
total_atoms = 0
invalid_embeddings = 0
invalid_labels = 0
invalid_offsets = 0

for path in files:
    with np.load(path) as d:
        emb = d["embeddings"]
        ids = d["ids"]
        labels = d["labels"]
        counts = d["atom_counts"]
        offsets = d["offsets"]

        all_ids.extend(ids.tolist())
        all_labels.extend(labels.tolist())

        total_atoms += len(emb)

        invalid_embeddings += int(not np.isfinite(emb).all())
        invalid_labels += int(not np.isfinite(labels).all())

        invalid_offsets += int(
            len(offsets) != len(ids) + 1
            or offsets[-1] != len(emb)
            or not np.array_equal(np.diff(offsets), counts)
        )

print("Structures:", len(all_ids))
print("Unique IDs:", len(set(all_ids)))
print("Total atoms:", total_atoms)
print("Embedding dimension:", emb.shape[-1])
print("Invalid embeddings:", invalid_embeddings)
print("Invalid labels:", invalid_labels)
print("Invalid offsets:", invalid_offsets)
print("Expected structures:", len(mp_training))


# In[ ]:


from google.colab import drive
import os
import glob
import shutil
import json

# Mount Google Drive
drive.mount("/content/drive")

SOURCE = "/content/mp_embeddings"
DEST = "/content/drive/MyDrive/ENM5310/mp_embeddings"

os.makedirs(DEST, exist_ok=True)

# Copy all 76 shards
files = sorted(glob.glob(f"{SOURCE}/*.npz"))

for src in files:
    dst = os.path.join(DEST, os.path.basename(src))
    if not os.path.exists(dst):
        shutil.copy2(src, dst)

# Save metadata
manifest = {
    "dataset": "Materials Project",
    "structures": 154718,
    "unique_material_ids": 154718,
    "embedding_dimension": 128,
    "total_atoms": 4864217,
    "target": "formation_energy_per_atom",
    "model": "MACE-MP-0 medium",
    "checkpoint": "2023-12-03-mace-128-L1_epoch-199.model",
    "shards": len(files),
    "batch_size": 32,
}

with open(os.path.join(DEST, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=4)

# Verify copied files
saved_files = glob.glob(f"{DEST}/*.npz")

print("Original shards:", len(files))
print("Drive shards:", len(saved_files))
print("Total size (GB):", round(
    sum(os.path.getsize(p) for p in saved_files) / 1e9, 3
))
print("Saved at:", DEST)


# In[ ]:


print("Candidate pool:", candidate_pool.shape)
print("Columns:", candidate_pool.columns.tolist())

sample = candidate_pool.iloc[0]

print("\nMaterial ID:", sample["material_id"])
print("Structure type:", type(sample["initial_structure"]))
print("Structure sample:", str(sample["initial_structure"])[:500])
print("MACE device:", calculator.device)


# In[ ]:


import os
import time
import numpy as np
import torch

OUTPUT_DIR = "/content/drive/MyDrive/ENM5310/wbm_embeddings"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 8
SHARD_SIZE = 2048

# Recover previously completed WBM structures
shard_files = sorted(
    glob.glob(f"{OUTPUT_DIR}/wbm_embeddings_*.npz")
)

saved_ids = set()

for path in shard_files:
    with np.load(path) as d:
        saved_ids.update(d["ids"].tolist())

print("Previously extracted:", len(saved_ids))

def infer_wbm_graphs(graph_list):
    try:
        batch = torch_geometric.Batch.from_data_list(
            graph_list
        ).to(calculator.device)

        with torch.no_grad():
            output = model(batch.to_dict(), compute_force=False)

        ptr = batch.ptr.cpu().tolist()
        features = output["node_feats"][:, -128:].cpu().numpy()

        results = [
            features[ptr[j]:ptr[j+1]]
            for j in range(len(graph_list))
        ]

        del batch, output
        return results

    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise

        torch.cuda.empty_cache()

        if len(graph_list) == 1:
            raise

        mid = len(graph_list) // 2

        return (
            infer_wbm_graphs(graph_list[:mid])
            + infer_wbm_graphs(graph_list[mid:])
        )


shard_number = len(shard_files)
processed = len(saved_ids)

graphs_batch = []
batch_ids = []
batch_formulas = []

shard_embeddings = []
shard_ids = []
shard_formulas = []
shard_counts = []


def save_wbm_shard():
    global shard_number

    embeddings = np.concatenate(shard_embeddings, axis=0)
    counts = np.asarray(shard_counts, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(counts)])

    path = os.path.join(
        OUTPUT_DIR,
        f"wbm_embeddings_{shard_number:03d}.npz"
    )

    np.savez(
        path,
        embeddings=embeddings,
        ids=np.asarray(shard_ids),
        formulas=np.asarray(shard_formulas),
        atom_counts=counts,
        offsets=offsets
    )

    shard_number += 1

    print(
        f"Saved shard {shard_number} | "
        f"Total structures: {processed}"
    )

    shard_embeddings.clear()
    shard_ids.clear()
    shard_formulas.clear()
    shard_counts.clear()


def process_wbm_batch():
    global processed

    if not graphs_batch:
        return

    results = infer_wbm_graphs(graphs_batch)

    shard_embeddings.extend(results)
    shard_counts.extend([len(x) for x in results])
    shard_ids.extend(batch_ids)
    shard_formulas.extend(batch_formulas)

    processed += len(graphs_batch)

    graphs_batch.clear()
    batch_ids.clear()
    batch_formulas.clear()

    if len(shard_ids) >= SHARD_SIZE:
        save_wbm_shard()


torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()

for row in candidate_pool.itertuples(index=False):

    mid = row.material_id

    if mid in saved_ids:
        continue

    structure = Structure.from_dict(row.initial_structure)
    atoms = AseAtomsAdaptor.get_atoms(structure)

    graphs_batch.append(atoms_to_graph(atoms))
    batch_ids.append(mid)
    batch_formulas.append(row.formula)

    if len(graphs_batch) >= BATCH_SIZE:
        process_wbm_batch()

    if processed > 0 and processed % 10000 == 0:
        print("Progress:", processed)

# Process remaining structures
process_wbm_batch()

if shard_ids:
    save_wbm_shard()

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print("\nWBM EXTRACTION COMPLETE")
print("Structures:", processed)
print("Expected:", len(candidate_pool))
print("Remaining:", len(candidate_pool) - processed)
print("Shards:", shard_number)
print("Elapsed minutes:", round(elapsed / 60, 2))
print(
    "Peak GPU memory (GB):",
    round(torch.cuda.max_memory_allocated() / 1e9, 3)
)


# In[ ]:


import glob
import numpy as np

files = sorted(glob.glob(
    "/content/drive/MyDrive/ENM5310/wbm_embeddings/*.npz"
))

all_ids = []
total_atoms = 0
invalid_embeddings = 0
invalid_offsets = 0

for path in files:
    with np.load(path) as d:
        emb = d["embeddings"]
        ids = d["ids"]
        counts = d["atom_counts"]
        offsets = d["offsets"]

        all_ids.extend(ids.tolist())
        total_atoms += len(emb)

        invalid_embeddings += int(not np.isfinite(emb).all())
        invalid_offsets += int(
            len(offsets) != len(ids) + 1
            or offsets[-1] != len(emb)
            or not np.array_equal(np.diff(offsets), counts)
        )

print("Structures:", len(all_ids))
print("Unique IDs:", len(set(all_ids)))
print("Total atoms:", total_atoms)
print("Embedding dimension:", emb.shape[-1])
print("Invalid embeddings:", invalid_embeddings)
print("Invalid offsets:", invalid_offsets)
print("Expected:", len(candidate_pool))


# In[ ]:


print("MP target columns:")
print(mp_energies.columns.tolist())

print("\nMP energy above hull:")
print(mp_energies["energy_above_hull"].describe())

print("\nMP formation energy:")
print(mp_energies["formation_energy_per_atom"].describe())

print("\nWBM target:")
print(
    oracle_table[
        "e_above_hull_mp2020_corrected_ppd_mp"
    ].describe()
)

print("\nMissing MP hull labels:",
      mp_energies["energy_above_hull"].isna().sum())

print("Missing WBM oracle labels:",
      oracle_table[
          "e_above_hull_mp2020_corrected_ppd_mp"
      ].isna().sum())


# In[ ]:


import gzip
import pickle

pd_path = "/content/mp_patched_phase_diagram.pkl.gz"

with gzip.open(pd_path, "rb") as f:
    mp_pd = pickle.load(f)

print("Phase diagram type:", type(mp_pd))
print("Has get_e_above_hull:", hasattr(mp_pd, "get_e_above_hull"))
print("Has all_entries:", hasattr(mp_pd, "all_entries"))

if hasattr(mp_pd, "all_entries"):
    print("Number of entries:", len(mp_pd.all_entries))
    print("Sample entry:", next(iter(mp_pd.all_entries)))


# In[ ]:


import inspect
import numpy as np

print("Method signature:")
print(inspect.signature(mp_pd.get_e_above_hull))

# Map phase diagram entries to material IDs
entry_lookup = {
    entry.data.get("material_id"): entry
    for entry in mp_pd.all_entries
    if entry.data.get("material_id") is not None
}

print("Mapped entries:", len(entry_lookup))

sample = mp_energies.sample(100, random_state=42)

csv_values = []
pd_values = []
matched_ids = []

for _, row in sample.iterrows():
    mid = row["material_id"]

    if mid not in entry_lookup:
        continue

    entry = entry_lookup[mid]

    value = mp_pd.get_e_above_hull(
        entry,
        allow_negative=True
    )

    csv_values.append(row["energy_above_hull"])
    pd_values.append(value)
    matched_ids.append(mid)

csv_values = np.asarray(csv_values)
pd_values = np.asarray(pd_values)

errors = np.abs(csv_values - pd_values)

print("\nMatched:", len(matched_ids))
print("Mean absolute difference:", errors.mean())
print("Maximum absolute difference:", errors.max())
print("Correlation:", np.corrcoef(csv_values, pd_values)[0, 1])

print("\nFirst 10 comparisons:")
for i in range(min(10, len(matched_ids))):
    print(
        matched_ids[i],
        "CSV:", round(csv_values[i], 6),
        "PD:", round(pd_values[i], 6),
        "Difference:", round(errors[i], 8)
    )


# In[ ]:


import os
import pandas as pd
import numpy as np

MP_DIR = "/content/drive/MyDrive/ENM5310/mp_embeddings"

mp_hull_labels = mp_energies[
    ["material_id", "energy_above_hull"]
].copy()

mp_hull_labels = mp_hull_labels.rename(
    columns={"energy_above_hull": "target"}
)

mp_hull_labels.to_csv(
    f"{MP_DIR}/mp_hull_labels.csv",
    index=False
)

print("Saved:", len(mp_hull_labels))
print("Unique IDs:", mp_hull_labels["material_id"].nunique())
print("Target:", mp_hull_labels["target"].describe())


# In[ ]:


import glob
import numpy as np
import os

MP_DIR = "/content/drive/MyDrive/ENM5310/mp_embeddings"
WBM_DIR = "/content/drive/MyDrive/ENM5310/wbm_embeddings"

def collect_atom_counts(directory):
    counts = []

    for path in sorted(glob.glob(f"{directory}/*.npz")):
        with np.load(path) as data:
            counts.extend(data["atom_counts"].tolist())

    return np.asarray(counts)

mp_counts = collect_atom_counts(MP_DIR)
wbm_counts = collect_atom_counts(WBM_DIR)

for name, counts in [("MP", mp_counts), ("WBM", wbm_counts)]:
    print(f"\n{name}")
    print("Structures:", len(counts))
    print("Mean atoms:", round(counts.mean(), 2))
    print("Median atoms:", np.median(counts))
    print("90th percentile:", np.percentile(counts, 90))
    print("95th percentile:", np.percentile(counts, 95))
    print("99th percentile:", np.percentile(counts, 99))
    print("Maximum atoms:", counts.max())

print("\nMP label file exists:",
      os.path.exists(f"{MP_DIR}/mp_hull_labels.csv"))


# In[ ]:


import os
import glob
import numpy as np
import pandas as pd

MP_DIR = "/content/drive/MyDrive/ENM5310/mp_embeddings"
PREP_DIR = "/content/mp_prepared"

os.makedirs(PREP_DIR, exist_ok=True)

files = sorted(glob.glob(f"{MP_DIR}/mp_embeddings_*.npz"))

# Build metadata
all_ids = []
all_counts = []
total_atoms = 0

for path in files:
    with np.load(path) as d:
        all_ids.extend(d["ids"].tolist())
        all_counts.extend(d["atom_counts"].tolist())
        total_atoms += len(d["embeddings"])

all_ids = np.asarray(all_ids)
all_counts = np.asarray(all_counts, dtype=np.int32)

assert len(all_ids) == 154718
assert len(set(all_ids)) == len(all_ids)

# Map verified hull labels by material ID
label_lookup = mp_hull_labels.set_index("material_id")["target"]

targets = label_lookup.reindex(all_ids)

assert targets.notna().all()

targets = targets.to_numpy(dtype=np.float32)

# Global atom offsets
offsets = np.concatenate([
    np.array([0], dtype=np.int64),
    np.cumsum(all_counts, dtype=np.int64)
])

assert offsets[-1] == total_atoms

# Create memory-mapped embedding array
embedding_path = f"{PREP_DIR}/mp_embeddings.npy"

X = np.lib.format.open_memmap(
    embedding_path,
    mode="w+",
    dtype=np.float32,
    shape=(total_atoms, 128)
)

cursor = 0

for i, path in enumerate(files):
    with np.load(path) as d:
        emb = d["embeddings"]
        X[cursor:cursor + len(emb)] = emb
        cursor += len(emb)

    if (i + 1) % 10 == 0:
        print(f"Processed {i+1}/{len(files)} shards")

X.flush()

# Random structure-level split
rng = np.random.default_rng(42)
indices = rng.permutation(len(all_ids))

n_train = int(0.8 * len(indices))
n_val = int(0.1 * len(indices))

train_idx = indices[:n_train]
val_idx = indices[n_train:n_train+n_val]
test_idx = indices[n_train+n_val:]

# Save metadata
np.save(f"{PREP_DIR}/offsets.npy", offsets)
np.save(f"{PREP_DIR}/targets.npy", targets)
np.save(f"{PREP_DIR}/ids.npy", all_ids)

np.savez(
    f"{PREP_DIR}/splits.npz",
    train=train_idx,
    val=val_idx,
    test=test_idx
)

print("\nMP DATASET READY")
print("Embedding matrix:", X.shape)
print("Embedding size (GB):", round(X.nbytes / 1e9, 2))
print("Train:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))
print("Target mean:", targets.mean())
print("Target std:", targets.std())


# In[ ]:


import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

PREP_DIR = "/content/mp_prepared"

class MaterialsDataset(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices)

        self.X = np.load(
            f"{PREP_DIR}/mp_embeddings.npy",
            mmap_mode="r"
        )
        self.offsets = np.load(f"{PREP_DIR}/offsets.npy")
        self.targets = np.load(f"{PREP_DIR}/targets.npy")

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


# Length-based collate function
def collate_materials(batch):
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


splits = np.load(f"{PREP_DIR}/splits.npz")

train_dataset = MaterialsDataset(splits["train"])
val_dataset = MaterialsDataset(splits["val"])
test_dataset = MaterialsDataset(splits["test"])

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    collate_fn=collate_materials,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    collate_fn=collate_materials,
    num_workers=0
)

# Verify one batch
X_batch, mask_batch, y_batch = next(iter(train_loader))

print("Embeddings:", X_batch.shape)
print("Mask:", mask_batch.shape)
print("Targets:", y_batch.shape)
print("Valid atoms:", mask_batch.sum().item())
print("GPU available:", torch.cuda.is_available())


# In[ ]:


import torch
import torch.nn as nn

class MeanPoolMLP(nn.Module):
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


class AtomTransformer(nn.Module):
    def __init__(
        self,
        input_dim=128,
        d_model=128,
        n_heads=4,
        n_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )

        self.regression_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)

        # True indicates padding for TransformerEncoder
        x = self.encoder(
            x,
            src_key_padding_mask=~mask
        )

        # Masked mean pooling
        mask_float = mask.unsqueeze(-1).float()

        pooled = (x * mask_float).sum(dim=1)
        pooled = pooled / mask_float.sum(dim=1).clamp(min=1)

        return self.regression_head(pooled).squeeze(-1)


# Initialize models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mlp_model = MeanPoolMLP().to(device)
transformer_model = AtomTransformer().to(device)

# Test forward pass
X_batch, mask_batch, y_batch = next(iter(train_loader))

X_batch = X_batch.to(device)
mask_batch = mask_batch.to(device)

with torch.no_grad():
    mlp_output = mlp_model(X_batch, mask_batch)
    transformer_output = transformer_model(X_batch, mask_batch)

print("MLP output:", mlp_output.shape)
print("Transformer output:", transformer_output.shape)

print("MLP parameters:",
      sum(p.numel() for p in mlp_model.parameters()))

print("Transformer parameters:",
      sum(p.numel() for p in transformer_model.parameters()))

print("Device:", device)


# In[ ]:


import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Target normalization: training set only
y_train = train_dataset.targets[train_dataset.indices]
target_mean = float(y_train.mean())
target_std = float(y_train.std())

print(f"Target mean: {target_mean:.5f}")
print(f"Target std:  {target_std:.5f}")

def train_model(model, train_loader, val_loader, epochs=50, patience=7):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-4
    )
    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    best_state = None
    patience_counter = 0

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

        val_mae = mean_absolute_error(
            val_targets, val_predictions
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0:
            print(
                f"Epoch {epoch:02d} | "
                f"Train loss: {np.mean(train_losses):.4f} | "
                f"Val MAE: {val_mae:.5f} eV/atom"
            )

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model


def evaluate_model(model, loader):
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

    return {
        "MAE": mean_absolute_error(targets, predictions),
        "RMSE": np.sqrt(mean_squared_error(targets, predictions)),
        "R2": r2_score(targets, predictions)
    }


print("Training MLP...")
mlp_model = train_model(mlp_model, train_loader, val_loader)

print("\nTraining Transformer...")
transformer_model = train_model(
    transformer_model, train_loader, val_loader
)

print("\nTest results")
print("MLP:", evaluate_model(mlp_model, test_loader))
print("Transformer:", evaluate_model(transformer_model, test_loader))


# In[ ]:


test_dataset = MaterialsDataset(splits["test"])

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    collate_fn=collate_materials,
    num_workers=0
)

print("MLP:", evaluate_model(mlp_model, test_loader))
print("Transformer:", evaluate_model(transformer_model, test_loader))


# In[ ]:


import os
import numpy as np
import torch
from pymatgen.core import Composition
from sklearn.model_selection import GroupShuffleSplit

PREP_DIR = "/content/mp_prepared"
SAVE_DIR = "/content/drive/MyDrive/ENM5310"

os.makedirs(SAVE_DIR, exist_ok=True)

# Save current random-split models
torch.save({
    "model_state_dict": mlp_model.state_dict(),
    "target_mean": target_mean,
    "target_std": target_std
}, f"{SAVE_DIR}/mlp_random_split.pt")

torch.save({
    "model_state_dict": transformer_model.state_dict(),
    "target_mean": target_mean,
    "target_std": target_std,
    "config": {"d_model": 128, "n_heads": 4, "n_layers": 2}
}, f"{SAVE_DIR}/transformer_random_split.pt")

# Build chemical-system groups
ids = np.load(f"{PREP_DIR}/ids.npy").astype(str)

formula_map = (
    mp_energies.assign(material_id=mp_energies.material_id.astype(str))
    .set_index("material_id")["formula"]
)

formulas = formula_map.loc[ids].values

groups = np.array([
    Composition(formula).chemical_system
    for formula in formulas
])

assert len(groups) == len(ids)
assert len(np.unique(groups)) > 1

# 80/10/10 split by chemical system
all_indices = np.arange(len(ids))

split1 = GroupShuffleSplit(
    n_splits=1, test_size=0.20, random_state=42
)
trainval_idx, test_idx = next(
    split1.split(all_indices, groups=groups)
)

split2 = GroupShuffleSplit(
    n_splits=1, test_size=0.125, random_state=43
)
train_rel, val_rel = next(
    split2.split(
        trainval_idx,
        groups=groups[trainval_idx]
    )
)

train_idx = trainval_idx[train_rel]
val_idx = trainval_idx[val_rel]

# Verify no chemical-system overlap
train_systems = set(groups[train_idx])
val_systems = set(groups[val_idx])
test_systems = set(groups[test_idx])

assert not train_systems & val_systems
assert not train_systems & test_systems
assert not val_systems & test_systems

np.savez(
    f"{PREP_DIR}/chemical_splits.npz",
    train=train_idx,
    val=val_idx,
    test=test_idx
)
np.savez(
    f"{SAVE_DIR}/chemical_splits.npz",
    train=train_idx,
    val=val_idx,
    test=test_idx
)

print("CHECKPOINTS SAVED")
print("Chemical-system split created")
print(f"Train: {len(train_idx):,} structures | {len(train_systems):,} systems")
print(f"Val:   {len(val_idx):,} structures | {len(val_systems):,} systems")
print(f"Test:  {len(test_idx):,} structures | {len(test_systems):,} systems")
print("System overlap: 0")


# In[ ]:


# Diagnose formula alignment
print("Missing formulas:", pd.isna(formulas).sum())
print("Total IDs:", len(ids))
print("Sample missing IDs:", ids[pd.isna(formulas)][:10])

print("MP energy IDs:", mp_energies["material_id"].head().tolist())
print("Prepared IDs:", ids[:5])

# Check ID overlap
energy_ids = set(mp_energies["material_id"].astype(str))
prepared_ids = set(ids.astype(str))

print("Prepared IDs absent from MP energy table:",
      len(prepared_ids - energy_ids))


# In[ ]:


# Keep only structures with valid formulas
valid_mask = pd.notna(formulas)

valid_idx = np.where(valid_mask)[0]
valid_groups = np.array([
    Composition(formula).chemical_system
    for formula in formulas[valid_mask]
])

from sklearn.model_selection import GroupShuffleSplit

# Assign each unique chemical system to exactly one split
unique_groups = np.unique(valid_groups)

split1 = GroupShuffleSplit(
    n_splits=1, test_size=0.20, random_state=42
)

trainval_g, test_g = next(
    split1.split(unique_groups, groups=unique_groups)
)

trainval_systems = unique_groups[trainval_g]
test_systems = unique_groups[test_g]

split2 = GroupShuffleSplit(
    n_splits=1, test_size=0.125, random_state=43
)

train_g, val_g = next(
    split2.split(trainval_systems, groups=trainval_systems)
)

train_systems = set(trainval_systems[train_g])
val_systems = set(trainval_systems[val_g])
test_systems = set(test_systems)

# Map systems back to structure indices
train_idx = valid_idx[np.isin(valid_groups, list(train_systems))]
val_idx = valid_idx[np.isin(valid_groups, list(val_systems))]
test_idx = valid_idx[np.isin(valid_groups, list(test_systems))]

assert not (train_systems & val_systems)
assert not (train_systems & test_systems)
assert not (val_systems & test_systems)

np.savez(
    f"{PREP_DIR}/chemical_splits.npz",
    train=train_idx, val=val_idx, test=test_idx
)

np.savez(
    f"{SAVE_DIR}/chemical_splits.npz",
    train=train_idx, val=val_idx, test=test_idx
)

print("Train:", len(train_idx), "structures,", len(train_systems), "systems")
print("Validation:", len(val_idx), "structures,", len(val_systems), "systems")
print("Test:", len(test_idx), "structures,", len(test_systems), "systems")
print("Excluded:", len(ids) - len(valid_idx))
print("Chemical-system overlap: 0")


# In[ ]:


y_chem_train = chem_train_dataset.targets[chem_train_dataset.indices]
target_mean = float(y_chem_train.mean())
target_std = float(y_chem_train.std())
print(target_mean, target_std)


# In[ ]:


# Create datasets using chemical-system split
chemical_splits = np.load(f"{PREP_DIR}/chemical_splits.npz")

chem_train_dataset = MaterialsDataset(chemical_splits["train"])
chem_val_dataset = MaterialsDataset(chemical_splits["val"])
chem_test_dataset = MaterialsDataset(chemical_splits["test"])

chem_train_loader = DataLoader(
    chem_train_dataset, batch_size=64, shuffle=True,
    collate_fn=collate_materials, num_workers=0
)

chem_val_loader = DataLoader(
    chem_val_dataset, batch_size=64, shuffle=False,
    collate_fn=collate_materials, num_workers=0
)

chem_test_loader = DataLoader(
    chem_test_dataset, batch_size=64, shuffle=False,
    collate_fn=collate_materials, num_workers=0
)

# Train a fresh Transformer
torch.manual_seed(42)
chem_transformer = AtomTransformer().to(device)

chem_transformer = train_model(
    chem_transformer,
    chem_train_loader,
    chem_val_loader,
    epochs=50,
    patience=7
)

print("\nChemical-system test performance:")
print(evaluate_model(chem_transformer, chem_test_loader))

# Save checkpoint
torch.save({
    "model_state_dict": chem_transformer.state_dict(),
    "target_mean": target_mean,
    "target_std": target_std,
    "config": {"d_model": 128, "n_heads": 4, "n_layers": 2}
}, f"{SAVE_DIR}/transformer_chemical_split.pt")


# In[ ]:


import os
import glob
import numpy as np
import pandas as pd
import torch

WBM_DIR = "/content/drive/MyDrive/ENM5310/wbm_embeddings"
CHECKPOINT = "/content/drive/MyDrive/ENM5310/transformer_chemical_split.pt"
OUTPUT = "/content/drive/MyDrive/ENM5310/wbm_predictions.csv"

# Load trained model and its training normalization
checkpoint = torch.load(CHECKPOINT, map_location=device)

wbm_model = AtomTransformer().to(device)
wbm_model.load_state_dict(checkpoint["model_state_dict"])
wbm_model.eval()

mean = checkpoint["target_mean"]
std = checkpoint["target_std"]

# Find embedding shards
shard_files = sorted(glob.glob(f"{WBM_DIR}/wbm_embeddings_*.npz"))
assert len(shard_files) > 0, "No WBM embedding shards found"

all_ids = []
all_predictions = []

batch_size = 64

with torch.inference_mode():
    for shard_num, path in enumerate(shard_files):
        with np.load(path) as data:
            embeddings = data["embeddings"]
            ids_shard = data["ids"]
            offsets = data["offsets"]

            n_structures = len(ids_shard)

            assert len(offsets) == n_structures + 1

            for start_idx in range(0, n_structures, batch_size):
                end_idx = min(start_idx + batch_size, n_structures)
                indices = range(start_idx, end_idx)

                sequences = [
                    embeddings[offsets[i]:offsets[i+1]]
                    for i in indices
                ]

                max_atoms = max(len(x) for x in sequences)
                x_batch = torch.zeros(
                    len(sequences), max_atoms, 128,
                    dtype=torch.float32
                )
                mask = torch.zeros(
                    len(sequences), max_atoms,
                    dtype=torch.bool
                )

                for j, seq in enumerate(sequences):
                    n_atoms = len(seq)
                    x_batch[j, :n_atoms] = torch.from_numpy(
                        np.asarray(seq, dtype=np.float32)
                    )
                    mask[j, :n_atoms] = True

                predictions = wbm_model(
                    x_batch.to(device),
                    mask.to(device)
                )

                predictions = predictions.cpu().numpy() * std + mean

                all_predictions.extend(predictions)
                all_ids.extend(ids_shard[start_idx:end_idx])

        if (shard_num + 1) % 10 == 0:
            print(
                f"Processed {shard_num + 1}/{len(shard_files)} shards | "
                f"{len(all_predictions):,} structures"
            )

# Validate and save
results = pd.DataFrame({
    "material_id": all_ids,
    "predicted_e_above_hull": all_predictions
})

assert len(results) == 215488
assert results["material_id"].nunique() == 215488
assert results["predicted_e_above_hull"].notna().all()

results.to_csv(OUTPUT, index=False)

print("\nWBM INFERENCE COMPLETE")
print("Structures:", len(results))
print("Predictions saved:", OUTPUT)
print("\nPrediction distribution (eV/atom):")
print(results["predicted_e_above_hull"].describe(
    percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
))


# In[ ]:


import copy
import torch
import os

ensemble_dir = "/content/drive/MyDrive/ENM5310/ensemble"
os.makedirs(ensemble_dir, exist_ok=True)

# Existing trained model = member 1
torch.save(
    chem_transformer.state_dict(),
    f"{ensemble_dir}/model_0.pt"
)

ensemble_models = [chem_transformer]

# Train four additional models
for seed in [123, 456, 789, 2026]:
    print(f"\nTraining ensemble member: seed={seed}")

    torch.manual_seed(seed)
    model = AtomTransformer().to(device)

    model = train_model(
        model,
        chem_train_loader,
        chem_val_loader,
        epochs=50,
        patience=7
    )

    torch.save(
        model.state_dict(),
        f"{ensemble_dir}/model_{len(ensemble_models)}.pt"
    )

    ensemble_models.append(model)

print("\nEnsemble complete:", len(ensemble_models), "models")


# # Remounting the Google Drive

# In[ ]:


from google.colab import drive
drive.mount('/content/drive')

import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("GPU:", torch.cuda.is_available())
print("Device:", device)


# # AtomTransformer Class

# In[ ]:


class AtomTransformer(nn.Module):
    def __init__(
        self,
        input_dim=128,
        d_model=128,
        n_heads=4,
        n_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )

        self.regression_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)
        x = self.encoder(x, src_key_padding_mask=~mask)

        mask_float = mask.unsqueeze(-1).float()
        pooled = (x * mask_float).sum(dim=1)
        pooled = pooled / mask_float.sum(dim=1).clamp(min=1)

        return self.regression_head(pooled).squeeze(-1)


# In[ ]:


ensemble_dir = "/content/drive/MyDrive/ENM5310/ensemble"

for i in range(5):
    path = f"{ensemble_dir}/model_{i}.pt"
    print(f"Model {i}:", os.path.exists(path))

print("Checkpoint count:", len(glob.glob(f"{ensemble_dir}/model_*.pt")))


# # ENSEMBLE INFERENCE

# In[ ]:


import os
import glob
import numpy as np
import pandas as pd
import torch

BASE = "/content/drive/MyDrive/ENM5310"
WBM_DIR = f"{BASE}/wbm_embeddings"
ENSEMBLE_DIR = f"{BASE}/ensemble"
PRED_DIR = f"{BASE}/ensemble_predictions"

os.makedirs(PRED_DIR, exist_ok=True)

# Load ensemble
ensemble_models = []

for i in range(5):
    model = AtomTransformer().to(device)
    state = torch.load(
        f"{ENSEMBLE_DIR}/model_{i}.pt",
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(state)
    model.eval()
    ensemble_models.append(model)

# Load training normalization
checkpoint = torch.load(
    f"{BASE}/transformer_chemical_split.pt",
    map_location=device,
    weights_only=True
)

mean = checkpoint["target_mean"]
std = checkpoint["target_std"]

shard_files = sorted(glob.glob(f"{WBM_DIR}/wbm_embeddings_*.npz"))

print("Models loaded:", len(ensemble_models))
print("WBM shards:", len(shard_files))

# Process shards; skip completed ones
for shard_num, path in enumerate(shard_files):
    shard_name = os.path.basename(path).replace(".npz", "_pred.npz")
    output_path = f"{PRED_DIR}/{shard_name}"

    if os.path.exists(output_path):
        print(f"Skipping completed shard {shard_num + 1}")
        continue

    with np.load(path) as data:
        embeddings = data["embeddings"]
        ids_shard = data["ids"]
        offsets = data["offsets"]

        shard_means = []
        shard_stds = []

        with torch.inference_mode():
            for start in range(0, len(ids_shard), 64):
                end = min(start + 64, len(ids_shard))

                sequences = [
                    embeddings[offsets[j]:offsets[j+1]]
                    for j in range(start, end)
                ]

                max_atoms = max(len(x) for x in sequences)

                x = torch.zeros(len(sequences), max_atoms, 128)
                mask = torch.zeros(
                    len(sequences), max_atoms, dtype=torch.bool
                )

                for j, seq in enumerate(sequences):
                    n = len(seq)
                    x[j, :n] = torch.from_numpy(
                        np.asarray(seq, dtype=np.float32)
                    )
                    mask[j, :n] = True

                x, mask = x.to(device), mask.to(device)

                predictions = []

                for model in ensemble_models:
                    pred = model(x, mask)
                    pred = pred.cpu().numpy() * std + mean
                    predictions.append(pred)

                predictions = np.stack(predictions)

                shard_means.extend(predictions.mean(axis=0))
                shard_stds.extend(predictions.std(axis=0))

        np.savez(
            output_path,
            material_id=ids_shard,
            mean=np.asarray(shard_means),
            uncertainty=np.asarray(shard_stds)
        )

    print(
        f"Saved shard {shard_num + 1}/{len(shard_files)} "
        f"({len(ids_shard):,} structures)"
    )

# Combine saved shards
prediction_files = sorted(glob.glob(f"{PRED_DIR}/*_pred.npz"))

all_ids, all_means, all_stds = [], [], []

for path in prediction_files:
    with np.load(path) as data:
        all_ids.extend(data["material_id"])
        all_means.extend(data["mean"])
        all_stds.extend(data["uncertainty"])

results = pd.DataFrame({
    "material_id": all_ids,
    "predicted_e_above_hull": all_means,
    "uncertainty": all_stds
})

assert len(results) == 215488
assert results["material_id"].nunique() == 215488
assert results.notna().all().all()

results.to_csv(
    f"{BASE}/wbm_ensemble_predictions.csv",
    index=False
)

print("\nENSEMBLE INFERENCE COMPLETE")
print(results.describe())
print("Saved:", f"{BASE}/wbm_ensemble_predictions.csv")


# In[ ]:


import os

base = "/content/drive/MyDrive/ENM5310"

for root, dirs, files in os.walk(base):
    for file in files:
        if file.endswith((".csv", ".parquet", ".npz")):
            path = os.path.join(root, file)
            print(path, f"{os.path.getsize(path)/1e6:.2f} MB")


# In[ ]:


import os

search_roots = [
    "/content",
    "/root/.cache/matbench-discovery",
    "/content/drive/MyDrive"
]

for root in search_roots:
    if not os.path.exists(root):
        continue

    print(f"\nSearching: {root}")

    for path, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in {
            ".git", "__pycache__", "node_modules"
        }]

        for file in files:
            if any(key in file.lower() for key in [
                "wbm", "hull", "summary", "candidate"
            ]):
                print(os.path.join(path, file))


# In[ ]:


import requests
import gzip
import pandas as pd
import os

url = "https://ndownloader.figshare.com/files/64706751"
local_path = "/content/wbm-summary.csv.gz"

with requests.get(url, stream=True, timeout=180) as r:
    r.raise_for_status()
    with open(local_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

size = os.path.getsize(local_path)
print("Downloaded:", round(size / 1e6, 2), "MB")

assert size > 10_000_000, f"Invalid download: {size} bytes"

with gzip.open(local_path, "rb") as f:
    print("Gzip validation:", len(f.read(100)), "bytes read")

df_wbm = pd.read_csv(local_path)

print("Shape:", df_wbm.shape)
print("Columns:", df_wbm.columns.tolist())


# # Reconstructing the oracle table and saving it google drive

# In[ ]:


import os
import pandas as pd
from google.colab import drive

drive.mount("/content/drive")

DRIVE_DIR = "/content/drive/MyDrive/ENM5310"
PRED_PATH = f"{DRIVE_DIR}/wbm_ensemble_predictions.csv"
ORACLE_PATH = f"{DRIVE_DIR}/wbm_oracle_labels.csv"

target = "e_above_hull_mp2020_corrected_ppd_mp"

# Load candidate IDs from existing ensemble predictions
predictions = pd.read_csv(PRED_PATH, usecols=["material_id"])
candidate_ids = set(predictions["material_id"].astype(str))

# Extract oracle labels for unique-prototype candidates
df_wbm["material_id"] = df_wbm["material_id"].astype(str)

oracle_table = df_wbm.loc[
    df_wbm["unique_prototype"].astype(bool),
    ["material_id", target]
].copy()

oracle_table = oracle_table.rename(columns={target: "oracle_target"})

# Validate
assert len(candidate_ids) == 215488
assert oracle_table["material_id"].nunique() == len(oracle_table)
assert set(oracle_table["material_id"]) == candidate_ids
assert oracle_table["oracle_target"].notna().all()

# Save separately from model predictions
oracle_table.to_csv(ORACLE_PATH, index=False)

# Verify persistence by reloading
saved = pd.read_csv(ORACLE_PATH)

assert len(saved) == 215488
assert saved["material_id"].nunique() == 215488
assert saved["oracle_target"].notna().all()

print("Oracle table saved and verified.")
print("Path:", ORACLE_PATH)
print("Shape:", saved.shape)
print(saved["oracle_target"].describe())


# In[ ]:


import pandas as pd
import numpy as np
import os

BASE = "/content/drive/MyDrive/ENM5310"

# Load predictions and isolated oracle labels
pred = pd.read_csv(f"{BASE}/wbm_ensemble_predictions.csv")
oracle = pd.read_csv(f"{BASE}/wbm_oracle_labels.csv")

# Validate prediction columns and candidate alignment
required = {"material_id", "predicted_e_above_hull", "uncertainty"}
assert required.issubset(pred.columns), pred.columns.tolist()
assert pred["material_id"].is_unique
assert oracle["material_id"].is_unique
assert set(pred.material_id) == set(oracle.material_id)

# Acquisition features only; oracle labels remain separate
pool = pred[[
    "material_id",
    "predicted_e_above_hull",
    "uncertainty"
]].copy()

# Common initial random seed set
rng = np.random.default_rng(42)
initial_ids = rng.choice(
    pool["material_id"].to_numpy(),
    size=200,
    replace=False
)

# Reveal oracle labels only for initially queried candidates
initial_labeled = oracle[
    oracle["material_id"].isin(initial_ids)
].copy()

remaining_pool = pool[
    ~pool["material_id"].isin(initial_ids)
].copy()

# Persist benchmark state
initial_labeled.to_csv(
    f"{BASE}/initial_labeled_seed.csv", index=False
)
remaining_pool.to_csv(
    f"{BASE}/initial_unlabeled_pool.csv", index=False
)

print("Benchmark initialized.")
print("Initial labelled:", len(initial_labeled))
print("Remaining pool:", len(remaining_pool))
print("Total query budget: 2000")
print("Acquisition rounds: 18 × 100")
print("Initial target mean:", initial_labeled.oracle_target.mean())
print("Saved benchmark state to Drive.")


# In[ ]:


import pandas as pd
import numpy as np
import os

BASE = "/content/drive/MyDrive/ENM5310"
BATCH_SIZE = 100

pool = pd.read_csv(f"{BASE}/initial_unlabeled_pool.csv")
oracle = pd.read_csv(f"{BASE}/wbm_oracle_labels.csv")

mu = pool["predicted_e_above_hull"].to_numpy()
sigma = pool["uncertainty"].to_numpy()

# Standardized hybrid acquisition score: lower is better
mu_z = (mu - mu.mean()) / (mu.std() + 1e-8)
sigma_z = (sigma - sigma.mean()) / (sigma.std() + 1e-8)
hybrid_score = mu_z - sigma_z

rng = np.random.default_rng(43)

selections = {
    "random": rng.choice(len(pool), BATCH_SIZE, replace=False),
    "greedy": np.argsort(mu)[:BATCH_SIZE],
    "uncertainty": np.argsort(-sigma)[:BATCH_SIZE],
    "hybrid": np.argsort(hybrid_score)[:BATCH_SIZE],
}

for policy, indices in selections.items():
    selected = pool.iloc[indices].copy()
    selected["round"] = 1
    selected["policy"] = policy

    # Reveal labels only after selection
    revealed = selected[["material_id"]].merge(
        oracle, on="material_id", how="left", validate="one_to_one"
    )

    assert len(revealed) == BATCH_SIZE
    assert revealed["oracle_target"].notna().all()

    selected.to_csv(
        f"{BASE}/round_01_{policy}_selected.csv", index=False
    )
    revealed.to_csv(
        f"{BASE}/round_01_{policy}_revealed.csv", index=False
    )

    print(
        f"{policy:12s} | "
        f"mean oracle hull: {revealed.oracle_target.mean():.4f} | "
        f"best: {revealed.oracle_target.min():.4f} | "
        f"below 0.1 eV/atom: {(revealed.oracle_target <= 0.1).sum()}"
    )

print("\nRound 1 selections and revealed labels saved to Drive.")


# In[ ]:


import os
from pathlib import Path

BASE = Path("/content/drive/MyDrive/ENM5310")

paths = [
    BASE / "ensemble",
    BASE / "mp_embeddings",
    BASE / "wbm_embeddings",
    Path("/content/mp_prepared"),
]

for path in paths:
    print(f"\n{path}")
    if path.exists():
        files = list(path.iterdir())
        print("Exists:", True, "| Files:", len(files))
        print("Examples:", [f.name for f in files[:5]])
    else:
        print("NOT FOUND")

print("\nRound 1 revealed files:")
for policy in ["random", "greedy", "uncertainty", "hybrid"]:
    p = BASE / f"round_01_{policy}_revealed.csv"
    print(policy, p.exists(), p.stat().st_size if p.exists() else None)


# In[ ]:


import os
import glob
import numpy as np
import pandas as pd

BASE = "/content/drive/MyDrive/ENM5310"

# Inspect one MP embedding shard
mp_files = sorted(glob.glob(f"{BASE}/mp_embeddings/*.npz"))
with np.load(mp_files[0]) as d:
    print("MP shard:", os.path.basename(mp_files[0]))
    for k in d.files:
        print(k, d[k].shape, d[k].dtype)

# Inspect required training artifacts
for name in ["mp_hull_labels.csv", "chemical_splits.npz"]:
    path = f"{BASE}/{name}"
    print(f"\n{name}: exists={os.path.exists(path)}")
    if os.path.exists(path):
        if name.endswith(".csv"):
            df = pd.read_csv(path)
            print("Shape:", df.shape)
            print("Columns:", df.columns.tolist())
            print(df.head(3))
        else:
            with np.load(path) as d:
                for k in d.files:
                    print(k, d[k].shape, d[k].dtype)

# Inspect WBM shard schema
wbm_files = sorted(glob.glob(f"{BASE}/wbm_embeddings/*.npz"))
with np.load(wbm_files[0]) as d:
    print("\nWBM shard:", os.path.basename(wbm_files[0]))
    for k in d.files:
        print(k, d[k].shape, d[k].dtype)


# In[ ]:


import glob
import os

BASE = "/content/drive/MyDrive/ENM5310"

for pattern in [
    f"{BASE}/**/*hull*",
    f"{BASE}/**/*energies*",
    f"{BASE}/**/*split*"
]:
    print(f"\n{pattern}")
    for path in glob.glob(pattern, recursive=True):
        print(path, round(os.path.getsize(path) / 1e6, 2), "MB")


# In[ ]:


import pandas as pd
import numpy as np

BASE = "/content/drive/MyDrive/ENM5310"

mp_labels = pd.read_csv(
    f"{BASE}/mp_embeddings/mp_hull_labels.csv"
)

print("Shape:", mp_labels.shape)
print("Columns:", mp_labels.columns.tolist())
print(mp_labels.head())
print("\nMissing values:\n", mp_labels.isna().sum())
print("\nTarget statistics:\n", mp_labels["target"].describe())


# In[ ]:


import os
import glob
import numpy as np
import pandas as pd

BASE = "/content/drive/MyDrive/ENM5310"
SHARD_DIR = f"{BASE}/mp_embeddings"
OUT_DIR = f"{BASE}/mp_prepared"
os.makedirs(OUT_DIR, exist_ok=True)

files = sorted(glob.glob(f"{SHARD_DIR}/mp_embeddings_*.npz"))
labels_df = pd.read_csv(f"{SHARD_DIR}/mp_hull_labels.csv")
label_map = dict(zip(
    labels_df.material_id.astype(str),
    labels_df.target.astype(np.float32)
))

# First pass: determine dataset dimensions and validate IDs
total_structures = 0
total_atoms = 0
all_ids = []

for path in files:
    with np.load(path) as d:
        ids = d["ids"].astype(str)
        assert len(ids) == len(d["atom_counts"])
        assert len(d["offsets"]) == len(ids) + 1
        assert d["offsets"][-1] == len(d["embeddings"])

        all_ids.extend(ids.tolist())
        total_structures += len(ids)
        total_atoms += len(d["embeddings"])

assert len(set(all_ids)) == total_structures
assert set(all_ids) == set(label_map)
assert total_structures == 154718

print("Validated:", total_structures, "structures")
print("Total atoms:", total_atoms)

# Allocate persistent arrays directly on Drive
X = np.lib.format.open_memmap(
    f"{OUT_DIR}/mp_embeddings.npy",
    mode="w+", dtype=np.float32,
    shape=(total_atoms, 128)
)
offsets = np.lib.format.open_memmap(
    f"{OUT_DIR}/offsets.npy",
    mode="w+", dtype=np.int64,
    shape=(total_structures + 1,)
)
targets = np.lib.format.open_memmap(
    f"{OUT_DIR}/targets.npy",
    mode="w+", dtype=np.float32,
    shape=(total_structures,)
)
ids_out = np.lib.format.open_memmap(
    f"{OUT_DIR}/ids.npy",
    mode="w+", dtype="<U10",
    shape=(total_structures,)
)

# Second pass: reconstruct in original shard order
s = 0
a = 0
offsets[0] = 0

for i, path in enumerate(files):
    with np.load(path) as d:
        n = len(d["ids"])
        m = len(d["embeddings"])

        X[a:a+m] = d["embeddings"]
        ids_out[s:s+n] = d["ids"].astype(str)
        targets[s:s+n] = [
            label_map[mid] for mid in d["ids"].astype(str)
        ]
        offsets[s+1:s+n+1] = d["offsets"][1:] + a

        s += n
        a += m

    print(f"\rReconstructed {i+1}/{len(files)} shards", end="")

X.flush()
offsets.flush()
targets.flush()
ids_out.flush()

# Restore existing split
splits = np.load(f"{BASE}/chemical_splits.npz")
np.savez(
    f"{OUT_DIR}/chemical_splits.npz",
    train=splits["train"],
    val=splits["val"],
    test=splits["test"]
)

# Final validation
assert s == total_structures
assert a == total_atoms
assert offsets[-1] == total_atoms
assert np.isfinite(targets).all()

print("\n\nReconstruction complete.")
print("Embeddings:", X.shape)
print("Offsets:", offsets.shape)
print("Targets:", targets.shape)
print("Splits:", len(splits["train"]), len(splits["val"]), len(splits["test"]))
print("Saved to:", OUT_DIR)


# In[ ]:


import torch
from pathlib import Path

BASE = Path("/content/drive/MyDrive/ENM5310")
CHECKPOINT = BASE / "ensemble/model_0.pt"

ckpt = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

print("Checkpoint type:", type(ckpt))

if isinstance(ckpt, dict):
    print("\nTop-level keys:", list(ckpt.keys()))

    for key, value in ckpt.items():
        if isinstance(value, dict):
            print(f"\n{key}:")
            for k, v in list(value.items())[:12]:
                if torch.is_tensor(v):
                    print(f"  {k}: {tuple(v.shape)}")
                else:
                    print(f"  {k}: {v}")
        elif torch.is_tensor(value):
            print(key, tuple(value.shape))
        else:
            print(key, value)

print("\nAll ensemble checkpoints:")
for i in range(5):
    p = BASE / f"ensemble/model_{i}.pt"
    print(p.name, p.exists(), p.stat().st_size if p.exists() else None)


# In[ ]:


import numpy as np
import torch

BASE = "/content/drive/MyDrive/ENM5310"
DATA = f"{BASE}/mp_prepared"

targets = np.load(f"{DATA}/targets.npy", mmap_mode="r")
splits = np.load(f"{DATA}/chemical_splits.npz")

train_idx = splits["train"]
val_idx = splits["val"]

target_mean = float(targets[train_idx].mean())
target_std = float(targets[train_idx].std())

print("Training target mean:", target_mean)
print("Training target std:", target_std)
print("Validation target mean:", float(targets[val_idx].mean()))
print("Validation target std:", float(targets[val_idx].std()))

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# In[ ]:


import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader

BASE = "/content/drive/MyDrive/ENM5310"
DATA = f"{BASE}/mp_prepared"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_MEAN = 0.1740136593580246
TARGET_STD = 0.45373836159706116

class AtomTransformer(nn.Module):
    def __init__(self, input_dim=128, d_model=128,
                 n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.regression_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)
        x = self.encoder(x, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return self.regression_head(pooled).squeeze(-1)


class MaterialsDataset(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices)
        self.X = np.load(f"{DATA}/mp_embeddings.npy", mmap_mode="r")
        self.offsets = np.load(f"{DATA}/offsets.npy", mmap_mode="r")
        self.targets = np.load(f"{DATA}/targets.npy", mmap_mode="r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        start, end = self.offsets[i:i+2]
        x = np.array(self.X[start:end], dtype=np.float32, copy=True)
        y = (float(self.targets[i]) - TARGET_MEAN) / TARGET_STD
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


def collate_materials(batch):
    xs, ys = zip(*batch)
    max_atoms = max(x.shape[0] for x in xs)
    padded = torch.zeros(len(xs), max_atoms, 128)
    mask = torch.zeros(len(xs), max_atoms, dtype=torch.bool)

    for i, x in enumerate(xs):
        padded[i, :len(x)] = x
        mask[i, :len(x)] = True

    return padded, mask, torch.stack(ys)


# Load all five ensemble members
models = []
for i in range(5):
    model = AtomTransformer().to(device)
    state = torch.load(
        f"{BASE}/ensemble/model_{i}.pt",
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(state)
    model.eval()
    models.append(model)

print("Loaded ensemble:", len(models), "models")

# Validation check using member 0
splits = np.load(f"{DATA}/chemical_splits.npz")
val_ds = MaterialsDataset(splits["val"])
val_loader = DataLoader(
    val_ds, batch_size=64, shuffle=False,
    collate_fn=collate_materials, num_workers=0
)

preds, targets = [], []

with torch.no_grad():
    for x, mask, y in val_loader:
        p = models[0](x.to(device), mask.to(device))
        preds.extend((p.cpu().numpy() * TARGET_STD + TARGET_MEAN).tolist())
        targets.extend((y.numpy() * TARGET_STD + TARGET_MEAN).tolist())

preds = np.asarray(preds)
targets = np.asarray(targets)

print("Validation MAE:", np.mean(np.abs(preds - targets)))
print("Validation RMSE:", np.sqrt(np.mean((preds - targets)**2)))
print("Validation R2:",
      1 - np.sum((preds-targets)**2) /
      np.sum((targets-targets.mean())**2))


# In[ ]:


import glob
import numpy as np

files = sorted(glob.glob(
    "/content/drive/MyDrive/ENM5310/wbm_embeddings/*.npz"
))

max_len = 0
total_ids = 0
examples = []

for path in files:
    with np.load(path) as d:
        shard_ids = d["ids"].astype(str)
        max_len = max(max_len, max(map(len, shard_ids)))
        total_ids += len(shard_ids)

        if any(len(x) > 10 for x in shard_ids):
            examples.extend([x for x in shard_ids if len(x) > 10][:5])

print("Total IDs:", total_ids)
print("Maximum ID length:", max_len)
print("IDs longer than 10:", examples[:10])


# In[ ]:


import glob
import numpy as np
import os

BASE = "/content/drive/MyDrive/ENM5310"
files = sorted(glob.glob(f"{BASE}/wbm_embeddings/*.npz"))

ids_path = f"{BASE}/wbm_prepared/ids.npy"

# Rebuild IDs with sufficient string capacity
all_ids = []

for path in files:
    with np.load(path) as d:
        all_ids.extend(d["ids"].astype(str).tolist())

ids = np.asarray(all_ids, dtype="<U20")

assert len(ids) == 215488
assert len(np.unique(ids)) == 215488

np.save(ids_path, ids)

# Verify saved IDs
saved_ids = np.load(ids_path)
print("Saved IDs:", len(saved_ids))
print("Unique IDs:", len(np.unique(saved_ids)))
print("Maximum ID length:", max(map(len, saved_ids)))
print("Example:", saved_ids[:5])


# In[ ]:


import numpy as np
import pandas as pd

BASE = "/content/drive/MyDrive/ENM5310/wbm_prepared"

X = np.load(f"{BASE}/embeddings.npy", mmap_mode="r")
offsets = np.load(f"{BASE}/offsets.npy", mmap_mode="r")
ids = np.load(f"{BASE}/ids.npy", mmap_mode="r")

pred = pd.read_csv(
    "/content/drive/MyDrive/ENM5310/wbm_ensemble_predictions.csv",
    usecols=["material_id"]
)
oracle = pd.read_csv(
    "/content/drive/MyDrive/ENM5310/wbm_oracle_labels.csv"
)

assert X.shape == (1683439, 128)
assert offsets.shape == (215489,)
assert ids.shape == (215488,)
assert offsets[0] == 0
assert offsets[-1] == len(X)
assert np.all(np.diff(offsets) > 0)

assert set(ids) == set(pred.material_id.astype(str))
assert set(ids) == set(oracle.material_id.astype(str))

print("WBM arrays validated.")
print("Structures:", len(ids))
print("Atoms:", len(X))
print("Embedding dimension:", X.shape[1])
print("All IDs aligned.")


# In[ ]:


import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE = "/content/drive/MyDrive/ENM5310"
DATA = f"{BASE}/mp_prepared"
WBM = f"{BASE}/wbm_prepared"
OUT = f"{BASE}/active_learning/greedy/round_01"
os.makedirs(OUT, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_MEAN = 0.1740136593580246
TARGET_STD = 0.45373836159706116

# --------------------------------------------------
# Model
# --------------------------------------------------

class AtomTransformer(nn.Module):
    def __init__(self, input_dim=128, d_model=128,
                 n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.regression_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)
        x = self.encoder(x, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return self.regression_head(pooled).squeeze(-1)


# --------------------------------------------------
# Load MP and WBM arrays
# --------------------------------------------------

mp_X = np.load(f"{DATA}/mp_embeddings.npy", mmap_mode="r")
mp_offsets = np.load(f"{DATA}/offsets.npy", mmap_mode="r")
mp_targets = np.load(f"{DATA}/targets.npy", mmap_mode="r")
splits = np.load(f"{DATA}/chemical_splits.npz")

wbm_X = np.load(f"{WBM}/embeddings.npy", mmap_mode="r")
wbm_offsets = np.load(f"{WBM}/offsets.npy", mmap_mode="r")
wbm_ids = np.load(f"{WBM}/ids.npy", mmap_mode="r")

# Greedy Round 1 revealed labels
revealed = pd.read_csv(
    f"{BASE}/round_01_greedy_revealed.csv"
)

wbm_id_to_idx = {mid: i for i, mid in enumerate(wbm_ids)}
wbm_indices = np.array([
    wbm_id_to_idx[mid] for mid in revealed.material_id.astype(str)
])

wbm_targets = revealed.oracle_target.to_numpy(dtype=np.float32)

assert len(wbm_indices) == 100
assert len(np.unique(wbm_indices)) == 100

print("MP training:", len(splits["train"]))
print("WBM revealed:", len(wbm_indices))
print("Device:", device)


# --------------------------------------------------
# Dataset
# --------------------------------------------------

class CombinedDataset(Dataset):
    def __init__(self, mp_indices, wbm_indices, wbm_targets):
        self.mp_indices = np.asarray(mp_indices)
        self.wbm_indices = np.asarray(wbm_indices)
        self.wbm_targets = np.asarray(wbm_targets)

        self.n_mp = len(self.mp_indices)

    def __len__(self):
        return self.n_mp + len(self.wbm_indices)

    def __getitem__(self, idx):
        if idx < self.n_mp:
            i = self.mp_indices[idx]
            start, end = mp_offsets[i:i+2]
            x = np.array(mp_X[start:end], dtype=np.float32, copy=True)
            y = float(mp_targets[i])
        else:
            j = idx - self.n_mp
            i = self.wbm_indices[j]
            start, end = wbm_offsets[i:i+2]
            x = np.array(wbm_X[start:end], dtype=np.float32, copy=True)
            y = float(self.wbm_targets[j])

        y = (y - TARGET_MEAN) / TARGET_STD
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


def collate_materials(batch):
    xs, ys = zip(*batch)
    max_atoms = max(x.shape[0] for x in xs)

    padded = torch.zeros(len(xs), max_atoms, 128)
    mask = torch.zeros(len(xs), max_atoms, dtype=torch.bool)

    for i, x in enumerate(xs):
        padded[i, :len(x)] = x
        mask[i, :len(x)] = True

    return padded, mask, torch.stack(ys)


# --------------------------------------------------
# Validation dataset: MP only
# --------------------------------------------------

class MPValidationDataset(Dataset):
    def __init__(self, indices):
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        start, end = mp_offsets[i:i+2]
        x = np.array(mp_X[start:end], dtype=np.float32, copy=True)
        y = (float(mp_targets[i]) - TARGET_MEAN) / TARGET_STD
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


val_loader = DataLoader(
    MPValidationDataset(splits["val"]),
    batch_size=64,
    shuffle=False,
    collate_fn=collate_materials,
    num_workers=0
)

train_loader = DataLoader(
    CombinedDataset(splits["train"], wbm_indices, wbm_targets),
    batch_size=64,
    shuffle=True,
    collate_fn=collate_materials,
    num_workers=0
)


# --------------------------------------------------
# Fine-tune ensemble
# --------------------------------------------------

def evaluate(model):
    model.eval()
    errors = []

    with torch.no_grad():
        for x, mask, y in val_loader:
            x, mask = x.to(device), mask.to(device)
            pred = model(x, mask).cpu()
            errors.extend((pred - y).abs().numpy())

    return float(np.mean(errors) * TARGET_STD)


results = []

for member in range(5):
    print(f"\nTraining ensemble member {member}")

    model = AtomTransformer().to(device)

    checkpoint = torch.load(
        f"{BASE}/ensemble/model_{member}.pt",
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5,
        weight_decay=1e-4
    )

    best_mae = float("inf")
    best_state = None

    for epoch in range(5):
        model.train()
        total_loss = 0
        batches = 0

        for x, mask, y in train_loader:
            x = x.to(device)
            mask = mask.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(x, mask)
            loss = nn.functional.mse_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            batches += 1

        val_mae = evaluate(model)

        print(
            f"Epoch {epoch+1}/5 | "
            f"Train MSE: {total_loss/batches:.5f} | "
            f"MP Val MAE: {val_mae:.5f}"
        )

        if val_mae < best_mae:
            best_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    save_path = f"{OUT}/model_{member}.pt"
    torch.save(model.state_dict(), save_path)

    results.append({
        "member": member,
        "best_mp_val_mae": best_mae,
        "checkpoint": save_path
    })

    print("Saved:", save_path)

pd.DataFrame(results).to_csv(f"{OUT}/training_results.csv", index=False)

print("\nFine-tuning complete.")
print(pd.DataFrame(results))


# In[ ]:


import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE = "/content/drive/MyDrive/ENM5310"
WBM = f"{BASE}/wbm_prepared"
ROUND_DIR = f"{BASE}/active_learning/greedy/round_01"
OUT_DIR = f"{BASE}/active_learning/greedy/round_02"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------
# Model architecture
# --------------------------------------------------

class AtomTransformer(nn.Module):
    def __init__(self, input_dim=128, d_model=128,
                 n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=256, dropout=dropout,
            activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.regression_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)
        x = self.encoder(x, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return self.regression_head(pooled).squeeze(-1)


# --------------------------------------------------
# Load fine-tuned greedy ensemble
# --------------------------------------------------

models = []

for i in range(5):
    model = AtomTransformer().to(device)
    state = torch.load(
        f"{ROUND_DIR}/model_{i}.pt",
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(state)
    model.eval()
    models.append(model)

print("Loaded fine-tuned ensemble:", len(models))


# --------------------------------------------------
# Define remaining candidate pool
# --------------------------------------------------

initial_pool = pd.read_csv(f"{BASE}/initial_unlabeled_pool.csv")
round1_selected = pd.read_csv(
    f"{BASE}/round_01_greedy_selected.csv"
)

already_queried = set(round1_selected.material_id.astype(str))

pool = initial_pool[
    ~initial_pool.material_id.astype(str).isin(already_queried)
].copy().reset_index(drop=True)

assert len(pool) == 215188
assert not set(pool.material_id.astype(str)) & already_queried

# Map IDs to WBM embedding indices
wbm_ids = np.load(f"{WBM}/ids.npy", mmap_mode="r")
id_to_idx = {mid: i for i, mid in enumerate(wbm_ids)}

pool_indices = np.array([
    id_to_idx[mid] for mid in pool.material_id.astype(str)
], dtype=np.int64)

assert len(pool_indices) == len(pool)


# --------------------------------------------------
# WBM inference dataset
# --------------------------------------------------

X = np.load(f"{WBM}/embeddings.npy", mmap_mode="r")
offsets = np.load(f"{WBM}/offsets.npy", mmap_mode="r")

class WBMPredictionDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = self.indices[j]
        start, end = offsets[i:i+2]
        x = np.array(X[start:end], dtype=np.float32, copy=True)
        return torch.from_numpy(x), j


def collate_wbm(batch):
    xs, indices = zip(*batch)
    max_atoms = max(x.shape[0] for x in xs)

    padded = torch.zeros(len(xs), max_atoms, 128)
    mask = torch.zeros(len(xs), max_atoms, dtype=torch.bool)

    for i, x in enumerate(xs):
        padded[i, :len(x)] = x
        mask[i, :len(x)] = True

    return padded, mask, np.asarray(indices)


loader = DataLoader(
    WBMPredictionDataset(pool_indices),
    batch_size=128,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_wbm
)


# --------------------------------------------------
# Ensemble predictions
# --------------------------------------------------

all_predictions = np.zeros((5, len(pool)), dtype=np.float32)

with torch.inference_mode():
    for batch_num, (x, mask, indices) in enumerate(loader):
        x = x.to(device)
        mask = mask.to(device)

        for member, model in enumerate(models):
            pred = model(x, mask)
            pred = pred.cpu().numpy()
            all_predictions[member, indices] = (
                pred * 0.45373836159706116 + 0.1740136593580246
            )

        if (batch_num + 1) % 100 == 0:
            print(
                f"Processed {(batch_num+1)*128:,} / {len(pool):,}"
            )

mu = all_predictions.mean(axis=0)
sigma = all_predictions.std(axis=0)

predictions = pool[["material_id"]].copy()
predictions["predicted_e_above_hull"] = mu
predictions["uncertainty"] = sigma

predictions.to_csv(
    f"{OUT_DIR}/pool_predictions.csv", index=False
)


# --------------------------------------------------
# Greedy selection: lowest predicted hull energy
# --------------------------------------------------

selected = predictions.nsmallest(100, "predicted_e_above_hull").copy()
selected["round"] = 2
selected["policy"] = "greedy"

assert len(selected) == 100
assert not set(selected.material_id.astype(str)) & already_queried

# Reveal oracle labels only after selection
oracle = pd.read_csv(f"{BASE}/wbm_oracle_labels.csv")

revealed = selected[["material_id"]].merge(
    oracle,
    on="material_id",
    how="left",
    validate="one_to_one"
)

assert revealed.oracle_target.notna().all()

selected.to_csv(f"{OUT_DIR}/selected.csv", index=False)
revealed.to_csv(f"{OUT_DIR}/revealed.csv", index=False)

# Cumulative greedy history
initial = pd.read_csv(f"{BASE}/initial_labeled_seed.csv")
round1 = pd.read_csv(f"{BASE}/round_01_greedy_revealed.csv")

history = pd.concat([initial, round1, revealed], ignore_index=True)
history = history.drop_duplicates("material_id")

history.to_csv(f"{OUT_DIR}/cumulative_labeled.csv", index=False)

print("\nGreedy Round 2 complete.")
print("Candidates evaluated:", len(pool))
print("Selected:", len(selected))
print("Mean oracle target:", revealed.oracle_target.mean())
print("Best oracle target:", revealed.oracle_target.min())
print("Candidates <= 0.1 eV/atom:",
      (revealed.oracle_target <= 0.1).sum())
print("Cumulative labelled:", len(history))
print("Saved to:", OUT_DIR)


# In[ ]:


import os, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE = "/content/drive/MyDrive/ENM5310"
DATA = f"{BASE}/mp_prepared"
WBM = f"{BASE}/wbm_prepared"
OUT = f"{BASE}/active_learning/greedy/round_01"
os.makedirs(OUT, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = 0.1740136593580246, 0.45373836159706116

# Load all labels available after greedy Round 1
history = pd.concat([
    pd.read_csv(f"{BASE}/initial_labeled_seed.csv"),
    pd.read_csv(f"{BASE}/round_01_greedy_revealed.csv")
], ignore_index=True).drop_duplicates("material_id")

assert len(history) == 300
assert history.oracle_target.notna().all()

# Load arrays
mp_X = np.load(f"{DATA}/mp_embeddings.npy", mmap_mode="r")
mp_offsets = np.load(f"{DATA}/offsets.npy", mmap_mode="r")
mp_y = np.load(f"{DATA}/targets.npy", mmap_mode="r")
train_idx = np.load(f"{DATA}/chemical_splits.npz")["train"]
val_idx = np.load(f"{DATA}/chemical_splits.npz")["val"]

wbm_X = np.load(f"{WBM}/embeddings.npy", mmap_mode="r")
wbm_offsets = np.load(f"{WBM}/offsets.npy", mmap_mode="r")
wbm_ids = np.load(f"{WBM}/ids.npy", mmap_mode="r")
id_map = {mid: i for i, mid in enumerate(wbm_ids)}

wbm_idx = np.array([id_map[x] for x in history.material_id.astype(str)])
wbm_y = history.oracle_target.to_numpy(np.float32)

class AtomTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(128, 128)
        layer = nn.TransformerEncoderLayer(
            128, 4, 256, dropout=0.1,
            activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.regression_head = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 128),
            nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)
        x = self.encoder(x, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        return self.regression_head(
            (x*m).sum(1) / m.sum(1).clamp(min=1)
        ).squeeze(-1)

class CombinedDataset(Dataset):
    def __init__(self, mp_indices, wbm_indices, wbm_targets):
        self.mp_indices = mp_indices
        self.wbm_indices = wbm_indices
        self.wbm_targets = wbm_targets

    def __len__(self):
        return len(self.mp_indices) + len(self.wbm_indices)

    def __getitem__(self, j):
        if j < len(self.mp_indices):
            i = self.mp_indices[j]
            start, end = mp_offsets[i:i+2]
            x = np.array(mp_X[start:end], dtype=np.float32, copy=True)
            y = float(mp_y[i])
        else:
            j -= len(self.mp_indices)
            i = self.wbm_indices[j]
            start, end = wbm_offsets[i:i+2]
            x = np.array(wbm_X[start:end], dtype=np.float32, copy=True)
            y = float(self.wbm_targets[j])

        return torch.from_numpy(x), torch.tensor(
            (y-MEAN)/STD, dtype=torch.float32
        )

def collate(batch):
    xs, ys = zip(*batch)
    n, max_atoms = len(xs), max(x.shape[0] for x in xs)
    x = torch.zeros(n, max_atoms, 128)
    mask = torch.zeros(n, max_atoms, dtype=torch.bool)
    for i, item in enumerate(xs):
        x[i, :len(item)] = item
        mask[i, :len(item)] = True
    return x, mask, torch.stack(ys)

class ValDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, j):
        i = self.indices[j]
        start, end = mp_offsets[i:i+2]
        x = np.array(mp_X[start:end], dtype=np.float32, copy=True)
        y = (float(mp_y[i])-MEAN)/STD
        return torch.from_numpy(x), torch.tensor(y)

train_loader = DataLoader(
    CombinedDataset(train_idx, wbm_idx, wbm_y),
    batch_size=64, shuffle=True, collate_fn=collate
)
val_loader = DataLoader(
    ValDataset(val_idx), batch_size=64,
    shuffle=False, collate_fn=collate
)

results = []

for member in range(5):
    model = AtomTransformer().to(device)
    model.load_state_dict(torch.load(
        f"{BASE}/ensemble/model_{member}.pt",
        map_location=device, weights_only=True
    ))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-5, weight_decay=1e-4
    )
    best_mae, best_state = float("inf"), None

    print(f"\nMember {member}")

    for epoch in range(5):
        model.train()
        losses = []

        for x, mask, y in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x, mask), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        errors = []
        with torch.no_grad():
            for x, mask, y in val_loader:
                p = model(x.to(device), mask.to(device)).cpu()
                errors.extend((p-y).abs().numpy())

        val_mae = float(np.mean(errors)*STD)
        print(f"Epoch {epoch+1}/5 | Train MSE {np.mean(losses):.5f} | Val MAE {val_mae:.5f}")

        if val_mae < best_mae:
            best_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(best_state, f"{OUT}/model_{member}.pt")
    results.append({"member": member, "best_val_mae": best_mae})

pd.DataFrame(results).to_csv(f"{OUT}/training_results.csv", index=False)
print("\nCorrected Round 1 training complete.")
print(pd.DataFrame(results))


# In[ ]:


import os, numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE = "/content/drive/MyDrive/ENM5310"
W = f"{BASE}/wbm_prepared"
OUT = f"{BASE}/active_learning/greedy/round_02_corrected"
os.makedirs(OUT, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = 0.1740136593580246, 0.45373836159706116

class AtomTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(128,128)
        layer = nn.TransformerEncoderLayer(
            128,4,256,dropout=0.1,activation="gelu",batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer,2)
        self.regression_head = nn.Sequential(
            nn.LayerNorm(128),nn.Linear(128,128),
            nn.GELU(),nn.Dropout(0.1),nn.Linear(128,1)
        )
    def forward(self,x,mask):
        x=self.input_projection(x)
        x=self.encoder(x,src_key_padding_mask=~mask)
        m=mask.unsqueeze(-1).float()
        return self.regression_head((x*m).sum(1)/m.sum(1).clamp(min=1)).squeeze(-1)

models=[]
for i in range(5):
    model=AtomTransformer().to(device)
    model.load_state_dict(torch.load(
        f"{BASE}/active_learning/greedy/round_01/model_{i}.pt",
        map_location=device,weights_only=True
    ))
    model.eval()
    models.append(model)

# Remaining candidates: exclude initial 200 and greedy round 1's 100
pool=pd.read_csv(f"{BASE}/initial_unlabeled_pool.csv")
r1=pd.read_csv(f"{BASE}/round_01_greedy_selected.csv")
pool=pool[~pool.material_id.astype(str).isin(
    set(r1.material_id.astype(str))
)].reset_index(drop=True)

assert len(pool)==215188

ids=np.load(f"{W}/ids.npy",mmap_mode="r")
id_map={v:i for i,v in enumerate(ids)}
indices=np.array([id_map[v] for v in pool.material_id.astype(str)])

X=np.load(f"{W}/embeddings.npy",mmap_mode="r")
offsets=np.load(f"{W}/offsets.npy",mmap_mode="r")

class PredDataset(Dataset):
    def __len__(self): return len(indices)
    def __getitem__(self,j):
        i=indices[j]
        a,b=offsets[i:i+2]
        return torch.from_numpy(np.array(X[a:b],dtype=np.float32,copy=True)),j

def collate(batch):
    xs,js=zip(*batch)
    n=max(len(x) for x in xs)
    x=torch.zeros(len(xs),n,128)
    mask=torch.zeros(len(xs),n,dtype=torch.bool)
    for i,v in enumerate(xs):
        x[i,:len(v)]=v
        mask[i,:len(v)]=True
    return x,mask,np.array(js)

loader=DataLoader(PredDataset(),batch_size=128,collate_fn=collate)

preds=np.lib.format.open_memmap(
    f"{OUT}/ensemble_predictions.npy",mode="w+",dtype=np.float32,
    shape=(5,len(pool))
)

with torch.inference_mode():
    for batch_num,(x,mask,j) in enumerate(loader):
        x,mask=x.to(device),mask.to(device)
        for k,model in enumerate(models):
            preds[k,j]=model(x,mask).cpu().numpy()*STD+MEAN
        if (batch_num+1)%200==0:
            preds.flush()
            print(f"{(batch_num+1)*128:,}/{len(pool):,}")

preds.flush()
mu=np.asarray(preds).mean(axis=0)
sigma=np.asarray(preds).std(axis=0)

result=pool[["material_id"]].copy()
result["predicted_e_above_hull"]=mu
result["uncertainty"]=sigma

selected=result.nsmallest(100,"predicted_e_above_hull").copy()
selected["round"]=2
selected["policy"]="greedy"

# Reveal labels after selection
oracle=pd.read_csv(f"{BASE}/wbm_oracle_labels.csv")
revealed=selected[["material_id"]].merge(
    oracle,on="material_id",validate="one_to_one"
)

assert len(revealed)==100 and revealed.oracle_target.notna().all()

result.to_csv(f"{OUT}/pool_predictions.csv",index=False)
selected.to_csv(f"{OUT}/selected.csv",index=False)
revealed.to_csv(f"{OUT}/revealed.csv",index=False)

print("\nCorrected Greedy Round 2")
print("Mean oracle target:",revealed.oracle_target.mean())
print("Best:",revealed.oracle_target.min())
print("At or below 0.1:",(revealed.oracle_target<=0.1).sum())
print("Saved:",OUT)


# In[ ]:


import os, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE = "/content/drive/MyDrive/ENM5310"
DATA, WBM = f"{BASE}/mp_prepared", f"{BASE}/wbm_prepared"
OUT = f"{BASE}/active_learning/greedy/round_02"
os.makedirs(OUT, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = 0.1740136593580246, 0.45373836159706116

# All 400 revealed labels
history = pd.concat([
    pd.read_csv(f"{BASE}/initial_labeled_seed.csv"),
    pd.read_csv(f"{BASE}/round_01_greedy_revealed.csv"),
    pd.read_csv(f"{BASE}/active_learning/greedy/round_02_corrected/revealed.csv")
], ignore_index=True).drop_duplicates("material_id")

assert len(history) == 400
print("WBM labels:", len(history))

# Arrays
mpX = np.load(f"{DATA}/mp_embeddings.npy", mmap_mode="r")
mpO = np.load(f"{DATA}/offsets.npy", mmap_mode="r")
mpY = np.load(f"{DATA}/targets.npy", mmap_mode="r")
splits = np.load(f"{DATA}/chemical_splits.npz")

wbmX = np.load(f"{WBM}/embeddings.npy", mmap_mode="r")
wbmO = np.load(f"{WBM}/offsets.npy", mmap_mode="r")
wbmIDs = np.load(f"{WBM}/ids.npy", mmap_mode="r")
idmap = {v:i for i,v in enumerate(wbmIDs)}

wi = np.array([idmap[x] for x in history.material_id.astype(str)])
wy = history.oracle_target.to_numpy(np.float32)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(128,128)
        layer = nn.TransformerEncoderLayer(
            128,4,256,dropout=.1,activation="gelu",batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer,2)
        self.regression_head = nn.Sequential(
            nn.LayerNorm(128),nn.Linear(128,128),
            nn.GELU(),nn.Dropout(.1),nn.Linear(128,1)
        )
    def forward(self,x,mask):
        x=self.input_projection(x)
        x=self.encoder(x,src_key_padding_mask=~mask)
        m=mask.unsqueeze(-1).float()
        return self.regression_head((x*m).sum(1)/m.sum(1).clamp(min=1)).squeeze(-1)

class TrainDS(Dataset):
    def __len__(self): return len(splits["train"])+len(wi)
    def __getitem__(self,j):
        if j < len(splits["train"]):
            i=splits["train"][j]; a,b=mpO[i:i+2]
            x=np.array(mpX[a:b],dtype=np.float32,copy=True); y=float(mpY[i])
        else:
            k=j-len(splits["train"]); i=wi[k]; a,b=wbmO[i:i+2]
            x=np.array(wbmX[a:b],dtype=np.float32,copy=True); y=float(wy[k])
        return torch.from_numpy(x),torch.tensor((y-MEAN)/STD)

class ValDS(Dataset):
    def __len__(self): return len(splits["val"])
    def __getitem__(self,j):
        i=splits["val"][j]; a,b=mpO[i:i+2]
        x=np.array(mpX[a:b],dtype=np.float32,copy=True)
        return torch.from_numpy(x),torch.tensor((float(mpY[i])-MEAN)/STD)

def collate(batch):
    xs,ys=zip(*batch); n=max(len(x) for x in xs)
    x=torch.zeros(len(xs),n,128); mask=torch.zeros(len(xs),n,dtype=torch.bool)
    for i,v in enumerate(xs):
        x[i,:len(v)]=v; mask[i,:len(v)]=True
    return x,mask,torch.stack(ys)

train=DataLoader(TrainDS(),batch_size=64,shuffle=True,collate_fn=collate)
val=DataLoader(ValDS(),batch_size=64,shuffle=False,collate_fn=collate)

results=[]

for member in range(5):
    model=Model().to(device)
    model.load_state_dict(torch.load(
        f"{BASE}/active_learning/greedy/round_01/model_{member}.pt",
        map_location=device,weights_only=True
    ))
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=1e-4)
    best=float("inf"); best_state=None

    print(f"\nMember {member}",flush=True)

    for epoch in range(5):
        model.train(); losses=[]
        for x,m,y in train:
            x,m,y=x.to(device),m.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(model(x,m),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step(); losses.append(loss.item())

        model.eval(); errors=[]
        with torch.no_grad():
            for x,m,y in val:
                p=model(x.to(device),m.to(device)).cpu()
                errors.extend((p-y).abs().numpy())

        mae=float(np.mean(errors)*STD)
        print(f"Epoch {epoch+1}/5 | MSE {np.mean(losses):.5f} | Val MAE {mae:.5f}",flush=True)

        if mae<best:
            best=mae; best_state=copy.deepcopy(model.state_dict())

    torch.save(best_state,f"{OUT}/model_{member}.pt")
    results.append({"member":member,"best_val_mae":best})
    pd.DataFrame(results).to_csv(f"{OUT}/training_results.csv",index=False)

print("\nCOMPLETE")
print(pd.DataFrame(results))
print("Checkpoints:",OUT)


# In[ ]:


import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ============================================================
# CONFIGURATION
# ============================================================

BASE = "/content/drive/MyDrive/ENM5310"
AL_DIR = f"{BASE}/active_learning/greedy"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 32
INFERENCE_BATCH_SIZE = 32
TRAIN_STEPS = 64
TRAIN_EPOCHS = 2
LEARNING_RATE = 2e-5
ROUNDS = range(3, 19)

TARGET_MEAN = 0.1740136593580246
TARGET_STD = 0.45373836159706116

print("Device:", DEVICE)
print("Starting greedy rounds 3–18")

# ============================================================
# MODEL
# ============================================================

class AtomTransformer(nn.Module):
    def __init__(self, input_dim=128, d_model=128,
                 n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers
        )

        self.regression_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = (x * mask.unsqueeze(-1)).sum(dim=1)
        x = x / mask.sum(dim=1, keepdim=True).clamp(min=1)
        return self.regression_head(x).squeeze(-1)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading prepared arrays...")

wbm_embeddings = np.load(
    f"{BASE}/wbm_prepared/embeddings.npy", mmap_mode="r"
)
wbm_offsets = np.load(f"{BASE}/wbm_prepared/offsets.npy")
wbm_ids = np.load(f"{BASE}/wbm_prepared/ids.npy").astype(str)

mp_embeddings = np.load(
    f"{BASE}/mp_prepared/mp_embeddings.npy", mmap_mode="r"
)
mp_offsets = np.load(f"{BASE}/mp_prepared/offsets.npy")
mp_targets = np.load(f"{BASE}/mp_prepared/targets.npy")

split = np.load(f"{BASE}/chemical_splits.npz")
train_key = next(k for k in split.files if "train" in k.lower())
val_key = next(k for k in split.files if "val" in k.lower())

mp_train_indices = split[train_key].astype(np.int64)
mp_val_indices = split[val_key].astype(np.int64)

oracle = pd.read_csv(f"{BASE}/wbm_oracle_labels.csv")
oracle["material_id"] = oracle["material_id"].astype(str)
oracle_lookup = dict(zip(oracle.material_id, oracle.oracle_target))

wbm_id_to_idx = {mid: i for i, mid in enumerate(wbm_ids)}

print("WBM candidates:", len(wbm_ids))
print("MP training structures:", len(mp_train_indices))
print("MP validation structures:", len(mp_val_indices))

# ============================================================
# STRUCTURE BATCHING
# ============================================================

def get_structure(is_wbm, idx):
    if is_wbm:
        start, end = wbm_offsets[idx], wbm_offsets[idx + 1]
        return np.asarray(wbm_embeddings[start:end])
    else:
        start, end = mp_offsets[idx], mp_offsets[idx + 1]
        return np.asarray(mp_embeddings[start:end])


def make_batch(samples):
    structures = [
        get_structure(is_wbm, idx)
        for is_wbm, idx, _ in samples
    ]

    max_atoms = max(len(s) for s in structures)

    x = np.zeros(
        (len(samples), max_atoms, 128), dtype=np.float32
    )
    mask = np.zeros(
        (len(samples), max_atoms), dtype=bool
    )
    y = np.zeros(len(samples), dtype=np.float32)

    for j, (structure, sample) in enumerate(zip(structures, samples)):
        n = len(structure)
        x[j, :n] = structure
        mask[j, :n] = True
        y[j] = sample[2]

    return (
        torch.from_numpy(x).to(DEVICE),
        torch.from_numpy(mask).to(DEVICE),
        torch.from_numpy(y).to(DEVICE)
    )


# ============================================================
# LOAD EXISTING QUERY HISTORY
# ============================================================

seed = pd.read_csv(f"{BASE}/initial_labeled_seed.csv")
r1 = pd.read_csv(f"{AL_DIR}/round_01_greedy_selected.csv")
r2 = pd.read_csv(
    f"{AL_DIR}/round_02_corrected/selected.csv"
)

queried_ids = set(seed.material_id.astype(str))
queried_ids.update(r1.material_id.astype(str))
queried_ids.update(r2.material_id.astype(str))

# Checkpoint source: corrected Round 2 ensemble
current_checkpoint_dir = f"{AL_DIR}/round_02"

# ============================================================
# INFERENCE
# ============================================================

def predict_pool(pool_indices, checkpoint_dir):
    models = []

    for member in range(5):
        model = AtomTransformer().to(DEVICE)

        state = torch.load(
            f"{checkpoint_dir}/model_{member}.pt",
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state)
        model.eval()
        models.append(model)

    predictions = np.zeros(
        (5, len(pool_indices)), dtype=np.float32
    )

    for start in range(0, len(pool_indices), INFERENCE_BATCH_SIZE):
        batch_indices = pool_indices[
            start:start + INFERENCE_BATCH_SIZE
        ]

        structures = [
            get_structure(True, int(i))
            for i in batch_indices
        ]

        max_atoms = max(len(s) for s in structures)

        x = np.zeros(
            (len(structures), max_atoms, 128), dtype=np.float32
        )
        mask = np.zeros(
            (len(structures), max_atoms), dtype=bool
        )

        for j, structure in enumerate(structures):
            n = len(structure)
            x[j, :n] = structure
            mask[j, :n] = True

        x = torch.from_numpy(x).to(DEVICE)
        mask = torch.from_numpy(mask).to(DEVICE)

        with torch.inference_mode():
            for m, model in enumerate(models):
                pred = model(x, mask).cpu().numpy()
                predictions[m, start:start+len(batch_indices)] = (
                    pred * TARGET_STD + TARGET_MEAN
                )

        if start % 3200 == 0:
            print(
                f"  Inference: {start + len(batch_indices):,}"
                f" / {len(pool_indices):,}",
                end="\r"
            )

    print()
    return predictions


# ============================================================
# FINE-TUNE ENSEMBLE
# ============================================================

def finetune_ensemble(round_number, checkpoint_dir, output_dir,
                      labeled_ids):

    os.makedirs(output_dir, exist_ok=True)

    wbm_indices = np.array(
        [wbm_id_to_idx[mid] for mid in labeled_ids],
        dtype=np.int64
    )

    wbm_targets = np.array(
        [oracle_lookup[mid] for mid in labeled_ids],
        dtype=np.float32
    )

    wbm_targets = (
        wbm_targets - TARGET_MEAN
    ) / TARGET_STD

    print(f"\nFine-tuning with {len(wbm_indices)} WBM labels")

    for member in range(5):
        model = AtomTransformer().to(DEVICE)

        model.load_state_dict(
            torch.load(
                f"{checkpoint_dir}/model_{member}.pt",
                map_location=DEVICE,
                weights_only=True
            )
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=1e-4
        )

        model.train()

        for epoch in range(TRAIN_EPOCHS):
            epoch_losses = []

            for step in range(TRAIN_STEPS):

                # Balanced replay: 16 MP + 16 WBM structures
                mp_batch = np.random.choice(
                    mp_train_indices, 16, replace=False
                )

                wbm_batch = np.random.choice(
                    len(wbm_indices), 16, replace=True
                )

                samples = []

                for idx in mp_batch:
                    target = (
                        mp_targets[idx] - TARGET_MEAN
                    ) / TARGET_STD

                    samples.append((False, int(idx), float(target)))

                for j in wbm_batch:
                    samples.append((
                        True,
                        int(wbm_indices[j]),
                        float(wbm_targets[j])
                    ))

                np.random.shuffle(samples)

                x, mask, y = make_batch(samples)

                optimizer.zero_grad(set_to_none=True)

                prediction = model(x, mask)
                loss = torch.mean((prediction - y) ** 2)

                loss.backward()
                optimizer.step()

                epoch_losses.append(loss.item())

            print(
                f"Member {member} | Epoch {epoch+1}/{TRAIN_EPOCHS}"
                f" | MSE {np.mean(epoch_losses):.5f}"
            )

        torch.save(
            model.state_dict(),
            f"{output_dir}/model_{member}.pt"
        )

        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Saved ensemble:", output_dir)


# ============================================================
# RUN REMAINING ROUNDS
# ============================================================

for round_number in ROUNDS:

    round_start = time.time()

    round_dir = f"{AL_DIR}/round_{round_number:02d}"
    os.makedirs(round_dir, exist_ok=True)

    completion_marker = f"{round_dir}/complete.txt"

    if os.path.exists(completion_marker):
        print(f"\nRound {round_number}: already complete, skipping.")
        current_checkpoint_dir = round_dir
        selected_file = f"{round_dir}/selected.csv"
        previous = pd.read_csv(selected_file)
        queried_ids.update(previous.material_id.astype(str))
        continue

    print("\n" + "="*60)
    print(f"GREEDY ROUND {round_number}/18")
    print("="*60)

    # 1. Build remaining candidate pool
    pool_indices = np.array(
        [
            i for i, mid in enumerate(wbm_ids)
            if mid not in queried_ids
        ],
        dtype=np.int64
    )

    print("Remaining pool:", len(pool_indices))

    assert len(pool_indices) == 215488 - len(queried_ids)

    # 2. Predict with current ensemble
    predictions = predict_pool(
        pool_indices, current_checkpoint_dir
    )

    mean_prediction = predictions.mean(axis=0)
    uncertainty = predictions.std(axis=0)

    pool_df = pd.DataFrame({
        "material_id": wbm_ids[pool_indices],
        "predicted_e_above_hull": mean_prediction,
        "uncertainty": uncertainty
    })

    # 3. Greedy acquisition
    selected = pool_df.nsmallest(
        100, "predicted_e_above_hull"
    ).copy()

    assert len(selected) == 100
    assert not set(selected.material_id) & queried_ids

    # 4. Reveal oracle labels
    revealed = selected.merge(
        oracle, on="material_id", how="left"
    )

    assert revealed.oracle_target.notna().all()

    selected.to_csv(
        f"{round_dir}/selected.csv", index=False
    )
    revealed.to_csv(
        f"{round_dir}/revealed.csv", index=False
    )

    np.save(
        f"{round_dir}/ensemble_predictions.npy",
        predictions
    )

    # 5. Update query history
    queried_ids.update(selected.material_id.astype(str))

    print("\nSelection metrics:")
    print("Mean oracle target:", revealed.oracle_target.mean())
    print("Best oracle target:", revealed.oracle_target.min())
    print(
        "Stable candidates <= 0.1:",
        (revealed.oracle_target <= 0.1).sum()
    )
    print(
        "Mean predicted uncertainty:",
        selected.uncertainty.mean()
    )

    # 6. Fine-tune on all accumulated WBM labels
    next_checkpoint_dir = round_dir

    finetune_ensemble(
        round_number,
        current_checkpoint_dir,
        next_checkpoint_dir,
        list(queried_ids)
    )

    # 7. Mark round complete only after checkpoints are saved
    with open(completion_marker, "w") as f:
        f.write("complete")

    current_checkpoint_dir = next_checkpoint_dir

    print(
        f"\nROUND {round_number} COMPLETE"
        f" | Total queried: {len(queried_ids)}"
        f" | Elapsed: {(time.time()-round_start)/60:.1f} min"
    )

    del predictions, pool_df, selected, revealed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


print("\n" + "="*60)
print("ALL GREEDY ACQUISITION ROUNDS COMPLETE")
print("Total queried:", len(queried_ids))
print("Expected total: 2000")
print("Final checkpoints:", current_checkpoint_dir)
print("="*60)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




