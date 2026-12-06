"""Shared, read-only loaders for the Phase 3 analysis.

DATA_ROOT is a read-only local copy of /workspace/ENM5310 (downloaded with
`modal volume get`); analysis_manifest.json records the sha256 of every file
read. Nothing here writes outside analysis/.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS = PROJECT / "analysis"
FIG = ANALYSIS / "figures"
DATA_ROOT = Path(os.environ.get(
    "SCILOOP_DATA_ROOT", str(PROJECT / "data" / "ENM5310")))  # local copy of the Modal volume
WBM_SUMMARY = ANALYSIS / "external" / "wbm-summary.csv.gz"

POLICIES = ["greedy", "random", "uncertainty", "hybrid"]
LABEL = {"greedy": "Greedy", "random": "Random", "uncertainty": "Uncertainty", "hybrid": "Hybrid"}
# dataviz reference palette, categorical slots 1-4 in fixed order (light mode)
COLOR = {"greedy": "#257de0", "random": "#f47230", "uncertainty": "#00b894", "hybrid": "#f2a600"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
N_ROUNDS, K, N_SEED = 18, 100, 200
THRESH = 0.1
THRESHOLDS = [0.0, 0.01, 0.05, 0.1]
READ_FILES: set = set()          # every input file touched (for the manifest)


def _read_csv(p: Path, **kw) -> pd.DataFrame:
    READ_FILES.add(str(p))
    return pd.read_csv(p, **kw)


def _load_npy(p: Path) -> np.ndarray:
    READ_FILES.add(str(p))
    return np.load(p)


def _load_json(p: Path):
    READ_FILES.add(str(p))
    return json.loads(Path(p).read_text())


@lru_cache(None)
def oracle() -> pd.Series:
    d = _read_csv(DATA_ROOT / "wbm_oracle_labels.csv")
    return d.set_index(d.material_id.astype(str)).oracle_target


@lru_cache(None)
def seed_ids() -> tuple:
    return tuple(_read_csv(DATA_ROOT / "initial_labeled_seed.csv").material_id.astype(str))


@lru_cache(None)
def wbm_meta() -> pd.DataFrame:
    READ_FILES.add(str(WBM_SUMMARY))
    d = pd.read_csv(WBM_SUMMARY)
    d["material_id"] = d.material_id.astype(str)
    d = d[d.material_id.isin(set(oracle().index))].set_index("material_id")
    return d


def round_dir(policy: str, r: int) -> Path:
    base = DATA_ROOT / "active_learning" / policy
    if policy == "greedy" and r == 2:
        return base / "round_02_corrected"      # official Round 2 selection (Phase 0)
    return base / f"round_{r:02d}"


def model_dir(policy: str, r: int) -> Path:
    """Checkpoints trained at the end of round r (r=0: pretrained ensemble)."""
    if r == 0:
        return DATA_ROOT / "ensemble"
    return DATA_ROOT / "active_learning" / policy / f"round_{r:02d}"


def selected(policy: str, r: int) -> pd.DataFrame:
    """Rows as written BEFORE the reveal: id + surrogate mean/std at selection time."""
    if policy == "greedy" and r == 1:
        p = DATA_ROOT / "round_01_greedy_selected.csv"
    else:
        p = round_dir(policy, r) / "selected.csv"
    d = _read_csv(p)
    d["material_id"] = d.material_id.astype(str)
    return d[["material_id", "predicted_e_above_hull", "uncertainty"]].reset_index(drop=True)


def revealed(policy: str, r: int) -> pd.DataFrame:
    if policy == "greedy" and r == 1:
        p = DATA_ROOT / "round_01_greedy_revealed.csv"
    else:
        p = round_dir(policy, r) / "revealed.csv"
    d = _read_csv(p)
    d["material_id"] = d.material_id.astype(str)
    return d[["material_id", "oracle_target"]]


def pool_predictions(policy: str, r: int) -> pd.DataFrame:
    """Surrogate mean/std over the round-r candidate pool (ensemble of round r-1).

    Round 1 for every policy = the pretrained ensemble on initial_unlabeled_pool.csv.
    """
    if r == 1:
        p = DATA_ROOT / "initial_unlabeled_pool.csv"
    else:
        p = round_dir(policy, r) / "pool_predictions.csv"
    d = _read_csv(p)
    d["material_id"] = d.material_id.astype(str)
    return d[["material_id", "predicted_e_above_hull", "uncertainty"]]


def member_predictions(policy: str, r: int):
    """(5, n_pool) per-member predictions for round r >= 2 (None for round 1)."""
    if r == 1:
        return None
    return _load_npy(round_dir(policy, r) / "ensemble_predictions.npy")


def training_metrics(policy: str, r: int):
    if policy == "greedy" and r in (1, 2):
        p = DATA_ROOT / "active_learning" / "greedy" / f"round_{r:02d}" / "training_results.csv"
        d = _read_csv(p)
        return [{"member": int(m), "best_mp_val_mae": float(v)} for m, v in zip(d.member, d.best_val_mae)]
    return _load_json(round_dir(policy, r) / "training_metrics.json")


def setup_matplotlib():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 4, "font.family": "DejaVu Sans",
    })


def savefig(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("figure:", name)


def direct_label(ax, x, y, policy, dy=0.0):
    ax.annotate(LABEL[policy], (x, y), xytext=(4, dy), textcoords="offset points",
                color=TEXT, fontsize=8, va="center")
