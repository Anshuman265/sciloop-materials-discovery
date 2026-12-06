"""Phase 1 validation: refactored package vs stored Greedy artifacts.

Read-only. Runs on CPU. Performs no training and writes nothing under --root.

  1. Strict state-dict loading of every pretrained and Greedy checkpoint.
  2. Reproduce Greedy Round 3 pool predictions with the round_02 ensemble
     through sciloop.inference.predict_pool, and compare with
     round_03/ensemble_predictions.npy (produced on an A100 with TF32).
  3. Compare acquisition rankings from reproduced vs stored predictions.

Usage:
  python scripts/verify_refactor.py --root <copy of /workspace/ENM5310> --out results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sciloop.acquisition import select  # noqa: E402
from sciloop.config import load_config  # noqa: E402
from sciloop.data import load_wbm, read_ids  # noqa: E402
from sciloop.inference import predict_pool  # noqa: E402
from sciloop.model import AtomTransformer, load_model  # noqa: E402


def spearman(a, b):
    ra = np.empty(len(a)); ra[np.argsort(a, kind="stable")] = np.arange(len(a))
    rb = np.empty(len(b)); rb[np.argsort(b, kind="stable")] = np.arange(len(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = load_config(root=args.root)
    root = cfg.paths.root
    G = root / "active_learning" / "greedy"
    device = torch.device("cpu")
    report = {"torch": torch.__version__, "device": "cpu"}

    # 1. checkpoint compatibility ---------------------------------------------
    ref_keys = AtomTransformer().state_dict()
    dirs = [cfg.paths.pretrained] + [G / f"round_{r:02d}" for r in range(1, 19)]
    loaded = 0
    for d in dirs:
        for m in range(cfg.model.ensemble_size):
            state = torch.load(d / f"model_{m}.pt", map_location="cpu", weights_only=True)
            assert list(state) == list(ref_keys), f"key order/name mismatch in {d}"
            assert all(state[k].shape == ref_keys[k].shape for k in state), f"shape mismatch in {d}"
            AtomTransformer().load_state_dict(state, strict=True)
            loaded += 1
    report["checkpoints_loaded_strict"] = loaded
    print(f"[1] {loaded} checkpoints load strictly into sciloop.model.AtomTransformer", flush=True)

    # 2. Round 3 reproduction ------------------------------------------------------
    wbm = load_wbm(cfg.paths.wbm)
    queried = (read_ids(cfg.paths.p(cfg.paths.seed_csv))
               | read_ids(root / "round_01_greedy_revealed.csv")
               | read_ids(G / "round_02_corrected" / "revealed.csv"))
    assert len(queried) == 400
    pool_ids = [mid for mid in wbm.ids if mid not in queried]
    stored_pp = pd.read_csv(G / "round_03" / "pool_predictions.csv")
    stored = np.load(G / "round_03" / "ensemble_predictions.npy")
    report["pool_ids_identical"] = stored_pp.material_id.astype(str).tolist() == pool_ids
    print(f"[2] pool: {len(pool_ids)} IDs, identical order to stored: {report['pool_ids_identical']}", flush=True)

    models = [load_model(G / "round_02" / f"model_{m}.pt", device) for m in range(5)]
    t0 = time.time()
    preds = predict_pool(models, pool_ids, wbm=wbm,
                         target_mean=cfg.normalization.target_mean,
                         target_std=cfg.normalization.target_std,
                         batch_size=cfg.training.inference_batch_size, device=device)
    report["inference_seconds"] = round(time.time() - t0, 1)
    np.save(Path(args.out).with_suffix(".preds.npy"), preds)

    diff = np.abs(preds - stored)
    mu_r, sd_r = preds.mean(0), preds.std(0)
    mu_s, sd_s = stored.mean(0), stored.std(0)
    report["prediction_diff"] = {
        "max_abs_per_member": [float(x) for x in diff.max(1)],
        "mean_abs_per_member": [float(x) for x in diff.mean(1)],
        "p99_abs_all": float(np.percentile(diff, 99)),
        "max_abs_ensemble_mean": float(np.abs(mu_r - mu_s).max()),
        "max_abs_ensemble_std": float(np.abs(sd_r - sd_s).max()),
        "allclose_atol_1e-3": bool(np.allclose(preds, stored, atol=1e-3, rtol=0)),
        "allclose_atol_1e-4": bool(np.allclose(preds, stored, atol=1e-4, rtol=0)),
        "exactly_equal_fraction": float((preds == stored).mean()),
    }
    print("[2] diffs:", json.dumps(report["prediction_diff"], indent=1), flush=True)

    # 3. rankings ------------------------------------------------------------------
    sel = pd.read_csv(G / "round_03" / "selected.csv").material_id.astype(str).tolist()
    k = cfg.budget.acquisition_size
    ranks = {}
    for rule in ["greedy", "uncertainty", "hybrid"]:
        a = select(rule, mu_r, sd_r, k, round_number=3, seeds=cfg.seeds)
        b = select(rule, mu_s, sd_s, k, round_number=3, seeds=cfg.seeds)
        ranks[rule] = {
            "top100_identical_order": a.tolist() == b.tolist(),
            "top100_overlap": len(set(a) & set(b)),
        }
    o_r, o_s = np.argsort(mu_r, kind="stable"), np.argsort(mu_s, kind="stable")
    ranks["greedy"]["reproduced_equals_stored_selected_csv"] = [pool_ids[i] for i in o_r[:k]] == sel
    ranks["greedy"]["top1000_identical_order"] = o_r[:1000].tolist() == o_s[:1000].tolist()
    ranks["greedy"]["first_rank_disagreement"] = int(np.argmax(o_r != o_s)) if (o_r != o_s).any() else None
    ranks["greedy"]["gap_between_rank100_and_101_eV"] = float(mu_s[o_s[k]] - mu_s[o_s[k - 1]])
    ranks["spearman_mean_full_pool"] = spearman(mu_r, mu_s)
    ranks["spearman_std_full_pool"] = spearman(sd_r, sd_s)
    report["rankings"] = ranks
    print("[3] rankings:", json.dumps(ranks, indent=1), flush=True)

    Path(args.out).write_text(json.dumps(report, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
