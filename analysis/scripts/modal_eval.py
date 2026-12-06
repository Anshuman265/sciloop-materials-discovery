"""CPU-only, read-only evaluation of saved checkpoints on held-out data (Modal).

For every ensemble (pretrained + each policy's 18 rounds = 73 ensembles) and
each of its 5 members, predict:
  * MP chemical-split TEST set (never used for training or checkpoint selection)
  * MP chemical-split VAL set (used for checkpoint selection -> optimistic)
  * a fixed WBM hold-out set: 20,000 materials never queried by any policy

No GPU, no training, no writes to the volume. Results are returned and saved
locally to analysis/data/heldout_predictions.npz.

    modal run analysis/scripts/modal_eval.py
"""
import json
import os
import sys
from pathlib import Path

import modal

_here = Path(__file__).resolve()
if len(_here.parents) > 2 and (_here.parents[2] / "modal_sciloop.py").exists():
    sys.path.insert(0, str(_here.parents[2]))          # local client: project root
from modal_sciloop import image as _prod_image, volume  # noqa: E402  (same image as production)

image = _prod_image.add_local_python_source("modal_sciloop")   # make the import resolvable in-container

app = modal.App("sciloop-analysis")
ROOT = "/workspace/ENM5310"


@app.function(image=image, volumes={"/workspace": volume}, cpu=4, memory=16384, timeout=3600)
def evaluate(job: dict) -> dict:
    import numpy as np
    import torch
    from sciloop.data import WBMData, load_mp, load_wbm
    from sciloop.inference import predict_pool
    from sciloop.model import load_model

    torch.set_num_threads(4)
    mp = load_mp(f"{ROOT}/mp_prepared")
    split = np.load(f"{ROOT}/mp_prepared/chemical_splits.npz")
    test_key = [k for k in split.files if "test" in k.lower()][0]
    test_idx = np.asarray(split[test_key]).astype(np.int64)
    if test_idx.dtype == bool:
        test_idx = np.flatnonzero(test_idx)
    wbm = load_wbm(f"{ROOT}/wbm_prepared")

    def as_set(emb, offsets, idx):
        ids = np.array([str(i) for i in idx])
        return WBMData(emb, offsets, ids, {s: int(i) for s, i in zip(ids, idx)})

    mp_set = as_set(mp.embeddings, mp.offsets, np.concatenate([test_idx, mp.val_idx]))
    mp_ids = list(mp_set.ids)
    out = {"job": job}
    models = [load_model(f"{job['dir']}/model_{m}.pt", torch.device("cpu")) for m in range(5)]
    kw = dict(target_mean=0.1740136593580246, target_std=0.45373836159706116,
              batch_size=512, device=torch.device("cpu"), verbose=False)
    p_mp = predict_pool(models, mp_ids, wbm=mp_set, **kw)
    p_wbm = predict_pool(models, job["wbm_holdout"], wbm=wbm, **kw)
    out["mp_test"] = p_mp[:, :len(test_idx)].tolist()
    out["mp_val"] = p_mp[:, len(test_idx):].tolist()
    out["wbm_holdout"] = p_wbm.tolist()
    if job.get("first"):
        out["mp_test_idx"] = test_idx.tolist()
        out["mp_val_idx"] = mp.val_idx.tolist()
        out["mp_test_target"] = mp.targets[test_idx].tolist()
        out["mp_val_target"] = mp.targets[mp.val_idx].tolist()
    return out


@app.local_entrypoint()
def main(n_jobs: int = 0):
    import numpy as np
    import pandas as pd

    proj = Path(__file__).resolve().parents[2]
    traj = pd.read_csv(proj / "analysis" / "trajectories.csv")
    data_root = Path(os.environ.get("SCILOOP_DATA_ROOT", str(proj / "data" / "ENM5310")))
    oracle = pd.read_csv(data_root / "wbm_oracle_labels.csv")
    seed = set(pd.read_csv(data_root / "initial_labeled_seed.csv").material_id)
    never = sorted(set(oracle.material_id) - seed - set(traj.material_id))
    rng = np.random.default_rng(20261203)
    holdout = sorted(rng.choice(never, 20000, replace=False).tolist())

    jobs = [{"policy": "pretrained", "round": 0, "dir": f"{ROOT}/ensemble", "first": True}]
    for pol in ["greedy", "random", "uncertainty", "hybrid"]:
        for r in range(1, 19):
            jobs.append({"policy": pol, "round": r, "dir": f"{ROOT}/active_learning/{pol}/round_{r:02d}"})
    if n_jobs:
        jobs = jobs[:n_jobs]          # quick test; does not write the npz
    for j in jobs:
        j["wbm_holdout"] = holdout
    print(f"{len(jobs)} ensembles; WBM hold-out {len(holdout)} (never queried by any policy)")
    res = list(evaluate.map(jobs, order_outputs=True))
    if n_jobs:
        x = res[0]
        print("test ok:", x["job"]["policy"], len(x["mp_test"][0]), len(x["mp_val"][0]), len(x["wbm_holdout"][0]))
        return
    first = res[0]
    keys = [f"{x['job']['policy']}_r{x['job']['round']:02d}" for x in res]
    out = proj / "analysis" / "data"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "heldout_predictions.npz",
        keys=np.array(keys),
        mp_test=np.array([x["mp_test"] for x in res], dtype=np.float32),
        mp_val=np.array([x["mp_val"] for x in res], dtype=np.float32),
        wbm_holdout=np.array([x["wbm_holdout"] for x in res], dtype=np.float32),
        mp_test_idx=np.array(first["mp_test_idx"]), mp_val_idx=np.array(first["mp_val_idx"]),
        mp_test_target=np.array(first["mp_test_target"], dtype=np.float32),
        mp_val_target=np.array(first["mp_val_target"], dtype=np.float32),
        wbm_holdout_ids=np.array(holdout),
    )
    (out / "heldout_jobs.json").write_text(json.dumps(
        [{k: v for k, v in j.items() if k != "wbm_holdout"} for j in jobs], indent=1))
    print("saved", out / "heldout_predictions.npz")
