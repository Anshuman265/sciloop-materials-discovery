"""Multi-seed architecture ablation on Modal (design/seed_ablation_plan.md).

    modal run modal_ablation.py::smoke                   # 3 arms, tiny subset, 1 epoch (cheap)
    modal run --detach modal_ablation.py::main --confirm # 15 runs (3 arms x 5 seeds), cost-capped
    modal run modal_ablation.py::ensemble_eval           # CPU: per-arm 5-seed ensembles

Writes only to ENM5310/ablation_arch_seeds[_smoke]/ on the volume and to
analysis/ablation_arch_seeds/ locally. Never touches campaign directories or checkpoints.
No LLM API calls.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("sciloop-ablation")
volume = modal.Volume.from_name("enm5310-project-data")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("rclone")
    .pip_install("torch", "numpy", "pandas", "scipy")
    .add_local_python_source("sciloop")
)
ROOT = "/workspace/ENM5310"
OUT = "ablation_arch_seeds"
EXPECTED_NORM = (0.1740136593580246, 0.45373836159706116)   # configs/sciloop.toml [normalization]
RUN_TIMEOUT = 3 * 3600               # seconds per run (generous; a run takes ~15 min)
GPU_CAP_SECONDS = float("inf")        # cap removed on the user's instruction (2026-12-08)
WAVE = 5                              # containers in parallel
ARMS = ("T", "M", "T0")              # must equal sciloop.ablation.ARMS / SEEDS (checked remotely)
SEEDS = (42, 123, 456, 789, 2026)
LOCAL = Path(__file__).resolve().parent / "analysis" / OUT


def _rclone_copy(sub: str):
    cfg = os.path.expanduser("~/.config/rclone")
    os.makedirs(cfg, exist_ok=True)
    with open(os.path.join(cfg, "rclone.conf"), "wb") as f:
        f.write(base64.b64decode(os.environ["RCLONE_CONFIG_B64"]))
    subprocess.run(["rclone", "copy", f"{ROOT}/{sub}", f"gdrive:ENM5310/{sub}"], check=False)


@app.function(image=image, gpu="A100-40GB", cpu=8, memory=32768, timeout=RUN_TIMEOUT,
              volumes={"/workspace": volume}, secrets=[modal.Secret.from_name("gdrive-rclone")],
              max_containers=WAVE, retries=1)
def train_run(arm: str, seed: int, smoke: bool = False):
    import numpy as np
    import torch
    from sciloop.ablation import ARMS as A, SEEDS as S, run_one
    assert (A, S) == (ARMS, SEEDS)

    volume.reload()
    sub = f"{OUT}_smoke" if smoke else OUT
    run = f"{arm}_s{seed}" + (f"_{int(time.time())}" if smoke else "")
    out_dir = Path(ROOT) / sub / run
    kw = dict(subset=(4000, 1000, 1000, 5000), epochs=1) if smoke else {}
    res = run_one(arm, seed, mp_dir=f"{ROOT}/mp_prepared", wbm_dir=f"{ROOT}/wbm_prepared",
                  pool_csv=f"{ROOT}/initial_unlabeled_pool.csv", oracle_csv=f"{ROOT}/wbm_oracle_labels.csv",
                  out_dir=out_dir, device=torch.device("cuda"), expected_norm=EXPECTED_NORM,
                  log=lambda m: print(f"[{run}] {m}", flush=True), **kw)
    volume.commit()
    if not smoke:
        _rclone_copy(f"{sub}/{run}")
    return {"run": run, "result": res,
            "mp_test_pred": np.load(out_dir / "mp_test_pred.npy").tobytes(),
            "wbm_pool_pred": np.load(out_dir / "wbm_pool_pred.npy").tobytes()}


@app.function(image=image, volumes={"/workspace": volume}, cpu=2, memory=4096, timeout=600)
def existing_runs() -> dict:
    volume.reload()
    d = Path(ROOT) / OUT
    return {p.parent.name: json.loads(p.read_text())["seconds_total"]
            for p in sorted(d.glob("*/result.json"))} if d.exists() else {}


def _save_local(r):
    import numpy as np
    d = LOCAL / r["run"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(r["result"], indent=1))
    np.save(d / "mp_test_pred.npy", np.frombuffer(r["mp_test_pred"], dtype=np.float32))
    np.save(d / "wbm_pool_pred.npy", np.frombuffer(r["wbm_pool_pred"], dtype=np.float32))


@app.local_entrypoint()
def smoke():
    for r in train_run.starmap([(a, 42, True) for a in ("T", "M", "T0")]):
        res = r["result"]
        print(r["run"], "params", res["n_params"], "| mp_test", {k: round(v, 4) for k, v in res["mp_test"].items()},
              "| wbm", {k: res["wbm_pool"][k] for k in ("n", "hits_top100", "spearman")},
              f"| {res['seconds_total']:.0f}s", res["gpu"])


@app.local_entrypoint()
def main(confirm: bool = False, only: str = ""):
    if not confirm:
        raise SystemExit("paid GPU job: re-run with --confirm")
    done = existing_runs.remote()
    todo = [(a, s) for s in SEEDS for a in ARMS if f"{a}_s{s}" not in done]
    if only:
        todo = [t for t in todo if f"{t[0]}_s{t[1]}" in only.split(",")]
    spent, longest = float(sum(done.values())), float(max(done.values(), default=0.0))
    print(f"already complete: {sorted(done)} ({spent/3600:.2f} GPU-h)\nto run ({len(todo)}): {todo}", flush=True)
    for i in range(0, len(todo), WAVE):
        wave = todo[i:i + WAVE]
        if longest == 0 and len(wave) > 1:
            raise SystemExit("no timing yet: run a single probe first (--only T_s42)")
        if spent + len(wave) * max(longest * 1.25, 60) > GPU_CAP_SECONDS:
            print(f"STOP: spent {spent/3600:.2f} GPU-h; next wave projected to exceed the "
                  f"{GPU_CAP_SECONDS/3600:.0f} h cap", flush=True)
            break
        for r in train_run.starmap(wave, return_exceptions=True):
            if isinstance(r, Exception):
                print("RUN FAILED:", repr(r), flush=True)
                spent += RUN_TIMEOUT       # count a failure pessimistically
                continue
            _save_local(r)
            res = r["result"]
            spent += res["seconds_total"]
            longest = max(longest, res["seconds_total"])
            print(f"{r['run']}: epochs {res['train']['epochs_run']} | test MAE {res['mp_test']['MAE']:.4f} | "
                  f"WBM spearman {res['wbm_pool']['spearman']:.3f} top100 {res['wbm_pool']['hits_top100']} "
                  f"| {res['seconds_total']/60:.1f} min | total {spent/3600:.2f} GPU-h", flush=True)
    print(f"done; total GPU time {spent/3600:.2f} h", flush=True)


@app.function(image=image, volumes={"/workspace": volume}, cpu=1, memory=2048, timeout=6 * 3600)
def orchestrate(skip: str = ""):
    """Same wave logic and GPU-time cap as `main`, but running on Modal so the laptop can disconnect.
    Results stay on the volume (write-once) and are backed up to Drive by each run."""
    done = existing_runs.local()
    todo = [(a, s) for s in SEEDS for a in ARMS
            if f"{a}_s{s}" not in done and f"{a}_s{s}" not in skip.split(",")]
    spent, longest = float(sum(done.values())), float(max(done.values(), default=0.0))
    print(f"already complete: {sorted(done)} ({spent/3600:.2f} GPU-h); to run ({len(todo)}): {todo}", flush=True)
    for i in range(0, len(todo), WAVE):
        wave = todo[i:i + WAVE]
        if spent + len(wave) * longest * 1.25 > GPU_CAP_SECONDS:
            print(f"STOP: spent {spent/3600:.2f} GPU-h; next wave projected to exceed the cap", flush=True)
            break
        for r in train_run.starmap(wave, return_exceptions=True):
            if isinstance(r, Exception):
                print("RUN FAILED:", repr(r), flush=True)
                spent += RUN_TIMEOUT
                continue
            res = r["result"]
            spent += res["seconds_total"]
            longest = max(longest, res["seconds_total"])
            print(f"{r['run']}: epochs {res['train']['epochs_run']} | test MAE {res['mp_test']['MAE']:.4f} | "
                  f"WBM spearman {res['wbm_pool']['spearman']:.3f} | {res['seconds_total']/60:.1f} min | "
                  f"total {spent/3600:.2f} GPU-h", flush=True)
    print(f"ORCHESTRATION DONE; total GPU time {spent/3600:.2f} h", flush=True)


@app.function(image=image, volumes={"/workspace": volume}, cpu=2, memory=4096, timeout=1800)
def fetch_results() -> list:
    """Return every completed run (result + predictions) so the laptop can save local copies later."""
    import numpy as np
    volume.reload()
    out = []
    for f in sorted((Path(ROOT) / OUT).glob("*/result.json")):
        d = f.parent
        out.append({"run": d.name, "result": json.loads(f.read_text()),
                    "mp_test_pred": np.load(d / "mp_test_pred.npy").tobytes(),
                    "wbm_pool_pred": np.load(d / "wbm_pool_pred.npy").tobytes()})
    return out


@app.local_entrypoint()
def pull():
    rs = fetch_results.remote()
    for r in rs:
        _save_local(r)
    print(f"saved {len(rs)} runs to {LOCAL}")


@app.local_entrypoint()
def launch_detached(confirm: bool = False, skip: str = ""):
    if not confirm:
        raise SystemExit("paid GPU job: re-run with --confirm")
    orchestrate.remote(skip)


@app.function(image=image, volumes={"/workspace": volume}, cpu=4, memory=8192, timeout=1800)
def _ensemble_eval():
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    from sciloop.ablation import wbm_metrics

    volume.reload()
    pool = pd.read_csv(f"{ROOT}/initial_unlabeled_pool.csv", dtype={"material_id": str}).material_id
    oracle = pd.read_csv(f"{ROOT}/wbm_oracle_labels.csv", dtype={"material_id": str}) \
        .drop_duplicates("material_id").set_index("material_id").oracle_target
    y = oracle.loc[pool].to_numpy(np.float64)
    mp = np.load(f"{ROOT}/mp_prepared/targets.npy")
    te = np.load(f"{ROOT}/mp_prepared/chemical_splits.npz")["test"]
    y_mp = np.asarray(mp)[te].astype(np.float64)
    out = {}
    for arm in ARMS:
        P = np.stack([np.load(f"{ROOT}/{OUT}/{arm}_s{s}/wbm_pool_pred.npy") for s in SEEDS]).astype(np.float64)
        Q = np.stack([np.load(f"{ROOT}/{OUT}/{arm}_s{s}/mp_test_pred.npy") for s in SEEDS]).astype(np.float64)
        mu, sd = P.mean(0), P.std(0, ddof=0)
        m = wbm_metrics(mu, y)
        err = np.abs(mu - y)
        m["coverage_2sigma"] = float((err <= 2 * sd).mean())
        m["spearman_sigma_abs_err"] = float(spearmanr(sd, err).statistic)
        m["sigma_mean"] = float(sd.mean())
        qmu, qsd = Q.mean(0), Q.std(0)
        qerr = np.abs(qmu - y_mp)
        out[arm] = {"wbm_pool": m, "mp_test": {"MAE": float(qerr.mean()),
                    "RMSE": float(np.sqrt(np.mean((qmu - y_mp) ** 2))),
                    "coverage_2sigma": float((qerr <= 2 * qsd).mean()),
                    "spearman_sigma_abs_err": float(spearmanr(qsd, qerr).statistic)}}
        # pairwise top-100 overlap across seeds (selection stability)
        tops = [set(np.argsort(p, kind="stable")[:100]) for p in P]
        out[arm]["top100_overlap_mean"] = float(np.mean([len(a & b) / 100 for i, a in enumerate(tops)
                                                        for b in tops[i + 1:]]))
    out["_wbm_pool"] = {"n": int(len(y)), "base_rate": float((y <= 0.1).mean())}
    return out


@app.local_entrypoint()
def ensemble_eval():
    res = _ensemble_eval.remote()
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "ensemble_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
