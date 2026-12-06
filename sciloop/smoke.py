"""Isolated smoke test of the production pipeline on Modal (Phase 2).

Everything is written under a scratch namespace:
    <root>/_smoke/<run_id>/                 (volume)
    <drive_remote>/_smoke/<run_id>/          (Google Drive)
Official files (ensemble/, active_learning/greedy/, root CSVs, prepared
arrays) are only read.

Stages (run in order, each in its own container call if desired):
  env       software / hardware report
  parity    GPU reproduction of stored Greedy outputs (read-only):
              * Round 3 pool predictions from round_02 models
              * Round 3 member 0 retraining vs stored round_03/model_0.pt
  setup     build the miniature scratch root (subset of real WBM candidates,
            real labels, real pretrained ensemble predictions)
  crash     run the experiment; raise a simulated interruption mid-Round 2
  resume    rerun the same experiment in a new container; must resume
  run       plain run (used for the hard-kill test: detached + modal app stop)
  verify    checkpoint save/reload checks and Drive backup checks
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .acquisition import select
from .config import DEFAULT_CONFIG, load_config
from .data import WBMData, load_mp, load_oracle_lookup, load_wbm, read_ids
from .inference import predict_pool
from .loop import ExperimentRunner
from .model import configure_backend, load_model
from .storage import BackupError, backup_dir
from .training import train_member

# Miniature budget (production: 200 / 100 / 18, 5 epochs)
N_CANDIDATES = 2048
N_SEED = 20
K = 10
N_ROUNDS = 2
EPOCHS = 1
CRASH_AT = (2, 2)            # (round, member): members 0 and 1 of Round 2 finish first

GREEDY_ENV = {"torch": "2.15.0+cu132", "cuda": "13.2", "gpu": "NVIDIA A100-SXM4-40GB", "python": "3.12"}
# Modal may serve an A100-40GB request on the 80GB part; Phase 2 showed both reproduce
# stored Greedy inference bitwise (215,088 x 5 predictions), so both are accepted.
ACCEPTED_GPUS = ("NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-80GB")


class SimulatedInterruption(RuntimeError):
    pass


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)
    print(f"wrote {path}", flush=True)


class GpuMeter:
    """Wall time and peak CUDA memory of one stage."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_alloc_gib = torch.cuda.max_memory_allocated() / 2**30
            self.peak_reserved_gib = torch.cuda.max_memory_reserved() / 2**30
        else:
            self.peak_alloc_gib = self.peak_reserved_gib = None
        self.seconds = time.perf_counter() - self.t0
        return False

    def record(self):
        return {"seconds": round(self.seconds, 2),
                "peak_allocated_GiB": self.peak_alloc_gib,
                "peak_reserved_GiB": self.peak_reserved_gib}


# ---------------------------------------------------------------- env ------

def env_report() -> dict:
    import numpy, pandas  # noqa: E401
    rep = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        rep.update(gpu=torch.cuda.get_device_name(0),
                   gpu_total_memory_GiB=round(props.total_memory / 2**30, 2),
                   compute_capability=f"{props.major}.{props.minor}")
        try:
            rep["nvidia_smi"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            pass
    configure_backend(True)
    rep["tf32"] = {"matmul": torch.backends.cuda.matmul.allow_tf32,
                   "cudnn": torch.backends.cudnn.allow_tf32}
    rep["rclone"] = subprocess.run(["rclone", "version"], capture_output=True, text=True).stdout.split("\n")[0] \
        if shutil.which("rclone") else None
    rep["matches_greedy_env"] = {
        "torch": rep["torch"] == GREEDY_ENV["torch"],
        "cuda": rep["torch_cuda"] == GREEDY_ENV["cuda"],
        "gpu": rep.get("gpu") == GREEDY_ENV["gpu"],
        "python": rep["python"].startswith(GREEDY_ENV["python"]),
    }
    print(json.dumps(rep, indent=2), flush=True)
    return rep


# ------------------------------------------------------------- parity ------

def parity(cfg, out_dir: Path, device, include_training: bool = True) -> dict:
    """Reproduce stored Greedy outputs on this GPU (read-only on official files)."""
    configure_backend(cfg.training.allow_tf32)
    G = cfg.paths.experiment("greedy")
    wbm = load_wbm(cfg.paths.wbm)
    rep = {}

    # --- inference: Round 3 pool from round_02 models ---------------------
    queried = (read_ids(cfg.paths.p(cfg.paths.seed_csv))
               | read_ids(cfg.paths.p(cfg.paths.round1_revealed.format(policy="greedy")))
               | read_ids(G / "round_02_corrected" / "revealed.csv"))
    assert len(queried) == 400
    pool_ids = [m for m in wbm.ids if m not in queried]
    stored_pool = pd.read_csv(G / "round_03" / "pool_predictions.csv")
    assert stored_pool.material_id.astype(str).tolist() == pool_ids, "pool order"
    stored = np.load(G / "round_03" / "ensemble_predictions.npy")
    models = [load_model(G / "round_02" / f"model_{m}.pt", device) for m in range(5)]
    with GpuMeter("inference") as gm:
        preds = predict_pool(models, pool_ids, wbm=wbm, target_mean=cfg.normalization.target_mean,
                             target_std=cfg.normalization.target_std,
                             batch_size=cfg.training.inference_batch_size, device=device)
    del models
    torch.cuda.empty_cache()
    d = np.abs(preds.astype(np.float64) - stored.astype(np.float64))
    mu = preds.mean(axis=0)
    k = cfg.budget.acquisition_size
    sel = pd.read_csv(G / "round_03" / "selected.csv").material_id.astype(str).tolist()
    rep["inference_round03"] = {
        "n_pool": len(pool_ids),
        "n_members": 5,
        **gm.record(),
        "bitwise_equal": bool(np.array_equal(preds, stored)),
        "equal_fraction": float((preds == stored).mean()),
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "greedy_top100_equals_stored_selected": [pool_ids[i] for i in np.argsort(mu, kind="stable")[:k]] == sel,
    }
    print(json.dumps(rep["inference_round03"], indent=2), flush=True)
    rep["gpu"] = torch.cuda.get_device_name(0)
    np.save(out_dir / f"parity_round03_preds_{rep['gpu'].split('-')[-1]}.npy", preds)
    if not include_training:
        return rep

    # --- training: Round 3 member 0 from round_02/model_0.pt --------------
    mp = load_mp(cfg.paths.mp)
    cum = pd.read_csv(G / "round_03" / "cumulative_labeled.csv")
    labeled = sorted(cum.material_id.astype(str))
    full_lookup = load_oracle_lookup(cfg.paths.p(cfg.paths.oracle_csv))
    lookup = {m: full_lookup[m] for m in labeled}          # Greedy's revealed labels only
    out = out_dir / "parity_round03_model_0.pt"
    with GpuMeter("train") as gm:
        best, hist = train_member(0, G / "round_02" / "model_0.pt", out, labeled, 3,
                                  mp=mp, wbm=wbm, oracle_lookup=lookup, cfg=cfg, device=device)
    stored_hist = json.loads((G / "round_03" / "training_metrics.json").read_text())[0]
    a = torch.load(out, map_location="cpu", weights_only=True)
    b = torch.load(G / "round_03" / "model_0.pt", map_location="cpu", weights_only=True)
    wdiff = max(float((a[n] - b[n]).abs().max()) for n in a)
    rep["training_round03_member0"] = {
        "epochs": cfg.training.epochs,
        "n_labeled_wbm": len(labeled),
        "n_mp_train": int(len(mp.train_idx)),
        **gm.record(),
        "seconds_per_epoch": round(gm.seconds / cfg.training.epochs, 2),
        "best_val_mae_new": best,
        "best_val_mae_stored": stored_hist["best_mp_val_mae"],
        "history_new": hist,
        "history_stored": stored_hist["history"],
        "weights_bitwise_equal": all(torch.equal(a[n], b[n]) for n in a),
        "weights_max_abs_diff": wdiff,
    }
    print(json.dumps(rep["training_round03_member0"], indent=2), flush=True)
    return rep


# -------------------------------------------------------------- setup ------

_SMOKE_KEYS = ("root", "wbm_dir", "mp_dir", "pretrained_dir", "experiment_dir", "drive_remote",
               "initial_seed", "acquisition_size", "n_rounds", "oracle_budget", "candidate_pool", "epochs")


def write_smoke_toml(prod_cfg, scratch: Path, run_id: str) -> Path:
    """Production TOML with only paths, budget size and epoch count changed."""
    text = Path(prod_cfg.source).read_text()
    root = prod_cfg.paths.root
    values = {
        "root": f'"{scratch}"',
        "wbm_dir": f'"{prod_cfg.paths.wbm}"',
        "mp_dir": f'"{prod_cfg.paths.mp}"',
        "pretrained_dir": f'"{prod_cfg.paths.pretrained}"',
        "experiment_dir": '"experiments/{policy}"',
        "drive_remote": f'"{prod_cfg.storage.drive_remote}/_smoke/{run_id}"',
        "initial_seed": str(N_SEED),
        "acquisition_size": str(K),
        "n_rounds": str(N_ROUNDS),
        "oracle_budget": str(N_SEED + N_ROUNDS * K),
        "candidate_pool": str(N_CANDIDATES),
        "epochs": str(EPOCHS),
    }
    for key in _SMOKE_KEYS:
        text, n = re.subn(rf"^({key}\s*=\s*)[^#\n]*?(\s*(#.*)?)$", rf"\g<1>{values[key]}\g<2>",
                          text, count=1, flags=re.M)
        assert n == 1, key
    text = f"# SMOKE TEST CONFIG (scratch namespace, not an experiment); derived from {root}\n" + text
    path = scratch / "sciloop_smoke.toml"
    path.write_text(text)
    return path


def subset_wbm(full: WBMData, ids) -> WBMData:
    keep = set(ids)
    sub = np.array([m for m in full.ids if m in keep])
    return WBMData(full.embeddings, full.offsets, sub, {m: full.id_to_idx[m] for m in sub})


def setup(prod_cfg, scratch: Path, run_id: str, device, policies=("hybrid", "random")) -> dict:
    """Miniature project root built from real data (copies; originals untouched)."""
    if (scratch / "sciloop_smoke.toml").exists():
        raise RuntimeError(f"{scratch} already set up")
    scratch.mkdir(parents=True, exist_ok=True)       # reports/ and parity/ may already exist
    configure_backend(prod_cfg.training.allow_tf32)
    wbm = load_wbm(prod_cfg.paths.wbm)
    rng = np.random.default_rng(20261202)
    real_seed = sorted(read_ids(prod_cfg.paths.p(prod_cfg.paths.seed_csv)))
    seed = sorted(rng.choice(real_seed, N_SEED, replace=False).tolist())
    others = [m for m in wbm.ids if m not in set(real_seed)]
    extra = rng.choice(others, N_CANDIDATES - N_SEED, replace=False).tolist()
    sub = subset_wbm(wbm, seed + extra)
    assert len(sub) == N_CANDIDATES

    oracle = pd.read_csv(prod_cfg.paths.p(prod_cfg.paths.oracle_csv))
    oracle = oracle[oracle.material_id.astype(str).isin(set(sub.ids))]
    oracle.to_csv(scratch / "wbm_oracle_labels.csv", index=False)
    lab = load_oracle_lookup(scratch / "wbm_oracle_labels.csv")
    assert len(lab) == N_CANDIDATES
    pd.DataFrame({"material_id": seed, "oracle_target": [lab[m] for m in seed]}).to_csv(
        scratch / "initial_labeled_seed.csv", index=False)

    # pretrained ensemble predictions on the initial pool (as cell 80/81 did)
    pool_ids = [m for m in sub.ids if m not in set(seed)]
    models = [load_model(prod_cfg.paths.pretrained / f"model_{m}.pt", device) for m in range(5)]
    with GpuMeter("setup_inference") as gm:
        preds = predict_pool(models, pool_ids, wbm=sub, target_mean=prod_cfg.normalization.target_mean,
                             target_std=prod_cfg.normalization.target_std,
                             batch_size=prod_cfg.training.inference_batch_size, device=device)
    pd.DataFrame({"material_id": pool_ids, "predicted_e_above_hull": preds.mean(0),
                  "uncertainty": preds.std(0)}).to_csv(scratch / "initial_unlabeled_pool.csv", index=False)

    toml = write_smoke_toml(prod_cfg, scratch, run_id)
    cfg = load_config(toml)
    pool = pd.read_csv(scratch / "initial_unlabeled_pool.csv")      # CSV round-trip, as the runner reads it
    for pol in policies:
        idx = select(cfg.policy(pol).rule, pool.predicted_e_above_hull.to_numpy(),
                     pool.uncertainty.to_numpy(), K, round_number=1, seeds=cfg.seeds)
        s = pool.iloc[idx].copy()
        s["round"], s["policy"] = 1, pol
        s.to_csv(scratch / f"round_01_{pol}_selected.csv", index=False)
        rev = s[["material_id"]].copy()
        rev["oracle_target"] = [lab[m] for m in rev.material_id.astype(str)]
        rev.to_csv(scratch / f"round_01_{pol}_revealed.csv", index=False)
    _dump(scratch / "subset_ids.json", {"seed": seed, "candidates": sub.ids.tolist()})
    rep = {"scratch_root": str(scratch), "n_candidates": N_CANDIDATES, "n_seed": N_SEED,
           "acquisition_size": K, "n_rounds": N_ROUNDS, "epochs": EPOCHS,
           "setup_inference": {"n": len(pool_ids), **gm.record()}}
    print(json.dumps(rep, indent=2), flush=True)
    return rep


# ---------------------------------------------------------- experiment ----

def smoke_runner(scratch: Path, policy: str, device, commit_fn=None, crash_at=None,
                 runner_cls=ExperimentRunner, runner_kw=None):
    """`runner_cls`/`runner_kw` let a subclass (the LLM controller) reuse this harness; defaults
    reproduce the Phase 2 baseline smoke exactly."""
    cfg = load_config(scratch / "sciloop_smoke.toml")
    kw = dict(runner_kw or {})
    if "wbm" not in kw:
        ids = json.loads((scratch / "subset_ids.json").read_text())["candidates"]
        kw["wbm"] = subset_wbm(load_wbm(cfg.paths.wbm), ids)
    r = runner_cls(cfg, policy, device=device, commit_fn=commit_fn, **kw)
    calls = {"predict": [], "train": []}
    base_predict, base_train = r.predict_fn, r.train_fn

    def predict(paths, pool_ids):
        calls["predict"].append({"checkpoints": [str(p) for p in paths], "n": len(pool_ids)})
        with GpuMeter("predict") as gm:
            out = base_predict(paths, pool_ids)
        calls["predict"][-1].update(gm.record())
        return out

    def train(member, ckpt_in, ckpt_out, labeled_ids, round_number, revealed_lookup):
        if crash_at == (round_number, member):
            raise SimulatedInterruption(f"simulated interruption at round {round_number} member {member}")
        with GpuMeter("train") as gm:
            out = base_train(member, ckpt_in, ckpt_out, labeled_ids, round_number, revealed_lookup)
        calls["train"].append({"round": round_number, "member": member, **gm.record()})
        return out

    r.predict_fn, r.train_fn = predict, train
    return r, calls


def state_digest(exp_dir: Path) -> dict:
    return {p.relative_to(exp_dir).as_posix(): sha256(p) for p in sorted(exp_dir.rglob("*")) if p.is_file()}


def run_stage(scratch: Path, policy: str, stage: str, device, commit_fn=None,
              runner_cls=ExperimentRunner, runner_kw=None) -> dict:
    exp = scratch / "experiments" / policy
    before = state_digest(exp) if exp.exists() else {}
    r, calls = smoke_runner(scratch, policy, device, commit_fn,
                            crash_at=CRASH_AT if stage == "crash" else None,
                            runner_cls=runner_cls, runner_kw=runner_kw)
    status = "completed"
    t0 = time.perf_counter()
    try:
        r.run()
    except SimulatedInterruption as e:
        status = f"interrupted: {e}"
    after = state_digest(exp)
    changed = sorted(k for k in before if k in after and before[k] != after[k])
    rep = {
        "policy": policy, "stage": stage, "status": status,
        "seconds": round(time.perf_counter() - t0, 2),
        "completed_rounds": r.completed_rounds(),
        "calls": calls,
        "oracle_log_rounds": [json.loads(x)["round"] for x in (exp / "oracle_reveals.jsonl").read_text().splitlines()],
        "files_before": len(before),
        "preexisting_files_modified": changed,
        "member_checkpoint_sha256": {k: v for k, v in after.items() if k.endswith(".pt")},
    }
    print(json.dumps({k: v for k, v in rep.items() if k != "member_checkpoint_sha256"}, indent=2), flush=True)
    return rep


# ------------------------------------------------------------- verify -----

def verify(scratch: Path, device, policies=("hybrid", "random")) -> dict:
    cfg = load_config(scratch / "sciloop_smoke.toml")
    configure_backend(cfg.training.allow_tf32)
    ids = json.loads((scratch / "subset_ids.json").read_text())["candidates"]
    wbm = subset_wbm(load_wbm(cfg.paths.wbm), ids)
    probe = list(wbm.ids[:1024])
    rep = {"checkpoints": {}, "backup": {}}

    # --- checkpoint save / reload ------------------------------------------
    for pol in policies:
        for r in range(1, N_ROUNDS + 1):
            rd = cfg.paths.round_dir(pol, r)
            prev = cfg.paths.pretrained if r == 1 else cfg.paths.round_dir(pol, r - 1)
            for m in range(cfg.model.ensemble_size):
                f = rd / f"model_{m}.pt"
                model = load_model(f, device)                              # strict load
                on_disk = torch.load(f, map_location=device, weights_only=True)
                same = all(torch.equal(model.state_dict()[k], on_disk[k]) for k in on_disk)
                src = torch.load(prev / f"model_{m}.pt", map_location=device, weights_only=True)
                moved = max(float((on_disk[k].float() - src[k].float()).abs().max()) for k in on_disk)
                kw = dict(wbm=wbm, target_mean=cfg.normalization.target_mean,
                          target_std=cfg.normalization.target_std, batch_size=512, device=device, verbose=False)
                p1 = predict_pool([model], probe, **kw)
                p2 = predict_pool([load_model(f, device)], probe, **kw)
                rep["checkpoints"][f"{pol}/round_{r:02d}/model_{m}"] = {
                    "strict_load": True, "reloaded_equals_file": same,
                    "max_abs_change_vs_input": moved, "fine_tuned": moved > 0,
                    "reload_prediction_bitwise_equal": bool(np.array_equal(p1, p2)),
                    "no_partial_left": not list(rd.glob("*.partial")),
                }

    # --- Drive backup -------------------------------------------------------
    remote_root = cfg.storage.drive_remote
    for pol in policies:
        for r in range(1, N_ROUNDS + 1):
            rd = cfg.paths.round_dir(pol, r)
            rel = rd.relative_to(cfg.paths.root).as_posix()
            remote = f"{remote_root}/{rel}"
            ls = subprocess.run(["rclone", "lsjson", "-R", "--hash", "--files-only", remote],
                                capture_output=True, text=True, check=True)
            remote_files = {e["Path"]: e for e in json.loads(ls.stdout)}
            local_files = {p.relative_to(rd).as_posix(): p for p in rd.rglob("*") if p.is_file()}
            md5_ok = all(remote_files.get(k, {}).get("Hashes", {}).get("md5") ==
                         hashlib.md5(p.read_bytes()).hexdigest() for k, p in local_files.items())
            again = subprocess.run(["rclone", "check", str(rd), remote, "--one-way"],
                                   capture_output=True, text=True)
            rep["backup"][f"{pol}/round_{r:02d}"] = {
                "remote": remote, "local_files": len(local_files), "remote_files": len(remote_files),
                "same_names": sorted(local_files) == sorted(remote_files),
                "md5_all_match": md5_ok, "rclone_check_exit": again.returncode,
            }
    log = cfg.paths.experiment(policies[0]) / "backup_log.jsonl"
    rep["backup_log_entries"] = len(log.read_text().splitlines()) if log.exists() else 0

    # idempotent re-backup of a completed round
    rd = cfg.paths.round_dir(policies[0], 1)
    rel = rd.relative_to(cfg.paths.root).as_posix()
    try:
        backup_dir(rd, f"{remote_root}/{rel}")
        rep["rebackup_unchanged_round"] = "ok (no-op)"
    except BackupError as e:
        rep["rebackup_unchanged_round"] = f"FAILED: {e}"

    # tampered local copy must NOT overwrite Drive (copy --immutable) and must fail check
    tamper = Path("/tmp/sciloop_tamper") / rel
    if tamper.exists():
        shutil.rmtree(tamper)
    shutil.copytree(rd, tamper)
    with open(tamper / "revealed.csv", "a") as f:
        f.write("tampered,0.0\n")
    try:
        backup_dir(tamper, f"{remote_root}/{rel}")
        rep["tampered_copy_refused"] = False
    except BackupError as e:
        rep["tampered_copy_refused"] = True
        rep["tampered_error"] = str(e).splitlines()[0]
    still = subprocess.run(["rclone", "check", str(rd), f"{remote_root}/{rel}", "--one-way"],
                           capture_output=True, text=True)
    rep["drive_unchanged_after_tamper_attempt"] = still.returncode == 0
    shutil.rmtree("/tmp/sciloop_tamper")
    print(json.dumps({k: v for k, v in rep.items() if k != "checkpoints"}, indent=2), flush=True)
    ck = rep["checkpoints"].values()
    print("checkpoints:", len(rep["checkpoints"]), "all strict/equal/fine-tuned/reload-equal:",
          all(c["reloaded_equals_file"] and c["fine_tuned"] and c["reload_prediction_bitwise_equal"]
              and c["no_partial_left"] for c in ck), flush=True)
    return rep


def default_config():
    return load_config(DEFAULT_CONFIG)
