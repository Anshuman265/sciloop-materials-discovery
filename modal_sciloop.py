"""Modal entrypoint for SciLoop experiments and the Phase 2 smoke test.

The image definition is copied verbatim from modal_enm5310.py (the
environment that produced the completed Greedy experiment: Python 3.12,
torch 2.15.0+cu132 at the time), so Modal reuses the same cached layers.
Only the sciloop package and configs are added on top. Every container
checks its software against the Greedy record before doing anything.

GPU is requested as A100-40GB (Greedy cell 9 ran on NVIDIA A100-SXM4-40GB).

Smoke test (scratch namespace, never touches official outputs):
    modal run modal_sciloop.py::smoke --run-id <id> --stages env,parity,setup
    modal run modal_sciloop.py::smoke --run-id <id> --stages crash  --policy hybrid
    modal run modal_sciloop.py::smoke --run-id <id> --stages resume --policy hybrid
    modal run --detach modal_sciloop.py::smoke --run-id <id> --stages run --policy random
    modal run modal_sciloop.py::smoke --run-id <id> --stages verify

Production (requires --confirm; inputs and config must match
configs/launch_manifest.json; one container per policy via a modal.Dict lock):
    modal run modal_sciloop.py::preflight                      # read-only, CPU
    modal run --detach modal_sciloop.py::experiment --policy hybrid --confirm
Rerunning the same command resumes from the last completed stage.

GPU: Modal may serve an A100-40GB request on the 80GB part; both reproduce
stored Greedy inference bitwise (Phase 2) and both are accepted.
"""
import base64
import json
import os
import traceback

import modal

app = modal.App("sciloop")

volume = modal.Volume.from_name("enm5310-project-data")   # no create_if_missing: must already exist

# --- identical to modal_enm5310.py (Greedy environment) ---------------------
base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "curl", "rclone")
    .pip_install(
        "torch",
        "torchvision",
        "duckdb==2.0.0",
        "numpy",
        "pandas",
        "pyarrow",
        "requests",
        "zstandard",
        "transformers==5.22.1",
        "sentence-transformers==6.2.0",
        "accelerate",
        "bitsandbytes==0.50.2",
        "pillow",
        "langchain==1.4.7",
        "langchain-core==1.7.3",
        "jupyterlab",
        "notebook",
        "ipykernel",
    )
)
image = (
    base_image
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_python_source("sciloop")
)

GPU = "A100-40GB"
ROOT = "/workspace/ENM5310"
FUNCTION_KW = dict(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=32768,
    volumes={"/workspace": volume},
    secrets=[modal.Secret.from_name("gdrive-rclone")],
)


def _prepare_container(require_greedy_env: bool):
    """rclone config from the Modal secret; environment check."""
    import torch
    from sciloop.smoke import ACCEPTED_GPUS, GREEDY_ENV

    cfg_dir = os.path.expanduser("~/.config/rclone")
    os.makedirs(cfg_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, "rclone.conf"), "wb") as f:
        f.write(base64.b64decode(os.environ["RCLONE_CONFIG_B64"]))

    volume.reload()
    found = {"torch": torch.__version__, "cuda": torch.version.cuda,
             "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    mismatch = {k: (found[k], GREEDY_ENV[k]) for k in found if found[k] != GREEDY_ENV[k]
                and not (k == "gpu" and found[k] in ACCEPTED_GPUS)}
    print("environment:", found, "| mismatches vs Greedy:", mismatch or "none", flush=True)
    if mismatch and require_greedy_env:
        raise RuntimeError(f"environment differs from the Greedy run: {mismatch}")
    return torch.device("cuda")


@app.function(timeout=2 * 3600, max_containers=1, **FUNCTION_KW)
def smoke(run_id: str, stages: str, policy: str = "hybrid"):
    """Phase 2 smoke test stages; all output under <ROOT>/_smoke/<run_id>/."""
    from pathlib import Path
    from sciloop import smoke as sm

    device = _prepare_container(require_greedy_env=False)
    prod = sm.default_config()
    assert str(prod.paths.root) == ROOT
    scratch = Path(ROOT) / "_smoke" / run_id
    reports = scratch / "reports"
    results = {}
    try:
        for stage in stages.split(","):
            print(f"\n######## stage {stage} ########", flush=True)
            if stage == "env":
                results[stage] = sm.env_report()
            elif stage == "parity":
                (scratch / "parity").mkdir(parents=True, exist_ok=True)
                results[stage] = sm.parity(prod, scratch / "parity", device)
            elif stage == "parity_inference":
                (scratch / "parity").mkdir(parents=True, exist_ok=True)
                results[stage] = sm.parity(prod, scratch / "parity", device, include_training=False)
                stage = f"{stage}_{results[stage]['gpu'].split('-')[-1]}"
                results[stage] = results.pop("parity_inference")
            elif stage == "setup":
                results[stage] = sm.setup(prod, scratch, run_id, device)
            elif stage in ("crash", "resume", "run"):
                results[stage] = sm.run_stage(scratch, policy, stage, device, commit_fn=volume.commit)
            elif stage == "verify":
                results[stage] = sm.verify(scratch, device)
            else:
                raise ValueError(stage)
            name = f"{stage}_{policy}" if stage in ("crash", "resume", "run") else stage
            sm._dump(reports / f"{name}.json", results[stage])
            volume.commit()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        volume.commit()
    return json.loads(json.dumps(results, default=str))


# One running container per policy across ALL launches (max_containers only
# limits a single app; every `modal run` creates its own app).
locks = modal.Dict.from_name("sciloop-locks", create_if_missing=True)
MANIFEST = "/root/configs/launch_manifest.json"


def _acquire_lock(policy: str) -> None:
    import socket
    import time

    call_id = modal.current_function_call_id()
    entry = {"call_id": call_id, "host": socket.gethostname(),
             "since": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if locks.put(policy, entry, skip_if_exists=True):
        return
    held = locks.get(policy)
    if held and held.get("call_id") == call_id:          # Modal retry of this same call
        locks.put(policy, entry)
        return
    raise RuntimeError(f"policy {policy!r} is locked by {held}; another launch is running. "
                       "If it is dead, run: modal run modal_sciloop.py::unlock --policy " + policy)


@app.function(image=image, volumes={"/workspace": volume}, cpu=4, memory=8192, timeout=3600)
def preflight():
    """Read-only CPU check: hash every production input; report experiment state."""
    from pathlib import Path
    from sciloop.config import load_config
    from sciloop.manifest import hash_inputs

    volume.reload()
    cfg = load_config()
    state = {}
    for pol in ("greedy", "random", "uncertainty", "hybrid"):
        d = cfg.paths.experiment(pol)
        state[pol] = {"exists": d.exists(),
                      "entries": sorted(x.name for x in d.iterdir()) if d.exists() else [],
                      "complete_rounds": sorted(x.parent.name for x in d.glob("round_*/round_complete.json"))
                      if d.exists() else []}
    return {"inputs": hash_inputs(cfg), "experiments": state,
            "locks": {k: v for k, v in locks.items()},
            "smoke_dirs": sorted(x.name for x in (Path(ROOT) / "_smoke").iterdir())}


@app.function(timeout=24 * 3600, max_containers=1,
              retries=modal.Retries(max_retries=3, initial_delay=30.0), **FUNCTION_KW)
def experiment(policy: str, confirm: bool = False, rounds: str = ""):
    """Production run of one policy (resumable; retries resume after preemption)."""
    import hashlib
    from sciloop.config import load_config
    from sciloop.loop import ExperimentRunner
    from sciloop.manifest import verify_inputs

    if not confirm:
        raise SystemExit("production experiments require --confirm")
    device = _prepare_container(require_greedy_env=True)
    cfg = load_config()
    assert str(cfg.paths.root) == ROOT
    manifest = json.loads(open(MANIFEST).read())
    if hashlib.sha256(open(cfg.source, "rb").read()).hexdigest() != manifest["config"]["sha256"]:
        raise RuntimeError("configs/sciloop.toml differs from the launch manifest")
    if policy not in manifest["policies"]:
        raise RuntimeError(f"{policy!r} is not in the launch manifest")
    verify_inputs(cfg, manifest["inputs"], policy)
    _acquire_lock(policy)
    try:
        runner = ExperimentRunner(cfg, policy, device=device, commit_fn=volume.commit)
        runner.run([int(r) for r in rounds.split(",")] if rounds else None)
    finally:
        volume.commit()
        locks.pop(policy, None)


@app.local_entrypoint()
def unlock(policy: str):
    """Clear a stale lock left by a killed container (check nothing is running first)."""
    print("removed:", locks.pop(policy, None))


@app.local_entrypoint()
def parity_on_gpu(run_id: str, gpu: str = "A100-80GB"):
    """Inference parity vs stored Greedy Round 3 on an explicitly chosen GPU."""
    print(smoke.with_options(gpu=gpu).remote(run_id, "parity_inference"))


@app.local_entrypoint()
def preflight_report(out: str = "launch/preflight.json"):
    """Run the read-only preflight and save its result locally."""
    from pathlib import Path

    res = preflight.remote()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "inputs"}, indent=2))
    print(f"{len(res['inputs'])} input files hashed -> {out}")


@app.function(image=image, volumes={"/workspace": volume}, cpu=8, memory=32768, timeout=3 * 3600,
              secrets=[modal.Secret.from_name("gdrive-rclone")])
def audit(policies: str = "random,uncertainty,hybrid"):
    """Read-only post-run audit (CPU): revalidate every round, oracle log, Drive check."""
    import subprocess
    import pandas as pd
    from sciloop.config import load_config
    from sciloop.data import load_oracle_lookup, read_ids
    from sciloop.oracle import ids_digest
    from sciloop.validate import validate_round

    cfg_dir = os.path.expanduser("~/.config/rclone")
    os.makedirs(cfg_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, "rclone.conf"), "wb") as f:
        f.write(base64.b64decode(os.environ["RCLONE_CONFIG_B64"]))
    volume.reload()
    cfg = load_config()
    lookup = load_oracle_lookup(cfg.paths.p(cfg.paths.oracle_csv))
    seed = read_ids(cfg.paths.p(cfg.paths.seed_csv))
    report = {}
    all_sets = {}
    for pol in policies.split(","):
        exp = cfg.paths.experiment(pol)
        queried, rounds = set(seed), []
        log = [json.loads(x) for x in (exp / "oracle_reveals.jsonl").read_text().splitlines()]
        for r in range(1, cfg.budget.n_rounds + 1):
            rd = cfg.paths.round_dir(pol, r)
            meta = json.loads((rd / "round_complete.json").read_text())
            try:
                validate_round(rd, round_number=r, policy=pol, rule=cfg.policy(pol).rule,
                               prior_queried=queried, oracle_lookup=lookup, cfg=cfg, check_models=True)
                ok = True
            except AssertionError as e:
                ok = str(e)
            rev = pd.read_csv(rd / "revealed.csv")
            ids = rev.material_id.astype(str).tolist()
            entry = next((e for e in log if e["round"] == r), None)
            chk = subprocess.run(["rclone", "check", str(rd), f"{cfg.storage.drive_remote}/active_learning/{pol}/round_{r:02d}",
                                  "--one-way"], capture_output=True, text=True)
            rounds.append({
                "round": r, "valid": ok,
                "hits": int((rev.oracle_target <= cfg.budget.stability_threshold).sum()),
                "mean_target": float(rev.oracle_target.mean()),
                "new_unique": len(set(ids) - queried) == 100,
                "oracle_log_matches": bool(entry and entry["ids_sha256"] == ids_digest(ids)),
                "drive_check_ok": chk.returncode == 0,
                "gpu": meta.get("gpu"), "gpu_peak_GiB": meta.get("gpu_peak_allocated_GiB"),
                "selection_rng": meta.get("selection_rng"), "member_seeds": meta.get("member_seeds"),
                "started": meta.get("started"), "finished": meta.get("finished"),
            })
            queried |= set(ids)
        all_sets[pol] = queried - set(seed)
        report[pol] = {"rounds": rounds, "total_queried": len(queried),
                       "oracle_log_entries": len(log), "hits_total": sum(x["hits"] for x in rounds)}
    report["overlap_between_policies"] = {f"{a}&{b}": len(all_sets[a] & all_sets[b])
                                         for i, a in enumerate(all_sets) for b in list(all_sets)[i + 1:]}
    return report


@app.local_entrypoint()
def audit_report(out: str = "launch/audit.json"):
    from pathlib import Path

    res = audit.remote()
    Path(out).write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")
