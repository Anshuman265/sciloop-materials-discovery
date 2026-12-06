"""Modal entry points for the SciLoop LLM controller (OpenRouter, 5-round campaign).

Reuses the Greedy-environment base image, the project volume and the container
check from modal_sciloop.py (imported, not modified). Adds only the pinned
openai SDK (OpenAI-compatible client for OpenRouter) and the pinned controller
metadata. The API key comes from the Modal secret `openrouter-api-key`
(env OPENROUTER_API_KEY); it is never written to disk.

Model, effort, pricing and spend caps come from configs/sciloop_llm.toml [llm] (Qwen4-Max, llm_s0), or
from another configs/sciloop_llm*.toml passed as --config to plan_dry_run / experiment / campaign /
backup_experiment (Gemini 4 Carbon: --config sciloop_llm_carbon.toml --policy llm_carbon_s0).
Before each call the model's OpenRouter endpoint list must show a provider with
strict structured outputs; after it response.model must equal the configured
model and response.provider must be such a provider. No fallback model.

Stage S1 (one live planning call on the real round-1 state; no reveal, no
training, CPU only; output under /workspace/ENM5310/llm_dry_runs/<run-id>/;
API spend hard-capped at min(--max-usd, [llm.spend].dry_run_max_usd = 1.20)):
    modal run modal_llm.py::plan_dry_run --run-id s1_openrouter_005 --policy llm_s0 --confirm
(llm_dry_runs/s1_001 holds the Gemini attempts, s1_openrouter_001 the free-model (ERNIE) S1,
s1_openrouter_003 the Qwen4-Max S1 with the pre-D7/D8 prompt and s1_openrouter_004 the Qwen4-Max S1
before D9 (audit v1, no selection-preview revision); all are historical and never reused.
s1_openrouter_005 is the first S1 with D9 + D10: scope declarations, audit v3, preview revision.)
Secret check without inference (no tokens): modal run modal_llm.py::check_key

Stage S2 (GPU smoke of the controller on the Phase 2 miniature scratch root; stub
planner, NO API: the OpenRouter secret is not attached; A100; output only under
/workspace/ENM5310/_smoke/<run-id>/ and its Drive mirror). Two launches, so the
resume runs in a fresh container:
    modal run modal_llm.py::smoke --run-id s2-llm-001 --stages setup,crash
    modal run modal_llm.py::smoke --run-id s2-llm-001 --stages resume,verify

Stage S3 (5 rounds, 200 + 5 x 100 = 700 evaluations; separate approval;
API spend capped by [llm.spend].campaign_max_usd):
    modal run --detach modal_llm.py::campaign --policy llm_s0 --confirm
`campaign` runs the GPU `experiment` (Drive uploads deferred: the A100 is never held for
rclone) and then, on a CPU container, `backup_experiment`, which uploads and verifies every
completed round lacking a verified backup. If the local client disconnects before that, run
the (idempotent) backup by hand:
    modal run modal_llm.py::backup_experiment --policy llm_s0
Rerunning the campaign command resumes; a saved validated plan is never re-requested.

Gemini 4 Carbon arm (D12; campaign cap $4.00 in configs/sciloop_llm_carbon.toml):
    modal run --detach modal_llm.py::campaign --policy llm_carbon_s0 --config sciloop_llm_carbon.toml --confirm
"""
import json

import modal

from modal_sciloop import ROOT, _prepare_container, base_image, volume
from sciloop.storage import deferred_backup

app = modal.App("sciloop-llm")

image = (
    base_image
    .pip_install("openai==3.63.0")
    .add_local_dir("configs", remote_path="/root/configs")
    .add_local_dir("controller_data", remote_path="/root/controller_data")
    .add_local_python_source("sciloop", "modal_sciloop")   # modal_llm imports modal_sciloop at container start
)
CONFIG_DIR = "/root/configs"
DEFAULT_CONFIG = "sciloop_llm.toml"          # Qwen4-Max arm (llm_s0); e.g. --config sciloop_llm_carbon.toml


def _config_path(config: str) -> str:
    """A controller config under configs/ by file name (default: the Qwen config, unchanged behavior)."""
    if not config or "/" in config or not config.startswith("sciloop_llm") or not config.endswith(".toml"):
        raise SystemExit(f"invalid --config {config!r}: give a configs/sciloop_llm*.toml file name")
    return f"{CONFIG_DIR}/{config}"
SECRETS = [modal.Secret.from_name("gdrive-rclone"), modal.Secret.from_name("openrouter-api-key")]
locks = modal.Dict.from_name("sciloop-llm-locks", create_if_missing=True)


def _acquire_lock(policy: str) -> None:
    import time
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if not locks.put(policy, entry, skip_if_exists=True):
        raise RuntimeError(f"policy {policy!r} is locked by {locks.get(policy)}; "
                           f"if stale: modal run modal_llm.py::unlock --policy {policy}")


@app.function(image=image, volumes={"/workspace": volume}, cpu=4, memory=16384, timeout=3600,
              secrets=SECRETS, max_containers=1)
def plan_dry_run(run_id: str, policy: str = "llm_s0", confirm: bool = False, max_usd: float = 1.20,
                 resume: bool = False, config: str = DEFAULT_CONFIG):
    """S1: build + audit the real round-1 state, make ONE planning call (plus at most 2 revisions:
    validator errors, shortfalls, or one selection-preview revision for critical consistency flags),
    dry-run the allocation and audit. Fails closed (consistency_failed_/planning_failed_NNN.json) if
    no acceptable plan is obtained. No reveal."""
    from pathlib import Path
    from sciloop.config import load_config
    from sciloop.llm_controller.runner import LLMExperimentRunner

    if not confirm:
        raise SystemExit("plan_dry_run makes paid API calls; pass --confirm")
    volume.reload()
    cfg = load_config(_config_path(config))
    assert str(cfg.paths.root) == ROOT
    out = Path(ROOT) / "llm_dry_runs" / run_id
    if out.exists() and not resume:
        raise SystemExit(f"{out} exists; choose a new --run-id, or --resume after an aborted call")
    if resume and (out / "dry_run_summary.json").exists():
        raise SystemExit(f"{out} already holds a completed dry run; nothing to resume")
    # A saved plan_validated.json is reused on --resume (no new planner call), e.g. after
    # allocation_failed.json; there is no greedy fill (D8).
    # --resume is append-only: earlier request/response/abort files are kept; the state must
    # rebuild byte-identically (write_once refuses otherwise) and logged spend counts against the cap.
    try:
        runner = LLMExperimentRunner(cfg, policy, backup_fn=None)
        summary = runner.plan_only(out, max_usd=max_usd)
    finally:
        volume.commit()
    cost = json.loads((out / "cost.json").read_text())
    print(json.dumps({"summary": summary, "cost": cost}, indent=1))
    return {"summary": summary, "cost": cost}


@app.function(image=image, cpu=1, memory=1024, timeout=120,
              secrets=[modal.Secret.from_name("openrouter-api-key")], max_containers=1)
def key_status():
    """Secret check without inference (no tokens, no cost): OpenRouter /key and /credits.
    Returns only whitelisted numeric/boolean fields; the key and its label are never returned."""
    import os
    import httpx

    key = os.environ.get("OPENROUTER_API_KEY") or ""
    out = {"env_var_present": bool(key), "format_ok": key.startswith("sk-or-") and len(key) > 20}
    h = {"Authorization": f"Bearer {key}"}
    for name, url, fields in (("key", "https://openrouter.ai/api/v1/key",
                               ("limit", "limit_remaining", "usage", "is_free_tier")),
                              ("credits", "https://openrouter.ai/api/v1/credits", ("total_credits", "total_usage"))):
        r = httpx.get(url, headers=h, timeout=30.0)
        d = (r.json() or {}).get("data") or {} if r.status_code == 200 else {}
        out[name] = {"http_status": r.status_code, **{f: d.get(f) for f in fields}}
    return out


@app.local_entrypoint()
def check_key():
    print(json.dumps(key_status.remote(), indent=1))


@app.function(image=image, volumes={"/workspace": volume}, cpu=4, memory=16384, timeout=3600,
              secrets=SECRETS, max_containers=1)
def preflight(run_id: str, candidates: str, trials: int = 2, confirm: bool = False, revisions: int = 0):
    """Free-model preflight (not S1): send the exact S1 planner request for each
    `model|provider` candidate `trials` times and validate every reply. CPU only; no
    reveal, no training; writes only under /workspace/ENM5310/llm_preflight/<run_id>/."""
    from pathlib import Path
    from sciloop.config import load_config
    from sciloop.llm_controller.preflight import candidate_config, run_preflight
    from sciloop.llm_controller.runner import LLMExperimentRunner

    if not confirm:
        raise SystemExit("preflight sends live API requests; pass --confirm")
    volume.reload()
    base = load_config(_config_path(DEFAULT_CONFIG))
    assert str(base.paths.root) == ROOT
    root = Path(ROOT) / "llm_preflight" / run_id
    if root.exists():
        raise SystemExit(f"{root} exists; choose a new --run-id")
    results = {}
    try:
        for cand in [c for c in candidates.split(",") if c]:
            model, provider = cand.split("|")
            if not model.endswith(":free"):
                raise SystemExit(f"{model}: only :free models are allowed in this preflight")
            runner = LLMExperimentRunner(candidate_config(base, model, provider), "llm_s0", backup_fn=None)
            out = root / model.replace("/", "__").replace(":", "_")
            results[cand] = run_preflight(runner, out, trials=trials, revisions=revisions)
            volume.commit()
    finally:
        volume.commit()
    print(json.dumps(results, indent=1, default=str))
    return results


@app.function(image=image, gpu="A100-40GB", cpu=8, memory=32768, volumes={"/workspace": volume},
              secrets=[modal.Secret.from_name("gdrive-rclone")], timeout=2 * 3600, max_containers=1)
def smoke(run_id: str, stages: str):
    """S2: setup / crash / resume / run / verify of `smoke_stub` under <ROOT>/_smoke/<run_id>/."""
    import os
    import traceback
    from pathlib import Path
    from sciloop import smoke as sm
    from sciloop.config import load_config
    from sciloop.llm_controller import smoke as lsm

    if os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("S2 must run without the OpenRouter key")
    device = _prepare_container(require_greedy_env=True)
    prod = load_config(_config_path(DEFAULT_CONFIG))
    assert str(prod.paths.root) == ROOT
    if not run_id or "/" in run_id or run_id.startswith("p2-"):
        raise SystemExit(f"invalid S2 run id {run_id!r}")
    scratch = Path(ROOT) / "_smoke" / run_id
    results = {}
    try:
        for stage in stages.split(","):
            print(f"\n######## S2 stage {stage} ########", flush=True)
            if stage == "setup":
                results[stage] = lsm.setup(prod, scratch, run_id, device)
            elif stage in ("crash", "resume", "run"):
                results[stage] = lsm.run_stage(scratch, stage, device, commit_fn=volume.commit)
            elif stage == "verify":
                results[stage] = lsm.verify(scratch, device)
            else:
                raise ValueError(stage)
            sm._dump(scratch / "reports" / f"{stage}_{lsm.POLICY}.json", results[stage])
            volume.commit()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        volume.commit()
    return json.loads(json.dumps(results, default=str))


@app.function(image=image, gpu="A100-40GB", cpu=8, memory=32768, volumes={"/workspace": volume},
              secrets=SECRETS, timeout=24 * 3600, max_containers=1)
def experiment(policy: str, confirm: bool = False, rounds: str = "", config: str = DEFAULT_CONFIG):
    """S3+: resumable controller run of one LLM/C0 policy (same training as the baselines)."""
    from sciloop.config import load_config
    from sciloop.llm_controller.runner import LLMExperimentRunner

    if not confirm:
        raise SystemExit("controller experiments require --confirm")
    device = _prepare_container(require_greedy_env=True)
    cfg = load_config(_config_path(config))
    assert str(cfg.paths.root) == ROOT
    _acquire_lock(policy)
    try:
        # Drive uploads are deferred to backup_experiment (CPU): round validation, round_complete.json
        # and volume commits are unchanged; only the rclone upload leaves the GPU container.
        runner = LLMExperimentRunner(cfg, policy, device=device, commit_fn=volume.commit,
                                     backup_fn=deferred_backup)
        runner.run([int(r) for r in rounds.split(",")] if rounds else None)
    finally:
        volume.commit()
        locks.pop(policy, None)


@app.function(image=image, cpu=2, memory=4096, volumes={"/workspace": volume}, timeout=4 * 3600,
              secrets=[modal.Secret.from_name("gdrive-rclone")], max_containers=1)
def backup_experiment(policy: str, config: str = DEFAULT_CONFIG):
    """CPU: rclone copy --immutable + check of every completed round of `policy` that has no
    verified backup yet. Never touches incomplete rounds; no OpenRouter secret; idempotent."""
    from sciloop.config import load_config
    from sciloop.storage import backup_completed_rounds

    _prepare_container(require_greedy_env=False)
    volume.reload()
    cfg = load_config(_config_path(config))
    assert str(cfg.paths.root) == ROOT
    if policy not in cfg.policies or cfg.policies[policy].frozen:
        raise SystemExit(f"{policy!r} is not a non-frozen controller policy")
    try:
        rep = backup_completed_rounds(cfg, cfg.paths.experiment(policy), commit_fn=volume.commit)
    finally:
        volume.commit()
    print(json.dumps(rep, indent=1), flush=True)
    return rep


@app.local_entrypoint()
def campaign(policy: str, confirm: bool = False, rounds: str = "", config: str = DEFAULT_CONFIG):
    """S3: GPU experiment, then the deferred Drive backup on CPU (also after a failure)."""
    if not confirm:
        raise SystemExit("controller experiments require --confirm")
    try:
        experiment.remote(policy, confirm=True, rounds=rounds, config=config)
    finally:
        print(json.dumps(backup_experiment.remote(policy, config=config), indent=1))


@app.local_entrypoint()
def unlock(policy: str):
    print("removed:", locks.pop(policy, None))


# --- Stage A: retrospective controller replay on the saved llm_carbon_s0 states (CPU, no reveal) -----------
#   modal run modal_llm.py::stage_a                      # zero-cost preflight (endpoint GETs, credit check)
#   modal run --detach modal_llm.py::stage_a --mode replay --confirm
# Writes only under /workspace/ENM5310/llm_stage_a/<model>/round_NN/. Aggregate cap: min($13, Stage A spend so
# far + remaining OpenRouter credit), checked against the worst case before every call.
@app.function(image=image, volumes={"/workspace": volume}, cpu=4, memory=16384, timeout=4 * 3600,
              secrets=[modal.Secret.from_name("openrouter-api-key")], max_containers=1)
def stage_a(mode: str = "preflight", models: str = "fable,carbon,astra", confirm: bool = False):
    from pathlib import Path
    from sciloop.config import load_config
    from sciloop.llm_controller import stage_a as sa
    from sciloop.llm_controller.runner import write_once

    volume.reload()
    root = Path(ROOT) / "llm_stage_a"
    src = sa.model_runner(CONFIG_DIR, "carbon", load_config)          # Carbon experiment: read only
    assert src.exp_dir == Path(ROOT) / "active_learning" / sa.SOURCE_POLICY
    runners = {k: sa.model_runner(CONFIG_DIR, k, load_config, commit_fn=volume.commit) for k in sa.ORDER}
    ks = key_status.local()
    credit_left = float(ks["credits"]["total_credits"]) - float(ks["credits"]["total_usage"])
    spent0 = sa.stage_spent(runners, root)
    cap_total = round(min(sa.STAGE_CAP_USD, sum(spent0.values()) + credit_left), 6)
    head = {"credit_left_usd": round(credit_left, 4), "stage_a_spent_usd": spent0, "stage_a_cap_usd": cap_total}
    if mode == "preflight":
        out = dict(head, **sa.preflight(src, runners))
        print(json.dumps(out, indent=1, default=str))
        return out
    if mode != "replay" or not confirm:
        raise SystemExit("replay makes paid API calls: --mode replay --confirm")
    _acquire_lock("stage_a")
    try:
        root.mkdir(parents=True, exist_ok=True)
        inputs = {r: sa.round_inputs(src, r) for r in range(1, sa.N_ROUNDS + 1)}
        for k in models.split(","):
            run = runners[k]
            man = root / k / "model_pin.json"
            if not man.exists():
                man.parent.mkdir(parents=True, exist_ok=True)
                write_once(man, {"model": run.settings.model, "snapshot": run.settings.model_snapshot,
                                 "provider_prefs": run.settings.provider_prefs,
                                 "reasoning_effort": run.settings.reasoning_effort,
                                 "config": sa.MODELS[k][0], "source_states": sa.SOURCE_POLICY})
            for r in range(1, sa.N_ROUNDS + 1):
                spent = sa.stage_spent(runners, root)
                d = root / k / f"round_{r:02d}"
                own = runners[k].spent_usd([d]) if d.exists() else 0.0
                cap_dir = cap_total - (sum(spent.values()) - own)
                s = sa.replay_round(run, inputs[r], r, d, cap_dir)
                volume.commit()
                print(f"STAGE A {k} round {r}: {s['status']} | calls {s.get('calls')} | "
                      f"greedy overlap {s.get('greedy_top100_overlap')} | ${s['cost']['usd_estimate']:.4f} | "
                      f"stage total ${sum(sa.stage_spent(runners, root).values()):.4f} / ${cap_total:.2f}"
                      + (f" | {s.get('error')}" if s["status"] != "accepted" else ""), flush=True)
    finally:
        volume.commit()
        locks.pop("stage_a", None)
    print(sa.summarize(root))
