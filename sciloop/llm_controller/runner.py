"""LLMExperimentRunner: the existing ExperimentRunner with an LLM-planned selection stage.

Only `_select_and_reveal` (the acquisition decision) and the round validation
hook are replaced. Pool inference, oracle reveal, training, round
validation, completion markers, resume and backup are inherited unchanged.

Selection stage for round r (all files under round_XX/llm/ are written once):
   1  pool_predictions.csv (r = 1: initial_unlabeled_pool.csv; r >= 2: inference
      with ensemble r-1, reused on resume via llm/predictions.json)
   2  RevealedHistory from Oracle.revealed_lookup() (seed + completed rounds)
   3  state.json  <- build_state(...); audit (IDs, forbidden fields, canary rebuild)
   4  plan_validated.json exists? reuse it (never re-call the planner)
      else request_NNN/response_NNN/validator_report_NNN, up to 2 revisions
   5  allocate -> selected.csv (written BEFORE the reveal)
   6  Oracle.reveal -> revealed.csv, cumulative_labeled.csv
   7  hypothesis_verdicts.json, ledger_after.json, cost.json
Planner/API/model-identity failures abort the round before step 5 (resumable).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..loop import ExperimentError, ExperimentRunner, _write_csv
from ..oracle import Oracle, ids_digest
from ..validate import RoundValidationError, validate_round
from .allocate import AllocationShortfall, allocate
from .audit import CANARY_VALUE, audit_state, audit_text, text_violations
from .calibration import fit_seed_calibration, p_stable
from .candidates import CandidateFrame
from .dsl import FilterContext
from .evaluate import evaluate_plan
from .ledger import ledger_entries, ledger_index, load_memory
from .metadata import load_controller_metadata
from .planner import (EXCLUDED_PROVIDERS, OpenRouterPlanner, PlannerError, ScriptedPlanner, StubPlanner,
                      accepted_served_models, reply_from_log, scripted_c0_plan)
from .consistency import consistency_audit, critical_flags, selection_preview
from .prompts import SYSTEM_PROMPT, prompt_sha256, render_user_message
from .schema import api_schema, schema_sha256
from .state import (SCHEMA_VERSION, LeakageError, RevealedHistory, build_state, family_status, state_bytes,
                    state_sha256)
from .validate_plan import validate_plan

BASELINE_POLICIES = ("greedy", "random", "uncertainty", "hybrid")
RULE = "llm_controller"
SELECTED_COLUMNS = ["material_id", "predicted_e_above_hull", "uncertainty", "hypothesis_id",
                    "slot_in_hypothesis", "ranking_key", "ranking_score", "overflow", "fallback",
                    "greedy_rank", "surrogate_p_stable"]


class RoundAborted(ExperimentError):
    """The planner could not be used this round; nothing was selected or revealed."""


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    base_url: str
    api_key_env: str
    reasoning_effort: str
    provider_prefs: dict
    max_tokens: int
    max_tokens_retry: int
    max_revisions: int
    min_quota: int
    min_n: int
    verdict_alpha: float
    wilson_conf: float
    calibration_nu: float
    metadata_csv: Path
    metadata_sha256: str
    seed_predictions_csv: str
    pricing: dict
    dry_run_max_usd: float
    campaign_max_usd: float
    model_snapshot: str | None = None
    request_timeout_s: float = 600.0        # OpenAI-client timeout per request; optional [llm] key (Carbon: 1800)
    allow_anthropic: bool = False           # optional [llm] key; true only in the Fable config (user decision)

    @classmethod
    def from_config(cls, cfg) -> "LLMSettings":
        if "llm" not in cfg.extensions:
            raise ExperimentError(f"{cfg.source}: no [llm] table; use configs/sciloop_llm.toml")
        x = dict(cfg.extensions["llm"])
        meta = Path(x["metadata_csv"])
        if not meta.is_absolute():
            meta = Path(cfg.source).resolve().parent.parent / meta   # relative to the repository root
        return cls(provider=x["provider"], model=x["model"], base_url=x["base_url"], api_key_env=x["api_key_env"],
                   reasoning_effort=x["reasoning_effort"], provider_prefs=dict(x["provider_prefs"]),
                   max_tokens=int(x["max_tokens"]), max_tokens_retry=int(x["max_tokens_retry"]),
                   max_revisions=int(x["max_revisions"]), min_quota=int(x["min_quota"]), min_n=int(x["min_n"]),
                   verdict_alpha=float(x["verdict_alpha"]), wilson_conf=float(x["wilson_conf"]),
                   calibration_nu=float(x["calibration_nu"]), metadata_csv=meta,
                   metadata_sha256=x["metadata_sha256"], seed_predictions_csv=x["seed_predictions_csv"],
                   pricing=dict(x["pricing"]),
                   dry_run_max_usd=float(x["spend"]["dry_run_max_usd"]),
                   campaign_max_usd=float(x["spend"]["campaign_max_usd"]),
                   model_snapshot=x.get("model_snapshot"),
                   request_timeout_s=float(x.get("request_timeout_s", 600.0)),
                   allow_anthropic=x.get("allow_anthropic", False))

    @property
    def excluded_providers(self) -> tuple:
        return () if self.allow_anthropic else EXCLUDED_PROVIDERS

    def __post_init__(self):
        if self.provider != PROVIDER:
            raise ExperimentError(f"[llm].provider is {self.provider!r}; only {PROVIDER!r} is implemented "
                                  f"(no other provider and no fallback)")
        rates = self.pricing.get("rates") or []
        if not rates or any(set(RATE_KEYS) - set(r) for r in rates):
            raise ExperimentError(f"[llm.pricing] needs [[llm.pricing.rates]] entries with {RATE_KEYS}")
        if self.model.startswith("openrouter/") or self.model in ("auto", "openrouter/free"):
            raise ExperimentError(f"[llm].model {self.model!r} is an automatic router; configure one model")
        if self.provider_prefs.get("require_parameters") is not True:
            raise ExperimentError("[llm.provider_prefs].require_parameters must be true (structured outputs)")
        if len(self.provider_prefs.get("only") or []) != 1 or self.provider_prefs.get("allow_fallbacks") is not False:
            raise ExperimentError("[llm.provider_prefs] must pin exactly one provider (only = [...]) with "
                                  "allow_fallbacks = false, so the serving provider is reproducible")
        only = [str(x).lower() for x in self.provider_prefs.get("only") or []]
        ignore = {str(x).lower() for x in self.provider_prefs.get("ignore") or []}
        if self.allow_anthropic not in (False, True):
            raise ExperimentError("[llm].allow_anthropic must be a boolean")
        if self.allow_anthropic and not self.model.startswith("anthropic/"):
            raise ExperimentError("[llm].allow_anthropic = true is only for an anthropic/* model")
        for banned in self.excluded_providers:
            if self.model.lower().startswith(banned + "/") or (self.model_snapshot or "").lower().startswith(
                    banned + "/") or self.pricing.get("model", "").lower().startswith(banned + "/"):
                raise ExperimentError(f"[llm].model {self.model!r}: {banned} models are excluded")
            if any(p == banned or p.startswith(banned + "/") for p in only):
                raise ExperimentError(f"[llm.provider_prefs].only {only}: provider {banned!r} is excluded")
            if banned not in ignore:
                raise ExperimentError(f"[llm.provider_prefs].ignore must list {banned!r} (explicit exclusion)")
        if self.model_snapshot is not None and not (
                self.model_snapshot.startswith(self.model + "-") and len(self.model_snapshot) > len(self.model) + 1):
            raise ExperimentError(f"[llm].model_snapshot {self.model_snapshot!r} is not a dated snapshot of "
                                  f"{self.model!r}")
        if not 60.0 <= self.request_timeout_s <= 3000.0:
            raise ExperimentError(f"[llm].request_timeout_s {self.request_timeout_s} outside [60, 3000] s")
        if self.pricing.get("model") != self.model:
            raise ExperimentError(f"[llm.pricing] is for {self.pricing.get('model')!r}, but the configured "
                                  f"model is {self.model!r}; update the pricing table with the model")


PROVIDER = "openrouter"
CHARS_PER_TOKEN_BOUND = 1.5   # spend pre-check: below the 1.78 chars/token measured in S1 (conservative)
RATE_KEYS = ("from", "through", "input", "output", "cached_input")   # USD per 1M tokens; dates inclusive


def rate_for(pricing: dict, day: str) -> dict:
    """Price row in force on `day` (YYYY-MM-DD, UTC). Outside every row: the highest rates (conservative)."""
    for r in pricing["rates"]:
        if str(r["from"]) <= day <= str(r["through"]):
            return dict(r)
    return max(pricing["rates"], key=lambda r: (r["output"], r["input"]))


def call_rate(pricing: dict, day: str) -> dict:
    nxt = (datetime.date.fromisoformat(day) + datetime.timedelta(days=1)).isoformat()
    rows = (rate_for(pricing, day), rate_for(pricing, nxt))
    return {k: max(float(r[k]) for r in rows) for k in ("input", "output", "cached_input")}


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def make_planner(kind: str, s: LLMSettings):
    if kind == "openrouter":
        today = rate_for(s.pricing, _today())
        return OpenRouterPlanner(s.model, s.max_tokens, base_url=s.base_url, api_key_env=s.api_key_env,
                                 reasoning_effort=s.reasoning_effort, provider_prefs=s.provider_prefs,
                                 max_rates={k: float(today[k]) for k in ("input", "output", "cached_input")},
                                 snapshot=s.model_snapshot, timeout_s=s.request_timeout_s,
                                 excluded_providers=s.excluded_providers)
    if kind == "scripted":
        return ScriptedPlanner()
    if kind == "stub":
        return StubPlanner(lambda ctx: scripted_c0_plan(ctx["state"]))
    raise ExperimentError(f"unknown planner {kind!r}")


def _dump(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=False, ensure_ascii=True, allow_nan=False, default=str)


def write_once(path: Path, obj=None, *, text: str | None = None, data: bytes | None = None) -> None:
    """Write a file atomically; if it exists, require identical content (never overwrite)."""
    if data is None:
        data = (text if text is not None else _dump(obj)).encode()
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ExperimentError(f"{path} exists with different content; refusing to overwrite")
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _next_index(llm_dir: Path) -> int:
    return len(list(llm_dir.glob("request_*.json"))) + 1


# Files that end a planning session: the next run starts a new append-only session after them.
TERMINAL_MARKERS = ("abort_", "planning_failed_", "consistency_failed_")
# Fields of a logged request that must match for its logged response to be reused on resume.
REQUEST_KEYS = ("attempt", "planner", "configured_model", "state_sha256", "system_prompt_sha256", "schema_sha256",
                "max_tokens", "kind", "body")
_TOKEN = re.compile(r"[A-Za-z0-9_.:+-]+")


def session_start(llm_dir: Path) -> int:
    """First request index of the current planning session (after the last terminal marker)."""
    idx = [int(f.stem.rsplit("_", 1)[1]) for pre in TERMINAL_MARKERS for f in Path(llm_dir).glob(f"{pre}*.json")]
    return max(idx) + 1 if idx else 1


class LLMExperimentRunner(ExperimentRunner):
    def __init__(self, cfg, policy: str, *, planner=None, metadata=None, **kw):
        if policy in BASELINE_POLICIES:
            raise ExperimentError(f"{policy!r} is a completed baseline; the controller never runs it")
        pol = cfg.policy(policy)
        if pol.rule != RULE:
            raise ExperimentError(f"policy {policy!r} has rule {pol.rule!r}, not {RULE!r}")
        kw.pop("validate_fn", None)
        super().__init__(cfg, policy, validate_fn=self._validate, **kw)
        self.settings = LLMSettings.from_config(cfg)
        self.replicate = int(pol.replicate)
        self.variant = pol.variant
        if planner is not None and planner.kind != pol.planner:
            raise ExperimentError(f"policy {policy!r} is configured for planner {pol.planner!r}, "
                                  f"got {planner.kind!r}")
        self.planner = planner or make_planner(pol.planner, self.settings)
        self._metadata = metadata
        self._dry_run_dir = None
        self._dry_run_cap = self.settings.dry_run_max_usd
        self._seed_pred = None
        self._calibration = None

    # -- inputs --------------------------------------------------------------
    @property
    def metadata(self) -> pd.DataFrame:
        if self._metadata is None:
            self._metadata = load_controller_metadata(self.settings.metadata_csv, self.settings.metadata_sha256)
        return self._metadata

    @property
    def tau(self) -> float:
        return self.cfg.budget.stability_threshold

    def seed_predictions(self) -> pd.DataFrame:
        """Pretrained-ensemble mu/sigma for the seed materials (label-free file)."""
        if self._seed_pred is None:
            p = self.cfg.paths.p(self.settings.seed_predictions_csv)
            df = pd.read_csv(p, dtype={"material_id": str})
            df = df[df.material_id.isin(self.seed_ids)].reset_index(drop=True)
            if set(df.material_id) != set(self.seed_ids):
                raise ExperimentError(f"{p} lacks predictions for some seed materials")
            self._seed_pred = df[["material_id", "predicted_e_above_hull", "uncertainty"]]
        return self._seed_pred

    def calibration(self, persist: bool = True) -> dict:
        """Seed-only Student-t calibration; fitted once, re-verified on resume."""
        if self._calibration is None:
            sp = self.seed_predictions().set_index("material_id")
            seed_labels = {m: v for m, v in self.oracle.revealed_lookup().items() if m in self.seed_ids}
            ids = sorted(seed_labels)
            res = np.array([seed_labels[m] for m in ids]) - sp.loc[ids, "predicted_e_above_hull"].to_numpy()
            cal = fit_seed_calibration(res, sp.loc[ids, "uncertainty"].to_numpy(), self.settings.calibration_nu)
            path = self.exp_dir / "seed_calibration.json"
            if persist:
                if path.exists():
                    old = json.loads(path.read_text())
                    if any(abs(old[k] - cal[k]) > 1e-9 for k in ("a", "kappa", "nu")):
                        raise ExperimentError(f"{path} differs from the recomputed seed calibration")
                    cal = old
                else:
                    self.exp_dir.mkdir(parents=True, exist_ok=True)
                    write_once(path, cal)
            self._calibration = cal
        return self._calibration

    def llm_dir(self, r: int) -> Path:
        return self.round_dir(r) / "llm"

    def _round_selections(self, r: int) -> list:
        return [(q, pd.read_csv(self.round_dir(q) / "selected.csv", dtype={"material_id": str}))
                for q in range(1, r)]

    def _history(self, r: int, revealed_lookup: dict) -> RevealedHistory:
        return RevealedHistory.build(revealed_lookup, self.seed_predictions(), self._round_selections(r),
                                     self.metadata, self.seed_ids)

    def _memory(self, r: int) -> tuple:
        return load_memory(self.llm_dir(r - 1) if r > 1 else None)

    def _context(self, frame: CandidateFrame, history: RevealedHistory) -> FilterContext:
        return FilterContext(queried_chemsys=history.queried_chemsys(), hit_chemsys=history.hit_chemsys(self.tau))

    def _family_status(self, r, frame, history) -> dict:
        """Earlier rounds' validated plans and picks (round_q/llm/plan_validated.json, selected.csv; q < r)
        re-applied to the current pool. Label-free; see state.family_status."""
        prior = [(q, json.loads((self.llm_dir(q) / "plan_validated.json").read_text())["plan"], sel)
                 for q, sel in self._round_selections(r)]
        return family_status(frame, self._context(frame, history), prior, replicate=self.replicate,
                             round_number=r, batch_size=self.cfg.budget.acquisition_size)

    def _state(self, r, frame, history, ledger, notebook, schema_version: str = SCHEMA_VERSION) -> dict:
        b = self.cfg.budget
        fam = self._family_status(r, frame, history) if schema_version == SCHEMA_VERSION else None
        return build_state(frame=frame, history=history, round_number=r, rounds_total=b.n_rounds,
                           batch_size=b.acquisition_size, oracle_budget=b.oracle_budget, tau=self.tau,
                           ledger=ledger, notebook=notebook, variant=self.variant, family=fam,
                           schema_version=schema_version)

    # -- stage 1: pool predictions -----------------------------------------------
    def _pool_predictions(self, r: int, rd: Path, queried: set) -> pd.DataFrame:
        cfg = self.cfg
        out = rd / "pool_predictions.csv"
        marker = self.llm_dir(r) / "predictions.json"
        if r == 1:
            pool = pd.read_csv(cfg.paths.p(cfg.paths.initial_pool_csv), dtype={"material_id": str})
            if set(pool.material_id) & queried or len(pool) != cfg.budget.candidate_pool - len(queried):
                raise ExperimentError("initial pool inconsistent with seed")
            pp = pool[["material_id", "predicted_e_above_hull", "uncertainty"]]
            if not out.exists():
                _write_csv(out, pp)
        elif marker.exists() and out.exists() and (rd / "ensemble_predictions.npy").exists():
            m = json.loads(marker.read_text())
            if m["npy_sha256"] != _sha(rd / "ensemble_predictions.npy") or m["csv_sha256"] != _sha(out):
                raise ExperimentError(f"{rd}: stored pool predictions changed")
            print("Pool predictions already computed; reusing", flush=True)
        else:
            pool_ids = [mid for mid in self.wbm.ids if mid not in queried]
            if len(pool_ids) != len(self.wbm.ids) - len(queried):
                raise ExperimentError("queried IDs missing from WBM ID list")
            prev = self.checkpoint_dir(r - 1)
            preds = np.asarray(self.predict_fn(
                [prev / f"model_{m}.pt" for m in range(cfg.model.ensemble_size)], pool_ids), dtype=np.float32)
            _write_csv(out, pd.DataFrame({"material_id": pool_ids, "predicted_e_above_hull": preds.mean(axis=0),
                                          "uncertainty": preds.std(axis=0)}))
            tmp = rd / "ensemble_predictions.npy.tmp.npy"
            np.save(tmp, preds)
            tmp.replace(rd / "ensemble_predictions.npy")
            write_once(marker, {"npy_sha256": _sha(rd / "ensemble_predictions.npy"), "csv_sha256": _sha(out),
                                "n": len(pool_ids), "ids_sha256": ids_digest(pool_ids)})
            self._commit()
        # Read back: selection and replay both use the stored CSV values.
        return pd.read_csv(out, dtype={"material_id": str})

    # -- state + audit -------------------------------------------------------------
    def _audited_state(self, r, frame, revealed_lookup, ledger, notebook, out_dir: Path) -> tuple:
        history = self._history(r, revealed_lookup)
        state = self._state(r, frame, history, ledger, notebook)
        canary_id = str(frame.ids[0])           # an unrevealed candidate

        def canary_rebuild():
            planted = dict(self.oracle_lookup)
            planted[canary_id] = CANARY_VALUE
            o = Oracle(planted, Path(os.devnull), self.seed_ids)
            o.mark_previously_revealed(sorted(revealed_lookup))
            return self._state(r, frame, self._history(r, o.revealed_lookup()), ledger, notebook)

        report = audit_state(state, history_ids=set(history.df.material_id),
                             oracle_revealed_ids=set(revealed_lookup), canary_rebuild=canary_rebuild)
        report["canary_material_is_unrevealed"] = canary_id not in revealed_lookup
        write_once(out_dir / "state.json", data=state_bytes(state))
        write_once(out_dir / "state.sha256", text=state_sha256(state) + "\n")
        write_once(out_dir / "audit_report.json", report)
        return state, history

    # -- planning ------------------------------------------------------------------
    def _reuse_or_call(self, out_dir: Path, n: int, req: dict, user: str, schema, max_tokens: int,
                       context: dict, r: int):
        """Return (reply, reused). A logged response for an identical logged request is reused, so a
        resume after a crash never repeats an API call that already returned. A logged request without a
        response (crash during the call) is sent again."""
        s = self.settings
        rq, rs = out_dir / f"request_{n:03d}.json", out_dir / f"response_{n:03d}.json"
        if rq.exists():
            old = json.loads(rq.read_text())
            diff = [key for key in REQUEST_KEYS if old.get(key) != json.loads(_dump(req.get(key)))]
            if diff:
                raise ExperimentError(f"{rq} differs from the request this resume would send ({diff}); "
                                      f"refusing to continue")
            if rs.exists():
                print(f"request {n:03d}: reusing the logged response (no API call)", flush=True)
                return reply_from_log(json.loads(rs.read_text())), True
            print(f"request {n:03d} was logged without a response (interrupted call); sending it again", flush=True)
            self._check_spend(out_dir, n, user, max_tokens)
        else:
            self._check_spend(out_dir, n, user, max_tokens)
            write_once(rq, req)
        try:
            reply = self.planner.call(SYSTEM_PROMPT, user, schema, max_tokens=max_tokens, context=context)
        except PlannerError as e:
            raw = getattr(e, "raw", None)
            write_once(rs, {"error": repr(e), "requested_model": s.model,
                            "served_model": (raw or {}).get("model"), "served_provider": (raw or {}).get("provider"),
                            "model_info": getattr(self.planner, "model_info", None), "date_utc": _today(),
                            "usage": {}, "raw": raw})
            write_once(out_dir / f"abort_{n:03d}.json", {"round": r, "index": n, "error_type": type(e).__name__,
                                                        "error": str(e), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            self._commit()
            raise RoundAborted(f"round {r}: planner failed ({type(e).__name__}): {e}") from e
        write_once(rs, {"requested_model": s.model if self.planner.is_llm else self.planner.model,
                        "served_model": reply.served_model, "served_provider": (reply.raw or {}).get("provider"),
                        "model_info": reply.model_info,
                        "stop_reason": reply.stop_reason, "request_id": reply.request_id,
                        "seconds": reply.seconds, "date_utc": _today(), "usage": reply.usage, "raw": reply.raw})
        return reply, False

    def _check_preview(self, preview: dict, frame) -> None:
        """The preview is built from aggregates only; prove it carries no identifier or forbidden field."""
        text = _dump(preview)
        audit_text(text, "selection preview")
        ids = set(map(str, frame.ids))
        hit = sorted({tok for tok in _TOKEN.findall(text) if tok in ids})
        if hit:
            raise LeakageError(f"selection preview contains material identifiers {hit[:3]}")

    def _plan(self, r: int, state: dict, frame, ctx, ledger, notebook, out_dir: Path) -> dict:
        """Plan, validate, allocate and audit; accept only a valid plan without critical consistency flags
        (revisable planners). At most 1 + max_revisions calls per session; one of them may be the
        selection-preview revision. Fails closed (planning_failed_/consistency_failed_NNN.json): nothing is
        selected or revealed, and rerunning resumes with a new append-only session."""
        s = self.settings
        final = out_dir / "plan_validated.json"
        sha = state_sha256(state)
        if final.exists():
            rec = json.loads(final.read_text())
            if rec["state_sha256"] != sha:
                raise ExperimentError(f"{final} was made for a different state")
            print("Validated plan exists; reusing it (planner not called)", flush=True)
            return rec
        k = self.cfg.budget.acquisition_size
        idx = ledger_index(ledger)
        schema = api_schema()
        gate = bool(getattr(self.planner, "consistency_gate", self.planner.is_llm))
        revisions_allowed = s.max_revisions if self.planner.kind != "scripted" else 0
        start = session_start(out_dir)
        max_tokens = s.max_tokens
        prev_plan = prev_report = prev_preview = None
        attempts, accepted, plan, last_audit = [], None, None, None
        preview_index, had_critical = None, False
        for attempt in range(revisions_allowed + 1):
            n = start + attempt
            user = render_user_message(state, min_quota=s.min_quota, min_n=s.min_n, previous_plan=prev_plan,
                                       validator_report=prev_report, selection_preview=prev_preview)
            audit_text(SYSTEM_PROMPT + "\n" + user, f"round {r} request {n}")
            req = {"index": n, "attempt": attempt, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "planner": self.planner.kind, "configured_model": s.model, "state_sha256": sha,
                   "system_prompt_sha256": prompt_sha256(), "schema_sha256": schema_sha256(),
                   "max_tokens": max_tokens, "kind": "selection_preview_revision" if prev_preview else
                   ("revision" if prev_plan is not None or attempt else "initial")}
            if isinstance(self.planner, OpenRouterPlanner):
                req["sdk_version"] = self.planner.sdk_version()
                req["body"] = self.planner.request_kwargs(SYSTEM_PROMPT, user, schema, max_tokens)
            else:
                req["body"] = {"system": SYSTEM_PROMPT, "user": user}
            context = {"state": state, "attempt": attempt, "round": r, "previous_plan": prev_plan,
                       "report": prev_report, "preview": prev_preview}
            reply, _reused = self._reuse_or_call(out_dir, n, req, user, schema, max_tokens, context, r)
            if self.planner.is_llm and reply.served_model not in accepted_served_models(s.model, s.model_snapshot):
                write_once(out_dir / f"abort_{n:03d}.json", {"round": r, "index": n,
                                                            "error_type": "ModelIdentityError",
                                                            "error": f"served {reply.served_model!r}"})
                raise RoundAborted(f"round {r}: served model {reply.served_model!r} != {s.model!r}")
            plan = None
            if reply.stop_reason not in ("end_turn", "max_tokens"):
                report = {"status": "invalid", "errors": [reply.stop_reason, (reply.raw or {}).get("stop_details")]}
            elif reply.stop_reason == "max_tokens":
                report = {"status": "invalid", "errors": ["max_tokens: output truncated"]}
                max_tokens = s.max_tokens_retry
            else:
                try:
                    plan = json.loads(reply.text or "")
                except json.JSONDecodeError as e:
                    report = {"status": "invalid", "errors": [f"response is not valid JSON: {e}"]}
                else:
                    report = validate_plan(plan, frame=frame, ctx=ctx, ledger_index=idx, k=k,
                                           min_quota=s.min_quota, replicate=self.replicate, round_number=r)
            report["index"] = n
            write_once(out_dir / f"validator_report_{n:03d}.json", report)
            attempts.append({"index": n, "status": report["status"], "served_model": reply.served_model,
                             "stop_reason": reply.stop_reason, "kind": req["kind"]})
            self._commit()
            last = attempt == revisions_allowed
            if report["status"] == "valid" or (report["status"] == "valid_with_shortfall" and last):
                picks, _ = self._allocate_or_stop({"plan": plan, "state_sha256": sha}, frame, ctx, r, out_dir)
                last_audit = self._consistency(plan, picks, frame, ctx, state, r)
                write_once(out_dir / f"consistency_audit_{n:03d}.json", last_audit)
                crit = critical_flags(last_audit)
                attempts[-1]["critical_flags"] = sorted({c["code"] for c in crit})
                if not crit or not gate:
                    accepted = n
                    break
                had_critical = True
                if preview_index is None and not last:
                    preview = selection_preview(last_audit)
                    self._check_preview(preview, frame)
                    write_once(out_dir / f"selection_preview_{n:03d}.json", preview)
                    preview_index = n
                    prev_plan, prev_report, prev_preview = plan, None, preview
                    self._commit()
                    continue
                break                                 # critical flags remain: fail closed below
            if report["status"] in ("invalid", "infeasible") and last:
                break
            prev_plan, prev_preview = plan, None
            prev_report = {k2: report.get(k2) for k2 in ("status", "errors", "feasibility")}
        if accepted is None:
            # Fail closed: no plan_validated.json, no selection, no reveal. Every request, response,
            # validator report, audit and preview stays logged; rerunning resumes this round from the same
            # saved state (rebuilt byte-identically) with a new append-only session.
            n_last = attempts[-1]["index"] if attempts else start
            marker = "consistency_failed" if had_critical else "planning_failed"
            write_once(out_dir / f"{marker}_{n_last:03d}.json",
                       {"round": r, "attempts": attempts, "state_sha256": sha, "session_start": start,
                        "selection_preview_index": preview_index,
                        "critical_flags_remaining": critical_flags(last_audit) if (had_critical and last_audit) else [],
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "action": "round stopped before selection and oracle reveal; no plan was used and no "
                                  "substitute policy was applied; rerun to resume"})
            self._commit()
            why = ("critical consistency flags remained after the selection-preview revision"
                   if had_critical else f"no valid plan ({[a['status'] for a in attempts]})")
            raise RoundAborted(f"round {r}: {why} after {len(attempts)} call(s); stopped before selection, "
                               f"no labels revealed; rerun the same command to resume from the saved state")
        rec = {"round": r, "policy": self.name, "replicate": self.replicate, "status": "accepted",
               "accepted_index": accepted, "attempts": attempts, "revision_calls": max(0, len(attempts) - 1),
               "session_start": start, "consistency_gate": gate, "selection_preview_index": preview_index,
               "planner": self.planner.kind, "configured_model": s.model if self.planner.is_llm else self.planner.model,
               "state_sha256": sha, "system_prompt_sha256": prompt_sha256(), "schema_sha256": schema_sha256(),
               "plan": plan}
        write_once(final, rec)
        self._commit()
        return rec

    def _final_audit(self, rec, picks, frame, ctx, state, r: int, out_dir: Path) -> dict:
        """Audit of the accepted plan; must equal the audit that accepted it, with no critical flag left."""
        audit = self._consistency(rec["plan"], picks, frame, ctx, state, r)
        stored = Path(out_dir) / f"consistency_audit_{rec['accepted_index']:03d}.json"
        if stored.exists() and _dump(audit) != stored.read_text():
            raise ExperimentError(f"{stored} does not match the recomputed audit of the accepted plan")
        if rec.get("consistency_gate") and critical_flags(audit):
            raise RoundAborted(f"round {r}: accepted plan has critical consistency flags; stopped before selection")
        write_once(Path(out_dir) / "consistency_audit.json", audit)       # pre-selection, label-free
        return audit

    # -- selection stage (overrides the base rule-based selection) -------------
    def _select_and_reveal(self, r: int, rd: Path, queried: set) -> list:
        cfg, k = self.cfg, self.cfg.budget.acquisition_size
        llm = self.llm_dir(r)
        llm.mkdir(parents=True, exist_ok=True)
        cal = self.calibration()
        pool_df = self._pool_predictions(r, rd, queried)
        frame = CandidateFrame.build(pool_df, self.metadata)
        revealed_lookup = self.oracle.revealed_lookup()
        if set(revealed_lookup) != set(queried):
            raise LeakageError("oracle revealed set != queried set at selection time")
        ledger, notebook = self._memory(r)
        state, history = self._audited_state(r, frame, revealed_lookup, ledger, notebook, llm)
        ctx = self._context(frame, history)
        rec = self._plan(r, state, frame, ctx, ledger, notebook, llm)

        picks, alloc = self._allocate_or_stop(rec, frame, ctx, r, llm)
        audit = self._final_audit(rec, picks, frame, ctx, state, r, llm)
        picks["surrogate_p_stable"] = p_stable(picks.predicted_e_above_hull, picks.uncertainty, cal, self.tau)
        alloc["plan_status"] = rec["status"]
        alloc["planner"] = rec.get("planner")                    # D10: C0 (scripted, pre-registered) is
        alloc["consistency_gate"] = bool(rec.get("consistency_gate"))   # audited but never gated
        selected = picks[SELECTED_COLUMNS].copy()
        selected["round"] = r
        selected["policy"] = self.name
        sel_ids = selected.material_id.astype(str).tolist()
        if len(set(sel_ids)) != k or set(sel_ids) & queried:
            raise ExperimentError("selection has duplicates or overlaps queried set")
        write_once(llm / "allocation_report.json", alloc)
        if (rd / "selected.csv").exists():
            old = pd.read_csv(rd / "selected.csv", dtype={"material_id": str}).material_id.tolist()
            if old != sel_ids:
                raise ExperimentError(f"{rd}/selected.csv exists with a different selection")
        _write_csv(rd / "selected.csv", selected)          # saved BEFORE any label is read

        revealed = self.oracle.reveal(sel_ids, policy=self.name, round_number=r,
                                      source=f"llm_controller planner={self.planner.kind} round {r}")
        _write_csv(rd / "revealed.csv", revealed)
        cumulative_ids = sorted(queried | set(sel_ids))
        lookup = self.oracle.revealed_lookup()
        _write_csv(rd / "cumulative_labeled.csv", pd.DataFrame({
            "material_id": cumulative_ids, "oracle_target": [lookup[m] for m in cumulative_ids]}))

        # Evaluate from the stored CSV (exactly what the replay in validation reads).
        stored = pd.read_csv(rd / "selected.csv", dtype={"material_id": str})
        verdicts = self._evaluate(rec["plan"], stored, dict(zip(revealed.material_id, revealed.oracle_target)))
        write_once(llm / "hypothesis_verdicts.json", verdicts)
        write_once(llm / "ledger_after.json", ledger + ledger_entries(r, rec["plan"], verdicts, audit))
        cost = self._cost(llm)
        cost["campaign_usd_through_round"] = self.spent_usd(
            [self.llm_dir(q) for q in range(1, r + 1)])
        cost["campaign_cap_usd"] = self.settings.campaign_max_usd
        write_once(llm / "cost.json", cost)
        print(f"Selected {k} | plan {rec['status']} | overflow {int(picks.overflow.sum())} | "
              f"hits {verdicts['round_hits']}", flush=True)
        return sel_ids

    def _allocate_or_stop(self, rec, frame, ctx, r: int, out_dir: Path) -> tuple:
        """Allocate the accepted plan; if it cannot fill the batch, stop before selected.csv and any
        reveal. The validated plan, requests, responses and reports stay; nothing is substituted."""
        try:
            return allocate(rec["plan"], frame, ctx, k=self.cfg.budget.acquisition_size,
                            replicate=self.replicate, round_number=r)
        except AllocationShortfall as e:
            write_once(Path(out_dir) / "allocation_failed.json",       # deterministic: same on every retry
                       {"round": r, "error": str(e), "report": e.report, "state_sha256": rec["state_sha256"],
                        "action": "stopped before selected.csv and oracle reveal; no greedy fallback"})
            self._commit()
            raise RoundAborted(f"round {r}: {e}; stopped before selection, no labels revealed") from e

    def _consistency(self, plan, picks, frame, ctx, state, r: int) -> dict:
        audit = consistency_audit(plan, picks, frame, ctx, state=state, k=self.cfg.budget.acquisition_size,
                                  min_n=self.settings.min_n, replicate=self.replicate, round_number=r,
                                  conf=self.settings.wilson_conf)
        for h in audit["hypotheses"]:
            for f in h["flags"]:
                print(f"consistency audit round {r} {h['id']}: {f['code']}: {f['detail']}", flush=True)
        return audit

    def _evaluate(self, plan, selected: pd.DataFrame, y: dict) -> dict:
        p = selected.copy()
        p["y"] = [float(y[m]) for m in p.material_id.astype(str)]
        s = self.settings
        return evaluate_plan(plan, p, tau=self.tau, min_n=s.min_n, alpha=s.verdict_alpha, conf=s.wilson_conf)

    # -- API spend control ------------------------------------------------------
    def _spend_scope(self, out_dir: Path) -> tuple:
        """(directories whose responses count, cap in USD). A plan-only dry run counts its own
        directory against the dry-run cap; a campaign counts every round of the experiment."""
        if self._dry_run_dir is not None and Path(out_dir) == self._dry_run_dir:
            return [Path(out_dir)], self._dry_run_cap
        return sorted(self.exp_dir.glob("round_*/llm")), self.settings.campaign_max_usd

    def spent_usd(self, dirs) -> float:
        return round(sum(self._cost(d)["usd_estimate"] for d in dirs if Path(d).exists()), 6)

    def worst_case_call_usd(self, user: str, max_tokens: int) -> float:
        """Upper bound for one call: every prompt token uncached (CHARS_PER_TOKEN_BOUND = 1.5 characters per
        token; S1 measured 1.78 for qwen/qwen4-max,
        conservative) and the full max_tokens billed as output (thinking counts toward
        max_output_tokens), at the higher of the rates in force today and tomorrow (UTC), so a
        call that crosses a price change is still covered."""
        p = call_rate(self.settings.pricing, _today())
        in_tokens = (len(SYSTEM_PROMPT) + len(user) + len(json.dumps(api_schema()))) / CHARS_PER_TOKEN_BOUND
        return (in_tokens * p["input"] + max_tokens * p["output"]) / 1e6

    def _check_spend(self, out_dir: Path, n: int, user: str, max_tokens: int) -> None:
        if not self.planner.is_llm:
            return
        dirs, cap = self._spend_scope(out_dir)
        spent = self.spent_usd(dirs)
        worst = self.worst_case_call_usd(user, max_tokens)
        if spent + worst > cap:
            write_once(out_dir / f"abort_{n:03d}.json", {
                "error_type": "SpendCapExceeded", "spent_usd": spent, "worst_case_next_call_usd": round(worst, 4),
                "cap_usd": cap, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "error": "API spend cap would be exceeded; no request sent"})
            self._commit()
            raise RoundAborted(f"API spend cap: spent ${spent:.4f} + worst-case next call ${worst:.4f} "
                               f"> cap ${cap:.2f}; no request sent")

    def _cost(self, llm: Path) -> dict:
        """Tokens and USD of every logged response, each priced at the rate in force on its UTC date
        (reasoning tokens billed as output; cached prompt tokens at the caching rate). The provider's
        own reported cost (OpenRouter usage.cost) is summed too; usd_estimate is the larger of the two."""
        keys = ("input_tokens", "cached_input_tokens", "output_tokens", "thinking_tokens")
        tot = {k: 0 for k in keys}
        secs, calls, usd, reported, rates_used = 0.0, 0, 0.0, 0.0, set()
        for f in sorted(llm.glob("response_*.json")):
            r = json.loads(f.read_text())
            calls += 1
            secs += float(r.get("seconds") or 0)
            u = {k: int((r.get("usage") or {}).get(k) or 0) for k in keys}
            rate = rate_for(self.settings.pricing, r.get("date_utc") or "")
            rates_used.add(f"{rate['from']}..{rate['through']}")
            usd += (u["input_tokens"] * rate["input"] + u["cached_input_tokens"] * rate["cached_input"]
                    + (u["output_tokens"] + u["thinking_tokens"]) * rate["output"]) / 1e6
            reported += float((r.get("usage") or {}).get("reported_cost_usd") or 0.0)
            for k in keys:
                tot[k] += u[k]
        return {"calls": calls, "tokens": tot, "usd_computed": round(usd, 6), "usd_reported": round(reported, 6),
                "usd_estimate": round(max(usd, reported), 6), "api_seconds": round(secs, 2),
                "provider": self.settings.provider, "model": self.settings.model,
                "rate_periods_used": sorted(rates_used), "pricing_usd_per_mtok": self.settings.pricing}

    # -- validation hook: base checks + deterministic replay ----------------------
    def _validate(self, rd, *, round_number, policy, rule, prior_queried, oracle_lookup, cfg, **kw):
        validate_round(rd, round_number=round_number, policy=policy, rule=rule, prior_queried=prior_queried,
                       oracle_lookup=oracle_lookup, cfg=cfg, reproduce_selection=False, **kw)
        replay_round(self, Path(rd), round_number, prior_queried, oracle_lookup)

    # -- S1: plan only (no reveal, no training, no writes to the experiment) ------
    def plan_only(self, out_dir: Path, max_usd: float | None = None) -> dict:
        """Round-1 state, audit and planning into `out_dir`; dry-run allocation summary. No reveal.

        API spend is capped at min(max_usd, [llm.spend].dry_run_max_usd)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cap = self.settings.dry_run_max_usd
        self._dry_run_cap = cap if max_usd is None else min(float(max_usd), cap)
        self._dry_run_dir = out_dir
        queried = set(self.seed_ids)
        pool = pd.read_csv(self.cfg.paths.p(self.cfg.paths.initial_pool_csv), dtype={"material_id": str})
        pp = pool[["material_id", "predicted_e_above_hull", "uncertainty"]]
        if set(pp.material_id) & queried or len(pp) != self.cfg.budget.candidate_pool - len(queried):
            raise ExperimentError("initial pool inconsistent with seed")
        frame = CandidateFrame.build(pp, self.metadata)
        revealed_lookup = self.oracle.revealed_lookup()
        state, history = self._audited_state(1, frame, revealed_lookup, [], "", out_dir)
        ctx = self._context(frame, history)
        rec = self._plan(1, state, frame, ctx, [], "", out_dir)
        picks, alloc = self._allocate_or_stop(rec, frame, ctx, 1, out_dir)
        audit = self._final_audit(rec, picks, frame, ctx, state, 1, out_dir)
        summary = {"plan_status": rec["status"], "allocation": alloc,
                   "calls": len(rec["attempts"]), "revision_calls": rec["revision_calls"],
                   "selection_preview_index": rec.get("selection_preview_index"),
                   "critical_flags": audit["critical"],
                   "consistency_flags": audit["flag_codes"],
                   "plan_greedy_topk_overlap": audit["plan_greedy_topk_overlap"],
                   "picks_per_hypothesis": picks.hypothesis_id.value_counts().sort_index().to_dict(),
                   "mean_mu_of_picks": float(picks.predicted_e_above_hull.mean()),
                   "note": "dry run: no labels revealed, no selection written to any experiment"}
        write_once(out_dir / "dry_run_summary.json", summary)
        write_once(out_dir / "cost.json", self._cost(out_dir))
        return summary


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _request_user(body: dict) -> str | None:
    if "user" in body:
        return body["user"]
    return next((m["content"] for m in body.get("messages") or [] if m.get("role") == "user"), None)


def replay_planning_session(runner: LLMExperimentRunner, llm: Path, state: dict, frame, ctx, r: int) -> list:
    """Every per-attempt consistency audit, selection preview and preview-revision request must
    re-derive exactly from the logged plan, the stored state and the candidate frame."""
    errs, s = [], runner.settings
    for fa in sorted(llm.glob("consistency_audit_*.json")):
        n = int(fa.stem.rsplit("_", 1)[1])
        try:
            plan = json.loads(reply_from_log(json.loads((llm / f"response_{n:03d}.json").read_text())).text or "")
            picks, _ = allocate(plan, frame, ctx, k=runner.cfg.budget.acquisition_size,
                                replicate=runner.replicate, round_number=r)
        except Exception as e:  # noqa: BLE001
            errs.append(f"{fa.name}: cannot rebuild the audited plan ({e!r})")
            continue
        audit = consistency_audit(plan, picks, frame, ctx, state=state, k=runner.cfg.budget.acquisition_size,
                                  min_n=s.min_n, replicate=runner.replicate, round_number=r, conf=s.wilson_conf)
        if _dump(audit) != fa.read_text():
            errs.append(f"{fa.name} does not replay")
            continue
        fp = llm / f"selection_preview_{n:03d}.json"
        if fp.exists():
            preview = selection_preview(audit)
            if _dump(preview) != fp.read_text():
                errs.append(f"{fp.name} does not replay")
            nxt = llm / f"request_{n + 1:03d}.json"
            if nxt.exists():
                user = render_user_message(state, min_quota=s.min_quota, min_n=s.min_n, previous_plan=plan,
                                           selection_preview=preview)
                if _request_user(json.loads(nxt.read_text())["body"]) != user:
                    errs.append(f"{nxt.name}: preview-revision request does not replay")
    return errs


def replay_round(runner: LLMExperimentRunner, rd: Path, r: int, prior_queried: set, oracle_lookup) -> None:
    """Re-execute the selection stage from stored inputs and require identical outputs."""
    errs = []
    llm = rd / "llm"
    need = ["state.json", "state.sha256", "audit_report.json", "plan_validated.json", "allocation_report.json",
            "consistency_audit.json", "hypothesis_verdicts.json", "ledger_after.json", "cost.json"]
    missing = [f for f in need if not (llm / f).exists()]
    if missing:
        raise RoundValidationError(f"{llm}: missing {missing}")
    state_raw = (llm / "state.json").read_bytes()
    sha = hashlib.sha256(state_raw).hexdigest()
    if (llm / "state.sha256").read_text().strip() != sha:
        errs.append("state.sha256 does not match state.json")
    rec = json.loads((llm / "plan_validated.json").read_text())
    if rec["state_sha256"] != sha:
        errs.append("plan_validated.json refers to a different state")

    # State: rebuild from the allowed inputs available before this round's reveal.
    prior_lookup = {m: oracle_lookup[m] for m in prior_queried}
    pool_df = pd.read_csv(rd / "pool_predictions.csv", dtype={"material_id": str})
    frame = CandidateFrame.build(pool_df, runner.metadata)
    history = runner._history(r, prior_lookup)
    ledger, notebook = runner._memory(r)
    # Rebuild with the schema the round was run with (S3 llm_s0 states are 1.0, without family_status).
    state = runner._state(r, frame, history, ledger, notebook,
                          schema_version=json.loads(state_raw)["schema_version"])
    if state_bytes(state) != state_raw:
        errs.append("state does not rebuild byte-identically from stored inputs")

    # Allocation replay.
    ctx = runner._context(frame, history)
    picks, _ = allocate(rec["plan"], frame, ctx, k=runner.cfg.budget.acquisition_size,
                        replicate=runner.replicate, round_number=r)
    sel = pd.read_csv(rd / "selected.csv", dtype={"material_id": str})
    if picks.material_id.tolist() != sel.material_id.tolist():
        errs.append("selection does not replay from (state inputs, plan, seeds)")
    elif picks.hypothesis_id.tolist() != sel.hypothesis_id.astype(str).tolist():
        errs.append("hypothesis tags do not replay")
    if [c for c in sel.columns if "oracle" in c]:
        errs.append("selected.csv contains oracle columns")
    audit = consistency_audit(rec["plan"], picks, frame, ctx, state=state, k=runner.cfg.budget.acquisition_size,
                              min_n=runner.settings.min_n, replicate=runner.replicate, round_number=r,
                              conf=runner.settings.wilson_conf)
    if _dump(audit) != _dump(json.loads((llm / "consistency_audit.json").read_text())):
        errs.append("consistency audit does not replay")
    if rec.get("consistency_gate") and critical_flags(audit):
        errs.append("accepted plan has critical consistency flags")
    errs += replay_planning_session(runner, llm, state, frame, ctx, r)

    # Verdicts and memory replay.
    rev = pd.read_csv(rd / "revealed.csv", dtype={"material_id": str})
    ev = runner._evaluate(rec["plan"], sel, dict(zip(rev.material_id, rev.oracle_target)))
    if _dump(ev) != _dump(json.loads((llm / "hypothesis_verdicts.json").read_text())):
        errs.append("hypothesis verdicts do not replay")
    expect = ledger + ledger_entries(r, rec["plan"], ev, audit)
    if _dump(expect) != _dump(json.loads((llm / "ledger_after.json").read_text())):
        errs.append("ledger does not replay")

    # Prompts and served model.
    for f in sorted(llm.glob("request_*.json")):
        v = text_violations(f.read_text())
        if v:
            errs.append(f"{f.name}: {v}")
    if runner.planner.is_llm:
        for f in sorted(llm.glob("response_*.json")):
            if (llm / f.name.replace("response_", "abort_")).exists():
                continue                      # aborted attempt: logged, never used for a plan
            resp = json.loads(f.read_text())
            served = resp.get("served_model")
            if served not in accepted_served_models(runner.settings.model, runner.settings.model_snapshot):
                errs.append(f"{f.name}: served model {served!r} != {runner.settings.model!r}")
    if errs:
        raise RoundValidationError(f"{rd} (controller replay):\n  - " + "\n  - ".join(errs))
