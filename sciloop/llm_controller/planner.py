"""Planners: OpenRouter (live API), stub (tests) and the scripted C0 planner.

Every planner implements
    call(system, user, schema, *, max_tokens, context) -> PlannerReply
and the runner treats them identically (same state, validation, allocation,
logging). Only OpenRouterPlanner makes network calls; `openai` and `httpx` are
imported lazily so CPU tests never need them. The API key is read from the
environment variable named in the config (Modal secret `openrouter-api-key` ->
OPENROUTER_API_KEY); it is never logged or written to disk.

Request: OpenAI-compatible Chat Completions at OpenRouter with
response_format json_schema strict=true (the plan schema), provider
preferences {require_parameters: true} so only endpoints that support every
request parameter (incl. structured outputs) are eligible, and no `models`
fallback list or auto-router: exactly one configured model.

Model identity, no fallback model:
  - preflight (no completion request, no tokens): GET /models/<model>/endpoints
    must list at least one endpoint supporting structured_outputs and
    response_format with enough max_completion_tokens and prices no higher than
    the configured rates; otherwise ModelIdentityError and nothing is sent;
  - after each call, response.model must equal the configured model exactly
    and response.provider must be one of the eligible endpoints' providers.
  Any mismatch raises ModelIdentityError; the runner logs it and aborts the
  round without selecting (resumable).

Normalized PlannerReply.stop_reason: "end_turn" (finish stop), "max_tokens"
(length), "refusal" (content_filter or a message refusal), or "other:<reason>".
Only "end_turn" replies are parsed as plans.

Normalized usage (tokens): input_tokens (uncached prompt), cached_input_tokens,
output_tokens (visible completion), thinking_tokens (reasoning), plus
reported_cost_usd (OpenRouter's own usage.cost).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field


class PlannerError(RuntimeError):
    """The planner could not produce a reply; the round aborts without selecting."""


class ModelIdentityError(PlannerError):
    def __init__(self, msg, raw=None):
        super().__init__(msg)
        self.raw = raw


class PlannerAPIError(PlannerError):
    def __init__(self, msg, raw=None):
        super().__init__(msg)
        self.raw = raw


@dataclass
class PlannerReply:
    text: str | None
    stop_reason: str
    served_model: str
    raw: dict
    usage: dict = field(default_factory=dict)
    request_id: str | None = None
    seconds: float = 0.0
    model_info: dict = field(default_factory=dict)


def _to_dict(obj):
    if isinstance(obj, dict):
        return obj
    f = getattr(obj, "model_dump", None)
    if callable(f):
        return f(mode="json", exclude_none=True)
    return json.loads(json.dumps(obj, default=lambda o: getattr(o, "__dict__", str(o))))


def accepted_served_models(model: str, version: str | None = None) -> set:
    """Served identities accepted: the configured model id, or its pinned dated snapshot
    (`[llm].model_snapshot`, e.g. qwen/qwen4-max-20261115), which OpenRouter may
    return as response.model. The snapshot is verified against the endpoint list before the call."""
    return {model} | ({version} if version else set())


def check_served_model(raw: dict, model: str, providers=None, snapshot: str | None = None,
                       excluded=None) -> str:
    excluded = EXCLUDED_PROVIDERS if excluded is None else tuple(excluded)
    served = raw.get("model")
    prov = str(raw.get("provider") or "").lower()
    if any(str(served or "").lower().startswith(b + "/") or prov == b or prov.startswith(b + "/")
           for b in excluded):
        raise ModelIdentityError(f"served model {served!r} / provider {raw.get('provider')!r} is excluded", raw)
    if served not in accepted_served_models(model, snapshot):
        raise ModelIdentityError(f"served model {served!r} is neither the configured {model!r} nor its "
                                 f"pinned snapshot {snapshot!r}", raw)
    if providers is not None and raw.get("provider") not in providers:
        raise ModelIdentityError(f"served by provider {raw.get('provider')!r}, not one of the eligible "
                                 f"structured-output endpoints {sorted(providers)}", raw)
    return served


def strict_schema_problems(schema: dict, path="$") -> list:
    """OpenAI/OpenRouter strict json_schema rules that the plan schema must meet: every object
    has additionalProperties false and lists every property as required; no keywords that
    strict mode rejects. Returns a list of problems (empty = compatible)."""
    banned = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
              "maxLength", "pattern", "minItems", "maxItems", "format", "$ref", "oneOf", "allOf", "not",
              "patternProperties", "uniqueItems", "default")
    out = []
    if not isinstance(schema, dict):
        return out
    for k in banned:
        if k in schema:
            out.append(f"{path}: keyword {k!r}")
    if schema.get("type") == "object":
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is not False:
            out.append(f"{path}: additionalProperties must be false")
        if sorted(schema.get("required") or []) != sorted(props):
            out.append(f"{path}: required must list every property")
        for k, v in props.items():
            out += strict_schema_problems(v, f"{path}.{k}")
    if "items" in schema:
        out += strict_schema_problems(schema["items"], f"{path}[]")
    for i, alt in enumerate(schema.get("anyOf") or []):
        out += strict_schema_problems(alt, f"{path}|{i}")
    return out


def normalize_openrouter(raw: dict) -> tuple:
    """(text, stop_reason, stop_details, usage, reasoning) from a chat.completion dict."""
    u = raw.get("usage") or {}
    prompt = int(u.get("prompt_tokens") or 0)
    cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    completion = int(u.get("completion_tokens") or 0)
    reasoning = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    usage = {"input_tokens": max(prompt - cached, 0), "cached_input_tokens": cached,
             "output_tokens": max(completion - reasoning, 0), "thinking_tokens": reasoning,
             "total_token_count": int(u.get("total_tokens") or 0),
             "reported_cost_usd": float(u.get("cost") or 0.0)}
    choices = raw.get("choices") or []
    if not choices:
        return None, "refusal", {"finish_reason": None, "error": raw.get("error")}, usage, None
    c = choices[0]
    msg = c.get("message") or {}
    finish = c.get("finish_reason")
    details = {"finish_reason": finish, "native_finish_reason": c.get("native_finish_reason"),
               "refusal": msg.get("refusal"), "error": c.get("error")}
    if msg.get("refusal"):
        stop = "refusal"
    elif finish == "stop":
        stop = "end_turn"
    elif finish == "length":
        stop = "max_tokens"
    elif finish == "content_filter":
        stop = "refusal"
    else:
        stop = f"other:{finish}"
    return msg.get("content") or None, stop, details, usage, msg.get("reasoning")


def reply_from_log(resp: dict) -> PlannerReply:
    """Rebuild the reply of a logged, successful response_NNN.json (resume without a new API call)."""
    raw = resp.get("raw") or {}
    text = normalize_openrouter(raw)[0] if "choices" in raw else raw.get("text")
    return PlannerReply(text=text, stop_reason=resp["stop_reason"], served_model=resp["served_model"], raw=raw,
                        usage=resp.get("usage") or {}, request_id=resp.get("request_id"),
                        seconds=float(resp.get("seconds") or 0.0), model_info=resp.get("model_info") or {})


def endpoint_snapshot(endpoint: dict) -> str | None:
    """Dated model snapshot an endpoint serves, from its name ("Alibaba | qwen/qwen4-max-20261115")."""
    name = str(endpoint.get("name") or "")
    if "|" not in name:
        return None
    return name.split("|", 1)[1].strip() or None


EXCLUDED_PROVIDERS = ("anthropic",)   # user decision 2026-12-04: never eligible, never accepted as served model/provider
# Lifted only for a config that sets [llm].allow_anthropic = true (user decision 2026-12-04: the Fable arm only).


def _provider_keys(endpoint: dict) -> set:
    """Lower-case provider identifiers of an endpoint: its provider name and the tag's provider slug."""
    return {str(endpoint.get("provider_name") or "").lower(),
            str(endpoint.get("tag") or "").split("/")[0].lower()} - {""}


def _price(v) -> float:
    return float(v or 0) * 1e6           # OpenRouter lists USD per token; config uses USD per 1M tokens


class OpenRouterPlanner:
    kind = "openrouter"
    is_llm = True
    consistency_gate = True       # critical consistency flags -> one preview revision, else fail closed

    def __init__(self, model: str, max_tokens: int, *, base_url: str, api_key_env: str = "OPENROUTER_API_KEY",
                 reasoning_effort: str = "high", provider_prefs: dict | None = None, max_rates: dict | None = None,
                 schema_name: str = "sciloop_plan", client=None, http_get=None, snapshot: str | None = None,
                 timeout_s: float = 600.0, excluded_providers=EXCLUDED_PROVIDERS):
        self.model = model
        self.snapshot = snapshot              # pinned dated snapshot; None: no snapshot check (free preview models)
        self.max_tokens = max_tokens
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort
        self.provider_prefs = dict(provider_prefs or {"require_parameters": True})
        self.max_rates = max_rates            # USD per 1M tokens: input, output, cached_input
        self.schema_name = schema_name
        self._client = client
        self._http_get = http_get
        self.model_info = None
        self.timeout_s = float(timeout_s)     # per-request client timeout ([llm].request_timeout_s)
        self.excluded_providers = tuple(excluded_providers)   # () only with [llm].allow_anthropic = true

    def _key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise PlannerAPIError(f"environment variable {self.api_key_env} is not set "
                                  f"(Modal secret openrouter-api-key not attached?)")
        return key

    @property
    def client(self):
        if self._client is None:
            import openai  # lazy: only live runs need the SDK
            # SDK retries (2) cover 408/409/429/5xx, where no completion was produced.
            self._client = openai.OpenAI(base_url=self.base_url, api_key=self._key(), max_retries=2,
                                         timeout=self.timeout_s)
        return self._client

    def http_get(self, url: str) -> dict:
        if self._http_get is not None:
            return self._http_get(url)
        import httpx
        r = httpx.get(url, headers={"Authorization": f"Bearer {self._key()}"}, timeout=30.0)
        r.raise_for_status()
        return r.json()

    def sdk_version(self) -> str | None:
        try:
            import openai
            return openai.__version__
        except ImportError:
            return None

    def request_kwargs(self, system: str, user: str, schema: dict, max_tokens: int) -> dict:
        """Exact request (logged). One model, no `models` fallback list, no tools, no sampling params."""
        return {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": self.schema_name, "strict": True, "schema": schema}},
            "max_tokens": int(max_tokens),
            "extra_body": {"provider": dict(self.provider_prefs),
                           "reasoning": {"effort": self.reasoning_effort}},
        }

    def verify_model(self, max_tokens: int | None = None) -> dict:
        """Preflight from OpenRouter's endpoint list (no completion, no tokens)."""
        max_tokens = int(max_tokens or self.max_tokens)
        try:
            d = self.http_get(f"{self.base_url}/models/{self.model}/endpoints")
        except PlannerError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ModelIdentityError(f"cannot read endpoints for {self.model!r}: {e!r}") from e
        data = (d or {}).get("data") or {}
        if data.get("id") != self.model:
            raise ModelIdentityError(f"endpoint list is for {data.get('id')!r}, not {self.model!r}", d)
        eps = data.get("endpoints") or []
        summary = [{"provider_name": e.get("provider_name"), "tag": e.get("tag"),
                    "quantization": e.get("quantization"), "context_length": e.get("context_length"),
                    "max_completion_tokens": e.get("max_completion_tokens"), "status": e.get("status"),
                    "snapshot": endpoint_snapshot(e),
                    "pricing_usd_per_mtok": {k: _price(v) for k, v in (e.get("pricing") or {}).items()
                                             if k in ("prompt", "completion", "input_cache_read")},
                    "structured_outputs": "structured_outputs" in (e.get("supported_parameters") or []),
                    "response_format": "response_format" in (e.get("supported_parameters") or [])}
                   for e in eps]
        eligible = [e for e in summary if e["structured_outputs"] and e["response_format"]
                    and (e["max_completion_tokens"] is None or e["max_completion_tokens"] >= max_tokens)]
        pinned = [str(x).lower() for x in self.provider_prefs.get("only") or []]
        if pinned:                             # pinned in config: only endpoints whose tag equals a pin exactly
            # (a tag prefix would also admit priority/flex tiers such as "google-vertex/global/priority")
            eligible = [e for e in eligible if str(e["tag"] or "").lower() in pinned]
        ignored = {str(x).lower() for x in self.provider_prefs.get("ignore") or []} | set(self.excluded_providers)
        eligible = [e for e in eligible if not _provider_keys(e) & ignored]
        info = {"model": self.model, "name": data.get("name"), "n_endpoints": len(eps), "endpoints": summary,
                "eligible_providers": sorted({e["provider_name"] for e in eligible}),
                "version": self.snapshot}
        self.model_info = info
        if not eligible:
            raise ModelIdentityError(f"{self.model!r}: no endpoint supports strict structured outputs with "
                                     f"max_tokens {max_tokens} ({len(eps)} endpoints listed); nothing sent", info)
        if self.snapshot is not None:
            drift = sorted({str(e["snapshot"]) for e in eligible if e["snapshot"] != self.snapshot})
            if drift:
                raise ModelIdentityError(f"{self.model!r}: pinned endpoint serves snapshot {drift}, not the "
                                         f"configured {self.snapshot!r}; nothing sent", info)
        if self.max_rates is not None:
            over = [e["provider_name"] for e in eligible
                    if e["pricing_usd_per_mtok"].get("prompt", 0) > self.max_rates["input"] + 1e-12
                    or e["pricing_usd_per_mtok"].get("completion", 0) > self.max_rates["output"] + 1e-12]
            if over:
                raise ModelIdentityError(f"endpoints {over} charge more than the configured [llm.pricing] "
                                         f"rates; update pricing before calling", info)
        return info

    def call(self, system, user, schema, *, max_tokens=None, context=None) -> PlannerReply:
        max_tokens = int(max_tokens or self.max_tokens)
        info = self.verify_model(max_tokens)
        kwargs = self.request_kwargs(system, user, schema, max_tokens)
        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except PlannerError:
            raise
        except Exception as e:  # noqa: BLE001
            status = getattr(e, "status_code", None)
            body = getattr(e, "body", None)
            raise PlannerAPIError(f"API call failed (HTTP {status}): {e!r}",
                                  {"status_code": status, "body": body}) from e
        raw = _to_dict(resp)
        if raw.get("error"):
            raise PlannerAPIError(f"API returned an error: {raw['error']!r}", raw)
        served = check_served_model(raw, self.model, set(info["eligible_providers"]), self.snapshot,
                                    self.excluded_providers)
        text, stop, details, usage, reasoning = normalize_openrouter(raw)
        raw["stop_details"] = details
        info = dict(info, served_provider=raw.get("provider"))
        return PlannerReply(text=text, stop_reason=stop, served_model=served, raw=raw, usage=usage,
                            request_id=raw.get("id"), seconds=round(time.perf_counter() - t0, 2),
                            model_info=info)


class StubPlanner:
    """Test planner: plan_fn(context) -> plan dict (or raw text). No network."""
    kind = "stub"
    is_llm = False

    def __init__(self, plan_fn, model: str = "stub", consistency_gate: bool = False):
        self.plan_fn = plan_fn
        self.model = model
        self.consistency_gate = consistency_gate   # tests opt in; the S2 smoke stub serves the C0 plan
        self.calls = []

    def call(self, system, user, schema, *, max_tokens=None, context=None) -> PlannerReply:
        self.calls.append(context)
        out = self.plan_fn(context)
        text = out if isinstance(out, str) else json.dumps(out)
        raw = {"model": self.model, "stop_reason": "end_turn", "text": text, "usage": {}}
        return PlannerReply(text=text, stop_reason="end_turn", served_model=self.model, raw=raw,
                            usage=raw["usage"])


# -- C0: pre-registered scripted planner -----------------------------------------
C0_RULE = {
    "version": "c0/1.0",
    "blocks": [
        "share 0.60: exploit, mu_range high 0.0, mu_asc, max_per_chemsys 2, accept_overflow; criterion hit_rate_at_least 0.8",
        "share 0.15: probe, element with most negative revealed median residual (n_revealed >= 5, residual < 0), "
        "mu_range [0.1, 0.25], mu_asc; criterion median_residual_below 0.0 (dropped if no such element)",
        "share 0.15: explore, arity 4, unqueried_chemsys, mu_range high 0.05, mu_minus_k_sigma k 1; "
        "criterion hit_rate_at_least 0.5",
        "share 0.10: uncertainty, sigma_quantile_range [0.9, 1], mu_range high 0.1, sigma_desc; "
        "criterion median_abs_residual_at_least 0.05",
        "quotas: floor(share * batch) for blocks 2-4; block 1 takes the rest and any shortfall (overflow)",
        "forecasts: fixed placeholder 0.5 (C0 makes no forecasts; its forecast metrics are not interpreted)",
    ],
}


def _atom(kind, values=(), low=None, high=None, negate=False):
    return {"kind": kind, "values": list(values), "low": low, "high": high, "negate": negate}


# Scope declarations attached to every C0 hypothesis (D10). They are required by the schema and are
# descriptive only: each C0 block takes the top of a non-random ranking (mu_asc / mu_minus_k_sigma /
# sigma_desc) with no composition-class claim. They change no filter, ranking, quota or criterion,
# so the C0 selection is identical to the pre-registered rule (tests/test_llm_scopes.py). C0 is
# never gated (ScriptedPlanner.consistency_gate is False).
C0_SCOPES = {"selection_scope": "top_ranked", "composition_scope": "unrestricted", "allowed_composition": []}


def scripted_c0_plan(state: dict) -> dict:
    k = state["budget"]["batch_size"]
    q2, q3, q4 = (k * 15) // 100, (k * 15) // 100, (k * 10) // 100
    cols = state["element_table"]["columns"]
    i_el, i_np, i_nr, i_res = (cols.index("element"), cols.index("n_pool"), cols.index("n_revealed"),
                               cols.index("median_residual_revealed(n>=3)"))
    cands = [(row[i_res], row[i_el]) for row in state["element_table"]["rows"]
             if row[i_nr] >= 5 and row[i_res] is not None and row[i_res] < 0 and row[i_np] > 0]
    probe = min(cands)[1] if cands else None

    def hyp(hid, typ, claim, atoms, key, kval, mpc, quota, overflow, metric, thr):
        return {"id": hid, "type": typ, "claim": claim, "revises": None,
                "filter": {"all_of": [{"any_of": [a]} for a in atoms]},
                "ranking": {"key": key, "k": kval, "max_per_chemsys": mpc}, "quota": quota,
                "accept_overflow": overflow, "forecast": {"hit_rate": 0.5},
                "success_criterion": {"metric": metric, "threshold": thr},
                **C0_SCOPES}

    hyps = []
    q1 = k - q3 - q4 - (q2 if probe else 0)
    hyps.append(hyp("H1", "exploit_family", "C0 block 1: lowest predicted energies (mu <= 0).",
                    [_atom("mu_range", high=0.0)], "mu_asc", None, 2, q1, True, "hit_rate_at_least", 0.8))
    if probe:
        hyps.append(hyp("H2", "probe_surrogate_weakness",
                        f"C0 block 2: {probe} has the most negative revealed median residual.",
                        [_atom("contains_any", [probe]), _atom("mu_range", low=0.1, high=0.25)],
                        "mu_asc", None, None, q2, False, "median_residual_below", 0.0))
    hyps.append(hyp("H3", "explore_unqueried_region", "C0 block 3: unqueried quaternary systems.",
                    [_atom("arity_in", ["4"]), _atom("unqueried_chemsys"), _atom("mu_range", high=0.05)],
                    "mu_minus_k_sigma", 1.0, None, q3, False, "hit_rate_at_least", 0.5))
    hyps.append(hyp("H4", "uncertainty_resolution", "C0 block 4: highest-uncertainty decile, mu <= 0.1.",
                    [_atom("sigma_quantile_range", low=0.9, high=1.0), _atom("mu_range", high=0.1)],
                    "sigma_desc", None, None, q4, False, "median_abs_residual_at_least", 0.05))
    hyps = [h for h in hyps if h["quota"] > 0]
    return {"landscape_assessment": {k2: [] for k2 in ("promising_regions", "underexplored_regions",
                                                        "surrogate_weaknesses", "high_uncertainty_regions",
                                                        "lessons_from_previous_rounds")},
            "hypotheses": hyps, "notebook": "C0 scripted planner (no LLM)."}


class ScriptedPlanner:
    """C0: the pre-registered fixed rule, run through the same pipeline. No LLM."""
    kind = "scripted"
    is_llm = False
    consistency_gate = False      # pre-registered fixed rule: audited and recorded, never revised
    model = "scripted-c0"

    def __init__(self):
        self.calls = []

    def call(self, system, user, schema, *, max_tokens=None, context=None) -> PlannerReply:
        self.calls.append(context)
        text = json.dumps(scripted_c0_plan(context["state"]))
        raw = {"model": self.model, "stop_reason": "end_turn", "rule": C0_RULE, "text": text,
               "usage": {}}
        return PlannerReply(text=text, stop_reason="end_turn", served_model=self.model, raw=raw)
