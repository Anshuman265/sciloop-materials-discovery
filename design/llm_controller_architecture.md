# SciLoop LLM scientific discovery controller: architecture

**Status: approved with corrections; implemented in Stage S0 (2026-12-03), CPU-tested, not yet run live.** Corrections applied: outcome-criterion verdicts separate from forecast scoring; composable CNF filter DSL with element pairs and groups; C0 conclusions limited to the pre-registered planner; no server-side fallback, served model verified; at most 2 revision calls everywhere.
- No controller code exists. No API call or Modal job has been made, and no oracle label was queried.
- Ensemble/Thompson sampling is cancelled. The four baselines stay frozen.
- Companion documents: `llm_controller_protocol.md` (per-round procedure, schemas, examples) and `llm_controller_evaluation.md`.

Evidence labels:
- **[M]** measured from saved artifacts;
- **[D]** derived here from real inputs, label-free or from the 200 seed labels;
- **[H]** hypothesis.

## 1. Research question and design principle

> Can an LLM that sees the evolving scientific state make **better sequential acquisition decisions** than Greedy, Random, Uncertainty and Hybrid under the same 18 × 100 oracle budget?

**Design principle: the LLM decides *where to look and how much to spend there*; deterministic code decides *which IDs*.**
- Each round the LLM issues a structured **acquisition plan**: 1–8 scientific hypotheses, each with an executable region filter, a ranking rule and a quota summing to 100.
- Python validates the plan, retrieves eligible candidates, and fills each quota from the Transformer ensemble's predictions.
- The LLM never sees or emits material IDs.
- Different plans produce different batches. The LLM's decision is therefore consequential by construction, and this is measured (§9).

## 2. Architecture

```mermaid
flowchart TD
  subgraph R["Round r (inside the existing resumable ExperimentRunner)"]
    P["Pool predictions μ, σ<br/>(ensemble from round r−1; round 1: initial_unlabeled_pool.csv)"] --> SB
    O1["Oracle.revealed_lookup()<br/>seed + completed rounds ONLY"] --> SB
    MD["Pre-DFT metadata whitelist<br/>formula, n_sites, initial prototype"] --> SB
    L["Hypothesis ledger + notebook<br/>(from rounds < r)"] --> SB
    SB["StateBuilder (deterministic)<br/>aggregated tables, no IDs"] --> AUD["Prompt auditor<br/>no IDs / no unrevealed labels / whitelist"]
    AUD --> LLM["LLM planner (1 call, structured JSON)<br/>OpenRouter qwen/qwen4-max (Alibaba), reasoning high"]
    LLM --> V["Action validator<br/>schema, vocab, quotas"]
    V -->|validator / feasibility report| LLM2["Up to 2 revision calls"]
    LLM2 --> V
    V --> RET["CandidateRetriever + Allocator (deterministic)<br/>filter → rank → fill quotas → dedupe"]
    RET --> SEL["selected.csv (100 unique IDs + hypothesis tags)<br/>written BEFORE reveal"]
    SEL --> OR["Oracle.reveal (existing, logged)"]
    OR --> HE["HypothesisEvaluator (deterministic)<br/>pre-stated outcome criterion → verdict;<br/>forecasts scored separately (Brier)"]
    HE --> L2["Ledger update"]
    OR --> TR["Ensemble fine-tuning (existing train_member, unchanged)"]
    TR --> VAL["validate_round + round_complete.json"]
  end
```

Component responsibilities:

| Component | Deterministic? | Reads labels? | Notes |
|---|---|---|---|
| StateBuilder | yes | **only** `revealed_lookup()` | Builds aggregate tables (§4). Its input type cannot hold unrevealed labels. |
| Prompt auditor | yes | no | Rejects any prompt containing a `wbm-` ID, a non-whitelisted field, or a value not derivable from allowed inputs. |
| LLM planner | **no** (sampling cannot be fixed; reasoning model) | no | Structured-output call (≤ 2 revisions); logged verbatim; served model verified against the configuration. |
| Action validator | yes | no | JSON schema plus semantic checks (vocabulary, quotas, feasibility counts). |
| Retriever and allocator | yes (seeded RNG for `random` keys and ties) | no | The only code that touches IDs. |
| Oracle | yes | yes (existing) | Unchanged append-only reveal log, after `selected.csv` is saved. |
| Hypothesis evaluator | yes | revealed picks only | Runs after reveal. |
| Trainer, validator, backup | yes | as today | Existing code; for the LLM campaign the Drive upload runs on a CPU function after the GPU work (D6). |

## 3. Decision 1: LLM interface

| Option | Reliability | Reproducibility | Leakage surface | Cost | Verdict |
|---|---|---|---|---|---|
| **Single call, structured JSON output** (`output_config.format` with a JSON schema; SDK `messages.parse`) | Schema-guaranteed JSON. Semantic errors caught by the validator. | One request and one response per round; trivially logged and replayed. | Smallest: the LLM sees only the audited state. | 1–2 calls/round | **Recommended** |
| Tool calling (the LLM queries read-only tools such as "describe chemsys X") | Good with `strict: true`. Tool use would be model-decided. | Multi-turn and variable length; each tool result must be logged. | Larger: every tool is a new data path to audit. | 3–10 calls/round | Possible v2, if the summaries prove too coarse |
| Agent workflow (autonomous loop, code execution, web) | Lowest | Poor | Unacceptable: web or file access could reach published MP/WBM stability data | Highest | Rejected |

Recommended configuration:
- **Provider and model:** OpenRouter (OpenAI-compatible Chat Completions, `https://openrouter.ai/api/v1`), model `qwen/qwen4-max` pinned to upstream provider Alibaba (`only = ["alibaba"]`, `ignore = ["anthropic"]`, `allow_fallbacks = false`) and to snapshot `qwen/qwen4-max-20261115` (`model_snapshot`); Anthropic models and Anthropic inference are refused in code, via the `openai` Python SDK pinned at 3.63.0. Both are set in `configs/sciloop_llm.toml` `[llm]`. Automatic routers (`openrouter/auto`, `openrouter/free`) and any `models` fallback list are refused. (Changed by deviations D1–D5, evaluation doc.)
- **Reasoning:** OpenRouter's unified `reasoning: {effort: "high"}`. The reasoning text is logged and never parsed as the plan. Reasoning tokens count toward `max_tokens`.
- **Structured output:** `response_format` `json_schema` with `strict: true` and the stripped plan schema (strict-compatible: every object closed and fully required; bounds enforced in code). Provider preferences `{require_parameters: true}` route only to endpoints that support every request parameter.
- **Thinking display:** `display: "summarized"`, so a readable reasoning summary is logged. The raw chain of thought is never available.
- **Tools:** none, including no server tools (no web search, web fetch or code execution).
- **Structured output:** `output_config.format` = the action schema (protocol §3).
- **Caching:** the system prompt and schema are stable across all rounds and runs, so the prefix is cached.
- **Model identity (no fallback model):** before each call the model's OpenRouter endpoint list (`GET /models/<model>/endpoints`, no tokens) must show at least one endpoint with `structured_outputs` and `response_format`, enough `max_completion_tokens`, and prices no higher than `[llm.pricing]`; otherwise nothing is sent. After each call `response.model` must equal the configured model exactly and `response.provider` must be one of those endpoints. Otherwise the response is logged and the **round aborts without selecting** (resumable). Each response file records `requested_model`, `served_model`, `served_provider` and the endpoint list.
- **Sampling:** no sampling parameters are sent (temperature etc. stay at the model defaults). LLM decisions are therefore **not reproducible by re-calling**. Reproducibility comes from logging and deterministic replay of the logged plan (§8). Only one trajectory is authorized, so sampling variance is not estimated (evaluation §6).

## 4. Decision 2: what the LLM sees

**Allowed inputs (whitelist)** [M, checked against `wbm-summary.csv.gz`]:
- **Pre-DFT structure metadata:** `formula`, `n_sites`, `protostructure_spglib_initial_structure` (AFLOW prototype of the *unrelaxed* input).
- **Surrogate outputs:** pool μ and σ from the current ensemble.
- **Revealed labels:** seed plus completed rounds, via `Oracle.revealed_lookup()`.
- **The controller's own history:** plans, hypothesis outcomes and its notebook.
- **Training-time MP-validation MAE.** This is already used for checkpoint selection, so it is not new label access.

**Forbidden (never loaded by the controller process except through `Oracle`)** [M]. The WBM summary contains the oracle column and other DFT results:
- `e_above_hull_mp2020_corrected_ppd_mp` (the oracle), `e_above_hull_wbm`;
- all `e_form_*`, `uncorrected_energy*`, `e_correction_*`, `bandgap_pbe`;
- `volume` (relaxed);
- `protostructure_spglib` (relaxed);
- `site_stats_fingerprint_init_final_norm_diff` (encodes the relaxation);
- `unique_prototype`.

Also forbidden: MP test labels, WBM hold-out labels, other policies' outcomes, material IDs.

A pre-filtered `controller_data/controller_metadata.csv.gz` (whitelisted columns only, read with `usecols`, byte-deterministic, sha256 pinned in `configs/sciloop_llm.toml`) is the only metadata file the controller opens.

**Why aggregate** [D, `design/diagnostics/l1_state_sizing.py`]:
- The pool has 215,288 candidates in **74,110 chemical systems; the median system has 1 candidate.**
- It covers 85 elements and 5,199 initial prototypes; 12,764 chemical systems have ≥ 5 candidates.
- 123,046 candidates are predicted stable (μ ≤ 0.1).

Per-candidate records are impossible to show, and per-chemical-system records are too sparse to reason over. The state therefore uses a hierarchy:

| State block | Granularity | Columns (all from allowed inputs) |
|---|---|---|
| budget, history | global, per round | evaluations used/remaining, hits per round, hit rate per hypothesis type |
| surrogate_quality | global and per element/family | prequential MAE, median residual, Spearman, precision/recall of μ ≤ τ, 2σ coverage, computed on revealed labels with predictions made *before* each reveal |
| element_table | 85 elements | n in pool, n predicted stable, median μ, median σ, share in top-10% σ, n revealed, n revealed stable, median revealed residual (n ≥ 3) |
| element_pair_table | top ~60 pairs | n containing, n predicted stable (+ revealed outcomes when present) |
| arity_table | 2–5 elements | counts, predicted stable, σ, revealed outcomes |
| prototype_table | top ~40 initial prototypes | counts, predicted stable, median μ/σ (+ revealed outcomes) |
| chemsys_tables | ≥ 5 candidates: top 40 by predicted-stable count, top 20 by σ, plus every chemical system already queried | n, predicted stable, best μ, median σ, n queried, n stable revealed |
| hypothesis_ledger | every past hypothesis | filter summary, quota, LLM forecast, surrogate forecast, realized hits, verdict |
| notebook | ≤ 250 words | the LLM's own carried-forward notes |

**Measured size of a real round-1 state** [D]:
- 10.1k characters of compact JSON, about 3.2k tokens (`design/examples/round01_state_example.json`).
- Estimated round-18 size, with the ledger and queried-system rows: ≤ 20k tokens.

Context capacity is not a constraint; the risk is attention dilution, which is why the tables are bounded.

## 5. Decision 3: from scientific reasoning to executable constraints

Each **hypothesis** in the plan is a typed, falsifiable claim plus a region definition. Full JSON schema in protocol §3.

- `type`: `exploit_family` | `explore_unqueried_region` | `probe_surrogate_weakness` | `uncertainty_resolution` | `replicate_success`
- `claim`: natural language, ≤ 60 words (logged; not executed)
- `revises`: ledger id of an earlier hypothesis it continues or replaces, or null (`replicate_success` must revise a `supported` one)
- `filter`: a composable DSL in conjunctive normal form over allowed fields only, `{"all_of": [{"any_of": [atom, ...]}, ...]}`, each atom optionally negated:
  - element atoms: `contains_all`, `contains_any`, `contains_group` (fixed groups: lanthanide, chalcogen, transition_3d, …), `element_pair_any` (contains both elements of at least one listed pair);
  - structure atoms: `chemsys_in`, `prototype_in` (initial prototypes), `arity_in`, `n_sites_range`;
  - surrogate atoms: `mu_range`, `sigma_quantile_range` (quantile within the current pool);
  - history atoms: `unqueried_chemsys`, `chemsys_with_revealed_hit` (from revealed materials only).
  This expresses composed and conditional conditions, e.g. "(Sn–Rh pair or lanthanide) and Sn and unevaluated system and μ ∈ [0.1, 0.25]". All vocabularies are validated against the pool.
- `ranking`: `mu_asc` | `sigma_desc` | `mu_minus_k_sigma` (k ∈ [0, 3]) | `mu_plus_k_sigma` (k ∈ [0, 3]) | `random`; `max_per_chemsys` (the LLM's own diversity choice, or null)
- `quota`: integer ≥ 5
- `forecast`: `{hit_rate: p ∈ [0, 1]}`, scored by Brier score only
- `success_criterion`: `{metric, threshold}`, a measurable outcome fixed before selection and restricted by type (protocol §6). The verdict tests this criterion on the hypothesis's own revealed picks; the forecast never counts as support.

The LLM reasons over the tables and expresses priorities only through these fields. The Transformer still supplies every candidate-level number (μ, σ) used for ranking inside a region.

## 6. Decision 4: budget allocation

The LLM allocates the 100 picks across 1–8 hypotheses:
- quotas are integers ≥ 5 and sum to exactly 100;
- hypotheses are listed in **priority order**;
- each hypothesis may set `accept_overflow: true` to absorb other hypotheses' shortfalls.

Feasibility is checked before selection:
1. The validator computes each hypothesis's eligible count, excluding queried materials and earlier-priority picks.
2. If any quota cannot be met, the LLM receives the **feasibility report** (counts only) and may revise, up to 2 revision calls per round in total.
Since D9 a plan is accepted only after allocation and the consistency audit: revisable planners get one label-free selection-preview revision when critical flags (unpicked listed alternatives, picks at one edge of a declared mu/sigma bound) are found, and the round fails closed if they remain. Since D10 each hypothesis declares `selection_scope` (top_ranked | region) and `composition_scope` (restricted | inclusive | unrestricted) with `allowed_composition`; the audit (v3) makes edge concentration critical only for `region`, makes restricted-composition violations critical, and reports inclusive/unrestricted composition without blocking. Gating is asymmetric: the LLM planner is gated, the pre-registered C0 planner is audited only.

3. Any remaining shortfall goes only to `accept_overflow` hypotheses, which continue their own ranking. There is **no greedy fallback** (D8): a plan that cannot fill the batch is `infeasible` and is revised; if it still cannot be filled, the round stops before selection and oracle reveal (`allocation_failed.json` or `planning_failed_NNN.json`) and is resumable.

The `fallback` column of `selected.csv` is kept for schema compatibility and is always false. The overflow share is a reported metric.

## 7. Decision 5: feedback and memory

- **Stateless calls, structured memory.** Each round is a fresh single call. The prompt prefix (system prompt plus schema) is identical every round, followed by the current state. Raw past conversations are **not** replayed. This keeps calls cacheable, bounded in length and independently auditable, and stops early text from steering later rounds in untracked ways.
- **Memory content:**
  1. The **hypothesis ledger**: every hypothesis ever issued, with filter digest, quota, LLM forecast, surrogate forecast, realized hits and residual statistics, its pre-stated outcome criterion and deterministic verdict (`supported` / `refuted` / `inconclusive`; quota fill recorded separately), and its forecast scores.
  2. Revealed outcomes folded into the family tables (element, pair, prototype and chemical-system rows gain revealed counts, hits and residuals).
  3. A ≤ 250-word **notebook** that the LLM rewrites each round, carried verbatim.
- **Failed hypotheses stay visible**, marked `refuted`, with numbers. The system prompt asks the LLM to address refuted hypotheses explicitly before repeating a region. Whether it does so is measured (evaluation §4).

## 8. Decision 6: reproducibility

Per round, under `active_learning/<llm_policy>/round_XX/llm/`:
- the exact state JSON and its sha256;
- the rendered system prompt and user message;
- the action schema, model ID, thinking level, `max_tokens`, SDK version and response ID;
- the full raw response JSON (content blocks including the summarized thinking, `stop_reason`, `usage` with cache read/write tokens, the model that actually served it, any fallback events);
- the parsed plan, validator report, feasibility report and optional revision exchange;
- per-hypothesis eligible counts and the RNG seeds used for `random` ranking and tie-breaking;
- the final `selected.csv` with a hypothesis tag per pick;
- the evaluator verdicts.

Determinism boundary:
- Everything after the parsed plan is a pure function of (state inputs, plan, seeds). `validate_round` re-executes it and must reproduce `selected.csv` exactly.
- The LLM call itself is not repeatable.
- On resume, a saved validated plan is **reused, never re-requested**. A crash after the LLM call but before `selected.csv` cannot produce a different batch.

## 9. Oracle isolation safeguards

1. `StateBuilder` takes a `RevealedLabels` object built only from `Oracle.revealed_lookup()`. It has no access path to `wbm_oracle_labels.csv` or the WBM summary.
2. Metadata comes from a whitelisted, hash-pinned file. A test asserts that no forbidden column exists in it.
3. The prompt auditor rejects:
   - any `wbm-\d+-\d+` token;
   - any number not reproducible from allowed inputs (it recomputes every table from allowed inputs and compares);
   - any forbidden field name.
4. **The LLM has no tools, web or files.** Published MP/WBM data is therefore unreachable at run time. Training-data knowledge is a separate risk, addressed below.
5. `selected.csv` is written and hashed **before** `oracle.reveal`. This is the existing order, enforced by the existing validator.
6. MP-test and WBM hold-out labels are never loaded in the controller process.
7. CPU tests use a guarded oracle that raises on any unrevealed-ID access, plus a canary test: plant a fake label on an unrevealed ID and assert it never appears in any prompt.

**Pre-training knowledge (contamination).** WBM and Materials Project are public, so the LLM may "know" which compositions are stable.
- Showing no IDs removes lookup-style leakage.
- Chemical knowledge cannot be removed and is arguably legitimate scientific prior knowledge.
- Its contribution is **measured, not assumed**: an anonymized-chemistry ablation replaces element symbols with consistent random tokens (evaluation §2). An optional post-hoc memorization probe can be run with separate approval.

## 10. Is the LLM consequential? (requirement 9)

By construction:
- the LLM chooses the regions, ranking rules and quotas;
- every pick comes from an LLM hypothesis; there is no default path (D8).

Per round, the evaluation measures:
1. overlap of the batch with the Greedy, Uncertainty and Hybrid top-100 on the *same* pool;
2. the share of picks taken as overflow (no fallback exists since D8);
3. the **counterfactual difference**: how many of the 100 picks change when the LLM plan is replaced by a fixed scripted plan on the same state (computed label-free);
4. hypothesis-type mix over time.

A run in which the LLM converges to "one hypothesis, everything, `mu_asc`, quota 100" is reported as such; that would be the LLM choosing Greedy.

## 11. Cost estimate (per 5-round run)

`qwen/qwen4-max` on the Alibaba endpoint costs $1.425 / $4.275 per 1M input / output tokens, cached input $0.07125 (`[llm.pricing]`). Spend is tracked: each `cost.json` records tokens, the cost computed from the schedule and the cost OpenRouter reports (`usage.cost`), and the larger counts against the caps. The preflight refuses any endpoint priced above the schedule, so a paid endpoint cannot be used silently.

Paid models are not subject to the free-model request limits. Credits: $5 (checked 2026-12-04 via `modal run modal_llm.py::check_key`). A 5-round campaign needs at most 15 requests; S1 at most 3.

| Item | Estimate |
|---|---|
| Prompt per call | ≈ 9.1k tokens in round 1 (measured), ≈ 11–12k with a revision message |
| Completion per call (plan + reasoning at effort high) | ≈ 1.8k–16.6k (measured in preflight); capped by `max_tokens` 32k (64k on a length retry) |
| **API cost per run** | ≈ $0.03–0.06 per call at Qwen4-Max prices (from the free-model S1 token counts), ≈ $0.3–0.9 per 5-round run; hard cap $2.00 on computed or reported spend |
| GPU per run (same training as baselines, ~6.5 min/round on A100-40GB) | ≈ **$1.2–1.5** |

**Spend enforcement.** Before each request, the runner sums the `usd_estimate` of every logged `cost.json` in scope: the dry-run directory for S1, all `round_*/llm/` of the policy for a campaign. It adds the worst case for the next call at the schedule's rates. If the total exceeds the cap (`[llm.spend]`: S1 $1.20, campaign $2.00), it writes `abort_NNN.json` with `SpendCapExceeded`, sends nothing, and aborts the round without selecting. At the configured rates the worst case is ≈ $0.34 for a 32k call and ≈ $0.67 for a 64k length retry (round-1 prompt).

The API key is supplied to Modal as the `modal.Secret` `openrouter-api-key` (env `OPENROUTER_API_KEY`). The GPU idles during the LLM call, about $0.1 per round.

## 12. Main risks

1. **Ceiling effect.** Over its first five rounds Greedy reached 482/500 (96.4%) [M]. Beating it on hits leaves very little room. More plausible benefits are surrogate improvement and diversity [H]. The evaluation is designed so a null result on hits is informative.
2. **Non-reproducible LLM decisions.** Mitigated by logging and plan replay. With a single authorized trajectory, sampling variance is unknown, and all claims are worded per evaluation §6.
3. **Contamination** (§9). Bounded by the no-ID, no-tools design; to be quantified by the A1 ablation, if it is later authorized.
4. **Coarse summaries** may hide fine structure. If needed, a v2 can add read-only drill-down tools under the same audit.
5. **Model drift** behind a fixed model ID across a long campaign. The served model and its usage are logged per call; the 5-round campaign runs within a few hours.
