# LLM controller: per-round protocol, schemas and algorithms

**Status: approved with corrections; implemented in Stage S0 (2026-12-03), CPU-tested, not yet run live.** Architecture: `llm_controller_architecture.md`. Where this document and the code differ, the code (`sciloop/llm_controller/`) is authoritative and this document is updated.

**S0 corrections applied:** (1) verdicts test a typed, pre-stated outcome criterion; forecasts are scored separately and never count as support; (2) the filter DSL is a composable CNF with element-pair, element-group and history atoms; (3) C0 conclusions are restricted to comparisons against the pre-registered planner; (4) no server-side fallback; the served model is verified and a mismatch aborts the round; (5) at most **2 revision calls** per round everywhere; the schema carries every promised field, including `success_criterion`.

## 1. Fixed experimental settings (identical to the baselines)

| Setting | Value |
|---|---|
| Pool | 215,488 WBM; 215,288 after the seed |
| Seed | `initial_labeled_seed.csv` (200) |
| Starting ensemble | `ensemble/model_{0..4}.pt` |
| Round-1 predictions | `initial_unlabeled_pool.csv` (μ, σ of the pretrained ensemble). The same file the baselines' round 1 used; no new inference. |
| Rounds ≥ 2 | Existing runner inference with the round-(r−1) ensemble |
| Budget | 5 × 100 after a 200 seed, exactly **700** evaluations (deviation D1). Baselines are compared on their rounds 1–5 only. |
| Oracle | `wbm_oracle_labels.csv` (= `e_above_hull_mp2020_corrected_ppd_mp`), revealed only after selection; no new DFT |
| Training | Existing `train_member`: MP train + revealed WBM, 5 epochs, lr 5e-5, member seeds 42 + 100r + m, best MP-val checkpoint |
| Hit | oracle ≤ 0.1 eV/atom |
| LLM | OpenRouter `qwen/qwen4-max` (snapshot `qwen/qwen4-max-20261115`) pinned to upstream provider Alibaba, Anthropic excluded (`ignore`) (`openai` SDK 3.63.0, OpenAI-compatible Chat Completions), reasoning effort `high`, strict `json_schema` output, provider `require_parameters: true`, no tools, no model fallback or auto-router. API spend caps: S1 $1.20, campaign $2.00 (`[llm.spend]`) |
| Controller seeds | `default_rng([7310, replicate, round, hypothesis_index])` for `random` ranking and tie-breaks |

## 2. Round procedure

```
for round r in 1..5:                                                # n_rounds from config
  1  pool, μ, σ      ← round-1 file (r = 1) or runner inference with ensemble r−1
  2  revealed        ← Oracle.revealed_lookup()                     # seed + rounds < r
  3  state           ← StateBuilder(pool, μ, σ, revealed, metadata_whitelist, ledger, notebook)
  4  audit(state)    → write llm/state.json (+ sha256)              # reject on any violation
  5  if llm/plan_validated.json exists: plan ← it                   # RESUME: never re-call the LLM
     else:
  6    resp  ← LLM(system_prompt, schema, state)                    # log request + full response
  7    plan  ← parse(resp); report ← validate(plan, state, pool)    # semantic + feasibility
  8    if report.errors or report.shortfall:                        # at most 2 revision calls
         resp' ← LLM(..., state, plan, report); plan ← parse(resp'); report ← validate(...)
  9    write llm/plan_validated.json
 10  picks ← Allocate(plan, pool, μ, σ, queried, seeds)             # §5, deterministic
 11  write selected.csv (100 unique IDs + hypothesis tags)          # BEFORE any label is read
 12  Oracle.reveal(picks)                                           # existing logged reveal
 13  verdicts ← HypothesisEvaluator(plan, picks, revealed labels of picks, μ/σ at selection)  # §6
 14  ledger, notebook ← update(ledger, verdicts, plan.notebook)
 15  existing: fine-tune 5 members → validate_round (incl. plan replay) → round_complete.json → backup deferred to the CPU `backup_experiment` (D6)
```

## 3. Action schema (`output_config.format`, JSON Schema)

Source of truth: `sciloop/llm_controller/schema.py` (`ACTION_SCHEMA`; `api_schema()` strips the keywords the structured-output API rejects; `check_structure()` re-checks them in code). Every object is closed (`additionalProperties: false`) and every key is required; optional values are expressed as `null` via `anyOf`.

```
plan = {landscape_assessment: {promising_regions, underexplored_regions, surrogate_weaknesses,
                               high_uncertainty_regions, lessons_from_previous_rounds: [str] (<= 8 each)},
        hypotheses: [hypothesis] (1..8, priority order),
        notebook: str (<= 1800 chars)}

hypothesis = {id: "H<n>", type, claim: str (<= 400), revises: ledger id "R<rr>-H<n>" | null,
              filter, ranking, quota: int, accept_overflow: bool,
              forecast: {hit_rate: number in [0, 1]},
              success_criterion: {metric, threshold: number}}

type   in exploit_family | explore_unqueried_region | probe_surrogate_weakness |
          uncertainty_resolution | replicate_success
metric in hit_rate_at_least | hit_rate_at_most | median_residual_below |
          median_residual_above | median_abs_residual_at_least

filter  = {all_of: [clause] (<= 8)}            # AND of clauses
clause  = {any_of: [atom] (1..6)}              # OR of atoms
atom    = {kind, values: [str], low: num|null, high: num|null, negate: bool}

kind (set)   contains_all [elements] | contains_any [elements] | contains_group [groups] |
             element_pair_any ["A-B", ...] | chemsys_in [systems] | prototype_in [initial prototypes] |
             arity_in ["2", ...]
kind (range) n_sites_range | mu_range | sigma_quantile_range      (low and/or high)
kind (flag)  unqueried_chemsys | chemsys_with_revealed_hit       (no parameters)

ranking = {key: mu_asc | sigma_desc | mu_minus_k_sigma | mu_plus_k_sigma | random,
           k: number in [0, 3] for the two k keys else null, max_per_chemsys: int >= 1 | null}
```

Element groups are fixed (`dsl.ELEMENT_GROUPS`: alkali, alkaline_earth, transition_3d/4d/5d, noble_metal, lanthanide, actinide, post_transition, metalloid, pnictogen, chalcogen, halogen) and are listed in the state.

Composition examples:
- "oxygen-free ternary chalcogenides": `(contains_any S,Se) AND (NOT contains_any O) AND (arity_in 3)`;
- conditional chemical trend, "Sn–Rh compounds or lanthanide stannides are under-predicted, but only in systems not yet evaluated": `(element_pair_any Sn-Rh OR contains_group lanthanide) AND (contains_any Sn) AND (unqueried_chemsys) AND (mu_range 0.1..0.25)`.

Semantic validation (`validate_plan.py`), beyond the structure:
- ids unique; quotas ≥ `min_quota` (5) and Σ quota = batch size (100);
- metric allowed for the type (table in §6); threshold in range (hit rates in (0, 1); residual thresholds in [−1, 1]; |residual| thresholds in (0, 1]);
- `revises` must be an existing ledger id; `replicate_success` must revise a hypothesis whose verdict is `supported`;
- every atom: known kind, parameters matching its kind, elements / pairs / groups / chemical systems / prototypes present in the pool vocabulary, low ≤ high, quantiles in [0, 1];
- ranking `k` rules;
- feasibility dry run: an empty or too-small region is not an error; it appears as a shortfall in the feasibility report.

## 4. Example input and output

### 4.1 Input: real round-1 state (excerpt)

Full file: `design/examples/round01_state_example.json`, built by `design/diagnostics/l1_state_sizing.py`. It uses only allowed inputs: pretrained μ/σ, the 200 seed labels and pre-DFT metadata. Its size is about 3.2k tokens.

```json
{"round": 1, "rounds_total": 18,
 "budget": {"oracle_evaluations_used": 200, "remaining": 1800, "batch_size": 100, "stability_threshold_eV_per_atom": 0.1},
 "history": {"rounds": [], "cumulative_hits_acquired": 0, "seed_hits": 103, "hypothesis_ledger": [], "notebook": ""},
 "surrogate_quality": {"n": 200, "mae": 0.136, "median_residual": 0.004, "spearman_mu_y": 0.641,
                       "precision_pred_stable": 0.757, "recall_stable": 0.816, "frac_abs_err_within_2sigma": 0.355},
 "pool_overview": {"n_candidates": 215288, "n_pred_stable": 123046, "n_chemsys": 74110, "median_candidates_per_chemsys": 1.0,
                   "sigma_quantiles": {"0.1": 0.0052, "0.5": 0.0258, "0.9": 0.0853, "0.99": 0.1674}},
 "arity_table": {"columns": ["n_elements","n_pool","n_pred_stable","median_sigma","n_revealed","n_revealed_stable"],
                 "rows": [[2,25080,12391,0.0348,20,14],[3,160893,91553,0.0263,153,71],[4,28667,18778,0.0194,27,18],[5,648,324,0.0261,0,0]]},
 "element_table": {"columns": ["element","n_pool","n_pred_stable","median_mu","median_sigma","frac_sigma_top10pct",
                               "n_revealed","n_revealed_stable","median_residual_revealed(n>=3)"],
                   "rows": [["Rh",13226,9275,0.035,0.0179,0.09,16,7,0.081], ["S",9076,4282,0.11,0.0291,0.08,8,5,-0.15],
                            ["Tm",6857,4510,0.046,0.0178,0.06,8,5,-0.138], ["O",23796,10174,0.125,0.0273,0.08,25,15,-0.02], "..."]},
 "prototype_table": {"rows": [["ABC_oP12_62_c_c_c",5211,3419,0.042,0.0195], ["ABC2_cF16_225_a_b_c",7351,2943,0.167,0.0417], "..."]},
 "chemsys_tables": {"top_by_predicted_stable": [["Au-In",33,33,0.003,0.0039], ["In-Pd",33,32,0.004,0.0056], "..."],
                    "top_by_uncertainty": [["N-Rh",5,0,0.149,0.3079], ["Cl-O-Sn",5,0,0.183,0.1872], "..."]}}
```

### 4.2 Output: illustrative plan

**Hand-written to show the format. It is not an LLM response; no API call has been made.**

```json
{"landscape_assessment": {"promising_regions": ["Late-transition-metal stannides/indides: dense predicted-stable families, low sigma"],
  "underexplored_regions": ["Quaternaries: 28,667 candidates, 27 revealed"], "surrogate_weaknesses": ["Seed sulfides more stable than predicted (median residual -0.15, n=8)"],
  "high_uncertainty_regions": [], "lessons_from_previous_rounds": []},
 "hypotheses": [
  {"id": "H1", "type": "exploit_family", "revises": null, "claim": "Sn/In intermetallics without anions are reliably stable where mu <= 0.",
   "filter": {"all_of": [{"any_of": [{"kind": "contains_any", "values": ["Sn", "In"], "low": null, "high": null, "negate": false}]},
                         {"any_of": [{"kind": "contains_group", "values": ["chalcogen", "halogen"], "low": null, "high": null, "negate": true}]},
                         {"any_of": [{"kind": "mu_range", "values": [], "low": null, "high": 0.0, "negate": false}]}]},
   "ranking": {"key": "mu_asc", "k": null, "max_per_chemsys": 3}, "quota": 55, "accept_overflow": true,
   "forecast": {"hit_rate": 0.9}, "success_criterion": {"metric": "hit_rate_at_least", "threshold": 0.8}},
  {"id": "H2", "type": "probe_surrogate_weakness", "revises": null, "claim": "The surrogate overestimates E_hull of sulfides and selenides.",
   "filter": {"all_of": [{"any_of": [{"kind": "contains_any", "values": ["S", "Se"], "low": null, "high": null, "negate": false}]},
                         {"any_of": [{"kind": "mu_range", "values": [], "low": 0.1, "high": 0.25, "negate": false}]}]},
   "ranking": {"key": "mu_asc", "k": null, "max_per_chemsys": 2}, "quota": 25, "accept_overflow": false,
   "forecast": {"hit_rate": 0.35}, "success_criterion": {"metric": "median_residual_below", "threshold": -0.05}},
  {"id": "H3", "type": "explore_unqueried_region", "revises": null, "claim": "Predicted-stable quaternaries in unevaluated systems are a large reservoir.",
   "filter": {"all_of": [{"any_of": [{"kind": "arity_in", "values": ["4"], "low": null, "high": null, "negate": false}]},
                         {"any_of": [{"kind": "unqueried_chemsys", "values": [], "low": null, "high": null, "negate": false}]},
                         {"any_of": [{"kind": "mu_range", "values": [], "low": null, "high": 0.05, "negate": false}]}]},
   "ranking": {"key": "mu_minus_k_sigma", "k": 1.0, "max_per_chemsys": 1}, "quota": 20, "accept_overflow": false,
   "forecast": {"hit_rate": 0.6}, "success_criterion": {"metric": "hit_rate_at_least", "threshold": 0.5}}],
 "notebook": "R1: Sn/In exploitation; sulfide/selenide under-prediction probe; quaternary reservoir."}
```

## 5. Candidate retrieval and selection (deterministic)

```
Allocate(plan, pool, μ, σ, queried, seeds):
  E0  = pool \ queried
  q   = σ-quantile of each candidate within E0                     # for sigma_quantile filters
  chosen = []                                                       # ordered list of (id, hypothesis, slot rank)
  shortfall = 0
  for h in plan.hypotheses (priority order):
      M  = mask(E0 \ chosen, h.filter)                              # vectorised boolean filters on whitelisted fields
      s  = score(h.ranking, μ, σ)                                   # mu_asc: μ; sigma_desc: −σ; mu∓kσ; random: seeded U(0,1)
      order = argsort(s[M], kind="stable")                          # ties → lower pool index
      take candidates in order, skipping those whose chemsys already holds h.max_per_chemsys picks from h
      until h.quota taken or list exhausted
      shortfall += h.quota − taken(h)
  for h in plan.hypotheses with accept_overflow (priority order):   # refill from the same ordered lists
      continue taking from h's list until shortfall = 0 or exhausted
  if shortfall > 0: raise AllocationShortfall   # D8: no greedy fill; allocation_failed.json, stop before selection/reveal
  assert len(chosen) == 100 and unique and chosen ∩ queried = ∅
  return chosen
```

Notes:
- The LLM's influence is in `filter`, `ranking`, `max_per_chemsys`, `quota`, priority order and `accept_overflow`. IDs come only from `E0`, so invented IDs are impossible.
- **The validator dry-runs the allocation before committing.** Its feasibility report gives per-hypothesis eligible counts and shortfalls, and is sent to the LLM once if there is any shortfall.
- Cost: a few vectorised passes over 215k rows, under 1 s on CPU.

## 6. Hypothesis evaluation (after reveal; deterministic; `evaluate.py`)

For hypothesis h: its picks (main + overflow; fallback excluded), their revealed labels y, and the surrogate μ at selection. Residual r = y − μ_selection.

**Outcome verdict: tests the hypothesis's own `success_criterion`; the forecast plays no part.**

| Type | Allowed criteria |
|---|---|
| `exploit_family`, `replicate_success` | `hit_rate_at_least` |
| `explore_unqueried_region` | `hit_rate_at_least`, `hit_rate_at_most` |
| `probe_surrogate_weakness` | `median_residual_below`, `median_residual_above` |
| `uncertainty_resolution` | `median_abs_residual_at_least` |

| Criterion | `supported` | `refuted` |
|---|---|---|
| `hit_rate_at_least` t | 90% Wilson lower bound ≥ t | 90% Wilson upper bound < t |
| `hit_rate_at_most` t | upper bound ≤ t | lower bound > t |
| `median_residual_below` m | one-sided exact sign test (#r < m vs #r > m), p ≤ 0.05 | opposite one-sided test p ≤ 0.05 |
| `median_residual_above` m | mirror image | mirror image |
| `median_abs_residual_at_least` m | sign test #\|r\| ≥ m vs #\|r\| < m, p ≤ 0.05 | opposite test p ≤ 0.05 |

- Otherwise `inconclusive`. With fewer than `min_n` = 10 observations (picks; non-tied residuals for the sign tests) the verdict is `inconclusive` (`reason: insufficient_observations`).
- Whether the quota was filled is recorded separately (`quota_filled`); it is not a verdict.
- Example of the correction: 6/12 hits, forecast 0.5, criterion `hit_rate_at_least 0.8`. The forecast lies inside the Wilson interval [0.27, 0.73], but the verdict is `refuted`.

**Forecast metrics (separate; never a verdict):** realized hit rate; LLM forecast p; surrogate forecast = mean seed-calibrated P(y ≤ 0.1) of the picks (Student-t, ν = 2, fitted once on the 200 seed labels and frozen per run, `calibration.py`); LLM Brier = mean (p − 1[hit])²; surrogate Brier = mean (p_s,i − 1[hit])²; both calibration gaps. The ledger also carries cumulative pick-weighted Brier scores.

Ledger entry (fed back next round): `{id "R<rr>-H<n>", round, type, claim, revises, filter_digest, filter_summary, ranking, quota, n_assigned, quota_filled, criterion, verdict, observed{rate, Wilson bounds, median residual, p-values}, hits, realized_hit_rate, llm_forecast, surrogate_forecast, llm_brier, surrogate_brier}`. Planner-written text (claims, notebook) is carried forward only after ID-like tokens and forbidden field names are masked.

## 7. System prompt (draft, frozen before the first run)

> You are the acquisition planner of a closed-loop materials-discovery campaign. Each round you choose how to spend 100 oracle evaluations (precomputed DFT energies above hull; a material is a discovery if E_hull ≤ 0.1 eV/atom). The campaign objective is the total number of discoveries after the final round. You may spend budget on information that improves later rounds if you judge it worthwhile.
>
> You receive aggregated tables only. Surrogate statistics (μ, σ) come from a five-member Transformer ensemble. Outcome statistics come only from materials already evaluated.
>
> Express every decision as hypotheses with an executable filter, a ranking rule, a quota and a numeric forecast. Forecasts are scored against outcomes, so make them honest. Address any hypothesis marked `refuted` before targeting the same region again.
>
> Use only the provided data and general chemical knowledge. You cannot name individual materials; candidates are retrieved by code from your filters.

The prompt deliberately does not recommend exploitation or exploration. Its text and hash are part of the frozen configuration.

## 8. Failure handling

| Event | Handling | Counts toward |
|---|---|---|
| Structural/semantic validation errors | Up to **2 revision calls** with the validator report | `revision_calls` |
| Shortfall (valid plan, region too small) | Up to 2 revision calls with the feasibility report. A shortfall absorbed by declared `accept_overflow` is accepted; an unabsorbed one is `infeasible` and, on the last attempt, **fails closed (D8)**: no selection or reveal, resumable. No greedy fill. | `revision_calls`, overflow share, `allocation_failed` rounds (target 0) |
| Valid plan with critical consistency flags (D10: severities of edge-concentration flags follow the declared `selection_scope`; `composition_scope` restricted violations are critical; C0 is audited but never gated) | **Selection-preview revision (D9):** one revision with a label-free preview of the selection; if a critical flag remains (or the revision is invalid and nothing later clears it) the round fails closed: `consistency_failed_NNN.json`, no selection or reveal, resumable with a new session. Informational flags never stop a round. Calls per session stay <= 3. | preview revisions, `consistency_failed` rounds (target 0) |
| Still invalid after 2 revisions | **Fail closed (D7):** no plan, allocation, selection or reveal; `planning_failed_NNN.json` logged; the round stops (`RoundAborted`) and the same command resumes it from the saved state with new append-only attempts. No greedy substitute. | `planning_failed` rounds (target 0) |
| `stop_reason: refusal` | Treated as an invalid attempt (revision with the report); no fallback model exists | `revision_calls`, refusal count |
| `max_tokens` stop | Invalid attempt; the revision uses `max_tokens_retry` (64k) | `revision_calls` |
| No eligible endpoint (endpoint list empty, lacks structured outputs or enough `max_completion_tokens`, or priced above `[llm.pricing]`) | `ModelIdentityError`: logged (`abort_NNN.json`), **round aborts without selecting** (resumable) | infrastructure log |
| `response.model` ≠ configured model, or `response.provider` not an eligible endpoint | `ModelIdentityError`: response logged, round aborts without selecting | infrastructure log |
| Next call could push logged spend + worst-case call cost over the `[llm.spend]` cap | `SpendCapExceeded`: `abort_NNN.json` written **before any request**; nothing is sent; round aborts without selecting | infrastructure log |
| API/network error | SDK retries, then the round aborts without selecting (resumable). No silent substitution of a non-LLM policy. | infrastructure log |
| Crash after plan, before `selected.csv` | Resume reuses `plan_validated.json`; the planner is never called again | n/a |

No request ever carries a `fallbacks` parameter (tested).

## 9. Logged files per round (`active_learning/<llm_policy>/round_XX/`)

- Existing: `pool_predictions.csv`, `ensemble_predictions.npy` (r ≥ 2), `selected.csv`, `revealed.csv`, `cumulative_labeled.csv`, `training_member_*.json`, `training_metrics.json`, `model_*.pt`, `round_complete.json`.
- `selected.csv` gains extra columns: `hypothesis_id`, `slot_in_hypothesis`, `ranking_key`, `ranking_score`, `fallback` (bool, always false since D8), `greedy_rank`, `surrogate_p_stable`. No column contains "oracle".
- `llm/` directory:
  - `state.json` and `state.sha256`;
  - `audit_report.json`;
  - `request_NNN.json` (exact request body, prompt and schema hashes, SDK version) and `response_NNN.json` (raw response incl. summarized thinking, usage, served model, request ID);
  - `validator_report_NNN.json`; `abort_NNN.json` for aborted attempts (numbering continues on resume; nothing is overwritten);
  - `predictions.json` (r ≥ 2: hashes of the stored pool predictions, reused on resume);
  - `plan_validated.json`;
  - `allocation_report.json` (per-hypothesis eligible counts, taken, shortfall, overflow, unfilled_after_overflow, seeds);
  - `hypothesis_verdicts.json`;
  - `ledger_after.json`;
  - `cost.json` (tokens by type, $, wall-clock, `campaign_usd_through_round`, `campaign_cap_usd`).

## 10. Code (implemented in S0)

| New | Purpose |
|---|---|
| `sciloop/llm_controller/state.py` | StateBuilder (input type `RevealedLabels`); table builders |
| `sciloop/llm_controller/audit.py` | prompt auditor (ID regex, whitelist, recomputation check, canary) |
| `sciloop/llm_controller/planner.py` | OpenRouter call (`chat.completions.create`, strict `json_schema`), endpoint preflight, response normalization (finish reasons, usage, reported cost), identity checks |
| `sciloop/llm_controller/dsl.py`, `allocate.py` | filter evaluation, ranking, Allocate (§5) |
| `sciloop/llm_controller/evaluate.py`, `ledger.py` | verdicts (§6), memory |
| `configs/sciloop_llm.toml` | shared tables identical to `sciloop.toml`; `[llm]` (provider, base URL, model, reasoning effort, seeds), `[llm.provider_prefs]`, dated `[llm.pricing]`; `[budget]` overridden to 5 rounds / 700 (the only difference from the shared tables); `[llm.pricing]`, `[llm.spend]`; policies `llm_s0` (only LLM arm), `scripted_c0`, `smoke_stub`; baselines `frozen = true` |
| `scripts/build_controller_metadata.py` | whitelisted, hash-pinned `controller_data/controller_metadata.csv.gz` (csv.gz: pyarrow is not installed locally; byte-deterministic) |
| `scripts/llm_baseline_first5_reference.py` | read-only extraction of the baselines' rounds 1–5 into `analysis_llm/` |
| `modal_llm.py` | reuses `modal_sciloop.image` and `volume`; `modal.Secret` for the API key; own manifest and locks |
| `tests/test_llm_*.py` | CPU tests with a **stub planner** (no API): schema, DSL, allocation invariants, oracle guard and canary, resume-reuses-plan, validator replay, no IDs in prompts, frozen baselines refused |

Edits to existing files mirror the earlier approved pattern:
- an additive rule branch in `loop.py` and `validate.py`;
- optional config fields;
- `acquisition.py`, `sciloop.toml`, `modal_sciloop.py` and all baseline outputs untouched.

**Staged execution after approval.** Each stage needs its own go-ahead.

| Stage | What | Cost |
|---|---|---|
| S0 | CPU tests with the stub planner | free |
| S1 | One live API call on the real round-1 state, **no reveal and no training**, to measure tokens, cost and plan quality | ≈ $0.15–0.35; API capped at $1.20 |
| S2 | Modal smoke on the miniature scratch root, stub planner | < $1 GPU |
| S3 | `llm_s0`, 5 rounds (700 evaluations) | ≈ $2–3; API capped at $2.00 |
| — | C0, further replicates, A1/A2 | not authorized; each needs separate approval |
