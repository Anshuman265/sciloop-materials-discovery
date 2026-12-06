# LLM controller: evaluation protocol (pre-registered)

**Status: approved with corrections, 2026-12-03 (S0 implemented).** This protocol is fixed before any LLM-controller oracle label exists. Any later change is recorded as a deviation, with its reason.

**Deviation D1 (2026-12-03, before S1; no LLM-controller label or API call existed yet).** On the user's instruction:
- the model changed from `claude-opus-5-5` to `claude-sonnet-5-5`;
- the campaign was cut from 18 rounds to **5 rounds** (200 seed + 5 × 100 = **700 evaluations**);
- the plan runs **one** LLM trajectory (`llm_s0`), with no automatic replicates and no A1/A2 ablations.

The reason is cost (target ≈ $7 in total). Every comparison uses the frozen baselines' **first five rounds only**. Their 18-round results are never compared with the 5-round campaign. The baselines themselves are unchanged and are not rerun.

**Deviation D2 (2026-12-03, before S1; still no LLM-controller label or API call).** On the user's instruction, the provider changed from Anthropic Claude to **Google Gemini**: model `gemini-3.8-flash`, SDK `google-genai` 3.7.0, Modal secret `gemini-api-key`. Prompts, schema, DSL, allocation, verdicts, leakage audit, feedback loop, budget and spend caps are unchanged. Cost accounting uses Gemini's dated price schedule. Every result in this protocol refers to the Gemini planner.

**Deviation D3 (2026-12-03, before any successful planning call; no LLM-controller label exists).** On the user's instruction, the provider changed from Google Gemini (two S1 attempts, both refused by Gemini with 503 and logged in `llm_dry_runs/s1_001/`, $0 spent) to **OpenRouter**, strict JSON-schema output with `require_parameters: true`, `openai` SDK 3.63.0, Modal secret `openrouter-api-key`. The first choice, `openai/gpt-oss-120b:free`, had no serving endpoint, and paid inference was ruled out. A free-model preflight on the real round-1 state (`llm_preflight/free_001`, `free_002_revisions`; no reveal, no training) selected **`baidu/ernie-5.5-flash-preview:free` pinned to provider Baidu** (`only = ["baidu"]`, `allow_fallbacks = false`). It produced schema-valid JSON on every call and a fully valid plan after one revision in 2/2 trials. NVIDIA Nemotron 3 Ultra was rejected (endpoint down; no structured outputs). Prompts, schema, DSL, allocation, verdicts, leakage audit, feedback loop, budget and spend caps are unchanged. Every result in this protocol refers to the OpenRouter planner.

**Deviation D4 (2026-12-04, after S1 with the free model; still no LLM-controller label exists).** With $5 of OpenRouter credits, the user chose reliability over a free model. From the live OpenRouter catalog the model is now **`anthropic/claude-sonnet-5.5`** (the design's original D1 model), pinned to the **Anthropic first-party endpoint** (`only = ["anthropic"]`, `allow_fallbacks = false`, `require_parameters: true`) and to the dated snapshot **`anthropic/claude-sonnet-5.5-20260928`** (`[llm].model_snapshot`). Before every call the endpoint list must show that snapshot on an eligible Anthropic endpoint (strict structured outputs, `max_completion_tokens` 128,000 ≥ 64,000, price ≤ $2 / $10 per 1M input/output tokens, cached input $0.10); after the call `response.model` must be the slug or that snapshot. The free-model S1 (`llm_dry_runs/s1_openrouter_001`, ERNIE, valid after one revision, $0) is kept unchanged as history; the paid S1 uses a new directory (`s1_openrouter_002`). Prompts, schema, DSL, allocation, verdicts, leakage audit, feedback loop, budget and the $1.20 / $2.00 API caps are unchanged.

**Deviation D5 (2026-12-04, before any paid call; the D4 configuration was never executed).** On the user's instruction, **no Anthropic model is used and no inference is routed to Anthropic**. OpenRouter stays the gateway. From the live catalog (non-Anthropic models with strict structured outputs, ≥ 128k context, ≥ 64k output, reasoning) the model is **`qwen/qwen4-max`**, pinned to snapshot **`qwen/qwen4-max-20261115`** and to upstream provider **Alibaba** (`only = ["alibaba"]`, `ignore = ["anthropic"]`, `allow_fallbacks = false`, `require_parameters: true`). The endpoint list (`/models/qwen/qwen4-max/endpoints`, checked 2026-12-04) shows one endpoint: provider Alibaba, tag `alibaba`, context 1,000,000, max output 131,072, structured outputs and `response_format` supported, $1.425 / $4.275 per 1M input/output tokens, cached input $0.07125, status 0, 100% uptime (30 min, 1 day). Considered and not chosen: `openai/gpt-6.2-sol` (OpenAI/Azure, $2 / $10; about 2.3× the cost under the same caps), `openai/gpt-oss-120b` (131k context, many quantized third-party hosts; weaker reasoning), `deepseek/deepseek-v4-pro` and `moonshotai/kimi-k3.1-pro` (third-party hosts with mixed quantization). The code now refuses any `anthropic/*` model, any `only` entry naming Anthropic, a missing `ignore = ["anthropic"]`, Anthropic endpoints in the preflight, and an Anthropic `response.provider` or model after the call. The paid S1 uses `llm_dry_runs/s1_openrouter_003/`; `s1_001` (Gemini) and `s1_openrouter_001` (ERNIE) are unchanged history, and `s1_openrouter_002` was never created. Prompts, schema, DSL, allocation, verdicts, leakage audit, feedback loop, budget and the $1.20 / $2.00 API caps are unchanged.

**Deviation D6 (2026-12-04, after S1 `s1_openrouter_003`, before S3; no campaign round exists).** Pre-production fixes on the user's instruction. (a) *Hypothesis ids.* Both S1 runs wrote the ledger form (`R01-H1`) as the plan id on their first call and needed one revision. Root cause: the system prompt never defined `id` (its only id example was the ledger form under `revises`), and `api_schema()` strips `pattern`, so the `^H[0-9]{1,2}$` rule was not enforced by strict decoding. The prompt now has an `id` line (H1, H2, … in listed order, no round prefix; the ledger form only in `revises`) and the schema's `id` is an enum `H1`…`H8` (8 = the hypothesis limit), which `api_schema()` keeps, so constrained decoding enforces it. Semantics are otherwise unchanged (same fields, rules, DSL, criteria, allocation); the hashes change: system prompt `1129e018…` → `213a24c5…`, schema `0940cce8…` → `d643820d…`. S1 logs keep their original hashes. (b) *Deferred Drive backups.* In S2 the round-2 upload finished 11 min after the round completed while the A100 waited. The campaign's GPU function now passes a deferred `backup_fn` (no upload); round validation, `round_complete.json` and volume commits are unchanged. A CPU function, `backup_experiment`, uploads and verifies (`rclone copy --immutable` + `check --one-way`) every completed round without a verified backup; the `campaign` entry point runs it after the GPU function, also after a failure. Per-round Drive copies therefore lag the volume by up to the campaign length; the Modal volume (committed after every round) stays the primary record.

**Deviation D7 (2026-12-04, before S3; no campaign round exists).** Final pre-production review on the user's instruction; no thresholds, budgets or caps changed. (a) *Planning instructions.* The S1 plan audit showed hypotheses whose filters or rankings did not test their claims (a listed arity with no picks, an interval sampled only at its low edge, a sigma-favouring ranking under a claim that sigma is uninformative, elements the model called over-predicted selected anyway, a "control" that duplicated greedy). The system prompt gained general consistency rules (groups, intervals, uncertainty, over-predicted elements, fill order and greedy references, statistical power); no S1 hypothesis or chemistry is encoded. Prompt fingerprint `213a24c5…` → `b60d3d15…`; schema unchanged (`d643820d…`). (b) *Pre-selection consistency audit* (`sciloop/llm_controller/consistency.py`): label-free and deterministic, run after allocation and before `selected.csv` or any reveal, written to `llm/consistency_audit.json`, recomputed in the round replay, and its flag codes carried into the ledger. It never changes a plan, quota, threshold or selection, and lists the claim text as not machine-verifiable. On the S1 plan it flags all five issues found by hand. (c) *Fail closed.* If no valid plan is obtained within the revision limit, the round stops before selection and oracle reveal (previously: a 100-pick greedy fallback). (d) *Spend pre-check.* The input-token bound now uses 1.5 characters/token (S1 measured 1.78 for Qwen4-Max; the previous 2.0 underestimated input by about 12%).

**Deviation D8 (2026-12-04, before S3; no campaign round exists).** On the user's instruction the partial greedy fallback is removed; no thresholds, budgets or caps changed. Picks come only from the plan's own hypotheses, including declared `accept_overflow` hypotheses continuing their own ranking. Quotas and rankings are never altered. (a) *Validator.* A plan whose hypotheses, including overflow, cannot fill the whole batch is now `infeasible`: it triggers a revision with the feasibility report, and on the last allowed attempt the round fails closed (`planning_failed_NNN.json`, `RoundAborted`). A shortfall that a declared overflow hypothesis absorbs stays `valid_with_shortfall`. (b) *Allocation.* If an accepted plan still cannot fill k picks, `allocate` raises `AllocationShortfall`; the runner writes `allocation_failed.json` and stops before `consistency_audit.json`, `selected.csv` and any oracle reveal. The validated plan, requests, responses and audit reports are kept, and the same command resumes the round with new append-only attempts. (c) The `fallback` column of `selected.csv` is kept for schema compatibility and is always false; `fallback_warn_share` is removed from the config. (d) The prompt says there is no automatic fill and asks the model to check eligible counts against quotas. Prompt fingerprint `b60d3d15…` → `211ca4a7…`; schema unchanged (`d643820d…`). A fresh planning-only S1 with this prompt uses `llm_dry_runs/s1_openrouter_004/`; `s1_openrouter_003` (Qwen4-Max, earlier prompt) is unchanged history.

**Deviation D9 (2026-12-04, after S1 `s1_openrouter_004`, before S3; no campaign round exists).** On the user's instruction, after a label-free review of the S1-004 plan (filters that did not encode their claims, OR-listed elements without picks, one-sided mu bounds ranked by mu_asc so the bound never shaped the selection). No objective, oracle, success threshold, budget, revision limit or spend cap changed. (a) *DSL:* new atom `elements_within` (every element of a candidate is a listed element or a member of a listed group; mixed elements and groups allowed; empty, duplicate or unknown values rejected; negate = contains an element outside the set). Plans without it remain valid. (b) *Audit v2* (`sciloop-consistency/2.0`): flags carry a severity. Critical: `listed_alternative_unpicked`, `bound_edge_concentration` (percentile-based, one- or two-sided mu/sigma bounds; all picks in the lowest or highest 25% of the eligible ranks when eligible >= 4 x picks; an outlier cannot hide it), `filter_constraint_violated` (defensive). Informational: `lowest_mu_slice_only`, `unconstrained_anion_formers` and `unconstrained_additional_elements` (elements the filter neither requires, allows nor excludes; stated as unconstrained, never as a contradiction of the claim), plus the version-1 codes. Each hypothesis reports element and arity counts, unconstrained elements, mu values and percentiles within its eligible region, and greedy top-k overlap. (c) *Selection-preview revision (fail closed):* for revisable planners (OpenRouter; C0 is pre-registered and only audited) a plan is accepted only if it is valid, allocates fully and has no critical flag. If a valid plan has critical flags and a call remains, a label-free preview built only from the audit (counts and mu statistics; no identifiers, formulas, chemical systems or labels; checked against every pool id) is sent once as a revision. If critical flags remain, or the revision is invalid and no later valid plan clears them, the round writes `consistency_failed_NNN.json` and stops before `selected.csv` and any reveal; the flagged plan never proceeds. Total calls per session stay <= 1 + `max_revisions` (3). (d) *Resume:* a logged response for an identical logged request is reused, so a resume never repeats a call that returned; an interrupted call (request without response) is sent once more. Terminal markers (`abort_`, `planning_failed_`, `consistency_failed_`) start a new append-only session. Per-attempt `consistency_audit_NNN.json`, `selection_preview_NNN.json` and the preview-revision request are re-derived in the round replay. (e) Prompt: composition rule, one-sided bound rule, critical/informational audit description. Prompt fingerprint `211ca4a7…` → `bd496104ec04c4e0129005473e5cd65724a9cc9ab3f9bf3c04b123fe0b97200a`; schema `d643820d…` → `40781cca5ca4d9f312f898095e62388d132f7a8bb74e3bed0af99cf39d767761`. A planning-only S1 with these changes uses `llm_dry_runs/s1_openrouter_005/`; `s1_openrouter_004` is unchanged history (its replay through audit v2 flags edge concentration in all six hypotheses, unpicked listed elements in H2/H5, and unconstrained composition in H4/H5/H6).

**Deviation D10 (2026-12-04, after the D9 implementation, before S1-005 and S3; no campaign round exists).** On the user's instruction. No objective, oracle, success threshold, budget, revision limit or spend cap changed. Severities that depend on what a hypothesis intends are now decided by explicit, machine-readable declarations, never by the claim text or the filter alone. (a) *Schema:* every hypothesis declares `selection_scope` (`top_ranked`: the claim is about the top of the ranking within the filter, e.g. "the lowest-mu candidates"; requires a non-random ranking; `region`: the claim is about the whole filtered region, including any declared mu/sigma interval), `composition_scope` (`restricted`: every element of every pick must belong to `allowed_composition`, which must be nonempty; `inclusive`: `allowed_composition` is the core of the class, possibly empty, and additional elements are permitted and reported; `unrestricted`: no composition-class claim, `allowed_composition` empty) and `allowed_composition` (elements of the pool and/or group names; duplicates and unknown names rejected). All three are required by the strict schema. (b) *Audit v3* (`sciloop-consistency/3.0`; preview `sciloop-selection-preview/2.0`): always critical: `listed_alternative_unpicked`, `composition_scope_violated` (restricted scope, a pick with an element outside `allowed_composition`; reports the offending elements and how many eligible candidates lie inside/outside the declared composition), `filter_constraint_violated`. Scope-dependent (critical for `region`, informational for `top_ranked`; each flag records `severity_basis`): `bound_edge_concentration` (unchanged test) and `region_edge_concentration` (no declared mu bound and every pick in the lowest/highest 25% of the region's mu ranks; replaces the informational `lowest_mu_slice_only`). The percentile statistics are recorded identically in both cases. Informational: `composition_additional_elements` (inclusive scope), and for `unrestricted` only the D9 heuristics `unconstrained_anion_formers` / `unconstrained_additional_elements`. Plans logged before D10 (S1-003, S1-004) are audited with conservative defaults (`region`, `unrestricted`) and marked `scope_declared: false`. (c) The selection preview carries each hypothesis's declarations and composition-scope diagnostics (element symbols and counts only; still checked against every pool id). (d) Ledger entries carry the declarations. (e) Prompt fingerprint `bd496104…` → `aaccd3e065abda4a914466863a3bb1321652f55d733c163f039a488d09b1eb2e` (9311 chars); schema `40781cca…` → `da43574bfb141c712ab66a3d579a98a23cdb1060ead9226982764c8aa2f2895e`.

**D10 amendment (2026-12-04, S1-005 readiness review, before S1-005; the only blocking fix).** `listed_alternative_unpicked` moves from critical to informational. An OR-clause admits any of its alternatives and does not require each to be represented, so an alternative that receives no pick is a coverage limitation, not a contradiction; as a critical flag it stopped legitimate hypotheses (e.g. the lowest-mu candidates of a union of families). The per-alternative coverage table (`alternative_coverage`: eligible and picked per alternative) is still recorded in every audit and preview, and the final report must state coverage limitations when a verdict is read as covering a named alternative. Critical codes are now `composition_scope_violated` and `filter_constraint_violated` (always) plus the scope-dependent edge codes for `region`. The prompt's audit paragraph lists the flag as informational. Prompt fingerprint `aaccd3e0…` → `8317b46c5eef22930d58666c44b4287e81b576ad69e0db7d5c85219cf6ceb174` (9280 chars); schema unchanged (`da43574b…`). No schema field, audit mechanism, threshold, budget, revision limit or spend cap changed.

**Deviation D11 (2026-12-04, after S3 `llm_s0`; applies only to new controller runs).** On the user's instruction, family-depletion feedback. State schema `sciloop-llm-state/1.1` adds `history.family_status`: each earlier hypothesis (rounds < r; deduplicated by filter + ranking, most recent kept, at most 16 rows) has its filter and ranking re-applied to the current unqueried pool (`state.family_status`, reusing `dsl.filter_mask` and `consistency._own_top`): remaining eligible count, best mu now, median mu of the next quota-sized set, the median selection-time mu of its earlier picks and the shift between them, plus the pool's lowest-mu batch median. Label-free (no oracle input; verified by scrambling every unrevealed label and by rebuilding with only earlier rounds on disk). Prompt: one 'Depletion' rule; fingerprint `8317b46c…` → `22b4fd4226035733da33f166211d8d41ed6cdac22dfa57e199855f2d6332d15a` (9965 chars); schema unchanged. S3 `llm_s0` states are 1.0 and are replayed with the 1.0 builder (byte-identical). No model, provider, allocation, threshold, budget or cap changed.

**Deviation D12 (2026-12-04, after S3 `llm_s0`; new arm only).** On the user's decision, one further five-round campaign, policy `llm_carbon_s0` (`configs/sciloop_llm_carbon.toml`): model `google/gemini-4-carbon`, snapshot `google/gemini-4-carbon-20261110`, OpenRouter endpoint pinned by exact tag `google-vertex/global` (`only = ["google-vertex/global"]`, `ignore = ["anthropic"]`, `allow_fallbacks = false`), reasoning effort `medium` (S1 `s1_carbon_001` at `high` was truncated at 32,000 tokens, all reasoning; S1 `s1_carbon_002` at `medium` returned a valid plan, 0 critical flags, 100 picks, $0.3766, 229 s), pricing $4 / $20 / $0.20 per 1M tokens, client timeout 1,800 s, campaign cap $4.00 (dry-run cap $1.20). State schema 1.1 with family-depletion feedback (D11), prompt `22b4fd42…`, schema `da43574b…`; seed, pool, surrogate, training, allocation, thresholds, budget (5 × 100) and replicate 0 are identical to `llm_s0`. Provider matching in the endpoint preflight is by exact tag (Alibaba/Qwen behaviour unchanged). **The completed Qwen4-Max campaign `llm_s0` (466/500 hits, $0.47) is the historical reference only; Qwen is not rerun. The comparison is NOT a controlled model-only comparison:** `llm_s0` used state schema 1.0 without family-depletion feedback (prompt `8317b46c…`), effort `high` and provider Alibaba, so any difference mixes the model, its effort setting, the provider and the feedback change. One trajectory per arm; results are descriptive. `analysis_llm/scripts/llm_analysis.py --policy llm_carbon_s0` writes to `analysis_llm/llm_carbon_s0/` and records this note in its manifest.

**Asymmetric consistency gating (D10, explicit protocol statement).** The pre-registered C0 planner and the LLM planner are run through the same state, DSL, allocator and consistency audit, but only the LLM planner is *gated*: (i) C0 (`ScriptedPlanner.consistency_gate = False`) is frozen. Its rule (`C0_RULE` c0/1.0: filters, rankings, quotas, criteria, forecasts) is unchanged; to satisfy the D10 schema every C0 hypothesis carries the descriptive declarations `top_ranked` / `unrestricted` / `[]` (`planner.C0_SCOPES`), which change no filter, ranking, quota or criterion, and a test proves the C0 allocation is identical with and without them. C0 is audited and its flags (including any critical ones) are recorded, but it is never revised, previewed or stopped by the audit. (ii) The LLM planner (`OpenRouterPlanner.consistency_gate = True`) gets one label-free selection-preview revision when critical flags occur and fails closed if they remain. Consequences for reporting: the raw C0 outputs (plans, audits, picks, verdicts; including the C0 dry-run artefacts made before D10) are preserved unmodified and never re-audited in place; `allocation_report.json` and `plan_validated.json` of every round record `planner` and `consistency_gate`; the final report must present C0 as "pre-registered C0 policy, ungated (audited only)" and the LLM as "LLM policy with consistency gating (D9/D10)", must report the number of preview revisions and `consistency_failed` rounds of the LLM run, must report C0's critical flags as recorded rather than as failures, and must not describe the comparison as symmetric. Any LLM-vs-C0 difference is attributed to the LLM policy *including* its gate; the gate is not separable from the LLM in this design (no ungated LLM arm is run).

## 1. What must be shown, and what cannot be claimed

The research question is whether LLM-made acquisition decisions beat conventional policies. A favorable answer needs **both** of the following:

1. **Outcome:** more actual oracle discoveries than the baselines at matched budget.
2. **Attribution:** the gain comes from the LLM's decisions, not from the retrieval scaffold (filters, quotas, per-system caps) or from memorized dataset labels.

Without (2), a positive result shows only that *some* region-based policy helped. Without (1), favorable forecasts or plausible-sounding rationales are not evidence. Throughout, every table marks each number as an **oracle outcome** (revealed labels) or a **model forecast** (surrogate or LLM predictions).

## 2. Arms

| Arm | Description | Runs | Priority |
|---|---|---|---|
| Greedy, Random, Uncertainty, Hybrid | **frozen** Phase 3 trajectories, **rounds 1–5 only** (`analysis_llm/baseline_first5_reference.csv`) | 1 each (existing, not rerun) | — |
| **LLM** `llm_s0` | full controller (architecture doc), OpenRouter `baidu/ernie-5.5-flash-preview:free` (Baidu) | **1 trajectory** (LLM sampling cannot be fixed; further replicates need separate approval) | core |
| **C0 scripted planner** `scripted` | Same state, DSL and allocator; **fixed rule-based plan**, no LLM. Pre-registered rule: 60 × `mu_asc` over μ ≤ 0 with `max_per_chemsys` 2; 15 × the element with the most negative revealed median residual (n ≥ 5), μ ∈ [0.1, 0.25]; 15 × unqueried quaternaries, μ ≤ 0.05, `mu_minus_k_sigma` k = 1; 10 × σ-quantile [0.9, 1], μ ≤ 0.1, `sigma_desc`. Overflow goes to the first block. Criteria: `hit_rate_at_least` 0.8 / `median_residual_below` 0 / `hit_rate_at_least` 0.5 / `median_abs_residual_at_least` 0.05; block 2 is dropped (quota to block 1) if no element qualifies; forecasts are fixed placeholders and not interpreted. Code: `planner.scripted_c0_plan` (`C0_RULE`). | 1 (deterministic, 5 rounds; GPU-only, needs its own approval) | core |
| *A1 anonymized chemistry (not authorized)* | As LLM, but every element symbol in the state and DSL is replaced by a consistent per-run random token (e.g. `E17`). Prototype labels without elements are kept. Isolates the contribution of chemical identity knowledge, including any memorization. | 0 (separate approval) | deferred |
| *A2 memory-free (not authorized)* | As LLM, but the ledger and notebook are removed; family tables still include revealed outcomes. Isolates explicit hypothesis memory. | 0 (separate approval) | deferred |

All arms share the same:
- pool, seed and pretrained ensemble (round 1 uses the same `initial_unlabeled_pool.csv` predictions);
- oracle and its access rules;
- 5 × 100 budget (700 evaluations including the seed; baselines truncated at their round 5);
- training protocol and member seeds.

With one LLM trajectory, LLM sampling variability is **not estimated**. Every result describes one trajectory (§6).

## 3. Primary endpoint

**Cumulative stable discoveries** $H(B)$, the count of evaluated materials with oracle ≤ 0.1 eV/atom, at B = 200, 300, …, 700.

- Reported both including the shared seed (103 seed hits) and acquired-only.
- Baseline reference, acquired-only, rounds 1–5 [M] (from `analysis/round_metrics_discovery.csv`, cross-checked pick by pick against `analysis/trajectories.csv`):

  | B | 300 | 400 | 500 | 600 | 700 |
  |---|---|---|---|---|---|
  | Greedy | 92 | 188 | 287 | 385 | **482** |
  | Random | 60 | 118 | 171 | 222 | **274** |
  | Hybrid | 43 | 74 | 93 | 119 | **147** |
  | Uncertainty | 37 | 58 | 78 | 83 | **106** |

- **Confirmatory contrast:** acquired hits at B = 700, comparing the single LLM trajectory with each baseline's round-5 value and with C0 at its round 5.
- Secondary summary: normalized area under the discovery curve.

## 4. Secondary endpoints

| # | Metric | Outcome or forecast? |
|---|---|---|
| S1 | Best and median E_hull of acquired materials, per budget | outcome |
| S2 | Discovery rate per round | outcome |
| S3 | Chemical and structural diversity: Phase 3 `s6_diversity.py` definitions (elements, chemical systems, prototypes, entropies, top-element share, top-10 chemical-system share; overall, per round, hits only) plus embedding redundancy (nearest-neighbor cosine among a round's picks, pairs with cos > 0.995, repeated reduced formulas) | outcome (descriptive) |
| S4 | Surrogate improvement: round-r ensemble MAE, RMSE, R² and Spearman on MP test and on the **common WBM hold-out** (Phase 3's 20k minus anything any new arm queried; baselines recomputed on the same subset from saved predictions) | outcome (evaluation-only labels) |
| S5 | **Hypothesis success rate**: fraction of hypotheses `supported` / `refuted` / `inconclusive` under their own pre-stated criterion, by type and round; quota-fill rate reported separately | outcome-based verdicts (forecasts play no part) |
| S6 | **Forecast skill**: hypothesis-level Brier score and calibration of LLM hit-rate forecasts vs the seed-calibrated surrogate forecast for the same picks | forecast vs outcome |
| S7 | **Decision influence** (label-free): share of picks from LLM hypotheses (100% by construction since D8; overflow share reported); overlap with Greedy, Uncertainty and Hybrid top-100 on the same pool; counterfactual difference vs the C0 plan on the same state; hypothesis-type mix over rounds | decision trace |
| S8 | Reliability: validation-failure rate, revision calls per round (≤ 2), `llm_failure` rounds, model-identity aborts, refusals | process |
| S9 | Cost per round: input, cached and output tokens; API $; GPU $; wall-clock for the planning and training stages | process |
| S10 | *Reproducibility across replicates: not estimable with one trajectory.* Replaced by within-run decision stability: plan replay is exact (integrity check 4) and the hypothesis-type mix is reported over the five rounds. | decision trace |
| S11 | Feedback use: after a `refuted` verdict, the fraction of next-round hypotheses in the same region that are revised, rather than repeated unchanged | decision trace |

## 5. Optional analyses (each requires separate approval because it reads stored labels beyond each arm's own reveals)

- **Same-pool counterfactuals.** For each LLM round, what would Greedy's rule or C0 have found on that exact pool? Uses stored labels for evaluation only, as approved for Phase 3. This separates "chose different materials" from "chose better materials".
- **Memorization probe.**
  - Ask the LLM, with no surrogate data, to rank 500 compositions drawn from materials never queried by any arm, then score the ranking against stored labels.
  - A strong ranking from composition alone indicates prior knowledge or memorization of WBM/MP stability.
  - It would be interpreted together with A1, if A1 is later authorized.

## 6. Statistical analysis

- **What varies:**
  - LLM: n = 1 trajectory; sampling variance is unknown.
  - C0: deterministic, 1 run.
  - Baselines: 1 trajectory each, unknown run-to-run variance.
  - Random: known analytically. At 500 acquisitions, with the pool rate implied by Phase 3 (967/1,800 ≈ 0.537), the mean is ≈ 269 and the sd ≈ 11. The observed first-five value is 274.
- **Reporting:**
  - Per budget B = 300…700: the LLM value, each baseline's value and the difference. Every trajectory is plotted.
  - **No significance claims** against single-run arms.
  - Against Random, comparison with the analytic distribution is valid.
- **Wording rules (pre-registered, single trajectory):**
  - Every claim is phrased as being about **this trajectory**, e.g. "In a single 5-round run, the LLM controller acquired N hits versus M for Greedy's first five rounds." Nothing is generalized to the LLM controller as a method.
  - "More than X" only if the LLM's acquired hits at B = 700 exceed X's round-5 value by more than 3% of X's value. "Comparable to X" if the difference is within ±3%. "Fewer than X" otherwise.
  - "The LLM planner outperformed the pre-registered scripted planner (C0) in this run" uses the same 3% rule. This is the only attribution claim, and it requires the C0 run. C0 is one fixed rule, so no claim of general superiority over rule-based or scripted planning is made. With no A1 run, no chemical-identity attribution is made: any gain over C0 is attributed to the LLM's plans as a whole, which may include memorized knowledge (§5).
  - Rationales and landscape text are reported as qualitative illustrations, never as evidence of performance.
- **No bootstrapping of individual picks** within a trajectory: rounds are dependent.
- **Confirmatory test:** only §3. Everything else is exploratory.

### Pre-registered hypotheses (none claimed in advance)

| ID | Hypothesis |
|---|---|
| H1 | LLM acquired hits at B = 700 are within 3% of Greedy's first five rounds (≥ 468 of Greedy's 482) or above it |
| H2 | LLM exceeds Random, Uncertainty and Hybrid (their first five rounds) at every budget from 500 to 700 |
| H3 | LLM exceeds the pre-registered C0 planner (decisions add value over this specific scripted plan on the same scaffold) |
| H4 | LLM hypothesis forecasts have a lower Brier score than surrogate forecasts for the same picks |
| H5 | *Not tested (A1 not authorized).* |
| H6 | LLM's round-5 ensemble has lower common-hold-out MAE than Greedy's round-5 ensemble |
| H7 | LLM has lower chemical concentration and redundancy than Greedy over rounds 1–5 |

Context for H1 [M]: Greedy's hit rate over its first five rounds was 96.4% (482 of 500), so the headroom for more hits is very small. A null result on H1 alongside positive H4, H6 or H7 is a meaningful finding and will be reported as such.

## 7. Integrity checks (run before any metric)

1. Re-scan every logged prompt: no `wbm-` IDs, no forbidden fields.
2. Recompute every state from its logged allowed inputs and confirm the auditor's byte-identical result.
3. Canary test results attached.
4. Every selection replays exactly from (`state`, `plan_validated.json`, seeds), via `validate_round`.
5. Reveal-log order: each `selected.csv` hash is logged before its reveal entry.
6. Exactly 700 unique evaluations per new arm (200 seed + 5 × 100), exactly five `round_complete.json` markers and no `round_06`. No overlap with the common hold-out.
10. Baseline reference: `analysis_llm/baseline_first5_reference.json` input hashes equal the Phase 3 files. Only rounds ≤ 5 appear in any comparison.
11. API spend per call and per campaign is within the `[llm.spend]` caps; any `SpendCapExceeded` abort is logged.
7. Model actually served (from responses) equals the configured model for every response used for a plan; mismatches exist only as logged aborted attempts.
8. Phase 3 baseline input hashes equal `analysis/analysis_manifest.json` (baselines untouched).
9. Prompt, schema, configuration and C0 rule hashes equal those frozen at launch.

## 8. Cost plan

Estimates use OpenRouter `qwen/qwen4-max` (Alibaba endpoint, D5) at $1.425 / $4.275 per 1M input / output tokens (reasoning billed as output), re-quoted from S1's measured tokens (free-model S1: 9.1k + 10.9k prompt, 8.5k + 3.0k completion tokens, i.e. ≈ $0.08 at Qwen4-Max prices; its tokenizer and reasoning length will differ). Spend is tracked from both the configured rates and OpenRouter's reported cost (the larger counts) and capped. Training runs on the A100-40GB at about 6.5 min per round. Estimates are re-quoted after stage S1 measures real tokens.

API spend is **enforced in code**. Before each request, the runner adds the worst-case cost of that call (full input uncached plus `max_tokens` of output at the schedule's rates; with a zero-price schedule the cap binds on OpenRouter's reported cost) to the spend already logged. If the total would exceed the cap, it writes `abort_NNN.json` (`SpendCapExceeded`) and sends nothing.

| Stage | API | GPU / CPU | Estimate | Hard cap |
|---|---|---|---|---|
| S1 one live planning call (no reveal; paid model, D5) | ≈ $0.05–0.15 (1 call + ~1 revision; worst case $0.60) | < $0.10 CPU | ≈ $0.1–0.25 | API ≤ **$1.20** (`dry_run_max_usd`) |
| S2 Modal smoke, stub planner | $0 | < $1 | ≈ $0.5–1 | target ≤ $1 |
| S3 LLM campaign `llm_s0`, 5 rounds | ≈ $0.45–0.9 (5–8 requests; S1 measured $0.092 first call + $0.023 revision) | ≈ $1.6–2.0 A100 (training ≈ 6.5 min + planning call ≈ 3.5 min per round; Drive upload moved to CPU, D6) + < $0.05 CPU backup | ≈ $2.1–2.9 | API ≤ **$2.00** (`campaign_max_usd`) |
| Final analysis (CPU) | $0 | < $1 | < $1 | — |
| **Total (S1–S3 + analysis)** | | | **≈ $1.6–2.8** | target ≈ $7 |
| *C0 scripted, 5 rounds (separate approval)* | $0 | ≈ $1.2–1.5 | ≈ $1.5 | — |
| *Further replicates, A1/A2 (not authorized)* | $0 API | ≈ $1.3 each | ≈ $2.5 each | — |

## 9. Outputs (new top-level directory `analysis_llm/`; Phase 3 `analysis/` is read-only)

- `baseline_first5_reference.{csv,json}`: frozen baselines, rounds 1–5, with input hashes. Produced by `scripts/llm_baseline_first5_reference.py`, which refuses to overwrite a differing file.
- `llm_metrics_summary.csv`, `llm_round_metrics.csv` (Phase 3 column conventions, rounds 1–5), `llm_heldout_metrics.csv`.
- `hypotheses.csv`: every hypothesis with filter, quota, forecasts, outcomes and verdicts.
- `decision_influence.csv`, `cost.csv`.
- `figures/`:
  - discovery curves for B = 200–700 with the baselines truncated at round 5, and C0 if it was run;
  - hits per round;
  - forecast calibration (LLM vs surrogate);
  - hypothesis success by type;
  - Greedy-overlap and overflow share;
  - held-out MAE vs round;
  - diversity and redundancy;
  - cost per round.
- `llm_evaluation_report.md`, with outcome and forecast columns separated, a deviations section (D1) and a limitations section (single trajectory, 5 rounds).
- `llm_evaluation_manifest.json`: input and output hashes, prompt and schema hashes, model IDs actually served, seeds and approvals.

## 10. Interpretation guide (fixed now)

| Pattern | Allowed conclusion |
|---|---|
| LLM > baselines, LLM > C0 | In this single 5-round run, LLM decisions found more hits than the baselines' first five rounds and the pre-registered C0 planner (single-trajectory and single-baseline caveats; possible memorization per §5; no general claim about scripted planners) |
| LLM > baselines, LLM ≈ C0 | The region-based scaffold helps; no evidence the LLM's reasoning adds to the pre-registered C0 plan |
| LLM ≈ Greedy on hits, better S4/S3 | The LLM trades nothing in discoveries for a better or more diverse surrogate |
| LLM < Greedy | Quantified cost of LLM-directed exploration; S5/S6 show whether its hypotheses or its forecasts failed |
| Strong memorization probe | All LLM gains are reported as possibly contaminated |
| Any pattern | Valid for B ≤ 700 only. Nothing is extrapolated to 18 rounds or 2,000 evaluations |
