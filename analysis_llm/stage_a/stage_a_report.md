# SciLoop Stage A: controller replay on identical historical states

> **This is a retrospective controller comparison, not a discovery campaign.**
> - Every model re-planned the **same five saved `llm_carbon_s0` round states**. The state for round r was
>   built from Carbon's own earlier picks and reveals, so a model's picks never changed its later states.
> - Oracle hits are **retrospective metrics**: the precomputed WBM DFT labels of the picked materials were
>   looked up afterwards. The models never saw them. No oracle reveal, surrogate training, GPU job or new DFT
>   calculation was performed.

## Protocol

- **States.**
  - `active_learning/llm_carbon_s0/round_01..05/llm/state.json` (sha `9255c003…`, `134e3d30…`, `cf4522ab…`,
    `f1dfec48…`, `79f8bc45…`).
  - Before any call, each state was rebuilt byte-identically from the Carbon experiment's stored inputs, and
    the rendered user message was checked equal to Carbon's logged round-r request.
- **Identical for every model:**
  - system prompt `22b4fd42…`, output schema `da43574b…`, state schema 1.1 with family-depletion feedback;
  - validator and revision rules (at most 2 revisions, one selection-preview revision, consistency gate);
  - allocation on Carbon's round-r candidate frame (`pool_predictions.csv`), RNG stream replicate 0, round r;
  - `max_tokens` 32,000 (retry 64,000), reasoning effort **medium**, timeout 1,800 s.
- **Code.**
  - `sciloop/llm_controller/stage_a.py` reuses `LLMExperimentRunner._plan`, `_allocate_or_stop` and
    `_final_audit` unchanged. `modal_llm.py::stage_a` runs it on a CPU container.
  - New config only for Astra (`configs/sciloop_llm_astra_stage_a.toml`). The Fable and Carbon replays use the
    unchanged campaign configs (sha `34844803…`, `0dacbd78…`).
- **Outputs.**
  - Replays: `llm_stage_a/<model>/round_NN/` on the volume.
  - Analysis: `analysis_llm/stage_a/`, produced by `analysis_llm/scripts/stage_a_analysis.py`.

| Model | Model ID / snapshot (from the OpenRouter endpoint list) | Pinned endpoint | Served (every successful call) | Price in / out (USD per 1M tokens) |
|---|---|---|---|---|
| Claude Fable 5.2 | `anthropic/claude-fable-5.2` / `-20261109` | `anthropic` | Anthropic | 8 / 40 |
| Gemini 4 Carbon | `google/gemini-4-carbon` / `-20261110` | `google-vertex/global` | Google | 4 / 20 |
| GPT-6.2 Astra | `openai/gpt-6.2-astra` / `-20261117` | `openai` (standard tier) | OpenAI | 8 / 40 |

All endpoints were pinned with `allow_fallbacks = false` and `require_parameters = true`.

## Results

### Hits and selection (5 rounds × 100 picks; hit = E_hull ≤ 0.1 eV/atom, ORACLE, retrospective)

| Controller | R1 | R2 | R3 | R4 | R5 | **Hits / 500** | E_hull ≤ 0 | Overlap with the round's greedy top-100 |
|---|---|---|---|---|---|---|---|---|
| **Carbon (replay)** | 97 | 98 | 89 | 96 | 95 | **475 (95.0%)** | 323 | 145 |
| **Astra (replay)** | 94 | 97 | 96 | 91 | 96 | **474 (94.8%)** | 320 | 222 |
| **Fable (replay)** | 93 | 94 | 92 | 92 | 92 | **463 (92.6%)** | 307 | 267 |
| Greedy top-100 on the same states (surrogate μ only) | 92 | 94 | 96 | 91 | 87 | 460 (92.0%) | 317 | 500 |
| Carbon's original campaign picks (same states) | 97 | 98 | 93 | 96 | 93 | 477 (95.4%) | 333 | 173 |

- **Earlier campaigns** (different states, so context only): Fable campaign 477, frozen Greedy campaign 482.
- **Greedy here** is the "greedy top-100" row: a same-state reference. It is not the frozen Greedy campaign.
- **Pairwise overlap** (sum over 5 rounds, out of 500):

  | | Overlap |
  |---|---|
  | Fable–Astra | 328 |
  | Fable–Carbon | 289 |
  | Carbon–Astra | 265 |
  | Carbon replay–Carbon campaign | 349 |

  The last line means a fresh Carbon sample on identical states reproduced about 70% of its own original
  picks (`stage_a_pairwise_overlap.csv`).

Differences (Fisher exact test on 500 picks each; descriptive):

| Comparison | Difference | p |
|---|---|---|
| Astra vs Fable | +2.2 points (474 vs 463) | 0.19 |
| Astra vs Carbon | −0.2 points (474 vs 475) | 1.0 |
| Fable vs Carbon | −2.4 points (463 vs 475) | 0.15 |
| Astra vs same-state greedy top-100 | +2.8 points | 0.10 |
| Carbon vs same-state greedy top-100 | +3.0 points | 0.07 |
| Fable vs same-state greedy top-100 | +0.6 points | 0.81 |
| Carbon replay vs Carbon campaign picks | −0.4 points | 0.88 |
| Fable replay vs Fable campaign (different states) | −2.8 points | 0.08 |

### Diversity (500 picks, Phase 3 definitions)

| | Prototypes | Chemical systems | Elements | Element entropy | Top element (share of picks) | Quaternary+ |
|---|---|---|---|---|---|---|
| Carbon | **208** | **393** | 65 | 3.69 | Pa 24% | 27% |
| Fable | 189 | 386 | **72** | 3.68 | Pa 28% | 26% |
| Astra | 183 | 369 | 70 | 3.65 | Pa 33% | 34% |
| Greedy top-100 (same states) | 159 | 281 | 62 | 3.46 | Pa 42% | 16% |

### Hypotheses (ORACLE verdicts, retrospective; FORECAST skill)

| | Hypotheses | Supported | Inconclusive | Refuted | Pick-weighted LLM forecast | LLM Brier | Surrogate Brier |
|---|---|---|---|---|---|---|---|
| Fable | 29 | 23 | 6 | 0 | 0.894 | 0.076 | 0.069 |
| Carbon | 29 | 22 | 7 | 0 | 0.910 | 0.055 | 0.048 |
| Astra | 22 | 14 | 8 | 0 | 0.944 | **0.051** | 0.051 |

- Astra used fewer, larger hypotheses: 4–5 per round, versus 5–7 for the others.
- Six of Astra's 11 replication hypotheses were inconclusive.
- Only Fable and Carbon proposed surrogate-weakness probes; all of these were inconclusive.
- Verdicts are computed with the campaign's own `evaluate_plan`, on retrospective labels.

### Execution and cost

| | Fable | Carbon | Astra |
|---|---|---|---|
| Valid structured output | 5/5 rounds; 1 invalid first reply (R4: a claim over 400 characters), fixed by 1 revision | 5/5, no revisions | 5/5, no revisions |
| Critical consistency flags in accepted plans | 0 | 0 | 0 |
| Billed calls | 6 | 5 | 5 (+3 refused with HTTP 402, $0; see below) |
| Input / output / reasoning tokens | 138,279 / 21,527 / 2,707 | 93,295 / 18,369 / 87,462 | 63,170 / 9,850 / 62 |
| API latency (total) | 293 s | 1,579 s | **145 s** |
| API cost | $2.08 | $2.49 | **$1.03** |
| Cost per retrospective hit | $0.0045 | $0.0052 | **$0.0022** |

- **Stage A spend: $5.5983.** The cap was $8.75: the user's $13 cap, limited by the remaining credit. No call
  was blocked by the spend guard.
- **Account usage:** OpenRouter usage rose from $6.2451 to $11.8434, leaving about $3.16 of the $15 credit.
- **GPU:** none (CPU containers only).

## Decisions

1. **Does Astra improve on Fable and Carbon under identical states?**
   - Astra beats Fable by 11 hits (p = 0.19), ties Carbon (474 vs 475, p = 1.0), and beats the same-state
     greedy top-100 by 14 (p = 0.10).
   - **Descriptively it is level with Carbon and ahead of Fable; no difference is statistically supported.**
2. **Meaningful or descriptive?** **Descriptive.**
   - Every LLM-vs-LLM difference has p ≥ 0.15.
   - The run-to-run spread of one model on identical inputs is of the same order: the Carbon replay vs Carbon
     campaign picks differ by 2 hits with only 70% pick overlap, and Fable's replay scored 14 fewer hits than
     its campaign.
   - One sample per model and state, with no replicates, cannot separate model quality from sampling noise.
3. **Most cost-efficient: Astra.**
   - $1.03 for 474 hits, about half Fable's cost per hit and 42% of Carbon's.
   - Latency was 145 s versus 293 s and 1,579 s.
   - It used almost no reasoning tokens (62).
4. **Does any candidate merit a future independent campaign?**
   - Astra is the only untested candidate that matched the best controller here at the lowest cost and
     latency, so it is the one worth a campaign *if* one is wanted.
   - The evidence is not strong enough to expect it to beat Carbon or Fable.
   - Before any campaign, the cheaper and more informative step would be replicate replays (several samples
     per model per state) to estimate sampling variance.
   - **No campaign was launched.**

## Issues

| Issue | Decision |
|---|---|
| Astra rounds 3–5: first attempt refused by OpenRouter with HTTP 402 ("would exceed your available credits given your current in-flight requests"); no tokens billed. The replay runner had wrongly treated this API error as a final planning failure. Fixed: only the campaign's fail-closed markers (`planning_failed_`, `consistency_failed_`) are final now. The three failure summaries were archived to the scratchpad and removed, and the rounds were retried once on the same pinned model and provider. All three succeeded. The 402 request/response/abort logs are kept. | READY (fixed) |
| One sample per model per state; LLM sampling variance not estimated | ACCEPTED LIMITATION |
| States come from Carbon's trajectory (Carbon's earlier choices shape every replay); not a counterfactual campaign | ACCEPTED LIMITATION |
| Astra and Fable at medium effort produced almost no reasoning tokens (62 and 2,707) | ACCEPTED LIMITATION |
| Remaining OpenRouter credit is about $3.16: too little for a further campaign at Fable/Astra prices without a top-up | ACCEPTED LIMITATION |

**Overall: READY.** All 15 replays are complete and valid, on identical verified inputs. Conclusions are
descriptive only.
