# SciLoop: final scientific evaluation

**Project status: CLOSED — READY FOR SUBMISSION (2026-12-05).** All experiments are frozen.

*Consolidated evaluation of the completed SciLoop experiments (ENM5310). Read-only: no experiment was rerun, no
oracle label was shown to any controller, no checkpoint, campaign output or campaign config was modified, and no
API credit was spent. No new DFT calculations were performed: every "oracle" value is a stored WBM DFT label.*

**Evidence labels**
- **[M] measured:** read directly from campaign artifacts, such as revealed labels of acquired materials, logged
  plans, or cost records.
- **[D] derived:** computed from those artifacts, such as Fisher tests, bootstraps and decompositions.
- **[D-retro] retrospective:** uses stored labels of materials that were *not* acquired, for evaluation only, the
  same use as in Phase 3 and Stage A. These labels never reached a controller.
- **[S] speculation:** an interpretation consistent with the data but not tested.

**Three evaluation settings, never pooled:**

| Setting | What it is | Where |
|---|---|---|
| **Phase 3 baselines** | 4 fixed acquisition rules × 18 rounds × 100 picks; one trajectory each | `analysis/analysis_report.md` |
| **Full campaigns** | 5 closed-loop rounds × 100 picks (B = 700); each controller's choices shape its own later states | §6–§8 of this report |
| **Stage A replay** | 3 LLMs re-planned the *same five saved Carbon states*; no reveals or retraining; hits looked up afterwards | §9 of this report, and `analysis_llm/stage_a/stage_a_report.md` |

The campaign comparison uses the frozen baseline trajectories truncated at their round 5.

Regenerate the report's analyses and figures with:

```bash
python analysis_llm/scripts/final_astra_behavior.py    # analysis_llm/final/*.csv
python analysis_llm/scripts/final_figures.py           # analysis_llm/final/figures/final01-07
python analysis_llm/scripts/final_architecture.py      # analysis_llm/final/figures/final00_architecture
```

All three are CPU only and read existing artifacts only. Per-arm numbers come from
`analysis_llm/{.,llm_carbon_s0,llm_fable_s0,llm_astra_s0}/` and are cross-checked in §13.

---

## 1. Summary

1. **[M] Hits.** A hit is an acquired material with oracle E_hull ≤ 0.1 eV/atom. Over 500 acquisitions after the
   shared 200-material seed:

   | Controller | Hits / 500 |
   |---|---|
   | Astra (GPT-6.2 Astra) | **486 (97.2%)** |
   | Greedy | 482 (96.4%) |
   | Carbon (Gemini 4 Carbon) | 477 (95.4%) |
   | Fable (Claude Fable 5.2) | 477 (95.4%) |
   | Qwen (Qwen4-Max, earlier controller version) | 466 (93.2%) |
   | Random | 274 (54.8%) |
   | Hybrid | 147 (29.4%) |
   | Uncertainty | 106 (21.2%) |

   The pool base rate is 53.7%.
2. **[D] Significance.** Each controller has a single trajectory. **No hit-rate difference among Astra, Greedy,
   Carbon and Fable is statistically supported.** Fisher exact p-values: Astra vs Greedy 0.59; Astra vs Carbon or
   Fable 0.18; Greedy vs Carbon or Fable 0.52. All of them beat Random, Hybrid and Uncertainty decisively
   (p < 1e-60).
3. **[M]+[D] Astra traded depth for breadth near the hull.** It had the most hits within 0.05 eV/atom (447), but
   fewer materials at or below the hull than Greedy (313 vs 347). That difference has nominal p = 0.028, but it
   is post hoc and one of several comparisons.
4. **[M] Fluorides.** 58% of Astra's picks contain fluorine.
   - This came from a plan that started from 6/6 fluoride hits in the seed and observed fluorides being
     under-predicted by the surrogate.
   - The fluoride quota grew round by round: 25 → 45 → 60 → 70 → 90.
5. **[M] Hypotheses and calibration.**
   - Hypotheses changed *which* materials were picked: only 36% of Astra's picks were in its own surrogate's greedy
     top-100.
   - **[D-retro]** They did not measurably change *how many* hits it got. Astra's own surrogate, used greedily on
     the same states, would have found 481, against Astra's 486 (p = 0.48).
   - Astra's hit-rate forecasts beat the surrogate's calibrated probabilities (Brier 0.029 vs 0.032; cluster
     bootstrap 95% CI of the difference −0.006 to −0.001). That is a small effect, within one trajectory.
6. **[M] Cost.** The full LLM-controlled campaigns cost $0.47–$2.50 in API calls and 36–56 A100-minutes each.
   Astra was the cheapest schema-1.1 arm, at $0.74.

**Not claimed:**
- that any LLM controller beats Greedy;
- novelty of the method;
- that the "discoveries" are new materials;
- that the hits are thermodynamically stable. A hit within 0.1 eV/atom of the hull includes metastable materials.

---

## 2. Scientific motivation and problem formulation

**Motivation.** High-throughput DFT is the bottleneck in screening hypothetical inorganic crystals. Active
learning asks which few candidates are worth an expensive evaluation, given a cheap surrogate and a fixed budget.

**Formulation.**
- **Pool:** a discrete candidate set P (WBM, 215,288 non-seed structures).
- **Budget:** B = 700 oracle evaluations, made up of 200 shared random seeds plus 5 rounds of 100.
- **Objective:** maximise the number of acquired materials with E_hull ≤ τ = 0.1 eV/atom (a "hit").
- **Each round:**
  1. A surrogate predicts μ (mean) and σ (ensemble standard deviation) for every unqueried candidate.
  2. A controller chooses 100 candidates.
  3. Their labels are revealed only after selection.
  4. The surrogate is fine-tuned on everything revealed so far.

**Research question.** Can an LLM "scientist" choose which hypotheses to test and do at least as well as a strong
greedy baseline? The LLM sees structured, label-free summaries of the pool and the history. Deterministic code
selects the materials, and every decision is auditable.

## 3. Data and oracle

| Item | Value | Source |
|---|---|---|
| Candidate pool | WBM, 215,488 structures; 215,288 after removing the 200-structure seed | `configs/sciloop.toml`, Phase 3 §2 |
| Oracle label | stored WBM `e_above_hull_mp2020_corrected_ppd_mp` (DFT, MP2020 corrections, **relative to the Materials Project convex hull**). It matches the WBM summary (Figshare 64706751) for all 215,488 IDs. | `sciloop/oracle.py`, Phase 3 §2 |
| Pool base rate | 53.7% at E_hull ≤ 0.1; 36.1% at ≤ 0.05; 15.3% at ≤ 0 | Phase 3 §3.1 |
| Materials Project data | 154,718 structures: chemical split of 106,957 train, 15,526 validation and 32,232 test. Used to train and fine-tune the surrogate, **not as the oracle**. | `chemical_splits.npz` |
| Seed | 200 pool materials drawn with `default_rng(42)`, shared by every arm; 103 are hits | config, round-1 state |

> **Terminology used throughout.**
> - **Oracle:** the stored **WBM** DFT label, measured against the **Materials Project** reference hull.
> - **Materials Project data:** trains and fine-tunes the surrogate; it is not the oracle.
> - **Hit:** E_hull ≤ 0.1 eV/atom. This includes metastable materials, so hits are not all thermodynamically
>   stable.
> - **At or below the hull:** E_hull ≤ 0, reported separately.

## 4. Representation and surrogate

- **Frozen MACE-MP-0 embeddings.** Each structure is a set of per-atom 128-dimensional MACE-MP-0 descriptors,
  computed once for WBM and MP (`wbm_prepared/`, `mp_prepared/`). MACE is never fine-tuned.
- **AtomTransformer** (`sciloop/model.py`, identical to notebook cell 9):

  | Component | Setting |
  |---|---|
  | Input projection | linear, 128 → 128 |
  | Encoder | 2-layer Transformer encoder: 4 heads, feed-forward 256, GELU, dropout 0.1 |
  | Pooling | masked mean over atoms |
  | Head | LayerNorm → 128 → GELU → dropout → 1 |
  | Target | E_hull, normalised with the MP train statistics (mean 0.174, standard deviation 0.454 eV/atom) |

- **Ensemble.** 5 members pretrained on the MP chemical split. μ is the member mean and σ the member standard
  deviation.
- **Fine-tuning each round** (`sciloop/training.py`):

  | Setting | Value |
  |---|---|
  | Starting point | previous round's checkpoints |
  | Epochs | 5 |
  | Optimiser | AdamW, lr 5e-5, weight decay 1e-4, grad-clip 1.0, batch 64 |
  | Loss | MSE |
  | Training data | all 106,957 MP train structures + every WBM label revealed so far |
  | Checkpoint selection | best epoch by MP-validation MAE |
  | Member seeds | 42 + 100·round + member |
  | Hardware | A100-SXM4-40GB on Modal, about 6 min per round |

- **Surrogate quality [D]** (Phase 3, retrospective):
  - Pool ranking is useful: Spearman ≈ 0.63–0.67, and top-100 precision is 0.87–1.00.
  - Absolute calibration is poor (pool R² < 0 for the pretrained model).
  - σ is strongly over-confident: about 40% of errors fall within 2σ.
  - Round-1 Greedy reached 92% hits with an ensemble that had seen no WBM labels.

## 5. LLM controller and deterministic acquisition

The architecture is shown in `final/figures/final00_architecture.png` and described in
`design/llm_controller_architecture.md`.

1. **Scientific state** (`state.json`, schema 1.1). It is a label-free summary of the current pool and history:
   - budget;
   - per-round history and the hypothesis ledger;
   - surrogate-quality statistics on revealed materials;
   - arity, element, element-pair, prototype and chemical-system tables (counts, predicted-stable counts, median
     μ/σ, revealed counts and residuals);
   - element groups.

   Schema 1.1 adds **family-depletion feedback** (`history.family_status`). It re-applies every earlier
   hypothesis's filter and ranking to the current unqueried pool and reports, without labels:
   - how many eligible candidates remain;
   - the best μ now;
   - the median μ of the next quota-sized set, and its shift from the earlier picks.

   **Leakage audit.** Each round's state was rebuilt with an unrevealed canary label and had to match
   byte-for-byte. Every round passed.
2. **LLM planner.** One OpenRouter call per round, under these controls:
   - strict JSON schema output;
   - exact model snapshot and provider pinned, `allow_fallbacks = false`, `require_parameters = true`;
   - the served model and provider are verified after each call;
   - a spend guard limits the worst-case next call.

   The plan lists hypotheses. Each has: a type (`exploit_family`, `replicate_success`,
   `explore_unqueried_region`, `probe_surrogate_weakness`, `uncertainty_resolution`), a claim, a filter written in
   a small DSL (`contains_all[F] AND NOT contains_any[Rh,Hf]`, `arity_in[2]`, `mu_range`, `unqueried_chemsys`, …),
   a ranking (`mu_asc` or seeded random), a quota (minimum 5, quotas sum to 100), an optional composition scope
   and per-chemical-system cap, a hit-rate **forecast**, and a pre-registered **success criterion**.
3. **Validator and consistency gate.**
   - Schema and DSL checks, eligibility counts, and an audit for "critical" claim/filter inconsistencies.
   - At most 2 revisions plus one selection-preview revision.
   - If no valid plan results, the round fails closed. There is no silent greedy fallback.
4. **Deterministic acquisition** (`sciloop/llm_controller/allocate.py`).
   - Hypotheses are filled in order, from the unqueried pool, by their filter, ranking and caps.
   - It uses the controller RNG stream: replicate 0, round r.
   - `selected.csv` is written and validated before the oracle is called.

   **The LLM never names a material ID, and never sees a label that has not been revealed.**
5. **Oracle and feedback.**
   - Labels are revealed through an append-only log; re-revealing different IDs raises an error.
   - The ensemble is retrained on the revealed labels.
   - Each hypothesis receives an ORACLE verdict: supported, refuted or inconclusive, using a Wilson bound at 90%
     confidence or a residual sign test, with a minimum of 10 observations.
   - Verdicts, the ledger and the LLM's notebook feed the next state.

**Engineering controls.**
- Write-once files and resumable rounds.
- A checkpoint after each round.
- Round validation and deterministic replay before `round_complete.json` is written.
- Drive backups with `rclone copy`.

## 6. Experimental protocol and baselines

| | Greedy | Random / Uncertainty / Hybrid | Qwen | Carbon | Fable | Astra |
|---|---|---|---|---|---|---|
| Policy id | `greedy` (frozen) | `random`, `uncertainty`, `hybrid` | `llm_s0` | `llm_carbon_s0` | `llm_fable_s0` | `llm_astra_s0` |
| Rule / model | argmin μ | uniform (rng 43) / argmax σ / argmin z(μ) − z(σ) | `qwen/qwen4-max` (Alibaba) | `google/gemini-4-carbon` (google-vertex/global) | `anthropic/claude-fable-5.2` (Anthropic) | `openai/gpt-6.2-astra-20261117` (OpenAI) |
| State schema / feedback | – | – | 1.0, no family depletion | 1.1 + family depletion | 1.1 + family depletion | 1.1 + family depletion |
| Prompt sha / effort | – | – | `8317b46c` / high | `22b4fd42` / medium | `22b4fd42` / medium | `22b4fd42` / medium |
| Seed, batch, rounds, threshold, surrogate protocol | identical | identical | identical | identical | identical | identical |

- **Matched budgets.** Every arm has 200 shared seeds plus 5 × 100 acquisitions. The baselines ran 18 rounds; only
  their rounds 1–5 are compared here.
- **Controlled comparisons.**
  - Carbon, Fable and Astra differ **only in model and provider**. Tests enforce identical configs apart from the
    model fields.
  - Qwen is **historical and not controlled**: earlier schema, no feedback, higher effort, different provider.
- **One trajectory per arm.** p-values describe these trajectories, not the models in general. LLM sampling
  variability was not estimated.
- **Selection effect.** Astra was chosen for a campaign *after* Stage A (§9).

## 7. Results: full campaigns (rounds 1–5, B = 700)

### 7.1 Discovery curves and per-round results [M]

![Cumulative discoveries](final/figures/final01_cumulative_discoveries.png)

| B | Astra | Greedy | Carbon | Fable | Qwen | Random | Hybrid | Uncertainty |
|---|---|---|---|---|---|---|---|---|
| 300 | 93 | 92 | **97** | 90 | 92 | 60 | 43 | 37 |
| 400 | 192 | 188 | **195** | 188 | 184 | 118 | 74 | 58 |
| 500 | **292** | 287 | 288 | 287 | 276 | 171 | 93 | 78 |
| 600 | **391** | 385 | 384 | 383 | 373 | 222 | 119 | 83 |
| **700** | **486** | 482 | 477 | 477 | 466 | 274 | 147 | 106 |

![Hits per round](final/figures/final02_hits_per_round.png)

| Round | 1 | 2 | 3 | 4 | 5 | Hit rate |
|---|---|---|---|---|---|---|
| Astra | 93 | 99 | **100** | 99 | 95 | **97.2%** |
| Greedy | 92 | 96 | 99 | 98 | **97** | 96.4% |
| Carbon | **97** | 98 | 93 | 96 | 93 | 95.4% |
| Fable | 90 | 98 | 99 | 96 | 94 | 95.4% |
| Qwen | 92 | 92 | 92 | 97 | 93 | 93.2% |

Every strong arm is between 90 and 100 hits in every round, so the totals differ by at most 20 hits. The
controller ranking also changes over the budget: Carbon led at B = 300–400 and Astra at B = 500–700.

### 7.2 Stability depth and extremes [M]

| Measure (500 acquisitions) | Astra | Greedy | Carbon | Fable | Qwen |
|---|---|---|---|---|---|
| E_hull ≤ 0.1 (hits) | **486** | 482 | 477 | 477 | 466 |
| E_hull ≤ 0.05 | **447** | 443 | 436 | 432 | 397 |
| E_hull ≤ 0 (at or below the MP hull) | 313 | **347** | 333 | 336 | 246 |
| E_hull ≤ −0.3 | 6 | 17 | 32 | **34** | 27 |
| Lowest E_hull (eV/atom) | −0.340 (MoBr₆) | −0.464 (KPaSe₂) | −0.528 (Pa₄PSe₃) | −0.528 (Pa₄PSe₃) | **−0.579** (AcGaPt₂) |
| Lowest formation energy, WBM (eV/atom) | **−4.583** (YbF₂) | **−4.583** (YbF₂) | −3.340 | **−4.583** (YbF₂) | −3.731 |

Formation energy was not the objective; it is reported for completeness. Sources: `comparison_by_B.csv`,
`extremes_first5.csv` and `final/deep_tail.csv`.

### 7.3 Diversity and chemistry [M]

![Diversity](final/figures/final03_diversity.png)

| Phase 3 definitions, 500 picks | Astra | Greedy | Carbon | Fable | Qwen | Random |
|---|---|---|---|---|---|---|
| Distinct prototypes | 210 | 195 | 210 | 228 | **249** | 317 |
| Distinct chemical systems | 379 | **404** | 397 | 391 | 386 | 498 |
| Distinct elements | 77 | 74 | 71 | **78** | 74 | 83 |
| Element entropy (nats) | 3.53 | 3.69 | 3.68 | 3.75 | **3.78** | 4.27 |
| Top element (share of picks) | F 58% | Br 28% | Pa 24% | Pa 26% | Pa 22% | O 12% |
| Binary / ternary / quaternary+ | 24 / 66 / 9% | 19 / 61 / 20% | 14 / 60 / 26% | 4 / 71 / 25% | 15 / 66 / 19% | 10 / 77 / 12% |

![Chemistry](final/figures/final04_chemistry.png)

Every LLM arm except Astra concentrated on protactinium (22–26% of picks), as Greedy did in its later rounds in
Phase 3. Astra concentrated on fluorides instead (§10).

### 7.4 Hypothesis outcomes [M]

![Hypotheses](final/figures/final05_hypotheses.png)

| | Hypotheses | Supported | Inconclusive | Refuted | Picks to `replicate_success` |
|---|---|---|---|---|---|
| Astra | 17 | 14 | 3 | 0 | 385 |
| Carbon | 29 | 22 | 7 | 0 | 265 |
| Fable | 34 | 30 | 4 | 0 | 380 |
| Qwen | 31 | 25 | 6 | 0 | 304 |

- No hypothesis was refuted in any arm.
- Most of the budget went to replicating families that had already worked, which is low-risk exploitation.
- The few information-seeking hypotheses (surrogate-weakness probes, σ resolution) were all inconclusive at their
  small quotas.

### 7.5 Forecast calibration [M]+[D]

![Calibration](final/figures/final07_forecast_calibration.png)

Each pick is scored with a Brier score: the LLM's forecast is its hypothesis's hit-rate forecast, the surrogate's
is its seed-calibrated P(stable), and the outcome is the revealed hit. Source:
`final/forecast_calibration_picklevel.csv`.

| | LLM Brier | Surrogate Brier | Difference (95% CI, bootstrap over hypotheses) | Mean LLM forecast | Realized hit rate |
|---|---|---|---|---|---|
| Astra | **0.029** | 0.032 | −0.0034 (−0.0061, −0.0013) | 0.949 | 0.972 |
| Carbon | 0.050 | 0.045 | +0.0052 (+0.0001, +0.0124) | 0.919 | 0.954 |
| Fable | 0.044 | 0.039 | +0.0054 (+0.0010, +0.0104) | 0.894 | 0.954 |
| Qwen | 0.074 | 0.064 | +0.0090 (−0.0002, +0.0240) | 0.879 | 0.932 |

## 8. Statistical comparisons (full campaigns)

All tests are Fisher exact tests on 2×2 tables of 500 picks per arm. They are **descriptive**: one trajectory
per arm, and no multiplicity correction unless stated.

| Comparison | Difference | p | Reading |
|---|---|---|---|
| Astra vs Greedy, hits | +4 (486 vs 482) | 0.59 | not significant |
| Astra vs Carbon / Fable, hits | +9 | 0.18 | not significant |
| Greedy vs Carbon / Fable, hits | +5 | 0.52 | not significant |
| Astra vs Qwen, hits | +20 | 0.0045 | not a controlled comparison (schema, feedback, effort, provider differ) |
| Greedy vs Qwen, hits | +16 | 0.032 | not a controlled comparison |
| Any strong arm vs Random / Hybrid / Uncertainty | +192 to +380 | < 1e-60 | **supported** |
| Astra vs Greedy, E_hull ≤ 0 | −34 (313 vs 347) | 0.028 | post hoc; ≈ 0.11 after a 4-comparison Bonferroni correction |
| Astra vs Carbon / Fable, E_hull ≤ 0 | −20 / −23 | 0.21 / 0.14 | not significant |

**Statistically supported:**
- The LLM controllers and Greedy all vastly outperform Random, Hybrid and Uncertainty.
- Uncertainty and Hybrid perform below random, as already established in Phase 3.

**Not supported:**
- Any ordering among Astra, Greedy, Carbon and Fable on hit rate.
- Astra being "better than Greedy".

**Descriptive only:**
- Astra has the highest hit count and the most hits within 0.05 eV/atom.
- Greedy has the most materials at or below the hull.
- Carbon and Fable have the deepest extremes.

## 9. Stage A: retrospective replay on identical states (separate setting)

**What it is.** Fable, Carbon and Astra each re-planned the five saved `llm_carbon_s0` round states:
- byte-identical states, the same prompt, schema, validator and allocation frame;
- no reveals, no retraining;
- hits looked up afterwards ([D-retro]).

A model's picks never influenced its later states, so **Stage A numbers are not comparable to the campaign
numbers above and are not pooled with them.**

| Controller (same 5 states) | R1 | R2 | R3 | R4 | R5 | Hits / 500 | E_hull ≤ 0 | API cost |
|---|---|---|---|---|---|---|---|---|
| Carbon (replay) | 97 | 98 | 89 | 96 | 95 | **475** | 323 | $2.49 |
| Astra (replay) | 94 | 97 | 96 | 91 | 96 | 474 | 320 | **$1.03** |
| Fable (replay) | 93 | 94 | 92 | 92 | 92 | 463 | 307 | $2.08 |
| Greedy top-100 on the same states | 92 | 94 | 96 | 91 | 87 | 460 | 317 | – |
| Carbon's original campaign picks | 97 | 98 | 93 | 96 | 93 | 477 | 333 | – |

- **No difference between LLMs.** All three differ by at most 12 hits, and every LLM-vs-LLM p is ≥ 0.15.
- **Same-state greedy.** Carbon and Astra beat the same-state greedy top-100 by 15 and 14 hits (p = 0.07 and
  0.10).
- **Sampling noise.** A fresh Carbon sample on identical states kept only about 70% of Carbon's own original picks
  (349/500), and its hit count changed by 2.
- **Run-to-run variation across settings** (for scale only; the settings are not pooled). Fable's replay scored
  14 fewer hits than its campaign. Astra's campaign (486) scored 12 more than its replay (474).
- **Why Astra got a campaign.** It was the cheapest and fastest controller and tied the best one. That choice was
  made *after* seeing Stage A, which is a selection effect on the campaign result.

Spend: $5.60, with no GPU used. The full report is `analysis_llm/stage_a/stage_a_report.md`.

## 10. Astra's scientific behaviour

Sources: `final/astra_composition_groups.csv`, `astra_hits_by_hypothesis_family.csv`,
`astra_top_hit_families.csv`, `hypothesis_influence.csv`, `deep_tail.csv`, `astra_behavior_summary.json`, and
the logged plans in `active_learning/llm_astra_s0/round_*/llm/plan_validated.json`.

### 10.1 Why 58% of selections contain fluorine

**Evidence [M]:**
- **Round-1 assessment.** The round-1 state showed 6/6 hits among fluoride seeds and 5,053 predicted-stable
  fluoride candidates. Astra's round-1 assessment quotes these exact numbers and adds that the seed result
  "warrants a low-mu test, not a forecast of perfect yield".
- **The F arm.** Every F-containing pick but one (290 of 291) came from a single hypothesis family: "lowest-μ
  F-containing candidates, at most one per chemical system". Its yield and quota by round:

  | Round | Quota | Hits |
  |---|---|---|
  | 1 (`exploit_family`) | 25 | 25 |
  | 2 (`replicate_success`) | 45 | 45 |
  | 3 | 60 | 60 |
  | 4 | 70 | 70 |
  | 5 | 90 | 85 |

  Each expansion was justified in the plan by the previous yield and by the family-depletion feedback. For
  example, round 5 noted the next-70 median μ of −0.009 against −0.008 for the previous 70, which it read as no
  depletion.
- **Surrogate bias.** From round 4 the plan cites a **negative median residual for revealed fluorides**: −0.064
  eV/atom, then −0.052. That means the surrogate under-predicted their stability, which Astra used to justify
  weighting fluorides above what μ alone implied.
- **[D-retro] Pool context.** Fluorides are 3.5% of the pool (7,489) but have a 70.6% hit base rate, against
  53.1% for non-fluorides. They are 9.4% of the round-1 lowest-μ 1,000.

**Speculation [S].** WBM fluorides are mostly ionic substitutions into well-known prototypes, such as the
A₆BC-type rhombohedral and cubic double-fluoride frameworks that lead Astra's hit list. That would make them
reliably near-hull. The surrogate's under-prediction is consistent with sparse fluoride training data in MP, but
this was not tested.

### 10.2 Which chemical systems and prototypes account for the discoveries [M]

- **Spread.** The 486 hits span 368 chemical systems; at most 3 picks per chemical system per round. Astra's hit
  count is therefore not driven by any single system.
- **Leading prototypes:**

  | Prototype | Hits / picks |
  |---|---|
  | A6BC_hR24_148_f_a_b | 35/36 |
  | AB6C_hR24_148_a_f_b | 33/33 |
  | A6BC_cF32_225_e_a_b | 25/25 |
  | A6BC_hR24_166_h_a_b | 18/18 |
  | A4B_mP10_13_2g_e | 11/11 |

  These are mainly A₆BC / AB₆C hexahalide-type frameworks, together 111 of 486 hits.
- **Leading chemical systems:** Br–Co (7/8), Cu–F–Yb (5/5), Br–Mn, Br–Cu, Cu–F–Sr, Br–Fe and Br–Ni (4/4 each).
- **Elements in hits:** F 286, Br 84, Cu 78, Yb 73, Cs 64, Ni 61.

### 10.3 Did fluorine concentration contribute to the 486 hits?

**Evidence [M]+[D]:**
- **Hit rates.** F-containing picks hit at 98.3% (286/291) and non-F picks at 95.7% (200/209); Fisher p = 0.10.
- **Counterfactual.** Had the 291 F picks hit at the non-F rate, Astra would have about 7–8 fewer hits, roughly
  478, level with Carbon and Fable.
- **The non-F arms also did well:** non-F binaries 95/98, Ni probes 41/42, greedy reference 65/70.

**Conclusion.** Fluorine plausibly contributed a few hits, but the contribution is within noise. The data cannot
show that the fluoride focus caused Astra's lead, and that lead over Greedy is itself not significant.

### 10.4 Why Astra had fewer E_hull ≤ 0 materials than Greedy

**Evidence [M]:**
- **Fluorides are not the cause.** 68% of Astra's F picks are at or below the hull (199/291), against 55% of its
  non-F picks (114/209; p = 0.002) and 69% of Greedy's picks overall. The F focus *helped* depth.
- **The deficit is in the non-F arms**, which sit nearer the hull:
  - Ni probes: 17/42 at or below the hull; their round-1 arm deliberately sampled μ in 0.04–0.08 eV/atom.
  - Greedy-reference arm: 38/70.
  - Non-F binaries: 60/98.

  At Greedy's rate of 69%, Astra's 209 non-F picks would have given about 144 at-hull materials rather than 114.
  That accounts for roughly 30 of the 34-material gap.
- **[D-retro] Deviating from greedy cost depth.** Astra's *own* surrogate, used greedily on the same five states,
  would have acquired 341 at-hull materials, against Astra's 313 (p = 0.07), and 481 hits against 486.
- **Few actinides.** Astra picked only 19 actinide-containing materials, against 45–205 for the other arms. Its
  plans excluded Pu (and Rh, Hf, Zr) because of positive surrogate residuals, and it never targeted Pa.

### 10.5 Why its lowest hull energy was less extreme

Astra's lowest E_hull (−0.340 eV/atom, MoBr₆) was less extreme than that of **every** other strong arm:

| Arm | Lowest E_hull (eV/atom) |
|---|---|
| Qwen | −0.579 |
| Carbon | −0.528 |
| Fable | −0.528 |
| Greedy | −0.464 |

**Evidence [M]:**
- **The deep tail is actinide chemistry.** Of the materials at E_hull ≤ −0.3 eV/atom, these contain an actinide:

  | Arm | Actinide-containing / all at ≤ −0.3 |
  |---|---|
  | Carbon | 29/32 |
  | Fable | 29/34 |
  | Qwen | 26/27 |
  | Greedy | 11/17 |
  | Astra | 1/6 |

  Those actinide extremes include Pa₄PSe₃, Pa₂Se₄, AcGaPt₂ and APaSe₂.
- **Astra's extremes** are transition-metal halides: MoBr₆, V₂Br₁₀, Mn₂Br₁₀, Co₂Cl₆, plus Pa₂Se₆.
- **Phase 3 interpretation [D]+[S].** Pa compounds sit below a sparse MP reference hull, and the most negative
  values are probably reference-hull artifacts rather than discoveries.

**Conclusion.** A less extreme minimum is therefore *not* evidence of worse discovery. It mostly reflects Astra
avoiding actinides.

### 10.6 Did the hypotheses genuinely influence selection?

**Evidence [M]:**
- **What was selected.** Every pick came from a hypothesis, with 0 fallbacks and 0 overflow. Only 179 of 500
  picks were in the round's own-surrogate greedy top-100, and 158 overlapped frozen Greedy's picks.
- **Composition.** Its own greedy top-100s would have held 118 F-containing picks [D-retro]; Astra took 291.
- **Mean μ.** The picks' mean μ was 0.003–0.011 eV/atom above the greedy top-100's mean μ in every round.
- **Picks in and outside greedy.** Picks inside and outside its own greedy top-100 hit at the same rate: 97.2%
  (174/179) and 97.2% (312/321).

**[D-retro] Outcome.** The same-state, own-surrogate greedy counterfactual gives 481 hits and 341 at-hull
materials, against Astra's 486 and 313.

**Conclusion.** The hypotheses decisively changed *what* was selected: chemistry, prototype mix and depth. They did
not measurably change *how many* hits were found (+5, p = 0.48). The data are consistent with a well-ranked pool
in which many different 100-material subsets hit at about 96–97%.

### 10.7 Is the forecast-calibration improvement meaningful?

**Evidence [D]:**
- **Within this trajectory, the improvement is real but small.** Astra's LLM Brier score is 0.0287 against the
  surrogate's 0.0321, and the 95% cluster-bootstrap interval of the difference excludes 0 (−0.0061 to −0.0013).
- **It is also the only arm where the LLM beat the surrogate.** For Carbon and Fable the LLM was significantly
  *worse*.

**Caveats:**
- **No discrimination skill shown.** A constant forecast equal to the realized hit rate (0.972) would score
  0.0272, *better* than Astra's 0.0287.
- **Optimism.** Astra's advantage comes mainly from forecasting higher (mean 0.949, against the surrogate's 0.914)
  in a regime where nearly everything hit.
- **Small sample.** There are only 17 hypotheses, from one trajectory.

**Conclusion.** The improvement is a calibration-in-the-large effect, not evidence that the LLM predicts *which*
families will succeed better than the surrogate.

## 11. Cost analysis (full campaigns)

![Cost vs performance](final/figures/final06_cost_vs_performance.png)

| | Astra | Fable | Carbon | Qwen |
|---|---|---|---|---|
| API cost (OpenRouter) | **$0.74** | $1.59 | $2.50 | $0.47 |
| Calls (incl. revisions) | 5 | 5 | 6 | 7 |
| Input tokens (uncached + cached) | 42.7k + 22.5k | 108.3k | 118.4k | 76.0k + 47.9k |
| Output / reasoning tokens | 7.5k / 31 | 16.9k / 1.2k | 22.0k / 79.1k | 36.9k / 46.6k |
| Planner latency, 5 rounds | **113 s** | 208 s | 1,229 s | 734 s |
| A100 round wall time (training) | **35.7 min** (29.7) | 36.8 min (29.2) | 56.1 min (31.3) | 47.0 min (30.2) |
| Estimated GPU cost | ≈ $1.4 | ≈ $1.4 | ≈ $2.2 | ≈ $2 |
| API $ per hit | **$0.0015** | $0.0033 | $0.0052 | $0.0010 |

- **What GPU time covers.** Training is about 6 min per round. The A100 is also held during planning, so slow
  planners (Carbon) inflate GPU time.
- **Greedy's GPU time is not comparable**: its rounds 1–2 ran on Colab.
- **Other spend.** Stage A replays cost $5.60 (CPU only). S1 dry runs were small; Astra's was $0.17.
- **Total.** OpenRouter usage for the whole project was $12.75 of $20 credit.

## 12. Limitations

| Limitation | Effect |
|---|---|
| One trajectory per arm; LLM sampling variance not estimated | Single-run differences of 5–10 hits cannot be attributed to the model; Stage A shows about 30% pick turnover on identical inputs |
| Five rounds only (B ≤ 700) | Long-horizon behaviour (depletion, Phase 3's Pa drift) is untested for the LLM arms |
| Astra selected after Stage A | Its 486 carries a winner's-curse bias |
| Qwen is historical (schema 1.0, effort high, Alibaba) | Qwen comparisons are not controlled |
| Hit = E_hull ≤ 0.1 against the MP reference hull | Includes metastable materials; the deep tail is dominated by likely reference-hull artifacts (actinides) |
| No static-screen baseline at B = 500 | Phase 3 showed a one-shot pretrained top-1,800 screen nearly matches 18-round Greedy (1,690 vs 1,705). The same may hold here, so closed-loop value is unproven |
| No ablations (no-LLM hypothesis DSL, no feedback, no state components) | Which part of the controller matters is unknown |
| Possible model memorisation of WBM / MP chemistry | Cannot be ruled out; the LLM sees formulas only through aggregate tables, not IDs |
| Medium effort produced almost no reasoning tokens for Astra (31) and Fable (1.2k) | "Reasoning" models acted mostly as non-reasoning planners |
| Asymmetric consistency gating; revisions differ by arm | Minor protocol differences between arms |
| GPU cost is a wall-time estimate | Approximate |

## 13. Verification and inconsistencies found

**Verified.** Every number in §§1, 7, 8, 10 and 11 was recomputed from the per-arm CSVs or the campaign files:
- `comparison_by_B.csv`, `diversity_first5.csv`, `extremes_first5.csv`, `hypotheses.csv`, `cost.csv` and
  `selection_vs_greedy.csv`;
- the per-round `selected.csv`, labels and `pool_predictions.csv`.

Recomputed hit totals match all reports exactly, and the integrity checks in every campaign manifest passed.

**Reporting inconsistencies, resolved on 2026-12-05.** Each was traced to its source artifact. Only the text of
reports was corrected; no result changed.

1. **Qwen Brier scores.**
   - **Error:** the Qwen report gave 0.071 (LLM) and 0.063 (surrogate) as "pick-weighted". Those are the
     *unweighted* means over its 31 hypotheses (0.0709 and 0.0631).
   - **Correct values:** pick-weighted, 0.0735 and 0.0645, shown as **0.074 and 0.064**. Three sources agree:
     `analysis_llm/hypotheses.csv`, the campaign's own `round_*/llm/hypothesis_verdicts.json`, and a per-pick
     recomputation.
   - **Corrected in:** the Qwen, Carbon, Fable and Astra reports, each marked with a dated note. This report and
     `final07` already used 0.074 / 0.064.
   - **Effect:** no conclusion changes; the surrogate was better calibrated than Qwen either way.
2. **Diversity ranking.**
   - **Error:** the Astra and Fable reports left Qwen's diversity values blank ("–") and bolded Fable's element
     entropy (3.75) as the highest. The Carbon and Qwen reports wrote "similar".
   - **Correct values:** `analysis_llm/diversity_first5.csv` gives Qwen **3.78**, the highest LLM value, with 74
     elements. It also gives Carbon 14% binaries and Qwen 15% / 66% / 19% for binary / ternary / quaternary+.
   - **Corrected in:** all four tables, each with a dated note.
   - **Unchanged:** Astra's entropy (3.53) is still the lowest of the controller arms, so that statement stands.
3. **Terminology.** The oracle, Materials Project data and "hit" are defined as in the box in §3. No final
   deliverable describes all hits as thermodynamically stable.
4. **Minimum E_hull.** Astra's minimum was less extreme than Qwen's, Carbon's, Fable's *and* Greedy's (§7.2,
   §10.5).

**Different settings, not inconsistencies.** Stage A reports Carbon with 65 elements and 208 prototypes; the
Carbon campaign has 71 and 210. These are replay picks vs campaign picks.

**Known residual.** The earlier per-campaign figures (`analysis_llm/*/figures/fig_llm01–02`) label their y-axis
"stable discoveries (E_hull ≤ 0.1 eV/atom)". The definition is on the axis. They were left as generated, and the
final figures use "hits".

No campaign code, configuration or result was changed. The new files are analysis scripts and outputs; the only
edits to earlier files are the dated text corrections listed above.

## 14. Future research directions

These are directions the present evidence motivates; none was run.

- **Replicate trajectories per controller.** Several seeds and LLM samples per arm, to separate model quality from
  sampling variance. Stage A suggests about 30% pick turnover on identical inputs.
- **Matched static-screen and ablation baselines at B = 700.** For example, the pretrained top-500 by μ, the
  hypothesis DSL without an LLM, and the controller without family-depletion feedback. These would establish
  whether the closed loop or the LLM adds anything beyond the surrogate's ranking.
- **Depth-aware objectives.** Count E_hull ≤ 0 or ≤ 0.05, rather than ≤ 0.1, given the trade-off between hit
  count and depth seen in §7.2.
- **A better reference hull, or a held-out hull check, for the actinide tail.** This would tell whether the
  deepest "discoveries" are real or reference-hull artifacts.
- **Longer horizons (18 rounds).** To test whether hypothesis-driven control avoids the single-family drift Greedy
  showed in Phase 3.
- **Prospective validation.** New DFT or experimental verification of selected candidates. This is outside the
  scope of this project, which used stored labels only.
