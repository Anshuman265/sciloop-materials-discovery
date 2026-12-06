# Evaluation protocol: batch ensemble sampling and ablations (pre-registered)

Version 2, 2026-12-03 (arms updated after the methodological review; see `factorized_thompson_sampling.md` §9).

Status: **proposal for review.** This protocol is fixed before any oracle label of the new arms exists. Changing it after results are seen must be recorded as a deviation, with its reason.

## 1. Arms and matching

| Arm | Runs | Status |
|---|---|---|
| Greedy, Random, Uncertainty, Hybrid | 1 trajectory each | **frozen**, read-only (Phase 3 artifacts) |
| **Ensemble sampling (primary)** | 5 replicates `enssamp_s0..s4`, selection seeds `[5310, j, r]` | to run after approval |
| A1 calibrated member rule (v1 "FTS") | 3 replicates `calts_s0..s2` | optional, separate approval |
| A2 PoS (deterministic) | 1 run `pos` | optional, separate approval |

Every arm uses the same:
- 200-material seed;
- pretrained `ensemble/` start;
- candidate pool;
- oracle column (`e_above_hull_mp2020_corrected_ppd_mp`, a lookup of existing WBM DFT values; **no new DFT calculations**);
- 18 × 100 acquisitions, for exactly 2,000 evaluations;
- training protocol and member seeds $42 + 100r + m$.

Replicates of a stochastic rule differ **only in the acquisition RNG**. Report scripts assert matched budgets: an arm with ≠ 2,000 unique evaluations is excluded and flagged.

## 2. Primary endpoint

**Cumulative stable discoveries** $H(B)$ = number of evaluated materials with oracle $y \le 0.1$ eV/atom, at oracle budgets $B = 200, 300, \dots, 2000$.

- $B = 200$ is the shared seed, so every arm has the same $H(200)$.
- Reported two ways: including seed hits, and acquired-only ($H(B) - H(200)$; this matches the Phase 3 totals of 1,705 / 980 / 469 / 285).
- **Pre-registered primary contrast:** acquired hits at $B = 2000$, ensemble-sampling replicate mean vs each baseline.
- **Pre-registered secondary contrast (only if ablations are run):** A1/A2 vs ensemble sampling, i.e. does σ-aware calibrated ranking change real discoveries? (Design §4.4 could not resolve this from the seed.)
- Secondary summary: the normalized area under the discovery curve, $\frac{1}{18}\sum_{r=1}^{18} H_\text{acq}(200 + 100r)/(100r)$.

## 3. Secondary endpoints

| # | Metric | Definition | Source |
|---|---|---|---|
| S1 | Best $E_\text{hull}$ discovered | $\min y$ over acquired materials, per budget | revealed labels |
| S2 | Median $E_\text{hull}$ of acquired | median $y$ of the round's picks and cumulative | revealed labels |
| S3 | Discovery rate per round | hits / 100 per round; also relative to the pool's remaining base rate | revealed labels; pool base rate from stored labels (evaluation only, as approved in Phase 3) |
| S4 | Held-out surrogate accuracy | MAE, RMSE, R², Spearman of the round-$r$ ensemble on (i) MP chemical-split **test** (32,232) and (ii) **WBM hold-out** (§4) | new CPU inference (stage S6) |
| S5 | Uncertainty calibration | On the same sets: raw-σ coverage at 1σ/2σ, rms of z, Spearman(σ, \|err\|); plus the **frozen seed-calibrated** $t_2$ predictive: 50/80/90/95% coverage, NLL, PIT histogram (does seed calibration transfer to later ensembles?) | S4 predictions |
| S6 | Acquisition forecast calibration (all new arms) | per round: forecast $\sum$ `p_stable_forecast` (logged before reveal) vs realized hits; forecast bias and correlation over rounds; reliability diagram over all picks | `selected.csv`, `revealed.csv` |
| S7 | Chemical diversity and redundancy | Phase 3 `s6_diversity.py` definitions (elements, chemical systems, prototypes, entropies, top-element and top-10 chemical-system share; overall, per round, hits only), plus **embedding redundancy**: mean nearest-neighbor cosine among a round's picks (mean-pooled MACE embeddings), pairs with cos > 0.995, repeated reduced formulas; and realized hits within near-duplicate groups (correlated outcomes) | WBM summary metadata, embeddings |
| S8 | Computational cost | GPU-seconds per round (training, inference), selection CPU seconds, peak GPU memory, $ per replicate | `round_complete.json`, `training_member_*.json`, `fts_pool_summary.json` |
| S9 | Mechanism diagnostics | per round: member usage, overlap with greedy/uncertainty/PoS top-100 on the same pool, share of `consensus` vs `member-preferred` picks, picks with μ > τ, and the hit rate of `member-preferred` picks vs `consensus` picks (does exploring member disagreement find stable materials?) | acquisition logs; revealed labels for the last item |
| S10 | Robustness column | acquired hits excluding $y < -0.5$, computed exactly as the Phase 3 column. **Reported only; the Pa–F question is not investigated in this phase.** | revealed labels |

The training-log MP-val MAE is reported only as "selection-biased training metric", never as a test metric. This is unchanged from Phase 3.

## 4. Held-out set

- The Phase 3 WBM hold-out is 20,000 materials never queried by the four baselines (rng 20261203).
- Before evaluation, remove every material queried by **any** new replicate or ablation. The **common hold-out** is the 20k minus the union of those picks; the removed count is reported.
- Baseline metrics are **recomputed on the common hold-out** from the saved Phase 3 predictions (`analysis/data/heldout_predictions.npz`). This is CPU-only and needs no new baseline inference.
- New-arm ensembles (every replicate × rounds 1–18, plus the shared round 0) are scored on the same IDs and on MP test.
- Hold-out labels are used **only for evaluation, after all runs finish**. They never enter any acquisition decision or hyperparameter choice.

## 5. Statistical analysis

### 5.1 What varies
- **Ensemble sampling (and A1):** acquisition RNG only, across replicates. Label-free diagnostics show seeds share ≈ 90/100 picks per round, so between-replicate variance may be small.
- **A2 PoS:** deterministic; one run. Its variability is unknown, like the single-run baselines. GPU training nondeterminism adds variance in all arms, but cannot be separated with these runs.
- **Random:** its hit count distribution under uniform sampling without replacement is **model-free** and known exactly: mean ≈ 967, sd ≈ 20.6 at $B = 2000$ (Phase 3). The observed 980 can be placed in that distribution.
- **Greedy, Uncertainty, Hybrid:** **one trajectory each, with unknown run-to-run variance.** No interval can be attached to them, and these runs are not to be rerun.

### 5.2 Reporting rules
- Ensemble sampling: mean, sd, min–max and a 95% t-interval of the mean (df = 4) for every endpoint and budget. A1: the same with df = 2. All 5 trajectories are plotted individually, plus the mean.
- Ensemble sampling vs Random: a Welch-style comparison is valid, because Random's distribution is known analytically.
- Ensemble sampling vs Greedy, Uncertainty, Hybrid and A2: report the **difference and the replicate interval only**, and state explicitly that the baseline's own variance is unknown. **No significance claim** against a single-trajectory baseline.
- Wording rules:
  - "Ensemble sampling exceeded X" is allowed only if **every** replicate exceeds X's value.
  - "Comparable to X" is used if X's value lies within the replicate min–max range.
  - Otherwise, give the numbers without a verdict.
- No p-values from bootstrapping individual picks within a trajectory. Picks are not independent: each round depends on all previous ones.
- Multiple endpoints: only the primary contrast (§2) is confirmatory. Everything else is exploratory and labeled as such.

### 5.3 Pre-registered hypotheses
None of these is claimed in advance.

| ID | Hypothesis | Test |
|---|---|---|
| H1 | Ensemble-sampling acquired hits at $B = 2000$ are within 3% of Greedy (≥ 1,654) | §5.2 wording rules |
| H2 | Ensemble sampling exceeds Random, Uncertainty and Hybrid in acquired hits at every budget ≥ 500 | per-budget, all replicates |
| H3 | Ensemble-sampling round-18 WBM hold-out MAE is lower than Greedy's | common hold-out |
| H4 | Ensemble sampling has lower concentration and fewer near-duplicate picks than Greedy (max per-round top-element share; top-10 chemical-system share; cos > 0.995 pairs) | S7 |
| H5 | The frozen seed-calibrated forecast of hits is calibrated for the primary arm (realized within ±15% on average) | S6 |
| H6 | (ablations only) σ-aware calibrated ranking (A1/A2) changes acquired hits relative to ensemble sampling; direction **not** predicted | §2 secondary contrast |
| H7 | `member-preferred` picks have a lower hit rate than `consensus` picks (the cost of exploration) | S9 |

### 5.4 Power, stated honestly
- Label-free diagnostics show different replicate seeds share 85–95% of round-2 picks. Between-replicate sd in total hits may therefore be small, roughly 10–30 hits [H].
- With n = 5 the 95% half-width of the mean is ≈ 1.24 × sd. That is about ±12–37 hits, enough to resolve differences of ≈ 3% of Greedy's total but not 1%.
- If the observed sd is larger, the conclusion stays "inconclusive", with no further replicates without approval.

## 6. Leakage and integrity checks (run before any metric)

1. Every round's selection is reproducible from its saved predictions, calibration and seed (`validate_round`, new-rule branch).
2. Calibration residual IDs ⊆ previously revealed IDs, for every round.
3. The `oracle_reveals.jsonl` order is consistent with `selected.csv` timestamps and file hashes. There are no reveals outside the log.
4. No duplicate material within or across rounds; exactly 2,000 unique evaluations.
5. Hold-out ∩ (any arm's evaluated set) = ∅ after the §4 exclusion.
6. Baseline artifacts: sha256 of every Phase 3 input equals `analysis/analysis_manifest.json` (proves they were not modified).
7. Design parameters (rule names, τ = 0.1, rng base 5310, the pinned `seed_calibration.json` with ν = 2) equal those recorded in the design documents and in the config snapshot of every new run.

## 7. Outputs (under `analysis/fts/`, new; nothing in `analysis/` is overwritten)

- `fts_metrics_summary.csv`: one row per arm/replicate plus mean ± CI rows per replicated arm; same columns as Phase 3 `metrics_summary.csv`, plus acquisition-log columns.
- `fts_round_metrics.csv`: one row per (arm, replicate, round), using Phase 3 prefixes (`mptest_`, `wbmho_`, `div_`, …) plus `fts_`.
- `fts_heldout_metrics.csv`: common-hold-out metrics for all arms.
- `figures/`:
  - discovery curves with replicate bands;
  - hits per round;
  - held-out MAE and calibration vs round;
  - forecast-vs-realized hits;
  - member usage and greedy overlap;
  - concentration per round.
- `fts_evaluation_report.md`: with [M]/[D]/[H] labels, a deviations section and a limitations section.
- `fts_evaluation_manifest.json`: input and output hashes, scripts, seeds, approvals.

## 8. Interpretation guide (decided now)

| Outcome | Interpretation allowed |
|---|---|
| Ensemble sampling ≈ Greedy in hits and better held-out MAE or diversity | Principled exploration costs nothing in discovery and buys a better or more diverse surrogate (single-baseline caveat). |
| Ensemble sampling ≈ Greedy on every metric | With a 5-member ensemble, the approximate posterior is too narrow for posterior sampling to differ materially from greedy. Motivates better uncertainty (larger or more diverse ensembles, MC-dropout), not a tuned bonus. |
| Ensemble sampling < Greedy in hits | Quantifies the exploration cost under this budget (H7 shows whether it comes from member-preferred picks). |
| A1/A2 differ from ensemble sampling | Evidence for or against σ-aware ranking, the question the seed could not settle. |
| Ensemble sampling > Greedy in all replicates | Report as observed, under the single-trajectory caveat. A Greedy variance estimate would require new approved runs. |

## 9. Explicitly out of scope

- LLM controller.
- Pa–F anomaly investigation.
- Any rerun or retraining of the four baselines.
- Any hyperparameter tuning on WBM oracle labels.
- Any claim of new DFT calculations.
