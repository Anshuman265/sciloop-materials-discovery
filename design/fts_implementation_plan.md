# Implementation plan: batch ensemble sampling (plus pre-registered ablations)

**Version 2, 2026-12-03. Proposal for review; nothing implemented.**
Method design: `design/factorized_thompson_sampling.md` (v2). The primary rule is now **batch ensemble sampling** (§2.2 there); the v1 calibrated rule and PoS become ablations.

Baseline before any change: `python -m unittest discover -s tests -t .` → 38 tests, OK (2 skipped).

## 1. Guarantees

| Requirement | How it is met |
|---|---|
| Four baseline policies unchanged | `sciloop/acquisition.py` is **not edited**. `configs/sciloop.toml` stays byte-identical (sha256 `4952b1f6…`, pinned by the launch manifest). New rules live in a new module and are dispatched on new rule names only. The 38 existing tests plus re-validation of every saved baseline round must pass (T1). |
| Baseline outputs frozen | New policies write only under `active_learning/<new policy>/`. The new config lists the four baselines with `frozen = true`. Drive uses `copy --immutable`. |
| Same pool, seed, oracle, budget, training | The new config copies every shared table of `sciloop.toml`, and a test asserts equality. The same `train_member`, member seeds $42 + 100r + m$, epochs, learning rate and normalization. |
| Deterministic seeds | Selection RNG `default_rng([5310, j, r])` for replicate $j$, round $r$. This is disjoint from Random's `[43, r]`. The seed list and member vector are logged per round. |
| No oracle before selection | The primary rule reads **no labels at all**. Seed-only calibration (for reporting and A1/A2) reads only `initial_labeled_seed.csv` plus pretrained predictions; it is computed once and pinned by hash. `selected.csv` is written before `oracle.reveal()`, as today. |
| No duplicates | Masking within the batch, plus the existing checks (`queried_after`, the oracle log, `validate_round`). |
| Resumable, checkpointed | Unchanged stage machine. Selection is a deterministic function of on-disk inputs; on resume it is recomputed and must match. |
| Modal | New `modal_fts.py` reusing `modal_sciloop.image` and `volume`, the same A100 and environment check, its own manifest and lock dictionary. `modal_sciloop.py` is not edited. |

## 2. Policies and rule names

| Policy dirs | Rule | Description | Runs |
|---|---|---|---|
| `enssamp_s0 … enssamp_s4` | `ensemble_sampling` | **primary**: per-slot uniform member, member's next-lowest prediction | 5 replicates |
| `calts_s0 … calts_s2` | `calibrated_member` | A1 (v1 rule): per-slot member, ranked by $(\tau - F_m)/\sqrt{a^2 + (\kappa-1)\sigma^2}$ | 3 replicates, if approved |
| `pos` | `prob_stable` | A2: deterministic ranking by $(\tau-\mu)/\sqrt{a^2+\kappa\sigma^2}$ | 1 run, if approved |

The RNG for A1 uses the same `[5310, j, r]` scheme. A2 is deterministic.

## 3. Files

### New
| File | Contents |
|---|---|
| `sciloop/ensemble_acq.py` | Pure-NumPy rules and calibration (§4); no torch, no I/O. |
| `configs/sciloop_fts.toml` | Copy of the shared tables, `[ensemble_acq]` section, policies (§5). |
| `configs/seed_calibration.json` | Frozen seed-only calibration (ν = 2, a, κ, σ\*, bootstrap CIs, input hashes), produced by a CPU script and pinned by hash in the launch manifest. |
| `scripts/fit_seed_calibration.py` | Produces the file above (same procedure as `design/diagnostics/d3`). |
| `modal_fts.py` | `round1_parity`, `smoke`, `experiment(policy, confirm, rounds)`, `preflight`. |
| `configs/fts_launch_manifest.json`, `launch/FTS_LAUNCH_MANIFEST.md` | Written at launch-preparation time only. |
| `tests/test_ensemble_acq.py`, `tests/test_ensemble_acq_loop.py` | CPU tests (§8). |
| `scripts/fts_report.py` | Evaluation per protocol; CPU only. |

### Modified (additive only)
| File | Change |
|---|---|
| `sciloop/config.py` | `Policy` gains optional `replicate: int \| None = None`. Optional `Config.ensemble_acq` (parsed only if the section exists). `load_config(sciloop.toml)` is unchanged field-for-field (tested). |
| `sciloop/loop.py` | At the top of `_select_and_reveal`: `if self.rule in ENSEMBLE_RULES: return self._ensemble_select_and_reveal(...)`. The existing body is untouched. Round-complete metadata gets an extra block only for these rules. |
| `sciloop/validate.py` | Branch for `ENSEMBLE_RULES` to reproduce the selection; round 1 also requires `ensemble_predictions.npy`. Shared checks are unchanged. |
| `tests/helpers.py` | Optional arguments; defaults unchanged. |

Not modified: `acquisition.py`, `model.py`, `inference.py`, `training.py`, `oracle.py`, `storage.py`, `data.py`, `manifest.py`, `modal_sciloop.py`, `configs/sciloop.toml`, the notebook, `sciloop_original.py`, and all baseline outputs.

## 4. `sciloop/ensemble_acq.py` API

```python
ENSEMBLE_RULES = ("ensemble_sampling", "calibrated_member", "prob_stable")

@dataclass(frozen=True)
class SeedCalibration:          # loaded from configs/seed_calibration.json; never refit during a run
    nu: float; a: float; kappa: float; sigma_star: float
    a_ci: tuple; kappa_ci: tuple; sigma_star_ci: tuple
    n_seed: int; inputs_sha256: str

def acq_rng(base, replicate, round_number) -> np.random.Generator     # default_rng([base, replicate, round])

def ensemble_sampling(F, k, rng)        -> (idx, members)   # F: (M,N) float32 predictions; no labels, no calibration
def calibrated_member(F, k, rng, cal)   -> (idx, members)
def prob_stable(F, k, cal)              -> idx
def explain(F, idx, members, cal, tau)  -> pd.DataFrame     # per-pick log (§6.1); uses cal only for reporting columns
```

Shared implementation details:
- Per-member ascending order: `argsort(score, kind="stable")`, so ties go to the lower pool index.
- Members are drawn up front with `rng.integers(M, size=k)`.
- Each slot takes the next unused entry of its member's list.
- All scores are computed in float64 from the float32 predictions.
- NaN or inf predictions raise an error.

## 5. Configuration (`configs/sciloop_fts.toml`)

```toml
# [paths] [storage] [budget] [model] [training] [normalization] [seeds]: values identical to sciloop.toml (tested)
[ensemble_acq]
rng_base = 5310
tau_from_budget = true                         # 0.1
seed_calibration = "configs/seed_calibration.json"
seed_calibration_sha256 = "<pinned at launch prep>"

[policies.greedy]      frozen = true  rule = "greedy"      # all four baselines frozen under this config
[policies.random]      frozen = true  rule = "random"
[policies.uncertainty] frozen = true  rule = "uncertainty"
[policies.hybrid]      frozen = true  rule = "hybrid"
[policies.enssamp_s0]  frozen = false rule = "ensemble_sampling" replicate = 0
# ... enssamp_s1..s4; ablations calts_s0..s2 (rule = "calibrated_member"), pos (rule = "prob_stable") added only if approved
```

## 6. Runner: `_ensemble_select_and_reveal(r, rd, queried)`

1. `pool_ids` = WBM prepared order minus `queried`. **Round 1 also runs inference**, with `checkpoint_dir(0)` = `ensemble/`, because cell 81 saved only μ and σ.
   - Parity guard: μ and σ must match `initial_unlabeled_pool.csv` within `atol = 1e-5`, otherwise abort.
2. Save `pool_predictions.csv` and `ensemble_predictions.npy` atomically.
3. Load the frozen `SeedCalibration` and verify its hash.
4. Select with the policy's rule and RNG `[5310, j, r]`.
5. Write `acq_draws.json`, `acq_pool_summary.json`, then `selected.csv`. Only then `oracle.reveal`, `revealed.csv`, `cumulative_labeled.csv` (unchanged order).

### 6.1 `selected.csv` (one row per pick, acquisition order; no column contains "oracle")

| Column | Meaning |
|---|---|
| `material_id` | candidate ID |
| `predicted_e_above_hull` | ensemble mean μ (surrogate prediction) |
| `uncertainty` | ensemble std σ, ddof = 0 (as the baselines) |
| `round`, `policy`, `replicate` | identifiers |
| `acquisition_rank` | slot 1..100 |
| `sampled_member` | $m_b$ (blank for `prob_stable`) |
| `sampled_latent` | $F_{m_b}(x)$, the sampled latent value the rule ranked (μ for `prob_stable`) |
| `contrib_mean`, `contrib_member_deviation` | μ(x) and $F_{m_b}(x) - \mu(x)$; they sum to `sampled_latent` |
| `ranking_score` | the score sorted on: $F_{m_b}$ (primary), the A1 margin, or the A2 margin |
| `rank_in_member_list` | position in $L_{m_b}$ |
| `greedy_rank` | rank of x by μ in this pool |
| `p_stable_forecast` | seed-calibrated predictive $P(y \le \tau)$ (reporting only; not used by the primary rule) |
| `p_stable_given_member` | $T_\nu((\tau - F_{m_b})/\sqrt{a^2+(\kappa-1)\sigma^2})$ (reporting) |
| `rationale` | `consensus` (in the greedy top-100) or `member{m}-preferred` (selected because member m ranks it above the consensus) |
| `rng_seed` | e.g. `[5310,0,7]` |

### 6.2 Other per-round files
- `acq_draws.json`: seed list, the full member vector, member counts, module version hash.
- `acq_pool_summary.json` (label-free):
  - overlap with the greedy, uncertainty and PoS top-100 on this pool;
  - number of picks with μ > τ;
  - forecast expected hits;
  - embedding redundancy: mean nearest-neighbor cosine, pairs with cos > 0.995, repeated reduced formulas, distinct chemical systems;
  - selection wall time.
- All baseline files as today (`pool_predictions.csv`, `ensemble_predictions.npy` (round 1 too), `revealed.csv`, `cumulative_labeled.csv`, training records, `model_{m}.pt`, `round_complete.json` with an extra `acquisition` block).

Embeddings for the redundancy metrics come from the already-loaded `wbm.embeddings` (mean-pooled). Formulas and chemical systems need `wbm-summary.csv.gz` on the volume as a pinned input. If it is absent, those two fields are written as `null` and computed later in `fts_report.py`.

### 6.3 Validation branch

On top of every shared check:
- the RNG seed and member vector are recomputed and must equal `acq_draws.json`;
- the selection is recomputed from `ensemble_predictions.npy` (plus the pinned calibration for A1/A2) and must equal `selected.csv` IDs and order;
- logged numeric columns are recomputed to 1e-9;
- round 1: parity against `initial_unlabeled_pool.csv`.

## 7. Modal stages (each needs separate approval)

| Stage | What | Est. cost |
|---|---|---|
| S0 | CPU tests (T1–T10) and `scripts/fit_seed_calibration.py` locally | 0 |
| S1 | `round1_parity`: pretrained inference on the 215,288-material pool, compared with `initial_unlabeled_pool.csv`; output to `_smoke/` | < $0.25 |
| S2 | `smoke`: miniature scratch root, crash/resume, backup to `_smoke/` | < $1 |
| S3 | `enssamp_s0` rounds 1–2, then pause for review | ≈ $0.6 |
| S4 | `enssamp_s0` rounds 3–18 | ≈ $4–5 |
| S5 | `enssamp_s1..s4` | ≈ $16–20 |
| S6 | Optional ablations: `calts_s0..s2` (≈ $13–15), `pos` (≈ $4–5) | ≈ $17–20 |
| S7 | Held-out CPU evaluation inference | ≈ $5–8 |

Costs assume the A100-40GB rate implied by earlier runs (6.5 min per round). They will be re-quoted in the launch manifest.

## 8. CPU tests

| ID | Test |
|---|---|
| T1 | Existing 38 tests pass. `validate_round(check_models=False)` passes on every stored baseline round of the local read-only copy. |
| T2 | `sciloop.toml` sha256 and `load_config()` output unchanged. Shared tables of the new config equal `sciloop.toml`. The four baselines are refused under the new config. |
| T3 | Determinism: same (replicate, round) gives identical output; changing either changes the member vector. |
| T4 | k unique positions; never a queried position; NaN/inf raises; k > N raises. |
| T5 | Equivalences: (a) `ensemble_sampling` equals the union of per-member top-$n_m$ lists for the logged quotas; (b) identical members give greedy order; (c) invariance of the primary rule to any strictly increasing transform of $F$ shared by all members (residual-distribution invariance, design §2.3); (d) A1 and A2 rankings depend on the calibration only via σ\* (scaling a and $\sqrt{\kappa-1}$ together changes nothing). |
| T6 | Probability matching: over 2,000 seeds, member-slot frequencies lie within a binomial 99.9% band of 1/M. |
| T7 | Seed calibration: synthetic $t_\nu$ data recovers (a, κ); refitting `seed_calibration.json` from its pinned inputs reproduces it; the hash guard rejects edits. |
| T8 | Oracle guard: a lookup that raises on any unrevealed ID; stubbed rounds 1–3 never trip it; the primary rule's code path performs no label reads. |
| T9 | Schema: §6.1 columns present; no "oracle" column; `contrib_mean + contrib_member_deviation == sampled_latent`. |
| T10 | Integration (StubCompute, 400 WBM, K = 10, 3 rounds, each rule): completion; crash after selection and mid-training, then resume; completed rounds byte-identical on rerun; tampering with `selected.csv` or `acq_draws.json` fails validation; duplicates across rounds detected. |

## 9. Order of work after approval

1. `sciloop/ensemble_acq.py` and `tests/test_ensemble_acq.py` (T3–T7, T9).
2. `scripts/fit_seed_calibration.py` → `configs/seed_calibration.json`.
3. Config additions and the new TOML (T2).
4. Loop and validate branches, helpers (T8, T10).
5. T1 on the local data copy.
6. `modal_fts.py` and a launch-manifest draft. Stop and report before S1.
