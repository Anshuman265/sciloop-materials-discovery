# SciLoop: uncertainty-aware, LLM-controlled closed-loop materials discovery

SciLoop is a closed-loop active-learning system for screening hypothetical inorganic crystals. Its parts:
- **Surrogate:** a five-member Transformer ensemble on frozen **MACE-MP-0** atomic embeddings predicts energy
  above the convex hull (μ) and its uncertainty (σ).
- **Planner:** each round, an **LLM** reads a label-free *scientific state* of the candidate pool and proposes
  testable hypotheses: a filter, a ranking, a quota, a forecast and a success criterion.
- **Selection:** **deterministic code** turns the hypotheses into exactly 100 acquisitions.
- **Oracle:** the oracle reveals the stored DFT labels only after selection.
- **Feedback:** the ensemble is retrained, each hypothesis gets a verdict, and the evidence flows into the next
  round's state.

Course project for ENM5310 (AI for Science).
- **Final report (research-paper format):** [`report/sciloop_report.pdf`](report/sciloop_report.pdf)
  (LaTeX source in `report/`).
- **Detailed evaluation notes:** [`analysis_llm/final_sciloop_evaluation.md`](analysis_llm/final_sciloop_evaluation.md).

> **Scope of claims.**
> - All oracle values are **precomputed WBM DFT labels**; no new DFT calculations were performed.
> - A "hit" is an acquired material with E_hull ≤ 0.1 eV/atom relative to the Materials Project hull, which
>   includes metastable materials.
> - Each controller was run once.
> - **No LLM controller is statistically better than the Greedy baseline.**

## Why it matters

Generative models and substitution enumerations produce far more candidate crystals than DFT can evaluate. The
practical question is which few hundred to evaluate next. SciLoop studies two questions on a realistic benchmark
(WBM: 215k candidates with DFT labels):
1. How much a well-ranked ML surrogate already achieves.
2. Whether an LLM acting as a hypothesis-driven "scientist" adds value on top of it, under matched budgets, strict
   leakage controls and auditable decisions.

## Architecture

![SciLoop architecture](analysis_llm/final/figures/final00_architecture.png)

**Who decides what.**
- The LLM decides **what to test**, as structured hypotheses. It never names a material ID and never sees an
  unrevealed label.
- Deterministic, seeded code decides **which materials** satisfy those hypotheses. It writes the selection to disk
  before the oracle is called.

## Data and representation pipeline

| Stage | Details |
|---|---|
| Candidate pool | WBM, 215,488 structures; a shared random seed of 200 labelled materials (`default_rng(42)`, 103 hits) |
| Oracle | stored `e_above_hull_mp2020_corrected_ppd_mp`, verified against the WBM summary (Matbench Discovery, Figshare 64706751) for all IDs; append-only reveal log |
| Training data | Materials Project, 154,718 structures with a chemical split: 106,957 train, 15,526 validation, 32,232 test |
| Representation | frozen MACE-MP-0 per-atom 128-d embeddings, computed once for WBM and MP |

## Transformer surrogate

`sciloop/model.py` and `sciloop/training.py` reuse the original notebook implementation unchanged.

- **AtomTransformer:**
  - linear 128 → 128;
  - 2-layer Transformer encoder (4 heads, feed-forward 256, GELU, dropout 0.1);
  - masked mean pooling;
  - MLP head (LayerNorm → 128 → GELU → 1).
- **Ensemble:** 5 members; μ is their mean and σ their standard deviation.
- **Per round:** fine-tuned from the previous checkpoints for 5 epochs with AdamW (lr 5e-5), MSE loss, on all MP
  train structures plus every revealed WBM label. The best epoch is chosen by MP-validation MAE, and member seeds
  are deterministic. This takes about 6 min on an A100.
- **Measured quality** (Phase 3):
  - MP-test MAE about 0.032 eV/atom;
  - pool Spearman about 0.65;
  - top-100 precision 0.87–1.00;
  - σ is over-confident (about 40% of errors fall within 2σ).

### Architecture ablation (5 seeds per model)

Three architectures trained from scratch on the MP chemical-system split with the same procedure, then evaluated
on the MP test split and, retrospectively, on all 215,288 non-seed WBM candidates (mean ± s.d. over seeds 42,
123, 456, 789, 2026):

| Model | Params | MP-test MAE (eV/atom) | WBM Spearman | WBM top-500 precision |
|---|---|---|---|---|
| AtomTransformer | 298k | **0.0393 ± 0.0008** | **0.612 ± 0.006** | **0.905 ± 0.020** |
| Same network, attention removed | 33k | 0.0646 ± 0.0022 | 0.462 ± 0.014 | 0.750 ± 0.032 |
| Mean-pool MLP (notebook baseline) | 99k | 0.0780 ± 0.0007 | 0.382 ± 0.003 | 0.741 ± 0.020 |

The Transformer wins on every seed. Removing attention loses almost all of the out-of-distribution ranking gain.
Code: `sciloop/ablation.py`, `modal_ablation.py`; analysis: `analysis/scripts/ablation_report.py`; results:
`analysis/ablation_arch_seeds/`. Plan and caveats: `design/seed_ablation_plan.md`.

## LLM controller

`sciloop/llm_controller/` contains these components:

| Component | Role |
|---|---|
| `state.py`, `metadata.py` | Label-free state (schema 1.1): budget, history, hypothesis ledger, surrogate quality on revealed data, element / prototype / chemical-system tables, and **family-depletion feedback** (earlier hypotheses re-applied to the current pool) |
| `prompts.py`, `planner.py` | System prompt and strict JSON-schema output through OpenRouter. The exact model snapshot and provider are pinned, `allow_fallbacks = false`, the served identity is checked after every call, and a spend guard caps the worst-case next call |
| `dsl.py` | Filter DSL, for example `contains_all[F] AND NOT contains_any[Rh,Hf]`, `arity_in[2]`, `mu_range[a,b]`, `unqueried_chemsys`; rankings `mu_asc` or seeded random |
| `schema.py`, `validate_plan.py`, `consistency.py`, `audit.py` | Validator and consistency gate: at most 2 revisions, otherwise fail closed. The state is rebuilt around an unrevealed canary each round to audit for leakage |
| `allocate.py`, `candidates.py` | Deterministic quota filling with per-chemical-system caps, on the controller RNG stream |
| `evaluate.py`, `ledger.py`, `calibration.py` | Pre-registered verdicts (Wilson bound / residual sign test, minimum n = 10), forecast Brier scores against seed-calibrated surrogate P(stable), and the notebook passed to the next round |
| `runner.py` | Resumable, write-once round execution with checkpoints, validation, deterministic replay and Drive backup (`rclone copy`) |

## Experimental protocol

- **Budget:** 200 shared seeds plus 5 rounds × 100 acquisitions, so B = 700 oracle evaluations per arm.
- **Fixed for every arm:** threshold, surrogate protocol and seeds.
- **Baselines:** Greedy (argmin μ), Random, Uncertainty (argmax σ) and Hybrid (z(μ) − z(σ)). These are frozen
  18-round runs, truncated at round 5 for comparison.
- **LLM arms:**
  - Carbon, Fable and Astra differ **only in model and provider**: same schema 1.1, prompt, medium effort and
    RNG stream.
  - Qwen ran an earlier controller version (schema 1.0, high effort), so it is not a controlled comparison.
- **Stage A:** a separate retrospective replay of three LLMs on the five identical saved Carbon states, with no
  reveals or retraining.

## Results

**Full campaigns** (rounds 1–5, 500 acquisitions after the shared seed):

| Controller | Hits (E_hull ≤ 0.1) | Hit rate | E_hull ≤ 0.05 | E_hull ≤ 0 | Distinct chem. systems | LLM API cost |
|---|---|---|---|---|---|---|
| Astra (`openai/gpt-6.2-astra`) | **486** | **97.2%** | **447** | 313 | 379 | $0.74 |
| Greedy (argmin μ) | 482 | 96.4% | 443 | **347** | **404** | – |
| Carbon (`google/gemini-4-carbon`) | 477 | 95.4% | 436 | 333 | 397 | $2.50 |
| Fable (`anthropic/claude-fable-5.2`) | 477 | 95.4% | 432 | 336 | 391 | $1.59 |
| Qwen (`qwen/qwen4-max`, earlier controller) | 466 | 93.2% | 397 | 246 | 386 | $0.47 |
| Random | 274 | 54.8% | 176 | 77 | 498 | – |
| Hybrid | 147 | 29.4% | 78 | 36 | 449 | – |
| Uncertainty | 106 | 21.2% | 53 | 28 | 463 | – |

![Cumulative discoveries](analysis_llm/final/figures/final01_cumulative_discoveries.png)

**What the statistics support** (Fisher exact tests, one trajectory per arm):
- **Not supported:** any difference in hit rate among Astra, Greedy, Carbon and Fable (Astra vs Greedy p = 0.59;
  vs Carbon or Fable p = 0.18).
- **Supported:** all of them vastly outperform Random, Hybrid and Uncertainty (p < 1e-60). Uncertainty sampling
  performs *below* random because σ tracks "predicted unstable".
- **Descriptive, nominally significant but post hoc:** Greedy finds more materials at or below the hull than
  Astra (347 vs 313, p = 0.028).

**Stage A replay** (identical states, separate setting): Carbon 475, Astra 474, Fable 463 and same-state greedy
460. No LLM-vs-LLM difference is significant, and re-sampling Carbon on identical inputs kept only about 70% of
its own picks.

**What Astra did:**
- **Fluoride focus.** It escalated a "lowest-μ fluoride, one per chemical system" hypothesis from 25 to 90 picks
  per round, after a 6/6 seed result and evidence that the surrogate under-predicts fluoride stability. 58% of its
  picks contain fluorine.
- **Effect.** The hypotheses changed *what* was selected: only 36% of its picks overlap its own greedy top-100.
  They did not measurably change *how many* hits it got: a retrospective own-surrogate greedy counterfactual gives
  481.
- **Extremes.** Its less extreme minimum E_hull reflects avoiding actinide chemistry, where the deepest, likely
  reference-hull-artifact values sit.

More figures (`analysis_llm/final/figures/`):

| Figure | Content |
|---|---|
| `final02` | Per-round hits |
| `final03` | Diversity |
| `final04` | Chemistry and at-hull composition |
| `final05` | Hypothesis outcomes |
| `final06` | Cost vs performance |
| `final07` | Forecast calibration |

## Reproducibility

```bash
pip install -r requirements.txt
```

```bash
python -m unittest discover -s tests -t .
```

The CPU unit tests cover acquisition, DSL and allocation, consistency, evaluation, family status, runner resume
and config invariants. They need no data, network access or credentials.

### Data

Large and third-party data are not in this repository; download them separately.

- **Experiment data.** Analysis is CPU only. It reads a local copy of the `ENM5310/` directory of the Modal volume
  `enm5310-project-data`: campaign rounds, `wbm_oracle_labels.csv`, and the seed and pool files. The analysis
  scripts default to `./data/ENM5310`; set `SCILOOP_DATA_ROOT` to use another location.
- **WBM summary** (Matbench Discovery, public Figshare file 64706751), used to audit the oracle labels. Save it as
  `analysis/external/wbm-summary.csv.gz`.
- **Held-out predictions** (`analysis/data/heldout_predictions.npz`, 86 MB) are regenerated from saved
  checkpoints with `modal run analysis/scripts/modal_eval.py`.

```bash
modal volume get enm5310-project-data ENM5310 ./data
```

```bash
mkdir -p analysis/external && curl -L -o analysis/external/wbm-summary.csv.gz https://ndownloader.figshare.com/files/64706751
```

```bash
export SCILOOP_DATA_ROOT=$PWD/data/ENM5310
```

Then run the analysis scripts:

```bash
python analysis_llm/scripts/llm_analysis.py --policy llm_astra_s0
```

```bash
python analysis_llm/scripts/stage_a_analysis.py
```

```bash
python analysis_llm/scripts/final_astra_behavior.py
```

```bash
python analysis_llm/scripts/final_figures.py
```

```bash
python analysis_llm/scripts/final_architecture.py
```

### Running experiments

Experiments run on Modal with an A100-SXM4-40GB. **These are paid GPU and API jobs.**
- Completed rounds are write-once and are never overwritten.
- The frozen Greedy run cannot be re-launched.
- Credentials are never stored in source. Create two Modal secrets in your own workspace:
  - `openrouter-api-key` with `OPENROUTER_API_KEY` (LLM-controller runs only);
  - `gdrive-rclone` with `RCLONE_CONFIG_B64`, a base64-encoded `rclone.conf` with a remote named `gdrive`
    (backup target `drive_remote` in the configs; backups use `rclone copy`).

```bash
modal run modal_sciloop.py::experiment --policy random --confirm
```

```bash
modal run modal_llm.py::check_key
```

```bash
modal run --detach modal_llm.py::campaign --policy llm_astra_s0 --config sciloop_llm_astra_s0.toml --confirm
```

**Configurations and seeds:**
- Base config: `configs/sciloop.toml`.
- LLM arms: `configs/sciloop_llm*.toml`.
- Each run stores a `config_snapshot.toml`, and launch hashes are kept in `configs/launch_manifest.json`.

## Limitations

- **One trajectory per arm.** Differences of 5–10 hits are within run-to-run variation.
- **Selection effect.** Astra was chosen after Stage A.
- **Short horizon.** Five rounds only; there are no controller ablations and no B = 500 static-screen baseline. In the
  18-round Phase 3 run, a one-shot pretrained screen nearly matched Greedy (1,690 vs 1,705).
- **Reference hull.** Hits are measured against the MP reference hull, and the most negative E_hull values
  (mostly actinide compounds) are probably hull artifacts.
- **Memorisation.** LLM memorisation of public WBM / MP chemistry cannot be ruled out.
- **Little reasoning.** At medium effort, Astra and Fable produced almost no reasoning tokens.

## Repository layout

| Path | Contents |
|---|---|
| `sciloop/` | Core loop: data, model, training, inference, acquisition, oracle, storage, validation |
| `sciloop/llm_controller/` | LLM controller |
| `configs/` | Experiment configs |
| `controller_data/` | Hash-pinned, label-free pool metadata read by the LLM controller |
| `modal_sciloop.py`, `modal_llm.py`, `modal_enm5310.py` | Modal entrypoints and the original notebook environment |
| `scripts/` | Controller-metadata builder, baseline reference table, refactor verification |
| `analysis/` | Phase 3 analysis of the four baselines (18 rounds) |
| `analysis_llm/` | Per-campaign LLM reports, the Stage A replay, and the final evaluation, figures and supporting CSV/JSON |
| `launch/` | Pre-launch audits and the launch manifest of the baseline runs |
| `design/` | Controller design, protocol and evaluation plans, and the CPU diagnostics behind them |
| `tests/` | Unit tests |
| `ENM5310_Final_Project (1).ipynb`, `sciloop_original.py` | Original notebook (preserved unchanged) and its script export |
