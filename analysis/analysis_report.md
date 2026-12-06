# SciLoop Phase 3: scientific analysis of four acquisition policies

*Read-only, retrospective analysis of completed runs. No experiment output, dataset, checkpoint, config or notebook was modified. No model was trained and no GPU job was launched. No new DFT calculations were performed: every "oracle" value is a stored WBM label (`e_above_hull_mp2020_corrected_ppd_mp`).*

**Evidence labels** used throughout:
- **[M] measured:** read directly from saved run artifacts, e.g. revealed oracle labels of acquired materials or saved selection-time predictions.
- **[D] derived:** computed from saved artifacts. This includes retrospective evaluation against stored labels of materials that were *not* acquired; the user approved that use as "evaluation only". Those labels were never fed to any policy.
- **[H] hypothesis:** an interpretation consistent with the data but not proven by it.

Every number can be regenerated with `analysis/scripts/s1…s8` (run order and hashes are in `analysis_manifest.json`).

---

## 1. Executive summary

1. **[M] Discovery results** (stable = E_hull ≤ 0.1 eV/atom, from 1,800 acquisitions after the shared 200-structure seed). All four totals match the reported values exactly:

   | Policy | Stable found | Hit rate |
   |---|---|---|
   | Greedy | 1,705 | 94.7% |
   | Random | 980 | 54.4% |
   | Hybrid | 469 | 26.1% |
   | Uncertainty | 285 | 15.8% |

   The pool base rate is 53.7%. Random matches its expectation (967, sd 21). Uncertainty and Hybrid are far *below* random in every round.
2. **[M]+[D] No evidence of leakage.** For every policy and all 72 policy-rounds:
   - Each selection is exactly reproduced from the saved *pre-reveal* predictions with the production `select()`.
   - Revealed labels equal stored oracle labels, in pick order.
   - Each training set equals seed + revealed.

   Greedy's round-1 ensemble had seen no WBM labels at all, and it still reached 92% hits.
3. **[D] Greedy's success is mostly the pretrained model's ranking, not closed-loop learning.** A one-shot screen of the round-1 pool with the MP-only ensemble (top-1,800 by μ, no retraining) gives **1,690** hits versus Greedy's **1,705**. The difference is 15, within the noise of a single run.
4. **[M]+[D] Retraining changed *what* Greedy found, not how many.** From round 6 onward Greedy concentrated on **protactinium compounds**:
   - Pa compounds are 1,050 of its 1,800 picks (58%) and **100% of picks in rounds 10–13**.
   - They are 0.8% of the pool, but 84.8% of them are labelled stable (versus 53.4% for everything else).
   - The static screen picked only 25 of them; the static and Greedy pick sets overlap in only 344 materials.
   - Excluding Pa compounds, Greedy has **714** hits.
5. **[D] The Pa preference reflects the labels.** Pa compounds have stable-looking labels relative to the MP reference hull. **[H]** This is likely because MP has few Pa competing phases, so these materials sit below a sparse hull. The 71 most extreme Greedy picks (E_hull −0.5 to −2.7 eV/atom, mostly X–Pa–F) are probably reference-hull artifacts rather than discoveries.
6. **[D] Uncertainty and Hybrid fail for a measurable reason: σ is a proxy for "predicted unstable".**
   - On the pool, Spearman(μ, σ) = 0.89 and Spearman(σ, oracle E_hull) = 0.55.
   - The top 1% of σ is 28% stable; the bottom 50% is 76% stable.
   - σ is right-skewed (z up to 23) while μ's stable tail is short (z ≥ −0.8 in round 1). So **~82% of each Hybrid pick's score comes from the σ term**, and Hybrid's round-1 picks have a *positive* mean z(μ) = +2.2.
   - Within a fixed μ decile, σ carries almost no extra stability information. Its association with instability runs through μ.
7. **[D] Surrogate quality.**
   - Ranking is useful: Spearman ≈ 0.63–0.67 on the pool, and top-100 precision is 0.87–1.00 against a 0.54 base rate.
   - Absolute calibration is poor: pool R² is −0.54 for the pretrained model, because of a scale mismatch (prediction std 0.27 vs target std 0.18).
   - σ is strongly overconfident: only ~40% of errors fall within 2σ (nominal 95%), and RMS z ≈ 10–14.
   - The policy that learned most about the pool was the one that discovered least. Uncertainty: pool MAE 0.122 → 0.088, R² −0.54 → +0.38. Greedy: 0.122 → 0.117.
   - On held-out data, MP-test MAE is about 0.032 (R² 0.95) for every policy. On the 20k never-queried WBM hold-out, MAE ranges from 0.087 (Uncertainty) to 0.111 (Greedy), against 0.115 for the pretrained model (§3.3).
8. **[H] What remains unproven** (§6):
   - Whether any policy beats static screening.
   - Whether the differences between policies hold across random seeds (one run per policy).
   - Whether Pa-rich "hits" would survive a better reference hull.

---

## 2. Experimental setup (as executed)

| Item | Value |
|---|---|
| Candidate pool | 215,488 WBM structures; 215,288 after removing the shared 200-structure seed |
| Oracle | stored `e_above_hull_mp2020_corrected_ppd_mp`; matches WBM summary (Figshare 64706751) for all 215,488 IDs, max abs diff 0.0 |
| Seed / batch / rounds / budget | 200 / 100 / 18 / 2,000 oracle evaluations per policy (matched) |
| Stability threshold | 0.1 eV/atom; also reported at 0, 0.01, 0.05 |
| Surrogate | frozen MACE-MP-0 per-atom embeddings → AtomTransformer (d=128, 4 heads, 2 layers), 5-member ensemble; μ = member mean, σ = member std |
| Fine-tuning per round | from the previous round's checkpoints, 5 epochs, lr 5e-5, on **all 106,957 MP train structures + the WBM labels revealed so far** (≤ 2,000, i.e. ≤ 1.8% of training data); best epoch chosen by MP-val MAE |
| Policies | Greedy argmin μ; Uncertainty argmax σ; Hybrid argmin z(μ) − z(σ) (z over the current pool); Random (rng 43 / [43, r]) |
| Runs | Greedy: original notebook (Colab T4, rounds 1–2 with historical caveats). Random/Uncertainty/Hybrid: `sciloop` package on Modal A100-40GB, all 54 rounds audited valid (`launch/audit.json`) |

Data used in this analysis:
- Saved selections, reveals, full-pool predictions, per-member predictions and training logs for 72 policy-rounds.
- The 73 saved ensembles (pretrained + 72), re-evaluated CPU-only on held-out sets.
- The WBM summary table for formula, prototype and uncorrected WBM hull energy (download approved by the user).

---

## 3. Results

### 3.1 Discovery performance [M]

*Figures: `fig01_cumulative_discoveries`, `fig02_hit_rate_per_round`, `fig03_target_distribution_per_round`, `fig04_best_target`, `fig05_threshold_counts`.*

| Policy | Stable ≤ 0.1 | ≤ 0.05 | ≤ 0.01 | ≤ 0 | Hit rate | Best E_hull | Excl. E_hull < −0.5 | Excl. Pa compounds |
|---|---|---|---|---|---|---|---|---|
| Greedy | **1,705** | 1,584 | 1,403 | 1,333 | 94.7% | −2.728 | 1,634 | 714 |
| Random | 980 | 619 | 339 | 267 | 54.4% | −2.313 | 975 | 970 |
| Hybrid | 469 | 287 | 176 | 140 | 26.1% | −1.815 | 468 | 464 |
| Uncertainty | 285 | 153 | 88 | 70 | 15.8% | −1.518 | 284 | 283 |

Pool base rates (215,288 non-seed materials):

| Threshold | ≤ 0 | ≤ 0.01 | ≤ 0.05 | ≤ 0.1 |
|---|---|---|---|---|
| Base rate | 15.3% | 19.5% | 36.1% | 53.7% |

Hits per round:

| Policy | Rounds 1→18 |
|---|---|
| Greedy | 92 96 99 98 97 95 91 85 95 98 96 99 93 92 97 98 97 87 |
| Random | 60 58 53 51 52 52 55 60 53 54 54 54 54 51 51 55 63 50 |
| Hybrid | 43 31 19 26 28 31 32 25 19 26 22 26 23 27 26 21 26 18 |
| Uncertainty | 37 21 20 5 23 11 2 11 15 17 17 14 16 13 9 21 10 23 |

Observations:
- **Greedy is flat at ~95%** with no upward trend. The model did not get measurably better at picking within the stable region; it was already near ceiling in round 1. The dip in round 18 coincides with the Pa–F artifact picks (§3.4).
- **Random** stays within the binomial band around the base rate, as expected.
- **Uncertainty and Hybrid** start below the base rate (37 and 43 in round 1) and fall further once the model has absorbed a few rounds of labels.
- **"Best target" is not a meaningful discovery metric here.** Every policy's minimum comes from the very negative tail (< −0.5 eV/atom). That tail is dominated by suspected reference-hull artifacts (§3.4). Greedy's −2.728 is the pool minimum.

Static and trivial baselines on the same 1,800 budget [D] (`baselines.csv`, `fig11_baselines`):

| Baseline | Stable | Note |
|---|---|---|
| Oracle top-1,800 | 1,800 | upper bound |
| **Pretrained top-1,800 by μ (static)** | **1,690** | one-shot screen, no WBM labels |
| Pretrained top-1,800 by μ + σ | 1,720 | static, pessimistic |
| Pretrained top-1,800 by μ − σ | 1,527 | static, optimistic: σ hurts |
| Lowest WBM step first | 1,031 | trivial, no ML |
| Random expectation | 967 (95%: 925–1,012) | 200 draws |
| Fewest elements first | 734 | trivial, no ML |

### 3.2 Surrogate quality on the candidate pool [D]

*Files: `surrogate_pool_metrics.csv`, `surrogate_queried_metrics.csv`. Figures: `fig06`–`fig10`.*

Each policy's selection-time ensemble was scored against the stored labels of its entire round-r candidate pool (~213–215k materials, retrospective).

| Ensemble used in round | MAE | RMSE | R² | Bias | Spearman | Top-100 precision | ρ(σ, \|err\|) | Within 2σ |
|---|---|---|---|---|---|---|---|---|
| 1 (pretrained, all policies) | 0.122 | 0.229 | −0.54 | +0.043 | 0.632 | 0.92 | 0.44 | 39% |
| 18, Greedy | 0.117 | 0.212 | −0.37 | +0.047 | 0.652 | 0.87 | 0.45 | 40% |
| 18, Random | 0.101 | 0.178 | +0.06 | +0.023 | 0.670 | 0.99 | 0.40 | 40% |
| 18, Hybrid | 0.097 | 0.171 | +0.12 | +0.018 | 0.669 | 0.97 | 0.37 | 39% |
| 18, Uncertainty | **0.088** | **0.142** | **+0.38** | +0.006 | 0.661 | 0.92 | 0.34 | 43% |

What this shows:
- **Ranking is good; absolute calibration is not.**
  - The negative R² comes from a scale mismatch: prediction std 0.265 versus target std 0.184. The model inherits the MP target distribution (std 0.45).
  - 54% of squared error sits in the (0.1, 0.5] eV/atom band. Materials with E_hull < −0.5 have MAE 1.23; materials with E_hull > 1 have bias −0.28.
- **Learning from WBM labels is real but small, and it is the reverse of discovery.**
  - Uncertainty sampling acquires the highest-error, high-E_hull materials, so it reduces pool error most (RMSE −38%, bias +0.043 → +0.006).
  - Greedy's labels are almost all low-E_hull materials the model already ranked correctly, so its pool error barely changes.
  - WBM labels are ≤ 1.8% of each fine-tuning set, which limits how far the model can move in 5 epochs (**[H]**).
- **Performance on queried materials** (selection-time prediction vs revealed label of the 100 picks, mean over rounds):
  - Greedy MAE 0.148 (bias +0.080, Spearman 0.20 *within* the picks)
  - Random MAE 0.112
  - Hybrid MAE 0.297
  - Uncertainty MAE 0.475 (bias +0.42)

  These are not test metrics: the picks are selected *because of* the predictions.
- **Training metrics are not test performance.** `best_mp_val_mae` in `training_metrics.json` comes from the MP-val set used to pick the best epoch, so it is selection-biased. It is reported in `round_metrics.csv` only under the column `trainlog_…_selection_biased`.

### 3.3 Surrogate quality on held-out data [D]

*Files: `heldout_metrics.csv`, `data/heldout_predictions.npz`. Figures: `fig18_heldout_quality`, `fig19_heldout_calibration`.*

**How the evaluation was run.**
- All 73 saved ensembles (pretrained, plus every policy × round 1–18) were re-run CPU-only on Modal (`modal_eval.py`). This used the production `load_model`/`predict_pool`, with no GPU, no training and no volume writes.
- Validation: the CPU means agree with the saved GPU pool predictions to ≤ 0.0012 eV/atom, and the σ values to ≤ 0.0004.

**Evaluation sets.**

| Set | Size | Independence |
|---|---|---|
| MP chemical-split **test** | 32,232 | never used for training or checkpoint selection: **independent** |
| MP **val** | 15,526 | used to choose the best epoch: **optimistic** |
| **WBM hold-out** | 20,000 | materials never queried by any policy (fixed rng 20261203): **independent of training**. It is a *biased* sample: excluding everything any policy picked removes Greedy's Pa/artifact picks and Uncertainty's high-error picks. Its MAE (0.115) is therefore lower than the full-pool MAE (0.122) for the same pretrained model. |

**Results.** "Pretrained" is the round-0 ensemble; the other rows are ensembles trained after round 18.

| Ensemble | MP-test MAE | MP-test R² | MP-test ρ | WBM-HO MAE | WBM-HO RMSE | WBM-HO R² | WBM-HO ρ | WBM-HO top-1% precision | WBM-HO within 2σ | WBM-HO ρ(σ, \|err\|) |
|---|---|---|---|---|---|---|---|---|---|---|
| Pretrained | 0.0362 | 0.943 | 0.878 | 0.1149 | 0.209 | −0.26 | 0.622 | 0.950 | 39% | 0.43 |
| Greedy | 0.0315 | 0.947 | 0.898 | 0.1112 | 0.197 | −0.13 | 0.646 | 0.945 | 40% | 0.44 |
| Random | 0.0317 | 0.947 | 0.898 | 0.0957 | 0.168 | +0.18 | 0.661 | 0.925 | 42% | 0.40 |
| Hybrid | 0.0320 | 0.946 | 0.896 | 0.0935 | 0.163 | +0.23 | 0.658 | 0.940 | 39% | 0.37 |
| Uncertainty | 0.0327 | 0.944 | 0.896 | **0.0870** | **0.148** | **+0.37** | 0.653 | 0.915 | 43% | 0.34 |

**What the held-out results show.**
1. **On MP the model is strong and stable** (MP-test MAE ≈ 0.032, R² ≈ 0.95), and the policies are almost identical. Continued fine-tuning on MP-train improved every policy by about 0.004 eV/atom over the pretrained model. **[H]** That gain is largely independent of which WBM labels were added: Greedy and Uncertainty improve alike on MP-test.
2. **On WBM it is much worse:** MAE about 3× higher and Spearman about 0.63–0.66 versus 0.90 on MP. This is the MP → WBM domain shift (unrelaxed prototype-decorated structures, different chemistry).
3. **WBM labels help the WBM hold-out, and the ordering is the reverse of discovery.**
   - Uncertainty is best: MAE −24%, R² −0.26 → +0.37.
   - Hybrid and Random follow.
   - Greedy barely moves (MAE −3%). Its Pa-heavy labels teach little about the general pool.
4. **σ stays overconfident on held-out data:** about 40% of errors within 2σ versus 95% nominal, for every ensemble. Uncertainty-sampling *lowers* ρ(σ, |err|) from 0.43 to 0.34, because it removes the high-σ errors that σ used to rank.
5. **MP-val** (in `heldout_metrics.csv`) tracks MP-test closely but is slightly lower, as expected from checkpoint selection. The training-log `best_mp_val_mae` is selection-biased and is not used as a test metric anywhere.

### 3.4 Investigation of Greedy [M]+[D]

*Files: `greedy_investigation.json`, `anomalous_targets.csv`. Figures: `fig12`, `fig13`, `fig14`, `fig15`.*

**Leakage and alignment (all pass; `integrity_checks.json`).**
- Prepared WBM IDs and oracle IDs are the same unique set, and seed labels equal oracle labels.
- In every round:
  - the picks are unique and disjoint from earlier queries;
  - the pool equals the complement of everything queried;
  - the selection is reproduced bit-for-bit from the saved pre-reveal pool predictions;
  - the selected μ equals the pool μ;
  - revealed labels equal the oracle, in pick order;
  - the training set equals seed + revealed.
- The round-1 Greedy ensemble saw zero WBM labels and achieved 92%. High Greedy performance therefore **does not require** leakage.
- The historical Round 2 stale/corrected selection is handled as in Phase 0: the corrected selection is official. 70 of 100 picks overlap, and 27 of the 30 stale-only picks were selected later anyway.

**Why Greedy performs well:**
1. **[D] The MP-only pretrained model already ranks the stable region well.**
   - Top-100 precision is 0.92.
   - The precision of μ ≤ 0.1 is 0.75 against a 0.54 base rate.
   - The pool holds 115,577 stable materials, so 1,800 picks never exhaust the supply.
2. **[D] Static screening is as good.** The static top-1,800 gives 1,690 hits versus 1,705, so the closed loop added at most ~15 hits in this single run.
3. **[M]+[D] The loop redirected Greedy into a protactinium niche.** Pa picks per round:

   | Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10–13 | 14 | 15 | 16 | 17 | 18 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | Pa picks | 2 | 2 | 1 | 7 | 21 | 59 | 89 | 90 | 99 | 100 each | 98 | 62 | 29 | 52 | 39 |

   - Pa compounds are 84.8% stable in the pool, so the model learned a real regularity of the *labels*: "Pa ⇒ low E_hull".
   - The pretrained model did not know this. Only 25 Pa compounds are in its static top-1,800.
   - The examples are diverse Pa intermetallics and salts (Mn₂P₂Pa₂, Ir₄Pa₄, KPaS₂, PaCl₃ …).
4. **[H] The Pa regularity is most likely a reference-hull effect, not a chemical discovery.**
   - Pa is radioactive and scarce, and MP contains few Pa competing phases. Compounds are therefore measured against a sparse hull.
   - This cannot be confirmed from saved artifacts: the MP phase diagram used by the label is not stored here.

**The very negative targets (E_hull < −0.5 eV/atom; `anomalous_targets.csv`, `fig13`).**
- The pool holds 245 such materials (109 below −1). Greedy acquired 71 of them (32 in round 17, 31 in round 18); Random acquired 5, Uncertainty 1, Hybrid 1.
- They form two families:
  1. **64 materials consistent with the original WBM hull** (|oracle − e_above_hull_wbm| < 0.2). Greedy acquired 58 of these. They are mostly X·PaF₆-type fluorides (Cr–F–Pa, Fe–F–Pa, …) at −1.5 to −2.7 eV/atom. Both hull constructions place them far below the hull, so this is not an MP2020-correction effect.
  2. **155 materials with WBM hull ≥ −0.2 but oracle < −0.5.** These are dominated by Er–Br, Gd–I, Pm–Pt and Ac–Pt systems. The MP2020 correction (median |corr| 0.25 eV/atom) and/or a sparser MP hull moves them down. Greedy largely avoided them.
- Model behaviour on these picks: it predicted about −0.05 eV/atom for the first Pa–F picks in round 17. After those labels were revealed, it predicted about −1.1 for similar materials in round 18. This is a feedback loop that exploits the artifact.
- **[H]** Energies 1–2.7 eV/atom below a convex hull are not physically plausible as true stabilities. They should be treated as label artifacts, not discoveries.

**Sensitivity.**
- Greedy's count falls from 1,705 to 1,634 if E_hull < −0.5 is excluded, and to 714 if all Pa compounds are excluded.
- The other policies change by at most 10.
- The ranking Greedy > Random > Hybrid > Uncertainty survives both exclusions. Greedy without Pa (714 hits from 750 non-Pa picks, 95%) still has a far higher hit rate than Random.

### 3.5 Uncertainty analysis [D]

*Files: `uncertainty_analysis.csv` (σ deciles, every policy and round), `uncertainty_conditional_on_mu.csv`, `acquisition_summary.json`. Figure: `fig09`.*

σ deciles on the round-1 pool (pretrained ensemble):

| σ decile | Mean σ | MAE | Stable fraction | Within 2σ | Mean # elements | f-block fraction | Relaxation fingerprint Δ |
|---|---|---|---|---|---|---|---|
| 1 (lowest) | 0.004 | 0.052 | **0.90** | 13% | 3.07 | 0.67 | 0.23 |
| 5 | 0.022 | 0.082 | 0.57 | 42% | 3.10 | 0.50 | 0.32 |
| 9 | 0.072 | 0.197 | 0.24 | 54% | 2.94 | 0.43 | 0.46 |
| 10 (highest) | 0.122 | **0.329** | **0.22** | 53% | 2.85 | 0.45 | **0.49** |

**What high σ means.** It is a mix, ranked by strength of evidence:
1. **High predicted E_hull, and therefore likely unstable.**
   - Spearman(σ, μ) = 0.89; Spearman(σ, oracle) = 0.55.
   - Stable fraction falls monotonically from 90% to 22% across σ deciles.
   - *However*, **within a fixed μ decile, σ adds little.** Stable fraction differs by only about 0.01–0.08 between low- and high-σ terciles, and the sign flips between low-μ and high-μ deciles.
   - So "high σ ⇒ unstable" is almost entirely "high σ ⇔ high μ".
2. **Poorly predicted.**
   - MAE rises ~6× from the lowest to the highest σ decile, and Spearman(σ, |err|) = 0.44.
   - σ is a useful *ranking* signal for error but badly scaled: errors are ~10× larger than σ (RMS z ≈ 11).
   - In the lowest decile only 13% of errors fall within 2σ.
3. **Structurally unusual inputs.**
   - The median relaxation fingerprint distance (initial→relaxed structure, from the WBM summary) doubles from 0.23 to 0.49 across σ deciles.
   - **[H]** The model sees *unrelaxed* WBM structures. High σ flags structures whose initial geometry is far from the relaxed one, so its embedding is less informative.
   - Uncertainty-selected materials are also simpler: 34% binaries versus 12% in the pool, 6.0 vs 7.8 sites.
4. **Chemically rare: weak evidence.**
   - The f-block fraction falls with σ, and the median count of the rarest element falls only slightly (6,545 → 5,848).
   - **Not computed:** an embedding-distance novelty to the MP training set. The per-structure MP embeddings exist but this was not run. It is listed as missing.

**After 18 rounds of uncertainty sampling,** the top σ decile's MAE fell from 0.329 to 0.150 (Greedy's run: 0.313), and its 2σ coverage rose to 69%. The model learned where it was uncertain, and those regions are mostly unstable.

### 3.6 Diversity [D]

*Files: `diversity_analysis.csv`, `diversity_per_round.csv`, `diversity_elements.csv`. Figures: `fig14`, `fig15`.*

| Set (1,800) | Stable | Unique chem. systems | Unique prototypes | Top element (share) | Binary | ≥ 4 elements |
|---|---|---|---|---|---|---|
| Random pool subsample | 958 | 1,758 | 779 | O (11%) | 12% | 14% |
| Pretrained static top-1,800 | 1,690 | 1,362 | 523 | Cs (19%) | 4% | 25% |
| **Greedy** | 1,705 | 1,098 | 459 | **Pa (58%)** | 11% | 13% |
| Random | 980 | 1,762 | 778 | O (11%) | 10% | 13% |
| Uncertainty | 285 | 1,612 | 524 | O (14%) | **34%** | 2% |
| Hybrid | 469 | 1,558 | 655 | O (14%) | 33% | 3% |

Stable hits only:

| Policy | Distinct chem. systems | Distinct prototypes |
|---|---|---|
| Greedy | 1,045 | 437 |
| Random | 964 | 542 |
| Hybrid | 420 | 284 |
| Uncertainty | 268 | 178 |

Observations:
- **Greedy is the least diverse policy by every concentration measure.**
  - The top element (Pa) appears in 58% of picks.
  - Per-round top-element share averages 70% and reaches 100% in rounds 10–13.
  - It has the fewest distinct prototypes.
  - It is also less diverse than *static* screening, which shows the concentration comes from the feedback loop.
- **Greedy still reaches the most distinct stable chemical systems** (1,045 vs Random's 964). Many Pa systems are distinct ternaries.
- **Random's stable hits are the most structurally diverse** (542 prototypes).
- **Uncertainty and Hybrid** spread across many chemical systems but concentrate on small binaries.

### 3.7 Acquisition comparison [D]

*Files: `acquisition_analysis.csv`, `acquisition_summary.json`. Figures: `fig16_hybrid_decomposition`, `fig17_rules_on_same_pool`.*

**Hybrid score decomposition.** score = z(μ) − z(σ), where both z-scores have unit variance over the pool.

| Quantity (Hybrid's own pools) | Round 1 | Mean over rounds 1–18 | Round 18 |
|---|---|---|---|
| Spearman(μ, σ) | 0.89 | 0.87 | 0.87 |
| σ skewness | 2.41 | 1.67 | 1.83 |
| max z(σ) | 23.1 | 13.6 | 15.9 |
| min z(μ) | −0.80 | −1.13 | −1.46 |
| Selected 100: mean z(μ) | **+2.19** | +1.48 | +2.45 |
| Selected 100: mean −z(σ) | −8.90 | −5.78 | −6.55 |
| Share of \|score\| from σ term | 82% | 83% | 79% |
| Overlap with Uncertainty top-100 | 51 | 26 | 23 |
| Overlap with Greedy top-100 | 0 | 0.4 | 2 |

Because μ and σ are strongly positively correlated, the two terms of z(μ) − z(σ) mostly cancel. The ranking is then decided by the extreme right tail of σ, which can reach z ≈ 23, while μ's stable tail never goes below z ≈ −1.5.

Hybrid therefore selects materials with *above-average* predicted E_hull and very large σ. These are a slightly less extreme version of what Uncertainty picks, and almost never anything Greedy would pick.

Applying each rule retrospectively to the same saved Hybrid pools (stable materials in the top-100) [D]:

| Rule | Round 1 | Rounds 2–18 |
|---|---|---|
| Greedy | 92 | 90–97 |
| Hybrid | 43 | 18–32 |
| Uncertainty | 37 | 0–18 |

The gap therefore comes from the rule, not from the different model states the policies reached.

No formula change is recommended here. These numbers diagnose the existing rule; candidate fixes are listed only as experiments in §7.

---

## 4. Interpretation

**What the experiments demonstrate.**
- **[M]** With a matched 2,000-evaluation budget and one run per policy, exploitation (Greedy) found 1.7× as many stable materials as Random. Uncertainty-driven acquisition found 2–3.4× *fewer* than Random.
- **[D]** The MP-trained surrogate, applied to WBM, is a strong *ranker* of stability (top-100 precision 0.92 before any WBM labels) and a poor *calibrator* of energy or uncertainty.

**Why Greedy performs well.**
- The pretrained ranking already concentrates stable materials at the top, and the pool holds far more stable materials (115,577) than the budget.
- On top of that, the loop learned a strong label regularity (Pa compounds, 85% stable) and exploited it.
- **[D]** The final count is no better than one-shot screening.
- **[H]** Part of what Greedy "discovers" reflects sparse-hull artifacts in the label rather than chemistry.

**Why the uncertainty policies perform poorly.**
- **[D]** Ensemble σ is dominated by the same signal as μ: high predicted E_hull, large structural relaxation, simple binaries. Maximising σ is therefore close to maximising μ, i.e. seeking unstable materials.
- Hybrid's z-score combination does not offset this. The two z-scores are strongly correlated, and σ's heavy right tail dominates.
- Both policies do improve the surrogate the most (pool R² −0.54 → +0.38 for Uncertainty). They behave as active-*learning* policies, not discovery policies.

**How good the surrogate is.**

| Aspect | Rating | Evidence |
|---|---|---|
| Ranking | good | pool Spearman 0.63–0.67; precision of "predicted stable" 0.75 vs base 0.54; WBM hold-out top-1% precision 0.92–0.95; MP-test ρ ≈ 0.90 |
| Absolute accuracy | moderate | pool MAE ~0.09–0.12 eV/atom; R² negative for the pretrained model |
| Uncertainty | informative for ranking errors (ρ ≈ 0.4) | ~10× overconfident; not usable as a calibrated probability without recalibration |

---

## 5. Failure modes identified

1. **Label artifacts that can be exploited.**
   - Greedy's feedback loop amplified a label regularity (Pa) and the most extreme suspected sparse-hull artifacts (Pa–F, E_hull to −2.7).
   - Best-target and threshold counts are sensitive to this; see the sensitivity columns in `metrics_summary.csv`.
2. **Mode collapse of Greedy.** Rounds 10–13 were 100% Pa compounds, giving low chemical and structural diversity.
3. **σ–μ confounding.** Uncertainty-based rules inherit the instability signal, so they are anti-correlated with discovery in this problem.
4. **Score-scale pathology in Hybrid.** Heavy-tailed σ means z(σ) dominates z(μ).
5. **Overconfident ensemble.** Five members fine-tuned from shared checkpoints for 5 epochs produce σ about 10× too small.
6. **Weak label signal in retraining.** ≤ 2,000 WBM labels among ~107k MP structures move the model little in 5 epochs **[H]**.

## 6. Limitations: what remains unproven

- **Single run per policy.**
  - There are no replicate runs, so there are no confidence intervals across runs.
  - Random's run-to-run variation is known (sd ≈ 21 hits, 95% range 925–1,012). Greedy, Hybrid and Uncertainty variation is unknown.
  - The 15-hit Greedy-vs-static difference is not interpretable.
- **Retrospective oracle.**
  - All labels are stored WBM DFT results; no new DFT was performed.
  - "Discovery" means "acquired a material whose stored label is ≤ 0.1".
  - The pool-wide and held-out evaluations use stored labels of non-acquired materials for *evaluation only*.
- **Label validity.**
  - The Pa and sparse-hull hypothesis cannot be tested from saved artifacts. The MP reference phase diagram and competing-phase counts per chemical system are not stored.
  - Labels < −0.5 eV/atom were not removed from any policy's results. They are only reported as a sensitivity.
- **Greedy is not an identical implementation.** Greedy ran in the original notebook (Colab T4, unseeded). It also carries Round 1–2 caveats:
  - the stale versus corrected Round 2 selection;
  - Round 1 model provenance is ambiguous between notebook cells 93 and 95 (no execution counts);
  - normalization metadata is missing for initial members 1–4.

  The selections themselves reproduce exactly from saved predictions. Training-level differences cannot be excluded.
- **Training nondeterminism.**
  - Retraining reproduces the logged validation history to 5e-7 eV/atom, but weights differ by up to 1e-4 (GPU nondeterminism).
  - Model-level results are therefore valid for the saved checkpoints, not bit-reproducible by retraining.
- **MP-val used for checkpoint selection.** MP-val metrics are optimistic. Only MP-test and the WBM hold-out are independent.
- **Domain shift.** The surrogate sees unrelaxed WBM initial structures but was trained on relaxed MP structures; this probably drives part of the σ–relaxation link (**[H]**).
- **Not computed:**
  - embedding-space novelty (distance to MP training set);
  - per-chemical-system hull density;
  - repeated-seed runs;
  - alternative thresholds for "artifact" beyond −0.5 eV/atom.

## 7. Conclusions and recommended next experiments

**Conclusions.**
- **[M]** Greedy ≫ Random ≫ Hybrid > Uncertainty for stable-material yield in this setting. **[D]** The ranking is robust to excluding suspected artifacts.
- **[D]** Greedy's advantage comes mostly from a good pretrained ranking. In this run, static screening was just as effective.
- **[D]** The loop's main measurable effect on Greedy was to concentrate it chemically, onto Pa.
- **[D]** Uncertainty-driven policies fail because ensemble σ largely re-encodes predicted instability. They are the best policies for improving the surrogate.

**Recommended next experiments** (none launched; each needs approval):
1. **Replicates.**
   - 3–5 seeds per policy: different initial seeds and fine-tuning seeds.
   - Include a "static pretrained top-k" arm, so loop-vs-static gains get confidence intervals.
2. **Label audit.**
   - Rebuild hull-density statistics per chemical system from the MP reference set.
   - Re-score all policies with artifact-filtered labels, e.g. drop systems with fewer than N reference phases, or drop E_hull < −0.3.
3. **Diversity-aware exploitation baselines,** evaluated with the same audit:
   - Greedy with a per-chemical-system or per-element cap per round;
   - batch diversity, e.g. k-means in embedding space.

   These are *tests*, not recommendations, of whether the Pa collapse costs or helps discovery.
4. **Uncertainty diagnostics before any new uncertainty-based rule:**
   - recalibrate σ, e.g. isotonic or variance scaling on held-out WBM labels;
   - measure σ residualised on μ, which within-μ analysis suggests carries little signal;
   - compare with an independent uncertainty such as embedding distance.

   Only then consider rank-based or probability-of-stability acquisition such as P(E_hull ≤ 0.1). Thompson Sampling belongs here as a planned later phase, after these diagnostics.
5. **Novelty analysis.** Embedding distance to MP training data versus σ and error, to settle the "chemically unusual" question.

---

## Appendix: deliverables

| File | Content |
|---|---|
| `metrics_summary.csv` | one row per policy plus pretrained and baseline rows; `kind` column marks measured/derived |
| `round_metrics.csv` | one row per policy × round; column prefixes: none = discovery [M]; `sel_pool_` / `sel_picks_` = selection-time ensemble vs labels [D]; `mptest_` / `mpval_` / `wbmho_` = ensemble trained after round r on held-out sets [D]; `trainlog_` = selection-biased training log; `acq_`, `div_` |
| `uncertainty_analysis.csv` | σ-decile tables for every policy and round |
| `diversity_analysis.csv` | diversity per policy and reference sets (+ `diversity_per_round.csv`, `diversity_elements.csv`) |
| `trajectories.csv`, `integrity_checks.json` | every acquisition with its pre-reveal μ, σ and revealed label; all integrity checks |
| `baselines.csv`, `greedy_investigation.json`, `anomalous_targets.csv` | Greedy investigation |
| `heldout_metrics.csv`, `data/heldout_predictions.npz` | held-out evaluation of all 73 ensembles |
| `acquisition_analysis.csv`, `acquisition_summary.json` | hybrid decomposition, cross-rule comparisons |
| `figures/` | fig01–fig19 (PNG + PDF) |
| `analysis_manifest.json` | sha256 of every input, script and output; config hash; analysis RNG seeds; user approvals |
