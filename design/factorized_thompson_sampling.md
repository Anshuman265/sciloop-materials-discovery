# SciLoop acquisition design: from "Factorized Thompson Sampling" to batch ensemble sampling

**Version 2 (methodological review), 2026-12-03. Design only:** no code changed, no Modal job, no oracle query, no experiment started.
Version 1 proposed calibrated "Factorized TS". Its recommendation is **superseded** (§9 changelog).

Evidence labels:
- **[M] Measured:** saved artifacts.
- **[D] Derived:** label-free on saved predictions, or from the **200 seed labels** that every policy already has.
- **[H] Hypothesis.**

No WBM oracle label outside the seed was used to choose anything in this document.

Diagnostics (scripts plus captured outputs in `design/diagnostics/`):

| Script | Content |
|---|---|
| `d1_independent_gaussian_vs_ensemble.py` | v1: seed residual scale; samplers on one pool |
| `d2_calibration_and_factorized_ts.py` | v1: t-calibration fit; FTS variants on one pool |
| `d3_seed_calibration.py` | v2: ν selection by repeated CV, CV coverage, bootstrap uncertainty, seed representativeness |
| `d4_rule_comparison.py` | v2: 7 rules × 5 saved pools; leave-one-member-out forecast; embedding-space redundancy |
| `d5_seed_sigma_given_mu.py` | v2: does σ predict stability once μ is known? (seed only) |

---

## 0. Recommendation (short)

**Recommended acquisition method: batch ensemble sampling (an approximate batch Thompson sampler).** Each of the 100 slots in a round:
- draws one ensemble member uniformly at random;
- takes that member's lowest-predicted material not yet chosen.

It should be called **ensemble sampling** (Lu & Van Roy, 2017), not "Factorized Thompson Sampling". It is Thompson sampling only with respect to a crude 5-atom approximation of the posterior (§1).

Why this rule and not the alternatives:

- **The independent-Gaussian sampler $\mu + \sigma z$ is rejected.** On five real pools it selects 74 of 100 materials that the model itself predicts unstable. It reproduces the failure of the Uncertainty and Hybrid policies (§6).
- **The v1 calibrated rule is demoted to an ablation, and so is the calibrated probability-of-stability ranking (PoS).** Both rank by a probability of stability whose scale grows with σ. That probability assumes symmetric errors that widen with σ. The seed contradicts that at high σ: those materials are *more* stable than predicted. The seed also shows no detectable value of σ once μ is known (§4.3). Label-free forecasts favor these rules, but only because those forecasts are computed under the same assumption (§6).
- **Under the recommended rule the decision needs no calibration at all.** If the residual given the sampled member has the same distribution for every material, any such distribution gives the same ranking (§2.3).
- **What calibration is still for.** The seed-only calibration (§4) is kept for **reporting** stability probabilities and expected-hit forecasts. Those forecasts are tested against outcomes in the evaluation protocol.

---

## 1. Is per-slot member sampling Thompson Sampling? (Review point 1)

### 1.1 Conventional function-level Thompson Sampling

Thompson Sampling (TS) draws a parameter $\tilde\theta \sim p(\theta \mid \mathcal D)$ and acts optimally as if $\tilde\theta$ were true. Its probability-matching property is

$$P(\text{select } x) = P_{\theta \mid \mathcal D}\big(x = \arg\max_{x'} \mathbb E[R(x') \mid \theta]\big).$$

In batch (synchronous parallel) TS (Hernández-Lobato et al., 2017; Kandasamy et al., 2018), each of the $k$ batch elements uses an **independent** posterior draw $\tilde\theta_b$. It takes $\arg\max$ over candidates not yet chosen in the batch. With a continuous posterior (a GP, a Bayesian neural network), the $k$ draws are $k$ distinct functions. Batch diversity therefore comes from posterior diversity.

### 1.2 What per-slot ensemble-member sampling is

- **The posterior.** It replaces $p(\theta \mid \mathcal D)$ with the empirical distribution of the deep ensemble, $\hat p = \frac1M\sum_m \delta_{\theta_m}$, with M = 5. This is **ensemble sampling** (Lu & Van Roy, 2017); bootstrapped DQN (Osband et al., 2016) is the deep-RL analogue. Each slot is a TS step with respect to $\hat p$.
- **Five atoms, 100 slots.** Slots that draw the same member get the *same* function. That member simply contributes its next-best candidate. The batch is therefore exactly the union of each member's top-$n_m$ list, with random quotas $(n_1..n_5) \sim \text{Multinomial}(100, \tfrac15)$ (sd ≈ 4 per member).
- **The only randomness is the quota.** [D] A deterministic quota of 20 per member reproduces the randomized rule's statistics on every pool (§6, `fts` vs `fts_strat`). Two random seeds share ≈ 90 of 100 picks.

So, precisely:
- It **is** batch TS with respect to the ensemble's discrete approximate posterior.
- It **is not** conventional function-level TS. Its batch contains at most 5 distinct hypotheses, not 100.
- The 5-atom posterior is known to be under-dispersed: §4 shows real errors are about √8 ≈ 2.8× larger than member spread.

TS's regret guarantees do not transfer:
- the posterior is approximate and too narrow;
- candidates cannot be re-queried;
- the reward is a deterministic threshold on a lookup.

The defensible claim is therefore: "randomized acquisition by posterior sampling over the ensemble's hypotheses (ensemble sampling)". It is the closest TS analogue this model supports.

| | Conventional batch TS | Batch ensemble sampling (recommended) |
|---|---|---|
| Posterior | continuous, calibrated by construction (if the model is right) | 5 trained networks, approximate, under-dispersed |
| Distinct hypotheses per batch | k | ≤ M = 5 |
| Source of batch diversity | independent function draws | different members' rankings + random quotas |
| Cross-material correlation | from the posterior | implicit in each member's function (coherent) |
| Guarantees | Bayesian regret bounds (well-specified case) | none formal; Lu & Van Roy bounds need M to grow with problem size |

---

## 2. Exact acquisition procedure (Review point 2)

### 2.1 Notation

- **Round inputs:** round $r$, replicate $j$, pool $\mathcal X_r$ (all WBM minus queried), batch size $k = 100$, threshold $\tau = 0.1$ eV/atom.
- **Member predictions:** $F \in \mathbb R^{M\times N}$ from the round-$(r-1)$ ensemble (pretrained for $r = 1$). $\mu = \frac1M\sum_m F_m$, $\sigma = \mathrm{std}_{\text{ddof}=0}(F)$.

### 2.2 Recommended rule: batch ensemble sampling

```
rng      = default_rng([BASE, j, r])                    # BASE fixed in config
members  = rng.integers(0, M, size=k)                   # m_1..m_k, logged
L_m      = argsort(F[m], kind="stable")  for m = 1..M   # ascending predicted E_hull; ties -> lower pool index
S        = {}
for b in 1..k:
    x_b  = first element of L_{m_b} not in S            # masking => no duplicates
    S    = S ∪ {x_b}
return (x_1, ..., x_k)
```

Per slot this is equivalent to $x_b = \arg\min_{x \in \mathcal X_r \setminus S} F_{m_b}(x)$. The cost is $O(MN\log N)$, a few seconds on CPU.

### 2.3 Why ranking by $F_m$ is the TS action for the hit objective (the two factors)

Assume:
- $y(x) = g_\theta(x) + \varepsilon(x)$, the true energy above hull;
- $\theta$ is the shared, learnable function (the **exploration factor**, sampled);
- $\varepsilon(x) \mid \theta$ is the material-level residual, with **the same continuous CDF $F_\varepsilon$ for every $x$** (the **stability factor**, integrated out).

Then the per-slot expected reward under the sample is

$$\mathbb E[\mathbf 1\{y(x) \le \tau\} \mid \tilde\theta] = F_\varepsilon(\tau - g_{\tilde\theta}(x)),$$

which is strictly decreasing in $g_{\tilde\theta}(x)$. The slot's TS action is therefore $\arg\min_x g_{\tilde\theta}(x)$ **for every $F_\varepsilon$**: any scale, any tail weight, any skew.

Consequences:
- The decision does not depend on ν, on the calibration parameters, or on the residual distribution's shape.
- It also coincides with TS for the "minimize energy above hull" objective.
- **Stated assumption:** the residual distribution does not vary with $x$ given θ.

### 2.4 Ablation rule A1: the v1 calibrated rule

This is v1's design, kept for testing:
- **Residual scale:** $\varepsilon \mid \theta \sim t_\nu(0, \sigma_\varepsilon(x))$ with $\sigma_\varepsilon^2(x) = a^2 + (\kappa-1)\sigma^2(x)$, using $(a, \kappa, \nu)$ from §4.
- **Slot score:** slot $b$ ranks by the sampled stability probability $\tilde p_b(x) = T_\nu\big((\tau - F_{m_b}(x))/\sigma_\varepsilon(x)\big)$, highest first.

Because $T_\nu$ is monotone, the ranking equals the ranking of the standardized margin $(\tau - F_{m_b})/\sigma_\varepsilon$. That margin depends on the calibration **only through $\sigma^\star = a/\sqrt{\kappa-1}$**:

$$\frac{\tau - F_{m_b}(x)}{\sigma_\varepsilon(x)} \propto \frac{\tau - F_{m_b}(x)}{\sqrt{\sigma^{\star 2} + \sigma^2(x)}}.$$

The decision is therefore invariant to ν and to the overall scale. When $\sigma(x) \ll \sigma^\star$ it ranks by $F_{m_b}$. When $\sigma(x) \gg \sigma^\star$ it ranks by $(\tau - F_{m_b})/\sigma$, which penalizes contested candidates.

### 2.5 Ablation rule A2: calibrated probability of stability (PoS), deterministic

Rank by $T_\nu\big((\tau - \mu)/\sqrt{a^2 + \kappa\sigma^2}\big)$; this depends only on $\sigma^\star_{\text{tot}} = a/\sqrt\kappa$.

Hits are additive, so $\mathbb E[\text{hits in batch}] = \sum_{x \in S} P(y(x) \le \tau)$. PoS is therefore the **exact maximizer of expected hits this round** under the calibrated predictive. It is the Bayes-optimal myopic rule *if that predictive is right*, and it does no exploration.

---

## 3. Problem facts that drive the design

1. **No repeated queries.** Information about $x$ only pays off through θ, so exploration must be function-level. Per-material independent noise has no value of information (§6 shows it is also harmful).
2. **Threshold objective.** The primary metric counts hits ($y \le 0.1$), so the action-relevant quantity is $P(y \le \tau)$. §2.3 shows that the recommended rule needs only the *ordering* that this probability induces, not its value.
3. **Huge pool.** $N \approx 2 \times 10^5$ with $k = 100$. Any rule that takes a minimum over $N$ independent random variables is governed by the extreme-value tail.

---

## 4. Calibration from the 200 seed labels only (Review point 3)

### 4.1 Data and why only the seed

- **Data:** the 200 seed materials (`initial_labeled_seed.csv`, drawn uniformly by `default_rng(42)`), with residuals $r_i = y_i - \mu^{(0)}_i$ and $\sigma^{(0)}_i$ from the pretrained ensemble (`wbm_ensemble_predictions.csv`).
- **Why only these:**
  - Every policy already has them.
  - They are a **uniform random sample** of WBM, so they are free of selection bias.
  - Picks revealed later are selected for low predictions and suffer winner's curse.
  - The seed is used for training after round 0, so its residuals under later ensembles are in-sample.
- **Representativeness (label-free) [D, d3]:** seed vs pool predicted-μ distribution, KS D = 0.045 (p = 0.79); σ distribution, KS D = 0.063 (p = 0.39).
- **Composition [D]:** 51.5% of seed materials are stable. 40 of 200 seed points have σ < 0.01, while 25.5% of the pool does.

### 4.2 Model, fit and selection

- **Model:** $r_i \sim t_\nu\big(0,\ \sqrt{a^2 + \kappa\sigma_i^2}\big)$.
- **Fit:** MLE via Nelder–Mead on $(\log a, \log(\kappa-1))$, with three fixed starts and the best kept. All deterministic.
- **ν:** chosen from {2, 3, 4, 6, 10, 30, ∞} by **repeated 5-fold CV** (20 repeats with fixed permutations `default_rng(1000+rep)`). The score is held-out mean log-likelihood per point.

| ν | a | κ | σ\* = a/√(κ−1) | CV log-lik/pt (se) | CV cov 50% | 80% | 90% | 95% |
|---|---|---|---|---|---|---|---|---|
| **2** | 0.041 | 5.78 | 0.0186 | **0.539** (0.004) | 0.49 | 0.81 | 0.91 | 0.94 |
| 3 | 0.047 | 6.98 | 0.0193 | 0.537 (0.005) | 0.51 | 0.80 | 0.90 | 0.93 |
| 4 | 0.052 | 7.95 | 0.0196 | 0.525 (0.006) | 0.53 | 0.81 | 0.89 | 0.93 |
| 10 | 0.063 | 12.1 | 0.0188 | 0.458 (0.010) | 0.58 | 0.84 | 0.90 | 0.93 |
| Gaussian | 0.070 | 25.9 | 0.0140 | 0.324 (0.029) | 0.70 | 0.89 | 0.92 | 0.94 |

Paired over identical folds:
- ν = 4 minus ν = 2: −0.0135 nats per point (sd 0.0023).
- ν = 4 minus Gaussian: +0.20 (sd 0.026).

**Pre-registered choice: ν = 2**, the CV maximum. Heavy tails are strongly supported, and the Gaussian is clearly worse. Cross-validated interval coverage is close to nominal for ν = 2–4.

### 4.3 Uncertainty of the calibration (nonparametric bootstrap, B = 2,000, `default_rng(20261206)`)

| ν | a [95% CI] | κ [95% CI] | σ\* [95% CI] | corr(log a, log κ) |
|---|---|---|---|---|
| 2 | 0.041 [0.029, 0.055] | 5.8 [3.8, 8.3] | 0.019 [0.012, 0.030] | −0.30 |
| 4 | 0.052 [0.036, 0.068] | 7.9 [5.0, 12.0] | 0.020 [0.012, 0.031] | −0.35 |

- κ is uncertain by about a factor of two.
- σ\*, the only quantity the A1 ablation's ranking depends on, is the same across ν = 2–10 (0.019–0.020). Its bootstrap interval spans roughly 2.6×.
- Under the recommended rule the decision depends on **none** of these (§2.3).

### 4.4 What the seed says about using σ in the ranking (d5, seed only)

- Among the 111 seed materials predicted stable ($\mu \le \tau$), the low-σ half is 86% stable and the high-σ half is 66%. However, the high-σ half also has higher μ (+0.049 vs +0.015).
- Controlling for μ, the rank partial correlation between σ and $y$ is **+0.04, bootstrap 95% CI [−0.16, +0.24]**. There is no detectable information in σ beyond μ for the decision that matters.
- Residuals are **strongly asymmetric at high σ**:

| Seed half | Median residual | Mean residual | Skew |
|---|---|---|---|
| high σ | −0.066 | −0.140 | −3.4 |
| low σ | +0.021 | +0.024 | −0.4 |

High-σ materials tend to be *more* stable than predicted. A symmetric scale model that widens with σ therefore pushes P(stable) toward 0.5 for contested predicted-stable materials, which is the wrong direction for this data.

The calibrated P(stable) is still informative *as a forecast*. In-sample reliability bins: predicted 0.10 / 0.39 / 0.63 / 0.84 / 0.92 vs observed 0.13 / 0.33 / 0.55 / 0.80 / 0.90. Brier score 0.166, vs 0.23 for $\mathbf 1[\mu \le \tau]$. These figures are in-sample, on 200 points.

**Conclusion.** Calibration is well supported for **reporting** probabilities. Letting σ *re-rank* predicted-stable candidates (A1, A2) rests on an assumption the seed does not support. With n = 111 the seed cannot rule out a modest benefit either. A1 and A2 are therefore ablations, not the primary rule.

### 4.5 Use across rounds

- The calibration is **fitted once on the seed and frozen**, for reporting and for A1/A2.
- A prequential refit on revealed picks is **logged only**: it is selection-biased.
- Whether the frozen calibration transfers to later ensembles is measured in the evaluation, as forecast-vs-realized hits per round. It is not assumed.

---

## 5. Near-duplicates without chemical-system constraints (Review point 4)

1. **Exact duplicates** are impossible: masking within the batch, plus the runner's queried-set checks across rounds.
2. **Near-duplicates are measured, not forbidden.** Each batch records:
   - mean nearest-neighbor cosine similarity among picks, using mean-pooled frozen MACE-MP-0 embeddings, i.e. the model's own input space;
   - the number of near-identical pairs (cos > 0.995);
   - repeated reduced formulas (polymorphs);
   - distinct chemical systems.
3. **What diversifies the recommended rule:** posterior sampling, i.e. different members' rankings. There is no penalty with a tunable bandwidth or cap. [D] Averaged over five pools: 33 near-identical pairs per batch, vs 47 for Greedy (§6).
4. **Why no penalty is imposed.** The primary objective counts every stable material, and $\mathbb E[\text{hits}]$ is additive across picks. Two near-identical candidates that are each likely stable contribute two expected hits; penalizing one *lowers* expected discoveries. Correlation between them raises outcome *variance* and reduces *information* per query. It does not reduce expected hits.
5. **If redundancy should be reduced, change the objective, not the rule.** For example, count distinct stable compositions or prototypes; that objective is submodular. The principled tool would then be greedy maximization of expected *marginal* gain, with posterior correlation between candidates estimated from embedding similarity. That changes the scientific question, so it is **not** part of the primary design. Any arbitrary chemical-system cap is avoided.
6. **Correlated risk is reported:** near-duplicate and polymorph counts per round, and realized hits within near-duplicate groups.

---

## 6. Comparison of rules (Review points 5–6)

**Setup.** 5 saved pools: Random rounds 2, 10, 18; Hybrid round 10; Greedy round 10. Each pool is scored by the ensemble that selected from it. Stochastic rules use 10 seeds.

**Label-free forecasts** use the seed-calibrated ν = 4 predictive. ν = 2 gives almost the same A1 and A2 rankings, because σ\* barely moves (0.0186 vs 0.0196):
- **E[hits]:** $\sum P(y \le \tau)$ under that predictive. PoS maximizes it **by construction**.
- **LOMO hits:** the rule is built from 4 members and scored by the held-out member's calibrated probability.

Both are computed under the symmetric σ-scaled model of §2.4. **They favor rules that use that model and are not evidence of real performance** (§4.4).

Mean over the 5 pools [D, d4]:

| Rule | Overlap greedy | Overlap PoS | Mean μ | Picks μ > τ | E[hits] | LOMO hits | Seed-to-seed overlap | Near-dup pairs (cos > .995) | Polymorph picks | Chem-systems |
|---|---|---|---|---|---|---|---|---|---|---|
| Greedy, $\arg\min\mu$ | 100 | 29 | −0.056 | 0 | 87.9 | 86.7 | — | 46.6 | 14.6 | 82.0 |
| **Ensemble sampling (recommended)** | 46 | 5 | −0.039 | 1.4 | 80.4 | 79.0 | 90.3 | 33.1 | 17.6 | 80.7 |
| A1 calibrated (v1 "FTS") | 41 | 52 | −0.020 | 0 | 94.5 | 93.9 | 91.0 | 9.9 | 8.8 | 87.7 |
| A1 with deterministic quota | 41 | 53 | −0.020 | 0 | 94.5 | 93.8 | — | 9.4 | 8.4 | 87.6 |
| A2 PoS | 29 | 100 | −0.016 | 0 | 94.9 | 94.3 | — | 7.6 | 8.0 | 89.6 |
| Independent Gaussian, raw σ | 14 | 0 | +0.172 | 73.8 | 46.4 | 47.1 | 36.7 | 12.9 | 7.2 | 93.1 |
| Independent Student-t, calibrated scale | 2 | 0 | +0.573 | 94.5 | 23.2 | 24.2 | 4.3 | 0.6 | 1.5 | 98.0 |

A random batch has mean nearest-neighbor cosine 0.927, vs 0.97–0.98 for the model-driven rules.

Reading:

1. **The independent-noise samplers are structurally wrong, whatever the calibration.**
   - On every pool, most of their picks are predicted unstable (74% raw; 94% calibrated).
   - Calibrating the scale makes it worse: wider noise means more extreme-value domination.
   - Their "diversity" (93–98 chemical systems) is the diversity of a near-random draw from the unstable tail.
   - This does not depend on the contested assumption of §4.4.
2. **Ensemble sampling vs Greedy.**
   - It keeps about 46 of Greedy's top 100 and picks almost only predicted-stable materials. Only 1.4 of 100 have μ > τ, and each of those is among its sampled member's lowest predictions.
   - It has fewer near-duplicate pairs (33 vs 47) and similar chemical spread.
   - Its lower E[hits] (80 vs 88) comes from the symmetric σ-scaled model that §4.4 questions: that model penalizes the higher-σ picks this rule makes. On the seed, high-σ materials were on average *more* stable than predicted, so the penalty may be misplaced. Real performance is unknown [H].
3. **A1 (v1) and A2 (PoS)** look best on the model's own forecasts and have the least redundancy (8–10 pairs). Both effects come from the σ penalty. Whether that penalty helps or hurts actual discovery is exactly what §4.4 cannot resolve. They are kept as **pre-registered ablations**, which is the honest way to test them.
4. **The randomization is nearly cosmetic.** Random and deterministic member quotas give the same statistics. Seeds share ≈ 90/100 picks.

---

## 7. Most defensible method and its name

**Batch ensemble sampling (approximate Thompson sampling over the 5-member deep-ensemble posterior).**

Why it is the most defensible:
- **Principled use of epistemic uncertainty.** Exploration comes only from sampling function-level hypotheses that were actually trained: member disagreement. There is no σ bonus, no per-material noise, and no tunable exploration weight.
- **Minimal assumptions.** The decision is invariant to the residual distribution (any $F_\varepsilon$ identical across materials, §2.3), so it cannot be broken by the heavy tails and skew measured on the seed.
- **No hyperparameters tuned on labels.** The only free choice is the RNG base; calibration (seed-only) is used for reporting.
- **Auditable and reproducible.** Each pick is fully explained by (member $m_b$, rank in $L_{m_b}$). The batch is exactly recomputable from `ensemble_predictions.npy` and the seed.
- **Honest about its limits.** It is not conventional TS: at most 5 hypotheses per batch, an under-dispersed posterior and no regret guarantee. "Factorized Thompson Sampling" overstates it. In reports, use **"ensemble sampling"** or **"ensemble-based approximate Thompson sampling"**.

**Pre-registered ablations** (run only if approved):
- A1, the v1 calibrated member rule.
- A2, PoS, deterministic: the expected-hits-optimal exploitation rule under the calibrated predictive.

Together they answer whether σ-aware calibrated ranking beats calibration-free ensemble sampling on real discoveries.

---

## 8. Limitations

1. **Five members are a crude posterior.** All members fine-tune from the same pretrained lineage on the same data, and seed residuals are ≈ 2.8× the member spread. Ensemble sampling therefore under-explores relative to true TS. More members, or MC-dropout within members, would require new training and inference and their own approval.
2. **Homoscedastic residual given θ** is an assumption. The seed shows the *total* error grows with σ; whether that is θ-uncertainty (handled) or residual heteroscedasticity (ignored by the rule) is not identifiable from 200 labels.
3. **Seed size.** 200 labels, and 111 predicted stable. The σ-given-μ result in §4.4 is a non-detection with a wide interval, not proof of no effect.
4. **Calibration transfer** from the pretrained ensemble to later ensembles is assumed for reporting and is tested in evaluation.
5. **The label-free comparisons** (§6) measure mechanism (what each rule selects), not discovery. Only oracle runs, under the evaluation protocol, can rank the rules.
6. **Expected effect size.** Phase 3 found one-shot screening ≈ Greedy. [H] Differences between Greedy, ensemble sampling and A1/A2 in hits may be a few percent, so replicates are needed (evaluation protocol).

## 9. Changelog v1 → v2

- The primary rule changes from **calibrated FTS** (member sample + σ-scaled Student-t stability probability) to **calibration-free ensemble sampling**.
  - Reason: the seed shows σ carries no detectable information beyond μ for predicted-stable materials, and errors are skewed in the direction that makes the σ penalty counter-productive (§4.4).
  - v1's favorable label-free forecasts were circular (§6).
- The method is renamed: it is ensemble sampling, an approximate batch TS with a 5-atom posterior; the label "Factorized TS" is dropped (§1).
- Calibration is now **seed-only and frozen**, with ν selected by CV (ν = 2) and bootstrap uncertainty reported (§4). The prequential refit is demoted to logging.
- Redundancy is measured in embedding space; no constraint is introduced (§5).

References:
- Thompson (1933)
- Russo et al., *A Tutorial on Thompson Sampling* (2018)
- Lu & Van Roy, *Ensemble Sampling* (NeurIPS 2017)
- Osband et al., *Deep Exploration via Bootstrapped DQN* (NeurIPS 2016)
- Lakshminarayanan et al., *Deep Ensembles* (NeurIPS 2017)
- Hernández-Lobato et al., *Parallel and Distributed Thompson Sampling for Large-scale Accelerated Exploration of Chemical Space* (ICML 2017)
- Kandasamy et al., *Parallelised Bayesian Optimisation via Thompson Sampling* (AISTATS 2018)
