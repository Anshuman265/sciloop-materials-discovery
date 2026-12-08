# Multi-seed architecture ablation: plan (awaiting approval)

Status: **APPROVED AND LAUNCHED (2026-12-08).**

## Why

The course rubric asks for a baseline, at least one ablation and multiple seeds. Every existing SciLoop result
is single-seed. In particular, the only Transformer-vs-MLP comparison (notebook cell 60: test MAE 0.040 vs
0.073 eV/atom) is one seed per model on the *random* split, which is not the split the system uses.

## Question

Does self-attention over frozen MACE-MP-0 per-atom embeddings improve (a) in-distribution energy-above-hull
prediction and (b) out-of-distribution ranking of WBM candidates for discovery, beyond a permutation-invariant
mean-pool baseline, and is the gap larger than seed-to-seed variation?

## Arms (3 × 5 seeds = 15 training runs)

| Arm | Model | Isolates |
|---|---|---|
| T | `AtomTransformer` exactly as in `sciloop/model.py` (= notebook cell 58/71): linear 128→128, 2 encoder layers, 4 heads, FF 256, masked mean pool, MLP head | the system's surrogate |
| M | `MeanPoolMLP` exactly as in notebook cell 58: masked mean pool → 128→256→256→1 with GELU | the original baseline |
| T0 | `AtomTransformer` with the encoder replaced by identity (same input projection, pooling and head; no attention) | attention itself, at matched head capacity |

Seeds: 42, 123, 456, 789, 2026 (the seeds the notebook used for the five ensemble members). The seed sets
Python, NumPy and torch RNGs before model construction, so it controls initialisation, dropout and shuffling.

## Training protocol (unchanged from the notebook)

- Training code: notebook cell 59 `train_model` / `evaluate_model`, copied verbatim into a new module (no
  reimplementation): AdamW lr 3e-4, weight decay 1e-4, grad-norm clip 1.0, batch 64, up to 50 epochs, early
  stopping with patience 7 on validation MAE, best-validation weights restored.
- Data: MP chemical-system split from the volume (`chemical_splits.npz`: 106,957 train / 15,526 val /
  32,232 test); target normalisation from the training split, as in cell 64.
- Same collate and masking as cell 57.

## Evaluation (CPU-cheap inference, retrospective)

1. **MP chemical-system test:** MAE, RMSE, R² per run.
2. **WBM pool (out of distribution), all 215,288 non-seed structures:** MAE, Spearman, and precision@k for
   hits (E_hull ≤ 0.1) at k = 100, 500, 1800, per run.
   - This is a **retrospective benchmark on stored labels**, like the Phase 3 static-screen baseline. It
     writes nothing to any reveal log and is not an acquisition campaign.
3. **Per-arm 5-seed ensemble:** the same metrics for μ, plus σ calibration (2σ coverage, Spearman(σ, |error|)).
4. **Statistics:** mean ± sd over seeds; per-seed paired differences T−M and T−T0 with t-based 95% CIs and an
   exact sign/permutation test (n = 5).

## Safety and engineering

- New, separate output paths only: volume `ENM5310/ablation_arch_seeds/<arm>_s<seed>/` and local
  `analysis/ablation_arch_seeds/`. Never touches `active_learning/`, `ensemble/` or any campaign checkpoint.
- Write-once and resumable: a run whose `result.json` exists is skipped; checkpoints are written to `.partial`
  and renamed on completion.
- CPU smoke test first (tiny subset, 1 epoch, all three arms) before any GPU launch.
- No LLM API calls. No campaign configs or historical outputs change.
- `rclone copy` backup of the new results only.

## Cost estimate and cap

- Basis: a campaign round fine-tunes 5 members × 5 epochs on the same data in about 6 A100-minutes, so roughly
  15 s per epoch. Early stopping in the notebook happened at epoch 26–45.
- Estimate: about 7–12 minutes per run, 15 runs ≈ 2–3 A100-hours. At roughly $2.10 per A100-40GB hour
  (check Modal's current price), that is **about $4–7**.
- Caps: the user removed the GPU-time cap on 2026-12-08 ("do not worry about GPU cost"); runs keep a 3 h timeout and one retry.
  stops if total GPU time exceeds 4 hours (≈ $9).

## Report use

Results feed the paper's "Surrogate ablation" section and table, replacing the single-seed cell 60 comparison,
and are reported as mean ± sd with CIs.
