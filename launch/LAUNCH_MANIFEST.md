# SciLoop production launch manifest

**Status: PREPARED, NOT LAUNCHED. Awaiting approval.** Prepared 2026-12-02.
Machine-readable copy: `configs/launch_manifest.json` (the `experiment` function verifies it inside the container).

## 1. Matched configuration (all three policies)

| Setting | Random | Uncertainty | Hybrid |
|---|---|---|---|
| Initial labeled seed | 200 (`initial_labeled_seed.csv`) | same file | same file |
| Rounds × batch | 18 × 100 | 18 × 100 | 18 × 100 |
| Total oracle budget | 2,000 | 2,000 | 2,000 |
| Candidate pool | 215,488 WBM | same | same |
| Starting ensemble | `ensemble/model_{0..4}.pt` | same | same |
| Normalization (mean / std, eV/atom) | 0.1740136593580246 / 0.45373836159706116 | same | same |
| Rule | random | argsort(−σ) | argsort(z(μ) − z(σ)) |
| Round 1 | imported from `round_01_random_*.csv` | `round_01_uncertainty_*.csv` | `round_01_hybrid_*.csv` |

Training (cell 9, identical to Greedy rounds 3–18): 5 members, 5 epochs, AdamW lr 5e-5, wd 1e-4, batch 64, grad clip 1.0, MSE, best MP-validation checkpoint, member seed 42 + 100·round + member, TF32 on, inference batch 512. Model: 128-d input, d_model 128, 4 heads, 2 layers, dropout 0.1.

Config: `configs/sciloop.toml`, sha256 `4952b1f662e4e6fd1819394b7f618a18ac5419562833ae8d78413a33a57f5edf`.

**Random seed schedule.** Round 1 uses `np.random.default_rng(43)` (cell 81, recorded file reproduced exactly). Rounds 2–18 use `np.random.default_rng([43, round])` (the approved Phase 0 decision). All 18 streams are distinct and do not depend on model predictions.

## 2. Oracle

`wbm_oracle_labels.csv`, column `oracle_target` = WBM `e_above_hull_mp2020_corrected_ppd_mp`:
- notebook cell 79 renames that column;
- the cell 12 audit against Matbench Discovery Figshare file 64706751 found all 215,488 IDs matched, max diff 0.0.

Labels are existing dataset values looked up after selection. No new DFT is performed. Hit = `oracle_target ≤ 0.1` eV/atom.

## 3. Outputs (isolated)

| Policy | Volume | Drive |
|---|---|---|
| random | `/workspace/ENM5310/active_learning/random/round_XX/` | `gdrive:ENM5310/active_learning/random/round_XX/` |
| uncertainty | `/workspace/ENM5310/active_learning/uncertainty/round_XX/` | `gdrive:ENM5310/active_learning/uncertainty/round_XX/` |
| hybrid | `/workspace/ENM5310/active_learning/hybrid/round_XX/` | `gdrive:ENM5310/active_learning/hybrid/round_XX/` |
| greedy | **frozen**; the runner refuses it | — |

Each experiment folder also holds `config_snapshot.toml`, `oracle_reveals.jsonl` (append-only) and `backup_log.jsonl`.

**Why runs cannot overwrite Greedy or each other:**
- Each policy writes only under its own folder.
- Greedy is `frozen = true` in the config.
- A completed round is never rewritten.
- A round cannot start if the next round's folder already exists.
- Drive uses `copy --immutable`, which refuses to change a file that already exists.
- A per-policy `modal.Dict` lock blocks a second launch of the same policy.

## 4. Safeguards that are on

- **Resume:** rerunning the same command skips completed rounds. An incomplete round restarts from its last finished stage (selection, then each member).
- **Checkpointing:** the volume is committed after selection, after every member, after `round_complete.json`, and after the backup. Modal retries a preempted container up to 3 times.
- **Validation:** `validate_round` must pass before `round_complete.json` is written, and that marker is written last.
- **Backup:** `rclone copy --immutable`, then `rclone check --one-way`. Interrupted backups are retried on rerun. `sync` is never used.
- **GPU logging:** each `round_complete.json` records the GPU name, peak GPU memory, torch and CUDA versions, member seeds and start/finish times. Each `training_member_m.json` records the training seconds and the GPU.
- **Launch checks:** `--confirm` is required. The config sha256 and all 21 input sha256 hashes must match this manifest. The torch, CUDA and GPU must match Greedy (both the 40GB and 80GB A100-SXM4 are accepted).

## 5. Pinned inputs (sha256, from the read-only preflight on the volume)

21 files are pinned: the oracle, the seed, the initial pool, 6 Round 1 files, 5 ensemble checkpoints, 3 WBM arrays and 4 MP arrays. The full list is in `configs/launch_manifest.json → inputs`. 19 of these also match the Phase 0 read-only copies; MP `mp_embeddings.npy` and `offsets.npy` are pinned by their volume hash only.

## 6. Pre-launch state (preflight, 2026-12-02)

- `active_learning/` contains only `greedy/` (rounds 01–18 complete). `random/`, `uncertainty/` and `hybrid/` do not exist on the volume or on Drive.
- No `sciloop-locks` entries. No running Modal apps.
- `_smoke/p2-20261202` is the Phase 2 scratch folder; it is unrelated to production.

## 7. Environment

Modal image = the `modal_enm5310.py` definition (the cached Greedy image) plus `sciloop/` and `configs/`.

| Component | Version |
|---|---|
| Python | 3.12.16 |
| torch | 2.15.0+cu132 |
| CUDA | 13.2 |
| cuDNN | 9.26 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| rclone | v1.60.1 |

Request: A100-40GB, 8 cores, 32 GiB RAM, 24 h timeout, 3 retries.

## 8. Runtime and cost estimate

| | Per round | Per policy (18 rounds) | All 3 policies |
|---|---|---|---|
| Training 5 × 5 epochs (85.6 s/member measured) | 428 s | | |
| Inference, about 215k pool (22–32 s measured) | 30 s | | |
| Validation and I/O | 15 s | | |
| Drive copy + check | about 80 s | | |
| **Total** | **about 9.2 min** (8–10.5) | **2.8 GPU-h** (2.4–3.2) | **8.4 GPU-h** (7.2–9.4) |

- **Rates** (modal.com/pricing, read 2026-12-02), each including 8 cores and 32 GiB:
  - A100-40GB: $2.82/h
  - A100-80GB: $3.32/h
- **Estimated total cost:**
  - central about **$24**, with all runs on the 40GB card
  - range $20 to $31, the top assuming every run lands on the 80GB card
- **Drive egress:** under 1 GB, about $0.04.
- **Wall clock:**
  - about 2.8 h if the three policies are launched in parallel (separate folders, per-policy locks)
  - about 8.4 h if run one after another

Preemption retries would add the time of any partially finished stage.

## 9. Launch commands (do not run until approved)

```bash
modal run modal_sciloop.py::preflight_report
modal run --detach modal_sciloop.py::experiment --policy random --confirm
modal run --detach modal_sciloop.py::experiment --policy uncertainty --confirm
modal run --detach modal_sciloop.py::experiment --policy hybrid --confirm
```

## 10. Known risks

- **Drive client ID retirement.** rclone warns that its shared Google Drive client ID "will stop working during 2026". The Phase 2 backups worked today. If the ID stops working mid-run, the backup raises an error: the round stays complete on the volume, Modal retries, and the experiment halts after 3 failures without losing data. Fix: create an own OAuth client ID and update the `gdrive-rclone` secret.
- **Training is not bit-reproducible on GPU.** Retraining a member gives the same validation-MAE trajectory to within 5e-7 eV/atom, but the weights differ by up to 1.1e-4. Inference is bitwise reproducible.
- **Greedy Rounds 1–2** ran unseeded on a Colab T4. This is documented and was not rerun.
- **Normalization metadata.** Members 1–4 of the starting ensemble have none (an open Phase 0 item, Round 1 only).
- **Stale locks.** A killed container can leave its lock behind. After confirming that nothing is running, clear it with `modal run modal_sciloop.py::unlock --policy <name>`.
