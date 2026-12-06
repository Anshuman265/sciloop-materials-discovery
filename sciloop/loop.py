"""Resumable active-learning experiment runner (one policy per experiment).

Generalizes cell 9's Greedy round loop to any acquisition rule.

Round r (r >= 2), as in cell 9:
  1. pool = WBM IDs (prepared-array order) minus everything already queried
  2. predict with round r-1's ensemble; save pool_predictions.csv and
     ensemble_predictions.npy
  3. select 100 with the policy rule; save selected.csv (no oracle columns)
  4. reveal labels for the saved selection only; save revealed.csv and
     cumulative_labeled.csv; stage marker selection_complete.json
  5. fine-tune each member from round r-1 on MP train + all revealed WBM
     labels; per-member record training_member_{m}.json
  6. validate, then write round_complete.json LAST; then back up to Drive

Round 1 imports the Round 1 selection that cell 81 already made from the
pretrained ensemble's predictions (initial_unlabeled_pool.csv), after checking
that the policy rule reproduces it exactly. Members start from ensemble/.

Resume: completed rounds are skipped; an incomplete round resumes from its
last finished stage (selection, then each member). Completed rounds and the
frozen Greedy experiment are never written to.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .acquisition import select
from .config import Config
from .data import load_mp, load_oracle_lookup, load_wbm, read_ids
from .inference import predict_pool
from .model import configure_backend, load_model
from .oracle import Oracle, ids_digest
from .storage import backup_dir, round_remote
from .training import train_member
from .validate import validate_round


class ExperimentError(RuntimeError):
    pass


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


class ExperimentRunner:
    def __init__(self, cfg: Config, policy: str, *, device=None,
                 wbm=None, mp=None, oracle_lookup=None,
                 predict_fn=None, train_fn=None, backup_fn=None, commit_fn=None, validate_fn=None):
        self.cfg = cfg
        self.policy = cfg.policy(policy)
        if self.policy.frozen:
            raise ExperimentError(f"policy {policy!r} is frozen (completed experiment); refusing to run")
        self.name = policy
        self.rule = self.policy.rule
        self.exp_dir = cfg.paths.experiment(policy)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._wbm, self._mp = wbm, mp
        self.oracle_lookup = oracle_lookup if oracle_lookup is not None else \
            load_oracle_lookup(cfg.paths.p(cfg.paths.oracle_csv))
        self.seed_ids = read_ids(cfg.paths.p(cfg.paths.seed_csv))
        if len(self.seed_ids) != cfg.budget.initial_seed:
            raise ExperimentError(f"expected {cfg.budget.initial_seed} seed IDs, got {len(self.seed_ids)}")

        self.predict_fn = predict_fn or self._predict
        self.train_fn = train_fn or self._train
        self.backup_fn = backup_fn if backup_fn is not None else (
            backup_dir if cfg.storage.backup else None)
        self.oracle = Oracle(self.oracle_lookup, self.exp_dir / "oracle_reveals.jsonl", self.seed_ids)
        # Persist durable state (e.g. modal.Volume.commit) after every stage,
        # so an interrupted container resumes from the last finished stage.
        self.commit_fn = commit_fn
        # Round validation before round_complete.json (subclasses may extend it).
        self.validate_fn = validate_fn or validate_round

    def _commit(self) -> None:
        if self.commit_fn is not None:
            self.commit_fn()

    # -- lazy data ------------------------------------------------------------
    @property
    def wbm(self):
        if self._wbm is None:
            self._wbm = load_wbm(self.cfg.paths.wbm)
        return self._wbm

    @property
    def mp(self):
        if self._mp is None:
            self._mp = load_mp(self.cfg.paths.mp)
        return self._mp

    # -- default compute (cell 9) ---------------------------------------------
    def _predict(self, checkpoint_paths, pool_ids):
        models = [load_model(p, self.device) for p in checkpoint_paths]
        preds = predict_pool(
            models, pool_ids, wbm=self.wbm,
            target_mean=self.cfg.normalization.target_mean,
            target_std=self.cfg.normalization.target_std,
            batch_size=self.cfg.training.inference_batch_size, device=self.device)
        del models
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return preds

    def _train(self, member, checkpoint_in, checkpoint_out, labeled_ids, round_number, revealed_lookup):
        return train_member(
            member, checkpoint_in, checkpoint_out, labeled_ids, round_number,
            mp=self.mp, wbm=self.wbm, oracle_lookup=revealed_lookup,
            cfg=self.cfg, device=self.device)

    # -- bookkeeping ----------------------------------------------------------
    def round_dir(self, r: int) -> Path:
        return self.cfg.paths.round_dir(self.name, r)

    def checkpoint_dir(self, r: int) -> Path:
        return self.cfg.paths.pretrained if r == 0 else self.round_dir(r)

    def _config_guard(self) -> str:
        """Snapshot the config on first run; refuse if it changes later."""
        src = Path(self.cfg.source).read_bytes()
        digest = hashlib.sha256(src).hexdigest()
        snap = self.exp_dir / "config_snapshot.toml"
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        if snap.exists():
            if hashlib.sha256(snap.read_bytes()).hexdigest() != digest:
                raise ExperimentError(
                    f"{snap} differs from the current config; the experiment must use one configuration")
        else:
            snap.write_bytes(src)
        return digest

    def completed_rounds(self) -> list:
        done = [r for r in range(1, self.cfg.budget.n_rounds + 1)
                if (self.round_dir(r) / "round_complete.json").exists()]
        if done != list(range(1, len(done) + 1)):
            raise ExperimentError(f"completed rounds are not contiguous: {done}")
        return done

    def queried_after(self, done) -> set:
        """Seed + revealed IDs of completed rounds, rebuilt from disk."""
        queried = set(self.seed_ids)
        for r in done:
            ids = pd.read_csv(self.round_dir(r) / "revealed.csv").material_id.astype(str).tolist()
            dup = set(ids) & queried
            if dup:
                raise ExperimentError(f"round {r} repeats {len(dup)} previously queried IDs")
            queried |= set(ids)
        return queried

    # -- main entry -----------------------------------------------------------
    def run(self, rounds=None) -> None:
        configure_backend(self.cfg.training.allow_tf32)
        config_sha = self._config_guard()
        done = self.completed_rounds()
        queried = self.queried_after(done)
        self.oracle.mark_previously_revealed(queried)
        targets = rounds or range(1, self.cfg.budget.n_rounds + 1)
        for r in done:                     # a completed round whose backup was interrupted
            self._backup(r, only_if_missing=True)
        for r in targets:
            if r in done:
                print(f"{self.name} round {r:02d}: complete, skipping", flush=True)
                continue
            if r != len(done) + 1:
                raise ExperimentError(f"round {r} requested but round {len(done) + 1} is not complete")
            queried = self.run_round(r, queried, config_sha)
            done.append(r)
        if len(done) == self.cfg.budget.n_rounds:
            assert len(queried) == self.cfg.budget.oracle_budget, len(queried)

    def run_round(self, r: int, queried: set, config_sha: str) -> set:
        cfg, k = self.cfg, self.cfg.budget.acquisition_size
        rd = self.round_dir(r)
        if (rd / "round_complete.json").exists():
            raise ExperimentError(f"{rd} is complete; refusing to modify it")
        nxt = self.round_dir(r + 1)
        if nxt.exists():
            raise ExperimentError(f"{nxt} exists while {rd} is incomplete")
        prev = self.checkpoint_dir(r - 1)
        ckpt_in = [prev / f"model_{m}.pt" for m in range(cfg.model.ensemble_size)]
        for p in ckpt_in:
            if not p.exists():
                raise ExperimentError(f"missing input checkpoint {p}")
        rd.mkdir(parents=True, exist_ok=True)
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print(f"\n{'=' * 70}\n{self.name.upper()} ROUND {r:02d}\n{'=' * 70}", flush=True)

        # ---- stage 1: selection + reveal ------------------------------------
        stage = rd / "selection_complete.json"
        if stage.exists():
            sel = pd.read_csv(rd / "selected.csv")
            sel_ids = sel.material_id.astype(str).tolist()
            if json.loads(stage.read_text())["ids_sha256"] != ids_digest(sel_ids):
                raise ExperimentError(f"{rd}/selected.csv changed after selection stage")
            if set(sel_ids) & queried:
                raise ExperimentError("resumed selection overlaps queried set")
            self.oracle.mark_previously_revealed(sel_ids)
            print("Selection stage already complete; resuming training", flush=True)
        else:
            sel_ids = self._select_and_reveal(r, rd, queried)
            _write_json(stage, {"round": r, "policy": self.name, "n": len(sel_ids),
                                "ids_sha256": ids_digest(sel_ids)})
            self._commit()
        prior = set(queried)
        queried = queried | set(sel_ids)
        cumulative_ids = sorted(queried)

        # ---- stage 2: fine-tune each member ---------------------------------
        revealed_lookup = self.oracle.revealed_lookup()
        assert set(cumulative_ids) <= set(revealed_lookup)
        member_results = []
        for m in range(cfg.model.ensemble_size):
            rec = rd / f"training_member_{m}.json"
            out = rd / f"model_{m}.pt"
            if rec.exists() and out.exists():
                member_results.append(json.loads(rec.read_text()))
                print(f"  member {m}: already trained", flush=True)
                continue
            t0 = time.perf_counter()
            best, history = self.train_fn(m, ckpt_in[m], out, cumulative_ids, r, revealed_lookup)
            res = {"member": m, "best_mp_val_mae": best, "history": history,
                   "seed": cfg.seeds.member_seed(r, m), "checkpoint_in": str(ckpt_in[m]),
                   "train_seconds": round(time.perf_counter() - t0, 2),
                   "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None}
            _write_json(rec, res)
            self._commit()
            member_results.append(res)
        _write_json(rd / "training_metrics.json", member_results)

        # ---- stage 3: validate, marker last ---------------------------------
        self.validate_fn(rd, round_number=r, policy=self.name, rule=self.rule,
                         prior_queried=prior, oracle_lookup=self.oracle_lookup, cfg=cfg)
        sel_seed = (cfg.seeds.random_round1_rng if r == 1 else list(cfg.seeds.random_round_rng) + [r]) \
            if self.rule == "random" else None
        metadata = {
            "round": r,
            "policy": self.name,
            "rule": self.rule,
            "acquisition_size": k,
            "total_queried": len(queried),
            "remaining_pool": cfg.budget.candidate_pool - len(queried),
            "ensemble_size": cfg.model.ensemble_size,
            "epochs": cfg.training.epochs,
            "batch_size": cfg.training.batch_size,
            "learning_rate": cfg.training.learning_rate,
            "weight_decay": cfg.training.weight_decay,
            "target_mean": cfg.normalization.target_mean,
            "target_std": cfg.normalization.target_std,
            "member_seeds": [cfg.seeds.member_seed(r, m) for m in range(cfg.model.ensemble_size)],
            "selection_rng": sel_seed,
            "checkpoint_source": str(self.checkpoint_dir(r - 1)),
            "config_sha256": config_sha,
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
            "gpu_peak_allocated_GiB": (torch.cuda.max_memory_allocated() / 2**30
                                       if self.device.type == "cuda" else None),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "started": started,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "completed": True,
        }
        _write_json(rd / "round_complete.json", metadata)
        self._commit()
        hits = int((pd.read_csv(rd / "revealed.csv").oracle_target <= cfg.budget.stability_threshold).sum())
        print(f"{self.name.upper()} ROUND {r:02d} COMPLETE | hits<= {cfg.budget.stability_threshold}: "
              f"{hits}/{k} | total queried {len(queried)}", flush=True)

        # ---- stage 4: backup (retried by run() if interrupted) ---------------
        self._backup(r)
        return queried

    def _remote(self, r: int) -> str:
        return round_remote(self.cfg, self.round_dir(r))

    def _backup(self, r: int, only_if_missing: bool = False) -> None:
        """rclone copy + check of a completed round; logged on success."""
        if self.backup_fn is None:
            return
        log = self.exp_dir / "backup_log.jsonl"
        remote = self._remote(r)
        if only_if_missing and log.exists() and any(
                json.loads(x).get("remote") == remote and json.loads(x).get("verified")
                for x in log.read_text().splitlines() if x.strip()):
            return
        if only_if_missing:
            print(f"{self.name} round {r:02d}: no verified backup recorded; backing up", flush=True)
        self.backup_fn(self.round_dir(r), remote, log_path=log)
        self._commit()

    def _select_and_reveal(self, r: int, rd: Path, queried: set) -> list:
        cfg, k = self.cfg, self.cfg.budget.acquisition_size
        if r == 1:
            pool = pd.read_csv(cfg.paths.p(cfg.paths.initial_pool_csv))
            pool["material_id"] = pool.material_id.astype(str)
            if set(pool.material_id) & queried or len(pool) != cfg.budget.candidate_pool - len(queried):
                raise ExperimentError("initial pool inconsistent with seed")
            mu = pool.predicted_e_above_hull.to_numpy()
            sigma = pool.uncertainty.to_numpy()
            idx = select(self.rule, mu, sigma, k, round_number=1, seeds=cfg.seeds)
            recorded = pd.read_csv(cfg.paths.p(cfg.paths.round1_selected.format(policy=self.name)))
            recorded_rev = pd.read_csv(cfg.paths.p(cfg.paths.round1_revealed.format(policy=self.name)))
            if pool.material_id.iloc[idx].tolist() != recorded.material_id.astype(str).tolist():
                raise ExperimentError("Round 1 rule does not reproduce the recorded cell 81 selection")
            pool_predictions = pool[["material_id", "predicted_e_above_hull", "uncertainty"]]
            selected = pool_predictions.iloc[idx].copy().reset_index(drop=True)
            source = "imported: cell 81 Round 1 selection (pretrained ensemble)"
        else:
            pool_ids = [mid for mid in self.wbm.ids if mid not in queried]
            if len(pool_ids) != len(self.wbm.ids) - len(queried):
                raise ExperimentError("queried IDs missing from WBM ID list")
            prev = self.checkpoint_dir(r - 1)
            preds = self.predict_fn([prev / f"model_{m}.pt" for m in range(cfg.model.ensemble_size)], pool_ids)
            preds = np.asarray(preds, dtype=np.float32)
            mu, sigma = preds.mean(axis=0), preds.std(axis=0)
            pool_predictions = pd.DataFrame({
                "material_id": pool_ids,
                "predicted_e_above_hull": mu,
                "uncertainty": sigma,
            })
            _write_csv(rd / "pool_predictions.csv", pool_predictions)
            tmp = rd / "ensemble_predictions.npy.tmp.npy"
            np.save(tmp, preds)
            tmp.replace(rd / "ensemble_predictions.npy")
            idx = select(self.rule, mu, sigma, k, round_number=r, seeds=cfg.seeds)
            selected = pool_predictions.iloc[idx].copy().reset_index(drop=True)
            source = f"{self.rule} acquisition from round {r - 1:02d} ensemble"

        selected["round"] = r
        selected["policy"] = self.name
        sel_ids = selected.material_id.astype(str).tolist()
        if len(set(sel_ids)) != k or set(sel_ids) & queried:
            raise ExperimentError("selection has duplicates or overlaps queried set")
        if r == 1:
            _write_csv(rd / "pool_predictions.csv", pool_predictions)
        _write_csv(rd / "selected.csv", selected)          # saved BEFORE any label is read

        revealed = self.oracle.reveal(sel_ids, policy=self.name, round_number=r, source=source)
        if r == 1:
            rec = dict(zip(recorded_rev.material_id.astype(str), recorded_rev.oracle_target))
            if any(rec[m] != t for m, t in zip(revealed.material_id, revealed.oracle_target)):
                raise ExperimentError("Round 1 revealed labels differ from recorded file")
        _write_csv(rd / "revealed.csv", revealed)

        cumulative_ids = sorted(queried | set(sel_ids))
        lookup = self.oracle.revealed_lookup()
        _write_csv(rd / "cumulative_labeled.csv", pd.DataFrame({
            "material_id": cumulative_ids,
            "oracle_target": [lookup[m] for m in cumulative_ids],
        }))
        print(f"Selected {k} | mean revealed {revealed.oracle_target.mean():.4f} | "
              f"best {revealed.oracle_target.min():.4f}", flush=True)
        return sel_ids
