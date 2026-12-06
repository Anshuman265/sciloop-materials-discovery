"""Pin production inputs: hash every file an experiment reads, verify at launch."""
from __future__ import annotations

import hashlib
from pathlib import Path


def input_files(cfg, policies=("random", "uncertainty", "hybrid")) -> list:
    """Every file an experiment run reads (relative to cfg.paths.root)."""
    p = cfg.paths
    files = [p.oracle_csv, p.seed_csv, p.initial_pool_csv]
    for pol in policies:
        files += [p.round1_selected.format(policy=pol), p.round1_revealed.format(policy=pol)]
    files += [f"{p.pretrained_dir}/model_{m}.pt" for m in range(cfg.model.ensemble_size)]
    files += [f"{p.wbm_dir}/{f}" for f in ("embeddings.npy", "offsets.npy", "ids.npy")]
    mp_emb = "mp_embeddings.npy" if (p.mp / "mp_embeddings.npy").exists() else "embeddings.npy"
    files += [f"{p.mp_dir}/{f}" for f in (mp_emb, "offsets.npy", "targets.npy", "chemical_splits.npz")]
    return files


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def hash_inputs(cfg, policies=("random", "uncertainty", "hybrid")) -> dict:
    out = {}
    for rel in input_files(cfg, policies):
        path = cfg.paths.p(rel)
        out[rel] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    return out


def verify_inputs(cfg, pinned: dict, policy: str) -> None:
    """Raise if any input the policy reads differs from the manifest."""
    needed = input_files(cfg, (policy,))
    missing = [rel for rel in needed if rel not in pinned]
    if missing:
        raise RuntimeError(f"manifest does not pin {missing}")
    bad = []
    for rel in needed:
        path = cfg.paths.p(rel)
        if path.stat().st_size != pinned[rel]["size"] or sha256_file(path) != pinned[rel]["sha256"]:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"inputs differ from the launch manifest: {bad}")
    print(f"verified {len(needed)} input files against the launch manifest", flush=True)
