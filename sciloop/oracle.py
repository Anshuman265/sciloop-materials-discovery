"""Oracle access with an append-only reveal log.

Oracle labels are the precomputed WBM DFT energies above hull
(e_above_hull_mp2020_corrected_ppd_mp). No new DFT is performed: "revealing"
means reading a label from wbm_oracle_labels.csv after acquisition.

Training code only ever sees `revealed_lookup()`, which contains labels for
the 200 seed materials plus materials revealed in completed selections.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd


def ids_digest(ids) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


class Oracle:
    def __init__(self, lookup: dict, log_path: Path, seed_ids):
        self._lookup = lookup
        self.log_path = Path(log_path)
        self._revealed = set()
        missing = [m for m in seed_ids if m not in lookup]
        if missing:
            raise KeyError(f"{len(missing)} seed IDs have no oracle label")
        self._revealed.update(seed_ids)

    # -- state --------------------------------------------------------------
    @property
    def revealed_ids(self) -> set:
        return set(self._revealed)

    def mark_previously_revealed(self, ids) -> None:
        """Register labels revealed in already-completed rounds (resume)."""
        missing = [m for m in ids if m not in self._lookup]
        if missing:
            raise KeyError(f"{len(missing)} IDs have no oracle label")
        self._revealed.update(ids)

    def revealed_lookup(self) -> dict:
        return {m: self._lookup[m] for m in self._revealed}

    def _log_entries(self):
        if not self.log_path.exists():
            return []
        with open(self.log_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    # -- reveal -------------------------------------------------------------
    def reveal(self, ids, *, policy: str, round_number: int, source: str) -> pd.DataFrame:
        """Reveal labels for an already-saved selection and log it.

        If this (policy, round) was already logged with the same IDs (a resume
        after a crash), nothing new is logged. Different IDs raise: that would
        mean the selection was not deterministic.
        """
        ids = [str(m) for m in ids]
        if len(set(ids)) != len(ids):
            raise AssertionError("duplicate IDs in selection")
        missing = [m for m in ids if m not in self._lookup]
        if missing:
            raise KeyError(f"Missing oracle labels for {len(missing)} materials")
        digest = ids_digest(ids)

        prior = [e for e in self._log_entries()
                 if e["policy"] == policy and e["round"] == round_number]
        if prior and any(e["ids_sha256"] != digest for e in prior):
            raise RuntimeError(
                f"{policy} round {round_number} was already revealed with different IDs")
        already = set(ids) & self._revealed
        if already:
            raise AssertionError(f"{len(already)} selected IDs were revealed before")

        if not prior:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "policy": policy,
                "round": round_number,
                "n": len(ids),
                "source": source,
                "ids_sha256": digest,
                "material_ids": ids,
            }
            with open(self.log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")

        self._revealed.update(ids)
        revealed = pd.DataFrame({"material_id": ids})
        revealed["oracle_target"] = [self._lookup[m] for m in ids]
        revealed["round"] = round_number
        revealed["policy"] = policy
        return revealed
