"""Whitelisted pre-DFT metadata for the controller.

The WBM summary (analysis/external/wbm-summary.csv.gz) also holds the oracle
column and other DFT results. The controller never opens it. A build script
(scripts/build_controller_metadata.py) reads only the whitelisted columns
(`usecols`) and writes controller_data/controller_metadata.csv.gz; the
controller opens only that file, after checking its sha256 against the
configuration.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

WHITELIST = ("material_id", "formula", "n_sites", "protostructure_spglib_initial_structure")

# Columns of the WBM summary that must never reach the controller (DFT results
# or relaxed-structure information). Used by the audit as forbidden tokens.
FORBIDDEN_FIELDS = (
    "e_above_hull_mp2020_corrected_ppd_mp",
    "e_above_hull_wbm",
    "e_form_per_atom_wbm",
    "e_form_per_atom_uncorrected",
    "e_form_per_atom_mp2020_corrected",
    "uncorrected_energy",
    "uncorrected_energy_from_cse",
    "e_correction_per_atom_mp2020",
    "e_correction_per_atom_mp_legacy",
    "bandgap_pbe",
    "volume",
    "protostructure_spglib",
    "site_stats_fingerprint_init_final_norm_diff",
    "unique_prototype",
    "oracle_target",
)

_ELEMENT = re.compile(r"[A-Z][a-z]?")


class MetadataError(RuntimeError):
    pass


def parse_elements(formula: str) -> tuple:
    """Sorted unique element symbols of a WBM formula such as 'Ag2 Au1 Hg1'."""
    return tuple(sorted(set(_ELEMENT.findall(str(formula)))))


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _deterministic_gzip_csv(df: pd.DataFrame) -> bytes:
    raw = df.to_csv(index=False, lineterminator="\n").encode()
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        gz.write(raw)
    return buf.getvalue()


def build_controller_metadata(summary_csv, ids, out_path) -> str:
    """Write the whitelisted metadata for `ids` (in that order); return its sha256."""
    df = pd.read_csv(summary_csv, usecols=list(WHITELIST), dtype={"material_id": str})
    if tuple(sorted(df.columns)) != tuple(sorted(WHITELIST)):
        raise MetadataError(f"unexpected columns {list(df.columns)}")
    df = df.drop_duplicates("material_id").set_index("material_id")
    ids = [str(m) for m in ids]
    missing = [m for m in ids if m not in df.index]
    if missing:
        raise MetadataError(f"{len(missing)} IDs have no metadata (e.g. {missing[:3]})")
    out = df.loc[ids].reset_index()[list(WHITELIST)]
    out["n_sites"] = out["n_sites"].round().astype(int)
    data = _deterministic_gzip_csv(out)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out_path)
    return hashlib.sha256(data).hexdigest()


def prototype_label(protostructure: str) -> str:
    """AFLOW prototype of the initial structure without the element suffix."""
    return str(protostructure).split(":")[0]


def load_controller_metadata(path, expected_sha256: str | None) -> pd.DataFrame:
    """Load the pinned metadata and derive element sets, arity, chemsys, prototype.

    Raises if the file hash differs from the configuration or if any column
    outside the whitelist is present.
    """
    path = Path(path)
    if expected_sha256 is not None:
        found = sha256_file(path)
        if found != expected_sha256:
            raise MetadataError(f"{path}: sha256 {found} != pinned {expected_sha256}")
    df = pd.read_csv(path, dtype={"material_id": str})
    if tuple(df.columns) != WHITELIST:
        raise MetadataError(f"{path}: columns {list(df.columns)} != whitelist {list(WHITELIST)}")
    bad = [c for c in df.columns if c in FORBIDDEN_FIELDS]
    if bad:
        raise MetadataError(f"forbidden columns present: {bad}")
    if df.material_id.duplicated().any():
        raise MetadataError("duplicate material IDs in metadata")
    df["elements"] = df.formula.map(parse_elements)
    df["arity"] = df.elements.map(len).astype(np.int64)
    df["chemsys"] = df.elements.map("-".join)
    df["prototype"] = df.protostructure_spglib_initial_structure.map(prototype_label)
    df["n_sites"] = df.n_sites.astype(np.int64)
    return df.set_index("material_id")
