"""Build controller_data/controller_metadata.csv.gz (whitelisted pre-DFT metadata only).

Reads ONLY the whitelisted columns of the WBM summary (pandas `usecols`; the
oracle and other DFT columns are never parsed) and the WBM ID list
(wbm_prepared/ids.npy, label-free). Output is byte-deterministic (gzip mtime 0);
its sha256 is pinned in configs/sciloop_llm.toml [llm].metadata_sha256.

    python scripts/build_controller_metadata.py --data-root <copy of /workspace/ENM5310>
"""
import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from sciloop.llm_controller.metadata import WHITELIST, build_controller_metadata, load_controller_metadata  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--summary", type=Path, default=PROJECT / "analysis" / "external" / "wbm-summary.csv.gz")
    ap.add_argument("--out", type=Path, default=PROJECT / "controller_data" / "controller_metadata.csv.gz")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists; refusing to overwrite (delete it deliberately to rebuild)")
    ids = np.load(a.data_root / "wbm_prepared" / "ids.npy").astype(str)
    sha = build_controller_metadata(a.summary, ids, a.out)
    df = load_controller_metadata(a.out, sha)
    print(f"wrote {a.out} | rows {len(df)} | columns {list(WHITELIST)}")
    print(f"elements {len({e for t in df.elements for e in t})} | chemsys {df.chemsys.nunique()} | "
          f"prototypes {df.prototype.nunique()}")
    print(f"sha256 {sha}")
