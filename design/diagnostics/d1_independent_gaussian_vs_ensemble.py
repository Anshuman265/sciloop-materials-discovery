"""Label-free FTS design diagnostics. Uses only: seed labels (already revealed), saved predictions, WBM formulas."""
import re, sys, numpy as np, pandas as pd
from scipy import stats
import os
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT)
from analysis.scripts.common import DATA_ROOT, wbm_meta
K = 100
seed = pd.read_csv(DATA_ROOT / "initial_labeled_seed.csv", dtype={"material_id": str}).set_index("material_id")
pre = pd.read_csv(DATA_ROOT / "wbm_ensemble_predictions.csv", dtype={"material_id": str}).set_index("material_id")
s = pre.loc[seed.index]; y = seed.oracle_target.values; mu = s.predicted_e_above_hull.values; sd = s.uncertainty.values
z = (y - mu) / sd
sdu = sd * np.sqrt(5 / 4)
print("SEED n", len(y), "MAE", np.abs(y-mu).mean().round(4), "bias", (y-mu).mean().round(4), "stable frac", (y<=0.1).mean())
print(" z: rms", np.sqrt((z**2).mean()).round(2), "MAD-scale", (stats.median_abs_deviation(z, scale='normal')).round(2),
      "q50|z|", np.median(np.abs(z)).round(2), "q95|z|", np.quantile(np.abs(z), .95).round(2), "cov2", (np.abs(z)<=2).mean())
for scale in [1, 2, 3, 5, 8]:
    print("  s", scale, "cov(|e|<=2 s sd)", (np.abs(z) <= 2*scale).mean().round(3))
print(" spearman sigma,|err|", stats.spearmanr(sd, np.abs(y-mu))[0].round(3), "kurtosis z", stats.kurtosis(z).round(1))
# pool diagnostics on random round 2 (pool scored by round-1 ensemble)
rd = DATA_ROOT / "active_learning/random/round_02"
P = np.load(rd / "ensemble_predictions.npy").astype(np.float64)
pp = pd.read_csv(rd / "pool_predictions.csv", dtype={"material_id": str})
M, N = P.shape; mu = P.mean(0); sd = P.std(0); su = P.std(0, ddof=1); D = P - mu
print("\nPOOL N", N, "mu sd", mu.std().round(3), "sigma median", np.median(sd).round(4), "mu gap top100->top1000",
      (np.sort(mu)[1000]-np.sort(mu)[100]).round(4), "sigma median among greedy top1000", np.median(sd[np.argsort(mu)[:1000]]).round(4))
C = np.corrcoef(D); print(" member-deviation corr offdiag mean", C[~np.eye(M, dtype=bool)].mean().round(3))
meta = wbm_meta(); f = meta.loc[pp.material_id].formula.values
chem = np.array(["-".join(sorted(set(re.findall(r"[A-Z][a-z]?", x)))) for x in f])
g = np.argsort(mu, kind="stable")[:K]; G = set(g); rankmu = np.empty(N, int); rankmu[np.argsort(mu, kind="stable")] = np.arange(N)
def summ(name, idx):
    idx = np.asarray(idx); assert len(set(idx)) == K
    print(f" {name:42s} overlap_greedy {len(G & set(idx)):3d} | chemsys {len(set(chem[idx])):3d} | max top-chemsys {pd.Series(chem[idx]).value_counts().iloc[0]:3d}"
          f" | mean mu {mu[idx].mean():+.3f} | median mu-rank {int(np.median(rankmu[idx])):6d} | max rank {rankmu[idx].max():6d}")
rng = np.random.default_rng(0)
summ("greedy", g)
def per_slot(draw):
    chosen, mask = [], np.zeros(N, bool)
    for b in range(K):
        f_ = draw(b); f_[mask] = np.inf; j = int(np.argmin(f_)); chosen.append(j); mask[j] = True
    return chosen
for sc in [1, 3, 6]:
    summ(f"A single-draw top-k iid N, s={sc}", np.argsort(mu + sc*su*rng.standard_normal(N))[:K])
    summ(f"A per-slot iid N, s={sc}", per_slot(lambda b: mu + sc*su*rng.standard_normal(N)))
summ("B member TS per slot (m~U)", per_slot(lambda b: P[rng.integers(M)].copy()))
for sc in [1, 3, 6]:
    summ(f"C low-rank only (lam=1), s={sc}", per_slot(lambda b: mu + sc*(rng.standard_normal(M) @ D)/np.sqrt(M-1)))
    summ(f"C factorized lam=0.5, s={sc}", per_slot(lambda b: mu + sc*(np.sqrt(.5)*(rng.standard_normal(M) @ D)/np.sqrt(M-1) + np.sqrt(.5)*su*rng.standard_normal(N))))
    summ(f"C factorized lam=0.5, t4 resid, s={sc}", per_slot(lambda b: mu + sc*(np.sqrt(.5)*(rng.standard_normal(M) @ D)/np.sqrt(M-1) + np.sqrt(.5)*su*rng.standard_t(4, N)/np.sqrt(2))))
