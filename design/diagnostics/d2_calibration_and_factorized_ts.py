import re, sys, numpy as np, pandas as pd
from scipy import stats, optimize
import os
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT)
from analysis.scripts.common import DATA_ROOT, wbm_meta
K, TAU, NU = 100, 0.1, 4.0
seed = pd.read_csv(DATA_ROOT / "initial_labeled_seed.csv", dtype={"material_id": str}).set_index("material_id")
pre = pd.read_csv(DATA_ROOT / "wbm_ensemble_predictions.csv", dtype={"material_id": str}).set_index("material_id")
s = pre.loc[seed.index]; y = seed.oracle_target.values; m0 = s.predicted_e_above_hull.values; sd0 = s.uncertainty.values
r = y - m0
def nll(p, nu=NU):
    a, k = np.exp(p[0]), 1 + np.exp(p[1]); sc = np.sqrt(a**2 + k*sd0**2)
    return -stats.t.logpdf(r, nu, scale=sc).sum()
for nu in [2, 4, 10, 1e6]:
    res = optimize.minimize(nll, [np.log(.05), 0.0], args=(nu,), method="Nelder-Mead")
    a, k = np.exp(res.x[0]), 1 + np.exp(res.x[1])
    print(f"nu={nu:g}: floor a={a:.4f}  k={k:.2f} (sqrt k={np.sqrt(k):.2f})  nll={res.fun:.1f}")
res = optimize.minimize(nll, [np.log(.05), 0.0], method="Nelder-Mead"); A, KK = np.exp(res.x[0]), 1 + np.exp(res.x[1])
# leave-one-out-ish check: 5-fold CV coverage of central 90% t interval
idx = np.random.default_rng(0).permutation(200); cov = []
for f in range(5):
    te = idx[f::5]; tr = np.setdiff1d(idx, te)
    rr, ss = r[tr], sd0[tr]
    q = optimize.minimize(lambda p: -stats.t.logpdf(rr, NU, scale=np.sqrt(np.exp(2*p[0]) + (1+np.exp(p[1]))*ss**2)).sum(), [np.log(.05), 0], method="Nelder-Mead").x
    sc = np.sqrt(np.exp(2*q[0]) + (1+np.exp(q[1]))*sd0[te]**2)
    cov += list(np.abs(r[te]) <= stats.t.ppf(.95, NU)*sc)
print("5-fold CV coverage of nominal 90% interval:", np.mean(cov).round(3))

rd = DATA_ROOT / "active_learning/random/round_02"
P = np.load(rd / "ensemble_predictions.npy").astype(np.float64); M, N = P.shape
mu, sd = P.mean(0), P.std(0); D = P - mu
pp = pd.read_csv(rd / "pool_predictions.csv", dtype={"material_id": str})
meta = wbm_meta(); f = meta.loc[pp.material_id].formula.values
chem = np.array(["-".join(sorted(set(re.findall(r"[A-Z][a-z]?", x)))) for x in f])
g = np.argsort(mu, kind="stable")[:K]; G = set(g); rk = np.empty(N, int); rk[np.argsort(mu, kind="stable")] = np.arange(N)
sig_eps = np.sqrt(A**2 + (KK - 1) * sd**2)
pst = stats.t.cdf((TAU - mu) / np.sqrt(A**2 + KK*sd**2), NU)   # predictive P(stable) under calibrated model (label-free on pool)
def summ(name, idx):
    idx = np.asarray(idx); assert len(set(idx)) == K, name
    print(f" {name:44s} ov_greedy {len(G & set(idx)):3d} | chemsys {len(set(chem[idx])):3d} | mean mu {mu[idx].mean():+.3f} | "
          f"n mu>0.1 {(mu[idx] > TAU).sum():3d} | med rank {int(np.median(rk[idx])):6d} | max rank {rk[idx].max():6d} | "
          f"mean sigma {sd[idx].mean():.4f} | E[hits] {pst[idx].sum():5.1f}")
def per_slot(draw, rng):
    ch, mask = [], np.zeros(N, bool)
    for b in range(K):
        v = draw(b, rng); v[mask] = np.inf; j = int(np.argmin(v)); ch.append(j); mask[j] = True
    return ch
print(f"\nPOOL random r02: E[hits] of greedy uses calibrated t predictive; pool mean P(stable)={pst.mean():.3f}")
summ("greedy (argmin mu)", g)
summ("greedy by calibrated P(stable)", np.argsort(-pst, kind="stable")[:K])
for rep in range(3):
    rng = np.random.default_rng(100 + rep)
    summ(f"B member-TS argmin f_m   rep{rep}", per_slot(lambda b, R: P[R.integers(M)].copy(), rng))
    rng = np.random.default_rng(100 + rep)
    summ(f"R member-TS margin (tau-f_m)/sig_eps rep{rep}", per_slot(lambda b, R: -(TAU - P[R.integers(M)]) / sig_eps, rng))
for t in [0.5, 2.0]:
    rng = np.random.default_rng(7)
    summ(f"tempered member-TS margin, s={t}", per_slot(lambda b, R: -(TAU - (mu + t*D[R.integers(M)])) / sig_eps, rng))
for al in [0.1, 1.0]:
    rng = np.random.default_rng(7)
    summ(f"Dirichlet({al}) weights margin", per_slot(lambda b, R: -(TAU - R.dirichlet([al]*M) @ P) / sig_eps, rng))
rng = np.random.default_rng(7)
summ("low-rank Gaussian s=1 (einsum)", per_slot(lambda b, R: mu + np.einsum("m,mn->n", R.standard_normal(M), D)/np.sqrt(M-1), rng))
# stochasticity: overlap between replicate batches of recommended rule
bs = [set(per_slot(lambda b, R: -(TAU - P[R.integers(M)]) / sig_eps, np.random.default_rng(1000+i))) for i in range(5)]
print(" replicate-pair overlap (recommended):", [len(bs[i] & bs[j]) for i in range(5) for j in range(i+1, 5)])
