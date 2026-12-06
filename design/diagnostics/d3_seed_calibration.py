"""Seed-only calibration of the ensemble predictive (CPU, label-free except the 200 seed labels every policy has).

Model: y - mu ~ t_nu(0, sqrt(a^2 + kappa * sigma^2)), sigma = population std of the 5 pretrained members.
(1) nu selection by repeated 5-fold CV held-out log-likelihood; (2) CV interval coverage;
(3) nonparametric bootstrap uncertainty of a, kappa and the ranking-relevant ratio sigma* = a / sqrt(kappa-1);
(4) seed representativeness vs the pool (label-free: predictions only).
"""
import sys, json, numpy as np, pandas as pd
from scipy import stats, optimize
import os
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT)
from analysis.scripts.common import DATA_ROOT

seed = pd.read_csv(DATA_ROOT / "initial_labeled_seed.csv", dtype={"material_id": str}).set_index("material_id")
pre = pd.read_csv(DATA_ROOT / "wbm_ensemble_predictions.csv", dtype={"material_id": str}).set_index("material_id")
s = pre.loc[seed.index]
y, mu, sd = seed.oracle_target.to_numpy(), s.predicted_e_above_hull.to_numpy(), s.uncertainty.to_numpy()
r = y - mu
NUS = [2, 3, 4, 6, 10, 30, np.inf]

def logpdf(res, sig, a, k, nu):
    sc = np.sqrt(a**2 + k * sig**2)
    return stats.norm.logpdf(res, scale=sc) if np.isinf(nu) else stats.t.logpdf(res, nu, scale=sc)

def fit(res, sig, nu):
    f = lambda p: -logpdf(res, sig, np.exp(p[0]), 1 + np.exp(p[1]), nu).sum()
    best = None
    for x0 in ([np.log(.05), 0.0], [np.log(.01), 2.0], [np.log(.1), -2.0]):   # fixed multi-start
        o = optimize.minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
        best = o if best is None or o.fun < best.fun else best
    a, k = float(np.clip(np.exp(best.x[0]), 1e-4, 1)), float(np.clip(1 + np.exp(best.x[1]), 1, 100))
    return a, k, float(best.fun)

out = {"n_seed": int(len(y)), "seed_stable_frac": float((y <= .1).mean()), "mean_residual": float(r.mean())}
print(f"seed n={len(y)}  stable frac={out['seed_stable_frac']:.3f}  mean resid={r.mean():+.4f}  median resid={np.median(r):+.4f}")

# (1)+(2) repeated 5-fold CV
R, F = 20, 5
levels = [0.5, 0.8, 0.9, 0.95]
rows = []
for nu in NUS:
    ll, cov = [], {q: [] for q in levels}
    for rep in range(R):
        perm = np.random.default_rng(1000 + rep).permutation(len(y))
        for f in range(F):
            te = perm[f::F]; tr = np.setdiff1d(perm, te)
            a, k, _ = fit(r[tr], sd[tr], nu)
            ll.append(logpdf(r[te], sd[te], a, k, nu).mean())
            sc = np.sqrt(a**2 + k * sd[te]**2)
            for q in levels:
                z = stats.norm.ppf(.5 + q / 2) if np.isinf(nu) else stats.t.ppf(.5 + q / 2, nu)
                cov[q].append((np.abs(r[te]) <= z * sc).mean())
    a, k, nll = fit(r, sd, nu)
    ll = np.array(ll)
    row = {"nu": nu, "a": a, "kappa": k, "sigma_star": a / np.sqrt(k - 1), "nll_full": nll,
           "cv_ll_per_point": ll.mean(), "cv_ll_se": ll.reshape(R, F).mean(1).std(ddof=1),
           **{f"cv_cov{int(q*100)}": float(np.mean(cov[q])) for q in levels}}
    rows.append(row)
cv = pd.DataFrame(rows)
print("\n(1-2) nu selection by 20x5-fold CV (held-out mean log-lik per point; coverage of central intervals)")
print(cv.round(4).to_string(index=False))
best_nu = cv.loc[cv.cv_ll_per_point.idxmax(), "nu"]
print("CV-selected nu:", best_nu)

# paired CV difference nu=4 vs best and vs Gaussian (same folds)
def cv_ll_vec(nu):
    v = []
    for rep in range(R):
        perm = np.random.default_rng(1000 + rep).permutation(len(y))
        for f in range(F):
            te = perm[f::F]; tr = np.setdiff1d(perm, te)
            a, k, _ = fit(r[tr], sd[tr], nu); v.append(logpdf(r[te], sd[te], a, k, nu).sum())
    return np.array(v).reshape(R, F).sum(1) / len(y)
v4, v2, vinf = cv_ll_vec(4), cv_ll_vec(2), cv_ll_vec(np.inf)
print(f"paired CV LL diff (per point, mean over 20 repeats): nu4-nu2 {np.mean(v4-v2):+.4f} (sd {np.std(v4-v2, ddof=1):.4f}); "
      f"nu4-gauss {np.mean(v4-vinf):+.4f} (sd {np.std(v4-vinf, ddof=1):.4f})")

# (3) bootstrap
B = 2000
boot = {}
for nu in [4.0, best_nu]:
    if nu in boot: continue
    rng = np.random.default_rng(20261206)
    vals = []
    for b in range(B):
        i = rng.integers(0, len(y), len(y))
        a, k, _ = fit(r[i], sd[i], nu); vals.append((a, k, a / np.sqrt(k - 1)))
    vals = np.array(vals); boot[nu] = vals
    q = np.quantile(vals, [.025, .5, .975], axis=0)
    a0, k0, _ = fit(r, sd, nu)
    print(f"\n(3) bootstrap B={B}, nu={nu:g}: a = {a0:.4f} [95% {q[0,0]:.4f}, {q[2,0]:.4f}]  kappa = {k0:.2f} [{q[0,1]:.2f}, {q[2,1]:.2f}]"
          f"  sigma* = a/sqrt(kappa-1) = {a0/np.sqrt(k0-1):.4f} [{q[0,2]:.4f}, {q[2,2]:.4f}]  corr(log a, log kappa) = "
          f"{np.corrcoef(np.log(vals[:,0]), np.log(vals[:,1]))[0,1]:+.2f}")
np.save(os.path.join(__import__("tempfile").gettempdir(), "boot_nu4.npy"), boot[4.0])

# (4) representativeness (label-free)
pool = pd.read_csv(DATA_ROOT / "initial_unlabeled_pool.csv")
for c in ["predicted_e_above_hull", "uncertainty"]:
    ks = stats.ks_2samp(s[c], pool[c])
    print(f"(4) seed vs pool {c}: KS D={ks.statistic:.3f} p={ks.pvalue:.2f}; seed median {s[c].median():.4f} pool median {pool[c].median():.4f}")
print("(4) seed sigma range", sd.min().round(4), sd.max().round(4), "| seed points with sigma < 0.01:", int((sd < .01).sum()),
      "| pool fraction sigma < 0.01:", round(float((pool.uncertainty < .01).mean()), 3))
# calibration in the low-sigma regime that drives top-of-list decisions
lo = sd < np.quantile(sd, .25)
print(f"(4) lowest-sigma quartile of seed (n={lo.sum()}): |resid| median {np.median(np.abs(r[lo])):.4f} vs floor a(nu=4)={fit(r, sd, 4)[0]:.4f}")
cv.to_csv(PROJECT + "/design/diagnostics/d3_seed_calibration_cv.csv", index=False)
