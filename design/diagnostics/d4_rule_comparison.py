"""Label-free comparison of acquisition rules on saved pools (no WBM oracle labels; seed labels only for calibration).

Rules (one batch of K=100 on a saved pool, scored by the ensemble that would select from it):
  greedy      argsort(mu)
  pos         argsort(-(tau-mu)/sqrt(a^2+kappa*sigma^2))   calibrated probability of stability (expected-hits optimal)
  ens_min     per slot m~U{1..M}; next unused of argsort(f_m)                   (randomized ensemble-member ranking)
  fts         per slot m~U; next unused of argsort(-(tau-f_m)/sigma_eps)        (proposed in v1)
  fts_strat   same as fts, deterministic round-robin member quota (20 each)
  ind_gauss   per slot fresh iid draw mu + sigma*z, argmin (raw sigma)          (original suggestion)
  ind_t_cal   per slot fresh iid draw mu + sqrt(a^2+kappa sigma^2)*t_nu, argmin (calibrated version)
Evaluation (label-free):
  E_hits      sum of calibrated mixture predictive P(y<=tau) over the batch (NB: pos maximizes this by construction)
  LOMO_hits   leave-one-member-out: rule built from 4 members, scored by the held-out member's calibrated P(stable)
  overlap with greedy / pos; mean mu; picks with mu>tau; replicate pairwise overlap (stochastic rules)
  redundancy: mean nearest-neighbour cosine similarity among picks (mean-pooled MACE embeddings), near-duplicate pairs
              (cos>0.995), repeated reduced formulas (polymorphs), distinct chemical systems
"""
import re, sys, math, itertools, numpy as np, pandas as pd
from functools import reduce
from scipy import stats, optimize
import os
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT)
from analysis.scripts.common import DATA_ROOT, wbm_meta

K, TAU, NU = 100, 0.1, float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
NSEED = 10

# ---- calibration from the 200 seed labels only (pretrained ensemble) ----
seed = pd.read_csv(DATA_ROOT / "initial_labeled_seed.csv", dtype={"material_id": str}).set_index("material_id")
pre = pd.read_csv(DATA_ROOT / "wbm_ensemble_predictions.csv", dtype={"material_id": str}).set_index("material_id")
r = seed.oracle_target.to_numpy() - pre.loc[seed.index].predicted_e_above_hull.to_numpy()
sdz = pre.loc[seed.index].uncertainty.to_numpy()
f = lambda p: -stats.t.logpdf(r, NU, scale=np.sqrt(np.exp(2*p[0]) + (1+np.exp(p[1]))*sdz**2)).sum()
o = min((optimize.minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
         for x0 in ([np.log(.05), 0.], [np.log(.01), 2.], [np.log(.1), -2.])), key=lambda o: o.fun)
A, KAP = float(np.exp(o.x[0])), float(1 + np.exp(o.x[1]))
print(f"calibration (seed only, nu={NU:g}): a={A:.4f} kappa={KAP:.3f} sigma*={A/np.sqrt(KAP-1):.4f}")

# ---- embeddings (mean-pooled per structure, L2-normalized) and formulas ----
W = DATA_ROOT / "wbm_prepared"
ids = np.load(W / "ids.npy", allow_pickle=True).astype(str); off = np.load(W / "offsets.npy")
E = np.load(W / "embeddings.npy", mmap_mode="r")
emb = np.add.reduceat(np.asarray(E, dtype=np.float64), off[:-1], axis=0) / np.diff(off)[:, None]
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
row = {m: i for i, m in enumerate(ids)}
meta = wbm_meta()
def parse(fm):
    c = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", fm):
        c[el] = c.get(el, 0) + (float(n) if n else 1.0)
    return c
def reduced(fm):
    c = parse(fm); vals = [int(round(v)) for v in c.values()]; g = reduce(math.gcd, vals) or 1
    return "".join(f"{e}{int(round(v))//g}" for e, v in sorted(c.items()))
def chemsys(fm): return "-".join(sorted(parse(fm)))

def margin_sort(score):            # higher score first, ties -> lower position
    return np.argsort(-score, kind="stable")
def take(lists, members):
    used, out, ptr = set(), [], [0]*len(lists)
    for m in members:
        L = lists[m]
        while L[ptr[m]] in used: ptr[m] += 1
        j = int(L[ptr[m]]); used.add(j); out.append(j); ptr[m] += 1
    return np.array(out)

def rules(P, rng):
    M = len(P); mu, sd = P.mean(0), P.std(0)
    s_tot = np.sqrt(A**2 + KAP*sd**2); s_eps = np.sqrt(A**2 + (KAP-1)*sd**2)
    mem = rng.integers(M, size=K)
    out = {"greedy": np.argsort(mu, kind="stable")[:K],
           "pos": margin_sort((TAU-mu)/s_tot)[:K],
           "ens_min": take([np.argsort(P[m], kind="stable")[:K*2] for m in range(M)], mem),
           "fts": take([margin_sort((TAU-P[m])/s_eps)[:K*2] for m in range(M)], mem),
           "fts_strat": take([margin_sort((TAU-P[m])/s_eps)[:K*2] for m in range(M)], np.arange(K) % M)}
    N = P.shape[1]
    for name, draw in [("ind_gauss", lambda: mu + sd*rng.standard_normal(N)),
                       ("ind_t_cal", lambda: mu + s_tot*rng.standard_t(NU, N))]:
        mask = np.zeros(N, bool); ch = []
        for b in range(K):
            v = draw(); v[mask] = np.inf; j = int(np.argmin(v)); ch.append(j); mask[j] = True
        out[name] = np.array(ch)
    return out
STOCH = {"ens_min", "fts", "ind_gauss", "ind_t_cal"}

def analyse(tag, P, pool_ids):
    P = P.astype(np.float64); M, N = P.shape; mu, sd = P.mean(0), P.std(0)
    pst = stats.t.cdf((TAU-mu)/np.sqrt(A**2 + KAP*sd**2), NU)
    rk = np.empty(N, int); rk[np.argsort(mu, kind="stable")] = np.arange(N)
    erow = np.array([row[m] for m in pool_ids]); fm = meta.loc[pool_ids].formula.to_numpy()
    batches = {k: [] for k in ["greedy", "pos", "ens_min", "fts", "fts_strat", "ind_gauss", "ind_t_cal"]}
    for s in range(NSEED):
        b = rules(P, np.random.default_rng([5310, 99, s]))
        for k, v in b.items():
            if k in STOCH or s == 0: batches[k].append(v)
    # LOMO
    lomo = {k: [] for k in batches}
    for j in range(M):
        Pm = np.delete(P, j, 0); sdm = Pm.std(0)
        pj = stats.t.cdf((TAU - P[j]) / np.sqrt(A**2 + (KAP-1)*sdm**2), NU)
        for s in range(3):
            b = rules(Pm, np.random.default_rng([5310, 98, j, s]))
            for k, v in b.items():
                if k in STOCH or s == 0: lomo[k].append(pj[v].sum())
    rnd = [np.random.default_rng([7, s]).choice(N, K, replace=False) for s in range(5)]
    def red(idx):
        e = emb[erow[idx]]; S = e @ e.T; np.fill_diagonal(S, -1)
        rf = pd.Series([reduced(x) for x in fm[idx]])
        return S.max(1).mean(), int((S[np.triu_indices(K, 1)] > 0.995).sum()), int(rf.duplicated(keep=False).sum()), len({chemsys(x) for x in fm[idx]})
    base = np.mean([red(i)[0] for i in rnd], 0)
    G, Pz = set(batches["greedy"][0]), set(batches["pos"][0])
    res = []
    for k, bs in batches.items():
        R = np.array([red(b) for b in bs])
        res.append({"pool": tag, "rule": k,
            "ov_greedy": np.mean([len(G & set(b)) for b in bs]), "ov_pos": np.mean([len(Pz & set(b)) for b in bs]),
            "mean_mu": np.mean([mu[b].mean() for b in bs]), "n_mu_gt_tau": np.mean([(mu[b] > TAU).sum() for b in bs]),
            "med_mu_rank": np.mean([np.median(rk[b]) for b in bs]),
            "E_hits": np.mean([pst[b].sum() for b in bs]), "LOMO_hits": np.mean(lomo[k]),
            "rep_overlap": np.mean([len(set(a) & set(c)) for a, c in itertools.combinations(bs, 2)]) if len(bs) > 1 else np.nan,
            "nn_cos": R[:, 0].mean(), "nn_cos_random_batch": base, "dup_pairs_cos995": R[:, 1].mean(),
            "polymorph_picks": R[:, 2].mean(), "chemsys": R[:, 3].mean()})
    return res

allres = []
for pol, rr in [("random", 2), ("random", 10), ("random", 18), ("hybrid", 10), ("greedy", 10)]:
    rd = DATA_ROOT / f"active_learning/{pol}/round_{rr:02d}"
    P = np.load(rd / "ensemble_predictions.npy")
    pid = pd.read_csv(rd / "pool_predictions.csv", dtype={"material_id": str}).material_id.to_numpy()
    allres += analyse(f"{pol}_r{rr:02d}", P, pid)
    print("done", pol, rr, flush=True)
d = pd.DataFrame(allres)
d.to_csv(f"{PROJECT}/design/diagnostics/d4_rule_comparison_nu{NU:g}.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(d.round(3).to_string(index=False))
    print("\nMEAN OVER POOLS")
    print(d.groupby("rule", sort=False).mean(numeric_only=True).round(3).to_string())
