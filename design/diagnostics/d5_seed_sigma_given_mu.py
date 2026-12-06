"""Seed-only check (200 labels every policy has): among materials the pretrained ensemble predicts stable
(mu <= tau), does larger sigma mean a lower stable fraction, as the calibrated P(stable) rule assumes?"""
import sys, numpy as np, pandas as pd
from scipy import stats
import os
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT)
from analysis.scripts.common import DATA_ROOT
seed = pd.read_csv(DATA_ROOT / "initial_labeled_seed.csv", dtype={"material_id": str}).set_index("material_id")
pre = pd.read_csv(DATA_ROOT / "wbm_ensemble_predictions.csv", dtype={"material_id": str}).set_index("material_id").loc[seed.index]
y, mu, sd = seed.oracle_target.values, pre.predicted_e_above_hull.values, pre.uncertainty.values
A, KAP, NU = 0.0517, 7.95, 4
p = stats.t.cdf((0.1 - mu) / np.sqrt(A**2 + KAP * sd**2), NU)
ps = mu <= 0.1
print("predicted stable n =", ps.sum(), "stable frac", (y[ps] <= .1).mean().round(3))
lo, hi = ps & (sd <= np.median(sd[ps])), ps & (sd > np.median(sd[ps]))
print(f"  low-sigma half  n={lo.sum()} stable frac {(y[lo]<=.1).mean():.3f} | mean mu {mu[lo].mean():+.3f}")
print(f"  high-sigma half n={hi.sum()} stable frac {(y[hi]<=.1).mean():.3f} | mean mu {mu[hi].mean():+.3f}")
print("  Spearman(sigma, y) among predicted stable:", stats.spearmanr(sd[ps], y[ps])[0].round(3),
      "| partial (controlling mu, rank-residual):",
      stats.spearmanr(stats.rankdata(sd[ps]) - np.poly1d(np.polyfit(stats.rankdata(mu[ps]), stats.rankdata(sd[ps]), 1))(stats.rankdata(mu[ps])),
                      stats.rankdata(y[ps]) - np.poly1d(np.polyfit(stats.rankdata(mu[ps]), stats.rankdata(y[ps]), 1))(stats.rankdata(mu[ps])))[0].round(3))
print("  Brier: calibrated P(stable)", np.mean((p - (y <= .1))**2).round(4), "| mu-only logistic-free baseline (1[mu<=tau])",
      np.mean((ps.astype(float) - (y <= .1))**2).round(4))
for q in [(0, .25), (.25, .5), (.5, .75), (.75, .9), (.9, 1.01)]:
    m = (p >= q[0]) & (p < q[1])
    if m.sum(): print(f"  reliability P in [{q[0]:.2f},{q[1]:.2f}): n={m.sum():3d} mean P {p[m].mean():.3f} observed {(y[m]<=.1).mean():.3f}")
# residual skew by sigma
r = y - mu
for lab, m in [("low sigma", sd <= np.median(sd)), ("high sigma", sd > np.median(sd))]:
    print(f"  residual {lab}: median {np.median(r[m]):+.4f} mean {r[m].mean():+.4f} skew {stats.skew(r[m]):+.2f}")
# bootstrap CI of the partial rank correlation (controls mu)
def partial(i):
    a, b, c = stats.rankdata(sd[i]), stats.rankdata(y[i]), stats.rankdata(mu[i])
    ra = a - np.poly1d(np.polyfit(c, a, 1))(c); rb = b - np.poly1d(np.polyfit(c, b, 1))(c)
    return np.corrcoef(ra, rb)[0, 1]
idx = np.where(ps)[0]; rng = np.random.default_rng(20261207)
bs = [partial(rng.choice(idx, len(idx))) for _ in range(2000)]
print(f"  partial corr(sigma, y | mu) among predicted stable: {partial(idx):+.3f}  bootstrap 95% [{np.quantile(bs,.025):+.3f}, {np.quantile(bs,.975):+.3f}]")
