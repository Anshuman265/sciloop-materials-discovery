"""Small exact statistics used by the controller (no SciPy).

SciPy and PyTorch load two OpenMP runtimes on the local macOS environment and
abort when imported into one process, and the controller runs inside the
training process. These replacements are exact (binomial tail, Student-t CDF
via the regularized incomplete beta) or standard (Nelder-Mead); they are
checked against SciPy in tests run in a separate interpreter.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()


def norm_ppf(p: float) -> float:
    return _N.inv_cdf(p)


def norm_cdf(x):
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def binom_sf_half(successes: int, n: int) -> float:
    """P(X >= successes), X ~ Binomial(n, 1/2): the one-sided ('greater') exact sign-test p-value."""
    if n == 0:
        return 1.0
    return float(sum(math.comb(n, i) for i in range(successes, n + 1)) / 2 ** n)


def _betacf(a, b, x, max_iter=500, eps=3e-16):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(z, nu: float):
    z = np.asarray(z, dtype=np.float64)
    if math.isinf(nu):
        return norm_cdf(z)

    def one(t):
        tail = 0.5 * betainc(nu / 2.0, 0.5, nu / (nu + t * t))
        return 1.0 - tail if t > 0 else tail
    return np.vectorize(one, otypes=[np.float64])(z)


def t_logpdf(x, nu: float, scale):
    x = np.asarray(x, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if math.isinf(nu):
        return -0.5 * (x / scale) ** 2 - np.log(scale) - 0.5 * math.log(2 * math.pi)
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
    return c - np.log(scale) - (nu + 1) / 2 * np.log1p((x / scale) ** 2 / nu)


def spearman(a, b) -> float:
    import pandas as pd
    ra = pd.Series(np.asarray(a, dtype=np.float64)).rank(method="average").to_numpy()
    rb = pd.Series(np.asarray(b, dtype=np.float64)).rank(method="average").to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def nelder_mead(f, x0, *, xatol=1e-8, fatol=1e-10, maxiter=4000):
    """Standard Nelder-Mead (same coefficients and initial simplex as SciPy's default)."""
    x0 = np.asarray(x0, dtype=np.float64)
    n = len(x0)
    sim = [x0]
    for i in range(n):
        y = x0.copy()
        y[i] = y[i] * 1.05 if y[i] != 0 else 0.00025
        sim.append(y)
    sim = np.array(sim)
    fs = np.array([f(s) for s in sim])
    for _ in range(maxiter):
        order = np.argsort(fs, kind="stable")
        sim, fs = sim[order], fs[order]
        if np.max(np.abs(sim[1:] - sim[0])) <= xatol and np.max(np.abs(fs[1:] - fs[0])) <= fatol:
            break
        xbar = sim[:-1].mean(axis=0)
        xr = xbar + (xbar - sim[-1])
        fr = f(xr)
        if fr < fs[0]:
            xe = xbar + 2.0 * (xbar - sim[-1])
            fe = f(xe)
            sim[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fs[-2]:
            sim[-1], fs[-1] = xr, fr
        else:
            if fr < fs[-1]:
                xc = xbar + 0.5 * (xr - xbar)
                fc = f(xc)
                ok = fc <= fr
            else:
                xc = xbar + 0.5 * (sim[-1] - xbar)
                fc = f(xc)
                ok = fc < fs[-1]
            if ok:
                sim[-1], fs[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    sim[i] = sim[0] + 0.5 * (sim[i] - sim[0])
                    fs[i] = f(sim[i])
    i = int(np.argmin(fs))
    return sim[i], float(fs[i])
