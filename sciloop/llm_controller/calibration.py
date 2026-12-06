"""Seed-only calibration of the ensemble predictive (surrogate forecasts).

    y - mu ~ t_nu(0, sqrt(a^2 + kappa * sigma^2))

fitted once by maximum likelihood on the 200 seed labels (revealed to every
policy) with the pretrained ensemble's mu/sigma, then frozen for the run. The
procedure is design/diagnostics/d3_seed_calibration.py (fixed multi-start
Nelder-Mead), implemented without SciPy (see stats.py). It is used only to report the surrogate's P(stable) for each
pick (`surrogate_p_stable`) and to score forecasts; it never ranks candidates.
"""
from __future__ import annotations

import math

import numpy as np

from .stats import nelder_mead, t_cdf, t_logpdf


def _logpdf(res, sig, a, k, nu):
    return t_logpdf(res, nu, np.sqrt(a ** 2 + k * sig ** 2))


def fit_seed_calibration(residuals, sigma, nu: float) -> dict:
    res = np.asarray(residuals, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)

    def f(p):
        return -_logpdf(res, sig, np.exp(p[0]), 1 + np.exp(p[1]), nu).sum()

    best = None
    for x0 in ([np.log(.05), 0.0], [np.log(.01), 2.0], [np.log(.1), -2.0]):
        x, fun = nelder_mead(f, x0, xatol=1e-8, fatol=1e-10, maxiter=4000)
        best = (x, fun) if best is None or fun < best[1] else best
    a = float(np.clip(np.exp(best[0][0]), 1e-4, 1))
    kappa = float(np.clip(1 + np.exp(best[0][1]), 1, 100))
    return {"nu": float(nu), "a": a, "kappa": kappa, "n": int(len(res)),
            "neg_log_lik": float(best[1]), "model": "student_t(nu) scale sqrt(a^2 + kappa sigma^2)"}


def p_stable(mu, sigma, cal: dict, tau: float) -> np.ndarray:
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    sc = np.sqrt(cal["a"] ** 2 + cal["kappa"] * sigma ** 2)
    z = (tau - mu) / sc
    return t_cdf(z, math.inf if np.isinf(cal["nu"]) else cal["nu"])
