from __future__ import annotations
import numpy as np

EPS = 1e-8


def mad(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return 0.0
    med = np.nanmedian(x)
    return float(np.nanmedian(np.abs(x - med)))


def local_geometric_score(x, window=None, eps=EPS):
    """Local Geometric Score in [0,1], higher means more suitable for LGE.

    Uses only the supplied history x. If window is given, last window samples are used.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if window is not None and len(x) > window:
        x = x[-window:]
    if len(x) < 4:
        return np.nan
    denom = x[:-1]
    numer = x[1:]
    p_zero = np.mean(np.abs(denom) < eps)
    p_sign = np.mean(np.sign(denom) * np.sign(numer) < 0)
    y = np.log(np.abs(x) + eps)
    g = np.diff(y)
    dg = np.diff(g)
    denom_mad = mad(g) + eps
    instability = mad(dg) / denom_mad
    score = np.exp(-instability) * (1 - p_zero) * (1 - p_sign)
    if not np.isfinite(score):
        score = 0.0
    return float(np.clip(score, 0.0, 1.0))


def lgs_recommendation(score, tau_low=0.60, tau_high=0.70):
    if score >= tau_high:
        return 'LGE suitable: use as primary zero-training baseline'
    if score >= tau_low:
        return 'Borderline: report LGE but compare with fitted/statistical models'
    return 'LGE not suitable: use alternative fitted/robust models'
