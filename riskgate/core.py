"""RiskGate core: deferral score and threshold rules (CRC, plug-in, Hoeffding/LTT)."""
from __future__ import annotations

import numpy as np


def uncertainty(p):
    return 1.0 - np.abs(2.0 * p - 1.0)


def deferral_score(p, nu, beta=0.5):
    """s(x) = u(x) + beta * nu(x); beta = inf means novelty only."""
    if np.isinf(beta):
        return nu
    return uncertainty(p) + beta * nu


def _sorted_risk(s, e):
    """Sorted unique candidate thresholds and the empirical risk R_n(tau) = mean(e * 1[s < tau]).

    Candidate thresholds are T_n = {s_(1), ..., s_(n), +inf}; R_n at tau = s_(k) counts the
    errors strictly below s_(k)."""
    o = np.argsort(s, kind="mergesort")
    ss, ee = s[o], e[o].astype(float)
    n = len(ss)
    cum = np.concatenate([[0.0], np.cumsum(ee)])  # cum[k] = errors among the k smallest
    # for tau = ss[k] the samples with s < tau are those with index < first occurrence of ss[k]
    first = np.searchsorted(ss, ss, side="left")
    cand = np.concatenate([ss, [np.inf]])
    risk = np.concatenate([cum[first], [cum[n]]]) / n
    return cand, risk


def crc_threshold(s, e, alpha):
    """Conformal risk control (Angelopoulos et al.) for L(tau) = e * 1[s < tau], bound B = 1.

    Returns the largest tau in T_n with n/(n+1) R_n(tau) + 1/(n+1) <= alpha, or -inf
    (forward everything) if none exists."""
    n = len(s)
    if n == 0:
        return -np.inf
    cand, risk = _sorted_risk(s, e)
    ok = n / (n + 1) * risk + 1.0 / (n + 1) <= alpha
    return cand[ok].max() if ok.any() else -np.inf


def plugin_threshold(s, e, alpha):
    """Largest tau whose empirical risk is at most alpha (no finite-sample correction)."""
    if len(s) == 0:
        return -np.inf
    cand, risk = _sorted_risk(s, e)
    ok = risk <= alpha
    return cand[ok].max() if ok.any() else -np.inf


def hoeffding_threshold(s, e, alpha, delta=0.1):
    """Learn-then-Test with Hoeffding p-values and fixed-sequence testing from tau = -inf upward.

    Because R_n is non-decreasing in tau, the procedure accepts the largest tau with
    R_n(tau) + sqrt(log(1/delta) / (2n)) <= alpha."""
    n = len(s)
    if n == 0:
        return -np.inf
    cand, risk = _sorted_risk(s, e)
    ok = risk + np.sqrt(np.log(1.0 / delta) / (2 * n)) <= alpha
    return cand[ok].max() if ok.any() else -np.inf


def forward(s, tau):
    return s >= tau
