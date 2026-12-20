"""Audited adaptive threshold (adaptive conformal inference with inverse-propensity audits)."""
from __future__ import annotations

import numpy as np


def audited_aci(s, loss_signal, tau1, alpha, eps=0.05, eta=0.02, U=2.0, rng=None, adapt=True):
    """Run the audited threshold over a stream.

    s: deferral scores in stream order; loss_signal: D_t (disagreement or error) revealed only on
    audited samples. Returns forward mask pi_t, thresholds tau_t, audit mask A_t and the IPW risk
    estimates e_hat_t. With adapt=False the threshold stays at tau1 (static rule, no audits).
    """
    rng = rng or np.random.default_rng(0)
    T = len(s)
    tau = min(tau1, U)
    if not np.isfinite(tau):  # CRC found no feasible threshold: forward everything (s >= 0)
        tau = 0.0
    taus = np.empty(T)
    A = rng.random(T) < eps if adapt else np.zeros(T, bool)
    ehat = np.zeros(T)
    fwd = np.empty(T, bool)
    for t in range(T):
        taus[t] = tau
        fwd[t] = (s[t] >= tau) or A[t]
        if adapt:
            if A[t]:
                ehat[t] = loss_signal[t] * (s[t] < tau) / eps
            tau = min(U, tau + eta * (alpha - ehat[t]))
    return fwd, taus, A, ehat
