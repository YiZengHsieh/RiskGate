"""All deferral policies compared in the paper.

Each policy sees calibration arrays and returns a boolean forward mask on the test arrays.
Arrays are dicts with keys: p (device P(y=1)), yd, yc, y, nu (novelty CDF), l2d (L2D score).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .core import (crc_threshold, deferral_score, hoeffding_threshold, plugin_threshold,
                   uncertainty)

POLICIES = ["Always-device", "Always-cloud", "Random-matched", "Top-20%", "MaxProb-0.9", "Platt-1-alpha",
            "SplitCP-set", "Entropy-plugin", "Margin-plugin", "Combined-plugin", "Hoeffding-LTT", "L2D-CRC",
            "RiskGate-L", "RiskGate-R", "RiskGate-C"]


def binary_entropy(p):
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return -(q * np.log(q) + (1 - q) * np.log(1 - q))


def err(a):
    return (a["yd"] != a["y"]).astype(int)


def dis(a):
    return (a["yd"] != a["yc"]).astype(int)


def logit(p):
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def riskgate_thresholds(cal, alpha, beta=0.5, alpha_pos=None):
    """Thresholds of RiskGate-L, -R and -C on calibration data."""
    s = deferral_score(cal["p"], cal["nu"], beta)
    tL = crc_threshold(s, err(cal), alpha)
    tR = crc_threshold(s, dis(cal), alpha)
    pos = cal["y"] == 1
    tpos = crc_threshold(s[pos], err(cal)[pos], alpha if alpha_pos is None else alpha_pos)
    return tL, tR, min(tL, tpos)


def run_policies(cal, test, alpha, rng, beta=0.5, names=None):
    names = names or POLICIES
    out = {}
    s_cal = deferral_score(cal["p"], cal["nu"], beta)
    s_te = deferral_score(test["p"], test["nu"], beta)
    tL, tR, tC = riskgate_thresholds(cal, alpha, beta)
    n_te = len(test["y"])
    e_cal = err(cal)
    for name in names:
        if name == "Always-device":
            f = np.zeros(n_te, bool)
        elif name == "Always-cloud":
            f = np.ones(n_te, bool)
        elif name == "Random-matched":
            rate = np.mean(s_te >= tL)
            f = rng.random(n_te) < rate
        elif name == "Top-20%":
            q = np.quantile(uncertainty(cal["p"]), 0.8)
            f = uncertainty(test["p"]) > q
        elif name == "MaxProb-0.9":
            f = np.maximum(test["p"], 1 - test["p"]) < 0.9
        elif name == "Platt-1-alpha":
            pl = LogisticRegression(C=1e4, max_iter=1000).fit(logit(cal["p"])[:, None], cal["y"])
            pc = pl.predict_proba(logit(test["p"])[:, None])[:, 1]
            f = np.maximum(pc, 1 - pc) < 1 - alpha
        elif name == "SplitCP-set":
            # least-ambiguous set-valued classifier (LAC): score 1 - p_true
            ptrue = np.where(cal["y"] == 1, cal["p"], 1 - cal["p"])
            sc = np.sort(1 - ptrue)
            n = len(sc)
            k = int(np.ceil((n + 1) * (1 - alpha)))
            qhat = sc[min(k, n) - 1] if k <= n else np.inf
            in1 = (1 - test["p"]) <= qhat
            in0 = test["p"] <= qhat
            f = (in1.astype(int) + in0.astype(int)) != 1
        elif name == "Entropy-plugin":
            t = plugin_threshold(binary_entropy(cal["p"]), e_cal, alpha)
            f = binary_entropy(test["p"]) >= t
        elif name == "Margin-plugin":
            t = plugin_threshold(uncertainty(cal["p"]), e_cal, alpha)
            f = uncertainty(test["p"]) >= t
        elif name == "Combined-plugin":
            f = s_te >= plugin_threshold(s_cal, e_cal, alpha)
        elif name == "Hoeffding-LTT":
            f = s_te >= hoeffding_threshold(s_cal, e_cal, alpha, delta=0.1)
        elif name == "L2D-CRC":
            f = test["l2d"] >= crc_threshold(cal["l2d"], e_cal, alpha)
        elif name == "RiskGate-L":
            f = s_te >= tL
        elif name == "RiskGate-R":
            f = s_te >= tR
        elif name == "RiskGate-C":
            f = s_te >= tC
        else:
            raise KeyError(name)
        out[name] = f
    return out


def balanced_accuracy(y, yhat):
    r = [np.mean(yhat[y == c] == c) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(r))


def evaluate(test, f, alpha):
    e = err(test)
    kept = ~f
    loss = e * kept
    pos = test["y"] == 1
    yhat = np.where(f, test["yc"], test["yd"])
    return dict(risk=float(loss.mean()), viol=float(loss.mean() > alpha),
                risk_pos=float(loss[pos].mean()) if pos.any() else 0.0,
                dis_risk=float((dis(test) * kept).mean()),
                offload=float(f.mean()), bacc=balanced_accuracy(test["y"], yhat))
