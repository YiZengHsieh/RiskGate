"""Quick checks of the threshold rules and the audited update (run: python -m pytest tests or python tests/test_core.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from riskgate.core import crc_threshold, plugin_threshold, hoeffding_threshold, deferral_score  # noqa: E402
from riskgate.online import audited_aci  # noqa: E402


def test_crc_feasible_and_monotone():
    rng = np.random.default_rng(0)
    s = rng.random(500)
    e = (rng.random(500) < 0.5 * (1 - s)).astype(float)
    t_prev = -np.inf
    for a in (0.02, 0.05, 0.1, 0.2):
        t = crc_threshold(s, e, a)
        n = len(s)
        risk = np.mean(e * (s < t))
        assert n / (n + 1) * risk + 1 / (n + 1) <= a + 1e-12
        assert t >= t_prev  # larger alpha never forwards more
        t_prev = t


def test_crc_more_conservative_than_plugin():
    rng = np.random.default_rng(1)
    s = rng.random(300)
    e = (rng.random(300) < 0.3).astype(float)
    assert crc_threshold(s, e, 0.05) <= plugin_threshold(s, e, 0.05)
    assert hoeffding_threshold(s, e, 0.05) <= crc_threshold(s, e, 0.05)


def test_crc_small_n_forwards_everything():
    s = np.linspace(0, 1, 10)
    e = np.zeros(10)
    assert crc_threshold(s, e, 0.05) == -np.inf  # n < 1/alpha - 1


def test_crc_validity_monte_carlo():
    rng = np.random.default_rng(2)
    losses = []
    for _ in range(2000):
        s = rng.random(51)
        e = (rng.random(51) < 0.4 * (1 - s)).astype(float)
        t = crc_threshold(s[:50], e[:50], 0.1)
        losses.append(e[50] * (s[50] < t))
    assert np.mean(losses) <= 0.1 + 3 * np.std(losses) / np.sqrt(len(losses))


def test_score_and_aci_bound():
    p = np.array([0.5, 0.9, 0.1])
    assert np.allclose(deferral_score(p, np.zeros(3), 0.5), [1.0, 0.2, 0.2])
    rng = np.random.default_rng(3)
    T = 5000
    s = rng.random(T)
    D = (rng.random(T) < 0.3).astype(float)
    out = audited_aci(s, D, tau1=0.3, alpha=0.05, eps=0.05, eta=0.02, U=2.0, rng=rng, adapt=True)
    ehat = out["ehat"] if isinstance(out, dict) else out[-1]
    assert np.mean(ehat) - 0.05 <= (0.3 + 0.02 / 0.05) / (0.02 * T) + 1e-9


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
