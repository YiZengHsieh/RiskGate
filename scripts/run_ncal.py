"""Calibration-size study: 1000 random calibration draws of size n from the split-0 pool,
test on the remaining pool samples. Writes results/ncal.json."""
import numpy as np

from _common import CACHE, save
from riskgate.core import crc_threshold, deferral_score, hoeffding_threshold, plugin_threshold
from riskgate.data import DATASETS, load_cached
from riskgate.pipeline import Fitted, split_indices
from riskgate.policies import err

NS = [25, 50, 100, 200, 800, 3200]
DRAWS = 1000
RULES = {"CRC": crc_threshold, "Plug-in": plugin_threshold, "Hoeffding": hoeffding_threshold}

out = {}
for key in DATASETS:
    d = load_cached(CACHE, key)
    tr, pool, _ = split_indices(d, key, 0)
    A = Fitted(d, tr).arrays(d, pool)
    s = deferral_score(A["p"], A["nu"], 0.5)
    e = err(A)
    N = len(s)
    rng = np.random.default_rng(42)
    res = {}
    for n in NS:
        acc = {r: dict(risk=[], off=[]) for r in RULES}
        for _ in range(DRAWS):
            perm = rng.permutation(N)
            c, t = perm[:n], perm[n:]
            for r, fn in RULES.items():
                tau = fn(s[c], e[c], 0.05)
                f = s[t] >= tau
                acc[r]["risk"].append(float((e[t] * ~f).mean()))
                acc[r]["off"].append(float(f.mean()))
        res[str(n)] = {r: dict(risk=float(np.mean(v["risk"])),
                               risk_ci=float(1.96 * np.std(v["risk"]) / np.sqrt(DRAWS)),
                               risk_se=float(np.std(v["risk"]) / np.sqrt(DRAWS)),
                               offload=float(np.mean(v["off"]))) for r, v in acc.items()}
        print(key, n, {r: round(res[str(n)][r]["risk"], 4) for r in RULES}, flush=True)
    out[key] = res
save("ncal.json", out)
