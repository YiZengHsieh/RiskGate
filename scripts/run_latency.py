"""Model sizes and single-sample latency (Python/NumPy, single thread, mean of 200 calls).
Writes results/footprint.json."""
import os
import pickle
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from _common import CACHE, save  # noqa: E402
from riskgate.core import deferral_score  # noqa: E402
from riskgate.data import DATASETS, load_cached  # noqa: E402
from riskgate.pipeline import Fitted, split_indices  # noqa: E402


def timeit(fn, reps=200):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps * 1e6


out = {}
for key in DATASETS:
    d = load_cached(CACHE, key)
    tr, pool, _ = split_indices(d, key, 0)
    F = Fitted(d, tr)
    xd = d["Xd"][pool[:1]]
    xc = d["Xc"][pool[:1]]
    tau = 0.8

    def dev():
        return F.dev.predict_proba1(xd)

    def gate():
        p = F.dev.predict_proba1(xd)
        return deferral_score(p, F.nov.cdf(F.dev.standardise(xd)), 0.5) >= tau

    def cloud():
        return F.cloud.predict(xc)

    out[key] = dict(params=F.dev.n_params, dev_bytes=F.dev.n_bytes, nov_bytes=F.nov.n_bytes,
                    cloud_kib=len(pickle.dumps(F.cloud)) / 1024, dev_us=timeit(dev), gate_us=timeit(gate),
                    cloud_us=timeit(cloud))
    print(key, out[key], flush=True)
save("footprint.json", out)
