"""Build feature caches: python scripts/build_cache.py DATA_DIR CACHE_DIR"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from riskgate.data import DATASETS, LOADERS  # noqa: E402

data_dir, cache = sys.argv[1], sys.argv[2]
os.makedirs(cache, exist_ok=True)
for key in DATASETS:
    d = LOADERS[key](data_dir)
    np.savez_compressed(os.path.join(cache, f"{key}.npz"), Xd=d["Xd"], Xc=d["Xc"], y=d["y"], unit=d["unit"],
                        bits=d["bits"], n_units=d["n_units"], feat_ops=d["feat_ops"])
    print(f"{d['name']}: n={len(d['y'])} pos={d['y'].mean():.3f} units={len(np.unique(d['unit']))} "
          f"ddev={d['Xd'].shape[1]} dcl={d['Xc'].shape[1]} bits={d['bits']} feat_ops={d['feat_ops']}", flush=True)
