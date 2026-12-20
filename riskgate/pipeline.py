"""Record-disjoint splits and model fitting shared by all experiment scripts."""
from __future__ import annotations

import numpy as np

from .models import Int8LogReg, L2DRejector, Novelty, fit_cloud

N_SPLITS = {"apnea": 10, "afdb": 10, "nslkdd": 5}
MAX_TRAIN_NSL = 40000


def split_indices(d, key, split):
    """Training and pool indices of a split.

    Apnea-ECG/AFDB: half of the records (random, seeded by the split) train, the rest form the pool.
    NSL-KDD: a random half of KDDTrain+ (at most 40 000 samples) trains, KDDTest+ is the pool; the
    unused KDDTrain+ samples are returned as 'spare' (used to calibrate the drift experiment)."""
    rng = np.random.default_rng(1000 + split)
    if key == "nslkdd":
        tr_all = np.where(d["unit"] == 0)[0]
        perm = rng.permutation(tr_all)
        half = perm[: len(perm) // 2]
        train = np.sort(half[:MAX_TRAIN_NSL])
        spare = np.sort(perm[len(perm) // 2:])
        pool = np.where(d["unit"] == 1)[0]
        return train, pool, spare
    units = np.unique(d["unit"])
    perm = rng.permutation(units)
    tr_units = perm[: len(units) // 2]
    train = np.where(np.isin(d["unit"], tr_units))[0]
    pool = np.where(~np.isin(d["unit"], tr_units))[0]
    return train, pool, None


class Fitted:
    def __init__(self, d, train, seed=0):
        Xd, Xc, y = d["Xd"][train], d["Xc"][train], d["y"][train]
        self.dev = Int8LogReg().fit(Xd, y)
        self.cloud = fit_cloud(Xc, y, seed=seed)
        self.nov = Novelty(0.1).fit(self.dev.standardise(Xd), y)
        self.l2d = L2DRejector().fit(Xd, y, seed=seed)

    def arrays(self, d, idx):
        Xd, Xc = d["Xd"][idx], d["Xc"][idx]
        p = self.dev.predict_proba1(Xd)
        return dict(p=p, yd=(p > 0.5).astype(int), yc=self.cloud.predict(Xc).astype(int), y=d["y"][idx],
                    nu=self.nov.cdf(self.dev.standardise(Xd)), l2d=self.l2d.score(Xd), unit=d["unit"][idx],
                    idx=idx)


def subset(a, m):
    return {k: v[m] for k, v in a.items()}


def cal_test_split(n, rng):
    perm = rng.permutation(n)
    h = n // 2
    return perm[:h], perm[h:]
