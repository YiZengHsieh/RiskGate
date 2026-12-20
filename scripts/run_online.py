"""Drifting streams: calibrate on one quarter of the records and stream another quarter record by
record (Apnea-ECG, AFDB); calibrate on held-out KDDTrain+ records and stream KDDTest+ (NSL-KDD).
Static CRC thresholds vs. audited adaptive thresholds, plus the (eps, eta) sensitivity grid.
Writes results/online.json."""
import numpy as np

from _common import CACHE, save
from riskgate.core import crc_threshold, deferral_score
from riskgate.data import DATASETS, load_cached
from riskgate.online import audited_aci
from riskgate.pipeline import Fitted, split_indices, subset
from riskgate.policies import balanced_accuracy, dis, err

ALPHA, EPS, ETA, U = 0.05, 0.05, 0.02, 2.0
N_STREAM_SPLITS = 5
EPS_GRID = [0.01, 0.02, 0.05, 0.1]
ETA_GRID = [0.005, 0.02, 0.05]
NSL_CAL = 10000


def stream_parts(d, key, sp):
    tr, pool, spare = split_indices(d, key, sp)
    rng = np.random.default_rng(500 + sp)
    if key == "nslkdd":
        cal = np.sort(rng.choice(spare, NSL_CAL, replace=False))
        return tr, cal, pool  # pool is KDDTest+ in file order
    units = rng.permutation(np.unique(d["unit"][pool]))
    h = len(units) // 2
    cal = pool[np.isin(d["unit"][pool], units[:h])]
    st_units = units[h:]
    stream = np.concatenate([pool[d["unit"][pool] == u] for u in st_units])  # record by record, time order
    return tr, cal, stream


def metrics(S, fwd):
    kept = ~fwd
    yhat = np.where(fwd, S["yc"], S["yd"])
    return dict(risk=float((err(S) * kept).mean()), dis_risk=float((dis(S) * kept).mean()),
                offload=float(fwd.mean()), bacc=balanced_accuracy(S["y"], yhat))


def run_methods(C, S, rng, eps=EPS, eta=ETA, which=("L", "R"), static=True):
    sc = deferral_score(C["p"], C["nu"], 0.5)
    ss = deferral_score(S["p"], S["nu"], 0.5)
    res, curves = {}, {}
    for v in which:
        sig_c = err(C) if v == "L" else dis(C)
        sig_s = err(S) if v == "L" else dis(S)
        tau = crc_threshold(sc, sig_c, ALPHA)
        if static:
            f, taus, _, _ = audited_aci(ss, sig_s, tau, ALPHA, adapt=False)
            res[f"Static CRC-{v}"] = metrics(S, f)
            curves[f"Static CRC-{v}"] = (f, taus)
        f, taus, A, eh = audited_aci(ss, sig_s, tau, ALPHA, eps=eps, eta=eta, U=U, rng=rng)
        m = metrics(S, f)
        m["ehat_mean"] = float(eh.mean())
        m["bound"] = float((min(tau, U) if np.isfinite(min(tau, U)) else 0.0) + eta / eps) / (eta * len(ss))
        res[f"Audited-ACI-{v}"] = m
        curves[f"Audited-ACI-{v}"] = (f, taus)
    return res, curves


def running_risk(S, f, step=50):
    loss = err(S) * ~f
    c = np.cumsum(loss) / np.arange(1, len(loss) + 1)
    return c[::step].tolist()


out = {}
for key in DATASETS:
    d = load_cached(CACHE, key)
    per_split, sens, lens = [], {}, []
    curves0 = None
    for sp in range(N_STREAM_SPLITS):
        tr, cal, stream = stream_parts(d, key, sp)
        F = Fitted(d, tr, seed=sp)
        C, S = F.arrays(d, cal), F.arrays(d, stream)
        lens.append(len(stream))
        rng = np.random.default_rng(900 + sp)
        res, cur = run_methods(C, S, rng)
        per_split.append(res)
        if sp == 0:
            curves0 = {k: dict(risk=running_risk(S, f), tau=[float(x) for x in t[::50]]) for k, (f, t) in cur.items()}
        for eps in EPS_GRID:
            for eta in ETA_GRID:
                r, _ = run_methods(C, S, np.random.default_rng(900 + sp), eps=eps, eta=eta, which=("L",),
                                   static=False)
                sens.setdefault(f"{eps}|{eta}", []).append(r["Audited-ACI-L"])
        print(key, sp, {k: round(v["risk"], 4) for k, v in res.items()}, flush=True)
    meth = per_split[0].keys()
    mean = {m: {k: float(np.mean([ps[m][k] for ps in per_split])) for k in per_split[0][m]} for m in meth}
    sens_mean = {k: {m: float(np.mean([x[m] for x in v])) for m in ("risk", "offload")} for k, v in sens.items()}
    out[key] = dict(mean=mean, sensitivity=sens_mean, curves=curves0, stream_len=lens)
save("online.json", out)
