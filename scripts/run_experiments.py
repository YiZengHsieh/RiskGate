"""Main protocol: record-disjoint splits x 20 calibration/test halves x 8 alphas x 15 policies,
the score ablation (beta) and the threshold sweep of Fig. 7. Writes results/main_<data>.json."""
import sys
import time
from multiprocessing import Pool

import numpy as np

from _common import CACHE, save
from riskgate.core import crc_threshold, deferral_score, uncertainty
from riskgate.data import DATASETS, load_cached
from riskgate.energy import energy_per_sample
from riskgate.pipeline import N_SPLITS, Fitted, cal_test_split, split_indices, subset
from riskgate.policies import POLICIES, balanced_accuracy, err, evaluate, run_policies

ALPHAS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2]
BETAS = [0, 0.25, 0.5, 1, 2, float("inf")]
N_CAL_SPLITS = 20


def run(key):
    t0 = time.time()
    d = load_cached(CACHE, key)
    rows = []  # one dict per (split, trial, alpha, policy)
    abl = []   # beta ablation at alpha = 0.05
    sweep = None
    base = {}
    for sp in range(N_SPLITS[key]):
        tr, pool, _ = split_indices(d, key, sp)
        F = Fitted(d, tr, seed=sp)
        A = F.arrays(d, pool)
        if sp == 0:
            sweep = threshold_sweep(A)
            base = dict(n_params=F.dev.n_params)
        base.setdefault("dev_bacc", []).append(balanced_accuracy(A["y"], A["yd"]))
        base.setdefault("cloud_bacc", []).append(balanced_accuracy(A["y"], A["yc"]))
        rng = np.random.default_rng(10_000 * sp + 7)
        for trial in range(N_CAL_SPLITS):
            ci, ti = cal_test_split(len(pool), rng)
            cal, te = subset(A, ci), subset(A, ti)
            for a in ALPHAS:
                out = run_policies(cal, te, a, rng)
                for name, f in out.items():
                    r = evaluate(te, f, a)
                    r.update(split=sp, trial=trial, alpha=a, policy=name)
                    rows.append(r)
            for b in BETAS:
                s_c = deferral_score(cal["p"], cal["nu"], b)
                s_t = deferral_score(te["p"], te["nu"], b)
                f = s_t >= crc_threshold(s_c, err(cal), 0.05)
                r = evaluate(te, f, 0.05)
                r.update(beta=("inf" if np.isinf(b) else b))
                abl.append(r)
            f = te["l2d"] >= crc_threshold(cal["l2d"], err(cal), 0.05)
            r = evaluate(te, f, 0.05)
            r.update(beta="L2D")
            abl.append(r)
        print(f"{key} split {sp} done ({time.time() - t0:.0f}s)", flush=True)
    summary = summarise(rows, d, base["n_params"])
    ab = {}
    for b in [*(str(x) if not np.isinf(x) else "inf" for x in BETAS), "L2D"]:
        sel = [r for r in abl if str(r["beta"]) == b]
        ab[b] = {k: float(np.mean([r[k] for r in sel])) for k in ("risk", "risk_pos", "offload", "bacc")}
    per_trial = {p: [r["risk"] for r in rows if r["alpha"] == 0.05 and r["policy"] == p]
                 for p in ("RiskGate-L", "Hoeffding-LTT", "L2D-CRC")}
    out = dict(dataset=d["name"], n=int(len(d["y"])), pos=float(d["y"].mean()), units=int(len(np.unique(d["unit"]))),
               ddev=int(d["Xd"].shape[1]), dcl=int(d["Xc"].shape[1]), bits=d["bits"], feat_ops=d["feat_ops"],
               n_params=base["n_params"], n_trials=N_SPLITS[key] * N_CAL_SPLITS, n_splits=N_SPLITS[key],
               dev_bacc=float(np.mean(base["dev_bacc"])), cloud_bacc=float(np.mean(base["cloud_bacc"])),
               summary=summary, ablation=ab, per_trial=per_trial, sweep=sweep, seconds=time.time() - t0)
    save(f"main_{key}.json", out)
    return key


def summarise(rows, d, n_params):
    res = {}
    for a in ALPHAS:
        res[str(a)] = {}
        for p in POLICIES:
            sel = [r for r in rows if r["alpha"] == a and r["policy"] == p]
            risk = np.array([r["risk"] for r in sel])
            off = float(np.mean([r["offload"] for r in sel]))
            res[str(a)][p] = dict(
                risk=float(risk.mean()), risk_sd=float(risk.std()), risk_se=float(risk.std() / np.sqrt(len(risk))),
                viol=float(np.mean([r["viol"] for r in sel])), risk_pos=float(np.mean([r["risk_pos"] for r in sel])),
                dis_risk=float(np.mean([r["dis_risk"] for r in sel])), offload=off,
                bacc=float(np.mean([r["bacc"] for r in sel])),
                e_ble=1e6 * energy_per_sample(off, d["bits"], d["feat_ops"], n_params, "BLE"),
                e_nb=1e3 * energy_per_sample(off, d["bits"], d["feat_ops"], n_params, "NB-IoT"))
    return res


def threshold_sweep(A):
    """Cascade balanced accuracy vs offload rate for four scores (split 0, full pool)."""
    scores = {"uncertainty": uncertainty(A["p"]), "riskgate": deferral_score(A["p"], A["nu"], 0.5),
              "novelty": A["nu"], "l2d": A["l2d"]}
    out = {}
    for name, s in scores.items():
        pts = []
        for q in np.linspace(0, 1, 51):
            tau = np.quantile(s, 1 - q) if q > 0 else np.inf
            f = s >= tau if q > 0 else np.zeros(len(s), bool)
            yhat = np.where(f, A["yc"], A["yd"])
            pts.append([float(f.mean()), balanced_accuracy(A["y"], yhat)])
        out[name] = pts
    return out


if __name__ == "__main__":
    keys = sys.argv[1:] or DATASETS
    with Pool(len(keys)) as pool:
        for k in pool.imap_unordered(run, keys):
            print("finished", k, flush=True)
