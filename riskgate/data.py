"""Dataset loading and feature construction for RiskGate.

Three public datasets are turned into (device features, cloud features, label,
unit id, uplink bits) arrays:

* Apnea-ECG (PhysioNet): per-minute apnea labels; features from QRS annotations.
* AFDB (PhysioNet): 32-beat windows labelled AF / normal from rhythm annotations.
* NSL-KDD: connection records, attack vs. normal.

Only annotation files are used (see scripts/download_data.sh).
"""
from __future__ import annotations

import os
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
RR_MIN, RR_MAX = 0.3, 2.0
HEADER_BITS = 128


def _read_ann(path, ext):
    import wfdb

    a = wfdb.rdann(path, ext)
    return a


# --------------------------------------------------------------------------
# small RR statistics helpers
# --------------------------------------------------------------------------
def rr_stats6(rr):
    """Six cheap per-minute statistics (device features of Apnea-ECG)."""
    m = rr.mean()
    d = np.diff(rr)
    sdnn = rr.std()
    rmssd = np.sqrt(np.mean(d ** 2)) if len(d) else 0.0
    pnn50 = np.mean(np.abs(d) > 0.05) if len(d) else 0.0
    return np.array([m, sdnn, rmssd, pnn50, rr.min() / m, rr.max() / m])


def band_powers(rr, fs=4.0):
    """VLF, LF, HF log band powers and log LF/HF of the 4-Hz resampled RR series."""
    t = np.cumsum(rr)
    t = t - t[0]
    if t[-1] < 30:
        return np.zeros(4)
    grid = np.arange(0, t[-1], 1.0 / fs)
    x = np.interp(grid, t, rr)
    x = x - x.mean()
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 / len(x)

    def bp(lo, hi):
        return p[(f >= lo) & (f < hi)].sum() + 1e-12

    vlf, lf, hf = bp(0.01, 0.04), bp(0.04, 0.15), bp(0.15, 0.4)
    return np.log(np.array([vlf, lf, hf, lf / hf]))


def irregularity5(rr):
    """Five RR-irregularity measures (device features of AFDB)."""
    m = rr.mean()
    d = np.diff(rr)
    cv = rr.std() / m
    nrmssd = np.sqrt(np.mean(d ** 2)) / m
    pnn50 = np.mean(np.abs(d) > 0.05)
    mad = np.median(np.abs(d - np.median(d))) / m
    prel = np.mean(np.abs(d) / rr[:-1] > 0.15)
    return np.array([cv, nrmssd, pnn50, mad, prel])


def sample_entropy(x, m=2, r=0.2):
    x = np.asarray(x, float)
    r = r * (x.std() + 1e-12)
    n = len(x)

    def count(mm):
        emb = np.array([x[i:i + mm] for i in range(n - mm)])
        dist = np.max(np.abs(emb[:, None, :] - emb[None, :, :]), axis=2)
        return (np.sum(dist <= r) - len(emb)) / 2.0

    b, a = count(m), count(m + 1)
    if a <= 0 or b <= 0:
        return 2.5
    return float(-np.log(a / b))


def window_features11(rr):
    dev = irregularity5(rr)
    d = np.diff(rr)
    tp = np.mean((d[1:] * d[:-1]) < 0) if len(d) > 1 else 0.0
    sd1 = np.sqrt(0.5) * np.std(d)
    sd2 = np.sqrt(max(2 * np.var(rr) - 0.5 * np.var(d), 1e-12))
    h, _ = np.histogram(rr, bins=8)
    pr = h[h > 0] / h.sum()
    hent = -np.sum(pr * np.log(pr))
    se = sample_entropy(rr)
    return np.concatenate([dev, [tp, sd1, sd2, sd1 / sd2, hent, se]])


# --------------------------------------------------------------------------
# Apnea-ECG
# --------------------------------------------------------------------------
APNEA_RECORDS = ([f"a{i:02d}" for i in range(1, 21)] + [f"b{i:02d}" for i in range(1, 6)]
                 + [f"c{i:02d}" for i in range(1, 11)] + [f"x{i:02d}" for i in range(1, 36)])


def load_apnea(root):
    Xd, Xc, y, unit, nrr = [], [], [], [], []
    for ri, rec in enumerate(APNEA_RECORDS):
        p = os.path.join(root, "apnea-ecg", rec)
        apn = _read_ann(p, "apn")
        qrs = _read_ann(p, "qrs")
        fs = qrs.fs
        beats = np.array([s for s, sym in zip(qrs.sample, qrs.symbol) if sym in BEAT_SYMBOLS]) / fs
        rr = np.diff(beats)
        tb = beats[1:]
        ok = (rr >= RR_MIN) & (rr <= RR_MAX)
        rr, tb = rr[ok], tb[ok]
        lab = np.array([1 if s == "A" else 0 for s in apn.symbol])
        nmin = len(lab)
        idx = np.floor(tb / 60.0).astype(int)
        per_min = [rr[idx == k] for k in range(nmin)]
        valid = np.array([len(r) >= 30 for r in per_min])
        stats = np.zeros((nmin, 6))
        for k in range(nmin):
            if valid[k]:
                stats[k] = rr_stats6(per_min[k])
        for k in range(nmin):
            if not valid[k]:
                continue
            ctx, rrs = [], []
            for j in range(k - 2, k + 3):
                jj = j if (0 <= j < nmin and valid[j]) else k
                ctx.append(stats[jj])
                rrs.append(per_min[jj])
            rr5 = np.concatenate(rrs)
            Xd.append(stats[k])
            Xc.append(np.concatenate(ctx + [band_powers(rr5)]))
            y.append(lab[k])
            unit.append(ri)
            nrr.append(len(rr5))
    bits = int(HEADER_BITS + 16 * round(np.mean(nrr)))
    return dict(name="Apnea-ECG", Xd=np.array(Xd), Xc=np.array(Xc), y=np.array(y), unit=np.array(unit),
                bits=bits, n_units=len(APNEA_RECORDS), feat_ops=int(8 * round(np.mean(nrr) / 5)))


# --------------------------------------------------------------------------
# AFDB
# --------------------------------------------------------------------------
def load_afdb(root, win=32):
    recs = sorted({f.split(".")[0] for f in os.listdir(os.path.join(root, "afdb")) if f.endswith(".atr")})
    Xd, Xc, y, unit = [], [], [], []
    for ri, rec in enumerate(recs):
        p = os.path.join(root, "afdb", rec)
        atr = _read_ann(p, "atr")
        qrs = _read_ann(p, "qrs")
        fs = atr.fs
        starts, rhy = [], []
        for s, a in zip(atr.sample, atr.aux_note):
            a = a.strip("\x00").strip()
            if a.startswith("("):
                starts.append(s / fs)
                rhy.append(a)
        starts = np.array(starts)
        beats = np.array(qrs.sample) / qrs.fs
        if len(starts) == 0:
            continue
        prev = None
        for w0 in range(0, len(beats) - win - 1, win):
            b = beats[w0:w0 + win + 1]
            rr = np.diff(b)
            if np.any(rr < 0.2) or np.any(rr > 3.0):
                prev = None
                continue
            # rhythm coverage by time
            t0, t1 = b[0], b[-1]
            cover = {}
            for k in range(len(starts)):
                s0 = starts[k]
                s1 = starts[k + 1] if k + 1 < len(starts) else np.inf
                ov = max(0.0, min(t1, s1) - max(t0, s0))
                if ov > 0:
                    cover[rhy[k]] = cover.get(rhy[k], 0.0) + ov
            dur = t1 - t0
            lab = None
            if cover.get("(AFIB", 0.0) > dur / 2:
                lab = 1
            elif cover.get("(N", 0.0) > dur / 2:
                lab = 0
            f = window_features11(rr)
            if lab is not None and prev is not None:
                Xd.append(f[:5])
                Xc.append(np.concatenate([f, prev]))
                y.append(lab)
                unit.append(ri)
            prev = f
    return dict(name="AFDB", Xd=np.array(Xd), Xc=np.array(Xc), y=np.array(y), unit=np.array(unit),
                bits=HEADER_BITS + 2 * win * 16, n_units=len(recs), feat_ops=5 * win)


# --------------------------------------------------------------------------
# NSL-KDD
# --------------------------------------------------------------------------
KDD_COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment",
            "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted",
            "num_root", "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
            "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
            "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
            "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
            "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]
KDD_DEVICE = ["duration", "src_bytes", "dst_bytes", "wrong_fragment", "count", "srv_count",
              "dst_host_count", "dst_host_srv_count"]
KDD_CAT = ["protocol_type", "service", "flag"]


def load_nslkdd(root):
    import pandas as pd

    cols = KDD_COLS + ["label", "difficulty"]
    tr = pd.read_csv(os.path.join(root, "nslkdd", "KDDTrain+.txt"), header=None, names=cols)
    te = pd.read_csv(os.path.join(root, "nslkdd", "KDDTest+.txt"), header=None, names=cols)
    df = pd.concat([tr, te], ignore_index=True)
    unit = np.r_[np.zeros(len(tr), int), np.ones(len(te), int)]
    y = (df["label"] != "normal").astype(int).values
    Xd = np.log1p(df[KDD_DEVICE].astype(float).values)
    num = [c for c in KDD_COLS if c not in KDD_CAT]
    Xn = df[num].astype(float).values
    Xn[:, :] = np.log1p(np.maximum(Xn, 0))
    oh = pd.get_dummies(df[KDD_CAT].astype(str)).astype(float).values
    Xc = np.hstack([Xn, oh])
    return dict(name="NSL-KDD", Xd=Xd, Xc=Xc, y=y, unit=unit,
                bits=HEADER_BITS + 41 * 32, n_units=2, feat_ops=8 * len(KDD_DEVICE))


LOADERS = {"apnea": load_apnea, "afdb": load_afdb, "nslkdd": load_nslkdd}
DATASETS = ["apnea", "afdb", "nslkdd"]
PRETTY = {"apnea": "Apnea-ECG", "afdb": "AFDB", "nslkdd": "NSL-KDD"}


def load_cached(cache_dir, key):
    z = np.load(os.path.join(cache_dir, f"{key}.npz"), allow_pickle=False)
    d = {k: z[k] for k in z.files}
    for k in ("bits", "n_units", "feat_ops"):
        d[k] = int(d[k])
    d["name"] = PRETTY[key]
    return d
