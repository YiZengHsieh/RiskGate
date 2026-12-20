"""Generate all LaTeX tables and the number macros (numbers.tex) from results/*.json.

Every result quoted in the paper text is a macro \\R{key} defined in numbers.tex, so no number in
the paper is typed by hand. Usage: python make_tables.py OUT_DIR"""
import os
import sys

import numpy as np

from _common import load

OUT = sys.argv[1] if len(sys.argv) > 1 else "generated"
os.makedirs(OUT, exist_ok=True)
KEYS = ["apnea", "afdb", "nslkdd"]
P = {"apnea": "A", "afdb": "F", "nslkdd": "K"}
NAMES = {"apnea": "Apnea-ECG", "afdb": "AFDB", "nslkdd": "NSL-KDD"}
M = {k: load(f"main_{k}.json") for k in KEYS}
NC = load("ncal.json")
ON = load("online.json")
B = load("benchmark.json")
FP = load("footprint.json")
SHORT = {"Always-device": "dev", "Always-cloud": "cloud", "Random-matched": "rand", "Top-20%": "top",
         "MaxProb-0.9": "maxp", "Platt-1-alpha": "platt", "SplitCP-set": "cp", "Entropy-plugin": "ent",
         "Margin-plugin": "mar", "Combined-plugin": "comb", "Hoeffding-LTT": "hoef", "L2D-CRC": "l2d",
         "RiskGate-L": "L", "RiskGate-R": "R", "RiskGate-C": "C"}
V = {}


def put(key, val, fmt):
    V[key] = format(val, fmt)


def pct(x):
    return 100 * x


# ------------------------------------------------------------------ numbers
for k in KEYS:
    p, m = P[k], M[k]
    put(f"{p}-n", m["n"], ",d")
    V[f"{p}-n"] = V[f"{p}-n"].replace(",", "\\,")
    put(f"{p}-units", m["units"], "d")
    put(f"{p}-bits", m["bits"], "d")
    put(f"{p}-trials", m["n_trials"], "d")
    put(f"{p}-devbacc", m["dev_bacc"], ".4f")
    put(f"{p}-cloudbacc", m["cloud_bacc"], ".4f")
    S = m["summary"]["0.05"]
    for pol, sh in SHORT.items():
        s = S[pol]
        put(f"{p}-{sh}-risk", s["risk"], ".4f")
        put(f"{p}-{sh}-rsk", s["risk"], ".3f")
        put(f"{p}-{sh}-se", s["risk_se"], ".4f")
        put(f"{p}-{sh}-viol", s["viol"], ".2f")
        put(f"{p}-{sh}-rpos", s["risk_pos"], ".3f")
        put(f"{p}-{sh}-off", pct(s["offload"]), ".1f")
        put(f"{p}-{sh}-offi", pct(s["offload"]), ".0f")
        put(f"{p}-{sh}-bacc", s["bacc"], ".4f")
        put(f"{p}-{sh}-bac", s["bacc"], ".3f")
        put(f"{p}-{sh}-eble", s["e_ble"], ".1f" if s["e_ble"] < 100 else ".0f")
    for pol, sh in (("RiskGate-L", "L"), ("Hoeffding-LTT", "hoef"), ("L2D-CRC", "l2d")):
        r = np.asarray(m["per_trial"][pol])
        put(f"{p}-{sh}-q95", np.quantile(r, 0.95), ".4f")
        put(f"{p}-{sh}-max", r.max(), ".4f")
        put(f"{p}-{sh}-q05", np.quantile(r, 0.05), ".4f")
    put(f"{p}-L-enb", S["RiskGate-L"]["e_nb"], ".2f")
    put(f"{p}-cloud-enb", S["Always-cloud"]["e_nb"], ".2f")
    put(f"{p}-hoef-enb", S["Hoeffding-LTT"]["e_nb"], ".2f")
    put(f"{p}-hoef-eble2", S["Hoeffding-LTT"]["e_ble"], ".1f")
    put(f"{p}-L-eble2", S["RiskGate-L"]["e_ble"], ".1f")
    put(f"{p}-hoef-dup", pct(S["Hoeffding-LTT"]["offload"] - S["RiskGate-L"]["offload"]), ".1f")
    put(f"{p}-C-dup", pct(S["RiskGate-C"]["offload"] - S["RiskGate-L"]["offload"]), ".1f")
    put(f"{p}-casc-gap", S["Always-cloud"]["bacc"] - S["RiskGate-L"]["bacc"], ".4f")
    put(f"{p}-saving", pct(1 - S["RiskGate-L"]["e_ble"] / S["Always-cloud"]["e_ble"]), ".0f")
    for i, a in enumerate(m["summary"]):
        put(f"{p}-L-off-a{i}", pct(m["summary"][a]["RiskGate-L"]["offload"]), ".1f")
        put(f"{p}-L-risk-a{i}", m["summary"][a]["RiskGate-L"]["risk"], ".4f")
    for b, v in m["ablation"].items():
        bb = b.replace(".", "")
        put(f"{p}-b{bb}-off", pct(v["offload"]), ".1f")
        put(f"{p}-b{bb}-rpos", v["risk_pos"], ".3f")
        put(f"{p}-b{bb}-bacc", v["bacc"], ".3f")
    for n, rr in NC[k].items():
        for rule, sh in (("CRC", "crc"), ("Plug-in", "plug"), ("Hoeffding", "hoef")):
            put(f"{p}-n{n}-{sh}-risk", rr[rule]["risk"], ".4f")
            put(f"{p}-n{n}-{sh}-se", rr[rule]["risk_se"], ".4f")
            put(f"{p}-n{n}-{sh}-off", pct(rr[rule]["offload"]), ".1f")
    o = ON[k]
    for meth, sh in (("Static CRC-L", "sL"), ("Static CRC-R", "sR"), ("Audited-ACI-L", "aL"), ("Audited-ACI-R", "aR")):
        r = o["mean"][meth]
        put(f"{p}-{sh}-risk", r["risk"], ".4f")
        put(f"{p}-{sh}-rsk", r["risk"], ".3f")
        put(f"{p}-{sh}-dis", r["dis_risk"], ".3f")
        put(f"{p}-{sh}-off", pct(r["offload"]), ".1f")
        put(f"{p}-{sh}-bacc", r["bacc"], ".4f")
        if "ehat_mean" in r:
            put(f"{p}-{sh}-ehat", r["ehat_mean"], ".4f")
            put(f"{p}-{sh}-bound", r["bound"], ".3f")
    put(f"{p}-streamlen", o["stream_len"][0], "d")
    sv = o["sensitivity"]
    rk = [v["risk"] for v in sv.values()]
    of = [v["offload"] for v in sv.values()]
    put(f"{p}-sens-rmin", min(rk), ".3f")
    put(f"{p}-sens-rmax", max(rk), ".3f")
    put(f"{p}-sens-omin", pct(min(of)), ".0f")
    put(f"{p}-sens-omax", pct(max(of)), ".0f")
    for key, v in sv.items():
        e, h = key.split("|")
        put(f"{p}-e{e.replace('.', '')}-h{h.replace('.', '')}-risk", v["risk"], ".3f")
        put(f"{p}-e{e.replace('.', '')}-h{h.replace('.', '')}-off", pct(v["offload"]), ".0f")
    for f in ("device", "cloud"):
        d = B[k][f]
        best = max((n for n in d if "RiskGate" not in n), key=d.get)
        V[f"{p}-bench-{f}-best"] = best
        put(f"{p}-bench-{f}-bestv", d[best], ".3f")
        put(f"{p}-bench-{f}-int8", d["Int8 LR (RiskGate device)"], ".3f")
        put(f"{p}-bench-{f}-hgb", d["Balanced HistGB (RiskGate cloud)"], ".3f")
        put(f"{p}-bench-{f}-lr", d["Logistic regression"], ".3f")
    fp = FP[k]
    put(f"{p}-devB", fp["dev_bytes"], "d")
    put(f"{p}-novB", fp["nov_bytes"], "d")
    put(f"{p}-gateus", fp["gate_us"], ".0f")
    put(f"{p}-cloudus", fp["cloud_us"], ".0f")
    put(f"{p}-params", fp["params"], "d")

with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% generated by scripts/make_tables.py -- do not edit\n")
    for k, v in V.items():
        f.write(f"\\expandafter\\def\\csname rg@{k}\\endcsname{{{v}}}\n")


# ------------------------------------------------------------------ tables
def w(name, s):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("% generated by scripts/make_tables.py -- do not edit\n" + s)


# Table I: datasets
rows = []
for k in KEYS:
    m = M[k]
    rows.append(f"{NAMES[k]} & {m['n']} & {m['pos']:.3f} & {m['units']} & {m['ddev']} & {m['dcl']} & {m['bits']} & "
                f"{m['n_splits']}$\\times$20 \\\\")
w("tab_data.tex", r"""\begin{table}[t]\centering
\caption{Datasets as used in this study (counts after windowing and quality filtering, computed by \texttt{data.py}).}\label{tab:data}
\setlength{\tabcolsep}{3pt}\footnotesize
\begin{tabular}{lrrrrrrr}\toprule
Dataset & Samples & Pos. & Units & $d_{\rm dev}$ & $d_{\rm cl}$ & Bits & Trials\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\\[2pt]
\parbox{\columnwidth}{\scriptsize Units: records (Apnea-ECG, AFDB) or files (NSL-KDD). Bits: uplink payload per offloaded sample. Trials: training splits $\times$ calibration/test splits.}
\end{table}
""")

# Tables III-V: policies at alpha = 0.05
for k, lab in zip(KEYS, ("tab:apnea", "tab:afdb", "tab:nsl")):
    S = M[k]["summary"]["0.05"]
    rows = []
    for pol in SHORT:
        s = S[pol]
        name = f"\\textbf{{{pol}}}" if pol.startswith("RiskGate") else pol
        rows.append(f"{name} & {s['risk']:.4f}$\\pm${s['risk_sd']:.4f} & {s['viol']:.2f} & {s['risk_pos']:.4f} & "
                    f"{s['offload']:.3f} & {s['bacc']:.4f} & {s['e_ble']:.1f} & {s['e_nb']:.2f}\\\\")
    nsp = M[k]["n_splits"]
    w(f"tab_{k}.tex", r"""\begin{table*}[t]\centering
\caption{""" + NAMES[k] + r""": deferral policies at $\alpha=0.05$, mean over """ + f"{nsp}$\\times$20" + r""" trials. Risk = fraction of test samples on which the device is wrong and the sample is not offloaded; P(viol) = fraction of trials with risk $>\alpha$; Risk$^+$ = same risk among positive samples; energy from the model in Table~\ref{tab:energy}.}\label{""" + lab + r"""}
\footnotesize
\begin{tabular}{lrrrrrrr}\toprule
Policy & Risk (mean$\pm$sd) & P(viol) & Risk$^+$ & Offload & Casc.\ bAcc & $E_{\rm BLE}$ ($\mu$J) & $E_{\rm NB}$ (mJ)\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table*}
""")

# Table VI: alpha sweep
rows = []
for k in KEYS:
    m = M[k]
    first = True
    for a, S in m["summary"].items():
        s = S["RiskGate-L"]
        rows.append(f"{NAMES[k] if first else ''} & {float(a):.3f} & {s['risk']:.4f} & {s['offload']:.3f} & {s['bacc']:.4f} "
                    f"& {S['Always-device']['bacc']:.4f} & {S['Always-cloud']['bacc']:.4f}\\\\")
        first = False
    if k != KEYS[-1]:
        rows.append("\\midrule")
w("tab_alpha.tex", r"""\begin{table}[t]\centering
\caption{RiskGate-L across target levels (means over all trials).}\label{tab:alpha}
\setlength{\tabcolsep}{3pt}\footnotesize
\begin{tabular}{lrrrrrr}\toprule
Data & $\alpha$ & Risk & Offload & Casc. & Dev. & Cloud\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\\[2pt]
\parbox{\columnwidth}{\scriptsize Casc./Dev./Cloud: balanced accuracy of the cascade, device only, cloud only.}
\end{table}
""")

# Table VII: calibration size
rows = []
for k in KEYS:
    first = True
    for n, rr in NC[k].items():
        rows.append(f"{NAMES[k] if first else ''} & {n} & {rr['CRC']['risk']:.4f} & {rr['Plug-in']['risk']:.4f} & "
                    f"{rr['Hoeffding']['risk']:.4f} & {rr['CRC']['offload']:.3f} & {rr['Plug-in']['offload']:.3f} & "
                    f"{rr['Hoeffding']['offload']:.3f}\\\\")
        first = False
    if k != KEYS[-1]:
        rows.append("\\midrule")
w("tab_ncal.tex", r"""\begin{table}[t]\centering
\caption{Small calibration sets ($\alpha=0.05$, 1000 random calibration draws from the split-0 pool): mean test risk and offload rate.}\label{tab:ncal}
\setlength{\tabcolsep}{2.5pt}\footnotesize
\begin{tabular}{lrrrrrrr}\toprule
& & \multicolumn{3}{c}{Mean risk} & \multicolumn{3}{c}{Offload}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Data & $n$ & CRC & Plug & Hoeff. & CRC & Plug & Hoeff.\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# Table VIII: ablation
labels = [("0", "0 (uncertainty)"), ("0.25", "0.25"), ("0.5", "0.5 (default)"), ("1", "1"), ("2", "2"),
          ("inf", "$\\infty$ (novelty)"), ("L2D", "L2D score")]
rows = []
for b, lb in labels:
    cells = " & ".join(f"{M[k]['ablation'][b]['offload']:.3f} & {M[k]['ablation'][b]['risk_pos']:.3f}" for k in KEYS)
    rows.append(f"{lb} & {cells}\\\\")
w("tab_ablation.tex", r"""\begin{table}[t]\centering
\caption{Score ablation under CRC at $\alpha=0.05$: offload rate (lower is better; all rows control the same risk) and positive-class risk.}\label{tab:ablation}
\setlength{\tabcolsep}{3pt}\footnotesize
\begin{tabular}{lrrrrrr}\toprule
& \multicolumn{2}{c}{Apnea-ECG} & \multicolumn{2}{c}{AFDB} & \multicolumn{2}{c}{NSL-KDD}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Score $\beta$ & Off. & R$^+$ & Off. & R$^+$ & Off. & R$^+$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# Table IX: streams
rows = []
for k in KEYS:
    first = True
    for meth in ("Static CRC-L", "Static CRC-R", "Audited-ACI-L", "Audited-ACI-R"):
        r = ON[k]["mean"][meth]
        rows.append(f"{NAMES[k] if first else ''} & {meth} & {r['risk']:.4f} & {r['dis_risk']:.4f} & {r['offload']:.3f} & "
                    f"{r['bacc']:.4f}\\\\")
        first = False
    if k != KEYS[-1]:
        rows.append("\\midrule")
w("tab_stream.tex", r"""\begin{table}[t]\centering
\caption{Cross-record (Apnea-ECG, AFDB) and train-to-test-file (NSL-KDD) streams at $\alpha=0.05$, $\varepsilon=0.05$, $\eta=0.02$; mean over 5 splits. Offload includes audits.}\label{tab:stream}
\setlength{\tabcolsep}{3pt}\footnotesize
\begin{tabular}{llrrrr}\toprule
Data & Method & Risk & Dis.\ risk & Offload & bAcc\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\\[2pt]
\parbox{\columnwidth}{\scriptsize Dis.\ risk: device--cloud disagreements left on the device.}
\end{table}
""")

# Table X: sensitivity
rows = []
for e in (0.01, 0.02, 0.05, 0.1):
    for h in (0.005, 0.02, 0.05):
        cells = " & ".join(f"{ON[k]['sensitivity'][f'{e}|{h}']['risk']:.4f} & {ON[k]['sensitivity'][f'{e}|{h}']['offload']:.3f}"
                           for k in KEYS)
        rows.append(f"{e} & {h} & {cells}\\\\")
w("tab_sens.tex", r"""\begin{table}[t]\centering
\caption{Audited-ACI-L sensitivity to audit rate $\varepsilon$ and step size $\eta$ ($\alpha=0.05$, 5 splits): stream risk and offload (audits included).}\label{tab:sens}
\setlength{\tabcolsep}{2.5pt}\footnotesize
\begin{tabular}{llrrrrrr}\toprule
& & \multicolumn{2}{c}{Apnea-ECG} & \multicolumn{2}{c}{AFDB} & \multicolumn{2}{c}{NSL-KDD}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
$\varepsilon$ & $\eta$ & Risk & Off. & Risk & Off. & Risk & Off.\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# Table XI: benchmark
names = [n for n in B["apnea"]["device"] if "RiskGate" not in n] + \
    [n for n in B["apnea"]["device"] if "RiskGate" in n]
best = {(k, f): max((n for n in names if "RiskGate" not in n), key=B[k][f].get) for k in KEYS for f in ("device", "cloud")}
rows = []
for i, n in enumerate(names):
    cells = []
    for k in KEYS:
        for f in ("device", "cloud"):
            v = f"{B[k][f][n]:.3f}"
            cells.append(f"\\textbf{{{v}}}" if best[(k, f)] == n else v)
    lab = f"{i + 1}. {n}" if "RiskGate" not in n else n
    if n.startswith("Int8"):
        rows.append("\\midrule")
    rows.append(f"{lab} & " + " & ".join(cells) + "\\\\")
w("tab_bench.tex", r"""\begin{table}[t]\centering
\caption{Balanced accuracy of 20 existing classifiers (scikit-learn implementations, re-run here) on the device and on the cloud features, record-disjoint split 0 (at most 20\,000 training and 20\,000 test samples). Best existing classifier per column in bold. The last two rows are the models RiskGate uses.}\label{tab:bench}
\setlength{\tabcolsep}{2.2pt}\scriptsize
\begin{tabular}{lrrrrrr}\toprule
& \multicolumn{2}{c}{Apnea-ECG} & \multicolumn{2}{c}{AFDB} & \multicolumn{2}{c}{NSL-KDD}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Classifier & dev. & cloud & dev. & cloud & dev. & cloud\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# Table XII: footprint
rows = []
for k in KEYS:
    f = FP[k]
    rows.append(f"{NAMES[k]} & {f['params']} & {f['dev_bytes']} & {f['nov_bytes']} & {f['cloud_kib']:.0f} & "
                f"{f['dev_us']:.1f} & {f['gate_us']:.1f} & {f['cloud_us']:.0f}\\\\")
w("tab_footprint.tex", r"""\begin{table}[t]\centering
\caption{Model size and measured single-sample latency (Python/NumPy on the 4-core cloud VM used for this study, single thread, mean of 200 calls).}\label{tab:footprint}
\setlength{\tabcolsep}{2.5pt}\footnotesize
\begin{tabular}{lrrrrrrr}\toprule
Data & Par. & Dev.B & Nov.B & Cloud KiB & Dev.\,$\mu$s & Gate\,$\mu$s & Cloud\,$\mu$s\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")
print(f"{len(V)} macros and tables written to {OUT}")
