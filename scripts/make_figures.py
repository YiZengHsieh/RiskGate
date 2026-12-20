"""Generate every data figure of the paper from results/*.json. Usage: python make_figures.py OUT_DIR"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _common import load  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "legend.fontsize": 5.5, "axes.labelsize": 7,
                     "lines.linewidth": 1.0, "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.25})
KEYS = ["apnea", "afdb", "nslkdd"]
NAMES = {"apnea": "Apnea-ECG", "afdb": "AFDB", "nslkdd": "NSL-KDD"}
M = {k: load(f"main_{k}.json") for k in KEYS}
ALPHAS = [float(a) for a in M["apnea"]["summary"]]
SIX = ["RiskGate-L", "Combined-plugin", "Hoeffding-LTT", "MaxProb-0.9", "L2D-CRC", "RiskGate-C"]
COL = {"RiskGate-L": "C0", "Combined-plugin": "C1", "Hoeffding-LTT": "C2", "MaxProb-0.9": "C3", "L2D-CRC": "C4",
       "RiskGate-C": "C5", "Platt-1-alpha": "C6", "Random-matched": "C7", "Top-20%": "C8"}
MRK = {"RiskGate-L": "o", "Combined-plugin": "s", "Hoeffding-LTT": "^", "MaxProb-0.9": "v", "L2D-CRC": "D",
       "RiskGate-C": "P", "Platt-1-alpha": "X", "Random-matched": "*", "Top-20%": "h"}


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


# Fig. 1: risk vs offload at alpha = 0.05
fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.9))
for ax, k in zip(axs, KEYS):
    s = M[k]["summary"]["0.05"]
    for p in COL:
        ax.scatter(s[p]["offload"], s[p]["risk"], c=COL[p], marker=MRK[p], s=22, label=p, zorder=3)
    ax.axhline(0.05, ls="--", c="k", lw=0.8)
    ax.set_xlabel("offload rate")
    ax.set_ylabel("uncaught-error risk")
    ax.set_title(NAMES[k])
axs[2].legend(loc="upper right", ncol=2)
save(fig, "fig_overview.pdf")

# Fig. 4: risk and offload vs alpha
fig, axs = plt.subplots(3, 2, figsize=(3.5, 4.6))
for r, k in enumerate(KEYS):
    S = M[k]["summary"]
    for p in SIX:
        axs[r, 0].plot(ALPHAS, [S[str(a)][p]["risk"] for a in ALPHAS], marker=MRK[p], ms=2.5, c=COL[p], label=p)
        axs[r, 1].plot(ALPHAS, [S[str(a)][p]["offload"] for a in ALPHAS], marker=MRK[p], ms=2.5, c=COL[p], label=p)
    axs[r, 0].plot([0, 0.2], [0, 0.2], "k--", lw=0.7, label="target $\\alpha$")
    axs[r, 0].set_ylabel("risk (test)")
    axs[r, 1].set_ylabel("offload rate")
    axs[r, 0].set_title(f"{NAMES[k]}: risk vs. target")
    axs[r, 1].set_title(f"{NAMES[k]}: uplink vs. target")
for a in axs[-1]:
    a.set_xlabel("target risk $\\alpha$")
axs[0, 0].legend(ncol=1, loc="upper left")
save(fig, "fig_alpha.pdf")

# Fig. 5: per-trial risk spread + beta ablation
fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.9))
for ax, k in zip(axs.ravel()[:3], KEYS):
    pt = M[k]["per_trial"]
    bins = np.linspace(min(min(v) for v in pt.values()), max(max(v) for v in pt.values()), 25)
    for p, v in pt.items():
        ax.hist(v, bins=bins, alpha=0.55, color=COL[p], label=p)
    ax.axvline(0.05, ls="--", c="k", lw=0.8)
    ax.set_title(f"{NAMES[k]}: {M[k]['n_splits']}x20 trials")
    ax.set_xlabel("risk per trial ($\\alpha$=0.05)")
    ax.set_ylabel("trials")
axs[0, 0].legend()
ax = axs[1, 1]
bl = ["0", "0.25", "0.5", "1", "2", "inf"]
for k in KEYS:
    ax.plot(range(len(bl)), [M[k]["ablation"][b]["offload"] for b in bl], marker="o", ms=3, label=NAMES[k])
ax.set_xticks(range(len(bl)), ["0", ".25", ".5", "1", "2", "$\\infty$"])
ax.set_xlabel("novelty weight $\\beta$")
ax.set_ylabel("offload at $\\alpha$=0.05")
ax.legend()
save(fig, "fig_trials.pdf")


def energy_panel(ax, k):
    S = M[k]["summary"]
    base = S["0.05"]["Always-cloud"]["e_ble"]
    for p in SIX[:5]:
        ax.plot(ALPHAS, [S[str(a)][p]["e_ble"] / base for a in ALPHAS], marker=MRK[p], ms=2.5, c=COL[p], label=p)
    ax.set_xlabel("target risk $\\alpha$")
    ax.set_ylabel("energy / always-cloud")
    ax.set_title(f"{NAMES[k]}: modelled BLE energy")
    ax.legend()


# Fig. 6: calibration size
NC = load("ncal.json")
fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.9))
for ax, k in zip(axs.ravel()[:3], KEYS):
    ns = [int(n) for n in NC[k]]
    for r, c in zip(("CRC", "Plug-in", "Hoeffding"), ("C0", "C1", "C2")):
        m = np.array([NC[k][str(n)][r]["risk"] for n in ns])
        ci = np.array([NC[k][str(n)][r]["risk_ci"] for n in ns])
        ax.errorbar(ns, m, yerr=ci, marker="o", ms=2.5, c=c, label=r, capsize=1.5)
    ax.axhline(0.05, ls="--", c="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("calibration size $n$")
    ax.set_ylabel("mean test risk")
    ax.set_title(f"{NAMES[k]}: finite-sample validity")
axs[0, 0].legend()
energy_panel(axs[1, 1], "afdb")
save(fig, "fig_ncal.pdf")

# Fig. 7: accuracy-uplink sweep
fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.9))
lab = {"uncertainty": "uncertainty ($\\beta$=0)", "riskgate": "RiskGate ($\\beta$=0.5)", "novelty": "novelty only",
       "l2d": "L2D error prob."}
for ax, k in zip(axs.ravel()[:3], KEYS):
    for name, pts in M[k]["sweep"].items():
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], label=lab[name])
    ax.set_xlabel("offload rate")
    ax.set_ylabel("cascade bal. acc.")
    ax.set_title(f"{NAMES[k]}: accuracy vs. uplink")
axs[0, 0].legend()
energy_panel(axs[1, 1], "apnea")
save(fig, "fig_sweep.pdf")

# Fig. 8: streams
ON = load("online.json")
fig, axs = plt.subplots(3, 2, figsize=(3.5, 4.6))
for r, k in enumerate(KEYS):
    cur = ON[k]["curves"]
    for m, c in zip(["Static CRC-L", "Static CRC-R", "Audited-ACI-L", "Audited-ACI-R"], ["C3", "C1", "C0", "C2"]):
        y = cur[m]["risk"]
        axs[r, 0].plot(np.arange(len(y)) * 50, y, c=c, label=m)
    for m, c in zip(["Audited-ACI-L", "Audited-ACI-R", "Static CRC-L"], ["C0", "C2", "C3"]):
        y = cur[m]["tau"]
        axs[r, 1].plot(np.arange(len(y)) * 50, y, c=c, label=m)
    axs[r, 0].axhline(0.05, ls="--", c="k", lw=0.8)
    axs[r, 0].set_ylim(0, min(0.35, max(axs[r, 0].get_ylim()[1], 0.1)))
    axs[r, 0].set_ylabel("running risk")
    axs[r, 1].set_ylabel("threshold $\\tau_t$")
    axs[r, 0].set_title(f"{NAMES[k]}: stream, $\\alpha$=0.05")
    axs[r, 1].set_title(f"{NAMES[k]}: adapted threshold")
for a in axs[-1]:
    a.set_xlabel("stream position (samples)")
axs[0, 0].legend()
axs[0, 1].legend()
save(fig, "fig_stream.pdf")

# Fig. 9: classifier benchmark (cloud features)
B = load("benchmark.json")
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.9))
for ax, k in zip(axs, KEYS):
    d = B[k]["cloud"]
    names = sorted(d, key=d.get)
    cols = ["C1" if "RiskGate" in n else "C0" for n in names]
    ax.barh(range(len(names)), [d[n] for n in names], color=cols)
    ax.set_yticks(range(len(names)), names, fontsize=5)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("balanced accuracy")
    ax.set_title(NAMES[k])
save(fig, "fig_bench.pdf")

# Fig. 10: audit-rate sensitivity + NSL-KDD energy
fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.9))
eps = [0.01, 0.02, 0.05, 0.1]
for k in KEYS:
    sv = ON[k]["sensitivity"]
    axs[0].plot(eps, [sv[f"{e}|0.02"]["risk"] for e in eps], marker="o", ms=3, label=NAMES[k])
    axs[1].plot(eps, [sv[f"{e}|0.02"]["offload"] for e in eps], marker="o", ms=3, label=NAMES[k])
axs[0].axhline(0.05, ls="--", c="k", lw=0.8)
for a, yl in zip(axs[:2], ("stream risk", "offload (incl. audits)")):
    a.set_xscale("log")
    a.set_xlabel("audit rate $\\varepsilon$ ($\\eta$=0.02)")
    a.set_ylabel(yl)
    a.legend()
energy_panel(axs[2], "nslkdd")
save(fig, "fig_sens.pdf")
print("figures written to", OUT)
