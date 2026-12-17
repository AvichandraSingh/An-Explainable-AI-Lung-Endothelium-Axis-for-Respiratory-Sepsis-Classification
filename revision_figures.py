"""Figures and descriptive tables added or redrawn in revision.

Usage: python revision_figures.py Sepsis_BioMarker.csv
Writes Figure_2_BarChart.png, Figure_3_Scatter.png, Figure_5_Mortality.png, Figure_6_Boxplot.png, Figure_7_RecordOrder.png
and prints the mortality table, the test-set metric intervals and the AUC intervals.
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
raw = pd.read_csv(sys.argv[1])
raw["g"] = np.where(raw.res_infection == 1, 1, np.where((raw.gu_infection == 1) | (raw.abdominal_infection == 1), 0, -1))
d = raw[raw.g != -1].copy(); d["record"] = d.index + 1
C = {1: "#1F5FA8", 0: "#C8562B"}; MK = {1: "o", 0: "^"}; NM = {1: f"RTI (n = {(d.g==1).sum()})", 0: f"Non-RTI (n = {(d.g==0).sum()})"}
LBL = {"angiopoetin2": "Angiopoietin-2", "eselectin": "E-Selectin", "pselectin": "P-Selectin", "icam1": "ICAM-1", "vcam1": "VCAM-1"}
rng = np.random.default_rng(0)

def wilson(k, n, z=1.959964):
    p = k/n; den = 1+z*z/n; c = (p+z*z/(2*n))/den; h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0, c-h), min(1, c+h)
def hanley(A, n1, n0):
    q1, q2 = A/(2-A), 2*A*A/(1+A); se = np.sqrt((A*(1-A)+(n1-1)*(q1-A*A)+(n0-1)*(q2-A*A))/(n1*n0)); return A-1.96*se, A+1.96*se
def logy(ax, lo, hi, ticks):
    ax.set_yscale("log"); ax.set_ylim(lo, hi); ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
def save(fig, name): fig.savefig(name); plt.close(fig)

# --- tables
T = {}
print("Mortality by tertile: deaths/patients, %, 95% Wilson interval")
for m in LBL:
    t = pd.qcut(d[m], 3, labels=["Low", "Medium", "High"])
    for l in ["Low", "Medium", "High"]:
        for g in (1, 0):
            s = d[(t == l) & (d.g == g)].death_binary; k, n = int(s.sum()), len(s); T[m, l, g] = (k, n, *wilson(k, n))
        print(f"  {LBL[m]:15s}{l:7s}", *[f"{T[m,l,g][0]}/{T[m,l,g][1]} {100*T[m,l,g][0]/T[m,l,g][1]:.1f} [{100*T[m,l,g][2]:.1f}, {100*T[m,l,g][3]:.1f}]" for g in (1, 0)], sep="   ")
print("EndoNet test-set metrics (counts from the saved notebook run)")
for n_, k, N in [("Sensitivity", 57, 61), ("Specificity", 10, 19), ("PPV", 57, 66), ("NPV", 10, 14), ("Accuracy", 67, 80)]:
    print(f"  {n_:12s}{k/N:.3f}", [round(x, 3) for x in wilson(k, N)])
print("Test-set AUC, Hanley-McNeil 95% CI")
for n_, A in [("Ang-2", .5595), ("LR", .8223), ("RF", .8287), ("XGB", .8171), ("EndoNet", .8473)]: print(f"  {n_:8s}{A:.3f}", [round(x, 2) for x in hanley(A, 61, 19)])

# --- Figure_2: medians and interquartile ranges
fig, ax = plt.subplots(figsize=(5, 3))
for i, m in enumerate(LBL):
    for g, o in ((1, -.14), (0, .14)):
        q = np.percentile(d.loc[d.g == g, m], [25, 50, 75])
        ax.errorbar(i+o, q[1], yerr=[[q[1]-q[0]], [q[2]-q[1]]], fmt=MK[g], color=C[g], ms=6, lw=1.6, label=NM[g] if i == 0 else None)
logy(ax, .1, 1500, [.1, 1, 10, 100, 1000]); ax.set_xticks(range(5), LBL.values()); ax.set_xlim(-.5, 4.5)
ax.set_ylabel("Concentration (ng/mL),\nmedian and IQR"); ax.legend(loc="upper left", ncol=2); save(fig, "Figure_2_BarChart.png")

# --- Figure_3: Ang-2 against respiratory SOFA
fig, ax = plt.subplots(figsize=(5, 3.2))
for g in (1, 0):
    s = d[d.g == g]; ax.scatter(s.sofa_res+(-.13 if g else .13)+rng.uniform(-.1, .1, len(s)), s.angiopoetin2, s=11, marker=MK[g], color=C[g], alpha=.55, lw=0, label=NM[g])
ax.axhspan(100, 5000, color="#888", alpha=.13, lw=0); ax.text(4.45, 3000, "Records 271\u2013345", ha="right", va="center", fontsize=8)
logy(ax, .0004, 5000, [.001, .01, .1, 1, 10, 100, 1000]); ax.set_xlim(-.5, 4.5); ax.set_xticks(range(5))
ax.set_xlabel("Respiratory SOFA sub-score"); ax.set_ylabel("Angiopoietin-2 (ng/mL as recorded)"); ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), ncol=2); save(fig, "Figure_3_Scatter.png")

# --- Figure_5: mortality by Ang-2 tertile
fig, ax = plt.subplots(figsize=(5, 3))
for g, o in ((1, -.12), (0, .12)):
    for i, l in enumerate(["Low", "Medium", "High"]):
        k, n, lo, hi = T["angiopoetin2", l, g]; p = k/n
        ax.errorbar(i+o, 100*p, yerr=[[100*(p-lo)], [100*(hi-p)]], fmt=MK[g], color=C[g], ms=6, lw=1.6, label=NM[g] if i == 0 else None)
        ax.text(i+o+(-.06 if g else .06), 100*p, f"{k}/{n}", ha="right" if g else "left", va="center", fontsize=8)
ax.set_xticks(range(3), ["Low", "Medium", "High"]); ax.set_xlim(-.5, 2.5); ax.set_ylim(-1, 30)
ax.set_xlabel("Angiopoietin-2 tertile"); ax.set_ylabel("Mortality (%), 95% CI"); ax.legend(loc="upper center", ncol=2); save(fig, "Figure_5_Mortality.png")

# --- Figure_6: distribution of the selectins
fig, ax = plt.subplots(figsize=(5, 3.2))
for i, m in enumerate(["eselectin", "pselectin"]):
    for g, o in ((1, -.2), (0, .2)):
        v = d.loc[d.g == g, m].values; ax.scatter(i+o+rng.uniform(-.1, .1, len(v)), v, s=7, marker=MK[g], color=C[g], alpha=.35, lw=0)
        ax.boxplot([v], positions=[i+o], widths=.3, showfliers=False, medianprops=dict(color="k", lw=2))
        if i == 0: ax.scatter([], [], marker=MK[g], color=C[g], s=20, label=NM[g])
logy(ax, .6, 1500, [1, 10, 100, 1000]); ax.set_xticks([0, 1], ["E-Selectin", "P-Selectin"]); ax.set_xlim(-.5, 1.5)
ax.set_ylabel("Concentration (ng/mL)"); ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), ncol=2); save(fig, "Figure_6_Boxplot.png")

# --- Figure_7: concentration against record number
fig, axs = plt.subplots(3, 1, figsize=(5, 5.6), sharex=True)
for ax, m, L, lim, tk in zip(axs, ["eselectin", "icam1", "angiopoetin2"], "abc", [(.5, 1500), (1, 2500), (.0004, 6000)], [[1, 10, 100, 1000]]*2+[[.001, .1, 10, 1000]]):
    for g in (1, 0):
        s = d[d.g == g]; ax.scatter(s.record, s[m], s=9, marker=MK[g], color=C[g], alpha=.6, lw=0, label=NM[g])
    ax.axvline(160.5, color="k", ls=":", lw=1); ax.axvspan(270.5, 345.5, color="#888", alpha=.15, lw=0); logy(ax, *lim, tk)
    ax.set_ylabel(LBL[m]+"\n(ng/mL)"); ax.text(-.17, 1.02, L, transform=ax.transAxes, fontweight="bold", fontsize=11)
axs[0].legend(loc="upper center", bbox_to_anchor=(.5, 1.25), ncol=2); axs[2].set_xlabel("Record number in the source file"); axs[2].set_xlim(-8, 563); fig.align_ylabels(); save(fig, "Figure_7_RecordOrder.png")
