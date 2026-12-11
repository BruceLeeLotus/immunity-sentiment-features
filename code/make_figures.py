# -*- coding: utf-8 -*-
"""返修稿图件（数据全部来自 返修_20261125/*.json 的实测结果）"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(os.path.dirname(HERE), "..", "论文1_老算法_IPM", "02_返修_20261125", "figures"))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
C = dict(blue="#2E5E8E", orange="#C2762A", grey="#7A7A7A", red="#A83232",
         green="#2F6B4F", light="#B9C6D4")

def tidy(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)

# ---------------- Fig 2: main comparison ----------------
methods = ["Base\n(TF-IDF+SVD)", "Immunity\n(evaluated)", "Constant\n(negative)", "BERT-base"]
with_t = [76.82, 83.85, 85.09, 77.81]
no_t = [85.19, 84.59, 83.41, 82.09]
fig, ax = plt.subplots(figsize=(3.4, 2.35))
x = np.arange(len(methods)); w = 0.36
b1 = ax.bar(x - w/2, with_t, w, color=C["light"], edgecolor=C["blue"], lw=0.7, label="Full subset ($n$=4,453)")
b2 = ax.bar(x + w/2, no_t, w, color=C["blue"], edgecolor="black", lw=0.4, label="Templates removed ($n$=4,003)")
for b in list(b1) + list(b2):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.4, f"{b.get_height():.2f}",
            ha="center", va="bottom", fontsize=7.0)
ax.set_ylim(70, 92); ax.set_ylabel("Accuracy (%)"); ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=7.5)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.4)
tidy(ax)
fig.savefig(os.path.join(OUT, "fig_main.pdf")); plt.close(fig)

# ---------------- Fig 3: emoticon audit ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
names = ["Bracketed-token\nonly (LR)", "Base +\nbracketed tokens", "Immunity +\nbracketed tokens", "BERT-base"]
vals = [98.20, 97.55, 97.70, 93.85]
cols = [C["green"], C["light"], C["blue"], C["orange"]]
bars = ax.bar(np.arange(4), vals, 0.6, color=cols, edgecolor="black", lw=0.4)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.4, f"{b.get_height():.2f}", ha="center", fontsize=7.4)
ax.set_ylim(85, 101); ax.set_ylabel("Standard-test accuracy (%)"); ax.set_xticks(np.arange(4))
ax.set_xticklabels(names, fontsize=7.2); ax.set_title("(a) With bracketed tokens", fontsize=9)
tidy(ax)
ax = axes[1]
x = np.arange(2); w = 0.34
kept = [97.55, 97.70]; removed = [70.30, 70.65]
ax.bar(x-w/2, kept, w, color=C["light"], edgecolor=C["blue"], lw=0.7, label="Kept")
ax.bar(x+w/2, removed, w, color=C["red"], edgecolor="black", lw=0.4, label="Removed")
for xi, (a, b) in zip(x, zip(kept, removed)):
    ax.text(xi-w/2, a+0.8, f"{a:.1f}", ha="center", fontsize=7.4)
    ax.text(xi+w/2, b+0.8, f"{b:.1f}", ha="center", fontsize=7.4)
ax.set_ylim(60, 103); ax.set_ylabel("Standard-test accuracy (%)")
ax.set_xticks(x); ax.set_xticklabels(["Base", "Immunity"], fontsize=8)
ax.set_title("(b) Bracketed tokens stripped", fontsize=9); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.6)
tidy(ax)
fig.savefig(os.path.join(OUT, "fig_emoticon.pdf")); plt.close(fig)

# ---------------- Fig 4: escape diagnostics ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), gridspec_kw={"width_ratios": [1, 1]})
ax = axes[0]
n = [2, 3, 4, 5, 6, 7]; kap = [2.0, 1.5, 1.145, 0.942, 0.916, 0.919]
ax.plot(n, kap, marker="o", ms=3.6, lw=0.9, color=C["blue"], mfc="white", mew=0.8)
ax.set_xlabel("Number of positive-region terms present ($|\\mathcal{P}_X|$)")
ax.set_ylabel("Mean $|\\kappa_p|$")
ax.set_ylim(0.7, 2.2); ax.set_xlim(1.6, 7.4)
ax.set_title("(a) Kurtosis is a function of term count", fontsize=9)
tidy(ax)
ax = axes[1]
lab = ["Escape\nscore", "$|\\mathcal{P}_X|$", "$|\\mathcal{N}_X|$"]
auc = [0.5475, 0.6913, 0.6841]
bars = ax.bar(np.arange(3), auc, 0.55, color=[C["red"], C["blue"], C["green"]], edgecolor="black", lw=0.4)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.008, f"{b.get_height():.3f}", ha="center", fontsize=7.4)
ax.axhline(0.5, color="0.4", lw=0.6, ls=(0, (2, 2)))
ax.set_ylim(0.45, 0.75); ax.set_ylabel("AUC (irony vs. ordinary negatives)")
ax.set_xticks(np.arange(3)); ax.set_xticklabels(lab, fontsize=7.6)
ax.set_title("(b) Discrimination of single cues", fontsize=9)
tidy(ax)
fig.savefig(os.path.join(OUT, "fig_escape_diag.pdf")); plt.close(fig)

# ---------------- Fig 5: subtype accuracy ----------------
subs = ["irony", "pos\\_surface", "synthetic\\_irony", "netslang", "netslang\\_pos", "irony\\_pos",
        "sarcasm\\_neg", "sarcasm\\_pos"]
cnt = [1868, 1200, 450, 271, 164, 500, 887, 434]
base = [93.47, 63.42, 2.44, 95.57, 96.95, 97.00, 1.01, 87.56]
imm = [92.72, 62.58, 77.33, 96.68, 95.73, 96.80, 93.69, 5.30]
bert = [84.64, 71.50, 39.78, 91.88, 87.20, 91.00, 42.84, 18.66]
fig, ax = plt.subplots(figsize=(3.5, 3.2))
y = np.arange(len(subs)); h = 0.26
ax.barh(y+h, base, h, color=C["light"], edgecolor=C["blue"], lw=0.6, label="Base")
ax.barh(y, imm, h, color=C["blue"], edgecolor="black", lw=0.4, label="Immunity")
ax.barh(y-h, bert, h, color=C["orange"], edgecolor="black", lw=0.4, label="BERT")
ax.set_yticks(y)
ax.set_yticklabels([f"{s.replace(chr(92)+'_','_')} ({c:,})" for s, c in zip(subs, cnt)], fontsize=7.2)
ax.invert_yaxis(); ax.set_xlim(0, 105); ax.set_xlabel("Accuracy (%)")
ax.grid(axis="x", color="0.9", lw=0.5); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.4)
fig.savefig(os.path.join(OUT, "fig_subtype.pdf")); plt.close(fig)

# ---------------- Fig 6: confusion ----------------
fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.1))
cells = [
    (axes[0, 0], [[2777, 1012], [20, 644]], "(a) Base, with templates"),
    (axes[0, 1], [[3093, 696], [23, 641]], "(b) Immunity, with templates"),
    (axes[1, 0], [[2766, 573], [20, 644]], "(c) Base, templates removed"),
    (axes[1, 1], [[2745, 594], [23, 641]], "(d) Immunity, templates removed"),
]
for ax, m, t in cells:
    M = np.array(m)
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=3600)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{M[i,j]}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 1800 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred. neg", "pred. pos"], fontsize=7.4)
    ax.set_yticklabels(["true neg", "true pos"], fontsize=7.4)
    ax.set_title(t, fontsize=8.4); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_confusion.pdf")); plt.close(fig)

# ---------------- Fig 1: architecture (evaluated pipeline) ----------------
fig, ax = plt.subplots(figsize=(7.0, 2.5))
ax.set_xlim(0, 10); ax.set_ylim(0, 3.85); ax.axis("off")

def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(x+w/2, y+h-0.22, title, ha="center", va="top", fontsize=8.2, fontweight="bold")
    ax.text(x+w/2, y+h-0.52, body, ha="center", va="top", fontsize=7.2, linespacing=1.45)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.7, color="0.35", shrinkA=1, shrinkB=1))

box(0.1, 1.0, 1.5, 1.9, "Input", "Chinese post\ncharacter n-gram\nTF-IDF ($V$=20k)", "#F4F1EA", "0.45")
box(2.0, 2.0, 1.7, 1.2, "Base features", "truncated SVD\n300 dimensions", "#E7EDF4", C["blue"])
box(2.0, 0.3, 1.7, 1.45, "Polarity regions", "$\\mathcal{P}$, $\\mathcal{N}$ from\npolarity LR\n(156 / 202 terms)", "#EAF0E8", C["green"])
box(4.2, 0.3, 1.9, 1.45, "Region statistics", "8 moments\n$\\delta$, $\\phi$, esc, esc$^{\\star}$", "#EAF0E8", C["green"])
box(6.55, 0.55, 1.55, 2.6, "MI ranking", "top 12 of 17\nimmunity\nfeatures", "#F6EFE6", C["orange"])
box(8.5, 1.25, 1.4, 1.35, "GBDT", "binary\nprediction", "#F2ECEC", C["red"])
arrow(1.6, 2.25, 2.0, 2.5); arrow(1.6, 1.6, 2.0, 1.1)
arrow(3.7, 2.5, 6.55, 2.3); arrow(3.7, 1.0, 4.2, 1.0)
arrow(6.1, 1.0, 6.55, 1.3); arrow(8.1, 1.85, 8.5, 1.9)
ax.text(5.0, 3.55, "memory affinities and tolerance gate are not selected by MI and do not enter the model",
        ha="center", fontsize=6.9, color="0.4", style="italic")
fig.savefig(os.path.join(OUT, "fig_arch.pdf")); plt.close(fig)
print("figures written to", OUT)
