# -*- coding: utf-8 -*-
"""Revision C: seed-level paired analysis of D_new vs A_base.

The five seeds are the unit of replication for detector sampling. For each subset we
report the five seed-wise gaps, mean +- SD (population SD, as in Table 5), a one-sample
t test on the five gaps, the exact two-sided sign test, and the per-seed McNemar p
values that show why a single paired run is not the primary evidence.

Writes revision_seed_level_tests.json.
"""
import os
import json
import numpy as np
from scipy import stats as sps
from sklearn.metrics import accuracy_score

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

y = np.load("y_spc.npy")
import pandas as pd
spc = pd.read_csv("my_dataset/test_special.csv")
sub = spc.subtype.values
WEIBO_SUB = ["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]
m_all = np.isin(sub, WEIBO_SUB)
m_real = m_all & (sub != "synthetic_irony")
m_syn = sub == "synthetic_irony"
m_ext = ~m_all
y_std = np.load("y_std.npy")

z = np.load("revision_real_subset_preds.npz")
SEEDS = [42, 7, 2024, 1, 13]


def mcnemar(yv, p1, p2):
    c1, c2 = (p1 == yv), (p2 == yv)
    n10 = int((c1 & ~c2).sum())
    n01 = int((~c1 & c2).sum())
    if n10 + n01 == 0:
        return 1.0
    chi2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return float(1 - sps.chi2.cdf(chi2, 1))


def acc(yv, p):
    return float(accuracy_score(yv, p)) * 100


MASKS = {"real": m_real, "template": m_syn, "challenging": m_all, "external": m_ext}

out = {"script": "run_revision_seed_level_tests.py", "seeds": SEEDS, "subsets": {}}
for name, mk in MASKS.items():
    gaps, pvals = [], []
    for s in SEEDS:
        pd_, pa_ = z[f"D_new_{s}"][mk], z[f"A_base_{s}"][mk]
        gaps.append(acc(y[mk], pd_) - acc(y[mk], pa_))
        pvals.append(mcnemar(y[mk], pd_, pa_))
    g = np.array(gaps)
    n_pos = int((g > 0).sum())
    sd_pop = float(g.std(ddof=0))
    sd_samp = float(g.std(ddof=1))
    t, p_t = sps.ttest_1samp(g, 0.0)
    # exact two-sided sign test
    k = max(n_pos, len(g) - n_pos)
    p_sign = min(1.0, 2 * sum(sps.binom.pmf(i, len(g), 0.5) for i in range(k, len(g) + 1)))
    try:
        w, p_w = sps.wilcoxon(g)
    except ValueError:
        w, p_w = float("nan"), 1.0
    out["subsets"][name] = {
        "n": int(mk.sum()),
        "per_seed_gap_pp": [round(float(v), 2) for v in g],
        "mean_pp": round(float(g.mean()), 3),
        "sd_pop_pp": round(sd_pop, 3),
        "sd_sample_pp": round(sd_samp, 3),
        "n_positive": n_pos,
        "t": round(float(t), 3), "df": len(g) - 1, "p_t": float(p_t),
        "p_sign_exact": float(p_sign),
        "wilcoxon_p": float(p_w),
        "per_seed_mcnemar_p": [float(round(p, 4)) for p in pvals],
        "per_seed_mcnemar_significant_0.05": int(sum(p < 0.05 for p in pvals)),
    }

# Holm across the four subsets for the t test (primary seed-level family)
names = list(out["subsets"])
ps = [out["subsets"][n]["p_t"] for n in names]
order = np.argsort(ps)
adj, prev = {}, 0.0
for rank, i in enumerate(order):
    val = min(1.0, ps[i] * (len(ps) - rank))
    prev = max(prev, val)
    adj[names[i]] = prev
for n in names:
    out["subsets"][n]["p_t_holm"] = float(adj[n])

# A_base five-seed means for the record
out["A_base_means"] = {}
for name, mk in MASKS.items():
    vals = [acc(y[mk], z[f"A_base_{s}"][mk]) for s in SEEDS]
    out["A_base_means"][name] = [round(float(np.mean(vals)), 3), round(float(np.std(vals)), 3)]

json.dump(out, open("revision_seed_level_tests.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
for n in names:
    d = out["subsets"][n]
    print(f"{n:12s} mean={d['mean_pp']:+.2f} sd={d['sd_pop_pp']:.2f} "
          f"pos={d['n_positive']}/5 t={d['t']:+.2f} p_t={d['p_t']:.4f} "
          f"holm={d['p_t_holm']:.4f} p_sign={d['p_sign_exact']:.4f} "
          f"mcnemar_ps={d['per_seed_mcnemar_p']}")
