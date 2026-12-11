# -*- coding: utf-8 -*-
"""Revision B: paired tests on the external irony subset (n=1,321).

Per-item predictions already exist for every baseline because run_strong_baselines.py
saves predictions for the whole 5,774-item special set, of which the external subset
is a mask. Nothing is re-run here; the script verifies that each mask reproduces the
accuracy stored in the run's JSON, then runs paired McNemar + bootstrap.

Writes revision_external_tests.json.
"""
import os
import json
import numpy as np
from scipy import stats as sps

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

y = np.load("y_spc.npy")
import pandas as pd
spc = pd.read_csv("my_dataset/test_special.csv")
m_ext = (~spc.subtype.isin(["irony", "pos_surface", "irony_pos", "synthetic_irony",
                            "netslang", "netslang_pos"])).values

z = np.load("revision_real_subset_preds.npz")
zg = np.load("revision_multiseed_gbdt_preds.npz")

BASE_ROWS = {
    "BERT-base-64": ("baseline_BERTbase_pred_spc.npy", "baseline_BERTbase_results.json"),
    "MacBERT-64": ("baseline_MacBERT_pred_spc.npy", "baseline_MacBERT_results.json"),
    "RoBERTa-64": ("baseline_RoBERTawwm_pred_spc.npy", "baseline_RoBERTawwm_results.json"),
    "ERNIE-64": ("baseline_ERNIE30_pred_spc.npy", "baseline_ERNIE30_results.json"),
    "MacBERT-128": ("baseline_MacBERT_L128_pred_spc.npy", "baseline_MacBERT_L128_results.json"),
    "RoBERTa-128": ("baseline_RoBERTawwm_L128_pred_spc.npy", "baseline_RoBERTawwm_L128_results.json"),
    "ERNIE-128": ("baseline_ERNIE30_L128_pred_spc.npy", "baseline_ERNIE30_L128_results.json"),
    "LLM-zero": ("baseline_LLMzeroshot_pred_spc.npy", "baseline_LLMzeroshot_results.json"),
    "LLM-few": ("baseline_LLMfewshot_pred_spc.npy", "baseline_LLMfewshot_results.json"),
    "OneClassSVM": ("baseline_OneClassSVM_pred_spc.npy", "baseline_OneClassSVM_results.json"),
}


def acc(p):
    return float((p == y)[m_ext].mean()) * 100


def mcnemar(yv, p1, p2):
    c1, c2 = (p1 == yv), (p2 == yv)
    n10 = int((c1 & ~c2).sum())
    n01 = int((~c1 & c2).sum())
    if n10 + n01 == 0:
        return dict(chi2=0.0, p=1.0, n10=n10, n01=n01)
    chi2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return dict(chi2=round(chi2, 3), p=float(1 - sps.chi2.cdf(chi2, 1)),
                n10=n10, n01=n01)


def boot_gap(yv, p1, p2, n=10000, seed=42):
    rng = np.random.RandomState(seed)
    d = (p1 == yv).astype(np.int8) - (p2 == yv).astype(np.int8)
    N = len(d)
    gaps = np.empty(n)
    for i in range(n):
        gaps[i] = d[rng.randint(0, N, N)].mean() * 100
    return [round(float(np.percentile(gaps, 2.5)), 2),
            round(float(np.percentile(gaps, 97.5)), 2)]


def cluster_boot_gap(yv, p1, p2, texts, n=10000, seed=42):
    """Resample exact-duplicate text clusters, keep both arms paired."""
    rng = np.random.RandomState(seed)
    texts = np.asarray(texts)
    _, inv = np.unique(texts, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    d = ((p1 == yv).astype(np.int8) - (p2 == yv).astype(np.int8))[order]
    cl = inv[order]
    bounds = np.searchsorted(cl, np.arange(cl.max() + 2))
    starts, ends = bounds[:-1], bounds[1:]
    gaps = np.empty(n)
    K = len(starts)
    for i in range(n):
        pick = rng.randint(0, K, K)
        s = 0.0
        c = 0
        for k in pick:
            s += d[starts[k]:ends[k]].sum()
            c += ends[k] - starts[k]
        gaps[i] = s / max(c, 1) * 100
    return [round(float(np.percentile(gaps, 2.5)), 2),
            round(float(np.percentile(gaps, 97.5)), 2)]


ours_full = z["D_new_42"]
yv = y[m_ext]
ours = ours_full[m_ext]  # align to the external mask
OURS_ACC = float((ours == yv).mean()) * 100

def stored_ext_acc(jf):
    d = json.load(open(jf, encoding="utf-8"))
    if "ext" in d:
        return d["ext"]["acc"]
    e = d["tuned"]["ext"]  # one-class SVM stores default/tuned blocks
    return e["acc"] if isinstance(e, dict) else e


rows = {}
for name, (pf, jf) in BASE_ROWS.items():
    p = np.load(pf)
    stored = stored_ext_acc(jf)
    rows[name] = {"acc": round(acc(p), 2), "stored_ext_acc": stored,
                  "mask_reproduces": abs(acc(p) - stored) < 1e-6}

# single-run GBDT rows, seed 42
for name, key in (("C_v2", "C_v2_42"), ("C_v2+D_new", "C_v2+D_new_42"),
                  ("D_new_only", "D_new_only_42")):
    p = zg[key]
    rows[name] = {"acc": round(acc(p), 2), "stored_ext_acc": None,
                  "mask_reproduces": None}

print("external acc:", {k: v["acc"] for k, v in rows.items()}, flush=True)

# paired comparisons against ours, same items
tests = {}
for name, (pf, jf) in BASE_ROWS.items():
    p = np.load(pf)
    tests[name] = {
        "delta_pp": round(OURS_ACC - acc(p), 2),
        "mcnemar": mcnemar(yv, ours, p[m_ext]),
        "boot_ci": boot_gap(yv, ours, p[m_ext]),
        "cluster_ci": cluster_boot_gap(yv, ours, p[m_ext], spc.text.values[m_ext]),
    }
for name, key in (("C_v2", "C_v2_42"), ("C_v2+D_new", "C_v2+D_new_42"),
                  ("D_new_only", "D_new_only_42")):
    p = zg[key]
    tests[name] = {
        "delta_pp": round(OURS_ACC - acc(p), 2),
        "mcnemar": mcnemar(yv, ours, p[m_ext]),
        "boot_ci": boot_gap(yv, ours, p[m_ext]),
        "cluster_ci": cluster_boot_gap(yv, ours, p[m_ext], spc.text.values[m_ext]),
    }

# Holm across every external comparison performed here
names = list(tests)
ps = np.array([tests[n]["mcnemar"]["p"] for n in names])
order = np.argsort(ps)
m = len(ps)
adj = np.empty(m)
prev = 0.0
for rank, i in enumerate(order):
    val = min(1.0, ps[i] * (m - rank))
    prev = max(prev, val)
    adj[i] = prev
for n, a in zip(names, adj):
    tests[n]["p_holm"] = float(a)

# external cluster structure
uniq = len(set(spc.text.values[m_ext]))
out = {
    "script": "run_revision_external_tests.py",
    "n_external": int(m_ext.sum()),
    "unique_texts_external": uniq,
    "ours_seed42_acc": round(OURS_ACC, 2),
    "baseline_rows": rows,
    "paired": tests,
    "holm_family_size": m,
    "note": ("All per-item arrays come from the same 5,774-item special file, so the "
             "external mask is item-paired across arms. Ours = D_new seed 42. "
             "Bootstrap resamples items; the cluster bootstrap resamples exact-duplicate "
             "texts. Holm is applied across all comparisons in this domain."),
}
json.dump(out, open("revision_external_tests.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
for n in names:
    t = tests[n]
    print(f"{n:14s} d={t['delta_pp']:+6.2f} p={t['mcnemar']['p']:.3g} "
          f"holm={t['p_holm']:.3g} CI={t['boot_ci']} clCI={t['cluster_ci']} "
          f"n10={t['mcnemar']['n10']} n01={t['mcnemar']['n01']}", flush=True)



