# -*- coding: utf-8 -*-
"""Revision A: template-free (4,003 real posts) main comparison.

Protocol
--------
* Same data, feature pipeline and classifier family as immune_refined.py
  (the source of Table 5).
* Seeds {42, 7, 2024, 1, 13}.
* D_new : the detector-sampling seed changes the immune pipeline; the GBDT
  random state is fixed at 42, exactly as in the published five-seed row.
* A_base: the TF-IDF/SVD features are deterministic, so the five runs vary
  only the GBDT random state (seed 42 reproduces the published 76.82 single run).
* Subsets: real = WEIBO_SUB minus synthetic_irony (n=4,003);
  template = synthetic_irony (n=450); all = WEIBO_SUB (n=4,453);
  external = sarcasm_* (n=1,321); standard test (n=2,000).
* No number is imputed: every value below is computed from predictions of an
  actual fit in this run.

Writes revision_real_subset_results.json.
"""
import os
import json
import time
import numpy as np
from scipy import stats as sps
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, average_precision_score)

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# --- load immune_refined.py up to the experiment section -------------------
src_path = os.path.join(BASE, "immune_refined.py")
src = open(src_path, encoding="utf-8").read()
anchor = src.index("# ==================== 实验 1：融合消融 ====================")
ns = {"__name__": "_ir_export", "__file__": src_path}
exec(compile(src[:anchor], src_path, "exec"), ns)
log("immune_refined.py loaded (feature construction only)")

y_spc, y_tr, y_std = ns["y_spc"], ns["y_tr"], ns["y_std"]
spc, m_weibo = ns["spc"], ns["m_weibo"]
build_features = ns["build_features"]

sub = spc.subtype.values
m_real = m_weibo & (sub != "synthetic_irony")
m_syn = (sub == "synthetic_irony")
m_ext = ~m_weibo

SEEDS = [42, 7, 2024, 1, 13]
SD = dict(ddof=0)  # population SD, as in Table 5


def metrics(y, p, prob=None):
    d = dict(acc=float(accuracy_score(y, p)) * 100,
             bacc=float(balanced_accuracy_score(y, p)) * 100,
             mf1=float(f1_score(y, p, average="macro")) * 100,
             mcc=float(matthews_corrcoef(y, p)))
    if prob is not None:
        d["prauc"] = float(average_precision_score(y, prob))
    return d


def mcnemar(y, p1, p2):
    c1, c2 = (p1 == y), (p2 == y)
    n01, n10 = int(((~c1) & c2).sum()), int((c1 & (~c2)).sum())
    if n01 + n10 == 0:
        return dict(chi2=0.0, p=1.0, n10=n10, n01=n01)
    chi2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return dict(chi2=round(chi2, 3),
                p=round(float(1 - sps.chi2.cdf(chi2, 1)), 10),
                n10=n10, n01=n01)


def paired_boot_gap(y, p1, p2, n=5000, seed=42):
    rng = np.random.RandomState(seed)
    N = len(y)
    d = (p1 == y).astype(np.int8) - (p2 == y).astype(np.int8)
    gaps = np.empty(n)
    for i in range(n):
        idx = rng.randint(0, N, N)
        gaps[i] = d[idx].mean() * 100
    return [round(float(np.percentile(gaps, 2.5)), 2),
            round(float(np.percentile(gaps, 97.5)), 2)]


def mean_sd(vals):
    v = np.array(vals, dtype=float)
    return round(float(v.mean()), 4), round(float(v.std(**SD)), 4)


runs = {"D_new": [], "A_base": []}
preds = {"D_new": {}, "A_base": {}}
for s in SEEDS:
    log(f"features for seed {s} ...")
    feats, _ = build_features({}, seed=s)

    clf_d = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=42)
    clf_d.fit(feats["D_new"][0], y_tr)
    p_spc = clf_d.predict(feats["D_new"][2])
    prob_spc = clf_d.predict_proba(feats["D_new"][2])[:, 1]
    preds["D_new"][s] = p_spc

    clf_a = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=s)
    clf_a.fit(feats["A_base"][0], y_tr)
    pa_spc = clf_a.predict(feats["A_base"][2])
    proba_spc = clf_a.predict_proba(feats["A_base"][2])[:, 1]
    preds["A_base"][s] = pa_spc

    row = {"seed": s}
    for arm, clf, p_, pr_ in (("D_new", clf_d, p_spc, prob_spc),
                              ("A_base", clf_a, pa_spc, proba_spc)):
        row[arm] = {
            "std": metrics(y_std, clf.predict(feats[arm][1])),
            "spc": metrics(y_spc, p_, pr_),
            "all": metrics(y_spc[m_weibo], p_[m_weibo], pr_[m_weibo]),
            "real": metrics(y_spc[m_real], p_[m_real], pr_[m_real]),
            "template": {"acc": float(accuracy_score(y_spc[m_syn], p_[m_syn])) * 100,
                         "n": int(m_syn.sum())},
            "ext": metrics(y_spc[m_ext], p_[m_ext]),
        }
    runs["D_new"].append(row["D_new"])
    runs["A_base"].append(row["A_base"])
    log(f"  seed {s}: D_new real={row['D_new']['real']['acc']:.2f} all={row['D_new']['all']['acc']:.2f} "
        f"tmpl={row['D_new']['template']['acc']:.2f} | A_base real={row['A_base']['real']['acc']:.2f} "
        f"all={row['A_base']['all']['acc']:.2f} tmpl={row['A_base']['template']['acc']:.2f}")

summary = {}
for arm in ("D_new", "A_base"):
    summary[arm] = {}
    for subset in ("spc", "all", "real"):
        summary[arm][subset] = {}
        for k in ("acc", "bacc", "mf1", "mcc", "prauc"):
            summary[arm][subset][k] = mean_sd([r[subset][k] for r in runs[arm]])
    summary[arm]["template"] = {"acc": mean_sd([r["template"]["acc"] for r in runs[arm]])}
    summary[arm]["ext"] = {k: mean_sd([r["ext"][k] for r in runs[arm]])
                           for k in ("acc", "bacc")}

gap = {"per_seed": {}}
for s, rd, ra in zip(SEEDS, runs["D_new"], runs["A_base"]):
    gap["per_seed"][s] = {
        "real": round(rd["real"]["acc"] - ra["real"]["acc"], 2),
        "all": round(rd["all"]["acc"] - ra["all"]["acc"], 2),
        "template": round(rd["template"]["acc"] - ra["template"]["acc"], 2),
    }
gap["real_mean"], gap["real_sd"] = mean_sd([v["real"] for v in gap["per_seed"].values()])
gap["all_mean"], gap["all_sd"] = mean_sd([v["all"] for v in gap["per_seed"].values()])
gap["template_mean"], gap["template_sd"] = mean_sd([v["template"] for v in gap["per_seed"].values()])

# exact count decomposition at seed 42
pD, pA = preds["D_new"][42], preds["A_base"][42]
cD = {"real": int((pD[m_real] == y_spc[m_real]).sum()),
      "syn": int((pD[m_syn] == y_spc[m_syn]).sum())}
cA = {"real": int((pA[m_real] == y_spc[m_real]).sum()),
      "syn": int((pA[m_syn] == y_spc[m_syn]).sum())}
n_real, n_syn, n_all = int(m_real.sum()), int(m_syn.sum()), int(m_weibo.sum())
decomp = {
    "n_real": n_real, "n_template": n_syn, "n_all": n_all,
    "correct_D": cD, "correct_A": cA,
    "gap_pp_total": round((cD["real"] + cD["syn"] - cA["real"] - cA["syn"]) / n_all * 100, 2),
    "gap_pp_from_real": round((cD["real"] - cA["real"]) / n_all * 100, 2),
    "gap_pp_from_template": round((cD["syn"] - cA["syn"]) / n_all * 100, 2),
    "correct_gap_real": cD["real"] - cA["real"],
    "correct_gap_template": cD["syn"] - cA["syn"],
}

mcn = {}
for tag, mask in (("all", m_weibo), ("real", m_real), ("template", m_syn)):
    mcn[tag] = mcnemar(y_spc[mask], pD[mask], pA[mask])
mcn["real_boot_gap_ci"] = paired_boot_gap(y_spc[m_real], pD[m_real], pA[m_real])

out = {
    "script": "run_revision_real_subset.py",
    "protocol": {
        "source": "immune_refined.py feature pipeline; GBDT(300 iters, lr 0.1)",
        "seeds": SEEDS,
        "D_new": "detector-sampling seed varied; GBDT random_state fixed at 42",
        "A_base": "deterministic features; GBDT random_state varied",
        "sd": "population (ddof=0), as in Table 5",
        "real_definition": "WEIBO_SUB minus synthetic_irony",
    },
    "runs": runs,
    "summary": summary,
    "gap": gap,
    "decomposition_seed42": decomp,
    "mcnemar_seed42": mcn,
}
path = os.path.join(BASE, "revision_real_subset_results.json")
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
np.savez_compressed(os.path.join(BASE, "revision_real_subset_preds.npz"),
                    **{f"{arm}_{s}": preds[arm][s] for arm in preds for s in SEEDS})
log(f"written {path}")
