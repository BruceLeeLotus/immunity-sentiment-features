# -*- coding: utf-8 -*-
"""Revision A (GBDT rows): five-seed means for the feature-block rows of Table 5.

Rows covered here
-----------------
* C_v2            deterministic features -> the five runs vary the GBDT state
* C_v2+D_new      detector seed varied, GBDT fixed at 42 (same protocol as ours)
* D_new_only      detector seed varied, GBDT fixed at 42

D_new and A_base five-seed values already exist in revision_real_subset_results.json
and are re-read there (not recomputed) so the table has one source per row.

Writes revision_multiseed_gbdt.json and revision_multiseed_gbdt_preds.npz.
"""
import os
import json
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef)

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


src_path = os.path.join(BASE, "immune_refined.py")
src = open(src_path, encoding="utf-8").read()
anchor = src.index("# ==================== 实验 1：融合消融 ====================")
ns = {"__name__": "_ir_export", "__file__": src_path}
exec(compile(src[:anchor], src_path, "exec"), ns)
log("immune_refined.py loaded")

y_spc, y_tr, y_std = ns["y_spc"], ns["y_tr"], ns["y_std"]
spc, m_weibo = ns["spc"], ns["m_weibo"]
build_features = ns["build_features"]

SEEDS = [42, 7, 2024, 1, 13]
SD = dict(ddof=0)


def metrics(y, p):
    return dict(acc=float(accuracy_score(y, p)) * 100,
                bacc=float(balanced_accuracy_score(y, p)) * 100,
                mf1=float(f1_score(y, p, average="macro")) * 100,
                mcc=float(matthews_corrcoef(y, p)))


def mean_sd(vals):
    v = np.array(vals, dtype=float)
    return round(float(v.mean()), 4), round(float(v.std(**SD)), 4)


# arm -> (feature key, how the seed is used)
ARMS = {
    "C_v2": ("C_v2", "gbdt"),
    "C_v2+D_new": ("C_v2+D_new", "detector"),
    "D_new_only": ("D_new_only", "detector"),
}

rows = {a: [] for a in ARMS}
preds = {a: {} for a in ARMS}
for s in SEEDS:
    log(f"features for seed {s} ...")
    feats, _ = build_features({}, seed=s)
    for arm, (fk, mode) in ARMS.items():
        Xa, Xb, Xc = feats[fk]
        gstate = s if mode == "gbdt" else 42
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                             random_state=gstate)
        clf.fit(Xa, y_tr)
        p_std, p_spc = clf.predict(Xb), clf.predict(Xc)
        preds[arm][s] = p_spc
        r = {"seed": s, "gbdt_state": gstate,
             "std": metrics(y_std, p_std),
             "spc": metrics(y_spc, p_spc),
             "weibo": metrics(y_spc[m_weibo], p_spc[m_weibo]),
             "ext": metrics(y_spc[~m_weibo], p_spc[~m_weibo])}
        rows[arm].append(r)
        log(f"  {arm} seed {s}: weibo={r['weibo']['acc']:.2f} std={r['std']['acc']:.2f}")

summary = {}
for arm in ARMS:
    summary[arm] = {}
    for sub in ("std", "spc", "weibo", "ext"):
        summary[arm][sub] = {k: mean_sd([r[sub][k] for r in rows[arm]])
                             for k in ("acc", "bacc", "mf1", "mcc")}

# fold in the already-computed D_new / A_base five-seed values so one file holds
# every non-encoder row
prev = json.load(open(os.path.join(BASE, "revision_real_subset_results.json"), encoding="utf-8"))
for arm in ("D_new", "A_base"):
    summary[arm] = {
        "std": {k: mean_sd([r["std"][k] for r in prev["runs"][arm]])
                for k in ("acc", "bacc", "mf1", "mcc")},
        "weibo": {k: list(prev["summary"][arm]["all"][k])
                  for k in ("acc", "bacc", "mf1", "mcc")},
    }

out = {
    "script": "run_revision_multiseed_gbdt.py",
    "protocol": {
        "seeds": SEEDS,
        "C_v2": "deterministic features; GBDT random_state varied",
        "C_v2+D_new / D_new_only": "detector-sampling seed varied; GBDT random_state fixed at 42",
        "sd": "population (ddof=0)",
        "source_for_D_new_A_base": "revision_real_subset_results.json (same seeds)",
    },
    "rows": rows,
    "summary": summary,
}
json.dump(out, open(os.path.join(BASE, "revision_multiseed_gbdt.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
np.savez_compressed(os.path.join(BASE, "revision_multiseed_gbdt_preds.npz"),
                    **{f"{a}_{s}": preds[a][s] for a in preds for s in SEEDS})
log("written revision_multiseed_gbdt.json")
for arm in ("C_v2", "C_v2+D_new", "D_new_only", "D_new", "A_base"):
    d = summary[arm]
    print(arm, "weibo acc %.2f±%.2f" % tuple(d["weibo"]["acc"]),
          "std acc %.2f±%.2f" % tuple(d["std"]["acc"]))

