# -*- coding: utf-8 -*-
"""
M4：12 个保留免疫特征的留一消融。

协议
----
- 固定 build_pipeline(mi_top_k=12, gate_in_product=True) 选出的 12 个特征；
- 每次只删一个特征（保留其余 11 个 + 300 维 SVD 基础特征），重训同一学习器；
- 对照：full（12 个全保留）与 base（删掉全部 12 个，只留 300 维 SVD）；
- 学习器：HistGradientBoostingClassifier（主模型）与 LinearSVC（线性 SVM）；
- 种子：42/7/2024/123/999；
- 评估块：标准测试集（2,000）与去模板微博块（4,003，subtype != synthetic_irony）；
- 统计：5 个种子的均值/SD、相对 full 的 Δ、配对 t 检验、seed 42 的 McNemar 精确检验。

输出：m4_feature_ablation.json
"""
import os
import sys
import json
import time
import warnings

import numpy as np
from scipy import stats as sps
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
from immune_pipeline import load_data, build_pipeline

SEEDS = (42, 7, 2024, 123, 999)
SUB_W = ["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]

# 17 维免疫特征的原始列名（build_v2_features 的顺序）
FEAT_NAMES = {
    0: "mu_P", 1: "var_P", 2: "gamma_P", 3: "kappa_P",
    4: "mu_N", 5: "var_N", 6: "gamma_N", 7: "kappa_N",
    8: "dominance", 9: "conflict", 10: "escape", 11: "gate",
    12: "gated_escape",
    13: "aff_P_min", 14: "aff_P_mean", 15: "aff_N_min", 16: "aff_N_mean",
}


def met(y, p):
    return dict(
        n=int(len(y)),
        acc=round(float(accuracy_score(y, p)) * 100, 2),
        bacc=round(float(balanced_accuracy_score(y, p)) * 100, 2),
        mf1=round(float(f1_score(y, p, average="macro")) * 100, 2),
    )


def mcnamar_exact(p1, p2, y):
    c1, c2 = (p1 == y), (p2 == y)
    n10 = int((c1 & ~c2).sum())
    n01 = int((~c1 & c2).sum())
    if n10 + n01 == 0:
        return dict(only_first=n10, only_second=n01, disc=0, p=1.0)
    p = float(sps.binomtest(n10, n10 + n01, 0.5).pvalue)
    return dict(only_first=n10, only_second=n01, disc=n10 + n01, p=p)


def make_clf(learner, seed):
    if learner == "GBDT":
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, random_state=seed
        )
    if learner == "SVM":
        return LinearSVC(C=1.0, max_iter=5000, random_state=seed, dual="auto")
    raise ValueError(learner)


t00 = time.time()
train, std, spc = load_data(BASE)
y_tr = train.label.values
y_std = std.label.values
y_spc = spc.label.values

m_w = spc.subtype.isin(SUB_W).values
m_np = (m_w & (spc.subtype != "synthetic_irony").values)

FE, meta = build_pipeline(train, std, spc, mi_top_k=12, gate_in_product=True)
A_tr, A_std, A_spc = FE["C_v2"]
sel = list(meta["mi_top_indices"])
svd_dim = int(meta["svd_dim"])
n_cols = A_tr.shape[1]
assert n_cols == svd_dim + len(sel), (n_cols, svd_dim, len(sel))

blocks = {
    "std": (A_std, y_std),
    "notpl": (A_spc[m_np], y_spc[m_np]),
}

# 条件：full / base（删全部 12 个）/ minus_<name>（删第 pos 个保留特征）
conditions = [("full", None), ("base", "all")]
for pos, idx in enumerate(sel):
    conditions.append(("minus_" + FEAT_NAMES[int(idx)], pos))

print("selected indices:", sel, flush=True)
print("selected names:", [FEAT_NAMES[int(i)] for i in sel], flush=True)
print("conditions:", [c for c, _ in conditions], flush=True)

# 预生成每个条件的列索引
col_keep = {}
for cond, drop in conditions:
    if drop is None:
        col_keep[cond] = np.arange(n_cols)
    elif drop == "all":
        col_keep[cond] = np.arange(svd_dim)
    else:
        col_keep[cond] = np.delete(np.arange(n_cols), svd_dim + int(drop))

raw = {}
preds42 = {}
for learner in ("GBDT", "SVM"):
    raw[learner] = {}
    for cond, _ in conditions:
        raw[learner][cond] = {b: {} for b in blocks}
    for seed in SEEDS:
        for cond, _ in conditions:
            keep = col_keep[cond]
            clf = make_clf(learner, seed)
            t0 = time.time()
            clf.fit(A_tr[:, keep], y_tr)
            fit_s = time.time() - t0
            for block, (X, y) in blocks.items():
                p = clf.predict(X[:, keep])
                raw[learner][cond][block][str(seed)] = met(y, p)
                if seed == 42:
                    preds42[(learner, cond, block)] = p
            print(
                f"[{learner}] {cond} seed={seed} "
                f"std={raw[learner][cond]['std'][str(seed)]['acc']} "
                f"notpl={raw[learner][cond]['notpl'][str(seed)]['acc']} "
                f"{fit_s:.1f}s",
                flush=True,
            )

summary = {}
deltas = {}
for learner in ("GBDT", "SVM"):
    summary[learner] = {}
    deltas[learner] = {}
    for cond, _ in conditions:
        summary[learner][cond] = {}
        deltas[learner][cond] = {}
        for block in blocks:
            vals = np.array([raw[learner][cond][block][str(s)]["acc"] for s in SEEDS])
            baccs = np.array([raw[learner][cond][block][str(s)]["bacc"] for s in SEEDS])
            mf1s = np.array([raw[learner][cond][block][str(s)]["mf1"] for s in SEEDS])
            summary[learner][cond][block] = dict(
                acc_mean=round(float(vals.mean()), 2),
                acc_sd=round(float(vals.std(ddof=1)), 3),
                bacc_mean=round(float(baccs.mean()), 2),
                bacc_sd=round(float(baccs.std(ddof=1)), 3),
                mf1_mean=round(float(mf1s.mean()), 2),
                mf1_sd=round(float(mf1s.std(ddof=1)), 3),
                vals=[round(float(v), 2) for v in vals],
            )

    for cond, _ in conditions:
        for block in blocks:
            full_vals = np.array([raw[learner]["full"][block][str(s)]["acc"] for s in SEEDS])
            vals = np.array([raw[learner][cond][block][str(s)]["acc"] for s in SEEDS])
            diffs = np.round(vals - full_vals, 2)
            if np.all(diffs == 0):
                t_p = 1.0
            else:
                t_p = float(sps.ttest_rel(vals, full_vals).pvalue)
            mc = mcnamar_exact(
                preds42[(learner, "full", block)], preds42[(learner, cond, block)],
                blocks[block][1],
            ) if cond != "full" else dict(only_first=0, only_second=0, disc=0, p=1.0)
            deltas[learner][cond][block] = dict(
                delta_mean=round(float(np.mean(diffs)), 2),
                delta_sd=round(float(np.std(diffs, ddof=1)), 3),
                diffs=[round(float(v), 2) for v in diffs],
                t_p=t_p,
                mcnemar_seed42=mc,
            )

out = dict(
    dataset=dict(train=int(len(train)), std=int(len(std)), weibo=int(m_w.sum()),
                 weibo_notpl=int(m_np.sum())),
    seeds=list(SEEDS),
    svd_dim=svd_dim,
    selected_indices=sel,
    selected_names=[FEAT_NAMES[int(i)] for i in sel],
    conditions=[c for c, _ in conditions],
    learners=["GBDT", "SVM"],
    blocks=["std", "notpl"],
    summary=summary,
    deltas=deltas,
    note=("MI selection is held fixed at the reported 12 features; each condition "
          "removes one retained feature (or all 12 for base) and retrains the same learner. "
          "Deltas are percentage points relative to the full 12-feature model."),
    elapsed_s=round(time.time() - t00, 1),
)

with open(os.path.join(HERE, "m4_feature_ablation.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print("\nSUMMARY")
for learner in ("GBDT", "SVM"):
    print(f"[{learner}] full notpl={summary[learner]['full']['notpl']['acc_mean']} "
          f"std={summary[learner]['full']['std']['acc_mean']} | "
          f"base notpl={summary[learner]['base']['notpl']['acc_mean']} "
          f"std={summary[learner]['base']['std']['acc_mean']}", flush=True)
    for cond, _ in conditions:
        if cond.startswith("minus_"):
            print(f"  {cond}: notpl Δ={deltas[learner][cond]['notpl']['delta_mean']:+.2f} "
                  f"(p={deltas[learner][cond]['notpl']['t_p']:.3f}), "
                  f"std Δ={deltas[learner][cond]['std']['delta_mean']:+.2f}", flush=True)
print(f"SAVED m4_feature_ablation.json  {time.time()-t00:.1f}s")
