# -*- coding: utf-8 -*-
"""
M4 对照：逃逸通道用 e_X 还是 e_X·g_X（耐受门是否带来增量）
- 同一管线、同一数据、同一 GBDT 超参，仅切换 build_v2_features 的 gate_in_product
- 5 个分类器种子（42/7/2024/123/999），与 seeds.py 口径一致
- 评估：标准测试集(2000) 与 去模板微博(4003)
- 配对检验：每个种子的 McNemar 精确检验（seed 42 为主），5 种子准确率的配对 t 检验
输出：m4_gate_contrast.json
"""
import os
import sys
import json
import time
import warnings

import numpy as np
from scipy import stats as sps
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
from immune_pipeline import load_data, build_pipeline

SEEDS = (42, 7, 2024, 123, 999)
t00 = time.time()

train, std, spc = load_data(BASE)
y_tr, y_std, y_spc = train.label.values, std.label.values, spc.label.values
SUB_W = ["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]
m_w = spc.subtype.isin(SUB_W).values
m_np = m_w & (spc.subtype != "synthetic_irony").values


def mcnamar_exact(p1, p2, y):
    c1, c2 = (p1 == y), (p2 == y)
    n10 = int((c1 & ~c2).sum())   # 只对1、2错
    n01 = int((~c1 & c2).sum())   # 只对2、1错
    if n10 + n01 == 0:
        return dict(only_first=n10, only_second=n01, disc=0, p=1.0)
    p = float(sps.binomtest(n10, n10 + n01, 0.5).pvalue)
    return dict(only_first=n10, only_second=n01, disc=n10 + n01, p=p)


def met(y, p):
    return dict(n=int(len(y)), acc=round(accuracy_score(y, p) * 100, 2),
                bacc=round(balanced_accuracy_score(y, p) * 100, 2),
                mf1=round(f1_score(y, p, average="macro") * 100, 2),
                correct=int((p == y).sum()))


runs = {}
meta_info = {}
preds_np = {}
for tag, gate_flag in (("gated_escape", True), ("escape_only", False)):
    FE, meta = build_pipeline(train, std, spc, mi_top_k=12, gate_in_product=gate_flag)
    A_tr, A_std, A_spc = FE["C_v2"]
    sel = list(meta["mi_top_indices"])
    meta_info[tag] = dict(mi_indices=sel,
                          mi_scores=[round(float(x), 4) for x in meta["mi_scores"]],
                          esc_selected=10 in sel, gate_selected=11 in sel,
                          esc_tol_selected=12 in sel,
                          affinity_selected=sorted(set(sel) & {13, 14, 15, 16}))
    per_seed = {}
    for s in SEEDS:
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=s)
        t0 = time.time()
        clf.fit(A_tr, y_tr)
        fit_s = time.time() - t0
        p_std = clf.predict(A_std)
        p_spc = clf.predict(A_spc)
        per_seed[str(s)] = dict(std=met(y_std, p_std), notpl=met(y_spc[m_np], p_spc[m_np]),
                                fit_s=round(fit_s, 2))
        preds_np[(tag, s, "spc")] = p_spc
        preds_np[(tag, s, "std")] = p_std
        print(f"[{tag}] seed={s} std={per_seed[str(s)]['std']['acc']} "
              f"notpl={per_seed[str(s)]['notpl']['acc']} {fit_s:.1f}s", flush=True)
    for block in ("std", "notpl"):
        vals = [per_seed[str(s)][block]["acc"] for s in SEEDS]
        runs.setdefault(tag, {})[block] = dict(mean=round(float(np.mean(vals)), 2),
                                               sd=round(float(np.std(vals, ddof=1)), 3),
                                               vals=[round(v, 2) for v in vals])
    runs[tag]["per_seed"] = per_seed

# 配对比较：去模板微博（主）与标准测试
paired = {}
for block, mask, ytrue, part in (("notpl", m_np, y_spc[m_np], "spc"),
                                 ("std", np.ones(len(y_std), bool), y_std, "std")):
    a = np.array([runs["gated_escape"]["per_seed"][str(s)][block]["acc"] for s in SEEDS])
    b = np.array([runs["escape_only"]["per_seed"][str(s)][block]["acc"] for s in SEEDS])
    diffs = np.round(a - b, 2)
    t = sps.ttest_rel(a, b)
    w = sps.wilcoxon(a, b) if np.any(diffs != 0) else None
    mc = mcnamar_exact(preds_np[("gated_escape", 42, part)][mask],
                       preds_np[("escape_only", 42, part)][mask], ytrue)
    mc_each = {str(s): mcnamar_exact(preds_np[("gated_escape", s, part)][mask],
                                     preds_np[("escape_only", s, part)][mask], ytrue) for s in SEEDS}
    paired[block] = dict(gated_mean=float(np.mean(a)), escape_mean=float(np.mean(b)),
                         diff_mean=round(float(np.mean(diffs)), 2),
                         diff_sd=round(float(np.std(diffs, ddof=1)), 3),
                         diffs=diffs.tolist(),
                         t_stat=round(float(t.statistic), 3), t_p=float(t.pvalue),
                         wilcoxon_p=(float(w.pvalue) if w is not None else 1.0),
                         mcnemar_seed42=mc,
                         mcnemar_per_seed=mc_each)

out = dict(dataset=dict(train=int(len(train)), std=int(len(std)), weibo=int(m_w.sum()),
                        weibo_notpl=int(m_np.sum())),
           seeds=list(SEEDS),
           pipeline=meta_info, runs=runs, paired=paired,
           device="CPU (sklearn HistGradientBoostingClassifier)",
           note="same pipeline/data/GBDT as seeds.py; only gate_in_product differs",
           elapsed_s=round(time.time() - t00, 1))
with open(os.path.join(HERE, "m4_gate_contrast.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\nSUMMARY", json.dumps(dict(runs={k: {b: runs[k][b] for b in ('std', 'notpl')} for k in runs},
                                   paired=paired, pipeline=meta_info),
                              ensure_ascii=False, indent=1))
print(f"\nSAVED m4_gate_contrast.json  {time.time()-t00:.1f}s")
