# -*- coding: utf-8 -*-
"""补齐线性 SVM 在外域块的预测方向，统一 Table 6 口径。"""
import os, sys, json, time
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
from immune_pipeline import load_data, build_pipeline, SEED

train, std, spc = load_data(BASE)
FEATS, _ = build_pipeline(train, std, spc, mi_top_k=12)
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values
m_w = spc.subtype.isin(["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]).values
y = spc.label.values
out = {}
for name, key in [("base_svm", "A_base"), ("immune_svm", "C_v2")]:
    Xtr, Xstd, Xspc = FEATS[key]
    clf = LinearSVC(C=1.0, random_state=SEED, max_iter=5000).fit(Xtr, train.label.values)
    ps, pe = clf.predict(Xstd), clf.predict(Xspc)
    out[name] = dict(std=round(accuracy_score(std.label.values, ps) * 100, 2),
                     ext_acc=round(accuracy_score(y[m_ext], pe[m_ext]) * 100, 2),
                     ext_bacc=round(balanced_accuracy_score(y[m_ext], pe[m_ext]) * 100, 2),
                     ext_mf1=round(f1_score(y[m_ext], pe[m_ext], average="macro") * 100, 2),
                     ext_predpos=int((pe[m_ext] == 1).sum()),
                     weibo_acc=round(accuracy_score(y[m_w], pe[m_w]) * 100, 2))
json.dump(out, open(os.path.join(HERE, "svm_ext.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
