# -*- coding: utf-8 -*-
"""多随机种子稳定性（答复 Major 7 的'至少五次运行报告均值与离散度'）"""
import os, json, sys, warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE); sys.path.insert(0, BASE)
from immune_pipeline import load_data, build_pipeline

train, std, spc = load_data(BASE)
y_tr, y_std = train.label.values, std.label.values
y_spc = spc.label.values
m_w = spc.subtype.isin(["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]).values
m_np = m_w & (spc.subtype != "synthetic_irony").values
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values
FE, meta = build_pipeline(train, std, spc, mi_top_k=12)

rows = {}
for fn in ("A_base", "C_v2"):
    for cn in ("GBDT", "SVM"):
        accs = {"std": [], "notpl": [], "ext": []}
        for s in (42, 7, 2024, 123, 999):
            clf = (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=s)
                   if cn == "GBDT" else LinearSVC(C=1.0, max_iter=5000, random_state=s, dual="auto"))
            a, b, c = FE[fn]
            clf.fit(a, y_tr)
            ps, pp = clf.predict(b), clf.predict(c)
            accs["std"].append(accuracy_score(y_std, ps) * 100)
            accs["notpl"].append(accuracy_score(y_spc[m_np], pp[m_np]) * 100)
            accs["ext"].append(accuracy_score(y_spc[m_ext], pp[m_ext]) * 100)
        rows[f"{fn}+{cn}"] = {k: dict(mean=round(float(np.mean(v)), 2), sd=round(float(np.std(v, ddof=1)), 3),
                                      vals=[round(x, 2) for x in v]) for k, v in accs.items()}
        print(f"{fn}+{cn}", rows[f"{fn}+{cn}"], flush=True)

json.dump(rows, open(os.path.join(BASE, "返修_20261125", "seeds.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
