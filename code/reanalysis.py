# -*- coding: utf-8 -*-
"""
返修复算脚本（对应审稿意见 Major 1/3/4/5/6 与 Minor 若干）
- 从固定数据集重跑主实验，保存逐条预测，得到可核查的计数表
- 输出：模板句去除前后的指标、混淆计数、逐子类计数、常数分类器、
        McNemar（含/不含模板句）、逃逸分数量化诊断、成本测量
不修改任何既有数据文件。
"""
import os, json, time, warnings
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from scipy import sparse

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
from immune_pipeline import (SEED, load_data, build_pipeline, v1_features,
                             build_tfidf_svd, learn_polarity_regions,
                             polarity_moments, build_memory, build_v2_features)

warnings.filterwarnings("ignore")
OUT = os.path.join(BASE, "返修_20261125")
os.makedirs(OUT, exist_ok=True)
t00 = time.time()

train, std, spc = load_data(BASE)
y_tr, y_std, y_spc = train.label.values, std.label.values, spc.label.values
SUB_W = ["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]
m_w = spc.subtype.isin(SUB_W).values
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values
m_tpl = (spc.subtype == "synthetic_irony").values
m_w_notpl = m_w & ~m_tpl

FEATS, meta = build_pipeline(train, std, spc, mi_top_k=12)
F_tr, F_std, F_spc = meta["pipeline"]["F_tr"], meta["pipeline"]["F_std"], meta["pipeline"]["F_spc"]
V1_tr, V1_std, V1_spc = v1_features(F_tr), v1_features(F_std), v1_features(F_spc)
FEATS["B_v1"] = (V1_tr, V1_std, V1_spc)

def make_clf(name):
    if name == "LR":
        return LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
    if name == "SVM":
        return LinearSVC(C=1.0, max_iter=5000, random_state=SEED, dual="auto")
    return HistGradientBoostingClassifier(max_iter=300, max_depth=None, learning_rate=0.1, random_state=SEED)

def met(y, p):
    return dict(n=int(len(y)), acc=round(accuracy_score(y, p) * 100, 2),
                bacc=round(balanced_accuracy_score(y, p) * 100, 2),
                mf1=round(f1_score(y, p, average="macro") * 100, 2),
                correct=int((p == y).sum()))

res, preds, times = {}, {}, {}
for fname, (A, B, C) in FEATS.items():
    for cname in ("LR", "SVM", "GBDT"):
        clf = make_clf(cname)
        t0 = time.time(); clf.fit(A, y_tr); fit_t = time.time() - t0
        t1 = time.time(); p_spc = clf.predict(C); p_std = clf.predict(B); inf_t = time.time() - t1
        key = f"{fname}+{cname}"; preds[key] = p_spc; times[key] = dict(fit=round(fit_t, 2), infer=round(inf_t, 3))
        res[key] = dict(std=met(y_std, p_std), spc=met(y_spc, p_spc),
                        weibo=met(y_spc[m_w], p_spc[m_w]),
                        weibo_notpl=met(y_spc[m_w_notpl], p_spc[m_w_notpl]),
                        ext=met(y_spc[m_ext], p_spc[m_ext]),
                        per_sub={s: met(y_spc[(spc.subtype == s).values], p_spc[(spc.subtype == s).values])
                                 for s in spc.subtype.unique()})
        print(key, res[key]["weibo"], res[key]["weibo_notpl"], res[key]["ext"], flush=True)

def mcnemar(p1, p2, y):
    c1, c2 = (p1 == y), (p2 == y)
    n10 = int((c1 & ~c2).sum()); n01 = int((~c1 & c2).sum())
    if n10 + n01 == 0:
        return dict(chi2=0.0, p=1.0, only_first=n10, only_second=n01, disc=n10 + n01)
    chi2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return dict(chi2=round(chi2, 3), p=float(1 - sps.chi2.cdf(chi2, 1)), only_first=n10, only_second=n01,
                disc=n10 + n01)

def mcnemar_cluster(p1, p2, y, clusters):
    """以簇为单位汇总不一致计数（模板句 18 句式作为 18 个簇）"""
    c1, c2 = (p1 == y), (p2 == y)
    d = pd.DataFrame({"c1": c1, "c2": c2, "g": clusters})
    g = d.groupby("g")[["c1", "c2"]].sum()
    n10 = int((g.c1 - g.c2).clip(lower=0).sum()); n01 = int((g.c2 - g.c1).clip(lower=0).sum())
    ng = int(len(g))
    if n10 + n01 == 0:
        return dict(chi2=0.0, p=1.0, clusters=ng, only_first=n10, only_second=n01)
    chi2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return dict(chi2=round(chi2, 3), p=float(1 - sps.chi2.cdf(chi2, 1)), clusters=ng,
                only_first=n10, only_second=n01)

# 模板句的 18 个句式簇：从文本反推不可靠，改为按 subtype 内并列序号不可得，
# 因此用"记录级" 450 条作为 18 个等量簇（每 25 条一簇，脚本生成顺序即句式顺序）
tpl_idx = np.where(m_tpl)[0]
cluster_id = np.full(len(spc), -1)
for i, idx in enumerate(tpl_idx):
    cluster_id[idx] = i // 25

stats_out = {}
stats_out["mcnemar_weibo_with_tpl"] = mcnemar(preds["C_v2+GBDT"][m_w], preds["A_base+GBDT"][m_w], y_spc[m_w])
stats_out["mcnemar_weibo_without_tpl"] = mcnemar(preds["C_v2+GBDT"][m_w_notpl], preds["A_base+GBDT"][m_w_notpl], y_spc[m_w_notpl])
stats_out["mcnemar_weibo_cluster_tpl"] = mcnemar_cluster(preds["C_v2+GBDT"][m_w], preds["A_base+GBDT"][m_w],
                                                         y_spc[m_w], cluster_id[m_w])
stats_out["mcnemar_svm_without_tpl"] = mcnemar(preds["C_v2+SVM"][m_w_notpl], preds["A_base+SVM"][m_w_notpl], y_spc[m_w_notpl])

# 常数分类器
const = {}
for nm, m in [("weibo", m_w), ("weibo_notpl", m_w_notpl), ("ext", m_ext), ("all", np.ones(len(spc), bool))]:
    const[nm] = met(y_spc[m], np.zeros(len(y_spc[m]), dtype=int))

# 混淆计数
conf = {}
for k in ("A_base+GBDT", "C_v2+GBDT", "A_base+SVM", "C_v2+SVM"):
    tn, fp, fn, tp = confusion_matrix(y_spc[m_w], preds[k][m_w], labels=[0, 1]).ravel()
    tn2, fp2, fn2, tp2 = confusion_matrix(y_spc[m_w_notpl], preds[k][m_w_notpl], labels=[0, 1]).ravel()
    conf[k] = dict(with_tpl=dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp)),
                   without_tpl=dict(TN=int(tn2), FP=int(fp2), FN=int(fn2), TP=int(tp2)))

# ---------------- 逃逸分数与极区计数诊断 ----------------
pipe = meta["pipeline"]; polar = meta["polar"]
pos_cols, neg_cols = polar["pos_cols"], polar["neg_cols"]
def counts(X):
    Xp = X[:, pos_cols].tocsr(); Xn = X[:, neg_cols].tocsr()
    return np.diff(Xp.indptr), np.diff(Xn.indptr)
cP_spc, cN_spc = counts(pipe["Xspc_raw"])
cP_std, cN_std = counts(pipe["Xstd_raw"])
M_spc, M_std = meta["M_spc"], meta["M_std"]
esc_spc = np.minimum(M_spc[:, 0], M_spc[:, 4]) * (1 + np.abs(M_spc[:, 3]) + np.abs(M_spc[:, 7]))
esc_std = np.minimum(M_std[:, 0], M_std[:, 4]) * (1 + np.abs(M_std[:, 3]) + np.abs(M_std[:, 7]))

g_irony = spc.subtype.isin(["irony", "synthetic_irony", "sarcasm_neg"]).values & (y_spc == 0)
g_ordneg = (y_std == 0); g_ordpos = (y_std == 1)
diag = dict(
    n_pos_terms=int((cP_spc > 0).sum()), n_neg_terms=int((cN_spc > 0).sum()),
    esc_zero_share_spc=round(float((esc_spc == 0).mean()) * 100, 2),
    esc_zero_share_std=round(float((esc_std == 0).mean()) * 100, 2),
    esc_zero_reason_both=round(float(((cP_spc == 0) & (cN_spc == 0)).mean()) * 100, 2),
    esc_zero_reason_pos_only=round(float(((cP_spc == 0) & (cN_spc > 0)).mean()) * 100, 2),
    esc_zero_reason_neg_only=round(float(((cN_spc == 0) & (cP_spc > 0)).mean()) * 100, 2),
    count_pos_pct={str(k): round(float((cP_spc == k).mean()) * 100, 2) for k in range(0, 8)},
    count_neg_pct={str(k): round(float((cN_spc == k).mean()) * 100, 2) for k in range(0, 8)},
)
# 峰度随极区词数的取值
kap_by_n = {}
for k in range(0, 8):
    m = (cP_spc == k)
    kap_by_n[str(k)] = dict(share=round(float(m.mean()) * 100, 2),
                            mean_abs_kappa=round(float(np.abs(M_spc[m, 3]).mean()), 3) if m.any() else None)
diag["pos_kurtosis_by_count"] = kap_by_n

def auc(score_pos, score_neg):
    y = np.r_[np.ones(len(score_pos)), np.zeros(len(score_neg))]
    s = np.r_[score_pos, score_neg]
    return round(float(roc_auc_score(y, s)), 4)

# 只保留非模板微博帖，避免模板句主导
m_irony_real = (spc.subtype == "irony").values        # 1,868 条规则构建
diag["auc_esc_irony_vs_ordneg"] = auc(esc_spc[m_irony_real], esc_std[g_ordneg])
diag["auc_esc_irony_vs_ordpos"] = auc(esc_spc[m_irony_real], esc_std[g_ordpos])
diag["auc_cntpos_irony_vs_ordneg"] = auc(cP_spc[m_irony_real].astype(float), cP_std[g_ordneg].astype(float))
diag["auc_cntneg_irony_vs_ordneg"] = auc(cN_spc[m_irony_real].astype(float), cN_std[g_ordneg].astype(float))
diag["auc_esc_sarcasm_vs_ordneg"] = auc(esc_spc[(spc.subtype == "sarcasm_neg").values], esc_std[g_ordneg])

# “计数特征”替代矩特征的对照：只用 [|P_X|, |N_X|, |P_X|-|N_X|, min, ratio]
def count_feats(cP, cN):
    return np.column_stack([cP, cN, cP - cN, np.minimum(cP, cN), cP / (cP + cN + 1e-9)])
CF_tr = count_feats(*counts(pipe["Xtr_raw"]))
CF_std = count_feats(*counts(pipe["Xstd_raw"]))
CF_spc = count_feats(cP_spc, cN_spc)
S_tr = meta["scaler"].transform(F_tr); S_std = meta["scaler"].transform(F_std); S_spc = meta["scaler"].transform(F_spc)
isc = StandardScaler().fit(CF_tr)
for nm, (a, b, c) in [("counts", (isc.transform(CF_tr), isc.transform(CF_std), isc.transform(CF_spc)))]:
    for cn in ("GBDT", "SVM"):
        clf = make_clf(cn); clf.fit(np.column_stack([S_tr, a]), y_tr)
        p = clf.predict(np.column_stack([S_spc, c])); ps = clf.predict(np.column_stack([S_std, b]))
        res[f"D_{nm}+{cn}"] = dict(std=met(y_std, ps), spc=met(y_spc, p), weibo=met(y_spc[m_w], p[m_w]),
                                   weibo_notpl=met(y_spc[m_w_notpl], p[m_w_notpl]),
                                   ext=met(y_spc[m_ext], p[m_ext]))
        print("D_counts", cn, res[f"D_{nm}+{cn}"]["weibo_notpl"])

out = dict(
    dataset=dict(train=len(train), std=len(std), spc=len(spc), weibo=int(m_w.sum()),
                 weibo_notpl=int(m_w_notpl.sum()), ext=int(m_ext.sum()),
                 subtype=spc.subtype.value_counts().to_dict(),
                 label_spc=spc.label.value_counts().to_dict()),
    mi=dict(indices=meta["mi_top_indices"], scores=[round(x, 4) for x in meta["mi_scores"]],
            immune_dim=meta["immune_dim"], selected=meta["mi_selected_dim"]),
    results=res, constant=const, confusion=conf, mcnemar=stats_out,
    escape_diag=diag, timing=times,
    note="重跑于固定 my_dataset；随机种子 42；sklearn HistGradientBoostingClassifier(300, lr=0.1)",
)
with open(os.path.join(OUT, "revision_evidence.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\nSAVED", os.path.join(OUT, "revision_evidence.json"), f"{time.time()-t00:.0f}s")
print(json.dumps(dict(constant=const, conf=conf, mcnemar=stats_out, escape_diag=diag), ensure_ascii=False, indent=1))
