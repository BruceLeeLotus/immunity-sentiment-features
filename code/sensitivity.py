# -*- coding: utf-8 -*-
"""Astra 04/07 与本次方法学审查：去重敏感性、配对 CI/MDES、AUC 对照。"""
import os, sys, json, re, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
from immune_pipeline import load_data, build_pipeline, SEED

train, std, spc = load_data(BASE)
ytr, ystd, yspc = train.label.values, std.label.values, spc.label.values
m_w = spc.subtype.isin(["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]).values
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values
m_tpl = (spc.subtype == "synthetic_irony").values
m_np = m_w & ~m_tpl

t0 = time.time()
FEATS, meta = build_pipeline(train, std, spc, mi_top_k=12)
S_tr, S_spc = FEATS["A_base"][0], FEATS["A_base"][2]
V_tr, V_spc = FEATS["C_v2"][0], FEATS["C_v2"][2]
def fit(Xtr, y):
    return HistGradientBoostingClassifier(max_iter=300, max_depth=None, learning_rate=0.1,
                                          random_state=SEED).fit(Xtr, y)
pA = fit(S_tr, ytr).predict(S_spc)
pC = fit(V_tr, ytr).predict(V_spc)
np.save(os.path.join(HERE, "pred_base_gbdt_final.npy"), pA)
np.save(os.path.join(HERE, "pred_immune_gbdt_final.npy"), pC)

def met(y, p):
    return dict(n=int(len(y)), acc=round(float(accuracy_score(y, p) * 100), 3),
                bacc=round(float(balanced_accuracy_score(y, p) * 100), 3),
                mf1=round(float(f1_score(y, p, average="macro") * 100), 3),
                correct=int((p == y).sum()))

def pair(y, base, imm):
    cb, ci = (base == y), (imm == y)
    b = int((cb & ~ci).sum()); c = int((~cb & ci).sum()); n = len(y)
    diff = (c - b) / n * 100
    se = np.sqrt(max((b + c) - (c - b) ** 2 / n, 0)) / n * 100
    dz = 1.959964
    chi2 = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return dict(n=n, only_base=b, only_immunity=c, diff_pp=round(diff, 3),
                ci95=[round(diff - dz * se, 3), round(diff + dz * se, 3)],
                mdes80_pp=round(2.8016 * se, 3),
                mcnemar_chi2=round(chi2, 3),
                p=float(1 - sps.chi2.cdf(chi2, 1)) if b + c else 1.0)

EMO = re.compile(r"\[[^\[\]]{1,12}\]")
def strip_emo(s):
    return re.sub(r"\s+", "", EMO.sub("", s))

df = spc[m_np].reset_index(drop=True)
y = yspc[m_np]
b = pA[m_np]; c = pC[m_np]
key_raw = df.text
key_emo = df.text.map(strip_emo)
train_raw, train_emo = set(train.text), set(train.text.map(strip_emo))
std_raw, std_emo = set(std.text), set(std.text.map(strip_emo))

def mask_for(key, tr, st, drop_overlap=True):
    dup = key.duplicated(keep="first").values
    ov = (key.isin(tr) | key.isin(st)).values if drop_overlap else np.zeros(len(key), bool)
    return ~(dup | ov)

masks = {
    "full": np.ones(len(df), bool),
    "dedup_raw": mask_for(key_raw, train_raw, std_raw),
    "dedup_emo": mask_for(key_emo, train_emo, std_emo),
    "overlap_only": mask_for(key_raw, train_raw, std_raw, drop_overlap=True) | key_raw.duplicated(keep="first").values,
}
out = {"checks": {"base_notpl": met(y, b), "immune_notpl": met(y, c)}, "dedup": {}, "auc": {}}
for name, m in masks.items():
    yy, bb, cc = y[m], b[m], c[m]
    out["dedup"][name] = dict(
        base=met(yy, bb), immunity=met(yy, cc), constant=met(yy, np.zeros(len(yy), int)),
        pair=pair(yy, bb, cc),
    )

# AUC：逃逸分数与极区计数
pipe = meta["pipeline"]; polar = meta["polar"]
pos_cols, neg_cols = polar["pos_cols"], polar["neg_cols"]
def counts(X):
    Xp = X[:, pos_cols].tocsr(); Xn = X[:, neg_cols].tocsr()
    return np.diff(Xp.indptr), np.diff(Xn.indptr)
cP_spc, cN_spc = counts(pipe["Xspc_raw"]); cP_std, cN_std = counts(pipe["Xstd_raw"])
M_spc, M_std = meta["M_spc"], meta["M_std"]
esc_spc = np.minimum(M_spc[:, 0], M_spc[:, 4]) * (1 + np.abs(M_spc[:, 3]) + np.abs(M_spc[:, 7]))
esc_std = np.minimum(M_std[:, 0], M_std[:, 4]) * (1 + np.abs(M_std[:, 3]) + np.abs(M_std[:, 7]))
g_neg, g_pos = (ystd == 0), (ystd == 1)
irony = (spc.subtype == "irony").values
sarc = (spc.subtype == "sarcasm_neg").values

def auc_ci(sp, sn, rng, B=1000):
    y_ = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    s_ = np.r_[sp, sn]
    a = roc_auc_score(y_, s_)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, len(s_), len(s_))
        yy = y_[idx]
        if yy.min() == yy.max():
            continue
        vals.append(roc_auc_score(yy, s_[idx]))
    return dict(auc=round(float(a), 4), ci95=[round(float(np.percentile(vals, 2.5)), 4),
                                             round(float(np.percentile(vals, 97.5)), 4)])
rng = np.random.default_rng(42)
for nm, sp, sn in [
    ("esc_irony_vs_stdneg", esc_spc[irony], esc_std[g_neg]),
    ("esc_irony_vs_stdpos", esc_spc[irony], esc_std[g_pos]),
    ("cntp_irony_vs_stdneg", cP_spc[irony].astype(float), cP_std[g_neg].astype(float)),
    ("cntn_irony_vs_stdneg", cN_spc[irony].astype(float), cN_std[g_neg].astype(float)),
    ("cntp_irony_vs_stdpos", cP_spc[irony].astype(float), cP_std[g_pos].astype(float)),
    ("cntn_irony_vs_stdpos", cN_spc[irony].astype(float), cN_std[g_pos].astype(float)),
    ("esc_sarcasm_vs_stdneg", esc_spc[sarc], esc_std[g_neg]),
    ("esc_irony_vs_possurface", esc_spc[irony], esc_spc[(spc.subtype == "pos_surface").values]),
    ("esc_irony_vs_netslang", esc_spc[irony], esc_spc[(spc.subtype == "netslang").values]),
]:
    out["auc"][nm] = auc_ci(sp, sn, rng)

ext = m_ext
out["external"] = dict(
    base=met(yspc[ext], pA[ext]), immunity=met(yspc[ext], pC[ext]),
    base_predpos=int((pA[ext] == 1).sum()), immune_predpos=int((pC[ext] == 1).sum()),
    constant=met(yspc[ext], np.zeros(int(ext.sum()), int)),
)
out["meta"] = dict(seed=SEED, runtime_s=round(time.time() - t0, 1),
                   note="base=GBDT on 300 SVD; immunity=GBDT on 300 SVD + 12 MI-selected features")
with open(os.path.join(HERE, "sensitivity_evidence.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
