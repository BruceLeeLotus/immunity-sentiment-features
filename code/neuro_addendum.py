# -*- coding: utf-8 -*-
"""
Neurocomputing 修改稿新增分析（2026-12-11）：
1) 用文本相似度复原 18 个模板句式簇，做簇级 bootstrap 与簇级符号翻转置换检验，
   给出模板块增益的簇级 95% 置信区间；
2) 四个探针的主检验统一列出，并做 Holm 校正（原始 p 与校正 p）；
3) 五个 region counts 特征补齐五个随机种子，报均值 ± 标准差，并与 12 特征块
   做同种子配对比较；
不修改任何既有数据文件，输出 neuro_addendum.json。
"""
import os, re, json, sys, difflib, warnings
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
import immune_pipeline as ip
from immune_pipeline import load_data, build_pipeline

OUT = os.path.join(HERE, "neuro_addendum.json")
SEEDS = (42, 7, 2024, 123, 999)
rng = np.random.RandomState(20261211)

train, std, spc = load_data(BASE)
y_tr, y_std, y_spc = train.label.values, std.label.values, spc.label.values
SUB_W = ["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]
m_w = spc.subtype.isin(SUB_W).values
m_tpl = (spc.subtype == "synthetic_irony").values
m_w_notpl = m_w & ~m_tpl
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values

ip.RNG = np.random.RandomState(42)   # 与单独进程首次调用一致，保证记忆库抽样可复现
FE, meta = build_pipeline(train, std, spc, mi_top_k=12)
y = y_spc

def fit_pred(tr_feats, te_feats, seed, model="GBDT"):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)
    clf.fit(tr_feats, y_tr)
    return clf.predict(te_feats)

p_base = fit_pred(FE["A_base"][0], FE["A_base"][2], 42)
p_imm = fit_pred(FE["C_v2"][0], FE["C_v2"][2], 42)

def mcnemar(p1, p2, yy):
    c1, c2 = (p1 == yy), (p2 == yy)
    n10 = int((c1 & ~c2).sum()); n01 = int((~c1 & c2).sum())
    chi2 = (abs(n10 - n01) - 1) ** 2 / max(n10 + n01, 1)
    return dict(only_first=n10, only_second=n01, chi2=round(chi2, 3),
                p=float(1 - sps.chi2.cdf(chi2, 1)))

# ---------------- 1) 复原 18 个模板句式簇 ----------------
tpl_texts = spc.text[m_tpl].values
clusters = []          # [medoid, [texts]]
for s in tpl_texts:
    best, bs = None, 0.0
    for c in clusters:
        r = difflib.SequenceMatcher(None, s, c[0]).ratio()
        if r > bs:
            bs, best = r, c
    if best is not None and bs > 0.55:
        best[1].append(s)
    else:
        clusters.append([s, [s]])
sizes = sorted(len(c[1]) for c in clusters)
cluster_of = {}
for k, c in enumerate(clusters):
    for s in c[1]:
        cluster_of[s] = k
cid = np.array([cluster_of[s] for s in tpl_texts])
n_clusters = len(clusters)

d_imm = ((p_imm[m_tpl] == y[m_tpl]).astype(int))
d_base = ((p_base[m_tpl] == y[m_tpl]).astype(int))
per_cluster = np.array([d_imm[cid == k].sum() - d_base[cid == k].sum() for k in range(n_clusters)])
obs = int(per_cluster.sum())
n_tpl = int(m_tpl.sum())

B = 20000
boot = np.empty(B)
for b in range(B):
    idx = rng.randint(0, n_clusters, n_clusters)
    boot[b] = per_cluster[idx].sum()
ci = np.percentile(boot, [2.5, 97.5])
# 精确符号翻转置换（2^18）
allbits = ((np.arange(1 << n_clusters)[:, None] >> np.arange(n_clusters)) & 1) * 2 - 1
null = np.abs(allbits @ per_cluster)
p_perm = float((null >= abs(obs)).mean())

tpl_stats = dict(
    n_clusters=n_clusters, sizes=sizes, n_records=n_tpl,
    medoids=[c[0][:30] for c in clusters],
    correct_imm=int(d_imm.sum()), correct_base=int(d_base.sum()),
    per_cluster_diff=per_cluster.tolist(),
    gain_records=obs,
    gain_points=round(obs / n_tpl * 100, 2),
    boot_ci_points=[round(float(ci[0]) / n_tpl * 100, 2), round(float(ci[1]) / n_tpl * 100, 2)],
    boot_ci_records=[int(ci[0]), int(ci[1])],
    perm_p=p_perm,
    clusters_favouring_imm=int((per_cluster > 0).sum()),
    clusters_favouring_base=int((per_cluster < 0).sum()),
    clusters_tied=int((per_cluster == 0).sum()),
    net_gain_records=obs + int((p_imm[m_w_notpl] == y[m_w_notpl]).sum()) - int((p_base[m_w_notpl] == y[m_w_notpl]).sum()),
)
print("template clusters", tpl_stats, flush=True)

# ---------------- 2) 四个探针 + Holm ----------------
probe1 = mcnemar(p_imm[m_w_notpl], p_base[m_w_notpl], y[m_w_notpl])

EMO = re.compile(r"\[[^\[\]]{1,12}\]")
tr2, sd2, sp2 = train.copy(), std.copy(), spc.copy()
for d in (tr2, sd2, sp2):
    d["text"] = d.text.map(lambda s: EMO.sub("", str(s)))
ip.RNG = np.random.RandomState(42)
FE2, _ = build_pipeline(tr2, sd2, sp2, mi_top_k=12)
p_base2 = fit_pred(FE2["A_base"][0], FE2["A_base"][2], 42)
p_imm2 = fit_pred(FE2["C_v2"][0], FE2["C_v2"][2], 42)
probe2 = mcnemar(p_imm2[m_w_notpl], p_base2[m_w_notpl], y[m_w_notpl])
probe2.update(acc_base=round(accuracy_score(y[m_w_notpl], p_base2[m_w_notpl]) * 100, 2),
              acc_imm=round(accuracy_score(y[m_w_notpl], p_imm2[m_w_notpl]) * 100, 2))
print("probe2", probe2, flush=True)

# 计数特征模型（五种子）
pipe = meta["pipeline"]
pos_cols, neg_cols = meta["polar"]["pos_cols"], meta["polar"]["neg_cols"]
def counts(X):
    return np.diff(X[:, pos_cols].tocsr().indptr), np.diff(X[:, neg_cols].tocsr().indptr)
def count_feats(cP, cN):
    return np.column_stack([cP, cN, cP - cN, np.minimum(cP, cN), cP / (cP + cN + 1e-9)])
CF_tr = count_feats(*counts(pipe["Xtr_raw"]))
CF_std = count_feats(*counts(pipe["Xstd_raw"]))
CF_spc = count_feats(*counts(pipe["Xspc_raw"]))
S_tr = meta["scaler"].transform(pipe["F_tr"])
S_std = meta["scaler"].transform(pipe["F_std"])
S_spc = meta["scaler"].transform(pipe["F_spc"])
isc = StandardScaler().fit(CF_tr)
C_tr = np.column_stack([S_tr, isc.transform(CF_tr)])
C_std = np.column_stack([S_std, isc.transform(CF_std)])
C_spc = np.column_stack([S_spc, isc.transform(CF_spc)])

def acc_at(seed, feats_tr, feats_te, mask, yy=y):
    p = fit_pred(feats_tr, feats_te, seed)
    return accuracy_score(yy[mask], p[mask]) * 100

cnt = {"weibo_notpl": [], "std": []}
imm5 = {"weibo_notpl": [], "std": []}
base5 = {"weibo_notpl": [], "std": []}
for s in SEEDS:
    cnt["weibo_notpl"].append(acc_at(s, C_tr, C_spc, m_w_notpl))
    cnt["std"].append(acc_at(s, C_tr, C_std, np.ones(len(y_std), bool), y_std))
    imm5["weibo_notpl"].append(acc_at(s, FE["C_v2"][0], FE["C_v2"][2], m_w_notpl))
    imm5["std"].append(acc_at(s, FE["C_v2"][0], FE["C_v2"][1], np.ones(len(y_std), bool), y_std))
    base5["weibo_notpl"].append(acc_at(s, FE["A_base"][0], FE["A_base"][2], m_w_notpl))
    base5["std"].append(acc_at(s, FE["A_base"][0], FE["A_base"][1], np.ones(len(y_std), bool), y_std))
    print("seed", s, cnt["weibo_notpl"][-1], imm5["weibo_notpl"][-1], base5["weibo_notpl"][-1], flush=True)

d_counts = np.array(cnt["weibo_notpl"]) - np.array(imm5["weibo_notpl"])
probe3_t = sps.ttest_rel(cnt["weibo_notpl"], imm5["weibo_notpl"])
probe3 = dict(mean_counts=round(float(np.mean(cnt["weibo_notpl"])), 2), sd_counts=round(float(np.std(cnt["weibo_notpl"], ddof=1)), 2),
              mean_imm=round(float(np.mean(imm5["weibo_notpl"])), 2), sd_imm=round(float(np.std(imm5["weibo_notpl"], ddof=1)), 2),
              mean_base=round(float(np.mean(base5["weibo_notpl"])), 2), sd_base=round(float(np.std(base5["weibo_notpl"], ddof=1)), 2),
              mean_diff=round(float(d_counts.mean()), 2), sd_diff=round(float(d_counts.std(ddof=1)), 2),
              t=round(float(probe3_t.statistic), 3), p=float(probe3_t.pvalue),
              per_seed=[round(float(v), 2) for v in d_counts],
              std_counts=[round(float(v), 2) for v in cnt["std"]],
              std_imm=[round(float(v), 2) for v in imm5["std"]],
              std_base=[round(float(v), 2) for v in base5["std"]])
print("probe3", probe3, flush=True)

const_ext = np.zeros(int(m_ext.sum()), dtype=int)
probe4 = mcnemar(p_imm[m_ext], const_ext, y[m_ext])
probe4.update(acc_imm=round(accuracy_score(y[m_ext], p_imm[m_ext]) * 100, 2),
              acc_const=round(accuracy_score(y[m_ext], const_ext) * 100, 2))

raw = np.array([probe1["p"], probe2["p"], probe3["p"], probe4["p"]])
order = np.argsort(raw)
adj = np.empty(4)
m_ = 0.0
for rank, i in enumerate(order):
    m_ = max(m_, min(1.0, raw[i] * (4 - rank)))
    adj[i] = m_
holm = dict(names=["template removal", "bracketed tokens stripped", "region counts", "external block"],
            raw_p=[float(f"{v:.4g}") for v in raw], holm_p=[float(f"{v:.4g}") for v in adj],
            significant_after_holm=[bool(v < 0.05) for v in adj])

out = dict(templates=tpl_stats, probes=dict(p1_template_removal=probe1, p2_token_stripped=probe2,
                                            p3_region_counts=probe3, p4_external=probe4),
           holm=holm, seeds=list(SEEDS), cluster_assignment=cid.tolist(),
           note="簇由文本相似度复原，18 簇各 25 条；bootstrap 20000 次、置换 2^18 精确；种子 42/7/2024/123/999")
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("SAVED", OUT)
