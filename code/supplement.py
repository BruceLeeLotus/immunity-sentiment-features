# -*- coding: utf-8 -*-
"""
返修补充实验 B：
1) 语料表情符（[xx]）占比；去表情符后重跑主对比（答复 Major 2）
2) 文本长度分布与 64 字符截断比例（界定 BERT 基线 max_length=64 的影响）
3) 重复/近重复检查、训练集与特殊集是否重叠（答复 Major 2）
4) 端到端特征抽取耗时与内存（答复 Major 7 的成本报告）
"""
import os, re, json, time, sys, tracemalloc, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
from immune_pipeline import load_data, build_pipeline, SEED

OUT = os.path.join(BASE, "返修_20261125")
train, std, spc = load_data(BASE)
y_tr, y_std, y_spc = train.label.values, std.label.values, spc.label.values
SUB_W = ["irony", "pos_surface", "irony_pos", "synthetic_irony", "netslang", "netslang_pos"]
m_w = spc.subtype.isin(SUB_W).values
m_ext = spc.subtype.isin(["sarcasm_neg", "sarcasm_pos"]).values
m_tpl = (spc.subtype == "synthetic_irony").values
m_w_notpl = m_w & ~m_tpl

EMO = re.compile(r"\[[^\[\]]{1,12}\]")
def has_emo(s): return bool(EMO.search(str(s)))
def strip_emo(s): return EMO.sub("", str(s))

report = {}

# ---- 1) 表情符占比 ----
report["emoticon_prevalence"] = {
    "train": round(100 * np.mean([has_emo(t) for t in train.text]), 2),
    "std": round(100 * np.mean([has_emo(t) for t in std.text]), 2),
    "special": round(100 * np.mean([has_emo(t) for t in spc.text]), 2),
    "special_irony": round(100 * np.mean([has_emo(t) for t in spc.text[(spc.subtype == "irony").values]]), 2),
    "special_synthetic": round(100 * np.mean([has_emo(t) for t in spc.text[m_tpl]]), 2),
}
# 每种表情符的 TOP 频次
tok = spc.text.map(lambda s: EMO.findall(str(s))).explode().dropna()
report["top_emoticons_special"] = tok.value_counts().head(10).to_dict()

def met(y, p):
    return dict(n=int(len(y)), acc=round(accuracy_score(y, p) * 100, 2),
                bacc=round(balanced_accuracy_score(y, p) * 100, 2),
                mf1=round(f1_score(y, p, average="macro") * 100, 2), correct=int((p == y).sum()))

def make_clf(c):
    return (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=SEED)
            if c == "GBDT" else LinearSVC(C=1.0, max_iter=5000, random_state=SEED, dual="auto"))

def run_pair(tr, sd, sp, tag):
    FE, meta = build_pipeline(tr, sd, sp, mi_top_k=12)
    out = {}
    for fn in ("A_base", "C_v2"):
        for cn in ("GBDT", "SVM"):
            clf = make_clf(cn); a, b, c = FE[fn]
            clf.fit(a, tr.label.values)
            p_std, p_spc = clf.predict(b), clf.predict(c)
            out[f"{fn}+{cn}"] = dict(std=met(sd.label.values, p_std), weibo=met(y_spc[m_w], p_spc[m_w]),
                                     weibo_notpl=met(y_spc[m_w_notpl], p_spc[m_w_notpl]),
                                     ext=met(y_spc[m_ext], p_spc[m_ext]))
    report[tag] = out
    return meta

t0 = time.time()
# 去表情符后重跑
tr2, sd2, sp2 = train.copy(), std.copy(), spc.copy()
for d in (tr2, sd2, sp2):
    d["text"] = d.text.map(strip_emo)
print("stripped empty:", int((tr2.text.str.len() == 0).sum()), int((sd2.text.str.len() == 0).sum()), int((sp2.text.str.len() == 0).sum()))
run_pair(tr2, sd2, sp2, "emoticon_removed")
print("[A] emoticon-removed done", round(time.time() - t0, 1), "s")

# 对照：保留（已在脚本 A 中得到），这里只记录耗时基线
t1 = time.time(); run_pair(train, std, spc, "emoticon_kept_recheck"); report["emoticon_kept_seconds"] = round(time.time() - t1, 1)
print("[B] kept recheck done", round(time.time() - t1, 1), "s")

# ---- 2) 长度分布 ----
def lens(df): return df.text.astype(str).str.len().values
report["length"] = {}
for nm, df in [("train", train), ("std", std), ("special", spc)]:
    L = lens(df)
    report["length"][nm] = dict(mean=round(float(L.mean()), 1), median=int(np.median(L)),
                               p90=int(np.percentile(L, 90)), p95=int(np.percentile(L, 95)),
                               p99=int(np.percentile(L, 99)), max=int(L.max()),
                               share_gt64=round(float((L > 64).mean()) * 100, 2),
                               share_gt128=round(float((L > 128).mean()) * 100, 2))

# ---- 3) 重复与重叠 ----
tr_txt = set(train.text.astype(str)); sd_txt = set(std.text.astype(str))
sp_txt = spc.text.astype(str)
report["duplicates"] = dict(
    train_unique=len(tr_txt), train_dupe_rows=int(len(train) - len(train.text.astype(str).unique())),
    std_dupe_rows=int(len(std) - len(std.text.astype(str).unique())),
    special_internal_dupe_rows=int(len(spc) - len(sp_txt.unique())),
    special_overlap_train=int(sum(1 for t in sp_txt if t in tr_txt)),
    special_overlap_std=int(sum(1 for t in sp_txt if t in sd_txt)),
    std_overlap_train=int(sum(1 for t in std.text.astype(str) if t in tr_txt)),
)

# ---- 4) 端到端成本 ----
FE, meta = build_pipeline(train, std, spc, mi_top_k=12)
report["cost"] = dict(pipeline_build_seconds=round(time.time() - t0 - 0, 1))
# 逐文档推理耗时（TF-IDF+SVD 与 免疫特征）
from immune_pipeline import build_tfidf_svd, learn_polarity_regions, polarity_moments, build_memory, build_v2_features
tf = meta["pipeline"]["tfidf"]; svd = meta["pipeline"]["svd"]; polar = meta["polar"]
txt = spc.text.astype(str).tolist()[:1000]
t0b = time.time()
X = tf.transform(txt); F = svd.transform(X); t_base = time.time() - t0b
t0c = time.time()
M = polarity_moments(X, polar["pos_cols"], polar["neg_cols"])
I = build_v2_features(F, M, meta["protos"], meta["s2_med"]); t_imm = time.time() - t0c
report["cost"].update(dict(
    base_transform_1000docs_s=round(t_base, 3), base_us_per_doc=round(t_base / len(txt) * 1e6, 1),
    immunity_extra_1000docs_s=round(t_imm, 3), immunity_extra_us_per_doc=round(t_imm / len(txt) * 1e6, 1),
    svd_dim=int(svd.n_components), tfidf_dim=int(len(tf.vocabulary_)),
))

with open(os.path.join(OUT, "supplement_evidence.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=1))
